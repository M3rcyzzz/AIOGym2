#!/usr/bin/env python3
"""Zero-Update #584 Pillar 3B Hflash Local-Fork Counterfactual Action-Comparison Audit.

Measures real local-fork counterfactual outcomes on Hflash with frozen `M5Policy` snapshots
(STRICTLY ZERO weight updates!) across:
  1. Hflash linear `12x5` `standard_v2`
  2. Hflash linear `12x5` `multi_fault_stress`
  3. Hflash linear `12x5` `safety_trip_unstable`
  4. Hflash mechanistic `excstr` (train-split exothermic CSTR; zero eval leakage)
  5. Hflash mechanistic `column` (train-split distillation column; zero eval leakage)

Reports per scenario and overall:
  - Exact counts and fractions of `perturbation_wins`, `original_wins`, `all_failed`, and `tie`
  - Exact survival-tier vs cost-tier resolution rates (and `all_failed` survival contrast vs fatal ties)
  - Exact pre-fork clone observation parity (`max_fork_obs_diff == 0.0`)
  - Exact self-rejudge parity (`policy_v0 -> policy_v0` flip rate == 0.0)
  - Exact cross-policy re-judging flip rate & bucket transition matrix (`policy_v0 -> policy_v1`)
  - Hard parameter-invariance assertion proving ZERO weight updates occurred.

Example:
  PYTHONPATH=. python scripts/eval_584_action_compare_audit.py --size tiny --n-units 8 --out /tmp/audit_584_p3b.json
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional, Sequence, Union

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.action_compare import (
    OUTCOME_KINDS,
    ActionComparisonReplayBuffer,
    generate_local_action_comparisons,
    rejudge_stale_samples,
    summarize_comparison_samples,
)
from aio.m4.core_v5 import M5Config, M5Policy, m5_model_name, m5_model_size
from aio.m4.m5_trainer import M5_FROZEN_EVAL_MECH_PLANTS, write_text_atomic
from hflash.core.step import reset as hflash_reset
from hflash.core.types import DMAX, HORIZON
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech


@dataclass(frozen=True)
class AuditScenario:
    name: str
    domain: Literal["hflash_linear", "hflash_mech"]
    family: str
    horizon_phys_s: float
    min_horizon_ticks: int
    max_horizon_ticks: Optional[int]
    dims: Optional[tuple[int, int, int, int]] = None
    mvs_per_unit: int = 2
    prior_mode: Literal["full", "primary_only", "mixed", "none"] = "full"


DEFAULT_AUDIT_SCENARIOS: tuple[AuditScenario, ...] = (
    AuditScenario(
        name="12x5_standard_v2",
        domain="hflash_linear",
        family="standard_v2",
        horizon_phys_s=240.0,
        min_horizon_ticks=1,
        max_horizon_ticks=64,
        dims=(12, 5, 2, 2),
        mvs_per_unit=2,
    ),
    AuditScenario(
        name="12x5_multi_fault_stress",
        domain="hflash_linear",
        family="multi_fault_stress",
        horizon_phys_s=240.0,
        min_horizon_ticks=1,
        max_horizon_ticks=64,
        dims=(12, 5, 2, 2),
        mvs_per_unit=2,
    ),
    AuditScenario(
        name="12x5_safety_trip_unstable",
        domain="hflash_linear",
        family="safety_trip_unstable",
        horizon_phys_s=240.0,
        min_horizon_ticks=1,
        max_horizon_ticks=64,
        dims=(12, 5, 2, 2),
        mvs_per_unit=2,
    ),
    AuditScenario(
        name="mech_cstr_excstr",
        domain="hflash_mech",
        family="excstr",
        horizon_phys_s=96.0,
        min_horizon_ticks=1,
        max_horizon_ticks=64,
        dims=None,
        mvs_per_unit=2,
    ),
    AuditScenario(
        name="mech_column",
        domain="hflash_mech",
        family="column",
        horizon_phys_s=3840.0,
        min_horizon_ticks=1,
        max_horizon_ticks=64,
        dims=None,
        mvs_per_unit=2,
    ),
)


def _snapshot_param_clones(policy: M5Policy) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in policy.parameters()]


def _max_param_diff(policy: M5Policy, snapshot: Sequence[torch.Tensor]) -> float:
    max_d = 0.0
    for p, p0 in zip(policy.parameters(), snapshot):
        d = float((p.detach().cpu() - p0).abs().max().item())
        if d > max_d:
            max_d = d
    return max_d


def _build_scenario_batch(
    sc: AuditScenario,
    *,
    n_units: int,
    prehistory_steps: int,
    seed: int,
) -> tuple[Any, Any]:
    if sc.domain == "hflash_linear":
        assert sc.dims is not None
        total_h = prehistory_steps + (sc.max_horizon_ticks or 64) + 32
        batch = PR.build(
            int(n_units),
            seed=int(seed),
            dims=sc.dims,
            family=sc.family,
            device="cpu",
            dtype=torch.float32,
            nseg=4,
            dmax=DMAX,
            permute_slots=True,
            quiet=False,
            episode_horizon=max(HORIZON, total_h),
            event_anchor_tick=prehistory_steps,
            event_rollout_horizon=max(64, sc.max_horizon_ticks or 64),
            event_phase_mode="five_regime",
        )
    elif sc.domain == "hflash_mech":
        if sc.family in M5_FROZEN_EVAL_MECH_PLANTS:
            raise ValueError(f"ZERO-LEAKAGE VIOLATION: forbidden frozen eval mech plant {sc.family!r}")
        batch = build_mech(
            int(n_units),
            seed=int(seed),
            plants=[sc.family],
            dims="compact",
            device="cpu",
            dtype=torch.float32,
            nseg=4,
            dmax=DMAX,
            permute_slots=True,
            include_contrib=False,
            quiet=False,
            fast_train=True,
        )
    else:
        raise ValueError(f"Unsupported domain={sc.domain!r}")
    state = hflash_reset(batch, calm=False)
    return batch, state


def _make_policy_snapshot(cfg: M5Config, *, seed: int, device: torch.device) -> M5Policy:
    torch.manual_seed(int(seed))
    pol = M5Policy(cfg).to(device)
    pol.eval()
    return pol


def _make_perturbed_policy(base: M5Policy, *, noise_std: float, seed: int) -> M5Policy:
    pol = copy.deepcopy(base).eval()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    with torch.no_grad():
        for p in pol.parameters():
            if p.is_floating_point():
                noise = torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device=p.device, dtype=p.dtype)
                p.add_(noise * float(noise_std))
    return pol


def _make_gauge_flipped_policy(base: M5Policy) -> M5Policy:
    """Create a functionally identical policy with opposite-sign `ms_mem` latent gauge."""
    pol = copy.deepcopy(base).eval()
    with torch.no_grad():
        if pol.ms_mem is not None:
            pol.ms_mem.in_proj.weight.mul_(-1.0)
            pol.ms_mem.out_proj.weight.mul_(-1.0)
    return pol


@torch.no_grad()
def run_action_compare_audit(
    *,
    size: str = "tiny",
    n_units: int = 8,
    prehistory_steps: int = 16,
    prehistory_mode: Literal["pi", "prbs", "random", "confounded_pi", "policy", "zero"] = "pi",
    delta: float = 0.25,
    mvs_per_unit: Optional[int] = None,
    tie_rel_tol: float = 0.01,
    tie_abs_tol: float = 1e-3,
    seed: int = 58401,
    v1_mode: Literal["independent", "perturbed"] = "independent",
    v1_perturb_std: float = 0.05,
    scenarios: Sequence[AuditScenario] = DEFAULT_AUDIT_SCENARIOS,
    device: str = "cpu",
    out: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Run zero-update local-fork counterfactual audit across Hflash linear & mechanistic suites."""
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    cfg = M5Config(size=size, refresh=8, window=64, patch=8)
    policy_v0 = _make_policy_snapshot(cfg, seed=seed, device=dev)
    policy_v0_gauge = _make_gauge_flipped_policy(policy_v0)
    if v1_mode == "independent":
        policy_v1 = _make_policy_snapshot(cfg, seed=seed + 1009, device=dev)
    elif v1_mode == "perturbed":
        policy_v1 = _make_perturbed_policy(policy_v0, noise_std=v1_perturb_std, seed=seed + 1009)
    else:
        raise ValueError(f"Unsupported v1_mode={v1_mode!r}")

    v0_snap = _snapshot_param_clones(policy_v0)
    gauge_snap = _snapshot_param_clones(policy_v0_gauge)
    v1_snap = _snapshot_param_clones(policy_v1)

    t_start = time.perf_counter()
    per_scenario: dict[str, Any] = {}
    all_samples = []
    agg_self_rejudged = 0
    agg_self_flips = 0
    agg_gauge_rejudged = 0
    agg_gauge_flips = 0
    agg_gauge_max_cost_diff = 0.0
    agg_rejudged = 0
    agg_flips = 0
    agg_winner_flips = 0
    agg_kind_flips = 0
    agg_drift_sum = 0.0
    agg_transitions: dict[str, int] = {}
    max_obs_diff_overall = 0.0

    for sc_idx, sc in enumerate(scenarios):
        sc_t0 = time.perf_counter()
        sc_seed = int(seed) + 100 * (sc_idx + 1)
        batch, state = _build_scenario_batch(
            sc,
            n_units=n_units,
            prehistory_steps=prehistory_steps,
            seed=sc_seed,
        )
        eff_mvs = sc.mvs_per_unit if mvs_per_unit is None else int(mvs_per_unit)

        samples, diag = generate_local_action_comparisons(
            policy_v0,
            batch,
            state,
            horizon_phys_s=sc.horizon_phys_s,
            prehistory_steps=prehistory_steps,
            prehistory_mode=prehistory_mode,
            delta=delta,
            perturbation_mode="single_mv",
            mvs_per_unit=eff_mvs,
            prior_mode=sc.prior_mode,
            policy_version=0,
            created_step=sc_idx,
            tie_rel_tol=tie_rel_tol,
            tie_abs_tol=tie_abs_tol,
            min_horizon_ticks=sc.min_horizon_ticks,
            max_horizon_ticks=sc.max_horizon_ticks,
            store_sim_snapshot=True,
            seed=sc_seed,
            device=dev,
            return_diagnostics=True,
        )
        summary_v0 = summarize_comparison_samples(samples)
        all_samples.extend(samples)
        max_obs_diff_overall = max(max_obs_diff_overall, float(diag["max_fork_obs_diff"]))

        # 1. Exact self-rejudge parity check (policy_v0 -> policy_v0 must have 0.0 flip rate!)
        self_samples = copy.deepcopy(samples)
        buf_self = ActionComparisonReplayBuffer(
            capacity=max(16, 4 * max(1, len(self_samples))),
            bucket_quotas={k: max(4, len(self_samples)) for k in OUTCOME_KINDS},
        )
        buf_self.extend(self_samples)
        self_rj = rejudge_stale_samples(
            buf_self,
            policy_v0,
            current_policy_version=1,
            min_version_lag=1,
            device=dev,
        )

        # 2. Exact gauge-symmetry invariance check (policy_v0 -> sign-flipped ms_mem policy_v0_gauge: MUST be 0/N flips!)
        gauge_samples = copy.deepcopy(samples)
        self_by_id = {s.sample_id: s.branch_outcomes for s in buf_self.all_samples()}
        buf_gauge = ActionComparisonReplayBuffer(
            capacity=max(16, 4 * max(1, len(gauge_samples))),
            bucket_quotas={k: max(4, len(gauge_samples)) for k in OUTCOME_KINDS},
        )
        buf_gauge.extend(gauge_samples)
        gauge_rj = rejudge_stale_samples(
            buf_gauge,
            policy_v0_gauge,
            current_policy_version=2,
            min_version_lag=1,
            device=dev,
        )
        sc_gauge_max_cost_diff = 0.0
        for sg in buf_gauge.all_samples():
            for o_new, o_ref in zip(sg.branch_outcomes, self_by_id[sg.sample_id]):
                sc_gauge_max_cost_diff = max(sc_gauge_max_cost_diff, abs(o_new.cum_phys_cost - o_ref.cum_phys_cost))
        gauge_rj["max_cost_diff_vs_self"] = float(sc_gauge_max_cost_diff)

        # 3. Genuine cross-policy re-judging with clean prefix reconstruction (policy_v0 -> distinct policy_v1!)
        cross_samples = copy.deepcopy(samples)
        buf_cross = ActionComparisonReplayBuffer(
            capacity=max(16, 4 * max(1, len(cross_samples))),
            bucket_quotas={k: max(4, len(cross_samples)) for k in OUTCOME_KINDS},
        )
        buf_cross.extend(cross_samples)
        cross_rj = rejudge_stale_samples(
            buf_cross,
            policy_v1,
            current_policy_version=10,
            min_version_lag=1,
            device=dev,
        )
        summary_v1 = summarize_comparison_samples(buf_cross.all_samples())

        agg_self_rejudged += int(self_rj["n_rejudged"])
        agg_self_flips += int(self_rj["flip_count"])
        agg_gauge_rejudged += int(gauge_rj["n_rejudged"])
        agg_gauge_flips += int(gauge_rj["flip_count"])
        agg_gauge_max_cost_diff = max(agg_gauge_max_cost_diff, sc_gauge_max_cost_diff)
        agg_rejudged += int(cross_rj["n_rejudged"])
        agg_flips += int(cross_rj["flip_count"])
        agg_winner_flips += int(cross_rj["winner_flip_count"])
        agg_kind_flips += int(cross_rj["kind_flip_count"])
        agg_drift_sum += float(cross_rj["mean_orig_action_drift"]) * float(cross_rj["n_rejudged"])
        for tk, tv in cross_rj["transition_counts"].items():
            agg_transitions[tk] = agg_transitions.get(tk, 0) + int(tv)

        h_list = diag["horizon_ticks_by_unit"]
        dt_list = [float(x) for x in batch.c["dt"].detach().cpu().tolist()]
        sc_elapsed = time.perf_counter() - sc_t0

        per_scenario[sc.name] = {
            "domain": sc.domain,
            "family": sc.family,
            "n_units": int(n_units),
            "prehistory_steps": int(prehistory_steps),
            "horizon_phys_s": float(sc.horizon_phys_s),
            "mean_dt_s": (sum(dt_list) / float(len(dt_list))) if dt_list else 0.0,
            "min_horizon_ticks": int(min(h_list)) if h_list else 0,
            "max_horizon_ticks": int(max(h_list)) if h_list else 0,
            "mean_horizon_ticks": (sum(h_list) / float(len(h_list))) if h_list else 0.0,
            "max_fork_obs_diff": float(diag["max_fork_obs_diff"]),
            "n_skipped_pre_dead": int(diag["n_skipped_pre_dead"]),
            "n_skipped_no_auth": int(diag["n_skipped_no_auth"]),
            "n_skipped_pinned": int(diag["n_skipped_pinned"]),
            "v0_summary": summary_v0,
            "v1_rejudged_summary": summary_v1,
            "self_rejudge": self_rj,
            "gauge_rejudge": gauge_rj,
            "cross_policy_rejudge": cross_rj,
            "elapsed_s": round(sc_elapsed, 3),
        }

    v0_diff = _max_param_diff(policy_v0, v0_snap)
    gauge_diff = _max_param_diff(policy_v0_gauge, gauge_snap)
    v1_diff = _max_param_diff(policy_v1, v1_snap)
    if v0_diff != 0.0 or gauge_diff != 0.0 or v1_diff != 0.0:
        raise RuntimeError(
            f"Zero-update audit violated: param diffs v0={v0_diff}, gauge={gauge_diff}, v1={v1_diff}"
        )

    overall_v0 = summarize_comparison_samples(all_samples)
    total_elapsed = time.perf_counter() - t_start

    report: dict[str, Any] = {
        "audit": "issue_584_pillar3b_action_compare_zero_update_audit",
        "model_name": m5_model_name(cfg),
        "model_params": m5_model_size(cfg),
        "size": size,
        "v1_mode": v1_mode,
        "delta": float(delta),
        "prehistory_steps": int(prehistory_steps),
        "prehistory_mode": prehistory_mode,
        "tie_rel_tol": float(tie_rel_tol),
        "tie_abs_tol": float(tie_abs_tol),
        "seed": int(seed),
        "device": str(dev),
        "zero_update_verified": (v0_diff == 0.0 and gauge_diff == 0.0 and v1_diff == 0.0),
        "max_param_diff_v0": v0_diff,
        "max_param_diff_gauge": gauge_diff,
        "max_param_diff_v1": v1_diff,
        "max_fork_obs_diff": max_obs_diff_overall,
        "overall": {
            "v0_summary": overall_v0,
            "self_rejudge_n": agg_self_rejudged,
            "self_rejudge_flip_count": agg_self_flips,
            "self_rejudge_flip_rate": (float(agg_self_flips) / float(agg_self_rejudged)) if agg_self_rejudged > 0 else 0.0,
            "gauge_rejudge_n": agg_gauge_rejudged,
            "gauge_rejudge_flip_count": agg_gauge_flips,
            "gauge_rejudge_flip_rate": (float(agg_gauge_flips) / float(agg_gauge_rejudged)) if agg_gauge_rejudged > 0 else 0.0,
            "gauge_max_cost_diff": float(agg_gauge_max_cost_diff),
            "cross_rejudge_n": agg_rejudged,
            "cross_rejudge_flip_count": agg_flips,
            "cross_rejudge_flip_rate": (float(agg_flips) / float(agg_rejudged)) if agg_rejudged > 0 else 0.0,
            "cross_rejudge_winner_flip_count": agg_winner_flips,
            "cross_rejudge_winner_flip_rate": (float(agg_winner_flips) / float(agg_rejudged)) if agg_rejudged > 0 else 0.0,
            "cross_rejudge_kind_flip_count": agg_kind_flips,
            "cross_rejudge_kind_flip_rate": (float(agg_kind_flips) / float(agg_rejudged)) if agg_rejudged > 0 else 0.0,
            "mean_orig_action_drift": (agg_drift_sum / float(agg_rejudged)) if agg_rejudged > 0 else 0.0,
            "transition_counts": dict(sorted(agg_transitions.items())),
        },
        "scenarios": per_scenario,
        "elapsed_s": round(total_elapsed, 3),
    }

    if out is not None:
        out_path = Path(out).expanduser()
        write_text_atomic(out_path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def format_audit_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"[584-P3B-Audit] model={report['model_name']} ({report['model_params']:,} params) "
        f"zero_update={report['zero_update_verified']} max_fork_obs_diff={report['max_fork_obs_diff']:.2e} "
        f"delta={report['delta']:.2f} pre={report['prehistory_steps']} elapsed={report['elapsed_s']:.2f}s"
    )
    header = (
        f"{'Scenario':26s} {'N':>4s} {'PertWin':>11s} {'OrigWin':>11s} "
        f"{'AllFail':>11s} {'Tie':>11s} {'SurvTier':>9s} {'CostTier':>9s} "
        f"{'SelfFlip':>8s} {'GaugeFlp':>8s} {'RJFlip':>8s}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    def _fmt_cf(cnt: int, frac: float) -> str:
        return f"{cnt:3d}({100.0 * frac:5.1f}%)"

    for sname, sdata in report["scenarios"].items():
        v0 = sdata["v0_summary"]
        c = v0["counts"]
        f = v0["fractions"]
        srj = sdata["self_rejudge"]
        grj = sdata["gauge_rejudge"]
        crj = sdata["cross_policy_rejudge"]
        lines.append(
            f"{sname:26s} {v0['n_samples']:4d} "
            f"{_fmt_cf(c['perturbation_wins'], f['perturbation_wins']):>11s} "
            f"{_fmt_cf(c['original_wins'], f['original_wins']):>11s} "
            f"{_fmt_cf(c['all_failed'], f['all_failed']):>11s} "
            f"{_fmt_cf(c['tie'], f['tie']):>11s} "
            f"{100.0 * v0['survival_tier_frac']:8.1f}% "
            f"{100.0 * v0['cost_tier_frac']:8.1f}% "
            f"{100.0 * srj['rejudge_flip_rate']:7.1f}% "
            f"{100.0 * grj['rejudge_flip_rate']:7.1f}% "
            f"{100.0 * crj['rejudge_flip_rate']:7.1f}%"
        )

    lines.append("-" * len(header))
    ov = report["overall"]
    ov0 = ov["v0_summary"]
    oc = ov0["counts"]
    of = ov0["fractions"]
    lines.append(
        f"{'OVERALL':26s} {ov0['n_samples']:4d} "
        f"{_fmt_cf(oc['perturbation_wins'], of['perturbation_wins']):>11s} "
        f"{_fmt_cf(oc['original_wins'], of['original_wins']):>11s} "
        f"{_fmt_cf(oc['all_failed'], of['all_failed']):>11s} "
        f"{_fmt_cf(oc['tie'], of['tie']):>11s} "
        f"{100.0 * ov0['survival_tier_frac']:8.1f}% "
        f"{100.0 * ov0['cost_tier_frac']:8.1f}% "
        f"{100.0 * ov['self_rejudge_flip_rate']:7.1f}% "
        f"{100.0 * ov['gauge_rejudge_flip_rate']:7.1f}% "
        f"{100.0 * ov['cross_rejudge_flip_rate']:7.1f}%"
    )
    lines.append(
        f"  Gauge symmetry (A vs sign-flipped B): {ov['gauge_rejudge_flip_count']}/{ov['gauge_rejudge_n']} flips "
        f"({100.0 * ov['gauge_rejudge_flip_rate']:.1f}%, max_cost_diff_vs_self={ov['gauge_max_cost_diff']:.3e})"
    )
    lines.append(
        f"  Re-judge transitions ({report['v1_mode']} v0->v1, prefix-reconstructed, mean_orig_drift={ov['mean_orig_action_drift']:.4f}): "
        f"{ov['transition_counts']}"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Zero-update #584 Pillar 3B Hflash action-comparison audit.")
    p.add_argument("--size", type=str, default="tiny", choices=("tiny", "small", "medium", "large"))
    p.add_argument("--n-units", type=int, default=8)
    p.add_argument("--prehistory-steps", type=int, default=16)
    p.add_argument(
        "--prehistory-mode",
        type=str,
        default="pi",
        choices=("pi", "prbs", "random", "confounded_pi", "policy", "zero"),
    )
    p.add_argument("--delta", type=float, default=0.25)
    p.add_argument("--mvs-per-unit", type=int, default=None)
    p.add_argument("--tie-rel-tol", type=float, default=0.01)
    p.add_argument("--tie-abs-tol", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=58401)
    p.add_argument("--v1-mode", type=str, default="independent", choices=("independent", "perturbed"))
    p.add_argument("--v1-perturb-std", type=float, default=0.05)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args(argv)

    report = run_action_compare_audit(
        size=args.size,
        n_units=args.n_units,
        prehistory_steps=args.prehistory_steps,
        prehistory_mode=args.prehistory_mode,
        delta=args.delta,
        mvs_per_unit=args.mvs_per_unit,
        tie_rel_tol=args.tie_rel_tol,
        tie_abs_tol=args.tie_abs_tol,
        seed=args.seed,
        v1_mode=args.v1_mode,
        v1_perturb_std=args.v1_perturb_std,
        device=args.device,
        out=args.out,
    )
    print(format_audit_table(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
