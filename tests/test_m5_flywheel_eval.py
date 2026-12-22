"""Comprehensive tests for the AIO M.5 Three-Metric Flywheel Gate (`aio/m5_search/flywheel_eval.py`).

Uses lightweight test-only fakes for Line A (`fork_search`) and Line B (`twohot_critic`)
strictly inside this test module so Line D has ZERO file overlap with parallel swarm lines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Optional

import pytest
import torch
from torch import nn

from aio.m4.core_v5 import M5Config, M5Policy, export_deploy_state_dict
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_trainer import save_m5_deploy_checkpoint
import aio.m5_search.flywheel_eval as fw
from scripts.eval_m5_flywheel import main as flywheel_cli_main


# ==============================================================================
# Lightweight Test-Only Fakes for Line A (`fork_search`) & Line B (`twohot_critic`)
# ==============================================================================
@dataclass
class _FakeSearchConfig:
    n_candidates: int = 24
    cem_rounds: int = 1
    macro_len: int = 4
    horizon_ticks: int = 48
    gamma: float = 0.985
    delta_scale: float = 0.25
    n_belief_worlds: int = 2
    belief_obs_sigma: float = 0.15
    resample_future_disturbances: bool = True
    n_mc_noise: int = 1
    bootstrap_weight: float = 0.0


@dataclass
class _FakeForkSearchResult:
    best_action: torch.Tensor
    orig_q: torch.Tensor
    best_q: torch.Tensor
    improvement_over_orig: torch.Tensor
    elite_macro: torch.Tensor
    belief_entropy: torch.Tensor
    cand_survived: torch.Tensor
    stats: dict[str, Any] = field(default_factory=dict)


class _FakeSymlogTwoHotValueHead(nn.Module):
    """Test-only fake matching Line B's exact `SymlogTwoHotValueHead` constructor & keys."""

    def __init__(
        self,
        d_ch: int,
        *,
        num_bins: int = 129,
        min_symlog: float = -12.0,
        max_symlog: float = 12.0,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.num_bins = int(num_bins)
        self.min_symlog = float(min_symlog)
        self.max_symlog = float(max_symlog)
        self.hidden_dim = int(hidden_dim)
        self.feat_dim = 6 * self.d_ch + 12
        self.register_buffer("bins", torch.linspace(self.min_symlog, self.max_symlog, self.num_bins))
        self.trunk = nn.Sequential(nn.Linear(self.feat_dim, self.hidden_dim))
        self.logits_head = nn.Linear(self.hidden_dim, self.num_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits_head(self.trunk(x))


def _make_recording_fake_search(
    *,
    action_value: float = 0.0,
    macro_len: int = 2,
    macro_step1_value: float = 0.05,
    gain_per_fork: float = 1.75,
    belief_entropy_val: float = 0.42,
) -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def _fake_search_at_fork(
        policy: M5Policy,
        batch: Any,
        sim_state: Any,
        obs_state: Any = None,
        m5_state: Any = None,
        prev_req: Any = None,
        prior: Any = None,
        dt: Any = None,
        *,
        fork_tick: int = 0,
        cfg: Optional[_FakeSearchConfig] = None,
        unpaired_obs: bool = False,
        search_seed: int = 0,
        calm: bool = False,
        value_head: Optional[Any] = None,
        elite_macro_prev: Optional[torch.Tensor] = None,
        device: Any = None,
    ) -> _FakeForkSearchResult:
        cfg_use = _FakeSearchConfig() if cfg is None else cfg
        calls.append(
            {
                "k": int(fork_tick),
                "frozen_at": batch.meta.get("frozen_at"),
                "frozen_replay_only": batch.meta.get("frozen_replay_only"),
                "n_candidates": cfg_use.n_candidates,
                "horizon_ticks": cfg_use.horizon_ticks,
                "macro_len": cfg_use.macro_len,
                "n_belief_worlds": cfg_use.n_belief_worlds,
                "resample_future_disturbances": cfg_use.resample_future_disturbances,
                "bootstrap_weight": cfg_use.bootstrap_weight,
                "unpaired_obs": bool(unpaired_obs),
                "has_critic": value_head is not None,
                "search_seed": int(search_seed),
                "has_prior": prior is not None,
                "has_dt": dt is not None,
            }
        )
        # Deliberately mutate the passed cloned state to verify live rollout isolation!
        sim_state.u.fill_(9999.0)

        b, m = int(batch.n), int(batch.nmv)
        dev = batch.device
        best_a = torch.full((b, m), float(action_value), device=dev, dtype=torch.float32)
        eff_l = max(1, int(macro_len))
        macro = torch.full((b, eff_l, m), float(action_value), device=dev, dtype=torch.float32)
        if eff_l > 1:
            macro[:, 1:, :] = float(macro_step1_value)
        orig_q = torch.full((b,), -10.0, device=dev, dtype=torch.float32)
        best_q = orig_q + float(gain_per_fork)
        imp = best_q - orig_q
        ent = torch.full((b,), float(belief_entropy_val), device=dev, dtype=torch.float32)
        surv = torch.ones((b, max(1, int(cfg_use.n_candidates))), device=dev, dtype=torch.bool)
        return _FakeForkSearchResult(
            best_action=best_a,
            orig_q=orig_q,
            best_q=best_q,
            improvement_over_orig=imp,
            elite_macro=macro,
            belief_entropy=ent,
            cand_survived=surv,
            stats={"fake": True, "k": int(fork_tick)},
        )

    return _fake_search_at_fork, calls


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


def _make_round(
    label: str,
    *,
    st_loss: float,
    se_loss: float,
    st_safe: float = 100.0,
    se_safe: float = 100.0,
    st_trip_rate: float = 0.0,
    se_trip_rate: float = 0.0,
    st_worst10: Optional[float] = None,
    se_worst10: Optional[float] = None,
    st_ib: float = 75.0,
    se_ib: float = 82.0,
    st_po_full: float = 3.0,
    st_po_late: float = 2.5,
    se_po_full: float = 2.0,
    se_po_late: float = 1.8,
    st_clip_eat: float = 4.0,
    suite_linear_st: Optional[float] = None,
    suite_linear_se: Optional[float] = None,
    extra_suites: Optional[Mapping[str, Mapping[str, float]]] = None,
    include_linear: bool = True,
    protocol: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    lin_st = st_loss if suite_linear_st is None else suite_linear_st
    lin_se = se_loss if suite_linear_se is None else suite_linear_se
    w10_st = st_loss * 1.4 if st_worst10 is None else st_worst10
    w10_se = se_loss * 1.4 if se_worst10 is None else se_worst10
    suites_dict: dict[str, Any] = {}
    if include_linear:
        suites_dict["dev-linear-12x5"] = {
            "student": {"mean_loss": lin_st, "worst10_loss": w10_st, "trip_rate_pct": st_trip_rate},
            "search": {
                "mean_loss": lin_se,
                "worst10_loss": w10_se,
                "trip_rate_pct": se_trip_rate,
                "causal_frozen_verified": True,
                "resample_future_disturbances": True,
            },
        }
    if extra_suites:
        for sname, vals in extra_suites.items():
            is_blind = sname == "dev-blind-12x5"
            se_entry: dict[str, Any] = {
                "mean_loss": float(vals["search"]),
                "unpaired": is_blind,
                "causal_frozen_verified": True,
                "resample_future_disturbances": True,
            }
            if is_blind:
                se_entry["n_belief_worlds"] = 2
            suites_dict[sname] = {
                "student": {"mean_loss": float(vals["student"]), "unpaired": is_blind},
                "search": se_entry,
            }
    out: dict[str, Any] = {
        "label": label,
        "aggregate": {
            "student": {
                "mean_loss": st_loss,
                "worst10_loss": w10_st,
                "p90_loss": w10_st * 0.95,
                "safe_rate_pct": st_safe,
                "trip_rate_pct": st_trip_rate,
                "in_band_pct": st_ib,
                "cmd_tv": 0.12,
                "boundary_push_out_rate_pct": st_po_full,
                "boundary_push_out_rate_384_720_pct": st_po_late,
                "pre_clip_mean_abs": 0.25,
                "post_clip_mean_abs": 0.24,
                "clip_eat_frac_pct": st_clip_eat,
            },
            "search": {
                "mean_loss": se_loss,
                "worst10_loss": w10_se,
                "p90_loss": w10_se * 0.95,
                "safe_rate_pct": se_safe,
                "trip_rate_pct": se_trip_rate,
                "in_band_pct": se_ib,
                "cmd_tv": 0.11,
                "boundary_push_out_rate_pct": se_po_full,
                "boundary_push_out_rate_384_720_pct": se_po_late,
                "pre_clip_mean_abs": 0.22,
                "post_clip_mean_abs": 0.21,
                "clip_eat_frac_pct": 3.0,
                "mean_search_gain_per_fork": max(0.0, st_loss - se_loss) * 0.1,
                "mean_belief_entropy": 0.35,
                "causal_frozen_verified": True,
                "resample_future_disturbances": True,
            },
        },
        "suites": suites_dict,
    }
    if protocol is not None:
        out["protocol"] = dict(protocol)
    return out


_CANONICAL_720_PROTOCOL: dict[str, Any] = {
    "steps": 720,
    "n_scale": 1.0,
    "units": "physical",
    "calm": False,
    "seeds": {"dev-linear-12x5": fw.DEFAULT_REF_PROTOCOL_SEED_LINEAR_12X5},
    "n_units": {"dev-linear-12x5": fw.DEFAULT_REF_PROTOCOL_N_UNITS_LINEAR_12X5},
}


def _tiny_policy(seed: int = 0) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(size="tiny", window=16, patch=8, refresh=4)
    return M5Policy(cfg).eval()


# ==============================================================================
# 1. Three-Metric Flywheel Verdict Unit Tests (a, b, c, d + edge cases)
# ==============================================================================
def test_verdict_case_a_passing_compounding_flywheel() -> None:
    """(a) Passing compounding flywheel on exact 720-step protocol: all 3 metrics PASS & separated verdicts valid."""
    rounds = [
        _make_round("iter_0", st_loss=62.0, se_loss=52.0, st_po_full=4.0, st_po_late=3.5),
        _make_round("iter_25", st_loss=55.0, se_loss=46.0, st_po_full=3.0, st_po_late=2.5),
        _make_round("iter_50", st_loss=48.0, se_loss=41.0, st_po_full=2.2, st_po_late=1.8),
        _make_round("iter_100", st_loss=42.0, se_loss=36.0, st_po_full=1.5, st_po_late=1.2),
    ]
    verdict = fw.compute_flywheel_verdict(rounds, eval_protocol=_CANONICAL_720_PROTOCOL)
    _assert_no_nan_or_inf(verdict)
    _ = json.dumps(verdict, allow_nan=False)

    assert verdict["metric1_pass"] is True
    assert verdict["metric2_pass"] is True
    assert verdict["metric3_pass"] is True
    assert verdict["flywheel_pass"] is True
    assert verdict["status"] == "PASS"

    # Check exact Metric 1 formulas on round 0: search_delta = 52 - 62 = -10, gain_pct = 100 * 10 / 62
    r0 = verdict["rounds"][0]
    assert r0["search_delta"] == pytest.approx(-10.0, abs=1e-9)
    assert r0["search_gain_pct"] == pytest.approx(100.0 * 10.0 / 62.0, abs=1e-9)

    # Check exact Metric 2 transition formulas + descriptive retention_trend_ratio alias:
    # r0->r1: student_delta = 62 - 55 = 7, search_gap = 62 - 52 = 10 => retention_trend_ratio = 0.70
    # r1->r2: student_delta = 55 - 48 = 7, search_gap = 55 - 46 = 9 => retention_trend_ratio = 7/9
    # r2->r3: student_delta = 48 - 42 = 6, search_gap = 48 - 41 = 7 => retention_trend_ratio = 6/7
    tr = verdict["transitions"]
    assert len(tr) == 3
    assert tr[0]["student_delta"] == pytest.approx(7.0, abs=1e-9)
    assert tr[0]["retention_ratio"] == pytest.approx(0.70, abs=1e-9)
    assert tr[0]["retention_trend_ratio"] == pytest.approx(0.70, abs=1e-9)
    assert tr[1]["retention_ratio"] == pytest.approx(7.0 / 9.0, abs=1e-9)
    assert tr[2]["retention_ratio"] == pytest.approx(6.0 / 7.0, abs=1e-9)

    # Check Metric 3 compounding flags
    m3 = verdict["metric3_compounding_progress"]
    assert m3["student_compounding"] is True
    assert m3["search_compounding"] is True
    assert m3["student_monotonic_improving"] is True
    assert m3["search_monotonic_improving"] is True
    assert m3["boundary_controlled"] is True

    # Check verified Hold (63.4517) and OmniPlan @ 4eee8807 (26.4990):
    # On exact 720-step dev-linear-12x5, student 42.0 beats Hold (63.4517) but does NOT beat OmniPlan (26.4990)!
    vr_last = verdict["rounds"][-1]["vs_references"]
    assert vr_last["protocol_exact_match"] is True
    assert vr_last["incomparable_reason"] is None
    assert vr_last["hold_ref"] == pytest.approx(63.4517, abs=1e-4)
    assert vr_last["omniplan_ref"] == pytest.approx(26.4990, abs=1e-4)
    assert vr_last["student_beats_hold"] is True
    assert vr_last["student_beats_omniplan"] is False
    assert vr_last["search_beats_omniplan"] is False
    assert vr_last["student_vs_hold_delta"] == pytest.approx(42.0 - 63.4517, abs=1e-9)
    assert vr_last["student_vs_omniplan_delta"] == pytest.approx(42.0 - 26.4990, abs=1e-9)

    # Check three cleanly separated verdicts
    v_sep = verdict["verdicts"]
    assert v_sep["search_improves_control"]["pass"] is True
    assert v_sep["student_independent_progress"]["pass"] is True
    assert v_sep["vs_public_omniplan"]["comparable"] is True
    assert v_sep["vs_public_omniplan"]["status"] == "BELOW_OMNIPLAN"
    assert "descriptive trend ratio" in v_sep["student_independent_progress"]["attribution_caveat"]
    assert "NOT standalone causal proof" in v_sep["student_independent_progress"]["attribution_caveat"]

    # Check Markdown table renders both verified baselines, separated verdicts & caveats cleanly
    md = fw.format_flywheel_markdown(verdict)
    assert "**PASS**" in md
    assert "63.4517" in md
    assert "26.4990" in md
    assert "AIO M.2.30M.OmniPlan" in md
    assert "BELOW_OMNIPLAN" in md
    assert "Attribution Caveat" in md
    assert "iter_100" in md


def test_verdict_case_b_failed_metric1_search_does_not_beat_student() -> None:
    """(b) Failed Metric 1: search does not reduce loss (or reduces safe_rate_pct) -> FAIL."""
    # (b1) Search worse than student
    rounds_worse_loss = [
        _make_round("iter_0", st_loss=58.0, se_loss=60.5),
        _make_round("iter_25", st_loss=54.0, se_loss=55.0),
    ]
    v1 = fw.compute_flywheel_verdict(rounds_worse_loss)
    assert v1["metric1_pass"] is False
    assert v1["flywheel_pass"] is False
    assert v1["status"] == "FAIL"
    assert len(v1["metric1_search_gain"]["failure_reasons"]) >= 1

    # (b2) Search reduces loss slightly, BUT degrades safe_rate_pct (100% -> 87.5%)
    rounds_unsafe = [
        _make_round("iter_0", st_loss=60.0, se_loss=52.0, st_safe=100.0, se_safe=87.5),
        _make_round("iter_25", st_loss=54.0, se_loss=47.0, st_safe=100.0, se_safe=100.0),
    ]
    v2 = fw.compute_flywheel_verdict(rounds_unsafe)
    assert v2["metric1_pass"] is False
    assert v2["flywheel_pass"] is False
    assert any("safe_rate_pct" in r for r in v2["metric1_search_gain"]["failure_reasons"])


def test_verdict_case_c_failed_metric2_no_distillation_retention() -> None:
    """(c) Failed Metric 2: search beats student strongly, but pure-neural student doesn't retain gains -> FAIL."""
    rounds = [
        _make_round("iter_0", st_loss=60.0, se_loss=45.0),
        _make_round("iter_25", st_loss=59.5, se_loss=44.0),  # retention = 0.5 / 15 = 3.3%
        _make_round("iter_50", st_loss=59.2, se_loss=43.0),  # retention = 0.3 / 15.5 = 1.9%
    ]
    v = fw.compute_flywheel_verdict(rounds)
    assert v["metric1_pass"] is True
    assert v["metric2_pass"] is False
    assert v["flywheel_pass"] is False
    assert v["status"] == "FAIL"
    assert v["metric2_distill_retention"]["mean_retention_ratio"] < 0.20


def test_verdict_case_d_failed_metric3_stall_and_search_regression() -> None:
    """(d) Failed Metric 3: student improves once then stalls while search regresses -> FAIL."""
    rounds = [
        _make_round("iter_0", st_loss=62.0, se_loss=52.0),
        _make_round("iter_25", st_loss=56.0, se_loss=50.0),  # student gained 6 (60% retention!)
        _make_round("iter_50", st_loss=56.0, se_loss=53.0),  # student stalled, search regressed 52 -> 53
    ]
    v = fw.compute_flywheel_verdict(rounds)
    assert v["metric1_pass"] is True  # search still < student in every round (52<62, 50<56, 53<56)
    assert v["metric2_pass"] is True  # mean retention = (0.60 + 0.0)/2 = 30% >= 20%
    assert v["metric3_pass"] is False
    assert v["flywheel_pass"] is False
    assert v["status"] == "FAIL"
    assert v["metric3_compounding_progress"]["search_compounding"] is False
    assert v["metric3_compounding_progress"]["student_not_stalled"] is False


def test_verdict_metric3_fails_on_excessive_boundary_push_out() -> None:
    """Metric 3 must FAIL when final student boundary_push_out_rate_pct >= 15% even if losses decrease."""
    rounds = [
        _make_round("iter_0", st_loss=62.0, se_loss=52.0, st_po_full=8.0, st_po_late=9.0),
        _make_round("iter_25", st_loss=54.0, se_loss=46.0, st_po_full=12.0, st_po_late=18.5),
    ]
    v = fw.compute_flywheel_verdict(rounds)
    assert v["metric1_pass"] is True
    assert v["metric2_pass"] is True
    assert v["metric3_pass"] is False
    assert v["flywheel_pass"] is False
    assert v["metric3_compounding_progress"]["boundary_controlled"] is False


# ==============================================================================
# 2. Exact #584 Boundary Push-Out & Clip Telemetry Accuracy Tests
# ==============================================================================
def test_boundary_push_out_and_clip_metrics_exact_formula() -> None:
    """Verify exact `#584` formula: alive writable `(z<1e-5 & a<-1e-5) | (z>1-1e-5 & a>1e-5)`."""
    # Shape: (T=4, B=1, M=4)
    z = torch.tensor(
        [
            [[0.0, 1.0, 0.0, 0.5]],          # t=0: lo-rail push, hi-rail push, lo-rail inward, interior
            [[5e-6, 1.0 - 5e-6, 0.5, 0.0]],  # t=1: lo-rail push, hi-rail inward, interior, lo-rail tiny a
            [[0.0, 1.0, 0.5, 1.0]],          # t=2: push, push, interior, push-but-not-writable
            [[0.0, 1.0, 0.0, 1.0]],          # t=3: unit dead (alive_writable=False) -> must be excluded!
        ],
        dtype=torch.float64,
    )
    a_pre = torch.tensor(
        [
            [[-0.8, 0.6, 0.4, 0.2]],         # t=0: push, push, inward, interior
            [[-0.5, -0.5, 0.0, -5e-6]],      # t=1: push, inward, zero, |a| <= 1e-5 (NOT push)
            [[-1.0, 1.0, 0.2, 0.9]],         # t=2: push, push, interior, masked-out
            [[-1.0, 1.0, -1.0, 1.0]],        # t=3: dead unit (excluded)
        ],
        dtype=torch.float64,
    )
    # Rail clipping zeroes out push-out moves at z=0 / z=1, keeps inward & interior moves intact
    a_post = torch.tensor(
        [
            [[0.0, 0.0, 0.4, 0.2]],
            [[0.0, -0.5, 0.0, 0.0]],
            [[0.0, 0.0, 0.2, 0.0]],
            [[0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    alive_writable = torch.tensor(
        [
            [[True, True, True, True]],
            [[True, True, True, True]],
            [[True, True, True, False]],     # 3 writable
            [[False, False, False, False]],  # 0 alive writable
        ],
        dtype=torch.bool,
    )

    # Full [0, 4): 4 + 4 + 3 + 0 = 11 alive writable ticks
    # Push-outs: t=0 has 2, t=1 has 1, t=2 has 2, t=3 has 0 => 5 / 11
    m_full = fw.compute_boundary_and_clip_metrics(
        z_pos=z, a_pre=a_pre, a_post=a_post, alive_writable=alive_writable, start_tick=0, end_tick=4
    )
    assert m_full["n_alive_writable"] == 11
    assert m_full["n_boundary_push_out"] == 5
    assert m_full["boundary_push_out_rate_pct"] == pytest.approx(100.0 * 5.0 / 11.0, abs=1e-9)

    expected_pre_sum = (0.8 + 0.6 + 0.4 + 0.2) + (0.5 + 0.5 + 0.0 + 5e-6) + (1.0 + 1.0 + 0.2)
    expected_post_sum = (0.4 + 0.2) + 0.5 + 0.2
    expected_eaten = expected_pre_sum - expected_post_sum
    assert m_full["pre_clip_mean_abs"] == pytest.approx(expected_pre_sum / 11.0, abs=1e-9)
    assert m_full["post_clip_mean_abs"] == pytest.approx(expected_post_sum / 11.0, abs=1e-9)
    assert m_full["clip_eat_frac_pct"] == pytest.approx(100.0 * expected_eaten / expected_pre_sum, abs=1e-7)

    # Late slice [2, 4): 3 alive writable ticks, 2 push-outs => 66.666...%
    m_late = fw.compute_boundary_and_clip_metrics(
        z_pos=z, a_pre=a_pre, a_post=a_post, alive_writable=alive_writable, start_tick=2, end_tick=4
    )
    assert m_late["n_alive_writable"] == 3
    assert m_late["n_boundary_push_out"] == 2
    assert m_late["boundary_push_out_rate_pct"] == pytest.approx(100.0 * 2.0 / 3.0, abs=1e-9)


def test_boundary_push_out_detected_on_real_hflash_rollout() -> None:
    """A policy forced to slam MV to the lower rail (`mu = -1.0`) must register positive push-out & clip-eat."""
    batch = build_dev_diag_batch("dev-linear-12x5", n_scale=0.1, steps=32, device="cpu")
    pol_slam = _tiny_policy(seed=11)
    with torch.no_grad():
        # Force deterministic rail-slamming output via large negative bias on the final head
        orig_step = pol_slam.step_act

        def _slam_step_act(obs_step: Any, prior: Any, dt: Any, state: Any = None, **kw: Any) -> Any:
            mu, log_std, nxt = orig_step(obs_step, prior, dt, state, **kw)
            return torch.full_like(mu, -1.0), log_std, nxt

        pol_slam.step_act = _slam_step_act  # type: ignore[method-assign]

    res_slam = fw.eval_student_pure_neural(pol_slam, batch, steps=32, units="physical", device="cpu", calm=True)
    _assert_no_nan_or_inf(res_slam)
    assert res_slam["n_alive_writable_ticks"] > 0
    assert res_slam["boundary_push_out_rate_pct"] > 0.0
    assert res_slam["boundary_push_out_rate_384_720_pct"] > 0.0
    assert res_slam["clip_eat_frac_pct"] > 0.0
    assert res_slam["pre_clip_mean_abs"] > res_slam["post_clip_mean_abs"]

    # Contrast: a zero-move policy must have EXACTLY 0.0% boundary push-out and 0.0% clip-eat
    pol_zero = _tiny_policy(seed=12)
    with torch.no_grad():
        orig_step_z = pol_zero.step_act

        def _zero_step_act(obs_step: Any, prior: Any, dt: Any, state: Any = None, **kw: Any) -> Any:
            mu, log_std, nxt = orig_step_z(obs_step, prior, dt, state, **kw)
            return torch.zeros_like(mu), log_std, nxt

        pol_zero.step_act = _zero_step_act  # type: ignore[method-assign]

    res_zero = fw.eval_student_pure_neural(pol_zero, batch, steps=32, units="physical", device="cpu", calm=True)
    assert res_zero["boundary_push_out_rate_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_zero["boundary_push_out_rate_384_720_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_zero["clip_eat_frac_pct"] == pytest.approx(0.0, abs=1e-12)


# ==============================================================================
# 3. End-to-End Student + Mocked Search on Real DEV Suites (Causal & POMDP)
# ==============================================================================
def test_end_to_end_student_and_mocked_search_linear_wired_and_blind(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end eval on `dev-linear-12x5`, `dev-wired-normal-12x5`, and `dev-blind-12x5` (`steps=32, n_scale=0.1`)."""
    fake_fn, calls = _make_recording_fake_search(
        action_value=0.0, macro_len=2, macro_step1_value=0.04, gain_per_fork=2.5, belief_entropy_val=0.61
    )
    monkeypatch.setattr(fw, "SearchConfig", _FakeSearchConfig)
    monkeypatch.setattr(fw, "search_at_fork", fake_fn)

    policy = _tiny_policy(seed=7)

    # 1. Paired linear suite: exact same ProcessBatch in both modes
    batch_lin = build_dev_diag_batch("dev-linear-12x5", n_scale=0.1, steps=32, device="cpu")
    st_res = fw.eval_student_pure_neural(policy, batch_lin, steps=32, units="physical", device="cpu")
    se_res = fw.eval_search_augmented(
        policy,
        batch_lin,
        steps=32,
        search_candidates=8,
        search_horizon=12,
        search_stride=4,
        macro_len=2,
        units="physical",
        device="cpu",
    )

    for res in (st_res, se_res):
        _assert_no_nan_or_inf(res)
        _ = json.dumps(res, allow_nan=False)
        for req_key in (
            "mean_loss",
            "in_band_pct",
            "safe_rate_pct",
            "cmd_tv",
            "boundary_push_out_rate_pct",
            "boundary_push_out_rate_384_720_pct",
            "pre_clip_mean_abs",
            "post_clip_mean_abs",
            "clip_eat_frac_pct",
        ):
            assert req_key in res and res[req_key] is not None

    assert st_res["search_used"] is False
    assert st_res["privileged"] is False
    assert se_res["search_used"] is True
    assert se_res["causal_frozen_verified"] is True
    assert se_res["resample_future_disturbances"] is True
    assert se_res["n_belief_worlds"] == 1
    assert se_res["mean_search_gain_per_fork"] == pytest.approx(2.5, abs=1e-6)
    assert se_res["mean_belief_entropy"] == pytest.approx(0.61, abs=1e-6)
    assert se_res["n_fork_calls"] == len(calls) > 0

    # Strict causal zero-future-leakage verified on every fork call!
    seeds_seen: set[int] = set()
    for c in calls:
        assert c["frozen_at"] == c["k"]
        assert c["frozen_replay_only"] is True
        assert c["resample_future_disturbances"] is True
        assert c["horizon_ticks"] == 12
        assert c["n_belief_worlds"] == 1
        assert c["unpaired_obs"] is False
        assert c["bootstrap_weight"] == pytest.approx(0.0)
        assert c["has_prior"] is True
        assert c["has_dt"] is True
        assert c["k"] % 4 == 0
        seeds_seen.add(c["search_seed"])
    assert len(seeds_seen) == len(calls)

    # 2. Blind suite (`dev-blind-12x5`): MUST automatically use POMDP belief-set worlds (n_belief_worlds >= 2)
    calls.clear()
    batch_blind = build_dev_diag_batch("dev-blind-12x5", n_scale=0.1, steps=32, device="cpu")
    se_blind = fw.eval_search_augmented(
        policy,
        batch_blind,
        steps=32,
        search_candidates=8,
        search_horizon=12,
        search_stride=8,
        units="physical",
        device="cpu",
    )
    _assert_no_nan_or_inf(se_blind)
    assert se_blind["unpaired"] is True
    assert se_blind["n_belief_worlds"] >= 2
    assert len(calls) > 0
    for c in calls:
        assert c["frozen_at"] == c["k"]
        assert c["resample_future_disturbances"] is True
        assert c["n_belief_worlds"] >= 2
        assert c["unpaired_obs"] is True

    # 3. Wired suite (`dev-wired-normal-12x5`): student & search both run cleanly without NaNs
    batch_wired = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=0.1, steps=32, device="cpu")
    st_wired = fw.eval_student_pure_neural(policy, batch_wired, steps=32, units="physical", device="cpu")
    se_wired = fw.eval_search_augmented(
        policy, batch_wired, steps=32, search_candidates=4, search_horizon=8, search_stride=8, device="cpu"
    )
    _assert_no_nan_or_inf(st_wired)
    _assert_no_nan_or_inf(se_wired)
    assert st_wired["wired"] is True
    assert se_wired["wired"] is True


# ==============================================================================
# 4. Checkpoint Auto-Discovery, Full-Checkpoint Critic Loading & CLI End-to-End
# ==============================================================================
def test_checkpoint_discovery_and_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify numeric checkpoint discovery, deploy+full checkpoint loading, JSON schema & CLI."""
    # Register fake modules cleanly via monkeypatch in sys.modules to test lazy locked import resolution too
    fake_fn, calls = _make_recording_fake_search(action_value=0.0, gain_per_fork=1.2, belief_entropy_val=0.33)
    fake_fork_mod = types.ModuleType("aio.m5_search.fork_search")
    fake_fork_mod.SearchConfig = _FakeSearchConfig  # type: ignore[attr-defined]
    fake_fork_mod.ForkSearchResult = _FakeForkSearchResult  # type: ignore[attr-defined]
    fake_fork_mod.search_at_fork = fake_fn  # type: ignore[attr-defined]

    fake_critic_mod = types.ModuleType("aio.m5_search.twohot_critic")
    fake_critic_mod.SymlogTwoHotValueHead = _FakeSymlogTwoHotValueHead  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "aio.m5_search.fork_search", fake_fork_mod)
    monkeypatch.setitem(sys.modules, "aio.m5_search.twohot_critic", fake_critic_mod)
    monkeypatch.setattr(fw, "SearchConfig", None)
    monkeypatch.setattr(fw, "search_at_fork", None)
    monkeypatch.setattr(fw, "SymlogTwoHotValueHead", None)

    run_dir = tmp_path / "run_flywheel"
    run_dir.mkdir()

    # Create checkpoints across non-lexicographic iteration numbers: 0, 25, 100
    pol0 = _tiny_policy(seed=100)
    pol25 = _tiny_policy(seed=101)
    pol100 = _tiny_policy(seed=102)
    critic25 = _FakeSymlogTwoHotValueHead(d_ch=pol25.cfg.d_ch, num_bins=33, min_symlog=-8.0, max_symlog=8.0, hidden_dim=64)

    # iter 0: deploy-only actor_iter0.pt
    save_m5_deploy_checkpoint(run_dir / "actor_iter0.pt", pol0, step_idx=0)
    # iter 25: full checkpoint ckpt_iter25.pt WITH critic weights & NO explicit critic_cfg (tests state_dict inference!)
    save_m5_deploy_checkpoint(run_dir / "actor_iter25.pt", pol25, step_idx=25)
    torch.save(
        {
            "iter": 25,
            "config": pol25.cfg.to_dict(),
            "ema_state_dict": export_deploy_state_dict(pol25),
            "value_head_state_dict": critic25.state_dict(),
        },
        run_dir / "ckpt_iter25.pt",
    )
    # iter 100: deploy-only actor_iter100.pt (must sort AFTER 25, NOT before 25!)
    save_m5_deploy_checkpoint(run_dir / "actor_iter100.pt", pol100, step_idx=100)

    discovered = fw.discover_run_checkpoints(run_dir)
    assert [p.name for p in discovered] == ["actor_iter0.pt", "ckpt_iter25.pt", "actor_iter100.pt"]

    # Confirm critic loads from ckpt_iter25.pt with inferred num_bins/min_symlog/max_symlog/hidden_dim
    loaded25 = fw.load_flywheel_checkpoint(run_dir / "ckpt_iter25.pt", device="cpu")
    assert isinstance(loaded25.policy, M5Policy)
    assert isinstance(loaded25.critic, _FakeSymlogTwoHotValueHead)
    assert loaded25.critic.num_bins == 33
    assert loaded25.critic.hidden_dim == 64
    assert loaded25.critic.min_symlog == pytest.approx(-8.0)
    assert loaded25.critic.max_symlog == pytest.approx(8.0)
    assert loaded25.meta["has_critic"] is True
    assert loaded25.meta["checkpoint_step"] == 25

    # Run CLI end-to-end with --run-dir, --out-json, --out-md on small dev-linear-12x5
    out_json = tmp_path / "flywheel_report.json"
    out_md = tmp_path / "flywheel_verdict.md"
    rc = flywheel_cli_main(
        [
            "--run-dir",
            str(run_dir),
            "--suites",
            "dev-linear-12x5",
            "--steps",
            "32",
            "--n-scale",
            "0.1",
            "--search-candidates",
            "4",
            "--search-horizon",
            "8",
            "--search-stride",
            "8",
            "--device",
            "cpu",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    # Verify strict RFC-8259 JSON parsing & exact schema
    raw_txt = out_json.read_text(encoding="utf-8")
    payload = json.loads(raw_txt)
    _assert_no_nan_or_inf(payload)
    _ = json.dumps(payload, allow_nan=False)

    assert payload["schema"] == fw.SCHEMA_VERSION
    assert payload["pure_dev_only"] is True
    assert payload["frozen_eval_touched"] is False
    assert payload["anti_overfit_audit"]["disjoint_from_frozen_h5_suites"] is True
    assert payload["anti_overfit_audit"]["disjoint_from_frozen_eval_mech_20"] is True
    assert len(payload["rounds"]) == 3
    assert [r["checkpoint_step"] for r in payload["rounds"]] == [0, 25, 100]
    assert payload["rounds"][1]["has_critic"] is True
    assert any(c["has_critic"] and c["bootstrap_weight"] == pytest.approx(1.0) for c in calls)
    assert any((not c["has_critic"]) and c["bootstrap_weight"] == pytest.approx(0.0) for c in calls)

    verdict = payload["verdict"]
    for k in (
        "flywheel_pass",
        "status",
        "metric1_pass",
        "metric2_pass",
        "metric3_pass",
        "metric1_search_gain",
        "metric2_distill_retention",
        "metric3_compounding_progress",
        "references",
        "verdicts",
        "attribution_caveat",
        "blind_attribution_note",
        "rounds",
        "transitions",
    ):
        assert k in verdict
    assert verdict["references"]["hold_ref"] == pytest.approx(63.4517, abs=1e-4)
    assert verdict["references"]["omniplan_ref"] == pytest.approx(26.4990, abs=1e-4)
    # Shrunk/shortened CLI run (--steps 32 --n-scale 0.1) MUST be flagged incomparable vs 720/1.0 constants!
    assert verdict["references"]["protocol_exact_match"] is False
    assert verdict["references"]["incomparable_reason"] is not None
    assert verdict["verdicts"]["vs_public_omniplan"]["comparable"] is False
    assert verdict["verdicts"]["vs_public_omniplan"]["status"] == "INCOMPARABLE"
    assert verdict["rounds"][-1]["vs_references"]["student_beats_omniplan"] is None
    assert verdict["rounds"][-1]["vs_references"]["search_beats_omniplan"] is None
    assert verdict["rounds"][-1]["vs_references"]["student_beats_hold"] is None
    assert verdict["rounds"][-1]["vs_references"]["search_beats_hold"] is None

    md_txt = out_md.read_text(encoding="utf-8")
    assert "Three-Metric Flywheel Gate" in md_txt
    assert "INCOMPARABLE" in md_txt
    assert "incomp." in md_txt
    assert "Hold" in md_txt and "AIO M.2.30M.OmniPlan" in md_txt


# ==============================================================================
# 5. #591 Scientific Baseline, Protocol-Matching Guard & Conclusion Boundaries
# ==============================================================================
def test_verified_default_constants_and_provenance() -> None:
    """Verify live public OmniPlan @ 4eee8807 constant (26.4990) & Hold constant (63.4517)."""
    assert fw.DEFAULT_OMNIPLAN_REF_LINEAR_12X5 == pytest.approx(26.4990, abs=1e-4)
    assert fw.DEFAULT_HOLD_REF_LINEAR_12X5 == pytest.approx(63.4517, abs=1e-4)
    assert "4eee8807456bc75cdd08a19050b1fedbe7ca795e" in fw.DEFAULT_OMNIPLAN_PROVENANCE
    assert "920720101" in fw.DEFAULT_OMNIPLAN_PROVENANCE


def test_591_counterexample_exact_720_vs_omniplan() -> None:
    """Exact 720-step n_scale=1.0 dev-linear-12x5: 35.0 does NOT beat 26.4990; 22.0 DOES beat 26.4990."""
    # Counterexample from #591: student loss 35.0 falsely beat old stale 44.77, MUST fail against 26.4990
    rounds_35 = [
        _make_round("iter_0", st_loss=48.0, se_loss=40.0),
        _make_round("iter_100", st_loss=35.0, se_loss=30.0),
    ]
    v35 = fw.compute_flywheel_verdict(rounds_35, eval_protocol=_CANONICAL_720_PROTOCOL)
    _assert_no_nan_or_inf(v35)
    vr35 = v35["rounds"][-1]["vs_references"]
    assert vr35["protocol_exact_match"] is True
    assert vr35["incomparable_reason"] is None
    assert vr35["student_beats_omniplan"] is False
    assert vr35["search_beats_omniplan"] is False
    assert vr35["student_beats_hold"] is True
    assert vr35["student_vs_omniplan_delta"] == pytest.approx(35.0 - 26.4990, abs=1e-6)
    assert v35["verdicts"]["vs_public_omniplan"]["comparable"] is True
    assert v35["verdicts"]["vs_public_omniplan"]["status"] == "BELOW_OMNIPLAN"

    # Search-only beats OmniPlan (student 29.0 > 26.4990, search 24.0 < 26.4990)
    rounds_se_only = [
        _make_round("iter_0", st_loss=38.0, se_loss=30.0),
        _make_round("iter_100", st_loss=29.0, se_loss=24.0),
    ]
    v_se = fw.compute_flywheel_verdict(rounds_se_only, eval_protocol=_CANONICAL_720_PROTOCOL)
    assert v_se["rounds"][-1]["vs_references"]["student_beats_omniplan"] is False
    assert v_se["rounds"][-1]["vs_references"]["search_beats_omniplan"] is True
    assert v_se["verdicts"]["vs_public_omniplan"]["status"] == "SEARCH_ONLY_BEATS_OMNIPLAN"

    # Genuine win: student loss 22.0 < 26.4990 on exact 720-step n_scale=1.0 dev-linear-12x5
    rounds_22 = [
        _make_round("iter_0", st_loss=36.0, se_loss=28.0),
        _make_round("iter_100", st_loss=22.0, se_loss=19.0),
    ]
    v22 = fw.compute_flywheel_verdict(rounds_22, eval_protocol=_CANONICAL_720_PROTOCOL)
    vr22 = v22["rounds"][-1]["vs_references"]
    assert vr22["protocol_exact_match"] is True
    assert vr22["incomparable_reason"] is None
    assert vr22["student_beats_omniplan"] is True
    assert vr22["search_beats_omniplan"] is True
    assert vr22["student_vs_omniplan_delta"] == pytest.approx(22.0 - 26.4990, abs=1e-6)
    assert v22["verdicts"]["vs_public_omniplan"]["status"] == "STUDENT_BEATS_OMNIPLAN"


@pytest.mark.parametrize(
    "bad_proto,expected_token",
    [
        ({"steps": 384, "n_scale": 1.0, "units": "physical", "calm": False}, "steps=384"),
        ({"steps": 720, "n_scale": 0.5, "units": "physical", "calm": False}, "n_scale=0.5"),
        ({"steps": 720, "n_scale": 1.0, "units": "normalized", "calm": False}, "units='normalized'"),
        ({"steps": 720, "n_scale": 1.0, "units": "physical", "calm": True}, "calm=True"),
        (
            {"steps": 720, "n_scale": 1.0, "units": "physical", "calm": False, "seed": 920720999},
            "seed=920720999",
        ),
        (None, "unknown"),
    ],
)
def test_strict_protocol_guard_forbids_incomparable_beats_omniplan(
    bad_proto: Optional[dict[str, Any]],
    expected_token: str,
) -> None:
    """Shrunk, shortened, non-physical, calm, wrong-seed, or unknown protocols NEVER emit beats_omniplan=True."""
    # Even with tiny student loss 12.0 << 26.4990, guard must refuse comparison!
    rounds = [
        _make_round("iter_0", st_loss=18.0, se_loss=14.0),
        _make_round("iter_50", st_loss=12.0, se_loss=10.0),
    ]
    v = fw.compute_flywheel_verdict(rounds, eval_protocol=bad_proto)
    _assert_no_nan_or_inf(v)
    vr = v["rounds"][-1]["vs_references"]
    assert vr["protocol_exact_match"] is False
    assert vr["incomparable_reason"] is not None
    assert expected_token in vr["incomparable_reason"]
    assert vr["student_beats_omniplan"] is None
    assert vr["search_beats_omniplan"] is None
    assert vr["student_beats_hold"] is None
    assert vr["search_beats_hold"] is None
    assert vr["student_vs_omniplan_delta"] is None
    assert vr["student_vs_hold_delta"] is None
    assert v["verdicts"]["vs_public_omniplan"]["comparable"] is False
    assert v["verdicts"]["vs_public_omniplan"]["status"] == "INCOMPARABLE"

    md = fw.format_flywheel_markdown(v)
    txt = fw.format_flywheel_terminal_table(v)
    assert "INCOMPARABLE" in md and "incomp." in md
    assert "INCOMPARABLE" in txt and "incomp." in txt


def test_multi_suite_never_compares_aggregate_against_single_suite_constant() -> None:
    """Multi-suite runs without dev-linear-12x5 are incomparable; with dev-linear-12x5 compare ONLY dev-linear-12x5."""
    # (1) Multi-suite WITHOUT dev-linear-12x5 -> strictly incomparable against default constants
    rounds_no_lin = [
        _make_round(
            "iter_0",
            st_loss=15.0,
            se_loss=12.0,
            include_linear=False,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 16.0, "search": 13.0},
                "dev-fault-12x5": {"student": 14.0, "search": 11.0},
            },
        ),
        _make_round(
            "iter_50",
            st_loss=11.0,
            se_loss=9.0,
            include_linear=False,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 12.0, "search": 10.0},
                "dev-fault-12x5": {"student": 10.0, "search": 8.0},
            },
        ),
    ]
    v_no_lin = fw.compute_flywheel_verdict(rounds_no_lin, eval_protocol=_CANONICAL_720_PROTOCOL)
    vr_nl = v_no_lin["rounds"][-1]["vs_references"]
    assert vr_nl["protocol_exact_match"] is False
    assert vr_nl["student_beats_omniplan"] is None
    assert vr_nl["student_beats_hold"] is None

    # (2) Multi-suite WITH dev-linear-12x5 where aggregate (20.0) < 26.4990, BUT dev-linear-12x5 (30.0) > 26.4990!
    rounds_mixed = [
        _make_round(
            "iter_0",
            st_loss=25.0,
            se_loss=22.0,
            suite_linear_st=36.0,
            suite_linear_se=32.0,
            extra_suites={"dev-wired-normal-12x5": {"student": 14.0, "search": 12.0}},
        ),
        _make_round(
            "iter_50",
            st_loss=20.0,
            se_loss=18.0,
            suite_linear_st=30.0,
            suite_linear_se=28.0,
            extra_suites={"dev-wired-normal-12x5": {"student": 10.0, "search": 8.0}},
        ),
    ]
    v_mix = fw.compute_flywheel_verdict(rounds_mixed, eval_protocol=_CANONICAL_720_PROTOCOL)
    vr_mix = v_mix["rounds"][-1]["vs_references"]
    assert vr_mix["ref_suite"] == "dev-linear-12x5"
    assert vr_mix["protocol_exact_match"] is True
    assert vr_mix["student_loss_ref_suite"] == pytest.approx(30.0)
    assert vr_mix["student_beats_omniplan"] is False
    assert vr_mix["per_suite"]["dev-linear-12x5"]["student_beats_omniplan"] is False
    assert vr_mix["per_suite"]["dev-wired-normal-12x5"]["student_beats_omniplan"] is None
    assert vr_mix["per_suite"]["dev-wired-normal-12x5"]["protocol_exact_match"] is False


def test_baseline_json_loader_per_suite_matched_and_mismatched(tmp_path: Path) -> None:
    """Verified dev_diag_720 baseline JSON enables exact apples-to-apples multi-suite comparison and blocks mismatches."""
    # Construct a realistic dev_diag_720 JSON report at steps=384, n_scale=0.5 (including dev-blind-12x5 arms.no_probe)
    diag_payload = {
        "schema": "aio-dev-720-diag/1.0",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": {
            "name": "AIO M.2.30M.OmniPlan",
            "class": "AIOM2Controller",
            "source": "M3rcyzzz/AIO1@4eee8807",
        },
        "config": {
            "suites": ["dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5"],
            "steps": 384,
            "n_scale": 0.5,
            "units": "physical",
            "calm": False,
        },
        "suites": {
            "dev-linear-12x5": {"n_units": 8, "steps": 384, "seed": 920720101, "full_horizon_mean_loss": 25.0},
            "dev-wired-normal-12x5": {"n_units": 8, "steps": 384, "seed": 920720701, "full_horizon_mean_loss": 32.0},
            "dev-blind-12x5": {
                "kind": "blind_counterfactual",
                "n_units": 8,
                "steps": 384,
                "seed": 920720601,
                "arms": {
                    "real_history": {"full_horizon_mean_loss": 18.0},
                    "no_probe": {"full_horizon_mean_loss": 40.0},
                    "allow_probe": {"full_horizon_mean_loss": 29.0},
                },
            },
        },
    }
    base_path = tmp_path / "omniplan_384_half.json"
    base_path.write_text(json.dumps(diag_payload), encoding="utf-8")

    parsed = fw.load_baseline_references_from_json(base_path)
    assert parsed["omniplan_suite_refs"] == {
        "dev-linear-12x5": pytest.approx(25.0),
        "dev-wired-normal-12x5": pytest.approx(32.0),
        "dev-blind-12x5": pytest.approx(40.0),  # MUST use cold-start no_probe arm!
    }
    assert parsed["omniplan_protocol"]["steps"] == 384
    assert parsed["omniplan_protocol"]["n_scale"] == pytest.approx(0.5)

    rounds = [
        _make_round(
            "iter_0",
            st_loss=38.0,
            se_loss=33.0,
            suite_linear_st=30.0,
            suite_linear_se=26.0,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 38.0, "search": 33.0},
                "dev-blind-12x5": {"student": 46.0, "search": 40.0},
            },
        ),
        _make_round(
            "iter_50",
            st_loss=29.0,
            se_loss=25.0,
            suite_linear_st=22.0,
            suite_linear_se=19.0,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 30.0, "search": 26.0},
                "dev-blind-12x5": {"student": 35.0, "search": 30.0},
            },
        ),
    ]

    # (1) Matching eval protocol (384, n_scale=0.5) -> apples-to-apples on ALL 3 suites!
    matched_proto = {
        "steps": 384,
        "n_scale": 0.5,
        "units": "physical",
        "calm": False,
        "seeds": {
            "dev-linear-12x5": 920720101,
            "dev-wired-normal-12x5": 920720701,
            "dev-blind-12x5": 920720601,
        },
    }
    v_ok = fw.compute_flywheel_verdict(
        rounds,
        omniplan_suite_refs=parsed["omniplan_suite_refs"],
        baseline_protocol=parsed["omniplan_protocol"],
        eval_protocol=matched_proto,
        omniplan_provenance=parsed["omniplan_provenance"],
    )
    _assert_no_nan_or_inf(v_ok)
    vr_ok = v_ok["rounds"][-1]["vs_references"]
    assert vr_ok["protocol_exact_match"] is True
    assert vr_ok["omniplan_comparable"] is True
    assert vr_ok["student_beats_omniplan"] is True
    assert vr_ok["matched_suites"] == ["dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5"]
    assert vr_ok["per_suite"]["dev-blind-12x5"]["omniplan_ref"] == pytest.approx(40.0)
    assert vr_ok["per_suite"]["dev-blind-12x5"]["student_beats_omniplan"] is True
    # Default Hold (720/1.0 constant) was NOT matched at 384/0.5 -> Hold stays None!
    assert vr_ok["hold_comparable"] is False
    assert vr_ok["student_beats_hold"] is None
    assert v_ok["verdicts"]["vs_public_omniplan"]["status"] == "STUDENT_BEATS_OMNIPLAN"
    assert v_ok["verdicts"]["vs_public_omniplan"]["all_comparable_suites_student_beats_omniplan"] is True

    # (2) Mismatched eval protocol (720, n_scale=1.0 vs 384, n_scale=0.5 baseline JSON) -> INCOMPARABLE!
    v_bad = fw.compute_flywheel_verdict(
        rounds,
        omniplan_suite_refs=parsed["omniplan_suite_refs"],
        baseline_protocol=parsed["omniplan_protocol"],
        eval_protocol=_CANONICAL_720_PROTOCOL,
    )
    vr_bad = v_bad["rounds"][-1]["vs_references"]
    assert vr_bad["protocol_exact_match"] is False
    assert vr_bad["student_beats_omniplan"] is None
    assert vr_bad["search_beats_omniplan"] is None
    assert "protocol mismatch" in str(vr_bad["incomparable_reason"])
    assert v_bad["verdicts"]["vs_public_omniplan"]["status"] == "INCOMPARABLE"


def test_separated_verdicts_attribution_caveat_and_blind_boundary_notes() -> None:
    """Verify separated Verdicts A/B/C, worst-10% & trip telemetry, attribution_caveat, and blind_attribution_note."""
    rounds = [
        _make_round(
            "iter_0",
            st_loss=50.0,
            se_loss=40.0,
            st_worst10=78.0,
            st_trip_rate=12.5,
            extra_suites={"dev-blind-12x5": {"student": 54.0, "search": 44.0}},
        ),
        _make_round(
            "iter_50",
            st_loss=38.0,
            se_loss=31.0,
            st_worst10=58.0,
            st_trip_rate=6.25,
            extra_suites={"dev-blind-12x5": {"student": 42.0, "search": 35.0}},
        ),
    ]
    v = fw.compute_flywheel_verdict(rounds, eval_protocol=_CANONICAL_720_PROTOCOL)
    _assert_no_nan_or_inf(v)
    _ = json.dumps(v, allow_nan=False)

    # Separated verdicts A, B, C
    va = v["verdicts"]["search_improves_control"]
    vb = v["verdicts"]["student_independent_progress"]
    vc = v["verdicts"]["vs_public_omniplan"]

    assert va["pass"] is True
    assert va["unseen_future_disturbance_robustness"]["resample_future_disturbances_enforced"] is True
    assert va["unseen_future_disturbance_robustness"]["blind_pomdp_belief_worlds_enforced"] is True

    assert vb["pass"] is True
    assert vb["search_off_deploy_only"] is True
    assert vb["student_worst10_loss_r0"] == pytest.approx(78.0)
    assert vb["student_worst10_loss_last"] == pytest.approx(58.0)
    assert vb["student_worst10_loss_delta"] == pytest.approx(20.0)
    assert vb["student_trip_rate_r0_pct"] == pytest.approx(12.5)
    assert vb["student_trip_rate_last_pct"] == pytest.approx(6.25)
    assert vb["retention_trend_ratio_mean"] == pytest.approx(1.2)
    assert "descriptive trend ratio" in vb["attribution_caveat"]
    assert "NOT standalone causal proof" in vb["attribution_caveat"]
    assert v["attribution_caveat"] == vb["attribution_caveat"]

    assert vc["comparable"] is True
    assert vc["status"] == "BELOW_OMNIPLAN"

    # Blind-control attribution boundaries must explicitly distinguish all 3 mechanisms
    assert v["blind_suite_evaluated"] is True
    note = v["blind_attribution_note"]
    assert "passive/existing history" in note
    assert "externally provided excitation/probing" in note
    assert "self-initiated active probing" in note
    assert "masked/swapped-response ablation" in note

    md = fw.format_flywheel_markdown(v)
    txt = fw.format_flywheel_terminal_table(v)
    for rendered in (md, txt):
        assert "search_improves_control" in rendered
        assert "student_independent_progress" in rendered
        assert "vs_public_omniplan" in rendered
        assert "NOT standalone causal proof" in rendered
        assert "passive/existing history" in rendered
        assert "externally provided excitation/probing" in rendered
        assert "self-initiated active probing" in rendered


def test_cli_baseline_json_end_to_end_matched_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI `--baseline-json` enables apples-to-apples comparison on a fast 32-step n_scale=0.1 run."""
    fake_fn, _calls = _make_recording_fake_search(action_value=0.0, gain_per_fork=1.0, belief_entropy_val=0.3)
    monkeypatch.setattr(fw, "SearchConfig", _FakeSearchConfig)
    monkeypatch.setattr(fw, "search_at_fork", fake_fn)

    ckpt0 = tmp_path / "actor_iter0.pt"
    ckpt1 = tmp_path / "actor_iter10.pt"
    save_m5_deploy_checkpoint(ckpt0, _tiny_policy(seed=200), step_idx=0)
    save_m5_deploy_checkpoint(ckpt1, _tiny_policy(seed=201), step_idx=10)

    baseline_path = tmp_path / "omniplan_32_0p1.json"
    baseline_path.write_text(
        json.dumps(
            {
                "schema": "aio-dev-720-diag/1.0",
                "controller": {"name": "AIO M.2.30M.OmniPlan", "class": "AIOM2Controller"},
                "config": {"steps": 32, "n_scale": 0.1, "units": "physical", "calm": False},
                "suites": {
                    "dev-linear-12x5": {"steps": 32, "seed": 920720101, "full_horizon_mean_loss": 9999.0},
                    "dev-blind-12x5": {
                        "kind": "blind_counterfactual",
                        "steps": 32,
                        "seed": 920720601,
                        "arms": {"no_probe": {"full_horizon_mean_loss": 9999.0}},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "out_matched.json"
    rc = flywheel_cli_main(
        [
            "--ckpts",
            str(ckpt0),
            str(ckpt1),
            "--suites",
            "dev-linear-12x5,dev-blind-12x5",
            "--steps",
            "32",
            "--n-scale",
            "0.1",
            "--search-candidates",
            "4",
            "--search-horizon",
            "8",
            "--search-stride",
            "8",
            "--device",
            "cpu",
            "--baseline-json",
            str(baseline_path),
            "--out-json",
            str(out_json),
            "--quiet",
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    _assert_no_nan_or_inf(payload)
    vc = payload["verdicts"]["vs_public_omniplan"]
    assert vc["comparable"] is True
    assert vc["protocol_exact_match"] is True
    assert vc["matched_suites"] == ["dev-linear-12x5", "dev-blind-12x5"]
    assert vc["final_student_beats_omniplan"] is True
    assert vc["final_student_beats_hold"] is None  # default 720 Hold constant stays guarded!
    assert "blind_attribution_note" in payload["rounds"][0]["suites"]["dev-blind-12x5"]
    assert "blind_attribution_note" in payload["rounds"][0]["suites"]["dev-blind-12x5"]["student"]


def test_explicit_calibrated_override_and_suite_refs_dicts() -> None:
    """Explicit calibrated scalar override & per-suite dicts work cleanly without leaking onto unmatched refs."""
    shrunk_proto = {"steps": 384, "n_scale": 0.5, "units": "physical", "calm": False}
    rounds_single = [
        _make_round("iter_0", st_loss=26.0, se_loss=22.0),
        _make_round("iter_50", st_loss=18.0, se_loss=15.0),
    ]
    # Explicit calibrated scalar override for OmniPlan on shrunk single-suite run; Hold remains default -> guarded None
    v_ov = fw.compute_flywheel_verdict(rounds_single, omniplan_ref=20.0, eval_protocol=shrunk_proto)
    vr_ov = v_ov["rounds"][-1]["vs_references"]
    assert vr_ov["omniplan_comparable"] is True
    assert vr_ov["omniplan_explicit_override"] is True
    assert vr_ov["student_beats_omniplan"] is True
    assert vr_ov["hold_comparable"] is False
    assert vr_ov["student_beats_hold"] is None

    # Explicit per-suite dicts (`omniplan_suite_refs` / `hold_suite_refs`) across multi-suite run
    rounds_multi = [
        _make_round(
            "iter_0",
            st_loss=40.0,
            se_loss=34.0,
            suite_linear_st=36.0,
            suite_linear_se=30.0,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 44.0, "search": 38.0},
                "dev-fault-12x5": {"student": 50.0, "search": 42.0},
            },
        ),
        _make_round(
            "iter_50",
            st_loss=30.0,
            se_loss=25.0,
            suite_linear_st=25.0,
            suite_linear_se=21.0,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 35.0, "search": 29.0},
                "dev-fault-12x5": {"student": 42.0, "search": 35.0},
            },
        ),
    ]
    v_sr = fw.compute_flywheel_verdict(
        rounds_multi,
        omniplan_suite_refs={"dev-linear-12x5": 26.4990, "dev-wired-normal-12x5": 33.0},
        hold_suite_refs={"dev-linear-12x5": 63.4517, "dev-wired-normal-12x5": 70.0},
        eval_protocol=_CANONICAL_720_PROTOCOL,
    )
    vr_sr = v_sr["rounds"][-1]["vs_references"]
    assert vr_sr["protocol_exact_match"] is True
    assert vr_sr["matched_suites"] == ["dev-linear-12x5", "dev-wired-normal-12x5"]
    assert vr_sr["unmatched_suites"] == ["dev-fault-12x5"]
    assert vr_sr["per_suite"]["dev-linear-12x5"]["student_beats_omniplan"] is True
    assert vr_sr["per_suite"]["dev-wired-normal-12x5"]["student_beats_omniplan"] is False
    assert vr_sr["per_suite"]["dev-fault-12x5"]["student_beats_omniplan"] is None
    assert vr_sr["per_suite"]["dev-linear-12x5"]["student_beats_hold"] is True
    assert vr_sr["per_suite"]["dev-wired-normal-12x5"]["student_beats_hold"] is True
    assert vr_sr["per_suite"]["dev-fault-12x5"]["student_beats_hold"] is None

    # Scalar override on multi-suite run WITHOUT dev-linear-12x5 must still refuse aggregate comparison!
    rounds_multi_nolin = [
        _make_round(
            "iter_0",
            st_loss=20.0,
            se_loss=16.0,
            include_linear=False,
            extra_suites={
                "dev-wired-normal-12x5": {"student": 22.0, "search": 18.0},
                "dev-fault-12x5": {"student": 18.0, "search": 14.0},
            },
        )
    ]
    v_refuse = fw.compute_flywheel_verdict(rounds_multi_nolin, omniplan_ref=25.0, eval_protocol=shrunk_proto)
    assert v_refuse["rounds"][-1]["vs_references"]["omniplan_comparable"] is False
    assert v_refuse["rounds"][-1]["vs_references"]["student_beats_omniplan"] is None
