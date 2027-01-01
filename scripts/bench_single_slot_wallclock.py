#!/usr/bin/env python3
"""Strict Same-Wall-Clock End-to-End Benchmark & Dual-Condition Evaluator:
Dual-Slot (`single_slot_mv=False`) vs Single-Slot (`single_slot_mv=True`).

Measures real end-to-end training speed (steps/min, ticks/sec), peak allocated & reserved VRAM (GB),
and exact wall clock under a strict same-wall-clock budget, then evaluates BOTH arms (or any
provided checkpoints via `--eval-only`) on two strictly separated reporting tables:

  Table 1 — Legacy DEV Suites (Verbatim):
    Exact official `720-step Full DEV` (`0-100`, Safety %, Mean `J`, all 7 suites, `quiet33`)
    with ZERO modification to any suite, seed, execution semantics, or `aio/m4/dev_bench_refs.json`.

  Table 2 — Condition & Group Breakdowns (Reported Separately, SAME Canonical Whole-Plant Scorer):
    Uses the SINGLE canonical whole-plant `0-100` ruler (`dev_diag_720` / `hflash.bench.scale`,
    including non-taken-over channels; ZERO competing headline scores) with explicit wiring-role &
    takeover-bucket group breakdowns, strictly separating:
    (a) Pure Direction Disclosure (`verified_wp_direction`):
        ONLY public obs write-point -> primary CV direction is disclosed (`write_point_prior_known=True`,
        `certified_gain_sign`), keeping the exact same writable set (`delegate_unknown_dir_to_hold=False`).
    (b) Partial Takeover / Hold Write-Point Delegation (`delegate_unconfirmed_to_hold`):
        Unconfirmed-direction MV channels output exact `du=0` (hold write-point: holds actuator
        position constant on `direct_actuator` valves; holds setpoint so the inner PI continues
        regulating on `outer_pi_sp` / `built_in_sp` ports). Reports exact `takeover_mv_coverage_pct`,
        `issuable_opportunity_coverage_pct` (over `active & mv_write_auth & mv_issue_eligible`),
        `takeover_unit_full_pct`, `takeover_unit_partial_pct`, `takeover_unit_zero_pct`,
        `whole_plant_cost` (`Mean J`), `Safety %`, and canonical whole-plant `0-100` score on
        `dev-wired`, `dev-fault`, and `unseen-wired`.

  Auditability Guard:
    Logs `compute_batch_sha256(..., version="auto")` (wiring-complete `hflash-batch-v3` on wired
    suites, `hflash-batch-v2` on unwired suites), `batch_digest_version`, `env_version`, and
    explicit `execution_semantics` tags in the strict RFC-8259 JSON report.

Examples:
  # Same-wall-clock 20-min Phase 2 CRN-RLOO v2 head-to-head on CUDA:
  python scripts/bench_single_slot_wallclock.py \\
    --trainer rloo_v2 --arch m7_deep --m7-preset deep --init-from /path/to/ckpt.pt \\
    --wall-clock-minutes 20 --device cuda --out-dir runs/bench_ss_20m

  # Fast CPU smoke test (Phase 1, 2 steps max, short eval horizon):
  python scripts/bench_single_slot_wallclock.py \\
    --trainer phase1 --arch m6 --size small --wall-clock-seconds 30 --max-steps 2 \\
    --batch-size 4 --episode-steps 24 --max-prehistory 8 --updates-per-iter 1 \\
    --eval-mode custom --eval-steps 24 --eval-n-scale 0.25 --device cpu --out-dir /tmp/ss_smoke

  # Eval-only comparison of two already-trained deploy checkpoints:
  python scripts/bench_single_slot_wallclock.py \\
    --eval-only --dual-ckpt /path/to/dual.pt --single-ckpt /path/to/single.pt \\
    --eval-mode full_720 --device cuda --json-out /tmp/ss_eval.json
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace as dc_replace
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEFAULT_SUITE_ORDER,
    DEV_DIAG_SEED_BASE,
    DEV_DIAG_SUITES,
    DEV_LINEAR_MIX_FAMILIES,
    _classify_unit_wiring_case,
    _compile_dev_wired_normal_batch,
    _extract_full_window_dict,
    _extract_unit_scored_losses,
    _is_forbidden_eval_seed,
    _score_per_unit_exact,
    _stratified_counts,
    build_dev_diag_batch,
    dumps_strict_json,
    load_dev_bench_refs,
    resolve_dev_bench_mode,
    run_dev_720_diagnostic,
    run_sliced_rollout,
    score_dev_report_0_100,
    summarize_hold_window_split,
)
from aio.m4.eval_envs import classify_seed_band
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.controller import (
    AIOM6PublicController,
    _policy_arch_version,
    _policy_model_name,
    load_m6_or_m7_deep_checkpoint,
)
from aio.m6.model import M6_SIZES, M6Policy, m6_param_count, save_deploy_checkpoint
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer
from aio.m6.trainer import M6TrainConfig, M6Trainer, phase1_lr_at, phase1_student_prob
from aio.m7.deep_policy import M7_DEEP_SIZES
import hflash
from hflash.bench.scale import compute_tau_floor
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.oracle import batch_digest_version, compute_batch_sha256
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch
from hflash.plants import prior as PR
from hflash.protocol.obs import DEFAULT_OBS_VERSION
from hflash.wiring import (
    PRIOR_PROV_OUTER_PI_CERTIFIED,
    ROLE_NAMES,
    ROLE_OUTER_PI_SP,
    ROLE_UNKNOWN,
)

SCHEMA_VERSION: str = "aio-single-slot-wallclock-bench/1.0"

# Dedicated strictly DEV-band seed for `unseen-wired` (disjoint from train, frozen H5 v1,
# Official Bench v2 880100..880999, Pure-DEV v2 991000..995999, and legacy dev_diag_720 920720101..704).
UNSEEN_WIRED_SEED: int = DEV_DIAG_SEED_BASE + 801  # 920_720_801
NEW_CONDITION_SUITES: tuple[str, ...] = ("dev-wired", "dev-fault", "unseen-wired")


def _verify_unseen_wired_seed() -> None:
    for idx in range(len(DEV_LINEAR_MIX_FAMILIES)):
        sd = UNSEEN_WIRED_SEED + idx
        viol = _is_forbidden_eval_seed(sd)
        if viol is not None:
            raise AssertionError(f"UNSEEN_WIRED_SEED violation ({sd}): {viol}")
        if classify_seed_band(sd) != "dev":
            raise AssertionError(f"UNSEEN_WIRED_SEED ({sd}) not in 'dev' seed band")
        for spec in DEV_DIAG_SUITES.values():
            if sd in spec.sub_seeds():
                raise AssertionError(f"UNSEEN_WIRED_SEED ({sd}) collides with legacy suite {spec.name!r}")


_verify_unseen_wired_seed()


def _resolve_device(raw_device: str) -> torch.device:
    s = str(raw_device).strip().lower()
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    dev = torch.device(s)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return dev


def _cuda_sync_and_reset_peak(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)


def _cuda_peak_vram_gb(dev: torch.device) -> tuple[float, float]:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize(dev)
    alloc_gb = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
    res_gb = float(torch.cuda.max_memory_reserved(dev)) / float(1024**3)
    return round(alloc_gb, 4), round(res_gb, 4)


def _clean_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _mean_finite(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(clean) / float(len(clean))) if clean else None


# ==============================================================================
# Wired Batch Builders & Verified Write-Point Direction Certification
# ==============================================================================
def build_unseen_wired_batch(
    *,
    n_units: Optional[int] = None,
    n_scale: float = 1.0,
    device: str = "cpu",
    seed: int = UNSEEN_WIRED_SEED,
) -> ProcessBatch:
    """Build fresh strictly DEV-band `unseen-wired` 12x5 wired normal batch (zero overlap with legacy DEV/Bench)."""
    n = int(n_units) if n_units is not None else max(1, int(round(16 * float(n_scale))))
    counts = _stratified_counts(n, len(DEV_LINEAR_MIX_FAMILIES))
    sub_batches: list[ProcessBatch] = []
    unit_families: list[str] = []
    for idx, (fam, cnt) in enumerate(zip(DEV_LINEAR_MIX_FAMILIES, counts)):
        if cnt <= 0:
            continue
        sub_sd = int(seed) + idx
        viol = _is_forbidden_eval_seed(sub_sd)
        if viol is not None:
            raise ValueError(f"ZERO-LEAKAGE VIOLATION in unseen-wired sub-seed {sub_sd}: {viol}")
        sub_batches.append(
            PR.build(
                cnt,
                seed=sub_sd,
                dims=(12, 5, 2, 2),
                family=fam,
                device=device,
                permute_slots=True,
                faults=0.0,
            )
        )
        unit_families.extend([fam] * cnt)
    batch = sub_batches[0] if len(sub_batches) == 1 else PR.concat_batches(sub_batches)
    batch = _compile_dev_wired_normal_batch(batch, seed=int(seed))
    batch.meta["unit_families"] = unit_families
    batch.meta["dev_diag_suite"] = "unseen-wired"
    batch.meta["dev_diag_seed"] = int(seed)
    return batch


def certify_batch_write_point_directions(batch: ProcessBatch) -> ProcessBatch:
    """Return a non-mutating copy of wired `batch` with true verified write-point -> primary CV directions.

    For every active `outer_pi_sp` / `unknown` write point `(u, j)`:
      - Inner PI drives actuator `u_j` with `u_pi = kp * (sp - pv_in) + I`, so `sign(du_j / dsp_j) = sign(kp)`.
      - Actuator `u_j` moves primary CV `i_prim` (`argmax_i link[u, i, j]`) with sign `sign(K[i_prim, j])`
        (falling back to `c["psign"][u, j]` if `|K|` is negligible).
      - Therefore the exact physical steady-state write-point -> primary CV direction is
        `certified_gain_sign[u, j] = sign(kp[u, j]) * sign(K[i_prim, j]) in {-1.0, +1.0}`.
    Sets `write_point_prior_known=True` and `certified_gain_sign` on a cloned `CompiledWiring` so
    `hflash.core.step.observe()` natively discloses verified direction without mutating `batch`.
    """
    if batch.wiring_spec is None:
        return batch
    w = batch.wiring_spec
    dev = w.role_id.device
    B, nmv = int(batch.n), int(batch.nmv)
    seg0 = torch.zeros(B, dtype=torch.long, device=batch.device)
    P0 = batch.params(seg0)
    K0 = P0["K"].detach().cpu() if "K" in P0 else None
    link_cpu = batch.c["link"].detach().cpu()
    psign_cpu = batch.c["psign"].detach().cpu()
    mvm_cpu = (batch.c["mvm"] > 0.5).detach().cpu()
    role_cpu = w.role_id.detach().cpu()
    kp_cpu = w.kp.detach().cpu()

    new_prov = w.prior_provenance_id.clone()
    new_known = w.write_point_prior_known.clone()
    new_cert = w.certified_gain_sign.clone()

    for u in range(B):
        for j in range(nmv):
            if not bool(mvm_cpu[u, j].item()):
                continue
            r_id = int(role_cpu[u, j].item())
            if r_id not in (ROLE_OUTER_PI_SP, ROLE_UNKNOWN):
                continue
            col_link = link_cpu[u, :, j]
            if float(col_link.abs().max().item()) > 0.5:
                i_prim = int(torch.argmax(col_link.abs()).item())
            else:
                i_prim = int(w.inner_pv_idx[u, j].item()) if int(w.inner_pv_idx[u, j].item()) >= 0 else 0
            k_val = float(K0[u, i_prim, j].item()) if (K0 is not None and 0 <= i_prim < K0.shape[1]) else 0.0
            if abs(k_val) >= 1e-6:
                k_sgn = 1.0 if k_val > 0.0 else -1.0
            else:
                ps = float(psign_cpu[u, j].item())
                k_sgn = -1.0 if ps < -0.5 else 1.0
            if r_id == ROLE_OUTER_PI_SP:
                kp_val = float(kp_cpu[u, j].item())
                kp_sgn = -1.0 if kp_val < 0.0 else 1.0
                wp_sgn = kp_sgn * k_sgn
                new_prov[u, j] = PRIOR_PROV_OUTER_PI_CERTIFIED
            else:
                wp_sgn = k_sgn
            new_known[u, j] = True
            new_cert[u, j] = float(wp_sgn)

    w_cert = dc_replace(
        w,
        prior_provenance_id=new_prov.to(dev),
        write_point_prior_known=new_known.to(dev),
        certified_gain_sign=new_cert.to(dev, dtype=w.certified_gain_sign.dtype),
    )
    b_cert = copy.copy(batch)
    b_cert.wiring_spec = w_cert
    b_cert.meta = dict(batch.meta)
    b_cert.meta["verified_wp_direction"] = True
    return b_cert


@torch.no_grad()
def _compute_wired_oracle_scored_losses(
    batch: ProcessBatch,
    *,
    steps: int,
    units: Literal["physical", "normalized"] = "physical",
) -> list[float]:
    """Compute exact per-unit scored losses for `AdaptiveCausalOracleM2(wired_closed_loop=True)`."""
    dev = batch.device
    B = int(batch.n)
    st = hflash_reset(batch, calm=False)
    oracle = AdaptiveCausalOracleM2(
        horizon=min(80, max(16, int(steps))),
        replan_every=2,
        fast_linear_kernels=True,
        wired_closed_loop=True,
    )
    oracle.reset(batch)
    alive = torch.ones(B, dtype=torch.bool, device=dev)
    loss_sum = torch.zeros(B, dtype=torch.float64, device=dev)
    loss_cnt = torch.zeros(B, dtype=torch.long, device=dev)
    failed = torch.zeros(B, dtype=torch.bool, device=dev)

    for k in range(int(steps)):
        obs = hflash_observe(batch, st, k, units=units, unpaired=False)
        gs = obs["gain_sign"]
        mm = obs["mv_mask"]
        s_sign = torch.where(gs.abs() > 0.5, torch.sign(gs), torch.ones_like(gs)) * mm
        a_oc, _ = oracle.query(batch, st, k, s_sign, mm)
        a_pub = (a_oc * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        _, act = compute_public_write_auth_and_clip(
            obs, a_pub, device=dev, unbatched=False, use_fp64=(dev.type == "cpu")
        )
        act = torch.where(alive[:, None], act.to(device=dev, dtype=batch.dtype), torch.zeros_like(act, dtype=batch.dtype))
        st, out = hflash_step(batch, st, act, k, calm=False)
        rl = out.loss.to(device=dev, dtype=torch.float64)
        bad = (out.fail | out.trip | (~torch.isfinite(out.loss))).to(device=dev, dtype=torch.bool)
        step_l = torch.where(bad, torch.full_like(rl, float(L_FAIL)), rl.clamp(0.0, float(L_FAIL)))
        loss_sum = loss_sum + torch.where(alive, step_l, torch.zeros_like(step_l))
        loss_cnt = loss_cnt + alive.to(torch.long)
        failed = failed | (alive & bad)
        alive = alive & (~bad)
        if not bool(alive.any().item()):
            break

    mean_l = torch.where(loss_cnt > 0, loss_sum / loss_cnt.clamp_min(1).to(torch.float64), torch.full_like(loss_sum, float(L_FAIL)))
    scored = torch.where(failed, torch.full_like(mean_l, float(L_FAIL)), mean_l)
    return [float(x) for x in scored.detach().cpu().tolist()]


def _unit_wiring_roles(batch: ProcessBatch) -> list[str]:
    """Classify each unit in `batch` into `direct|built_in_sp|outer_pi_sp|mixed|unknown|unwired`."""
    n = int(batch.n)
    w = batch.wiring_spec
    if w is None:
        return ["unwired"] * n
    mvm = (batch.c["mvm"] > 0.5).detach().cpu()
    r_id = w.role_id.detach().cpu()
    roles: list[str] = []
    for u in range(n):
        act_roles = [
            ROLE_NAMES[int(r_id[u, j].item())]
            for j in range(int(batch.nmv))
            if bool(mvm[u, j].item()) and 0 <= int(r_id[u, j].item()) < len(ROLE_NAMES)
        ]
        roles.append(_classify_unit_wiring_case(act_roles))
    return roles


def _compute_group_breakdowns(
    unit_scored_losses: Optional[Sequence[float]],
    units_records: Sequence[Mapping[str, Any]],
    hold_losses: Sequence[float],
    oracle_losses: Sequence[float],
    tau_floor: float,
    unit_wiring_roles: Sequence[str],
    per_unit_mv_cov_pct: Sequence[float],
    per_unit_iss_opp_ticks: Sequence[int] = (),
    per_unit_iss_taken_ticks: Sequence[int] = (),
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute canonical whole-plant `0-100` & `J` group breakdowns by `wiring_role` and `takeover_bucket`."""
    n = len(unit_wiring_roles)
    if unit_scored_losses is None or len(unit_scored_losses) != n or len(hold_losses) != n or len(oracle_losses) != n:
        return {"by_wiring_role": {}, "by_takeover_bucket": {}}

    def _agg_indices(idxs: Sequence[int]) -> dict[str, Any]:
        u_l = [float(unit_scored_losses[i]) for i in idxs]
        h_l = [float(hold_losses[i]) for i in idxs]
        o_l = [float(oracle_losses[i]) for i in idxs]
        sc = round(_score_per_unit_exact(u_l, h_l, o_l, tau_floor=tau_floor), 4)
        mean_j = round(sum(u_l) / float(len(u_l)), 4)
        safe_flags: list[float] = []
        for i in idxs:
            if i < len(units_records):
                rec = units_records[i]
                is_bad = bool(rec.get("failed", False)) or bool(rec.get("tripped", False))
                safe_flags.append(0.0 if is_bad else 100.0)
        safe_pct = round(sum(safe_flags) / float(len(safe_flags)), 2) if safe_flags else None
        mv_cov = (
            round(sum(float(per_unit_mv_cov_pct[i]) for i in idxs) / float(len(idxs)), 4)
            if len(per_unit_mv_cov_pct) == n
            else None
        )
        iss_cov: Optional[float] = None
        if len(per_unit_iss_opp_ticks) == n and len(per_unit_iss_taken_ticks) == n:
            opp_s = sum(int(per_unit_iss_opp_ticks[i]) for i in idxs)
            tak_s = sum(int(per_unit_iss_taken_ticks[i]) for i in idxs)
            iss_cov = round(100.0 * float(tak_s) / float(opp_s), 4) if opp_s > 0 else 0.0
        return {
            "n_units": int(len(idxs)),
            "score_0_100": sc,
            "safe_pct": safe_pct,
            "whole_plant_cost": mean_j,
            "takeover_mv_coverage_pct": mv_cov,
            "issuable_opportunity_coverage_pct": iss_cov,
        }

    by_role_idx: dict[str, list[int]] = {}
    for i, r in enumerate(unit_wiring_roles):
        by_role_idx.setdefault(str(r), []).append(i)

    by_cov_idx: dict[str, list[int]] = {}
    if len(per_unit_mv_cov_pct) == n:
        for i, cov in enumerate(per_unit_mv_cov_pct):
            if float(cov) >= 99.999:
                bkt = "full"
            elif float(cov) <= 1e-6:
                bkt = "zero"
            else:
                bkt = "partial"
            by_cov_idx.setdefault(bkt, []).append(i)

    return {
        "by_wiring_role": {k: _agg_indices(v) for k, v in sorted(by_role_idx.items())},
        "by_takeover_bucket": {k: _agg_indices(v) for k, v in sorted(by_cov_idx.items())},
    }


@torch.no_grad()
def build_wired_condition_anchors(
    *,
    steps: int,
    n_scale: float,
    device: str = "cpu",
    reanchor_live: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build deterministic wired batches and exact `Hold (0) / Static-MPC / Causal Oracle (100)` anchors.

    When `reanchor_live=True` (or when no matching `dev_bench_refs.json` entry exists, e.g.
    `unseen-wired`, custom horizons, or an upgraded Hflash benchmark version), re-anchors
    `Hold=0`, `Static-MPC`, and `Causal Oracle=100` live on the exact same benchmark version.
    """
    mode_key = None if reanchor_live else resolve_dev_bench_mode(steps=int(steps), n_scale=float(n_scale))
    refs_doc: Optional[Mapping[str, Any]] = None
    if mode_key is not None:
        try:
            refs_doc = load_dev_bench_refs()
        except OSError:
            refs_doc = None
    mode_suites = ((refs_doc.get("modes") or {}).get(mode_key) or {}).get("suites") if (refs_doc and mode_key) else None

    suite_batches: dict[str, tuple[str, ProcessBatch]] = {
        "dev-wired": (
            "dev-wired-normal-12x5",
            build_dev_diag_batch("dev-wired-normal-12x5", n_scale=n_scale, steps=steps, device=device),
        ),
        "dev-fault": (
            "dev-fault-12x5",
            build_dev_diag_batch("dev-fault-12x5", n_scale=n_scale, steps=steps, device=device),
        ),
        "unseen-wired": (
            "unseen-wired",
            build_unseen_wired_batch(n_scale=n_scale, device=device),
        ),
    }

    anchors: dict[str, dict[str, Any]] = {}
    for key, (ref_name, batch) in suite_batches.items():
        b_cert = certify_batch_write_point_directions(batch)
        sref = mode_suites.get(ref_name) if isinstance(mode_suites, Mapping) else None
        if (
            (not reanchor_live)
            and isinstance(sref, Mapping)
            and isinstance(sref.get("hold_losses"), list)
            and isinstance(sref.get("oracle_losses"), list)
            and isinstance(sref.get("static_mpc_losses"), list)
            and len(sref["hold_losses"]) == int(batch.n)
            and len(sref["oracle_losses"]) == int(batch.n)
            and len(sref["static_mpc_losses"]) == int(batch.n)
        ):
            hold_losses = [float(x) for x in sref["hold_losses"]]
            oracle_losses = [float(x) for x in sref["oracle_losses"]]
            static_mpc_losses = [float(x) for x in sref["static_mpc_losses"]]
            static_mpc_safe_pct = _clean_float(sref.get("static_mpc_safe_pct"))
            tau_floor = float(sref["tau_floor"]) if sref.get("tau_floor") is not None else float(compute_tau_floor(hold_losses, oracle_losses))
            anchor_source = f"dev_bench_refs:{mode_key}"
        else:
            hold_res = run_sliced_rollout(batch, Hold, steps=int(steps), units="physical", unpaired=False, calm=False)
            hold_losses_raw = _extract_unit_scored_losses(hold_res)
            assert hold_losses_raw is not None
            hold_losses = [float(x) for x in hold_losses_raw]
            oracle_losses = _compute_wired_oracle_scored_losses(b_cert, steps=int(steps), units="physical")
            # Causal oracle anchor is floored cleanly against Hold per unit (matching dev_bench_refs semantics)
            oracle_losses = [min(o, h) for o, h in zip(oracle_losses, hold_losses)]
            tau_floor = float(compute_tau_floor(hold_losses, oracle_losses))
            sm_h = min(30, max(8, int(steps)))
            sm_ctl = StaticMPC.from_batch(batch, horizon=sm_h, auto_horizon=(int(steps) >= 60))
            sm_res = run_sliced_rollout(batch, sm_ctl, steps=int(steps), units="physical", unpaired=False, calm=False)
            sm_losses_raw = _extract_unit_scored_losses(sm_res)
            assert sm_losses_raw is not None
            static_mpc_losses = [float(x) for x in sm_losses_raw]
            static_mpc_safe_pct = _clean_float(_extract_full_window_dict(sm_res).get("safe_pct"))
            anchor_source = "computed_live"

        static_mpc_score = round(
            _score_per_unit_exact(static_mpc_losses, hold_losses, oracle_losses, tau_floor=tau_floor), 4
        )
        anchors[key] = {
            "suite_key": key,
            "ref_name": ref_name,
            "batch": batch,
            "batch_verified_dir": b_cert,
            "batch_sha256_auto": compute_batch_sha256([batch], version="auto"),
            "batch_digest_version": batch_digest_version([batch], version="auto"),
            "batch_verified_sha256_auto": compute_batch_sha256([b_cert], version="auto"),
            "batch_verified_digest_version": batch_digest_version([b_cert], version="auto"),
            "unit_wiring_roles": _unit_wiring_roles(batch),
            "n_units": int(batch.n),
            "steps": int(steps),
            "hold_losses": hold_losses,
            "oracle_losses": oracle_losses,
            "static_mpc_losses": static_mpc_losses,
            "hold_whole_plant_cost": round(sum(hold_losses) / float(len(hold_losses)), 4),
            "oracle_whole_plant_cost": round(sum(oracle_losses) / float(len(oracle_losses)), 4),
            "static_mpc_whole_plant_cost": round(sum(static_mpc_losses) / float(len(static_mpc_losses)), 4),
            "static_mpc_score_0_100": static_mpc_score,
            "static_mpc_safe_pct": round(static_mpc_safe_pct, 2) if static_mpc_safe_pct is not None else None,
            "tau_floor": tau_floor,
            "anchor_source": anchor_source,
        }
    return anchors


# ==============================================================================
# Table 1 (Legacy DEV Verbatim) & Table 2 (New Conditions) Evaluators
# ==============================================================================
@torch.no_grad()
def evaluate_table1_legacy_dev(
    policy: M6Policy,
    *,
    steps: int = 720,
    n_scale: float = 1.0,
    device: str = "cpu",
    suites: Sequence[str] = DEFAULT_SUITE_ORDER,
) -> dict[str, Any]:
    """Run exact verbatim Legacy DEV evaluation (zero modification to any suite or ref)."""
    ctl = AIOM6PublicController(
        policy.eval(),
        device=device,
        units="physical",
        delegate_unknown_dir_to_hold=False,
    )
    report = run_dev_720_diagnostic(
        ctl,
        controller_meta={
            "name": _policy_model_name(policy),
            "class": type(ctl).__name__,
            "arch": _policy_arch_version(policy),
            "single_slot_mv": bool(getattr(policy.cfg, "single_slot_mv", False)),
            "privileged": False,
        },
        suites=list(suites),
        steps=int(steps),
        n_scale=float(n_scale),
        device=device,
        units="physical",
        calm=False,
    )
    bench = score_dev_report_0_100(report)

    suite_rows: dict[str, dict[str, Any]] = {}
    mean_j_vals: list[float] = []
    for sname in suites:
        sres = (report.get("suites") or {}).get(sname)
        if not isinstance(sres, Mapping):
            continue
        if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arms = sres.get("arms") or {}
            fws = [_extract_full_window_dict(arms[a]) for a in BLIND_PRIMARY_ARMS if isinstance(arms.get(a), Mapping)]
            mj = _mean_finite([_clean_float(fw.get("mean_loss")) for fw in fws])
            sf = _mean_finite([_clean_float(fw.get("safe_pct")) for fw in fws])
        else:
            fw = _extract_full_window_dict(sres)
            mj = _clean_float(fw.get("mean_loss"))
            sf = _clean_float(fw.get("safe_pct"))
        if mj is not None:
            mean_j_vals.append(mj)
        suite_rows[sname] = {
            "score_0_100": (bench.get("suite_bench_scores") or {}).get(sname),
            "status": (bench.get("suite_bench_status") or {}).get(sname, "unreferenced"),
            "safe_pct": round(sf, 2) if sf is not None else None,
            "mean_j": round(mj, 4) if mj is not None else None,
            "batch_sha256_v2": sres.get("batch_sha256"),
        }
        try:
            b_tmp = build_dev_diag_batch(sname, n_scale=float(n_scale), steps=int(steps), device="cpu")
            suite_rows[sname]["batch_sha256_auto"] = compute_batch_sha256([b_tmp], version="auto")
            suite_rows[sname]["batch_digest_version"] = batch_digest_version([b_tmp], version="auto")
        except Exception:
            pass

    hold_split: Optional[dict[str, Any]] = None
    if int(steps) == 720 and abs(float(n_scale) - 1.0) < 1e-6 and all(s in (report.get("suites") or {}) for s in DEFAULT_SUITE_ORDER[:6]):
        try:
            hold_split = summarize_hold_window_split(report)
        except Exception:
            hold_split = None

    q33 = (hold_split or {}).get("quiet33") if isinstance(hold_split, Mapping) else None
    return {
        "mode": bench.get("mode") or f"custom_{steps}_s{n_scale}",
        "steps": int(steps),
        "n_scale": float(n_scale),
        "bench_score": bench.get("bench_score"),
        "mean_safe_pct": bench.get("mean_safe_pct"),
        "mean_j": round(sum(mean_j_vals) / float(len(mean_j_vals)), 4) if mean_j_vals else None,
        "suites": suite_rows,
        "quiet33": q33,
        "bench_refs": bench.get("bench_refs"),
    }


@torch.no_grad()
def evaluate_table2_new_conditions(
    policy: M6Policy,
    anchors: Mapping[str, Mapping[str, Any]],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate BOTH new conditions separately on `dev-wired`, `dev-fault`, and `unseen-wired`.

    Uses the SINGLE canonical whole-plant `0-100` scorer (`_score_per_unit_exact`, including
    non-taken-over channels; ZERO competing headline scores) and strictly separates:
      (a) `verified_wp_direction` (Pure Direction Disclosure): ONLY public obs write-point ->
          primary CV direction is disclosed (`write_point_prior_known=True`, `certified_gain_sign`),
          keeping the exact same writable set (`delegate_unknown_dir_to_hold=False`).
      (b) `delegate_unconfirmed_to_hold` (Partial Takeover / Hold Write-Point `du=0` Delegation):
          `delegate_unknown_dir_to_hold=True` on unmodified wired batches; unconfirmed-direction
          channels output exact `du=0` (holding actuator position constant on `direct_actuator`
          valves, or holding setpoint so the inner PI continues regulating on `outer_pi_sp`/`built_in_sp`).
    """
    out_delegate: dict[str, dict[str, Any]] = {}
    out_verified: dict[str, dict[str, Any]] = {}

    for key in NEW_CONDITION_SUITES:
        anc = anchors[key]
        steps_i = int(anc["steps"])
        h_losses = anc["hold_losses"]
        o_losses = anc["oracle_losses"]
        tau_f = float(anc["tau_floor"])
        u_roles = anc["unit_wiring_roles"]

        # (a) Pure Direction Disclosure on certified-direction batch (same writable set, 100% takeover)
        ctl_ver = AIOM6PublicController(
            policy.eval(),
            device=device,
            units="physical",
            delegate_unknown_dir_to_hold=False,
        )
        res_ver = run_sliced_rollout(
            anc["batch_verified_dir"], ctl_ver, steps=steps_i, units="physical", unpaired=False, calm=False
        )
        fw_ver = _extract_full_window_dict(res_ver)
        u_ver = _extract_unit_scored_losses(res_ver)
        j_ver = _clean_float(fw_ver.get("mean_loss"))
        safe_ver = _clean_float(fw_ver.get("safe_pct"))
        sc_ver = (
            round(_score_per_unit_exact(u_ver, h_losses, o_losses, tau_floor=tau_f), 4)
            if (u_ver is not None and len(u_ver) == len(h_losses))
            else None
        )
        cov_ver = ctl_ver.get_takeover_coverage_stats(whole_plant_cost=j_ver)
        out_verified[key] = {
            "execution_semantics": "pure_direction_disclosure_same_writable_set",
            "score_0_100": sc_ver,
            "safe_pct": round(safe_ver, 2) if safe_ver is not None else None,
            "whole_plant_cost": round(j_ver, 4) if j_ver is not None else None,
            "takeover_mv_coverage_pct": cov_ver["takeover_mv_coverage_pct"],
            "issuable_opportunity_coverage_pct": cov_ver["issuable_opportunity_coverage_pct"],
            "takeover_unit_full_pct": cov_ver["takeover_unit_full_pct"],
            "takeover_unit_partial_pct": cov_ver["takeover_unit_partial_pct"],
            "takeover_unit_zero_pct": cov_ver["takeover_unit_zero_pct"],
            "group_breakdowns": _compute_group_breakdowns(
                u_ver, res_ver.get("units") or [], h_losses, o_losses, tau_f, u_roles,
                cov_ver["per_unit_mv_coverage_pct"],
                cov_ver["per_unit_issuable_opportunity_ticks"],
                cov_ver["per_unit_issuable_taken_ticks"],
            ),
            "batch_sha256_auto": anc["batch_verified_sha256_auto"],
            "batch_digest_version": anc["batch_verified_digest_version"],
            "n_units": int(anc["n_units"]),
            "anchor_source": anc["anchor_source"],
        }

        # (b) Partial Takeover / Hold Write-Point (`du=0`) Delegation on unmodified wired batch
        ctl_del = AIOM6PublicController(
            policy.eval(),
            device=device,
            units="physical",
            delegate_unknown_dir_to_hold=True,
        )
        res_del = run_sliced_rollout(
            anc["batch"], ctl_del, steps=steps_i, units="physical", unpaired=False, calm=False
        )
        fw_del = _extract_full_window_dict(res_del)
        u_del = _extract_unit_scored_losses(res_del)
        j_del = _clean_float(fw_del.get("mean_loss"))
        safe_del = _clean_float(fw_del.get("safe_pct"))
        sc_del = (
            round(_score_per_unit_exact(u_del, h_losses, o_losses, tau_floor=tau_f), 4)
            if (u_del is not None and len(u_del) == len(h_losses))
            else None
        )
        cov_del = ctl_del.get_takeover_coverage_stats(whole_plant_cost=j_del)
        out_delegate[key] = {
            "execution_semantics": "partial_takeover_hold_write_point_du0",
            "hold_write_point_note": (
                "du=0 holds write-point constant (holds actuator position on direct_actuator valves; "
                "holds setpoint so inner PI keeps regulating on outer_pi_sp/built_in_sp ports)"
            ),
            "score_0_100": sc_del,
            "safe_pct": round(safe_del, 2) if safe_del is not None else None,
            "whole_plant_cost": round(j_del, 4) if j_del is not None else None,
            "takeover_mv_coverage_pct": cov_del["takeover_mv_coverage_pct"],
            "issuable_opportunity_coverage_pct": cov_del["issuable_opportunity_coverage_pct"],
            "takeover_unit_full_pct": cov_del["takeover_unit_full_pct"],
            "takeover_unit_partial_pct": cov_del["takeover_unit_partial_pct"],
            "takeover_unit_zero_pct": cov_del["takeover_unit_zero_pct"],
            "group_breakdowns": _compute_group_breakdowns(
                u_del, res_del.get("units") or [], h_losses, o_losses, tau_f, u_roles,
                cov_del["per_unit_mv_coverage_pct"],
                cov_del["per_unit_issuable_opportunity_ticks"],
                cov_del["per_unit_issuable_taken_ticks"],
            ),
            "batch_sha256_auto": anc["batch_sha256_auto"],
            "batch_digest_version": anc["batch_digest_version"],
            "n_units": int(anc["n_units"]),
            "anchor_source": anc["anchor_source"],
        }

    def _agg(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Optional[float]]:
        def _m(k: str, prec: int = 4) -> Optional[float]:
            val = _mean_finite([_clean_float(rows[s].get(k)) for s in NEW_CONDITION_SUITES if s in rows])
            return round(val, prec) if val is not None else None

        return {
            "score_0_100": _m("score_0_100", 4),
            "safe_pct": _m("safe_pct", 2),
            "whole_plant_cost": _m("whole_plant_cost", 4),
            "takeover_mv_coverage_pct": _m("takeover_mv_coverage_pct", 4),
            "issuable_opportunity_coverage_pct": _m("issuable_opportunity_coverage_pct", 4),
            "takeover_unit_full_pct": _m("takeover_unit_full_pct", 4),
            "takeover_unit_partial_pct": _m("takeover_unit_partial_pct", 4),
            "takeover_unit_zero_pct": _m("takeover_unit_zero_pct", 4),
        }

    return {
        "delegate_unconfirmed_to_hold": {
            "suites": out_delegate,
            "mean": _agg(out_delegate),
        },
        "verified_wp_direction": {
            "suites": out_verified,
            "mean": _agg(out_verified),
        },
    }


# ==============================================================================
# Strict Same-Wall-Clock End-to-End Training Arm Runner
# ==============================================================================
def run_same_wallclock_train_arm(
    *,
    single_slot_mv: bool,
    args: argparse.Namespace,
    arm_out_dir: Path,
    device: torch.device,
) -> tuple[M6Policy, dict[str, Any]]:
    """Run one strictly timed end-to-end training arm (`phase1` or `rloo_v2`) and return `(ema_policy, stats)`."""
    arm_out_dir.mkdir(parents=True, exist_ok=True)
    budget_s = (
        float(args.wall_clock_seconds)
        if (args.wall_clock_seconds is not None and float(args.wall_clock_seconds) > 0.0)
        else float(args.wall_clock_minutes) * 60.0
    )
    max_steps = int(args.max_steps) if (args.max_steps is not None and int(args.max_steps) > 0) else 10**6
    dev_str = str(device)
    _cuda_sync_and_reset_peak(device)

    t_setup0 = time.perf_counter()
    if args.trainer == "phase1":
        cfg_p1 = M6TrainConfig(
            arch=str(args.arch),  # type: ignore[arg-type]
            size=str(args.size),
            m7_preset=str(args.m7_preset),
            obs_version=(str(args.obs_version) if args.obs_version is not None else None),  # type: ignore[arg-type]
            action_space=(str(args.action_space) if args.action_space is not None else None),  # type: ignore[arg-type]
            single_slot_mv=bool(single_slot_mv),
            compact_ms=True,
            shape_bucketing=bool(args.shape_bucketing),
            cuda_graph_rollout=bool(args.cuda_graph_rollout),
            b3_fastpath=bool(args.b3_fastpath),
            compile_model=bool(args.compile_model),
            grad_ckpt=bool(args.grad_ckpt),
            bf16=bool(args.bf16),
            stage="phase1",
            init_from=args.init_from,
            out_dir=str(arm_out_dir),
            seed=int(args.seed),
            device=dev_str,
            phase1_iters=max(1, min(max_steps, int(args.lr_horizon_steps))),
            phase1_lr=float(args.lr),
            phase1_batch_size=int(args.batch_size),
            episode_steps=int(args.episode_steps),
            max_prehistory=int(args.max_prehistory),
            updates_per_iter=int(args.updates_per_iter),
            update_micro_batch=int(args.micro_batch),
            aux_coef=float(args.aux_coef),
            handover_curriculum=bool(args.handover_curriculum),
            eval_every=10**9,
            full_eval_steps=(),
            save_every=10**9,
            env_workers=int(args.env_workers),
            resume=None,
        )
        trainer_p1 = M6Trainer(cfg_p1)
        setup_s = time.perf_counter() - t_setup0

        _cuda_sync_and_reset_peak(device)
        t0 = time.perf_counter()
        steps_done = 0
        sim_ticks_total = 0
        last_loss = None
        for step in range(1, max_steps + 1):
            if steps_done > 0 and (time.perf_counter() - t0) >= budget_s:
                break
            p_stu = phase1_student_prob(step)
            lr_now = phase1_lr_at(step, int(cfg_p1.phase1_iters), float(cfg_p1.phase1_lr), int(cfg_p1.lr_warmup_steps), 0.15)
            traj, cs = trainer_p1.phase1_collect(step, p_stu)
            trainer_p1.recent_ring.append(traj)
            us = trainer_p1.phase1_update(lr_now)
            steps_done += 1
            sim_ticks_total += int(cs.get("sim_ticks", 0))
            last_loss = _clean_float(us.get("loss_total"))
            if (time.perf_counter() - t0) >= budget_s:
                break
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        wall_s = max(1e-6, time.perf_counter() - t0)
        peak_alloc_gb, peak_reserved_gb = _cuda_peak_vram_gb(device)
        ema_pol = copy.deepcopy(trainer_p1.ema_policy).eval()
        ckpt_path = save_deploy_checkpoint(ema_pol, arm_out_dir / "actor.pt", checkpoint_step=steps_done)
        params = int(m6_param_count(ema_pol))
        del trainer_p1
    else:
        cfg_p2 = RLOOV2TrainConfig(
            arch=str(args.arch),  # type: ignore[arg-type]
            model_size=(str(args.m7_preset) if str(args.arch) == "m7_deep" else str(args.size)),
            init_from=args.init_from,
            out_dir=str(arm_out_dir),
            steps=max(1, min(max_steps, int(args.lr_horizon_steps))),
            seed=int(args.seed),
            device=dev_str,
            batch_units=int(args.batch_units),
            group_size=int(args.group_size),
            t_bptt=int(args.t_bptt),
            t_tail=int(args.t_tail),
            microbatch_units=int(args.micro_batch),
            grad_accum_batches=int(args.grad_accum_batches),
            lr=float(args.lr),
            bf16=bool(args.bf16),
            grad_ckpt=bool(args.grad_ckpt),
            use_compact_ms=True,
            single_slot_mv=bool(single_slot_mv),
            shape_bucketing=bool(args.shape_bucketing),
            cuda_graph_rollout=bool(args.cuda_graph_rollout),
            compile_model=bool(args.compile_model),
            use_handover_curriculum=bool(args.handover_curriculum),
            eval_every=10**9,
            eval_mode="none",
            full_eval_steps=(),
            save_every=10**9,
            env_workers=int(args.env_workers),
            resume=None,
        )
        trainer_p2 = RLOOV2Trainer(cfg_p2)
        setup_s = time.perf_counter() - t_setup0

        _cuda_sync_and_reset_peak(device)
        t0 = time.perf_counter()
        steps_done = 0
        last_loss = None
        for step in range(1, max_steps + 1):
            if steps_done > 0 and (time.perf_counter() - t0) >= budget_s:
                break
            row = trainer_p2.train_step(step)
            steps_done += 1
            last_loss = _clean_float(row.get("loss_total"))
            if (time.perf_counter() - t0) >= budget_s:
                break
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        wall_s = max(1e-6, time.perf_counter() - t0)
        sim_ticks_total = int(trainer_p2.cum_sim_ticks)
        peak_alloc_gb, peak_reserved_gb = _cuda_peak_vram_gb(device)
        ema_pol = copy.deepcopy(trainer_p2.ema_policy).eval()
        ckpt_path = save_deploy_checkpoint(ema_pol, arm_out_dir / "actor.pt", checkpoint_step=steps_done)
        params = int(m6_param_count(ema_pol))
        del trainer_p2

    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats = {
        "single_slot_mv": bool(single_slot_mv),
        "trainer": str(args.trainer),
        "arch": _policy_arch_version(ema_pol),
        "model_name": _policy_model_name(ema_pol),
        "params": params,
        "budget_s": round(budget_s, 3),
        "setup_s": round(setup_s, 3),
        "wall_clock_s": round(wall_s, 3),
        "wall_clock_min": round(wall_s / 60.0, 4),
        "steps_completed": int(steps_done),
        "sim_ticks_total": int(sim_ticks_total),
        "steps_per_min": round(float(steps_done) / (wall_s / 60.0), 3),
        "ticks_per_sec": round(float(sim_ticks_total) / wall_s, 2),
        "peak_alloc_gb": peak_alloc_gb,
        "peak_reserved_gb": peak_reserved_gb,
        "last_loss_total": last_loss,
        "checkpoint_path": str(ckpt_path),
    }
    return ema_pol, stats


# ==============================================================================
# Clean Formatting: Speed/VRAM + Table 1 (Legacy Verbatim) + Table 2 (New Conds)
# ==============================================================================
def _fmt_opt(val: Optional[float], prec: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    return f"{float(val):.{prec}f}{suffix}"


def format_benchmark_tables(report: Mapping[str, Any]) -> str:
    """Format crisp Markdown/ASCII tables separating Speed/VRAM, Table 1 (Legacy), and Table 2 (New Conditions)."""
    lines: list[str] = []
    arms: Mapping[str, Mapping[str, Any]] = report.get("arms") or {}
    arm_names = list(arms.keys())

    lines.append("=" * 96)
    lines.append("SAME-WALL-CLOCK SINGLE-SLOT VS DUAL-SLOT BENCHMARK REPORT")
    lines.append("=" * 96)

    # Section 0: Speed, Peak VRAM & Wall Clock (when train telemetry present)
    has_train = any(isinstance(arms[a].get("train"), Mapping) for a in arm_names)
    if has_train:
        lines.append("\n[0] End-to-End Wall-Clock Speed & Peak VRAM")
        lines.append(
            f"{'Arm':<14} {'SingleSlot':<10} {'Steps':>7} {'Steps/min':>10} {'Ticks/sec':>11} "
            f"{'PeakAllocGB':>12} {'PeakResGB':>10} {'Wall(s)':>9}"
        )
        lines.append("-" * 96)
        for an in arm_names:
            tr = arms[an].get("train") or {}
            lines.append(
                f"{an:<14} {str(bool(tr.get('single_slot_mv'))):<10} "
                f"{int(tr.get('steps_completed', 0)):>7} "
                f"{_fmt_opt(tr.get('steps_per_min'), 2):>10} "
                f"{_fmt_opt(tr.get('ticks_per_sec'), 1):>11} "
                f"{_fmt_opt(tr.get('peak_alloc_gb'), 3):>12} "
                f"{_fmt_opt(tr.get('peak_reserved_gb'), 3):>10} "
                f"{_fmt_opt(tr.get('wall_clock_s'), 2):>9}"
            )

    # Table 1: Legacy DEV Suites (Verbatim)
    if any(isinstance(arms[a].get("table1_legacy_dev"), Mapping) for a in arm_names):
        lines.append("\n[Table 1] Legacy DEV Suites — Verbatim (ZERO modification to any suite or ref)")
        brefs0 = next(
            (
                (arms[a].get("table1_legacy_dev") or {}).get("bench_refs")
                for a in arm_names
                if isinstance((arms[a].get("table1_legacy_dev") or {}).get("bench_refs"), Mapping)
            ),
            None,
        )
        if isinstance(brefs0, Mapping):
            lines.append(
                f"  Anchors (same version): Hold=0.0 | Static-MPC={_fmt_opt(brefs0.get('static_mpc'), 2)} | "
                f"OmniPlan={_fmt_opt(brefs0.get('omniplan'), 2)} | Causal Oracle=100.0"
            )
        lines.append(
            f"{'Arm':<14} {'Mode':<12} {'Score(0-100)':>12} {'Safe%':>8} {'Mean J':>9} "
            f"{'quiet33 ko':>11} {'q33 pre32_ib':>13}"
        )
        lines.append("-" * 96)
        for an in arm_names:
            t1 = arms[an].get("table1_legacy_dev") or {}
            q33 = t1.get("quiet33") if isinstance(t1.get("quiet33"), Mapping) else None
            q_ko = f"{q33['knocked_out']}/{q33['n']}" if q33 else "n/a"
            q_ib = _fmt_opt(q33.get("pre32_in_band_pct"), 2, "%") if q33 else "n/a"
            lines.append(
                f"{an:<14} {str(t1.get('mode', 'n/a')):<12} "
                f"{_fmt_opt(t1.get('bench_score'), 2):>12} "
                f"{_fmt_opt(t1.get('mean_safe_pct'), 2, '%'):>8} "
                f"{_fmt_opt(t1.get('mean_j'), 4):>9} "
                f"{q_ko:>11} {q_ib:>13}"
            )
        lines.append("\n  Per-Suite Legacy DEV Breakdown (All 7 Suites Verbatim):")
        hdr = f"  {'Suite':<24}" + "".join(f" | {an + ' (0-100 / Safe / J)':<28}" for an in arm_names)
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for sname in DEFAULT_SUITE_ORDER:
            row_s = f"  {sname:<24}"
            for an in arm_names:
                sr = ((arms[an].get("table1_legacy_dev") or {}).get("suites") or {}).get(sname) or {}
                sc_s = _fmt_opt(sr.get("score_0_100"), 2) if sr.get("score_0_100") is not None else str(sr.get("status", "n/a"))
                cell = f"{sc_s} / {_fmt_opt(sr.get('safe_pct'), 1, '%')} / {_fmt_opt(sr.get('mean_j'), 3)}"
                row_s += f" | {cell:<28}"
            lines.append(row_s)

    # Table 2: Condition Breakdowns (Reported Separately — SAME Canonical Whole-Plant 0-100 Scorer)
    if any(isinstance(arms[a].get("table2_new_conditions"), Mapping) for a in arm_names):
        cond_anc = report.get("condition_anchors")
        if isinstance(cond_anc, Mapping) and cond_anc:
            anc_parts = []
            for sname in NEW_CONDITION_SUITES:
                sa = cond_anc.get(sname)
                if isinstance(sa, Mapping):
                    anc_parts.append(f"{sname}: Static-MPC={_fmt_opt(sa.get('static_mpc_score_0_100'), 2)}")
            if anc_parts:
                lines.append("\n  Same-Version Anchors (Hold=0.0, Causal Oracle=100.0): " + " | ".join(anc_parts))
        lines.append("\n[Table 2(a)] Pure Direction Disclosure — Verified Write-Point Direction (Same Writable Set, 100% Takeover)")
        lines.append(
            f"{'Arm':<14} {'Suite':<14} {'Score(0-100)':>12} {'Safe%':>7} {'WholePlantJ':>11} {'MV Cov%':>8} {'IssCov%':>8}"
        )
        lines.append("-" * 83)
        for an in arm_names:
            t2v = ((arms[an].get("table2_new_conditions") or {}).get("verified_wp_direction") or {})
            smap = t2v.get("suites") or {}
            for sname in (*NEW_CONDITION_SUITES, "MEAN"):
                r = t2v.get("mean") if sname == "MEAN" else smap.get(sname)
                if not isinstance(r, Mapping):
                    continue
                lines.append(
                    f"{an:<14} {sname:<14} "
                    f"{_fmt_opt(r.get('score_0_100'), 2):>12} "
                    f"{_fmt_opt(r.get('safe_pct'), 1, '%'):>7} "
                    f"{_fmt_opt(r.get('whole_plant_cost'), 4):>11} "
                    f"{_fmt_opt(r.get('takeover_mv_coverage_pct'), 1, '%'):>8} "
                    f"{_fmt_opt(r.get('issuable_opportunity_coverage_pct'), 1, '%'):>8}"
                )

        lines.append(
            "\n[Table 2(b)] Partial Takeover — Hold Write-Point (`du=0`) on Unconfirmed-Direction MVs "
            "(direct_actuator holds valve; outer_pi_sp/built_in_sp holds SP so inner PI keeps regulating)"
        )
        lines.append(
            f"{'Arm':<14} {'Suite':<14} {'Score(0-100)':>12} {'Safe%':>7} {'WholePlantJ':>11} "
            f"{'MV Cov%':>8} {'IssCov%':>8} {'UnitFull%':>10} {'UnitPart%':>10} {'UnitZero%':>10}"
        )
        lines.append("-" * 113)
        for an in arm_names:
            t2d = ((arms[an].get("table2_new_conditions") or {}).get("delegate_unconfirmed_to_hold") or {})
            smap = t2d.get("suites") or {}
            for sname in (*NEW_CONDITION_SUITES, "MEAN"):
                r = t2d.get("mean") if sname == "MEAN" else smap.get(sname)
                if not isinstance(r, Mapping):
                    continue
                lines.append(
                    f"{an:<14} {sname:<14} "
                    f"{_fmt_opt(r.get('score_0_100'), 2):>12} "
                    f"{_fmt_opt(r.get('safe_pct'), 1, '%'):>7} "
                    f"{_fmt_opt(r.get('whole_plant_cost'), 4):>11} "
                    f"{_fmt_opt(r.get('takeover_mv_coverage_pct'), 1, '%'):>8} "
                    f"{_fmt_opt(r.get('issuable_opportunity_coverage_pct'), 1, '%'):>8} "
                    f"{_fmt_opt(r.get('takeover_unit_full_pct'), 1, '%'):>10} "
                    f"{_fmt_opt(r.get('takeover_unit_partial_pct'), 1, '%'):>10} "
                    f"{_fmt_opt(r.get('takeover_unit_zero_pct'), 1, '%'):>10}"
                )

    lines.append("=" * 96)
    return "\n".join(lines)


# ==============================================================================
# CLI Entrypoint
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Strict Same-Wall-Clock Dual-Slot vs Single-Slot Benchmark & Dual-Condition Evaluator"
    )
    ap.add_argument("--eval-only", action="store_true", default=False, help="Skip training and evaluate --dual-ckpt / --single-ckpt directly")
    ap.add_argument("--dual-ckpt", type=str, default=None, help="Path to Dual-Slot deploy checkpoint for --eval-only")
    ap.add_argument("--single-ckpt", type=str, default=None, help="Path to Single-Slot deploy checkpoint for --eval-only")

    # Training benchmark options
    ap.add_argument("--trainer", type=str, default="rloo_v2", choices=("phase1", "rloo_v2"))
    ap.add_argument("--arch", type=str, default="m6", choices=("m6", "m7_deep"))
    ap.add_argument("--size", type=str, default="small", choices=tuple(M6_SIZES.keys()))
    ap.add_argument("--m7-preset", type=str, default="small", choices=tuple(M7_DEEP_SIZES.keys()))
    ap.add_argument("--obs-version", type=str, default=None, choices=("m2_legacy", "clean_v2", "clean_v3"))
    ap.add_argument("--action-space", type=str, default=None, choices=("slew_v1", "box_v2"))
    ap.add_argument("--init-from", type=str, default=None, help="Optional warmstart checkpoint shared by BOTH arms")
    ap.add_argument("--wall-clock-minutes", type=float, default=20.0, help="Exact wall-clock budget per arm in minutes (default: 20)")
    ap.add_argument("--wall-clock-seconds", type=float, default=None, help="Optional override wall-clock budget in seconds (for fast tests)")
    ap.add_argument("--max-steps", type=int, default=None, help="Optional hard cap on steps per arm")
    ap.add_argument("--lr-horizon-steps", type=int, default=500, help="LR schedule denominator steps (matched across both arms)")
    ap.add_argument("--seed", type=int, default=6210)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--shape-bucketing", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--cuda-graph-rollout", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--b3-fastpath", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--handover-curriculum", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16, help="Phase-1 batch size")
    ap.add_argument("--batch-units", type=int, default=4, help="RLOO-v2 base batch units")
    ap.add_argument("--group-size", type=int, default=4, help="RLOO-v2 group size")
    ap.add_argument("--episode-steps", type=int, default=192, help="Phase-1 episode horizon")
    ap.add_argument("--max-prehistory", type=int, default=64, help="Phase-1 max prehistory")
    ap.add_argument("--updates-per-iter", type=int, default=4, help="Phase-1 updates per iter")
    ap.add_argument("--micro-batch", type=int, default=4, help="Microbatch size / microbatch units")
    ap.add_argument("--grad-accum-batches", type=int, default=1, help="RLOO-v2 grad accum batches")
    ap.add_argument("--t-bptt", type=int, default=128, help="RLOO-v2 BPTT window")
    ap.add_argument("--t-tail", type=int, default=64, help="RLOO-v2 tail rollout horizon")
    ap.add_argument("--aux-coef", type=float, default=0.20, help="Phase-1 aux physics coef")
    ap.add_argument("--env-workers", type=int, default=0)

    # Evaluation options (Table 1 + Table 2)
    ap.add_argument(
        "--eval-mode",
        type=str,
        default="full_720",
        choices=("full_720", "screen_384", "custom", "none"),
        help="Table 1 + Table 2 evaluation horizon ('full_720' default verbatim 720-step Full DEV)",
    )
    ap.add_argument("--eval-steps", type=int, default=720, help="Used when --eval-mode custom")
    ap.add_argument("--eval-n-scale", type=float, default=1.0, help="Used when --eval-mode custom")
    ap.add_argument(
        "--reanchor-live",
        action="store_true",
        default=False,
        help="Re-compute Hold=0 / Static-MPC / Causal Oracle=100 anchors live on the current Hflash version",
    )
    ap.add_argument("--out-dir", type=str, default="runs/bench_single_slot_wallclock")
    ap.add_argument("--json-out", type=str, default=None, help="Optional explicit JSON output path (defaults to <out-dir>/report.json)")
    return ap


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(args.device)
    dev_str = str(dev)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_policies: dict[str, M6Policy] = {}
    arm_reports: dict[str, dict[str, Any]] = {}

    if args.eval_only:
        if not args.dual_ckpt and not args.single_ckpt:
            raise ValueError("--eval-only requires at least one of --dual-ckpt or --single-ckpt")
        if args.dual_ckpt:
            pol_d, meta_d = load_m6_or_m7_deep_checkpoint(args.dual_ckpt, device=dev, weights_only=True)
            arm_policies["dual_slot"] = pol_d
            arm_reports["dual_slot"] = {"checkpoint_meta": meta_d, "single_slot_mv": bool(getattr(pol_d.cfg, "single_slot_mv", False))}
        if args.single_ckpt:
            pol_s, meta_s = load_m6_or_m7_deep_checkpoint(args.single_ckpt, device=dev, weights_only=True)
            arm_policies["single_slot"] = pol_s
            arm_reports["single_slot"] = {"checkpoint_meta": meta_s, "single_slot_mv": bool(getattr(pol_s.cfg, "single_slot_mv", False))}
    else:
        for arm_name, ss_flag in (("dual_slot", False), ("single_slot", True)):
            pol, tr_stats = run_same_wallclock_train_arm(
                single_slot_mv=ss_flag,
                args=args,
                arm_out_dir=out_dir / arm_name,
                device=dev,
            )
            arm_policies[arm_name] = pol
            arm_reports[arm_name] = {
                "single_slot_mv": bool(ss_flag),
                "train": tr_stats,
            }

    condition_anchors_summary: dict[str, dict[str, Any]] = {}
    if args.eval_mode != "none":
        if args.eval_mode == "full_720":
            eval_steps, eval_n_scale = 720, 1.0
        elif args.eval_mode == "screen_384":
            eval_steps, eval_n_scale = 384, 0.5
        else:
            eval_steps, eval_n_scale = int(args.eval_steps), float(args.eval_n_scale)

        anchors = build_wired_condition_anchors(
            steps=eval_steps,
            n_scale=eval_n_scale,
            device="cpu",
            reanchor_live=bool(getattr(args, "reanchor_live", False)),
        )
        for sk, anc in anchors.items():
            condition_anchors_summary[sk] = {
                "n_units": int(anc["n_units"]),
                "steps": int(anc["steps"]),
                "hold_score_0_100": 0.0,
                "hold_whole_plant_cost": anc["hold_whole_plant_cost"],
                "static_mpc_score_0_100": anc["static_mpc_score_0_100"],
                "static_mpc_whole_plant_cost": anc["static_mpc_whole_plant_cost"],
                "static_mpc_safe_pct": anc["static_mpc_safe_pct"],
                "oracle_score_0_100": 100.0,
                "oracle_whole_plant_cost": anc["oracle_whole_plant_cost"],
                "batch_sha256_auto": anc["batch_sha256_auto"],
                "batch_digest_version": anc["batch_digest_version"],
                "anchor_source": anc["anchor_source"],
            }
        for arm_name, pol in arm_policies.items():
            arm_reports[arm_name]["table1_legacy_dev"] = evaluate_table1_legacy_dev(
                pol, steps=eval_steps, n_scale=eval_n_scale, device=dev_str
            )
            arm_reports[arm_name]["table2_new_conditions"] = evaluate_table2_new_conditions(
                pol, anchors, device=dev_str
            )

    summary_delta: dict[str, Any] = {}
    if "dual_slot" in arm_reports and "single_slot" in arm_reports:
        tr_d = arm_reports["dual_slot"].get("train")
        tr_s = arm_reports["single_slot"].get("train")
        if isinstance(tr_d, Mapping) and isinstance(tr_s, Mapping):
            spm_d = float(tr_d.get("steps_per_min") or 0.0)
            spm_s = float(tr_s.get("steps_per_min") or 0.0)
            tps_d = float(tr_d.get("ticks_per_sec") or 0.0)
            tps_s = float(tr_s.get("ticks_per_sec") or 0.0)
            vram_d = float(tr_d.get("peak_alloc_gb") or 0.0)
            vram_s = float(tr_s.get("peak_alloc_gb") or 0.0)
            summary_delta["steps_per_min_speedup_x"] = round(spm_s / spm_d, 4) if spm_d > 0 else None
            summary_delta["ticks_per_sec_speedup_x"] = round(tps_s / tps_d, 4) if tps_d > 0 else None
            summary_delta["peak_alloc_vram_delta_gb"] = round(vram_s - vram_d, 4)
            summary_delta["peak_alloc_vram_saving_pct"] = (
                round(100.0 * (vram_d - vram_s) / vram_d, 2) if vram_d > 0 else None
            )

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "env_version": {
            "hflash_version": str(getattr(hflash, "__version__", "unknown")),
            "obs_version": str(DEFAULT_OBS_VERSION),
            "batch_digest_mode": "auto",
            "scorer": "dev_diag_720_whole_plant_0_100",
        },
        "execution_semantics": {
            "table1_legacy_dev": "legacy_verbatim_full_takeover",
            "table2a_verified_wp_direction": "pure_direction_disclosure_same_writable_set",
            "table2b_delegate_unconfirmed_to_hold": "partial_takeover_hold_write_point_du0",
            "hold_write_point_definition": (
                "du=0 holds write-point constant: actuator position stays constant on direct_actuator valves; "
                "setpoint stays constant so the inner PI continues regulating on outer_pi_sp and built_in_sp ports"
            ),
        },
        "device": dev_str,
        "eval_mode": str(args.eval_mode),
        "eval_only": bool(args.eval_only),
        "reanchor_live": bool(getattr(args, "reanchor_live", False)),
        "unseen_wired_seed": int(UNSEEN_WIRED_SEED),
        "condition_anchors": condition_anchors_summary,
        "arms": arm_reports,
        "comparison": summary_delta,
    }
    json_path = Path(args.json_out).expanduser() if args.json_out else (out_dir / "report.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(dumps_strict_json(report, indent=2) + "\n", encoding="utf-8")
    report["json_path"] = str(json_path)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_benchmark(args)
    print(format_benchmark_tables(report), flush=True)
    print(f"Wrote strict JSON report ({report['schema']}) -> {report['json_path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
