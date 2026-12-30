#!/usr/bin/env python3
"""#591 Handover Memory Attribution & Continuous-Scale Partial-Prior Diagnostic CLI.

Operationalizes both the `#591` (`16:06 CST`) research guidance and Swarm N's verification
protocol as a fast, reusable, strictly Pure-DEV evaluation CLI working on ANY deployable
`AIO M.6` / `AIO M.7` / `AIO M.2` checkpoint, `Hold`, or `PublicController` plugin (CPU or CUDA):

  1. **Protocol 1 (`--mode memory-attribution`) — Same-`SimState` 3-Arm Handover Memory Attribution**:
     Given a batch of blind unknown-sign plants (default: SISO blind `prior_mode="none"` with
     configurable `k_probe=16` pre-handover PRBS or incumbent-controller window):
       - **Arm A (`cold`)**: Controller starts cold at `t = 0` with zero pre-handover excitation.
       - **Arm B (`wipe_memory`)**: Plant runs `k_probe` ticks of pre-handover excitation ->
         clone exact post-probe `SimState` -> reset controller state (wipe memory, zero history) ->
         run controller on identical remaining horizon & exogenous disturbances.
       - **Arm C (`keep_memory`)**: Plant runs identical `k_probe` ticks -> clone BIT-IDENTICAL
         post-probe `SimState` -> KEEP controller state populated via `observe_external_step` over
         those `k_probe` ticks -> run controller on identical remaining horizon & disturbances.
     Outputs exact causal attribution decomposition:
       - `Delta_state = Score(wipe_memory) - Score(cold)` (pure plant-state / handover shift)
       - `Delta_mem   = Score(keep_memory) - Score(wipe_memory)` (pure neural memory / in-context ID)
       - Exact identity: `Score(keep_memory) - Score(cold) == Delta_state + Delta_mem`
     Plus unified `0-100` score (`0=Hold`, `100=Causal Oracle`), Safety %, raw `J`,
     `first_tick_sign_acc`, and §3.8 action-effort (`tv_mv`, `quiet_|a|`) side-by-side!

  2. **Protocol 2 (`--mode handover-sweep`) — Partial-Prior & Continuous-Scale Sweep**:
     Evaluates any checkpoint across all 5 independent `(gain_sign, pairing)` prior disclosure
     modes from `aio/m6/handover_curriculum.py` (`full`, `sign_only`, `pair_only`, `partial_mixed`,
     `none`) AND a configurable continuous scale ladder (e.g. `--scales 1,4,12,24,48`), outputting
     clean GitHub-Flavored Markdown + strict RFC-8259 JSON (`allow_nan=False`).

Examples:
  # Protocol 1: Same-SimState 3-arm handover memory attribution on an M.6 / M.7 checkpoint
  python scripts/eval_handover_attribution.py \\
      --mode memory-attribution --ckpt runs/m6/actor.pt --k-probe 16 --steps 384 --device cuda

  # Protocol 2: 5-mode partial-prior x continuous-scale sweep
  python scripts/eval_handover_attribution.py \\
      --mode handover-sweep --ckpt runs/m6/actor.pt --scales 1,4,12,24,48 --json-out sweep.json

  # Run both protocols on Hold baseline (sanity check: 0.00/100 across all arms & scales)
  python scripts/eval_handover_attribution.py --mode both --hold --scales 1,4,12 --steps 128
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.arena import M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.dev_diag_720 import (
    DEV_BENCH_SCORE_MAX,
    DEV_BENCH_SCORE_MIN,
    _build_orthogonal_probe_schedule,
)
from aio.m4.dev_v2 import (
    BENCH_V2_SEED_RANGE,
    load_dev_v2_controller,
    normalize_dev_v2_controller,
    resolve_device,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.handover_curriculum import (
    PriorDisclosureMask,
    PriorMode,
    apply_generalized_prior_mask,
    build_continuous_mixed_scale_batch,
    sample_continuous_mixed_scale_spec,
    sample_prior_disclosure_mask,
)
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.bench.suites import SUITES as HFLASH_BENCH_SUITES
from hflash.core.step import observe, reset, step
from hflash.core.types import DMAX, HORIZON, L_FAIL, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.protocol.obs import Obs, PublicSpec
from scripts.eval_siso_dev import SISO_DEV_CATEGORIES, build_siso_unit

# ==============================================================================
# Schemas, Canonical Mode Registry, & Pure-DEV Anti-Leakage Seed Constants
# ==============================================================================
MEMORY_ATTRIBUTION_SCHEMA: str = "aio-handover-memory-attribution/1.0"
HANDOVER_SWEEP_SCHEMA: str = "aio-handover-partial-prior-sweep/1.0"
HANDOVER_BUNDLE_SCHEMA: str = "aio-handover-attribution-bundle/1.0"

# Canonical 5-mode prior disclosure labels matching `#591` & `aio/m6/handover_curriculum.py`.
# `partial_mixed` maps directly to `handover_curriculum.py`'s `partial_both` mode (both names accepted).
SWEEP_PRIOR_MODES: tuple[str, ...] = (
    "full",
    "sign_only",
    "pair_only",
    "partial_mixed",
    "none",
)

PRIOR_MODE_TO_CURRICULUM: dict[str, PriorMode] = {
    "full": "full",
    "sign_only": "sign_only",
    "pair_only": "pair_only",
    "partial_mixed": "partial_both",
    "partial_both": "partial_both",
    "none": "none",
}

ATTRIBUTION_ARMS: tuple[Literal["cold", "wipe_memory", "keep_memory"], ...] = (
    "cold",
    "wipe_memory",
    "keep_memory",
)

# Dedicated Pure-DEV seed spaces (strictly inside 991000..995999, 100% disjoint from
# Training <880000 / [10M, 800M), Frozen H5 v1 500000..600000, and Official Bench v2 880100..880999).
DEFAULT_SISO_BLIND_SEEDS: tuple[int, ...] = (991_014, 991_015)
MEM_ATTR_EXTRA_SEED_BASE: int = 993_000
SWEEP_DEFAULT_SEED_BASE: int = 994_000

_FROZEN_H5_SEEDS: frozenset[int] = frozenset(int(s.seed) for s in HFLASH_BENCH_SUITES.values())


# ==============================================================================
# Strict RFC-8259 JSON Sanitization & Seed-Disjointness Guard
# ==============================================================================
def _clean_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return 0.0 if f == 0.0 else f


def _mean_finite(vals: Sequence[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return None
    m = float(sum(xs) / len(xs))
    return 0.0 if m == 0.0 else m


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if not math.isfinite(f) else (0.0 if f == 0.0 else f)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return str(obj)


def dumps_strict_json(payload: Mapping[str, Any], *, indent: Optional[int] = 2) -> str:
    """Serialize report strictly under RFC-8259 (`allow_nan=False`)."""
    return json.dumps(_sanitize_json(payload), indent=indent, allow_nan=False)


def _assert_pure_dev_seed(seed: int) -> None:
    """Fail-closed guard preventing accidental collision with frozen eval or training seed bands."""
    s = int(seed)
    bv2_lo, bv2_hi = BENCH_V2_SEED_RANGE
    dv_lo, dv_hi = DEV_VAL_SEED_RANGE
    if s in _FROZEN_H5_SEEDS:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: seed {s} matches a frozen H5 bench seed")
    if bv2_lo <= s <= bv2_hi:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: seed {s} falls in Official Bench v2 [{bv2_lo}, {bv2_hi}]")
    for elo, ehi in EVAL_SEED_RANGES:
        if elo <= s <= ehi:
            raise ValueError(f"ZERO-LEAKAGE VIOLATION: seed {s} falls in frozen EVAL_SEED_RANGES [{elo}, {ehi}]")
    if M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX:
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: seed {s} falls in M4/M5/M6 train band [{M4_TRAIN_SEED_MIN}, {M4_TRAIN_SEED_MAX}]"
        )
    if s >= M4_EVAL_SEED_BASE:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: seed {s} >= M4_EVAL_SEED_BASE ({M4_EVAL_SEED_BASE})")
    if dv_lo <= s <= dv_hi:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: seed {s} collides with legacy DEV_VAL_SEED_RANGE")


def resolve_curriculum_prior_mode(mode: str) -> tuple[str, PriorMode]:
    """Validate prior mode label and return `(display_label, curriculum_mode)`."""
    raw = str(mode).strip()
    if raw not in PRIOR_MODE_TO_CURRICULUM:
        raise ValueError(
            f"Unsupported prior mode={mode!r}; expected one of {tuple(PRIOR_MODE_TO_CURRICULUM.keys())}"
        )
    return raw, PRIOR_MODE_TO_CURRICULUM[raw]


# ==============================================================================
# SimState Bit-Identity & Cryptographic Fingerprinting (Harness-Only, Never Leaked)
# ==============================================================================
def _iter_sim_state_tensors(st: SimState) -> list[tuple[str, Optional[torch.Tensor]]]:
    items: list[tuple[str, Optional[torch.Tensor]]] = []
    for fld in fields(SimState):
        val = getattr(st, fld.name)
        items.append((fld.name, val if isinstance(val, torch.Tensor) else None))
    if st.wiring_state is not None:
        ws_dict = st.wiring_state.state_dict()
        for wk in sorted(ws_dict.keys()):
            wv = ws_dict[wk]
            items.append((f"wiring_state.{wk}", wv if isinstance(wv, torch.Tensor) else None))
    return items


def hash_sim_state(st: SimState) -> str:
    """Return deterministic SHA-256 hex digest over all exact tensor bit patterns in `SimState`."""
    h = hashlib.sha256()
    for name, t in _iter_sim_state_tensors(st):
        h.update(name.encode("utf-8"))
        if t is None:
            h.update(b"<None>")
        else:
            tc = t.detach().cpu().contiguous()
            h.update(str(tc.dtype).encode("utf-8"))
            h.update(str(tuple(tc.shape)).encode("utf-8"))
            h.update(tc.numpy().tobytes())
    return h.hexdigest()


def compare_sim_states_exact(st_a: SimState, st_b: SimState) -> tuple[bool, float]:
    """Check strict bit-exact tensor equality between two `SimState` objects (returns `(bit_equal, max_abs_diff)`)."""
    ta = dict(_iter_sim_state_tensors(st_a))
    tb = dict(_iter_sim_state_tensors(st_b))
    if set(ta.keys()) != set(tb.keys()):
        return False, float("inf")
    bit_equal = True
    max_diff = 0.0
    for k in sorted(ta.keys()):
        va, vb = ta[k], tb[k]
        if va is None and vb is None:
            continue
        if (va is None) != (vb is None):
            return False, float("inf")
        assert va is not None and vb is not None
        if va.shape != vb.shape or va.dtype != vb.dtype:
            return False, float("inf")
        va_c = va.detach().cpu().contiguous()
        vb_c = vb.detach().cpu().contiguous()
        if va_c.numpy().tobytes() != vb_c.numpy().tobytes():
            bit_equal = False
        if va_c.dtype == torch.bool:
            diff = float((va_c != vb_c).any().item())
        else:
            diff = float((va_c.to(torch.float64) - vb_c.to(torch.float64)).abs().max().item()) if va_c.numel() > 0 else 0.0
        if not math.isfinite(diff):
            max_diff = float("inf")
        elif diff > max_diff:
            max_diff = diff
    return bit_equal, max_diff


# ==============================================================================
# Plant Builders, Pre-Handover Excitation, & Public-Only Rollout Primitives
# ==============================================================================
def _build_blind_unit(
    *,
    unit_idx: int,
    seed: int,
    steps: int,
    plant_scale: int,
    device: str,
    calm: bool,
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build one deterministic Pure-DEV plant at `plant_scale` (1 -> SISO blind, >=2 -> mixed scale)."""
    _assert_pure_dev_seed(seed)
    n_scale = int(plant_scale)
    if n_scale < 1:
        raise ValueError(f"plant_scale must be >= 1, got {plant_scale}")
    if n_scale == 1:
        blind_cat = SISO_DEV_CATEGORIES[7]  # `blind_unknown_sign` ("standard_v2", (1, 1, 1, 0), unpaired=True)
        batch, st0 = build_siso_unit(blind_cat, unit_idx, seed, steps=steps, device=device)
        if calm:
            st0 = reset(batch, calm=True)
        info = {
            "pack_kind": "siso_1x1",
            "total_cv": int(batch.ncv),
            "total_mv": int(batch.nmv),
            "n_independent": 1,
            "coupled_shapes": [],
        }
        return batch, st0, info

    rng = random.Random(int(seed) + 17 * n_scale)
    spec = sample_continuous_mixed_scale_spec(rng, max_loops=n_scale, min_loops=n_scale)
    batch, st0, info_raw = build_continuous_mixed_scale_batch(
        spec,
        batch_size=1,
        steps=int(steps),
        prehistory_steps=0,
        quiet=False,
        seed=int(seed),
        device=device,
    )
    if calm:
        st0 = reset(batch, calm=True)
    info = {
        "pack_kind": str(spec.pack_kind),
        "total_cv": int(batch.ncv),
        "total_mv": int(batch.nmv),
        "n_independent": int(spec.n_independent),
        "coupled_shapes": [list(s) for s in spec.coupled_shapes],
        "spec": info_raw.get("spec"),
    }
    return batch, st0, info


def _build_sweep_batch(
    *,
    scale: int,
    units_per_scale: int,
    steps: int,
    prehistory_steps: int,
    seed: int,
    device: str,
    calm: bool,
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build deterministic Pure-DEV batch of `units_per_scale` plants at loop scale `scale`."""
    _assert_pure_dev_seed(seed)
    n_scale = int(scale)
    B = max(1, int(units_per_scale))
    if n_scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")

    if n_scale == 1:
        total_h = max(int(steps) + max(0, int(prehistory_steps)), 32)
        ep_horizon = max(HORIZON, total_h + 32)
        batch = PR.build(
            B,
            seed=int(seed),
            dims=(1, 1, 1, 0),
            family="standard_v2",
            device=device,
            dtype=torch.float32,
            nseg=3,
            dmax=DMAX,
            permute_slots=True,
            quiet=False,
            episode_horizon=ep_horizon,
            event_anchor_tick=max(0, int(prehistory_steps)),
            event_rollout_horizon=int(steps),
            event_phase_mode="five_regime",
        )
        st0 = reset(batch, calm=bool(calm))
        info = {
            "pack_kind": "siso_1x1",
            "total_cv": int(batch.ncv),
            "total_mv": int(batch.nmv),
            "n_independent": 1,
            "coupled_shapes": [],
        }
        return batch, st0, info

    rng = random.Random(int(seed) + 31 * n_scale)
    spec = sample_continuous_mixed_scale_spec(rng, max_loops=n_scale, min_loops=n_scale)
    batch, st0, info_raw = build_continuous_mixed_scale_batch(
        spec,
        batch_size=B,
        steps=int(steps),
        prehistory_steps=max(0, int(prehistory_steps)),
        quiet=False,
        seed=int(seed),
        device=device,
    )
    if calm:
        st0 = reset(batch, calm=True)
    info = {
        "pack_kind": str(spec.pack_kind),
        "total_cv": int(batch.ncv),
        "total_mv": int(batch.nmv),
        "n_independent": int(spec.n_independent),
        "coupled_shapes": [list(s) for s in spec.coupled_shapes],
        "spec": info_raw.get("spec"),
    }
    return batch, st0, info


def _build_safe_prbs_schedule(
    batch: ProcessBatch,
    *,
    k_probe: int,
    probe_amp: float,
) -> torch.Tensor:
    """Build deterministic `(k_probe, B, M)` orthogonal PRBS schedule safely for any `k_probe >= 1`."""
    t_p = int(k_probe)
    amp_f = float(probe_amp)
    if t_p < 1:
        raise ValueError(f"k_probe must be >= 1, got {k_probe}")
    if not (math.isfinite(amp_f) and 0.0 < amp_f <= 1.0):
        raise ValueError(f"probe_amp must be finite in (0, 1], got {probe_amp}")

    dev, dt = batch.device, batch.dtype
    if t_p == 1:
        st0 = reset(batch, calm=True)
        obs0 = observe(batch, st0, 0, unpaired=True)
        mm = obs0["mv_mask"].to(device=dev, dtype=dt)
        return (amp_f * mm).unsqueeze(0)

    # Largest power of 2 <= t_p via battle-tested orthogonal Hadamard schedule, wrapping remainder cleanly
    pow2 = 1
    while pow2 * 2 <= t_p:
        pow2 *= 2
    base = _build_orthogonal_probe_schedule(batch, probe_steps=pow2, amp=amp_f)  # (pow2, B, M)
    if pow2 == t_p:
        return base
    idx = torch.arange(t_p, device=dev) % pow2
    return base.index_select(0, idx).contiguous()


def _compute_incumbent_prehistory_action(
    obs_true: Obs,
    *,
    k: int,
    probe_amp: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute a deterministic legacy incumbent P-controller + small dither action strictly inside the harness."""
    cv_val = obs_true["cv_value"].to(device=device, dtype=torch.float64)
    cv_tgt = obs_true["cv_target"].to(device=device, dtype=torch.float64)
    cv_tol = (
        obs_true["cv_tol"] if obs_true.get("cv_tol") is not None else obs_true["cv_band"]
    ).to(device=device, dtype=torch.float64).clamp_min(1e-6)
    cv_mask = obs_true["cv_mask"].to(device=device, dtype=torch.float64)
    cv_trk = obs_true["cv_is_tracked"].to(device=device, dtype=torch.float64)
    cv_dv = obs_true["cv_is_dv"].to(device=device, dtype=torch.float64)
    cv_w = cv_mask * cv_trk * (1.0 - cv_dv)

    err_norm = ((cv_tgt - cv_val) / cv_tol).clamp(-5.0, 5.0) * cv_w  # (B, C)
    pairing = obs_true["pairing"].to(device=device, dtype=torch.float64)  # (B, C, M)
    gs = obs_true["gain_sign"].to(device=device, dtype=torch.float64)  # (B, M)
    mm = obs_true["mv_mask"].to(device=device, dtype=torch.float64)  # (B, M)
    if obs_true.get("pair_sign") is not None:
        ps = obs_true["pair_sign"].to(device=device, dtype=torch.float64)
    else:
        ps = pairing * torch.where(gs.abs() > 0.5, torch.sign(gs), torch.ones_like(gs))[:, None, :]

    deg = pairing.abs().sum(dim=1).clamp_min(1.0)  # (B, M)
    fb = 0.20 * torch.einsum("bc,bcm->bm", err_norm, ps) / deg

    # Small deterministic per-MV alternating incumbent dither so even calm pre-event windows excite cleanly
    m_idx = torch.arange(mm.shape[-1], device=device, dtype=torch.long)
    phase = ((int(k) // 2) + m_idx) % 2
    dither_sign = torch.where(phase == 0, 1.0, -1.0).to(torch.float64)[None, :]
    dither = 0.5 * float(probe_amp) * dither_sign
    raw = ((fb + dither) * mm).clamp(-1.0, 1.0).to(dtype=dtype)
    _, clipped = compute_public_write_auth_and_clip(
        obs_true, raw, device=device, unbatched=False, use_fp64=(device.type == "cpu")
    )
    return clipped.to(device=device, dtype=dtype)


def _is_unit_in_band(obs_true: Obs) -> torch.Tensor:
    """Return `(B,)` bool tensor: True iff ALL active tracked/zone non-DV CVs are in-band/within tolerance."""
    cv_val = obs_true["cv_value"].to(torch.float64)
    cv_tgt = obs_true["cv_target"].to(torch.float64)
    cv_lo = obs_true["cv_lo"].to(torch.float64)
    cv_hi = obs_true["cv_hi"].to(torch.float64)
    cv_tol = (
        obs_true["cv_tol"] if obs_true.get("cv_tol") is not None else obs_true["cv_band"]
    ).to(torch.float64).clamp_min(1e-9)
    cv_mask = obs_true["cv_mask"].to(torch.float64) > 0.5
    cv_trk = obs_true["cv_is_tracked"].to(torch.float64) > 0.5
    cv_zon = obs_true["cv_is_zone"].to(torch.float64) > 0.5
    cv_dv = obs_true["cv_is_dv"].to(torch.float64) > 0.5

    active_trk = cv_mask & cv_trk & (~cv_dv)
    active_zon = cv_mask & cv_zon & (~cv_dv)
    within_lim = (cv_val >= (cv_lo - 1e-6)) & (cv_val <= (cv_hi + 1e-6))
    within_tol = (cv_val - cv_tgt).abs() <= (cv_tol + 1e-6)

    trk_ok = (~active_trk) | (within_lim & within_tol)
    zon_ok = (~active_zon) | within_lim
    has_any = (active_trk | active_zon).any(dim=-1)
    return has_any & trk_ok.all(dim=-1) & zon_ok.all(dim=-1)


def _make_prior_public_spec(
    batch: ProcessBatch,
    *,
    units: Literal["physical", "normalized"],
    curriculum_mode: PriorMode,
) -> PublicSpec:
    # CRITICAL: Only set `unpaired=True` (`spec.paired=False`) when `curriculum_mode == "none"`.
    # For `sign_only`, `pair_only`, and `partial_both`, `spec.paired=True` preserves the exact
    # selective prior entries produced by `apply_generalized_prior_mask` inside `AIOM6/M7PublicController`!
    return batch.public_spec(units=units, unpaired=(curriculum_mode == "none"))


def _disclosure_fractions(obs_true: Obs, disc: PriorDisclosureMask) -> tuple[float, float]:
    """Return `(sign_disclosure_frac, pair_disclosure_frac)` over active MVs / true edges."""
    mm = obs_true["mv_mask"].to(torch.float64) > 0.5
    gs_elig = mm & (obs_true["gain_sign"].to(torch.float64).abs() > 0.5)
    p_elig = obs_true["pairing"].to(torch.float64).abs() > 0.5
    sm = disc.sign_mask.to(device=gs_elig.device, dtype=torch.bool)
    pm = disc.pair_mask.to(device=p_elig.device, dtype=torch.bool)
    n_gs = int(gs_elig.sum().item())
    n_p = int(p_elig.sum().item())
    sf = float((gs_elig & sm).sum().item() / n_gs) if n_gs > 0 else float(disc.sign_prob)
    pf = float((p_elig & pm).sum().item() / n_p) if n_p > 0 else float(disc.pair_prob)
    return sf, pf


@torch.no_grad()
def _run_prehistory_prefix(
    batch: ProcessBatch,
    st_init: SimState,
    *,
    k_probe: int,
    probe_amp: float,
    prehistory_kind: Literal["prbs", "incumbent"],
    curriculum_mode: PriorMode,
    disc: PriorDisclosureMask,
    units: Literal["physical", "normalized"],
    calm: bool,
) -> tuple[SimState, list[tuple[Obs, torch.Tensor]], float]:
    """Execute `k_probe` pre-handover ticks, returning `(st_post_probe, masked_pre_trace, pre_tv_mv)`."""
    dev, dt = batch.device, batch.dtype
    n_pre = int(k_probe)
    st = st_init.clone()
    prbs_sched = (
        _build_safe_prbs_schedule(batch, k_probe=n_pre, probe_amp=probe_amp)
        if prehistory_kind == "prbs"
        else None
    )

    mvm_f = (batch.c["mvm"] > 0).to(device=dev, dtype=torch.float64)
    active_mvs = mvm_f.sum(dim=-1).clamp_min(1.0)
    slew_b = batch.c["slew"].to(device=dev, dtype=torch.float64).clamp_min(1e-12)

    pre_trace: list[tuple[Obs, torch.Tensor]] = []
    tv_steps: list[torch.Tensor] = []

    for k in range(n_pre):
        obs_true = observe(batch, st, k, units=units, unpaired=False)
        obs_masked = apply_generalized_prior_mask(obs_true, curriculum_mode, mask=disc)
        if prehistory_kind == "prbs":
            assert prbs_sched is not None
            raw_act = prbs_sched[k].clone()
            _, act_k = compute_public_write_auth_and_clip(
                obs_true, raw_act, device=dev, unbatched=False, use_fp64=(dev.type == "cpu")
            )
            act_k = act_k.to(device=dev, dtype=dt)
        else:
            act_k = _compute_incumbent_prehistory_action(
                obs_true, k=k, probe_amp=probe_amp, device=dev, dtype=dt
            )
        pre_trace.append((obs_masked, act_k.clone()))

        u_before = st.u.to(device=dev, dtype=torch.float64)
        st, _out = step(batch, st, act_k, k, guard_mode="adaptive", calm=calm, unpermute=True)
        du = ((st.u.to(device=dev, dtype=torch.float64) - u_before).abs() / slew_b) * mvm_f
        tv_steps.append(du.sum(dim=-1) / active_mvs)

    pre_tv = float(torch.stack(tv_steps, dim=0).mean().item()) if tv_steps else 0.0
    return st.clone(), pre_trace, pre_tv


@torch.no_grad()
def _rollout_batch(
    batch: ProcessBatch,
    st_start: SimState,
    ctl: Any,
    *,
    start_tick: int,
    end_tick: int,
    units: Literal["physical", "normalized"],
    mode: Literal["public", "hold", "oracle"],
    curriculum_mode: PriorMode = "full",
    disc: Optional[PriorDisclosureMask] = None,
    pre_trace: Optional[Sequence[tuple[Obs, torch.Tensor]]] = None,
    calm: bool = False,
    oracle_horizon: int = 80,
    oracle_replan_every: int = 2,
    compute_first_tick_sign: bool = False,
) -> dict[str, Any]:
    """Run one deterministic batched rollout over `k in [start_tick, end_tick)`.

    Strictly enforces zero simulator object leakage into `ctl`: only masked public `Obs` dicts
    and `PublicSpec` ever cross the controller boundary.
    """
    dev, dt = batch.device, batch.dtype
    B, M = int(batch.n), int(batch.nmv)
    k0, k1 = int(start_tick), int(end_tick)
    n_ticks = k1 - k0
    if n_ticks < 1:
        raise ValueError(f"Empty rollout range [{k0}, {k1})")

    st = st_start.clone()
    stopped = (st.fail | st.tripped).to(device=dev, dtype=torch.bool).clone()
    za = torch.zeros((B, M), dtype=dt, device=dev)

    mvm_f = (batch.c["mvm"] > 0).to(device=dev, dtype=torch.float64)
    active_mvs = mvm_f.sum(dim=-1).clamp_min(1.0)
    slew_b = batch.c["slew"].to(device=dev, dtype=torch.float64).clamp_min(1e-12)

    oracle: Optional[AdaptiveCausalOracleM2] = None
    supports_ext_step = False
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(
            horizon=int(oracle_horizon),
            replan_every=int(oracle_replan_every),
            fast_linear_kernels=True,
        )
        oracle.reset(batch)
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden")
        spec = _make_prior_public_spec(batch, units=units, curriculum_mode=curriculum_mode)
        ctl.reset(spec)
        ext_fn = getattr(ctl, "observe_external_step", None)
        supports_ext_step = callable(ext_fn)
        if pre_trace and supports_ext_step:
            for pre_obs, pre_act in pre_trace:
                # Pass shallow dict copy so controller cannot mutate harness trace buffers
                ext_fn(dict(pre_obs), pre_act.clone())

    eff_loss = torch.zeros((n_ticks, B), dtype=torch.float64, device=dev)
    tv_mv_mat = torch.zeros((n_ticks, B), dtype=torch.float64, device=dev)
    abs_a_mat = torch.zeros((n_ticks, B), dtype=torch.float64, device=dev)
    quiet_mask_mat = torch.zeros((n_ticks, B), dtype=torch.bool, device=dev)
    alive_mat = torch.zeros((n_ticks, B), dtype=torch.bool, device=dev)

    # Per-unit snapshot at the first decisive OOB tick (or `k_first` / fallback `start_tick`)
    decisive_captured: list[bool] = [False] * B
    decisive_snap: list[Optional[tuple[SimState, int, torch.Tensor]]] = [None] * B
    k_first_vec = batch.k_first.detach().cpu().tolist()

    for idx_t, k in enumerate(range(k0, k1)):
        obs_true = observe(batch, st, k, units=units, unpaired=False)
        in_band_k = _is_unit_in_band(obs_true)
        alive_before = ~stopped
        alive_mat[idx_t] = alive_before
        quiet_mask_mat[idx_t] = alive_before & in_band_k

        bad_act = torch.zeros(B, dtype=torch.bool, device=dev)
        if mode == "hold":
            act = za
        elif mode == "oracle":
            assert oracle is not None
            gs = obs_true["gain_sign"]
            mm = obs_true["mv_mask"]
            s_sign = torch.where(gs.abs() > 0.5, torch.sign(gs), torch.ones_like(gs)) * mm
            a_oc, _ = oracle.query(batch, st, k, s_sign, mm)
            a_pub = (a_oc * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            _, act = compute_public_write_auth_and_clip(
                obs_true, a_pub, device=dev, unbatched=False, use_fp64=(dev.type == "cpu")
            )
            act = torch.where(stopped[:, None], za, act.to(device=dev, dtype=dt))
        else:
            obs_pub = (
                apply_generalized_prior_mask(obs_true, curriculum_mode, mask=disc)
                if disc is not None
                else dict(obs_true)
            )
            raw_a = ctl.act(obs_pub)
            a_raw = _normalize_action(raw_a, B, M, dev, dt)
            bad_act = (~torch.isfinite(a_raw)).any(dim=-1)
            act_clamped = a_raw.nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            act = torch.where((stopped | bad_act)[:, None], za, act_clamped)

        if compute_first_tick_sign:
            for u in range(B):
                if decisive_captured[u]:
                    continue
                is_oob = not bool(in_band_k[u].item())
                hit_kf = (k >= int(k_first_vec[u])) and (int(k_first_vec[u]) >= k0)
                if bool(alive_before[u].item()) and (is_oob or hit_kf):
                    decisive_snap[u] = (st.select_units([u]), int(k), act[u : u + 1].detach().clone())
                    decisive_captured[u] = True
                elif idx_t == 0 and decisive_snap[u] is None:
                    # Fallback snapshot at handover tick if unit remains quiet throughout
                    decisive_snap[u] = (st.select_units([u]), int(k), act[u : u + 1].detach().clone())

        mm_pub = obs_true["mv_mask"].to(device=dev, dtype=torch.float64)
        mm_pub_cnt = mm_pub.sum(dim=-1).clamp_min(1.0)
        abs_a_mat[idx_t] = (act.to(torch.float64).abs() * mm_pub).sum(dim=-1) / mm_pub_cnt

        u_before = st.u.to(device=dev, dtype=torch.float64)
        st, out = step(batch, st, act, k, guard_mode="adaptive", calm=calm, unpermute=True)
        bad_step = bad_act | out.fail | out.trip | (~torch.isfinite(out.loss))
        stopped = stopped | bad_step
        alive_after_f = (~stopped).to(torch.float64)

        du = ((st.u.to(device=dev, dtype=torch.float64) - u_before).abs() / slew_b) * mvm_f
        tv_mv_mat[idx_t] = (du.sum(dim=-1) / active_mvs) * alive_after_f
        eff_loss[idx_t] = torch.where(
            stopped,
            torch.full((B,), float(L_FAIL), dtype=torch.float64, device=dev),
            out.loss.to(torch.float64).clamp(0.0, float(L_FAIL)),
        )

    # Aggregate per-unit metrics over `[kf_eff, k1)` (matches `dev-siso-1x1` & `dev-stitch-n48`)
    unit_losses: list[float] = []
    unit_safes: list[bool] = []
    unit_tv_mvs: list[float] = []
    unit_quiet_abs_a: list[Optional[float]] = []
    unit_mean_abs_a: list[float] = []
    unit_quiet_fracs: list[float] = []
    unit_sign_accs: list[Optional[float]] = []
    unit_sign_nonzeros: list[Optional[float]] = []
    unit_decisive_ticks: list[Optional[int]] = []

    for u in range(B):
        kf_u = max(k0, min(int(k_first_vec[u]), k1 - 1))
        rel_start = kf_u - k0
        unit_losses.append(float(eff_loss[rel_start:, u].mean().item()))
        unit_safes.append(not bool(stopped[u].item()))

        al_u = alive_mat[:, u]
        n_al = int(al_u.sum().item())
        unit_tv_mvs.append(float(tv_mv_mat[al_u, u].mean().item()) if n_al > 0 else 0.0)
        unit_mean_abs_a.append(float(abs_a_mat[al_u, u].mean().item()) if n_al > 0 else 0.0)

        qm_u = quiet_mask_mat[:, u]
        n_q = int(qm_u.sum().item())
        unit_quiet_fracs.append(float(n_q / max(n_al, 1)))
        unit_quiet_abs_a.append(float(abs_a_mat[qm_u, u].mean().item()) if n_q > 0 else None)

        if compute_first_tick_sign and decisive_snap[u] is not None:
            st_d, k_d, act_d = decisive_snap[u]  # type: ignore[misc]
            sub_b = batch.select_units([u]) if B > 1 else batch
            ora_d = AdaptiveCausalOracleM2(
                horizon=min(64, int(oracle_horizon)),
                replan_every=2,
                fast_linear_kernels=True,
            )
            ora_d.reset(sub_b)
            obs_d = observe(sub_b, st_d, k_d, units=units, unpaired=False)
            gs_d, mm_d = obs_d["gain_sign"], obs_d["mv_mask"]
            ss_d = torch.where(gs_d.abs() > 0.5, torch.sign(gs_d), torch.ones_like(gs_d)) * mm_d
            a_oc_d, _ = ora_d.query(sub_b, st_d, k_d, ss_d, mm_d)
            a_ora_pub = (a_oc_d * ss_d).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            _, a_ora_clip = compute_public_write_auth_and_clip(
                obs_d, a_ora_pub, device=dev, unbatched=False, use_fp64=(dev.type == "cpu")
            )
            a_ora_v = a_ora_clip[0].to(torch.float64)
            a_ctl_v = act_d[0].to(torch.float64)
            mm_v = mm_d[0].to(torch.float64) > 0.5
            dec_mv = mm_v & (a_ora_v.abs() > 1e-3)
            n_dec = int(dec_mv.sum().item())
            if n_dec > 0:
                nz = (a_ctl_v.abs() > 1e-6) & dec_mv
                corr = nz & (torch.sign(a_ctl_v) == torch.sign(a_ora_v))
                unit_sign_accs.append(float(corr.sum().item() / n_dec))
                unit_sign_nonzeros.append(float(nz.sum().item() / n_dec))
            else:
                unit_sign_accs.append(None)
                unit_sign_nonzeros.append(None)
            unit_decisive_ticks.append(int(k_d))
        else:
            unit_sign_accs.append(None)
            unit_sign_nonzeros.append(None)
            unit_decisive_ticks.append(None)

    return {
        "losses": unit_losses,
        "safes": unit_safes,
        "tv_mvs": unit_tv_mvs,
        "quiet_abs_a": unit_quiet_abs_a,
        "mean_abs_a": unit_mean_abs_a,
        "quiet_fracs": unit_quiet_fracs,
        "first_tick_sign_accs": unit_sign_accs,
        "first_tick_nonzeros": unit_sign_nonzeros,
        "decisive_ticks": unit_decisive_ticks,
        "supports_observe_external_step": bool(supports_ext_step),
    }


def _score_against_anchors(
    losses: Sequence[float],
    hold_losses: Sequence[float],
    oracle_losses: Sequence[float],
) -> tuple[np.ndarray, float]:
    """Compute exact Constitution §4 unified `0-100` bounded scores (`0=Hold`, `100=Causal Oracle`)."""
    c_arr = np.asarray(losses, dtype=np.float64)
    h_arr = np.asarray(hold_losses, dtype=np.float64)
    o_arr = np.asarray(oracle_losses, dtype=np.float64)
    tau_floor = float(compute_tau_floor(h_arr, o_arr))
    _, shaped, _ = per_unit_recovery(c_arr, h_arr, o_arr, tau_floor=tau_floor)
    bounded = np.clip(shaped, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)
    return bounded, tau_floor


# ==============================================================================
# Protocol 1: Same-SimState 3-Arm Handover Memory Attribution
# ==============================================================================
def resolve_memory_attribution_seeds(
    *,
    n_units: int = 4,
    seeds: Optional[Sequence[int]] = None,
) -> list[int]:
    """Return validated deterministic Pure-DEV seed list for Protocol 1."""
    if seeds is not None and len(seeds) > 0:
        out = [int(s) for s in seeds]
    else:
        nu = max(1, int(n_units))
        out = list(DEFAULT_SISO_BLIND_SEEDS[:nu])
        idx = 0
        while len(out) < nu:
            out.append(MEM_ATTR_EXTRA_SEED_BASE + idx)
            idx += 1
    for s in out:
        _assert_pure_dev_seed(s)
    return out


def evaluate_memory_attribution(
    ctl: Any,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    k_probe: int = 16,
    probe_amp: float = 0.15,
    prehistory_kind: Literal["prbs", "incumbent"] = "prbs",
    prior_mode: str = "none",
    steps: int = 384,
    n_units: int = 4,
    seeds: Optional[Sequence[int]] = None,
    plant_scale: int = 1,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    calm: bool = False,
    oracle_horizon: Optional[int] = None,
    oracle_replan_every: Optional[int] = None,
    _arm_state_observer: Optional[Callable[[int, str, SimState, int, int], None]] = None,
) -> dict[str, Any]:
    """Run Protocol 1: Same-`SimState` 3-Arm Handover Memory Attribution (`cold`, `wipe_memory`, `keep_memory`).

    Causal decomposition:
      - `Delta_state = Score(wipe_memory) - Score(cold)`
      - `Delta_mem   = Score(keep_memory) - Score(wipe_memory)`
      - `Delta_total = Score(keep_memory) - Score(cold) == Delta_state + Delta_mem`
    """
    t0 = time.perf_counter()
    ctl_n = normalize_dev_v2_controller(ctl, device=device, units=units)
    n_steps = int(steps)
    n_pre = int(k_probe)
    if n_pre < 1:
        raise ValueError(f"k_probe must be >= 1, got {k_probe}")
    if n_steps <= n_pre:
        raise ValueError(f"steps ({n_steps}) must be strictly greater than k_probe ({n_pre})")
    if prehistory_kind not in ("prbs", "incumbent"):
        raise ValueError(f"Unsupported prehistory_kind={prehistory_kind!r}; expected 'prbs' or 'incumbent'")

    prior_label, curriculum_mode = resolve_curriculum_prior_mode(prior_mode)
    seed_list = resolve_memory_attribution_seeds(n_units=n_units, seeds=seeds)
    sim_dev = "cuda" if str(device) == "cuda" else "cpu"
    ora_h = int(oracle_horizon) if oracle_horizon is not None else (80 if int(plant_scale) <= 12 else 64)
    ora_rep = int(oracle_replan_every) if oracle_replan_every is not None else (2 if int(plant_scale) <= 12 else 4)

    arm_losses: dict[str, list[float]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_safes: dict[str, list[bool]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_tv_mvs: dict[str, list[float]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_quiet_a: dict[str, list[Optional[float]]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_mean_a: dict[str, list[float]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_quiet_f: dict[str, list[float]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_sign_acc: dict[str, list[Optional[float]]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_sign_nz: dict[str, list[Optional[float]]] = {a: [] for a in ATTRIBUTION_ARMS}
    arm_dec_k: dict[str, list[Optional[int]]] = {a: [] for a in ATTRIBUTION_ARMS}

    hold_cold_losses: list[float] = []
    ora_cold_losses: list[float] = []
    hold_post_losses: list[float] = []
    ora_post_losses: list[float] = []
    unit_meta_rows: list[dict[str, Any]] = []
    all_bit_identical = True
    max_state_diff_all = 0.0
    supports_ext_any = False

    for ui, sd in enumerate(seed_list):
        batch, st0, binfo = _build_blind_unit(
            unit_idx=ui,
            seed=sd,
            steps=n_steps,
            plant_scale=int(plant_scale),
            device=sim_dev,
            calm=calm,
        )
        obs0_true = observe(batch, st0, 0, units=units, unpaired=False)
        disc = sample_prior_disclosure_mask(
            obs0_true, curriculum_mode, rng=random.Random(int(sd) + 77_001)
        )
        sign_frac, pair_frac = _disclosure_fractions(obs0_true, disc)

        # Shared pre-handover excitation prefix producing exact post-probe `SimState`
        st_post, pre_trace, pre_tv = _run_prehistory_prefix(
            batch,
            st0,
            k_probe=n_pre,
            probe_amp=float(probe_amp),
            prehistory_kind=prehistory_kind,
            curriculum_mode=curriculum_mode,
            disc=disc,
            units=units,
            calm=calm,
        )

        # Produce TWO strictly independent clones of `st_post` for Arm B (`wipe_memory`) and Arm C (`keep_memory`)
        st_cold = st0.clone()
        st_wipe = st_post.clone()
        st_keep = st_post.clone()

        bit_eq, max_diff = compare_sim_states_exact(st_wipe, st_keep)
        sha_wipe = hash_sim_state(st_wipe)
        sha_keep = hash_sim_state(st_keep)
        if (not bit_eq) or (sha_wipe != sha_keep):
            raise RuntimeError(
                f"Post-probe SimState mismatch between wipe_memory and keep_memory on seed={sd}: "
                f"bit_eq={bit_eq}, max_diff={max_diff}"
            )
        all_bit_identical = all_bit_identical and bit_eq
        max_state_diff_all = max(max_state_diff_all, float(max_diff))

        if _arm_state_observer is not None:
            _arm_state_observer(ui, "cold", st_cold.clone(), 0, n_steps)
            _arm_state_observer(ui, "wipe_memory", st_wipe.clone(), n_pre, n_steps)
            _arm_state_observer(ui, "keep_memory", st_keep.clone(), n_pre, n_steps)

        # Reference anchors:
        #   - Cold (`t = 0..steps`) anchored against Hold & Causal Oracle from `st_cold`
        #   - Post-probe (`t = k_probe..steps`) anchored against Hold & Causal Oracle from exact `st_post`
        #     (BOTH `wipe_memory` and `keep_memory` share the EXACT same post-probe anchors!)
        r_hc = _rollout_batch(
            batch, st_cold, None, start_tick=0, end_tick=n_steps, units=units, mode="hold", calm=calm
        )
        r_oc = _rollout_batch(
            batch, st_cold, None, start_tick=0, end_tick=n_steps, units=units, mode="oracle",
            calm=calm, oracle_horizon=ora_h, oracle_replan_every=ora_rep,
        )
        r_hp = _rollout_batch(
            batch, st_post, None, start_tick=n_pre, end_tick=n_steps, units=units, mode="hold", calm=calm
        )
        r_op = _rollout_batch(
            batch, st_post, None, start_tick=n_pre, end_tick=n_steps, units=units, mode="oracle",
            calm=calm, oracle_horizon=ora_h, oracle_replan_every=ora_rep,
        )
        hold_cold_losses.append(float(r_hc["losses"][0]))
        ora_cold_losses.append(float(r_oc["losses"][0]))
        hold_post_losses.append(float(r_hp["losses"][0]))
        ora_post_losses.append(float(r_op["losses"][0]))

        # Arm A (`cold`): start cold at k=0 with zero prehistory
        r_cold = _rollout_batch(
            batch, st_cold, ctl_n,
            start_tick=0, end_tick=n_steps, units=units, mode="public",
            curriculum_mode=curriculum_mode, disc=disc, pre_trace=None, calm=calm,
            oracle_horizon=ora_h, oracle_replan_every=ora_rep, compute_first_tick_sign=True,
        )
        # Arm B (`wipe_memory`): bit-identical post-probe SimState, WIPED controller memory (pre_trace=None!)
        r_wipe = _rollout_batch(
            batch, st_wipe, ctl_n,
            start_tick=n_pre, end_tick=n_steps, units=units, mode="public",
            curriculum_mode=curriculum_mode, disc=disc, pre_trace=None, calm=calm,
            oracle_horizon=ora_h, oracle_replan_every=ora_rep, compute_first_tick_sign=True,
        )
        # Arm C (`keep_memory`): bit-identical post-probe SimState, KEPT controller memory (pre_trace observed!)
        r_keep = _rollout_batch(
            batch, st_keep, ctl_n,
            start_tick=n_pre, end_tick=n_steps, units=units, mode="public",
            curriculum_mode=curriculum_mode, disc=disc, pre_trace=pre_trace, calm=calm,
            oracle_horizon=ora_h, oracle_replan_every=ora_rep, compute_first_tick_sign=True,
        )
        supports_ext_any = supports_ext_any or bool(r_keep["supports_observe_external_step"])

        for aname, res in (("cold", r_cold), ("wipe_memory", r_wipe), ("keep_memory", r_keep)):
            arm_losses[aname].append(float(res["losses"][0]))
            arm_safes[aname].append(bool(res["safes"][0]))
            arm_tv_mvs[aname].append(float(res["tv_mvs"][0]))
            arm_quiet_a[aname].append(_clean_float(res["quiet_abs_a"][0]))
            arm_mean_a[aname].append(float(res["mean_abs_a"][0]))
            arm_quiet_f[aname].append(float(res["quiet_fracs"][0]))
            arm_sign_acc[aname].append(_clean_float(res["first_tick_sign_accs"][0]))
            arm_sign_nz[aname].append(_clean_float(res["first_tick_nonzeros"][0]))
            arm_dec_k[aname].append(res["decisive_ticks"][0])

        unit_meta_rows.append({
            "unit_idx": int(ui),
            "seed": int(sd),
            "ncv": int(batch.ncv),
            "nmv": int(batch.nmv),
            "pack_kind": str(binfo["pack_kind"]),
            "k_first": int(batch.k_first[0].item()),
            "k_probe": int(n_pre),
            "prehistory_tv_mv": float(pre_tv),
            "sign_disclosure_frac": float(sign_frac),
            "pair_disclosure_frac": float(pair_frac),
            "post_probe_state_sha256_wipe": sha_wipe,
            "post_probe_state_sha256_keep": sha_keep,
            "post_probe_state_bit_identical": bool(bit_eq and sha_wipe == sha_keep),
            "post_probe_max_abs_diff": float(max_diff),
        })

    # Exact unified 0-100 scoring (Constitution §4)
    sc_cold, tau_cold = _score_against_anchors(arm_losses["cold"], hold_cold_losses, ora_cold_losses)
    sc_wipe, tau_post = _score_against_anchors(arm_losses["wipe_memory"], hold_post_losses, ora_post_losses)
    sc_keep, tau_post_keep = _score_against_anchors(arm_losses["keep_memory"], hold_post_losses, ora_post_losses)
    assert abs(tau_post - tau_post_keep) == 0.0

    arm_scores_vec = {
        "cold": sc_cold.tolist(),
        "wipe_memory": sc_wipe.tolist(),
        "keep_memory": sc_keep.tolist(),
    }

    units_out: list[dict[str, Any]] = []
    for ui, meta_u in enumerate(unit_meta_rows):
        u_sc_cold = float(sc_cold[ui])
        u_sc_wipe = float(sc_wipe[ui])
        u_sc_keep = float(sc_keep[ui])
        u_d_state = float(u_sc_wipe - u_sc_cold)
        u_d_mem = float(u_sc_keep - u_sc_wipe)
        u_d_tot = float(u_sc_keep - u_sc_cold)
        u_arms: dict[str, Any] = {}
        for aname in ATTRIBUTION_ARMS:
            h_l = hold_cold_losses[ui] if aname == "cold" else hold_post_losses[ui]
            o_l = ora_cold_losses[ui] if aname == "cold" else ora_post_losses[ui]
            sa = arm_sign_acc[aname][ui]
            snz = arm_sign_nz[aname][ui]
            u_arms[aname] = {
                "bench_score": float(arm_scores_vec[aname][ui]),
                "safe": bool(arm_safes[aname][ui]),
                "loss": float(arm_losses[aname][ui]),
                "hold_loss": float(h_l),
                "oracle_loss": float(o_l),
                "first_tick_sign_acc": sa,
                "first_tick_sign_acc_pct": (100.0 * sa if sa is not None else None),
                "first_tick_nonzero_pct": (100.0 * snz if snz is not None else None),
                "decisive_tick": arm_dec_k[aname][ui],
                "tv_mv": float(arm_tv_mvs[aname][ui]),
                "quiet_abs_a": arm_quiet_a[aname][ui],
                "mean_abs_a": float(arm_mean_a[aname][ui]),
                "quiet_ticks_frac": float(arm_quiet_f[aname][ui]),
            }
        row = dict(meta_u)
        row.update({
            "delta_state": u_d_state,
            "delta_mem": u_d_mem,
            "delta_total": u_d_tot,
            "arms": u_arms,
        })
        units_out.append(row)

    mean_sc_cold = float(np.mean(sc_cold))
    mean_sc_wipe = float(np.mean(sc_wipe))
    mean_sc_keep = float(np.mean(sc_keep))
    delta_state = float(mean_sc_wipe - mean_sc_cold)
    delta_mem = float(mean_sc_keep - mean_sc_wipe)
    delta_total = float(mean_sc_keep - mean_sc_cold)
    arith_res = float(abs(delta_total - (delta_state + delta_mem)))

    arms_summary: dict[str, dict[str, Any]] = {}
    for aname in ATTRIBUTION_ARMS:
        sa_mean = _mean_finite(arm_sign_acc[aname])
        snz_mean = _mean_finite(arm_sign_nz[aname])
        h_arr_m = hold_cold_losses if aname == "cold" else hold_post_losses
        o_arr_m = ora_cold_losses if aname == "cold" else ora_post_losses
        tau_m = tau_cold if aname == "cold" else tau_post
        arms_summary[aname] = {
            "bench_score": float(np.mean(arm_scores_vec[aname])),
            "safe_pct": float(100.0 * np.mean([1.0 if ok else 0.0 for ok in arm_safes[aname]])),
            "mean_loss": float(np.mean(arm_losses[aname])),
            "hold_mean_loss": float(np.mean(h_arr_m)),
            "oracle_mean_loss": float(np.mean(o_arr_m)),
            "tau_floor": float(tau_m),
            "first_tick_sign_acc": sa_mean,
            "first_tick_sign_acc_pct": (100.0 * sa_mean if sa_mean is not None else None),
            "first_tick_nonzero_pct": (100.0 * snz_mean if snz_mean is not None else None),
            "tv_mv": float(np.mean(arm_tv_mvs[aname])),
            "quiet_abs_a": _mean_finite(arm_quiet_a[aname]),
            "mean_abs_a": float(np.mean(arm_mean_a[aname])),
            "quiet_ticks_frac": float(np.mean(arm_quiet_f[aname])),
        }

    ctl_info = (
        dict(controller_meta)
        if controller_meta is not None
        else {"name": type(ctl_n).__name__, "class": type(ctl_n).__name__, "privileged": False}
    )
    ctl_info["supports_observe_external_step"] = bool(supports_ext_any)

    return {
        "schema": MEMORY_ATTRIBUTION_SCHEMA,
        "mode": "memory-attribution",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": ctl_info,
        "config": {
            "k_probe": int(n_pre),
            "probe_amp": float(probe_amp),
            "prehistory_kind": str(prehistory_kind),
            "prior_mode": prior_label,
            "curriculum_mode": curriculum_mode,
            "steps": int(n_steps),
            "n_units": len(seed_list),
            "plant_scale": int(plant_scale),
            "seeds": [int(s) for s in seed_list],
            "units": str(units),
            "calm": bool(calm),
            "device": str(device),
            "oracle_horizon": int(ora_h),
            "oracle_replan_every": int(ora_rep),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "same_state_verification": {
            "all_units_bit_identical": bool(all_bit_identical),
            "max_abs_state_diff": float(max_state_diff_all),
            "identical_exogenous_ticks": [int(n_pre), int(n_steps - 1)],
            "unit_state_hashes": [u["post_probe_state_sha256_wipe"] for u in units_out],
        },
        "decomposition": {
            "score_cold": mean_sc_cold,
            "score_wipe_memory": mean_sc_wipe,
            "score_keep_memory": mean_sc_keep,
            "delta_state": delta_state,
            "delta_mem": delta_mem,
            "delta_total": delta_total,
            "arithmetic_residual": arith_res,
        },
        "arms": arms_summary,
        "units": units_out,
    }


# ==============================================================================
# Protocol 2: Partial-Prior & Continuous-Scale Sweep
# ==============================================================================
def evaluate_handover_sweep(
    ctl: Any,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    scales: Sequence[int] = (1, 4, 12, 24, 48),
    prior_modes: Sequence[str] = SWEEP_PRIOR_MODES,
    steps: int = 192,
    units_per_scale: int = 2,
    prehistory_steps: int = 0,
    probe_amp: float = 0.15,
    prehistory_kind: Literal["prbs", "incumbent"] = "prbs",
    base_seed: int = SWEEP_DEFAULT_SEED_BASE,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    calm: bool = False,
    oracle_horizon: Optional[int] = None,
    oracle_replan_every: Optional[int] = None,
) -> dict[str, Any]:
    """Run Protocol 2: 5-Mode Partial-Prior x Continuous-Scale Handover Sweep.

    Evaluates all requested `(scale, prior_mode)` cells on the EXACT SAME underlying continuous-scale
    plant batch and `(Hold, Causal Oracle)` anchors per scale `N`, isolating pure prior-disclosure
    degradation and scale scaling cleanly with zero plant-sampling confounds.
    """
    t0 = time.perf_counter()
    ctl_n = normalize_dev_v2_controller(ctl, device=device, units=units)
    n_steps = int(steps)
    n_pre = max(0, int(prehistory_steps))
    n_ups = max(1, int(units_per_scale))
    if n_steps < 4:
        raise ValueError(f"steps must be >= 4, got {steps}")
    if prehistory_kind not in ("prbs", "incumbent"):
        raise ValueError(f"Unsupported prehistory_kind={prehistory_kind!r}; expected 'prbs' or 'incumbent'")

    scale_list = [int(s) for s in scales]
    if not scale_list or any(s < 1 for s in scale_list):
        raise ValueError(f"scales must be a non-empty sequence of integers >= 1, got {scales!r}")

    resolved_modes = [resolve_curriculum_prior_mode(m) for m in prior_modes]
    if not resolved_modes:
        raise ValueError("prior_modes must be non-empty")

    sim_dev = "cuda" if str(device) == "cuda" else "cpu"
    grid_out: dict[str, dict[str, Any]] = {}

    by_mode_scores: dict[str, list[float]] = {lbl: [] for lbl, _ in resolved_modes}
    by_mode_safes: dict[str, list[float]] = {lbl: [] for lbl, _ in resolved_modes}
    by_mode_losses: dict[str, list[float]] = {lbl: [] for lbl, _ in resolved_modes}
    by_mode_tvs: dict[str, list[float]] = {lbl: [] for lbl, _ in resolved_modes}
    by_mode_qa: dict[str, list[Optional[float]]] = {lbl: [] for lbl, _ in resolved_modes}
    by_mode_sf: dict[str, list[float]] = {lbl: [] for lbl, _ in resolved_modes}
    by_mode_pf: dict[str, list[float]] = {lbl: [] for lbl, _ in resolved_modes}
    by_scale_summary: dict[str, dict[str, Any]] = {}

    for si, n_scale in enumerate(scale_list):
        scale_seed = int(base_seed) + 100 * si + n_scale
        _assert_pure_dev_seed(scale_seed)
        batch, st0, binfo = _build_sweep_batch(
            scale=n_scale,
            units_per_scale=n_ups,
            steps=n_steps,
            prehistory_steps=n_pre,
            seed=scale_seed,
            device=sim_dev,
            calm=calm,
        )
        ora_h = int(oracle_horizon) if oracle_horizon is not None else (80 if n_scale <= 12 else 64)
        ora_rep = int(oracle_replan_every) if oracle_replan_every is not None else (2 if n_scale <= 12 else 4)

        # Optional shared pre-handover excitation window (same physical SimState for all 5 prior modes!)
        if n_pre > 0:
            obs0_full = observe(batch, st0, 0, units=units, unpaired=False)
            disc_full = sample_prior_disclosure_mask(obs0_full, "full", rng=random.Random(scale_seed + 1))
            st_eval, raw_pre_trace, pre_tv = _run_prehistory_prefix(
                batch,
                st0,
                k_probe=n_pre,
                probe_amp=float(probe_amp),
                prehistory_kind=prehistory_kind,
                curriculum_mode="full",
                disc=disc_full,
                units=units,
                calm=calm,
            )
            eval_start = n_pre
            eval_end = n_pre + n_steps
        else:
            st_eval = st0.clone()
            raw_pre_trace = []
            pre_tv = 0.0
            eval_start = 0
            eval_end = n_steps

        # Compute Hold & Causal Oracle anchors ONCE per scale N
        r_h = _rollout_batch(
            batch, st_eval, None, start_tick=eval_start, end_tick=eval_end, units=units, mode="hold", calm=calm
        )
        r_o = _rollout_batch(
            batch, st_eval, None, start_tick=eval_start, end_tick=eval_end, units=units, mode="oracle",
            calm=calm, oracle_horizon=ora_h, oracle_replan_every=ora_rep,
        )
        h_losses = r_h["losses"]
        o_losses = r_o["losses"]
        _, tau_floor = _score_against_anchors(h_losses, h_losses, o_losses)

        obs_anchor = observe(batch, st_eval, eval_start, units=units, unpaired=False)
        modes_out: dict[str, dict[str, Any]] = {}
        scale_mode_scores: list[float] = []
        scale_mode_safes: list[float] = []
        scale_mode_losses: list[float] = []
        scale_mode_tvs: list[float] = []
        scale_mode_qa: list[Optional[float]] = []

        for mi, (mode_label, curr_mode) in enumerate(resolved_modes):
            disc = sample_prior_disclosure_mask(
                obs_anchor,
                curr_mode,
                rng=random.Random(scale_seed + 10_000 + 97 * mi),
            )
            sign_frac, pair_frac = _disclosure_fractions(obs_anchor, disc)
            masked_pre = (
                [(apply_generalized_prior_mask(po, curr_mode, mask=disc), pa) for po, pa in raw_pre_trace]
                if raw_pre_trace
                else None
            )

            r_c = _rollout_batch(
                batch,
                st_eval,
                ctl_n,
                start_tick=eval_start,
                end_tick=eval_end,
                units=units,
                mode="public",
                curriculum_mode=curr_mode,
                disc=disc,
                pre_trace=masked_pre,
                calm=calm,
                oracle_horizon=ora_h,
                oracle_replan_every=ora_rep,
                compute_first_tick_sign=False,
            )
            sc_vec, _ = _score_against_anchors(r_c["losses"], h_losses, o_losses)
            sc_mean = float(np.mean(sc_vec))
            safe_pct = float(100.0 * np.mean([1.0 if ok else 0.0 for ok in r_c["safes"]]))
            loss_mean = float(np.mean(r_c["losses"]))
            tv_mean = float(np.mean(r_c["tv_mvs"]))
            qa_mean = _mean_finite(r_c["quiet_abs_a"])
            ma_mean = float(np.mean(r_c["mean_abs_a"]))
            qf_mean = float(np.mean(r_c["quiet_fracs"]))

            unit_rows = []
            for ui in range(n_ups):
                unit_rows.append({
                    "unit_idx": int(ui),
                    "bench_score": float(sc_vec[ui]),
                    "safe": bool(r_c["safes"][ui]),
                    "loss": float(r_c["losses"][ui]),
                    "hold_loss": float(h_losses[ui]),
                    "oracle_loss": float(o_losses[ui]),
                    "tv_mv": float(r_c["tv_mvs"][ui]),
                    "quiet_abs_a": _clean_float(r_c["quiet_abs_a"][ui]),
                    "mean_abs_a": float(r_c["mean_abs_a"][ui]),
                    "quiet_ticks_frac": float(r_c["quiet_fracs"][ui]),
                })

            modes_out[mode_label] = {
                "prior_mode": mode_label,
                "curriculum_mode": curr_mode,
                "bench_score": sc_mean,
                "safe_pct": safe_pct,
                "mean_loss": loss_mean,
                "tv_mv": tv_mean,
                "quiet_abs_a": qa_mean,
                "mean_abs_a": ma_mean,
                "quiet_ticks_frac": qf_mean,
                "sign_disclosure_frac": float(sign_frac),
                "pair_disclosure_frac": float(pair_frac),
                "units": unit_rows,
            }

            by_mode_scores[mode_label].append(sc_mean)
            by_mode_safes[mode_label].append(safe_pct)
            by_mode_losses[mode_label].append(loss_mean)
            by_mode_tvs[mode_label].append(tv_mean)
            by_mode_qa[mode_label].append(qa_mean)
            by_mode_sf[mode_label].append(sign_frac)
            by_mode_pf[mode_label].append(pair_frac)

            scale_mode_scores.append(sc_mean)
            scale_mode_safes.append(safe_pct)
            scale_mode_losses.append(loss_mean)
            scale_mode_tvs.append(tv_mean)
            scale_mode_qa.append(qa_mean)

        skey = str(n_scale)
        grid_out[skey] = {
            "scale": int(n_scale),
            "seed": int(scale_seed),
            "pack_kind": str(binfo["pack_kind"]),
            "total_cv": int(binfo["total_cv"]),
            "total_mv": int(binfo["total_mv"]),
            "n_independent": int(binfo["n_independent"]),
            "coupled_shapes": binfo["coupled_shapes"],
            "prehistory_tv_mv": float(pre_tv),
            "hold_mean_loss": float(np.mean(h_losses)),
            "oracle_mean_loss": float(np.mean(o_losses)),
            "tau_floor": float(tau_floor),
            "modes": modes_out,
        }
        by_scale_summary[skey] = {
            "scale": int(n_scale),
            "total_cv": int(binfo["total_cv"]),
            "total_mv": int(binfo["total_mv"]),
            "pack_kind": str(binfo["pack_kind"]),
            "bench_score": float(np.mean(scale_mode_scores)),
            "safe_pct": float(np.mean(scale_mode_safes)),
            "mean_loss": float(np.mean(scale_mode_losses)),
            "tv_mv": float(np.mean(scale_mode_tvs)),
            "quiet_abs_a": _mean_finite(scale_mode_qa),
            "hold_mean_loss": float(np.mean(h_losses)),
            "oracle_mean_loss": float(np.mean(o_losses)),
        }

    by_mode_summary: dict[str, dict[str, Any]] = {}
    all_cell_scores: list[float] = []
    all_cell_safes: list[float] = []
    all_cell_losses: list[float] = []
    all_cell_tvs: list[float] = []
    all_cell_qa: list[Optional[float]] = []

    for mode_label, curr_mode in resolved_modes:
        by_mode_summary[mode_label] = {
            "prior_mode": mode_label,
            "curriculum_mode": curr_mode,
            "bench_score": float(np.mean(by_mode_scores[mode_label])),
            "safe_pct": float(np.mean(by_mode_safes[mode_label])),
            "mean_loss": float(np.mean(by_mode_losses[mode_label])),
            "tv_mv": float(np.mean(by_mode_tvs[mode_label])),
            "quiet_abs_a": _mean_finite(by_mode_qa[mode_label]),
            "sign_disclosure_frac": float(np.mean(by_mode_sf[mode_label])),
            "pair_disclosure_frac": float(np.mean(by_mode_pf[mode_label])),
        }
        all_cell_scores.extend(by_mode_scores[mode_label])
        all_cell_safes.extend(by_mode_safes[mode_label])
        all_cell_losses.extend(by_mode_losses[mode_label])
        all_cell_tvs.extend(by_mode_tvs[mode_label])
        all_cell_qa.extend(by_mode_qa[mode_label])

    ctl_info = (
        dict(controller_meta)
        if controller_meta is not None
        else {"name": type(ctl_n).__name__, "class": type(ctl_n).__name__, "privileged": False}
    )

    return {
        "schema": HANDOVER_SWEEP_SCHEMA,
        "mode": "handover-sweep",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": ctl_info,
        "config": {
            "scales": scale_list,
            "prior_modes": [lbl for lbl, _ in resolved_modes],
            "curriculum_modes": [cm for _, cm in resolved_modes],
            "steps": int(n_steps),
            "units_per_scale": int(n_ups),
            "prehistory_steps": int(n_pre),
            "probe_amp": float(probe_amp),
            "prehistory_kind": str(prehistory_kind),
            "base_seed": int(base_seed),
            "units": str(units),
            "calm": bool(calm),
            "device": str(device),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "summary": {
            "overall_bench_score": float(np.mean(all_cell_scores)),
            "overall_safe_pct": float(np.mean(all_cell_safes)),
            "overall_mean_loss": float(np.mean(all_cell_losses)),
            "overall_tv_mv": float(np.mean(all_cell_tvs)),
            "overall_quiet_abs_a": _mean_finite(all_cell_qa),
            "by_prior_mode": by_mode_summary,
            "by_scale": by_scale_summary,
        },
        "grid": grid_out,
    }


# ==============================================================================
# Clean GitHub-Flavored Markdown Formatters (Constitution §3.8 & §4 Compliant)
# ==============================================================================
def _fmt_num(val: Optional[float], digits: int = 2, suffix: str = "", signed: bool = False) -> str:
    c = _clean_float(val)
    if c is None:
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(c) + suffix


def format_memory_attribution_markdown(report: Mapping[str, Any]) -> str:
    cfg = report["config"]
    ctl = report["controller"]
    dec = report["decomposition"]
    sv = report["same_state_verification"]
    arms = report["arms"]

    lines = [
        f"## #591 Same-`SimState` 3-Arm Handover Memory Attribution (`{ctl.get('name', 'controller')}`)",
        "",
        (
            f"- **Config**: `plant_scale={cfg['plant_scale']}` | `prior_mode={cfg['prior_mode']}` "
            f"(`{cfg['curriculum_mode']}`) | `k_probe={cfg['k_probe']}` (`{cfg['prehistory_kind']}`, "
            f"`amp={cfg['probe_amp']:.2f}`) | `steps={cfg['steps']}` | `n_units={cfg['n_units']}` "
            f"| `pure_dev_only=True` | `frozen_eval_touched=False`"
        ),
        (
            f"- **Same-`SimState` Parity**: `bit_identical={sv['all_units_bit_identical']}` | "
            f"`max_abs_diff={sv['max_abs_state_diff']:.2e}` | "
            f"`exogenous_ticks={sv['identical_exogenous_ticks']}`"
        ),
        (
            f"- **Causal Decomposition (Unified `0-100`, `0=Hold`, `100=Causal Oracle`)**: "
            f"**`Delta_state = {_fmt_num(dec['delta_state'], 2, signed=True)}`** | "
            f"**`Delta_mem = {_fmt_num(dec['delta_mem'], 2, signed=True)}`** | "
            f"**`Delta_total = {_fmt_num(dec['delta_total'], 2, signed=True)}`** "
            f"(residual `{dec['arithmetic_residual']:.2e}`)"
        ),
        "",
        "| Arm | Score (0-100) | Safety % | Raw `J` | Hold `J` | Oracle `J` | 1st-Tick Sign Acc | `tv_mv` | `quiet_\\|a\\|` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aname in ATTRIBUTION_ARMS:
        a = arms[aname]
        lines.append(
            f"| `{aname}` | {_fmt_num(a['bench_score'], 2)} | {_fmt_num(a['safe_pct'], 1, '%')} | "
            f"{_fmt_num(a['mean_loss'], 3)} | {_fmt_num(a['hold_mean_loss'], 3)} | "
            f"{_fmt_num(a['oracle_mean_loss'], 3)} | {_fmt_num(a['first_tick_sign_acc_pct'], 1, '%')} | "
            f"{_fmt_num(a['tv_mv'], 4)} | {_fmt_num(a['quiet_abs_a'], 5)} |"
        )

    lines.extend([
        "",
        "### Per-Unit Attribution Breakdown",
        "",
        "| Seed | `C x M` | `k_first` | Cold | Wipe | Keep | `Delta_state` | `Delta_mem` | 1st-Sign (C/W/K) | Bit-Eq |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ])
    for u in report["units"]:
        uc, uw, uk = u["arms"]["cold"], u["arms"]["wipe_memory"], u["arms"]["keep_memory"]
        s_str = "/".join(
            _fmt_num(x["first_tick_sign_acc_pct"], 0, "%") for x in (uc, uw, uk)
        )
        lines.append(
            f"| `{u['seed']}` | `{u['ncv']}x{u['nmv']}` | {u['k_first']} | "
            f"{_fmt_num(uc['bench_score'], 2)} | {_fmt_num(uw['bench_score'], 2)} | "
            f"{_fmt_num(uk['bench_score'], 2)} | {_fmt_num(u['delta_state'], 2, signed=True)} | "
            f"{_fmt_num(u['delta_mem'], 2, signed=True)} | {s_str} | "
            f"{'PASS' if u['post_probe_state_bit_identical'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


def format_handover_sweep_markdown(report: Mapping[str, Any]) -> str:
    cfg = report["config"]
    ctl = report["controller"]
    summ = report["summary"]
    modes = cfg["prior_modes"]
    scales = cfg["scales"]

    lines = [
        f"## #591 Partial-Prior & Continuous-Scale Handover Sweep (`{ctl.get('name', 'controller')}`)",
        "",
        (
            f"- **Config**: `scales={scales}` | `prior_modes={modes}` | `steps={cfg['steps']}` | "
            f"`units_per_scale={cfg['units_per_scale']}` | `prehistory_steps={cfg['prehistory_steps']}` | "
            f"`pure_dev_only=True` | `frozen_eval_touched=False`"
        ),
        (
            f"- **Overall Headline**: **Score={_fmt_num(summ['overall_bench_score'], 2)}/100** | "
            f"**Safety={_fmt_num(summ['overall_safe_pct'], 1, '%')}** | "
            f"Raw `J`={_fmt_num(summ['overall_mean_loss'], 3)} | "
            f"`tv_mv`={_fmt_num(summ['overall_tv_mv'], 4)} | "
            f"`quiet_|a|`={_fmt_num(summ['overall_quiet_abs_a'], 5)}"
        ),
        "",
        "### Summary by Prior Mode (Mean Across All Scales)",
        "",
        "| Prior Mode | Curriculum Mode | Sign Disc. | Pair Disc. | Score (0-100) | Safety % | Raw `J` | `tv_mv` | `quiet_\\|a\\|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mlbl in modes:
        bm = summ["by_prior_mode"][mlbl]
        lines.append(
            f"| `{mlbl}` | `{bm['curriculum_mode']}` | {_fmt_num(100.0 * bm['sign_disclosure_frac'], 0, '%')} | "
            f"{_fmt_num(100.0 * bm['pair_disclosure_frac'], 0, '%')} | "
            f"{_fmt_num(bm['bench_score'], 2)} | {_fmt_num(bm['safe_pct'], 1, '%')} | "
            f"{_fmt_num(bm['mean_loss'], 3)} | {_fmt_num(bm['tv_mv'], 4)} | {_fmt_num(bm['quiet_abs_a'], 5)} |"
        )

    header_cols = " | ".join(f"`{m}`" for m in modes)
    sep_cols = " | ".join("---:" for _ in modes)
    lines.extend([
        "",
        "### Scale × Prior-Mode Unified `0-100` Score Matrix (with Safety %, Raw `J`, `tv_mv`, `quiet_|a|`)",
        "",
        f"| Scale `N` (`C x M`) | Pack Kind | {header_cols} | Mean Score | Safety % | Raw `J` | `tv_mv` | `quiet_\\|a\\|` |",
        f"|---|---| {sep_cols} |---:|---:|---:|---:|---:|",
    ])
    for n_scale in scales:
        skey = str(n_scale)
        g = report["grid"][skey]
        bs = summ["by_scale"][skey]
        m_cells = " | ".join(
            f"{_fmt_num(g['modes'][m]['bench_score'], 2)} ({_fmt_num(g['modes'][m]['safe_pct'], 0, '%')})"
            for m in modes
        )
        lines.append(
            f"| `N={n_scale}` (`{g['total_cv']}x{g['total_mv']}`) | `{g['pack_kind']}` | {m_cells} | "
            f"{_fmt_num(bs['bench_score'], 2)} | {_fmt_num(bs['safe_pct'], 1, '%')} | "
            f"{_fmt_num(bs['mean_loss'], 3)} | {_fmt_num(bs['tv_mv'], 4)} | {_fmt_num(bs['quiet_abs_a'], 5)} |"
        )
    return "\n".join(lines) + "\n"


def format_report_markdown(report: Mapping[str, Any]) -> str:
    schema = report.get("schema")
    if schema == MEMORY_ATTRIBUTION_SCHEMA:
        return format_memory_attribution_markdown(report)
    if schema == HANDOVER_SWEEP_SCHEMA:
        return format_handover_sweep_markdown(report)
    if schema == HANDOVER_BUNDLE_SCHEMA:
        parts = []
        if "memory_attribution" in report:
            parts.append(format_memory_attribution_markdown(report["memory_attribution"]))
        if "handover_sweep" in report:
            parts.append(format_handover_sweep_markdown(report["handover_sweep"]))
        return "\n".join(parts)
    raise ValueError(f"Unsupported report schema: {schema!r}")


# ==============================================================================
# CLI Argument Parsing & Main Entrypoint
# ==============================================================================
def _parse_int_csv(raw: str, name: str) -> list[int]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one integer")
    return [int(p) for p in parts]


def _parse_str_csv(raw: str, name: str) -> list[str]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one item")
    return parts


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "#591 Handover Memory Attribution & Continuous-Scale Partial-Prior Diagnostic CLI "
            "(Unified 0-100 Score + Safety % + Raw J + §3.8 tv_mv & quiet_|a|)."
        )
    )
    ap.add_argument(
        "--mode",
        type=str,
        default="memory-attribution",
        choices=("memory-attribution", "handover-sweep", "both"),
        help="Diagnostic protocol to run (default: memory-attribution).",
    )
    # Controller selection (works on ANY M.6 / M.7 / M.2 checkpoint, Hold, or plugin)
    ap.add_argument(
        "--ckpt", "--actor", dest="ckpt", type=str, default=None,
        help="Path to deployable AIO M.6, AIO M.7, or AIO M.2 checkpoint (.pt).",
    )
    ap.add_argument(
        "--hold", action="store_true", default=False,
        help="Evaluate zero-move Hold baseline (scores 0.00/100 across all arms & scales).",
    )
    ap.add_argument("--plugin", type=str, default=None, help="Optional hflash.bench.plugin (`module:factory`).")
    ap.add_argument("--plugin-arg", type=str, default=None, help="Optional argument passed to --plugin factory.")
    ap.add_argument(
        "--controller-type", type=str, default="auto", choices=("auto", "m7", "m6", "m2"),
        help="Checkpoint loader mode (default: auto).",
    )
    ap.add_argument(
        "--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"),
        help="Execution device (default: auto).",
    )
    ap.add_argument(
        "--units", type=str, default="physical", choices=("physical", "normalized"),
        help="Public observation unit framing (default: physical).",
    )
    ap.add_argument("--calm", action="store_true", default=False, help="Run noise-free simulator dynamics.")

    # Protocol 1 (memory-attribution) options
    ap.add_argument("--k-probe", type=int, default=16, help="Pre-handover excitation ticks (default: 16).")
    ap.add_argument("--probe-amp", type=float, default=0.15, help="Pre-handover excitation amplitude (default: 0.15).")
    ap.add_argument(
        "--prehistory-kind", type=str, default="prbs", choices=("prbs", "incumbent"),
        help="Pre-handover excitation type: orthogonal PRBS or incumbent P+dither (default: prbs).",
    )
    ap.add_argument(
        "--prior-mode", type=str, default="none",
        choices=("full", "sign_only", "pair_only", "partial_mixed", "partial_both", "none"),
        help="Prior disclosure mode for Protocol 1 (default: none).",
    )
    ap.add_argument("--steps", type=int, default=384, help="Total rollout horizon for Protocol 1 (default: 384).")
    ap.add_argument("--n-units", type=int, default=4, help="Number of blind plants for Protocol 1 (default: 4).")
    ap.add_argument(
        "--seeds", type=str, default=None,
        help="Optional comma-separated Pure-DEV seeds for Protocol 1 (e.g. '991014,991015').",
    )
    ap.add_argument(
        "--plant-scale", type=int, default=1,
        help="Plant loop scale N for Protocol 1 (1=SISO blind default; >=2 uses continuous mixed-scale).",
    )

    # Protocol 2 (handover-sweep) options
    ap.add_argument(
        "--scales", type=str, default="1,4,12,24,48",
        help="Comma-separated scale ladder for Protocol 2 (default: '1,4,12,24,48').",
    )
    ap.add_argument(
        "--prior-modes", type=str, default=",".join(SWEEP_PRIOR_MODES),
        help="Comma-separated prior modes for Protocol 2 (default: full,sign_only,pair_only,partial_mixed,none).",
    )
    ap.add_argument("--sweep-steps", type=int, default=192, help="Rollout horizon for Protocol 2 (default: 192).")
    ap.add_argument("--units-per-scale", type=int, default=2, help="Units per scale in Protocol 2 (default: 2).")
    ap.add_argument(
        "--sweep-prehistory-steps", type=int, default=0,
        help="Optional shared pre-handover excitation ticks for Protocol 2 (default: 0).",
    )
    ap.add_argument(
        "--sweep-seed", type=int, default=SWEEP_DEFAULT_SEED_BASE,
        help=f"Base Pure-DEV seed for Protocol 2 (default: {SWEEP_DEFAULT_SEED_BASE}).",
    )

    # Output formatting
    ap.add_argument(
        "--format", dest="output_format", type=str, default="md", choices=("md", "json"),
        help="Stdout output format: 'md' or 'json' (default: md).",
    )
    ap.add_argument(
        "--json-out", "--out", dest="json_out", type=Path, default=None,
        help="Optional path to write strict RFC-8259 JSON report.",
    )
    ap.add_argument(
        "--md-out", type=Path, default=None,
        help="Optional path to write Markdown summary report.",
    )
    ap.add_argument("--quiet", action="store_true", default=False, help="Suppress stdout output.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    dev = resolve_device(args.device)
    ctl, meta = load_dev_v2_controller(
        args.ckpt,
        hold=bool(args.hold),
        plugin=args.plugin,
        plugin_arg=args.plugin_arg,
        controller_type=args.controller_type,
        device=dev,
        units=args.units,
    )

    seed_list = _parse_int_csv(args.seeds, "--seeds") if args.seeds else None
    scale_list = _parse_int_csv(args.scales, "--scales")
    mode_list = _parse_str_csv(args.prior_modes, "--prior-modes")

    if args.mode == "memory-attribution":
        report: dict[str, Any] = evaluate_memory_attribution(
            ctl,
            controller_meta=meta,
            k_probe=int(args.k_probe),
            probe_amp=float(args.probe_amp),
            prehistory_kind=args.prehistory_kind,
            prior_mode=args.prior_mode,
            steps=int(args.steps),
            n_units=int(args.n_units),
            seeds=seed_list,
            plant_scale=int(args.plant_scale),
            device=dev,
            units=args.units,
            calm=bool(args.calm),
        )
    elif args.mode == "handover-sweep":
        report = evaluate_handover_sweep(
            ctl,
            controller_meta=meta,
            scales=scale_list,
            prior_modes=mode_list,
            steps=int(args.sweep_steps),
            units_per_scale=int(args.units_per_scale),
            prehistory_steps=int(args.sweep_prehistory_steps),
            probe_amp=float(args.probe_amp),
            prehistory_kind=args.prehistory_kind,
            base_seed=int(args.sweep_seed),
            device=dev,
            units=args.units,
            calm=bool(args.calm),
        )
    else:
        mem_rep = evaluate_memory_attribution(
            ctl,
            controller_meta=meta,
            k_probe=int(args.k_probe),
            probe_amp=float(args.probe_amp),
            prehistory_kind=args.prehistory_kind,
            prior_mode=args.prior_mode,
            steps=int(args.steps),
            n_units=int(args.n_units),
            seeds=seed_list,
            plant_scale=int(args.plant_scale),
            device=dev,
            units=args.units,
            calm=bool(args.calm),
        )
        swp_rep = evaluate_handover_sweep(
            ctl,
            controller_meta=meta,
            scales=scale_list,
            prior_modes=mode_list,
            steps=int(args.sweep_steps),
            units_per_scale=int(args.units_per_scale),
            prehistory_steps=int(args.sweep_prehistory_steps),
            probe_amp=float(args.probe_amp),
            prehistory_kind=args.prehistory_kind,
            base_seed=int(args.sweep_seed),
            device=dev,
            units=args.units,
            calm=bool(args.calm),
        )
        report = {
            "schema": HANDOVER_BUNDLE_SCHEMA,
            "mode": "both",
            "pure_dev_only": True,
            "frozen_eval_touched": False,
            "controller": meta,
            "memory_attribution": mem_rep,
            "handover_sweep": swp_rep,
        }

    json_str = dumps_strict_json(report, indent=2) + "\n"
    md_str = format_report_markdown(report)

    if args.json_out is not None:
        out_p = args.json_out.expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json_str, encoding="utf-8")

    if args.md_out is not None:
        md_p = args.md_out.expanduser()
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md_str, encoding="utf-8")

    if not args.quiet:
        sys.stdout.write(json_str if args.output_format == "json" else md_str)
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
