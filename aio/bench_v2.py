"""AIOGym Bench v2 — Official Unified 0-100 Industrial APC Benchmark & Evaluator.

Upgrades the frozen v1 7-track AIOGym Bench to an official **11-track** benchmark covering
the full modern industrial APC envelope without touching `hflash/` or legacy v1/DEV packs:

  - **7 Archived Locked v1 Tracks (verbatim)**:
      1. `mech-industrial` (`6` industrial mechanistic plants, 720 steps)
      2. `synth-12x5` (`64` units, 720 steps)
      3. `shift-12x5` (`32` units, 720 steps)
      4. `synth-24x10` (`32` units, 720 steps)
      5. `fault-12x5` (`32` units, 720 steps)
      6. `synth-48x20` (`16` units, 720 steps)
      7. `unpaired-12x5` (`64` units, 720 steps — Blind control 12x5, now formally scored!)
      (+ `mech-heldout` 14-plant raw-loss footnote preserved verbatim; Hold trips on 2/14.)

  - **4 Brand-New Locked v2 Eval Tracks (disjoint seed band `880100..880999`)**:
      8. `siso-1x1`: 8 industrial SISO categories x 4 locked eval units (`32` units x `720` steps,
         `units="physical"`, seeds `880100..880131`, wiring sub-seeds `880500..880503`).
      9. `wired-cascade-12x5`: `16` units x `720` steps (`units="physical"`, seeds `880200..880215`,
         wiring sub-seeds `880610..880640`), covering `direct_actuator`, `built_in_sp`,
         `outer_pi_sp`, and `mixed` + `{normal, delayed, stale, none}` readback, anchored against
         `AdaptiveCausalOracleM2(wired_closed_loop=True)` + §3.8 physical metrics
         (`outer_pi_combat_pct`, `stale_rb_kick_ratio`, `slew_sat_pct`).
     10. `scale-invariance-n48`: `12` locked eval cases (4 disjoint SISO targets x 3 regimes
         `{P, U1, U2}` x `384` steps, each stitched with 47 strictly uncoupled independent
         companion loops, seeds `880300..880399`), reporting Loop 0 unified `0-100` score,
         Loop 0 & all-47-companion Safety %, `delta_1_to_48`, `amp_ratio_48_vs_1`, and `cos_a0`.
     11. `invariance-adaptation`: `20` locked eval cases (Probe A `{unit_affine, display_span_4x,
         slew_nom_5x}` + Probe B `{real_slower_valve, real_inner_lag}` x 4 disjoint eval units
         x `256` steps + `36`-step prehistory, seeds `880400..880499`), reporting unified `0-100`
         score, Safety %, `invariance_rel_du_pct`, and `adaptation_sign_pct`.

Unified `0-100` Per-Unit Scoring Formula (exact across all tracks):
    tau_floor = compute_tau_floor(hold_losses, oracle_losses)
    raw_s, shaped_s, _ = per_unit_recovery(losses, hold_losses, oracle_losses, tau_floor=tau_floor)
    bounded_s = clip(shaped_s, -100.0, +120.0)
    track_score = mean(bounded_s)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from aio.frozen_eval import (
    OFFICIAL_FROZEN_EVAL_MANIFESTS,
    OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION,
)
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import (
    AIOM2Controller,
    AIOM2Net,
    SLEW_COORD_CAPPED_V1,
    _clean_state_dict_m2,
    load_aio_m2_policy,
)
from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.dev_diag_720 import DEV_DIAG_SUITES
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.curriculum_defs import _SEARCH_STITCH_LOOP_MIXTURE, _stitch_linear_sub_batches
from aio.m6.controller import AIOM6PublicController
from aio.m6.gauge_aug import (
    GaugeAugBatch,
    apply_affine_unit_transform,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    make_constant_gauge,
    sim_action_to_gauge,
)
from aio.m6.model import M6Policy, m6_model_name
from aio.m7.controller import AIOM7PublicController
from aio.m7.model import M7Policy, m7_model_name
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES, TRAIN_SEED_MAX, TRAIN_SEED_MIN
from hflash.control.oracle import _hash_wiring_spec
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import (
    compute_tau_floor,
    dumps_strict,
    per_unit_recovery,
    worst_k_mean,
)
from hflash.bench.suites import SUITES as HFLASH_V1_SUITES
from hflash.control.baselines import Hold, StaticMPC
from hflash.core.linear_kernel import HUBER, huber
from hflash.core.step import observe, reset, step
from hflash.core.types import FAULT_SLEW_DEGRADE, FaultSpec, L_FAIL, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.protocol.obs import unpermute_action
from hflash.wiring import (
    IN_FLIGHT_POLICY_NAMES,
    READBACK_MODE_NORMAL,
    READBACK_MODE_STALE,
    ROLE_OUTER_PI_SP,
    ChannelWiringSpec,
    ReadbackSpec,
    compile_wiring_recipe,
    inspect_batch_port_capabilities,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order

# ==============================================================================
# Schema, Constants & Official 11-Track Registry
# ==============================================================================
BENCH_V2_SCHEMA: str = "aiogym-bench-v2/1.0"
BENCH_V2_REFS_SCHEMA: str = "aiogym-bench-v2-refs/1.0"
BENCH_V2_REFS_PATH: Path = Path(__file__).with_name("bench_v2_refs.json")

BENCH_V2_SCORE_MIN: float = -100.0
BENCH_V2_SCORE_MAX: float = 120.0

BENCH_V2_SEED_MIN: int = 880_100
BENCH_V2_SEED_MAX: int = 880_999

V1_CORE_6_TRACKS: tuple[str, ...] = (
    "mech-industrial",
    "synth-12x5",
    "shift-12x5",
    "synth-24x10",
    "fault-12x5",
    "synth-48x20",
)
V2_NEW_TRACKS: tuple[str, ...] = (
    "siso-1x1",
    "wired-cascade-12x5",
    "scale-invariance-n48",
    "invariance-adaptation",
)
V2_NEW_5_TRACKS: tuple[str, ...] = ("unpaired-12x5",) + V2_NEW_TRACKS
V2_ALL_11_TRACKS: tuple[str, ...] = V1_CORE_6_TRACKS + V2_NEW_5_TRACKS

_V1_MANIFEST = OFFICIAL_FROZEN_EVAL_MANIFESTS[OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION]

# Verbatim archived locked v1 7-track reference table (published AIO M.2.30M.OmniPlan vs Static-model MPC)
ARCHIVED_V1_TRACKS: dict[str, dict[str, Any]] = {
    "mech-industrial": {
        "track": "mech-industrial",
        "label": "Industrial plants (6)",
        "era": "v1_archived",
        "n_units": 6,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["mech-industrial"]["batch_sha256"],
        "omniplan_score": 93.77,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": 98.30,
        "static_mpc_safe_pct": 100.0,
    },
    "synth-12x5": {
        "track": "synth-12x5",
        "label": "Standard 12x5 (64)",
        "era": "v1_archived",
        "n_units": 64,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["synth-12x5"]["batch_sha256"],
        "omniplan_score": 83.46,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": 82.69,
        "static_mpc_safe_pct": 100.0,
    },
    "shift-12x5": {
        "track": "shift-12x5",
        "label": "Permanent drift 12x5 (32)",
        "era": "v1_archived",
        "n_units": 32,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["shift-12x5"]["batch_sha256"],
        "omniplan_score": 77.71,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": 61.74,
        "static_mpc_safe_pct": 100.0,
    },
    "synth-24x10": {
        "track": "synth-24x10",
        "label": "Large 24x10 (32)",
        "era": "v1_archived",
        "n_units": 32,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["synth-24x10"]["batch_sha256"],
        "omniplan_score": 60.35,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": 87.48,
        "static_mpc_safe_pct": 100.0,
    },
    "fault-12x5": {
        "track": "fault-12x5",
        "label": "Concurrent faults 12x5 (32)",
        "era": "v1_archived",
        "n_units": 32,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["fault-12x5"]["batch_sha256"],
        "omniplan_score": 59.55,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": 63.68,
        "static_mpc_safe_pct": 100.0,
    },
    "synth-48x20": {
        "track": "synth-48x20",
        "label": "Plantwide 48x20 (16)",
        "era": "v1_archived",
        "n_units": 16,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["synth-48x20"]["batch_sha256"],
        "omniplan_score": 44.19,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": 68.77,
        "static_mpc_safe_pct": 100.0,
    },
    "unpaired-12x5": {
        "track": "unpaired-12x5",
        "label": "Blind control 12x5 (64)",
        "era": "v1_archived_now_scored",
        "n_units": 64,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["unpaired-12x5"]["batch_sha256"],
        "omniplan_score": 50.12,
        "omniplan_safe_pct": 100.0,
        "static_mpc_score": None,
        "static_mpc_safe_pct": None,
        "static_mpc_note": "Blind unpaired control (model/pairing unknown; Static-model MPC requires known model).",
    },
}

ARCHIVED_V1_RAW_ONLY: dict[str, dict[str, Any]] = {
    "mech-heldout": {
        "track": "mech-heldout",
        "label": "Held-out mechanistic plants (14, raw-loss footnote)",
        "status": "raw_only",
        "n_units": 14,
        "steps": 720,
        "batch_sha256": _V1_MANIFEST["mech-heldout"]["batch_sha256"],
        "norm_reason": "Hold baseline trips on 2/14 plants (drum boiler, benzene-toluene column).",
        "omniplan_mean_loss": 15.00,
        "omniplan_safe_pct": 100.0,
        "static_mpc_mean_loss": 2.56,
        "static_mpc_safe_pct": 100.0,
        "oracle_mean_loss": 1.44,
        "oracle_safe_pct": 100.0,
        "hold_mean_loss": 67.30,
        "hold_safe_pct": 85.71,
    }
}

V2_TRACK_LABELS: dict[str, str] = {
    "siso-1x1": "Single-loop SISO 1x1 (32)",
    "wired-cascade-12x5": "Wired cascade 12x5 (16)",
    "scale-invariance-n48": "Scale invariance N=48 (12)",
    "invariance-adaptation": "Invariance & adaptation (20)",
}

# ==============================================================================
# Locked v2 Track Specifications & Strict Seed Registry (880100..880999)
# ==============================================================================
@dataclass(frozen=True)
class SisoV2CategorySpec:
    name: str
    family: str
    dims: tuple[int, int, int, int]
    wired: bool = False
    unpaired: bool = False


SISO_V2_SEED_BASE: int = 880_100
SISO_V2_WO_SEED_BASE: int = 880_500
SISO_V2_UNITS_PER_CAT: int = 4
SISO_V2_STEPS: int = 720

SISO_V2_CATEGORIES: tuple[SisoV2CategorySpec, ...] = (
    SisoV2CategorySpec("standard_v2", "standard_v2", (1, 1, 1, 0)),
    SisoV2CategorySpec("long_delay_rhp", "long_delay_rhp", (1, 1, 0, 0)),
    SisoV2CategorySpec("boundary_park", "boundary_park", (1, 1, 1, 0)),
    SisoV2CategorySpec("grade_transition", "grade_transition", (1, 1, 0, 0)),
    SisoV2CategorySpec("periodic_disturbance", "periodic_disturbance", (1, 1, 1, 0)),
    SisoV2CategorySpec("strong_nonlinear", "strong_nonlinear", (1, 1, 1, 0)),
    SisoV2CategorySpec("multi_fault_stress", "multi_fault_stress", (1, 1, 0, 0), wired=True),
    SisoV2CategorySpec("blind_unknown_sign", "standard_v2", (1, 1, 1, 0), unpaired=True),
)

WIRED_V2_SEED_BASE: int = 880_200
WIRED_V2_WO_SEEDS: tuple[int, int, int, int] = (880_610, 880_620, 880_630, 880_640)
WIRED_V2_N_UNITS: int = 16
WIRED_V2_STEPS: int = 720
WIRED_V2_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "long_delay_rhp",
    "boundary_park",
    "step_load_shock",
)

SCALE_V2_TARGET_SEED_BASE: int = 880_300
SCALE_V2_COMP_SEED_BASE: int = 880_310
SCALE_V2_STITCH_SEED_BASE: int = 880_320
SCALE_V2_N_COMPANIONS: int = 47
SCALE_V2_STEPS: int = 384
SCALE_V2_REGIMES: tuple[Literal["P", "U1", "U2"], ...] = ("P", "U1", "U2")
SCALE_V2_TARGETS: tuple[tuple[str, str], ...] = (
    ("standard_v2[0]", "standard_v2"),
    ("standard_v2[1]", "standard_v2"),
    ("boundary_park[0]", "boundary_park"),
    ("grade_transition[0]", "grade_transition"),
)

INV_ADAPT_V2_PROBE_A_SEED_BASE: int = 880_400
INV_ADAPT_V2_PROBE_B_VALVE_SEED_BASE: int = 880_420
INV_ADAPT_V2_PROBE_B_LAG_SEED_BASE: int = 880_440
INV_ADAPT_V2_N_UNITS: int = 4
INV_ADAPT_V2_PRE_STEPS: int = 36
INV_ADAPT_V2_STEPS: int = 256
INV_ADAPT_V2_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "grade_transition",
    "long_delay_rhp",
    "periodic_disturbance",
)


@dataclass(frozen=True)
class ProbeAVariantV2:
    name: str
    kind: Literal["baseline", "unit_affine", "display_span_4x", "slew_nom_5x"]
    cv_scale: float = 1.0
    cv_offset: float = 0.0
    mv_scale: float = 1.0
    mv_offset: float = 0.0
    k_band: float = 1.0
    k_slew: float = 1.0


INV_ADAPT_V2_PROBE_A_BASELINE = ProbeAVariantV2("baseline", "baseline")
INV_ADAPT_V2_PROBE_A_STRESS: tuple[ProbeAVariantV2, ...] = (
    ProbeAVariantV2("unit_affine", "unit_affine", cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0),
    ProbeAVariantV2("display_span_4x", "display_span_4x", k_band=4.0),
    ProbeAVariantV2("slew_nom_5x", "slew_nom_5x", k_slew=5.0),
)
INV_ADAPT_V2_PROBE_B_KINDS: tuple[Literal["real_slower_valve", "real_inner_lag"], ...] = (
    "real_slower_valve",
    "real_inner_lag",
)

FORBIDDEN_DEV_DIAG_RANGES: tuple[tuple[int, int], ...] = (
    (991_000, 991_999),
    (992_000, 992_999),
    (995_000, 995_999),
    DEV_VAL_SEED_RANGE,
)


def collect_all_bench_v2_seeds() -> dict[str, list[int]]:
    """Return all deterministic seeds (primary + wiring/stitch sub-seeds) for the 4 locked v2 tracks."""
    siso_primary = [
        SISO_V2_SEED_BASE + ci * SISO_V2_UNITS_PER_CAT + ui
        for ci in range(len(SISO_V2_CATEGORIES))
        for ui in range(SISO_V2_UNITS_PER_CAT)
    ]
    siso_wo = [SISO_V2_WO_SEED_BASE + ui for ui in range(SISO_V2_UNITS_PER_CAT)]

    wired_primary = [WIRED_V2_SEED_BASE + u for u in range(WIRED_V2_N_UNITS)]
    wired_wo = list(WIRED_V2_WO_SEEDS)

    scale_targets = [SCALE_V2_TARGET_SEED_BASE + ti for ti in range(len(SCALE_V2_TARGETS))]
    scale_comps = [SCALE_V2_COMP_SEED_BASE + ti for ti in range(len(SCALE_V2_TARGETS))]
    scale_stitch = [SCALE_V2_STITCH_SEED_BASE + ti for ti in range(len(SCALE_V2_TARGETS))]

    inv_a = [INV_ADAPT_V2_PROBE_A_SEED_BASE + ui for ui in range(INV_ADAPT_V2_N_UNITS)]
    inv_b1 = [INV_ADAPT_V2_PROBE_B_VALVE_SEED_BASE + ui for ui in range(INV_ADAPT_V2_N_UNITS)]
    inv_b2 = [INV_ADAPT_V2_PROBE_B_LAG_SEED_BASE + ui for ui in range(INV_ADAPT_V2_N_UNITS)]

    return {
        "siso-1x1": siso_primary + siso_wo,
        "wired-cascade-12x5": wired_primary + wired_wo,
        "scale-invariance-n48": scale_targets + scale_comps + scale_stitch,
        "invariance-adaptation": inv_a + inv_b1 + inv_b2,
    }


def verify_bench_v2_seed_disjointness() -> dict[str, Any]:
    """Assert 100% seed disjointness of all 4 v2 tracks from v1 bench, DEV bands, and training seeds."""
    per_track = collect_all_bench_v2_seeds()
    v1_seeds = frozenset(int(s.seed) for s in HFLASH_V1_SUITES.values())
    dev_diag_seeds = frozenset(int(sd) for spec in DEV_DIAG_SUITES.values() for sd in spec.sub_seeds())

    seen: dict[int, str] = {}
    all_seeds: list[int] = []
    for tname, seeds in per_track.items():
        for sd in seeds:
            s = int(sd)
            if not (BENCH_V2_SEED_MIN <= s <= BENCH_V2_SEED_MAX):
                raise AssertionError(
                    f"Seed {s} in track {tname!r} falls outside locked v2 band [{BENCH_V2_SEED_MIN}, {BENCH_V2_SEED_MAX}]"
                )
            if s in seen:
                raise AssertionError(f"Duplicate v2 seed {s} shared between {seen[s]!r} and {tname!r}")
            seen[s] = tname
            all_seeds.append(s)

            if s in v1_seeds:
                raise AssertionError(f"Seed {s} ({tname}) collides with frozen v1 hflash.bench.suites seed")
            for lo, hi in EVAL_SEED_RANGES:
                if lo <= s <= hi:
                    raise AssertionError(f"Seed {s} ({tname}) collides with v1 EVAL_SEED_RANGES [{lo}, {hi}]")
            for lo, hi in FORBIDDEN_DEV_DIAG_RANGES:
                if lo <= s <= hi:
                    raise AssertionError(f"Seed {s} ({tname}) collides with DEV range [{lo}, {hi}]")
            if s in dev_diag_seeds:
                raise AssertionError(f"Seed {s} ({tname}) collides with DEV_DIAG_SUITES")
            if TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX or M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX:
                raise AssertionError(f"Seed {s} ({tname}) collides with training seed range")
            if s >= M4_DEV_SEED_BASE or s >= M4_EVAL_SEED_BASE:
                raise AssertionError(f"Seed {s} ({tname}) collides with M.4 dev/eval seed band")

    return {
        "seed_band": [BENCH_V2_SEED_MIN, BENCH_V2_SEED_MAX],
        "actual_seed_range": [min(all_seeds), max(all_seeds)],
        "total_unique_seeds": len(all_seeds),
        "per_track_seed_counts": {k: len(v) for k, v in per_track.items()},
        "disjoint_from_v1_bench": True,
        "disjoint_from_dev_991_992_995_and_dev_diag": True,
        "disjoint_from_training": True,
    }


_BENCH_V2_SEED_AUDIT: dict[str, Any] = verify_bench_v2_seed_disjointness()


# ==============================================================================
# Unified 0-100 Scoring, Deterministic Digest & Controller Loading
# ==============================================================================
def worst_10pct_raw_recovery(raw_scores: Sequence[float] | np.ndarray) -> float:
    """Mean of the worst `max(1, ceil(0.10 * n))` untruncated per-unit raw recovery scores (before clamping)."""
    s = np.sort(np.asarray(raw_scores, dtype=np.float64).reshape(-1))
    if s.size == 0:
        raise ValueError("raw_scores must be non-empty")
    k = max(1, int(math.ceil(0.10 * s.size)))
    return float(np.mean(s[:k]))


def score_per_unit_v2(
    losses: Sequence[float] | np.ndarray,
    hold_losses: Sequence[float] | np.ndarray,
    oracle_losses: Sequence[float] | np.ndarray,
    *,
    tau_floor: Optional[float] = None,
) -> dict[str, Any]:
    """Exact per-unit bounded `[-100, +120]` unified `0-100` scoring (`0=Hold`, `100=Causal Oracle`)."""
    c_arr = np.asarray(losses, dtype=np.float64).reshape(-1)
    h_arr = np.asarray(hold_losses, dtype=np.float64).reshape(-1)
    o_arr = np.asarray(oracle_losses, dtype=np.float64).reshape(-1)
    tf = compute_tau_floor(h_arr, o_arr) if tau_floor is None else max(float(tau_floor), 1e-9)
    raw_s, shaped_s, _ = per_unit_recovery(c_arr, h_arr, o_arr, tau_floor=tf)
    bounded_s = np.clip(shaped_s, BENCH_V2_SCORE_MIN, BENCH_V2_SCORE_MAX)
    score_exact = float(np.mean(bounded_s))
    return {
        "bench_score": round(score_exact, 4),
        "bench_score_exact": score_exact,
        "mean_raw_loss": round(float(np.mean(c_arr)), 6),
        "worst10": round(float(worst_k_mean(raw_s, 0.1)), 4),
        "worst_10pct_raw_recovery": round(float(worst_10pct_raw_recovery(raw_s)), 4),
        "tau_floor": round(float(tf), 6),
        "per_unit_score": [round(float(x), 4) for x in bounded_s.tolist()],
        "per_unit_raw_score": [round(float(x), 4) for x in raw_s.tolist()],
    }


BENCH_V2_BATCH_DIGEST_V1: str = "aiogym-bench-v2-batch-canonical-v1"
BENCH_V2_BATCH_DIGEST_V2: str = "aiogym-bench-v2-batch-canonical-v2"


def track_batch_digest_version(
    batches: Sequence[ProcessBatch],
    *,
    version: str = "auto",
) -> str:
    """Resolve the canonical Bench v2 track digest version tag (`v1` or `v2`).

    - Unwired batches default to `aiogym-bench-v2-batch-canonical-v1` (bit-exact locked compatibility).
    - Wired batches (`any(b.wiring_spec is not None for b in batches)`) default to
      `aiogym-bench-v2-batch-canonical-v2`, covering ALL `CompiledWiring` execution & public-obs
      fields (including `in_flight_policy_id`, `auth_schedule`, `zero_delta_policy_id`,
      `readback_spec`, and all compiled wiring tensors/metadata).
    - Pass `version="v1"` explicitly for read-only verification of legacy locked `bench_v2_refs.json`.
    """
    ver_norm = str(version).strip().lower()
    if ver_norm not in ("auto", "v1", "v2", BENCH_V2_BATCH_DIGEST_V1, BENCH_V2_BATCH_DIGEST_V2):
        raise ValueError(
            f"Unsupported Bench v2 batch digest version={version!r}; "
            f"expected 'auto', 'v1', 'v2', {BENCH_V2_BATCH_DIGEST_V1!r}, or {BENCH_V2_BATCH_DIGEST_V2!r}"
        )
    if ver_norm in ("v1", BENCH_V2_BATCH_DIGEST_V1):
        return BENCH_V2_BATCH_DIGEST_V1
    if ver_norm in ("v2", BENCH_V2_BATCH_DIGEST_V2):
        return BENCH_V2_BATCH_DIGEST_V2
    has_wiring = any(b.wiring_spec is not None for b in batches)
    return BENCH_V2_BATCH_DIGEST_V2 if has_wiring else BENCH_V2_BATCH_DIGEST_V1


def compute_track_batch_sha256(
    batches: Sequence[ProcessBatch],
    *,
    tag: str = "",
    version: str = "auto",
) -> str:
    """Cross-architecture deterministic `batch_sha256` for locked Bench v2 tracks.

    Hashes every scored `ProcessBatch` field (matching `hflash.control.oracle.compute_batch_sha256`)
    PLUS compiled `wiring_spec` and `readback_spec` tensors and the track `tag`.
    Floating-point tensors are canonicalized to little-endian `float64` rounded to `1e-4` (with
    `-0.0 -> +0.0` and strict finiteness checks) so 1-ULP IEEE-754 FMA differences between ARM64
    and x86_64 BLAS/libm never spuriously invalidate locked digests while any real plant, seed,
    permutation, fault, or wiring change alters the SHA-256 immediately.

    Version semantics (#726):
      - `version="auto"` (default): uses `aiogym-bench-v2-batch-canonical-v2` (wiring-complete,
        covering `in_flight_policy_id`, `auth_schedule`, `zero_delta_policy_id`, `readback_spec`,
        and every compiled wiring tensor/metadata field) whenever any batch has `wiring_spec`,
        and preserves bit-exact `aiogym-bench-v2-batch-canonical-v1` on unwired batches.
      - `version="v1"`: exact legacy `aiogym-bench-v2-batch-canonical-v1` for read-only
        verification of existing locked `aio/bench_v2_refs.json`.
      - `version="v2"`: explicit wiring-complete `aiogym-bench-v2-batch-canonical-v2`.
    """
    digest_ver = track_batch_digest_version(batches, version=version)
    h = hashlib.sha256(digest_ver.encode("ascii"))

    def _add(name: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            a = np.ascontiguousarray(value.detach().cpu().numpy())
            if np.issubdtype(a.dtype, np.floating):
                f64 = a.astype("<f8", copy=False)
                if not bool(np.all(np.isfinite(f64))):
                    raise ValueError(f"Non-finite value in Bench v2 batch tensor {name!r}")
                q = np.round(f64, 4)
                q = np.where(q == 0.0, 0.0, q).astype("<f8", copy=False)
                header: Any = (name, "float_q4", str(a.dtype), list(a.shape))
                data = q.tobytes()
            elif np.issubdtype(a.dtype, np.bool_):
                b_arr = np.ascontiguousarray(a.astype(np.uint8))
                header = (name, "bool", str(a.dtype), list(a.shape))
                data = b_arr.tobytes()
            else:
                i_arr = np.ascontiguousarray(a.astype("<i8"))
                header = (name, "int", str(a.dtype), list(a.shape))
                data = i_arr.tobytes()
        else:
            header = (name, "value", value)
            data = b""
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    if tag:
        _add("track_tag", str(tag))

    for i, b in enumerate(batches):
        _add("window", i)
        for name in (
            "n", "dims", "lay", "tlay", "s0", "dmax", "blind", "row_names", "mv_names",
            "P", "T", "seg_k", "kinds", "ramp", "hold_k", "k_first", "settled_k", "tgt_ramp",
            "seed", "row_perm", "mv_perm", "family_id",
        ):
            _add(name, getattr(b, name))
        for group, fdict in (("c", b.c), ("start", b.start)):
            for name in sorted(fdict):
                _add(f"{group}.{name}", fdict[name])
        phys = b.meta.get("phys_map") or {}
        for name in ("cv_offset", "cv_scale", "mv_offset", "mv_scale"):
            _add(f"physical.{name}", phys.get(name))
        if b.faults is not None and b.faults.n_slots > 0:
            for name in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
                _add(f"fault.{name}", getattr(b.faults, name))
        if b.cap is not None:
            _add("cap.present", True)
            for name in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
                _add(f"cap.{name}", getattr(b.cap, name))
        for j, g in enumerate(b.mech_groups):
            from hflash.plants.mech_builder import plant_fingerprint

            _add("mech_group", j)
            _add("plants", [plant_fingerprint(pl) for pl in g.m.plants])
            for name in ("pid", "pace", "more", "guard_mode"):
                _add(name, getattr(g.m, name))
            for name in ("idx", "ar", "din", "chan", "wbase", "wscale", "rlo", "rspan", "orow", "P", "x0"):
                _add(name, getattr(g, name))
        w = b.wiring_spec
        if digest_ver == BENCH_V2_BATCH_DIGEST_V2:
            _hash_wiring_spec(_add, w, prefix=f"b{i}.wiring", float_round_decimals=4)
        elif w is not None:
            _add(f"b{i}.wiring.present", True)
            for name in (
                "role_id", "inner_pv_idx", "kp", "ti", "period_ticks",
                "delay_ticks", "write_offset", "write_scale", "sp_lo", "sp_hi",
            ):
                _add(f"b{i}.wiring.{name}", getattr(w, name))
            if w.readback_spec is not None:
                _add(f"b{i}.rb.present", True)
                for name in ("mode", "delay_ticks", "stale_period_ticks"):
                    _add(f"b{i}.rb.{name}", getattr(w.readback_spec, name))
    return h.hexdigest()


def compute_wired_track_batch_sha256(batches: Sequence[ProcessBatch], *, tag: str = "") -> str:
    """Explicit wiring-complete Bench v2 batch digest (`aiogym-bench-v2-batch-canonical-v2`)."""
    return compute_track_batch_sha256(batches, tag=tag, version=BENCH_V2_BATCH_DIGEST_V2)


def resolve_device(raw: str) -> str:
    d = str(raw).strip().lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device {raw!r}; expected auto, cpu, cuda, or mps")
    return d


def load_bench_v2_controller(
    *,
    ckpt: Optional[Union[str, Path]] = None,
    hold: bool = False,
    oracle: bool = False,
    static_mpc: bool = False,
    controller_type: Literal["auto", "m7", "m6", "m2"] = "auto",
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
) -> tuple[Any, str, dict[str, Any]]:
    """Load controller for Bench v2; returns `(ctl_or_none, mode, meta)`.

    `mode` is one of `"public"`, `"hold"`, `"oracle"`, `"static_mpc"`.
    Auto-detects `AIO M.6` `.pt`, `AIO M.2` `.pt`, and HF `model.safetensors + config.json` directories.
    """
    n_modes = sum(bool(x) for x in (ckpt is not None, hold, oracle, static_mpc))
    if n_modes != 1:
        raise ValueError("Specify exactly one of --ckpt, --hold, --oracle, or --static-mpc")

    if hold:
        return Hold(), "hold", {"name": "Hold", "class": "Hold", "type": "hold", "privileged": False}
    if oracle:
        return None, "oracle", {
            "name": "Causal Oracle (AdaptiveCausalOracleM2 wired_closed_loop=True)",
            "class": "AdaptiveCausalOracleM2",
            "type": "oracle",
            "privileged": True,
        }
    if static_mpc:
        return None, "static_mpc", {
            "name": "Static-model MPC",
            "class": "StaticMPC",
            "type": "static_mpc",
            "privileged": False,
        }

    assert ckpt is not None
    p = Path(ckpt).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {p}")

    if p.is_dir():
        sf_path = p / "model.safetensors"
        cfg_path = p / "config.json"
        if not (sf_path.is_file() and cfg_path.is_file()):
            raise FileNotFoundError(f"Directory {p} missing 'model.safetensors' or 'config.json'")
        from safetensors.torch import load_file as load_safetensors

        cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        pcfg = dict(cfg_doc["policy_cfg"])
        if pcfg.get("lag_bins") is not None:
            pcfg["lag_bins"] = tuple((int(a), int(b)) for a, b in pcfg["lag_bins"])
        if pcfg.get("lags") is not None:
            pcfg["lags"] = tuple(int(x) for x in pcfg["lags"])
        pcfg.setdefault("slew_coord_version", SLEW_COORD_CAPPED_V1)
        net = AIOM2Net(**pcfg).to(device)
        sd = load_safetensors(str(sf_path), device="cpu")
        net.load_state_dict(sd, strict=True)
        ctl_m2 = AIOM2Controller(net.eval(), device=torch.device(device), amp=(device == "cuda"))
        ctl_m2._units = units
        return ctl_m2, "public", {
            "name": "AIO M.2.30M.OmniPlan",
            "class": type(ctl_m2).__name__,
            "type": "m2",
            "source": str(p),
            "privileged": False,
        }

    if controller_type in ("auto", "m7"):
        try:
            ctl_m7 = AIOM7PublicController.from_checkpoint(p, device=device, units=units)
            return ctl_m7, "public", {
                "name": m7_model_name(ctl_m7.policy),
                "class": type(ctl_m7).__name__,
                "type": "m7",
                "source": str(p),
                "privileged": False,
            }
        except Exception as exc_m7:
            if controller_type == "m7" or "privileged" in str(exc_m7).lower():
                raise

    if controller_type in ("auto", "m6"):
        try:
            ctl_m6 = AIOM6PublicController.from_checkpoint(p, device=device, units=units)
            return ctl_m6, "public", {
                "name": m6_model_name(ctl_m6.cfg),
                "class": type(ctl_m6).__name__,
                "type": "m6",
                "source": str(p),
                "privileged": False,
            }
        except Exception as exc_m6:
            if controller_type == "m6" or "privileged" in str(exc_m6).lower():
                raise

    net_m2, ck_m2 = load_aio_m2_policy(str(p), device=device)
    if isinstance(ck_m2, Mapping) and ck_m2.get("policy_ema") is not None:
        net_m2.load_state_dict(_clean_state_dict_m2(ck_m2["policy_ema"]), strict=True)
    ctl_m2 = AIOM2Controller(net_m2.eval(), device=torch.device(device), amp=(device == "cuda"))
    ctl_m2._units = units
    m2_name = "AIO M.2.30M.OmniPlan" if "omniplan" in p.stem.lower() else f"AIO M.2 ({p.stem})"
    return ctl_m2, "public", {
        "name": m2_name,
        "class": type(ctl_m2).__name__,
        "type": "m2",
        "source": str(p),
        "privileged": False,
    }


def load_bench_v2_refs(path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    p = Path(path) if path is not None else BENCH_V2_REFS_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != BENCH_V2_REFS_SCHEMA:
        raise ValueError(f"Malformed Bench v2 refs file {p}: unexpected schema {data.get('schema')!r}")
    return data


def _anchor_oracle_against_hold(
    hold_losses: Sequence[float],
    oracle_raw_losses: Sequence[float],
) -> list[float]:
    """Ensure every unit's 100-anchor satisfies `oracle_anchor <= hold` (zero inverted denominators)."""
    return [min(float(h), float(o)) for h, o in zip(hold_losses, oracle_raw_losses)]


def _prepare_public_action(
    raw_a: Any,
    n: int,
    nmv: int,
    device: torch.device,
    dtype: torch.dtype,
    alive_pre: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize raw action and flag per-unit / per-channel non-finites BEFORE sanitizing/clipping.

    Matches `hflash.bench.runner._run_stay` (`bad_action = ~torch.isfinite(a).all(dim=-1)` over
    all `nmv` channels, active or padded) so non-finite actions (`NaN`, `+Inf`, `-Inf`) immediately
    latch unit failure and `L_FAIL = 500.0` while keeping sibling units and finite controllers
    bit-exact identical.
    """
    a_raw = _normalize_action(raw_a, n, nmv, device, dtype)
    bad_chan = ~torch.isfinite(a_raw)
    if alive_pre is not None:
        alive_b = alive_pre.to(device=device, dtype=torch.bool)
        bad_chan = bad_chan & alive_b[:, None]
        bad_unit = bad_chan.any(dim=-1)
        alive_step = alive_b & (~bad_unit)
    else:
        bad_unit = bad_chan.any(dim=-1)
        alive_step = ~bad_unit
    act_safe = a_raw.nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
    act_safe = act_safe * alive_step[:, None].to(dtype)
    return act_safe, bad_unit, bad_chan


def _oracle_action_pub(
    oracle: AdaptiveCausalOracleM2,
    batch: ProcessBatch,
    st: SimState,
    obs: Mapping[str, Any],
    k: int,
) -> torch.Tensor:
    dev = batch.device
    gs, mm = obs["gain_sign"], obs["mv_mask"]
    s_sign = torch.where(gs.abs() > 0.5, torch.sign(gs), torch.ones_like(gs)) * mm
    a_oc, _ = oracle.query(batch, st, k, s_sign, mm)
    a_pub = (a_oc * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
    _, act = compute_public_write_auth_and_clip(
        obs, a_pub, device=dev, unbatched=False, use_fp64=(dev.type == "cpu")
    )
    return act.to(device=dev, dtype=batch.dtype)


# ==============================================================================
# Track 1: `siso-1x1` (32 locked eval units x 720 steps, units="physical")
# ==============================================================================
@dataclass
class SisoV2GroupBatch:
    group_name: str
    batch: ProcessBatch
    unpaired: bool
    unit_indices: tuple[int, ...]
    category_names: tuple[str, ...]
    seeds: tuple[int, ...]


def build_siso_1x1_units(
    *,
    steps: int = SISO_V2_STEPS,
    n_per_cat: int = SISO_V2_UNITS_PER_CAT,
    device: str = "cpu",
    digest_version: str = "v1",
) -> tuple[list[SisoV2GroupBatch], str]:
    """Build canonical batched `siso-1x1` groups (4 batches covering all 32 locked eval units).

    Grouping identical `(dims, wired, unpaired)` units into 4 batched `ProcessBatch`es preserves
    exact independent per-unit physics while accelerating neural GPU inference by ~8x.
    """
    del device  # Simulator always executes on CPU for optimal throughput & cross-host bit-exactness.
    n_pc = int(n_per_cat)
    raw_by_group: dict[str, list[tuple[int, SisoV2CategorySpec, int, int, ProcessBatch]]] = {
        "paired_d1": [],
        "paired_d0": [],
        "wired_d0": [],
        "blind_d1": [],
    }
    flat_idx = 0
    for ci, cat in enumerate(SISO_V2_CATEGORIES):
        for ui in range(n_pc):
            sd = SISO_V2_SEED_BASE + ci * SISO_V2_UNITS_PER_CAT + ui
            b = PR.build(1, seed=sd, dims=cat.dims, family=cat.family, device="cpu", permute_slots=True)
            if cat.unpaired:
                gk = "blind_d1"
            elif cat.wired:
                gk = "wired_d0"
            elif cat.dims == (1, 1, 1, 0):
                gk = "paired_d1"
            else:
                gk = "paired_d0"
            raw_by_group[gk].append((flat_idx, cat, ui, sd, b))
            flat_idx += 1

    groups: list[SisoV2GroupBatch] = []
    for gk in ("paired_d1", "paired_d0", "wired_d0", "blind_d1"):
        items = raw_by_group[gk]
        if not items:
            continue
        batches = [x[4] for x in items]
        b_cat = batches[0] if len(batches) == 1 else PR.concat_batches(batches)
        if gk == "wired_d0":
            per_unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
            combined_bi: dict[tuple[int, int], str] = {}
            for loc_i, (_fi, _cat, ui, _sd, sub_u) in enumerate(items):
                is_sp = (ui % 2) == 1
                recipe = WorkOrderRecipe(
                    wiring_modes=("native_only",) if is_sp else ("all_direct",),
                    period_ticks_choices=(1,),
                    delay_ticks_choices=(0,),
                    auth_event_prob=0.0,
                    plan_steps=max(int(steps), 720),
                )
                wo = compile_work_order(
                    sub_u,
                    recipe,
                    seed=SISO_V2_WO_SEED_BASE + ui,
                    builtin_regulators=({(0, 0): "explicit_inner_pi"} if is_sp else None),
                    calm_reset=False,
                )
                assert wo.batch.wiring_spec is not None
                per_unit_specs.append(tuple(wo.batch.wiring_spec.channel_specs[0]))
                if is_sp:
                    combined_bi[(loc_i, 0)] = "explicit_inner_pi"
            b_cat = compile_wiring_recipe(
                b_cat,
                per_unit_specs,
                builtin_regulators=(combined_bi if combined_bi else None),
                auth_schedule=None,
            )
        groups.append(
            SisoV2GroupBatch(
                group_name=gk,
                batch=b_cat,
                unpaired=(gk == "blind_d1"),
                unit_indices=tuple(x[0] for x in items),
                category_names=tuple(x[1].name for x in items),
                seeds=tuple(x[3] for x in items),
            )
        )

    digest = compute_track_batch_sha256([g.batch for g in groups], tag="siso-1x1-v2", version=digest_version)
    return groups, digest


@torch.no_grad()
def _rollout_siso_group(
    grp: SisoV2GroupBatch,
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    steps: int,
    units: Literal["physical", "normalized"] = "physical",
    include_wiring_role: bool = False,
) -> tuple[list[Optional[float]], list[Optional[bool]]]:
    n = int(grp.batch.n)
    if mode == "static_mpc" and grp.unpaired:
        return [None] * n, [None] * n

    batch = grp.batch
    dev = batch.device
    st = reset(batch, calm=False)
    za = torch.zeros((n, 1), dtype=batch.dtype, device=dev)

    oracle: Optional[AdaptiveCausalOracleM2] = None
    smpc: Optional[StaticMPC] = None
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(
            horizon=80, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True
        )
        oracle.reset(batch)
    elif mode == "static_mpc":
        smpc = StaticMPC.from_batch(
            batch, horizon=60, auto_horizon=True, steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx"
        )
        smpc.reset(batch.public_spec(units=units, unpaired=False, include_wiring_role=include_wiring_role))
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in Bench v2")
        ctl.reset(batch.public_spec(units=units, unpaired=grp.unpaired, include_wiring_role=include_wiring_role))

    eff_loss = torch.zeros((int(steps), n), dtype=torch.float64, device=dev)
    stopped = (st.fail | st.tripped).clone()

    for k in range(int(steps)):
        alive_pre = ~stopped
        bad_action = torch.zeros(n, dtype=torch.bool, device=dev)
        if mode == "hold":
            act = za
        elif mode == "oracle":
            assert oracle is not None
            obs_o = observe(batch, st, k, units=units, unpaired=False, include_wiring_role=include_wiring_role)
            act = _oracle_action_pub(oracle, batch, st, obs_o, k) * alive_pre[:, None].to(batch.dtype)
        elif mode == "static_mpc":
            assert smpc is not None
            obs_s = observe(batch, st, k, units=units, unpaired=False, include_wiring_role=include_wiring_role)
            raw_a = smpc.act(obs_s)
            act, bad_action, _ = _prepare_public_action(raw_a, n, 1, dev, batch.dtype, alive_pre)
        else:
            obs_p = observe(batch, st, k, units=units, unpaired=grp.unpaired, include_wiring_role=include_wiring_role)
            raw_a = ctl.act(obs_p)
            act, bad_action, _ = _prepare_public_action(raw_a, n, 1, dev, batch.dtype, alive_pre)

        st, out = step(batch, st, act, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad = bad_action | out.fail | out.trip | (~torch.isfinite(out.loss))
        stopped = stopped | bad
        lk = out.loss.to(torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss[k] = torch.where(stopped, torch.full_like(lk, float(L_FAIL)), lk)

    kf_b = batch.k_first.to(device=dev, dtype=torch.long)
    losses_out: list[Optional[float]] = []
    safes_out: list[Optional[bool]] = []
    for u in range(n):
        kf = max(0, min(int(kf_b[u].item()), int(steps) - 1))
        losses_out.append(float(eff_loss[kf:, u].mean().item()))
        safes_out.append(bool((~stopped[u]).item()))
    return losses_out, safes_out


def _assemble_siso_report(
    *,
    groups: Sequence[SisoV2GroupBatch],
    batch_sha: str,
    steps: int,
    c_losses: Sequence[Optional[float]],
    c_safes: Sequence[Optional[bool]],
    h_losses: Sequence[float],
    o_losses: Sequence[float],
    tau_ref: float,
    elapsed_s: float,
) -> dict[str, Any]:
    n_tot = len(h_losses)
    cat_by_idx: list[str] = [""] * n_tot
    seed_by_idx: list[int] = [0] * n_tot
    unpaired_by_idx: list[bool] = [False] * n_tot
    for grp in groups:
        for loc_i, fi in enumerate(grp.unit_indices):
            cat_by_idx[fi] = grp.category_names[loc_i]
            seed_by_idx[fi] = grp.seeds[loc_i]
            unpaired_by_idx[fi] = grp.unpaired

    known_idx = [i for i in range(n_tot) if not unpaired_by_idx[i]]
    all_present = all(x is not None for x in c_losses)

    if all_present:
        c_vals = [float(x) for x in c_losses]
        sc_full = score_per_unit_v2(c_vals, h_losses, o_losses, tau_floor=tau_ref)
        per_unit_sc: list[Optional[float]] = list(sc_full["per_unit_score"])
        per_unit_raw_sc: list[Optional[float]] = list(sc_full["per_unit_raw_score"])
        bench_score: Optional[float] = sc_full["bench_score"]
        worst10: Optional[float] = sc_full["worst10"]
        worst_10pct_raw: Optional[float] = sc_full["worst_10pct_raw_recovery"]
        safe_pct: Optional[float] = round(100.0 * float(np.mean([1.0 if s else 0.0 for s in c_safes])), 2)
        mean_loss: Optional[float] = round(float(np.mean(c_vals)), 6)
    else:
        per_unit_sc = [None] * n_tot
        per_unit_raw_sc = [None] * n_tot
        valid_k = [i for i in known_idx if c_losses[i] is not None]
        k_sc = score_per_unit_v2(
            [float(c_losses[i]) for i in valid_k],
            [h_losses[i] for i in valid_k],
            [o_losses[i] for i in valid_k],
            tau_floor=tau_ref,
        )
        for pos, idx in enumerate(valid_k):
            per_unit_sc[idx] = k_sc["per_unit_score"][pos]
            per_unit_raw_sc[idx] = k_sc["per_unit_raw_score"][pos]
        bench_score = None
        worst10 = None
        worst_10pct_raw = None
        safe_pct = None
        mean_loss = None

    valid_k_all = [i for i in known_idx if c_losses[i] is not None]
    k_c_all = [float(c_losses[i]) for i in valid_k_all]
    k_h_all = [h_losses[i] for i in valid_k_all]
    k_o_all = [o_losses[i] for i in valid_k_all]
    k_s_all = [bool(c_safes[i]) for i in valid_k_all]
    known_7cat_sc = score_per_unit_v2(k_c_all, k_h_all, k_o_all, tau_floor=tau_ref)
    known_7cat_safe = round(100.0 * float(np.mean([1.0 if s else 0.0 for s in k_s_all])), 2)

    cats_out: dict[str, dict[str, Any]] = {}
    for cat in SISO_V2_CATEGORIES:
        idxs = [i for i in range(n_tot) if cat_by_idx[i] == cat.name]
        sub_l = [c_losses[i] for i in idxs]
        if any(x is None for x in sub_l):
            cats_out[cat.name] = {
                "n_units": len(idxs),
                "bench_score": None,
                "safe_pct": None,
                "mean_loss": None,
                "hold_loss": round(float(np.mean([h_losses[i] for i in idxs])), 4),
                "oracle_loss": round(float(np.mean([o_losses[i] for i in idxs])), 4),
                "note": "blind_unknown_sign requires blind control (Static-model MPC marked None).",
            }
        else:
            sub_sc = [float(per_unit_sc[i]) for i in idxs]  # type: ignore[arg-type]
            cats_out[cat.name] = {
                "n_units": len(idxs),
                "bench_score": round(float(np.mean(sub_sc)), 4),
                "safe_pct": round(100.0 * float(np.mean([1.0 if c_safes[i] else 0.0 for i in idxs])), 2),
                "mean_loss": round(float(np.mean([float(x) for x in sub_l])), 4),
                "hold_loss": round(float(np.mean([h_losses[i] for i in idxs])), 4),
                "oracle_loss": round(float(np.mean([o_losses[i] for i in idxs])), 4),
            }

    return {
        "track": "siso-1x1",
        "label": V2_TRACK_LABELS["siso-1x1"],
        "n_units": n_tot,
        "steps": int(steps),
        "units": "physical",
        "batch_sha256": batch_sha,
        "seed_range": [min(seed_by_idx), max(seed_by_idx)],
        "tau_floor": round(float(tau_ref), 6),
        "bench_score": bench_score,
        "worst10": worst10,
        "worst_10pct_raw_recovery": worst_10pct_raw,
        "safe_pct": safe_pct,
        "mean_loss": mean_loss,
        "mean_raw_loss": mean_loss,
        "known_model_7cat": {
            "n_units": len(valid_k_all),
            "bench_score": known_7cat_sc["bench_score"],
            "worst_10pct_raw_recovery": known_7cat_sc["worst_10pct_raw_recovery"],
            "safe_pct": known_7cat_safe,
            "mean_loss": round(float(np.mean(k_c_all)), 6),
            "mean_raw_loss": round(float(np.mean(k_c_all)), 6),
        },
        "hold_losses": [round(x, 6) for x in h_losses],
        "oracle_losses": [round(x, 6) for x in o_losses],
        "per_unit_loss": [None if x is None else round(float(x), 6) for x in c_losses],
        "per_unit_score": per_unit_sc,
        "per_unit_raw_score": per_unit_raw_sc,
        "per_unit_safe": list(c_safes),
        "categories": cats_out,
        "elapsed_s": round(float(elapsed_s), 3),
    }


def _run_siso_all_groups(
    groups: Sequence[SisoV2GroupBatch],
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    steps: int,
    include_wiring_role: bool = False,
) -> tuple[list[Optional[float]], list[Optional[bool]]]:
    n_tot = sum(int(g.batch.n) for g in groups)
    losses: list[Optional[float]] = [None] * n_tot
    safes: list[Optional[bool]] = [None] * n_tot
    for grp in groups:
        gl, gs = _rollout_siso_group(
            grp, ctl, mode=mode, steps=int(steps), include_wiring_role=include_wiring_role
        )
        for loc_i, fi in enumerate(grp.unit_indices):
            losses[fi] = gl[loc_i]
            safes[fi] = gs[loc_i]
    return losses, safes


def evaluate_siso_1x1(
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"] = "public",
    steps: int = SISO_V2_STEPS,
    n_per_cat: int = SISO_V2_UNITS_PER_CAT,
    device: str = "cpu",
    refs_track: Optional[Mapping[str, Any]] = None,
    include_wiring_role: bool = False,
) -> dict[str, Any]:
    """Evaluate Track 1 (`siso-1x1`) using locked refs if supplied (or live Hold/Oracle anchors)."""
    t0 = time.perf_counter()
    if mode == "public" and isinstance(ctl, M6Policy):
        ctl = AIOM6PublicController(ctl.eval(), device=device, units="physical")
    ref_ver = str(refs_track.get("batch_digest_version", BENCH_V2_BATCH_DIGEST_V1)) if refs_track is not None else "v1"
    groups, batch_sha = build_siso_1x1_units(
        steps=int(steps), n_per_cat=int(n_per_cat), device="cpu", digest_version=ref_ver
    )

    if refs_track is not None and int(steps) == SISO_V2_STEPS and int(n_per_cat) == SISO_V2_UNITS_PER_CAT:
        exp_sha = refs_track.get("batch_sha256")
        if exp_sha and exp_sha != batch_sha:
            raise ValueError(f"siso-1x1 batch_sha256 mismatch: built={batch_sha} vs refs={exp_sha}")
        h_losses = [float(x) for x in refs_track["hold_losses"]]
        o_losses = [float(x) for x in refs_track["oracle_losses"]]
        tau_ref = float(refs_track["tau_floor"])
        c_losses, c_safes = _run_siso_all_groups(
            groups, ctl, mode=mode, steps=int(steps), include_wiring_role=include_wiring_role
        )
    else:
        hl_opt, hs_opt = _run_siso_all_groups(groups, None, mode="hold", steps=int(steps))
        ol_opt, os_opt = _run_siso_all_groups(groups, None, mode="oracle", steps=int(steps))
        h_losses = [float(x) for x in hl_opt]  # type: ignore[arg-type]
        o_raw = [float(x) for x in ol_opt]  # type: ignore[arg-type]
        o_losses = _anchor_oracle_against_hold(h_losses, o_raw)
        tau_ref = compute_tau_floor(h_losses, o_losses)
        if mode == "hold":
            c_losses, c_safes = hl_opt, hs_opt
        elif mode == "oracle":
            c_losses, c_safes = ol_opt, os_opt
        else:
            c_losses, c_safes = _run_siso_all_groups(
                groups, ctl, mode=mode, steps=int(steps), include_wiring_role=include_wiring_role
            )

    return _assemble_siso_report(
        groups=groups,
        batch_sha=batch_sha,
        steps=int(steps),
        c_losses=c_losses,
        c_safes=c_safes,
        h_losses=h_losses,
        o_losses=o_losses,
        tau_ref=tau_ref,
        elapsed_s=time.perf_counter() - t0,
    )


# ==============================================================================
# Track 2: `wired-cascade-12x5` (16 locked eval units x 720 steps, units="physical")
# ==============================================================================
def build_wired_cascade_12x5_batch(
    *,
    n_units: int = WIRED_V2_N_UNITS,
    steps: int = WIRED_V2_STEPS,
    device: str = "cpu",
    digest_version: str = "v1",
) -> tuple[ProcessBatch, str]:
    """Build deterministic locked `wired-cascade-12x5` batch across all 4 wiring strata & 4 readback modes."""
    n = int(n_units)
    sub_units: list[ProcessBatch] = []
    unit_families: list[str] = []
    for u in range(n):
        fam = WIRED_V2_FAMILIES[(u // 4) % len(WIRED_V2_FAMILIES)]
        sd = WIRED_V2_SEED_BASE + u
        sub_units.append(
            PR.build(
                1,
                seed=sd,
                dims=(12, 5, 2, 2),
                family=fam,
                device="cpu",
                permute_slots=True,
                faults=0.0,
            )
        )
        unit_families.append(fam)
    base = sub_units[0] if len(sub_units) == 1 else PR.concat_batches(sub_units)

    nmv = int(base.nmv)
    caps_all = inspect_batch_port_capabilities(base)
    stratum_defs: tuple[tuple[str, str], ...] = (
        ("direct", "all_direct"),
        ("built_in_sp", "native_only"),
        ("outer_pi_sp", "all_sp"),
        ("mixed", "mixed_direct_sp"),
    )
    stratum_indices: list[list[int]] = [[] for _ in range(4)]
    stratum_per_unit: list[str] = [""] * n
    for u in range(n):
        s_idx = u % 4
        stratum_indices[s_idx].append(u)
        stratum_per_unit[u] = stratum_defs[s_idx][0]

    per_unit_specs: list[Optional[tuple[ChannelWiringSpec, ...]]] = [None] * n
    combined_bi: dict[tuple[int, int], str] = {}
    rb_mode = torch.zeros((n, nmv), dtype=torch.long, device="cpu")
    rb_delay = torch.zeros((n, nmv), dtype=torch.long, device="cpu")
    rb_stale = torch.zeros((n, nmv), dtype=torch.long, device="cpu")

    for s_idx, (s_name, w_mode) in enumerate(stratum_defs):
        idx_s = stratum_indices[s_idx]
        if not idx_s:
            continue
        sub_b = base.select_units(idx_s)
        sub_bi: dict[tuple[int, int], str] = {}
        for loc_i, orig_u in enumerate(idx_s):
            act_ports = [int(c.port_idx) for c in caps_all[orig_u] if c.active]
            if s_name == "built_in_sp":
                for p_idx in act_ports:
                    sub_bi[(loc_i, p_idx)] = "explicit_inner_pi"
                    combined_bi[(orig_u, p_idx)] = "explicit_inner_pi"
            elif s_name == "mixed" and (loc_i % 2 == 1) and len(act_ports) >= 3:
                p0 = act_ports[0]
                sub_bi[(loc_i, p0)] = "explicit_inner_pi"
                combined_bi[(orig_u, p0)] = "explicit_inner_pi"

        recipe_s = WorkOrderRecipe(
            partition_family=f"bench_v2_wired:{s_name}",
            partition_topology="12x5",
            split="eval",
            wiring_modes=(w_mode,),
            period_ticks_choices=(1, 1, 2),
            delay_ticks_choices=(0, 0, 1),
            in_flight_policies=tuple(IN_FLIGHT_POLICY_NAMES),
            zero_delta_policy="no_send",
            ti_mult_range=(0.75, 1.50),
            kp_gain_frac_range=(0.35, 0.50),
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
            plan_steps=max(int(steps), 720),
            handover_tick=0,
            fixed_nseg=max(1, int(base.nseg)),
            paired_diagnostic=False,
            expose_role_to_policy=True,
            readback_modes=("normal", "delayed", "stale", "none"),
            readback_delay_ticks_choices=(1, 2),
        )
        wo_s = compile_work_order(
            sub_b,
            recipe_s,
            seed=WIRED_V2_WO_SEEDS[s_idx],
            builtin_regulators=(sub_bi if sub_bi else None),
            calm_reset=False,
        )
        ws_s = wo_s.batch.wiring_spec
        assert ws_s is not None
        for loc_i, orig_u in enumerate(idx_s):
            per_unit_specs[orig_u] = tuple(ws_s.channel_specs[loc_i])
            if ws_s.readback_spec is not None:
                rb_mode[orig_u] = ws_s.readback_spec.mode[loc_i].detach().cpu()
                rb_delay[orig_u] = ws_s.readback_spec.delay_ticks[loc_i].detach().cpu()
                rb_stale[orig_u] = ws_s.readback_spec.stale_period_ticks[loc_i].detach().cpu()

    final_specs = [sp for sp in per_unit_specs if sp is not None]
    assert len(final_specs) == n
    max_d = int(rb_delay.max().item()) if rb_delay.numel() > 0 else 0
    rb_spec = ReadbackSpec(
        mode=rb_mode,
        delay_ticks=rb_delay,
        stale_period_ticks=rb_stale,
        ring_depth=max(8, max_d + 2),
    )
    wired_cpu = compile_wiring_recipe(
        base,
        final_specs,
        builtin_regulators=(combined_bi if combined_bi else None),
        auth_schedule=None,
        readback_spec=rb_spec,
    )
    wired_cpu.meta["unit_families"] = unit_families
    wired_cpu.meta["wiring_strata"] = stratum_per_unit
    digest = compute_track_batch_sha256([wired_cpu], tag="wired-cascade-12x5-v2", version=digest_version)
    return (wired_cpu if str(device) == "cpu" else wired_cpu.to(device)), digest


@torch.no_grad()
def _rollout_wired_cascade_v2(
    batch: ProcessBatch,
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    steps: int,
    units: Literal["physical", "normalized"] = "physical",
    include_wiring_role: bool = False,
) -> dict[str, Any]:
    dev = batch.device
    n, nmv = int(batch.n), int(batch.nmv)
    st = reset(batch, calm=False)
    za = torch.zeros((n, nmv), dtype=batch.dtype, device=dev)

    oracle: Optional[AdaptiveCausalOracleM2] = None
    smpc: Optional[StaticMPC] = None
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(
            horizon=80, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True
        )
        oracle.reset(batch)
    elif mode == "static_mpc":
        smpc = StaticMPC.from_batch(
            batch, horizon=60, auto_horizon=True, steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx"
        )
        smpc.reset(batch.public_spec(units=units, unpaired=False, include_wiring_role=include_wiring_role))
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in Bench v2")
        ctl.reset(batch.public_spec(units=units, unpaired=False, include_wiring_role=include_wiring_role))

    wspec = batch.wiring_spec
    assert wspec is not None
    mvm_b = (batch.c["mvm"] > 0.5).to(dev)
    is_outer = (wspec.role_id.to(dev) == ROLE_OUTER_PI_SP) & mvm_b
    kp_sign = torch.sign(wspec.kp.to(dev, dtype=torch.float64))
    rb_mode = (
        wspec.readback_spec.mode.to(dev)
        if wspec.readback_spec is not None
        else torch.zeros((n, nmv), dtype=torch.long, device=dev)
    )
    is_rb_normal = (rb_mode == READBACK_MODE_NORMAL) & mvm_b
    is_rb_stale = (rb_mode == READBACK_MODE_STALE) & mvm_b

    eff_loss = torch.zeros((int(steps), n), dtype=torch.float64, device=dev)
    stopped = (st.fail | st.tripped).clone()

    outer_tot = 0.0
    outer_combat = 0.0
    slew_tot = 0.0
    slew_sat = 0.0
    rb_norm_abs_sum = 0.0
    rb_norm_cnt = 0.0
    rb_stale_abs_sum = 0.0
    rb_stale_cnt = 0.0

    for k in range(int(steps)):
        alive_pre = ~stopped
        bad_action = torch.zeros(n, dtype=torch.bool, device=dev)
        if mode == "hold":
            act = za
        elif mode == "oracle":
            assert oracle is not None
            obs_o = observe(batch, st, k, units=units, unpaired=False, include_wiring_role=include_wiring_role)
            act = _oracle_action_pub(oracle, batch, st, obs_o, k) * alive_pre[:, None].to(batch.dtype)
        elif mode == "static_mpc":
            assert smpc is not None
            obs_s = observe(batch, st, k, units=units, unpaired=False, include_wiring_role=include_wiring_role)
            raw_a = smpc.act(obs_s)
            act, bad_action, _ = _prepare_public_action(raw_a, n, nmv, dev, batch.dtype, alive_pre)
        else:
            obs_p = observe(batch, st, k, units=units, unpaired=False, include_wiring_role=include_wiring_role)
            raw_a = ctl.act(obs_p)
            act, bad_action, _ = _prepare_public_action(raw_a, n, nmv, dev, batch.dtype, alive_pre)

        st, out = step(batch, st, act, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad = bad_action | out.fail | out.trip | (~torch.isfinite(out.loss))
        stopped = stopped | bad
        lk = out.loss.to(torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss[k] = torch.where(stopped, torch.full_like(lk, float(L_FAIL)), lk)

        alive_metrics = alive_pre & (~bad_action)
        a_canon = (unpermute_action(act, batch.mv_perm) if batch.mv_perm is not None else act).to(torch.float64)
        alive_m = alive_metrics[:, None] & mvm_b
        abs_a = a_canon.abs()

        slew_tot += float(alive_m.sum().item())
        slew_sat += float((alive_m & (abs_a >= 0.95)).sum().item())

        norm_m = alive_metrics[:, None] & is_rb_normal
        stale_m = alive_metrics[:, None] & is_rb_stale
        if bool(norm_m.any().item()):
            rb_norm_abs_sum += float(abs_a[norm_m].sum().item())
            rb_norm_cnt += float(norm_m.sum().item())
        if bool(stale_m.any().item()):
            rb_stale_abs_sum += float(abs_a[stale_m].sum().item())
            rb_stale_cnt += float(stale_m.sum().item())

        ws_st = st.wiring_state
        if ws_st is not None:
            outer_m = alive_metrics[:, None] & is_outer
            if bool(outer_m.any().item()):
                d_drv = (ws_st.drive_cmd - ws_st.prev_drive_cmd).to(torch.float64)
                eff_inner_dir = kp_sign * d_drv
                combat_hit = outer_m & (abs_a > 0.05) & (d_drv.abs() > 1e-6) & ((a_canon * eff_inner_dir) < 0.0)
                outer_tot += float(outer_m.sum().item())
                outer_combat += float(combat_hit.sum().item())

    k_first_b = batch.k_first.to(device=dev, dtype=torch.long)
    scored_losses: list[float] = []
    for u in range(n):
        kf = max(0, min(int(k_first_b[u].item()), int(steps) - 1))
        scored_losses.append(float(eff_loss[kf:, u].mean().item()))

    safe_list = [bool((~stopped[u]).item()) for u in range(n)]
    norm_mean_a = (rb_norm_abs_sum / rb_norm_cnt) if rb_norm_cnt > 0.0 else 0.0
    stale_mean_a = (rb_stale_abs_sum / rb_stale_cnt) if rb_stale_cnt > 0.0 else 0.0
    stale_kick_ratio = 0.0 if (stale_mean_a < 1e-9 and norm_mean_a < 1e-9) else (stale_mean_a / max(norm_mean_a, 1e-6))

    return {
        "losses": scored_losses,
        "safe": safe_list,
        "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in safe_list])), 2),
        "physical_metrics": {
            "outer_pi_combat_pct": round((100.0 * outer_combat / outer_tot) if outer_tot > 0.0 else 0.0, 2),
            "stale_rb_kick_ratio": round(float(stale_kick_ratio), 4),
            "slew_sat_pct": round((100.0 * slew_sat / slew_tot) if slew_tot > 0.0 else 0.0, 2),
            "rb_normal_mean_abs_a": round(float(norm_mean_a), 5),
            "rb_stale_mean_abs_a": round(float(stale_mean_a), 5),
        },
    }


def _assemble_wired_report(
    *,
    batch: ProcessBatch,
    batch_sha: str,
    steps: int,
    c_res: Mapping[str, Any],
    h_losses: Sequence[float],
    o_losses: Sequence[float],
    tau_ref: float,
    elapsed_s: float,
) -> dict[str, Any]:
    sc = score_per_unit_v2(c_res["losses"], h_losses, o_losses, tau_floor=tau_ref)
    strata_names = list(batch.meta.get("wiring_strata") or ["unknown"] * int(batch.n))
    strata_out: dict[str, dict[str, Any]] = {}
    for st_name in ("direct", "built_in_sp", "outer_pi_sp", "mixed"):
        idxs = [i for i, sn in enumerate(strata_names) if sn == st_name]
        if not idxs:
            continue
        strata_out[st_name] = {
            "n_units": len(idxs),
            "bench_score": round(float(np.mean([sc["per_unit_score"][i] for i in idxs])), 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if c_res["safe"][i] else 0.0 for i in idxs])), 2),
            "mean_loss": round(float(np.mean([c_res["losses"][i] for i in idxs])), 4),
            "hold_loss": round(float(np.mean([h_losses[i] for i in idxs])), 4),
            "oracle_loss": round(float(np.mean([o_losses[i] for i in idxs])), 4),
        }
    return {
        "track": "wired-cascade-12x5",
        "label": V2_TRACK_LABELS["wired-cascade-12x5"],
        "n_units": int(batch.n),
        "steps": int(steps),
        "units": "physical",
        "batch_sha256": batch_sha,
        "seed_range": [WIRED_V2_SEED_BASE, WIRED_V2_SEED_BASE + int(batch.n) - 1],
        "tau_floor": sc["tau_floor"],
        "bench_score": sc["bench_score"],
        "worst10": sc["worst10"],
        "worst_10pct_raw_recovery": sc["worst_10pct_raw_recovery"],
        "safe_pct": c_res["safe_pct"],
        "mean_loss": round(float(np.mean(c_res["losses"])), 6),
        "mean_raw_loss": round(float(np.mean(c_res["losses"])), 6),
        "physical_metrics": c_res["physical_metrics"],
        "strata": strata_out,
        "hold_losses": [round(x, 6) for x in h_losses],
        "oracle_losses": [round(x, 6) for x in o_losses],
        "per_unit_loss": [round(x, 6) for x in c_res["losses"]],
        "per_unit_score": sc["per_unit_score"],
        "per_unit_raw_score": sc["per_unit_raw_score"],
        "per_unit_safe": c_res["safe"],
        "elapsed_s": round(float(elapsed_s), 3),
    }


def evaluate_wired_cascade_12x5(
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"] = "public",
    n_units: int = WIRED_V2_N_UNITS,
    steps: int = WIRED_V2_STEPS,
    device: str = "cpu",
    refs_track: Optional[Mapping[str, Any]] = None,
    include_wiring_role: bool = False,
) -> dict[str, Any]:
    """Evaluate Track 2 (`wired-cascade-12x5`) with §3.8 physical behavior metrics."""
    t0 = time.perf_counter()
    if mode == "public" and isinstance(ctl, M6Policy):
        ctl = AIOM6PublicController(ctl.eval(), device=device, units="physical")
    ref_ver = str(refs_track.get("batch_digest_version", BENCH_V2_BATCH_DIGEST_V1)) if refs_track is not None else "v1"
    batch, batch_sha = build_wired_cascade_12x5_batch(
        n_units=int(n_units), steps=int(steps), device="cpu", digest_version=ref_ver
    )

    if refs_track is not None and int(steps) == WIRED_V2_STEPS and int(n_units) == WIRED_V2_N_UNITS:
        exp_sha = refs_track.get("batch_sha256")
        if exp_sha and exp_sha != batch_sha:
            raise ValueError(f"wired-cascade-12x5 batch_sha256 mismatch: built={batch_sha} vs refs={exp_sha}")
        h_losses = [float(x) for x in refs_track["hold_losses"]]
        o_losses = [float(x) for x in refs_track["oracle_losses"]]
        tau_ref = float(refs_track["tau_floor"])
        c_res = _rollout_wired_cascade_v2(
            batch, ctl, mode=mode, steps=int(steps), include_wiring_role=include_wiring_role
        )
    else:
        h_res = _rollout_wired_cascade_v2(batch, None, mode="hold", steps=int(steps))
        o_res = _rollout_wired_cascade_v2(batch, None, mode="oracle", steps=int(steps))
        h_losses = h_res["losses"]
        o_losses = _anchor_oracle_against_hold(h_losses, o_res["losses"])
        tau_ref = compute_tau_floor(h_losses, o_losses)
        if mode == "hold":
            c_res = h_res
        elif mode == "oracle":
            c_res = o_res
        else:
            c_res = _rollout_wired_cascade_v2(
                batch, ctl, mode=mode, steps=int(steps), include_wiring_role=include_wiring_role
            )

    return _assemble_wired_report(
        batch=batch,
        batch_sha=batch_sha,
        steps=int(steps),
        c_res=c_res,
        h_losses=h_losses,
        o_losses=o_losses,
        tau_ref=tau_ref,
        elapsed_s=time.perf_counter() - t0,
    )


# ==============================================================================
# Track 3: `scale-invariance-n48` (4 targets x 3 regimes {P, U1, U2} = 12 cases)
# ==============================================================================
@dataclass
class ScaleTargetBundleV2:
    target_names: tuple[str, ...]
    families: tuple[str, ...]
    b1: ProcessBatch
    b48: ProcessBatch


def _apply_regime_to_batch(batch: ProcessBatch, regime: Literal["P", "U1", "U2"]) -> tuple[ProcessBatch, bool]:
    """Return `(batch_for_regime, unpaired_flag)` for `{P, U1, U2}` without mutating `batch` or altering `seed`."""
    if regime == "P":
        return batch, False
    if regime == "U2":
        return batch, True
    b_u1 = copy.copy(batch)
    b_u1.c = dict(batch.c)
    b_u1.c["link"] = torch.zeros_like(batch.c["link"])
    return b_u1, False


def build_scale_invariance_n48_cases(
    *,
    n_targets: int = len(SCALE_V2_TARGETS),
    n_companions: int = SCALE_V2_N_COMPANIONS,
    steps: int = SCALE_V2_STEPS,
    device: str = "cpu",
) -> tuple[ScaleTargetBundleV2, str]:
    """Build batched `B=n_targets` bit-exact `N=1` and `N=1+n_companions` stitched bundles on CPU."""
    del device
    b1_parts: list[ProcessBatch] = []
    b48_parts: list[ProcessBatch] = []
    t_names: list[str] = []
    t_fams: list[str] = []

    for ti in range(int(n_targets)):
        t_name, fam = SCALE_V2_TARGETS[ti]
        t_sd = SCALE_V2_TARGET_SEED_BASE + ti
        c_sd = SCALE_V2_COMP_SEED_BASE + ti
        s_sd = SCALE_V2_STITCH_SEED_BASE + ti

        b0 = PR.build(
            1, seed=t_sd, dims=(1, 1, 1, 0), family=fam, device="cpu", nseg=3, permute_slots=False
        )
        pool = PR.build(
            int(n_companions),
            seed=c_sd,
            dims=(1, 1, 1, 0),
            mixture=_SEARCH_STITCH_LOOP_MIXTURE,
            device="cpu",
            nseg=3,
            permute_slots=False,
        )
        subs = [b0] + [pool.select_units([ci]) for ci in range(int(n_companions))]
        for sb in subs[1:]:
            sb.seg_k = b0.seg_k.clone()
            sb.k_first = b0.k_first.clone()
            sb.ramp = b0.ramp.clone()
            sb.tgt_ramp = b0.tgt_ramp.clone() if b0.tgt_ramp is not None else None
            sb.hold_k = b0.hold_k.clone()
            sb.settled_k = b0.settled_k.clone()

        b1_i = _stitch_linear_sub_batches([b0], seed=s_sd, quiet=False, total_h=int(steps), permute_slots=False)
        b48_i = _stitch_linear_sub_batches(subs, seed=s_sd, quiet=False, total_h=int(steps), permute_slots=True)
        b1_i.seed = s_sd
        b48_i.seed = s_sd
        b1_parts.append(b1_i)
        b48_parts.append(b48_i)
        t_names.append(t_name)
        t_fams.append(fam)

    b1_all = b1_parts[0] if len(b1_parts) == 1 else PR.concat_batches(b1_parts)
    b48_all = b48_parts[0] if len(b48_parts) == 1 else PR.concat_batches(b48_parts)
    digest = compute_track_batch_sha256([b1_all, b48_all], tag=f"scale-invariance-n{1 + int(n_companions)}-v2")
    return ScaleTargetBundleV2(tuple(t_names), tuple(t_fams), b1_all, b48_all), digest


@torch.no_grad()
def _rollout_scale_batch(
    batch: ProcessBatch,
    ctl: Any,
    *,
    regime: Literal["P", "U1", "U2"],
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    steps: int,
    units: Literal["physical", "normalized"] = "physical",
) -> dict[str, Any]:
    """Run batched `B=n_targets` `N=1` or `N=48` episodes and extract exact canonical Loop 0 loss, action trace & safety."""
    b_reg, unp = _apply_regime_to_batch(batch, regime)
    dev = b_reg.device
    B, ncv, nmv = int(b_reg.n), int(b_reg.ncv), int(b_reg.nmv)
    st = reset(b_reg, calm=False)
    za = torch.zeros((B, nmv), dtype=b_reg.dtype, device=dev)

    oracle: Optional[AdaptiveCausalOracleM2] = None
    smpc: Optional[StaticMPC] = None
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(horizon=80, replan_every=2, fast_linear_kernels=True)
        oracle.reset(b_reg)
    elif mode == "static_mpc":
        smpc = StaticMPC.from_batch(
            b_reg, horizon=60, auto_horizon=True, steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx"
        )
        smpc.reset(b_reg.public_spec(units=units, unpaired=False))
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in Bench v2")
        ctl.reset(b_reg.public_spec(units=units, unpaired=unp))

    trip_lo = b_reg.c.get("trip_lo")
    trip_hi = b_reg.c.get("trip_hi")
    loop_unsafe = torch.zeros((B, ncv), dtype=torch.bool, device=dev)
    stopped = (st.fail | st.tripped).clone()
    loop0_losses = torch.zeros((int(steps), B), dtype=torch.float64, device=dev)
    a0_trace = torch.zeros((int(steps), B), dtype=torch.float64, device=dev)

    for k in range(int(steps)):
        alive_pre = ~stopped
        bad_action = torch.zeros(B, dtype=torch.bool, device=dev)
        bad_act_ch = torch.zeros((B, nmv), dtype=torch.bool, device=dev)
        if mode == "hold":
            act = za
        elif mode == "oracle":
            assert oracle is not None
            obs_o = observe(b_reg, st, k, units=units, unpaired=False)
            act = _oracle_action_pub(oracle, b_reg, st, obs_o, k) * alive_pre[:, None].to(b_reg.dtype)
        elif mode == "static_mpc":
            assert smpc is not None
            obs_s = observe(b_reg, st, k, units=units, unpaired=False)
            raw_a = smpc.act(obs_s)
            act, bad_action, bad_act_pub = _prepare_public_action(raw_a, B, nmv, dev, b_reg.dtype, alive_pre)
            bad_act_ch = unpermute_action(bad_act_pub, b_reg.mv_perm) if b_reg.mv_perm is not None else bad_act_pub
        else:
            obs_p = observe(b_reg, st, k, units=units, unpaired=unp)
            raw_a = ctl.act(obs_p)
            act, bad_action, bad_act_pub = _prepare_public_action(raw_a, B, nmv, dev, b_reg.dtype, alive_pre)
            bad_act_ch = unpermute_action(bad_act_pub, b_reg.mv_perm) if b_reg.mv_perm is not None else bad_act_pub

        a_canon = unpermute_action(act, b_reg.mv_perm) if b_reg.mv_perm is not None else act
        a0_trace[k] = a_canon[:, 0].to(torch.float64)

        st, out = step(b_reg, st, act, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad_ch = (~torch.isfinite(st.yt)) | bad_act_ch
        if trip_lo is not None and trip_hi is not None:
            bad_ch = bad_ch | (st.yt < trip_lo) | (st.yt > trip_hi)
        loop_unsafe = loop_unsafe | bad_ch

        unit_bad = bad_action | out.fail | out.trip | (~torch.isfinite(out.loss))
        for bi in range(B):
            if bool(unit_bad[bi].item()) and not bool(loop_unsafe[bi].any().item()):
                loop_unsafe[bi, :] = True
        stopped = stopped | unit_bad

        rst0 = b_reg.c["rst"][:, 0] > 0
        hd0 = HUBER + torch.where(rst0, torch.zeros_like(out.alo[:, 0]), torch.maximum(-out.alo[:, 0], out.ahi[:, 0]))
        cvw0 = b_reg.task(b_reg.seg_at(k), k)["cvw"][:, 0]
        mv0 = (st.u[:, 0] - st.prev_u[:, 0]) / b_reg.c["slew"][:, 0].clamp_min(1e-12) * b_reg.c["mvm"][:, 0]
        rl0 = (cvw0 * huber(out.erc[:, 0], hd0) + 10.0 * huber(out.viol[:, 0]) + 0.001 * (mv0 * mv0)).to(torch.float64)
        rl0 = rl0.nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, float(L_FAIL))
        loop0_losses[k] = torch.where(stopped, torch.full_like(rl0, float(L_FAIL)), rl0)

    kf_b = b_reg.k_first.to(device=dev, dtype=torch.long)
    out_losses: list[float] = []
    out_all_safe: list[bool] = []
    out_l0_safe: list[bool] = []
    out_comp_safe: list[float] = []
    for bi in range(B):
        kf = max(0, min(int(kf_b[bi].item()), int(steps) - 1))
        out_losses.append(float(loop0_losses[kf:, bi].mean().item()))
        u_safe = not bool(stopped[bi].item())
        out_all_safe.append(u_safe)
        out_l0_safe.append(u_safe and (not bool(loop_unsafe[bi, 0].item())))
        c_frac = float((~loop_unsafe[bi, 1:]).to(torch.float64).mean().item()) if ncv > 1 else 1.0
        out_comp_safe.append(100.0 * c_frac)

    return {
        "loop0_losses": out_losses,
        "all_safe": out_all_safe,
        "loop0_safe": out_l0_safe,
        "comp_safe_pct": out_comp_safe,
        "a0_traces": a0_trace.detach().cpu(),  # (steps, B)
    }


def _wave_similarity(a48: torch.Tensor, a1: torch.Tensor) -> tuple[float, float]:
    m1 = float(a1.abs().mean().item())
    m48 = float(a48.abs().mean().item())
    n1 = float(a1.norm().item())
    n48 = float(a48.norm().item())
    if m1 < 1e-9 and m48 < 1e-9:
        return 0.0, 1.0
    amp_ratio = m48 / max(m1, 1e-9)
    cos_val = 0.0 if (n1 < 1e-9 or n48 < 1e-9) else float(torch.dot(a48, a1).item() / (n48 * n1))
    return amp_ratio, cos_val


def _assemble_scale_report(
    *,
    bundle: ScaleTargetBundleV2,
    batch_sha: str,
    n_companions: int,
    steps: int,
    target_hold_n1: Sequence[float],
    target_oracle_n1: Sequence[float],
    tau_ref_n1: float,
    target_hold_n48: Sequence[float],
    target_oracle_n48: Sequence[float],
    tau_ref_n48: float,
    reg_results: Mapping[str, Optional[tuple[dict[str, Any], dict[str, Any]]]],
    elapsed_s: float,
) -> dict[str, Any]:
    nt = len(bundle.target_names)
    hold_12 = [float(target_hold_n48[ti]) for _ in SCALE_V2_REGIMES for ti in range(nt)]
    oracle_12 = [float(target_oracle_n48[ti]) for _ in SCALE_V2_REGIMES for ti in range(nt)]

    regimes_out: dict[str, dict[str, Any]] = {}
    case_losses_48: list[Optional[float]] = []
    case_losses_48_raw: list[Optional[float]] = []
    case_scores_48: list[Optional[float]] = []
    case_raw_scores_48: list[Optional[float]] = []
    case_deltas: list[Optional[float]] = []
    case_amps: list[Optional[float]] = []
    case_cos: list[Optional[float]] = []
    case_all_safe: list[Optional[bool]] = []
    case_loop0_safe: list[Optional[bool]] = []
    case_comp_safe: list[Optional[float]] = []

    for reg in SCALE_V2_REGIMES:
        pair = reg_results.get(reg)
        if pair is None:
            regimes_out[reg] = {
                "n_targets": nt,
                "score_n1": None,
                "score_n48": None,
                "delta_1_to_48": None,
                "safe_pct": None,
                "loop0_safe_pct": None,
                "companions_safe_pct": None,
                "amp_ratio_48_vs_1": None,
                "cos_a0": None,
                "note": f"Regime {reg} hides pairing/sign (Static-model MPC requires known plant model).",
            }
            for _ in range(nt):
                case_losses_48.append(None)
                case_losses_48_raw.append(None)
                case_scores_48.append(None)
                case_raw_scores_48.append(None)
                case_deltas.append(None)
                case_amps.append(None)
                case_cos.append(None)
                case_all_safe.append(None)
                case_loop0_safe.append(None)
                case_comp_safe.append(None)
            continue

        r1, r48 = pair
        sc1 = score_per_unit_v2(r1["loop0_losses"], target_hold_n1, target_oracle_n1, tau_floor=tau_ref_n1)
        sc48 = score_per_unit_v2(r48["loop0_losses"], target_hold_n48, target_oracle_n48, tau_floor=tau_ref_n48)
        amps_r: list[float] = []
        cos_r: list[float] = []
        for ti in range(nt):
            ar, cv = _wave_similarity(r48["a0_traces"][:, ti], r1["a0_traces"][:, ti])
            amps_r.append(ar)
            cos_r.append(cv)
        deltas_r = [float(s48) - float(s1) for s48, s1 in zip(sc48["per_unit_score"], sc1["per_unit_score"])]

        regimes_out[reg] = {
            "n_targets": nt,
            "score_n1": sc1["bench_score"],
            "score_n48": sc48["bench_score"],
            "delta_1_to_48": round(float(sc48["bench_score"] - sc1["bench_score"]), 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in r48["all_safe"]])), 2),
            "loop0_safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in r48["loop0_safe"]])), 2),
            "companions_safe_pct": round(float(np.mean(r48["comp_safe_pct"])), 2),
            "amp_ratio_48_vs_1": round(float(np.mean(amps_r)), 4),
            "cos_a0": round(float(np.mean(cos_r)), 4),
            "per_target_loss_n1": [round(x, 6) for x in r1["loop0_losses"]],
            "per_target_loss_n48": [round(x, 6) for x in r48["loop0_losses"]],
            "per_target_score_n1": sc1["per_unit_score"],
            "per_target_score_n48": sc48["per_unit_score"],
        }
        for ti in range(nt):
            case_losses_48.append(round(r48["loop0_losses"][ti], 6))
            case_losses_48_raw.append(float(r48["loop0_losses"][ti]))
            case_scores_48.append(sc48["per_unit_score"][ti])
            case_raw_scores_48.append(sc48["per_unit_raw_score"][ti])
            case_deltas.append(round(deltas_r[ti], 4))
            case_amps.append(round(amps_r[ti], 4))
            case_cos.append(round(cos_r[ti], 4))
            case_all_safe.append(bool(r48["all_safe"][ti]))
            case_loop0_safe.append(bool(r48["loop0_safe"][ti]))
            case_comp_safe.append(round(float(r48["comp_safe_pct"][ti]), 2))

    all_present = all(x is not None for x in case_losses_48_raw)
    if all_present:
        sc_all = score_per_unit_v2([float(x) for x in case_losses_48_raw], hold_12, oracle_12, tau_floor=tau_ref_n48)
        bench_score: Optional[float] = sc_all["bench_score"]
        worst10: Optional[float] = sc_all["worst10"]
        worst_10pct_raw_sc: Optional[float] = sc_all["worst_10pct_raw_recovery"]
        safe_pct: Optional[float] = round(100.0 * float(np.mean([1.0 if s else 0.0 for s in case_all_safe])), 2)
        loop0_safe_pct: Optional[float] = round(100.0 * float(np.mean([1.0 if s else 0.0 for s in case_loop0_safe])), 2)
        comp_safe_pct: Optional[float] = round(float(np.mean([float(x) for x in case_comp_safe])), 2)
        mean_loss: Optional[float] = round(float(np.mean([float(x) for x in case_losses_48_raw])), 6)
        delta_all: Optional[float] = round(float(np.mean([float(x) for x in case_deltas])), 4)
        amp_all: Optional[float] = round(float(np.mean([float(x) for x in case_amps])), 4)
        cos_all: Optional[float] = round(float(np.mean([float(x) for x in case_cos])), 4)
    else:
        bench_score = worst10 = worst_10pct_raw_sc = safe_pct = loop0_safe_pct = comp_safe_pct = mean_loss = None
        delta_all = amp_all = cos_all = None

    return {
        "track": "scale-invariance-n48",
        "label": V2_TRACK_LABELS["scale-invariance-n48"],
        "n_cases": nt * len(SCALE_V2_REGIMES),
        "n_targets": nt,
        "n_companions": int(n_companions),
        "n_loops_total": 1 + int(n_companions),
        "steps": int(steps),
        "units": "physical",
        "batch_sha256": batch_sha,
        "seed_range": [SCALE_V2_TARGET_SEED_BASE, SCALE_V2_STITCH_SEED_BASE + nt - 1],
        "tau_floor": round(float(tau_ref_n48), 6),
        "tau_floor_n1": round(float(tau_ref_n1), 6),
        "bench_score": bench_score,
        "worst10": worst10,
        "worst_10pct_raw_recovery": worst_10pct_raw_sc,
        "safe_pct": safe_pct,
        "loop0_safe_pct": loop0_safe_pct,
        "companions_safe_pct": comp_safe_pct,
        "mean_loss": mean_loss,
        "mean_raw_loss": mean_loss,
        "physical_metrics": {
            "delta_1_to_48": delta_all,
            "amp_ratio_48_vs_1": amp_all,
            "cos_a0": cos_all,
        },
        "paired_P_subset": {
            "n_cases": nt,
            "bench_score": regimes_out["P"]["score_n48"],
            "score_n1": regimes_out["P"]["score_n1"],
            "delta_1_to_48": regimes_out["P"]["delta_1_to_48"],
            "safe_pct": regimes_out["P"]["safe_pct"],
            "loop0_safe_pct": regimes_out["P"]["loop0_safe_pct"],
            "companions_safe_pct": regimes_out["P"]["companions_safe_pct"],
            "amp_ratio_48_vs_1": regimes_out["P"]["amp_ratio_48_vs_1"],
            "cos_a0": regimes_out["P"]["cos_a0"],
        },
        "regimes": regimes_out,
        "target_hold_losses_n1": [round(float(x), 6) for x in target_hold_n1],
        "target_oracle_losses_n1": [round(float(x), 6) for x in target_oracle_n1],
        "target_hold_losses": [round(float(x), 6) for x in target_hold_n48],
        "target_oracle_losses": [round(float(x), 6) for x in target_oracle_n48],
        "hold_losses": [round(x, 6) for x in hold_12],
        "oracle_losses": [round(x, 6) for x in oracle_12],
        "per_unit_loss": case_losses_48,
        "per_unit_score": case_scores_48,
        "per_unit_raw_score": case_raw_scores_48,
        "per_unit_safe": case_all_safe,
        "elapsed_s": round(float(elapsed_s), 3),
    }


def _run_scale_regimes(
    bundle: ScaleTargetBundleV2,
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    steps: int,
) -> dict[str, Optional[tuple[dict[str, Any], dict[str, Any]]]]:
    out: dict[str, Optional[tuple[dict[str, Any], dict[str, Any]]]] = {}
    if mode in ("hold", "oracle"):
        r1 = _rollout_scale_batch(bundle.b1, ctl, regime="P", mode=mode, steps=int(steps))
        r48 = _rollout_scale_batch(bundle.b48, ctl, regime="P", mode=mode, steps=int(steps))
        for reg in SCALE_V2_REGIMES:
            out[reg] = (r1, r48)
        return out
    for reg in SCALE_V2_REGIMES:
        if mode == "static_mpc" and reg in ("U1", "U2"):
            out[reg] = None
            continue
        r1 = _rollout_scale_batch(bundle.b1, ctl, regime=reg, mode=mode, steps=int(steps))
        r48 = _rollout_scale_batch(bundle.b48, ctl, regime=reg, mode=mode, steps=int(steps))
        out[reg] = (r1, r48)
    return out


def evaluate_scale_invariance_n48(
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"] = "public",
    n_targets: int = len(SCALE_V2_TARGETS),
    n_companions: int = SCALE_V2_N_COMPANIONS,
    steps: int = SCALE_V2_STEPS,
    device: str = "cpu",
    refs_track: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate Track 3 (`scale-invariance-n48`) across 4 targets x 3 regimes `{P, U1, U2}` = 12 cases."""
    t0 = time.perf_counter()
    if mode == "public" and isinstance(ctl, M6Policy):
        ctl = AIOM6PublicController(ctl.eval(), device=device, units="physical")
    bundle, batch_sha = build_scale_invariance_n48_cases(
        n_targets=int(n_targets), n_companions=int(n_companions), steps=int(steps), device="cpu"
    )

    is_default = (
        int(n_targets) == len(SCALE_V2_TARGETS)
        and int(n_companions) == SCALE_V2_N_COMPANIONS
        and int(steps) == SCALE_V2_STEPS
    )
    if refs_track is not None and is_default:
        exp_sha = refs_track.get("batch_sha256")
        if exp_sha and exp_sha != batch_sha:
            raise ValueError(f"scale-invariance-n48 batch_sha256 mismatch: built={batch_sha} vs refs={exp_sha}")
        target_hold_n48 = [float(x) for x in refs_track["target_hold_losses"]]
        target_oracle_n48 = [float(x) for x in refs_track["target_oracle_losses"]]
        tau_ref_n48 = float(refs_track["tau_floor"])
        target_hold_n1 = [float(x) for x in refs_track.get("target_hold_losses_n1", target_hold_n48)]
        target_oracle_n1 = [float(x) for x in refs_track.get("target_oracle_losses_n1", target_oracle_n48)]
        tau_ref_n1 = float(refs_track.get("tau_floor_n1", tau_ref_n48))
        reg_res = _run_scale_regimes(bundle, ctl, mode=mode, steps=int(steps))
    else:
        h1 = _rollout_scale_batch(bundle.b1, None, regime="P", mode="hold", steps=int(steps))
        h48 = _rollout_scale_batch(bundle.b48, None, regime="P", mode="hold", steps=int(steps))
        o1 = _rollout_scale_batch(bundle.b1, None, regime="P", mode="oracle", steps=int(steps))
        o48 = _rollout_scale_batch(bundle.b48, None, regime="P", mode="oracle", steps=int(steps))
        target_hold_n1 = list(h1["loop0_losses"])
        target_oracle_n1 = _anchor_oracle_against_hold(target_hold_n1, o1["loop0_losses"])
        tau_ref_n1 = compute_tau_floor(target_hold_n1, target_oracle_n1)
        target_hold_n48 = list(h48["loop0_losses"])
        target_oracle_n48 = _anchor_oracle_against_hold(target_hold_n48, o48["loop0_losses"])
        tau_ref_n48 = compute_tau_floor(target_hold_n48, target_oracle_n48)
        if mode == "hold":
            reg_res = {reg: (h1, h48) for reg in SCALE_V2_REGIMES}
        elif mode == "oracle":
            reg_res = {reg: (o1, o48) for reg in SCALE_V2_REGIMES}
        else:
            reg_res = _run_scale_regimes(bundle, ctl, mode=mode, steps=int(steps))

    return _assemble_scale_report(
        bundle=bundle,
        batch_sha=batch_sha,
        n_companions=int(n_companions),
        steps=int(steps),
        target_hold_n1=target_hold_n1,
        target_oracle_n1=target_oracle_n1,
        tau_ref_n1=tau_ref_n1,
        target_hold_n48=target_hold_n48,
        target_oracle_n48=target_oracle_n48,
        tau_ref_n48=tau_ref_n48,
        reg_results=reg_res,
        elapsed_s=time.perf_counter() - t0,
    )


# ==============================================================================
# Track 4: `invariance-adaptation` (20 locked eval cases: Probe A 12 + Probe B 8)
# ==============================================================================
def _set_packed_field(
    flat: torch.Tensor,
    lay: Mapping[str, tuple[int, int, tuple[int, ...]]],
    key: str,
    val: torch.Tensor,
) -> None:
    a, b, shp = lay[key]
    v_exp = val[:, None].expand(flat.shape[0], flat.shape[1], *shp) if val.ndim == len(shp) + 1 else val
    flat[:, :, a:b] = v_exp.to(device=flat.device, dtype=flat.dtype).reshape(flat.shape[0], flat.shape[1], b - a)


def _clone_batch(batch: ProcessBatch) -> ProcessBatch:
    return batch.select_units(torch.arange(batch.n, device=batch.device, dtype=torch.long))


def _ensure_open_box_and_live_readback(
    batch: ProcessBatch,
    *,
    pre_steps: int,
    max_slew_mult: float = 5.0,
) -> ProcessBatch:
    b = _clone_batch(batch)
    dev = b.device
    n, nmv = b.n, b.nmv
    t0 = b.task(torch.zeros(n, dtype=torch.long, device=dev))
    width = (t0["uhi"] - t0["ulo"]).clamp_min(1e-3)
    slew_cap = (width / max(float(max_slew_mult) * 1.05, 1.0)).clamp_min(1e-4)
    b.c["slew"] = torch.minimum(b.c["slew"], slew_cap)
    b.c["rb_mode"] = torch.zeros((n, nmv), device=dev, dtype=torch.long)
    b.c["rb_delay"] = torch.ones((n, nmv), device=dev, dtype=torch.long)

    if b.nseg >= 2:
        b.seg_k[:, 0] = 0
        b.seg_k[:, 1] = int(pre_steps)
        if b.nseg > 2:
            b.seg_k[:, 2:] = max(int(pre_steps) + 10_000, 10_000)
        b.ramp[:, :] = 1
        if b.tgt_ramp is not None:
            b.tgt_ramp[:, :] = 1
        b.P[:, 1:, :] = b.P[:, :1, :]
        st0 = reset(b, calm=True)
        yt0 = st0.yt.clone()
        a_t, b_t, shp_t = b.tlay["tgt"]
        a_r, b_r, _ = b.tlay["rtgt"]
        tgt1 = b.T[:, 1, a_t:b_t].reshape(n, *shp_t).clone()
        trk = b.c["trk"] > 0.5
        scale1 = b.task(torch.ones(n, dtype=torch.long, device=dev))["scale"].clamp_min(1e-4)
        small_step = trk & ((tgt1 - yt0).abs() < 1.0 * scale1)
        step_dir = torch.where(yt0 > 0.55, -torch.ones_like(yt0), torch.ones_like(yt0))
        tgt1 = torch.where(small_step, (yt0 + 1.5 * scale1 * step_dir).clamp(0.05, 0.95), tgt1)
        b.T[:, 0, a_t:b_t] = yt0.reshape(n, b_t - a_t)
        b.T[:, 0, a_r:b_r] = yt0.reshape(n, b_r - a_r)
        b.T[:, 1, a_t:b_t] = tgt1.reshape(n, b_t - a_t)
        b.T[:, 1, a_r:b_r] = tgt1.reshape(n, b_r - a_r)
    b.k_first = torch.full((n,), int(pre_steps), device=dev, dtype=torch.long)
    return b


def _make_balanced_doublet_prehistory(
    batch: ProcessBatch,
    *,
    pre_steps: int,
    amp: float = 0.55,
    pulse_ticks: int = 4,
) -> torch.Tensor:
    n, nmv = int(batch.n), int(batch.nmv)
    dev, dt = batch.device, batch.dtype
    ps = max(0, int(pre_steps))
    out = torch.zeros((ps, n, nmv), device=dev, dtype=dt)
    if ps < 4:
        return out
    L = max(1, min(int(pulse_ticks), ps // 4))
    avail = max(2 * L, ps // 2)
    stride = max(1, min(L, max(1, (avail - 2 * L) // max(nmv, 1))))
    for j in range(nmv):
        t0 = min(j * stride, max(0, ps - 2 * L - 4))
        t1 = min(t0 + L, ps)
        t2 = min(t1 + L, ps)
        if (t2 - t1) == (t1 - t0) and (t1 - t0) > 0:
            out[t0:t1, :, j] = float(amp)
            out[t1:t2, :, j] = -float(amp)
    return out


def _build_probe_b_pair_v2(
    kind: Literal["real_slower_valve", "real_inner_lag"],
    unit_idx: int,
    seed: int,
    *,
    pre_steps: int,
    steps: int,
) -> tuple[ProcessBatch, ProcessBatch]:
    fam = INV_ADAPT_V2_FAMILIES[int(unit_idx) % len(INV_ADAPT_V2_FAMILIES)]
    raw = PR.build(
        1, seed=int(seed), dims=(6, 3, 1, 1), family=fam, device="cpu", nseg=2, faults=0.0, permute_slots=True
    )
    base = _ensure_open_box_and_live_readback(raw, pre_steps=pre_steps, max_slew_mult=2.0)
    dev, dt = base.device, base.dtype
    n, ncv, nmv = int(base.n), int(base.ncv), int(base.nmv)
    nom = _clone_batch(base)
    chg = _clone_batch(base)

    if kind == "real_slower_valve":
        nom.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 1.0), device=dev, dtype=dt)
        _set_packed_field(nom.P, nom.lay, "fs", torch.zeros((n, nmv), device=dev, dtype=dt))
        _set_packed_field(nom.P, nom.lay, "fd", torch.zeros((n, nmv), device=dev, dtype=dt))
        nom.faults = None

        chg.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 3.0), device=dev, dtype=dt)
        _set_packed_field(chg.P, chg.lay, "fs", torch.zeros((n, nmv), device=dev, dtype=dt))
        _set_packed_field(chg.P, chg.lay, "fd", torch.zeros((n, nmv), device=dev, dtype=dt))
        chg.faults = FaultSpec(
            active=torch.ones((n, 1), device=dev, dtype=torch.bool),
            kind=torch.full((n, 1), int(FAULT_SLEW_DEGRADE), device=dev, dtype=torch.long),
            row_mask=torch.zeros((n, 1, ncv), device=dev, dtype=torch.bool),
            mv_mask=torch.ones((n, 1, nmv), device=dev, dtype=torch.bool),
            k0=torch.zeros((n, 1), device=dev, dtype=torch.long),
            dur=torch.full((n, 1), int(pre_steps + steps + 16), device=dev, dtype=torch.long),
            param=torch.full((n, 1), 1.0 / 3.0, device=dev, dtype=dt),
            flagged=torch.zeros((n, 1), device=dev, dtype=torch.bool),
        )
    else:
        slew_base = base.c["slew"].to(device=dev, dtype=dt)
        nom.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 0.6), device=dev, dtype=dt)
        _set_packed_field(nom.P, nom.lay, "fs", 0.05 * slew_base)
        _set_packed_field(nom.P, nom.lay, "fd", 0.025 * slew_base)
        nom.faults = None

        chg.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 1.8), device=dev, dtype=dt)
        _set_packed_field(chg.P, chg.lay, "fs", 0.15 * slew_base)
        _set_packed_field(chg.P, chg.lay, "fd", 0.075 * slew_base)
        chg.faults = None
    return nom, chg


def build_invariance_adaptation_cases(
    *,
    n_units: int = INV_ADAPT_V2_N_UNITS,
    pre_steps: int = INV_ADAPT_V2_PRE_STEPS,
    steps: int = INV_ADAPT_V2_STEPS,
    device: str = "cpu",
) -> tuple[ProcessBatch, dict[str, tuple[ProcessBatch, ProcessBatch]], str]:
    """Build batched `B=n_units` Probe A batch and Probe B `(nom_batch, chg_batch)` pairs on CPU."""
    del device
    pa_list: list[ProcessBatch] = []
    for ui in range(int(n_units)):
        sd = INV_ADAPT_V2_PROBE_A_SEED_BASE + ui
        fam = INV_ADAPT_V2_FAMILIES[ui % len(INV_ADAPT_V2_FAMILIES)]
        raw = PR.build(
            1, seed=sd, dims=(6, 3, 1, 1), family=fam, device="cpu", nseg=2, faults=0.0, permute_slots=True
        )
        pa_list.append(_ensure_open_box_and_live_readback(raw, pre_steps=int(pre_steps), max_slew_mult=5.0))
    pa_batch = pa_list[0] if len(pa_list) == 1 else PR.concat_batches(pa_list)

    pb_batches: dict[str, tuple[ProcessBatch, ProcessBatch]] = {}
    all_batches: list[ProcessBatch] = [pa_batch]
    for ki, pkind in enumerate(INV_ADAPT_V2_PROBE_B_KINDS):
        sb = INV_ADAPT_V2_PROBE_B_VALVE_SEED_BASE if ki == 0 else INV_ADAPT_V2_PROBE_B_LAG_SEED_BASE
        noms: list[ProcessBatch] = []
        chgs: list[ProcessBatch] = []
        for ui in range(int(n_units)):
            nb, cb = _build_probe_b_pair_v2(pkind, ui, sb + ui, pre_steps=int(pre_steps), steps=int(steps))
            noms.append(nb)
            chgs.append(cb)
        nb_all = noms[0] if len(noms) == 1 else PR.concat_batches(noms)
        cb_all = chgs[0] if len(chgs) == 1 else PR.concat_batches(chgs)
        pb_batches[pkind] = (nb_all, cb_all)
        all_batches.extend([nb_all, cb_all])

    digest = compute_track_batch_sha256(all_batches, tag="invariance-adaptation-v2")
    return pa_batch, pb_batches, digest


def _transform_probe_a_obs_v2(
    obs: Mapping[str, Any],
    var: ProbeAVariantV2,
    gauge: Optional[GaugeAugBatch],
) -> Mapping[str, Any]:
    if var.kind == "baseline":
        return obs
    if var.kind == "unit_affine":
        return apply_affine_unit_transform(
            obs,
            cv_scale=var.cv_scale,
            cv_offset=var.cv_offset,
            mv_scale=var.mv_scale,
            mv_offset=var.mv_offset,
        )
    return apply_gauge_to_obs(obs, gauge)


@torch.no_grad()
def _rollout_inv_adapt_batch(
    batch: ProcessBatch,
    ctl: Any,
    *,
    pre_actions_sim: torch.Tensor,
    steps: int,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    variant: ProbeAVariantV2 = INV_ADAPT_V2_PROBE_A_BASELINE,
    oracle_fast_linear: bool = True,
    static_mpc_commission_batch: Optional[ProcessBatch] = None,
) -> dict[str, Any]:
    dev, dt = batch.device, batch.dtype
    B, ncv, nmv = int(batch.n), int(batch.ncv), int(batch.nmv)
    pre_steps = int(pre_actions_sim.shape[0])
    st = reset(batch, calm=True)
    za = torch.zeros((B, nmv), device=dev, dtype=dt)

    gauge: Optional[GaugeAugBatch] = (
        make_constant_gauge(B, ncv, nmv, k_band=variant.k_band, k_slew=variant.k_slew, device=dev)
        if variant.kind in ("display_span_4x", "slew_nom_5x")
        else None
    )

    obs_ref = observe(batch, st, 0, units="physical", unpaired=False)
    s_true_pub = obs_ref["mv_slew_nom"].to(device=dev, dtype=torch.float64)

    oracle: Optional[AdaptiveCausalOracleM2] = None
    smpc: Optional[StaticMPC] = None
    has_ext_hook = False
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(
            horizon=64, replan_every=2, fast_linear_kernels=bool(oracle_fast_linear)
        )
        oracle.reset(batch)
    elif mode == "static_mpc":
        comm_b = static_mpc_commission_batch if static_mpc_commission_batch is not None else batch
        smpc = StaticMPC.from_batch(
            comm_b, horizon=60, auto_horizon=True, steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx"
        )
        smpc.reset(batch.public_spec(units="physical", unpaired=False))
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in Bench v2")
        ctl.reset(batch.public_spec(units="physical", unpaired=False))
        has_ext_hook = callable(getattr(ctl, "observe_external_step", None))

    for k in range(pre_steps):
        obs_k = observe(batch, st, k, units="physical", unpaired=False)
        a_pre_sim = pre_actions_sim[k].to(device=dev, dtype=dt)
        if mode == "public":
            obs_k_ctl = _transform_probe_a_obs_v2(obs_k, variant, gauge)
            a_pre_ctl = sim_action_to_gauge(a_pre_sim, gauge)
            if has_ext_hook:
                ctl.observe_external_step(obs_k_ctl, a_pre_ctl)
            else:
                _ = ctl.act(obs_k_ctl)
        elif mode == "static_mpc":
            assert smpc is not None
            obs_k_ctl = _transform_probe_a_obs_v2(obs_k, variant, gauge)
            _ = smpc.act(obs_k_ctl)
        elif mode == "oracle" and oracle is not None and k == 0:
            oracle.ensure_linearized(batch, st, k)
        st, _ = step(batch, st, a_pre_sim, k, guard_mode="adaptive", calm=True, unpermute=True)

    eff_loss = torch.zeros((int(steps), B), dtype=torch.float64, device=dev)
    du_phys_cmd = torch.zeros((int(steps), B, nmv), dtype=torch.float64, device=dev)
    stopped = (st.fail | st.tripped).clone()

    for ti in range(int(steps)):
        alive_pre = ~stopped
        bad_action = torch.zeros(B, dtype=torch.bool, device=dev)
        k = pre_steps + ti
        obs_k = observe(batch, st, k, units="physical", unpaired=False)
        if mode == "hold":
            a_sim = za
        elif mode == "oracle":
            assert oracle is not None
            a_sim = _oracle_action_pub(oracle, batch, st, obs_k, k) * alive_pre[:, None].to(dt)
        elif mode == "static_mpc":
            assert smpc is not None
            obs_k_ctl = _transform_probe_a_obs_v2(obs_k, variant, gauge)
            raw_a = smpc.act(obs_k_ctl)
            a_ctl, bad_action, _ = _prepare_public_action(raw_a, B, nmv, dev, dt, alive_pre)
            a_sim = gauge_action_to_sim(a_ctl, gauge).to(device=dev, dtype=dt)
        else:
            obs_k_ctl = _transform_probe_a_obs_v2(obs_k, variant, gauge)
            raw_a = ctl.act(obs_k_ctl)
            a_ctl, bad_action, _ = _prepare_public_action(raw_a, B, nmv, dev, dt, alive_pre)
            a_sim = gauge_action_to_sim(a_ctl, gauge).to(device=dev, dtype=dt)

        du_phys_cmd[ti] = a_sim.to(torch.float64) * s_true_pub
        st, out = step(batch, st, a_sim, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad = bad_action | out.fail | out.trip | (~torch.isfinite(out.loss))
        stopped = stopped | bad
        lk = out.loss.to(torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss[ti] = torch.where(stopped, torch.full_like(lk, float(L_FAIL)), lk)

    return {
        "losses": [float(eff_loss[:, bi].mean().item()) for bi in range(B)],
        "safes": [bool((~stopped[bi]).item()) for bi in range(B)],
        "du_phys": du_phys_cmd.detach().cpu(),  # (steps, B, nmv)
        "s_true": s_true_pub.detach().cpu(),    # (B, nmv)
    }


def _relative_du_diff_pct(du_var: torch.Tensor, du_base: torch.Tensor, s_true: torch.Tensor) -> float:
    diff = float((du_var - du_base).abs().mean().item())
    base_mag = float(du_base.abs().mean().item())
    if diff <= 1e-12 and base_mag <= 1e-12:
        return 0.0
    if base_mag > 1e-9:
        return 100.0 * diff / base_mag
    return 100.0 * diff / max(float(s_true.mean().item()), 1e-9)


def _assemble_inv_adapt_report(
    *,
    n_units: int,
    pre_steps: int,
    steps: int,
    batch_sha: str,
    pa_base: Mapping[str, Any],
    pa_vars: Mapping[str, Mapping[str, Any]],
    pb_nom: Mapping[str, Mapping[str, Any]],
    pb_chg: Mapping[str, Mapping[str, Any]],
    pb_ora_dc: Mapping[str, torch.Tensor],
    hold_20: Sequence[float],
    oracle_20: Sequence[float],
    tau_ref: float,
    elapsed_s: float,
    include_ora_dc: bool,
) -> dict[str, Any]:
    nu = int(n_units)
    adapt_win = min(32, int(steps))
    pa_hold_n = list(hold_20[:nu])
    pa_ora_n = list(oracle_20[:nu])

    ctl_20_losses: list[float] = []
    ctl_20_safes: list[bool] = []
    for var in INV_ADAPT_V2_PROBE_A_STRESS:
        ctl_20_losses.extend(pa_vars[var.name]["losses"])
        ctl_20_safes.extend(pa_vars[var.name]["safes"])
    for pkind in INV_ADAPT_V2_PROBE_B_KINDS:
        ctl_20_losses.extend(pb_chg[pkind]["losses"])
        ctl_20_safes.extend(pb_chg[pkind]["safes"])

    sc_20 = score_per_unit_v2(ctl_20_losses, hold_20, oracle_20, tau_floor=tau_ref)
    sc_base = score_per_unit_v2(pa_base["losses"], pa_hold_n, pa_ora_n, tau_floor=tau_ref)
    base_mean_sc = float(sc_base["bench_score"])

    inv_rel_du_by_var: dict[str, float] = {}
    probe_a_out: dict[str, dict[str, Any]] = {
        "baseline": {
            "bench_score": base_mean_sc,
            "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in pa_base["safes"]])), 2),
            "mean_loss": round(float(np.mean(pa_base["losses"])), 4),
            "score_drift": 0.0,
            "du_phys_rel_diff_pct": 0.0,
        }
    }
    for vi, var in enumerate(INV_ADAPT_V2_PROBE_A_STRESS):
        sl = slice(vi * nu, (vi + 1) * nu)
        v_mean_sc = float(np.mean(sc_20["per_unit_score"][sl]))
        vr = pa_vars[var.name]
        du_diffs = [
            _relative_du_diff_pct(vr["du_phys"][:, ui], pa_base["du_phys"][:, ui], pa_base["s_true"][ui])
            for ui in range(nu)
        ]
        du_pct = round(float(np.mean(du_diffs)), 4)
        inv_rel_du_by_var[var.name] = du_pct
        probe_a_out[var.name] = {
            "bench_score": round(v_mean_sc, 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in vr["safes"]])), 2),
            "mean_loss": round(float(np.mean(vr["losses"])), 4),
            "score_drift": round(v_mean_sc - base_mean_sc, 4),
            "du_phys_rel_diff_pct": du_pct,
        }

    adapt_sign_by_kind: dict[str, float] = {}
    probe_b_out: dict[str, dict[str, Any]] = {}
    pb_offset = len(INV_ADAPT_V2_PROBE_A_STRESS) * nu
    for ki, pkind in enumerate(INV_ADAPT_V2_PROBE_B_KINDS):
        sl = slice(pb_offset + ki * nu, pb_offset + (ki + 1) * nu)
        nr = pb_nom[pkind]
        cr = pb_chg[pkind]
        ora_dc = pb_ora_dc[pkind]  # (adapt_win, nu, nmv)

        hits = 0.0
        tot = 0.0
        ctl_early_mags: list[float] = []
        ora_early_mags: list[float] = []
        for ui in range(nu):
            dc_ctl = cr["du_phys"][:adapt_win, ui] - nr["du_phys"][:adapt_win, ui]
            dc_o = ora_dc[:adapt_win, ui]
            ctl_early_mags.append(float(dc_ctl.abs().mean().item()))
            ora_early_mags.append(float(dc_o.abs().mean().item()))
            thresh = 1e-4 * nr["s_true"][ui][None, :]
            active_ad = dc_o.abs() > thresh
            if bool(active_ad.any().item()):
                agree = ((dc_ctl * dc_o) > 0.0)[active_ad]
                hits += float(agree.float().sum().item())
                tot += float(active_ad.sum().item())

        sgn_pct = round((100.0 * hits / tot) if tot > 0.0 else 0.0, 2)
        adapt_sign_by_kind[pkind] = sgn_pct
        m_ctl = float(np.mean(ctl_early_mags))
        m_ora = float(np.mean(ora_early_mags))
        probe_b_out[pkind] = {
            "bench_score": round(float(np.mean(sc_20["per_unit_score"][sl])), 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in cr["safes"]])), 2),
            "mean_loss": round(float(np.mean(cr["losses"])), 4),
            "adaptation_sign_pct": sgn_pct,
            "adaptation_amp_ratio": round((m_ctl / m_ora) if m_ora > 1e-9 else 0.0, 4),
            "adaptation_du_phys_early": round(m_ctl, 6),
            "oracle_adaptation_du_phys_early": round(m_ora, 6),
        }

    out_doc: dict[str, Any] = {
        "track": "invariance-adaptation",
        "label": V2_TRACK_LABELS["invariance-adaptation"],
        "n_cases": len(ctl_20_losses),
        "n_units_per_variant": nu,
        "pre_steps": int(pre_steps),
        "steps": int(steps),
        "units": "physical",
        "batch_sha256": batch_sha,
        "seed_range": [INV_ADAPT_V2_PROBE_A_SEED_BASE, INV_ADAPT_V2_PROBE_B_LAG_SEED_BASE + nu - 1],
        "tau_floor": sc_20["tau_floor"],
        "bench_score": sc_20["bench_score"],
        "worst10": sc_20["worst10"],
        "worst_10pct_raw_recovery": sc_20["worst_10pct_raw_recovery"],
        "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in ctl_20_safes])), 2),
        "mean_loss": round(float(np.mean(ctl_20_losses)), 6),
        "mean_raw_loss": round(float(np.mean(ctl_20_losses)), 6),
        "probe_a_score": round(float(np.mean(sc_20["per_unit_score"][:pb_offset])), 4),
        "probe_b_score": round(float(np.mean(sc_20["per_unit_score"][pb_offset:])), 4),
        "physical_metrics": {
            "invariance_rel_du_pct_mean": round(float(np.mean(list(inv_rel_du_by_var.values()))), 4),
            "invariance_rel_du_pct": inv_rel_du_by_var,
            "adaptation_sign_pct_mean": round(float(np.mean(list(adapt_sign_by_kind.values()))), 2),
            "adaptation_sign_pct": adapt_sign_by_kind,
        },
        "probe_a": probe_a_out,
        "probe_b": probe_b_out,
        "hold_losses": [round(float(x), 6) for x in hold_20],
        "oracle_losses": [round(float(x), 6) for x in oracle_20],
        "per_unit_loss": [round(x, 6) for x in ctl_20_losses],
        "per_unit_score": sc_20["per_unit_score"],
        "per_unit_raw_score": sc_20["per_unit_raw_score"],
        "per_unit_safe": ctl_20_safes,
        "elapsed_s": round(float(elapsed_s), 3),
    }
    if include_ora_dc:
        out_doc["oracle_probe_b_dc_early"] = {
            k: [[[[round(float(v), 6) for v in row] for row in unit_t] for unit_t in [dc[:, ui].tolist() for ui in range(nu)]][0] for _ in (0,)]
            for k, dc in pb_ora_dc.items()
        }
        # Clean compact shape: (nu, adapt_win, nmv)
        out_doc["oracle_probe_b_dc_early"] = {
            k: [[[round(float(v), 6) for v in row] for row in dc[:, ui].tolist()] for ui in range(nu)]
            for k, dc in pb_ora_dc.items()
        }
    return out_doc


def _run_inv_adapt_controller(
    pa_batch: ProcessBatch,
    pb_batches: Mapping[str, tuple[ProcessBatch, ProcessBatch]],
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    pre_steps: int,
    steps: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    pre_a = _make_balanced_doublet_prehistory(pa_batch, pre_steps=int(pre_steps), amp=0.50, pulse_ticks=4)
    pa_base = _rollout_inv_adapt_batch(
        pa_batch, ctl, pre_actions_sim=pre_a, steps=int(steps), mode=mode,
        variant=INV_ADAPT_V2_PROBE_A_BASELINE, oracle_fast_linear=True,
    )
    pa_vars: dict[str, dict[str, Any]] = {}
    if mode in ("hold", "oracle"):
        # Hold and Oracle operate on true simulator physics independent of site display gauge!
        for var in INV_ADAPT_V2_PROBE_A_STRESS:
            pa_vars[var.name] = pa_base
    else:
        for var in INV_ADAPT_V2_PROBE_A_STRESS:
            pa_vars[var.name] = _rollout_inv_adapt_batch(
                pa_batch, ctl, pre_actions_sim=pre_a, steps=int(steps), mode=mode,
                variant=var, oracle_fast_linear=True,
            )

    pb_nom: dict[str, dict[str, Any]] = {}
    pb_chg: dict[str, dict[str, Any]] = {}
    for pkind in INV_ADAPT_V2_PROBE_B_KINDS:
        nb, cb = pb_batches[pkind]
        pre_b = _make_balanced_doublet_prehistory(nb, pre_steps=int(pre_steps), amp=0.55, pulse_ticks=4)
        pb_nom[pkind] = _rollout_inv_adapt_batch(
            nb, ctl, pre_actions_sim=pre_b, steps=int(steps), mode=mode,
            oracle_fast_linear=False, static_mpc_commission_batch=nb,
        )
        pb_chg[pkind] = _rollout_inv_adapt_batch(
            cb, ctl, pre_actions_sim=pre_b, steps=int(steps), mode=mode,
            oracle_fast_linear=False, static_mpc_commission_batch=nb,
        )
    return pa_base, pa_vars, pb_nom, pb_chg


def evaluate_invariance_adaptation_v2(
    ctl: Any,
    *,
    mode: Literal["public", "hold", "oracle", "static_mpc"] = "public",
    n_units: int = INV_ADAPT_V2_N_UNITS,
    pre_steps: int = INV_ADAPT_V2_PRE_STEPS,
    steps: int = INV_ADAPT_V2_STEPS,
    device: str = "cpu",
    refs_track: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate Track 4 (`invariance-adaptation`) across 20 locked stress cases (12 Probe A + 8 Probe B)."""
    t0 = time.perf_counter()
    if mode == "public" and isinstance(ctl, M6Policy):
        ctl = AIOM6PublicController(ctl.eval(), device=device, units="physical")
    pa_batch, pb_batches, batch_sha = build_invariance_adaptation_cases(
        n_units=int(n_units), pre_steps=int(pre_steps), steps=int(steps), device="cpu"
    )
    adapt_win = min(32, int(steps))
    is_default = (
        int(n_units) == INV_ADAPT_V2_N_UNITS
        and int(pre_steps) == INV_ADAPT_V2_PRE_STEPS
        and int(steps) == INV_ADAPT_V2_STEPS
    )
    use_locked = (refs_track is not None and is_default)

    if use_locked:
        assert refs_track is not None
        exp_sha = refs_track.get("batch_sha256")
        if exp_sha and exp_sha != batch_sha:
            raise ValueError(f"invariance-adaptation batch_sha256 mismatch: built={batch_sha} vs refs={exp_sha}")
        hold_20 = [float(x) for x in refs_track["hold_losses"]]
        oracle_20 = [float(x) for x in refs_track["oracle_losses"]]
        tau_ref = float(refs_track["tau_floor"])
        saved_dc = refs_track.get("oracle_probe_b_dc_early")
        if saved_dc is not None:
            # Saved shape is (nu, adapt_win, nmv) -> transpose to (adapt_win, nu, nmv)
            pb_ora_dc = {
                k: torch.tensor(saved_dc[k], dtype=torch.float64).transpose(0, 1).contiguous()
                for k in INV_ADAPT_V2_PROBE_B_KINDS
            }
        else:
            _, _, o_nom, o_chg = _run_inv_adapt_controller(
                pa_batch, pb_batches, None, mode="oracle", pre_steps=int(pre_steps), steps=int(steps)
            )
            pb_ora_dc = {
                k: (o_chg[k]["du_phys"][:adapt_win] - o_nom[k]["du_phys"][:adapt_win]).clone()
                for k in INV_ADAPT_V2_PROBE_B_KINDS
            }
        pa_base, pa_vars, pb_nom, pb_chg = _run_inv_adapt_controller(
            pa_batch, pb_batches, ctl, mode=mode, pre_steps=int(pre_steps), steps=int(steps)
        )
    else:
        h_pa, h_pvars, h_nom, h_chg = _run_inv_adapt_controller(
            pa_batch, pb_batches, None, mode="hold", pre_steps=int(pre_steps), steps=int(steps)
        )
        o_pa, o_pvars, o_nom, o_chg = _run_inv_adapt_controller(
            pa_batch, pb_batches, None, mode="oracle", pre_steps=int(pre_steps), steps=int(steps)
        )
        hold_20 = (
            list(h_pa["losses"]) * len(INV_ADAPT_V2_PROBE_A_STRESS)
            + list(h_chg["real_slower_valve"]["losses"])
            + list(h_chg["real_inner_lag"]["losses"])
        )
        ora_20_raw = (
            list(o_pa["losses"]) * len(INV_ADAPT_V2_PROBE_A_STRESS)
            + list(o_chg["real_slower_valve"]["losses"])
            + list(o_chg["real_inner_lag"]["losses"])
        )
        oracle_20 = _anchor_oracle_against_hold(hold_20, ora_20_raw)
        tau_ref = compute_tau_floor(hold_20, oracle_20)
        pb_ora_dc = {
            k: (o_chg[k]["du_phys"][:adapt_win] - o_nom[k]["du_phys"][:adapt_win]).clone()
            for k in INV_ADAPT_V2_PROBE_B_KINDS
        }
        if mode == "hold":
            pa_base, pa_vars, pb_nom, pb_chg = h_pa, h_pvars, h_nom, h_chg
        elif mode == "oracle":
            pa_base, pa_vars, pb_nom, pb_chg = o_pa, o_pvars, o_nom, o_chg
        else:
            pa_base, pa_vars, pb_nom, pb_chg = _run_inv_adapt_controller(
                pa_batch, pb_batches, ctl, mode=mode, pre_steps=int(pre_steps), steps=int(steps)
            )

    return _assemble_inv_adapt_report(
        n_units=int(n_units),
        pre_steps=int(pre_steps),
        steps=int(steps),
        batch_sha=batch_sha,
        pa_base=pa_base,
        pa_vars=pa_vars,
        pb_nom=pb_nom,
        pb_chg=pb_chg,
        pb_ora_dc=pb_ora_dc,
        hold_20=hold_20,
        oracle_20=oracle_20,
        tau_ref=tau_ref,
        elapsed_s=time.perf_counter() - t0,
        include_ora_dc=(not use_locked),
    )


# ==============================================================================
# Official 11-Track AIOGym Bench v2 Composite Summary
# ==============================================================================
def _file_sha256_or_none(path: Optional[Union[str, Path]]) -> Optional[str]:
    if path is None:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_locked_static_mpc_v2_tracks(
    refs: Optional[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract canonical locked v2 Static-model MPC reference track metrics from `refs` (Issue #808).

    Returns a single canonical map keyed by v2 track name so `composite_11_track.tracks`
    always populates `static_mpc_*` reference columns from the locked reference file
    regardless of which controller entry point (`--hold`, `--oracle`, `--static-mpc`, or
    `--ckpt`) is being evaluated.
    """
    if not isinstance(refs, Mapping):
        return {}
    refs_tracks = refs.get("tracks") if isinstance(refs.get("tracks"), Mapping) else {}
    static_mpc_tracks = (
        refs.get("static_mpc_tracks") if isinstance(refs.get("static_mpc_tracks"), Mapping) else {}
    )
    if not static_mpc_tracks and not refs_tracks:
        return {}

    ordered_keys: list[str] = list(V2_NEW_TRACKS)
    for k in static_mpc_tracks:
        if k not in ordered_keys:
            ordered_keys.append(k)

    out: dict[str, dict[str, Any]] = {}
    for mk in ordered_keys:
        mv = static_mpc_tracks.get(mk)
        ref_tr = refs_tracks.get(mk) if isinstance(refs_tracks, Mapping) else None
        if not isinstance(mv, Mapping) and not isinstance(ref_tr, Mapping):
            continue
        if isinstance(mv, Mapping):
            entry_m = dict(mv)
        else:
            assert isinstance(ref_tr, Mapping)
            scores_map = ref_tr.get("scores") if isinstance(ref_tr.get("scores"), Mapping) else {}
            safes_map = ref_tr.get("safe_pct") if isinstance(ref_tr.get("safe_pct"), Mapping) else {}
            if "static_mpc" not in scores_map and "static_mpc_losses" not in ref_tr:
                continue
            entry_m = {
                "bench_score": scores_map.get("static_mpc"),
                "safe_pct": safes_map.get("static_mpc"),
            }
        if isinstance(ref_tr, Mapping):
            m_losses = ref_tr.get("static_mpc_losses")
            if isinstance(m_losses, Sequence) and m_losses and all(x is not None for x in m_losses):
                m_vals = [float(x) for x in m_losses]
                entry_m.setdefault("mean_raw_loss", round(float(np.mean(m_vals)), 6))
                h_l = ref_tr.get("hold_losses")
                o_l = ref_tr.get("oracle_losses")
                if isinstance(h_l, Sequence) and isinstance(o_l, Sequence) and len(h_l) == len(m_vals) == len(o_l):
                    sc_m = score_per_unit_v2(m_vals, h_l, o_l, tau_floor=ref_tr.get("tau_floor"))
                    entry_m.setdefault("worst_10pct_raw_recovery", sc_m["worst_10pct_raw_recovery"])
        out[mk] = entry_m
    return out


def audit_static_mpc_reproduction(
    live_tracks: Mapping[str, Mapping[str, Any]],
    refs: Optional[Mapping[str, Any]],
    *,
    evaluated_device: str = "cpu",
) -> Optional[dict[str, Any]]:
    """Compare live local Static-MPC per-unit losses/scores against locked `refs` (Issue #808)."""
    if not isinstance(refs, Mapping):
        return None
    refs_tracks = refs.get("tracks")
    if not isinstance(refs_tracks, Mapping):
        return None
    locked_mpc_map = extract_locked_static_mpc_v2_tracks(refs)

    def _clean_zero(v: float) -> float:
        return 0.0 if abs(v) == 0.0 else v

    per_track: dict[str, dict[str, Any]] = {}
    overall_max_diff: Optional[float] = None
    overall_max_track: Optional[str] = None
    overall_max_idx: Optional[int] = None

    for tname in V2_NEW_TRACKS:
        if tname not in live_tracks:
            continue
        live_tr = live_tracks[tname]
        ref_tr = refs_tracks.get(tname)
        if not isinstance(live_tr, Mapping) or not isinstance(ref_tr, Mapping):
            continue
        live_losses = live_tr.get("per_unit_loss")
        locked_losses = ref_tr.get("static_mpc_losses")
        if not (
            isinstance(live_losses, Sequence)
            and isinstance(locked_losses, Sequence)
            and len(live_losses) == len(locked_losses) > 0
        ):
            continue

        n_total = len(locked_losses)
        none_mask_match = all((a is None) == (b is None) for a, b in zip(live_losses, locked_losses))
        per_unit_delta: list[Optional[float]] = []
        per_unit_abs_diff: list[Optional[float]] = []
        comp_live: list[float] = []
        comp_locked: list[float] = []
        comp_abs: list[tuple[int, float, float, float]] = []

        for idx, (lv, rv) in enumerate(zip(live_losses, locked_losses)):
            if lv is None or rv is None:
                per_unit_delta.append(None)
                per_unit_abs_diff.append(None)
                continue
            fl = float(lv)
            fr = float(rv)
            d = fl - fr
            ad = abs(d)
            per_unit_delta.append(_clean_zero(round(d, 6)))
            per_unit_abs_diff.append(_clean_zero(round(ad, 6)))
            comp_live.append(fl)
            comp_locked.append(fr)
            comp_abs.append((idx, fl, fr, ad))

        locked_entry = locked_mpc_map.get(tname) or {}
        live_sc = live_tr.get("bench_score")
        locked_sc = locked_entry.get("bench_score")
        delta_sc = (
            _clean_zero(round(float(live_sc) - float(locked_sc), 6))
            if (live_sc is not None and locked_sc is not None)
            else None
        )
        live_mj = live_tr.get("mean_raw_loss", live_tr.get("mean_loss"))
        locked_mj = locked_entry.get("mean_raw_loss")
        delta_mj = (
            _clean_zero(round(float(live_mj) - float(locked_mj), 6))
            if (live_mj is not None and locked_mj is not None)
            else None
        )
        live_w10 = live_tr.get("worst_10pct_raw_recovery", live_tr.get("worst10"))
        locked_w10 = locked_entry.get("worst_10pct_raw_recovery")
        delta_w10 = (
            _clean_zero(round(float(live_w10) - float(locked_w10), 6))
            if (live_w10 is not None and locked_w10 is not None)
            else None
        )

        if comp_abs:
            max_idx, max_lv, max_rv, max_ad = max(comp_abs, key=lambda item: item[3])
            mean_ad = float(np.mean([item[3] for item in comp_abs]))
            live_comp_mj = float(np.mean(comp_live))
            locked_comp_mj = float(np.mean(comp_locked))
            delta_comp_mj = live_comp_mj - locked_comp_mj
            n_gt_1e3 = sum(1 for item in comp_abs if item[3] > 1e-3)
            n_gt_1 = sum(1 for item in comp_abs if item[3] > 1.0)
            if overall_max_diff is None or max_ad > overall_max_diff:
                overall_max_diff = max_ad
                overall_max_track = tname
                overall_max_idx = max_idx
        else:
            max_idx = None
            max_lv = None
            max_rv = None
            max_ad = None
            mean_ad = None
            live_comp_mj = None
            locked_comp_mj = None
            delta_comp_mj = None
            n_gt_1e3 = 0
            n_gt_1 = 0

        per_track[tname] = {
            "track": tname,
            "n_units_total": n_total,
            "n_comparable_units": len(comp_abs),
            "none_mask_match": none_mask_match,
            "batch_sha256_match": (
                live_tr.get("batch_sha256") is not None
                and live_tr.get("batch_sha256") == ref_tr.get("batch_sha256")
            ),
            "live_score": None if live_sc is None else round(float(live_sc), 6),
            "locked_score": None if locked_sc is None else round(float(locked_sc), 6),
            "delta_score": delta_sc,
            "live_mean_raw_loss": None if live_mj is None else round(float(live_mj), 6),
            "locked_mean_raw_loss": None if locked_mj is None else round(float(locked_mj), 6),
            "delta_mean_raw_loss": delta_mj,
            "live_comparable_mean_raw_loss": None if live_comp_mj is None else round(live_comp_mj, 6),
            "locked_comparable_mean_raw_loss": None if locked_comp_mj is None else round(locked_comp_mj, 6),
            "delta_comparable_mean_raw_loss": (
                None if delta_comp_mj is None else _clean_zero(round(delta_comp_mj, 6))
            ),
            "live_worst_10pct_raw_recovery": None if live_w10 is None else round(float(live_w10), 6),
            "locked_worst_10pct_raw_recovery": None if locked_w10 is None else round(float(locked_w10), 6),
            "delta_worst_10pct_raw_recovery": delta_w10,
            "max_abs_unit_diff": None if max_ad is None else _clean_zero(round(max_ad, 6)),
            "max_abs_unit_idx": max_idx,
            "max_abs_unit_live_loss": None if max_lv is None else round(max_lv, 6),
            "max_abs_unit_locked_loss": None if max_rv is None else round(max_rv, 6),
            "mean_abs_unit_diff": None if mean_ad is None else _clean_zero(round(mean_ad, 6)),
            "n_units_diff_gt_1e_3": n_gt_1e3,
            "n_units_diff_gt_1": n_gt_1,
            "per_unit_delta": per_unit_delta,
            "per_unit_abs_diff": per_unit_abs_diff,
        }

    if not per_track:
        return None

    return {
        "evaluated_source": "live_rerun",
        "reference_source": "locked_refs",
        "evaluated_device": str(evaluated_device),
        "reference_device": refs.get("device"),
        "paired_stats_static_mpc_source": "locked_refs",
        "max_abs_unit_diff_overall": (
            None if overall_max_diff is None else _clean_zero(round(overall_max_diff, 6))
        ),
        "max_abs_unit_track": overall_max_track,
        "max_abs_unit_idx": overall_max_idx,
        "tracks": per_track,
    }


def build_bench_v2_composite_summary(
    v2_new_tracks: Mapping[str, Mapping[str, Any]],
    *,
    v1_scores: Optional[Mapping[str, Optional[float]]] = None,
    v1_safes: Optional[Mapping[str, Optional[float]]] = None,
    mpc_v2_tracks: Optional[Mapping[str, Mapping[str, Any]]] = None,
    controller_name: str = "candidate",
    static_mpc_ref_source: Optional[str] = None,
    evaluated_v2_source: str = "live_rerun",
) -> dict[str, Any]:
    """Assemble the official 11-track AIOGym Bench v2 composite summary."""
    tracks_11: dict[str, dict[str, Any]] = {}
    resolved_mpc_ref_source = (
        str(static_mpc_ref_source)
        if static_mpc_ref_source is not None
        else ("locked_refs" if bool(mpc_v2_tracks) else "none")
    )

    for tname in V1_CORE_6_TRACKS + ("unpaired-12x5",):
        v1 = ARCHIVED_V1_TRACKS[tname]
        c_sc = v1_scores.get(tname) if v1_scores is not None else v1["omniplan_score"]
        c_sf = v1_safes.get(tname) if v1_safes is not None else v1["omniplan_safe_pct"]
        tracks_11[tname] = {
            "track": tname,
            "label": v1["label"],
            "era": v1["era"],
            "n_units": v1["n_units"],
            "steps": v1["steps"],
            "score": None if c_sc is None else round(float(c_sc), 2),
            "mean_raw_loss": None,
            "worst_10pct_raw_recovery": None,
            "safe_pct": None if c_sf is None else round(float(c_sf), 2),
            "static_mpc_score": v1["static_mpc_score"],
            "static_mpc_mean_raw_loss": None,
            "static_mpc_worst_10pct_raw_recovery": None,
            "static_mpc_safe_pct": v1["static_mpc_safe_pct"],
            "static_mpc_ref_source": "v1_archived",
        }

    for tname in V2_NEW_TRACKS:
        tr = v2_new_tracks.get(tname)
        m_tr = (mpc_v2_tracks or {}).get(tname)
        tr_mean_j = (
            tr.get("mean_raw_loss", tr.get("mean_loss")) if tr is not None else None
        )
        tr_w10 = (
            tr.get("worst_10pct_raw_recovery", tr.get("worst10")) if tr is not None else None
        )
        m_mean_j = (
            m_tr.get("mean_raw_loss", m_tr.get("mean_loss")) if m_tr is not None else None
        )
        m_w10 = (
            m_tr.get("worst_10pct_raw_recovery", m_tr.get("worst10")) if m_tr is not None else None
        )
        track_mpc_ref_src = (
            resolved_mpc_ref_source
            if (m_tr is not None and resolved_mpc_ref_source != "none")
            else "none"
        )
        tracks_11[tname] = {
            "track": tname,
            "label": V2_TRACK_LABELS[tname],
            "era": "v2_locked",
            "n_units": (tr.get("n_units") or tr.get("n_cases")) if tr is not None else None,
            "steps": tr.get("steps") if tr is not None else None,
            "score": (None if tr.get("bench_score") is None else round(float(tr["bench_score"]), 2)) if tr is not None else None,
            "mean_raw_loss": None if tr_mean_j is None else round(float(tr_mean_j), 6),
            "worst_10pct_raw_recovery": None if tr_w10 is None else round(float(tr_w10), 4),
            "safe_pct": (None if tr.get("safe_pct") is None else round(float(tr["safe_pct"]), 2)) if tr is not None else None,
            "static_mpc_score": (
                None if (m_tr is None or m_tr.get("bench_score") is None) else round(float(m_tr["bench_score"]), 2)
            ),
            "static_mpc_mean_raw_loss": None if m_mean_j is None else round(float(m_mean_j), 6),
            "static_mpc_worst_10pct_raw_recovery": None if m_w10 is None else round(float(m_w10), 4),
            "static_mpc_safe_pct": (
                None if (m_tr is None or m_tr.get("safe_pct") is None) else round(float(m_tr["safe_pct"]), 2)
            ),
            "static_mpc_ref_source": track_mpc_ref_src,
        }

    def _exact_mean(keys: Sequence[str], field: str) -> Optional[float]:
        vals = [tracks_11[k][field] for k in keys]
        if any(v is None for v in vals) or not vals:
            return None
        return round(float(np.mean([float(v) for v in vals])), 2)

    v1_core_6_aio = _exact_mean(V1_CORE_6_TRACKS, "score")
    v1_core_6_mpc = _exact_mean(V1_CORE_6_TRACKS, "static_mpc_score")
    v2_new_5_aio = _exact_mean(V2_NEW_5_TRACKS, "score")
    v2_overall_11_aio = _exact_mean(V2_ALL_11_TRACKS, "score")
    v2_new_4_aio = _exact_mean(V2_NEW_TRACKS, "score")

    mpc_comp_keys = [k for k in V2_ALL_11_TRACKS if tracks_11[k]["static_mpc_score"] is not None]
    mpc_comp_mean = _exact_mean(mpc_comp_keys, "static_mpc_score")
    aio_on_mpc_comp = _exact_mean(mpc_comp_keys, "score")

    all_safe_vals = [tracks_11[k]["safe_pct"] for k in V2_ALL_11_TRACKS if tracks_11[k]["safe_pct"] is not None]
    mpc_safe_vals = [tracks_11[k]["static_mpc_safe_pct"] for k in mpc_comp_keys if tracks_11[k]["static_mpc_safe_pct"] is not None]
    paired_stats_src = (
        resolved_mpc_ref_source
        if any(tracks_11[k]["static_mpc_score"] is not None for k in V2_NEW_TRACKS)
        else "v1_archived_only"
    )

    return {
        "controller": controller_name,
        "evaluated_v2_source": str(evaluated_v2_source),
        "static_mpc_ref_source": resolved_mpc_ref_source,
        "paired_stats_static_mpc_source": paired_stats_src,
        "n_tracks_total": len(V2_ALL_11_TRACKS),
        "v1_core_6_mean": v1_core_6_aio,
        "v1_core_6_mpc_mean": v1_core_6_mpc,
        "v2_new_4_mean": v2_new_4_aio,
        "v2_new_5_mean": v2_new_5_aio,
        "v2_overall_11_mean": v2_overall_11_aio,
        "mpc_comparable_tracks": mpc_comp_keys,
        "mpc_comparable_count": len(mpc_comp_keys),
        "mpc_comparable_mean": mpc_comp_mean,
        "aio_on_mpc_comparable_mean": aio_on_mpc_comp,
        "mean_safe_pct": round(float(np.mean(all_safe_vals)), 2) if len(all_safe_vals) == len(V2_ALL_11_TRACKS) else None,
        "mpc_comparable_safe_pct": round(float(np.mean(mpc_safe_vals)), 2) if len(mpc_safe_vals) == len(mpc_comp_keys) and mpc_safe_vals else None,
        "tracks": tracks_11,
        "archived_raw_only": ARCHIVED_V1_RAW_ONLY,
    }


def run_bench_v2(
    *,
    ctl: Any,
    mode: Literal["public", "hold", "oracle", "static_mpc"],
    controller_meta: Mapping[str, Any],
    tracks: Sequence[str] = V2_NEW_TRACKS,
    device: str = "cpu",
    refs: Optional[Mapping[str, Any]] = None,
    refs_path: Optional[Union[str, Path]] = None,
    include_wiring_role: bool = False,
) -> dict[str, Any]:
    """Run selected Bench v2 locked tracks for one controller and return strict JSON report.

    Pass `include_wiring_role=True` to opt in to policy-visible `"wiring_role_id"` exposure on
    wired-capable tracks (`siso-1x1`, `wired-cascade-12x5`); defaults to `False` so locked
    Bench v2 runs stay 100% bit-exact identical (#735).

    `composite_11_track.tracks[*]["static_mpc_*"]` reference columns are always sourced
    canonically from locked `refs` (never replaced by live rerun `results` when
    `mode == "static_mpc"`, Issue #808); live evaluated Static-MPC metrics remain in the
    evaluated columns (`score`, `mean_raw_loss`, `worst_10pct_raw_recovery`, `safe_pct`)
    and `tracks[*]`, with per-unit live-vs-locked deltas reported in `static_mpc_repro_audit`.
    """
    t_all = time.perf_counter()
    selected = tuple(tracks)
    for t in selected:
        if t not in V2_NEW_TRACKS:
            raise ValueError(f"Unknown Bench v2 track {t!r}; expected subset of {V2_NEW_TRACKS}")

    refs_tracks = (refs.get("tracks") or {}) if isinstance(refs, Mapping) else {}
    results: dict[str, dict[str, Any]] = {}

    dispatch: dict[str, Callable[..., dict[str, Any]]] = {
        "siso-1x1": evaluate_siso_1x1,
        "wired-cascade-12x5": evaluate_wired_cascade_12x5,
        "scale-invariance-n48": evaluate_scale_invariance_n48,
        "invariance-adaptation": evaluate_invariance_adaptation_v2,
    }
    for tname in selected:
        extra_kw: dict[str, Any] = {}
        if tname in ("siso-1x1", "wired-cascade-12x5"):
            extra_kw["include_wiring_role"] = bool(include_wiring_role)
        results[tname] = dispatch[tname](
            ctl, mode=mode, device=device, refs_track=refs_tracks.get(tname), **extra_kw
        )

    mpc_v2_ref = extract_locked_static_mpc_v2_tracks(refs)
    static_mpc_ref_source = "locked_refs" if mpc_v2_ref else "none"

    v1_scores_arg: Optional[dict[str, Optional[float]]] = None
    v1_safes_arg: Optional[dict[str, Optional[float]]] = None
    if mode == "hold":
        v1_scores_arg = {k: 0.0 for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
        v1_safes_arg = {k: 100.0 for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
    elif mode == "oracle":
        v1_scores_arg = {k: 100.0 for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
        v1_safes_arg = {k: 100.0 for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
    elif mode == "static_mpc":
        v1_scores_arg = {k: ARCHIVED_V1_TRACKS[k]["static_mpc_score"] for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
        v1_safes_arg = {k: ARCHIVED_V1_TRACKS[k]["static_mpc_safe_pct"] for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
    elif "omniplan" not in str(controller_meta.get("name", "")).lower():
        v1_scores_arg = {k: None for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
        v1_safes_arg = {k: None for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}

    composite = build_bench_v2_composite_summary(
        results,
        v1_scores=v1_scores_arg,
        v1_safes=v1_safes_arg,
        mpc_v2_tracks=mpc_v2_ref,
        controller_name=str(controller_meta.get("name", mode)),
        static_mpc_ref_source=static_mpc_ref_source,
        evaluated_v2_source="live_rerun",
    )

    refs_meta = {
        "loaded": bool(isinstance(refs, Mapping)),
        "schema": refs.get("schema") if isinstance(refs, Mapping) else None,
        "device": refs.get("device") if isinstance(refs, Mapping) else None,
        "path": str(Path(refs_path)) if refs_path is not None else None,
        "sha256": _file_sha256_or_none(refs_path),
        "static_mpc_ref_source": composite["static_mpc_ref_source"],
        "paired_stats_static_mpc_source": composite["paired_stats_static_mpc_source"],
    }

    report: dict[str, Any] = {
        "schema": BENCH_V2_SCHEMA,
        "controller": dict(controller_meta),
        "mode": mode,
        "device": str(device),
        "tracks_evaluated": list(selected),
        "refs_meta": refs_meta,
        "seed_audit": _BENCH_V2_SEED_AUDIT,
        "tracks": results,
        "composite_11_track": composite,
        "elapsed_s": round(time.perf_counter() - t_all, 3),
    }
    if mode == "static_mpc":
        repro_audit = audit_static_mpc_reproduction(results, refs, evaluated_device=str(device))
        if repro_audit is not None:
            report["static_mpc_repro_audit"] = repro_audit
    _ = dumps_strict(report)
    return report


def build_locked_bench_v2_refs(
    *,
    omniplan_ckpt: Union[str, Path],
    device: str = "cpu",
    tracks: Sequence[str] = V2_NEW_TRACKS,
    progress: bool = True,
) -> dict[str, Any]:
    """Execute Hold, Causal Oracle, Static-model MPC, and AIO M.2.30M.OmniPlan ONCE per track (zero duplicate runs)."""
    t0 = time.perf_counter()
    selected = tuple(tracks)
    omni_ctl, omni_mode, omni_meta = load_bench_v2_controller(ckpt=omniplan_ckpt, device=device)
    assert omni_mode == "public"

    locked_tracks: dict[str, dict[str, Any]] = {}
    omni_tracks: dict[str, dict[str, Any]] = {}
    mpc_tracks: dict[str, dict[str, Any]] = {}

    for tname in selected:
        if progress:
            print(f"=== [Bench v2 refs] Track: {tname} (neural={device}, sim=cpu) ===", flush=True)
        ts = time.perf_counter()

        if tname == "siso-1x1":
            groups, sha = build_siso_1x1_units(steps=SISO_V2_STEPS, n_per_cat=SISO_V2_UNITS_PER_CAT, device="cpu")
            t1 = time.perf_counter()
            hl_opt, hs_opt = _run_siso_all_groups(groups, None, mode="hold", steps=SISO_V2_STEPS)
            t_h = time.perf_counter() - t1
            t1 = time.perf_counter()
            ol_opt, os_opt = _run_siso_all_groups(groups, None, mode="oracle", steps=SISO_V2_STEPS)
            t_o = time.perf_counter() - t1
            h_l = [float(x) for x in hl_opt]  # type: ignore[arg-type]
            o_l = _anchor_oracle_against_hold(h_l, [float(x) for x in ol_opt])  # type: ignore[arg-type]
            tf = compute_tau_floor(h_l, o_l)
            h_rep = _assemble_siso_report(groups=groups, batch_sha=sha, steps=SISO_V2_STEPS, c_losses=hl_opt, c_safes=hs_opt, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=t_h)
            o_rep = _assemble_siso_report(groups=groups, batch_sha=sha, steps=SISO_V2_STEPS, c_losses=ol_opt, c_safes=os_opt, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=t_o)
            t1 = time.perf_counter()
            ml_opt, ms_opt = _run_siso_all_groups(groups, None, mode="static_mpc", steps=SISO_V2_STEPS)
            m_rep = _assemble_siso_report(groups=groups, batch_sha=sha, steps=SISO_V2_STEPS, c_losses=ml_opt, c_safes=ms_opt, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=time.perf_counter() - t1)
            t1 = time.perf_counter()
            pl_opt, ps_opt = _run_siso_all_groups(groups, omni_ctl, mode="public", steps=SISO_V2_STEPS)
            p_rep = _assemble_siso_report(groups=groups, batch_sha=sha, steps=SISO_V2_STEPS, c_losses=pl_opt, c_safes=ps_opt, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=time.perf_counter() - t1)

        elif tname == "wired-cascade-12x5":
            wb, sha = build_wired_cascade_12x5_batch(n_units=WIRED_V2_N_UNITS, steps=WIRED_V2_STEPS, device="cpu")
            t1 = time.perf_counter()
            h_raw = _rollout_wired_cascade_v2(wb, None, mode="hold", steps=WIRED_V2_STEPS)
            t_h = time.perf_counter() - t1
            t1 = time.perf_counter()
            o_raw = _rollout_wired_cascade_v2(wb, None, mode="oracle", steps=WIRED_V2_STEPS)
            t_o = time.perf_counter() - t1
            h_l = h_raw["losses"]
            o_l = _anchor_oracle_against_hold(h_l, o_raw["losses"])
            tf = compute_tau_floor(h_l, o_l)
            h_rep = _assemble_wired_report(batch=wb, batch_sha=sha, steps=WIRED_V2_STEPS, c_res=h_raw, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=t_h)
            o_rep = _assemble_wired_report(batch=wb, batch_sha=sha, steps=WIRED_V2_STEPS, c_res=o_raw, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=t_o)
            t1 = time.perf_counter()
            m_raw = _rollout_wired_cascade_v2(wb, None, mode="static_mpc", steps=WIRED_V2_STEPS)
            m_rep = _assemble_wired_report(batch=wb, batch_sha=sha, steps=WIRED_V2_STEPS, c_res=m_raw, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=time.perf_counter() - t1)
            t1 = time.perf_counter()
            p_raw = _rollout_wired_cascade_v2(wb, omni_ctl, mode="public", steps=WIRED_V2_STEPS)
            p_rep = _assemble_wired_report(batch=wb, batch_sha=sha, steps=WIRED_V2_STEPS, c_res=p_raw, h_losses=h_l, o_losses=o_l, tau_ref=tf, elapsed_s=time.perf_counter() - t1)

        elif tname == "scale-invariance-n48":
            bnd, sha = build_scale_invariance_n48_cases(
                n_targets=len(SCALE_V2_TARGETS), n_companions=SCALE_V2_N_COMPANIONS, steps=SCALE_V2_STEPS, device="cpu"
            )
            t1 = time.perf_counter()
            h1 = _rollout_scale_batch(bnd.b1, None, regime="P", mode="hold", steps=SCALE_V2_STEPS)
            h48 = _rollout_scale_batch(bnd.b48, None, regime="P", mode="hold", steps=SCALE_V2_STEPS)
            t_h = time.perf_counter() - t1
            t1 = time.perf_counter()
            o1 = _rollout_scale_batch(bnd.b1, None, regime="P", mode="oracle", steps=SCALE_V2_STEPS)
            o48 = _rollout_scale_batch(bnd.b48, None, regime="P", mode="oracle", steps=SCALE_V2_STEPS)
            t_o = time.perf_counter() - t1
            t_h1 = list(h1["loop0_losses"])
            t_o1 = _anchor_oracle_against_hold(t_h1, o1["loop0_losses"])
            tf1 = compute_tau_floor(t_h1, t_o1)
            t_h48 = list(h48["loop0_losses"])
            t_o48 = _anchor_oracle_against_hold(t_h48, o48["loop0_losses"])
            tf48 = compute_tau_floor(t_h48, t_o48)
            h_rep = _assemble_scale_report(bundle=bnd, batch_sha=sha, n_companions=SCALE_V2_N_COMPANIONS, steps=SCALE_V2_STEPS, target_hold_n1=t_h1, target_oracle_n1=t_o1, tau_ref_n1=tf1, target_hold_n48=t_h48, target_oracle_n48=t_o48, tau_ref_n48=tf48, reg_results={r: (h1, h48) for r in SCALE_V2_REGIMES}, elapsed_s=t_h)
            o_rep = _assemble_scale_report(bundle=bnd, batch_sha=sha, n_companions=SCALE_V2_N_COMPANIONS, steps=SCALE_V2_STEPS, target_hold_n1=t_h1, target_oracle_n1=t_o1, tau_ref_n1=tf1, target_hold_n48=t_h48, target_oracle_n48=t_o48, tau_ref_n48=tf48, reg_results={r: (o1, o48) for r in SCALE_V2_REGIMES}, elapsed_s=t_o)
            t1 = time.perf_counter()
            m_reg = _run_scale_regimes(bnd, None, mode="static_mpc", steps=SCALE_V2_STEPS)
            m_rep = _assemble_scale_report(bundle=bnd, batch_sha=sha, n_companions=SCALE_V2_N_COMPANIONS, steps=SCALE_V2_STEPS, target_hold_n1=t_h1, target_oracle_n1=t_o1, tau_ref_n1=tf1, target_hold_n48=t_h48, target_oracle_n48=t_o48, tau_ref_n48=tf48, reg_results=m_reg, elapsed_s=time.perf_counter() - t1)
            t1 = time.perf_counter()
            p_reg = _run_scale_regimes(bnd, omni_ctl, mode="public", steps=SCALE_V2_STEPS)
            p_rep = _assemble_scale_report(bundle=bnd, batch_sha=sha, n_companions=SCALE_V2_N_COMPANIONS, steps=SCALE_V2_STEPS, target_hold_n1=t_h1, target_oracle_n1=t_o1, tau_ref_n1=tf1, target_hold_n48=t_h48, target_oracle_n48=t_o48, tau_ref_n48=tf48, reg_results=p_reg, elapsed_s=time.perf_counter() - t1)

        else:  # invariance-adaptation
            pa_b, pb_b, sha = build_invariance_adaptation_cases(
                n_units=INV_ADAPT_V2_N_UNITS, pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS, device="cpu"
            )
            adapt_win = min(32, INV_ADAPT_V2_STEPS)
            t1 = time.perf_counter()
            h_pa, h_pv, h_nm, h_ch = _run_inv_adapt_controller(pa_b, pb_b, None, mode="hold", pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS)
            t_h = time.perf_counter() - t1
            t1 = time.perf_counter()
            o_pa, o_pv, o_nm, o_ch = _run_inv_adapt_controller(pa_b, pb_b, None, mode="oracle", pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS)
            t_o = time.perf_counter() - t1
            h_20 = list(h_pa["losses"]) * len(INV_ADAPT_V2_PROBE_A_STRESS) + list(h_ch["real_slower_valve"]["losses"]) + list(h_ch["real_inner_lag"]["losses"])
            o_20_raw = list(o_pa["losses"]) * len(INV_ADAPT_V2_PROBE_A_STRESS) + list(o_ch["real_slower_valve"]["losses"]) + list(o_ch["real_inner_lag"]["losses"])
            o_20 = _anchor_oracle_against_hold(h_20, o_20_raw)
            tf = compute_tau_floor(h_20, o_20)
            ora_dc = {k: (o_ch[k]["du_phys"][:adapt_win] - o_nm[k]["du_phys"][:adapt_win]).clone() for k in INV_ADAPT_V2_PROBE_B_KINDS}
            h_rep = _assemble_inv_adapt_report(n_units=INV_ADAPT_V2_N_UNITS, pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS, batch_sha=sha, pa_base=h_pa, pa_vars=h_pv, pb_nom=h_nm, pb_chg=h_ch, pb_ora_dc=ora_dc, hold_20=h_20, oracle_20=o_20, tau_ref=tf, elapsed_s=t_h, include_ora_dc=True)
            o_rep = _assemble_inv_adapt_report(n_units=INV_ADAPT_V2_N_UNITS, pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS, batch_sha=sha, pa_base=o_pa, pa_vars=o_pv, pb_nom=o_nm, pb_chg=o_ch, pb_ora_dc=ora_dc, hold_20=h_20, oracle_20=o_20, tau_ref=tf, elapsed_s=t_o, include_ora_dc=False)
            t1 = time.perf_counter()
            m_pa, m_pv, m_nm, m_ch = _run_inv_adapt_controller(pa_b, pb_b, None, mode="static_mpc", pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS)
            m_rep = _assemble_inv_adapt_report(n_units=INV_ADAPT_V2_N_UNITS, pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS, batch_sha=sha, pa_base=m_pa, pa_vars=m_pv, pb_nom=m_nm, pb_chg=m_ch, pb_ora_dc=ora_dc, hold_20=h_20, oracle_20=o_20, tau_ref=tf, elapsed_s=time.perf_counter() - t1, include_ora_dc=False)
            t1 = time.perf_counter()
            p_pa, p_pv, p_nm, p_ch = _run_inv_adapt_controller(pa_b, pb_b, omni_ctl, mode="public", pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS)
            p_rep = _assemble_inv_adapt_report(n_units=INV_ADAPT_V2_N_UNITS, pre_steps=INV_ADAPT_V2_PRE_STEPS, steps=INV_ADAPT_V2_STEPS, batch_sha=sha, pa_base=p_pa, pa_vars=p_pv, pb_nom=p_nm, pb_chg=p_ch, pb_ora_dc=ora_dc, hold_20=h_20, oracle_20=o_20, tau_ref=tf, elapsed_s=time.perf_counter() - t1, include_ora_dc=False)

        omni_tracks[tname] = p_rep
        mpc_tracks[tname] = m_rep
        if progress:
            print(
                f"  [{tname}] ({time.perf_counter()-ts:.1f}s) | "
                f"Hold={h_rep['bench_score']} ({h_rep['safe_pct']}%) | "
                f"Oracle={o_rep['bench_score']} ({o_rep['safe_pct']}%) | "
                f"MPC={m_rep['bench_score']} ({m_rep['safe_pct']}%) | "
                f"OmniPlan={p_rep['bench_score']} ({p_rep['safe_pct']}%)",
                flush=True,
            )

        entry: dict[str, Any] = {
            "track": tname,
            "label": V2_TRACK_LABELS[tname],
            "n_units": h_rep.get("n_units") or h_rep.get("n_cases"),
            "steps": h_rep["steps"],
            "units": "physical",
            "batch_sha256": h_rep["batch_sha256"],
            "seed_range": h_rep["seed_range"],
            "tau_floor": h_rep["tau_floor"],
            "hold_losses": h_rep["hold_losses"],
            "oracle_losses": h_rep["oracle_losses"],
            "oracle_raw_losses": o_rep["per_unit_loss"],
            "omniplan_losses": p_rep["per_unit_loss"],
            "static_mpc_losses": m_rep["per_unit_loss"],
            "scores": {
                "hold": h_rep["bench_score"],
                "oracle": o_rep["bench_score"],
                "omniplan": p_rep["bench_score"],
                "static_mpc": m_rep["bench_score"],
            },
            "safe_pct": {
                "hold": h_rep["safe_pct"],
                "oracle": o_rep["safe_pct"],
                "omniplan": p_rep["safe_pct"],
                "static_mpc": m_rep["safe_pct"],
            },
        }
        if "target_hold_losses" in h_rep:
            entry["target_hold_losses"] = h_rep["target_hold_losses"]
            entry["target_oracle_losses"] = h_rep["target_oracle_losses"]
        if "target_hold_losses_n1" in h_rep:
            entry["target_hold_losses_n1"] = h_rep["target_hold_losses_n1"]
            entry["target_oracle_losses_n1"] = h_rep["target_oracle_losses_n1"]
            entry["tau_floor_n1"] = h_rep["tau_floor_n1"]
        if "oracle_probe_b_dc_early" in h_rep:
            entry["oracle_probe_b_dc_early"] = h_rep["oracle_probe_b_dc_early"]
        if "physical_metrics" in p_rep:
            entry["physical_metrics"] = {
                "hold": h_rep.get("physical_metrics"),
                "oracle": o_rep.get("physical_metrics"),
                "omniplan": p_rep.get("physical_metrics"),
                "static_mpc": m_rep.get("physical_metrics"),
            }
        if tname == "siso-1x1":
            entry["known_model_7cat"] = {
                "omniplan": p_rep["known_model_7cat"],
                "static_mpc": m_rep["known_model_7cat"],
                "oracle": o_rep["known_model_7cat"],
            }
            entry["categories"] = {
                "omniplan": p_rep["categories"],
                "static_mpc": m_rep["categories"],
            }
        elif tname == "wired-cascade-12x5":
            entry["strata"] = {
                "omniplan": p_rep["strata"],
                "static_mpc": m_rep["strata"],
                "oracle": o_rep["strata"],
            }
        elif tname == "scale-invariance-n48":
            entry["paired_P_subset"] = {
                "omniplan": p_rep["paired_P_subset"],
                "static_mpc": m_rep["paired_P_subset"],
                "oracle": o_rep["paired_P_subset"],
            }
            entry["regimes"] = {
                "omniplan": p_rep["regimes"],
                "static_mpc": m_rep["regimes"],
            }
            entry["loop0_safe_pct"] = {
                "hold": h_rep["loop0_safe_pct"],
                "oracle": o_rep["loop0_safe_pct"],
                "omniplan": p_rep["loop0_safe_pct"],
                "static_mpc": m_rep["loop0_safe_pct"],
            }
            entry["companions_safe_pct"] = {
                "hold": h_rep["companions_safe_pct"],
                "oracle": o_rep["companions_safe_pct"],
                "omniplan": p_rep["companions_safe_pct"],
                "static_mpc": m_rep["companions_safe_pct"],
            }
        elif tname == "invariance-adaptation":
            entry["probe_a"] = {
                "omniplan": p_rep["probe_a"],
                "static_mpc": m_rep["probe_a"],
                "oracle": o_rep["probe_a"],
            }
            entry["probe_b"] = {
                "omniplan": p_rep["probe_b"],
                "static_mpc": m_rep["probe_b"],
                "oracle": o_rep["probe_b"],
            }
            entry["probe_a_score"] = {
                "omniplan": p_rep["probe_a_score"],
                "static_mpc": m_rep["probe_a_score"],
                "oracle": o_rep["probe_a_score"],
            }
            entry["probe_b_score"] = {
                "omniplan": p_rep["probe_b_score"],
                "static_mpc": m_rep["probe_b_score"],
                "oracle": o_rep["probe_b_score"],
            }
        locked_tracks[tname] = entry

    composite = build_bench_v2_composite_summary(
        omni_tracks,
        v1_scores=None,
        v1_safes=None,
        mpc_v2_tracks=mpc_tracks,
        controller_name="AIO M.2.30M.OmniPlan",
        static_mpc_ref_source="locked_refs",
        evaluated_v2_source="locked_refs",
    )

    payload: dict[str, Any] = {
        "schema": BENCH_V2_REFS_SCHEMA,
        "scoring_formula": "clip(per_unit_recovery_shaped(L_i, Hold_i, Oracle_i, tau_floor), -100, +120)",
        "score_bounds": [BENCH_V2_SCORE_MIN, BENCH_V2_SCORE_MAX],
        "units": "physical",
        "device": str(device),
        "omniplan_model": omni_meta.get("name", "AIO M.2.30M.OmniPlan"),
        "seed_audit": _BENCH_V2_SEED_AUDIT,
        "archived_v1_tracks": ARCHIVED_V1_TRACKS,
        "archived_v1_raw_only": ARCHIVED_V1_RAW_ONLY,
        "tracks": locked_tracks,
        "static_mpc_tracks": {
            k: {"bench_score": v["bench_score"], "safe_pct": v["safe_pct"]} for k, v in mpc_tracks.items()
        },
        "composite_11_track": composite,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    _ = dumps_strict(payload)
    return payload


def _is_score_vs_j_divergent(
    score_a: Optional[float],
    score_b: Optional[float],
    mean_j_a: Optional[float],
    mean_j_b: Optional[float],
    *,
    eps: float = 1e-9,
) -> tuple[bool, str]:
    """Flag when official 0-100 score (higher is better) and mean raw loss J (lower is better) disagree."""
    if score_a is None or score_b is None or mean_j_a is None or mean_j_b is None:
        return False, ""
    ds = float(score_b) - float(score_a)
    dj = float(mean_j_b) - float(mean_j_a)
    tol = float(eps)
    if ds > tol and dj > tol:
        return True, "SCORE_UP_J_WORSE"
    if ds < -tol and dj < -tol:
        return True, "SCORE_DOWN_J_BETTER"
    return False, ""


def summarize_track_report(
    losses: Sequence[Optional[float]] | np.ndarray,
    hold_losses: Sequence[float] | np.ndarray,
    oracle_losses: Sequence[float] | np.ndarray,
    *,
    safe: Optional[Sequence[Optional[bool]]] = None,
    tau_floor: Optional[float] = None,
    track: str = "",
    controller: str = "",
) -> dict[str, Any]:
    """Summarize one track with official 0-100 score, raw mean J, worst-10% raw recovery, and safety (Issue #731).

    Preserves the exact locked per-unit `0-100` scoring formula while exposing untruncated
    `worst_10pct_raw_recovery` (mean of the worst `max(1, ceil(0.10 * n))` raw recovery scores
    before clamping) and `mean_raw_loss` side by side.
    """
    raw_losses = list(losses)
    h_full = [float(x) for x in hold_losses]
    o_full = [float(x) for x in oracle_losses]
    n_total = len(h_full)
    if len(raw_losses) != n_total or len(o_full) != n_total or n_total == 0:
        raise ValueError(
            f"Mismatched or empty track vectors: len(losses)={len(raw_losses)}, "
            f"len(hold)={n_total}, len(oracle)={len(o_full)}"
        )
    if safe is not None and len(safe) != n_total:
        raise ValueError(f"Mismatched safe vector length: {len(safe)} vs {n_total}")

    valid_idx = [i for i, v in enumerate(raw_losses) if v is not None]
    tf = compute_tau_floor(h_full, o_full) if tau_floor is None else max(float(tau_floor), 1e-9)
    if not valid_idx:
        return {
            "track": str(track),
            "controller": str(controller),
            "n_units": 0,
            "n_units_total": n_total,
            "is_subset": True,
            "bench_score": None,
            "mean_raw_loss": None,
            "mean_loss": None,
            "worst_10pct_raw_recovery": None,
            "worst_10pct_k": 0,
            "worst10": None,
            "safe_pct": None,
            "n_fail_or_trip": None,
            "tau_floor": round(float(tf), 6),
            "per_unit_loss": [None] * n_total,
            "per_unit_score": [None] * n_total,
            "per_unit_raw_score": [None] * n_total,
        }

    c_v = np.asarray([float(raw_losses[i]) for i in valid_idx], dtype=np.float64)
    h_v = np.asarray([h_full[i] for i in valid_idx], dtype=np.float64)
    o_v = np.asarray([o_full[i] for i in valid_idx], dtype=np.float64)
    raw_s, shaped_s, _ = per_unit_recovery(c_v, h_v, o_v, tau_floor=tf)
    bounded_s = np.clip(shaped_s, BENCH_V2_SCORE_MIN, BENCH_V2_SCORE_MAX)

    score_exact = float(np.mean(bounded_s))
    mean_j_exact = float(np.mean(c_v))
    w10_ceil = worst_10pct_raw_recovery(raw_s)
    w10_k = max(1, int(math.ceil(0.10 * raw_s.size)))
    w10_h5 = worst_k_mean(raw_s, 0.1)

    safe_pct: Optional[float] = None
    n_fail_trip: Optional[int] = None
    if safe is not None:
        s_v = [bool(safe[i]) for i in valid_idx if safe[i] is not None]
        if len(s_v) == len(valid_idx):
            safe_pct = round(100.0 * float(np.mean([1.0 if s else 0.0 for s in s_v])), 2)
            n_fail_trip = int(sum(0 if s else 1 for s in s_v))

    per_u_loss: list[Optional[float]] = [None] * n_total
    per_u_score: list[Optional[float]] = [None] * n_total
    per_u_raw: list[Optional[float]] = [None] * n_total
    for pos, idx in enumerate(valid_idx):
        per_u_loss[idx] = round(float(c_v[pos]), 6)
        per_u_score[idx] = round(float(bounded_s[pos]), 6)
        per_u_raw[idx] = round(float(raw_s[pos]), 6)

    return {
        "track": str(track),
        "controller": str(controller),
        "n_units": len(valid_idx),
        "n_units_total": n_total,
        "is_subset": len(valid_idx) < n_total,
        "bench_score": round(score_exact, 6),
        "mean_raw_loss": round(mean_j_exact, 6),
        "mean_loss": round(mean_j_exact, 6),
        "worst_10pct_raw_recovery": round(w10_ceil, 6),
        "worst_10pct_k": w10_k,
        "worst10": round(w10_h5, 6),
        "safe_pct": safe_pct,
        "n_fail_or_trip": n_fail_trip,
        "tau_floor": round(float(tf), 6),
        "per_unit_loss": per_u_loss,
        "per_unit_score": per_u_score,
        "per_unit_raw_score": per_u_raw,
    }


def compare_track_controllers(
    losses_a: Sequence[Optional[float]] | np.ndarray,
    losses_b: Sequence[Optional[float]] | np.ndarray,
    hold_losses: Sequence[float] | np.ndarray,
    oracle_losses: Sequence[float] | np.ndarray,
    *,
    safe_a: Optional[Sequence[Optional[bool]]] = None,
    safe_b: Optional[Sequence[Optional[bool]]] = None,
    tau_floor: Optional[float] = None,
    track: str = "",
    controller_a: str = "A",
    controller_b: str = "B",
    tie_tol: float = 1e-9,
    divergence_eps: float = 1e-9,
) -> dict[str, Any]:
    """Side-by-side Issue #731 comparison of controller B vs baseline A on identical locked units.

    Reports official per-unit `0-100` score, `mean_raw_loss` (J), `worst_10pct_raw_recovery`
    (worst `ceil(10%)` untruncated raw recovery), safety/fail counts, per-unit `wins/losses/ties`,
    and explicitly flags `score_vs_j_divergent: bool` whenever `score_B > score_A` while
    `mean_J_B > mean_J_A` (or vice versa).
    """
    la = list(losses_a)
    lb = list(losses_b)
    h_full = [float(x) for x in hold_losses]
    o_full = [float(x) for x in oracle_losses]
    n_total = len(h_full)
    if not (len(la) == len(lb) == n_total and n_total > 0):
        raise ValueError(
            f"Mismatched or empty comparison vectors: len(a)={len(la)}, len(b)={len(lb)}, "
            f"len(hold)={n_total}, len(oracle)={len(o_full)}"
        )
    if safe_a is not None and len(safe_a) != n_total:
        raise ValueError(f"Mismatched safe_a length: {len(safe_a)} vs {n_total}")
    if safe_b is not None and len(safe_b) != n_total:
        raise ValueError(f"Mismatched safe_b length: {len(safe_b)} vs {n_total}")

    tf = compute_tau_floor(h_full, o_full) if tau_floor is None else max(float(tau_floor), 1e-9)
    common_idx = [i for i in range(n_total) if la[i] is not None and lb[i] is not None]
    if not common_idx:
        return {
            "track": str(track),
            "controller_a": str(controller_a),
            "controller_b": str(controller_b),
            "comparable": False,
            "n_units": 0,
            "n_units_total": n_total,
            "is_subset": True,
            "tau_floor": round(float(tf), 6),
            "score_a": None,
            "score_b": None,
            "delta_score": None,
            "mean_raw_loss_a": None,
            "mean_raw_loss_b": None,
            "delta_mean_raw_loss": None,
            "worst_10pct_raw_recovery_a": None,
            "worst_10pct_raw_recovery_b": None,
            "delta_worst_10pct_raw_recovery": None,
            "safe_pct_a": None,
            "safe_pct_b": None,
            "delta_safe_pct": None,
            "n_fail_or_trip_a": None,
            "n_fail_or_trip_b": None,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "score_vs_j_divergent": False,
            "divergence_note": "",
        }

    ca = np.asarray([float(la[i]) for i in common_idx], dtype=np.float64)
    cb = np.asarray([float(lb[i]) for i in common_idx], dtype=np.float64)
    hc = np.asarray([h_full[i] for i in common_idx], dtype=np.float64)
    oc = np.asarray([o_full[i] for i in common_idx], dtype=np.float64)
    sa_sub = [safe_a[i] for i in common_idx] if safe_a is not None else None
    sb_sub = [safe_b[i] for i in common_idx] if safe_b is not None else None

    sum_a = summarize_track_report(
        ca, hc, oc, safe=sa_sub, tau_floor=tf, track=track, controller=controller_a
    )
    sum_b = summarize_track_report(
        cb, hc, oc, safe=sb_sub, tau_floor=tf, track=track, controller=controller_b
    )

    raw_a, shaped_a, _ = per_unit_recovery(ca, hc, oc, tau_floor=tf)
    raw_b, shaped_b, _ = per_unit_recovery(cb, hc, oc, tau_floor=tf)
    sc_a_exact = float(np.mean(np.clip(shaped_a, BENCH_V2_SCORE_MIN, BENCH_V2_SCORE_MAX)))
    sc_b_exact = float(np.mean(np.clip(shaped_b, BENCH_V2_SCORE_MIN, BENCH_V2_SCORE_MAX)))
    mj_a_exact = float(np.mean(ca))
    mj_b_exact = float(np.mean(cb))
    w10_a_exact = worst_10pct_raw_recovery(raw_a)
    w10_b_exact = worst_10pct_raw_recovery(raw_b)

    # Head-to-head per-unit wins/losses/ties (B relative to A on exact unit loss J: lower is better)
    diff_u = cb - ca
    wins = int(np.sum(diff_u < -float(tie_tol)))
    losses_cnt = int(np.sum(diff_u > float(tie_tol)))
    ties = int(len(common_idx) - wins - losses_cnt)

    divergent, div_note = _is_score_vs_j_divergent(
        sc_a_exact, sc_b_exact, mj_a_exact, mj_b_exact, eps=divergence_eps
    )
    delta_safe = (
        round(float(sum_b["safe_pct"]) - float(sum_a["safe_pct"]), 2)
        if (sum_a["safe_pct"] is not None and sum_b["safe_pct"] is not None)
        else None
    )

    return {
        "track": str(track),
        "controller_a": str(controller_a),
        "controller_b": str(controller_b),
        "comparable": True,
        "n_units": len(common_idx),
        "n_units_total": n_total,
        "is_subset": len(common_idx) < n_total,
        "tau_floor": round(float(tf), 6),
        "score_a": round(sc_a_exact, 6),
        "score_b": round(sc_b_exact, 6),
        "delta_score": round(sc_b_exact - sc_a_exact, 6),
        "mean_raw_loss_a": round(mj_a_exact, 6),
        "mean_raw_loss_b": round(mj_b_exact, 6),
        "delta_mean_raw_loss": round(mj_b_exact - mj_a_exact, 6),
        "worst_10pct_raw_recovery_a": round(w10_a_exact, 6),
        "worst_10pct_raw_recovery_b": round(w10_b_exact, 6),
        "delta_worst_10pct_raw_recovery": round(w10_b_exact - w10_a_exact, 6),
        "safe_pct_a": sum_a["safe_pct"],
        "safe_pct_b": sum_b["safe_pct"],
        "delta_safe_pct": delta_safe,
        "n_fail_or_trip_a": sum_a["n_fail_or_trip"],
        "n_fail_or_trip_b": sum_b["n_fail_or_trip"],
        "wins": wins,
        "losses": losses_cnt,
        "ties": ties,
        "score_vs_j_divergent": divergent,
        "divergence_note": div_note,
        "summary_a": sum_a,
        "summary_b": sum_b,
    }


def compare_bench_v2_reports(
    report_a: Mapping[str, Any],
    report_b: Mapping[str, Any],
    *,
    name_a: Optional[str] = None,
    name_b: Optional[str] = None,
    tie_tol: float = 1e-9,
    divergence_eps: float = 1e-9,
) -> dict[str, Any]:
    """Compare two `run_bench_v2` reports track-by-track with Issue #731 score-vs-J divergence audit."""
    ctl_a = str(name_a or (report_a.get("controller") or {}).get("name") or report_a.get("mode") or "A")
    ctl_b = str(name_b or (report_b.get("controller") or {}).get("name") or report_b.get("mode") or "B")
    tracks_a = report_a.get("tracks") or {}
    tracks_b = report_b.get("tracks") or {}

    ordered_names = [t for t in V2_ALL_11_TRACKS if t in tracks_a and t in tracks_b]
    for t in tracks_a:
        if t in tracks_b and t not in ordered_names:
            ordered_names.append(t)

    per_track: dict[str, dict[str, Any]] = {}
    divergent_tracks: list[str] = []
    for tname in ordered_names:
        ta = tracks_a[tname]
        tb = tracks_b[tname]
        h_l = ta.get("hold_losses") or tb.get("hold_losses")
        o_l = ta.get("oracle_losses") or tb.get("oracle_losses")
        la = ta.get("per_unit_loss")
        lb = tb.get("per_unit_loss")
        if (
            isinstance(h_l, Sequence)
            and isinstance(o_l, Sequence)
            and isinstance(la, Sequence)
            and isinstance(lb, Sequence)
            and len(h_l) == len(o_l) == len(la) == len(lb) > 0
        ):
            cmp_t = compare_track_controllers(
                la,
                lb,
                h_l,
                o_l,
                safe_a=ta.get("per_unit_safe"),
                safe_b=tb.get("per_unit_safe"),
                tau_floor=ta.get("tau_floor", tb.get("tau_floor")),
                track=tname,
                controller_a=ctl_a,
                controller_b=ctl_b,
                tie_tol=tie_tol,
                divergence_eps=divergence_eps,
            )
        else:
            sc_a = ta.get("bench_score")
            sc_b = tb.get("bench_score")
            mj_a = ta.get("mean_raw_loss", ta.get("mean_loss"))
            mj_b = tb.get("mean_raw_loss", tb.get("mean_loss"))
            w10_a = ta.get("worst_10pct_raw_recovery", ta.get("worst10"))
            w10_b = tb.get("worst_10pct_raw_recovery", tb.get("worst10"))
            sf_a = ta.get("safe_pct")
            sf_b = tb.get("safe_pct")
            div, note = _is_score_vs_j_divergent(sc_a, sc_b, mj_a, mj_b, eps=divergence_eps)
            cmp_t = {
                "track": tname,
                "controller_a": ctl_a,
                "controller_b": ctl_b,
                "comparable": (sc_a is not None and sc_b is not None) or (mj_a is not None and mj_b is not None),
                "n_units": ta.get("n_units") or ta.get("n_cases") or 0,
                "n_units_total": ta.get("n_units") or ta.get("n_cases") or 0,
                "is_subset": False,
                "tau_floor": ta.get("tau_floor"),
                "score_a": None if sc_a is None else round(float(sc_a), 6),
                "score_b": None if sc_b is None else round(float(sc_b), 6),
                "delta_score": (round(float(sc_b) - float(sc_a), 6) if (sc_a is not None and sc_b is not None) else None),
                "mean_raw_loss_a": None if mj_a is None else round(float(mj_a), 6),
                "mean_raw_loss_b": None if mj_b is None else round(float(mj_b), 6),
                "delta_mean_raw_loss": (round(float(mj_b) - float(mj_a), 6) if (mj_a is not None and mj_b is not None) else None),
                "worst_10pct_raw_recovery_a": None if w10_a is None else round(float(w10_a), 6),
                "worst_10pct_raw_recovery_b": None if w10_b is None else round(float(w10_b), 6),
                "delta_worst_10pct_raw_recovery": (
                    round(float(w10_b) - float(w10_a), 6) if (w10_a is not None and w10_b is not None) else None
                ),
                "safe_pct_a": sf_a,
                "safe_pct_b": sf_b,
                "delta_safe_pct": (round(float(sf_b) - float(sf_a), 2) if (sf_a is not None and sf_b is not None) else None),
                "n_fail_or_trip_a": None,
                "n_fail_or_trip_b": None,
                "wins": None,
                "losses": None,
                "ties": None,
                "score_vs_j_divergent": div,
                "divergence_note": note,
            }
        per_track[tname] = cmp_t
        if cmp_t["score_vs_j_divergent"]:
            divergent_tracks.append(tname)

    return {
        "controller_a": ctl_a,
        "controller_b": ctl_b,
        "tracks": per_track,
        "any_score_vs_j_divergent": bool(divergent_tracks),
        "divergent_tracks": divergent_tracks,
    }


def format_bench_v2_comparison(comparison: Mapping[str, Any]) -> str:
    """Render a side-by-side Issue #731 A-vs-B track audit table highlighting score-vs-J divergence."""
    ctl_a = str(comparison.get("controller_a", "A"))
    ctl_b = str(comparison.get("controller_b", "B"))
    tracks = comparison.get("tracks") or {}

    def _f(v: Any, prec: int = 2, signed: bool = False, suffix: str = "") -> str:
        if v is None:
            return "—"
        fv = float(v)
        if abs(fv) < 5e-7:
            fv = 0.0
        fmt = f"{fv:+.{prec}f}" if signed else f"{fv:.{prec}f}"
        return f"{fmt}{suffix}"

    lines = [
        f"=== AIOGym Bench v2 Side-by-Side Audit (#731) | A={ctl_a} vs B={ctl_b} ===",
        (
            f"{'Track':<24} {'N':>4} {'ScoreA':>8} {'ScoreB':>8} {'dScore':>8} "
            f"{'MeanJ_A':>9} {'MeanJ_B':>9} {'dMeanJ':>9} {'W10%_A':>8} {'W10%_B':>8} "
            f"{'SafeA/B':>13} {'W/L/T':>10} {'Audit':<18}"
        ),
        "-" * 145,
    ]
    for tname, row in tracks.items():
        n_s = str(row.get("n_units") if row.get("n_units") is not None else "—")
        if row.get("is_subset") and row.get("n_units_total"):
            n_s = f"{row['n_units']}/{row['n_units_total']}"
        sf_a = _f(row.get("safe_pct_a"), 1, suffix="%") if row.get("safe_pct_a") is not None else "—"
        sf_b = _f(row.get("safe_pct_b"), 1, suffix="%") if row.get("safe_pct_b") is not None else "—"
        w, lo, ti = row.get("wins"), row.get("losses"), row.get("ties")
        wlt = f"{w}/{lo}/{ti}" if (w is not None and lo is not None and ti is not None) else "—"
        flag = f"SCORE!=J({row.get('divergence_note') or 'DIV'})" if row.get("score_vs_j_divergent") else "ok"
        lines.append(
            f"{str(tname):<24} {n_s:>4} "
            f"{_f(row.get('score_a'), 2):>8} {_f(row.get('score_b'), 2):>8} {_f(row.get('delta_score'), 2, signed=True):>8} "
            f"{_f(row.get('mean_raw_loss_a'), 4):>9} {_f(row.get('mean_raw_loss_b'), 4):>9} "
            f"{_f(row.get('delta_mean_raw_loss'), 4, signed=True):>9} "
            f"{_f(row.get('worst_10pct_raw_recovery_a'), 2):>8} {_f(row.get('worst_10pct_raw_recovery_b'), 2):>8} "
            f"{f'{sf_a}/{sf_b}':>13} {wlt:>10} {flag:<18}"
        )
    lines.append("-" * 145)
    div_tracks = list(comparison.get("divergent_tracks") or [])
    if div_tracks:
        lines.append(f"WARNING [score_vs_j_divergent=True]: score and mean raw J disagree on {', '.join(div_tracks)}")
    else:
        lines.append("Audit: score_vs_j_divergent=False across all compared tracks.")
    return "\n".join(lines) + "\n"


def format_bench_v2_summary(doc: Mapping[str, Any]) -> str:
    """Format a crisp human-readable 11-track AIOGym Bench v2 table with Issue #731 & #808 provenance/audit."""
    comp = doc.get("composite_11_track") or {}
    tracks_11 = comp.get("tracks") or {}
    raw_tracks = doc.get("tracks") or {}
    refs_meta = doc.get("refs_meta") if isinstance(doc.get("refs_meta"), Mapping) else {}
    ctl_name = comp.get("controller") or (doc.get("controller") or {}).get("name", "candidate")

    def _fmt(v: Any, prec: int = 2, suffix: str = "", signed: bool = False) -> str:
        if v is None:
            return "—"
        fv = float(v)
        if abs(fv) < 5e-7:
            fv = 0.0
        fmt = f"{fv:+.{prec}f}" if signed else f"{fv:.{prec}f}"
        return f"{fmt}{suffix}"

    eval_src = comp.get("evaluated_v2_source") or (
        "locked_refs" if doc.get("schema") == BENCH_V2_REFS_SCHEMA else "live_rerun"
    )
    ref_src = comp.get("static_mpc_ref_source") or refs_meta.get("static_mpc_ref_source")
    if not ref_src:
        ref_src = (
            "locked_refs"
            if (
                doc.get("schema") == BENCH_V2_REFS_SCHEMA
                or any((tracks_11.get(k) or {}).get("static_mpc_score") is not None for k in V2_NEW_TRACKS)
            )
            else "none"
        )
    paired_src = comp.get("paired_stats_static_mpc_source") or refs_meta.get("paired_stats_static_mpc_source")
    if not paired_src:
        paired_src = (
            ref_src
            if any((tracks_11.get(k) or {}).get("static_mpc_score") is not None for k in V2_NEW_TRACKS)
            else "v1_archived_only"
        )

    eval_tags: list[str] = [str(eval_src)]
    if doc.get("mode"):
        eval_tags.append(f"mode={doc['mode']}")
    if doc.get("device"):
        eval_tags.append(f"device={doc['device']}")
    ref_tags: list[str] = ["v1=v1_archived", f"v2={ref_src}"]
    if refs_meta.get("device"):
        ref_tags.append(f"ref_device={refs_meta['device']}")
    if refs_meta.get("sha256"):
        ref_tags.append(f"sha256={str(refs_meta['sha256'])[:12]}")

    lines = [
        f"=== AIOGym Bench v2 (11-Track Unified 0-100 Ruler) | controller={ctl_name} ===",
        f"Sources: Eval columns = {', '.join(eval_tags)} | RefMPC columns = {', '.join(ref_tags)}",
        (
            f"{'Track':<28} {'Era':<6} {'N':>4} {'Score':>8} {'MeanJ':>9} {'W10%Rec':>9} {'Safe%':>8} "
            f"{'RefMPC':>8} {'RefMPC J':>9} {'RefMPC%':>9} {'Audit':<10}"
        ),
        "-" * 119,
    ]
    divergent_vs_mpc: list[str] = []
    for tname in V2_ALL_11_TRACKS:
        row = tracks_11.get(tname) or {}
        tr_doc = raw_tracks.get(tname) if isinstance(raw_tracks, Mapping) else None
        era = "v1" if str(row.get("era", "")).startswith("v1") else "v2"
        n_str = str(row.get("n_units") or "—")

        mean_j = row.get("mean_raw_loss")
        w10_rec = row.get("worst_10pct_raw_recovery")
        mpc_j = row.get("static_mpc_mean_raw_loss")
        if isinstance(tr_doc, Mapping):
            if mean_j is None:
                mean_j = tr_doc.get("mean_raw_loss", tr_doc.get("mean_loss"))
            if mean_j is None:
                om_l = tr_doc.get("omniplan_losses")
                if isinstance(om_l, Sequence) and om_l and all(x is not None for x in om_l):
                    mean_j = round(float(np.mean([float(x) for x in om_l])), 6)
            if w10_rec is None:
                w10_rec = tr_doc.get("worst_10pct_raw_recovery", tr_doc.get("worst10"))
            if w10_rec is None:
                om_l = tr_doc.get("omniplan_losses")
                h_l, o_l = tr_doc.get("hold_losses"), tr_doc.get("oracle_losses")
                if (
                    isinstance(om_l, Sequence)
                    and isinstance(h_l, Sequence)
                    and isinstance(o_l, Sequence)
                    and len(om_l) == len(h_l) == len(o_l) > 0
                    and all(x is not None for x in om_l)
                ):
                    w10_rec = score_per_unit_v2(
                        [float(x) for x in om_l], h_l, o_l, tau_floor=tr_doc.get("tau_floor")
                    )["worst_10pct_raw_recovery"]
            if mpc_j is None:
                mp_l = tr_doc.get("static_mpc_losses")
                if isinstance(mp_l, Sequence) and mp_l and all(x is not None for x in mp_l):
                    mpc_j = round(float(np.mean([float(x) for x in mp_l])), 6)

        div, _ = _is_score_vs_j_divergent(row.get("static_mpc_score"), row.get("score"), mpc_j, mean_j)
        if div:
            divergent_vs_mpc.append(tname)
        audit_tag = "SCORE!=J" if div else ("ok" if (mean_j is not None and mpc_j is not None) else "—")

        lines.append(
            f"{str(row.get('label', tname)):<28} {era:<6} {n_str:>4} "
            f"{_fmt(row.get('score')):>8} {_fmt(mean_j, 4):>9} {_fmt(w10_rec):>9} {_fmt(row.get('safe_pct'), suffix='%'):>8} "
            f"{_fmt(row.get('static_mpc_score')):>8} {_fmt(mpc_j, 4):>9} "
            f"{_fmt(row.get('static_mpc_safe_pct'), suffix='%'):>9} {audit_tag:<10}"
        )
    lines.append("-" * 119)
    lines.append(f"v1_core_6_mean           : {_fmt(comp.get('v1_core_6_mean'))} (RefMPC: {_fmt(comp.get('v1_core_6_mpc_mean'))})")
    lines.append(f"v2_new_5_mean            : {_fmt(comp.get('v2_new_5_mean'))}")
    lines.append(f"v2_overall_11_mean       : {_fmt(comp.get('v2_overall_11_mean'))}")
    lines.append(
        f"mpc_comparable_mean ({comp.get('mpc_comparable_count', 0)}t): "
        f"Eval={_fmt(comp.get('aio_on_mpc_comparable_mean'))} vs RefMPC={_fmt(comp.get('mpc_comparable_mean'))} "
        f"[paired_stats_source={paired_src}]"
    )
    lines.append(
        f"static_mpc_ref_source    : {ref_src} (v1=v1_archived, v2={ref_src}; paired_stats={paired_src})"
    )
    if divergent_vs_mpc:
        lines.append(f"score_vs_j_divergent     : {', '.join(divergent_vs_mpc)} (evaluated vs Static-MPC locked ref)")

    repro = doc.get("static_mpc_repro_audit")
    if isinstance(repro, Mapping) and isinstance(repro.get("tracks"), Mapping) and repro["tracks"]:
        lines.append(
            f"Static-MPC live rerun ({repro.get('evaluated_device')}) vs locked refs ({repro.get('reference_device')}) "
            f"per-unit audit [paired_stats={repro.get('paired_stats_static_mpc_source', paired_src)}]:"
        )
        for tname, trow in repro["tracks"].items():
            parts = [
                f"{trow.get('n_comparable_units', 0):>2}/{trow.get('n_units_total', 0)} units"
            ]
            if trow.get("delta_score") is not None:
                parts.append(f"dScore={_fmt(trow.get('delta_score'), 4, signed=True)}")
            if trow.get("delta_mean_raw_loss") is not None:
                parts.append(f"dMeanJ={_fmt(trow.get('delta_mean_raw_loss'), 6, signed=True)}")
            if trow.get("max_abs_unit_diff") is not None and trow.get("max_abs_unit_idx") is not None:
                parts.append(
                    f"max|dJ|={_fmt(trow.get('max_abs_unit_diff'), 6)} @ unit {trow['max_abs_unit_idx']} "
                    f"(live={_fmt(trow.get('max_abs_unit_live_loss'), 6)} vs "
                    f"locked={_fmt(trow.get('max_abs_unit_locked_loss'), 6)})"
                )
            if trow.get("mean_abs_unit_diff") is not None:
                parts.append(f"mean|dJ|={_fmt(trow.get('mean_abs_unit_diff'), 6)}")
            lines.append(f"  {tname:<24}: " + " | ".join(parts))
    return "\n".join(lines) + "\n"


__all__ = [
    "ARCHIVED_V1_RAW_ONLY",
    "ARCHIVED_V1_TRACKS",
    "BENCH_V2_BATCH_DIGEST_V1",
    "BENCH_V2_BATCH_DIGEST_V2",
    "BENCH_V2_REFS_PATH",
    "BENCH_V2_REFS_SCHEMA",
    "BENCH_V2_SCHEMA",
    "BENCH_V2_SCORE_MAX",
    "BENCH_V2_SCORE_MIN",
    "BENCH_V2_SEED_MAX",
    "BENCH_V2_SEED_MIN",
    "SISO_V2_CATEGORIES",
    "V1_CORE_6_TRACKS",
    "V2_ALL_11_TRACKS",
    "V2_NEW_5_TRACKS",
    "V2_NEW_TRACKS",
    "audit_static_mpc_reproduction",
    "build_bench_v2_composite_summary",
    "build_invariance_adaptation_cases",
    "build_locked_bench_v2_refs",
    "build_scale_invariance_n48_cases",
    "build_siso_1x1_units",
    "build_wired_cascade_12x5_batch",
    "collect_all_bench_v2_seeds",
    "compare_bench_v2_reports",
    "compare_track_controllers",
    "compute_track_batch_sha256",
    "compute_wired_track_batch_sha256",
    "evaluate_invariance_adaptation_v2",
    "evaluate_scale_invariance_n48",
    "evaluate_siso_1x1",
    "evaluate_wired_cascade_12x5",
    "extract_locked_static_mpc_v2_tracks",
    "format_bench_v2_comparison",
    "format_bench_v2_summary",
    "load_bench_v2_controller",
    "load_bench_v2_refs",
    "resolve_device",
    "run_bench_v2",
    "score_per_unit_v2",
    "summarize_track_report",
    "track_batch_digest_version",
    "verify_bench_v2_seed_disjointness",
    "worst_10pct_raw_recovery",
]
