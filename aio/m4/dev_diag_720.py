"""Pure-DEV 720-Step Time-Sliced, Event-Aligned & Equal-Budget Blind Diagnostic Suite for AIO M.4/M.5.

Provides deterministic, single-factor controlled ablations across 7 strictly DEV-only suites
(100% disjoint from all frozen 8-track AIOGym-Bench evaluation packs, seeds, and the 20 frozen
mechanistic evaluation plants `mech-heldout` + `mech-industrial`):

  1. `dev-linear-12x5`       (n=16, 720 steps): mixed self-regulating + integrating + RHP + long-delay + stiff-zone CVs
  2. `dev-linear-24x10`      (n=8,  720 steps): large MIMO scaling check
  3. `dev-linear-48x20`      (n=4,  720 steps): plantwide scale-dilution check
  4. `dev-wired-normal-12x5` (n=16, 720 steps): normal non-fault plants compiled via `compile_work_order` across
                                                `direct_actuator`, `built_in_sp`, `outer_pi_sp` & physically feasible `mixed`
  5. `dev-fault-12x5`        (n=8,  720 steps): freeze/dropout/drift/stick/slew_degrade + wired `AuthScheduleSpec`
  6. `dev-mech-train6`       (n=6,  720 steps): 6 representative training-domain mechanistic plants
  7. `dev-blind-12x5`        (n=16, 720 steps): 4-arm equal-action-budget blind counterfactual (`prior=none`)

Strict zero-cheating & observability guarantees:
  - Controllers are evaluated strictly through the public `obs` interface (`PublicController`:
    `reset(spec)` + `act(obs)`), rejecting any controller marked `PRIVILEGED = True`.
  - Internal simulated stem movement `|Δxv| / slew` (`actuator_tv`) and wired per-port
    `sp_tv`, `drive_cmd_tv`, `actual_actuator_tv` are measured exclusively inside the simulator
    harness and NEVER leaked to the controller. Unmodeled port fields are reported as `None`
    rather than fabricated.
  - JSON outputs conform to `schema = "aio-dev-720-diag/1.0"` and strict RFC-8259 (`allow_nan=False`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union
import warnings

import numpy as np
import torch

from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.eval_envs import DEV_CASES, EVAL_CASES, classify_seed_band
from aio.m4.hflash_arena import FROZEN_EVAL_PLANTS
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.runner import PublicController, _normalize_action
from hflash.bench.scale import compute_tau_floor, per_unit_recovery, smooth_negative_floor
from hflash.bench.suites import (
    MECH_HELDOUT_FAMILIES,
    MECH_INDUSTRIAL_FAMILIES,
    SUITES as HFLASH_BENCH_SUITES,
)
from hflash.control.oracle import compute_batch_sha256
from hflash.core.step import observe, reset, step
from hflash.core.types import HORIZON, L_FAIL, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech
from hflash.plants.registry import get_plant, list_plants
from hflash.protocol.obs import Obs, PublicSpec, unpermute_action
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    IN_FLIGHT_POLICY_NAMES,
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_NAMES,
    ROLE_OUTER_PI_SP,
    AuthScheduleSpec,
    ChannelWiringSpec,
    ReadbackSpec,
    compile_wiring_recipe,
    inspect_batch_port_capabilities,
)
from hflash.work_order import (
    HflashWorkOrder,
    WorkOrderRecipe,
    _derive_inner_pi_params,
    _extract_unit_pv_info,
    compile_work_order,
    resolve_mv_physical_write_point,
)

# ==============================================================================
# Constants, Seed Band, & Strict Anti-Overfit Disjointness Registry
# ==============================================================================
SCHEMA_VERSION: str = "aio-dev-720-diag/1.0"
DEFAULT_STEPS: int = HORIZON  # 720

CANONICAL_WINDOWS_720: tuple[tuple[str, int, int], ...] = (
    ("0-96", 0, 96),
    ("96-192", 96, 192),
    ("192-384", 192, 384),
    ("384-720", 384, 720),
)

# Dedicated DEV diagnostic seed band strictly inside [M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE) =
# [850_000_000, 950_000_000):
#   - classify_seed_band(seed) == "dev"
#   - strictly outside training seeds [10_000_000, 799_999_999]
#   - strictly outside frozen H5 bench suites [500_000, 600_000] & val_slices [2_000_000, 2_020_000]
#   - strictly outside M.4 eval seeds [950_000_000, +inf)
#   - strictly disjoint from DEV_CASES (850_000_000+), train.py Hflash dev-val (850_710_101..107),
#     and M4_DEV_SELECTION_OFFSET (875_000_000+).
DEV_DIAG_SEED_BASE: int = M4_DEV_SEED_BASE + 70_720_000  # 920_720_000

# Exact 20 frozen evaluation mechanistic plants (14 mech-heldout + 6 mech-industrial)
HFLASH_EVAL_MECH_PLANTS: frozenset[str] = (
    frozenset(MECH_HELDOUT_FAMILIES) | frozenset(MECH_INDUSTRIAL_FAMILIES)
)

# 6 representative strictly training-domain mechanistic plants (`split="train"`, `heldout=False`, MIT)
# spanning CSTR direct drive, quadruple tank (RHP), mixing cascade, exothermic CSTR with inner PI & trip,
# evaporator/flash separation (integrating level), and divided-wall distillation column.
DEV_MECH_TRAIN6_PLANTS: tuple[str, ...] = (
    "exothermic_cstr_direct",
    "qtank",
    "mixing_tank_cascade",
    "excstr",
    "evap",
    "petlyuk_dwcol",
)

# Linear family mix ensuring self-regulating + integrating + RHP + long-delay + stiff-zone + step shocks
DEV_LINEAR_MIX_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "long_delay_rhp",
    "boundary_park",
    "step_load_shock",
)

# Known train.py Hflash dev-val seeds (keep disjoint as well)
_TRAIN_HFLASH_DEV_SEEDS: frozenset[int] = frozenset(
    M4_DEV_SEED_BASE + 710_101 + i for i in range(7)
)


@dataclass(frozen=True)
class DevDiagSuiteSpec:
    """Declarative specification for one pure-DEV 720-step diagnostic suite."""

    name: str
    kind: Literal["linear_mixed", "wired_normal", "fault_wired", "mech_train6", "blind_counterfactual"]
    description: str
    dims: tuple[int, int, int, int]
    n_units: int
    seed: int
    default_steps: int = DEFAULT_STEPS
    unpaired: bool = False
    wired: bool = False
    plants: tuple[str, ...] = ()

    def sub_seeds(self) -> tuple[int, ...]:
        """All deterministic numeric seeds consumed by this suite."""
        if self.kind in ("linear_mixed", "wired_normal"):
            return tuple(self.seed + i for i in range(len(DEV_LINEAR_MIX_FAMILIES)))
        return (self.seed,)


DEV_DIAG_SUITES: dict[str, DevDiagSuiteSpec] = {
    "dev-linear-12x5": DevDiagSuiteSpec(
        name="dev-linear-12x5",
        kind="linear_mixed",
        description="Mixed self-regulating, integrating, RHP, long-delay, stiff-zone & shock 12x5 linear MIMO (DEV-only).",
        dims=(12, 5, 2, 2),
        n_units=16,
        seed=DEV_DIAG_SEED_BASE + 101,
    ),
    "dev-linear-24x10": DevDiagSuiteSpec(
        name="dev-linear-24x10",
        kind="linear_mixed",
        description="Large 24x10 MIMO scaling check across mixed linear regimes (DEV-only).",
        dims=(24, 10, 4, 4),
        n_units=8,
        seed=DEV_DIAG_SEED_BASE + 201,
    ),
    "dev-linear-48x20": DevDiagSuiteSpec(
        name="dev-linear-48x20",
        kind="linear_mixed",
        description="Plantwide 48x20 MIMO scale-dilution check across mixed linear regimes (DEV-only).",
        dims=(48, 20, 8, 8),
        n_units=4,
        seed=DEV_DIAG_SEED_BASE + 301,
    ),
    "dev-wired-normal-12x5": DevDiagSuiteSpec(
        name="dev-wired-normal-12x5",
        kind="wired_normal",
        description=(
            "Normal non-fault 12x5 linear MIMO compiled via HflashWorkOrder covering "
            "direct_actuator, built_in_sp, outer_pi_sp, and physically feasible mixed wiring (DEV-only)."
        ),
        dims=(12, 5, 2, 2),
        n_units=16,
        seed=DEV_DIAG_SEED_BASE + 701,
        wired=True,
    ),
    "dev-fault-12x5": DevDiagSuiteSpec(
        name="dev-fault-12x5",
        kind="fault_wired",
        description="Concurrent freeze/dropout/drift/stick/slew_degrade faults + wired AuthScheduleSpec revoke/recovery (DEV-only).",
        dims=(12, 5, 2, 2),
        n_units=8,
        seed=DEV_DIAG_SEED_BASE + 401,
        wired=True,
    ),
    "dev-mech-train6": DevDiagSuiteSpec(
        name="dev-mech-train6",
        kind="mech_train6",
        description="6 representative training-domain mechanistic ODE/DAE plants (0 overlap with 20 frozen eval plants).",
        dims=(12, 5, 2, 2),
        n_units=6,
        seed=DEV_DIAG_SEED_BASE + 501,
        plants=DEV_MECH_TRAIN6_PLANTS,
    ),
    "dev-blind-12x5": DevDiagSuiteSpec(
        name="dev-blind-12x5",
        kind="blind_counterfactual",
        description="Equal-action-budget 4-arm blind counterfactual (prior=none: real_history, permuted_history, no_probe, allow_probe).",
        dims=(12, 5, 2, 2),
        n_units=16,
        seed=DEV_DIAG_SEED_BASE + 601,
        unpaired=True,
    ),
}

DEFAULT_SUITE_ORDER: tuple[str, ...] = (
    "dev-linear-12x5",
    "dev-linear-24x10",
    "dev-linear-48x20",
    "dev-wired-normal-12x5",
    "dev-fault-12x5",
    "dev-mech-train6",
    "dev-blind-12x5",
)


def _frozen_bench_seeds() -> frozenset[int]:
    return frozenset(int(s.seed) for s in HFLASH_BENCH_SUITES.values())


def _is_forbidden_eval_seed(seed: int) -> Optional[str]:
    """Return a human-readable violation reason if `seed` collides with any forbidden eval/frozen band."""
    s = int(seed)
    if s in _frozen_bench_seeds():
        return f"seed {s} matches a frozen hflash.bench.suites seed"
    for lo, hi in EVAL_SEED_RANGES:
        if lo <= s <= hi:
            return f"seed {s} falls inside frozen EVAL_SEED_RANGES [{lo}, {hi}]"
    if s >= M4_EVAL_SEED_BASE:
        return f"seed {s} falls inside M4_EVAL_SEED_BASE ({M4_EVAL_SEED_BASE}+)"
    if any(int(c.seed) == s for c in EVAL_CASES):
        return f"seed {s} matches an M.4 EVAL_CASES seed"
    return None


def verify_dev_diag_disjointness() -> dict[str, Any]:
    """Assert 100% seed and mechanistic-plant disjointness from frozen eval & training packs."""
    if len(HFLASH_EVAL_MECH_PLANTS) != 20:
        raise AssertionError(
            f"Expected 20 frozen eval mechanistic plants, got {len(HFLASH_EVAL_MECH_PLANTS)}"
        )
    if HFLASH_EVAL_MECH_PLANTS != FROZEN_EVAL_PLANTS:
        raise AssertionError(
            "HFLASH_EVAL_MECH_PLANTS diverged from aio.m4.hflash_arena.FROZEN_EVAL_PLANTS"
        )

    train_mech_names = frozenset(
        p.name for p in list_plants(split="train", heldout=False, include_contrib=False)
    )
    mech_overlap = sorted(set(DEV_MECH_TRAIN6_PLANTS) & (HFLASH_EVAL_MECH_PLANTS | FROZEN_EVAL_PLANTS))
    if mech_overlap:
        raise AssertionError(f"ZERO-LEAKAGE VIOLATION: dev-mech-train6 overlaps frozen eval plants: {mech_overlap}")
    for pname in DEV_MECH_TRAIN6_PLANTS:
        if pname not in train_mech_names:
            raise AssertionError(f"Plant {pname!r} is not an eligible split='train' MIT mechanistic plant")
        info = get_plant(pname, include_contrib=False)
        if info.split != "train" or info.heldout or info.suite == "contrib_suite":
            raise AssertionError(f"Invalid DEV mechanistic plant metadata for {pname!r}: {info}")

    all_dev_seeds: list[int] = []
    seen: set[int] = set()
    existing_dev_case_seeds = frozenset(int(c.seed) for c in DEV_CASES)
    for spec in DEV_DIAG_SUITES.values():
        for s in spec.sub_seeds():
            if s in seen:
                raise AssertionError(f"Duplicate seed {s} across DEV_DIAG_SUITES")
            seen.add(s)
            all_dev_seeds.append(s)
            viol = _is_forbidden_eval_seed(s)
            if viol is not None:
                raise AssertionError(f"ZERO-LEAKAGE VIOLATION in suite {spec.name!r}: {viol}")
            if M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX:
                raise AssertionError(
                    f"Seed {s} in suite {spec.name!r} collides with M4 training seed band "
                    f"[{M4_TRAIN_SEED_MIN}, {M4_TRAIN_SEED_MAX}]"
                )
            if DEV_VAL_SEED_RANGE[0] <= s <= DEV_VAL_SEED_RANGE[1]:
                raise AssertionError(f"Seed {s} in suite {spec.name!r} collides with DEV_VAL_SEED_RANGE")
            if s in existing_dev_case_seeds or s in _TRAIN_HFLASH_DEV_SEEDS:
                raise AssertionError(f"Seed {s} in suite {spec.name!r} collides with existing M4 dev-val seeds")
            band = classify_seed_band(s)
            if band != "dev":
                raise AssertionError(f"Seed {s} in suite {spec.name!r} classified as {band!r}, expected 'dev'")

    return {
        "disjoint_from_frozen_h5_suites": True,
        "disjoint_from_frozen_eval_mech_20": True,
        "disjoint_from_m4_eval_band": True,
        "disjoint_from_m4_train_band": True,
        "seed_band": "dev",
        "seed_range": [min(all_dev_seeds), max(all_dev_seeds)],
        "n_dev_seeds": len(all_dev_seeds),
        "dev_mech_train6_plants": list(DEV_MECH_TRAIN6_PLANTS),
        "frozen_eval_mech_count": len(HFLASH_EVAL_MECH_PLANTS),
    }


# Enforce zero-leakage invariants immediately at import time.
_ANTI_OVERFIT_AUDIT: dict[str, Any] = verify_dev_diag_disjointness()


# ==============================================================================
# Strict JSON Helpers & Window Resolution
# ==============================================================================
def _clean_float(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _mean_finite(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return sum(clean) / float(len(clean))


def _compute_saturation_stats(
    valid_cnt: float,
    push_hit: float,
    pre_abs_sum: float,
    post_abs_sum: float,
) -> dict[str, Optional[float]]:
    """Compute factual pre-clip vs post-clip boundary push-out & clip-eat diagnostics over alive writable entries."""
    if valid_cnt <= 0.0:
        return {
            "boundary_push_out_rate_pct": None,
            "pre_clip_mean_abs_cmd": None,
            "post_clip_mean_abs_cmd": None,
            "clip_eat_frac_pct": None,
        }
    push_pct = 100.0 * (push_hit / valid_cnt)
    pre_mean = pre_abs_sum / valid_cnt
    post_mean = post_abs_sum / valid_cnt
    if pre_mean < 1e-12:
        clip_eat = 0.0
    else:
        clip_eat = 100.0 * (1.0 - post_mean / max(pre_mean, 1e-12))
        if -1e-9 < clip_eat < 0.0:
            clip_eat = 0.0
    return {
        "boundary_push_out_rate_pct": _clean_float(push_pct),
        "pre_clip_mean_abs_cmd": _clean_float(pre_mean),
        "post_clip_mean_abs_cmd": _clean_float(post_mean),
        "clip_eat_frac_pct": _clean_float(clip_eat),
    }


def _quantile_finite(vals: Sequence[Optional[float]], q: float) -> Optional[float]:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    pos = max(0.0, min(1.0, float(q))) * float(len(clean) - 1)
    lo = int(math.floor(pos))
    hi = min(len(clean) - 1, lo + 1)
    frac = pos - float(lo)
    return clean[lo] * (1.0 - frac) + clean[hi] * frac


def dumps_strict_json(payload: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize report strictly under RFC-8259 (`allow_nan=False`)."""
    return json.dumps(payload, indent=indent, allow_nan=False)


def resolve_time_windows(steps: int) -> tuple[list[tuple[str, str, int, int]], tuple[str, str, int, int]]:
    """Return `(four_windows, full_window)` as `(slot, label, start_tick, end_tick)` tuples.

    For `steps == 720`, returns exact canonical windows:
      - `w1`: `0-96`    (`0..96`)
      - `w2`: `96-192`  (`96..192`)
      - `w3`: `192-384` (`192..384`)
      - `w4`: `384-720` (`384..720`)
      - `full`: `0-720` (`0..720`)

    For `steps < 720` (e.g. fast smoke runs `--steps 64`), scales the 4 window cuts proportionally
    while preserving 4 contiguous non-empty slices covering `[0, steps)`.
    """
    n = int(steps)
    if n < 4:
        raise ValueError(f"steps must be >= 4 for 4-window time slicing, got {n}")
    if n == 720:
        wins = [
            ("w1", "0-96", 0, 96),
            ("w2", "96-192", 96, 192),
            ("w3", "192-384", 192, 384),
            ("w4", "384-720", 384, 720),
        ]
        full = ("full", "0-720", 0, 720)
        return wins, full
    if n > 720:
        wins = [
            ("w1", "0-96", 0, 96),
            ("w2", "96-192", 96, 192),
            ("w3", "192-384", 192, 384),
            ("w4", f"384-{n}", 384, n),
        ]
        full = ("full", f"0-{n}", 0, n)
        return wins, full

    b1 = max(1, min(n - 3, int(round(n * 96.0 / 720.0))))
    b2 = max(b1 + 1, min(n - 2, int(round(n * 192.0 / 720.0))))
    b3 = max(b2 + 1, min(n - 1, int(round(n * 384.0 / 720.0))))
    wins = [
        ("w1", f"0-{b1}", 0, b1),
        ("w2", f"{b1}-{b2}", b1, b2),
        ("w3", f"{b2}-{b3}", b2, b3),
        ("w4", f"{b3}-{n}", b3, n),
    ]
    full = ("full", f"0-{n}", 0, n)
    return wins, full


# ==============================================================================
# DEV Suite Builders
# ==============================================================================
def _stratified_counts(total: int, k: int) -> list[int]:
    base, rem = divmod(int(total), int(k))
    return [base + (1 if i < rem else 0) for i in range(int(k))]


def _compile_dev_wired_normal_batch(
    batch: ProcessBatch,
    *,
    seed: int,
) -> ProcessBatch:
    """Compile normal non-fault plants through `compile_work_order` across all 4 wiring role categories.

    Stratifies units cleanly (`u % 4`) across:
      - stratum 0 (`direct`):      `wiring_modes=("all_direct",)` -> pure `direct_actuator`
      - stratum 1 (`built_in_sp`): `wiring_modes=("native_only",)` with built-in native SP regulators -> pure `built_in_sp`
      - stratum 2 (`outer_pi_sp`): `wiring_modes=("all_sp",)` -> pure `outer_pi_sp`
      - stratum 3 (`mixed`):       `wiring_modes=("mixed_direct_sp",)` (with native SP on odd units having >=3 active MVs)
                                   -> physically feasible `mixed` (`direct_actuator+outer_pi_sp` and
                                   `built_in_sp+direct_actuator+outer_pi_sp`)
    """
    n = int(batch.n)
    nmv = int(batch.nmv)
    dev = batch.device
    caps_all = inspect_batch_port_capabilities(batch)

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
    wo_ids: dict[str, str] = {}

    for s_idx, (s_name, w_mode) in enumerate(stratum_defs):
        idx_s = stratum_indices[s_idx]
        if not idx_s:
            continue
        sub_b = batch.select_units(idx_s)
        sub_bi: dict[tuple[int, int], str] = {}
        for loc_i, orig_u in enumerate(idx_s):
            act_ports = [int(c.port_idx) for c in caps_all[orig_u] if c.active]
            if s_name == "built_in_sp":
                for p_idx in act_ports:
                    sub_bi[(loc_i, p_idx)] = "explicit_inner_pi"
                    combined_bi[(orig_u, p_idx)] = "explicit_inner_pi"
            elif s_name == "mixed" and (loc_i % 2 == 1) and len(act_ports) >= 3:
                # Include physically feasible 3-way mixed (`built_in_sp` + `direct_actuator` + `outer_pi_sp`)
                p0 = act_ports[0]
                sub_bi[(loc_i, p0)] = "explicit_inner_pi"
                combined_bi[(orig_u, p0)] = "explicit_inner_pi"

        recipe_s = WorkOrderRecipe(
            partition_family=f"dev_wired_normal:{s_name}",
            partition_topology="12x5",
            split="dev",
            wiring_modes=(w_mode,),
            period_ticks_choices=(1, 1, 2),
            delay_ticks_choices=(0, 0, 1),
            in_flight_policies=tuple(IN_FLIGHT_POLICY_NAMES),
            zero_delta_policy="no_send",
            ti_mult_range=(0.75, 1.50),
            kp_gain_frac_range=(0.35, 0.50),
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
            plan_steps=DEFAULT_STEPS,
            handover_tick=0,
            fixed_nseg=max(1, int(batch.nseg)),
            paired_diagnostic=False,
            expose_role_to_policy=True,
            readback_modes=("normal", "delayed", "stale", "none"),
            readback_delay_ticks_choices=(1, 2),
        )
        wo_s = compile_work_order(
            sub_b,
            recipe_s,
            seed=int(seed) + 100 * (s_idx + 1),
            builtin_regulators=(sub_bi if sub_bi else None),
            calm_reset=False,
        )
        wo_ids[s_name] = wo_s.work_order_id
        ws_s = wo_s.batch.wiring_spec
        assert ws_s is not None
        for loc_i, orig_u in enumerate(idx_s):
            per_unit_specs[orig_u] = tuple(ws_s.channel_specs[loc_i])
            if ws_s.readback_spec is not None:
                rb_mode[orig_u] = ws_s.readback_spec.mode[loc_i].detach().cpu()
                rb_delay[orig_u] = ws_s.readback_spec.delay_ticks[loc_i].detach().cpu()
                rb_stale[orig_u] = ws_s.readback_spec.stale_period_ticks[loc_i].detach().cpu()

    final_specs: list[tuple[ChannelWiringSpec, ...]] = []
    for u in range(n):
        sp_u = per_unit_specs[u]
        assert sp_u is not None
        final_specs.append(sp_u)

    max_d = int(rb_delay.max().item()) if rb_delay.numel() > 0 else 0
    rb_spec = ReadbackSpec(
        mode=rb_mode.to(device=dev),
        delay_ticks=rb_delay.to(device=dev),
        stale_period_ticks=rb_stale.to(device=dev),
        ring_depth=max(8, max_d + 2),
    )
    wired_batch = compile_wiring_recipe(
        batch,
        final_specs,
        builtin_regulators=(combined_bi if combined_bi else None),
        auth_schedule=None,
        readback_spec=rb_spec,
    )
    wired_batch.meta["dev_diag_wired"] = True
    wired_batch.meta["work_order_compiled"] = True
    wired_batch.meta["work_order_ids"] = wo_ids
    wired_batch.meta["wiring_strata"] = stratum_per_unit
    return wired_batch


def _attach_dev_fault_wiring(
    batch: ProcessBatch,
    *,
    steps: int,
) -> ProcessBatch:
    """Attach mixed `outer_pi_sp` + `direct_actuator` wiring and staggered `AuthScheduleSpec`."""
    caps = inspect_batch_port_capabilities(batch)
    seg0 = torch.zeros(batch.n, dtype=torch.long, device=batch.device)
    P0 = batch.params(seg0)
    t0 = batch.task(seg0, 0)
    st0 = reset(batch, calm=True)
    pm = batch.meta.get("phys_map")

    per_unit_specs: list[list[ChannelWiringSpec]] = []
    for u in range(batch.n):
        u_specs: list[ChannelWiringSpec] = []
        outer_assigned = False
        for cap in caps[u]:
            if not cap.active:
                continue
            if (not outer_assigned) and (not cap.has_builtin_regulator) and len(cap.eligible_inner_pvs) > 0:
                pv_idx, kp, ti = _derive_inner_pi_params(
                    batch, u, cap.port_idx, cap, P0=P0, st0=st0, st0_unit_idx=u
                )
                pv_unit, pv_off, pv_sc, sp_lo, sp_hi = _extract_unit_pv_info(
                    batch, u, pv_idx, pm=pm, t0=t0, yt0_u=st0.yt[u]
                )
                u_specs.append(
                    ChannelWiringSpec(
                        mv_idx=cap.port_idx,
                        physical_device_id=cap.physical_device_id,
                        write_tag=f"dev_fault.u{u}.sp_{cap.port_idx}",
                        write_unit=pv_unit,
                        role="outer_pi_sp",
                        readback_source="sp_readback",
                        inner_pv_idx=pv_idx,
                        kp=kp,
                        ti=ti,
                        sp_lo=sp_lo,
                        sp_hi=sp_hi,
                        write_offset=pv_off,
                        write_scale=pv_sc,
                    )
                )
                outer_assigned = True
            else:
                mv_unit, mv_off, mv_sc = resolve_mv_physical_write_point(
                    batch, u, cap.port_idx, cap=cap, pm=pm
                )
                u_specs.append(
                    ChannelWiringSpec(
                        mv_idx=cap.port_idx,
                        physical_device_id=cap.physical_device_id,
                        write_tag=f"dev_fault.u{u}.mv_{cap.port_idx}",
                        write_unit=mv_unit,
                        role="direct_actuator",
                        readback_source="actuator_pos",
                        write_offset=mv_off,
                        write_scale=mv_sc,
                    )
                )
        per_unit_specs.append(u_specs)

    # Staggered auth-revoke and local-manual events so every unit experiences both loss & recovery.
    active = torch.zeros((batch.n, 1, batch.nmv), dtype=torch.bool, device=batch.device)
    kind = torch.zeros((batch.n, 1), dtype=torch.long, device=batch.device)
    k0 = torch.zeros((batch.n, 1), dtype=torch.long, device=batch.device)
    dur = torch.zeros((batch.n, 1), dtype=torch.long, device=batch.device)

    for u in range(batch.n):
        act_mvs = [c.port_idx for c in caps[u] if c.active]
        if not act_mvs:
            continue
        target_mv = act_mvs[u % len(act_mvs)]
        active[u, 0, target_mv] = True
        kind[u, 0] = AUTH_EV_REVOKE if (u % 2 == 0) else AUTH_EV_LOCAL_MANUAL
        if steps >= 384:
            k0_val = 110 + (u % 4) * 35
            dur_val = 48 + (u % 3) * 16
            if k0_val + dur_val >= steps - 16:
                k0_val = max(16, steps // 4)
                dur_val = max(12, steps // 8)
        else:
            k0_lo = max(4, int(round(steps * 0.20)))
            k0_span = max(1, int(round(steps * 0.22)))
            k0_val = k0_lo + ((u * 3) % k0_span)
            dur_val = max(3, int(round(steps * 0.20)))
            if k0_val + dur_val >= steps - 2:
                dur_val = max(2, steps - k0_val - 2)
        k0[u, 0] = int(k0_val)
        dur[u, 0] = int(dur_val)

    sched = AuthScheduleSpec(active=active, kind=kind, k0=k0, dur=dur)
    wired_batch = compile_wiring_recipe(batch, per_unit_specs, auth_schedule=sched)
    wired_batch.meta["dev_diag_wired"] = True
    return wired_batch


def dev_pack_path(
    mode_key: str,
    suite_name: str,
    *,
    packs_dir: Optional[Union[Path, str]] = None,
) -> Path:
    """Return the canonical frozen `.npz` pack path for `(mode_key, suite_name)`."""
    base = Path(packs_dir) if packs_dir is not None else DEV_PACKS_DIR
    return base / str(mode_key) / f"{suite_name}.npz"


def _extract_dev_pack_meta(batch: ProcessBatch) -> dict[str, Any]:
    """Extract JSON-serializable `dev_diag_720` metadata fields to preserve in frozen `.npz` headers."""
    out: dict[str, Any] = {}
    for mk in _DEV_PACK_META_KEYS:
        if mk not in batch.meta:
            continue
        mv = batch.meta[mk]
        if mk in ("plant_names", "unit_families", "wiring_strata") and isinstance(mv, (list, tuple)):
            out[mk] = [str(x) for x in mv]
        elif mk == "work_order_ids" and isinstance(mv, Mapping):
            out[mk] = {str(k): str(v) for k, v in mv.items()}
        elif isinstance(mv, (bool, int, str)):
            out[mk] = mv
    return out


def freeze_dev_diag_pack(
    batch: ProcessBatch,
    *,
    mode_key: str,
    suite_name: str,
    packs_dir: Optional[Union[Path, str]] = None,
) -> dict[str, Any]:
    """Freeze one canonical DEV `ProcessBatch` to `aio/m4/dev_packs/{mode_key}/{suite_name}.npz`."""
    dest = dev_pack_path(mode_key, suite_name, packs_dir=packs_dir)
    pack_meta = _extract_dev_pack_meta(batch)
    entry = freeze_pack([batch], dest, suite_name=suite_name, meta=pack_meta)
    entry["mode"] = str(mode_key)
    entry["path"] = str(dest)
    return entry


def build_dev_diag_batch(
    suite_name: str,
    *,
    n_units: Optional[int] = None,
    n_scale: float = 1.0,
    steps: int = DEFAULT_STEPS,
    device: str = "cpu",
    seed: Optional[int] = None,
    use_frozen_pack: bool = True,
) -> ProcessBatch:
    """Build one strictly DEV-only `ProcessBatch` for diagnostic suite `suite_name`.

    For canonical reference modes (`full_720` and `screen_384`, when `use_frozen_pack=True`,
    `n_units is None`, and `seed is None`), loads the verified frozen `.npz` pack from
    `aio/m4/dev_packs/{mode_key}/{suite_name}.npz` via `hflash.bench.pack.thaw_pack` so
    `ProcessBatch` tensors and `compute_batch_sha256` remain 100% bit-exact across CPU
    architectures, CUDA devices, and PyTorch versions. Falls back to dynamic synthesis for
    custom `n_units`, custom `seed`, non-canonical `(steps, n_scale)`, or `use_frozen_pack=False`.
    """
    if suite_name not in DEV_DIAG_SUITES:
        raise KeyError(
            f"Unknown DEV diagnostic suite {suite_name!r}; available: {', '.join(DEV_DIAG_SUITES)}"
        )
    spec = DEV_DIAG_SUITES[suite_name]
    sd = int(spec.seed if seed is None else seed)
    viol = _is_forbidden_eval_seed(sd)
    if viol is not None:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION for suite {suite_name!r}: {viol}")
    if float(n_scale) <= 0.0:
        raise ValueError(f"n_scale must be > 0, got {n_scale}")
    n = int(n_units) if n_units is not None else max(1, int(round(spec.n_units * float(n_scale))))
    if n < 1:
        raise ValueError(f"Resolved n_units must be >= 1, got {n}")

    if use_frozen_pack and n_units is None and seed is None:
        mode_key = resolve_dev_bench_mode(steps=steps, n_scale=n_scale)
        if mode_key is not None:
            pack_p = dev_pack_path(mode_key, suite_name)
            if pack_p.is_file():
                batches, header = thaw_pack(pack_p, device=device, include_contrib=False)
                if len(batches) != 1:
                    raise ValueError(
                        f"Expected single-window DEV pack at {pack_p}, got {len(batches)} windows"
                    )
                batch = batches[0]
                hdr_meta = header.get("meta") if isinstance(header, Mapping) else None
                if isinstance(hdr_meta, Mapping):
                    for mk in _DEV_PACK_META_KEYS:
                        if mk not in hdr_meta:
                            continue
                        mv = hdr_meta[mk]
                        if mk == "plant_names":
                            if not batch.meta.get("plant_names") and isinstance(mv, (list, tuple)):
                                batch.meta["plant_names"] = tuple(str(x) for x in mv)
                        elif mk in ("unit_families", "wiring_strata") and isinstance(mv, (list, tuple)):
                            batch.meta[mk] = [str(x) for x in mv]
                        elif mk == "work_order_ids" and isinstance(mv, Mapping):
                            batch.meta[mk] = {str(k): str(v) for k, v in mv.items()}
                        else:
                            batch.meta[mk] = mv
                return batch

    if spec.kind == "linear_mixed":
        counts = _stratified_counts(n, len(DEV_LINEAR_MIX_FAMILIES))
        sub_batches: list[ProcessBatch] = []
        unit_families: list[str] = []
        for idx, (fam, cnt) in enumerate(zip(DEV_LINEAR_MIX_FAMILIES, counts)):
            if cnt <= 0:
                continue
            sub_sd = sd + idx
            sub_viol = _is_forbidden_eval_seed(sub_sd)
            if sub_viol is not None:
                raise ValueError(f"ZERO-LEAKAGE VIOLATION in sub-seed {sub_sd}: {sub_viol}")
            sub_batches.append(
                PR.build(
                    cnt,
                    seed=sub_sd,
                    dims=spec.dims,
                    family=fam,
                    device=device,
                    permute_slots=True,
                )
            )
            unit_families.extend([fam] * cnt)
        batch = sub_batches[0] if len(sub_batches) == 1 else PR.concat_batches(sub_batches)
        batch.meta["unit_families"] = unit_families
        batch.meta["dev_diag_suite"] = suite_name
        batch.meta["dev_diag_seed"] = sd
        return batch

    if spec.kind == "wired_normal":
        counts = _stratified_counts(n, len(DEV_LINEAR_MIX_FAMILIES))
        sub_batches_wn: list[ProcessBatch] = []
        unit_families_wn: list[str] = []
        for idx, (fam, cnt) in enumerate(zip(DEV_LINEAR_MIX_FAMILIES, counts)):
            if cnt <= 0:
                continue
            sub_sd = sd + idx
            sub_viol = _is_forbidden_eval_seed(sub_sd)
            if sub_viol is not None:
                raise ValueError(f"ZERO-LEAKAGE VIOLATION in sub-seed {sub_sd}: {sub_viol}")
            sub_batches_wn.append(
                PR.build(
                    cnt,
                    seed=sub_sd,
                    dims=spec.dims,
                    family=fam,
                    device=device,
                    permute_slots=True,
                    faults=0.0,
                )
            )
            unit_families_wn.extend([fam] * cnt)
        batch = sub_batches_wn[0] if len(sub_batches_wn) == 1 else PR.concat_batches(sub_batches_wn)
        batch = _compile_dev_wired_normal_batch(batch, seed=sd)
        batch.meta["unit_families"] = unit_families_wn
        batch.meta["dev_diag_suite"] = suite_name
        batch.meta["dev_diag_seed"] = sd
        return batch

    if spec.kind == "fault_wired":
        batch = PR.build(
            n,
            seed=sd,
            dims=spec.dims,
            family="multi_fault_stress",
            device=device,
            permute_slots=True,
        )
        batch = _attach_dev_fault_wiring(batch, steps=int(steps))
        batch.meta["unit_families"] = ["multi_fault_stress"] * n
        batch.meta["dev_diag_suite"] = suite_name
        batch.meta["dev_diag_seed"] = sd
        return batch

    if spec.kind == "mech_train6":
        overlap = sorted(set(spec.plants) & (HFLASH_EVAL_MECH_PLANTS | FROZEN_EVAL_PLANTS))
        if overlap:
            raise ValueError(f"ZERO-LEAKAGE VIOLATION: forbidden eval plants in {suite_name!r}: {overlap}")
        batch = build_mech(
            n,
            seed=sd,
            plants=spec.plants,
            dims=spec.dims,
            device=device,
            permute_slots=True,
            include_contrib=False,
            stratified=True,
        )
        batch.meta["dev_diag_suite"] = suite_name
        batch.meta["dev_diag_seed"] = sd
        return batch

    if spec.kind == "blind_counterfactual":
        batch = PR.build(
            n,
            seed=sd,
            dims=spec.dims,
            family="standard_v2",
            device=device,
            permute_slots=True,
        )
        batch.meta["unpaired"] = True
        batch.meta["unit_families"] = ["standard_v2_blind"] * n
        batch.meta["dev_diag_suite"] = suite_name
        batch.meta["dev_diag_seed"] = sd
        return batch

    raise ValueError(f"Unsupported suite kind {spec.kind!r}")


# ==============================================================================
# Controller Helpers & Strict Public Boundary Enforcement
# ==============================================================================
ControllerOrFactory = Union[PublicController, Callable[[], PublicController]]
BatchOrWorkOrder = Union[ProcessBatch, HflashWorkOrder]


def _unwrap_batch_and_state(
    batch_or_wo: BatchOrWorkOrder,
    initial_state: Optional[SimState] = None,
) -> tuple[ProcessBatch, Optional[SimState]]:
    """Accept either a `ProcessBatch` or an `HflashWorkOrder` seamlessly on one unified timeline."""
    if isinstance(batch_or_wo, HflashWorkOrder):
        st0 = batch_or_wo.initial_state if initial_state is None else initial_state
        return batch_or_wo.batch, st0
    return batch_or_wo, initial_state


def _resolve_controller(ctl_or_factory: ControllerOrFactory) -> PublicController:
    if isinstance(ctl_or_factory, type) or (callable(ctl_or_factory) and not hasattr(ctl_or_factory, "act")):
        ctl = ctl_or_factory()
    else:
        ctl = ctl_or_factory
    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError(
            f"Controller {type(ctl).__name__} is marked PRIVILEGED=True and cannot run in "
            "pure-public DEV diagnostic harness."
        )
    if not (hasattr(ctl, "reset") and hasattr(ctl, "act")):
        raise TypeError(
            f"PublicController must define reset(spec) and act(obs), got {type(ctl).__name__}"
        )
    return ctl  # type: ignore[return-value]


def _unpermute_mv_tensor(batch: ProcessBatch, tensor: torch.Tensor) -> torch.Tensor:
    if batch.mv_perm is None:
        return tensor
    return unpermute_action(tensor, batch.mv_perm)


# ==============================================================================
# Core Time-Sliced & Event-Aligned Public Rollout Engine
# ==============================================================================
def _compute_recovery_metrics(
    outside_any: torch.Tensor,
    stopped: torch.Tensor,
    k_ev: int,
    steps: int,
    *,
    hold_ticks: int = 4,
) -> dict[str, Any]:
    """Compute dead-time-safe excursion & recovery ticks starting at `k_ev`."""
    excursion_idx: Optional[int] = None
    for k in range(k_ev, steps):
        if bool(outside_any[k].item()) or bool(stopped[k].item()):
            excursion_idx = k
            break

    if excursion_idx is None:
        return {
            "excursion_occurred": False,
            "excursion_tick": None,
            "recovered": True,
            "recovery_ticks": 0,
            "recovery_from_excursion_ticks": 0,
        }

    # Find earliest tick > excursion_idx where unit stays in-band & alive for sustained `hold_ticks`
    for k in range(excursion_idx + 1, steps):
        if bool(stopped[k].item()):
            return {
                "excursion_occurred": True,
                "excursion_tick": int(excursion_idx),
                "recovered": False,
                "recovery_ticks": None,
                "recovery_from_excursion_ticks": None,
            }
        req = min(hold_ticks, steps - k)
        if req >= 1:
            ok_window = True
            for kk in range(k, k + req):
                if bool(outside_any[kk].item()) or bool(stopped[kk].item()):
                    ok_window = False
                    break
            if ok_window:
                return {
                    "excursion_occurred": True,
                    "excursion_tick": int(excursion_idx),
                    "recovered": True,
                    "recovery_ticks": int(k - k_ev),
                    "recovery_from_excursion_ticks": int(k - excursion_idx),
                }

    return {
        "excursion_occurred": True,
        "excursion_tick": int(excursion_idx),
        "recovered": False,
        "recovery_ticks": None,
        "recovery_from_excursion_ticks": None,
    }


def _slice_unit_window_stats(
    *,
    eff_loss_u: torch.Tensor,
    eff_out_u: torch.Tensor,
    cmd_tv_u: torch.Tensor,
    act_tv_u: torch.Tensor,
    act_has_model: bool,
    active_rows_u: float,
    start: int,
    end: int,
) -> dict[str, Any]:
    a = max(0, int(start))
    b = max(a, int(end))
    n_ticks = b - a
    if n_ticks <= 0:
        return {
            "start_tick": a,
            "end_tick": b,
            "n_ticks": 0,
            "loss": None,
            "in_band_pct": None,
            "cmd_tv": None,
            "actuator_tv": None,
        }
    loss_v = float(eff_loss_u[a:b].mean().item())
    tot_active = float(n_ticks) * float(active_rows_u)
    in_band: Optional[float] = (
        100.0 * (1.0 - float(eff_out_u[a:b].sum().item()) / tot_active)
        if tot_active > 0.0
        else None
    )
    cmd_v = float(cmd_tv_u[a:b].mean().item())
    act_v: Optional[float] = float(act_tv_u[a:b].mean().item()) if act_has_model else None
    return {
        "start_tick": a,
        "end_tick": b,
        "n_ticks": n_ticks,
        "loss": _clean_float(loss_v),
        "in_band_pct": _clean_float(in_band),
        "cmd_tv": _clean_float(cmd_v),
        "actuator_tv": _clean_float(act_v),
    }


def _build_event_slice(
    *,
    k_ev: Optional[int],
    steps: int,
    eff_loss_u: torch.Tensor,
    eff_out_u: torch.Tensor,
    outside_any_u: torch.Tensor,
    stopped_u: torch.Tensor,
    cmd_tv_u: torch.Tensor,
    act_tv_u: torch.Tensor,
    act_has_model: bool,
    active_rows_u: float,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if k_ev is None or k_ev < 0 or k_ev >= steps:
        out: dict[str, Any] = {
            "detected": False,
            "event_tick": None,
            "pre_32": None,
            "post_32": None,
            "post_96": None,
            "excursion_occurred": False,
            "excursion_tick": None,
            "recovered": None,
            "recovery_ticks": None,
            "recovery_from_excursion_ticks": None,
        }
        if extra:
            out.update(extra)
        return out

    pre_32 = _slice_unit_window_stats(
        eff_loss_u=eff_loss_u,
        eff_out_u=eff_out_u,
        cmd_tv_u=cmd_tv_u,
        act_tv_u=act_tv_u,
        act_has_model=act_has_model,
        active_rows_u=active_rows_u,
        start=max(0, k_ev - 32),
        end=k_ev,
    )
    post_32 = _slice_unit_window_stats(
        eff_loss_u=eff_loss_u,
        eff_out_u=eff_out_u,
        cmd_tv_u=cmd_tv_u,
        act_tv_u=act_tv_u,
        act_has_model=act_has_model,
        active_rows_u=active_rows_u,
        start=k_ev,
        end=min(steps, k_ev + 32),
    )
    post_96 = _slice_unit_window_stats(
        eff_loss_u=eff_loss_u,
        eff_out_u=eff_out_u,
        cmd_tv_u=cmd_tv_u,
        act_tv_u=act_tv_u,
        act_has_model=act_has_model,
        active_rows_u=active_rows_u,
        start=k_ev,
        end=min(steps, k_ev + 96),
    )
    rec = _compute_recovery_metrics(outside_any_u, stopped_u, k_ev, steps)
    out = {
        "detected": True,
        "event_tick": int(k_ev),
        "pre_32": pre_32,
        "post_32": post_32,
        "post_96": post_96,
        **rec,
    }
    if extra:
        out.update(extra)
    return out


def _classify_unit_wiring_case(active_roles: Sequence[str]) -> str:
    """Classify one wired unit's active port roles into `direct|built_in_sp|outer_pi_sp|mixed|unknown`."""
    uniq = {str(r) for r in active_roles}
    if not uniq:
        return "unwired"
    if len(uniq) == 1:
        only = next(iter(uniq))
        if only == "direct_actuator":
            return "direct"
        if only in ("built_in_sp", "outer_pi_sp", "unknown"):
            return only
        return "unknown"
    known = {r for r in uniq if r != "unknown"}
    return "mixed" if known else "unknown"


def _summarize_batch_wiring(batch: ProcessBatch) -> dict[str, Any]:
    """Build factual compiled-wiring & per-case role-tuple counts for one `ProcessBatch`."""
    n = int(batch.n)
    mvm_c = (batch.c["mvm"] > 0.5).detach().cpu()
    case_counts: dict[str, int] = {
        "direct": 0,
        "built_in_sp": 0,
        "outer_pi_sp": 0,
        "mixed": 0,
        "unknown": 0,
    }
    port_role_counts: dict[str, int] = {
        "direct_actuator": 0,
        "built_in_sp": 0,
        "outer_pi_sp": 0,
        "unknown": 0,
    }
    role_tuple_counts: dict[str, int] = {}

    wspec = batch.wiring_spec
    if wspec is None:
        return {
            "n_units": n,
            "compiled_wiring_units": 0,
            "unwired_units": n,
            "work_order_compiled": False,
            "case_counts": case_counts,
            "role_tuple_counts": role_tuple_counts,
            "port_role_counts": port_role_counts,
        }

    r_ids = wspec.role_id.detach().cpu()
    for u in range(n):
        act_roles: list[str] = []
        for j in range(batch.nmv):
            if bool(mvm_c[u, j].item()):
                r_name = str(ROLE_NAMES[int(r_ids[u, j].item())])
                act_roles.append(r_name)
                port_role_counts[r_name] = port_role_counts.get(r_name, 0) + 1
        case_lbl = _classify_unit_wiring_case(act_roles)
        if case_lbl in case_counts:
            case_counts[case_lbl] += 1
        sig = "+".join(sorted(set(act_roles))) if act_roles else "none"
        role_tuple_counts[sig] = role_tuple_counts.get(sig, 0) + 1

    return {
        "n_units": n,
        "compiled_wiring_units": n,
        "unwired_units": 0,
        "work_order_compiled": bool(batch.meta.get("work_order_compiled", False)),
        "case_counts": case_counts,
        "role_tuple_counts": role_tuple_counts,
        "port_role_counts": port_role_counts,
    }


def _compute_unit_recovery_window_ticks(
    batch: ProcessBatch,
    *,
    horizon: int,
    k_start: int = 0,
) -> tuple[list[int], list[Optional[float]]]:
    """Compute response-time-scaled recovery window `min(horizon // 3, max(64, ceil(3 * median_tau / dt)))` per unit."""
    n = int(batch.n)
    cap_win = max(1, int(horizon) // 3)
    dt_c = batch.c["dt"].detach().cpu().to(torch.float64).clamp_min(1e-6)
    seg = batch.seg_at(int(k_start))
    P0 = batch.params(seg, int(k_start))
    p1r_raw = P0.get("p1r")
    k_raw = P0.get("K")
    mrow_c = (
        batch.c["mrow"].detach().cpu()
        if "mrow" in batch.c
        else torch.zeros_like(batch.c["rowm"].detach().cpu())
    )
    prc_c = (batch.c["prc"].detach().cpu() > 0.5) & (batch.c["rowm"].detach().cpu() > 0.5) & (mrow_c <= 0.5)
    mvm_c = (batch.c["mvm"] > 0.5).detach().cpu()

    p1r_c = p1r_raw[:, :, : batch.nmv].detach().cpu().to(torch.float64) if p1r_raw is not None else None
    k_c = k_raw[:, :, : batch.nmv].detach().cpu().to(torch.float64) if k_raw is not None else None

    rec_wins: list[int] = []
    med_taus: list[Optional[float]] = []
    for u in range(n):
        dt_u = float(dt_c[u].item())
        med_tau_s: Optional[float] = None
        three_tau_ticks = 0
        if p1r_c is not None and k_c is not None:
            valid = prc_c[u, :, None] & mvm_c[u, None, :] & (k_c[u].abs() > 0.05) & (p1r_c[u] < -1e-6)
            if bool(valid.any().item()):
                tau_ticks = 1.0 / (-p1r_c[u][valid]).clamp_min(1e-6)
                tau_s = tau_ticks * dt_u
                med_tau_s = float(tau_s.median().item())
                three_tau_ticks = int(math.ceil(3.0 * med_tau_s / dt_u))
        raw_req = max(64, three_tau_ticks)
        rec_wins.append(int(min(cap_win, raw_req)))
        med_taus.append(_clean_float(med_tau_s))
    return rec_wins, med_taus


def _summarize_fault_recovery(
    batch: ProcessBatch,
    *,
    steps: int,
    k_start: int,
    eff_loss_c: Optional[torch.Tensor] = None,
    eff_out_c: Optional[torch.Tensor] = None,
    outside_any_c: Optional[torch.Tensor] = None,
    stopped_c: Optional[torch.Tensor] = None,
    cmd_tv_c: Optional[torch.Tensor] = None,
    act_tv_c: Optional[torch.Tensor] = None,
    unit_has_act_c: Optional[torch.Tensor] = None,
    active_rows_c: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Compute factual fault-activity, observability, and response-time-scaled post-fault recovery summary."""
    n = int(batch.n)
    n_steps = int(steps)
    rec_wins, med_taus = _compute_unit_recovery_window_ticks(batch, horizon=n_steps, k_start=k_start)
    win_min = min(rec_wins) if rec_wins else 0
    win_max = max(rec_wins) if rec_wins else 0
    win_med = _clean_float(_quantile_finite([float(w) for w in rec_wins], 0.5))

    fs = batch.faults
    if fs is None or fs.n_slots <= 0:
        return {
            "n_units": n,
            "horizon": n_steps,
            "fault_scheduled_units": 0,
            "fault_active_units": 0,
            "fault_observable_units": 0,
            "fault_future_units": 0,
            "post_fault_recovery_units": 0,
            "recovery_window_cap_ticks": max(1, n_steps // 3),
            "recovery_window_ticks_min": int(win_min),
            "recovery_window_ticks_median": win_med,
            "recovery_window_ticks_max": int(win_max),
            "median_tau_s": _clean_float(_quantile_finite(med_taus, 0.5)),
            "post_fault_recovery_rate_pct": None,
            "post_fault_mean_recovery_ticks": None,
            "post_fault_median_recovery_ticks": None,
            "post_fault_mean_loss": None,
            "post_fault_in_band_pct": None,
        }

    f_act = fs.active.detach().cpu()
    f_k0 = fs.k0.detach().cpu() - int(k_start)
    f_end = f_k0 + fs.dur.detach().cpu()

    scheduled_u = f_act.any(dim=1)
    ov_slot = f_act & (f_k0 < n_steps) & (f_end > 0)
    active_u = ov_slot.any(dim=1)
    future_u = scheduled_u & ((~f_act) | (f_k0 >= n_steps)).all(dim=1)

    observable_cnt = 0
    post_rec_cnt = 0
    rec_flags: list[bool] = []
    rec_ticks_list: list[float] = []
    post_losses: list[Optional[float]] = []
    post_ibs: list[Optional[float]] = []

    for u in range(n):
        if not bool(active_u[u].item()):
            continue
        ov_u = ov_slot[u]
        k_on = int(torch.where(ov_u, f_k0[u].clamp_min(0), torch.full_like(f_k0[u], n_steps)).amin().item())
        k_end_max = int(torch.where(ov_u, f_end[u], torch.full_like(f_end[u], -1)).amax().item())

        # Observable iff unit is alive when the fault becomes active inside rollout
        alive_at_onset = True
        if stopped_c is not None:
            if k_on == 0:
                alive_at_onset = not bool(stopped_c[0, u].item())
            elif 0 < k_on < n_steps:
                alive_at_onset = not bool(stopped_c[k_on - 1, u].item())
        if alive_at_onset:
            observable_cnt += 1

        req_w = rec_wins[u]
        if 0 < k_end_max <= (n_steps - req_w):
            post_rec_cnt += 1
            if (
                eff_loss_c is not None
                and eff_out_c is not None
                and outside_any_c is not None
                and stopped_c is not None
                and cmd_tv_c is not None
                and act_tv_c is not None
                and unit_has_act_c is not None
                and active_rows_c is not None
            ):
                rec_m = _compute_recovery_metrics(outside_any_c[:, u], stopped_c[:, u], k_end_max, n_steps)
                rec_flags.append(bool(rec_m["recovered"]))
                if rec_m["recovery_ticks"] is not None:
                    rec_ticks_list.append(float(rec_m["recovery_ticks"]))
                post_w = _slice_unit_window_stats(
                    eff_loss_u=eff_loss_c[:, u],
                    eff_out_u=eff_out_c[:, u],
                    cmd_tv_u=cmd_tv_c[:, u],
                    act_tv_u=act_tv_c[:, u],
                    act_has_model=bool(unit_has_act_c[u].item()),
                    active_rows_u=float(active_rows_c[u].item()),
                    start=k_end_max,
                    end=min(n_steps, k_end_max + req_w),
                )
                post_losses.append(post_w["loss"])
                post_ibs.append(post_w["in_band_pct"])

    return {
        "n_units": n,
        "horizon": n_steps,
        "fault_scheduled_units": int(scheduled_u.sum().item()),
        "fault_active_units": int(active_u.sum().item()),
        "fault_observable_units": int(observable_cnt),
        "fault_future_units": int(future_u.sum().item()),
        "post_fault_recovery_units": int(post_rec_cnt),
        "recovery_window_cap_ticks": max(1, n_steps // 3),
        "recovery_window_ticks_min": int(win_min),
        "recovery_window_ticks_median": win_med,
        "recovery_window_ticks_max": int(win_max),
        "median_tau_s": _clean_float(_quantile_finite(med_taus, 0.5)),
        "post_fault_recovery_rate_pct": _clean_float(
            100.0 * sum(1.0 for r in rec_flags if r) / float(len(rec_flags)) if rec_flags else None
        ),
        "post_fault_mean_recovery_ticks": _clean_float(_mean_finite(rec_ticks_list)),
        "post_fault_median_recovery_ticks": _clean_float(_quantile_finite(rec_ticks_list, 0.5)),
        "post_fault_mean_loss": _clean_float(_mean_finite(post_losses)),
        "post_fault_in_band_pct": _clean_float(_mean_finite(post_ibs)),
    }


def _aggregate_event_summaries(
    unit_records: Sequence[Mapping[str, Any]],
    event_keys: Sequence[str] = ("first_disturbance", "first_visible_response", "auth_loss", "auth_recovery"),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n_units = len(unit_records)
    for ek in event_keys:
        det = [u["events"][ek] for u in unit_records if u["events"][ek]["detected"]]
        n_det = len(det)
        if n_det == 0:
            out[ek] = {
                "n_detected": 0,
                "n_units": n_units,
                "mean_event_tick": None,
                "pre_32_loss": None,
                "post_32_loss": None,
                "post_96_loss": None,
                "pre_32_cmd_tv": None,
                "post_32_cmd_tv": None,
                "post_96_cmd_tv": None,
                "pre_32_actuator_tv": None,
                "post_32_actuator_tv": None,
                "post_96_actuator_tv": None,
                "recovery_rate_pct": None,
                "mean_recovery_ticks": None,
                "median_recovery_ticks": None,
            }
            continue
        rec_flags = [d["recovered"] for d in det if d["recovered"] is not None]
        rec_ticks = [float(d["recovery_ticks"]) for d in det if d["recovery_ticks"] is not None]
        entry: dict[str, Any] = {
            "n_detected": n_det,
            "n_units": n_units,
            "mean_event_tick": _clean_float(_mean_finite([float(d["event_tick"]) for d in det])),
            "pre_32_loss": _clean_float(_mean_finite([d["pre_32"]["loss"] for d in det if d["pre_32"] is not None])),
            "post_32_loss": _clean_float(_mean_finite([d["post_32"]["loss"] for d in det if d["post_32"] is not None])),
            "post_96_loss": _clean_float(_mean_finite([d["post_96"]["loss"] for d in det if d["post_96"] is not None])),
            "pre_32_cmd_tv": _clean_float(_mean_finite([d["pre_32"]["cmd_tv"] for d in det if d["pre_32"] is not None])),
            "post_32_cmd_tv": _clean_float(_mean_finite([d["post_32"]["cmd_tv"] for d in det if d["post_32"] is not None])),
            "post_96_cmd_tv": _clean_float(_mean_finite([d["post_96"]["cmd_tv"] for d in det if d["post_96"] is not None])),
            "pre_32_actuator_tv": _clean_float(
                _mean_finite([d["pre_32"]["actuator_tv"] for d in det if d["pre_32"] is not None])
            ),
            "post_32_actuator_tv": _clean_float(
                _mean_finite([d["post_32"]["actuator_tv"] for d in det if d["post_32"] is not None])
            ),
            "post_96_actuator_tv": _clean_float(
                _mean_finite([d["post_96"]["actuator_tv"] for d in det if d["post_96"] is not None])
            ),
            "recovery_rate_pct": _clean_float(
                100.0 * sum(1.0 for r in rec_flags if r) / float(len(rec_flags)) if rec_flags else None
            ),
            "mean_recovery_ticks": _clean_float(_mean_finite(rec_ticks)),
            "median_recovery_ticks": _clean_float(_quantile_finite(rec_ticks, 0.5)),
        }
        if ek == "first_visible_response":
            lags = [float(d["lag_from_disturbance_ticks"]) for d in det if d.get("lag_from_disturbance_ticks") is not None]
            entry["mean_lag_from_disturbance_ticks"] = _clean_float(_mean_finite(lags))
        out[ek] = entry
    return out


# ==============================================================================
# Equal-Action-Budget 4-Arm Blind Counterfactual (`dev-blind-12x5`)
# ==============================================================================
def _build_orthogonal_probe_schedule(
    batch: ProcessBatch,
    *,
    probe_steps: int,
    amp: float = 0.25,
) -> torch.Tensor:
    """Construct a deterministic zero-sum orthogonal bounded probe `(T_probe, B, nmv)` in public MV order.

    Uses Sylvester-Hadamard zero-sum low-excursion rows (exact pairwise orthogonality and zero net
    displacement over `2^p` ticks) masked strictly by public `mv_mask` (zero privileged info!).
    """
    t_p = int(probe_steps)
    if t_p < 2:
        raise ValueError(f"probe_steps must be >= 2, got {t_p}")
    amp_f = float(amp)
    if not (math.isfinite(amp_f) and 0.0 < amp_f <= 1.0):
        raise ValueError(f"probe amp must be in (0, 1], got {amp}")

    n, nmv = batch.n, batch.nmv
    dev = batch.device
    dt = batch.dtype

    # Largest power-of-2 block <= t_p so every channel has exact zero sum and orthogonality
    pow2 = 1
    while pow2 * 2 <= t_p:
        pow2 *= 2
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < pow2:
        H = torch.cat((torch.cat((H, H), dim=1), torch.cat((H, -H), dim=1)), dim=0)

    # Order non-DC rows (1..pow2-1) preferring pulse width 2..4 ticks (excursion ~2..4, low transitions)
    row_meta: list[tuple[float, int, int]] = []
    for r in range(1, pow2):
        v = H[r]
        exc = float(v.cumsum(0).abs().max().item())
        trans = int((v[1:] != v[:-1]).sum().item())
        row_meta.append((abs(exc - 2.5), trans, r))
    row_meta.sort()
    ordered_rows = [H[r] for _, _, r in row_meta]

    # Public mv_mask in permuted public slot order
    st0 = reset(batch, calm=True)
    obs0 = observe(batch, st0, 0, unpaired=True)
    mv_mask_pub = obs0["mv_mask"].to(device="cpu", dtype=torch.float64)
    if mv_mask_pub.ndim == 1:
        mv_mask_pub = mv_mask_pub.unsqueeze(0)

    sched = torch.zeros((t_p, n, nmv), dtype=torch.float64)
    for u in range(n):
        active_cols = [j for j in range(nmv) if float(mv_mask_pub[u, j].item()) > 0.5]
        for rank, j in enumerate(active_cols):
            code = ordered_rows[rank % len(ordered_rows)]
            sched[:pow2, u, j] = amp_f * code
    return sched.to(device=dev, dtype=dt)


def _cyclic_active_slot_map(mask: torch.Tensor, donor_idx: torch.Tensor) -> torch.Tensor:
    """Map each active slot of unit `u` cyclically onto active slots of `donor_idx[u]` -> `(n, K)` long.

    Guarantees that under `permute_slots=True` and heterogeneous active MV/CV counts across units,
    every active recipient channel receives genuine mismatched donor excitation instead of masked zeros.
    """
    n_u, k_slots = int(mask.shape[0]), int(mask.shape[1])
    mask_cpu = mask.detach().to(device="cpu", dtype=torch.bool)
    donor_cpu = donor_idx.detach().to(device="cpu", dtype=torch.long).tolist()
    active_lists = [
        [j for j in range(k_slots) if bool(mask_cpu[u, j].item())]
        for u in range(n_u)
    ]
    slot_map = torch.arange(k_slots, dtype=torch.long)[None, :].repeat(n_u, 1)
    for u in range(n_u):
        d = int(donor_cpu[u])
        r_act = active_lists[u]
        d_act = active_lists[d]
        if not r_act or not d_act:
            continue
        for rank, r_slot in enumerate(r_act):
            slot_map[u, r_slot] = d_act[rank % len(d_act)]
    return slot_map.to(device=mask.device)


@torch.no_grad()
def _generate_blind_prehistory(
    batch: ProcessBatch,
    *,
    prehistory_steps: int,
    probe_amp: float,
    units: Literal["normalized", "physical"] = "normalized",
    calm: bool = False,
    initial_state: Optional[SimState] = None,
) -> dict[str, Any]:
    """Generate authentic continuous causal prehistory `0..W_pre-1` and sign-swapped permuted counterfactual.

    Runs directly on the actual continuous `ProcessBatch` (preserving live `SimState`: inner loops,
    delay queues, actuator `xv`, in-flight queue, termination flags, disturbance & target clocks)
    so adjacent handover at `k = W_pre` is 100% physically continuous (`max |seen[0].prev - end.prev| == 0`).
    """
    n_pre = int(prehistory_steps)
    probe = _build_orthogonal_probe_schedule(batch, probe_steps=n_pre, amp=probe_amp)

    dev = batch.device
    is_wired = batch.wiring_spec is not None
    st = initial_state.clone() if initial_state is not None else reset(batch, calm=calm)
    mvm_b = (batch.c["mvm"] > 0).to(dev)
    mvm_f = mvm_b.to(torch.float64)
    active_mvs = mvm_f.sum(dim=-1).clamp_min(1.0)
    slew_b = batch.c["slew"].to(device=dev, dtype=torch.float64).clamp_min(1e-12)

    if is_wired:
        assert batch.wiring_spec is not None
        role_id = batch.wiring_spec.role_id.to(dev)
        sp_modeled = mvm_b & ((role_id == ROLE_OUTER_PI_SP) | (role_id == ROLE_BUILT_IN_SP))
        drv_modeled = mvm_b & ((role_id == ROLE_DIRECT_ACTUATOR) | (role_id == ROLE_OUTER_PI_SP))
        act_modeled = mvm_b & ((role_id == ROLE_DIRECT_ACTUATOR) | (role_id == ROLE_OUTER_PI_SP))
        is_outer_b = mvm_b & (role_id == ROLE_OUTER_PI_SP)
        is_builtin_b = mvm_b & (role_id == ROLE_BUILT_IN_SP)
        is_direct_b = mvm_b & (role_id == ROLE_DIRECT_ACTUATOR)
    else:
        sp_modeled = drv_modeled = is_outer_b = is_builtin_b = is_direct_b = None
        act_modeled = mvm_b
    act_modeled_cnt = act_modeled.to(torch.float64).sum(dim=-1)
    unit_has_act_model = act_modeled_cnt > 0.5

    real_seq: list[tuple[Obs, torch.Tensor]] = []
    cmd_tv_steps: list[torch.Tensor] = []
    act_tv_steps: list[torch.Tensor] = []
    stopped_pre = (st.fail | st.tripped).to(device=dev, dtype=torch.bool).clone()

    for k in range(n_pre):
        obs_k = observe(batch, st, k, units=units, unpaired=True)
        act_k = probe[k].clone()
        real_seq.append((obs_k, act_k))

        u_before = st.u.to(device=dev, dtype=torch.float64)
        xv_before = st.xv.to(device=dev, dtype=torch.float64)
        if is_wired and st.wiring_state is not None:
            sp_before = st.wiring_state.effective_sp.to(device=dev, dtype=torch.float64)
            drv_before = st.wiring_state.drive_cmd.to(device=dev, dtype=torch.float64)
            act_before = st.wiring_state.actual_pos.to(device=dev, dtype=torch.float64)
        else:
            sp_before = drv_before = act_before = None

        st, out = step(batch, st, act_k, k, guard_mode="adaptive", calm=calm, unpermute=True)
        ev_k = out.fail | out.trip | (~torch.isfinite(out.loss))
        stopped_pre = stopped_pre | ev_k
        alive_f = (~stopped_pre).to(torch.float64)

        if is_wired and st.wiring_state is not None:
            assert sp_before is not None and drv_before is not None and act_before is not None
            assert sp_modeled is not None and drv_modeled is not None
            assert is_outer_b is not None and is_builtin_b is not None and is_direct_b is not None
            sp_after = st.wiring_state.effective_sp.to(device=dev, dtype=torch.float64)
            drv_after = st.wiring_state.drive_cmd.to(device=dev, dtype=torch.float64)
            act_after = st.wiring_state.actual_pos.to(device=dev, dtype=torch.float64)
            u_after = st.u.to(device=dev, dtype=torch.float64)

            dsp_norm = ((sp_after - sp_before).abs() / slew_b) * sp_modeled.to(torch.float64) * alive_f[:, None]
            ddrv_norm = ((drv_after - drv_before).abs() / slew_b) * drv_modeled.to(torch.float64) * alive_f[:, None]
            dact_norm = ((act_after - act_before).abs() / slew_b) * act_modeled.to(torch.float64) * alive_f[:, None]
            du_fallback = ((u_after - u_before).abs() / slew_b) * mvm_f * alive_f[:, None]
            dcmd_norm = torch.where(
                is_outer_b | is_builtin_b, dsp_norm, torch.where(is_direct_b, ddrv_norm, du_fallback)
            )
            cmd_tv_steps.append(dcmd_norm.sum(dim=-1) / active_mvs)
            act_tv_steps.append(
                torch.where(
                    unit_has_act_model,
                    dact_norm.sum(dim=-1) / act_modeled_cnt.clamp_min(1.0),
                    torch.zeros_like(active_mvs),
                )
            )
        else:
            du = ((st.u.to(device=dev, dtype=torch.float64) - u_before).abs() / slew_b) * mvm_f
            dxv = ((st.xv.to(device=dev, dtype=torch.float64) - xv_before).abs() / slew_b) * mvm_f
            cmd_tv_steps.append((du.sum(dim=-1) / active_mvs) * alive_f)
            act_tv_steps.append((dxv.sum(dim=-1) / active_mvs) * alive_f)

    handover_state = st.clone()
    handover_obs = observe(batch, handover_state, n_pre, units=units, unpaired=True)

    # Build sign-swapped + cross-unit permuted prehistory anchored at the handover endpoint `real_seq[-1]`
    # using dimensionless tol/slew increments so:
    #   (a) Every prehistory step has exact sign-inverted cross-unit dynamics `dy_perm[k] = -dy_donor[k]`,
    #   (b) Endpoint `perm_seq[-1]` lands CONTINUOUSLY on `real_seq[-1]` (`== handover_obs["cv_prev"]`,
    #       `== handover_obs["mv_prev_pos"]`), eliminating any phantom handover jump even for incremental
    #       fixed-frame controllers (M.4 & M.5) in BOTH physical and normalized units!
    n = batch.n
    donor_idx = torch.tensor([(i + 1) % n for i in range(n)], dtype=torch.long, device=dev)
    obs_last = real_seq[-1][0]
    tol_last = (obs_last["cv_tol"] if obs_last.get("cv_tol") is not None else obs_last["cv_band"]).to(torch.float64).clamp_min(1e-9)
    y_end_rel_tgt = (obs_last["cv_value"].to(torch.float64) - obs_last["cv_target"].to(torch.float64)) / tol_last

    slew_last = (obs_last["mv_slew_nom"] if obs_last.get("mv_slew_nom") is not None else obs_last["mv_slew"]).to(torch.float64).clamp_min(1e-9)
    u_end_rel_lo = (obs_last["mv_pos"].to(torch.float64) - obs_last["mv_lo"].to(torch.float64)) / slew_last

    has_wp = (
        obs_last.get("mv_write_point_pos") is not None
        and obs_last.get("mv_write_point_lo") is not None
        and obs_last.get("mv_write_point_hi") is not None
        and obs_last.get("mv_write_point_slew_nom") is not None
    )
    if has_wp:
        wp_slew_last = obs_last["mv_write_point_slew_nom"].to(torch.float64).clamp_min(1e-9)
        wp_u_end_rel_lo = (
            obs_last["mv_write_point_pos"].to(torch.float64) - obs_last["mv_write_point_lo"].to(torch.float64)
        ) / wp_slew_last
    else:
        wp_u_end_rel_lo = None

    # Pass 1: accumulate exact dimensionless increments along real_seq so we know total displacement at k = n_pre - 1.
    cum_dy_prev_list: list[torch.Tensor] = []
    cum_dy_cur_list: list[torch.Tensor] = []
    cum_du_prev_list: list[torch.Tensor] = []
    cum_du_cur_list: list[torch.Tensor] = []
    cum_dwp_prev_list: list[torch.Tensor] = []
    cum_dwp_cur_list: list[torch.Tensor] = []

    cum_dy = torch.zeros_like(y_end_rel_tgt)
    cum_du = torch.zeros_like(u_end_rel_lo)
    cum_dwp = torch.zeros_like(wp_u_end_rel_lo) if wp_u_end_rel_lo is not None else None

    for obs_k, _act_k in real_seq:
        cv_kn64 = (
            (obs_k["cv_known"].to(torch.float64) > 0.5).to(torch.float64)
            if obs_k.get("cv_known") is not None
            else obs_k["cv_mask"].to(torch.float64)
        )
        tol_k = (obs_k["cv_tol"] if obs_k.get("cv_tol") is not None else obs_k["cv_band"]).to(torch.float64).clamp_min(1e-9)
        dy_k = ((obs_k["cv_value"].to(torch.float64) - obs_k["cv_prev"].to(torch.float64)) / tol_k) * cv_kn64
        cum_dy_prev_list.append(cum_dy)
        cum_dy = cum_dy + dy_k
        cum_dy_cur_list.append(cum_dy)

        slew_k = (obs_k["mv_slew_nom"] if obs_k.get("mv_slew_nom") is not None else obs_k["mv_slew"]).to(torch.float64).clamp_min(1e-9)
        du_k = (obs_k["mv_pos"].to(torch.float64) - obs_k["mv_prev_pos"].to(torch.float64)) / slew_k
        cum_du_prev_list.append(cum_du)
        cum_du = cum_du + du_k
        cum_du_cur_list.append(cum_du)

        if has_wp and cum_dwp is not None and obs_k.get("mv_write_point_pos") is not None:
            wp_slew_k = obs_k["mv_write_point_slew_nom"].to(torch.float64).clamp_min(1e-9)
            wp_prev_raw = obs_k.get("mv_write_point_prev_pos")
            wp_prev_k = (
                wp_prev_raw.to(torch.float64)
                if wp_prev_raw is not None
                else obs_k["mv_write_point_pos"].to(torch.float64)
            )
            dwp_k = (obs_k["mv_write_point_pos"].to(torch.float64) - wp_prev_k) / wp_slew_k
            cum_dwp_prev_list.append(cum_dwp)
            cum_dwp = cum_dwp + dwp_k
            cum_dwp_cur_list.append(cum_dwp)

    cum_dy_total = cum_dy_cur_list[-1]
    cum_du_total = cum_du_cur_list[-1]
    cum_dwp_total = cum_dwp_cur_list[-1] if cum_dwp_cur_list else None

    cv_slot_map = _cyclic_active_slot_map(obs_last["cv_mask"].to(device=dev) > 0.5, donor_idx)
    mv_slot_map = _cyclic_active_slot_map(obs_last["mv_mask"].to(device=dev) > 0.5, donor_idx)

    # Pass 2: construct endpoint-anchored permuted sequence landing continuously on handover_obs.prev!
    perm_seq: list[tuple[Obs, torch.Tensor]] = []
    for idx_k, (obs_k, act_k) in enumerate(real_seq):
        p_obs: dict[str, Any] = {
            key: (val.clone() if isinstance(val, torch.Tensor) else val)
            for key, val in obs_k.items()
        }
        cv_m64 = obs_k["cv_mask"].to(torch.float64)
        mv_m64 = obs_k["mv_mask"].to(torch.float64)
        cv_kn64 = (
            (obs_k["cv_known"].to(torch.float64) > 0.5).to(torch.float64)
            if obs_k.get("cv_known") is not None
            else cv_m64
        )

        tol_k = (obs_k["cv_tol"] if obs_k.get("cv_tol") is not None else obs_k["cv_band"]).to(torch.float64).clamp_min(1e-9)
        anchor_k = obs_k["cv_target"].to(torch.float64) + y_end_rel_tgt * tol_k
        off_cur = torch.gather((cum_dy_total - cum_dy_cur_list[idx_k])[donor_idx], 1, cv_slot_map)
        off_prev = torch.gather((cum_dy_total - cum_dy_prev_list[idx_k])[donor_idx], 1, cv_slot_map)
        p_obs["cv_value"] = ((anchor_k + off_cur * tol_k) * cv_m64 * cv_kn64).to(obs_k["cv_value"].dtype)
        p_obs["cv_prev"] = ((anchor_k + off_prev * tol_k) * cv_m64 * cv_kn64).to(obs_k["cv_prev"].dtype)

        slew_k = (obs_k["mv_slew_nom"] if obs_k.get("mv_slew_nom") is not None else obs_k["mv_slew"]).to(torch.float64).clamp_min(1e-9)
        u_lo_k = obs_k["mv_lo"].to(torch.float64)
        u_hi_k = obs_k["mv_hi"].to(torch.float64)
        u_anchor_k = u_lo_k + u_end_rel_lo * slew_k
        u_off_cur = torch.gather((cum_du_total - cum_du_cur_list[idx_k])[donor_idx], 1, mv_slot_map)
        u_off_prev = torch.gather((cum_du_total - cum_du_prev_list[idx_k])[donor_idx], 1, mv_slot_map)
        p_mv_pos = torch.minimum(torch.maximum(u_anchor_k - u_off_cur * slew_k, u_lo_k), u_hi_k) * mv_m64
        p_mv_prev = torch.minimum(torch.maximum(u_anchor_k - u_off_prev * slew_k, u_lo_k), u_hi_k) * mv_m64
        p_obs["mv_pos"] = p_mv_pos.to(obs_k["mv_pos"].dtype)
        p_obs["mv_prev_pos"] = p_mv_prev.to(obs_k["mv_prev_pos"].dtype)

        same_dim = obs_k.get("mv_ach_same_dim")
        if "mv_achieved" in p_obs and p_obs["mv_achieved"] is not None:
            if same_dim is None:
                p_obs["mv_achieved"] = p_obs["mv_pos"].clone()
            else:
                sd_b = same_dim.to(device=dev) > 0.5
                p_obs["mv_achieved"] = torch.where(sd_b, p_obs["mv_pos"], p_obs["mv_achieved"])
        if "mv_prev_achieved" in p_obs and p_obs["mv_prev_achieved"] is not None:
            if same_dim is None:
                p_obs["mv_prev_achieved"] = p_obs["mv_prev_pos"].clone()
            else:
                sd_b = same_dim.to(device=dev) > 0.5
                p_obs["mv_prev_achieved"] = torch.where(sd_b, p_obs["mv_prev_pos"], p_obs["mv_prev_achieved"])

        if has_wp and wp_u_end_rel_lo is not None and cum_dwp_total is not None and obs_k.get("mv_write_point_pos") is not None:
            wp_slew_k = obs_k["mv_write_point_slew_nom"].to(torch.float64).clamp_min(1e-9)
            wp_lo_k = obs_k["mv_write_point_lo"].to(torch.float64)
            wp_hi_k = obs_k["mv_write_point_hi"].to(torch.float64)
            wp_anc_k = wp_lo_k + wp_u_end_rel_lo * wp_slew_k
            wp_off_cur = torch.gather((cum_dwp_total - cum_dwp_cur_list[idx_k])[donor_idx], 1, mv_slot_map)
            wp_off_prev = torch.gather((cum_dwp_total - cum_dwp_prev_list[idx_k])[donor_idx], 1, mv_slot_map)
            p_wp_pos = torch.minimum(torch.maximum(wp_anc_k - wp_off_cur * wp_slew_k, wp_lo_k), wp_hi_k) * mv_m64
            p_wp_prev = torch.minimum(torch.maximum(wp_anc_k - wp_off_prev * wp_slew_k, wp_lo_k), wp_hi_k) * mv_m64
            p_obs["mv_write_point_pos"] = p_wp_pos.to(obs_k["mv_write_point_pos"].dtype)
            wp_prev_raw = obs_k.get("mv_write_point_prev_pos")
            if wp_prev_raw is not None:
                p_obs["mv_write_point_prev_pos"] = p_wp_prev.to(wp_prev_raw.dtype)
            if obs_k.get("mv_write_point_achieved") is not None:
                if same_dim is None:
                    p_obs["mv_write_point_achieved"] = p_obs["mv_write_point_pos"].clone()
                else:
                    sd_b = same_dim.to(device=dev) > 0.5
                    p_obs["mv_write_point_achieved"] = torch.where(
                        sd_b, p_obs["mv_write_point_pos"], p_obs["mv_write_point_achieved"]
                    )
            if obs_k.get("mv_write_point_prev_achieved") is not None and wp_prev_raw is not None:
                if same_dim is None:
                    p_obs["mv_write_point_prev_achieved"] = p_obs["mv_write_point_prev_pos"].clone()
                else:
                    sd_b = same_dim.to(device=dev) > 0.5
                    p_obs["mv_write_point_prev_achieved"] = torch.where(
                        sd_b, p_obs["mv_write_point_prev_pos"], p_obs["mv_write_point_prev_achieved"]
                    )

        perm_act = torch.gather(act_k[donor_idx], 1, mv_slot_map) * obs_k["mv_mask"]
        perm_seq.append((p_obs, perm_act))  # type: ignore[arg-type]

    pre_cmd_tv_u = torch.stack(cmd_tv_steps, dim=0).mean(dim=0)
    pre_act_tv_u = torch.stack(act_tv_steps, dim=0).mean(dim=0)
    unit_has_act_c = unit_has_act_model.detach().cpu().tolist()
    pre_act_list: list[Optional[float]] = [
        float(v) if has_m else None
        for v, has_m in zip(pre_act_tv_u.detach().cpu().tolist(), unit_has_act_c)
    ]
    pre_act_mean = _mean_finite(pre_act_list)
    return {
        "real_seq": real_seq,
        "permuted_seq": perm_seq,
        "handover_state": handover_state,
        "handover_tick": n_pre,
        "handover_obs": handover_obs,
        "prehistory_steps": n_pre,
        "prehistory_cmd_tv": float(pre_cmd_tv_u.mean().item()),
        "prehistory_actuator_tv": _clean_float(pre_act_mean),
        "prehistory_cmd_tv_per_unit": pre_cmd_tv_u.detach().cpu().tolist(),
        "prehistory_actuator_tv_per_unit": pre_act_list,
    }


def _run_sliced_with_extra_split(
    batch: ProcessBatch,
    ctl_or_factory: ControllerOrFactory,
    *,
    steps: int,
    split_tick: int,
    units: Literal["normalized", "physical"],
    unpaired: bool,
    calm: bool,
    prehistory: Optional[Sequence[tuple[Obs, torch.Tensor]]],
    probe_schedule: Optional[torch.Tensor],
    initial_state: Optional[SimState] = None,
    start_tick: int = 0,
    handover_mode: Literal["none", "adjacent_continuous", "standalone_archive"] = "none",
    mask_probe_obs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one single pass returning `(standard_sliced_result, probe_vs_post_split)` with zero double-rollout."""
    ctl = _resolve_controller(ctl_or_factory)
    eff_unpaired = bool(unpaired or batch.meta.get("unpaired", False))
    res = _run_sliced_rollout_core(
        batch,
        ctl,
        steps=int(steps),
        units=units,
        unpaired=eff_unpaired,
        calm=calm,
        prehistory=prehistory,
        probe_schedule=probe_schedule,
        split_tick=split_tick,
        initial_state=initial_state,
        start_tick=start_tick,
        handover_mode=handover_mode,
        mask_probe_obs=mask_probe_obs,
    )
    split_info = res.pop("_split_info")
    return res, split_info


def _finalize_blind_arms(
    *,
    batch: ProcessBatch,
    ctl_or_factory: ControllerOrFactory,
    n_steps: int,
    eff_probe_steps: int,
    probe_amp: float,
    pre_bundle: dict[str, Any],
    in_ep_probe: torch.Tensor,
    cold_state: SimState,
    units: Literal["normalized", "physical"],
    calm: bool,
    handover_mode: Literal["adjacent_continuous", "standalone_archive"] = "adjacent_continuous",
    include_standalone_archive: bool = True,
) -> dict[str, Any]:
    pre_steps = int(pre_bundle["prehistory_steps"])
    handover_state: SimState = pre_bundle["handover_state"]
    handover_tick = int(pre_bundle["handover_tick"])

    hist_init_state = handover_state if handover_mode == "adjacent_continuous" else cold_state
    hist_start_tick = handover_tick if handover_mode == "adjacent_continuous" else 0

    arm_configs: list[
        tuple[
            str,
            Optional[Sequence[tuple[Obs, torch.Tensor]]],
            Optional[torch.Tensor],
            bool,
            SimState,
            int,
            Literal["none", "adjacent_continuous", "standalone_archive"],
            bool,
        ]
    ] = [
        ("real_history", pre_bundle["real_seq"], None, True, hist_init_state, hist_start_tick, handover_mode, False),
        ("permuted_history", pre_bundle["permuted_seq"], None, True, hist_init_state, hist_start_tick, handover_mode, False),
    ]
    if include_standalone_archive:
        arm_configs.append(
            ("standalone_archive", pre_bundle["real_seq"], None, True, cold_state, 0, "standalone_archive", False)
        )
    arm_configs.extend(
        [
            ("no_probe", None, None, False, cold_state, 0, "none", False),
            ("equal_budget_uninformative", None, in_ep_probe, False, cold_state, 0, "none", True),
            ("allow_probe", None, in_ep_probe, False, cold_state, 0, "none", False),
        ]
    )

    arms: dict[str, dict[str, Any]] = {}
    budget_table: dict[str, dict[str, Any]] = {}
    pre_cmd_tv = float(pre_bundle["prehistory_cmd_tv"])
    pre_act_tv: Optional[float] = pre_bundle["prehistory_actuator_tv"]

    for arm_name, pre_seq, p_sched, uses_pre, arm_init_st, arm_k0, arm_hm, arm_mask_probe in arm_configs:
        arm_res, split_info = _run_sliced_with_extra_split(
            batch,
            ctl_or_factory,
            steps=n_steps,
            split_tick=eff_probe_steps,
            units=units,
            unpaired=True,
            calm=calm,
            prehistory=pre_seq,
            probe_schedule=p_sched,
            initial_state=arm_init_st,
            start_tick=arm_k0,
            handover_mode=arm_hm,
            mask_probe_obs=arm_mask_probe,
        )
        full_lbl = arm_res["full_window_label"]
        full_w = arm_res["windows"][full_lbl]
        arm_cmd_tv = float(full_w["cmd_tv"]) if full_w["cmd_tv"] is not None else 0.0
        arm_act_tv: Optional[float] = float(full_w["actuator_tv"]) if full_w["actuator_tv"] is not None else None
        arm_pre_cmd = pre_cmd_tv if uses_pre else 0.0
        arm_pre_act: Optional[float] = (pre_act_tv if uses_pre else 0.0) if (arm_act_tv is not None) else None

        pw = split_info["probe_window"]
        pw_ticks = int(pw["n_ticks"])
        pw_cmd_travel = _clean_float(float(pw["cmd_tv"]) * float(pw_ticks)) if pw["cmd_tv"] is not None else None
        pw_act_travel = _clean_float(float(pw["actuator_tv"]) * float(pw_ticks)) if pw["actuator_tv"] is not None else None

        arm_res["arm"] = arm_name
        arm_res["probe_window"] = pw
        arm_res["post_probe_window"] = split_info["post_probe_window"]
        arm_res["prehistory_steps"] = pre_steps if uses_pre else 0
        arm_res["prehistory_cmd_tv"] = _clean_float(arm_pre_cmd)
        arm_res["prehistory_actuator_tv"] = _clean_float(arm_pre_act)
        arms[arm_name] = arm_res

        cum_act = _clean_float(arm_act_tv * float(n_steps)) if arm_act_tv is not None else None
        tot_act_incl_pre = (
            _clean_float(arm_act_tv * float(n_steps) + (arm_pre_act or 0.0) * float(pre_steps if uses_pre else 0))
            if arm_act_tv is not None
            else None
        )
        budget_table[arm_name] = {
            "handover_mode": arm_res["handover_mode"],
            "archive_discontinuous": arm_res["archive_discontinuous"],
            "borrowed_prev": arm_res["borrowed_prev"],
            "start_tick": arm_res["start_tick"],
            "probe_obs_masked": arm_res["probe_obs_masked"],
            "full_horizon_mean_loss": full_w["mean_loss"],
            "full_horizon_scored_loss": full_w["mean_scored_loss"],
            "full_horizon_cumulative_cost": arm_res["full_horizon_cumulative_cost"],
            "in_band_pct": full_w["in_band_pct"],
            "safe_pct": full_w["safe_pct"],
            "terminated_units": full_w["terminated_units"],
            "cmd_tv": full_w["cmd_tv"],
            "actuator_tv": full_w["actuator_tv"],
            "boundary_push_out_rate_pct": full_w.get("boundary_push_out_rate_pct"),
            "pre_clip_mean_abs_cmd": full_w.get("pre_clip_mean_abs_cmd"),
            "post_clip_mean_abs_cmd": full_w.get("post_clip_mean_abs_cmd"),
            "clip_eat_frac_pct": full_w.get("clip_eat_frac_pct"),
            "cumulative_cmd_travel": _clean_float(arm_cmd_tv * float(n_steps)),
            "cumulative_actuator_travel": cum_act,
            "probe_window_mean_loss": pw["mean_loss"],
            "probe_window_cmd_tv": pw["cmd_tv"],
            "probe_window_cmd_travel": pw_cmd_travel,
            "probe_window_actuator_tv": pw["actuator_tv"],
            "probe_window_actuator_travel": pw_act_travel,
            "post_probe_mean_loss": split_info["post_probe_window"]["mean_loss"],
            "post_probe_cmd_tv": split_info["post_probe_window"]["cmd_tv"],
            "post_probe_actuator_tv": split_info["post_probe_window"]["actuator_tv"],
            "prehistory_steps": pre_steps if uses_pre else 0,
            "prehistory_cmd_tv": _clean_float(arm_pre_cmd),
            "prehistory_actuator_tv": _clean_float(arm_pre_act),
            "total_cumulative_cmd_travel_incl_prehistory": _clean_float(
                arm_cmd_tv * float(n_steps) + arm_pre_cmd * float(pre_steps if uses_pre else 0)
            ),
            "total_cumulative_actuator_travel_incl_prehistory": tot_act_incl_pre,
        }

    def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return _clean_float(float(a) - float(b))

    def _abs_diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return _clean_float(abs(float(a) - float(b)))

    b_real = budget_table["real_history"]
    b_perm = budget_table["permuted_history"]
    b_nop = budget_table["no_probe"]
    b_uninf = budget_table["equal_budget_uninformative"]
    b_prb = budget_table["allow_probe"]

    equal_budget_check = {
        "arms_full_horizon_scored": True,
        "probe_cost_hidden": False,
        "handover_mode": handover_mode,
        "adjacent_handover_continuous": bool(handover_mode == "adjacent_continuous"),
        "borrowed_prev_forbidden": True,
        "probe_steps": eff_probe_steps,
        "probe_amp": float(probe_amp),
        "prehistory_steps": pre_steps,
        "arms": budget_table,
        "diagnostics": {
            "history_usage_loss_delta": _diff(b_perm["full_horizon_mean_loss"], b_real["full_horizon_mean_loss"]),
            "history_usage_cum_cost_delta": _diff(
                b_perm["full_horizon_cumulative_cost"], b_real["full_horizon_cumulative_cost"]
            ),
            "symmetry_break_loss_delta": _diff(b_nop["full_horizon_mean_loss"], b_prb["full_horizon_mean_loss"]),
            "symmetry_break_cum_cost_delta": _diff(
                b_nop["full_horizon_cumulative_cost"], b_prb["full_horizon_cumulative_cost"]
            ),
            "probe_information_value_loss_delta": _diff(
                b_uninf["full_horizon_mean_loss"], b_prb["full_horizon_mean_loss"]
            ),
            "probe_information_value_cum_cost_delta": _diff(
                b_uninf["full_horizon_cumulative_cost"], b_prb["full_horizon_cumulative_cost"]
            ),
            "probe_perturbation_cost_loss_delta": _diff(
                b_uninf["full_horizon_mean_loss"], b_nop["full_horizon_mean_loss"]
            ),
            "probe_budget_cmd_tv_gap_allow_vs_uninformative": _abs_diff(
                b_prb["probe_window_cmd_tv"], b_uninf["probe_window_cmd_tv"]
            ),
            "probe_budget_cmd_travel_gap_allow_vs_uninformative": _abs_diff(
                b_prb["probe_window_cmd_travel"], b_uninf["probe_window_cmd_travel"]
            ),
            "probe_window_loss_overhead": _diff(b_prb["probe_window_mean_loss"], b_nop["probe_window_mean_loss"]),
            "probe_window_cmd_tv_overhead": _diff(b_prb["probe_window_cmd_tv"], b_nop["probe_window_cmd_tv"]),
            "probe_window_actuator_tv_overhead": _diff(
                b_prb["probe_window_actuator_tv"], b_nop["probe_window_actuator_tv"]
            ),
            "full_horizon_cmd_tv_delta_allow_vs_no_probe": _diff(b_prb["cmd_tv"], b_nop["cmd_tv"]),
            "full_horizon_actuator_tv_delta_allow_vs_no_probe": _diff(b_prb["actuator_tv"], b_nop["actuator_tv"]),
        },
    }

    return {
        "suite": "dev-blind-12x5",
        "kind": "blind_counterfactual",
        "n_units": batch.n,
        "dims": list(batch.dims[:4]),
        "steps": n_steps,
        "prior": "none",
        "unpaired": True,
        "wired": bool(batch.wiring_spec is not None),
        "handover_mode": handover_mode,
        "handover_tick": hist_start_tick,
        "probe_steps": eff_probe_steps,
        "probe_amp": float(probe_amp),
        "prehistory_steps": pre_steps,
        "arm_order": list(arms.keys()),
        "wiring_summary": _summarize_batch_wiring(batch),
        "fault_recovery_summary": _summarize_fault_recovery(batch, steps=n_steps, k_start=0),
        "equal_budget_check": equal_budget_check,
        "arms": arms,
    }


@torch.no_grad()
def _run_sliced_rollout_core(
    batch: ProcessBatch,
    ctl: PublicController,
    *,
    steps: int,
    units: Literal["normalized", "physical"],
    unpaired: bool,
    calm: bool,
    prehistory: Optional[Sequence[tuple[Obs, torch.Tensor]]],
    probe_schedule: Optional[torch.Tensor],
    split_tick: Optional[int] = None,
    probe_mode: Literal["external_override", "additive"] = "external_override",
    initial_state: Optional[SimState] = None,
    start_tick: int = 0,
    handover_mode: Literal["none", "adjacent_continuous", "standalone_archive"] = "none",
    mask_probe_obs: bool = False,
) -> dict[str, Any]:
    """Single-pass core rollout engine shared by standard suites and blind counterfactual arms."""
    n_steps = int(steps)
    k_start = int(start_tick)
    if k_start < 0:
        raise ValueError(f"start_tick must be >= 0, got {k_start}")
    four_windows, full_window = resolve_time_windows(n_steps)
    eff_unpaired = bool(unpaired or batch.meta.get("unpaired", False))
    n, ncv, nmv = batch.n, batch.ncv, batch.nmv
    dev = batch.device
    is_wired = batch.wiring_spec is not None

    eff_hm: Literal["none", "adjacent_continuous", "standalone_archive"] = handover_mode
    if prehistory is not None and eff_hm == "none":
        eff_hm = "adjacent_continuous" if initial_state is not None else "standalone_archive"
    if eff_hm == "adjacent_continuous" and initial_state is None:
        raise ValueError(
            "handover_mode='adjacent_continuous' requires live initial_state from prehistory "
            "(never reset the plant across an adjacent continuous handover)"
        )
    archive_discontinuous = bool(eff_hm == "standalone_archive")

    spec: PublicSpec = batch.public_spec(units=units, unpaired=eff_unpaired)
    st: SimState = initial_state.clone() if initial_state is not None else reset(batch, calm=calm)
    ctl.reset(spec)

    if prehistory is not None:
        has_ext_hook = callable(getattr(ctl, "observe_external_step", None))
        for pre_obs, pre_act in prehistory:
            if has_ext_hook:
                ctl.observe_external_step(pre_obs, pre_act)
            else:
                _ = ctl.act(pre_obs)
        if archive_discontinuous:
            # Explicit standalone-archive discontinuity: clear short-term causal context if supported;
            # NEVER borrow/patch `cv_prev` / `mv_prev_pos` across a physical plant reset!
            clear_fn = getattr(ctl, "clear_context", None)
            if callable(clear_fn):
                clear_fn()

    mvm_b = (batch.c["mvm"] > 0).to(dev)
    active_mvs_per_unit = mvm_b.to(torch.float64).sum(dim=-1).clamp_min(1.0)
    slew_b = batch.c["slew"].to(device=dev, dtype=torch.float64).clamp_min(1e-12)
    prc_b = ((batch.c["trk"] + batch.c["zon"]) > 0).to(dev)
    active_rows = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(device=dev, dtype=torch.float64)
    band_b = batch.c["bandf"].to(device=dev, dtype=torch.float64).clamp_min(1e-12)
    k_first_b = batch.k_first.to(device=dev, dtype=torch.long)

    if is_wired:
        assert batch.wiring_spec is not None
        role_id = batch.wiring_spec.role_id.to(dev)
        sp_modeled = mvm_b & ((role_id == ROLE_OUTER_PI_SP) | (role_id == ROLE_BUILT_IN_SP))
        drv_modeled = mvm_b & ((role_id == ROLE_DIRECT_ACTUATOR) | (role_id == ROLE_OUTER_PI_SP))
        act_modeled = mvm_b & ((role_id == ROLE_DIRECT_ACTUATOR) | (role_id == ROLE_OUTER_PI_SP))
        is_outer_b = mvm_b & (role_id == ROLE_OUTER_PI_SP)
        is_builtin_b = mvm_b & (role_id == ROLE_BUILT_IN_SP)
        is_direct_b = mvm_b & (role_id == ROLE_DIRECT_ACTUATOR)
    else:
        role_id = None
        sp_modeled = None
        drv_modeled = None
        act_modeled = mvm_b
        is_outer_b = None
        is_builtin_b = None
        is_direct_b = None

    act_modeled_cnt = act_modeled.to(torch.float64).sum(dim=-1)
    unit_has_act_model = act_modeled_cnt > 0.5

    eff_loss_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    eff_out_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    outside_any_t = torch.zeros((n_steps, n), dtype=torch.bool, device=dev)
    stopped_t = torch.zeros((n_steps, n), dtype=torch.bool, device=dev)
    cmd_tv_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    act_tv_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    sat_valid_cnt_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    sat_push_hit_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    sat_pre_abs_sum_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)
    sat_post_abs_sum_t = torch.zeros((n_steps, n), dtype=torch.float64, device=dev)

    if is_wired:
        sp_tv_port_t: Optional[torch.Tensor] = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=dev)
        drv_tv_port_t: Optional[torch.Tensor] = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=dev)
        act_tv_port_t: Optional[torch.Tensor] = torch.zeros((n_steps, n, nmv), dtype=torch.float64, device=dev)
    else:
        sp_tv_port_t = drv_tv_port_t = act_tv_port_t = None

    yt_init = st.yt.to(device=dev, dtype=torch.float64).clone()
    target_init = st.target.to(device=dev, dtype=torch.float64).clone()
    d_init = st.d.to(device=dev, dtype=torch.float64).clone()
    seg0 = batch.seg_at(k_start)
    dlev0 = batch.params(seg0, k_start)["dlev"].to(device=dev, dtype=torch.float64) if batch.ndq > 0 else None

    yt_hist = torch.zeros((n_steps, n, ncv), dtype=torch.float64, device=dev)
    target_step_hit = torch.zeros((n_steps, n), dtype=torch.bool, device=dev)
    dlev_step_hit = torch.zeros((n_steps, n), dtype=torch.bool, device=dev)
    d_dev_hit = torch.zeros((n_steps, n), dtype=torch.bool, device=dev)
    auth_hist = torch.zeros((n_steps, n, nmv), dtype=torch.bool, device=dev)

    init_fail = st.fail.to(device=dev, dtype=torch.bool)
    init_trip = st.tripped.to(device=dev, dtype=torch.bool)
    stopped_run = (init_fail | init_trip).clone()
    first_trip_tick = torch.where(
        init_trip,
        torch.zeros((n,), dtype=torch.long, device=dev),
        torch.full((n,), -1, dtype=torch.long, device=dev),
    )
    first_fail_tick = torch.where(
        init_fail,
        torch.zeros((n,), dtype=torch.long, device=dev),
        torch.full((n,), -1, dtype=torch.long, device=dev),
    )
    first_stop_tick = torch.where(
        stopped_run,
        torch.zeros((n,), dtype=torch.long, device=dev),
        torch.full((n,), -1, dtype=torch.long, device=dev),
    )

    probe_len = int(probe_schedule.shape[0]) if probe_schedule is not None else 0
    probe_dev = probe_schedule.to(device=dev, dtype=batch.dtype) if probe_schedule is not None else None
    has_ext_hook = callable(getattr(ctl, "observe_external_step", None))
    eff_mask_probe = bool(mask_probe_obs and probe_dev is not None and probe_len > 0)

    for k in range(n_steps):
        k_abs = k_start + k
        obs = observe(batch, st, k_abs, units=units, unpaired=eff_unpaired)
        if "mv_write_auth" in obs and obs["mv_write_auth"] is not None:
            wa_pub = obs["mv_write_auth"]
            wa_t = wa_pub if isinstance(wa_pub, torch.Tensor) else torch.as_tensor(wa_pub)
            wa_t = wa_t.to(device=dev)
            if wa_t.ndim == 1:
                wa_t = wa_t.unsqueeze(0)
            auth_hist[k] = (_unpermute_mv_tensor(batch, wa_t) > 0.5) & mvm_b
        else:
            auth_hist[k] = mvm_b

        tgt_now = st.target.to(device=dev, dtype=torch.float64)
        target_step_hit[k] = (((tgt_now - target_init).abs() > (1e-6 * band_b)) & prc_b).any(dim=-1)
        if dlev0 is not None:
            dlev_k = batch.params(batch.seg_at(k_abs), k_abs)["dlev"].to(device=dev, dtype=torch.float64)
            dlev_step_hit[k] = ((dlev_k - dlev0).abs() > 1e-6).any(dim=-1)

        if probe_dev is not None and k < probe_len:
            p_k = probe_dev[k]
            if eff_mask_probe:
                # Equal-budget uninformative control: execute exact same probe command budget on the plant
                # WITHOUT leaking probe-window observations to the controller!
                raw_a = p_k
            elif probe_mode == "external_override":
                if has_ext_hook:
                    ctl.observe_external_step(obs, p_k)
                else:
                    _ = ctl.act(obs)
                raw_a = p_k
            else:
                ctl_a = _normalize_action(ctl.act(obs), n, nmv, dev, batch.dtype)
                raw_a = (ctl_a + p_k).clamp(-1.0, 1.0)
        else:
            if eff_mask_probe and k == probe_len:
                # Ensure controller enters post-probe control 100% cold (zero directional info from probe).
                ctl.reset(spec)
            raw_a = ctl.act(obs)

        a = _normalize_action(raw_a, n, nmv, dev, batch.dtype)
        bad_action = ~torch.isfinite(a).all(dim=-1)

        # Factual pre-clip vs post-clip boundary push-out diagnostics strictly over alive writable (unit, mv, tick) entries.
        # Matches #584#issuecomment-7945531380 on unwired suites and also inspects pre-clip neural requests on wired suites.
        use_ctl_raw = (probe_dev is None) or (k >= probe_len)
        ctl_raw_attr = getattr(ctl, "last_raw_action", None) if use_ctl_raw else None
        if ctl_raw_attr is not None:
            a_pre_clip = _normalize_action(ctl_raw_attr, n, nmv, dev, batch.dtype)
        else:
            a_pre_clip = a
        auth_sat_k, clip_sat_k = compute_public_write_auth_and_clip(
            obs, a_pre_clip, device=dev, unbatched=False
        )
        alive_pre_k = (~(st.fail | st.tripped).to(device=dev, dtype=torch.bool)) & (~stopped_run)
        valid_sat_k = auth_sat_k & alive_pre_k[:, None]
        use_wp_k = (
            obs.get("mv_write_point_pos") is not None
            and obs.get("mv_write_point_lo") is not None
            and obs.get("mv_write_point_hi") is not None
            and obs.get("mv_write_point_slew_nom") is not None
        )
        if use_wp_k:
            pos_raw, lo_raw, hi_raw = obs["mv_write_point_pos"], obs["mv_write_point_lo"], obs["mv_write_point_hi"]
        else:
            pos_raw, lo_raw, hi_raw = obs["mv_pos"], obs["mv_lo"], obs["mv_hi"]
        pos_k = (pos_raw if isinstance(pos_raw, torch.Tensor) else torch.as_tensor(pos_raw)).to(device=dev, dtype=torch.float64)
        lo_k = (lo_raw if isinstance(lo_raw, torch.Tensor) else torch.as_tensor(lo_raw)).to(device=dev, dtype=torch.float64)
        hi_k = (hi_raw if isinstance(hi_raw, torch.Tensor) else torch.as_tensor(hi_raw)).to(device=dev, dtype=torch.float64)
        if pos_k.ndim == 1:
            pos_k, lo_k, hi_k = pos_k.unsqueeze(0), lo_k.unsqueeze(0), hi_k.unsqueeze(0)
        z_sat_k = (pos_k - lo_k) / (hi_k - lo_k).clamp_min(1e-12)
        a_raw_f64 = torch.nan_to_num(
            a_pre_clip.to(device=dev, dtype=torch.float64), nan=0.0, posinf=1.0, neginf=-1.0
        ).clamp(-1.0, 1.0)
        a_clip_f64 = torch.nan_to_num(
            clip_sat_k.to(device=dev, dtype=torch.float64), nan=0.0, posinf=1.0, neginf=-1.0
        ).clamp(-1.0, 1.0)
        valid_sat_f = valid_sat_k.to(torch.float64)
        push_out_k = valid_sat_k & (
            ((z_sat_k < 1e-5) & (a_raw_f64 < -1e-5)) | ((z_sat_k > 1.0 - 1e-5) & (a_raw_f64 > 1e-5))
        )
        sat_valid_cnt_t[k] = valid_sat_f.sum(dim=-1)
        sat_push_hit_t[k] = push_out_k.to(torch.float64).sum(dim=-1)
        sat_pre_abs_sum_t[k] = (a_raw_f64.abs() * valid_sat_f).sum(dim=-1)
        sat_post_abs_sum_t[k] = (a_clip_f64.abs() * valid_sat_f).sum(dim=-1)

        u_before = st.u.to(device=dev, dtype=torch.float64)
        xv_before = st.xv.to(device=dev, dtype=torch.float64)
        if is_wired and st.wiring_state is not None:
            sp_before = st.wiring_state.effective_sp.to(device=dev, dtype=torch.float64)
            drv_before = st.wiring_state.drive_cmd.to(device=dev, dtype=torch.float64)
            act_before = st.wiring_state.actual_pos.to(device=dev, dtype=torch.float64)
        else:
            sp_before = drv_before = act_before = None

        st, out = step(batch, st, a, k_abs, guard_mode="adaptive", calm=calm, unpermute=True)

        fail_k = bad_action | out.fail | (~torch.isfinite(out.loss))
        trip_k = out.trip
        ev_k = fail_k | trip_k

        first_fail_tick = torch.where((first_fail_tick < 0) & fail_k, torch.full_like(first_fail_tick, k), first_fail_tick)
        first_trip_tick = torch.where((first_trip_tick < 0) & trip_k, torch.full_like(first_trip_tick, k), first_trip_tick)
        first_stop_tick = torch.where((first_stop_tick < 0) & ev_k, torch.full_like(first_stop_tick, k), first_stop_tick)

        stopped_run = stopped_run | ev_k
        stopped_t[k] = stopped_run

        loss64 = out.loss.to(device=dev, dtype=torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss_t[k] = torch.where(stopped_run, torch.full_like(loss64, L_FAIL), loss64)
        out_cnt_k = out.outside.to(device=dev, dtype=torch.float64).sum(dim=-1)
        eff_out_t[k] = torch.where(stopped_run, active_rows, out_cnt_k)
        outside_any_t[k] = stopped_run | (out_cnt_k > 0.5)

        alive_f = (~stopped_run).to(torch.float64)
        if is_wired and st.wiring_state is not None:
            assert sp_before is not None and drv_before is not None and act_before is not None
            assert sp_modeled is not None and drv_modeled is not None
            assert is_outer_b is not None and is_builtin_b is not None and is_direct_b is not None
            assert sp_tv_port_t is not None and drv_tv_port_t is not None and act_tv_port_t is not None

            sp_after = st.wiring_state.effective_sp.to(device=dev, dtype=torch.float64)
            drv_after = st.wiring_state.drive_cmd.to(device=dev, dtype=torch.float64)
            act_after = st.wiring_state.actual_pos.to(device=dev, dtype=torch.float64)
            u_after = st.u.to(device=dev, dtype=torch.float64)

            dsp_norm = ((sp_after - sp_before).abs() / slew_b) * sp_modeled.to(torch.float64) * alive_f[:, None]
            ddrv_norm = ((drv_after - drv_before).abs() / slew_b) * drv_modeled.to(torch.float64) * alive_f[:, None]
            dact_norm = ((act_after - act_before).abs() / slew_b) * act_modeled.to(torch.float64) * alive_f[:, None]
            du_fallback = ((u_after - u_before).abs() / slew_b) * mvm_b.to(torch.float64) * alive_f[:, None]
            dcmd_norm = torch.where(
                is_outer_b | is_builtin_b, dsp_norm, torch.where(is_direct_b, ddrv_norm, du_fallback)
            )
            sp_tv_port_t[k] = dsp_norm
            drv_tv_port_t[k] = ddrv_norm
            act_tv_port_t[k] = dact_norm
            cmd_tv_t[k] = dcmd_norm.sum(dim=-1) / active_mvs_per_unit
            act_tv_t[k] = torch.where(
                unit_has_act_model,
                dact_norm.sum(dim=-1) / act_modeled_cnt.clamp_min(1.0),
                torch.zeros_like(active_mvs_per_unit),
            )
        else:
            du_norm = ((st.u.to(device=dev, dtype=torch.float64) - u_before).abs() / slew_b) * mvm_b.to(torch.float64)
            dxv_norm = ((st.xv.to(device=dev, dtype=torch.float64) - xv_before).abs() / slew_b) * mvm_b.to(torch.float64)
            cmd_tv_t[k] = (du_norm.sum(dim=-1) / active_mvs_per_unit) * alive_f
            act_tv_t[k] = (dxv_norm.sum(dim=-1) / active_mvs_per_unit) * alive_f

        yt_hist[k] = st.yt.to(device=dev, dtype=torch.float64)
        if batch.ndq > 0:
            d_dev_hit[k] = ((st.d.to(device=dev, dtype=torch.float64) - d_init).abs() > 0.15).any(dim=-1)

    eff_loss_c = eff_loss_t.detach().cpu()
    eff_out_c = eff_out_t.detach().cpu()
    outside_any_c = outside_any_t.detach().cpu()
    stopped_c = stopped_t.detach().cpu()
    cmd_tv_c = cmd_tv_t.detach().cpu()
    act_tv_c = act_tv_t.detach().cpu()
    sat_valid_cnt_c = sat_valid_cnt_t.detach().cpu()
    sat_push_hit_c = sat_push_hit_t.detach().cpu()
    sat_pre_abs_sum_c = sat_pre_abs_sum_t.detach().cpu()
    sat_post_abs_sum_c = sat_post_abs_sum_t.detach().cpu()
    yt_init_c = yt_init.detach().cpu()
    yt_hist_c = yt_hist.detach().cpu()
    target_step_c = target_step_hit.detach().cpu()
    dlev_step_c = dlev_step_hit.detach().cpu()
    d_dev_c = d_dev_hit.detach().cpu()
    auth_hist_c = auth_hist.detach().cpu()
    prc_c = prc_b.detach().cpu()
    band_c = band_b.detach().cpu()
    active_rows_c = active_rows.detach().cpu()
    k_first_c = k_first_b.detach().cpu()
    first_trip_c = first_trip_tick.detach().cpu()
    first_fail_c = first_fail_tick.detach().cpu()
    first_stop_c = first_stop_tick.detach().cpu()
    unit_has_act_c = unit_has_act_model.detach().cpu()
    mvm_c = mvm_b.detach().cpu()

    if is_wired:
        assert role_id is not None and sp_modeled is not None and drv_modeled is not None
        assert sp_tv_port_t is not None and drv_tv_port_t is not None and act_tv_port_t is not None
        role_id_c = role_id.detach().cpu()
        sp_mod_c = sp_modeled.detach().cpu()
        drv_mod_c = drv_modeled.detach().cpu()
        act_mod_c = act_modeled.detach().cpu()
        sp_port_c = sp_tv_port_t.detach().cpu()
        drv_port_c = drv_tv_port_t.detach().cpu()
        act_port_c = act_tv_port_t.detach().cpu()
    else:
        role_id_c = sp_mod_c = drv_mod_c = act_mod_c = None
        sp_port_c = drv_port_c = act_port_c = None

    sched_k0_zero = torch.zeros((n,), dtype=torch.bool)
    if is_wired and batch.wiring_spec is not None and batch.wiring_spec.auth_schedule is not None:
        rev0, man0 = batch.wiring_spec.auth_schedule.state_at(k_start)
        sched_k0_zero = ((rev0 | man0).detach().cpu() & mvm_c).any(dim=-1)

    fault_k0_c = torch.full((n,), -1, dtype=torch.long)
    if batch.faults is not None and batch.faults.n_slots > 0:
        f_act = batch.faults.active.detach().cpu()
        f_k0 = batch.faults.k0.detach().cpu() - k_start
        f_dur = batch.faults.dur.detach().cpu()
        in_win = f_act & ((f_k0 + f_dur) > 0) & (f_k0 < n_steps)
        f_eff = f_k0.clamp_min(0)
        f_min = torch.where(in_win, f_eff, torch.full_like(f_eff, n_steps + 1)).amin(dim=1)
        fault_k0_c = torch.where(f_min < n_steps, f_min, torch.full_like(f_min, -1))

    plant_names = batch.meta.get("plant_names")
    unit_families = batch.meta.get("unit_families")
    all_windows = list(four_windows) + [full_window]

    unit_records: list[dict[str, Any]] = []
    for u in range(n):
        ar_u = float(active_rows_c[u].item())
        kf_u = int(k_first_c[u].item())
        kf_rel = max(0, kf_u - k_start)
        ftrip_u = int(first_trip_c[u].item())
        ffail_u = int(first_fail_c[u].item())
        fstop_u = int(first_stop_c[u].item())
        has_act_u = bool(unit_has_act_c[u].item())

        win_dict: dict[str, dict[str, Any]] = {}
        for slot, label, a, b in all_windows:
            base = _slice_unit_window_stats(
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=has_act_u,
                active_rows_u=ar_u,
                start=a,
                end=b,
            )
            sc_a = max(a, kf_rel)
            if sc_a < b:
                sc_loss: Optional[float] = float(eff_loss_c[sc_a:b, u].mean().item())
                sc_tot_act = float(b - sc_a) * ar_u
                sc_in_band: Optional[float] = (
                    100.0 * (1.0 - float(eff_out_c[sc_a:b, u].sum().item()) / sc_tot_act)
                    if sc_tot_act > 0.0
                    else None
                )
            else:
                sc_loss = float(L_FAIL) if (slot == "full" and fstop_u >= 0) else None
                sc_in_band = None

            sat_u_w = _compute_saturation_stats(
                float(sat_valid_cnt_c[a:b, u].sum().item()),
                float(sat_push_hit_c[a:b, u].sum().item()),
                float(sat_pre_abs_sum_c[a:b, u].sum().item()),
                float(sat_post_abs_sum_c[a:b, u].sum().item()),
            )
            w_entry: dict[str, Any] = {
                "slot": slot,
                "label": label,
                "start_tick": a,
                "end_tick": b,
                "n_ticks": b - a,
                "loss": base["loss"],
                "scored_loss": _clean_float(sc_loss),
                "in_band_pct": base["in_band_pct"],
                "scored_in_band_pct": _clean_float(sc_in_band),
                "terminated": bool(stopped_c[a:b, u].any().item()),
                "terminated_in_window": (fstop_u >= a) and (fstop_u < b),
                "first_trip_tick": None if ftrip_u < 0 else ftrip_u,
                "first_fail_tick": None if ffail_u < 0 else ffail_u,
                "first_stop_tick": None if fstop_u < 0 else fstop_u,
                "cmd_tv": base["cmd_tv"],
                "actuator_tv": base["actuator_tv"],
                **sat_u_w,
            }
            if is_wired:
                assert role_id_c is not None and sp_mod_c is not None and drv_mod_c is not None and act_mod_c is not None
                assert sp_port_c is not None and drv_port_c is not None and act_port_c is not None
                ports_list: list[dict[str, Any]] = []
                sp_vals: list[float] = []
                drv_vals: list[float] = []
                act_vals: list[float] = []
                for j in range(nmv):
                    sp_v = float(sp_port_c[a:b, u, j].mean().item()) if bool(sp_mod_c[u, j].item()) else None
                    drv_v = float(drv_port_c[a:b, u, j].mean().item()) if bool(drv_mod_c[u, j].item()) else None
                    act_v_j = float(act_port_c[a:b, u, j].mean().item()) if bool(act_mod_c[u, j].item()) else None
                    if sp_v is not None:
                        sp_vals.append(sp_v)
                    if drv_v is not None:
                        drv_vals.append(drv_v)
                    if act_v_j is not None:
                        act_vals.append(act_v_j)
                    ports_list.append(
                        {
                            "port_idx": j,
                            "active": bool(mvm_c[u, j].item()),
                            "role": ROLE_NAMES[int(role_id_c[u, j].item())],
                            "sp_tv": _clean_float(sp_v),
                            "drive_cmd_tv": _clean_float(drv_v),
                            "actual_actuator_tv": _clean_float(act_v_j),
                        }
                    )
                w_entry["sp_tv"] = _clean_float(_mean_finite(sp_vals))
                w_entry["drive_cmd_tv"] = _clean_float(_mean_finite(drv_vals))
                w_entry["actual_actuator_tv"] = _clean_float(_mean_finite(act_vals))
                w_entry["wired_ports"] = ports_list
            win_dict[label] = w_entry

        dist_cands: list[int] = []
        if 0 < kf_rel < n_steps:
            dist_cands.append(kf_rel)
        tgt_nz = target_step_c[:, u].nonzero(as_tuple=False).flatten()
        if tgt_nz.numel() > 0:
            dist_cands.append(int(tgt_nz[0].item()))
        dlev_nz = dlev_step_c[:, u].nonzero(as_tuple=False).flatten()
        if dlev_nz.numel() > 0:
            dist_cands.append(int(dlev_nz[0].item()))
        if not dist_cands:
            ddev_nz = d_dev_c[:, u].nonzero(as_tuple=False).flatten()
            if ddev_nz.numel() > 0:
                dist_cands.append(int(ddev_nz[0].item()))
        if not dist_cands and int(fault_k0_c[u].item()) >= 0:
            dist_cands.append(int(fault_k0_c[u].item()))
        k_dist: Optional[int] = min(dist_cands) if dist_cands else None

        k_vis: Optional[int] = None
        if k_dist is not None and bool(prc_c[u].any().item()):
            cv_pre = yt_hist_c[k_dist - 1, u] if k_dist > 0 else yt_init_c[u]
            thresh = 0.25 * band_c[u]
            diffs = (yt_hist_c[k_dist:, u] - cv_pre[None, :]).abs()
            hit_vis = ((diffs > thresh[None, :]) & prc_c[u][None, :]).any(dim=-1)
            vis_nz = hit_vis.nonzero(as_tuple=False).flatten()
            if vis_nz.numel() > 0:
                k_vis = int(k_dist + int(vis_nz[0].item()))

        k_auth_loss: Optional[int] = None
        k_auth_rec: Optional[int] = None
        if bool(sched_k0_zero[u].item()):
            k_auth_loss = 0
        else:
            for k in range(1, n_steps):
                if bool((auth_hist_c[k - 1, u] & (~auth_hist_c[k, u])).any().item()):
                    k_auth_loss = k
                    break
        if k_auth_loss is not None:
            for k in range(k_auth_loss + 1, n_steps):
                if bool(((~auth_hist_c[k - 1, u]) & auth_hist_c[k, u]).any().item()):
                    k_auth_rec = k
                    break

        events_u = {
            "first_disturbance": _build_event_slice(
                k_ev=k_dist,
                steps=n_steps,
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                outside_any_u=outside_any_c[:, u],
                stopped_u=stopped_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=has_act_u,
                active_rows_u=ar_u,
            ),
            "first_visible_response": _build_event_slice(
                k_ev=k_vis,
                steps=n_steps,
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                outside_any_u=outside_any_c[:, u],
                stopped_u=stopped_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=has_act_u,
                active_rows_u=ar_u,
                extra={
                    "lag_from_disturbance_ticks": (
                        int(k_vis - k_dist) if (k_vis is not None and k_dist is not None) else None
                    )
                },
            ),
            "auth_loss": _build_event_slice(
                k_ev=k_auth_loss,
                steps=n_steps,
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                outside_any_u=outside_any_c[:, u],
                stopped_u=stopped_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=has_act_u,
                active_rows_u=ar_u,
            ),
            "auth_recovery": _build_event_slice(
                k_ev=k_auth_rec,
                steps=n_steps,
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                outside_any_u=outside_any_c[:, u],
                stopped_u=stopped_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=has_act_u,
                active_rows_u=ar_u,
            ),
        }
        u_meta: dict[str, Any] = {
            "unit_idx": u,
            "k_first": kf_u,
            "active_cv_rows": int(round(ar_u)),
            "active_mvs": int(mvm_c[u].sum().item()),
            "is_integrating": bool(((batch.c["integ"][u].detach().cpu() > 0) & prc_c[u]).any().item()),
            "has_zone_cv": bool((batch.c["zon"][u].detach().cpu() > 0).any().item()),
            "cumulative_cost": _clean_float(float(eff_loss_c[:, u].sum().item())),
            "windows": win_dict,
            "events": events_u,
        }
        if isinstance(plant_names, (list, tuple)) and u < len(plant_names):
            u_meta["plant_name"] = str(plant_names[u])
        if isinstance(unit_families, (list, tuple)) and u < len(unit_families):
            u_meta["family"] = str(unit_families[u])
        unit_records.append(u_meta)

    window_summary: dict[str, dict[str, Any]] = {}
    for slot, label, a, b in all_windows:
        u_ws = [u["windows"][label] for u in unit_records]
        losses_w = [w["loss"] for w in u_ws]
        sc_losses_w = [w["scored_loss"] for w in u_ws]
        in_band_w = [w["in_band_pct"] for w in u_ws]
        sc_in_band_w = [w["scored_in_band_pct"] for w in u_ws]
        cmd_tvs_w = [w["cmd_tv"] for w in u_ws]
        act_tvs_w = [w["actuator_tv"] for w in u_ws]
        term_cnt = sum(1 for w in u_ws if w["terminated"])
        term_in_cnt = sum(1 for w in u_ws if w["terminated_in_window"])
        trip_cnt = sum(1 for w in u_ws if w["first_trip_tick"] is not None and w["first_trip_tick"] < b)

        sat_agg_w = _compute_saturation_stats(
            float(sat_valid_cnt_c[a:b].sum().item()),
            float(sat_push_hit_c[a:b].sum().item()),
            float(sat_pre_abs_sum_c[a:b].sum().item()),
            float(sat_post_abs_sum_c[a:b].sum().item()),
        )
        agg: dict[str, Any] = {
            "slot": slot,
            "label": label,
            "start_tick": a,
            "end_tick": b,
            "n_ticks": b - a,
            "mean_loss": _clean_float(_mean_finite(losses_w)),
            "median_loss": _clean_float(_quantile_finite(losses_w, 0.5)),
            "p90_loss": _clean_float(_quantile_finite(losses_w, 0.9)),
            "mean_scored_loss": _clean_float(_mean_finite(sc_losses_w)),
            "in_band_pct": _clean_float(_mean_finite(in_band_w)),
            "scored_in_band_pct": _clean_float(_mean_finite(sc_in_band_w)),
            "terminated_units": int(term_cnt),
            "terminated_in_window_units": int(term_in_cnt),
            "tripped_units": int(trip_cnt),
            "safe_pct": _clean_float(100.0 * (1.0 - float(term_cnt) / float(max(n, 1)))),
            "cmd_tv": _clean_float(_mean_finite(cmd_tvs_w)),
            "actuator_tv": _clean_float(_mean_finite(act_tvs_w)),
            **sat_agg_w,
        }
        if is_wired:
            agg["sp_tv"] = _clean_float(_mean_finite([w.get("sp_tv") for w in u_ws]))
            agg["drive_cmd_tv"] = _clean_float(_mean_finite([w.get("drive_cmd_tv") for w in u_ws]))
            agg["actual_actuator_tv"] = _clean_float(_mean_finite([w.get("actual_actuator_tv") for w in u_ws]))
        window_summary[label] = agg

    four_labels = [lbl for _, lbl, _, _ in four_windows]
    worst_label = max(
        four_labels,
        key=lambda lbl: (
            -1.0 if window_summary[lbl]["mean_loss"] is None else float(window_summary[lbl]["mean_loss"])
        ),
    )

    result: dict[str, Any] = {
        "n_units": n,
        "dims": list(batch.dims[:4]),
        "steps": n_steps,
        "window_mode": "canonical_720" if n_steps == 720 else "scaled",
        "window_labels": four_labels,
        "full_window_label": full_window[1],
        "worst_window": worst_label,
        "wired": bool(is_wired),
        "unpaired": bool(eff_unpaired),
        "units_mode": units,
        "handover_mode": eff_hm,
        "archive_discontinuous": archive_discontinuous,
        "borrowed_prev": False,
        "start_tick": k_start,
        "probe_obs_masked": eff_mask_probe,
        "full_horizon_mean_loss": window_summary[full_window[1]]["mean_loss"],
        "full_horizon_mean_scored_loss": window_summary[full_window[1]]["mean_scored_loss"],
        "full_horizon_cumulative_cost": _clean_float(
            _mean_finite([u["cumulative_cost"] for u in unit_records])
        ),
        "boundary_push_out_rate_pct": window_summary[full_window[1]]["boundary_push_out_rate_pct"],
        "late_boundary_push_out_rate_pct": window_summary[four_windows[-1][1]]["boundary_push_out_rate_pct"],
        "pre_clip_mean_abs_cmd": window_summary[full_window[1]]["pre_clip_mean_abs_cmd"],
        "post_clip_mean_abs_cmd": window_summary[full_window[1]]["post_clip_mean_abs_cmd"],
        "clip_eat_frac_pct": window_summary[full_window[1]]["clip_eat_frac_pct"],
        "windows": window_summary,
        "event_summary": _aggregate_event_summaries(unit_records),
        "wiring_summary": _summarize_batch_wiring(batch),
        "fault_recovery_summary": _summarize_fault_recovery(
            batch,
            steps=n_steps,
            k_start=k_start,
            eff_loss_c=eff_loss_c,
            eff_out_c=eff_out_c,
            outside_any_c=outside_any_c,
            stopped_c=stopped_c,
            cmd_tv_c=cmd_tv_c,
            act_tv_c=act_tv_c,
            unit_has_act_c=unit_has_act_c,
            active_rows_c=active_rows_c,
        ),
        "units": unit_records,
    }

    if split_tick is not None:
        s_t = max(1, min(int(split_tick), n_steps - 1))
        p_stats = [
            _slice_unit_window_stats(
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=bool(unit_has_act_c[u].item()),
                active_rows_u=float(active_rows_c[u].item()),
                start=0,
                end=s_t,
            )
            for u in range(n)
        ]
        post_stats = [
            _slice_unit_window_stats(
                eff_loss_u=eff_loss_c[:, u],
                eff_out_u=eff_out_c[:, u],
                cmd_tv_u=cmd_tv_c[:, u],
                act_tv_u=act_tv_c[:, u],
                act_has_model=bool(unit_has_act_c[u].item()),
                active_rows_u=float(active_rows_c[u].item()),
                start=s_t,
                end=n_steps,
            )
            for u in range(n)
        ]
        result["_split_info"] = {
            "probe_window": {
                "start_tick": 0,
                "end_tick": s_t,
                "n_ticks": s_t,
                "mean_loss": _clean_float(_mean_finite([x["loss"] for x in p_stats])),
                "in_band_pct": _clean_float(_mean_finite([x["in_band_pct"] for x in p_stats])),
                "cmd_tv": _clean_float(_mean_finite([x["cmd_tv"] for x in p_stats])),
                "actuator_tv": _clean_float(_mean_finite([x["actuator_tv"] for x in p_stats])),
            },
            "post_probe_window": {
                "start_tick": s_t,
                "end_tick": n_steps,
                "n_ticks": n_steps - s_t,
                "mean_loss": _clean_float(_mean_finite([x["loss"] for x in post_stats])),
                "in_band_pct": _clean_float(_mean_finite([x["in_band_pct"] for x in post_stats])),
                "cmd_tv": _clean_float(_mean_finite([x["cmd_tv"] for x in post_stats])),
                "actuator_tv": _clean_float(_mean_finite([x["actuator_tv"] for x in post_stats])),
            },
        }
    return result


@torch.no_grad()
def run_sliced_rollout(
    batch: BatchOrWorkOrder,
    ctl_or_factory: ControllerOrFactory,
    *,
    steps: int = DEFAULT_STEPS,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    calm: bool = False,
    prehistory: Optional[Sequence[tuple[Obs, torch.Tensor]]] = None,
    probe_schedule: Optional[torch.Tensor] = None,
    probe_mode: Literal["external_override", "additive"] = "external_override",
    initial_state: Optional[SimState] = None,
    start_tick: int = 0,
    handover_mode: Literal["none", "adjacent_continuous", "standalone_archive"] = "none",
    mask_probe_obs: bool = False,
) -> dict[str, Any]:
    """Execute one continuous public-interface rollout and compute 4-window + event-aligned diagnostics.

    Accepts either a `ProcessBatch` or an `HflashWorkOrder` across unwired, `direct_actuator`,
    `built_in_sp` (`native_sp`), `outer_pi_sp`, and `mixed` wirings on a single continuous timeline.
    Strictly isolates the controller behind `observe(...)` -> `ctl.act(obs)` (rejecting `PRIVILEGED=True`).
    All physical stem (`xv`) and wired per-port (`sp_tv`, `drive_cmd_tv`, `actual_actuator_tv`) metrics
    are measured solely inside this simulator harness and NEVER passed to `ctl`.
    """
    pb, init_st = _unwrap_batch_and_state(batch, initial_state)
    ctl = _resolve_controller(ctl_or_factory)
    return _run_sliced_rollout_core(
        pb,
        ctl,
        steps=steps,
        units=units,
        unpaired=unpaired,
        calm=calm,
        prehistory=prehistory,
        probe_schedule=probe_schedule,
        split_tick=None,
        probe_mode=probe_mode,
        initial_state=init_st,
        start_tick=start_tick,
        handover_mode=handover_mode,
        mask_probe_obs=mask_probe_obs,
    )


@torch.no_grad()
def run_blind_counterfactual_suite(
    batch: BatchOrWorkOrder,
    ctl_or_factory: ControllerOrFactory,
    *,
    steps: int = DEFAULT_STEPS,
    probe_steps: Optional[int] = None,
    probe_amp: float = 0.25,
    prehistory_steps: Optional[int] = None,
    units: Literal["normalized", "physical"] = "normalized",
    calm: bool = False,
    handover_mode: Literal["adjacent_continuous", "standalone_archive"] = "adjacent_continuous",
    include_standalone_archive: bool = True,
    initial_state: Optional[SimState] = None,
) -> dict[str, Any]:
    """Run the separated Continuous-Handover & Equal-Budget Blind Counterfactual (`dev-blind-12x5`, `prior=none`).

    Accepts either a `ProcessBatch` or an `HflashWorkOrder` across unwired, `direct_actuator`,
    `built_in_sp` (`native_sp`), `outer_pi_sp`, and `mixed` wirings.

    Evaluates the SAME controller across cleanly separated counterfactual arms:
      History / Handover attribution:
        1. `real_history`               : continuous adjacent handover at `k = W_pre` on live `s_handover`
        2. `permuted_history`           : IDENTICAL live `s_handover` at `k = W_pre` with sign-swapped cross-unit history
        3. `standalone_archive`         : explicit discontinuous archive (`archive_discontinuous=True`, fresh reset,
                                          calls `clear_context()`, NEVER borrows `prev` across reset)
      Cold-start active-probing attribution (identical `s0 = reset(b)` at `k = 0`):
        4. `no_probe`                   : cold-start blind (`sigma=0`, zero probe)
        5. `equal_budget_uninformative` : IDENTICAL probe command budget during `t=0..probe_steps-1` with
                                          probe observations masked/reset so pure perturbation cost is matched
        6. `allow_probe`                : IDENTICAL probe command budget during `t=0..probe_steps-1` with
                                          controller observing the real probe response (isolates pure info value!)
    """
    if handover_mode not in ("adjacent_continuous", "standalone_archive"):
        raise ValueError(
            f"Unsupported handover_mode={handover_mode!r}; expected 'adjacent_continuous' or 'standalone_archive'"
        )
    pb, init_st = _unwrap_batch_and_state(batch, initial_state)
    n_steps = int(steps)
    eff_probe_steps = (
        int(probe_steps)
        if probe_steps is not None
        else (16 if n_steps >= 64 else max(4, min(16, n_steps // 4)))
    )
    eff_probe_steps = max(2, min(eff_probe_steps, n_steps - 1))
    eff_pre_steps = (
        int(prehistory_steps)
        if prehistory_steps is not None
        else (32 if n_steps >= 32 else max(8, n_steps))
    )

    cold_state = init_st.clone() if init_st is not None else reset(pb, calm=calm)
    pre_bundle = _generate_blind_prehistory(
        pb,
        prehistory_steps=eff_pre_steps,
        probe_amp=probe_amp,
        units=units,
        calm=calm,
        initial_state=cold_state,
    )
    in_ep_probe = _build_orthogonal_probe_schedule(pb, probe_steps=eff_probe_steps, amp=probe_amp)

    return _finalize_blind_arms(
        batch=pb,
        ctl_or_factory=ctl_or_factory,
        n_steps=n_steps,
        eff_probe_steps=eff_probe_steps,
        probe_amp=probe_amp,
        pre_bundle=pre_bundle,
        in_ep_probe=in_ep_probe,
        cold_state=cold_state,
        units=units,
        calm=calm,
        handover_mode=handover_mode,
        include_standalone_archive=include_standalone_archive,
    )


# ==============================================================================
# Top-Level Multi-Suite Diagnostic Driver & Human-Readable Table Formatter
# ==============================================================================
def evaluate_suite_720(
    suite_name: str,
    ctl_or_factory: ControllerOrFactory,
    *,
    steps: int = DEFAULT_STEPS,
    n_scale: float = 1.0,
    n_units: Optional[int] = None,
    device: str = "cpu",
    units: Literal["normalized", "physical"] = "normalized",
    probe_steps: Optional[int] = None,
    probe_amp: float = 0.25,
    prehistory_steps: Optional[int] = None,
    calm: bool = False,
    use_frozen_pack: bool = True,
) -> dict[str, Any]:
    """Evaluate one named pure-DEV 720-step diagnostic suite with factual wiring & fault-recovery summaries."""
    if suite_name not in DEV_DIAG_SUITES:
        raise KeyError(f"Unknown DEV diagnostic suite {suite_name!r}; available: {', '.join(DEV_DIAG_SUITES)}")
    spec = DEV_DIAG_SUITES[suite_name]
    t0 = time.perf_counter()
    # Mechanistic ODE plants run fastest and most accurately on CPU; linear suites use `device`
    sim_dev = "cpu" if spec.kind == "mech_train6" else device
    batch = build_dev_diag_batch(
        suite_name,
        n_units=n_units,
        n_scale=n_scale,
        steps=steps,
        device=sim_dev,
        use_frozen_pack=use_frozen_pack,
    )
    batch_sha256 = compute_batch_sha256([batch])
    expected_sha256: Optional[str] = None
    sha256_match: Optional[bool] = None
    if n_units is None:
        mode_key_sha = resolve_dev_bench_mode(steps=steps, n_scale=n_scale)
        if mode_key_sha is not None:
            try:
                refs_sha = load_dev_bench_refs()
                sref_sha = ((refs_sha.get("modes") or {}).get(mode_key_sha) or {}).get("suites", {}).get(suite_name)
                if isinstance(sref_sha, Mapping) and isinstance(sref_sha.get("batch_sha256"), str):
                    expected_sha256 = str(sref_sha["batch_sha256"])
                    sha256_match = bool(batch_sha256 == expected_sha256)
                    if not sha256_match:
                        warnings.warn(
                            f"Pure-DEV batch_sha256 mismatch for {suite_name!r} ({mode_key_sha}): "
                            f"built={batch_sha256} vs dev_bench_refs.json={expected_sha256}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            except (OSError, ValueError):
                pass
    if spec.kind == "blind_counterfactual":
        res = run_blind_counterfactual_suite(
            batch,
            ctl_or_factory,
            steps=steps,
            probe_steps=probe_steps,
            probe_amp=probe_amp,
            prehistory_steps=prehistory_steps,
            units=units,
            calm=calm,
        )
        res["seed"] = int(spec.seed)
        res["sub_seeds"] = list(spec.sub_seeds())
    else:
        res = run_sliced_rollout(
            batch,
            ctl_or_factory,
            steps=steps,
            units=units,
            unpaired=spec.unpaired,
            calm=calm,
        )
        res["suite"] = suite_name
        res["kind"] = spec.kind
        res["seed"] = int(spec.seed)
        res["sub_seeds"] = list(spec.sub_seeds())
    res["batch_sha256"] = batch_sha256
    if expected_sha256 is not None:
        res["batch_sha256_expected"] = expected_sha256
        res["batch_sha256_match"] = sha256_match
    res["elapsed_s"] = _clean_float(time.perf_counter() - t0)
    return res


def run_dev_720_diagnostic(
    ctl_or_factory: ControllerOrFactory,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    suites: Sequence[str] = DEFAULT_SUITE_ORDER,
    steps: int = DEFAULT_STEPS,
    n_scale: float = 1.0,
    device: str = "cpu",
    units: Literal["normalized", "physical"] = "normalized",
    probe_steps: Optional[int] = None,
    probe_amp: float = 0.25,
    prehistory_steps: Optional[int] = None,
    calm: bool = False,
) -> dict[str, Any]:
    """Run selected pure-DEV 720-step diagnostic suites and return a strict `aio-dev-720-diag/1.0` JSON dict."""
    audit = verify_dev_diag_disjointness()
    suite_list = [str(s).strip() for s in suites if str(s).strip()]
    if not suite_list:
        raise ValueError("suites must contain at least one DEV diagnostic suite name")
    for sname in suite_list:
        if sname not in DEV_DIAG_SUITES:
            raise KeyError(f"Unknown DEV diagnostic suite {sname!r}; available: {', '.join(DEV_DIAG_SUITES)}")

    t_all0 = time.perf_counter()
    results: dict[str, Any] = {}
    for sname in suite_list:
        results[sname] = evaluate_suite_720(
            sname,
            ctl_or_factory,
            steps=steps,
            n_scale=n_scale,
            device=device,
            units=units,
            probe_steps=probe_steps,
            probe_amp=probe_amp,
            prehistory_steps=prehistory_steps,
            calm=calm,
        )

    ctl_info = dict(controller_meta or {})
    if "class" not in ctl_info:
        ctl_probe = _resolve_controller(ctl_or_factory)
        ctl_info["class"] = type(ctl_probe).__name__
    ctl_info["privileged"] = False

    # Aggregate compiled-wiring and fault-recovery summaries across evaluated suites
    agg_wired_units = 0
    agg_total_units = 0
    agg_case_counts: dict[str, int] = {
        "direct": 0,
        "built_in_sp": 0,
        "outer_pi_sp": 0,
        "mixed": 0,
        "unknown": 0,
    }
    agg_fault_active = 0
    agg_fault_obs = 0
    agg_fault_post_rec = 0
    agg_fault_future = 0
    sat_push_vals: list[Optional[float]] = []
    sat_late_push_vals: list[Optional[float]] = []
    sat_pre_vals: list[Optional[float]] = []
    sat_post_vals: list[Optional[float]] = []
    sat_eat_vals: list[Optional[float]] = []
    for sres in results.values():
        ws_sum = sres.get("wiring_summary") or {}
        agg_total_units += int(ws_sum.get("n_units", 0))
        agg_wired_units += int(ws_sum.get("compiled_wiring_units", 0))
        for ck, cv in (ws_sum.get("case_counts") or {}).items():
            if ck in agg_case_counts:
                agg_case_counts[ck] += int(cv)
        fr_sum = sres.get("fault_recovery_summary") or {}
        agg_fault_active += int(fr_sum.get("fault_active_units", 0))
        agg_fault_obs += int(fr_sum.get("fault_observable_units", 0))
        agg_fault_post_rec += int(fr_sum.get("post_fault_recovery_units", 0))
        agg_fault_future += int(fr_sum.get("fault_future_units", 0))
        if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arms_m = sres.get("arms") or {}
            arm_po = _mean_finite([arms_m[a].get("boundary_push_out_rate_pct") for a in ("real_history", "no_probe", "allow_probe") if a in arms_m])
            arm_lpo = _mean_finite([arms_m[a].get("late_boundary_push_out_rate_pct") for a in ("real_history", "no_probe", "allow_probe") if a in arms_m])
            arm_pre = _mean_finite([arms_m[a].get("pre_clip_mean_abs_cmd") for a in ("real_history", "no_probe", "allow_probe") if a in arms_m])
            arm_post = _mean_finite([arms_m[a].get("post_clip_mean_abs_cmd") for a in ("real_history", "no_probe", "allow_probe") if a in arms_m])
            arm_eat = _mean_finite([arms_m[a].get("clip_eat_frac_pct") for a in ("real_history", "no_probe", "allow_probe") if a in arms_m])
            sat_push_vals.append(arm_po)
            sat_late_push_vals.append(arm_lpo)
            sat_pre_vals.append(arm_pre)
            sat_post_vals.append(arm_post)
            sat_eat_vals.append(arm_eat)
        else:
            sat_push_vals.append(sres.get("boundary_push_out_rate_pct"))
            sat_late_push_vals.append(sres.get("late_boundary_push_out_rate_pct"))
            sat_pre_vals.append(sres.get("pre_clip_mean_abs_cmd"))
            sat_post_vals.append(sres.get("post_clip_mean_abs_cmd"))
            sat_eat_vals.append(sres.get("clip_eat_frac_pct"))

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": ctl_info,
        "config": {
            "suites": suite_list,
            "steps": int(steps),
            "n_scale": float(n_scale),
            "device": str(device),
            "units": units,
            "calm": bool(calm),
        },
        "anti_overfit_audit": audit,
        "wiring_summary": {
            "total_units": agg_total_units,
            "compiled_wiring_units": agg_wired_units,
            "case_counts": agg_case_counts,
        },
        "fault_recovery_summary": {
            "fault_active_units": agg_fault_active,
            "fault_observable_units": agg_fault_obs,
            "post_fault_recovery_units": agg_fault_post_rec,
            "fault_future_units": agg_fault_future,
        },
        "saturation_summary": {
            "mean_boundary_push_out_rate_pct": _clean_float(_mean_finite(sat_push_vals)),
            "mean_late_boundary_push_out_rate_pct": _clean_float(_mean_finite(sat_late_push_vals)),
            "mean_pre_clip_mean_abs_cmd": _clean_float(_mean_finite(sat_pre_vals)),
            "mean_post_clip_mean_abs_cmd": _clean_float(_mean_finite(sat_post_vals)),
            "mean_clip_eat_frac_pct": _clean_float(_mean_finite(sat_eat_vals)),
        },
        "suites": results,
        "elapsed_total_s": _clean_float(time.perf_counter() - t_all0),
    }
    scored = score_dev_report_0_100(report)
    report["bench_score"] = scored["bench_score"]
    report["mean_safe_pct"] = scored["mean_safe_pct"]
    report["suite_bench_scores"] = scored["suite_bench_scores"]
    report["suite_bench_status"] = scored["suite_bench_status"]
    report["suite_safe_pct"] = scored["suite_safe_pct"]
    report["complete_suite_set"] = scored["complete_suite_set"]
    report["missing_normalizable_suites"] = scored["missing_normalizable_suites"]
    report["missing_normalizable_arms"] = scored["missing_normalizable_arms"]
    report["batch_sha256_mismatches"] = scored["batch_sha256_mismatches"]
    report["bench_refs"] = scored["bench_refs"]
    # Validate strict RFC-8259 serialization before returning
    _ = dumps_strict_json(report, indent=0)
    return report


# ==============================================================================
# Unified 0-100 Hflash Bench Scoring Ruler for Pure-DEV Suites
# ==============================================================================
DEV_BENCH_REFS_PATH: Path = Path(__file__).with_name("dev_bench_refs.json")
DEV_PACKS_DIR: Path = Path(__file__).resolve().parent / "dev_packs"
_DEV_PACK_META_KEYS: tuple[str, ...] = (
    "unit_families",
    "dev_diag_suite",
    "dev_diag_seed",
    "dev_diag_wired",
    "work_order_compiled",
    "work_order_ids",
    "wiring_strata",
    "unpaired",
    "plant_names",
)
DEV_BENCH_SCORE_MIN: float = -100.0
DEV_BENCH_SCORE_MAX: float = 120.0
BLIND_PRIMARY_ARMS: tuple[str, ...] = ("real_history", "no_probe", "allow_probe")
_DEV_BENCH_REFS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def load_dev_bench_refs(path: Optional[Union[Path, str]] = None) -> dict[str, Any]:
    """Load cached exact Pure-DEV Hflash Bench reference baselines (`aio/m4/dev_bench_refs.json`)."""
    p = Path(path) if path is not None else DEV_BENCH_REFS_PATH
    key = str(p.resolve())
    mtime = float(p.stat().st_mtime)
    cached = _DEV_BENCH_REFS_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "modes" not in data:
        raise ValueError(f"Malformed DEV bench reference file: {p}")
    _DEV_BENCH_REFS_CACHE[key] = (mtime, data)
    return data


def resolve_dev_bench_mode(
    steps: Optional[int] = None,
    n_scale: Optional[float] = None,
    mode: Optional[str] = None,
) -> Optional[str]:
    """Resolve Pure-DEV reference mode key (`'full_720'` or `'screen_384'`) without cross-mode mismatch."""
    if mode is not None:
        m = str(mode).strip().lower()
        if m in ("full_720", "full720", "full"):
            if steps is not None and int(steps) != 720:
                return None
            if n_scale is not None and abs(float(n_scale) - 1.0) > 1e-6:
                return None
            return "full_720"
        if m in ("screen_384", "screen", "dev_screen", "fast"):
            if steps is not None and int(steps) != 384:
                return None
            if n_scale is not None and abs(float(n_scale) - 0.5) > 1e-6:
                return None
            return "screen_384"
    if steps is not None and n_scale is not None:
        s_i = int(steps)
        ns_f = float(n_scale)
        if s_i == 720 and abs(ns_f - 1.0) <= 1e-6:
            return "full_720"
        if s_i == 384 and abs(ns_f - 0.5) <= 1e-6:
            return "screen_384"
    return None


def get_dev_bench_refs_summary(refs: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Return compact top-level reference anchor scores for charts, logs, and `train-status.json`."""
    try:
        ref_data = dict(refs) if refs is not None else load_dev_bench_refs()
    except OSError:
        return {"hold": 0.0, "oracle": 100.0}
    modes = ref_data.get("modes") or {}
    full_sum = (modes.get("full_720") or {}).get("summary") or {}
    scr_sum = (modes.get("screen_384") or {}).get("summary") or {}
    return {
        "hold": 0.0,
        "oracle": 100.0,
        "omniplan_dev_full720": _clean_float(full_sum.get("omniplan_score")),
        "static_mpc_dev_full720": _clean_float(full_sum.get("static_mpc_score")),
        "omniplan_dev_screen384": _clean_float(scr_sum.get("omniplan_score")),
        "static_mpc_dev_screen384": _clean_float(scr_sum.get("static_mpc_score")),
        "omniplan_safe_full720": _clean_float(full_sum.get("omniplan_safe_pct")),
        "static_mpc_safe_full720": _clean_float(full_sum.get("static_mpc_safe_pct")),
        "omniplan_safe_screen384": _clean_float(scr_sum.get("omniplan_safe_pct")),
        "static_mpc_safe_screen384": _clean_float(scr_sum.get("static_mpc_safe_pct")),
    }


def _extract_full_window_dict(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    wins = entry.get("windows")
    if not isinstance(wins, Mapping):
        return {}
    flbl = entry.get("full_window_label")
    if isinstance(flbl, str) and flbl in wins and isinstance(wins[flbl], Mapping):
        return wins[flbl]
    for wv in wins.values():
        if isinstance(wv, Mapping) and wv.get("slot") == "full":
            return wv
    return {}


def _extract_unit_scored_losses(entry: Mapping[str, Any]) -> Optional[list[float]]:
    units = entry.get("units")
    if not isinstance(units, Sequence) or not units:
        return None
    flbl = entry.get("full_window_label")
    out: list[float] = []
    for u in units:
        if not isinstance(u, Mapping):
            return None
        uwins = u.get("windows")
        if not isinstance(uwins, Mapping):
            return None
        w = uwins.get(flbl) if isinstance(flbl, str) else None
        if not isinstance(w, Mapping):
            w = next((wv for wv in uwins.values() if isinstance(wv, Mapping) and wv.get("slot") == "full"), None)
        if not isinstance(w, Mapping):
            return None
        val = w.get("scored_loss")
        if val is None:
            val = w.get("loss")
        if val is None or not math.isfinite(float(val)):
            return None
        out.append(float(val))
    return out


def _score_per_unit_exact(
    unit_losses: Sequence[float],
    hold_losses: Sequence[float],
    oracle_losses: Sequence[float],
    *,
    tau_floor: Optional[float] = None,
) -> float:
    """Exact per-unit 0-100 DEV scoring (`per_unit_recovery` + `smooth_negative_floor`) with `[-100, 120]` cap.

    Matches `aio.dev_val` (`DEV_VAL_SCORE_MIN = -100.0`, `DEV_VAL_SCORE_MAX = 120.0`): each unit's
    shaped recovery score is clipped to `[DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX]` before averaging.
    On degenerate fault or wired DEV units where the causal oracle falls back to Hold
    (`oracle_loss == hold_loss`), the denominator `max(hold_loss - oracle_loss, tau_floor)` collapses
    to `tau_floor`; capping positive per-unit scores at `120.0` prevents a single outlier unit (e.g.
    +572 or +606) from distorting the suite mean and overall DEV benchmark score.
    """
    tf = float(tau_floor) if tau_floor is not None else compute_tau_floor(hold_losses, oracle_losses)
    _, shaped_s, _ = per_unit_recovery(unit_losses, hold_losses, oracle_losses, tau_floor=tf)
    return float(np.mean(np.clip(shaped_s, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)))


def score_dev_report_0_100(
    report: Mapping[str, Any],
    *,
    refs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Score a `dev_diag_720` report on the exact `hflash.bench` 0-100 ruler (`0 = Hold`, `100 = Causal Oracle`).

    Matches `hflash.bench.scale` (`per_unit_recovery` + `smooth_negative_floor`) with per-unit
    `[DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX]` (`[-100, 120]`) clipping (matching `aio.dev_val`)
    and `aio.frozen_eval` rules, including marking suites where `Hold` itself trips (`hold_tripped`
    non-empty, such as `dev-mech-train6` on `full_720`) as `raw_only` while still tracking their `safe_pct`.
    """
    cfg = report.get("config") or {}
    steps = cfg.get("steps")
    n_scale = cfg.get("n_scale")
    mode_key = resolve_dev_bench_mode(
        steps=int(steps) if steps is not None else None,
        n_scale=float(n_scale) if n_scale is not None else None,
    )

    suites_map = report.get("suites") or {}
    suite_safe_pct: dict[str, Optional[float]] = {}
    for sname, sres in suites_map.items():
        if not isinstance(sres, Mapping):
            continue
        if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arms = sres.get("arms") or {}
            arm_safes = [
                _clean_float(_extract_full_window_dict(arms[a]).get("safe_pct"))
                for a in BLIND_PRIMARY_ARMS
                if isinstance(arms.get(a), Mapping)
            ]
            suite_safe_pct[str(sname)] = _clean_float(_mean_finite(arm_safes))
        else:
            suite_safe_pct[str(sname)] = _clean_float(_extract_full_window_dict(sres).get("safe_pct"))
    mean_safe_val = _clean_float(_mean_finite(list(suite_safe_pct.values())))

    ref_data: Optional[Mapping[str, Any]] = refs
    if ref_data is None:
        try:
            ref_data = load_dev_bench_refs()
        except OSError:
            ref_data = None

    mode_ref = (ref_data.get("modes") or {}).get(mode_key) if (ref_data is not None and mode_key is not None) else None
    if not isinstance(mode_ref, Mapping):
        return {
            "mode": mode_key,
            "bench_score": None,
            "mean_safe_pct": round(mean_safe_val, 2) if mean_safe_val is not None else None,
            "suite_bench_scores": {str(k): None for k in suites_map},
            "suite_bench_status": {str(k): "unreferenced" for k in suites_map},
            "suite_safe_pct": {k: (round(v, 2) if v is not None else None) for k, v in suite_safe_pct.items()},
            "scored_suites": [],
            "raw_only_suites": [],
            "batch_sha256_mismatches": {},
            "complete_suite_set": False,
            "missing_normalizable_suites": [],
            "missing_normalizable_arms": {},
            "bench_refs": {"mode": mode_key, "hold": 0.0, "oracle": 100.0, "static_mpc": None, "omniplan": None},
        }

    ref_suites = mode_ref.get("suites") or {}
    expected_normalizable_suites: list[str] = []
    expected_normalizable_arms: dict[str, list[str]] = {}
    for r_sname, r_sref in ref_suites.items():
        if not isinstance(r_sref, Mapping) or not bool(r_sref.get("normalizable", False)):
            continue
        rs_str = str(r_sname)
        expected_normalizable_suites.append(rs_str)
        if isinstance(r_sref.get("arms"), Mapping):
            rarms = r_sref["arms"]
            prim = r_sref.get("primary_arms")
            if isinstance(prim, Sequence) and not isinstance(prim, (str, bytes)) and len(prim) > 0:
                arm_order = [str(a) for a in prim]
            else:
                arm_order = [a for a in BLIND_PRIMARY_ARMS if a in rarms]
                for a in rarms:
                    if str(a) not in arm_order:
                        arm_order.append(str(a))
            expected_normalizable_arms[rs_str] = [
                a for a in arm_order
                if isinstance(rarms.get(a), Mapping) and bool(rarms[a].get("normalizable", False))
            ]

    suite_bench_scores: dict[str, Optional[float]] = {}
    suite_bench_status: dict[str, str] = {}
    scored_suites: list[str] = []
    raw_only_suites: list[str] = []
    batch_sha256_mismatches: dict[str, dict[str, str]] = {}
    missing_normalizable_arms: dict[str, list[str]] = {}

    for sname, sres in suites_map.items():
        s_str = str(sname)
        sref = ref_suites.get(s_str)
        if not isinstance(sref, Mapping):
            suite_bench_scores[s_str] = None
            suite_bench_status[s_str] = "unreferenced"
            continue
        got_sha = sres.get("batch_sha256")
        exp_sha = sref.get("batch_sha256")
        if isinstance(got_sha, str) and isinstance(exp_sha, str) and got_sha != exp_sha:
            batch_sha256_mismatches[s_str] = {"built": got_sha, "expected": exp_sha}
            warnings.warn(
                f"Pure-DEV score_dev_report_0_100 batch_sha256 mismatch for {s_str!r} ({mode_key}): "
                f"built={got_sha} vs dev_bench_refs.json={exp_sha}",
                RuntimeWarning,
                stacklevel=2,
            )
        if not bool(sref.get("normalizable", False)):
            suite_bench_scores[s_str] = None
            suite_bench_status[s_str] = "raw_only"
            raw_only_suites.append(s_str)
            continue

        if s_str in expected_normalizable_arms or sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arms = sres.get("arms") if isinstance(sres.get("arms"), Mapping) else {}
            ref_arms = sref.get("arms") if isinstance(sref.get("arms"), Mapping) else {}
            exp_arms = expected_normalizable_arms.get(s_str, list(BLIND_PRIMARY_ARMS))
            arm_scores: list[float] = []
            scored_arm_names: list[str] = []
            for aname in exp_arms:
                arm_res = arms.get(aname)
                arm_ref = ref_arms.get(aname)
                if not isinstance(arm_res, Mapping) or not isinstance(arm_ref, Mapping):
                    continue
                got_asha = arm_res.get("batch_sha256")
                exp_asha = arm_ref.get("batch_sha256")
                if isinstance(got_asha, str) and isinstance(exp_asha, str) and got_asha != exp_asha:
                    batch_sha256_mismatches[f"{s_str}:{aname}"] = {"built": got_asha, "expected": exp_asha}
                    warnings.warn(
                        f"Pure-DEV score_dev_report_0_100 batch_sha256 mismatch for {s_str!r}:{aname!r} ({mode_key}): "
                        f"built={got_asha} vs dev_bench_refs.json={exp_asha}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                if not bool(arm_ref.get("normalizable", False)):
                    continue
                u_losses = _extract_unit_scored_losses(arm_res)
                h_losses = arm_ref.get("hold_losses")
                o_losses = arm_ref.get("oracle_losses")
                exp_n = arm_ref.get("n_units")
                if u_losses is None or not isinstance(h_losses, list) or not isinstance(o_losses, list):
                    continue
                if (
                    len(u_losses) != len(h_losses)
                    or len(u_losses) != len(o_losses)
                    or (exp_n is not None and len(u_losses) != int(exp_n))
                ):
                    continue
                arm_scores.append(
                    _score_per_unit_exact(u_losses, h_losses, o_losses, tau_floor=arm_ref.get("tau_floor"))
                )
                scored_arm_names.append(aname)
            missing_arms_s = [a for a in exp_arms if a not in scored_arm_names]
            if arm_scores and not missing_arms_s and exp_arms:
                sc_val = round(float(np.mean(arm_scores)), 4)
                suite_bench_scores[s_str] = sc_val
                suite_bench_status[s_str] = "scored"
                scored_suites.append(s_str)
            elif arm_scores:
                # Keep partial multi-arm slice visible in `suite_bench_scores`, but block headline `bench_score`.
                suite_bench_scores[s_str] = round(float(np.mean(arm_scores)), 4)
                suite_bench_status[s_str] = "partial"
                missing_normalizable_arms[s_str] = missing_arms_s
            else:
                suite_bench_scores[s_str] = None
                suite_bench_status[s_str] = "unreferenced"
                if missing_arms_s:
                    missing_normalizable_arms[s_str] = missing_arms_s
        else:
            u_losses = _extract_unit_scored_losses(sres)
            h_losses = sref.get("hold_losses")
            o_losses = sref.get("oracle_losses")
            exp_n = sref.get("n_units")
            if (
                u_losses is not None
                and isinstance(h_losses, list)
                and isinstance(o_losses, list)
                and len(u_losses) == len(h_losses) == len(o_losses)
                and (exp_n is None or len(u_losses) == int(exp_n))
            ):
                sc_val = round(
                    _score_per_unit_exact(u_losses, h_losses, o_losses, tau_floor=sref.get("tau_floor")),
                    4,
                )
                suite_bench_scores[s_str] = sc_val
                suite_bench_status[s_str] = "scored"
                scored_suites.append(s_str)
            else:
                suite_bench_scores[s_str] = None
                suite_bench_status[s_str] = "unreferenced"

    scored_set = set(scored_suites)
    missing_normalizable_suites = [
        s
        for s in expected_normalizable_suites
        if s not in scored_set and not (s in missing_normalizable_arms and suite_bench_scores.get(s) is not None)
    ]
    has_expected_normalizable = bool(expected_normalizable_suites) and all(
        bool(arms_l) for arms_l in expected_normalizable_arms.values()
    )
    complete_suite_set = bool(
        has_expected_normalizable and not missing_normalizable_suites and not missing_normalizable_arms
    )

    if complete_suite_set and not batch_sha256_mismatches:
        scored_vals = [
            float(suite_bench_scores[s])
            for s in expected_normalizable_suites
            if suite_bench_scores.get(s) is not None
        ]
        bench_score = round(float(np.mean(scored_vals)), 4) if len(scored_vals) == len(expected_normalizable_suites) else None
    else:
        bench_score = None

    mode_sum = mode_ref.get("summary") or {}
    return {
        "mode": mode_key,
        "bench_score": bench_score,
        "mean_safe_pct": round(mean_safe_val, 2) if mean_safe_val is not None else None,
        "suite_bench_scores": suite_bench_scores,
        "suite_bench_status": suite_bench_status,
        "suite_safe_pct": {k: (round(v, 2) if v is not None else None) for k, v in suite_safe_pct.items()},
        "scored_suites": scored_suites,
        "raw_only_suites": raw_only_suites,
        "batch_sha256_mismatches": batch_sha256_mismatches,
        "complete_suite_set": complete_suite_set,
        "missing_normalizable_suites": missing_normalizable_suites,
        "missing_normalizable_arms": missing_normalizable_arms,
        "bench_refs": {
            "mode": mode_key,
            "hold": 0.0,
            "oracle": 100.0,
            "static_mpc": _clean_float(mode_sum.get("static_mpc_score")),
            "omniplan": _clean_float(mode_sum.get("omniplan_score")),
            "scored_suites": list(mode_ref.get("scored_suites") or scored_suites),
            "raw_only_suites": list(mode_ref.get("raw_only_suites") or raw_only_suites),
        },
    }


# ==============================================================================
# 33-Quiet / 25-Active Hold-Window Split Diagnostic (Issue #591 Comment #14)
# ==============================================================================
HOLD_WINDOW_SPLIT_SUITES: tuple[str, ...] = (
    "dev-linear-12x5",
    "dev-linear-24x10",
    "dev-linear-48x20",
    "dev-wired-normal-12x5",
    "dev-fault-12x5",
    "dev-mech-train6",
)
HOLD_PRE32_IN_BAND_THRESHOLD: float = 99.9999


def load_hold_pre32_mask(refs_path: Optional[Union[Path, str]] = None) -> dict[str, list[bool]]:
    """Load the cached 58-unit Hold `pre_32` in-band boolean mask from `dev_bench_refs.json`.

    Returns `{suite_name: [bool, ...]}` across the 6 standard non-blind `full_720` suites
    (33 True = Quiet-33 where Hold stays 100% in-band in `first_disturbance.pre_32`;
     25 False = Active-25 where Hold is already out-of-band before `first_disturbance`).
    """
    refs = load_dev_bench_refs(refs_path)
    modes = refs.get("modes")
    full_mode = modes.get("full_720") if isinstance(modes, Mapping) else None
    full_suites = full_mode.get("suites") if isinstance(full_mode, Mapping) else None
    if not isinstance(full_suites, Mapping):
        raise ValueError("dev_bench_refs.json is missing modes['full_720']['suites']")

    out: dict[str, list[bool]] = {}
    for sname in HOLD_WINDOW_SPLIT_SUITES:
        sref = full_suites.get(sname)
        if not isinstance(sref, Mapping):
            raise KeyError(f"Missing suite {sname!r} in modes['full_720']['suites']")
        raw_mask = sref.get("hold_pre32_in_band")
        if not isinstance(raw_mask, list) or not all(isinstance(v, bool) for v in raw_mask):
            raise ValueError(
                f"Suite {sname!r} in modes['full_720']['suites'] is missing a boolean list 'hold_pre32_in_band'"
            )
        expected_n = sref.get("n_units")
        if expected_n is not None and len(raw_mask) != int(expected_n):
            raise ValueError(
                f"Suite {sname!r} hold_pre32_in_band length {len(raw_mask)} != n_units {int(expected_n)}"
            )
        out[sname] = list(raw_mask)
    return out


def _unwrap_dev_720_report(obj: Mapping[str, Any]) -> tuple[Mapping[str, Any], Optional[Mapping[str, Any]]]:
    """Accept either a raw `dev_diag_720` report (`{'suites': ...}`) or a wrapper (`{'report': {'suites': ...}}`)."""
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected a mapping for dev_diag_720 report, got {type(obj).__name__}")
    if isinstance(obj.get("suites"), Mapping):
        return obj, None
    for key in ("report", "full_report"):
        inner = obj.get(key)
        if isinstance(inner, Mapping) and isinstance(inner.get("suites"), Mapping):
            return inner, obj
    raise ValueError(
        "Report mapping must contain a 'suites' dict (or wrap one under 'report' / 'full_report')"
    )


def summarize_hold_window_split(
    report: Mapping[str, Any],
    hold_mask: Optional[Mapping[str, Sequence[bool]]] = None,
    ref_report: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compute the exact equal-weighted 33-Quiet / 25-Active Hold-Window diagnostic (zero re-simulation).

    Partitions the 58 non-blind `full_720` units by Hold's `first_disturbance.pre_32.in_band_pct >= 99.9999`
    mask (cached in `aio/m4/dev_bench_refs.json`) and aggregates per-unit event-window metrics equally
    across units, matching Issue #591 Comment #14.

    Accepts either raw `dev_diag_720` report dicts (`{'suites': ...}`) or saved `eval_full_720_step*.json`
    wrappers (`{'report': {'suites': ...}}`). Optionally computes pairwise `active25` deltas against
    `ref_report` (`lower_pre32_cmd_tv_count`, `post96_in_band_improved/worse/tied`,
    `pre32_in_band_improved/worse/tied`).
    """
    rep, _ = _unwrap_dev_720_report(report)
    ref_rep, _ = _unwrap_dev_720_report(ref_report) if ref_report is not None else (None, None)

    mask_src: Mapping[str, Sequence[bool]] = hold_mask if hold_mask is not None else load_hold_pre32_mask()
    suite_order: list[str] = [s for s in HOLD_WINDOW_SPLIT_SUITES if s in mask_src]
    suite_order.extend(s for s in mask_src if s not in suite_order)
    if not suite_order:
        raise ValueError("hold_mask must contain at least one suite")

    suites_map = rep["suites"]
    ref_suites_map = ref_rep["suites"] if ref_rep is not None else None

    q_n = 0
    q_knocked_out = 0
    q_pre32_ib: list[Optional[float]] = []
    q_pre32_tv: list[Optional[float]] = []
    q_pre32_loss: list[Optional[float]] = []
    q_post96_ib: list[Optional[float]] = []
    q_post96_tv: list[Optional[float]] = []
    q_post96_loss: list[Optional[float]] = []

    a_n = 0
    a_pre32_ib: list[Optional[float]] = []
    a_pre32_tv: list[Optional[float]] = []
    a_pre32_loss: list[Optional[float]] = []
    a_post32_ib: list[Optional[float]] = []
    a_post32_loss: list[Optional[float]] = []
    a_post96_ib: list[Optional[float]] = []
    a_post96_tv: list[Optional[float]] = []
    a_post96_loss: list[Optional[float]] = []
    a_rec_flags: list[bool] = []
    a_rec_ticks: list[float] = []

    cmp_lower_pre32_tv = 0
    cmp_post96_imp = 0
    cmp_post96_worse = 0
    cmp_post96_tied = 0
    cmp_pre32_imp = 0
    cmp_pre32_worse = 0
    cmp_pre32_tied = 0

    per_suite: dict[str, dict[str, int]] = {}

    for sname in suite_order:
        m_list = [bool(v) for v in mask_src[sname]]
        sres = suites_map.get(sname)
        if not isinstance(sres, Mapping) or not isinstance(sres.get("units"), Sequence):
            raise ValueError(f"Report is missing suite {sname!r} with per-unit 'units' records")
        units = sres["units"]
        if len(units) != len(m_list):
            raise ValueError(
                f"Suite {sname!r} unit count mismatch: report has {len(units)}, hold_mask has {len(m_list)}"
            )

        ref_units: Optional[Sequence[Any]] = None
        if ref_suites_map is not None:
            ref_sres = ref_suites_map.get(sname)
            if not isinstance(ref_sres, Mapping) or not isinstance(ref_sres.get("units"), Sequence):
                raise ValueError(f"Reference report is missing suite {sname!r} with per-unit 'units' records")
            ref_units = ref_sres["units"]
            if len(ref_units) != len(m_list):
                raise ValueError(
                    f"Reference report suite {sname!r} unit count mismatch: "
                    f"ref has {len(ref_units)}, hold_mask has {len(m_list)}"
                )

        s_q_n = 0
        s_q_ko = 0
        s_a_n = 0

        for idx, is_quiet in enumerate(m_list):
            u = units[idx]
            ev = (u.get("events") or {}).get("first_disturbance") or {} if isinstance(u, Mapping) else {}
            pre32 = ev.get("pre_32") if isinstance(ev.get("pre_32"), Mapping) else {}
            post32 = ev.get("post_32") if isinstance(ev.get("post_32"), Mapping) else {}
            post96 = ev.get("post_96") if isinstance(ev.get("post_96"), Mapping) else {}

            pre_ib = _clean_float(pre32.get("in_band_pct"))
            pre_tv = _clean_float(pre32.get("cmd_tv"))
            pre_loss = _clean_float(pre32.get("loss"))
            p32_ib = _clean_float(post32.get("in_band_pct"))
            p32_loss = _clean_float(post32.get("loss"))
            p96_ib = _clean_float(post96.get("in_band_pct"))
            p96_tv = _clean_float(post96.get("cmd_tv"))
            p96_loss = _clean_float(post96.get("loss"))

            if is_quiet:
                q_n += 1
                s_q_n += 1
                if pre_ib is not None and pre_ib < HOLD_PRE32_IN_BAND_THRESHOLD:
                    q_knocked_out += 1
                    s_q_ko += 1
                q_pre32_ib.append(pre_ib)
                q_pre32_tv.append(pre_tv)
                q_pre32_loss.append(pre_loss)
                q_post96_ib.append(p96_ib)
                q_post96_tv.append(p96_tv)
                q_post96_loss.append(p96_loss)
            else:
                a_n += 1
                s_a_n += 1
                a_pre32_ib.append(pre_ib)
                a_pre32_tv.append(pre_tv)
                a_pre32_loss.append(pre_loss)
                a_post32_ib.append(p32_ib)
                a_post32_loss.append(p32_loss)
                a_post96_ib.append(p96_ib)
                a_post96_tv.append(p96_tv)
                a_post96_loss.append(p96_loss)
                if ev.get("recovered") is not None:
                    a_rec_flags.append(bool(ev["recovered"]))
                if ev.get("recovery_ticks") is not None:
                    rt_f = _clean_float(ev["recovery_ticks"])
                    if rt_f is not None:
                        a_rec_ticks.append(rt_f)

                if ref_units is not None:
                    ru = ref_units[idx]
                    rev = (ru.get("events") or {}).get("first_disturbance") or {} if isinstance(ru, Mapping) else {}
                    r_pre32 = rev.get("pre_32") if isinstance(rev.get("pre_32"), Mapping) else {}
                    r_post96 = rev.get("post_96") if isinstance(rev.get("post_96"), Mapping) else {}

                    r_pre_tv = _clean_float(r_pre32.get("cmd_tv"))
                    if pre_tv is not None and r_pre_tv is not None and pre_tv < r_pre_tv - 1e-12:
                        cmp_lower_pre32_tv += 1

                    r_p96_ib = _clean_float(r_post96.get("in_band_pct"))
                    if p96_ib is not None and r_p96_ib is not None:
                        d_p96 = p96_ib - r_p96_ib
                        if d_p96 > 1e-6:
                            cmp_post96_imp += 1
                        elif d_p96 < -1e-6:
                            cmp_post96_worse += 1
                        else:
                            cmp_post96_tied += 1

                    r_pre_ib = _clean_float(r_pre32.get("in_band_pct"))
                    if pre_ib is not None and r_pre_ib is not None:
                        d_pre = pre_ib - r_pre_ib
                        if d_pre > 1e-6:
                            cmp_pre32_imp += 1
                        elif d_pre < -1e-6:
                            cmp_pre32_worse += 1
                        else:
                            cmp_pre32_tied += 1

        per_suite[sname] = {
            "n": len(m_list),
            "quiet_n": s_q_n,
            "quiet_knocked_out": s_q_ko,
            "active_n": s_a_n,
        }

    quiet_out: dict[str, Any] = {
        "n": int(q_n),
        "knocked_out": int(q_knocked_out),
        "pre32_in_band_pct": _clean_float(_mean_finite(q_pre32_ib)),
        "pre32_cmd_tv": _clean_float(_mean_finite(q_pre32_tv)),
        "pre32_loss": _clean_float(_mean_finite(q_pre32_loss)),
        "post96_in_band_pct": _clean_float(_mean_finite(q_post96_ib)),
        "post96_cmd_tv": _clean_float(_mean_finite(q_post96_tv)),
        "post96_loss": _clean_float(_mean_finite(q_post96_loss)),
    }
    active_out: dict[str, Any] = {
        "n": int(a_n),
        "pre32_in_band_pct": _clean_float(_mean_finite(a_pre32_ib)),
        "pre32_cmd_tv": _clean_float(_mean_finite(a_pre32_tv)),
        "pre32_loss": _clean_float(_mean_finite(a_pre32_loss)),
        "post32_in_band_pct": _clean_float(_mean_finite(a_post32_ib)),
        "post32_loss": _clean_float(_mean_finite(a_post32_loss)),
        "post96_in_band_pct": _clean_float(_mean_finite(a_post96_ib)),
        "post96_cmd_tv": _clean_float(_mean_finite(a_post96_tv)),
        "post96_loss": _clean_float(_mean_finite(a_post96_loss)),
        "recovery_rate_pct": _clean_float(
            100.0 * sum(1.0 for r in a_rec_flags if r) / float(len(a_rec_flags))
            if a_rec_flags
            else None
        ),
        "median_recovery_ticks": _clean_float(_quantile_finite(a_rec_ticks, 0.5)),
    }
    if ref_rep is not None:
        active_out["lower_pre32_cmd_tv_count"] = int(cmp_lower_pre32_tv)
        active_out["post96_in_band_improved"] = int(cmp_post96_imp)
        active_out["post96_in_band_worse"] = int(cmp_post96_worse)
        active_out["post96_in_band_tied"] = int(cmp_post96_tied)
        active_out["pre32_in_band_improved"] = int(cmp_pre32_imp)
        active_out["pre32_in_band_worse"] = int(cmp_pre32_worse)
        active_out["pre32_in_band_tied"] = int(cmp_pre32_tied)

    return {
        "n_total": int(q_n + a_n),
        "suites": suite_order,
        "has_ref": bool(ref_rep is not None),
        "quiet33": quiet_out,
        "active25": active_out,
        "per_suite": per_suite,
    }


def format_hold_window_split_line(summary: Mapping[str, Any], prefix: str = "") -> str:
    """Format a compact one-line log summary for `summarize_hold_window_split`."""
    q = summary.get("quiet33") or {}
    a = summary.get("active25") or {}
    q_n = int(q.get("n", 0))
    a_n = int(a.get("n", 0))
    n_tot = int(summary.get("n_total", q_n + a_n))
    ko = q.get("knocked_out")
    ko_s = f"{int(ko)}/{q_n}" if ko is not None else "n/a"

    def _fp(val: Any, prec: int = 2, suffix: str = "") -> str:
        if val is None or not math.isfinite(float(val)):
            return "n/a"
        return f"{float(val):.{prec}f}{suffix}"

    rec_pct = _fp(a.get("recovery_rate_pct"), 1, "%")
    rec_t = _fp(a.get("median_recovery_ticks"), 1, "t")
    body = (
        f"HoldSplit({n_tot}): "
        f"quiet{q_n} ko={ko_s} pre32_ib={_fp(q.get('pre32_in_band_pct'), 2, '%')} "
        f"pre32_tv={_fp(q.get('pre32_cmd_tv'), 4)} | "
        f"active{a_n} pre32_ib={_fp(a.get('pre32_in_band_pct'), 2, '%')} "
        f"post96_ib={_fp(a.get('post96_in_band_pct'), 2, '%')} "
        f"pre32_tv={_fp(a.get('pre32_cmd_tv'), 4)} "
        f"rec={rec_pct}({rec_t})"
    )
    if a.get("lower_pre32_cmd_tv_count") is not None:
        body += (
            f" | vs_ref: tv_down={int(a['lower_pre32_cmd_tv_count'])}/{a_n} "
            f"post96_ib=+{int(a.get('post96_in_band_improved', 0))}"
            f"/-{int(a.get('post96_in_band_worse', 0))}"
            f"/={int(a.get('post96_in_band_tied', 0))}"
        )
    pfx = str(prefix)
    if not pfx:
        return body
    return f"{pfx.rstrip()} {body}"


def _fmt_f(val: Optional[float], width: int = 7, prec: int = 3) -> str:
    if val is None or not math.isfinite(float(val)):
        return f"{'n/a':>{width}}"
    return f"{float(val):{width}.{prec}f}"


def format_summary_table(report: Mapping[str, Any]) -> str:
    """Format a crisp human-readable DEV summary table leading with unified 0-100 Hflash Bench Score + Safety %."""
    lines: list[str] = []
    ctl = report.get("controller", {})
    cfg = report.get("config", {})
    bscore = report.get("bench_score")
    msafe = report.get("mean_safe_pct")
    brefs = report.get("bench_refs") or {}
    sbscores = report.get("suite_bench_scores") or {}
    sbstatus = report.get("suite_bench_status") or {}

    lines.append(
        f"=== AIO DEV 720-Step Diagnostic ({report.get('schema', SCHEMA_VERSION)}) | "
        f"controller={ctl.get('name', ctl.get('class', 'unknown'))} | "
        f"steps={cfg.get('steps')} | n_scale={cfg.get('n_scale')} ==="
    )
    score_hdr = f"{float(bscore):.1f}/100" if (bscore is not None and math.isfinite(float(bscore))) else "n/a"
    safe_hdr = f"{float(msafe):.1f}%" if (msafe is not None and math.isfinite(float(msafe))) else "n/a"
    sm_ref = _fmt_f(brefs.get("static_mpc"), 5, 1).strip()
    op_ref = _fmt_f(brefs.get("omniplan"), 5, 1).strip()
    lines.append(
        f"Hflash Bench Ruler (Pure-DEV, 0=Hold, 100=Causal Oracle): "
        f"Score={score_hdr} | Safety={safe_hdr} | "
        f"Refs: Hold=0.0  Static-model MPC={sm_ref}  OmniPlan={op_ref}  Oracle=100.0"
    )
    lines.append(
        "Anti-overfit: pure_dev_only=True | frozen_eval_touched=False | "
        f"seed_range={report.get('anti_overfit_audit', {}).get('seed_range')}"
    )
    lines.append("")

    suites_map: Mapping[str, Any] = report.get("suites", {})
    std_suites = [(k, v) for k, v in suites_map.items() if v.get("kind") != "blind_counterfactual"]
    if std_suites:
        sample_labels = std_suites[0][1]["window_labels"]
        full_lbl = std_suites[0][1]["full_window_label"]
        hdr = (
            f"{'Suite':<22} {'N':>3}  {'Score':>7}  {'Safe%':>5}  "
            + "  ".join(f"{lbl:>8}" for lbl in sample_labels)
            + f"  {full_lbl:>8}  {'cmd_tv':>7}  {'act_tv':>7}  {'WorstWin':<8}"
        )
        lines.append("Unified 0-100 Score, Safety %, 4-Window Loss & Motion Separation (cmd_tv vs act_tv):")
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for sname, sres in std_suites:
            ws = sres["windows"]
            fw = ws[sres["full_window_label"]]
            sc_v = sbscores.get(sname)
            sc_cell = (
                f"{'RAW':>7}"
                if sbstatus.get(sname) == "raw_only"
                else _fmt_f(sc_v, 7, 1)
            )
            row = (
                f"{sname:<22} {sres['n_units']:>3}  {sc_cell}  {_fmt_f(fw['safe_pct'], 5, 1)}  "
                + "  ".join(_fmt_f(ws[lbl]["mean_loss"], 8, 3) for lbl in sres["window_labels"])
                + f"  {_fmt_f(fw['mean_loss'], 8, 3)}"
                + f"  {_fmt_f(fw['cmd_tv'], 7, 4)}"
                + f"  {_fmt_f(fw['actuator_tv'], 7, 4)}"
                + f"  {sres['worst_window']:<8}"
            )
            lines.append(row)
            if sres.get("wired"):
                wsum = sres.get("wiring_summary") or {}
                cc = wsum.get("case_counts") or {}
                lines.append(
                    f"  └─ wired layers ({sres['full_window_label']}): "
                    f"sp_tv={_fmt_f(fw.get('sp_tv'), 6, 4)} | "
                    f"drive_cmd_tv={_fmt_f(fw.get('drive_cmd_tv'), 6, 4)} | "
                    f"actual_actuator_tv={_fmt_f(fw.get('actual_actuator_tv'), 6, 4)} | "
                    f"cases(dir={cc.get('direct', 0)},bi={cc.get('built_in_sp', 0)},"
                    f"pi={cc.get('outer_pi_sp', 0)},mix={cc.get('mixed', 0)})"
                )
            fr = sres.get("fault_recovery_summary") or {}
            if int(fr.get("fault_scheduled_units", 0)) > 0:
                lines.append(
                    f"  └─ faults: active={fr.get('fault_active_units', 0)}/{fr.get('n_units', 0)} | "
                    f"obs={fr.get('fault_observable_units', 0)} | "
                    f"post_rec={fr.get('post_fault_recovery_units', 0)} "
                    f"(win={fr.get('recovery_window_ticks_min')}-{fr.get('recovery_window_ticks_max')}t) | "
                    f"future={fr.get('fault_future_units', 0)} | "
                    f"rec_rate={_fmt_f(fr.get('post_fault_recovery_rate_pct'), 5, 1)}%"
                )
            ev = sres.get("event_summary", {})
            ev_parts: list[str] = []
            for ek in ("first_disturbance", "first_visible_response", "auth_loss", "auth_recovery"):
                ei = ev.get(ek, {})
                if ei.get("n_detected", 0) > 0:
                    rec_val = ei.get("median_recovery_ticks")
                    rec_str = "n/a" if rec_val is None else f"{float(rec_val):.1f}t"
                    ev_parts.append(
                        f"{ek}(n={ei['n_detected']}): "
                        f"pre32={_fmt_f(ei['pre_32_loss'], 5, 2)}->"
                        f"p32={_fmt_f(ei['post_32_loss'], 5, 2)}/"
                        f"p96={_fmt_f(ei['post_96_loss'], 5, 2)} "
                        f"rec={rec_str}"
                    )
            if ev_parts:
                lines.append("  └─ events: " + " ; ".join(ev_parts))
        lines.append("")

    if "dev-blind-12x5" in suites_map:
        bres = suites_map["dev-blind-12x5"]
        ebc = bres["equal_budget_check"]
        b_sc = sbscores.get("dev-blind-12x5")
        b_sc_str = f"{float(b_sc):.1f}/100" if (b_sc is not None and math.isfinite(float(b_sc))) else "n/a"
        lines.append(
            f"Equal-Action-Budget Blind Counterfactual (dev-blind-12x5, score={b_sc_str}, n={bres['n_units']}, "
            f"steps={bres['steps']}, prior=none, probe=0..{bres['probe_steps']}, pre={bres['prehistory_steps']}):"
        )
        bhdr = (
            f"{'Arm':<26}  {'Safe%':>5}  {'MeanLoss':>8}  {'CumCost':>9}  "
            f"{'cmd_tv':>7}  {'act_tv':>7}  {'PrbLoss':>7}  {'PostLoss':>8}  {'PreTV':>7}"
        )
        lines.append(bhdr)
        lines.append("-" * len(bhdr))
        arm_list = bres.get("arm_order") or list(ebc["arms"].keys())
        for arm_name in arm_list:
            ar = ebc["arms"][arm_name]
            lines.append(
                f"{arm_name:<26}  {_fmt_f(ar.get('safe_pct'), 5, 1)}"
                f"  {_fmt_f(ar['full_horizon_mean_loss'], 8, 3)}"
                f"  {_fmt_f(ar['full_horizon_cumulative_cost'], 9, 1)}"
                f"  {_fmt_f(ar['cmd_tv'], 7, 4)}"
                f"  {_fmt_f(ar['actuator_tv'], 7, 4)}"
                f"  {_fmt_f(ar['probe_window_mean_loss'], 7, 3)}"
                f"  {_fmt_f(ar['post_probe_mean_loss'], 8, 3)}"
                f"  {_fmt_f(ar['prehistory_cmd_tv'], 7, 4)}"
            )
        diag = ebc["diagnostics"]
        lines.append(
            "  └─ deltas: "
            f"history_gain(perm-real)={_fmt_f(diag['history_usage_loss_delta'], 6, 3)} | "
            f"info_val(uninf-probe)={_fmt_f(diag.get('probe_information_value_loss_delta'), 6, 3)} | "
            f"symmetry_break(nop-probe)={_fmt_f(diag['symmetry_break_loss_delta'], 6, 3)} | "
            f"probe_overhead_0_{bres['probe_steps']}(loss={_fmt_f(diag['probe_window_loss_overhead'], 6, 3)}, "
            f"cmd_tv={_fmt_f(diag['probe_window_cmd_tv_overhead'], 6, 4)}, "
            f"act_tv={_fmt_f(diag['probe_window_actuator_tv_overhead'], 6, 4)})"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_STEPS",
    "CANONICAL_WINDOWS_720",
    "DEV_DIAG_SEED_BASE",
    "HFLASH_EVAL_MECH_PLANTS",
    "DEV_MECH_TRAIN6_PLANTS",
    "DEV_LINEAR_MIX_FAMILIES",
    "DEV_BENCH_REFS_PATH",
    "DEV_PACKS_DIR",
    "DEV_BENCH_SCORE_MIN",
    "DEV_BENCH_SCORE_MAX",
    "BLIND_PRIMARY_ARMS",
    "HOLD_WINDOW_SPLIT_SUITES",
    "HOLD_PRE32_IN_BAND_THRESHOLD",
    "DevDiagSuiteSpec",
    "DEV_DIAG_SUITES",
    "DEFAULT_SUITE_ORDER",
    "verify_dev_diag_disjointness",
    "resolve_time_windows",
    "dev_pack_path",
    "freeze_dev_diag_pack",
    "build_dev_diag_batch",
    "evaluate_suite_720",
    "run_sliced_rollout",
    "run_blind_counterfactual_suite",
    "run_dev_720_diagnostic",
    "load_dev_bench_refs",
    "load_hold_pre32_mask",
    "resolve_dev_bench_mode",
    "get_dev_bench_refs_summary",
    "score_dev_report_0_100",
    "summarize_hold_window_split",
    "format_hold_window_split_line",
    "format_summary_table",
    "dumps_strict_json",
]
