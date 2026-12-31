"""Next-generation GPU-batched process control prior, curriculum mixtures, and 7D validation slices.

Procedural scene families:
  0. standard_v2          — conserving STOCK chains + DOF-closed integrable zone CVs + band/span decoupling + slot permutation
  1. boundary_park        — true 0%/100% boundary parking + one-sided zone constraints + economic push + >=2 park<->active switches
  2. strong_nonlinear     — asymmetric_exp (3.3-24.5x), non-monotonic gain_reversal (gain_sign=0, near-fold & branch-flip), ph_sigmoid (10-40x)
  3. long_delay_rhp       — stratified dd in [28, 64] + high-gain silent integrating + strong RHP inverse response + 2x variable delay
  4. grade_transition     — 15-45 band reachable target ramps + synchronized 3-5x gain/time drift + per-segment bias + check_ramp_path
  5. turndown             — low-load valve operation (0.06-0.25) + 2-2.8x delay/lag stretch + c_seat stiction amplification
  6. periodic_disturbance — 3-harmonic diurnal/oscillation + smooth periodic pulse + slow OU drift with peak stroke & slew clipping
  7. multi_fault_stress   — declarative concurrent FaultSpec (F_MAX=3) across 3 compound patterns + 6 single heavy fault kinds
  8. step_load_shock     — unmeasured step disturbances
  9. ill_conditioned_rga — highly coupled actuator pairs
 10. split_range_cascade — split-range valves and inner-loop lags
 11. async_lab_fouling           — asynchronous analyzers with drift and dropout
 12. safety_trip_unstable        — open-loop unstable exothermic modes (tracked & zone) + hard trip interlocks
 13. constraint_conflict_cascade — hard-constraint vs tracking conflict under inner-loop saturation & supply recovery

Every generated operating point is verified by construction via rejection resampling (`check_operating_point`
and `check_ramp_path`), never post-hoc pruned, with zero `aio` imports and zero host sync during rollout.
"""
from __future__ import annotations

import math
import typing
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.linear_kernel import (
    CURVE_ASYMMETRIC_EXP,
    CURVE_GAIN_REVERSAL,
    CURVE_MONOTONE,
    CURVE_PH_SIGMOID,
    EPS_U,
    PIN,
    apply_output_curve,
    output_curve_deriv,
    output_curve_inv,
    valve_flow,
    valve_flow_deriv,
    valve_flow_inv,
)
from hflash.core.rng import Rng
from hflash.core.types import (
    BIG,
    DMAX,
    F_MAX,
    FAULT_BAD,
    FAULT_DRIFT,
    FAULT_DROPOUT,
    FAULT_FREEZE,
    FAULT_SLEW_DEGRADE,
    FAULT_STICK,
    HORIZON,
    NSEG,
    CapSpec,
    FaultSpec,
    MechGroupRuntime,
    ProcessBatch,
    flatten_fields,
    pack_layout,
)

# ---------------------------------------------------------------- global constants & presets
SIZES: dict[str, tuple[int, int]] = {
    "12x5": (12, 5),
    "24x10": (24, 10),
    "48x20": (48, 20),
}
DIMS_DEFAULT: tuple[int, int] = (12, 5)
CARRIED: int = 3
DTS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0)

FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "boundary_park",
    "strong_nonlinear",
    "long_delay_rhp",
    "grade_transition",
    "turndown",
    "periodic_disturbance",
    "multi_fault_stress",
    "step_load_shock",
    "ill_conditioned_rga",
    "split_range_cascade",
    "async_lab_fouling",
    "safety_trip_unstable",
    "constraint_conflict_cascade",
)
# Append-only frozen historical family-ID mapping (#522): NEVER renumber or reuse retired IDs.
FAMILY_MAP_VERSION: str = "v1"
LEGACY_FAMILY_ID_MAP: dict[str, int] = {
    "standard_v2": 0,
    "boundary_park": 1,
    "strong_nonlinear": 2,
    "long_delay_rhp": 3,
    "grade_transition": 4,
    "turndown": 5,
    "periodic_disturbance": 6,
    "multi_fault_stress": 7,
    "step_load_shock": 8,
    "ill_conditioned_rga": 9,
    "split_range_cascade": 10,
    "async_lab_fouling": 11,
    "safety_trip_unstable": 12,
    "constraint_conflict_cascade": 13,
}
FAMILY_IDS: dict[str, int] = dict(LEGACY_FAMILY_ID_MAP)
FAMILY_NAMES_BY_ID: dict[int, str] = {v: k for k, v in FAMILY_IDS.items()}
assert tuple(FAMILY_IDS.keys()) == FAMILIES and len(FAMILY_NAMES_BY_ID) == len(FAMILIES)

MIXTURES: dict[str, dict[str, float]] = {
    "core_anchor": {
        "standard_v2": 0.55,
        "boundary_park": 0.10,
        "strong_nonlinear": 0.08,
        "long_delay_rhp": 0.15,
        "grade_transition": 0.06,
        "turndown": 0.03,
        "periodic_disturbance": 0.03,
        "multi_fault_stress": 0.00,
    },
    "full_curriculum": {
        "standard_v2": 0.35,
        "boundary_park": 0.12,
        "strong_nonlinear": 0.10,
        "long_delay_rhp": 0.15,
        "grade_transition": 0.08,
        "turndown": 0.07,
        "periodic_disturbance": 0.07,
        "multi_fault_stress": 0.06,
    },
    "hard_frontier": {
        "standard_v2": 0.25,
        "boundary_park": 0.14,
        "strong_nonlinear": 0.14,
        "long_delay_rhp": 0.20,
        "grade_transition": 0.09,
        "turndown": 0.07,
        "periodic_disturbance": 0.06,
        "multi_fault_stress": 0.05,
    },
    "stress_ftc": {
        "standard_v2": 0.20,
        "boundary_park": 0.10,
        "strong_nonlinear": 0.10,
        "long_delay_rhp": 0.10,
        "grade_transition": 0.08,
        "turndown": 0.12,
        "periodic_disturbance": 0.10,
        "multi_fault_stress": 0.20,
    },
    "nodiff_curriculum": {
        "standard_v2": 0.20,
        "step_load_shock": 0.18,
        "boundary_park": 0.12,
        "strong_nonlinear": 0.10,
        "long_delay_rhp": 0.14,
        "grade_transition": 0.08,
        "turndown": 0.06,
        "periodic_disturbance": 0.06,
        "multi_fault_stress": 0.06,
    },
    "stage13_h5": {
        "standard_v2": 0.34,
        "multi_fault_stress": 0.14,
        "step_load_shock": 0.14,
        "long_delay_rhp": 0.12,
        "boundary_park": 0.08,
        "strong_nonlinear": 0.06,
        "grade_transition": 0.05,
        "periodic_disturbance": 0.04,
        "turndown": 0.03,
    },
    "universal_v3": {
        "standard_v2": 0.24,
        "grade_transition": 0.10,
        "step_load_shock": 0.10,
        "boundary_park": 0.08,
        "multi_fault_stress": 0.08,
        "strong_nonlinear": 0.06,
        "long_delay_rhp": 0.07,
        "turndown": 0.04,
        "periodic_disturbance": 0.03,
        "ill_conditioned_rga": 0.06,
        "split_range_cascade": 0.05,
        "async_lab_fouling": 0.05,
        "safety_trip_unstable": 0.04,
    },
}

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    fam: {
        "min_ncv": 2 if fam == "constraint_conflict_cascade" else 1,
        "min_nmv": 2 if fam in ("constraint_conflict_cascade", "ill_conditioned_rga", "split_range_cascade") else 1,
        "mechanisms": (
            ("inner_loop_cap",)
            if fam == "constraint_conflict_cascade"
            else (("multi_fault",) if fam == "multi_fault_stress" else ())
        ),
    }
    for fam in FAMILIES
}


def validate_mixture(
    mixture: Union[str, Mapping[str, float]],
) -> tuple[dict[str, float], dict[str, float], list[float]]:
    """Strictly validate a named or custom family mixture (#521).

    Rejects unknown mixture names, unknown/misspelled family names, booleans, non-finite
    weights, negative weights, and zero-sum mixtures rather than silently dropping entries
    or breaking monotonic CDF sampling in `Rng.cat`.
    """
    if isinstance(mixture, str):
        if mixture not in MIXTURES:
            raise ValueError(f"Unknown mixture {mixture!r}; expected one of {tuple(MIXTURES)}")
        weights_map = MIXTURES[mixture]
    elif isinstance(mixture, Mapping):
        if len(mixture) == 0:
            raise ValueError("Custom mixture mapping must be non-empty")
        weights_map = mixture
    else:
        raise TypeError(f"mixture must be a named mixture str or Mapping[str, float], got {type(mixture).__name__}")

    unknown = sorted(str(k) for k in weights_map.keys() if str(k) not in FAMILY_IDS)
    if unknown:
        raise ValueError(f"Unknown family name(s) in mixture: {unknown}; valid families: {FAMILIES}")

    raw_weights: dict[str, float] = {}
    for k, v in weights_map.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Mixture weight for {k!r} must be a real number, got {v!r}")
        wf = float(v)
        if not math.isfinite(wf) or wf < 0.0:
            raise ValueError(f"Mixture weight for {k!r} must be finite and >= 0, got {v!r}")
        raw_weights[str(k)] = wf

    total = sum(raw_weights.values())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Mixture weights must sum to a finite positive value, got {raw_weights}")

    norm_weights = {k: v / total for k, v in raw_weights.items()}
    probs = [float(norm_weights.get(f_name, 0.0)) for f_name in FAMILIES]
    return raw_weights, norm_weights, probs


def _build_mechanism_summary(
    batch: ProcessBatch,
    dims_4: Optional[tuple[int, int, int, int]] = None,
    *,
    horizon: Optional[int] = None,
) -> dict[str, Any]:
    """Audit realized physical mechanisms vs base generation families on the live `ProcessBatch` (#521/#530).

    Separates base family identity from physically attached mechanisms (e.g. `SupplyCapEvent` attached
    to `standard_v2` or mechanistic `qtank`) and always reflects the current batch size `batch.n`
    (never stale parent counts after `select_units()`).
    """
    n = int(batch.n)
    d4 = tuple(int(x) for x in (dims_4 if dims_4 is not None else batch.dims[:4]))
    nmv_dim = int(d4[1])
    if batch.family_id is not None:
        fids = batch.family_id.detach().cpu().tolist()
        fam_names = [
            FAMILIES[int(fi)] if 0 <= int(fi) < len(FAMILIES) else f"family_{fi}"
            for fi in fids
        ]
        ccc_fid = FAMILY_IDS["constraint_conflict_cascade"]
        ccc_mask = batch.family_id.detach().cpu() == ccc_fid
    else:
        pnames = batch.meta.get("plant_names")
        if isinstance(pnames, (list, tuple)) and len(pnames) == n:
            fam_names = [f"mech:{pn}" for pn in pnames]
        else:
            fam_names = ["mechanistic"] * n
        ccc_mask = torch.zeros(n, dtype=torch.bool)

    req_by_fam: dict[str, int] = {}
    for fn in fam_names:
        req_by_fam[fn] = req_by_fam.get(fn, 0) + 1

    n_ccc_req = int(ccc_mask.sum().item())
    mvm_cpu = batch.c["mvm"].detach().cpu()
    has2_cpu = (
        (mvm_cpu[:, 0] > 0) & (mvm_cpu[:, 1] > 0)
        if mvm_cpu.shape[1] >= 2
        else torch.zeros(n, dtype=torch.bool)
    )
    cap = batch.cap
    if cap is not None:
        cap_act_cpu = cap.active.detach().cpu()
        cap_sched = cap_act_cpu.any(dim=1)
        cap_exp = cap_sched & cap.expose_obs.detach().cpu()
        cap_nar = cap_sched & cap.narrow_lim.detach().cpu()
        if horizon is not None:
            h_lim = int(horizon)
            cap_k0_cpu = cap.k0.detach().cpu()
            cap_dur_cpu = cap.dur.detach().cpu()
            cap_in_h = (cap_act_cpu & (cap_k0_cpu < h_lim) & ((cap_k0_cpu + cap_dur_cpu) > 0)).any(dim=1)
            in_horizon_cnt: Optional[int] = int(cap_in_h.sum().item())
        else:
            in_horizon_cnt = None
    else:
        cap_sched = torch.zeros(n, dtype=torch.bool)
        cap_exp = torch.zeros(n, dtype=torch.bool)
        cap_nar = torch.zeros(n, dtype=torch.bool)
        in_horizon_cnt = 0 if horizon is not None else None

    cap_by_fam: dict[str, int] = {}
    for i, is_on in enumerate(cap_sched.tolist()):
        if is_on:
            fn = fam_names[i]
            cap_by_fam[fn] = cap_by_fam.get(fn, 0) + 1

    total_sched = int(cap_sched.sum().item())
    ccc_elig = int((ccc_mask & has2_cpu).sum().item())
    ccc_sched = int((ccc_mask & cap_sched).sum().item())
    non_ccc_sched = int(((~ccc_mask) & cap_sched).sum().item())
    ccc_degen = n_ccc_req - ccc_sched
    degen_reasons: dict[str, int] = {}
    if ccc_degen > 0:
        if nmv_dim < 2:
            degen_reasons["nmv_lt_2"] = ccc_degen
        else:
            no_two_mv = int((ccc_mask & (~has2_cpu)).sum().item())
            if no_two_mv > 0:
                degen_reasons["active_mv_lt_2"] = no_two_mv
            rem = ccc_degen - no_two_mv
            if rem > 0:
                degen_reasons["cap_not_scheduled"] = rem

    out: dict[str, Any] = {
        "generated_units": n,
        "current_units": n,
        "dims": list(d4),
        "horizon": int(horizon) if horizon is not None else None,
        "requested_by_family": req_by_fam,
        "mechanisms": {
            "inner_loop_cap": {
                "requested": n_ccc_req + non_ccc_sched,
                "from_constraint_conflict_family": ccc_sched,
                "from_attached_scenario": non_ccc_sched,
                "by_family": cap_by_fam,
                "eligible_has2_mv": ccc_elig,
                "scheduled": total_sched,
                "in_horizon": in_horizon_cnt,
                "exposed_obs": int(cap_exp.sum().item()),
                "narrow_lim": int(cap_nar.sum().item()),
                "degenerate": ccc_degen,
                "degenerate_reasons": degen_reasons,
            }
        },
    }
    if "source_generated_units" in batch.meta:
        out["source_generated_units"] = int(batch.meta["source_generated_units"])
    return out


def _validate_unit_bool_mask(mask: Optional[torch.Tensor], n: int, name: str) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    t = mask.detach().cpu() if isinstance(mask, torch.Tensor) else torch.as_tensor(mask)
    if t.ndim != 1 or t.shape[0] != n:
        raise ValueError(
            f"{name} must be a 1D per-unit mask of shape ({n},), got shape {tuple(t.shape)}. "
            "Do not pass broadcastable (B, 1) masks; use summarize_step_mechanism_funnel() for (T, B) step masks (#521/#530)."
        )
    if t.dtype != torch.bool:
        if t.is_floating_point():
            raise ValueError(f"{name} must have boolean dtype, got {t.dtype}")
        t = t != 0
    return t


def summarize_mechanism_funnel(
    batch: ProcessBatch,
    *,
    triggered_mask: Optional[torch.Tensor] = None,
    scored_mask: Optional[torch.Tensor] = None,
    recovered_mask: Optional[torch.Tensor] = None,
    horizon: Optional[int] = None,
) -> dict[str, Any]:
    """Report live requested -> mechanism_present -> in_horizon -> triggered -> scored -> recovered counts (#521/#530).

    Always recomputes from the live `batch` (never stale parent counts after `select_units()`), counts all
    physically attached `CapSpec` mechanisms regardless of base generation family, and rejects non-1D unit masks.
    """
    n = int(batch.n)
    base = _build_mechanism_summary(batch, batch.dims[:4], horizon=horizon)
    cap_info = base["mechanisms"]["inner_loop_cap"]
    cap = batch.cap
    cap_sched = cap.active.detach().cpu().any(dim=1) if cap is not None else torch.zeros(n, dtype=torch.bool)
    trig = _validate_unit_bool_mask(triggered_mask, n, "triggered_mask")
    scor = _validate_unit_bool_mask(scored_mask, n, "scored_mask")
    rec = _validate_unit_bool_mask(recovered_mask, n, "recovered_mask")
    out = dict(base)
    out["funnel_inner_loop_cap"] = {
        "current_units": n,
        "requested": cap_info["requested"],
        "generated": n,
        "mechanism_present": int(cap_sched.sum().item()),
        "in_horizon": cap_info["in_horizon"],
        "by_family": dict(cap_info["by_family"]),
        "from_constraint_conflict_family": cap_info["from_constraint_conflict_family"],
        "from_attached_scenario": cap_info["from_attached_scenario"],
        "degenerate": cap_info["degenerate"],
        "triggered": int((cap_sched & trig).sum().item()) if trig is not None else None,
        "scored": int((cap_sched & scor).sum().item()) if scor is not None else None,
        "recovered": int((cap_sched & rec).sum().item()) if rec is not None else None,
    }
    return out


def summarize_step_mechanism_funnel(
    batch: ProcessBatch,
    *,
    step_active: torch.Tensor,
    step_triggered: torch.Tensor,
    step_scored: Optional[torch.Tensor] = None,
    step_recovered: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Step-level (T, B) reducer separating per-unit reach (<= B) from total event-step counts (#521/#530)."""
    n = int(batch.n)
    act = step_active.detach().cpu().bool()
    trig = step_triggered.detach().cpu().bool()
    if act.ndim != 2 or act.shape[1] != n:
        raise ValueError(f"step_active must have shape (T, {n}), got {tuple(act.shape)}")
    if trig.shape != act.shape:
        raise ValueError(f"step_triggered shape {tuple(trig.shape)} != step_active shape {tuple(act.shape)}")
    T = int(act.shape[0])
    if step_scored is not None:
        scor = step_scored.detach().cpu().bool()
        if scor.shape != act.shape:
            raise ValueError(f"step_scored shape {tuple(scor.shape)} != step_active shape {tuple(act.shape)}")
    else:
        t_idx = torch.arange(T, dtype=torch.long)[:, None]
        scor = t_idx >= batch.k_first.detach().cpu()[None, :]

    hit_step = act & trig
    hit_scored_step = hit_step & scor
    unit_hit = hit_step.any(dim=0)
    unit_hit_scored = hit_scored_step.any(dim=0)
    unit_rec: Optional[torch.Tensor] = None
    rec_steps: Optional[int] = None
    if step_recovered is not None:
        rec = step_recovered.detach().cpu().bool()
        if rec.shape != act.shape:
            raise ValueError(f"step_recovered shape {tuple(rec.shape)} != step_active shape {tuple(act.shape)}")
        unit_rec = rec.any(dim=0)
        rec_steps = int(rec.sum().item())

    summary = summarize_mechanism_funnel(
        batch,
        triggered_mask=unit_hit,
        scored_mask=unit_hit_scored,
        recovered_mask=unit_rec,
        horizon=T,
    )
    summary["step_counts_inner_loop_cap"] = {
        "steps": T,
        "active_unit_steps": int(act.sum().item()),
        "triggered_unit_steps": int(hit_step.sum().item()),
        "triggered_scored_unit_steps": int(hit_scored_step.sum().item()),
        "recovered_unit_steps": rec_steps,
    }
    return summary

VAL_SLICES_V2: dict[str, dict[str, Any]] = {
    "long_delay": {"family": "long_delay_rhp", "n": 48, "dims": "12x5", "unpaired": False},
    "boundary_park": {"family": "boundary_park", "n": 48, "dims": "12x5", "unpaired": False},
    "gain_reversal": {"family": "strong_nonlinear", "n": 48, "dims": "12x5", "unpaired": False},
    "conserving_level": {"family": "standard_v2", "n": 48, "dims": "12x5", "unpaired": False, "stock_p": 1.0, "iz_p": 0.75},
    "periodic_dist": {"family": "periodic_disturbance", "n": 48, "dims": "12x5", "unpaired": False},
    "grade_transition": {"family": "grade_transition", "n": 48, "dims": "12x5", "unpaired": False},
    "blind_pairing": {"family": "mixed_blind", "n": 64, "dims": "12x5", "unpaired": True},
}

# Physical operability & rigor bounds
ULO: float = 0.05
UHI: float = 0.95
U_MARGIN: float = 0.03
U_MARGIN_TURNDOWN: float = 0.02
ON: float = 1e-9
SNAP: float = 1e-6
SIGMA_MIN: float = 0.5
GAIN_MAX: float = 800.0
WANDER: float = 0.03
ZONE_MARGIN: float = 1.0
STICK_MAX: float = 1.0
FOLD_MARGIN: float = 0.08
F = torch.float64

# Structure priors
NM_P = (0.08, 0.22, 0.30, 0.22, 0.18)
NZ_P = (0.35, 0.25, 0.20, 0.12, 0.08)
ND_P = (0.40, 0.35, 0.25)
NQ_P = (0.30, 0.40, 0.30)
T_RANGE = (2.5, 90.0)
TAU_MAX = 150.0
RTH = ((0.01, 0.30), (0.30, 1.20), (1.20, 4.00))
STORE_P = 0.25
STORE_T = (40.0, 200.0)
STORE_FAST = (1.0, 20.0)
STORE_ROW_P, TAIL_ROW_P = 0.80, 0.05
TAIL_T = (6.0, 60.0)
TAIL_SHARE = (0.30, 0.90)
TAIL_MIN = 4.0
DEC, SER, INT, SEP, BLE, SPA = range(6)
ARCH = ("decoupled", "series", "interacting", "separation", "blending", "sparse", "mechanism", "plant")
PLANT_ARCH = 7
ARCH_P = (0.10, 0.15, 0.25, 0.25, 0.10, 0.15)
KIND_P = (0.35, 0.25, 0.10, 0.10, 0.20)
RGA_MIN = 0.03
ALT_PAIR_P = 0.10
GEO_P, GEO = 0.70, (2.0, 30.0)
GEO_NEAR = 0.15
FAT_P = 0.30
NR_P = (0.70, 0.20, 0.10)
REST_BAND = (0.04, 0.12)
REST_EPS = 1e-4
EQ_SOFT = 1e-6
REST_TAU = (0.5, 3.0)

DOWN_P, DOWN_FADE = 0.70, 0.50
DOWN_GAIN = (0.15, 0.70)
BACK_P, BACK_GAIN = 0.15, (0.05, 0.25)
UNIT_T = 0.30
LOCAL_P = 0.70
ZONE_PER = (1.0, 2.5)
ECON_P, ECON_SHARE = 0.85, (0.35, 0.80)
LARGE_EXC, LARGE_RIDE = 0.50, 0.90
STD_RIDE_SMALL = 0.35
PUSH_MORE = 0.50
THIN_P, THIN_SHARE = 0.35, (0.15, 0.50)

# Conserving stock chains
STOCK_P_DEFAULT = 0.40
IZ_P_DEFAULT = 0.50
STOCK_MAX_SMALL = 4
STOCK_CAP = 0.40
STOCK_AGAINST = 0.50
STOCK_FEED = (0.10, 0.50)
STOCK_MEASURED = 0.70
STOCK_REC = 0.35
STOCK_SIDE = 0.40
STOCK_WIDE = 0.60
STOCK_BAND = (0.08, 0.25)
STOCK_FILL = (15.0, 100.0)

# Events
SP, PROC, BOTH, LOAD, DV, LIMIT, PRIO, OVER_SP, OVER_LOAD, MV_LIMIT, RETURN, ZONE_LIMIT, MV_OUT, PUSH, GRADE = range(15)
EVENTS = (
    "setpoint",
    "process",
    "both",
    "load",
    "dv",
    "limit",
    "priority",
    "over_setpoint",
    "over_load",
    "mv_limit",
    "return",
    "zone_limit",
    "mv_out",
    "push",
    "grade",
)
EXCURSIONS = (OVER_SP, OVER_LOAD, MV_LIMIT, ZONE_LIMIT, MV_OUT, PUSH)
EVENT_P = (0.30, 0.20, 0.12, 0.15, 0.10, 0.08, 0.05)
EXC_P = 0.15
EXC_TRIES = 3
EXC_KIND_P = (0.30, 0.20, 0.20, 0.15, 0.15)
PUSH_P = 0.50
ZONE_PAST = (2.0, 15.0)
ZONE_GIVE = 1.5
GIVE = (1.5, 30.0)
LEVEL_DRIFT = 0.05
ALPHA = (1.0, 0.60, 0.35, 0.20, 0.10, 0.05)
TRAVEL = 1.5
SETTLE, STAY = 1.5, 0.5
FIRST_EVENT = (20, 80)
RENEW = (10, 40)
RAMP_P = 0.65
RESTORE_P = 0.35
MOVE_MIN, LOAD_MIN = 1.5, 0.5
MIN_GAP = 5
PROCESS = ("gain", "actuator", "time", "dead", "curve", "output", "friction", "lag")

SEG_FIELDS: tuple[str, ...] = (
    "K",
    "p1r",
    "p1i",
    "p2r",
    "p2i",
    "c0r",
    "c0i",
    "c1r",
    "c1i",
    "dead",
    "gam",
    "fs",
    "fd",
    "tlag",
    "wa",
    "wb",
    "wc",
    "bias",
    "dlev",
)
TASK_FIELDS: tuple[str, ...] = (
    "tgt",
    "plo",
    "phi",
    "scale",
    "cvw",
    "lo",
    "hi",
    "ulo",
    "uhi",
    "rtgt",
    "alo",
    "ahi",
    "blo",
    "bhi",
)


class Menu(typing.NamedTuple):
    """Per-window event schedule controls."""

    rate: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    pace: float = 1.0
    move: float = 1.0
    step: float = 1.0
    proc: float = 1.0
    wander: float = 1.0
    turn: float = 0.0
    joint: float = 0.0
    pulse: float = 0.0
    drop: tuple[str, ...] = ()
    exc: Optional[float] = None
    ride: Optional[float] = None
    heavy: float = 0.0
    shift: float = 0.0


# ---------------------------------------------------------------- size & dimension helpers
def parse_dims(dims: Union[str, Sequence[int]]) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Parse `dims` into `(logical_dims, storage_dims)` 4-tuples `(ncv, nmv, nd, nq)` (#528).

    The linear kernel stores equal-width `(nd, nq)` buffers (`max(nd, nq)` each). When an explicit
    4-tuple declares `nd != nq`, `logical_dims` retains the declared `(nd, nq)` capacity bounds so
    role sampling, gains, events, and public DV rows never activate padded slots, while
    `storage_dims` supplies the equal-width buffer layout. For equal `nd == nq` (or presets / 2- or
    3-tuples), `logical_dims == storage_dims`.
    """
    if isinstance(dims, str):
        if dims not in SIZES:
            raise ValueError(f"Unknown dims preset {dims!r}; expected one of {tuple(SIZES)} or a tuple")
        dims = SIZES[dims]
    t = tuple(int(x) for x in dims)
    if len(t) == 2:
        ncv, nmv = t
        if ncv < nmv or nmv < 1:
            raise ValueError(f"Invalid dims ({ncv}, {nmv}): require ncv >= nmv >= 1")
        nd = min(max(1, (2 * nmv) // 5), max(0, ncv - nmv - 1)) if ncv > nmv + 1 else (1 if ncv > nmv else 0)
        d4 = (ncv, nmv, nd, nd)
        return d4, d4
    if len(t) == 3:
        ncv, nmv, nd = t
        if ncv < nmv or nmv < 1 or nd < 0:
            raise ValueError(f"Invalid dims ({ncv}, {nmv}, {nd}): require ncv >= nmv >= 1 and nd >= 0")
        d4 = (ncv, nmv, nd, nd)
        return d4, d4
    if len(t) == 4:
        ncv, nmv, nd, nq = t
        if ncv < nmv or nmv < 1 or nd < 0 or nq < 0:
            raise ValueError(f"Invalid dims ({ncv}, {nmv}, {nd}, {nq}): require ncv >= nmv >= 1 and nd, nq >= 0")
        logical = (ncv, nmv, nd, nq)
        m = max(nd, nq)
        storage = (ncv, nmv, m, m)
        return logical, storage
    raise ValueError(f"dims must have length 2, 3, or 4, got {t}")


def resolve_dims(dims: Union[str, Sequence[int]]) -> tuple[int, int, int, int]:
    """Normalize `dims` ('12x5', '24x10', '48x20', (ncv, nmv), (ncv, nmv, nd), or (ncv, nmv, nd, nq)) to storage `(ncv, nmv, nd, nq)`."""
    _, storage = parse_dims(dims)
    return storage


def sizes_of(dims: Union[str, Sequence[int]]) -> tuple[int, int, int, int, int, int]:
    """Return `(NCV, NMV, ND, NQ, NDQ, NU)` for a dims specification."""
    ncv, nmv, nd, nq = resolve_dims(dims)
    return ncv, nmv, nd, nq, nd + nq, nmv + nd + nq


def sizes(p: Mapping[str, torch.Tensor]) -> tuple[int, int, int, int, int, int]:
    """Read `(NCV, NMV, ND, NQ, NDQ, NU)` directly from a plant dictionary."""
    ncv, nu = p["K"].shape[-2:]
    ndq = p["dlev"].shape[-1]
    nmv = nu - ndq
    nd = ndq // 2
    nq = ndq - nd
    return ncv, nmv, nd, nq, ndq, nu


def nzmax(dims: Union[str, Sequence[int]]) -> int:
    ncv, nmv, nd, _ = resolve_dims(dims)
    if (ncv, nmv) == (12, 5):
        return max(0, ncv - nmv - nd - 1)
    return max(0, ncv - nmv)


def up(x: torch.Tensor) -> torch.Tensor:
    return (x - SNAP).ceil()


def down(x: torch.Tensor) -> torch.Tensor:
    return (x + SNAP).floor()


def in_service(ulo: torch.Tensor, uhi: torch.Tensor) -> torch.Tensor:
    return (uhi - ulo) > (2.5 * PIN)


def held(p: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return (p["mvm"] > 0) & (p["uhi"] <= p["ulo"])


def _cdiv(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = (br * br + bi * bi).clamp_min(1e-30)
    return (ar * br + ai * bi) / d, (ai * br - ar * bi) / d


def derive(p: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Compute exact zero-order-hold mode weights `c0r, c0i, c1r, c1i` from poles and zero `beta`."""
    p1r, p1i, p2r, p2i, beta = p["p1r"], p["p1i"], p["p2r"], p["p2i"], p["beta"]
    nr, ni = (1.0 - beta * p1r) * p2r + beta * p1i * p2i, (1.0 - beta * p1r) * p2i - beta * p1i * p2r
    c1r, c1i = _cdiv(nr, ni, p2r - p1r, p2i - p1i)
    nr, ni = (1.0 - beta * p2r) * p1r + beta * p2i * p1i, (1.0 - beta * p2r) * p1i - beta * p2i * p1r
    c2r, c2i = _cdiv(nr, ni, p1r - p2r, p1i - p2i)
    first = p["first"] > 0
    p["c0r"] = torch.where(first, torch.ones_like(c1r), c1r)
    p["c0i"] = torch.where(first, torch.zeros_like(c1i), c1i)
    p["c1r"] = torch.where(first, torch.zeros_like(c2r), c2r)
    p["c1i"] = torch.where(first, torch.zeros_like(c2i), c2i)
    return p


def _curve_args(p: Mapping[str, torch.Tensor]):
    return p.get("curve_kind"), p.get("wb"), p.get("wc"), p.get("curve_br")


def _h(v: torch.Tensor, p: Mapping[str, torch.Tensor]) -> torch.Tensor:
    ck, wb, wc, _ = _curve_args(p)
    return apply_output_curve(v, p["wa"], ck, wb, wc)


def _hprime(v: torch.Tensor, p: Mapping[str, torch.Tensor]) -> torch.Tensor:
    ck, wb, wc, _ = _curve_args(p)
    return output_curve_deriv(v, p["wa"], ck, wb, wc)


def _hinv(y: torch.Tensor, p: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    ck, wb, wc, br = _curve_args(p)
    return output_curve_inv(y, p["wa"], ck, wb, wc, br)


def _fs_eff(p: Mapping[str, torch.Tensor], un: torch.Tensor) -> torch.Tensor:
    fs = p["fs"]
    if "c_seat" in p:
        return fs * (1.0 + p["c_seat"] * torch.exp(-un.clamp_min(0.0) / 0.12))
    return fs


# ---------------------------------------------------------------- Hungarian pairing assignment
def assign(cost: torch.Tensor) -> torch.Tensor:
    """Deterministic batched Hungarian minimum-cost assignment."""
    m, n, dev, dt = cost.shape[0], cost.shape[1], cost.device, cost.dtype
    inf = math.inf if dt.is_floating_point else 2**62
    a = torch.zeros(m, n + 1, n + 1, dtype=dt, device=dev)
    a[:, 1:, 1:] = cost
    u = torch.zeros(m, n + 1, dtype=dt, device=dev)
    v = torch.zeros(m, n + 1, dtype=dt, device=dev)
    row = torch.zeros(m, n + 1, dtype=torch.long, device=dev)
    way = torch.zeros(m, n + 1, dtype=torch.long, device=dev)
    ar = torch.arange(m, device=dev)
    cols = torch.arange(n + 1, device=dev)[None]
    real = cols > 0
    for i in range(1, n + 1):
        row[:, 0] = i
        j0 = torch.zeros(m, dtype=torch.long, device=dev)
        near = torch.full((m, n + 1), inf, dtype=dt, device=dev)
        used = torch.zeros(m, n + 1, dtype=torch.bool, device=dev)
        live = torch.ones(m, dtype=torch.bool, device=dev)
        for _ in range(n + 1):
            used[ar, j0] = used[ar, j0] | live
            i0 = row[ar, j0]
            cur = a[ar, i0] - u[ar, i0][:, None] - v
            free = ~used & real
            better = free & (cur < near) & live[:, None]
            near = torch.where(better, cur, near)
            way = torch.where(better, j0[:, None], way)
            reach_c = torch.where(free, near, torch.full_like(near, inf))
            delta = reach_c.amin(1)
            j1 = torch.where(reach_c == delta[:, None], cols, n + 1).amin(1)
            delta = torch.where(live, delta, torch.zeros_like(delta))[:, None]
            u = u.scatter_add(1, row, torch.where(used, delta, torch.zeros_like(near)))
            v = v - torch.where(used, delta, torch.zeros_like(near))
            near = torch.where(used, near, near - delta)
            j0 = torch.where(live, j1, j0)
            live = live & (row[ar, j0] != 0)
            if not bool(live.any()):
                break
        go = torch.ones(m, dtype=torch.bool, device=dev)
        for _ in range(n + 1):
            j1 = way[ar, j0]
            row[ar, j0] = torch.where(go, row[ar, j1], row[ar, j0])
            j0 = torch.where(go, j1, j0)
            go = go & (j0 != 0)
            if not bool(go.any()):
                break
    return row[:, 1:] - 1


FAR = 1e6
PAIR_Q, PAIR_TIE = 2.0**20, 4096


def best_pairing(
    B: torch.Tensor,
    mvm: torch.Tensor,
    alt: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RGA-optimal pairing assignment with deterministic integer tie-breaking."""
    m, n, dev = B.shape[0], B.shape[1], B.device
    act = mvm > 0
    eye = torch.eye(n, dtype=F, device=dev)
    both = act[:, :, None] & act[:, None, :]
    Bm = torch.where(both, B, eye)
    Bi, bad = torch.linalg.inv_ex(Bm)
    lam = Bm * Bi.transpose(1, 2)
    an = torch.arange(n, device=dev)
    stay = torch.where(eye > 0, torch.zeros_like(lam), torch.full_like(lam, FAR))
    cost = torch.where(both, lam.clamp_min(1e-3).log().abs() + 100.0 * (lam <= 1e-9), stay).nan_to_num(FAR, FAR, FAR)
    best = assign((cost * PAIR_Q).round().long() * PAIR_TIE + (an[:, None] - an[None, :]).abs())
    if alt is not None and u is not None:
        cost_alt = torch.where(both, torch.where(lam > 0.05, u, torch.full_like(lam, FAR)), stay)
        other = assign(cost_alt)
        fine = torch.gather(cost_alt, 1, other[:, None, :]).sum((1, 2)) < FAR / 2
        best = torch.where((alt & fine)[:, None], other, best)
    return torch.where((bad > 0)[:, None], an[None].expand(m, -1), best)


# ---------------------------------------------------------------- steady state, QP optimum, & operability checks
def _balance_mask(p: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """(B, NMV) rows forming the exact n_m steady balance equations: tracked rows U integrable zone rows."""
    _, NMV, _, _, _, _ = sizes(p)
    return (p["trk"][:, :NMV] > 0) | ((p["zon"][:, :NMV] > 0) & (p["integ"][:, :NMV] > 0))


def _system(p: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Square steady-state balance matrix A (B, NMV, NMV) covering tracked + integrable zone rows."""
    _, NMV, _, _, _, _ = sizes(p)
    eye = torch.eye(NMV, dtype=F, device=p["K"].device).expand(p["K"].shape[0], -1, -1)
    bal = _balance_mask(p)
    return torch.where(bal[:, :, None], p["K"][:, :NMV, :NMV], eye), bal


def solve_steady(p: Mapping[str, torch.Tensor], tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form steady-state balance solver supporting both tracked CVs and integrable zone CVs.

    Equations on the balance block B = {trk} U {zon & integ} (|B| == nm):
      - self-regulating tracked: K_i q = h^{-1}(tgt_i) - d_ss,i
      - integrating tracked:     K_i q = -d_ss,i - lam_i (h^{-1}(tgt_i) - vc_i)
      - integrable zone (lam=0): K_i q = -d_ss,i  (exact zero net-inflow balance; level sits at vc_i)

    Returns:
      ue: (B, NMV) steady valve flows
      v:  (B, NCV) steady latent CV states before output curve
      ok: (B,) bool whether curve inversions succeeded on all tracked rows
    """
    _, NMV, _, _, _, _ = sizes(p)
    vt, okh = _hinv(tgt, p)
    dss = (p["K"][:, :, NMV:] * p["dlev"][:, None, :]).sum(-1) + p["bias"]
    A, bal = _system(p)
    ig = p["integ"][:, :NMV] > 0
    iz = (p["zon"][:, :NMV] > 0) & ig
    need_trk = torch.where(ig, -dss[:, :NMV] - (p["lam"] * (vt - p["vc"]))[:, :NMV], vt[:, :NMV] - dss[:, :NMV])
    need = torch.where(iz, -dss[:, :NMV], need_trk)
    rhs = torch.where(bal, need, torch.zeros_like(need))
    ue, bad = torch.linalg.solve_ex(A, rhs[..., None])
    ue = torch.where(bad[:, None] > 0, torch.full_like(rhs, math.nan), ue[..., 0]) * p["mvm"]
    v_lin = (p["K"][:, :, :NMV] * ue[:, None, :]).sum(-1) + dss
    v_int = torch.where(p["trk"] > 0, vt, p["vc"])
    v = torch.where(p["integ"] > 0, v_int, v_lin)
    ok_inv = (okh | (p["trk"] == 0)).all(-1) & (bad == 0)
    return ue, v, ok_inv


def scaled_gains(p: Mapping[str, torch.Tensor], un: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Steady gains G (B, NMV, NMV) on the balance block in bands per full MV span (100 steps for levels)."""
    _, NMV, _, _, _, _ = sizes(p)
    dv = _hprime(v, p)[:, :NMV, None]
    rate = torch.where(p["integ"][:, :NMV, None] > 0, 100.0 / p["tint"][:, :NMV, None], torch.ones_like(dv))
    dq = valve_flow_deriv(un, p["gam"])[:, None, :]
    G = dv * rate * p["K"][:, :NMV, :NMV] * dq / p["bandf"][:, :NMV, None]
    bal = _balance_mask(p)
    both = bal[:, :, None] & (p["mvm"] > 0)[:, None, :]
    return torch.where(both, G, torch.eye(NMV, dtype=F, device=G.device) * 1e3), both


def rga(p: Mapping[str, torch.Tensor], G: torch.Tensor) -> torch.Tensor:
    _, NMV, _, _, _, _ = sizes(p)
    Gi, bad = torch.linalg.inv_ex(G)
    L = G * Gi.transpose(1, 2)
    out = torch.where(p["mvm"] > 0, (L * p["link"][:, :NMV, :]).sum(1), torch.ones_like(p["mvm"]))
    return torch.where((bad > 0)[:, None], torch.zeros_like(out), out)


def operable_interior(p: Mapping[str, torch.Tensor], tgt: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Verify interior physical operability with margins (rules 1, 2, 6, 7).

    Checks all 7 criteria from spec:
      1. `solve_steady` finite and `ue >= 0`
      2. Valve position margin `un in [ulo + m_u + u_peak, uhi - m_u - u_peak]`
      3. Zone CV margin `y in [lo + band, hi - band]` (including integrable zone buffer levels)
      4. Targets in `[0.03, 0.97]` (resting rows `[0.0, 1.0]`) and latent `v in (-0.3, 1.3)`
      5. Non-monotonic fold margin (`curve_kind == 2`): `|v - v*| >= FOLD_MARGIN`
      6. Gain conditioning & actuator resolution: `sigma_min(G) >= SIGMA_MIN` and `max |G| <= GAIN_MAX`
      7. Effective seat-stiction cap: `max |G| * fs_eff(un) <= STICK_MAX`
    """
    ue, v, ok = solve_steady(p, tgt)
    mvm = p["mvm"] > 0
    un = valve_flow_inv(ue.clamp_min(0.0), p["gam"]) * p["mvm"]
    ok = ok & torch.isfinite(ue).all(-1) & torch.isfinite(un).all(-1) & ((ue >= -ON) | ~mvm).all(-1)
    pin = held(p)
    u_margin = p["u_margin"][:, None] if "u_margin" in p else torch.full_like(un, U_MARGIN)
    u_peak = p["u_peak"] if "u_peak" in p else torch.zeros_like(un)
    # Cap reserved peak margin so it never exceeds half the available span
    room_half = ((p["uhi"] - p["ulo"]) * 0.45 - u_margin).clamp_min(0.0)
    eff_margin = u_margin + torch.minimum(u_peak, room_half)
    ok = (
        ok
        & (((un >= p["ulo"] + eff_margin - ON) & (un <= p["uhi"] - eff_margin + ON)) | ~mvm | pin).all(-1)
        & (((un - p["ulo"]).abs() <= 1e-8) | ~pin).all(-1)
    )
    y = _h(v, p)
    zm = ZONE_MARGIN * p["bandf"]
    ok = ok & (((y >= p["lo"] + zm - ON) & (y <= p["hi"] - zm + ON)) | (p["zon"] == 0)).all(-1)
    rst = p["rst"] > 0
    t_lo_chk = torch.where(rst, torch.zeros_like(tgt), torch.full_like(tgt, 0.03))
    t_hi_chk = torch.where(rst, torch.ones_like(tgt), torch.full_like(tgt, 0.97))
    ok = ok & (((tgt >= t_lo_chk - ON) & (tgt <= t_hi_chk + ON)) | (p["trk"] == 0)).all(-1)
    ok = ok & (((v > -0.3) & (v < 1.3)) | (p["prc"] == 0)).all(-1)

    if "curve_kind" in p:
        is_fold = (p["curve_kind"] == CURVE_GAIN_REVERSAL) & (p["prc"] > 0)
        wb = p["wb"]
        ok = ok & (((v - wb).abs() >= FOLD_MARGIN - ON) | ~is_fold).all(-1)

    G, both = scaled_gains(p, un, v)
    G = torch.where(torch.isfinite(G), G, torch.zeros_like(G))
    sv = torch.linalg.svdvals(G)
    ok = ok & (sv[:, -1] >= SIGMA_MIN) & ((G.abs() * both).amax((1, 2)) <= GAIN_MAX)
    fs_e = _fs_eff(p, un)
    ok = ok & ((G.abs() * both * fs_e[:, None, :]).amax((1, 2)) <= STICK_MAX + ON)
    return ok, dict(ue=ue, un=un, v=v, y=y, G=G)


def phi_of(p: Mapping[str, torch.Tensor], xv: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    _, _, ND, _, _, _ = sizes(p)
    src = torch.cat((xv, (d[:, :ND] + 1.0) * 0.5), dim=1) if ND > 0 else xv
    load = torch.gather(src, 1, p["jload"].long()[:, None])[:, 0].clamp(0.0, 1.0)
    w = ((load + 0.25) / (p["uref"] + 0.25)) ** p["kap"]
    return torch.where(p["warp"] > 0, w, torch.ones_like(w)).clamp(0.33, 3.0)


def _vbounds(p: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Safe latent-state bounds `(vlo, vhi)` per row respecting output curve domain & fold margin."""
    a, b = p["wa"], p["bandf"]
    trk = p["trk"] > 0
    mg = 1.2 * ZONE_MARGIN * b
    zinv = torch.where(a < 0, 0.9 / (4.0 * (-a).clamp_min(1e-9)), torch.full_like(a, 9.0))
    zt, zz = zinv.clamp_max(0.46), zinv.clamp_max(0.70)
    ylo = torch.where(trk, 0.5 - zt, torch.maximum(0.5 - zz, torch.where(torch.isfinite(p["lo"]), p["lo"] + mg, -torch.ones_like(a))))
    yhi = torch.where(trk, 0.5 + zt, torch.minimum(0.5 + zz, torch.where(torch.isfinite(p["hi"]), p["hi"] - mg, 2.0 * torch.ones_like(a))))

    # Default monotone bounds
    vlo0, _ = output_curve_inv(ylo, a)
    vhi0, _ = output_curve_inv(yhi, a)
    if "curve_kind" not in p:
        return vlo0.clamp(-0.25, 1.25), vhi0.clamp(-0.25, 1.25)

    ck = p["curve_kind"]
    wb, wc, br = p["wb"], p["wc"], p["curve_br"]
    # For asymmetric_exp (1) and ph_sigmoid (3): monotone on [0.04, 0.96] -> exact inverse
    ylo_m = torch.where(trk, torch.full_like(a, 0.04), torch.where(torch.isfinite(p["lo"]), (p["lo"] + mg).clamp(0.02, 0.98), torch.full_like(a, 0.02)))
    yhi_m = torch.where(trk, torch.full_like(a, 0.96), torch.where(torch.isfinite(p["hi"]), (p["hi"] - mg).clamp(0.02, 0.98), torch.full_like(a, 0.98)))
    vlo_m, _ = output_curve_inv(ylo_m, a, ck, wb, wc, br)
    vhi_m, _ = output_curve_inv(yhi_m, a, ck, wb, wc, br)

    # For gain_reversal (2): stay on active branch `br` at least FOLD_MARGIN away from `wb`, keeping y in [0.04, 0.96]
    # Maximum |Delta| so y = wc + wa * d^2 / (1 + 0.5*d^2) stays inside [0.04, 0.96]
    y_edge = torch.where(a > 0, torch.full_like(a, 0.95), torch.full_like(a, 0.05))
    z_max = ((y_edge - wc) / torch.where(a.abs() < 1e-6, torch.ones_like(a), a)).clamp(0.02, 1.8)
    d_max = torch.sqrt(z_max / (1.0 - 0.5 * z_max).clamp_min(1e-6)).clamp(FOLD_MARGIN + 0.02, 0.55)
    vlo_2 = torch.where(br > 0, wb + FOLD_MARGIN + 0.01, (wb - d_max).clamp_min(0.02))
    vhi_2 = torch.where(br > 0, (wb + d_max).clamp_max(0.98), wb - FOLD_MARGIN - 0.01)

    is13 = (ck == CURVE_ASYMMETRIC_EXP) | (ck == CURVE_PH_SIGMOID)
    is2 = ck == CURVE_GAIN_REVERSAL
    vlo = torch.where(is2, vlo_2, torch.where(is13, vlo_m, vlo0))
    vhi = torch.where(is2, vhi_2, torch.where(is13, vhi_m, vhi0))
    return vlo.clamp(-0.25, 1.25), vhi.clamp(-0.25, 1.25)


def reach(
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    dvt: torch.Tensor,
    dd: torch.Tensor,
) -> torch.Tensor:
    """Largest fraction s in [0, 1] along `(dvt, dd)` keeping all valves, targets, and zones inside margins."""
    _, NMV, _, _, _, _ = sizes(p)
    K, mvm = p["K"], p["mvm"]
    kd = (K[:, :, NMV:] * dd[:, None, :]).sum(-1)
    A, bal = _system(p)
    ig = p["integ"][:, :NMV] > 0
    iz = (p["zon"][:, :NMV] > 0) & ig
    rhs_trk = torch.where(ig, -kd[:, :NMV] - p["lam"][:, :NMV] * dvt[:, :NMV], dvt[:, :NMV] - kd[:, :NMV])
    rhs = torch.where(iz, -kd[:, :NMV], rhs_trk)
    du, bad = torch.linalg.solve_ex(A, torch.where(bal, rhs, torch.zeros_like(rhs))[..., None])
    du = du[..., 0] * mvm
    big = torch.full_like(kd[:, :1], 1e9)

    def room(x: torch.Tensor, dx: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
        s_r = torch.where(
            dx > 1e-12,
            (hi - x) / dx.clamp_min(1e-12),
            torch.where(dx < -1e-12, (lo - x) / dx.clamp_max(-1e-12), big),
        )
        return torch.where(on, s_r, big).amin(-1)

    g = p["gam"]
    u_margin = (p["u_margin"][:, None] if "u_margin" in p else torch.full_like(mvm, U_MARGIN)) + 0.01
    u_peak = p["u_peak"] if "u_peak" in p else torch.zeros_like(mvm)
    room_half = ((p["uhi"] - p["ulo"]) * 0.45 - u_margin).clamp_min(0.0)
    eff_m = u_margin + torch.minimum(u_peak, room_half)
    q_lo = valve_flow((p["ulo"] + eff_m).clamp(0.0, 1.0), g, mvm)
    q_hi = valve_flow((p["uhi"] - eff_m).clamp(0.0, 1.0), g, mvm)
    s = room(info["ue"], du, q_lo, q_hi, mvm > 0)

    trk = p["trk"] > 0
    vt, _ = _hinv(tgt, p)
    v = torch.where(trk, vt, info["v"])
    ig_all = p["integ"] > 0
    dv_nonint = (K[:, :, :NMV] * du[:, None, :]).sum(-1) + kd
    dv = torch.where(trk, dvt, torch.where(ig_all, torch.zeros_like(dv_nonint), dv_nonint))
    vlo, vhi = _vbounds(p)
    s = torch.minimum(s, room(v, dv, vlo, vhi, (p["prc"] > 0) & ~(ig_all & (p["zon"] > 0))))
    s = torch.where((bad > 0) | ~torch.isfinite(s), torch.zeros_like(s), s)
    return s.clamp(0.0, 1.0)


# ---------------------------------------------------------------- augmented box QP & optimum
def _row_tol(E: torch.Tensor, x: torch.Tensor, e: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return 1e-13 * ((E.abs() @ x.abs()[..., None])[..., 0] + e.abs() + EQ_SOFT * mu.abs()) + 1e-13


def _box_qp(
    H: torch.Tensor,
    g: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    E: Optional[torch.Tensor] = None,
    e: Optional[torch.Tensor] = None,
    mu0: Optional[torch.Tensor] = None,
):
    """Primal active-set box QP with quasi-definite equality augmentation for integrating rows."""
    dev, n = H.device, H.shape[1]
    eq = E is not None
    eye = torch.eye(n, dtype=H.dtype, device=dev)
    inf = torch.full_like(g, math.inf)

    def first_order(H_, g_, x_, E_=None, mu_=None):
        grad = g_ + (H_ @ x_[..., None])[..., 0]
        size = g_.abs() + (H_.abs() @ x_.abs()[..., None])[..., 0]
        if mu_ is not None:
            grad = grad + (E_.transpose(1, 2) @ mu_[..., None])[..., 0]
            size = size + (E_.abs().transpose(1, 2) @ mu_.abs()[..., None])[..., 0]
        return grad, 1e-13 * size + 1e-13

    x = torch.zeros_like(g) if x0 is None else torch.where(torch.isfinite(x0), x0, torch.zeros_like(g))
    x = torch.minimum(torch.maximum(x, lo), hi)
    mu = rho = None
    if eq:
        soft = EQ_SOFT * torch.eye(E.shape[1], dtype=H.dtype, device=dev)
        c_res = (E @ x[..., None])[..., 0] - e
        mu = c_res / EQ_SOFT if mu0 is None else mu0
        rho = c_res - EQ_SOFT * mu
    grad, tg = first_order(H, g, x, E, mu)
    wl, wh = (x <= lo) & (grad > 0), (x >= hi) & (grad < 0)
    live = torch.ones(g.shape[0], dtype=torch.bool, device=dev)
    for _ in range(6 * n + 20):
        i = live.nonzero().flatten()
        if i.numel() == 0:
            break
        Hi, gi, xi, loi, hii, wli, whi = H[i], g[i], x[i], lo[i], hi[i], wl[i], wh[i]
        Ei, mui, rhoi = (E[i], mu[i], rho[i]) if eq else (None, None, None)
        grad, _ = first_order(Hi, gi, xi, Ei, mui)
        free = ~(wli | whi)
        A = torch.where(free[:, :, None] & free[:, None, :], Hi, eye * (~free)[:, :, None].to(H.dtype))
        rhs = torch.where(free, -grad, torch.zeros_like(grad))
        if eq:
            Ef = Ei * free[:, None, :]
            A = torch.cat(
                (torch.cat((A, Ef.transpose(1, 2)), 2), torch.cat((Ef, -soft.expand(i.numel(), -1, -1)), 2)),
                1,
            )
            rhs = torch.cat((rhs, -rhoi), 1)
        sol, bad = torch.linalg.solve_ex(A, rhs[..., None])
        good = (bad == 0) & torch.isfinite(sol[..., 0]).all(-1)
        step = torch.where(good[:, None] & free, sol[:, :n, 0], torch.zeros_like(grad))
        room = torch.where(step > 0, (hii - xi) / step, torch.where(step < 0, (loi - xi) / step, inf[i]))
        alpha, jb = room.min(1)
        hit = alpha < 1
        alpha = alpha.clamp(0.0, 1.0)[:, None]
        at = torch.nn.functional.one_hot(jb, n).bool() & hit[:, None]
        up_dir = torch.gather(step, 1, jb[:, None]) > 0
        xi = torch.where(at, torch.where(up_dir, hii, loi), torch.minimum(torch.maximum(xi + alpha * step, loi), hii))
        wli, whi = wli | (at & ~up_dir), whi | (at & up_dir)
        if eq:
            dmu = torch.where(good[:, None], sol[:, n:, 0], torch.zeros_like(mui))
            mui = mui + alpha * dmu
            rhoi = rhoi + alpha * ((Ef @ step[..., None])[..., 0] - EQ_SOFT * dmu)
        grad, tg = first_order(Hi, gi, xi, Ei, mui)
        out_lo, out_hi = wli & (grad < -tg) & ~hit[:, None], whi & (grad > tg) & ~hit[:, None]
        wli, whi = wli & ~out_lo, whi & ~out_hi
        x, wl, wh = x.index_copy(0, i, xi), wl.index_copy(0, i, wli), wh.index_copy(0, i, whi)
        rough = ((grad.abs() > tg) & ~(wli | whi)).any(-1)
        if eq:
            mu, rho = mu.index_copy(0, i, mui), rho.index_copy(0, i, rhoi)
            rough = rough | (rhoi.abs() > _row_tol(Ei, xi, e[i], mui)).any(-1)
        live = live.index_copy(0, i, hit | out_lo.any(-1) | out_hi.any(-1) | rough)
    grad, tg = first_order(H, g, x, E, mu)
    at_lo, at_hi = x <= lo, x >= hi
    ok = (
        ~live
        & torch.isfinite(x).all(-1)
        & (lo <= hi).all(-1)
        & ((grad.abs() <= tg) | (at_lo & (grad >= -tg)) | (at_hi & (grad <= tg))).all(-1)
    )
    if eq:
        return x, ok & (rho.abs() <= _row_tol(E, x, e, mu)).all(-1), mu
    return x, ok


def steady_weight(p: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return p["cvw"] * torch.where(p["rst"] > 0, REST_EPS, 1.0)


def levels(p: Mapping[str, torch.Tensor], vt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Equality constraints E q = e covering ALL integrating rows (tracked AND integrable zone)."""
    _, NMV, _, _, _, _ = sizes(p)
    bal = _balance_mask(p)
    is_lev = (p["integ"][:, :NMV] > 0) & bal
    v_lev = torch.where(p["trk"][:, :NMV] > 0, vt[:, :NMV], p["vc"][:, :NMV])
    v_full = torch.cat((v_lev, vt[:, NMV:]), dim=1)
    dh = _hprime(v_full, p)[:, :NMV]
    rate = (100.0 / (p["tint"][:, :NMV] * p["bandf"][:, :NMV])) * dh * is_lev.to(F)
    dss = (p["K"][:, :NMV, NMV:] * p["dlev"][:, None, :]).sum(-1) + p["bias"][:, :NMV]
    return rate[:, :, None] * p["K"][:, :NMV, :NMV], -rate * (dss + (p["lam"][:, :NMV] * (v_lev - p["vc"][:, :NMV]))), rate


def optimum(
    p: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    iters: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Constrained steady-state optimum (Gauss-Newton + equality-augmented box QP).

    Equality rows `E q = e` enforce exact zero drift on ALL integrating rows (`trk & integ` and `zon & integ`).
    """
    _, NMV, _, _, _, _ = sizes(p)
    mvm, g = p["mvm"], p["gam"]
    Km = p["K"][:, :, :NMV]
    dss = (p["K"][:, :, NMV:] * p["dlev"][:, None, :]).sum(-1) + p["bias"]
    trk, ig, zon = p["trk"], p["integ"] > 0, p["zon"]
    band, sw = p["bandf"], torch.sqrt(steady_weight(p))
    vt, _ = _hinv(tgt, p)
    lo = valve_flow(p["ulo"], g, mvm)
    hi = valve_flow(p["uhi"], g, mvm)
    E, e, _ = levels(p, vt)
    ridge = torch.diag_embed(1.0 - mvm) + 1e-12 * torch.eye(NMV, dtype=F, device=tgt.device)
    sz, zero = math.sqrt(10.0), torch.zeros_like(tgt)

    def parts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fl = (Km * x[:, None, :]).sum(-1) + dss
        y = _h(fl, p)
        slope = _hprime(fl, p)
        over = torch.where(y > p["hi"], y - p["hi"], torch.where(y < p["lo"], y - p["lo"], zero)) * zon * (~ig).to(F)
        r = torch.where(ig, zero, sw * (y - tgt) / band) * trk + sz * over / band
        J = (torch.where(ig, zero, sw * slope / band) * trk + sz * slope / band * (over != 0))[:, :, None] * Km
        return r, J

    x0_s, _, _ = solve_steady(p, tgt)
    x = torch.minimum(torch.maximum(torch.where(torch.isfinite(x0_s), x0_s, 0.5 * (lo + hi)), lo), hi)
    found, mu = torch.ones(tgt.shape[0], dtype=torch.bool, device=tgt.device), None
    for _ in range(iters):
        r, J = parts(x)
        H = J.transpose(1, 2) @ J + ridge
        gq = (J.transpose(1, 2) @ (r - (J @ x[..., None])[..., 0])[..., None])[..., 0]
        x_new, found, mu = _box_qp(H, gq, lo, hi, x, E, e, mu)
        if bool(((x_new - x).abs().amax(-1) < 1e-9).all()):
            x = x_new
            break
        x = x_new

    r, J = parts(x)
    grad = (J.transpose(1, 2) @ r[..., None])[..., 0] + (E.transpose(1, 2) @ mu[..., None])[..., 0]
    tol = (
        1e-6 * ((J.abs() * r.abs()[:, :, None]).sum(1) + (E.abs() * mu.abs()[:, :, None]).sum(1))
        + 1e-9
        + 1e-11 * ((J.transpose(1, 2) @ J).abs() @ x.abs()[..., None])[..., 0]
    )
    at_lo = (x <= lo + 1e-12) & (mvm > 0)
    at_hi = (x >= hi - 1e-12) & (mvm > 0)
    kkt = (
        ((grad.abs() <= tol) | at_lo | at_hi)
        & (~at_lo | (grad >= -tol))
        & (~at_hi | (grad <= tol))
        | (mvm == 0)
        | (hi <= lo)
    ).all(-1)
    sat_lim = ((x <= lo + 1e-7) | (x >= hi - 1e-7)) & (mvm > 0)
    bal_ok = (((E @ x[..., None])[..., 0] - e).abs() <= 0.02).all(-1)
    v_lin = (Km * x[:, None, :]).sum(-1) + dss
    v_int = torch.where(trk > 0, vt, p["vc"])
    v = torch.where(ig, v_int, v_lin)
    return x, v, _h(v, p), sat_lim, found & kkt & bal_ok & torch.isfinite(x).all(-1)


def unremovable(p: Mapping[str, torch.Tensor], info: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Disturbance sensitivity remaining at a constrained steady point with saturated valves fixed."""
    NCV, NMV, _, _, NDQ, _ = sizes(p)
    if NDQ == 0:
        return torch.zeros(p["mvm"].shape[0], NCV, 0, dtype=F, device=p["mvm"].device)
    mvm = p["mvm"] > 0
    un = info["un"]
    sat = ((un <= p["ulo"] + 1e-9) | (un >= p["uhi"] - 1e-9)) & mvm
    free = (mvm & ~sat).to(F)
    ig = p["integ"] > 0
    zact = ((info["y"] > p["hi"]) | (info["y"] < p["lo"])) & (p["zon"] > 0) & ~ig
    per = torch.where(zact, torch.full_like(info["y"], math.sqrt(10.0)), torch.sqrt(steady_weight(p)).clamp_min(1e-9))
    w = per * _hprime(info["v"], p) / p["bandf"] * (p["trk"] * (~ig).to(F) + zact.to(F))
    J = w[:, :, None] * p["K"][:, :, :NMV] * free[:, None, :]
    Jd = w[:, :, None] * p["K"][:, :, NMV:] * p["dact"][:, None, :]
    E, _, rate = levels(p, info["v"])
    E_f = E * free[:, None, :]
    Ed = rate[:, :, None] * p["K"][:, :NMV, NMV:] * p["dact"][:, None, :]
    H = J.transpose(1, 2) @ J + torch.diag_embed(1.0 - free)
    H = H + 1e-12 * torch.diag_embed(H.diagonal(dim1=1, dim2=2))
    soft = EQ_SOFT * torch.eye(NMV, dtype=F, device=H.device).expand(H.shape[0], -1, -1)
    A = torch.cat((torch.cat((H, E_f.transpose(1, 2)), 2), torch.cat((E_f, -soft), 2)), 1)
    X, bad = torch.linalg.solve_ex(A, torch.cat((J.transpose(1, 2) @ Jd, Ed), 1))
    X = X[:, :NMV]
    R = (Jd - J @ X) / per[:, :, None]
    R = torch.cat((torch.where(rate[:, :, None] > 0, Ed - E_f @ X, R[:, :NMV]), R[:, NMV:]), 1)
    on = (bad == 0) & (sat.any(-1) | zact.any(-1))
    return torch.where(on[:, None, None] & torch.isfinite(R), R, torch.zeros_like(R))


def constrained(p: Mapping[str, torch.Tensor], tgt: torch.Tensor) -> torch.Tensor:
    return ((p["rtgt"] - tgt).abs() * p["trk"]).amax(-1) > 1e-9


def check_constrained_or_parked(
    p: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    *,
    allow_small_give: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Verify a constrained or boundary-parked steady optimum."""
    ue, v, y, sat, ok = optimum(p, tgt)
    un = valve_flow_inv(ue.clamp_min(0.0), p["gam"]) * p["mvm"]
    trk, zon = p["trk"] > 0, p["zon"] > 0
    inside = torch.minimum(y - p["lo"], p["hi"] - y) / p["bandf"]
    near = zon & (inside < ZONE_MARGIN)
    ok = ok & (sat.any(-1) | near.any(-1))
    ok = ok & ((inside >= -ZONE_GIVE) | ~zon).all(-1)
    rst = p["rst"] > 0
    t_lo = torch.where(rst, torch.zeros_like(tgt), torch.full_like(tgt, 0.03))
    t_hi = torch.where(rst, torch.ones_like(tgt), torch.full_like(tgt, 0.97))
    ok = ok & (((tgt >= t_lo - ON) & (tgt <= t_hi + ON)) | ~trk).all(-1)
    ok = ok & (((v > -0.3) & (v < 1.3)) | (p["prc"] == 0)).all(-1)

    off = (y - tgt).abs() / p["sband"] * p["trk"]
    give = off.amax(-1)
    min_give = 0.0 if allow_small_give else GIVE[0]
    ok = ok & ((give >= min_give) | held(p).any(-1) | sat.any(-1))
    ok = ok & (((off * (1.0 - p["rst"])).amax(-1) <= GIVE[1]) if ("unit" in p or allow_small_give) else (give <= GIVE[1]))

    G, both = scaled_gains(p, un, v)
    G = torch.where(torch.isfinite(G), G, torch.zeros_like(G))
    ok = ok & (torch.linalg.svdvals(G)[:, -1] >= SIGMA_MIN) & ((G.abs() * both).amax((1, 2)) <= GAIN_MAX)
    fs_e = _fs_eff(p, un)
    ok = ok & ((G.abs() * both * fs_e[:, None, :]).amax((1, 2)) <= STICK_MAX + ON)

    info = dict(ue=ue, un=un, v=v, y=y, G=G)
    unrem = unremovable(p, info)
    drift = (
        (unrem.abs() * (p["integ"] > 0)[:, :, None]).amax((1, 2))
        if unrem.shape[-1] > 0
        else torch.zeros(p["mvm"].shape[0], dtype=F, device=p["mvm"].device)
    )
    ok = ok & (drift <= LEVEL_DRIFT)
    zal = torch.where(near, (-inside).clamp_min(0.0) + 1.0, torch.zeros_like(y))
    return ok, info, torch.where(trk, y, tgt), zal


def check_operating_point(
    p: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    kind: Literal["auto", "interior", "constrained", "parked"] = "auto",
) -> torch.Tensor:
    """Unified physical operability & margin gate used by ALL families, validation slices, and audits."""
    if kind == "interior":
        ok, _ = operable_interior(p, tgt)
        return ok & (p["zal"] == 0).all(-1)
    if kind in ("constrained", "parked"):
        okc, _, rt, zal = check_constrained_or_parked(p, tgt, allow_small_give=(kind == "parked"))
        okc = okc & (((rt - p["rtgt"]).abs() / p["bandf"] * p["trk"]).amax(-1) < 1e-5) & ((zal - p["zal"]).abs().amax(-1) < 1e-5)
        return okc

    # 'auto': either interior operable OR verified constrained/parked with matching published rtgt/zal
    ok_int, _ = operable_interior(p, tgt)
    is_con = constrained(p, tgt) | (p["zal"] > 0).any(-1)
    # Also check boundary-parked points where a valve sits within 1e-6 of ulo/uhi even if rtgt == tgt (e.g. resting push)
    ue_s, _, _ = solve_steady(p, tgt)
    un_s = valve_flow_inv(ue_s.clamp_min(0.0), p["gam"]) * p["mvm"]
    u_m = p["u_margin"][:, None] if "u_margin" in p else torch.full_like(un_s, U_MARGIN)
    at_bound = ((p["mvm"] > 0) & ((un_s < p["ulo"] + u_m - 1e-6) | (un_s > p["uhi"] - u_m + 1e-6))).any(-1)
    need_con = is_con | (~ok_int & at_bound)
    if not bool(need_con.any()):
        return ok_int & (p["zal"] == 0).all(-1)
    okc, _, rt, zal = check_constrained_or_parked(p, tgt, allow_small_give=True)
    okc = okc & (((rt - p["rtgt"]).abs() / p["bandf"] * p["trk"]).amax(-1) < 1e-5) & ((zal - p["zal"]).abs().amax(-1) < 1e-5)
    return torch.where(need_con, okc, ok_int & (p["zal"] == 0).all(-1))


def check_ramp_path(
    p0: Mapping[str, torch.Tensor],
    tgt0: torch.Tensor,
    p1: Mapping[str, torch.Tensor],
    tgt1: torch.Tensor,
    tgt_ramp: torch.Tensor,
    *,
    max_slew_frac: float = 0.65,
) -> torch.Tensor:
    """Verify continuous interior operability & slew reachability along a grade-transition ramp at w in {0.25, 0.5, 0.75, 1.0}."""
    ok0, inf0 = operable_interior(p0, tgt0)
    ok = ok0.clone()
    prev_un = inf0["un"]
    tr = tgt_ramp.to(F).clamp_min(1.0)[:, None]
    slew = p0["slew"]
    mvm = p0["mvm"] > 0
    for w in (0.25, 0.50, 0.75, 1.00):
        pw = dict(p0)
        for q in SEG_FIELDS:
            if q in p0 and q in p1:
                pw[q] = p0[q] + w * (p1[q] - p0[q])
        tw = tgt0 + w * (tgt1 - tgt0)
        ok_w, inf_w = operable_interior(pw, tw)
        du = (inf_w["un"] - prev_un).abs()
        slew_ratio = torch.where(mvm, du / (0.25 * tr * slew.clamp_min(1e-9)), torch.zeros_like(du)).amax(-1)
        ok = ok & ok_w & (slew_ratio <= max_slew_frac + ON)
        prev_un = inf_w["un"]
    return ok


# ---------------------------------------------------------------- priority, conserving stock chains & integrable zones
def draw_priority(r: Rng, trk: torch.Tensor, rst: torch.Tensor, prob: float = 0.5, ratio: float = 3.0) -> torch.Tensor:
    NCV = trk.shape[1]
    m = trk.shape[0]
    cv = trk * (1.0 - rst)
    lw = (2.0 * r.u(m, NCV) - 1.0) * math.log(ratio) * cv
    lw = (lw - lw.sum(1, keepdim=True) / cv.sum(1, keepdim=True).clamp_min(1.0)) * cv
    w = torch.where(r.bern(prob, m)[:, None], lw.exp(), torch.ones_like(lw))
    return torch.where(rst > 0, torch.ones_like(w), w) * trk


def _stock_chains(
    r: Rng,
    m: int,
    on: torch.Tensor,
    dims: tuple[int, int, int, int],
    K: torch.Tensor,
    p1r: torch.Tensor,
    p1i: torch.Tensor,
    p2r: torch.Tensor,
    p2i: torch.Tensor,
    beta: torch.Tensor,
    first: torch.Tensor,
    dead: torch.Tensor,
    integ: torch.Tensor,
    tint: torch.Tensor,
    lam: torch.Tensor,
    nlag: torch.Tensor,
    wa: torch.Tensor,
    bandf: torch.Tensor,
    mvm: torch.Tensor,
    spr: torch.Tensor,
    nd: torch.Tensor,
    nq: torch.Tensor,
    inv: torch.Tensor,
    coldead: torch.Tensor,
    max_vessels: int = STOCK_MAX_SMALL,
):
    """Build 1..max_vessels mass-conserving inventory vessel chain(s) across all plant sizes."""
    NCV, NMV, ND, NQ, NDQ, NU = sizes_of(dims)
    dev, U, LU = r.dev, r.u, r.logu
    rows = torch.arange(m, device=dev)
    cand = (mvm > 0) & ~spr
    max_v = min(max_vessels, NMV)
    L_lo = 2 if (max_v >= 6 and NMV >= 10) else 1
    L = torch.minimum(r.randint(L_lo, max_v, m), cand.sum(1)).clamp_min(0)
    rank = torch.argsort(torch.argsort(U(m, NMV) + 10.0 * (~cand).to(F), -1), -1)
    hand = cand & (rank < L[:, None]) & on[:, None]
    against = r.bern(STOCK_AGAINST, m)
    cap = 10.0 ** U(m, NMV, lo=-STOCK_CAP, hi=STOCK_CAP)
    taus = LU(m, NU, lo=REST_TAU[0], hi=REST_TAU[1])
    measured = r.bern(STOCK_MEASURED, m) & (nd > 0)
    f = torch.where(
        measured,
        torch.full_like(nd, NMV),
        torch.where(nq > 0, torch.full_like(nd, NMV + ND), torch.full_like(nd, -1)),
    )
    gf = U(m, lo=STOCK_FEED[0], hi=STOCK_FEED[1])
    rec = r.bern(STOCK_REC, m) & (L > 1)
    x_rec = r.one_of((mvm > 0) & ~hand)
    xs = U(m, lo=0.3, hi=1.0)
    side = r.bern(STOCK_SIDE, m, NCV)
    wide, wband = r.bern(STOCK_WIDE, m, NCV), U(m, NCV, lo=STOCK_BAND[0], hi=STOCK_BAND[1])
    fill = LU(m, NCV, lo=STOCK_FILL[0], hi=STOCK_FILL[1])
    own = torch.ones(m, NCV, dtype=F, device=dev)
    js = [((rank == k) & hand).to(F).argmax(1) for k in range(max_v)]
    rs = [inv[rows, j] for j in js]
    has = [on & (L > k) for k in range(max_v)]
    Kn = torch.zeros_like(K)
    lev = torch.zeros(m, NCV, dtype=torch.bool, device=dev)
    sg = torch.where(against, 1.0, -1.0).to(F)

    def add(row: torch.Tensor, col: torch.Tensor, v: torch.Tensor, ok_m: torch.Tensor) -> None:
        Kn[rows, row, col] = Kn[rows, row, col] + torch.where(ok_m, v, torch.zeros_like(v))

    for k in range(max_v):
        a = K[rows, rs[k], js[k]].abs().clamp_min(0.1)
        lev[rows, rs[k]] = lev[rows, rs[k]] | has[k]
        own[rows, rs[k]] = torch.where(has[k], a, own[rows, rs[k]])
        add(rs[k], js[k], sg * a, has[k])
        for kn, ok_dir in ((k + 1, ~against), (k - 1, against)):
            if 0 <= kn < max_v:
                # Split into sub-chains every 4 vessels on large plants for realistic multi-unit chains
                same_sub = (k // 4) == (kn // 4)
                if same_sub:
                    add(rs[kn], js[k], -sg * a * cap[rows, js[k]], has[k] & has[kn] & ok_dir)

    last_idx = (L - 1).clamp_min(0)
    last = torch.stack(rs, 1)[rows, last_idx]
    ends = torch.where(against, last, rs[0])
    if NDQ > 0:
        add(ends, f.clamp_min(0), -sg * gf, on & (f >= 0))
    xj = x_rec.to(F).argmax(1)
    okx = on & rec & x_rec.any(1)
    b_rec = K[rows, last, xj].abs().clamp_min(0.1) * xs
    add(last, xj, -b_rec, okx)
    add(rs[0], xj, b_rec * cap[rows, xj], okx)

    if NDQ > 0:
        q_mask = (torch.arange(NU, device=dev)[None] >= NMV + ND) & (torch.arange(NU, device=dev)[None] != f[:, None])
        Kn = torch.where(q_mask[:, None, :] & side[:, :, None], K, Kn)

    l3, o1 = lev[:, :, None], on[:, None]
    K = torch.where(l3, Kn, K)
    p1r = torch.where(l3, (-1.0 / taus)[:, None, :], p1r)
    p2r = torch.where(l3, (-2.0 / taus)[:, None, :], p2r)
    p1i = torch.where(l3, torch.zeros_like(p1i), p1i)
    p2i = torch.where(l3, torch.zeros_like(p2i), p2i)
    beta = torch.where(l3, torch.zeros_like(beta), beta)
    first = torch.where(l3, torch.ones_like(first), first)
    dead = torch.where(l3, coldead[:, None, :] * (K != 0), dead)
    integ = torch.where(o1, lev.to(F), integ)
    tint = torch.where(lev, own * fill, tint)
    lam = torch.where(lev, torch.zeros_like(lam), lam)
    nlag = torch.where(lev, torch.zeros_like(nlag), nlag)
    wa = torch.where(lev, torch.zeros_like(wa), wa)
    bandf = torch.where(lev & wide, wband, bandf)
    return K, p1r, p1i, p2r, p2i, beta, first, dead, integ, tint, lam, nlag, wa, bandf, lev.to(F)


# ---------------------------------------------------------------- roots & single-family plant generator
def draw_roots(
    r: Rng,
    m: int,
    dims: tuple[int, int, int, int],
    *,
    family: str = "standard_v2",
    stock_p: Optional[float] = None,
    iz_p: Optional[float] = None,
    shape: Optional[dict[str, Any]] = None,
    logical_dims: Optional[tuple[int, int, int, int]] = None,
) -> dict[str, torch.Tensor]:
    """Draw coherent physical roots for `m` episodes of `family`."""
    NCV, NMV, ND, NQ, NDQ, NU = sizes_of(dims)
    nd_max = ND if logical_dims is None else min(ND, max(0, int(logical_dims[2])))
    nq_max = NQ if logical_dims is None else min(NQ, max(0, int(logical_dims[3])))
    dev = r.dev
    small = (NCV, NMV) == (12, 5) or NMV <= 5
    if small:
        nm_probs = NM_P[:NMV] if NMV <= len(NM_P) else tuple(1.0 for _ in range(NMV))
        nm = (r.cat(m, nm_probs) + 1).clamp(1, NMV)
        nd = r.randint(0, nd_max, m) if nd_max > 0 else torch.zeros(m, dtype=torch.long, device=dev)
        nq = r.randint(0, nq_max, m) if nq_max > 0 else torch.zeros(m, dtype=torch.long, device=dev)
        nz_avail = (NCV - nm - nd).clamp_min(0)
        nz = torch.minimum(r.cat(m, NZ_P), nz_avail)
        nr = torch.where(r.bern(FAT_P, m) & (nm > 1), torch.minimum(r.cat(m, NR_P) + 1, nm - 1), torch.zeros_like(nm))
    else:
        nm = r.randint(NMV // 2 + 1, NMV, m)
        nd = r.randint(0, nd_max, m) if nd_max > 0 else torch.zeros(m, dtype=torch.long, device=dev)
        nq = r.randint(0, nq_max, m) if nq_max > 0 else torch.zeros(m, dtype=torch.long, device=dev)
        nz_avail = (NCV - nm - nd - 1).clamp(min=0, max=nzmax(dims))
        nz = torch.minimum((r.u(m, lo=ZONE_PER[0], hi=ZONE_PER[1]) * nm.to(F)).round().long(), nz_avail)
        nr = torch.where(
            r.bern(ECON_P, m),
            torch.minimum((r.u(m, lo=ECON_SHARE[0], hi=ECON_SHARE[1]) * nm.to(F)).ceil().long(), nm - 1),
            torch.zeros_like(nm),
        )
        hs = torch.where(r.bern(THIN_P, m), r.u(m, lo=THIN_SHARE[0], hi=THIN_SHARE[1]), torch.zeros(m, dtype=F, device=dev))

    # Family-specific root shaping (strictly respecting logical nd_max/nq_max bounds; #528)
    if family == "periodic_disturbance" and (nd_max + nq_max) >= 2:
        # Enforce nd + nq >= 2 when logical dimensions permit
        need_d = (nd + nq) < 2
        if nd_max > 0:
            nd = torch.where(need_d & (nd == 0), torch.ones_like(nd), nd).clamp(0, nd_max)
        if nq_max > 0:
            nq = torch.where((nd + nq) < 2, torch.full_like(nq, min(nq_max, 2)) - nd.clamp_max(min(nq_max, 2) - 1), nq).clamp(0, nq_max)
        nz = torch.minimum(nz, (NCV - nm - nd).clamp_min(0))
    elif family == "boundary_park":
        # 3 submodes: 0=one-sided zone + econ push (40%), 1=unreachable setpoint/load (35%), 2=multi-valve active (25%)
        bp_sub = r.cat(m, (0.40, 0.35, 0.25))
        if NMV >= 2:
            nm = torch.where((bp_sub != 1) & (nm < 2), torch.full_like(nm, 2), nm)
            nr = torch.where(bp_sub == 0, torch.maximum(nr, torch.ones_like(nr)).clamp_max(nm - 1), nr)
            # Ensure at least one zone CV for submode 0 when room exists
            room_z = (NCV - nm - nd).clamp_min(0)
            nz = torch.where((bp_sub == 0) & (nz < 1) & (room_z >= 1), torch.ones_like(nz), torch.minimum(nz, room_z))
    elif family == "turndown":
        nr = torch.zeros_like(nr)
    elif family == "step_load_shock":
        nr = torch.zeros_like(nr)
        nz = torch.zeros_like(nz)
        if nq_max > 0:
            nq = torch.maximum(nq, torch.ones_like(nq)).clamp(1, nq_max)

    T = r.logu(m, lo=T_RANGE[0], hi=T_RANGE[1])
    cls = r.cat(m, (0.40, 0.40, 0.20))
    rth = torch.where(
        cls == 0,
        r.logu(m, lo=RTH[0][0], hi=RTH[0][1]),
        torch.where(cls == 1, r.logu(m, lo=RTH[1][0], hi=RTH[1][1]), r.logu(m, lo=RTH[2][0], hi=RTH[2][1])),
    )
    arch = r.cat(m, ARCH_P)
    linear = r.bern(0.30, m)
    rich = r.bern(0.60, m)
    geo = torch.where(r.bern(GEO_P, m), r.logu(m, lo=GEO[0], hi=GEO[1]), torch.zeros(m, dtype=F, device=dev))
    dt = torch.tensor(DTS, dtype=F, device=dev)[r.cat(m, (1.0,) * len(DTS))]
    store = torch.where(r.bern(STORE_P, m), r.logu(m, lo=STORE_T[0], hi=STORE_T[1]), torch.zeros(m, dtype=F, device=dev))
    T = torch.where(store > 0, r.logu(m, lo=STORE_FAST[0], hi=STORE_FAST[1]), T)

    if family == "strong_nonlinear":
        linear = torch.zeros(m, dtype=torch.bool, device=dev)
        nr = torch.zeros_like(nr)
    elif family == "long_delay_rhp":
        T = r.logu(m, lo=4.0, hi=32.0)
        cls = torch.full((m,), 2, dtype=torch.long, device=dev)
        rich = torch.ones(m, dtype=torch.bool, device=dev)
        store = torch.zeros(m, dtype=F, device=dev)
    elif family == "grade_transition":
        T = r.logu(m, lo=4.0, hi=35.0)
        nr = torch.zeros_like(nr)
        store = torch.zeros(m, dtype=F, device=dev)
    elif family == "turndown":
        linear = torch.zeros(m, dtype=torch.bool, device=dev)
        T = r.logu(m, lo=3.0, hi=35.0)

    sp_eff = (STOCK_P_DEFAULT if family == "standard_v2" else (0.35 if family == "long_delay_rhp" else 0.15)) if stock_p is None else float(stock_p)
    if family in ("grade_transition", "strong_nonlinear", "boundary_park", "step_load_shock"):
        sp_eff = 0.0 if stock_p is None else float(stock_p)
    stock_on = r.bern(sp_eff, m)
    iz_eff = (IZ_P_DEFAULT if family == "standard_v2" else 0.0) if iz_p is None else float(iz_p)
    iz_on = r.bern(iz_eff, m) & (nm >= 2)

    ro: dict[str, torch.Tensor] = dict(
        nm=nm,
        nd=nd,
        nq=nq,
        nz=nz,
        nr=nr,
        T=T,
        cls=cls,
        rth=rth,
        arch=arch,
        linear=linear,
        rich=rich,
        geo=geo,
        dt=dt,
        store=store,
        stock=stock_on,
        iz_on=iz_on,
    )
    if not small:
        ro["hs"] = hs
    if family == "boundary_park":
        ro["bp_sub"] = bp_sub
    if shape:
        for q, v in shape.items():
            if q == "stock":
                ro["stock"] = r.bern(float(v), m)
            elif q == "iz_p":
                ro["iz_on"] = r.bern(float(v), m) & (ro["nm"] >= 2)
            elif q in ro and isinstance(v, (tuple, list)):
                lo_v, hi_v = v
                ro[q] = lo_v + (ro[q] - lo_v) % (hi_v - lo_v + 1) if ro[q].dtype == torch.long else ro[q].clamp(lo_v, hi_v)
        ro["nd"] = ro["nd"].clamp(0, nd_max)
        ro["nq"] = ro["nq"].clamp(0, nq_max)
        ro["nr"] = torch.minimum(ro["nr"], (ro["nm"] - 1).clamp_min(0))
        ro["nz"] = torch.minimum(ro["nz"], (NCV - ro["nm"] - ro["nd"]).clamp_min(0))
    return ro


def draw_plant(
    r: Rng,
    m: int,
    roots: Optional[dict[str, torch.Tensor]] = None,
    dims: tuple[int, int, int, int] = (12, 5, 2, 2),
    *,
    family: str = "standard_v2",
    stock_p: Optional[float] = None,
    iz_p: Optional[float] = None,
    shape: Optional[dict[str, Any]] = None,
    family_opts: Optional[dict[str, Any]] = None,
    logical_dims: Optional[tuple[int, int, int, int]] = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
    """Generate `m` plants at commissioning for `family`."""
    NCV, NMV, ND, NQ, NDQ, NU = sizes_of(dims)
    dev, U, LU = r.dev, r.u, r.logu
    opts = family_opts or {}
    ar = torch.arange(NCV, device=dev)
    am = torch.arange(NMV, device=dev)
    au = torch.arange(NU, device=dev)
    ro = (
        draw_roots(r, m, dims, family=family, stock_p=stock_p, iz_p=iz_p, shape=shape, logical_dims=logical_dims)
        if roots is None
        else roots
    )

    nm, nd, nq, nz, nr = ro["nm"], ro["nd"], ro["nq"], ro["nz"], ro["nr"]
    if (opts.get("ff_timing") or opts.get("sparse_header")) and ND > 0 and NCV >= 2:
        if opts.get("sparse_header") and NMV >= 2 and NCV >= 3:
            nm = nm.clamp_min(2).clamp_max(min(NMV, NCV - 1))
        else:
            nm = nm.clamp_max(max(1, NCV - 1))
        nd = torch.minimum(nd.clamp_min(1), (NCV - nm).clamp_min(0))
        nz = torch.minimum(nz, (NCV - nm - nd).clamp_min(0))
        nr = torch.minimum(nr, (nm - 1).clamp_min(0))
    if opts.get("sparse_header") and NMV >= 2:
        nr = torch.zeros_like(nr)
    T, rth, arch, linear, rich, geo, store = ro["T"], ro["rth"], ro["arch"], ro["linear"], ro["rich"], ro["geo"], ro["store"]

    trk = (ar[None] < nm[:, None]).to(F)
    zon = ((ar[None] >= nm[:, None]) & (ar[None] < (nm + nz)[:, None])).to(F)
    dvr = ((ar[None] >= (nm + nz)[:, None]) & (ar[None] < (nm + nz + nd)[:, None])).to(F)
    prc = trk + zon
    mvm = (am[None] < nm[:, None]).to(F)
    spr = (torch.argsort(torch.argsort(U(m, NMV) + 10.0 * (1.0 - mvm), -1), -1) < nr[:, None]) & (mvm > 0)
    rs0 = torch.cat((spr, torch.zeros(m, NCV - NMV, dtype=torch.bool, device=dev)), 1)
    dact = (
        torch.cat(
            (torch.arange(ND, device=dev)[None] < nd[:, None], torch.arange(NQ, device=dev)[None] < nq[:, None]),
            1,
        ).to(F)
        if NDQ > 0
        else torch.zeros(m, 0, dtype=F, device=dev)
    )
    uact = torch.cat((mvm, dact), 1)
    dvsel = (ar[None] - (nm + nz)[:, None]).clamp(0, max(ND - 1, 0))

    # ---- steady gains K
    mag = 10.0 ** U(m, NCV, NMV, lo=-0.65, hi=0.50)
    sgn = r.sign(m, NCV, NMV)
    eye = (ar[:, None] == am[None]).to(F)[None]
    low = (ar[:, None] > am[None]).to(F)[None]
    a3 = arch[:, None, None]
    V = lambda lo, hi: U(m, NCV, NMV, lo=lo, hi=hi)  # noqa: E731
    multi = NMV > 5
    if multi:
        ab = torch.arange(NMV, device=dev)
        blk = ((r.cat(m, NM_P, NMV) + 1).cumsum(1)[:, None, :] <= am[None, :, None]).sum(-1)
        nb = torch.gather(blk, 1, (nm - 1)[:, None]) + 1
        anyb = lambda k_: torch.minimum((U(m, k_) * nb.to(F)).floor().long(), nb - 1)  # noqa: E731
        rb = torch.where(ar[None] < nm[:, None], torch.cat((blk, blk.new_zeros(m, NCV - NMV)), 1), anyb(NCV))
        feed = (torch.arange(NDQ, device=dev) == 0) | (torch.arange(NDQ, device=dev) == ND)
        cb = (
            torch.cat((blk, torch.where(feed[None], torch.zeros_like(nb), anyb(NDQ))), 1)
            if NDQ > 0
            else blk
        )
        a3 = torch.gather(r.cat(m, ARCH_P, NMV), 1, blk)[:, None, :]
        gap_u = ab[:, None] - ab[None]
        fade = DOWN_FADE ** (gap_u.clamp_min(1) - 1).to(F)
        pu = U(m, NMV, NMV)
        feels = torch.where(gap_u > 0, pu < DOWN_P * fade, (gap_u < 0) & (pu < BACK_P)).to(F)
        reach_ = feels * U(m, NMV, NMV, lo=DOWN_GAIN[0], hi=DOWN_GAIN[1]) * fade
        byunit = lambda t_, rbi: torch.gather(t_.flatten(1), 1, (rbi[:, :, None] * NMV + cb[:, None, :]).flatten(1)).view(m, NCV, NU)  # noqa: E731
        dist = rb[:, :, None] - cb[:, None, :]
        same = dist == 0
        fdir = [r.sign(m, NCV) * (10.0 ** U(m, NCV, lo=-0.65, hi=0.5)) for _ in range(2)]
        smv = [U(m, NMV, lo=-1.0, hi=1.0) for _ in range(2)]
        cross = torch.where(
            dist[:, :, :NMV] > 0,
            (fdir[0][:, :, None] * smv[0][:, None, :] + fdir[1][:, :, None] * smv[1][:, None, :]) * byunit(reach_, rb)[:, :, :NMV],
            r.sign(m, NCV, NMV) * (10.0 ** V(-0.65, 0.5)) * V(*BACK_GAIN) * r.bern(0.5, m, NCV, NMV).to(F) * byunit(feels, rb)[:, :, :NMV],
        )

    off = torch.where(
        a3 == DEC,
        V(0.0, 0.30),
        torch.where(
            a3 == SER,
            low * V(0.30, 1.20) + (1.0 - low) * V(0.0, 0.15),
            torch.where(a3 == SPA, r.bern(0.35, m, NCV, NMV).to(F) * V(0.20, 1.0), torch.where(a3 == BLE, V(0.60, 1.0), V(0.30, 1.0))),
        ),
    )
    dg = torch.where(a3 == BLE, V(0.15, 0.50), torch.ones(m, NCV, NMV, dtype=F, device=dev))
    Kt = sgn * mag * (eye * dg + (1.0 - eye) * off)

    g1 = sgn[:, :, 0] * (10.0 ** U(m, NCV, lo=-0.30, hi=0.30))
    g2 = 10.0 ** U(m, NMV, lo=-0.30, hi=0.30)
    eps = (LU(m, lo=0.03, hi=0.60) * r.sign(m))[:, None, None]
    if multi:
        eps = torch.gather(LU(m, NMV, lo=0.03, hi=0.60) * r.sign(m, NMV), 1, blk)[:, None, :]
    Kt = torch.where(a3 == SEP, g1[:, :, None] * g2[:, None, :] * (1.0 + eye * eps), Kt)
    if multi:
        Kt = torch.where(same[:, :, :NMV], Kt, cross)
    Kt = torch.where(rs0[:, :, None], eye.expand(m, -1, -1), Kt)
    order = best_pairing(Kt[:, :NMV], mvm, r.bern(ALT_PAIR_P, m), U(m, NMV, NMV))
    Kt = torch.cat((torch.gather(Kt[:, :NMV], 1, order[:, :, None].expand(-1, -1, NMV)), Kt[:, NMV:]), 1)
    Kz = sgn * mag * V(0.20, 1.0) * r.bern(0.70, m, NCV, NMV).to(F)
    if multi:
        Kz = torch.where(same[:, :, :NMV], Kz, cross)
        rb = torch.cat((torch.gather(rb[:, :NMV], 1, order), rb[:, NMV:]), 1)
        dist = rb[:, :, None] - cb[:, None, :]
        same = dist == 0
    Km = torch.where(trk[:, :, None] > 0, Kt, Kz) * prc[:, :, None] * mvm[:, None, :]
    if NDQ > 0:
        Kd = r.sign(m, NCV, NDQ) * U(m, NCV, NDQ, lo=0.05, hi=0.40) * prc[:, :, None] * dact[:, None, :] * (~rs0)[:, :, None]
        if multi:
            Kd = Kd * torch.where(same[:, :, NMV:], torch.ones_like(Kd), (dist[:, :, NMV:] > 0).to(F) * byunit(reach_, rb)[:, :, NMV:] / DOWN_GAIN[1])
        if family == "step_load_shock" and NQ > 0:
            # Guarantee every step_load_shock plant with active unmeasured slot has a strong load path into a tracked CV
            u_trk_max = (Kd[:, :, ND:] * (trk * (~rs0).to(F))[:, :, None]).abs().amax((1, 2))
            weak_u = (u_trk_max < 0.08) & (dact[:, ND:].sum(1) > 0)
            if bool(weak_u.any()):
                t_row = r.one_of((trk > 0) & (~rs0)).to(F)
                boost = (r.sign(m) * U(m, lo=0.18, hi=0.40))[:, None] * t_row
                Kd_u = Kd[:, :, ND:].clone()
                Kd_u[:, :, 0] = torch.where(weak_u[:, None] & (t_row > 0), boost, Kd_u[:, :, 0])
                Kd = torch.cat((Kd[:, :, :ND], Kd_u), 2)
        K = torch.cat((Km, Kd), 2)
    else:
        K = Km

    # ---- pair dynamics
    ser = (a3 == SER).to(F)
    xc = U(m, NU)
    xr = U(m, NCV)
    xr = torch.cat((torch.where(r.bern(0.70, m, NMV), (xc[:, :NMV] + U(m, NMV, lo=-0.10, hi=0.10)).clamp(0.0, 1.0), xr[:, :NMV]), xr[:, NMV:]), 1)
    far = (1.0 + geo[:, None, None] * (xr[:, :, None] - xc[:, None, :]).abs()) / (1.0 + geo[:, None, None] * GEO_NEAR)
    depth = torch.cat(((ar[:, None] - am[None]).clamp_min(0).to(F)[None].expand(m, -1, -1) * ser, torch.zeros(m, NCV, NDQ, dtype=F, device=dev)), 2)
    tau_row = T[:, None] * (10.0 ** U(m, NCV, lo=-0.35, hi=0.35)) * torch.where(r.bern(0.12, m, NCV), 10.0 ** U(m, NCV, lo=-1.0, hi=-0.4), 1.0)
    Tp = T
    if multi:
        far = torch.where(same, far, torch.ones_like(far))
        depth = torch.where(same, depth, 2.0 * dist.abs().to(F))
        tu = torch.gather(10.0 ** U(m, NMV, lo=-UNIT_T, hi=UNIT_T), 1, rb)
        slow_f = (tu[:, :, None] * (1.0 + dist.abs().to(F)) * (K != 0).to(F)).amax((1, 2)).clamp_min(1.0).sqrt()
        Tp, T = (T * slow_f).clamp(max=TAU_MAX), T / slow_f
        tau_row = tau_row * tu / slow_f[:, None]
        arch = torch.where(nb[:, 0] > 1, torch.full_like(arch, PLANT_ARCH), a3[:, 0, 0])

    spread = torch.where(r.bern(0.12, m, NCV, NU), U(m, NCV, NU, lo=-0.60, hi=0.60), U(m, NCV, NU, lo=-0.20, hi=0.20))
    tau = (tau_row[:, :, None] * (10.0 ** spread) * (far**0.3) * (1.0 + 0.5 * depth)).clamp(0.5, TAU_MAX)
    tau = torch.where(rs0[:, :, None], LU(m, NCV, lo=REST_TAU[0], hi=REST_TAU[1])[:, :, None], tau)
    kind = torch.where(rich[:, None, None], r.cat(m, KIND_P, NCV, NU), torch.zeros(m, NCV, NU, dtype=torch.long, device=dev))
    kind = torch.where(rs0[:, :, None], torch.zeros_like(kind), kind)
    W = lambda lo, hi: U(m, NCV, NU, lo=lo, hi=hi)  # noqa: E731

    has_st = store[:, None] > 0
    feel = torch.where(has_st, r.bern(STORE_ROW_P, m, NCV), r.bern(TAIL_ROW_P, m, NCV) & rich[:, None]) & ~rs0
    slow_t = (torch.where(has_st, store[:, None] * (10.0 ** U(m, NCV, lo=-0.1, hi=0.1)), tau_row * LU(m, NCV, lo=TAIL_T[0], hi=TAIL_T[1]))).clamp(max=STORE_T[1])[:, :, None]
    share = (U(m, NCV, lo=TAIL_SHARE[0], hi=TAIL_SHARE[1])[:, :, None] + W(-0.15, 0.15)).clamp(0.10, 0.95)
    tail_m = feel[:, :, None] & (slow_t >= TAIL_MIN * tau)
    kind = torch.where(tail_m, torch.full_like(kind, 5), kind)

    p1r, p1i = -1.0 / tau, torch.zeros_like(tau)
    p2r, p2i = -1.0 / torch.where(tail_m, slow_t, tau * W(0.10, 0.95)), torch.zeros_like(tau)
    beta = torch.zeros_like(tau)
    beta = torch.where(kind == 2, tau * W(0.20, 1.00), beta)
    beta = torch.where(kind == 3, -tau * W(0.50, 2.00), beta)
    beta = torch.where(tail_m, -((1.0 - share) * slow_t + share * tau), beta)
    zeta, wn = W(0.20, 0.70), 1.0 / tau
    osc = kind == 4
    p1r = torch.where(osc, -zeta * wn, p1r)
    p1i = torch.where(osc, wn * torch.sqrt((1.0 - zeta * zeta).clamp_min(1e-6)), p1i)
    p2r = torch.where(osc, -zeta * wn, p2r)
    p2i = torch.where(osc, -wn * torch.sqrt((1.0 - zeta * zeta).clamp_min(1e-6)), p2i)
    first = (kind == 0).to(F)

    ismv = (au[None, None] < NMV).to(F)
    coldead = torch.cat(((U(m, NMV) ** 2 * 3.0).floor(), torch.zeros(m, NDQ, dtype=F, device=dev)), 1)
    dead = rth[:, None, None] * tau_row[:, :, None] * torch.where(ismv > 0, W(0.4, 1.6), W(0.2, 2.5)) * far
    dead = (dead + depth * (rth * T)[:, None, None] * W(0.3, 1.0) + coldead[:, None, :]).floor().clamp(0, DMAX)
    dead = torch.where(rs0[:, :, None], coldead[:, None, :].expand(-1, NCV, -1), dead)
    dead = dead * prc[:, :, None] * uact[:, None, :]

    # Opt-in native canonical Hflash structural mechanisms (zero RNG draw & bit-exact when absent):
    # 1) `ff_timing`: guarantees strong measurable DV + stratified MV vs DV transport lag + 20% decoy zero.
    # 2) `sparse_header`: sparse 2-hop shared-header coupling (row 0 coupled to all active MVs + direct DV;
    #    branch rows 1..nm-1 coupled strictly to own MV j + heterogeneous branch DV transport lags).
    if opts.get("ff_timing") and ND > 0:
        r_ff = r.fork()
        has_dvr = dvr.sum(1) > 0
        if bool(has_dvr.any()):
            ff_decoy = r_ff.bern(0.20, m)
            ff_sgn = r_ff.sign(m, NCV, ND)
            ff_mag = r_ff.u(m, NCV, ND, lo=0.22, hi=0.55)
            kd_ff = torch.where(ff_decoy[:, None, None], torch.zeros_like(ff_mag), ff_sgn * ff_mag) * prc[:, :, None] * dact[:, None, :ND] * (~rs0)[:, :, None]
            K = torch.cat((K[:, :, :NMV], kd_ff, K[:, :, NMV + ND :]), dim=2)
            # Stratified MV lag [1..5] vs DV physical transport lag [0..14] so (d_trans - d_sens) - d_mv spans all 6 strata.
            d_mv_ff = r_ff.randint(1, 5, m, NCV, NMV).to(F) * prc[:, :, None] * mvm[:, None, :]
            d_dv_ff = r_ff.randint(0, min(14, DMAX), m, NCV, ND).to(F) * prc[:, :, None] * dact[:, None, :ND]
            dead = torch.cat((d_mv_ff, d_dv_ff, dead[:, :, NMV + ND :]), dim=2).clamp(0, DMAX)
    if opts.get("sparse_header") and NMV >= 2:
        r_sh = r.fork()
        # Header row 0 couples to master MV 0 and all branch MVs 1..nm-1; branch rows j>=1 couple ONLY to MV j!
        row_is_0 = (ar == 0)[None, :, None]
        is_diag = (ar[:, None] == am[None])[None, :, :]
        hdr_mask = (row_is_0 | is_diag).to(F)
        km_trk = K[:, :, :NMV] * hdr_mask
        # Ensure strong asymmetric header coupling to branch MVs & non-zero diagonal branch gains.
        diag_mag = r_sh.u(m, NCV, NMV, lo=0.45, hi=1.15) * r_sh.sign(m, NCV, NMV)
        hdr_br_mag = r_sh.u(m, NCV, NMV, lo=0.30, hi=0.95) * r_sh.sign(m, NCV, NMV)
        km_trk = torch.where(is_diag & (trk[:, :, None] > 0) & (mvm[:, None, :] > 0), diag_mag, km_trk)
        km_trk = torch.where(row_is_0 & (~is_diag) & (mvm[:, None, :] > 0), hdr_br_mag, km_trk)
        # Preserve MV coupling on zone rows so every active row remains controllable, and gate resting rows.
        km_sh = torch.where(trk[:, :, None] > 0, km_trk, K[:, :, :NMV])
        km_sh = torch.where(rs0[:, :, None], K[:, :, :NMV], km_sh) * prc[:, :, None] * mvm[:, None, :]
        z_zero = (zon > 0) & (km_sh.abs().sum(dim=-1) <= 1e-12) & (mvm.sum(dim=-1, keepdim=True) > 0)
        if bool(z_zero.any()):
            z_fill = r_sh.u(m, NCV, NMV, lo=0.35, hi=0.95) * r_sh.sign(m, NCV, NMV)
            km_sh = torch.where(z_zero[:, :, None] & (am[None, None, :] == 0) & (mvm[:, None, :] > 0), z_fill, km_sh)
        if ND > 0:
            kd_sh = (
                r_sh.sign(m, NCV, ND)
                * r_sh.u(m, NCV, ND, lo=0.25, hi=0.55)
                * prc[:, :, None]
                * dact[:, None, :ND]
                * (~rs0)[:, :, None]
            )
            K = torch.cat((km_sh, kd_sh, K[:, :, NMV + ND :]), dim=2)
            # Header sees DV immediately (lag 0); branch rows see heterogeneous lags across [0..12].
            br_dv_lag = r_sh.randint(0, min(12, DMAX), m, NCV, ND).to(F)
            br_dv_lag = torch.where(row_is_0, torch.zeros_like(br_dv_lag), br_dv_lag) * prc[:, :, None] * dact[:, None, :ND]
            dead = torch.cat((dead[:, :, :NMV].clamp(0, 4), br_dv_lag, dead[:, :, NMV + ND :]), dim=2).clamp(0, DMAX)
        else:
            K = torch.cat((km_sh, K[:, :, NMV:]), dim=2)

    # ---- internal tracked row shuffle (pairing matrix)
    perm = torch.argsort(U(m, NCV) + (1.0 - trk) * (10.0 + ar[None].to(F)), -1)
    gat = lambda a_: torch.gather(a_, 1, perm[:, :, None].expand(-1, -1, a_.shape[2]))  # noqa: E731
    K, p1r, p1i, p2r, p2i, beta, first, dead = (gat(a_) for a_ in (K, p1r, p1i, p2r, p2i, beta, first, dead))
    tau_p = gat(tau)
    inv = torch.argsort(perm, -1)
    link = torch.zeros(m, NCV, NMV, dtype=F, device=dev)
    rows_idx = torch.arange(m, device=dev)
    for j in range(NMV):
        link[rows_idx, inv[:, j], j] = mvm[:, j]
    rst = torch.gather(rs0, 1, perm)
    rstf = rst.to(F)
    units = dict(unit=torch.gather(rb, 1, perm).to(F), unitc=cb.to(F)) if multi else {}

    # ---- rows, bandwidth decoupling, & display span rho
    integ = trk * r.bern(0.15, m, NCV).to(F) * (1.0 - rstf)
    if family in ("grade_transition", "strong_nonlinear", "boundary_park"):
        integ = torch.zeros_like(integ)
    tint = LU(m, NCV, lo=20.0, hi=200.0)
    lam = torch.where(r.bern(0.30, m, NCV), U(m, NCV, lo=0.05, hi=0.30), torch.zeros(m, NCV, dtype=F, device=dev)) * integ
    vc = U(m, NCV, lo=0.30, hi=0.70)
    nlag = r.cat(m, (0.50, 0.30, 0.20), NCV).to(F) * (1.0 - rstf)
    tlag = (torch.gather(tau_row, 1, perm) * (10.0 ** U(m, NCV, lo=-0.70, hi=-0.10))).clamp(0.5, 30.0)
    lin1 = linear[:, None]
    wa = torch.where(r.bern(0.40, m, NCV) | lin1 | rst, torch.zeros(m, NCV, dtype=F, device=dev), U(m, NCV, lo=-0.60, hi=0.60))
    wb = torch.full((m, NCV), 0.5, dtype=F, device=dev)
    wc = torch.full((m, NCV), 0.12, dtype=F, device=dev)
    curve_kind = torch.zeros(m, NCV, dtype=torch.long, device=dev)
    curve_br = torch.ones(m, NCV, dtype=F, device=dev)

    # Decoupled wide bandwidth spectrum & independent display range expansion rho
    if family == "grade_transition":
        sband = LU(m, NCV, lo=0.008, hi=0.025)
    else:
        sband = LU(m, NCV, lo=0.004, hi=0.080)
    bandf = torch.where(rst, U(m, NCV, lo=REST_BAND[0], hi=REST_BAND[1]), sband)
    disp_rho = LU(m, NCV, lo=1.0, hi=4.0)
    disp_shift = U(m, NCV) * (disp_rho - 1.0)
    disp_lo = -disp_shift
    disp_hi = 1.0 + (disp_rho - 1.0 - disp_shift)

    # ---- MVs & time-scale warping
    gam = torch.where(r.bern(0.50, m, NMV) | lin1, torch.ones(m, NMV, dtype=F, device=dev), U(m, NMV, lo=0.60, hi=1.70))
    aa = torch.where(r.bern(0.50, m, NMV), torch.exp(-1.0 / LU(m, NMV, lo=0.30, hi=3.0)), torch.zeros(m, NMV, dtype=F, device=dev)) * mvm
    slew = LU(m, NMV, lo=0.02, hi=0.20)
    c_seat = torch.zeros(m, NMV, dtype=F, device=dev)
    warp = (r.bern(0.35, m) & ~linear).to(F)
    bydv = r.bern(0.60, m) & (nd > 0)
    jload = torch.where(bydv, NMV + (U(m) * nd.to(F)).floor().clamp(max=max(ND - 1, 0)), (U(m) * nm.to(F)).floor().clamp(max=NMV - 1))
    if multi:
        jload = torch.where(bydv, torch.full_like(jload, NMV), (U(m) * (blk == 0).sum(1).clamp(max=nm).to(F)).floor().clamp(max=NMV - 1))
    uref, kap = U(m, lo=0.30, hi=0.70), U(m, lo=0.50, hi=1.00)

    # ---- Conserving STOCK chains (all sizes: 1..4 on 12x5, 2..6 on 24x10, 2..8 on 48x20)
    stock = torch.zeros(m, NCV, dtype=F, device=dev)
    if bool(ro["stock"].any()) and not (opts.get("sparse_header") or opts.get("ff_timing")):
        max_v = 8 if NMV >= 20 else (6 if NMV >= 10 else STOCK_MAX_SMALL)
        K, p1r, p1i, p2r, p2i, beta, first, dead, integ, tint, lam, nlag, wa, bandf, stock = _stock_chains(
            r,
            m,
            ro["stock"],
            dims,
            K,
            p1r,
            p1i,
            p2r,
            p2i,
            beta,
            first,
            dead,
            integ,
            tint,
            lam,
            nlag,
            wa,
            bandf,
            mvm,
            spr,
            nd,
            nq,
            inv,
            coldead,
            max_vessels=max_v,
        )

    # ---- Family 3: long_delay_rhp shaping (stratified dd in [28, 64], strong RHP zeros, 2x variable delay)
    if family == "long_delay_rhp":
        strata_force = opts.get("dd_strata")
        if strata_force is not None:
            stratum = torch.as_tensor(strata_force, dtype=torch.long, device=dev)
        else:
            stratum = r.cat(m, (0.30, 0.35, 0.35))
        dd_pair = torch.where(
            stratum[:, None] == 0,
            r.randint(28, 40, m, NMV),
            torch.where(stratum[:, None] == 1, r.randint(41, 52, m, NMV), r.randint(53, 64, m, NMV)),
        ).to(F)
        # Assign stratified dead times to paired channels; scale off-paired channels
        warp = r.bern(0.65, m).to(F)
        kap = U(m, lo=0.85, hi=1.25)
        uref = U(m, lo=0.45, hi=0.65)
        bydv_ld = r.bern(0.60, m) & (nd > 0)
        jload = torch.where(bydv_ld, NMV + (U(m) * nd.to(F)).floor().clamp(max=max(ND - 1, 0)), (U(m) * nm.to(F)).floor().clamp(max=NMV - 1))
        phi_lo_est = torch.where(warp > 0, ((0.05 + 0.25) / (uref + 0.25)) ** kap, torch.ones_like(uref)).clamp_min(0.50)
        dd_max_off = (DMAX * phi_lo_est).floor()[:, None, None]

        # Map paired dead time to every row's paired MV, and [0.8, 1.8]*dd_pair elsewhere (capped against DMAX * phi_lo_est)
        preserve_dead = bool(opts.get("ff_timing") or opts.get("sparse_header"))
        pair_row_dd = (link * dd_pair[:, None, :]).sum(-1)  # (m, NCV)
        mean_dd = (dd_pair * mvm).sum(-1, keepdim=True) / mvm.sum(-1, keepdim=True).clamp_min(1.0)
        base_row_dd = torch.where(trk > 0, pair_row_dd, mean_dd.expand(m, NCV))
        is_pair = torch.cat((link > 0, torch.zeros(m, NCV, NDQ, dtype=torch.bool, device=dev)), 2)
        dd_off = (base_row_dd[:, :, None] * U(m, NCV, NU, lo=0.80, hi=1.80)).floor()
        if not preserve_dead:
            dead = torch.minimum(torch.where(is_pair, base_row_dd[:, :, None], dd_off), dd_max_off)
        # Ensure dead + 2.5*tau <= 210 so settling fits inside horizon; preserve oscillatory dynamics on non-RHP channels
        tau_cap = ((210.0 - dead) / 2.5).clamp(2.0, 32.0)
        tau_ld = torch.minimum(tau_p, tau_cap)
        p1r = torch.maximum(p1r, -1.0 / tau_ld.clamp_min(1.0))
        p2r = torch.maximum(p2r, -1.0 / (tau_ld * U(m, NCV, NU, lo=0.15, hi=0.50)).clamp_min(0.5))

        # High-gain silent integrating subset (35%): ensure 1-2 integrating rows with dd in [28, 60] & |G| in [20, 250]
        hi_ig = r.bern(0.35, m)
        need_ig = hi_ig & (integ.sum(-1) == 0)
        if bool(need_ig.any()):
            pick_ig = r.one_of((trk > 0) & (rstf == 0))
            integ = torch.where(need_ig[:, None] & pick_ig, torch.ones_like(integ), integ)
            lam = torch.where(need_ig[:, None] & pick_ig, torch.zeros_like(lam), lam)
            tint = torch.where(need_ig[:, None] & pick_ig, LU(m, NCV, lo=15.0, hi=50.0), tint)
            wa = torch.where(need_ig[:, None] & pick_ig, torch.zeros_like(wa), wa)
        if not preserve_dead:
            dead = torch.where((integ > 0)[:, :, None] & is_pair, dead.clamp(28.0, 60.0), dead)
            dead = torch.minimum(dead, dd_max_off) * prc[:, :, None] * uact[:, None, :]

        # Explicit strong RHP zero inverse response (60% of units; >=50% paired + 40% cross; 25% on integrating rows)
        has_rhp = r.bern(0.60, m)[:, None, None]
        rhp_pair = is_pair & (r.bern(0.60, m, NCV, NU) | (ar[None, :, None] == 0))
        rhp_cross = (~is_pair) & r.bern(0.40, m, NCV, NU)
        rhp_int = (integ > 0)[:, :, None] & r.bern(0.25, m)[:, None, None] & is_pair
        rhp_on = ((has_rhp & (rhp_pair | rhp_cross) & (integ == 0)[:, :, None]) | rhp_int) & (prc > 0)[:, :, None] & (uact > 0)[:, None, :] & (~rst[:, :, None])
        p1r = torch.where(rhp_on, -1.0 / tau_ld, p1r)
        p1i = torch.where(rhp_on, torch.zeros_like(p1i), p1i)
        p2r = torch.where(rhp_on, -1.0 / (tau_ld * U(m, NCV, NU, lo=0.15, hi=0.50)), p2r)
        p2i = torch.where(rhp_on, torch.zeros_like(p2i), p2i)
        beta = torch.where(rhp_on, tau_ld * U(m, NCV, NU, lo=0.70, hi=2.40), beta)
        first = torch.where(rhp_on, torch.zeros_like(first), first)

    # ---- Family 9: ill_conditioned_rga (high-purity distillation directionality, RGA 4..14, cond 14..55)
    if family == "ill_conditioned_rga" and NMV >= 2:
        # Pair consecutive active tracked MVs (2k, 2k+1) into strong directional 2x2 blocks [[g, a*g], [b*g, g]]
        for j0 in range(0, NMV - 1, 2):
            j1 = j0 + 1
            pair_on = (mvm[:, j0] > 0) & (mvm[:, j1] > 0) & (trk[:, j0] > 0) & (trk[:, j1] > 0) & (integ[:, j0] == 0) & (integ[:, j1] == 0)
            if not bool(pair_on.any()):
                continue
            rho_sq = U(m, lo=0.75, hi=0.92)  # RGA_ii = 1/(1 - rho_sq) in [4.0, 12.5], cond in [14, 48]
            ratio_ab = U(m, lo=0.75, hi=1.30)
            a_c = torch.sqrt(rho_sq * ratio_ab)
            b_c = rho_sq / a_c.clamp_min(1e-6)
            s_off = r.sign(m)
            g0 = K[:, j0, j0].abs().clamp(0.4, 2.0) * torch.where(K[:, j0, j0] >= 0, torch.ones_like(rho_sq), -torch.ones_like(rho_sq))
            g1 = K[:, j1, j1].abs().clamp(0.4, 2.0) * torch.where(K[:, j1, j1] >= 0, torch.ones_like(rho_sq), -torch.ones_like(rho_sq))
            K[:, j0, j0] = torch.where(pair_on, g0, K[:, j0, j0])
            K[:, j1, j1] = torch.where(pair_on, g1, K[:, j1, j1])
            K[:, j0, j1] = torch.where(pair_on, s_off * a_c * g0, K[:, j0, j1])
            K[:, j1, j0] = torch.where(pair_on, s_off * b_c * g1, K[:, j1, j0])

    # ---- Family 10: split_range_cascade (inner-loop cascade lag + split-range kink + stiction + heterogeneous slew)
    if family == "split_range_cascade":
        has_lag = r.bern(0.75, m, NMV) & (mvm > 0)
        aa = torch.where(has_lag, torch.exp(-1.0 / LU(m, NMV, lo=1.2, hi=5.5)), aa) * mvm
        is_hi_gam = r.bern(0.50, m, NMV)
        gam = torch.where(is_hi_gam, U(m, NMV, lo=1.70, hi=2.70), U(m, NMV, lo=0.35, hi=0.58))
        c_seat = U(m, NMV, lo=0.45, hi=1.40) * mvm
        slew = (slew * LU(m, NMV, lo=0.40, hi=2.20)).clamp(0.004, 0.35) * mvm

    # ---- Family 5: turndown shaping
    if family == "turndown":
        warp = torch.ones(m, dtype=F, device=dev)
        kap = U(m, lo=0.90, hi=1.30)
        uref = U(m, lo=0.60, hi=0.80)
        # Use an active MV as throughput so low valve opening physically stretches delay & time constants
        jload = (U(m) * nm.to(F)).floor().clamp(max=NMV - 1)
        dead = dead.clamp(0.0, 42.0)  # guarantees dead / 0.35 <= 120 <= DMAX
        is_eq = r.bern(0.70, m, NMV)
        gam = torch.where(is_eq, U(m, NMV, lo=1.40, hi=2.50), U(m, NMV, lo=0.45, hi=0.65))
        c_seat = U(m, NMV, lo=0.80, hi=2.00) * mvm

    # ---- Family 2: strong_nonlinear shaping
    if family == "strong_nonlinear":
        gam = LU(m, NMV, lo=0.45, hi=2.50)
        sub_force = opts.get("nl_subtype")
        if sub_force is not None:
            nl_sub = torch.as_tensor(sub_force, dtype=torch.long, device=dev)
        else:
            # 0: asymmetric_exp (35%), 1: gain_reversal (40%), 2: ph_sigmoid (25%)
            nl_sub = r.cat(m, (0.35, 0.40, 0.25))
        cand_row = (prc > 0) & (rstf == 0) & (integ == 0)
        # Apply to 50%-100% of candidate rows (limiting to 1-2 units on large plants)
        if multi:
            target_u = (U(m) * nb[:, 0].to(F)).floor().clamp(max=NMV - 1)[:, None]
            cand_row = cand_row & ((units["unit"] == target_u) | (units["unit"] == (target_u + 1) % nb.to(F)))
        frac_nl = U(m, lo=0.50, hi=1.00)[:, None]
        sel_nl = cand_row & (U(m, NCV) < frac_nl)
        # Ensure at least one tracked process row gets the family nonlinearity
        has_any_nl = (sel_nl & (trk > 0)).any(1)
        one_trk = r.one_of(cand_row & (trk > 0))
        sel_nl = sel_nl | ((~has_any_nl)[:, None] & one_trk)

        # Subtype 0 -> curve_kind=1 (asymmetric_exp)
        is_exp = sel_nl & (nl_sub[:, None] == 0)
        wa_exp = r.sign(m, NCV) * U(m, NCV, lo=1.50, hi=3.20)
        # Subtype 1 -> curve_kind=2 (gain_reversal)
        is_rev = sel_nl & (nl_sub[:, None] == 1)
        wa_rev = r.sign(m, NCV) * U(m, NCV, lo=1.80, hi=4.00)
        wb_rev = U(m, NCV, lo=0.30, hi=0.70)
        wc_rev = torch.where(wa_rev < 0, U(m, NCV, lo=0.68, hi=0.88), U(m, NCV, lo=0.12, hi=0.32))
        br_rev = r.sign(m, NCV)
        # Subtype 2 -> curve_kind=3 (ph_sigmoid)
        is_ph = sel_nl & (nl_sub[:, None] == 2)
        wa_ph = U(m, NCV, lo=7.0, hi=14.0)
        wb_ph = U(m, NCV, lo=0.30, hi=0.70)
        wc_ph = U(m, NCV, lo=0.08, hi=0.18)

        curve_kind = torch.where(is_exp, torch.full_like(curve_kind, CURVE_ASYMMETRIC_EXP), curve_kind)
        curve_kind = torch.where(is_rev, torch.full_like(curve_kind, CURVE_GAIN_REVERSAL), curve_kind)
        curve_kind = torch.where(is_ph, torch.full_like(curve_kind, CURVE_PH_SIGMOID), curve_kind)
        wa = torch.where(is_exp, wa_exp, torch.where(is_rev, wa_rev, torch.where(is_ph, wa_ph, wa)))
        wb = torch.where(is_rev, wb_rev, torch.where(is_ph, wb_ph, wb))
        wc = torch.where(is_rev, wc_rev, torch.where(is_ph, wc_ph, wc))
        curve_br = torch.where(is_rev, br_rev, curve_br)

    # ---- DOF-closed Integrable Zone CVs (standard_v2 & conserving_level)
    iz_mask = torch.zeros(m, NCV, dtype=torch.bool, device=dev)
    if bool(ro["iz_on"].any()) and not opts.get("sparse_header"):
        # Eligible rows: integrating non-resting rows in 0..NMV-1, leaving at least 1 tracked CV
        elig_iz = (ar[None] < nm[:, None]) & (integ > 0) & (rstf == 0)
        n_elig = elig_iz.sum(1)
        # If plant wants iz_on and has no integrating row yet but nm >= 2, promote 1-2 rows to pure integrators
        no_ig = ro["iz_on"] & (n_elig == 0) & (nm >= 2)
        if bool(no_ig.any()):
            cand_p = (ar[None] < nm[:, None]) & (rstf == 0)
            p_one = r.one_of(cand_p)
            integ = torch.where(no_ig[:, None] & p_one, torch.ones_like(integ), integ)
            lam = torch.where(no_ig[:, None] & p_one, torch.zeros_like(lam), lam)
            wa = torch.where(no_ig[:, None] & p_one, torch.zeros_like(wa), wa)
            curve_kind = torch.where(no_ig[:, None] & p_one, torch.zeros_like(curve_kind), curve_kind)
            elig_iz = (ar[None] < nm[:, None]) & (integ > 0) & (rstf == 0)
            n_elig = elig_iz.sum(1)
        max_iz = torch.minimum(n_elig, (nm - 1).clamp_min(0))
        n_iz = torch.where(ro["iz_on"] & (max_iz >= 1), r.randint(1, 3, m).clamp_max(max_iz.clamp_min(1)), torch.zeros_like(nm))
        n_iz = torch.where(max_iz >= 1, n_iz, torch.zeros_like(n_iz))
        iz_rank = torch.argsort(torch.argsort(U(m, NCV) + 10.0 * (~elig_iz).to(F), -1), -1)
        iz_mask = elig_iz & (iz_rank < n_iz[:, None])
        trk = torch.where(iz_mask, torch.zeros_like(trk), trk)
        zon = torch.where(iz_mask, torch.ones_like(zon), zon)
        lam = torch.where(iz_mask, torch.zeros_like(lam), lam)
        bandf = torch.where(iz_mask, sband, bandf)
        wa = torch.where(iz_mask, torch.zeros_like(wa), wa)
        curve_kind = torch.where(iz_mask, torch.zeros_like(curve_kind), curve_kind)

    # ---- Family 12: safety_trip_unstable (genuine open-loop unstable modes on tracked OR zone CVs + trip interlocks)
    if family == "safety_trip_unstable":
        cand_u = (ar[None] < nm[:, None]) & (rstf == 0)
        pick_u = r.one_of(cand_u)
        if bool(pick_u.any()):
            make_zone = r.bern(0.50, m)[:, None] & pick_u & (nm[:, None] >= 2)
            integ = torch.where(pick_u, torch.ones_like(integ), integ)
            trk = torch.where(make_zone, torch.zeros_like(trk), torch.where(pick_u, torch.ones_like(trk), trk))
            zon = torch.where(make_zone, torch.ones_like(zon), torch.where(pick_u, torch.zeros_like(zon), zon))
            bandf = torch.where(make_zone, sband, bandf)
            wa = torch.where(pick_u, torch.zeros_like(wa), wa)
            curve_kind = torch.where(pick_u, torch.zeros_like(curve_kind), curve_kind)
            nlag = torch.where(pick_u, torch.zeros_like(nlag), nlag)
            tint_u = LU(m, NCV, lo=8.0, hi=26.0)
            tint = torch.where(pick_u, tint_u, tint)
            # Guarantee primary diagonal controllability (low dead-time, crisp authority, sufficient slew)
            ar_m = torch.arange(NMV, device=dev)
            u_mv = pick_u[:, :NMV]
            slew = torch.where(u_mv, slew.clamp_min(0.05), slew) * mvm
            k_diag = K[:, ar_m, ar_m]
            k_sgn = torch.where(k_diag >= 0, torch.ones_like(k_diag), -torch.ones_like(k_diag))
            k_boost = k_sgn * k_diag.abs().clamp_min(0.95)
            K[:, ar_m, ar_m] = torch.where(u_mv, k_boost, k_diag)
            dead[:, ar_m, ar_m] = torch.where(u_mv, dead[:, ar_m, ar_m].clamp_max(2.0), dead[:, ar_m, ar_m])
            # True open-loop discrete exponential growth rate r_u = lam / tint in [0.022, 0.060] (doubling 12..32 steps),
            # capped by provable actuator stabilizing headroom so every episode is solvable.
            r_u = LU(m, NCV, lo=0.022, hi=0.060)
            k_auth = torch.zeros(m, NCV, dtype=F, device=dev)
            k_auth[:, :NMV] = K[:, ar_m, ar_m].abs() * (0.25 + 1.5 * slew)
            r_cap = (0.35 * k_auth / (tint * 0.40).clamp_min(1e-3)).clamp(0.018, 0.060)
            r_eff = torch.minimum(r_u, r_cap)
            lam = torch.where(pick_u, r_eff * tint, lam)
            # Enforce dynamic recoverability on the stabilizing diagonal channel (#793):
            # steady-state gain |K| >= 0.95 alone is insufficient if the diagonal input poles are
            # much slower than the open-loop runaway rate `r_eff` (e.g. tau ~ 350 ticks vs 1/r_eff ~ 22)
            # or carry an RHP inverse-response zero. Require input pole rate >= max(0.15, 3 * r_eff),
            # distinct real poles when clamped (zero singularity in derive()), and zero diagonal RHP zero.
            r_pole_min = torch.maximum(torch.full_like(r_eff[:, :NMV], 0.15), 3.0 * r_eff[:, :NMV])
            p1r_d = p1r[:, ar_m, ar_m]
            p2r_d = p2r[:, ar_m, ar_m]
            p1i_d = p1i[:, ar_m, ar_m]
            p2i_d = p2i[:, ar_m, ar_m]
            beta_d = beta[:, ar_m, ar_m]
            slow_or_rhp = u_mv & ((p1r_d > -r_pole_min) | (p2r_d > -r_pole_min) | (beta_d > 0.0))
            p1r_fix = torch.minimum(p1r_d, -r_pole_min)
            p2r_fix = torch.minimum(p2r_d, 1.5 * p1r_fix)
            p1r[:, ar_m, ar_m] = torch.where(slow_or_rhp, p1r_fix, p1r_d)
            p2r[:, ar_m, ar_m] = torch.where(slow_or_rhp, p2r_fix, p2r_d)
            p1i[:, ar_m, ar_m] = torch.where(slow_or_rhp, torch.zeros_like(p1i_d), p1i_d)
            p2i[:, ar_m, ar_m] = torch.where(slow_or_rhp, torch.zeros_like(p2i_d), p2i_d)
            beta[:, ar_m, ar_m] = torch.where(u_mv, torch.zeros_like(beta_d), beta_d)

    # ---- Family 13: constraint_conflict_cascade (coupled integrating inventory zone + tracked throughput + inner-loop cap)
    if family == "constraint_conflict_cascade" and NMV >= 2:
        has2 = (nm >= 2) & (mvm[:, 0] > 0) & (mvm[:, 1] > 0)
        if bool(has2.any()):
            h2 = has2[:, None]
            # Row 0: integrating inventory zone CV; Row 1: tracked throughput CV
            row0 = (ar[None] == 0) & h2
            row1 = (ar[None] == 1) & h2
            integ = torch.where(row0, torch.ones_like(integ), torch.where(row1, torch.zeros_like(integ), integ))
            trk = torch.where(row0, torch.zeros_like(trk), torch.where(row1, torch.ones_like(trk), trk))
            zon = torch.where(row0, torch.ones_like(zon), torch.where(row1, torch.zeros_like(zon), zon))
            lam = torch.where(row0 | row1, torch.zeros_like(lam), lam)
            wa = torch.where(row0 | row1, torch.zeros_like(wa), wa)
            curve_kind = torch.where(row0 | row1, torch.zeros_like(curve_kind), curve_kind)
            nlag = torch.where(row0, torch.zeros_like(nlag), nlag)
            tint = torch.where(row0, LU(m, NCV, lo=10.0, hi=22.0), tint)
            bandf = torch.where(row0, sband, bandf)
            iz_mask = iz_mask | row0
            # Conserving mass-balance coupling: MV0 (supply +) vs MV1 (demand - on level, + on throughput)
            k_in = U(m, lo=0.90, hi=1.55)
            k_out = U(m, lo=0.90, hi=1.55)
            k_trk = U(m, lo=0.90, hi=1.55)
            k_x = U(m, lo=-0.12, hi=0.12)
            K[:, 0, 0] = torch.where(has2, k_in, K[:, 0, 0])
            K[:, 0, 1] = torch.where(has2, -k_out, K[:, 0, 1])
            K[:, 1, 1] = torch.where(has2, k_trk, K[:, 1, 1])
            K[:, 1, 0] = torch.where(has2, k_x, K[:, 1, 0])
            dead[:, 0, :2] = torch.where(h2, dead[:, 0, :2].clamp_max(2.0), dead[:, 0, :2])
            dead[:, 1, :2] = torch.where(h2, dead[:, 1, :2].clamp_max(2.0), dead[:, 1, :2])
            # Realistic inner-loop cascade lag & valve nonlinearity
            aa = torch.where(h2 & (mvm > 0), torch.exp(-1.0 / LU(m, NMV, lo=0.5, hi=2.5)), aa) * mvm
            gam = torch.where(h2 & (mvm > 0), U(m, NMV, lo=0.75, hi=2.30), gam)
            slew = torch.where(h2 & (mvm > 0), slew.clamp_min(0.045), slew) * mvm

    # ---- MV limits (ulo, uhi) & commissioning operating point (un0, v0)
    ulo = torch.full((m, NMV), ULO, dtype=F, device=dev)
    uhi = torch.full((m, NMV), UHI, dtype=F, device=dev)
    u_margin_vec = torch.full((m,), U_MARGIN, dtype=F, device=dev)

    if family == "boundary_park":
        full_stroke = r.bern(0.50, m)[:, None]
        lo_hard = r.bern(0.50, m)[:, None]
        ulo = torch.where(full_stroke | lo_hard, torch.zeros_like(ulo), U(m, NMV, lo=0.05, hi=0.20))
        uhi = torch.where(full_stroke | ~lo_hard, torch.ones_like(uhi), U(m, NMV, lo=0.80, hi=0.95))
        un0 = ulo + (uhi - ulo) * U(m, NMV, lo=0.25, hi=0.75)
    elif family == "turndown":
        ulo = torch.full((m, NMV), 0.02, dtype=F, device=dev)
        uhi = torch.full((m, NMV), 0.95, dtype=F, device=dev)
        u_margin_vec = torch.full((m,), U_MARGIN_TURNDOWN, dtype=F, device=dev)
        start_td = r.bern(0.50, m)[:, None]
        un0 = torch.where(start_td, U(m, NMV, lo=0.06, hi=0.24), U(m, NMV, lo=0.50, hi=0.78))
    elif family == "constraint_conflict_cascade":
        un0 = U(m, NMV, lo=0.40, hi=0.65)
    else:
        un0 = U(m, NMV, lo=0.30, hi=0.70)

    ue0 = valve_flow(un0, gam, mvm)
    dlev = (
        torch.cat((U(m, ND, lo=-1.0, hi=1.0), U(m, NQ, lo=-0.5, hi=0.5)), 1) * dact
        if NDQ > 0
        else torch.zeros(m, 0, dtype=F, device=dev)
    )
    base = (K * torch.cat((ue0, dlev), 1)[:, None, :]).sum(-1)

    # Choose commissioning v0 respecting output curves
    v0 = torch.where(rst, base, U(m, NCV, lo=0.30, hi=0.70))
    if family == "strong_nonlinear":
        # High-purity asymmetric_exp pinch start
        is_exp = curve_kind == CURVE_ASYMMETRIC_EXP
        y_exp0 = torch.where(wa < 0, U(m, NCV, lo=0.75, hi=0.92), U(m, NCV, lo=0.08, hi=0.25))
        v_exp0, _ = output_curve_inv(y_exp0, wa, curve_kind, wb, wc, curve_br)
        v0 = torch.where(is_exp, v_exp0.clamp(0.05, 0.95), v0)

        # Gain reversal near-fold start: |v0 - v*| in [0.11, 0.24] strictly inside [0.06, 0.94]
        is_rev = curve_kind == CURVE_GAIN_REVERSAL
        dist_f = U(m, NCV, lo=0.11, hi=0.23)
        # Flip branch if wb + br*dist would exit [0.06, 0.94]
        v_try = wb + curve_br * dist_f
        curve_br = torch.where(is_rev & ((v_try < 0.06) | (v_try > 0.94)), -curve_br, curve_br)
        v_rev0 = wb + curve_br * dist_f
        v0 = torch.where(is_rev, v_rev0, v0)

        # pH sigmoid start away from flat extremes
        is_ph = curve_kind == CURVE_PH_SIGMOID
        v_ph0 = (wb + r.sign(m, NCV) * U(m, NCV, lo=0.05, hi=0.22)).clamp(0.08, 0.92)
        v0 = torch.where(is_ph, v_ph0, v0)

    # For integrable zone & open-loop unstable rows, anchor commissioning equilibrium in `vc`
    vc = torch.where(iz_mask | (lam > 0), v0, vc)
    bias = torch.where(integ > 0, -base - lam * (v0 - vc), v0 - base) * prc

    tmp_curve = dict(wa=wa, wb=wb, wc=wc, curve_kind=curve_kind, curve_br=curve_br)
    yc = _h(v0, tmp_curve)

    # Zone limits
    gap_z = bandf * (LU(m, NCV, lo=2.5, hi=12.0) if family == "safety_trip_unstable" else LU(m, NCV, lo=3.0, hi=40.0))
    side_z = U(m, NCV)
    inf = torch.full((m, NCV), math.inf, dtype=F, device=dev)
    if family == "boundary_park":
        # Prefer one-sided zone limits in boundary_park
        is_one = (ro["bp_sub"][:, None] == 0) | r.bern(0.65, m, NCV)
        lo_only = r.bern(0.50, m, NCV)
        lo = torch.where((zon > 0) & torch.where(is_one, lo_only, side_z < 0.65), yc - gap_z, -inf)
        hi = torch.where((zon > 0) & torch.where(is_one, ~lo_only, side_z >= 0.35), yc + gap_z * U(m, NCV, lo=0.8, hi=1.2), inf)
    else:
        lo = torch.where((zon > 0) & (side_z < 0.65), yc - gap_z, -inf)
        hi = torch.where((zon > 0) & (side_z >= 0.35), yc + gap_z * U(m, NCV, lo=0.8, hi=1.2), inf)

    # Wide buffer zone for integrable zone CVs: [y0 - U(0.18, 0.35), y0 + U(0.18, 0.35)] clamped to [0.05, 0.95]
    iz_lo = (yc - U(m, NCV, lo=0.18, hi=0.35)).clamp(0.05, 0.95)
    iz_hi = (yc + U(m, NCV, lo=0.18, hi=0.35)).clamp(0.05, 0.95)
    iz_lo = torch.minimum(iz_lo, yc - 3.0 * bandf)
    iz_hi = torch.maximum(iz_hi, yc + 3.0 * bandf)
    lo = torch.where(iz_mask, iz_lo, lo)
    hi = torch.where(iz_mask, iz_hi, hi)

    p: dict[str, torch.Tensor] = dict(
        nm=nm.to(F),
        trk=trk,
        zon=zon,
        dvr=dvr,
        prc=prc,
        mvm=mvm,
        dact=dact,
        uact=uact,
        dvsel=dvsel.to(F),
        link=link,
        rst=rstf,
        spr=spr.to(F),
        stock=stock,
        iz=iz_mask.to(F),
        K=K,
        p1r=p1r,
        p1i=p1i,
        p2r=p2r,
        p2i=p2i,
        beta=beta,
        first=first,
        dead=dead,
        integ=integ,
        tint=tint,
        lam=lam,
        vc=vc,
        nlag=nlag,
        tlag=tlag,
        wa=wa,
        wb=wb,
        wc=wc,
        curve_kind=curve_kind,
        curve_br=curve_br,
        bias=bias,
        bandf=bandf,
        sband=sband,
        disp_lo=disp_lo,
        disp_hi=disp_hi,
        gam=gam,
        aa=aa,
        slew=slew,
        c_seat=c_seat,
        warp=warp,
        jload=jload,
        uref=uref,
        kap=kap,
        dlev=dlev,
        lo=lo,
        hi=hi,
        cvw=draw_priority(r, trk, rstf),
        dt=ro["dt"],
        T=Tp,
        rth=rth,
        store=store,
        arch=arch.to(F),
        linear=linear.to(F),
        u_margin=u_margin_vec,
        u_peak=torch.zeros(m, NMV, dtype=F, device=dev),
        **units,
    )
    if family == "boundary_park":
        p["bp_sub"] = ro["bp_sub"].to(F)

    # Valve friction capped by effective seat stiction rule: max |G| * fs_eff <= STICK_MAX
    G, both = scaled_gains(p, un0 * mvm, v0)
    seat_fac = 1.0 + c_seat * torch.exp(-un0.clamp_min(0.0) / 0.12)
    p["fcap"] = 0.5 * STICK_MAX / ((G.abs() * both).amax(1).clamp_min(1e-9) * seat_fac)
    if family == "turndown":
        fs_raw = U(m, NMV, lo=0.012, hi=0.040) * mvm
        p["fs"] = torch.minimum(fs_raw, p["fcap"] * 1.6)  # still <= 0.8 * STICK_MAX
        p["fd"] = p["fs"] * U(m, NMV, lo=0.25, hi=0.80)
    elif family == "split_range_cascade":
        fs_raw = torch.where(r.bern(0.75, m, NMV), U(m, NMV, lo=0.008, hi=0.032), torch.zeros(m, NMV, dtype=F, device=dev)) * mvm
        p["fs"] = torch.minimum(fs_raw, p["fcap"] * 1.4)
        p["fd"] = p["fs"] * U(m, NMV, lo=0.35, hi=0.90)
    else:
        fs_raw = torch.where(r.bern(0.40, m, NMV) & ~lin1, U(m, NMV, lo=0.002, hi=0.020), torch.zeros(m, NMV, dtype=F, device=dev)) * mvm
        p["fs"] = torch.minimum(fs_raw, p["fcap"])
        p["fd"] = p["fs"] * U(m, NMV, lo=0.30, hi=1.00)

    tgt = _h(v0, p) * trk
    p["ulo"], p["uhi"] = ulo, uhi
    p["rtgt"] = tgt.clone()
    p["mech"] = torch.zeros(m, dtype=F, device=dev)
    p["tlo"], p["thi"] = 0.03 * trk, 1.0 - 0.03 * trk
    # Published gain sign: 0.0 on any MV paired to a non-monotonic gain_reversal (curve_kind == 2) row!
    raw_psign = torch.sign((K[:, :, :NMV] * link).sum(1)) * mvm
    paired_ck = (link * curve_kind[:, :, None].to(F)).sum(1).round().long()
    p["psign"] = torch.where(paired_ck == CURVE_GAIN_REVERSAL, torch.zeros_like(raw_psign), raw_psign)
    p["zal"] = torch.zeros_like(tgt)

    if multi and family == "standard_v2":
        can = (mvm > 0) & ~spr & (torch.gather(integ, 1, inv[:, :NMV]) == 0) & (torch.gather(iz_mask, 1, inv[:, :NMV]) == False)  # noqa: E712
        nc = can.sum(1)
        nh = torch.minimum((ro["hs"] * nc.to(F)).ceil().long(), (nc - 1).clamp_min(0))
        p["hid"] = ((torch.argsort(torch.argsort(U(m, NMV) + 10.0 * (~can).to(F), -1), -1) < nh[:, None]) & can).to(F)

    return derive(p), tgt, ro


def _paired_ok(r: Rng, p: Mapping[str, torch.Tensor], info: Mapping[str, torch.Tensor], ok: torch.Tensor) -> torch.Tensor:
    _, NMV, _, _, _, _ = sizes(p)
    eye = torch.eye(NMV, dtype=F, device=r.dev)
    lam = rga(p, torch.where(ok[:, None, None], info["G"], eye))
    return (lam >= RGA_MIN).all(-1) | r.bern(0.03, lam.shape[0])


def draw_start(
    r: Rng,
    n: int,
    *,
    rounds: int = 80,
    cand: int = 4,
    dims: tuple[int, int, int, int] = (12, 5, 2, 2),
    family: str = "standard_v2",
    stock_p: Optional[float] = None,
    iz_p: Optional[float] = None,
    shape: Optional[dict[str, Any]] = None,
    family_opts: Optional[dict[str, Any]] = None,
    logical_dims: Optional[tuple[int, int, int, int]] = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
    """Rejection-sample `n` 100%-operable commissioning plants while preserving root distributions."""
    p, tgt, ro = draw_plant(
        r,
        n,
        dims=dims,
        family=family,
        stock_p=stock_p,
        iz_p=iz_p,
        shape=shape,
        family_opts=family_opts,
        logical_dims=logical_dims,
    )
    ok, info = operable_interior(p, tgt)
    ok = ok & _paired_ok(r, p, info, ok)
    for _ in range(rounds):
        bad = (~ok).nonzero().flatten()
        if bad.numel() == 0:
            break
        nb, rb = bad.numel(), r.sub(bad, repeat=cand)
        ro_b = {q: v[bad].repeat_interleave(cand) for q, v in ro.items()}
        opts_b = None
        if family_opts:
            opts_b = {}
            for k_o, v_o in family_opts.items():
                if isinstance(v_o, torch.Tensor) and v_o.shape[0] == n:
                    opts_b[k_o] = v_o[bad].repeat_interleave(cand)
                else:
                    opts_b[k_o] = v_o
        pn, tn, _ = draw_plant(
            rb,
            nb * cand,
            ro_b,
            dims,
            family=family,
            stock_p=stock_p,
            iz_p=iz_p,
            family_opts=opts_b,
            logical_dims=logical_dims,
        )
        okc, infc = operable_interior(pn, tn)
        okc = (okc & _paired_ok(rb, pn, infc, okc)).view(nb, cand)
        pick = torch.arange(nb, device=r.dev) * cand + okc.to(F).argmax(1)
        for key in p:
            p[key][bad] = pn[key][pick]
        tgt[bad] = tn[pick]
        for key in info:
            info[key][bad] = infc[key][pick]
        ok[bad] = okc.any(1)
    if not bool(ok.all()):
        raise RuntimeError(f"{int((~ok).sum())} of {n} plants in family {family!r} found no operable start")
    return p, tgt, info


# ---------------------------------------------------------------- settling, lineout, & events
def settling(p: Mapping[str, torch.Tensor], *, family: str = "standard_v2") -> torch.Tensor:
    if family == "long_delay_rhp":
        _, NMV, _, _, _, _ = sizes(p)
        dd_eff = (p["dead"][:, :, :NMV] * p["link"]).sum(1).amax(-1)
        return (2.0 * (p["T"] + dd_eff)).clamp(60.0, 260.0)
    return (2.0 * p["T"] * (1.0 + p["rth"])).clamp(30.0, 200.0)


def lineout(p: Mapping[str, torch.Tensor], prev: Mapping[str, torch.Tensor], info: Mapping[str, torch.Tensor], ramp: torch.Tensor, family: str = "standard_v2") -> torch.Tensor:
    travel = ((info["un"] - prev["un"]).abs() / p["slew"] * p["mvm"]).amax(-1)
    return ramp + TRAVEL * travel + SETTLE * settling(p, family=family)


def cause_of(p: Mapping[str, torch.Tensor], tgt: torch.Tensor, q: Mapping[str, torch.Tensor], tq: torch.Tensor) -> dict[str, torch.Tensor]:
    mu = (q["ulo"] != p["ulo"]) | (q["uhi"] != p["uhi"])
    mz = (q["lo"] != p["lo"]) | (q["hi"] != p["hi"])
    return dict(dlev=q["dlev"] - p["dlev"], tgt=tq - tgt, mu=mu, ulo=q["ulo"], uhi=q["uhi"], mz=mz, lo=q["lo"], hi=q["hi"])


def with_cause(p: Mapping[str, torch.Tensor], tgt: torch.Tensor, c: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    q = dict(p)
    q["dlev"] = p["dlev"] + c["dlev"]
    q["ulo"] = torch.where(c["mu"], c["ulo"], p["ulo"])
    q["uhi"] = torch.where(c["mu"], c["uhi"], p["uhi"])
    q["lo"] = torch.where(c["mz"], c["lo"], p["lo"])
    q["hi"] = torch.where(c["mz"], c["hi"], p["hi"])
    return q, tgt + c["tgt"]


def point(p: Mapping[str, torch.Tensor], tgt: torch.Tensor):
    ok1, inf1 = operable_interior(p, tgt)
    rt1 = torch.where(p["trk"] > 0, tgt, p["rtgt"])
    zal1 = torch.zeros_like(tgt)
    if bool(ok1.all()):
        return ok1, inf1, rt1, zal1
    # Short-circuit: run expensive constrained box-QP ONLY on episodes failing interior operability (~ok1)!
    idx = (~ok1).nonzero().flatten()
    p_sub = {key: v[idx] for key, v in p.items()}
    ok2_s, inf2_s, rt2_s, zal2_s = check_constrained_or_parked(p_sub, tgt[idx])
    ok_out = ok1.clone()
    ok_out[idx] = ok2_s
    inf_out = {}
    for key, v1 in inf1.items():
        v_o = v1.clone()
        v_o[idx] = inf2_s[key]
        inf_out[key] = v_o
    rt_out = rt1.clone()
    rt_out[idx] = rt2_s
    zal_out = zal1.clone()
    zal_out[idx] = zal2_s
    return ok_out, inf_out, rt_out, zal_out


def draw_move(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    menu: Optional[Menu] = None,
    turn: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, NMV, _, _, NDQ, _ = sizes(p)
    m, dev = tgt.shape[0], tgt.device
    trk, ig = p["trk"] > 0, p["integ"] > 0
    vt, _ = _hinv(tgt, p)
    vt = torch.where(trk, vt, torch.zeros_like(vt))
    hp = _hprime(vt, p).abs().clamp_min(1e-3)
    b = p["bandf"]
    zero = torch.zeros_like(vt)
    rst = p["rst"] > 0
    stay = (r.bern(0.40, m)[:, None] & r.bern(0.50, m, NMV)) | ((p["spr"] > 0) & r.bern(0.75, m, NMV))
    away = torch.zeros_like(trk)
    if "unit" in p:
        loc = r.bern(LOCAL_P, m)[:, None]
        u_pick = (r.one_of(trk).to(F) * p["unit"]).sum(1, keepdim=True)
        away = loc & (p["unit"] != u_pick)
        stay = stay | (loc & (p["unitc"][:, :NMV] != u_pick))
    u_target = p["ulo"] + (p["uhi"] - p["ulo"]) * r.u(m, NMV, lo=0.12, hi=0.88)
    d0 = torch.where(stay, torch.zeros_like(p["mvm"]), valve_flow(u_target, p["gam"], p["mvm"]) - info["ue"]) * p["mvm"]
    dA = (p["K"][:, :, :NMV] * d0[:, None, :]).sum(-1)
    lev_v, _ = _hinv(r.u(m, tgt.shape[1], lo=0.15, hi=0.85), p)
    dA = torch.where(ig, torch.where(r.bern(0.50, m, tgt.shape[1]), lev_v - vt, zero), dA)
    mv_size = 1.0 if menu is None else float(menu.move)
    step = (
        mv_size
        * torch.where(p["stock"] > 0, p["sband"], b)
        * torch.where(rst, r.u(m, tgt.shape[1], lo=1.0, hi=4.0), r.u(m, tgt.shape[1], lo=2.0, hi=25.0))
        * r.sign(m, tgt.shape[1])
        / hp
    )
    few = ((r.bern(0.40, m)[:, None] & r.bern(0.60, m, tgt.shape[1])) | (rst & r.bern(0.75, m, tgt.shape[1]))) & ~r.one_of(trk & ~away)
    dB = torch.where(few, zero, step)
    isA = r.bern(0.50, m)
    if turn is not None and menu is not None:
        can = trk & ~rst & ~away
        nth = can.long().cumsum(1) - 1
        alone = r.bern(float(menu.turn), m) if float(menu.turn) < 1.0 else torch.ones_like(isA)
        dB = torch.where(alone[:, None], torch.where(can & (nth == (turn % can.sum(1).clamp_min(1))[:, None]), step, zero), dB)
        isA = isA & ~alone
    dvt = torch.where(isA[:, None], dA, dB) * p["trk"] * (~away).to(F)
    s = reach(p, info, tgt, dvt, torch.zeros(m, NDQ, dtype=F, device=dev))
    size = (dvt.abs() * hp / b).amax(-1)
    s = torch.where(isA, torch.minimum(s * r.u(m, lo=0.30, hi=1.0), mv_size * r.logu(m, lo=6.0, hi=40.0) / size.clamp_min(1e-9)), s).clamp_max(1.0) * 0.98
    return torch.where(trk, _h(vt + s[:, None] * dvt, p), zero), s * size


def draw_load(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    measured: torch.Tensor,
    menu: Optional[Menu] = None,
    *,
    shock: bool = False,
    same_sign_dd: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, NMV, ND, _, NDQ, _ = sizes(p)
    m, dev = tgt.shape[0], tgt.device
    if NDQ == 0:
        return p["dlev"], torch.zeros(m, dtype=F, device=dev)
    isd = (torch.arange(NDQ, device=dev) < ND)[None]
    typ = torch.where(measured[:, None], isd, ~isd) & (p["dact"] > 0)
    sel = torch.where(r.bern(0.60, m)[:, None], r.one_of(typ), typ)
    if menu is not None and menu.joint > 0:
        sel = torch.where(r.bern(menu.joint, m)[:, None], p["dact"] > 0, sel)
    if shock:
        # Pure unmeasured step-load shock (4-12 bands open-loop, zero SP change); optional co-directional double-kick
        u_typ = (~isd) & (p["dact"] > 0)
        sel = torch.where(r.bern(0.55, m)[:, None], r.one_of(u_typ), u_typ)
        mag = r.u(m, NDQ, lo=0.55, hi=1.50)
        away_dir = torch.where(p["dlev"] > 0.25, -torch.ones_like(p["dlev"]), torch.where(p["dlev"] < -0.25, torch.ones_like(p["dlev"]), r.sign(m, NDQ)))
        dd_pos = torch.where(sel, (p["dlev"] + away_dir * mag).clamp(-1.0, 1.0) - p["dlev"], torch.zeros_like(p["dlev"]))
        dd_neg = torch.where(sel, (p["dlev"] - away_dir * mag).clamp(-1.0, 1.0) - p["dlev"], torch.zeros_like(p["dlev"]))

        def _score_dd(dd_cand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            s_c = reach(p, info, tgt, torch.zeros_like(tgt), dd_cand)
            kd_c = (p["K"][:, :, NMV:] * dd_cand[:, None, :]).sum(-1)
            rate_c = torch.where(p["integ"] > 0, 100.0 / p["tint"], torch.ones_like(kd_c))
            eff_c = (kd_c.abs() * rate_c * _hprime(info["v"], p).abs() / p["bandf"] * p["trk"]).amax(-1)
            return s_c, eff_c

        s_p, eff_p = _score_dd(dd_pos)
        s_n, eff_n = _score_dd(dd_neg)
        use_neg = (s_n.clamp_max(1.0) * eff_n) > (s_p.clamp_max(1.0) * eff_p)
        dd_primary = torch.where(use_neg[:, None], dd_neg, dd_pos)
        s_primary = torch.where(use_neg, s_n, s_p)
        eff_primary = torch.where(use_neg, eff_n, eff_p)

        is_kick = torch.zeros(m, dtype=torch.bool, device=dev)
        if same_sign_dd is not None:
            has_prev = same_sign_dd.abs() > 1e-6
            follow = torch.where(has_prev, same_sign_dd.sign() * r.u(m, NDQ, lo=0.35, hi=0.90), torch.zeros_like(p["dlev"]))
            cand_same = (p["dlev"] + follow).clamp(-1.0, 1.0) - p["dlev"]
            s_k, eff_k = _score_dd(cand_same)
            use_same = has_prev.any(-1) & (s_k.clamp_max(1.0) * eff_k >= LOAD_MIN)
            dd = torch.where(use_same[:, None], cand_same, dd_primary)
            s = torch.where(use_same, s_k, s_primary)
            eff = torch.where(use_same, eff_k, eff_primary)
            is_kick = use_same
        else:
            dd, s, eff = dd_primary, s_primary, eff_primary

        # Scale cleanly into [4.0, 12.0] bands (primary) or [2.5, 8.0] (co-directional second kick), within 0.96*reach
        target_bands = torch.where(is_kick, r.u(m, lo=2.5, hi=8.0), r.u(m, lo=4.0, hi=12.0))
        s = torch.minimum(s * 0.96, target_bands / eff.clamp_min(1e-9)).clamp_max(1.0)
        return p["dlev"] + s[:, None] * dd, s * eff
    dd = torch.where(sel, r.u(m, NDQ, lo=-1.0, hi=1.0) - p["dlev"], torch.zeros_like(p["dlev"]))
    s = reach(p, info, tgt, torch.zeros_like(tgt), dd)
    kd = (p["K"][:, :, NMV:] * dd[:, None, :]).sum(-1)
    rate = torch.where(p["integ"] > 0, 100.0 / p["tint"], torch.ones_like(kd))
    eff = (kd.abs() * rate * _hprime(info["v"], p).abs() / p["bandf"] * p["trk"]).amax(-1)
    s = torch.minimum(s * 0.98, (1.0 if menu is None else float(menu.step)) * r.u(m, lo=3.0, hi=25.0) / eff.clamp_min(1e-9)).clamp_max(1.0)
    return p["dlev"] + s[:, None] * dd, s * eff


def draw_excursion(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    *,
    boundary_park: bool = False,
    fallback_mode: int = 0,
):
    """Draw a verified constrained or boundary-parked steady point."""
    NCV, NMV, _, _, _, _ = sizes(p)
    m, dev = tgt.shape[0], tgt.device
    mvm, g = p["mvm"], p["gam"]
    trk, ig = p["trk"] > 0, p["integ"] > 0
    spr, rst = p["spr"] > 0, p["rst"] > 0
    # In boundary_park, prefer non-spare MVs for over_setpoint and MVs with 0% or 100% hard limits
    if boundary_park:
        non_spr = (mvm > 0) & (~spr if fallback_mode == 2 else torch.ones_like(spr))
        has_hard = non_spr & ((p["ulo"] <= 1e-6) | (p["uhi"] >= 1.0 - 1e-6))
        cand_mv = torch.where(has_hard.any(1, keepdim=True), has_hard, torch.where(non_spr.any(1, keepdim=True), non_spr, mvm > 0))
        j1 = r.one_of(cand_mv).to(F)
        pick = lambda a_: (a_ * j1).sum(-1)  # noqa: E731
        has_lo0 = pick(p["ulo"]) <= 1e-6
        has_hi1 = pick(p["uhi"]) >= 1.0 - 1e-6
        up_dir = torch.where(has_lo0 & ~has_hi1, torch.zeros(m, dtype=torch.bool, device=dev), torch.where(has_hi1 & ~has_lo0, torch.ones(m, dtype=torch.bool, device=dev), r.bern(0.5, m)))
    else:
        j1 = r.one_of(mvm > 0).to(F)
        pick = lambda a_: (a_ * j1).sum(-1)  # noqa: E731
        up_dir = r.bern(0.5, m)

    both = _balance_mask(p)[:, :, None] & (mvm > 0)[:, None, :]
    gj = ((info["G"].abs() * both).amax(1) * j1).sum(-1)
    delta_raw = r.logu(m, lo=3.0, hi=20.0 if boundary_park else 45.0) / gj.clamp_min(1e-6)
    delta = delta_raw.clamp(0.005 if boundary_park else 0.02, 0.30)
    lim = torch.where(up_dir, pick(p["uhi"]), pick(p["ulo"]))
    q_lim = valve_flow(lim[:, None].expand(m, NMV), g, mvm)
    q_lim_j = pick(q_lim)
    # Push linearly in flow-space past q_lim so even lim == 0.0 or 1.0 produces a strict outward KKT push!
    dq_push = torch.where(up_dir, delta, -delta)
    q_virtual_j = q_lim_j + dq_push

    zcan = (p["zon"] > 0) & (p["integ"] == 0) & (torch.isfinite(p["lo"]) | torch.isfinite(p["hi"])) & (p["K"][:, :, :NMV] != 0).any(-1)
    if boundary_park:
        if fallback_mode == 1:
            # Prefer economic resting push when spare MV exists, else over_setpoint
            kind = torch.where(spr.any(-1), torch.full((m,), 5, dtype=torch.long, device=dev), torch.zeros(m, dtype=torch.long, device=dev))
        elif fallback_mode == 2:
            # Force direct over_setpoint on a non-spare tracked MV (bypasses any zone limit blocking a spare MV)
            kind = torch.zeros(m, dtype=torch.long, device=dev)
        else:
            bp_sub = p["bp_sub"].long() if "bp_sub" in p else torch.ones(m, dtype=torch.long, device=dev)
            # sub 0 -> push (5), sub 1 -> over_setpoint (0) or over_load (1), sub 2 -> mix
            kind = torch.where(
                (bp_sub == 0) & spr.any(-1),
                torch.full((m,), 5, dtype=torch.long, device=dev),
                torch.where(bp_sub == 1, torch.where((p["dact"].sum(-1) > 0) & r.bern(0.45, m), torch.ones(m, dtype=torch.long, device=dev), torch.zeros(m, dtype=torch.long, device=dev)), r.cat(m, (0.45, 0.25, 0.0, 0.30, 0.0))),
            )
            kind = torch.where((kind == 3) & ~zcan.any(-1), torch.zeros_like(kind), kind)
    else:
        kind = r.cat(m, EXC_KIND_P)
        kind = torch.where((kind == 1) & (p["dact"].sum(-1) == 0), torch.zeros_like(kind), kind)
        kind = torch.where((kind == 3) & ~zcan.any(-1), torch.zeros_like(kind), kind)
        kind = torch.where(spr.any(-1) & r.bern(PUSH_P, m), torch.full_like(kind, 5), kind)

    q = dict(p)
    # ---- 0: over_setpoint (works cleanly at u=0.0 and u=1.0 via virtual flow shift)
    ue_c = torch.where(j1 > 0, q_virtual_j[:, None], info["ue"]) * mvm
    dss = (p["K"][:, :, NMV:] * p["dlev"][:, None, :]).sum(-1) + p["bias"]
    vt, _ = _hinv(tgt, p)
    v_c = torch.where(trk & ~ig & ~rst, (p["K"][:, :, :NMV] * ue_c[:, None, :]).sum(-1) + dss, vt)
    vlo, vhi = _vbounds(p)
    if boundary_park:
        # If pushing towards `up_dir` exits [vlo, vhi], try the opposite limit direction on `j1`
        out_v = ~(((v_c >= vlo) & (v_c <= vhi)) | ~trk).all(-1)
        if bool(out_v.any()):
            alt_lim = torch.where(up_dir, pick(p["ulo"]), pick(p["uhi"]))
            alt_ql = pick(valve_flow(alt_lim[:, None].expand(m, NMV), g, mvm))
            alt_qv = alt_ql + torch.where(up_dir, -delta, delta)
            ue_alt = torch.where(j1 > 0, alt_qv[:, None], info["ue"]) * mvm
            v_alt = torch.where(trk & ~ig & ~rst, (p["K"][:, :, :NMV] * ue_alt[:, None, :]).sum(-1) + dss, vt)
            v_c = torch.where(out_v[:, None], v_alt, v_c)
    v_c_cl = torch.minimum(torch.maximum(v_c, vlo), vhi)
    ok_a = torch.ones(m, dtype=torch.bool, device=dev) if boundary_park else (((v_c >= vlo) & (v_c <= vhi)) | ~trk).all(-1)
    t_a = torch.where(trk, _h(v_c_cl if boundary_park else v_c, p), torch.zeros_like(vt))

    # ---- 1: over_load
    if p["dact"].shape[1] > 0:
        ch = r.one_of(p["dact"] > 0).to(F)
        A, bal = _system(p)
        kd = (p["K"][:, :NMV, NMV:] * ch[:, None, :]).sum(-1)
        du, bad = torch.linalg.solve_ex(A, torch.where(bal, -kd, torch.zeros_like(kd))[..., None])
        duj = pick(du[..., 0] * mvm)
        s = (q_virtual_j - pick(info["ue"])) / torch.where(duj >= 0, duj.clamp_min(1e-12), duj.clamp_max(-1e-12))
        dl_b = p["dlev"] + s[:, None] * ch
        ok_b = (bad == 0) & torch.isfinite(s) & (dl_b.abs() <= 1.0).all(-1) & (s.abs() > 1e-6)
    else:
        dl_b = p["dlev"]
        ok_b = torch.zeros(m, dtype=torch.bool, device=dev)

    # ---- 2: mv_limit
    unow = pick(info["un"])
    uhi_c = torch.where((j1 > 0) & up_dir[:, None], (unow - delta)[:, None], p["uhi"])
    ulo_c = torch.where((j1 > 0) & ~up_dir[:, None], (unow + delta)[:, None], p["ulo"])
    ok_c = ((uhi_c - ulo_c) >= 0.25).all(-1)

    # ---- 3: zone_limit
    z1 = r.one_of(zcan)
    top = torch.where(torch.isfinite(p["hi"]) & torch.isfinite(p["lo"]), r.bern(0.5, m, NCV), torch.isfinite(p["hi"]))
    past = p["bandf"] * r.logu(m, NCV, lo=ZONE_PAST[0], hi=ZONE_PAST[1])
    hi_d = torch.where(z1 & top, info["y"] - past, p["hi"])
    lo_d = torch.where(z1 & ~top, info["y"] + past, p["lo"])
    ok_d = z1.any(-1) & ((hi_d - lo_d >= 4.0 * p["bandf"]) | ~z1).all(-1)

    # ---- 4: mv_out
    t_e, _ = draw_move(r, p, info, tgt)
    t_e = torch.where(ig, tgt, t_e)
    ulo_e = torch.where(j1 > 0, torch.maximum(p["ulo"], (unow - PIN)[:, None]), p["ulo"])
    uhi_e = torch.where(j1 > 0, torch.minimum(p["uhi"], (unow + PIN)[:, None]), p["uhi"])
    ok_e = ((t_e - tgt).abs() / p["bandf"] * p["trk"]).amax(-1) >= MOVE_MIN

    # ---- 5: push (economic resting push: in boundary_park pushes directly to ulo/uhi 0%/100%!)
    s1 = r.one_of(spr).to(F)
    if boundary_park:
        pick_s = lambda a_: (a_ * s1).sum(-1)  # noqa: E731
        s_lo0 = pick_s(p["ulo"]) <= 1e-6
        s_hi1 = pick_s(p["uhi"]) >= 1.0 - 1e-6
        push_hi = torch.where(s_lo0 & ~s_hi1, torch.zeros(m, dtype=torch.bool, device=dev), torch.where(s_hi1 & ~s_lo0, torch.ones(m, dtype=torch.bool, device=dev), r.bern(0.5, m)))[:, None]
        far_u = torch.where(push_hi, p["uhi"], p["ulo"])
    else:
        push_hi = r.bern(0.5, m)[:, None]
        far_u = torch.where(push_hi, p["uhi"] - U_MARGIN, p["ulo"] + U_MARGIN)
    if "unit" in p:
        s1 = ((s1 > 0) | (spr & r.bern(PUSH_MORE, m, NMV))).to(F)
        far_u = torch.where(r.bern(0.5, m, NMV), p["uhi"] - (0.0 if boundary_park else U_MARGIN), p["ulo"] + (0.0 if boundary_park else U_MARGIN))
    far_q = valve_flow(far_u, g, mvm)
    row = (p["link"][:, :, :NMV] * s1[:, None, :]).sum(-1) > 0
    v_f = info["v"] + (p["K"][:, :, :NMV] * (s1 * (far_q - info["ue"]))[:, None, :]).sum(-1)
    t_f = torch.where(row, _h(v_f, p), tgt)
    ok_f = spr.any(-1) & (torch.ones(m, dtype=torch.bool, device=dev) if boundary_park else (((v_f >= vlo) & (v_f <= vhi)) | ~row).all(-1))

    k1 = kind[:, None]
    tc = torch.where(k1 == 0, t_a, torch.where(k1 == 4, t_e, torch.where(k1 == 5, t_f, tgt)))
    q["dlev"] = torch.where(k1 == 1, dl_b, p["dlev"])
    q["ulo"] = torch.where(k1 == 2, ulo_c, torch.where(k1 == 4, ulo_e, p["ulo"]))
    q["uhi"] = torch.where(k1 == 2, uhi_c, torch.where(k1 == 4, uhi_e, p["uhi"]))
    q["lo"] = torch.where(k1 == 3, lo_d, p["lo"])
    q["hi"] = torch.where(k1 == 3, hi_d, p["hi"])
    ok = torch.stack((ok_a, ok_b, ok_c, ok_d, ok_e, ok_f), 1).gather(1, k1)[:, 0]
    okc, infc, rt, zal = check_constrained_or_parked(q, tc, allow_small_give=boundary_park)
    gone = ((infc["y"] - info["y"]).abs() / p["bandf"] * row).amax(-1) >= MOVE_MIN
    if boundary_park:
        # Must strictly park at least one valve on ulo/uhi
        parked_any = ((q["mvm"] > 0) & ((infc["un"] <= q["ulo"] + 1e-6) | (infc["un"] >= q["uhi"] - 1e-6))).any(-1)
        gone_bp = gone | (((infc["un"] - info["un"]).abs() * q["mvm"]).amax(-1) >= 0.03)
        ok = ok & parked_any & (gone_bp | (kind != 5))
    else:
        ok = ok & (gone | (kind != 5))
    q["rtgt"], q["zal"] = rt, zal
    code = torch.tensor(EXCURSIONS, device=dev)[kind]
    return q, tc, infc, code, ok & okc


# ---------------------------------------------------------------- process changes & specialized events
RESTORED = (("K",), ("p1r", "p1i", "p2r", "p2i", "beta", "dead", "tlag"), ("gam", "fs", "fd"), ("wa",))
HEAVY_TURN = (0.5, 1.5)
HEAVY_OWN = (0.4, 2.5)
HEAVY_TIME = 3.0
HEAVY_TRIES = 6
LASTING = ("K", "p1r", "p1i", "p2r", "p2i", "beta")


def turn_gains(r: Rng, p, first, at, alpha, on, rowm):
    NCV, NMV, _, _, _, _ = sizes(p)
    m = p["K"].shape[0]
    Km, K0 = p["K"][:, :, :NMV], first["K"][:, :, :NMV]
    sup = (K0 != 0) & (p["mvm"] > 0)[:, None, :] & rowm
    ue = at["ue"][:, None, :] * sup
    rms = torch.sqrt((K0 * K0 * sup).sum(-1, keepdim=True) / sup.sum(-1, keepdim=True).clamp_min(1.0))
    own = p["link"][:, :, :NMV] > 0
    sg = torch.sign((K0 * own).sum(-1))
    a, a0 = sg * (Km * own).sum(-1), (K0 * own).sum(-1).abs()

    def candidate(size_, z_):
        D = (K0 + rms * alpha[:, None, None] * size_ * z_ - Km) * sup
        D = D - (D * ue).sum(-1, keepdim=True) / (ue * ue).sum(-1, keepdim=True).clamp_min(1e-30) * ue
        d = sg * (D * own).sum(-1)
        c_s = torch.where(d < 0, (a - HEAVY_OWN[0] * a0) / (-d).clamp_min(1e-12), (HEAVY_OWN[1] * a0 - a) / d.clamp_min(1e-12)).clamp(0.0, 1.0)
        return D * torch.where(a0 > 0, c_s, torch.ones_like(c_s))[:, :, None] * on[:, None, None]

    def fine(D):
        q = dict(p)
        q["K"] = torch.cat((Km + D, p["K"][:, :, NMV:]), -1)
        G, both = scaled_gains(q, at["un"], at["v"])
        G = torch.where(torch.isfinite(G), G, torch.zeros_like(G))
        Gi, bad = torch.linalg.inv_ex(G)
        lam = torch.where(p["mvm"] > 0, (G * Gi.transpose(1, 2) * p["link"][:, :NMV, :]).sum(1), torch.ones_like(p["mvm"]))
        ok = (bad == 0) & (torch.linalg.svdvals(G)[:, -1] >= SIGMA_MIN) & ((G.abs() * both).amax((1, 2)) <= GAIN_MAX)
        return ok & ((G.abs() * both * _fs_eff(q, at["un"])[:, None, :]).amax((1, 2)) <= STICK_MAX + ON), lam

    size = r.u(m, HEAVY_TRIES, NCV, 1, lo=HEAVY_TURN[0], hi=HEAVY_TURN[1])
    z = r.normal(m, HEAVY_TRIES, NCV, NMV)
    zero = torch.zeros_like(Km)
    _, lam0 = fine(zero)
    head, out, done = None, zero, ~on
    for t_i in range(HEAVY_TRIES):
        D = candidate(size[:, t_i], z[:, t_i])
        head = D if head is None else head
        ok, lam = fine(D)
        take = ~done & ok & ((lam >= RGA_MIN) | (lam >= lam0 - 1e-12)).all(-1)
        out, done = torch.where(take[:, None, None], D, out), done | take
    for fac in (0.5, 0.25, 0.125):
        if bool(done.all()):
            break
        ok, lam = fine(fac * head)
        take = ~done & ok & ((lam >= RGA_MIN) | (lam >= lam0 - 1e-12)).all(-1)
        out, done = torch.where(take[:, None, None], fac * head, out), done | take
    return out


def change_process(r: Rng, p, alpha, base=None, menu: Optional[Menu] = None, at=None, first=None, shift=None):
    NCV, NMV, _, _, _, NU = sizes(p)
    m, dev = p["K"].shape[0], p["K"].device
    U = r.u
    q = dict(p)
    lin = p["linear"] > 0
    pick = r.bern(0.20, m, 8)
    rows_i = torch.arange(m, device=dev)
    pick[rows_i, r.randint(0, 7, m)] = True
    pw = 1.0 if menu is None else float(menu.proc)
    powr = (lambda x: x) if pw == 1.0 else (lambda x: x**pw)  # noqa: E731
    if menu is not None and menu.drop:
        allowed = torch.tensor([name not in menu.drop for name in PROCESS], device=dev)
        pick = pick & allowed[None]
        if bool(allowed.any()):
            pick[~pick.any(1), int(allowed.to(F).argmax())] = True
    hv = None
    if menu is not None and menu.heavy > 0 and at is not None and first is not None:
        hv = r.bern(float(menu.heavy), m)
    if shift is not None:
        hv = shift if hv is None else (hv | shift)
    if hv is not None:
        pick = pick & ~hv[:, None]
    act = p["prc"][:, :, None] * p["uact"][:, None, :]
    ismv = (torch.arange(NU, device=dev) < NMV)[None, None]
    cv = ((p["rst"] == 0) & (p["stock"] == 0))[:, :, None]
    rowh = torch.ones(m, NCV, 1, dtype=torch.bool, device=dev)
    mvh = torch.ones(m, NMV, dtype=torch.bool, device=dev)
    if "unit" in p:
        loc = r.bern(LOCAL_P, m)[:, None]
        u_sel = (r.one_of(p["prc"] > 0).to(F) * p["unit"]).sum(1, keepdim=True)
        rowh = (~(loc & (p["unit"] != u_sel)))[:, :, None]
        mvh = ~(loc & (p["unitc"][:, :NMV] != u_sel))
        cv = cv & rowh
    a1, a2, a3 = alpha[:, None], alpha[:, None, None], alpha[:, None, None]
    drift = powr(1.0 + a3 * U(m, NCV, NU, lo=-0.35, hi=0.35) * r.bern(0.5, m, NCV, NU).to(F))
    K = torch.where(pick[:, 0, None, None] & ismv & cv, p["K"] * drift, p["K"])
    loss = torch.ones(m, NU, dtype=F, device=dev)
    loss[rows_i, r.randint(0, NMV - 1, m)] = powr(1.0 - alpha * U(m, lo=0.20, hi=0.55))
    K = torch.where(pick[:, 1, None, None], K * loss[:, None, :], K)
    q["K"] = torch.where(pick[:, 7, None, None] & ~ismv & rowh & (p["stock"] == 0)[:, :, None], K * powr(1.0 + a3 * U(m, NCV, NU, lo=-0.30, hi=0.30)), K)
    fac = powr(torch.exp(a1 * U(m, NCV, lo=math.log(0.60), hi=math.log(1.70))))[:, :, None]
    for key in ("p1r", "p1i", "p2r", "p2i"):
        q[key] = torch.where(pick[:, 2, None, None] & cv, p[key] / fac, p[key])
    q["beta"] = torch.where(pick[:, 2, None, None] & cv, p["beta"] * fac, p["beta"])
    nd_v = (p["dead"] * powr(1.0 + a2 * U(m, NCV, NU, lo=-0.30, hi=0.50)) + a2 * r.randint(-2, 3, m, NCV, NU).to(F)).round().clamp(0, DMAX)
    q["dead"] = torch.where(pick[:, 3, None, None] & (act > 0) & cv, nd_v, p["dead"])
    q["gam"] = torch.where(pick[:, 4, None] & ~lin[:, None] & mvh, (p["gam"] * powr(torch.exp(a1 * U(m, NMV, lo=-0.22, hi=0.22)))).clamp(0.45, 2.50), p["gam"])
    is_mono = p["curve_kind"] == CURVE_MONOTONE
    q["wa"] = torch.where(pick[:, 5, None] & ~lin[:, None] & cv[:, :, 0] & is_mono, (p["wa"] + pw * a1 * U(m, NCV, lo=-0.25, hi=0.25)).clamp(-0.60, 0.60), p["wa"])
    one_mv = torch.nn.functional.one_hot(r.randint(0, NMV - 1, m), NMV).to(F) * p["mvm"] * (pick[:, 6] & ~lin)[:, None].to(F)
    fs = torch.minimum(pw * a1 * U(m, NMV, lo=0.002, hi=0.020), p["fcap"])
    q["fs"] = torch.where(one_mv > 0, torch.maximum(p["fs"], fs), p["fs"])
    q["fd"] = torch.where(one_mv > 0, torch.minimum(torch.maximum(p["fd"], fs * U(m, NMV, lo=0.30, hi=1.0)), q["fs"]), p["fd"])
    q["tlag"] = torch.where(pick[:, 7, None] & rowh[:, :, 0], (p["tlag"] * powr(torch.exp(a1 * U(m, NCV, lo=math.log(0.60), hi=math.log(1.70))))).clamp(0.5, 30.0), p["tlag"])
    if hv is not None:
        if menu is None or "gain" not in menu.drop:
            q["K"] = torch.cat((q["K"][:, :, :NMV] + turn_gains(r, p, first, at, alpha, hv, cv & rowh & (p["prc"] > 0)[:, :, None]), q["K"][:, :, NMV:]), -1)
        if menu is None or "time" not in menu.drop:
            fac_h = torch.exp(a1 * U(m, NCV, lo=-math.log(HEAVY_TIME), hi=math.log(HEAVY_TIME)))[:, :, None]
            for key in ("p1r", "p1i", "p2r", "p2i"):
                q[key] = torch.where(hv[:, None, None] & cv, first[key] / fac_h, q[key])
            q["beta"] = torch.where(hv[:, None, None] & cv, first["beta"] * fac_h, q["beta"])
    if base is not None:
        back, what = r.bern(RESTORE_P, m), r.bern(0.5, m, len(RESTORED))
        if hv is not None:
            back = back & ~hv
        what[rows_i, r.randint(0, len(RESTORED) - 1, m)] = True
        for j, keys in enumerate(RESTORED):
            for key in keys:
                v_r = torch.where(what[:, j].view(-1, *([1] * (p[key].dim() - 1))), base[key], p[key])
                q[key] = torch.where(back.view(-1, *([1] * (p[key].dim() - 1))), v_r, q[key])
    return derive(q)


def draw_grade_transition_event(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propose a reachable 15-45 band grade-transition ramp with synchronized 3-5x gain & time-constant drift."""
    NCV, NMV, _, _, _, _ = sizes(p)
    m, dev = tgt.shape[0], tgt.device
    U = r.u
    trk_free = (p["trk"] > 0) & (p["integ"] == 0) & (p["rst"] == 0)
    # Pick 1..min(3, nm) tracked rows for big target transition
    sel_count = r.randint(1, min(3, NMV), m)
    rk = torch.argsort(torch.argsort(U(m, NCV) + 10.0 * (~trk_free).to(F), -1), -1)
    sel_rows = trk_free & (rk < sel_count[:, None])

    # Move away from closer edge so |Delta y| in [0.30, 0.65] (15-45 bands) fits cleanly inside [0.06, 0.94]
    amp = (U(m, NCV, lo=0.30, hi=0.60) * alpha[:, None]).clamp(0.18, 0.65)
    amp = torch.maximum(amp, 15.0 * p["bandf"]).clamp_max(0.65)
    dir_y = torch.where(tgt > 0.50, -torch.ones_like(tgt), torch.ones_like(tgt))
    tgt1 = torch.where(sel_rows, (tgt + dir_y * amp).clamp(0.06, 0.94), tgt)

    # Synchronized 3-5x gain scaling & 2.8-4.5x time-constant scaling
    q = {k_: v_.clone() if isinstance(v_, torch.Tensor) else v_ for k_, v_ in p.items()}
    up_g = r.bern(0.50, m, NCV)
    # Scale factor exponentiated by alpha so retries gracefully soften if needed (alpha=1 gives exact [0.20,0.33] U [3.0,5.0])
    g_raw = torch.where(up_g, U(m, NCV, lo=3.0, hi=5.0), U(m, NCV, lo=0.20, hi=0.33))
    g_eff = torch.where(trk_free & (sel_rows | r.bern(0.60, m, NCV)), g_raw ** alpha[:, None], torch.ones_like(g_raw))
    Km_old = p["K"][:, :, :NMV]
    Km_scaled = Km_old * g_eff[:, :, None]
    # Mild cross-coupling rotation (+/-25% on off-paired entries, preserving paired gain sign)
    own = p["link"][:, :, :NMV] > 0
    rot = 1.0 + alpha[:, None, None] * U(m, NCV, NMV, lo=-0.25, hi=0.25) * (~own).to(F)
    Km_new = Km_scaled * rot
    Kd_new = p["K"][:, :, NMV:] * g_eff[:, :, None]
    q["K"] = torch.cat((Km_new, Kd_new), dim=2)

    # Time constant drift [0.25, 0.35] U [2.8, 4.5]
    up_t = r.bern(0.50, m, NCV)
    t_raw = torch.where(up_t, U(m, NCV, lo=2.8, hi=4.5), U(m, NCV, lo=0.25, hi=0.35))
    t_eff = torch.where(trk_free, t_raw ** alpha[:, None], torch.ones_like(t_raw))
    for key in ("p1r", "p1i", "p2r", "p2i"):
        q[key] = p[key] / t_eff[:, :, None]
    q["beta"] = p["beta"] * t_eff[:, :, None]
    q["tlag"] = (p["tlag"] * t_eff).clamp(0.5, 30.0)
    q = derive(q)

    # Choose healthy destination valve position inside interior margins and recompute per-segment `bias` EXACTLY
    lo_u = p["ulo"] + 0.08
    hi_u = p["uhi"] - 0.08
    un_dst = torch.minimum(torch.maximum(info["un"] + U(m, NMV, lo=-0.32, hi=0.32) * alpha[:, None], lo_u), hi_u) * p["mvm"]
    ue_dst = valve_flow(un_dst, q["gam"], q["mvm"])
    v1_trk, _ = _hinv(tgt1, q)
    # Zone CVs stay near commissioning interior values
    v1_zone = torch.where((p["zon"] > 0) & torch.isfinite(p["lo"]) & torch.isfinite(p["hi"]), 0.5 * (p["lo"] + p["hi"]), info["v"])
    v1 = torch.where(p["trk"] > 0, v1_trk, v1_zone)
    ku_dst = (Km_new * ue_dst[:, None, :]).sum(-1)
    kd_dst = (Kd_new * q["dlev"][:, None, :]).sum(-1)
    q["bias"] = torch.where(p["integ"] > 0, -(ku_dst + kd_dst) - p["lam"] * (v1 - p["vc"]), v1 - (ku_dst + kd_dst)) * p["prc"]

    # Choose reachable target ramp duration >= ceil(1.6 * max_valve_travel / slew) and in [60, 200]
    travel = ((un_dst - info["un"]).abs() / p["slew"].clamp_min(1e-6) * p["mvm"]).amax(-1)
    tr_min = up(1.65 * travel).long().clamp(60, 200)
    tgt_ramp = torch.maximum(r.randint(60, 200, m), tr_min).clamp(60, 220)

    # Verify full path operability & slew reachability at w in {0.25, 0.50, 0.75, 1.0}
    ok_path = check_ramp_path(p, tgt, q, tgt1, tgt_ramp)
    moved_bands = ((tgt1 - tgt).abs() / p["bandf"] * p["trk"]).amax(-1)
    ok = ok_path & (moved_bands >= 8.0)
    return q, tgt1, tgt_ramp, ok


def draw_branch_flip_event(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    tgt: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Explicitly flip `curve_br -> -curve_br` on a `curve_kind == 2` (gain_reversal) tracked row."""
    m = tgt.shape[0]
    is_rev = (p["curve_kind"] == CURVE_GAIN_REVERSAL) & (p["trk"] > 0)
    pick_r = r.one_of(is_rev)
    q = dict(p)
    new_br = torch.where(pick_r, -p["curve_br"], p["curve_br"])
    q["curve_br"] = new_br
    # Mirror latent state across fold v* = wb into the opposite branch
    v_cur, _ = _hinv(tgt, p)
    dist_new = r.u(m, tgt.shape[1], lo=0.11, hi=0.25)
    v_new = torch.where(pick_r, (p["wb"] + new_br * dist_new).clamp(0.06, 0.94), v_cur)
    tgt_new = torch.where(pick_r, _h(v_new, q), tgt)
    ok_op, _ = operable_interior(q, tgt_new)
    return q, tgt_new, pick_r.any(1) & ok_op


def event_kinds(r: Rng, p: Mapping[str, torch.Tensor], spread: float = 0.8, menu: Optional[Menu] = None) -> torch.Tensor:
    _, _, ND, _, NDQ, _ = sizes(p)
    m, dev = p["K"].shape[0], p["K"].device
    q = torch.tensor(EVENT_P, dtype=F, device=dev)[None] * torch.exp(spread * r.normal(m, len(EVENT_P)))
    q = q / q.sum(-1, keepdim=True)
    has = torch.ones(m, len(EVENT_P), dtype=F, device=dev)
    has[:, LOAD] = (p["dact"][:, ND:].sum(-1) > 0).to(F) if NDQ > ND else torch.zeros(m, dtype=F, device=dev)
    has[:, DV] = (p["dact"][:, :ND].sum(-1) > 0).to(F) if ND > 0 else torch.zeros(m, dtype=F, device=dev)
    has[:, LIMIT] = (p["zon"].sum(-1) > 0).to(F)
    has[:, PRIO] = ((p["trk"] * (1.0 - p["rst"])).sum(-1) > 1).to(F)
    lost = (q * (1.0 - has)).sum(-1)
    q = q * has
    q[:, SP] = q[:, SP] + lost
    if menu is not None:
        w = torch.ones(len(EVENT_P), dtype=F, device=dev)
        w[SP], w[DV], w[LOAD], w[PROC], w[BOTH] = menu.rate[0], menu.rate[1], menu.rate[2], menu.rate[3], min(menu.rate[0], menu.rate[3])
        w[LIMIT] = w[PRIO] = menu.rate[4]
        for name in menu.drop:
            if name in EVENTS[: len(EVENT_P)]:
                w[EVENTS.index(name)] = 0.0
        q = q * w[None]
    return q


def pacing(mix: torch.Tensor, menu: Menu) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dens = mix.sum(-1)
    none = dens <= 0
    mix = torch.where(none[:, None], torch.nn.functional.one_hot(torch.tensor(SP, device=mix.device), mix.shape[1]).to(mix)[None], mix)
    return mix, (menu.pace * dens).clamp_min(1e-9), none | (menu.pace <= 0)


def draw_event(
    r: Rng,
    p,
    info,
    tgt,
    kind,
    alpha,
    base=None,
    menu=None,
    turn=None,
    first=None,
    shift=None,
    *,
    shock: bool = False,
    same_sign_dd: Optional[torch.Tensor] = None,
):
    _, NMV, _, _, _, _ = sizes(p)
    m = tgt.shape[0]
    k1 = kind[:, None]
    is_pr = (kind == PROC) | (kind == BOTH)
    pc = change_process(r, p, alpha, base, menu, info, first, shift)
    q = {key: (torch.where(is_pr.view(-1, *([1] * (v.dim() - 1))), pc[key], v) if pc[key] is not v else v) for key, v in p.items()}
    ok1, inf1 = operable_interior(q, tgt)
    if menu is not None and menu.proc > 1.0:
        dss = (q["K"][:, :, NMV:] * q["dlev"][:, None, :]).sum(-1) + q["bias"]
        yh = _h((q["K"][:, :, :NMV] * info["ue"][:, None, :]).sum(-1) + dss, q)
        free = (q["trk"] > 0) & (q["integ"] == 0) & (q["rst"] == 0)
        tgt0 = tgt
        for lm in (0.5, 1.0):
            t2 = torch.where(free, (tgt0 + lm * (yh - tgt0)).clamp(0.04, 0.96), tgt0)
            ok2, inf2 = operable_interior(q, t2)
            take = is_pr & ~ok1 & ok2
            tgt = torch.where(take[:, None], t2, tgt)
            inf1 = {key: torch.where(take.view(-1, *([1] * (v.dim() - 1))), inf2[key], v) for key, v in inf1.items()}
            ok1 = ok1 | take
    inf1 = {key: torch.where(ok1.view(-1, *([1] * (v.dim() - 1))), v, info[key]) for key, v in inf1.items()}
    tn, size = draw_move(r, q, inf1, tgt, menu, turn)
    is_sp = (kind == SP) | (kind == BOTH)
    big = ok1 & (~is_sp | (size >= MOVE_MIN * (1.0 if menu is None else min(1.0, menu.move))))
    tn = torch.where(is_sp[:, None], tn, tgt)
    is_ld = (kind == LOAD) | (kind == DV)
    dl, eff = draw_load(r, q, inf1, tgt, kind == DV, menu, shock=shock, same_sign_dd=same_sign_dd)
    big = big & (~is_ld | (eff >= LOAD_MIN * (1.0 if menu is None else min(1.0, menu.step))))
    q["dlev"] = torch.where(is_ld[:, None], dl, q["dlev"])
    q["cvw"] = torch.where(k1 == PRIO, draw_priority(r, p["trk"], p["rst"], prob=1.0), p["cvw"])

    y, b = inf1["y"], q["bandf"]
    lo_n = y - b * r.logu(m, tgt.shape[1], lo=1.5, hi=40.0)
    hi_n = y + b * r.logu(m, tgt.shape[1], lo=1.5, hi=40.0)
    here = (k1 == LIMIT) & (p["iz"] == 0)
    if "unit" in p:
        u_z = (r.one_of(p["zon"] > 0).to(F) * p["unit"]).sum(1, keepdim=True)
        here = here & (~r.bern(LOCAL_P, m)[:, None] | (p["unit"] == u_z))
    q["lo"] = torch.where(here & torch.isfinite(p["lo"]), lo_n, p["lo"])
    q["hi"] = torch.where(here & torch.isfinite(p["hi"]), hi_n, p["hi"])
    return q, tn, big


# ---------------------------------------------------------------- field layer & periodic disturbance
def draw_field(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    info: Mapping[str, torch.Tensor],
    *,
    family: str = "standard_v2",
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Generate field disturbances (OU wander, 3-harmonic periodic, smooth periodic pulse) & instruments.

    Returns `(field_dict, u_peak)` where `u_peak (B, NMV)` is the reserved valve stroke peak for periodic channels.
    """
    NCV, NMV, ND, NQ, NDQ, _ = sizes(p)
    m, dev = p["K"].shape[0], p["K"].device
    U, LU = r.u, r.logu
    z = lambda *s: torch.zeros(m, *s, dtype=F, device=dev)  # noqa: E731
    inten = torch.where(r.bern(0.25, m), z(), U(m))
    if family == "periodic_disturbance":
        inten = U(m, lo=0.50, hi=1.00)

    c: dict[str, torch.Tensor] = {}
    u_peak = z(NMV)
    if NDQ > 0:
        a = torch.exp(-1.0 / LU(m, NDQ, lo=100.0 if family == "periodic_disturbance" else 20.0, hi=600.0))
        A, bal = _system(p)
        du, bad = torch.linalg.solve_ex(A, torch.where(bal[:, :, None], p["K"][:, :NMV, NMV:], torch.zeros_like(p["K"][:, :NMV, NMV:])))
        dq_du = valve_flow_deriv(info["un"], p["gam"]).clamp_min(1e-6)
        dun_per_d = du.abs() / dq_du[:, :, None] * p["mvm"][:, :, None]  # (m, NMV, NDQ)
        travel = dun_per_d.amax(1)
        cap = torch.where(bad[:, None] > 0, torch.zeros_like(travel), WANDER / travel.clamp_min(1e-9))
        sig = torch.minimum(inten[:, None] * U(m, NDQ, hi=0.25), cap) * p["dact"]
        c["ou_a"], c["ou_s"] = a, sig * torch.sqrt((1.0 - a * a).clamp_min(1e-12))

        # Multi-harmonic periodic (B, NDQ, 3) + smooth periodic pulse (B, NDQ)
        per_amp = z(NDQ, 3)
        per_w = torch.full((m, NDQ, 3), 2.0 * math.pi / 200.0, dtype=F, device=dev)
        per_ph = U(m, NDQ, 3, hi=2.0 * math.pi)
        pulse_amp = z(NDQ)
        pulse_w = torch.full((m, NDQ), 2.0 * math.pi / 40.0, dtype=F, device=dev)
        pulse_ph = U(m, NDQ, hi=2.0 * math.pi)
        pulse_duty = U(m, NDQ, lo=0.15, hi=0.45)
        pulse_sharp = U(m, NDQ, lo=4.5, hi=8.0)

        if family == "periodic_disturbance":
            # 40% measured DV, 60% unmeasured load (at least 1 active channel)
            is_dv_ch = (torch.arange(NDQ, device=dev) < ND)[None]
            want_dv = r.bern(0.40, m, NDQ) & is_dv_ch
            want_nq = r.bern(0.75, m, NDQ) & ~is_dv_ch
            per_ch = (want_dv | want_nq) & (p["dact"] > 0)
            none_ch = ~per_ch.any(1)
            per_ch = per_ch | (none_ch[:, None] & r.one_of(p["dact"] > 0))

            # h=0 diurnal primary wave P0 in [120, 360]; 60% shared omega0 with phase offset
            P0_shared = LU(m, 1, lo=120.0, hi=360.0).expand(m, NDQ)
            P0_ind = LU(m, NDQ, lo=120.0, hi=360.0)
            shared = r.bern(0.60, m)[:, None]
            w0 = 2.0 * math.pi / torch.where(shared, P0_shared, P0_ind)
            ph0_base = U(m, 1, hi=2.0 * math.pi)
            ph0 = torch.where(shared, (ph0_base + U(m, NDQ, hi=0.5 * math.pi)) % (2.0 * math.pi), U(m, NDQ, hi=2.0 * math.pi))
            # h=1 asymmetric 2nd harmonic
            w1 = 2.0 * w0
            # h=2 mid-frequency process oscillation P2 in [20, 90]
            w2 = 2.0 * math.pi / LU(m, NDQ, lo=20.0, hi=90.0)

            A0 = U(m, NDQ, lo=0.15, hi=0.55) * per_ch.to(F)
            A1 = A0 * U(m, NDQ, lo=0.20, hi=0.50)
            A2 = A0 * U(m, NDQ, lo=0.10, hi=0.35) * r.bern(0.70, m, NDQ).to(F)
            per_amp = torch.stack((A0, A1, A2), dim=-1)
            per_w = torch.stack((w0, w1, w2), dim=-1)
            per_ph = torch.stack((ph0, U(m, NDQ, hi=2.0 * math.pi), U(m, NDQ, hi=2.0 * math.pi)), dim=-1)

            # Smooth periodic pulse (70% units on 1-2 channels)
            has_p = r.bern(0.70, m)[:, None]
            p_ch = has_p & (r.one_of(per_ch) | (per_ch & r.bern(0.40, m, NDQ)))
            pulse_w = 2.0 * math.pi / LU(m, NDQ, lo=18.0, hi=80.0)
            pulse_amp = U(m, NDQ, lo=0.10, hi=0.40) * p_ch.to(F)

            # Dual controllability clipping: target open-loop 3-15 bands, max valve travel <= 0.18, max slew <= 0.55*slew
            d_peak = per_amp.abs().sum(-1) + pulse_amp.abs()
            d_dot = (per_amp.abs() * per_w).sum(-1) + 0.5 * pulse_amp.abs() * pulse_sharp * pulse_w
            # Open-loop CV peak-to-peak effect in bands
            rate_ol = torch.where(p["integ"] > 0, 100.0 / p["tint"], torch.ones_like(p["tint"]))
            k_eff = (p["K"][:, :, NMV:].abs() * rate_ol[:, :, None] * _hprime(info["v"], p).abs()[:, :, None] / p["bandf"][:, :, None]) * p["prc"][:, :, None]
            ol_pp = (2.0 * (k_eff * d_peak[:, None, :]).sum(-1)).amax(-1)
            target_pp = U(m, lo=3.5, hi=14.0)
            sc_ol = torch.where(ol_pp > 1e-6, target_pp / ol_pp.clamp_min(1e-6), torch.ones_like(ol_pp)).clamp(0.05, 5.0)

            upk = (dun_per_d * d_peak[:, None, :]).sum(-1) * sc_ol[:, None]  # (m, NMV)
            udot = (dun_per_d * d_dot[:, None, :]).sum(-1) * sc_ol[:, None]
            sc_stroke = (0.18 / upk.amax(-1).clamp_min(1e-9)).clamp_max(1.0)
            sc_slew = (0.55 / (udot / p["slew"].clamp_min(1e-9)).amax(-1).clamp_min(1e-9)).clamp_max(1.0)
            # Also ensure d_peak <= 0.85 so clamp(-1.8, 1.8) never flattens waves
            sc_d = (0.85 / (d_peak.amax(-1) * sc_ol).clamp_min(1e-9)).clamp_max(1.0)
            sc_tot = torch.where(bad > 0, torch.zeros_like(sc_ol), sc_ol * torch.minimum(torch.minimum(sc_stroke, sc_slew), sc_d))
            per_amp = per_amp * sc_tot[:, None, None]
            pulse_amp = pulse_amp * sc_tot[:, None]
            u_peak = ((dun_per_d * (per_amp.abs().sum(-1) + pulse_amp.abs())[:, None, :]).sum(-1)).clamp_max(0.18)
        else:
            # Mild single-harmonic occasional sinusoid on 20% of other families
            if NQ > 0:
                one_q = torch.nn.functional.one_hot(ND + r.randint(0, NQ - 1, m), NDQ).to(F) * p["dact"]
                amp0 = one_q * (r.bern(0.20, m) & (inten > 0))[:, None].to(F) * torch.minimum(U(m, 1, lo=0.05, hi=0.30), 1.5 * cap)
                per_amp[:, :, 0] = amp0
                per_w[:, :, 0] = 2.0 * math.pi / LU(m, 1, lo=20.0, hi=400.0).expand(m, NDQ)
                per_ph[:, :, 0] = U(m, 1, hi=2.0 * math.pi).expand(m, NDQ)

        c["per_amp"], c["per_w"], c["per_ph"] = per_amp, per_w, per_ph
        c["pulse_amp"], c["pulse_w"], c["pulse_ph"] = pulse_amp, pulse_w, pulse_ph
        c["pulse_duty"], c["pulse_sharp"] = pulse_duty, pulse_sharp
    else:
        c["ou_a"], c["ou_s"] = z(0), z(0)
        c["per_amp"], c["per_w"], c["per_ph"] = z(0, 3), z(0, 3), z(0, 3)
        c["pulse_amp"], c["pulse_w"], c["pulse_ph"] = z(0), z(0), z(0)
        c["pulse_duty"], c["pulse_sharp"] = z(0), z(0)

    # Output drift
    a_od = torch.exp(-1.0 / LU(m, NCV, lo=60.0, hi=600.0))
    sig_od = inten[:, None] * U(m, NCV, lo=0.10, hi=0.60) * p["sband"] * p["prc"] * r.bern(0.80, m, NCV).to(F)
    c["od_a"], c["od_s"], c["od_l"] = a_od, sig_od * torch.sqrt((1.0 - a_od * a_od).clamp_min(1e-12)), torch.exp(-1.0 / LU(m, NCV, lo=2.0, hi=20.0))

    # Instruments
    real = r.bern(0.60, m)[:, None] & (p["prc"] > 0)
    c["nw"] = torch.where(r.bern(0.50, m)[:, None], U(m, 1, hi=0.30) * p["sband"], z(NCV)) * p["prc"]
    a_cn = U(m, NCV, lo=0.90, hi=0.99)
    on_cn = real & r.bern(0.30, m, NCV)
    c["cn_a"], c["cn_s"] = a_cn, torch.where(on_cn, U(m, NCV, lo=0.05, hi=0.30) * p["sband"] * torch.sqrt((1.0 - a_cn * a_cn).clamp_min(1e-12)), z(NCV))
    c["as"] = torch.where(real & r.bern(0.30, m, NCV), torch.exp(-1.0 / LU(m, NCV, lo=0.5, hi=4.0)), z(NCV))
    c["quant"] = torch.where(real & r.bern(0.15, m, NCV), U(m, NCV, lo=0.05, hi=0.25) * p["sband"], z(NCV))
    an_p = 0.65 if family == "async_lab_fouling" else 0.15
    an_lo, an_hi = (6, 22) if family == "async_lab_fouling" else (3, 20)
    an_base = (p["prc"] > 0) if family == "async_lab_fouling" else real
    c["an_T"] = torch.where(an_base & r.bern(an_p, m, NCV) & (p["rst"] == 0) & (p["stock"] == 0), r.randint(an_lo, an_hi, m, NCV).to(F), z(NCV))
    if family == "async_lab_fouling":
        # Guarantee at least 1 active analyzer row per episode in async_lab_fouling
        has_an = (c["an_T"] > 0).any(-1)
        one_an = r.one_of((p["prc"] > 0) & (p["rst"] == 0) & (p["stock"] == 0))
        c["an_T"] = torch.where((~has_an)[:, None] & one_an, r.randint(6, 22, m, NCV).to(F), c["an_T"])
    c["an_ph"] = r.randint(0, 10**6, m, NCV).to(F)
    c["spike"] = real.to(F) * 1e-3
    c["bad"] = real.to(F) * 5e-4
    return c, u_peak


# ---------------------------------------------------------------- handover-anchored 5-regime event timing (#558)
EVENT_REGIME_NAMES: tuple[str, ...] = (
    "history_only",
    "straddle_handover",
    "post_handover_release",
    "post_handover_sustained",
    "no_event_control",
)
EVENT_REGIME_HISTORY_ONLY: int = 0
EVENT_REGIME_STRADDLE_HANDOVER: int = 1
EVENT_REGIME_POST_HANDOVER_RELEASE: int = 2
EVENT_REGIME_POST_HANDOVER_SUSTAINED: int = 3
EVENT_REGIME_NO_EVENT_CONTROL: int = 4

_CAP_REGIME_PROBS: tuple[float, ...] = (0.20, 0.30, 0.25, 0.15, 0.10)
_FAULT_REGIME_PROBS: tuple[float, ...] = (0.15, 0.30, 0.25, 0.20, 0.10)


def _validate_event_phase_mode(event_phase_mode: str) -> str:
    mode = str(event_phase_mode)
    if mode not in ("legacy", "five_regime"):
        raise ValueError(f"event_phase_mode must be 'legacy' or 'five_regime', got {event_phase_mode!r}")
    return mode


def _draw_five_regime_schedule(
    r_phase: Rng,
    n: int,
    *,
    anchor_tick: int,
    rollout_horizon: Optional[int],
    probs: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Sample handover-anchored 5-regime `(regime, k0, dur, bounds)` on CPU via an independent RNG (#558)."""
    W = max(0, int(anchor_tick))
    H = max(32, int(rollout_horizon if rollout_horizon is not None else 96))
    reg = r_phase.cat(n, probs)

    # Cold-start / short-prehistory remapping so regime labels always match realized timing.
    if W <= 20:
        reg = torch.where(
            (reg == EVENT_REGIME_HISTORY_ONLY) | (reg == EVENT_REGIME_STRADDLE_HANDOVER),
            torch.full_like(reg, EVENT_REGIME_POST_HANDOVER_RELEASE),
            reg,
        )
    elif W <= 40:
        reg = torch.where(
            reg == EVENT_REGIME_HISTORY_ONLY,
            torch.full_like(reg, EVENT_REGIME_POST_HANDOVER_RELEASE),
            reg,
        )

    # 0: history_only (W > 40)
    if W > 40:
        h_dur_hi = max(12, min(120, W - 20))
        h_dur_lo = min(40, max(12, h_dur_hi // 2))
        dur_hist = r_phase.randint(h_dur_lo, h_dur_hi, n)
        k0_hist_max = (W - 8 - dur_hist).clamp_min(1)
        k0_hist_min = torch.minimum(torch.full_like(k0_hist_max, 10), k0_hist_max)
        span_h = (k0_hist_max - k0_hist_min + 1).clamp_min(1).to(F)
        k0_hist = (k0_hist_min + (r_phase.u(n) * span_h).floor().long()).clamp_max(k0_hist_max)
    else:
        k0_hist = torch.zeros(n, dtype=torch.long)
        dur_hist = torch.ones(n, dtype=torch.long)

    # 1: straddle_handover (W > 20)
    str_k0_lo = max(10, W - 80)
    str_k0_hi = max(str_k0_lo, W - 4)
    str_end_hi_lim = W + (max(20, H - 16) if H >= 36 else max(16, H - 12))
    str_end_lo = min(W + max(12, H // 4), str_end_hi_lim)
    str_end_hi = max(str_end_lo, str_end_hi_lim)
    if W > 20:
        k0_str = r_phase.randint(str_k0_lo, str_k0_hi, n)
        end_str = r_phase.randint(str_end_lo, str_end_hi, n)
        dur_str = (end_str - k0_str).clamp_min(1)
    else:
        k0_str = torch.zeros(n, dtype=torch.long)
        dur_str = torch.ones(n, dtype=torch.long)

    # 2: post_handover_release
    if W == 0:
        rel_k0_lo = 8
        rel_k0_hi = max(rel_k0_lo, H // 3)
        rel_end_hi = max(rel_k0_hi + 8, H - 16) if H >= 40 else max(rel_k0_hi + 6, H - 10)
        rel_min_dur = max(16, H // 4) if H >= 40 else max(8, min(16, H // 4))
    else:
        rel_k0_lo = W + 4
        rel_k0_hi = W + max(8, H // 3)
        rel_end_hi = W + (max(24, H - 16) if H >= 40 else max(20, H - 10))
        rel_min_dur = max(16, H // 4) if H >= 40 else max(8, min(16, H // 4))
    k0_rel = r_phase.randint(rel_k0_lo, rel_k0_hi, n)
    end_rel_lo = torch.minimum(k0_rel + rel_min_dur, torch.full_like(k0_rel, rel_end_hi))
    span_rel = (rel_end_hi - end_rel_lo + 1).clamp_min(1).to(F)
    end_rel = (end_rel_lo + (r_phase.u(n) * span_rel).floor().long()).clamp_max(rel_end_hi)
    dur_rel = (end_rel - k0_rel).clamp_min(1)

    # 3: post_handover_sustained
    sus_k0_lo = W + 4
    sus_k0_hi = W + max(8, H // 2)
    k0_sus = r_phase.randint(sus_k0_lo, sus_k0_hi, n)
    dur_sus = torch.full((n,), H + 40, dtype=torch.long)

    k0 = torch.zeros(n, dtype=torch.long)
    dur = torch.ones(n, dtype=torch.long)
    k0 = torch.where(reg == EVENT_REGIME_HISTORY_ONLY, k0_hist, k0)
    dur = torch.where(reg == EVENT_REGIME_HISTORY_ONLY, dur_hist, dur)
    k0 = torch.where(reg == EVENT_REGIME_STRADDLE_HANDOVER, k0_str, k0)
    dur = torch.where(reg == EVENT_REGIME_STRADDLE_HANDOVER, dur_str, dur)
    k0 = torch.where(reg == EVENT_REGIME_POST_HANDOVER_RELEASE, k0_rel, k0)
    dur = torch.where(reg == EVENT_REGIME_POST_HANDOVER_RELEASE, dur_rel, dur)
    k0 = torch.where(reg == EVENT_REGIME_POST_HANDOVER_SUSTAINED, k0_sus, k0)
    dur = torch.where(reg == EVENT_REGIME_POST_HANDOVER_SUSTAINED, dur_sus, dur)

    bounds = dict(
        W=W,
        H=H,
        str_k0_lo=str_k0_lo,
        str_k0_hi=str_k0_hi,
        str_end_lo=str_end_lo,
        str_end_hi=str_end_hi,
        rel_k0_lo=rel_k0_lo,
        rel_k0_hi=rel_k0_hi,
        rel_end_hi=rel_end_hi,
        sus_k0_lo=sus_k0_lo,
        sus_k0_hi=sus_k0_hi,
    )
    return reg, k0, dur, bounds


def reanchor_cap_spec_five_regime(
    cap_spec: CapSpec,
    *,
    seed: int,
    anchor_tick: int,
    rollout_horizon: Optional[int] = None,
    probs: Sequence[float] = _CAP_REGIME_PROBS,
) -> tuple[CapSpec, torch.Tensor]:
    """Re-anchor an existing `CapSpec` onto the 5-regime handover schedule using an independent RNG (#558)."""
    dev = cap_spec.active.device
    dt = cap_spec.cap_lo.dtype
    cap_cpu = cap_spec.to("cpu")
    n = int(cap_cpu.active.shape[0])
    has_cap = cap_cpu.active.any(dim=1)
    r_phase = Rng((((int(seed) ^ 0x558A7C1) + 0x9E3779B9) & ((1 << 63) - 1)), device="cpu", dtype=F)
    reg_raw, k0_u, dur_u, _ = _draw_five_regime_schedule(
        r_phase,
        n,
        anchor_tick=int(anchor_tick),
        rollout_horizon=rollout_horizon,
        probs=probs,
    )
    cap_regime = torch.where(has_cap, reg_raw, torch.full_like(reg_raw, -1))
    is_ctrl = cap_regime == EVENT_REGIME_NO_EVENT_CONTROL
    act_new = cap_cpu.active & (~is_ctrl[:, None])
    k0_new = torch.where(act_new, k0_u[:, None].expand_as(cap_cpu.k0), torch.zeros_like(cap_cpu.k0))
    dur_new = torch.where(act_new, dur_u[:, None].expand_as(cap_cpu.dur), torch.ones_like(cap_cpu.dur))
    out_cap = CapSpec(
        active=act_new,
        k0=k0_new,
        dur=dur_new,
        cap_lo=cap_cpu.cap_lo,
        cap_hi=cap_cpu.cap_hi,
        expose_obs=cap_cpu.expose_obs,
        narrow_lim=cap_cpu.narrow_lim,
    ).to(dev, dt)
    return out_cap, cap_regime


def reanchor_fault_spec_five_regime(
    fault_spec: FaultSpec,
    *,
    seed: int,
    anchor_tick: int,
    rollout_horizon: Optional[int] = None,
    probs: Sequence[float] = _FAULT_REGIME_PROBS,
) -> tuple[FaultSpec, torch.Tensor]:
    """Re-anchor an existing `FaultSpec` onto the 5-regime handover schedule using an independent RNG (#558)."""
    dev = fault_spec.active.device
    dt = fault_spec.param.dtype
    fs_cpu = fault_spec.to("cpu")
    n, f_slots = int(fs_cpu.active.shape[0]), int(fs_cpu.active.shape[1])
    has_flt = fs_cpu.active.any(dim=1)
    r_phase = Rng((int(seed) ^ 0x558A7C1) & ((1 << 63) - 1), device="cpu", dtype=F)
    reg_raw, k0_u, dur_u, bnd = _draw_five_regime_schedule(
        r_phase,
        n,
        anchor_tick=int(anchor_tick),
        rollout_horizon=rollout_horizon,
        probs=probs,
    )
    fault_regime = torch.where(has_flt, reg_raw, torch.full_like(reg_raw, -1))
    is_ctrl = fault_regime == EVENT_REGIME_NO_EVENT_CONTROL
    act_new = fs_cpu.active & (~is_ctrl[:, None])
    k0_new = torch.zeros_like(fs_cpu.k0)
    dur_new = torch.ones_like(fs_cpu.dur)

    W = bnd["W"]
    H = bnd["H"]
    is_hist = fault_regime == EVENT_REGIME_HISTORY_ONLY
    is_str = fault_regime == EVENT_REGIME_STRADDLE_HANDOVER
    is_rel = fault_regime == EVENT_REGIME_POST_HANDOVER_RELEASE
    is_sus = fault_regime == EVENT_REGIME_POST_HANDOVER_SUSTAINED

    for s_i in range(f_slots):
        s_act = act_new[:, s_i]
        if s_i == 0:
            k_s = k0_u
            d_s = dur_u
        else:
            jit_k = r_phase.randint(-8, 10, n)
            jit_e = r_phase.randint(-6, 6, n)
            # Keep secondary concurrent slots inside the exact same regime envelope!
            k_h = (k0_u + jit_k).clamp(1, max(1, W - 16))
            e_h = (k_h + dur_u + jit_e).clamp(min=1, max=max(2, W - 8))
            e_h = torch.maximum(e_h, k_h + 1)
            d_h = (e_h - k_h).clamp_min(1)

            k_st = (k0_u + jit_k).clamp(bnd["str_k0_lo"], bnd["str_k0_hi"])
            e_st = (k0_u + dur_u + jit_e).clamp(bnd["str_end_lo"], bnd["str_end_hi"])
            d_st = (e_st - k_st).clamp_min(1)

            k_rl = (k0_u + jit_k.clamp_min(0)).clamp(bnd["rel_k0_lo"], bnd["rel_k0_hi"])
            e_rl = (k0_u + dur_u + jit_e).clamp_max(bnd["rel_end_hi"])
            e_rl = torch.maximum(e_rl, torch.minimum(k_rl + 8, torch.full_like(k_rl, bnd["rel_end_hi"])))
            d_rl = (e_rl - k_rl).clamp_min(1)

            k_su = (k0_u + jit_k.clamp_min(0)).clamp(bnd["sus_k0_lo"], bnd["sus_k0_hi"])
            d_su = torch.full((n,), H + 40, dtype=torch.long)

            k_s = torch.where(is_hist, k_h, torch.where(is_str, k_st, torch.where(is_rel, k_rl, k_su)))
            d_s = torch.where(is_hist, d_h, torch.where(is_str, d_st, torch.where(is_rel, d_rl, d_su)))
        k0_new[:, s_i] = torch.where(s_act, k_s, k0_new[:, s_i])
        dur_new[:, s_i] = torch.where(s_act, d_s, dur_new[:, s_i])

    out_fs = FaultSpec(
        active=act_new,
        kind=fs_cpu.kind,
        row_mask=fs_cpu.row_mask,
        mv_mask=fs_cpu.mv_mask,
        k0=k0_new,
        dur=dur_new,
        param=fs_cpu.param,
        flagged=fs_cpu.flagged,
    ).to(dev, dt)
    return out_fs, fault_regime


def _summarize_cap_fault_schedule_meta(
    n: int,
    *,
    anchor_tick: Optional[int],
    rollout_horizon: Optional[int],
    episode_horizon: int,
    phase_mode: str,
    cap_spec: Optional[CapSpec],
    fault_spec: Optional[FaultSpec],
    cap_regime: Optional[torch.Tensor],
    fault_regime: Optional[torch.Tensor],
) -> dict[str, Any]:
    """Build compact (<2 KB) CPU `batch.meta['event_schedule']` metadata (#558)."""
    cap_reg_t = cap_regime.detach().cpu().to(torch.int16) if cap_regime is not None else torch.full((n,), -1, dtype=torch.int16)
    flt_reg_t = fault_regime.detach().cpu().to(torch.int16) if fault_regime is not None else torch.full((n,), -1, dtype=torch.int16)

    if cap_spec is not None:
        ca = cap_spec.active.detach().cpu()
        ck = cap_spec.k0.detach().cpu()
        cd = cap_spec.dur.detach().cpu()
        cap_act_u = ca.any(dim=1)
        big_v = torch.full_like(ck, BIG)
        ck_min = torch.where(ca, ck, big_v).amin(dim=1)
        ce_max = torch.where(ca, ck + cd, torch.zeros_like(ck)).amax(dim=1)
        cap_k0_u = torch.where(cap_act_u, ck_min, torch.full((n,), -1, dtype=torch.long)).to(torch.int32)
        cap_dur_u = torch.where(cap_act_u, (ce_max - ck_min).clamp_min(1), torch.zeros(n, dtype=torch.long)).to(torch.int32)
    else:
        cap_act_u = torch.zeros(n, dtype=torch.bool)
        cap_k0_u = torch.full((n,), -1, dtype=torch.int32)
        cap_dur_u = torch.zeros(n, dtype=torch.int32)

    if fault_spec is not None and fault_spec.n_slots > 0:
        fa = fault_spec.active.detach().cpu()
        fk = fault_spec.k0.detach().cpu()
        fd = fault_spec.dur.detach().cpu()
        flt_act_u = fa.any(dim=1)
        big_f = torch.full_like(fk, BIG)
        fk_min = torch.where(fa, fk, big_f).amin(dim=1)
        fe_max = torch.where(fa, fk + fd, torch.zeros_like(fk)).amax(dim=1)
        flt_k0_u = torch.where(flt_act_u, fk_min, torch.full((n,), -1, dtype=torch.long)).to(torch.int32)
        flt_dur_u = torch.where(flt_act_u, (fe_max - fk_min).clamp_min(1), torch.zeros(n, dtype=torch.long)).to(torch.int32)
    else:
        flt_act_u = torch.zeros(n, dtype=torch.bool)
        flt_k0_u = torch.full((n,), -1, dtype=torch.int32)
        flt_dur_u = torch.zeros(n, dtype=torch.int32)

    return dict(
        anchor_tick=(None if anchor_tick is None else int(anchor_tick)),
        rollout_horizon=(None if rollout_horizon is None else int(rollout_horizon)),
        episode_horizon=int(episode_horizon),
        phase_mode=str(phase_mode),
        cap_regime=cap_reg_t,
        fault_regime=flt_reg_t,
        cap_k0=cap_k0_u,
        cap_dur=cap_dur_u,
        fault_k0=flt_k0_u,
        fault_dur=flt_dur_u,
        cap_active=cap_act_u,
        fault_active=flt_act_u,
    )


def _concat_event_schedules(
    batches: Sequence[ProcessBatch],
    order: Optional[torch.Tensor],
) -> Optional[dict[str, Any]]:
    """Merge lightweight CPU `event_schedule` metadata across concatenated sub-batches."""
    scheds = [b.meta.get("event_schedule") for b in batches]
    ref = next((s for s in scheds if isinstance(s, dict)), None)
    if ref is None:
        return None
    order_cpu = order.detach().cpu().long() if order is not None else None

    def _cat_field(key: str, fill_val: int, dtype: torch.dtype) -> torch.Tensor:
        parts = []
        for b, s in zip(batches, scheds):
            if isinstance(s, dict) and isinstance(s.get(key), torch.Tensor):
                parts.append(s[key].detach().cpu().to(dtype))
            else:
                parts.append(torch.full((b.n,), fill_val, dtype=dtype))
        cat_t = torch.cat(parts, dim=0)
        return cat_t[order_cpu] if order_cpu is not None else cat_t

    return dict(
        anchor_tick=ref.get("anchor_tick"),
        rollout_horizon=ref.get("rollout_horizon"),
        episode_horizon=ref.get("episode_horizon"),
        phase_mode=ref.get("phase_mode", "legacy"),
        cap_regime=_cat_field("cap_regime", -1, torch.int16),
        fault_regime=_cat_field("fault_regime", -1, torch.int16),
        cap_k0=_cat_field("cap_k0", -1, torch.int32),
        cap_dur=_cat_field("cap_dur", 0, torch.int32),
        fault_k0=_cat_field("fault_k0", -1, torch.int32),
        fault_dur=_cat_field("fault_dur", 0, torch.int32),
        cap_active=_cat_field("cap_active", 0, torch.bool),
        fault_active=_cat_field("fault_active", 0, torch.bool),
    )


# ---------------------------------------------------------------- declarative concurrent FaultSpec generator
def draw_faults(
    r: Rng,
    p: Mapping[str, torch.Tensor],
    k_first: torch.Tensor,
    *,
    prob: float = 1.0,
    episode_horizon: Optional[int] = None,
    event_anchor_tick: Optional[int] = None,
    event_rollout_horizon: Optional[int] = None,
    event_phase_mode: str = "legacy",
    phase_seed: Optional[int] = None,
    out_schedule: Optional[dict[str, Any]] = None,
) -> FaultSpec:
    """Build declarative 3-slot concurrent `FaultSpec` respecting single-MV & controllability guardrails.

    Compound patterns:
      A (30%): stick (MV j1) + drift (CV i2, +/- 3.5..9.0 bands)
      B (25%): slew_degrade (MV j1, alpha in [0.10, 0.30]) + dropout (CV i2, p in [0.20, 0.55], 50% flagged)
      C (20%): freeze (CV i1) + bad (CV i2) [+ optional 3rd slot dropout/slew_degrade]
      D (25%): single heavy fault uniformly across all 6 kinds
    Single-MV guardrail: `nm == 1` never gets long `stick` (routed to `slew_degrade` or sensor fault).
    """
    _validate_event_phase_mode(event_phase_mode)
    eff_horizon = HORIZON if (episode_horizon is None or int(episode_horizon) <= HORIZON) else int(episode_horizon)
    NCV, NMV, _, _, _, _ = sizes(p)
    m, dev = p["K"].shape[0], p["K"].device
    active = torch.zeros(m, F_MAX, dtype=torch.bool, device=dev)
    kind = torch.zeros(m, F_MAX, dtype=torch.long, device=dev)
    row_mask = torch.zeros(m, F_MAX, NCV, dtype=torch.bool, device=dev)
    mv_mask = torch.zeros(m, F_MAX, NMV, dtype=torch.bool, device=dev)
    k0 = torch.zeros(m, F_MAX, dtype=torch.long, device=dev)
    dur = torch.ones(m, F_MAX, dtype=torch.long, device=dev)
    param = torch.zeros(m, F_MAX, dtype=F, device=dev)
    flagged = torch.ones(m, F_MAX, dtype=torch.bool, device=dev)

    has_fault = r.bern(float(prob), m)
    if not bool(has_fault.any()):
        if out_schedule is not None:
            out_schedule["fault_regime"] = torch.full((m,), -1, dtype=torch.int16)
        return FaultSpec(active=active, kind=kind, row_mask=row_mask, mv_mask=mv_mask, k0=k0, dur=dur, param=param, flagged=flagged)

    nm = p["nm"].long()
    multi_mv = nm >= 2
    prc_rows = (p["prc"] > 0) & (p["rst"] == 0)
    mvm_b = p["mvm"] > 0

    pat = r.cat(m, (0.30, 0.25, 0.20, 0.25))  # 0=A, 1=B, 2=C, 3=D(single)
    # Pick 2 distinct process rows and 2 MVs
    r1 = r.one_of(prc_rows)
    r2_cand = prc_rows & ~r1
    r2 = r.one_of(torch.where(r2_cand.any(1, keepdim=True), r2_cand, prc_rows))
    m1 = r.one_of(mvm_b)

    k_lo = torch.maximum(k_first.long(), torch.full((m,), 30, dtype=torch.long, device=dev)).clamp_max(eff_horizon - 120)
    ar = torch.arange(m, device=dev)

    def _draw_timing(slot_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        d_s = r.randint(50, 220, m)
        max_k0 = (eff_horizon - 60 - d_s).clamp_min(k_lo + 1)
        span = (max_k0 - k_lo).clamp_min(1).to(F)
        k_s = (k_lo.to(F) + r.u(m) * span).floor().long().clamp(30, eff_horizon - 60)
        return k_s, d_s

    k_s0, d_s0 = _draw_timing(0)
    k_s1, d_s1 = _draw_timing(1)
    # Make compound faults overlap meaningfully!
    k_s1 = (k_s0 + r.randint(-20, 40, m)).clamp(30, eff_horizon - 80)
    k_s2 = (k_s0 + r.randint(0, 60, m)).clamp(30, eff_horizon - 80)
    d_s2 = r.randint(50, 150, m)

    # Drift magnitude in shell units: +/- U(3.5, 9.0) * bandf of target row r2
    b_r2 = (p["bandf"] * r2.to(F)).sum(-1)
    drift_val = r.sign(m) * r.u(m, lo=3.5, hi=9.0) * b_r2
    slew_alpha = r.u(m, lo=0.10, hi=0.30)
    drop_p = r.u(m, lo=0.20, hi=0.55)
    drop_flag = r.bern(0.50, m)

    # Pattern A: stick (or slew_degrade if nm==1) on m1 + drift on r2
    is_A = has_fault & (pat == 0)
    active[:, 0] = active[:, 0] | is_A
    kind[:, 0] = torch.where(is_A, torch.where(multi_mv, torch.full_like(nm, FAULT_STICK), torch.full_like(nm, FAULT_SLEW_DEGRADE)), kind[:, 0])
    mv_mask[:, 0] = torch.where(is_A[:, None], m1, mv_mask[:, 0])
    k0[:, 0] = torch.where(is_A, k_s0, k0[:, 0])
    dur[:, 0] = torch.where(is_A, d_s0, dur[:, 0])
    param[:, 0] = torch.where(is_A & ~multi_mv, slew_alpha, param[:, 0])

    active[:, 1] = active[:, 1] | is_A
    kind[:, 1] = torch.where(is_A, torch.full_like(nm, FAULT_DRIFT), kind[:, 1])
    row_mask[:, 1] = torch.where(is_A[:, None], r2, row_mask[:, 1])
    k0[:, 1] = torch.where(is_A, k_s1, k0[:, 1])
    dur[:, 1] = torch.where(is_A, d_s1, dur[:, 1])
    param[:, 1] = torch.where(is_A, drift_val, param[:, 1])

    # Pattern B: slew_degrade on m1 + dropout on r2
    is_B = has_fault & (pat == 1)
    active[:, 0] = active[:, 0] | is_B
    kind[:, 0] = torch.where(is_B, torch.full_like(nm, FAULT_SLEW_DEGRADE), kind[:, 0])
    mv_mask[:, 0] = torch.where(is_B[:, None], m1, mv_mask[:, 0])
    k0[:, 0] = torch.where(is_B, k_s0, k0[:, 0])
    dur[:, 0] = torch.where(is_B, d_s0, dur[:, 0])
    param[:, 0] = torch.where(is_B, slew_alpha, param[:, 0])

    active[:, 1] = active[:, 1] | is_B
    kind[:, 1] = torch.where(is_B, torch.full_like(nm, FAULT_DROPOUT), kind[:, 1])
    row_mask[:, 1] = torch.where(is_B[:, None], r2, row_mask[:, 1])
    k0[:, 1] = torch.where(is_B, k_s1, k0[:, 1])
    dur[:, 1] = torch.where(is_B, d_s1, dur[:, 1])
    param[:, 1] = torch.where(is_B, drop_p, param[:, 1])
    flagged[:, 1] = torch.where(is_B, drop_flag, flagged[:, 1])

    # Pattern C: freeze on r1 + bad on r2 + optional 3rd slot dropout
    is_C = has_fault & (pat == 2)
    active[:, 0] = active[:, 0] | is_C
    kind[:, 0] = torch.where(is_C, torch.full_like(nm, FAULT_FREEZE), kind[:, 0])
    row_mask[:, 0] = torch.where(is_C[:, None], r1, row_mask[:, 0])
    k0[:, 0] = torch.where(is_C, k_s0, k0[:, 0])
    dur[:, 0] = torch.where(is_C, d_s0, dur[:, 0])

    active[:, 1] = active[:, 1] | is_C
    kind[:, 1] = torch.where(is_C, torch.full_like(nm, FAULT_BAD), kind[:, 1])
    row_mask[:, 1] = torch.where(is_C[:, None], r2, row_mask[:, 1])
    k0[:, 1] = torch.where(is_C, k_s1, k0[:, 1])
    dur[:, 1] = torch.where(is_C, d_s1, dur[:, 1])

    is_C3 = is_C & r.bern(0.50, m)
    active[:, 2] = active[:, 2] | is_C3
    kind[:, 2] = torch.where(is_C3, torch.full_like(nm, FAULT_DROPOUT), kind[:, 2])
    row_mask[:, 2] = torch.where(is_C3[:, None], r1, row_mask[:, 2])
    k0[:, 2] = torch.where(is_C3, k_s2, k0[:, 2])
    dur[:, 2] = torch.where(is_C3, d_s2, dur[:, 2])
    param[:, 2] = torch.where(is_C3, drop_p, param[:, 2])
    flagged[:, 2] = torch.where(is_C3, drop_flag, flagged[:, 2])

    # Pattern D: single heavy fault uniformly across all 6 kinds (nm==1 maps stick -> slew_degrade)
    is_D = has_fault & (pat == 3)
    sk = r.randint(0, 5, m)
    sk = torch.where((sk == FAULT_STICK) & ~multi_mv, torch.full_like(sk, FAULT_SLEW_DEGRADE), sk)
    is_mv_sk = (sk == FAULT_STICK) | (sk == FAULT_SLEW_DEGRADE)
    b_r1 = (p["bandf"] * r1.to(F)).sum(-1)
    p_sk = torch.where(
        sk == FAULT_DRIFT,
        r.sign(m) * r.u(m, lo=3.5, hi=9.0) * b_r1,
        torch.where(sk == FAULT_SLEW_DEGRADE, slew_alpha, torch.where(sk == FAULT_DROPOUT, drop_p, torch.zeros_like(slew_alpha))),
    )
    active[:, 0] = active[:, 0] | is_D
    kind[:, 0] = torch.where(is_D, sk, kind[:, 0])
    row_mask[:, 0] = torch.where((is_D & ~is_mv_sk)[:, None], r1, row_mask[:, 0])
    mv_mask[:, 0] = torch.where((is_D & is_mv_sk)[:, None], m1, mv_mask[:, 0])
    k0[:, 0] = torch.where(is_D, k_s0, k0[:, 0])
    dur[:, 0] = torch.where(is_D, d_s0, dur[:, 0])
    param[:, 0] = torch.where(is_D, p_sk, param[:, 0])
    flagged[:, 0] = torch.where(is_D, drop_flag, flagged[:, 0])
    _ = ar  # keep clean lint
    fs_out = FaultSpec(active=active, kind=kind, row_mask=row_mask, mv_mask=mv_mask, k0=k0, dur=dur, param=param, flagged=flagged)
    if event_anchor_tick is not None and event_phase_mode == "five_regime":
        s_eff = int(r.seed) if phase_seed is None else int(phase_seed)
        fs_out, flt_reg = reanchor_fault_spec_five_regime(
            fs_out,
            seed=s_eff,
            anchor_tick=int(event_anchor_tick),
            rollout_horizon=event_rollout_horizon,
        )
        if out_schedule is not None:
            out_schedule["fault_regime"] = flt_reg
    elif out_schedule is not None:
        out_schedule["fault_regime"] = torch.full((m,), -1, dtype=torch.int16)
    return fs_out


# ---------------------------------------------------------------- episode schedule generator
def draw_episode(
    r: Rng,
    n: int,
    *,
    exc_p: float = EXC_P,
    dims: tuple[int, int, int, int] = (12, 5, 2, 2),
    family: str = "standard_v2",
    tail: Optional[dict[str, Any]] = None,
    keep: Optional[dict[str, Any]] = None,
    menu: Optional[Menu] = None,
    nseg: int = NSEG,
    stock_p: Optional[float] = None,
    iz_p: Optional[float] = None,
    shape: Optional[dict[str, Any]] = None,
    family_opts: Optional[dict[str, Any]] = None,
    logical_dims: Optional[tuple[int, int, int, int]] = None,
    episode_horizon: Optional[int] = None,
):
    """Build complete verified `(segs, tgts, infos, seg_k, kinds, delay, ramp, tgt_ramp, field)` for one family slice."""
    dev = r.dev
    eff_horizon = HORIZON if (episode_horizon is None or int(episode_horizon) <= HORIZON) else int(episode_horizon)
    extended_h = eff_horizon > HORIZON
    scale_h = float(eff_horizon) / float(HORIZON) if extended_h else 1.0
    NCV, NMV, ND, _, NDQ, _ = sizes_of(dims)
    seg_k = torch.full((n, nseg), BIG, dtype=torch.long, device=dev)
    kinds = torch.full((n, nseg), -1, dtype=torch.long, device=dev)
    delay = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    ramp = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    tgt_ramp = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    big_dim = NMV > 5
    if menu is not None and menu.exc is not None:
        exc_p = menu.exc
    elif family == "boundary_park":
        exc_p = 0.55
    elif family == "safety_trip_unstable":
        exc_p = 0.45
    elif family == "step_load_shock":
        exc_p = 0.0
    elif big_dim and exc_p == EXC_P:
        exc_p = LARGE_EXC

    lz = torch.zeros(n, dtype=torch.long, device=dev)
    free = None
    start_parked = torch.zeros(n, dtype=torch.bool, device=dev)

    if tail is None:
        p, tgt, info = draw_start(
            r,
            n,
            dims=dims,
            family=family,
            stock_p=stock_p,
            iz_p=iz_p,
            shape=shape,
            family_opts=family_opts,
            logical_dims=logical_dims,
        )
        # Draw field early so periodic_disturbance can reserve `u_peak` before scheduling events!
        field, u_peak = draw_field(r.fork(), p, info, family=family)
        if bool((u_peak > 0).any()):
            p = dict(p)
            p["u_peak"] = u_peak

        hid = p.pop("hid", None)
        if hid is not None and bool(hid.any()):
            free, p = (p, tgt, info), dict(p)
            p["ulo"] = torch.where(hid > 0, info["un"], p["ulo"])
            p["uhi"] = torch.where(hid > 0, info["un"], p["uhi"])

        home = (p, tgt, info)
        away = torch.zeros(n, dtype=torch.bool, device=dev)

        # Family 1 (boundary_park): 50% start directly in a verified parked state!
        if family == "boundary_park":
            want_sp = r.bern(0.50, n)
            idx_sp = want_sp.nonzero().flatten()
            for tr_sp in range(10):
                if idx_sp.numel() == 0:
                    break
                px, tx, infx, _, okx = draw_excursion(
                    r.sub(idx_sp),
                    {k_: v_[idx_sp] for k_, v_ in p.items()},
                    {k_: v_[idx_sp] for k_, v_ in info.items()},
                    tgt[idx_sp],
                    boundary_park=True,
                    fallback_mode=0 if tr_sp < 4 else (1 if tr_sp < 7 else 2),
                )
                got = idx_sp[okx]
                if got.numel() > 0:
                    p = {k_: v_.clone() for k_, v_ in p.items()}
                    for k_ in p:
                        p[k_][got] = px[k_][okx]
                    tgt = tgt.clone()
                    tgt[got] = tx[okx]
                    info = {k_: v_.clone() for k_, v_ in info.items()}
                    for k_ in info:
                        info[k_][got] = infx[k_][okx]
                    start_parked[got] = True
                    away[got] = True
                idx_sp = idx_sp[~okx]

        segs, tgts, infos = [p], [tgt], [info]
        seg_k[:, 0] = 0
        before = (p, tgt, info)
        before_m = (lz - 1, lz - 1, lz, lz, lz)
        last_m = (lz, lz - 1, lz, lz, lz)
    else:
        r.bind(n)
        base, before, (p, tgt, info) = tail["base"], tail["before"], tail["cur"]
        segs, tgts, infos = [base[0], before[0], p], [base[1], before[1], tgt], [base[2], before[2], info]
        before_m = tuple(x.clone() for x in tail["before_m"])
        last_m = tuple(x.clone() for x in tail["last_m"])
        before_m[0].sub_(HORIZON)
        last_m[0].sub_(HORIZON)
        for j, mm in ((1, before_m), (2, last_m)):
            seg_k[:, j], kinds[:, j], delay[:, j], ramp[:, j], tgt_ramp[:, j] = mm
        seg_k[:, 0] = seg_k[:, 1] - 1
        # Advance periodic phases losslessly across window boundary
        field = {k_: v_.clone() for k_, v_ in tail["field"].items()}
        if "per_ph" in field and field["per_ph"].numel() > 0:
            field["per_ph"] = torch.remainder(field["per_ph"] + field["per_w"] * HORIZON, 2.0 * math.pi)
        if "pulse_ph" in field and field["pulse_ph"].numel() > 0:
            field["pulse_ph"] = torch.remainder(field["pulse_ph"] + field["pulse_w"] * HORIZON, 2.0 * math.pi)
        if "an_ph" in field:
            field["an_ph"] = torch.remainder(field["an_ph"] + HORIZON, field["an_T"].clamp_min(1.0))

    mix = event_kinds(r, p, menu=menu)
    if family == "async_lab_fouling":
        # Emphasize progressive process fouling/gain drift (PROC & BOTH) alongside setpoint/load changes
        mix = mix.clone()
        mix[:, PROC] = mix[:, PROC] + 0.30
        mix[:, BOTH] = mix[:, BOTH] + 0.25
        mix = mix / mix.sum(1, keepdim=True).clamp_min(1e-9)
    if family == "step_load_shock" and NDQ > ND:
        # Pure unmeasured step-load shocks: 100% LOAD, zero setpoint changes
        mix = torch.nn.functional.one_hot(torch.full((n,), LOAD, dtype=torch.long, device=dev), len(EVENT_P)).to(F)
    none_ev = torch.zeros(n, dtype=torch.bool, device=dev)
    speed = torch.ones(n, dtype=F, device=dev)
    if menu is not None:
        mix, speed, none_ev = pacing(mix, menu)

    ts = settling(p, family=family)
    if family == "long_delay_rhp":
        glo, ghi = ts.clamp(90.0, 220.0), (1.8 * ts).clamp(140.0, 320.0)
    elif family == "boundary_park":
        glo, ghi = ts.clamp(45.0, 110.0), (1.8 * ts).clamp(80.0, 160.0)
    elif family == "grade_transition":
        glo, ghi = ts.clamp(80.0, 160.0), (2.0 * ts).clamp(140.0, 240.0)
    elif family == "step_load_shock":
        glo, ghi = ts.clamp(70.0, 150.0), (2.2 * ts).clamp(110.0, 240.0)
    else:
        glo, ghi = ts.clamp(40.0, 150.0), (2.5 * ts).clamp(80.0, 300.0)
    if extended_h:
        n_trans = max(1, int(nseg) - len(segs))
        target_step = float(eff_horizon - 60) / float(n_trans)
        glo = torch.maximum(glo * scale_h, torch.full_like(glo, 0.55 * target_step))
        ghi = torch.maximum(ghi * scale_h, torch.full_like(ghi, 1.15 * target_step))

    thin = held(p).any(-1)
    anythin = bool(thin.any())

    if tail is None:
        k = r.randint(FIRST_EVENT[0], FIRST_EVENT[1], n)
        if family == "boundary_park":
            k = r.randint(30, 80, n)
        elif family == "step_load_shock":
            k = r.randint(18, 50, n)
        nsp = lz.clone()
        riding = torch.zeros(n, dtype=torch.bool, device=dev)
        cause = None
        if free is not None:
            home, away, riding, cause = free, thin.clone(), thin.clone(), cause_of(free[0], tgt, p, tgt)
    else:
        k = (tail["k"] - HORIZON).clamp_min(1)
        away, home, nsp = tail["away"].clone(), tail["home"], tail["turn"].clone()
        riding, cause = tail.get("riding"), tail.get("cause")
        riding = torch.zeros(n, dtype=torch.bool, device=dev) if riding is None or cause is None else riding.clone()

    if menu is not None and menu.ride is not None:
        ride = float(menu.ride)
    elif family == "boundary_park":
        ride = 0.0  # explicit clean alternation guarantees >= 2 park<->active switches
    elif big_dim:
        ride = LARGE_RIDE
    else:
        ride = STD_RIDE_SMALL if family == "standard_v2" else 0.0

    if ride > 0 and cause is None:
        cause = cause_of(home[0], home[1], p, tgt)
    mend = segs[0] if tail is None else tail.get("mend") or segs[0]
    todo = r.bern(float(menu.shift), n) if menu is not None and menu.shift > 0 else None
    heavy = menu is not None and (menu.heavy > 0 or menu.shift > 0)

    pick = lambda cond, x, y: torch.where(cond.view(-1, *([1] * (x.dim() - 1))), x, y)  # noqa: E731
    picks = lambda cond, xs, ys: tuple({k_: pick(cond, x[k_], y[k_]) for k_ in x} if isinstance(x, dict) else pick(cond, x, y) for x, y in zip(xs, ys))  # noqa: E731

    # Track per-family event milestones
    park_switches = torch.zeros(n, dtype=torch.long, device=dev)
    grade_done = torch.zeros(n, dtype=torch.long, device=dev)
    flip_done = torch.zeros(n, dtype=torch.long, device=dev)
    want_flip = (p["curve_kind"] == CURVE_GAIN_REVERSAL).any(1) & r.bern(0.45, n) if family == "strong_nonlinear" else torch.zeros(n, dtype=torch.bool, device=dev)
    td_phase = (info["un"].amax(-1) < 0.30).long() if family == "turndown" else torch.zeros(n, dtype=torch.long, device=dev)
    ld_shifted = torch.zeros(n, dtype=torch.bool, device=dev)
    shock_kick_due = torch.zeros(n, dtype=torch.bool, device=dev)
    shock_last_dd = torch.zeros(n, NDQ, dtype=F, device=dev) if NDQ > 0 else None

    for e in range(len(segs), nseg):
        exists = (k < eff_horizon - 30) & ~none_ev
        kind = r.cat_rows(mix)
        ok = torch.zeros(n, dtype=torch.bool, device=dev)
        hit = torch.zeros(n, dtype=torch.bool, device=dev)
        if todo is not None:
            hit = todo & exists & ~away
            kind = torch.where(hit, torch.full_like(kind, PROC), kind)

        pn, tn, inf_n = p, tgt, info
        tr_e = torch.zeros(n, dtype=torch.long, device=dev)
        on = torch.zeros(n, dtype=torch.bool, device=dev)
        src, hn = (p, tgt, info), home
        if ride > 0:
            on = away & riding & exists & r.bern(ride, n)
        if anythin:
            on = on | (thin & exists)
        if ride > 0 or anythin:
            src = picks(on, home, src)

        # ---- Family 4: grade_transition major ramp events (2-3 per episode)
        is_grade = torch.zeros(n, dtype=torch.bool, device=dev)
        if family == "grade_transition":
            want_g = exists & ~away & (grade_done < 3) & ((grade_done < 2) | r.bern(0.55, n))
            for a_val in ALPHA[:4]:
                need_g = want_g & ~is_grade
                if not bool(need_g.any()):
                    break
                with r.only(need_g):
                    pg, tg, trg, okg = draw_grade_transition_event(r, p, info, tgt, torch.full((n,), a_val, dtype=F, device=dev))
                take_g = need_g & okg
                if bool(take_g.any()):
                    _, infg = operable_interior(pg, tg)
                    pn = {k_: pick(take_g, pg[k_], pn[k_]) for k_ in pn}
                    tn = pick(take_g, tg, tn)
                    inf_n = {k_: pick(take_g, infg[k_], inf_n[k_]) for k_ in inf_n}
                    tr_e = torch.where(take_g, trg, tr_e)
                    kind = torch.where(take_g, torch.full_like(kind, GRADE), kind)
                    is_grade = is_grade | take_g
            ok = ok | is_grade
            grade_done = grade_done + is_grade.long()

        # ---- Family 2: strong_nonlinear branch-flip events (Submode 2B)
        is_flip = torch.zeros(n, dtype=torch.bool, device=dev)
        if family == "strong_nonlinear" and bool(want_flip.any()):
            want_f = exists & ~away & ~ok & want_flip & (flip_done < 2) & r.bern(0.50, n)
            if bool(want_f.any()):
                with r.only(want_f):
                    pf, tf, okf = draw_branch_flip_event(r, p, info, tgt)
                take_f = want_f & okf
                if bool(take_f.any()):
                    _, inff = operable_interior(pf, tf)
                    pn = {k_: pick(take_f, pf[k_], pn[k_]) for k_ in pn}
                    tn = pick(take_f, tf, tn)
                    inf_n = {k_: pick(take_f, inff[k_], inf_n[k_]) for k_ in inf_n}
                    kind = torch.where(take_f, torch.full_like(kind, SP), kind)
                    is_flip = take_f
                    ok = ok | is_flip
                    flip_done = flip_done + is_flip.long()

        # ---- Family 5: turndown explicit load ramp down to [0.06, 0.24] for >=300 steps then recovery
        is_td_shift = torch.zeros(n, dtype=torch.bool, device=dev)
        if family == "turndown":
            want_down = exists & ~away & ~ok & (td_phase == 0) & (e <= 2)
            want_up = exists & ~away & ~ok & (td_phase == 1) & (k >= 340)
            want_td = want_down | want_up
            if bool(want_td.any()):
                with r.only(want_td):
                    u_dst = torch.where(want_down[:, None], r.u(n, NMV, lo=0.07, hi=0.22), r.u(n, NMV, lo=0.50, hi=0.76)) * p["mvm"]
                    q_dst = valve_flow(u_dst, p["gam"], p["mvm"])
                    dss_td = (p["K"][:, :, NMV:] * p["dlev"][:, None, :]).sum(-1) + p["bias"]
                    v_dst = (p["K"][:, :, :NMV] * q_dst[:, None, :]).sum(-1) + dss_td
                    v_dst = torch.where(p["integ"] > 0, info["v"], v_dst)
                    t_dst = torch.where(p["trk"] > 0, _h(v_dst, p), tgt)
                    ok_td, inf_td = operable_interior(p, t_dst)
                take_td = want_td & ok_td
                if bool(take_td.any()):
                    tn = pick(take_td, t_dst, tn)
                    inf_n = {k_: pick(take_td, inf_td[k_], inf_n[k_]) for k_ in inf_n}
                    kind = torch.where(take_td, torch.full_like(kind, SP), kind)
                    tr_e = torch.where(take_td, r.randint(25, 65, n), tr_e)
                    is_td_shift = take_td
                    ok = ok | is_td_shift
                    td_phase = torch.where(take_td & want_down, torch.ones_like(td_phase), torch.where(take_td & want_up, torch.full_like(td_phase, 2), td_phase))

        # ---- Family 3: long_delay_rhp forced 2x throughput shift (for warp > 0)
        is_ld_shift = torch.zeros(n, dtype=torch.bool, device=dev)
        if family == "long_delay_rhp":
            want_ld = exists & ~away & ~ok & (p["warp"] > 0) & ~ld_shifted & (e >= 2)
            if bool(want_ld.any()):
                with r.only(want_ld):
                    # Push jload to opposite side (if MV, move valve; if DV, move DV)
                    jl = p["jload"].long()
                    is_dv_load = jl >= NMV
                    # Try DV shift first if jload is DV
                    q_ld = dict(p)
                    dl_new = p["dlev"].clone()
                    if NDQ > 0:
                        dv_i = (jl - NMV).clamp(0, NDQ - 1)
                        cur_dv = dl_new[torch.arange(n, device=dev), dv_i]
                        tgt_dv = torch.where(cur_dv > 0, torch.full_like(cur_dv, -0.85), torch.full_like(cur_dv, 0.85))
                        dl_new = dl_new.scatter(1, dv_i[:, None], torch.where(is_dv_load, tgt_dv, cur_dv)[:, None]) * p["dact"]
                    q_ld["dlev"] = torch.where(is_dv_load[:, None], dl_new, p["dlev"])
                    # If jload is MV, move that MV to opposite side [0.12 vs 0.85]
                    mv_i = jl.clamp(0, NMV - 1)
                    cur_u = info["un"][torch.arange(n, device=dev), mv_i]
                    dst_u = torch.where(cur_u > 0.50, torch.full_like(cur_u, 0.12), torch.full_like(cur_u, 0.85))
                    u_ld = info["un"].scatter(1, mv_i[:, None], torch.where(~is_dv_load, dst_u, cur_u)[:, None]) * p["mvm"]
                    q_mv = valve_flow(u_ld, p["gam"], p["mvm"])
                    dss_ld = (q_ld["K"][:, :, NMV:] * q_ld["dlev"][:, None, :]).sum(-1) + q_ld["bias"]
                    v_ld = (q_ld["K"][:, :, :NMV] * q_mv[:, None, :]).sum(-1) + dss_ld
                    v_ld = torch.where(p["integ"] > 0, info["v"], v_ld)
                    t_ld = torch.where((~is_dv_load)[:, None] & (p["trk"] > 0), _h(v_ld, q_ld), tgt)
                    ok_ld, inf_ld = operable_interior(q_ld, t_ld)
                take_ld = want_ld & ok_ld
                if bool(take_ld.any()):
                    pn = {k_: pick(take_ld, q_ld[k_], pn[k_]) for k_ in pn}
                    tn = pick(take_ld, t_ld, tn)
                    inf_n = {k_: pick(take_ld, inf_ld[k_], inf_n[k_]) for k_ in inf_n}
                    kind = torch.where(take_ld, torch.where(is_dv_load, torch.full_like(kind, DV), torch.full_like(kind, SP)), kind)
                    is_ld_shift = take_ld
                    ok = ok | is_ld_shift
                    ld_shifted = ld_shifted | take_ld

        # ---- Ordinary interior event retries
        for a_val in ALPHA:
            need = exists & ~ok & (~away | on)
            if not bool(need.any()):
                break
            with r.only(need):
                pc, tc, big_ok = draw_event(
                    r,
                    src[0],
                    src[2],
                    src[1],
                    kind,
                    torch.full((n,), a_val, dtype=F, device=dev),
                    None if tail is None else mend,
                    menu,
                    nsp if menu is not None and menu.turn else None,
                    segs[0] if heavy else None,
                    hit if todo is not None else None,
                    shock=(family == "step_load_shock"),
                    same_sign_dd=(
                        torch.where(shock_kick_due[:, None], shock_last_dd, torch.zeros_like(shock_last_dd))
                        if (family == "step_load_shock" and shock_last_dd is not None)
                        else None
                    ),
                )
            okc, infc = operable_interior(pc, tc)
            take = need & okc & big_ok
            if bool((take & on).any()):
                idx = (take & on).nonzero().flatten()
                pc["rtgt"] = torch.where(pc["trk"] > 0, tc, pc["rtgt"])
                qa, ta = with_cause({k_: v_[idx] for k_, v_ in pc.items()}, tc[idx], {k_: v_[idx] for k_, v_ in cause.items()})
                oka, infa, qa["rtgt"], qa["zal"] = point(qa, ta)
                oka = oka & (qa["dlev"].abs() <= 1.0).all(-1)
                take[idx[~oka]] = False
                good, sel = idx[oka], take & on

                def put_sub(x_, y_):
                    x_ = x_.clone()
                    x_[good] = y_[oka]
                    return x_

                hn = ({k_: pick(sel, pc[k_], hn[0][k_]) for k_ in pc}, pick(sel, tc, hn[1]), {k_: pick(sel, infc[k_], hn[2][k_]) for k_ in infc})
                pc = {k_: put_sub(pc[k_], qa[k_]) for k_ in pc}
                tc = put_sub(tc, ta)
                infc = {k_: put_sub(infc[k_], infa[k_]) for k_ in infc}
            pn = {k_: pick(take, pc[k_], pn[k_]) for k_ in pn}
            tn = pick(take, tc, tn)
            inf_n = {k_: pick(take, infc[k_], inf_n[k_]) for k_ in inf_n}
            ok = ok | take

        rode = on & ok
        if todo is not None:
            hit = hit & ok
            todo = todo & ~hit
            mend = {**mend, **{k_: pick(hit, pn[k_], mend[k_]) for k_ in LASTING}}
        pn["rtgt"] = torch.where((ok & ~rode)[:, None] & (pn["trk"] > 0), tn, pn["rtgt"])
        pn["zal"] = torch.where((ok & ~rode)[:, None], torch.zeros_like(pn["zal"]), pn["zal"])
        nsp = nsp + (ok & ((kind == SP) | (kind == BOTH))).long()

        # ---- Excursions / Boundary Parking
        out = torch.zeros(n, dtype=torch.bool, device=dev)
        gone = torch.zeros(n, dtype=torch.bool, device=dev)
        if menu is not None and menu.pulse > 0:
            gone = ok & ((kind == LOAD) | (kind == DV) | (kind == PROC)) & r.bern(menu.pulse, n) & ~rode & ~hit

        if family == "boundary_park":
            # Force park<->active alternation so every episode achieves >= 2 transitions!
            want_park = exists & ~away & (e < nseg - 1) & ((park_switches < 2) | r.bern(0.75, n))
            idx_exc = want_park.nonzero().flatten()
            tries = 6
        else:
            can_exc = exists & ~away & ~gone & ~hit & ~is_grade & ~is_flip & ~is_td_shift & ~is_ld_shift & (e < nseg - 1)
            idx_exc = (can_exc & r.bern(exc_p, n)).nonzero().flatten()
            tries = EXC_TRIES

        for tr_e_i in range(tries + (4 if family == "boundary_park" else 0)):
            if idx_exc.numel() == 0:
                break
            px, tx, infx, kx, okx = draw_excursion(
                r.sub(idx_exc),
                {k_: v_[idx_exc] for k_, v_ in p.items()},
                {k_: v_[idx_exc] for k_, v_ in info.items()},
                tgt[idx_exc],
                boundary_park=(family == "boundary_park"),
                fallback_mode=(0 if tr_e_i < 4 else (1 if tr_e_i < 7 else 2)) if family == "boundary_park" else 0,
            )
            got = idx_exc[okx]
            if got.numel() > 0:
                def put_e(x_, y_):
                    x_ = x_.clone()
                    x_[got] = y_[okx]
                    return x_

                pn = {k_: put_e(pn[k_], px[k_]) for k_ in pn}
                tn, kind = put_e(tn, tx), put_e(kind, kx)
                inf_n = {k_: put_e(inf_n[k_], infx[k_]) for k_ in inf_n}
                tr_e = torch.where(torch.zeros_like(out).scatter(0, got, True), torch.zeros_like(tr_e), tr_e)
                out[got] = True
            idx_exc = idx_exc[~okx]

        ok = ok | out
        home = picks(out | gone, (p, tgt, info), home)
        if ride > 0 and bool(out.any()):
            new_c = cause_of(p, tgt, pn, tn)
            cause = {k_: pick(out, new_c[k_], cause[k_]) for k_ in cause}
        if ride > 0 or anythin:
            home = picks(rode, hn, home)
        riding = (riding & ~exists) | ((out | rode) if ride > 0 else torch.zeros_like(out))
        before, before_m = picks(exists, (p, tgt, info), before), picks(exists, last_m, before_m)

        back = away & exists & ~rode
        if anythin:
            riding, back = riding | thin, back & ~thin
        pn = {k_: pick(back, home[0][k_], pn[k_]) for k_ in pn}
        tn = pick(back, home[1], tn)
        inf_n = {k_: pick(back, home[2][k_], inf_n[k_]) for k_ in inf_n}
        kind = torch.where(back, torch.full_like(kind, RETURN), kind)
        ok = ok | back
        tr_e = torch.where(back, torch.zeros_like(tr_e), tr_e)

        prev_away = away
        away = (away & ~exists) | out | gone | rode
        if anythin:
            away = away | thin
        park_switches = park_switches + (exists & (away != prev_away)).long()

        p, tgt, info = pn, tn, inf_n
        segs.append(p)
        tgts.append(tgt)
        infos.append(info)
        seg_k[:, e] = torch.where(exists, k, torch.full_like(k, BIG))
        kinds[:, e] = torch.where(ok, kind, torch.full_like(kind, -1))
        delay[:, e] = r.randint(RENEW[0], RENEW[1], n)
        tgt_ramp[:, e] = torch.where(exists & ok, tr_e, torch.zeros_like(tr_e))

        gap = (glo + (ghi - glo) * r.u(n)).floor().long()
        if menu is not None:
            gap = down(gap.to(F) / speed).long().clamp_min(MIN_GAP)
        raw_ramp = torch.where(r.bern(RAMP_P, n), torch.minimum(r.logu(n, lo=5.0, hi=120.0), 0.8 * gap.to(F)).long(), torch.zeros_like(gap))
        if family == "step_load_shock":
            raw_ramp = torch.zeros_like(gap)
        # Synchronize ramp == tgt_ramp on grade transitions!
        ramp[:, e] = torch.where(is_grade, tr_e, raw_ramp)

        travel = ((info["un"] - infos[-2]["un"]).abs() / p["slew"] * p["mvm"]).amax(-1)
        min_gap_tr = up(tgt_ramp[:, e].to(F) + TRAVEL * travel + 0.5 * glo / (1.0 if menu is None else speed)).long()
        gap = torch.maximum(gap, min_gap_tr)
        if family == "turndown":
            # Hold turndown phase for >= 300 steps when entering turndown
            gap = torch.where(is_td_shift & (td_phase == 1), gap.clamp_min(300), gap)
        if family == "step_load_shock" and shock_last_dd is not None:
            # 45% of primary step shocks schedule a co-directional second kick 5-15 steps later (breaks causal sign confusion)
            dd_e = p["dlev"] - infos[-2]["dlev"] if "dlev" in infos[-2] else p["dlev"] - segs[-2]["dlev"]
            did_shock = exists & ok & (kind == LOAD)
            schedule_kick = did_shock & ~shock_kick_due & (e < nseg - 1) & r.bern(0.45, n)
            kick_gap = r.randint(5, 15, n)
            gap = torch.where(schedule_kick, kick_gap, gap)
            shock_last_dd = torch.where(schedule_kick[:, None], dd_e, torch.zeros_like(shock_last_dd))
            shock_kick_due = schedule_kick
        stay_t = down(lineout(p, infos[-2], info, ramp[:, e].to(F), family=family) + STAY * ts).long()
        if family == "boundary_park":
            # Keep boundary_park dwell bounded so >= 2 transitions fit comfortably inside HORIZON=720 (or eff_horizon)
            if extended_h:
                bp_lo = int(round(45 * scale_h))
                bp_hi = max(int(round(165 * scale_h)), int(round(1.2 * float(eff_horizon - 60) / max(1, int(nseg) - 1))))
                stay_t = stay_t.clamp(bp_lo, bp_hi)
                gap = gap.clamp(bp_lo, bp_hi)
            else:
                stay_t = stay_t.clamp(45, 160)
                gap = gap.clamp(45, 165)
        gap = torch.where(out | (rode & constrained(p, tgt)), torch.maximum(gap, stay_t), gap)

        last_m = picks(exists, (k, kinds[:, e], delay[:, e], ramp[:, e], tgt_ramp[:, e]), last_m)
        k = torch.where(exists, k + gap, k)

    if keep is not None:
        keep.update(
            base=(segs[0], tgts[0], infos[0]),
            before=before,
            before_m=before_m,
            last_m=last_m,
            cur=(p, tgt, info),
            home=home,
            away=away,
            k=k,
            turn=nsp,
            riding=riding,
            cause=cause,
            mend=mend,
            field=field,
            family=family,
        )
    return segs, tgts, infos, seg_k, kinds, delay, ramp, tgt_ramp, field, start_parked


# ---------------------------------------------------------------- task arrays, allowances, & ProcessBatch assembly
def task_arrays(p: Mapping[str, torch.Tensor], tgt: torch.Tensor) -> dict[str, torch.Tensor]:
    """Build per-segment published task arrays with decoupled display span `disp_lo/disp_hi`."""
    trk, zon, dvr = p["trk"] > 0, p["zon"] > 0, p["dvr"] > 0
    one, zero = torch.ones_like(tgt), torch.zeros_like(tgt)
    dlo = p.get("disp_lo", zero)
    dhi = p.get("disp_hi", one)
    plo = torch.where(zon & torch.isfinite(p["lo"]), p["lo"], dlo)
    phi = torch.where(zon & torch.isfinite(p["hi"]), p["hi"], dhi)
    plo = torch.where(dvr, -one, plo)
    phi = torch.where(dvr, one, phi)
    full = torch.where(trk, tgt, 0.5 * (plo + phi))
    scale = torch.where(trk, p["bandf"], (0.5 * (phi - plo)).clamp_min(1e-6))
    lo = torch.where(zon & torch.isfinite(p["lo"]), p["lo"], -1e6 * one)
    hi = torch.where(zon & torch.isfinite(p["hi"]), p["hi"], 1e6 * one)
    # Explicit operator-known active-bound booleans (#508): never inferred from display span plo/phi.
    # NOTE (#742): `lo_active`/`hi_active` keep legacy `1.0` on tracked CVs (display-range presence)
    # for backward compatibility; hard process-limit enforcement is governed strictly by finite
    # `lo > -5e5` / `hi < 5e5` (exposed opt-in via `observe(..., include_cv_limit_semantics=True)`).
    lo_active = torch.where(trk, one, torch.where(zon, torch.isfinite(p["lo"]).to(tgt.dtype), zero))
    hi_active = torch.where(trk, one, torch.where(zon, torch.isfinite(p["hi"]).to(tgt.dtype), zero))
    return dict(
        tgt=full,
        plo=plo,
        phi=phi,
        scale=scale,
        cvw=p["cvw"],
        lo=lo,
        hi=hi,
        lo_active=lo_active,
        hi_active=hi_active,
        ulo=p["ulo"],
        uhi=p["uhi"],
        rtgt=torch.where(trk, p["rtgt"], full),
    )


def compute_allowances(
    segs: list[dict[str, torch.Tensor]],
    infos: list[dict[str, torch.Tensor]],
    tasks: list[dict[str, torch.Tensor]],
    field: Mapping[str, torch.Tensor],
    seg_k: torch.Tensor,
    kinds: torch.Tensor,
    ramp: torch.Tensor,
    *,
    family: str = "standard_v2",
) -> torch.Tensor:
    """Compute scoring allowances `(alo, ahi, blo, bhi)` and hold durations `hold_k`."""
    has_d = field["ou_s"].shape[1] > 0
    if has_d:
        sig = field["ou_s"] / torch.sqrt((1.0 - field["ou_a"] ** 2).clamp_min(1e-12))
        per_amp = field["per_amp"].abs().sum(-1) + field["pulse_amp"].abs()
    for p, info, t in zip(segs, infos, tasks):
        if has_d:
            E = unremovable(p, info) * (p["integ"] == 0)[:, :, None].to(F)
            wide = 2.0 * torch.sqrt(((E * sig[:, None, :]) ** 2).sum(-1)) + (E.abs() * per_amp[:, None, :]).sum(-1)
        else:
            wide = torch.zeros_like(t["tgt"])
        es = (t["rtgt"] - t["tgt"]) / p["bandf"] * p["trk"]
        t["alo"] = (es - wide * p["trk"]).clamp_max(0.0)
        t["ahi"] = (es + wide * p["trk"]).clamp_min(0.0) + torch.where(p["zal"] > 0, p["zal"] + wide, torch.zeros_like(wide)) * p["zon"]
    p0 = segs[0]
    ts = settling(p0, family=family)
    hold = torch.zeros_like(seg_k)
    for e in range(1, len(tasks)):
        was = constrained(segs[e - 1], tasks[e - 1]["tgt"])
        back = was & ((segs[e]["dlev"] != segs[e - 1]["dlev"]).any(-1) | (kinds[:, e] == PROC) | (kinds[:, e] == BOTH))
        hold[:, e] = torch.where(back, down(ramp[:, e].to(F) + ts).long(), hold[:, e])
        tasks[e]["blo"] = torch.minimum(tasks[e]["alo"], tasks[e - 1]["alo"])
        tasks[e]["bhi"] = torch.maximum(tasks[e]["ahi"], tasks[e - 1]["ahi"])
    tasks[0]["blo"], tasks[0]["bhi"] = tasks[0]["alo"], tasks[0]["ahi"]
    return hold


def _build_single_family(
    r: Rng,
    n: int,
    *,
    seed: int,
    dims: tuple[int, int, int, int],
    family: str,
    device: Union[str, torch.device],
    dtype: torch.dtype,
    nseg: int,
    dmax: int,
    permute_slots: bool,
    blind: bool,
    quiet: bool,
    faults_prob: float,
    exc_p: float,
    menu: Optional[Menu],
    stock_p: Optional[float],
    iz_p: Optional[float],
    shape: Optional[dict[str, Any]],
    family_opts: Optional[dict[str, Any]],
    after_tail: Optional[dict[str, Any]],
    row_perm_override: Optional[torch.Tensor] = None,
    mv_perm_override: Optional[torch.Tensor] = None,
    logical_dims: Optional[tuple[int, int, int, int]] = None,
    dv_sens_delay_max: int = 0,
    dv_sens_delay_override: Optional[torch.Tensor] = None,
    episode_horizon: Optional[int] = None,
    event_anchor_tick: Optional[int] = None,
    event_rollout_horizon: Optional[int] = None,
    event_phase_mode: str = "legacy",
    independent_readback: bool = False,
    independent_readback_modes: Optional[Sequence[str]] = None,
    independent_readback_delay_choices: Sequence[int] = (1, 2, 3),
    rb_override: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    interlock_sides: str = "bilateral",
) -> ProcessBatch:
    _validate_event_phase_mode(event_phase_mode)
    if interlock_sides not in ("bilateral", "active_work_order"):
        raise ValueError(
            f"Unsupported interlock_sides={interlock_sides!r}; expected 'bilateral' or 'active_work_order'"
        )
    eff_horizon = HORIZON if (episode_horizon is None or int(episode_horizon) <= HORIZON) else int(episode_horizon)
    NCV, NMV, ND, NQ, NDQ, NU = sizes_of(dims)
    eff_logical_dims = tuple(logical_dims) if logical_dims is not None else tuple(dims)
    keep: dict[str, Any] = {}
    segs, tgts, infos, seg_k, kinds, delay, ramp, tgt_ramp, field, start_parked = draw_episode(
        r,
        n,
        exc_p=exc_p,
        dims=dims,
        family=family,
        tail=after_tail,
        keep=keep,
        menu=menu,
        nseg=nseg,
        stock_p=stock_p,
        iz_p=iz_p,
        shape=shape,
        family_opts=family_opts,
        logical_dims=eff_logical_dims,
        episode_horizon=episode_horizon,
    )
    if quiet:
        field = {k_: torch.zeros_like(v_) for k_, v_ in field.items()}
        keep["field"] = field

    if menu is not None and menu.wander != 1.0 and NDQ > 0:
        field = dict(field)
        field["ou_s"] = field["ou_s"] * menu.wander
        field["per_amp"] = field["per_amp"] * menu.wander
        field["pulse_amp"] = field["pulse_amp"] * menu.wander

    s0 = 0 if after_tail is None else CARRIED - 1
    dev = torch.device(device)
    to = lambda a: a.to(dev, dtype)  # noqa: E731
    p0 = segs[0]
    hid = held(p0)
    pc = dict(p0, mvm=p0["mvm"] * (~hid).to(F), link=p0["link"] * (~hid)[:, None, :].to(F)) if bool(hid.any()) else p0

    lay, _ = pack_layout(p0, SEG_FIELDS)
    P_flat = to(torch.stack([flatten_fields(p, SEG_FIELDS) for p in segs], 1))
    tasks = [task_arrays(p, t) for p, t in zip(segs, tgts)]
    hold_k = (seg_k + compute_allowances(segs, infos, tasks, field, seg_k, kinds, ramp, family=family)).to(dev)
    tlay, _ = pack_layout(tasks[0], TASK_FIELDS)
    T_flat = to(torch.stack([flatten_fields(t, TASK_FIELDS) for t in tasks], 1))
    seg_k_d, kinds_d, ramp_d = seg_k.to(dev), kinds.to(dev), to(ramp)
    tgt_ramp_d = tgt_ramp.to(dev)
    k_first = seg_k_d[:, s0 + 1].clamp(0, eff_horizon) if nseg > s0 + 1 else torch.zeros(n, dtype=torch.long, device=dev)
    line = [lineout(p0, infos[max(e - 1, 0)], infos[e], ramp[:, e].to(F), family=family) for e in range(nseg)]
    settled_k = (seg_k + up(torch.stack(line, 1)).long()).to(dev)

    keep_c = (
        "trk",
        "zon",
        "dvr",
        "prc",
        "mvm",
        "dact",
        "uact",
        "link",
        "rst",
        "spr",
        "stock",
        "iz",
        "integ",
        "tint",
        "lam",
        "vc",
        "nlag",
        "bias",
        "bandf",
        "sband",
        "aa",
        "slew",
        "c_seat",
        "warp",
        "uref",
        "kap",
        "dt",
        "nm",
        "T",
        "rth",
        "store",
        "arch",
        "linear",
        "mech",
        "psign",
    )
    c: dict[str, torch.Tensor] = {q: to(pc[q]) for q in keep_c}
    c.update({q: to(v) for q, v in field.items()})
    c["rowm"] = to(((p0["prc"] + p0["dvr"]) > 0).to(F))
    c["jload"] = p0["jload"].long().to(dev)
    c["dvsel"] = p0["dvsel"].long().to(dev)
    c["curve_kind"] = p0["curve_kind"].long().to(dev)
    c["mrow"] = torch.zeros(n, NCV, dtype=dtype, device=dev)
    if bool(hid.any()):
        c["mvf"] = to(p0["mvm"])
    if dv_sens_delay_override is not None:
        c["dv_sens_delay"] = dv_sens_delay_override.to(device=dev, dtype=torch.long)
    elif int(dv_sens_delay_max) > 0 and ND > 0:
        cap_dv_s = min(int(dv_sens_delay_max), int(dmax))
        r_dvs = Rng((int(seed) ^ 0x51A9D73) & ((1 << 63) - 1), device="cpu", dtype=F)
        c["dv_sens_delay"] = (r_dvs.randint(0, cap_dv_s, n, NCV) * (p0["dvr"] > 0).long()).to(dev)

    # Initial state: 50% displaced off steady point; boundary_park start_parked ALWAYS displaced inward off limit!
    r_init = r.fork()
    un, v = infos[s0]["un"], infos[s0]["v"]
    if after_tail is None:
        off = r_init.bern(0.0 if quiet else (0.90 if family == "safety_trip_unstable" else 0.50), n)[:, None]
        u0 = torch.where(off, torch.minimum(torch.maximum(un + r_init.u(n, NMV, lo=-0.15, hi=0.15), p0["ulo"]), p0["uhi"]), un) * p0["mvm"]
        v0 = torch.where(off & (p0["integ"] > 0), v + p0["bandf"] * r_init.u(n, NCV, lo=-5.0, hi=5.0), v)
        if family == "safety_trip_unstable" and not quiet:
            is_u_row = p0["lam"] > 0
            u_kick = r_init.sign(n, NCV) * r_init.u(n, NCV, lo=1.5, hi=3.5) * p0["bandf"]
            v0 = torch.where(is_u_row, v + u_kick, v0)
        if family == "boundary_park" and not quiet and bool(start_parked.any()):
            at_lo = (un <= p0["ulo"] + 1e-5) & (p0["mvm"] > 0)
            at_hi = (un >= p0["uhi"] - 1e-5) & (p0["mvm"] > 0)
            disp = r_init.u(n, NMV, lo=0.12, hi=0.35)
            u_push_in = torch.where(at_lo, torch.minimum(p0["ulo"] + disp, p0["uhi"]), torch.where(at_hi, torch.maximum(p0["uhi"] - disp, p0["ulo"]), un))
            u0 = torch.where(start_parked[:, None] & (at_lo | at_hi), u_push_in, u0) * p0["mvm"]
    else:
        u0, v0 = un * p0["mvm"], v

    start = dict(
        un=to(un),
        u=to(u0),
        v=to(v0),
        ue=to(infos[s0]["ue"]),
        tgt=to(tgts[s0]),
        mx=torch.zeros(n, 1, dtype=dtype, device=dev),
    )

    # Full CV & MV slot permutation (preserving across next_window)
    r_perm = r.fork()
    if row_perm_override is not None:
        row_perm = row_perm_override.to(dev, torch.long)
        mv_perm = mv_perm_override.to(dev, torch.long) if mv_perm_override is not None else None
    elif permute_slots:
        row_perm = torch.argsort(r_perm.u(n, NCV), dim=-1).to(dev)
        mv_perm = torch.argsort(r_perm.u(n, NMV), dim=-1).to(dev)
    else:
        row_perm = None
        mv_perm = None

    # Declarative FaultSpec (multi_fault_stress -> 100%, async_lab_fouling -> >=85%, or global faults_prob)
    if quiet:
        eff_fprob = 0.0
    elif family == "multi_fault_stress":
        eff_fprob = 1.0
    elif family == "async_lab_fouling":
        eff_fprob = max(0.85, float(faults_prob))
    else:
        eff_fprob = float(faults_prob)
    fault_spec: Optional[FaultSpec] = None
    fault_regime_t: Optional[torch.Tensor] = None
    if eff_fprob > 0.0:
        flt_sched_box: dict[str, Any] = {}
        fs_raw = draw_faults(
            r.fork(),
            p0,
            k_first.cpu(),
            prob=eff_fprob,
            episode_horizon=episode_horizon,
            event_anchor_tick=event_anchor_tick,
            event_rollout_horizon=event_rollout_horizon,
            event_phase_mode=event_phase_mode,
            phase_seed=int(seed),
            out_schedule=flt_sched_box,
        )
        fault_regime_t = flt_sched_box.get("fault_regime")
        if bool(fs_raw.active.any()):
            fault_spec = fs_raw.to(dev, dtype)

    # Real synthetic safety interlocks (`trip_lo`/`trip_hi`) & inner-loop curtailment (`CapSpec`)
    cap_spec: Optional[CapSpec] = None
    cap_regime_t: Optional[torch.Tensor] = None
    if family in ("safety_trip_unstable", "constraint_conflict_cascade"):
        r_safe = r.fork()
        lo_all = torch.stack([tk["lo"] for tk in tasks], dim=0).amin(dim=0)
        hi_all = torch.stack([tk["hi"] for tk in tasks], dim=0).amax(dim=0)
        tgt_lo_all = torch.stack(tgts, dim=0).amin(dim=0)
        tgt_hi_all = torch.stack(tgts, dim=0).amax(dim=0)
        v_lo_ref = torch.minimum(p0["vc"], v0)
        v_hi_ref = torch.maximum(p0["vc"], v0)
        fin_lo = lo_all > -1e4
        fin_hi = hi_all < 1e4
        lo_ref = torch.where(fin_lo, torch.minimum(lo_all, v_lo_ref), v_lo_ref - 0.12)
        hi_ref = torch.where(fin_hi, torch.maximum(hi_all, v_hi_ref), v_hi_ref + 0.12)
        half_z = (0.5 * (hi_ref - lo_ref)).clamp(0.10, 0.30)
        is_unstab = p0["lam"] > 0
        is_iz_row = (p0["zon"] > 0) & (p0["integ"] > 0)
        z_margin = r_safe.u(n, NCV, lo=1.8, hi=3.2) * half_z
        t_margin = (r_safe.u(n, NCV, lo=14.0, hi=24.0) * p0["bandf"].clamp_min(1e-3)).clamp(0.28, 0.70)
        trip_lo = torch.full((n, NCV), float("-inf"), dtype=F, device=lo_all.device)
        trip_hi = torch.full((n, NCV), float("inf"), dtype=F, device=lo_all.device)
        # Disclosure contract (#792):
        #   - "bilateral" (default, legacy bit-exact): independent physical containment interlocks
        #     guard both sides of integrating zone and unstable rows, even when a zone work order
        #     only enables one side. Use `RolloutResult.interlock_audit` / `compute_interlock_audit`
        #     to distinguish active work-order violation trips from independent-interlock trips.
        #   - "active_work_order": restrict zone-row synthetic interlocks to sides with an active
        #     finite work-order limit (`fin_lo` / `fin_hi`) so one-sided zone work orders never trip
        #     on their disabled side.
        zone_trip_base = is_iz_row | (is_unstab & (p0["zon"] > 0))
        if interlock_sides == "active_work_order":
            zone_lo_mask = zone_trip_base & fin_lo
            zone_hi_mask = zone_trip_base & fin_hi
        else:
            zone_lo_mask = zone_trip_base
            zone_hi_mask = zone_trip_base
        trip_lo = torch.where(zone_lo_mask, lo_ref - z_margin, trip_lo)
        trip_hi = torch.where(zone_hi_mask, hi_ref + z_margin, trip_hi)
        trip_lo = torch.where(is_unstab & (p0["trk"] > 0), torch.minimum(tgt_lo_all, v_lo_ref) - t_margin, trip_lo)
        trip_hi = torch.where(is_unstab & (p0["trk"] > 0), torch.maximum(tgt_hi_all, v_hi_ref) + t_margin, trip_hi)
        c["trip_lo"] = to(trip_lo)
        c["trip_hi"] = to(trip_hi)

        if (not quiet) and family == "constraint_conflict_cascade" and NMV >= 2:
            cap_act = torch.zeros(n, NMV, dtype=torch.bool)
            cap_k0 = torch.zeros(n, NMV, dtype=torch.long)
            cap_dur = torch.ones(n, NMV, dtype=torch.long)
            cap_lo = torch.zeros(n, NMV, dtype=F)
            cap_hi = torch.ones(n, NMV, dtype=F)
            has2 = (p0["mvm"][:, 0] > 0) & (p0["mvm"][:, 1] > 0)
            k0_c = r_safe.randint(40, 140, n)
            dur_c = r_safe.randint(60, 140, n)
            d_cut = r_safe.u(n, lo=0.18, hi=0.34)
            is_shortage = r_safe.bern(0.50, n)
            u_in_nom = un[:, 0]
            hi_cut = (u_in_nom - d_cut).clamp(0.08, 0.80)
            lo_cut = (u_in_nom + d_cut).clamp(0.20, 0.92)
            cap_act[:, 0] = has2
            cap_k0[:, 0] = k0_c
            cap_dur[:, 0] = dur_c
            cap_lo[:, 0] = torch.where(is_shortage, torch.zeros_like(lo_cut), lo_cut)
            cap_hi[:, 0] = torch.where(is_shortage, hi_cut, torch.ones_like(hi_cut))
            expose_obs = r_safe.bern(0.85, n)
            narrow_lim = expose_obs & r_safe.bern(0.45, n)
            cap_spec = CapSpec(
                active=cap_act,
                k0=cap_k0,
                dur=cap_dur,
                cap_lo=cap_lo,
                cap_hi=cap_hi,
                expose_obs=expose_obs,
                narrow_lim=narrow_lim,
            ).to(dev, dtype)
            if event_anchor_tick is not None and event_phase_mode == "five_regime":
                cap_spec, cap_regime_t = reanchor_cap_spec_five_regime(
                    cap_spec,
                    seed=int(seed),
                    anchor_tick=int(event_anchor_tick),
                    rollout_horizon=event_rollout_horizon,
                )

    fid = torch.full((n,), FAMILY_IDS[family], dtype=torch.long, device=dev)
    if rb_override is not None:
        rb_m_cpu, rb_d_cpu, rb_sp_cpu = rb_override
        c["rb_mode"] = rb_m_cpu.to(device=dev, dtype=torch.long)
        c["rb_delay"] = rb_d_cpu.to(device=dev, dtype=torch.long)
        c["rb_stale_period"] = rb_sp_cpu.to(device=dev, dtype=torch.long)
    elif independent_readback:
        mode_map = {"normal": 0, "none": 1, "stale": 2, "delayed": 3}
        raw_modes = ("normal", "none", "stale", "delayed") if independent_readback_modes is None else tuple(independent_readback_modes)
        if not raw_modes:
            raise ValueError("independent_readback_modes must be non-empty")
        mode_ids = []
        for m_nm in raw_modes:
            mk = str(m_nm).strip().lower()
            if mk not in mode_map:
                raise ValueError(f"Unsupported independent_readback mode {m_nm!r}; expected one of {tuple(mode_map)}")
            mode_ids.append(mode_map[mk])
        del_choices = [max(1, int(x)) for x in independent_readback_delay_choices]
        if not del_choices:
            del_choices = [2]
        mask64 = (1 << 64) - 1

        def _sm64(x_i: int) -> int:
            z = (int(x_i) + 0x9E3779B97F4A7C15) & mask64
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
            return (z ^ (z >> 31)) & mask64

        rb_mode_t = torch.zeros((n, NMV), dtype=torch.long)
        rb_delay_t = torch.zeros((n, NMV), dtype=torch.long)
        rb_stale_t = torch.zeros((n, NMV), dtype=torch.long)
        for u_i in range(n):
            for j_i in range(NMV):
                hm = _sm64((int(seed) & mask64) ^ ((u_i + 1) * 0x9E3779B185EBCA87) ^ ((j_i + 1) * 0xC2B2AE3D27D4EB4F))
                hd = _sm64(hm ^ 0x165667B19E3779F9)
                mid = mode_ids[int(hm) % len(mode_ids)]
                rb_mode_t[u_i, j_i] = mid
                rb_delay_t[u_i, j_i] = del_choices[int(hd) % len(del_choices)] if mid == 3 else 0
        c["rb_mode"] = rb_mode_t.to(device=dev, dtype=torch.long)
        c["rb_delay"] = rb_delay_t.to(device=dev, dtype=torch.long)
        c["rb_stale_period"] = rb_stale_t.to(device=dev, dtype=torch.long)
    window_idx = 0 if after_tail is None else int(after_tail.get("window", 0)) + 1
    keep.update(
        window=window_idx,
        dims=dims,
        logical_dims=eff_logical_dims,
        nseg=nseg,
        dmax=dmax,
        exc_p=exc_p,
        quiet=quiet,
        blind=blind,
        faults_prob=faults_prob,
        permute_slots=permute_slots,
        row_perm=row_perm.cpu() if row_perm is not None else None,
        mv_perm=mv_perm.cpu() if mv_perm is not None else None,
        menu=menu,
        seed=int(seed),
    )
    if "dv_sens_delay" in c:
        keep["dv_sens_delay"] = c["dv_sens_delay"].cpu()
    if "rb_mode" in c:
        keep["rb_override"] = (
            c["rb_mode"].cpu(),
            c["rb_delay"].cpu(),
            c["rb_stale_period"].cpu(),
        )
    if interlock_sides != "bilateral":
        keep["interlock_sides"] = interlock_sides

    batch_meta: dict[str, Any] = dict(
        family=family,
        window=window_idx,
        logical_dims=list(eff_logical_dims),
        storage_dims=list(dims),
        tail=keep,
        start_parked=start_parked.cpu(),
        segs_cpu=segs,
        tgts_cpu=tgts,
    )
    if (event_anchor_tick is not None) or (event_phase_mode != "legacy") or (episode_horizon is not None):
        batch_meta["event_schedule"] = _summarize_cap_fault_schedule_meta(
            n,
            anchor_tick=event_anchor_tick,
            rollout_horizon=event_rollout_horizon,
            episode_horizon=eff_horizon,
            phase_mode=event_phase_mode,
            cap_spec=cap_spec,
            fault_spec=fault_spec,
            cap_regime=cap_regime_t,
            fault_regime=fault_regime_t,
        )

    return ProcessBatch(
        n=n,
        dims=dims,
        P=P_flat,
        lay=lay,
        T=T_flat,
        tlay=tlay,
        c=c,
        start=start,
        seg_k=seg_k_d,
        kinds=kinds_d,
        ramp=ramp_d,
        hold_k=hold_k,
        k_first=k_first,
        settled_k=settled_k,
        tgt_ramp=tgt_ramp_d,
        s0=s0,
        dmax=dmax,
        seed=int(seed) + 90_001,
        faults=fault_spec,
        cap=cap_spec,
        row_perm=row_perm,
        mv_perm=mv_perm,
        blind=blind,
        family_id=fid,
        meta=batch_meta,
    )


def concat_batches(batches: Sequence[ProcessBatch], *, order: Optional[torch.Tensor] = None) -> ProcessBatch:
    """Concatenate homogeneous `ProcessBatch` objects into one unified batch (optionally reordering episodes)."""
    if not batches:
        raise ValueError("concat_batches requires at least one ProcessBatch")
    if len(batches) == 1 and order is None:
        return batches[0]
    b0 = batches[0]
    dev, dt = b0.device, b0.dtype
    n_tot = sum(b.n for b in batches)

    def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
        out = torch.cat(xs, dim=0)
        return out[order] if order is not None else out

    P = _cat([b.P for b in batches])
    T = _cat([b.T for b in batches])
    seg_k = _cat([b.seg_k for b in batches])
    kinds = _cat([b.kinds for b in batches])
    ramp = _cat([b.ramp for b in batches])
    hold_k = _cat([b.hold_k for b in batches])
    k_first = _cat([b.k_first for b in batches])
    settled_k = _cat([b.settled_k for b in batches])

    has_tr = any(b.tgt_ramp is not None for b in batches)
    tgt_ramp = _cat([b.tgt_ramp if b.tgt_ramp is not None else torch.zeros_like(b.seg_k) for b in batches]) if has_tr else None

    all_c_keys = list(b0.c.keys())
    for b in batches[1:]:
        for k_ in b.c:
            if k_ not in all_c_keys:
                all_c_keys.append(k_)
    c_merged: dict[str, torch.Tensor] = {}
    for k_ in all_c_keys:
        if k_ == "mvf":
            c_merged[k_] = _cat([b.c.get("mvf", b.c["mvm"]) for b in batches])
        elif k_ == "trip_lo":
            ref = next(b.c[k_] for b in batches if k_ in b.c)
            c_merged[k_] = _cat([b.c[k_] if k_ in b.c else torch.full((b.n, *ref.shape[1:]), float("-inf"), dtype=ref.dtype, device=dev) for b in batches])
        elif k_ == "trip_hi":
            ref = next(b.c[k_] for b in batches if k_ in b.c)
            c_merged[k_] = _cat([b.c[k_] if k_ in b.c else torch.full((b.n, *ref.shape[1:]), float("inf"), dtype=ref.dtype, device=dev) for b in batches])
        else:
            ref = next(b.c[k_] for b in batches if k_ in b.c)
            c_merged[k_] = _cat([b.c[k_] if k_ in b.c else torch.zeros((b.n, *ref.shape[1:]), dtype=ref.dtype, device=dev) for b in batches])

    max_mx = max(b.start["mx"].shape[1] for b in batches)
    start_merged: dict[str, torch.Tensor] = {}
    for k_ in b0.start:
        if k_ == "mx":
            start_merged[k_] = _cat([torch.nn.functional.pad(b.start["mx"], (0, max_mx - b.start["mx"].shape[1])) for b in batches])
        else:
            start_merged[k_] = _cat([b.start[k_] for b in batches])

    has_rp = any(b.row_perm is not None for b in batches)
    if has_rp:
        id_r = torch.arange(b0.ncv, device=dev, dtype=torch.long)
        row_perm = _cat([b.row_perm if b.row_perm is not None else id_r[None].expand(b.n, -1) for b in batches])
    else:
        row_perm = None
    has_mp = any(b.mv_perm is not None for b in batches)
    if has_mp:
        id_m = torch.arange(b0.nmv, device=dev, dtype=torch.long)
        mv_perm = _cat([b.mv_perm if b.mv_perm is not None else id_m[None].expand(b.n, -1) for b in batches])
    else:
        mv_perm = None

    has_f = any(b.faults is not None for b in batches)
    if has_f:
        max_slots = max(b.faults.n_slots for b in batches if b.faults is not None)
        flist = []
        for b in batches:
            if b.faults is None:
                flist.append(FaultSpec.empty(b.n, b.ncv, b.nmv, slots=max_slots, device=dev, dtype=dt))
            elif b.faults.n_slots < max_slots:
                pad_f = FaultSpec.empty(b.n, b.ncv, b.nmv, slots=max_slots - b.faults.n_slots, device=dev, dtype=dt)
                flist.append(FaultSpec.combine([b.faults, pad_f]))
            else:
                flist.append(b.faults)
        faults_m = FaultSpec(
            active=_cat([f_.active for f_ in flist]),
            kind=_cat([f_.kind for f_ in flist]),
            row_mask=_cat([f_.row_mask for f_ in flist]),
            mv_mask=_cat([f_.mv_mask for f_ in flist]),
            k0=_cat([f_.k0 for f_ in flist]),
            dur=_cat([f_.dur for f_ in flist]),
            param=_cat([f_.param for f_ in flist]),
            flagged=_cat([f_.flagged for f_ in flist]),
        )
    else:
        faults_m = None

    has_cap = any(b.cap is not None for b in batches)
    if has_cap:
        clist = []
        for b in batches:
            if b.cap is not None:
                clist.append(b.cap)
            else:
                clist.append(
                    CapSpec(
                        active=torch.zeros(b.n, b.nmv, dtype=torch.bool, device=dev),
                        k0=torch.zeros(b.n, b.nmv, dtype=torch.long, device=dev),
                        dur=torch.ones(b.n, b.nmv, dtype=torch.long, device=dev),
                        cap_lo=torch.zeros(b.n, b.nmv, dtype=dt, device=dev),
                        cap_hi=torch.ones(b.n, b.nmv, dtype=dt, device=dev),
                        expose_obs=torch.zeros(b.n, dtype=torch.bool, device=dev),
                        narrow_lim=torch.zeros(b.n, dtype=torch.bool, device=dev),
                    )
                )
        cap_m: Optional[CapSpec] = CapSpec(
            active=_cat([c_.active for c_ in clist]),
            k0=_cat([c_.k0 for c_ in clist]),
            dur=_cat([c_.dur for c_ in clist]),
            cap_lo=_cat([c_.cap_lo for c_ in clist]),
            cap_hi=_cat([c_.cap_hi for c_ in clist]),
            expose_obs=_cat([c_.expose_obs for c_ in clist]),
            narrow_lim=_cat([c_.narrow_lim for c_ in clist]),
        )
    else:
        cap_m = None

    fid_m = _cat([b.family_id if b.family_id is not None else torch.zeros(b.n, dtype=torch.long, device=dev) for b in batches])

    # Per-episode seeds preserve exact independence under concatenation
    seeds_list = []
    for b in batches:
        if isinstance(b.seed, torch.Tensor):
            seeds_list.append(b.seed.to(dev, torch.int64))
        else:
            s_base = (int(b.seed) * 1315423911) & 0x3FFFFFFFFFFFFFFF
            seeds_list.append(torch.arange(b.n, dtype=torch.int64, device=dev) + s_base)
    seed_m = _cat(seeds_list)

    # Preserve continuation state cleanly for both raw single-family batches and sliced/composed batches (#523)
    if all(b.meta.get("tail") is not None and b.continuable for b in batches):
        meta_out: dict[str, Any] = dict(
            mixed=True,
            sub_tails=[b.meta.get("tail") for b in batches],
            sub_counts=[b.n for b in batches],
            order=order.cpu() if order is not None else None,
            window=b0.meta.get("window", 0),
            continuable=True,
        )
    elif all(b.continuable for b in batches):
        meta_out = dict(
            mixed=True,
            _concat_sources=list(batches),
            _concat_order=order.cpu() if order is not None else None,
            window=b0.meta.get("window", 0),
            continuable=True,
        )
    else:
        meta_out = dict(
            mixed=True,
            window=b0.meta.get("window", 0),
            continuable=False,
            frozen_replay_only=True,
        )
    merged_sched = _concat_event_schedules(batches, order)
    if merged_sched is not None:
        meta_out["event_schedule"] = merged_sched

    ord_list = order.detach().cpu().tolist() if order is not None else None

    def _reorder_seq(seq: list[Any]) -> list[Any]:
        return [seq[i] for i in ord_list] if ord_list is not None else seq

    mg_merged: list[MechGroupRuntime] = []
    if any(b.mech_groups for b in batches):
        old_to_new: Optional[dict[int, list[int]]] = None
        if ord_list is not None:
            old_to_new = {}
            for new_i, old_i in enumerate(ord_list):
                old_to_new.setdefault(int(old_i), []).append(new_i)
        off = 0
        for b in batches:
            for g in b.mech_groups:
                if old_to_new is None:
                    mg_merged.append(
                        MechGroupRuntime(
                            idx=(g.idx + off).clone(),
                            ar=g.ar.clone(),
                            m=g.m,
                            din=g.din.clone(),
                            chan=g.chan.clone(),
                            wbase=g.wbase.clone(),
                            wscale=g.wscale.clone(),
                            rlo=g.rlo.clone(),
                            rspan=g.rspan.clone(),
                            orow=g.orow.clone(),
                            P=g.P.clone(),
                            x0=g.x0.clone(),
                        )
                    )
                else:
                    sel_local: list[int] = []
                    sel_new: list[int] = []
                    for loc_i, orig_u in enumerate(g.idx.detach().cpu().tolist()):
                        for ni in old_to_new.get(off + int(orig_u), ()):
                            sel_local.append(loc_i)
                            sel_new.append(ni)
                    if not sel_local:
                        continue
                    loc_t = torch.tensor(sel_local, dtype=torch.long, device=dev)
                    new_t = torch.tensor(sel_new, dtype=torch.long, device=dev)
                    mg_merged.append(
                        MechGroupRuntime(
                            idx=new_t,
                            ar=torch.arange(len(sel_local), dtype=torch.long, device=dev),
                            m=g.m.sub(loc_t),
                            din=g.din[loc_t].clone(),
                            chan=g.chan[loc_t].clone(),
                            wbase=g.wbase[loc_t].clone(),
                            wscale=g.wscale[loc_t].clone(),
                            rlo=g.rlo[loc_t].clone(),
                            rspan=g.rspan[loc_t].clone(),
                            orow=g.orow[loc_t].clone(),
                            P=g.P[loc_t].clone(),
                            x0=g.x0[loc_t].clone(),
                        )
                    )
            off += b.n

    if all(isinstance(b.meta.get("phys_map"), dict) for b in batches):
        pm_keys = ("cv_offset", "cv_scale", "mv_offset", "mv_scale")
        if all(all(isinstance(b.meta["phys_map"].get(pk), torch.Tensor) for pk in pm_keys) for b in batches):
            meta_out["phys_map"] = {pk: _cat([b.meta["phys_map"][pk].to(dev, dt) for b in batches]) for pk in pm_keys}

    if any(isinstance(b.meta.get("declared_cv_lo"), torch.Tensor) for b in batches):
        meta_out["declared_cv_lo"] = _cat(
            [
                b.meta["declared_cv_lo"].to(dev, dt)
                if isinstance(b.meta.get("declared_cv_lo"), torch.Tensor)
                else torch.full((b.n, b.ncv), -math.inf, dtype=dt, device=dev)
                for b in batches
            ]
        )
    if any(isinstance(b.meta.get("declared_cv_hi"), torch.Tensor) for b in batches):
        meta_out["declared_cv_hi"] = _cat(
            [
                b.meta["declared_cv_hi"].to(dev, dt)
                if isinstance(b.meta.get("declared_cv_hi"), torch.Tensor)
                else torch.full((b.n, b.ncv), math.inf, dtype=dt, device=dev)
                for b in batches
            ]
        )

    has_urn = any("unit_row_names" in b.meta for b in batches) or len({b.row_names for b in batches}) > 1
    if has_urn:
        urn_all: list[tuple[str, ...]] = []
        for b in batches:
            u = b.meta.get("unit_row_names")
            if isinstance(u, (list, tuple)) and len(u) == b.n:
                urn_all.extend(tuple(str(x) for x in r) for r in u)
            else:
                urn_all.extend([tuple(b.row_names)] * b.n)
        meta_out["unit_row_names"] = tuple(_reorder_seq(urn_all))

    has_umn = any("unit_mv_names" in b.meta for b in batches) or len({b.mv_names for b in batches}) > 1
    if has_umn:
        umn_all: list[tuple[str, ...]] = []
        for b in batches:
            u = b.meta.get("unit_mv_names")
            if isinstance(u, (list, tuple)) and len(u) == b.n:
                umn_all.extend(tuple(str(x) for x in m) for m in u)
            else:
                umn_all.extend([tuple(b.mv_names)] * b.n)
        meta_out["unit_mv_names"] = tuple(_reorder_seq(umn_all))

    if any("unit_row_units" in b.meta for b in batches):
        uru_all: list[tuple[str, ...]] = []
        for b in batches:
            u = b.meta.get("unit_row_units")
            if isinstance(u, (list, tuple)) and len(u) == b.n:
                uru_all.extend(tuple(str(x) for x in r) for r in u)
            else:
                sh = b.meta.get("row_units") or b.meta.get("cv_units")
                fallback = tuple(str(x) for x in sh) if isinstance(sh, (list, tuple)) and len(sh) == b.ncv else ("",) * b.ncv
                uru_all.extend([fallback] * b.n)
        meta_out["unit_row_units"] = tuple(_reorder_seq(uru_all))

    if any("unit_mv_units" in b.meta for b in batches):
        umu_all: list[tuple[str, ...]] = []
        for b in batches:
            u = b.meta.get("unit_mv_units")
            if isinstance(u, (list, tuple)) and len(u) == b.n:
                umu_all.extend(tuple(str(x) for x in m) for m in u)
            else:
                sh = b.meta.get("mv_units")
                fallback = tuple(str(x) for x in sh) if isinstance(sh, (list, tuple)) and len(sh) == b.nmv else ("",) * b.nmv
                umu_all.extend([fallback] * b.n)
        meta_out["unit_mv_units"] = tuple(_reorder_seq(umu_all))

    if any(("unit_plant_names" in b.meta or "plant_names" in b.meta) for b in batches):
        upn_all: list[str] = []
        for b in batches:
            p = b.meta.get("unit_plant_names") or b.meta.get("plant_names")
            if isinstance(p, (list, tuple)) and len(p) == b.n:
                upn_all.extend(str(x) for x in p)
            else:
                upn_all.extend([""] * b.n)
        reord_pn = tuple(_reorder_seq(upn_all))
        meta_out["unit_plant_names"] = reord_pn
        meta_out["plant_names"] = reord_pn

    row_names_out = b0.row_names
    mv_names_out = b0.mv_names
    cat_pnames = meta_out.get("unit_plant_names")
    same_plant_cat = n_tot == 1 or (
        isinstance(cat_pnames, tuple) and len(cat_pnames) == n_tot and len(set(cat_pnames)) == 1 and bool(cat_pnames[0])
    )
    if same_plant_cat:
        if "unit_row_names" in meta_out:
            row_names_out = meta_out["unit_row_names"][0]
        if "unit_mv_names" in meta_out:
            mv_names_out = meta_out["unit_mv_names"][0]

    return ProcessBatch(
        n=n_tot,
        dims=(b0.ncv, b0.nmv, b0.nd, b0.nq),
        P=P,
        lay=b0.lay,
        T=T,
        tlay=b0.tlay,
        c=c_merged,
        start=start_merged,
        seg_k=seg_k,
        kinds=kinds,
        ramp=ramp,
        hold_k=hold_k,
        k_first=k_first,
        settled_k=settled_k,
        tgt_ramp=tgt_ramp,
        s0=b0.s0,
        dmax=b0.dmax,
        seed=seed_m,
        mech_groups=mg_merged,
        faults=faults_m,
        cap=cap_m,
        row_perm=row_perm,
        mv_perm=mv_perm,
        blind=b0.blind,
        row_names=row_names_out,
        mv_names=mv_names_out,
        family_id=fid_m,
        meta=meta_out,
    )


# ---------------------------------------------------------------- public entry points
def build(
    n: int,
    seed: int = 0,
    dims: Union[str, Sequence[int]] = "12x5",
    *,
    family: Optional[str] = None,
    mixture: Optional[Union[str, Mapping[str, float]]] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    nseg: int = NSEG,
    dmax: int = DMAX,
    permute_slots: bool = True,
    blind: bool = False,
    quiet: bool = False,
    faults: float = 0.0,
    exc_p: float = EXC_P,
    menu: Optional[Menu] = None,
    stock_p: Optional[float] = None,
    iz_p: Optional[float] = None,
    shape: Optional[dict[str, Any]] = None,
    family_opts: Optional[dict[str, Any]] = None,
    require_mechanisms: bool = False,
    dv_sens_delay_max: int = 0,
    episode_horizon: Optional[int] = None,
    event_anchor_tick: Optional[int] = None,
    event_rollout_horizon: Optional[int] = None,
    event_phase_mode: str = "legacy",
    independent_readback: bool = False,
    independent_readback_modes: Optional[Sequence[str]] = None,
    independent_readback_delay_choices: Sequence[int] = (1, 2, 3),
    interlock_sides: str = "bilateral",
) -> ProcessBatch:
    """Build a verified GPU-batched `ProcessBatch` from any family or curriculum mixture.

    Args:
        n: batch size (number of independent episodes).
        seed: deterministic seed (SplitMix64, CPU/CUDA identical).
        dims: '12x5', '24x10', '48x20', or custom `(ncv, nmv)` / `(ncv, nmv, nd)`.
        family: one of `FAMILIES` (defaults to `'standard_v2'` if both `family` and `mixture` are None).
        mixture: name in `MIXTURES` (`'core_anchor'`, `'full_curriculum'`, `'hard_frontier'`, `'stress_ftc'`, `'nodiff_curriculum'`)
                 or custom `{family_name: weight}` dict.
        device: target execution device.
        dtype: float32 (default) or float64 (for high-precision validation).
        permute_slots: shuffle all CV and MV slots at the public interface (default True).
        blind: mask measured disturbance rows from public obs.
        faults: probability in [0, 1] of attaching declarative `FaultSpec` on non-`multi_fault_stress` episodes.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    _validate_event_phase_mode(event_phase_mode)
    logical_dims_4, dims_4 = parse_dims(dims)
    r = Rng(seed, device="cpu", dtype=F)

    if family is not None and mixture is not None:
        raise ValueError("Specify at most one of `family` or `mixture`")
    if mixture is None:
        fam = "standard_v2" if family is None else str(family)
        if fam not in FAMILY_IDS:
            raise ValueError(f"Unknown family {fam!r}; expected one of {FAMILIES}")
        if require_mechanisms:
            spec = FAMILY_SPECS[fam]
            if dims_4[0] < spec["min_ncv"] or dims_4[1] < spec["min_nmv"]:
                raise ValueError(
                    f"Family {fam!r} requires dims >= ({spec['min_ncv']}, {spec['min_nmv']}) for mechanisms "
                    f"{spec['mechanisms']}, got dims=({dims_4[0]}, {dims_4[1]}) (#521)"
                )
        out_single = _build_single_family(
            r,
            n,
            seed=seed,
            dims=dims_4,
            family=fam,
            device=device,
            dtype=dtype,
            nseg=nseg,
            dmax=dmax,
            permute_slots=permute_slots,
            blind=blind,
            quiet=quiet,
            faults_prob=faults,
            exc_p=exc_p,
            menu=menu,
            stock_p=stock_p,
            iz_p=iz_p,
            shape=shape,
            family_opts=family_opts,
            after_tail=None,
            logical_dims=logical_dims_4,
            dv_sens_delay_max=int(dv_sens_delay_max),
            episode_horizon=episode_horizon,
            event_anchor_tick=event_anchor_tick,
            event_rollout_horizon=event_rollout_horizon,
            event_phase_mode=event_phase_mode,
            independent_readback=independent_readback,
            independent_readback_modes=independent_readback_modes,
            independent_readback_delay_choices=independent_readback_delay_choices,
            interlock_sides=interlock_sides,
        )
        mech_sum = _build_mechanism_summary(out_single, dims_4)
        out_single.meta["recipe"] = {
            "requested_family": fam,
            "raw_weights": {fam: 1.0},
            "normalized_weights": {fam: 1.0},
            "dims": list(dims_4),
            "logical_dims": list(logical_dims_4),
            "storage_dims": list(dims_4),
            "require_mechanisms": bool(require_mechanisms),
            "family_spec": dict(FAMILY_SPECS[fam]),
        }
        out_single.meta["mechanism_summary"] = mech_sum
        if require_mechanisms:
            cap_info = mech_sum["mechanisms"]["inner_loop_cap"]
            if cap_info["requested"] > 0 and cap_info["degenerate"] > 0:
                raise ValueError(
                    f"require_mechanisms=True rejected degenerate constraint_conflict_cascade units: "
                    f"scheduled={cap_info['scheduled']}/{cap_info['requested']} "
                    f"reasons={cap_info['degenerate_reasons']} (#521)"
                )
        return out_single

    # Curriculum mixture across families in ONE homogeneous GPU batch (#521 strict validation)
    raw_weights, norm_weights, probs = validate_mixture(mixture)
    if require_mechanisms:
        for f_name, w_val in norm_weights.items():
            if w_val > 0.0:
                spec = FAMILY_SPECS[f_name]
                if dims_4[0] < spec["min_ncv"] or dims_4[1] < spec["min_nmv"]:
                    raise ValueError(
                        f"Mixture includes family {f_name!r} (weight={w_val:.4f}) requiring dims >= "
                        f"({spec['min_ncv']}, {spec['min_nmv']}) for mechanisms {spec['mechanisms']}, "
                        f"got dims=({dims_4[0]}, {dims_4[1]}) (#521)"
                    )

    r_pick = r.fork()
    fids = r_pick.cat(n, probs)
    sub_batches: list[ProcessBatch] = []
    idx_parts: list[torch.Tensor] = []
    for fid_i, f_name in enumerate(FAMILIES):
        idx = (fids == fid_i).nonzero().flatten()
        if idx.numel() == 0:
            continue
        sub_b = _build_single_family(
            r.fork(),
            int(idx.numel()),
            seed=int(seed) * 31 + fid_i + 1,
            dims=dims_4,
            family=f_name,
            device=device,
            dtype=dtype,
            nseg=nseg,
            dmax=dmax,
            permute_slots=permute_slots,
            blind=blind,
            quiet=quiet,
            faults_prob=faults,
            exc_p=exc_p,
            menu=menu,
            stock_p=stock_p,
            iz_p=iz_p,
            shape=shape,
            family_opts=family_opts,
            after_tail=None,
            logical_dims=logical_dims_4,
            dv_sens_delay_max=int(dv_sens_delay_max),
            episode_horizon=episode_horizon,
            event_anchor_tick=event_anchor_tick,
            event_rollout_horizon=event_rollout_horizon,
            event_phase_mode=event_phase_mode,
            independent_readback=independent_readback,
            independent_readback_modes=independent_readback_modes,
            independent_readback_delay_choices=independent_readback_delay_choices,
            interlock_sides=interlock_sides,
        )
        sub_batches.append(sub_b)
        idx_parts.append(idx)

    # Restore original episode order
    cat_idx = torch.cat(idx_parts, dim=0)
    inv_order = torch.empty_like(cat_idx)
    inv_order[cat_idx] = torch.arange(n, dtype=torch.long)
    out = concat_batches(sub_batches, order=inv_order.to(torch.device(device)))
    out.meta["mixture"] = mixture if isinstance(mixture, str) else dict(raw_weights)
    out.meta["logical_dims"] = list(logical_dims_4)
    out.meta["storage_dims"] = list(dims_4)
    mech_sum = _build_mechanism_summary(out, dims_4)
    out.meta["recipe"] = {
        "requested_mixture": mixture if isinstance(mixture, str) else dict(raw_weights),
        "raw_weights": dict(raw_weights),
        "normalized_weights": dict(norm_weights),
        "dims": list(dims_4),
        "logical_dims": list(logical_dims_4),
        "storage_dims": list(dims_4),
        "require_mechanisms": bool(require_mechanisms),
    }
    out.meta["mechanism_summary"] = mech_sum
    if require_mechanisms:
        cap_info = mech_sum["mechanisms"]["inner_loop_cap"]
        if cap_info["requested"] > 0 and cap_info["degenerate"] > 0:
            raise ValueError(
                f"require_mechanisms=True rejected degenerate constraint_conflict_cascade units: "
                f"scheduled={cap_info['scheduled']}/{cap_info['requested']} "
                f"reasons={cap_info['degenerate_reasons']} (#521)"
            )
    return out


def next_window(
    batch: ProcessBatch,
    *,
    seed: Optional[int] = None,
    menu: Optional[Menu] = None,
    nseg: Optional[int] = None,
) -> ProcessBatch:
    """Create the next `HORIZON`-step continuation window on the exact same plants.

    Losslessly carries periodic phases (`per_ph`, `pulse_ph`), analyzer phases (`an_ph`),
    active ramps/events, `row_perm`/`mv_perm`, and `mend` across the window boundary.
    Also dispatches seamlessly to mechanistic continuation when `batch` has mechanistic groups,
    and preserves exact unit identity across `select_units()` permutations, subsets, duplicates,
    and chained selections (#523). Rejects frozen/replay-only batches (`continuable=False`).
    """
    if not batch.continuable:
        raise ValueError(
            "ProcessBatch is frozen/replay-only or missing continuation state (continuable=False); "
            "cannot call next_window(). Slice pre-materialized windows with select_units() instead."
        )

    if "_continuation_root" in batch.meta:
        root: ProcessBatch = batch.meta["_continuation_root"]
        cont_idx: torch.Tensor = batch.meta["_continuation_idx"]
        next_root = next_window(root, seed=seed, menu=menu, nseg=nseg)
        if next_root.device != batch.device or next_root.dtype != batch.dtype:
            next_root = next_root.to(device=batch.device, dtype=batch.dtype)
        out_sub = next_root.select_units(cont_idx)
        for flag_k in ("unpaired", "cascade_2rate", "cascade_fast_every", "cascade_slow_every"):
            if flag_k in batch.meta:
                out_sub.meta[flag_k] = batch.meta[flag_k]
        return out_sub

    if "_concat_sources" in batch.meta:
        srcs: list[ProcessBatch] = list(batch.meta["_concat_sources"])
        c_order: Optional[torch.Tensor] = batch.meta.get("_concat_order")
        next_srcs = [
            next_window(
                src,
                seed=(None if seed is None else int(seed) * 31 + i + 1),
                menu=menu,
                nseg=nseg,
            )
            for i, src in enumerate(srcs)
        ]
        out_cat = concat_batches(next_srcs, order=c_order.to(batch.device) if c_order is not None else None)
        for flag_k in ("unpaired", "cascade_2rate", "cascade_fast_every", "cascade_slow_every"):
            if flag_k in batch.meta:
                out_cat.meta[flag_k] = batch.meta[flag_k]
        return out_cat

    if batch.mech_groups:
        from hflash.plants.mech_builder import next_mech_window

        return next_mech_window(batch, seed=seed, menu=menu, nseg=nseg)

    if batch.meta.get("mixed"):
        sub_tails = batch.meta["sub_tails"]
        sub_counts = batch.meta["sub_counts"]
        order = batch.meta.get("order")
        sub_next: list[ProcessBatch] = []
        for i, (tl, cnt) in enumerate(zip(sub_tails, sub_counts)):
            s_i = (int(tl["seed"]) + 1009) if seed is None else (int(seed) * 31 + i + 1)
            r = Rng(s_i, device="cpu", dtype=F)
            sub_next.append(
                _build_single_family(
                    r,
                    cnt,
                    seed=s_i,
                    dims=tl["dims"],
                    family=tl["family"],
                    device=batch.device,
                    dtype=batch.dtype,
                    nseg=nseg or tl["nseg"],
                    dmax=tl["dmax"],
                    permute_slots=tl["permute_slots"],
                    blind=tl["blind"],
                    quiet=tl["quiet"],
                    faults_prob=tl["faults_prob"],
                    exc_p=tl["exc_p"],
                    menu=menu if menu is not None else tl["menu"],
                    stock_p=None,
                    iz_p=None,
                    shape=None,
                    family_opts=None,
                    after_tail=tl,
                    row_perm_override=tl["row_perm"],
                    mv_perm_override=tl["mv_perm"],
                    logical_dims=tl.get("logical_dims"),
                    dv_sens_delay_override=tl.get("dv_sens_delay"),
                    rb_override=tl.get("rb_override"),
                    interlock_sides=tl.get("interlock_sides", "bilateral"),
                )
            )
        return concat_batches(sub_next, order=order.to(batch.device) if order is not None else None)

    tl = batch.meta.get("tail")
    if tl is None:
        raise ValueError("ProcessBatch does not carry a continuation `tail` in batch.meta")
    s_next = (int(tl["seed"]) + 1009) if seed is None else int(seed)
    r = Rng(s_next, device="cpu", dtype=F)
    return _build_single_family(
        r,
        batch.n,
        seed=s_next,
        dims=tl["dims"],
        family=tl["family"],
        device=batch.device,
        dtype=batch.dtype,
        nseg=nseg or tl["nseg"],
        dmax=tl["dmax"],
        permute_slots=tl["permute_slots"],
        blind=tl["blind"],
        quiet=tl["quiet"],
        faults_prob=tl["faults_prob"],
        exc_p=tl["exc_p"],
        menu=menu if menu is not None else tl["menu"],
        stock_p=None,
        iz_p=None,
        shape=None,
        family_opts=None,
        after_tail=tl,
        row_perm_override=tl["row_perm"],
        mv_perm_override=tl["mv_perm"],
        logical_dims=tl.get("logical_dims"),
        dv_sens_delay_override=tl.get("dv_sens_delay"),
        rb_override=tl.get("rb_override"),
        interlock_sides=tl.get("interlock_sides", "bilateral"),
    )


def build_val_slices_v2(
    seed: int = 2_000_000,
    *,
    n_per_slice: int = 48,
    n_blind: int = 64,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    include_fault: bool = False,
    include_large: bool = False,
) -> dict[str, ProcessBatch]:
    """Build the 7-dimensional diagnostic validation suite (`VAL_SLICES_V2`, seed >= 2_000_000).

    Slices:
      1. `long_delay`       — stratified `long_delay_rhp` (1/3 each in [28,40], [41,52], [53,64])
      2. `boundary_park`    — `boundary_park` (50% start parked, >= 2 park<->active transitions)
      3. `gain_reversal`    — `strong_nonlinear` (50% gain_reversal, 25% asymmetric_exp, 25% ph_sigmoid)
      4. `conserving_level` — `standard_v2` locked to `stock_p=1.0, iz_p=0.75`
      5. `periodic_dist`    — `periodic_disturbance` (3-harmonic + smooth pulse + slow OU)
      6. `grade_transition` — 2/3 `grade_transition` + 1/3 `turndown`
      7. `blind_pairing`    — zero-confound blind-pairing slice (`meta['unpaired'] = True`) composed of
                              standard_v2 + conserving_level + long_delay + boundary_park with full slot permutation
    """
    n_s = int(n_per_slice)
    out: dict[str, ProcessBatch] = {}

    # 1. long_delay (stratified evenly across the 3 dead-time bands)
    strata = torch.arange(n_s, dtype=torch.long) % 3
    out["long_delay"] = build(
        n_s,
        seed=seed + 100,
        dims="12x5",
        family="long_delay_rhp",
        device=device,
        dtype=dtype,
        family_opts={"dd_strata": strata},
    )

    # 2. boundary_park
    out["boundary_park"] = build(
        n_s,
        seed=seed + 200,
        dims="12x5",
        family="boundary_park",
        device=device,
        dtype=dtype,
    )

    # 3. gain_reversal (50% gain_reversal, 25% asymmetric_exp, 25% ph_sigmoid)
    n_rev = n_s // 2
    n_exp = (n_s - n_rev) // 2
    n_ph = n_s - n_rev - n_exp
    nl_sub = torch.cat(
        (
            torch.ones(n_rev, dtype=torch.long),
            torch.zeros(n_exp, dtype=torch.long),
            torch.full((n_ph,), 2, dtype=torch.long),
        )
    )
    out["gain_reversal"] = build(
        n_s,
        seed=seed + 300,
        dims="12x5",
        family="strong_nonlinear",
        device=device,
        dtype=dtype,
        family_opts={"nl_subtype": nl_sub},
    )

    # 4. conserving_level (100% STOCK + 75% integrable zone CVs)
    out["conserving_level"] = build(
        n_s,
        seed=seed + 400,
        dims="12x5",
        family="standard_v2",
        stock_p=1.0,
        iz_p=0.75,
        device=device,
        dtype=dtype,
    )

    # 5. periodic_dist
    out["periodic_dist"] = build(
        n_s,
        seed=seed + 500,
        dims="12x5",
        family="periodic_disturbance",
        device=device,
        dtype=dtype,
    )

    # 6. grade_transition (2/3 grade_transition + 1/3 turndown)
    n_gt = max(1, (2 * n_s) // 3)
    n_td = n_s - n_gt
    gt_parts = [build(n_gt, seed=seed + 600, dims="12x5", family="grade_transition", device=device, dtype=dtype)]
    if n_td > 0:
        gt_parts.append(build(n_td, seed=seed + 650, dims="12x5", family="turndown", device=device, dtype=dtype))
    out["grade_transition"] = concat_batches(gt_parts)

    # 7. blind_pairing (24 standard_v2 + 16 conserving_level + 12 long_delay + 12 boundary_park scaled to n_blind)
    n_b = int(n_blind)
    c1 = max(1, (n_b * 24) // 64)
    c2 = max(1, (n_b * 16) // 64) if n_b >= 4 else 0
    c3 = max(1, (n_b * 12) // 64) if n_b >= 4 else 0
    c4 = max(0, n_b - c1 - c2 - c3)
    bp_parts = [build(c1, seed=seed + 700, dims="12x5", family="standard_v2", device=device, dtype=dtype)]
    if c2 > 0:
        bp_parts.append(build(c2, seed=seed + 710, dims="12x5", family="standard_v2", stock_p=1.0, iz_p=0.75, device=device, dtype=dtype))
    if c3 > 0:
        bp_parts.append(build(c3, seed=seed + 720, dims="12x5", family="long_delay_rhp", device=device, dtype=dtype))
    if c4 > 0:
        bp_parts.append(build(c4, seed=seed + 730, dims="12x5", family="boundary_park", device=device, dtype=dtype))
    blind_b = concat_batches(bp_parts)
    blind_b.meta["unpaired"] = True
    out["blind_pairing"] = blind_b

    if include_fault:
        out["fault_stress"] = build(n_s, seed=seed + 800, dims="12x5", family="multi_fault_stress", device=device, dtype=dtype)
    if include_large:
        out["val_24x10"] = build(n_s, seed=seed + 900, dims="24x10", mixture="full_curriculum", device=device, dtype=dtype)
        out["val_48x20"] = build(max(4, n_s // 2), seed=seed + 950, dims="48x20", mixture="full_curriculum", device=device, dtype=dtype)
    return out


__all__ = [
    "BIG",
    "CARRIED",
    "DMAX",
    "EVENT_REGIME_HISTORY_ONLY",
    "EVENT_REGIME_NAMES",
    "EVENT_REGIME_NO_EVENT_CONTROL",
    "EVENT_REGIME_POST_HANDOVER_RELEASE",
    "EVENT_REGIME_POST_HANDOVER_SUSTAINED",
    "EVENT_REGIME_STRADDLE_HANDOVER",
    "FAMILIES",
    "FAMILY_IDS",
    "FAMILY_MAP_VERSION",
    "FAMILY_NAMES_BY_ID",
    "FAMILY_SPECS",
    "HORIZON",
    "LEGACY_FAMILY_ID_MAP",
    "MIXTURES",
    "NSEG",
    "SEG_FIELDS",
    "SIZES",
    "TASK_FIELDS",
    "VAL_SLICES_V2",
    "Menu",
    "best_pairing",
    "build",
    "build_val_slices_v2",
    "check_constrained_or_parked",
    "check_operating_point",
    "check_ramp_path",
    "concat_batches",
    "next_window",
    "operable_interior",
    "optimum",
    "parse_dims",
    "reanchor_cap_spec_five_regime",
    "reanchor_fault_spec_five_regime",
    "resolve_dims",
    "sizes",
    "sizes_of",
    "solve_steady",
    "summarize_mechanism_funnel",
    "summarize_step_mechanism_funnel",
    "validate_mixture",
]
