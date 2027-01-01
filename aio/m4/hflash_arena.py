"""GPU-batched Hflash mechanistic ODE/DAE & 14-family linear MIMO bridge for AIO M.4 direct RL.

Bridges ALL 34 MIT-licensed Hflash `split="train"` mechanistic ODE/DAE plants (15 `core_suite` +
3 `modern_suite` + 16 `pretrain_suite`) and all 14 procedural linear MIMO families (`HflashLinearArena`)
into AIO M.4's exact public observation and RL rollout contract:
    - `hist (B*G, W+1, C+M, 10)`, optional `archive (B*G, K, W+1, C+M, 10)`
    - `snap (B*G, C+M, 10)`, `spec (B*G, C+M, 6)`, `prior (B*G, C, M, 3)`, `dt (B*G,)`
    - `fork(G)` with bit-exact exogenous sharing across sibling forks (including stateless
      SplitMix64 noise seeds and `MechGroupRuntime` ODE solvers)
    - `step(action) -> (cost (B*G,), metrics (B*G, 6))` plus `last_max_viol`,
      `last_any_viol`, and `last_econ_cost` for the 8-metric contract.

ZERO DATA LEAKAGE GUARANTEE:
    `HflashMechArena` (alias `HflashPretrainArena`) strictly draws ONLY from
    `list_plants(split="train", heldout=False, include_contrib=False)` (all 34 training plants:
    15 `core_suite` + 3 `modern_suite` + 16 `pretrain_suite`) and explicitly asserts strict
    disjointness from all 20 frozen evaluation families (`mech-heldout` + `mech-industrial`,
    i.e., `core_suite` heldout, `modern_suite` heldout, and `contrib_suite`) both at import
    time and on every instantiation.
"""
from __future__ import annotations

from dataclasses import fields as dataclass_fields
import hashlib
import json
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core import F_REC, F_SPEC, F_SPEC_V3
from aio.m4.hflash_controller import _build_prior
from aio.m4.obs_contract import DEFAULT_MAX_AGE_DT_MULT, DEFAULT_MAX_AGE_MIN_S
from hflash.bench.suites import (
    MECH_DEV_FAMILIES,
    MECH_HELDOUT_FAMILIES,
    MECH_INDUSTRIAL_FAMILIES,
)
from hflash.core.limits import command_bounds
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import (
    BIG as HFLASH_BIG,
    HORIZON as HFLASH_HORIZON,
    NSEG as HFLASH_NSEG,
    ProcessBatch,
    SimState,
)
from hflash.envs.single_env import ENV_ALIASES, resolve_env_id
from hflash.plants.compositional_mech import (
    COMPOSITIONAL_MECH_FAMILIES,
    COMPOSITIONAL_MECH_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_Z,
    build_compositional_batch,
    compositional_mech_dims,
)
from hflash.plants.mech_builder import build_mech
from hflash.plants.pretrain_suite import PRETRAIN_PLANTS
from hflash.plants.prior import EVENT_REGIME_NAMES as HFLASH_EVENT_REGIME_NAMES
from hflash.plants.prior import FAMILIES as HFLASH_LINEAR_FAMILIES
from hflash.plants.prior import MIXTURES as HFLASH_LINEAR_NAMED_MIXTURES
from hflash.plants.prior import Menu as HflashMenu
from hflash.plants.prior import (
    _summarize_cap_fault_schedule_meta,
    reanchor_fault_spec_five_regime,
)
from hflash.plants.prior import build as build_linear
from hflash.plants.registry import get_plant, list_plants
from hflash.wiring import (
    DIMENSIONLESS_UNIT as HFLASH_DIMENSIONLESS_UNIT,
    ROLE_NAMES as HFLASH_ROLE_NAMES,
    PortCapability,
    compute_wired_readback_same_dim,
    inspect_batch_port_capabilities,
)
from hflash.work_order import (
    HflashWorkOrder,
    WorkOrderRecipe,
    compile_work_order,
)

# ---------------------------------------------------------------------------
# Strict zero-leakage plant discovery (ALL 34 Hflash split="train" plants)
# ---------------------------------------------------------------------------
FROZEN_EVAL_PLANTS: frozenset[str] = frozenset(
    list(MECH_HELDOUT_FAMILIES)
    + list(MECH_INDUSTRIAL_FAMILIES)
    + [info.name for info in list_plants(split="eval", include_contrib=True)]
    + [info.name for info in list_plants(heldout=True, include_contrib=True)]
)

_FROZEN_EVAL_CANON_ALIASES: tuple[str, ...] = tuple(
    sorted(alias for alias, target in ENV_ALIASES.items() if target in FROZEN_EVAL_PLANTS)
)
_FROZEN_EVAL_SUITE_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "heldout",
        "mech-heldout",
        "mech-industrial",
        "contrib_suite",
        "eval_suite",
    }
)
FROZEN_EVAL_ALIASES: frozenset[str] = frozenset(
    tok
    for raw in (*_FROZEN_EVAL_CANON_ALIASES, *_FROZEN_EVAL_SUITE_TOKENS)
    for tok in (raw, raw.lower(), f"hflash/{raw}", f"hflash/{raw.lower()}")
)

_TRAIN_MECH_INFOS = tuple(
    list_plants(split="train", heldout=False, include_contrib=False)
)

HFLASH_TRAIN_MECH_PLANTS: tuple[str, ...] = tuple(info.name for info in _TRAIN_MECH_INFOS)
HFLASH_PRETRAIN_PLANTS: tuple[str, ...] = HFLASH_TRAIN_MECH_PLANTS
# Legacy 16-plant pretrain_suite subset (strictly for Issue #552 paired attribution ablations ONLY).
HFLASH_PRETRAIN_ONLY_PLANTS: tuple[str, ...] = tuple(
    info.name for info in _TRAIN_MECH_INFOS if info.suite == "pretrain_suite"
)
# The 18 classic core_suite + modern_suite training plants (in-distribution check set; NEVER unseen OOD!).
HFLASH_MECH_DEV_IN_DIST_PLANTS: tuple[str, ...] = tuple(sorted(MECH_DEV_FAMILIES))
_HFLASH_PRETRAIN_SET: frozenset[str] = frozenset(HFLASH_TRAIN_MECH_PLANTS)

# Static compact (C, M), state dimension (nx), and DAE metadata (zero symbolic compile at import time).
HFLASH_TRAIN_MECH_DIMS: dict[str, tuple[int, int]] = {
    info.name: (max(int(info.ncv), int(info.ny)), int(info.nmv)) for info in _TRAIN_MECH_INFOS
}
HFLASH_PRETRAIN_DIMS: dict[str, tuple[int, int]] = HFLASH_TRAIN_MECH_DIMS
HFLASH_TRAIN_MECH_NX: dict[str, int] = {info.name: int(info.nx) for info in _TRAIN_MECH_INFOS}
HFLASH_TRAIN_MECH_DAE: frozenset[str] = frozenset(info.name for info in _TRAIN_MECH_INFOS if info.is_dae)

# Hard import-time zero-leakage invariants.
assert len(MECH_HELDOUT_FAMILIES) == 14 and len(MECH_INDUSTRIAL_FAMILIES) == 6, (
    f"Frozen eval split changed unexpectedly: heldout={len(MECH_HELDOUT_FAMILIES)}, "
    f"industrial={len(MECH_INDUSTRIAL_FAMILIES)}"
)
assert frozenset(MECH_HELDOUT_FAMILIES).isdisjoint(MECH_INDUSTRIAL_FAMILIES)
assert len(HFLASH_TRAIN_MECH_PLANTS) >= 34, (
    f"Expected >=34 Hflash split='train' mechanistic plants, got {len(HFLASH_TRAIN_MECH_PLANTS)}"
)
assert len(FROZEN_EVAL_PLANTS) >= 20, f"Expected >=20 frozen eval plants, got {len(FROZEN_EVAL_PLANTS)}"
assert _HFLASH_PRETRAIN_SET.isdisjoint(FROZEN_EVAL_PLANTS), (
    f"DATA LEAKAGE: HFLASH_TRAIN_MECH_PLANTS overlaps FROZEN_EVAL_PLANTS: "
    f"{sorted(_HFLASH_PRETRAIN_SET & FROZEN_EVAL_PLANTS)}"
)
for _pname in HFLASH_TRAIN_MECH_PLANTS:
    _pinfo = get_plant(_pname, include_contrib=False)
    assert (
        _pinfo.split == "train" and (not _pinfo.heldout) and _pinfo.suite != "contrib_suite"
    ), f"Invalid training plant metadata for {_pname!r}: {_pinfo}"


def _assert_not_frozen_mech_token(raw_name: str) -> None:
    """Reject any frozen evaluation plant, frozen alias (`FCCU-v1`, `hflash/TEP-v1`, ...), or eval suite."""
    tok = str(raw_name).strip()
    low = tok.lower()
    stripped = tok[len("hflash/") :] if low.startswith("hflash/") else tok
    stripped_low = stripped.lower()
    if (
        tok in FROZEN_EVAL_PLANTS
        or low in FROZEN_EVAL_PLANTS
        or stripped in FROZEN_EVAL_PLANTS
        or stripped_low in FROZEN_EVAL_PLANTS
        or tok in FROZEN_EVAL_ALIASES
        or low in FROZEN_EVAL_ALIASES
        or stripped in FROZEN_EVAL_ALIASES
        or stripped_low in FROZEN_EVAL_ALIASES
    ):
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: plant/alias {raw_name!r} resolves to a frozen evaluation "
            f"plant or suite and is forbidden in training"
        )
    # Also resolve through Hflash's canonical alias/suite resolver so future aliases are caught automatically.
    try:
        kind, spec = resolve_env_id(tok)
    except ValueError:
        return
    if kind == "mech":
        targets = spec.get("plants", ())
        if isinstance(targets, str):
            if targets in _FROZEN_EVAL_SUITE_TOKENS:
                raise ValueError(
                    f"ZERO-LEAKAGE VIOLATION: {raw_name!r} resolves to frozen suite {targets!r}"
                )
        else:
            for tname in targets:
                if tname in FROZEN_EVAL_PLANTS:
                    raise ValueError(
                        f"ZERO-LEAKAGE VIOLATION: alias {raw_name!r} resolves to frozen evaluation "
                        f"plant {tname!r} and is forbidden in training"
                    )


def build_hflash_catalog_manifest(
    *,
    mix_profile: str = "v45_control",
    profile_version: str = "",
    excluded_mech: Sequence[str] = (),
    excluded_linear: Sequence[str] = (),
    exclusion_reason: str = "",
) -> dict[str, Any]:
    """Build a canonical, hash-verified training catalog manifest straight from Hflash's registry (#552).

    Single source of truth shared by M.4 training, pre-train schedule auditing, checkpoint resume,
    async prefetch workers, and regression tests so cross-generation plant omissions cannot recur.
    """
    eligible_infos = tuple(list_plants(split="train", heldout=False, include_contrib=False))
    eligible_mech = sorted(info.name for info in eligible_infos)
    eligible_set = set(eligible_mech)

    excl_mech = sorted({str(x).strip() for x in excluded_mech if str(x).strip()})
    excl_lin = sorted({str(x).strip() for x in excluded_linear if str(x).strip()})
    reason = str(exclusion_reason).strip()
    prof_ver = str(profile_version).strip() or f"{mix_profile}/v1"

    for em in excl_mech:
        if em not in eligible_set:
            raise ValueError(f"excluded_mech entry {em!r} is not an eligible Hflash train plant")
    lin_set = set(HFLASH_LINEAR_FAMILIES)
    for el in excl_lin:
        if el not in lin_set:
            raise ValueError(f"excluded_linear entry {el!r} is not a valid Hflash linear family")
    if (excl_mech or excl_lin) and not reason:
        raise ValueError(
            f"Profile {mix_profile!r} specifies exclusions (mech={len(excl_mech)}, linear={len(excl_lin)}) "
            f"without an explicit exclusion_reason"
        )

    active_mech = sorted(eligible_set - set(excl_mech))
    active_linear = [f for f in HFLASH_LINEAR_FAMILIES if f not in set(excl_lin)]

    payload: dict[str, Any] = dict(
        manifest_version="hflash-catalog-manifest/v1",
        mix_profile=str(mix_profile),
        profile_version=prof_ver,
        registry_eligible_mech=eligible_mech,
        registry_eligible_mech_meta={
            info.name: dict(
                suite=str(info.suite),
                split=str(info.split),
                heldout=bool(info.heldout),
                license=str(info.license),
                ncv=int(max(int(info.ncv), int(info.ny))),
                nmv=int(info.nmv),
                nx=int(info.nx),
                is_dae=bool(info.is_dae),
            )
            for info in sorted(eligible_infos, key=lambda x: x.name)
        },
        active_mech=active_mech,
        excluded_mech=excl_mech,
        mech_dev_in_dist=sorted(MECH_DEV_FAMILIES),
        mech_dev_in_dist_note="In-distribution training-domain check set; NEVER claim unseen generalization on mech-dev.",
        frozen_eval_heldout_14=sorted(MECH_HELDOUT_FAMILIES),
        frozen_eval_industrial_6=sorted(MECH_INDUSTRIAL_FAMILIES),
        frozen_eval_plants=sorted(FROZEN_EVAL_PLANTS),
        frozen_eval_aliases=list(_FROZEN_EVAL_CANON_ALIASES),
        registry_linear_families=list(HFLASH_LINEAR_FAMILIES),
        active_linear_families=active_linear,
        excluded_linear=excl_lin,
        exclusion_reason=reason,
    )
    digest_hex = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    payload["catalog_manifest_sha256"] = digest_hex
    return payload


def verify_training_catalog_coverage(
    manifest: Mapping[str, Any],
    *,
    candidate_mech: Sequence[str],
    candidate_linear: Optional[Sequence[str]] = None,
    ticket_fn: Optional[Callable[[int], Mapping[str, Any]]] = None,
    probe_steps: int = 2000,
    require_full_mech: Optional[bool] = None,
    require_full_linear: Optional[bool] = None,
    train_seed_min: int = 10_000_000,
    train_seed_max: int = 799_999_999,
) -> dict[str, Any]:
    """Verify exact training-catalog identity, zero leakage, and live sampler reachability (#552).

    Detects all four cross-generation failure modes:
      1) Dropping any eligible training plant.
      2) Swapping a training plant for an invalid/unknown/wrong plant while keeping the count equal.
      3) Assigning zero sampling probability to any active training plant or linear family in `ticket_fn`.
      4) Leaking any frozen eval plant, alias (`FCCU-v1`, `TEP-v1`, ...), heldout/contrib plant, or eval seed.
    """
    live_eligible = sorted(
        info.name for info in list_plants(split="train", heldout=False, include_contrib=False)
    )
    live_eligible_set = set(live_eligible)
    if sorted(manifest.get("registry_eligible_mech", ())) != live_eligible:
        raise ValueError(
            "Catalog manifest registry_eligible_mech does not match live Hflash registry "
            f"(manifest={len(manifest.get('registry_eligible_mech', ()))}, live={len(live_eligible)})"
        )
    if len(MECH_HELDOUT_FAMILIES) != 14 or len(MECH_INDUSTRIAL_FAMILIES) != 6:
        raise ValueError(
            f"Frozen 14+6 eval partition violated: heldout={len(MECH_HELDOUT_FAMILIES)}, "
            f"industrial={len(MECH_INDUSTRIAL_FAMILIES)}"
        )

    excl_mech = sorted(str(x) for x in manifest.get("excluded_mech", ()))
    excl_lin = sorted(str(x) for x in manifest.get("excluded_linear", ()))
    if (excl_mech or excl_lin) and not str(manifest.get("exclusion_reason", "")).strip():
        raise ValueError("Manifest contains exclusions without a non-empty exclusion_reason")

    expected_mech = sorted(live_eligible_set - set(excl_mech))
    full_mech_req = (len(excl_mech) == 0) if require_full_mech is None else bool(require_full_mech)
    if full_mech_req and expected_mech != live_eligible:
        raise ValueError(
            f"Main profile must cover all {len(live_eligible)} eligible Hflash train plants; "
            f"excluded={excl_mech}"
        )

    # Check exact candidate_mech identities (no duplicates, no frozen/alias/unknown, exact set equality).
    cand_list = [str(x) for x in candidate_mech]
    if len(cand_list) != len(set(cand_list)):
        dups = sorted({x for x in cand_list if cand_list.count(x) > 1})
        raise ValueError(f"Duplicate entries in candidate_mech: {dups}")
    for tok in cand_list:
        _assert_not_frozen_mech_token(tok)
        if tok not in live_eligible_set:
            raise ValueError(
                f"Unauthorized or unknown mechanistic plant {tok!r} in candidate_mech "
                f"(not in Hflash split='train', heldout=False, include_contrib=False)"
            )
    cand_set = set(cand_list)
    expected_mech_set = set(expected_mech)
    if cand_set != expected_mech_set:
        missing = sorted(expected_mech_set - cand_set)
        extra = sorted(cand_set - expected_mech_set)
        raise ValueError(
            f"candidate_mech identity mismatch vs manifest (missing={missing}, unexpected={extra})"
        )

    # Check linear family identities if provided.
    expected_linear = [f for f in HFLASH_LINEAR_FAMILIES if f not in set(excl_lin)]
    full_lin_req = (len(excl_lin) == 0) if require_full_linear is None else bool(require_full_linear)
    if full_lin_req and expected_linear != list(HFLASH_LINEAR_FAMILIES):
        raise ValueError(
            f"Main profile must cover all {len(HFLASH_LINEAR_FAMILIES)} Hflash linear families; "
            f"excluded={excl_lin}"
        )
    if candidate_linear is not None:
        clin = [str(x) for x in candidate_linear]
        if len(clin) != len(set(clin)):
            raise ValueError("Duplicate entries in candidate_linear")
        if set(clin) != set(expected_linear):
            raise ValueError(
                f"candidate_linear identity mismatch vs manifest "
                f"(missing={sorted(set(expected_linear) - set(clin))}, "
                f"unexpected={sorted(set(clin) - set(expected_linear))})"
            )

    observed_mech_counts: dict[str, int] = {p: 0 for p in expected_mech}
    linear_batches = 0
    linear_excluded_seen: set[str] = set()
    if ticket_fn is not None:
        n_probe = max(1, int(probe_steps))
        for step_idx in range(1, n_probe + 1):
            desc = ticket_fn(step_idx)
            seed_v = int(desc.get("seed", -1))
            if not (int(train_seed_min) <= seed_v <= int(train_seed_max)):
                raise ValueError(
                    f"ZERO-LEAKAGE VIOLATION at step {step_idx}: seed={seed_v} outside "
                    f"[{train_seed_min}, {train_seed_max}]"
                )
            fam = str(desc.get("family", ""))
            if fam == "hflash_mech":
                pname = str(desc.get("plant_name", ""))
                _assert_not_frozen_mech_token(pname)
                if pname not in expected_mech_set:
                    raise ValueError(
                        f"Ticket step {step_idx} sampled unauthorized hflash_mech plant {pname!r}"
                    )
                observed_mech_counts[pname] += 1
            elif fam == "hflash_linear":
                if not (HFLASH_LINEAR_TRAIN_SEED_MIN <= seed_v < HFLASH_LINEAR_TRAIN_SEED_MAX):
                    raise ValueError(
                        f"ZERO-LEAKAGE VIOLATION at step {step_idx}: linear seed={seed_v} outside "
                        f"[{HFLASH_LINEAR_TRAIN_SEED_MIN}, {HFLASH_LINEAR_TRAIN_SEED_MAX})"
                    )
                linear_batches += 1
                excl_step = {str(x) for x in desc.get("exclude_families", ())}
                linear_excluded_seen.update(excl_step)
        zero_prob_mech = sorted(p for p, cnt in observed_mech_counts.items() if cnt <= 0)
        if zero_prob_mech:
            raise ValueError(
                f"Sampler zero-probability / unreachable training plants over {n_probe} steps: "
                f"{zero_prob_mech}"
            )
        blocked_active_lin = sorted(set(expected_linear) & linear_excluded_seen)
        if blocked_active_lin:
            raise ValueError(
                f"Sampler excluded expected active linear families: {blocked_active_lin}"
            )

    return dict(
        ok=True,
        catalog_manifest_sha256=str(manifest["catalog_manifest_sha256"]),
        mix_profile=str(manifest["mix_profile"]),
        profile_version=str(manifest["profile_version"]),
        n_eligible_mech=len(live_eligible),
        n_expected_mech=len(expected_mech),
        n_excluded_mech=len(excl_mech),
        n_expected_linear=len(expected_linear),
        linear_batches_probed=linear_batches,
        observed_mech_counts=observed_mech_counts if ticket_fn is not None else None,
    )

# Scale factor converting Hflash tracking/zone bands into Field-equivalent cost units
# (1 Hflash band ~= 0.25 Field units so RLOO advantages match Field scale cleanly).
# `_HUBER_DELTA = 0.85` equals 3.4 bands (closely matching Hflash Bench `HUBER = 3.0`).
_BAND_TO_FIELD: float = 0.25
_HUBER_DELTA: float = 0.85

SHADOW_MECHANISM_GROUPS: tuple[str, ...] = (
    "inner_loop_cap",
    "faults",
    "mech_drift",
    "cold_start",
    "quiet",
    "comp_networks",
)
SHADOW_OUTCOME_CLASSES: tuple[str, ...] = (
    "held_throughout",
    "recovered_after_violation",
    "unrecovered",
    "short_window_unobserved",
    "infeasible",
    "terminated_trip",
)
SHADOW_RECOVERY_STREAK_MIN: int = 8
SHADOW_RECOVERY_ERR_THRESH: float = 1.5
SHADOW_LEGACY_MEAN_ERR_DEFINITION: str = "mean_norm_err_le_1.5_for_8_ticks"

PLANT_SOLVER_FIDELITIES: tuple[str, ...] = (
    "exact_symbolic_ode",
    "exact_symbolic_dae",
    "linear_discrete",
    "metadata_only",
)
PORT_EXECUTION_MODES: tuple[str, ...] = (
    "direct_actuator",
    "explicit_inner_pi",
    "first_order_follower_approx",
    "direct_substitution",
    "unknown",
)
_PORT_MODE_TO_ID: dict[str, int] = {m: i for i, m in enumerate(PORT_EXECUTION_MODES)}
_N_PORT_MODES: int = len(PORT_EXECUTION_MODES)
_UNKNOWN_PORT_MODE_ID: int = _PORT_MODE_TO_ID["unknown"]


def _direct_ports(names: Sequence[str]) -> dict[str, str]:
    return {str(n): "direct_actuator" for n in names}


def _district_cooling_ports(n_zones: int) -> dict[str, str]:
    out: dict[str, str] = {"u_pump": "direct_actuator"}
    for k in range(1, int(n_zones) + 1):
        out[f"u_chw_{k}"] = "direct_actuator"
        out[f"u_air_{k}"] = "direct_actuator"
        out[f"u_tes_{k}"] = "direct_actuator"
    return out


# Explicit per-port physical execution mode classification across ALL 34 Hflash split="train" mech plants (#554).
# Strictly separates:
#   - `direct_actuator`: direct valve/pump/flow/duty actuator without supervisory cascade PI
#   - `explicit_inner_pi`: explicit sub-stepped inner PI controller ODE with anti-windup (e.g. `excstr.Tsp`)
#   - `first_order_follower_approx`: approximate 1st-order lag setpoint follower (e.g. `mixing_tank_cascade.{F_cold_sp,F_out_sp}`, `bldg.Tset`)
#   - `direct_substitution`: setpoint/duty substituted directly into process balance without inner lag/PI (e.g. `mixing_tank_cascade.{F_hot_sp,Q_coil}`)
#   - `unknown`: unspecified/unclassified custom plant ports
MECH_PORT_EXECUTION_MODES: dict[str, dict[str, str]] = {
    # core_suite (15 train plants)
    "qtank": _direct_ports(("v1", "v2")),
    "ph": _direct_ports(("q3", "q1")),
    "vdv": _direct_ports(("r", "QK")),
    "excstr": {
        "Tsp": "explicit_inner_pi",
        "q": "direct_actuator",
    },
    "bio": _direct_ports(("D", "Sf")),
    "evap": _direct_ports(("F2", "P100", "F200")),
    "furnace": _direct_ports(("fuel", "air", "split")),
    "gasnet": _direct_ports(("u1", "u2")),
    "hex": _direct_ports(("bypass", "Fw")),
    "column": _direct_ports(("LT", "VB")),
    "bldg": {
        "Tset": "first_order_follower_approx",
        "valve1": "direct_actuator",
        "valve2": "direct_actuator",
    },
    "comp": _direct_ports(("power", "blowoff")),
    "rsr": _direct_ports(("F", "L", "V")),
    "amm": _direct_ports(("q1", "q2", "q3")),
    "heater": _direct_ports(("passA", "passB", "fuel", "damper")),
    # modern_suite (3 train plants)
    "multidelay_col": _direct_ports(("reflux", "side_draw", "steam")),
    "heat_rxn": _direct_ports(("u_byp", "Q_pre", "F_cw")),
    "interacting_tanks": _direct_ports(("u1_in", "u2_in", "u3_xfer", "u4_del")),
    # pretrain_suite (16 train plants)
    "plantwide_rxn_col": _direct_ports(("F_A", "F_B", "F_cw_r", "F_cw_s", "u_purge", "u_rec", "Q_reb", "F_ref")),
    "plantwide_rxn_utility": _direct_ports(
        ("F_A", "F_B", "F_cw_r", "F_cw_s", "u_purge", "u_rec", "u_reb1", "F_ref1", "u_reb2", "F_ref2", "F_fuel_u", "F_fan_cw")
    ),
    "plantwide_dual_train": _direct_ports(
        (
            "F_A1", "F_B1", "F_cw1", "u_rec1", "u_liq1",
            "F_A2", "F_B2", "F_cw2", "u_rec2", "u_liq2",
            "u_purge_h", "u_comp_h", "u_reb_c", "F_ref_c", "F_fuel_s", "F_ct_air",
        )
    ),
    "semicon_rtp": _direct_ports(("u_lamp1", "u_lamp2", "u_lamp3", "u_lamp4", "u_lamp5", "F_gas")),
    "hrsg_steam_net": _direct_ports(("F_fw_hp", "F_fw_lp", "F_spray", "u_hp", "u_byp")),
    "cryo_heatpump": _direct_ports(("u_comp", "u_eev", "u_cond", "u_brine")),
    "petlyuk_dwcol": _direct_ports(("L_ref", "V_reb", "F_side", "beta_L", "beta_V")),
    "polymer_extruder": _direct_ports(("N_screw", "F_feed", "Q_z1", "Q_z2")),
    "rotary_kiln": _direct_ports(("F_fuel", "F_air", "N_kiln", "F_raw")),
    "microgrid_bess_hx": _direct_ports(("P_bess", "u_chp", "u_boil", "u_cool", "P_grid")),
    "exothermic_cstr_direct": _direct_ports(("F_cw", "F_in", "F_out", "F_trim")),
    "mixing_tank_cascade": {
        "F_hot_sp": "direct_substitution",
        "F_cold_sp": "first_order_follower_approx",
        "F_out_sp": "first_order_follower_approx",
        "Q_coil": "direct_substitution",
    },
    "district_cooling_2z": _district_cooling_ports(2),
    "district_cooling_4z": _district_cooling_ports(4),
    "district_cooling_6z": _district_cooling_ports(6),
    "transport_inventory_net": _direct_ports(("F_in1", "F_in2", "u_xfr", "u_rec", "u_bst", "F_del1", "F_del2", "u_trim")),
}

# Validate legacy MECH_PORT_EXECUTION_MODES entries without imposing an import-time plant-name barrier (#558).
assert len(MECH_PORT_EXECUTION_MODES) >= 34, (
    f"Expected >=34 legacy MECH_PORT_EXECUTION_MODES entries, got {len(MECH_PORT_EXECUTION_MODES)}"
)
for _mp_name, _mp_ports in MECH_PORT_EXECUTION_MODES.items():
    if _mp_name in HFLASH_TRAIN_MECH_DIMS:
        assert len(_mp_ports) == HFLASH_TRAIN_MECH_DIMS[_mp_name][1], (
            f"MECH_PORT_EXECUTION_MODES[{_mp_name!r}] has {len(_mp_ports)} ports, expected {HFLASH_TRAIN_MECH_DIMS[_mp_name][1]}"
        )
    for _p_k, _p_m in _mp_ports.items():
        assert _p_m in PORT_EXECUTION_MODES, f"Invalid port mode {_p_m!r} on {_mp_name}.{_p_k}"


def _port_capability_to_legacy_mode(cap: PortCapability, *, role: Optional[str] = None) -> str:
    """Map a pure-Hflash `PortCapability` (+ optional compiled `WiringRole`) to legacy `PORT_EXECUTION_MODES`."""
    if role == "outer_pi_sp":
        return "explicit_inner_pi"
    if role == "unknown":
        return "unknown"
    dc = str(getattr(cap, "device_capability", ""))
    if dc == "native_sp_explicit_pi":
        return "explicit_inner_pi"
    if dc == "native_sp_follower":
        return "first_order_follower_approx"
    if dc == "native_sp_direct_sub":
        return "direct_substitution"
    if dc == "direct_drive":
        return "direct_actuator"
    bk = str(getattr(cap, "builtin_regulator_kind", "none"))
    if bk == "explicit_inner_pi":
        return "explicit_inner_pi"
    if bk == "first_order_follower_approx":
        return "first_order_follower_approx"
    if bk == "direct_substitution":
        return "direct_substitution"
    return "unknown"


def _aggregate_wiring_endpoint(roles: Sequence[str]) -> str:
    """Reduce per-channel compiled upper write-point roles to a unit-level execution endpoint."""
    if not roles:
        return "unknown"
    uniq = {str(r) for r in roles}
    if len(uniq) == 1:
        only = next(iter(uniq))
        return only if only in ("direct_actuator", "built_in_sp", "outer_pi_sp", "mixed", "unknown") else "unknown"
    known = {r for r in uniq if r != "unknown"}
    return "mixed" if known else "unknown"


def resolve_compositional_port_execution_modes(comp_family: str, n_zones: int) -> dict[str, str]:
    """Return exact per-port execution mode mapping for a compositional conservation network."""
    fam = str(comp_family).strip().lower()
    z = int(n_zones)
    if fam == "thermal":
        names = ["u_hdr"] + [f"u_chw_{i + 1}" for i in range(z)] + [f"u_trim_{i + 1}" for i in range(z)]
    elif fam == "header":
        names = ["u_hdr"] + [f"u_in_{i + 1}" for i in range(z)] + [f"u_out_{i + 1}" for i in range(z)]
    elif fam == "hx_recycle":
        names = ["u_hdr"] + [f"u_util_{i + 1}" for i in range(z)] + [f"u_byp_{i + 1}" for i in range(z)]
    elif fam == "parallel_utility":
        names = ["u_let"] + [f"u_spd_{i + 1}" for i in range(z)] + [f"u_rec_{i + 1}" for i in range(z)]
    elif fam == "quality_inv":
        names = ["u_draw"] + [f"u_hi_{i + 1}" for i in range(z)] + [f"u_lo_{i + 1}" for i in range(z)]
    else:
        return {}
    return {nm: "direct_actuator" for nm in names}


def resolve_mech_port_execution_modes(
    plant_name: str,
    *,
    mv_names: Optional[Sequence[str]] = None,
) -> dict[str, str]:
    """Look up explicit per-port execution modes for a mechanistic plant, falling back honestly to `'unknown'`."""
    if plant_name in MECH_PORT_EXECUTION_MODES:
        return dict(MECH_PORT_EXECUTION_MODES[plant_name])
    if mv_names is not None:
        return {str(nm): "unknown" for nm in mv_names}
    return {}


def summarize_port_execution_modes(port_modes: Mapping[str, str]) -> dict[str, int]:
    """Count ports per canonical execution mode (never inventing counts for absent modes)."""
    counts: dict[str, int] = {}
    for _, mode in port_modes.items():
        m = str(mode) if str(mode) in PORT_EXECUTION_MODES else "unknown"
        counts[m] = counts.get(m, 0) + 1
    return {k: counts[k] for k in sorted(counts)}


def _huber_sq(x: torch.Tensor, delta: float = _HUBER_DELTA) -> torch.Tensor:
    """Quadratic up to `delta`, linear beyond `delta` (exact x^2 inside `|x| <= delta`)."""
    ax = x.abs()
    return torch.where(ax <= delta, x * x, 2.0 * delta * ax - delta * delta)


def _permute_mv(a_canon: torch.Tensor, mv_perm: Optional[torch.Tensor]) -> torch.Tensor:
    """Map canonical-order MV commands `(B, M)` into public permuted MV order."""
    if mv_perm is None:
        return a_canon
    perm = mv_perm.to(device=a_canon.device, dtype=torch.long)
    if perm.ndim == 1:
        return a_canon.index_select(-1, perm)
    return torch.gather(a_canon, -1, perm)


def _permute_cv(y_canon: torch.Tensor, row_perm: Optional[torch.Tensor]) -> torch.Tensor:
    """Map canonical-order CV trajectories `(B, C)` into public permuted CV order."""
    if row_perm is None:
        return y_canon
    perm = row_perm.to(device=y_canon.device, dtype=torch.long)
    if perm.ndim == 1:
        return y_canon.index_select(-1, perm)
    return torch.gather(y_canon, -1, perm)


_NEUTRAL_DIM_UNITS: frozenset[str] = frozenset({"", "norm", "normalized", "unitless", "1", "dimensionless"})


def _wiring_same_dim_readback_mask_pub(
    batch: ProcessBatch,
    *,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Return `(B, M)` bool mask in public MV order indicating wired channels whose readback shares
    the same physical dimension as the commanded target in `mv_pos` (#558).

    Zero plant-name branching; inspects `batch.wiring_spec` roles, readback sources, and units only:
      - Unwired (`batch.wiring_spec is None`): returns `None` (100% bit-identical legacy path).
      - `direct_actuator` with `readback_source in ("actuator_pos", "pid_output")` -> `True`.
      - `built_in_sp` with `readback_source == "sp_readback"` and compatible physical unit -> `True`.
      - `outer_pi_sp` (any readback: `sp_readback` confirms SP rather than actuator execution and
        differs in physical dimension from `mv_pos`, while `actuator_pos`/`pid_output` is in
        actuator dimension vs SP target), `unknown`, or `readback_source == "none"` -> `False`
        (marked missing so incompatible dimensions are never subtracted).
    """
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is None:
        return None
    from hflash.wiring import (
        READBACK_ACTUATOR_POS,
        READBACK_PID_OUTPUT,
        READBACK_SP_READBACK,
        ROLE_BUILT_IN_SP,
        ROLE_DIRECT_ACTUATOR,
        ROLE_OUTER_PI_SP,
    )

    role = wspec.role_id.to(device=device)
    rb = wspec.readback_source_id.to(device=device)
    same_dim_drive = ((role == ROLE_DIRECT_ACTUATOR) | (role == ROLE_OUTER_PI_SP)) & (
        (rb == READBACK_ACTUATOR_POS) | (rb == READBACK_PID_OUTPUT)
    )
    same_dim_builtin = (role == ROLE_BUILT_IN_SP) & (rb == READBACK_SP_READBACK)
    if bool(same_dim_builtin.any().item()):
        w_units = getattr(wspec, "write_units", ())
        p_caps = getattr(wspec, "port_capabilities", ())
        n_b, nmv = int(role.shape[0]), int(role.shape[1])
        unit_ok = torch.ones((n_b, nmv), dtype=torch.bool)
        for u_i in range(min(n_b, len(w_units), len(p_caps))):
            wu_row = w_units[u_i]
            pc_row = p_caps[u_i]
            for j in range(min(nmv, len(wu_row), len(pc_row))):
                wu = str(wu_row[j]).strip().lower()
                pu = str(getattr(pc_row[j], "unit", "")).strip().lower()
                if (wu not in _NEUTRAL_DIM_UNITS) and (pu not in _NEUTRAL_DIM_UNITS) and (wu != pu):
                    unit_ok[u_i, j] = False
        same_dim_builtin = same_dim_builtin & unit_ok.to(device=device)

    same_dim_canon = same_dim_drive | same_dim_builtin
    return _permute_mv(same_dim_canon, batch.mv_perm).to(device=device, dtype=torch.bool)


def _wiring_pre_step_window_pub(
    batch: ProcessBatch,
    k: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Compute pre-step known write-window open mask `(B, M)` in public MV order (`(k % period_ticks) == 0`)."""
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is None:
        return None
    period_t = wspec.period_ticks.to(device=device).clamp_min(1)
    mvm_b = batch.c["mvm"].to(device=device) > 0
    win_canon = mvm_b & ((int(k) % period_t) == 0)
    return _permute_mv(win_canon, batch.mv_perm).to(device=device, dtype=dtype)


def _wiring_pre_step_auth_pub(
    batch: ProcessBatch,
    state: SimState,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Compute pre-step known remote write authority `(B, M)` in public MV order from `SimState.wiring_state`.

    Reads ONLY pre-step authorization flags (`remote_auth & ~local_manual`) — NEVER post-step
    accept/reject receipts — and returns `None` when `batch.wiring_spec is None`.
    """
    if getattr(batch, "wiring_spec", None) is None:
        return None
    ws = getattr(state, "wiring_state", None)
    if ws is None:
        return None
    w_auth_canon = (
        ws.remote_auth.to(device=device, dtype=torch.bool)
        & (~ws.local_manual.to(device=device, dtype=torch.bool))
    )
    return _permute_mv(w_auth_canon, batch.mv_perm).to(device=device, dtype=dtype)


def _clip_sent_prev_req(
    batch: ProcessBatch,
    u_pre_canon: torch.Tensor,
    k: int,
    req_pub: torch.Tensor,
    write_auth_pub: torch.Tensor,
    *,
    task_pre: Optional[Mapping[str, torch.Tensor]] = None,
    state: Optional[SimState] = None,
) -> torch.Tensor:
    """Compute exact `obs_contract/v1` `sent_clipped_norm_delta` matching `AIOM4PublicController._clip_prev_req()` (#558).

    Clips the requested public move `req_pub * slew_nom` against pre-step public MV limits `[ulo_pub, uhi_pub]`
    (using exact write-point coordinates on wired batches and lower-layer drive bounds on unwired batches)
    and normalizes by nominal `slew_nom`, producing exact `(u_clipped - u_pre) / slew_nom` in `[-1, 1]`
    without altering RL action sampling or log-probs.
    """
    dev = req_pub.device
    f64 = torch.float64
    wspec = getattr(batch, "wiring_spec", None)
    ws = getattr(state, "wiring_state", None) if state is not None else None
    if wspec is not None and ws is not None:
        from hflash.wiring import (
            IN_FLIGHT_ORDERED_PIPELINED,
            ROLE_OUTER_PI_SP,
            ZERO_DELTA_HOLD_LAST_SENT,
            ZERO_DELTA_RESEND_EFFECTIVE,
            compute_write_point_geometry,
        )

        geom = compute_write_point_geometry(batch, k=k, dtype=f64)
        mvm_b = batch.c["mvm"].to(device=batch.device) > 0.5
        is_outer = (wspec.role_id.to(device=batch.device) == ROLE_OUTER_PI_SP) & mvm_b
        wp_pos_norm = torch.where(
            is_outer,
            ws.effective_sp.to(device=batch.device, dtype=f64),
            ws.drive_cmd.to(device=batch.device, dtype=f64),
        )
        use_last_sent = (
            (wspec.zero_delta_policy_id.to(device=batch.device) == ZERO_DELTA_HOLD_LAST_SENT)
            | (
                (wspec.in_flight_policy_id.to(device=batch.device) == IN_FLIGHT_ORDERED_PIPELINED)
                & (ws.pending_count.to(device=batch.device) > 0)
                & (wspec.zero_delta_policy_id.to(device=batch.device) != ZERO_DELTA_RESEND_EFFECTIVE)
            )
        )
        wp_base_norm = torch.where(use_last_sent, ws.last_sent_target.to(device=batch.device, dtype=f64), wp_pos_norm)
        w_off = wspec.write_offset.to(device=batch.device, dtype=f64)
        w_sc = wspec.write_scale.to(device=batch.device, dtype=f64)
        wp_pos_eng = w_off + wp_base_norm * w_sc
        u0_p = _permute_mv(wp_pos_eng, batch.mv_perm).to(device=dev, dtype=f64)
        ulo_p = _permute_mv(geom["wp_lo_eng"], batch.mv_perm).to(device=dev, dtype=f64)
        uhi_p = _permute_mv(geom["wp_hi_eng"], batch.mv_perm).to(device=dev, dtype=f64)
        sl_eff_p = _permute_mv(geom["wp_slew_eng"], batch.mv_perm).to(device=dev, dtype=f64)
        sl_nom_p = _permute_mv(geom["wp_slew_nom_eng"], batch.mv_perm).to(device=dev, dtype=f64)
    else:
        t_pre = task_pre if task_pre is not None else batch.task(batch.seg_at(k), k)
        ulo_pub = t_pre["ulo"]
        uhi_pub = t_pre["uhi"]
        cap = batch.cap
        if cap is not None:
            cap_on = cap.active_at(k)
            nar = cap_on & cap.narrow_lim[:, None]
            ulo_pub, uhi_pub, _ = command_bounds(ulo_pub, uhi_pub, cap, nar, nar)
        u0_p = _permute_mv(u_pre_canon, batch.mv_perm).to(device=dev, dtype=f64)
        ulo_p = _permute_mv(ulo_pub, batch.mv_perm).to(device=dev, dtype=f64)
        uhi_p = _permute_mv(uhi_pub, batch.mv_perm).to(device=dev, dtype=f64)
        sl_nom_p = _permute_mv(batch.c["slew"], batch.mv_perm).to(device=dev, dtype=f64)
        sl_eff_p = torch.minimum(sl_nom_p, (uhi_p - ulo_p).clamp_min(0.0))

    a_f64 = req_pub.to(device=dev, dtype=f64).clamp(-1.0, 1.0)
    raw_delta = a_f64 * sl_eff_p
    if wspec is not None and ws is not None:
        # Directional travel clamp matching `ControlV1Session.compute_v1_available_travel`:
        # prevents 1-ULP float32 boundary overshoot from reversing sign into a phantom counter-move.
        up_avail = torch.minimum((uhi_p - u0_p).clamp_min(0.0), sl_eff_p)
        dn_avail = torch.minimum((u0_p - ulo_p).clamp_min(0.0), sl_eff_p)
        eff_delta = torch.where(
            raw_delta >= 0.0,
            torch.minimum(raw_delta, up_avail),
            torch.maximum(raw_delta, -dn_avail),
        )
    else:
        eff_delta = torch.minimum(torch.maximum(raw_delta, ulo_p - u0_p), uhi_p - u0_p)
        eff_delta = torch.clamp(eff_delta, -sl_eff_p, sl_eff_p)
    safe_nom = sl_nom_p.clamp_min(1e-12)
    valid = (write_auth_pub.to(device=dev, dtype=torch.bool)) & (sl_nom_p > 1e-12)
    clipped = torch.where(valid, (eff_delta / safe_nom).clamp(-1.0, 1.0), torch.zeros_like(eff_delta))
    if wspec is not None and ws is not None:
        # Suppress sub-1e-6 float32 limit-boundary rounding dust so saturated wired channels match
        # `ControlV1Session` zero-travel holds with identical packet counts.
        clipped = torch.where(clipped.abs() <= 1e-6, torch.zeros_like(clipped), clipped)
    return torch.nan_to_num(clipped, nan=0.0, posinf=1.0, neginf=-1.0).to(dtype=req_pub.dtype)


@torch.no_grad()
def _solve_prehistory_lqr(
    batch: ProcessBatch,
    st0: SimState,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute a fast (~2ms) batched discrete-time LQR stabilizer for pre-takeover warmup.

    Used strictly inside the training environment's pre-takeover operator (never at deploy)
    so open-loop unstable mechanistic plants (e.g. `exothermic_cstr_direct`) remain 100% live
    through causal prehistory generation.
    """
    dev = batch.device
    f32 = torch.float32
    n_b = batch.n
    nmv = batch.nmv
    mx_dim = st0.mx.shape[1]
    k_all = torch.zeros((n_b, nmv, mx_dim), device=dev, dtype=f32)
    x0_all = st0.mx.to(device=dev, dtype=f32).clone()
    xs_all = torch.ones((n_b, mx_dim), device=dev, dtype=f32)
    is_unstable = torch.zeros((n_b,), device=dev, dtype=torch.bool)

    for g in (batch.mech_groups or ()):
        m = g.m
        if g.idx.numel() == 0 or m.nx <= 0:
            continue
        nu = batch.nu
        chan_c = g.chan.clamp_max(max(nu - 1, 0))
        valid_ch = (g.chan < nu).to(st0.buf.dtype)
        din_eff = g.din.clamp_max(batch.dmax)
        win0 = g.wbase + (g.wscale * valid_ch) * st0.buf[g.idx[:, None], din_eff, chan_c]
        pb0 = g.P[g.ar, 0]
        x0 = st0.mx[g.idx, : m.nx]
        _, _, a_mat, bw_mat, _, _ = m.linear_decision_map(x0, win0, pb0, on_device=True)
        a_f = a_mat.to(device=dev, dtype=f32)
        bw_f = bw_mat.to(device=dev, dtype=f32)
        nx = m.nx
        nb = int(g.idx.shape[0])

        b_u = torch.zeros((nb, nx, nmv), device=dev, dtype=f32)
        for w_i in range(g.chan.shape[1]):
            ch = g.chan[:, w_i]
            mask = (ch < nmv).to(f32)
            sc = g.wscale[:, w_i].to(device=dev, dtype=f32) * mask
            idx_m = ch.clamp_max(nmv - 1)[:, None, None].expand(nb, nx, 1)
            b_u.scatter_add_(2, idx_m, (bw_f[:, :, w_i] * sc[:, None]).unsqueeze(-1))

        xs = m.xscale.to(device=dev, dtype=f32).reshape(-1)[:nx].clamp_min(1e-6)
        a_s = (a_f / xs[None, :, None] * xs[None, None, :]).to(dtype=torch.float64)
        b_s = (b_u / xs[None, :, None]).to(dtype=torch.float64)
        ab_ok = torch.isfinite(a_s).flatten(1).all(dim=1) & torch.isfinite(b_s).flatten(1).all(dim=1)
        if not bool(ab_ok.any()):
            continue
        a_s = torch.where(ab_ok[:, None, None], a_s, torch.zeros_like(a_s))
        b_s = torch.where(ab_ok[:, None, None], b_s, torch.zeros_like(b_s))

        # Detect open-loop unstable units so wrong-sign steady-state PI never fights LQR.
        eig_max = torch.linalg.eigvals(a_s).abs().amax(dim=-1)
        is_unstable[g.idx] = ab_ok & (eig_max > 0.995)

        # FP64 Joseph-form Riccati + solve_ex so stiff/DAE plants (e.g. `ph` steep titration)
        # remain strictly SPD and can never raise LinAlgError on an ill-conditioned batch row.
        f64 = torch.float64
        q_mat = torch.eye(nx, device=dev, dtype=f64).expand(nb, nx, nx).clone()
        r_mat = torch.eye(nmv, device=dev, dtype=f64).expand(nb, nmv, nmv).clone()
        eye_m = 1e-6 * torch.eye(nmv, device=dev, dtype=f64)[None]
        p_ric = q_mat.clone()
        k_g = torch.zeros((nb, nmv, nx), device=dev, dtype=f64)
        alive_ric = ab_ok.clone()
        for _ in range(40):
            bt_p = b_s.transpose(1, 2) @ p_ric
            s_mat = r_mat + bt_p @ b_s + eye_m
            s_mat = 0.5 * (s_mat + s_mat.transpose(1, 2))
            rhs = bt_p @ a_s
            s_safe = torch.where(alive_ric[:, None, None], s_mat, r_mat)
            rhs_safe = torch.where(alive_ric[:, None, None], rhs, torch.zeros_like(rhs))
            k_step, info = torch.linalg.solve_ex(s_safe, rhs_safe)
            step_ok = alive_ric & (info == 0) & torch.isfinite(k_step).flatten(1).all(dim=1)
            k_step = torch.where(step_ok[:, None, None], k_step, k_g)
            a_cl = a_s - b_s @ k_step
            p_next = q_mat + a_cl.transpose(1, 2) @ p_ric @ a_cl + k_step.transpose(1, 2) @ r_mat @ k_step
            p_next = 0.5 * (p_next + p_next.transpose(1, 2))
            p_ok = step_ok & torch.isfinite(p_next).flatten(1).all(dim=1) & (p_next.abs().amax(dim=(1, 2)) <= 1e12)
            k_g = torch.where(p_ok[:, None, None], k_step, k_g)
            p_ric = torch.where(p_ok[:, None, None], p_next, q_mat)
            alive_ric = p_ok
            if not bool(alive_ric.any()):
                break
        k_g_f32 = k_g.to(dtype=f32)
        finite_row = ab_ok & torch.isfinite(k_g_f32).flatten(1).all(dim=1)
        k_g_f32 = torch.where(finite_row[:, None, None], k_g_f32, torch.zeros_like(k_g_f32))
        k_all[g.idx, :, :nx] = k_g_f32
        xs_all[g.idx, :nx] = xs

    return k_all, x0_all, xs_all, is_unstable


def _fork_sim_state(state: SimState, groups: int) -> SimState:
    """Contiguously replicate every batched tensor (and optional `wiring_state`) in `SimState` along dim 0."""
    if hasattr(state, "select_units") and callable(state.select_units):
        n_b = int(state.u.shape[0])
        idx = torch.arange(n_b, device=state.u.device, dtype=torch.long).repeat_interleave(int(groups))
        return state.select_units(idx)
    return SimState(
        **{
            f.name: (
                getattr(state, f.name).repeat_interleave(groups, dim=0).clone()
                if getattr(state, f.name) is not None
                else None
            )
            for f in dataclass_fields(state)
        }
    )


def sample_random_mech_drift(
    seed: int,
) -> tuple[HflashMenu, dict[str, float], float, float]:
    """Sample continuous wider-than-eval wear/drift/fault settings for mechanistic training.

    Strictly covers broader continuous intervals than any frozen eval preset (zero leakage).
    """
    import random

    rng = random.Random((int(seed) * 0x9E3779B97F4A7C15 + 0xD21F7A10) & ((1 << 63) - 1))
    menu = HflashMenu(
        heavy=round(rng.uniform(0.0, 1.5), 4),
        shift=round(rng.uniform(0.0, 1.5), 4),
        wander=round(rng.uniform(0.7, 1.8), 4),
        proc=round(rng.uniform(0.7, 1.6), 4),
    )
    valve_cfg = dict(
        curve=round(rng.uniform(0.0, 0.75), 4),
        lag=round(rng.uniform(0.0, 0.75), 4),
        stick=round(rng.uniform(0.0, 0.55), 4),
        wear=round(rng.uniform(0.0, 0.90), 4),
    )
    actuator_fault_prob = round(rng.uniform(0.0, 0.60), 4)
    faults_prob = round(rng.uniform(0.0, 0.50), 4)
    return menu, valve_cfg, actuator_fault_prob, faults_prob


class HflashPretrainArena:
    """GPU-batched M.4 direct-RL adapter over Hflash's `pretrain_suite` mechanistic ODEs.

    Encodes Hflash public normalized `Obs` into M.4's exact fixed-origin causal coordinates
    (identical to `AIOM4PublicController._encode_obs_step(..., units="normalized")`) so policies
    trained on `HflashPretrainArena` transfer cleanly to Hflash evaluation suites with zero
    representation gap.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        plant_name: Optional[str] = None,
        seed: int = 0,
        device: Any = "cpu",
        steps: int = 64,
        prior: str = "full",
        history: str = "mixed",
        mask_history: bool = False,
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        permute_slots: bool = True,
        nseg: Optional[int] = None,
        dv_delay_max: int = 0,
        quiet: bool = False,
        wrong_archive_prob: float = 0.0,
        archive_regime_shift: bool = False,
        industrial_drift: bool = False,
        preserve_track_limits: bool = False,
        plan_steps: Optional[int] = None,
        fixed_nseg: Optional[int] = None,
        frozen_problem: Optional[Any] = None,
        work_order_cfg: Optional[Mapping[str, Any]] = None,
        work_order: Optional[HflashWorkOrder] = None,
        plant: Optional[Any] = None,
    ) -> None:
        if frozen_problem is not None:
            if int(steps) < 1:
                raise ValueError(f"steps must be a positive integer, got steps={steps}")
            if int(b) != int(frozen_problem.n_units):
                raise ValueError(
                    f"b={b} does not match frozen_problem.n_units={frozen_problem.n_units}"
                )
            from aio.m4.problem_slice import _populate_arena_from_frozen_problem

            _populate_arena_from_frozen_problem(
                self,
                frozen_problem,
                horizon=int(steps),
                unit_indices=None,
                device=device,
            )
            return

        if work_order is not None:
            if int(b) != int(work_order.n_units):
                raise ValueError(
                    f"b={b} does not match work_order.n_units={work_order.n_units}"
                )
            self._init_from_work_order_args(
                cfg=cfg,
                work_order=work_order,
                steps=steps,
                device=device,
                prior=prior,
                history=history,
                mask_history=mask_history,
                archive_k=archive_k,
                guard_mode=guard_mode,
                quiet=quiet,
                wrong_archive_prob=wrong_archive_prob,
                archive_regime_shift=archive_regime_shift,
                industrial_drift=industrial_drift,
                preserve_track_limits=preserve_track_limits,
                plant_name=plant_name,
            )
            return

        if plant is not None:
            raw_pname = str(plant_name) if plant_name else str(getattr(plant, "name", "custom_plant"))
            _assert_not_frozen_mech_token(raw_pname)
            _assert_not_frozen_mech_token(str(getattr(plant, "name", raw_pname)))
            resolved_plant_name = raw_pname
        else:
            if not plant_name:
                raise ValueError("HflashPretrainArena requires `plant_name`, `plant`, `work_order`, or `frozen_problem`")
            # Strict zero-leakage validation on every instantiation (including frozen aliases & suites).
            _assert_not_frozen_mech_token(plant_name)
            if plant_name not in _HFLASH_PRETRAIN_SET:
                raise ValueError(
                    f"Plant {plant_name!r} is not in Hflash split='train' mechanistic pool "
                    f"(allowed {len(HFLASH_TRAIN_MECH_PLANTS)}: {HFLASH_TRAIN_MECH_PLANTS})"
                )
            pinfo = get_plant(plant_name, include_contrib=False)
            if pinfo.split != "train" or pinfo.heldout or pinfo.suite == "contrib_suite":
                raise ValueError(
                    f"ZERO-LEAKAGE VIOLATION: plant {plant_name!r} has suite={pinfo.suite!r}, "
                    f"split={pinfo.split!r}, heldout={pinfo.heldout}"
                )
            resolved_plant_name = str(plant_name)
        if prior not in ("full", "primary", "primary_only", "mixed", "none"):
            raise ValueError(
                f"Unsupported prior={prior!r}; expected one of ('full', 'primary', 'primary_only', 'mixed', 'none')"
            )
        if history not in ("mixed", "random", "pi", "confounded_pi", "quiet", "cold_start", "masked_history"):
            raise ValueError(
                f"Unsupported history={history!r}; expected one of ('mixed', 'random', 'pi', 'confounded_pi', 'quiet', 'cold_start', 'masked_history')"
            )
        if history == "masked_history":
            # Backward-compatible alias for (history="mixed", mask_history=True);
            # prefer passing the original incumbent `history` plus `mask_history=True` (#512).
            history = "mixed"
            mask_history = True
        if int(b) < 1 or int(steps) < 1:
            raise ValueError(f"b and steps must be positive integers, got b={b}, steps={steps}")
        if plan_steps is not None and int(plan_steps) < 1:
            raise ValueError(f"plan_steps must be a positive integer, got plan_steps={plan_steps}")
        if fixed_nseg is not None and int(fixed_nseg) < 1:
            raise ValueError(f"fixed_nseg must be a positive integer, got fixed_nseg={fixed_nseg}")
        if nseg is not None and fixed_nseg is not None and int(nseg) != int(fixed_nseg):
            raise ValueError(f"Conflicting nseg={nseg} and fixed_nseg={fixed_nseg}")

        k_arc = 0 if history == "cold_start" else (int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k))
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        out_dev = torch.device(device)
        # Hflash solver supports CPU and CUDA natively; fall back to CPU physics on MPS/other.
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

        self.b = int(b)
        self.plant_name = resolved_plant_name
        self.steps = int(steps)
        self.plan_steps = int(self.steps if plan_steps is None else plan_steps)
        self.dev = device
        self._out_dev = out_dev
        self._sim_dev = sim_dev
        self.groups = 1
        self.prior_mode = str(prior)
        self.history_kind = str(history)
        self.mask_history = bool(mask_history) and (self.history_kind != "cold_start")
        self.guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = guard_mode
        self.window = int(cfg.window)
        self._spec_dim = int(getattr(cfg, "spec_dim", F_SPEC))
        self._bound_active_input = bool(getattr(cfg, "bound_active_input", False))
        self.archive_k = k_arc
        self.w = 0 if history == "cold_start" else self.window * (1 + k_arc)
        self.seed = int(seed)
        self.quiet = bool(quiet)
        self.wrong_archive_prob = float(wrong_archive_prob)
        self.archive_regime_shift = bool(archive_regime_shift)
        self.industrial_drift = bool(industrial_drift)
        self.preserve_track_limits = bool(preserve_track_limits)
        self._work_order_cfg: Optional[dict[str, Any]] = dict(work_order_cfg) if work_order_cfg is not None else None
        self._work_order: Optional[HflashWorkOrder] = None

        design_steps = int(self.plan_steps)
        total_horizon = self.w + design_steps
        nseg_opt = fixed_nseg if fixed_nseg is not None else nseg
        nseg_use = (
            int(nseg_opt)
            if nseg_opt is not None
            else (1 if self.quiet else min(8, max(4, total_horizon // 80 + 2)))
        )
        self.fixed_nseg = int(nseg_use)

        drift_kw: dict[str, Any] = {}
        if self.industrial_drift and (not self.quiet):
            d_menu, d_valve_cfg, d_act_p, d_flt_p = sample_random_mech_drift(self.seed)
            drift_kw = dict(
                menu=d_menu,
                valve_cfg=d_valve_cfg,
                actuator_fault_prob=d_act_p,
                faults_prob=d_flt_p,
            )

        self._batch: ProcessBatch = build_mech(
            self.b,
            seed=self.seed,
            plants=[plant] if plant is not None else [self.plant_name],
            dims="compact",
            device=sim_dev,
            dtype=torch.float32,
            nseg=nseg_use,
            permute_slots=bool(permute_slots),
            include_contrib=False,
            quiet=self.quiet,
            dv_delay_max=int(dv_delay_max),
            fast_train=True,
            preserve_track_limits=self.preserve_track_limits,
            **drift_kw,
        )
        if (not self.quiet) and self._batch.faults is not None and bool(self._batch.faults.active.any()):
            re_fs, flt_reg = reanchor_fault_spec_five_regime(
                self._batch.faults,
                seed=self.seed,
                anchor_tick=self.w,
                rollout_horizon=design_steps,
            )
            self._batch = self._batch.with_faults(re_fs if bool(re_fs.active.any()) else None)
            self._batch.meta["event_schedule"] = _summarize_cap_fault_schedule_meta(
                self.b,
                anchor_tick=self.w,
                rollout_horizon=design_steps,
                episode_horizon=max(HFLASH_HORIZON, total_horizon + 32),
                phase_mode="five_regime",
                cap_spec=self._batch.cap,
                fault_spec=self._batch.faults,
                cap_regime=None,
                fault_regime=flt_reg,
            )
        self._init_from_batch()

    def _init_from_work_order_args(
        self,
        *,
        cfg: Any,
        work_order: HflashWorkOrder,
        steps: Optional[int] = None,
        device: Any = None,
        prior: str = "full",
        history: str = "cold_start",
        mask_history: bool = False,
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        quiet: bool = False,
        wrong_archive_prob: float = 0.0,
        archive_regime_shift: bool = False,
        industrial_drift: bool = False,
        preserve_track_limits: bool = False,
        plant_name: Optional[str] = None,
    ) -> None:
        if not isinstance(work_order, HflashWorkOrder):
            raise TypeError(f"work_order must be HflashWorkOrder, got {type(work_order).__name__}")
        work_order.verify_integrity()
        if prior not in ("full", "primary", "primary_only", "mixed", "none"):
            raise ValueError(
                f"Unsupported prior={prior!r}; expected one of ('full', 'primary', 'primary_only', 'mixed', 'none')"
            )
        if history not in ("mixed", "random", "pi", "confounded_pi", "quiet", "cold_start", "masked_history"):
            raise ValueError(
                f"Unsupported history={history!r}; expected one of ('mixed', 'random', 'pi', 'confounded_pi', 'quiet', 'cold_start', 'masked_history')"
            )
        if history == "masked_history":
            history = "mixed"
            mask_history = True
        eff_steps = int(work_order.plan_steps if steps is None else steps)
        if eff_steps < 1:
            raise ValueError(f"steps must be a positive integer, got steps={eff_steps}")

        k_arc = 0 if history == "cold_start" else (int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k))
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        batch = work_order.batch
        meta_pnames = batch.meta.get("unit_plant_names") or batch.meta.get("plant_names")
        if isinstance(meta_pnames, (list, tuple)):
            for mp in set(str(x) for x in meta_pnames):
                _assert_not_frozen_mech_token(mp)
        if plant_name is not None:
            _assert_not_frozen_mech_token(str(plant_name))

        out_dev = torch.device(batch.device if device is None else device)
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

        if plant_name is not None:
            resolved_name = str(plant_name)
        elif work_order.unit_mother_families:
            uniq_fams = sorted(set(str(x) for x in work_order.unit_mother_families))
            resolved_name = uniq_fams[0] if len(uniq_fams) == 1 else f"work_order_{len(uniq_fams)}_families"
        elif isinstance(meta_pnames, (list, tuple)) and len(meta_pnames) > 0:
            uniq = sorted({str(x) for x in meta_pnames})
            resolved_name = uniq[0] if len(uniq) == 1 else f"batch_{len(uniq)}_plants"
        else:
            resolved_name = f"work_order_{batch.ncv}x{batch.nmv}"

        self.b = int(work_order.n_units)
        self.plant_name = resolved_name
        self.steps = eff_steps
        self.plan_steps = int(work_order.plan_steps)
        self.fixed_nseg = int(work_order.fixed_nseg)
        self.dev = out_dev if device is None else device
        self._out_dev = out_dev
        self._sim_dev = sim_dev
        self.groups = 1
        self.prior_mode = str(prior)
        self.history_kind = str(history)
        self.mask_history = bool(mask_history) and (self.history_kind != "cold_start")
        self.guard_mode = guard_mode
        self.window = int(cfg.window)
        self._spec_dim = int(getattr(cfg, "spec_dim", F_SPEC))
        self._bound_active_input = bool(getattr(cfg, "bound_active_input", False))
        self.archive_k = k_arc
        self.w = 0 if history == "cold_start" else self.window * (1 + k_arc)
        self.seed = int(work_order.seed)
        self.quiet = bool(quiet)
        self.wrong_archive_prob = float(wrong_archive_prob)
        self.archive_regime_shift = bool(archive_regime_shift)
        self.industrial_drift = bool(industrial_drift)
        self.preserve_track_limits = bool(
            preserve_track_limits or bool(batch.meta.get("preserve_track_limits", False))
        )
        self._work_order = work_order
        self._work_order_cfg = None
        self._batch = batch.to(sim_dev, torch.float32)
        self._init_from_batch()

    @classmethod
    def from_work_order(
        cls,
        cfg: Any,
        work_order: HflashWorkOrder,
        *,
        steps: Optional[int] = None,
        device: Any = None,
        prior: str = "full",
        history: str = "cold_start",
        mask_history: bool = False,
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        quiet: bool = False,
        wrong_archive_prob: float = 0.0,
        archive_regime_shift: bool = False,
        industrial_drift: bool = False,
        preserve_track_limits: bool = False,
        plant_name: Optional[str] = None,
    ) -> "HflashPretrainArena":
        """Wrap ANY pure-Hflash `HflashWorkOrder` with ZERO plant-name branching (#558)."""
        arena = cls.__new__(cls)
        arena._init_from_work_order_args(
            cfg=cfg,
            work_order=work_order,
            steps=steps,
            device=device,
            prior=prior,
            history=history,
            mask_history=mask_history,
            archive_k=archive_k,
            guard_mode=guard_mode,
            quiet=quiet,
            wrong_archive_prob=wrong_archive_prob,
            archive_regime_shift=archive_regime_shift,
            industrial_drift=industrial_drift,
            preserve_track_limits=preserve_track_limits,
            plant_name=plant_name,
        )
        return arena

    @classmethod
    def from_frozen_problem(
        cls,
        problem: Any,
        *,
        horizon: Optional[int] = None,
        unit_indices: Optional[Sequence[int]] = None,
        device: Any = None,
    ) -> "HflashPretrainArena":
        """Build an isolated arena viewing a `FrozenProblem` over any observation `horizon` or unit subset.

        Never re-draws faults, disturbances, `nseg`, or wiring; deep-clones the frozen handover
        snapshot so the underlying `FrozenProblem` remains strictly unmutated (#558).
        """
        from aio.m4.problem_slice import slice_problem_arena

        return slice_problem_arena(
            problem,
            horizon=horizon,
            unit_indices=unit_indices,
            device=device,
            arena_cls=(None if cls is HflashPretrainArena else cls),
        )

    @classmethod
    def from_batch(
        cls,
        cfg: Any,
        batch: ProcessBatch,
        *,
        seed: int = 0,
        device: Any = "cpu",
        steps: int = 64,
        plan_steps: Optional[int] = None,
        prior: str = "full",
        history: str = "mixed",
        mask_history: bool = False,
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        quiet: bool = False,
        wrong_archive_prob: float = 0.0,
        archive_regime_shift: bool = False,
        industrial_drift: bool = False,
        preserve_track_limits: bool = False,
        plant_name: Optional[str] = None,
        work_order_cfg: Optional[Mapping[str, Any]] = None,
        work_order: Optional[HflashWorkOrder] = None,
    ) -> "HflashPretrainArena":
        """Wrap an arbitrary pre-built `ProcessBatch` (including wired/compositional batches) purely
        via `ProcessBatch` metadata/specs with ZERO plant-name branching (#558)."""
        if prior not in ("full", "primary", "primary_only", "mixed", "none"):
            raise ValueError(
                f"Unsupported prior={prior!r}; expected one of ('full', 'primary', 'primary_only', 'mixed', 'none')"
            )
        if history not in ("mixed", "random", "pi", "confounded_pi", "quiet", "cold_start", "masked_history"):
            raise ValueError(
                f"Unsupported history={history!r}; expected one of ('mixed', 'random', 'pi', 'confounded_pi', 'quiet', 'cold_start', 'masked_history')"
            )
        if history == "masked_history":
            history = "mixed"
            mask_history = True
        if int(steps) < 1:
            raise ValueError(f"steps must be a positive integer, got steps={steps}")
        if plan_steps is not None and int(plan_steps) < 1:
            raise ValueError(f"plan_steps must be a positive integer, got plan_steps={plan_steps}")

        k_arc = 0 if history == "cold_start" else (int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k))
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        # Enforce zero-leakage against any frozen eval plant names declared in batch metadata.
        meta_pnames = batch.meta.get("unit_plant_names") or batch.meta.get("plant_names")
        if isinstance(meta_pnames, (list, tuple)):
            for mp in set(str(x) for x in meta_pnames):
                _assert_not_frozen_mech_token(mp)
        if plant_name is not None:
            _assert_not_frozen_mech_token(str(plant_name))

        out_dev = torch.device(device)
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

        arena = cls.__new__(cls)
        arena.b = int(batch.n)
        if plant_name is not None:
            resolved_name = str(plant_name)
        elif isinstance(meta_pnames, (list, tuple)) and len(meta_pnames) > 0:
            uniq = sorted({str(x) for x in meta_pnames})
            resolved_name = uniq[0] if len(uniq) == 1 else f"batch_{len(uniq)}_plants"
        else:
            resolved_name = f"process_batch_{batch.ncv}x{batch.nmv}"
        arena.plant_name = resolved_name
        arena.steps = int(steps)
        arena.plan_steps = int(arena.steps if plan_steps is None else plan_steps)
        arena.fixed_nseg = int(batch.nseg)
        arena.dev = device
        arena._out_dev = out_dev
        arena._sim_dev = sim_dev
        arena.groups = 1
        arena.prior_mode = str(prior)
        arena.history_kind = str(history)
        arena.mask_history = bool(mask_history) and (arena.history_kind != "cold_start")
        arena.guard_mode = guard_mode
        arena.window = int(cfg.window)
        arena._spec_dim = int(getattr(cfg, "spec_dim", F_SPEC))
        arena._bound_active_input = bool(getattr(cfg, "bound_active_input", False))
        arena.archive_k = k_arc
        arena.w = 0 if history == "cold_start" else arena.window * (1 + k_arc)
        arena.seed = int(seed)
        arena.quiet = bool(quiet)
        arena.wrong_archive_prob = float(wrong_archive_prob)
        arena.archive_regime_shift = bool(archive_regime_shift)
        arena.industrial_drift = bool(industrial_drift)
        arena.preserve_track_limits = bool(
            preserve_track_limits or bool(batch.meta.get("preserve_track_limits", False))
        )
        arena._work_order_cfg = dict(work_order_cfg) if work_order_cfg is not None else None
        arena._work_order = work_order
        arena._batch = batch.to(sim_dev, torch.float32)
        arena._init_from_batch()
        return arena

    def _init_from_batch(self) -> None:
        """Finalize work-order compilation, cached masks, prehistory, dynamic spec, and 8-metric buffers."""
        out_dev = self._out_dev
        sim_dev = self._sim_dev
        self.c = int(self._batch.ncv)
        self.m = int(self._batch.nmv)

        # Unified work-order hook (shared by Linear, Mech, Compositional, and any dynamic Plant; #558).
        self.work_order: Optional[HflashWorkOrder] = None
        self.work_order_id: Optional[str] = None
        self.physical_task_id: Optional[str] = None
        self.controller_view_id: Optional[str] = None
        self.unit_task_weights: Optional[torch.Tensor] = None
        self.unit_action_seeds: Optional[torch.Tensor] = None
        self.unit_mother_families: tuple[str, ...] = ()
        self.unit_topologies: tuple[str, ...] = ()
        self.unit_device_capabilities: tuple[tuple[str, ...], ...] = ()
        self.unit_upper_write_points: tuple[tuple[str, ...], ...] = ()
        self.unit_inner_loop_impls: tuple[tuple[str, ...], ...] = ()
        self.lock_per_unit_sampling: bool = False

        wo_active: Optional[HflashWorkOrder] = getattr(self, "_work_order", None)
        wo_cfg = getattr(self, "_work_order_cfg", None)
        if wo_active is not None:
            self._batch = wo_active.batch.to(sim_dev, torch.float32)
        elif wo_cfg is not None and self._batch.wiring_spec is None:
            cfg_d = dict(wo_cfg)
            extra_unit_ids = cfg_d.pop("unit_ids", None)
            extra_fams = cfg_d.pop("unit_mother_families", None)
            extra_topos = cfg_d.pop("unit_topologies", None)
            extra_weights = cfg_d.pop("unit_task_weights", None)
            extra_auth_ev = cfg_d.pop("auth_events_per_unit", None)
            extra_builtin = cfg_d.pop("builtin_regulators", None)

            if "partition_family" not in cfg_d or not str(cfg_d["partition_family"]).strip():
                if isinstance(self, HflashCompositionalArena):
                    cfg_d["partition_family"] = f"comp:{self.comp_family}"
                elif isinstance(self, HflashLinearArena):
                    cfg_d["partition_family"] = "linear"
                else:
                    cfg_d["partition_family"] = str(self.plant_name)
            if "partition_topology" not in cfg_d or not str(cfg_d["partition_topology"]).strip():
                if isinstance(self, HflashCompositionalArena):
                    cfg_d["partition_topology"] = f"{self.n_zones}z_{self.topology}"
                else:
                    cfg_d["partition_topology"] = f"{self.c}x{self.m}"
            cfg_d["plan_steps"] = int(self.plan_steps)
            cfg_d["handover_tick"] = int(self.w)
            cfg_d["fixed_nseg"] = int(self.fixed_nseg)
            if bool(getattr(self, "quiet", False)):
                # Enforce bumpless quiet zero-drift invariants (< 1e-4) on quiet tickets.
                cfg_d["auth_event_prob"] = 0.0
                cfg_d["delay_ticks_choices"] = (0,)
                cfg_d["period_ticks_choices"] = (1,)
                cfg_d["slow_sensor_prob"] = 0.0
                cfg_d["readback_modes"] = ("normal",)
                cfg_d["readback_stale_period_ticks"] = 0
            recipe = WorkOrderRecipe.from_dict(cfg_d)
            wo_active = compile_work_order(
                self._batch,
                recipe,
                seed=int(self.seed),
                unit_ids=extra_unit_ids,
                unit_mother_families=extra_fams,
                unit_topologies=extra_topos,
                unit_task_weights=extra_weights,
                auth_events_per_unit=extra_auth_ev,
                builtin_regulators=extra_builtin,
                calm_reset=bool(getattr(self, "quiet", False)),
            )
            self._batch = wo_active.batch.to(sim_dev, torch.float32)

        if wo_active is not None:
            self.work_order = wo_active
            self.work_order_id = str(wo_active.work_order_id)
            self.physical_task_id = str(getattr(wo_active, "physical_task_id", "") or "") or None
            self.controller_view_id = str(getattr(wo_active, "controller_view_id", "") or "") or None
            self.unit_task_weights = wo_active.unit_task_weights.to(device=out_dev, dtype=torch.float32).clone()
            self.unit_action_seeds = wo_active.unit_action_seeds.to(device=out_dev, dtype=torch.int64).clone()
            self.unit_mother_families = tuple(str(x) for x in wo_active.unit_mother_families)
            self.unit_topologies = tuple(str(x) for x in wo_active.unit_topologies)
            self.unit_device_capabilities = tuple(
                tuple(str(x) for x in r) for r in wo_active.unit_device_capabilities
            )
            self.unit_upper_write_points = tuple(
                tuple(str(x) for x in r) for r in wo_active.unit_upper_write_points
            )
            self.unit_inner_loop_impls = tuple(
                tuple(str(x) for x in r) for r in wo_active.unit_inner_loop_impls
            )
            self.lock_per_unit_sampling = True
            self._batch.meta["work_order_id"] = self.work_order_id
            if self.physical_task_id is not None:
                self._batch.meta["physical_task_id"] = self.physical_task_id
            if self.controller_view_id is not None:
                self._batch.meta["controller_view_id"] = self.controller_view_id
        else:
            bmeta = self._batch.meta
            if isinstance(bmeta.get("work_order_id"), str):
                self.work_order_id = str(bmeta["work_order_id"])
            if isinstance(bmeta.get("physical_task_id"), str):
                self.physical_task_id = str(bmeta["physical_task_id"])
            if isinstance(bmeta.get("controller_view_id"), str):
                self.controller_view_id = str(bmeta["controller_view_id"])
            if isinstance(bmeta.get("unit_task_weights"), torch.Tensor) and int(bmeta["unit_task_weights"].numel()) == self.b:
                self.unit_task_weights = bmeta["unit_task_weights"].to(device=out_dev, dtype=torch.float32).clone()
            if isinstance(bmeta.get("unit_action_seeds"), torch.Tensor) and int(bmeta["unit_action_seeds"].numel()) == self.b:
                self.unit_action_seeds = bmeta["unit_action_seeds"].to(device=out_dev, dtype=torch.int64).clone()
                self.lock_per_unit_sampling = True
            if isinstance(bmeta.get("unit_mother_families"), (list, tuple)) and len(bmeta["unit_mother_families"]) == self.b:
                self.unit_mother_families = tuple(str(x) for x in bmeta["unit_mother_families"])
            if isinstance(bmeta.get("unit_topologies"), (list, tuple)) and len(bmeta["unit_topologies"]) == self.b:
                self.unit_topologies = tuple(str(x) for x in bmeta["unit_topologies"])
            if self._batch.wiring_spec is not None:
                layers_all = [self._batch.wiring_spec.channel_fact_layers(u) for u in range(self.b)]
                self.unit_device_capabilities = tuple(
                    tuple(str(x["device_capability"]) for x in lu) for lu in layers_all
                )
                self.unit_upper_write_points = tuple(
                    tuple(str(x["upper_write_point"]) for x in lu) for lu in layers_all
                )
                self.unit_inner_loop_impls = tuple(
                    tuple(str(x["inner_loop_impl"]) for x in lu) for lu in layers_all
                )

        # Precompute same-dim readback mask ONCE on-device (ZERO per-tick .item() / .cpu() / .tolist()).
        self._cached_same_dim_pub: Optional[torch.Tensor] = (
            compute_wired_readback_same_dim(self._batch, permuted=True).to(device=sim_dev, dtype=torch.bool)
            if self._batch.wiring_spec is not None
            else None
        )

        self._sim_k: int = 0
        self._state: SimState
        self._cum_tgt_shift: torch.Tensor
        full_hist, spec_takeover, prior_takeover, dt_takeover = self._build_prehistory()

        # Snapshot cumulative wiring factual baseline at takeover (pure on-device, zero sync)
        # so end-of-episode `extract_wiring_factual_summary` measures exact rollout-window counts.
        ws_handover = getattr(self._state, "wiring_state", None)
        self._handover_wiring_factual: Optional[dict[str, torch.Tensor]] = (
            {k: v.clone() for k, v in ws_handover.channel_factual_summary(self._batch).items()}
            if (self._batch.wiring_spec is not None and ws_handover is not None)
            else None
        )

        # Dynamic per-tick spec (CV zone bounds / weights / MV limits update on grade shifts,
        # matching AIOM4PublicController per-tick spec encoding, #428); prior & dt remain static.
        self.dynamic_spec: bool = True
        self.spec = spec_takeover.to(device=out_dev, dtype=torch.float32)
        self.prior = prior_takeover.to(device=out_dev, dtype=torch.float32)
        self.dt = dt_takeover.to(device=out_dev, dtype=torch.float32)

        if self.history_kind == "cold_start":
            self.archive = None
            self.hist = full_hist[:, 0:1].expand(self.b, self.window + 1, self.c + self.m, F_REC).to(
                device=out_dev, dtype=torch.float32
            ).clone()
        elif self.mask_history:
            # #509/#512: identical physical plant, incumbent prehistory (`mixed`/`random`/`pi`/`quiet`),
            # nseg, and takeover state `_sim_k`, masking ONLY policy-visible history & archive so
            # fixed-action / zero-action Hold gets bit-exact trajectory, cost, fail, and travel!
            self.archive = None
            self.hist = full_hist[:, -1:].expand(self.b, self.window + 1, self.c + self.m, F_REC).to(
                device=out_dev, dtype=torch.float32
            ).clone()
        elif self.archive_k > 0:
            chunks = [
                full_hist[:, j * self.window : (j + 1) * self.window + 1]
                for j in range(self.archive_k)
            ]
            arc_t = torch.stack(chunks, dim=1).to(
                device=out_dev, dtype=torch.float32
            ).clone()
            # Native wrong-archive / historian tag-swap interference directly on ProcessBatch (zero sim overhead).
            # Draw on CPU generator so CPU prefetch workers and sync CUDA builds produce bit-identical masks.
            if float(getattr(self, "wrong_archive_prob", 0.0)) > 0.0 and self.b >= 2:
                g_wa = torch.Generator(device="cpu").manual_seed((int(self.seed) ^ 0x4A2C1D9) & ((1 << 63) - 1))
                u_wa = torch.rand((self.b,), generator=g_wa, device="cpu")
                swap_m_cpu = u_wa < float(self.wrong_archive_prob)
                if bool(swap_m_cpu.any()):
                    other_idx = (torch.arange(self.b, device=out_dev) + 1) % self.b
                    other_arc = arc_t[other_idx]
                    if self.archive_k >= 2:
                        # 50% replace all archive chunks; 50% corrupt only older chunks leaving latest archive intact.
                        all_m_cpu = swap_m_cpu & (torch.rand((self.b,), generator=g_wa, device="cpu") < 0.50)
                        old_m_cpu = swap_m_cpu & (~all_m_cpu)
                        all_m = all_m_cpu.to(device=out_dev)
                        old_m = old_m_cpu.to(device=out_dev)
                        arc_t = torch.where(all_m[:, None, None, None, None], other_arc, arc_t)
                        arc_t[:, :-1] = torch.where(old_m[:, None, None, None, None], other_arc[:, :-1], arc_t[:, :-1])
                    else:
                        swap_m = swap_m_cpu.to(device=out_dev)
                        arc_t = torch.where(swap_m[:, None, None, None, None], other_arc, arc_t)
            self.archive = arc_t
            self.hist = full_hist[:, -self.window - 1 :].to(device=out_dev, dtype=torch.float32).clone()
        else:
            self.archive = None
            self.hist = full_hist.to(device=out_dev, dtype=torch.float32).clone()

        self.snap = self.hist[:, -1].clone()
        self.remote_auth = self.snap[:, self.c :, 8].clone()
        self.time = 0

        # 8-metric contract & per-step command/loss breakdown buffers (updated on every step()).
        z_b = torch.zeros(self.b, device=out_dev, dtype=torch.float32)
        z_bm = torch.zeros((self.b, self.m), device=out_dev, dtype=torch.float32)
        z_bc = torch.zeros((self.b, self.c), device=out_dev, dtype=torch.float32)
        z_bm_b = torch.zeros((self.b, self.m), device=out_dev, dtype=torch.bool)
        z_bm_i = torch.zeros((self.b, self.m), device=out_dev, dtype=torch.long)
        neg_bm_i = torch.full((self.b, self.m), -1, device=out_dev, dtype=torch.long)
        self.last_max_viol = z_b.clone()
        self.last_any_viol = torch.zeros(self.b, device=out_dev, dtype=torch.bool)
        self.last_econ_cost = z_b.clone()
        self.last_trk_term = z_b.clone()
        self.last_zon_term = z_b.clone()
        self.last_travel_pen = z_b.clone()
        self.last_cmd_pen = z_b.clone()
        self.last_raw_op_cost = z_b.clone()
        self.last_post_event_cost = z_b.clone()
        self.last_new_process_trip = z_b.clone()
        self.last_new_numeric_fail = z_b.clone()
        self.last_new_auth_exit = z_b.clone()
        self.last_spec_in_band_frac = z_b.clone()
        self.last_spec_all_in_band = z_b.clone()
        self.last_reachable_ref_in_band_frac = z_b.clone()
        self.last_reachable_ref_all_in_band = z_b.clone()
        self.last_write_authority = z_bm.clone()
        self.last_remote_authorized = z_bm_b.clone()
        self.last_write_window_open = z_bm_b.clone()
        self.last_packet_sent = z_bm_b.clone()
        self.last_sent_request_id = neg_bm_i.clone()
        self.last_sent_clipped = z_bm_b.clone()
        self.last_settled_request_id = neg_bm_i.clone()
        self.last_settled_status = z_bm_i.clone()
        self.last_settled_clipped = z_bm_b.clone()
        self.last_in_flight_count = z_bm_i.clone()
        self.last_requested_action = z_bm.clone()
        self.last_sent_action = z_bm.clone()
        self.last_adopted_command = z_bm.clone()
        self.last_upper_adopted_command = z_bm.clone()
        self.last_upper_adopted_mask = z_bm_b.clone()
        self.last_effective_sp = z_bm.clone()
        self.last_effective_sp_delta = z_bm.clone()
        self.last_lower_drive_delta = z_bm.clone()
        self.last_inner_pv = z_bc.clone()
        self.last_adopted_u = z_bm.clone()
        self.last_achieved_xv = z_bm.clone()
        self._init_shadow_event_tracking()

    def _shadow_execution_fidelity(self) -> str:
        """Legacy execution fidelity tag for #558 Stage-1 shadow dynamic event coverage (kept backward-compatible)."""
        ov = getattr(self, "_frozen_execution_fidelity", None)
        if isinstance(ov, str) and ov:
            return ov
        meta_ef = self._batch.meta.get("execution_fidelity") if hasattr(self, "_batch") else None
        if isinstance(meta_ef, str) and meta_ef:
            return meta_ef
        if hasattr(self, "_batch") and not bool(self._batch.mech_groups):
            return "approx_first_order"
        return "exact_ode_inner_loop"

    def _shadow_plant_solver_fidelity(self) -> str:
        """Orthogonal plant solver fidelity tag (`exact_symbolic_ode` | `exact_symbolic_dae` | `linear_discrete` | `metadata_only`, #554)."""
        ov = getattr(self, "_frozen_solver_fidelity", None)
        if isinstance(ov, str) and ov:
            return ov
        meta_sf = self._batch.meta.get("solver_fidelity") if hasattr(self, "_batch") else None
        if isinstance(meta_sf, str) and meta_sf:
            return meta_sf
        if hasattr(self, "_batch") and bool(self._batch.mech_groups):
            for g in self._batch.mech_groups:
                for q in g.m.plants:
                    if any(float(s.get("mass", 1.0)) == 0.0 for s in getattr(q, "xs", ())):
                        return "exact_symbolic_dae"
            return "exact_symbolic_ode"
        if hasattr(self, "_batch") and not bool(self._batch.mech_groups):
            return "linear_discrete"
        return "exact_symbolic_dae" if self.plant_name in HFLASH_TRAIN_MECH_DAE else "exact_symbolic_ode"

    def _shadow_port_execution_modes(self) -> dict[str, str]:
        """Orthogonal per-port execution mode map derived capability-first (`wiring_spec` ->
        `plant.meta` -> legacy `MECH_PORT_EXECUTION_MODES` -> `inspect_batch_port_capabilities`, #558)."""
        ov = getattr(self, "_frozen_port_execution_modes", None)
        if isinstance(ov, Mapping) and len(ov) > 0:
            return dict(ov)
        if hasattr(self, "_batch"):
            meta_pm = self._batch.meta.get("port_execution_modes")
            if isinstance(meta_pm, Mapping) and len(meta_pm) > 0:
                return {str(k): str(v) for k, v in meta_pm.items()}
            wspec = getattr(self._batch, "wiring_spec", None)
            if wspec is not None and len(getattr(wspec, "port_capabilities", ())) > 0:
                caps0 = wspec.port_capabilities[0]
                roles0 = wspec.roles(0, policy_view=False)
                out_w: dict[str, str] = {}
                for j, cap in enumerate(caps0):
                    if cap.active:
                        r_j = roles0[j] if j < len(roles0) else None
                        out_w[str(cap.port_name)] = _port_capability_to_legacy_mode(cap, role=r_j)
                if out_w:
                    return out_w
            for g in (self._batch.mech_groups or ()):
                for q in g.m.plants:
                    q_meta = getattr(q, "meta", None)
                    q_pm = q_meta.get("port_execution_modes") if isinstance(q_meta, Mapping) else None
                    if isinstance(q_pm, Mapping) and len(q_pm) > 0:
                        return {str(k): str(v) for k, v in q_pm.items()}
            if self.plant_name in MECH_PORT_EXECUTION_MODES:
                return dict(MECH_PORT_EXECUTION_MODES[self.plant_name])
            caps_all = inspect_batch_port_capabilities(self._batch)
            if caps_all:
                out_c = {
                    str(cap.port_name): _port_capability_to_legacy_mode(cap)
                    for cap in caps_all[0]
                    if cap.active
                }
                if out_c:
                    return out_c
        mv_names = self._batch.mv_names if hasattr(self, "_batch") else None
        return resolve_mech_port_execution_modes(self.plant_name, mv_names=mv_names)

    def _build_mv_slot_mode_table(self) -> torch.Tensor:
        """Build vectorized `(B, nmv)` int64 table mapping each unit's canonical MV slot `j` to its
        exact physical port execution mode ID in `PORT_EXECUTION_MODES` (`-1` for unused slots, #558).

        Aligns strictly with `wiring_spec` / `g.chan` / `inspect_batch_port_capabilities` so
        per-unit channel shuffling and brand-new plants NEVER misattribute ports.
        """
        sim_dev = self._sim_dev
        n_b = int(self._batch.n)
        nmv = int(self._batch.nmv)
        slot_mode = torch.full((n_b, nmv), -1, device=sim_dev, dtype=torch.long)

        wspec = getattr(self._batch, "wiring_spec", None)
        if wspec is not None and len(getattr(wspec, "port_capabilities", ())) == n_b:
            r_cpu = wspec.role_id.detach().cpu().tolist()
            w_ids = torch.full((n_b, nmv), -1, dtype=torch.long)
            for u_i in range(n_b):
                caps_u = wspec.port_capabilities[u_i]
                for j in range(min(nmv, len(caps_u))):
                    cap = caps_u[j]
                    if cap.active:
                        r_id = int(r_cpu[u_i][j])
                        r_str = HFLASH_ROLE_NAMES[r_id] if 0 <= r_id < len(HFLASH_ROLE_NAMES) else "unknown"
                        m_str = _port_capability_to_legacy_mode(cap, role=r_str)
                        w_ids[u_i, j] = _PORT_MODE_TO_ID.get(m_str, _UNKNOWN_PORT_MODE_ID)
            return w_ids.to(device=sim_dev)

        port_modes = self._shadow_port_execution_modes()
        covered = torch.zeros(n_b, device=sim_dev, dtype=torch.bool)

        meta_upm = self._batch.meta.get("unit_port_execution_modes")
        if isinstance(meta_upm, (list, tuple)) and len(meta_upm) == n_b:
            u_mnames = self._batch.meta.get("unit_mv_names")
            mvm_b = self._batch.c["mvm"].to(device=sim_dev) > 0.5
            meta_ids = torch.full((n_b, nmv), -1, dtype=torch.long)
            for u_i in range(n_b):
                pm_u = meta_upm[u_i]
                if not isinstance(pm_u, Mapping):
                    continue
                names_u = (
                    u_mnames[u_i]
                    if isinstance(u_mnames, (list, tuple)) and len(u_mnames) == n_b and len(u_mnames[u_i]) == nmv
                    else self._batch.mv_names
                )
                for j in range(nmv):
                    nm = str(names_u[j]) if j < len(names_u) else f"mv_{j}"
                    raw_m = pm_u.get(nm, pm_u.get(f"mv_{j}"))
                    if raw_m is not None:
                        meta_ids[u_i, j] = _PORT_MODE_TO_ID.get(str(raw_m), _UNKNOWN_PORT_MODE_ID)
            meta_ids_d = meta_ids.to(device=sim_dev)
            has_meta = (meta_ids_d >= 0) & mvm_b
            if bool(has_meta.any().item()):
                slot_mode = torch.where(has_meta, meta_ids_d, slot_mode)
                covered = covered | has_meta.any(dim=1)

        for g in (self._batch.mech_groups or ()):
            if int(g.idx.numel()) == 0:
                continue
            nw = int(g.chan.shape[1])
            plants = g.m.plants
            w_mode_tab = torch.full((len(plants), nw), -1, dtype=torch.long)
            for p_i, q in enumerate(plants):
                q_pm = getattr(q, "meta", {}).get("port_execution_modes") if isinstance(getattr(q, "meta", None), Mapping) else None
                pm = q_pm if isinstance(q_pm, Mapping) and len(q_pm) > 0 else (MECH_PORT_EXECUTION_MODES.get(q.name) or port_modes)
                for w_i, w in enumerate(q.ws):
                    if w_i < nw and w.get("kind") == "mv":
                        w_role = w.get("port_execution_mode")
                        m_str = str(w_role if w_role is not None else pm.get(str(w["name"]), "unknown"))
                        w_mode_tab[p_i, w_i] = _PORT_MODE_TO_ID.get(m_str, _UNKNOWN_PORT_MODE_ID)
            w_modes = w_mode_tab.to(device=sim_dev)[g.m.pid.to(device=sim_dev, dtype=torch.long)]
            ch_g = g.chan.to(device=sim_dev, dtype=torch.long)
            is_mv_w = (w_modes >= 0) & (ch_g >= 0) & (ch_g < nmv)
            dst = torch.full((int(g.idx.shape[0]), nmv + 1), -1, device=sim_dev, dtype=torch.long)
            ch_safe = torch.where(is_mv_w, ch_g, torch.full_like(ch_g, nmv))
            vals = torch.where(is_mv_w, w_modes, torch.full_like(w_modes, -1))
            dst.scatter_(1, ch_safe, vals)
            idx_d = g.idx.to(device=sim_dev, dtype=torch.long)
            uncov_g = ~covered[idx_d]
            if bool(uncov_g.any().item()):
                slot_mode[idx_d] = torch.where(uncov_g[:, None], dst[:, :nmv], slot_mode[idx_d])
                covered[idx_d] = True

        if not bool(self._batch.mech_groups) or not bool(covered.all().item()):
            mv_names = self._batch.mv_names
            row_ids = [
                _PORT_MODE_TO_ID.get(
                    str(
                        port_modes.get(
                            mv_names[j] if j < len(mv_names) else f"mv_{j}",
                            port_modes.get(f"mv_{j}", "unknown"),
                        )
                    ),
                    _UNKNOWN_PORT_MODE_ID,
                )
                for j in range(nmv)
            ]
            row_modes = torch.tensor(row_ids, device=sim_dev, dtype=torch.long)
            mvm_b = self._batch.c["mvm"].to(device=sim_dev) > 0.5
            fallback = torch.where(
                mvm_b,
                row_modes[None, :].expand(n_b, nmv),
                torch.full((n_b, nmv), -1, device=sim_dev, dtype=torch.long),
            )
            slot_mode = torch.where(covered[:, None], slot_mode, fallback)

        return slot_mode

    def _init_shadow_event_tracking(self) -> None:
        """Initialize vectorized Stage-1 shadow dynamic event trackers on `self._sim_dev` (#558)."""
        sim_dev = self._sim_dev
        n_b = int(self._batch.n)
        W = int(self.w)
        H_plan = int(getattr(self, "plan_steps", self.steps))

        self._sh_pre_dead = self.pre_dead_mask.to(device=sim_dev, dtype=torch.bool).clone()
        z_bool = torch.zeros(n_b, device=sim_dev, dtype=torch.bool)
        z_long = torch.zeros(n_b, device=sim_dev, dtype=torch.long)

        # Per-unit per-MV canonical-slot port execution mode table (aligned with `g.chan`, #558).
        mode_ids = torch.arange(_N_PORT_MODES, device=sim_dev, dtype=torch.long)
        self._sh_mv_slot_mode = self._build_mv_slot_mode_table()  # (B, nmv) int64
        self._sh_slot_is_mode = self._sh_mv_slot_mode[:, None, :] == mode_ids[None, :, None]  # (B, 5, nmv) bool

        sched_meta = self._batch.meta.get("event_schedule")
        has_sched = isinstance(sched_meta, Mapping)

        cap = self._batch.cap
        if cap is not None:
            ca = cap.active.to(device=sim_dev, dtype=torch.bool)
            ck = cap.k0.to(device=sim_dev, dtype=torch.long)
            cd = cap.dur.to(device=sim_dev, dtype=torch.long)
            cap_sched = ca.any(dim=1)
            cap_k0 = torch.where(ca, ck, torch.full_like(ck, HFLASH_BIG)).amin(dim=1)
            cap_end = torch.where(ca, ck + cd, torch.full_like(ck, -1)).amax(dim=1)
            self._sh_cap_mode_sched = (self._sh_slot_is_mode & ca[:, None, :]).any(dim=2)
        else:
            cap_sched = z_bool.clone()
            cap_k0 = torch.full((n_b,), HFLASH_BIG, device=sim_dev, dtype=torch.long)
            cap_end = torch.full((n_b,), -1, device=sim_dev, dtype=torch.long)
            self._sh_cap_mode_sched = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)

        self._sh_cap_mode_triggered = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
        self._sh_cap_mode_alive_during = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
        self._sh_cap_mode_writable = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
        self._sh_cap_mode_infeasible = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)

        if has_sched and isinstance(sched_meta.get("cap_regime"), torch.Tensor) and int(sched_meta["cap_regime"].shape[0]) == n_b:
            cap_reg = sched_meta["cap_regime"].to(device=sim_dev, dtype=torch.int16).clone()
        else:
            cap_reg = torch.full((n_b,), -1, device=sim_dev, dtype=torch.int16)
            if cap is not None:
                c_hist = cap_sched & (cap_end <= W)
                c_str = cap_sched & (cap_k0 < W) & (cap_end > W)
                c_rel = cap_sched & (cap_k0 >= W) & (cap_end < W + H_plan)
                c_sus = cap_sched & (cap_k0 >= W) & (cap_end >= W + H_plan)
                cap_reg = torch.where(c_hist, torch.zeros_like(cap_reg), cap_reg)
                cap_reg = torch.where(c_str, torch.ones_like(cap_reg), cap_reg)
                cap_reg = torch.where(c_rel, torch.full_like(cap_reg, 2), cap_reg)
                cap_reg = torch.where(c_sus, torch.full_like(cap_reg, 3), cap_reg)

        flt = self._batch.faults
        if flt is not None and flt.n_slots > 0:
            fa = flt.active.to(device=sim_dev, dtype=torch.bool)
            fk = flt.k0.to(device=sim_dev, dtype=torch.long)
            fd = flt.dur.to(device=sim_dev, dtype=torch.long)
            flt_sched = fa.any(dim=1)
            flt_k0 = torch.where(fa, fk, torch.full_like(fk, HFLASH_BIG)).amin(dim=1)
            flt_end = torch.where(fa, fk + fd, torch.full_like(fk, -1)).amax(dim=1)
        else:
            flt_sched = z_bool.clone()
            flt_k0 = torch.full((n_b,), HFLASH_BIG, device=sim_dev, dtype=torch.long)
            flt_end = torch.full((n_b,), -1, device=sim_dev, dtype=torch.long)

        if has_sched and isinstance(sched_meta.get("fault_regime"), torch.Tensor) and int(sched_meta["fault_regime"].shape[0]) == n_b:
            flt_reg = sched_meta["fault_regime"].to(device=sim_dev, dtype=torch.int16).clone()
        else:
            flt_reg = torch.full((n_b,), -1, device=sim_dev, dtype=torch.int16)
            if flt is not None and flt.n_slots > 0:
                f_hist = flt_sched & (flt_end <= W)
                f_str = flt_sched & (flt_k0 < W) & (flt_end > W)
                f_rel = flt_sched & (flt_k0 >= W) & (flt_end < W + H_plan)
                f_sus = flt_sched & (flt_k0 >= W) & (flt_end >= W + H_plan)
                flt_reg = torch.where(f_hist, torch.zeros_like(flt_reg), flt_reg)
                flt_reg = torch.where(f_str, torch.ones_like(flt_reg), flt_reg)
                flt_reg = torch.where(f_rel, torch.full_like(flt_reg, 2), flt_reg)
                flt_reg = torch.where(f_sus, torch.full_like(flt_reg, 3), flt_reg)

        self._sh_cap_sched = cap_sched
        self._sh_cap_regime = cap_reg
        self._sh_cap_k0 = cap_k0
        self._sh_cap_end = cap_end
        self._sh_flt_sched = flt_sched
        self._sh_flt_regime = flt_reg
        self._sh_flt_k0 = flt_k0
        self._sh_flt_end = flt_end

        self._sh_ever_live_step = z_bool.clone()
        self._sh_ever_writable = z_bool.clone()
        self._sh_ever_infeasible = z_bool.clone()
        self._sh_ever_proc_trip = z_bool.clone()
        self._sh_ever_num_fail = z_bool.clone()

        self._sh_cap_triggered = z_bool.clone()
        self._sh_cap_alive_during = z_bool.clone()
        self._sh_cap_writable = z_bool.clone()
        self._sh_cap_infeasible = z_bool.clone()
        self._sh_cap_ever_viol = z_bool.clone()
        self._sh_cap_first_viol_tick = torch.full((n_b,), HFLASH_BIG, device=sim_dev, dtype=torch.long)
        self._sh_cap_obs_release = z_bool.clone()
        # Legacy mean-norm-err <= 1.5 streak (explicitly separated as `mean_err_8tick_fall`).
        self._sh_cap_rec_streak = z_long.clone()
        self._sh_cap_rec_max_streak = z_long.clone()
        # Strict original-task compliance, reachable-ref, hard-bound streaks & chronological post-violation recovery (#558).
        self._sh_cap_rec_task_streak = z_long.clone()
        self._sh_cap_rec_task_max_streak = z_long.clone()
        self._sh_cap_post_viol_task_streak = z_long.clone()
        self._sh_cap_post_viol_task_max_streak = z_long.clone()
        self._sh_cap_post_viol_recovered = z_bool.clone()
        self._sh_cap_rec_reach_streak = z_long.clone()
        self._sh_cap_rec_reach_max_streak = z_long.clone()
        self._sh_cap_rec_hb_streak = z_long.clone()
        self._sh_cap_rec_hb_max_streak = z_long.clone()
        self._sh_cap_relapsed = z_bool.clone()
        self._sh_cap_held_at_horizon_end = z_bool.clone()

        if flt is not None and flt.n_slots > 0:
            self._sh_flt_slot_sched = flt.active.to(device=sim_dev, dtype=torch.bool).clone()
            self._sh_flt_slot_triggered = torch.zeros_like(self._sh_flt_slot_sched)
            mv_m = flt.mv_mask.to(device=sim_dev, dtype=torch.bool)
            flt_slot_mode = (mv_m[:, :, None, :] & self._sh_slot_is_mode[:, None, :, :]).any(dim=3)
            slot_has_mv = mv_m.any(dim=2)
            unmapped_mv = self._sh_flt_slot_sched & slot_has_mv & (~flt_slot_mode.any(dim=2))
            flt_slot_mode = flt_slot_mode.clone()
            flt_slot_mode[:, :, _UNKNOWN_PORT_MODE_ID] = flt_slot_mode[:, :, _UNKNOWN_PORT_MODE_ID] | unmapped_mv
            self._sh_flt_slot_mode = flt_slot_mode  # (B, F, 5) bool
            self._sh_flt_slot_cv_only = self._sh_flt_slot_sched & (~slot_has_mv)  # (B, F) bool
        else:
            self._sh_flt_slot_sched = torch.zeros((n_b, 0), device=sim_dev, dtype=torch.bool)
            self._sh_flt_slot_triggered = torch.zeros((n_b, 0), device=sim_dev, dtype=torch.bool)
            self._sh_flt_slot_mode = torch.zeros((n_b, 0, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
            self._sh_flt_slot_cv_only = torch.zeros((n_b, 0), device=sim_dev, dtype=torch.bool)

        self._sh_flt_mode_alive_during = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
        self._sh_flt_mode_writable = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
        self._sh_flt_mode_infeasible = torch.zeros((n_b, _N_PORT_MODES), device=sim_dev, dtype=torch.bool)
        self._sh_flt_cv_only_alive_during = z_bool.clone()
        self._sh_flt_cv_only_writable = z_bool.clone()
        self._sh_flt_cv_only_infeasible = z_bool.clone()

        self._sh_flt_triggered = z_bool.clone()
        self._sh_flt_alive_during = z_bool.clone()
        self._sh_flt_writable = z_bool.clone()
        self._sh_flt_infeasible = z_bool.clone()
        self._sh_flt_ever_viol = z_bool.clone()
        self._sh_flt_first_viol_tick = torch.full((n_b,), HFLASH_BIG, device=sim_dev, dtype=torch.long)
        self._sh_flt_obs_release = z_bool.clone()
        self._sh_flt_rec_streak = z_long.clone()
        self._sh_flt_rec_max_streak = z_long.clone()
        self._sh_flt_rec_task_streak = z_long.clone()
        self._sh_flt_rec_task_max_streak = z_long.clone()
        self._sh_flt_post_viol_task_streak = z_long.clone()
        self._sh_flt_post_viol_task_max_streak = z_long.clone()
        self._sh_flt_post_viol_recovered = z_bool.clone()
        self._sh_flt_rec_reach_streak = z_long.clone()
        self._sh_flt_rec_reach_max_streak = z_long.clone()
        self._sh_flt_rec_hb_streak = z_long.clone()
        self._sh_flt_rec_hb_max_streak = z_long.clone()
        self._sh_flt_relapsed = z_bool.clone()
        self._sh_flt_held_at_horizon_end = z_bool.clone()

    @torch.no_grad()
    def _update_shadow_event_tracking(
        self,
        *,
        k: int,
        task_cur: Mapping[str, torch.Tensor],
        new_st: SimState,
        out: Any,
        trk_mask: torch.Tensor,
        zon_mask: torch.Tensor,
        n_ctrl: torch.Tensor,
        mob_sim: torch.Tensor,
        dead_sim: torch.Tensor,
        dead_next: torch.Tensor,
        new_proc_trip: torch.Tensor,
        new_num_fail: torch.Tensor,
        spec_all_ok: torch.Tensor,
        reach_all_ok: torch.Tensor,
        any_viol: torch.Tensor,
    ) -> None:
        """Pure vectorized on-device update of Stage-1 shadow dynamic event counters (ZERO GPU sync)."""
        alive_pre = ~dead_sim
        alive_post = ~dead_next
        has_writable = (mob_sim > 0.5).any(dim=1)
        W = int(self.w)

        cap = self._batch.cap
        if cap is not None:
            cap_on_ch = cap.active_at(k)
            cap_on_u = cap_on_ch.any(dim=1)
            nar = cap_on_ch & cap.narrow_lim[:, None]
            _, _, lim_conf_ch = command_bounds(task_cur["ulo"], task_cur["uhi"], cap, nar, nar)
            lim_conf_now = (lim_conf_ch & nar).any(dim=1)
        else:
            cap_on_ch = None
            cap_on_u = None
            lim_conf_now = torch.zeros_like(alive_pre)

        infeas_now = lim_conf_now | (~has_writable)
        self._sh_ever_live_step = self._sh_ever_live_step | alive_pre
        self._sh_ever_writable = self._sh_ever_writable | (alive_pre & has_writable)
        self._sh_ever_infeasible = self._sh_ever_infeasible | (alive_pre & infeas_now)
        self._sh_ever_proc_trip = self._sh_ever_proc_trip | new_proc_trip
        self._sh_ever_num_fail = self._sh_ever_num_fail | new_num_fail

        ctrl_mask = (trk_mask + zon_mask).clamp(0.0, 1.0)
        mean_norm_err = (
            (out.erc.abs().to(torch.float32) * trk_mask + out.viol.abs().to(torch.float32) * ctrl_mask).sum(dim=1)
            / n_ctrl
        )
        legacy_mean_err_ok_now = alive_post & (
            torch.nan_to_num(mean_norm_err, nan=1e9, posinf=1e9, neginf=1e9) <= SHADOW_RECOVERY_ERR_THRESH
        )
        # Strict original-task compliance (zero CV band/zone violation & zero hard violation while alive),
        # reachable-ref compliance (~out.outside across active CVs), and hard-bound compliance (~last_any_viol).
        task_in_spec_now = alive_post & spec_all_ok & (~any_viol)
        reach_ok_now = alive_post & reach_all_ok
        hard_bound_ok_now = alive_post & (~any_viol)
        viol_or_oos_now = (~task_in_spec_now) | any_viol

        if cap is not None and cap_on_ch is not None and cap_on_u is not None:
            mv_sat_t = new_st.mv_sat if new_st.mv_sat is not None else torch.zeros_like(new_st.u)
            c_hi = cap.cap_hi.to(dtype=new_st.u.dtype)
            c_lo = cap.cap_lo.to(dtype=new_st.u.dtype)
            clamped_ch = cap_on_ch & (
                (mv_sat_t.abs() > 0.5)
                | ((new_st.ua >= c_hi - 1e-4) & (c_hi < 0.999))
                | ((new_st.ua <= c_lo + 1e-4) & (c_lo > 0.001))
                | ((new_st.u >= c_hi - 1e-4) & (c_hi < 0.999))
                | ((new_st.u <= c_lo + 1e-4) & (c_lo > 0.001))
            )
            self._sh_cap_triggered = self._sh_cap_triggered | (clamped_ch.any(dim=1) & alive_pre)
            self._sh_cap_alive_during = self._sh_cap_alive_during | (cap_on_u & alive_pre)
            self._sh_cap_writable = self._sh_cap_writable | (cap_on_u & alive_pre & has_writable)
            self._sh_cap_infeasible = self._sh_cap_infeasible | (cap_on_u & alive_pre & infeas_now)
            cap_on_mode = (self._sh_slot_is_mode & cap_on_ch[:, None, :]).any(dim=2)
            clamped_mode = (self._sh_slot_is_mode & clamped_ch[:, None, :]).any(dim=2)
            self._sh_cap_mode_triggered = self._sh_cap_mode_triggered | (clamped_mode & alive_pre[:, None])
            self._sh_cap_mode_alive_during = self._sh_cap_mode_alive_during | (cap_on_mode & alive_pre[:, None])
            self._sh_cap_mode_writable = self._sh_cap_mode_writable | (cap_on_mode & (alive_pre & has_writable)[:, None])
            self._sh_cap_mode_infeasible = self._sh_cap_mode_infeasible | (cap_on_mode & (alive_pre & infeas_now)[:, None])

            dur_or_after_c = self._sh_cap_sched & (~self._sh_pre_dead) & (k >= self._sh_cap_k0) & alive_pre
            had_viol_before_c = self._sh_cap_ever_viol
            new_viol_c = dur_or_after_c & viol_or_oos_now
            self._sh_cap_first_viol_tick = torch.where(
                new_viol_c & (self._sh_cap_first_viol_tick >= HFLASH_BIG),
                torch.full_like(self._sh_cap_first_viol_tick, int(k)),
                self._sh_cap_first_viol_tick,
            )
            self._sh_cap_ever_viol = had_viol_before_c | new_viol_c

            cap_rel_tick = self._sh_cap_sched & (~self._sh_pre_dead) & (self._sh_cap_end > W) & (k == self._sh_cap_end)
            self._sh_cap_obs_release = self._sh_cap_obs_release | (cap_rel_tick & alive_post)
            post_rel_c = self._sh_cap_obs_release & (k >= self._sh_cap_end)
            post_rel_after_viol_c = post_rel_c & had_viol_before_c

            # Check post-recovery relapse strictly AFTER chronological post-violation recovery (#558).
            was_post_viol_rec_c = self._sh_cap_post_viol_recovered
            self._sh_cap_relapsed = self._sh_cap_relapsed | (post_rel_c & was_post_viol_rec_c & viol_or_oos_now)
            self._sh_cap_held_at_horizon_end = task_in_spec_now

            z_like = torch.zeros_like(self._sh_cap_rec_streak)
            self._sh_cap_rec_streak = torch.where(
                post_rel_c,
                torch.where(post_rel_c & legacy_mean_err_ok_now, self._sh_cap_rec_streak + 1, z_like),
                self._sh_cap_rec_streak,
            )
            self._sh_cap_rec_max_streak = torch.maximum(self._sh_cap_rec_max_streak, self._sh_cap_rec_streak)

            self._sh_cap_rec_task_streak = torch.where(
                post_rel_c,
                torch.where(post_rel_c & task_in_spec_now, self._sh_cap_rec_task_streak + 1, z_like),
                self._sh_cap_rec_task_streak,
            )
            self._sh_cap_rec_task_max_streak = torch.maximum(self._sh_cap_rec_task_max_streak, self._sh_cap_rec_task_streak)

            # Strictly chronological post-violation recovery streak: ONLY increments after BOTH release
            # AND an earlier violation (`first_viol_tick < k`), so pre-violation good ticks NEVER count!
            self._sh_cap_post_viol_task_streak = torch.where(
                post_rel_after_viol_c,
                torch.where(post_rel_after_viol_c & task_in_spec_now, self._sh_cap_post_viol_task_streak + 1, z_like),
                z_like,
            )
            self._sh_cap_post_viol_task_max_streak = torch.maximum(
                self._sh_cap_post_viol_task_max_streak, self._sh_cap_post_viol_task_streak
            )
            self._sh_cap_post_viol_recovered = self._sh_cap_post_viol_recovered | (
                self._sh_cap_post_viol_task_max_streak >= SHADOW_RECOVERY_STREAK_MIN
            )

            self._sh_cap_rec_reach_streak = torch.where(
                post_rel_c,
                torch.where(post_rel_c & reach_ok_now, self._sh_cap_rec_reach_streak + 1, z_like),
                self._sh_cap_rec_reach_streak,
            )
            self._sh_cap_rec_reach_max_streak = torch.maximum(self._sh_cap_rec_reach_max_streak, self._sh_cap_rec_reach_streak)

            self._sh_cap_rec_hb_streak = torch.where(
                post_rel_c,
                torch.where(post_rel_c & hard_bound_ok_now, self._sh_cap_rec_hb_streak + 1, z_like),
                self._sh_cap_rec_hb_streak,
            )
            self._sh_cap_rec_hb_max_streak = torch.maximum(self._sh_cap_rec_hb_max_streak, self._sh_cap_rec_hb_streak)

        flt = self._batch.faults
        if flt is not None and flt.n_slots > 0:
            flt_on_slot = flt.active & (k >= flt.k0) & (k < flt.k0 + flt.dur)
            flt_on_u = flt_on_slot.any(dim=1)
            self._sh_flt_slot_triggered = self._sh_flt_slot_triggered | (flt_on_slot & alive_pre[:, None])
            self._sh_flt_triggered = self._sh_flt_triggered | (flt_on_u & alive_pre)
            self._sh_flt_alive_during = self._sh_flt_alive_during | (flt_on_u & alive_pre)
            self._sh_flt_writable = self._sh_flt_writable | (flt_on_u & alive_pre & has_writable)
            self._sh_flt_infeasible = self._sh_flt_infeasible | (flt_on_u & alive_pre & infeas_now)
            flt_on_mode = (flt_on_slot[:, :, None] & self._sh_flt_slot_mode).any(dim=1)
            self._sh_flt_mode_alive_during = self._sh_flt_mode_alive_during | (flt_on_mode & alive_pre[:, None])
            self._sh_flt_mode_writable = self._sh_flt_mode_writable | (flt_on_mode & (alive_pre & has_writable)[:, None])
            self._sh_flt_mode_infeasible = self._sh_flt_mode_infeasible | (flt_on_mode & (alive_pre & infeas_now)[:, None])
            flt_on_cv_only = (flt_on_slot & self._sh_flt_slot_cv_only).any(dim=1)
            self._sh_flt_cv_only_alive_during = self._sh_flt_cv_only_alive_during | (flt_on_cv_only & alive_pre)
            self._sh_flt_cv_only_writable = self._sh_flt_cv_only_writable | (flt_on_cv_only & alive_pre & has_writable)
            self._sh_flt_cv_only_infeasible = self._sh_flt_cv_only_infeasible | (flt_on_cv_only & alive_pre & infeas_now)

            dur_or_after_f = self._sh_flt_sched & (~self._sh_pre_dead) & (k >= self._sh_flt_k0) & alive_pre
            had_viol_before_f = self._sh_flt_ever_viol
            new_viol_f = dur_or_after_f & viol_or_oos_now
            self._sh_flt_first_viol_tick = torch.where(
                new_viol_f & (self._sh_flt_first_viol_tick >= HFLASH_BIG),
                torch.full_like(self._sh_flt_first_viol_tick, int(k)),
                self._sh_flt_first_viol_tick,
            )
            self._sh_flt_ever_viol = had_viol_before_f | new_viol_f

            flt_rel_tick = self._sh_flt_sched & (~self._sh_pre_dead) & (self._sh_flt_end > W) & (k == self._sh_flt_end)
            self._sh_flt_obs_release = self._sh_flt_obs_release | (flt_rel_tick & alive_post)
            post_rel_f = self._sh_flt_obs_release & (k >= self._sh_flt_end)
            post_rel_after_viol_f = post_rel_f & had_viol_before_f

            was_post_viol_rec_f = self._sh_flt_post_viol_recovered
            self._sh_flt_relapsed = self._sh_flt_relapsed | (post_rel_f & was_post_viol_rec_f & viol_or_oos_now)
            self._sh_flt_held_at_horizon_end = task_in_spec_now

            z_like_f = torch.zeros_like(self._sh_flt_rec_streak)
            self._sh_flt_rec_streak = torch.where(
                post_rel_f,
                torch.where(post_rel_f & legacy_mean_err_ok_now, self._sh_flt_rec_streak + 1, z_like_f),
                self._sh_flt_rec_streak,
            )
            self._sh_flt_rec_max_streak = torch.maximum(self._sh_flt_rec_max_streak, self._sh_flt_rec_streak)

            self._sh_flt_rec_task_streak = torch.where(
                post_rel_f,
                torch.where(post_rel_f & task_in_spec_now, self._sh_flt_rec_task_streak + 1, z_like_f),
                self._sh_flt_rec_task_streak,
            )
            self._sh_flt_rec_task_max_streak = torch.maximum(self._sh_flt_rec_task_max_streak, self._sh_flt_rec_task_streak)

            self._sh_flt_post_viol_task_streak = torch.where(
                post_rel_after_viol_f,
                torch.where(post_rel_after_viol_f & task_in_spec_now, self._sh_flt_post_viol_task_streak + 1, z_like_f),
                z_like_f,
            )
            self._sh_flt_post_viol_task_max_streak = torch.maximum(
                self._sh_flt_post_viol_task_max_streak, self._sh_flt_post_viol_task_streak
            )
            self._sh_flt_post_viol_recovered = self._sh_flt_post_viol_recovered | (
                self._sh_flt_post_viol_task_max_streak >= SHADOW_RECOVERY_STREAK_MIN
            )

            self._sh_flt_rec_reach_streak = torch.where(
                post_rel_f,
                torch.where(post_rel_f & reach_ok_now, self._sh_flt_rec_reach_streak + 1, z_like_f),
                self._sh_flt_rec_reach_streak,
            )
            self._sh_flt_rec_reach_max_streak = torch.maximum(self._sh_flt_rec_reach_max_streak, self._sh_flt_rec_reach_streak)

            self._sh_flt_rec_hb_streak = torch.where(
                post_rel_f,
                torch.where(post_rel_f & hard_bound_ok_now, self._sh_flt_rec_hb_streak + 1, z_like_f),
                self._sh_flt_rec_hb_streak,
            )
            self._sh_flt_rec_hb_max_streak = torch.maximum(self._sh_flt_rec_hb_max_streak, self._sh_flt_rec_hb_streak)

    @torch.no_grad()
    def shadow_event_coverage(
        self,
        *,
        updated_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Reduce vectorized Stage-1 shadow dynamic event coverage ONCE at episode end (#558).

        Never fabricates `0` for structurally unavailable or unobserved sub-signals — marks
        them explicitly as `"unknown"` instead.
        """
        n_traj = int(self.b) * int(self.groups)
        W = int(self.w)
        t_ran = int(self.time)
        h_eval = t_ran if t_ran > 0 else int(self.steps)
        end_tick = W + h_eval
        fidelity = self._shadow_execution_fidelity()
        solver_fidelity = self._shadow_plant_solver_fidelity()
        port_modes = self._shadow_port_execution_modes()
        port_mode_counts = summarize_port_execution_modes(port_modes)

        upd_cpu: Optional[torch.Tensor] = None
        if updated_mask is not None:
            u_t = updated_mask.detach().cpu() if isinstance(updated_mask, torch.Tensor) else torch.as_tensor(updated_mask)
            u_t = u_t.reshape(-1).bool()
            if int(u_t.numel()) != n_traj:
                raise ValueError(f"updated_mask must have {n_traj} elements, got {int(u_t.numel())}")
            upd_cpu = u_t

        pre_dead = self._sh_pre_dead.detach().cpu().bool()
        alive_handover_all = ~pre_dead
        dead_final = self.dead.detach().cpu().bool()
        dt_cpu = self.dt.detach().cpu().to(torch.float64).reshape(-1)
        ever_live = self._sh_ever_live_step.detach().cpu().bool()
        ever_writ = self._sh_ever_writable.detach().cpu().bool()
        ever_infeas = self._sh_ever_infeasible.detach().cpu().bool()
        ever_trip = self._sh_ever_proc_trip.detach().cpu().bool()
        ever_nfail = self._sh_ever_num_fail.detach().cpu().bool()

        def _cnt(mask: torch.Tensor) -> int:
            return int(mask.sum().item())

        def _phase_dict(reg_cpu: torch.Tensor) -> dict[str, int]:
            return {
                nm: int((reg_cpu == idx).sum().item())
                for idx, nm in enumerate(HFLASH_EVENT_REGIME_NAMES)
            }

        def _build_episodic_group(
            *,
            sched: torch.Tensor,
            reg: torch.Tensor,
            overlap: torch.Tensor,
            ev_end: torch.Tensor,
            trig: torch.Tensor,
            alive_during: torch.Tensor,
            writ: torch.Tensor,
            infeas: torch.Tensor,
            ever_viol: torch.Tensor,
            obs_rel: torch.Tensor,
            max_streak_task: torch.Tensor,
            max_streak_post_viol: torch.Tensor,
            post_viol_recovered: torch.Tensor,
            held_at_horizon_end: torch.Tensor,
            max_streak_reach: torch.Tensor,
            max_streak_hb: torch.Tensor,
            max_streak_legacy: torch.Tensor,
            relapsed: torch.Tensor,
            slot_sched: Optional[torch.Tensor] = None,
            slot_triggered: Optional[torch.Tensor] = None,
        ) -> dict[str, Any]:
            gen_n = _cnt(sched)
            ha = sched & alive_handover_all
            ov = ha & overlap
            has_slots = slot_sched is not None and slot_triggered is not None
            n_slots_sched: Any = int(slot_sched.sum().item()) if has_slots else "unknown"
            if gen_n == 0:
                fb_zero = dict(terminated_trip=0, infeasible=0, numerical_fail=0, short_window_unobserved=0)
                ob_zero = {k: 0 for k in SHADOW_OUTCOME_CLASSES}
                res_z: dict[str, Any] = dict(
                    execution_fidelity=fidelity,
                    plant_solver_fidelity=solver_fidelity,
                    port_execution_modes=dict(port_modes),
                    port_execution_mode_counts=dict(port_mode_counts),
                    generated=0,
                    handover_alive=0,
                    time_overlap=0,
                    triggered=0,
                    writable=0,
                    entered_update=(0 if upd_cpu is not None else "unknown"),
                    entered_update_during_event=(0 if upd_cpu is not None else "unknown"),
                    observed_release=0,
                    sustained_recovery=0,
                    task_in_spec_recovery=0,
                    reachable_ref_recovery=0,
                    hard_bound_recovery=0,
                    mean_err_8tick_fall=0,
                    legacy_mean_err_definition=SHADOW_LEGACY_MEAN_ERR_DEFINITION,
                    sustained_recovery_s_sum=0.0,
                    sustained_recovery_s_count=0,
                    sustained_recovery_s_mean=None,
                    relapse_count=0,
                    held_at_horizon_end=0,
                    terminated_trip=0,
                    infeasible=0,
                    numerical_fail=0,
                    short_window_unobserved=0,
                    failure_breakdown=fb_zero,
                    outcome_breakdown=ob_zero,
                    phase_counts=_phase_dict(reg),
                )
                if has_slots:
                    res_z["fault_slots_scheduled"] = 0
                    res_z["fault_slots_triggered"] = 0
                return res_z
            if t_ran <= 0:
                fb_unk = dict(
                    terminated_trip="unknown",
                    infeasible="unknown",
                    numerical_fail="unknown",
                    short_window_unobserved="unknown",
                )
                res_u: dict[str, Any] = dict(
                    execution_fidelity=fidelity,
                    plant_solver_fidelity=solver_fidelity,
                    port_execution_modes=dict(port_modes),
                    port_execution_mode_counts=dict(port_mode_counts),
                    generated=gen_n,
                    handover_alive=_cnt(ha),
                    time_overlap=_cnt(ov),
                    triggered="unknown",
                    writable="unknown",
                    entered_update="unknown",
                    entered_update_during_event="unknown",
                    observed_release="unknown",
                    sustained_recovery="unknown",
                    task_in_spec_recovery="unknown",
                    reachable_ref_recovery="unknown",
                    hard_bound_recovery="unknown",
                    mean_err_8tick_fall="unknown",
                    legacy_mean_err_definition=SHADOW_LEGACY_MEAN_ERR_DEFINITION,
                    sustained_recovery_s_sum="unknown",
                    sustained_recovery_s_count="unknown",
                    sustained_recovery_s_mean="unknown",
                    relapse_count="unknown",
                    held_at_horizon_end="unknown",
                    terminated_trip="unknown",
                    infeasible="unknown",
                    numerical_fail="unknown",
                    short_window_unobserved="unknown",
                    failure_breakdown=fb_unk,
                    outcome_breakdown="unknown",
                    phase_counts=_phase_dict(reg),
                )
                if has_slots:
                    res_u["fault_slots_scheduled"] = n_slots_sched
                    res_u["fault_slots_triggered"] = "unknown"
                return res_u

            trip_m = ov & ever_trip
            nfail_m = ov & ever_nfail
            infeas_m = ov & infeas
            obs_rel_m = ov & obs_rel
            rem_ticks = end_tick - ev_end

            # Mutually exclusive 6-way partition of `ov` (sum strictly equals `time_overlap`):
            # Priority: terminated_trip > infeasible > short_window_unobserved > {held_throughout, recovered_after_violation, unrecovered}.
            # Enforces strict chronological order (`first_viol_tick` -> subsequent >=8-tick in-spec streak)
            # so pre-violation good ticks can NEVER be misclassified as `recovered_after_violation` (#558)!
            cls_trip = ov & (ever_trip | ever_nfail | dead_final)
            cls_infeas = ov & (~cls_trip) & infeas
            cls_short = ov & (~cls_trip) & (~cls_infeas) & (
                (ev_end >= end_tick) | (rem_ticks < SHADOW_RECOVERY_STREAK_MIN) | (~obs_rel)
            )
            rem_obs = ov & (~cls_trip) & (~cls_infeas) & (~cls_short)
            cls_held = rem_obs & (~ever_viol)
            cls_rec_after = rem_obs & ever_viol & post_viol_recovered
            cls_unrec = rem_obs & ever_viol & (~post_viol_recovered)

            # Strict post-release recovery gates (NEVER conflates short_window_unobserved, tripped/failed,
            # or unrecovered late-violating units whose good ticks occurred only BEFORE violating):
            rec_gate = (
                obs_rel_m
                & (~cls_trip)
                & (~cls_short)
                & (rem_ticks >= SHADOW_RECOVERY_STREAK_MIN)
            )
            chron_task_ok = torch.where(
                ever_viol,
                post_viol_recovered,
                max_streak_task >= SHADOW_RECOVERY_STREAK_MIN,
            )
            eff_streak_task = torch.where(ever_viol, max_streak_post_viol, max_streak_task)
            task_rec_m = rec_gate & chron_task_ok
            reach_rec_m = rec_gate & (max_streak_reach >= SHADOW_RECOVERY_STREAK_MIN)
            hb_rec_m = rec_gate & (max_streak_hb >= SHADOW_RECOVERY_STREAK_MIN)
            legacy_rec_m = rec_gate & (max_streak_legacy >= SHADOW_RECOVERY_STREAK_MIN)
            relapse_m = obs_rel_m & relapsed
            held_end_m = ov & (~cls_trip) & held_at_horizon_end

            rec_s_cnt = _cnt(task_rec_m)
            rec_s_sum = (
                float((eff_streak_task[task_rec_m].to(torch.float64) * dt_cpu[task_rec_m]).sum().item())
                if rec_s_cnt > 0
                else 0.0
            )
            rec_s_mean: Optional[float] = round(rec_s_sum / float(rec_s_cnt), 6) if rec_s_cnt > 0 else None

            ent_upd: Any = _cnt(ov & ever_live & upd_cpu) if upd_cpu is not None else "unknown"
            ent_upd_during: Any = (
                _cnt(ov & alive_during & writ & upd_cpu) if upd_cpu is not None else "unknown"
            )
            t_trip = _cnt(trip_m)
            t_inf = _cnt(infeas_m)
            t_nfail = _cnt(nfail_m)
            t_short = _cnt(cls_short)
            ob_dict = dict(
                held_throughout=_cnt(cls_held),
                recovered_after_violation=_cnt(cls_rec_after),
                unrecovered=_cnt(cls_unrec),
                short_window_unobserved=t_short,
                infeasible=_cnt(cls_infeas),
                terminated_trip=_cnt(cls_trip),
            )
            res_ok: dict[str, Any] = dict(
                execution_fidelity=fidelity,
                plant_solver_fidelity=solver_fidelity,
                port_execution_modes=dict(port_modes),
                port_execution_mode_counts=dict(port_mode_counts),
                generated=gen_n,
                handover_alive=_cnt(ha),
                time_overlap=_cnt(ov),
                triggered=_cnt(ov & trig),
                writable=_cnt(ov & writ),
                entered_update=ent_upd,
                entered_update_during_event=ent_upd_during,
                observed_release=_cnt(obs_rel_m),
                sustained_recovery=rec_s_cnt,
                task_in_spec_recovery=rec_s_cnt,
                reachable_ref_recovery=_cnt(reach_rec_m),
                hard_bound_recovery=_cnt(hb_rec_m),
                mean_err_8tick_fall=_cnt(legacy_rec_m),
                legacy_mean_err_definition=SHADOW_LEGACY_MEAN_ERR_DEFINITION,
                sustained_recovery_s_sum=round(rec_s_sum, 6),
                sustained_recovery_s_count=rec_s_cnt,
                sustained_recovery_s_mean=rec_s_mean,
                relapse_count=_cnt(relapse_m),
                held_at_horizon_end=_cnt(held_end_m),
                terminated_trip=t_trip,
                infeasible=t_inf,
                numerical_fail=t_nfail,
                short_window_unobserved=t_short,
                failure_breakdown=dict(
                    terminated_trip=t_trip,
                    infeasible=t_inf,
                    numerical_fail=t_nfail,
                    short_window_unobserved=t_short,
                ),
                outcome_breakdown=ob_dict,
                phase_counts=_phase_dict(reg),
            )
            if has_slots:
                assert slot_triggered is not None
                res_ok["fault_slots_scheduled"] = n_slots_sched
                res_ok["fault_slots_triggered"] = int((slot_triggered & ov[:, None]).sum().item())
            return res_ok

        def _build_regime_group(member_mask: torch.Tensor) -> dict[str, Any]:
            gen_n = _cnt(member_mask)
            ha = member_mask & alive_handover_all
            if gen_n == 0:
                fb_z: dict[str, Any] = dict(
                    terminated_trip=0,
                    infeasible=0,
                    numerical_fail=0,
                    short_window_unobserved="unknown",
                )
                return dict(
                    execution_fidelity=fidelity,
                    plant_solver_fidelity=solver_fidelity,
                    port_execution_modes=dict(port_modes),
                    port_execution_mode_counts=dict(port_mode_counts),
                    generated=0,
                    handover_alive=0,
                    time_overlap=0,
                    triggered=0,
                    writable=0,
                    entered_update=(0 if upd_cpu is not None else "unknown"),
                    entered_update_during_event=(0 if upd_cpu is not None else "unknown"),
                    observed_release="unknown",
                    sustained_recovery="unknown",
                    task_in_spec_recovery="unknown",
                    reachable_ref_recovery="unknown",
                    hard_bound_recovery="unknown",
                    mean_err_8tick_fall="unknown",
                    sustained_recovery_s_sum="unknown",
                    sustained_recovery_s_count="unknown",
                    sustained_recovery_s_mean="unknown",
                    relapse_count="unknown",
                    held_at_horizon_end="unknown",
                    terminated_trip=0,
                    infeasible=0,
                    numerical_fail=0,
                    short_window_unobserved="unknown",
                    failure_breakdown=fb_z,
                    outcome_breakdown="unknown",
                    phase_counts="unknown",
                )
            if t_ran <= 0:
                fb_u: dict[str, Any] = dict(
                    terminated_trip="unknown",
                    infeasible="unknown",
                    numerical_fail="unknown",
                    short_window_unobserved="unknown",
                )
                return dict(
                    execution_fidelity=fidelity,
                    plant_solver_fidelity=solver_fidelity,
                    port_execution_modes=dict(port_modes),
                    port_execution_mode_counts=dict(port_mode_counts),
                    generated=gen_n,
                    handover_alive=_cnt(ha),
                    time_overlap=_cnt(ha),
                    triggered="unknown",
                    writable="unknown",
                    entered_update="unknown",
                    entered_update_during_event="unknown",
                    observed_release="unknown",
                    sustained_recovery="unknown",
                    task_in_spec_recovery="unknown",
                    reachable_ref_recovery="unknown",
                    hard_bound_recovery="unknown",
                    mean_err_8tick_fall="unknown",
                    sustained_recovery_s_sum="unknown",
                    sustained_recovery_s_count="unknown",
                    sustained_recovery_s_mean="unknown",
                    relapse_count="unknown",
                    held_at_horizon_end="unknown",
                    terminated_trip="unknown",
                    infeasible="unknown",
                    numerical_fail="unknown",
                    short_window_unobserved="unknown",
                    failure_breakdown=fb_u,
                    outcome_breakdown="unknown",
                    phase_counts="unknown",
                )
            t_trip = _cnt(ha & ever_trip)
            t_inf = _cnt(ha & ever_infeas)
            t_nfail = _cnt(ha & ever_nfail)
            ent_upd: Any = _cnt(ha & ever_live & upd_cpu) if upd_cpu is not None else "unknown"
            ent_upd_during: Any = (
                _cnt(ha & ever_live & ever_writ & upd_cpu) if upd_cpu is not None else "unknown"
            )
            return dict(
                execution_fidelity=fidelity,
                plant_solver_fidelity=solver_fidelity,
                port_execution_modes=dict(port_modes),
                port_execution_mode_counts=dict(port_mode_counts),
                generated=gen_n,
                handover_alive=_cnt(ha),
                time_overlap=_cnt(ha),
                triggered=_cnt(ha & ever_live),
                writable=_cnt(ha & ever_writ),
                entered_update=ent_upd,
                entered_update_during_event=ent_upd_during,
                observed_release="unknown",
                sustained_recovery="unknown",
                task_in_spec_recovery="unknown",
                reachable_ref_recovery="unknown",
                hard_bound_recovery="unknown",
                mean_err_8tick_fall="unknown",
                sustained_recovery_s_sum="unknown",
                sustained_recovery_s_count="unknown",
                sustained_recovery_s_mean="unknown",
                relapse_count="unknown",
                held_at_horizon_end="unknown",
                terminated_trip=t_trip,
                infeasible=t_inf,
                numerical_fail=t_nfail,
                short_window_unobserved="unknown",
                failure_breakdown=dict(
                    terminated_trip=t_trip,
                    infeasible=t_inf,
                    numerical_fail=t_nfail,
                    short_window_unobserved="unknown",
                ),
                outcome_breakdown="unknown",
                phase_counts="unknown",
            )

        def _build_plant_background_port_modes(grp: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            """Explicitly labeled plant-presence background statistics (old unit-level broadcast by plant port mode)."""
            base_copy = {
                k: v
                for k, v in grp.items()
                if k not in ("affected_by_port_execution_mode", "plant_background_by_port_execution_mode")
            }
            bg_keys = sorted(port_mode_counts.keys()) if port_mode_counts else ["unknown"]
            return {
                pm_k: dict(
                    port_execution_mode=pm_k,
                    attribution_scope="plant_background",
                    ports_observed=int(port_mode_counts.get(pm_k, 0)),
                    **base_copy,
                )
                for pm_k in bg_keys
            }

        slot_is_mode_c = self._sh_slot_is_mode.detach().cpu().bool()  # (B, 5, nmv)

        # 1. inner_loop_cap
        cap = self._batch.cap
        cap_sched = self._sh_cap_sched.detach().cpu().bool()
        cap_reg_c = self._sh_cap_regime.detach().cpu()
        cap_end_c = self._sh_cap_end.detach().cpu().long()
        cap_trig_c = self._sh_cap_triggered.detach().cpu().bool()
        cap_alive_c = self._sh_cap_alive_during.detach().cpu().bool()
        cap_writ_c = self._sh_cap_writable.detach().cpu().bool()
        cap_infeas_c = self._sh_cap_infeasible.detach().cpu().bool()
        cap_viol_c = self._sh_cap_ever_viol.detach().cpu().bool()
        cap_obs_rel_c = self._sh_cap_obs_release.detach().cpu().bool()
        cap_st_task_c = self._sh_cap_rec_task_max_streak.detach().cpu().long()
        cap_st_pv_c = self._sh_cap_post_viol_task_max_streak.detach().cpu().long()
        cap_pv_rec_c = self._sh_cap_post_viol_recovered.detach().cpu().bool()
        cap_held_end_c = self._sh_cap_held_at_horizon_end.detach().cpu().bool()
        cap_st_reach_c = self._sh_cap_rec_reach_max_streak.detach().cpu().long()
        cap_st_hb_c = self._sh_cap_rec_hb_max_streak.detach().cpu().long()
        cap_st_leg_c = self._sh_cap_rec_max_streak.detach().cpu().long()
        cap_relapsed_c = self._sh_cap_relapsed.detach().cpu().bool()
        if cap is not None:
            ca_c = cap.active.detach().cpu().bool()
            ck_c = cap.k0.detach().cpu().long()
            cd_c = cap.dur.detach().cpu().long()
            cap_ch_ov = ca_c & (ck_c < end_tick) & ((ck_c + cd_c) > W)
            cap_ov = cap_ch_ov.any(dim=1)
        else:
            ca_c = torch.zeros((n_traj, int(self._batch.nmv)), dtype=torch.bool)
            ck_c = torch.zeros((n_traj, int(self._batch.nmv)), dtype=torch.long)
            cd_c = torch.zeros((n_traj, int(self._batch.nmv)), dtype=torch.long)
            cap_ch_ov = torch.zeros((n_traj, int(self._batch.nmv)), dtype=torch.bool)
            cap_ov = torch.zeros(n_traj, dtype=torch.bool)
        cap_group = _build_episodic_group(
            sched=cap_sched,
            reg=cap_reg_c,
            overlap=cap_ov,
            ev_end=cap_end_c,
            trig=cap_trig_c,
            alive_during=cap_alive_c,
            writ=cap_writ_c,
            infeas=cap_infeas_c,
            ever_viol=cap_viol_c,
            obs_rel=cap_obs_rel_c,
            max_streak_task=cap_st_task_c,
            max_streak_post_viol=cap_st_pv_c,
            post_viol_recovered=cap_pv_rec_c,
            held_at_horizon_end=cap_held_end_c,
            max_streak_reach=cap_st_reach_c,
            max_streak_hb=cap_st_hb_c,
            max_streak_legacy=cap_st_leg_c,
            relapsed=cap_relapsed_c,
        )
        cap_mode_trig_c = self._sh_cap_mode_triggered.detach().cpu().bool()
        cap_mode_alive_c = self._sh_cap_mode_alive_during.detach().cpu().bool()
        cap_mode_writ_c = self._sh_cap_mode_writable.detach().cpu().bool()
        cap_mode_infeas_c = self._sh_cap_mode_infeasible.detach().cpu().bool()
        cap_aff_modes: dict[str, dict[str, Any]] = {}
        cap_cand_modes = set(port_mode_counts.keys())
        for m_id, pm_k in enumerate(PORT_EXECUTION_MODES):
            if bool((slot_is_mode_c[:, m_id, :] & ca_c).any().item()):
                cap_cand_modes.add(pm_k)
        for pm_k in sorted(cap_cand_modes):
            m_id = _PORT_MODE_TO_ID.get(pm_k, _UNKNOWN_PORT_MODE_ID)
            m_ch_sched = slot_is_mode_c[:, m_id, :] & ca_c
            m_sched = m_ch_sched.any(dim=1)
            m_ov = (slot_is_mode_c[:, m_id, :] & cap_ch_ov).any(dim=1)
            m_ev_end = torch.where(m_sched, cap_end_c, torch.full_like(cap_end_c, -1))
            m_reg = torch.where(m_sched, cap_reg_c, torch.full_like(cap_reg_c, -1))
            aff_p = int(m_ch_sched.sum(dim=1).amax().item()) if n_traj > 0 else 0
            m_entry = _build_episodic_group(
                sched=m_sched,
                reg=m_reg,
                overlap=m_ov,
                ev_end=m_ev_end,
                trig=cap_mode_trig_c[:, m_id],
                alive_during=cap_mode_alive_c[:, m_id],
                writ=cap_mode_writ_c[:, m_id],
                infeas=cap_mode_infeas_c[:, m_id],
                ever_viol=cap_viol_c,
                obs_rel=cap_obs_rel_c,
                max_streak_task=cap_st_task_c,
                max_streak_post_viol=cap_st_pv_c,
                post_viol_recovered=cap_pv_rec_c,
                held_at_horizon_end=cap_held_end_c,
                max_streak_reach=cap_st_reach_c,
                max_streak_hb=cap_st_hb_c,
                max_streak_legacy=cap_st_leg_c,
                relapsed=cap_relapsed_c,
            )
            m_entry["port_execution_mode"] = pm_k
            m_entry["attribution_scope"] = "affected_ports"
            m_entry["ports_in_plant"] = int(port_mode_counts.get(pm_k, 0))
            m_entry["affected_ports"] = aff_p
            m_entry["ports_observed"] = aff_p
            cap_aff_modes[pm_k] = m_entry
        cap_group["affected_by_port_execution_mode"] = cap_aff_modes
        cap_group["plant_background_by_port_execution_mode"] = _build_plant_background_port_modes(cap_group)

        # 2. faults
        flt = self._batch.faults
        flt_sched = self._sh_flt_sched.detach().cpu().bool()
        flt_reg_c = self._sh_flt_regime.detach().cpu()
        flt_end_c = self._sh_flt_end.detach().cpu().long()
        flt_trig_c = self._sh_flt_triggered.detach().cpu().bool()
        flt_alive_c = self._sh_flt_alive_during.detach().cpu().bool()
        flt_writ_c = self._sh_flt_writable.detach().cpu().bool()
        flt_infeas_c = self._sh_flt_infeasible.detach().cpu().bool()
        flt_viol_c = self._sh_flt_ever_viol.detach().cpu().bool()
        flt_obs_rel_c = self._sh_flt_obs_release.detach().cpu().bool()
        flt_st_task_c = self._sh_flt_rec_task_max_streak.detach().cpu().long()
        flt_st_pv_c = self._sh_flt_post_viol_task_max_streak.detach().cpu().long()
        flt_pv_rec_c = self._sh_flt_post_viol_recovered.detach().cpu().bool()
        flt_held_end_c = self._sh_flt_held_at_horizon_end.detach().cpu().bool()
        flt_st_reach_c = self._sh_flt_rec_reach_max_streak.detach().cpu().long()
        flt_st_hb_c = self._sh_flt_rec_hb_max_streak.detach().cpu().long()
        flt_st_leg_c = self._sh_flt_rec_max_streak.detach().cpu().long()
        flt_relapsed_c = self._sh_flt_relapsed.detach().cpu().bool()
        flt_slot_sched_c = self._sh_flt_slot_sched.detach().cpu().bool()
        flt_slot_trig_c = self._sh_flt_slot_triggered.detach().cpu().bool()
        flt_slot_mode_c = self._sh_flt_slot_mode.detach().cpu().bool()
        flt_slot_cv_only_c = self._sh_flt_slot_cv_only.detach().cpu().bool()
        if flt is not None and flt.n_slots > 0:
            fa_c = flt.active.detach().cpu().bool()
            fk_c = flt.k0.detach().cpu().long()
            fd_c = flt.dur.detach().cpu().long()
            flt_mv_c = flt.mv_mask.detach().cpu().bool()
            flt_slot_ov_c = fa_c & (fk_c < end_tick) & ((fk_c + fd_c) > W)
            flt_ov = flt_slot_ov_c.any(dim=1)
        else:
            fa_c = torch.zeros((n_traj, 0), dtype=torch.bool)
            fk_c = torch.zeros((n_traj, 0), dtype=torch.long)
            fd_c = torch.zeros((n_traj, 0), dtype=torch.long)
            flt_mv_c = torch.zeros((n_traj, 0, int(self._batch.nmv)), dtype=torch.bool)
            flt_slot_ov_c = torch.zeros((n_traj, 0), dtype=torch.bool)
            flt_ov = torch.zeros(n_traj, dtype=torch.bool)
        flt_group = _build_episodic_group(
            sched=flt_sched,
            reg=flt_reg_c,
            overlap=flt_ov,
            ev_end=flt_end_c,
            trig=flt_trig_c,
            alive_during=flt_alive_c,
            writ=flt_writ_c,
            infeas=flt_infeas_c,
            ever_viol=flt_viol_c,
            obs_rel=flt_obs_rel_c,
            max_streak_task=flt_st_task_c,
            max_streak_post_viol=flt_st_pv_c,
            post_viol_recovered=flt_pv_rec_c,
            held_at_horizon_end=flt_held_end_c,
            max_streak_reach=flt_st_reach_c,
            max_streak_hb=flt_st_hb_c,
            max_streak_legacy=flt_st_leg_c,
            relapsed=flt_relapsed_c,
            slot_sched=flt_slot_sched_c,
            slot_triggered=flt_slot_trig_c,
        )
        flt_mode_alive_c = self._sh_flt_mode_alive_during.detach().cpu().bool()
        flt_mode_writ_c = self._sh_flt_mode_writable.detach().cpu().bool()
        flt_mode_infeas_c = self._sh_flt_mode_infeasible.detach().cpu().bool()
        flt_mv_sched_ch = (fa_c[:, :, None] & flt_mv_c).any(dim=1)  # (B, nmv)
        flt_aff_modes: dict[str, dict[str, Any]] = {}
        flt_cand_modes = set(port_mode_counts.keys())
        for m_id, pm_k in enumerate(PORT_EXECUTION_MODES):
            if flt_slot_mode_c.shape[1] > 0 and bool((fa_c & flt_slot_mode_c[:, :, m_id]).any().item()):
                flt_cand_modes.add(pm_k)
        for pm_k in sorted(flt_cand_modes):
            m_id = _PORT_MODE_TO_ID.get(pm_k, _UNKNOWN_PORT_MODE_ID)
            if flt_slot_mode_c.shape[1] > 0:
                m_slot_sched = fa_c & flt_slot_mode_c[:, :, m_id]
                m_slot_ov = flt_slot_ov_c & flt_slot_mode_c[:, :, m_id]
                m_slot_trig = flt_slot_trig_c & m_slot_sched
            else:
                m_slot_sched = torch.zeros((n_traj, 0), dtype=torch.bool)
                m_slot_ov = torch.zeros((n_traj, 0), dtype=torch.bool)
                m_slot_trig = torch.zeros((n_traj, 0), dtype=torch.bool)
            m_sched = m_slot_sched.any(dim=1)
            m_ov = m_slot_ov.any(dim=1)
            m_trig = (m_slot_trig & m_slot_ov).any(dim=1)
            m_ev_end = torch.where(m_sched, flt_end_c, torch.full_like(flt_end_c, -1))
            m_reg = torch.where(m_sched, flt_reg_c, torch.full_like(flt_reg_c, -1))
            aff_p = int((slot_is_mode_c[:, m_id, :] & flt_mv_sched_ch).sum(dim=1).amax().item()) if n_traj > 0 else 0
            m_entry = _build_episodic_group(
                sched=m_sched,
                reg=m_reg,
                overlap=m_ov,
                ev_end=m_ev_end,
                trig=m_trig,
                alive_during=flt_mode_alive_c[:, m_id],
                writ=flt_mode_writ_c[:, m_id],
                infeas=flt_mode_infeas_c[:, m_id],
                ever_viol=flt_viol_c,
                obs_rel=flt_obs_rel_c,
                max_streak_task=flt_st_task_c,
                max_streak_post_viol=flt_st_pv_c,
                post_viol_recovered=flt_pv_rec_c,
                held_at_horizon_end=flt_held_end_c,
                max_streak_reach=flt_st_reach_c,
                max_streak_hb=flt_st_hb_c,
                max_streak_legacy=flt_st_leg_c,
                relapsed=flt_relapsed_c,
                slot_sched=m_slot_sched,
                slot_triggered=m_slot_trig & m_slot_ov,
            )
            m_entry["port_execution_mode"] = pm_k
            m_entry["attribution_scope"] = "affected_ports"
            m_entry["ports_in_plant"] = int(port_mode_counts.get(pm_k, 0))
            m_entry["affected_ports"] = aff_p
            m_entry["ports_observed"] = aff_p
            flt_aff_modes[pm_k] = m_entry

        if flt_slot_cv_only_c.shape[1] > 0 and bool(flt_slot_cv_only_c.any().item()):
            cv_slot_sched = flt_slot_cv_only_c
            cv_slot_ov = flt_slot_ov_c & cv_slot_sched
            cv_slot_trig = flt_slot_trig_c & cv_slot_sched
            cv_sched = cv_slot_sched.any(dim=1)
            cv_ov = cv_slot_ov.any(dim=1)
            cv_trig = (cv_slot_trig & cv_slot_ov).any(dim=1)
            cv_ev_end = torch.where(cv_sched, flt_end_c, torch.full_like(flt_end_c, -1))
            cv_reg = torch.where(cv_sched, flt_reg_c, torch.full_like(flt_reg_c, -1))
            cv_entry = _build_episodic_group(
                sched=cv_sched,
                reg=cv_reg,
                overlap=cv_ov,
                ev_end=cv_ev_end,
                trig=cv_trig,
                alive_during=self._sh_flt_cv_only_alive_during.detach().cpu().bool(),
                writ=self._sh_flt_cv_only_writable.detach().cpu().bool(),
                infeas=self._sh_flt_cv_only_infeasible.detach().cpu().bool(),
                ever_viol=flt_viol_c,
                obs_rel=flt_obs_rel_c,
                max_streak_task=flt_st_task_c,
                max_streak_post_viol=flt_st_pv_c,
                post_viol_recovered=flt_pv_rec_c,
                held_at_horizon_end=flt_held_end_c,
                max_streak_reach=flt_st_reach_c,
                max_streak_hb=flt_st_hb_c,
                max_streak_legacy=flt_st_leg_c,
                relapsed=flt_relapsed_c,
                slot_sched=cv_slot_sched,
                slot_triggered=cv_slot_trig & cv_slot_ov,
            )
            cv_entry["port_execution_mode"] = "sensor_cv_only"
            cv_entry["attribution_scope"] = "sensor_cv_only"
            cv_entry["ports_in_plant"] = 0
            cv_entry["affected_ports"] = 0
            cv_entry["ports_observed"] = 0
            flt_aff_modes["sensor_cv_only"] = cv_entry

        flt_group["affected_by_port_execution_mode"] = flt_aff_modes
        flt_group["plant_background_by_port_execution_mode"] = _build_plant_background_port_modes(flt_group)

        # 3-6. Non-episodic mechanism/regime groups (mech_drift, cold_start, quiet, comp_networks)
        ones_b = torch.ones(n_traj, dtype=torch.bool)
        zeros_b = torch.zeros(n_traj, dtype=torch.bool)
        is_mech_drift = bool(getattr(self, "industrial_drift", False)) and (not bool(getattr(self, "quiet", False)))
        is_cold = (self.history_kind == "cold_start")
        is_quiet = bool(getattr(self, "quiet", False)) or (self.history_kind == "quiet")
        is_comp = isinstance(self, HflashCompositionalArena)
        mech_drift_group = _build_regime_group(ones_b if is_mech_drift else zeros_b)
        cold_start_group = _build_regime_group(ones_b if is_cold else zeros_b)
        quiet_group = _build_regime_group(ones_b if is_quiet else zeros_b)
        comp_net_group = _build_regime_group(ones_b if is_comp else zeros_b)
        for rg_item in (mech_drift_group, cold_start_group, quiet_group, comp_net_group):
            rg_item["plant_background_by_port_execution_mode"] = _build_plant_background_port_modes(rg_item)

        return dict(
            schema="m4-shadow-event-coverage/v1",
            arena_class=type(self).__name__,
            plant_name=str(self.plant_name),
            execution_fidelity=fidelity,
            plant_solver_fidelity=solver_fidelity,
            port_execution_modes=dict(port_modes),
            port_execution_mode_counts=dict(port_mode_counts),
            legacy_mean_err_definition=SHADOW_LEGACY_MEAN_ERR_DEFINITION,
            n_base_units=int(self.b),
            groups=int(self.groups),
            n_trajectories=n_traj,
            anchor_tick=W,
            rollout_steps=t_ran,
            planned_steps=int(getattr(self, "plan_steps", self.steps)),
            by_mechanism_group=dict(
                inner_loop_cap=cap_group,
                faults=flt_group,
                mech_drift=mech_drift_group,
                cold_start=cold_start_group,
                quiet=quiet_group,
                comp_networks=comp_net_group,
            ),
        )

    @torch.no_grad()
    def extract_wiring_factual_summary(
        self,
        ep: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Perform ONE end-of-episode host transfer extracting exact per-channel & per-instance wiring facts (#558).

        Combines:
          - `self._state.wiring_state.channel_factual_summary(self._batch)` (minus takeover baseline for
            cumulative counters, preserving exact rollout-window counts & live `in_flight_pending`),
          - `self._batch.wiring_spec.channel_fact_layers(...)` (3 separated layers: `device_capability`,
            `upper_write_point`, `inner_loop_impl`),
          - mutually exclusive per-instance termination reasons (`completed_live`, `process_trip`,
            `numeric_fail`, `pre_dead`), and locked `unit_task_weights`.
        """
        n_traj = int(self.b) * int(self.groups)
        nmv = int(self.m)
        sim_dev = self._sim_dev
        wspec = getattr(self._batch, "wiring_spec", None)
        ws = getattr(self._state, "wiring_state", None)
        wired = bool(wspec is not None and ws is not None)

        # Build termination flags on-device & transfer in ONE single stack.
        pre_dead_d = self._sh_pre_dead.to(device=sim_dev, dtype=torch.bool).reshape(n_traj)
        dead_final_d = self.dead.to(device=sim_dev, dtype=torch.bool).reshape(n_traj)
        ever_pt_d = self._sh_ever_proc_trip.to(device=sim_dev, dtype=torch.bool).reshape(n_traj)
        ever_nf_d = self._sh_ever_num_fail.to(device=sim_dev, dtype=torch.bool).reshape(n_traj)
        if ep is not None and isinstance(ep.get("events"), torch.Tensor):
            ev_t = ep["events"].to(device=sim_dev)
            if int(ev_t.shape[0]) == n_traj and ev_t.ndim == 3 and int(ev_t.shape[2]) >= 2:
                ever_pt_d = ever_pt_d | (ev_t[:, :, 0] > 0.5).any(dim=1)
                ever_nf_d = ever_nf_d | (ev_t[:, :, 1] > 0.5).any(dim=1)
        term_flags_cpu = torch.stack((pre_dead_d, ever_nf_d, ever_pt_d, dead_final_d), dim=0).detach().cpu().tolist()

        termination_reasons: list[str] = []
        term_counts: dict[str, int] = {
            "completed_live": 0,
            "process_trip": 0,
            "numeric_fail": 0,
            "pre_dead": 0,
        }
        for i in range(n_traj):
            if term_flags_cpu[0][i]:
                reason = "pre_dead"
            elif term_flags_cpu[1][i]:
                reason = "numeric_fail"
            elif term_flags_cpu[2][i] or term_flags_cpu[3][i]:
                reason = "process_trip"
            else:
                reason = "completed_live"
            termination_reasons.append(reason)
            term_counts[reason] += 1

        # Single transfer for active MV mask, dt, and locked unit_task_weights.
        mvm_cpu = (self._batch.c["mvm"].to(device=sim_dev) > 0.5).detach().cpu().tolist()
        dt_d = self.dt.to(device=sim_dev, dtype=torch.float64).reshape(n_traj)
        utw_raw = getattr(self, "unit_task_weights", None)
        if isinstance(utw_raw, torch.Tensor) and int(utw_raw.numel()) == n_traj:
            tw_d = utw_raw.to(device=sim_dev, dtype=torch.float64).reshape(n_traj)
        elif isinstance(utw_raw, torch.Tensor) and int(utw_raw.numel()) == int(self.b):
            tw_d = utw_raw.to(device=sim_dev, dtype=torch.float64).reshape(int(self.b)).repeat_interleave(int(self.groups))
        else:
            tw_d = torch.ones((n_traj,), device=sim_dev, dtype=torch.float64)
        dt_tw_cpu = torch.stack((dt_d, tw_d), dim=0).detach().cpu().tolist()
        dt_list = [float(x) for x in dt_tw_cpu[0]]
        task_weights_list = [float(x) for x in dt_tw_cpu[1]]

        int_keys = (
            "valid_window_ticks",
            "packets_sent_count",
            "settled_adopted_count",
            "settled_rejected_auth_count",
            "settled_rejected_epoch_count",
            "settled_expired_count",
            "settled_rejected_group_count",
            "settled_rejected_nonfinite_count",
            "in_flight_pending",
            "active_pending_count",
        )
        flt_keys = (
            "cum_actuator_travel",
            "cum_drive_cmd_travel",
            "cum_sp_travel",
        )
        cum_int_keys = set(int_keys[:8])

        if wired:
            assert wspec is not None and ws is not None
            raw_cur = ws.channel_factual_summary(self._batch)
            base_fact = getattr(self, "_handover_wiring_factual", None)
            use_base = (
                isinstance(base_fact, Mapping)
                and "valid_window_ticks" in base_fact
                and tuple(base_fact["valid_window_ticks"].shape) == (n_traj, nmv)
            )
            int_tensors = []
            for k_i in int_keys:
                t_v = raw_cur[k_i].to(device=sim_dev, dtype=torch.int64)
                if use_base and k_i in cum_int_keys and k_i in base_fact:
                    t_v = (t_v - base_fact[k_i].to(device=sim_dev, dtype=torch.int64)).clamp_min(0)
                int_tensors.append(t_v)
            flt_tensors = []
            for k_f in flt_keys:
                t_f = raw_cur[k_f].to(device=sim_dev, dtype=torch.float64)
                if use_base and k_f in base_fact:
                    t_f = (t_f - base_fact[k_f].to(device=sim_dev, dtype=torch.float64)).clamp_min(0.0)
                flt_tensors.append(t_f)
            # ONE single host transfer for all int counters and ONE for all float counters!
            int_cpu = torch.stack(int_tensors, dim=0).detach().cpu().tolist()
            flt_cpu = torch.stack(flt_tensors, dim=0).detach().cpu().tolist()
            layers_per_traj = [wspec.channel_fact_layers(i) for i in range(n_traj)]
        else:
            int_cpu = [[[0] * nmv for _ in range(n_traj)] for _ in int_keys]
            flt_cpu = [[[0.0] * nmv for _ in range(n_traj)] for _ in flt_keys]
            caps_all = inspect_batch_port_capabilities(self._batch)
            layers_per_traj = []
            for i in range(n_traj):
                caps_i = caps_all[i] if i < len(caps_all) else ()
                row_l = []
                for j in range(nmv):
                    if j < len(caps_i):
                        c_j = caps_i[j]
                        uwp = "built_in_sp" if c_j.has_builtin_regulator else "direct_actuator"
                        row_l.append(
                            dict(
                                mv_idx=j,
                                physical_device_id=str(c_j.physical_device_id),
                                write_tag=f"{c_j.port_name}.{'SP' if c_j.has_builtin_regulator else 'CMD'}",
                                write_unit=str(c_j.unit or HFLASH_DIMENSIONLESS_UNIT),
                                device_capability=str(c_j.device_capability),
                                upper_write_point=uwp,
                                inner_loop_impl=str(c_j.inner_loop_impl),
                            )
                        )
                    else:
                        row_l.append(
                            dict(
                                mv_idx=j,
                                physical_device_id=f"mv_{j}",
                                write_tag=f"mv_{j}",
                                write_unit=HFLASH_DIMENSIONLESS_UNIT,
                                device_capability="unknown",
                                upper_write_point="unknown",
                                inner_loop_impl="none",
                            )
                        )
                layers_per_traj.append(tuple(row_l))

        unit_endpoints: list[str] = []
        raw_wids = self._batch.meta.get("unit_wiring_ids")
        unit_wiring_ids: list[str] = []
        per_traj_channels: list[list[dict[str, Any]]] = []
        for i in range(n_traj):
            ch_rows: list[dict[str, Any]] = []
            act_roles: list[str] = []
            for j in range(nmv):
                if not bool(mvm_cpu[i][j]):
                    continue
                ly = layers_per_traj[i][j]
                uwp_s = str(ly["upper_write_point"])
                act_roles.append(uwp_s)
                rej_auth = int(int_cpu[3][i][j])
                rej_ep = int(int_cpu[4][i][j])
                rej_exp = int(int_cpu[5][i][j])
                rej_grp = int(int_cpu[6][i][j])
                rej_nf = int(int_cpu[7][i][j])
                ch_rows.append(
                    dict(
                        mv_idx=int(j),
                        device_capability=str(ly["device_capability"]),
                        upper_write_point=uwp_s,
                        inner_loop_impl=str(ly["inner_loop_impl"]),
                        valid_window_ticks=int(int_cpu[0][i][j]),
                        packets_sent=int(int_cpu[1][i][j]),
                        settled_adopted=int(int_cpu[2][i][j]),
                        settled_rejected_auth=rej_auth,
                        settled_rejected_epoch=rej_ep,
                        settled_expired=rej_exp,
                        settled_rejected_group=rej_grp,
                        settled_rejected_nonfinite=rej_nf,
                        settled_rejected=rej_auth + rej_ep + rej_exp + rej_grp + rej_nf,
                        in_flight_pending=int(int_cpu[8][i][j]),
                        active_pending_count=int(int_cpu[9][i][j]),
                        actual_actuator_travel=float(flt_cpu[0][i][j]),
                        drive_cmd_travel=float(flt_cpu[1][i][j]),
                        sp_travel=float(flt_cpu[2][i][j]),
                    )
                )
            per_traj_channels.append(ch_rows)
            ep_str = _aggregate_wiring_endpoint(act_roles)
            unit_endpoints.append(ep_str)
            if isinstance(raw_wids, (list, tuple)) and len(raw_wids) == n_traj:
                unit_wiring_ids.append(str(raw_wids[i]))
            elif isinstance(raw_wids, (list, tuple)) and len(raw_wids) == int(self.b):
                unit_wiring_ids.append(str(raw_wids[i // max(1, int(self.groups))]))
            else:
                unit_wiring_ids.append(f"default:{ep_str}")

        return dict(
            wired=wired,
            work_order_id=getattr(self, "work_order_id", None),
            n_base_units=int(self.b),
            groups=int(self.groups),
            n_trajectories=n_traj,
            rollout_steps=int(self.time),
            dt=dt_list,
            unit_task_weights=task_weights_list,
            unit_execution_endpoints=unit_endpoints,
            unit_wiring_ids=unit_wiring_ids,
            termination_reasons=termination_reasons,
            termination_reason_counts=term_counts,
            per_trajectory_channels=per_traj_channels,
        )

    def realized_unit_identities(self) -> list[str]:
        """Return actual per-base-unit realized catalog identity (length `self.b`)."""
        frozen_ids = getattr(self, "_frozen_unit_identities", None)
        if frozen_ids is not None and len(frozen_ids) == int(self.b):
            return list(frozen_ids)
        return [f"mech:{self.plant_name}"] * int(self.b)

    def realized_family_counts(self) -> dict[str, int]:
        """Return exact realized unit counts keyed by catalog identity."""
        counts: dict[str, int] = {}
        for ident in self.realized_unit_identities():
            counts[ident] = counts.get(ident, 0) + 1
        return counts

    def _encode_obs(
        self,
        obs: dict[str, Any],
        prev_req: torch.Tensor,
        *,
        is_cold_start: bool,
        frame_state: dict[str, torch.Tensor],
        prior_mask: Optional[torch.Tensor] = None,
        compute_static: bool = False,
        compute_spec: bool = False,
        batch: Optional[ProcessBatch] = None,
        state: Optional[SimState] = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Map one normalized Hflash `Obs` dict into M.4's exact 10-rec / 6-spec / 3-prior tensors.

        Maintains fixed-initial-frame FP64 coordinates identically to `AIOM4PublicController` (#489)
        so dynamic CV zone-width changes and MV limit tighten/relax updates immediately reflect
        the updated constraints without fabricating cross-frame PV or MV motion.
        """
        dev = self._sim_dev
        f32 = torch.float32
        f64 = torch.float64

        cv_value = obs["cv_value"].to(device=dev, dtype=f64)
        cv_prev_target = obs["cv_prev_target"].to(device=dev, dtype=f64)
        cv_lo = obs["cv_lo"].to(device=dev, dtype=f64)
        cv_hi = obs["cv_hi"].to(device=dev, dtype=f64)
        cv_tol = obs["cv_tol"].to(device=dev, dtype=f64)
        cv_mask = obs["cv_mask"].to(device=dev, dtype=f64)
        cv_is_zone = obs["cv_is_zone"].to(device=dev, dtype=f64)
        cv_is_dv = obs["cv_is_dv"].to(device=dev, dtype=f64)
        cv_known = obs["cv_known"].to(device=dev, dtype=f64)
        cv_age = obs["cv_age"].to(device=dev, dtype=f64)
        cv_priority = obs["cv_priority"].to(device=dev, dtype=f64)
        cv_zone_w = obs.get("cv_zone_weight")
        cv_zone_w_t = cv_zone_w.to(device=dev, dtype=f64) if cv_zone_w is not None else cv_priority

        use_wired_wp = (
            obs.get("mv_write_point_pos") is not None
            and obs.get("mv_write_point_lo") is not None
            and obs.get("mv_write_point_hi") is not None
            and obs.get("mv_write_point_slew_nom") is not None
        )
        if use_wired_wp:
            mv_pos = obs["mv_write_point_pos"].to(device=dev, dtype=f64)
            mv_prev_pos_raw = obs.get("mv_write_point_prev_pos")
            mv_prev_pos = mv_prev_pos_raw.to(device=dev, dtype=f64) if mv_prev_pos_raw is not None else mv_pos
            mv_lo = obs["mv_write_point_lo"].to(device=dev, dtype=f64)
            mv_hi = obs["mv_write_point_hi"].to(device=dev, dtype=f64)
            mv_slew_nom = obs["mv_write_point_slew_nom"].to(device=dev, dtype=f64)
            mv_slew_raw = obs.get("mv_write_point_slew")
            mv_slew = mv_slew_raw.to(device=dev, dtype=f64) if mv_slew_raw is not None else mv_slew_nom
        else:
            mv_pos = obs["mv_pos"].to(device=dev, dtype=f64)
            mv_prev_pos_raw = obs.get("mv_prev_pos")
            mv_prev_pos = mv_prev_pos_raw.to(device=dev, dtype=f64) if mv_prev_pos_raw is not None else mv_pos
            mv_lo = obs["mv_lo"].to(device=dev, dtype=f64)
            mv_hi = obs["mv_hi"].to(device=dev, dtype=f64)
            mv_slew = obs["mv_slew"].to(device=dev, dtype=f64)
            mv_slew_nom = obs["mv_slew_nom"].to(device=dev, dtype=f64)
        mv_mask = obs["mv_mask"].to(device=dev, dtype=f64)
        dt_vec = obs["dt"].to(device=dev, dtype=f64).reshape(-1).clamp_min(1e-4)

        n_b, c = cv_value.shape
        m = mv_pos.shape[1]
        active_cv = cv_mask > 0.5
        active_mv = mv_mask > 0.5
        is_zone = (cv_is_zone > 0.5) & active_cv
        is_dv = (cv_is_dv > 0.5) & active_cv
        known_b = (cv_known > 0.5) & active_cv

        # Fixed-initial-frame causal CV normalization (exact match with AIOM4PublicController, #489).
        if is_cold_start:
            cv_tol0 = torch.where(active_cv & (cv_tol > 1e-12), cv_tol.clamp_min(1e-12), torch.ones((n_b, c), device=dev, dtype=f64))
            cv_tol0_init = active_cv & (cv_tol > 1e-12)
            cum_shift = torch.zeros((n_b, c), device=dev, dtype=f64)
            cv_ratio = torch.ones((n_b, c), device=dev, dtype=f64)
            new_shift = cum_shift
        else:
            cv_tol0 = frame_state["cv_tol0"].to(device=dev, dtype=f64)
            cv_tol0_init = frame_state["cv_tol0_init"].to(device=dev, dtype=torch.bool)
            cum_shift = frame_state["cum_tgt_shift"].to(device=dev, dtype=f64)
            need_tol = (~cv_tol0_init) & active_cv & (cv_tol > 1e-12)
            cv_tol0 = torch.where(need_tol, cv_tol.clamp_min(1e-12), cv_tol0)
            cv_tol0_init = cv_tol0_init | need_tol
            has_tol = cv_tol0_init & (cv_tol > 1e-12)
            cv_ratio = torch.where(has_tol, cv_tol0 / cv_tol.clamp_min(1e-12), torch.ones_like(cv_tol))
            new_shift = cum_shift + (-cv_prev_target * cv_ratio) * cv_mask

        ref_norm = new_shift * cv_mask
        val_norm = torch.where(known_b, cv_value * cv_ratio + ref_norm, ref_norm) * cv_mask
        lo_cv_norm = (cv_lo * cv_ratio + ref_norm) * cv_mask
        hi_cv_norm = (cv_hi * cv_ratio + ref_norm) * cv_mask
        tol_norm = (cv_tol * cv_ratio).clamp_min(1e-6) * cv_mask
        age_s = (cv_age * dt_vec[:, None]).clamp_min(0.0) * cv_mask

        zone_mid = 0.5 * (lo_cv_norm + hi_cv_norm)
        zone_half = (0.5 * (hi_cv_norm - lo_cv_norm)).clamp_min(1e-6)
        ref_cv = torch.where(is_zone, zone_mid, ref_norm)
        ref_cv = torch.where(is_dv | (~active_cv), val_norm, ref_cv)
        tol_cv = torch.where(is_zone, zone_half, tol_norm) * cv_mask
        ok_cv = known_b.to(f64)
        zmask_cv = is_zone.to(f64)

        # Opt-in one-sided work-order contract (exact match with AIOM4PublicController, #508)
        lo_act_feat = torch.zeros((n_b, c), device=dev, dtype=f64)
        hi_act_feat = torch.zeros((n_b, c), device=dev, dtype=f64)
        if is_cold_start:
            os_val_prev = torch.zeros((n_b, c), device=dev, dtype=f64)
            os_bound_prev = torch.zeros((n_b, c), device=dev, dtype=f64)
            os_init = torch.zeros((n_b, c), device=dev, dtype=torch.bool)
        else:
            os_val_prev = frame_state.get("os_val_prev", torch.zeros((n_b, c), device=dev, dtype=f64)).to(device=dev, dtype=f64)
            os_bound_prev = frame_state.get("os_bound_prev", torch.zeros((n_b, c), device=dev, dtype=f64)).to(device=dev, dtype=f64)
            os_init = frame_state.get("os_init", torch.zeros((n_b, c), device=dev, dtype=torch.bool)).to(device=dev, dtype=torch.bool)

        if self._bound_active_input:
            la_raw = obs.get("cv_lo_active")
            ha_raw = obs.get("cv_hi_active")
            if la_raw is not None and ha_raw is not None:
                lo_act_b = (la_raw.to(device=dev, dtype=f64) > 0.5) & active_cv
                hi_act_b = (ha_raw.to(device=dev, dtype=f64) > 0.5) & active_cv
                ctrl_cv = active_cv & (~is_dv)
                lo_act_feat = torch.where(ctrl_cv, torch.where(lo_act_b, torch.ones_like(lo_act_feat), -torch.ones_like(lo_act_feat)), lo_act_feat)
                hi_act_feat = torch.where(ctrl_cv, torch.where(hi_act_b, torch.ones_like(hi_act_feat), -torch.ones_like(hi_act_feat)), hi_act_feat)
                is_lo_only = is_zone & lo_act_b & (~hi_act_b)
                is_hi_only = is_zone & (~lo_act_b) & hi_act_b
                is_os = is_lo_only | is_hi_only
                # Branchless zero-sync one-sided update (avoids per-tick CUDA->CPU sync stall)
                act_b_raw = torch.where(is_lo_only, cv_lo, cv_hi)
                tol_safe = cv_tol.clamp_min(1e-12)
                need_os = (~os_init) & is_os
                cv_prev_raw = obs.get("cv_prev")
                cv_prev_t = cv_prev_raw.to(device=dev, dtype=f64) if cv_prev_raw is not None else cv_value
                rel_cur = (cv_value - act_b_raw) / tol_safe
                os_val_init = torch.where(known_b, rel_cur, torch.zeros_like(rel_cur))
                os_val_cont = torch.where(known_b, os_val_prev + (cv_value - cv_prev_t) / tol_safe, os_val_prev)
                os_val = torch.where(need_os, os_val_init, os_val_cont)
                os_b = torch.where(
                    need_os,
                    torch.zeros_like(os_val),
                    torch.where(known_b, os_val - rel_cur, os_bound_prev),
                )
                os_init = os_init | need_os
                os_val_prev = torch.where(is_os, os_val, os_val_prev)
                os_bound_prev = torch.where(is_os, os_b, os_bound_prev)
                val_norm = torch.where(is_os, os_val, val_norm) * cv_mask
                ref_cv = torch.where(is_os, os_b, ref_cv)
                tol_cv = torch.where(is_os, torch.ones_like(tol_cv), tol_cv) * cv_mask
                lo_cv_norm = torch.where(is_lo_only, os_b, torch.where(is_hi_only, torch.full_like(lo_cv_norm, -16.0), lo_cv_norm))
                hi_cv_norm = torch.where(is_hi_only, os_b, torch.where(is_lo_only, torch.full_like(hi_cv_norm, 16.0), hi_cv_norm))

        z_cv = torch.zeros((n_b, c), device=dev, dtype=f64)
        row_cv = torch.stack(
            (val_norm, ok_cv, age_s, ref_cv, z_cv, z_cv, z_cv, z_cv, z_cv, z_cv),
            dim=-1,
        )

        # Fixed-initial-frame causal MV normalization (exact match with AIOM4PublicController, #489).
        mv_width = (mv_hi - mv_lo).clamp_min(0.0)
        pinned = (mv_width <= 1e-9) | (mv_slew <= 1e-9)
        mv_movable = active_mv & (~pinned)
        z_mv = torch.zeros((n_b, m), device=dev, dtype=f64)

        if is_cold_start:
            mv_slew_nom0 = torch.where(active_mv & (mv_slew_nom > 1e-12), mv_slew_nom.clamp_min(1e-12), torch.ones((n_b, m), device=dev, dtype=f64))
            mv_norm_init = active_mv
            mv_ratio = torch.ones((n_b, m), device=dev, dtype=f64)
            mid_shift_f0 = z_mv
        else:
            mv_slew_nom0 = frame_state["mv_slew_nom0"].to(device=dev, dtype=f64)
            mv_norm_init = frame_state["mv_norm_init"].to(device=dev, dtype=torch.bool)
            mv_pos_prev_f0 = frame_state["mv_pos_f0"].to(device=dev, dtype=f64)
            need_mv = (~mv_norm_init) & active_mv
            mv_slew_nom0 = torch.where(need_mv & (mv_slew_nom > 1e-12), mv_slew_nom.clamp_min(1e-12), mv_slew_nom0)
            has_mv = mv_norm_init & (mv_slew_nom > 1e-12) & (mv_slew_nom0 > 1e-12)
            mv_ratio = torch.where(has_mv, mv_slew_nom0 / mv_slew_nom.clamp_min(1e-12), torch.ones_like(mv_slew_nom))
            mid_shift_f0 = torch.where(mv_norm_init & active_mv, mv_pos_prev_f0 - mv_prev_pos * mv_ratio, z_mv)
            mv_norm_init = mv_norm_init | need_mv

        q_norm = torch.where(active_mv, mv_pos * mv_ratio + mid_shift_f0, z_mv)
        lo_mv_norm = torch.where(active_mv, mv_lo * mv_ratio + mid_shift_f0, z_mv)
        hi_mv_norm = torch.where(active_mv, mv_hi * mv_ratio + mid_shift_f0, z_mv)
        rate_norm = torch.where(active_mv, mv_slew_nom * mv_ratio, z_mv)
        next_frame = dict(
            cv_tol0=cv_tol0,
            cv_tol0_init=cv_tol0_init,
            cum_tgt_shift=torch.nan_to_num(new_shift, nan=0.0, posinf=0.0, neginf=0.0),
            os_val_prev=torch.nan_to_num(os_val_prev, nan=0.0, posinf=0.0, neginf=0.0),
            os_bound_prev=torch.nan_to_num(os_bound_prev, nan=0.0, posinf=0.0, neginf=0.0),
            os_init=os_init,
            mv_slew_nom0=mv_slew_nom0,
            mv_pos_f0=torch.nan_to_num(q_norm, nan=0.0, posinf=0.0, neginf=0.0),
            mv_norm_init=mv_norm_init,
        )

        w_batch = self._batch if batch is None else batch
        w_state = getattr(self, "_state", None) if state is None else state
        same_dim_pub: Optional[torch.Tensor] = None
        mv_ach_sd_raw = obs.get("mv_ach_same_dim")
        if mv_ach_sd_raw is not None:
            same_dim_pub = mv_ach_sd_raw.to(device=dev, dtype=f64) > 0.5
        elif w_batch is not None and getattr(w_batch, "wiring_spec", None) is not None:
            cached_sd = getattr(self, "_cached_same_dim_pub", None)
            if (
                (batch is None or batch is self._batch)
                and cached_sd is not None
                and int(cached_sd.shape[0]) == n_b
            ):
                same_dim_pub = cached_sd.to(device=dev, dtype=torch.bool)
            else:
                same_dim_pub = compute_wired_readback_same_dim(w_batch, permuted=True).to(
                    device=dev, dtype=torch.bool
                )

        mv_ach_raw = (
            obs.get("mv_write_point_achieved")
            if (use_wired_wp and obs.get("mv_write_point_achieved") is not None)
            else (obs.get("mv_actual") if obs.get("mv_actual") is not None else obs.get("mv_achieved"))
        )
        if mv_ach_raw is not None:
            mv_ach = mv_ach_raw.to(device=dev, dtype=f64)
            ach_norm = torch.where(active_mv, mv_ach * mv_ratio + mid_shift_f0, z_mv)
            ach_known_raw = (
                obs.get("mv_actual_known")
                if obs.get("mv_actual_known") is not None
                else obs.get("mv_ach_known")
            )
            read_ok = (
                ach_known_raw.to(device=dev, dtype=f64) if ach_known_raw is not None else mv_mask
            ) * mv_mask
            if same_dim_pub is not None:
                # Only compute execution deviation when readback shares the physical dimension of
                # `mv_pos`; mark cross-dimensional / missing readbacks as missing (`0.0`, #558).
                read_ok = read_ok * same_dim_pub.to(f64)
                ach_norm = torch.where(same_dim_pub, ach_norm, q_norm)
            mv_act_age_raw = obs.get("mv_actual_age")
            if mv_act_age_raw is not None:
                # Normalized Hflash `obs["mv_actual_age"]` is in decision ticks; gate stale readbacks
                # identically to `AIOM4PublicController` and `aio.control/v1` (`max(2*dt, 30s)`).
                rb_age_s = mv_act_age_raw.to(device=dev, dtype=f64) * dt_vec[:, None]
                rb_max_age_s = (DEFAULT_MAX_AGE_DT_MULT * dt_vec[:, None]).clamp_min(DEFAULT_MAX_AGE_MIN_S)
                read_ok = read_ok * (rb_age_s <= rb_max_age_s + 1e-9).to(f64)
            gap = (q_norm - ach_norm) * read_ok
            mv_sat_raw = obs.get("mv_sat")
            if mv_sat_raw is not None:
                sat = mv_sat_raw.to(device=dev, dtype=f64) * read_ok
            else:
                sat = ((ach_norm >= hi_mv_norm - 1e-3).to(f64) - (ach_norm <= lo_mv_norm + 1e-3).to(f64)) * read_ok
        else:
            ach_norm = q_norm
            read_ok = z_mv
            gap = z_mv
            sat = z_mv

        mv_conf_raw = obs.get("mv_confirmed")
        ack = (mv_conf_raw.to(device=dev, dtype=f64) if mv_conf_raw is not None else mv_mask) * mv_mask
        mv_lim_raw = obs.get("mv_lim_conflict")
        lim_conflict = mv_lim_raw.to(device=dev, dtype=f64) if mv_lim_raw is not None else z_mv
        write_auth = mv_movable.to(f64) * (1.0 - lim_conflict).clamp(0.0, 1.0)
        # Intersect strictly with pre-step known wiring remote write authority (`remote_auth & ~local_manual`)
        # via public `obs["mv_write_auth"]` (or pre-step SimState fallback), NEVER reading post-step receipts (#558).
        mv_w_auth_raw = obs.get("mv_write_auth")
        if mv_w_auth_raw is not None:
            write_auth = write_auth * mv_w_auth_raw.to(device=dev, dtype=f64).clamp(0.0, 1.0)
        elif w_batch is not None and w_state is not None:
            w_auth_pub = _wiring_pre_step_auth_pub(w_batch, w_state, device=dev, dtype=f64)
            if w_auth_pub is not None and int(w_auth_pub.shape[0]) == n_b:
                write_auth = write_auth * w_auth_pub
        # Separate remote loop authority (col 8 of row_mv) from current-tick execution dispatch gate (`self.mob`, #558).
        write_window = write_auth
        mv_issue_raw = obs.get("mv_issue_eligible")
        if mv_issue_raw is not None:
            write_window = write_auth * (mv_issue_raw.to(device=dev, dtype=f64) > 0.5).to(f64)
        else:
            mv_w_win_raw = obs.get("mv_write_window_open")
            if mv_w_win_raw is not None:
                write_window = write_auth * (mv_w_win_raw.to(device=dev, dtype=f64) > 0.5).to(f64)
        ok_mv = mv_mask
        role_mv = mv_mask

        row_mv = torch.stack(
            (q_norm, ok_mv, z_mv, prev_req.to(f64) * mv_mask, gap, read_ok, sat, ack, write_auth, role_mv),
            dim=-1,
        )
        row = torch.nan_to_num(torch.cat((row_cv, row_mv), dim=1).to(f32), nan=0.0, posinf=16.0, neginf=-16.0)

        spec_t: Optional[torch.Tensor] = None
        prior_t: Optional[torch.Tensor] = None
        dt_out: Optional[torch.Tensor] = None
        if compute_spec or compute_static:
            zone_w_eff = torch.where(cv_zone_w_t > 0.0, cv_zone_w_t, cv_priority)
            weight_cv = (
                torch.where(
                    is_dv | (~active_cv),
                    torch.zeros_like(cv_priority),
                    torch.where(is_zone, zone_w_eff, cv_priority),
                )
                * cv_mask
            )
            spec_cv = torch.stack(
                (
                    lo_cv_norm.clamp(-16.0, 16.0),
                    hi_cv_norm.clamp(-16.0, 16.0),
                    tol_cv.clamp(0.0, 16.0),
                    weight_cv.clamp(0.0, 16.0),
                    zmask_cv,
                    z_cv,
                ),
                dim=-1,
            )
            spec_mv = torch.stack(
                (
                    lo_mv_norm.clamp(-16.0, 16.0),
                    hi_mv_norm.clamp(-16.0, 16.0),
                    rate_norm.clamp(0.0, 16.0),
                    0.03 * mv_mask,
                    z_mv,
                    z_mv,
                ),
                dim=-1,
            )
            spec_t = torch.nan_to_num(
                torch.cat((spec_cv, spec_mv), dim=1).to(f32), nan=0.0, posinf=16.0, neginf=-16.0
            )
            if self._spec_dim > F_SPEC:
                wo_pad = torch.zeros((n_b, c + m, 1), device=dev, dtype=f32)
                if self._spec_dim >= F_SPEC_V3:
                    mv_z = torch.zeros((n_b, m), device=dev, dtype=f32)
                    ba_lo = torch.cat((lo_act_feat.to(f32), mv_z), dim=1).unsqueeze(-1)
                    ba_hi = torch.cat((hi_act_feat.to(f32), mv_z), dim=1).unsqueeze(-1)
                    spec_t = torch.cat((spec_t, wo_pad, ba_lo, ba_hi), dim=-1)
                else:
                    pad_s = torch.zeros((n_b, c + m, self._spec_dim - F_SPEC), device=dev, dtype=f32)
                    spec_t = torch.cat((spec_t, pad_s), dim=-1)
        if compute_static:
            prior_t = _build_prior(
                cv_mask=cv_mask.to(f32),
                cv_is_dv=cv_is_dv.to(f32),
                mv_mask=mv_mask.to(f32),
                pairing=obs["pairing"].to(device=dev, dtype=f32),
                gain_sign=obs["gain_sign"].to(device=dev, dtype=f32),
                pair_sign=obs["pair_sign"].to(device=dev, dtype=f32)
                if obs.get("pair_sign") is not None
                else None,
                is_paired=(self.prior_mode != "none"),
            )
            if self.prior_mode == "mixed" and prior_mask is not None:
                active_edge = (
                    (cv_mask[:, :, None] > 0.5)
                    & (cv_is_dv[:, :, None] <= 0.5)
                    & (mv_mask[:, None, :] > 0.5)
                )
                hide = active_edge & (~prior_mask)
                unknown_edge = torch.stack(
                    (
                        torch.ones((n_b, c, m), device=dev, dtype=f32),
                        torch.zeros((n_b, c, m), device=dev, dtype=f32),
                        torch.zeros((n_b, c, m), device=dev, dtype=f32),
                    ),
                    dim=-1,
                )
                prior_t = torch.where(hide[..., None], unknown_edge, prior_t)
            dt_out = dt_vec.to(f32)

        return (
            row,
            next_frame,
            val_norm.to(f32),
            ref_cv.to(f32),
            q_norm.to(f32),
            ach_norm.to(f32),
            write_window.to(f32),
            zmask_cv.to(f32),
            rate_norm.clamp_min(1e-4).to(f32),
            mv_movable,
            spec_t,
            prior_t,
            dt_out,
        )

    @torch.no_grad()
    def _warmup_batch(
        self,
        batch: ProcessBatch,
        gen: torch.Generator,
        *,
        calm_fallback: bool = False,
    ) -> tuple[
        SimState,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run `self.w` causal pre-takeover steps on `batch` and return full history + takeover state."""
        dev = self._sim_dev
        f32 = torch.float32
        n_b = batch.n
        c, m = batch.ncv, batch.nmv
        w_pre = self.w

        use_calm = bool(calm_fallback or getattr(self, "quiet", False))
        wo_cur = getattr(self, "work_order", None)
        if (
            wo_cur is not None
            and (not calm_fallback)
            and batch is self._batch
            and int(wo_cur.n_units) == int(n_b)
        ):
            st = wo_cur.initial_state.to(dev).clone()
        else:
            st = hflash_reset(batch, calm=use_calm)
        frame_st: dict[str, torch.Tensor] = {}
        zero_req = torch.zeros((n_b, m), device=dev, dtype=f32)

        # Static partial visibility mask for prior == "mixed".
        prior_mask: Optional[torch.Tensor] = None
        if self.prior_mode == "mixed":
            prior_mask = torch.rand((n_b, c, m), generator=gen, device=dev, dtype=f32) < 0.65

        # Exact cold-start t=0 mode (ZERO prehistory warmup, bit-aligned with AIOM4PublicController.act()).
        if self.history_kind == "cold_start" or w_pre == 0:
            obs_0 = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
            (
                row0,
                frame_st,
                val_norm,
                ref_cv,
                q_norm,
                ach_norm,
                write_auth,
                zmask_cv,
                rate_norm,
                _,
                spec_t,
                prior_t,
                dt_out,
            ) = self._encode_obs(
                obs_0,
                zero_req,
                is_cold_start=True,
                frame_state=frame_st,
                prior_mask=prior_mask,
                compute_static=True,
                compute_spec=True,
                batch=batch,
                state=st,
            )
            assert spec_t is not None and prior_t is not None and dt_out is not None
            return (
                st,
                row0[:, None, :, :],
                frame_st,
                val_norm,
                ref_cv,
                q_norm,
                ach_norm,
                write_auth,
                zmask_cv,
                rate_norm,
                spec_t,
                prior_t,
                dt_out,
            )

        # Fast (~2ms) discrete-time LQR base stabilizer keeps open-loop unstable mechanistic plants live.
        has_mech = bool(batch.mech_groups)
        if has_mech:
            k_lqr, x0_all, xs_all, is_unstable = _solve_prehistory_lqr(batch, st)
        else:
            k_lqr = None
            x0_all = None
            xs_all = None
            is_unstable = torch.zeros((n_b,), device=dev, dtype=torch.bool)
        slew_canon = batch.c["slew"].to(device=dev, dtype=f32).clamp_min(1e-6)
        u0_canon = st.u.to(device=dev, dtype=f32).clone()

        # Per-episode randomized prehistory style: PRBS+LQR / PI+LQR / confounded_pi / quiet.
        is_quiet_run = bool(calm_fallback or getattr(self, "quiet", False) or self.history_kind == "quiet")
        if is_quiet_run:
            prbs_amp = torch.zeros((n_b, 1), device=dev, dtype=f32)
            kp_pre = torch.zeros((n_b, 1), device=dev, dtype=f32)
            ki_pre = torch.zeros((n_b, 1), device=dev, dtype=f32)
            stale_recent = torch.zeros((n_b, 1), device=dev, dtype=torch.bool)
        else:
            u_style = torch.rand((n_b,), generator=gen, device=dev, dtype=f32)
            if self.history_kind == "random":
                use_prbs = torch.ones((n_b,), device=dev, dtype=torch.bool)
                is_confounded = torch.zeros((n_b,), device=dev, dtype=torch.bool)
                is_quiet = torch.zeros((n_b,), device=dev, dtype=torch.bool)
            elif self.history_kind == "pi":
                use_prbs = torch.zeros((n_b,), device=dev, dtype=torch.bool)
                is_confounded = torch.zeros((n_b,), device=dev, dtype=torch.bool)
                is_quiet = torch.zeros((n_b,), device=dev, dtype=torch.bool)
            elif self.history_kind == "confounded_pi":
                # Tight incumbent PI fighting unmeasured load disturbances (zero PRBS -> genuine reverse-correlation confounding!).
                use_prbs = torch.zeros((n_b,), device=dev, dtype=torch.bool)
                is_confounded = torch.ones((n_b,), device=dev, dtype=torch.bool)
                is_quiet = torch.zeros((n_b,), device=dev, dtype=torch.bool)
            else:
                # mixed: 45% PRBS+LQR, 20% gentle PI+LQR, 20% confounded_pi, 15% quiet
                use_prbs = u_style < 0.45
                is_confounded = (u_style >= 0.65) & (u_style < 0.85)
                is_quiet = u_style >= 0.85
            prbs_amp = torch.where(
                use_prbs,
                0.08 + 0.12 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32),
                torch.zeros((n_b,), device=dev, dtype=f32),
            )[:, None]
            # Scale PRBS modestly on open-loop unstable units so causal excitation stays live.
            prbs_amp = torch.where(is_unstable[:, None], 0.55 * prbs_amp, prbs_amp)
            kp_gentle = 0.08 + 0.10 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32)
            ki_gentle = 0.010 + 0.020 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32)
            kp_tight = 0.42 + 0.40 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32)
            ki_tight = 0.070 + 0.100 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32)
            kp_raw = torch.where(is_confounded, kp_tight, kp_gentle)
            ki_raw = torch.where(is_confounded, ki_tight, ki_gentle)
            kp_pre = torch.where(
                is_quiet | is_unstable,
                torch.zeros((n_b,), device=dev, dtype=f32),
                kp_raw,
            )[:, None]
            ki_pre = torch.where(
                is_quiet | is_unstable,
                torch.zeros((n_b,), device=dev, dtype=f32),
                ki_raw,
            )[:, None]
            if bool(getattr(self, "archive_regime_shift", False)) and self.archive_k >= 1:
                # Keep recent window calm so multi-segment ProcessBatch transitions in archive chunks govern handover!
                stale_recent = torch.ones((n_b, 1), device=dev, dtype=torch.bool)
                prbs_amp = torch.where(
                    (prbs_amp <= 0.0) & (~is_confounded[:, None]),
                    torch.full_like(prbs_amp, 0.14),
                    prbs_amp,
                )
            else:
                stale_recent = (
                    (torch.rand((n_b, 1), generator=gen, device=dev, dtype=f32) < 0.25)
                    if self.archive_k >= 1
                    else torch.zeros((n_b, 1), device=dev, dtype=torch.bool)
                )

        # Pre-generate piecewise-constant PRBS nudges so every MV excites causally.
        hold_len = 8
        n_blk = (w_pre + hold_len - 1) // hold_len
        prbs_blocks = (2.0 * torch.rand((n_b, n_blk, m), generator=gen, device=dev, dtype=f32) - 1.0)
        prbs_seq = prbs_blocks.repeat_interleave(hold_len, dim=1)[:, :w_pre] * prbs_amp[:, None, :]
        if self.archive_k >= 1:
            # Optionally quieten the recent window so archive recall carries identification evidence.
            recent_start = w_pre - self.window
            prbs_seq[:, recent_start:] = torch.where(
                stale_recent[:, None, :],
                torch.zeros_like(prbs_seq[:, recent_start:]),
                prbs_seq[:, recent_start:],
            )

        full_hist = torch.empty((n_b, w_pre + 1, c + m, F_REC), device=dev, dtype=f32)
        # Single hflash_observe per tick (prior_mode == "none" is enforced inside _build_prior at is_last).
        obs_cur = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
        (
            row0,
            frame_st,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            _,
            _,
            _,
            _,
        ) = self._encode_obs(
            obs_cur,
            zero_req,
            is_cold_start=True,
            frame_state=frame_st,
            batch=batch,
            state=st,
        )
        full_hist[:, 0] = row0

        # Optional incremental PI overlay on open-loop stable units.
        use_pi_overlay = (not calm_fallback) and bool(((kp_pre > 0) | (ki_pre > 0)).any().item())
        if use_pi_overlay:
            pair_w = obs_cur["pairing"].to(device=dev, dtype=f32) * obs_cur["gain_sign"].to(
                device=dev, dtype=f32
            )[:, None, :]
            pair_norm = pair_w.abs().sum(dim=1).clamp_min(1.0)
            prev_sig = torch.zeros((n_b, m), device=dev, dtype=f32)
        else:
            pair_w = None
            pair_norm = None
            prev_sig = None

        for k in range(w_pre):
            if has_mech and k_lqr is not None and x0_all is not None and xs_all is not None:
                dx = (st.mx.to(device=dev, dtype=f32) - x0_all) / xs_all
                u_des = (u0_canon - (k_lqr @ dx.unsqueeze(-1)).squeeze(-1)).clamp(0.05, 0.95)
                u_lqr = _permute_mv(
                    ((u_des - st.u.to(device=dev, dtype=f32)) / slew_canon).clamp(-0.85, 0.85),
                    batch.mv_perm,
                )
            else:
                u_lqr = zero_req

            if calm_fallback:
                u_act = u_lqr
            else:
                u_cmd = u_lqr + prbs_seq[:, k]
                if use_pi_overlay and pair_w is not None and pair_norm is not None and prev_sig is not None:
                    cv_val_p = obs_cur["cv_value"].to(device=dev, dtype=f32)
                    cv_m_p = obs_cur["cv_mask"].to(device=dev, dtype=f32)
                    cv_trk_p = obs_cur["cv_is_tracked"].to(device=dev, dtype=f32)
                    cv_kn_p = obs_cur["cv_known"].to(device=dev, dtype=f32)
                    err_cv = (-cv_val_p) * cv_m_p * cv_trk_p * cv_kn_p
                    sig = (err_cv[:, :, None] * pair_w).sum(dim=1) / pair_norm
                    u_pi = (kp_pre * (sig - prev_sig) + ki_pre * sig).clamp(-0.45, 0.45)
                    prev_sig = sig
                    u_cmd = u_cmd + u_pi
                u_act = u_cmd.clamp(-0.90, 0.90)

            alive_pre_m = (~(st.tripped | st.fail))[:, None]
            u_act = u_act * write_auth * alive_pre_m.to(f32)
            u_pre_canon = st.u
            u_act_clipped = _clip_sent_prev_req(
                batch, u_pre_canon, k, u_act, (write_auth > 0.5) & alive_pre_m, state=st
            )

            step_u = u_act_clipped if batch.wiring_spec is not None else u_act
            st, _ = hflash_step(batch, st, step_u, k, guard_mode=self.guard_mode, calm=use_calm, unpermute=True)
            obs_cur = hflash_observe(batch, st, k + 1, units="normalized", unpaired=False)
            is_last = k == w_pre - 1
            (
                row_k,
                frame_st,
                val_norm,
                ref_cv,
                q_norm,
                ach_norm,
                write_auth,
                zmask_cv,
                rate_norm,
                _,
                spec_t,
                prior_t,
                dt_out,
            ) = self._encode_obs(
                obs_cur,
                u_act_clipped,
                is_cold_start=False,
                frame_state=frame_st,
                prior_mask=prior_mask,
                compute_static=is_last,
                batch=batch,
                state=st,
            )
            full_hist[:, k + 1] = row_k

        assert spec_t is not None and prior_t is not None and dt_out is not None
        return (
            st,
            full_hist,
            frame_st,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            spec_t,
            prior_t,
            dt_out,
        )

    @torch.no_grad()
    def _build_prehistory(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build causal prehistory with selective calm fallback if any unit trips pre-takeover."""
        gen = torch.Generator(device=self._sim_dev).manual_seed((self.seed * 6364136223846793005 + 1442695040888963407) & ((1 << 63) - 1))
        (
            st,
            full_hist,
            frame_st,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            spec_t,
            prior_t,
            dt_out,
        ) = self._warmup_batch(self._batch, gen, calm_fallback=False)

        # If any episode tripped during noisy PRBS prehistory, cleanly re-warm ONLY those
        # episodes with calm LQR so RL rollouts start live and physically continuous.
        # Record all pre-takeover failure & recovery diagnostics explicitly (#424); NEVER
        # silently clear `dead` bits on units that remain failed after fallback.
        bad_pre = st.tripped | st.fail
        self.pre_failed_initial: int = int(bad_pre.sum().item())
        self.pre_initial_tripped: int = int(st.tripped.sum().item())
        self.pre_initial_fail: int = int(st.fail.sum().item())
        if bool(bad_pre.any().item()):
            bad_idx = bad_pre.nonzero().flatten()
            sub_batch = self._batch.select_units(bad_idx)
            gen_fb = torch.Generator(device=self._sim_dev).manual_seed((self.seed + 918273) & ((1 << 63) - 1))
            (
                st_fb,
                hist_fb,
                frame_fb,
                val_fb,
                ref_fb,
                q_fb,
                ach_fb,
                auth_fb,
                zm_fb,
                rate_fb,
                spec_fb,
                prior_fb,
                dt_fb,
            ) = self._warmup_batch(sub_batch, gen_fb, calm_fallback=True)
            # Merge recovered units back into state & tensors (including optional `wiring_state`).
            merged_fields = {}
            for f in dataclass_fields(st):
                if f.name == "wiring_state":
                    continue
                v_all = getattr(st, f.name)
                v_fb = getattr(st_fb, f.name)
                if v_all is None:
                    merged_fields[f.name] = None
                else:
                    v_new = v_all.clone()
                    v_new[bad_idx] = v_fb
                    merged_fields[f.name] = v_new
            ws_all = getattr(st, "wiring_state", None)
            ws_fb = getattr(st_fb, "wiring_state", None)
            if ws_all is not None and ws_fb is not None:
                fb_map = torch.zeros(self.b, device=self._sim_dev, dtype=torch.long)
                fb_map[bad_idx] = torch.arange(int(bad_idx.numel()), device=self._sim_dev, dtype=torch.long)
                ws_fb_full = ws_fb.select_units(fb_map)
                ws_merged = ws_fb_full.where(bad_pre, ws_all)
                st = SimState(**merged_fields, wiring_state=ws_merged)
            else:
                st = SimState(**merged_fields, wiring_state=ws_all)
            full_hist[bad_idx] = hist_fb
            for fk in frame_st:
                frame_st[fk][bad_idx] = frame_fb[fk]
            val_norm[bad_idx] = val_fb
            ref_cv[bad_idx] = ref_fb
            q_norm[bad_idx] = q_fb
            ach_norm[bad_idx] = ach_fb
            write_auth[bad_idx] = auth_fb
            zmask_cv[bad_idx] = zm_fb
            rate_norm[bad_idx] = rate_fb
            spec_t[bad_idx] = spec_fb
            prior_t[bad_idx] = prior_fb
            dt_out[bad_idx] = dt_fb

        still_bad = st.tripped | st.fail
        self.pre_dead_count: int = int(still_bad.sum().item())
        self.pre_dead_tripped: int = int(st.tripped.sum().item())
        self.pre_dead_fail: int = int(st.fail.sum().item())
        self.pre_recovered_count: int = int(self.pre_failed_initial - self.pre_dead_count)

        self._state = st
        self._sim_k = self.w
        self._cv_tol0 = frame_st["cv_tol0"]
        self._cv_tol0_init = frame_st["cv_tol0_init"]
        self._cum_tgt_shift = frame_st["cum_tgt_shift"]
        self._os_val_prev = frame_st["os_val_prev"]
        self._os_bound_prev = frame_st["os_bound_prev"]
        self._os_init = frame_st["os_init"]
        self._mv_slew_nom0 = frame_st["mv_slew_nom0"]
        self._mv_pos_f0 = frame_st["mv_pos_f0"]
        self._mv_norm_init = frame_st["mv_norm_init"]

        out_dev = self._out_dev
        self.y = val_norm.to(device=out_dev, dtype=torch.float32)
        self.target = ref_cv.to(device=out_dev, dtype=torch.float32)
        self.q = q_norm.to(device=out_dev, dtype=torch.float32)
        self.a = ach_norm.to(device=out_dev, dtype=torch.float32)
        self.mob = write_auth.to(device=out_dev, dtype=torch.float32)
        self.zmask = zmask_cv.to(device=out_dev, dtype=torch.float32)
        self.rate = rate_norm.to(device=out_dev, dtype=torch.float32)
        self.dead = still_bad.to(device=out_dev, dtype=torch.bool)
        self.pre_dead_mask = self.dead.clone()
        return full_hist, spec_t, prior_t, dt_out

    def to(self, device: Any) -> "HflashPretrainArena":
        """Move a CPU-prefetched arena (ProcessBatch, SimState, and all tensor buffers) onto `device` in-place."""
        out_dev = torch.device(device)
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")
        if self._sim_dev == sim_dev and self._out_dev == out_dev:
            return self
        self._batch = self._batch.to(sim_dev)
        self._state = self._state.to(sim_dev)
        self._sim_dev = sim_dev
        self._out_dev = out_dev
        self.dev = device
        sim_attrs = {
            "_cv_tol0",
            "_cv_tol0_init",
            "_cum_tgt_shift",
            "_os_val_prev",
            "_os_bound_prev",
            "_os_init",
            "_mv_slew_nom0",
            "_mv_pos_f0",
            "_mv_norm_init",
            "_cached_same_dim_pub",
            "_sh_pre_dead",
            "_sh_cap_sched",
            "_sh_cap_regime",
            "_sh_cap_k0",
            "_sh_cap_end",
            "_sh_flt_sched",
            "_sh_flt_regime",
            "_sh_flt_k0",
            "_sh_flt_end",
            "_sh_ever_live_step",
            "_sh_ever_writable",
            "_sh_ever_infeasible",
            "_sh_ever_proc_trip",
            "_sh_ever_num_fail",
            "_sh_cap_triggered",
            "_sh_cap_writable",
            "_sh_cap_infeasible",
            "_sh_cap_obs_release",
            "_sh_cap_rec_streak",
            "_sh_cap_rec_max_streak",
            "_sh_flt_triggered",
            "_sh_flt_writable",
            "_sh_flt_infeasible",
            "_sh_flt_obs_release",
            "_sh_flt_rec_streak",
            "_sh_flt_rec_max_streak",
        }
        pin_for_cuda = (out_dev.type == "cuda" or sim_dev.type == "cuda") and torch.cuda.is_available()
        for name, val in list(vars(self).items()):
            if isinstance(val, torch.Tensor):
                target_d = sim_dev if (name in sim_attrs or name.startswith("_sh_")) else out_dev
                if target_d.type == "cuda" and val.device.type == "cpu":
                    if pin_for_cuda and val.numel() >= 1024 and not val.is_pinned():
                        try:
                            val = val.pin_memory()
                        except RuntimeError:
                            pass
                    setattr(self, name, val.to(device=target_d, non_blocking=True))
                else:
                    setattr(self, name, val.to(device=target_d, non_blocking=(target_d.type == "cuda")))
        hf_base = getattr(self, "_handover_wiring_factual", None)
        if isinstance(hf_base, dict):
            self._handover_wiring_factual = {
                k: v.to(device=sim_dev, non_blocking=(sim_dev.type == "cuda")) if isinstance(v, torch.Tensor) else v
                for k, v in hf_base.items()
            }
        return self

    def fork(self, groups: int) -> None:
        """Clone `ProcessBatch`, `SimState`, and all batched tensors across `groups` sibling forks.

        Preserves bit-identical exogenous disturbances, sensor noise (via per-unit SplitMix64
        seeds in `ProcessBatch.select_units`), and mechanistic ODE states across siblings while
        allowing independent action trajectories to diverge cleanly.
        """
        g = int(groups)
        if g < 1:
            raise ValueError(f"groups must be >= 1, got {groups}")
        if g == 1:
            return
        if self.groups != 1:
            raise ValueError("one fork per context")

        idx = torch.arange(self.b, device=self._sim_dev, dtype=torch.long).repeat_interleave(g)
        self._batch = self._batch.select_units(idx)
        self._state = _fork_sim_state(self._state, g)

        for name, val in list(vars(self).items()):
            if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == self.b:
                setattr(self, name, val.repeat_interleave(g, dim=0).clone())
        hf_base = getattr(self, "_handover_wiring_factual", None)
        if isinstance(hf_base, dict):
            self._handover_wiring_factual = {
                k: (
                    v.repeat_interleave(g, dim=0).clone()
                    if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == self.b
                    else v
                )
                for k, v in hf_base.items()
            }
        self.groups = g

    @torch.no_grad()
    def sync_wiring_authority(self) -> None:
        """Refresh pre-step `remote_auth`, `mob`, and observation col 8 after mutating `wiring_state` (#558)."""
        if getattr(self._batch, "wiring_spec", None) is None:
            return
        if getattr(self._state, "wiring_state", None) is None:
            return
        obs_now = hflash_observe(
            self._batch, self._state, self._sim_k, units="normalized", unpaired=False
        )
        sim_dev = self._sim_dev
        out_dev = self._out_dev
        f64 = torch.float64
        f32 = torch.float32
        use_wp = (
            obs_now.get("mv_write_point_lo") is not None
            and obs_now.get("mv_write_point_hi") is not None
            and obs_now.get("mv_write_point_slew") is not None
        )
        mv_lo = obs_now["mv_write_point_lo" if use_wp else "mv_lo"].to(device=sim_dev, dtype=f64)
        mv_hi = obs_now["mv_write_point_hi" if use_wp else "mv_hi"].to(device=sim_dev, dtype=f64)
        mv_slew = obs_now["mv_write_point_slew" if use_wp else "mv_slew"].to(device=sim_dev, dtype=f64)
        mv_mask = obs_now["mv_mask"].to(device=sim_dev, dtype=f64)
        active_mv = mv_mask > 0.5
        pinned = ((mv_hi - mv_lo).clamp_min(0.0) <= 1e-9) | (mv_slew <= 1e-9)
        mv_movable = active_mv & (~pinned)
        mv_lim_raw = obs_now.get("mv_lim_conflict")
        lim_conflict = (
            mv_lim_raw.to(device=sim_dev, dtype=f64)
            if mv_lim_raw is not None
            else torch.zeros_like(mv_mask)
        )
        write_auth = mv_movable.to(f64) * (1.0 - lim_conflict).clamp(0.0, 1.0)
        mv_w_auth_raw = obs_now.get("mv_write_auth")
        if mv_w_auth_raw is not None:
            write_auth = write_auth * mv_w_auth_raw.to(device=sim_dev, dtype=f64).clamp(0.0, 1.0)
        write_window = write_auth
        mv_issue_raw = obs_now.get("mv_issue_eligible")
        if mv_issue_raw is not None:
            write_window = write_auth * (mv_issue_raw.to(device=sim_dev, dtype=f64) > 0.5).to(f64)
        else:
            mv_w_win_raw = obs_now.get("mv_write_window_open")
            if mv_w_win_raw is not None:
                write_window = write_auth * (mv_w_win_raw.to(device=sim_dev, dtype=f64) > 0.5).to(f64)
        wa_out = write_auth.to(device=out_dev, dtype=f32)
        ww_out = write_window.to(device=out_dev, dtype=f32)
        mv_conf_raw = obs_now.get("mv_confirmed")
        conf_out = (
            (mv_conf_raw.to(device=sim_dev, dtype=f64) * mv_mask).to(device=out_dev, dtype=f32)
            if mv_conf_raw is not None
            else None
        )
        self.remote_auth = wa_out
        self.mob = ww_out
        self.snap[:, self.c :, 8] = wa_out
        if conf_out is not None:
            self.snap[:, self.c :, 7] = conf_out
        if self.time == 0 and self.history_kind == "cold_start":
            self.hist[:, :, self.c :, 8] = wa_out[:, None, :]
            if conf_out is not None:
                self.hist[:, :, self.c :, 7] = conf_out[:, None, :]
        elif self.hist.ndim == 4 and self.hist.shape[1] >= 1:
            self.hist[:, -1, self.c :, 8] = wa_out
            if conf_out is not None:
                self.hist[:, -1, self.c :, 7] = conf_out

    @torch.no_grad()
    def set_remote_auth(
        self,
        mv_idx: int,
        authorized: Union[bool, torch.Tensor],
        *,
        unit_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    ) -> None:
        """Update `wiring_state` remote authorization mid-episode (canonical `mv_idx`) and sync pre-step obs."""
        from hflash.wiring import set_remote_auth as _hf_set_remote_auth

        self._state = _hf_set_remote_auth(self._state, mv_idx, authorized, unit_idx=unit_idx)
        self.sync_wiring_authority()

    @torch.no_grad()
    def set_local_manual(
        self,
        mv_idx: int,
        local_manual: Union[bool, torch.Tensor],
        *,
        unit_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    ) -> None:
        """Update `wiring_state` local manual override mid-episode (canonical `mv_idx`) and sync pre-step obs."""
        from hflash.wiring import set_local_manual as _hf_set_local_manual

        self._state = _hf_set_local_manual(self._state, mv_idx, local_manual, unit_idx=unit_idx)
        self.sync_wiring_authority()

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one mechanistic ODE control step and return `(cost, metrics)` in FP32."""
        sim_dev = self._sim_dev
        out_dev = self._out_dev
        f32 = torch.float32

        act = action.to(device=sim_dev, dtype=f32).clamp(-1.0, 1.0)
        dead_sim = self.dead.to(device=sim_dev, dtype=torch.bool)
        mob_sim = self.mob.to(device=sim_dev, dtype=f32)
        remote_auth_pre_sim = getattr(self, "remote_auth", self.mob).to(device=sim_dev, dtype=f32)
        w_auth_pre = _wiring_pre_step_auth_pub(self._batch, self._state, device=sim_dev, dtype=f32)
        if w_auth_pre is not None:
            mob_sim = mob_sim * w_auth_pre
            remote_auth_pre_sim = remote_auth_pre_sim * w_auth_pre
        w_win_pre = _wiring_pre_step_window_pub(self._batch, self._sim_k, device=sim_dev, dtype=f32)
        if w_win_pre is not None:
            mob_sim = mob_sim * w_win_pre
        active = (~dead_sim).to(f32)
        req = act * active[:, None] * mob_sim

        u0 = self._state.u
        xv0 = self._state.xv
        sp_pre = self._state.target.clone()
        ws_before = getattr(self._state, "wiring_state", None)
        eff_sp_before = (
            ws_before.effective_sp.to(device=sim_dev, dtype=torch.float64).clone()
            if ws_before is not None
            else None
        )

        seg = self._batch.seg_at(self._sim_k)
        task_cur = self._batch.task(seg, self._sim_k)
        sent_clipped = _clip_sent_prev_req(
            self._batch,
            u0,
            self._sim_k,
            req,
            (mob_sim > 0.5) & (~dead_sim)[:, None],
            task_pre=task_cur,
            state=self._state,
        )
        # On wired batches (`wiring_spec is not None`), execute the exact limit-clipped move
        # matching `AIOM4PublicController` and `ControlV1Session` (`aio.control/v1`, #558),
        # preventing direct-actuator `drive_cmd` windup past `[u_lo, u_hi]` and aligning cascade
        # saturation behavior across all 3 entrypoints; unwired batches remain 100% bit-identical.
        step_req = sent_clipped if self._batch.wiring_spec is not None else req

        new_st, out = hflash_step(
            self._batch,
            self._state,
            step_req,
            self._sim_k,
            guard_mode=self.guard_mode,
            calm=bool(getattr(self, "quiet", False)),
            unpermute=True,
        )
        self._state = new_st
        self._sim_k += 1
        self.time += 1

        # Compute clean Field-scaled control cost & 6-metric / 8-metric outputs.
        bc = self._batch.c
        trk_mask = bc["trk"].to(f32)
        zon_mask = bc["zon"].to(f32)
        ctrl_mask = (trk_mask + zon_mask).clamp(0.0, 1.0)
        n_ctrl = ctrl_mask.sum(dim=1).clamp_min(1.0)
        cvw = task_cur["cvw"].to(f32)
        mvm = bc["mvm"].to(f32)
        n_mv = mvm.sum(dim=1).clamp_min(1.0)
        slew_nom = bc["slew"].to(f32).clamp_min(1e-6)

        e_trk = (out.erc.to(f32) * _BAND_TO_FIELD) * trk_mask
        # Reuse Hflash `out.viol` across all controlled non-DV CVs (`ctrl_mask`): bit-identical to
        # `zon_mask` when `preserve_track_limits=False` (`out.viol == 0` on tracked CVs), and penalizes
        # tracked-CV operating-limit breaches cleanly when `preserve_track_limits=True` (#554).
        e_zon = (out.viol.to(f32) * _BAND_TO_FIELD) * ctrl_mask
        trk_term = (_huber_sq(e_trk, _HUBER_DELTA) * cvw).sum(dim=1) / n_ctrl
        zon_term = (10.0 * _huber_sq(e_zon, _HUBER_DELTA)).sum(dim=1) / n_ctrl

        du_cmd = (new_st.u - u0).abs().to(f32) * mvm
        dxv_act = (new_st.xv - xv0).abs().to(f32) * mvm
        travel_frac = dxv_act / slew_nom
        cmd_frac = du_cmd / slew_nom

        travel_pen = 0.0012 * travel_frac.square().sum(dim=1) / n_mv
        cmd_pen = 0.0005 * cmd_frac.sum(dim=1) / n_mv

        loss = trk_term + zon_term + travel_pen + cmd_pen

        raw_bad = (out.trip | out.fail).to(torch.bool)
        num_fail_now = (out.fail.to(torch.bool)) | (~torch.isfinite(loss))
        bad = raw_bad | num_fail_now
        newtrip = bad & (~dead_sim)
        new_num_fail = num_fail_now & (~dead_sim)
        new_proc_trip = (out.trip.to(torch.bool) & (~num_fail_now)) & (~dead_sim)
        dead_next = dead_sim | bad

        raw_op = torch.nan_to_num(loss * active, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * newtrip.to(f32) + 3.0 * dead_next.to(f32)
        cost = loss * active + post_ev
        cost = torch.nan_to_num(cost, nan=3.0, posinf=3.0, neginf=0.0)

        # Scaled travel in [-1, 1] normalized span (2 * [0, 1] travel) matching Field's metric scale.
        travel_span = (2.0 * dxv_act).sum(dim=1)
        cmd_span = (2.0 * du_cmd).sum(dim=1)
        iae_val = (e_trk.abs() + e_zon.abs()).sum(dim=1) / n_ctrl
        # Separate reachable/delayed-reference margin (~out.outside) from true current-order compliance
        # using pre-step target `sp_pre`, `bandf`, and true task `lo`/`hi` (NEVER display-padded `plo`/`phi`; #507).
        reach_in_band_val = ((~out.outside).to(f32) * ctrl_mask).sum(dim=1) / n_ctrl
        reach_all_ok = ((~out.outside) | (ctrl_mask <= 0.5)).all(dim=1)
        self.last_reachable_ref_in_band_frac = torch.nan_to_num(reach_in_band_val * active, nan=0.0, posinf=0.0, neginf=0.0)
        self.last_reachable_ref_all_in_band = (reach_all_ok.to(f32)) * active

        trk_b = bc["trk"] > 0
        zon_b = bc["zon"] > 0
        bandf_b = bc["bandf"].to(f32)
        yt_cur = new_st.yt.to(f32)
        lo_cur = task_cur["lo"].to(f32)
        hi_cur = task_cur["hi"].to(f32)
        has_lo_ord = zon_b | (trk_b & (lo_cur > -5e5))
        has_hi_ord = zon_b | (trk_b & (hi_cur < 5e5))
        ord_tv = trk_b & ((yt_cur - sp_pre.to(f32)).abs() > bandf_b)
        ord_zv = (has_lo_ord & (yt_cur < lo_cur)) | (has_hi_ord & (yt_cur > hi_cur))
        ord_ok = ~(ord_tv | ord_zv)
        spec_all_ok = ord_ok.all(dim=1)
        in_band_val = (ord_ok.to(f32) * ctrl_mask).sum(dim=1) / n_ctrl
        self.last_spec_in_band_frac = torch.nan_to_num(in_band_val * active, nan=0.0, posinf=0.0, neginf=0.0)
        self.last_spec_all_in_band = (spec_all_ok.to(f32)) * active

        metrics = torch.stack(
            (
                iae_val * active,
                travel_span * active,
                newtrip.to(f32),
                active,
                in_band_val * active,
                cmd_span * active,
            ),
            dim=-1,
        )
        metrics = torch.nan_to_num(metrics, nan=0.0, posinf=0.0, neginf=0.0)

        # Constraint violation, economic cost & explicit event-taxonomy attributes (#437, #554).
        # Reuses Hflash `out.viol` across all controlled non-DV CVs (`ctrl_mask`); bit-identical to
        # `zon_mask` when `preserve_track_limits=False` (`out.viol == 0` on tracked CVs) and tracks
        # every Hflash `out.viol > 0` tracked-CV bound breach when `preserve_track_limits=True`.
        max_viol = (out.viol.to(f32) * _BAND_TO_FIELD * ctrl_mask).amax(dim=1) * active
        trk_viol = (out.viol.to(f32) * trk_mask).amax(dim=1) > 0.0
        any_viol = ((max_viol > 1e-6) | trk_viol | bad) & (~dead_sim)
        econ_cost = torch.zeros_like(max_viol)

        self._update_shadow_event_tracking(
            k=self._sim_k - 1,
            task_cur=task_cur,
            new_st=new_st,
            out=out,
            trk_mask=trk_mask,
            zon_mask=zon_mask,
            n_ctrl=n_ctrl,
            mob_sim=mob_sim,
            dead_sim=dead_sim,
            dead_next=dead_next,
            new_proc_trip=new_proc_trip,
            new_num_fail=new_num_fail,
            spec_all_ok=spec_all_ok,
            reach_all_ok=reach_all_ok,
            any_viol=any_viol,
        )
        self.last_new_process_trip = new_proc_trip.to(device=out_dev, dtype=f32)
        self.last_new_numeric_fail = new_num_fail.to(device=out_dev, dtype=f32)
        self.last_new_auth_exit = torch.zeros_like(self.last_new_process_trip)
        self.last_raw_op_cost = raw_op.to(device=out_dev, dtype=f32)
        self.last_post_event_cost = post_ev.to(device=out_dev, dtype=f32)
        self.last_trk_term = torch.nan_to_num(trk_term * active, nan=0.0, posinf=0.0, neginf=0.0).to(device=out_dev, dtype=f32)
        self.last_zon_term = torch.nan_to_num(zon_term * active, nan=0.0, posinf=0.0, neginf=0.0).to(device=out_dev, dtype=f32)
        self.last_travel_pen = torch.nan_to_num(travel_pen * active, nan=0.0, posinf=0.0, neginf=0.0).to(device=out_dev, dtype=f32)
        self.last_cmd_pen = torch.nan_to_num(cmd_pen * active, nan=0.0, posinf=0.0, neginf=0.0).to(device=out_dev, dtype=f32)

        mvm_pub = _permute_mv(mvm, self._batch.mv_perm)
        alive_pub = (~dead_sim)[:, None] & (mvm_pub > 0.5)
        remote_auth_pub = alive_pub & (remote_auth_pre_sim > 0.5)
        write_window_pub = alive_pub & (mob_sim > 0.5)
        lower_drive_delta_canon = ((new_st.u - u0).to(f32) / slew_nom) * mvm * active[:, None]
        lower_drive_delta_pub = _permute_mv(lower_drive_delta_canon, self._batch.mv_perm) * mvm_pub
        ws_after = getattr(new_st, "wiring_state", None)
        neg_ids = torch.full((self._batch.n, self.m), -1, device=sim_dev, dtype=torch.long)
        zero_ids = torch.zeros((self._batch.n, self.m), device=sim_dev, dtype=torch.long)
        if self._batch.wiring_spec is not None and ws_after is not None:
            from hflash.wiring import ROLE_OUTER_PI_SP

            wspec = self._batch.wiring_spec
            role_id_c = wspec.role_id.to(device=sim_dev)
            is_outer_c = (role_id_c == ROLE_OUTER_PI_SP) & (mvm > 0.5)
            adopted_mask_c = (
                ws_after.adopted_mask.to(device=sim_dev, dtype=torch.bool)
                & (mvm > 0.5)
                & (~dead_sim)[:, None]
            )
            eff_sp_after_f64 = ws_after.effective_sp.to(device=sim_dev, dtype=torch.float64)
            eff_sp_before_f64 = eff_sp_before if eff_sp_before is not None else eff_sp_after_f64
            eff_sp_delta_f64 = (
                (eff_sp_after_f64 - eff_sp_before_f64)
                * mvm.to(torch.float64)
                * active[:, None].to(torch.float64)
            )
            w_off = wspec.write_offset.to(device=sim_dev, dtype=torch.float64).abs()
            w_scl = wspec.write_scale.to(device=sim_dev, dtype=torch.float64).clamp_min(1e-12)
            roundtrip_eps = 4.0 * 1.1920929e-7 * (w_off / w_scl)
            eff_sp_delta_f64 = torch.where(
                eff_sp_delta_f64.abs() <= roundtrip_eps,
                torch.zeros_like(eff_sp_delta_f64),
                eff_sp_delta_f64,
            )
            eff_sp_delta_c = eff_sp_delta_f64.to(f32)
            sp_norm_delta_c = (eff_sp_delta_f64 / slew_nom.to(torch.float64)).to(f32)
            # Strictly separate upper-layer adopted command from lower-layer inner-PI valve travel (#558):
            # - outer_pi_sp channels: normalized effective SP increment masked by adopted_mask (0 when SP unchanged)
            # - direct_actuator / built_in_sp / unknown channels: realized actuator/SP delta masked by adopted_mask
            upper_cmd_c = torch.where(
                is_outer_c,
                sp_norm_delta_c,
                lower_drive_delta_canon,
            ) * adopted_mask_c.to(f32)
            upper_adopted_mask_pub = _permute_mv(adopted_mask_c, self._batch.mv_perm)
            upper_adopted_cmd_pub = _permute_mv(upper_cmd_c, self._batch.mv_perm) * mvm_pub
            eff_sp_pub = (
                _permute_mv(ws_after.effective_sp.to(device=sim_dev, dtype=f32), self._batch.mv_perm)
                * mvm_pub
            )
            eff_sp_delta_pub = _permute_mv(eff_sp_delta_c, self._batch.mv_perm) * mvm_pub

            pkt_sent_pub = (
                _permute_mv(ws_after.last_packet_sent.to(device=sim_dev, dtype=torch.bool), self._batch.mv_perm)
                & alive_pub
            )
            sent_req_id_pub = torch.where(
                pkt_sent_pub,
                _permute_mv(ws_after.last_sent_request_id.to(device=sim_dev, dtype=torch.long), self._batch.mv_perm),
                neg_ids,
            )
            sent_clipped_pub = (
                _permute_mv(ws_after.last_sent_clipped.to(device=sim_dev, dtype=torch.bool), self._batch.mv_perm)
                & pkt_sent_pub
            )
            settled_req_id_pub = torch.where(
                alive_pub,
                _permute_mv(ws_after.last_settled_request_id.to(device=sim_dev, dtype=torch.long), self._batch.mv_perm),
                neg_ids,
            )
            settled_status_pub = torch.where(
                alive_pub,
                _permute_mv(ws_after.last_settled_status.to(device=sim_dev, dtype=torch.long), self._batch.mv_perm),
                zero_ids,
            )
            settled_clipped_pub = (
                _permute_mv(ws_after.last_settled_clipped.to(device=sim_dev, dtype=torch.bool), self._batch.mv_perm)
                & alive_pub
            )
            in_flight_cnt_pub = torch.where(
                mvm_pub > 0.5,
                _permute_mv(ws_after.in_flight_count().to(device=sim_dev, dtype=torch.long), self._batch.mv_perm),
                zero_ids,
            )
        else:
            upper_adopted_mask_pub = write_window_pub
            upper_adopted_cmd_pub = lower_drive_delta_pub * (mob_sim > 0.5).to(f32)
            eff_sp_pub = torch.zeros_like(lower_drive_delta_pub)
            eff_sp_delta_pub = torch.zeros_like(lower_drive_delta_pub)
            pkt_sent_pub = torch.zeros_like(alive_pub)
            sent_req_id_pub = neg_ids
            sent_clipped_pub = torch.zeros_like(alive_pub)
            settled_req_id_pub = neg_ids
            settled_status_pub = zero_ids
            settled_clipped_pub = torch.zeros_like(alive_pub)
            in_flight_cnt_pub = zero_ids

        self.last_write_authority = (mob_sim * active[:, None]).to(device=out_dev, dtype=f32)
        self.last_remote_authorized = remote_auth_pub.to(device=out_dev, dtype=torch.bool)
        self.last_write_window_open = write_window_pub.to(device=out_dev, dtype=torch.bool)
        self.last_packet_sent = pkt_sent_pub.to(device=out_dev, dtype=torch.bool)
        self.last_sent_request_id = sent_req_id_pub.to(device=out_dev, dtype=torch.long)
        self.last_sent_clipped = sent_clipped_pub.to(device=out_dev, dtype=torch.bool)
        self.last_settled_request_id = settled_req_id_pub.to(device=out_dev, dtype=torch.long)
        self.last_settled_status = settled_status_pub.to(device=out_dev, dtype=torch.long)
        self.last_settled_clipped = settled_clipped_pub.to(device=out_dev, dtype=torch.bool)
        self.last_in_flight_count = in_flight_cnt_pub.to(device=out_dev, dtype=torch.long)
        self.last_requested_action = action.to(device=out_dev, dtype=f32).clone()
        self.last_sent_action = step_req.to(device=out_dev, dtype=f32).clone()
        upper_adopted_clean = torch.nan_to_num(upper_adopted_cmd_pub, nan=0.0, posinf=0.0, neginf=0.0).to(
            device=out_dev, dtype=f32
        )
        self.last_upper_adopted_command = upper_adopted_clean
        self.last_adopted_command = upper_adopted_clean.clone()
        self.last_upper_adopted_mask = upper_adopted_mask_pub.to(device=out_dev, dtype=torch.bool)
        self.last_effective_sp = torch.nan_to_num(eff_sp_pub, nan=0.0, posinf=0.0, neginf=0.0).to(
            device=out_dev, dtype=f32
        )
        self.last_effective_sp_delta = torch.nan_to_num(eff_sp_delta_pub, nan=0.0, posinf=0.0, neginf=0.0).to(
            device=out_dev, dtype=f32
        )
        self.last_lower_drive_delta = torch.nan_to_num(lower_drive_delta_pub, nan=0.0, posinf=0.0, neginf=0.0).to(
            device=out_dev, dtype=f32
        )
        self.last_inner_pv = _permute_cv(new_st.yt.to(f32), self._batch.row_perm).to(device=out_dev, dtype=f32)
        self.last_adopted_u = _permute_mv(new_st.u.to(f32), self._batch.mv_perm).to(device=out_dev, dtype=f32)
        self.last_achieved_xv = _permute_mv(new_st.xv.to(f32), self._batch.mv_perm).to(device=out_dev, dtype=f32)

        # Observe public state after step; update dynamic spec per tick to stay bit-aligned
        # with AIOM4PublicController across grade shifts & zone bound changes (#428), while
        # keeping static prior & dt immutable.
        obs_next = hflash_observe(
            self._batch,
            self._state,
            self._sim_k,
            units="normalized",
            unpaired=False,
        )
        cur_frame = dict(
            cv_tol0=self._cv_tol0,
            cv_tol0_init=self._cv_tol0_init,
            cum_tgt_shift=self._cum_tgt_shift,
            os_val_prev=self._os_val_prev,
            os_bound_prev=self._os_bound_prev,
            os_init=self._os_init,
            mv_slew_nom0=self._mv_slew_nom0,
            mv_pos_f0=self._mv_pos_f0,
            mv_norm_init=self._mv_norm_init,
        )
        (
            row_next,
            next_frame,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            _,
            spec_next,
            _,
            _,
        ) = self._encode_obs(
            obs_next,
            sent_clipped,
            is_cold_start=False,
            frame_state=cur_frame,
            compute_static=False,
            compute_spec=True,
            batch=self._batch,
            state=self._state,
        )
        self._cv_tol0 = next_frame["cv_tol0"]
        self._cv_tol0_init = next_frame["cv_tol0_init"]
        self._cum_tgt_shift = next_frame["cum_tgt_shift"]
        self._os_val_prev = next_frame["os_val_prev"]
        self._os_bound_prev = next_frame["os_bound_prev"]
        self._os_init = next_frame["os_init"]
        self._mv_slew_nom0 = next_frame["mv_slew_nom0"]
        self._mv_pos_f0 = next_frame["mv_pos_f0"]
        self._mv_norm_init = next_frame["mv_norm_init"]
        assert spec_next is not None

        self.snap = row_next.to(device=out_dev, dtype=f32)
        self.remote_auth = self.snap[:, self.c :, 8].clone()
        self.spec = spec_next.to(device=out_dev, dtype=f32)
        self.y = val_norm.to(device=out_dev, dtype=f32)
        self.target = ref_cv.to(device=out_dev, dtype=f32)
        self.q = q_norm.to(device=out_dev, dtype=f32)
        self.a = ach_norm.to(device=out_dev, dtype=f32)
        self.mob = write_auth.to(device=out_dev, dtype=f32)
        self.zmask = zmask_cv.to(device=out_dev, dtype=f32)
        self.rate = rate_norm.to(device=out_dev, dtype=f32)
        self.dead = dead_next.to(device=out_dev, dtype=torch.bool)
        self.last_max_viol = max_viol.to(device=out_dev, dtype=f32)
        self.last_any_viol = any_viol.to(device=out_dev, dtype=torch.bool)
        self.last_econ_cost = econ_cost.to(device=out_dev, dtype=f32)

        return cost.to(device=out_dev, dtype=f32), metrics.to(device=out_dev, dtype=f32)


HFLASH_LINEAR_TRAIN_SEED_MIN: int = 10_000_000
HFLASH_LINEAR_TRAIN_SEED_MAX: int = 800_000_000

HFLASH_LINEAR_MIXTURES: tuple[str, ...] = (
    "full_curriculum",
    "hard_frontier",
    "stress_ftc",
    "nodiff_curriculum",
    "universal_v3",
)

# 3 structurally distinct linear mother families held out during #502 2x2 causal ablation
# to verify unseen mother-family generalization (zero training exposure).
ABLATE_HOLDOUT_LINEAR_FAMILIES: tuple[str, ...] = (
    "ill_conditioned_rga",
    "split_range_cascade",
    "async_lab_fouling",
)


def _filter_linear_mixture(
    mix_spec: Union[str, dict[str, float]],
    exclude_families: Sequence[str],
) -> Union[str, dict[str, float]]:
    from hflash.plants.prior import validate_mixture

    raw_w, _, _ = validate_mixture(mix_spec)
    excl = frozenset(str(x) for x in exclude_families if str(x).strip())
    if not excl:
        return mix_spec
    kept = {fam: float(w) for fam, w in raw_w.items() if fam not in excl and float(w) > 0.0}
    if not kept:
        raise ValueError(f"exclude_families={sorted(excl)} removed every family from mixture {mix_spec!r}")
    tot = sum(kept.values())
    out = {fam: w / tot for fam, w in kept.items()}
    assert not (set(out) & excl)
    return out


def sample_random_linear_menu(
    seed: int,
    *,
    exclude_families: Sequence[str] = (),
) -> tuple[HflashMenu, dict[str, Any]]:
    """Sample a randomized disturbance/fault/wear `Menu` & coupling regime strictly wider than exam presets.

    Constitution Red Line #2: training distributions span wider & harsher continuous intervals than
    any frozen benchmark or sealed blind audit preset — never copying exam hyperparameters.
    """
    import random

    rng = random.Random((int(seed) * 0x9E3779B97F4A7C15 + 0x4545A10) & ((1 << 63) - 1))
    menu = HflashMenu(
        rate=tuple(round(rng.uniform(0.50, 2.30), 4) for _ in range(5)),
        pace=round(rng.uniform(0.65, 1.80), 4),
        move=round(rng.uniform(0.65, 2.20), 4),
        step=round(rng.uniform(0.65, 2.20), 4),
        proc=round(rng.uniform(0.65, 2.20), 4),
        wander=round(rng.uniform(0.65, 2.40), 4),
        turn=round(rng.uniform(0.0, 0.50), 4),
        joint=round(rng.uniform(0.0, 0.50), 4),
        pulse=round(rng.uniform(0.0, 0.50), 4),
        exc=round(rng.uniform(0.15, 0.55), 4),
        heavy=round(rng.uniform(0.0, 2.20), 4),
        shift=round(rng.uniform(0.0, 2.20), 4),
    )
    # 45% named broad Hflash curriculum mixtures, 25% balanced all-14 universal mixture
    # (explicitly covering family #13 `constraint_conflict_cascade`), 30% Dirichlet across all 14 families.
    u_mix = rng.random()
    if u_mix < 0.45:
        mix_spec: Union[str, dict[str, float]] = rng.choice(HFLASH_LINEAR_MIXTURES)
    elif u_mix < 0.70:
        mix_spec = {
            "standard_v2": 0.14,
            "grade_transition": 0.11,
            "step_load_shock": 0.07,
            "boundary_park": 0.06,
            "multi_fault_stress": 0.11,
            "strong_nonlinear": 0.06,
            "long_delay_rhp": 0.10,
            "turndown": 0.04,
            "periodic_disturbance": 0.04,
            "ill_conditioned_rga": 0.09,
            "split_range_cascade": 0.04,
            "async_lab_fouling": 0.05,
            "safety_trip_unstable": 0.04,
            "constraint_conflict_cascade": 0.05,
        }
    else:
        raw_w = [rng.gammavariate(0.8, 1.0) for _ in HFLASH_LINEAR_FAMILIES]
        tot_w = sum(raw_w)
        mix_spec = {fam: w / tot_w for fam, w in zip(HFLASH_LINEAR_FAMILIES, raw_w)}
    mix_spec = _filter_linear_mixture(mix_spec, exclude_families)
    meta = dict(
        mixture=mix_spec,
        faults=round(rng.uniform(0.0, 0.85), 4),
        stock_p=round(rng.uniform(0.0, 0.75), 4),
        iz_p=round(rng.uniform(0.0, 0.75), 4),
        blind=bool(rng.random() < 0.20),
        exclude_families=tuple(str(x) for x in exclude_families),
    )
    return menu, meta


class HflashLinearArena(HflashPretrainArena):
    """GPU-batched M.4 direct-RL adapter over Hflash's 14 general linear MIMO families (`hflash.build`).

    Bridges coupled mass-conserving inventories (`stock_p`), integrating zones (`iz_p`),
    harsh stiction/wear/drift/fault menus, arbitrary rectangular `(ncv, nmv)` topologies,
    paired/unpaired graphs, and both historical-takeover & exact `t=0` cold-start rollouts
    into M.4's public observation and RLOO contract with zero train-eval covariate shift.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        dims: Union[str, Sequence[int]],
        seed: int,
        device: Any,
        steps: int,
        prior: str = "full",
        history: str = "cold_start",
        mask_history: bool = False,
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        permute_slots: bool = True,
        nseg: Optional[int] = None,
        family: Optional[str] = None,
        mixture: Optional[Union[str, dict[str, float]]] = None,
        faults: Optional[float] = None,
        stock_p: Optional[float] = None,
        iz_p: Optional[float] = None,
        blind: Optional[bool] = None,
        quiet: bool = False,
        dv_sens_delay_max: int = 0,
        family_opts: Optional[dict[str, Any]] = None,
        wrong_archive_prob: float = 0.0,
        archive_regime_shift: bool = False,
        menu: Optional[HflashMenu] = None,
        exclude_families: Sequence[str] = (),
        allow_eval_seed: bool = False,
        event_phase_mode: Optional[str] = None,
        plan_steps: Optional[int] = None,
        fixed_nseg: Optional[int] = None,
        independent_readback: bool = False,
        independent_readback_modes: Optional[Sequence[str]] = None,
        work_order_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not allow_eval_seed and not (HFLASH_LINEAR_TRAIN_SEED_MIN <= int(seed) < HFLASH_LINEAR_TRAIN_SEED_MAX):
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION: HflashLinearArena training seed must be in "
                f"[{HFLASH_LINEAR_TRAIN_SEED_MIN}, {HFLASH_LINEAR_TRAIN_SEED_MAX}) "
                f"([10_000_000, 799_999_999] inclusive), got {seed} "
                f"(pass allow_eval_seed=True strictly for isolated eval/dev/unit tests)"
            )
        if prior not in ("full", "primary", "primary_only", "mixed", "none"):
            raise ValueError(
                f"Unsupported prior={prior!r}; expected one of ('full', 'primary', 'primary_only', 'mixed', 'none')"
            )
        if history not in ("mixed", "random", "pi", "confounded_pi", "quiet", "cold_start", "masked_history"):
            raise ValueError(
                f"Unsupported history={history!r}; expected one of ('mixed', 'random', 'pi', 'confounded_pi', 'quiet', 'cold_start', 'masked_history')"
            )
        if history == "masked_history":
            history = "mixed"
            mask_history = True
        if int(b) < 1 or int(steps) < 1:
            raise ValueError(f"b and steps must be positive integers, got b={b}, steps={steps}")
        if plan_steps is not None and int(plan_steps) < 1:
            raise ValueError(f"plan_steps must be a positive integer, got plan_steps={plan_steps}")
        if fixed_nseg is not None and int(fixed_nseg) < 1:
            raise ValueError(f"fixed_nseg must be a positive integer, got fixed_nseg={fixed_nseg}")
        if nseg is not None and fixed_nseg is not None and int(nseg) != int(fixed_nseg):
            raise ValueError(f"Conflicting nseg={nseg} and fixed_nseg={fixed_nseg}")

        k_arc = 0 if history == "cold_start" else (int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k))
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        out_dev = torch.device(device)
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

        self.b = int(b)
        self.dims_spec = dims if isinstance(dims, str) else tuple(int(x) for x in dims)
        self.plant_name = f"linear_{self.dims_spec}" if isinstance(self.dims_spec, str) else f"linear_{self.dims_spec[0]}x{self.dims_spec[1]}"
        self.steps = int(steps)
        self.plan_steps = int(self.steps if plan_steps is None else plan_steps)
        self.dev = device
        self._out_dev = out_dev
        self._sim_dev = sim_dev
        self.groups = 1
        self.prior_mode = str(prior)
        self.history_kind = str(history)
        self.mask_history = bool(mask_history) and (self.history_kind != "cold_start")
        self.guard_mode = guard_mode
        self.window = int(cfg.window)
        self._spec_dim = int(getattr(cfg, "spec_dim", F_SPEC))
        self._bound_active_input = bool(getattr(cfg, "bound_active_input", False))
        self.archive_k = k_arc
        self.w = 0 if history == "cold_start" else self.window * (1 + k_arc)
        self.seed = int(seed)
        self.quiet = bool(quiet)
        self.wrong_archive_prob = float(wrong_archive_prob)
        self.archive_regime_shift = bool(archive_regime_shift)
        self._work_order_cfg = dict(work_order_cfg) if work_order_cfg is not None else None
        self._work_order = None

        rand_menu, rand_meta = sample_random_linear_menu(self.seed, exclude_families=exclude_families)
        menu_use = rand_menu if menu is None else menu
        fam_use = None if family is None else str(family)
        has_sh = bool(family_opts and family_opts.get("sparse_header"))
        has_ff = bool(family_opts and family_opts.get("ff_timing"))
        if fam_use is not None:
            mix_use = None
        elif mixture is not None:
            mix_use = _filter_linear_mixture(mixture, exclude_families)
        elif has_sh:
            # Restrict default sparse_header mix to non-clobbering families (no long_delay_rhp/ill_conditioned_rga/constraint_conflict_cascade).
            mix_use = _filter_linear_mixture(
                {
                    "standard_v2": 0.35,
                    "step_load_shock": 0.20,
                    "periodic_disturbance": 0.15,
                    "grade_transition": 0.10,
                    "turndown": 0.10,
                    "strong_nonlinear": 0.10,
                },
                exclude_families,
            )
        elif has_ff:
            # Restrict default ff_timing mix to non-clobbering families (excluding long_delay_rhp).
            mix_use = _filter_linear_mixture(
                {
                    "standard_v2": 0.30,
                    "step_load_shock": 0.18,
                    "periodic_disturbance": 0.12,
                    "grade_transition": 0.08,
                    "turndown": 0.08,
                    "strong_nonlinear": 0.08,
                    "split_range_cascade": 0.08,
                    "async_lab_fouling": 0.08,
                },
                exclude_families,
            )
        else:
            mix_use = rand_meta["mixture"]
        faults_use = 0.0 if self.quiet else float(rand_meta["faults"] if faults is None else faults)
        if has_sh or has_ff:
            stock_use = 0.0 if stock_p is None else float(stock_p)
            iz_use = 0.0 if iz_p is None else float(iz_p)
        else:
            stock_use = float(rand_meta["stock_p"] if stock_p is None else stock_p)
            iz_use = float(rand_meta["iz_p"] if iz_p is None else iz_p)
        blind_use = False if (has_sh or has_ff) else bool(rand_meta["blind"] if blind is None else blind)
        self.linear_meta = dict(
            dims=self.dims_spec,
            family=fam_use,
            mixture=(mix_use if isinstance(mix_use, str) else ("single_family" if fam_use else "filtered_linear_mix")),
            faults=faults_use,
            stock_p=stock_use,
            iz_p=iz_use,
            blind=blind_use,
            quiet=self.quiet,
            dv_sens_delay_max=int(dv_sens_delay_max),
            family_opts=dict(family_opts) if family_opts else {},
            cold_start=(self.history_kind == "cold_start"),
            mask_history=self.mask_history,
            exclude_families=tuple(str(x) for x in exclude_families),
            independent_readback=bool(independent_readback),
        )

        design_steps = int(self.plan_steps)
        total_horizon = self.w + design_steps
        nseg_opt = fixed_nseg if fixed_nseg is not None else nseg
        nseg_use = (
            int(nseg_opt)
            if nseg_opt is not None
            else (1 if self.quiet else min(HFLASH_NSEG, max(6, total_horizon // 55 + 2)))
        )
        self.fixed_nseg = int(nseg_use)
        eff_phase_mode = ("legacy" if self.quiet else "five_regime") if event_phase_mode is None else str(event_phase_mode)
        self.linear_meta["event_phase_mode"] = eff_phase_mode
        self.linear_meta["event_anchor_tick"] = (None if self.quiet else int(self.w))
        self.linear_meta["episode_horizon"] = (None if self.quiet else max(HFLASH_HORIZON, total_horizon + 32))

        self._batch = build_linear(
            self.b,
            seed=self.seed,
            dims=self.dims_spec,
            family=fam_use,
            mixture=mix_use,
            device=sim_dev,
            dtype=torch.float32,
            nseg=nseg_use,
            permute_slots=bool(permute_slots),
            blind=blind_use,
            quiet=self.quiet,
            faults=faults_use,
            menu=menu_use,
            stock_p=stock_use,
            iz_p=iz_use,
            family_opts=family_opts,
            dv_sens_delay_max=int(dv_sens_delay_max),
            episode_horizon=(None if self.quiet else max(HFLASH_HORIZON, total_horizon + 32)),
            event_anchor_tick=(None if self.quiet else self.w),
            event_rollout_horizon=(None if self.quiet else design_steps),
            event_phase_mode=eff_phase_mode,
            independent_readback=bool(independent_readback),
            independent_readback_modes=independent_readback_modes,
        )
        self._init_from_batch()

    def _shadow_execution_fidelity(self) -> str:
        ov = getattr(self, "_frozen_execution_fidelity", None)
        if isinstance(ov, str) and ov:
            return ov
        meta_ef = self._batch.meta.get("execution_fidelity") if hasattr(self, "_batch") else None
        if isinstance(meta_ef, str) and meta_ef:
            return meta_ef
        return "approx_first_order"

    def _shadow_plant_solver_fidelity(self) -> str:
        ov = getattr(self, "_frozen_solver_fidelity", None)
        if isinstance(ov, str) and ov:
            return ov
        meta_sf = self._batch.meta.get("solver_fidelity") if hasattr(self, "_batch") else None
        if isinstance(meta_sf, str) and meta_sf:
            return meta_sf
        return "linear_discrete"

    def _shadow_port_execution_modes(self) -> dict[str, str]:
        ov = getattr(self, "_frozen_port_execution_modes", None)
        if isinstance(ov, Mapping) and len(ov) > 0:
            return dict(ov)
        if hasattr(self, "_batch"):
            meta_pm = self._batch.meta.get("port_execution_modes")
            if isinstance(meta_pm, Mapping) and len(meta_pm) > 0:
                return {str(k): str(v) for k, v in meta_pm.items()}
            if getattr(self._batch, "wiring_spec", None) is not None:
                return super()._shadow_port_execution_modes()
        return {f"mv_{j}": "first_order_follower_approx" for j in range(int(self.m))}

    def realized_unit_identities(self) -> list[str]:
        """Return actual per-base-unit realized Hflash linear family identity from `self._batch.family_id`."""
        n_base = int(self.b)
        fid_t = getattr(self._batch, "family_id", None)
        if fid_t is None:
            return ["linear:unknown"] * n_base
        fids = fid_t.detach().cpu().tolist()
        step_stride = max(1, int(self.groups))
        base_fids = fids[::step_stride][:n_base]
        return [
            f"linear:{HFLASH_LINEAR_FAMILIES[int(fi)]}"
            if 0 <= int(fi) < len(HFLASH_LINEAR_FAMILIES)
            else f"linear:family_{int(fi)}"
            for fi in base_fids
        ]

    def realized_family_counts(self) -> dict[str, int]:
        """Return exact realized unit counts across the 14 Hflash linear families (never nominal weights)."""
        counts: dict[str, int] = {}
        for ident in self.realized_unit_identities():
            counts[ident] = counts.get(ident, 0) + 1
        return counts


class HflashCompositionalArena(HflashPretrainArena):
    """Canonical `ProcessBatch`-native M.4 direct-RL arena over variable-topology compositional ODE networks.

    Unifies multi-unit conservation networks (`thermal`, `header`, `hx_recycle`, `parallel_utility`,
    `quality_inv` across `line`/`ring`/`star`/`islands`/`tree` topologies & variable `z`) directly onto
    canonical Hflash `ProcessBatch` + `hflash.core.step` + `hflash.conform()` with zero economic pricing.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        comp_family: str = "thermal",
        n_zones: int = 3,
        topology: str = "line",
        seed: int = 0,
        device: Any = "cpu",
        steps: int = 64,
        prior: str = "full",
        history: str = "mixed",
        mask_history: bool = False,
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        permute_slots: bool = True,
        nseg: Optional[int] = None,
        dv_delay_max: int = 8,
        quiet: bool = False,
        wrong_archive_prob: float = 0.0,
        archive_regime_shift: bool = False,
        industrial_drift: bool = False,
        preserve_track_limits: bool = False,
        plan_steps: Optional[int] = None,
        fixed_nseg: Optional[int] = None,
        work_order_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if comp_family not in COMPOSITIONAL_MECH_FAMILIES:
            raise ValueError(
                f"Unsupported comp_family={comp_family!r}; expected one of {COMPOSITIONAL_MECH_FAMILIES}"
            )
        if topology not in COMPOSITIONAL_MECH_TOPOLOGIES:
            raise ValueError(
                f"Unsupported topology={topology!r}; expected one of {COMPOSITIONAL_MECH_TOPOLOGIES}"
            )
        if prior not in ("full", "primary", "primary_only", "mixed", "none"):
            raise ValueError(
                f"Unsupported prior={prior!r}; expected one of ('full', 'primary', 'primary_only', 'mixed', 'none')"
            )
        if history not in ("mixed", "random", "pi", "confounded_pi", "quiet", "cold_start", "masked_history"):
            raise ValueError(
                f"Unsupported history={history!r}; expected one of ('mixed', 'random', 'pi', 'confounded_pi', 'quiet', 'cold_start', 'masked_history')"
            )
        if history == "masked_history":
            history = "mixed"
            mask_history = True
        if int(b) < 1 or int(steps) < 1:
            raise ValueError(f"b and steps must be positive integers, got b={b}, steps={steps}")
        if plan_steps is not None and int(plan_steps) < 1:
            raise ValueError(f"plan_steps must be a positive integer, got plan_steps={plan_steps}")
        if fixed_nseg is not None and int(fixed_nseg) < 1:
            raise ValueError(f"fixed_nseg must be a positive integer, got fixed_nseg={fixed_nseg}")
        if nseg is not None and fixed_nseg is not None and int(nseg) != int(fixed_nseg):
            raise ValueError(f"Conflicting nseg={nseg} and fixed_nseg={fixed_nseg}")

        k_arc = 0 if history == "cold_start" else (int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k))
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        out_dev = torch.device(device)
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

        self.b = int(b)
        self.comp_family = str(comp_family)
        self.n_zones = int(n_zones)
        self.topology = str(topology)
        self.plant_name = f"comp_{self.comp_family}_{self.topology}_{self.n_zones}z"
        self.steps = int(steps)
        self.plan_steps = int(self.steps if plan_steps is None else plan_steps)
        self.dev = device
        self._out_dev = out_dev
        self._sim_dev = sim_dev
        self.groups = 1
        self.prior_mode = str(prior)
        self.history_kind = str(history)
        self.mask_history = bool(mask_history) and (self.history_kind != "cold_start")
        self.guard_mode = guard_mode
        self.window = int(cfg.window)
        self._spec_dim = int(getattr(cfg, "spec_dim", F_SPEC))
        self._bound_active_input = bool(getattr(cfg, "bound_active_input", False))
        self.archive_k = k_arc
        self.w = 0 if history == "cold_start" else self.window * (1 + k_arc)
        self.seed = int(seed)
        self.quiet = bool(quiet)
        self.wrong_archive_prob = float(wrong_archive_prob)
        self.archive_regime_shift = bool(archive_regime_shift)
        self.industrial_drift = bool(industrial_drift)
        self.preserve_track_limits = bool(preserve_track_limits)
        self._work_order_cfg = dict(work_order_cfg) if work_order_cfg is not None else None
        self._work_order = None

        design_steps = int(self.plan_steps)
        total_horizon = self.w + design_steps
        nseg_opt = fixed_nseg if fixed_nseg is not None else nseg
        nseg_use = (
            int(nseg_opt)
            if nseg_opt is not None
            else (1 if self.quiet else min(8, max(4, total_horizon // 80 + 2)))
        )
        self.fixed_nseg = int(nseg_use)

        drift_kw: dict[str, Any] = {}
        if self.industrial_drift and (not self.quiet):
            d_menu, _, d_act_p, d_flt_p = sample_random_mech_drift(self.seed)
            drift_kw = dict(
                menu=d_menu,
                actuator_fault_prob=d_act_p,
                faults_prob=d_flt_p,
            )

        self._batch = build_compositional_batch(
            self.b,
            family=self.comp_family,
            n_zones=self.n_zones,
            topology=self.topology,
            seed=self.seed,
            device=sim_dev,
            dtype=torch.float32,
            nseg=nseg_use,
            permute_slots=bool(permute_slots),
            quiet=self.quiet,
            dv_delay_max=int(dv_delay_max),
            fast_train=True,
            preserve_track_limits=self.preserve_track_limits,
            **drift_kw,
        )
        if (not self.quiet) and self._batch.faults is not None and bool(self._batch.faults.active.any()):
            re_fs, flt_reg = reanchor_fault_spec_five_regime(
                self._batch.faults,
                seed=self.seed,
                anchor_tick=self.w,
                rollout_horizon=design_steps,
            )
            self._batch = self._batch.with_faults(re_fs if bool(re_fs.active.any()) else None)
            self._batch.meta["event_schedule"] = _summarize_cap_fault_schedule_meta(
                self.b,
                anchor_tick=self.w,
                rollout_horizon=design_steps,
                episode_horizon=max(HFLASH_HORIZON, total_horizon + 32),
                phase_mode="five_regime",
                cap_spec=self._batch.cap,
                fault_spec=self._batch.faults,
                cap_regime=None,
                fault_regime=flt_reg,
            )
        self._init_from_batch()

    def _shadow_execution_fidelity(self) -> str:
        ov = getattr(self, "_frozen_execution_fidelity", None)
        if isinstance(ov, str) and ov:
            return ov
        meta_ef = self._batch.meta.get("execution_fidelity") if hasattr(self, "_batch") else None
        if isinstance(meta_ef, str) and meta_ef:
            return meta_ef
        return "exact_ode_inner_loop"

    def _shadow_plant_solver_fidelity(self) -> str:
        ov = getattr(self, "_frozen_solver_fidelity", None)
        if isinstance(ov, str) and ov:
            return ov
        meta_sf = self._batch.meta.get("solver_fidelity") if hasattr(self, "_batch") else None
        if isinstance(meta_sf, str) and meta_sf:
            return meta_sf
        return "exact_symbolic_ode"

    def _shadow_port_execution_modes(self) -> dict[str, str]:
        ov = getattr(self, "_frozen_port_execution_modes", None)
        if isinstance(ov, Mapping) and len(ov) > 0:
            return dict(ov)
        if hasattr(self, "_batch"):
            meta_pm = self._batch.meta.get("port_execution_modes")
            if isinstance(meta_pm, Mapping) and len(meta_pm) > 0:
                return {str(k): str(v) for k, v in meta_pm.items()}
            if getattr(self._batch, "wiring_spec", None) is not None:
                return super()._shadow_port_execution_modes()
        return resolve_compositional_port_execution_modes(self.comp_family, self.n_zones)

    def realized_unit_identities(self) -> list[str]:
        return [f"comp_mech:{self.comp_family}:{self.topology}:z{self.n_zones}"] * int(self.b)

    def realized_family_counts(self) -> dict[str, int]:
        return {f"comp_mech:{self.comp_family}:{self.topology}:z{self.n_zones}": int(self.b)}


HflashMechArena = HflashPretrainArena


@torch.no_grad()
def counterfactual_no_event_check(
    batch: ProcessBatch,
    *,
    event_kind: Literal["auto", "cap", "fault", "both"] = "auto",
    start_tick: int = 0,
    steps: int = 96,
    calm: bool = False,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    initial_state: Optional[SimState] = None,
    action_fn: Optional[Callable[[SimState, int], torch.Tensor]] = None,
) -> dict[str, Any]:
    """Deterministic matched-seed counterfactual check verifying that toggling an active
    `CapSpec`/`FaultSpec` changes achieved MV (`xv`/`u`) or CV (`y`/`yt`) trajectories (#558).

    Both branches share identical initial state, plant parameters, and stateless SplitMix64
    exogenous disturbances/noise at every decision tick `k`.
    """
    if event_kind not in ("auto", "cap", "fault", "both"):
        raise ValueError(f"event_kind must be 'auto', 'cap', 'fault', or 'both', got {event_kind!r}")
    if int(steps) < 1 or int(start_tick) < 0:
        raise ValueError(f"Require start_tick >= 0 and steps >= 1, got start_tick={start_tick}, steps={steps}")

    has_cap = batch.cap is not None and bool(batch.cap.active.any().item())
    has_flt = batch.faults is not None and batch.faults.n_slots > 0 and bool(batch.faults.active.any().item())

    toggle_cap = (event_kind in ("cap", "both")) or (event_kind == "auto" and has_cap)
    toggle_flt = (event_kind in ("fault", "both")) or (event_kind == "auto" and has_flt)
    if toggle_cap and toggle_flt:
        resolved_kind = "both"
    elif toggle_cap:
        resolved_kind = "cap"
    elif toggle_flt:
        resolved_kind = "fault"
    else:
        resolved_kind = "none"

    batch_no_ev = batch
    if toggle_cap:
        batch_no_ev = batch_no_ev.with_cap(None)
    if toggle_flt:
        batch_no_ev = batch_no_ev.with_faults(None)

    dev = batch.device
    dt = batch.dtype
    n = int(batch.n)
    nmv = int(batch.nmv)
    t0 = int(start_tick)
    h = int(steps)
    t_end = t0 + h

    overlap_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    if toggle_cap and batch.cap is not None:
        c_ov = (batch.cap.active & (batch.cap.k0 < t_end) & ((batch.cap.k0 + batch.cap.dur) > t0)).any(dim=1)
        overlap_mask = overlap_mask | c_ov
    if toggle_flt and batch.faults is not None and batch.faults.n_slots > 0:
        f_ov = (batch.faults.active & (batch.faults.k0 < t_end) & ((batch.faults.k0 + batch.faults.dur) > t0)).any(dim=1)
        overlap_mask = overlap_mask | f_ov

    if initial_state is not None:
        st_ev = initial_state.clone()
        st_no = initial_state.clone()
        k_begin = t0
    else:
        st_ev = hflash_reset(batch, calm=calm)
        st_no = hflash_reset(batch_no_ev, calm=calm)
        k_begin = 0

    mvm = batch.c["mvm"].to(device=dev, dtype=dt)
    slew_nom = batch.c["slew"].to(device=dev, dtype=dt).clamp_min(1e-6)
    un_nom = batch.start["un"].to(device=dev, dtype=dt)
    j_phase = torch.arange(nmv, device=dev, dtype=dt)[None, :]

    unit_mv_delta = torch.zeros(n, device=dev, dtype=torch.float32)
    unit_u_delta = torch.zeros(n, device=dev, dtype=torch.float32)
    unit_cv_delta = torch.zeros(n, device=dev, dtype=torch.float32)
    unit_yt_delta = torch.zeros(n, device=dev, dtype=torch.float32)
    unit_cv_age_delta = torch.zeros(n, device=dev, dtype=torch.float32)
    unit_cv_known_delta = torch.zeros(n, device=dev, dtype=torch.float32)

    for k in range(k_begin, t_end):
        if k < t0:
            # Gentle nominal-holding warmup using identical pre-window command on both branches.
            act_k = ((un_nom - st_no.u) / slew_nom).clamp(-0.5, 0.5) * mvm
        elif action_fn is not None:
            act_k = action_fn(st_ev, k).to(device=dev, dtype=dt)
        else:
            # Deterministic smooth excitation probe so stick/slew_degrade & inner-loop caps all manifest cleanly.
            phase = torch.full((1, 1), 0.35 * float(k - t0 + 1), device=dev, dtype=dt) + 0.7 * j_phase
            act_k = (0.25 * torch.sin(phase)).expand(n, nmv) * mvm

        st_ev, _ = hflash_step(batch, st_ev, act_k, k, guard_mode=guard_mode, calm=calm, unpermute=False)
        st_no, _ = hflash_step(batch_no_ev, st_no, act_k, k, guard_mode=guard_mode, calm=calm, unpermute=False)

        if k >= t0:
            d_xv = (st_ev.xv - st_no.xv).abs().to(torch.float32).amax(dim=1)
            d_u = (st_ev.u - st_no.u).abs().to(torch.float32).amax(dim=1)
            d_y = (st_ev.y - st_no.y).abs().to(torch.float32).amax(dim=1)
            d_yt = (st_ev.yt - st_no.yt).abs().to(torch.float32).amax(dim=1)
            obs_ev = hflash_observe(batch, st_ev, k + 1, units="normalized", unpaired=False)
            obs_no = hflash_observe(batch_no_ev, st_no, k + 1, units="normalized", unpaired=False)
            d_age = (obs_ev["cv_age"] - obs_no["cv_age"]).abs().to(torch.float32).amax(dim=1)
            d_known = (obs_ev["cv_known"] - obs_no["cv_known"]).abs().to(torch.float32).amax(dim=1)
            unit_mv_delta = torch.maximum(unit_mv_delta, torch.nan_to_num(d_xv, nan=0.0))
            unit_u_delta = torch.maximum(unit_u_delta, torch.nan_to_num(d_u, nan=0.0))
            unit_cv_delta = torch.maximum(unit_cv_delta, torch.nan_to_num(d_y, nan=0.0))
            unit_yt_delta = torch.maximum(unit_yt_delta, torch.nan_to_num(d_yt, nan=0.0))
            unit_cv_age_delta = torch.maximum(unit_cv_age_delta, torch.nan_to_num(d_age, nan=0.0))
            unit_cv_known_delta = torch.maximum(unit_cv_known_delta, torch.nan_to_num(d_known, nan=0.0))

    max_mv_delta = float(unit_mv_delta.max().item()) if n > 0 else 0.0
    max_u_delta = float(unit_u_delta.max().item()) if n > 0 else 0.0
    max_cv_delta = float(unit_cv_delta.max().item()) if n > 0 else 0.0
    max_yt_delta = float(unit_yt_delta.max().item()) if n > 0 else 0.0
    max_cv_age_delta = float(unit_cv_age_delta.max().item()) if n > 0 else 0.0
    max_cv_known_delta = float(unit_cv_known_delta.max().item()) if n > 0 else 0.0
    unit_changed = (
        (unit_mv_delta > 0.0)
        | (unit_cv_delta > 0.0)
        | (unit_yt_delta > 0.0)
        | (unit_cv_age_delta > 0.0)
        | (unit_cv_known_delta > 0.0)
    )

    return dict(
        event_kind=resolved_kind,
        start_tick=t0,
        steps=h,
        n_units=n,
        n_event_overlapping=int(overlap_mask.sum().item()),
        n_units_changed=int(unit_changed.sum().item()),
        n_overlapping_changed=int((overlap_mask & unit_changed).sum().item()),
        max_abs_mv_delta=max_mv_delta,
        max_abs_u_delta=max_u_delta,
        max_abs_cv_delta=max_cv_delta,
        max_abs_yt_delta=max_yt_delta,
        max_abs_cv_age_delta=max_cv_age_delta,
        max_abs_cv_known_delta=max_cv_known_delta,
        passed=bool(
            max_mv_delta > 0.0
            or max_cv_delta > 0.0
            or max_yt_delta > 0.0
            or max_cv_age_delta > 0.0
            or max_cv_known_delta > 0.0
        ),
    )


__all__ = [
    "ABLATE_HOLDOUT_LINEAR_FAMILIES",
    "COMPOSITIONAL_MECH_FAMILIES",
    "COMPOSITIONAL_MECH_TOPOLOGIES",
    "COMPOSITIONAL_TRAIN_TOPOLOGIES",
    "COMPOSITIONAL_TRAIN_Z",
    "FROZEN_EVAL_PLANTS",
    "FROZEN_EVAL_ALIASES",
    "HFLASH_TRAIN_MECH_PLANTS",
    "HFLASH_PRETRAIN_ONLY_PLANTS",
    "HFLASH_MECH_DEV_IN_DIST_PLANTS",
    "HFLASH_TRAIN_MECH_DIMS",
    "HFLASH_TRAIN_MECH_NX",
    "HFLASH_TRAIN_MECH_DAE",
    "HFLASH_PRETRAIN_PLANTS",
    "HFLASH_PRETRAIN_DIMS",
    "HFLASH_LINEAR_FAMILIES",
    "HFLASH_LINEAR_MIXTURES",
    "HFLASH_LINEAR_TRAIN_SEED_MIN",
    "HFLASH_LINEAR_TRAIN_SEED_MAX",
    "MECH_PORT_EXECUTION_MODES",
    "PLANT_SOLVER_FIDELITIES",
    "PORT_EXECUTION_MODES",
    "SHADOW_LEGACY_MEAN_ERR_DEFINITION",
    "SHADOW_MECHANISM_GROUPS",
    "SHADOW_OUTCOME_CLASSES",
    "SHADOW_RECOVERY_ERR_THRESH",
    "SHADOW_RECOVERY_STREAK_MIN",
    "resolve_compositional_port_execution_modes",
    "resolve_mech_port_execution_modes",
    "summarize_port_execution_modes",
    "build_hflash_catalog_manifest",
    "counterfactual_no_event_check",
    "verify_training_catalog_coverage",
    "sample_random_linear_menu",
    "sample_random_mech_drift",
    "compositional_mech_dims",
    "HflashMechArena",
    "HflashPretrainArena",
    "HflashLinearArena",
    "HflashCompositionalArena",
]
