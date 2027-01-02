"""Self-contained multi-domain Hflash curriculum, ticket, stitching & mask definitions.

Extracted cleanly from legacy `aio/m5_search/` so active `aio/m6/`, `aio/m7/`, and `aio/bench_v2.py`
have zero dependency on dead M.5 fork-search / replay-reanalyze / teacher-bank modules.
"""
from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import copy
from dataclasses import dataclass, replace
import io
import random
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from aio.m4.dev_diag_720 import DEV_MECH_TRAIN6_PLANTS
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
    M5_FROZEN_EVAL_MECH_PLANTS,
    M5_LINEAR_FAMILIES,
    M5_TRAIN_MECH_DAE,
    M5_TRAIN_MECH_NX,
    M5_TRAIN_MECH_PLANTS,
    M5Ticket,
    _build_work_order_recipe,
    _deck_pick,
    _mix_hash,
    _resolve_ticket_hash,
    _sample_linear_builtin_regulators,
    _train_seed,
    _u64_float,
    build_hflash_batch_for_ticket,
)
from hflash.core.step import reset as hflash_reset
from hflash.core.types import (
    BIG,
    DMAX,
    FAULT_DRIFT,
    FAULT_DROPOUT,
    FAULT_FREEZE,
    HORIZON,
    NSEG,
    CapSpec,
    FaultSpec,
    ProcessBatch,
    SimState,
    flatten_fields,
    pack_layout,
    view_fields,
)
from hflash.plants import prior as PR
from hflash.wiring import (
    AuthScheduleSpec,
    ChannelWiringSpec,
    ROLE_OUTER_PI_SP,
    ReadbackSpec,
    compile_wiring_recipe,
    inspect_batch_port_capabilities,
)
from hflash.work_order import (
    HflashWorkOrder,
    _apply_slow_sensors,
    build_auth_schedule_from_seconds,
    compile_work_order,
)

try:
    from hflash.plants.mother_graph import (
        TRAIN_MOTHER_TOPOLOGIES,
        compile_mother_graph_batch,
    )

    _HAS_MOTHER_GRAPH = True
except Exception:  # pragma: no cover - optional domain module
    TRAIN_MOTHER_TOPOLOGIES = ()  # type: ignore[assignment]
    compile_mother_graph_batch = None  # type: ignore[assignment]
    _HAS_MOTHER_GRAPH = False

TeacherKind = Literal["omniplan", "oracle_m2", "static_mpc"]

# ==============================================================================
# Multi-Domain Search Curriculum Constants (Zero Frozen-Eval Leakage!)
# ==============================================================================
_SEARCH_LINEAR_SHAPE_DIMS: dict[str, tuple[int, int, int, int]] = {
    "1x1": (1, 1, 0, 0),
    "1x1_dv": (1, 1, 1, 0),
    "2x1": (2, 1, 1, 0),
    "2x2": (2, 2, 1, 0),
    "12x5": (12, 5, 2, 2),
    "24x10": (24, 10, 4, 4),
    "48x20": (48, 20, 8, 8),
}

# Balanced 100-slot domain schedule giving strong coverage to all 7 DEV axes:
#   60% linear (12x5 normal/wired/fault/blind + 24x10 + 48x20)
#   28% mech (all 34 split="train" MIT plants, boosted focus on DEV_MECH_TRAIN6_PLANTS)
#    7% comp (all 60 compositional training combos)
#    5% mother_graph (strictly TRAIN_MOTHER_TOPOLOGIES when enabled; else hflash_mech)
_SEARCH_DOMAIN_SLOTS_100: tuple[str, ...] = (
    ("hflash_linear",) * 60 + ("hflash_mech",) * 28 + ("hflash_comp",) * 7 + ("hflash_mother",) * 5
)
_SEARCH_DOMAIN_SLOTS_NO_MOTHER_100: tuple[str, ...] = (
    ("hflash_linear",) * 60 + ("hflash_mech",) * 33 + ("hflash_comp",) * 7
)

# SISO + Multi-Loop Stitch 100-slot domain schedule (active ONLY when include_siso=True;
# include_siso=False stays 100% bit-exact on _SEARCH_DOMAIN_SLOTS_100):
#   52% hflash_linear (15.6% pure 1x1, 23.4% SISO/tiny-MIMO, 28.6% MIMO linear)
#   16% hflash_stitch (8.0% independent_stitch + 8.0% shared_resource_stitch across N in {4, 8, 12, 24})
#   21% hflash_mech   (26% when mother_graph disabled)
#    6% hflash_comp
#    5% hflash_mother
_SEARCH_DOMAIN_SLOTS_SISO_100: tuple[str, ...] = (
    ("hflash_linear",) * 52
    + ("hflash_stitch",) * 16
    + ("hflash_mech",) * 21
    + ("hflash_comp",) * 6
    + ("hflash_mother",) * 5
)
_SEARCH_DOMAIN_SLOTS_SISO_NO_MOTHER_100: tuple[str, ...] = (
    ("hflash_linear",) * 52
    + ("hflash_stitch",) * 16
    + ("hflash_mech",) * 26
    + ("hflash_comp",) * 6
)

# 50% 12x5, 25% 24x10, 25% 48x20 so 12x5 normal/wired/fault/blind AND large MIMO all improve together
_SEARCH_LINEAR_SHAPE_SLOTS_20: tuple[str, ...] = ("12x5",) * 10 + ("24x10",) * 5 + ("48x20",) * 5

# SISO-enabled 20-slot linear schedule: with 52% linear share -> 15.6% pure 1x1, 23.4% SISO/tiny-MIMO,
# while preserving 13.0% 12x5, 7.8% 24x10, and 7.8% 48x20 MIMO linear.
_SEARCH_LINEAR_SHAPE_SLOTS_SISO_20: tuple[str, ...] = (
    ("1x1",) * 4
    + ("1x1_dv",) * 2
    + ("2x1",) * 1
    + ("2x2",) * 2
    + ("12x5",) * 5
    + ("24x10",) * 3
    + ("48x20",) * 3
)

# Multi-Loop Block-Diagonal Stitching & Shared-Resource Contention constants (#591)
_SEARCH_STITCH_MODES: tuple[str, ...] = ("independent_stitch", "shared_resource_stitch")
_SEARCH_STITCH_LOOP_COUNTS: tuple[int, ...] = (4, 8, 12, 24)
_SEARCH_STITCH_COMBO_DECK_8: tuple[tuple[str, int], ...] = (
    ("independent_stitch", 4),
    ("independent_stitch", 8),
    ("independent_stitch", 12),
    ("independent_stitch", 24),
    ("shared_resource_stitch", 4),
    ("shared_resource_stitch", 8),
    ("shared_resource_stitch", 12),
    ("shared_resource_stitch", 24),
)
_SEARCH_STITCH_COUPLED_SHAPES_SMALL: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 2),
    (3, 3),
)
_SEARCH_STITCH_COUPLED_SHAPES_LARGE: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 2),
    (3, 3),
    (4, 3),
    (4, 4),
)
_SEARCH_STITCH_LOOP_MIXTURE: dict[str, float] = {
    "standard_v2": 0.25,
    "boundary_park": 0.15,
    "long_delay_rhp": 0.15,
    "grade_transition": 0.15,
    "periodic_disturbance": 0.15,
    "strong_nonlinear": 0.15,
}
_SEARCH_STITCH_COUPLED_FAMILIES: tuple[str, ...] = (
    "constraint_conflict_cascade",
    "constraint_conflict_cascade",
    "boundary_park",
    "standard_v2",
    "long_delay_rhp",
    "grade_transition",
    "periodic_disturbance",
    "strong_nonlinear",
)

# 35% full, 20% primary_only, 15% mixed, 30% blind (prior_mode="none")
_SEARCH_PRIOR_SLOTS_20: tuple[str, ...] = (
    ("full",) * 7 + ("primary_only",) * 4 + ("mixed",) * 3 + ("none",) * 6
)

# All 14 canonical linear families + boosted focus on normal, delay/RHP, zone conflict, shock, and fault
_BOOSTED_LINEAR_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "long_delay_rhp",
    "boundary_park",
    "step_load_shock",
    "multi_fault_stress",
)
_SEARCH_LINEAR_FAMILY_DECK: tuple[str, ...] = M5_LINEAR_FAMILIES + tuple(
    f for f in _BOOSTED_LINEAR_FAMILIES if f in M5_LINEAR_FAMILIES
)

# Strictly split="train" MIT mech plants (all 34 + 2x weight on representative train6!)
assert frozenset(DEV_MECH_TRAIN6_PLANTS).issubset(frozenset(M5_TRAIN_MECH_PLANTS))
assert frozenset(DEV_MECH_TRAIN6_PLANTS).isdisjoint(M5_FROZEN_EVAL_MECH_PLANTS)
_SEARCH_MECH_PLANT_DECK: tuple[str, ...] = M5_TRAIN_MECH_PLANTS + DEV_MECH_TRAIN6_PLANTS

_SEARCH_PREHIST_MODES: tuple[str, ...] = ("prbs", "pi", "confounded_pi", "random")
_SEARCH_PREHIST_MODES_BLIND: tuple[str, ...] = ("prbs", "random", "confounded_pi", "prbs")
_SEARCH_PREHIST_LEN_CHOICES: tuple[int, ...] = (32, 64, 96)


# ==============================================================================
# Configuration (`SearchDistillConfig`) & Multi-Domain Ticket Sampler
# ==============================================================================
@dataclass
class SearchDistillConfig:
    """Minimal multi-domain Hflash curriculum & ticket-sampling configuration."""

    size: str = "small"
    batch_size: int = 48
    max_batch_24: int = 32
    max_batch_48: int = 16
    max_batch_mech: int = 24
    max_batch_mech_heavy: int = 12
    max_batch_comp: int = 16
    max_batch_mother: int = 12
    episode_steps: int = 192
    max_prehistory: int = 96
    use_work_order: bool = True
    use_mother_graph: bool = True
    include_siso: bool = False
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    seed: int = 5001
    prioritize_long_cross: bool = False
    mix_profile: str = "m5_search_v1_multidomain"
    ticket_hash_mode: Literal["full", "legacy_8b"] = "full"

    def __post_init__(self) -> None:
        _resolve_ticket_hash(self.ticket_hash_mode)
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if int(self.episode_steps) < 1:
            raise ValueError(f"episode_steps must be >= 1, got {self.episode_steps!r}")


@dataclass(frozen=True)
class SearchTicket:
    """Deterministic multi-domain episode ticket for one fork-search collection step."""

    iter_idx: int
    domain: Literal["hflash_linear", "hflash_mech", "hflash_comp", "hflash_mother", "hflash_stitch"]
    domain_draw_idx: int
    family: str
    shape: str
    dims: Optional[tuple[int, int, int, int]]
    comp_z: Optional[int]
    comp_topology: Optional[str]
    mother_topology: Optional[str]
    prior_mode: Literal["full", "primary_only", "mixed", "none"]
    prehistory_steps: int
    prehistory_mode: str
    quiet: bool
    use_work_order: bool
    batch_size: int
    env_seed: int
    wo_seed: int
    search_seed: int
    outer_pi_certified_dir_prob: float = 0.0
    wiring_mode_weights: Optional[tuple[float, ...]] = None
    outer_pi_cross_pv_cascade_prob: float = 0.0
    inner_pi_mistune_prob: float = 0.0
    matched_wiring_swap: bool = False


def _search_slot_domain_and_index(
    iter_idx: int,
    base_seed: int,
    *,
    enable_mother: bool,
    include_siso: bool = False,
    hash_fn: Optional[Callable[..., int]] = None,
) -> tuple[str, int]:
    has_mother = enable_mother and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0
    if include_siso:
        slots_base = _SEARCH_DOMAIN_SLOTS_SISO_100 if has_mother else _SEARCH_DOMAIN_SLOTS_SISO_NO_MOTHER_100
        salt = "m5_search_domain_siso_v1"
    else:
        slots_base = _SEARCH_DOMAIN_SLOTS_100 if has_mother else _SEARCH_DOMAIN_SLOTS_NO_MOTHER_100
        salt = "m5_search_domain_v1"
    ep, rem = divmod(int(iter_idx), 100)
    rng = random.Random((_mix_hash if hash_fn is None else hash_fn)(base_seed, ep, salt))
    slots = list(slots_base)
    rng.shuffle(slots)
    dom = slots[rem]
    quota = slots_base.count(dom)
    prior_in_ep = sum(1 for x in slots[:rem] if x == dom)
    return dom, ep * quota + prior_in_ep


def _linear_shape_and_draw_index(
    dom_idx: int,
    base_seed: int,
    *,
    hash_fn: Optional[Callable[..., int]] = None,
    shape_slots: tuple[str, ...] = _SEARCH_LINEAR_SHAPE_SLOTS_20,
    salt: str = "m5_search_lin_shape_v1",
) -> tuple[str, int]:
    """Deterministically pick linear shape from `shape_slots` and its O(1) per-shape draw index."""
    n_slots = len(shape_slots)
    ep_s, pos_s = divmod(int(dom_idx), n_slots)
    rng_s = random.Random((_mix_hash if hash_fn is None else hash_fn)(base_seed, ep_s, salt))
    order_s = list(range(n_slots))
    rng_s.shuffle(order_s)
    shape = str(shape_slots[order_s[pos_s]])
    quota_s = shape_slots.count(shape)
    prior_in_ep = sum(1 for idx_p in order_s[:pos_s] if shape_slots[idx_p] == shape)
    return shape, ep_s * quota_s + prior_in_ep


def sample_search_ticket(iter_idx: int, cfg: SearchDistillConfig) -> SearchTicket:
    """Statelessly sample one multi-domain Hflash ticket at `iter_idx` (strictly train seed band)."""
    base_seed = int(cfg.seed)
    include_siso = bool(getattr(cfg, "include_siso", False))
    hfn = _resolve_ticket_hash(getattr(cfg, "ticket_hash_mode", "full"))
    dom, dom_idx = _search_slot_domain_and_index(
        iter_idx,
        base_seed,
        enable_mother=bool(cfg.use_mother_graph),
        include_siso=include_siso,
        hash_fn=hfn,
    )
    env_seed = _train_seed(iter_idx, base_seed, "search_env", hash_fn=hfn)
    wo_seed = _train_seed(iter_idx, base_seed, "search_wo", hash_fn=hfn)
    search_seed = _train_seed(iter_idx, base_seed, "search_act", hash_fn=hfn)

    prior_mode: Literal["full", "primary_only", "mixed", "none"] = _deck_pick(
        _SEARCH_PRIOR_SLOTS_20, iter_idx, base_seed, "m5_search_prior_v1", hash_fn=hfn
    )

    h_cold = _u64_float(hfn(base_seed, iter_idx, "m5_search_cold_v1"))
    cold_prob = 0.40 if prior_mode == "none" else 0.25
    if (h_cold < cold_prob) or int(cfg.max_prehistory) <= 0:
        pre_steps = 0
        pre_mode = "cold_start"
    else:
        raw_pre = int(
            _SEARCH_PREHIST_LEN_CHOICES[
                int(hfn(base_seed, iter_idx, "m5_search_prelen_v1") % len(_SEARCH_PREHIST_LEN_CHOICES))
            ]
        )
        cap_pre = min(int(cfg.max_prehistory), max(4, int(cfg.episode_steps) // 2))
        pre_steps = min(raw_pre, cap_pre)
        modes = _SEARCH_PREHIST_MODES_BLIND if prior_mode == "none" else _SEARCH_PREHIST_MODES
        pre_mode = str(modes[int(hfn(base_seed, iter_idx, "m5_search_premode_v1") % len(modes))])

    h_quiet = _u64_float(hfn(base_seed, iter_idx, "m5_search_quiet_v1"))
    h_wired = _u64_float(hfn(base_seed, iter_idx, "m5_search_wired_v1"))

    if dom == "hflash_linear":
        shape_slots = _SEARCH_LINEAR_SHAPE_SLOTS_SISO_20 if include_siso else _SEARCH_LINEAR_SHAPE_SLOTS_20
        shape_salt = "m5_search_lin_shape_siso_v1" if include_siso else "m5_search_lin_shape_v1"
        if bool(getattr(cfg, "prioritize_long_cross", False)):
            shape, shape_draw_idx = _linear_shape_and_draw_index(
                dom_idx, base_seed, hash_fn=hfn, shape_slots=shape_slots, salt=shape_salt
            )
            dims = _SEARCH_LINEAR_SHAPE_DIMS[shape]
            family = str(_deck_pick(_SEARCH_LINEAR_FAMILY_DECK, shape_draw_idx, base_seed, f"m5_search_lin_fam_{shape}_v2", hash_fn=hfn))
            quiet = (h_quiet < 0.08) and (
                family not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition")
            )
            if include_siso:
                wired_prob = (
                    0.65
                    if family == "multi_fault_stress"
                    else (0.50 if shape in ("1x1", "1x1_dv", "2x1", "2x2", "12x5") else 0.35)
                )
            else:
                wired_prob = 0.65 if family == "multi_fault_stress" else 0.50
        else:
            shape = str(_deck_pick(shape_slots, dom_idx, base_seed, shape_salt, hash_fn=hfn))
            dims = _SEARCH_LINEAR_SHAPE_DIMS[shape]
            family = str(_deck_pick(_SEARCH_LINEAR_FAMILY_DECK, dom_idx, base_seed, "m5_search_lin_fam_v1", hash_fn=hfn))
            quiet = (h_quiet < 0.08) and (
                family not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition")
            )
            # Mix wired & unwired cleanly so BOTH dev-linear-* (unwired) AND dev-wired-normal / dev-fault improve!
            if include_siso:
                wired_prob = (
                    0.65
                    if family == "multi_fault_stress"
                    else (0.50 if shape in ("1x1", "1x1_dv", "2x1", "2x2", "12x5") else 0.35)
                )
            else:
                wired_prob = 0.65 if family == "multi_fault_stress" else (0.50 if shape == "12x5" else 0.35)
        wired = bool(cfg.use_work_order) and (h_wired < wired_prob)
        if shape == "48x20":
            bsz = min(int(cfg.batch_size), int(cfg.max_batch_48))
        elif shape == "24x10":
            bsz = min(int(cfg.batch_size), int(cfg.max_batch_24))
        else:
            bsz = int(cfg.batch_size)
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_linear",
            domain_draw_idx=int(dom_idx),
            family=family,
            shape=shape,
            dims=dims,
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    if dom == "hflash_stitch":
        stitch_mode, n_loops = _deck_pick(
            _SEARCH_STITCH_COMBO_DECK_8,
            dom_idx,
            base_seed,
            "m5_search_stitch_combo_v1",
            hash_fn=hfn,
        )
        n_loops = int(n_loops)
        if stitch_mode == "independent_stitch":
            c_tot, m_tot, n_blk = n_loops, n_loops, n_loops
            shape_str = f"stitch_indep_{n_loops}x{n_loops}"
            comp_topo: Optional[str] = None
        else:
            cpl_deck = (
                _SEARCH_STITCH_COUPLED_SHAPES_SMALL
                if n_loops <= 4
                else _SEARCH_STITCH_COUPLED_SHAPES_LARGE
            )
            c_sub, m_sub = _deck_pick(
                cpl_deck,
                dom_idx,
                base_seed,
                f"m5_search_stitch_cpl_{n_loops}_v1",
                hash_fn=hfn,
            )
            n_indep = max(1, n_loops - int(c_sub))
            c_tot = int(c_sub) + n_indep
            m_tot = int(m_sub) + n_indep
            n_blk = 1 + n_indep
            shape_str = f"stitch_shared_{c_tot}x{m_tot}_c{int(c_sub)}x{int(m_sub)}"
            comp_topo = f"{int(c_sub)}x{int(m_sub)}"
        bsz = min(int(cfg.batch_size), int(cfg.max_batch_24)) if c_tot >= 24 else int(cfg.batch_size)
        wired = bool(cfg.use_work_order) and (h_wired < 0.45)
        quiet = h_quiet < 0.08
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_stitch",
            domain_draw_idx=int(dom_idx),
            family=str(stitch_mode),
            shape=shape_str,
            dims=(int(c_tot), int(m_tot), 0, int(n_blk)),
            comp_z=None,
            comp_topology=comp_topo,
            mother_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    if dom == "hflash_mech":
        plant_name = str(_deck_pick(_SEARCH_MECH_PLANT_DECK, dom_idx, base_seed, "m5_search_mech_v1", hash_fn=hfn))
        nx = M5_TRAIN_MECH_NX.get(plant_name, 8)
        is_heavy = (nx >= 40) or (plant_name in M5_TRAIN_MECH_DAE)
        bsz = min(
            int(cfg.batch_size),
            int(cfg.max_batch_mech_heavy if is_heavy else cfg.max_batch_mech),
        )
        wired = bool(cfg.use_work_order) and (h_wired < 0.40)
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_mech",
            domain_draw_idx=int(dom_idx),
            family=plant_name,
            shape="mech",
            dims=None,
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=(h_quiet < 0.08),
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    if dom == "hflash_mother" and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0:
        topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, dom_idx, base_seed, "m5_search_mother_v1", hash_fn=hfn))
        bsz = min(int(cfg.batch_size), int(cfg.max_batch_mother))
        wired = bool(cfg.use_work_order) and (h_wired < 0.50)
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_mother",
            domain_draw_idx=int(dom_idx),
            family=f"mother:{topo}",
            shape="mother",
            dims=None,
            comp_z=None,
            comp_topology=None,
            mother_topology=topo,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=(h_quiet < 0.06),
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    # hflash_comp: 60/60 stratified train compositional combos
    c_fam, c_z, c_topo = _deck_pick(M5_COMP_COMBOS, dom_idx, base_seed, "m5_search_comp_v1", hash_fn=hfn)
    bsz = min(int(cfg.batch_size), int(cfg.max_batch_comp))
    wired = bool(cfg.use_work_order) and (h_wired < 0.40)
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_comp",
        domain_draw_idx=int(dom_idx),
        family=f"{c_fam}:{c_z}z:{c_topo}",
        shape=f"comp_{c_z}z",
        dims=None,
        comp_z=int(c_z),
        comp_topology=str(c_topo),
        mother_topology=None,
        prior_mode=prior_mode,
        prehistory_steps=pre_steps,
        prehistory_mode=pre_mode,
        quiet=(h_quiet < 0.06),
        use_work_order=wired,
        batch_size=max(1, bsz),
        env_seed=env_seed,
        wo_seed=wo_seed,
        search_seed=search_seed,
    )


# ==============================================================================
# Hflash Multi-Loop Block-Diagonal Stitching & Shared-Resource Contention (#591)
# ==============================================================================
def _parse_stitch_ticket_spec(ticket: SearchTicket) -> tuple[str, int, int, int]:
    """Resolve `(stitch_mode, n_loops, c_sub, m_sub)` cleanly from `SearchTicket`."""
    mode = str(ticket.family).strip()
    if mode not in _SEARCH_STITCH_MODES:
        raise ValueError(
            f"Unsupported hflash_stitch family={mode!r}; expected one of {_SEARCH_STITCH_MODES}"
        )
    if ticket.dims is not None and len(ticket.dims) >= 2 and int(ticket.dims[0]) >= 2:
        n_loops = int(ticket.dims[0])
    else:
        n_loops = 8
        for tok in str(ticket.shape).replace("-", "_").split("_"):
            if "x" in tok and not tok.startswith("c"):
                left = tok.split("x", 1)[0]
                if left.isdigit():
                    n_loops = int(left)
                    break

    if mode == "independent_stitch":
        return mode, max(2, n_loops), 0, 0

    c_sub, m_sub = 0, 0
    topo_str = str(ticket.comp_topology or "").strip()
    if "x" in topo_str:
        parts = topo_str.split("x", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            c_sub, m_sub = int(parts[0]), int(parts[1])
    if c_sub <= 0 or m_sub <= 0:
        for tok in str(ticket.shape).split("_"):
            if tok.startswith("c") and "x" in tok[1:]:
                parts = tok[1:].split("x", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    c_sub, m_sub = int(parts[0]), int(parts[1])
                    break
    if c_sub <= 0 or m_sub <= 0:
        cpl_deck = (
            _SEARCH_STITCH_COUPLED_SHAPES_SMALL
            if n_loops <= 4
            else _SEARCH_STITCH_COUPLED_SHAPES_LARGE
        )
        c_sub, m_sub = cpl_deck[int(_mix_hash(ticket.env_seed, n_loops, "stitch_cpl_fb") % len(cpl_deck))]

    c_sub = max(2, min(c_sub, max(2, n_loops - 1)))
    m_sub = max(2, min(m_sub, c_sub))
    return mode, max(c_sub + 1, n_loops), c_sub, m_sub


def _enforce_shared_resource_coupling(
    b_cpl: ProcessBatch,
    *,
    seed: int,
    quiet: bool,
    handover_tick: int,
    control_horizon: int,
) -> ProcessBatch:
    """Guarantee strong physical shared-resource off-diagonal coupling (`0.5-2.0x` diag) + equilibrium.

    Operates strictly on canonical CPU float32 `b_cpl` (`permute_slots=False`, shape `(c_sub, m_sub)`):
      - Preserves primary paired gain signs (100% consistent with `c['psign']`).
      - Populates all off-diagonal `(i, j)` inside `(c_sub, m_sub)` (including shared header CV rows
        `i >= m_sub` in `3x2`/`4x3`) with strong physical coupling `0.55-1.85x` primary gain magnitude,
        guaranteed strictly well-conditioned (`sv_min / sv_max >= 0.16` via skew-sign fallback when a
        symmetric header draw lands near singularity).
      - Populates realistic stable FOPDT dynamics (`p1r`, `p2r`, `c0r=1`, `c1r=0`, `dead in [0, 6]`)
        on any newly activated off-diagonal edge.
      - Compensates `P['bias']` and `c['bias']` by `-dK @ start['ue']` for exact `k=0` equilibrium.
      - Adds realistic shared-resource slew disparity & `CapSpec` curtailment inside `[0:m_sub]` on
        non-quiet episodes without ever touching outside independent loops.
    """
    n = int(b_cpl.n)
    c_sub = int(b_cpl.ncv)
    m_sub = int(b_cpl.nmv)
    nseg = int(b_cpl.nseg)
    dt = b_cpl.dtype

    p_segs = [view_fields(b_cpl.P[:, e], b_cpl.lay) for e in range(nseg)]
    p_segs = [{k: v.clone() for k, v in d.items()} for d in p_segs]
    c_new = {k: v.clone() for k, v in b_cpl.c.items()}
    link0 = (c_new["link"] > 0.5).cpu()  # (B, c_sub, m_sub)
    ue0 = b_cpl.start["ue"].clone()  # (B, m_sub)
    K0 = p_segs[0]["K"][:, :, :m_sub].clone()
    dK = torch.zeros_like(K0)

    rng = random.Random(int(_mix_hash(seed, c_sub, m_sub, "stitch_shared_cpl_v1")) & 0x7FFFFFFF)

    for u in range(n):
        k_u = K0[u].clone()  # (c_sub, m_sub)
        p_rows: list[int] = []
        used_rows: set[int] = set()
        for j in range(m_sub):
            linked = [i for i in range(c_sub) if bool(link0[u, i, j].item()) and i not in used_rows]
            if linked:
                r_j = linked[0]
            else:
                cand_r = [i for i in range(c_sub) if i not in used_rows]
                r_j = max(cand_r, key=lambda i: abs(float(k_u[i, j].item()))) if cand_r else (j % c_sub)
            p_rows.append(r_j)
            used_rows.add(r_j)

        # Ensure primary paired gains are well above zero while keeping exact original sign
        diag_abs = []
        diag_sgn = []
        for j in range(m_sub):
            r_j = p_rows[j]
            val = float(k_u[r_j, j].item())
            sgn = 1.0 if val >= 0.0 else -1.0
            mag = max(abs(val), 0.50)
            k_u[r_j, j] = sgn * mag
            diag_abs.append(mag)
            diag_sgn.append(sgn)

        med_diag = sorted(diag_abs)[len(diag_abs) // 2]
        # Archetype A (shared utility header, coherent header sign) vs B (coupled recycle/cascade)
        use_header_arch = rng.random() < 0.55
        hdr_sign = -1.0 if rng.random() < 0.5 else 1.0

        # Populate square cross-loop off-diagonal entries with 0.55..1.85x primary gain
        for r_idx in range(m_sub):
            row_i = p_rows[r_idx]
            d_i = diag_abs[r_idx]
            for j in range(m_sub):
                if j == r_idx:
                    continue
                cur_val = float(k_u[row_i, j].item())
                if 0.52 * d_i <= abs(cur_val) <= 1.95 * d_i:
                    continue
                if use_header_arch:
                    alpha = rng.uniform(0.55, 1.35)
                    sgn_ij = -diag_sgn[r_idx] * diag_sgn[j] if rng.random() < 0.75 else (diag_sgn[r_idx] * diag_sgn[j])
                else:
                    alpha = rng.uniform(0.65, 1.85) if ((r_idx + 1) % m_sub == j) else rng.uniform(0.52, 1.25)
                    sgn_ij = (1.0 if r_idx < j else -1.0) * diag_sgn[r_idx] * diag_sgn[j]
                k_u[row_i, j] = sgn_ij * alpha * d_i

        # Check conditioning of the m_sub x m_sub primary balance matrix; skew-sign fallback guarantees nonsingular
        A_sq = torch.stack([k_u[p_rows[r_idx]] for r_idx in range(m_sub)], dim=0)
        sv = torch.linalg.svdvals(A_sq.float())
        if float(sv[-1].item()) < max(0.15, 0.18 * float(sv[0].item())):
            for r_idx in range(m_sub):
                row_i = p_rows[r_idx]
                for j in range(r_idx + 1, m_sub):
                    row_j = p_rows[j]
                    # Make D^{-1} K_off skew-symmetric in sign -> mathematically guaranteed sv_min >= min(|d|)
                    desired_prod = -diag_sgn[r_idx] * diag_sgn[j]
                    cur_ji = float(k_u[row_j, r_idx].item())
                    sgn_ji = 1.0 if cur_ji >= 0.0 else -1.0
                    k_u[row_i, j] = (desired_prod * sgn_ji) * abs(float(k_u[row_i, j].item()))

        # Extra shared-header / shared-inventory CV rows (e.g. row 2 in 3x2, row 3 in 4x3) couple to ALL m_sub MVs!
        extra_rows = [i for i in range(c_sub) if i not in used_rows]
        for ex_i in extra_rows:
            for j in range(m_sub):
                cur_val = float(k_u[ex_i, j].item())
                if 0.52 * med_diag <= abs(cur_val) <= 1.95 * med_diag:
                    continue
                alpha_ex = rng.uniform(0.60, 1.75)
                sgn_ex = hdr_sign * diag_sgn[j] if use_header_arch else (1.0 if rng.random() < 0.5 else -1.0)
                k_u[ex_i, j] = sgn_ex * alpha_ex * med_diag

        dK[u] = k_u - K0[u]

        # Populate clean stable FOPDT dynamics on any newly activated off-diagonal edge
        for i in range(c_sub):
            for j in range(m_sub):
                if abs(float(K0[u, i, j].item())) < 1e-4 and abs(float(k_u[i, j].item())) >= 1e-4:
                    tau1 = rng.uniform(3.0, 18.0)
                    tau2 = tau1 * rng.uniform(0.30, 0.70)
                    dead_ij = float(rng.randint(0, 6))
                    for e in range(nseg):
                        p_segs[e]["p1r"][u, i, j] = -1.0 / tau1
                        p_segs[e]["p2r"][u, i, j] = -1.0 / tau2
                        p_segs[e]["p1i"][u, i, j] = 0.0
                        p_segs[e]["p2i"][u, i, j] = 0.0
                        p_segs[e]["c0r"][u, i, j] = 1.0
                        p_segs[e]["c0i"][u, i, j] = 0.0
                        p_segs[e]["c1r"][u, i, j] = 0.0
                        p_segs[e]["c1i"][u, i, j] = 0.0
                        p_segs[e]["dead"][u, i, j] = dead_ij

    # Apply K_new proportionally across all segments (prevents additive cancellation on PROC segments!)
    # and apply exact k=0 equilibrium bias compensation.
    K0_new = K0 + dK
    bias_shift0 = torch.bmm(dK, ue0.unsqueeze(-1)).squeeze(-1)  # (B, c_sub)
    for e in range(nseg):
        K_orig_e = p_segs[e]["K"][:, :, :m_sub]
        if e == 0:
            K_e_new = K0_new
        else:
            changed = (K_orig_e - K0).abs() > 1e-6
            has_k0 = K0.abs() > 1e-4
            safe_k0 = torch.where(has_k0, K0, torch.ones_like(K0))
            ratio_e = (K_orig_e / safe_k0).clamp(0.55, 1.80)
            K_e_new = torch.where(changed & has_k0, K0_new * ratio_e, K0_new)
        dK_e = K_e_new - K_orig_e
        p_segs[e]["K"][:, :, :m_sub] = K_e_new
        p_segs[e]["bias"] = p_segs[e]["bias"] - torch.bmm(dK_e, ue0.unsqueeze(-1)).squeeze(-1)
    c_new["bias"] = c_new["bias"] - bias_shift0
    P_new = torch.stack([flatten_fields(p_e, PR.SEG_FIELDS) for p_e in p_segs], dim=1)

    # Shared-resource MV slew disparity + curtailment conflict (CapSpec) strictly inside [0:m_sub]
    cap_new = b_cpl.cap
    if not quiet:
        slew_new = c_new["slew"].clone()
        for u in range(n):
            if rng.random() < 0.50 and m_sub >= 2:
                j_slow = rng.randrange(m_sub)
                slew_new[u, j_slow] = (slew_new[u, j_slow] * rng.uniform(0.42, 0.68)).clamp_min(0.008)
        c_new["slew"] = slew_new

        if cap_new is None and m_sub >= 2:
            cap_act = torch.zeros((n, m_sub), dtype=torch.bool)
            cap_k0 = torch.zeros((n, m_sub), dtype=torch.long)
            cap_dur = torch.ones((n, m_sub), dtype=torch.long)
            cap_lo = torch.zeros((n, m_sub), dtype=dt)
            cap_hi = torch.ones((n, m_sub), dtype=dt)
            expose_obs = torch.zeros((n,), dtype=torch.bool)
            narrow_lim = torch.zeros((n,), dtype=torch.bool)
            un0 = b_cpl.start["un"]
            k0_lo = max(6, int(handover_tick) // 2)
            k0_hi = max(k0_lo + 12, int(handover_tick) + max(24, int(control_horizon) // 2))
            dur_hi = max(48, min(140, max(48, int(control_horizon))))
            for u in range(n):
                if rng.random() < 0.65:
                    j_cap = rng.randrange(m_sub)
                    cap_act[u, j_cap] = True
                    cap_k0[u, j_cap] = rng.randint(k0_lo, k0_hi)
                    cap_dur[u, j_cap] = rng.randint(36, dur_hi)
                    d_cut = rng.uniform(0.16, 0.32)
                    u_nom = float(un0[u, j_cap].item())
                    if rng.random() < 0.50:
                        cap_hi[u, j_cap] = max(0.08, min(0.82, u_nom - d_cut))
                    else:
                        cap_lo[u, j_cap] = max(0.18, min(0.92, u_nom + d_cut))
                    exp_u = rng.random() < 0.85
                    expose_obs[u] = exp_u
                    narrow_lim[u] = exp_u and (rng.random() < 0.50)
            if bool(cap_act.any()):
                cap_new = CapSpec(
                    active=cap_act,
                    k0=cap_k0,
                    dur=cap_dur,
                    cap_lo=cap_lo,
                    cap_hi=cap_hi,
                    expose_obs=expose_obs,
                    narrow_lim=narrow_lim,
                )

    return ProcessBatch(
        n=b_cpl.n,
        dims=(b_cpl.ncv, b_cpl.nmv, b_cpl.nd, b_cpl.nq),
        P=P_new,
        lay=b_cpl.lay,
        T=b_cpl.T.clone(),
        tlay=b_cpl.tlay,
        c=c_new,
        start={k: v.clone() for k, v in b_cpl.start.items()},
        seg_k=b_cpl.seg_k.clone(),
        kinds=b_cpl.kinds.clone(),
        ramp=b_cpl.ramp.clone(),
        hold_k=b_cpl.hold_k.clone(),
        k_first=b_cpl.k_first.clone(),
        settled_k=b_cpl.settled_k.clone(),
        tgt_ramp=b_cpl.tgt_ramp.clone() if b_cpl.tgt_ramp is not None else None,
        s0=b_cpl.s0,
        dmax=b_cpl.dmax,
        seed=b_cpl.seed,
        faults=b_cpl.faults,
        cap=cap_new,
        row_perm=None,
        mv_perm=None,
        blind=b_cpl.blind,
        family_id=b_cpl.family_id.clone() if b_cpl.family_id is not None else None,
        meta=dict(b_cpl.meta),
    )


def _stitch_linear_sub_batches(
    sub_batches: Sequence[ProcessBatch],
    *,
    seed: int,
    quiet: bool,
    total_h: int,
    permute_slots: bool = True,
    zone_loop_indices: Sequence[int] = (),
    row_names: Optional[Sequence[str]] = None,
    mv_names: Optional[Sequence[str]] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> ProcessBatch:
    """Block-diagonally stitch `L` canonical linear `ProcessBatch`es into one unified `ProcessBatch`.

    Guarantees:
      - Exact zero off-block `K` across all `(CV, MV)`, `(CV, D)`, and `(CV, Q)` pairs on all segments.
      - `c['warp'] == 0` (`phi == 1.0` strictly), eliminating cross-loop scalar time-scale leakage.
      - `c['mech'] == 0`, `c['linear'] == 1` (`has_linear == 1.0`).
      - Staggered independent sub-block event timelines merged into `nseg_out <= NSEG` slots with exact
        carry-forward (`P1 == P0` and `T1 == T0` on non-transitioning blocks).
      - Optional conversion of selected `1x1` loops to true zone CVs (`zon=1, trk=0`).
      - Full per-unit random `(row_perm, mv_perm)` permutation when `permute_slots=True`.
    """
    if not sub_batches:
        raise ValueError("_stitch_linear_sub_batches requires at least one sub-batch")
    b0 = sub_batches[0]
    B = int(b0.n)
    dt = b0.dtype
    L = len(sub_batches)
    dmax = int(b0.dmax)

    c_offs: list[int] = []
    m_offs: list[int] = []
    d_offs: list[int] = []
    q_offs: list[int] = []
    C_tot = M_tot = D_tot = Q_tot = 0
    for sb in sub_batches:
        assert int(sb.n) == B, f"Mismatched sub-batch size {sb.n} != {B}"
        c_offs.append(C_tot)
        m_offs.append(M_tot)
        d_offs.append(D_tot)
        q_offs.append(Q_tot)
        C_tot += int(sb.ncv)
        M_tot += int(sb.nmv)
        D_tot += int(sb.nd)
        Q_tot += int(sb.nq)
    assert D_tot == Q_tot, f"Expected equal D and Q storage dims, got D={D_tot}, Q={Q_tot}"
    NDQ_tot = D_tot + Q_tot
    NU_tot = M_tot + NDQ_tot

    # 1. Merge asynchronous sub-block event timelines into `nseg_out <= NSEG` slots
    nseg_out = 1 if quiet else min(NSEG, max(4, int(total_h) // 48 + 2))
    seg_k_out = torch.full((B, nseg_out), BIG, dtype=torch.long)
    seg_k_out[:, 0] = 0
    kinds_out = torch.full((B, nseg_out), -1, dtype=torch.long)
    ramp_out = torch.zeros((B, nseg_out), dtype=dt)
    tgt_ramp_out = torch.zeros((B, nseg_out), dtype=torch.long)
    hold_k_out = torch.full((B, nseg_out), BIG, dtype=torch.long)
    hold_k_out[:, 0] = 0
    settled_k_out = torch.full((B, nseg_out), BIG, dtype=torch.long)
    settled_k_out[:, 0] = 0
    slot_sub_seg = torch.zeros((B, nseg_out, L), dtype=torch.long)

    max_ev_tick = max(HORIZON, int(total_h) + 64)
    if nseg_out > 1:
        s_max = nseg_out - 1
        sb_seg_k = [sb.seg_k.cpu() for sb in sub_batches]
        sb_kinds = [sb.kinds.cpu() for sb in sub_batches]
        sb_ramp = [sb.ramp.cpu() for sb in sub_batches]
        sb_tramp = [sb.tgt_ramp.cpu() if sb.tgt_ramp is not None else torch.zeros_like(sb.seg_k.cpu()) for sb in sub_batches]
        sb_hold = [sb.hold_k.cpu() for sb in sub_batches]
        sb_set = [sb.settled_k.cpu() for sb in sub_batches]
        for u in range(B):
            events: list[tuple[int, int, int]] = []
            for l_i, sb in enumerate(sub_batches):
                for e_i in range(1, int(sb.nseg)):
                    kv = int(sb_seg_k[l_i][u, e_i].item())
                    if 0 < kv < max_ev_tick:
                        events.append((kv, l_i, e_i))
            if not events:
                continue
            events.sort(key=lambda x: (x[0], x[1], x[2]))
            # Group exact tick ties
            tick_groups: list[tuple[int, list[tuple[int, int, int]]]] = []
            for ev in events:
                if tick_groups and tick_groups[-1][0] == ev[0]:
                    tick_groups[-1][1].append(ev)
                else:
                    tick_groups.append((ev[0], [ev]))
            # Coalesce evenly into <= s_max contiguous time buckets if needed
            if len(tick_groups) <= s_max:
                buckets = tick_groups
            else:
                buckets = []
                g_cnt = len(tick_groups)
                for b_i in range(s_max):
                    lo_g = (b_i * g_cnt) // s_max
                    hi_g = ((b_i + 1) * g_cnt) // s_max
                    merged_evs = [ev for _t, evs in tick_groups[lo_g:hi_g] for ev in evs]
                    t_rep = tick_groups[lo_g][0]
                    buckets.append((t_rep, merged_evs))
            # Enforce strictly increasing slot ticks
            slot_ticks: list[int] = []
            prev_t = 0
            for t_raw, _evs in buckets:
                t_eff = max(prev_t + 1, int(t_raw))
                slot_ticks.append(t_eff)
                prev_t = t_eff
            cur_e = [0] * L
            n_b = len(buckets)
            for s_i in range(n_b):
                s_slot = s_i + 1
                t_s = slot_ticks[s_i]
                _t_raw, evs = buckets[s_i]
                seg_k_out[u, s_slot] = t_s
                max_r = 0.0
                max_tr = 0
                max_hd = 0
                max_sd = 0
                first_kind = -1
                for _kv, l_i, e_i in evs:
                    if e_i > cur_e[l_i]:
                        cur_e[l_i] = e_i
                    k_orig = int(sb_seg_k[l_i][u, e_i].item())
                    r_v = float(sb_ramp[l_i][u, e_i].item())
                    tr_v = int(sb_tramp[l_i][u, e_i].item())
                    hd_v = max(0, int(sb_hold[l_i][u, e_i].item()) - k_orig)
                    sd_v = max(0, int(sb_set[l_i][u, e_i].item()) - k_orig)
                    if first_kind < 0:
                        first_kind = int(sb_kinds[l_i][u, e_i].item())
                    if r_v > max_r:
                        max_r = r_v
                    if tr_v > max_tr:
                        max_tr = tr_v
                    if hd_v > max_hd:
                        max_hd = hd_v
                    if sd_v > max_sd:
                        max_sd = sd_v
                if s_i + 1 < n_b:
                    max_span = max(0, slot_ticks[s_i + 1] - t_s - 1)
                    max_r = min(max_r, float(max_span))
                    max_tr = min(max_tr, max_span)
                kinds_out[u, s_slot] = first_kind
                ramp_out[u, s_slot] = max_r
                tgt_ramp_out[u, s_slot] = max_tr
                hold_k_out[u, s_slot] = t_s + max_hd
                settled_k_out[u, s_slot] = t_s + max_sd
                for l_i in range(L):
                    slot_sub_seg[u, s_slot, l_i] = cur_e[l_i]
            for s_slot in range(n_b + 1, nseg_out):
                for l_i in range(L):
                    slot_sub_seg[u, s_slot, l_i] = cur_e[l_i]

    k_first_out = (
        seg_k_out[:, 1].clamp(0, max(HORIZON, int(total_h)))
        if nseg_out > 1
        else torch.zeros((B,), dtype=torch.long)
    )

    # 2. Unpack sub-block P and T across segments and assemble exact block-diagonal P_out & T_out
    sb_P_views = [[view_fields(sb.P[:, e], sb.lay) for e in range(int(sb.nseg))] for sb in sub_batches]
    sb_T_views = [[view_fields(sb.T[:, e], sb.tlay) for e in range(int(sb.nseg))] for sb in sub_batches]
    sb_P_stacked = [
        {q: torch.stack([sb_P_views[l_i][e][q] for e in range(int(sub_batches[l_i].nseg))], dim=1) for q in PR.SEG_FIELDS}
        for l_i in range(L)
    ]
    sb_T_stacked = [
        {q: torch.stack([sb_T_views[l_i][e][q] for e in range(int(sub_batches[l_i].nseg))], dim=1) for q in PR.TASK_FIELDS}
        for l_i in range(L)
    ]

    def _gather_sub(tensor_b_s: torch.Tensor, idx_b_s: torch.Tensor) -> torch.Tensor:
        # tensor_b_s: (B, nseg_sub, *rest), idx_b_s: (B, nseg_out) -> (B, nseg_out, *rest)
        extra_dims = tensor_b_s.ndim - 2
        idx_exp = idx_b_s.view(B, nseg_out, *([1] * extra_dims)).expand(B, nseg_out, *tensor_b_s.shape[2:])
        return torch.gather(tensor_b_s, 1, idx_exp)

    # Allocate stitched segment dicts `(B, nseg_out, ...)` with exact off-block zeros for K and safe poles
    P_out_d: dict[str, torch.Tensor] = {
        "K": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "p1r": torch.full((B, nseg_out, C_tot, NU_tot), -0.1, dtype=dt),
        "p1i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "p2r": torch.full((B, nseg_out, C_tot, NU_tot), -0.2, dtype=dt),
        "p2i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c0r": torch.ones((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c0i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c1r": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c1i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "dead": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "gam": torch.zeros((B, nseg_out, M_tot), dtype=dt),
        "fs": torch.zeros((B, nseg_out, M_tot), dtype=dt),
        "fd": torch.zeros((B, nseg_out, M_tot), dtype=dt),
        "tlag": torch.ones((B, nseg_out, C_tot), dtype=dt),
        "wa": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "wb": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "wc": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "bias": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "dlev": torch.zeros((B, nseg_out, NDQ_tot), dtype=dt),
    }
    T_out_d: dict[str, torch.Tensor] = {}
    for q in PR.TASK_FIELDS:
        dim_sz = M_tot if q in ("ulo", "uhi") else C_tot
        T_out_d[q] = torch.zeros((B, nseg_out, dim_sz), dtype=dt)

    _PAIR_SEG_KEYS = ("K", "p1r", "p1i", "p2r", "p2i", "c0r", "c0i", "c1r", "c1i", "dead")
    _MV_SEG_KEYS = ("gam", "fs", "fd")
    _CV_SEG_KEYS = ("tlag", "wa", "wb", "wc", "bias")

    for l_i, sb in enumerate(sub_batches):
        c0, c1 = c_offs[l_i], c_offs[l_i] + int(sb.ncv)
        m0, m1 = m_offs[l_i], m_offs[l_i] + int(sb.nmv)
        d0, d1 = d_offs[l_i], d_offs[l_i] + int(sb.nd)
        q0, q1 = q_offs[l_i], q_offs[l_i] + int(sb.nq)
        idx_l = slot_sub_seg[:, :, l_i]
        m_sb, d_sb, q_sb = int(sb.nmv), int(sb.nd), int(sb.nq)

        for key in _PAIR_SEG_KEYS:
            val_l = _gather_sub(sb_P_stacked[l_i][key], idx_l)  # (B, nseg_out, c_l, nu_l)
            P_out_d[key][:, :, c0:c1, m0:m1] = val_l[:, :, :, :m_sb]
            if d_sb > 0:
                P_out_d[key][:, :, c0:c1, M_tot + d0 : M_tot + d1] = val_l[:, :, :, m_sb : m_sb + d_sb]
            if q_sb > 0:
                P_out_d[key][:, :, c0:c1, M_tot + D_tot + q0 : M_tot + D_tot + q1] = val_l[
                    :, :, :, m_sb + d_sb : m_sb + d_sb + q_sb
                ]
        for key in _MV_SEG_KEYS:
            P_out_d[key][:, :, m0:m1] = _gather_sub(sb_P_stacked[l_i][key], idx_l)
        for key in _CV_SEG_KEYS:
            P_out_d[key][:, :, c0:c1] = _gather_sub(sb_P_stacked[l_i][key], idx_l)
        if d_sb > 0 or q_sb > 0:
            dlev_l = _gather_sub(sb_P_stacked[l_i]["dlev"], idx_l)
            if d_sb > 0:
                P_out_d["dlev"][:, :, d0:d1] = dlev_l[:, :, :d_sb]
            if q_sb > 0:
                P_out_d["dlev"][:, :, D_tot + q0 : D_tot + q1] = dlev_l[:, :, d_sb : d_sb + q_sb]

        for key in PR.TASK_FIELDS:
            tv_l = _gather_sub(sb_T_stacked[l_i][key], idx_l)
            if key in ("ulo", "uhi"):
                T_out_d[key][:, :, m0:m1] = tv_l
            else:
                T_out_d[key][:, :, c0:c1] = tv_l

    # Recompute exact blo/bhi across merged timeline
    T_out_d["blo"][:, 0] = T_out_d["alo"][:, 0]
    T_out_d["bhi"][:, 0] = T_out_d["ahi"][:, 0]
    for s_i in range(1, nseg_out):
        T_out_d["blo"][:, s_i] = torch.minimum(T_out_d["alo"][:, s_i], T_out_d["alo"][:, s_i - 1])
        T_out_d["bhi"][:, s_i] = torch.maximum(T_out_d["ahi"][:, s_i], T_out_d["ahi"][:, s_i - 1])

    # 3. Assemble static `c` dict (exact block-diagonal link, warp=0 -> phi==1, mech=0 -> has_linear==1)
    _CV_C_KEYS_FLOAT = (
        "trk", "zon", "dvr", "prc", "rst", "spr", "stock", "iz", "integ", "tint", "lam",
        "vc", "nlag", "bias", "bandf", "sband", "rowm", "mrow", "as", "nw", "cn_a", "cn_s",
        "quant", "an_T", "an_ph", "spike", "bad", "od_a", "od_l", "od_s",
    )
    _MV_C_KEYS_FLOAT = ("mvm", "aa", "slew", "c_seat", "psign")
    _DIST_C_KEYS = ("dact", "ou_a", "ou_s", "pulse_amp", "pulse_duty", "pulse_ph", "pulse_sharp", "pulse_w")
    _PER_C_KEYS = ("per_amp", "per_ph", "per_w")

    c_out: dict[str, torch.Tensor] = {}
    for key in _CV_C_KEYS_FLOAT:
        c_out[key] = torch.cat([sb.c[key] for sb in sub_batches], dim=1)
    c_out["curve_kind"] = torch.cat([sb.c["curve_kind"].long() for sb in sub_batches], dim=1)
    dvsel_parts = [sb.c["dvsel"].long() + d_offs[l_i] for l_i, sb in enumerate(sub_batches)]
    c_out["dvsel"] = torch.cat(dvsel_parts, dim=1)
    if any("trip_lo" in sb.c for sb in sub_batches):
        c_out["trip_lo"] = torch.cat(
            [
                sb.c["trip_lo"] if "trip_lo" in sb.c else torch.full((B, int(sb.ncv)), float("-inf"), dtype=dt)
                for sb in sub_batches
            ],
            dim=1,
        )
        c_out["trip_hi"] = torch.cat(
            [
                sb.c["trip_hi"] if "trip_hi" in sb.c else torch.full((B, int(sb.ncv)), float("inf"), dtype=dt)
                for sb in sub_batches
            ],
            dim=1,
        )

    for key in _MV_C_KEYS_FLOAT:
        c_out[key] = torch.cat([sb.c[key] for sb in sub_batches], dim=1)
    if any("mvf" in sb.c for sb in sub_batches):
        c_out["mvf"] = torch.cat([sb.c.get("mvf", sb.c["mvm"]) for sb in sub_batches], dim=1)

    link_out = torch.zeros((B, C_tot, M_tot), dtype=dt)
    for l_i, sb in enumerate(sub_batches):
        c0, c1 = c_offs[l_i], c_offs[l_i] + int(sb.ncv)
        m0, m1 = m_offs[l_i], m_offs[l_i] + int(sb.nmv)
        link_out[:, c0:c1, m0:m1] = sb.c["link"]
    c_out["link"] = link_out

    for key in _DIST_C_KEYS:
        d_parts = [sb.c[key][:, : int(sb.nd)] for sb in sub_batches if int(sb.nd) > 0]
        q_parts = [sb.c[key][:, int(sb.nd) : int(sb.nd) + int(sb.nq)] for sb in sub_batches if int(sb.nq) > 0]
        if d_parts or q_parts:
            c_out[key] = torch.cat(d_parts + q_parts, dim=1)
        else:
            c_out[key] = torch.zeros((B, 0), dtype=dt)

    h_per = next((int(sb.c["per_amp"].shape[-1]) for sb in sub_batches if "per_amp" in sb.c), 3)
    for key in _PER_C_KEYS:
        d_parts = [sb.c[key][:, : int(sb.nd)] for sb in sub_batches if int(sb.nd) > 0]
        q_parts = [sb.c[key][:, int(sb.nd) : int(sb.nd) + int(sb.nq)] for sb in sub_batches if int(sb.nq) > 0]
        if d_parts or q_parts:
            c_out[key] = torch.cat(d_parts + q_parts, dim=1)
        else:
            c_out[key] = torch.zeros((B, 0, h_per), dtype=dt)

    c_out["uact"] = torch.cat((c_out["mvm"], c_out["dact"]), dim=1)
    c_out["dt"] = b0.c["dt"].clone()
    c_out["warp"] = torch.zeros((B,), dtype=dt)  # Exact phi == 1.0 (zero cross-loop throughput warp leakage)
    c_out["jload"] = torch.zeros((B,), dtype=torch.long)
    c_out["uref"] = torch.full((B,), 0.5, dtype=dt)
    c_out["kap"] = torch.zeros((B,), dtype=dt)
    c_out["nm"] = c_out["mvm"].sum(dim=1)
    c_out["T"] = torch.stack([sb.c["T"] for sb in sub_batches], dim=1).amax(dim=1)
    c_out["rth"] = b0.c["rth"].clone()
    c_out["store"] = torch.zeros((B,), dtype=dt)
    c_out["arch"] = torch.zeros((B,), dtype=dt)
    c_out["linear"] = torch.ones((B,), dtype=dt)
    c_out["mech"] = torch.zeros((B,), dtype=dt)

    # 4. Assemble `start`
    start_out: dict[str, torch.Tensor] = {
        "un": torch.cat([sb.start["un"] for sb in sub_batches], dim=1),
        "u": torch.cat([sb.start["u"] for sb in sub_batches], dim=1),
        "ue": torch.cat([sb.start["ue"] for sb in sub_batches], dim=1),
        "v": torch.cat([sb.start["v"] for sb in sub_batches], dim=1),
        "tgt": T_out_d["tgt"][:, 0].clone(),
        "mx": torch.zeros((B, 1), dtype=dt),
    }

    # 5. Optionally convert selected 1x1 loops to true zone CVs (`zon=1, trk=0`)
    if zone_loop_indices:
        rng_z = random.Random(int(_mix_hash(seed, C_tot, "stitch_zone_cv_v1")) & 0x7FFFFFFF)
        for z_i in zone_loop_indices:
            zi = int(z_i)
            if not (0 <= zi < C_tot):
                continue
            c_out["trk"][:, zi] = 0.0
            c_out["zon"][:, zi] = 1.0
            c_out["prc"][:, zi] = 1.0
            mult = torch.tensor([rng_z.uniform(1.8, 3.2) for _ in range(B)], dtype=dt)
            half_w = (c_out["bandf"][:, zi] * mult).clamp(0.05, 0.16)
            for s_i in range(nseg_out):
                c_mid = T_out_d["tgt"][:, s_i, zi].clone()
                lo_z = c_mid - half_w
                hi_z = c_mid + half_w
                T_out_d["lo"][:, s_i, zi] = lo_z
                T_out_d["hi"][:, s_i, zi] = hi_z
                T_out_d["plo"][:, s_i, zi] = lo_z
                T_out_d["phi"][:, s_i, zi] = hi_z
                T_out_d["scale"][:, s_i, zi] = half_w.clamp_min(1e-6)
                T_out_d["tgt"][:, s_i, zi] = c_mid
                T_out_d["rtgt"][:, s_i, zi] = c_mid
                T_out_d["alo"][:, s_i, zi] = 0.0
                T_out_d["ahi"][:, s_i, zi] = 0.0
                T_out_d["blo"][:, s_i, zi] = 0.0
                T_out_d["bhi"][:, s_i, zi] = 0.0
            start_out["tgt"][:, zi] = T_out_d["tgt"][:, 0, zi]

    # 6. Flatten P_out & T_out using canonical PR layouts
    lay_out, _ = pack_layout({q: P_out_d[q][:, 0] for q in PR.SEG_FIELDS}, PR.SEG_FIELDS)
    P_flat_out = torch.stack(
        [flatten_fields({q: P_out_d[q][:, s_i] for q in PR.SEG_FIELDS}, PR.SEG_FIELDS) for s_i in range(nseg_out)],
        dim=1,
    )
    tlay_out, _ = pack_layout({q: T_out_d[q][:, 0] for q in PR.TASK_FIELDS}, PR.TASK_FIELDS)
    T_flat_out = torch.stack(
        [flatten_fields({q: T_out_d[q][:, s_i] for q in PR.TASK_FIELDS}, PR.TASK_FIELDS) for s_i in range(nseg_out)],
        dim=1,
    )

    # 7. Embed FaultSpec & CapSpec strictly within their originating block slices
    fault_parts: list[FaultSpec] = []
    for l_i, sb in enumerate(sub_batches):
        if sb.faults is None or sb.faults.n_slots <= 0:
            continue
        f_l = sb.faults
        ns_f = int(f_l.n_slots)
        rm_emb = torch.zeros((B, ns_f, C_tot), dtype=torch.bool)
        mm_emb = torch.zeros((B, ns_f, M_tot), dtype=torch.bool)
        rm_emb[:, :, c_offs[l_i] : c_offs[l_i] + int(sb.ncv)] = f_l.row_mask.bool()
        mm_emb[:, :, m_offs[l_i] : m_offs[l_i] + int(sb.nmv)] = f_l.mv_mask.bool()
        fault_parts.append(
            FaultSpec(
                active=f_l.active.clone(),
                kind=f_l.kind.clone(),
                row_mask=rm_emb,
                mv_mask=mm_emb,
                k0=f_l.k0.clone(),
                dur=f_l.dur.clone(),
                param=f_l.param.clone(),
                flagged=f_l.flagged.clone(),
            )
        )
    faults_out = FaultSpec.combine(fault_parts) if fault_parts else None

    cap_out: Optional[CapSpec] = None
    if any(sb.cap is not None for sb in sub_batches):
        cap_act = torch.zeros((B, M_tot), dtype=torch.bool)
        cap_k0 = torch.zeros((B, M_tot), dtype=torch.long)
        cap_dur = torch.ones((B, M_tot), dtype=torch.long)
        cap_lo = torch.zeros((B, M_tot), dtype=dt)
        cap_hi = torch.ones((B, M_tot), dtype=dt)
        exp_obs = torch.zeros((B,), dtype=torch.bool)
        nar_lim = torch.zeros((B,), dtype=torch.bool)
        for l_i, sb in enumerate(sub_batches):
            if sb.cap is None:
                continue
            m0, m1 = m_offs[l_i], m_offs[l_i] + int(sb.nmv)
            cap_act[:, m0:m1] = sb.cap.active
            cap_k0[:, m0:m1] = sb.cap.k0
            cap_dur[:, m0:m1] = sb.cap.dur
            cap_lo[:, m0:m1] = sb.cap.cap_lo
            cap_hi[:, m0:m1] = sb.cap.cap_hi
            exp_obs = exp_obs | sb.cap.expose_obs
            nar_lim = nar_lim | sb.cap.narrow_lim
        if bool(cap_act.any()):
            cap_out = CapSpec(
                active=cap_act,
                k0=cap_k0,
                dur=cap_dur,
                cap_lo=cap_lo,
                cap_hi=cap_hi,
                expose_obs=exp_obs,
                narrow_lim=nar_lim,
            )

    # 8. Per-unit family_id for pathology-aware oracle relinearization & damping
    fid_nl = int(PR.FAMILY_IDS["strong_nonlinear"])
    fid_rhp = int(PR.FAMILY_IDS["long_delay_rhp"])
    fid_ccc = int(PR.FAMILY_IDS["constraint_conflict_cascade"])
    fid_std = int(PR.FAMILY_IDS["standard_v2"])
    sub_fids = torch.stack(
        [
            sb.family_id.long().cpu() if sb.family_id is not None else torch.full((B,), fid_std, dtype=torch.long)
            for sb in sub_batches
        ],
        dim=1,
    )
    fid_out = torch.full((B,), fid_std, dtype=torch.long)
    fid_out = torch.where((sub_fids == fid_ccc).any(dim=1), torch.full_like(fid_out, fid_ccc), fid_out)
    fid_out = torch.where((sub_fids == fid_rhp).any(dim=1), torch.full_like(fid_out, fid_rhp), fid_out)
    fid_out = torch.where((sub_fids == fid_nl).any(dim=1), torch.full_like(fid_out, fid_nl), fid_out)

    # 9. Full per-unit random slot permutation so index locality can never be memorized
    row_perm: Optional[torch.Tensor] = None
    mv_perm: Optional[torch.Tensor] = None
    if permute_slots:
        gen_p = torch.Generator(device="cpu").manual_seed(
            int(_mix_hash(seed, C_tot, M_tot, "stitch_perm_v1")) & 0x7FFFFFFF
        )
        row_perm = torch.argsort(torch.rand((B, C_tot), generator=gen_p), dim=-1)
        mv_perm = torch.argsort(torch.rand((B, M_tot), generator=gen_p), dim=-1)

    meta_out: dict[str, Any] = {
        "family": "hflash_stitch",
        "logical_dims": [C_tot, M_tot, 0, Q_tot],
        "storage_dims": [C_tot, M_tot, D_tot, Q_tot],
        "continuable": False,
    }
    if extra_meta:
        meta_out.update(dict(extra_meta))

    return ProcessBatch(
        n=B,
        dims=(C_tot, M_tot, D_tot, Q_tot),
        P=P_flat_out,
        lay=lay_out,
        T=T_flat_out,
        tlay=tlay_out,
        c=c_out,
        start=start_out,
        seg_k=seg_k_out,
        kinds=kinds_out,
        ramp=ramp_out,
        hold_k=hold_k_out,
        k_first=k_first_out,
        settled_k=settled_k_out,
        tgt_ramp=tgt_ramp_out,
        s0=0,
        dmax=dmax,
        seed=int(seed) + 90_001,
        faults=faults_out,
        cap=cap_out,
        row_perm=row_perm,
        mv_perm=mv_perm,
        blind=False,
        row_names=row_names,
        mv_names=mv_names,
        family_id=fid_out,
        meta=meta_out,
    )


def _apply_stitch_unpaired_loop_mask(
    batch: ProcessBatch,
    unpaired_cv_mv_pairs: Sequence[tuple[int, int]],
) -> ProcessBatch:
    """Zero public `pairing` & `gain_sign` on selected loops while keeping companion loops paired."""
    if not unpaired_cv_mv_pairs:
        return batch
    c_mod = dict(batch.c)
    link_m = c_mod["link"].clone()
    psign_m = c_mod["psign"].clone()
    wspec = batch.wiring_spec.clone() if batch.wiring_spec is not None else None
    for cv_i, mv_i in unpaired_cv_mv_pairs:
        if 0 <= cv_i < batch.ncv:
            link_m[:, cv_i, :] = 0.0
        if 0 <= mv_i < batch.nmv:
            link_m[:, :, mv_i] = 0.0
            psign_m[:, mv_i] = 0.0
            if wspec is not None:
                wspec.write_point_prior_known[:, mv_i] = False
                wspec.certified_gain_sign[:, mv_i] = 0.0
    c_mod["link"] = link_m
    c_mod["psign"] = psign_m
    out = copy.copy(batch)
    out.c = c_mod
    out.wiring_spec = wspec
    out.meta = dict(batch.meta)
    return out


def build_stitch_batch_for_search_ticket(
    ticket: SearchTicket,
    *,
    steps: int,
    device: Union[str, torch.device] = "cpu",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build one canonical `hflash_stitch` (`independent_stitch` | `shared_resource_stitch`) batch."""
    stitch_mode, n_loops, c_sub, m_sub = _parse_stitch_ticket_spec(ticket)
    B = max(1, int(ticket.batch_size))
    handover_tick = int(ticket.prehistory_steps)
    control_horizon = int(steps)
    total_h = handover_tick + control_horizon
    nseg_sub = 1 if ticket.quiet else 3
    ep_horizon = None if ticket.quiet else max(HORIZON, total_h + 32)
    env_seed = int(ticket.env_seed)

    rng_s = random.Random(int(_mix_hash(env_seed, n_loops, stitch_mode, "stitch_build_v1")) & 0x7FFFFFFF)
    sub_batches: list[ProcessBatch] = []

    if stitch_mode == "independent_stitch":
        pool = PR.build(
            B * n_loops,
            seed=int(_mix_hash(env_seed, "stitch_indep_pool_v1") & 0x3FFFFFFF),
            dims=(1, 1, 0, 1),
            mixture=_SEARCH_STITCH_LOOP_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(ticket.quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=("legacy" if ticket.quiet else "five_regime"),
        )
        for l_i in range(n_loops):
            sub_batches.append(pool.select_units(range(l_i * B, (l_i + 1) * B)))
        row_names = tuple(f"loop{i}_cv" for i in range(n_loops))
        mv_names = tuple(f"loop{i}_mv" for i in range(n_loops))
        # On ~50% of independent_stitch batches, convert 1-2 loops into true zone CVs
        zone_loops: list[int] = []
        if rng_s.random() < 0.50:
            k_z = 1 if n_loops <= 4 else rng_s.randint(1, 2)
            zone_loops = sorted(rng_s.sample(range(n_loops), k=min(k_z, n_loops - 1)))
        # Mixed-prior unpaired loops (1-2 loops pairing=0 while companion loops remain paired;
        # avoid double-dropping small N=4 batches when prior_mode=='mixed' already drops 50% of edges)
        unpaired_pairs: list[tuple[int, int]] = []
        if ticket.prior_mode in ("full", "primary_only") and rng_s.random() < 0.45:
            k_unp = 1 if n_loops <= 4 else rng_s.randint(1, 2)
            unp_idxs = sorted(rng_s.sample(range(n_loops), k=min(k_unp, max(1, n_loops - 2))))
            unpaired_pairs = [(i, i) for i in unp_idxs]
        elif ticket.prior_mode == "mixed" and n_loops >= 8:
            k_unp = rng_s.randint(1, 2)
            unp_idxs = sorted(rng_s.sample(range(n_loops), k=min(k_unp, max(1, n_loops - 2))))
            unpaired_pairs = [(i, i) for i in unp_idxs]
        coupled_dims = (0, 0)
        cpl_fam_name = "none"
    else:
        n_indep = max(1, n_loops - c_sub)
        cpl_fam_name = str(
            _SEARCH_STITCH_COUPLED_FAMILIES[
                int(_mix_hash(env_seed, c_sub, m_sub, "stitch_cpl_fam_v1") % len(_SEARCH_STITCH_COUPLED_FAMILIES))
            ]
        )
        b_cpl_raw = PR.build(
            B,
            seed=int(_mix_hash(env_seed, "stitch_cpl_block_v1") & 0x3FFFFFFF),
            dims=(c_sub, m_sub, 0, 1),
            family=cpl_fam_name,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(ticket.quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=("legacy" if ticket.quiet else "five_regime"),
        )
        b_cpl = _enforce_shared_resource_coupling(
            b_cpl_raw,
            seed=env_seed,
            quiet=bool(ticket.quiet),
            handover_tick=handover_tick,
            control_horizon=control_horizon,
        )
        sub_batches.append(b_cpl)
        pool_indep = PR.build(
            B * n_indep,
            seed=int(_mix_hash(env_seed, "stitch_shared_indep_pool_v1") & 0x3FFFFFFF),
            dims=(1, 1, 0, 1),
            mixture=_SEARCH_STITCH_LOOP_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(ticket.quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=("legacy" if ticket.quiet else "five_regime"),
        )
        for l_i in range(n_indep):
            sub_batches.append(pool_indep.select_units(range(l_i * B, (l_i + 1) * B)))
        row_names = tuple(f"shared_cv{i}" for i in range(c_sub)) + tuple(f"indep{i}_cv" for i in range(n_indep))
        mv_names = tuple(f"shared_mv{j}" for j in range(m_sub)) + tuple(f"indep{i}_mv" for i in range(n_indep))
        zone_loops = []
        if n_indep >= 2 and rng_s.random() < 0.35:
            k_z = 1 if n_indep <= 3 else rng_s.randint(1, 2)
            zone_loops = sorted(c_sub + idx for idx in rng_s.sample(range(n_indep), k=min(k_z, n_indep - 1)))
        unpaired_pairs = []
        if ticket.prior_mode in ("full", "primary_only") and n_indep >= 2 and rng_s.random() < 0.35:
            k_unp = 1 if n_indep <= 3 else rng_s.randint(1, 2)
            sel = sorted(rng_s.sample(range(n_indep), k=min(k_unp, n_indep - 1)))
            unpaired_pairs = [(c_sub + idx, m_sub + idx) for idx in sel]
        elif ticket.prior_mode == "mixed" and n_indep >= 4:
            k_unp = rng_s.randint(1, 2)
            sel = sorted(rng_s.sample(range(n_indep), k=min(k_unp, n_indep - 1)))
            unpaired_pairs = [(c_sub + idx, m_sub + idx) for idx in sel]
        coupled_dims = (int(c_sub), int(m_sub))

    extra_meta: dict[str, Any] = {
        "stitch_mode": stitch_mode,
        "stitch_n_loops": int(n_loops),
        "stitch_coupled_dims": coupled_dims,
        "stitch_coupled_family": cpl_fam_name,
        "stitch_zone_loops": tuple(int(i) for i in zone_loops),
        "stitch_unpaired_loops": tuple((int(ci), int(mi)) for ci, mi in unpaired_pairs),
    }
    batch = _stitch_linear_sub_batches(
        sub_batches,
        seed=env_seed,
        quiet=bool(ticket.quiet),
        total_h=total_h,
        permute_slots=True,
        zone_loop_indices=zone_loops,
        row_names=row_names,
        mv_names=mv_names,
        extra_meta=extra_meta,
    )

    role_counts: dict[str, int] = {}
    work_order_id: Optional[str] = None
    if ticket.use_work_order:
        m5_stub = M5Ticket(
            step_idx=ticket.iter_idx,
            domain="hflash_linear",
            domain_draw_idx=ticket.domain_draw_idx,
            family=ticket.family,
            shape=ticket.shape,
            dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
            comp_z=None,
            comp_topology=ticket.comp_topology,
            prior_mode=ticket.prior_mode,
            prehistory_steps=ticket.prehistory_steps,
            prehistory_mode=ticket.prehistory_mode,
            quiet=ticket.quiet,
            use_work_order=True,
            batch_size=ticket.batch_size,
            env_seed=ticket.env_seed,
            wo_seed=ticket.wo_seed,
            action_seed=ticket.search_seed,
            outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
            wiring_mode_weights=ticket.wiring_mode_weights,
            outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
            inner_pi_mistune_prob=float(ticket.inner_pi_mistune_prob),
        )
        recipe = _build_work_order_recipe(m5_stub, steps=control_horizon)
        lin_builtin_reg = _sample_linear_builtin_regulators(batch, seed=ticket.wo_seed)
        wo: HflashWorkOrder = compile_work_order(
            batch,
            recipe,
            seed=int(ticket.wo_seed),
            builtin_regulators=lin_builtin_reg,
            calm_reset=bool(ticket.quiet),
        )
        batch = wo.batch
        state = wo.initial_state
        work_order_id = wo.work_order_id
        for u_roles in wo.unit_wiring_roles:
            for r_nm in u_roles:
                role_counts[r_nm] = role_counts.get(r_nm, 0) + 1
    else:
        state = hflash_reset(batch, calm=bool(ticket.quiet))

    # Apply mixed-prior unpaired masking AFTER work-order compilation so outer_pi_sp never cross-wires loops
    if unpaired_pairs:
        batch = _apply_stitch_unpaired_loop_mask(batch, unpaired_pairs)

    for k_drop in ("tail", "sub_tails", "mech_tail"):
        batch.meta.pop(k_drop, None)

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        batch = batch.pin_memory().to(target_dev)
        state = state.to(target_dev)

    wo_meta: dict[str, Any] = {
        "wired": bool(ticket.use_work_order),
        "roles": dict(role_counts),
        "wiring_role_counts": dict(role_counts),
        "handover_tick": handover_tick,
        "control_horizon": control_horizon,
        "event_phase_mode": stitch_mode,
        "stitch_mode": stitch_mode,
        "stitch_n_loops": int(n_loops),
        "stitch_coupled_dims": coupled_dims,
    }
    if work_order_id is not None:
        wo_meta["work_order_id"] = work_order_id
    return batch, state, wo_meta


def build_matched_wiring_swap_linear_batch(
    ticket: SearchTicket,
    *,
    steps: int,
    device: Union[str, torch.device] = "cpu",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build a same-plant matched wiring-mode swapping linear batch under identical batch budget `B`.

    Partitions `B` into `n_groups = B // 3` matched triplets `(3*g+0, 3*g+1, 3*g+2)` sharing
    BIT-IDENTICAL underlying physical plant dynamics, disturbances, faults, caps, perms, auth
    schedule, and slow sensors, differing ONLY in per-port wiring role:
      - `3*g + 0`: `direct`      (`all_direct` -> pure `direct_actuator`)
      - `3*g + 1`: `outer_pi_sp` (`all_sp` -> pure `outer_pi_sp`)
      - `3*g + 2`: `mixed`       (`mixed_direct_sp`; 2-way `direct+outer_pi` on even groups,
                                  3-way `built_in_sp+direct+outer_pi` on odd groups with >=3 active MVs)
    Any remainder `B % 3` units use the standard wired recipe so total batch size is exact `B`
    with zero extra rollout compute. Strictly training-side, zero leakage, zero difficulty reduction.
    """
    assert ticket.dims is not None
    B = int(ticket.batch_size)
    n_groups = B // 3
    rem = B % 3
    n_base = n_groups + rem
    handover_tick = int(ticket.prehistory_steps)
    control_horizon = int(steps)
    total_h = handover_tick + control_horizon
    nseg = 1 if ticket.quiet else min(NSEG, max(4, total_h // 80 + 2))
    eff_phase_mode = "legacy" if ticket.quiet else "five_regime"

    base_batch = PR.build(
        n_base,
        seed=int(ticket.env_seed),
        dims=ticket.dims,
        family=ticket.family,
        device="cpu",
        dtype=torch.float32,
        nseg=nseg,
        dmax=DMAX,
        permute_slots=True,
        quiet=bool(ticket.quiet),
        episode_horizon=(None if ticket.quiet else max(HORIZON, total_h + 32)),
        event_anchor_tick=(None if ticket.quiet else handover_tick),
        event_rollout_horizon=(None if ticket.quiet else control_horizon),
        event_phase_mode=eff_phase_mode,
    )

    m5_stub = M5Ticket(
        step_idx=ticket.iter_idx,
        domain="hflash_linear",
        domain_draw_idx=ticket.domain_draw_idx,
        family=ticket.family,
        shape=ticket.shape,
        dims=ticket.dims,
        comp_z=None,
        comp_topology=ticket.comp_topology,
        prior_mode=ticket.prior_mode,
        prehistory_steps=ticket.prehistory_steps,
        prehistory_mode=ticket.prehistory_mode,
        quiet=ticket.quiet,
        use_work_order=True,
        batch_size=B,
        env_seed=ticket.env_seed,
        wo_seed=ticket.wo_seed,
        action_seed=ticket.search_seed,
        outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
        wiring_mode_weights=ticket.wiring_mode_weights,
        outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
        inner_pi_mistune_prob=float(ticket.inner_pi_mistune_prob),
    )
    recipe_base = _build_work_order_recipe(m5_stub, steps=control_horizon)

    # Apply slow sensors & auth schedule ONCE on `base_batch` before triplet cloning so all 3
    # matched wiring variants of physical root `g` share identical sensors, noise seeds, and auth windows.
    base_uids = tuple(f"mws:{ticket.family}:r{i:04d}:s{int(ticket.wo_seed)}" for i in range(n_base))
    base_batch = _apply_slow_sensors(base_batch, recipe_base, seed=int(ticket.wo_seed), unit_ids=base_uids)

    expand_list: list[int] = []
    for g in range(n_groups):
        expand_list.extend((g, g, g))
    for r_i in range(rem):
        expand_list.append(n_groups + r_i)
    expand_idx_t = torch.tensor(expand_list, dtype=torch.long)

    auth_sched_exp: Optional[AuthScheduleSpec] = None
    if float(recipe_base.auth_event_prob) > 0.0:
        auth_base = build_auth_schedule_from_seconds(
            base_batch,
            events_per_unit=None,
            auth_event_prob=recipe_base.auth_event_prob,
            auth_loss_dur_s_range=recipe_base.auth_loss_dur_s_range,
            plan_steps=recipe_base.plan_steps,
            handover_tick=recipe_base.handover_tick,
            seed=int(ticket.wo_seed),
            unit_keys=base_uids,
        )
        if auth_base is not None:
            auth_sched_exp = AuthScheduleSpec(
                active=auth_base.active.index_select(0, expand_idx_t).clone(),
                kind=auth_base.kind.index_select(0, expand_idx_t).clone(),
                k0=auth_base.k0.index_select(0, expand_idx_t).clone(),
                dur=auth_base.dur.index_select(0, expand_idx_t).clone(),
            )

    exp_batch = base_batch.select_units(expand_list)
    nmv = int(exp_batch.nmv)
    caps_all = inspect_batch_port_capabilities(exp_batch)

    stratum_defs: list[tuple[str, tuple[str, ...], Optional[tuple[float, ...]], list[int], list[str]]] = [
        ("direct", ("all_direct",), None, [3 * g + 0 for g in range(n_groups)], [base_uids[g] for g in range(n_groups)]),
        ("outer_pi_sp", ("all_sp",), None, [3 * g + 1 for g in range(n_groups)], [base_uids[g] for g in range(n_groups)]),
        ("mixed", ("mixed_direct_sp",), None, [3 * g + 2 for g in range(n_groups)], [base_uids[g] for g in range(n_groups)]),
    ]
    if rem > 0:
        stratum_defs.append(
            (
                "rem",
                recipe_base.wiring_modes,
                recipe_base.wiring_mode_weights,
                list(range(3 * n_groups, B)),
                [base_uids[n_groups + r_i] for r_i in range(rem)],
            )
        )

    per_unit_specs: list[Optional[tuple[ChannelWiringSpec, ...]]] = [None] * B
    per_unit_mistuned: list[tuple[bool, ...]] = [tuple(False for _ in range(nmv))] * B
    stratum_per_unit: list[str] = [""] * B
    combined_bi: dict[tuple[int, int], str] = {}
    rb_mode = torch.zeros((B, nmv), dtype=torch.long, device="cpu")
    rb_delay = torch.zeros((B, nmv), dtype=torch.long, device="cpu")
    rb_stale = torch.zeros((B, nmv), dtype=torch.long, device="cpu")
    role_counts: dict[str, int] = {}
    wo_ids: dict[str, str] = {}

    for _s_idx, (s_name, w_modes, w_weights, idx_s, root_keys_s) in enumerate(stratum_defs):
        if not idx_s:
            continue
        sub_b = exp_batch.select_units(idx_s)
        sub_bi: dict[tuple[int, int], str] = {}
        if s_name == "mixed":
            for loc_i, orig_u in enumerate(idx_s):
                act_ports = [int(c.port_idx) for c in caps_all[orig_u] if c.active]
                if (loc_i % 2 == 1) and len(act_ports) >= 3:
                    ranked = sorted(
                        act_ports,
                        key=lambda p_i: _mix_hash(int(ticket.wo_seed), loc_i, p_i, "mws_mixed_bi_v1"),
                    )
                    p0 = ranked[0]
                    sub_bi[(loc_i, p0)] = "explicit_inner_pi"
                    combined_bi[(orig_u, p0)] = "explicit_inner_pi"
        elif s_name == "rem":
            rem_bi = _sample_linear_builtin_regulators(sub_b, seed=int(ticket.wo_seed) + 700)
            if rem_bi:
                for (loc_i, p_i), impl in rem_bi.items():
                    sub_bi[(loc_i, p_i)] = impl
                    combined_bi[(idx_s[loc_i], p_i)] = impl

        recipe_s = replace(
            recipe_base,
            partition_family=f"{ticket.family}:mws_{s_name}",
            wiring_modes=w_modes,
            wiring_mode_weights=w_weights,
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
        )
        # Share the EXACT same `(seed, device_id_keys)` per physical root across `(direct, outer_pi_sp, mixed)`
        # so every port's exogenous write clock (`period_ticks`, `delay_ticks`, `in_flight_policy`),
        # `ReadbackSpec` (`mode`, `delay_ticks`, `stale_period_ticks`), and per-port base parameter draws
        # stay BIT-IDENTICAL across wiring modes — switching ONLY what the wiring mode strictly requires.
        wo_s = compile_work_order(
            sub_b,
            recipe_s,
            seed=int(ticket.wo_seed),
            unit_ids=[f"{rk}:{s_name}" for rk in root_keys_s],
            device_id_keys=root_keys_s,
            builtin_regulators=(sub_bi if sub_bi else None),
            calm_reset=bool(ticket.quiet),
        )
        wo_ids[s_name] = wo_s.work_order_id
        ws_s = wo_s.batch.wiring_spec
        assert ws_s is not None
        mist_s = wo_s.batch.meta.get("unit_inner_pi_mistuned")
        for loc_i, orig_u in enumerate(idx_s):
            stratum_per_unit[orig_u] = s_name
            per_unit_specs[orig_u] = tuple(ws_s.channel_specs[loc_i])
            for r_nm in wo_s.unit_wiring_roles[loc_i]:
                role_counts[r_nm] = role_counts.get(r_nm, 0) + 1
            if mist_s is not None:
                per_unit_mistuned[orig_u] = tuple(bool(x) for x in mist_s[loc_i])
            if ws_s.readback_spec is not None:
                rb_mode[orig_u] = ws_s.readback_spec.mode[loc_i].detach().cpu()
                rb_delay[orig_u] = ws_s.readback_spec.delay_ticks[loc_i].detach().cpu()
                rb_stale[orig_u] = ws_s.readback_spec.stale_period_ticks[loc_i].detach().cpu()

    final_specs: list[tuple[ChannelWiringSpec, ...]] = []
    for u in range(B):
        sp_u = per_unit_specs[u]
        assert sp_u is not None
        final_specs.append(sp_u)

    max_d = int(rb_delay.max().item()) if rb_delay.numel() > 0 else 0
    rb_spec = ReadbackSpec(
        mode=rb_mode,
        delay_ticks=rb_delay,
        stale_period_ticks=rb_stale,
        ring_depth=max(8, max_d + 2),
    )
    wired_batch = compile_wiring_recipe(
        exp_batch,
        final_specs,
        builtin_regulators=(combined_bi if combined_bi else None),
        auth_schedule=auth_sched_exp,
        readback_spec=rb_spec,
    )
    wired_batch.meta = dict(wired_batch.meta)
    wired_batch.meta["matched_wiring_swap"] = True
    wired_batch.meta["matched_wiring_groups"] = int(n_groups)
    wired_batch.meta["matched_wiring_physical_roots"] = int(n_base)
    wired_batch.meta["matched_wiring_matched_roots"] = int(n_groups)
    wired_batch.meta["matched_wiring_trajectories"] = int(B)
    wired_batch.meta["matched_wiring_root_ids"] = list(expand_list)
    wired_batch.meta["wiring_strata"] = list(stratum_per_unit)
    wired_batch.meta["work_order_ids"] = wo_ids
    if any(any(row) for row in per_unit_mistuned):
        wired_batch.meta["unit_inner_pi_mistuned"] = tuple(per_unit_mistuned)

    state = hflash_reset(wired_batch, calm=bool(ticket.quiet))
    for k_drop in ("tail", "sub_tails", "mech_tail"):
        wired_batch.meta.pop(k_drop, None)

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        wired_batch = wired_batch.pin_memory().to(target_dev)
        state = state.to(target_dev)

    wo_meta: dict[str, Any] = {
        "wired": True,
        "matched_wiring_swap": True,
        "matched_wiring_groups": int(n_groups),
        "matched_wiring_physical_roots": int(n_base),
        "matched_wiring_matched_roots": int(n_groups),
        "matched_wiring_trajectories": int(B),
        "matched_wiring_root_ids": list(expand_list),
        "wiring_strata": list(stratum_per_unit),
        "roles": dict(role_counts),
        "wiring_role_counts": dict(role_counts),
        "handover_tick": handover_tick,
        "control_horizon": control_horizon,
        "event_phase_mode": eff_phase_mode,
        "work_order_ids": wo_ids,
    }
    return wired_batch, state, wo_meta


def build_batch_for_search_ticket(
    ticket: SearchTicket,
    *,
    steps: int,
    device: Union[str, torch.device] = "cpu",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build one canonical Hflash `(ProcessBatch, SimState, wo_meta)` for `SearchTicket`."""
    if ticket.domain == "hflash_stitch":
        return build_stitch_batch_for_search_ticket(ticket, steps=int(steps), device=device)
    if (
        ticket.domain == "hflash_linear"
        and bool(ticket.use_work_order)
        and bool(ticket.matched_wiring_swap)
        and int(ticket.batch_size) >= 3
        and ticket.dims is not None
        and int(ticket.dims[1]) >= 2
    ):
        return build_matched_wiring_swap_linear_batch(ticket, steps=int(steps), device=device)
    if ticket.domain != "hflash_mother":
        m5_ticket = M5Ticket(
            step_idx=ticket.iter_idx,
            domain=ticket.domain,  # type: ignore[arg-type]
            domain_draw_idx=ticket.domain_draw_idx,
            family=ticket.family,
            shape=ticket.shape,
            dims=ticket.dims,
            comp_z=ticket.comp_z,
            comp_topology=ticket.comp_topology,
            prior_mode=ticket.prior_mode,
            prehistory_steps=ticket.prehistory_steps,
            prehistory_mode=ticket.prehistory_mode,
            quiet=ticket.quiet,
            use_work_order=ticket.use_work_order,
            batch_size=ticket.batch_size,
            env_seed=ticket.env_seed,
            wo_seed=ticket.wo_seed,
            action_seed=ticket.search_seed,
            outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
            wiring_mode_weights=ticket.wiring_mode_weights,
            outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
            inner_pi_mistune_prob=float(ticket.inner_pi_mistune_prob),
        )
        return build_hflash_batch_for_ticket(m5_ticket, steps=int(steps), device=device)

    # Strictly train-only Mother-Graph batch (`TRAIN_MOTHER_TOPOLOGIES` ONLY!)
    assert _HAS_MOTHER_GRAPH and compile_mother_graph_batch is not None
    topo = str(ticket.mother_topology)
    if topo not in TRAIN_MOTHER_TOPOLOGIES:
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: mother topology {topo!r} not in TRAIN_MOTHER_TOPOLOGIES "
            f"{TRAIN_MOTHER_TOPOLOGIES}"
        )
    handover_tick = int(ticket.prehistory_steps)
    control_horizon = int(steps)
    total_h = handover_tick + control_horizon
    nseg = 1 if ticket.quiet else min(NSEG, max(4, total_h // 80 + 2))
    batch = compile_mother_graph_batch(
        topo,
        n=int(ticket.batch_size),
        seed=int(ticket.env_seed),
        device="cpu",
        dtype=torch.float32,
        nseg=nseg,
        dmax=DMAX,
        permute_slots=True,
        quiet=bool(ticket.quiet),
        fast_train=True,
    )
    role_counts: dict[str, int] = {}
    work_order_id: Optional[str] = None
    if ticket.use_work_order:
        m5_stub = M5Ticket(
            step_idx=ticket.iter_idx,
            domain="hflash_mech",
            domain_draw_idx=ticket.domain_draw_idx,
            family=ticket.family,
            shape=ticket.shape,
            dims=None,
            comp_z=None,
            comp_topology=topo,
            prior_mode=ticket.prior_mode,
            prehistory_steps=ticket.prehistory_steps,
            prehistory_mode=ticket.prehistory_mode,
            quiet=ticket.quiet,
            use_work_order=True,
            batch_size=ticket.batch_size,
            env_seed=ticket.env_seed,
            wo_seed=ticket.wo_seed,
            action_seed=ticket.search_seed,
            outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
            wiring_mode_weights=ticket.wiring_mode_weights,
            outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
            inner_pi_mistune_prob=float(ticket.inner_pi_mistune_prob),
        )
        recipe = _build_work_order_recipe(m5_stub, steps=control_horizon)
        wo: HflashWorkOrder = compile_work_order(
            batch,
            recipe,
            seed=int(ticket.wo_seed),
            calm_reset=bool(ticket.quiet),
        )
        batch = wo.batch
        state = wo.initial_state
        work_order_id = wo.work_order_id
        for u_roles in wo.unit_wiring_roles:
            for r in u_roles:
                role_counts[r] = role_counts.get(r, 0) + 1
    else:
        state = hflash_reset(batch, calm=bool(ticket.quiet))

    for k_drop in ("tail", "sub_tails", "mech_tail"):
        batch.meta.pop(k_drop, None)

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        batch = batch.pin_memory().to(target_dev)
        state = state.to(target_dev)

    wo_meta: dict[str, Any] = {
        "wired": bool(ticket.use_work_order),
        "roles": dict(role_counts),
        "handover_tick": handover_tick,
        "control_horizon": control_horizon,
        "event_phase_mode": "mother_graph",
    }
    if work_order_id is not None:
        wo_meta["work_order_id"] = work_order_id
    return batch, state, wo_meta


# ==============================================================================
# Zero-SHM Async Batch Prefetcher for Search Tickets
# ==============================================================================
def _search_prefetch_worker_init() -> None:
    torch.set_num_threads(1)


def _search_prefetch_build_bytes(ticket: SearchTicket, steps: int) -> bytes:
    batch, state, wo_meta = build_batch_for_search_ticket(ticket, steps=steps, device="cpu")
    buf = io.BytesIO()
    torch.save((batch, state, wo_meta), buf)
    return buf.getvalue()


class SearchBatchPrefetcher:
    """Zero-SHM async ProcessPool prefetcher for `SearchTicket` Hflash batches."""

    def __init__(self, *, workers: int, max_prefetch: int, steps: int) -> None:
        self.workers = max(0, int(workers))
        self.max_prefetch = max(1, int(max_prefetch))
        self.steps = int(steps)
        self._executor: Optional[ProcessPoolExecutor] = None
        self._pending: dict[int, tuple[SearchTicket, Future[bytes]]] = {}
        self._respawns: int = 0
        if self.workers > 0:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_search_prefetch_worker_init,
            )

    def submit(self, ticket: SearchTicket, *, steps: Optional[int] = None) -> None:
        if self._executor is None or ticket.iter_idx in self._pending:
            return
        if len(self._pending) >= self.max_prefetch:
            return
        eff_steps = self.steps if steps is None else int(steps)
        try:
            fut = self._executor.submit(_search_prefetch_build_bytes, ticket, eff_steps)
            self._pending[ticket.iter_idx] = (ticket, fut)
        except (BrokenProcessPool, OSError, RuntimeError):
            self._recover_pool()

    def _recover_pool(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self._pending.clear()
        self._respawns += 1
        if self._respawns <= 3 and self.workers > 0:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_search_prefetch_worker_init,
            )
        else:
            self._executor = None

    def get(
        self,
        ticket: SearchTicket,
        *,
        device: Union[str, torch.device],
        steps: Optional[int] = None,
    ) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
        eff_steps = self.steps if steps is None else int(steps)
        if ticket.iter_idx in self._pending:
            _t, fut = self._pending.pop(ticket.iter_idx)
            try:
                raw = fut.result()
                batch, state, wo_meta = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                dev = torch.device(device)
                if dev.type == "cuda":
                    batch = batch.pin_memory().to(dev)
                    state = state.to(dev)
                return batch, state, wo_meta
            except (BrokenProcessPool, OSError, EOFError, RuntimeError):
                self._recover_pool()
        return build_batch_for_search_ticket(ticket, steps=eff_steps, device=device)

    def close(self) -> None:
        self._pending.clear()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._executor = None


def _init_search_coverage_ledger(cfg: SearchDistillConfig) -> dict[str, Any]:
    include_siso = bool(getattr(cfg, "include_siso", False))
    dom_counts: dict[str, int] = {
        "hflash_linear": 0,
        "hflash_mech": 0,
        "hflash_comp": 0,
        "hflash_mother": 0,
    }
    if include_siso:
        dom_counts["hflash_stitch"] = 0
    ledger: dict[str, Any] = {
        "schema": "aio-m5-search-coverage-ledger/1.0",
        "mix_profile": cfg.mix_profile,
        "total_steps": 0,
        "domain_counts": dom_counts,
        "linear_shape_counts": (
            {k: 0 for k in _SEARCH_LINEAR_SHAPE_DIMS}
            if include_siso
            else {"12x5": 0, "24x10": 0, "48x20": 0}
        ),
        "linear_family_counts": {f: 0 for f in M5_LINEAR_FAMILIES},
        "mech_plant_counts": {p: 0 for p in M5_TRAIN_MECH_PLANTS},
        "comp_combo_counts": {f"{f}:{z}z:{t}": 0 for (f, z, t) in M5_COMP_COMBOS},
        "mother_topology_counts": {t: 0 for t in TRAIN_MOTHER_TOPOLOGIES},
        "prior_counts": {"full": 0, "primary_only": 0, "mixed": 0, "none": 0},
        "cold_start_count": 0,
        "cold_blind_count": 0,
        "wired_batch_count": 0,
        "unwired_batch_count": 0,
        "cand_win_counts_by_kind": {},
        "cand_win_total_units": 0,
        "cand_win_by_kind": {},
    }
    if include_siso:
        ledger["stitch_family_counts"] = {m: 0 for m in _SEARCH_STITCH_MODES}
    return ledger


def _update_search_coverage_ledger(
    ledger: dict[str, Any],
    ticket: SearchTicket,
    wo_meta: Mapping[str, Any],
    *,
    cand_win_counts: Optional[Mapping[str, int]] = None,
) -> None:
    ledger["total_steps"] = int(ledger["total_steps"]) + 1
    ledger["domain_counts"][ticket.domain] = int(ledger["domain_counts"].get(ticket.domain, 0)) + 1
    if ticket.domain == "hflash_linear":
        ledger["linear_shape_counts"][ticket.shape] = int(ledger["linear_shape_counts"].get(ticket.shape, 0)) + 1
        ledger["linear_family_counts"][ticket.family] = int(ledger["linear_family_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_stitch":
        sf = ledger.setdefault("stitch_family_counts", {})
        sf[ticket.family] = int(sf.get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_mech":
        ledger["mech_plant_counts"][ticket.family] = int(ledger["mech_plant_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_comp":
        ledger["comp_combo_counts"][ticket.family] = int(ledger["comp_combo_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_mother" and ticket.mother_topology is not None:
        mt = ledger.setdefault("mother_topology_counts", {})
        mt[ticket.mother_topology] = int(mt.get(ticket.mother_topology, 0)) + 1

    ledger["prior_counts"][ticket.prior_mode] = int(ledger["prior_counts"].get(ticket.prior_mode, 0)) + 1
    if ticket.prehistory_steps == 0:
        ledger["cold_start_count"] = int(ledger["cold_start_count"]) + 1
        if ticket.prior_mode == "none":
            ledger["cold_blind_count"] = int(ledger["cold_blind_count"]) + 1
    if wo_meta.get("wired"):
        ledger["wired_batch_count"] = int(ledger["wired_batch_count"]) + 1
    else:
        ledger["unwired_batch_count"] = int(ledger["unwired_batch_count"]) + 1

    if cand_win_counts:
        cwk = ledger.setdefault("cand_win_counts_by_kind", {})
        added_tot = 0
        for kind_k, cnt_v in cand_win_counts.items():
            iv = int(cnt_v)
            if iv > 0:
                cwk[str(kind_k)] = int(cwk.get(str(kind_k), 0)) + iv
                added_tot += iv
        tot_u = int(ledger.get("cand_win_total_units", 0)) + added_tot
        ledger["cand_win_total_units"] = tot_u
        if tot_u > 0:
            ledger["cand_win_by_kind"] = {
                k_nm: round(float(v_cnt) / float(tot_u), 6) for k_nm, v_cnt in sorted(cwk.items())
            }


# ==============================================================================
# 4. Silent Sensor Fault Observability Mask & Art. 3 Identifiability Mask
# ==============================================================================
def _apply_row_perm_local(x: torch.Tensor, row_perm: Optional[torch.Tensor]) -> torch.Tensor:
    if row_perm is None:
        return x
    rp = row_perm.to(device=x.device, dtype=torch.long)
    if rp.ndim == 1:
        return x.index_select(1, rp)
    return torch.gather(x, 1, rp)


@torch.no_grad()
def compute_obs_clean_mask(
    batch: ProcessBatch,
    state: SimState,
    obs: Optional[Mapping[str, Any]],
    k: int,
    *,
    teacher_kind: TeacherKind,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Return `(B,)` bool observability mask blocking silent sensor faults for privileged `OracleM2`.

    - Public teachers (`omniplan`, `static_mpc`, `PRIVILEGED=False`): ALWAYS all `True` (they never
      read privileged `state.yt`).
    - `oracle_m2`: detects active silent sensor freeze/drift/unflagged-dropout (`FAULT_FREEZE`,
      `FAULT_DRIFT`, or `FAULT_DROPOUT & ~flagged`) on rows where public `cv_known == 1` (so the
      corrupted sensor is NOT flagged bad in `obs`, meaning `OracleM2`'s use of `state.yt` would
      leak unobservable truth). Zeroes `obs_clean_mask` (`False`) on all affected units!
    """
    dev = torch.device(device) if device is not None else batch.device
    b = int(batch.n)
    if teacher_kind != "oracle_m2":
        return torch.ones((b,), device=dev, dtype=torch.bool)

    fspec = batch.faults
    if fspec is None or fspec.n_slots <= 0:
        return torch.ones((b,), device=dev, dtype=torch.bool)

    sim_dev = batch.device
    k_i = int(k)
    on_k = fspec.active & (k_i >= fspec.k0) & (k_i < fspec.k0 + fspec.dur)
    if k_i > 0:
        on_prev = fspec.active & ((k_i - 1) >= fspec.k0) & ((k_i - 1) < fspec.k0 + fspec.dur)
        on = on_k | on_prev
    else:
        on = on_k

    is_silent_kind = (
        (fspec.kind == FAULT_FREEZE)
        | (fspec.kind == FAULT_DRIFT)
        | ((fspec.kind == FAULT_DROPOUT) & (~fspec.flagged))
    )
    silent_slot = on & is_silent_kind  # (B, F)
    # Zero `.item()` syncs on CUDA: pure tensor boolean ops preserve exact bit-identical mask.
    silent_row_c = (silent_slot[:, :, None] & fspec.row_mask).any(dim=1)  # (B, ncv) canonical order
    silent_row_pub = _apply_row_perm_local(silent_row_c.to(dtype=torch.float32), batch.row_perm) > 0.5

    if obs is not None and "cv_known" in obs:
        cv_kn = torch.as_tensor(obs["cv_known"], device=sim_dev, dtype=torch.float32) > 0.5
        cv_m = (
            (torch.as_tensor(obs["cv_mask"], device=sim_dev, dtype=torch.float32) > 0.5)
            if "cv_mask" in obs
            else torch.ones_like(cv_kn)
        )
        if cv_kn.ndim == 1:
            cv_kn = cv_kn[None]
            cv_m = cv_m[None]
        silent_unflagged_row = silent_row_pub & cv_kn & cv_m
    else:
        rowm = batch.c["rowm"].to(device=sim_dev) > 0.5
        known_c = rowm & (~state.bad.to(device=sim_dev)) & (~state.dropped.to(device=sim_dev))
        silent_unflagged_row = silent_row_c & known_c

    affected_u = silent_unflagged_row.any(dim=-1)  # (B,) bool
    return (~affected_u).to(device=dev, dtype=torch.bool)


@torch.no_grad()
def compute_outer_pi_sp_mask(
    batch: ProcessBatch,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Return `(B, M)` bool mask in public MV slot order marking untrusted `ROLE_OUTER_PI_SP` ports.

    Returns all `False` when `batch.wiring_spec is None`. Strictly marks ONLY `ROLE_OUTER_PI_SP`
    (NEVER `ROLE_BUILT_IN_SP` or `ROLE_DIRECT_ACTUATOR`).
    """
    dev = torch.device(device) if device is not None else batch.device
    b, m = int(batch.n), int(batch.nmv)
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is None:
        return torch.zeros((b, m), device=dev, dtype=torch.bool)
    mask_c = (wspec.role_id.to(device=dev) == ROLE_OUTER_PI_SP)  # (B, M) canonical order
    if batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev, dtype=torch.long)
        if mp.ndim == 1:
            mask_pub = mask_c.index_select(1, mp)
        else:
            mask_pub = torch.gather(mask_c, 1, mp)
    else:
        mask_pub = mask_c
    return mask_pub.to(device=dev, dtype=torch.bool)


@torch.no_grad()
def compute_art3_identifiable_mask(
    prior: torch.Tensor,
    *,
    teacher_kind: TeacherKind,
    prior_mode: str,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Return `(B, M)` bool Art. 3 identifiability mask for teacher imitation loss.

    - Public teachers (`omniplan`, `static_mpc`, `PRIVILEGED=False`): all `True` (strictly public
      inputs identical to the student).
    - `oracle_m2` (`PRIVILEGED=True`): strictly masked to `mv_has_known` where at least one active
      edge has a publicly known signed prior (`prior[..., 0] > 0.5 & prior[..., 2] > 0.5 & |prior[..., 1]| > 0.5`),
      and ALWAYS all `False` on `prior_mode == "none"`.
    """
    dev = torch.device(device) if device is not None else prior.device
    b, _c, m, _ = prior.shape
    if teacher_kind != "oracle_m2":
        return torch.ones((b, m), device=dev, dtype=torch.bool)
    if prior_mode == "none":
        return torch.zeros((b, m), device=dev, dtype=torch.bool)
    pr = prior.detach().to(device=dev, dtype=torch.float32)
    known_edge = (pr[..., 0] > 0.5) & (pr[..., 2] > 0.5) & (pr[..., 1].abs() > 0.5)
    return known_edge.any(dim=-2)  # (B, M) bool


__all__ = [
    "TRAIN_MOTHER_TOPOLOGIES",
    "_HAS_MOTHER_GRAPH",
    "_SEARCH_LINEAR_SHAPE_DIMS",
    "_SEARCH_LINEAR_SHAPE_SLOTS_20",
    "_SEARCH_LINEAR_SHAPE_SLOTS_SISO_20",
    "_SEARCH_LINEAR_FAMILY_DECK",
    "_SEARCH_MECH_PLANT_DECK",
    "_SEARCH_STITCH_MODES",
    "_SEARCH_STITCH_LOOP_COUNTS",
    "_SEARCH_STITCH_COMBO_DECK_8",
    "_SEARCH_STITCH_COUPLED_SHAPES_SMALL",
    "_SEARCH_STITCH_COUPLED_SHAPES_LARGE",
    "_SEARCH_STITCH_LOOP_MIXTURE",
    "_SEARCH_STITCH_COUPLED_FAMILIES",
    "_mix_hash",
    "TeacherKind",
    "SearchDistillConfig",
    "SearchTicket",
    "sample_search_ticket",
    "_enforce_shared_resource_coupling",
    "_stitch_linear_sub_batches",
    "build_stitch_batch_for_search_ticket",
    "build_batch_for_search_ticket",
    "SearchBatchPrefetcher",
    "_init_search_coverage_ledger",
    "_update_search_coverage_ledger",
    "compute_obs_clean_mask",
    "compute_outer_pi_sp_mask",
    "compute_art3_identifiable_mask",
]
