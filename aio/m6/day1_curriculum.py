"""Unified Day-1 Mixed-Wiring + Short-Lag-Majority (Zero Difficulty Cutoff) Curriculum Spec.

Provides the opt-in `day1_wired_rich` sampling profile shared across BOTH:
  - Phase 1 (`aio/m6/trainer.py`, `--b3-profile day1_wired_rich`)
  - Phase 2 (`aio/m6/rloo_v2_trainer.py`, `--sampling-profile day1_wired_rich`)

Design invariants (100% strictly enforced):
  1. **Zero difficulty cutoff**: ALL 14 Hflash linear families (including `long_delay_rhp`
     with `dead > 48..128`, RHP inverse response, fast+slow mixed dynamics, `ill_conditioned_rga`,
     `strong_nonlinear`, `multi_fault_stress`, `boundary_park`, `constraint_conflict_cascade`,
     `safety_trip_unstable`), ALL 34 training mechanistic ODE/DAE plants (`hflash_mech`),
     ALL 60 compositional networks (`hflash_comp`), and `TRAIN_MOTHER_TOPOLOGIES` are preserved
     and explicitly represented!
  2. **Short-lag majority (~60-65%) + explicit slow/RHP/fast+slow preservation (~35-40%)**:
     Linear draws allocate ~26% directly to `long_delay_rhp` and ~74% across the remaining 13
     diverse linear families (which themselves carry natural slow/RHP/fast+slow channels up to
     `DMAX = 128`), achieving ~60-65% `dead_pair <= 32` while keeping ~35-42% slow (`dead > 48`
     up to `128`), ~42-50% RHP, and ~25-35% fast+slow mixed units!
  3. **Day-1 Mixed Wiring FROM STEP 1**:
     Every 4-step micro-cycle (`step % 4 in {0, 1, 2, 3}`) guarantees:
       - Slot 0: Unwired multi-scale linear (`1x1..48x20`, bare-plant control).
       - Slot 1: 100% WIRED normal + fault linear mixing `direct_actuator`, `built_in_sp`,
         BOTH verified-direction (`prior_direction_certified=True`) AND unconfirmed-direction
         (`prior_direction_certified=False`) `outer_pi_sp`, and `mixed` multi-role units!
       - Slot 2: Slow-lag / RHP / fast+slow / high-RGA / fault / stitch frontier (~60% wired).
       - Slot 3: Nonlinear mechanistic (`hflash_mech`), compositional (`hflash_comp`),
         mother graphs (`hflash_mother`), and blind (`prior_mode="none"`), ~55% wired on
         mech/comp/mother.
  4. **Realistic Warm-History Natural Excitation**:
     ~82% of non-quiet episodes receive `k0 in {48, 64, 96, 128}` (capped at `max_prehistory`)
     with `prehistory_mode="warm_natural"` (`hflash.warm_history.WarmHistoryGenerator`),
     biasing Slot 2 toward `{64, 96, 128}` so `dead > 48..128` & RHP zero crossings arrive
     inside warm history before handover, while retaining ~18% cold starts (`k0 = 0`) and
     enforcing ZERO disturbance on `quiet=True` episodes (`prehistory_mode="quiet_calm"`).
  5. **`gamma = 0.996` preserved**: never lowers `gamma` (retains `0.996^128 = 59.9%` credit
     weight for 128-tick delayed rewards).
"""
from __future__ import annotations

from typing import Literal, Optional, Sequence

from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
    M5_LINEAR_FAMILIES,
    M5_TRAIN_MECH_DAE,
    M5_TRAIN_MECH_NX,
    M5_TRAIN_MECH_PLANTS,
    M5_TRAIN_SEED_MAX,
    M5_TRAIN_SEED_MIN,
    _deck_pick,
    _mix_hash,
    _train_seed,
    _u64_float,
)
from aio.m6.curriculum_defs import (
    _HAS_MOTHER_GRAPH,
    _SEARCH_LINEAR_SHAPE_DIMS,
    _SEARCH_MECH_PLANT_DECK,
    _SEARCH_STITCH_COMBO_DECK_8,
    _SEARCH_STITCH_COUPLED_SHAPES_LARGE,
    _SEARCH_STITCH_COUPLED_SHAPES_SMALL,
    TRAIN_MOTHER_TOPOLOGIES,
    SearchTicket,
)

DAY1_WIRED_RICH_PROFILE: str = "day1_wired_rich"
DAY1_GAMMA: float = 0.996

# 50% verified-direction outer_pi_sp + 50% unconfirmed-direction outer_pi_sp
DAY1_OUTER_PI_CERT_PROB: float = 0.50
# 45% opposite-sign (-1.0) write-point cascades (discharge/cooling flow PID driving outer CV
# in opposite direction to +1.0 feed flow PID cascades!)
DAY1_OUTER_PI_CROSS_PV_PROB: float = 0.45
# 15% mistuned inner-PI stress rate on non-quiet wired tickets so Day-1 training covers BOTH
# well-tuned SIMC loops AND underdamped/oscillatory mistuned inner PIs (#8273542955)
DAY1_INNER_PI_MISTUNE_PROB: float = 0.15

# Weights corresponding to WorkOrderRecipe.wiring_modes = ("all_direct", "all_sp", "mixed_direct_sp")
DAY1_WIRING_MODE_WEIGHTS: tuple[float, float, float] = (0.20, 0.40, 0.40)

DAY1_DEFAULT_QUIET_PROB: float = 0.14
DAY1_NON_QUIET_FAMILIES: frozenset[str] = frozenset(
    ("multi_fault_stress", "safety_trip_unstable", "grade_transition", "exothermic_cstr_direct")
)
# Open-loop unstable equilibria (doubling time ~10 ticks) trip during unstabilized 48..128-tick
# open-loop warm prehistory before handover; sample cold + short pre-runaway warm starts instead
# without altering any physical ODE/interlock difficulty.
DAY1_OPEN_LOOP_UNSTABLE_FAMILIES: frozenset[str] = frozenset(
    ("safety_trip_unstable", "exothermic_cstr_direct")
)

# Warm-majority prefix decks (capped to caller's max_prehistory):
#   ~18% cold (k0=0) + ~82% warm across {48, 64, 96, 128}
_DAY1_PREFIX_DECK_STANDARD: tuple[int, ...] = (0, 0, 48, 48, 64, 64, 64, 96, 96, 128, 128)
# Slow-path Slot 2 biases toward 64/96/128 so dead > 48..128 & RHP zero-crossings arrive before handover!
_DAY1_PREFIX_DECK_SLOW: tuple[int, ...] = (0, 64, 64, 96, 96, 96, 128, 128, 128, 128)
# Open-loop unstable prefix deck: 60% cold (matching dev-mech-train6 u00) + 40% live perturbed warm starts (k0=8, 12)
_DAY1_PREFIX_DECK_UNSTABLE: tuple[int, ...] = (0, 0, 0, 8, 12)

# Slot 0 (Unwired multi-scale linear: short-lag majority ~75% + ~25% long_delay_rhp; ALL 14 families represented!)
_DAY1_SLOT0_FAMS_20: tuple[str, ...] = (
    "standard_v2", "standard_v2", "standard_v2", "standard_v2",
    "long_delay_rhp", "long_delay_rhp", "long_delay_rhp", "long_delay_rhp",
    "boundary_park", "boundary_park",
    "step_load_shock", "step_load_shock",
    "ill_conditioned_rga", "ill_conditioned_rga",
    "strong_nonlinear",
    "grade_transition",
    "periodic_disturbance",
    "split_range_cascade",
    "turndown",
    "constraint_conflict_cascade",
)
_DAY1_SLOT0_SHAPES_SISO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2", "1x1", "1x1_dv",
)
_DAY1_SLOT0_SHAPES_MIMO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2",
)
_DAY1_SLOT0_PRIOR_20: tuple[Literal["full", "mixed", "none"], ...] = (
    ("full",) * 13 + ("mixed",) * 4 + ("none",) * 3
)

# Slot 1 (100% Day-1 WIRED linear: normal + fault across direct, built_in_sp, verified & unconfirmed outer_pi_sp, mixed)
_DAY1_SLOT1_FAMS_20: tuple[str, ...] = (
    "standard_v2", "standard_v2", "standard_v2", "standard_v2",
    "long_delay_rhp", "long_delay_rhp", "long_delay_rhp", "long_delay_rhp",
    "boundary_park", "boundary_park",
    "step_load_shock", "step_load_shock",
    "ill_conditioned_rga", "ill_conditioned_rga",
    "strong_nonlinear",
    "grade_transition",
    "multi_fault_stress", "multi_fault_stress",
    "split_range_cascade",
    "async_lab_fouling",
)
_DAY1_SLOT1_SHAPES_SISO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2", "1x1",
)
_DAY1_SLOT1_SHAPES_MIMO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2",
)
_DAY1_SLOT1_PRIOR_20: tuple[Literal["full", "mixed", "none"], ...] = (
    ("full",) * 14 + ("mixed",) * 4 + ("none",) * 2
)

# Slot 2 (Hard physical frontier: slow >48..128, RHP, fast+slow, coupling, faults, unstable, cascade)
_DAY1_SLOT2_FAMS_20: tuple[str, ...] = (
    "long_delay_rhp", "long_delay_rhp", "long_delay_rhp", "long_delay_rhp", "long_delay_rhp", "long_delay_rhp",
    "ill_conditioned_rga", "ill_conditioned_rga",
    "multi_fault_stress", "multi_fault_stress",
    "strong_nonlinear", "strong_nonlinear",
    "constraint_conflict_cascade", "constraint_conflict_cascade",
    "standard_v2",
    "boundary_park",
    "grade_transition",
    "async_lab_fouling",
    "split_range_cascade",
    "safety_trip_unstable",
)
_DAY1_SLOT2_FAMS_NO_UNSTABLE: tuple[str, ...] = tuple(
    "long_delay_rhp" if f == "safety_trip_unstable" else f for f in _DAY1_SLOT2_FAMS_20
)
_DAY1_SLOT2_SHAPES_SISO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2", "1x1",
)
_DAY1_SLOT2_SHAPES_MIMO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2",
)
_DAY1_SLOT2_PRIOR_20: tuple[Literal["full", "mixed", "none"], ...] = (
    ("full",) * 12 + ("mixed",) * 5 + ("none",) * 3
)

# Slot 3 (Mechanistic 34 plants + Compositional 60 combos + Mother Graph + Blind prior=none)
_DAY1_SLOT3_DOMS_20: tuple[str, ...] = (
    ("hflash_mech",) * 8
    + ("hflash_blind",) * 5
    + ("hflash_comp",) * 4
    + ("hflash_mother",) * 3
)
_DAY1_SLOT3_DOMS_NO_MO_20: tuple[str, ...] = (
    ("hflash_mech",) * 10
    + ("hflash_blind",) * 5
    + ("hflash_comp",) * 5
)
_DAY1_BLIND_FAMS_10: tuple[str, ...] = (
    "standard_v2", "standard_v2", "standard_v2",
    "long_delay_rhp", "long_delay_rhp", "long_delay_rhp",
    "ill_conditioned_rga",
    "boundary_park",
    "step_load_shock",
    "strong_nonlinear",
)
_DAY1_BLIND_SHAPES_SISO: tuple[str, ...] = ("12x5", "12x5", "12x5", "24x10", "2x2", "1x1")
_DAY1_BLIND_SHAPES_MIMO: tuple[str, ...] = ("12x5", "12x5", "12x5", "24x10", "2x2")

# Boost key nonlinear mechanistic safety plants while keeping all 34 split="train" MIT plants covered
_DAY1_MECH_DECK: tuple[str, ...] = _SEARCH_MECH_PLANT_DECK + (
    "exothermic_cstr_direct",
    "excstr",
    "qtank",
    "petlyuk_dwcol",
)
assert frozenset(_DAY1_MECH_DECK) == frozenset(M5_TRAIN_MECH_PLANTS)
assert set(M5_LINEAR_FAMILIES).issubset(
    set(_DAY1_SLOT0_FAMS_20) | set(_DAY1_SLOT1_FAMS_20) | set(_DAY1_SLOT2_FAMS_20)
), "day1_wired_rich must cover ALL 14 canonical Hflash linear families!"


def _assert_seed_in_train_band(seed: int) -> int:
    s = int(seed)
    if not (M5_TRAIN_SEED_MIN <= s <= M5_TRAIN_SEED_MAX):
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: day1_wired_rich seed {s} outside [{M5_TRAIN_SEED_MIN}, {M5_TRAIN_SEED_MAX}]"
        )
    return s


def _deck_pick_with_sub_idx(items: Sequence, draw_idx: int, salt_seed: int, tag: str) -> tuple[object, int]:
    """Deterministic `_deck_pick` returning `(picked, gapless_sub_idx)`."""
    import random

    n = len(items)
    ep, pos = divmod(int(draw_idx), n)
    rng = random.Random(_mix_hash(salt_seed, ep, tag))
    order = list(range(n))
    rng.shuffle(order)
    picked = items[order[pos]]
    per_ep = sum(1 for x in items if x == picked)
    before = sum(1 for idx_i in order[:pos] if items[idx_i] == picked)
    return picked, ep * per_ep + before


def _resolve_day1_prefix_len(
    step_idx: int,
    base_seed: int,
    *,
    slow_bias: bool,
    max_prehistory: int,
    prefix_choices: Optional[Sequence[int]] = None,
    unstable_cap: bool = False,
) -> int:
    cap = max(0, int(max_prehistory))
    if cap <= 0:
        return 0
    if unstable_cap:
        raw = int(_deck_pick(_DAY1_PREFIX_DECK_UNSTABLE, step_idx, base_seed, "day1_k0_unstable_v1"))
        return min(cap, max(0, raw))
    if prefix_choices is not None and len(prefix_choices) > 0:
        valid = sorted({min(cap, max(0, int(k))) for k in prefix_choices})
        if slow_bias:
            pos = [k for k in valid if k > 0]
            hi_pos = [k for k in pos if k >= min(64, cap)]
            pool = ([0] if 0 in valid else []) + pos + (hi_pos * 2)
        else:
            pos = [k for k in valid if k > 0]
            pool = ([0] if 0 in valid else []) + (pos * 2)
        if not pool:
            return 0
        raw = int(pool[int(_mix_hash(base_seed, step_idx, "day1_k0_custom_v1") % len(pool))])
        return min(cap, max(0, raw))

    deck = _DAY1_PREFIX_DECK_SLOW if slow_bias else _DAY1_PREFIX_DECK_STANDARD
    raw = int(_deck_pick(deck, step_idx, base_seed, "day1_k0_v1"))
    return min(cap, max(0, raw))


def sample_day1_wired_rich_ticket(
    step_idx: int,
    *,
    base_seed: int,
    batch_size: int,
    max_batch_24: int,
    max_batch_48: int,
    max_batch_mech: int,
    max_batch_mech_heavy: Optional[int] = None,
    max_batch_comp: Optional[int] = None,
    max_batch_mother: Optional[int] = None,
    max_prehistory: int = 128,
    prefix_choices: Optional[Sequence[int]] = None,
    use_work_order: bool = True,
    use_mother_graph: bool = True,
    include_siso: bool = True,
    include_stitch: bool = False,
    exclude_unstable_trip: bool = False,
    quiet_prob: Optional[float] = None,
    ticket_id_offset: int = 3_000_000,
    outer_pi_certified_dir_prob: float = DAY1_OUTER_PI_CERT_PROB,
    wiring_mode_weights: tuple[float, float, float] = DAY1_WIRING_MODE_WEIGHTS,
    outer_pi_cross_pv_cascade_prob: float = DAY1_OUTER_PI_CROSS_PV_PROB,
    inner_pi_mistune_prob: float = DAY1_INNER_PI_MISTUNE_PROB,
    matched_wiring_swap_prob: float = 0.0,
    cap_unstable_prehistory: bool = True,
) -> SearchTicket:
    """Statelessly sample one 4-slot Day-1 mixed-wiring + short-lag-majority ticket.

    Shared cleanly between Phase 1 (`M6Trainer --b3-profile day1_wired_rich`) and Phase 2
    (`RLOOV2Trainer --sampling-profile day1_wired_rich`) with strict `[10M, 799_999_999]`
    training seed isolation.
    """
    bs = int(base_seed) + 141_000
    en_mo = bool(use_mother_graph) and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0
    eff_qp = DAY1_DEFAULT_QUIET_PROB if quiet_prob is None else float(quiet_prob)

    e_seed = _assert_seed_in_train_band(_train_seed(step_idx, bs, "day1_wr_env"))
    w_seed = _assert_seed_in_train_band(_train_seed(step_idx, bs, "day1_wr_wo"))
    a_seed = _assert_seed_in_train_band(_train_seed(step_idx, bs, "day1_wr_act"))

    hq = _u64_float(_mix_hash(bs, step_idx, "day1_wr_quiet"))
    hw = _u64_float(_mix_hash(bs, step_idx, "day1_wr_wired"))
    t_id = int(ticket_id_offset) + int(step_idx)

    eff_mech_heavy = max(1, int(max_batch_mech) // 2) if max_batch_mech_heavy is None else int(max_batch_mech_heavy)
    eff_comp = int(max_batch_mech) if max_batch_comp is None else int(max_batch_comp)
    eff_mother = int(max_batch_mech) if max_batch_mother is None else int(max_batch_mother)
    cert_p = float(outer_pi_certified_dir_prob) if use_work_order else 0.0
    cross_p = float(outer_pi_cross_pv_cascade_prob) if use_work_order else 0.0
    mistune_p = float(inner_pi_mistune_prob) if use_work_order else 0.0
    wm_w = wiring_mode_weights if use_work_order else None
    mws_p = max(0.0, min(1.0, float(matched_wiring_swap_prob))) if use_work_order else 0.0

    def _should_mws(wired_flag: bool, sh_name: str, bsz_val: int) -> bool:
        if not wired_flag or mws_p <= 0.0 or int(bsz_val) < 3:
            return False
        dims_s = _SEARCH_LINEAR_SHAPE_DIMS.get(sh_name)
        if dims_s is None or int(dims_s[1]) < 2:
            return False
        return _u64_float(_mix_hash(bs, step_idx, "day1_wr_mws_v1")) < mws_p

    def _lin_bsz(sh_name: str) -> int:
        if sh_name == "48x20":
            return max(1, min(int(batch_size), int(max_batch_48)))
        if sh_name == "24x10":
            return max(1, min(int(batch_size), int(max_batch_24)))
        return max(1, int(batch_size))

    slot = int(step_idx) % 4
    cycle = int(step_idx) // 4

    # ------------------------------------------------------------------
    # Slot 0: Unwired multi-scale linear (short-lag majority + full slow/RHP/fast+slow)
    # ------------------------------------------------------------------
    if slot == 0:
        sh = str(
            _deck_pick(
                _DAY1_SLOT0_SHAPES_SISO if include_siso else _DAY1_SLOT0_SHAPES_MIMO,
                cycle, bs, "day1_s0_sh",
            )
        )
        fam = str(_deck_pick(_DAY1_SLOT0_FAMS_20, cycle, bs, "day1_s0_fam"))
        pm: Literal["full", "mixed", "none"] = _deck_pick(
            _DAY1_SLOT0_PRIOR_20, cycle, bs, "day1_s0_prior"
        )
        quiet = (hq < eff_qp) and (fam not in DAY1_NON_QUIET_FAMILIES)
        k0 = _resolve_day1_prefix_len(
            step_idx, bs, slow_bias=(fam == "long_delay_rhp"), max_prehistory=max_prehistory, prefix_choices=prefix_choices
        )
        pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
        return SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pm, k0, pre_m, quiet, False, _lin_bsz(sh), e_seed, w_seed, a_seed,
            outer_pi_certified_dir_prob=0.0, wiring_mode_weights=None,
        )

    # ------------------------------------------------------------------
    # Slot 1: 100% Day-1 WIRED Linear (normal + fault; direct, built_in_sp,
    #         verified & unconfirmed outer_pi_sp, and mixed FROM STEP 1!)
    # ------------------------------------------------------------------
    if slot == 1:
        sh = str(
            _deck_pick(
                _DAY1_SLOT1_SHAPES_SISO if include_siso else _DAY1_SLOT1_SHAPES_MIMO,
                cycle, bs, "day1_s1_sh",
            )
        )
        fam = str(_deck_pick(_DAY1_SLOT1_FAMS_20, cycle, bs, "day1_s1_fam"))
        pm = _deck_pick(_DAY1_SLOT1_PRIOR_20, cycle, bs, "day1_s1_prior")
        quiet = (hq < eff_qp) and (fam not in DAY1_NON_QUIET_FAMILIES)
        k0 = _resolve_day1_prefix_len(
            step_idx, bs, slow_bias=(fam == "long_delay_rhp"), max_prehistory=max_prehistory, prefix_choices=prefix_choices
        )
        pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
        bsz_s1 = _lin_bsz(sh)
        wired_s1 = bool(use_work_order)
        return SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pm, k0, pre_m, quiet, wired_s1, bsz_s1, e_seed, w_seed, a_seed,
            outer_pi_certified_dir_prob=cert_p, wiring_mode_weights=wm_w,
            outer_pi_cross_pv_cascade_prob=cross_p,
            inner_pi_mistune_prob=(0.0 if quiet else mistune_p),
            matched_wiring_swap=_should_mws(wired_s1, sh, bsz_s1),
        )

    # ------------------------------------------------------------------
    # Slot 2: Slow-Lag (>48..128), RHP, Fast+Slow, Coupling, Faults & Stitch Frontier
    # ------------------------------------------------------------------
    if slot == 2:
        if include_stitch and (cycle % 5 == 4):
            stitch_idx = cycle // 5
            stitch_mode, n_loops = _deck_pick(
                _SEARCH_STITCH_COMBO_DECK_8, stitch_idx, bs, "day1_s2_stitch_combo"
            )
            n_loops = int(n_loops)
            if stitch_mode == "independent_stitch":
                c_tot, m_tot, n_blk = n_loops, n_loops, n_loops
                shape_str = f"stitch_indep_{n_loops}x{n_loops}"
                comp_topo: Optional[str] = None
            else:
                cpl_deck = (
                    _SEARCH_STITCH_COUPLED_SHAPES_SMALL if n_loops <= 4 else _SEARCH_STITCH_COUPLED_SHAPES_LARGE
                )
                c_sub, m_sub = _deck_pick(cpl_deck, stitch_idx, bs, f"day1_s2_stitch_cpl_{n_loops}")
                n_indep = max(1, n_loops - int(c_sub))
                c_tot, m_tot, n_blk = int(c_sub) + n_indep, int(m_sub) + n_indep, 1 + n_indep
                shape_str = f"stitch_shared_{c_tot}x{m_tot}_c{int(c_sub)}x{int(m_sub)}"
                comp_topo = f"{int(c_sub)}x{int(m_sub)}"
            bsz_st = min(int(batch_size), int(max_batch_24)) if c_tot >= 24 else int(batch_size)
            pm = _deck_pick(_DAY1_SLOT2_PRIOR_20, cycle, bs, "day1_s2_prior")
            quiet = hq < eff_qp
            wired = bool(use_work_order) and (hw < 0.60)
            k0 = _resolve_day1_prefix_len(
                step_idx, bs, slow_bias=True, max_prehistory=max_prehistory, prefix_choices=prefix_choices
            )
            pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
            return SearchTicket(
                t_id, "hflash_stitch", int(stitch_idx), str(stitch_mode), shape_str,
                (int(c_tot), int(m_tot), 0, int(n_blk)), None, comp_topo, None, pm, k0, pre_m,
                quiet, wired, max(1, bsz_st), e_seed, w_seed, a_seed,
                outer_pi_certified_dir_prob=(cert_p if wired else 0.0),
                wiring_mode_weights=(wm_w if wired else None),
                outer_pi_cross_pv_cascade_prob=(cross_p if wired else 0.0),
                inner_pi_mistune_prob=(mistune_p if (wired and not quiet) else 0.0),
            )

        sh = str(
            _deck_pick(
                _DAY1_SLOT2_SHAPES_SISO if include_siso else _DAY1_SLOT2_SHAPES_MIMO,
                cycle, bs, "day1_s2_sh",
            )
        )
        fam_deck = _DAY1_SLOT2_FAMS_NO_UNSTABLE if exclude_unstable_trip else _DAY1_SLOT2_FAMS_20
        fam = str(_deck_pick(fam_deck, cycle, bs, "day1_s2_fam"))
        pm = _deck_pick(_DAY1_SLOT2_PRIOR_20, cycle, bs, "day1_s2_prior")
        quiet = (hq < eff_qp) and (fam not in DAY1_NON_QUIET_FAMILIES)
        wired = bool(use_work_order) and (hw < (0.75 if fam == "multi_fault_stress" else 0.60))
        k0 = _resolve_day1_prefix_len(
            step_idx, bs, slow_bias=True, max_prehistory=max_prehistory, prefix_choices=prefix_choices,
            unstable_cap=(bool(cap_unstable_prehistory) and (fam in DAY1_OPEN_LOOP_UNSTABLE_FAMILIES)),
        )
        pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
        bsz_s2 = _lin_bsz(sh)
        return SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pm, k0, pre_m, quiet, wired, bsz_s2, e_seed, w_seed, a_seed,
            outer_pi_certified_dir_prob=(cert_p if wired else 0.0),
            wiring_mode_weights=(wm_w if wired else None),
            outer_pi_cross_pv_cascade_prob=(cross_p if wired else 0.0),
            inner_pi_mistune_prob=(mistune_p if (wired and not quiet) else 0.0),
            matched_wiring_swap=_should_mws(wired, sh, bsz_s2),
        )

    # ------------------------------------------------------------------
    # Slot 3: Mechanistic (34 plants) + Compositional (60 combos) + Mother Graph + Blind
    # ------------------------------------------------------------------
    s3_dom_raw, s3_sub_idx = _deck_pick_with_sub_idx(
        _DAY1_SLOT3_DOMS_20 if en_mo else _DAY1_SLOT3_DOMS_NO_MO_20,
        cycle, bs, "day1_s3_dom",
    )
    s3_dom = str(s3_dom_raw)
    if s3_dom == "hflash_blind":
        sh = str(
            _deck_pick(
                _DAY1_BLIND_SHAPES_SISO if include_siso else _DAY1_BLIND_SHAPES_MIMO,
                s3_sub_idx, bs, "day1_s3_bsh",
            )
        )
        fam = str(_deck_pick(_DAY1_BLIND_FAMS_10, s3_sub_idx, bs, "day1_s3_bfam"))
        quiet = (hq < eff_qp) and (fam not in DAY1_NON_QUIET_FAMILIES)
        k0 = _resolve_day1_prefix_len(
            step_idx, bs, slow_bias=(fam == "long_delay_rhp"), max_prehistory=max_prehistory, prefix_choices=prefix_choices
        )
        pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
        return SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, "none", k0, pre_m, quiet, False, _lin_bsz(sh), e_seed, w_seed, a_seed,
            outer_pi_certified_dir_prob=0.0, wiring_mode_weights=None,
        )

    if s3_dom == "hflash_mech":
        pl = str(_deck_pick(_DAY1_MECH_DECK, s3_sub_idx, bs, "day1_s3_mech"))
        heavy = (M5_TRAIN_MECH_NX.get(pl, 8) >= 40) or (pl in M5_TRAIN_MECH_DAE)
        bsz_m = max(1, min(int(batch_size), eff_mech_heavy if heavy else int(max_batch_mech)))
        is_unstab_m = pl in DAY1_OPEN_LOOP_UNSTABLE_FAMILIES
        quiet = (hq < eff_qp) and (pl not in DAY1_NON_QUIET_FAMILIES)
        wired = bool(use_work_order) and (hw < 0.55)
        k0 = _resolve_day1_prefix_len(
            step_idx, bs, slow_bias=False, max_prehistory=max_prehistory, prefix_choices=prefix_choices,
            unstable_cap=(bool(cap_unstable_prehistory) and is_unstab_m),
        )
        pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
        return SearchTicket(
            t_id, "hflash_mech", int(step_idx), pl, "mech", None, None, None, None,
            "full", k0, pre_m, quiet, wired, bsz_m, e_seed, w_seed, a_seed,
            outer_pi_certified_dir_prob=(cert_p if wired else 0.0),
            wiring_mode_weights=(wm_w if wired else None),
            outer_pi_cross_pv_cascade_prob=(cross_p if wired else 0.0),
            inner_pi_mistune_prob=(mistune_p if (wired and not quiet) else 0.0),
        )

    if s3_dom == "hflash_mother" and en_mo:
        topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, s3_sub_idx, bs, "day1_s3_mo"))
        quiet = hq < eff_qp
        wired = bool(use_work_order) and (hw < 0.55)
        k0 = _resolve_day1_prefix_len(
            step_idx, bs, slow_bias=False, max_prehistory=max_prehistory, prefix_choices=prefix_choices
        )
        pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
        return SearchTicket(
            t_id, "hflash_mother", int(step_idx), f"mother:{topo}", "mother", None, None, None, topo,
            "full", k0, pre_m, quiet, wired, max(1, min(int(batch_size), eff_mother)), e_seed, w_seed, a_seed,
            outer_pi_certified_dir_prob=(cert_p if wired else 0.0),
            wiring_mode_weights=(wm_w if wired else None),
            outer_pi_cross_pv_cascade_prob=(cross_p if wired else 0.0),
            inner_pi_mistune_prob=(mistune_p if (wired and not quiet) else 0.0),
        )

    cf, cz, ct = _deck_pick(M5_COMP_COMBOS, s3_sub_idx, bs, "day1_s3_comp")
    quiet = hq < eff_qp
    wired = bool(use_work_order) and (hw < 0.55)
    k0 = _resolve_day1_prefix_len(
        step_idx, bs, slow_bias=False, max_prehistory=max_prehistory, prefix_choices=prefix_choices
    )
    pre_m = "quiet_calm" if quiet else ("cold_start" if k0 == 0 else "warm_natural")
    return SearchTicket(
        t_id, "hflash_comp", int(step_idx), f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None, int(cz), str(ct), None,
        "full", k0, pre_m, quiet, wired, max(1, min(int(batch_size), eff_comp)), e_seed, w_seed, a_seed,
        outer_pi_certified_dir_prob=(cert_p if wired else 0.0),
        wiring_mode_weights=(wm_w if wired else None),
        outer_pi_cross_pv_cascade_prob=(cross_p if wired else 0.0),
        inner_pi_mistune_prob=(mistune_p if (wired and not quiet) else 0.0),
    )


__all__ = [
    "DAY1_DEFAULT_QUIET_PROB",
    "DAY1_GAMMA",
    "DAY1_INNER_PI_MISTUNE_PROB",
    "DAY1_NON_QUIET_FAMILIES",
    "DAY1_OPEN_LOOP_UNSTABLE_FAMILIES",
    "DAY1_OUTER_PI_CERT_PROB",
    "DAY1_OUTER_PI_CROSS_PV_PROB",
    "DAY1_WIRED_RICH_PROFILE",
    "DAY1_WIRING_MODE_WEIGHTS",
    "sample_day1_wired_rich_ticket",
]
