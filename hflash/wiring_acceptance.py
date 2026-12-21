"""Empirical Multi-Menu & Multi-Correction Wiring Sensitivity and Acceptance Protocol (Issue #558).

Implements the reproducible `#558 (2026-12-21T19:17:01Z)` acceptance protocol in pure
`hflash` + `torch` (zero `aio` dependency, zero modification to frozen packs or physics):

1. Reproduces the 6-zone ring header (`build_compositional_plant("header", 6, "ring")`)
   mixed-wiring vs inner-PI integral-time sensitivity study across progressively expanded
   action menus (`sparse_single` [53], `coordinated_group` [341], `refined_magnitude` [775])
   and across multiple correction-opportunity regimes (`correction_steps=1` single initial
   move at `k=0`, `correction_steps=2` re-opening a second corrective opportunity at a
   mid-horizon tick such as `k=4` or `k=8`, or arbitrary explicit correction schedules).
2. Verifies the first-tick parity invariant (`(q == q[:, :1]).all()` across all `(wiring, Ti)`
   combinations on tick 0) and measurement health (`cv_known > 0`, `cv_age == 0`) on every tick.
3. Evaluates structured metrics for every `(menu_name, correction_steps)` cell:
   `hold_loss`, `both_known_loss`, `wiring_only_loss`, `tuning_only_loss`,
   `ignore_tuning_extra_pct`, `ignore_wiring_extra_pct`, `mean_max_viol`, `infeasible_rate`,
   `mean_travel`, and `dominant_factor`.
4. Enforces the automatic ranking-stability gate (`evaluate_acceptance_stability`):
   whenever `dominant_factor` flips across action menus OR across correction depth, or when
   loss / violation / travel / feasibility deltas exceed bounds, marks `status="diagnostic_only"`
   and `allow_training_mix_change=False` — enforcing `#558`'s rule:
   *"不稳定的结论保留为诊断。不要根据一次候选表排名直接改训练配比。"*
5. Exposes a plant-agnostic entry point (`evaluate_regime_acceptance`) accepting ANY
   `ProcessBatch` (linear or mechanistic) or `Plant`, arbitrary 2-factor grids, multiple
   action menus, and multiple correction schedules, emitting a strictly JSON-serializable report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.limits import command_bounds
from hflash.core.step import observe, reset, step
from hflash.core.types import ProcessBatch, SimState
from hflash.engine.solver import Plant
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.protocol.obs import unpermute_action
from hflash.wiring import (
    ROLE_OUTER_PI_SP,
    ChannelWiringSpec,
    compile_wiring_recipe,
    concat_wired_batches,
    init_wiring_state,
    inspect_plant_port_capabilities,
)

# ---------------------------------------------------------------------------
# Canonical Issue #558 6-zone ring header specification
# ---------------------------------------------------------------------------
HEADER6_MV_NAMES: tuple[str, ...] = (
    "u_hdr",
    *(f"u_in_{j}" for j in range(1, 7)),
    *(f"u_out_{j}" for j in range(1, 7)),
)
HEADER6_PV_NAMES: tuple[str, ...] = (
    "P_hdr",
    *(f"L_tk_{j}" for j in range(1, 7)),
    *(f"F_out_{j}" for j in range(1, 7)),
)
HEADER6_DEFAULT_KP: tuple[float, ...] = (0.22,) + (0.021,) * 6 + (0.17,) * 6
HEADER6_DEFAULT_TI: tuple[float, ...] = (45.0,) + (120.0,) * 6 + (35.0,) * 6
HEADER6_DEFAULT_WIRINGS: tuple[tuple[bool, ...], ...] = (
    (False,) * 7 + (True,) * 6,
    (True,) * 7 + (False,) * 6,
)
HEADER6_DEFAULT_TI_MULTS: tuple[float, ...] = (0.5, 1.0, 2.0)
HEADER6_DEFAULT_SEEDS: tuple[int, ...] = tuple(range(6291, 6299))
HEADER6_DEFAULT_HORIZON: int = 16
HEADER6_DEFAULT_MENU_SEED: int = 9004
HEADER6_MENU_NAMES: tuple[str, ...] = (
    "sparse_single",
    "coordinated_group",
    "refined_magnitude",
)


def _header6_target_offsets() -> torch.Tensor:
    """Return the 4 outflow step-target profiles `(4, 13)` in tolerance units from `#558`."""
    order = torch.zeros(4, 13, dtype=torch.float32)
    order[:, 7:] = torch.tensor(
        [
            [1.0] * 6,
            [-1.0] * 6,
            [1.0, -1.0] * 3,
            [-1.0, 1.0] * 3,
        ],
        dtype=torch.float32,
    )
    return order


def _expand_header6_menu(
    old: torch.Tensor,
    h_vals: torch.Tensor,
    g_vals: torch.Tensor,
    *,
    include_half: bool = False,
) -> torch.Tensor:
    """Append deduplicated, deterministically sorted group moves preserving `old` as an exact prefix."""
    old_rows = set(map(tuple, old.tolist()))
    rows = set(old_rows)
    if include_half:
        rows.update(map(tuple, (old * 0.5).tolist()))
    for a, b, c in torch.cartesian_prod(h_vals, g_vals, g_vals).tolist():
        for sign_pat in ([1.0] * 6, [1.0, -1.0] * 3):
            rows.add(tuple([a] + [b * x for x in sign_pat] + [c * x for x in sign_pat]))
    new_rows = sorted(rows - old_rows)
    if not new_rows:
        return old.clone()
    return torch.cat([old, torch.tensor(new_rows, dtype=old.dtype)], dim=0)


def build_header6_action_menus(seed: int = HEADER6_DEFAULT_MENU_SEED) -> dict[str, torch.Tensor]:
    """Construct the exact 3-tier `#558` action menus for 6-zone ring header.

    Returns an ordered dict mapping menu name to `(n_actions, 13)` float32 tensor in `[-1, 1]`:
      - `"sparse_single"`     : 53 actions (neutral hold + +/- identity, uniform, 12 random vectors)
      - `"coordinated_group"` : 341 actions (adds 0.5x scaling + synchronized/alternating header/in/out moves)
      - `"refined_magnitude"` : 775 actions (adds refined 9-level group magnitudes with header trim)

    Invariant: row 0 of every menu is all-zeros (neutral hold), and each smaller menu is an
    exact leading prefix of the larger menus.
    """
    gen = torch.Generator().manual_seed(int(seed))
    r = torch.randint(-2, 3, (12, 13), generator=gen).to(torch.float32) / 2.0
    v = torch.cat([torch.eye(13, dtype=torch.float32), torch.ones(1, 13, dtype=torch.float32), r], dim=0)
    sparse_single = torch.cat([torch.zeros(1, 13, dtype=torch.float32), v, -v], dim=0)
    half_grid = torch.linspace(-1.0, 1.0, 5, dtype=torch.float32)
    coordinated_group = _expand_header6_menu(sparse_single, half_grid, half_grid, include_half=True)
    refined_magnitude = _expand_header6_menu(
        coordinated_group,
        torch.tensor([-0.25, 0.0, 0.25], dtype=torch.float32),
        torch.linspace(-1.0, 1.0, 9, dtype=torch.float32),
        include_half=False,
    )
    return {
        "sparse_single": sparse_single,
        "coordinated_group": coordinated_group,
        "refined_magnitude": refined_magnitude,
    }


# ---------------------------------------------------------------------------
# Structured cell metrics & stability gate
# ---------------------------------------------------------------------------
def _json_num(val: float) -> Optional[float]:
    f = float(val)
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class AcceptanceCellMetrics:
    """Structured metrics for a single `(menu_name, correction_steps)` evaluation cell."""

    menu_name: str
    correction_steps: int
    correction_ticks: tuple[int, ...]
    n_actions: int
    hold_loss: float
    both_known_loss: float
    wiring_only_loss: float
    tuning_only_loss: float
    ignore_tuning_extra_pct: float
    ignore_wiring_extra_pct: float
    mean_max_viol: float
    selected_max_viol: float
    infeasible_rate: float
    mean_travel: float
    wiring_only_travel: float
    tuning_only_travel: float
    hold_travel: float
    dominant_factor: str
    first_tick_parity_ok: bool = True
    cv_known_all_ok: bool = True
    factor_a_name: str = "wiring"
    factor_b_name: str = "tuning"

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly RFC-8259 JSON-serializable dict (no NaN/Inf)."""
        raw = asdict(self)
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, tuple):
                out[k] = list(v)
            elif isinstance(v, float):
                out[k] = _json_num(v)
            else:
                out[k] = v
        out["all_finite"] = all(
            math.isfinite(float(getattr(self, f)))
            for f in (
                "hold_loss",
                "both_known_loss",
                "wiring_only_loss",
                "tuning_only_loss",
                "ignore_tuning_extra_pct",
                "ignore_wiring_extra_pct",
                "mean_max_viol",
                "selected_max_viol",
                "infeasible_rate",
                "mean_travel",
                "wiring_only_travel",
                "tuning_only_travel",
                "hold_travel",
            )
        )
        return out


def _coerce_cell(cell: Union[AcceptanceCellMetrics, Mapping[str, Any]]) -> AcceptanceCellMetrics:
    """Normalize either an `AcceptanceCellMetrics` instance or a plain dict into `AcceptanceCellMetrics`."""
    if isinstance(cell, AcceptanceCellMetrics):
        return cell
    if not isinstance(cell, Mapping):
        raise TypeError(f"Expected AcceptanceCellMetrics or Mapping, got {type(cell).__name__}")

    def _f(key: str, default: float = 0.0) -> float:
        v = cell.get(key, default)
        return float("nan") if v is None else float(v)

    fa = str(cell.get("factor_a_name", "wiring"))
    fb = str(cell.get("factor_b_name", "tuning"))
    hold_l = _f("hold_loss")
    both_l = _f("both_known_loss")
    wire_l = _f("wiring_only_loss")
    ti_l = _f("tuning_only_loss")

    if "ignore_tuning_extra_pct" in cell and cell["ignore_tuning_extra_pct"] is not None:
        ign_ti = float(cell["ignore_tuning_extra_pct"])
    elif math.isfinite(hold_l) and hold_l > 1e-12:
        ign_ti = 100.0 * (wire_l - both_l) / hold_l
    else:
        ign_ti = float("nan")

    if "ignore_wiring_extra_pct" in cell and cell["ignore_wiring_extra_pct"] is not None:
        ign_wire = float(cell["ignore_wiring_extra_pct"])
    elif math.isfinite(hold_l) and hold_l > 1e-12:
        ign_wire = 100.0 * (ti_l - both_l) / hold_l
    else:
        ign_wire = float("nan")

    dom = str(cell["dominant_factor"]) if "dominant_factor" in cell else (fb if ign_ti > ign_wire else fa)
    c_steps = int(cell.get("correction_steps", 1))
    raw_ticks = cell.get("correction_ticks")
    if raw_ticks is None:
        c_ticks = tuple(range(c_steps))
    else:
        c_ticks = tuple(int(x) for x in raw_ticks)

    return AcceptanceCellMetrics(
        menu_name=str(cell["menu_name"]),
        correction_steps=c_steps,
        correction_ticks=c_ticks,
        n_actions=int(cell.get("n_actions", 0)),
        hold_loss=hold_l,
        both_known_loss=both_l,
        wiring_only_loss=wire_l,
        tuning_only_loss=ti_l,
        ignore_tuning_extra_pct=ign_ti,
        ignore_wiring_extra_pct=ign_wire,
        mean_max_viol=_f("mean_max_viol", 0.0),
        selected_max_viol=_f("selected_max_viol", 0.0),
        infeasible_rate=_f("infeasible_rate", 0.0),
        mean_travel=_f("mean_travel", 0.0),
        wiring_only_travel=_f("wiring_only_travel", _f("mean_travel", 0.0)),
        tuning_only_travel=_f("tuning_only_travel", _f("mean_travel", 0.0)),
        hold_travel=_f("hold_travel", 0.0),
        dominant_factor=dom,
        first_tick_parity_ok=bool(cell.get("first_tick_parity_ok", True)),
        cv_known_all_ok=bool(cell.get("cv_known_all_ok", True)),
        factor_a_name=fa,
        factor_b_name=fb,
    )


def evaluate_acceptance_stability(
    cells: Sequence[Union[AcceptanceCellMetrics, Mapping[str, Any]]],
    *,
    max_loss_delta_over_hold: Optional[float] = 1.0,
    max_viol_delta: float = 0.25,
    max_selected_viol: float = 1e-3,
    max_infeasible_delta: float = 0.20,
    max_travel_delta: Optional[float] = 4.0,
    require_multi_regime: bool = True,
) -> dict[str, Any]:
    """Automatic ranking- and metric-stability gate enforcing Issue #558's acceptance rule.

    Checks:
      1. Whether `dominant_factor` flips across action menus OR across correction-opportunity
         regimes (`correction_steps`).
      2. Whether absolute loss, constraint violation, infeasible rate, and realized actuator
         travel remain finite, parity-valid, and bounded across evaluated cells.

    Whenever `not ranking_stable` (or metrics are unbounded / non-finite / single-cell when
    `require_multi_regime=True`), returns:
      - `status = "diagnostic_only"`
      - `allow_training_mix_change = False`
    """
    parsed = [_coerce_cell(c) for c in cells]
    if not parsed:
        raise ValueError("evaluate_acceptance_stability requires at least one cell")

    menus = list(dict.fromkeys(c.menu_name for c in parsed))
    csteps = sorted({c.correction_steps for c in parsed})
    doms = sorted({c.dominant_factor for c in parsed})

    ranking_flips: list[dict[str, Any]] = []
    for i in range(len(parsed)):
        ca = parsed[i]
        for j in range(i + 1, len(parsed)):
            cb = parsed[j]
            if ca.dominant_factor == cb.dominant_factor:
                continue
            same_menu = ca.menu_name == cb.menu_name
            same_corr = ca.correction_steps == cb.correction_steps
            if same_corr and not same_menu:
                axis = "menu"
            elif same_menu and not same_corr:
                axis = "correction_steps"
            else:
                axis = "menu_and_correction_steps"
            ranking_flips.append(
                {
                    "axis": axis,
                    "from_menu": ca.menu_name,
                    "from_n_actions": ca.n_actions,
                    "from_correction_steps": ca.correction_steps,
                    "from_dominant_factor": ca.dominant_factor,
                    "from_ignore_tuning_extra_pct": _json_num(ca.ignore_tuning_extra_pct),
                    "from_ignore_wiring_extra_pct": _json_num(ca.ignore_wiring_extra_pct),
                    "to_menu": cb.menu_name,
                    "to_n_actions": cb.n_actions,
                    "to_correction_steps": cb.correction_steps,
                    "to_dominant_factor": cb.dominant_factor,
                    "to_ignore_tuning_extra_pct": _json_num(cb.ignore_tuning_extra_pct),
                    "to_ignore_wiring_extra_pct": _json_num(cb.ignore_wiring_extra_pct),
                }
            )

    menu_flips = [f for f in ranking_flips if f["axis"] == "menu"]
    correction_flips = [f for f in ranking_flips if f["axis"] == "correction_steps"]
    ranking_stable = len(ranking_flips) == 0

    # Check finiteness & invariant health across all cells
    checked_fields = (
        "hold_loss",
        "both_known_loss",
        "wiring_only_loss",
        "tuning_only_loss",
        "ignore_tuning_extra_pct",
        "ignore_wiring_extra_pct",
        "mean_max_viol",
        "selected_max_viol",
        "infeasible_rate",
        "mean_travel",
    )
    all_finite = all(math.isfinite(float(getattr(c, f))) for c in parsed for f in checked_fields)
    parity_all_ok = all(c.first_tick_parity_ok and c.cv_known_all_ok for c in parsed)

    def _span(vals: Sequence[float]) -> float:
        if not vals or not all(math.isfinite(v) for v in vals):
            return float("nan")
        return float(max(vals) - min(vals))

    both_vals = [c.both_known_loss for c in parsed]
    wire_vals = [c.wiring_only_loss for c in parsed]
    ti_vals = [c.tuning_only_loss for c in parsed]
    hold_vals = [c.hold_loss for c in parsed]
    viol_vals = [c.mean_max_viol for c in parsed]
    sel_viol_vals = [c.selected_max_viol for c in parsed]
    infeas_vals = [c.infeasible_rate for c in parsed]
    trav_vals = [c.mean_travel for c in parsed]

    both_span = _span(both_vals)
    wire_span = _span(wire_vals)
    ti_span = _span(ti_vals)
    viol_span = _span(viol_vals)
    sel_viol_max = max(sel_viol_vals) if all(math.isfinite(v) for v in sel_viol_vals) else float("nan")
    infeas_span = _span(infeas_vals)
    trav_span = _span(trav_vals)

    mean_hold = (
        sum(hold_vals) / float(len(hold_vals))
        if all(math.isfinite(v) for v in hold_vals) and hold_vals
        else float("nan")
    )
    both_delta_over_hold = (
        both_span / mean_hold
        if (math.isfinite(both_span) and math.isfinite(mean_hold) and mean_hold > 1e-12)
        else (0.0 if (math.isfinite(both_span) and both_span == 0.0) else float("nan"))
    )
    min_trav = min(trav_vals) if all(math.isfinite(v) for v in trav_vals) else float("nan")
    trav_rel_span = (
        trav_span / max(min_trav, 1e-6)
        if (math.isfinite(trav_span) and math.isfinite(min_trav))
        else float("nan")
    )

    bound_violations: list[str] = []
    if not all_finite:
        bound_violations.append("non_finite_metrics")
    if not parity_all_ok:
        bound_violations.append("first_tick_parity_or_obs_health_failed")
    if any(math.isfinite(v) and v < -1e-9 for v in (*viol_vals, *sel_viol_vals, *infeas_vals, *trav_vals)):
        bound_violations.append("negative_nonnegative_metric")
    if any(math.isfinite(v) and v > 1.0 + 1e-9 for v in infeas_vals):
        bound_violations.append("infeasible_rate_above_one")
    if (
        max_loss_delta_over_hold is not None
        and math.isfinite(both_delta_over_hold)
        and both_delta_over_hold > float(max_loss_delta_over_hold)
    ):
        bound_violations.append(
            f"both_known_loss_delta_over_hold={both_delta_over_hold:.4f}>{float(max_loss_delta_over_hold):.4f}"
        )
    if math.isfinite(viol_span) and viol_span > float(max_viol_delta):
        bound_violations.append(f"mean_max_viol_span={viol_span:.4f}>{float(max_viol_delta):.4f}")
    if math.isfinite(sel_viol_max) and sel_viol_max > float(max_selected_viol):
        bound_violations.append(f"selected_max_viol_max={sel_viol_max:.5f}>{float(max_selected_viol):.5f}")
    if math.isfinite(infeas_span) and infeas_span > float(max_infeasible_delta):
        bound_violations.append(f"infeasible_rate_span={infeas_span:.4f}>{float(max_infeasible_delta):.4f}")
    if (
        max_travel_delta is not None
        and math.isfinite(trav_span)
        and trav_span > float(max_travel_delta)
    ):
        bound_violations.append(f"mean_travel_span={trav_span:.4f}>{float(max_travel_delta):.4f}")

    metrics_bounded = len(bound_violations) == 0
    sufficient_cells = (not require_multi_regime) or (len(parsed) >= 2)

    reasons: list[str] = []
    if not sufficient_cells:
        reasons.append("insufficient_cells: at least 2 (menu, correction_steps) cells are required to certify stability")
    if not ranking_stable:
        reasons.append(
            f"dominant_factor_flipped: observed {doms} with {len(ranking_flips)} inversion pair(s) "
            f"(menu_flips={len(menu_flips)}, correction_flips={len(correction_flips)})"
        )
    if not metrics_bounded:
        reasons.append(f"metric_bounds_exceeded: {bound_violations}")

    is_stable = bool(ranking_stable and metrics_bounded and sufficient_cells)
    status: Literal["stable", "diagnostic_only"] = "stable" if is_stable else "diagnostic_only"

    return {
        "schema": "hflash-wiring-acceptance-stability/1.0",
        "n_cells": len(parsed),
        "menus": menus,
        "correction_steps": csteps,
        "dominant_factors_observed": doms,
        "ranking_stable": bool(ranking_stable),
        "ranking_flips": ranking_flips,
        "menu_flips": menu_flips,
        "correction_flips": correction_flips,
        "metrics_bounded": bool(metrics_bounded),
        "bound_violations": bound_violations,
        "metric_deltas": {
            "both_known_loss_span": _json_num(both_span),
            "both_known_loss_delta_over_hold": _json_num(both_delta_over_hold),
            "wiring_only_loss_span": _json_num(wire_span),
            "tuning_only_loss_span": _json_num(ti_span),
            "mean_max_viol_span": _json_num(viol_span),
            "selected_max_viol_max": _json_num(sel_viol_max),
            "infeasible_rate_span": _json_num(infeas_span),
            "mean_travel_span": _json_num(trav_span),
            "mean_travel_rel_span": _json_num(trav_rel_span),
            "all_finite": bool(all_finite),
            "parity_all_ok": bool(parity_all_ok),
        },
        "status": status,
        "allow_training_mix_change": bool(is_stable),
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Internal vectorized CompiledWiring mixed direct/PI simulation primitives
# ---------------------------------------------------------------------------
def _select_sim_state(st: SimState, idx: torch.Tensor) -> SimState:
    """Gather / replicate a `SimState` (including `wiring_state`) along batch axis 0."""
    return st.select_units(idx)


def _compute_obs_affine_maps(
    src: ProcessBatch,
    units: Literal["normalized", "physical"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute internal-coordinate affine maps `(cv_off, cv_sc, mv_off, mv_sc)` relating
    `obs["cv_value"] = cv_off + state.yt * cv_sc` and `obs["mv_pos"] = mv_off + state.u * mv_sc`."""
    b_n, ncv, nmv = int(src.n), int(src.ncv), int(src.nmv)
    if units == "physical":
        pm = src.meta.get("phys_map")
        if isinstance(pm, Mapping) and all(
            k in pm and isinstance(pm[k], torch.Tensor)
            for k in ("cv_offset", "cv_scale", "mv_offset", "mv_scale")
        ):
            return (
                pm["cv_offset"].detach().cpu().to(torch.float64),
                pm["cv_scale"].detach().cpu().to(torch.float64),
                pm["mv_offset"].detach().cpu().to(torch.float64),
                pm["mv_scale"].detach().cpu().to(torch.float64),
            )
        return (
            torch.zeros((b_n, ncv), dtype=torch.float64),
            torch.ones((b_n, ncv), dtype=torch.float64),
            torch.zeros((b_n, nmv), dtype=torch.float64),
            torch.ones((b_n, nmv), dtype=torch.float64),
        )

    s0 = reset(src, calm=True)
    t0 = src.task(src.seg_at(0), 0)
    safe_scale = t0["scale"].detach().cpu().to(torch.float64).clamp_min(1e-12)
    tgt0 = s0.target.detach().cpu().to(torch.float64)
    cv_sc = 1.0 / safe_scale
    cv_off = -tgt0 * cv_sc

    u_lo = t0["ulo"]
    u_hi = t0["uhi"]
    if src.cap is not None:
        cap_on = src.cap.active_at(0)
        nar = cap_on & src.cap.narrow_lim[:, None]
        u_lo, u_hi, _ = command_bounds(u_lo, u_hi, src.cap, nar, nar)
    ulo_d = u_lo.detach().cpu().to(torch.float64)
    uhi_d = u_hi.detach().cpu().to(torch.float64)
    slew_d = src.c["slew"].detach().cpu().to(torch.float64)
    width = (uhi_d - ulo_d).clamp_min(0.0)
    floor = (slew_d / 64.0).clamp_min(1e-9)
    span = torch.where(width >= floor, width, floor)
    radius = width / span
    mv_sc = 2.0 / span
    mv_off = -2.0 * ulo_d / span - radius
    return cv_off, cv_sc, mv_off, mv_sc


def _compile_acceptance_wirings(
    src: ProcessBatch,
    *,
    m_base: torch.Tensor,
    yi_base: torch.Tensor,
    wiring_masks: torch.Tensor,
    ti_mults: torch.Tensor,
    kp: torch.Tensor,
    ti_base: torch.Tensor,
    units: Literal["normalized", "physical"],
) -> tuple[ProcessBatch, ProcessBatch]:
    """Compile real `CompiledWiring` templates via `compile_wiring_recipe()` using per-unit physical
    port names (`mv_name`/`inner_pv_name`) for:
      1. `b_k0_direct` (`n = B`): all controlled channels in `direct_actuator` mode for the
         first-tick-parity move at `k = 0`,
      2. `b_reg_er` (`n = B * N_a * N_b`, ordered `(ep, a_i, b_i)`): every `(wiring, Ti)`
         combination compiled with exact inner-PI `kp_norm = kp_obs * (cv_sc / mv_sc)`,
         `ti = ti_base * ti_mult`, `write_offset`, and `write_scale`.
    """
    b_n = int(src.n)
    n_a = int(wiring_masks.shape[0])
    n_b = int(ti_mults.shape[0])
    n_m = int(wiring_masks.shape[1])
    n_reg = n_a * n_b

    cv_off, cv_sc, mv_off, mv_sc = _compute_obs_affine_maps(src, units)
    m_cpu = m_base.detach().cpu().tolist()
    yi_cpu = yi_base.detach().cpu().tolist()
    w_cpu = wiring_masks.detach().cpu().bool().tolist()
    kp_cpu = kp.detach().cpu().to(torch.float64).tolist()
    ti_cpu = ti_base.detach().cpu().to(torch.float64).tolist()
    tim_cpu = ti_mults.detach().cpu().to(torch.float64).tolist()

    specs_u = [src.public_spec(episode=u_i, units=units) for u_i in range(b_n)]
    caps_u = [inspect_plant_port_capabilities(src, episode=u_i) for u_i in range(b_n)]

    # Pre-resolve per-episode physical port names, internal indices, and scaling factors once
    ep_port_meta: list[list[dict[str, Any]]] = []
    for u_i in range(b_n):
        sp_u = specs_u[u_i]
        uniq_mv_names = len(set(sp_u.mv_names)) == len(sp_u.mv_names)
        uniq_row_names = len(set(sp_u.row_names)) == len(sp_u.row_names)
        ports_u: list[dict[str, Any]] = []
        for pos in range(n_m):
            pub_m = int(m_cpu[u_i][pos])
            pub_r = int(yi_cpu[u_i][pos])
            j_int = int(sp_u.mv_perm[pub_m]) if sp_u.mv_perm is not None else pub_m
            r_int = int(sp_u.row_perm[pub_r]) if sp_u.row_perm is not None else pub_r
            mv_nm = str(sp_u.mv_names[pub_m])
            pv_nm = str(sp_u.row_names[pub_r])
            cap = caps_u[u_i][j_int]
            ports_u.append(
                {
                    "j_int": j_int,
                    "r_int": r_int,
                    "mv_name": mv_nm if uniq_mv_names else None,
                    "pv_name": pv_nm if uniq_row_names else None,
                    "mv_tag_base": mv_nm,
                    "dev_id": str(cap.physical_device_id),
                    "unit": str(cap.unit),
                    "mv_off": float(mv_off[u_i, j_int].item()),
                    "mv_sc": max(float(mv_sc[u_i, j_int].item()), 1e-12),
                    "cv_off": float(cv_off[u_i, r_int].item()),
                    "cv_sc": max(float(cv_sc[u_i, r_int].item()), 1e-12),
                }
            )
        ep_port_meta.append(ports_u)

    # 1. Direct-actuator compiled batch for k=0 first-tick parity
    direct_per_unit: list[list[ChannelWiringSpec]] = []
    for u_i in range(b_n):
        ch_u: list[ChannelWiringSpec] = []
        for pm in ep_port_meta[u_i]:
            ch_u.append(
                ChannelWiringSpec(
                    mv_idx=pm["j_int"],
                    mv_name=pm["mv_name"],
                    physical_device_id=pm["dev_id"],
                    write_tag=f"{pm['mv_tag_base']}_cmd",
                    write_unit=pm["unit"],
                    role="direct_actuator",
                    readback_source="actuator_pos",
                    fallback_on_remote_loss="field_local_manual",
                    write_offset=pm["mv_off"],
                    write_scale=pm["mv_sc"],
                )
            )
        direct_per_unit.append(ch_u)
    b_k0_direct = compile_wiring_recipe(src, direct_per_unit)

    # 2. All (N_a x N_b) mixed direct / outer_pi_sp regimes compiled through compile_wiring_recipe()
    wired_regimes: list[ProcessBatch] = []
    for a_i in range(n_a):
        for b_i in range(n_b):
            reg_per_unit: list[list[ChannelWiringSpec]] = []
            for u_i in range(b_n):
                ch_u = []
                for pos, pm in enumerate(ep_port_meta[u_i]):
                    is_pi = bool(w_cpu[a_i][pos])
                    if is_pi:
                        kp_norm = float(kp_cpu[pos]) * (pm["cv_sc"] / pm["mv_sc"])
                        ti_sec = float(ti_cpu[pos]) * float(tim_cpu[b_i])
                        ch_u.append(
                            ChannelWiringSpec(
                                mv_idx=pm["j_int"],
                                mv_name=pm["mv_name"],
                                physical_device_id=pm["dev_id"],
                                write_tag=f"{pm['mv_tag_base']}_sp",
                                write_unit=pm["unit"],
                                role="outer_pi_sp",
                                inner_pv_idx=pm["r_int"],
                                inner_pv_name=pm["pv_name"],
                                kp=kp_norm,
                                ti=ti_sec,
                                anti_windup=True,
                                readback_source="sp_readback",
                                fallback_on_remote_loss="inner_auto",
                                write_offset=pm["cv_off"],
                                write_scale=pm["cv_sc"],
                            )
                        )
                    else:
                        ch_u.append(
                            ChannelWiringSpec(
                                mv_idx=pm["j_int"],
                                mv_name=pm["mv_name"],
                                physical_device_id=pm["dev_id"],
                                write_tag=f"{pm['mv_tag_base']}_cmd",
                                write_unit=pm["unit"],
                                role="direct_actuator",
                                readback_source="actuator_pos",
                                fallback_on_remote_loss="field_local_manual",
                                write_offset=pm["mv_off"],
                                write_scale=pm["mv_sc"],
                            )
                        )
                reg_per_unit.append(ch_u)
            wired_regimes.append(compile_wiring_recipe(src, reg_per_unit))

    b_all_reg = concat_wired_batches(wired_regimes)
    perm_er = torch.tensor(
        [r * b_n + e for e in range(b_n) for r in range(n_reg)],
        dtype=torch.long,
        device=b_all_reg.device,
    )
    b_reg_er = b_all_reg.select_units(perm_er)
    return b_k0_direct, b_reg_er


@torch.no_grad()
def _transition_k0_to_wired_regime(
    b_sub: ProcessBatch,
    s_after_k0: SimState,
    *,
    u0_norm: torch.Tensor,
    yt0_norm: torch.Tensor,
    cmd_k1_pub: torch.Tensor,
) -> SimState:
    """Hand off post-`k=0` state from the direct-actuator parity step into `b_sub`'s compiled
    mixed `outer_pi_sp` / `direct_actuator` `WiringSimState`, carrying the anti-windup-guarded
    `k=0` integral increment bumplessly into `step_wired()` for `k = 1..horizon-1`."""
    w_raw = b_sub.wiring_spec
    assert w_raw is not None
    dev = s_after_k0.u.device
    dt = s_after_k0.u.dtype
    w = w_raw.to(dev, dt)

    ws_next = init_wiring_state(b_sub, s_after_k0)
    cmd_int = (
        unpermute_action(cmd_k1_pub, b_sub.mv_perm)
        if b_sub.mv_perm is not None
        else cmd_k1_pub
    ).to(device=dev, dtype=dt)

    mvm_b = b_sub.c["mvm"].to(device=dev) > 0
    is_outer = (w.role_id == ROLE_OUTER_PI_SP) & mvm_b
    sp_norm_full = (cmd_int - w.write_offset) / w.write_scale.clamp_min(1e-12)
    pv_idx_safe = w.inner_pv_idx.clamp(0, max(int(b_sub.ncv) - 1, 0))
    pv0_n = torch.gather(yt0_norm.to(device=dev, dtype=dt), 1, pv_idx_safe)
    err0_n = sp_norm_full - pv0_n
    u0_d = u0_norm.to(device=dev, dtype=dt)
    u1_d = s_after_k0.u.to(device=dev, dtype=dt)
    raw0_n = u0_d + w.kp * err0_n
    aw_ok = ((raw0_n - u1_d) * err0_n) <= 1e-5
    dt_s = b_sub.c["dt"].to(device=dev, dtype=dt)[:, None]
    di0_n = torch.where(
        aw_ok,
        (w.kp / w.ti.clamp_min(1e-9)) * err0_n * dt_s,
        torch.zeros_like(u0_d),
    )
    t0 = b_sub.task(b_sub.seg_at(0), 0)
    u_lo0 = t0["ulo"].to(device=dev, dtype=dt).clamp(0.0, 1.0)
    u_hi0 = t0["uhi"].to(device=dev, dtype=dt).clamp(0.0, 1.0)
    int_k1 = torch.where(w.anti_windup, (u0_d + di0_n).clamp(u_lo0, u_hi0), u0_d + di0_n)
    ws_next.integrator = torch.where(is_outer, int_k1, ws_next.integrator)
    if s_after_k0.wiring_state is not None:
        ws_next.clock_tick = s_after_k0.wiring_state.clock_tick.clone()
        ws_next.clock_s = s_after_k0.wiring_state.clock_s.clone()
    return s_after_k0.replace(wiring_state=ws_next)


def _normalize_correction_schedule(
    spec: Union[int, Sequence[int]],
    horizon: int,
    *,
    second_correction_tick: int = 4,
) -> tuple[int, ...]:
    """Convert an integer correction count or explicit tick sequence into sorted unique ticks starting at 0."""
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {h}")
    if isinstance(spec, int) and not isinstance(spec, bool):
        c = int(spec)
        if c < 1:
            raise ValueError(f"correction_steps must be >= 1, got {c}")
        if c == 1:
            return (0,)
        if c == 2:
            k_mid = int(second_correction_tick)
            if not (1 <= k_mid < h):
                k_mid = max(1, h // 2)
            if k_mid >= h:
                raise ValueError(f"Cannot place 2 correction steps inside horizon={h}")
            return (0, k_mid)
        if c > h:
            raise ValueError(f"correction_steps={c} exceeds horizon={h}")
        ticks = [0]
        for i in range(1, c):
            tk = int(round(i * h / float(c)))
            tk = max(ticks[-1] + 1, min(h - (c - i), tk))
            ticks.append(tk)
        return tuple(ticks)
    raw = tuple(sorted({int(x) for x in spec}))
    if not raw or raw[0] != 0:
        raise ValueError(f"Explicit correction_ticks must start at 0, got {raw}")
    if raw[-1] >= h:
        raise ValueError(f"Explicit correction_ticks {raw} must be strictly less than horizon={h}")
    return raw


def _resolve_port_indices(
    batch: ProcessBatch,
    *,
    units: Literal["normalized", "physical"],
    expected_nmv: int,
    mv_names: Optional[Sequence[str]],
    inner_pv_names: Optional[Sequence[str]],
    track_pv_names: Optional[Sequence[str]],
    limit_pv_names: Optional[Sequence[str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve per-episode `(m_idx, y_inner_idx, y_track_idx, y_limit_idx)` index tensors."""
    dev = batch.device
    specs = [batch.public_spec(episode=i, units=units) for i in range(batch.n)]

    m_rows: list[list[int]] = []
    yi_rows: list[list[int]] = []
    yt_rows: list[list[int]] = []
    yl_rows: list[list[int]] = []

    for i, sp in enumerate(specs):
        if mv_names is not None:
            m_i = [sp.mv_names.index(n) for n in mv_names]
        elif expected_nmv == batch.nmv:
            m_i = list(range(batch.nmv))
        else:
            active_mv = (batch.c["mvm"][i] > 0.5).nonzero().flatten().tolist()
            if len(active_mv) >= expected_nmv:
                m_i = active_mv[:expected_nmv]
            else:
                rest_mv = [j for j in range(batch.nmv) if j not in active_mv]
                m_i = (active_mv + rest_mv)[:expected_nmv]

        if inner_pv_names is not None:
            yi_i = [sp.row_names.index(n) for n in inner_pv_names]
        else:
            # Prefer paired CV rows from `link`; fill remaining with active tracked/zone/all rows
            link_i = batch.c["link"][i]
            active_cv = ((batch.c["trk"][i] + batch.c["zon"][i]) > 0.5).nonzero().flatten().tolist()
            all_cv = list(range(batch.ncv))
            cand_cv = active_cv + [r for r in all_cv if r not in active_cv]
            used: set[int] = set()
            yi_i = []
            for mv_col in m_i:
                hits = (link_i[:, mv_col] > 0.5).nonzero().flatten().tolist()
                chosen = next((r for r in hits if r in active_cv and r not in used), None)
                if chosen is None:
                    chosen = next((r for r in cand_cv if r not in used), cand_cv[0])
                yi_i.append(int(chosen))
                used.add(int(chosen))

        if track_pv_names is not None:
            yt_i = [sp.row_names.index(n) for n in track_pv_names]
        else:
            yt_i = list(yi_i)

        if limit_pv_names is not None:
            yl_i = [sp.row_names.index(n) for n in limit_pv_names]
        else:
            yl_i = list(yi_i)

        if len(yi_i) != len(m_i):
            raise ValueError(
                f"Episode {i}: inner_pv count ({len(yi_i)}) must match mv count ({len(m_i)})"
            )
        m_rows.append(m_i)
        yi_rows.append(yi_i)
        yt_rows.append(yt_i)
        yl_rows.append(yl_i)

    return (
        torch.tensor(m_rows, dtype=torch.long, device=dev),
        torch.tensor(yi_rows, dtype=torch.long, device=dev),
        torch.tensor(yt_rows, dtype=torch.long, device=dev),
        torch.tensor(yl_rows, dtype=torch.long, device=dev),
    )


def _resolve_pv_limits(
    batch: ProcessBatch,
    y_idx: torch.Tensor,
    *,
    units: Literal["normalized", "physical"],
    obs_version: Literal["v1", "v2", "v3"],
    pv_lo: Optional[Union[Sequence[float], torch.Tensor]],
    pv_hi: Optional[Union[Sequence[float], torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve `(B, L)` lower/upper physical (or normalized) operating limits for `y_idx`."""
    dev = batch.device
    dt = batch.dtype
    b_n, n_l = int(y_idx.shape[0]), int(y_idx.shape[1])

    def _from_arg(arg: Union[Sequence[float], torch.Tensor], name: str) -> torch.Tensor:
        t_val = torch.as_tensor(arg, dtype=dt, device=dev)
        if t_val.ndim == 1:
            if int(t_val.shape[0]) != n_l:
                raise ValueError(f"{name} length {t_val.shape[0]} != limit_pv count {n_l}")
            return t_val[None, :].expand(b_n, n_l).clone()
        if t_val.ndim == 2 and tuple(t_val.shape) == (b_n, n_l):
            return t_val.clone()
        raise ValueError(f"{name} must have shape ({n_l},) or ({b_n}, {n_l}), got {tuple(t_val.shape)}")

    if pv_lo is not None and pv_hi is not None:
        return _from_arg(pv_lo, "pv_lo"), _from_arg(pv_hi, "pv_hi")

    st0 = reset(batch, calm=True)
    obs0 = observe(batch, st0, 0, units=units, obs_version=obs_version, unpaired=False)
    obs_lo = obs0["cv_lo"].gather(1, y_idx)
    obs_hi = obs0["cv_hi"].gather(1, y_idx)

    dec_lo = batch.meta.get("declared_cv_lo")
    dec_hi = batch.meta.get("declared_cv_hi")
    if (
        units == "physical"
        and isinstance(dec_lo, torch.Tensor)
        and isinstance(dec_hi, torch.Tensor)
        and dec_lo.shape[0] == b_n
    ):
        d_lo = dec_lo.to(device=dev, dtype=dt).gather(1, y_idx)
        d_hi = dec_hi.to(device=dev, dtype=dt).gather(1, y_idx)
        lo_auto = torch.where(torch.isfinite(d_lo), d_lo, obs_lo)
        hi_auto = torch.where(torch.isfinite(d_hi), d_hi, obs_hi)
    else:
        lo_auto = obs_lo
        hi_auto = obs_hi

    lo_out = _from_arg(pv_lo, "pv_lo") if pv_lo is not None else lo_auto
    hi_out = _from_arg(pv_hi, "pv_hi") if pv_hi is not None else hi_auto
    return lo_out, hi_out


def _check_nested_prefix_menus(menus: Mapping[str, torch.Tensor]) -> Optional[torch.Tensor]:
    """If every menu is an exact leading prefix of the largest menu, return that largest menu."""
    if not menus:
        return None
    largest = max(menus.values(), key=lambda g: int(g.shape[0]))
    for g in menus.values():
        n = int(g.shape[0])
        if g.shape[1] != largest.shape[1]:
            raise ValueError(f"Action menu width mismatch: got {g.shape[1]} vs {largest.shape[1]}")
        if not torch.equal(largest[:n], g):
            return None
    return largest


@torch.no_grad()
def _rollout_stage1_batch(
    src: ProcessBatch,
    grid: torch.Tensor,
    *,
    b_k0_direct: ProcessBatch,
    b_reg_er: ProcessBatch,
    m_base: torch.Tensor,
    yi_base: torch.Tensor,
    yt_base: torch.Tensor,
    yl_base: torch.Tensor,
    lo_base: torch.Tensor,
    hi_base: torch.Tensor,
    lo_inner_base: torch.Tensor,
    hi_inner_base: torch.Tensor,
    wiring_masks: torch.Tensor,
    ti_mults: torch.Tensor,
    kp: torch.Tensor,
    ti_base: torch.Tensor,
    target_offsets: torch.Tensor,
    horizon: int,
    units: Literal["normalized", "physical"],
    obs_version: Literal["v1", "v2", "v3"],
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    chunk_size: int,
    verify_first_tick_parity: bool,
    verify_obs_health: bool,
    strict_invariants: bool,
) -> dict[str, Any]:
    """Run exact Stage-1 (`correction_steps=1`) vectorized simulation over `grid` strictly through
    compiled `CompiledWiring` + `step()` (`batch.wiring_spec is not None` on 100% of calls)."""
    dev = src.device
    dt = src.dtype
    b_n = int(src.n)
    n_a = int(wiring_masks.shape[0])
    n_b = int(ti_mults.shape[0])
    n_reg = n_a * n_b
    n_ord = int(target_offsets.shape[0])

    kp_t = kp.to(device=dev, dtype=dt)
    w_masks = wiring_masks.to(device=dev, dtype=torch.bool)
    ord_t = target_offsets.to(device=dev, dtype=dt)
    grid_t = grid.to(device=dev, dtype=dt)

    # Cache `select_units` slices by chunk length so full chunks share compiled wired sub-batches
    batch_cache: dict[
        int,
        tuple[
            ProcessBatch,
            ProcessBatch,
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
        ],
    ] = {}

    costs: list[torch.Tensor] = []
    oks: list[torch.Tensor] = []
    max_viols: list[torch.Tensor] = []
    travels: list[torch.Tensor] = []
    parity_ok = True
    obs_ok = True

    for g in grid_t.split(max(1, int(chunk_size))):
        d = int(g.shape[0])
        if d not in batch_cache:
            ids = torch.arange(b_n, device=dev, dtype=torch.long).repeat_interleave(n_reg * d)
            idx_er = torch.arange(b_n * n_reg, device=dev, dtype=torch.long).repeat_interleave(d)
            b_k0 = b_k0_direct.select_units(ids)
            b_sub = b_reg_er.select_units(idx_er)
            m = m_base[ids]
            yi = yi_base[ids]
            yt = yt_base[ids]
            yl = yl_base[ids]
            lo_l = lo_base[ids]
            hi_l = hi_base[ids]
            lo_in = lo_inner_base[ids]
            hi_in = hi_inner_base[ids]
            on = w_masks.repeat_interleave(n_b * d, dim=0).repeat(b_n, 1)
            cmd_mask = torch.zeros(b_sub.n, b_sub.nmv, dtype=torch.bool, device=dev).scatter(1, m, True)
            batch_cache[d] = (b_k0, b_sub, m, yi, yt, yl, lo_l, hi_l, lo_in, hi_in, on, cmd_mask)
        b_k0, b_sub, m, yi, yt, yl, lo_l, hi_l, lo_in, hi_in, on, cmd_mask = batch_cache[d]

        s = reset(b_k0, calm=True)
        u0_norm = s.u.clone()
        yt0_norm = s.yt.clone()
        o = observe(b_k0, s, 0, units=units, obs_version=obs_version, unpaired=False)
        x_in = o["cv_value"].gather(1, yi)
        x_tr = o["cv_value"].gather(1, yt)
        acc = o["mv_pos"].gather(1, m)
        tol_tr = o["cv_tol"].gather(1, yt)
        tol_l = o["cv_tol"].gather(1, yl)
        sl = o["mv_slew"].gather(1, m)
        mv_hi = o["mv_hi"].gather(1, m)
        mv_lo = o["mv_lo"].gather(1, m)
        cv_hi_in = o["cv_hi"].gather(1, yi)
        cv_lo_in = o["cv_lo"].gather(1, yi)

        ref = x_tr[:, None, :] + tol_tr[:, None, :] * ord_t[None, :, :]
        j = g.repeat(b_n * n_reg, 1)

        up = torch.minimum(
            torch.minimum(mv_hi - acc, sl),
            kp_t[None, :] * (torch.minimum(hi_in, cv_hi_in) - x_in),
        ).clamp_min(0.0)
        down = torch.maximum(
            torch.maximum(mv_lo - acc, -sl),
            kp_t[None, :] * (torch.maximum(lo_in, cv_lo_in) - x_in),
        ).clamp_max(0.0)
        du = j * torch.where(j >= 0.0, up, -down)
        hold = acc + du
        sp = x_in + du / kp_t[None, :]

        hold_full = torch.zeros(b_sub.n, b_sub.nmv, dtype=dt, device=dev).scatter(1, m, hold)
        cmd_k1_full = torch.zeros(b_sub.n, b_sub.nmv, dtype=dt, device=dev).scatter(
            1, m, torch.where(on, sp, hold)
        )

        ok = torch.ones(b_sub.n, dtype=torch.bool, device=dev)
        cost = torch.zeros(b_sub.n, n_ord, dtype=torch.float64, device=dev)
        max_v = torch.zeros(b_sub.n, dtype=torch.float64, device=dev)
        trav = torch.zeros(b_sub.n, dtype=torch.float64, device=dev)

        for k in range(int(horizon)):
            u_prev = o["mv_pos"].gather(1, m)
            if k == 0:
                s, res = step(
                    b_k0,
                    s,
                    hold_full,
                    0,
                    calm=True,
                    guard_mode=guard_mode,
                    command_mode="absolute",
                    command_mask=cmd_mask,
                )
                o = observe(b_k0, s, 1, units=units, obs_version=obs_version, unpaired=False)
                if int(horizon) > 1:
                    s = _transition_k0_to_wired_regime(
                        b_sub,
                        s,
                        u0_norm=u0_norm,
                        yt0_norm=yt0_norm,
                        cmd_k1_pub=cmd_k1_full,
                    )
            else:
                s, res = step(
                    b_sub,
                    s,
                    cmd_k1_full if k == 1 else None,
                    k,
                    calm=True,
                    guard_mode=guard_mode,
                    command_mode="absolute",
                    command_mask=cmd_mask if k == 1 else None,
                )
                o = observe(b_sub, s, k + 1, units=units, obs_version=obs_version, unpaired=False)

            x_tr_next = o["cv_value"].gather(1, yt)
            x_lim_next = o["cv_value"].gather(1, yl)
            u_next = o["mv_pos"].gather(1, m)

            if k == 0 and verify_first_tick_parity:
                q = torch.cat((x_lim_next, u_next), dim=1).view(b_n, n_reg, d, -1)
                step_parity = bool((q == q[:, :1]).all().item())
                parity_ok = parity_ok and step_parity
                if strict_invariants and not step_parity:
                    raise AssertionError("First-tick parity invariant violated across factor grid at k=0")

            if verify_obs_health:
                cv_k = o["cv_known"].gather(1, yl)
                cv_a = o["cv_age"].gather(1, yl)
                step_health = bool(((cv_k > 0.0) & (cv_a == 0.0)).all().item())
                obs_ok = obs_ok and step_health
                if strict_invariants and not step_health:
                    raise AssertionError(f"Observation health invariant violated at tick k={k + 1}")

            trav = trav + ((u_next - u_prev).abs() / sl.clamp_min(1e-12)).mean(dim=-1).to(torch.float64)
            viol_k = (
                (lo_l - x_lim_next).clamp_min(0.0) + (x_lim_next - hi_l).clamp_min(0.0)
            ) / tol_l.clamp_min(1e-12)
            max_v = torch.maximum(max_v, viol_k.amax(dim=-1).to(torch.float64))
            ok = ok & ~(
                res.fail
                | res.trip
                | ((x_lim_next < lo_l - 1e-5) | (x_lim_next > hi_l + 1e-5)).any(dim=-1)
            )
            cost = cost + (
                (x_tr_next.to(torch.float64)[:, None, :] - ref.to(torch.float64))
                / tol_tr.to(torch.float64).clamp_min(1e-12)[:, None, :]
            ).square().mean(dim=-1) / float(horizon)

        costs.append(cost.masked_fill(~ok[:, None], float("inf")).view(b_n, n_a, n_b, d, n_ord))
        oks.append(ok.view(b_n, n_a, n_b, d))
        max_viols.append(max_v.view(b_n, n_a, n_b, d))
        travels.append(trav.view(b_n, n_a, n_b, d))

    return {
        "cost": torch.cat(costs, dim=3),          # (B, N_a, N_b, D, N_ord)
        "ok": torch.cat(oks, dim=3),              # (B, N_a, N_b, D)
        "max_viol": torch.cat(max_viols, dim=3),  # (B, N_a, N_b, D)
        "travel": torch.cat(travels, dim=3),      # (B, N_a, N_b, D)
        "first_tick_parity_ok": bool(parity_ok),
        "cv_known_all_ok": bool(obs_ok),
    }


@torch.no_grad()
def _rollout_multistage_batch(
    src: ProcessBatch,
    grid: torch.Tensor,
    stage1_res: dict[str, Any],
    *,
    b_k0_direct: ProcessBatch,
    b_reg_er: ProcessBatch,
    correction_ticks: tuple[int, ...],
    m_base: torch.Tensor,
    yi_base: torch.Tensor,
    yt_base: torch.Tensor,
    yl_base: torch.Tensor,
    lo_base: torch.Tensor,
    hi_base: torch.Tensor,
    lo_inner_base: torch.Tensor,
    hi_inner_base: torch.Tensor,
    wiring_masks: torch.Tensor,
    ti_mults: torch.Tensor,
    kp: torch.Tensor,
    ti_base: torch.Tensor,
    target_offsets: torch.Tensor,
    horizon: int,
    units: Literal["normalized", "physical"],
    obs_version: Literal["v1", "v2", "v3"],
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    target_batch_size: int,
    verify_obs_health: bool,
    strict_invariants: bool,
) -> dict[str, Any]:
    """Run exact multi-correction (`len(correction_ticks) >= 2`) closed-loop re-optimization strictly
    through compiled `CompiledWiring` + `step()` (`batch.wiring_spec is not None` on 100% of calls).

    At each correction tick `k_s` (`s >= 1`), takes the Stage-`s-1` winning trajectories for
    `both_known`, `wiring_only` (factor A known), and `tuning_only` (factor B known), deduplicates
    their prefix states `(ep, a, b, action_seq)`, advances each unique prefix once to `k_s`, and
    branches over the FULL action menu `grid` for `k = k_s..horizon-1`.

    Because `both_known` minimizes over the union `{seq_both, seq_a_only, seq_b_only} x grid` and
    the neutral zero move reproduces the prior stage bit-identically, every stage mathematically
    guarantees:
      - `both_known_loss(s) <= both_known_loss(s-1)`
      - `wiring_only_loss(s) <= wiring_only_loss(s-1)`
      - `tuning_only_loss(s) <= tuning_only_loss(s-1)`
      - `both_known_loss(s) <= min(wiring_only_loss(s), tuning_only_loss(s))`
    """
    dev = src.device
    dt = src.dtype
    b_n = int(src.n)
    n_a = int(wiring_masks.shape[0])
    n_b = int(ti_mults.shape[0])
    n_reg = n_a * n_b
    n_ord = int(target_offsets.shape[0])
    d_act = int(grid.shape[0])

    kp_t = kp.to(device=dev, dtype=dt)
    w_masks = wiring_masks.to(device=dev, dtype=torch.bool)
    ord_t = target_offsets.to(device=dev, dtype=dt)
    grid_t = grid.to(device=dev, dtype=dt)

    c1 = stage1_res["cost"]  # (B, N_a, N_b, D, N_ord)
    idx_both_1 = c1.argmin(dim=3)                # (B, N_a, N_b, N_ord)
    idx_a_1 = c1.mean(dim=2).argmin(dim=2)       # (B, N_a, N_ord)
    idx_b_1 = c1.mean(dim=1).argmin(dim=2)       # (B, N_b, N_ord)

    seq_both: dict[tuple[int, int, int, int], tuple[int, ...]] = {}
    seq_a: dict[tuple[int, int, int], tuple[int, ...]] = {}
    seq_b: dict[tuple[int, int, int], tuple[int, ...]] = {}
    for ep in range(b_n):
        for od in range(n_ord):
            for a_i in range(n_a):
                seq_a[(ep, a_i, od)] = (int(idx_a_1[ep, a_i, od].item()),)
            for b_i in range(n_b):
                seq_b[(ep, b_i, od)] = (int(idx_b_1[ep, b_i, od].item()),)
            for a_i in range(n_a):
                for b_i in range(n_b):
                    seq_both[(ep, a_i, b_i, od)] = (int(idx_both_1[ep, a_i, b_i, od].item()),)

    obs_ok = bool(stage1_res["cv_known_all_ok"])
    final_both_cost = torch.empty(b_n, n_a, n_b, n_ord, dtype=torch.float64)
    final_both_trav = torch.empty(b_n, n_a, n_b, n_ord, dtype=torch.float64)
    final_both_viol = torch.empty(b_n, n_a, n_b, n_ord, dtype=torch.float64)
    final_a_cost = torch.empty(b_n, n_a, n_ord, dtype=torch.float64)
    final_a_trav = torch.empty(b_n, n_a, n_ord, dtype=torch.float64)
    final_b_cost = torch.empty(b_n, n_b, n_ord, dtype=torch.float64)
    final_b_trav = torch.empty(b_n, n_b, n_ord, dtype=torch.float64)
    stage_ok_flat: Optional[torch.Tensor] = None
    stage_viol_flat: Optional[torch.Tensor] = None

    for stage_i in range(1, len(correction_ticks)):
        k_branch = int(correction_ticks[stage_i])
        prefix_ticks = correction_ticks[:stage_i]

        # Collect unique `(ep, a_i, b_i, seq)` prefixes required at `k_branch`
        uniq_map: dict[tuple[int, int, int, tuple[int, ...]], int] = {}
        for ep in range(b_n):
            for od in range(n_ord):
                for a_i in range(n_a):
                    sa = seq_a[(ep, a_i, od)]
                    for b_i in range(n_b):
                        for sq in (seq_both[(ep, a_i, b_i, od)], sa, seq_b[(ep, b_i, od)]):
                            key = (ep, a_i, b_i, sq)
                            if key not in uniq_map:
                                uniq_map[key] = len(uniq_map)

        keys = list(uniq_map.keys())
        nu = len(keys)
        ep_t = torch.tensor([k[0] for k in keys], dtype=torch.long, device=dev)
        a_t = torch.tensor([k[1] for k in keys], dtype=torch.long, device=dev)
        b_t = torch.tensor([k[2] for k in keys], dtype=torch.long, device=dev)
        er_t = ep_t * n_reg + a_t * n_b + b_t
        seq_t = torch.tensor([list(k[3]) for k in keys], dtype=torch.long, device=dev)  # (nu, stage_i)

        b_k0_pre = b_k0_direct.select_units(ep_t)
        b_pre = b_reg_er.select_units(er_t)
        m_pre = m_base[ep_t]
        yi_pre = yi_base[ep_t]
        yt_pre = yt_base[ep_t]
        yl_pre = yl_base[ep_t]
        lo_pre = lo_base[ep_t]
        hi_pre = hi_base[ep_t]
        lo_in_pre = lo_inner_base[ep_t]
        hi_in_pre = hi_inner_base[ep_t]
        on_pre = w_masks[a_t]
        cmd_mask_pre = torch.zeros(nu, b_pre.nmv, dtype=torch.bool, device=dev).scatter(1, m_pre, True)

        s_pre = reset(b_k0_pre, calm=True)
        u0_pre = s_pre.u.clone()
        yt0_pre = s_pre.yt.clone()
        o_pre = observe(b_k0_pre, s_pre, 0, units=units, obs_version=obs_version, unpaired=False)
        x_in0 = o_pre["cv_value"].gather(1, yi_pre)
        x_tr0 = o_pre["cv_value"].gather(1, yt_pre)
        acc_pre = o_pre["mv_pos"].gather(1, m_pre)
        tol_tr_pre = o_pre["cv_tol"].gather(1, yt_pre)
        tol_l_pre = o_pre["cv_tol"].gather(1, yl_pre)
        sl_pre = o_pre["mv_slew"].gather(1, m_pre)
        ref_pre = x_tr0[:, None, :] + tol_tr_pre[:, None, :] * ord_t[None, :, :]

        # Apply k=0 initial move
        j0 = grid_t[seq_t[:, 0]]
        up0 = torch.minimum(
            torch.minimum(o_pre["mv_hi"].gather(1, m_pre) - acc_pre, sl_pre),
            kp_t[None, :] * (torch.minimum(hi_in_pre, o_pre["cv_hi"].gather(1, yi_pre)) - x_in0),
        ).clamp_min(0.0)
        dn0 = torch.maximum(
            torch.maximum(o_pre["mv_lo"].gather(1, m_pre) - acc_pre, -sl_pre),
            kp_t[None, :] * (torch.maximum(lo_in_pre, o_pre["cv_lo"].gather(1, yi_pre)) - x_in0),
        ).clamp_max(0.0)
        du0 = j0 * torch.where(j0 >= 0.0, up0, -dn0)
        hold_pre = acc_pre + du0
        sp_pre = x_in0 + du0 / kp_t[None, :]

        hold_pre_full = torch.zeros(nu, b_pre.nmv, dtype=dt, device=dev).scatter(1, m_pre, hold_pre)
        cmd_k1_pre_full = torch.zeros(nu, b_pre.nmv, dtype=dt, device=dev).scatter(
            1, m_pre, torch.where(on_pre, sp_pre, hold_pre)
        )

        ok_pre = torch.ones(nu, dtype=torch.bool, device=dev)
        cost_pre = torch.zeros(nu, n_ord, dtype=torch.float64, device=dev)
        max_v_pre = torch.zeros(nu, dtype=torch.float64, device=dev)
        trav_pre = torch.zeros(nu, dtype=torch.float64, device=dev)
        tick_to_pos = {int(tk): idx for idx, tk in enumerate(prefix_ticks)}

        for k in range(k_branch):
            u_prev = o_pre["mv_pos"].gather(1, m_pre)
            if k == 0:
                s_pre, res = step(
                    b_k0_pre,
                    s_pre,
                    hold_pre_full,
                    0,
                    calm=True,
                    guard_mode=guard_mode,
                    command_mode="absolute",
                    command_mask=cmd_mask_pre,
                )
                o_pre = observe(b_k0_pre, s_pre, 1, units=units, obs_version=obs_version, unpaired=False)
                s_pre = _transition_k0_to_wired_regime(
                    b_pre,
                    s_pre,
                    u0_norm=u0_pre,
                    yt0_norm=yt0_pre,
                    cmd_k1_pub=cmd_k1_pre_full,
                )
            else:
                cmd_k: Optional[torch.Tensor] = None
                mask_k: Optional[torch.Tensor] = None
                if k in tick_to_pos:
                    jk = grid_t[seq_t[:, tick_to_pos[k]]]
                    u_cur = o_pre["mv_pos"].gather(1, m_pre)
                    mv_hi_k = o_pre["mv_hi"].gather(1, m_pre)
                    mv_lo_k = o_pre["mv_lo"].gather(1, m_pre)
                    cv_hi_k = o_pre["cv_hi"].gather(1, yi_pre)
                    cv_lo_k = o_pre["cv_lo"].gather(1, yi_pre)
                    upk = torch.minimum(
                        torch.minimum(mv_hi_k - u_cur, sl_pre),
                        kp_t[None, :] * (torch.minimum(hi_in_pre, cv_hi_k) - sp_pre),
                    ).clamp_min(0.0)
                    dnk = torch.maximum(
                        torch.maximum(mv_lo_k - u_cur, -sl_pre),
                        kp_t[None, :] * (torch.maximum(lo_in_pre, cv_lo_k) - sp_pre),
                    ).clamp_max(0.0)
                    duk = jk * torch.where(jk >= 0.0, upk, -dnk)
                    nzk = jk != 0.0
                    hold_pre = torch.where(nzk, (hold_pre + duk).clamp(mv_lo_k, mv_hi_k), hold_pre)
                    sp_pre = torch.where(
                        nzk,
                        (sp_pre + duk / kp_t[None, :]).clamp(
                            torch.maximum(lo_in_pre, cv_lo_k), torch.minimum(hi_in_pre, cv_hi_k)
                        ),
                        sp_pre,
                    )
                    cmd_k = torch.zeros(nu, b_pre.nmv, dtype=dt, device=dev).scatter(
                        1, m_pre, torch.where(on_pre, sp_pre, hold_pre)
                    )
                    mask_k = (
                        cmd_mask_pre
                        if k == 1
                        else torch.zeros(nu, b_pre.nmv, dtype=torch.bool, device=dev).scatter(1, m_pre, nzk)
                    )
                elif k == 1:
                    cmd_k = cmd_k1_pre_full
                    mask_k = cmd_mask_pre

                s_pre, res = step(
                    b_pre,
                    s_pre,
                    cmd_k,
                    k,
                    calm=True,
                    guard_mode=guard_mode,
                    command_mode="absolute",
                    command_mask=mask_k,
                )
                o_pre = observe(b_pre, s_pre, k + 1, units=units, obs_version=obs_version, unpaired=False)

            x_tr_n = o_pre["cv_value"].gather(1, yt_pre)
            x_lim_n = o_pre["cv_value"].gather(1, yl_pre)
            u_next = o_pre["mv_pos"].gather(1, m_pre)
            if verify_obs_health:
                step_health = bool(
                    ((o_pre["cv_known"].gather(1, yl_pre) > 0.0) & (o_pre["cv_age"].gather(1, yl_pre) == 0.0))
                    .all()
                    .item()
                )
                obs_ok = obs_ok and step_health
                if strict_invariants and not step_health:
                    raise AssertionError(f"Observation health violated in prefix rollout at k={k + 1}")
            trav_pre = trav_pre + ((u_next - u_prev).abs() / sl_pre.clamp_min(1e-12)).mean(dim=-1).to(torch.float64)
            viol_k = (
                (lo_pre - x_lim_n).clamp_min(0.0) + (x_lim_n - hi_pre).clamp_min(0.0)
            ) / tol_l_pre.clamp_min(1e-12)
            max_v_pre = torch.maximum(max_v_pre, viol_k.amax(dim=-1).to(torch.float64))
            ok_pre = ok_pre & ~(
                res.fail
                | res.trip
                | ((x_lim_n < lo_pre - 1e-5) | (x_lim_n > hi_pre + 1e-5)).any(dim=-1)
            )
            cost_pre = cost_pre + (
                (x_tr_n.to(torch.float64)[:, None, :] - ref_pre.to(torch.float64))
                / tol_tr_pre.to(torch.float64).clamp_min(1e-12)[:, None, :]
            ).square().mean(dim=-1) / float(horizon)

        # Now branch every unique prefix state at `k_branch` across all `d_act` actions in `grid_t`
        all_c = torch.empty(nu, d_act, n_ord, dtype=torch.float64, device=dev)
        all_ok = torch.empty(nu, d_act, dtype=torch.bool, device=dev)
        all_mv = torch.empty(nu, d_act, dtype=torch.float64, device=dev)
        all_tr = torch.empty(nu, d_act, dtype=torch.float64, device=dev)

        chunk_act = max(1, int(target_batch_size) // max(nu, 1))
        chunk_cache: dict[int, tuple[ProcessBatch, torch.Tensor]] = {}
        u_cur_pre = o_pre["mv_pos"].gather(1, m_pre)
        mv_hi_pre = o_pre["mv_hi"].gather(1, m_pre)
        mv_lo_pre = o_pre["mv_lo"].gather(1, m_pre)
        cv_hi_pre = o_pre["cv_hi"].gather(1, yi_pre)
        cv_lo_pre = o_pre["cv_lo"].gather(1, yi_pre)
        up_branch_pre = torch.minimum(
            torch.minimum(mv_hi_pre - u_cur_pre, sl_pre),
            kp_t[None, :] * (torch.minimum(hi_in_pre, cv_hi_pre) - sp_pre),
        ).clamp_min(0.0)
        dn_branch_pre = torch.maximum(
            torch.maximum(mv_lo_pre - u_cur_pre, -sl_pre),
            kp_t[None, :] * (torch.maximum(lo_in_pre, cv_lo_pre) - sp_pre),
        ).clamp_max(0.0)
        sp_lo_pre = torch.maximum(lo_in_pre, cv_lo_pre)
        sp_hi_pre = torch.minimum(hi_in_pre, cv_hi_pre)

        for start in range(0, d_act, chunk_act):
            end = min(d_act, start + chunk_act)
            g2 = grid_t[start:end]
            d2 = int(g2.shape[0])
            if d2 not in chunk_cache:
                u_idx = torch.arange(nu, device=dev, dtype=torch.long).repeat_interleave(d2)
                b2 = b_pre.select_units(u_idx)
                chunk_cache[d2] = (b2, u_idx)
            b2, u_idx = chunk_cache[d2]

            s2 = _select_sim_state(s_pre, u_idx)
            m2 = m_pre[u_idx]
            yt2 = yt_pre[u_idx]
            yl2 = yl_pre[u_idx]
            lo2 = lo_pre[u_idx]
            hi2 = hi_pre[u_idx]
            on2 = on_pre[u_idx]
            tol_tr2 = tol_tr_pre[u_idx]
            tol_l2 = tol_l_pre[u_idx]
            sl2 = sl_pre[u_idx]
            ref2 = ref_pre[u_idx]
            ok2 = ok_pre[u_idx].clone()
            cost2 = cost_pre[u_idx].clone()
            mv2 = max_v_pre[u_idx].clone()
            tr2 = trav_pre[u_idx].clone()

            j2 = g2.repeat(nu, 1)
            nz2 = j2 != 0.0
            du2 = j2 * torch.where(j2 >= 0.0, up_branch_pre[u_idx], -dn_branch_pre[u_idx])
            hold2 = torch.where(nz2, (hold_pre[u_idx] + du2).clamp(mv_lo_pre[u_idx], mv_hi_pre[u_idx]), hold_pre[u_idx])
            sp2 = torch.where(
                nz2,
                (sp_pre[u_idx] + du2 / kp_t[None, :]).clamp(sp_lo_pre[u_idx], sp_hi_pre[u_idx]),
                sp_pre[u_idx],
            )
            cmd_branch_full = torch.zeros(b2.n, b2.nmv, dtype=dt, device=dev).scatter(
                1, m2, torch.where(on2, sp2, hold2)
            )
            cmd_mask2 = (
                cmd_mask_pre[u_idx]
                if k_branch == 1
                else torch.zeros(b2.n, b2.nmv, dtype=torch.bool, device=dev).scatter(1, m2, nz2)
            )

            o2 = observe(b2, s2, k_branch, units=units, obs_version=obs_version, unpaired=False)
            for k in range(k_branch, int(horizon)):
                u_prev = o2["mv_pos"].gather(1, m2)
                s2, res = step(
                    b2,
                    s2,
                    cmd_branch_full if k == k_branch else None,
                    k,
                    calm=True,
                    guard_mode=guard_mode,
                    command_mode="absolute",
                    command_mask=cmd_mask2 if k == k_branch else None,
                )
                o2 = observe(b2, s2, k + 1, units=units, obs_version=obs_version, unpaired=False)
                x_tr_n = o2["cv_value"].gather(1, yt2)
                x_lim_n = o2["cv_value"].gather(1, yl2)
                u_next = o2["mv_pos"].gather(1, m2)
                if verify_obs_health:
                    step_health = bool(
                        ((o2["cv_known"].gather(1, yl2) > 0.0) & (o2["cv_age"].gather(1, yl2) == 0.0))
                        .all()
                        .item()
                    )
                    obs_ok = obs_ok and step_health
                    if strict_invariants and not step_health:
                        raise AssertionError(f"Observation health violated in stage-{stage_i + 1} rollout at k={k + 1}")
                tr2 = tr2 + ((u_next - u_prev).abs() / sl2.clamp_min(1e-12)).mean(dim=-1).to(torch.float64)
                viol_k = (
                    (lo2 - x_lim_n).clamp_min(0.0) + (x_lim_n - hi2).clamp_min(0.0)
                ) / tol_l2.clamp_min(1e-12)
                mv2 = torch.maximum(mv2, viol_k.amax(dim=-1).to(torch.float64))
                ok2 = ok2 & ~(
                    res.fail
                    | res.trip
                    | ((x_lim_n < lo2 - 1e-5) | (x_lim_n > hi2 + 1e-5)).any(dim=-1)
                )
                cost2 = cost2 + (
                    (x_tr_n.to(torch.float64)[:, None, :] - ref2.to(torch.float64))
                    / tol_tr2.to(torch.float64).clamp_min(1e-12)[:, None, :]
                ).square().mean(dim=-1) / float(horizon)

            all_c[:, start:end, :] = cost2.masked_fill(~ok2[:, None], float("inf")).view(nu, d2, n_ord)
            all_ok[:, start:end] = ok2.view(nu, d2)
            all_mv[:, start:end] = mv2.view(nu, d2)
            all_tr[:, start:end] = tr2.view(nu, d2)

        # Select optimal Stage-(stage_i + 1) moves and update prefix sequences
        new_seq_both: dict[tuple[int, int, int, int], tuple[int, ...]] = {}
        new_seq_a: dict[tuple[int, int, int], tuple[int, ...]] = {}
        new_seq_b: dict[tuple[int, int, int], tuple[int, ...]] = {}

        all_c_cpu = all_c.detach().cpu()
        all_tr_cpu = all_tr.detach().cpu()
        all_mv_cpu = all_mv.detach().cpu()

        for ep in range(b_n):
            for od in range(n_ord):
                # Factor-A-only (wiring_only): share action across factor B
                for a_i in range(n_a):
                    sa = seq_a[(ep, a_i, od)]
                    rows_c = torch.stack([all_c_cpu[uniq_map[(ep, a_i, b_i, sa)], :, od] for b_i in range(n_b)], dim=0)
                    mean_c = rows_c.mean(dim=0)
                    best_d = int(mean_c.argmin().item())
                    new_seq_a[(ep, a_i, od)] = sa + (best_d,)
                    final_a_cost[ep, a_i, od] = mean_c[best_d]
                    rows_tr = torch.stack([all_tr_cpu[uniq_map[(ep, a_i, b_i, sa)], best_d] for b_i in range(n_b)], dim=0)
                    final_a_trav[ep, a_i, od] = rows_tr.mean()

                # Factor-B-only (tuning_only): share action across factor A
                for b_i in range(n_b):
                    sb = seq_b[(ep, b_i, od)]
                    rows_c = torch.stack([all_c_cpu[uniq_map[(ep, a_i, b_i, sb)], :, od] for a_i in range(n_a)], dim=0)
                    mean_c = rows_c.mean(dim=0)
                    best_d = int(mean_c.argmin().item())
                    new_seq_b[(ep, b_i, od)] = sb + (best_d,)
                    final_b_cost[ep, b_i, od] = mean_c[best_d]
                    rows_tr = torch.stack([all_tr_cpu[uniq_map[(ep, a_i, b_i, sb)], best_d] for a_i in range(n_a)], dim=0)
                    final_b_trav[ep, b_i, od] = rows_tr.mean()

                # Both known: minimize over union {seq_both, seq_a, seq_b} x grid
                for a_i in range(n_a):
                    for b_i in range(n_b):
                        cands = (
                            seq_both[(ep, a_i, b_i, od)],
                            seq_a[(ep, a_i, od)],
                            seq_b[(ep, b_i, od)],
                        )
                        best_val = float("inf")
                        best_seq = cands[0] + (0,)
                        best_tr = 0.0
                        best_v = 0.0
                        seen_c: set[tuple[int, ...]] = set()
                        for sq in cands:
                            if sq in seen_c:
                                continue
                            is_first = len(seen_c) == 0
                            seen_c.add(sq)
                            uid = uniq_map[(ep, a_i, b_i, sq)]
                            row_c = all_c_cpu[uid, :, od]
                            d_idx = int(row_c.argmin().item())
                            val = float(row_c[d_idx].item())
                            if val < best_val or (is_first and not math.isfinite(best_val)):
                                best_val = val
                                best_seq = sq + (d_idx,)
                                best_tr = float(all_tr_cpu[uid, d_idx].item())
                                best_v = float(all_mv_cpu[uid, d_idx].item())
                        new_seq_both[(ep, a_i, b_i, od)] = best_seq
                        final_both_cost[ep, a_i, b_i, od] = best_val
                        final_both_trav[ep, a_i, b_i, od] = best_tr
                        final_both_viol[ep, a_i, b_i, od] = best_v

        seq_both, seq_a, seq_b = new_seq_both, new_seq_a, new_seq_b
        stage_ok_flat = all_ok.detach().cpu().reshape(-1)
        stage_viol_flat = all_mv.detach().cpu().reshape(-1)

    assert stage_ok_flat is not None and stage_viol_flat is not None
    return {
        "both_cost": final_both_cost,
        "both_travel": final_both_trav,
        "both_viol": final_both_viol,
        "a_only_cost": final_a_cost,
        "a_only_travel": final_a_trav,
        "b_only_cost": final_b_cost,
        "b_only_travel": final_b_trav,
        "cand_ok": stage_ok_flat,
        "cand_max_viol": stage_viol_flat,
        "first_tick_parity_ok": bool(stage1_res["first_tick_parity_ok"]),
        "cv_known_all_ok": bool(obs_ok),
    }


def _extra_pct(shared_loss: float, both_loss: float, hold_loss: float) -> float:
    """Compute `100 * (shared_loss - both_loss) / hold_loss`, clamping FP64 rounding dust `[-1e-12, 0)` to `0.0`."""
    diff = shared_loss - both_loss
    if math.isfinite(diff) and -1e-12 <= diff < 0.0:
        diff = 0.0
    if math.isfinite(hold_loss) and hold_loss > 1e-12:
        return 100.0 * diff / hold_loss
    if math.isfinite(diff) and abs(diff) <= 1e-12:
        return 0.0
    return float("inf")


def _aggregate_stage1_cell(
    *,
    menu_name: str,
    n_actions: int,
    correction_ticks: tuple[int, ...],
    stage1_list: Sequence[dict[str, Any]],
    hold_cost_list: Sequence[torch.Tensor],
    hold_travel_list: Sequence[torch.Tensor],
    factor_a_name: str,
    factor_b_name: str,
) -> AcceptanceCellMetrics:
    """Aggregate Stage-1 (`correction_steps=1`) tensors across batches/seeds into `AcceptanceCellMetrics`."""
    c_all = torch.cat([s["cost"][:, :, :, :n_actions, :].detach().cpu() for s in stage1_list], dim=0)
    ok_all = torch.cat([s["ok"][:, :, :, :n_actions].detach().cpu() for s in stage1_list], dim=0)
    mv_all = torch.cat([s["max_viol"][:, :, :, :n_actions].detach().cpu() for s in stage1_list], dim=0)
    tr_all = torch.cat([s["travel"][:, :, :, :n_actions].detach().cpu() for s in stage1_list], dim=0)

    b_tot, n_a, n_b, _, n_ord = c_all.shape
    hold_cost = float(torch.cat([h.detach().cpu() for h in hold_cost_list], dim=0).mean().item())
    hold_trav = float(torch.cat([h.detach().cpu() for h in hold_travel_list], dim=0).mean().item())

    both_min = c_all.amin(dim=3)
    both_idx = c_all.argmin(dim=3)  # (B_tot, N_a, N_b, N_ord)
    both_loss = float(both_min.mean().item())

    a_mean = c_all.mean(dim=2)      # (B_tot, N_a, D, N_ord)
    a_only_loss = float(a_mean.amin(dim=2).mean().item())
    a_idx = a_mean.argmin(dim=2)    # (B_tot, N_a, N_ord)

    b_mean = c_all.mean(dim=1)      # (B_tot, N_b, D, N_ord)
    b_only_loss = float(b_mean.amin(dim=2).mean().item())
    b_idx = b_mean.argmin(dim=2)    # (B_tot, N_b, N_ord)

    tr_exp = tr_all.unsqueeze(-1).expand(b_tot, n_a, n_b, n_actions, n_ord)
    mv_exp = mv_all.unsqueeze(-1).expand(b_tot, n_a, n_b, n_actions, n_ord)
    both_trav = float(tr_exp.gather(3, both_idx.unsqueeze(3)).squeeze(3).mean().item())
    sel_viol = float(mv_exp.gather(3, both_idx.unsqueeze(3)).squeeze(3).mean().item())

    a_idx_exp = a_idx[:, :, None, None, :].expand(b_tot, n_a, n_b, 1, n_ord)
    a_trav = float(tr_exp.gather(3, a_idx_exp).squeeze(3).mean().item())

    b_idx_exp = b_idx[:, None, :, None, :].expand(b_tot, n_a, n_b, 1, n_ord)
    b_trav = float(tr_exp.gather(3, b_idx_exp).squeeze(3).mean().item())

    mean_max_viol = float(mv_all.mean().item())
    infeasible_rate = float((~ok_all).to(torch.float64).mean().item())

    ign_b_pct = _extra_pct(a_only_loss, both_loss, hold_cost)
    ign_a_pct = _extra_pct(b_only_loss, both_loss, hold_cost)

    dom = factor_b_name if ign_b_pct > ign_a_pct else factor_a_name

    return AcceptanceCellMetrics(
        menu_name=menu_name,
        correction_steps=len(correction_ticks),
        correction_ticks=correction_ticks,
        n_actions=int(n_actions),
        hold_loss=hold_cost,
        both_known_loss=both_loss,
        wiring_only_loss=a_only_loss,
        tuning_only_loss=b_only_loss,
        ignore_tuning_extra_pct=ign_b_pct,
        ignore_wiring_extra_pct=ign_a_pct,
        mean_max_viol=mean_max_viol,
        selected_max_viol=sel_viol,
        infeasible_rate=infeasible_rate,
        mean_travel=both_trav,
        wiring_only_travel=a_trav,
        tuning_only_travel=b_trav,
        hold_travel=hold_trav,
        dominant_factor=dom,
        first_tick_parity_ok=all(bool(s["first_tick_parity_ok"]) for s in stage1_list),
        cv_known_all_ok=all(bool(s["cv_known_all_ok"]) for s in stage1_list),
        factor_a_name=factor_a_name,
        factor_b_name=factor_b_name,
    )


def _aggregate_multistage_cell(
    *,
    menu_name: str,
    n_actions: int,
    correction_ticks: tuple[int, ...],
    ms_list: Sequence[dict[str, Any]],
    hold_cost_list: Sequence[torch.Tensor],
    hold_travel_list: Sequence[torch.Tensor],
    factor_a_name: str,
    factor_b_name: str,
) -> AcceptanceCellMetrics:
    """Aggregate multi-correction (`correction_steps >= 2`) outputs across batches/seeds."""
    hold_cost = float(torch.cat([h.detach().cpu() for h in hold_cost_list], dim=0).mean().item())
    hold_trav = float(torch.cat([h.detach().cpu() for h in hold_travel_list], dim=0).mean().item())

    both_loss = float(torch.cat([m["both_cost"] for m in ms_list], dim=0).mean().item())
    both_trav = float(torch.cat([m["both_travel"] for m in ms_list], dim=0).mean().item())
    sel_viol = float(torch.cat([m["both_viol"] for m in ms_list], dim=0).mean().item())
    a_only_loss = float(torch.cat([m["a_only_cost"] for m in ms_list], dim=0).mean().item())
    a_trav = float(torch.cat([m["a_only_travel"] for m in ms_list], dim=0).mean().item())
    b_only_loss = float(torch.cat([m["b_only_cost"] for m in ms_list], dim=0).mean().item())
    b_trav = float(torch.cat([m["b_only_travel"] for m in ms_list], dim=0).mean().item())

    cand_ok = torch.cat([m["cand_ok"] for m in ms_list], dim=0)
    cand_mv = torch.cat([m["cand_max_viol"] for m in ms_list], dim=0)
    mean_max_viol = float(cand_mv.mean().item())
    infeasible_rate = float((~cand_ok).to(torch.float64).mean().item())

    ign_b_pct = _extra_pct(a_only_loss, both_loss, hold_cost)
    ign_a_pct = _extra_pct(b_only_loss, both_loss, hold_cost)

    dom = factor_b_name if ign_b_pct > ign_a_pct else factor_a_name

    return AcceptanceCellMetrics(
        menu_name=menu_name,
        correction_steps=len(correction_ticks),
        correction_ticks=correction_ticks,
        n_actions=int(n_actions),
        hold_loss=hold_cost,
        both_known_loss=both_loss,
        wiring_only_loss=a_only_loss,
        tuning_only_loss=b_only_loss,
        ignore_tuning_extra_pct=ign_b_pct,
        ignore_wiring_extra_pct=ign_a_pct,
        mean_max_viol=mean_max_viol,
        selected_max_viol=sel_viol,
        infeasible_rate=infeasible_rate,
        mean_travel=both_trav,
        wiring_only_travel=a_trav,
        tuning_only_travel=b_trav,
        hold_travel=hold_trav,
        dominant_factor=dom,
        first_tick_parity_ok=all(bool(m["first_tick_parity_ok"]) for m in ms_list),
        cv_known_all_ok=all(bool(m["cv_known_all_ok"]) for m in ms_list),
        factor_a_name=factor_a_name,
        factor_b_name=factor_b_name,
    )


# ---------------------------------------------------------------------------
# Generic plant-agnostic acceptance entry point
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_regime_acceptance(
    batches: Union[ProcessBatch, Sequence[ProcessBatch], Plant],
    *,
    menus: Mapping[str, torch.Tensor],
    wiring_masks: Union[Sequence[Sequence[bool]], torch.Tensor],
    ti_multipliers: Union[Sequence[float], torch.Tensor],
    kp: Union[float, Sequence[float], torch.Tensor],
    ti_base: Union[float, Sequence[float], torch.Tensor],
    target_offsets: Optional[Union[Sequence[Sequence[float]], torch.Tensor]] = None,
    correction_horizons: Sequence[Union[int, Sequence[int]]] = (1, 2),
    second_correction_tick: int = 4,
    horizon: int = HEADER6_DEFAULT_HORIZON,
    mv_names: Optional[Sequence[str]] = None,
    pv_names: Optional[Sequence[str]] = None,
    inner_pv_names: Optional[Sequence[str]] = None,
    track_pv_names: Optional[Sequence[str]] = None,
    limit_pv_names: Optional[Sequence[str]] = None,
    pv_lo: Optional[Union[Sequence[float], torch.Tensor]] = None,
    pv_hi: Optional[Union[Sequence[float], torch.Tensor]] = None,
    units: Literal["normalized", "physical"] = "physical",
    obs_version: Literal["v1", "v2", "v3"] = "v3",
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    factor_a_name: str = "wiring",
    factor_b_name: str = "tuning",
    plant_label: Optional[str] = None,
    plant_seeds: Sequence[int] = (6291,),
    plant_episodes_per_seed: int = 4,
    chunk_size: int = 36,
    stage2_target_batch: int = 2048,
    verify_first_tick_parity: bool = True,
    verify_obs_health: bool = True,
    strict_invariants: bool = True,
    stability_kwargs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Plant-agnostic multi-menu, multi-correction acceptance evaluation & stability gate.

    Accepts ANY `ProcessBatch`, sequence of `ProcessBatch` objects (e.g. multiple seeds), or a
    symbolic `Plant` (compiled automatically via `build_mech`), evaluates every
    `(menu_name, correction_steps)` cell across the 2-factor `(wiring_masks, ti_multipliers)`
    grid, runs `evaluate_acceptance_stability`, and returns a strictly JSON-serializable report.
    """
    if not menus:
        raise ValueError("menus must contain at least one named action menu")
    if not correction_horizons:
        raise ValueError("correction_horizons must contain at least one correction regime")

    if isinstance(batches, Plant):
        plant_obj = batches
        label = plant_label or str(plant_obj.name)
        batch_list = [
            build_mech(
                int(plant_episodes_per_seed),
                plants=[plant_obj],
                seed=int(sd),
                dims="compact",
                nseg=1,
                canonical_order=False,
                permute_slots=False,
                quiet=True,
                add_delay=False,
                pace_range=(1.0, 1.0),
                fast_train=False,
            )
            for sd in plant_seeds
        ]
    elif isinstance(batches, ProcessBatch):
        batch_list = [batches]
        label = plant_label or str(
            batches.meta.get("unit_plant_names", ("process_batch",))[0]
            if batches.meta.get("unit_plant_names")
            else "process_batch"
        )
    else:
        batch_list = list(batches)
        if not batch_list:
            raise ValueError("batches sequence must be non-empty")
        first_up = batch_list[0].meta.get("unit_plant_names")
        label = plant_label or (str(first_up[0]) if first_up else "process_batch")

    w_masks = torch.as_tensor(wiring_masks, dtype=torch.bool)
    if w_masks.ndim != 2 or int(w_masks.shape[0]) < 1:
        raise ValueError(f"wiring_masks must have shape (N_a, M), got {tuple(w_masks.shape)}")
    n_m = int(w_masks.shape[1])

    ti_mults = torch.as_tensor(ti_multipliers, dtype=torch.float32).reshape(-1)
    if int(ti_mults.numel()) < 1 or bool((ti_mults <= 0.0).any().item()):
        raise ValueError("ti_multipliers must be non-empty positive numbers")

    def _vec_m(val: Union[float, Sequence[float], torch.Tensor], name: str) -> torch.Tensor:
        t_v = torch.as_tensor(val, dtype=torch.float32)
        if t_v.ndim == 0:
            t_v = t_v.expand(n_m).clone()
        if t_v.ndim != 1 or int(t_v.shape[0]) != n_m:
            raise ValueError(f"{name} must be scalar or length {n_m}, got shape {tuple(t_v.shape)}")
        if bool((t_v <= 0.0).any().item()):
            raise ValueError(f"{name} entries must be strictly positive")
        return t_v

    kp_v = _vec_m(kp, "kp")
    ti_v = _vec_m(ti_base, "ti_base")

    norm_menus: dict[str, torch.Tensor] = {}
    for m_name, grid_raw in menus.items():
        g_t = torch.as_tensor(grid_raw, dtype=torch.float32)
        if g_t.ndim != 2 or int(g_t.shape[0]) < 1 or int(g_t.shape[1]) != n_m:
            raise ValueError(
                f"Menu {m_name!r} must have shape (D, {n_m}) with D >= 1, got {tuple(g_t.shape)}"
            )
        norm_menus[str(m_name)] = g_t

    schedules = [
        _normalize_correction_schedule(spec, horizon, second_correction_tick=second_correction_tick)
        for spec in correction_horizons
    ]

    in_pv = inner_pv_names if inner_pv_names is not None else pv_names
    tr_pv = track_pv_names if track_pv_names is not None else pv_names
    lim_pv = limit_pv_names if limit_pv_names is not None else pv_names

    # Resolve per-batch port alignments, operating limits, and compiled CompiledWiring templates once
    batch_ports: list[dict[str, Any]] = []
    n_track_dim: Optional[int] = None
    for b in batch_list:
        m_i, yi_i, yt_i, yl_i = _resolve_port_indices(
            b,
            units=units,
            expected_nmv=n_m,
            mv_names=mv_names,
            inner_pv_names=in_pv,
            track_pv_names=tr_pv,
            limit_pv_names=lim_pv,
        )
        if int(m_i.shape[1]) != n_m:
            raise ValueError(f"Resolved MV count {m_i.shape[1]} != wiring_masks width {n_m}")
        n_track_dim = int(yt_i.shape[1]) if n_track_dim is None else n_track_dim
        lo_l, hi_l = _resolve_pv_limits(b, yl_i, units=units, obs_version=obs_version, pv_lo=pv_lo, pv_hi=pv_hi)
        if torch.equal(yi_i, yl_i):
            lo_in, hi_in = lo_l, hi_l
        else:
            lo_in, hi_in = _resolve_pv_limits(b, yi_i, units=units, obs_version=obs_version, pv_lo=None, pv_hi=None)
        b_k0_direct, b_reg_er = _compile_acceptance_wirings(
            b,
            m_base=m_i,
            yi_base=yi_i,
            wiring_masks=w_masks,
            ti_mults=ti_mults,
            kp=kp_v,
            ti_base=ti_v,
            units=units,
        )
        batch_ports.append(
            {
                "m": m_i,
                "yi": yi_i,
                "yt": yt_i,
                "yl": yl_i,
                "lo": lo_l,
                "hi": hi_l,
                "lo_in": lo_in,
                "hi_in": hi_in,
                "b_k0_direct": b_k0_direct,
                "b_reg_er": b_reg_er,
            }
        )

    assert n_track_dim is not None
    if target_offsets is None:
        ord_t = torch.stack(
            [torch.ones(n_track_dim, dtype=torch.float32), -torch.ones(n_track_dim, dtype=torch.float32)],
            dim=0,
        )
    else:
        ord_t = torch.as_tensor(target_offsets, dtype=torch.float32)
        if ord_t.ndim == 1:
            ord_t = ord_t.unsqueeze(0)
        if ord_t.ndim != 2 or int(ord_t.shape[1]) != n_track_dim:
            raise ValueError(
                f"target_offsets must have shape (N_ord, {n_track_dim}), got {tuple(ord_t.shape)}"
            )

    # Check if menus share an exact nested prefix (e.g., 53 ⊂ 341 ⊂ 775) so Stage 1 runs only ONCE!
    nested_largest = _check_nested_prefix_menus(norm_menus)
    stage1_by_menu: dict[str, list[dict[str, Any]]] = {}
    hold_cost_by_menu: dict[str, list[torch.Tensor]] = {}
    hold_trav_by_menu: dict[str, list[torch.Tensor]] = {}

    if nested_largest is not None:
        shared_s1 = [
            _rollout_stage1_batch(
                b,
                nested_largest,
                b_k0_direct=bp["b_k0_direct"],
                b_reg_er=bp["b_reg_er"],
                m_base=bp["m"],
                yi_base=bp["yi"],
                yt_base=bp["yt"],
                yl_base=bp["yl"],
                lo_base=bp["lo"],
                hi_base=bp["hi"],
                lo_inner_base=bp["lo_in"],
                hi_inner_base=bp["hi_in"],
                wiring_masks=w_masks,
                ti_mults=ti_mults,
                kp=kp_v,
                ti_base=ti_v,
                target_offsets=ord_t,
                horizon=horizon,
                units=units,
                obs_version=obs_version,
                guard_mode=guard_mode,
                chunk_size=chunk_size,
                verify_first_tick_parity=verify_first_tick_parity,
                verify_obs_health=verify_obs_health,
                strict_invariants=strict_invariants,
            )
            for b, bp in zip(batch_list, batch_ports)
        ]
        zero_row_0 = bool((nested_largest[0] == 0.0).all().item())
        if zero_row_0:
            shared_hold_c = [s["cost"][:, :, :, 0, :] for s in shared_s1]
            shared_hold_t = [s["travel"][:, :, :, 0] for s in shared_s1]
        else:
            zero_grid = torch.zeros(1, n_m, dtype=torch.float32)
            hold_runs = [
                _rollout_stage1_batch(
                    b,
                    zero_grid,
                    b_k0_direct=bp["b_k0_direct"],
                    b_reg_er=bp["b_reg_er"],
                    m_base=bp["m"],
                    yi_base=bp["yi"],
                    yt_base=bp["yt"],
                    yl_base=bp["yl"],
                    lo_base=bp["lo"],
                    hi_base=bp["hi"],
                    lo_inner_base=bp["lo_in"],
                    hi_inner_base=bp["hi_in"],
                    wiring_masks=w_masks,
                    ti_mults=ti_mults,
                    kp=kp_v,
                    ti_base=ti_v,
                    target_offsets=ord_t,
                    horizon=horizon,
                    units=units,
                    obs_version=obs_version,
                    guard_mode=guard_mode,
                    chunk_size=1,
                    verify_first_tick_parity=verify_first_tick_parity,
                    verify_obs_health=verify_obs_health,
                    strict_invariants=strict_invariants,
                )
                for b, bp in zip(batch_list, batch_ports)
            ]
            shared_hold_c = [s["cost"][:, :, :, 0, :] for s in hold_runs]
            shared_hold_t = [s["travel"][:, :, :, 0] for s in hold_runs]
        for m_name in norm_menus:
            stage1_by_menu[m_name] = shared_s1
            hold_cost_by_menu[m_name] = shared_hold_c
            hold_trav_by_menu[m_name] = shared_hold_t
    else:
        zero_grid = torch.zeros(1, n_m, dtype=torch.float32)
        explicit_hold_c: Optional[list[torch.Tensor]] = None
        explicit_hold_t: Optional[list[torch.Tensor]] = None
        for m_name, grid_m in norm_menus.items():
            s1_list = [
                _rollout_stage1_batch(
                    b,
                    grid_m,
                    b_k0_direct=bp["b_k0_direct"],
                    b_reg_er=bp["b_reg_er"],
                    m_base=bp["m"],
                    yi_base=bp["yi"],
                    yt_base=bp["yt"],
                    yl_base=bp["yl"],
                    lo_base=bp["lo"],
                    hi_base=bp["hi"],
                    lo_inner_base=bp["lo_in"],
                    hi_inner_base=bp["hi_in"],
                    wiring_masks=w_masks,
                    ti_mults=ti_mults,
                    kp=kp_v,
                    ti_base=ti_v,
                    target_offsets=ord_t,
                    horizon=horizon,
                    units=units,
                    obs_version=obs_version,
                    guard_mode=guard_mode,
                    chunk_size=chunk_size,
                    verify_first_tick_parity=verify_first_tick_parity,
                    verify_obs_health=verify_obs_health,
                    strict_invariants=strict_invariants,
                )
                for b, bp in zip(batch_list, batch_ports)
            ]
            stage1_by_menu[m_name] = s1_list
            if bool((grid_m[0] == 0.0).all().item()):
                hold_cost_by_menu[m_name] = [s["cost"][:, :, :, 0, :] for s in s1_list]
                hold_trav_by_menu[m_name] = [s["travel"][:, :, :, 0] for s in s1_list]
            else:
                if explicit_hold_c is None:
                    h_runs = [
                        _rollout_stage1_batch(
                            b,
                            zero_grid,
                            b_k0_direct=bp["b_k0_direct"],
                            b_reg_er=bp["b_reg_er"],
                            m_base=bp["m"],
                            yi_base=bp["yi"],
                            yt_base=bp["yt"],
                            yl_base=bp["yl"],
                            lo_base=bp["lo"],
                            hi_base=bp["hi"],
                            lo_inner_base=bp["lo_in"],
                            hi_inner_base=bp["hi_in"],
                            wiring_masks=w_masks,
                            ti_mults=ti_mults,
                            kp=kp_v,
                            ti_base=ti_v,
                            target_offsets=ord_t,
                            horizon=horizon,
                            units=units,
                            obs_version=obs_version,
                            guard_mode=guard_mode,
                            chunk_size=1,
                            verify_first_tick_parity=verify_first_tick_parity,
                            verify_obs_health=verify_obs_health,
                            strict_invariants=strict_invariants,
                        )
                        for b, bp in zip(batch_list, batch_ports)
                    ]
                    explicit_hold_c = [s["cost"][:, :, :, 0, :] for s in h_runs]
                    explicit_hold_t = [s["travel"][:, :, :, 0] for s in h_runs]
                assert explicit_hold_c is not None and explicit_hold_t is not None
                hold_cost_by_menu[m_name] = explicit_hold_c
                hold_trav_by_menu[m_name] = explicit_hold_t

    cells: list[AcceptanceCellMetrics] = []
    for ticks in schedules:
        for m_name, grid_m in norm_menus.items():
            n_act = int(grid_m.shape[0])
            if len(ticks) == 1:
                cell = _aggregate_stage1_cell(
                    menu_name=m_name,
                    n_actions=n_act,
                    correction_ticks=ticks,
                    stage1_list=stage1_by_menu[m_name],
                    hold_cost_list=hold_cost_by_menu[m_name],
                    hold_travel_list=hold_trav_by_menu[m_name],
                    factor_a_name=factor_a_name,
                    factor_b_name=factor_b_name,
                )
            else:
                # Slice Stage-1 results strictly to this menu's `n_act` actions before branching
                ms_list: list[dict[str, Any]] = []
                for b, bp, s1 in zip(batch_list, batch_ports, stage1_by_menu[m_name]):
                    s1_sliced = {
                        "cost": s1["cost"][:, :, :, :n_act, :],
                        "ok": s1["ok"][:, :, :, :n_act],
                        "max_viol": s1["max_viol"][:, :, :, :n_act],
                        "travel": s1["travel"][:, :, :, :n_act],
                        "first_tick_parity_ok": s1["first_tick_parity_ok"],
                        "cv_known_all_ok": s1["cv_known_all_ok"],
                    }
                    # Ensure a neutral zero move exists in Stage-2+ grid without shifting Stage-1 indices
                    has_zero_row = bool((grid_m == 0.0).all(dim=1).any().item())
                    grid_for_s2 = (
                        grid_m
                        if has_zero_row
                        else torch.cat([grid_m, torch.zeros(1, n_m, dtype=grid_m.dtype)], dim=0)
                    )
                    ms_list.append(
                        _rollout_multistage_batch(
                            b,
                            grid_for_s2,
                            s1_sliced,
                            b_k0_direct=bp["b_k0_direct"],
                            b_reg_er=bp["b_reg_er"],
                            correction_ticks=ticks,
                            m_base=bp["m"],
                            yi_base=bp["yi"],
                            yt_base=bp["yt"],
                            yl_base=bp["yl"],
                            lo_base=bp["lo"],
                            hi_base=bp["hi"],
                            lo_inner_base=bp["lo_in"],
                            hi_inner_base=bp["hi_in"],
                            wiring_masks=w_masks,
                            ti_mults=ti_mults,
                            kp=kp_v,
                            ti_base=ti_v,
                            target_offsets=ord_t,
                            horizon=horizon,
                            units=units,
                            obs_version=obs_version,
                            guard_mode=guard_mode,
                            target_batch_size=stage2_target_batch,
                            verify_obs_health=verify_obs_health,
                            strict_invariants=strict_invariants,
                        )
                    )
                cell = _aggregate_multistage_cell(
                    menu_name=m_name,
                    n_actions=n_act,
                    correction_ticks=ticks,
                    ms_list=ms_list,
                    hold_cost_list=hold_cost_by_menu[m_name],
                    hold_travel_list=hold_trav_by_menu[m_name],
                    factor_a_name=factor_a_name,
                    factor_b_name=factor_b_name,
                )
            cells.append(cell)

    stab_kw = dict(stability_kwargs) if stability_kwargs is not None else {}
    stability = evaluate_acceptance_stability(cells, **stab_kw)
    cell_dicts = [c.to_dict() for c in cells]
    step_counts: dict[int, int] = {}
    for ticks in schedules:
        step_counts[len(ticks)] = step_counts.get(len(ticks), 0) + 1
    by_cell: dict[str, dict[str, Any]] = {}
    for c, d in zip(cells, cell_dicts):
        if step_counts.get(c.correction_steps, 0) > 1:
            key = f"{c.menu_name}__corr{c.correction_steps}__ticks_{'_'.join(map(str, c.correction_ticks))}"
        else:
            key = f"{c.menu_name}__corr{c.correction_steps}"
        by_cell[key] = d

    return {
        "schema": "hflash-wiring-acceptance/1.0",
        "plant": label,
        "wired_execution": True,
        "horizon": int(horizon),
        "n_batches": len(batch_list),
        "n_episodes_total": int(sum(b.n for b in batch_list)),
        "factor_a_name": factor_a_name,
        "factor_b_name": factor_b_name,
        "n_factor_a": int(w_masks.shape[0]),
        "n_factor_b": int(ti_mults.numel()),
        "correction_schedules": [list(t) for t in schedules],
        "menu_sizes": {k: int(v.shape[0]) for k, v in norm_menus.items()},
        "cells": cell_dicts,
        "by_cell": by_cell,
        "stability": stability,
        "status": stability["status"],
        "ranking_stable": stability["ranking_stable"],
        "allow_training_mix_change": stability["allow_training_mix_change"],
    }


# ---------------------------------------------------------------------------
# Dedicated Issue #558 6-zone ring header runner
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_header6_wiring_sensitivity(
    *,
    seeds: Sequence[int] = HEADER6_DEFAULT_SEEDS,
    n_episodes: int = 8,
    menus: Optional[Union[Sequence[str], Mapping[str, torch.Tensor]]] = None,
    menu_seed: int = HEADER6_DEFAULT_MENU_SEED,
    correction_horizons: Sequence[Union[int, Sequence[int]]] = (1, 2),
    second_correction_tick: int = 4,
    horizon: int = HEADER6_DEFAULT_HORIZON,
    wiring_masks: Sequence[Sequence[bool]] = HEADER6_DEFAULT_WIRINGS,
    ti_multipliers: Sequence[float] = HEADER6_DEFAULT_TI_MULTS,
    kp: Sequence[float] = HEADER6_DEFAULT_KP,
    ti_base: Sequence[float] = HEADER6_DEFAULT_TI,
    chunk_size: int = 36,
    stage2_target_batch: int = 2048,
    device: Union[str, torch.device] = "cpu",
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    strict_invariants: bool = True,
    stability_kwargs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Run the reproducible `#558` 6-zone ring header multi-menu & multi-correction sensitivity study.

    Defaults match Issue `#558 (19:17:01Z)` bit-for-bit:
      - Plant: `build_compositional_plant("header", 6, "ring")` (13 MVs, 13 PVs)
      - Seeds: `6291..6298` (`8` episodes per seed = `64` starting points × `4` outflow target profiles)
      - Menus: `sparse_single` (53), `coordinated_group` (341), `refined_magnitude` (775)
      - Wirings: 6 outflow PI + 7 direct vs swapped 7 PI + 6 direct
      - Inner PI `Ti` multipliers: `(0.5, 1.0, 2.0)`
      - Correction regimes: `(1, 2)` (`k=(0,)` single initial move + `k=(0, second_correction_tick)`).
    """
    plant = build_compositional_plant("header", 6, "ring")
    ys_map = {x["name"]: x for x in plant.ys}
    pv_lo = torch.tensor([float(ys_map[name]["lo"]) for name in HEADER6_PV_NAMES], dtype=torch.float32)
    pv_hi = torch.tensor([float(ys_map[name]["hi"]) for name in HEADER6_PV_NAMES], dtype=torch.float32)

    all_default_menus = build_header6_action_menus(seed=menu_seed)
    if menus is None:
        menu_dict = all_default_menus
    elif isinstance(menus, Mapping):
        menu_dict = {str(k): torch.as_tensor(v, dtype=torch.float32) for k, v in menus.items()}
    else:
        menu_dict = {}
        for m_name in menus:
            key = str(m_name)
            if key not in all_default_menus:
                raise KeyError(
                    f"Unknown header6 menu {key!r}; expected one of {tuple(all_default_menus.keys())}"
                )
            menu_dict[key] = all_default_menus[key]

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    batches = [
        build_mech(
            int(n_episodes),
            plants=[plant],
            seed=sd,
            dims="compact",
            nseg=1,
            canonical_order=False,
            permute_slots=False,
            quiet=True,
            add_delay=False,
            pace_range=(1.0, 1.0),
            fast_train=False,
            device=device,
        )
        for sd in seed_list
    ]

    report = evaluate_regime_acceptance(
        batches,
        menus=menu_dict,
        wiring_masks=wiring_masks,
        ti_multipliers=ti_multipliers,
        kp=kp,
        ti_base=ti_base,
        target_offsets=_header6_target_offsets(),
        correction_horizons=correction_horizons,
        second_correction_tick=second_correction_tick,
        horizon=horizon,
        mv_names=HEADER6_MV_NAMES,
        pv_names=HEADER6_PV_NAMES,
        pv_lo=pv_lo,
        pv_hi=pv_hi,
        units="physical",
        obs_version="v3",
        guard_mode=guard_mode,
        factor_a_name="wiring",
        factor_b_name="tuning",
        plant_label=str(plant.name),
        chunk_size=chunk_size,
        stage2_target_batch=stage2_target_batch,
        verify_first_tick_parity=True,
        verify_obs_health=True,
        strict_invariants=strict_invariants,
        stability_kwargs=stability_kwargs,
    )
    report["seeds"] = seed_list
    report["n_episodes_per_seed"] = int(n_episodes)
    report["menu_seed"] = int(menu_seed)
    return report


@torch.no_grad()
def run_header6_manual_pi_reference(
    *,
    seeds: Sequence[int] = HEADER6_DEFAULT_SEEDS,
    n_episodes: int = 8,
    menus: Optional[Union[Sequence[str], Mapping[str, torch.Tensor]]] = None,
    menu_seed: int = HEADER6_DEFAULT_MENU_SEED,
    horizon: int = HEADER6_DEFAULT_HORIZON,
    wiring_masks: Sequence[Sequence[bool]] = HEADER6_DEFAULT_WIRINGS,
    ti_multipliers: Sequence[float] = HEADER6_DEFAULT_TI_MULTS,
    kp: Sequence[float] = HEADER6_DEFAULT_KP,
    ti_base: Sequence[float] = HEADER6_DEFAULT_TI,
    chunk_size: int = 36,
    device: Union[str, torch.device] = "cpu",
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    strict_invariants: bool = True,
    stability_kwargs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Standalone unwired manual-PI reference reproduction of Issue `#558 (19:17:01Z)` Stage-1 table.

    Kept strictly as an opt-in standalone comparison reference (`wired_execution=False`).
    Canonical acceptance ALWAYS runs through `run_header6_wiring_sensitivity` /
    `evaluate_regime_acceptance` with compiled `CompiledWiring` on 100% of `step()` calls.
    """
    plant = build_compositional_plant("header", 6, "ring")
    ys_map = {x["name"]: x for x in plant.ys}
    pv_lo = torch.tensor([float(ys_map[name]["lo"]) for name in HEADER6_PV_NAMES], dtype=torch.float32)
    pv_hi = torch.tensor([float(ys_map[name]["hi"]) for name in HEADER6_PV_NAMES], dtype=torch.float32)

    all_default_menus = build_header6_action_menus(seed=menu_seed)
    if menus is None:
        menu_dict = all_default_menus
    elif isinstance(menus, Mapping):
        menu_dict = {str(k): torch.as_tensor(v, dtype=torch.float32) for k, v in menus.items()}
    else:
        menu_dict = {}
        for m_name in menus:
            key = str(m_name)
            if key not in all_default_menus:
                raise KeyError(
                    f"Unknown header6 menu {key!r}; expected one of {tuple(all_default_menus.keys())}"
                )
            menu_dict[key] = all_default_menus[key]

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    w_masks = torch.as_tensor(wiring_masks, dtype=torch.bool)
    ti_mults = torch.as_tensor(ti_multipliers, dtype=torch.float32).reshape(-1)
    kp_v = torch.as_tensor(kp, dtype=torch.float32)
    ti_v = torch.as_tensor(ti_base, dtype=torch.float32)
    ord_t = _header6_target_offsets()
    largest_grid = max(menu_dict.values(), key=lambda g: int(g.shape[0]))
    nested = _check_nested_prefix_menus(menu_dict)

    batches = [
        build_mech(
            int(n_episodes),
            plants=[plant],
            seed=sd,
            dims="compact",
            nseg=1,
            canonical_order=False,
            permute_slots=False,
            quiet=True,
            add_delay=False,
            pace_range=(1.0, 1.0),
            fast_train=False,
            device=device,
        )
        for sd in seed_list
    ]

    def _run_manual_grid(src: ProcessBatch, grid: torch.Tensor) -> dict[str, Any]:
        dev = src.device
        dt = src.dtype
        b_n = int(src.n)
        n_a, n_b = int(w_masks.shape[0]), int(ti_mults.shape[0])
        n_reg = n_a * n_b
        n_ord = int(ord_t.shape[0])
        m_b, yi_b, yt_b, yl_b = _resolve_port_indices(
            src,
            units="physical",
            expected_nmv=len(HEADER6_MV_NAMES),
            mv_names=HEADER6_MV_NAMES,
            inner_pv_names=HEADER6_PV_NAMES,
            track_pv_names=HEADER6_PV_NAMES,
            limit_pv_names=HEADER6_PV_NAMES,
        )
        lo_b, hi_b = _resolve_pv_limits(src, yl_b, units="physical", obs_version="v3", pv_lo=pv_lo, pv_hi=pv_hi)
        kp_d = kp_v.to(device=dev, dtype=dt)
        ti_d = ti_v.to(device=dev, dtype=dt)
        wm_d = w_masks.to(device=dev, dtype=torch.bool)
        tim_d = ti_mults.to(device=dev, dtype=dt)
        ord_d = ord_t.to(device=dev, dtype=dt)
        grid_d = grid.to(device=dev, dtype=dt)

        costs: list[torch.Tensor] = []
        oks: list[torch.Tensor] = []
        mvs: list[torch.Tensor] = []
        trvs: list[torch.Tensor] = []
        parity_ok = True
        obs_ok = True
        cache: dict[int, tuple[Any, ...]] = {}
        for g in grid_d.split(max(1, int(chunk_size))):
            d = int(g.shape[0])
            if d not in cache:
                ids = torch.arange(b_n, device=dev, dtype=torch.long).repeat_interleave(n_reg * d)
                b_sub = src.select_units(ids)
                on = wm_d.repeat_interleave(n_b * d, dim=0).repeat(b_n, 1)
                Ti = ti_d[None, :] * tim_d.repeat_interleave(d).repeat(b_n * n_a)[:, None]
                cache[d] = (b_sub, m_b[ids], yi_b[ids], yt_b[ids], yl_b[ids], lo_b[ids], hi_b[ids], on, Ti)
            b_sub, m, yi, yt, yl, lo_l, hi_l, on, Ti = cache[d]
            s = reset(b_sub, calm=True)
            o = observe(b_sub, s, 0, units="physical", obs_version="v3", unpaired=False)
            x_in = o["cv_value"].gather(1, yi)
            x_tr = o["cv_value"].gather(1, yt)
            acc = o["mv_pos"].gather(1, m)
            tol_tr = o["cv_tol"].gather(1, yt)
            tol_l = o["cv_tol"].gather(1, yl)
            sl = o["mv_slew"].gather(1, m)
            ref = x_tr[:, None, :] + tol_tr[:, None, :] * ord_d[None, :, :]
            j = g.repeat(b_n * n_reg, 1)
            up = torch.minimum(
                torch.minimum(o["mv_hi"].gather(1, m) - acc, sl),
                kp_d[None, :] * (torch.minimum(hi_l, o["cv_hi"].gather(1, yi)) - x_in),
            ).clamp_min(0.0)
            dn = torch.maximum(
                torch.maximum(o["mv_lo"].gather(1, m) - acc, -sl),
                kp_d[None, :] * (torch.maximum(lo_l, o["cv_lo"].gather(1, yi)) - x_in),
            ).clamp_max(0.0)
            du = j * torch.where(j >= 0.0, up, -dn)
            hold = acc + du
            sp = x_in + du / kp_d[None, :]
            ok = torch.ones(b_sub.n, dtype=torch.bool, device=dev)
            cost = torch.zeros(b_sub.n, n_ord, dtype=torch.float64, device=dev)
            max_v = torch.zeros(b_sub.n, dtype=torch.float64, device=dev)
            trav = torch.zeros(b_sub.n, dtype=torch.float64, device=dev)
            act_buf = torch.zeros(b_sub.n, b_sub.nmv, dtype=dt, device=dev)
            for k in range(int(horizon)):
                u_prev = o["mv_pos"].gather(1, m)
                err = sp - o["cv_value"].gather(1, yi)
                raw = acc + kp_d[None, :] * err
                dest = hold if k == 0 else torch.where(on, raw, hold)
                a = ((dest - u_prev) / sl.clamp_min(1e-12)).clamp(-1.0, 1.0)
                s, res = step(b_sub, s, act_buf.zero_().scatter(1, m, a), k, calm=True, guard_mode=guard_mode)
                o = observe(b_sub, s, k + 1, units="physical", obs_version="v3", unpaired=False)
                x_tr_n = o["cv_value"].gather(1, yt)
                x_lim_n = o["cv_value"].gather(1, yl)
                u_next = o["mv_pos"].gather(1, m)
                if k == 0:
                    q = torch.cat((x_lim_n, u_next), dim=1).view(b_n, n_reg, d, -1)
                    sp_ok = bool((q == q[:, :1]).all().item())
                    parity_ok = parity_ok and sp_ok
                    if strict_invariants and not sp_ok:
                        raise AssertionError("First-tick parity invariant violated in manual reference")
                cv_h = bool(((o["cv_known"].gather(1, yl) > 0.0) & (o["cv_age"].gather(1, yl) == 0.0)).all().item())
                obs_ok = obs_ok and cv_h
                trav = trav + ((u_next - u_prev).abs() / sl.clamp_min(1e-12)).mean(dim=-1).to(torch.float64)
                acc = torch.where(
                    on & ((raw - u_next) * err <= 1e-5),
                    acc + kp_d[None, :] * o["dt"][:, None] * err / Ti,
                    acc,
                )
                viol_k = ((lo_l - x_lim_n).clamp_min(0.0) + (x_lim_n - hi_l).clamp_min(0.0)) / tol_l.clamp_min(1e-12)
                max_v = torch.maximum(max_v, viol_k.amax(dim=-1).to(torch.float64))
                ok = ok & ~(res.fail | res.trip | ((x_lim_n < lo_l - 1e-5) | (x_lim_n > hi_l + 1e-5)).any(dim=-1))
                cost = cost + (
                    (x_tr_n.to(torch.float64)[:, None, :] - ref.to(torch.float64))
                    / tol_tr.to(torch.float64).clamp_min(1e-12)[:, None, :]
                ).square().mean(dim=-1) / float(horizon)
            costs.append(cost.masked_fill(~ok[:, None], float("inf")).view(b_n, n_a, n_b, d, n_ord))
            oks.append(ok.view(b_n, n_a, n_b, d))
            mvs.append(max_v.view(b_n, n_a, n_b, d))
            trvs.append(trav.view(b_n, n_a, n_b, d))
        return {
            "cost": torch.cat(costs, dim=3),
            "ok": torch.cat(oks, dim=3),
            "max_viol": torch.cat(mvs, dim=3),
            "travel": torch.cat(trvs, dim=3),
            "first_tick_parity_ok": bool(parity_ok),
            "cv_known_all_ok": bool(obs_ok),
        }

    shared_runs = [_run_manual_grid(b, largest_grid) for b in batches] if nested is not None else None
    cells: list[AcceptanceCellMetrics] = []
    for m_name, g_m in menu_dict.items():
        runs = shared_runs if shared_runs is not None else [_run_manual_grid(b, g_m) for b in batches]
        assert runs is not None
        hold_c = [r["cost"][:, :, :, 0, :] for r in runs]
        hold_t = [r["travel"][:, :, :, 0] for r in runs]
        cells.append(
            _aggregate_stage1_cell(
                menu_name=m_name,
                n_actions=int(g_m.shape[0]),
                correction_ticks=(0,),
                stage1_list=runs,
                hold_cost_list=hold_c,
                hold_travel_list=hold_t,
                factor_a_name="wiring",
                factor_b_name="tuning",
            )
        )
    stab_kw = dict(stability_kwargs) if stability_kwargs is not None else {}
    stability = evaluate_acceptance_stability(cells, **stab_kw)
    cell_dicts = [c.to_dict() for c in cells]
    return {
        "schema": "hflash-wiring-acceptance/1.0",
        "plant": str(plant.name),
        "wired_execution": False,
        "reference_mode": "manual_pi_unwired",
        "horizon": int(horizon),
        "n_batches": len(batches),
        "n_episodes_total": int(sum(b.n for b in batches)),
        "seeds": seed_list,
        "n_episodes_per_seed": int(n_episodes),
        "menu_seed": int(menu_seed),
        "cells": cell_dicts,
        "by_cell": {f"{c.menu_name}__corr1": d for c, d in zip(cells, cell_dicts)},
        "stability": stability,
        "status": stability["status"],
        "ranking_stable": stability["ranking_stable"],
        "allow_training_mix_change": stability["allow_training_mix_change"],
    }


__all__ = [
    "HEADER6_DEFAULT_HORIZON",
    "HEADER6_DEFAULT_KP",
    "HEADER6_DEFAULT_MENU_SEED",
    "HEADER6_DEFAULT_SEEDS",
    "HEADER6_DEFAULT_TI",
    "HEADER6_DEFAULT_TI_MULTS",
    "HEADER6_DEFAULT_WIRINGS",
    "HEADER6_MENU_NAMES",
    "HEADER6_MV_NAMES",
    "HEADER6_PV_NAMES",
    "AcceptanceCellMetrics",
    "build_header6_action_menus",
    "evaluate_acceptance_stability",
    "evaluate_regime_acceptance",
    "run_header6_manual_pi_reference",
    "run_header6_wiring_sensitivity",
]
