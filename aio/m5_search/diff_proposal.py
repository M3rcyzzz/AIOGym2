"""Training-Only Belief-Averaged Short-Horizon Differentiable Hflash Local Gradient Candidate Refiner.

STRICT CONSTITUTIONAL ARTICLE 3 COMPLIANCE:
  1. 100% Training-Time Search Candidate Generation ONLY:
     - NEVER imported by `aio/m4/m5_controller.py` or any deploy runtime.
     - Adds ZERO deploy parameters/keys; 100% stripped at deploy.
  2. Strict POMDP Information Boundary (Zero Privileged Leakage):
     - Computes exact belief-averaged short-horizon gradients over the EXACT SAME
       public-history-consistent POMDP sister-plant belief set
       `(sister_batch_bw, sister_state_bw, belief_weights)` produced by
       `build_belief_sister_worlds` in `aio/m5_search/belief_forks.py`:
           J_belief(a_0) = sum_w belief_weights[b, w] * J_short(b, w, a_0)
     - Uses strictly frozen causal batches (`freeze_at(fork_tick)`) with FRESH
       domain-separated CRN search seeds (`assign_crn_search_seeds`) independent
       of `batch.seed` — ZERO future leakage!
     - Exact Zero Blind Leakage: on any symmetric blind plant (`w_0=0.5` with `+K`,
       `w_1=0.5` with `-K`, quiet zero-excitation history), `∇J(w_0) + ∇J(w_1) == 0`,
       yielding zero belief-averaged gradient and candidates identical to `a_orig`.
  3. Real Forward Hflash Adjudication:
     - Produces ONLY candidate proposals injected into the `K`-candidate pool
       (replacing tail random-noise slots). Every candidate is strictly adjudicated
       by the exact same real forward Hflash `H`-tick rollout (`_evaluate_candidates_over_mc`)
       for survival, trips, wiring, constraints, and non-smooth physics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Sequence

import torch

from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.obs_v2 import ObsV2State, build_obs_v2_from_public_obs
from aio.m5_search.belief_forks import assign_crn_search_seeds
from hflash.core.limits import command_bounds
from hflash.core.linear_kernel import (
    HUBER,
    LEV_STOP,
    _reference,
    compute_y_true,
    huber,
    valve_authority,
    valve_authority_deriv,
    valve_flow,
    valve_flow_deriv,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import BIG, FAULT_SLEW_DEGRADE, FAULT_STICK, ProcessBatch, SimState
from hflash.protocol.obs import unpermute_action
from hflash.wiring import (
    FALLBACK_FIELD_LOCAL_MANUAL,
    IN_FLIGHT_SINGLE,
    IN_FLIGHT_UNCONFIRMED,
    ROLE_OUTER_PI_SP,
    ZERO_DELTA_HOLD_LAST_SENT,
    ZERO_DELTA_NO_SEND,
    init_wiring_state,
)


@dataclass(frozen=True)
class DiffProposalConfig:
    """Configuration for training-only belief-averaged differentiable Hflash candidate proposal."""

    enabled: bool = False
    grad_horizon: int = 12
    n_grad_steps: int = 1
    step_scales: tuple[float, ...] = (0.15, 0.35, 0.65)
    shift_decay_rho: float = 0.85
    shift_len: int = 12
    gamma: float = 0.985
    cost_field: str = "loss"
    grad_tol: float = 1e-4
    norm_mode: Literal["signed_rms", "rms", "linf"] = "signed_rms"
    use_policy_continuation: bool = False
    multi_knot: bool = False
    knot_edges: tuple[int, ...] = (0, 2, 4, 8, 12)
    shared_path_steps: int = 3
    per_mv_partial_prior: bool = True
    calm_guard: bool = False
    calm_guard_q_thresh: float = 0.05


@dataclass
class DiffProposalResult:
    """Structured result returned by belief-averaged differentiable Hflash proposal.

    Attributes:
        cand_actions: `(B, K_diff, nmv)` `t=0` public actions (strictly auth-masked & rail-clipped).
        cand_macro: `(B, K_diff, L_macro, nmv)` backward-compatible macro-horizon action tensor
            (`cand_macro[:, :, 0, :] == cand_actions`).
        cand_plans: `(B, K_diff, L_plan, nmv)` full multi-knot lead-lag action sequences when
            `multi_knot=True`, else `None`.
        cand_plan_deltas: `(B, K_diff, L_plan, nmv)` per-tick action deltas relative to nominal
            plan when `multi_knot=True`, else `None`.
        cand_knots: `(B, K_diff, K_knots, nmv)` optimized knot deltas when `multi_knot=True`, else `None`.
        knot_edges: `tuple[int, ...]` knot edge boundaries when `multi_knot=True`, else `None`.
        grad: Initial belief-averaged gradient `(B, nmv)` (single-param) or `(B, K_knots, nmv)` (multi-knot).
        valid_unit_mask: `(B,)` bool mask of differentiable linear units.
        active_grad_mask: `(B,)` bool mask of units with non-trivial gradient (`> grad_tol`).
        cand_labels: `tuple[str, ...]` of length `K_diff`.
        step_scales: `tuple[float, ...]` of length `K_diff`.
    """

    cand_actions: torch.Tensor
    cand_macro: torch.Tensor
    cand_plans: Optional[torch.Tensor]
    cand_plan_deltas: Optional[torch.Tensor]
    cand_knots: Optional[torch.Tensor]
    knot_edges: Optional[tuple[int, ...]]
    grad: torch.Tensor
    valid_unit_mask: torch.Tensor
    active_grad_mask: torch.Tensor
    cand_labels: tuple[str, ...]
    step_scales: tuple[float, ...]


def is_differentiable_batch(batch: ProcessBatch) -> bool:
    """Return True iff `batch` contains differentiable linear (unwired or wired) plant dynamics.

    Supports both unwired linear plants and wired linear plants (`wiring_spec is not None`,
    across `direct_actuator`, `built_in_sp`, and `outer_pi_sp` roles). Pure mechanistic ODE/DAE
    batches (`_has_all_mech is True` or missing `"K"` layout) cleanly return False so search
    falls back to standard black-box candidates with zero crash and zero overhead.
    """
    if "K" not in batch.lay:
        return False
    if batch._has_all_mech is True:
        return False
    if batch.mech_groups and "mrow" in batch.c:
        # Differentiable iff at least one unit has zero mechanistic rows
        has_linear_unit = bool(((batch.c["mrow"] <= 0).all(dim=-1)).any().item())
        return has_linear_unit
    return True


def _linear_unit_mask(batch_bw: ProcessBatch, n_units: int, n_worlds: int) -> torch.Tensor:
    """Return `(B,)` bool mask of units whose rows are 100% linear (non-mechanistic)."""
    dev = batch_bw.device
    if not batch_bw.mech_groups or "mrow" not in batch_bw.c:
        return torch.ones((n_units,), device=dev, dtype=torch.bool)
    lin_bw = (batch_bw.c["mrow"] <= 0).all(dim=-1)  # (B*W,)
    return lin_bw.view(n_units, n_worlds).all(dim=1)


def _unpermute_action_diff(action_pub: torch.Tensor, batch: ProcessBatch) -> torch.Tensor:
    """Differentiable public -> canonical MV permutation matching `hflash.core.step._step_unwired`."""
    if batch.mv_perm is None:
        return action_pub
    inv = batch._mv_perm_inv
    if inv is not None:
        inv_d = inv.to(device=action_pub.device, dtype=torch.long)
        return action_pub.index_select(-1, inv_d) if inv_d.ndim == 1 else torch.gather(action_pub, -1, inv_d)
    return unpermute_action(action_pub, batch.mv_perm)


def _clip_t0_with_public_obs(
    obs_fork: Optional[Mapping[str, Any]],
    cand_t0: torch.Tensor,
    auth_f: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Apply strict public write-auth & rail-box clipping to `(B, N_prop, M)` actions at `t_f`."""
    clamped = cand_t0.clamp(-1.0, 1.0) * auth_f[:, None, :]
    if obs_fork is None:
        return clamped
    b, n_prop, m = clamped.shape
    obs_rep: dict[str, Any] = {}
    for key, val in obs_fork.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == b:
            obs_rep[key] = val.repeat_interleave(n_prop, dim=0)
        else:
            obs_rep[key] = val
    _auth, clipped = compute_public_write_auth_and_clip(
        obs_rep,
        clamped.reshape(b * n_prop, m),
        device=device,
        unbatched=False,
    )
    return clipped.reshape(b, n_prop, m).clamp(-1.0, 1.0) * auth_f[:, None, :]


def _normalize_gradient_direction(
    grad: torch.Tensor,
    auth_f: torch.Tensor,
    *,
    norm_mode: Literal["signed_rms", "rms", "linf"] = "signed_rms",
    grad_tol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw `(B, M)` belief-averaged gradient to bounded descent direction `(B, M)`.

    Guarantees:
      - Exact zero direction on units whose gradient RMS / norm is `<= grad_tol`
        (eliminating floating-point roundoff amplification on symmetric blind plants!).
      - Exact zero on non-writable MVs (`auth_f == 0`).
      - Exact zero on individual MVs with `grad == 0` (e.g., unknown MVs in partial-prior plants).
    """
    g = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0) * auth_f
    n_act = auth_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    rms = torch.sqrt((g * g).sum(dim=-1, keepdim=True) / n_act)
    g_inf = g.abs().amax(dim=-1, keepdim=True)
    tol = max(float(grad_tol), 1e-12)

    if norm_mode == "signed_rms":
        active = (rms > tol) & (g_inf > tol)
        d = torch.where(active, -torch.tanh(g / rms.clamp_min(1e-8)), torch.zeros_like(g))
    elif norm_mode == "linf":
        active = g_inf > tol
        d = torch.where(active, -g / g_inf.clamp_min(1e-8), torch.zeros_like(g))
    else:
        # "rms"
        active = rms > tol
        d = torch.where(active, -g / rms.clamp_min(1e-8), torch.zeros_like(g))

    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0) * auth_f
    return d, active.squeeze(-1)


def _validate_knot_edges(knot_edges: Sequence[int]) -> tuple[int, ...]:
    """Validate strictly increasing knot boundaries starting at 0."""
    edges = tuple(int(e) for e in knot_edges)
    if len(edges) < 2 or edges[0] != 0:
        raise ValueError(f"knot_edges must start at 0 and have >= 2 boundaries, got {knot_edges!r}")
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            raise ValueError(f"knot_edges must be strictly increasing, got {knot_edges!r}")
    return edges


def _knot_tick_mapping(knot_edges: tuple[int, ...]) -> tuple[list[int], list[int], int]:
    """Return `(tick_to_knot, knot_dts, plan_len)` for piecewise-constant knot boundaries."""
    tick_to_knot: list[int] = []
    knot_dts: list[int] = []
    for k in range(len(knot_edges) - 1):
        dt_k = knot_edges[k + 1] - knot_edges[k]
        knot_dts.append(dt_k)
        tick_to_knot.extend([k] * dt_k)
    return tick_to_knot, knot_dts, int(knot_edges[-1])


def _expand_knots_to_plan(knots: torch.Tensor, knot_edges: tuple[int, ...]) -> torch.Tensor:
    """Piecewise-constantly expand `(..., K_knots, M)` knots to `(..., L_plan, M)` per-tick deltas."""
    dts = torch.tensor(
        [knot_edges[k + 1] - knot_edges[k] for k in range(len(knot_edges) - 1)],
        device=knots.device,
        dtype=torch.long,
    )
    return torch.repeat_interleave(knots, repeats=dts, dim=-2)


def _compute_per_mv_exec_len_b(
    grad_batch: ProcessBatch,
    *,
    n_units: int,
    n_worlds: int,
    plan_len: int,
    exec_len_b: Optional[torch.Tensor],
    per_mv_partial_prior: bool,
) -> torch.Tensor:
    """Compute `(B, M)` public-MV execution lengths supporting per-MV partial-prior horizons.

    When `exec_len_b` is `None`, every MV gets full `plan_len` ticks (on partial-prior or blind
    units, unknown unexcited MVs naturally cancel to exact `0.000` gradient across all knots via
    FP64 belief averaging!). When `exec_len_b` is provided (e.g. `1` on units with non-zero belief
    entropy) and `per_mv_partial_prior=True`, any unit with a MIX of world-agreeing (known-prior)
    and world-disagreeing (unknown-prior) MVs grants full `plan_len` to its known MVs while
    preserving `exec_len_b` on its unknown MVs. Fully-known (`W==1` or all agree) and fully-blind
    (none agree) units strictly respect `exec_len_b`.
    """
    b = int(n_units)
    w = int(n_worlds)
    m = int(grad_batch.nmv)
    dev = grad_batch.device
    if exec_len_b is None:
        return torch.full((b, m), int(plan_len), device=dev, dtype=torch.long)

    base_b = exec_len_b.detach().to(device=dev, dtype=torch.long).reshape(b).clamp(1, int(plan_len))
    eff_len_b_mv = base_b[:, None].expand(b, m).clone()
    if not per_mv_partial_prior or w < 2 or "K" not in grad_batch.lay or m == 0:
        return eff_len_b_mv

    k_s, k_e, k_sh = grad_batch.lay["K"]
    ncv, nu = int(k_sh[0]), int(k_sh[1])
    K_mv = grad_batch.P[:, 0, k_s:k_e].detach().view(b, w, ncv, nu)[:, :, :, :m]
    # Purely public-prior/public-excitation-determined agreement across sister worlds;
    # 100% symmetric under swapping worlds (+K <-> -K)!
    mv_agree_canon = (K_mv - K_mv[:, :1, :, :]).abs().amax(dim=(1, 2)) <= 1e-6  # (B, M) bool
    if grad_batch.mv_perm is not None:
        mp_d = grad_batch.mv_perm.to(device=dev, dtype=torch.long)
        if mp_d.ndim == 1:
            mv_agree_pub = mv_agree_canon.index_select(-1, mp_d)
        else:
            # grad_batch has shape B*W; take first world per unit (mv_perm is identical across worlds)
            mp_b = mp_d.view(b, w, m)[:, 0, :]
            mv_agree_pub = torch.gather(mv_agree_canon, -1, mp_b)
    else:
        mv_agree_pub = mv_agree_canon

    is_partial_unit = mv_agree_pub.any(dim=-1) & (~mv_agree_pub).any(dim=-1)  # (B,)
    full_plan = torch.full_like(eff_len_b_mv, int(plan_len))
    return torch.where(is_partial_unit[:, None] & mv_agree_pub, full_plan, eff_len_b_mv)


def _normalize_knot_gradient_direction(
    grad_knots: torch.Tensor,
    dt_eff_bkm: torch.Tensor,
    knot_valid_bkm: torch.Tensor,
    *,
    norm_mode: Literal["signed_rms", "rms", "linf"] = "signed_rms",
    grad_tol: float = 1e-4,
    ref_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw `(B, K_knots, M)` knot gradients to bounded descent direction `(B, K_knots, M)`.

    Applies L2-Riesz knot-duration scaling `g_k / sqrt(dt_k)` followed by GLOBAL per-unit
    `(K_knots, M)` RMS / L-inf normalization (NEVER independent per-knot normalization, so
    invisible knots and unknown unexcited MVs stay at exact `0.0` with zero noise amplification!).
    """
    valid_f = knot_valid_bkm.to(device=grad_knots.device, dtype=grad_knots.dtype)
    g = torch.nan_to_num(grad_knots, nan=0.0, posinf=0.0, neginf=0.0) * valid_f
    dt_f = dt_eff_bkm.to(device=grad_knots.device, dtype=grad_knots.dtype).clamp_min(1.0)
    g_riesz = torch.where(knot_valid_bkm, g / torch.sqrt(dt_f), torch.zeros_like(g))

    n_act = valid_f.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)  # (B, 1, 1)
    rms = torch.sqrt((g_riesz * g_riesz).sum(dim=(-2, -1), keepdim=True) / n_act)  # (B, 1, 1)
    g_inf = g_riesz.abs().amax(dim=(-2, -1), keepdim=True)  # (B, 1, 1)
    tol = max(float(grad_tol), 1e-12)

    if norm_mode == "signed_rms":
        active = (rms > tol) & (g_inf > tol)
        denom = rms if ref_scale is None else torch.maximum(rms, 0.25 * ref_scale)
        d = torch.where(active, -torch.tanh(g_riesz / denom.clamp_min(1e-8)), torch.zeros_like(g_riesz))
        scale_out = rms
    elif norm_mode == "linf":
        active = g_inf > tol
        denom = g_inf if ref_scale is None else torch.maximum(g_inf, 0.25 * ref_scale)
        d = torch.where(active, -g_riesz / denom.clamp_min(1e-8), torch.zeros_like(g_riesz))
        scale_out = g_inf
    else:
        active = rms > tol
        denom = rms if ref_scale is None else torch.maximum(rms, 0.25 * ref_scale)
        d = torch.where(active, -g_riesz / denom.clamp_min(1e-8), torch.zeros_like(g_riesz))
        scale_out = rms

    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0) * valid_f
    return d, active.squeeze(-1).squeeze(-1), scale_out


def _prepare_causal_grad_batch(
    sister_batch_bw: ProcessBatch,
    *,
    n_units: int,
    n_worlds: int,
    fork_tick: int,
    search_seed: int,
    resample_future_disturbances: bool,
) -> ProcessBatch:
    """Build a strictly causal frozen copy of `sister_batch_bw` with fresh CRN search seeds."""
    grad_batch = sister_batch_bw.freeze_at(int(fork_tick))
    if grad_batch.faults is not None and not bool(grad_batch.faults.active.any().item()):
        grad_batch.faults = None
    if resample_future_disturbances:
        assign_crn_search_seeds(
            grad_batch,
            n_units=int(n_units),
            group_size=int(n_worlds),
            search_seed=int(search_seed),
        )
    return grad_batch


@torch.no_grad()
def _compute_calm_hold_mask(
    *,
    grad_batch: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    n_units: int,
    n_worlds: int,
    fork_tick: int,
    grad_horizon: int,
    gamma: float,
    cost_field: str,
    guard_mode: str,
    calm: bool,
    calm_q_thresh: float,
    out_dev: torch.device,
) -> torch.Tensor:
    """Detect strictly calm units (`(B,)` bool) that survive with belief-averaged zero-action cost <= `calm_q_thresh`.

    100% Art. 3 compliant: evaluated over the exact frozen causal `grad_batch` and belief worlds
    `(sister_state_bw, belief_weights)` under `a == 0` (exact `(+K, -K)` symmetry on blind plants).
    """
    b = int(n_units)
    w = int(n_worlds)
    bw = b * w
    sim_dev = grad_batch.device
    st_h = sister_state_bw.clone()
    zero_a = torch.zeros((bw, int(grad_batch.nmv)), device=sim_dev, dtype=grad_batch.dtype)
    had_ev = (st_h.fail | st_h.tripped).to(device=sim_dev, dtype=torch.bool)
    rc = torch.zeros((bw,), device=sim_dev, dtype=torch.float64)
    zero_f64 = torch.zeros((bw,), device=sim_dev, dtype=torch.float64)
    disc = 1.0

    for j in range(max(1, int(grad_horizon))):
        k_sim = int(fork_tick) + j
        st_h, out_j = hflash_step(
            grad_batch,
            st_h,
            zero_a,
            k_sim,
            guard_mode=guard_mode,  # type: ignore[arg-type]
            calm=calm,
            unpermute=True,
        )
        raw_m = out_j.loss if cost_field == "loss" else out_j.cost
        nf = ~torch.isfinite(raw_m)
        ev_j = (out_j.fail | out_j.trip | nf).to(device=sim_dev, dtype=torch.bool)
        live_j = (~had_ev) & (~ev_j)
        had_ev = had_ev | ev_j
        step_c = (
            raw_m.to(device=sim_dev, dtype=torch.float64)
            .nan_to_num(nan=1e9, posinf=1e9, neginf=0.0)
            .clamp_min(0.0)
        )
        rc = rc + torch.where(live_j, disc * step_c, zero_f64)
        disc *= float(gamma)

    bw_w = belief_weights.detach().to(device=sim_dev, dtype=torch.float64)  # (B, W)
    q_hold = (bw_w * rc.view(b, w)).sum(dim=1)  # (B,)
    surv_prob = (bw_w * (~had_ev).to(dtype=torch.float64).view(b, w)).sum(dim=1)
    is_calm = (surv_prob >= (1.0 - 0.05)) & (q_hold <= float(calm_q_thresh))
    return is_calm.to(device=out_dev, dtype=torch.bool)


def _apply_calm_guard_to_result(
    res: DiffProposalResult,
    calm_mask_b: torch.Tensor,
) -> DiffProposalResult:
    """Zero out diff proposals & clear `active_grad_mask` strictly on calm-guarded units."""
    if not bool(calm_mask_b.any().item()):
        return res
    cm = calm_mask_b.to(device=res.cand_actions.device, dtype=torch.bool)
    cand_actions = torch.where(cm[:, None, None], torch.zeros_like(res.cand_actions), res.cand_actions).contiguous()
    cand_macro = torch.where(cm[:, None, None, None], torch.zeros_like(res.cand_macro), res.cand_macro).contiguous()
    cand_plans = (
        None
        if res.cand_plans is None
        else torch.where(cm[:, None, None, None], torch.zeros_like(res.cand_plans), res.cand_plans).contiguous()
    )
    cand_plan_deltas = (
        None
        if res.cand_plan_deltas is None
        else torch.where(
            cm[:, None, None, None], torch.zeros_like(res.cand_plan_deltas), res.cand_plan_deltas
        ).contiguous()
    )
    cand_knots = (
        None
        if res.cand_knots is None
        else torch.where(cm[:, None, None, None], torch.zeros_like(res.cand_knots), res.cand_knots).contiguous()
    )
    g_cm = cm.view((cm.shape[0],) + (1,) * (res.grad.ndim - 1))
    grad = torch.where(g_cm, torch.zeros_like(res.grad), res.grad).contiguous()
    active_grad_mask = (res.active_grad_mask & (~cm)).contiguous()
    return DiffProposalResult(
        cand_actions=cand_actions,
        cand_macro=cand_macro,
        cand_plans=cand_plans,
        cand_plan_deltas=cand_plan_deltas,
        cand_knots=cand_knots,
        knot_edges=res.knot_edges,
        grad=grad,
        valid_unit_mask=res.valid_unit_mask,
        active_grad_mask=active_grad_mask,
        cand_labels=res.cand_labels,
        step_scales=res.step_scales,
    )


@torch.no_grad()
def _collect_nominal_causal_context(
    *,
    grad_batch: ProcessBatch,
    sister_state_bw: SimState,
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    n_units: int,
    n_worlds: int,
    fork_tick: int,
    grad_horizon: int,
    guard_mode: str,
    calm: bool,
    unpaired_obs: bool,
    use_policy_continuation: bool,
    policy: Optional[Any],
    obs_state: Optional[ObsV2State],
    m5_state: Optional[Any],
    prev_req: Optional[torch.Tensor],
    prior: Optional[torch.Tensor],
    dt: Optional[torch.Tensor],
    out_dev: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Run one fast `B * W` no-grad causal rollout to collect detached continuation & exogenous terms."""
    b = int(n_units)
    w = int(n_worlds)
    bw = b * w
    sim_dev = grad_batch.device
    phys_dtype = sister_state_bw.u.dtype if sister_state_bw.u.dtype in (torch.float32, torch.float64) else torch.float32

    seg0 = torch.zeros((bw,), dtype=torch.long, device=sim_dev)
    P = grad_batch.params(seg0, int(fork_tick))
    t = grad_batch.task(seg0, int(fork_tick))
    c, dmax = grad_batch.c, grad_batch.dmax

    st_nom = sister_state_bw.clone()
    is_wired = grad_batch.wiring_spec is not None
    if is_wired and st_nom.wiring_state is None:
        st_nom = st_nom.replace(wiring_state=init_wiring_state(grad_batch, st_nom))
    a_orig_bw = a_orig.detach().to(device=out_dev, dtype=torch.float32).repeat_interleave(w, dim=0)
    auth_bw_static = auth_mask.detach().to(device=out_dev, dtype=torch.float32).repeat_interleave(w, dim=0)

    can_roll_policy = (
        bool(use_policy_continuation)
        and policy is not None
        and obs_state is not None
        and m5_state is not None
        and prev_req is not None
        and prior is not None
        and dt is not None
    )

    if can_roll_policy:
        idx_b = torch.arange(b, device=out_dev, dtype=torch.long).repeat_interleave(w)
        obs_st = ObsV2State(
            prev_cv=obs_state.prev_cv[idx_b].detach().clone(),
            prev_cv_valid=obs_state.prev_cv_valid[idx_b].detach().clone(),
            prev_ref=obs_state.prev_ref[idx_b].detach().clone(),
            prev_dy_tol=obs_state.prev_dy_tol[idx_b].detach().clone(),
            prev_dy_valid=obs_state.prev_dy_valid[idx_b].detach().clone(),
            flat_run=obs_state.flat_run[idx_b].detach().clone(),
            prev_mv_acc=obs_state.prev_mv_acc[idx_b].detach().clone(),
            prev_mv_valid=obs_state.prev_mv_valid[idx_b].detach().clone(),
            act_slip_ema=obs_state.act_slip_ema[idx_b].detach().clone(),
        )
        m5_st = m5_state.detach().index_select(idx_b, dim=0).clone()
        m5_st.cached_edge_proj = None
        prev_r = prev_req[idx_b].detach().clone()
        prior_bw = prior[idx_b].detach().clone()
        dt_bw = dt[idx_b].detach().clone()
    else:
        obs_st = None
        m5_st = None
        prev_r = None
        prior_bw = None
        dt_bw = None

    mu_det_list: list[torch.Tensor] = []
    auth_pub_list: list[torch.Tensor] = []
    exog_list: list[dict[str, torch.Tensor]] = []

    for j in range(grad_horizon):
        k_sim = int(fork_tick) + j
        alive_pre = (~(st_nom.fail | st_nom.tripped)).to(device=sim_dev)

        if can_roll_policy:
            assert obs_st is not None and m5_st is not None and prev_r is not None
            assert prior_bw is not None and dt_bw is not None and policy is not None
            obs_t = hflash_observe(grad_batch, st_nom, k_sim, units="normalized", unpaired=unpaired_obs)
            obs_v2_t, obs_st = build_obs_v2_from_public_obs(
                obs_t, mv_req=prev_r, state=obs_st, units="normalized", device=out_dev
            )
            mu_t, _ls_t, m5_st = policy.step_act(obs_v2_t, prior_bw, dt_bw, m5_st)
            mu_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            a_nom = a_orig_bw if j == 0 else mu_f
            auth_j, clipped_j = compute_public_write_auth_and_clip(
                obs_t, a_nom, device=out_dev, unbatched=False
            )
            exec_j = clipped_j * alive_pre.to(device=out_dev)[:, None].float()
            prev_r = exec_j
        else:
            mu_f = a_orig_bw
            auth_j = auth_bw_static
            exec_j = (a_orig_bw * auth_bw_static) * alive_pre.to(device=out_dev)[:, None].float()

        if is_wired:
            ws_pre = st_nom.wiring_state
            if ws_pre is None:
                ws_pre = init_wiring_state(grad_batch, st_nom)
            w_rem_pre = ws_pre.remote_auth.detach().to(device=sim_dev, dtype=torch.bool)
            w_man_pre = ws_pre.local_manual.detach().to(device=sim_dev, dtype=torch.bool)
            w_ep_pre = ws_pre.auth_epoch.detach().to(device=sim_dev, dtype=torch.long)
            w_tag_pre = ws_pre.active_write_tag_id.detach().to(device=sim_dev, dtype=torch.long)
        else:
            w_rem_pre = None
            w_man_pre = None
            w_ep_pre = None
            w_tag_pre = None

        st_next, out_j = hflash_step(
            grad_batch,
            st_nom,
            exec_j.to(device=sim_dev, dtype=grad_batch.dtype),
            k_sim,
            guard_mode=guard_mode,  # type: ignore[arg-type]
            calm=calm,
            unpermute=True,
        )
        rref_j = _reference(st_nom, P, st_next.phi, c, t, dmax)[-1]

        mu_det_list.append(mu_f.detach().to(device=sim_dev, dtype=phys_dtype))
        auth_pub_list.append(auth_j.detach().to(device=sim_dev, dtype=phys_dtype))
        ex_dict: dict[str, torch.Tensor] = {
            "d": st_next.d.detach().to(dtype=phys_dtype),
            "od": st_next.od.detach().to(dtype=phys_dtype),
            "phi": st_next.phi.detach().to(dtype=phys_dtype),
            "ref": out_j.ref.detach().to(dtype=phys_dtype),
            "alo": out_j.alo.detach().to(dtype=phys_dtype),
            "ahi": out_j.ahi.detach().to(dtype=phys_dtype),
            "zlo": out_j.zlo.detach().to(dtype=phys_dtype),
            "zhi": out_j.zhi.detach().to(dtype=phys_dtype),
            "rref": rref_j.detach().to(dtype=phys_dtype),
            "alive": alive_pre.to(dtype=phys_dtype),
        }
        if is_wired:
            assert (
                w_rem_pre is not None
                and w_man_pre is not None
                and w_ep_pre is not None
                and w_tag_pre is not None
            )
            ex_dict["w_remote_auth"] = w_rem_pre
            ex_dict["w_local_manual"] = w_man_pre
            ex_dict["w_auth_epoch"] = w_ep_pre
            ex_dict["w_active_tag"] = w_tag_pre
        exog_list.append(ex_dict)
        st_nom = st_next

    return mu_det_list, auth_pub_list, exog_list


def _differentiable_belief_grad_at(
    *,
    a0_point: torch.Tensor,
    a_orig_point: torch.Tensor,
    grad_batch: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    mu_det_list: list[torch.Tensor],
    auth_pub_list: list[torch.Tensor],
    exog_list: list[dict[str, torch.Tensor]],
    linear_mask_b: torch.Tensor,
    fork_tick: int,
    grad_horizon: int,
    shift_decay_rho: float,
    shift_len: int,
    persistent_shift: bool,
    macro_len: int,
    exec_len_b: Optional[torch.Tensor],
    gamma: float,
    cost_field: str,
    out_dev: torch.device,
    delta_knots_point: Optional[torch.Tensor] = None,
    knot_edges: Optional[tuple[int, ...]] = None,
    eff_len_bw_mv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact belief-averaged gradient wrt `a_0` (`(B, M)`) or `delta_knots` (`(B, K_knots, M)`).

    Supports both unwired linear plants and compiled wired linear plants (`ROLE_DIRECT_ACTUATOR`,
    `ROLE_BUILT_IN_SP`, and `ROLE_OUTER_PI_SP` with inner PI, anti-windup, delayed command queue,
    write-period gate, affine write scale/offset, `[sp_lo, sp_hi]` limits, and 1D/2D `mv_perm`).
    """
    b, m = a0_point.shape
    w = int(belief_weights.shape[1])
    bw = b * w
    sim_dev = grad_batch.device
    phys_dtype = sister_state_bw.u.dtype if sister_state_bw.u.dtype in (torch.float32, torch.float64) else torch.float32
    dev_type = sim_dev.type if sim_dev.type in ("cuda", "cpu", "mps", "xpu", "hpu") else "cpu"

    is_multi_knot = delta_knots_point is not None and knot_edges is not None
    if is_multi_knot:
        assert knot_edges is not None and delta_knots_point is not None
        edges_valid = _validate_knot_edges(knot_edges)
        tick_to_knot, _knot_dts, plan_len = _knot_tick_mapping(edges_valid)
        k_knots = len(edges_valid) - 1
    else:
        tick_to_knot = []
        plan_len = 0
        k_knots = 0

    ncv, nmv, nd, _nq, ndq, nu = grad_batch.dims
    c, dmax = grad_batch.c, grad_batch.dmax
    seg0 = torch.zeros((bw,), dtype=torch.long, device=sim_dev)
    P = grad_batch.params(seg0, int(fork_tick))
    t = grad_batch.task(seg0, int(fork_tick))

    bias = (P["bias"] if "bias" in P else c["bias"]).to(dtype=phys_dtype)
    mvm = c["mvm"].to(dtype=phys_dtype)
    mvm_b = mvm > 0
    mvf = c.get("mvf", mvm).to(dtype=phys_dtype)
    sl_nom = c["slew"].to(dtype=phys_dtype)
    sl_nom_safe = sl_nom.clamp_min(1e-12)
    band = c["bandf"].to(dtype=phys_dtype).clamp_min(1e-12)
    n_row = (c["trk"] + c["zon"]).sum(dim=-1).clamp_min(1.0).to(dtype=phys_dtype)
    rst = c["rst"] > 0
    integ_mask = c["integ"] > 0
    nlag = c["nlag"]
    tint_safe = c["tint"].to(dtype=phys_dtype).clamp_min(1e-12)
    cr = torch.stack((P["c0r"], P["c1r"]), dim=-1).to(dtype=phys_dtype)
    ci = torch.stack((P["c0i"], P["c1i"]), dim=-1).to(dtype=phys_dtype)
    K_mat = P["K"].to(dtype=phys_dtype)
    tlag_safe = P["tlag"].to(dtype=phys_dtype).clamp_min(1e-12)
    aa = c["aa"].to(dtype=phys_dtype)
    gam_v = P["gam"].to(dtype=phys_dtype)
    fs_base = P["fs"].to(dtype=phys_dtype)
    fd_base = P["fd"].to(dtype=phys_dtype)
    has_c_seat = "c_seat" in c
    c_seat = c["c_seat"].to(dtype=phys_dtype) if has_c_seat else None
    has_mv_auth = ("mv_gain" in P) and ("q_anchor" in c)
    q_anchor = c["q_anchor"].to(dtype=phys_dtype) if has_mv_auth else None
    mv_gain = P["mv_gain"].to(dtype=phys_dtype) if has_mv_auth else None

    # Static frozen-horizon fault & capability bounds (batch is already frozen at fork_tick)
    fault = grad_batch.faults
    slew_mult: Optional[torch.Tensor] = None
    stick_mv: Optional[torch.Tensor] = None
    if fault is not None and fault.n_slots > 0:
        on = fault.active & (int(fork_tick) >= fault.k0) & (int(fork_tick) < fault.k0 + fault.dur)
        is_slew = (on & (fault.kind == FAULT_SLEW_DEGRADE))[:, :, None] & fault.mv_mask
        slew_mult = torch.where(
            is_slew,
            fault.param[:, :, None].to(dtype=phys_dtype).clamp(1e-3, 1.0),
            torch.ones_like(is_slew, dtype=phys_dtype),
        ).amin(dim=1)
        stick_mv = ((on & (fault.kind == FAULT_STICK))[:, :, None] & fault.mv_mask).any(dim=1)

    sl_eff = sl_nom * slew_mult if slew_mult is not None else sl_nom
    ulo_raw = t["ulo"].to(dtype=phys_dtype)
    uhi_raw = t["uhi"].to(dtype=phys_dtype)
    ulo_eff = ulo_raw
    uhi_eff = uhi_raw
    cap = grad_batch.cap
    cap_on: Optional[torch.Tensor] = None
    if cap is not None:
        cap_on = cap.active_at(int(fork_tick))
        nar = cap_on & cap.narrow_lim[:, None]
        ulo_eff, uhi_eff, _ = command_bounds(ulo_eff, uhi_eff, cap, nar, nar)

    can_move = mvm if stick_mv is None else (mvm * (~stick_mv).to(dtype=phys_dtype))
    base_len = max(1, int(shift_len)) if persistent_shift else max(1, int(macro_len))
    if exec_len_b is not None:
        eff_len_b = exec_len_b.detach().to(device=sim_dev, dtype=torch.long).reshape(b).clamp(1, base_len)
        eff_len_bw = eff_len_b.repeat_interleave(w)[:, None]  # (bw, 1)
    else:
        eff_len_bw = torch.full((bw, 1), base_len, device=sim_dev, dtype=torch.long)
    if is_multi_knot:
        if eff_len_bw_mv is not None:
            eff_len_mv = eff_len_bw_mv.detach().to(device=sim_dev, dtype=torch.long)
        elif exec_len_b is not None:
            eff_len_mv = (
                exec_len_b.detach()
                .to(device=sim_dev, dtype=torch.long)
                .reshape(b)
                .clamp(1, plan_len)
                .repeat_interleave(w)[:, None]
                .expand(bw, m)
            )
        else:
            eff_len_mv = torch.full((bw, m), plan_len, device=sim_dev, dtype=torch.long)
    else:
        eff_len_mv = eff_len_bw
    rho = float(shift_decay_rho)

    # Wired protocol setup (zero overhead on unwired batches)
    is_wired = grad_batch.wiring_spec is not None
    if is_wired:
        assert grad_batch.wiring_spec is not None
        w_spec = grad_batch.wiring_spec.to(sim_dev, phys_dtype)
        ws0 = sister_state_bw.wiring_state
        if ws0 is None:
            ws0 = init_wiring_state(grad_batch, sister_state_bw)
        is_outer = (w_spec.role_id == ROLE_OUTER_PI_SP) & mvm_b
        w_gid_active = torch.where(mvm_b, w_spec.linked_group_id, torch.full_like(w_spec.linked_group_id, -1))
        period_ticks = w_spec.period_ticks.clamp_min(1)
        delay_ticks = w_spec.delay_ticks
        write_offset = w_spec.write_offset.to(dtype=phys_dtype)
        write_scale = w_spec.write_scale.to(dtype=phys_dtype)
        write_scale_safe = write_scale.clamp_min(1e-12)
        drv_lo = write_offset
        drv_hi = write_offset + write_scale
        step_eng = sl_nom * write_scale
        has_sp_lo = w_spec.has_sp_lo
        sp_lo = w_spec.sp_lo.to(dtype=phys_dtype)
        has_sp_hi = w_spec.has_sp_hi
        sp_hi = w_spec.sp_hi.to(dtype=phys_dtype)
        lo_lim = torch.where(has_sp_lo, sp_lo, torch.full_like(drv_lo, -1e30))
        hi_lim = torch.where(has_sp_hi, sp_hi, torch.full_like(drv_hi, 1e30))
        lo_lim = torch.where(~is_outer, torch.maximum(lo_lim, drv_lo), lo_lim)
        hi_lim = torch.where(~is_outer, torch.minimum(hi_lim, drv_hi), hi_lim)
        wp_movable = mvm_b & ((hi_lim - lo_lim) > 1e-9 * step_eng.clamp_min(1e-12))
        wp_movable_f = wp_movable.to(dtype=phys_dtype)

        kp = w_spec.kp.to(dtype=phys_dtype)
        ti_safe = w_spec.ti.to(dtype=phys_dtype).clamp_min(1e-9)
        ki = kp / ti_safe
        anti_windup = w_spec.anti_windup
        pv_idx_safe = w_spec.inner_pv_idx.clamp(0, max(ncv - 1, 0))
        dt_s = c["dt"].to(device=sim_dev, dtype=phys_dtype)[:, None]
        u_lo_pi = ulo_raw.clamp(0.0, 1.0)
        u_hi_pi = uhi_raw.clamp(0.0, 1.0)
        ack_to_raw = w_spec.ack_timeout_ticks
        has_explicit_to = ack_to_raw >= 0
        unconf_mask = w_spec.in_flight_policy_id == IN_FLIGHT_UNCONFIRMED
        use_last_sent_base = w_spec.zero_delta_policy_id == ZERO_DELTA_HOLD_LAST_SENT
        is_no_send_pol = w_spec.zero_delta_policy_id == ZERO_DELTA_NO_SEND

        q0 = ws0.in_flight
        q_depth = q0.depth
        slot_axis = torch.arange(q_depth, device=sim_dev, dtype=torch.long)[None, :, None]
        q_valid_init = q0.valid.detach().to(device=sim_dev, dtype=torch.bool)
        q_epoch_init = q0.issued_auth_epoch.detach().to(device=sim_dev, dtype=torch.long)
        q_tag_init = q0.write_tag_id.detach().to(device=sim_dev, dtype=torch.long)
        w_rem0 = ws0.remote_auth.detach().to(device=sim_dev, dtype=torch.bool)
        w_man0 = ws0.local_manual.detach().to(device=sim_dev, dtype=torch.bool)
        w_epoch0 = ws0.auth_epoch.detach().to(device=sim_dev, dtype=torch.long)
        w_tag0 = ws0.active_write_tag_id.detach().to(device=sim_dev, dtype=torch.long)
        pend0_q = (
            q_valid_init & (q_epoch_init == w_epoch0[:, None, :]) & (q_tag_init == w_tag0[:, None, :])
        ).long().sum(dim=1)
        pend0_cnt = torch.maximum(ws0.pending_count.detach().to(device=sim_dev, dtype=torch.long), pend0_q)
        win0_open = mvm_b & ((int(fork_tick) % period_ticks) == 0)
        auth0_ok = w_rem0 & (~w_man0)
        sif0_blocked = (w_spec.in_flight_policy_id == IN_FLIGHT_SINGLE) & (pend0_cnt > 0)
        eligible0_canon = win0_open & auth0_ok & (~sif0_blocked) & (~unconf_mask)
        if grad_batch.mv_perm is not None:
            mp_d = grad_batch.mv_perm.to(device=sim_dev, dtype=torch.long)
            eligible0_pub = (
                eligible0_canon.index_select(-1, mp_d)
                if mp_d.ndim == 1
                else torch.gather(eligible0_canon, -1, mp_d)
            )
        else:
            eligible0_pub = eligible0_canon

    with torch.enable_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
        # Differentiate per-world leaf independently BEFORE belief-weighting in FP64 so
        # symmetric opposite worlds `(+K, -K)` cancel to exact 0.0 without FP32 cross-world drift.
        a_orig_bw = a_orig_point.detach().to(device=sim_dev, dtype=phys_dtype)[:, None, :].expand(b, w, m).reshape(bw, m)
        if is_multi_knot:
            assert delta_knots_point is not None
            delta_knots_bw_var = (
                delta_knots_point.detach()
                .to(device=sim_dev, dtype=phys_dtype)[:, None, :, :]
                .expand(b, w, k_knots, m)
                .reshape(bw, k_knots, m)
                .clone()
                .requires_grad_(True)
            )
            a0_bw_var = None
            a0_bw_eff = None
        else:
            delta_knots_bw_var = None
            a0_bw_var = (
                a0_point.detach()
                .to(device=sim_dev, dtype=phys_dtype)[:, None, :]
                .expand(b, w, m)
                .reshape(bw, m)
                .clone()
                .requires_grad_(True)
            )
            a0_bw_eff = torch.where(eligible0_pub, a0_bw_var, a0_bw_var.detach()) if is_wired else a0_bw_var

        u = sister_state_bw.u.detach().to(dtype=phys_dtype)
        ua = sister_state_bw.ua.detach().to(dtype=phys_dtype)
        xv = sister_state_bw.xv.detach().to(dtype=phys_dtype)
        buf = sister_state_bw.buf.detach().to(dtype=phys_dtype)
        sr = sister_state_bw.sr.detach().to(dtype=phys_dtype)
        si = sister_state_bw.si.detach().to(dtype=phys_dtype)
        l1 = sister_state_bw.l1.detach().to(dtype=phys_dtype)
        l2 = sister_state_bw.l2.detach().to(dtype=phys_dtype)
        v = sister_state_bw.v.detach().to(dtype=phys_dtype)
        yt_cur = sister_state_bw.yt.detach().to(dtype=phys_dtype)

        if is_wired:
            w_integrator = ws0.integrator.detach().to(device=sim_dev, dtype=phys_dtype)
            w_effective_sp = ws0.effective_sp.detach().to(device=sim_dev, dtype=phys_dtype)
            w_drive_cmd = ws0.drive_cmd.detach().to(device=sim_dev, dtype=phys_dtype)
            w_last_sent = ws0.last_sent_target.detach().to(device=sim_dev, dtype=phys_dtype)
            w_adopted_cmd = ws0.adopted_cmd.detach().to(device=sim_dev, dtype=phys_dtype)

            q_valid = q_valid_init.clone()
            q_value = q0.value.detach().to(device=sim_dev, dtype=phys_dtype).clone()
            q_deliver_tick = q0.deliver_tick.detach().to(device=sim_dev, dtype=torch.long).clone()
            q_valid_until = q0.valid_until_tick.detach().to(device=sim_dev, dtype=torch.long).clone()
            q_issued_epoch = q_epoch_init.clone()
            q_write_tag_id = q_tag_init.clone()
            q_linked_gid = q0.linked_group_id.detach().to(device=sim_dev, dtype=torch.long).clone()
            q_seq_id = q0.seq_id.detach().to(device=sim_dev, dtype=torch.long).clone()
            q_req_id = q0.request_id.detach().to(device=sim_dev, dtype=torch.long).clone()
            w_next_seq = ws0.next_seq_id.detach().to(device=sim_dev, dtype=torch.long).clone()
            w_next_req = ws0.next_request_id.detach().to(device=sim_dev, dtype=torch.long).clone()

        j_bw = torch.zeros((bw,), device=sim_dev, dtype=phys_dtype)
        zero_cv = torch.zeros((bw, ncv), device=sim_dev, dtype=phys_dtype)
        zero_canon_bool = torch.zeros((bw, nmv), device=sim_dev, dtype=torch.bool)
        disc = 1.0

        for j in range(grad_horizon):
            k_sim = int(fork_tick) + j
            ex = exog_list[j]
            use_knot_j: Optional[torch.Tensor] = None
            if is_multi_knot:
                assert delta_knots_bw_var is not None
                if j < plan_len:
                    k_idx = tick_to_knot[j]
                    use_knot_j = j < eff_len_mv
                    a_base_j = mu_det_list[j] if persistent_shift else a_orig_bw
                    a_plan_unclamped = a_base_j + delta_knots_bw_var[:, k_idx, :]
                    a_plan_clamped = a_plan_unclamped.clamp(-1.0, 1.0)
                    a_plan = a_plan_clamped.detach() + (a_plan_unclamped - a_plan_unclamped.detach())
                    a_raw = torch.where(use_knot_j, a_plan, mu_det_list[j])
                else:
                    a_raw = mu_det_list[j]
            else:
                assert a0_bw_eff is not None
                if j == 0:
                    a_raw = a0_bw_eff
                else:
                    use_shift_j = j < eff_len_bw
                    w_dec = rho ** j
                    a_base_j = mu_det_list[j] if persistent_shift else a_orig_bw
                    a_shift_unclamped = a_base_j + w_dec * (a0_bw_eff - a_orig_bw)
                    a_shift_clamped = a_shift_unclamped.clamp(-1.0, 1.0)
                    a_shift = a_shift_clamped.detach() + (a_shift_unclamped - a_shift_unclamped.detach())
                    a_raw = torch.where(use_shift_j, a_shift, mu_det_list[j])

            a_pub = a_raw * auth_pub_list[j]
            a_in = _unpermute_action_diff(a_pub, grad_batch)

            if is_wired:
                # --- Differentiable mirror of `hflash.wiring.step_wired` Steps 1..6 ---
                w_rem = ex["w_remote_auth"]
                w_man = ex["w_local_manual"]
                w_epoch = ex["w_auth_epoch"]
                w_tag = ex["w_active_tag"]

                write_window_open = mvm_b & ((k_sim % period_ticks) == 0)
                auth_ok_pre = w_rem & (~w_man)
                if j == 0:
                    pend_cnt_j = pend0_cnt
                else:
                    active_q_j = (
                        q_valid
                        & (q_issued_epoch == w_epoch[:, None, :])
                        & (q_write_tag_id == w_tag[:, None, :])
                    )
                    pend_cnt_j = active_q_j.long().sum(dim=1)
                sif_blocked = (w_spec.in_flight_policy_id == IN_FLIGHT_SINGLE) & (pend_cnt_j > 0)
                enqueue_blocked = sif_blocked | unconf_mask
                has_cmd_base = write_window_open & (~enqueue_blocked)

                # On decision-variable-dependent eligible ticks, never suppress ZERO_DELTA_NO_SEND
                # at nominal zero so autograd matches central finite differences at ±eps (> 1e-7)!
                if is_multi_knot:
                    if use_knot_j is not None:
                        knot_act_canon_j = _unpermute_action_diff(use_knot_j.to(dtype=phys_dtype), grad_batch) > 0.5
                        auth_pub_canon_j = _unpermute_action_diff(auth_pub_list[j], grad_batch) > 0.5
                        depends_on_a0 = (
                            knot_act_canon_j & auth_pub_canon_j & write_window_open & auth_ok_pre & (~enqueue_blocked)
                        )
                    else:
                        depends_on_a0 = zero_canon_bool
                else:
                    depends_on_a0 = eligible0_canon if j == 0 else (eligible0_canon & (j < eff_len_bw))
                is_zero_delta_nom = torch.isfinite(a_in.detach()) & (a_in.detach().abs() <= 1e-7)
                suppress_self = is_zero_delta_nom & is_no_send_pol & (~depends_on_a0)
                cand_send = has_cmd_base & (~suppress_self)
                same_active_grp = (w_gid_active[:, :, None] >= 0) & (
                    w_gid_active[:, :, None] == w_gid_active[:, None, :]
                )
                grp_member_sending = (same_active_grp & cand_send[:, None, :]).any(dim=-1)
                has_cmd = torch.where(w_gid_active >= 0, has_cmd_base & grp_member_sending, cand_send)

                base_eff_norm = torch.where(is_outer, w_effective_sp, w_drive_cmd)
                use_last_sent_eff = use_last_sent_base | (is_zero_delta_nom & is_no_send_pol & (~depends_on_a0))
                base_norm_delta = torch.where(use_last_sent_eff, w_last_sent, base_eff_norm)
                base_eng = write_offset + base_norm_delta * write_scale
                raw_val = base_eng + a_in * step_eng

                clamped_val = torch.where(has_sp_lo, torch.maximum(raw_val, sp_lo), raw_val)
                clamped_val = torch.where(has_sp_hi, torch.minimum(clamped_val, sp_hi), clamped_val)
                clamped_val = torch.where(~is_outer, clamped_val.clamp(drv_lo, drv_hi), clamped_val)
                cmd_val = clamped_val.detach() + (raw_val - raw_val.detach()) * wp_movable_f

                v_until = torch.where(
                    has_explicit_to,
                    k_sim + ack_to_raw,
                    torch.full((bw, nmv), BIG, dtype=torch.long, device=sim_dev),
                )
                unit_has_enq = has_cmd.any(dim=1)
                req_id = w_next_req[:, None].expand(bw, nmv)
                w_next_req = w_next_req + unit_has_enq.long()
                deliver_k = k_sim + delay_ticks

                free_mask = ~q_valid
                any_free = free_mask.any(dim=1)
                first_free = free_mask.to(torch.int8).argmax(dim=1)
                oldest_slot = q_seq_id.argmin(dim=1)
                slot_idx = torch.where(any_free, first_free, oldest_slot)

                slot_match = (slot_axis == slot_idx[:, None, :]) & has_cmd[:, None, :]
                q_valid = torch.where(slot_match, torch.ones_like(q_valid), q_valid)
                q_value = torch.where(slot_match, cmd_val[:, None, :].expand_as(q_value), q_value)
                q_deliver_tick = torch.where(slot_match, deliver_k[:, None, :].expand_as(q_deliver_tick), q_deliver_tick)
                q_valid_until = torch.where(slot_match, v_until[:, None, :].expand_as(q_valid_until), q_valid_until)
                q_issued_epoch = torch.where(slot_match, w_epoch[:, None, :].expand_as(q_issued_epoch), q_issued_epoch)
                q_write_tag_id = torch.where(slot_match, w_tag[:, None, :].expand_as(q_write_tag_id), q_write_tag_id)
                q_linked_gid = torch.where(slot_match, w_gid_active[:, None, :].expand_as(q_linked_gid), q_linked_gid)
                q_seq_id = torch.where(slot_match, w_next_seq[:, None, :].expand_as(q_seq_id), q_seq_id)
                q_req_id = torch.where(slot_match, req_id[:, None, :].expand_as(q_req_id), q_req_id)
                w_next_seq = w_next_seq + has_cmd.long()

                sent_norm_raw = (cmd_val - write_offset) / write_scale_safe
                sent_norm_cl = torch.where(~is_outer, sent_norm_raw.clamp(0.0, 1.0), sent_norm_raw)
                sent_norm = sent_norm_cl.detach() + (sent_norm_raw - sent_norm_raw.detach()) * wp_movable_f
                w_last_sent = torch.where(has_cmd & auth_ok_pre, sent_norm, w_last_sent)

                # Step 2 & 3: Deliver due commands & validate auth / epoch / tag / ttl / linked group
                slot_due = q_valid & (q_deliver_tick <= k_sim)
                any_due = slot_due.any(dim=1)
                masked_seq = torch.where(slot_due, q_seq_id, torch.full_like(q_seq_id, -1))
                win_slot = masked_seq.argmax(dim=1)
                ws_idx = win_slot[:, None, :]

                due_val = torch.gather(q_value, 1, ws_idx)[:, 0, :]
                due_vuntil = torch.gather(q_valid_until, 1, ws_idx)[:, 0, :]
                due_epoch = torch.gather(q_issued_epoch, 1, ws_idx)[:, 0, :]
                due_tag = torch.gather(q_write_tag_id, 1, ws_idx)[:, 0, :]
                due_gid = torch.gather(q_linked_gid, 1, ws_idx)[:, 0, :]
                due_req_id = torch.gather(q_req_id, 1, ws_idx)[:, 0, :]

                q_valid = q_valid & (~slot_due)
                keep = q_valid
                q_value = torch.where(keep, q_value, torch.zeros_like(q_value))
                q_deliver_tick = torch.where(keep, q_deliver_tick, torch.zeros_like(q_deliver_tick))
                q_valid_until = torch.where(keep, q_valid_until, torch.full_like(q_valid_until, BIG))
                q_issued_epoch = torch.where(keep, q_issued_epoch, torch.zeros_like(q_issued_epoch))
                q_write_tag_id = torch.where(keep, q_write_tag_id, torch.zeros_like(q_write_tag_id))
                q_linked_gid = torch.where(keep, q_linked_gid, torch.full_like(q_linked_gid, -1))
                q_seq_id = torch.where(keep, q_seq_id, torch.zeros_like(q_seq_id))
                q_req_id = torch.where(keep, q_req_id, torch.full_like(q_req_id, -1))

                is_finite_due = torch.isfinite(due_val.detach())
                epoch_ok = due_epoch == w_epoch
                tag_ok = due_tag == w_tag
                ttl_ok = k_sim <= due_vuntil
                auth_ok = w_rem & (~w_man)
                req_ok = due_req_id >= 0
                gid_ok = due_gid == w_gid_active
                member_ok = any_due & is_finite_due & epoch_ok & tag_ok & ttl_ok & auth_ok & req_ok & gid_ok

                eff_gid = torch.where(
                    mvm_b, torch.where(any_due, due_gid, w_gid_active), torch.full_like(w_gid_active, -1)
                )
                expected_in_group = (eff_gid[:, :, None] >= 0) & (
                    (eff_gid[:, :, None] == eff_gid[:, None, :])
                    | (eff_gid[:, :, None] == w_gid_active[:, None, :])
                )
                group_has_due = (expected_in_group & any_due[:, None, :]).any(dim=-1)
                group_all_ok = ((~expected_in_group) | member_ok[:, None, :]).all(dim=-1)
                same_req_id = (due_req_id[:, :, None] == due_req_id[:, None, :]) & (due_req_id[:, :, None] >= 0)
                group_all_same_req = ((~expected_in_group) | same_req_id).all(dim=-1)
                accepted = torch.where(
                    eff_gid >= 0, group_has_due & group_all_ok & group_all_same_req, member_ok
                )
                rejected = any_due & (~accepted)

                # Step 4: Adopt accepted commands into write-point / normalized coordinates
                val_safe = torch.where(is_finite_due, due_val, w_adopted_cmd)
                val_cl = torch.where(has_sp_lo, torch.maximum(val_safe, sp_lo), val_safe)
                val_cl = torch.where(has_sp_hi, torch.minimum(val_cl, sp_hi), val_cl)
                val_cl_ste = val_cl.detach() + (val_safe - val_safe.detach()) * wp_movable_f
                val_norm = (val_cl_ste - write_offset) / write_scale_safe
                val_norm_01 = val_norm.clamp(0.0, 1.0).detach() + (val_norm - val_norm.detach()) * wp_movable_f

                w_adopted_cmd = torch.where(accepted, val_cl_ste, w_adopted_cmd)
                new_effective_sp = torch.where(accepted & is_outer, val_norm, w_effective_sp)
                drive_cmd_base = torch.where(accepted & (~is_outer), val_norm_01, w_drive_cmd)
                new_effective_sp = torch.where(accepted & (~is_outer), drive_cmd_base, new_effective_sp)

                # Step 5: Inner PI law for `ROLE_OUTER_PI_SP` (with anti-windup STE & local-manual fallback)
                remote_lost_to_manual = (~w_rem) & (w_spec.fallback_id == FALLBACK_FIELD_LOCAL_MANUAL)
                in_local_manual = w_man | remote_lost_to_manual
                inner_pi_active = is_outer & (~in_local_manual)

                pv = torch.gather(yt_cur, 1, pv_idx_safe)
                err_pi = new_effective_sp - pv
                di = ki * err_pi * dt_s
                u_cand = w_integrator + di + kp * err_pi
                pushing_hi = (u_cand > u_hi_pi) & (di > 0.0)
                pushing_lo = (u_cand < u_lo_pi) & (di < 0.0)
                di_eff = torch.where(anti_windup & (pushing_hi | pushing_lo), torch.zeros_like(di), di)
                int_raw = w_integrator + di_eff
                int_clamped = torch.where(anti_windup, int_raw.clamp(u_lo_pi, u_hi_pi), int_raw)
                pi_movable_f = (inner_pi_active & ((u_hi_pi - u_lo_pi) > 1e-9 * sl_nom_safe)).to(dtype=phys_dtype)
                int_active = int_clamped.detach() + (int_raw - int_raw.detach()) * pi_movable_f
                u_pi_raw = int_active + kp * err_pi
                u_pi_exact = u_pi_raw.clamp(u_lo_pi, u_hi_pi)
                u_pi = u_pi_exact.detach() + (u_pi_raw - u_pi_raw.detach()) * pi_movable_f

                new_integrator = torch.where(
                    inner_pi_active,
                    int_active,
                    torch.where(is_outer & in_local_manual, drive_cmd_base - kp * err_pi, w_integrator),
                )
                u_drive_target = torch.where(inner_pi_active, u_pi, drive_cmd_base)

                # Step 6: Convert `u_drive_target` -> physical plant normalized action `a_plant`
                a_plant_raw = ((u_drive_target - u) / sl_nom_safe) * mvm
                a_plant_clamped = a_plant_raw.clamp(-1.0, 1.0) * mvm
                a_plant_pass = (a_plant_raw.detach().abs() <= (1.0 + 1e-6)).to(dtype=phys_dtype) * mvm
                a_step = a_plant_clamped.detach() + (a_plant_raw - a_plant_raw.detach()) * a_plant_pass
            else:
                a_step = a_in

            # Command slew & rail bounds with STE pass-through so rail-parked MVs can back off
            uc = u + a_step * sl_eff * mvm
            ut = torch.minimum(torch.maximum(uc, ulo_eff), uhi_eff)
            u_exact = u + torch.minimum(torch.maximum(ut - u, -sl_eff), sl_eff) * mvm
            u_next = u_exact.detach() + (uc - uc.detach()) * mvm

            # Positioner lag & stiction deadzone with STE pass-through (zeroed on stick fault)
            ua_next = aa * ua + (1.0 - aa) * u_next
            dl = ua_next - xv
            if has_c_seat and c_seat is not None:
                fs_eff = fs_base * (1.0 + c_seat * torch.exp(-xv.detach().clamp_min(0.0) / 0.12))
            else:
                fs_eff = fs_base
            xv_exact = torch.where(dl.abs() > fs_eff, ua_next - torch.sign(dl) * fd_base, xv).clamp(0.0, 1.0)
            if stick_mv is not None:
                xv_exact = torch.where(stick_mv, xv, xv_exact)
            if cap is not None and cap_on is not None:
                xv_cl = torch.minimum(
                    torch.maximum(xv_exact, cap.cap_lo.to(dtype=phys_dtype)),
                    cap.cap_hi.to(dtype=phys_dtype),
                )
                xv_exact = torch.where(cap_on, xv_cl, xv_exact)
            xv_next = xv_exact.detach() + (ua_next - ua_next.detach()) * can_move

            # Exact forward valve flow + exact smooth analytical derivative everywhere on [0, 1]
            xv_det = xv_exact.detach()
            q0 = valve_flow(xv_det, gam_v, mvf)
            dq = valve_flow_deriv(xv_det, gam_v) * mvf
            q_raw = q0 + dq * (xv_next - xv_det)
            if has_mv_auth and q_anchor is not None and mv_gain is not None:
                ue0 = valve_authority(q0, q_anchor, mv_gain) * mvf
                due = valve_authority_deriv(q0, q_anchor, mv_gain) * mvf
                ue = ue0 + due * (q_raw - q0)
            else:
                ue = q_raw

            d_j = ex["d"]
            w_in = torch.cat((ue, d_j), dim=1) if ndq > 0 else ue
            buf = torch.cat((w_in[:, None], buf[:, :-1]), dim=1)

            # Detached load-warp `phi` preserves exact +/-K symmetry & smooth fractional dead-time gather
            phi_j = ex["phi"]
            e = phi_j[:, None, None]
            df = (P["dead"].to(dtype=phys_dtype) / e).clamp(0.0, float(dmax))
            d0 = df.floor().long()
            d1 = (d0 + 1).clamp_max(dmax)
            frac_d = df - d0.to(dtype=phys_dtype)
            buf_exp = buf.transpose(1, 2)[:, None].expand(bw, ncv, nu, dmax + 1)
            u0_d = torch.gather(buf_exp, 3, d0[..., None])[..., 0]
            u1_d = torch.gather(buf_exp, 3, d1[..., None])[..., 0]
            ud = ((1.0 - frac_d) * u0_d + frac_d * u1_d)[..., None]

            m0 = torch.exp(P["p1r"].to(dtype=phys_dtype) * e)
            m1 = torch.exp(P["p2r"].to(dtype=phys_dtype) * e)
            p1i_e = P["p1i"].to(dtype=phys_dtype) * e
            p2i_e = P["p2i"].to(dtype=phys_dtype) * e
            lr = torch.stack((m0 * torch.cos(p1i_e), m1 * torch.cos(p2i_e)), dim=-1)
            li = torch.stack((m0 * torch.sin(p1i_e), m1 * torch.sin(p2i_e)), dim=-1)
            sr_prev = sr
            sr = lr * sr_prev - li * si + (1.0 - lr) * ud
            si = lr * si + li * sr_prev - li * ud
            mode = (cr * sr - ci * si).sum(dim=-1)

            fast = (K_mat * mode).sum(dim=-1) + bias + ex["od"]
            al = torch.exp(-phi_j[:, None] / tlag_safe)
            bl = 1.0 - al
            l1 = al * l1 + bl * fast
            l2 = al * l2 + bl * l1
            fl = torch.where(nlag == 0, fast, torch.where(nlag == 1, l1, l2))
            vs = (v + (fl + c["lam"].to(dtype=phys_dtype) * (v - c["vc"].to(dtype=phys_dtype))) / tint_safe).clamp(
                *LEV_STOP
            )
            v = torch.where(integ_mask, vs, fl).clamp(-60.0, 60.0)

            yt = compute_y_true(
                v,
                P,
                d_j,
                c,
                nd=nd,
                use_non_monotone=grad_batch._has_non_monotone,
                buf=buf,
                nmv=nmv,
            )

            err = (yt - ex["ref"]) / band * c["trk"].to(dtype=phys_dtype)
            erc = torch.where(rst, (yt - ex["rref"]) / band, err)
            has_lo = (c["zon"] > 0) | ((c["trk"] > 0) & (ex["zlo"] > -5e5))
            has_hi = (c["zon"] > 0) | ((c["trk"] > 0) & (ex["zhi"] < 5e5))
            viol_lo = torch.where(has_lo, (ex["zlo"] - yt).clamp_min(0.0), zero_cv)
            viol_hi = torch.where(has_hi, (yt - ex["zhi"]).clamp_min(0.0), zero_cv)
            viol = (viol_lo + viol_hi) / band * c["prc"].to(dtype=phys_dtype)

            mv_move = (u_next - u) / sl_nom_safe * mvm
            move = 0.001 * (mv_move * mv_move).sum(dim=-1) / n_row

            if cost_field == "loss":
                huber_d = HUBER + torch.where(rst, zero_cv, torch.maximum(-ex["alo"], ex["ahi"]))
                step_obj = (
                    (t["cvw"].to(dtype=phys_dtype) * huber(erc, huber_d)).sum(dim=-1)
                    + 10.0 * huber(viol).sum(dim=-1)
                ) / n_row + move
            else:
                track = (t["cvw"].to(dtype=phys_dtype) * erc * erc).sum(dim=-1) / n_row
                zone = 10.0 * (viol * viol).sum(dim=-1) / n_row
                step_obj = track + zone + move

            j_bw = j_bw + disc * step_obj * ex["alive"]
            disc *= float(gamma)
            if is_wired:
                new_drive_cmd_step = torch.where(inner_pi_active | in_local_manual, u_next, drive_cmd_base)
                cur_adopted_norm = torch.where(is_outer, new_effective_sp, new_drive_cmd_step)
                still_in_flight = q_valid.any(dim=1)
                resync_sent = (~auth_ok) | (rejected & (~still_in_flight))
                w_last_sent = torch.where(resync_sent, cur_adopted_norm, w_last_sent)
                w_effective_sp = new_effective_sp
                w_drive_cmd = new_drive_cmd_step
                w_integrator = new_integrator
                yt_cur = yt
            u, ua, xv = u_next, ua_next, xv_next

        # Per-world gradients followed by FP64 belief-weighted average:
        # J_belief(theta) = sum_w belief_weights[b, w] * J_short(b, w, theta)
        lin_bw = linear_mask_b.to(device=sim_dev)[:, None].expand(b, w).reshape(bw)
        j_bw_masked = torch.where(lin_bw, j_bw, torch.zeros_like(j_bw))
        leaf_var = delta_knots_bw_var if is_multi_knot else a0_bw_var
        assert leaf_var is not None
        (grad_bw,) = torch.autograd.grad(j_bw_masked.sum(), leaf_var, create_graph=False)

    if is_multi_knot:
        bw_w64 = belief_weights.detach().to(device=sim_dev, dtype=torch.float64)[:, :, None, None]  # (B, W, 1, 1)
        grad_bw64 = (
            torch.nan_to_num(grad_bw.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            .view(b, w, k_knots, m)
            .to(dtype=torch.float64)
        )
        grad_out = (bw_w64 * grad_bw64).sum(dim=1)  # (B, K_knots, M) float64
        grad_out = torch.nan_to_num(grad_out, nan=0.0, posinf=0.0, neginf=0.0)
        grad_out = grad_out * linear_mask_b.to(device=grad_out.device, dtype=grad_out.dtype)[:, None, None]
        return grad_out.to(device=out_dev, dtype=torch.float32)

    bw_w64 = belief_weights.detach().to(device=sim_dev, dtype=torch.float64)[:, :, None]  # (B, W, 1)
    grad_bw64 = (
        torch.nan_to_num(grad_bw.detach(), nan=0.0, posinf=0.0, neginf=0.0)
        .view(b, w, m)
        .to(dtype=torch.float64)
    )
    grad_out = (bw_w64 * grad_bw64).sum(dim=1)  # (B, M) float64
    grad_out = torch.nan_to_num(grad_out, nan=0.0, posinf=0.0, neginf=0.0)
    grad_out = grad_out * linear_mask_b.to(device=grad_out.device, dtype=grad_out.dtype)[:, None]
    return grad_out.to(device=out_dev, dtype=torch.float32)


def compute_belief_averaged_gradient(
    sister_batch_bw: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    *,
    fork_tick: int = 0,
    search_seed: int = 0,
    cfg: Optional[DiffProposalConfig] = None,
    macro_len: int = 4,
    persistent_shift: bool = True,
    exec_len_b: Optional[torch.Tensor] = None,
    resample_future_disturbances: bool = True,
    guard_mode: str = "adaptive_fast",
    calm: bool = False,
    unpaired_obs: bool = False,
    policy: Optional[Any] = None,
    obs_state: Optional[ObsV2State] = None,
    m5_state: Optional[Any] = None,
    prev_req: Optional[torch.Tensor] = None,
    prior: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Compute exact belief-averaged gradient `(grad_belief, valid_unit_mask)` or `None` if non-differentiable.

    Returns:
        `(grad_belief, valid_unit_mask)` where `grad_belief` has shape `(B, M)` in PUBLIC MV
        coordinates and `valid_unit_mask` has shape `(B,)` bool, OR `None` if the batch is
        pure mechanistic / non-differentiable.
    """
    if not is_differentiable_batch(sister_batch_bw):
        return None
    dcfg = DiffProposalConfig(enabled=True) if cfg is None else cfg
    h_grad = max(1, int(dcfg.grad_horizon))
    b, m = int(a_orig.shape[0]), int(a_orig.shape[1])
    w = int(belief_weights.shape[1])
    if b * w != sister_batch_bw.n:
        raise ValueError(
            f"Belief batch size mismatch: n_units ({b}) * n_worlds ({w}) != sister_batch_bw.n ({sister_batch_bw.n})"
        )
    out_dev = a_orig.device

    try:
        grad_batch = _prepare_causal_grad_batch(
            sister_batch_bw,
            n_units=b,
            n_worlds=w,
            fork_tick=int(fork_tick),
            search_seed=int(search_seed),
            resample_future_disturbances=bool(resample_future_disturbances),
        )
        lin_mask_b = _linear_unit_mask(grad_batch, b, w)
        if not bool(lin_mask_b.any().item()):
            return None

        mu_det_list, auth_pub_list, exog_list = _collect_nominal_causal_context(
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            a_orig=a_orig,
            auth_mask=auth_mask,
            n_units=b,
            n_worlds=w,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            guard_mode=str(guard_mode),
            calm=bool(calm),
            unpaired_obs=bool(unpaired_obs),
            use_policy_continuation=bool(dcfg.use_policy_continuation),
            policy=policy,
            obs_state=obs_state,
            m5_state=m5_state,
            prev_req=prev_req,
            prior=prior,
            dt=dt,
            out_dev=out_dev,
        )

        grad_b = _differentiable_belief_grad_at(
            a0_point=a_orig,
            a_orig_point=a_orig,
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            belief_weights=belief_weights,
            mu_det_list=mu_det_list,
            auth_pub_list=auth_pub_list,
            exog_list=exog_list,
            linear_mask_b=lin_mask_b,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            shift_decay_rho=float(dcfg.shift_decay_rho),
            shift_len=int(dcfg.shift_len),
            persistent_shift=bool(persistent_shift),
            macro_len=int(macro_len),
            exec_len_b=exec_len_b,
            gamma=float(dcfg.gamma),
            cost_field=str(dcfg.cost_field),
            out_dev=out_dev,
        )
        auth_f = auth_mask.detach().to(device=out_dev, dtype=torch.float32)
        grad_b = torch.nan_to_num(grad_b, nan=0.0, posinf=0.0, neginf=0.0) * auth_f
        return grad_b, lin_mask_b.to(device=out_dev, dtype=torch.bool)
    except Exception:
        return None


def compute_belief_averaged_knot_gradient(
    sister_batch_bw: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    *,
    delta_knots: Optional[torch.Tensor] = None,
    fork_tick: int = 0,
    search_seed: int = 0,
    cfg: Optional[DiffProposalConfig] = None,
    macro_len: int = 4,
    persistent_shift: bool = True,
    exec_len_b: Optional[torch.Tensor] = None,
    resample_future_disturbances: bool = True,
    guard_mode: str = "adaptive_fast",
    calm: bool = False,
    unpaired_obs: bool = False,
    policy: Optional[Any] = None,
    obs_state: Optional[ObsV2State] = None,
    m5_state: Optional[Any] = None,
    prev_req: Optional[torch.Tensor] = None,
    prior: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Compute exact belief-averaged multi-knot gradient `(grad_knots, valid_unit_mask)` or `None`.

    Returns:
        `(grad_knots, valid_unit_mask)` where `grad_knots` has shape `(B, K_knots, M)` in PUBLIC MV
        coordinates and `valid_unit_mask` has shape `(B,)` bool, OR `None` if non-differentiable.
    """
    if not is_differentiable_batch(sister_batch_bw):
        return None
    dcfg = DiffProposalConfig(enabled=True, multi_knot=True) if cfg is None else cfg
    edges = _validate_knot_edges(dcfg.knot_edges)
    k_knots = len(edges) - 1
    plan_len = int(edges[-1])
    h_grad = max(1, int(dcfg.grad_horizon))
    b, m = int(a_orig.shape[0]), int(a_orig.shape[1])
    w = int(belief_weights.shape[1])
    if b * w != sister_batch_bw.n:
        raise ValueError(
            f"Belief batch size mismatch: n_units ({b}) * n_worlds ({w}) != sister_batch_bw.n ({sister_batch_bw.n})"
        )
    out_dev = a_orig.device
    if delta_knots is None:
        dk_pt = torch.zeros((b, k_knots, m), device=out_dev, dtype=torch.float32)
    else:
        dk_pt = delta_knots.detach().to(device=out_dev, dtype=torch.float32)
        if tuple(dk_pt.shape) != (b, k_knots, m):
            raise ValueError(
                f"delta_knots shape mismatch: expected {(b, k_knots, m)}, got {tuple(dk_pt.shape)}"
            )

    try:
        grad_batch = _prepare_causal_grad_batch(
            sister_batch_bw,
            n_units=b,
            n_worlds=w,
            fork_tick=int(fork_tick),
            search_seed=int(search_seed),
            resample_future_disturbances=bool(resample_future_disturbances),
        )
        lin_mask_b = _linear_unit_mask(grad_batch, b, w)
        if not bool(lin_mask_b.any().item()):
            return None

        mu_det_list, auth_pub_list, exog_list = _collect_nominal_causal_context(
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            a_orig=a_orig,
            auth_mask=auth_mask,
            n_units=b,
            n_worlds=w,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            guard_mode=str(guard_mode),
            calm=bool(calm),
            unpaired_obs=bool(unpaired_obs),
            use_policy_continuation=bool(dcfg.use_policy_continuation),
            policy=policy,
            obs_state=obs_state,
            m5_state=m5_state,
            prev_req=prev_req,
            prior=prior,
            dt=dt,
            out_dev=out_dev,
        )

        eff_len_b_mv = _compute_per_mv_exec_len_b(
            grad_batch,
            n_units=b,
            n_worlds=w,
            plan_len=plan_len,
            exec_len_b=exec_len_b,
            per_mv_partial_prior=bool(dcfg.per_mv_partial_prior),
        )
        eff_len_bw_mv = eff_len_b_mv.repeat_interleave(w, dim=0)

        grad_k = _differentiable_belief_grad_at(
            a0_point=a_orig,
            a_orig_point=a_orig,
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            belief_weights=belief_weights,
            mu_det_list=mu_det_list,
            auth_pub_list=auth_pub_list,
            exog_list=exog_list,
            linear_mask_b=lin_mask_b,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            shift_decay_rho=float(dcfg.shift_decay_rho),
            shift_len=int(dcfg.shift_len),
            persistent_shift=bool(persistent_shift),
            macro_len=int(macro_len),
            exec_len_b=exec_len_b,
            gamma=float(dcfg.gamma),
            cost_field=str(dcfg.cost_field),
            out_dev=out_dev,
            delta_knots_point=dk_pt,
            knot_edges=edges,
            eff_len_bw_mv=eff_len_bw_mv,
        )
        auth_f = auth_mask.detach().to(device=out_dev, dtype=torch.float32)
        grad_k = torch.nan_to_num(grad_k, nan=0.0, posinf=0.0, neginf=0.0) * auth_f[:, None, :]
        return grad_k, lin_mask_b.to(device=out_dev, dtype=torch.bool)
    except Exception:
        return None


def _propose_multi_knot_result(
    *,
    grad_batch: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    a0_base: torch.Tensor,
    auth_f: torch.Tensor,
    obs_fork: Optional[Mapping[str, Any]],
    mu_det_list: list[torch.Tensor],
    auth_pub_list: list[torch.Tensor],
    exog_list: list[dict[str, torch.Tensor]],
    lin_mask_b: torch.Tensor,
    fork_tick: int,
    h_grad: int,
    macro_len: int,
    persistent_shift: bool,
    exec_len_b: Optional[torch.Tensor],
    dcfg: DiffProposalConfig,
    out_dev: torch.device,
) -> DiffProposalResult:
    """Shared-trajectory multi-knot lead-lag plan optimizer (unwired & wired linear)."""
    b, m = int(a0_base.shape[0]), int(a0_base.shape[1])
    w = int(belief_weights.shape[1])
    L = max(1, int(macro_len))

    edges = _validate_knot_edges(dcfg.knot_edges)
    k_knots = len(edges) - 1
    plan_len = int(edges[-1])
    n_path_steps = max(1, int(dcfg.shared_path_steps))

    eff_len_b_mv = _compute_per_mv_exec_len_b(
        grad_batch,
        n_units=b,
        n_worlds=w,
        plan_len=plan_len,
        exec_len_b=exec_len_b,
        per_mv_partial_prior=bool(dcfg.per_mv_partial_prior),
    )
    eff_len_bw_mv = eff_len_b_mv.repeat_interleave(w, dim=0)

    edges_t = torch.tensor(edges, device=out_dev, dtype=torch.long)
    eff_len_out = eff_len_b_mv.to(device=out_dev, dtype=torch.long)
    cap_hi = torch.minimum(eff_len_out[:, None, :], torch.full((b, 1, m), h_grad, device=out_dev, dtype=torch.long))
    dt_eff_bkm = (torch.minimum(edges_t[1:][None, :, None], cap_hi) - edges_t[:-1][None, :, None]).clamp_min(0)
    knot_valid_bkm = (dt_eff_bkm > 0) & (auth_f[:, None, :] > 0.5)
    knot_valid_f = knot_valid_bkm.to(device=out_dev, dtype=torch.float32)

    # Build belief-symmetric nominal plan base `(B, L_plan, M)`
    if persistent_shift and bool(dcfg.use_policy_continuation) and len(mu_det_list) > 0:
        bw_w_out = belief_weights.detach().to(device=out_dev, dtype=torch.float64)[:, :, None]
        plan_base_ticks: list[torch.Tensor] = []
        for j in range(plan_len):
            if j < len(mu_det_list):
                mu_j = mu_det_list[j].detach().to(device=out_dev, dtype=torch.float64).view(b, w, m)
                plan_base_ticks.append((bw_w_out * mu_j).sum(dim=1).to(dtype=torch.float32))
            else:
                plan_base_ticks.append(a0_base)
        plan_base = torch.stack(plan_base_ticks, dim=1)  # (B, L_plan, M)
    else:
        plan_base = a0_base[:, None, :].expand(b, plan_len, m).clone()

    # Feasible knot delta box relative to knot mean nominal action (guarantees 0 in [lo, hi])
    ref_k_list = [plan_base[:, edges[k] : edges[k + 1], :].mean(dim=1) for k in range(k_knots)]
    a_ref_k = torch.stack(ref_k_list, dim=1)  # (B, K_knots, M)
    delta_lo = (-1.0 - a_ref_k).clamp(-2.0, 0.0)
    delta_hi = (1.0 - a_ref_k).clamp(0.0, 2.0)

    # L2-Riesz knot-duration weights sqrt(dt_k): maps knot deltas `delta` <-> Riesz space `delta_r = delta * sqrt_dt`
    # with dual gradient `g_r = g / sqrt_dt` so inner product <delta_r, g_r> == <delta, g> is preserved!
    sqrt_dt = torch.where(
        knot_valid_bkm,
        torch.sqrt(dt_eff_bkm.to(device=out_dev, dtype=torch.float32).clamp_min(1.0)),
        torch.ones_like(knot_valid_f),
    )
    inv_sqrt_dt = torch.where(knot_valid_bkm, 1.0 / sqrt_dt, torch.zeros_like(knot_valid_f))
    n_act_global = knot_valid_f.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    tol = max(float(dcfg.grad_tol), 1e-12)

    eta0 = 0.14
    eta_orth = 0.45
    delta_cur = torch.zeros((b, k_knots, m), device=out_dev, dtype=torch.float32)
    anchor_delta = torch.zeros_like(delta_cur)
    anchor_g_r = torch.zeros_like(delta_cur)
    prev_delta = torch.zeros_like(delta_cur)
    prev_g_r = torch.zeros_like(delta_cur)

    knot_cands_list: list[torch.Tensor] = []
    grad0: Optional[torch.Tensor] = None
    active0: Optional[torch.Tensor] = None
    scale0: Optional[torch.Tensor] = None

    for s_idx in range(n_path_steps):
        g_s = _differentiable_belief_grad_at(
            a0_point=a0_base,
            a_orig_point=a0_base,
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            belief_weights=belief_weights,
            mu_det_list=mu_det_list,
            auth_pub_list=auth_pub_list,
            exog_list=exog_list,
            linear_mask_b=lin_mask_b,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            shift_decay_rho=float(dcfg.shift_decay_rho),
            shift_len=int(dcfg.shift_len),
            persistent_shift=bool(persistent_shift),
            macro_len=L,
            exec_len_b=exec_len_b,
            gamma=float(dcfg.gamma),
            cost_field=str(dcfg.cost_field),
            out_dev=out_dev,
            delta_knots_point=delta_cur,
            knot_edges=edges,
            eff_len_bw_mv=eff_len_bw_mv,
        )
        g_s = torch.nan_to_num(g_s, nan=0.0, posinf=0.0, neginf=0.0) * knot_valid_f
        g_r = g_s * inv_sqrt_dt  # L2-Riesz scaled gradient (0 on invalid/unknown slots)
        d_norm, active_s, scale_s = _normalize_knot_gradient_direction(
            g_s,
            dt_eff_bkm,
            knot_valid_bkm,
            norm_mode=dcfg.norm_mode,
            grad_tol=tol,
            ref_scale=None,
        )
        rms_s = torch.sqrt((g_r * g_r).sum(dim=(-2, -1), keepdim=True) / n_act_global)

        if s_idx == 0:
            grad0 = g_s
            active0 = active_s
            scale0 = scale_s
            step_d = eta0 * d_norm
            anchor_delta = delta_cur.clone()
            anchor_g_r = g_r.clone()
        else:
            assert active0 is not None and scale0 is not None
            # Bracketed secant partner: if current gradient still has the same sign as `prev_g_r`
            # (e.g., Huber linear plateau) while `anchor_g_r` has opposite sign, secant against
            # the bracket anchor so curvature never collapses on flat Huber tails.
            dot_prev = (g_r * prev_g_r).sum(dim=(-2, -1), keepdim=True)
            dot_anch = (g_r * anchor_g_r).sum(dim=(-2, -1), keepdim=True)
            use_anch = (dot_prev > 0.0) & (dot_anch < 0.0)
            ref_d = torch.where(use_anch, anchor_delta, prev_delta)
            ref_g = torch.where(use_anch, anchor_g_r, prev_g_r)

            s_r = (delta_cur - ref_d) * sqrt_dt * knot_valid_f
            y_r = (g_r - ref_g) * knot_valid_f
            sy = (s_r * y_r).sum(dim=(-2, -1), keepdim=True)
            yy = (y_r * y_r).sum(dim=(-2, -1), keepdim=True)
            has_curv = (sy > 1e-12) & (yy > 1e-12)

            if (s_idx % 2) == 1:
                # Odd steps (s=1, ...): Barzilai-Borwein minimum-residual (BB2) step in Riesz space.
                # Automatically pulls back stiff/integrating overshoots and accelerates slow plants.
                alpha_bb2 = torch.where(has_curv, sy / yy.clamp_min(1e-12), torch.zeros_like(sy))
                raw_bb2 = -alpha_bb2 * (g_r * inv_sqrt_dt)
                raw_step = torch.where(has_curv, raw_bb2, 0.20 * d_norm)
                step_inf = raw_step.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                cap_scale = torch.minimum(torch.ones_like(step_inf), 0.65 / step_inf)
                step_d = raw_step * cap_scale
            else:
                # Even steps (s=2, ...): Exact H-conjugate split in L2-Riesz space!
                #   (a) BB2 along observed curvature direction `y_r` finishes centering the stiff sum mode.
                #   (b) Linear orthogonal step along `g_orth _|_ y_r` (`s^T H v_orth == y_r^T g_orth == 0`)
                #       unleashes full lead-lag push-then-brake `(+, +, -, -)` without distorting conjugacy.
                proj_coeff = (g_r * y_r).sum(dim=(-2, -1), keepdim=True) / yy.clamp_min(1e-12)
                g_par = torch.where(has_curv, proj_coeff * y_r, torch.zeros_like(g_r))
                g_orth = (g_r - g_par) * knot_valid_f

                alpha_bb2 = torch.where(has_curv, sy / yy.clamp_min(1e-12), torch.zeros_like(sy))
                step_par = -alpha_bb2 * (g_par * inv_sqrt_dt)
                par_inf = step_par.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                step_par = step_par * torch.minimum(torch.ones_like(par_inf), 0.50 / par_inf)

                v_orth = g_orth * inv_sqrt_dt
                v_inf = v_orth.abs().amax(dim=(-2, -1), keepdim=True)
                g_orth_rms = torch.sqrt((g_orth * g_orth).sum(dim=(-2, -1), keepdim=True) / n_act_global)
                orth_ok = (g_orth_rms > tol) & (v_inf > 1e-8)
                orth_ratio = (g_orth_rms / rms_s.clamp_min(1e-8)).clamp(0.0, 1.0)
                orth_gain = torch.sqrt(orth_ratio).clamp(0.0, 1.0)
                step_orth = torch.where(
                    orth_ok,
                    -(eta_orth * orth_gain) * (v_orth / v_inf.clamp_min(1e-8)),
                    torch.zeros_like(v_orth),
                )

                raw_step = torch.where(has_curv, step_par + step_orth, 0.25 * d_norm)
                step_inf = raw_step.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                cap_scale = torch.minimum(torch.ones_like(step_inf), 0.80 / step_inf)
                step_d = raw_step * cap_scale

            # Preserve opposite-sign bracket anchor whenever gradient crossed zero
            anchor_delta = torch.where(dot_prev < 0.0, prev_delta, anchor_delta)
            anchor_g_r = torch.where(dot_prev < 0.0, prev_g_r, anchor_g_r)

        assert active0 is not None
        prev_delta = delta_cur.clone()
        prev_g_r = g_r.clone()
        step_d = torch.nan_to_num(step_d, nan=0.0, posinf=0.0, neginf=0.0) * knot_valid_f
        delta_next = torch.minimum(torch.maximum(delta_cur + step_d, delta_lo), delta_hi) * knot_valid_f
        # Exact zero preservation on inactive/blind units by induction across all steps!
        delta_cur = torch.where(active0[:, None, None], delta_next, torch.zeros_like(delta_next))
        knot_cands_list.append(delta_cur.clone())

    # Harvest 0.5 * plan_s{S} damped lead-lag candidate (zero extra physics pass!)
    knot_cands_list.append(0.5 * delta_cur)
    base_scale_labels = (0.14, 0.45, 0.85)
    cum_scales = [
        base_scale_labels[i] if i < len(base_scale_labels) else round(0.85 + 0.1 * (i - 2), 2)
        for i in range(n_path_steps)
    ]
    cum_scales.append(round(0.5 * cum_scales[-1], 4))

    assert grad0 is not None and active0 is not None
    cand_knots_raw = torch.stack(knot_cands_list, dim=1)  # (B, K_diff, K_knots, M)
    k_diff = int(cand_knots_raw.shape[1])

    # Expand piecewise-constantly to per-tick deltas `(B, K_diff, L_plan, M)` & mask ticks >= eff_len
    plan_deltas_exp = _expand_knots_to_plan(cand_knots_raw, edges)  # (B, K_diff, L_plan, M)
    tick_idx = torch.arange(plan_len, device=out_dev, dtype=torch.long)[None, :, None]  # (1, L_plan, 1)
    tick_active_blm = (tick_idx < eff_len_out[:, None, :]) & (auth_f[:, None, :] > 0.5)
    plan_deltas_masked = plan_deltas_exp * tick_active_blm[:, None, :, :].to(dtype=torch.float32)

    cand_plans_raw = (plan_base[:, None, :, :] + plan_deltas_masked).clamp(-1.0, 1.0) * auth_f[:, None, None, :]
    cand_t0_clipped = _clip_t0_with_public_obs(obs_fork, cand_plans_raw[:, :, 0, :], auth_f, device=out_dev)

    valid_u = lin_mask_b.to(device=out_dev, dtype=torch.bool)
    valid_active = valid_u & active0
    cand_actions = torch.where(
        valid_active[:, None, None],
        cand_t0_clipped,
        a0_base[:, None, :].expand_as(cand_t0_clipped),
    ).contiguous()

    cand_plans = torch.where(
        valid_active[:, None, None, None],
        cand_plans_raw,
        plan_base[:, None, :, :].expand_as(cand_plans_raw),
    ).clone()
    cand_plans[:, :, 0, :] = cand_actions
    cand_plans = cand_plans.contiguous()

    cand_plan_deltas = torch.where(
        valid_active[:, None, None, None],
        cand_plans - plan_base[:, None, :, :],
        torch.zeros_like(cand_plans),
    ).contiguous()
    cand_knots = torch.where(
        valid_active[:, None, None, None],
        cand_knots_raw,
        torch.zeros_like(cand_knots_raw),
    ).contiguous()

    cand_macro = torch.zeros((b, k_diff, L, m), device=out_dev, dtype=torch.float32)
    copy_len = min(L, plan_len)
    cand_macro[:, :, :copy_len, :] = cand_plans[:, :, :copy_len, :]
    if L > plan_len:
        cand_macro[:, :, plan_len:, :] = a0_base[:, None, None, :].expand(b, k_diff, L - plan_len, m)
    cand_macro = cand_macro.contiguous()

    cand_labels = tuple(f"mk_s{i + 1}" for i in range(n_path_steps)) + ("mk_half",)
    return DiffProposalResult(
        cand_actions=cand_actions,
        cand_macro=cand_macro,
        cand_plans=cand_plans,
        cand_plan_deltas=cand_plan_deltas,
        cand_knots=cand_knots,
        knot_edges=edges,
        grad=grad0,
        valid_unit_mask=valid_u,
        active_grad_mask=valid_active,
        cand_labels=cand_labels,
        step_scales=tuple(cum_scales),
    )


def propose_belief_grad_result(
    sister_batch_bw: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    *,
    obs_fork: Optional[Mapping[str, Any]] = None,
    fork_tick: int = 0,
    search_seed: int = 0,
    cfg: Optional[DiffProposalConfig] = None,
    macro_len: int = 4,
    persistent_shift: bool = True,
    exec_len_b: Optional[torch.Tensor] = None,
    resample_future_disturbances: bool = True,
    guard_mode: str = "adaptive_fast",
    calm: bool = False,
    unpaired_obs: bool = False,
    policy: Optional[Any] = None,
    obs_state: Optional[ObsV2State] = None,
    m5_state: Optional[Any] = None,
    prev_req: Optional[torch.Tensor] = None,
    prior: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
) -> Optional[DiffProposalResult]:
    """Propose belief-averaged differentiable candidates as a structured `DiffProposalResult`.

    Returns BOTH backward-compatible `cand_actions: (B, K_diff, nmv)` (t=0 knot actions) and
    `cand_plans: Optional[(B, K_diff, L_plan, nmv)]` (`None` when `cfg.multi_knot=False`, full
    multi-knot lead-lag action sequences when `cfg.multi_knot=True`).
    """
    dcfg = DiffProposalConfig(enabled=True) if cfg is None else cfg
    if not bool(dcfg.enabled):
        return None
    use_mk = bool(dcfg.multi_knot)
    step_scales = tuple(float(s) for s in dcfg.step_scales if float(s) > 0.0)
    if (not use_mk) and (not step_scales):
        return None
    if not is_differentiable_batch(sister_batch_bw):
        return None

    b, m = int(a_orig.shape[0]), int(a_orig.shape[1])
    w = int(belief_weights.shape[1])
    L = max(1, int(macro_len))
    h_grad = max(1, int(dcfg.grad_horizon))
    n_steps = max(1, int(dcfg.n_grad_steps))
    out_dev = a_orig.device
    auth_f = auth_mask.detach().to(device=out_dev, dtype=torch.float32)
    a0_base = a_orig.detach().to(device=out_dev, dtype=torch.float32)

    if b * w != sister_batch_bw.n:
        raise ValueError(
            f"Belief batch size mismatch: n_units ({b}) * n_worlds ({w}) != sister_batch_bw.n ({sister_batch_bw.n})"
        )

    try:
        grad_batch = _prepare_causal_grad_batch(
            sister_batch_bw,
            n_units=b,
            n_worlds=w,
            fork_tick=int(fork_tick),
            search_seed=int(search_seed),
            resample_future_disturbances=bool(resample_future_disturbances),
        )
        lin_mask_b = _linear_unit_mask(grad_batch, b, w)
        if not bool(lin_mask_b.any().item()):
            return None

        calm_hold_mask_b: Optional[torch.Tensor] = None
        if bool(dcfg.calm_guard):
            calm_hold_mask_b = _compute_calm_hold_mask(
                grad_batch=grad_batch,
                sister_state_bw=sister_state_bw,
                belief_weights=belief_weights,
                n_units=b,
                n_worlds=w,
                fork_tick=int(fork_tick),
                grad_horizon=h_grad,
                gamma=float(dcfg.gamma),
                cost_field=str(dcfg.cost_field),
                guard_mode=str(guard_mode),
                calm=bool(calm),
                calm_q_thresh=float(dcfg.calm_guard_q_thresh),
                out_dev=out_dev,
            )
            valid_u_dev = lin_mask_b.to(device=out_dev, dtype=torch.bool)
            if not bool((valid_u_dev & (~calm_hold_mask_b)).any().item()):
                if use_mk:
                    edges = _validate_knot_edges(dcfg.knot_edges)
                    k_knots = len(edges) - 1
                    plan_len = int(edges[-1])
                    n_path_steps = max(1, int(dcfg.shared_path_steps))
                    k_diff = n_path_steps + 1
                    base_scale_labels = (0.14, 0.45, 0.85)
                    cum_scales = [
                        base_scale_labels[i] if i < len(base_scale_labels) else round(0.85 + 0.1 * (i - 2), 2)
                        for i in range(n_path_steps)
                    ]
                    cum_scales.append(round(0.5 * cum_scales[-1], 4))
                    cand_labels = tuple(f"mk_s{i + 1}" for i in range(n_path_steps)) + ("mk_half",)
                    return DiffProposalResult(
                        cand_actions=torch.zeros((b, k_diff, m), device=out_dev, dtype=torch.float32),
                        cand_macro=torch.zeros((b, k_diff, L, m), device=out_dev, dtype=torch.float32),
                        cand_plans=torch.zeros((b, k_diff, plan_len, m), device=out_dev, dtype=torch.float32),
                        cand_plan_deltas=torch.zeros((b, k_diff, plan_len, m), device=out_dev, dtype=torch.float32),
                        cand_knots=torch.zeros((b, k_diff, k_knots, m), device=out_dev, dtype=torch.float32),
                        knot_edges=edges,
                        grad=torch.zeros((b, k_knots, m), device=out_dev, dtype=torch.float32),
                        valid_unit_mask=valid_u_dev,
                        active_grad_mask=torch.zeros((b,), device=out_dev, dtype=torch.bool),
                        cand_labels=cand_labels,
                        step_scales=tuple(cum_scales),
                    )
                n_prop = len(step_scales)
                cand_labels = tuple(f"{float(s):.2f}".replace(".", "p") for s in step_scales)
                return DiffProposalResult(
                    cand_actions=torch.zeros((b, n_prop, m), device=out_dev, dtype=torch.float32),
                    cand_macro=torch.zeros((b, n_prop, L, m), device=out_dev, dtype=torch.float32),
                    cand_plans=None,
                    cand_plan_deltas=None,
                    cand_knots=None,
                    knot_edges=None,
                    grad=torch.zeros((b, m), device=out_dev, dtype=torch.float32),
                    valid_unit_mask=valid_u_dev,
                    active_grad_mask=torch.zeros((b,), device=out_dev, dtype=torch.bool),
                    cand_labels=cand_labels,
                    step_scales=step_scales,
                )

        mu_det_list, auth_pub_list, exog_list = _collect_nominal_causal_context(
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            a_orig=a0_base,
            auth_mask=auth_f,
            n_units=b,
            n_worlds=w,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            guard_mode=str(guard_mode),
            calm=bool(calm),
            unpaired_obs=bool(unpaired_obs),
            use_policy_continuation=bool(dcfg.use_policy_continuation),
            policy=policy,
            obs_state=obs_state,
            m5_state=m5_state,
            prev_req=prev_req,
            prior=prior,
            dt=dt,
            out_dev=out_dev,
        )

        if use_mk:
            mk_res = _propose_multi_knot_result(
                grad_batch=grad_batch,
                sister_state_bw=sister_state_bw,
                belief_weights=belief_weights,
                a0_base=a0_base,
                auth_f=auth_f,
                obs_fork=obs_fork,
                mu_det_list=mu_det_list,
                auth_pub_list=auth_pub_list,
                exog_list=exog_list,
                lin_mask_b=lin_mask_b,
                fork_tick=int(fork_tick),
                h_grad=h_grad,
                macro_len=L,
                persistent_shift=bool(persistent_shift),
                exec_len_b=exec_len_b,
                dcfg=dcfg,
                out_dev=out_dev,
            )
            return _apply_calm_guard_to_result(mk_res, calm_hold_mask_b) if calm_hold_mask_b is not None else mk_res

        # Single-parameter path (100% bit-exact backward compatibility when multi_knot=False)
        grad0 = _differentiable_belief_grad_at(
            a0_point=a0_base,
            a_orig_point=a0_base,
            grad_batch=grad_batch,
            sister_state_bw=sister_state_bw,
            belief_weights=belief_weights,
            mu_det_list=mu_det_list,
            auth_pub_list=auth_pub_list,
            exog_list=exog_list,
            linear_mask_b=lin_mask_b,
            fork_tick=int(fork_tick),
            grad_horizon=h_grad,
            shift_decay_rho=float(dcfg.shift_decay_rho),
            shift_len=int(dcfg.shift_len),
            persistent_shift=bool(persistent_shift),
            macro_len=L,
            exec_len_b=exec_len_b,
            gamma=float(dcfg.gamma),
            cost_field=str(dcfg.cost_field),
            out_dev=out_dev,
        )
        grad0 = torch.nan_to_num(grad0, nan=0.0, posinf=0.0, neginf=0.0) * auth_f
        dir0, active0 = _normalize_gradient_direction(
            grad0,
            auth_f,
            norm_mode=dcfg.norm_mode,
            grad_tol=float(dcfg.grad_tol),
        )

        prop_t0_list: list[torch.Tensor] = []
        if n_steps == 1:
            for eta in step_scales:
                a_s = (a0_base + float(eta) * dir0).clamp(-1.0, 1.0) * auth_f
                prop_t0_list.append(a_s)
        else:
            for eta in step_scales:
                step_eta = float(eta) / float(n_steps)
                a_cur = (a0_base + step_eta * dir0).clamp(-1.0, 1.0) * auth_f
                for _inner in range(1, n_steps):
                    g_k = _differentiable_belief_grad_at(
                        a0_point=a_cur,
                        a_orig_point=a0_base,
                        grad_batch=grad_batch,
                        sister_state_bw=sister_state_bw,
                        belief_weights=belief_weights,
                        mu_det_list=mu_det_list,
                        auth_pub_list=auth_pub_list,
                        exog_list=exog_list,
                        linear_mask_b=lin_mask_b,
                        fork_tick=int(fork_tick),
                        grad_horizon=h_grad,
                        shift_decay_rho=float(dcfg.shift_decay_rho),
                        shift_len=int(dcfg.shift_len),
                        persistent_shift=bool(persistent_shift),
                        macro_len=L,
                        exec_len_b=exec_len_b,
                        gamma=float(dcfg.gamma),
                        cost_field=str(dcfg.cost_field),
                        out_dev=out_dev,
                    )
                    d_k, _ = _normalize_gradient_direction(
                        g_k,
                        auth_f,
                        norm_mode=dcfg.norm_mode,
                        grad_tol=float(dcfg.grad_tol),
                    )
                    a_cur = (a_cur + step_eta * d_k).clamp(-1.0, 1.0) * auth_f
                prop_t0_list.append(a_cur)

        prop_t0_raw = torch.stack(prop_t0_list, dim=1)  # (B, N_prop, M)
        prop_t0_clipped = _clip_t0_with_public_obs(obs_fork, prop_t0_raw, auth_f, device=out_dev)
        # Preserve exact `a_orig` on inactive/zero-gradient units (zero roundtrip drift on symmetric blind plants!)
        valid_u = lin_mask_b.to(device=out_dev, dtype=torch.bool)
        valid_active = valid_u & active0
        prop_t0 = torch.where(
            valid_active[:, None, None],
            prop_t0_clipped,
            a0_base[:, None, :].expand_as(prop_t0_clipped),
        ).contiguous()

        n_prop = len(step_scales)
        cand_macro = torch.zeros((b, n_prop, L, m), device=out_dev, dtype=torch.float32)
        if persistent_shift:
            cand_macro[:, :, 0, :] = prop_t0
        else:
            rho = float(dcfg.shift_decay_rho)
            cand_macro[:, :, 0, :] = prop_t0
            for t_off in range(1, L):
                w_dec = rho ** t_off
                cand_macro[:, :, t_off, :] = (
                    ((1.0 - w_dec) * a0_base[:, None, :] + w_dec * prop_t0).clamp(-1.0, 1.0) * auth_f[:, None, :]
                )
        cand_macro = cand_macro.contiguous()
        cand_labels = tuple(f"{float(s):.2f}".replace(".", "p") for s in step_scales)
        sp_res = DiffProposalResult(
            cand_actions=prop_t0,
            cand_macro=cand_macro,
            cand_plans=None,
            cand_plan_deltas=None,
            cand_knots=None,
            knot_edges=None,
            grad=grad0,
            valid_unit_mask=valid_u,
            active_grad_mask=valid_active,
            cand_labels=cand_labels,
            step_scales=step_scales,
        )
        return _apply_calm_guard_to_result(sp_res, calm_hold_mask_b) if calm_hold_mask_b is not None else sp_res
    except Exception:
        return None


def propose_belief_grad_candidates(
    sister_batch_bw: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    *,
    obs_fork: Optional[Mapping[str, Any]] = None,
    fork_tick: int = 0,
    search_seed: int = 0,
    cfg: Optional[DiffProposalConfig] = None,
    macro_len: int = 4,
    persistent_shift: bool = True,
    exec_len_b: Optional[torch.Tensor] = None,
    resample_future_disturbances: bool = True,
    guard_mode: str = "adaptive_fast",
    calm: bool = False,
    unpaired_obs: bool = False,
    policy: Optional[Any] = None,
    obs_state: Optional[ObsV2State] = None,
    m5_state: Optional[Any] = None,
    prev_req: Optional[torch.Tensor] = None,
    prior: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
    return_info: bool = False,
    return_result: bool = False,
) -> Any:
    """Propose `(B, N_prop, L, M)` belief-averaged short-horizon differentiable Hflash candidates.

    Strictly clamped to `[-1, 1]`, public write-auth masked, and rail-box clipped via `obs_fork`.
    When `return_result=True`, returns `Optional[DiffProposalResult]` directly (containing BOTH
    `cand_actions: (B, K_diff, M)` and `cand_plans: Optional[(B, K_diff, L_plan, M)]`).
    When `return_info=True`, returns `(cand_macro, info)` with `info["result"]`,
    `info["cand_actions"]`, and `info["cand_plans"]` populated alongside backward-compatible keys.
    Returns `None` (or `(None, None)` when `return_info=True`) cleanly on disabled config or
    non-differentiable batches (pure `mech` or autograd fallback).
    """
    res = propose_belief_grad_result(
        sister_batch_bw=sister_batch_bw,
        sister_state_bw=sister_state_bw,
        belief_weights=belief_weights,
        a_orig=a_orig,
        auth_mask=auth_mask,
        obs_fork=obs_fork,
        fork_tick=fork_tick,
        search_seed=search_seed,
        cfg=cfg,
        macro_len=macro_len,
        persistent_shift=persistent_shift,
        exec_len_b=exec_len_b,
        resample_future_disturbances=resample_future_disturbances,
        guard_mode=guard_mode,
        calm=calm,
        unpaired_obs=unpaired_obs,
        policy=policy,
        obs_state=obs_state,
        m5_state=m5_state,
        prev_req=prev_req,
        prior=prior,
        dt=dt,
    )
    if return_result:
        return res
    if res is None:
        return (None, None) if return_info else None
    if return_info:
        info = {
            "grad": res.grad,
            "valid_unit_mask": res.valid_unit_mask,
            "active_grad_mask": res.active_grad_mask,
            "step_scales": res.step_scales,
            "cand_actions": res.cand_actions,
            "cand_plans": res.cand_plans,
            "cand_plan_deltas": res.cand_plan_deltas,
            "cand_knots": res.cand_knots,
            "knot_edges": res.knot_edges,
            "cand_labels": res.cand_labels,
            "result": res,
        }
        return res.cand_macro, info
    return res.cand_macro
