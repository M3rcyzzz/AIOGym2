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
from typing import Any, Literal, Mapping, Optional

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
from hflash.core.types import FAULT_SLEW_DEGRADE, FAULT_STICK, ProcessBatch, SimState
from hflash.protocol.obs import unpermute_action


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


def is_differentiable_batch(batch: ProcessBatch) -> bool:
    """Return True iff `batch` contains differentiable unwired linear plant dynamics.

    Wired batches (`wiring_spec is not None`) and pure mechanistic ODE/DAE batches
    (`_has_all_mech is True` or missing `"K"` layout) cleanly return False so search
    falls back to standard black-box candidates with zero crash and zero overhead.
    """
    if batch.wiring_spec is not None:
        return False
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
        exog_list.append(
            {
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
        )
        st_nom = st_next

    return mu_det_list, auth_pub_list, exog_list


def _differentiable_belief_grad_at(
    *,
    a0_point: torch.Tensor,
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
    gamma: float,
    cost_field: str,
    out_dev: torch.device,
) -> torch.Tensor:
    """Compute exact `∇_{a_0} sum_w belief_weights[b, w] * J_short(b, w, a_0)` at `a0_point`."""
    b, m = a0_point.shape
    w = int(belief_weights.shape[1])
    bw = b * w
    sim_dev = grad_batch.device
    phys_dtype = sister_state_bw.u.dtype if sister_state_bw.u.dtype in (torch.float32, torch.float64) else torch.float32
    dev_type = sim_dev.type if sim_dev.type in ("cuda", "cpu", "mps", "xpu", "hpu") else "cpu"

    ncv, nmv, nd, _nq, ndq, nu = grad_batch.dims
    c, dmax = grad_batch.c, grad_batch.dmax
    seg0 = torch.zeros((bw,), dtype=torch.long, device=sim_dev)
    P = grad_batch.params(seg0, int(fork_tick))
    t = grad_batch.task(seg0, int(fork_tick))

    bias = (P["bias"] if "bias" in P else c["bias"]).to(dtype=phys_dtype)
    mvm = c["mvm"].to(dtype=phys_dtype)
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
    ulo_eff = t["ulo"].to(dtype=phys_dtype)
    uhi_eff = t["uhi"].to(dtype=phys_dtype)
    cap = grad_batch.cap
    cap_on: Optional[torch.Tensor] = None
    if cap is not None:
        cap_on = cap.active_at(int(fork_tick))
        nar = cap_on & cap.narrow_lim[:, None]
        ulo_eff, uhi_eff, _ = command_bounds(ulo_eff, uhi_eff, cap, nar, nar)

    can_move = mvm if stick_mv is None else (mvm * (~stick_mv).to(dtype=phys_dtype))
    eff_shift_len = max(1, int(shift_len)) if persistent_shift else max(1, int(macro_len))
    rho = float(shift_decay_rho)

    with torch.enable_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
        a0_var = a0_point.detach().to(device=sim_dev, dtype=phys_dtype).requires_grad_(True)
        a0_bw = a0_var[:, None, :].expand(b, w, m).reshape(bw, m)

        u = sister_state_bw.u.detach().to(dtype=phys_dtype)
        ua = sister_state_bw.ua.detach().to(dtype=phys_dtype)
        xv = sister_state_bw.xv.detach().to(dtype=phys_dtype)
        buf = sister_state_bw.buf.detach().to(dtype=phys_dtype)
        sr = sister_state_bw.sr.detach().to(dtype=phys_dtype)
        si = sister_state_bw.si.detach().to(dtype=phys_dtype)
        l1 = sister_state_bw.l1.detach().to(dtype=phys_dtype)
        l2 = sister_state_bw.l2.detach().to(dtype=phys_dtype)
        v = sister_state_bw.v.detach().to(dtype=phys_dtype)

        j_bw = torch.zeros((bw,), device=sim_dev, dtype=phys_dtype)
        zero_cv = torch.zeros((bw, ncv), device=sim_dev, dtype=phys_dtype)
        disc = 1.0

        for j in range(grad_horizon):
            ex = exog_list[j]
            if j == 0:
                a_raw = a0_bw
            elif j < eff_shift_len:
                w_dec = rho ** j
                a_raw = (1.0 - w_dec) * mu_det_list[j] + w_dec * a0_bw
            else:
                a_raw = mu_det_list[j]

            a_pub = a_raw * auth_pub_list[j]
            a_in = _unpermute_action_diff(a_pub, grad_batch)

            # Command slew & rail bounds with STE pass-through so rail-parked MVs can back off
            uc = u + a_in * sl_eff * mvm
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
            u, ua, xv = u_next, ua_next, xv_next

        # Belief-weighted objective across POMDP sister worlds: J_belief(a_0) = sum_w w_b * J_short(b, w, a_0)
        bw_w = belief_weights.detach().to(device=sim_dev, dtype=phys_dtype)  # (B, W)
        j_belief = (bw_w * j_bw.view(b, w)).sum(dim=1)  # (B,)
        j_belief = torch.where(linear_mask_b.to(device=sim_dev), j_belief, torch.zeros_like(j_belief))
        (grad_a0,) = torch.autograd.grad(j_belief.sum(), a0_var, create_graph=False)

    grad_out = torch.nan_to_num(grad_a0.detach(), nan=0.0, posinf=0.0, neginf=0.0)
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
        wired / pure mechanistic / non-differentiable.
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
            gamma=float(dcfg.gamma),
            cost_field=str(dcfg.cost_field),
            out_dev=out_dev,
        )
        auth_f = auth_mask.detach().to(device=out_dev, dtype=torch.float32)
        grad_b = torch.nan_to_num(grad_b, nan=0.0, posinf=0.0, neginf=0.0) * auth_f
        return grad_b, lin_mask_b.to(device=out_dev, dtype=torch.bool)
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
) -> Any:
    """Propose `(B, N_prop, L, M)` belief-averaged short-horizon differentiable Hflash candidates.

    Strictly clamped to `[-1, 1]`, public write-auth masked, and rail-box clipped via `obs_fork`.
    Returns `None` (or `(None, None)` when `return_info=True`) cleanly on disabled config or
    non-differentiable batches (`wired`, pure `mech`, or autograd fallback).
    """
    dcfg = DiffProposalConfig(enabled=True) if cfg is None else cfg
    if not bool(dcfg.enabled):
        return (None, None) if return_info else None
    step_scales = tuple(float(s) for s in dcfg.step_scales if float(s) > 0.0)
    if not step_scales:
        return (None, None) if return_info else None
    if not is_differentiable_batch(sister_batch_bw):
        return (None, None) if return_info else None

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
            return (None, None) if return_info else None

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

        # Step 0 gradient at `a_orig` (shared across all step_scales!)
        grad0 = _differentiable_belief_grad_at(
            a0_point=a0_base,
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
        valid_active = lin_mask_b.to(device=out_dev, dtype=torch.bool) & active0
        prop_t0 = torch.where(
            valid_active[:, None, None],
            prop_t0_clipped,
            a0_base[:, None, :].expand_as(prop_t0_clipped),
        )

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

        if return_info:
            info = {
                "grad": grad0,
                "valid_unit_mask": lin_mask_b.to(device=out_dev, dtype=torch.bool),
                "active_grad_mask": valid_active,
                "step_scales": step_scales,
            }
            return cand_macro, info
        return cand_macro
    except Exception:
        return (None, None) if return_info else None
