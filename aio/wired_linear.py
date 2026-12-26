"""Cascade actual-write-point closed-loop Volterra linearizer and per-port trust gate.

Pure vectorized PyTorch (zero Python loops over batch/CVs/MVs; only the discrete time
recurrence `t = 0..L-1`). Training-side / privileged linearization ONLY — never imported
by deployable public controllers.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

import torch

from hflash.control.dmc import StepResponseModel, _permute_cv, _permute_mv
from hflash.core.types import FAULT_SLEW_DEGRADE, FAULT_STICK, ProcessBatch, SimState
from hflash.wiring import (
    FALLBACK_FIELD_LOCAL_MANUAL, IN_FLIGHT_SINGLE, IN_FLIGHT_UNCONFIRMED,
    ROLE_OUTER_PI_SP, compute_write_point_geometry, init_wiring_state,
)


@torch.no_grad()
def _active_actuator_faults_at(batch: ProcessBatch, k_sim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal active `(stick_mv, slew_mult)` at tick `k_sim` in plant MV coords."""
    b, m, dev, dt = int(batch.n), int(batch.nmv), batch.device, batch.dtype
    fault = batch.faults
    if fault is None or fault.n_slots == 0:
        return torch.zeros((b, m), dtype=torch.bool, device=dev), torch.ones((b, m), dtype=dt, device=dev)
    on = fault.active & (int(k_sim) >= fault.k0) & (int(k_sim) < fault.k0 + fault.dur)
    stick_mv = ((on & (fault.kind == FAULT_STICK))[:, :, None] & fault.mv_mask).any(dim=1)
    is_slew = (on & (fault.kind == FAULT_SLEW_DEGRADE))[:, :, None] & fault.mv_mask
    slew_mult = torch.where(
        is_slew, fault.param[:, :, None].to(dt).clamp(1e-3, 1.0), torch.ones_like(is_slew, dtype=dt)
    ).amin(dim=1)
    return stick_mv, slew_mult


@torch.no_grad()
def _wired_port_masks_plant(
    batch: ProcessBatch,
    state: SimState,
    k_sim: int,
    Y_cl: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute `(trusted, pi_lin, dispatch_ok, aux)` in canonical plant MV coordinates `(B, M)`."""
    dev, f64 = batch.device, torch.float64
    mvm = batch.c["mvm"].to(dev) > 0.5
    w = batch.wiring_spec
    if w is None:
        return mvm, torch.zeros_like(mvm), mvm, {}

    ws = state.wiring_state if state.wiring_state is not None else init_wiring_state(batch, state)
    ifp = w.in_flight_policy_id.to(dev)
    remote_auth = ws.remote_auth.to(dev, dtype=torch.bool)
    local_manual = ws.local_manual.to(dev, dtype=torch.bool)
    auth_ok = (
        mvm & remote_auth & (~local_manual) & (ifp != IN_FLIGHT_UNCONFIRMED)
        & ws.last_ack_ok.to(dev, dtype=torch.bool) & (~ws.pending_timed_out.to(dev, dtype=torch.bool))
    )
    period = w.period_ticks.to(dev).clamp_min(1)
    dispatch_ok = mvm & ((int(k_sim) % period) == 0) & (~((ifp == IN_FLIGHT_SINGLE) & (ws.pending_count.to(dev) > 0)))

    stick_mv, slew_mult = _active_actuator_faults_at(batch, int(k_sim))
    slew_nom = batch.c["slew"].to(dev, dtype=f64).clamp_min(1e-12)
    sl_eff = (slew_nom * slew_mult.to(dev, dtype=f64)).clamp_min(1e-12)
    u_cur, xv_cur = state.u.to(dev, dtype=f64), state.xv.to(dev, dtype=f64)
    stem_ok = (u_cur - xv_cur).abs() <= 0.5 * slew_nom
    cap_sat = (
        batch.cap.active_at(int(k_sim)).to(dev, dtype=torch.bool) & (state.mv_sat.to(dev) != 0)
        if (batch.cap is not None and state.mv_sat is not None)
        else torch.zeros_like(mvm)
    )
    geom = compute_write_point_geometry(batch, k=int(k_sim), dtype=f64)
    wp_slew_nom = geom["wp_slew_nom_norm"].to(dev, dtype=f64)
    act_ok = (~stick_mv) & stem_ok & (~cap_sat) & ((geom["wp_hi_norm"] - geom["wp_lo_norm"]) > 1e-4)

    is_outer = (w.role_id.to(dev) == ROLE_OUTER_PI_SP) & mvm
    in_local_manual = local_manual | ((~remote_auth) & (w.fallback_id.to(dev) == FALLBACK_FIELD_LOCAL_MANUAL))
    inner_pi_active = is_outer & (~in_local_manual)

    seg = batch.seg_at(int(k_sim))
    P0, t_k = batch.params(seg, int(k_sim)), batch.task(seg, int(k_sim))
    u_lo, u_hi = t_k["ulo"].to(dev, dtype=f64).clamp(0.0, 1.0), t_k["uhi"].to(dev, dtype=f64).clamp(0.0, 1.0)
    pv_idx = w.inner_pv_idx.to(dev).clamp(0, max(int(batch.ncv) - 1, 0))
    pv0 = torch.gather(state.yt.to(dev, dtype=f64), 1, pv_idx) if batch.ncv > 0 else torch.zeros_like(u_cur)
    err0 = ws.effective_sp.to(dev, dtype=f64) - pv0
    dt_s = batch.c["dt"].to(dev, dtype=f64)[:, None]
    kp, ti = w.kp.to(dev, dtype=f64), w.ti.to(dev, dtype=f64).clamp_min(1e-9)
    integ0 = ws.integrator.to(dev, dtype=f64)
    u_cand0 = integ0 + (kp / ti) * err0 * dt_s + kp * err0
    u_pi0 = u_cand0.clamp(u_lo, u_hi)

    rail_ok = (u_cand0 > u_lo + 1e-3) & (u_cand0 < u_hi - 1e-3) & (integ0 > u_lo + 1e-3) & (integ0 < u_hi - 1e-3)
    slew_ok = ((u_pi0 - u_cur).abs() / sl_eff) < 0.95
    fs_eff = P0["fs"].to(dev, dtype=f64)
    if "c_seat" in batch.c:
        fs_eff = fs_eff * (1.0 + batch.c["c_seat"].to(dev, dtype=f64) * torch.exp(-xv_cur.clamp_min(0.0) / 0.12))
    fric_ok = (fs_eff <= 1e-5) | (kp.abs() * wp_slew_nom > 2.0 * fs_eff)
    if Y_cl is not None:
        ycl_d = Y_cl.to(dev)
        ycl_ok = torch.isfinite(ycl_d).all(dim=(1, 2)) & (ycl_d.nan_to_num(1e9, 1e9, 1e9).abs().amax(dim=(1, 2)) < 50.0)
    else:
        ycl_ok = torch.ones_like(mvm)

    pi_lin = inner_pi_active & rail_ok & slew_ok & fric_ok & ycl_ok
    trusted = auth_ok & act_ok & ((~is_outer) | pi_lin)
    info = {
        "mvm": mvm, "is_outer": is_outer, "stick_mv": stick_mv, "slew_mult": slew_mult.to(dev, dtype=f64),
        "wp_slew_nom": wp_slew_nom, "kp": kp, "ti": ti, "dt_s": dt_s, "pv_idx": pv_idx, "ycl_ok": ycl_ok,
    }
    return trusted, pi_lin, dispatch_ok, info


@torch.no_grad()
def compute_wired_port_trust_mask(
    batch: ProcessBatch, state: SimState, k_sim: int, Y_cl: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(trusted_bm, pi_lin_bm, dispatch_ok_bm)` of shape `(B, M)` bool in public MV coords."""
    trusted_p, pi_lin_p, dispatch_ok_p, _ = _wired_port_masks_plant(batch, state, k_sim, Y_cl=Y_cl)
    mp = batch.mv_perm
    return _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1), _permute_mv(dispatch_ok_p, mp, dim=1)


def _infer_sr_public_perm(batch: ProcessBatch, sr_ol: StepResponseModel) -> bool:
    """Detect whether `sr_ol.S_pub` was built with `apply_public_perm=True`."""
    if batch.row_perm is None and batch.mv_perm is None:
        return False
    mvm = batch.c["mvm"].to(device=sr_ol.S.device, dtype=sr_ol.S.dtype)
    s_can = sr_ol.S * (sr_ol.slew0[:, None, None, :] / sr_ol.scale0.clamp_min(1e-12)[:, None, :, None]) * mvm[:, None, None, :]
    err_can = float((sr_ol.S_pub - s_can).abs().max().item()) if s_can.numel() > 0 else 0.0
    if err_can <= 1e-5:
        return False
    s_perm = _permute_mv(_permute_cv(s_can, batch.row_perm, dim=2), batch.mv_perm, dim=3)
    return (float((sr_ol.S_pub - s_perm).abs().max().item()) if s_perm.numel() > 0 else 0.0) < err_can


@torch.no_grad()
def linearize_wired_closed_loop_volterra(
    batch: ProcessBatch, state: SimState, k_sim: int, sr_ol: StepResponseModel, *, apply_public_perm: Optional[bool] = None
) -> tuple[StepResponseModel, torch.Tensor, torch.Tensor]:
    """Solve exact discrete MIMO Volterra closed-loop step response -> `(sr_cl, trusted_pub, pi_lin_pub)`."""
    dev, mp = batch.device, batch.mv_perm
    if batch.wiring_spec is None:
        mvm_pub = _permute_mv(batch.c["mvm"].to(dev) > 0.5, mp, dim=1)
        return sr_ol, mvm_pub, torch.zeros_like(mvm_pub)

    _, pi_lin_p0, _, info = _wired_port_masks_plant(batch, state, k_sim, Y_cl=None)
    S_ol = sr_ol.S.to(device=dev, dtype=torch.float64)
    B, lp1, C, M = S_ol.shape
    L = lp1 - 1
    w = batch.wiring_spec
    mvm_b, is_outer, stick_mv, slew_mult = info["mvm"], info["is_outer"], info["stick_mv"], info["slew_mult"]
    delay_ticks = w.delay_ticks.to(dev).clamp_min(0)

    if L == 0 or M == 0 or not bool((is_outer | (delay_ticks > 0) | stick_mv | (slew_mult < 1.0 - 1e-6)).any()):
        trusted_p, pi_lin_p, _, _ = _wired_port_masks_plant(batch, state, k_sim, Y_cl=S_ol)
        return sr_ol, _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1)

    h_ol = S_ol[:, 1:] - S_ol[:, :-1]  # (B, L, C, M)
    eye_m = torch.eye(M, device=dev, dtype=torch.float64)[None, :, :]
    Y_cl = torch.zeros((B, L + 1, C, M), device=dev, dtype=torch.float64)
    u_hist = torch.zeros((B, L, M, M), device=dev, dtype=torch.float64)
    I_state = torch.zeros((B, M, M), device=dev, dtype=torch.float64)
    u_prev = torch.zeros((B, M, M), device=dev, dtype=torch.float64)

    pi_lin_m, is_outer_m, stick_m, sm_m = pi_lin_p0[:, :, None], is_outer[:, :, None], stick_mv[:, :, None], slew_mult[:, :, None]
    kp_m, ki_dt_m = info["kp"][:, :, None], ((info["kp"] / info["ti"]) * info["dt_s"])[:, :, None]
    pv_idx_exp = info["pv_idx"][:, :, None].expand(B, M, M)

    for t in range(L):
        r_t = eye_m * ((t >= delay_ticks) & mvm_b).to(torch.float64)[:, :, None]
        y_pv_t = torch.gather(Y_cl[:, t], 1, pv_idx_exp) if C > 0 else torch.zeros_like(r_t)
        e_t = r_t - y_pv_t
        I_next = (I_state + ki_dt_m * e_t).clamp(-1e6, 1e6)
        u_pi = (I_next + kp_m * e_t).clamp(-1e6, 1e6)
        I_state = torch.where(pi_lin_m, I_next, I_state)
        u_tgt = torch.where(pi_lin_m, u_pi, torch.where(is_outer_m, torch.zeros_like(r_t), r_t))
        u_t = torch.where(stick_m, torch.zeros_like(u_tgt), (1.0 - sm_m) * u_prev + sm_m * u_tgt)
        u_prev = u_t
        u_hist[:, t] = u_t
        Y_cl[:, t + 1] = torch.einsum("btcj,btjm->bcm", h_ol[:, : t + 1].flip(1), u_hist[:, : t + 1])

    trusted_p, pi_lin_p, _, _ = _wired_port_masks_plant(batch, state, k_sim, Y_cl=Y_cl)
    S_cl = torch.where((is_outer & (~pi_lin_p))[:, None, None, :], torch.zeros_like(Y_cl), Y_cl).nan_to_num(0.0, 0.0, 0.0).to(
        device=sr_ol.S.device, dtype=sr_ol.S.dtype
    )
    wp_slew_nom = info["wp_slew_nom"].to(device=sr_ol.S.device, dtype=sr_ol.S.dtype)
    scale0 = sr_ol.scale0.to(device=sr_ol.S.device, dtype=sr_ol.S.dtype).clamp_min(1e-12)
    mvm_f = batch.c["mvm"].to(device=sr_ol.S.device, dtype=sr_ol.S.dtype)
    S_pub_can = S_cl * (wp_slew_nom[:, None, None, :] / scale0[:, None, :, None]) * mvm_f[:, None, None, :]

    use_perm = _infer_sr_public_perm(batch, sr_ol) if apply_public_perm is None else bool(apply_public_perm)
    S_pub_cl = _permute_mv(_permute_cv(S_pub_can, batch.row_perm, dim=2), mp, dim=3) if use_perm else S_pub_can
    cv_closed = torch.zeros((B, C), dtype=torch.bool, device=dev)
    if C > 0 and bool(pi_lin_p.any()):
        cv_closed.scatter_(1, info["pv_idx"], pi_lin_p)
    integ_cl = sr_ol.integ.to(device=dev) & (~cv_closed)
    integ_pub_cl = _permute_cv(integ_cl, batch.row_perm, dim=1) if use_perm else integ_cl
    sr_cl = replace(
        sr_ol, S=S_cl, S_pub=S_pub_cl, gain_u=S_cl[:, -1], gain_pub=S_pub_cl[:, -1],
        integ=integ_cl.to(device=sr_ol.integ.device), integ_pub=integ_pub_cl.to(device=sr_ol.integ_pub.device), slew0=wp_slew_nom,
    )
    return sr_cl, _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1)


__all__ = ["compute_wired_port_trust_mask", "linearize_wired_closed_loop_volterra"]
