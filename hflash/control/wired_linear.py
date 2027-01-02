"""Cascade actual-write-point closed-loop Volterra linearizer and per-port trust gate.

Pure vectorized PyTorch (zero Python loops over batch/CVs/MVs) with strictly `hflash`-internal
dependencies. Used both by commissioning-time `StaticMPC` / `AdaptiveMPC` linearization (once at
`k = 0`, frozen thereafter) and by privileged closed-loop causal oracles.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

import torch

from hflash.control.dmc import StepResponseModel, _permute_cv, _permute_mv
from hflash.core.types import FAULT_SLEW_DEGRADE, FAULT_STICK, ProcessBatch, SimState
from hflash.wiring import (
    FALLBACK_FIELD_LOCAL_MANUAL,
    IN_FLIGHT_SINGLE,
    IN_FLIGHT_UNCONFIRMED,
    ROLE_OUTER_PI_SP,
    compute_write_point_geometry,
    init_wiring_state,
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
    dev = batch.device
    wdt = torch.float64 if (state.u.dtype == torch.float64 or (Y_cl is not None and Y_cl.dtype == torch.float64)) else torch.float32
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
    slew_nom = batch.c["slew"].to(dev, dtype=wdt).clamp_min(1e-12)
    sl_eff = (slew_nom * slew_mult.to(dev, dtype=wdt)).clamp_min(1e-12)
    u_cur, xv_cur = state.u.to(dev, dtype=wdt), state.xv.to(dev, dtype=wdt)
    stem_ok = (u_cur - xv_cur).abs() <= 0.5 * slew_nom
    cap_sat = (
        batch.cap.active_at(int(k_sim)).to(dev, dtype=torch.bool) & (state.mv_sat.to(dev) != 0)
        if (batch.cap is not None and state.mv_sat is not None)
        else torch.zeros_like(mvm)
    )
    geom = compute_write_point_geometry(batch, k=int(k_sim), dtype=wdt)
    wp_slew_nom = geom["wp_slew_nom_norm"].to(dev, dtype=wdt)
    wp_lo_norm = geom["wp_lo_norm"].to(dev, dtype=wdt)
    wp_hi_norm = geom["wp_hi_norm"].to(dev, dtype=wdt)
    act_ok = (~stick_mv) & stem_ok & (~cap_sat) & ((wp_hi_norm - wp_lo_norm) > 1e-4)

    is_outer = (w.role_id.to(dev) == ROLE_OUTER_PI_SP) & mvm
    in_local_manual = local_manual | ((~remote_auth) & (w.fallback_id.to(dev) == FALLBACK_FIELD_LOCAL_MANUAL))
    inner_pi_active = is_outer & (~in_local_manual)

    seg = batch.seg_at(int(k_sim))
    P0, t_k = batch.params(seg, int(k_sim)), batch.task(seg, int(k_sim))
    u_lo, u_hi = t_k["ulo"].to(dev, dtype=wdt).clamp(0.0, 1.0), t_k["uhi"].to(dev, dtype=wdt).clamp(0.0, 1.0)
    pv_idx = w.inner_pv_idx.to(dev).clamp(0, max(int(batch.ncv) - 1, 0))
    pv0 = torch.gather(state.yt.to(dev, dtype=wdt), 1, pv_idx) if batch.ncv > 0 else torch.zeros_like(u_cur)
    err0 = ws.effective_sp.to(dev, dtype=wdt) - pv0
    dt_s = batch.c["dt"].to(dev, dtype=wdt)[:, None]
    kp, ti = w.kp.to(dev, dtype=wdt), w.ti.to(dev, dtype=wdt).clamp_min(1e-9)
    integ0 = ws.integrator.to(dev, dtype=wdt)
    u_cand0 = integ0 + (kp / ti) * err0 * dt_s + kp * err0
    u_pi0 = u_cand0.clamp(u_lo, u_hi)

    rail_ok = (u_cand0 > u_lo + 1e-3) & (u_cand0 < u_hi - 1e-3) & (integ0 > u_lo + 1e-3) & (integ0 < u_hi - 1e-3)
    slew_ok = ((u_pi0 - u_cur).abs() / sl_eff) < 0.95
    fs_eff = P0["fs"].to(dev, dtype=wdt)
    if "c_seat" in batch.c:
        fs_eff = fs_eff * (1.0 + batch.c["c_seat"].to(dev, dtype=wdt) * torch.exp(-xv_cur.clamp_min(0.0) / 0.12))
    fric_ok = (fs_eff <= 1e-5) | (kp.abs() * wp_slew_nom > 2.0 * fs_eff)
    if Y_cl is not None:
        ycl_d = Y_cl.to(dev)
        ycl_ok = torch.isfinite(ycl_d).all(dim=(1, 2)) & (ycl_d.nan_to_num(1e9, 1e9, 1e9).abs().amax(dim=(1, 2)) < 50.0)
    else:
        ycl_ok = torch.ones_like(mvm)

    pi_lin = inner_pi_active & rail_ok & slew_ok & fric_ok & ycl_ok
    trusted = auth_ok & act_ok & ((~is_outer) | pi_lin)
    info = {
        "mvm": mvm,
        "is_outer": is_outer,
        "inner_pi_active": inner_pi_active,
        "stick_mv": stick_mv,
        "slew_mult": slew_mult.to(dev, dtype=wdt),
        "wp_slew_nom": wp_slew_nom,
        "wp_lo_norm": wp_lo_norm,
        "wp_hi_norm": wp_hi_norm,
        "kp": kp,
        "ti": ti,
        "dt_s": dt_s,
        "pv_idx": pv_idx,
        "ycl_ok": ycl_ok,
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
def _solve_volterra_pi_subset(
    h_ol: torch.Tensor,
    u_nonpi_diag: torch.Tensor,
    pi_lin: torch.Tensor,
    delay_ticks: torch.Tensor,
    stick_mv: torch.Tensor,
    slew_mult: torch.Tensor,
    kp: torch.Tensor,
    ki_dt: torch.Tensor,
    pv_idx: torch.Tensor,
    *,
    K_pi: Optional[int] = None,
) -> torch.Tensor:
    """Exact discrete MIMO Volterra closed-loop step response on units with >=1 active `pi_lin` port.

    Compresses the causal time recurrence to ONLY the `K_pi <= M` active inner-PI ports (with an exact
    diagonal fast path when inner-PI PVs do not cross-couple), then reconstructs all `C` CVs in a single
    linear-convolution batched FFT (`nfft >= 2*L - 1`, zero circular aliasing).
    Handles mixed batches containing both PI and non-PI units seamlessly without `.nonzero()` slicing.
    """
    Bp, L, C, M = h_ol.shape
    dev, wdt = h_ol.device, h_ol.dtype
    nfft = 1 << (2 * L - 1).bit_length()

    if K_pi is None:
        K_pi = int(pi_lin.sum(dim=1).max().item())
    if K_pi <= 0:
        Y_cl = torch.zeros((Bp, L + 1, C, M), device=dev, dtype=wdt)
        if C > 0:
            H_ol_f = torch.fft.rfft(h_ol, n=nfft, dim=1)
            U_np_f = torch.fft.rfft(u_nonpi_diag, n=nfft, dim=1)
            Y_cl[:, 1:] = torch.fft.irfft(H_ol_f * U_np_f[:, :, None, :], n=nfft, dim=1)[:, :L]
        return Y_cl
    pi_order = torch.argsort(pi_lin.to(torch.int8), dim=1, descending=True)[:, :K_pi]
    pi_valid = torch.gather(pi_lin, 1, pi_order)
    delay_pi = torch.gather(delay_ticks, 1, pi_order)
    stick_pi = torch.gather(stick_mv, 1, pi_order)
    sm_pi = torch.gather(slew_mult, 1, pi_order)
    kp_pi = torch.gather(kp, 1, pi_order)
    ki_dt_pi = torch.gather(ki_dt, 1, pi_order)
    pv_pi = torch.gather(pv_idx, 1, pi_order)

    U_np_f = torch.fft.rfft(u_nonpi_diag, n=nfft, dim=1)
    if C > 0:
        h_pv_all = torch.gather(h_ol, 2, pv_pi[:, None, :, None].expand(Bp, L, K_pi, M))
        H_pv_f = torch.fft.rfft(h_pv_all, n=nfft, dim=1)
        y_pv_open = torch.fft.irfft(H_pv_f * U_np_f[:, :, None, :], n=nfft, dim=1)[:, :L]
        h_pp = torch.gather(h_pv_all, 3, pi_order[:, None, None, :].expand(Bp, L, K_pi, K_pi))
    else:
        y_pv_open = torch.zeros((Bp, L, K_pi, M), device=dev, dtype=wdt)
        h_pp = torch.zeros((Bp, L, K_pi, K_pi), device=dev, dtype=wdt)

    if K_pi == 1:
        is_diag_pp = True
    else:
        eye_k = torch.eye(K_pi, device=dev, dtype=torch.bool)
        is_diag_pp = not bool((h_pp[:, :, ~eye_k].abs() > 1e-12).any().item())

    if is_diag_pp:
        h_diag_rev_k = h_pp.diagonal(dim1=2, dim2=3).flip(1).transpose(1, 2).contiguous()
        h_pp_rev = None
    else:
        h_diag_rev_k = None
        h_pp_rev = h_pp.flip(1).permute(0, 2, 1, 3).contiguous()

    oh_pi = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    oh_pi.scatter_(2, pi_order[:, :, None], pi_valid.to(wdt)[:, :, None])

    pi_valid_m = pi_valid[:, :, None]
    stick_m = stick_pi[:, :, None]
    sm_m = sm_pi[:, :, None]
    zero_u = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    kp_v = torch.where(pi_valid_m, kp_pi[:, :, None], zero_u)
    ki_dt_v = torch.where(pi_valid_m, ki_dt_pi[:, :, None], zero_u)
    eff_sm = torch.where(stick_m, zero_u, sm_m)
    eff_one_m_sm = torch.where(stick_m, zero_u, 1.0 - sm_m)

    t_ar_l = torch.arange(L, device=dev, dtype=torch.long)[:, None, None]
    r_all = oh_pi[None, :, :, :] * (t_ar_l >= delay_pi[None, :, :]).to(wdt)[..., None]
    y_pv_open_t = y_pv_open.transpose(0, 1).contiguous()

    I_state = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    u_prev = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    y_pv_t = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)

    if is_diag_pp:
        assert h_diag_rev_k is not None
        u_pi_hist_k = torch.zeros((Bp, K_pi, L, M), device=dev, dtype=wdt)
        for t in range(L):
            e_t = r_all[t] - y_pv_t
            I_state = (I_state + ki_dt_v * e_t).clamp(-1e6, 1e6)
            u_tgt = torch.where(pi_valid_m, (I_state + kp_v * e_t).clamp(-1e6, 1e6), zero_u)
            u_t = eff_one_m_sm * u_prev + eff_sm * u_tgt
            u_prev = u_t
            u_pi_hist_k[:, :, t, :] = u_t
            if t + 1 < L:
                y_pv_pi = torch.matmul(
                    h_diag_rev_k[:, :, L - 1 - t : L].unsqueeze(2),
                    u_pi_hist_k[:, :, : t + 1, :],
                ).squeeze(2)
                y_pv_t = y_pv_open_t[t] + y_pv_pi
        u_pi_hist = u_pi_hist_k.transpose(1, 2)
    else:
        assert h_pp_rev is not None
        u_pi_hist = torch.zeros((Bp, L, K_pi, M), device=dev, dtype=wdt)
        for t in range(L):
            e_t = r_all[t] - y_pv_t
            I_state = (I_state + ki_dt_v * e_t).clamp(-1e6, 1e6)
            u_tgt = torch.where(pi_valid_m, (I_state + kp_v * e_t).clamp(-1e6, 1e6), zero_u)
            u_t = eff_one_m_sm * u_prev + eff_sm * u_tgt
            u_prev = u_t
            u_pi_hist[:, t] = u_t
            if t + 1 < L:
                H_sl = h_pp_rev[:, :, L - 1 - t : L, :].reshape(Bp, K_pi, (t + 1) * K_pi)
                U_sl = u_pi_hist[:, : t + 1].reshape(Bp, (t + 1) * K_pi, M)
                y_pv_t = y_pv_open_t[t] + torch.bmm(H_sl, U_sl)

    Y_cl = torch.zeros((Bp, L + 1, C, M), device=dev, dtype=wdt)
    if C > 0:
        H_ol_f = torch.fft.rfft(h_ol, n=nfft, dim=1)
        H_pi_f = torch.gather(H_ol_f, 3, pi_order[:, None, None, :].expand(Bp, H_ol_f.shape[1], C, K_pi))
        U_pi_f = torch.fft.rfft(u_pi_hist, n=nfft, dim=1)
        Y_f = H_ol_f * U_np_f[:, :, None, :] + torch.matmul(H_pi_f, U_pi_f)
        Y_cl[:, 1:] = torch.fft.irfft(Y_f, n=nfft, dim=1)[:, :L]
    return Y_cl


@torch.no_grad()
def linearize_wired_closed_loop_volterra(
    batch: ProcessBatch,
    state: SimState,
    k_sim: int,
    sr_ol: StepResponseModel,
    *,
    apply_public_perm: Optional[bool] = None,
) -> tuple[StepResponseModel, torch.Tensor, torch.Tensor]:
    """Solve exact discrete MIMO Volterra closed-loop step response -> `(sr_cl, trusted_pub, pi_lin_pub)`."""
    dev, mp = batch.device, batch.mv_perm
    if batch.wiring_spec is None:
        mvm_pub = _permute_mv(batch.c["mvm"].to(dev) > 0.5, mp, dim=1)
        return sr_ol, mvm_pub, torch.zeros_like(mvm_pub)

    wdt = torch.float64 if sr_ol.S.dtype == torch.float64 else torch.float32
    _, pi_lin_p0, _, info = _wired_port_masks_plant(batch, state, k_sim, Y_cl=None)
    S_ol = sr_ol.S.to(device=dev, dtype=wdt)
    B, lp1, C, M = S_ol.shape
    L = lp1 - 1
    w = batch.wiring_spec
    mvm_b, is_outer, stick_mv = info["mvm"], info["is_outer"], info["stick_mv"]
    slew_mult = info["slew_mult"].to(device=dev, dtype=wdt)
    delay_ticks = w.delay_ticks.to(dev).clamp_min(0)

    if L == 0 or M == 0:
        trusted_p, pi_lin_p, _, _ = _wired_port_masks_plant(batch, state, k_sim, Y_cl=S_ol)
        return sr_ol, _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1)

    needs_volt_t = (is_outer | (delay_ticks > 0) | stick_mv | (slew_mult < 1.0 - 1e-6)).any().to(torch.long)
    k_pi_t = pi_lin_p0.sum(dim=1).amax().to(torch.long) if B > 0 else torch.zeros((), dtype=torch.long, device=dev)
    needs_volt_i, K_pi = torch.stack((needs_volt_t, k_pi_t)).detach().cpu().tolist()
    if not needs_volt_i:
        trusted_p, pi_lin_p, _, _ = _wired_port_masks_plant(batch, state, k_sim, Y_cl=S_ol)
        return sr_ol, _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1)

    h_ol = S_ol[:, 1:] - S_ol[:, :-1]

    t_ar = torch.arange(L, device=dev, dtype=torch.long)[None, :, None]
    dly_b = delay_ticks[:, None, :]
    on_t = t_ar >= dly_b
    age = (t_ar - dly_b + 1).clamp_min(1).to(wdt)
    one_m_sm = (1.0 - slew_mult[:, None, :]).clamp_min(0.0)
    u_step_1p = torch.where(on_t, 1.0 - one_m_sm.pow(age), torch.zeros_like(age))
    active_nonpi = mvm_b & (~is_outer) & (~stick_mv) & (~pi_lin_p0)
    u_nonpi_diag = u_step_1p * active_nonpi[:, None, :].to(wdt)

    if K_pi == 0:
        Y_cl = torch.zeros((B, L + 1, C, M), device=dev, dtype=wdt)
        if C > 0:
            nfft = 1 << (2 * L - 1).bit_length()
            H_f = torch.fft.rfft(h_ol, n=nfft, dim=1)
            U_f = torch.fft.rfft(u_nonpi_diag, n=nfft, dim=1)
            Y_cl[:, 1:] = torch.fft.irfft(H_f * U_f[:, :, None, :], n=nfft, dim=1)[:, :L]
    else:
        kp_w = info["kp"].to(device=dev, dtype=wdt)
        ki_dt_w = ((info["kp"] / info["ti"]) * info["dt_s"]).to(device=dev, dtype=wdt)
        pv_idx_w = info["pv_idx"]
        Y_cl = _solve_volterra_pi_subset(
            h_ol,
            u_nonpi_diag,
            pi_lin_p0,
            delay_ticks,
            stick_mv,
            slew_mult,
            kp_w,
            ki_dt_w,
            pv_idx_w,
            K_pi=int(K_pi),
        )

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
    if C > 0:
        pv_raw = w.inner_pv_idx.to(dev)
        valid_pi = pi_lin_p & (pv_raw >= 0) & (pv_raw < C)
        pv_safe = pv_raw.clamp(0, C - 1)
        cv_closed_cnt = torch.zeros((B, C), dtype=torch.long, device=dev)
        cv_closed_cnt.scatter_add_(1, pv_safe, valid_pi.to(torch.long))
        cv_closed = cv_closed_cnt > 0
    integ_cl = sr_ol.integ.to(device=dev) & (~cv_closed)
    integ_pub_cl = _permute_cv(integ_cl, batch.row_perm, dim=1) if use_perm else integ_cl
    sr_cl = replace(
        sr_ol,
        S=S_cl,
        S_pub=S_pub_cl,
        gain_u=S_cl[:, -1],
        gain_pub=S_pub_cl[:, -1],
        integ=integ_cl.to(device=sr_ol.integ.device),
        integ_pub=integ_pub_cl.to(device=sr_ol.integ_pub.device),
        slew0=wp_slew_nom,
    )
    return sr_cl, _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1)


__all__ = [
    "compute_wired_port_trust_mask",
    "linearize_wired_closed_loop_volterra",
]
