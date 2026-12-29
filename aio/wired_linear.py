"""Cascade actual-write-point closed-loop Volterra linearizer, per-port trust gate, and fast wired calm kernel.

Pure vectorized PyTorch (zero Python loops over batch/CVs/MVs). Training-side / privileged
linearization ONLY — never imported by deployable public controllers.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Optional

import torch

from hflash.control.dmc import StepResponseModel, _permute_cv, _permute_mv, _rfft_1pole
from hflash.control.oracle import _active_actuator_faults as _active_actuator_faults_frozen
from hflash.control.oracle import _calm_free_response_exact_steps
from hflash.core.limits import command_bounds
from hflash.core.linear_kernel import (
    LEV_STOP,
    apply_output_curve,
    compute_phi,
    valve_authority,
    valve_flow,
)
from hflash.core.step import step_pure
from hflash.core.types import FAULT_SLEW_DEGRADE, FAULT_STICK, ProcessBatch, SimState
from hflash.wiring import (
    FALLBACK_FIELD_LOCAL_MANUAL,
    IN_FLIGHT_SINGLE,
    IN_FLIGHT_UNCONFIRMED,
    ROLE_OUTER_PI_SP,
    ZERO_DELTA_HOLD_LAST_SENT,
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
) -> torch.Tensor:
    """Exact discrete MIMO Volterra closed-loop step response on units with >=1 active `pi_lin` port.

    Compresses the causal time recurrence to ONLY the `K_pi <= M` active inner-PI ports (with an exact
    diagonal fast path when inner-PI PVs do not cross-couple), then reconstructs all `C` CVs in a single
    linear-convolution batched FFT (`nfft >= 2*L - 1`, zero circular aliasing).
    """
    Bp, L, C, M = h_ol.shape
    dev, wdt = h_ol.device, h_ol.dtype
    nfft = 1 << (2 * L - 1).bit_length()

    # Pack active inner-PI MV indices into `(Bp, K_pi)`
    K_pi = int(pi_lin.sum(dim=1).max().item())
    pi_order = torch.argsort(pi_lin.to(torch.int8), dim=1, descending=True)[:, :K_pi]  # (Bp, K_pi)
    pi_valid = torch.gather(pi_lin, 1, pi_order)                                       # (Bp, K_pi)
    delay_pi = torch.gather(delay_ticks, 1, pi_order)                                  # (Bp, K_pi)
    stick_pi = torch.gather(stick_mv, 1, pi_order)                                     # (Bp, K_pi)
    sm_pi = torch.gather(slew_mult, 1, pi_order)                                       # (Bp, K_pi)
    kp_pi = torch.gather(kp, 1, pi_order)                                              # (Bp, K_pi)
    ki_dt_pi = torch.gather(ki_dt, 1, pi_order)                                        # (Bp, K_pi)
    pv_pi = torch.gather(pv_idx, 1, pi_order)                                          # (Bp, K_pi)

    # Open-loop non-PI contribution to the `K_pi` inner-PI PVs via one exact linear-conv FFT
    if C > 0:
        h_pv_all = torch.gather(h_ol, 2, pv_pi[:, None, :, None].expand(Bp, L, K_pi, M))  # (Bp, L, K_pi, M)
        U_np_f = torch.fft.rfft(u_nonpi_diag, n=nfft, dim=1)                              # (Bp, F, M)
        if bool((u_nonpi_diag.abs() > 0).any().item()):
            H_pv_f = torch.fft.rfft(h_pv_all, n=nfft, dim=1)                              # (Bp, F, K_pi, M)
            y_pv_open = torch.fft.irfft(H_pv_f * U_np_f[:, :, None, :], n=nfft, dim=1)[:, :L]
        else:
            y_pv_open = torch.zeros((Bp, L, K_pi, M), device=dev, dtype=wdt)
        h_pp = torch.gather(h_pv_all, 3, pi_order[:, None, None, :].expand(Bp, L, K_pi, K_pi))  # (Bp, L, K_pi, K_pi)
    else:
        U_np_f = torch.fft.rfft(u_nonpi_diag, n=nfft, dim=1)
        y_pv_open = torch.zeros((Bp, L, K_pi, M), device=dev, dtype=wdt)
        h_pp = torch.zeros((Bp, L, K_pi, K_pi), device=dev, dtype=wdt)

    # Check if PI-to-PI inner-PV coupling `h_pp` is diagonal (e.g., independent_stitch / SISO inner PIs)
    if K_pi == 1:
        is_diag_pp = True
    else:
        eye_k = torch.eye(K_pi, device=dev, dtype=torch.bool)
        is_diag_pp = not bool((h_pp[:, :, ~eye_k].abs() > 1e-12).any().item())

    if is_diag_pp:
        h_diag_rev = h_pp.diagonal(dim1=2, dim2=3).flip(1).contiguous()                # (Bp, L, K_pi)
        h_pp_rev = None
    else:
        h_diag_rev = None
        h_pp_rev = h_pp.flip(1).permute(0, 2, 1, 3).contiguous()                       # (Bp, K_pi, L, K_pi)

    oh_pi = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    oh_pi.scatter_(2, pi_order[:, :, None], pi_valid.to(wdt)[:, :, None])

    pi_valid_m = pi_valid[:, :, None]
    stick_m = stick_pi[:, :, None]
    sm_m = sm_pi[:, :, None]
    one_m_sm = 1.0 - sm_m
    kp_m = kp_pi[:, :, None]
    ki_dt_m = ki_dt_pi[:, :, None]

    u_pi_hist = torch.zeros((Bp, L, K_pi, M), device=dev, dtype=wdt)
    I_state = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    u_prev = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)
    y_pv_t = torch.zeros((Bp, K_pi, M), device=dev, dtype=wdt)

    for t in range(L):
        r_t = oh_pi * (t >= delay_pi)[:, :, None].to(wdt)
        e_t = r_t - y_pv_t
        I_next = (I_state + ki_dt_m * e_t).clamp(-1e6, 1e6)
        u_pi = (I_next + kp_m * e_t).clamp(-1e6, 1e6)
        I_state = torch.where(pi_valid_m, I_next, I_state)
        u_tgt = torch.where(pi_valid_m, u_pi, torch.zeros_like(u_pi))
        u_t = torch.where(stick_m, torch.zeros_like(u_tgt), one_m_sm * u_prev + sm_m * u_tgt)
        u_prev = u_t
        u_pi_hist[:, t] = u_t
        if t + 1 < L:
            if is_diag_pp:
                assert h_diag_rev is not None
                y_pv_pi = (h_diag_rev[:, L - 1 - t : L, :, None] * u_pi_hist[:, : t + 1]).sum(dim=1)
            else:
                assert h_pp_rev is not None
                H_sl = h_pp_rev[:, :, L - 1 - t : L, :].reshape(Bp, K_pi, (t + 1) * K_pi)
                U_sl = u_pi_hist[:, : t + 1].reshape(Bp, (t + 1) * K_pi, M)
                y_pv_pi = torch.bmm(H_sl, U_sl)
            y_pv_t = y_pv_open[:, t] + y_pv_pi

    # Reconstruct full `(Bp, L+1, C, M)` closed-loop step response via one batched linear-conv FFT
    Y_cl = torch.zeros((Bp, L + 1, C, M), device=dev, dtype=wdt)
    if C > 0:
        H_ol_f = torch.fft.rfft(h_ol, n=nfft, dim=1)                                   # (Bp, F, C, M)
        H_pi_f = torch.gather(H_ol_f, 3, pi_order[:, None, None, :].expand(Bp, H_ol_f.shape[1], C, K_pi))
        U_pi_f = torch.fft.rfft(u_pi_hist, n=nfft, dim=1)                              # (Bp, F, K_pi, M)
        Y_f = H_ol_f * U_np_f[:, :, None, :] + torch.matmul(H_pi_f, U_pi_f)
        Y_cl[:, 1:] = torch.fft.irfft(Y_f, n=nfft, dim=1)[:, :L]
    return Y_cl


@torch.no_grad()
def linearize_wired_closed_loop_volterra(
    batch: ProcessBatch, state: SimState, k_sim: int, sr_ol: StepResponseModel, *, apply_public_perm: Optional[bool] = None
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

    if L == 0 or M == 0 or not bool((is_outer | (delay_ticks > 0) | stick_mv | (slew_mult < 1.0 - 1e-6)).any()):
        trusted_p, pi_lin_p, _, _ = _wired_port_masks_plant(batch, state, k_sim, Y_cl=S_ol)
        return sr_ol, _permute_mv(trusted_p, mp, dim=1), _permute_mv(pi_lin_p, mp, dim=1)

    h_ol = S_ol[:, 1:] - S_ol[:, :-1]  # (B, L, C, M)

    # Exact closed-form diagonal input trajectories for all non-PI MVs
    t_ar = torch.arange(L, device=dev, dtype=torch.long)[None, :, None]
    dly_b = delay_ticks[:, None, :]
    on_t = t_ar >= dly_b
    age = (t_ar - dly_b + 1).clamp_min(1).to(wdt)
    one_m_sm = (1.0 - slew_mult[:, None, :]).clamp_min(0.0)
    u_step_1p = torch.where(on_t, 1.0 - one_m_sm.pow(age), torch.zeros_like(age))
    active_nonpi = mvm_b & (~is_outer) & (~stick_mv) & (~pi_lin_p0)
    u_nonpi_diag = u_step_1p * active_nonpi[:, None, :].to(wdt)  # (B, L, M)

    unit_has_pi = pi_lin_p0.any(dim=1)  # (B,)
    kp_w = info["kp"].to(device=dev, dtype=wdt)
    ki_dt_w = ((info["kp"] / info["ti"]) * info["dt_s"]).to(device=dev, dtype=wdt)
    pv_idx_w = info["pv_idx"]

    if not bool(unit_has_pi.any().item()):
        Y_cl = torch.zeros((B, L + 1, C, M), device=dev, dtype=wdt)
        if C > 0:
            nfft = 1 << (2 * L - 1).bit_length()
            H_f = torch.fft.rfft(h_ol, n=nfft, dim=1)
            U_f = torch.fft.rfft(u_nonpi_diag, n=nfft, dim=1)
            Y_cl[:, 1:] = torch.fft.irfft(H_f * U_f[:, :, None, :], n=nfft, dim=1)[:, :L]
    elif bool(unit_has_pi.all().item()):
        Y_cl = _solve_volterra_pi_subset(
            h_ol, u_nonpi_diag, pi_lin_p0, delay_ticks, stick_mv, slew_mult, kp_w, ki_dt_w, pv_idx_w
        )
    else:
        Y_cl = torch.zeros((B, L + 1, C, M), device=dev, dtype=wdt)
        idx_pi = unit_has_pi.nonzero().flatten()
        idx_np = (~unit_has_pi).nonzero().flatten()
        Y_cl[idx_pi] = _solve_volterra_pi_subset(
            h_ol[idx_pi], u_nonpi_diag[idx_pi], pi_lin_p0[idx_pi], delay_ticks[idx_pi],
            stick_mv[idx_pi], slew_mult[idx_pi], kp_w[idx_pi], ki_dt_w[idx_pi], pv_idx_w[idx_pi],
        )
        if C > 0 and idx_np.numel() > 0:
            nfft = 1 << (2 * L - 1).bit_length()
            H_np_f = torch.fft.rfft(h_ol[idx_np], n=nfft, dim=1)
            U_np_f = torch.fft.rfft(u_nonpi_diag[idx_np], n=nfft, dim=1)
            Y_cl[idx_np, 1:] = torch.fft.irfft(H_np_f * U_np_f[:, :, None, :], n=nfft, dim=1)[:, :L]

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


_COMPILED_CALM_STEPS: Optional[tuple[object, object]] = None


def _wired_calm_act_step(
    u: torch.Tensor,
    ua: torch.Tensor,
    xv: torch.Tensor,
    yt: torch.Tensor,
    integ: torch.Tensor,
    eff_sp: torch.Tensor,
    drive_cmd_base: torch.Tensor,
    pv_idx_safe: torch.Tensor,
    kp: torch.Tensor,
    ki_dt: torch.Tensor,
    anti_windup: torch.Tensor,
    u_lo_pi: torch.Tensor,
    u_hi_pi: torch.Tensor,
    inner_pi_active: torch.Tensor,
    track_man_pi: torch.Tensor,
    track_u_drv: torch.Tensor,
    inv_sl_nom: torch.Tensor,
    mvm: torch.Tensor,
    sl_eff: torch.Tensor,
    ulo_eff: torch.Tensor,
    uhi_eff: torch.Tensor,
    aa: torch.Tensor,
    one_m_aa: torch.Tensor,
    fs_base: torch.Tensor,
    fd: torch.Tensor,
    c_seat: torch.Tensor,
    stick_mv: torch.Tensor,
    cap_on: torch.Tensor,
    c_lo: torch.Tensor,
    c_hi: torch.Tensor,
    gam: torch.Tensor,
    mvf: torch.Tensor,
    q_anchor: torch.Tensor,
    mv_gain: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pv = torch.gather(yt, 1, pv_idx_safe)
    err = eff_sp - pv
    di = ki_dt * err
    u_cand = integ + di + kp * err
    push = ((u_cand > u_hi_pi) & (di > 0.0)) | ((u_cand < u_lo_pi) & (di < 0.0))
    di_eff = torch.where(anti_windup & push, torch.zeros_like(di), di)
    int_act = torch.where(anti_windup, (integ + di_eff).clamp(u_lo_pi, u_hi_pi), integ + di_eff)
    u_pi = (int_act + kp * err).clamp(u_lo_pi, u_hi_pi)
    integ = torch.where(inner_pi_active, int_act, torch.where(track_man_pi, drive_cmd_base - kp * err, integ))
    u_drive_tgt = torch.where(inner_pi_active, u_pi, drive_cmd_base)

    a_plant = ((u_drive_tgt - u) * inv_sl_nom).clamp(-1.0, 1.0) * mvm
    uc = u + a_plant * sl_eff * mvm
    ut = torch.minimum(torch.maximum(uc, ulo_eff), uhi_eff)
    u = u + torch.minimum(torch.maximum(ut - u, -sl_eff), sl_eff) * mvm
    drive_cmd_base = torch.where(track_u_drv, u, drive_cmd_base)

    ua = aa * ua + one_m_aa * u
    dl = ua - xv
    fs_eff = fs_base * (1.0 + c_seat * torch.exp(-xv.clamp_min(0.0) / 0.12))
    xv_n = torch.where(dl.abs() > fs_eff, ua - torch.sign(dl) * fd, xv).clamp(0.0, 1.0)
    xv = torch.where(stick_mv, xv, xv_n)
    xv = torch.where(cap_on, torch.minimum(torch.maximum(xv, c_lo), c_hi), xv)
    q_raw = valve_flow(xv, gam, mvf)
    ue = valve_authority(q_raw, q_anchor, mv_gain) * mvf
    return u, ua, xv, ue, integ, drive_cmd_base


def _wired_calm_dyn_step(
    sr: torch.Tensor,
    si: torch.Tensor,
    l1: torch.Tensor,
    l2: torch.Tensor,
    v: torch.Tensor,
    ud: torch.Tensor,
    lr: torch.Tensor,
    li: torch.Tensor,
    one_m_lr: torch.Tensor,
    K_cr: torch.Tensor,
    K_ci: torch.Tensor,
    bias: torch.Tensor,
    od_j: torch.Tensor,
    nlag: torch.Tensor,
    al: torch.Tensor,
    bl: torch.Tensor,
    ig_mask: torch.Tensor,
    lam_ig: torch.Tensor,
    vc_ig: torch.Tensor,
    inv_tint: torch.Tensor,
    wa: torch.Tensor,
    ck: torch.Tensor,
    wb: torch.Tensor,
    wc: torch.Tensor,
    rowm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sr_n = lr * sr - li * si + one_m_lr * ud
    si_n = lr * si + li * sr - li * ud
    fast = (K_cr * sr_n - K_ci * si_n).sum(dim=(-2, -1)) + bias + od_j
    l1_n = al * l1 + bl * fast
    l2_n = al * l2 + bl * l1_n
    fl = torch.where(nlag == 0, fast, torch.where(nlag == 1, l1_n, l2_n))
    vs = (v + (fl + lam_ig * (v - vc_ig)) * inv_tint).clamp(*LEV_STOP)
    v_n = torch.where(ig_mask, vs, fl).clamp(-60.0, 60.0).nan_to_num(0.0, 0.0, 0.0)
    yt_n = apply_output_curve(v_n, wa, curve_kind=ck, wb=wb, wc=wc) * rowm
    return sr_n, si_n, l1_n, l2_n, v_n, yt_n


def _get_calm_step_fns(use_cuda_compile: bool) -> tuple[object, object]:
    global _COMPILED_CALM_STEPS
    if not use_cuda_compile:
        return _wired_calm_act_step, _wired_calm_dyn_step
    if _COMPILED_CALM_STEPS is None:
        try:
            # Multi-shape training cycles across 1x1..48x20 with varying dim==1 vs dim>1
            # specializations. Raise Dynamo cache limits and avoid fullgraph hard crashes
            # so any uncommon shape variant falls back cleanly instead of aborting training.
            dyn_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
            if dyn_cfg is not None:
                if hasattr(dyn_cfg, "cache_size_limit"):
                    dyn_cfg.cache_size_limit = max(int(dyn_cfg.cache_size_limit), 128)
                if hasattr(dyn_cfg, "accumulated_cache_size_limit"):
                    dyn_cfg.accumulated_cache_size_limit = max(int(dyn_cfg.accumulated_cache_size_limit), 512)
            try:
                import torch.fx.experimental._config as _fx_cfg

                _fx_cfg.use_duck_shape = False
            except Exception:
                pass
            try:
                import torch._inductor.config as _ind_cfg

                if hasattr(_ind_cfg, "triton") and hasattr(_ind_cfg.triton, "mix_order_reduction"):
                    _ind_cfg.triton.mix_order_reduction = False
            except Exception:
                pass
            _COMPILED_CALM_STEPS = (
                torch.compile(_wired_calm_act_step, dynamic=True, fullgraph=False),
                torch.compile(_wired_calm_dyn_step, dynamic=True, fullgraph=False),
            )
        except Exception:
            _COMPILED_CALM_STEPS = (_wired_calm_act_step, _wired_calm_dyn_step)
    return _COMPILED_CALM_STEPS


@torch.no_grad()
def calm_free_response_wired_linear(
    fz: ProcessBatch,
    state: SimState,
    k: int,
    horizon: int,
) -> torch.Tensor:
    """Exact hoisted zero-move calm free response `(B, horizon, ncv)` for frozen linear wired batches.

    Matches `_calm_free_response_exact_steps(fz, state, k, horizon)` to floating-point precision
    while eliminating ~230 redundant Python/PyTorch ops per step (inline in-flight delivery,
    hoisted constants, and dynamic-shape fused step kernels on CUDA). Falls back cleanly to
    `_calm_free_response_exact_steps` on mechanistic or non-frozen batches.
    """
    P = int(horizon)
    B, ncv, nmv, nd, nq, ndq, nu = fz.n, fz.ncv, fz.nmv, fz.nd, fz.nq, fz.ndq, fz.nu
    dev = fz.device
    phys_dt = state.u.dtype if state.u.dtype in (torch.float32, torch.float64) else torch.float32
    if P <= 0:
        return torch.empty((B, 0, ncv), dtype=phys_dt, device=dev)
    if len(fz.mech_groups) > 0 or fz.wiring_spec is None or fz.nseg != 1:
        return _calm_free_response_exact_steps(fz, state, k, P)

    w = fz.wiring_spec
    ws = state.wiring_state if state.wiring_state is not None else init_wiring_state(fz, state)
    c = fz.c
    mvm = c["mvm"].to(device=dev, dtype=phys_dt)
    mvm_b = mvm > 0
    is_outer = (w.role_id.to(dev) == ROLE_OUTER_PI_SP) & mvm_b

    # If a ZERO_DELTA_HOLD_LAST_SENT port has last_sent_target != effective target, fall back ONLY on those rows
    zdp_hold = w.zero_delta_policy_id.to(dev) == ZERO_DELTA_HOLD_LAST_SENT
    if bool(zdp_hold.any().item()):
        eff_cur = torch.where(is_outer, ws.effective_sp.to(dev, phys_dt), ws.drive_cmd.to(dev, phys_dt))
        row_zdp = (zdp_hold & mvm_b & ((ws.last_sent_target.to(dev, phys_dt) - eff_cur).abs() > 1e-7)).any(dim=1)
        if bool(row_zdp.all().item()):
            return _calm_free_response_exact_steps(fz, state, k, P)
        if bool(row_zdp.any().item()):
            idx_z = row_zdp.nonzero().flatten()
            idx_k = (~row_zdp).nonzero().flatten()
            st_z = state.select_units(idx_z) if hasattr(state, "select_units") else state
            st_k = state.select_units(idx_k) if hasattr(state, "select_units") else state
            y_z = _calm_free_response_exact_steps(fz.select_units(idx_z), st_z, k, P)
            y_k = calm_free_response_wired_linear(fz.select_units(idx_k), st_k, k, P)
            out = torch.empty((B, P, ncv), dtype=y_k.dtype, device=dev)
            out[idx_z] = y_z.to(dtype=out.dtype)
            out[idx_k] = y_k
            return out

    st_cur = state
    k_cur = int(k)
    prefix_ys: list[torch.Tensor] = []
    flush_updates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if bool(ws.in_flight.valid.any().item()):
        q_if = ws.in_flight
        q_valid = q_if.valid.to(dev)
        q_gid = q_if.linked_group_id.to(dev)
        has_grp_if = bool((q_valid & (q_gid >= 0)).any().item())
        if has_grp_if:
            st_cur = state.clone()
            zero_a = torch.zeros((B, nmv), dtype=fz.dtype, device=dev)
            while len(prefix_ys) < P and st_cur.wiring_state is not None and bool(st_cur.wiring_state.in_flight.valid.any().item()):
                st_cur, _ = step_pure(fz, st_cur, zero_a, k_cur, guard_mode="fixed", calm=True, unpermute=False)
                prefix_ys.append(st_cur.yt.to(phys_dt))
                k_cur += 1
            if len(prefix_ys) >= P:
                return torch.stack(prefix_ys, dim=1)
            ws = st_cur.wiring_state if st_cur.wiring_state is not None else init_wiring_state(fz, st_cur)
        else:
            # Pure inline delivery of non-grouped in-flight packets (zero `step_pure` / `state.clone()` overhead!)
            q_deliv = q_if.deliver_tick.to(dev)
            max_deliv = int(q_deliv[q_valid].max().item())
            n_fl = min(P, max(0, max_deliv - k_cur + 1))
            q_val = q_if.value.to(dev, phys_dt)
            q_vun = q_if.valid_until_tick.to(dev)
            q_ep = q_if.issued_auth_epoch.to(dev)
            q_tag = q_if.write_tag_id.to(dev)
            q_seq = q_if.seq_id.to(dev)
            q_req = q_if.request_id.to(dev)
            auth_ok_if = ws.remote_auth.to(dev, dtype=torch.bool) & (~ws.local_manual.to(dev, dtype=torch.bool))
            w_gid_act = torch.where(mvm_b, w.linked_group_id.to(dev), torch.full_like(w.linked_group_id.to(dev), -1))
            has_sp_lo, has_sp_hi = w.has_sp_lo.to(dev), w.has_sp_hi.to(dev)
            sp_lo_w, sp_hi_w = w.sp_lo.to(dev, phys_dt), w.sp_hi.to(dev, phys_dt)
            w_off, w_sc = w.write_offset.to(dev, phys_dt), w.write_scale.to(dev, phys_dt).clamp_min(1e-12)
            ep_now, tag_now = ws.auth_epoch.to(dev), ws.active_write_tag_id.to(dev)
            neg_one_seq = torch.full_like(q_seq, -1)
            for j_fl in range(n_fl):
                kj = k_cur + j_fl
                slot_due = q_valid & (q_deliv <= kj)
                any_due = slot_due.any(dim=1)
                win = torch.where(slot_due, q_seq, neg_one_seq).argmax(dim=1)[:, None, :]
                dv = torch.gather(q_val, 1, win)[:, 0, :]
                dvu = torch.gather(q_vun, 1, win)[:, 0, :]
                dep = torch.gather(q_ep, 1, win)[:, 0, :]
                dtg = torch.gather(q_tag, 1, win)[:, 0, :]
                dgid = torch.gather(q_gid, 1, win)[:, 0, :]
                dreq = torch.gather(q_req, 1, win)[:, 0, :]
                q_valid = q_valid & (~slot_due)
                is_fin = torch.isfinite(dv)
                acc = any_due & is_fin & (dep == ep_now) & (dtg == tag_now) & (kj <= dvu) & auth_ok_if & (dreq >= 0) & (dgid == w_gid_act)
                vs = torch.where(is_fin, dv, torch.zeros_like(dv))
                vc = torch.where(has_sp_lo, torch.maximum(vs, sp_lo_w), vs)
                vc = torch.where(has_sp_hi, torch.minimum(vc, sp_hi_w), vc)
                vn = (vc - w_off) / w_sc
                flush_updates.append((acc & is_outer, vn, acc & (~is_outer), vn.clamp(0.0, 1.0)))

    P_rem = P - len(prefix_ys)
    dmax = int(fz.dmax)
    seg0 = torch.zeros(B, dtype=torch.long, device=dev)
    P0 = fz.params(seg0, k_cur)
    t0 = fz.task(seg0, k_cur)

    # Hoist wiring & inner-PI constants (100% constant across all P_rem calm ticks)
    remote_auth = ws.remote_auth.to(dev, dtype=torch.bool)
    local_manual = ws.local_manual.to(dev, dtype=torch.bool)
    in_local_manual = local_manual | ((~remote_auth) & (w.fallback_id.to(dev) == FALLBACK_FIELD_LOCAL_MANUAL))
    inner_pi_active = is_outer & (~in_local_manual)
    eff_sp = ws.effective_sp.to(dev, phys_dt)
    drive_cmd_base = ws.drive_cmd.to(dev, phys_dt)
    integ = ws.integrator.to(dev, phys_dt)
    track_u_drv = inner_pi_active | in_local_manual
    track_man_pi = is_outer & in_local_manual

    u_lo_pi = t0["ulo"].to(dev, phys_dt).clamp(0.0, 1.0)
    u_hi_pi = t0["uhi"].to(dev, phys_dt).clamp(0.0, 1.0)
    pv_idx_safe = w.inner_pv_idx.to(dev).clamp(0, max(ncv - 1, 0))
    dt_s = c["dt"].to(dev, phys_dt)[:, None]
    kp = w.kp.to(dev, phys_dt)
    ki_dt = (kp / w.ti.to(dev, phys_dt).clamp_min(1e-9)) * dt_s
    anti_windup = w.anti_windup.to(dev, dtype=torch.bool)
    sl_nom = c["slew"].to(dev, phys_dt).clamp_min(1e-12)
    inv_sl_nom = 1.0 / sl_nom

    # Hoist frozen actuator faults & cap bounds
    stick_mv, slew_mult = _active_actuator_faults_frozen(fz)
    sl_eff = sl_nom * slew_mult.to(dev, phys_dt)
    cap = fz.cap
    cap_on = torch.zeros((B, nmv), dtype=torch.bool, device=dev)
    c_lo = torch.zeros((B, nmv), dtype=phys_dt, device=dev)
    c_hi = torch.ones((B, nmv), dtype=phys_dt, device=dev)
    ulo_eff = t0["ulo"].to(dev, phys_dt)
    uhi_eff = t0["uhi"].to(dev, phys_dt)
    if cap is not None:
        cap_on = cap.active_at(k_cur).to(dev, dtype=torch.bool)
        nar = cap_on & cap.narrow_lim.to(dev, dtype=torch.bool)[:, None]
        ulo_eff, uhi_eff, _ = command_bounds(ulo_eff, uhi_eff, cap, nar, nar)
        c_lo = cap.cap_lo.to(dev, phys_dt)
        c_hi = cap.cap_hi.to(dev, phys_dt)

    aa = c["aa"].to(dev, phys_dt)
    one_m_aa = 1.0 - aa
    fs_base = P0["fs"].to(dev, phys_dt)
    fd = P0["fd"].to(dev, phys_dt)
    c_seat = c["c_seat"].to(dev, phys_dt) if ("c_seat" in c) else torch.zeros_like(fs_base)
    gam = P0["gam"].to(dev, phys_dt)
    mvf = c.get("mvf", mvm).to(dev, phys_dt)
    has_auth = ("mv_gain" in P0) and ("q_anchor" in c)
    q_anchor = c["q_anchor"].to(dev, phys_dt) if has_auth else torch.full_like(fs_base, 0.5)
    mv_gain = P0["mv_gain"].to(dev, phys_dt) if has_auth else torch.ones_like(fs_base)

    # Precompute exogenous disturbance `d_seq (B, P_rem, ndq)` & output drift `od_seq (B, P_rem, ncv)` in one shot
    j1 = torch.arange(1, P_rem + 1, device=dev, dtype=phys_dt)
    if ndq > 0:
        ou_seq = st_cur.ou.to(dev, phys_dt)[:, None, :] * c["ou_a"].to(dev, phys_dt)[:, None, :].pow(j1[None, :, None])
        t_next = (float(k_cur) + j1)[None, :, None]
        d_per = torch.zeros_like(ou_seq)
        if "sin_amp" in c:
            d_per = d_per + c["sin_amp"].to(dev, phys_dt)[:, None, :] * torch.sin(
                c["sin_w"].to(dev, phys_dt)[:, None, :] * t_next + c["sin_ph"].to(dev, phys_dt)[:, None, :]
            )
        if "per_amp" in c:
            per_w = (c["per_w"] if "per_w" in c else c["per_freq"]).to(dev, phys_dt)
            per_ph = (c["per_ph"] if "per_ph" in c else c["per_phase"]).to(dev, phys_dt)
            pa = c["per_amp"].to(dev, phys_dt)
            if pa.ndim == 3:
                d_per = d_per + (pa[:, None, :, :] * torch.sin(per_w[:, None, :, :] * t_next[..., None] + per_ph[:, None, :, :])).sum(dim=-1)
            else:
                d_per = d_per + pa[:, None, :] * torch.sin(per_w[:, None, :] * t_next + per_ph[:, None, :])
        if "pulse_amp" in c:
            arg = torch.cos(c["pulse_w"].to(dev, phys_dt)[:, None, :] * t_next + c["pulse_ph"].to(dev, phys_dt)[:, None, :]) - torch.cos(
                math.pi * c["pulse_duty"].to(dev, phys_dt)[:, None, :]
            )
            d_per = d_per + c["pulse_amp"].to(dev, phys_dt)[:, None, :] * 0.5 * (1.0 + torch.tanh(c["pulse_sharp"].to(dev, phys_dt)[:, None, :] * arg))
        d_seq = (P0["dlev"].to(dev, phys_dt)[:, None, :] + ou_seq + d_per).clamp(-1.8, 1.8) * c["dact"].to(dev, phys_dt)[:, None, :]
    else:
        d_seq = torch.empty((B, P_rem, 0), dtype=phys_dt, device=dev)

    odr_seq = st_cur.odr.to(dev, phys_dt).unsqueeze(-1) * c["od_a"].to(dev, phys_dt).unsqueeze(-1).pow(j1)
    od_seq = _rfft_1pole(odr_seq, c["od_l"].to(dev, phys_dt), st_cur.od.to(dev, phys_dt)).transpose(1, 2).contiguous()

    # Preallocate unified time buffer `W_t (B, nu, dmax + 1 + P_rem)`: lag `d` at step `j` sits at `dmax + 1 + j - d`
    T_buf = dmax + 1 + P_rem
    W_t = torch.empty((B, nu, T_buf), dtype=phys_dt, device=dev)
    W_t[:, :, : dmax + 1] = st_cur.buf.to(dev, phys_dt).flip(1).transpose(1, 2)
    if ndq > 0:
        W_t[:, nmv:, dmax + 1 :] = d_seq.transpose(1, 2)

    dead_p0 = P0["dead"].to(dev, phys_dt)
    p1r, p2r = P0["p1r"].to(dev, phys_dt), P0["p2r"].to(dev, phys_dt)
    p1i, p2i = P0["p1i"].to(dev, phys_dt), P0["p2i"].to(dev, phys_dt)
    K_p0 = P0["K"].to(dev, phys_dt)
    K_cr = K_p0[..., None] * torch.stack((P0["c0r"].to(dev, phys_dt), P0["c1r"].to(dev, phys_dt)), dim=-1)
    K_ci = K_p0[..., None] * torch.stack((P0["c0i"].to(dev, phys_dt), P0["c1i"].to(dev, phys_dt)), dim=-1)
    bias = (P0["bias"] if "bias" in P0 else c["bias"]).to(dev, phys_dt)
    tlag = P0["tlag"].to(dev, phys_dt).clamp_min(1e-12)
    nlag = c["nlag"].to(dev)
    ig_mask = c["integ"].to(dev) > 0
    lam_ig = c["lam"].to(dev, phys_dt)
    vc_ig = c["vc"].to(dev, phys_dt)
    inv_tint = 1.0 / c["tint"].to(dev, phys_dt).clamp_min(1e-12)

    wa = P0["wa"].to(dev, phys_dt)
    ck_raw = None if fz._has_non_monotone is False else c.get("curve_kind")
    ck = ck_raw.to(dev, dtype=torch.long) if ck_raw is not None else torch.zeros((B, ncv), dtype=torch.long, device=dev)
    wb_raw = P0.get("wb", c.get("wb"))
    wb = wb_raw.to(dev, phys_dt) if wb_raw is not None else torch.full((B, ncv), 0.5, dtype=phys_dt, device=dev)
    wc_raw = P0.get("wc", c.get("wc"))
    wc = wc_raw.to(dev, phys_dt) if wc_raw is not None else torch.full((B, ncv), 0.5, dtype=phys_dt, device=dev)
    rowm = c["rowm"].to(dev, phys_dt)
    has_dvr = (nd > 0) and ("dvsel" in c) and bool((c["dvr"].to(dev) > 0).any().item())
    dvr_b = (c["dvr"].to(dev) > 0) if has_dvr else None
    dvsel = c["dvsel"].to(dev, dtype=torch.long).clamp(0, max(nd - 1, 0)) if has_dvr else None
    has_dv_delay = has_dvr and ("dv_sens_delay" in c)
    dv_lag = c["dv_sens_delay"].to(dev, dtype=torch.long).clamp(0, dmax) if has_dv_delay else None
    dv_col = (nmv + dvsel).clamp(0, max(nu - 1, 0)) if has_dv_delay and dvsel is not None else None
    b_ar_dv = torch.arange(B, device=dev, dtype=torch.long)[:, None].expand(B, ncv) if has_dv_delay else None

    has_warp = bool((c["warp"].to(dev) > 0).any().item())
    if not has_warp:
        df = dead_p0.clamp(0.0, float(dmax))
        d0_base = df.floor().long()
        d1_base = (d0_base + 1).clamp_max(dmax)
        frac_d = df - d0_base.to(phys_dt)
        one_m_frac = 1.0 - frac_d
        has_frac = bool((frac_d > 0.0).any().item())
        m0, m1 = torch.exp(p1r), torch.exp(p2r)
        lr = torch.stack((m0 * torch.cos(p1i), m1 * torch.cos(p2i)), dim=-1)
        li = torch.stack((m0 * torch.sin(p1i), m1 * torch.sin(p2i)), dim=-1)
        one_m_lr = 1.0 - lr
        al = torch.exp(-1.0 / tlag)
        bl = 1.0 - al
    else:
        d0_base = d1_base = frac_d = one_m_frac = lr = li = one_m_lr = al = bl = None
        has_frac = True

    u = st_cur.u.to(dev, phys_dt)
    ua = st_cur.ua.to(dev, phys_dt)
    xv = st_cur.xv.to(dev, phys_dt)
    sr = st_cur.sr.to(dev, phys_dt)
    si = st_cur.si.to(dev, phys_dt)
    l1 = st_cur.l1.to(dev, phys_dt)
    l2 = st_cur.l2.to(dev, phys_dt)
    v = st_cur.v.to(dev, phys_dt)
    yt = st_cur.yt.to(dev, phys_dt)

    use_compiled = (
        (dev.type == "cuda")
        and (phys_dt == torch.float32)
        and (B >= 2)
        and (ncv >= 2)
        and (nmv >= 2)
        and (nu >= 2)
    )
    act_step_fn, dyn_step_fn = _get_calm_step_fns(use_compiled)
    if use_compiled:
        # Normalize hoisted constants & initial states to contiguous buffers once per horizon
        # to prevent Dynamo stride specialization across domains (e.g. `fs_base` / `bias` views).
        u, ua, xv = u.contiguous(), ua.contiguous(), xv.contiguous()
        sr, si, l1, l2, v, yt = sr.contiguous(), si.contiguous(), l1.contiguous(), l2.contiguous(), v.contiguous(), yt.contiguous()
        eff_sp, drive_cmd_base, integ = eff_sp.contiguous(), drive_cmd_base.contiguous(), integ.contiguous()
        pv_idx_safe, kp, ki_dt = pv_idx_safe.contiguous(), kp.contiguous(), ki_dt.contiguous()
        anti_windup, u_lo_pi, u_hi_pi = anti_windup.contiguous(), u_lo_pi.contiguous(), u_hi_pi.contiguous()
        inner_pi_active, track_man_pi, track_u_drv = inner_pi_active.contiguous(), track_man_pi.contiguous(), track_u_drv.contiguous()
        inv_sl_nom, mvm, sl_eff = inv_sl_nom.contiguous(), mvm.contiguous(), sl_eff.contiguous()
        ulo_eff, uhi_eff, aa, one_m_aa = ulo_eff.contiguous(), uhi_eff.contiguous(), aa.contiguous(), one_m_aa.contiguous()
        fs_base, fd, c_seat = fs_base.contiguous(), fd.contiguous(), c_seat.contiguous()
        stick_mv, cap_on, c_lo, c_hi = stick_mv.contiguous(), cap_on.contiguous(), c_lo.contiguous(), c_hi.contiguous()
        gam, mvf, q_anchor, mv_gain = gam.contiguous(), mvf.contiguous(), q_anchor.contiguous(), mv_gain.contiguous()
        K_cr, K_ci, bias = K_cr.contiguous(), K_ci.contiguous(), bias.contiguous()
        nlag, ig_mask, lam_ig, vc_ig = nlag.contiguous(), ig_mask.contiguous(), lam_ig.contiguous(), vc_ig.contiguous()
        inv_tint, wa, ck, wb, wc, rowm = inv_tint.contiguous(), wa.contiguous(), ck.contiguous(), wb.contiguous(), wc.contiguous(), rowm.contiguous()
        if not has_warp:
            assert lr is not None and li is not None and one_m_lr is not None and al is not None and bl is not None
            lr, li, one_m_lr, al, bl = lr.contiguous(), li.contiguous(), one_m_lr.contiguous(), al.contiguous(), bl.contiguous()
    n_flush = len(flush_updates)

    ys_out = torch.empty((B, P_rem, ncv), dtype=phys_dt, device=dev)
    W_exp = W_t.unsqueeze(1).expand(B, ncv, nu, T_buf)

    for j in range(P_rem):
        if j < n_flush:
            acc_sp, val_sp, acc_drv, val_drv = flush_updates[j]
            eff_sp = torch.where(acc_sp, val_sp, eff_sp)
            drive_cmd_base = torch.where(acc_drv, val_drv, drive_cmd_base)
            eff_sp = torch.where(acc_drv, drive_cmd_base, eff_sp)

        if ncv > 0 and nmv > 0:
            u, ua, xv, ue, integ, drive_cmd_base = act_step_fn(  # type: ignore[operator]
                u, ua, xv, yt, integ, eff_sp, drive_cmd_base, pv_idx_safe, kp, ki_dt,
                anti_windup, u_lo_pi, u_hi_pi, inner_pi_active, track_man_pi, track_u_drv,
                inv_sl_nom, mvm, sl_eff, ulo_eff, uhi_eff, aa, one_m_aa, fs_base, fd, c_seat,
                stick_mv, cap_on, c_lo, c_hi, gam, mvf, q_anchor, mv_gain,
            )
        else:
            ue = torch.empty((B, 0), dtype=phys_dt, device=dev)
        t_pos = dmax + 1 + j
        W_t[:, :nmv, t_pos] = ue

        if has_warp:
            d_j = d_seq[:, j] if ndq > 0 else st_cur.d
            phi = compute_phi(xv, d_j, c, nd=nd)
            e = phi[:, None, None]
            df_j = (dead_p0 / e).clamp(0.0, float(dmax))
            d0_j = df_j.floor().long()
            d1_j = (d0_j + 1).clamp_max(dmax)
            frac_j = df_j - d0_j.to(phys_dt)
            one_m_frac_j = 1.0 - frac_j
            m0_j, m1_j = torch.exp(p1r * e), torch.exp(p2r * e)
            lr_j = torch.stack((m0_j * torch.cos(p1i * e), m1_j * torch.cos(p2i * e)), dim=-1)
            li_j = torch.stack((m0_j * torch.sin(p1i * e), m1_j * torch.sin(p2i * e)), dim=-1)
            one_m_lr_j = 1.0 - lr_j
            al_j = torch.exp(-phi[:, None] / tlag)
            bl_j = 1.0 - al_j
        else:
            d0_j, d1_j, frac_j, one_m_frac_j = d0_base, d1_base, frac_d, one_m_frac
            lr_j, li_j, one_m_lr_j, al_j, bl_j = lr, li, one_m_lr, al, bl

        u0_d = torch.gather(W_exp, 3, (t_pos - d0_j)[..., None])[..., 0]
        if has_frac:
            u1_d = torch.gather(W_exp, 3, (t_pos - d1_j)[..., None])[..., 0]
            ud_j = (one_m_frac_j * u0_d + frac_j * u1_d).unsqueeze(-1)
        else:
            ud_j = u0_d.unsqueeze(-1)

        sr, si, l1, l2, v, yt = dyn_step_fn(  # type: ignore[operator]
            sr, si, l1, l2, v, ud_j.contiguous() if use_compiled else ud_j,
            lr_j.contiguous() if (use_compiled and has_warp) else lr_j,
            li_j.contiguous() if (use_compiled and has_warp) else li_j,
            one_m_lr_j.contiguous() if (use_compiled and has_warp) else one_m_lr_j,
            K_cr, K_ci, bias, od_seq[:, j].contiguous() if use_compiled else od_seq[:, j],
            nlag,
            al_j.contiguous() if (use_compiled and has_warp) else al_j,
            bl_j.contiguous() if (use_compiled and has_warp) else bl_j,
            ig_mask, lam_ig, vc_ig,
            inv_tint, wa, ck, wb, wc, rowm,
        )

        if has_dvr and dvr_b is not None and dvsel is not None:
            if has_dv_delay and dv_lag is not None and dv_col is not None and b_ar_dv is not None:
                dv_vals = W_t[b_ar_dv, dv_col, t_pos - dv_lag]
            else:
                dv_vals = torch.gather(d_seq[:, j, :nd], 1, dvsel)
            yt = torch.where(dvr_b, dv_vals * rowm, yt)
        ys_out[:, j] = yt

    if prefix_ys:
        return torch.cat((torch.stack(prefix_ys, dim=1), ys_out), dim=1)
    return ys_out


__all__ = [
    "calm_free_response_wired_linear",
    "compute_wired_port_trust_mask",
    "linearize_wired_closed_loop_volterra",
]
