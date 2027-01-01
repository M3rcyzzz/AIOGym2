"""Causal privileged 100-point Oracle controllers and frozen anchor generator for AIOGym Bench.

Provides:
  - `ExactLinearNow`: strictly causal privileged DMC using the exact current local linearization
    (linear & mechanistic) and true current internal state, with zero future-event/noise foresight.
  - `OracleNMPC`: strictly causal receding-horizon nonlinear MPC warm-started from `ExactLinearNow`
    and the shifted previous plan, running K >= 3 pure `torch.no_grad()` Real-Time Iteration
    Huber-IRLS Gauss-Newton SQP shooting steps through `step_pure(batch.freeze_at(k), ..., calm=True)`
    on the exact Huber control loss with disturbance-variance safety backoff.
  - `compute_frozen_oracle_anchor`: computes per-unit `min(OracleNMPC, ExactLinearNow)` once at
    benchmark release time and writes the permanently frozen `refs.json` anchor.
"""
from __future__ import annotations

from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

import torch

from hflash.control.dmc import (
    DMCSolver,
    SolverAuditTracker,
    StepResponseModel,
    _rfft_1pole,
    effective_horizon,
    step_responses,
)
from hflash.core.linear_kernel import (
    HUBER,
    LEV_STOP,
    apply_output_curve,
    compute_phi,
    huber,
    valve_authority,
    valve_flow,
)
from hflash.core.step import step_pure
from hflash.core.types import FAULT_SLEW_DEGRADE, FAULT_STICK, HORIZON, L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import Obs, permute_action


def _active_actuator_faults(fz: ProcessBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract strictly-causal currently active actuator faults (`stick_mv`, `slew_mult`) from a frozen batch."""
    B, nmv = fz.n, fz.nmv
    dev, dt = fz.device, fz.dtype
    stick_mv = torch.zeros(B, nmv, dtype=torch.bool, device=dev)
    slew_mult = torch.ones(B, nmv, dtype=dt, device=dev)
    fault = fz.faults
    if fault is not None and fault.n_slots > 0:
        on = fault.active
        stick_mv = ((on & (fault.kind == FAULT_STICK))[:, :, None] & fault.mv_mask).any(dim=1)
        is_slew = (on & (fault.kind == FAULT_SLEW_DEGRADE))[:, :, None] & fault.mv_mask
        slew_mult = torch.where(
            is_slew,
            fault.param[:, :, None].to(dt).clamp(1e-3, 1.0),
            torch.ones_like(is_slew, dtype=dt),
        ).amin(dim=1)
    return stick_mv, slew_mult


def _disturbance_zone_backoff(batch: ProcessBatch, base_backoff: float = 0.25) -> torch.Tensor:
    """Compute per-CV disturbance-variance safety backoff (in CV `scale` units) for calm planning."""
    c = batch.c
    n, ncv = batch.n, batch.ncv
    dev, dt = batch.device, batch.dtype
    extra = torch.zeros(n, ncv, dtype=dt, device=dev)
    if "od_s" in c and "od_a" in c:
        od_std = c["od_s"] / torch.sqrt((1.0 - c["od_a"] ** 2).clamp_min(1e-6))
        extra = extra + 0.5 * od_std / c["bandf"].clamp_min(1e-12)
    return (float(base_backoff) + extra).clamp(0.0, 1.5)


@torch.no_grad()
def _calm_input_sequences(
    fz: ProcessBatch,
    st: SimState,
    k: int,
    P: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute exact calm future `(xv_seq, d_seq, w_seq, P0)` for steps `k+1..k+P` with zero MV moves."""
    B, nmv = fz.n, fz.nmv
    ndq = fz.ndq
    c = fz.c
    dt = st.u.dtype
    dev_b = fz.device

    seg0 = torch.zeros(B, dtype=torch.long, device=dev_b)
    P0 = fz.params(seg0, k)
    t0 = fz.task(seg0, k)
    stick_mv, slew_mult = _active_actuator_faults(fz)

    mvm = c["mvm"]
    mvf = c.get("mvf", mvm)
    sl_eff = c["slew"] * slew_mult
    aa = c["aa"]
    fs_base = P0["fs"]
    fd = P0["fd"]
    has_cseat = "c_seat" in c
    has_auth = ("mv_gain" in P0) and ("q_anchor" in c)

    j1 = torch.arange(1, P + 1, device=dev_b, dtype=dt)
    u_tgt = torch.minimum(torch.maximum(st.u, t0["ulo"]), t0["uhi"])
    du_need = (u_tgt - st.u) * mvm
    u_seq = st.u[:, None, :] + torch.clamp(
        du_need[:, None, :],
        -sl_eff[:, None, :] * j1[None, :, None],
        sl_eff[:, None, :] * j1[None, :, None],
    )
    du_need_row = (du_need.abs() > 1e-7).any(dim=-1)
    if not bool(du_need_row.any()):
        ua_seq = u_tgt[:, None, :] + (st.ua - u_tgt)[:, None, :] * aa[:, None, :].pow(j1[None, :, None])
    elif bool(du_need_row.all()):
        ua_seq = _rfft_1pole(u_seq.transpose(1, 2), aa, st.ua).transpose(1, 2).to(dt)
    else:
        # Per-row dispatch (#346): zero-du_need rows stay on exact closed-form decay independent of peers
        ua_seq = u_tgt[:, None, :] + (st.ua - u_tgt)[:, None, :] * aa[:, None, :].pow(j1[None, :, None])
        idx_du = du_need_row.nonzero(as_tuple=False).reshape(-1)
        ua_du = _rfft_1pole(u_seq[idx_du].transpose(1, 2), aa[idx_du], st.ua[idx_du]).transpose(1, 2).to(dt)
        ua_seq[idx_du] = ua_du

    row_moving_stiction = ((fs_base > 0.0) & (((st.ua - u_tgt).abs() > 1e-6) | (du_need.abs() > 1e-6))).any(dim=-1)
    if not bool(row_moving_stiction.any()):
        dl = ua_seq - st.xv[:, None, :]
        fs_eff = (
            fs_base[:, None, :] * (1.0 + c["c_seat"][:, None, :] * torch.exp(-st.xv.clamp_min(0.0)[:, None, :] / 0.12))
            if has_cseat
            else fs_base[:, None, :]
        )
        xv_raw = torch.where(dl.abs() > fs_eff, ua_seq - torch.sign(dl) * fd[:, None, :], st.xv[:, None, :]).clamp(0.0, 1.0)
        xv_seq = torch.where(stick_mv[:, None, :], st.xv[:, None, :], xv_raw)
    else:
        # Per-row moving-stiction dispatch (#346): run sequential stiction recurrence ONLY on rows with
        # active moving stiction without peer-coupled early-exit tolerances, and scatter back by row identity.
        def _stiction_loop_subset(
            ua_sub: torch.Tensor,
            xv0_sub: torch.Tensor,
            fs_sub: torch.Tensor,
            fd_sub: torch.Tensor,
            stick_sub: torch.Tensor,
            cseat_sub: Optional[torch.Tensor],
        ) -> torch.Tensor:
            xv_cur = xv0_sub
            xv_list: list[torch.Tensor] = []
            for j in range(P):
                ua_j = ua_sub[:, j]
                dl_j = ua_j - xv_cur
                fs_j = fs_sub * (1.0 + cseat_sub * torch.exp(-xv_cur.clamp_min(0.0) / 0.12)) if cseat_sub is not None else fs_sub
                xv_n = torch.where(dl_j.abs() > fs_j, ua_j - torch.sign(dl_j) * fd_sub, xv_cur).clamp(0.0, 1.0)
                xv_cur = torch.where(stick_sub, xv_cur, xv_n)
                xv_list.append(xv_cur)
            return torch.stack(xv_list, dim=1)

        if bool(row_moving_stiction.all()):
            xv_seq = _stiction_loop_subset(
                ua_seq, st.xv, fs_base, fd, stick_mv, (c["c_seat"] if has_cseat else None)
            )
        else:
            dl = ua_seq - st.xv[:, None, :]
            fs_eff = (
                fs_base[:, None, :] * (1.0 + c["c_seat"][:, None, :] * torch.exp(-st.xv.clamp_min(0.0)[:, None, :] / 0.12))
                if has_cseat
                else fs_base[:, None, :]
            )
            xv_raw = torch.where(dl.abs() > fs_eff, ua_seq - torch.sign(dl) * fd[:, None, :], st.xv[:, None, :]).clamp(0.0, 1.0)
            xv_seq = torch.where(stick_mv[:, None, :], st.xv[:, None, :], xv_raw)
            idx_ms = row_moving_stiction.nonzero(as_tuple=False).reshape(-1)
            xv_ms = _stiction_loop_subset(
                ua_seq[idx_ms],
                st.xv[idx_ms],
                fs_base[idx_ms],
                fd[idx_ms],
                stick_mv[idx_ms],
                (c["c_seat"][idx_ms] if has_cseat else None),
            )
            xv_seq[idx_ms] = xv_ms

    q_raw = valve_flow(xv_seq, P0["gam"][:, None, :], mvf[:, None, :])
    ue_seq = (
        valve_authority(q_raw, c["q_anchor"][:, None, :], P0["mv_gain"][:, None, :]) * mvf[:, None, :]
        if has_auth
        else q_raw
    )

    if ndq > 0:
        ou_seq = st.ou[:, None, :] * c["ou_a"][:, None, :].pow(j1[None, :, None])
        t_next = (float(k) + j1)[None, :, None]
        d_per = torch.zeros_like(ou_seq)
        if "sin_amp" in c:
            d_per = d_per + c["sin_amp"][:, None, :] * torch.sin(c["sin_w"][:, None, :] * t_next + c["sin_ph"][:, None, :])
        if "per_amp" in c:
            per_w = c["per_w"] if "per_w" in c else c["per_freq"]
            per_ph = c["per_ph"] if "per_ph" in c else c["per_phase"]
            if c["per_amp"].ndim == 3:
                term = c["per_amp"][:, None, :, :] * torch.sin(per_w[:, None, :, :] * t_next[..., None] + per_ph[:, None, :, :])
                d_per = d_per + term.sum(dim=-1)
            else:
                d_per = d_per + c["per_amp"][:, None, :] * torch.sin(per_w[:, None, :] * t_next + per_ph[:, None, :])
        if "pulse_amp" in c:
            arg = torch.cos(c["pulse_w"][:, None, :] * t_next + c["pulse_ph"][:, None, :]) - torch.cos(math.pi * c["pulse_duty"][:, None, :])
            d_per = d_per + c["pulse_amp"][:, None, :] * 0.5 * (1.0 + torch.tanh(c["pulse_sharp"][:, None, :] * arg))
        d_seq = (P0["dlev"][:, None, :] + ou_seq + d_per).clamp(-1.8, 1.8) * c["dact"][:, None, :]
        w_seq = torch.cat((ue_seq, d_seq), dim=-1)
    else:
        d_seq = st.d[:, None, :].expand(B, P, 0)
        w_seq = ue_seq
    return xv_seq, d_seq, w_seq, P0


@torch.no_grad()
def _slice_sim_state(st: SimState, idx: torch.Tensor) -> SimState:
    """Slice every batch tensor in `SimState` along dim 0 without mutating the original."""
    idx_d = idx.to(device=st.u.device, dtype=torch.long)
    kw: dict[str, Any] = {}
    for f in fields(SimState):
        v = getattr(st, f.name)
        kw[f.name] = v[idx_d].clone() if isinstance(v, torch.Tensor) else v
    return SimState(**kw)


@torch.no_grad()
def _calm_free_response_exact_steps(fz: ProcessBatch, state: SimState, k: int, horizon: int) -> torch.Tensor:
    """Exact step-by-step zero-move calm rollout (never re-enters batched FFT fast-path checks, #346)."""
    st = state.clone()
    zero_a = torch.zeros(fz.n, fz.nmv, dtype=fz.dtype, device=fz.device)
    ys: list[torch.Tensor] = []
    gm: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = (
        "adaptive_fast" if len(fz.mech_groups) > 0 else "fixed"
    )
    for j in range(horizon):
        st, _ = step_pure(fz, st, zero_a, k + j, guard_mode=gm, calm=True, unpermute=False)
        ys.append(st.yt)
    return torch.stack(ys, dim=1)  # (B, H, ncv)


@torch.no_grad()
def _calm_free_response_linear_fast_subset(
    fz: ProcessBatch,
    st: SimState,
    P: int,
    d_seq: torch.Tensor,
    w_seq: torch.Tensor,
    P0: dict[str, torch.Tensor],
    phi_eff: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    r_lam: torch.Tensor,
) -> torch.Tensor:
    """Vectorized rfft linear calm free response for a fast-eligible batch (strictly per-row independent, #346)."""
    B, ncv = fz.n, fz.ncv
    nd, nu = fz.nd, fz.nu
    c, dmax = fz.c, fz.dmax
    dt = st.u.dtype
    dev_b = fz.device

    e = phi_eff[:, None, None]
    W_hist = torch.cat((st.buf.flip(1), w_seq), dim=1)  # (B, dmax + 1 + P, nu)
    df = (P0["dead"] / e).clamp(0.0, float(dmax))
    d0 = df.floor().long()
    d1 = (d0 + 1).clamp_max(dmax)
    frac_d = df - d0.to(dt)
    j_ar = torch.arange(P, device=dev_b, dtype=torch.long)
    Wh_t = W_hist.transpose(1, 2)[:, None, :, :].expand(B, ncv, nu, dmax + 1 + P)
    idx0 = dmax + 1 + j_ar[None, None, None, :] - d0[:, :, :, None]
    idx1 = dmax + 1 + j_ar[None, None, None, :] - d1[:, :, :, None]
    ud_seq = (1.0 - frac_d[:, :, :, None]) * torch.gather(Wh_t, 3, idx0) + frac_d[:, :, :, None] * torch.gather(Wh_t, 3, idx1)

    lr = torch.stack((m0 * torch.cos(P0["p1i"] * e), m1 * torch.cos(P0["p2i"] * e)), dim=-1)
    li = torch.stack((m0 * torch.sin(P0["p1i"] * e), m1 * torch.sin(P0["p2i"] * e)), dim=-1)
    cr = torch.stack((P0["c0r"], P0["c1r"]), dim=-1)
    ci = torch.stack((P0["c0i"], P0["c1i"]), dim=-1)
    lam_c = torch.complex(lr, li)
    Kc = P0["K"].unsqueeze(-1) * torch.complex(cr, ci)
    s0_c = torch.complex(st.sr, st.si)

    m_grid = torch.arange(P, device=dev_b, dtype=dt)
    th_lam = torch.stack((P0["p1i"] * e, P0["p2i"] * e), dim=-1)
    r_pow = r_lam.unsqueeze(-1).pow(m_grid)
    ang = th_lam.unsqueeze(-1) * m_grid
    lam_pow = torch.complex(r_pow * torch.cos(ang), r_pow * torch.sin(ang))

    init_cv = ((Kc * s0_c * lam_c).unsqueeze(-1) * lam_pow).real.sum(dim=(2, 3))
    h_eff = ((Kc * (1.0 - lam_c)).unsqueeze(-1) * lam_pow).real.sum(dim=3)
    nfft = 1 << (2 * P - 1).bit_length()
    km_sum = torch.fft.irfft(
        (torch.fft.rfft(ud_seq, n=nfft, dim=-1) * torch.fft.rfft(h_eff, n=nfft, dim=-1)).sum(dim=2),
        n=nfft,
        dim=-1,
    )[..., :P]

    j1 = torch.arange(1, P + 1, device=dev_b, dtype=dt)
    odr_seq = st.odr.unsqueeze(-1) * c["od_a"].unsqueeze(-1).pow(j1)
    od_seq = _rfft_1pole(odr_seq, c["od_l"], st.od)
    bias = (P0["bias"] if "bias" in P0 else c["bias"]).unsqueeze(-1)
    fast_seq = init_cv + km_sum + bias + od_seq

    nlag = c["nlag"]
    if bool((nlag > 0).any()):
        al = torch.exp(-phi_eff[:, None] / P0["tlag"].clamp_min(1e-12))
        l1_seq = _rfft_1pole(fast_seq, al, st.l1)
        if bool((nlag > 1).any()):
            l2_seq = _rfft_1pole(l1_seq, al, st.l2)
            fl_seq = torch.where(nlag.unsqueeze(-1) == 0, fast_seq, torch.where(nlag.unsqueeze(-1) == 1, l1_seq, l2_seq))
        else:
            fl_seq = torch.where(nlag.unsqueeze(-1) == 0, fast_seq, l1_seq)
    else:
        fl_seq = fast_seq

    ig = c["integ"] > 0
    if bool(ig.any()):
        lam_ig = c["lam"]
        tint = c["tint"].clamp_min(1e-12)
        vc = c["vc"]
        a_v = 1.0 + lam_ig / tint
        # Strictly per-channel integrating dispatch (#346): no peer's lam_ig, unstable a_v, or LEV_STOP clamp
        # can ever change another channel's or another unit's integration path!
        pure_ig = ig & (lam_ig.abs() <= 1e-12)
        damp_ig = ig & (lam_ig.abs() > 1e-12) & (a_v <= 1.0001)
        unstab_ig = ig & (a_v > 1.0001)

        v_un = torch.zeros_like(fl_seq)
        if bool(pure_ig.any()):
            v_pure = st.v.unsqueeze(-1) + fl_seq.cumsum(dim=-1) / tint.unsqueeze(-1)
            v_un = torch.where(pure_ig.unsqueeze(-1), v_pure, v_un)
        if bool(damp_ig.any()):
            a_v_safe = torch.where(damp_ig, a_v, torch.zeros_like(a_v))
            inp_v = (fl_seq - (lam_ig * vc).unsqueeze(-1)) / tint.unsqueeze(-1)
            a_v_pow = a_v_safe.unsqueeze(-1).pow(m_grid)
            v_damp = st.v.unsqueeze(-1) * (a_v_pow * a_v_safe.unsqueeze(-1)) + torch.fft.irfft(
                torch.fft.rfft(inp_v, n=nfft, dim=-1) * torch.fft.rfft(a_v_pow, n=nfft, dim=-1),
                n=nfft,
                dim=-1,
            )[..., :P]
            v_un = torch.where(damp_ig.unsqueeze(-1), v_damp, v_un)

        hit_stop_ch = ((v_un < LEV_STOP[0]) | (v_un > LEV_STOP[1])).any(dim=-1) & (pure_ig | damp_ig)
        need_loop_ch = unstab_ig | hit_stop_ch
        need_loop_row = need_loop_ch.any(dim=-1)
        if bool(need_loop_row.any()):
            idx_ig = need_loop_row.nonzero(as_tuple=False).reshape(-1)
            v_cur = st.v[idx_ig]
            fl_sub = fl_seq[idx_ig]
            lam_sub = lam_ig[idx_ig]
            vc_sub = vc[idx_ig]
            tint_sub = tint[idx_ig]
            vh: list[torch.Tensor] = []
            for j in range(P):
                v_cur = (v_cur + (fl_sub[:, :, j] + lam_sub * (v_cur - vc_sub)) / tint_sub).clamp(*LEV_STOP)
                vh.append(v_cur)
            v_loop = torch.stack(vh, dim=-1)
            ch_sub = need_loop_ch[idx_ig].unsqueeze(-1)
            v_un[idx_ig] = torch.where(ch_sub, v_loop, v_un[idx_ig])
        v_seq = torch.where(ig.unsqueeze(-1), v_un.clamp(*LEV_STOP), fl_seq)
    else:
        v_seq = fl_seq

    v_bp = v_seq.transpose(1, 2).clamp(-60.0, 60.0)
    ck = c.get("curve_kind")
    wb = P0.get("wb", c.get("wb"))
    wc = P0.get("wc", c.get("wc"))
    y_bp = apply_output_curve(
        v_bp,
        P0["wa"][:, None, :],
        curve_kind=(ck[:, None, :] if ck is not None else None),
        wb=(wb[:, None, :] if wb is not None else None),
        wc=(wc[:, None, :] if wc is not None else None),
    )
    if nd > 0 and "dvsel" in c:
        dv_vals = torch.gather(d_seq[:, :, :nd], 2, c["dvsel"][:, None, :].expand(B, P, ncv))
        y_bp = torch.where(c["dvr"][:, None, :] > 0, dv_vals, y_bp)
    return y_bp * c["rowm"][:, None, :]


@torch.no_grad()
def calm_free_response_linear(fz: ProcessBatch, st: SimState, k: int, P: int) -> Optional[torch.Tensor]:
    """Per-row independent vectorized cuFFT/rfft calm free response for frozen linear `ProcessBatch` (#346).

    Evaluates time-varying `warp` (`|phi_end - phi0| / phi0 > 0.25`) and unstable-pole (`r_lam > 1.0001`)
    fallback predicates strictly per unit:
      - If all units are fast-eligible, runs the single vectorized FFT kernel with zero extra copies.
      - If all units require exact step-by-step rollout (or `mech_groups` / `P < 4`), returns `None`.
      - If mixed, runs vectorized FFT on the fast subset and exact `step_pure` rollout on the slow subset,
        scattering both back by original unit identity so no peer's trajectory can ever alter another unit.
    """
    if len(fz.mech_groups) > 0 or P < 4:
        return None
    B, ncv = fz.n, fz.ncv
    nd = fz.nd
    c = fz.c
    dev_b = fz.device

    xv_seq, d_seq, w_seq, P0 = _calm_input_sequences(fz, st, k, P)
    phi0 = compute_phi(xv_seq[:, 0], d_seq[:, 0], c, nd=nd)
    has_warp = c["warp"] > 0
    if bool(has_warp.any()):
        phi_end = compute_phi(xv_seq[:, -1], d_seq[:, -1], c, nd=nd)
        warp_fallback = has_warp & (((phi_end - phi0).abs() / phi0.clamp_min(1e-3)) > 0.25)
        phi_eff = torch.where(has_warp, 0.5 * (phi0 + phi_end), phi0)
    else:
        warp_fallback = torch.zeros(B, dtype=torch.bool, device=dev_b)
        phi_eff = phi0

    e = phi_eff[:, None, None]
    m0, m1 = torch.exp(P0["p1r"] * e), torch.exp(P0["p2r"] * e)
    r_lam = torch.stack((m0, m1), dim=-1)
    pole_fallback = (r_lam > 1.0001).flatten(1).any(dim=-1)
    row_fallback = warp_fallback | pole_fallback

    if not bool(row_fallback.any()):
        return _calm_free_response_linear_fast_subset(fz, st, P, d_seq, w_seq, P0, phi_eff, m0, m1, r_lam)
    if bool(row_fallback.all()):
        return None

    idx_fast = (~row_fallback).nonzero(as_tuple=False).reshape(-1)
    idx_slow = row_fallback.nonzero(as_tuple=False).reshape(-1)
    P0_fast = {pk: pv[idx_fast] for pk, pv in P0.items()}
    y_fast = _calm_free_response_linear_fast_subset(
        fz.select_units(idx_fast),
        _slice_sim_state(st, idx_fast),
        P,
        d_seq[idx_fast],
        w_seq[idx_fast],
        P0_fast,
        phi_eff[idx_fast],
        m0[idx_fast],
        m1[idx_fast],
        r_lam[idx_fast],
    )
    y_slow = _calm_free_response_exact_steps(
        fz.select_units(idx_slow),
        _slice_sim_state(st, idx_slow),
        k,
        P,
    )
    out = torch.empty((B, P, ncv), dtype=y_fast.dtype, device=dev_b)
    out[idx_fast] = y_fast
    out[idx_slow] = y_slow.to(dtype=out.dtype)
    return out


def _repeat_sim_state(st: SimState, reps: int) -> SimState:
    """Repeat every batch tensor in `SimState` along dim 0 `reps` times (for batched candidate evaluation)."""
    from dataclasses import fields

    kw = {}
    for f in fields(SimState):
        v = getattr(st, f.name)
        if isinstance(v, torch.Tensor):
            kw[f.name] = v.repeat(reps, *([1] * (v.ndim - 1)))
        else:
            kw[f.name] = v
    return SimState(**kw)


def _merge_sim_state(mask: torch.Tensor, s_new: SimState, s_old: SimState) -> SimState:
    """Elementwise per-episode merge `where(mask, s_new, s_old)` across all `SimState` tensors."""
    from dataclasses import fields

    kw = {}
    for f in fields(SimState):
        a = getattr(s_new, f.name)
        b = getattr(s_old, f.name)
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            m = mask.to(a.device).view(-1, *([1] * (a.ndim - 1)))
            kw[f.name] = torch.where(m, a, b)
        else:
            kw[f.name] = a
    return SimState(**kw)


class ExactLinearNow:
    """Strictly causal exact-current-model DMC (`PrivilegedController`).

    Knows the exact plant parameters at decision `k` (via `batch.freeze_at(k)`) and the exact
    current internal state `state`, with zero knowledge of future events or future stochastic noise.
    Supports both linear and mechanistic `ProcessBatch` seamlessly.
    """

    PRIVILEGED: bool = True
    CAUSAL: bool = True

    def __init__(
        self,
        *,
        horizon: int = 60,
        move_suppression: float = 1.0,
        zone_backoff: float = 0.20,
        relinearize_every: int = 5,
        use_steady_layer: bool = True,
        auto_horizon: bool = True,
        fast_mech_free: bool = True,
        obs_gain: Optional[float] = None,
        integ_l1: Optional[float] = None,
        integ_l2: Optional[float] = None,
        steady_iters: int = 6,
        qp_iters: int = 8,
        steady_retry_iters: int = 18,
        qp_retry_iters: int = 16,
        on_unconverged: Literal["approx", "hold", "raise"] = "approx",
        rate_constraint_mode: Literal["box_approx", "slew_exact"] = "box_approx",
        block_execution: Literal["zoh", "ramp"] = "zoh",
    ) -> None:
        self.horizon = int(horizon)
        self.move_suppression = float(move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.relinearize_every = max(1, int(relinearize_every))
        self.use_steady_layer = bool(use_steady_layer)
        self.auto_horizon = bool(auto_horizon)
        self.fast_mech_free = bool(fast_mech_free)
        self.steady_iters = int(steady_iters)
        self.qp_iters = int(qp_iters)
        self.steady_retry_iters = int(steady_retry_iters)
        self.qp_retry_iters = int(qp_retry_iters)
        self.on_unconverged: Literal["approx", "hold", "raise"] = on_unconverged
        self.rate_constraint_mode: Literal["box_approx", "slew_exact"] = rate_constraint_mode
        self.block_execution: Literal["zoh", "ramp"] = block_execution
        self._audit = SolverAuditTracker()
        # Smith-stable dead-time/stiction observer gains (automatically softer for heavy/damped modes)
        if obs_gain is not None:
            self.obs_gain = float(obs_gain)
        elif self.move_suppression >= 5.0:
            self.obs_gain = 0.40
        elif self.move_suppression >= 2.0:
            self.obs_gain = 0.60
        else:
            self.obs_gain = 0.85
        if integ_l1 is not None:
            self.integ_l1 = float(integ_l1)
        elif self.move_suppression >= 5.0:
            self.integ_l1 = 0.28
        elif self.move_suppression >= 2.0:
            self.integ_l1 = 0.45
        else:
            self.integ_l1 = 0.65
        if integ_l2 is not None:
            self.integ_l2 = float(integ_l2)
        elif self.move_suppression >= 5.0:
            self.integ_l2 = 0.015
        elif self.move_suppression >= 2.0:
            self.integ_l2 = 0.035
        else:
            self.integ_l2 = 0.08
        self._solver: Optional[DMCSolver] = None
        self._sr: Optional[StepResponseModel] = None
        self._last_seg: Optional[torch.Tensor] = None
        self._last_k: int = -10**9
        self._y_free: Optional[torch.Tensor] = None
        self._prev_u: Optional[torch.Tensor] = None
        self._last_step_k: int = -10**9
        self._mech_ss: Optional[list[dict[str, torch.Tensor]]] = None

    def reset(self, batch: ProcessBatch) -> None:
        self._solver = None
        self._sr = None
        self._last_seg = None
        self._last_k = -10**9
        self._y_free = None
        self._prev_u = None
        self._last_step_k = -10**9
        self._mech_ss = None
        self._audit.reset()

    def solver_audit(self) -> dict[str, Any]:
        """Return cumulative per-episode solver convergence, retry, and feasibility diagnostics."""
        return self._audit.summary()

    def resume(self, batch: ProcessBatch) -> None:
        # New window carries fresh segment schedule; force clean relinearization at step 0 of new window
        # (state-space mech predictor stays continuous from state.mx/state.v with zero wipeout!)
        self._solver = None
        self._sr = None
        self._last_seg = None
        self._last_k = -10**9
        self._mech_ss = None

    @torch.no_grad()
    def _ensure_model(self, batch: ProcessBatch, fz: ProcessBatch, state: SimState, k: int) -> tuple[StepResponseModel, DMCSolver]:
        seg = batch.seg_at(k)
        ramp_active = (batch.ramp[batch.ar, seg] > 0) & (k < batch.seg_k[batch.ar, seg] + batch.ramp[batch.ar, seg].ceil().long())
        P0 = fz.params(torch.zeros(fz.n, dtype=torch.long, device=fz.device))
        is_nl = bool(
            len(batch.mech_groups) > 0
            or (batch.c["warp"] > 0).any()
            or ("curve_kind" in batch.c and (batch.c["curve_kind"] > 0).any())
            or (P0["wa"].abs() > 1e-4).any()
            or ((P0["gam"] - 1.0).abs() > 1e-4).any()
            or ("mv_gain" in P0 and ((P0["mv_gain"] - 1.0).abs() > 1e-4).any())
        )
        need_refresh = (
            self._solver is None
            or self._last_seg is None
            or not bool((seg == self._last_seg).all())
            or ((bool(ramp_active.any()) or is_nl) and (k - self._last_k) >= self.relinearize_every)
        )
        if need_refresh:
            eff_h = effective_horizon(fz, self.horizon, seg=0, margin=40, max_horizon=200) if self.auto_horizon else self.horizon
            sr = step_responses(fz, seg=0, k=0, horizon=eff_h, state=state, apply_public_perm=False)
            solver = DMCSolver(
                sr.S_pub,
                horizon=eff_h,
                move_suppression=self.move_suppression,
                zone_backoff=self.zone_backoff,
                use_steady_layer=self.use_steady_layer,
                steady_iters=self.steady_iters,
                qp_iters=self.qp_iters,
                steady_retry_iters=self.steady_retry_iters,
                qp_retry_iters=self.qp_retry_iters,
                on_unconverged=self.on_unconverged,
                rate_constraint_mode=self.rate_constraint_mode,
                block_execution=self.block_execution,
                integ=sr.integ,
                zone_weight_ratio=sr.zone_weight_ratio_pub,
            )
            self._sr = sr
            self._solver = solver
            self._last_seg = seg.clone()
            self._last_k = int(k)
            if self.fast_mech_free and len(fz.mech_groups) > 0:
                self._mech_ss = self._build_mech_ss(fz, state, P0)
            else:
                self._mech_ss = None
        assert self._sr is not None and self._solver is not None
        return self._sr, self._solver

    @torch.no_grad()
    def _build_mech_ss(
        self,
        fz: ProcessBatch,
        state: SimState,
        P0: dict[str, torch.Tensor],
    ) -> list[dict[str, torch.Tensor]]:
        """Cache exact linearized decision maps `(Phi, Gam, C, D, d_const)` for zero-ODE-step mech free response."""
        dev, dt, nu, nmv, dmax = fz.device, fz.dtype, fz.nu, fz.nmv, fz.dmax
        on_dev = dev.type != "cpu"
        din_shift = P0.get("din_shift")
        cache: list[dict[str, torch.Tensor]] = []
        for g in fz.mech_groups:
            gi, ar, m = g.idx, g.ar, g.m
            p_op = g.P[ar, 0]
            if din_shift is not None:
                is_mv_w = g.chan < nmv
                din_eff = torch.where(is_mv_w, g.din + din_shift[gi].round().long(), g.din).clamp(0, dmax)
            else:
                din_eff = g.din.clamp_max(dmax)
            chan_c = g.chan.clamp_max(max(nu - 1, 0))
            valid_ch = (g.chan < nu).to(dt)
            x_op = state.mx[gi, : m.nx]
            w_op = g.wbase + (g.wscale * valid_ch) * state.buf[gi[:, None], din_eff, chan_c]
            _, y_lin, Phi, Gam, C, D = m.linear_decision_map(x_op, w_op, p_op, on_device=on_dev)
            x_step1 = m.advance(x_op, w_op, p_op, guard_mode="fixed")
            d_const = (x_step1 - x_op).to(device=dev, dtype=dt)
            cache.append(
                dict(
                    x_lin=x_op.clone(),
                    w_lin=w_op.clone(),
                    y_lin=y_lin.to(device=dev, dtype=dt),
                    d_const=d_const,
                    Phi=Phi.to(device=dev, dtype=dt),
                    Gam=Gam.to(device=dev, dtype=dt),
                    C=C.to(device=dev, dtype=dt),
                    D=D.to(device=dev, dtype=dt),
                    din_eff=din_eff,
                )
            )
        return cache

    @torch.no_grad()
    def _mech_free_response_ss(self, fz: ProcessBatch, state: SimState, k: int, P: int) -> torch.Tensor:
        """Exact linearized state-space free response for mechanistic batches (0 extra ODE steps, exact aa/Sd/Sq/din!)."""
        B, ncv, nu, nd, dmax = fz.n, fz.ncv, fz.nu, fz.nd, fz.dmax
        dev, dt, c = fz.device, fz.dtype, fz.c
        _, d_seq, w_seq, P0 = _calm_input_sequences(fz, state, k, P)
        W_hist = torch.cat((state.buf.flip(1), w_seq), dim=1)  # (B, dmax + 1 + P, nu)
        j_ar = torch.arange(P, device=dev, dtype=torch.long)

        if self._mech_ss is None or len(self._mech_ss) != len(fz.mech_groups):
            self._mech_ss = self._build_mech_ss(fz, state, P0)

        v_all = torch.zeros(B, P, ncv, dtype=dt, device=dev)
        mrow = c["mrow"] > 0
        for g, ss in zip(fz.mech_groups, self._mech_ss):
            gi, m = g.idx, g.m
            mg = gi.numel()
            din_eff = ss["din_eff"]
            chan_c = g.chan.clamp_max(max(nu - 1, 0))
            valid_ch = (g.chan < nu).to(dt)
            # Vectorized gather of delayed future inputs win_seq: (mg, P, nw)
            idx_t = dmax + 1 + j_ar[None, :, None] - din_eff[:, None, :]  # (mg, P, nw)
            wh_g = W_hist[gi]  # (mg, dmax + 1 + P, nu)
            w_shell_seq = wh_g[torch.arange(mg, device=dev)[:, None, None], idx_t, chan_c[:, None, :]]
            win_seq = g.wbase[:, None, :] + (g.wscale * valid_ch)[:, None, :] * w_shell_seq
            dW = win_seq - ss["w_lin"][:, None, :]  # (mg, P, nw)

            # Anchor step-0 linear prediction offset against true state.v so window transitions & nonlinear drift stay continuous
            dx = state.mx[gi, : m.nx] - ss["x_lin"]
            w_now = g.wbase + (g.wscale * valid_ch) * state.buf[gi[:, None], din_eff, chan_c]
            y0_lin = ss["y_lin"] + (ss["C"] @ dx[..., None])[..., 0] + (ss["D"] @ (w_now - ss["w_lin"])[..., None])[..., 0]
            v0_lin = (y0_lin - g.rlo) / g.rspan.clamp_min(1e-12)

            Phi, Gam, d_const = ss["Phi"], ss["Gam"], ss["d_const"]
            X_traj = torch.empty(mg, P, m.nx, dtype=dt, device=dev)
            for j in range(P):
                dx = d_const + (Phi @ dx[..., None])[..., 0] + (Gam @ dW[:, j, :, None])[..., 0]
                X_traj[:, j] = dx
            Y_traj = (
                ss["y_lin"][:, None, :]
                + torch.matmul(ss["C"][:, None, :, :], X_traj[..., None])[..., 0]
                + torch.matmul(ss["D"][:, None, :, :], dW[..., None])[..., 0]
            )
            V_traj = ((Y_traj - g.rlo[:, None, :]) / g.rspan[:, None, :].clamp_min(1e-12)).clamp(-60.0, 60.0).nan_to_num(0.0, 0.0, 0.0)

            orow = g.orow
            orow_c = orow.clamp_max(max(ncv - 1, 0))
            use_m = (orow < ncv) & mrow[gi[:, None], orow_c]
            b_sel, y_sel = use_m.nonzero(as_tuple=True)
            if b_sel.numel() > 0:
                b_g = gi[b_sel]
                r_g = orow[b_sel, y_sel]
                v_off = state.v[b_g, r_g] - v0_lin[b_sel, y_sel]
                v_all[b_g, :, r_g] = (V_traj[b_sel, :, y_sel] + v_off[:, None]).clamp(-60.0, 60.0)

        ck = c.get("curve_kind")
        wb = P0.get("wb", c.get("wb"))
        wc = P0.get("wc", c.get("wc"))
        y_bp = apply_output_curve(
            v_all,
            P0["wa"][:, None, :],
            curve_kind=(ck[:, None, :] if ck is not None else None),
            wb=(wb[:, None, :] if wb is not None else None),
            wc=(wc[:, None, :] if wc is not None else None),
        )
        if nd > 0 and "dvsel" in c:
            dv_vals = torch.gather(d_seq[:, :, :nd], 2, c["dvsel"][:, None, :].expand(B, P, ncv))
            y_bp = torch.where(c["dvr"][:, None, :] > 0, dv_vals, y_bp)
        return y_bp * c["rowm"][:, None, :]

    @torch.no_grad()
    def _calm_free_response(self, fz: ProcessBatch, state: SimState, k: int, horizon: int) -> torch.Tensor:
        """Roll out frozen causal plant with zero MV moves and zero future noise to get exact free response."""
        fast_y = calm_free_response_linear(fz, state, k, horizon)
        if fast_y is not None:
            return fast_y
        return _calm_free_response_exact_steps(fz, state, k, horizon)

    @torch.no_grad()
    def _dmc_free_response(self, sr: StepResponseModel, state: SimState, k: int, P: int) -> torch.Tensor:
        """Exact noiseless causal DMC free-response recursion for stiff mechanistic ODEs (0 extra ODE steps)."""
        B, ncv = state.yt.shape
        dev, dt = state.yt.device, state.yt.dtype
        integ = sr.integ.to(dev)
        if self._y_free is None or self._prev_u is None or self._y_free.shape != (B, P + 1, ncv) or k != self._last_step_k + 1:
            self._y_free = state.yt[:, None, :].expand(B, P + 1, ncv).clone()
            self._prev_u = state.xv.clone()
            self._last_step_k = int(k)
            return self._y_free[:, 1:]

        # 1. Shift free response left by 1 step
        tail_sr = self._y_free[:, -1:]
        tail_ig = 2.0 * self._y_free[:, -1:] - self._y_free[:, -2:-1]
        tail = torch.where(integ[:, None, :], tail_ig, tail_sr)
        yf = torch.cat((self._y_free[:, 1:], tail), dim=1)

        # 2. Superpose realized stem move du = xv(k) - xv(k-1) (avoids phantom steps under valve stiction)
        du = state.xv - self._prev_u
        S = sr.S.to(dev, dt)
        S_tail_sr = S[:, P : P + 1]
        S_tail_ig = 2.0 * S[:, P : P + 1] - S[:, P - 1 : P]
        S_last = torch.where(integ[:, None, :, None], S_tail_ig, S_tail_sr)
        S_shift = torch.cat((S[:, 1 : P + 1], S_last), dim=1)  # (B, P+1, ncv, nmv)
        yf = yf + torch.einsum("blij,bj->bli", S_shift, du)

        # 3. Smith-stable causal output innovation (damped under long dead times / stiction)
        innov = state.yt - yf[:, 0]
        t_grid = torch.arange(P + 1, dtype=dt, device=dev)[None, :, None]
        sr_corr = (self.obs_gain * innov)[:, None, :]
        ig_corr = (self.integ_l1 * innov)[:, None, :] + (self.integ_l2 * innov)[:, None, :] * t_grid
        yf = yf + torch.where(integ[:, None, :], ig_corr, sr_corr)

        self._y_free = yf
        self._prev_u = state.xv.clone()
        self._last_step_k = int(k)
        return yf[:, 1:]

    @torch.no_grad()
    def plan_positions(
        self,
        batch: ProcessBatch,
        state: SimState,
        k: int,
        plan_horizon: Optional[int] = None,
        *,
        fz: Optional[ProcessBatch] = None,
    ) -> torch.Tensor:
        """Compute canonical-order planned MV positions `(plan_horizon, B, nmv)` for warm-starting `OracleNMPC`."""
        H_out = int(plan_horizon or self.horizon)
        if fz is None:
            fz = batch.freeze_at(k)
        sr, solver = self._ensure_model(batch, fz, state, k)
        if self.fast_mech_free and len(fz.mech_groups) > 0:
            y_free_raw = self._mech_free_response_ss(fz, state, k, solver.P)
        else:
            y_free_raw = self._calm_free_response(fz, state, k, solver.P)

        c = fz.c
        t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=fz.device))
        scale_ref = sr.scale0.to(device=fz.device, dtype=y_free_raw.dtype).clamp_min(1e-12)
        tgt = torch.where(c["rst"] > 0, t_task["rtgt"], state.target)
        y_free_rel = (y_free_raw - tgt[:, None, :]) / scale_ref[:, None, :]
        z_lo_rel = (t_task["lo"] - tgt) / scale_ref
        z_hi_rel = (t_task["hi"] - tgt) / scale_ref
        slew = c["slew"].clamp_min(1e-12)
        u_lo_rel = (t_task["ulo"] - state.u) / slew
        u_hi_rel = (t_task["uhi"] - state.u) / slew
        stick_mv, slew_mult = _active_actuator_faults(fz)
        mvm_eff = c["mvm"] * (~stick_mv).to(fz.dtype)

        X_slew = solver.solve(
            y_free_rel,
            y_target=torch.zeros_like(tgt),
            cv_is_tracked=c["trk"],
            cv_is_zone=c["zon"],
            cv_priority=t_task["cvw"],
            cv_mask=c["rowm"],
            z_lo=z_lo_rel,
            z_hi=z_hi_rel,
            u_lo_rel=u_lo_rel,
            u_hi_rel=u_hi_rel,
            mv_mask=mvm_eff,
            slew_scale=slew_mult,
            full_plan=True,
        )  # (B, M, nmv) cumulative moves in slew units at knots solver.MT
        self._audit.record(solver)
        X_step = solver.expand_plan(X_slew, H_out)  # (B, H_out, nmv) matching solver.block_execution
        u_step = torch.minimum(
            torch.maximum(state.u[:, None, :] + X_step * slew[:, None, :], t_task["ulo"][:, None, :]),
            t_task["uhi"][:, None, :],
        )  # (B, H_out, nmv)
        return u_step.transpose(0, 1).contiguous()  # (H_out, B, nmv)

    @torch.no_grad()
    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Obs) -> torch.Tensor:
        """Compute strictly causal exact-model DMC move `(B, nmv)` in public MV order."""
        fz = batch.freeze_at(k)
        U_plan = self.plan_positions(batch, state, k, plan_horizon=1, fz=fz)  # (1, B, nmv)
        c = batch.c
        stick_mv, slew_mult = _active_actuator_faults(fz)
        slew_eff = (c["slew"] * slew_mult).clamp_min(1e-12)
        a_can = ((U_plan[0] - state.u) / slew_eff).clamp(-1.0, 1.0) * c["mvm"] * (~stick_mv).to(batch.dtype)
        if batch.mv_perm is not None:
            return permute_action(a_can, batch.mv_perm)
        return a_can


def _sqp_knots(horizon: int) -> list[int]:
    """Select compact move-blocking knot indices in `[0, horizon)` for Gauss-Newton SQP."""
    h = int(horizon)
    if h <= 6:
        return list(range(h))
    base = [0, 1, 2, 3, 5, 8, 12, 16, 22, 30]
    return [t for t in base if t < h]


def _build_knot_jacobian(S_can: torch.Tensor, horizon: int, knots: list[int], mvm: torch.Tensor) -> torch.Tensor:
    """Build `(B, H*ncv, M*nmv)` step-response Jacobian mapping knot increments to outputs `0..H-1`."""
    B, L1, ncv, nmv = S_can.shape
    M = len(knots)
    A = torch.zeros(B, horizon, ncv, M, nmv, dtype=torch.float64, device=S_can.device)
    S64 = S_can.to(torch.float64) * mvm[:, None, None, :].to(torch.float64)
    for mi, tm in enumerate(knots):
        for j in range(tm, horizon):
            lag = min(j - tm + 1, L1 - 1)
            A[:, j, :, mi, :] = S64[:, lag, :, :]
    return A.reshape(B, horizon * ncv, M * nmv)


def _expand_knot_increments(dtheta: torch.Tensor, horizon: int, knots: list[int]) -> torch.Tensor:
    """Map knot increments `(B, M, nmv)` to cumulative MV trajectory perturbation `(H, B, nmv)`."""
    B, M, nmv = dtheta.shape
    dU = torch.zeros(horizon, B, nmv, dtype=dtheta.dtype, device=dtheta.device)
    for mi, tm in enumerate(knots):
        dU[tm:] = dU[tm:] + dtheta[:, mi, :][None, :, :]
    return dU


class OracleNMPC:
    """Strictly causal Nonlinear MPC 100-point anchor (`PrivilegedController`).

    Runs 100% under `torch.no_grad()` (zero PyTorch autograd). At each replanning step:
      1. Freezes the causal plant via `fz = batch.freeze_at(k)` (zero future events, zero future noise).
      2. Generates warm-start candidates from Hold, shifted previous plan, and scaled `ExactLinearNow`.
      3. Evaluates candidates on exact Huber control loss (with disturbance-variance zone safety margin)
         using `step_pure(fz, state.clone(), ..., calm=True)`.
      4. Runs `iters >= 3` Real-Time Iteration Huber-IRLS Gauss-Newton SQP steps (relinearizing along
         the nonlinear trajectory for mechanistic/nonlinear plants) with trust-region acceptance on
         the true nonlinear forward rollout.
    """

    PRIVILEGED: bool = True
    CAUSAL: bool = True

    def __init__(
        self,
        *,
        horizon: int = 32,
        iters: int = 4,
        every: int = 1,
        tail_steps: int = 6,
        tail_weight: float = 4.0,
        gains: tuple[float, ...] = (0.35, 0.75, 1.0, 1.35),
        zone_backoff: float = 0.15,
        init_trust_step: float = 0.6,
        lbfgs_history: int = 3,
        linear_horizon: int = 60,
        auto_horizon: bool = False,
        steady_iters: int = 6,
        qp_iters: int = 8,
        steady_retry_iters: int = 18,
        qp_retry_iters: int = 16,
        on_unconverged: Literal["approx", "hold", "raise"] = "approx",
    ) -> None:
        if iters < 3:
            raise ValueError(f"OracleNMPC requires K >= 3 optimization steps per replan, got iters={iters}")
        self.horizon = int(horizon)
        self.iters = int(iters)
        self.every = max(1, int(every))
        self.tail_steps = min(int(tail_steps), self.horizon)
        self.tail_weight = float(tail_weight)
        self.gains = tuple(float(g) for g in gains)
        self.zone_backoff = float(zone_backoff)
        self.init_trust_step = float(init_trust_step)
        self.lbfgs_history = max(1, int(lbfgs_history))
        self.auto_horizon = bool(auto_horizon)
        self._eff_horizon: int = int(horizon)
        self._linear = ExactLinearNow(
            horizon=max(linear_horizon, self.horizon),
            zone_backoff=zone_backoff,
            relinearize_every=max(5, self.every),
            auto_horizon=self.auto_horizon,
            steady_iters=steady_iters,
            qp_iters=qp_iters,
            steady_retry_iters=steady_retry_iters,
            qp_retry_iters=qp_retry_iters,
            on_unconverged=on_unconverged,
        )
        self._plan: Optional[torch.Tensor] = None  # (H, B, nmv) canonical MV positions
        self._eta: Optional[torch.Tensor] = None   # (B,) per-episode trust-region radius
        self._w: Optional[torch.Tensor] = None     # (H,) horizon weights
        self._backoff: Optional[torch.Tensor] = None  # (B, ncv) disturbance-variance zone backoff

    def reset(self, batch: ProcessBatch) -> None:
        self._linear.reset(batch)
        self._plan = None
        eff_h = (
            effective_horizon(batch, self.horizon, seg=0, margin=16, max_horizon=max(self.horizon, 64))
            if self.auto_horizon
            else self.horizon
        )
        self._eff_horizon = int(eff_h)
        self._eta = torch.full((batch.n,), self.init_trust_step, dtype=batch.dtype, device=batch.device)
        w = torch.ones(self._eff_horizon, dtype=batch.dtype, device=batch.device)
        ts = min(self.tail_steps, self._eff_horizon)
        if ts > 0 and self.tail_weight > 0:
            w[-ts:] = w[-ts:] + (self.tail_weight / float(ts))
        self._w = w / w.sum()
        self._backoff = _disturbance_zone_backoff(batch, base_backoff=self.zone_backoff)

    def solver_audit(self) -> dict[str, Any]:
        """Return cumulative solver audit from the underlying linearized warm-start solver."""
        return self._linear.solver_audit()

    def resume(self, batch: ProcessBatch) -> None:
        self._linear.resume(batch)
        # Keep carried plan across window boundary (`own-stay`), refresh backoff for batch device/dtype
        self._backoff = _disturbance_zone_backoff(batch, base_backoff=self.zone_backoff)
        if self._eta is None or self._eta.shape[0] != batch.n:
            self._eta = torch.full((batch.n,), self.init_trust_step, dtype=batch.dtype, device=batch.device)

    @torch.no_grad()
    def _rollout_huber_cost(
        self,
        fz: ProcessBatch,
        state0: SimState,
        k0: int,
        U: torch.Tensor,
        *,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
        return_sqp: bool = False,
        stick_mv: Optional[torch.Tensor] = None,
        slew_mult: Optional[torch.Tensor] = None,
    ) -> Any:
        """Exact nonlinear Huber control objective along planned canonical MV positions `U (H, B, nmv)`."""
        assert self._w is not None and self._backoff is not None
        c = fz.c
        H, B, nmv = U.shape
        ncv = fz.ncv
        if stick_mv is None or slew_mult is None:
            stick_mv, slew_mult = _active_actuator_faults(fz)
        slew = (c["slew"] * slew_mult).clamp_min(1e-12)
        mvm = c["mvm"] * (~stick_mv).to(U.dtype)
        band = c["bandf"].clamp_min(1e-12)
        trk = c["trk"]
        zon = c["zon"]
        rst = c["rst"] > 0
        has_zon = bool((zon > 0).any())
        t0 = fz.task(torch.zeros(B, dtype=torch.long, device=fz.device))
        cvw = t0["cvw"]

        st = state0.clone()
        total = torch.zeros(B, dtype=U.dtype, device=U.device)
        backoff_phys = self._backoff * band
        n_row = (trk + zon).sum(dim=-1).clamp_min(1.0)
        eff_gm: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = (
            guard_mode if len(fz.mech_groups) > 0 else "fixed"
        )

        if return_sqp:
            g_y = torch.zeros(B, H, ncv, dtype=torch.float64, device=U.device)
            h_y = torch.zeros(B, H, ncv, dtype=torch.float64, device=U.device)
            u_seq = torch.zeros(H, B, nmv, dtype=torch.float64, device=U.device)
            st_mid: Optional[SimState] = None
            j_mid = min(4, max(0, H // 3))
            inv_b = (1.0 / band).to(torch.float64)
            inv_b2 = inv_b * inv_b
            trk_scale = ((cvw / n_row[:, None]) * trk).to(torch.float64)
            zon_scale = (10.0 / n_row[:, None] * zon).to(torch.float64) if has_zon else None
            safe_scale = (2.0 / n_row[:, None] * zon).to(torch.float64) if has_zon else None
            w64 = self._w.to(torch.float64)

        for j in range(H):
            u_prev = st.u
            a = ((U[j] - u_prev) / slew).clamp(-1.0, 1.0) * mvm
            st, out = step_pure(fz, st, a, k0 + j, guard_mode=eff_gm, calm=True, unpermute=False)
            step_l = out.loss
            if has_zon:
                zlo_safe = out.zlo + backoff_phys
                zhi_safe = out.zhi - backoff_phys
                mid = 0.5 * (out.zlo + out.zhi)
                zlo_safe = torch.minimum(zlo_safe, mid)
                zhi_safe = torch.maximum(zhi_safe, mid)
                v_lo_s = ((zlo_safe - st.yt).clamp_min(0.0) / band) * zon
                v_hi_s = ((st.yt - zhi_safe).clamp_min(0.0) / band) * zon
                step_l = step_l + 2.0 * huber(v_lo_s + v_hi_s, HUBER).sum(dim=-1) / n_row
            stopped = out.fail | out.trip | st.tripped
            step_l = torch.where(stopped, torch.full_like(step_l, L_FAIL), step_l)
            wj = self._w[j]
            total = total + wj * step_l

            if return_sqp:
                u_seq[j] = st.u.to(torch.float64)
                if j == j_mid:
                    st_mid = st.clone()
                alive = (~stopped).to(torch.float64)[:, None]
                wj64 = w64[j]
                # 1. Exact Huber IRLS gradient & secant curvature for tracking rows (zero .item() host syncs!)
                huber_d = (HUBER + torch.where(rst, torch.zeros_like(out.alo), torch.maximum(-out.alo, out.ahi))).to(torch.float64)
                erc = out.erc.to(torch.float64)
                wt = wj64 * trk_scale * alive
                gy = wt * (2.0 * erc.clamp(-huber_d, huber_d)) * inv_b
                hy = wt * (2.0 * huber_d / erc.abs().clamp_min(huber_d)) * inv_b2

                # 2. Exact Huber IRLS for hard zone (weight 10.0) + backoff safety margin (weight 2.0)
                if has_zon and zon_scale is not None and safe_scale is not None:
                    wz = wj64 * zon_scale * alive
                    v_lo = (((out.zlo - st.yt).clamp_min(0.0)) / band * zon).to(torch.float64)
                    v_hi = (((st.yt - out.zhi).clamp_min(0.0)) / band * zon).to(torch.float64)
                    m_lo = (v_lo > 0.0).to(torch.float64)
                    m_hi = (v_hi > 0.0).to(torch.float64)
                    gy = gy - m_lo * wz * (2.0 * v_lo.clamp_max(HUBER)) * inv_b
                    hy = hy + m_lo * wz * (2.0 * HUBER / v_lo.clamp_min(HUBER)) * inv_b2
                    gy = gy + m_hi * wz * (2.0 * v_hi.clamp_max(HUBER)) * inv_b
                    hy = hy + m_hi * wz * (2.0 * HUBER / v_hi.clamp_min(HUBER)) * inv_b2

                    ws = wj64 * safe_scale * alive
                    vls = v_lo_s.to(torch.float64)
                    vhs = v_hi_s.to(torch.float64)
                    mls = (vls > 0.0).to(torch.float64)
                    mhs = (vhs > 0.0).to(torch.float64)
                    gy = gy - mls * ws * (2.0 * vls.clamp_max(HUBER)) * inv_b
                    hy = hy + mls * ws * (2.0 * HUBER / vls.clamp_min(HUBER)) * inv_b2
                    gy = gy + mhs * ws * (2.0 * vhs.clamp_max(HUBER)) * inv_b
                    hy = hy + mhs * ws * (2.0 * HUBER / vhs.clamp_min(HUBER)) * inv_b2

                g_y[:, j, :] = gy
                h_y[:, j, :] = hy

        if return_sqp:
            return total, g_y, h_y, u_seq, (st_mid if st_mid is not None else st)
        return total

    @torch.no_grad()
    def _optimize_plan(
        self,
        fz: ProcessBatch,
        state0: SimState,
        k0: int,
        U0: torch.Tensor,
        ulo: torch.Tensor,
        uhi: torch.Tensor,
        slew: torch.Tensor,
        stick_mv: torch.Tensor,
        slew_mult: torch.Tensor,
    ) -> torch.Tensor:
        """Run K >= 3 pure `torch.no_grad()` Huber-IRLS Gauss-Newton SQP steps on exact Huber loss."""
        assert self._eta is not None and self._w is not None
        H, B, nmv = U0.shape
        mvm = fz.c["mvm"] * (~stick_mv).to(U0.dtype)
        slew_eff = (slew * slew_mult).clamp_min(1e-12)
        knots = _sqp_knots(H)
        M = len(knots)
        n_var = M * nmv
        eye_v = torch.eye(n_var, dtype=torch.float64, device=U0.device)[None]
        slew64 = slew_eff.to(torch.float64)
        inv_slew2 = (1.0 / (slew64 * slew64)) * mvm.to(torch.float64)
        inv_slew2_k = inv_slew2[:, None, :].expand(B, M, nmv).reshape(B, n_var)
        mvm_k = mvm[:, None, :].expand(B, M, nmv).reshape(B, n_var).to(torch.float64)
        n_row = (fz.c["trk"] + fz.c["zon"]).sum(dim=-1).clamp_min(1.0).to(torch.float64)
        w_knots = self._w[torch.tensor(knots, device=U0.device, dtype=torch.long)].to(torch.float64)  # (M,)
        w_knots_k = w_knots[None, :, None].expand(B, M, nmv).reshape(B, n_var)
        P0 = fz.params(torch.zeros(B, dtype=torch.long, device=fz.device))
        is_nl = bool(
            len(fz.mech_groups) > 0
            or (fz.c["warp"] > 0).any()
            or ("curve_kind" in fz.c and (fz.c["curve_kind"] > 0).any())
            or (P0["wa"].abs() > 1e-4).any()
            or ((P0["gam"] - 1.0).abs() > 1e-4).any()
            or ("mv_gain" in P0 and ((P0["mv_gain"] - 1.0).abs() > 1e-4).any())
        )

        # Reuse cached local linearization from ExactLinearNow if available at matching horizon, else compute at state0
        sr_cached = self._linear._sr
        if sr_cached is not None and sr_cached.S.shape[1] > H:
            sr_S = sr_cached.S[:, : H + 1]
        else:
            sr_S = step_responses(fz, seg=0, k=0, horizon=H, state=state0, apply_public_perm=False).S
        A = _build_knot_jacobian(sr_S, H, knots, mvm)

        U = U0.clone()
        J, g_y, h_y, u_seq, st_mid = self._rollout_huber_cost(
            fz, state0, k0, U, return_sqp=True, stick_mv=stick_mv, slew_mult=slew_mult
        )
        u_init64 = state0.u.to(torch.float64)

        for it in range(self.iters):
            if it == 1 and is_nl:
                sr_mid = step_responses(fz, seg=0, k=0, horizon=H, state=st_mid, apply_public_perm=False)
                A = _build_knot_jacobian(sr_mid.S, H, knots, mvm)

            gy_flat = g_y.reshape(B, -1)
            hy_flat = h_y.reshape(B, -1)
            At = A.transpose(1, 2)
            H_gn = At @ (hy_flat[:, :, None] * A)
            g_gn = (At @ gy_flat.unsqueeze(-1)).squeeze(-1)

            # Move-suppression penalty gradient & curvature at knots weighted by horizon weight self._w[tm]
            du_k = torch.zeros(B, M, nmv, dtype=torch.float64, device=U.device)
            for mi, tm in enumerate(knots):
                u_prev_m = u_init64 if tm == 0 else u_seq[tm - 1]
                du_k[:, mi, :] = u_seq[tm] - u_prev_m
            w_mv = (0.002 / n_row)[:, None] * w_knots_k * inv_slew2_k
            g_gn = g_gn + w_mv * du_k.reshape(B, n_var)
            # Levenberg-Marquardt damping inversely scaled by per-episode trust region eta
            lam_lm = (0.15 / self._eta.to(torch.float64).clamp_min(0.05))[:, None] * inv_slew2_k.clamp_min(1.0)
            diag_reg = w_mv + lam_lm + (1.0 - mvm_k)
            H_sys = H_gn + torch.diag_embed(diag_reg) + 1e-8 * eye_v

            step_flat, info_s = torch.linalg.solve_ex(H_sys, (-g_gn).unsqueeze(-1))
            step_flat = step_flat.squeeze(-1)
            if bool((info_s != 0).any()):
                fb = -g_gn / diag_reg.clamp_min(1e-6)
                step_flat = torch.where((info_s != 0)[:, None], fb, step_flat)
            step_flat = step_flat.nan_to_num(0.0, 0.0, 0.0) * mvm_k
            dtheta = step_flat.reshape(B, M, nmv)

            # Trust-region clip in effective slew units
            max_step = (self._eta.to(torch.float64) * 1.5)[:, None, None] * slew64[:, None, :]
            dtheta = torch.minimum(torch.maximum(dtheta, -max_step), max_step)
            dU_full = _expand_knot_increments(dtheta.to(U.dtype), H, knots)

            # Evaluate full SQP step (alpha=1.0), with damped line-search fallback (alpha=0.35) where needed
            U_c1 = torch.minimum(torch.maximum(U + dU_full, ulo[None, :, :]), uhi[None, :, :])
            J_c1, gy1, hy1, useq1, stmid1 = self._rollout_huber_cost(
                fz, state0, k0, U_c1, return_sqp=True, stick_mv=stick_mv, slew_mult=slew_mult
            )
            ok1 = (J_c1 < J - 1e-10) & torch.isfinite(J_c1)

            if bool((~ok1).any()):
                U_c2 = torch.minimum(torch.maximum(U + 0.35 * dU_full, ulo[None, :, :]), uhi[None, :, :])
                J_c2, gy2, hy2, useq2, stmid2 = self._rollout_huber_cost(
                    fz, state0, k0, U_c2, return_sqp=True, stick_mv=stick_mv, slew_mult=slew_mult
                )
                use2 = (~ok1) & (J_c2 < J - 1e-10) & torch.isfinite(J_c2)
                ok = ok1 | use2
                U_pick = torch.where(use2[None, :, None], U_c2, U_c1)
                J_pick = torch.where(use2, J_c2, J_c1)
                gy_pick = torch.where(use2[:, None, None], gy2, gy1)
                hy_pick = torch.where(use2[:, None, None], hy2, hy1)
                useq_pick = torch.where(use2[None, :, None], useq2, useq1)
                stmid_pick = _merge_sim_state(use2, stmid2, stmid1)
            else:
                ok = ok1
                U_pick, J_pick, gy_pick, hy_pick, useq_pick, stmid_pick = U_c1, J_c1, gy1, hy1, useq1, stmid1

            U = torch.where(ok[None, :, None], U_pick, U)
            J = torch.where(ok, J_pick, J)
            g_y = torch.where(ok[:, None, None], gy_pick, g_y)
            h_y = torch.where(ok[:, None, None], hy_pick, h_y)
            u_seq = torch.where(ok[None, :, None], useq_pick, u_seq)
            if bool(ok.any()):
                st_mid = _merge_sim_state(ok, stmid_pick, st_mid)
            self._eta = torch.where(ok, self._eta * 1.4, self._eta * 0.5).clamp(0.05, 4.0)

        return U

    @torch.no_grad()
    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Obs) -> torch.Tensor:
        """Compute strictly causal OracleNMPC move `(B, nmv)` in public MV order."""
        if self._eta is None or self._w is None or self._backoff is None:
            self.reset(batch)

        c = batch.c
        slew = c["slew"].clamp_min(1e-12)
        H_eff = int(self._eff_horizon)
        if self._plan is None or self._plan.shape[1] != batch.n or self._plan.shape[0] != H_eff:
            self._plan = state.u[None, :, :].repeat(H_eff, 1, 1).clone()

        fz_act: Optional[ProcessBatch] = None
        if k % self.every == 0:
            fz_act = batch.freeze_at(k)
            stick_mv, slew_mult = _active_actuator_faults(fz_act)
            t_task = fz_act.task(torch.zeros(fz_act.n, dtype=torch.long, device=fz_act.device))
            ulo, uhi = t_task["ulo"], t_task["uhi"]

            # Warm-start candidates: stationary Hold, shifted previous plan, and scaled ExactLinearNow plans
            U_lin = self._linear.plan_positions(batch, state, k, plan_horizon=H_eff, fz=fz_act)
            u0 = state.u[None, :, :]
            cands = [
                torch.minimum(torch.maximum(u0.expand_as(U_lin), ulo[None]), uhi[None]),
                torch.minimum(torch.maximum(self._plan, ulo[None]), uhi[None]),
            ]
            for g_scale in self.gains:
                cands.append(torch.minimum(torch.maximum(u0 + g_scale * (U_lin - u0), ulo[None]), uhi[None]))

            cand_gm: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = (
                "adaptive_fast" if len(fz_act.mech_groups) > 0 else "fixed"
            )
            R = len(cands)
            if len(fz_act.mech_groups) == 0 and R > 1:
                # Batch all R warm-start candidates into ONE single vectorized rollout (~5x faster on GPU & CPU!)
                B_n = fz_act.n
                rep_idx = torch.arange(B_n, device=fz_act.device).repeat(R).tolist()
                fz_rep = fz_act.select_units(rep_idx)
                st_rep = _repeat_sim_state(state, R)
                U_rep = torch.cat(cands, dim=1)  # (H, R*B, nmv)
                orig_backoff = self._backoff
                self._backoff = orig_backoff.repeat(R, 1)
                try:
                    costs_flat = self._rollout_huber_cost(
                        fz_rep,
                        st_rep,
                        k,
                        U_rep,
                        guard_mode="fixed",
                        stick_mv=stick_mv.repeat(R, 1),
                        slew_mult=slew_mult.repeat(R, 1),
                    )
                finally:
                    self._backoff = orig_backoff
                cand_costs = costs_flat.view(R, B_n)
            else:
                cand_costs = torch.stack(
                    [
                        self._rollout_huber_cost(
                            fz_act, state, k, U_c, guard_mode=cand_gm, stick_mv=stick_mv, slew_mult=slew_mult
                        )
                        for U_c in cands
                    ],
                    dim=0,
                )  # (R, B)
            best_idx = cand_costs.argmin(dim=0)  # (B,)
            stacked = torch.stack(cands, dim=0)  # (R, H, B, nmv)
            ar = torch.arange(batch.n, device=batch.device)
            U_best = stacked[best_idx, :, ar, :].transpose(0, 1).contiguous()  # (H, B, nmv)

            self._plan = self._optimize_plan(fz_act, state, k, U_best, ulo, uhi, slew, stick_mv, slew_mult)
        else:
            stick_mv, slew_mult = _active_actuator_faults(batch.freeze_at(k))

        slew_eff = (slew * slew_mult).clamp_min(1e-12)
        a_can = ((self._plan[0] - state.u) / slew_eff).clamp(-1.0, 1.0) * c["mvm"] * (~stick_mv).to(batch.dtype)
        # Shift plan forward for step k + 1
        self._plan = torch.cat((self._plan[1:], self._plan[-1:]), dim=0)
        if batch.mv_perm is not None:
            return permute_action(a_can, batch.mv_perm)
        return a_can


BATCH_DIGEST_V2: str = "hflash-batch-v2"
BATCH_DIGEST_V3: str = "hflash-batch-v3"

_WIRING_TENSOR_FIELDS: tuple[str, ...] = (
    "ack_timeout_ticks",
    "active_point_id",
    "anti_windup",
    "certified_gain_sign",
    "delay_ticks",
    "expose_role_to_policy",
    "fallback_id",
    "has_initial_sp",
    "has_sp_hi",
    "has_sp_lo",
    "in_flight_policy_id",
    "initial_local_manual",
    "initial_remote_auth",
    "initial_sp",
    "inner_pv_idx",
    "kp",
    "linked_group_id",
    "period_ticks",
    "prior_provenance_id",
    "readback_source_id",
    "role_id",
    "sp_hi",
    "sp_lo",
    "ti",
    "write_offset",
    "write_point_prior_known",
    "write_scale",
    "write_tag_id",
    "zero_delta_policy_id",
)


def _canonicalize_meta_float(val: float, decimals: Optional[int]) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite float value in wiring metadata: {val!r}")
    if decimals is not None:
        fval = round(fval, int(decimals))
    return 0.0 if fval == 0.0 else fval


def _hash_wiring_spec(
    add: Callable[[str, Any], None],
    wiring_spec: Any,
    *,
    prefix: str = "wiring",
    float_round_decimals: Optional[int] = None,
) -> None:
    """Canonical serializer/hasher covering ALL `CompiledWiring` fields affecting execution or public obs.

    Covers every compiled tensor field (including `in_flight_policy_id`, `zero_delta_policy_id`,
    `ack_timeout_ticks`, `role_id`, `inner_pv_idx`, `kp`, `ti`, `anti_windup`, `period_ticks`,
    `delay_ticks`, `readback_source_id`, `fallback_id`, `expose_role_to_policy`,
    `initial_remote_auth`, `initial_local_manual`, `has_initial_sp`/`initial_sp`,
    `has_sp_lo`/`sp_lo`, `has_sp_hi`/`sp_hi`, `write_offset`, `write_scale`, `write_tag_id`,
    `active_point_id`, `linked_group_id`, `prior_provenance_id`, `write_point_prior_known`,
    `certified_gain_sign`), per-unit public metadata (`physical_device_ids`, `write_tags`,
    `write_units`, `linked_group_names`, `port_capabilities`, `point_table`), `auth_schedule`,
    and `readback_spec` (including `ring_depth`, `mode`, `delay_ticks`, `stale_period_ticks`).
    """
    if wiring_spec is None:
        add(f"{prefix}.present", False)
        return

    add(f"{prefix}.present", True)
    for fname in _WIRING_TENSOR_FIELDS:
        add(f"{prefix}.{fname}", getattr(wiring_spec, fname))
    pdb_t = getattr(wiring_spec, "pipelined_delta_base_id", None)
    if isinstance(pdb_t, torch.Tensor) and bool((pdb_t != 0).any().item()):
        add(f"{prefix}.pipelined_delta_base_id", pdb_t)
        add(f"{prefix}.env_version", str(getattr(wiring_spec, "env_version", "hflash-wiring-v2-pipelined-last-sent")))

    add(
        f"{prefix}.physical_device_ids",
        [[str(x) for x in row] for row in wiring_spec.physical_device_ids],
    )
    add(
        f"{prefix}.write_tags",
        [[str(x) for x in row] for row in wiring_spec.write_tags],
    )
    add(
        f"{prefix}.write_units",
        [[str(x) for x in row] for row in wiring_spec.write_units],
    )
    add(
        f"{prefix}.linked_group_names",
        [[None if x is None else str(x) for x in row] for row in wiring_spec.linked_group_names],
    )
    add(
        f"{prefix}.port_capabilities",
        [
            [
                {
                    "port_idx": int(cap.port_idx),
                    "port_name": str(cap.port_name),
                    "physical_device_id": str(cap.physical_device_id),
                    "unit": str(cap.unit),
                    "has_builtin_regulator": bool(cap.has_builtin_regulator),
                    "builtin_regulator_kind": str(cap.builtin_regulator_kind),
                    "eligible_inner_pvs": [int(x) for x in cap.eligible_inner_pvs],
                    "active": bool(cap.active),
                    "unit_idx": int(cap.unit_idx),
                    "has_write_auth": bool(cap.has_write_auth),
                    "device_capability": str(cap.device_capability),
                    "inner_loop_impl": str(cap.inner_loop_impl),
                }
                for cap in row
            ]
            for row in wiring_spec.port_capabilities
        ],
    )

    pt_raw = wiring_spec.point_table.to_dict()
    pt_canonical = {
        "schema_version": str(pt_raw["schema_version"]),
        "units": [
            [
                {
                    **entry,
                    "write_scale": _canonicalize_meta_float(entry["write_scale"], float_round_decimals),
                    "write_offset": _canonicalize_meta_float(entry["write_offset"], float_round_decimals),
                }
                for entry in unit_entries
            ]
            for unit_entries in pt_raw["units"]
        ],
    }
    add(f"{prefix}.point_table", pt_canonical)

    auth_sched = getattr(wiring_spec, "auth_schedule", None)
    if auth_sched is not None:
        add(f"{prefix}.auth_schedule.present", True)
        for aname in ("active", "kind", "k0", "dur"):
            add(f"{prefix}.auth_schedule.{aname}", getattr(auth_sched, aname))
    else:
        add(f"{prefix}.auth_schedule.present", False)

    rb_spec = getattr(wiring_spec, "readback_spec", None)
    if rb_spec is not None:
        add(f"{prefix}.readback_spec.present", True)
        add(f"{prefix}.readback_spec.ring_depth", int(rb_spec.ring_depth))
        for rname in ("mode", "delay_ticks", "stale_period_ticks"):
            add(f"{prefix}.readback_spec.{rname}", getattr(rb_spec, rname))
    else:
        add(f"{prefix}.readback_spec.present", False)


def batch_digest_version(
    batches: Sequence[ProcessBatch],
    *,
    include_wiring: Optional[bool] = None,
    version: str = "auto",
) -> str:
    """Resolve the canonical HFlash batch digest version tag (`hflash-batch-v2` or `hflash-batch-v3`).

    - Unwired batches default to `hflash-batch-v2` (100% bit-exact legacy compatibility).
    - Wired batches (`any(b.wiring_spec is not None for b in batches)`) default to
      `hflash-batch-v3`, which hashes ALL `CompiledWiring` execution & public-observation fields.
    - Pass `version="v2"` (or `include_wiring=False`) explicitly for read-only verification of
      legacy locked reference files generated before wiring-complete digests.
    """
    ver_norm = str(version).strip().lower()
    if ver_norm not in ("auto", "v2", "v3", BATCH_DIGEST_V2, BATCH_DIGEST_V3):
        raise ValueError(
            f"Unsupported batch digest version={version!r}; "
            f"expected 'auto', 'v2', 'v3', {BATCH_DIGEST_V2!r}, or {BATCH_DIGEST_V3!r}"
        )
    if include_wiring is not None and not isinstance(include_wiring, bool):
        raise TypeError(f"include_wiring must be None or bool, got {type(include_wiring).__name__}")

    if ver_norm in ("v2", BATCH_DIGEST_V2):
        if include_wiring is True:
            raise ValueError("Conflicting arguments: version='v2' cannot be combined with include_wiring=True")
        return BATCH_DIGEST_V2
    if ver_norm in ("v3", BATCH_DIGEST_V3):
        if include_wiring is False:
            raise ValueError("Conflicting arguments: version='v3' cannot be combined with include_wiring=False")
        return BATCH_DIGEST_V3

    # version == "auto"
    if include_wiring is False:
        return BATCH_DIGEST_V2
    if include_wiring is True:
        return BATCH_DIGEST_V3
    has_wiring = any(b.wiring_spec is not None for b in batches)
    return BATCH_DIGEST_V3 if has_wiring else BATCH_DIGEST_V2


def compute_batch_sha256(
    batches: Sequence[ProcessBatch],
    *,
    include_wiring: Optional[bool] = None,
    version: str = "auto",
) -> str:
    """Digest the scored inputs, independent of storage format and tensor device.

    The paired and unpaired conditions deliberately share the same plant and
    disturbance references. The caller checks the requested observation mode.

    Version semantics:
      - Unwired batches (`all(b.wiring_spec is None)`) under `version="auto"` produce the
        bit-exact legacy `hflash-batch-v2` digest.
      - Wired batches (`any(b.wiring_spec is not None)`) under `version="auto"` produce the
        wiring-complete `hflash-batch-v3` digest covering confirmation/in-flight policy,
        auth events, zero-delta semantics, readback spec, and all compiled wiring tensors/metadata.
      - Legacy locked reference files can be verified read-only via `version="v2"` (or
        `include_wiring=False`).
    """
    digest_ver = batch_digest_version(batches, include_wiring=include_wiring, version=version)
    h = hashlib.sha256(digest_ver.encode("ascii"))

    def add(name: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            a = value.detach().cpu().numpy()
            header = (name, "tensor", str(a.dtype), a.shape)
            data = a.tobytes()
        else:
            header = (name, "value", value)
            data = b""
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    for i, b in enumerate(batches):
        add("window", i)
        for name in ("n", "dims", "lay", "tlay", "s0", "dmax", "blind", "row_names", "mv_names",
                     "P", "T", "seg_k", "kinds", "ramp", "hold_k", "k_first", "settled_k", "tgt_ramp",
                     "seed", "row_perm", "mv_perm", "family_id"):
            add(name, getattr(b, name))
        for group, fields in (("c", b.c), ("start", b.start)):
            for name in sorted(fields):
                add(f"{group}.{name}", fields[name])
        phys = b.meta.get("phys_map") or {}
        for name in ("cv_offset", "cv_scale", "mv_offset", "mv_scale"):
            add(f"physical.{name}", phys.get(name))
        if b.faults is not None and b.faults.n_slots > 0:
            for name in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
                add(f"fault.{name}", getattr(b.faults, name))
        if b.cap is not None:
            add("cap.present", True)
            for name in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
                add(f"cap.{name}", getattr(b.cap, name))
        for j, g in enumerate(b.mech_groups):
            from hflash.plants.mech_builder import plant_fingerprint

            add("mech_group", j)
            add("plants", [plant_fingerprint(pl) for pl in g.m.plants])
            for name in ("pid", "pace", "more", "guard_mode"):
                add(name, getattr(g.m, name))
            for name in ("idx", "ar", "din", "chan", "wbase", "wscale", "rlo", "rspan", "orow", "P", "x0"):
                add(name, getattr(g, name))
        if digest_ver == BATCH_DIGEST_V3:
            _hash_wiring_spec(add, b.wiring_spec, prefix="wiring")
    return h.hexdigest()


def compute_wired_batch_sha256(batches: Sequence[ProcessBatch]) -> str:
    """Explicit wiring-complete HFlash batch digest (`hflash-batch-v3`)."""
    return compute_batch_sha256(batches, version=BATCH_DIGEST_V3)


@torch.no_grad()
def compute_frozen_oracle_anchor(
    batches: Sequence[ProcessBatch],
    *,
    steps: Optional[int] = None,
    oracle_cfg: Optional[dict[str, Any]] = None,
    exact_cfg: Optional[dict[str, Any]] = None,
    include_hold: bool = True,
    include_robust_envelope: bool = True,
    include_public_envelope: bool = True,
    suite_name: str = "",
    save_path: Optional[Path] = None,
    strict_solver: bool = False,
    steady_retry_iters: int = 42,
    qp_retry_iters: int = 40,
) -> dict[str, Any]:
    """Compute and permanently freeze the strictly-causal 100-point Oracle envelope per unit.

    Evaluates strictly-causal controllers via `PrivilegedRunner` (`ExactLinearNow`, damped
    `ExactLinearNow`, `OracleNMPC`) and optionally `PublicRunner` (`StaticMPC`), takes
    the elementwise per-unit minimum loss as the frozen 100-point anchor `oracle_losses`, and
    optionally computes `Hold` and serializes `refs.json` via `dumps_strict`.

    Including strictly-causal `StaticMPC` in the envelope guarantees mathematically
    that no standard public baseline can exceed 100 on any unit due to an underdamped/short-horizon
    Oracle candidate, while preserving 100% strict causality (zero future events or noise foresight).
    """
    from hflash.control.baselines import Hold, StaticMPC
    from hflash.bench.runner import PrivilegedRunner, PublicRunner
    from hflash.bench.scale import dumps_strict

    if not batches:
        raise ValueError("compute_frozen_oracle_anchor requires at least one ProcessBatch window")
    n_steps = int(steps if steps is not None else HORIZON)

    priv_runner = PrivilegedRunner()
    pub_runner = PublicRunner()
    if strict_solver:
        for cfg_name, cfg in (("exact_cfg", exact_cfg), ("oracle_cfg", oracle_cfg)):
            if cfg is not None and "on_unconverged" in cfg and cfg["on_unconverged"] != "raise":
                raise ValueError(
                    f"compute_frozen_oracle_anchor(strict_solver=True) conflicts with "
                    f"{cfg_name}['on_unconverged']={cfg['on_unconverged']!r}; strict_solver requires 'raise'."
                )
    solver_policy: Literal["approx", "raise"] = "raise" if strict_solver else "approx"
    solver_kw: dict[str, Any] = {
        "steady_retry_iters": int(steady_retry_iters),
        "qp_retry_iters": int(qp_retry_iters),
        "on_unconverged": solver_policy,
    }

    ex_kw = {**solver_kw, **dict(exact_cfg or {})}
    nmpc_kw = {**solver_kw, **dict(oracle_cfg or {})}
    if strict_solver:
        ex_kw["on_unconverged"] = "raise"
        nmpc_kw["on_unconverged"] = "raise"
    exact_ctl = ExactLinearNow(**ex_kw)
    nmpc_ctl = OracleNMPC(**nmpc_kw)

    res_exact = priv_runner.run(batches, exact_ctl, steps=n_steps)
    res_nmpc = priv_runner.run(batches, nmpc_ctl, steps=n_steps)

    candidates: list[tuple[str, Any]] = [
        ("exact_linear_now", res_exact),
        ("oracle_nmpc", res_nmpc),
    ]
    anchor_sources: list[str] = ["oracle_nmpc", "exact_linear_now"]

    res_damped = None
    if include_robust_envelope:
        damp_kw = dict(ex_kw)
        damp_kw["move_suppression"] = max(float(damp_kw.get("move_suppression", 1.0)), 3.0)
        damp_kw["zone_backoff"] = min(float(damp_kw.get("zone_backoff", 0.20)), 0.10)
        res_damped = priv_runner.run(batches, ExactLinearNow(**damp_kw), steps=n_steps)
        candidates.append(("exact_linear_damped", res_damped))
        anchor_sources.append("exact_linear_damped")

    res_static = None
    if include_public_envelope:
        is_mech = bool(getattr(batches[0], "mech_groups", ()))
        h_pub = max(int(ex_kw.get("horizon", 60)), 60 if is_mech else 40)
        res_static = pub_runner.run(
            batches,
            StaticMPC.from_batch(batches[0], horizon=h_pub, robust=is_mech, **solver_kw),
            steps=n_steps,
        )
        candidates.append(("static_mpc", res_static))
        anchor_sources.append("static_mpc")

    j_exact = res_exact.unit_losses.double()
    j_nmpc = res_nmpc.unit_losses.double()

    j_oracle = j_exact.clone()
    oracle_safe_wb = (~res_exact.failed) & (~res_exact.tripped)
    sel_outside = res_exact.unit_outside.clone() if res_exact.unit_outside is not None else None

    for _, res_c in candidates[1:]:
        jc = res_c.unit_losses.double()
        better = jc < j_oracle
        j_oracle = torch.where(better, jc, j_oracle)
        safe_c = (~res_c.failed) & (~res_c.tripped)
        oracle_safe_wb = torch.where(better[None, :], safe_c, oracle_safe_wb)
        if sel_outside is not None and res_c.unit_outside is not None:
            sel_outside = torch.where(better, res_c.unit_outside, sel_outside)

    res_hold = None
    if include_hold:
        res_hold = pub_runner.run(batches, Hold(), steps=n_steps)

    # Targeted strictly-causal refinement for any long-delay / strongly-nonlinear unit where the
    # fast base horizon underperformed Hold (runs ONLY on the flagged 1..few units in seconds).
    if include_robust_envelope and res_hold is not None:
        hold_t = res_hold.unit_losses.double()
        bad_mask = j_oracle > hold_t - 1e-9
        if not batches[0].mech_groups:
            P0 = batches[0].params(batches[0].seg_at(0))
            if "dead" in P0:
                d_max_u = P0["dead"].amax(dim=(-2, -1)).to(j_oracle.device)
                bad_mask = bad_mask | (d_max_u >= float(ex_kw.get("horizon", 60)))
        flagged = torch.nonzero(bad_mask, as_tuple=False).reshape(-1).tolist()
        if flagged:
            sub_batches = [b.select_units(flagged) for b in batches]
            sub_h = effective_horizon(sub_batches[0], 140, seg=0, margin=40, max_horizon=200)
            f_idx = torch.tensor(flagged, dtype=torch.long, device=j_oracle.device)
            fast_ref_ctls: list[tuple[str, Any]] = [
                (
                    "exact_linear_long",
                    ExactLinearNow(
                        horizon=sub_h,
                        move_suppression=4.0,
                        zone_backoff=0.10,
                        relinearize_every=10,
                        auto_horizon=False,
                        **solver_kw,
                    ),
                ),
                (
                    "exact_linear_heavy",
                    ExactLinearNow(
                        horizon=sub_h,
                        move_suppression=15.0,
                        zone_backoff=0.10,
                        relinearize_every=8,
                        auto_horizon=False,
                        **solver_kw,
                    ),
                ),
            ]
            for cname, rctl in fast_ref_ctls:
                res_sub = priv_runner.run(sub_batches, rctl, steps=n_steps)
                candidates.append((cname, res_sub))
                jc_sub = res_sub.unit_losses.double().to(j_oracle.device)
                better_sub = jc_sub < j_oracle[f_idx]
                if bool(better_sub.any()):
                    j_oracle[f_idx] = torch.where(better_sub, jc_sub, j_oracle[f_idx])
                    safe_sub = ((~res_sub.failed) & (~res_sub.tripped)).to(oracle_safe_wb.device)
                    oracle_safe_wb[:, f_idx] = torch.where(better_sub[None, :], safe_sub, oracle_safe_wb[:, f_idx])
                    if sel_outside is not None and res_sub.unit_outside is not None:
                        sel_outside[f_idx] = torch.where(better_sub, res_sub.unit_outside.to(sel_outside.device), sel_outside[f_idx])
                    if cname not in anchor_sources:
                        anchor_sources.append(cname)

            # Run dense every-step NMPC ONLY on any unit still inverted vs Hold (typically 0..3 units)
            still_bad = torch.nonzero(j_oracle > hold_t - 1e-9, as_tuple=False).reshape(-1).tolist()
            if still_bad:
                sb_batches = [b.select_units(still_bad) for b in batches]
                sb_idx = torch.tensor(still_bad, dtype=torch.long, device=j_oracle.device)
                rctl_dense = OracleNMPC(
                    horizon=24,
                    iters=4,
                    every=6,
                    linear_horizon=min(sub_h, 100),
                    zone_backoff=0.10,
                    auto_horizon=False,
                    **solver_kw,
                )
                res_sub = priv_runner.run(sb_batches, rctl_dense, steps=n_steps)
                candidates.append(("oracle_nmpc_dense", res_sub))
                jc_sub = res_sub.unit_losses.double().to(j_oracle.device)
                better_sub = jc_sub < j_oracle[sb_idx]
                if bool(better_sub.any()):
                    j_oracle[sb_idx] = torch.where(better_sub, jc_sub, j_oracle[sb_idx])
                    safe_sub = ((~res_sub.failed) & (~res_sub.tripped)).to(oracle_safe_wb.device)
                    oracle_safe_wb[:, sb_idx] = torch.where(better_sub[None, :], safe_sub, oracle_safe_wb[:, sb_idx])
                    if sel_outside is not None and res_sub.unit_outside is not None:
                        sel_outside[sb_idx] = torch.where(better_sub, res_sub.unit_outside.to(sel_outside.device), sel_outside[sb_idx])
                    if "oracle_nmpc_dense" not in anchor_sources:
                        anchor_sources.append("oracle_nmpc_dense")

        # Strictly-causal Hold floor: a causal oracle can always hold valves stationary.
        hold_better = hold_t < j_oracle
        if bool(hold_better.any()):
            j_oracle = torch.where(hold_better, hold_t, j_oracle)
            safe_h = ((~res_hold.failed) & (~res_hold.tripped)).to(oracle_safe_wb.device)
            oracle_safe_wb = torch.where(hold_better[None, :], safe_h, oracle_safe_wb)
            if sel_outside is not None and res_hold.unit_outside is not None:
                sel_outside = torch.where(hold_better, res_hold.unit_outside.to(sel_outside.device), sel_outside)
            if "hold" not in anchor_sources:
                anchor_sources.append("hold")

    oracle_safe_pct = 100.0 * float(oracle_safe_wb.to(torch.float64).mean().item())
    if sel_outside is not None and res_exact.unit_active_cv_steps is not None:
        tot_active = float(res_exact.unit_active_cv_steps.sum().item())
        oracle_in_spec_pct: Optional[float] = (
            100.0 * (1.0 - float(sel_outside.sum().item()) / tot_active) if tot_active > 0.0 else None
        )
    else:
        valid_isp = [r.in_spec_pct for _, r in candidates if r.in_spec_pct is not None]
        oracle_in_spec_pct = float(max(valid_isp)) if valid_isp else None

    # Deterministic full-content fingerprint of the anchor batch schedules, constants, faults, perms, mech groups & wiring
    digest_ver = batch_digest_version(batches)
    batch_sha256 = compute_batch_sha256(batches, version=digest_ver)
    missing_audits = [cname for cname, res_c in candidates if getattr(res_c, "solver_audit", None) is None]
    solver_audits: dict[str, Any] = {
        cname: res_c.solver_audit for cname, res_c in candidates if getattr(res_c, "solver_audit", None) is not None
    }

    def _is_audit_exact(a: dict[str, Any]) -> bool:
        return (
            bool(a.get("exact_converged", False))
            and int(a.get("any_unconverged", 0)) == 0
            and int(a.get("approx_actions", 0)) == 0
            and int(a.get("fallback_actions", 0)) == 0
            and int(a.get("infeasible_actions", 0)) == 0
        )

    failing_audits = {cname: a for cname, a in solver_audits.items() if not _is_audit_exact(a)}
    solver_exact = bool(solver_audits) and (not missing_audits) and (not failing_audits)
    if strict_solver and not solver_exact:
        details = []
        if missing_audits:
            details.append(f"missing solver_audit={missing_audits}")
        if failing_audits:
            summary = {
                k: {
                    "any_unconverged": int(v.get("any_unconverged", 0)),
                    "approx_actions": int(v.get("approx_actions", 0)),
                    "fallback_actions": int(v.get("fallback_actions", 0)),
                    "infeasible_actions": int(v.get("infeasible_actions", 0)),
                }
                for k, v in failing_audits.items()
            }
            details.append(f"non-exact candidates={summary}")
        raise RuntimeError(
            "compute_frozen_oracle_anchor(strict_solver=True) refused to emit non-exact reference anchors: "
            + "; ".join(details)
        )

    refs: dict[str, Any] = {
        "schema": "aiogym-bench-refs/1.0",
        "version": "H5",
        "solver_version": "dmc-kkt-v2",
        "solver_exact": bool(solver_exact),
        "solver_approx": bool(not solver_exact),
        "solver_audit": solver_audits,
        "frozen": True,
        "suite": suite_name,
        "batch_sha256": batch_sha256,
        "batch_digest": digest_ver,
        "n_units": int(batches[0].n),
        "n_windows": len(batches),
        "steps": n_steps,
        "anchor_sources": anchor_sources,
        "oracle_losses": [float(x) for x in j_oracle.tolist()],
        "exact_linear_now_losses": [float(x) for x in j_exact.tolist()],
        "oracle_nmpc_losses": [float(x) for x in j_nmpc.tolist()],
        "oracle_safe_pct": float(oracle_safe_pct),
        "oracle_in_spec_pct": None if oracle_in_spec_pct is None else float(oracle_in_spec_pct),
        "exact_linear_now_safe_pct": float(res_exact.safe_pct),
        "exact_linear_now_in_spec_pct": None if res_exact.in_spec_pct is None else float(res_exact.in_spec_pct),
        "oracle_nmpc_safe_pct": float(res_nmpc.safe_pct),
        "oracle_nmpc_in_spec_pct": None if res_nmpc.in_spec_pct is None else float(res_nmpc.in_spec_pct),
    }
    if res_damped is not None:
        refs["exact_linear_damped_losses"] = [float(x) for x in res_damped.unit_losses.double().tolist()]
    if res_static is not None:
        refs["static_mpc_losses"] = [float(x) for x in res_static.unit_losses.double().tolist()]
        refs["static_mpc_safe_pct"] = float(res_static.safe_pct)
        refs["static_mpc_in_spec_pct"] = None if res_static.in_spec_pct is None else float(res_static.in_spec_pct)

    if include_hold:
        from hflash.bench.audit import audit_suite_anchors

        assert res_hold is not None
        hold_l = [float(x) for x in res_hold.unit_losses.double().tolist()]
        hold_f = res_hold.failed.any(dim=0).cpu().tolist()
        hold_t = res_hold.tripped.any(dim=0).cpu().tolist()
        refs["hold_losses"] = hold_l
        refs["hold_safe_pct"] = float(res_hold.safe_pct)
        refs["hold_in_spec_pct"] = None if res_hold.in_spec_pct is None else float(res_hold.in_spec_pct)
        refs["hold_failed"] = hold_f
        refs["hold_tripped"] = hold_t
        ag = audit_suite_anchors(hold_l, refs["oracle_losses"], hold_failed=hold_f, hold_tripped=hold_t)
        refs["anchor_audit"] = {"passed": bool(ag.passed), "detail": ag.detail}

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(dumps_strict(refs, indent=2), encoding="utf-8")
        tmp.replace(p)

    return refs
