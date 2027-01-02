"""Cascade actual-write-point closed-loop Volterra linearizer, per-port trust gate, and fast wired calm kernel.

Pure vectorized PyTorch (zero Python loops over batch/CVs/MVs). Training-side / privileged
linearization ONLY — never imported by deployable public controllers.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

from hflash.control.dmc import _rfft_1pole
from hflash.control.oracle import _active_actuator_faults as _active_actuator_faults_frozen
from hflash.control.oracle import _calm_free_response_exact_steps
from hflash.control.wired_linear import (
    _active_actuator_faults_at,
    _infer_sr_public_perm,
    _solve_volterra_pi_subset,
    _wired_port_masks_plant,
    compute_wired_port_trust_mask,
    linearize_wired_closed_loop_volterra,
)
from hflash.core.limits import command_bounds
from hflash.core.linear_kernel import (
    LEV_STOP,
    apply_output_curve,
    compute_phi,
    valve_authority,
    valve_flow,
)
from hflash.core.step import step_pure
from hflash.core.types import ProcessBatch, SimState
from hflash.wiring import (
    FALLBACK_FIELD_LOCAL_MANUAL,
    ROLE_OUTER_PI_SP,
    ZERO_DELTA_HOLD_LAST_SENT,
    init_wiring_state,
)


_COMPILED_CALM_STEPS: Optional[tuple[object, object]] = None
_WIRED_CALM_COMPILE_OVERRIDE: Optional[bool] = None


def set_wired_calm_compile(enabled: Optional[bool]) -> None:
    """Explicitly opt in (`True`), opt out (`False`), or reset (`None`) CUDA `torch.compile` for wired calm kernels."""
    global _WIRED_CALM_COMPILE_OVERRIDE
    _WIRED_CALM_COMPILE_OVERRIDE = None if enabled is None else bool(enabled)


def is_wired_calm_compile_enabled() -> bool:
    """Return True iff CUDA `torch.compile` is explicitly opted in for `calm_free_response_wired_linear`.

    Defaults to `False` so `--no-compile` runs and continuous-scale multi-shape rollouts never suffer
    unconditional Dynamo/Inductor recompilation storms. Respects `AIO_NO_COMPILE` / `TORCH_COMPILE_DISABLE`
    and opts in via `set_wired_calm_compile(True)` or `AIO_WIRED_CALM_COMPILE=1`.
    """
    no_cmp = os.environ.get("AIO_NO_COMPILE", "").strip().lower()
    if no_cmp in ("1", "true", "yes", "on"):
        return False
    tc_dis = os.environ.get("TORCH_COMPILE_DISABLE", "").strip().lower()
    if tc_dis in ("1", "true", "yes", "on"):
        return False
    if _WIRED_CALM_COMPILE_OVERRIDE is not None:
        return bool(_WIRED_CALM_COMPILE_OVERRIDE)
    env_en = os.environ.get("AIO_WIRED_CALM_COMPILE", "").strip().lower()
    return env_en in ("1", "true", "yes", "on")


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
    drive_cmd_base = u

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

    # Collapse all scalar guard checks (ZERO_DELTA_HOLD_LAST_SENT, in-flight queues, dvr, warp, frac deadtime)
    # into ONE single batched small-int D2H transfer (0 `aten._local_scalar_dense` calls on the common path!).
    k_cur = int(k)
    dmax = int(fz.dmax)
    seg0 = torch.zeros(B, dtype=torch.long, device=dev)
    P0 = fz.params(seg0, k_cur)
    dead_p0 = P0["dead"].to(dev, phys_dt)
    df_pre = dead_p0.clamp(0.0, float(dmax))
    d0_pre = df_pre.floor().long()
    frac_pre = df_pre - d0_pre.to(phys_dt)

    zdp_hold = w.zero_delta_policy_id.to(dev) == ZERO_DELTA_HOLD_LAST_SENT
    eff_cur = torch.where(is_outer, ws.effective_sp.to(dev, phys_dt), ws.drive_cmd.to(dev, phys_dt))
    row_zdp = (zdp_hold & mvm_b & ((ws.last_sent_target.to(dev, phys_dt) - eff_cur).abs() > 1e-7)).any(dim=1)

    q_if = ws.in_flight
    q_valid = q_if.valid.to(dev)
    q_gid = q_if.linked_group_id.to(dev)
    q_deliv = q_if.deliver_tick.to(dev)
    neg_k = torch.full_like(q_deliv, k_cur - 1)
    max_deliv_t = torch.where(q_valid, q_deliv, neg_k).amax() if q_deliv.numel() > 0 else torch.tensor(k_cur - 1, dtype=torch.long, device=dev)

    has_dvr_t = (
        (c["dvr"].to(dev) > 0).any()
        if ((nd > 0) and ("dvsel" in c))
        else torch.zeros((), dtype=torch.bool, device=dev)
    )
    has_warp_t = (c["warp"].to(dev) > 0).any()
    has_frac_t = (frac_pre > 0.0).any()
    ck_raw_pre = None if fz._has_non_monotone is False else c.get("curve_kind")
    has_ck_t = (
        (ck_raw_pre.to(dev) > 0).any()
        if ck_raw_pre is not None
        else torch.zeros((), dtype=torch.bool, device=dev)
    )
    has_cseat_t = (
        (c["c_seat"].to(dev) != 0.0).any()
        if ("c_seat" in c)
        else torch.zeros((), dtype=torch.bool, device=dev)
    )
    has_ig_t = (c["integ"].to(dev) > 0).any()
    max_nlag_t = c["nlag"].to(dev).amax() if c["nlag"].numel() > 0 else torch.zeros((), dtype=torch.long, device=dev)
    stick_pre, slew_mult_pre = _active_actuator_faults_frozen(fz)
    has_stick_t = stick_pre.any()
    has_cap_t = (
        fz.cap.active_at(k_cur).to(dev, dtype=torch.bool).any()
        if (fz.cap is not None)
        else torch.zeros((), dtype=torch.bool, device=dev)
    )

    flags_i64 = torch.stack(
        (
            row_zdp.any().to(torch.long),
            row_zdp.all().to(torch.long),
            q_valid.any().to(torch.long),
            (q_valid & (q_gid >= 0)).any().to(torch.long),
            max_deliv_t.to(torch.long),
            has_dvr_t.to(torch.long),
            has_warp_t.to(torch.long),
            has_frac_t.to(torch.long),
            has_ck_t.to(torch.long),
            has_cseat_t.to(torch.long),
            has_ig_t.to(torch.long),
            max_nlag_t.to(torch.long),
            has_stick_t.to(torch.long),
            has_cap_t.to(torch.long),
        )
    ).detach().cpu().tolist()
    (
        any_zdp_i, all_zdp_i, any_if_i, grp_if_i, max_deliv,
        has_dvr_i, has_warp_i, has_frac_i,
        has_ck_i, has_cseat_i, has_ig_i, max_nlag_i, has_stick_i, has_cap_i,
    ) = flags_i64

    if any_zdp_i:
        if all_zdp_i:
            return _calm_free_response_exact_steps(fz, state, k, P)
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
    prefix_ys: list[torch.Tensor] = []
    flush_updates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if any_if_i:
        if grp_if_i:
            st_cur = state.clone()
            zero_a = torch.zeros((B, nmv), dtype=fz.dtype, device=dev)
            while len(prefix_ys) < P and st_cur.wiring_state is not None and bool(st_cur.wiring_state.in_flight.valid.any().item()):
                st_cur, _ = step_pure(fz, st_cur, zero_a, k_cur, guard_mode="fixed", calm=True, unpermute=False)
                prefix_ys.append(st_cur.yt.to(phys_dt))
                k_cur += 1
            if len(prefix_ys) >= P:
                return torch.stack(prefix_ys, dim=1)
            ws = st_cur.wiring_state if st_cur.wiring_state is not None else init_wiring_state(fz, st_cur)
            P0 = fz.params(seg0, k_cur)
            dead_p0 = P0["dead"].to(dev, phys_dt)
            df_pre = dead_p0.clamp(0.0, float(dmax))
            d0_pre = df_pre.floor().long()
            frac_pre = df_pre - d0_pre.to(phys_dt)
        else:
            # Pure inline delivery of non-grouped in-flight packets (zero `step_pure` / `state.clone()` overhead!)
            n_fl = min(P, max(0, int(max_deliv) - k_cur + 1))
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

    # Hoist frozen actuator faults & cap bounds (reuse precomputed stick_pre / slew_mult_pre)
    stick_mv, slew_mult = stick_pre, slew_mult_pre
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
    od_seq_t = _rfft_1pole(odr_seq, c["od_l"].to(dev, phys_dt), st_cur.od.to(dev, phys_dt)).permute(2, 0, 1).contiguous()

    # Preallocate unified time buffer `W_t (B, nu, dmax + 1 + P_rem)`: lag `d` at step `j` sits at `dmax + 1 + j - d`
    T_buf = dmax + 1 + P_rem
    W_t = torch.empty((B, nu, T_buf), dtype=phys_dt, device=dev)
    W_t[:, :, : dmax + 1] = st_cur.buf.to(dev, phys_dt).flip(1).transpose(1, 2)
    if ndq > 0:
        W_t[:, nmv:, dmax + 1 :] = d_seq.transpose(1, 2)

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
    has_ck = bool(has_ck_i)
    ck = ck_raw_pre.to(dev, dtype=torch.long) if (has_ck and ck_raw_pre is not None) else torch.zeros((B, ncv), dtype=torch.long, device=dev)
    wb_raw = P0.get("wb", c.get("wb"))
    wb = wb_raw.to(dev, phys_dt) if wb_raw is not None else torch.full((B, ncv), 0.5, dtype=phys_dt, device=dev)
    wc_raw = P0.get("wc", c.get("wc"))
    wc = wc_raw.to(dev, phys_dt) if wc_raw is not None else torch.full((B, ncv), 0.5, dtype=phys_dt, device=dev)
    rowm = c["rowm"].to(dev, phys_dt)
    has_cseat = bool(has_cseat_i)
    has_ig = bool(has_ig_i)
    max_nlag = int(max_nlag_i)
    has_stick = bool(has_stick_i)
    has_cap = bool(has_cap_i) or (bool(grp_if_i) and (cap is not None))
    has_dvr = bool(has_dvr_i)
    dvr_b = (c["dvr"].to(dev) > 0) if has_dvr else None
    dvsel = c["dvsel"].to(dev, dtype=torch.long).clamp(0, max(nd - 1, 0)) if has_dvr else None
    has_dv_delay = has_dvr and ("dv_sens_delay" in c)
    dv_lag = c["dv_sens_delay"].to(dev, dtype=torch.long).clamp(0, dmax) if has_dv_delay else None
    dv_col = (nmv + dvsel).clamp(0, max(nu - 1, 0)) if has_dv_delay and dvsel is not None else None
    b_ar_dv = torch.arange(B, device=dev, dtype=torch.long)[:, None].expand(B, ncv) if has_dv_delay else None

    has_warp = bool(has_warp_i)
    if not has_warp:
        d0_base = d0_pre
        d1_base = (d0_base + 1).clamp_max(dmax)
        frac_d = frac_pre
        one_m_frac = 1.0 - frac_d
        has_frac = bool(has_frac_i) if not grp_if_i else bool((frac_d > 0.0).any().item())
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
        is_wired_calm_compile_enabled()
        and (dev.type == "cuda")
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

    ys_out_t = torch.empty((P_rem, B, ncv), dtype=phys_dt, device=dev)
    W_exp = W_t.unsqueeze(1).expand(B, ncv, nu, T_buf)
    sl_eff_m = sl_eff * mvm
    zero_m = torch.zeros_like(u)
    neg_sl_eff = -sl_eff
    nlag_eq0 = (nlag == 0) if max_nlag >= 1 else None
    nlag_eq1 = (nlag == 1) if max_nlag >= 2 else None

    for j in range(P_rem):
        if j < n_flush:
            acc_sp, val_sp, acc_drv, val_drv = flush_updates[j]
            eff_sp = torch.where(acc_sp, val_sp, eff_sp)
            drive_cmd_base = torch.where(acc_drv, val_drv, drive_cmd_base)
            eff_sp = torch.where(acc_drv, drive_cmd_base, eff_sp)

        if ncv > 0 and nmv > 0:
            if use_compiled:
                u, ua, xv, ue, integ, drive_cmd_base = act_step_fn(  # type: ignore[operator]
                    u, ua, xv, yt, integ, eff_sp, drive_cmd_base, pv_idx_safe, kp, ki_dt,
                    anti_windup, u_lo_pi, u_hi_pi, inner_pi_active, track_man_pi, track_u_drv,
                    inv_sl_nom, mvm, sl_eff, ulo_eff, uhi_eff, aa, one_m_aa, fs_base, fd, c_seat,
                    stick_mv, cap_on, c_lo, c_hi, gam, mvf, q_anchor, mv_gain,
                )
            else:
                pv = torch.gather(yt, 1, pv_idx_safe)
                err = eff_sp - pv
                di = ki_dt * err
                u_cand = integ + di + kp * err
                push = ((u_cand > u_hi_pi) & (di > 0.0)) | ((u_cand < u_lo_pi) & (di < 0.0))
                di_eff = torch.where(anti_windup & push, zero_m, di)
                int_act = torch.where(anti_windup, (integ + di_eff).clamp(u_lo_pi, u_hi_pi), integ + di_eff)
                u_pi = (int_act + kp * err).clamp(u_lo_pi, u_hi_pi)
                integ = torch.where(inner_pi_active, int_act, torch.where(track_man_pi, drive_cmd_base - kp * err, integ))
                u_drive_tgt = torch.where(inner_pi_active, u_pi, drive_cmd_base)

                a_plant = ((u_drive_tgt - u) * inv_sl_nom).clamp(-1.0, 1.0)
                ut = (u + a_plant * sl_eff_m).clamp(ulo_eff, uhi_eff)
                u = u + (ut - u).clamp(neg_sl_eff, sl_eff) * mvm
                drive_cmd_base = u

                ua = aa * ua + one_m_aa * u
                dl = ua - xv
                fs_eff = fs_base * (1.0 + c_seat * torch.exp(-xv.clamp_min(0.0) / 0.12)) if has_cseat else fs_base
                xv_n = torch.where(dl.abs() > fs_eff, ua - torch.sign(dl) * fd, xv).clamp(0.0, 1.0)
                xv = torch.where(stick_mv, xv, xv_n) if has_stick else xv_n
                if has_cap:
                    xv = torch.where(cap_on, xv.clamp(c_lo, c_hi), xv)
                q_raw = valve_flow(xv, gam, mvf)
                ue = (valve_authority(q_raw, q_anchor, mv_gain) * mvf) if has_auth else q_raw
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

        if use_compiled:
            sr, si, l1, l2, v, yt = dyn_step_fn(  # type: ignore[operator]
                sr, si, l1, l2, v, ud_j.contiguous(),
                lr_j.contiguous() if has_warp else lr_j,
                li_j.contiguous() if has_warp else li_j,
                one_m_lr_j.contiguous() if has_warp else one_m_lr_j,
                K_cr, K_ci, bias, od_seq_t[j],
                nlag,
                al_j.contiguous() if has_warp else al_j,
                bl_j.contiguous() if has_warp else bl_j,
                ig_mask, lam_ig, vc_ig,
                inv_tint, wa, ck, wb, wc, rowm,
            )
        else:
            sr_n = lr_j * sr - li_j * si + one_m_lr_j * ud_j
            si_n = lr_j * si + li_j * sr - li_j * ud_j
            sr, si = sr_n, si_n
            fast = (K_cr * sr - K_ci * si).sum(dim=(-2, -1)) + bias + od_seq_t[j]
            if max_nlag == 0:
                fl = fast
            elif max_nlag == 1:
                l1 = al_j * l1 + bl_j * fast
                assert nlag_eq0 is not None
                fl = torch.where(nlag_eq0, fast, l1)
            else:
                l1 = al_j * l1 + bl_j * fast
                l2 = al_j * l2 + bl_j * l1
                assert nlag_eq0 is not None and nlag_eq1 is not None
                fl = torch.where(nlag_eq0, fast, torch.where(nlag_eq1, l1, l2))
            if has_ig:
                vs = (v + (fl + lam_ig * (v - vc_ig)) * inv_tint).clamp(*LEV_STOP)
                v = torch.where(ig_mask, vs, fl).clamp(-60.0, 60.0).nan_to_num(0.0, 0.0, 0.0)
            else:
                v = fl.clamp(-60.0, 60.0).nan_to_num(0.0, 0.0, 0.0)
            yt = (
                apply_output_curve(v, wa, curve_kind=ck, wb=wb, wc=wc) * rowm
                if has_ck
                else apply_output_curve(v, wa) * rowm
            )

        if has_dvr and dvr_b is not None and dvsel is not None:
            if has_dv_delay and dv_lag is not None and dv_col is not None and b_ar_dv is not None:
                dv_vals = W_t[b_ar_dv, dv_col, t_pos - dv_lag]
            else:
                dv_vals = torch.gather(d_seq[:, j, :nd], 1, dvsel)
            yt = torch.where(dvr_b, dv_vals * rowm, yt)
        ys_out_t[j] = yt

    ys_out = ys_out_t.transpose(0, 1).contiguous()
    if prefix_ys:
        return torch.cat((torch.stack(prefix_ys, dim=1), ys_out), dim=1)
    return ys_out


__all__ = [
    "calm_free_response_wired_linear",
    "compute_wired_port_trust_mask",
    "is_wired_calm_compile_enabled",
    "linearize_wired_closed_loop_volterra",
    "set_wired_calm_compile",
]
