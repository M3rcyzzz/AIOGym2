"""Step-response linearization and block active-set DMC solver for hflash.

Provides:
  - `NominalModel`: frozen commissioning-only linear step-response container (zero privileged state).
  - `StepResponseModel`: full local step-response bundle (linear & mechanistic `ProcessBatch`).
  - `step_responses(batch, seg=0, k=0, horizon=60)`: unified exact local step responses (MV + DV + load).
  - `spd_solve(H, G)`: numerically safe batched SPD solver (LU <= 64, Cholesky > 64 with fallback).
  - `DMCSolver`: steady-state target layer + soft zone constraints (10x + Huber IRLS) + MV box/slew
    block active-set QP solver.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch

from hflash.core.linear_kernel import (
    HUBER,
    compute_phi,
    output_curve_deriv,
    valve_authority_deriv,
    valve_flow,
    valve_flow_deriv,
)
from hflash.core.types import ProcessBatch, SimState

LU_MAX: int = 64
DEFAULT_HORIZON: int = 60
DEFAULT_MOVE_TIMES: tuple[int, ...] = (0, 1, 2, 4, 7, 12, 20, 32)
LONG_MOVE_TIMES: tuple[int, ...] = (0, 1, 3, 6, 10, 16, 26, 42)
ZONE_WEIGHT_FACTOR: float = 10.0


def effective_horizon(
    batch: ProcessBatch,
    horizon: int,
    *,
    seg: int = 0,
    margin: int = 24,
    max_horizon: int = 160,
) -> int:
    """Expand a requested DMC horizon when active channels carry longer transport dead times.

    Prevents step-response truncation (`dead >= horizon`) on long-delay suites (`dmax=128`) where
    a short horizon would leave the step-response matrix identically zero on delayed channels.
    """
    h_req = max(1, int(horizon))
    c = batch.c
    nmv = batch.nmv
    max_dead = 0
    if len(batch.mech_groups) == 0 and nmv > 0:
        seg_t = torch.full((batch.n,), int(seg), dtype=torch.long, device=batch.device)
        P = batch.params(seg_t)
        if "dead" in P:
            dead = P["dead"][:, :, :nmv]
            row_on = (c["trk"] + c["zon"]) > 0
            mv_on = c["mvm"] > 0
            k_on = P["K"][:, :, :nmv].abs() > 1e-8
            mask = row_on[:, :, None] & mv_on[:, None, :] & k_on
            if bool(mask.any()):
                phi_min = 1.0
                if "warp" in c and bool((c["warp"] > 0).any()):
                    phi_min = 0.5
                max_dead = int(math.ceil(float(dead[mask].max().item()) / phi_min))
    elif len(batch.mech_groups) > 0:
        for grp in batch.mech_groups:
            din = getattr(grp, "din", None)
            if isinstance(din, torch.Tensor) and din.numel() > 0:
                max_dead = max(max_dead, int(din.max().item()))
    cap = min(int(max_horizon), int(batch.dmax) + int(margin))
    return max(h_req, min(cap, max_dead + int(margin))) if max_dead > 0 else h_req


def spd_solve(H: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Solve `H X = G` for batched symmetric positive definite `H (B, k, k)` and `G (B, k, r)` or `(B, k)`.

    Uses LU for `k <= 64` and Cholesky for `k > 64` (avoiding threaded MKL batched-LU hangs on CPU),
    with automatic per-item jitter/LU fallback when a matrix is near-singular.
    """
    squeeze = G.ndim == 2
    rhs = G.unsqueeze(-1) if squeeze else G
    k = H.shape[-1]
    if k == 0:
        out = rhs.new_zeros(rhs.shape)
        return out.squeeze(-1) if squeeze else out

    if k <= LU_MAX:
        X, info = torch.linalg.solve_ex(H, rhs)
        bad = info != 0
        if bool(bad.any()):
            eye = torch.eye(k, dtype=H.dtype, device=H.device)
            for idx in bad.nonzero().flatten().tolist():
                reg = 1e-8 * H[idx].diagonal().abs().amax().clamp_min(1.0)
                X[idx] = torch.linalg.solve_ex(H[idx] + reg * eye, rhs[idx])[0]
    else:
        L, info = torch.linalg.cholesky_ex(H)
        X = torch.cholesky_solve(rhs, L)
        bad = info != 0
        if bool(bad.any()):
            eye = torch.eye(k, dtype=H.dtype, device=H.device)
            for idx in bad.nonzero().flatten().tolist():
                reg = 1e-8 * H[idx].diagonal().abs().amax().clamp_min(1.0)
                X[idx] = torch.linalg.solve_ex(H[idx] + reg * eye, rhs[idx])[0]

    X = X.nan_to_num(0.0, 0.0, 0.0)
    return X.squeeze(-1) if squeeze else X


def _permute_cv(x: torch.Tensor, row_perm: Optional[torch.Tensor], dim: int) -> torch.Tensor:
    if row_perm is None:
        return x
    idx = row_perm.to(x.device, torch.long)
    if idx.ndim == 1:
        return x.index_select(dim, idx)
    # Batched (B, ncv)
    view_shape = [x.shape[0]] + [1] * (x.ndim - 1)
    view_shape[dim] = idx.shape[1]
    exp_shape = list(x.shape)
    exp_shape[dim] = idx.shape[1]
    return torch.gather(x, dim, idx.view(*view_shape).expand(*exp_shape))


def _permute_mv(x: torch.Tensor, mv_perm: Optional[torch.Tensor], dim: int) -> torch.Tensor:
    if mv_perm is None:
        return x
    idx = mv_perm.to(x.device, torch.long)
    if idx.ndim == 1:
        return x.index_select(dim, idx)
    view_shape = [x.shape[0]] + [1] * (x.ndim - 1)
    view_shape[dim] = idx.shape[1]
    exp_shape = list(x.shape)
    exp_shape[dim] = idx.shape[1]
    return torch.gather(x, dim, idx.view(*view_shape).expand(*exp_shape))


@dataclass(frozen=True)
class NominalModel:
    """Frozen t=0 commissioning linear model for zero-leakage public controllers (`StaticMPC`).

    Contains ONLY commissioning-time public-frame step responses and metadata — NEVER holds any
    reference to `ProcessBatch`, `SimState`, unmeasured loads, or post-event parameters.
    """

    S_pub: torch.Tensor            # (B, L+1, ncv, nmv): CV (scale units) per 1 slew-unit MV move
    Sd_pub: torch.Tensor           # (B, L+1, ncv, ncv): CV (scale units) per 1 unit DV-row change
    gain_pub: torch.Tensor         # (B, ncv, nmv): steady/terminal gain in public (scale/slew) units
    integ: torch.Tensor            # (B, ncv) bool: whether each CV row is integrating at commissioning
    zone_weight_ratio: torch.Tensor  # (B, ncv): scale0 / bandf0 (maps zone obs scale to bandf units)
    pairing: torch.Tensor          # (B, ncv, nmv): commissioning CV-MV pairing matrix
    mv_mask: torch.Tensor          # (B, nmv): active MV mask at commissioning
    cv_mask: torch.Tensor          # (B, ncv): active CV mask at commissioning

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "NominalModel":
        dev = torch.device(device) if device is not None else self.S_pub.device
        dt = dtype if dtype is not None else self.S_pub.dtype
        return NominalModel(
            S_pub=self.S_pub.to(dev, dt),
            Sd_pub=self.Sd_pub.to(dev, dt),
            gain_pub=self.gain_pub.to(dev, dt),
            integ=self.integ.to(dev),
            zone_weight_ratio=self.zone_weight_ratio.to(dev, dt),
            pairing=self.pairing.to(dev, dt),
            mv_mask=self.mv_mask.to(dev, dt),
            cv_mask=self.cv_mask.to(dev, dt),
        )


@dataclass(frozen=True)
class StepResponseModel:
    """Exact local linear step-response bundle for a linear and/or mechanistic `ProcessBatch`."""

    S: torch.Tensor                # (B, L+1, ncv, nmv): y_true per unit MV command u in [0, 1]
    Sd: torch.Tensor               # (B, L+1, ncv, nd): y_true per unit measured DV
    Sq: torch.Tensor               # (B, L+1, ncv, nq): y_true per unit unmeasured load (privileged)
    S_pub: torch.Tensor            # (B, L+1, ncv, nmv): (y/scale) per (u/slew), in public order
    Sd_pub: torch.Tensor           # (B, L+1, ncv, ncv): (y/scale) per DV-row unit, in public order
    gain_u: torch.Tensor           # (B, ncv, nmv): steady/terminal gain dy/du
    gain_pub: torch.Tensor         # (B, ncv, nmv): steady/terminal gain in public order
    integ: torch.Tensor            # (B, ncv) bool (canonical order)
    integ_pub: torch.Tensor        # (B, ncv) bool (public order)
    slew0: torch.Tensor            # (B, nmv)
    scale0: torch.Tensor           # (B, ncv)
    bandf0: torch.Tensor           # (B, ncv)
    zone_weight_ratio_pub: torch.Tensor  # (B, ncv) in public order
    pairing_pub: torch.Tensor      # (B, ncv, nmv) in public order
    mv_mask_pub: torch.Tensor      # (B, nmv) in public order
    cv_mask_pub: torch.Tensor      # (B, ncv) in public order
    phi: torch.Tensor              # (B,) time scale at linearization point

    def to_nominal_model(self) -> NominalModel:
        """Strip all privileged tensors and return a detached, frozen `NominalModel`."""
        return NominalModel(
            S_pub=self.S_pub.detach().clone(),
            Sd_pub=self.Sd_pub.detach().clone(),
            gain_pub=self.gain_pub.detach().clone(),
            integ=self.integ_pub.detach().clone(),
            zone_weight_ratio=self.zone_weight_ratio_pub.detach().clone(),
            pairing=self.pairing_pub.detach().clone(),
            mv_mask=self.mv_mask_pub.detach().clone(),
            cv_mask=self.cv_mask_pub.detach().clone(),
        )


def _convolve_mech_step(
    R_mech: torch.Tensor,
    aa: torch.Tensor,
    din: torch.Tensor,
    wscale: torch.Tensor,
    dq_du: torch.Tensor,
    chan: torch.Tensor,
    nmv: int,
    nu: int,
    dmax: int,
) -> torch.Tensor:
    """Convert raw mechanistic step response `R_mech (m, L+1, ny, nw)` into shell-channel step response
    `(m, L+1, ny, nu)` accounting for positioner lag `aa`, valve slope `dq_du`, `wscale`, and input delay `din`."""
    m, lp1, ny, nw = R_mech.shape
    L = lp1 - 1
    dev, dt = R_mech.device, R_mech.dtype
    # Impulse response h[t] = R[t] - R[t-1] for t = 1..L
    h = R_mech[:, 1:] - R_mech[:, :-1]  # (m, L, ny, nw)
    k_grid = torch.arange(1, L + 1, dtype=dt, device=dev)  # (L,)
    # Build input step profile u_in (m, L, nw): at step t >= 1, delayed by din
    chan_safe = chan.clamp(0, max(nu - 1, 0))
    is_valid = chan < nu
    is_mv = chan < nmv
    aa_pad = torch.cat((aa, torch.zeros(m, max(nu - nmv, 0), dtype=dt, device=dev)), dim=1)
    slope_pad = torch.cat((dq_du, torch.ones(m, max(nu - nmv, 0), dtype=dt, device=dev)), dim=1)
    aa_w = torch.gather(aa_pad, 1, chan_safe) * is_mv.to(dt)
    sl_w = torch.gather(slope_pad, 1, chan_safe) * wscale * is_valid.to(dt)

    din_c = din.clamp(0, dmax).to(dt)  # (m, nw)
    # Effective step time t_eff = t - din (1-indexed; active when t_eff >= 1)
    t_eff = k_grid[None, :, None] - din_c[:, None, :]  # (m, L, nw)
    active = t_eff >= 1.0
    u_step = torch.where(active, 1.0 - aa_w[:, None, :].pow(t_eff.clamp_min(0.0)), torch.zeros_like(t_eff))
    u_step = u_step * sl_w[:, None, :]  # (m, L, nw)

    # Exact causal discrete convolution: y[t] = sum_{s=1..t} h[s] * u_step[t - s + 1]
    # Because u_step[tau] is a step response and h[s] is impulse response,
    # Wait: y[t] = sum_{tau=1..t} R_imp[t - tau + 1] * u_step[tau] = sum_{s=1..t} h[s] * u_step[t - s + 1]
    # Note: for u_step = 1 (instant step, din=0, aa=0), sum_{s=1..t} h[s] = R_mech[t] - R_mech[0] = R_mech[t]! Exact!
    y_w = torch.zeros(m, lp1, ny, nw, dtype=dt, device=dev)
    for t in range(1, L + 1):
        # h[:, :t] has lags 1..t; u_step[:, :t].flip(1) has tau = t..1
        y_w[:, t] = (h[:, :t] * u_step[:, :t].flip(1)[:, :, None, :]).sum(dim=1)

    # Scatter-add from mechanistic inputs nw into shell channels nu
    out = torch.zeros(m, lp1, ny, nu, dtype=dt, device=dev)
    for iw in range(nw):
        ch_iw = chan[:, iw]
        valid_iw = ch_iw < nu
        if not bool(valid_iw.any()):
            continue
        idx_b = valid_iw.nonzero().flatten()
        out[idx_b, :, :, ch_iw[idx_b]] = out[idx_b, :, :, ch_iw[idx_b]] + y_w[idx_b, :, :, iw]
    return out


@torch.no_grad()
def step_responses(
    batch: ProcessBatch,
    seg: Union[int, torch.Tensor] = 0,
    k: Optional[int] = 0,
    horizon: int = DEFAULT_HORIZON,
    state: Optional[SimState] = None,
    *,
    apply_public_perm: bool = True,
) -> StepResponseModel:
    """Compute exact local step responses `(S, Sd, Sq, S_pub, Sd_pub)` for linear and mechanistic batches.

    Args:
        batch: `ProcessBatch` (linear, mechanistic, or mixed).
        seg: segment index (int or `(B,)` long tensor). If `k` is not None and `seg` is None, uses `batch.seg_at(k)`.
        k: optional decision index for ramp interpolation (`None` uses uninterpolated segment endpoint).
        horizon: number of future steps `L` (returns lags `0..L`, shape `(B, L+1, ...)`).
        state: optional current `SimState` to linearize around (defaults to `batch.start`).
        apply_public_perm: if True, `S_pub`, `Sd_pub`, and `gain_pub` follow `batch.row_perm` / `batch.mv_perm`.
    """
    ncv, nmv, nd, nq, ndq, nu = batch.dims
    n, dev, dt, dmax = batch.n, batch.device, batch.dtype, batch.dmax
    c = batch.c

    if isinstance(seg, torch.Tensor):
        seg_t = seg.to(dev, torch.long)
    else:
        seg_t = torch.full((n,), int(seg), dtype=torch.long, device=dev)

    P = batch.params(seg_t, k)
    t_task = batch.task(seg_t, k)

    if state is not None:
        u_op = state.xv
        v_op = state.v
        d_op = state.d
    else:
        u_op = batch.start["un"]
        v_op = batch.start["v"]
        d_op = P["dlev"] if ndq > 0 else torch.zeros(n, 0, dtype=dt, device=dev)

    phi = compute_phi(u_op, d_op, c)  # (n,)
    mvm = c["mvm"]
    mvf = c.get("mvf", mvm)
    dq_du = valve_flow_deriv(u_op, P["gam"]) * mvf  # (n, nmv)
    if "mv_gain" in P and "q_anchor" in c:
        q_op = valve_flow(u_op, P["gam"], mvf)
        dq_du = dq_du * valve_authority_deriv(q_op, c["q_anchor"], P["mv_gain"])
    dh_dv = output_curve_deriv(
        v_op,
        P["wa"],
        curve_kind=c.get("curve_kind"),
        wb=P.get("wb", c.get("wb")),
        wc=P.get("wc", c.get("wc")),
    )  # (n, ncv)

    # ---- 1. Linear-kernel exact discrete step response (mirrors `step_linear` op-for-op)
    L = int(horizon)
    aa_all = torch.cat((c["aa"], torch.zeros(n, ndq, dtype=dt, device=dev)), dim=1)  # (n, nu)
    in_scale = torch.cat((dq_du, c["dact"]), dim=1)  # (n, nu)
    t_steps = torch.arange(L + 1, dtype=dt, device=dev)  # 0..L
    # uin[:, t, :] is the effective input at step t >= 1 (0 at t == 0)
    uin = in_scale[:, None, :] * (1.0 - aa_all[:, None, :].pow(t_steps[None, :, None]))
    uin[:, 0, :] = 0.0

    e = phi[:, None, None]  # (n, 1, 1)
    df = (P["dead"] / e).clamp(0.0, float(dmax))
    d0 = df.floor().long()
    d1 = (d0 + 1).clamp_max(dmax)
    frac_d = df - d0.to(dt)

    m0, m1 = torch.exp(P["p1r"] * e), torch.exp(P["p2r"] * e)
    lr = torch.stack((m0 * torch.cos(P["p1i"] * e), m1 * torch.cos(P["p2i"] * e)), dim=-1)
    li = torch.stack((m0 * torch.sin(P["p1i"] * e), m1 * torch.sin(P["p2i"] * e)), dim=-1)
    cr = torch.stack((P["c0r"], P["c1r"]), dim=-1)
    ci = torch.stack((P["c0i"], P["c1i"]), dim=-1)
    al = torch.exp(-phi[:, None] / P["tlag"])[:, :, None]  # (n, ncv, 1)
    nlag = c["nlag"][:, :, None]
    ig = (c["integ"] > 0)[:, :, None]
    tint = c["tint"][:, :, None]
    lam = c["lam"][:, :, None]

    sr = torch.zeros(n, ncv, nu, 2, dtype=dt, device=dev)
    si = torch.zeros_like(sr)
    l1 = torch.zeros(n, ncv, nu, dtype=dt, device=dev)
    l2 = torch.zeros_like(l1)
    v_resp = torch.zeros(n, ncv, nu, dtype=dt, device=dev)
    V_all = torch.zeros(n, L + 1, ncv, nu, dtype=dt, device=dev)

    # Pre-expand uin for fast delay gather: (n, ncv, nu, L+1)
    ut = uin.transpose(1, 2)[:, None, :, :].expand(n, ncv, nu, L + 1)
    for step_t in range(1, L + 1):
        idx0 = (step_t - d0).clamp_min(0)
        idx1 = (step_t - d1).clamp_min(0)
        u0_d = torch.gather(ut, 3, idx0[..., None])[..., 0]
        u1_d = torch.gather(ut, 3, idx1[..., None])[..., 0]
        ud = ((1.0 - frac_d) * u0_d + frac_d * u1_d)[..., None]
        sr_new = lr * sr - li * si + (1.0 - lr) * ud
        si_new = lr * si + li * sr - li * ud
        sr, si = sr_new, si_new
        mode = (cr * sr - ci * si).sum(dim=-1)
        fast = P["K"] * mode
        l1 = al * l1 + (1.0 - al) * fast
        l2 = al * l2 + (1.0 - al) * l1
        fl = torch.where(nlag == 0, fast, torch.where(nlag == 1, l1, l2))
        v_int = v_resp + (fl + lam * v_resp) / tint
        v_resp = torch.where(ig, v_int, fl)
        V_all[:, step_t] = v_resp

    # ---- 2. Mechanistic-group override (exact symbolic linearization via `Mech.responses`)
    if batch.mech_groups:
        mrow = c["mrow"] > 0
        for g in batch.mech_groups:
            gi, ar, m = g.idx, g.ar, g.m
            sg = seg_t[gi]
            if k is not None:
                w_r = ((k + 1 - batch.seg_k[gi, sg]).to(dt) / batch.ramp[gi, sg].clamp_min(1.0)).clamp(0.0, 1.0)[:, None]
                p_op = g.P[ar, (sg - 1).clamp_min(0)] + w_r * (g.P[ar, sg] - g.P[ar, (sg - 1).clamp_min(0)])
            else:
                p_op = g.P[ar, sg]
            din_shift = P.get("din_shift")
            if din_shift is not None:
                is_mv_w = g.chan < nmv
                din_eff = torch.where(is_mv_w, g.din + din_shift[gi].round().long(), g.din).clamp(0, dmax)
            else:
                din_eff = g.din.clamp_max(dmax)
            if state is not None:
                x_op = state.mx[gi, : m.nx]
                hist = torch.cat((state.buf[gi], state.buf.new_zeros(gi.numel(), dmax + 1, 1)), dim=2)
                w_op = g.wbase + g.wscale * hist[ar[:, None], din_eff, g.chan]
            else:
                x_op = batch.start["mx"][gi, : m.nx] if "mx" in batch.start else g.x0
                w0_shell = torch.cat((batch.start["ue"][gi], P["dlev"][gi]), dim=1) if ndq > 0 else batch.start["ue"][gi]
                w0_pad = torch.cat((w0_shell, w0_shell.new_zeros(gi.numel(), 1)), dim=1)
                w_op = g.wbase + g.wscale * w0_pad[ar[:, None], g.chan.clamp_max(nu)]

            R_mech = m.responses(x_op, w_op, p_op, L).to(device=dev, dtype=dt)  # (m, L+1, ny, nw)
            V_mech_y = _convolve_mech_step(
                R_mech,
                c["aa"][gi],
                din_eff,
                g.wscale,
                dq_du[gi],
                g.chan,
                nmv,
                nu,
                dmax,
            )  # (m, L+1, ny, nu)
            V_mech_v = V_mech_y / g.rspan[:, None, :, None].clamp_min(1e-12)
            # Scatter into V_all[gi] on valid orow (< ncv) where mrow is True
            for iy in range(g.orow.shape[1]):
                row_iy = g.orow[:, iy]
                valid_iy = row_iy < ncv
                if not bool(valid_iy.any()):
                    continue
                sub_idx = valid_iy.nonzero().flatten()
                b_idx = gi[sub_idx]
                r_idx = row_iy[sub_idx]
                use_m = mrow[b_idx, r_idx]
                if bool(use_m.any()):
                    b_use = b_idx[use_m]
                    r_use = r_idx[use_m]
                    s_use = sub_idx[use_m]
                    V_all[b_use, :, r_use, :] = V_mech_v[s_use, :, iy, :]

    # Map internal state v -> y_true via output_curve_deriv * prc
    Y_all = V_all * (dh_dv * c["prc"])[:, None, :, None]
    S = Y_all[:, :, :, :nmv]
    Sd = Y_all[:, :, :, nmv : nmv + nd] if nd > 0 else torch.zeros(n, L + 1, ncv, 0, dtype=dt, device=dev)
    Sq = Y_all[:, :, :, nmv + nd : nu] if nq > 0 else torch.zeros(n, L + 1, ncv, 0, dtype=dt, device=dev)

    # Convert to public obs units: CV in `scale0` units, MV in `slew0` units
    scale0 = t_task["scale"].clamp_min(1e-12)
    bandf0 = c["bandf"].clamp_min(1e-12)
    slew0 = c["slew"]
    S_pub_can = S * (slew0[:, None, None, :] / scale0[:, None, :, None]) * mvm[:, None, None, :]

    # Map measured DV step response Sd (n, L+1, ncv, nd) into CV-indexed DV matrix Sd_pub (n, L+1, ncv, ncv)
    # where column `r` is the response of every process CV to a +1 change in DV row `r` (0 for non-DV rows / blind)
    Sd_pub_can = torch.zeros(n, L + 1, ncv, ncv, dtype=dt, device=dev)
    if nd > 0 and not batch.blind and "dvsel" in c:
        dvr_mask = (c["dvr"] > 0) & (c["rowm"] > 0)
        dvsel = c["dvsel"].clamp(0, nd - 1)
        for r_idx in range(ncv):
            active_r = dvr_mask[:, r_idx]
            if not bool(active_r.any()):
                continue
            b_idx = active_r.nonzero().flatten()
            j_dv = dvsel[b_idx, r_idx]
            dv_sc = scale0[b_idx, r_idx]
            Sd_pub_can[b_idx, :, :, r_idx] = (
                Sd[b_idx, :, :, j_dv] * (dv_sc[:, None, None] / scale0[b_idx, None, :])
            )

    integ_can = (c["integ"] > 0) & (c["prc"] > 0)
    zwr_can = (scale0 / bandf0) * c["rowm"]
    rowm_can = c["rowm"] * (1.0 - c["dvr"]) if batch.blind else c["rowm"]
    link_can = c["link"] * rowm_can[:, :, None] * mvm[:, None, :]

    gain_u = S[:, -1]
    gain_pub_can = S_pub_can[:, -1]

    if apply_public_perm and (batch.row_perm is not None or batch.mv_perm is not None):
        rp, mp = batch.row_perm, batch.mv_perm
        S_pub = _permute_mv(_permute_cv(S_pub_can, rp, dim=2), mp, dim=3)
        Sd_pub = _permute_cv(_permute_cv(Sd_pub_can, rp, dim=2), rp, dim=3)
        gain_pub = _permute_mv(_permute_cv(gain_pub_can, rp, dim=1), mp, dim=2)
        integ_pub = _permute_cv(integ_can, rp, dim=1)
        zwr_pub = _permute_cv(zwr_can, rp, dim=1)
        pairing_pub = _permute_mv(_permute_cv(link_can, rp, dim=1), mp, dim=2)
        mv_mask_pub = _permute_mv(mvm, mp, dim=1)
        cv_mask_pub = _permute_cv(rowm_can, rp, dim=1)
    else:
        S_pub = S_pub_can
        Sd_pub = Sd_pub_can
        gain_pub = gain_pub_can
        integ_pub = integ_can
        zwr_pub = zwr_can
        pairing_pub = link_can
        mv_mask_pub = mvm
        cv_mask_pub = rowm_can

    return StepResponseModel(
        S=S,
        Sd=Sd,
        Sq=Sq,
        S_pub=S_pub,
        Sd_pub=Sd_pub,
        gain_u=gain_u,
        gain_pub=gain_pub,
        integ=integ_can,
        integ_pub=integ_pub,
        slew0=slew0,
        scale0=scale0,
        bandf0=bandf0,
        zone_weight_ratio_pub=zwr_pub,
        pairing_pub=pairing_pub,
        mv_mask_pub=mv_mask_pub,
        cv_mask_pub=cv_mask_pub,
        phi=phi,
    )


def _select_move_times(P: int, move_times: Optional[Sequence[int]] = None) -> tuple[int, ...]:
    if move_times is not None:
        mt = tuple(sorted({int(t) for t in move_times if 0 <= int(t) < P}))
        return mt if mt else (0,)
    base = LONG_MOVE_TIMES if P >= 100 else DEFAULT_MOVE_TIMES
    mt = tuple(t for t in base if t < P)
    return mt if mt else (0,)


def _select_zone_lags(P: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    cand = (1, 2, 4, 8, 16, 28, 44, 60, 90, 128, 180, 240)
    zl = [t for t in cand if t < P]
    if not zl or zl[-1] != P:
        zl.append(P)
    # Trapezoidal / midpoint interval widths summing to P
    weights: list[float] = []
    for idx, t in enumerate(zl):
        prev = 0 if idx == 0 else zl[idx - 1]
        nxt = P if idx == len(zl) - 1 else zl[idx + 1]
        w = 0.5 * (t - prev) + (0.5 * (nxt - t) if idx < len(zl) - 1 else 0.0)
        if idx == 0:
            w = float(t) + (0.5 * (nxt - t) if len(zl) > 1 else 0.0)
        weights.append(max(w, 1.0))
    total = sum(weights)
    scale = float(P) / max(total, 1.0)
    return tuple(zl), tuple(w * scale for w in weights)


class DMCSolver:
    """Batched Dynamic Matrix Controller with steady-state target optimization, soft zone constraints
    (10x weight + Huber IRLS relaxation), and MV position + single-step slew rate limits.

    Operates in arbitrary linear signal coordinates (either public `(scale, slew)` coordinates or
    canonical `(y_true, u)` coordinates) determined purely by the step-response matrix `S`.
    """

    def __init__(
        self,
        S: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        move_times: Optional[Sequence[int]] = None,
        move_suppression: float = 1.0,
        lam_rel: float = 0.02,
        zone_weight: float = ZONE_WEIGHT_FACTOR,
        zone_backoff: float = 0.2,
        huber_delta: float = HUBER,
        use_steady_layer: bool = True,
        qp_iters: int = 8,
        steady_iters: int = 6,
        integ: Optional[torch.Tensor] = None,
        zone_weight_ratio: Optional[torch.Tensor] = None,
    ) -> None:
        """Build solver for step-response tensor `S (B, L+1, ncv, nmv)`."""
        self.B, lp1, self.ncv, self.nmv = S.shape
        self.device = S.device
        self.dtype = S.dtype
        self.P = min(int(horizon) if horizon is not None else lp1 - 1, lp1 - 1)
        if self.P < 1:
            raise ValueError(f"DMCSolver requires horizon >= 1, got {self.P}")
        self.MT = _select_move_times(self.P, move_times)
        self.M = len(self.MT)
        self.ZL, self.ZDT = _select_zone_lags(self.P)
        self.move_suppression = float(move_suppression)
        self.lam_rel = float(lam_rel)
        self.zone_weight = float(zone_weight)
        self.zone_backoff = float(zone_backoff)
        self.huber_delta = float(huber_delta)
        self.use_steady_layer = bool(use_steady_layer)
        self.qp_iters = int(qp_iters)
        self.steady_iters = int(steady_iters)

        self.S = S[:, : self.P + 1].detach().clone()
        self.integ = (
            integ.to(self.device, torch.bool).detach().clone()
            if integ is not None
            else torch.zeros(self.B, self.ncv, dtype=torch.bool, device=self.device)
        )
        self.zone_weight_ratio = (
            zone_weight_ratio.to(self.device, self.dtype).detach().clone()
            if zone_weight_ratio is not None
            else torch.ones(self.B, self.ncv, dtype=self.dtype, device=self.device)
        )

        # Precompute block first-difference matrix D: dU = D @ X (X: cumulative moves at MT)
        D_blk = torch.eye(self.M, dtype=torch.float64, device=self.device) - torch.diag(
            torch.ones(self.M - 1, dtype=torch.float64, device=self.device), -1
        )
        self._D = torch.kron(D_blk, torch.eye(self.nmv, dtype=torch.float64, device=self.device))  # (M*nmv, M*nmv)
        self._MT_t = torch.tensor(self.MT, dtype=torch.float64, device=self.device)
        self._ZDT_sqrt = torch.tensor(self.ZDT, dtype=torch.float64, device=self.device).sqrt()

        # Precompute unweighted dynamic response in X coordinates:
        # A_raw: (B, P, ncv, M*nmv), Az_raw: (B, len(ZL), ncv, M*nmv)
        self._A_X, self._Az_X = self._build_dynamic_matrices(self.S)
        # Steady-state gains: self-regulating -> S[:, -1]; integrating -> terminal rate (S[:, -1] - S[:, -2])
        tail_rate = self.S[:, -1] - self.S[:, -2]
        self._G_ss = torch.where(self.integ[:, :, None], tail_rate, self.S[:, -1]).double()

    def _build_dynamic_matrices(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, ncv, nmv = S.shape
        P, M = self.P, self.M
        s64 = S[:, 1 : P + 1].double()  # (B, P, ncv, nmv), lag 1..P
        # A_dU: (B, P, ncv, M, nmv)
        A_dU = torch.zeros(B, P, ncv, M, nmv, dtype=torch.float64, device=self.device)
        for j, tj in enumerate(self.MT):
            A_dU[:, tj:, :, j, :] = s64[:, : P - tj]
        A_dU_flat = A_dU.reshape(B, P * ncv, M * nmv)
        A_X = (A_dU_flat @ self._D).reshape(B, P, ncv, M * nmv)

        Az_dU = torch.zeros(B, len(self.ZL), ncv, M, nmv, dtype=torch.float64, device=self.device)
        for i, tz in enumerate(self.ZL):
            for j, tj in enumerate(self.MT):
                if tj < tz:
                    Az_dU[:, i, :, j, :] = s64[:, tz - tj - 1]
        Az_X = (Az_dU.reshape(B, len(self.ZL) * ncv, M * nmv) @ self._D).reshape(B, len(self.ZL), ncv, M * nmv)
        return A_X, Az_X

    def update_model(
        self,
        S: torch.Tensor,
        *,
        integ: Optional[torch.Tensor] = None,
        zone_weight_ratio: Optional[torch.Tensor] = None,
    ) -> None:
        """Refresh internal dynamic matrices when step response `S` changes (used by `AdaptiveMPC`)."""
        self.S = S[:, : self.P + 1].detach().clone().to(self.device, self.dtype)
        if integ is not None:
            self.integ = integ.to(self.device, torch.bool).detach().clone()
        if zone_weight_ratio is not None:
            self.zone_weight_ratio = zone_weight_ratio.to(self.device, self.dtype).detach().clone()
        self._A_X, self._Az_X = self._build_dynamic_matrices(self.S)
        tail_rate = self.S[:, -1] - self.S[:, -2]
        self._G_ss = torch.where(self.integ[:, :, None], tail_rate, self.S[:, -1]).double()

    @torch.no_grad()
    def _steady_targets(
        self,
        y_free: torch.Tensor,
        y_target: torch.Tensor,
        cv_is_tracked: torch.Tensor,
        cv_is_zone: torch.Tensor,
        cv_priority: torch.Tensor,
        cv_mask: torch.Tensor,
        z_lo: torch.Tensor,
        z_hi: torch.Tensor,
        u_lo_rel: torch.Tensor,
        u_hi_rel: torch.Tensor,
        mv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Steady-state target optimization layer: finds best reachable steady targets under MV & zone limits."""
        B, ncv, nmv = self.B, self.ncv, self.nmv
        m64 = mv_mask.double()
        G = self._G_ss * m64[:, None, :]  # (B, ncv, nmv)

        # Steady-state free prediction (rate for integrating CVs, terminal value for self-regulating)
        y_ss_free = torch.where(
            self.integ,
            (y_free[:, -1] - y_free[:, -2]).double() if y_free.shape[1] >= 2 else torch.zeros(B, ncv, dtype=torch.float64, device=self.device),
            y_free[:, -1].double(),
        )
        # Desired steady-state value: 0 rate for integrating CVs, y_target for self-regulating
        y_ss_want = torch.where(self.integ, torch.zeros_like(y_ss_free), y_target.double())

        trk = (cv_is_tracked > 0.5) & (cv_mask > 0.5)
        zon = (cv_is_zone > 0.5) & (cv_mask > 0.5)
        w_trk = torch.sqrt(cv_priority.double().clamp_min(0.0)) * trk.double()
        # High priority on balancing integrating CV rates
        w_trk = torch.where(self.integ & trk, w_trk * 50.0, w_trk)

        zwr = self.zone_weight_ratio.double().clamp_min(1e-6)
        w_zon = math.sqrt(self.zone_weight) * zwr * zon.double()
        # Zone back-off inside limits (capped at 20% of zone width)
        half_span = 0.5 * (z_hi.double() - z_lo.double()).clamp_min(0.0)
        backoff = torch.minimum(
            torch.full_like(half_span, self.zone_backoff) / zwr,
            0.2 * half_span,
        ) * zon.double()
        zlo_b = torch.where(z_lo.double() > -1e5, z_lo.double() + backoff, z_lo.double())
        zhi_b = torch.where(z_hi.double() < 1e5, z_hi.double() - backoff, z_hi.double())

        J = w_trk[:, :, None] * G  # (B, ncv, nmv)
        e = w_trk * (y_ss_want - y_ss_free)  # (B, ncv)
        H0 = J.transpose(1, 2) @ J
        diag_scale = H0.diagonal(dim1=1, dim2=2).amax(-1).clamp_min(1.0)
        ridge = torch.diag_embed(1.0 - m64 + 1e-6 * diag_scale[:, None])
        H0 = H0 + ridge
        g0 = (J.transpose(1, 2) @ e.unsqueeze(-1)).squeeze(-1)

        lo = (u_lo_rel.double() * m64)
        hi = (u_hi_rel.double() * m64)
        lo = torch.minimum(lo, hi)

        x = spd_solve(H0, g0)
        y_ss = y_ss_free + (G @ x.unsqueeze(-1)).squeeze(-1)
        need = (
            ((x < lo - 1e-7) | (x > hi + 1e-7)).any(-1)
            | (((y_ss < zlo_b - 1e-7) | (y_ss > zhi_b + 1e-7)) & zon).any(-1)
        )
        if not bool(need.any()):
            return y_target, zlo_b.to(self.dtype), zhi_b.to(self.dtype)

        x = torch.minimum(torch.maximum(x, lo), hi)
        fixed = torch.zeros_like(x, dtype=torch.bool)
        for _ in range(self.steady_iters):
            y_ss = y_ss_free + (G @ x.unsqueeze(-1)).squeeze(-1)
            z_act = (((y_ss < zlo_b) | (y_ss > zhi_b)) & zon & (~self.integ)).double()
            z_lim = torch.where(y_ss < zlo_b, zlo_b, zhi_b)
            Jz = (w_zon * z_act)[:, :, None] * G
            Hc = H0 + Jz.transpose(1, 2) @ Jz
            gc = g0 + (Jz.transpose(1, 2) @ (w_zon * z_act * (z_lim - y_ss_free)).unsqueeze(-1)).squeeze(-1)

            grad = (Hc @ x.unsqueeze(-1)).squeeze(-1) - gc
            tol = 1e-9 * (gc.abs().amax(-1, keepdim=True) + 1.0)
            out_b = ((x < lo) | (x > hi)) & ~fixed
            back = fixed & ((hi - lo) > 1e-12) & (((x >= hi - 1e-9) & (grad > tol)) | ((x <= lo + 1e-9) & (grad < -tol)))
            if not bool(out_b.any()) and not bool(back.any()):
                # Check if free solve changes x meaningfully
                pass
            fixed = (fixed | out_b) & ~back
            xc = torch.where(fixed, torch.minimum(torch.maximum(x, lo), hi), torch.zeros_like(x))
            free = (~fixed).double()
            A_sys = Hc * free[:, :, None] * free[:, None, :] + torch.diag_embed(fixed.double())
            rhs = torch.where(fixed, xc, gc - (Hc @ xc.unsqueeze(-1)).squeeze(-1))
            x_new = spd_solve(A_sys, rhs)
            x_new = torch.minimum(torch.maximum(x_new, lo), hi)
            if float((x_new - x).abs().max()) < 1e-8:
                x = x_new
                break
            x = x_new

        y_reach = y_ss_free + (G @ x.unsqueeze(-1)).squeeze(-1)
        # Only replace tracked self-regulating targets when constraints actually limit reachability
        constrained = need[:, None]
        tgt_out = torch.where(constrained & trk & (~self.integ), y_reach, y_target.double()).to(self.dtype)
        zlo_out = torch.where(constrained & zon, torch.minimum(zlo_b, y_reach), zlo_b).to(self.dtype)
        zhi_out = torch.where(constrained & zon, torch.maximum(zhi_b, y_reach), zhi_b).to(self.dtype)
        return tgt_out, zlo_out, zhi_out

    @torch.no_grad()
    def solve(
        self,
        y_free: torch.Tensor,
        *,
        y_target: torch.Tensor,
        cv_is_tracked: torch.Tensor,
        cv_is_zone: torch.Tensor,
        cv_priority: torch.Tensor,
        cv_mask: torch.Tensor,
        z_lo: torch.Tensor,
        z_hi: torch.Tensor,
        u_lo_rel: torch.Tensor,
        u_hi_rel: torch.Tensor,
        mv_mask: torch.Tensor,
        slew_scale: float = 1.0,
        full_plan: bool = False,
    ) -> torch.Tensor:
        """Compute optimal first-step move `(B, nmv)` (or full planned positions `(B, M, nmv)` if `full_plan=True`).

        Args:
            y_free: `(B, P, ncv)` predicted free response for future steps `k+1..k+P`.
            y_target: `(B, ncv)` desired tracked CV targets (0 in normalized obs coordinates).
            cv_is_tracked, cv_is_zone, cv_priority, cv_mask: `(B, ncv)`.
            z_lo, z_hi: `(B, ncv)` zone limits (in same coordinates as `y_free`).
            u_lo_rel, u_hi_rel: `(B, nmv)` MV position bounds relative to current MV position, in move units.
            mv_mask: `(B, nmv)` active MV mask.
            slew_scale: max move magnitude per decision step (1.0 in slew-normalized coordinates).
        """
        B, P, ncv = y_free.shape
        if P != self.P:
            if P > self.P:
                y_free = y_free[:, : self.P]
            else:
                pad = y_free[:, -1:].expand(B, self.P - P, ncv)
                y_free = torch.cat((y_free, pad), dim=1)

        if self.use_steady_layer:
            tgt_eff, zlo_eff, zhi_eff = self._steady_targets(
                y_free,
                y_target,
                cv_is_tracked,
                cv_is_zone,
                cv_priority,
                cv_mask,
                z_lo,
                z_hi,
                u_lo_rel,
                u_hi_rel,
                mv_mask,
            )
        else:
            tgt_eff, zlo_eff, zhi_eff = y_target, z_lo, z_hi

        m64 = mv_mask.double()
        trk = (cv_is_tracked > 0.5) & (cv_mask > 0.5)
        zon = (cv_is_zone > 0.5) & (cv_mask > 0.5)
        w_y = torch.sqrt(cv_priority.double().clamp_min(0.0)) * trk.double()  # (B, ncv)
        # Huber IRLS weight on large initial tracking residuals so extreme transients don't dominate
        err_free = tgt_eff.double()[:, None, :] - y_free.double()  # (B, P, ncv)
        w_err = w_y[:, None, :] * err_free  # (B, P, ncv)
        if self.huber_delta > 0:
            ae = err_free.abs()
            h_wt = torch.where(ae > self.huber_delta, torch.sqrt(self.huber_delta / ae.clamp_min(1e-6)), torch.ones_like(ae))
        else:
            h_wt = torch.ones_like(err_free)

        # Weighted dynamic matrix A_w: (B, P*ncv, M*nmv)
        wt_full = (w_y[:, None, :] * h_wt)  # (B, P, ncv)
        A_w = (self._A_X * wt_full[:, :, :, None]).reshape(B, self.P * ncv, self.M * self.nmv)
        E_w = (wt_full * err_free).reshape(B, self.P * ncv)

        H_track = A_w.transpose(1, 2) @ A_w  # (B, M*nmv, M*nmv)
        g_track = (A_w.transpose(1, 2) @ E_w.unsqueeze(-1)).squeeze(-1)

        # Move suppression in dU space transformed to X space: D^T diag(sup) D
        # Relative damping on A_dU diagonal + small absolute floor (aligned with 0.001 move penalty)
        # Compute diagonal of H in dU space via D^{-T} or directly from D:
        D = self._D
        # Transform H_track back? Simpler: compute diagonal of H_track directly for scale, plus D^T sup D
        h_diag = H_track.diagonal(dim1=1, dim2=2).clamp_min(0.0)
        # Average per-MV sensitivity across blocks
        mv_scale = h_diag.view(B, self.M, self.nmv).mean(dim=1).clamp_min(1e-4)  # (B, nmv)
        sup_du = (
            0.001 * self.P + 0.02 * self.move_suppression + (self.lam_rel * self.move_suppression) * mv_scale
        )  # (B, nmv)
        sup_du = torch.where(m64 > 0.5, sup_du, torch.ones_like(sup_du))
        sup_vec = sup_du.repeat(1, self.M)  # (B, M*nmv)
        H_sup = D.T[None, :, :] @ (sup_vec[:, :, None] * D[None, :, :])
        # Inactive MVs get unit identity on diagonal to keep H strictly SPD
        inactive = (1.0 - m64).repeat(1, self.M)
        H = H_track + H_sup + torch.diag_embed(inactive)
        g = g_track * m64.repeat(1, self.M)

        # MV reachability bounds at each move knot t_m: inside [u_lo_rel, u_hi_rel] AND |X_m| <= (t_m + 1) * slew_scale
        steps_avail = (self._MT_t + 1.0)[None, :, None] * float(slew_scale)  # (1, M, 1)
        u_lo_m = u_lo_rel.double()[:, None, :]
        u_hi_m = u_hi_rel.double()[:, None, :]
        # If currently outside newly narrowed MV limits, move back at slew rate without infeasibility
        lo_m = torch.maximum(-steps_avail, torch.minimum(u_lo_m, steps_avail)) * m64[:, None, :]
        hi_m = torch.minimum(steps_avail, torch.maximum(u_hi_m, -steps_avail)) * m64[:, None, :]
        lo = torch.minimum(lo_m, hi_m).reshape(B, self.M * self.nmv)
        hi = torch.maximum(lo_m, hi_m).reshape(B, self.M * self.nmv)

        # Zone constraints at lags ZL
        has_zone = bool(zon.any())
        if has_zone:
            zl_idx = [t - 1 for t in self.ZL]
            yz_free = y_free[:, zl_idx, :].double()  # (B, nz_lags, ncv)
            zwr = self.zone_weight_ratio.double().clamp_min(1e-6)
            wz_grid = math.sqrt(self.zone_weight) * self._ZDT_sqrt[None, :, None] * (zwr * zon.double())[:, None, :]
            Az = (self._Az_X * wz_grid[:, :, :, None]).reshape(B, len(self.ZL) * ncv, self.M * self.nmv)
            zlo_g = ((zlo_eff.double()[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
            zhi_g = ((zhi_eff.double()[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
            zon_flat = zon[:, None, :].expand(B, len(self.ZL), ncv).reshape(B, -1)
        else:
            Az = zlo_g = zhi_g = zon_flat = None

        X = spd_solve(H, g)
        need = ((X < lo - 1e-9) | (X > hi + 1e-9)).any(-1)
        if has_zone:
            pz = (Az @ X.unsqueeze(-1)).squeeze(-1)
            need = need | (((pz < zlo_g) | (pz > zhi_g)) & zon_flat).any(-1)

        if bool(need.any()):
            idx_n = need.nonzero().flatten()
            Hn, gn, lon, hin, xn = H[idx_n], g[idx_n], lo[idx_n], hi[idx_n], X[idx_n]
            Azn = Az[idx_n] if has_zone else None
            zln = zlo_g[idx_n] if has_zone else None
            zhn = zhi_g[idx_n] if has_zone else None
            zfn = zon_flat[idx_n] if has_zone else None

            fixed = torch.zeros_like(xn, dtype=torch.bool)
            prev_zact = None
            tol = 1e-9 * (gn.abs().amax(-1, keepdim=True) + 1.0)
            for _ in range(self.qp_iters):
                Hc, gc = Hn, gn
                if has_zone:
                    pz = (Azn @ xn.unsqueeze(-1)).squeeze(-1)
                    z_act = ((pz < zln) | (pz > zhn)) & zfn
                    same_z = prev_zact is not None and bool((z_act == prev_zact).all())
                    prev_zact = z_act
                    z_tgt = torch.where(pz < zln, zln, zhn)
                    # Huber IRLS relaxation on zone violations exceeding huber_delta
                    if self.huber_delta > 0:
                        z_viol = torch.where(pz < zln, zln - pz, pz - zhn).clamp_min(0.0)
                        hz = torch.where(
                            z_viol > self.huber_delta * math.sqrt(self.zone_weight),
                            torch.sqrt((self.huber_delta * math.sqrt(self.zone_weight)) / z_viol.clamp_min(1e-6)),
                            torch.ones_like(z_viol),
                        )
                        za_w = z_act.double() * hz
                    else:
                        za_w = z_act.double()
                    Aa = Azn * za_w[:, :, None]
                    Hc = Hn + Aa.transpose(1, 2) @ Aa
                    gc = gn + (Aa.transpose(1, 2) @ (z_tgt * za_w).unsqueeze(-1)).squeeze(-1)
                else:
                    same_z = True

                out_b = ((xn < lon) | (xn > hin)) & ~fixed
                grad = (Hc @ xn.unsqueeze(-1)).squeeze(-1) - gc
                back = fixed & ((hin - lon) > 1e-12) & (((xn >= hin) & (grad > tol)) | ((xn <= lon) & (grad < -tol)))
                if same_z and not bool(out_b.any()) and not bool(back.any()):
                    break
                fixed = (fixed | out_b) & ~back
                xc = torch.where(fixed, torch.minimum(torch.maximum(xn, lon), hin), torch.zeros_like(xn))
                free = (~fixed).double()
                A_sys = Hc * free[:, :, None] * free[:, None, :] + torch.diag_embed(fixed.double())
                rhs = torch.where(fixed, xc, gc - (Hc @ xc.unsqueeze(-1)).squeeze(-1))
                xn = spd_solve(A_sys, rhs)

            xn = torch.minimum(torch.maximum(xn, lon), hin)
            X = X.index_copy(0, idx_n, xn)

        X = torch.minimum(torch.maximum(X, lo), hi)
        if full_plan:
            return X.view(B, self.M, self.nmv).to(self.dtype)
        # First move in [-slew_scale, slew_scale], normalized to [-1, 1] action units
        move0 = X[:, : self.nmv] / max(float(slew_scale), 1e-9)
        return (move0.clamp(-1.0, 1.0) * m64).to(self.dtype)
