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
from typing import Any, Literal, Optional, Sequence, Union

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


def effective_unit_horizons(
    batch: ProcessBatch,
    horizon: int,
    *,
    seg: int = 0,
    margin: int = 24,
    max_horizon: int = 160,
) -> list[int]:
    """Compute per-unit effective DMC horizons strictly isolated from sibling units in `batch` (#736).

    Every entry `h[i]` is mathematically guaranteed identical to
    `effective_horizon(batch.select_units([i]), horizon, seg=seg, margin=margin, max_horizon=max_horizon)`,
    preventing a long-delay or time-warped sibling unit from changing another unit's horizon.
    """
    n = int(batch.n)
    if n == 0:
        return []
    h_req = max(1, int(horizon))
    c = batch.c
    nmv = batch.nmv
    cap = min(int(max_horizon), int(batch.dmax) + int(margin))

    mech_units: set[int] = set()
    mech_max_dead: dict[int, int] = {}
    for grp in batch.mech_groups:
        idx_list = grp.idx.detach().cpu().tolist()
        din = getattr(grp, "din", None)
        has_din = isinstance(din, torch.Tensor) and din.numel() > 0
        for loc_i, orig_u in enumerate(idx_list):
            u = int(orig_u)
            mech_units.add(u)
            if has_din:
                d_u = int(din[loc_i].max().item())
                mech_max_dead[u] = max(mech_max_dead.get(u, 0), d_u)

    need_linear = len(mech_units) < n and nmv > 0
    dead: Optional[torch.Tensor] = None
    mask: Optional[torch.Tensor] = None
    has_warp = "warp" in c
    if need_linear:
        seg_t = torch.full((n,), int(seg), dtype=torch.long, device=batch.device)
        P = batch.params(seg_t)
        if "dead" in P:
            dead = P["dead"][:, :, :nmv]
            row_on = (c["trk"] + c["zon"]) > 0
            mv_on = c["mvm"] > 0
            k_on = P["K"][:, :, :nmv].abs() > 1e-8
            mask = row_on[:, :, None] & mv_on[:, None, :] & k_on

    out: list[int] = []
    for i in range(n):
        max_dead_i = 0
        if i in mech_units:
            max_dead_i = mech_max_dead.get(i, 0)
        elif dead is not None and mask is not None:
            mask_i = mask[i]
            if bool(mask_i.any()):
                phi_min_i = 0.5 if (has_warp and bool((c["warp"][i] > 0).any())) else 1.0
                max_dead_i = int(math.ceil(float(dead[i][mask_i].max().item()) / phi_min_i))
        out.append(max(h_req, min(cap, max_dead_i + int(margin))) if max_dead_i > 0 else h_req)
    return out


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


def _rfft_1pole(x: torch.Tensor, a: torch.Tensor, s0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact causal 1-pole recurrence `s[j] = a * s[j-1] + (1 - a) * x[j]` along dim -1 via rfft."""
    P = x.shape[-1]
    if P <= 0:
        return x
    dt = x.dtype
    nfft = 1 << (2 * P - 1).bit_length()
    m = torch.arange(P, device=x.device, dtype=dt)
    a_u = a.to(dt).unsqueeze(-1)
    a_pow = a_u.pow(m)
    h = (1.0 - a_u) * a_pow
    conv = torch.fft.irfft(
        torch.fft.rfft(x, n=nfft, dim=-1) * torch.fft.rfft(h, n=nfft, dim=-1),
        n=nfft,
        dim=-1,
    )[..., :P]
    if s0 is None:
        return conv
    return s0.to(dt).unsqueeze(-1) * (a_pow * a_u) + conv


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
    if L == 0 or nw == 0 or nu == 0:
        return torch.zeros(m, lp1, ny, nu, dtype=dt, device=dev)

    # Impulse response h[s] = R[s+1] - R[s] for s = 0..L-1 (lag 1..L)
    h = (R_mech[:, 1:] - R_mech[:, :-1]).permute(0, 2, 3, 1)  # (m, ny, nw, L)
    k_grid = torch.arange(1, L + 1, dtype=dt, device=dev)  # (L,)
    chan_safe = chan.clamp(0, max(nu - 1, 0))
    is_valid = chan < nu
    is_mv = chan < nmv
    aa_pad = torch.cat((aa, torch.zeros(m, max(nu - nmv, 0), dtype=dt, device=dev)), dim=1)
    slope_pad = torch.cat((dq_du, torch.ones(m, max(nu - nmv, 0), dtype=dt, device=dev)), dim=1)
    aa_w = torch.gather(aa_pad, 1, chan_safe) * is_mv.to(dt)
    sl_w = torch.gather(slope_pad, 1, chan_safe) * wscale * is_valid.to(dt)

    din_c = din.clamp(0, dmax).to(dt)  # (m, nw)
    t_eff = k_grid[None, None, :] - din_c[:, :, None]  # (m, nw, L)
    active = t_eff >= 1.0
    u_step = torch.where(active, 1.0 - aa_w[:, :, None].pow(t_eff.clamp_min(0.0)), torch.zeros_like(t_eff))
    u_step = u_step * sl_w[:, :, None]  # (m, nw, L)

    # Exact causal discrete convolution via rfft: (h * u_step)[t-1] = sum_{s=1..t} h[s] * u_step[t - s + 1]
    nfft = 1 << (2 * L - 1).bit_length()
    y_pos = torch.fft.irfft(
        torch.fft.rfft(h, n=nfft, dim=-1) * torch.fft.rfft(u_step[:, None, :, :], n=nfft, dim=-1),
        n=nfft,
        dim=-1,
    )[..., :L]  # (m, ny, nw, L)
    y_w = torch.cat(
        (torch.zeros(m, 1, ny, nw, dtype=dt, device=dev), y_pos.permute(0, 3, 1, 2)),
        dim=1,
    ) * is_valid[:, None, None, :].to(dt)

    # Branchless scatter-add from mechanistic inputs nw into shell channels nu
    out = torch.zeros(m, lp1, ny, nu, dtype=dt, device=dev)
    out.scatter_add_(3, chan_safe[:, None, None, :].expand(m, lp1, ny, nw), y_w)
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
    per_unit_integrator: bool = False,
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

    # ---- 1. Linear-kernel exact discrete step response (cuFFT/rfft vectorized; skips if 100% mechanistic)
    L = int(horizon)
    V_all = torch.zeros(n, L + 1, ncv, nu, dtype=dt, device=dev)
    all_mech = bool(getattr(batch, "_has_all_mech", False))
    if not all_mech and L > 0 and nu > 0:
        aa_all = torch.cat((c["aa"], torch.zeros(n, ndq, dtype=dt, device=dev)), dim=1)  # (n, nu)
        in_scale = torch.cat((dq_du, c["dact"]), dim=1)  # (n, nu)
        t_steps = torch.arange(L + 1, dtype=dt, device=dev)  # 0..L
        uin = in_scale[:, None, :] * (1.0 - aa_all[:, None, :].pow(t_steps[None, :, None]))
        uin[:, 0, :] = 0.0

        e = phi[:, None, None]  # (n, 1, 1)
        df = (P["dead"] / e).clamp(0.0, float(dmax))
        d0 = df.floor().long()
        d1 = (d0 + 1).clamp_max(dmax)
        frac_d = df - d0.to(dt)

        m0, m1 = torch.exp(P["p1r"] * e), torch.exp(P["p2r"] * e)
        r_lam = torch.stack((m0, m1), dim=-1)
        use_fft = (L >= 4) and (not bool((r_lam > 1.0001).any()))
        if use_fft:
            t_1L = torch.arange(1, L + 1, device=dev, dtype=torch.long)
            ut = uin.transpose(1, 2)[:, None, :, :].expand(n, ncv, nu, L + 1)
            idx0 = (t_1L[None, None, None, :] - d0[:, :, :, None]).clamp_min(0)
            idx1 = (t_1L[None, None, None, :] - d1[:, :, :, None]).clamp_min(0)
            ud_seq = (1.0 - frac_d[:, :, :, None]) * torch.gather(ut, 3, idx0) + frac_d[:, :, :, None] * torch.gather(ut, 3, idx1)

            lr = torch.stack((m0 * torch.cos(P["p1i"] * e), m1 * torch.cos(P["p2i"] * e)), dim=-1)
            li = torch.stack((m0 * torch.sin(P["p1i"] * e), m1 * torch.sin(P["p2i"] * e)), dim=-1)
            cr = torch.stack((P["c0r"], P["c1r"]), dim=-1)
            ci = torch.stack((P["c0i"], P["c1i"]), dim=-1)
            lam_c = torch.complex(lr, li)
            c_c = torch.complex(cr, ci)

            m_grid = torch.arange(L, device=dev, dtype=dt)
            th_lam = torch.stack((P["p1i"] * e, P["p2i"] * e), dim=-1)
            r_pow = r_lam.unsqueeze(-1).pow(m_grid)
            ang = th_lam.unsqueeze(-1) * m_grid
            lam_pow = torch.complex(r_pow * torch.cos(ang), r_pow * torch.sin(ang))

            h_mode = ((c_c * (1.0 - lam_c)).unsqueeze(-1) * lam_pow).real.sum(dim=3)  # (n, ncv, nu, L)
            nfft = 1 << (2 * L - 1).bit_length()
            mode_seq = torch.fft.irfft(
                torch.fft.rfft(ud_seq, n=nfft, dim=-1) * torch.fft.rfft(h_mode, n=nfft, dim=-1),
                n=nfft,
                dim=-1,
            )[..., :L]
            fast_seq = P["K"].unsqueeze(-1) * mode_seq  # (n, ncv, nu, L)

            nlag = c["nlag"]
            if bool((nlag > 0).any()):
                al = torch.exp(-phi[:, None] / P["tlag"]).unsqueeze(-1)  # (n, ncv, 1)
                l1_seq = _rfft_1pole(fast_seq, al)
                if bool((nlag > 1).any()):
                    l2_seq = _rfft_1pole(l1_seq, al)
                    fl_seq = torch.where(nlag[:, :, None, None] == 0, fast_seq, torch.where(nlag[:, :, None, None] == 1, l1_seq, l2_seq))
                else:
                    fl_seq = torch.where(nlag[:, :, None, None] == 0, fast_seq, l1_seq)
            else:
                fl_seq = fast_seq

            ig = c["integ"] > 0
            if bool(ig.any()):
                tint = c["tint"][:, :, None, None]
                lam_ig = c["lam"][:, :, None]
                a_v = 1.0 + lam_ig / c["tint"][:, :, None]
                if per_unit_integrator:
                    # Strictly per-unit integrator path matching `step_responses(batch.select_units([i]))`
                    # bit-for-bit so a peer with nonzero/unstable `lam` never alters another unit (#736).
                    u_has_ig = ig.any(dim=1)
                    u_has_nz_lam = (ig & (c["lam"].abs() > 1e-12)).any(dim=1)
                    u_has_unstab = (ig & ((1.0 + c["lam"] / c["tint"]) > 1.0001)).any(dim=1)
                    u_pure = u_has_ig & (~u_has_nz_lam)
                    u_damp = u_has_ig & u_has_nz_lam & (~u_has_unstab)
                    u_unstab = u_has_ig & u_has_unstab
                    v_int = torch.zeros_like(fl_seq)
                    if bool(u_pure.any()):
                        v_pure = fl_seq.cumsum(dim=-1) / tint
                        v_int = torch.where(u_pure[:, None, None, None], v_pure, v_int)
                    if bool(u_damp.any()):
                        a_v_safe = torch.where(u_damp[:, None, None], a_v, torch.zeros_like(a_v))
                        a_v_pow = a_v_safe.unsqueeze(-1).pow(m_grid)
                        v_damp = torch.fft.irfft(
                            torch.fft.rfft(fl_seq / tint, n=nfft, dim=-1) * torch.fft.rfft(a_v_pow, n=nfft, dim=-1),
                            n=nfft,
                            dim=-1,
                        )[..., :L]
                        v_int = torch.where(u_damp[:, None, None, None], v_damp, v_int)
                    if bool(u_unstab.any()):
                        v_cur = torch.zeros(n, ncv, nu, dtype=dt, device=dev)
                        v_list = []
                        inv_tint = 1.0 / c["tint"][:, :, None]
                        for step_j in range(L):
                            v_cur = v_cur + (fl_seq[..., step_j] + lam_ig * v_cur) * inv_tint
                            v_list.append(v_cur)
                        v_unstab = torch.stack(v_list, dim=-1)
                        v_int = torch.where(u_unstab[:, None, None, None], v_unstab, v_int)
                elif not bool((c["lam"][ig].abs() > 1e-12).any()):
                    v_int = fl_seq.cumsum(dim=-1) / tint
                elif not bool((a_v[ig[:, :, None]] > 1.0001).any()):
                    a_v_pow = a_v.unsqueeze(-1).pow(m_grid)
                    v_int = torch.fft.irfft(
                        torch.fft.rfft(fl_seq / tint, n=nfft, dim=-1) * torch.fft.rfft(a_v_pow, n=nfft, dim=-1),
                        n=nfft,
                        dim=-1,
                    )[..., :L]
                else:
                    v_cur = torch.zeros(n, ncv, nu, dtype=dt, device=dev)
                    v_list = []
                    inv_tint = 1.0 / c["tint"][:, :, None]
                    for step_j in range(L):
                        v_cur = v_cur + (fl_seq[..., step_j] + lam_ig * v_cur) * inv_tint
                        v_list.append(v_cur)
                    v_int = torch.stack(v_list, dim=-1)
                v_seq = torch.where(ig[:, :, None, None], v_int, fl_seq)
            else:
                v_seq = fl_seq
            V_all[:, 1:] = v_seq.permute(0, 3, 1, 2)
        else:
            lr = torch.stack((m0 * torch.cos(P["p1i"] * e), m1 * torch.cos(P["p2i"] * e)), dim=-1)
            li = torch.stack((m0 * torch.sin(P["p1i"] * e), m1 * torch.sin(P["p2i"] * e)), dim=-1)
            cr = torch.stack((P["c0r"], P["c1r"]), dim=-1)
            ci = torch.stack((P["c0i"], P["c1i"]), dim=-1)
            al = torch.exp(-phi[:, None] / P["tlag"])[:, :, None]
            nlag = c["nlag"][:, :, None]
            ig = (c["integ"] > 0)[:, :, None]
            tint = c["tint"][:, :, None]
            lam = c["lam"][:, :, None]

            sr = torch.zeros(n, ncv, nu, 2, dtype=dt, device=dev)
            si = torch.zeros_like(sr)
            l1 = torch.zeros(n, ncv, nu, dtype=dt, device=dev)
            l2 = torch.zeros_like(l1)
            v_resp = torch.zeros(n, ncv, nu, dtype=dt, device=dev)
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
        on_dev_mech = dev.type != "cpu"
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
            chan_c = g.chan.clamp_max(max(nu - 1, 0))
            valid_ch = (g.chan < nu).to(dt)
            if state is not None:
                x_op = state.mx[gi, : m.nx]
                w_op = g.wbase + (g.wscale * valid_ch) * state.buf[gi[:, None], din_eff, chan_c]
            else:
                x_op = batch.start["mx"][gi, : m.nx] if "mx" in batch.start else g.x0
                w0_shell = torch.cat((batch.start["ue"][gi], P["dlev"][gi]), dim=1) if ndq > 0 else batch.start["ue"][gi]
                w_op = g.wbase + (g.wscale * valid_ch) * w0_shell[ar[:, None], chan_c]

            R_mech = m.responses(x_op, w_op, p_op, L, on_device=on_dev_mech).to(device=dev, dtype=dt)  # (m, L+1, ny, nw)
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
            # Vectorized scatter into V_all[gi] on valid orow (< ncv) where mrow is True
            orow = g.orow
            orow_c = orow.clamp_max(max(ncv - 1, 0))
            use_m = (orow < ncv) & mrow[gi[:, None], orow_c]
            b_sel, y_sel = use_m.nonzero(as_tuple=True)
            if b_sel.numel() > 0:
                V_all[gi[b_sel], :, orow[b_sel, y_sel], :] = V_mech_v[b_sel, :, y_sel, :]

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

    # Vectorized DV step response gather into CV-indexed DV matrix Sd_pub (n, L+1, ncv, ncv)
    if nd > 0 and not batch.blind and "dvsel" in c:
        dvr_mask = (c["dvr"] > 0) & (c["rowm"] > 0)
        dvsel = c["dvsel"].clamp(0, nd - 1)
        Sd_g = torch.gather(Sd, 3, dvsel[:, None, None, :].expand(n, L + 1, ncv, ncv))
        Sd_pub_can = Sd_g * (scale0[:, None, None, :] / scale0[:, None, :, None]) * dvr_mask[:, None, None, :].to(dt)
    else:
        Sd_pub_can = torch.zeros(n, L + 1, ncv, ncv, dtype=dt, device=dev)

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

    Supports deterministic primary iteration budgets (`steady_iters`, `qp_iters`), strictly per-row
    retry escalation (`steady_retry_iters`, `qp_retry_iters`), and explicit unconverged action
    handling (`on_unconverged`: `'approx'`, `'hold'`, or `'raise'`) with full per-layer KKT and
    primal-feasibility diagnostics.
    """

    def __init__(
        self,
        S: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        horizon_vec: Optional[torch.Tensor] = None,
        move_times: Optional[Sequence[int]] = None,
        move_suppression: Union[float, torch.Tensor] = 1.0,
        lam_rel: float = 0.02,
        zone_weight: float = ZONE_WEIGHT_FACTOR,
        zone_backoff: float = 0.2,
        huber_delta: float = HUBER,
        use_steady_layer: bool = True,
        qp_iters: int = 8,
        steady_iters: int = 6,
        qp_retry_iters: int = 16,
        steady_retry_iters: int = 18,
        on_unconverged: Literal["approx", "hold", "raise"] = "approx",
        rate_constraint_mode: Literal["box_approx", "slew_exact"] = "box_approx",
        block_execution: Literal["zoh", "ramp"] = "zoh",
        integ: Optional[torch.Tensor] = None,
        zone_weight_ratio: Optional[torch.Tensor] = None,
        fast_cuda_f32: bool = False,
    ) -> None:
        """Build solver for step-response tensor `S (B, L+1, ncv, nmv)`."""
        self.B, lp1, self.ncv, self.nmv = S.shape
        self.device = S.device
        self.dtype = S.dtype
        self.P = min(int(horizon) if horizon is not None else lp1 - 1, lp1 - 1)
        if self.P < 1:
            raise ValueError(f"DMCSolver requires horizon >= 1, got {self.P}")
        if int(steady_iters) < 0 or int(qp_iters) < 0:
            raise ValueError(f"DMCSolver primary budgets must be >= 0, got steady_iters={steady_iters}, qp_iters={qp_iters}")
        if int(steady_retry_iters) < 0 or int(qp_retry_iters) < 0:
            raise ValueError(
                f"DMCSolver retry budgets must be >= 0, got steady_retry_iters={steady_retry_iters}, qp_retry_iters={qp_retry_iters}"
            )
        if on_unconverged not in ("approx", "hold", "raise"):
            raise ValueError(f"Invalid on_unconverged policy {on_unconverged!r}; expected 'approx', 'hold', or 'raise'")
        if rate_constraint_mode not in ("box_approx", "slew_exact"):
            raise ValueError(
                f"Invalid rate_constraint_mode {rate_constraint_mode!r}; expected 'box_approx' or 'slew_exact'"
            )
        if block_execution not in ("zoh", "ramp"):
            raise ValueError(f"Invalid block_execution {block_execution!r}; expected 'zoh' or 'ramp'")
        self.MT = _select_move_times(self.P, move_times)
        self.M = len(self.MT)
        self.ZL, self.ZDT = _select_zone_lags(self.P)
        if isinstance(move_suppression, torch.Tensor):
            ms_t = move_suppression.to(device=self.device, dtype=torch.float64).reshape(-1)
            if int(ms_t.numel()) != self.B:
                raise ValueError(f"move_suppression tensor length {int(ms_t.numel())} != batch size {self.B}")
            self._ms_vec: Optional[torch.Tensor] = ms_t[:, None]
            self.move_suppression = float(ms_t.max().item()) if self.B > 0 else 1.0
        else:
            self._ms_vec = None
            self.move_suppression = float(move_suppression)

        self._horizon_vec: Optional[torch.Tensor] = None
        self._has_var_horizon: bool = False
        self._P_vec: Optional[torch.Tensor] = None
        self._p_mask: Optional[torch.Tensor] = None
        self._zl_idx_b: Optional[torch.Tensor] = None
        self._zdt_sqrt_b: Optional[torch.Tensor] = None
        self._zl_valid_b: Optional[torch.Tensor] = None
        self._zl_p_groups: Optional[list[tuple[tuple[int, ...], torch.Tensor]]] = None
        self._nz: int = len(self.ZL)
        if horizon_vec is not None:
            hv = horizon_vec.to(device=self.device, dtype=torch.long).reshape(-1)
            if int(hv.numel()) != self.B:
                raise ValueError(f"horizon_vec length {int(hv.numel())} != batch size {self.B}")
            hv_list = hv.detach().cpu().tolist()
            if hv_list:
                if min(hv_list) < 1 or max(hv_list) > self.P:
                    raise ValueError(f"horizon_vec entries must lie in [1, {self.P}], got [{min(hv_list)}, {max(hv_list)}]")
                for p_u in set(hv_list):
                    if _select_move_times(p_u, move_times) != self.MT:
                        raise ValueError(
                            f"horizon_vec entry {p_u} produces move grid {_select_move_times(p_u, move_times)} != {self.MT}"
                        )
            self._horizon_vec = hv
            self._has_var_horizon = any(p_u != self.P for p_u in hv_list)
            if self._has_var_horizon:
                self._P_vec = hv.to(dtype=torch.float64)[:, None]
                self._p_mask = (
                    torch.arange(self.P, device=self.device, dtype=torch.long)[None, :] < hv[:, None]
                ).to(dtype=torch.float64)
                p_to_rows: dict[int, list[int]] = {}
                for b_i, p_u in enumerate(hv_list):
                    p_to_rows.setdefault(int(p_u), []).append(b_i)
                zl_info = {p_u: _select_zone_lags(p_u) for p_u in p_to_rows}
                nz_max = max(len(v[0]) for v in zl_info.values())
                self._nz = nz_max
                zl_idx_b = torch.zeros((self.B, nz_max), dtype=torch.long, device=self.device)
                zdt_sqrt_b = torch.zeros((self.B, nz_max), dtype=torch.float64, device=self.device)
                zl_valid_b = torch.zeros((self.B, nz_max), dtype=torch.bool, device=self.device)
                zl_groups: list[tuple[tuple[int, ...], torch.Tensor]] = []
                for p_u, rows_u in p_to_rows.items():
                    zl_u, zdt_u = zl_info[p_u]
                    rows_t = torch.tensor(rows_u, dtype=torch.long, device=self.device)
                    nz_u = len(zl_u)
                    zl_idx_b[rows_t, :nz_u] = torch.tensor([t - 1 for t in zl_u], dtype=torch.long, device=self.device)
                    zdt_sqrt_b[rows_t, :nz_u] = torch.tensor(zdt_u, dtype=torch.float64, device=self.device).sqrt()
                    zl_valid_b[rows_t, :nz_u] = True
                    zl_groups.append((zl_u, rows_t))
                self._zl_idx_b = zl_idx_b
                self._zdt_sqrt_b = zdt_sqrt_b
                self._zl_valid_b = zl_valid_b
                self._zl_p_groups = zl_groups
        self.lam_rel = float(lam_rel)
        self.zone_weight = float(zone_weight)
        self.zone_backoff = float(zone_backoff)
        self.huber_delta = float(huber_delta)
        self.use_steady_layer = bool(use_steady_layer)
        self.qp_iters = int(qp_iters)
        self.steady_iters = int(steady_iters)
        self.qp_retry_iters = int(qp_retry_iters)
        self.steady_retry_iters = int(steady_retry_iters)
        self.on_unconverged: Literal["approx", "hold", "raise"] = on_unconverged
        self.rate_constraint_mode: Literal["box_approx", "slew_exact"] = rate_constraint_mode
        self.block_execution: Literal["zoh", "ramp"] = block_execution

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
        self._use_cuda_f32_gemm = (self.device.type == "cuda") and (
            self.dtype == torch.float32 or bool(fast_cuda_f32)
        )
        self._A_X_f32 = self._A_X.float() if self._use_cuda_f32_gemm else None
        self._Az_X_f32 = self._Az_X.float() if self._use_cuda_f32_gemm else None
        # Block lower-triangular D^{-1} for exact H_dU = D^{-T} H_X D^{-1} diagonal extraction
        D_inv_blk = torch.tril(torch.ones(self.M, self.M, dtype=torch.float64, device=self.device))
        self._D_inv = torch.kron(D_inv_blk, torch.eye(self.nmv, dtype=torch.float64, device=self.device))
        self._D_f32 = self._D.float() if self._use_cuda_f32_gemm else None
        self._D_inv_f32 = self._D_inv.float() if self._use_cuda_f32_gemm else None
        self._mt_gaps = torch.tensor(
            [self.MT[0] + 1] + [self.MT[m_i] - self.MT[m_i - 1] for m_i in range(1, self.M)],
            dtype=torch.float64,
            device=self.device,
        )
        # Steady-state gains: self-regulating -> S[:, p_i]; integrating -> terminal rate (S[:, p_i] - S[:, p_i - 1])
        self._G_ss = self._compute_g_ss(self.S, self.integ)
        self.last_steady_converged: Optional[torch.Tensor] = None
        self.last_steady_primary_converged: Optional[torch.Tensor] = None
        self.last_steady_retried: Optional[torch.Tensor] = None
        self.last_steady_iters: Optional[torch.Tensor] = None
        self.last_steady_kkt_residual: Optional[torch.Tensor] = None
        self.last_qp_converged: Optional[torch.Tensor] = None
        self.last_qp_primary_converged: Optional[torch.Tensor] = None
        self.last_qp_retried: Optional[torch.Tensor] = None
        self.last_qp_iters: Optional[torch.Tensor] = None
        self.last_qp_kkt_residual: Optional[torch.Tensor] = None
        self.last_feasible: Optional[torch.Tensor] = None
        self.last_action_source: Optional[torch.Tensor] = None  # 0=exact_kkt, 1=approx_budget, 2=hold_fallback
        self.last_inter_knot_slew_violated: Optional[torch.Tensor] = None
        self.last_post_clamped_knots: Optional[torch.Tensor] = None
        self.last_plan_timing_executable: Optional[torch.Tensor] = None

    def slice_rows(self, row_idx: torch.Tensor) -> "DMCSolver":
        """Zero-recompute row-sliced view sharing all precomputed dynamic matrices for partial-batch solves."""
        idx = row_idx.to(device=self.device, dtype=torch.long).reshape(-1)
        sub = object.__new__(DMCSolver)
        sub.B = int(idx.numel())
        sub.device = self.device
        sub.dtype = self.dtype
        sub.P = self.P
        sub.ncv = self.ncv
        sub.nmv = self.nmv
        sub.MT = self.MT
        sub.M = self.M
        sub.ZL = self.ZL
        sub.ZDT = self.ZDT
        sub.move_suppression = self.move_suppression
        sub._ms_vec = self._ms_vec[idx] if self._ms_vec is not None else None
        sub._horizon_vec = self._horizon_vec[idx] if self._horizon_vec is not None else None
        sub._has_var_horizon = self._has_var_horizon
        sub._P_vec = self._P_vec[idx] if self._P_vec is not None else None
        sub._p_mask = self._p_mask[idx] if self._p_mask is not None else None
        sub._zl_idx_b = self._zl_idx_b[idx] if self._zl_idx_b is not None else None
        sub._zdt_sqrt_b = self._zdt_sqrt_b[idx] if self._zdt_sqrt_b is not None else None
        sub._zl_valid_b = self._zl_valid_b[idx] if self._zl_valid_b is not None else None
        sub._zl_p_groups = None
        sub._nz = self._nz
        sub.lam_rel = self.lam_rel
        sub.zone_weight = self.zone_weight
        sub.zone_backoff = self.zone_backoff
        sub.huber_delta = self.huber_delta
        sub.use_steady_layer = self.use_steady_layer
        sub.qp_iters = self.qp_iters
        sub.steady_iters = self.steady_iters
        sub.qp_retry_iters = self.qp_retry_iters
        sub.steady_retry_iters = self.steady_retry_iters
        sub.on_unconverged = self.on_unconverged
        sub.rate_constraint_mode = self.rate_constraint_mode
        sub.block_execution = self.block_execution
        sub.S = self.S[idx]
        sub.integ = self.integ[idx]
        sub.zone_weight_ratio = self.zone_weight_ratio[idx]
        sub._D = self._D
        sub._MT_t = self._MT_t
        sub._ZDT_sqrt = self._ZDT_sqrt
        sub._A_X = self._A_X[idx]
        sub._Az_X = self._Az_X[idx]
        sub._use_cuda_f32_gemm = self._use_cuda_f32_gemm
        sub._A_X_f32 = self._A_X_f32[idx] if self._A_X_f32 is not None else None
        sub._Az_X_f32 = self._Az_X_f32[idx] if self._Az_X_f32 is not None else None
        sub._D_inv = self._D_inv
        sub._D_f32 = self._D_f32
        sub._D_inv_f32 = self._D_inv_f32
        sub._mt_gaps = self._mt_gaps
        sub._G_ss = self._G_ss[idx]
        sub.last_steady_converged = None
        sub.last_steady_primary_converged = None
        sub.last_steady_retried = None
        sub.last_steady_iters = None
        sub.last_steady_kkt_residual = None
        sub.last_qp_converged = None
        sub.last_qp_primary_converged = None
        sub.last_qp_retried = None
        sub.last_qp_iters = None
        sub.last_qp_kkt_residual = None
        sub.last_feasible = None
        sub.last_action_source = None
        sub.last_inter_knot_slew_violated = None
        sub.last_post_clamped_knots = None
        sub.last_plan_timing_executable = None
        return sub

    def _compute_g_ss(self, S: torch.Tensor, integ: torch.Tensor) -> torch.Tensor:
        if self._has_var_horizon and self._horizon_vec is not None:
            ar_b = torch.arange(self.B, device=self.device, dtype=torch.long)
            p_end = self._horizon_vec
            p_prev = (p_end - 1).clamp_min(0)
            s_end = S[ar_b, p_end]
            s_prev = S[ar_b, p_prev]
            tail_rate = s_end - s_prev
            return torch.where(integ[:, :, None], tail_rate, s_end).double()
        tail_rate = S[:, -1] - S[:, -2]
        return torch.where(integ[:, :, None], tail_rate, S[:, -1]).double()

    def _build_dynamic_matrices(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, ncv, nmv = S.shape
        P, M = self.P, self.M
        nz = self._nz
        s64 = S[:, 1 : P + 1].double()  # (B, P, ncv, nmv), lag 1..P
        # A_dU: (B, P, ncv, M, nmv) matching declared `block_execution` timing ('zoh' vs 'ramp')
        A_dU = torch.zeros(B, P, ncv, M, nmv, dtype=torch.float64, device=self.device)
        Az_dU = torch.zeros(B, nz, ncv, M, nmv, dtype=torch.float64, device=self.device)
        if self.block_execution == "zoh":
            for j, tj in enumerate(self.MT):
                A_dU[:, tj:, :, j, :] = s64[:, : P - tj]
            if self._has_var_horizon and self._zl_p_groups is not None:
                for zl_u, rows_t in self._zl_p_groups:
                    s_sub = s64.index_select(0, rows_t)
                    for i, tz in enumerate(zl_u):
                        for j, tj in enumerate(self.MT):
                            if tj < tz:
                                Az_dU[rows_t, i, :, j, :] = s_sub[:, tz - tj - 1]
            else:
                for i, tz in enumerate(self.ZL):
                    for j, tj in enumerate(self.MT):
                        if tj < tz:
                            Az_dU[:, i, :, j, :] = s64[:, tz - tj - 1]
        else:
            # Piecewise-linear constant-rate blocking: dU_j distributed uniformly across steps (t_{j-1}, t_j]
            for j, tj in enumerate(self.MT):
                s_start = 0 if j == 0 else (self.MT[j - 1] + 1)
                gap = float(tj - s_start + 1)
                for s_step in range(s_start, tj + 1):
                    A_dU[:, s_step:, :, j, :] += s64[:, : P - s_step] / gap
            if self._has_var_horizon and self._zl_p_groups is not None:
                for zl_u, rows_t in self._zl_p_groups:
                    s_sub = s64.index_select(0, rows_t)
                    for i, tz in enumerate(zl_u):
                        for j, tj in enumerate(self.MT):
                            s_start = 0 if j == 0 else (self.MT[j - 1] + 1)
                            gap = float(tj - s_start + 1)
                            for s_step in range(s_start, min(tj + 1, tz)):
                                Az_dU[rows_t, i, :, j, :] += s_sub[:, tz - s_step - 1] / gap
            else:
                for i, tz in enumerate(self.ZL):
                    for j, tj in enumerate(self.MT):
                        s_start = 0 if j == 0 else (self.MT[j - 1] + 1)
                        gap = float(tj - s_start + 1)
                        for s_step in range(s_start, min(tj + 1, tz)):
                            Az_dU[:, i, :, j, :] += s64[:, tz - s_step - 1] / gap
        A_X = (A_dU.reshape(B, P * ncv, M * nmv) @ self._D).reshape(B, P, ncv, M * nmv)
        if self._p_mask is not None:
            A_X = A_X * self._p_mask[:, :, None, None]
        Az_X = (Az_dU.reshape(B, nz * ncv, M * nmv) @ self._D).reshape(B, nz, ncv, M * nmv)
        return A_X, Az_X

    @torch.no_grad()
    def expand_plan(self, X_knots: torch.Tensor, horizon: int) -> torch.Tensor:
        """Expand knot cumulative positions `X_knots (B, M, nmv)` to step-by-step `(B, horizon, nmv)`
        matching `self.block_execution` ('zoh' piecewise-constant hold vs 'ramp' constant-rate blocking)."""
        H_out = int(horizon)
        B, M, nmv = X_knots.shape
        if M != self.M:
            raise ValueError(f"Expected {self.M} move knots, got {M}")
        dev, dt = X_knots.device, X_knots.dtype
        if self.block_execution == "zoh":
            mt = torch.tensor(self.MT, device=dev, dtype=torch.long)
            t_arr = torch.arange(H_out, device=dev, dtype=torch.long)
            j_idx = (torch.searchsorted(mt, t_arr, right=True) - 1).clamp_min(0)
            out = X_knots[:, j_idx, :]
            if self.MT[0] > 0:
                out = torch.where((t_arr < self.MT[0])[None, :, None], torch.zeros_like(out), out)
            return out.contiguous()
        out = torch.empty((B, H_out, nmv), device=dev, dtype=dt)
        x_prev = torch.zeros((B, nmv), device=dev, dtype=dt)
        t_filled = 0
        for j, tj in enumerate(self.MT):
            s_start = 0 if j == 0 else (self.MT[j - 1] + 1)
            gap = float(tj - s_start + 1)
            xj = X_knots[:, j, :]
            dx = xj - x_prev
            hi_t = min(tj + 1, H_out)
            for t_step in range(s_start, hi_t):
                alpha = float(t_step - s_start + 1) / gap
                out[:, t_step, :] = x_prev + alpha * dx
            t_filled = max(t_filled, hi_t)
            x_prev = xj
            if t_filled >= H_out:
                break
        if t_filled < H_out:
            out[:, t_filled:, :] = x_prev[:, None, :]
        return out.contiguous()

    def update_model(
        self,
        S: torch.Tensor,
        *,
        integ: Optional[torch.Tensor] = None,
        zone_weight_ratio: Optional[torch.Tensor] = None,
        fast_cuda_f32: bool = False,
    ) -> None:
        """Refresh internal dynamic matrices when step response `S` changes (used by `AdaptiveMPC`)."""
        self.S = S[:, : self.P + 1].detach().clone().to(self.device, self.dtype)
        if integ is not None:
            self.integ = integ.to(self.device, torch.bool).detach().clone()
        if zone_weight_ratio is not None:
            self.zone_weight_ratio = zone_weight_ratio.to(self.device, self.dtype).detach().clone()
        self._A_X, self._Az_X = self._build_dynamic_matrices(self.S)
        if self._use_cuda_f32_gemm:
            self._A_X_f32 = self._A_X.float()
            self._Az_X_f32 = self._Az_X.float()
        self._G_ss = self._compute_g_ss(self.S, self.integ)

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
        if self._has_var_horizon and self._horizon_vec is not None:
            ar_b = torch.arange(B, device=self.device, dtype=torch.long)
            idx_end = (self._horizon_vec - 1).clamp(0, max(0, y_free.shape[1] - 1))
            idx_prev = (self._horizon_vec - 2).clamp(0, max(0, y_free.shape[1] - 1))
            yf_end = y_free[ar_b, idx_end].double()
            yf_prev = y_free[ar_b, idx_prev].double()
            has_prev = (self._horizon_vec >= 2)[:, None] & (y_free.shape[1] >= 2)
            yf_rate = torch.where(has_prev, yf_end - yf_prev, torch.zeros_like(yf_end))
            y_ss_free = torch.where(self.integ, yf_rate, yf_end)
        else:
            y_ss_free = torch.where(
                self.integ,
                (y_free[:, -1] - y_free[:, -2]).double() if y_free.shape[1] >= 2 else torch.zeros(B, ncv, dtype=torch.float64, device=self.device),
                y_free[:, -1].double(),
            )
        # Desired steady-state value: 0 rate for integrating CVs, y_target for self-regulating
        y_ss_want = torch.where(self.integ, torch.zeros_like(y_ss_free), y_target.double())

        trk = (cv_is_tracked > 0.5) & (cv_mask > 0.5)
        zon = (cv_is_zone > 0.5) & (cv_mask > 0.5)
        zwr = self.zone_weight_ratio.double().clamp_min(1e-6)
        w_trk = torch.sqrt(cv_priority.double().clamp_min(0.0)) * trk.double()
        # High priority on balancing integrating CV rates (both tracked and zone inventories so
        # supply/MV saturation automatically sheds tracked targets instead of tripping levels).
        w_trk = torch.where(self.integ & trk, w_trk * 50.0, w_trk)
        w_trk = torch.where(self.integ & zon, math.sqrt(self.zone_weight) * zwr * 50.0, w_trk)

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
            | (((y_ss < zlo_b - 1e-7) | (y_ss > zhi_b + 1e-7)) & zon & (~self.integ)).any(-1)
        )
        if not bool(need.any()):
            self.last_steady_converged = torch.ones(B, dtype=torch.bool, device=self.device)
            self.last_steady_primary_converged = torch.ones(B, dtype=torch.bool, device=self.device)
            self.last_steady_retried = torch.zeros(B, dtype=torch.bool, device=self.device)
            self.last_steady_iters = torch.zeros(B, dtype=torch.long, device=self.device)
            self.last_steady_kkt_residual = torch.zeros(B, dtype=torch.float64, device=self.device)
            return y_target, zlo_b.to(self.dtype), zhi_b.to(self.dtype)

        # Solve only units requiring constrained steady-state targets, freezing each unit
        # independently once it satisfies per-unit box-constrained KKT optimality, with
        # monotone 1D safeguarded Newton-bisection globalization to prevent active-set cycling.
        idx_n = need.nonzero().flatten()
        n_need = int(idx_n.numel())
        H0n, g0n, Gn = H0[idx_n], g0[idx_n], G[idx_n]
        yfn = y_ss_free[idx_n]
        zon_n = (zon & (~self.integ))[idx_n]
        wzn = w_zon[idx_n]
        zlon, zhin = zlo_b[idx_n], zhi_b[idx_n]
        lon, hin, mn64 = lo[idx_n], hi[idx_n], m64[idx_n]
        xn = x[idx_n]

        fixed = torch.zeros_like(xn, dtype=torch.bool)
        xc_cur = torch.minimum(torch.maximum(xn, lon), hin)
        movable = (mn64 > 0.5) & ((hin - lon) > 1e-12)
        done = torch.zeros(n_need, dtype=torch.bool, device=self.device)
        primary_done = torch.zeros(n_need, dtype=torch.bool, device=self.device)
        retried_n = torch.zeros(n_need, dtype=torch.bool, device=self.device)
        iters_used_n = torch.zeros(n_need, dtype=torch.long, device=self.device)
        kkt_res_n = torch.zeros(n_need, dtype=torch.float64, device=self.device)
        damped_prev = torch.zeros(n_need, dtype=torch.bool, device=self.device)
        active = torch.arange(n_need, device=self.device)

        def _steady_obj_grad(
            idx_a: torch.Tensor, xc_a: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            y_a = yfn[idx_a] + (Gn[idx_a] @ xc_a.unsqueeze(-1)).squeeze(-1)
            v_lo = (zlon[idx_a] - y_a).clamp_min(0.0)
            v_hi = (y_a - zhin[idx_a]).clamp_min(0.0)
            z_viol = torch.where(zon_n[idx_a], v_lo + v_hi, torch.zeros_like(y_a))
            za = (((y_a < zlon[idx_a]) | (y_a > zhin[idx_a])) & zon_n[idx_a]).double()
            zl = torch.where(y_a < zlon[idx_a], zlon[idx_a], zhin[idx_a])
            Jz_a = (wzn[idx_a] * za)[:, :, None] * Gn[idx_a]
            H0_a, g0_a = H0n[idx_a], g0n[idx_a]
            Hc_a = H0_a + Jz_a.transpose(1, 2) @ Jz_a
            gc_a = g0_a + (Jz_a.transpose(1, 2) @ (wzn[idx_a] * za * (zl - yfn[idx_a])).unsqueeze(-1)).squeeze(-1)
            H0x = (H0_a @ xc_a.unsqueeze(-1)).squeeze(-1)
            obj_a = 0.5 * (xc_a * H0x).sum(-1) - (g0_a * xc_a).sum(-1) + 0.5 * ((wzn[idx_a] * z_viol) ** 2).sum(-1)
            grad_a = (Hc_a @ xc_a.unsqueeze(-1)).squeeze(-1) - gc_a
            h_diag_a = Hc_a.diagonal(dim1=-2, dim2=-1).abs()
            tol_a = 1e-9 * (
                gc_a.abs().amax(-1, keepdim=True) + (h_diag_a * xc_a.abs()).amax(-1, keepdim=True) + 1.0
            )
            mov_a = movable[idx_a]
            can_inc = mov_a & (xc_a < hin[idx_a] - 1e-9)
            can_dec = mov_a & (xc_a > lon[idx_a] + 1e-9)
            pg_viol = torch.maximum(
                torch.where(can_inc, (-grad_a).clamp_min(0.0), torch.zeros_like(grad_a)),
                torch.where(can_dec, grad_a.clamp_min(0.0), torch.zeros_like(grad_a)),
            )
            kkt_res_a = pg_viol.amax(-1)
            return obj_a, Hc_a, gc_a, grad_a, tol_a, kkt_res_a, kkt_res_a <= tol_a.squeeze(-1)

        def _steady_linesearch(
            idx_ls: torch.Tensor,
            x0_ls: torch.Tensor,
            obj0_ls: torch.Tensor,
            g0_ls: torch.Tensor,
            H0_ls: torch.Tensor,
            d_clamped: torch.Tensor,
            d_raw: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Monotone 1D globalization: combine exact first-blocking-bound step along the
            # unclamped Newton ray (prevents geometric-halving Zeno stalls on ill-conditioned
            # faces), projected-arc backtracking (prevents near-bound coordinates from collapsing
            # the step), and safeguarded 1D Newton-bisection (breaks piecewise-quadratic 2-cycles),
            # with preconditioned projected gradient fallback whenever neither direction descends.
            lo_ls, hi_ls = lon[idx_ls], hin[idx_ls]
            best_x = x0_ls.clone()
            best_obj = obj0_ls.clone()

            # 0. Exact feasible step to the first blocking box bound along the unclamped Newton ray
            step_hi = torch.where(
                d_raw > 1e-15,
                (hi_ls - x0_ls).clamp_min(0.0) / d_raw.clamp_min(1e-15),
                torch.ones_like(d_raw),
            )
            step_lo = torch.where(
                d_raw < -1e-15,
                (lo_ls - x0_ls).clamp_max(0.0) / d_raw.clamp_max(-1e-15),
                torch.ones_like(d_raw),
            )
            alpha_box = torch.minimum(step_hi, step_lo).amin(-1).clamp(0.0, 1.0)
            d_box = alpha_box[:, None] * d_raw
            x_box = torch.minimum(torch.maximum(x0_ls + d_box, lo_ls), hi_ls)
            obj_box = _steady_obj_grad(idx_ls, x_box)[0]
            imp_box = (alpha_box > 1e-12) & (obj_box < best_obj)
            best_x = torch.where(imp_box[:, None], x_box, best_x)
            best_obj = torch.where(imp_box, obj_box, best_obj)

            # 1. Projected-arc geometric backtracking along unclamped Newton ray d_raw
            a_arc = 0.5
            for _ in range(10):
                xa = torch.minimum(torch.maximum(x0_ls + a_arc * d_raw, lo_ls), hi_ls)
                obja = _steady_obj_grad(idx_ls, xa)[0]
                imp = obja < best_obj
                best_x = torch.where(imp[:, None], xa, best_x)
                best_obj = torch.where(imp, obja, best_obj)
                a_arc *= 0.5

            # 2. Exact 1D safeguarded Newton-bisection along the feasible Newton ray (when non-degenerate)
            #    or clamped straight chord d_clamped
            g_norm = g0_ls.norm(dim=-1)
            slope_box = (g0_ls * d_box).sum(-1)
            use_box = (alpha_box > 1e-9) & (slope_box < -1e-12 * (g_norm * d_box.norm(dim=-1) + 1e-15))
            d_ls = torch.where(use_box[:, None], d_box, d_clamped)
            slope0 = (g0_ls * d_ls).sum(-1)
            d_norm = d_ls.norm(dim=-1)
            bad_dir = slope0 >= -1e-12 * (g_norm * d_norm + 1e-15)
            if bool(bad_dir.any()):
                hd = H0_ls.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
                d_pg = torch.minimum(torch.maximum(x0_ls - g0_ls / hd, lo_ls), hi_ls) - x0_ls
                d_ls = torch.where(bad_dir[:, None], d_pg, d_ls)
                slope0 = (g0_ls * d_ls).sum(-1)

            x1 = torch.minimum(torch.maximum(x0_ls + d_ls, lo_ls), hi_ls)
            obj1, _, _, g1, _, _, _ = _steady_obj_grad(idx_ls, x1)
            slope1 = (g1 * d_ls).sum(-1)
            better1 = obj1 < best_obj
            best_x = torch.where(better1[:, None], x1, best_x)
            best_obj = torch.where(better1, obj1, best_obj)

            ls_done = (slope0 >= 0.0) | ((slope1 <= 0.0) & (obj1 < obj0_ls))
            a_br = torch.zeros_like(obj0_ls)
            b_br = torch.ones_like(obj0_ls)
            alpha = torch.full_like(obj0_ls, 0.5)
            tol_ls = 1e-10 * (slope0.abs() + 1.0)

            for _ in range(12):
                if bool(ls_done.all()):
                    break
                xa = torch.minimum(torch.maximum(x0_ls + alpha[:, None] * d_ls, lo_ls), hi_ls)
                obja, Ha, _, ga, _, _, _ = _steady_obj_grad(idx_ls, xa)
                slopea = (ga * d_ls).sum(-1)
                curv = (d_ls * (Ha @ d_ls.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(1e-15)
                imp = (~ls_done) & (obja < best_obj)
                best_x = torch.where(imp[:, None], xa, best_x)
                best_obj = torch.where(imp, obja, best_obj)

                a_br = torch.where((~ls_done) & (slopea < 0.0), alpha, a_br)
                b_br = torch.where((~ls_done) & (slopea >= 0.0), alpha, b_br)
                ls_done = ls_done | (slopea.abs() <= tol_ls) | ((b_br - a_br) <= 1e-12)

                a_newt = alpha - slopea / curv
                margin = 0.05 * (b_br - a_br)
                in_br = (a_newt > a_br + margin) & (a_newt < b_br - margin)
                alpha_next = torch.where(in_br, a_newt, 0.5 * (a_br + b_br))
                alpha = torch.where(ls_done, alpha, alpha_next)

            _, _, _, g_best, tol_best, _, _ = _steady_obj_grad(idx_ls, best_x)
            mov_ls = movable[idx_ls]
            # Include newly hit blocking walls where d_raw pushes outward and gradient is ~0 along the wall
            fix_best = mov_ls & (
                ((best_x >= hi_ls - 1e-9) & ((g_best < -tol_best) | ((g_best <= tol_best) & (d_raw > 1e-12))))
                | ((best_x <= lo_ls + 1e-9) & ((g_best > tol_best) | ((g_best >= -tol_best) & (d_raw < -1e-12))))
            )
            return best_x, fix_best

        total_steady_iters = self.steady_iters + self.steady_retry_iters
        primary_snap_taken = False
        for it in range(total_steady_iters):
            if active.numel() == 0:
                break
            obj_a, Hc_a, gc_a, grad_a, tol_a, kkt_res_a, kkt_ok_a = _steady_obj_grad(active, xc_cur[active])
            kkt_res_n[active] = kkt_res_a
            if bool(kkt_ok_a.any()):
                done[active[kkt_ok_a]] = True
                keep = ~kkt_ok_a
                if not bool(keep.any()):
                    active = active[:0]
                    break
                active = active[keep]
                obj_a, Hc_a, gc_a, grad_a, tol_a = (
                    obj_a[keep],
                    Hc_a[keep],
                    gc_a[keep],
                    grad_a[keep],
                    tol_a[keep],
                )
            if it == self.steady_iters:
                primary_done = done.clone()
                primary_snap_taken = True
                retried_n[active] = True

            xn_a = xn[active]
            xc_a = xc_cur[active]
            lo_a, hi_a = lon[active], hin[active]
            mov_a = movable[active]
            if it == 0:
                # Start from KKT-consistent bound active set at clamped point xc_a.
                fix_next = mov_a & (
                    ((xc_a >= hi_a - 1e-9) & (grad_a < -tol_a))
                    | ((xc_a <= lo_a + 1e-9) & (grad_a > tol_a))
                )
            else:
                fix_a = fixed[active]
                out_b = ((xn_a < lo_a) | (xn_a > hi_a)) & ~fix_a
                back = fix_a & mov_a & (
                    ((xc_a >= hi_a - 1e-9) & (grad_a > tol_a))
                    | ((xc_a <= lo_a + 1e-9) & (grad_a < -tol_a))
                )
                # After a damped line search, release at most the single bound with largest wrong multiplier.
                dp_a = damped_prev[active]
                if bool((dp_a & (back.sum(-1) > 1)).any()):
                    wrong_mag = torch.where(back, grad_a.abs(), torch.full_like(grad_a, -1.0))
                    top_idx = wrong_mag.argmax(-1, keepdim=True)
                    one_back = torch.zeros_like(back).scatter_(1, top_idx, True) & back
                    back = torch.where(dp_a[:, None], one_back, back)
                fix_next = (fix_a | out_b) & ~back

            xc_fix = torch.where(fix_next, xc_a, torch.zeros_like(xn_a))
            free = (~fix_next).double()
            A_sys = Hc_a * free[:, :, None] * free[:, None, :] + torch.diag_embed(fix_next.double())
            rhs = torch.where(fix_next, xc_fix, gc_a - (Hc_a @ xc_fix.unsqueeze(-1)).squeeze(-1))
            x_new = spd_solve(A_sys, rhs)
            x_new_c = torch.minimum(torch.maximum(x_new, lo_a), hi_a)

            obj_new, _, _, _, _, _, kkt_ok_new = _steady_obj_grad(active, x_new_c)
            accept = kkt_ok_new | (obj_new < obj_a - 1e-13 * (obj_a.abs() + 1.0))
            if bool((~accept).any()):
                # Before damping, absorb any newly violated box bounds and re-solve reduced SPD once
                # so multi-bound active sets (e.g. two simultaneous box walls) don't zig-zag.
                out_new = ((x_new < lo_a) | (x_new > hi_a)) & ~fix_next
                try_absorb = (~accept) & out_new.any(-1)
                if bool(try_absorb.any()):
                    fix_ab = fix_next[try_absorb] | out_new[try_absorb]
                    xc_ab = torch.where(
                        fix_next[try_absorb],
                        xc_a[try_absorb],
                        torch.where(out_new[try_absorb], x_new_c[try_absorb], torch.zeros_like(xc_a[try_absorb])),
                    )
                    free_ab = (~fix_ab).double()
                    Hc_ab, gc_ab = Hc_a[try_absorb], gc_a[try_absorb]
                    A_ab = Hc_ab * free_ab[:, :, None] * free_ab[:, None, :] + torch.diag_embed(fix_ab.double())
                    rhs_ab = torch.where(fix_ab, xc_ab, gc_ab - (Hc_ab @ xc_ab.unsqueeze(-1)).squeeze(-1))
                    x_ab = spd_solve(A_ab, rhs_ab)
                    x_ab_c = torch.minimum(torch.maximum(x_ab, lo_a[try_absorb]), hi_a[try_absorb])
                    obj_ab, _, _, _, _, _, kkt_ab = _steady_obj_grad(active[try_absorb], x_ab_c)
                    ok_ab = kkt_ab | (obj_ab < obj_a[try_absorb] - 1e-13 * (obj_a[try_absorb].abs() + 1.0))
                    if bool(ok_ab.any()):
                        ta_idx = try_absorb.nonzero().flatten()[ok_ab]
                        x_new = x_new.clone()
                        x_new_c = x_new_c.clone()
                        fix_next = fix_next.clone()
                        accept = accept.clone()
                        x_new[ta_idx] = x_ab[ok_ab]
                        x_new_c[ta_idx] = x_ab_c[ok_ab]
                        fix_next[ta_idx] = fix_ab[ok_ab]
                        accept[ta_idx] = True

            if bool((~accept).any()):
                need_ls = ~accept
                idx_ls = active[need_ls]
                x_ls, fix_ls = _steady_linesearch(
                    idx_ls,
                    xc_a[need_ls],
                    obj_a[need_ls],
                    grad_a[need_ls],
                    Hc_a[need_ls],
                    x_new_c[need_ls] - xc_a[need_ls],
                    x_new[need_ls] - xc_a[need_ls],
                )
                x_new = x_new.clone()
                x_new_c = x_new_c.clone()
                fix_next = fix_next.clone()
                x_new[need_ls] = x_ls
                x_new_c[need_ls] = x_ls
                fix_next[need_ls] = fix_ls

            fixed[active] = fix_next
            xn[active] = x_new
            xc_cur[active] = x_new_c
            damped_prev[active] = ~accept
            iters_used_n[active] = it + 1

        if active.numel() > 0:
            _, _, _, _, _, kkt_res_a, kkt_ok_a = _steady_obj_grad(active, xc_cur[active])
            kkt_res_n[active] = kkt_res_a
            if bool(kkt_ok_a.any()):
                done[active[kkt_ok_a]] = True
        if not primary_snap_taken:
            primary_done = done.clone()

        conv_all = torch.ones(B, dtype=torch.bool, device=self.device)
        conv_all[idx_n] = done
        pconv_all = torch.ones(B, dtype=torch.bool, device=self.device)
        pconv_all[idx_n] = primary_done
        ret_all = torch.zeros(B, dtype=torch.bool, device=self.device)
        ret_all[idx_n] = retried_n
        iters_all = torch.zeros(B, dtype=torch.long, device=self.device)
        iters_all[idx_n] = iters_used_n
        res_all = torch.zeros(B, dtype=torch.float64, device=self.device)
        res_all[idx_n] = kkt_res_n
        self.last_steady_converged = conv_all
        self.last_steady_primary_converged = pconv_all
        self.last_steady_retried = ret_all
        self.last_steady_iters = iters_all
        self.last_steady_kkt_residual = res_all

        x_clamped = torch.minimum(torch.maximum(x, lo), hi).index_copy(0, idx_n, xc_cur)
        y_reach = y_ss_free + (G @ x_clamped.unsqueeze(-1)).squeeze(-1)
        # Only replace tracked self-regulating targets when constraints actually limit reachability
        constrained = need[:, None]
        tgt_out = torch.where(constrained & trk & (~self.integ), y_reach, y_target.double()).to(self.dtype)
        zlo_out = torch.where(constrained & zon & (~self.integ), torch.minimum(zlo_b, y_reach), zlo_b).to(self.dtype)
        zhi_out = torch.where(constrained & zon & (~self.integ), torch.maximum(zhi_b, y_reach), zhi_b).to(self.dtype)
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
        slew_scale: Union[float, torch.Tensor] = 1.0,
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
            slew_scale: scalar or `(B, nmv)` max move magnitude per decision step (1.0 in slew-normalized coordinates).
        """
        B, P, ncv = y_free.shape
        if P != self.P:
            if P > self.P:
                y_free = y_free[:, : self.P]
            else:
                pad = y_free[:, -1:].expand(B, self.P - P, ncv)
                y_free = torch.cat((y_free, pad), dim=1)

        m64 = mv_mask.double()
        trk = (cv_is_tracked > 0.5) & (cv_mask > 0.5)
        zon = (cv_is_zone > 0.5) & (cv_mask > 0.5)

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
            self.last_steady_converged = torch.ones(B, dtype=torch.bool, device=self.device)
            self.last_steady_primary_converged = torch.ones(B, dtype=torch.bool, device=self.device)
            self.last_steady_retried = torch.zeros(B, dtype=torch.bool, device=self.device)
            self.last_steady_iters = torch.zeros(B, dtype=torch.long, device=self.device)
            self.last_steady_kkt_residual = torch.zeros(B, dtype=torch.float64, device=self.device)
            tgt_eff = y_target
            zwr_b = self.zone_weight_ratio.double().clamp_min(1e-6)
            half_span = 0.5 * (z_hi.double() - z_lo.double()).clamp_min(0.0)
            backoff = torch.minimum(
                torch.full_like(half_span, self.zone_backoff) / zwr_b,
                0.2 * half_span,
            ) * zon.double()
            zlo_eff = torch.where(z_lo.double() > -1e5, z_lo.double() + backoff, z_lo.double()).to(self.dtype)
            zhi_eff = torch.where(z_hi.double() < 1e5, z_hi.double() - backoff, z_hi.double()).to(self.dtype)

        w_y = torch.sqrt(cv_priority.double().clamp_min(0.0)) * trk.double()  # (B, ncv)
        # Huber IRLS weight on large initial tracking residuals so extreme transients don't dominate
        err_free = tgt_eff.double()[:, None, :] - y_free.double()  # (B, P, ncv)
        if self.huber_delta > 0:
            ae = err_free.abs()
            h_wt = torch.where(ae > self.huber_delta, torch.sqrt(self.huber_delta / ae.clamp_min(1e-6)), torch.ones_like(ae))
        else:
            h_wt = torch.ones_like(err_free)

        # Weighted dynamic matrix A_w: (B, P*ncv, M*nmv); use fast FP32 GEMM on CUDA float32 -> FP64 normal equations
        wt_full = w_y[:, None, :] * h_wt  # (B, P, ncv)
        if self._p_mask is not None:
            wt_full = wt_full * self._p_mask[:, :, None]
        if self._use_cuda_f32_gemm and self._A_X_f32 is not None:
            wt32 = wt_full.float()
            A_w32 = (self._A_X_f32 * wt32[:, :, :, None]).reshape(B, self.P * ncv, self.M * self.nmv)
            E_w32 = (wt32 * err_free.float()).reshape(B, self.P * ncv)
            H_track = (A_w32.transpose(1, 2) @ A_w32).double()
            g_track = (A_w32.transpose(1, 2) @ E_w32.unsqueeze(-1)).squeeze(-1).double()
        else:
            A_w = (self._A_X * wt_full[:, :, :, None]).reshape(B, self.P * ncv, self.M * self.nmv)
            E_w = (wt_full * err_free).reshape(B, self.P * ncv)
            H_track = A_w.transpose(1, 2) @ A_w  # (B, M*nmv, M*nmv)
            g_track = (A_w.transpose(1, 2) @ E_w.unsqueeze(-1)).squeeze(-1)

        # Solve helper: on consumer/workstation CUDA GPUs (1:64 FP64:FP32), solve SPD normal equations
        # (n >= 12) in FP32 with a single-sync per-row FP64 fallback if ill-conditioned or non-finite,
        # while keeping outer KKT verification strictly in FP64.
        def _fast_spd(H_m: torch.Tensor, g_m: torch.Tensor) -> torch.Tensor:
            if self._use_cuda_f32_gemm and H_m.shape[-1] >= 12:
                H32 = H_m.float()
                g32 = g_m.float().unsqueeze(-1)
                L32, info32 = torch.linalg.cholesky_ex(H32)
                X32 = torch.cholesky_solve(g32, L32).squeeze(-1)
                bad = (info32 != 0) | (~torch.isfinite(X32).all(-1))
                X_out = X32.double()
                if bool(bad.any().item()):
                    X_out[bad] = spd_solve(H_m[bad], g_m[bad])
                return X_out
            return spd_solve(H_m, g_m)

        # Zone constraints at lags ZL (prepared before move-suppression scaling so zone-only MVs get proper damping)
        has_zone = bool(zon.any())
        if has_zone:
            zwr = self.zone_weight_ratio.double().clamp_min(1e-6)
            if (
                self._has_var_horizon
                and self._zl_idx_b is not None
                and self._zdt_sqrt_b is not None
                and self._zl_valid_b is not None
            ):
                ar_b = torch.arange(B, device=self.device, dtype=torch.long)[:, None]
                yz_free = y_free[ar_b, self._zl_idx_b, :].double()  # (B, nz, ncv)
                wz_grid = math.sqrt(self.zone_weight) * self._zdt_sqrt_b[:, :, None] * (zwr * zon.double())[:, None, :]
                nz_use = self._nz
                zon_flat = (zon[:, None, :] & self._zl_valid_b[:, :, None]).reshape(B, -1)
                hz_thresh = (
                    (self.huber_delta * math.sqrt(self.zone_weight) * self._zdt_sqrt_b)[:, :, None]
                    .expand(B, nz_use, ncv)
                    .reshape(B, -1)
                )
            else:
                zl_idx = [t - 1 for t in self.ZL]
                yz_free = y_free[:, zl_idx, :].double()  # (B, nz_lags, ncv)
                wz_grid = math.sqrt(self.zone_weight) * self._ZDT_sqrt[None, :, None] * (zwr * zon.double())[:, None, :]
                nz_use = len(self.ZL)
                zon_flat = zon[:, None, :].expand(B, nz_use, ncv).reshape(B, -1)
                hz_thresh = (self.huber_delta * math.sqrt(self.zone_weight) * self._ZDT_sqrt)[None, :, None].expand(
                    B, nz_use, ncv
                ).reshape(B, -1)
            if self._use_cuda_f32_gemm and self._Az_X_f32 is not None:
                Az32 = (self._Az_X_f32 * wz_grid.float()[:, :, :, None]).reshape(B, nz_use * ncv, self.M * self.nmv)
                Az = Az32.double()
            else:
                Az = (self._Az_X * wz_grid[:, :, :, None]).reshape(B, nz_use * ncv, self.M * self.nmv)
                Az32 = None
            zlo_g = ((zlo_eff.double()[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
            zhi_g = ((zhi_eff.double()[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
        else:
            Az = Az32 = zlo_g = zhi_g = zon_flat = hz_thresh = None

        # Move suppression in true dU step-response space: H_dU = D^{-T} H_X D^{-1}
        D = self._D
        D_inv = self._D_inv
        H_for_scale = H_track
        if has_zone and Az is not None:
            # Include scaled zone sensitivity so zone-only MVs are properly damped without collapsing to floor
            if self._use_cuda_f32_gemm and Az32 is not None:
                H_z_sc = (Az32.transpose(1, 2) @ Az32).double()
            else:
                H_z_sc = Az.transpose(1, 2) @ Az
            H_for_scale = H_track + 0.1 * H_z_sc
        # Exact diagonal of D^{-T} H_for_scale D^{-1}
        if self._use_cuda_f32_gemm and self._D_inv_f32 is not None:
            Di32 = self._D_inv_f32.T[None, :, :]
            H_du_diag = ((Di32 @ H_for_scale.float()) * Di32).sum(dim=-1).double().clamp_min(0.0)
        else:
            H_du_diag = ((D_inv.T[None, :, :] @ H_for_scale) * D_inv.T[None, :, :]).sum(dim=-1).clamp_min(0.0)
        mv_scale = H_du_diag.view(B, self.M, self.nmv).mean(dim=1).clamp_min(1e-4)  # (B, nmv)
        p_term = (0.001 * self._P_vec) if self._P_vec is not None else (0.001 * self.P)
        ms_term = self._ms_vec if self._ms_vec is not None else self.move_suppression
        sup_du = p_term + 0.02 * ms_term + (self.lam_rel * ms_term) * mv_scale  # (B, nmv)
        sup_du = torch.where(m64 > 0.5, sup_du, torch.ones_like(sup_du))
        sup_vec = sup_du.repeat(1, self.M)  # (B, M*nmv)
        if self._use_cuda_f32_gemm and self._D_f32 is not None:
            H_sup = (self._D_f32.T[None, :, :] @ (sup_vec.float()[:, :, None] * self._D_f32[None, :, :])).double()
        else:
            H_sup = D.T[None, :, :] @ (sup_vec[:, :, None] * D[None, :, :])
        # Inactive MVs get unit identity on diagonal to keep H strictly SPD
        inactive = (1.0 - m64).repeat(1, self.M)
        H = H_track + H_sup + torch.diag_embed(inactive)
        g = g_track * m64.repeat(1, self.M)

        # MV reachability bounds at each move knot t_m: inside [u_lo_rel, u_hi_rel] AND |X_m| <= (t_m + 1) * slew_scale
        if isinstance(slew_scale, torch.Tensor):
            slew_v = slew_scale.to(device=self.device, dtype=torch.float64)
            if slew_v.ndim == 0:
                slew_v = slew_v.expand(B, self.nmv)
            elif slew_v.ndim == 1:
                slew_v = slew_v[:, None].expand(B, self.nmv)
        else:
            slew_v = torch.full((B, self.nmv), float(slew_scale), dtype=torch.float64, device=self.device)
        slew_v = slew_v.clamp_min(1e-9)

        d_max_exec_m = (
            torch.ones_like(self._mt_gaps)[None, :, None]
            if self.block_execution == "zoh"
            else self._mt_gaps[None, :, None]
        ) * slew_v[:, None, :] * m64[:, None, :]  # (B, M, nmv)
        d_max_exec = d_max_exec_m.reshape(B, self.M * self.nmv)
        if self.rate_constraint_mode == "slew_exact":
            steps_avail = d_max_exec_m.cumsum(dim=1)  # (B, M, nmv)
        else:
            steps_avail = (self._MT_t + 1.0)[None, :, None] * slew_v[:, None, :]  # (B, M, nmv)
        u_lo_m = u_lo_rel.double()[:, None, :]
        u_hi_m = u_hi_rel.double()[:, None, :]
        # If currently outside newly narrowed MV limits, move back at slew rate without infeasibility
        lo_m = torch.maximum(-steps_avail, torch.minimum(u_lo_m, steps_avail)) * m64[:, None, :]
        hi_m = torch.minimum(steps_avail, torch.maximum(u_hi_m, -steps_avail)) * m64[:, None, :]
        lo = torch.minimum(lo_m, hi_m).reshape(B, self.M * self.nmv)
        hi = torch.maximum(lo_m, hi_m).reshape(B, self.M * self.nmv)

        X = _fast_spd(H, g)
        need = ((X < lo - 1e-9) | (X > hi + 1e-9)).any(-1)
        if has_zone and Az is not None and zlo_g is not None and zhi_g is not None and zon_flat is not None:
            pz = (Az32 @ X.float().unsqueeze(-1)).squeeze(-1).double() if (self._use_cuda_f32_gemm and Az32 is not None) else (Az @ X.unsqueeze(-1)).squeeze(-1)
            need = need | (((pz < zlo_g) | (pz > zhi_g)) & zon_flat).any(-1)

        conv_all = torch.ones(B, dtype=torch.bool, device=self.device)
        pconv_all = torch.ones(B, dtype=torch.bool, device=self.device)
        ret_all = torch.zeros(B, dtype=torch.bool, device=self.device)
        iters_all = torch.zeros(B, dtype=torch.long, device=self.device)
        res_all = torch.zeros(B, dtype=torch.float64, device=self.device)
        tol_rel_qp = 1e-5 if (self._use_cuda_f32_gemm and (self.M * self.nmv) >= 12) else 1e-9
        if bool(need.any()):
            idx_n = need.nonzero().flatten()
            n_need = int(idx_n.numel())
            Hn, gn, lon, hin, xn = H[idx_n], g[idx_n], lo[idx_n], hi[idx_n], X[idx_n]
            Azn = Az[idx_n] if has_zone and Az is not None else None
            Azn32 = Az32[idx_n] if (has_zone and Az32 is not None) else None
            zln = zlo_g[idx_n] if has_zone and zlo_g is not None else None
            zhn = zhi_g[idx_n] if has_zone and zhi_g is not None else None
            zfn = zon_flat[idx_n] if has_zone and zon_flat is not None else None
            hzn = hz_thresh[idx_n] if has_zone and hz_thresh is not None else None

            m_full_n = (m64[idx_n] > 0.5).repeat(1, self.M)
            movable = m_full_n & ((hin - lon) > 1e-12)
            fixed = torch.zeros_like(xn, dtype=torch.bool)
            xc_cur = torch.minimum(torch.maximum(xn, lon), hin)
            done = torch.zeros(n_need, dtype=torch.bool, device=self.device)
            primary_done = torch.zeros(n_need, dtype=torch.bool, device=self.device)
            retried_n = torch.zeros(n_need, dtype=torch.bool, device=self.device)
            iters_used_n = torch.zeros(n_need, dtype=torch.long, device=self.device)
            kkt_res_n = torch.zeros(n_need, dtype=torch.float64, device=self.device)
            damped_prev = torch.zeros(n_need, dtype=torch.bool, device=self.device)
            active = torch.arange(n_need, device=self.device)
            tol_rel = tol_rel_qp

            def _qp_obj_grad(
                idx_a: torch.Tensor, xc_a: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                H_base, g_base = Hn[idx_a], gn[idx_a]
                Hx = (H_base @ xc_a.unsqueeze(-1)).squeeze(-1)
                obj_a = 0.5 * (xc_a * Hx).sum(-1) - (g_base * xc_a).sum(-1)
                Hc_a, gc_a = H_base, g_base
                grad_a = Hx - g_base
                if has_zone and Azn is not None and zln is not None and zhn is not None and zfn is not None and hzn is not None:
                    zln_a, zhn_a, zfn_a, hzn_a = zln[idx_a], zhn[idx_a], zfn[idx_a], hzn[idx_a]
                    if self._use_cuda_f32_gemm and Azn32 is not None:
                        Azn32_a = Azn32[idx_a]
                        pz_a = (Azn32_a @ xc_a.float().unsqueeze(-1)).squeeze(-1).double()
                    else:
                        Azn_a = Azn[idx_a]
                        pz_a = (Azn_a @ xc_a.unsqueeze(-1)).squeeze(-1)
                    z_lo_act = (pz_a < zln_a) & zfn_a
                    z_hi_act = (pz_a > zhn_a) & zfn_a
                    z_act = z_lo_act | z_hi_act
                    z_tgt = torch.where(z_lo_act, zln_a, zhn_a)
                    z_s = torch.where(
                        z_lo_act,
                        pz_a - zln_a,
                        torch.where(z_hi_act, pz_a - zhn_a, torch.zeros_like(pz_a)),
                    )
                    z_viol = z_s.abs()
                    # Exact semismooth Newton Hessian for Huber zone penalties (quadratic region has
                    # unit curvature, linear tail has exact zero curvature & constant slope force).
                    if self.huber_delta > 0:
                        z_pen = torch.where(
                            z_viol <= hzn_a,
                            0.5 * (z_viol ** 2),
                            hzn_a * (z_viol - 0.5 * hzn_a),
                        )
                        z_d = torch.clamp(z_s, min=-hzn_a, max=hzn_a) * z_act.double()
                        z_quad = (z_act & (z_viol <= hzn_a)).double()
                        z_lin = (z_act & (z_viol > hzn_a)).double()
                    else:
                        z_pen = 0.5 * (z_viol ** 2)
                        z_d = z_s
                        z_quad = z_act.double()
                        z_lin = torch.zeros_like(z_quad)
                    obj_a = obj_a + z_pen.sum(-1)
                    rhs_z = z_quad * z_tgt - z_lin * z_d
                    if self._use_cuda_f32_gemm and Azn32 is not None:
                        Aq32 = Azn32_a * z_quad.float()[:, :, None]
                        Hc_a = Hc_a + (Aq32.transpose(1, 2) @ Aq32).double()
                        gc_a = gc_a + (Azn32_a.transpose(1, 2) @ rhs_z.float().unsqueeze(-1)).squeeze(-1).double()
                        grad_a = grad_a + (Azn32_a.transpose(1, 2) @ z_d.float().unsqueeze(-1)).squeeze(-1).double()
                    else:
                        Aq = Azn_a * z_quad[:, :, None]
                        Hc_a = Hc_a + Aq.transpose(1, 2) @ Aq
                        gc_a = gc_a + (Azn_a.transpose(1, 2) @ rhs_z.unsqueeze(-1)).squeeze(-1)
                        grad_a = grad_a + (Azn_a.transpose(1, 2) @ z_d.unsqueeze(-1)).squeeze(-1)

                h_diag_a = Hc_a.diagonal(dim1=-2, dim2=-1).abs()
                tol_a = tol_rel * (
                    gc_a.abs().amax(-1, keepdim=True) + (h_diag_a * xc_a.abs()).amax(-1, keepdim=True) + 1.0
                )
                mov_a = movable[idx_a]
                can_inc = mov_a & (xc_a < hin[idx_a] - 1e-9)
                can_dec = mov_a & (xc_a > lon[idx_a] + 1e-9)
                pg_viol = torch.maximum(
                    torch.where(can_inc, (-grad_a).clamp_min(0.0), torch.zeros_like(grad_a)),
                    torch.where(can_dec, grad_a.clamp_min(0.0), torch.zeros_like(grad_a)),
                )
                kkt_res_a = pg_viol.amax(-1)
                return obj_a, Hc_a, gc_a, grad_a, tol_a, kkt_res_a, kkt_res_a <= tol_a.squeeze(-1)

            def _qp_obj_only(idx_a: torch.Tensor, xc_a: torch.Tensor) -> torch.Tensor:
                H_base, g_base = Hn[idx_a], gn[idx_a]
                Hx = (H_base @ xc_a.unsqueeze(-1)).squeeze(-1)
                obj_a = 0.5 * (xc_a * Hx).sum(-1) - (g_base * xc_a).sum(-1)
                if has_zone and Azn is not None and zln is not None and zhn is not None and zfn is not None and hzn is not None:
                    zln_a, zhn_a, zfn_a, hzn_a = zln[idx_a], zhn[idx_a], zfn[idx_a], hzn[idx_a]
                    if self._use_cuda_f32_gemm and Azn32 is not None:
                        pz_a = (Azn32[idx_a] @ xc_a.float().unsqueeze(-1)).squeeze(-1).double()
                    else:
                        pz_a = (Azn[idx_a] @ xc_a.unsqueeze(-1)).squeeze(-1)
                    z_act = ((pz_a < zln_a) | (pz_a > zhn_a)) & zfn_a
                    z_viol = torch.where(z_act, torch.where(pz_a < zln_a, zln_a - pz_a, pz_a - zhn_a).clamp_min(0.0), torch.zeros_like(pz_a))
                    if self.huber_delta > 0:
                        z_pen = torch.where(
                            z_viol <= hzn_a,
                            0.5 * (z_viol ** 2),
                            hzn_a * (z_viol - 0.5 * hzn_a),
                        )
                    else:
                        z_pen = 0.5 * (z_viol ** 2)
                    obj_a = obj_a + z_pen.sum(-1)
                return obj_a

            def _qp_obj_grad_matfree(
                idx_a: torch.Tensor,
                xc_a: torch.Tensor,
                d_curv: Optional[torch.Tensor] = None,
                *,
                need_tol: bool = False,
            ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
                """Exact matrix-free `(obj, grad, curv_or_None, tol_or_None)` in O(n*m) without forming `Aa^T @ Aa`."""
                H_base, g_base = Hn[idx_a], gn[idx_a]
                Hx = (H_base @ xc_a.unsqueeze(-1)).squeeze(-1)
                obj_a = 0.5 * (xc_a * Hx).sum(-1) - (g_base * xc_a).sum(-1)
                grad_a = Hx - g_base
                curv_a = (d_curv * (H_base @ d_curv.unsqueeze(-1)).squeeze(-1)).sum(-1) if d_curv is not None else None
                gc_a = g_base if need_tol else None
                h_diag_a = H_base.diagonal(dim1=-2, dim2=-1) if need_tol else None
                if has_zone and Azn is not None and zln is not None and zhn is not None and zfn is not None and hzn is not None:
                    zln_a, zhn_a, zfn_a, hzn_a = zln[idx_a], zhn[idx_a], zfn[idx_a], hzn[idx_a]
                    if self._use_cuda_f32_gemm and Azn32 is not None:
                        Azn32_a = Azn32[idx_a]
                        pz_a = (Azn32_a @ xc_a.float().unsqueeze(-1)).squeeze(-1).double()
                    else:
                        Azn_a = Azn[idx_a]
                        pz_a = (Azn_a @ xc_a.unsqueeze(-1)).squeeze(-1)
                    z_lo_act = (pz_a < zln_a) & zfn_a
                    z_hi_act = (pz_a > zhn_a) & zfn_a
                    z_act = z_lo_act | z_hi_act
                    z_tgt = torch.where(z_lo_act, zln_a, zhn_a)
                    z_s = torch.where(
                        z_lo_act,
                        pz_a - zln_a,
                        torch.where(z_hi_act, pz_a - zhn_a, torch.zeros_like(pz_a)),
                    )
                    z_viol = z_s.abs()
                    if self.huber_delta > 0:
                        z_pen = torch.where(
                            z_viol <= hzn_a,
                            0.5 * (z_viol ** 2),
                            hzn_a * (z_viol - 0.5 * hzn_a),
                        )
                        z_d = torch.clamp(z_s, min=-hzn_a, max=hzn_a) * z_act.double()
                        z_quad = (z_act & (z_viol <= hzn_a)).double()
                        z_lin = (z_act & (z_viol > hzn_a)).double()
                    else:
                        z_pen = 0.5 * (z_viol ** 2)
                        z_d = z_s
                        z_quad = z_act.double()
                        z_lin = torch.zeros_like(z_quad)
                    obj_a = obj_a + z_pen.sum(-1)
                    rhs_z = z_quad * z_tgt - z_lin * z_d
                    if self._use_cuda_f32_gemm and Azn32 is not None:
                        grad_a = grad_a + (Azn32_a.transpose(1, 2) @ z_d.float().unsqueeze(-1)).squeeze(-1).double()
                        if d_curv is not None and curv_a is not None:
                            Ad = (Azn32_a @ d_curv.float().unsqueeze(-1)).squeeze(-1).double() * z_quad
                            curv_a = curv_a + (Ad * Ad).sum(-1)
                        if need_tol and gc_a is not None and h_diag_a is not None:
                            gc_a = gc_a + (Azn32_a.transpose(1, 2) @ rhs_z.float().unsqueeze(-1)).squeeze(-1).double()
                            h_diag_a = h_diag_a + (Azn32_a.square().double() * z_quad[:, :, None]).sum(dim=1)
                    else:
                        grad_a = grad_a + (Azn_a.transpose(1, 2) @ z_d.unsqueeze(-1)).squeeze(-1)
                        if d_curv is not None and curv_a is not None:
                            Ad = (Azn_a @ d_curv.unsqueeze(-1)).squeeze(-1) * z_quad
                            curv_a = curv_a + (Ad * Ad).sum(-1)
                        if need_tol and gc_a is not None and h_diag_a is not None:
                            gc_a = gc_a + (Azn_a.transpose(1, 2) @ rhs_z.unsqueeze(-1)).squeeze(-1)
                            h_diag_a = h_diag_a + (Azn_a.square() * z_quad[:, :, None]).sum(dim=1)
                tol_a = (
                    tol_rel * (gc_a.abs().amax(-1, keepdim=True) + (h_diag_a.abs() * xc_a.abs()).amax(-1, keepdim=True) + 1.0)
                    if (need_tol and gc_a is not None and h_diag_a is not None)
                    else None
                )
                return obj_a, grad_a, curv_a, tol_a

            def _qp_linesearch(
                idx_ls: torch.Tensor,
                x0_ls: torch.Tensor,
                obj0_ls: torch.Tensor,
                g0_ls: torch.Tensor,
                H0_ls: torch.Tensor,
                d_clamped: torch.Tensor,
                d_raw: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                lo_ls, hi_ls = lon[idx_ls], hin[idx_ls]
                best_x = x0_ls.clone()
                best_obj = obj0_ls.clone()

                # 0. Exact feasible step to the first blocking box bound along the unclamped Newton ray
                step_hi = torch.where(
                    d_raw > 1e-15,
                    (hi_ls - x0_ls).clamp_min(0.0) / d_raw.clamp_min(1e-15),
                    torch.ones_like(d_raw),
                )
                step_lo = torch.where(
                    d_raw < -1e-15,
                    (lo_ls - x0_ls).clamp_max(0.0) / d_raw.clamp_max(-1e-15),
                    torch.ones_like(d_raw),
                )
                alpha_box = torch.minimum(step_hi, step_lo).amin(-1).clamp(0.0, 1.0)
                d_box = alpha_box[:, None] * d_raw
                x_box = torch.minimum(torch.maximum(x0_ls + d_box, lo_ls), hi_ls)
                obj_box = _qp_obj_only(idx_ls, x_box)
                imp_box = (alpha_box > 1e-12) & (obj_box < best_obj)
                best_x = torch.where(imp_box[:, None], x_box, best_x)
                best_obj = torch.where(imp_box, obj_box, best_obj)

                # 1. Projected-arc geometric backtracking along unclamped Newton ray d_raw (matrix-free O(n*m))
                a_arc = 0.5
                for _ in range(10):
                    xa = torch.minimum(torch.maximum(x0_ls + a_arc * d_raw, lo_ls), hi_ls)
                    obja = _qp_obj_only(idx_ls, xa)
                    imp = obja < best_obj
                    best_x = torch.where(imp[:, None], xa, best_x)
                    best_obj = torch.where(imp, obja, best_obj)
                    a_arc *= 0.5

                # 2. Exact 1D safeguarded Newton-bisection along feasible Newton ray (when non-degenerate)
                #    or clamped straight chord d_clamped (matrix-free O(n*m))
                g_norm = g0_ls.norm(dim=-1)
                slope_box = (g0_ls * d_box).sum(-1)
                use_box = (alpha_box > 1e-9) & (slope_box < -1e-12 * (g_norm * d_box.norm(dim=-1) + 1e-15))
                d_ls = torch.where(use_box[:, None], d_box, d_clamped)
                slope0 = (g0_ls * d_ls).sum(-1)
                d_norm = d_ls.norm(dim=-1)
                bad_dir = slope0 >= -1e-12 * (g_norm * d_norm + 1e-15)
                if bool(bad_dir.any()):
                    hd = H0_ls.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
                    d_pg = torch.minimum(torch.maximum(x0_ls - g0_ls / hd, lo_ls), hi_ls) - x0_ls
                    d_ls = torch.where(bad_dir[:, None], d_pg, d_ls)
                    slope0 = (g0_ls * d_ls).sum(-1)

                x1 = torch.minimum(torch.maximum(x0_ls + d_ls, lo_ls), hi_ls)
                obj1, g1, _, _ = _qp_obj_grad_matfree(idx_ls, x1)
                slope1 = (g1 * d_ls).sum(-1)
                better1 = obj1 < best_obj
                best_x = torch.where(better1[:, None], x1, best_x)
                best_obj = torch.where(better1, obj1, best_obj)

                ls_done = (slope0 >= 0.0) | ((slope1 <= 0.0) & (obj1 < obj0_ls))
                a_br = torch.zeros_like(obj0_ls)
                b_br = torch.ones_like(obj0_ls)
                alpha = torch.full_like(obj0_ls, 0.5)
                tol_ls = (1e-6 if tol_rel > 1e-8 else 1e-10) * (slope0.abs() + 1.0)

                for _ in range(12):
                    if bool(ls_done.all()):
                        break
                    xa = torch.minimum(torch.maximum(x0_ls + alpha[:, None] * d_ls, lo_ls), hi_ls)
                    obja, ga, curv_raw, _ = _qp_obj_grad_matfree(idx_ls, xa, d_curv=d_ls)
                    slopea = (ga * d_ls).sum(-1)
                    assert curv_raw is not None
                    curv = curv_raw.clamp_min(1e-15)
                    imp = (~ls_done) & (obja < best_obj)
                    best_x = torch.where(imp[:, None], xa, best_x)
                    best_obj = torch.where(imp, obja, best_obj)

                    a_br = torch.where((~ls_done) & (slopea < 0.0), alpha, a_br)
                    b_br = torch.where((~ls_done) & (slopea >= 0.0), alpha, b_br)
                    ls_done = ls_done | (slopea.abs() <= tol_ls) | ((b_br - a_br) <= 1e-12)

                    a_newt = alpha - slopea / curv
                    margin = 0.05 * (b_br - a_br)
                    in_br = (a_newt > a_br + margin) & (a_newt < b_br - margin)
                    alpha_next = torch.where(in_br, a_newt, 0.5 * (a_br + b_br))
                    alpha = torch.where(ls_done, alpha, alpha_next)

                _, g_best, _, tol_best = _qp_obj_grad_matfree(idx_ls, best_x, need_tol=True)
                assert tol_best is not None
                mov_ls = movable[idx_ls]
                fix_best = mov_ls & (
                    ((best_x >= hi_ls - 1e-9) & ((g_best < -tol_best) | ((g_best <= tol_best) & (d_raw > 1e-12))))
                    | ((best_x <= lo_ls + 1e-9) & ((g_best > tol_best) | ((g_best >= -tol_best) & (d_raw < -1e-12))))
                )
                return best_x, fix_best

            total_qp_iters = self.qp_iters + self.qp_retry_iters
            primary_snap_taken = False
            for it in range(total_qp_iters):
                if active.numel() == 0:
                    break
                obj_a, Hc_a, gc_a, grad_a, tol_a, kkt_res_a, kkt_ok_a = _qp_obj_grad(active, xc_cur[active])
                kkt_res_n[active] = kkt_res_a
                if bool(kkt_ok_a.any()):
                    done[active[kkt_ok_a]] = True
                    keep = ~kkt_ok_a
                    if not bool(keep.any()):
                        active = active[:0]
                        break
                    active = active[keep]
                    obj_a, Hc_a, gc_a, grad_a, tol_a = (
                        obj_a[keep],
                        Hc_a[keep],
                        gc_a[keep],
                        grad_a[keep],
                        tol_a[keep],
                    )
                if it == self.qp_iters:
                    primary_done = done.clone()
                    primary_snap_taken = True
                    retried_n[active] = True

                xn_a = xn[active]
                xc_a = xc_cur[active]
                lo_a, hi_a = lon[active], hin[active]
                mov_a = movable[active]
                if it == 0:
                    fix_next = mov_a & (
                        ((xc_a >= hi_a - 1e-9) & (grad_a < -tol_a))
                        | ((xc_a <= lo_a + 1e-9) & (grad_a > tol_a))
                    )
                else:
                    fix_a = fixed[active]
                    out_b = ((xn_a < lo_a) | (xn_a > hi_a)) & ~fix_a
                    back = fix_a & mov_a & (
                        ((xc_a >= hi_a - 1e-9) & (grad_a > tol_a))
                        | ((xc_a <= lo_a + 1e-9) & (grad_a < -tol_a))
                    )
                    dp_a = damped_prev[active]
                    if bool((dp_a & (back.sum(-1) > 1)).any()):
                        wrong_mag = torch.where(back, grad_a.abs(), torch.full_like(grad_a, -1.0))
                        top_idx = wrong_mag.argmax(-1, keepdim=True)
                        one_back = torch.zeros_like(back).scatter_(1, top_idx, True) & back
                        back = torch.where(dp_a[:, None], one_back, back)
                    fix_next = (fix_a | out_b) & ~back

                xc_fix = torch.where(fix_next, xc_a, torch.zeros_like(xn_a))
                free = (~fix_next).double()
                A_sys = Hc_a * free[:, :, None] * free[:, None, :] + torch.diag_embed(fix_next.double())
                rhs = torch.where(fix_next, xc_fix, gc_a - (Hc_a @ xc_fix.unsqueeze(-1)).squeeze(-1))
                x_new = _fast_spd(A_sys, rhs)
                x_new_c = torch.minimum(torch.maximum(x_new, lo_a), hi_a)

                obj_new, _, _, _, _, _, kkt_ok_new = _qp_obj_grad(active, x_new_c)
                accept = kkt_ok_new | (obj_new < obj_a - 1e-13 * (obj_a.abs() + 1.0))
                if bool((~accept).any()):
                    out_new = ((x_new < lo_a) | (x_new > hi_a)) & ~fix_next
                    try_absorb = (~accept) & out_new.any(-1)
                    if bool(try_absorb.any()):
                        fix_ab = fix_next[try_absorb] | out_new[try_absorb]
                        xc_ab = torch.where(
                            fix_next[try_absorb],
                            xc_a[try_absorb],
                            torch.where(out_new[try_absorb], x_new_c[try_absorb], torch.zeros_like(xc_a[try_absorb])),
                        )
                        free_ab = (~fix_ab).double()
                        Hc_ab, gc_ab = Hc_a[try_absorb], gc_a[try_absorb]
                        A_ab = Hc_ab * free_ab[:, :, None] * free_ab[:, None, :] + torch.diag_embed(fix_ab.double())
                        rhs_ab = torch.where(fix_ab, xc_ab, gc_ab - (Hc_ab @ xc_ab.unsqueeze(-1)).squeeze(-1))
                        x_ab = _fast_spd(A_ab, rhs_ab)
                        x_ab_c = torch.minimum(torch.maximum(x_ab, lo_a[try_absorb]), hi_a[try_absorb])
                        obj_ab, _, _, _, _, _, kkt_ab = _qp_obj_grad(active[try_absorb], x_ab_c)
                        ok_ab = kkt_ab | (obj_ab < obj_a[try_absorb] - 1e-13 * (obj_a[try_absorb].abs() + 1.0))
                        if bool(ok_ab.any()):
                            ta_idx = try_absorb.nonzero().flatten()[ok_ab]
                            x_new = x_new.clone()
                            x_new_c = x_new_c.clone()
                            fix_next = fix_next.clone()
                            accept = accept.clone()
                            x_new[ta_idx] = x_ab[ok_ab]
                            x_new_c[ta_idx] = x_ab_c[ok_ab]
                            fix_next[ta_idx] = fix_ab[ok_ab]
                            accept[ta_idx] = True

                if bool((~accept).any()):
                    need_ls = ~accept
                    idx_ls = active[need_ls]
                    x_ls, fix_ls = _qp_linesearch(
                        idx_ls,
                        xc_a[need_ls],
                        obj_a[need_ls],
                        grad_a[need_ls],
                        Hc_a[need_ls],
                        x_new_c[need_ls] - xc_a[need_ls],
                        x_new[need_ls] - xc_a[need_ls],
                    )
                    x_new = x_new.clone()
                    x_new_c = x_new_c.clone()
                    fix_next = fix_next.clone()
                    x_new[need_ls] = x_ls
                    x_new_c[need_ls] = x_ls
                    fix_next[need_ls] = fix_ls

                fixed[active] = fix_next
                xn[active] = x_new
                xc_cur[active] = x_new_c
                damped_prev[active] = ~accept
                iters_used_n[active] = it + 1

            if active.numel() > 0:
                _, _, _, _, _, kkt_res_a, kkt_ok_a = _qp_obj_grad(active, xc_cur[active])
                kkt_res_n[active] = kkt_res_a
                if bool(kkt_ok_a.any()):
                    done[active[kkt_ok_a]] = True
            if not primary_snap_taken:
                primary_done = done.clone()

            conv_all[idx_n] = done
            pconv_all[idx_n] = primary_done
            ret_all[idx_n] = retried_n
            iters_all[idx_n] = iters_used_n
            res_all[idx_n] = kkt_res_n
            X = X.index_copy(0, idx_n, xc_cur)

        # In `slew_exact` mode, any row whose box-QP optimum already satisfies |D @ X| <= d_max_exec
        # is mathematically the exact global KKT optimum of the full rate-constrained QP (lam_d = 0).
        # Only rows violating inter-knot slew (or unconverged in box-QP) enter diagonal-scaled QPALM!
        if self.rate_constraint_mode == "slew_exact":
            D_t = D.T
            dX_box = X @ D_t
            need_al = (~conv_all) | (dX_box.abs() > d_max_exec + 1e-9).any(-1)
            if bool(need_al.any()):
                idx_al = need_al.nonzero().flatten()
                n_al = int(idx_al.numel())
                Hal, gal, loal, hial, dmal = H[idx_al], g[idx_al], lo[idx_al], hi[idx_al], d_max_exec[idx_al]
                Azal = Az[idx_al] if has_zone and Az is not None else None
                Azal32 = Az32[idx_al] if (has_zone and Az32 is not None) else None
                zlal = zlo_g[idx_al] if has_zone and zlo_g is not None else None
                zhal = zhi_g[idx_al] if has_zone and zhi_g is not None else None
                zfal = zon_flat[idx_al] if has_zone and zon_flat is not None else None
                hzal = hz_thresh[idx_al] if has_zone and hz_thresh is not None else None

                # Per-variable diagonal penalty scaling matching H and D^{-T} H D^{-1}
                h_diag_x = Hal.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1.0)
                h_diag_d = H_du_diag[idx_al].abs().clamp_min(1.0)
                rho_x_n = 10.0 * h_diag_x
                rho_d_n = 10.0 * h_diag_d
                rho_x_cap = 1e6 * h_diag_x
                rho_d_cap = 1e6 * h_diag_d
                lx_n = torch.zeros((n_al, self.M * self.nmv), dtype=torch.float64, device=self.device)
                ld_n = torch.zeros_like(lx_n)
                xc_al = torch.minimum(torch.maximum(X[idx_al], loal), hial)
                done_al = torch.zeros(n_al, dtype=torch.bool, device=self.device)
                p_done_al = torch.zeros(n_al, dtype=torch.bool, device=self.device)
                ret_al = torch.zeros(n_al, dtype=torch.bool, device=self.device)
                it_al = torch.zeros(n_al, dtype=torch.long, device=self.device)
                kkt_al = torch.zeros(n_al, dtype=torch.float64, device=self.device)
                act_al = torch.arange(n_al, device=self.device)

                def _al_eval_diag(
                    ia: torch.Tensor,
                    xa: torch.Tensor,
                    rx_w: torch.Tensor,
                    rd_w: torch.Tensor,
                    lxa: torch.Tensor,
                    lda: torch.Tensor,
                    *,
                    need_hess: bool = False,
                ) -> tuple[
                    torch.Tensor,
                    torch.Tensor,
                    Optional[torch.Tensor],
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]:
                    Hb, gb = Hal[ia], gal[ia]
                    Hx = (Hb @ xa.unsqueeze(-1)).squeeze(-1)
                    obj_f = 0.5 * (xa * Hx).sum(-1) - (gb * xa).sum(-1)
                    gf = Hx - gb
                    Hf: Optional[torch.Tensor] = Hb if need_hess else None
                    if has_zone and Azal is not None and zlal is not None and zhal is not None and zfal is not None and hzal is not None:
                        zla, zha, zfa, hza = zlal[ia], zhal[ia], zfal[ia], hzal[ia]
                        if self._use_cuda_f32_gemm and Azal32 is not None:
                            Aza32 = Azal32[ia]
                            pza = (Aza32 @ xa.float().unsqueeze(-1)).squeeze(-1).double()
                        else:
                            Aza = Azal[ia]
                            pza = (Aza @ xa.unsqueeze(-1)).squeeze(-1)
                        zlo_a = (pza < zla) & zfa
                        zhi_a = (pza > zha) & zfa
                        z_act = zlo_a | zhi_a
                        z_s = torch.where(zlo_a, pza - zla, torch.where(zhi_a, pza - zha, torch.zeros_like(pza)))
                        z_v = z_s.abs()
                        if self.huber_delta > 0:
                            z_pen = torch.where(z_v <= hza, 0.5 * z_v * z_v, hza * (z_v - 0.5 * hza))
                            z_d = torch.clamp(z_s, min=-hza, max=hza) * z_act.double()
                            z_dd = (z_act & (z_v <= hza)).double()
                        else:
                            z_pen = 0.5 * z_v * z_v
                            z_d = z_s
                            z_dd = z_act.double()
                        obj_f = obj_f + z_pen.sum(-1)
                        if self._use_cuda_f32_gemm and Azal32 is not None:
                            gf = gf + (Aza32.transpose(1, 2) @ z_d.float().unsqueeze(-1)).squeeze(-1).double()
                            if need_hess and Hf is not None:
                                Aq32 = Aza32 * z_dd.float()[:, :, None]
                                Hf = Hf + (Aq32.transpose(1, 2) @ Aq32).double()
                        else:
                            gf = gf + (Aza.transpose(1, 2) @ z_d.unsqueeze(-1)).squeeze(-1)
                            if need_hess and Hf is not None:
                                Aq = Aza * z_dd[:, :, None]
                                Hf = Hf + Aq.transpose(1, 2) @ Aq
                    loa, hia, dma = loal[ia], hial[ia], dmal[ia]
                    vx = xa + lxa / rx_w
                    rx = vx - torch.minimum(torch.maximum(vx, loa), hia)
                    ax = (vx < loa) | (vx > hia)
                    dxa = xa @ D_t
                    vd = dxa + lda / rd_w
                    rd = vd - torch.minimum(torch.maximum(vd, -dma), dma)
                    ad = (vd < -dma) | (vd > dma)
                    Lv = obj_f + 0.5 * ((rx_w * rx * rx).sum(-1) + (rd_w * rd * rd).sum(-1))
                    gL = gf + rx_w * rx + (rd_w * rd) @ D
                    return Lv, gL, Hf, gf, dxa, rx, rd, ax, ad

                total_al_iters = self.qp_iters + self.qp_retry_iters
                prim_snap_al = False
                for out_it in range(total_al_iters):
                    if act_al.numel() == 0:
                        break
                    if out_it == self.qp_iters:
                        p_done_al = done_al.clone()
                        prim_snap_al = True
                        ret_al[act_al] = True

                    # Inner exact Semismooth Newton solve of min_X L_rho(X)
                    sub = act_al
                    for _inn in range(20):
                        if sub.numel() == 0:
                            break
                        xs, rxs, rds, lxs, lds = xc_al[sub], rho_x_n[sub], rho_d_n[sub], lx_n[sub], ld_n[sub]
                        L0, gL0, Hf0, gf0, _, _, _, ax0, ad0 = _al_eval_diag(
                            sub, xs, rxs, rds, lxs, lds, need_hess=True
                        )
                        assert Hf0 is not None
                        in_tol = 1e-11 * (gf0.abs().amax(-1) + lxs.abs().amax(-1) + lds.abs().amax(-1) + 1.0)
                        in_ok = gL0.abs().amax(-1) <= in_tol
                        if bool(in_ok.any()):
                            keep_in = ~in_ok
                            if not bool(keep_in.any()):
                                break
                            sub = sub[keep_in]
                            xs, rxs, rds, lxs, lds = xs[keep_in], rxs[keep_in], rds[keep_in], lxs[keep_in], lds[keep_in]
                            L0, gL0, Hf0, in_tol, ax0, ad0 = (
                                L0[keep_in],
                                gL0[keep_in],
                                Hf0[keep_in],
                                in_tol[keep_in],
                                ax0[keep_in],
                                ad0[keep_in],
                            )
                        HL = (
                            Hf0
                            + torch.diag_embed(rxs * ax0.double())
                            + (D_t[None, :, :] * (rds * ad0.double())[:, None, :]) @ D[None, :, :]
                        )
                        step = -_fast_spd(HL, gL0)
                        s0 = (gL0 * step).sum(-1)
                        x1 = xs + step
                        L1, gL1 = _al_eval_diag(sub, x1, rxs, rds, lxs, lds, need_hess=False)[:2]
                        s1 = (gL1 * step).sum(-1)
                        acc1 = (gL1.abs().amax(-1) <= in_tol) | ((s1 <= 0.0) & (L1 <= L0 + 1e-13 * (L0.abs() + 1.0)))
                        x_next = x1
                        if bool((~acc1).any()):
                            ls_m = ~acc1
                            sub_ls = sub[ls_m]
                            x0_ls, d_ls = xs[ls_m], step[ls_m]
                            rxs_ls, rds_ls, lxs_ls, lds_ls = rxs[ls_m], rds[ls_m], lxs[ls_m], lds[ls_m]
                            a_br = torch.zeros(sub_ls.numel(), dtype=torch.float64, device=self.device)
                            b_br = torch.ones_like(a_br)
                            sa_br = s0[ls_m]
                            sb_br = s1[ls_m]
                            ls_done = sa_br >= 0.0
                            alpha_best = torch.where(L1[ls_m] < L0[ls_m], b_br, a_br)
                            best_L = torch.minimum(L0[ls_m], L1[ls_m])
                            tol_ls = 1e-11 * (sa_br.abs() + 1.0)
                            for ls_k in range(18):
                                if bool(ls_done.all()):
                                    break
                                denom = sb_br - sa_br
                                span = b_br - a_br
                                a_sec = torch.where(
                                    denom > 1e-15,
                                    a_br - sa_br * span / denom.clamp_min(1e-15),
                                    0.5 * (a_br + b_br),
                                )
                                al = torch.clamp(a_sec, min=a_br + 1e-12 * span, max=b_br - 1e-12 * span)
                                if ls_k % 5 == 4:
                                    al = 0.5 * (a_br + b_br)
                                La, gLa = _al_eval_diag(
                                    sub_ls, x0_ls + al[:, None] * d_ls, rxs_ls, rds_ls, lxs_ls, lds_ls, need_hess=False
                                )[:2]
                                sla = (gLa * d_ls).sum(-1)
                                imp = (~ls_done) & (La < best_L)
                                alpha_best = torch.where(imp, al, alpha_best)
                                best_L = torch.where(imp, La, best_L)
                                go_r = (~ls_done) & (sla < 0.0)
                                go_l = (~ls_done) & (sla >= 0.0)
                                a_br = torch.where(go_r, al, a_br)
                                sa_br = torch.where(go_r, sla, sa_br)
                                b_br = torch.where(go_l, al, b_br)
                                sb_br = torch.where(go_l, sla, sb_br)
                                ls_done = ls_done | (sla.abs() <= tol_ls) | ((b_br - a_br) <= 1e-13)
                            x_next = x_next.clone()
                            x_next[ls_m] = x0_ls + alpha_best[:, None] * d_ls
                        xc_al[sub] = x_next

                    # Outer dual update & exact primal-dual KKT check
                    rxa, rda = rho_x_n[act_al], rho_d_n[act_al]
                    _, _, _, gfa, dxa, rxa_r, rda_r, _, _ = _al_eval_diag(
                        act_al, xc_al[act_al], rxa, rda, lx_n[act_al], ld_n[act_al], need_hess=False
                    )
                    lx_new = rxa * rxa_r
                    ld_new = rda * rda_r
                    lx_n[act_al] = lx_new
                    ld_n[act_al] = ld_new
                    it_al[act_al] = out_it + 1

                    loa, hia, dma = loal[act_al], hial[act_al], dmal[act_al]
                    px = (xc_al[act_al] - torch.minimum(torch.maximum(xc_al[act_al], loa), hia)).abs().amax(-1)
                    pd = (dxa - torch.minimum(torch.maximum(dxa, -dma), dma)).abs().amax(-1)
                    p_res = torch.maximum(px, pd)
                    g_sc = gfa.abs().amax(-1) + lx_new.abs().amax(-1) + ld_new.abs().amax(-1) + 1.0
                    d_res = (gfa + lx_new + ld_new @ D).abs().amax(-1) / g_sc
                    kkt_r = torch.maximum(p_res, d_res)
                    kkt_al[act_al] = kkt_r
                    ok_a = kkt_r <= tol_rel_qp
                    if bool(ok_a.any()):
                        done_al[act_al[ok_a]] = True
                        keep_a = ~ok_a
                        if not bool(keep_a.any()):
                            act_al = act_al[:0]
                            break
                        act_al = act_al[keep_a]
                    rho_x_n[act_al] = torch.minimum(rho_x_n[act_al] * 10.0, rho_x_cap[act_al])
                    rho_d_n[act_al] = torch.minimum(rho_d_n[act_al] * 10.0, rho_d_cap[act_al])

                if act_al.numel() > 0:
                    rxa, rda = rho_x_n[act_al], rho_d_n[act_al]
                    _, _, _, gfa, dxa, _, _, _, _ = _al_eval_diag(
                        act_al, xc_al[act_al], rxa, rda, lx_n[act_al], ld_n[act_al], need_hess=False
                    )
                    loa, hia, dma = loal[act_al], hial[act_al], dmal[act_al]
                    px = (xc_al[act_al] - torch.minimum(torch.maximum(xc_al[act_al], loa), hia)).abs().amax(-1)
                    pd = (dxa - torch.minimum(torch.maximum(dxa, -dma), dma)).abs().amax(-1)
                    p_res = torch.maximum(px, pd)
                    g_sc = gfa.abs().amax(-1) + lx_n[act_al].abs().amax(-1) + ld_n[act_al].abs().amax(-1) + 1.0
                    d_res = (gfa + lx_n[act_al] + ld_n[act_al] @ D).abs().amax(-1) / g_sc
                    kkt_r = torch.maximum(p_res, d_res)
                    kkt_al[act_al] = kkt_r
                    ok_a = kkt_r <= tol_rel_qp
                    if bool(ok_a.any()):
                        done_al[act_al[ok_a]] = True
                if not prim_snap_al:
                    p_done_al = done_al.clone()

                conv_all[idx_al] = done_al
                pconv_all[idx_al] = p_done_al
                ret_all[idx_al] = ret_al
                iters_all[idx_al] = it_al
                res_all[idx_al] = kkt_al
                X = X.index_copy(0, idx_al, xc_al)

        self.last_qp_converged = conv_all
        self.last_qp_primary_converged = pconv_all
        self.last_qp_retried = ret_all
        self.last_qp_iters = iters_all
        self.last_qp_kkt_residual = res_all

        X = torch.minimum(torch.maximum(X, lo), hi)
        assert self.last_steady_converged is not None
        overall_conv = self.last_steady_converged & self.last_qp_converged
        unconv = ~overall_conv
        action_source = torch.zeros(B, dtype=torch.long, device=self.device)

        if bool(unconv.any()):
            if self.on_unconverged == "raise":
                bad_rows = unconv.nonzero().flatten().tolist()
                s_res = self.last_steady_kkt_residual[unconv].max().item() if self.last_steady_kkt_residual is not None else 0.0
                q_res = self.last_qp_kkt_residual[unconv].max().item() if self.last_qp_kkt_residual is not None else 0.0
                raise RuntimeError(
                    f"DMCSolver failed to reach KKT optimality on {len(bad_rows)}/{B} rows {bad_rows[:8]} "
                    f"(steady budget={self.steady_iters}+{self.steady_retry_iters}, max_kkt={s_res:.3e}; "
                    f"qp budget={self.qp_iters}+{self.qp_retry_iters}, max_kkt={q_res:.3e})"
                )
            elif self.on_unconverged == "hold":
                X = torch.where(unconv[:, None], torch.zeros_like(X), X)
                action_source = torch.where(unconv, torch.full_like(action_source, 2), action_source)
            else:
                action_source = torch.where(unconv, torch.ones_like(action_source), action_source)

        self.last_action_source = action_source

        # Audit inter-knot slew violations, post-clamped knots, and returned-plan timing executability
        # separately from QP KKT convergence (#220).
        X_qp_m = X.view(B, self.M, self.nmv)
        dX_qp_m = X_qp_m.clone()
        if self.M > 1:
            dX_qp_m[:, 1:] = X_qp_m[:, 1:] - X_qp_m[:, :-1]
        viol_pre_clamp = (dX_qp_m.abs() > d_max_exec_m + 1e-7).any(dim=(-2, -1))

        X_plan_m = X_qp_m
        if self.M > 1:
            if self.rate_constraint_mode == "box_approx":
                x_prev = X_qp_m[:, 0]
                out_knots = [x_prev]
                for mi in range(1, self.M):
                    max_d = self._mt_gaps[mi] * slew_v
                    xm_c = torch.minimum(torch.maximum(X_qp_m[:, mi], x_prev - max_d), x_prev + max_d)
                    xm_c = torch.minimum(torch.maximum(xm_c, lo_m[:, mi]), hi_m[:, mi])
                    out_knots.append(xm_c)
                    x_prev = xm_c
                X_plan_m = torch.stack(out_knots, dim=1)
            elif bool((~conv_all).any()) and self.on_unconverged == "approx":
                # Unconverged approx rows in slew_exact: project forward onto timing-executable limits
                x_prev = X_qp_m[:, 0]
                out_knots = [x_prev]
                for mi in range(1, self.M):
                    max_d = d_max_exec_m[:, mi]
                    xm_c = torch.minimum(torch.maximum(X_qp_m[:, mi], x_prev - max_d), x_prev + max_d)
                    xm_c = torch.minimum(torch.maximum(xm_c, lo_m[:, mi]), hi_m[:, mi])
                    out_knots.append(xm_c)
                    x_prev = xm_c
                X_clamped_m = torch.stack(out_knots, dim=1)
                X_plan_m = torch.where(conv_all[:, None, None], X_qp_m, X_clamped_m)

        post_clamped = (X_plan_m - X_qp_m).abs().amax(dim=-1) > 1e-9  # (B, M)
        self.last_post_clamped_knots = post_clamped
        self.last_inter_knot_slew_violated = viol_pre_clamp | post_clamped.any(dim=-1)

        X_step_chk = self.expand_plan(X_plan_m, int(self.MT[-1]) + 1)
        du_step_chk = X_step_chk.clone()
        if X_step_chk.shape[1] > 1:
            du_step_chk[:, 1:] = X_step_chk[:, 1:] - X_step_chk[:, :-1]
        self.last_plan_timing_executable = (
            torch.isfinite(X_step_chk).all(dim=(-2, -1))
            & (du_step_chk.abs() <= slew_v[:, None, :] + 1e-7).all(dim=(-2, -1))
            & ((X_plan_m >= lo_m - 1e-7) & (X_plan_m <= hi_m + 1e-7)).all(dim=(-2, -1))
        )

        if full_plan:
            feas_m = (
                torch.isfinite(X_plan_m).all(dim=(-2, -1))
                & ((X_plan_m >= lo_m - 1e-7) & (X_plan_m <= hi_m + 1e-7)).all(dim=(-2, -1))
            )
            self.last_feasible = feas_m
            return X_plan_m.to(self.dtype)
        # First move in [-slew_v, slew_v], normalized to [-1, 1] action units
        x0 = X[:, : self.nmv]
        move0 = (x0 / slew_v).clamp(-1.0, 1.0) * m64
        x0_applied = move0 * slew_v
        self.last_feasible = (
            torch.isfinite(move0).all(-1)
            & ((x0_applied >= lo_m[:, 0] - 1e-7) & (x0_applied <= hi_m[:, 0] + 1e-7)).all(-1)
        )
        return move0.to(self.dtype)

    def last_step_audit(self) -> dict[str, Any]:
        """Return a JSON-safe per-layer convergence, retry, rate-constraint, and feasibility summary for the last `solve()`."""
        if self.last_qp_converged is None or self.last_steady_converged is None:
            return {
                "called": False,
                "policy": self.on_unconverged,
                "rate_constraint_mode": self.rate_constraint_mode,
                "block_execution": self.block_execution,
                "steady_budget": [self.steady_iters, self.steady_retry_iters],
                "qp_budget": [self.qp_iters, self.qp_retry_iters],
            }
        s_conv = self.last_steady_converged
        q_conv = self.last_qp_converged
        src = self.last_action_source
        feas = self.last_feasible
        slew_viol = self.last_inter_knot_slew_violated
        clamped = self.last_post_clamped_knots
        timing_ok = self.last_plan_timing_executable
        slew_viol_cnt = int(slew_viol.sum().item()) if slew_viol is not None else 0
        clamped_cnt = int(clamped.sum().item()) if clamped is not None else 0
        timing_bad_cnt = int((~timing_ok).sum().item()) if timing_ok is not None else 0
        exact_conv = bool((s_conv & q_conv).all().item())
        return {
            "called": True,
            "n_units": int(self.B),
            "policy": self.on_unconverged,
            "rate_constraint_mode": self.rate_constraint_mode,
            "block_execution": self.block_execution,
            "steady_budget": [self.steady_iters, self.steady_retry_iters],
            "qp_budget": [self.qp_iters, self.qp_retry_iters],
            "steady_unconverged": int((~s_conv).sum().item()),
            "steady_primary_unconverged": int((~self.last_steady_primary_converged).sum().item())
            if self.last_steady_primary_converged is not None
            else 0,
            "steady_retried": int(self.last_steady_retried.sum().item()) if self.last_steady_retried is not None else 0,
            "max_steady_iters": int(self.last_steady_iters.max().item()) if self.last_steady_iters is not None else 0,
            "max_steady_kkt_residual": float(self.last_steady_kkt_residual.max().item())
            if self.last_steady_kkt_residual is not None
            else 0.0,
            "qp_unconverged": int((~q_conv).sum().item()),
            "qp_primary_unconverged": int((~self.last_qp_primary_converged).sum().item())
            if self.last_qp_primary_converged is not None
            else 0,
            "qp_retried": int(self.last_qp_retried.sum().item()) if self.last_qp_retried is not None else 0,
            "max_qp_iters": int(self.last_qp_iters.max().item()) if self.last_qp_iters is not None else 0,
            "max_qp_kkt_residual": float(self.last_qp_kkt_residual.max().item())
            if self.last_qp_kkt_residual is not None
            else 0.0,
            "any_unconverged": int((~(s_conv & q_conv)).sum().item()),
            "exact_actions": int((src == 0).sum().item()) if src is not None else int(self.B),
            "approx_actions": int((src == 1).sum().item()) if src is not None else 0,
            "fallback_actions": int((src == 2).sum().item()) if src is not None else 0,
            "infeasible_actions": int((~feas).sum().item()) if feas is not None else 0,
            "inter_knot_slew_violated": slew_viol_cnt,
            "post_clamped_knots": clamped_cnt,
            "plan_timing_inexecutable": timing_bad_cnt,
            "exact_converged": exact_conv,
            "rate_constrained_exact": bool(
                exact_conv
                and self.rate_constraint_mode == "slew_exact"
                and slew_viol_cnt == 0
                and clamped_cnt == 0
                and timing_bad_cnt == 0
            ),
        }


class SolverAuditTracker:
    """Cumulative per-episode solver audit accumulator for `DMCSolver`-backed controllers."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.unit_steps: int = 0
        self.steady_primary_unconverged: int = 0
        self.steady_retried: int = 0
        self.steady_unconverged: int = 0
        self.qp_primary_unconverged: int = 0
        self.qp_retried: int = 0
        self.qp_unconverged: int = 0
        self.any_unconverged: int = 0
        self.exact_actions: int = 0
        self.approx_actions: int = 0
        self.fallback_actions: int = 0
        self.infeasible_actions: int = 0
        self.inter_knot_slew_violated: int = 0
        self.post_clamped_knots: int = 0
        self.plan_timing_inexecutable: int = 0
        self.max_steady_iters_used: int = 0
        self.max_qp_iters_used: int = 0
        self.max_steady_kkt_residual: float = 0.0
        self.max_qp_kkt_residual: float = 0.0
        self.policy: str = "approx"
        self.rate_constraint_mode: str = "box_approx"
        self.block_execution: str = "zoh"
        self.steady_budget: list[int] = [6, 18]
        self.qp_budget: list[int] = [8, 16]
        self._per_unit_unconv: Optional[list[int]] = None

    def record(self, solver: DMCSolver) -> None:
        if solver.last_qp_converged is None or solver.last_steady_converged is None:
            return
        B = int(solver.B)
        s_conv = solver.last_steady_converged
        q_conv = solver.last_qp_converged
        both_bad = ~(s_conv & q_conv)
        self.unit_steps += B
        self.steady_unconverged += int((~s_conv).sum().item())
        self.qp_unconverged += int((~q_conv).sum().item())
        self.any_unconverged += int(both_bad.sum().item())
        if solver.last_steady_primary_converged is not None:
            self.steady_primary_unconverged += int((~solver.last_steady_primary_converged).sum().item())
        if solver.last_steady_retried is not None:
            self.steady_retried += int(solver.last_steady_retried.sum().item())
        if solver.last_qp_primary_converged is not None:
            self.qp_primary_unconverged += int((~solver.last_qp_primary_converged).sum().item())
        if solver.last_qp_retried is not None:
            self.qp_retried += int(solver.last_qp_retried.sum().item())
        if solver.last_steady_iters is not None and solver.last_steady_iters.numel() > 0:
            self.max_steady_iters_used = max(self.max_steady_iters_used, int(solver.last_steady_iters.max().item()))
        if solver.last_qp_iters is not None and solver.last_qp_iters.numel() > 0:
            self.max_qp_iters_used = max(self.max_qp_iters_used, int(solver.last_qp_iters.max().item()))
        if solver.last_steady_kkt_residual is not None and solver.last_steady_kkt_residual.numel() > 0:
            v = float(solver.last_steady_kkt_residual.max().item())
            if math.isfinite(v):
                self.max_steady_kkt_residual = max(self.max_steady_kkt_residual, v)
        if solver.last_qp_kkt_residual is not None and solver.last_qp_kkt_residual.numel() > 0:
            v = float(solver.last_qp_kkt_residual.max().item())
            if math.isfinite(v):
                self.max_qp_kkt_residual = max(self.max_qp_kkt_residual, v)
        if solver.last_action_source is not None:
            src = solver.last_action_source
            self.exact_actions += int((src == 0).sum().item())
            self.approx_actions += int((src == 1).sum().item())
            self.fallback_actions += int((src == 2).sum().item())
        else:
            self.exact_actions += B
        if solver.last_feasible is not None:
            self.infeasible_actions += int((~solver.last_feasible).sum().item())
        if solver.last_inter_knot_slew_violated is not None:
            self.inter_knot_slew_violated += int(solver.last_inter_knot_slew_violated.sum().item())
        if solver.last_post_clamped_knots is not None:
            self.post_clamped_knots += int(solver.last_post_clamped_knots.sum().item())
        if solver.last_plan_timing_executable is not None:
            self.plan_timing_inexecutable += int((~solver.last_plan_timing_executable).sum().item())
        self.policy = str(solver.on_unconverged)
        self.rate_constraint_mode = str(solver.rate_constraint_mode)
        self.block_execution = str(solver.block_execution)
        self.steady_budget = [int(solver.steady_iters), int(solver.steady_retry_iters)]
        self.qp_budget = [int(solver.qp_iters), int(solver.qp_retry_iters)]
        if self._per_unit_unconv is None or len(self._per_unit_unconv) != B:
            self._per_unit_unconv = [0] * B
        if bool(both_bad.any()):
            for idx in both_bad.nonzero().flatten().tolist():
                self._per_unit_unconv[idx] += 1

    def summary(self) -> dict[str, Any]:
        return {
            "solver_version": "dmc-kkt-v2",
            "policy": self.policy,
            "rate_constraint_mode": self.rate_constraint_mode,
            "block_execution": self.block_execution,
            "steady_budget": list(self.steady_budget),
            "qp_budget": list(self.qp_budget),
            "unit_steps": int(self.unit_steps),
            "steady_primary_unconverged": int(self.steady_primary_unconverged),
            "steady_retried": int(self.steady_retried),
            "steady_unconverged": int(self.steady_unconverged),
            "qp_primary_unconverged": int(self.qp_primary_unconverged),
            "qp_retried": int(self.qp_retried),
            "qp_unconverged": int(self.qp_unconverged),
            "any_unconverged": int(self.any_unconverged),
            "exact_actions": int(self.exact_actions),
            "approx_actions": int(self.approx_actions),
            "fallback_actions": int(self.fallback_actions),
            "infeasible_actions": int(self.infeasible_actions),
            "inter_knot_slew_violated": int(self.inter_knot_slew_violated),
            "post_clamped_knots": int(self.post_clamped_knots),
            "plan_timing_inexecutable": int(self.plan_timing_inexecutable),
            "max_steady_iters_used": int(self.max_steady_iters_used),
            "max_qp_iters_used": int(self.max_qp_iters_used),
            "max_steady_kkt_residual": float(self.max_steady_kkt_residual),
            "max_qp_kkt_residual": float(self.max_qp_kkt_residual),
            "exact_converged": bool(self.any_unconverged == 0),
            "rate_constrained_exact": bool(
                self.any_unconverged == 0
                and self.rate_constraint_mode == "slew_exact"
                and self.inter_knot_slew_violated == 0
                and self.post_clamped_knots == 0
                and self.plan_timing_inexecutable == 0
            ),
            "per_unit_unconverged": list(self._per_unit_unconv) if self._per_unit_unconv is not None else [],
        }
