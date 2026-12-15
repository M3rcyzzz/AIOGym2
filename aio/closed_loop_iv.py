"""Opt-in offline closed-loop exogenous instrument & authority-boundary diagnostics (`aio.closed_loop_iv`, #374).

STRICT SCOPE & DEPLOYMENT BOUNDARY:
  - Offline diagnostic / simulator-verification utility ONLY; NEVER called inside pure-neural deploy
    inference (`AIOM2Controller` / `AIOM3Controller` deploy forward remains 100% pure neural, zero formulas).
  - Keeps `PhysSecondMomentCache` (`aio.m3_net`) completely untouched: realized second moments `C_xy = U^T U`
    measure observational excitation under the historical loop, whereas `ExogenousInstrumentCache` tracks
    strictly separated exogenous-instrument cross-moments (`Z_Z = Z^T Z`, `Z_U = Z^T U`, `Z_Y = Z^T Y`,
    `U_U = U^T U`) together with inner-loop authority-switch boundaries (`authority_epoch`) and instrument
    exogeneity certification (`accepted & ~direct_cv_path`).
  - Separates two distinct questions:
      1. `query_regime = "fixed_feedback"`: net response to an exogenous reference while historical
         inner-loop ownership/gain remains unchanged.
      2. `query_regime = "interventional"`: open-loop / post-takeover plant gain along a query direction
         in executed-actuator space, evaluated via instrument-whitened 2SLS `A = (Z^T Z)_+^{-1/2} (Z^T U)`
         (invariant to non-singular instrument rescaling). Identifiable ONLY when exogenous instruments are
         certified (`exog_certified`), span `query_dir` with non-trivial whitened singular value and
         dimensionless first-stage `iv_efficiency = (q^T (U^T U)^+ q) / (q^T (U^T P_Z U)^+ q) in (0, 1]`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch


_FP64_EPS: float = float(torch.finfo(torch.float64).eps)


@dataclass
class ExogenousInstrumentCache:
    """Per-unit FP64 exogenous-instrument cross-moment cache separated from `PhysSecondMomentCache` (#374).

    Shapes (for batch size `B`, `ncv` CVs, `nmv` MVs, `fir_lags = L`, `D = L * nmv`):
      - `Z_U`: `(B, D, D)` FP64 cross-moment `sum_t z_phi(t) u_phi(t)^T` (instrument × realized actuator).
      - `Z_Y`: `(B, D, ncv)` FP64 cross-moment `sum_t z_phi(t) dy(t)^T` (instrument × CV increment).
      - `Z_Z`: `(B, D, D)` FP64 instrument Gram `sum_t z_phi(t) z_phi(t)^T` on the exact `iv_ok` row set.
      - `U_U`: `(B, D, D)` FP64 realized actuator Gram `sum_t u_phi(t) u_phi(t)^T` on the exact `iv_ok` row set.
      - `Z_Y_net`: `(B, D, ncv)` FP64 fixed-feedback net-response cross-moment (reset on authority switch).
      - `Z_Z_net`: `(B, D, D)` FP64 fixed-feedback instrument Gram (reset on authority switch).
      - `R_ZU`, `R_ZY`, `R_ZZ`: conservative FP64 accumulation rounding envelopes matching `Z_U`, `Z_Y`, `Z_Z`.
      - `authority_epoch`: `(B,)` int64 incremented on any inner-loop mode/ownership/gain change.
      - `active_authority_id`: `(B,)` int64 last observed inner-loop authority/mode identifier.
      - `has_authority`: `(B,)` bool whether an initial authority ID has been anchored.
      - `exog_certified`: `(B,)` bool True iff NO nonzero accepted instrument step flagged `direct_cv_path`.
      - `direct_path_violated`: `(B,)` bool True if any nonzero accepted instrument step flagged `direct_cv_path`.
      - `z_ring`, `u_ring`: `(B, L, nmv)` FP64 lag stacks separating multi-lag delays cleanly.
      - `z_ring_valid`, `u_ring_valid`: `(B, L)` bool masks for open-loop IV rows.
      - `z_net_ring_valid`: `(B, L)` bool mask reset on authority switch so multi-lag fixed-feedback rows never
        bleed pre-switch lags across an inner-loop mode/gain change.
      - `n_iv_rows`: `(B,)` int64 count of complete instrument-actuator-CV rows ingested.
      - `n_net_rows`: `(B,)` int64 count of fixed-feedback rows ingested in the current `authority_epoch`.
      - `fir_lags`: int (`L >= 1`).
    """

    Z_U: torch.Tensor
    Z_Y: torch.Tensor
    Z_Z: torch.Tensor
    U_U: torch.Tensor
    Z_Y_net: torch.Tensor
    Z_Z_net: torch.Tensor
    R_ZU: torch.Tensor
    R_ZY: torch.Tensor
    R_ZZ: torch.Tensor
    authority_epoch: torch.Tensor
    active_authority_id: torch.Tensor
    has_authority: torch.Tensor
    exog_certified: torch.Tensor
    direct_path_violated: torch.Tensor
    z_ring: torch.Tensor
    u_ring: torch.Tensor
    z_ring_valid: torch.Tensor
    u_ring_valid: torch.Tensor
    z_net_ring_valid: torch.Tensor
    n_iv_rows: torch.Tensor
    n_net_rows: torch.Tensor
    fir_lags: int = 1

    def clone(self) -> ExogenousInstrumentCache:
        return ExogenousInstrumentCache(
            Z_U=self.Z_U.detach().clone(),
            Z_Y=self.Z_Y.detach().clone(),
            Z_Z=self.Z_Z.detach().clone(),
            U_U=self.U_U.detach().clone(),
            Z_Y_net=self.Z_Y_net.detach().clone(),
            Z_Z_net=self.Z_Z_net.detach().clone(),
            R_ZU=self.R_ZU.detach().clone(),
            R_ZY=self.R_ZY.detach().clone(),
            R_ZZ=self.R_ZZ.detach().clone(),
            authority_epoch=self.authority_epoch.detach().clone(),
            active_authority_id=self.active_authority_id.detach().clone(),
            has_authority=self.has_authority.detach().clone(),
            exog_certified=self.exog_certified.detach().clone(),
            direct_path_violated=self.direct_path_violated.detach().clone(),
            z_ring=self.z_ring.detach().clone(),
            u_ring=self.u_ring.detach().clone(),
            z_ring_valid=self.z_ring_valid.detach().clone(),
            u_ring_valid=self.u_ring_valid.detach().clone(),
            z_net_ring_valid=self.z_net_ring_valid.detach().clone(),
            n_iv_rows=self.n_iv_rows.detach().clone(),
            n_net_rows=self.n_net_rows.detach().clone(),
            fir_lags=int(self.fir_lags),
        )


def init_exogenous_iv_cache(
    B: int,
    ncv: int,
    nmv: int,
    *,
    fir_lags: int = 1,
    device: torch.device | str = "cpu",
) -> ExogenousInstrumentCache:
    """Initialize a zeroed FP64 `ExogenousInstrumentCache`."""
    L = max(1, int(fir_lags))
    D = L * int(nmv)
    dev = torch.device(device)
    return ExogenousInstrumentCache(
        Z_U=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        Z_Y=torch.zeros((B, D, ncv), device=dev, dtype=torch.float64),
        Z_Z=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        U_U=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        Z_Y_net=torch.zeros((B, D, ncv), device=dev, dtype=torch.float64),
        Z_Z_net=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        R_ZU=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        R_ZY=torch.zeros((B, D, ncv), device=dev, dtype=torch.float64),
        R_ZZ=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        authority_epoch=torch.zeros((B,), device=dev, dtype=torch.long),
        active_authority_id=torch.zeros((B,), device=dev, dtype=torch.long),
        has_authority=torch.zeros((B,), device=dev, dtype=torch.bool),
        exog_certified=torch.ones((B,), device=dev, dtype=torch.bool),
        direct_path_violated=torch.zeros((B,), device=dev, dtype=torch.bool),
        z_ring=torch.zeros((B, L, nmv), device=dev, dtype=torch.float64),
        u_ring=torch.zeros((B, L, nmv), device=dev, dtype=torch.float64),
        z_ring_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        u_ring_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        z_net_ring_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        n_iv_rows=torch.zeros((B,), device=dev, dtype=torch.long),
        n_net_rows=torch.zeros((B,), device=dev, dtype=torch.long),
        fir_lags=L,
    )


def update_exogenous_iv_step(
    cache: ExogenousInstrumentCache,
    *,
    dz_exog: torch.Tensor,
    du_real: torch.Tensor,
    dy_meas: torch.Tensor,
    z_accepted: Optional[torch.Tensor] = None,
    direct_cv_path: Optional[torch.Tensor] = None,
    authority_id: Optional[torch.Tensor] = None,
    u_valid: Optional[torch.Tensor] = None,
    y_valid: Optional[torch.Tensor] = None,
    reset_iv: Optional[torch.Tensor] = None,
) -> ExogenousInstrumentCache:
    """Ingest one synchronous increment `(dz_exog, du_real, dy_meas)` into `ExogenousInstrumentCache` (#374).

    Rules:
      - Unaccepted reference requests (`z_accepted == False`) are zeroed in `dz_exog` (never treated as
        executed exogenous instruments).
      - Any nonzero accepted instrument channel with `direct_cv_path == True` (reference directly disturbs
        load/CV outside the actuator path) marks `direct_path_violated[b] = True` and revokes
        `exog_certified[b]`.
      - Changing `authority_id[b]` (inner-loop gain/mode/ownership switch) increments `authority_epoch[b]`
        and resets fixed-feedback net-response accumulators (`Z_Z_net`, `Z_Y_net`, `n_net_rows`, AND
        `z_net_ring_valid`) so multi-lag net estimates never bleed across an authority switch, while
        preserving open-loop interventional IV accumulators (`Z_U`, `Z_Y`, `Z_Z`, `U_U`) unless `reset_iv[b]`
        is True.
      - Multi-lag stacks (`fir_lags > 1`) align lagged instruments `z_phi` and lagged realized moves `u_phi`
        explicitly instead of conflating dynamic lags with same-step static equations.
    """
    dev = cache.Z_U.device
    B, L, nmv = cache.z_ring.shape
    ncv = int(cache.Z_Y.shape[-1])
    D = L * nmv

    dz = dz_exog.detach().to(device=dev, dtype=torch.float64).reshape(B, nmv)
    du = du_real.detach().to(device=dev, dtype=torch.float64).reshape(B, nmv)
    dy = dy_meas.detach().to(device=dev, dtype=torch.float64).reshape(B, ncv)

    if z_accepted is not None:
        z_acc = z_accepted.detach().to(device=dev) > 0.5
        if z_acc.ndim == 1:
            z_acc = z_acc[:, None].expand(B, nmv)
        else:
            z_acc = z_acc.reshape(B, nmv)
    else:
        z_acc = torch.ones((B, nmv), device=dev, dtype=torch.bool)

    if direct_cv_path is not None:
        dcp = direct_cv_path.detach().to(device=dev) > 0.5
        if dcp.ndim == 0:
            dcp = dcp.reshape(1, 1).expand(B, nmv)
        elif dcp.ndim == 1:
            dcp = dcp[:, None].expand(B, nmv)
        else:
            dcp = dcp.reshape(B, nmv)
    else:
        dcp = torch.zeros((B, nmv), device=dev, dtype=torch.bool)

    if u_valid is not None:
        uv = u_valid.detach().to(device=dev) > 0.5
        if uv.ndim == 1 and uv.shape[0] == B:
            uv_b = uv
        else:
            uv_b = uv.reshape(B, nmv).all(dim=-1)
    else:
        uv_b = torch.ones((B,), device=dev, dtype=torch.bool)

    if y_valid is not None:
        yv = y_valid.detach().to(device=dev) > 0.5
        if yv.ndim == 1 and yv.shape[0] == B:
            yv_b = yv
        else:
            yv_b = yv.reshape(B, ncv).all(dim=-1)
    else:
        yv_b = torch.ones((B,), device=dev, dtype=torch.bool)

    if reset_iv is not None:
        r_iv = (reset_iv.detach().to(device=dev) > 0.5).reshape(B)
    else:
        r_iv = torch.zeros((B,), device=dev, dtype=torch.bool)

    # Authority-switch detection: changing inner-loop mode/gain invalidates stale fixed-feedback net moments
    if authority_id is not None:
        aid = authority_id.detach().to(device=dev, dtype=torch.long).reshape(B)
        auth_sw = cache.has_authority & (aid != cache.active_authority_id)
        next_has_auth = torch.ones((B,), device=dev, dtype=torch.bool)
        next_auth_id = aid
    else:
        auth_sw = torch.zeros((B,), device=dev, dtype=torch.bool)
        next_has_auth = cache.has_authority.detach().clone()
        next_auth_id = cache.active_authority_id.detach().clone()

    next_auth_epoch = cache.authority_epoch + (auth_sw | r_iv).long()
    reset_net = auth_sw | r_iv

    z_fin = torch.isfinite(dz)
    u_fin = torch.isfinite(du).all(dim=-1)
    y_fin = torch.isfinite(dy).all(dim=-1)
    dz_clean = torch.where(z_acc & z_fin, dz, torch.zeros_like(dz))
    du_clean = torch.where(torch.isfinite(du), du, torch.zeros_like(du))
    dy_clean = torch.where(torch.isfinite(dy), dy, torch.zeros_like(dy))

    step_z_ok = z_fin.all(dim=-1)
    step_u_ok = uv_b & u_fin
    step_y_ok = yv_b & y_fin

    # Violation iff a nonzero accepted instrument channel carries a direct CV/load coupling path
    step_dcp_bad = (dcp & z_acc & (dz_clean.abs() > 0.0)).any(dim=-1)
    base_dcp_viol = torch.where(r_iv, torch.zeros_like(cache.direct_path_violated), cache.direct_path_violated)
    next_dcp_viol = base_dcp_viol | step_dcp_bad
    base_cert = torch.where(r_iv, torch.ones_like(cache.exog_certified), cache.exog_certified)
    next_cert = base_cert & (~next_dcp_viol)

    base_z_ring = torch.where(r_iv[:, None, None], torch.zeros_like(cache.z_ring), cache.z_ring)
    base_u_ring = torch.where(r_iv[:, None, None], torch.zeros_like(cache.u_ring), cache.u_ring)
    base_z_rv = torch.where(r_iv[:, None], torch.zeros_like(cache.z_ring_valid), cache.z_ring_valid)
    base_u_rv = torch.where(r_iv[:, None], torch.zeros_like(cache.u_ring_valid), cache.u_ring_valid)
    base_z_net_rv = torch.where(reset_net[:, None], torch.zeros_like(cache.z_net_ring_valid), cache.z_net_ring_valid)

    if L == 1:
        new_z_ring = dz_clean[:, None, :]
        new_u_ring = du_clean[:, None, :]
        new_z_rv = step_z_ok[:, None]
        new_u_rv = step_u_ok[:, None]
        new_z_net_rv = step_z_ok[:, None]
    else:
        new_z_ring = torch.cat((dz_clean[:, None, :], base_z_ring[:, :-1, :]), dim=1)
        new_u_ring = torch.cat((du_clean[:, None, :], base_u_ring[:, :-1, :]), dim=1)
        new_z_rv = torch.cat((step_z_ok[:, None], base_z_rv[:, :-1]), dim=1)
        new_u_rv = torch.cat((step_u_ok[:, None], base_u_rv[:, :-1]), dim=1)
        new_z_net_rv = torch.cat((step_z_ok[:, None], base_z_net_rv[:, :-1]), dim=1)

    z_phi = new_z_ring.reshape(B, D)
    u_phi = new_u_ring.reshape(B, D)
    iv_ok = new_z_rv.all(dim=-1) & new_u_rv.all(dim=-1) & step_y_ok
    net_ok = new_z_net_rv.all(dim=-1) & step_y_ok

    w_iv = iv_ok.to(dtype=torch.float64)
    w_net = net_ok.to(dtype=torch.float64)

    zu_term = w_iv[:, None, None] * (z_phi[:, :, None] * u_phi[:, None, :])
    zy_term = w_iv[:, None, None] * (z_phi[:, :, None] * dy_clean[:, None, :])
    zz_term = w_iv[:, None, None] * (z_phi[:, :, None] * z_phi[:, None, :])
    uu_term = w_iv[:, None, None] * (u_phi[:, :, None] * u_phi[:, None, :])

    base_ZU = torch.where(r_iv[:, None, None], torch.zeros_like(cache.Z_U), cache.Z_U)
    base_ZY = torch.where(r_iv[:, None, None], torch.zeros_like(cache.Z_Y), cache.Z_Y)
    base_ZZ = torch.where(r_iv[:, None, None], torch.zeros_like(cache.Z_Z), cache.Z_Z)
    base_UU = torch.where(r_iv[:, None, None], torch.zeros_like(cache.U_U), cache.U_U)
    base_RZU = torch.where(r_iv[:, None, None], torch.zeros_like(cache.R_ZU), cache.R_ZU)
    base_RZY = torch.where(r_iv[:, None, None], torch.zeros_like(cache.R_ZY), cache.R_ZY)
    base_RZZ = torch.where(r_iv[:, None, None], torch.zeros_like(cache.R_ZZ), cache.R_ZZ)
    base_niv = torch.where(r_iv, torch.zeros_like(cache.n_iv_rows), cache.n_iv_rows)

    next_ZU = base_ZU + zu_term
    next_ZY = base_ZY + zy_term
    next_ZZ = base_ZZ + zz_term
    next_UU = base_UU + uu_term
    # Conservative Higham-style entrywise FP64 rounding envelopes
    next_RZU = base_RZU + _FP64_EPS * (next_ZU.abs() + zu_term.abs())
    next_RZY = base_RZY + _FP64_EPS * (next_ZY.abs() + zy_term.abs())
    next_RZZ = base_RZZ + _FP64_EPS * (next_ZZ.abs() + zz_term.abs())
    next_niv = base_niv + iv_ok.long()

    base_ZZ_net = torch.where(reset_net[:, None, None], torch.zeros_like(cache.Z_Z_net), cache.Z_Z_net)
    base_ZY_net = torch.where(reset_net[:, None, None], torch.zeros_like(cache.Z_Y_net), cache.Z_Y_net)
    base_nnet = torch.where(reset_net, torch.zeros_like(cache.n_net_rows), cache.n_net_rows)
    next_ZZ_net = base_ZZ_net + w_net[:, None, None] * (z_phi[:, :, None] * z_phi[:, None, :])
    next_ZY_net = base_ZY_net + w_net[:, None, None] * (z_phi[:, :, None] * dy_clean[:, None, :])
    next_nnet = base_nnet + net_ok.long()

    return ExogenousInstrumentCache(
        Z_U=next_ZU,
        Z_Y=next_ZY,
        Z_Z=next_ZZ,
        U_U=next_UU,
        Z_Y_net=next_ZY_net,
        Z_Z_net=next_ZZ_net,
        R_ZU=next_RZU,
        R_ZY=next_RZY,
        R_ZZ=next_RZZ,
        authority_epoch=next_auth_epoch,
        active_authority_id=next_auth_id,
        has_authority=next_has_auth,
        exog_certified=next_cert,
        direct_path_violated=next_dcp_viol,
        z_ring=new_z_ring,
        u_ring=new_u_ring,
        z_ring_valid=new_z_rv,
        u_ring_valid=new_u_rv,
        z_net_ring_valid=new_z_net_rv,
        n_iv_rows=next_niv,
        n_net_rows=next_nnet,
        fir_lags=L,
    )


def diagnose_interventional_support(
    cache: ExogenousInstrumentCache,
    query_dir: torch.Tensor,
    *,
    cv_idx: int = 0,
    query_regime: Literal["interventional", "fixed_feedback"] = "interventional",
    prior_center: Optional[torch.Tensor] = None,
    prior_radius: float = 4.0,
    sigma_proj: float = 0.0,
    min_sigma: float = 1e-6,
    min_iv_efficiency: float = 1e-8,
    expected_authority_epoch: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Evaluate identifiability, point estimate, & sensitivity for `"interventional"` or `"fixed_feedback"` (#374).

    - `"interventional"`:
        1. Requires `exog_certified == True` (zero nonzero `direct_cv_path` violations) and matching
           `expected_authority_epoch` when supplied.
        2. Whitens instruments via eigendecomposition of `Z_Z = Z^T Z` to form the instrument-scale-invariant
           projected actuator operator `A = (Z^T Z)_+^{-1/2} (Z^T U)` and RHS `b_rhs = (Z^T Z)_+^{-1/2} (Z^T Y)`.
        3. Checks whether `query_dir` lies in `row(A)` with whitened effective singular value `> min_sigma`
           (after propagating FP64 rounding envelopes `R_ZU`, `R_ZZ`) AND dimensionless directional first-stage
           efficiency `iv_efficiency = (q^T (U^T U)^+ q) / (q^T (U^T P_Z U)^+ q) >= min_iv_efficiency`.
        4. When identifiable, returns exact 2SLS estimate `est = w_iv^T b_rhs`, disturbance amplification norm
           `iv_gain_norm = ||w_iv||_2`, and finite-sample interval `[iv_lo, iv_hi] = est +/- iv_gain_norm * sigma_proj`
           (intersected with prior `[prior_lo, prior_hi]` when `sigma_proj > 0` or reported directly).
           When unidentifiable, retains the un-narrowed prior interval `[prior_lo, prior_hi]`.
    - `"fixed_feedback"`:
        Estimates net response along `query_dir` in exogenous-reference space from `Z_Z_net` and `Z_Y_net`,
        requiring matching `expected_authority_epoch` when supplied.
    """
    dev = cache.Z_U.device
    B, D, _ = cache.Z_U.shape
    q = query_dir.detach().to(device=dev, dtype=torch.float64)
    if q.ndim == 1:
        q = q[None, :].expand(B, D)
    else:
        q = q.reshape(B, D)
    if prior_center is not None:
        h0 = prior_center.detach().to(device=dev, dtype=torch.float64)
        if h0.ndim == 1:
            h0 = h0[None, :].expand(B, D)
        else:
            h0 = h0.reshape(B, D)
    else:
        h0 = torch.zeros((B, D), device=dev, dtype=torch.float64)

    q_norm = torch.linalg.norm(q, dim=-1)
    prior_proj = (h0 * q).sum(dim=-1)
    prior_lo = prior_proj - float(prior_radius) * q_norm
    prior_hi = prior_proj + float(prior_radius) * q_norm
    sig_p = max(0.0, float(sigma_proj))

    ident = torch.zeros((B,), device=dev, dtype=torch.bool)
    est = prior_proj.clone()
    iv_lo = prior_lo.clone()
    iv_hi = prior_hi.clone()
    iv_gain_norm = torch.full((B,), float("inf"), device=dev, dtype=torch.float64)
    iv_efficiency = torch.zeros((B,), device=dev, dtype=torch.float64)
    sigma_min_eff = torch.zeros((B,), device=dev, dtype=torch.float64)
    support_resid = torch.ones((B,), device=dev, dtype=torch.float64)
    reasons: list[str] = []

    for b in range(B):
        if expected_authority_epoch is not None:
            exp_e = int(expected_authority_epoch.reshape(-1)[b if expected_authority_epoch.numel() > 1 else 0].item())
            if int(cache.authority_epoch[b].item()) != exp_e:
                reasons.append("authority_epoch_mismatch")
                continue

        if not bool(cache.exog_certified[b].item()):
            reasons.append("direct_cv_path_violation" if bool(cache.direct_path_violated[b].item()) else "exog_unverified")
            continue

        qb = q[b]
        qn = float(q_norm[b].item())
        if qn <= 0.0:
            ident[b] = True
            est[b] = 0.0
            iv_lo[b] = 0.0
            iv_hi[b] = 0.0
            iv_gain_norm[b] = 0.0
            iv_efficiency[b] = 1.0
            support_resid[b] = 0.0
            sigma_min_eff[b] = 0.0
            reasons.append("ok_zero_query")
            continue

        if query_regime == "interventional":
            G_z = 0.5 * (cache.Z_Z[b] + cache.Z_Z[b].T)
            diag_z = torch.diagonal(G_z).clamp_min(0.0)
            r_zz_diag = torch.diagonal(cache.R_ZZ[b]).abs()
            act_z = diag_z > torch.clamp(r_zz_diag, min=1e-30)
            if not bool(act_z.any().item()):
                reasons.append("no_exogenous_support")
                continue

            # Jacobi correlation pre-equilibration: 100% invariant to arbitrary per-channel Z unit scaling!
            d_z = diag_z[act_z].sqrt()  # (p,)
            inv_d_z = d_z.reciprocal()  # (p,)
            G_z_act = G_z[act_z][:, act_z]
            R_z_corr = (inv_d_z[:, None] * G_z_act) * inv_d_z[None, :]
            R_z_corr = 0.5 * (R_z_corr + R_z_corr.T)
            R_zz_scaled = (inv_d_z[:, None] * cache.R_ZZ[b][act_z][:, act_z]) * inv_d_z[None, :]
            r_zz_corr = float(torch.linalg.norm(R_zz_scaled).item())

            evals_z, evecs_z = torch.linalg.eigh(R_z_corr)
            z_max = float(evals_z.max().item()) if evals_z.numel() > 0 else 0.0
            z_tol = max(r_zz_corr, 1e-12 * max(z_max, 0.0), 1e-30)
            keep_z = evals_z > z_tol
            if not bool(keep_z.any().item()):
                reasons.append("no_exogenous_support")
                continue

            lam_z = evals_z[keep_z]
            Q_z = evecs_z[:, keep_z]  # (p, r_z)
            inv_sqrt_z = lam_z.rsqrt()  # (r_z,)
            ZU_scaled = inv_d_z[:, None] * cache.Z_U[b][act_z, :]  # (p, D)
            ZY_scaled = inv_d_z * cache.Z_Y[b, act_z, int(cv_idx)]  # (p,)
            # Whitened projected actuator matrix A = (Z^T Z)_+^{-1/2} (Z^T U), strictly per-channel Z-scale invariant!
            A = inv_sqrt_z[:, None] * (Q_z.T @ ZU_scaled)  # (r_z, D)
            b_rhs = inv_sqrt_z * (Q_z.T @ ZY_scaled)  # (r_z,)

            # Conservative FP64 perturbation bound on A propagated row-wise from R_ZU and R_ZZ
            r_zu_scaled = float(torch.linalg.norm(inv_d_z[:, None] * cache.R_ZU[b][act_z, :]).item())
            lam_z_min = float(lam_z.min().item())
            r_A = (r_zu_scaled / (lam_z_min ** 0.5)) + 0.5 * (r_zz_corr / lam_z_min) * float(torch.linalg.norm(A).item())

            U_svd, S_svd, Vh_svd = torch.linalg.svd(A, full_matrices=False)
            eff_s = (S_svd - r_A).clamp_min(0.0)
            keep = eff_s > float(min_sigma)
            if not bool(keep.any().item()):
                reasons.append("no_exogenous_support")
                continue

            V_keep = Vh_svd[keep, :]  # (r, D)
            q_proj = V_keep.T @ (V_keep @ qb)
            rel_orth = float(torch.linalg.norm(qb - q_proj).item()) / qn
            support_resid[b] = rel_orth

            coeff_v = V_keep @ qb
            used = coeff_v.abs() > 1e-12 * qn
            s_dir = float(eff_s[keep][used].min().item()) if bool(used.any().item()) else 0.0
            sigma_min_eff[b] = s_dir

            if rel_orth > 1e-6 or s_dir <= float(min_sigma):
                reasons.append("unsupported_query_direction")
                continue

            U_keep = U_svd[:, keep]
            w_iv = U_keep @ (coeff_v / S_svd[keep])
            w_norm_sq = float((w_iv * w_iv).sum().item())
            w_norm = w_norm_sq ** 0.5

            # Dimensionless directional first-stage efficiency in (0, 1]: (q^T (U^T U)^+ q) / ||w_iv||_2^2
            G_u = 0.5 * (cache.U_U[b] + cache.U_U[b].T)
            evals_u, evecs_u = torch.linalg.eigh(G_u)
            u_max = float(evals_u.max().item()) if evals_u.numel() > 0 else 0.0
            keep_u = evals_u > max(1e-12 * max(u_max, 0.0), 1e-30)
            if bool(keep_u.any().item()) and w_norm_sq > 0.0:
                proj_u = evecs_u[:, keep_u].T @ qb
                ols_var = float(((proj_u * proj_u) / evals_u[keep_u]).sum().item())
                eff_ratio = max(0.0, min(1.0, ols_var / w_norm_sq))
            else:
                eff_ratio = 0.0
            iv_efficiency[b] = eff_ratio
            iv_gain_norm[b] = w_norm

            if eff_ratio < float(min_iv_efficiency):
                reasons.append("weak_exogenous_instrument")
                continue

            val = float((w_iv * b_rhs).sum().item())
            est[b] = val
            half_w = w_norm * sig_p
            iv_lo[b] = val - half_w
            iv_hi[b] = val + half_w
            ident[b] = True
            reasons.append("ok")

        elif query_regime == "fixed_feedback":
            G_net = 0.5 * (cache.Z_Z_net[b] + cache.Z_Z_net[b].T)
            rhs = cache.Z_Y_net[b, :, int(cv_idx)]
            diag_n = torch.diagonal(G_net).clamp_min(0.0)
            act_n = diag_n > max(float(min_sigma) ** 2, 1e-30)
            if not bool(act_n.any().item()):
                reasons.append("no_exogenous_support")
                continue
            if float(torch.linalg.norm(qb[~act_n]).item()) > 1e-6 * qn:
                support_resid[b] = float(torch.linalg.norm(qb[~act_n]).item()) / qn
                reasons.append("unsupported_query_direction")
                continue

            d_n = diag_n[act_n].sqrt()
            inv_d_n = d_n.reciprocal()
            R_net = (inv_d_n[:, None] * G_net[act_n][:, act_n]) * inv_d_n[None, :]
            R_net = 0.5 * (R_net + R_net.T)
            evals_n, evecs_n = torch.linalg.eigh(R_net)
            r_net = float(_FP64_EPS * float(torch.linalg.norm(R_net).item()))
            n_max = float(evals_n.max().item()) if evals_n.numel() > 0 else 0.0
            keep = (evals_n - r_net) > max(1e-12 * max(n_max, 0.0), 1e-30)
            if not bool(keep.any().item()):
                reasons.append("no_exogenous_support")
                continue

            q_tilde = inv_d_n * qb[act_n]
            qt_norm = float(torch.linalg.norm(q_tilde).item())
            Q_keep = evecs_n[:, keep]
            coeff = Q_keep.T @ q_tilde
            q_proj = Q_keep @ coeff
            rel_orth = float(torch.linalg.norm(q_tilde - q_proj).item()) / max(qt_norm, 1e-30)
            support_resid[b] = rel_orth

            lam_k = evals_n[keep]
            w_norm = float(((coeff * coeff) / lam_k).sum().item()) ** 0.5
            s_dir = qn / max(w_norm, 1e-30)
            sigma_min_eff[b] = s_dir

            if rel_orth > 1e-6 or s_dir <= float(min_sigma):
                reasons.append("unsupported_query_direction")
                continue

            w_tilde = Q_keep @ (coeff / lam_k)
            val = float((w_tilde * (inv_d_n * rhs[act_n])).sum().item())
            est[b] = val
            iv_gain_norm[b] = w_norm
            iv_efficiency[b] = 1.0
            half_w = w_norm * sig_p
            iv_lo[b] = val - half_w
            iv_hi[b] = val + half_w
            ident[b] = True
            reasons.append("ok")
        else:
            raise ValueError(f"Unsupported query_regime={query_regime!r}")

    return {
        "query_regime": query_regime,
        "identifiable": ident,
        "estimate": est,
        "iv_lo": iv_lo,
        "iv_hi": iv_hi,
        "iv_gain_norm": iv_gain_norm,
        "iv_efficiency": iv_efficiency,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "sigma_min_eff": sigma_min_eff,
        "support_resid": support_resid,
        "exog_certified": cache.exog_certified.clone(),
        "authority_epoch": cache.authority_epoch.clone(),
        "reasons": reasons,
    }


__all__ = [
    "ExogenousInstrumentCache",
    "diagnose_interventional_support",
    "init_exogenous_iv_cache",
    "update_exogenous_iv_step",
]
