"""Opt-in offline closed-loop exogenous instrument & authority-boundary diagnostics (`aio.closed_loop_iv`, #374, #376).

STRICT SCOPE & DEPLOYMENT BOUNDARY:
  - Offline diagnostic / simulator-verification utility ONLY; NEVER called inside pure-neural deploy
    inference (`AIOM2Controller` / `AIOM3Controller` deploy forward remains 100% pure neural, zero formulas).
  - Keeps `PhysSecondMomentCache` (`aio.m3_net`) completely untouched.
  - Causal & numerical invariants (#374, #376):
      1. Intent-to-Treat exogenous assignment separation: NEVER zero or filter `assignment_z` by
         post-assignment `accepted` status (`a = 1[accepted]`). Conditioning instruments on plant-dependent
         acceptance breaks randomization and can flip the sign of both interventional and fixed-feedback
         estimates. Raw `assignment_z` drives `Z_Z / Z_U / Z_Y / Z_Z_net / Z_Y_net`, while `actual_u`
         records realized execution (so all-rejected `actual_u = 0` naturally loses support in `Z^T U`).
         Conditional-on-accepted descriptive moments (`Z_Z_acc`, `Z_Y_acc`) are tracked strictly separately.
      2. Explicit three-state disturbance bound (`sigma_proj`):
         - `None` -> `"unreported"` (never fabricates a zero-width point interval `[est, est]`; retains
           prior bounds `[prior_lo, prior_hi]` and `sign_certified = False`).
         - `0.0` -> `"zero_disturbance"` (explicitly certified noiseless, still paying `rho * ||r|| + round_err`).
         - `> 0.0` -> `"bounded"` (finite-sample projection bound `||e||_2 <= sigma_proj`).
      3. Exact physical-coordinate decomposition `q = A^T w + r` for BOTH `"interventional"` and
         `"fixed_feedback"` queries (retaining all dropped/inactive coordinates and undoing Jacobi scaling):
         - Exact support requires `||r||_2 <= 64 * eps_fp64 * ||q||_2` (never a loose `1e-6` tolerance).
         - Any nonzero residual `r` pays full prior uncertainty `prior_radius * ||r||_2` around center
           `w^T b + r^T h0`, plus conservative FP64 rounding perturbation; disjointness from prior flags
           `"assumption_conflict"`.
         - Separately reports `exact_support`, `partial_support`, `identifiable`, `sign_certified`,
           `assumption_conflict`, and `interval_status`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch


_FP64_EPS: float = float(torch.finfo(torch.float64).eps)


@dataclass
class ExogenousInstrumentCache:
    """Per-unit FP64 exogenous-instrument cross-moment cache separated from `PhysSecondMomentCache` (#374, #376).

    Shapes (for batch size `B`, `ncv` CVs, `nmv` MVs, `fir_lags = L`, `D = L * nmv`):
      - `Z_U`, `Z_Y`, `Z_Z`, `U_U`: FP64 Intent-to-Treat moments built from RAW `assignment_z` & `actual_u`.
      - `Z_Y_net`, `Z_Z_net`: FP64 fixed-feedback Intent-to-Treat moments (reset on authority switch).
      - `Z_Y_acc`, `Z_Z_acc`, `n_acc_rows`: descriptive conditional-on-accepted moments (NEVER used for
        causal interventional / ITT certification).
      - `R_ZU`, `R_ZY`, `R_ZZ`: conservative FP64 accumulation rounding envelopes matching `Z_U`, `Z_Y`, `Z_Z`.
      - `R_ZY_net`, `R_ZZ_net`: conservative FP64 accumulation rounding envelopes for fixed-feedback moments.
      - `authority_epoch`, `active_authority_id`, `has_authority`: inner-loop mode/gain switch boundaries.
      - `exog_certified`: `(B,)` bool True iff exclusion holds, randomization source is valid, and no
        unverified non-random row drops occurred.
      - `direct_path_violated`, `exclusion_unverified`, `selection_unverified`, `randomization_unverified`:
        explicit provenance / assumption failure flags.
    """

    Z_U: torch.Tensor
    Z_Y: torch.Tensor
    Z_Z: torch.Tensor
    U_U: torch.Tensor
    Z_Y_net: torch.Tensor
    Z_Z_net: torch.Tensor
    Z_Y_acc: torch.Tensor
    Z_Z_acc: torch.Tensor
    R_ZU: torch.Tensor
    R_ZY: torch.Tensor
    R_ZZ: torch.Tensor
    R_ZY_net: torch.Tensor
    R_ZZ_net: torch.Tensor
    authority_epoch: torch.Tensor
    active_authority_id: torch.Tensor
    has_authority: torch.Tensor
    exog_certified: torch.Tensor
    direct_path_violated: torch.Tensor
    exclusion_unverified: torch.Tensor
    selection_unverified: torch.Tensor
    randomization_unverified: torch.Tensor
    z_ring: torch.Tensor
    z_acc_ring: torch.Tensor
    u_ring: torch.Tensor
    z_ring_valid: torch.Tensor
    u_ring_valid: torch.Tensor
    z_net_ring_valid: torch.Tensor
    n_iv_rows: torch.Tensor
    n_net_rows: torch.Tensor
    n_acc_rows: torch.Tensor
    fir_lags: int = 1

    def clone(self) -> ExogenousInstrumentCache:
        return ExogenousInstrumentCache(
            Z_U=self.Z_U.detach().clone(),
            Z_Y=self.Z_Y.detach().clone(),
            Z_Z=self.Z_Z.detach().clone(),
            U_U=self.U_U.detach().clone(),
            Z_Y_net=self.Z_Y_net.detach().clone(),
            Z_Z_net=self.Z_Z_net.detach().clone(),
            Z_Y_acc=self.Z_Y_acc.detach().clone(),
            Z_Z_acc=self.Z_Z_acc.detach().clone(),
            R_ZU=self.R_ZU.detach().clone(),
            R_ZY=self.R_ZY.detach().clone(),
            R_ZZ=self.R_ZZ.detach().clone(),
            R_ZY_net=self.R_ZY_net.detach().clone(),
            R_ZZ_net=self.R_ZZ_net.detach().clone(),
            authority_epoch=self.authority_epoch.detach().clone(),
            active_authority_id=self.active_authority_id.detach().clone(),
            has_authority=self.has_authority.detach().clone(),
            exog_certified=self.exog_certified.detach().clone(),
            direct_path_violated=self.direct_path_violated.detach().clone(),
            exclusion_unverified=self.exclusion_unverified.detach().clone(),
            selection_unverified=self.selection_unverified.detach().clone(),
            randomization_unverified=self.randomization_unverified.detach().clone(),
            z_ring=self.z_ring.detach().clone(),
            z_acc_ring=self.z_acc_ring.detach().clone(),
            u_ring=self.u_ring.detach().clone(),
            z_ring_valid=self.z_ring_valid.detach().clone(),
            u_ring_valid=self.u_ring_valid.detach().clone(),
            z_net_ring_valid=self.z_net_ring_valid.detach().clone(),
            n_iv_rows=self.n_iv_rows.detach().clone(),
            n_net_rows=self.n_net_rows.detach().clone(),
            n_acc_rows=self.n_acc_rows.detach().clone(),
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
        Z_Y_acc=torch.zeros((B, D, ncv), device=dev, dtype=torch.float64),
        Z_Z_acc=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        R_ZU=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        R_ZY=torch.zeros((B, D, ncv), device=dev, dtype=torch.float64),
        R_ZZ=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        R_ZY_net=torch.zeros((B, D, ncv), device=dev, dtype=torch.float64),
        R_ZZ_net=torch.zeros((B, D, D), device=dev, dtype=torch.float64),
        authority_epoch=torch.zeros((B,), device=dev, dtype=torch.long),
        active_authority_id=torch.zeros((B,), device=dev, dtype=torch.long),
        has_authority=torch.zeros((B,), device=dev, dtype=torch.bool),
        exog_certified=torch.ones((B,), device=dev, dtype=torch.bool),
        direct_path_violated=torch.zeros((B,), device=dev, dtype=torch.bool),
        exclusion_unverified=torch.zeros((B,), device=dev, dtype=torch.bool),
        selection_unverified=torch.zeros((B,), device=dev, dtype=torch.bool),
        randomization_unverified=torch.zeros((B,), device=dev, dtype=torch.bool),
        z_ring=torch.zeros((B, L, nmv), device=dev, dtype=torch.float64),
        z_acc_ring=torch.zeros((B, L, nmv), device=dev, dtype=torch.float64),
        u_ring=torch.zeros((B, L, nmv), device=dev, dtype=torch.float64),
        z_ring_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        u_ring_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        z_net_ring_valid=torch.zeros((B, L), device=dev, dtype=torch.bool),
        n_iv_rows=torch.zeros((B,), device=dev, dtype=torch.long),
        n_net_rows=torch.zeros((B,), device=dev, dtype=torch.long),
        n_acc_rows=torch.zeros((B,), device=dev, dtype=torch.long),
        fir_lags=L,
    )


def update_exogenous_iv_step(
    cache: ExogenousInstrumentCache,
    *,
    assignment_z: Optional[torch.Tensor] = None,
    actual_u: Optional[torch.Tensor] = None,
    dy_meas: torch.Tensor,
    assignment_valid: Optional[torch.Tensor] = None,
    accepted: Optional[torch.Tensor] = None,
    u_valid: Optional[torch.Tensor] = None,
    y_valid: Optional[torch.Tensor] = None,
    direct_cv_path: Optional[torch.Tensor] = None,
    exclusion_status: Optional[Literal["verified", "unverified", "violated"] | torch.Tensor] = None,
    randomization_id: Optional[torch.Tensor] = None,
    exogenous_missing: bool = False,
    authority_id: Optional[torch.Tensor] = None,
    reset_iv: Optional[torch.Tensor] = None,
    # Backward-compatible aliases from #374/#375
    dz_exog: Optional[torch.Tensor] = None,
    du_real: Optional[torch.Tensor] = None,
    z_accepted: Optional[torch.Tensor] = None,
) -> ExogenousInstrumentCache:
    """Ingest one synchronous increment into `ExogenousInstrumentCache` (#374, #376).

    Key causal rules (#376):
      - Raw randomized assignment `assignment_z` (alias `dz_exog`) is ALWAYS preserved in Intent-to-Treat
        moments `Z_Z, Z_U, Z_Y, Z_Z_net, Z_Y_net`, NEVER masked/zeroed by `accepted` (alias `z_accepted`)!
      - Realized actuator execution `actual_u` (alias `du_real`) is recorded as observed (when all requests
        are rejected and `actual_u == 0`, `Z_U` naturally loses rank without corrupting `Z`).
      - Conditional-on-accepted descriptive statistics (`Z_Z_acc`, `Z_Y_acc`, `n_acc_rows`) are maintained
        strictly separately and NEVER used for causal interventional or ITT identification.
      - Dropping rows (`assignment_valid == False`, `u_valid == False`, or `y_valid == False`) revokes
        `exog_certified` (`selection_unverified = True`) unless `exogenous_missing=True` explicitly certifies
        missing-completely-at-random (MCAR) exogenous dropout.
      - Any nonzero assigned channel with `direct_cv_path == True` or `exclusion_status == "violated"` sets
        `direct_path_violated = True`; `exclusion_status == "unverified"` sets `exclusion_unverified = True`;
        `randomization_id <= 0` sets `randomization_unverified = True`. Any of these revokes `exog_certified`.
    """
    raw_z = assignment_z if assignment_z is not None else dz_exog
    raw_u = actual_u if actual_u is not None else du_real
    raw_acc = accepted if accepted is not None else z_accepted
    if raw_z is None or raw_u is None:
        raise ValueError("Must provide assignment_z (or dz_exog) and actual_u (or du_real)")

    dev = cache.Z_U.device
    B, L, nmv = cache.z_ring.shape
    ncv = int(cache.Z_Y.shape[-1])
    D = L * nmv

    dz = raw_z.detach().to(device=dev, dtype=torch.float64).reshape(B, nmv)
    du = raw_u.detach().to(device=dev, dtype=torch.float64).reshape(B, nmv)
    dy = dy_meas.detach().to(device=dev, dtype=torch.float64).reshape(B, ncv)

    if assignment_valid is not None:
        av = assignment_valid.detach().to(device=dev) > 0.5
        if av.ndim == 0:
            av_b = av.reshape(1).expand(B)
        elif av.ndim == 1 and av.shape[0] == B:
            av_b = av
        else:
            av_b = av.reshape(B, nmv).all(dim=-1)
    else:
        av_b = torch.ones((B,), device=dev, dtype=torch.bool)

    if raw_acc is not None:
        z_acc = raw_acc.detach().to(device=dev) > 0.5
        if z_acc.ndim == 0:
            z_acc = z_acc.reshape(1, 1).expand(B, nmv)
        elif z_acc.ndim == 1:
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
        if uv.ndim == 0:
            uv_b = uv.reshape(1).expand(B)
        elif uv.ndim == 1 and uv.shape[0] == B:
            uv_b = uv
        else:
            uv_b = uv.reshape(B, nmv).all(dim=-1)
    else:
        uv_b = torch.ones((B,), device=dev, dtype=torch.bool)

    if y_valid is not None:
        yv = y_valid.detach().to(device=dev) > 0.5
        if yv.ndim == 0:
            yv_b = yv.reshape(1).expand(B)
        elif yv.ndim == 1 and yv.shape[0] == B:
            yv_b = yv
        else:
            yv_b = yv.reshape(B, ncv).all(dim=-1)
    else:
        yv_b = torch.ones((B,), device=dev, dtype=torch.bool)

    if reset_iv is not None:
        r_iv = (reset_iv.detach().to(device=dev) > 0.5).reshape(B)
    else:
        r_iv = torch.zeros((B,), device=dev, dtype=torch.bool)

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
    # CRITICAL (#376 Bug A): raw randomized assignment z is NEVER zeroed by `accepted`!
    dz_raw_clean = torch.where(z_fin, dz, torch.zeros_like(dz))
    dz_acc_clean = torch.where(z_acc & z_fin, dz, torch.zeros_like(dz))
    du_clean = torch.where(torch.isfinite(du), du, torch.zeros_like(du))
    dy_clean = torch.where(torch.isfinite(dy), dy, torch.zeros_like(dy))

    step_z_ok = av_b & z_fin.all(dim=-1)
    step_u_ok = uv_b & u_fin
    step_y_ok = yv_b & y_fin

    # Provenance & exclusion checks (#376)
    step_dcp_bad = (dcp & (dz_raw_clean.abs() > 0.0)).any(dim=-1)
    step_excl_unver = torch.zeros((B,), device=dev, dtype=torch.bool)
    if exclusion_status is not None:
        if isinstance(exclusion_status, str):
            es = exclusion_status.strip().lower()
            if es == "violated":
                step_dcp_bad = torch.ones((B,), device=dev, dtype=torch.bool)
            elif es == "unverified":
                step_excl_unver = torch.ones((B,), device=dev, dtype=torch.bool)
            elif es != "verified":
                raise ValueError(f"Unsupported exclusion_status={exclusion_status!r}")
        else:
            # Tensor encoding: 1=verified, 0=unverified, -1=violated
            es_t = exclusion_status.detach().to(device=dev, dtype=torch.long).reshape(B)
            step_dcp_bad = step_dcp_bad | (es_t < 0)
            step_excl_unver = step_excl_unver | (es_t == 0)

    if randomization_id is not None:
        rid = randomization_id.detach().to(device=dev, dtype=torch.long).reshape(B)
        step_rand_unver = rid <= 0
    else:
        step_rand_unver = torch.zeros((B,), device=dev, dtype=torch.bool)

    # Non-MCAR missingness / conditional row drops revoke exogeneity certification
    row_dropped = ~(step_z_ok & step_u_ok & step_y_ok)
    step_sel_unver = row_dropped & (not bool(exogenous_missing))

    base_dcp = torch.where(r_iv, torch.zeros_like(cache.direct_path_violated), cache.direct_path_violated)
    base_excl = torch.where(r_iv, torch.zeros_like(cache.exclusion_unverified), cache.exclusion_unverified)
    base_sel = torch.where(r_iv, torch.zeros_like(cache.selection_unverified), cache.selection_unverified)
    base_rand = torch.where(r_iv, torch.zeros_like(cache.randomization_unverified), cache.randomization_unverified)
    next_dcp = base_dcp | step_dcp_bad
    next_excl = base_excl | step_excl_unver
    next_sel = base_sel | step_sel_unver
    next_rand = base_rand | step_rand_unver
    base_cert = torch.where(r_iv, torch.ones_like(cache.exog_certified), cache.exog_certified)
    next_cert = base_cert & (~next_dcp) & (~next_excl) & (~next_sel) & (~next_rand)

    base_z_ring = torch.where(r_iv[:, None, None], torch.zeros_like(cache.z_ring), cache.z_ring)
    base_z_acc_ring = torch.where(r_iv[:, None, None], torch.zeros_like(cache.z_acc_ring), cache.z_acc_ring)
    base_u_ring = torch.where(r_iv[:, None, None], torch.zeros_like(cache.u_ring), cache.u_ring)
    base_z_rv = torch.where(r_iv[:, None], torch.zeros_like(cache.z_ring_valid), cache.z_ring_valid)
    base_u_rv = torch.where(r_iv[:, None], torch.zeros_like(cache.u_ring_valid), cache.u_ring_valid)
    base_z_net_rv = torch.where(reset_net[:, None], torch.zeros_like(cache.z_net_ring_valid), cache.z_net_ring_valid)

    if L == 1:
        new_z_ring = dz_raw_clean[:, None, :]
        new_z_acc_ring = dz_acc_clean[:, None, :]
        new_u_ring = du_clean[:, None, :]
        new_z_rv = step_z_ok[:, None]
        new_u_rv = step_u_ok[:, None]
        new_z_net_rv = step_z_ok[:, None]
    else:
        new_z_ring = torch.cat((dz_raw_clean[:, None, :], base_z_ring[:, :-1, :]), dim=1)
        new_z_acc_ring = torch.cat((dz_acc_clean[:, None, :], base_z_acc_ring[:, :-1, :]), dim=1)
        new_u_ring = torch.cat((du_clean[:, None, :], base_u_ring[:, :-1, :]), dim=1)
        new_z_rv = torch.cat((step_z_ok[:, None], base_z_rv[:, :-1]), dim=1)
        new_u_rv = torch.cat((step_u_ok[:, None], base_u_rv[:, :-1]), dim=1)
        new_z_net_rv = torch.cat((step_z_ok[:, None], base_z_net_rv[:, :-1]), dim=1)

    z_phi = new_z_ring.reshape(B, D)
    z_acc_phi = new_z_acc_ring.reshape(B, D)
    u_phi = new_u_ring.reshape(B, D)
    iv_ok = new_z_rv.all(dim=-1) & new_u_rv.all(dim=-1) & step_y_ok
    net_ok = new_z_net_rv.all(dim=-1) & step_y_ok
    acc_ok = net_ok & z_acc.any(dim=-1)

    w_iv = iv_ok.to(dtype=torch.float64)
    w_net = net_ok.to(dtype=torch.float64)
    w_acc = acc_ok.to(dtype=torch.float64)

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
    next_RZU = base_RZU + _FP64_EPS * (next_ZU.abs() + zu_term.abs())
    next_RZY = base_RZY + _FP64_EPS * (next_ZY.abs() + zy_term.abs())
    next_RZZ = base_RZZ + _FP64_EPS * (next_ZZ.abs() + zz_term.abs())
    next_niv = base_niv + iv_ok.long()

    zz_net_term = w_net[:, None, None] * (z_phi[:, :, None] * z_phi[:, None, :])
    zy_net_term = w_net[:, None, None] * (z_phi[:, :, None] * dy_clean[:, None, :])
    base_ZZ_net = torch.where(reset_net[:, None, None], torch.zeros_like(cache.Z_Z_net), cache.Z_Z_net)
    base_ZY_net = torch.where(reset_net[:, None, None], torch.zeros_like(cache.Z_Y_net), cache.Z_Y_net)
    base_RZZ_net = torch.where(reset_net[:, None, None], torch.zeros_like(cache.R_ZZ_net), cache.R_ZZ_net)
    base_RZY_net = torch.where(reset_net[:, None, None], torch.zeros_like(cache.R_ZY_net), cache.R_ZY_net)
    base_nnet = torch.where(reset_net, torch.zeros_like(cache.n_net_rows), cache.n_net_rows)
    next_ZZ_net = base_ZZ_net + zz_net_term
    next_ZY_net = base_ZY_net + zy_net_term
    next_RZZ_net = base_RZZ_net + _FP64_EPS * (next_ZZ_net.abs() + zz_net_term.abs())
    next_RZY_net = base_RZY_net + _FP64_EPS * (next_ZY_net.abs() + zy_net_term.abs())
    next_nnet = base_nnet + net_ok.long()

    base_ZZ_acc = torch.where(reset_net[:, None, None], torch.zeros_like(cache.Z_Z_acc), cache.Z_Z_acc)
    base_ZY_acc = torch.where(reset_net[:, None, None], torch.zeros_like(cache.Z_Y_acc), cache.Z_Y_acc)
    base_nacc = torch.where(reset_net, torch.zeros_like(cache.n_acc_rows), cache.n_acc_rows)
    next_ZZ_acc = base_ZZ_acc + w_acc[:, None, None] * (z_acc_phi[:, :, None] * z_acc_phi[:, None, :])
    next_ZY_acc = base_ZY_acc + w_acc[:, None, None] * (z_acc_phi[:, :, None] * dy_clean[:, None, :])
    next_nacc = base_nacc + acc_ok.long()

    return ExogenousInstrumentCache(
        Z_U=next_ZU,
        Z_Y=next_ZY,
        Z_Z=next_ZZ,
        U_U=next_UU,
        Z_Y_net=next_ZY_net,
        Z_Z_net=next_ZZ_net,
        Z_Y_acc=next_ZY_acc,
        Z_Z_acc=next_ZZ_acc,
        R_ZU=next_RZU,
        R_ZY=next_RZY,
        R_ZZ=next_RZZ,
        R_ZY_net=next_RZY_net,
        R_ZZ_net=next_RZZ_net,
        authority_epoch=next_auth_epoch,
        active_authority_id=next_auth_id,
        has_authority=next_has_auth,
        exog_certified=next_cert,
        direct_path_violated=next_dcp,
        exclusion_unverified=next_excl,
        selection_unverified=next_sel,
        randomization_unverified=next_rand,
        z_ring=new_z_ring,
        z_acc_ring=new_z_acc_ring,
        u_ring=new_u_ring,
        z_ring_valid=new_z_rv,
        u_ring_valid=new_u_rv,
        z_net_ring_valid=new_z_net_rv,
        n_iv_rows=next_niv,
        n_net_rows=next_nnet,
        n_acc_rows=next_nacc,
        fir_lags=L,
    )


def _cert_failure_reason(cache: ExogenousInstrumentCache, b: int) -> str:
    if bool(cache.direct_path_violated[b].item()):
        return "direct_cv_path_violation"
    if bool(cache.exclusion_unverified[b].item()):
        return "exclusion_unverified"
    if bool(cache.selection_unverified[b].item()):
        return "unverified_row_selection"
    if bool(cache.randomization_unverified[b].item()):
        return "unregistered_randomization"
    return "exog_unverified"


def diagnose_interventional_support(
    cache: ExogenousInstrumentCache,
    query_dir: torch.Tensor,
    *,
    cv_idx: int = 0,
    query_regime: Literal["interventional", "fixed_feedback", "accepted_conditional"] = "interventional",
    prior_center: Optional[torch.Tensor] = None,
    prior_radius: float = 4.0,
    prior_scale: Optional[torch.Tensor] = None,
    sigma_proj: Optional[float] = None,
    min_sigma: float = 1e-6,
    min_iv_efficiency: float = 1e-8,
    expected_authority_epoch: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Evaluate identifiability, point estimate, & rigorous interval for causal or descriptive queries (#374, #376).

    Query regimes:
      - `"interventional"`: open-loop / post-takeover plant gain via Intent-to-Treat whitened 2SLS
        `A = (Z^T Z)_+^{-1/2} (Z^T U)` using RAW `assignment_z` (never filtered by `accepted`).
      - `"fixed_feedback"`: Intent-to-Treat net response to RAW `assignment_z` under unchanged `authority_epoch`.
      - `"accepted_conditional"`: strictly descriptive correlation conditional on `accepted == True`; ALWAYS
        returns `identifiable = False` and `sign_certified = False` because post-assignment acceptance is not
        a randomized instrument (#376).

    Disturbance bound states (`sigma_proj`):
      - `None` -> `interval_status = "unreported"`: retains prior bounds `[prior_lo, prior_hi]`, never fakes
        a zero-width point interval `[est, est]`, and keeps `sign_certified = False`.
      - `0.0` -> `interval_status = "zero_disturbance"`: explicitly noiseless, still paying `rho * ||r|| + round_err`.
      - `> 0.0` -> `interval_status = "bounded"`: pays `||w||_2 * sigma_proj + rho * ||r||_2 + round_err`.

    Physical-coordinate residual accounting (#376 Bug B):
      - Decomposes `q = A^T w + r` in ORIGINAL PHYSICAL QUERY COORDINATES (retaining all inactive/dropped
        columns and undoing Jacobi scaling).
      - `exact_support = True` ONLY when `||r||_2 <= 64 * eps_fp64 * ||q||_2` (never a loose `1e-6` cutoff).
      - Partial directions (`||r||_2 > round_tol`) ALWAYS have `exact_support = False` and `identifiable = False`,
        while still returning the honest partial-information interval centered at `w^T b + r^T h0` with half-width
        `||w||_2 * sigma_proj + prior_radius * ||r||_2 + round_err` intersected with `[prior_lo, prior_hi]`.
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

    rho = max(0.0, float(prior_radius))
    if sigma_proj is None:
        interval_status = "unreported"
        sig_p: Optional[float] = None
    else:
        sig_val = float(sigma_proj)
        if sig_val < 0.0 or not (sig_val == sig_val):
            raise ValueError(f"sigma_proj must be None or non-negative finite float, got {sigma_proj!r}")
        sig_p = sig_val
        interval_status = "zero_disturbance" if sig_val == 0.0 else "bounded"

    if prior_scale is not None:
        ps = prior_scale.detach().to(device=dev, dtype=torch.float64)
        if ps.ndim == 1:
            ps = ps[None, :].expand(B, D)
        else:
            ps = ps.reshape(B, D)
        if not bool((torch.isfinite(ps) & (ps > 0.0)).all().item()):
            raise ValueError("prior_scale must be strictly positive finite")
    else:
        ps = torch.ones((B, D), device=dev, dtype=torch.float64)

    # Prior ellipsoid ||diag(ps) * (h - h0)||_2 <= rho maps to Euclidean ball ||h_tilde - h0_tilde||_2 <= rho
    # with h_tilde = ps * h, q_tilde = q / ps, A_tilde = A / ps (100% invariant under MV unit rescaling!).
    inv_ps = ps.reciprocal()
    q_tilde_all = q * inv_ps
    h0_tilde_all = h0 * ps
    q_norm = torch.linalg.norm(q_tilde_all, dim=-1)
    h0_norm = torch.linalg.norm(h0_tilde_all, dim=-1)
    prior_proj = (h0 * q).sum(dim=-1)
    prior_lo = prior_proj - rho * q_norm
    prior_hi = prior_proj + rho * q_norm

    ident = torch.zeros((B,), device=dev, dtype=torch.bool)
    exact_sup = torch.zeros((B,), device=dev, dtype=torch.bool)
    partial_sup = torch.zeros((B,), device=dev, dtype=torch.bool)
    sign_cert = torch.zeros((B,), device=dev, dtype=torch.bool)
    conflict = torch.zeros((B,), device=dev, dtype=torch.bool)
    est = prior_proj.clone()
    iv_lo = prior_lo.clone()
    iv_hi = prior_hi.clone()
    iv_gain_norm = torch.full((B,), float("inf"), device=dev, dtype=torch.float64)
    iv_efficiency = torch.zeros((B,), device=dev, dtype=torch.float64)
    sigma_min_eff = torch.zeros((B,), device=dev, dtype=torch.float64)
    support_resid = torch.ones((B,), device=dev, dtype=torch.float64)
    residual_norm = q_norm.clone()
    reasons: list[str] = []

    for b in range(B):
        qb_phys = q[b]
        qb = q_tilde_all[b]
        h0b = h0_tilde_all[b]
        ps_b = ps[b]
        inv_ps_b = inv_ps[b]
        qn = float(q_norm[b].item())
        h_bound = float(h0_norm[b].item()) + rho
        round_tol = 64.0 * _FP64_EPS * max(qn, 1.0)

        if expected_authority_epoch is not None:
            exp_e = int(expected_authority_epoch.reshape(-1)[b if expected_authority_epoch.numel() > 1 else 0].item())
            if int(cache.authority_epoch[b].item()) != exp_e:
                reasons.append("authority_epoch_mismatch")
                continue

        if query_regime == "accepted_conditional":
            # Strictly descriptive correlation conditional on post-assignment acceptance (NEVER certified causal!)
            G_acc = 0.5 * (cache.Z_Z_acc[b] + cache.Z_Z_acc[b].T)
            rhs_acc = cache.Z_Y_acc[b, :, int(cv_idx)]
            diag_a = torch.diagonal(G_acc).clamp_min(0.0)
            act_a = diag_a > max(float(min_sigma) ** 2, 1e-30)
            if bool(act_a.any().item()) and qn > 0.0:
                d_a = diag_a[act_a].sqrt()
                inv_da = d_a.reciprocal()
                R_a = (inv_da[:, None] * G_acc[act_a][:, act_a]) * inv_da[None, :]
                R_a = 0.5 * (R_a + R_a.T)
                ev_a, ec_a = torch.linalg.eigh(R_a)
                kp_a = ev_a > max(1e-12 * max(float(ev_a.max().item()), 0.0), 1e-30)
                if bool(kp_a.any().item()):
                    qa_t = inv_da * qb_phys[act_a]
                    Q_a = ec_a[:, kp_a]
                    w_a = Q_a @ ((Q_a.T @ qa_t) / ev_a[kp_a])
                    est[b] = float((w_a * (inv_da * rhs_acc[act_a])).sum().item())
            reasons.append("descriptive_accepted_only")
            continue

        if not bool(cache.exog_certified[b].item()):
            reasons.append(_cert_failure_reason(cache, b))
            continue

        if qn <= 0.0:
            ident[b] = True
            exact_sup[b] = True
            partial_sup[b] = True
            est[b] = 0.0
            iv_lo[b] = 0.0
            iv_hi[b] = 0.0
            iv_gain_norm[b] = 0.0
            iv_efficiency[b] = 1.0
            support_resid[b] = 0.0
            residual_norm[b] = 0.0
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

            d_z = diag_z[act_z].sqrt()
            inv_d_z = d_z.reciprocal()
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
            Q_z = evecs_z[:, keep_z]
            inv_sqrt_z = lam_z.rsqrt()
            ZU_scaled = (inv_d_z[:, None] * cache.Z_U[b][act_z, :]) * inv_ps_b[None, :]
            ZY_scaled = inv_d_z * cache.Z_Y[b, act_z, int(cv_idx)]
            A = inv_sqrt_z[:, None] * (Q_z.T @ ZU_scaled)  # (r_z, D) in prior-whitened coordinates
            b_rhs = inv_sqrt_z * (Q_z.T @ ZY_scaled)  # (r_z,)

            r_zu_scaled = float(torch.linalg.norm((inv_d_z[:, None] * cache.R_ZU[b][act_z, :]) * inv_ps_b[None, :]).item())
            r_zy_scaled = float(torch.linalg.norm(inv_d_z * cache.R_ZY[b, act_z, int(cv_idx)]).item())
            lam_z_min = float(lam_z.min().item())
            r_A = (r_zu_scaled / (lam_z_min ** 0.5)) + 0.5 * (r_zz_corr / lam_z_min) * float(torch.linalg.norm(A).item())
            r_b = (r_zy_scaled / (lam_z_min ** 0.5)) + 0.5 * (r_zz_corr / lam_z_min) * float(torch.linalg.norm(b_rhs).item())

            U_svd, S_svd, Vh_svd = torch.linalg.svd(A, full_matrices=False)
            eff_s = (S_svd - r_A).clamp_min(0.0)
            keep = eff_s > float(min_sigma)
            if not bool(keep.any().item()):
                reasons.append("no_exogenous_support")
                continue

            V_keep = Vh_svd[keep, :]
            U_keep = U_svd[:, keep]
            coeff_v = V_keep @ qb
            w_iv = U_keep @ (coeff_v / S_svd[keep])
            # Exact physical-coordinate residual r = q - A^T w_iv (#376 Bug B)
            r_vec = qb - (A.T @ w_iv)
            r_n = float(torch.linalg.norm(r_vec).item())
            rel_orth = r_n / qn
            residual_norm[b] = r_n
            support_resid[b] = rel_orth

            used = coeff_v.abs() > 1e-12 * qn
            s_dir = float(eff_s[keep][used].min().item()) if bool(used.any().item()) else 0.0
            sigma_min_eff[b] = s_dir

            if not bool(used.any().item()) or s_dir <= float(min_sigma):
                reasons.append("unsupported_query_direction")
                continue

            w_norm_sq = float((w_iv * w_iv).sum().item())
            w_norm = w_norm_sq ** 0.5
            iv_gain_norm[b] = w_norm

            # Directional first-stage efficiency along supported component q_par = A^T w_iv (in prior-whitened coords)
            q_par = qb - r_vec
            G_u = 0.5 * (cache.U_U[b] + cache.U_U[b].T)
            G_u = (inv_ps_b[:, None] * G_u) * inv_ps_b[None, :]
            evals_u, evecs_u = torch.linalg.eigh(G_u)
            u_max = float(evals_u.max().item()) if evals_u.numel() > 0 else 0.0
            keep_u = evals_u > max(1e-12 * max(u_max, 0.0), 1e-30)
            if bool(keep_u.any().item()) and w_norm_sq > 0.0:
                proj_u = evecs_u[:, keep_u].T @ q_par
                ols_var = float(((proj_u * proj_u) / evals_u[keep_u]).sum().item())
                eff_ratio = max(0.0, min(1.0, ols_var / w_norm_sq))
            else:
                eff_ratio = 0.0
            iv_efficiency[b] = eff_ratio

            if eff_ratio < float(min_iv_efficiency):
                reasons.append("weak_exogenous_instrument")
                continue

            center_val = float((w_iv * b_rhs).sum().item()) + float((r_vec * h0b).sum().item())
            est[b] = center_val
            partial_sup[b] = True
            is_exact = r_n <= round_tol
            exact_sup[b] = is_exact

            round_err = w_norm * (r_A * h_bound + r_b) + 16.0 * _FP64_EPS * (abs(center_val) + rho * qn)
            if sig_p is not None:
                half_w = w_norm * sig_p + rho * r_n + round_err
                raw_lo = center_val - half_w
                raw_hi = center_val + half_w
                p_lo = float(prior_lo[b].item())
                p_hi = float(prior_hi[b].item())
                int_lo = max(raw_lo, p_lo)
                int_hi = min(raw_hi, p_hi)
                if int_lo > int_hi + 1e-12 * max(1.0, abs(center_val)):
                    conflict[b] = True
                    iv_lo[b] = raw_lo
                    iv_hi[b] = raw_hi
                    reasons.append("assumption_conflict")
                    continue
                if int_lo > int_hi:
                    mid = 0.5 * (int_lo + int_hi)
                    int_lo = int_hi = mid
                iv_lo[b] = int_lo
                iv_hi[b] = int_hi
                if int_lo > 0.0 or int_hi < 0.0:
                    sign_cert[b] = True
            else:
                # Disturbance bound unreported: NEVER fake [est, est]! Retain prior interval.
                iv_lo[b] = float(prior_lo[b].item())
                iv_hi[b] = float(prior_hi[b].item())

            if not is_exact:
                reasons.append("partial_query_support")
                continue

            ident[b] = True
            reasons.append("ok")

        elif query_regime == "fixed_feedback":
            G_net = 0.5 * (cache.Z_Z_net[b] + cache.Z_Z_net[b].T)
            rhs = cache.Z_Y_net[b, :, int(cv_idx)]
            diag_n = torch.diagonal(G_net).clamp_min(0.0)
            r_zz_n_diag = torch.diagonal(cache.R_ZZ_net[b]).abs()
            act_n = diag_n > torch.clamp(r_zz_n_diag, min=max(float(min_sigma) ** 2, 1e-30))
            if not bool(act_n.any().item()):
                reasons.append("no_exogenous_support")
                continue

            d_n = diag_n[act_n].sqrt()
            inv_d_n = d_n.reciprocal()
            R_net = (inv_d_n[:, None] * G_net[act_n][:, act_n]) * inv_d_n[None, :]
            R_net = 0.5 * (R_net + R_net.T)
            R_zz_n_scaled = (inv_d_n[:, None] * cache.R_ZZ_net[b][act_n][:, act_n]) * inv_d_n[None, :]
            r_net_corr = float(torch.linalg.norm(R_zz_n_scaled).item())

            evals_n, evecs_n = torch.linalg.eigh(R_net)
            n_max = float(evals_n.max().item()) if evals_n.numel() > 0 else 0.0
            keep = (evals_n - r_net_corr) > max(1e-12 * max(n_max, 0.0), 1e-30)
            if not bool(keep.any().item()):
                reasons.append("no_exogenous_support")
                continue

            lam_k = evals_n[keep]
            Q_keep = evecs_n[:, keep]  # (p, r)
            # Construct whitened operator A_net in prior-whitened coordinates (r, D) (#376 Bug B)
            A_net = torch.zeros((int(lam_k.numel()), D), device=dev, dtype=torch.float64)
            A_net[:, act_n] = lam_k.sqrt()[:, None] * (Q_keep.T * (d_n * inv_ps_b[act_n])[None, :])
            b_net = lam_k.rsqrt() * (Q_keep.T @ (inv_d_n * rhs[act_n]))

            # Exact orthogonal projection onto row(A_net) via QR of A_net^T
            V_phys, _ = torch.linalg.qr(A_net.T, mode="reduced")  # (D, r), orthonormal columns
            q_par = V_phys @ (V_phys.T @ qb)
            # Solve A_net^T w_net = q_par via exact Jacobi-equilibrated inverse
            w_net = lam_k.rsqrt() * (Q_keep.T @ ((inv_d_n * ps_b[act_n]) * q_par[act_n]))
            r_vec = qb - (A_net.T @ w_net)
            r_n = float(torch.linalg.norm(r_vec).item())
            rel_orth = r_n / qn
            residual_norm[b] = r_n
            support_resid[b] = rel_orth

            q_par_n = float(torch.linalg.norm(q_par).item())
            w_norm = float(torch.linalg.norm(w_net).item())
            s_dir = q_par_n / max(w_norm, 1e-30) if q_par_n > 1e-15 * qn else 0.0
            sigma_min_eff[b] = s_dir

            if q_par_n <= 1e-15 * qn or s_dir <= float(min_sigma):
                reasons.append("unsupported_query_direction")
                continue

            iv_gain_norm[b] = w_norm
            iv_efficiency[b] = 1.0

            center_val = float((w_net * b_net).sum().item()) + float((r_vec * h0b).sum().item())
            est[b] = center_val
            partial_sup[b] = True
            is_exact = r_n <= round_tol
            exact_sup[b] = is_exact

            r_zy_n_scaled = float(torch.linalg.norm(inv_d_n * cache.R_ZY_net[b, act_n, int(cv_idx)]).item())
            lam_n_min = float(lam_k.min().item())
            r_An = 0.5 * (r_net_corr / lam_n_min) * float(torch.linalg.norm(A_net).item())
            r_bn = (r_zy_n_scaled / (lam_n_min ** 0.5)) + 0.5 * (r_net_corr / lam_n_min) * float(torch.linalg.norm(b_net).item())
            round_err = w_norm * (r_An * h_bound + r_bn) + 16.0 * _FP64_EPS * (abs(center_val) + rho * qn)

            if sig_p is not None:
                half_w = w_norm * sig_p + rho * r_n + round_err
                raw_lo = center_val - half_w
                raw_hi = center_val + half_w
                p_lo = float(prior_lo[b].item())
                p_hi = float(prior_hi[b].item())
                int_lo = max(raw_lo, p_lo)
                int_hi = min(raw_hi, p_hi)
                if int_lo > int_hi + 1e-12 * max(1.0, abs(center_val)):
                    conflict[b] = True
                    iv_lo[b] = raw_lo
                    iv_hi[b] = raw_hi
                    reasons.append("assumption_conflict")
                    continue
                if int_lo > int_hi:
                    mid = 0.5 * (int_lo + int_hi)
                    int_lo = int_hi = mid
                iv_lo[b] = int_lo
                iv_hi[b] = int_hi
                if int_lo > 0.0 or int_hi < 0.0:
                    sign_cert[b] = True
            else:
                iv_lo[b] = float(prior_lo[b].item())
                iv_hi[b] = float(prior_hi[b].item())

            if not is_exact:
                reasons.append("partial_query_support")
                continue

            ident[b] = True
            reasons.append("ok")
        else:
            raise ValueError(f"Unsupported query_regime={query_regime!r}")

    return {
        "query_regime": query_regime,
        "interval_status": interval_status,
        "identifiable": ident,
        "exact_support": exact_sup,
        "partial_support": partial_sup,
        "sign_certified": sign_cert,
        "assumption_conflict": conflict,
        "estimate": est,
        "iv_lo": iv_lo,
        "iv_hi": iv_hi,
        "iv_gain_norm": iv_gain_norm,
        "iv_efficiency": iv_efficiency,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "sigma_min_eff": sigma_min_eff,
        "support_resid": support_resid,
        "residual_norm": residual_norm,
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
