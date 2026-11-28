"""Public zero-leakage reference controllers for AIOGym-Bench H5.

All controllers in this module strictly implement `PublicController` (`reset(spec: PublicSpec)` +
`act(obs: Obs) -> Tensor`) and NEVER touch `ProcessBatch`, `SimState`, or post-commissioning plant
parameters during execution:

  1. `Hold`         — 0-point anchor: outputs zero MV moves.
  2. `SIMCPI`       — Commissioned Skogestad SIMC-PI with 1st-order measurement filter, bad-quality /
                      analyzer-hold integral freeze, RGA detuning, and optional public DV feedforward.
                      Marks itself unavailable and safely falls back to zero in `unpaired` mode.
  3. `StaticMPC`    — 100% zero-leakage commissioning-model DMC: frozen t=0 `NominalModel` + public
                      offset-free disturbance observer (bad/analyzer/spike gated) + public noisy DV
                      feedforward + steady-state target layer + soft zone-constrained QP.
  4. `StepTestMPC`  — Pure public-obs engineering baseline: GBN step test for `test_steps` (scored
                      normally) -> regularized least-squares FIR identification -> frozen `StaticMPC`.
  5. `AdaptiveMPC`  — Pure public-obs online forgetting-factor RLS-DMC with covariance protection
                      against windup, designed for permanent process drift (`shift-12x5`).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from hflash.control.dmc import (
    DEFAULT_HORIZON,
    DMCSolver,
    NominalModel,
    effective_horizon,
    spd_solve,
    step_responses,
)
from hflash.core.types import ProcessBatch
from hflash.protocol.obs import Obs, PublicSpec


def _as_batched_tensor(x, ref: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, bool]:
    """Ensure tensor has leading batch dimension `(B, ...)`, returning `(tensor, was_unbatched)`."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=ref.dtype if ref is not None else torch.float32)
    if ref is not None and (t.device != ref.device or (t.is_floating_point() and t.dtype != ref.dtype)):
        t = t.to(device=ref.device, dtype=ref.dtype if t.is_floating_point() else t.dtype)
    return t, False


def _extract_public_signals(obs: Obs) -> dict[str, torch.Tensor]:
    """Convert any semantic `Obs` (normalized or physical, batched or unbatched) into unified
    dimensionless `(scale, slew)` coordinates using strictly public fields."""
    cv_val = obs["cv_value"]
    is_torch = isinstance(cv_val, torch.Tensor)
    t_val = cv_val if is_torch else torch.as_tensor(cv_val, dtype=torch.float32)
    unbatched = t_val.ndim == 1

    def g(key: str) -> torch.Tensor:
        v = obs[key]
        t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=t_val.dtype)
        t = t.to(device=t_val.device, dtype=t_val.dtype)
        if unbatched and key != "dt":
            t = t.unsqueeze(0)
        return t

    cv_value = g("cv_value")
    cv_prev = g("cv_prev")
    cv_target = g("cv_target")
    cv_prev_target = g("cv_prev_target")
    cv_lo = g("cv_lo")
    cv_hi = g("cv_hi")
    cv_band = g("cv_band").clamp_min(1e-12)
    cv_mask = g("cv_mask")
    cv_is_tracked = g("cv_is_tracked")
    cv_is_zone = g("cv_is_zone")
    cv_is_dv = g("cv_is_dv")
    cv_known = g("cv_known")
    cv_age = g("cv_age")
    cv_priority = g("cv_priority")
    mv_pos = g("mv_pos")
    mv_prev_pos = g("mv_prev_pos")
    mv_lo = g("mv_lo")
    mv_hi = g("mv_hi")
    mv_slew = g("mv_slew")
    mv_mask = g("mv_mask")
    pairing = g("pairing")
    gain_sign = g("gain_sign")

    slew_safe = mv_slew.clamp_min(1e-9)
    # Dimensionless CV error & bounds in `cv_band` (= scale) units (identical in normalized & physical!)
    y_rel = ((cv_value - cv_target) / cv_band) * cv_mask
    y_prev_rel = ((cv_prev - cv_target) / cv_band) * cv_mask
    d_tgt = ((cv_target - cv_prev_target) / cv_band) * cv_mask
    lo_rel = ((cv_lo - cv_target) / cv_band) * cv_mask
    hi_rel = ((cv_hi - cv_target) / cv_band) * cv_mask
    # Raw DV value in scale units (cv_target is 0 for DV rows in both coordinate systems)
    dv_val = ((cv_value - cv_target) / cv_band) * cv_is_dv * cv_mask

    # Dimensionless MV moves & bounds in `mv_slew` units (invariant to dynamic [u_lo, u_hi] changes!)
    du_slew = ((mv_pos - mv_prev_pos) / slew_safe) * mv_mask
    u_lo_rel = ((mv_lo - mv_pos) / slew_safe) * mv_mask
    u_hi_rel = ((mv_hi - mv_pos) / slew_safe) * mv_mask

    return dict(
        unbatched=unbatched,
        y_rel=y_rel,
        y_prev_rel=y_prev_rel,
        d_tgt=d_tgt,
        lo_rel=lo_rel,
        hi_rel=hi_rel,
        dv_val=dv_val,
        cv_mask=cv_mask,
        cv_is_tracked=cv_is_tracked,
        cv_is_zone=cv_is_zone,
        cv_is_dv=cv_is_dv,
        cv_known=cv_known,
        cv_age=cv_age,
        cv_priority=cv_priority,
        mv_pos=mv_pos,
        mv_prev_pos=mv_prev_pos,
        mv_lo=mv_lo,
        mv_hi=mv_hi,
        mv_slew=mv_slew,
        mv_mask=mv_mask,
        du_slew=du_slew,
        u_lo_rel=u_lo_rel,
        u_hi_rel=u_hi_rel,
        pairing=pairing,
        gain_sign=gain_sign,
    )


def _fresh_mask(
    cv_known: torch.Tensor,
    cv_age: torch.Tensor,
    prev_age: Optional[torch.Tensor],
) -> torch.Tensor:
    """True where a CV reading is valid AND newly updated (not held between analyzer ticks)."""
    known = cv_known > 0.5
    if prev_age is None:
        return known
    # Non-analyzer rows have age == 0; analyzer rows increment age each hold tick and drop back on fresh tick
    is_an = (cv_age > 0.5) | (prev_age > 0.5)
    an_fresh = cv_age <= prev_age + 1e-6
    return known & (~is_an | an_fresh)


# ==============================================================================
# 1. Hold (0-point anchor)
# ==============================================================================
class Hold:
    """Zero-move baseline (0-point anchor of AIOGym-Bench H5)."""

    PRIVILEGED: bool = False

    def __init__(self) -> None:
        self._spec: Optional[PublicSpec] = None

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        mv = obs["mv_pos"]
        t = mv if isinstance(mv, torch.Tensor) else torch.as_tensor(mv, dtype=torch.float32)
        return torch.zeros_like(t)


# ==============================================================================
# 2. SIMCPI (Skogestad SIMC-PI, commissioned once at t=0, zero leakage)
# ==============================================================================
@torch.no_grad()
def tune_simc_pi(
    model: NominalModel,
    *,
    rga_detune: float = 3.0,
    tau_c_factor: float = 1.0,
    dv_ff_cap: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Compute Skogestad SIMC-PI parameters `(kc, ti, alpha_f, k_ff, pair_row, valid_pair)` from
    frozen commissioning `NominalModel` (in public `(scale, slew)` coordinates)."""
    S = model.S_pub.double()  # (B, L+1, ncv, nmv)
    Sd = model.Sd_pub.double()  # (B, L+1, ncv, ncv)
    B, lp1, ncv, nmv = S.shape
    dev = S.device
    pair = model.pairing.double()  # (B, ncv, nmv)
    has_pair = pair.amax(dim=1) > 0.5  # (B, nmv)
    pair_row = pair.argmax(dim=1)  # (B, nmv)

    # Extract diagonal SISO step responses s[b, t, j] = S[b, t, pair_row[b, j], j]
    idx = pair_row[:, None, None, :].expand(B, lp1, 1, nmv)
    s = torch.gather(S, 2, idx)[:, :, 0, :]  # (B, lp1, nmv)

    Kss = s[:, -1]  # (B, nmv)
    k_safe = torch.where(Kss.abs() > 1e-9, Kss, torch.ones_like(Kss))
    r = s / k_safe[:, None, :]

    def _first_cross(cond: torch.Tensor) -> torch.Tensor:
        return torch.where(
            cond.any(dim=1),
            cond.to(torch.int64).argmax(dim=1),
            torch.full((B, nmv), lp1 - 1, dtype=torch.long, device=dev),
        ).double()

    t5 = _first_cross(r >= 0.05)
    t63 = _first_cross(r >= 0.632)
    theta = (t5 - 0.5).clamp_min(0.0)
    tau = (t63 - theta).clamp_min(1.0)

    # Integrating loops
    ig = torch.gather(model.integ, 1, pair_row)
    tail_span = max(1, min(20, (lp1 - 1) // 3))
    k_slope = (s[:, -1] - s[:, -1 - tail_span]) / float(tail_span)
    peak_s = s.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    theta_i = (_first_cross(s.abs() >= 0.02 * peak_s) - 1.0).clamp_min(0.0)
    theta = torch.where(ig, theta_i, theta)

    # Skogestad SIMC closed-loop time constant tau_c
    tau_c_sr = torch.maximum(torch.maximum(tau * tau_c_factor, 2.0 * theta), torch.ones_like(tau))
    tau_c_ig = torch.maximum(3.0 * theta, torch.full_like(theta, 5.0))
    tau_c = torch.where(ig, tau_c_ig, tau_c_sr)

    # RGA interaction check & detuning (keep fastest interacting loop, detune others by `rga_detune`)
    G = torch.gather(S[:, -1], 1, pair_row[:, :, None].expand(B, nmv, nmv))  # (B, nmv, nmv)
    act = (model.mv_mask > 0.5) & has_pair
    eye = torch.eye(nmv, dtype=torch.float64, device=dev)
    G_reg = torch.where(act[:, :, None] & act[:, None, :], G, eye)
    Gi, info = torch.linalg.inv_ex(G_reg)
    rga_diag = torch.where(
        (info != 0)[:, None],
        torch.ones(B, nmv, dtype=torch.float64, device=dev),
        (G_reg * Gi.transpose(1, 2)).diagonal(dim1=1, dim2=2),
    )
    inter = act & (~ig) & ((rga_diag <= 0.0) | (rga_diag.clamp_min(1e-12).log().abs() > math.log(1.5)))
    many_inter = inter.sum(dim=1, keepdim=True) > 1
    fastest = torch.where(inter, tau_c, torch.full_like(tau_c, float("inf"))).argmin(dim=1, keepdim=True)
    detune_mask = inter & many_inter & (torch.arange(nmv, device=dev)[None, :] != fastest)
    tau_c = torch.where(detune_mask, rga_detune * tau_c, tau_c)

    # Skogestad SIMC-PI gains:
    # Self-regulating: Kc = tau / (K * (tau_c + theta)), Ti = min(tau, 4 * (tau_c + theta))
    # Integrating:     Kc = 1 / (k_slope * (tau_c + theta)), Ti = 4 * (tau_c + theta)
    ok_sr = Kss.abs() > 1e-9
    ok_ig = k_slope.abs() > 1e-12
    kc_sr = torch.where(ok_sr, tau / (k_safe * (tau_c + theta)), torch.zeros_like(tau))
    ti_sr = torch.minimum(tau, 4.0 * (tau_c + theta)).clamp_min(1.0)
    k_sl_safe = torch.where(ok_ig, k_slope, torch.ones_like(k_slope))
    kc_ig = torch.where(ok_ig, 1.0 / (k_sl_safe * (tau_c + theta)), torch.zeros_like(tau))
    ti_ig = (4.0 * (tau_c + theta)).clamp_min(2.0)

    kc = torch.where(ig, kc_ig, kc_sr) * act.double()
    ti = torch.where(ig, ti_ig, ti_sr)

    # 1st-order measurement low-pass filter alpha = exp(-1 / tau_f), tau_f = clamp(0.15 * tau_c, 0.25, 2.0)
    tau_f = (0.15 * tau_c).clamp(0.25, 2.0)
    alpha_f = torch.exp(-1.0 / tau_f)

    # Optional static DV feedforward gain: K_ff[b, j, r] = -K_dv[b, pair_row[j], r] / K_mv[b, pair_row[j], j]
    Sd_end = Sd[:, -1]  # (B, ncv, ncv)
    K_dv_paired = torch.gather(Sd_end, 1, pair_row[:, :, None].expand(B, nmv, ncv))  # (B, nmv, ncv)
    denom = torch.where(ig, k_sl_safe, k_safe)[:, :, None]
    ok_ff = (torch.where(ig, ok_ig, ok_sr) & act)[:, :, None]
    k_ff = torch.where(ok_ff, (-K_dv_paired / denom).clamp(-dv_ff_cap, dv_ff_cap), torch.zeros_like(K_dv_paired))

    f_dt = model.S_pub.dtype
    return dict(
        kc=kc.to(f_dt),
        ti=ti.to(f_dt),
        alpha_f=alpha_f.to(f_dt),
        k_ff=k_ff.to(f_dt),
        pair_row=pair_row,
        valid_pair=act,
    )


class SIMCPI:
    """Commissioned Skogestad SIMC-PI baseline (100% pure `PublicController`).

    Tuned ONCE at t=0 from the commissioning SISO step response + RGA detuning; never re-tuned.
    Features:
      - First-order measurement low-pass filter
      - Integral freeze on `cv_known == 0` (bad quality) and `cv_age > 0` analyzer hold ticks
      - Optional static public DV feedforward (`use_dv_ff=True`)
      - Explicit unavailability handling & safe zero-move fallback in `unpaired` mode
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        model: NominalModel,
        *,
        use_dv_ff: bool = True,
        use_filter: bool = True,
        rga_detune: float = 3.0,
        tau_c_factor: float = 1.0,
    ) -> None:
        self._tuned = tune_simc_pi(model, rga_detune=rga_detune, tau_c_factor=tau_c_factor)
        self.use_dv_ff = bool(use_dv_ff)
        self.use_filter = bool(use_filter)
        self.available: bool = True
        self.unavailable_reason: Optional[str] = None
        self._reset_internal()

    @classmethod
    def from_batch(cls, batch: ProcessBatch, *, horizon: int = DEFAULT_HORIZON, auto_horizon: bool = True, **kwargs) -> "SIMCPI":
        """Extract frozen t=0 commissioning `NominalModel` from `batch` and immediately discard `batch`."""
        eff_h = effective_horizon(batch, horizon, seg=0) if auto_horizon else int(horizon)
        nom = step_responses(batch, seg=0, k=0, horizon=eff_h, apply_public_perm=True).to_nominal_model()
        return cls(nom, **kwargs)

    def _reset_internal(self) -> None:
        self._e_filt: Optional[torch.Tensor] = None
        self._prev_age: Optional[torch.Tensor] = None
        self._prev_dv: Optional[torch.Tensor] = None

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec
        self.available = bool(spec.paired)
        self.unavailable_reason = None if self.available else "SIMC-PI requires CV-MV pairing (unpaired mode)."
        self._reset_internal()

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        self.available = bool(spec.paired)
        self.unavailable_reason = None if self.available else "SIMC-PI requires CV-MV pairing (unpaired mode)."
        # Keep closed-loop filter/integrator state across windows (`own-stay`)

    def restart(self, failed_mask: torch.Tensor) -> None:
        if self._e_filt is not None:
            m = failed_mask.to(self._e_filt.device, torch.bool)[:, None]
            self._e_filt = torch.where(m, torch.full_like(self._e_filt, float("nan")), self._e_filt)
        if self._prev_dv is not None:
            m = failed_mask.to(self._prev_dv.device, torch.bool)[:, None]
            self._prev_dv = torch.where(m, torch.full_like(self._prev_dv, float("nan")), self._prev_dv)

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        sig = _extract_public_signals(obs)
        mv_mask = sig["mv_mask"]
        B, nmv = mv_mask.shape
        dev, dt = mv_mask.device, mv_mask.dtype

        if not self.available or float(sig["pairing"].abs().max()) < 0.5:
            out = torch.zeros(B, nmv, dtype=dt, device=dev)
            return out[0] if sig["unbatched"] else out

        kc = self._tuned["kc"].to(dev, dt)
        ti = self._tuned["ti"].to(dev, dt)
        alpha = self._tuned["alpha_f"].to(dev, dt)
        k_ff = self._tuned["k_ff"].to(dev, dt)
        row = self._tuned["pair_row"].to(dev)
        valid = self._tuned["valid_pair"].to(dev)

        # Error = target - y = -y_rel on paired CV rows
        e_raw = -torch.gather(sig["y_rel"], 1, row)  # (B, nmv)
        fresh_all = _fresh_mask(sig["cv_known"], sig["cv_age"], self._prev_age)
        fresh = torch.gather(fresh_all, 1, row)
        self._prev_age = sig["cv_age"].clone()

        if self._e_filt is None:
            e_prev = e_raw.clone()
            e_now = e_raw.clone()
        else:
            e_prev = torch.where(torch.isnan(self._e_filt), e_raw, self._e_filt)
            if self.use_filter:
                e_cand = alpha * e_prev + (1.0 - alpha) * e_raw
            else:
                e_cand = e_raw
            # On bad value or analyzer hold: freeze filtered error (so proportional & integral freeze cleanly)
            e_now = torch.where(fresh, e_cand, e_prev)

        self._e_filt = e_now.clone()

        # Velocity-form PI with integral freeze when not fresh or MV at saturation stop pushing outward
        de = torch.where(fresh, e_now - e_prev, torch.zeros_like(e_now))
        # Also freeze integral when MV is pinned at its limit in the direction of the integral term
        du_i_raw = kc * (e_now / ti)
        sat_hi = (sig["u_hi_rel"] <= 1e-6) & (du_i_raw > 0.0)
        sat_lo = (sig["u_lo_rel"] >= -1e-6) & (du_i_raw < 0.0)
        i_active = fresh & (~sat_hi) & (~sat_lo)
        du = kc * de + torch.where(i_active, du_i_raw, torch.zeros_like(du_i_raw))

        # Optional static public DV feedforward
        if self.use_dv_ff:
            dv_now = sig["dv_val"]
            dv_ok = (sig["cv_is_dv"] > 0.5) & (sig["cv_known"] > 0.5) & (sig["cv_mask"] > 0.5)
            if self._prev_dv is None:
                ddv = torch.zeros_like(dv_now)
                self._prev_dv = dv_now.clone()
            else:
                prev_dv = torch.where(torch.isnan(self._prev_dv), dv_now, self._prev_dv)
                ddv = torch.where(dv_ok, dv_now - prev_dv, torch.zeros_like(dv_now))
                self._prev_dv = torch.where(dv_ok, dv_now, prev_dv)
            du_ff = torch.einsum("bjr,br->bj", k_ff, ddv)
            du = du + du_ff

        out = (du.clamp(-1.0, 1.0)) * mv_mask * valid.to(dt)
        return out[0] if sig["unbatched"] else out


# ==============================================================================
# 3. StaticMPC (100% zero-leakage commissioning-model DMC)
# ==============================================================================
class StaticMPC:
    """Zero-leakage static commissioning-model DMC (`PublicController`).

    At construction, receives ONLY a frozen t=0 `NominalModel` (no `ProcessBatch`, no `SimState`).
    At runtime, `act(obs)` reads ONLY public `Obs` keys and runs:
      - Free-response superposition from realized public MV moves and public noisy DV changes
      - Offset-free Kalman/DMC disturbance observer (bias for self-regulating, double-integrator
        height+rate observer for integrating CVs) with bad-quality, analyzer-hold, and spike gating
      - Steady-state target optimization + soft zone-constrained block active-set QP (`DMCSolver`)
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        model: NominalModel,
        *,
        horizon: Optional[int] = None,
        move_suppression: float = 1.0,
        bias_gain: float = 0.65,
        integ_l1: float = 0.55,
        integ_l2: float = 0.08,
        spike_gate: float = 4.0,
        zone_backoff: float = 0.2,
        use_steady_layer: bool = True,
        use_dv_ff: bool = True,
    ) -> None:
        self._S_pub = model.S_pub.detach().clone()
        self._Sd_pub = model.Sd_pub.detach().clone()
        self._integ = model.integ.detach().clone()
        self._zwr = model.zone_weight_ratio.detach().clone()
        self.horizon = min(int(horizon) if horizon is not None else self._S_pub.shape[1] - 1, self._S_pub.shape[1] - 1)
        self.bias_gain = float(bias_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)
        self.spike_gate = float(spike_gate)
        self.use_dv_ff = bool(use_dv_ff)
        self.move_suppression = float(move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.use_steady_layer = bool(use_steady_layer)

        self._solver = DMCSolver(
            self._S_pub,
            horizon=self.horizon,
            move_suppression=self.move_suppression,
            zone_backoff=self.zone_backoff,
            use_steady_layer=self.use_steady_layer,
            integ=self._integ,
            zone_weight_ratio=self._zwr,
        )
        self._reset_internal()

    @classmethod
    def from_batch(cls, batch: ProcessBatch, *, horizon: int = DEFAULT_HORIZON, auto_horizon: bool = True, **kwargs) -> "StaticMPC":
        """Extract frozen t=0 commissioning `NominalModel` from `batch` and discard `batch` completely."""
        eff_h = effective_horizon(batch, horizon, seg=0) if auto_horizon else int(horizon)
        nom = step_responses(batch, seg=0, k=0, horizon=eff_h, apply_public_perm=True).to_nominal_model()
        return cls(nom, horizon=eff_h, **kwargs)

    def _reset_internal(self) -> None:
        self._y_free: Optional[torch.Tensor] = None  # (B, H+1, ncv): predictions for k..k+H
        self._prev_age: Optional[torch.Tensor] = None
        self._prev_dv: Optional[torch.Tensor] = None
        self._spike_armed: Optional[torch.Tensor] = None

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec
        self._reset_internal()

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        # Keep observer & free-response state continuously across windows (`own-stay`)

    def restart(self, failed_mask: torch.Tensor) -> None:
        if self._y_free is not None:
            m = failed_mask.to(self._y_free.device, torch.bool)
            self._y_free = torch.where(m[:, None, None], torch.full_like(self._y_free, float("nan")), self._y_free)

    def _shift_and_update_free_response(self, sig: dict[str, torch.Tensor]) -> None:
        y_rel = sig["y_rel"]
        d_tgt = sig["d_tgt"]
        du = sig["du_slew"]
        dv_val = sig["dv_val"]
        cv_known = sig["cv_known"]
        cv_age = sig["cv_age"]
        cv_mask = sig["cv_mask"]
        cv_is_dv = sig["cv_is_dv"]

        B, ncv = y_rel.shape
        H = self.horizon
        dev, dt = y_rel.device, y_rel.dtype

        if self._S_pub.device != dev or self._S_pub.dtype != dt:
            self._S_pub = self._S_pub.to(dev, dt)
            self._Sd_pub = self._Sd_pub.to(dev, dt)
            self._integ = self._integ.to(dev)
            self._zwr = self._zwr.to(dev, dt)
            self._solver = DMCSolver(
                self._S_pub,
                horizon=H,
                move_suppression=self.move_suppression,
                zone_backoff=self.zone_backoff,
                use_steady_layer=self.use_steady_layer,
                integ=self._integ,
                zone_weight_ratio=self._zwr,
            )

        fresh = _fresh_mask(cv_known, cv_age, self._prev_age)
        self._prev_age = cv_age.clone()

        if self._y_free is None:
            init_y = torch.where(cv_known > 0.5, y_rel, torch.zeros_like(y_rel))
            self._y_free = init_y[:, None, :].expand(B, H + 1, ncv).clone()
            self._prev_dv = dv_val.clone()
            self._spike_armed = torch.zeros(B, ncv, dtype=torch.bool, device=dev)
            return

        # Re-initialize any restarted episodes marked NaN
        restarted = torch.isnan(self._y_free[:, 0, 0])
        if bool(restarted.any()):
            init_y = torch.where(cv_known > 0.5, y_rel, torch.zeros_like(y_rel))
            self._y_free = torch.where(restarted[:, None, None], init_y[:, None, :].expand(B, H + 1, ncv), self._y_free)
            self._prev_dv = torch.where(restarted[:, None], dv_val, self._prev_dv)

        # 1. Shift free response left by 1 decision (constant tail for self-regulating, linear ramp for integrating)
        tail_sr = self._y_free[:, -1:]
        tail_ig = 2.0 * self._y_free[:, -1:] - self._y_free[:, -2:-1]
        tail = torch.where(self._integ[:, None, :], tail_ig, tail_sr)
        y_free = torch.cat((self._y_free[:, 1:], tail), dim=1)

        # 2. Shift reference frame by setpoint increment d_tgt
        y_free = y_free - d_tgt[:, None, :]

        # 3. Superpose realized MV move from previous decision (lags 1..H+1)
        # S_shift has length H+1: S[:, 1..H] plus extrapolated lag H+1
        S_tail_sr = self._S_pub[:, H : H + 1]
        S_tail_ig = 2.0 * self._S_pub[:, H : H + 1] - self._S_pub[:, H - 1 : H]
        S_last = torch.where(self._integ[:, None, :, None], S_tail_ig, S_tail_sr)
        S_shift = torch.cat((self._S_pub[:, 1 : H + 1], S_last), dim=1)  # (B, H+1, ncv, nmv)
        y_free = y_free + torch.einsum("blij,bj->bli", S_shift, du)

        # 4. Superpose public measured DV changes (zero when blind or DV unknown)
        dv_ok = (cv_is_dv > 0.5) & (cv_known > 0.5) & (cv_mask > 0.5)
        if self.use_dv_ff and bool(dv_ok.any()):
            ddv = torch.where(dv_ok, dv_val - self._prev_dv, torch.zeros_like(dv_val))
            Sd_last = torch.where(
                self._integ[:, None, :, None],
                2.0 * self._Sd_pub[:, H : H + 1] - self._Sd_pub[:, H - 1 : H],
                self._Sd_pub[:, H : H + 1],
            )
            Sd_shift = torch.cat((self._Sd_pub[:, 1 : H + 1], Sd_last), dim=1)
            y_free = y_free + torch.einsum("blir,br->bli", Sd_shift, ddv)
        self._prev_dv = torch.where(dv_ok, dv_val, self._prev_dv)

        # 5. Offset-free disturbance observer with bad-value, analyzer-hold & 1-tick spike gating
        innov = (y_rel - y_free[:, 0]) * cv_mask
        is_an = cv_age > 0.5
        # Single-tick spike rejection on non-analyzer rows: confirm on second tick before trusting huge jump
        if self.spike_gate > 0:
            big_jump = fresh & (~is_an) & (innov.abs() > self.spike_gate)
            skip_spike = big_jump & (~self._spike_armed)
            self._spike_armed = torch.where(fresh, big_jump & (~self._spike_armed), self._spike_armed)
            upd = fresh & (~skip_spike)
        else:
            upd = fresh

        u_f = upd.to(dt)
        t_grid = torch.arange(H + 1, dtype=dt, device=dev)[None, :, None]
        # Self-regulating: constant output bias update; Integrating: height (L1) + rate (L2) double-integrator update
        sr_corr = (self.bias_gain * innov * u_f)[:, None, :]
        ig_corr = (self.integ_l1 * innov * u_f)[:, None, :] + (self.integ_l2 * innov * u_f)[:, None, :] * t_grid
        corr = torch.where(self._integ[:, None, :], ig_corr, sr_corr)
        self._y_free = y_free + corr

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        sig = _extract_public_signals(obs)
        self._shift_and_update_free_response(sig)
        assert self._y_free is not None
        out = self._solver.solve(
            self._y_free[:, 1:],  # future k+1..k+H
            y_target=torch.zeros_like(sig["y_rel"]),
            cv_is_tracked=sig["cv_is_tracked"],
            cv_is_zone=sig["cv_is_zone"],
            cv_priority=sig["cv_priority"],
            cv_mask=sig["cv_mask"],
            z_lo=sig["lo_rel"],
            z_hi=sig["hi_rel"],
            u_lo_rel=sig["u_lo_rel"],
            u_hi_rel=sig["u_hi_rel"],
            mv_mask=sig["mv_mask"],
            slew_scale=1.0,
            full_plan=False,
        )
        return out[0] if sig["unbatched"] else out


# ==============================================================================
# 4. StepTestMPC (Pure public-obs GBN excitation -> regularized FIR -> StaticMPC)
# ==============================================================================
class StepTestMPC:
    """Optional engineering baseline: pure public-obs GBN step test -> regularized FIR ID -> `StaticMPC`.

    Runs GBN excitation for the first `test_steps` decisions (scored normally), identifies a
    regularized finite impulse/step response purely from the recorded public `Obs` stream, then
    freezes the identified `NominalModel` and hands over cleanly to `StaticMPC`.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        *,
        test_steps: int = 160,
        horizon: int = 40,
        fir_lags: int = 30,
        amp: float = 0.6,
        hold: int = 8,
        ridge: float = 0.25,
        decay: float = 0.92,
        move_suppression: float = 2.0,
        seed: int = 101,
    ) -> None:
        self.test_steps = int(test_steps)
        self.horizon = int(horizon)
        self.fir_lags = min(int(fir_lags), self.horizon)
        self.amp = float(amp)
        self.hold = max(1, int(hold))
        self.ridge = float(ridge)
        self.decay = float(decay)
        self.move_suppression = float(move_suppression)
        self.seed = int(seed)
        self._reset_internal()

    def _reset_internal(self) -> None:
        self._t: int = 0
        self._gbn: Optional[torch.Tensor] = None
        self._mpc: Optional[StaticMPC] = None
        self._du_hist: list[torch.Tensor] = []
        self._ddv_hist: list[torch.Tensor] = []
        self._dy_hist: list[torch.Tensor] = []
        self._ok_hist: list[torch.Tensor] = []
        self._prev_dv: Optional[torch.Tensor] = None
        self._prev_age: Optional[torch.Tensor] = None
        self._identified_model: Optional[NominalModel] = None

    @property
    def identified_model(self) -> Optional[NominalModel]:
        return self._identified_model

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec
        self._reset_internal()

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        if self._mpc is not None:
            self._mpc.resume(spec)

    def _init_gbn(self, B: int, nmv: int, device: torch.device, dtype: torch.dtype) -> None:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        flip = torch.rand(B, self.test_steps, nmv, generator=gen) < (1.0 / self.hold)
        first = torch.where(torch.rand(B, 1, nmv, generator=gen) < 0.5, -1.0, 1.0)
        seq = first * torch.where(flip, -1.0, 1.0).cumprod(dim=1)
        self._gbn = seq.to(device=device, dtype=dtype)

    @torch.no_grad()
    def _identify_and_build_mpc(self, sig: dict[str, torch.Tensor]) -> None:
        """Identify regularized FIR impulse/step response purely from recorded public `Obs` deltas."""
        du_all = torch.stack(self._du_hist, dim=1).double()    # (B, T, nmv)
        ddv_all = torch.stack(self._ddv_hist, dim=1).double()  # (B, T, ncv)
        dy_all = torch.stack(self._dy_hist, dim=1).double()    # (B, T, ncv)
        ok_all = torch.stack(self._ok_hist, dim=1)             # (B, T, ncv)

        B, T, nmv = du_all.shape
        ncv = dy_all.shape[2]
        L_id = min(self.fir_lags, max(4, T // 3))
        H = self.horizon
        dev, dt = sig["mv_mask"].device, sig["mv_mask"].dtype

        # Identify MV impulse weights h_mv[b, l, i, j] for l = 0..L_id-1 (lag 1..L_id):
        # dy[t, i] ≈ sum_{j, l=0..L_id-1} h[l, i, j] * du[t - l, j]  (t >= 1 since du_hist[t] is move during t-1 -> t)
        n_reg = nmv * L_id
        # Design matrix X (B, T, nmv * L_id)
        cols = []
        for l in range(L_id):
            if l == 0:
                cols.append(du_all)
            else:
                z = torch.zeros(B, l, nmv, dtype=torch.float64, device=dev)
                cols.append(torch.cat((z, du_all[:, :-l]), dim=1))
        X = torch.cat(cols, dim=2)  # (B, T, L_id * nmv) -> ordered [l0_mv0..l0_mvM, l1_mv0.., ...]

        # Exponentially decaying ridge penalty (TC-like smoothness/decay prior: higher lags shrunk stronger)
        lag_pen = torch.tensor([self.ridge / (self.decay ** l) for l in range(L_id)], dtype=torch.float64, device=dev)
        pen_diag = lag_pen.repeat_interleave(nmv)  # (L_id * nmv,)

        h_mv = torch.zeros(B, L_id, ncv, nmv, dtype=torch.float64, device=dev)
        for i in range(ncv):
            w_i = ok_all[:, :, i].double()  # (B, T)
            # Drop step 0 (before first test move)
            w_i[:, 0] = 0.0
            # Spike rejection on dy_all[:, :, i]
            dy_i = dy_all[:, :, i]
            med = dy_i.abs().median(dim=1, keepdim=True).values.clamp_min(0.2)
            w_i = w_i * (dy_i.abs() <= 8.0 * med).double()
            Xw = X * w_i[:, :, None]
            G = Xw.transpose(1, 2) @ X + torch.diag_embed(pen_diag[None, :].expand(B, -1))
            r = (Xw * dy_i[:, :, None]).sum(dim=1)  # (B, n_reg)
            theta = spd_solve(G, r)  # (B, L_id * nmv)
            h_mv[:, :, i, :] = theta.view(B, L_id, nmv)

        # Cumulative sum of impulse weights gives step response S_id (B, H+1, ncv, nmv)
        S_id = torch.zeros(B, H + 1, ncv, nmv, dtype=torch.float64, device=dev)
        S_id[:, 1 : L_id + 1] = h_mv.cumsum(dim=1)
        if H > L_id:
            S_id[:, L_id + 1 :] = S_id[:, L_id : L_id + 1]

        # Mask out inactive MVs and DV rows
        prc_mask = ((sig["cv_is_tracked"] + sig["cv_is_zone"]) > 0.5) & (sig["cv_mask"] > 0.5)
        S_id = S_id * prc_mask[:, None, :, None].double() * sig["mv_mask"][:, None, None, :].double()

        # Simple 1-lag / static DV identification if any DV rows moved
        Sd_id = torch.zeros(B, H + 1, ncv, ncv, dtype=torch.float64, device=dev)
        dv_mask = (sig["cv_is_dv"] > 0.5) & (sig["cv_mask"] > 0.5)
        if bool(dv_mask.any()):
            dv_energy = (ddv_all ** 2).sum(dim=1)  # (B, ncv)
            if float(dv_energy.max()) > 1e-4:
                # 4-lag short FIR on active DV cols
                L_dv = min(8, L_id)
                for r_col in range(ncv):
                    if not bool(dv_mask[:, r_col].any()):
                        continue
                    dcol = ddv_all[:, :, r_col]  # (B, T)
                    Xdv = torch.stack(
                        [
                            dcol if l == 0 else torch.cat((torch.zeros(B, l, dtype=torch.float64, device=dev), dcol[:, :-l]), dim=1)
                            for l in range(L_dv)
                        ],
                        dim=2,
                    )
                    Gdv = Xdv.transpose(1, 2) @ Xdv + (2.0 * self.ridge) * torch.eye(L_dv, dtype=torch.float64, device=dev)[None]
                    for i in range(ncv):
                        if not bool(prc_mask[:, i].any()):
                            continue
                        w_i = ok_all[:, :, i].double()
                        w_i[:, 0] = 0.0
                        rdv = (Xdv * (dy_all[:, :, i] * w_i)[:, :, None]).sum(dim=1)
                        hdv = spd_solve(Gdv, rdv)  # (B, L_dv)
                        sd_cum = hdv.cumsum(dim=1)
                        Sd_id[:, 1 : L_dv + 1, i, r_col] = sd_cum * dv_mask[:, r_col : r_col + 1].double() * prc_mask[:, i : i + 1].double()
                        if H > L_dv:
                            Sd_id[:, L_dv + 1 :, i, r_col] = Sd_id[:, L_dv : L_dv + 1, i, r_col]

        integ_est = torch.zeros(B, ncv, dtype=torch.bool, device=dev)
        nom = NominalModel(
            S_pub=S_id.to(dt),
            Sd_pub=Sd_id.to(dt),
            gain_pub=S_id[:, -1].to(dt),
            integ=integ_est,
            zone_weight_ratio=torch.ones(B, ncv, dtype=dt, device=dev),
            pairing=sig["pairing"].clone(),
            mv_mask=sig["mv_mask"].clone(),
            cv_mask=sig["cv_mask"].clone(),
        )
        self._identified_model = nom
        self._mpc = StaticMPC(
            nom,
            horizon=H,
            move_suppression=self.move_suppression,
            use_steady_layer=True,
        )
        if hasattr(self, "_spec"):
            self._mpc.reset(self._spec)

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        sig = _extract_public_signals(obs)
        mv_mask = sig["mv_mask"]
        B, nmv = mv_mask.shape
        dev, dt = mv_mask.device, mv_mask.dtype

        if self._mpc is not None:
            return self._mpc.act(obs)

        if self._gbn is None:
            self._init_gbn(B, nmv, dev, dt)

        # Record public signals
        fresh = _fresh_mask(sig["cv_known"], sig["cv_age"], self._prev_age)
        self._prev_age = sig["cv_age"].clone()
        dy = sig["y_rel"] - sig["y_prev_rel"]
        dv_val = sig["dv_val"]
        dv_ok = (sig["cv_is_dv"] > 0.5) & (sig["cv_known"] > 0.5) & (sig["cv_mask"] > 0.5)
        if self._prev_dv is None:
            ddv = torch.zeros_like(dv_val)
            self._prev_dv = dv_val.clone()
        else:
            ddv = torch.where(dv_ok, dv_val - self._prev_dv, torch.zeros_like(dv_val))
            self._prev_dv = torch.where(dv_ok, dv_val, self._prev_dv)

        self._du_hist.append(sig["du_slew"].clone())
        self._ddv_hist.append(ddv.clone())
        self._dy_hist.append(dy.clone())
        self._ok_hist.append(fresh.clone())

        if self._t >= self.test_steps:
            self._identify_and_build_mpc(sig)
            assert self._mpc is not None
            return self._mpc.act(obs)

        # GBN excitation around initial position, respecting public MV bounds smoothly
        assert self._gbn is not None
        gbn_dir = self._gbn[:, self._t]  # in {-1, +1}
        # Keep move bounded inside [u_lo_rel, u_hi_rel] and softly pull back toward center if near limits
        raw = self.amp * gbn_dir
        near_hi = sig["u_hi_rel"] < 1.5
        near_lo = sig["u_lo_rel"] > -1.5
        raw = torch.where(near_hi & (raw > 0), -raw.abs(), raw)
        raw = torch.where(near_lo & (raw < 0), raw.abs(), raw)
        out = raw.clamp(-1.0, 1.0) * mv_mask
        self._t += 1
        return out[0] if sig["unbatched"] else out


# ==============================================================================
# 5. AdaptiveMPC (Pure public-obs online forgetting-factor RLS-DMC)
# ==============================================================================
class AdaptiveMPC:
    """Optional drift-track baseline: pure public-obs online forgetting-factor RLS-DMC (`PublicController`).

    Recursively updates per-(CV, MV) gain and dynamics scaling factors via forgetting-factor RLS
    with directional/trace covariance protection against windup, bad-quality / analyzer gating,
    and spike rejection, driving `DMCSolver` cleanly through severe permanent process drift.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        model: NominalModel,
        *,
        horizon: Optional[int] = None,
        forgetting: float = 0.95,
        p_init: float = 0.5,
        p_min: float = 1e-4,
        p_max: float = 20.0,
        q_proc: float = 0.015,
        theta_bounds: tuple[float, float] = (-8.0, 8.0),
        exc_thresh: float = 1e-5,
        innov_clip: float = 10.0,
        rebuild_every: int = 4,
        move_suppression: float = 1.0,
        bias_gain: float = 0.65,
        integ_l1: float = 0.55,
        integ_l2: float = 0.08,
        zone_backoff: float = 0.2,
    ) -> None:
        self._S0 = model.S_pub.detach().clone()
        self._Sd0 = model.Sd_pub.detach().clone()
        self._integ = model.integ.detach().clone()
        self._zwr = model.zone_weight_ratio.detach().clone()
        self.horizon = min(int(horizon) if horizon is not None else self._S0.shape[1] - 1, self._S0.shape[1] - 1)
        self.forgetting = float(forgetting)
        self.p_init = float(p_init)
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.q_proc = float(q_proc)
        self.theta_bounds = (float(theta_bounds[0]), float(theta_bounds[1]))
        self.exc_thresh = float(exc_thresh)
        self.innov_clip = float(innov_clip)
        self.rebuild_every = max(1, int(rebuild_every))
        self.move_suppression = float(move_suppression)
        self.bias_gain = float(bias_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)
        self.zone_backoff = float(zone_backoff)

        # Build nominal impulse basis h0 (B, H, ncv, nmv): h0[l] = S0[l+1] - S0[l]
        # For pairs with zero nominal response, provide a gentle first-order fallback shape so
        # newly emerging cross-coupling can still be identified if excited.
        B, _, ncv, nmv = self._S0.shape
        H = self.horizon
        dev, dt = self._S0.device, self._S0.dtype
        S0_h = self._S0[:, : H + 1]
        h0 = S0_h[:, 1:] - S0_h[:, :-1]  # (B, H, ncv, nmv)
        pair_norm = S0_h.abs().amax(dim=1)  # (B, ncv, nmv)
        self._has_nom = pair_norm > 1e-4

        # Fallback unit shape (1 - 0.8^t) impulse = 0.2 * 0.8^(t-1)
        t_idx = torch.arange(H, dtype=dt, device=dev)
        fb_imp = (0.2 * (0.8 ** t_idx))[None, :, None, None].expand(B, H, ncv, nmv)
        self._h_base = torch.where(self._has_nom[:, None, :, :], h0, fb_imp)
        self._S_base = torch.cat(
            (torch.zeros(B, 1, ncv, nmv, dtype=dt, device=dev), self._h_base.cumsum(dim=1)),
            dim=1,
        )
        # Initial parameter vector theta (B, ncv, nmv): 1.0 where nominal active, 0.0 on fallback pairs
        self._theta0 = torch.where(self._has_nom, torch.ones(B, ncv, nmv, dtype=torch.float64, device=dev), torch.zeros(B, ncv, nmv, dtype=torch.float64, device=dev))
        self._reset_internal()

    @classmethod
    def from_batch(cls, batch: ProcessBatch, *, horizon: int = DEFAULT_HORIZON, auto_horizon: bool = True, **kwargs) -> "AdaptiveMPC":
        eff_h = effective_horizon(batch, horizon, seg=0) if auto_horizon else int(horizon)
        nom = step_responses(batch, seg=0, k=0, horizon=eff_h, apply_public_perm=True).to_nominal_model()
        return cls(nom, horizon=eff_h, **kwargs)

    def _reset_internal(self) -> None:
        B, _, ncv, nmv = self._S0.shape
        dev, dt = self._S0.device, self._S0.dtype
        H = self.horizon
        self._theta = self._theta0.clone()  # (B, ncv, nmv) float64
        self._P_rls = (
            torch.eye(nmv, dtype=torch.float64, device=dev)[None, None, :, :].expand(B, ncv, nmv, nmv).clone()
            * self.p_init
        )
        self._S_cur = self._S0[:, : H + 1].clone()
        self._du_buf = torch.zeros(B, H, nmv, dtype=dt, device=dev)
        self._y_free: Optional[torch.Tensor] = None
        self._prev_age: Optional[torch.Tensor] = None
        self._prev_dv: Optional[torch.Tensor] = None
        self._step_k: int = 0
        self._solver = DMCSolver(
            self._S_cur,
            horizon=H,
            move_suppression=self.move_suppression,
            zone_backoff=self.zone_backoff,
            integ=self._integ,
            zone_weight_ratio=self._zwr,
        )

    @property
    def estimated_gains(self) -> torch.Tensor:
        """Current adapted steady gains `(B, ncv, nmv)` in public coordinates."""
        return self._S_cur[:, -1].detach().clone()

    @property
    def rls_theta(self) -> torch.Tensor:
        """Current RLS multiplier parameters `(B, ncv, nmv)`."""
        return self._theta.detach().clone()

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec
        self._reset_internal()

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        # Retain adapted parameters, covariance, and free response continuously across windows!

    @torch.no_grad()
    def _rls_update(self, dy_obs: torch.Tensor, fresh: torch.Tensor, mv_mask: torch.Tensor, cv_mask: torch.Tensor) -> bool:
        """One step of forgetting-factor RLS with covariance floor/ceiling & excitation gating."""
        B, ncv, nmv = self._theta.shape
        # Regressors phi[b, i, j] = sum_{l=0..H-1} h_base[b, l, i, j] * du_buf[b, l, j]
        # du_buf[:, 0] is the most recent move (lag 1), du_buf[:, l] is lag l+1
        phi = torch.einsum("blij,blj->bij", self._h_base.double(), self._du_buf.double())  # (B, ncv, nmv)
        phi = phi * mv_mask.double()[:, None, :]

        # Update only on fresh, self-regulating or integrating process rows with sufficient excitation
        energy = (phi * phi).sum(dim=-1)  # (B, ncv)
        upd_mask = fresh & (cv_mask > 0.5) & (energy > self.exc_thresh)
        if not bool(upd_mask.any()):
            return False

        # Prediction error on incremental output dy_obs
        y_pred = (phi * self._theta).sum(dim=-1)  # (B, ncv)
        err = (dy_obs.double() - y_pred).clamp(-self.innov_clip, self.innov_clip)

        P = self._P_rls  # (B, ncv, nmv, nmv)
        P_phi = torch.einsum("bijm,bim->bij", P, phi)  # (B, ncv, nmv)
        denom = self.forgetting + (phi * P_phi).sum(dim=-1)  # (B, ncv)
        K_gain = P_phi / denom.clamp_min(1e-9).unsqueeze(-1)  # (B, ncv, nmv)

        u_m = upd_mask.double()
        theta_new = self._theta + (K_gain * (err * u_m).unsqueeze(-1))
        theta_new = theta_new.clamp(self.theta_bounds[0], self.theta_bounds[1])

        # Joseph-like symmetric covariance update + process-noise floor + trace cap (anti-windup!)
        outer = K_gain.unsqueeze(-1) * P_phi.unsqueeze(-2)
        P_upd = (P - outer) / self.forgetting
        P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))
        eye = torch.eye(nmv, dtype=torch.float64, device=P.device)[None, None, :, :]
        P_upd = P_upd + self.q_proc * eye

        # Clamp covariance trace / diagonal to [p_min, p_max] to guarantee bounded gain & zero windup
        diag = P_upd.diagonal(dim1=-2, dim2=-1)
        max_diag = diag.amax(dim=-1, keepdim=True).unsqueeze(-1)
        scale_down = torch.where(max_diag > self.p_max, self.p_max / max_diag.clamp_min(1e-9), torch.ones_like(max_diag))
        P_upd = P_upd * scale_down
        # Floor diagonal
        diag_after = P_upd.diagonal(dim1=-2, dim2=-1)
        floor_add = (self.p_min - diag_after).clamp_min(0.0)
        P_upd = P_upd + torch.diag_embed(floor_add)

        self._theta = torch.where(upd_mask[:, :, None], theta_new, self._theta)
        self._P_rls = torch.where(upd_mask[:, :, None, None], P_upd, self._P_rls)
        return True

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        sig = _extract_public_signals(obs)
        y_rel = sig["y_rel"]
        y_prev_rel = sig["y_prev_rel"]
        d_tgt = sig["d_tgt"]
        du = sig["du_slew"]
        dv_val = sig["dv_val"]
        cv_known = sig["cv_known"]
        cv_age = sig["cv_age"]
        cv_mask = sig["cv_mask"]
        cv_is_dv = sig["cv_is_dv"]
        mv_mask = sig["mv_mask"]

        B, ncv = y_rel.shape
        H = self.horizon
        dev, dt = y_rel.device, y_rel.dtype

        if self._S0.device != dev or self._S0.dtype != dt:
            self._S0 = self._S0.to(dev, dt)
            self._Sd0 = self._Sd0.to(dev, dt)
            self._integ = self._integ.to(dev)
            self._zwr = self._zwr.to(dev, dt)
            self._h_base = self._h_base.to(dev, dt)
            self._S_base = self._S_base.to(dev, dt)
            self._theta0 = self._theta0.to(dev)
            self._reset_internal()

        fresh = _fresh_mask(cv_known, cv_age, self._prev_age)
        self._prev_age = cv_age.clone()

        if self._y_free is None:
            init_y = torch.where(cv_known > 0.5, y_rel, torch.zeros_like(y_rel))
            self._y_free = init_y[:, None, :].expand(B, H + 1, ncv).clone()
            self._prev_dv = dv_val.clone()
            self._step_k = 0
        else:
            # Push realized du into shift buffer (index 0 = most recent lag 1)
            self._du_buf = torch.cat((du[:, None, :], self._du_buf[:, :-1, :]), dim=1)

            # Remove known DV increment from dy_obs before RLS update
            dv_ok = (cv_is_dv > 0.5) & (cv_known > 0.5) & (cv_mask > 0.5)
            ddv = torch.where(dv_ok, dv_val - self._prev_dv, torch.zeros_like(dv_val))
            self._prev_dv = torch.where(dv_ok, dv_val, self._prev_dv)
            dy_dv = torch.einsum("bir,br->bi", self._Sd0[:, 1], ddv)
            dy_obs = (y_rel - y_prev_rel) - dy_dv

            # Online RLS parameter update
            updated = self._rls_update(dy_obs, fresh, mv_mask, cv_mask)
            self._step_k += 1
            if updated and (self._step_k % self.rebuild_every == 0):
                self._S_cur = (self._S_base * self._theta[:, None, :, :].to(dt))
                self._solver.update_model(self._S_cur)

            # Free-response propagation using current adapted step response `self._S_cur`
            tail = torch.where(
                self._integ[:, None, :],
                2.0 * self._y_free[:, -1:] - self._y_free[:, -2:-1],
                self._y_free[:, -1:],
            )
            y_free = torch.cat((self._y_free[:, 1:], tail), dim=1) - d_tgt[:, None, :]

            S_last = torch.where(
                self._integ[:, None, :, None],
                2.0 * self._S_cur[:, H : H + 1] - self._S_cur[:, H - 1 : H],
                self._S_cur[:, H : H + 1],
            )
            S_shift = torch.cat((self._S_cur[:, 1 : H + 1], S_last), dim=1)
            y_free = y_free + torch.einsum("blij,bj->bli", S_shift, du)

            if bool(dv_ok.any()):
                Sd_last = torch.where(
                    self._integ[:, None, :, None],
                    2.0 * self._Sd0[:, H : H + 1] - self._Sd0[:, H - 1 : H],
                    self._Sd0[:, H : H + 1],
                )
                Sd_shift = torch.cat((self._Sd0[:, 1 : H + 1], Sd_last), dim=1)
                y_free = y_free + torch.einsum("blir,br->bli", Sd_shift, ddv)

            innov = (y_rel - y_free[:, 0]) * cv_mask
            u_f = fresh.to(dt)
            t_grid = torch.arange(H + 1, dtype=dt, device=dev)[None, :, None]
            sr_corr = (self.bias_gain * innov * u_f)[:, None, :]
            ig_corr = (self.integ_l1 * innov * u_f)[:, None, :] + (self.integ_l2 * innov * u_f)[:, None, :] * t_grid
            self._y_free = y_free + torch.where(self._integ[:, None, :], ig_corr, sr_corr)

        out = self._solver.solve(
            self._y_free[:, 1:],
            y_target=torch.zeros_like(y_rel),
            cv_is_tracked=sig["cv_is_tracked"],
            cv_is_zone=sig["cv_is_zone"],
            cv_priority=sig["cv_priority"],
            cv_mask=cv_mask,
            z_lo=sig["lo_rel"],
            z_hi=sig["hi_rel"],
            u_lo_rel=sig["u_lo_rel"],
            u_hi_rel=sig["u_hi_rel"],
            mv_mask=mv_mask,
            slew_scale=1.0,
            full_plan=False,
        )
        return out[0] if sig["unbatched"] else out
