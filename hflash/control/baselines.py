"""Public zero-leakage reference controllers for AIOGym Bench.

All controllers in this module strictly implement `PublicController` (`reset(spec: PublicSpec)` +
`act(obs: Obs) -> Tensor`) and NEVER touch `ProcessBatch`, `SimState`, or post-commissioning plant
parameters during execution:

  1. `Hold`         — 0-point anchor: outputs zero MV moves.
  2. `StaticMPC`    — 100% zero-leakage commissioning-model DMC: frozen t=0 `NominalModel` + public
                      offset-free disturbance observer (bad/analyzer/spike gated) + public noisy DV
                      feedforward + steady-state target layer + soft zone-constrained QP.
  3. `StepTestMPC`  — Pure public-obs engineering baseline: GBN step test for `test_steps` (scored
                      normally) -> regularized least-squares FIR identification -> frozen `StaticMPC`.
  4. `AdaptiveMPC`  — Pure public-obs online forgetting-factor RLS-DMC with covariance protection
                      against windup, designed for permanent process drift (`shift-12x5`).
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from hflash.control.dmc import (
    DEFAULT_HORIZON,
    DMCSolver,
    NominalModel,
    SolverAuditTracker,
    effective_horizon,
    effective_unit_horizons,
    spd_solve,
    step_responses,
)
from hflash.control.wired_linear import linearize_wired_closed_loop_volterra
from hflash.core.step import reset
from hflash.core.types import ProcessBatch
from hflash.protocol.obs import Obs, PublicSpec


def _commissioning_nominal_model(
    batch: ProcessBatch,
    *,
    horizon: int,
    per_unit_integrator: bool = False,
) -> NominalModel:
    """Extract frozen t=0 commissioning `NominalModel` aligned to actual write-point coordinates.

    Unwired batches use open-loop `step_responses(...)` directly. Wired batches linearize ONCE at
    commissioning (`k = 0`, `reset(batch, calm=False)`) via exact closed-loop Volterra so `S_pub`
    and `integ` match actual write-point dynamics (direct actuator, outer_pi_sp with active inner
    PI, built_in_sp, or mixed wiring) with zero post-commissioning plant truth or leakage.
    """
    sr = step_responses(
        batch,
        seg=0,
        k=0,
        horizon=horizon,
        apply_public_perm=True,
        per_unit_integrator=per_unit_integrator,
    )
    if batch.wiring_spec is not None:
        st0 = reset(batch, calm=False)
        sr, _, _ = linearize_wired_closed_loop_volterra(
            batch, st0, 0, sr, apply_public_perm=True
        )
    return sr.to_nominal_model()


def _as_batched_tensor(x, ref: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, bool]:
    """Ensure tensor has leading batch dimension `(B, ...)`, returning `(tensor, was_unbatched)`."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=ref.dtype if ref is not None else torch.float32)
    if ref is not None and (t.device != ref.device or (t.is_floating_point() and t.dtype != ref.dtype)):
        t = t.to(device=ref.device, dtype=ref.dtype if t.is_floating_point() else t.dtype)
    return t, False


def _extract_public_signals(
    obs: Obs,
    *,
    ref_zwr: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Convert any semantic `Obs` (normalized or physical, batched or unbatched) into unified
    dimensionless `(scale0, slew)` coordinates using strictly public fields.

    When `ref_zwr` (`scale0 / bandf0` from `NominalModel.zone_weight_ratio`) is supplied,
    rescales CV signals by `scale_t / scale0 = 1 / (ref_zwr * (cv_tol / cv_band))` so dynamic
    zone-width changes never inject spurious bias innovations or distort step-response gains.
    """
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
    cv_tol = g("cv_tol")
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

    tol_over_band = (cv_tol / cv_band) * cv_mask
    if ref_zwr is not None:
        zwr_d = ref_zwr.to(device=cv_value.device, dtype=cv_value.dtype)
        if zwr_d.ndim == 1:
            zwr_d = zwr_d.unsqueeze(0)
        denom = zwr_d * tol_over_band
        valid_ratio = (cv_mask > 0.5) & (zwr_d > 1e-12) & (tol_over_band > 1e-12)
        scale_ratio = torch.where(valid_ratio, 1.0 / denom.clamp_min(1e-12), torch.ones_like(cv_band))
    else:
        scale_ratio = torch.ones_like(cv_band)

    has_wp = (
        obs.get("mv_write_point_pos") is not None
        and obs.get("mv_write_point_prev_pos") is not None
        and obs.get("mv_write_point_lo") is not None
        and obs.get("mv_write_point_hi") is not None
        and (
            obs.get("mv_write_point_slew_nom") is not None
            or obs.get("mv_write_point_slew") is not None
        )
    )
    if has_wp:
        eff_mv_pos = g("mv_write_point_pos")
        eff_mv_prev_pos = g("mv_write_point_prev_pos")
        eff_mv_lo = g("mv_write_point_lo")
        eff_mv_hi = g("mv_write_point_hi")
        eff_mv_slew = (
            g("mv_write_point_slew_nom")
            if obs.get("mv_write_point_slew_nom") is not None
            else g("mv_write_point_slew")
        )
    else:
        eff_mv_pos = mv_pos
        eff_mv_prev_pos = mv_prev_pos
        eff_mv_lo = mv_lo
        eff_mv_hi = mv_hi
        eff_mv_slew = mv_slew

    if obs.get("mv_confirmed") is not None:
        mv_solve_mask = mv_mask * (g("mv_confirmed") > 0.5).to(mv_mask.dtype)
    elif obs.get("mv_write_auth") is not None:
        mv_solve_mask = mv_mask * (g("mv_write_auth") > 0.5).to(mv_mask.dtype)
    else:
        mv_solve_mask = mv_mask

    slew_safe = eff_mv_slew.clamp_min(1e-9)
    # Dimensionless CV error & bounds in commissioning `scale0` units (identical in normalized & physical!)
    y_rel = ((cv_value - cv_target) / cv_band) * scale_ratio * cv_mask
    y_prev_rel = ((cv_prev - cv_target) / cv_band) * scale_ratio * cv_mask
    d_tgt = ((cv_target - cv_prev_target) / cv_band) * scale_ratio * cv_mask
    lo_rel = ((cv_lo - cv_target) / cv_band) * scale_ratio * cv_mask
    hi_rel = ((cv_hi - cv_target) / cv_band) * scale_ratio * cv_mask
    # Raw DV value in commissioning scale0 units (cv_target is 0 for DV rows in both coordinate systems)
    dv_val = ((cv_value - cv_target) / cv_band) * scale_ratio * cv_is_dv * cv_mask

    # Dimensionless MV moves & bounds in actual write-point slew units (invariant to dynamic [lo, hi] changes!)
    du_slew = ((eff_mv_pos - eff_mv_prev_pos) / slew_safe) * mv_mask
    u_lo_rel = ((eff_mv_lo - eff_mv_pos) / slew_safe) * mv_mask
    u_hi_rel = ((eff_mv_hi - eff_mv_pos) / slew_safe) * mv_mask

    return dict(
        unbatched=unbatched,
        y_rel=y_rel,
        y_prev_rel=y_prev_rel,
        d_tgt=d_tgt,
        lo_rel=lo_rel,
        hi_rel=hi_rel,
        dv_val=dv_val,
        tol_over_band=tol_over_band,
        scale_ratio=scale_ratio,
        cv_mask=cv_mask,
        cv_is_tracked=cv_is_tracked,
        cv_is_zone=cv_is_zone,
        cv_is_dv=cv_is_dv,
        cv_known=cv_known,
        cv_age=cv_age,
        cv_priority=cv_priority,
        mv_pos=eff_mv_pos,
        mv_prev_pos=eff_mv_prev_pos,
        mv_lo=eff_mv_lo,
        mv_hi=eff_mv_hi,
        mv_slew=eff_mv_slew,
        mv_mask=mv_mask,
        mv_solve_mask=mv_solve_mask,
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
    # Non-analyzer rows have age == 0; analyzer rows increment age (even by physical dt < 0.5) and drop back on fresh tick
    is_an = (cv_age > 1e-9) | (prev_age > 1e-9)
    an_fresh = cv_age <= prev_age + 1e-9
    return known & (~is_an | an_fresh)


def _slice_public_spec(spec: PublicSpec, indices: Sequence[int]) -> PublicSpec:
    """Slice batch-axis metadata on `PublicSpec` (such as 2D `mv_wiring_role_id`) for a bucket."""
    roles = spec.mv_wiring_role_id
    if roles is None:
        return spec
    if isinstance(roles, torch.Tensor):
        if roles.ndim == 2:
            idx_t = torch.as_tensor(list(indices), dtype=torch.long, device=roles.device)
            return replace(spec, mv_wiring_role_id=roles.index_select(0, idx_t).clone())
        return spec
    if isinstance(roles, np.ndarray):
        if roles.ndim == 2:
            return replace(spec, mv_wiring_role_id=roles[list(indices)].copy())
        return spec
    return spec


def _slice_obs_rows(
    obs: Obs,
    indices: list[int],
    idx_cpu: torch.Tensor,
    batch_size: int,
) -> Obs:
    """Slice batch axis 0 of every batched tensor/array in `obs` for a horizon bucket."""
    out: dict[str, Any] = {}
    idx_cache: dict[torch.device, torch.Tensor] = {idx_cpu.device: idx_cpu}
    for key, val in obs.items():
        if isinstance(val, torch.Tensor):
            if val.ndim >= 1 and int(val.shape[0]) == batch_size:
                idx_d = idx_cache.get(val.device)
                if idx_d is None:
                    idx_d = idx_cpu.to(device=val.device)
                    idx_cache[val.device] = idx_d
                out[key] = val.index_select(0, idx_d)
            else:
                out[key] = val
        elif isinstance(val, np.ndarray):
            if val.ndim >= 1 and int(val.shape[0]) == batch_size:
                out[key] = val[indices]
            else:
                out[key] = val
        else:
            out[key] = val
    return out  # type: ignore[return-value]


# ==============================================================================
# 1. Hold (0-point anchor)
# ==============================================================================
class Hold:
    """Zero-move baseline (0-point anchor of AIOGym Bench)."""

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
# 2. StaticMPC (100% zero-leakage commissioning-model DMC)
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
        steady_iters: int = 6,
        qp_iters: int = 8,
        steady_retry_iters: int = 18,
        qp_retry_iters: int = 16,
        on_unconverged: Literal["approx", "hold", "raise"] = "approx",
        rate_constraint_mode: Literal["box_approx", "slew_exact"] = "box_approx",
        block_execution: Literal["zoh", "ramp"] = "zoh",
    ) -> None:
        self._S_pub = model.S_pub.detach().clone()
        self._Sd_pub = model.Sd_pub.detach().clone()
        self._integ = model.integ.detach().clone()
        self._zwr = model.zone_weight_ratio.detach().clone()
        self.horizon = min(int(horizon) if horizon is not None else self._S_pub.shape[1] - 1, self._S_pub.shape[1] - 1)
        self.horizon_mode: Literal["batch", "per_unit"] = "batch"
        self.unit_horizons: tuple[int, ...] = (int(self.horizon),) * int(self._S_pub.shape[0])
        self._batch_size: int = int(self._S_pub.shape[0])
        self._nmv: int = int(self._S_pub.shape[3])
        self._buckets: Optional[tuple[tuple[list[int], torch.Tensor, "StaticMPC"], ...]] = None
        self.bias_gain = float(bias_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)
        self.spike_gate = float(spike_gate)
        self.use_dv_ff = bool(use_dv_ff)
        self.move_suppression = float(move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.use_steady_layer = bool(use_steady_layer)
        self.steady_iters = int(steady_iters)
        self.qp_iters = int(qp_iters)
        self.steady_retry_iters = int(steady_retry_iters)
        self.qp_retry_iters = int(qp_retry_iters)
        self.on_unconverged: Literal["approx", "hold", "raise"] = on_unconverged
        self.rate_constraint_mode: Literal["box_approx", "slew_exact"] = rate_constraint_mode
        self.block_execution: Literal["zoh", "ramp"] = block_execution
        self._audit = SolverAuditTracker()

        self._solver = DMCSolver(
            self._S_pub,
            horizon=self.horizon,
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
            integ=self._integ,
            zone_weight_ratio=self._zwr,
        )
        self._rebuild_shift_caches()
        self._reset_internal()

    def _rebuild_shift_caches(self) -> None:
        H = self.horizon
        dev, dt = self._S_pub.device, self._S_pub.dtype
        S_last = torch.where(
            self._integ[:, None, :, None],
            2.0 * self._S_pub[:, H : H + 1] - self._S_pub[:, H - 1 : H],
            self._S_pub[:, H : H + 1],
        )
        self._S_shift = torch.cat((self._S_pub[:, 1 : H + 1], S_last), dim=1)
        Sd_last = torch.where(
            self._integ[:, None, :, None],
            2.0 * self._Sd_pub[:, H : H + 1] - self._Sd_pub[:, H - 1 : H],
            self._Sd_pub[:, H : H + 1],
        )
        self._Sd_shift = torch.cat((self._Sd_pub[:, 1 : H + 1], Sd_last), dim=1)
        self._t_grid = torch.arange(H + 1, dtype=dt, device=dev)[None, :, None]

    @classmethod
    def _from_horizon_buckets(
        cls,
        buckets: Sequence[tuple[list[int], "StaticMPC"]],
        unit_horizons: Sequence[int],
    ) -> "StaticMPC":
        """Construct a zero-leakage multi-bucket `StaticMPC` dispatching each unit to its exact horizon bucket."""
        first = buckets[0][1]
        obj = object.__new__(cls)
        obj._spec = None
        obj.horizon_mode = "per_unit"
        obj.unit_horizons = tuple(int(h) for h in unit_horizons)
        obj.horizon = max(obj.unit_horizons)
        obj._batch_size = len(obj.unit_horizons)
        obj._nmv = int(first._nmv)
        obj._buckets = tuple(
            (list(idxs), torch.tensor(list(idxs), dtype=torch.long), sub_ctl)
            for idxs, sub_ctl in buckets
        )
        obj.bias_gain = first.bias_gain
        obj.integ_l1 = first.integ_l1
        obj.integ_l2 = first.integ_l2
        obj.spike_gate = first.spike_gate
        obj.use_dv_ff = first.use_dv_ff
        obj.move_suppression = first.move_suppression
        obj.zone_backoff = first.zone_backoff
        obj.use_steady_layer = first.use_steady_layer
        obj.steady_iters = first.steady_iters
        obj.qp_iters = first.qp_iters
        obj.steady_retry_iters = first.steady_retry_iters
        obj.qp_retry_iters = first.qp_retry_iters
        obj.on_unconverged = first.on_unconverged
        obj.rate_constraint_mode = first.rate_constraint_mode
        obj.block_execution = first.block_execution
        obj._audit = SolverAuditTracker()
        return obj

    @classmethod
    def from_batch(
        cls,
        batch: ProcessBatch,
        *,
        horizon: int = DEFAULT_HORIZON,
        auto_horizon: bool = True,
        horizon_mode: Literal["batch", "per_unit"] = "batch",
        robust: bool = False,
        **kwargs,
    ) -> "StaticMPC":
        """Extract frozen t=0 commissioning `NominalModel` from `batch` and discard `batch` completely.

        Args:
            batch: Source `ProcessBatch` for t=0 commissioning linearization only (never retained).
            horizon: Requested DMC prediction horizon.
            auto_horizon: Expand horizon automatically when transport dead times are long.
            horizon_mode:
                - ``"batch"`` (default, bit-exact legacy compatibility): uses a single batch-wide
                  scalar `effective_horizon(batch, horizon, seg=0)` across all units.
                - ``"per_unit"`` (#736): computes strictly unit-isolated `effective_unit_horizons`,
                  groups units sharing identical effective horizon into vectorized buckets, and
                  dispatches `reset` / `resume` / `restart` / `act` back into original batch order
                  so batched runs match solo `batch.select_units([i])` runs regardless of peers.
            robust: When `True`, applies standard industrial commissioning damping
                (`move_suppression=3.0`, `bias_gain=0.35`, `integ_l1=0.35`, `integ_l2=0.03`,
                `horizon>=60`) using ONLY the frozen t=0 model.
        """
        if horizon_mode not in ("batch", "per_unit"):
            raise ValueError(
                f"Unsupported horizon_mode={horizon_mode!r}; expected 'batch' or 'per_unit'"
            )
        if robust:
            horizon = max(int(horizon), 60)
            kwargs.setdefault("move_suppression", 3.0)
            kwargs.setdefault("bias_gain", 0.35)
            kwargs.setdefault("integ_l1", 0.35)
            kwargs.setdefault("integ_l2", 0.03)
        if horizon_mode == "batch":
            eff_h = effective_horizon(batch, horizon, seg=0) if auto_horizon else int(horizon)
            nom = _commissioning_nominal_model(batch, horizon=eff_h, per_unit_integrator=False)
            ctl = cls(nom, horizon=eff_h, **kwargs)
            ctl.horizon_mode = "batch"
            ctl.unit_horizons = (int(eff_h),) * int(batch.n)
            return ctl

        unit_hs = (
            effective_unit_horizons(batch, horizon, seg=0)
            if auto_horizon
            else [max(1, int(horizon))] * int(batch.n)
        )
        buckets_map: dict[int, list[int]] = {}
        for u_i, h_i in enumerate(unit_hs):
            buckets_map.setdefault(int(h_i), []).append(u_i)

        if len(buckets_map) == 1:
            only_h = int(unit_hs[0])
            nom = _commissioning_nominal_model(batch, horizon=only_h, per_unit_integrator=True)
            ctl = cls(nom, horizon=only_h, **kwargs)
            ctl.horizon_mode = "per_unit"
            ctl.unit_horizons = tuple(int(h) for h in unit_hs)
            return ctl

        bucket_ctls: list[tuple[list[int], StaticMPC]] = []
        for h_b, idxs_b in buckets_map.items():
            sub_b = batch.select_units(idxs_b)
            sub_nom = _commissioning_nominal_model(sub_b, horizon=h_b, per_unit_integrator=True)
            sub_ctl = cls(sub_nom, horizon=h_b, **kwargs)
            sub_ctl.horizon_mode = "per_unit"
            sub_ctl.unit_horizons = (int(h_b),) * len(idxs_b)
            bucket_ctls.append((idxs_b, sub_ctl))
        return cls._from_horizon_buckets(bucket_ctls, unit_hs)

    def _reset_internal(self) -> None:
        self._y_free: Optional[torch.Tensor] = None  # (B, H+1, ncv): predictions for k..k+H
        self._prev_age: Optional[torch.Tensor] = None
        self._prev_dv: Optional[torch.Tensor] = None
        self._spike_armed: Optional[torch.Tensor] = None
        self._audit.reset()

    def solver_audit(self) -> dict[str, Any]:
        """Return cumulative per-episode solver convergence, retry, and feasibility diagnostics."""
        if self._buckets is None:
            return self._audit.summary()
        sub_audits = [(idxs, sub_ctl.solver_audit()) for idxs, _, sub_ctl in self._buckets]
        first_a = sub_audits[0][1]
        sum_fields = (
            "unit_steps",
            "steady_primary_unconverged",
            "steady_retried",
            "steady_unconverged",
            "qp_primary_unconverged",
            "qp_retried",
            "qp_unconverged",
            "any_unconverged",
            "exact_actions",
            "approx_actions",
            "fallback_actions",
            "infeasible_actions",
            "inter_knot_slew_violated",
            "post_clamped_knots",
            "plan_timing_inexecutable",
        )
        max_fields = (
            "max_steady_iters_used",
            "max_qp_iters_used",
            "max_steady_kkt_residual",
            "max_qp_kkt_residual",
        )
        out: dict[str, Any] = {
            "solver_version": first_a["solver_version"],
            "policy": first_a["policy"],
            "rate_constraint_mode": first_a["rate_constraint_mode"],
            "block_execution": first_a["block_execution"],
            "steady_budget": list(first_a["steady_budget"]),
            "qp_budget": list(first_a["qp_budget"]),
        }
        for fk in sum_fields:
            out[fk] = int(sum(int(a[fk]) for _, a in sub_audits))
        for fk in max_fields:
            vals = [a[fk] for _, a in sub_audits]
            out[fk] = max(vals) if vals else 0
        out["exact_converged"] = bool(out["any_unconverged"] == 0)
        out["rate_constrained_exact"] = bool(
            out["any_unconverged"] == 0
            and out["rate_constraint_mode"] == "slew_exact"
            and out["inter_knot_slew_violated"] == 0
            and out["post_clamped_knots"] == 0
            and out["plan_timing_inexecutable"] == 0
        )
        has_per_unit = any(bool(a["per_unit_unconverged"]) for _, a in sub_audits)
        if has_per_unit:
            per_u = [0] * self._batch_size
            for idxs, a in sub_audits:
                sub_pu = a["per_unit_unconverged"]
                if len(sub_pu) == len(idxs):
                    for loc_i, orig_u in enumerate(idxs):
                        per_u[orig_u] = int(sub_pu[loc_i])
            out["per_unit_unconverged"] = per_u
        else:
            out["per_unit_unconverged"] = []
        return out

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec
        if self._buckets is not None:
            for idxs, _, sub_ctl in self._buckets:
                sub_ctl.reset(_slice_public_spec(spec, idxs))
            return
        self._reset_internal()

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        if self._buckets is not None:
            for idxs, _, sub_ctl in self._buckets:
                sub_ctl.resume(_slice_public_spec(spec, idxs))
            return
        # Keep observer & free-response state continuously across windows (`own-stay`)

    def restart(self, failed_mask: torch.Tensor) -> None:
        if self._buckets is not None:
            for _, idx_cpu, sub_ctl in self._buckets:
                sub_ctl.restart(failed_mask.index_select(0, idx_cpu.to(device=failed_mask.device)))
            return
        if self._y_free is not None:
            m = failed_mask.to(self._y_free.device, torch.bool)
            self._y_free = torch.where(m[:, None, None], torch.full_like(self._y_free, float("nan")), self._y_free)
            if self._prev_age is not None:
                self._prev_age = torch.where(m[:, None], torch.zeros_like(self._prev_age), self._prev_age)
            if self._spike_armed is not None:
                self._spike_armed = torch.where(m[:, None], torch.zeros_like(self._spike_armed), self._spike_armed)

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
                steady_iters=self.steady_iters,
                qp_iters=self.qp_iters,
                steady_retry_iters=self.steady_retry_iters,
                qp_retry_iters=self.qp_retry_iters,
                on_unconverged=self.on_unconverged,
                rate_constraint_mode=self.rate_constraint_mode,
                block_execution=self.block_execution,
                integ=self._integ,
                zone_weight_ratio=self._zwr,
            )
            self._rebuild_shift_caches()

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

        # 3. Superpose realized MV move from previous decision (lags 1..H+1) using cached S_shift
        y_free = y_free + torch.einsum("blij,bj->bli", self._S_shift, du)

        # 4. Superpose public measured DV changes (zero when blind or DV unknown) using cached Sd_shift
        dv_ok = (cv_is_dv > 0.5) & (cv_known > 0.5) & (cv_mask > 0.5)
        if self.use_dv_ff and bool(dv_ok.any()):
            ddv = torch.where(dv_ok, dv_val - self._prev_dv, torch.zeros_like(dv_val))
            y_free = y_free + torch.einsum("blir,br->bli", self._Sd_shift, ddv)
        self._prev_dv = torch.where(dv_ok, dv_val, self._prev_dv)

        # 5. Offset-free disturbance observer with bad-value, analyzer-hold & 1-tick spike gating
        innov = (y_rel - y_free[:, 0]) * cv_mask
        is_an = cv_age > 1e-9
        # Single-tick spike rejection on non-analyzer rows: confirm on second tick before trusting huge jump
        if self.spike_gate > 0:
            big_jump = fresh & (~is_an) & (innov.abs() > self.spike_gate)
            skip_spike = big_jump & (~self._spike_armed)
            self._spike_armed = torch.where(fresh, big_jump & (~self._spike_armed), self._spike_armed)
            upd = fresh & (~skip_spike)
        else:
            upd = fresh

        u_f = upd.to(dt)
        # Self-regulating: constant output bias update; Integrating: height (L1) + rate (L2) double-integrator update
        sr_corr = (self.bias_gain * innov * u_f)[:, None, :]
        ig_corr = (self.integ_l1 * innov * u_f)[:, None, :] + (self.integ_l2 * innov * u_f)[:, None, :] * self._t_grid
        corr = torch.where(self._integ[:, None, :], ig_corr, sr_corr)
        self._y_free = y_free + corr

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        if self._buckets is not None:
            mv_ref = obs["mv_pos"]
            mv_t = mv_ref if isinstance(mv_ref, torch.Tensor) else torch.as_tensor(mv_ref)
            if mv_t.ndim != 2 or int(mv_t.shape[0]) != self._batch_size:
                raise ValueError(
                    f"Per-unit StaticMPC expected batched obs with leading batch size {self._batch_size}, "
                    f"got mv_pos shape {tuple(mv_t.shape)}"
                )
            out_buf: Optional[torch.Tensor] = None
            for idxs, idx_cpu, sub_ctl in self._buckets:
                sub_obs = _slice_obs_rows(obs, idxs, idx_cpu, self._batch_size)
                sub_a = sub_ctl.act(sub_obs)
                if out_buf is None:
                    out_buf = torch.empty(
                        (self._batch_size, int(sub_a.shape[-1])),
                        dtype=sub_a.dtype,
                        device=sub_a.device,
                    )
                out_buf.index_copy_(0, idx_cpu.to(device=out_buf.device), sub_a)
            assert out_buf is not None
            return out_buf
        sig = _extract_public_signals(obs, ref_zwr=self._zwr)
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
            mv_mask=sig["mv_solve_mask"],
            slew_scale=1.0,
            full_plan=False,
        )
        self._audit.record(self._solver)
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
        self._ref_zwr: Optional[torch.Tensor] = None
        self._identified_model: Optional[NominalModel] = None

    @property
    def identified_model(self) -> Optional[NominalModel]:
        return self._identified_model

    def solver_audit(self) -> dict[str, Any]:
        if self._mpc is not None:
            return self._mpc.solver_audit()
        return SolverAuditTracker().summary()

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
            # Spike rejection on dy_all[:, :, i] (masked strictly over valid fresh samples!)
            dy_i = dy_all[:, :, i]
            valid_dy = torch.where(w_i > 0.5, dy_i.abs(), torch.full_like(dy_i, float("nan")))
            med = torch.nanmedian(valid_dy, dim=1, keepdim=True).values.nan_to_num(0.2).clamp_min(0.2)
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
        zwr_id = (
            self._ref_zwr.to(device=dev, dtype=dt) * sig["cv_mask"]
            if self._ref_zwr is not None
            else torch.ones(B, ncv, dtype=dt, device=dev) * sig["cv_mask"]
        )
        nom = NominalModel(
            S_pub=S_id.to(dt),
            Sd_pub=Sd_id.to(dt),
            gain_pub=S_id[:, -1].to(dt),
            integ=integ_est,
            zone_weight_ratio=zwr_id,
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
        if self._mpc is not None:
            return self._mpc.act(obs)

        if self._ref_zwr is None:
            sig0 = _extract_public_signals(obs)
            r0 = sig0["tol_over_band"]
            self._ref_zwr = torch.where(
                (sig0["cv_mask"] > 0.5) & (r0 > 1e-12),
                1.0 / r0.clamp_min(1e-12),
                torch.ones_like(r0),
            ).detach().clone()
        sig = _extract_public_signals(obs, ref_zwr=self._ref_zwr)
        mv_mask = sig["mv_mask"]
        B, nmv = mv_mask.shape
        dev, dt = mv_mask.device, mv_mask.dtype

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
        spike_gate: float = 4.0,
        zone_backoff: float = 0.2,
        steady_iters: int = 6,
        qp_iters: int = 8,
        steady_retry_iters: int = 18,
        qp_retry_iters: int = 16,
        on_unconverged: Literal["approx", "hold", "raise"] = "approx",
        rate_constraint_mode: Literal["box_approx", "slew_exact"] = "box_approx",
        block_execution: Literal["zoh", "ramp"] = "zoh",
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
        self.spike_gate = float(spike_gate)
        self.zone_backoff = float(zone_backoff)
        self.steady_iters = int(steady_iters)
        self.qp_iters = int(qp_iters)
        self.steady_retry_iters = int(steady_retry_iters)
        self.qp_retry_iters = int(qp_retry_iters)
        self.on_unconverged: Literal["approx", "hold", "raise"] = on_unconverged
        self.rate_constraint_mode: Literal["box_approx", "slew_exact"] = rate_constraint_mode
        self.block_execution: Literal["zoh", "ramp"] = block_execution
        self._audit = SolverAuditTracker()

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
        nom = _commissioning_nominal_model(batch, horizon=eff_h, per_unit_integrator=False)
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
        self._ddv_buf = torch.zeros(B, H, ncv, dtype=dt, device=dev)
        self._hd0 = self._Sd0[:, 1 : H + 1] - self._Sd0[:, :H]
        self._y_free: Optional[torch.Tensor] = None
        self._prev_age: Optional[torch.Tensor] = None
        self._prev_dv: Optional[torch.Tensor] = None
        self._prev_known: Optional[torch.Tensor] = None
        self._spike_armed: Optional[torch.Tensor] = None
        self._step_k: int = 0
        self._audit.reset()
        self._solver = DMCSolver(
            self._S_cur,
            horizon=H,
            move_suppression=self.move_suppression,
            zone_backoff=self.zone_backoff,
            steady_iters=self.steady_iters,
            qp_iters=self.qp_iters,
            steady_retry_iters=self.steady_retry_iters,
            qp_retry_iters=self.qp_retry_iters,
            on_unconverged=self.on_unconverged,
            rate_constraint_mode=self.rate_constraint_mode,
            block_execution=self.block_execution,
            integ=self._integ,
            zone_weight_ratio=self._zwr,
        )
        self._rebuild_shift_caches()

    def solver_audit(self) -> dict[str, Any]:
        """Return cumulative per-episode solver convergence, retry, and feasibility diagnostics."""
        return self._audit.summary()

    def _rebuild_shift_caches(self) -> None:
        H = self.horizon
        dev, dt = self._S_cur.device, self._S_cur.dtype
        S_last = torch.where(
            self._integ[:, None, :, None],
            2.0 * self._S_cur[:, H : H + 1] - self._S_cur[:, H - 1 : H],
            self._S_cur[:, H : H + 1],
        )
        self._S_shift = torch.cat((self._S_cur[:, 1 : H + 1], S_last), dim=1)
        Sd_last = torch.where(
            self._integ[:, None, :, None],
            2.0 * self._Sd0[:, H : H + 1] - self._Sd0[:, H - 1 : H],
            self._Sd0[:, H : H + 1],
        )
        self._Sd_shift = torch.cat((self._Sd0[:, 1 : H + 1], Sd_last), dim=1)
        self._t_grid = torch.arange(H + 1, dtype=dt, device=dev)[None, :, None]

    def restart(self, failed_mask: torch.Tensor) -> None:
        if self._y_free is not None:
            m = failed_mask.to(self._y_free.device, torch.bool)
            self._y_free = torch.where(m[:, None, None], torch.full_like(self._y_free, float("nan")), self._y_free)
            self._du_buf = torch.where(m[:, None, None], torch.zeros_like(self._du_buf), self._du_buf)
            self._ddv_buf = torch.where(m[:, None, None], torch.zeros_like(self._ddv_buf), self._ddv_buf)
            if self._prev_age is not None:
                self._prev_age = torch.where(m[:, None], torch.zeros_like(self._prev_age), self._prev_age)
            if self._prev_known is not None:
                self._prev_known = torch.where(m[:, None], torch.zeros_like(self._prev_known), self._prev_known)
            if self._spike_armed is not None:
                self._spike_armed = torch.where(m[:, None], torch.zeros_like(self._spike_armed), self._spike_armed)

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
        sig = _extract_public_signals(obs, ref_zwr=self._zwr)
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
            self._prev_known = (cv_known > 0.5).clone()
            self._spike_armed = torch.zeros(B, ncv, dtype=torch.bool, device=dev)
            self._step_k = 0
        else:
            restarted = torch.isnan(self._y_free[:, 0, 0])
            if bool(restarted.any()):
                init_y = torch.where(cv_known > 0.5, y_rel, torch.zeros_like(y_rel))
                self._y_free = torch.where(restarted[:, None, None], init_y[:, None, :].expand(B, H + 1, ncv), self._y_free)
                self._prev_dv = torch.where(restarted[:, None], dv_val, self._prev_dv)

            # Push realized du and ddv into shift buffers (index 0 = most recent lag 1)
            self._du_buf = torch.cat((du[:, None, :], self._du_buf[:, :-1, :]), dim=1)

            dv_ok = (cv_is_dv > 0.5) & (cv_known > 0.5) & (cv_mask > 0.5)
            ddv = torch.where(dv_ok, dv_val - self._prev_dv, torch.zeros_like(dv_val))
            self._prev_dv = torch.where(dv_ok, dv_val, self._prev_dv)
            self._ddv_buf = torch.cat((ddv[:, None, :], self._ddv_buf[:, :-1, :]), dim=1)

            # Remove full multi-lag known DV response from dy_obs before RLS update
            dy_dv = torch.einsum("blir,blr->bi", self._hd0, self._ddv_buf)
            dy_obs = (y_rel - y_prev_rel) - dy_dv

            # Online RLS parameter update (skip post-outage multi-step jumps & extreme glitches, allow analyzer ticks!)
            known_now = cv_known > 0.5
            rls_valid = fresh & (self._prev_known if self._prev_known is not None else known_now) & (~restarted[:, None])
            if self.spike_gate > 0:
                rls_valid = rls_valid & (dy_obs.abs() <= max(self.innov_clip, self.spike_gate * 3.0))
            updated = self._rls_update(dy_obs, rls_valid, mv_mask, cv_mask)
            self._prev_known = known_now.clone()
            self._step_k += 1
            if updated and (self._step_k % self.rebuild_every == 0):
                self._S_cur = self._S_base * self._theta[:, None, :, :].to(dt)
                self._solver.update_model(self._S_cur)
                self._rebuild_shift_caches()

            # Free-response propagation using current adapted step response `self._S_cur`
            tail = torch.where(
                self._integ[:, None, :],
                2.0 * self._y_free[:, -1:] - self._y_free[:, -2:-1],
                self._y_free[:, -1:],
            )
            y_free = torch.cat((self._y_free[:, 1:], tail), dim=1) - d_tgt[:, None, :]
            y_free = y_free + torch.einsum("blij,bj->bli", self._S_shift, du)

            if bool(dv_ok.any()):
                y_free = y_free + torch.einsum("blir,br->bli", self._Sd_shift, ddv)

            innov = (y_rel - y_free[:, 0]) * cv_mask
            is_an = cv_age > 1e-9
            if self.spike_gate > 0 and self._spike_armed is not None:
                big_jump = fresh & (~is_an) & (innov.abs() > self.spike_gate)
                skip_spike = big_jump & (~self._spike_armed)
                self._spike_armed = torch.where(fresh, big_jump & (~self._spike_armed), self._spike_armed)
                upd = fresh & (~skip_spike)
            else:
                upd = fresh
            u_f = upd.to(dt)
            sr_corr = (self.bias_gain * innov * u_f)[:, None, :]
            ig_corr = (self.integ_l1 * innov * u_f)[:, None, :] + (self.integ_l2 * innov * u_f)[:, None, :] * self._t_grid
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
            mv_mask=sig["mv_solve_mask"],
            slew_scale=1.0,
            full_plan=False,
        )
        self._audit.record(self._solver)
        return out[0] if sig["unbatched"] else out
