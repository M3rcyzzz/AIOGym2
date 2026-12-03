"""Causal privileged 100-point Oracle controllers and frozen anchor generator for AIOGym-Bench H5.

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

import hashlib
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import torch

from hflash.control.dmc import DMCSolver, StepResponseModel, effective_horizon, step_responses
from hflash.core.linear_kernel import HUBER, huber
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
    ) -> None:
        self.horizon = int(horizon)
        self.move_suppression = float(move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.relinearize_every = max(1, int(relinearize_every))
        self.use_steady_layer = bool(use_steady_layer)
        self.auto_horizon = bool(auto_horizon)
        self.fast_mech_free = bool(fast_mech_free)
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

    def reset(self, batch: ProcessBatch) -> None:
        self._solver = None
        self._sr = None
        self._last_seg = None
        self._last_k = -10**9
        self._y_free = None
        self._prev_u = None
        self._last_step_k = -10**9

    def resume(self, batch: ProcessBatch) -> None:
        # New window carries fresh segment schedule; force clean relinearization at step 0 of new window
        self._solver = None
        self._sr = None
        self._last_seg = None
        self._last_k = -10**9
        self._y_free = None
        self._prev_u = None
        self._last_step_k = -10**9

    @torch.no_grad()
    def _ensure_model(self, batch: ProcessBatch, fz: ProcessBatch, state: SimState, k: int) -> tuple[StepResponseModel, DMCSolver]:
        seg = batch.seg_at(k)
        ramp_active = (batch.ramp[batch.ar, seg] > 0) & (k < batch.seg_k[batch.ar, seg] + batch.ramp[batch.ar, seg].ceil().long())
        P0 = fz.params(torch.zeros(fz.n, dtype=torch.long, device=fz.device))
        is_nl = bool(
            len(batch.mech_groups) > 0
            or (batch.c["warp"] > 0).any()
            or ("curve_kind" in batch.c and (batch.c["curve_kind"] > 0).any())
            or ((P0["gam"] - 1.0).abs() > 1e-4).any()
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
                integ=sr.integ,
                zone_weight_ratio=sr.zone_weight_ratio_pub,
            )
            self._sr = sr
            self._solver = solver
            self._last_seg = seg.clone()
            self._last_k = int(k)
        assert self._sr is not None and self._solver is not None
        return self._sr, self._solver

    @torch.no_grad()
    def _calm_free_response(self, fz: ProcessBatch, state: SimState, k: int, horizon: int) -> torch.Tensor:
        """Roll out frozen causal plant with zero MV moves and zero future noise to get exact free response."""
        st = state.clone()
        zero_a = torch.zeros(fz.n, fz.nmv, dtype=fz.dtype, device=fz.device)
        ys = []
        for j in range(horizon):
            st, _ = step_pure(fz, st, zero_a, k + j, guard_mode="static_guarded", calm=True, unpermute=False)
            ys.append(st.yt)
        return torch.stack(ys, dim=1)  # (B, H, ncv)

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
    ) -> torch.Tensor:
        """Compute canonical-order planned MV positions `(plan_horizon, B, nmv)` for warm-starting `OracleNMPC`."""
        H_out = int(plan_horizon or self.horizon)
        fz = batch.freeze_at(k)
        sr, solver = self._ensure_model(batch, fz, state, k)
        if self.fast_mech_free and len(fz.mech_groups) > 0:
            y_free_raw = self._dmc_free_response(sr, state, k, solver.P)
        else:
            y_free_raw = self._calm_free_response(fz, state, k, solver.P)

        c = fz.c
        t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=fz.device))
        scale = t_task["scale"].clamp_min(1e-12)
        tgt = state.target
        y_free_rel = (y_free_raw - tgt[:, None, :]) / scale[:, None, :]
        z_lo_rel = (t_task["lo"] - tgt) / scale
        z_hi_rel = (t_task["hi"] - tgt) / scale
        slew = c["slew"].clamp_min(1e-12)
        u_lo_rel = (t_task["ulo"] - state.u) / slew
        u_hi_rel = (t_task["uhi"] - state.u) / slew
        stick_mv, _ = _active_actuator_faults(fz)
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
            slew_scale=1.0,
            full_plan=True,
        )  # (B, M, nmv) cumulative moves in slew units at knots solver.MT
        u_knots = torch.minimum(
            torch.maximum(state.u[:, None, :] + X_slew * slew[:, None, :], t_task["ulo"][:, None, :]),
            t_task["uhi"][:, None, :],
        )  # (B, M, nmv)
        mt = torch.tensor(solver.MT, device=fz.device, dtype=torch.long)
        j_idx = (torch.searchsorted(mt, torch.arange(H_out, device=fz.device), right=True) - 1).clamp_min(0)
        return u_knots[:, j_idx, :].transpose(0, 1).contiguous()  # (H_out, B, nmv)

    @torch.no_grad()
    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Obs) -> torch.Tensor:
        """Compute strictly causal exact-model DMC move `(B, nmv)` in public MV order."""
        U_plan = self.plan_positions(batch, state, k, plan_horizon=1)  # (1, B, nmv)
        c = batch.c
        _, slew_mult = _active_actuator_faults(batch.freeze_at(k))
        slew_eff = (c["slew"] * slew_mult).clamp_min(1e-12)
        a_can = ((U_plan[0] - state.u) / slew_eff).clamp(-1.0, 1.0) * c["mvm"]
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
        guard_mode: Literal["adaptive", "static_guarded", "fixed"] = "static_guarded",
        return_sqp: bool = False,
    ) -> Any:
        """Exact nonlinear Huber control objective along planned canonical MV positions `U (H, B, nmv)`."""
        assert self._w is not None and self._backoff is not None
        c = fz.c
        H, B, nmv = U.shape
        ncv = fz.ncv
        slew = c["slew"].clamp_min(1e-12)
        mvm = c["mvm"]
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

        if return_sqp:
            g_y = torch.zeros(B, H, ncv, dtype=torch.float64, device=U.device)
            h_y = torch.zeros(B, H, ncv, dtype=torch.float64, device=U.device)
            u_seq = torch.zeros(H, B, nmv, dtype=torch.float64, device=U.device)
            st_mid: Optional[SimState] = None
            j_mid = min(4, max(0, H // 3))

        for j in range(H):
            u_prev = st.u
            a = ((U[j] - u_prev) / slew).clamp(-1.0, 1.0) * mvm
            st, out = step_pure(fz, st, a, k0 + j, guard_mode=guard_mode, calm=True, unpermute=False)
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
                inv_b = (1.0 / band).to(torch.float64)
                inv_b2 = inv_b * inv_b
                alive = (~stopped).to(torch.float64)[:, None]
                # 1. Exact Huber IRLS gradient & secant curvature for tracking rows
                huber_d = (HUBER + torch.where(rst, torch.zeros_like(out.alo), torch.maximum(-out.alo, out.ahi))).to(torch.float64)
                erc = out.erc.to(torch.float64)
                wt = (float(wj.item()) * (cvw / n_row[:, None]) * trk).to(torch.float64) * alive
                gy = wt * (2.0 * erc.clamp(-huber_d, huber_d)) * inv_b
                hy = wt * (2.0 * huber_d / erc.abs().clamp_min(huber_d)) * inv_b2

                # 2. Exact Huber IRLS for hard zone (weight 10.0) + backoff safety margin (weight 2.0)
                if has_zon:
                    wz = (float(wj.item()) * 10.0 / n_row[:, None] * zon).to(torch.float64) * alive
                    v_lo = (((out.zlo - st.yt).clamp_min(0.0)) / band * zon).to(torch.float64)
                    v_hi = (((st.yt - out.zhi).clamp_min(0.0)) / band * zon).to(torch.float64)
                    m_lo = (v_lo > 0.0).to(torch.float64)
                    m_hi = (v_hi > 0.0).to(torch.float64)
                    gy = gy - m_lo * wz * (2.0 * v_lo.clamp_max(HUBER)) * inv_b
                    hy = hy + m_lo * wz * (2.0 * HUBER / v_lo.clamp_min(HUBER)) * inv_b2
                    gy = gy + m_hi * wz * (2.0 * v_hi.clamp_max(HUBER)) * inv_b
                    hy = hy + m_hi * wz * (2.0 * HUBER / v_hi.clamp_min(HUBER)) * inv_b2

                    ws = (float(wj.item()) * 2.0 / n_row[:, None] * zon).to(torch.float64) * alive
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
    ) -> torch.Tensor:
        """Run K >= 3 pure `torch.no_grad()` Huber-IRLS Gauss-Newton SQP steps on exact Huber loss."""
        assert self._eta is not None and self._w is not None
        H, B, nmv = U0.shape
        mvm = fz.c["mvm"]
        knots = _sqp_knots(H)
        M = len(knots)
        n_var = M * nmv
        eye_v = torch.eye(n_var, dtype=torch.float64, device=U0.device)[None]
        slew64 = slew.to(torch.float64).clamp_min(1e-12)
        inv_slew2 = (1.0 / (slew64 * slew64)) * mvm.to(torch.float64)
        inv_slew2_k = inv_slew2[:, None, :].expand(B, M, nmv).reshape(B, n_var)
        mvm_k = mvm[:, None, :].expand(B, M, nmv).reshape(B, n_var).to(torch.float64)
        n_row = (fz.c["trk"] + fz.c["zon"]).sum(dim=-1).clamp_min(1.0).to(torch.float64)
        is_nl = bool(
            len(fz.mech_groups) > 0
            or (fz.c["warp"] > 0).any()
            or ("curve_kind" in fz.c and (fz.c["curve_kind"] > 0).any())
        )

        # Reuse cached local linearization from ExactLinearNow if available at matching horizon, else compute at state0
        sr_cached = self._linear._sr
        if sr_cached is not None and sr_cached.S.shape[1] > H:
            sr_S = sr_cached.S[:, : H + 1]
        else:
            sr_S = step_responses(fz, seg=0, k=0, horizon=H, state=state0, apply_public_perm=False).S
        A = _build_knot_jacobian(sr_S, H, knots, mvm)

        U = U0.clone()
        J, g_y, h_y, u_seq, st_mid = self._rollout_huber_cost(fz, state0, k0, U, return_sqp=True)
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

            # Move-suppression penalty gradient & curvature at knots
            du_k = torch.zeros(B, M, nmv, dtype=torch.float64, device=U.device)
            for mi, tm in enumerate(knots):
                u_prev_m = u_init64 if tm == 0 else u_seq[tm - 1]
                du_k[:, mi, :] = u_seq[tm] - u_prev_m
            w_mv = (0.002 / n_row)[:, None] * inv_slew2_k
            g_gn = g_gn + w_mv * du_k.reshape(B, n_var)
            # Levenberg-Marquardt damping inversely scaled by per-episode trust region eta
            lam_lm = (0.15 / self._eta.to(torch.float64).clamp_min(0.05))[:, None] * inv_slew2_k.clamp_min(1.0)
            diag_reg = w_mv + lam_lm + (1.0 - mvm_k)
            H_sys = H_gn + torch.diag_embed(diag_reg) + 1e-8 * eye_v

            try:
                step_flat = -torch.linalg.solve(H_sys, g_gn.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                step_flat = -g_gn / diag_reg.clamp_min(1e-6)
            step_flat = step_flat.nan_to_num(0.0, 0.0, 0.0) * mvm_k
            dtheta = step_flat.reshape(B, M, nmv)

            # Trust-region clip in slew units
            max_step = (self._eta.to(torch.float64) * 1.5)[:, None, None] * slew64[:, None, :]
            dtheta = torch.minimum(torch.maximum(dtheta, -max_step), max_step)
            dU_full = _expand_knot_increments(dtheta.to(U.dtype), H, knots)

            # Evaluate full SQP step (alpha=1.0), with damped line-search fallback (alpha=0.35) where needed
            U_c1 = torch.minimum(torch.maximum(U + dU_full, ulo[None, :, :]), uhi[None, :, :])
            J_c1, gy1, hy1, useq1, stmid1 = self._rollout_huber_cost(fz, state0, k0, U_c1, return_sqp=True)
            ok1 = (J_c1 < J - 1e-10) & torch.isfinite(J_c1)

            if bool((~ok1).any()):
                U_c2 = torch.minimum(torch.maximum(U + 0.35 * dU_full, ulo[None, :, :]), uhi[None, :, :])
                J_c2, gy2, hy2, useq2, stmid2 = self._rollout_huber_cost(fz, state0, k0, U_c2, return_sqp=True)
                use2 = (~ok1) & (J_c2 < J - 1e-10) & torch.isfinite(J_c2)
                ok = ok1 | use2
                U_pick = torch.where(use2[None, :, None], U_c2, U_c1)
                J_pick = torch.where(use2, J_c2, J_c1)
                gy_pick = torch.where(use2[:, None, None], gy2, gy1)
                hy_pick = torch.where(use2[:, None, None], hy2, hy1)
                useq_pick = torch.where(use2[None, :, None], useq2, useq1)
                stmid_pick = stmid2 if bool(use2.all()) else stmid1
            else:
                ok = ok1
                U_pick, J_pick, gy_pick, hy_pick, useq_pick, stmid_pick = U_c1, J_c1, gy1, hy1, useq1, stmid1

            U = torch.where(ok[None, :, None], U_pick, U)
            J = torch.where(ok, J_pick, J)
            g_y = torch.where(ok[:, None, None], gy_pick, g_y)
            h_y = torch.where(ok[:, None, None], hy_pick, h_y)
            u_seq = torch.where(ok[None, :, None], useq_pick, u_seq)
            if bool(ok.any()):
                st_mid = stmid_pick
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

        if k % self.every == 0:
            fz = batch.freeze_at(k)
            t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=fz.device))
            ulo, uhi = t_task["ulo"], t_task["uhi"]

            # Warm-start candidates: stationary Hold, shifted previous plan, and scaled ExactLinearNow plans
            U_lin = self._linear.plan_positions(batch, state, k, plan_horizon=H_eff)
            u0 = state.u[None, :, :]
            cands = [
                torch.minimum(torch.maximum(u0.expand_as(U_lin), ulo[None]), uhi[None]),
                torch.minimum(torch.maximum(self._plan, ulo[None]), uhi[None]),
            ]
            for g_scale in self.gains:
                cands.append(torch.minimum(torch.maximum(u0 + g_scale * (U_lin - u0), ulo[None]), uhi[None]))

            cand_costs = torch.stack(
                [self._rollout_huber_cost(fz, state, k, U_c, guard_mode="static_guarded") for U_c in cands],
                dim=0,
            )  # (R, B)
            best_idx = cand_costs.argmin(dim=0)  # (B,)
            stacked = torch.stack(cands, dim=0)  # (R, H, B, nmv)
            ar = torch.arange(batch.n, device=batch.device)
            U_best = stacked[best_idx, :, ar, :].transpose(0, 1).contiguous()  # (H, B, nmv)

            self._plan = self._optimize_plan(fz, state, k, U_best, ulo, uhi, slew)

        a_can = ((self._plan[0] - state.u) / slew).clamp(-1.0, 1.0) * c["mvm"]
        # Shift plan forward for step k + 1
        self._plan = torch.cat((self._plan[1:], self._plan[-1:]), dim=0)
        if batch.mv_perm is not None:
            return permute_action(a_can, batch.mv_perm)
        return a_can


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

    ex_kw = dict(exact_cfg or {})
    exact_ctl = ExactLinearNow(**ex_kw)
    nmpc_ctl = OracleNMPC(**(oracle_cfg or {}))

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
        res_static = pub_runner.run(batches, StaticMPC.from_batch(batches[0], horizon=h_pub, robust=is_mech), steps=n_steps)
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
                    ExactLinearNow(horizon=sub_h, move_suppression=4.0, zone_backoff=0.10, relinearize_every=10, auto_horizon=False),
                ),
                (
                    "exact_linear_heavy",
                    ExactLinearNow(horizon=sub_h, move_suppression=15.0, zone_backoff=0.10, relinearize_every=8, auto_horizon=False),
                ),
            ]
            for cname, rctl in fast_ref_ctls:
                res_sub = priv_runner.run(sub_batches, rctl, steps=n_steps)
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
                )
                res_sub = priv_runner.run(sb_batches, rctl_dense, steps=n_steps)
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
        oracle_in_spec_pct = (
            100.0 * (1.0 - float(sel_outside.sum().item()) / max(tot_active, 1.0)) if tot_active > 0.0 else 100.0
        )
    else:
        oracle_in_spec_pct = float(max(r.in_spec_pct for _, r in candidates))

    # Deterministic fingerprint of the anchor batch schedules
    h = hashlib.sha256()
    for b in batches:
        for t in (b.P, b.T, b.seg_k, b.kinds, b.ramp):
            h.update(t.detach().cpu().numpy().tobytes())
    batch_sha256 = h.hexdigest()

    refs: dict[str, Any] = {
        "schema": "aiogym-bench-refs/1.0",
        "version": "H5",
        "frozen": True,
        "suite": suite_name,
        "batch_sha256": batch_sha256,
        "n_units": int(batches[0].n),
        "n_windows": len(batches),
        "steps": n_steps,
        "anchor_sources": anchor_sources,
        "oracle_losses": [float(x) for x in j_oracle.tolist()],
        "exact_linear_now_losses": [float(x) for x in j_exact.tolist()],
        "oracle_nmpc_losses": [float(x) for x in j_nmpc.tolist()],
        "oracle_safe_pct": float(oracle_safe_pct),
        "oracle_in_spec_pct": float(oracle_in_spec_pct),
        "exact_linear_now_safe_pct": float(res_exact.safe_pct),
        "exact_linear_now_in_spec_pct": float(res_exact.in_spec_pct),
        "oracle_nmpc_safe_pct": float(res_nmpc.safe_pct),
        "oracle_nmpc_in_spec_pct": float(res_nmpc.in_spec_pct),
    }
    if res_damped is not None:
        refs["exact_linear_damped_losses"] = [float(x) for x in res_damped.unit_losses.double().tolist()]
    if res_static is not None:
        refs["static_mpc_losses"] = [float(x) for x in res_static.unit_losses.double().tolist()]
        refs["static_mpc_safe_pct"] = float(res_static.safe_pct)
        refs["static_mpc_in_spec_pct"] = float(res_static.in_spec_pct)

    if include_hold:
        from hflash.bench.audit import audit_suite_anchors

        assert res_hold is not None
        hold_l = [float(x) for x in res_hold.unit_losses.double().tolist()]
        hold_f = res_hold.failed.any(dim=0).cpu().tolist()
        hold_t = res_hold.tripped.any(dim=0).cpu().tolist()
        refs["hold_losses"] = hold_l
        refs["hold_safe_pct"] = float(res_hold.safe_pct)
        refs["hold_in_spec_pct"] = float(res_hold.in_spec_pct)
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
