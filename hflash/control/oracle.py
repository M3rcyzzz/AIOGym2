"""Causal privileged 100-point Oracle controllers and frozen anchor generator for AIOGym-Bench H5.

Provides:
  - `ExactLinearNow`: strictly causal privileged DMC using the exact current local linearization
    (linear & mechanistic) and true current internal state, with zero future-event/noise foresight.
  - `OracleNMPC`: strictly causal receding-horizon nonlinear MPC warm-started from `ExactLinearNow`
    and the shifted previous plan, running K >= 3 trust-region / L-BFGS-scaled shooting steps
    through `step_pure(batch.freeze_at(k), state.clone(), ..., calm=True)` on the exact Huber
    control loss with disturbance-variance safety backoff.
  - `compute_frozen_oracle_anchor`: computes per-unit `min(OracleNMPC, ExactLinearNow)` once at
    benchmark release time and writes the permanently frozen `refs.json` anchor.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from hflash.control.dmc import DMCSolver, StepResponseModel, effective_horizon, step_responses
from hflash.core.linear_kernel import HUBER, huber
from hflash.core.step import step_pure
from hflash.core.types import HORIZON, L_FAIL, GradConfig, ProcessBatch, SimState
from hflash.protocol.obs import Obs, permute_action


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
        horizon: int = 40,
        move_suppression: float = 0.5,
        zone_backoff: float = 0.25,
        relinearize_every: int = 5,
        use_steady_layer: bool = True,
        auto_horizon: bool = True,
    ) -> None:
        self.horizon = int(horizon)
        self.move_suppression = float(move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.relinearize_every = max(1, int(relinearize_every))
        self.use_steady_layer = bool(use_steady_layer)
        self.auto_horizon = bool(auto_horizon)
        self._solver: Optional[DMCSolver] = None
        self._sr: Optional[StepResponseModel] = None
        self._last_seg: Optional[torch.Tensor] = None
        self._last_k: int = -10**9

    def reset(self, batch: ProcessBatch) -> None:
        self._solver = None
        self._sr = None
        self._last_seg = None
        self._last_k = -10**9

    def resume(self, batch: ProcessBatch) -> None:
        # New window carries fresh segment schedule; force clean relinearization at step 0 of new window
        self._solver = None
        self._sr = None
        self._last_seg = None
        self._last_k = -10**9

    @torch.no_grad()
    def _ensure_model(self, batch: ProcessBatch, fz: ProcessBatch, state: SimState, k: int) -> tuple[StepResponseModel, DMCSolver]:
        seg = batch.seg_at(k)
        ramp_active = (batch.ramp[batch.ar, seg] > 0) & (k < batch.seg_k[batch.ar, seg] + batch.ramp[batch.ar, seg].ceil().long())
        need_refresh = (
            self._solver is None
            or self._last_seg is None
            or not bool((seg == self._last_seg).all())
            or bool(ramp_active.any())
            or (len(batch.mech_groups) > 0 and (k - self._last_k) >= self.relinearize_every)
            or (bool((batch.c["warp"] > 0).any()) and (k - self._last_k) >= self.relinearize_every)
            or ((k - self._last_k) >= max(10, self.relinearize_every * 2))
        )
        if need_refresh:
            eff_h = effective_horizon(fz, self.horizon, seg=0) if self.auto_horizon else self.horizon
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
        gcfg = GradConfig(mv_ste="none", stop_ste=False, guard_mode="static_guarded")
        ys = []
        for j in range(horizon):
            st, _ = step_pure(fz, st, zero_a, k + j, grad_cfg=gcfg, calm=True, unpermute=False)
            ys.append(st.yt)
        return torch.stack(ys, dim=1)  # (B, H, ncv)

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
        _, solver = self._ensure_model(batch, fz, state, k)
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
            mv_mask=c["mvm"],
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
        a_can = ((U_plan[0] - state.u) / c["slew"].clamp_min(1e-12)).clamp(-1.0, 1.0) * c["mvm"]
        if batch.mv_perm is not None:
            return permute_action(a_can, batch.mv_perm)
        return a_can


class OracleNMPC:
    """Strictly causal Nonlinear MPC 100-point anchor (`PrivilegedController`).

    At each replanning step:
      1. Freezes the causal plant via `fz = batch.freeze_at(k)` (zero future events, zero future noise).
      2. Generates warm-start candidates from the shifted previous plan and `ExactLinearNow` (scaled).
      3. Evaluates candidates on exact Huber control loss (with disturbance-variance zone safety margin)
         using `step_pure(fz, state.clone(), ..., calm=True)`.
      4. Runs `iters >= 3` trust-region / L-BFGS-preconditioned shooting optimization steps through
         `step_pure`, accepting strictly improving updates per episode.
    """

    PRIVILEGED: bool = True
    CAUSAL: bool = True

    def __init__(
        self,
        *,
        horizon: int = 24,
        iters: int = 4,
        every: int = 1,
        tail_steps: int = 6,
        tail_weight: float = 12.0,
        gains: tuple[float, ...] = (0.75, 1.0, 1.5),
        zone_backoff: float = 0.25,
        init_trust_step: float = 0.6,
        lbfgs_history: int = 3,
        linear_horizon: int = 40,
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
        self._linear = ExactLinearNow(horizon=max(linear_horizon, self.horizon), zone_backoff=zone_backoff)
        self._plan: Optional[torch.Tensor] = None  # (H, B, nmv) canonical MV positions
        self._eta: Optional[torch.Tensor] = None   # (B,) per-episode trust-region radius
        self._w: Optional[torch.Tensor] = None     # (H,) horizon weights
        self._backoff: Optional[torch.Tensor] = None  # (B, ncv) disturbance-variance zone backoff

    def reset(self, batch: ProcessBatch) -> None:
        self._linear.reset(batch)
        self._plan = None
        self._eta = torch.full((batch.n,), self.init_trust_step, dtype=batch.dtype, device=batch.device)
        w = torch.ones(self.horizon, dtype=batch.dtype, device=batch.device)
        if self.tail_steps > 0 and self.tail_weight > 0:
            w[-self.tail_steps :] = w[-self.tail_steps :] + (self.tail_weight / float(self.tail_steps))
        self._w = w / w.sum()
        self._backoff = _disturbance_zone_backoff(batch, base_backoff=self.zone_backoff)

    def resume(self, batch: ProcessBatch) -> None:
        self._linear.resume(batch)
        # Keep carried plan across window boundary (`own-stay`), refresh backoff for batch device/dtype
        self._backoff = _disturbance_zone_backoff(batch, base_backoff=self.zone_backoff)
        if self._eta is None or self._eta.shape[0] != batch.n:
            self._eta = torch.full((batch.n,), self.init_trust_step, dtype=batch.dtype, device=batch.device)

    def _rollout_huber_cost(
        self,
        fz: ProcessBatch,
        state0: SimState,
        k0: int,
        U: torch.Tensor,
        *,
        grad_cfg: GradConfig,
    ) -> torch.Tensor:
        """Exact Huber control objective along planned canonical MV positions `U (H, B, nmv)`."""
        assert self._w is not None and self._backoff is not None
        c = fz.c
        slew = c["slew"].clamp_min(1e-12)
        mvm = c["mvm"]
        st = state0.clone()
        total = torch.zeros(fz.n, dtype=U.dtype, device=U.device)
        backoff_phys = self._backoff * c["bandf"]
        n_row = (c["trk"] + c["zon"]).sum(dim=-1).clamp_min(1.0)

        for j in range(U.shape[0]):
            a = ((U[j] - st.u) / slew).clamp(-1.0, 1.0) * mvm
            st, out = step_pure(fz, st, a, k0 + j, grad_cfg=grad_cfg, calm=True, unpermute=False)
            # Exact Huber control loss + smooth disturbance-variance safety margin inside zone limits
            step_l = out.loss
            if bool((c["zon"] > 0).any()):
                zlo_safe = out.zlo + backoff_phys
                zhi_safe = out.zhi - backoff_phys
                mid = 0.5 * (out.zlo + out.zhi)
                zlo_safe = torch.minimum(zlo_safe, mid)
                zhi_safe = torch.maximum(zhi_safe, mid)
                v_margin = (
                    ((zlo_safe - st.yt).clamp_min(0.0) + (st.yt - zhi_safe).clamp_min(0.0))
                    / c["bandf"].clamp_min(1e-12)
                    * c["zon"]
                )
                step_l = step_l + 2.0 * huber(v_margin, HUBER).sum(dim=-1) / n_row
            # Penalize safety interlock trips identically to L_FAIL
            step_l = torch.where(out.fail | out.trip | st.tripped, torch.full_like(step_l, L_FAIL), step_l)
            total = total + self._w[j] * step_l
        return total

    def _lbfgs_direction(
        self,
        g: torch.Tensor,
        s_hist: list[torch.Tensor],
        y_hist: list[torch.Tensor],
    ) -> torch.Tensor:
        """Batched per-episode L-BFGS two-loop recursion returning descent direction `d` (H, B, nmv)."""
        q = g.clone()
        m = len(s_hist)
        alphas: list[torch.Tensor] = []
        rhos: list[torch.Tensor] = []
        for s_k, y_k in zip(reversed(s_hist), reversed(y_hist)):
            sy = (s_k * y_k).sum(dim=(0, 2))  # (B,)
            valid = sy > 1e-12
            rho = torch.where(valid, 1.0 / sy.clamp_min(1e-12), torch.zeros_like(sy))
            alpha = rho * (s_k * q).sum(dim=(0, 2))
            q = q - alpha[None, :, None] * y_k
            alphas.append(alpha)
            rhos.append(rho)

        if m > 0:
            s_last, y_last = s_hist[-1], y_hist[-1]
            sy = (s_last * y_last).sum(dim=(0, 2))
            yy = (y_last * y_last).sum(dim=(0, 2))
            gamma = torch.where((sy > 1e-12) & (yy > 1e-12), sy / yy.clamp_min(1e-12), torch.ones_like(sy)).clamp(0.05, 20.0)
            r = gamma[None, :, None] * q
        else:
            r = q

        for s_k, y_k, alpha, rho in zip(s_hist, y_hist, reversed(alphas), reversed(rhos)):
            beta = rho * (y_k * r).sum(dim=(0, 2))
            r = r + (alpha - beta)[None, :, None] * s_k

        # Guarantee descent direction (fallback to gradient where curvature isn't positive)
        dot = (r * g).sum(dim=(0, 2))
        return torch.where((dot > 0.0)[None, :, None], r, g)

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
        """Run K >= 3 trust-region + L-BFGS shooting steps on exact Huber loss."""
        assert self._eta is not None
        gcfg = GradConfig(mv_ste="anti_windup", stop_ste=True, exact_jac_grad=False, guard_mode="static_guarded")
        mvm = fz.c["mvm"]

        def eval_and_grad(V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            V_var = V.detach().clone().requires_grad_(True)
            J = self._rollout_huber_cost(fz, state0, k0, V_var, grad_cfg=gcfg)
            (g,) = torch.autograd.grad(J.sum(), V_var)
            return J.detach(), (g.detach().nan_to_num(0.0, 0.0, 0.0) * mvm[None, :, :])

        U = U0.detach().clone()
        s_hist: list[torch.Tensor] = []
        y_hist: list[torch.Tensor] = []

        with torch.enable_grad():
            J, g = eval_and_grad(U)
            for _ in range(self.iters):
                d_raw = self._lbfgs_direction(g, s_hist, y_hist)
                # Normalize per-episode step magnitude in slew units inside trust region radius `eta`
                d_slew = d_raw / slew[None, :, :].clamp_min(1e-12)
                max_d = d_slew.abs().amax(dim=(0, 2)).clamp_min(1e-12)
                step_vec = (d_slew / max_d[None, :, None]) * (self._eta[None, :, None] * slew[None, :, :])
                U_cand = torch.minimum(torch.maximum(U - step_vec, ulo[None, :, :]), uhi[None, :, :])
                J_cand, g_cand = eval_and_grad(U_cand)

                ok = (J_cand < J - 1e-10) & torch.isfinite(J_cand)
                if bool(ok.any()):
                    s_k = torch.where(ok[None, :, None], U_cand - U, torch.zeros_like(U))
                    y_k = torch.where(ok[None, :, None], g_cand - g, torch.zeros_like(g))
                    s_hist.append(s_k)
                    y_hist.append(y_k)
                    if len(s_hist) > self.lbfgs_history:
                        s_hist.pop(0)
                        y_hist.pop(0)

                U = torch.where(ok[None, :, None], U_cand, U)
                J = torch.where(ok, J_cand, J)
                g = torch.where(ok[None, :, None], g_cand, g)
                self._eta = torch.where(ok, self._eta * 1.4, self._eta * 0.5).clamp(0.05, 4.0)

        return U.detach()

    @torch.no_grad()
    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Obs) -> torch.Tensor:
        """Compute strictly causal OracleNMPC move `(B, nmv)` in public MV order."""
        if self._eta is None or self._w is None or self._backoff is None:
            self.reset(batch)

        c = batch.c
        slew = c["slew"].clamp_min(1e-12)
        if self._plan is None or self._plan.shape[1] != batch.n:
            self._plan = state.u[None, :, :].repeat(self.horizon, 1, 1).clone()

        if k % self.every == 0:
            fz = batch.freeze_at(k)
            t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=fz.device))
            ulo, uhi = t_task["ulo"], t_task["uhi"]

            # Warm-start candidates: stationary Hold, shifted previous plan, and scaled ExactLinearNow plans
            U_lin = self._linear.plan_positions(batch, state, k, plan_horizon=self.horizon)
            u0 = state.u[None, :, :]
            cands = [
                torch.minimum(torch.maximum(u0.expand_as(U_lin), ulo[None]), uhi[None]),
                torch.minimum(torch.maximum(self._plan, ulo[None]), uhi[None]),
            ]
            for g_scale in self.gains:
                cands.append(torch.minimum(torch.maximum(u0 + g_scale * (U_lin - u0), ulo[None]), uhi[None]))

            gcfg_eval = GradConfig(mv_ste="none", stop_ste=False, guard_mode="static_guarded")
            cand_costs = torch.stack(
                [self._rollout_huber_cost(fz, state, k, U_c, grad_cfg=gcfg_eval) for U_c in cands],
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
    suite_name: str = "",
    save_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute and permanently freeze the 100-point Oracle anchor `min(OracleNMPC, ExactLinearNow)` per unit.

    Runs `ExactLinearNow` and `OracleNMPC` via `PrivilegedRunner` (continuous `own-stay`), optionally
    computes `Hold` via `PublicRunner`, takes elementwise `min(J_nmpc[i], J_exact[i])` as the frozen
    100-point anchor `oracle_losses`, and optionally serializes `refs.json` via `dumps_strict`.
    """
    from hflash.control.baselines import Hold
    from hflash.bench.runner import PrivilegedRunner, PublicRunner
    from hflash.bench.scale import dumps_strict

    if not batches:
        raise ValueError("compute_frozen_oracle_anchor requires at least one ProcessBatch window")
    n_steps = int(steps if steps is not None else HORIZON)

    priv_runner = PrivilegedRunner()
    exact_ctl = ExactLinearNow(**(exact_cfg or {}))
    nmpc_ctl = OracleNMPC(**(oracle_cfg or {}))

    res_exact = priv_runner.run(batches, exact_ctl, steps=n_steps)
    res_nmpc = priv_runner.run(batches, nmpc_ctl, steps=n_steps)

    j_exact = res_exact.unit_losses.double()
    j_nmpc = res_nmpc.unit_losses.double()
    j_oracle = torch.minimum(j_exact, j_nmpc)
    choose_nmpc = j_nmpc < j_exact  # (B,)

    oracle_safe_wb = torch.where(
        choose_nmpc[None, :],
        (~res_nmpc.failed) & (~res_nmpc.tripped),
        (~res_exact.failed) & (~res_exact.tripped),
    )
    oracle_safe_pct = 100.0 * float(oracle_safe_wb.to(torch.float64).mean().item())
    if (
        res_exact.unit_outside is not None
        and res_nmpc.unit_outside is not None
        and res_exact.unit_active_cv_steps is not None
    ):
        sel_outside = torch.where(choose_nmpc, res_nmpc.unit_outside, res_exact.unit_outside)
        tot_active = float(res_exact.unit_active_cv_steps.sum().item())
        oracle_in_spec_pct = (
            100.0 * (1.0 - float(sel_outside.sum().item()) / max(tot_active, 1.0)) if tot_active > 0.0 else 100.0
        )
    else:
        oracle_in_spec_pct = float(max(res_exact.in_spec_pct, res_nmpc.in_spec_pct))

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
        "anchor_sources": ["oracle_nmpc", "exact_linear_now"],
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

    if include_hold:
        pub_runner = PublicRunner()
        res_hold = pub_runner.run(batches, Hold(), steps=n_steps)
        refs["hold_losses"] = [float(x) for x in res_hold.unit_losses.double().tolist()]
        refs["hold_safe_pct"] = float(res_hold.safe_pct)
        refs["hold_in_spec_pct"] = float(res_hold.in_spec_pct)
        refs["hold_failed"] = res_hold.failed.any(dim=0).cpu().tolist()
        refs["hold_tripped"] = res_hold.tripped.any(dim=0).cpu().tolist()

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(dumps_strict(refs, indent=2), encoding="utf-8")
        tmp.replace(p)

    return refs
