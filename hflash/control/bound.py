"""Non-causal omniscient trajectory lower bound (`ClairvoyantBound`) for audit diagnostics ONLY.

Strictly FORBIDDEN from entering the 0–100 AIOGym-Bench scale (`CAUSAL = False`,
`ALLOWED_IN_SCALE = False`). Used solely by `hflash.bench.audit` to measure irreducible task floor
vs controllable room (dead times, slew limits, and reference changes).

Runs 100% under `torch.no_grad()` via Huber-IRLS Gauss-Newton SQP over the full-foresight trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from hflash.control.dmc import step_responses
from hflash.control.oracle import ExactLinearNow
from hflash.core.linear_kernel import HUBER
from hflash.core.step import observe, reset, step_pure
from hflash.core.types import HORIZON, L_FAIL, ProcessBatch


@dataclass
class BoundResult:
    """Result of non-causal omniscient trajectory optimization (diagnostic only)."""

    best_losses: torch.Tensor       # (B,) best per-unit mean window Huber loss achieved
    best_plan: torch.Tensor         # (steps, B, nmv) canonical MV position trajectory
    initial_losses: torch.Tensor    # (B,) warm-start causal reference losses
    causal: bool = False
    allowed_in_scale: bool = False


class ClairvoyantBound:
    """Omniscient full-horizon trajectory optimizer (knows all future events and future noise).

    STRICTLY NON-CAUSAL: never permitted as a benchmark anchor or leaderboard entry.
    Uses pure `torch.no_grad()` Huber-IRLS Gauss-Newton SQP on the full-foresight rollout.
    """

    PRIVILEGED: bool = True
    CAUSAL: bool = False
    ALLOWED_IN_SCALE: bool = False

    def __init__(
        self,
        *,
        iters: int = 12,
        lr: tuple[float, float] = (0.08, 0.01),
        warm_start: bool = True,
    ) -> None:
        self.iters = int(iters)
        self.lr = (float(lr[0]), float(lr[1]))
        self.warm_start = bool(warm_start)

    @torch.no_grad()
    def _warm_trajectory(self, batch: ProcessBatch, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        st = reset(batch)
        if not self.warm_start:
            U0 = st.u[None, :, :].repeat(steps, 1, 1).clone()
            win_l, _, _, _ = self._eval_trajectory(batch, U0)
            return U0, win_l

        ctl = ExactLinearNow(horizon=min(30, max(steps // 2, 4)))
        ctl.reset(batch)
        U_list = []
        losses = []
        fails = []
        trips = []
        for k in range(steps):
            obs = observe(batch, st, k)
            a = ctl.act(batch, st, k, obs)
            st, out = step_pure(batch, st, a, k, calm=False)
            U_list.append(st.u.clone())
            losses.append(out.loss)
            fails.append(out.fail)
            trips.append(out.trip)
        U0 = torch.stack(U_list, dim=0)
        from hflash.bench.loss import window_loss

        init_l = window_loss(
            torch.stack(losses, dim=0),
            torch.stack(fails, dim=0),
            torch.stack(trips, dim=0),
            batch.k_first,
        )
        return U0, init_l

    @torch.no_grad()
    def _eval_trajectory(
        self,
        batch: ProcessBatch,
        U: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate full trajectory `U (steps, B, nmv)` with true future events & noise + Huber-IRLS sensitivities."""
        steps, B, _ = U.shape
        ncv = batch.ncv
        c = batch.c
        slew = c["slew"].clamp_min(1e-12)
        mvm = c["mvm"]
        band = c["bandf"].clamp_min(1e-12)
        trk = c["trk"]
        zon = c["zon"]
        rst = c["rst"] > 0
        has_zon = bool((zon > 0).any())
        n_row = (trk + zon).sum(dim=-1).clamp_min(1.0)
        inv_b = (1.0 / band).to(torch.float64)
        inv_b2 = inv_b * inv_b

        st = reset(batch)
        step_losses = []
        fails = []
        trips = []
        g_y = torch.zeros(B, steps, ncv, dtype=torch.float64, device=U.device)
        h_y = torch.zeros(B, steps, ncv, dtype=torch.float64, device=U.device)
        active_cnt = (torch.arange(steps, device=batch.device)[:, None] >= batch.k_first[None, :]).to(torch.float64).sum(dim=0).clamp_min(1.0)

        for k in range(steps):
            a = ((U[k] - st.u) / slew).clamp(-1.0, 1.0) * mvm
            st, out = step_pure(batch, st, a, k, guard_mode="fixed", calm=False, unpermute=False)
            step_losses.append(out.loss)
            fails.append(out.fail)
            trips.append(out.trip)

            on = (k >= batch.k_first) & (~out.fail) & (~out.trip) & (~st.tripped)
            if bool(on.any()):
                w_step = (on.to(torch.float64) / active_cnt)[:, None]
                t_k = batch.task(batch.seg_at(k), k)
                huber_d = (HUBER + torch.where(rst, torch.zeros_like(out.alo), torch.maximum(-out.alo, out.ahi))).to(torch.float64)
                erc = out.erc.to(torch.float64)
                wt = w_step * (t_k["cvw"] / n_row[:, None] * trk).to(torch.float64)
                gy = wt * (2.0 * erc.clamp(-huber_d, huber_d)) * inv_b
                hy = wt * (2.0 * huber_d / erc.abs().clamp_min(huber_d)) * inv_b2

                if has_zon:
                    wz = w_step * (10.0 / n_row[:, None] * zon).to(torch.float64)
                    v_lo = (((out.zlo - st.yt).clamp_min(0.0)) / band * zon).to(torch.float64)
                    v_hi = (((st.yt - out.zhi).clamp_min(0.0)) / band * zon).to(torch.float64)
                    m_lo = (v_lo > 0.0).to(torch.float64)
                    m_hi = (v_hi > 0.0).to(torch.float64)
                    gy = gy - m_lo * wz * (2.0 * v_lo.clamp_max(HUBER)) * inv_b
                    hy = hy + m_lo * wz * (2.0 * HUBER / v_lo.clamp_min(HUBER)) * inv_b2
                    gy = gy + m_hi * wz * (2.0 * v_hi.clamp_max(HUBER)) * inv_b
                    hy = hy + m_hi * wz * (2.0 * HUBER / v_hi.clamp_min(HUBER)) * inv_b2

                g_y[:, k, :] = gy
                h_y[:, k, :] = hy

        sl = torch.stack(step_losses, dim=0)
        fm = torch.stack(fails, dim=0)
        tm = torch.stack(trips, dim=0)
        stop_ev = fm | tm | (~torch.isfinite(sl))
        stopped = torch.cummax(stop_ev.to(torch.int64), dim=0).values.bool()
        eff = torch.where(stopped, torch.full_like(sl, L_FAIL), sl.clamp(0.0, L_FAIL))
        t_idx = torch.arange(steps, device=batch.device)[:, None]
        active = (t_idx >= batch.k_first[None, :]).to(sl.dtype)
        win_l = (eff * active).sum(dim=0) / active.sum(dim=0).clamp_min(1.0)
        return win_l, stopped[-1], g_y, h_y

    @torch.no_grad()
    def optimize(self, batch: ProcessBatch, *, steps: Optional[int] = None) -> BoundResult:
        """Optimize MV trajectory with full foresight of events and noise (for audit diagnostics only)."""
        n_steps = int(steps if steps is not None else HORIZON)
        U0, init_l = self._warm_trajectory(batch, n_steps)
        B, ncv, nmv = batch.n, batch.ncv, batch.nmv
        mvm = batch.c["mvm"]
        slew64 = batch.c["slew"].to(torch.float64).clamp_min(1e-12)

        # Compact knots across the full horizon (up to 16 knots)
        stride = max(1, n_steps // 16)
        knots = list(range(0, n_steps, stride))
        M = len(knots)
        n_var = M * nmv
        sr = step_responses(batch, seg=0, k=0, horizon=min(n_steps, 40), apply_public_perm=False)
        S64 = sr.S.to(torch.float64) * mvm[:, None, None, :].to(torch.float64)
        L1 = S64.shape[1]
        A = torch.zeros(B, n_steps, ncv, M, nmv, dtype=torch.float64, device=U0.device)
        for mi, tm in enumerate(knots):
            for j in range(tm, n_steps):
                lag = min(j - tm + 1, L1 - 1)
                A[:, j, :, mi, :] = S64[:, lag, :, :]
        A_flat = A.reshape(B, n_steps * ncv, n_var)
        At = A_flat.transpose(1, 2)
        eye_v = torch.eye(n_var, dtype=torch.float64, device=U0.device)[None]
        mvm_k = mvm[:, None, :].expand(B, M, nmv).reshape(B, n_var).to(torch.float64)
        inv_slew2_k = ((1.0 / (slew64 * slew64)) * mvm.to(torch.float64))[:, None, :].expand(B, M, nmv).reshape(B, n_var)

        # Dynamic MV bounds [ulo(k), uhi(k)] across the trajectory
        ulo_seq = torch.stack([batch.task(batch.seg_at(k), k)["ulo"] for k in range(n_steps)], dim=0)
        uhi_seq = torch.stack([batch.task(batch.seg_at(k), k)["uhi"] for k in range(n_steps)], dim=0)

        best_l = init_l.clone()
        best_U = U0.clone()
        eta = torch.full((B,), 0.8, dtype=torch.float64, device=U0.device)
        _, _, g_y, h_y = self._eval_trajectory(batch, best_U)

        for _ in range(self.iters):
            H_gn = At @ (h_y.reshape(B, -1)[:, :, None] * A_flat)
            g_gn = (At @ g_y.reshape(B, -1).unsqueeze(-1)).squeeze(-1)
            lam = (0.25 / eta.clamp_min(0.05))[:, None] * inv_slew2_k.clamp_min(1.0)
            diag_reg = lam + (1.0 - mvm_k)
            H_sys = H_gn + torch.diag_embed(diag_reg) + 1e-8 * eye_v
            try:
                step_flat = -torch.linalg.solve(H_sys, g_gn.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                step_flat = -g_gn / diag_reg.clamp_min(1e-6)
            dtheta = (step_flat.nan_to_num(0.0, 0.0, 0.0) * mvm_k).reshape(B, M, nmv)
            max_step = (eta * 1.5)[:, None, None] * slew64[:, None, :]
            dtheta = torch.minimum(torch.maximum(dtheta, -max_step), max_step)

            dU = torch.zeros_like(best_U)
            for mi, tm in enumerate(knots):
                dU[tm:] = dU[tm:] + dtheta[:, mi, :].to(best_U.dtype)[None, :, :]
            U_cand = torch.minimum(torch.maximum(best_U + dU, ulo_seq), uhi_seq)
            win_l, failed, gy_c, hy_c = self._eval_trajectory(batch, U_cand)
            eff_l = torch.where(failed, torch.full_like(win_l, L_FAIL), win_l)
            better = (eff_l < best_l - 1e-10) & torch.isfinite(eff_l)
            best_l = torch.where(better, eff_l, best_l)
            best_U = torch.where(better[None, :, None], U_cand, best_U)
            g_y = torch.where(better[:, None, None], gy_c, g_y)
            h_y = torch.where(better[:, None, None], hy_c, h_y)
            eta = torch.where(better, eta * 1.3, eta * 0.5).clamp(0.05, 4.0)

        return BoundResult(
            best_losses=best_l,
            best_plan=best_U,
            initial_losses=init_l,
            causal=False,
            allowed_in_scale=False,
        )
