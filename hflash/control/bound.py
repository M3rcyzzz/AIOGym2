"""Non-causal omniscient trajectory lower bound (`ClairvoyantBound`) for audit diagnostics ONLY.

Strictly FORBIDDEN from entering the 0–100 AIOGym-Bench scale (`CAUSAL = False`,
`ALLOWED_IN_SCALE = False`). Used solely by `hflash.bench.audit` to measure irreducible task floor
vs controllable room (dead times, slew limits, and reference changes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from hflash.control.oracle import ExactLinearNow
from hflash.core.step import observe, reset, step_pure
from hflash.core.types import HORIZON, L_FAIL, GradConfig, ProcessBatch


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
    """

    PRIVILEGED: bool = True
    CAUSAL: bool = False
    ALLOWED_IN_SCALE: bool = False

    def __init__(
        self,
        *,
        iters: int = 40,
        lr: tuple[float, float] = (0.08, 0.01),
        warm_start: bool = True,
    ) -> None:
        self.iters = int(iters)
        self.lr = (float(lr[0]), float(lr[1]))
        self.warm_start = bool(warm_start)

    def _warm_trajectory(self, batch: ProcessBatch, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        st = reset(batch)
        if not self.warm_start:
            U0 = st.u[None, :, :].repeat(steps, 1, 1).clone()
            return U0, self._eval_trajectory(batch, U0, GradConfig(mv_ste="none", stop_ste=False, guard_mode="fixed"))[0].detach()

        ctl = ExactLinearNow(horizon=min(30, max(steps // 2, 4)))
        ctl.reset(batch)
        U_list = []
        losses = []
        fails = []
        trips = []
        with torch.no_grad():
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

    def _eval_trajectory(
        self,
        batch: ProcessBatch,
        U: torch.Tensor,
        grad_cfg: GradConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiably evaluate full trajectory `U (steps, B, nmv)` with true future events & noise."""
        steps = U.shape[0]
        c = batch.c
        slew = c["slew"].clamp_min(1e-12)
        mvm = c["mvm"]
        st = reset(batch)
        step_losses = []
        fails = []
        trips = []
        for k in range(steps):
            a = ((U[k] - st.u) / slew).clamp(-1.0, 1.0) * mvm
            st, out = step_pure(batch, st, a, k, grad_cfg=grad_cfg, calm=False, unpermute=False)
            step_losses.append(out.loss)
            fails.append(out.fail)
            trips.append(out.trip)

        sl = torch.stack(step_losses, dim=0)  # (T, B)
        fm = torch.stack(fails, dim=0)
        tm = torch.stack(trips, dim=0)

        # Differentiable window loss with L_FAIL cap after stop
        stop_ev = fm | tm | (~torch.isfinite(sl))
        stopped = torch.cummax(stop_ev.to(torch.int64), dim=0).values.bool()
        eff = torch.where(stopped, torch.full_like(sl, L_FAIL), sl.clamp(0.0, L_FAIL))
        t_idx = torch.arange(steps, device=batch.device)[:, None]
        active = (t_idx >= batch.k_first[None, :]).to(sl.dtype)
        denom = active.sum(dim=0).clamp_min(1.0)
        win_l = (eff * active).sum(dim=0) / denom
        return win_l, stopped[-1]

    def optimize(self, batch: ProcessBatch, *, steps: Optional[int] = None) -> BoundResult:
        """Optimize MV trajectory with full foresight of events and noise (for audit diagnostics only)."""
        n_steps = int(steps if steps is not None else HORIZON)
        U0, init_l = self._warm_trajectory(batch, n_steps)
        gcfg = GradConfig(mv_ste="anti_windup", stop_ste=True, guard_mode="fixed")

        delta = torch.zeros_like(U0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=self.lr[0])
        best_l = init_l.detach().clone()
        best_U = U0.detach().clone()

        with torch.enable_grad():
            for it in range(self.iters):
                frac = it / max(self.iters - 1, 1)
                lr_now = self.lr[0] * (self.lr[1] / max(self.lr[0], 1e-12)) ** frac
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                U = (U0 + delta).clamp(0.0, 1.0)
                win_l, failed = self._eval_trajectory(batch, U, gcfg)
                eff_best = torch.where(failed, torch.full_like(win_l, L_FAIL), win_l.detach())
                better = eff_best < best_l
                best_l = torch.where(better, eff_best, best_l)
                best_U = torch.where(better[None, :, None], U.detach(), best_U)

                opt.zero_grad()
                win_l.sum().backward()
                if delta.grad is not None:
                    delta.grad.nan_to_num_(0.0, 0.0, 0.0)
                opt.step()

        return BoundResult(
            best_losses=best_l.detach(),
            best_plan=best_U.detach(),
            initial_losses=init_l.detach(),
            causal=False,
            allowed_in_scale=False,
        )
