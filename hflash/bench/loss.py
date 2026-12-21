"""Unified Huber control loss and capped failure-window loss for AIOGym Bench.

Fixes the legacy divergence under-penalty bug: once a unit triggers `fail`, `trip`, or produces a
non-finite (`NaN`/`Inf`) action at decision `k_stop`, EVERY remaining step `k >= k_stop` in that
window is charged the hard cap `L_FAIL = 500.0`, yielding a strictly bounded per-unit average loss
`J_i in [0.0, 500.0]`.
"""
from __future__ import annotations

from typing import Any, Optional, Union

import torch

from hflash.core.linear_kernel import HUBER, huber
from hflash.core.types import HORIZON, L_FAIL, ProcessBatch

HUBER_DELTA: float = float(HUBER)   # 3.0 bands
ZONE_WEIGHT: float = 10.0           # 10x penalty on zone violations
MOVE_WEIGHT: float = 1e-3           # 1e-3 penalty on slew-normalized MV moves


def step_huber_loss(
    erc: torch.Tensor,
    viol: torch.Tensor,
    mv_move: torch.Tensor,
    cv_priority: torch.Tensor,
    alo: torch.Tensor,
    ahi: torch.Tensor,
    rst: torch.Tensor,
    *,
    trk: Optional[torch.Tensor] = None,
    zon: Optional[torch.Tensor] = None,
    n_row: Optional[Union[float, torch.Tensor]] = None,
    delta: float = HUBER_DELTA,
    zone_weight: float = ZONE_WEIGHT,
    move_weight: float = MOVE_WEIGHT,
) -> torch.Tensor:
    """Compute unified single-step Huber control loss matching `hflash.core.linear_kernel.step_linear`.

    Averaged by active process rows `n_row = (trk + zon).sum(-1).clamp_min(1.0)` so loss scale
    stays consistent across `12x5`, `24x10`, and `48x20` plants without saturating `L_FAIL = 500.0`.

    Args:
        erc: `(..., ncv)` costed tracking error in bands.
        viol: `(..., ncv)` zone violation in bands (>= 0).
        mv_move: `(..., nmv)` MV move in slew units.
        cv_priority: `(..., ncv)` tracked CV weights.
        alo, ahi: `(..., ncv)` lower/upper scoring allowance in bands.
        rst: `(..., ncv)` bool or float mask (> 0 for resting rows).
        trk: optional `(..., ncv)` tracked CV mask (0/1 or bool).
        zon: optional `(..., ncv)` zone CV mask (0/1 or bool).
        n_row: optional scalar or `(...,)` active process row count override.

    Returns:
        `(...,)` per-episode single-step average Huber control loss.
    """
    rst_bool = rst > 0
    huber_d = float(delta) + torch.where(rst_bool, torch.zeros_like(alo), torch.maximum(-alo, ahi))
    track_term = (cv_priority * huber(erc, huber_d)).sum(dim=-1)
    zone_term = float(zone_weight) * huber(viol, float(delta)).sum(dim=-1)
    move_term = float(move_weight) * (mv_move * mv_move).sum(dim=-1)
    if n_row is not None:
        denom = torch.as_tensor(n_row, dtype=track_term.dtype, device=track_term.device).clamp_min(1.0)
    elif trk is not None or zon is not None:
        t_m = trk.to(dtype=track_term.dtype, device=track_term.device) if trk is not None else torch.zeros_like(erc)
        z_m = zon.to(dtype=track_term.dtype, device=track_term.device) if zon is not None else torch.zeros_like(erc)
        denom = (t_m + z_m).sum(dim=-1).clamp_min(1.0)
    else:
        denom = ((cv_priority > 0) | (viol > 0)).to(track_term.dtype).sum(dim=-1).clamp_min(1.0)
    return (track_term + zone_term + move_term) / denom


def window_loss(
    step_losses: torch.Tensor,
    failed_mask: torch.Tensor,
    tripped_mask: torch.Tensor,
    k_first: Union[int, torch.Tensor] = 0,
) -> torch.Tensor:
    """Compute per-unit average Huber loss `J_i in [0.0, L_FAIL]` over a window.

    Args:
        step_losses: `(T, B)` or `(T,)` per-step Huber losses.
        failed_mask: `(T, B)` or `(T,)` bool mask — True where `fail` or non-finite action occurred.
        tripped_mask: `(T, B)` or `(T,)` bool mask — True where safety interlock `trip` occurred.
        k_first: int or `(B,)` long tensor — first scored decision index of the window.

    Guarantee:
        If unit `i` triggers `fail`, `trip`, or non-finite loss at any step `k_stop`, every step
        `k >= k_stop` in the window is charged `L_FAIL = 500.0` (latched forward), preventing
        divergence or early crashes from ever receiving artificially low average loss.
    """
    squeeze = step_losses.ndim == 1
    sl = step_losses.unsqueeze(1) if squeeze else step_losses
    fm = (failed_mask.unsqueeze(1) if squeeze else failed_mask).to(sl.device, torch.bool)
    tm = (tripped_mask.unsqueeze(1) if squeeze else tripped_mask).to(sl.device, torch.bool)

    T, B = sl.shape
    if T == 0:
        out = torch.zeros(B, dtype=torch.float64, device=sl.device)
        return out[0] if squeeze else out

    sl64 = sl.to(torch.float64)
    non_finite = ~torch.isfinite(sl64)
    stop_event = fm | tm | non_finite  # (T, B)
    # Latch stop from earliest k_stop through end of window
    stopped = torch.cummax(stop_event.to(torch.int64), dim=0).values.bool()  # (T, B)

    clean_loss = sl64.nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
    eff = torch.where(stopped, torch.full_like(clean_loss, L_FAIL), clean_loss)

    if isinstance(k_first, torch.Tensor):
        kf = k_first.to(sl.device, torch.long).reshape(B)
    else:
        kf = torch.full((B,), int(k_first), dtype=torch.long, device=sl.device)

    t_idx = torch.arange(T, dtype=torch.long, device=sl.device)[:, None]  # (T, 1)
    active = t_idx >= kf[None, :]  # (T, B)
    active_f = active.to(torch.float64)
    active_count = active_f.sum(dim=0)  # (B,)

    mean_active = (eff * active_f).sum(dim=0) / active_count.clamp_min(1.0)
    # Edge case: if k_first >= T (no scored steps), still charge L_FAIL if unit failed/tripped
    no_active = active_count < 0.5
    fallback = torch.where(stopped[-1], torch.full_like(mean_active, L_FAIL), torch.zeros_like(mean_active))
    out = torch.where(no_active, fallback, mean_active).clamp(0.0, L_FAIL)
    return out[0] if squeeze else out


def multi_window_loss(win_losses: torch.Tensor) -> torch.Tensor:
    """Average per-window unit losses `(W, B)` across windows -> `(B,)` in `[0.0, L_FAIL]`."""
    if win_losses.ndim == 1:
        return win_losses.to(torch.float64).clamp(0.0, L_FAIL)
    return win_losses.to(torch.float64).mean(dim=0).clamp(0.0, L_FAIL)


class WindowScoreAccumulator:
    """Unified incremental window scorer shared across PublicRunner, Studio Control Room, and Arena (#531).

    Maintains TWO explicit records simultaneously for every unit in a window:
      - `actual` : real executed steps up to stop/end (no fabricated post-stop actions).
      - `scored` : official H5 contract (`k >= k_first`, charging `L_FAIL = 500.0` and all active
                   CV rows outside for every remaining scored step in `[k_stop, horizon)` without
                   needing to simulate nonexistent post-stop actions).

    Explicitly separates `"scored"`, `"no_scored_steps"` (zero scored steps while alive -> `in_spec_pct=None`,
    `mean_loss=None`), and `"failed_before_scoring"` (fail/trip before `k_first` -> `mean_loss=L_FAIL`,
    `in_spec_pct=None`, preserving fail/trip attribution).
    """

    def __init__(
        self,
        *,
        k_first: torch.Tensor,
        active_rows: torch.Tensor,
        horizon: int = HORIZON,
    ) -> None:
        kf = k_first.detach().to(dtype=torch.long)
        dev = kf.device
        ar = active_rows.detach().to(device=dev, dtype=torch.float64)
        n = int(kf.numel())
        self.n = n
        self.device = dev
        self.horizon = int(horizon)
        self.k_first = kf.reshape(n)
        self.active_rows = ar.reshape(n)

        # Executed actual-run accumulators
        self.executed_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.actual_loss_sum = torch.zeros(n, dtype=torch.float64, device=dev)
        self.actual_outside = torch.zeros(n, dtype=torch.float64, device=dev)
        self.actual_active_cv = torch.zeros(n, dtype=torch.float64, device=dev)

        # Official scored-period accumulators (k >= k_first)
        self.scored_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.scored_loss_sum = torch.zeros(n, dtype=torch.float64, device=dev)
        self.scored_outside = torch.zeros(n, dtype=torch.float64, device=dev)
        self.scored_active_cv = torch.zeros(n, dtype=torch.float64, device=dev)

        self.stopped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.failed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.tripped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stop_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.last_k: int = -1

    @classmethod
    def from_batch(cls, batch: ProcessBatch, *, horizon: int = HORIZON) -> "WindowScoreAccumulator":
        active_rows = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(torch.float64)
        return cls(k_first=batch.k_first, active_rows=active_rows, horizon=horizon)

    def update(
        self,
        k: int,
        loss: torch.Tensor,
        outside_count: torch.Tensor,
        fail: torch.Tensor,
        trip: torch.Tensor,
    ) -> None:
        """Consume one decision step `k` (0-indexed) and update both actual and scored tracks."""
        k_i = int(k)
        dev = self.device
        loss64 = loss.detach().to(device=dev, dtype=torch.float64).reshape(self.n)
        out64 = outside_count.detach().to(device=dev, dtype=torch.float64).reshape(self.n)
        fail_b = fail.detach().to(device=dev, dtype=torch.bool).reshape(self.n)
        trip_b = trip.detach().to(device=dev, dtype=torch.bool).reshape(self.n)

        non_fin = ~torch.isfinite(loss64)
        ev = fail_b | trip_b | non_fin
        was_stopped = self.stopped.clone()
        newly_stopped = (~was_stopped) & ev

        self.stop_step = torch.where(newly_stopped, torch.full_like(self.stop_step, k_i), self.stop_step)
        self.failed = self.failed | fail_b | non_fin
        self.tripped = self.tripped | trip_b
        self.stopped = was_stopped | ev

        clean_loss = loss64.nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss = torch.where(self.stopped, torch.full_like(clean_loss, L_FAIL), clean_loss)
        eff_out = torch.where(self.stopped, self.active_rows, out64)

        # Actual run record: ONLY steps executed while not already stopped (including the stop step itself)
        ran_b = ~was_stopped
        ran_f = ran_b.to(torch.float64)
        self.executed_steps = self.executed_steps + ran_b.to(torch.long)
        self.actual_loss_sum = self.actual_loss_sum + eff_loss * ran_f
        self.actual_outside = self.actual_outside + eff_out * ran_f
        self.actual_active_cv = self.actual_active_cv + self.active_rows * ran_f

        # Official scored record: k >= k_first, with stopped units latched to L_FAIL and all active rows outside
        on_b = k_i >= self.k_first
        on_f = on_b.to(torch.float64)
        self.scored_steps = self.scored_steps + on_b.to(torch.long)
        self.scored_loss_sum = self.scored_loss_sum + eff_loss * on_f
        self.scored_outside = self.scored_outside + eff_out * on_f
        self.scored_active_cv = self.scored_active_cv + self.active_rows * on_f
        self.last_k = max(self.last_k, k_i)

    def settle(self, *, horizon: Optional[int] = None) -> dict[str, Any]:
        """Settle post-stop remainder mathematically up to `horizon` without simulating nonexistent actions."""
        h = int(self.horizon if horizon is not None else self.horizon)
        # If caller exited the step loop early on fail/trip (last_k < h - 1), charge remaining scored steps
        rem_start = torch.maximum(torch.full_like(self.k_first, self.last_k + 1), self.k_first)
        rem_scored = torch.where(self.stopped, (h - rem_start).clamp_min(0), torch.zeros_like(self.k_first))
        rem_f = rem_scored.to(torch.float64)

        sc_steps = self.scored_steps + rem_scored
        sc_loss_sum = self.scored_loss_sum + rem_f * L_FAIL
        sc_outside = self.scored_outside + rem_f * self.active_rows
        sc_active_cv = self.scored_active_cv + rem_f * self.active_rows

        sc_steps_f = sc_steps.to(torch.float64)
        has_scored = sc_steps > 0
        mean_scored = sc_loss_sum / sc_steps_f.clamp_min(1.0)
        fallback_h5 = torch.where(self.stopped, torch.full_like(mean_scored, L_FAIL), torch.zeros_like(mean_scored))
        unit_loss_h5 = torch.where(has_scored, mean_scored, fallback_h5).clamp(0.0, L_FAIL)

        tot_sc_active = float(sc_active_cv.sum().item())
        tot_sc_out = float(sc_outside.sum().item())
        scored_in_spec: Optional[float] = (
            100.0 * (1.0 - tot_sc_out / tot_sc_active) if tot_sc_active > 0.0 else None
        )

        tot_act_active = float(self.actual_active_cv.sum().item())
        tot_act_out = float(self.actual_outside.sum().item())
        actual_in_spec: Optional[float] = (
            100.0 * (1.0 - tot_act_out / tot_act_active) if tot_act_active > 0.0 else None
        )

        statuses: list[str] = []
        for i in range(self.n):
            if int(sc_steps[i].item()) > 0:
                statuses.append("scored")
            elif bool(self.stopped[i].item()):
                statuses.append("failed_before_scoring")
            else:
                statuses.append("no_scored_steps")

        return {
            "unit_loss_h5": unit_loss_h5,
            "scored_steps": sc_steps,
            "scored_loss_sum": sc_loss_sum,
            "scored_outside": sc_outside,
            "scored_active_cv": sc_active_cv,
            "scored_in_spec_pct": scored_in_spec,
            "executed_steps": self.executed_steps,
            "actual_loss_sum": self.actual_loss_sum,
            "actual_outside": self.actual_outside,
            "actual_active_cv": self.actual_active_cv,
            "actual_in_spec_pct": actual_in_spec,
            "failed": self.failed,
            "tripped": self.tripped,
            "stopped": self.stopped,
            "stop_step": self.stop_step,
            "unit_statuses": statuses,
        }

    def unit_summary(self, idx: int = 0, *, horizon: Optional[int] = None) -> dict[str, Any]:
        """Return explicit `official` and `actual` dicts for a single unit `idx` (used by Studio & replay)."""
        s = self.settle(horizon=horizon)
        i = int(idx)
        status = s["unit_statuses"][i]
        sc_steps_i = int(s["scored_steps"][i].item())
        sc_out_i = int(round(float(s["scored_outside"][i].item())))
        sc_act_i = int(round(float(s["scored_active_cv"][i].item())))
        failed_i = bool(s["failed"][i].item())
        tripped_i = bool(s["tripped"][i].item())
        stop_i = int(s["stop_step"][i].item())

        if sc_steps_i > 0:
            off_loss: Optional[float] = float(s["unit_loss_h5"][i].item())
            off_in_spec: Optional[float] = (
                100.0 * (1.0 - float(sc_out_i) / float(sc_act_i)) if sc_act_i > 0 else None
            )
        elif failed_i or tripped_i:
            off_loss = float(L_FAIL)
            off_in_spec = None
        else:
            off_loss = None
            off_in_spec = None

        ex_steps_i = int(s["executed_steps"][i].item())
        act_out_i = int(round(float(s["actual_outside"][i].item())))
        act_act_i = int(round(float(s["actual_active_cv"][i].item())))
        act_loss: Optional[float] = (
            float(s["actual_loss_sum"][i].item()) / float(ex_steps_i) if ex_steps_i > 0 else None
        )
        act_in_spec: Optional[float] = (
            100.0 * (1.0 - float(act_out_i) / float(act_act_i)) if act_act_i > 0 else None
        )

        return {
            "official": {
                "status": status,
                "scored_steps": sc_steps_i,
                "outside_cv_steps": sc_out_i,
                "active_cv_steps": sc_act_i,
                "mean_loss": off_loss,
                "unit_loss_h5": float(s["unit_loss_h5"][i].item()),
                "in_spec_pct": off_in_spec,
                "failed": failed_i,
                "tripped": tripped_i,
                "stop_step": stop_i,
            },
            "actual": {
                "executed_steps": ex_steps_i,
                "outside_cv_steps": act_out_i,
                "active_cv_steps": act_act_i,
                "mean_loss": act_loss,
                "in_spec_pct": act_in_spec,
                "failed": failed_i,
                "tripped": tripped_i,
                "stop_step": stop_i,
            },
        }
