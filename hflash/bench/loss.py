"""Unified Huber control loss and capped failure-window loss for AIOGym-Bench H5.

Fixes the legacy divergence under-penalty bug: once a unit triggers `fail`, `trip`, or produces a
non-finite (`NaN`/`Inf`) action at decision `k_stop`, EVERY remaining step `k >= k_stop` in that
window is charged the hard cap `L_FAIL = 500.0`, yielding a strictly bounded per-unit average loss
`J_i in [0.0, 500.0]`.
"""
from __future__ import annotations

from typing import Optional, Union

import torch

from hflash.core.linear_kernel import HUBER, huber
from hflash.core.types import L_FAIL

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
