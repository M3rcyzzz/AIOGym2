"""Privileged physical ground-truth state (`PhysicsState`) for asymmetric RL critics and diagnostics.

Exposes ONLY raw physical true states (zero private feature engineering such as teacher
free-responses or identification labels), uniformly for both linear-kernel and mechanistic plants.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from hflash.core.types import ProcessBatch, SimState


@dataclass
class PhysicsState:
    """Raw privileged physical state snapshot (`torch.no_grad()`)."""

    y_true: torch.Tensor
    cv_internal: torch.Tensor
    u_cmd: torch.Tensor
    u_act: torch.Tensor
    valve_stem: torch.Tensor
    disturbance_true: torch.Tensor
    delay_buffer: torch.Tensor
    dead_time_steps: torch.Tensor
    time_scale: torch.Tensor
    active_refs: torch.Tensor
    alo: torch.Tensor
    ahi: torch.Tensor
    failed: torch.Tensor
    tripped: torch.Tensor
    is_mech: torch.Tensor
    mech_x: Optional[torch.Tensor] = None
    linear_modes: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None


@torch.no_grad()
def extract_physics_state(batch: ProcessBatch, state: SimState, k: int) -> PhysicsState:
    """Extract a privileged physical ground-truth snapshot from `(batch, state)` at decision `k`."""
    c = batch.c
    is_mech = (c["mech"] > 0) if "mech" in c else torch.zeros(batch.n, dtype=torch.bool, device=batch.device)
    has_mech = bool(len(batch.mech_groups) > 0)
    # Current active delayed reference / allowance from state history (lag 0 = current published,
    # or exact delayed reference matching step() scoring).
    active_refs = state.thist[:, 0]
    alo = state.alo[:, 0]
    ahi = state.ahi[:, 0]

    return PhysicsState(
        y_true=state.yt,
        cv_internal=state.v,
        u_cmd=state.u,
        u_act=state.ua,
        valve_stem=state.xv,
        disturbance_true=state.d,
        delay_buffer=state.buf,
        dead_time_steps=state.dead_steps,
        time_scale=state.phi,
        active_refs=active_refs,
        alo=alo,
        ahi=ahi,
        failed=state.fail,
        tripped=state.tripped,
        is_mech=is_mech,
        mech_x=state.mx if has_mech else None,
        linear_modes=(state.sr, state.si, state.l1, state.l2),
    )
