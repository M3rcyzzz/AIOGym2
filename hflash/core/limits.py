"""Symmetric command-bound intersection for task and inner-loop limits (#326).

Only use announced/visible sides at the current decision step.
"""
from __future__ import annotations

from typing import Any

import torch


def command_bounds(
    lo: torch.Tensor,
    hi: torch.Tensor,
    cap: Any,
    lower_known: torch.Tensor,
    upper_known: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Intersect nonempty task bounds `[lo, hi]` with announced inner-loop capability bounds.

    Precedence & coordinate-reflection symmetry (`x' = c - x`):
      - Overlapping (`left <= right`): returns exact intersection `[left, right]`, `conflict=False`.
      - Disjoint (`left > right`): upper-level task authority takes precedence for commanded `u`,
        collapsing symmetrically to the nearest task-permitted endpoint (`[lo, lo]` when
        `cap_hi < lo`, `[hi, hi]` when `cap_lo > hi`), with `conflict=True`.
      - Realized actuator readback `xv` independently obeys inner-loop limits `[cap_lo, cap_hi]`.
      - Single-step slew limits still apply; an out-of-box position does not teleport in one step.
    """
    left = torch.where(lower_known, torch.maximum(lo, cap.cap_lo.to(lo.dtype)), lo)
    right = torch.where(upper_known, torch.minimum(hi, cap.cap_hi.to(hi.dtype)), hi)
    conflict = left > right
    return torch.minimum(left, hi), torch.maximum(right, lo), conflict
