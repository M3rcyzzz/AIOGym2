"""Outcome-Verified Closed-Loop Dual-Rollout Winner-Guided Training for AIO M.6.2 (100% training-side).

Provides scale-invariant bounded relative closed-loop regret scoring, strict safety dominance,
4-regime outcome-verified row selection & continuous weighting (`tea_win`, `stu_dagger`, `stu_win`,
`tie`, `both_trip`), and trajectory packing into the exact `M6Trainer.phase1_update` dict schema.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from hflash.core.linear_kernel import HUBER, huber
from hflash.core.types import L_FAIL, ProcessBatch, StepOut

_SEQ_KEYS: tuple[str, ...] = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")


@dataclass(frozen=True)
class DualRolloutSelection:
    """Outcome-verified row selection, continuous regret weights, role flags, and telemetry."""

    keep_rows: torch.Tensor      # (B_out,) long indices into 0..2*B_dual-1 (2*u=S, 2*u+1=T)
    unit_w: torch.Tensor         # (B_out,) float32 per-row BC weights
    is_stu_win: torch.Tensor     # (B_out,) bool
    is_stu_dagger: torch.Tensor  # (B_out,) bool
    is_both_trip: torch.Tensor   # (B_out,) bool
    delta_rel: torch.Tensor      # (B_dual,) float32 bounded relative regret in [-1, +1]
    telemetry: dict[str, Any]


def compute_dual_outcomes_and_weights(
    costs_stu: torch.Tensor,
    costs_tea: torch.Tensor,
    trip_stu: torch.Tensor,
    trip_tea: torch.Tensor,
    *,
    w_min: float = 0.15,
    w_max: float = 3.0,
    self_anchor: float = 0.15,
    dagger_mult: float = 0.50,
    dagger_delta_min: float = 0.05,
    eps_j: float = 0.05,
    use_omni: bool = True,
    dagger_eligible: Optional[torch.Tensor] = None,
) -> DualRolloutSelection:
    """Compute scale-invariant bounded relative regret & 4-regime outcome-verified row weights."""
    if costs_stu.ndim != 2 or costs_tea.shape != costs_stu.shape:
        raise ValueError(f"Expected 2D matching cost shapes, got {tuple(costs_stu.shape)} vs {tuple(costs_tea.shape)}")
    b_dual = int(costs_stu.shape[0])
    if trip_stu.shape != (b_dual,) or trip_tea.shape != (b_dual,):
        raise ValueError(f"Expected trip shapes ({b_dual},), got {tuple(trip_stu.shape)} and {tuple(trip_tea.shape)}")
    w_lo, w_hi = float(w_min), float(w_max)
    s_anc, d_mul, d_min, ej = float(self_anchor), float(dagger_mult), float(dagger_delta_min), float(eps_j)
    if not (math.isfinite(w_lo) and math.isfinite(w_hi) and 0.0 <= w_lo <= w_hi):
        raise ValueError(f"Invalid weight bounds: w_min={w_min}, w_max={w_max}")
    if not (math.isfinite(s_anc) and s_anc >= 0.0 and math.isfinite(d_mul) and d_mul >= 0.0 and math.isfinite(ej) and ej > 0.0):
        raise ValueError(f"Invalid dual hyperparameters: self_anchor={self_anchor}, dagger_mult={dagger_mult}, eps_j={eps_j}")

    dev = costs_stu.device
    if dagger_eligible is not None:
        if dagger_eligible.shape != (b_dual,):
            raise ValueError(f"Expected dagger_eligible shape ({b_dual},), got {tuple(dagger_eligible.shape)}")
        dag_elig = dagger_eligible.to(device=dev, dtype=torch.bool)
    else:
        dag_elig = torch.ones(b_dual, device=dev, dtype=torch.bool)
    if costs_stu.shape[1] > 0:
        j_stu = costs_stu.float().mean(dim=1)
        j_tea = costs_tea.float().mean(dim=1)
    else:
        j_stu = torch.zeros(b_dual, device=dev, dtype=torch.float32)
        j_tea = torch.zeros(b_dual, device=dev, dtype=torch.float32)
    trip_s = trip_stu.to(device=dev, dtype=torch.bool)
    trip_t = trip_tea.to(device=dev, dtype=torch.bool)
    stu_safe, tea_safe = ~trip_s, ~trip_t

    denom = torch.maximum(torch.maximum(j_stu, j_tea), torch.full_like(j_stu, ej))
    delta_rel = ((j_stu - j_tea) / denom).clamp(-1.0, 1.0)
    delta_rel = torch.where(tea_safe & (~stu_safe), torch.ones_like(delta_rel), delta_rel)
    delta_rel = torch.where(stu_safe & (~tea_safe), -torch.ones_like(delta_rel), delta_rel)

    tea_win_u = tea_safe & (delta_rel > 0.0)
    stu_win_u = stu_safe & (delta_rel < 0.0)
    tie_u = tea_safe & stu_safe & (delta_rel == 0.0)
    both_trip_u = (~tea_safe) & (~stu_safe)

    w_tea_win = w_lo + (w_hi - w_lo) * delta_rel.clamp_min(0.0)
    dag_u = tea_win_u & bool(use_omni) & dag_elig & (delta_rel > d_min) & (d_mul > 0.0)

    keep_s = stu_win_u | both_trip_u | dag_u
    keep_t = tea_win_u | tie_u
    keep_2 = torch.stack((keep_s, keep_t), dim=1).reshape(-1)
    w_s = torch.where(
        dag_u, d_mul * w_tea_win,
        torch.where(stu_win_u, torch.full_like(delta_rel, s_anc), torch.zeros_like(delta_rel)),
    )
    w_t = torch.where(
        tea_win_u, w_tea_win,
        torch.where(tie_u, torch.full_like(delta_rel, w_lo), torch.zeros_like(delta_rel)),
    )
    w_2 = torch.stack((w_s, w_t), dim=1).reshape(-1)
    zeros_u = torch.zeros_like(stu_win_u)

    keep_rows = keep_2.nonzero(as_tuple=False).flatten()
    unit_w = w_2.index_select(0, keep_rows).to(dtype=torch.float32)
    is_stu_win = torch.stack((stu_win_u, zeros_u), dim=1).reshape(-1).index_select(0, keep_rows)
    is_stu_dagger = torch.stack((dag_u, zeros_u), dim=1).reshape(-1).index_select(0, keep_rows)
    is_both_trip = torch.stack((both_trip_u, zeros_u), dim=1).reshape(-1).index_select(0, keep_rows)

    telemetry = {
        "dual_op_stu": float(j_stu.mean().item()) if b_dual > 0 else 0.0,
        "dual_op_tea": float(j_tea.mean().item()) if b_dual > 0 else 0.0,
        "dual_tea_win_rate": float(tea_win_u.float().mean().item()) if b_dual > 0 else 0.0,
        "dual_stu_win_rate": float(stu_win_u.float().mean().item()) if b_dual > 0 else 0.0,
        "dual_tie_rate": float(tie_u.float().mean().item()) if b_dual > 0 else 0.0,
        "dual_mean_regret": float(delta_rel.mean().item()) if b_dual > 0 else 0.0,
        "dual_mean_unit_w": float(unit_w.mean().item()) if unit_w.numel() > 0 else 0.0,
        "dual_trip_stu": float(trip_s.float().mean().item()) if b_dual > 0 else 0.0,
        "dual_trip_tea": float(trip_t.float().mean().item()) if b_dual > 0 else 0.0,
        "dual_b_out": int(keep_rows.numel()),
    }
    return DualRolloutSelection(
        keep_rows=keep_rows,
        unit_w=unit_w,
        is_stu_win=is_stu_win,
        is_stu_dagger=is_stu_dagger,
        is_both_trip=is_both_trip,
        delta_rel=delta_rel,
        telemetry=telemetry,
    )


def stack_dual_frames(frames: Sequence[torch.Tensor], b_dual: int) -> torch.Tensor:
    """Stack pre-fork `(B_dual, ...)` and post-fork `(2*B_dual, ...)` tick frames into `(2*B_dual, T, ...)`."""
    pre_f = [t for t in frames if int(t.shape[0]) == b_dual]
    post_f = [t for t in frames if int(t.shape[0]) == 2 * b_dual]
    parts: list[torch.Tensor] = []
    if pre_f:
        parts.append(torch.stack(pre_f, dim=1).repeat_interleave(2, dim=0))
    if post_f:
        parts.append(torch.stack(post_f, dim=1))
    if not parts:
        raise ValueError("Cannot stack empty dual frame sequence")
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def _to_cpu_pinned(t: torch.Tensor, pin: bool) -> torch.Tensor:
    c = t.detach().cpu()
    return c.pin_memory() if pin else c


def _gather_dual_item(
    item: Union[torch.Tensor, Sequence[torch.Tensor]],
    keep_rows: torch.Tensor,
    b_dual: int,
    *,
    pin_cpu: bool = False,
    to_half: bool = False,
) -> torch.Tensor:
    """Gather kept rows from either a stacked `(2*b_dual|b_dual, ...)` tensor or mixed pre/post tick list."""
    keep_u = keep_rows // 2
    if isinstance(item, torch.Tensor):
        idx = keep_rows if int(item.shape[0]) == 2 * b_dual else keep_u
        out = item.index_select(0, idx.to(device=item.device, dtype=torch.long))
    else:
        pre_f = [t for t in item if int(t.shape[0]) == b_dual]
        post_f = [t for t in item if int(t.shape[0]) == 2 * b_dual]
        parts: list[torch.Tensor] = []
        if pre_f:
            p_t = torch.stack(pre_f, dim=1)
            parts.append(p_t.index_select(0, keep_u.to(device=p_t.device, dtype=torch.long)))
        if post_f:
            q_t = torch.stack(post_f, dim=1)
            parts.append(q_t.index_select(0, keep_rows.to(device=q_t.device, dtype=torch.long)))
        if not parts:
            raise ValueError("Cannot gather empty tick sequence in pack_dual_trajectory")
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    if to_half:
        out = out.half()
    return _to_cpu_pinned(out, pin_cpu)


def pack_dual_trajectory(
    *,
    keep_rows: torch.Tensor,
    unit_w: torch.Tensor,
    b_dual: int,
    pre_steps: int,
    seq_buf: Mapping[str, Union[torch.Tensor, Sequence[torch.Tensor]]],
    oracle_a_can: Union[torch.Tensor, Sequence[torch.Tensor]],
    action_mask: Union[torch.Tensor, Sequence[torch.Tensor]],
    alive_ctrl: Union[torch.Tensor, Sequence[torch.Tensor]],
    has_linear: torch.Tensor,
    dir_known: torch.Tensor,
    outer_pi_bm: torch.Tensor,
    aux_targets: Optional[Mapping[str, Union[torch.Tensor, Sequence[torch.Tensor]]]] = None,
    aux_trusted_mask: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
    rma_targets: Optional[Mapping[str, Union[torch.Tensor, Sequence[torch.Tensor]]]] = None,
    plan_mask: Optional[torch.Tensor] = None,
    pin_cpu: bool = False,
) -> dict[str, Any]:
    """Gather kept dual-rollout rows into the exact `phase1_update` trajectory dict schema."""
    g = lambda x, half=False: _gather_dual_item(x, keep_rows, b_dual, pin_cpu=pin_cpu, to_half=half)  # noqa: E731
    traj: dict[str, Any] = {k: g(seq_buf[k]) for k in _SEQ_KEYS}
    traj.update({
        "pre_steps": int(pre_steps),
        "dir_known": g(dir_known),
        "outer_pi_bm": g(outer_pi_bm),
        "oracle_a_can": g(oracle_a_can),
        "action_mask": g(action_mask),
        "alive_ctrl": g(alive_ctrl),
        "has_linear": g(has_linear),
        "aux_targets": (
            {k: g(v, half=True) for k, v in aux_targets.items() if (isinstance(v, torch.Tensor) or len(v) > 0)}
            if aux_targets else {}
        ),
        "rma_targets": (
            {k: g(v, half=True) for k, v in rma_targets.items() if (isinstance(v, torch.Tensor) or len(v) > 0)}
            if rma_targets else {}
        ),
        "unit_w": _to_cpu_pinned(unit_w.to(dtype=torch.float32), pin_cpu),
        "regret_score": float(unit_w.float().mean().item()) if unit_w.numel() > 0 else 0.0,
    })
    if aux_trusted_mask is not None and (isinstance(aux_trusted_mask, torch.Tensor) or len(aux_trusted_mask) > 0):
        traj["aux_trusted_mask"] = g(aux_trusted_mask)
    if plan_mask is not None:
        traj["plan_mask"] = g(plan_mask)
    return traj


@torch.no_grad()
def compute_public_target_step_cost(
    batch: ProcessBatch,
    out_step: StepOut,
    k_sim: int,
    dev: torch.device,
    *,
    extra_dead: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Counterfactual single-step Huber loss replacing ONLY `rst`-row `rref` with delayed public `ref`.

    Uses the exact same `(batch, out_step)` trajectory, `_reference` delay (`out_step.err`, `out_step.alo`,
    `out_step.ahi`), zone violation (`out_step.viol`), move cost (`out_step.move`), and `L_FAIL` death
    latch as `hflash.core.linear_kernel.step_linear`, treating `rst` rows identically to normal tracked
    rows (`erc -> err`, `huber_d -> HUBER + max(-alo, ahi)`). Strictly read-only diagnostic helper.
    """
    sim_dev = out_step.loss.device
    phys_dtype = out_step.loss.dtype
    c = batch.c
    ev = (
        out_step.fail.to(device=dev, dtype=torch.bool)
        | out_step.trip.to(device=dev, dtype=torch.bool)
        | (~torch.isfinite(out_step.loss.to(device=dev)))
    )
    if "rst" not in c:
        rl = out_step.loss.to(device=dev, dtype=torch.float32)
        bad = ev if extra_dead is None else (ev | extra_dead.to(device=dev, dtype=torch.bool))
        return torch.where(
            bad,
            torch.full_like(rl, float(L_FAIL)),
            rl.nan_to_num(float(L_FAIL), float(L_FAIL), 0.0).clamp(0.0, float(L_FAIL)),
        )

    rst = c["rst"].to(device=sim_dev) > 0
    has_rst_u = rst.any(dim=-1)
    if not bool(has_rst_u.any().item()):
        rl = out_step.loss.to(device=dev, dtype=torch.float32)
        bad = ev if extra_dead is None else (ev | extra_dead.to(device=dev, dtype=torch.bool))
        return torch.where(
            bad,
            torch.full_like(rl, float(L_FAIL)),
            rl.nan_to_num(float(L_FAIL), float(L_FAIL), 0.0).clamp(0.0, float(L_FAIL)),
        )

    seg = batch.seg_at(int(k_sim))
    cvw = batch.task(seg)["cvw"].to(device=sim_dev, dtype=phys_dtype)
    n_row = (c["trk"] + c["zon"]).to(device=sim_dev, dtype=phys_dtype).sum(dim=-1).clamp_min(1.0)
    alo = out_step.alo.to(device=sim_dev, dtype=phys_dtype)
    ahi = out_step.ahi.to(device=sim_dev, dtype=phys_dtype)
    err = out_step.err.to(device=sim_dev, dtype=phys_dtype)
    viol = out_step.viol.to(device=sim_dev, dtype=phys_dtype)
    move = out_step.move.to(device=sim_dev, dtype=phys_dtype)

    huber_d_pub = HUBER + torch.maximum(-alo, ahi)
    raw_loss_pub = ((cvw * huber(err, huber_d_pub)).sum(dim=-1) + 10.0 * huber(viol).sum(dim=-1)) / n_row + move
    rl_pub = torch.where(has_rst_u, raw_loss_pub, out_step.loss).to(device=dev, dtype=torch.float32)
    ev_pub = ev | (~torch.isfinite(rl_pub))
    bad = ev_pub if extra_dead is None else (ev_pub | extra_dead.to(device=dev, dtype=torch.bool))
    return torch.where(
        bad,
        torch.full_like(rl_pub, float(L_FAIL)),
        rl_pub.nan_to_num(float(L_FAIL), float(L_FAIL), 0.0).clamp(0.0, float(L_FAIL)),
    )


@torch.no_grad()
def compute_dual_pub_flip_telemetry(
    costs_stu: torch.Tensor,
    costs_tea: torch.Tensor,
    costs_pub_stu: torch.Tensor,
    costs_pub_tea: torch.Tensor,
    trip_stu: torch.Tensor,
    trip_tea: torch.Tensor,
    has_rst_u: torch.Tensor,
    *,
    w_min: float = 0.15,
    w_max: float = 3.0,
    eps_j: float = 0.05,
    tie_eps: float = 1e-6,
    hiw_thresh: float = 1.0,
) -> dict[str, Any]:
    """Read-only #591 diagnostic: winner flip rate on both-safe `rst` units under `rref -> ref` swap."""
    if costs_stu.ndim != 2 or costs_tea.shape != costs_stu.shape:
        raise ValueError(
            f"Expected matching 2D official cost shapes, got {tuple(costs_stu.shape)} vs {tuple(costs_tea.shape)}"
        )
    if costs_pub_stu.shape != costs_stu.shape or costs_pub_tea.shape != costs_stu.shape:
        raise ValueError(
            f"Expected public cost shapes {tuple(costs_stu.shape)}, got "
            f"{tuple(costs_pub_stu.shape)} and {tuple(costs_pub_tea.shape)}"
        )
    b_dual = int(costs_stu.shape[0])
    if trip_stu.shape != (b_dual,) or trip_tea.shape != (b_dual,) or has_rst_u.shape != (b_dual,):
        raise ValueError(
            f"Expected 1D unit masks of shape ({b_dual},), got "
            f"trip_stu={tuple(trip_stu.shape)}, trip_tea={tuple(trip_tea.shape)}, has_rst_u={tuple(has_rst_u.shape)}"
        )
    if b_dual == 0 or int(costs_stu.shape[1]) == 0:
        return {
            "dual_pub_rst_units": 0,
            "dual_pub_flip_rate": 0.0,
            "dual_pub_flip_hiw_n": 0,
            "dual_pub_flip_hiw_rate": 0.0,
        }

    dev = costs_stu.device
    j_stu = costs_stu.float().mean(dim=1)
    j_tea = costs_tea.float().mean(dim=1)
    j_pub_stu = costs_pub_stu.to(device=dev, dtype=torch.float32).mean(dim=1)
    j_pub_tea = costs_pub_tea.to(device=dev, dtype=torch.float32).mean(dim=1)

    both_safe = (~trip_stu.to(device=dev, dtype=torch.bool)) & (~trip_tea.to(device=dev, dtype=torch.bool))
    eligible = both_safe & has_rst_u.to(device=dev, dtype=torch.bool)
    n_rst = int(eligible.sum().item())
    if n_rst == 0:
        return {
            "dual_pub_rst_units": 0,
            "dual_pub_flip_rate": 0.0,
            "dual_pub_flip_hiw_n": 0,
            "dual_pub_flip_hiw_rate": 0.0,
        }

    diff_off = j_stu - j_tea
    diff_pub = j_pub_stu - j_pub_tea
    non_tie = (diff_off.abs() >= float(tie_eps)) & (diff_pub.abs() >= float(tie_eps))
    flipped = eligible & non_tie & ((diff_off > 0.0) != (diff_pub > 0.0))

    denom = torch.maximum(torch.maximum(j_stu, j_tea), torch.full_like(j_stu, float(eps_j)))
    delta_rel = ((j_stu - j_tea) / denom).clamp(-1.0, 1.0)
    tea_win_u = both_safe & (delta_rel > 0.0)
    w_tea_win = float(w_min) + (float(w_max) - float(w_min)) * delta_rel.clamp_min(0.0)
    hiw_u = eligible & tea_win_u & (w_tea_win > float(hiw_thresh))
    n_hiw = int(hiw_u.sum().item())

    return {
        "dual_pub_rst_units": n_rst,
        "dual_pub_flip_rate": float(flipped.sum().item()) / float(n_rst),
        "dual_pub_flip_hiw_n": n_hiw,
        "dual_pub_flip_hiw_rate": (float((flipped & hiw_u).sum().item()) / float(n_hiw)) if n_hiw > 0 else 0.0,
    }


__all__ = [
    "DualRolloutSelection",
    "compute_dual_outcomes_and_weights",
    "compute_dual_pub_flip_telemetry",
    "compute_public_target_step_cost",
    "pack_dual_trajectory",
    "stack_dual_frames",
]
