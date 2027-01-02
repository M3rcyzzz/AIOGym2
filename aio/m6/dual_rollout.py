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
    is_survival_win: Optional[torch.Tensor] = None,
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
    if is_survival_win is not None and bool(is_survival_win.any().item()):
        traj["is_survival_win"] = _to_cpu_pinned(is_survival_win.to(dtype=torch.bool), pin_cpu)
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


@dataclass(frozen=True)
class BestOf3RolloutSelection:
    """Outcome-verified Best-of-3 CRN (Student / OmniPlan / Damped-WCL-Oracle) selection & weights."""

    keep_rows: torch.Tensor      # (B_out,) long indices into 0..3*B_tri-1 (3*u=S, 3*u+1=O, 3*u+2=Ora)
    unit_w: torch.Tensor         # (B_out,) float32 per-row BC weights
    winner: torch.Tensor         # (B_tri,) long per-unit winner: 0=S, 1=O, 2=Ora, -1=all_trip
    is_stu_win: torch.Tensor     # (B_out,) bool
    is_omni_win: torch.Tensor    # (B_out,) bool
    is_ora_win: torch.Tensor     # (B_out,) bool
    is_stu_dagger: torch.Tensor  # (B_out,) bool
    is_all_trip: torch.Tensor    # (B_out,) bool
    delta_rel: torch.Tensor      # (B_tri,) float32 bounded relative regret of Student vs winner in [-1, +1]
    telemetry: dict[str, Any]
    is_survival_win: Optional[torch.Tensor] = None  # (B_out,) bool modifier for all-trip survival tie-break wins


def _reduce_branch_cost(cost: torch.Tensor, name: str) -> torch.Tensor:
    if cost.ndim == 1:
        return cost.float()
    if cost.ndim == 2:
        if cost.shape[1] > 0:
            return cost.float().mean(dim=1)
        return torch.zeros(cost.shape[0], device=cost.device, dtype=torch.float32)
    raise ValueError(f"Expected 1D or 2D tensor for {name}, got shape {tuple(cost.shape)}")


def compute_best_of_3_outcomes_and_weights(
    cost_stu: torch.Tensor,
    safe_stu: torch.Tensor,
    cost_omni: torch.Tensor,
    safe_omni: torch.Tensor,
    cost_ora: torch.Tensor,
    safe_ora: torch.Tensor,
    quiet_mask: Optional[torch.Tensor] = None,
    ora_eligible: Optional[torch.Tensor] = None,
    dagger_eligible: Optional[torch.Tensor] = None,
    *,
    ora_margin: float = 0.02,
    quiet_weight: float = 1.0,
    w_min: float = 0.15,
    w_max: float = 3.0,
    self_anchor: float = 0.15,
    dagger_mult: float = 0.50,
    dagger_delta_min: float = 0.05,
    eps_j: float = 0.05,
    use_omni: bool = True,
    blind_mask: Optional[torch.Tensor] = None,
    alive_steps_stu: Optional[torch.Tensor] = None,
    alive_steps_omni: Optional[torch.Tensor] = None,
    alive_steps_ora: Optional[torch.Tensor] = None,
    all_trip_survival_tiebreak: bool = False,
    survival_margin_steps: int = 16,
    survival_min_steps: int = 32,
    survival_weight_cap: float = 0.25,
) -> BestOf3RolloutSelection:
    """Compute safety-first, anti-leak Best-of-3 CRN selection: `argmin(Student, OmniPlan, Damped-WCL-Oracle)`.

    Candidates per unit `u in 0..B-1`:
      - 0 (`3*u + 0`): Student (`S`)
      - 1 (`3*u + 1`): OmniPlan (`O`)
      - 2 (`3*u + 2`): Damped-WCL-Oracle (`Ora`), strictly eligible ONLY where
        `ora_eligible & (~quiet_mask) & (~blind_mask)`.

    Selection rule:
      - Safe strictly beats tripped across all 3 candidates.
      - Among safe candidates, `Ora` wins iff `ora_eff_elig` AND either (both `S` and `O` tripped)
        OR `cost_ora < min_safe(cost_stu, cost_omni) * (1.0 - ora_margin)`.
      - Whenever `Ora` does not win, falls back cleanly to exact dual-rollout Student-vs-OmniPlan
        selection & weighting (honoring `dagger_eligible`), with optional `quiet_weight` multiplier
        applied to quiet-unit weights (identity when `quiet_weight == 1.0`).
      - Student-state DAgger recovery (`dag_u`) is decoupled from `~ora_win_u`: whenever `use_omni`
        is True and the public teacher is safe and beats Student beyond `dagger_delta_min` on an
        eligible unit (`omni_win_so & (delta_rel_so > d_min)`), Student's own trajectory row
        (`3*u + 0`) is ALSO kept for public-teacher DAgger relabeling even when Oracle (`3*u + 2`)
        wins on that unit.
    """
    if cost_omni.shape != cost_stu.shape or cost_ora.shape != cost_stu.shape:
        raise ValueError(
            f"Expected matching cost shapes across (stu, omni, ora), got "
            f"{tuple(cost_stu.shape)}, {tuple(cost_omni.shape)}, {tuple(cost_ora.shape)}"
        )
    j_stu = _reduce_branch_cost(cost_stu, "cost_stu")
    dev = j_stu.device
    j_omni = _reduce_branch_cost(cost_omni, "cost_omni").to(device=dev)
    j_ora = _reduce_branch_cost(cost_ora, "cost_ora").to(device=dev)
    b_tri = int(j_stu.shape[0])

    for nm, t_flag in (("safe_stu", safe_stu), ("safe_omni", safe_omni), ("safe_ora", safe_ora)):
        if t_flag.shape != (b_tri,):
            raise ValueError(f"Expected {nm} shape ({b_tri},), got {tuple(t_flag.shape)}")
    margin = float(ora_margin)
    qw = float(quiet_weight)
    w_lo, w_hi = float(w_min), float(w_max)
    s_anc, d_mul, d_min, ej = float(self_anchor), float(dagger_mult), float(dagger_delta_min), float(eps_j)
    if not (math.isfinite(margin) and 0.0 <= margin < 1.0):
        raise ValueError(f"ora_margin must be finite in [0.0, 1.0), got {ora_margin}")
    if not (math.isfinite(qw) and qw >= 0.0):
        raise ValueError(f"quiet_weight must be finite and >= 0.0, got {quiet_weight}")
    if not (math.isfinite(w_lo) and math.isfinite(w_hi) and 0.0 <= w_lo <= w_hi):
        raise ValueError(f"Invalid weight bounds: w_min={w_min}, w_max={w_max}")
    if not (math.isfinite(s_anc) and s_anc >= 0.0 and math.isfinite(d_mul) and d_mul >= 0.0 and math.isfinite(ej) and ej > 0.0):
        raise ValueError(f"Invalid Best-of-3 hyperparameters: self_anchor={self_anchor}, dagger_mult={dagger_mult}, eps_j={eps_j}")

    def _opt_bool(t: Optional[torch.Tensor], default: bool, nm: str) -> torch.Tensor:
        if t is None:
            return torch.full((b_tri,), default, device=dev, dtype=torch.bool)
        if t.shape != (b_tri,):
            raise ValueError(f"Expected {nm} shape ({b_tri},), got {tuple(t.shape)}")
        return t.to(device=dev, dtype=torch.bool)

    s_stu = safe_stu.to(device=dev, dtype=torch.bool)
    s_omni = safe_omni.to(device=dev, dtype=torch.bool)
    s_ora = safe_ora.to(device=dev, dtype=torch.bool)
    q_mask = _opt_bool(quiet_mask, False, "quiet_mask")
    ora_elig_in = _opt_bool(ora_eligible, True, "ora_eligible")
    dag_elig = _opt_bool(dagger_eligible, True, "dagger_eligible")
    b_mask = _opt_bool(blind_mask, False, "blind_mask")

    # Strict anti-leak gate: Oracle NEVER eligible on quiet OR blind/ineligible units!
    ora_eff_elig = ora_elig_in & (~q_mask) & (~b_mask)
    quiet_blocked_u = q_mask
    blind_blocked_u = (~q_mask) & (b_mask | (~ora_elig_in))

    # Best safe public candidate cost (tripped candidates have effective cost +inf)
    inf_v = torch.full_like(j_stu, float("inf"))
    j_stu_eff = torch.where(s_stu, j_stu, inf_v)
    j_omni_eff = torch.where(s_omni, j_omni, inf_v)
    j_pub_best = torch.minimum(j_stu_eff, j_omni_eff)
    pub_any_safe = s_stu | s_omni
    # Safe strictly beats tripped; among safe candidates, Oracle beats min(S, O) by ora_margin
    ora_beats_pub = s_ora & ((~pub_any_safe) | (j_ora < (j_pub_best * (1.0 - margin))))
    ora_win_u = ora_eff_elig & ora_beats_pub

    # Exact dual-rollout Student-vs-OmniPlan comparison for fallback units
    denom_so = torch.maximum(torch.maximum(j_stu, j_omni), torch.full_like(j_stu, ej))
    delta_rel_so = ((j_stu - j_omni) / denom_so).clamp(-1.0, 1.0)
    delta_rel_so = torch.where(s_omni & (~s_stu), torch.ones_like(delta_rel_so), delta_rel_so)
    delta_rel_so = torch.where(s_stu & (~s_omni), -torch.ones_like(delta_rel_so), delta_rel_so)

    omni_win_so = s_omni & (delta_rel_so > 0.0)
    stu_win_so = s_stu & (delta_rel_so < 0.0)
    tie_so = s_omni & s_stu & (delta_rel_so == 0.0)
    both_trip_so = (~s_omni) & (~s_stu)

    # Oracle relative regret vs Student (safety dominance -> +1.0 when S tripped and Ora safe)
    denom_sora = torch.maximum(torch.maximum(j_stu, j_ora), torch.full_like(j_stu, ej))
    delta_rel_ora = ((j_stu - j_ora) / denom_sora).clamp(-1.0, 1.0)
    delta_rel_ora = torch.where(s_ora & (~s_stu), torch.ones_like(delta_rel_ora), delta_rel_ora)
    delta_rel = torch.where(ora_win_u, delta_rel_ora, delta_rel_so)

    omni_win_u = (~ora_win_u) & omni_win_so
    stu_win_u = (~ora_win_u) & stu_win_so
    tie_u = (~ora_win_u) & tie_so
    # Raw all-failure mask is NEVER mutated so `b3_all_trip_rate` and safe win rates remain exact.
    raw_all_trip_u = (~ora_win_u) & both_trip_so
    all_trip_unrescued_u = raw_all_trip_u

    # Optional all-trip survival-time tie-break (OFF by default): when all 3 branches trip, surviving
    # meaningfully longer can optionally provide a strictly down-weighted scalar loss term (`<= survival_weight_cap`,
    # normalized separately from `b3_balanced` so down-weighting NEVER cancels) on the earlier pre-crash
    # prefix, while preserving raw `raw_all_trip_u` telemetry and strict Art. 3 quiet/blind Oracle blocking.
    surv_omni_u = torch.zeros_like(raw_all_trip_u)
    surv_ora_u = torch.zeros_like(raw_all_trip_u)
    w_surv_u = torch.zeros_like(j_stu)
    if (
        bool(all_trip_survival_tiebreak)
        and alive_steps_stu is not None
        and alive_steps_omni is not None
        and alive_steps_ora is not None
        and b_tri > 0
    ):
        for nm_a, t_a in (
            ("alive_steps_stu", alive_steps_stu),
            ("alive_steps_omni", alive_steps_omni),
            ("alive_steps_ora", alive_steps_ora),
        ):
            if t_a.shape != (b_tri,):
                raise ValueError(f"Expected {nm_a} shape ({b_tri},), got {tuple(t_a.shape)}")
        s_marg = max(1, int(survival_margin_steps))
        s_min = max(1, int(survival_min_steps))
        s_wcap = max(0.0, min(1.0, float(survival_weight_cap)))
        t_stu = alive_steps_stu.to(device=dev, dtype=torch.float32)
        t_omni = alive_steps_omni.to(device=dev, dtype=torch.float32)
        t_ora_raw = alive_steps_ora.to(device=dev, dtype=torch.float32)
        # Strict anti-leak gate: ineligible / quiet / blind units can NEVER select Oracle in survival tie-break!
        t_ora_eff = torch.where(ora_eff_elig, t_ora_raw, torch.full_like(t_ora_raw, -1.0))

        # Prefer public OmniPlan on ties; Oracle wins survival tie-break iff strictly eligible and survives longer.
        ora_beats_omni_surv = ora_eff_elig & (t_ora_eff > t_omni)
        t_best = torch.where(ora_beats_omni_surv, t_ora_eff, t_omni)
        can_surv_rescue = raw_all_trip_u & (t_best >= float(s_min)) & ((t_best - t_stu) >= float(s_marg))
        surv_ora_u = can_surv_rescue & ora_beats_omni_surv
        surv_omni_u = can_surv_rescue & (~ora_beats_omni_surv)

        t_horizon = (
            float(cost_stu.shape[1])
            if (cost_stu.ndim == 2 and int(cost_stu.shape[1]) > 0)
            else float(max(s_min, 1))
        )
        rel_surv_gain = ((t_best - t_stu) / max(t_horizon, 1.0)).clamp(0.0, 1.0)
        # Strict scalar down-weight in `(0, survival_weight_cap]` applied AFTER unweighted normalization.
        w_surv_lo = min(0.05, s_wcap)
        w_surv_u = torch.where(
            can_surv_rescue,
            w_surv_lo + (s_wcap - w_surv_lo) * rel_surv_gain,
            torch.zeros_like(j_stu),
        )
        all_trip_unrescued_u = raw_all_trip_u & (~can_surv_rescue)

    # Per-unit winner index: 0=Student, 1=OmniPlan (incl. safe S-O ties), 2=Oracle, -1=all tripped (incl. survival tie-break)
    winner = torch.full((b_tri,), -1, device=dev, dtype=torch.long)
    winner = torch.where(stu_win_u, torch.zeros_like(winner), winner)
    winner = torch.where(omni_win_u | tie_u, torch.ones_like(winner), winner)
    winner = torch.where(ora_win_u, torch.full_like(winner, 2), winner)

    # Continuous regret weights matching compute_dual_outcomes_and_weights on non-Oracle units.
    # Decouple Student-state DAgger recovery (`dag_u`) from `~ora_win_u`: even when Oracle wins
    # (`3*u + 2`), if the safe public teacher meaningfully beats Student (`omni_win_so`), also keep
    # Student's own trajectory row (`3*u + 0`) for public-teacher DAgger relabeling.
    w_omni_win = w_lo + (w_hi - w_lo) * delta_rel_so.clamp_min(0.0)
    w_ora_win = w_lo + (w_hi - w_lo) * delta_rel_ora.clamp_min(0.0)
    dag_u = omni_win_so & bool(use_omni) & dag_elig & (delta_rel_so > d_min) & (d_mul > 0.0)

    q_mult = torch.where(q_mask, torch.full_like(j_stu, qw), torch.ones_like(j_stu))
    w_s = torch.where(
        dag_u, d_mul * w_omni_win,
        torch.where(stu_win_u, torch.full_like(delta_rel, s_anc), torch.zeros_like(delta_rel)),
    ) * q_mult
    w_o = torch.where(
        omni_win_u, w_omni_win,
        torch.where(
            tie_u, torch.full_like(delta_rel, w_lo),
            torch.where(surv_omni_u, w_surv_u, torch.zeros_like(delta_rel)),
        ),
    ) * q_mult
    w_c = torch.where(ora_win_u, w_ora_win, torch.where(surv_ora_u, w_surv_u, torch.zeros_like(delta_rel)))

    keep_s = stu_win_u | all_trip_unrescued_u | dag_u
    keep_o = omni_win_u | tie_u | surv_omni_u
    keep_c = ora_win_u | surv_ora_u

    keep_3 = torch.stack((keep_s, keep_o, keep_c), dim=1).reshape(-1)
    w_3 = torch.stack((w_s, w_o, w_c), dim=1).reshape(-1)
    zeros_u = torch.zeros_like(stu_win_u)

    keep_rows = keep_3.nonzero(as_tuple=False).flatten()
    unit_w = w_3.index_select(0, keep_rows).to(dtype=torch.float32)
    is_stu_win = torch.stack((stu_win_u, zeros_u, zeros_u), dim=1).reshape(-1).index_select(0, keep_rows)
    is_omni_win = torch.stack((zeros_u, omni_win_u | tie_u, zeros_u), dim=1).reshape(-1).index_select(0, keep_rows)
    is_ora_win = torch.stack((zeros_u, zeros_u, ora_win_u), dim=1).reshape(-1).index_select(0, keep_rows)
    is_stu_dagger = torch.stack((dag_u, zeros_u, zeros_u), dim=1).reshape(-1).index_select(0, keep_rows)
    # `is_all_trip` stays True on EVERY all-failure unit (including survival tie-break rows), so
    # `role_sum == 1` holds and survival tie-break never masquerades as a safe win!
    is_all_trip = torch.stack((all_trip_unrescued_u, surv_omni_u, surv_ora_u), dim=1).reshape(-1).index_select(0, keep_rows)
    is_survival_win = torch.stack((zeros_u, surv_omni_u, surv_ora_u), dim=1).reshape(-1).index_select(0, keep_rows)

    ora_fin = torch.isfinite(j_ora) & ora_eff_elig
    op_ora_mean = float(j_ora[ora_fin].mean().item()) if bool(ora_fin.any().item()) else 0.0
    surv_win_u = surv_omni_u | surv_ora_u
    telemetry: dict[str, Any] = {
        "b3_stu_win": float(stu_win_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_omni_win": float(omni_win_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_ora_win": float(ora_win_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_tie_rate": float(tie_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_all_trip_rate": float(raw_all_trip_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_surv_win_rate": float(surv_win_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_ora_eligible_frac": float(ora_eff_elig.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_quiet_ora_blocked": int(quiet_blocked_u.sum().item()),
        "b3_blind_ora_blocked": int(blind_blocked_u.sum().item()),
        "b3_op_stu": float(j_stu.mean().item()) if b_tri > 0 else 0.0,
        "b3_op_omni": float(j_omni.mean().item()) if b_tri > 0 else 0.0,
        "b3_op_ora": op_ora_mean,
        "b3_trip_stu": float((~s_stu).float().mean().item()) if b_tri > 0 else 0.0,
        "b3_trip_omni": float((~s_omni).float().mean().item()) if b_tri > 0 else 0.0,
        "b3_trip_ora": float(((~s_ora) & ora_eff_elig).float().mean().item()) if b_tri > 0 else 0.0,
        "b3_mean_regret": float(delta_rel.mean().item()) if b_tri > 0 else 0.0,
        "b3_mean_unit_w": float(unit_w.mean().item()) if unit_w.numel() > 0 else 0.0,
        "b3_b_out": int(keep_rows.numel()),
        "b3_dag_rate": float(dag_u.float().mean().item()) if b_tri > 0 else 0.0,
        "b3_dag_on_ora_win": float((dag_u & ora_win_u).float().mean().item()) if b_tri > 0 else 0.0,
    }
    return BestOf3RolloutSelection(
        keep_rows=keep_rows,
        unit_w=unit_w,
        winner=winner,
        is_stu_win=is_stu_win,
        is_omni_win=is_omni_win,
        is_ora_win=is_ora_win,
        is_stu_dagger=is_stu_dagger,
        is_all_trip=is_all_trip,
        delta_rel=delta_rel,
        telemetry=telemetry,
        is_survival_win=is_survival_win,
    )


def mask_survival_crash_tail(
    act_mask: torch.Tensor,
    alive_ctrl: torch.Tensor,
    keep_row_indices: torch.Tensor,
    is_survival_win: Optional[torch.Tensor],
    *,
    crash_tail_steps: int = 16,
) -> None:
    """In-place mask out the final `crash_tail_steps` pre-trip ticks on all-trip survival-win rows.

    Prevents BC from imitating the fatal action tail leading into a survival-win branch's own trip,
    restricting supervision strictly to its earlier stabilizing prefix `[0, alive_steps - crash_tail_steps)`.
    """
    if is_survival_win is None or int(crash_tail_steps) <= 0 or int(act_mask.shape[1]) <= 0:
        return
    if not bool(is_survival_win.any().item()):
        return
    surv_rows = keep_row_indices[is_survival_win].to(device=act_mask.device, dtype=torch.long)
    t_len = int(act_mask.shape[1])
    t_idx = torch.arange(t_len, device=act_mask.device, dtype=torch.long)[None, :]
    alive_cnt = alive_ctrl.index_select(0, surv_rows).to(device=act_mask.device, dtype=torch.long).sum(dim=1)
    cutoff = (alive_cnt - int(crash_tail_steps)).clamp_min(0)
    keep_prefix = t_idx < cutoff[:, None]
    act_mask[surv_rows] = act_mask[surv_rows] & keep_prefix[:, :, None]


def stack_tri_frames(frames: Sequence[torch.Tensor], b_tri: int) -> torch.Tensor:
    """Stack pre-fork `(B_tri, ...)` and post-fork `(3*B_tri, ...)` tick frames into `(3*B_tri, T, ...)`."""
    pre_f = [t for t in frames if int(t.shape[0]) == b_tri]
    post_f = [t for t in frames if int(t.shape[0]) == 3 * b_tri]
    parts: list[torch.Tensor] = []
    if pre_f:
        parts.append(torch.stack(pre_f, dim=1).repeat_interleave(3, dim=0))
    if post_f:
        parts.append(torch.stack(post_f, dim=1))
    if not parts:
        raise ValueError("Cannot stack empty tri frame sequence")
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def _gather_tri_item(
    item: Union[torch.Tensor, Sequence[torch.Tensor]],
    keep_rows: torch.Tensor,
    b_tri: int,
    *,
    pin_cpu: bool = False,
    to_half: bool = False,
) -> torch.Tensor:
    """Gather kept rows from either a stacked `(3*b_tri|b_tri, ...)` tensor or mixed pre/post tick list."""
    keep_u = keep_rows // 3
    if isinstance(item, torch.Tensor):
        idx = keep_rows if int(item.shape[0]) == 3 * b_tri else keep_u
        out = item.index_select(0, idx.to(device=item.device, dtype=torch.long))
    else:
        pre_f = [t for t in item if int(t.shape[0]) == b_tri]
        post_f = [t for t in item if int(t.shape[0]) == 3 * b_tri]
        parts: list[torch.Tensor] = []
        if pre_f:
            p_t = torch.stack(pre_f, dim=1)
            parts.append(p_t.index_select(0, keep_u.to(device=p_t.device, dtype=torch.long)))
        if post_f:
            q_t = torch.stack(post_f, dim=1)
            parts.append(q_t.index_select(0, keep_rows.to(device=q_t.device, dtype=torch.long)))
        if not parts:
            raise ValueError("Cannot gather empty tick sequence in pack_tri_trajectory")
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    if to_half:
        out = out.half()
    return _to_cpu_pinned(out, pin_cpu)


def pack_tri_trajectory(
    *,
    keep_rows: torch.Tensor,
    unit_w: torch.Tensor,
    b_tri: int,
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
    is_survival_win: Optional[torch.Tensor] = None,
    pin_cpu: bool = False,
) -> dict[str, Any]:
    """Gather kept Best-of-3 rows into the exact `phase1_update` trajectory dict schema."""
    g = lambda x, half=False: _gather_tri_item(x, keep_rows, b_tri, pin_cpu=pin_cpu, to_half=half)  # noqa: E731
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
    if is_survival_win is not None and bool(is_survival_win.any().item()):
        traj["is_survival_win"] = _to_cpu_pinned(is_survival_win.to(dtype=torch.bool), pin_cpu)
    return traj


__all__ = [
    "BestOf3RolloutSelection",
    "DualRolloutSelection",
    "compute_best_of_3_outcomes_and_weights",
    "compute_dual_outcomes_and_weights",
    "compute_dual_pub_flip_telemetry",
    "compute_public_target_step_cost",
    "mask_survival_crash_tail",
    "pack_dual_trajectory",
    "pack_tri_trajectory",
    "stack_dual_frames",
    "stack_tri_frames",
]
