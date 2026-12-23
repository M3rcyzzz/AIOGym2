"""Vectorized GPU Structured Local Joint-Action Fork Search (`aio/m5_search/fork_search.py`).

Training/simulation-only module (ZERO deploy imports or deploy-controller dependencies!).

Implements Endgame Sampled-MuZero Real-Hflash Fork Search:
  - Structured iCEM macro-action candidate proposal (`propose_structured_candidates`):
      `original`, `hold`, `decel`, `feasible_inward`, `pulse_then_hold_pos`,
      `pulse_then_hold_neg`, `pulse_then_brake`, `small_probe`, `elite_reuse`,
      and AR(1) temporally-correlated dense + sparse multi-MV joint perturbations.
  - Zero-leakage causal Hflash evaluation (`make_causal_eval_batch`) with Common Random Numbers
    across all candidates of each unit and optional Monte Carlo future disturbance averaging.
  - POMDP sister-plant belief aggregation (`build_belief_sister_worlds`) with immediate
    tick-1 closed-loop branching under ambiguity (non-clairvoyant dual control).
  - Optional 2+ round CEM refinement preserving `original`, `hold`, and previous-round best.
  - Optional learned tail-value bootstrapping (`value_head`) strictly on surviving branches.
  - Strict lexicographic survival + improvement-weighted target distribution (`cand_weights`)
    with hard tie-gate (`sample_confidence == 0.0` on pure noise ties).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from aio.m4.core_v5 import M5Policy, M5State
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
)
from aio.m4.obs_v2 import (
    MV_IDX,
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m5_search.belief_forks import (
    _search_unit_seeds,
    assign_crn_search_seeds,
    build_belief_sister_worlds,
    make_causal_eval_batch,
)
from aio.m5_search.diff_proposal import (
    DiffProposalConfig,
    DiffProposalResult,
    is_differentiable_batch,
    propose_belief_grad_candidates,
    propose_belief_grad_result,
)
from aio.m5_search.horizon_adapt import (
    DelayHorizonProfile,
    _align_up,
    compute_causal_delay_horizon,
)
from hflash.core.rng import compute_row_key
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState


@dataclass
class SearchConfig:
    n_candidates: int = 24
    cem_rounds: int = 1
    macro_len: int = 4
    horizon_ticks: int = 48
    gamma: float = 0.985
    delta_scale: float = 0.25
    n_belief_worlds: int = 2
    belief_obs_sigma: float = 0.15
    resample_future_disturbances: bool = True
    n_mc_noise: int = 1
    bootstrap_weight: float = 0.0
    temp_beta: float = 12.0
    top_k_weights: int = 3
    persistent_shift: bool = True
    shift_decay_rho: float = 0.85
    shift_len: int = 12
    tie_rel_tol: float = 0.01
    tie_abs_tol: float = 0.05
    orig_scale_floor: float = 0.05
    guard_mode: str = "adaptive_fast"
    cost_field: str = "loss"
    use_bf16: bool = True
    use_belief_grad_proposal: bool = False
    diff_grad_horizon: int = 12
    diff_n_grad_steps: int = 1
    diff_step_scales: tuple[float, ...] = (0.15, 0.35, 0.65)
    diff_policy_continuation: bool = False
    adaptive_horizon: bool = False
    max_adaptive_horizon: int = 144
    max_adaptive_diff_horizon: int = 136
    diff_multi_knot: bool = False
    diff_shared_path_steps: int = 3
    dense_chunk_len: int = 1
    prune_collapsed_worlds: bool = False
    lazy_hist_ring: bool = False
    fast_fp32_clip: bool = False
    reuse_offset0_state: bool = False
    search_tail_refresh_mult: int = 1
    full_horizon_hold: bool = False
    calm_hold_zero_mixture: bool = False
    calm_hold_q_thresh: float = 1.0
    diff_calm_guard: bool = False
    compact_candidate_bank: bool = False
    urgency_coord: Optional[bool] = None
    adaptive_compute_alloc: bool = False


@dataclass
class ForkSearchResult:
    cand_actions_t0: torch.Tensor        # (B, K, M)
    cand_macro: torch.Tensor             # (B, K, L, M)
    cand_q: torch.Tensor                 # (B, K)
    cand_rollout_cost: torch.Tensor      # (B, K)
    cand_tail_value: torch.Tensor        # (B, K)
    cand_survived: torch.Tensor          # (B, K) bool
    cand_survival_ticks: torch.Tensor    # (B, K) long
    cand_weights: torch.Tensor           # (B, K) float32
    sample_confidence: torch.Tensor      # (B,) float32
    best_idx: torch.Tensor               # (B,) long
    best_action: torch.Tensor            # (B, M)
    orig_q: torch.Tensor                 # (B,)
    best_q: torch.Tensor                 # (B,)
    improvement_over_orig: torch.Tensor  # (B,)
    target_value: torch.Tensor           # (B,)
    elite_macro: torch.Tensor            # (B, L, M)
    belief_weights: torch.Tensor         # (B, W)
    belief_entropy: torch.Tensor         # (B,)
    cand_kinds: tuple[str, ...]
    stats: dict[str, Any]
    best_plan: Optional[torch.Tensor] = None             # (B, L_plan, M) float32 or None
    chunk_obs_v2: Optional[list[ObsV2Step]] = None       # list of M_max - 1 ObsV2Step (tau=1..M_max-1)
    chunk_actions: Optional[torch.Tensor] = None         # (B, M_max, M) float32 or None
    chunk_auth_mask: Optional[torch.Tensor] = None       # (B, M_max, M) bool or None
    chunk_value_targets: Optional[torch.Tensor] = None   # (B, M_max) float32 or None
    chunk_valid_mask: Optional[torch.Tensor] = None      # (B, M_max) bool or None


def _select_obs_v2_state(st: ObsV2State, idx: torch.Tensor) -> ObsV2State:
    idx_d = idx.to(device=st.prev_cv.device, dtype=torch.long)
    return ObsV2State(
        prev_cv=st.prev_cv[idx_d].detach().clone(),
        prev_cv_valid=st.prev_cv_valid[idx_d].detach().clone(),
        prev_ref=st.prev_ref[idx_d].detach().clone(),
        prev_dy_tol=st.prev_dy_tol[idx_d].detach().clone(),
        prev_dy_valid=st.prev_dy_valid[idx_d].detach().clone(),
        flat_run=st.flat_run[idx_d].detach().clone(),
        prev_mv_acc=st.prev_mv_acc[idx_d].detach().clone(),
        prev_mv_valid=st.prev_mv_valid[idx_d].detach().clone(),
        act_slip_ema=st.act_slip_ema[idx_d].detach().clone(),
    )


def _select_m5_state(
    st: M5State,
    idx: torch.Tensor,
    *,
    keep_edge_proj: bool = False,
) -> M5State:
    out = st.detach().index_select(idx, dim=0)
    if not keep_edge_proj:
        out.cached_edge_proj = None
    return out


def _select_obs_dict(obs: Mapping[str, Any], idx: torch.Tensor) -> dict[str, Any]:
    """Index-select leading batch dim 0 across all batched tensors in an Hflash obs mapping."""
    b_ref: Optional[int] = None
    for val in obs.values():
        if isinstance(val, torch.Tensor) and val.ndim >= 1:
            b_ref = int(val.shape[0])
            break
    out: dict[str, Any] = {}
    for key, val in obs.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and b_ref is not None and int(val.shape[0]) == b_ref:
            out[key] = val.index_select(0, idx.to(device=val.device, dtype=torch.long))
        else:
            out[key] = val
    return out


def _default_knot_edges(plan_len: int) -> tuple[int, ...]:
    """Build monotonic 4-knot (or shorter) boundary edges covering `[0, plan_len]`."""
    plen = max(1, int(plan_len))
    if plen == 16:
        return (0, 4, 8, 12, 16)
    if plen == 12:
        return (0, 2, 4, 8, 12)
    if plen < 4:
        return tuple(range(plen + 1))
    e1 = max(1, plen // 6)
    e2 = max(e1 + 1, plen // 3)
    e3 = max(e2 + 1, (2 * plen) // 3)
    if e3 >= plen:
        return tuple(sorted({0, e1, e2, plen}))
    return (0, e1, e2, e3, plen)


def _ar1_colored_noise(
    shape: tuple[int, ...],
    *,
    rho: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Generate AR(1) temporally-correlated Gaussian noise along dim -2 (`L`) on CPU -> `device`."""
    # shape = (..., L, M)
    z = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)
    L = shape[-2]
    if L <= 1 or rho <= 0.0:
        return z.to(device=device)
    r = float(min(max(rho, 0.0), 0.99))
    s = math.sqrt(max(1.0 - r * r, 1e-6))
    out = torch.empty_like(z)
    out[..., 0, :] = z[..., 0, :]
    for t in range(1, L):
        out[..., t, :] = r * out[..., t - 1, :] + s * z[..., t, :]
    return out.to(device=device)


def _clip_candidates_at_t0(
    obs_fork: Mapping[str, Any],
    cand_t0: torch.Tensor,
    *,
    device: torch.device,
    use_fp64: bool = True,
) -> torch.Tensor:
    """Vectorized public write-auth & rail clipping for `(B, K, M)` candidates at tick `t_f`."""
    b, k, m = cand_t0.shape
    obs_rep: dict[str, Any] = {}
    for key, val in obs_fork.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == b:
            obs_rep[key] = val.repeat_interleave(k, dim=0)
        else:
            obs_rep[key] = val
    _auth, clipped = compute_public_write_auth_and_clip(
        obs_rep,
        cand_t0.reshape(b * k, m),
        device=device,
        unbatched=False,
        use_fp64=use_fp64,
    )
    return clipped.reshape(b, k, m)


def _public_mv_rail_fraction(obs_fork: Mapping[str, Any], device: torch.device) -> torch.Tensor:
    """Compute public normalized valve position `z in [0, 1]` from `obs_fork` (zero privileged access)."""
    use_wp = (
        obs_fork.get("mv_write_point_pos") is not None
        and obs_fork.get("mv_write_point_lo") is not None
        and obs_fork.get("mv_write_point_hi") is not None
    )
    if use_wp:
        pos = obs_fork["mv_write_point_pos"].to(device=device, dtype=torch.float32)
        lo = obs_fork["mv_write_point_lo"].to(device=device, dtype=torch.float32)
        hi = obs_fork["mv_write_point_hi"].to(device=device, dtype=torch.float32)
    else:
        pos = obs_fork["mv_pos"].to(device=device, dtype=torch.float32)
        lo = obs_fork["mv_lo"].to(device=device, dtype=torch.float32)
        hi = obs_fork["mv_hi"].to(device=device, dtype=torch.float32)
    span = (hi - lo).clamp_min(1e-9)
    return ((pos - lo) / span).clamp(0.0, 1.0)


def _public_direction_hint(
    obs_v2_fork: ObsV2Step,
    prior: torch.Tensor,
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Compute a 100% public signed unit direction `(B, M)` for symmetric `±` macro-primitives.

    Uses public `prior` signed links x public `obs_v2_fork.err_eff` where available, falling back
    to `sign(a_orig)` or deterministic Rademacher `±1` when blind/zero (evaluated strictly by Hflash).
    """
    b, m = a_orig.shape
    err = obs_v2_fork.err_eff.to(device=device, dtype=torch.float32)  # (B, C)
    wt = (obs_v2_fork.cv_weight.to(device=device, dtype=torch.float32) + 0.5) * obs_v2_fork.cv_mask.to(device=device, dtype=torch.float32) * (1.0 - obs_v2_fork.is_dv.to(device=device, dtype=torch.float32))
    p = prior.to(device=device, dtype=torch.float32)
    known_sgn = p[..., 1] * (p[..., 0] > 0.5).float() * (p[..., 2] > 0.5).float()  # (B, C, M)
    mv_score = torch.einsum("bc,bcm->bm", err * wt, known_sgn)  # (B, M)

    rand_sgn = (torch.randint(0, 2, (b, m), generator=generator, device="cpu").float() * 2.0 - 1.0).to(device=device)
    has_prior_dir = mv_score.abs() > 1e-4
    has_orig_dir = a_orig.abs() > 0.05
    d = torch.where(
        has_prior_dir,
        mv_score.sign(),
        torch.where(has_orig_dir, a_orig.sign(), rand_sgn),
    )
    return d * auth_mask.to(device=device, dtype=torch.float32)


def _use_urgency_coord(cfg: SearchConfig) -> bool:
    """Return True iff urgency-targeted single-MV coord selection is enabled."""
    uc = getattr(cfg, "urgency_coord", None)
    if uc is None:
        return bool(getattr(cfg, "compact_candidate_bank", False))
    return bool(uc)


def _compute_public_mv_urgency(
    obs_v2_fork: ObsV2Step,
    prior: torch.Tensor,
    auth_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute strictly public per-MV urgency `(B, M)` = `(sum_c |prior[c,m]| * |err_eff[c]| * (cv_weight[c] + 0.5)) * auth[m]`."""
    err_abs = obs_v2_fork.err_eff.to(device=device, dtype=torch.float32).abs()  # (B, C)
    cv_w = (
        (obs_v2_fork.cv_weight.to(device=device, dtype=torch.float32) + 0.5)
        * obs_v2_fork.cv_mask.to(device=device, dtype=torch.float32)
        * (1.0 - obs_v2_fork.is_dv.to(device=device, dtype=torch.float32))
    )
    p = prior.to(device=device, dtype=torch.float32)
    link_mag = p[..., 1].abs() * (p[..., 0] > 0.5).float() * (p[..., 2] > 0.5).float()  # (B, C, M)
    auth_f = auth_mask.to(device=device, dtype=torch.float32)
    return torch.einsum("bc,bcm->bm", err_abs * cv_w, link_mag) * auth_f


def _make_distinct_blind_probes(
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    obs_fork: Mapping[str, Any],
    *,
    n_probes: int,
    macro_len: int,
    plan_len: int,
    search_seed: int,
    fork_tick: int,
    device: torch.device,
    use_fp64_clip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `n_probes` strictly distinct orthogonal/signed `exec_len=1` blind probes (zero Slot 0 clones!).

    100% strictly causal & Art. 3 blind-invariant (uses ONLY public `a_orig`, `auth_mask`, `obs_fork`,
    `search_seed`, `fork_tick`). Uses a 4x4 Hadamard orthogonal sign basis with seeded Rademacher column
    signs, writable-MV permutation, strictly distinct amplitudes `(0.16, 0.22, 0.28, 0.34)`, and inward
    rail reflection whenever `a_orig + delta` saturates against a hard MV bound.
    """
    b, m = a_orig.shape
    np_cnt = max(0, int(n_probes))
    L = max(1, int(macro_len))
    L_plan = max(L, int(plan_len))
    if np_cnt == 0:
        return (
            torch.zeros((b, 0, L, m), device=device, dtype=torch.float32),
            torch.zeros((b, 0, L_plan, m), device=device, dtype=torch.float32),
            torch.zeros((b, 0, L_plan), device=device, dtype=torch.float32),
            torch.ones((b, 0), device=device, dtype=torch.long),
        )

    auth_b = auth_mask.to(device=device, dtype=torch.bool)
    auth_f = auth_b.to(dtype=torch.float32)
    gen_seed = ((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176) ^ 0x5B11D90B) & 0x7FFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(gen_seed)

    # Seeded column Rademacher signs & writable-first MV rank assignment
    col_sgn = (torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0).to(device=device)
    perm_key = torch.rand((b, m), generator=gen, device="cpu").to(device=device) + (1.0 - auth_f) * 10.0
    order_m = torch.argsort(perm_key, dim=-1)  # writable MVs come first
    rank_w = torch.empty_like(order_m)
    rank_w.scatter_(-1, order_m, torch.arange(m, device=device, dtype=torch.long)[None, :].expand(b, m))
    n_w = auth_b.to(dtype=torch.long).sum(dim=-1)  # (B,)

    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [-1.0, 1.0, 1.0, -1.0],
        ],
        device=device,
        dtype=torch.float32,
    )  # (4, 4) mutually orthogonal rows
    base_mags = (0.16, 0.22, 0.28, 0.34)
    rank_mod4 = rank_w % 4

    cand_pos_list: list[torch.Tensor] = []
    cand_neg_list: list[torch.Tensor] = []
    for p_i in range(np_cnt):
        row_h = h4[p_i % 4][rank_mod4]  # (B, M)
        # Ensure distinct signed directions when n_w == 1 or n_w == 2
        if (p_i % 4) == 1:
            row_h = torch.where((n_w == 1)[:, None], -row_h, row_h)
        elif (p_i % 4) == 2:
            row_h = torch.where((n_w == 2)[:, None], -row_h, row_h)
        elif (p_i % 4) == 3:
            row_h = torch.where((n_w == 1)[:, None], -row_h, row_h)
        flip_cycle = -1.0 if ((p_i // 4) % 2 == 1) else 1.0
        mag_p = base_mags[p_i] if p_i < len(base_mags) else (0.14 + 0.05 * (p_i % 5))
        delta_p = (flip_cycle * mag_p) * row_h * col_sgn * auth_f
        cand_pos_list.append((a_orig + delta_p).clamp(-1.0, 1.0) * auth_f)
        cand_neg_list.append((a_orig - delta_p).clamp(-1.0, 1.0) * auth_f)

    pos_stack = _clip_candidates_at_t0(obs_fork, torch.stack(cand_pos_list, dim=1), device=device, use_fp64=use_fp64_clip)
    neg_stack = _clip_candidates_at_t0(obs_fork, torch.stack(cand_neg_list, dim=1), device=device, use_fp64=use_fp64_clip)
    # If +delta saturated onto a_orig at a rail, reflect to -delta cleanly!
    stuck_pos = (pos_stack - a_orig[:, None, :]).abs().amax(dim=-1) < 1e-4  # (B, np_cnt)
    probes_t0 = torch.where(stuck_pos[:, :, None], neg_stack, pos_stack) * auth_f[:, None, :]

    probe_macro = torch.zeros((b, np_cnt, L, m), device=device, dtype=torch.float32)
    probe_macro[:, :, 0, :] = probes_t0
    probe_plan = torch.zeros((b, np_cnt, L_plan, m), device=device, dtype=torch.float32)
    probe_plan[:, :, 0, :] = probes_t0
    probe_blend = torch.zeros((b, np_cnt, L_plan), device=device, dtype=torch.float32)
    probe_blend[:, :, 0] = 1.0
    probe_exec = torch.ones((b, np_cnt), device=device, dtype=torch.long)
    return probe_macro.contiguous(), probe_plan.contiguous(), probe_blend.contiguous(), probe_exec.contiguous()


def _split_horizon_buckets(h_roll_list: Sequence[int]) -> list[list[int]]:
    """Split unit indices into at most 2 sub-batches `(fast, slow)` whenever `max(h) >= 1.5 * median(h)`."""
    n = len(h_roll_list)
    if n <= 1:
        return [list(range(n))] if n == 1 else []
    hs = [int(h_roll_list[u]) for u in range(n)]
    h_max = max(hs)
    h_min = min(hs)
    h_med = float(statistics.median(hs))
    if h_max > h_min and float(h_max) >= 1.5 * h_med:
        cut = h_med if h_med < float(h_max) else float(h_min)
        lo = [u for u in range(n) if float(h_roll_list[u]) <= cut]
        hi = [u for u in range(n) if float(h_roll_list[u]) > cut]
        if lo and hi:
            return [lo, hi]
    return [list(range(n))]


def _compute_tier0_calm_mask(
    *,
    obs_v2_fork: ObsV2Step,
    a_orig: torch.Tensor,
    mu_fork: torch.Tensor,
    prev_req_base: torch.Tensor,
    is_blind_unit: torch.Tensor,
    diff_active_u: torch.Tensor,
    h_no_prune_t: torch.Tensor,
    prefix_exec_actions: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute strictly public causal Tier 0 settled/calm fast-path mask `(B,)` bool.

    Condition (100% public causal observables only):
      `in_flight_u < 0.02 & max_err_u < 0.25 & max_viol_u == 0 & near_rail_u < 0.5
       & pi_active_u < 0.05 & ~is_blind_u & ~diff_active_u`
    """
    b = int(a_orig.shape[0])
    mv_m = obs_v2_fork.mv_mask.to(device=device, dtype=torch.float32)  # (B, M)
    cv_ctrl = (
        (obs_v2_fork.cv_mask.to(device=device, dtype=torch.float32) > 0.5)
        & (obs_v2_fork.is_dv.to(device=device, dtype=torch.float32) <= 0.5)
    )
    zero_cv = torch.zeros((b, int(cv_ctrl.shape[1])), device=device, dtype=torch.float32)

    # 1. in_flight_u: max over recent executed actions in causal delay+lag window, prev_req, du_innov, mv_ack_pending
    in_flight_u = torch.maximum(
        (prev_req_base.to(device=device, dtype=torch.float32).abs() * mv_m).amax(dim=-1),
        (obs_v2_fork.du_innov.to(device=device, dtype=torch.float32).abs() * mv_m).amax(dim=-1),
    )
    ack_pend = (
        obs_v2_fork.mv_feat.to(device=device, dtype=torch.float32)[..., MV_IDX["mv_ack_pending"]] * mv_m
    ).amax(dim=-1)
    in_flight_u = torch.maximum(in_flight_u, ack_pend)
    if (
        prefix_exec_actions is not None
        and prefix_exec_actions.ndim == 3
        and int(prefix_exec_actions.shape[0]) == b
        and int(prefix_exec_actions.shape[1]) > 0
    ):
        t_pre = int(prefix_exec_actions.shape[1])
        win_u = h_no_prune_t.to(device=device, dtype=torch.long).clamp(min=16, max=t_pre)
        t_start_u = (t_pre - win_u)[:, None]  # (B, 1)
        t_grid = torch.arange(t_pre, device=device, dtype=torch.long)[None, :]  # (1, T_pre)
        in_win = t_grid >= t_start_u  # (B, T_pre)
        p_act_mag = (prefix_exec_actions.to(device=device, dtype=torch.float32).abs() * mv_m[:, None, :]).amax(dim=-1)
        in_flight_hist = torch.where(in_win, p_act_mag, torch.zeros_like(p_act_mag)).amax(dim=-1)
        in_flight_u = torch.maximum(in_flight_u, in_flight_hist)

    # 2. max_err_u & max_viol_u over active controlled CVs
    err_abs = obs_v2_fork.err_eff.to(device=device, dtype=torch.float32).abs()
    max_err_u = torch.where(cv_ctrl, err_abs, zero_cv).amax(dim=-1)
    viol_both = torch.maximum(
        obs_v2_fork.viol_lo.to(device=device, dtype=torch.float32).abs(),
        obs_v2_fork.viol_hi.to(device=device, dtype=torch.float32).abs(),
    )
    max_viol_u = torch.where(cv_ctrl, viol_both, zero_cv).amax(dim=-1)

    # 3. near_rail_u & pi_active_u over active MVs
    near_rail_u = (
        obs_v2_fork.mv_feat.to(device=device, dtype=torch.float32)[..., MV_IDX["mv_near_rail"]] * mv_m
    ).amax(dim=-1)
    pi_active_u = torch.maximum(
        (a_orig.to(device=device, dtype=torch.float32).abs() * mv_m).amax(dim=-1),
        (mu_fork.to(device=device, dtype=torch.float32).abs() * mv_m).amax(dim=-1),
    )

    return (
        (in_flight_u < 0.02)
        & (max_err_u < 0.25)
        & (max_viol_u <= 1e-7)
        & (near_rail_u < 0.5)
        & (pi_active_u < 0.05)
        & (~is_blind_unit.to(device=device, dtype=torch.bool))
        & (~diff_active_u.to(device=device, dtype=torch.bool))
    )


def _build_plans_from_macros(
    cand_macro: torch.Tensor,
    *,
    a_orig: torch.Tensor,
    plan_len: int,
    persistent_shift: bool,
    rho: float,
    cand_kinds: Optional[Sequence[str]] = None,
    lead_lag_plans: Optional[Mapping[int, torch.Tensor]] = None,
    full_horizon_hold: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct unified `(cand_plan: (B, K, L_plan, M), cand_blend: (B, K, L_plan))` tensors.

    Encodes all candidate execution modes cleanly in one vectorized representation:
      - `original`: `blend = 0.0` (exact unmodified closed-loop policy `mu_f`).
      - `hold`: `plan = 0.0, blend = 1.0`.
      - `decel`: `offset=0 -> 0.5*a_orig (blend=1.0)`, `offset>=1 -> plan=0.0, blend=0.5`.
      - structured lead-lag plans (`pulse_then_brake`, `soft_push_then_hold`, `reverse_pulse`):
        exact multi-step `plan` with `blend = 1.0`.
      - legacy persistent shifts: `plan = cand_macro[:, k, 0]`, `blend = rho^offset`.
      - legacy macro mode (`persistent_shift=False`): `plan[:, :, :L] = cand_macro`, `blend = 1.0`.
    """
    b, k_cnt, L, m = cand_macro.shape
    dev = cand_macro.device
    L_plan = max(L, int(plan_len))
    cand_plan = torch.zeros((b, k_cnt, L_plan, m), device=dev, dtype=torch.float32)
    cand_blend = torch.zeros((b, k_cnt, L_plan), device=dev, dtype=torch.float32)

    if persistent_shift:
        rho_f = float(rho)
        rho_pows = torch.tensor(
            [1.0] + [rho_f ** tau for tau in range(1, L_plan)],
            device=dev,
            dtype=torch.float32,
        )
        ll_map = lead_lag_plans or {}
        for k_i in range(k_cnt):
            kind_i = cand_kinds[k_i] if (cand_kinds is not None and k_i < len(cand_kinds)) else ""
            if kind_i == "original":
                cand_plan[:, k_i, 0, :] = a_orig
                cand_blend[:, k_i, :] = 0.0
            elif kind_i in ("hold", "hold_full"):
                cand_plan[:, k_i, :, :] = 0.0
                cand_blend[:, k_i, :] = 1.0
            elif kind_i == "hold_1step":
                cand_plan[:, k_i, :, :] = 0.0
                cand_blend[:, k_i, 0] = 1.0
                if L_plan > 1:
                    cand_blend[:, k_i, 1:] = 0.0
            elif kind_i.startswith("blind_probe"):
                cand_plan[:, k_i, :, :] = 0.0
                cand_plan[:, k_i, 0, :] = cand_macro[:, k_i, 0, :]
                cand_blend[:, k_i, 0] = 1.0
                if L_plan > 1:
                    cand_blend[:, k_i, 1:] = 0.0
            elif kind_i == "decel":
                cand_plan[:, k_i, 0, :] = cand_macro[:, k_i, 0, :]
                cand_blend[:, k_i, 0] = 1.0
                if L_plan > 1:
                    cand_plan[:, k_i, 1:, :] = 0.0
                    cand_blend[:, k_i, 1:] = 0.5
            elif k_i in ll_map:
                lp = ll_map[k_i].to(device=dev, dtype=torch.float32)
                copy_t = min(L_plan, int(lp.shape[1]))
                cand_plan[:, k_i, :copy_t, :] = lp[:, :copy_t, :]
                cand_plan[:, k_i, 0, :] = cand_macro[:, k_i, 0, :]
                cand_blend[:, k_i, :copy_t] = 1.0
            else:
                cand_plan[:, k_i, :, :] = cand_macro[:, k_i, 0, :][:, None, :]
                cand_blend[:, k_i, :] = rho_pows[None, :]
    else:
        cand_plan[:, :, :L, :] = cand_macro
        cand_blend[:, :, :L] = 1.0
        if cand_kinds is not None:
            for k_i, kind_i in enumerate(cand_kinds):
                if kind_i == "original":
                    cand_blend[:, k_i, :] = 0.0
                elif kind_i == "hold_1step":
                    cand_plan[:, k_i, :, :] = 0.0
                    cand_blend[:, k_i, 0] = 1.0
                    if L_plan > 1:
                        cand_blend[:, k_i, 1:] = 0.0
                elif kind_i.startswith("blind_probe"):
                    cand_plan[:, k_i, :, :] = 0.0
                    cand_plan[:, k_i, 0, :] = cand_macro[:, k_i, 0, :]
                    cand_blend[:, k_i, 0] = 1.0
                    if L_plan > 1:
                        cand_blend[:, k_i, 1:] = 0.0
                elif full_horizon_hold and kind_i in ("hold", "hold_full"):
                    cand_plan[:, k_i, :, :] = 0.0
                    cand_blend[:, k_i, :] = 1.0

    return cand_plan.contiguous(), cand_blend.contiguous()


def propose_structured_candidates(
    a_orig: torch.Tensor,
    obs_fork: Mapping[str, Any],
    obs_v2_fork: ObsV2Step,
    prior: torch.Tensor,
    auth_mask: torch.Tensor,
    cfg: SearchConfig,
    *,
    is_blind_unit: Optional[torch.Tensor] = None,
    elite_macro_prev: Optional[torch.Tensor] = None,
    search_seed: int = 0,
    fork_tick: int = 0,
    cem_round: int = 0,
    plan_len: Optional[int] = None,
    h_roll_eff: Optional[int] = None,
    h_roll_u: Optional[torch.Tensor] = None,
    compact_domain: Optional[Literal["lin_unwired", "lin_wired", "ndiff"]] = None,
    return_plans: bool = False,
) -> Any:
    """Propose `(B, K, L, M)` structured + iCEM AR(1) macro-action candidates & per-candidate exec lengths.

    Returns:
        `(cand_macro, cand_exec_len, cand_kinds)` (or 5-tuple adding `(cand_plan, cand_blend)`
        when `return_plans=True`):
          - `cand_macro`: `(B, K, L, M)` float32, with `offset=0` strictly clipped via public write auth.
          - `cand_exec_len`: `(B, K)` long in `[1, L_plan]` — ticks `[0, exec_len)` execute plan/macro
            before handing control back to frozen student `policy.step_act` (`original` and `small_probe`
            always use `exec_len=1`; under blind POMDP ambiguity, `hold`/`decel`/`inward` and lead-lag
            candidates also branch immediately at `offset=1`).
          - `cand_kinds`: `tuple[str, ...]` of length `K`.
    """
    dev = a_orig.device
    b, m = a_orig.shape
    use_compact = bool(getattr(cfg, "compact_candidate_bank", False))
    use_urg_coord = _use_urgency_coord(cfg)
    K_req = max(2, int(cfg.n_candidates))
    if use_compact:
        dom_eff = compact_domain if compact_domain is not None else "ndiff"
        k_cap = 12 if dom_eff == "lin_unwired" else (14 if dom_eff == "lin_wired" else 16)
        K = max(2, min(K_req, k_cap))
    else:
        dom_eff = None
        K = K_req
    L = max(1, int(cfg.macro_len))
    delta = float(cfg.delta_scale)
    use_ps = bool(getattr(cfg, "persistent_shift", True))
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    shift_L = max(1, int(plan_len) if plan_len is not None else int(getattr(cfg, "shift_len", 12)))
    L_plan = max(L, shift_L) if use_ps else max(L, int(plan_len) if plan_len is not None else L)
    auth_f = auth_mask.to(device=dev, dtype=torch.float32)  # (B, M)
    blind_b = (
        torch.zeros((b,), device=dev, dtype=torch.bool)
        if is_blind_unit is None
        else is_blind_unit.to(device=dev, dtype=torch.bool).reshape(b)
    )

    gen_seed = ((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176) ^ (int(cem_round) * 65537) ^ 0x2F6E2B1) & 0x7FFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(gen_seed)

    macros: list[torch.Tensor] = []  # each (B, L, M)
    exec_lens: list[torch.Tensor] = []  # each (B,) long
    kinds: list[str] = []
    lead_lag_plans: dict[int, torch.Tensor] = {}

    ones_b = torch.ones((b,), device=dev, dtype=torch.long)
    full_L_b = torch.full((b,), L, device=dev, dtype=torch.long)
    blind_or_L = torch.where(blind_b, ones_b, full_L_b)
    use_fhh = bool(getattr(cfg, "full_horizon_hold", False))
    if h_roll_u is not None:
        hold_len_b = h_roll_u.to(device=dev, dtype=torch.long).reshape(b).clamp_min(1)
    else:
        hold_len = max(1, int(h_roll_eff) if h_roll_eff is not None else int(cfg.horizon_ticks))
        hold_len_b = torch.full((b,), hold_len, device=dev, dtype=torch.long)
    hold_exec_b = torch.where(blind_b, ones_b, hold_len_b)

    # ------------------------------------------------------------------
    # V4.3 Domain-Aware Compact Candidate Bank (K_lin=12 / K_wired=14 / K_ndiff=16)
    # ------------------------------------------------------------------
    if use_compact:
        assert dom_eff is not None
        shift_L_b = torch.full((b,), shift_L if use_ps else L, device=dev, dtype=torch.long)
        shift_blind_or_L = torch.where(blind_b, ones_b, shift_L_b)
        dir_pub = _public_direction_hint(obs_v2_fork, prior, a_orig, auth_f, gen, dev)
        fine_delta = max(0.03, 0.25 * delta)
        mid_delta = max(0.06, 0.50 * delta)
        full_delta = max(0.12, delta)

        # Anchor 0: original
        m_orig = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
        m_orig[:, 0, :] = a_orig
        macros.append(m_orig)
        exec_lens.append(ones_b)
        kinds.append("original")

        # Anchor 1: hold_full (or hold if full_horizon_hold=False)
        macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
        exec_lens.append(hold_exec_b if use_fhh else shift_blind_or_L)
        kinds.append("hold_full" if use_fhh else "hold")

        # Anchor 2: hold_1step (a_0=0, exec_len=1, hand back to pi_old at tick 1)
        if K > len(macros):
            macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
            exec_lens.append(ones_b)
            kinds.append("hold_1step")

        # Anchor 3: decel
        if K > len(macros):
            m_decel = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_decel[:, 0, :] = 0.5 * a_orig
            if L >= 2:
                m_decel[:, 1, :] = 0.25 * a_orig
            macros.append(m_decel)
            exec_lens.append(shift_blind_or_L)
            kinds.append("decel")

        # Anchor 4: feasible_inward
        if K > len(macros):
            z = _public_mv_rail_fraction(obs_fork, dev)
            inward_0 = torch.where(
                z < 0.05,
                torch.full_like(a_orig, delta),
                torch.where(z > 0.95, torch.full_like(a_orig, -delta), -0.5 * a_orig),
            ) * auth_f
            m_inw = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            for t_i in range(L):
                decay = 1.0 if L == 1 else max(0.0, 1.0 - float(t_i) / float(L - 1))
                m_inw[:, t_i, :] = inward_0 * decay
            macros.append(m_inw)
            exec_lens.append(shift_blind_or_L)
            kinds.append("feasible_inward")

        # Anchor 5: small_probe (exec_len = 1)
        if K > len(macros):
            m_probe = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            probe_sgn = (torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0).to(dev)
            m_probe[:, 0, :] = (a_orig + 0.12 * probe_sgn).clamp(-1.0, 1.0) * auth_f
            macros.append(m_probe)
            exec_lens.append(ones_b)
            kinds.append("small_probe")

        # Anchor 6: elite_reuse (or prior_shift_0p30 on first fork)
        if K > len(macros):
            if elite_macro_prev is not None and elite_macro_prev.shape == (b, L, m):
                m_elite = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                if use_ps or L == 1:
                    m_elite[:, 0, :] = elite_macro_prev.to(device=dev, dtype=torch.float32)[:, 0, :] * auth_f
                else:
                    m_elite[:, :-1, :] = elite_macro_prev.to(device=dev, dtype=torch.float32)[:, 1:, :] * auth_f[:, None, :]
                macros.append(m_elite)
                exec_lens.append(shift_L_b if use_ps else shift_blind_or_L)
                kinds.append("elite_reuse")
            else:
                m_boost = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_boost[:, 0, :] = (a_orig + dir_pub * 0.30).clamp(-1.0, 1.0) * auth_f
                macros.append(m_boost)
                exec_lens.append(shift_L_b)
                kinds.append("prior_shift_0p30")

        # Anchor 7: prior_shift_0p16
        if K > len(macros):
            m_p16 = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_p16[:, 0, :] = (a_orig + dir_pub * 0.16).clamp(-1.0, 1.0) * auth_f
            macros.append(m_p16)
            exec_lens.append(shift_L_b)
            kinds.append("prior_shift_0p16")

        if dom_eff in ("lin_unwired", "lin_wired"):
            if dom_eff == "lin_wired":
                if K > len(macros):
                    m_pn12 = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                    m_pn12[:, 0, :] = (a_orig - dir_pub * 0.12).clamp(-1.0, 1.0) * auth_f
                    macros.append(m_pn12)
                    exec_lens.append(shift_L_b)
                    kinds.append("prior_shift_neg0p12")
                if K > len(macros):
                    eps_wf = torch.randn((b, m), generator=gen, device="cpu").to(dev) * fine_delta * auth_f
                    m_jf = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                    m_jf[:, 0, :] = (a_orig + eps_wf).clamp(-1.0, 1.0) * auth_f
                    macros.append(m_jf)
                    exec_lens.append(shift_blind_or_L)
                    kinds.append("joint_shift_fine")

            # Remaining 4 slots: distinct exec_len=1 blind probes on blind_b, graded joint shifts on non-blind
            # (replaced cleanly by diff_plan_mk_{s1,s2,s3,half} on valid_u & active_u in search_at_fork!)
            n_tail = K - len(macros)
            if n_tail > 0:
                bp_macro, _bp_plan, _bp_blend, bp_exec = _make_distinct_blind_probes(
                    a_orig,
                    auth_mask,
                    obs_fork,
                    n_probes=n_tail,
                    macro_len=L,
                    plan_len=L_plan,
                    search_seed=search_seed,
                    fork_tick=fork_tick,
                    device=dev,
                    use_fp64_clip=use_fp64_clip,
                )
                eps_tail = torch.randn((b, n_tail, m), generator=gen, device="cpu").to(dev)
                tail_specs = (
                    (fine_delta, "joint_shift_fine"),
                    (mid_delta, "joint_shift_small"),
                    (full_delta, "joint_shift_wide"),
                    (fine_delta, "joint_shift_fine"),
                )
                for ti_s in range(n_tail):
                    sc_t, nm_t = tail_specs[ti_s % len(tail_specs)]
                    m_t = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                    m_t[:, 0, :] = (a_orig + eps_tail[:, ti_s, :] * sc_t * auth_f).clamp(-1.0, 1.0) * auth_f
                    m_sel = torch.where(blind_b[:, None, None], bp_macro[:, ti_s], m_t)
                    ex_sel = torch.where(blind_b, bp_exec[:, ti_s], shift_L_b)
                    macros.append(m_sel)
                    exec_lens.append(ex_sel)
                    kinds.append(nm_t)
        else:
            # Non-differentiable domain (`mech`, `comp`, `mother`): K_ndiff = min(n_candidates, 16)
            p1 = max(1, L_plan // 3)
            p2 = max(p1 + 1, (2 * L_plan) // 3) if L_plan >= 3 else L_plan
            p_half = max(1, L_plan // 2)
            copy_ll = min(L, L_plan)

            # Slot 8: pulse_then_brake
            if K > len(macros):
                lp_pb = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
                lp_pb[:, :p1, :] = ((a_orig + dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                if p2 > p1:
                    lp_pb[:, p1:p2, :] = ((a_orig - 0.5 * dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                m_pb = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_pb[:, :copy_ll, :] = lp_pb[:, :copy_ll, :]
                lead_lag_plans[len(macros)] = lp_pb
                macros.append(m_pb)
                exec_lens.append(shift_blind_or_L)
                kinds.append("pulse_then_brake")

            # Slot 9: soft_push_then_hold
            if K > len(macros):
                lp_sp = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
                lp_sp[:, :p_half, :] = ((a_orig + dir_pub * mid_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                m_sp = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_sp[:, :copy_ll, :] = lp_sp[:, :copy_ll, :]
                lead_lag_plans[len(macros)] = lp_sp
                macros.append(m_sp)
                exec_lens.append(shift_blind_or_L)
                kinds.append("soft_push_then_hold")

            # Slot 10: reverse_pulse
            if K > len(macros):
                lp_rp = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
                lp_rp[:, :p1, :] = ((a_orig - dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                m_rp = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_rp[:, :copy_ll, :] = lp_rp[:, :copy_ll, :]
                lead_lag_plans[len(macros)] = lp_rp
                macros.append(m_rp)
                exec_lens.append(shift_blind_or_L)
                kinds.append("reverse_pulse")

            # Slots 11..12: urgency_coord_pos & urgency_coord_neg
            rot_offset = int((int(search_seed) + int(fork_tick) * 7 + int(cem_round) * 13) % max(1, m))
            ar_b_c = torch.arange(b, device=dev, dtype=torch.long)
            if use_urg_coord:
                mv_urg = _compute_public_mv_urgency(obs_v2_fork, prior, auth_mask, dev)  # (B, M)
                mv_star = torch.argmax(mv_urg, dim=-1)  # (B,)
                urg_star = mv_urg[ar_b_c, mv_star]
                rr_mv0 = torch.full((b,), rot_offset, device=dev, dtype=torch.long)
                mv_j_b = torch.where((~blind_b) & (urg_star > 1e-6), mv_star, rr_mv0)
            else:
                mv_j_b = torch.full((b,), rot_offset, device=dev, dtype=torch.long)
            d_mv = dir_pub[ar_b_c, mv_j_b]
            sgn_base = torch.where(d_mv.abs() > 0.5, d_mv, torch.ones((b,), device=dev))
            for u_ci, (u_sgn, u_lbl) in enumerate(((1.0, "urgency_coord_pos"), (-1.0, "urgency_coord_neg"))):
                if K > len(macros):
                    m_uc = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                    a_uc = a_orig.clone()
                    a_uc[ar_b_c, mv_j_b] = (
                        a_uc[ar_b_c, mv_j_b] + mid_delta * (u_sgn * sgn_base) * auth_f[ar_b_c, mv_j_b]
                    ).clamp(-1.0, 1.0)
                    m_uc[:, 0, :] = a_uc * auth_f
                    macros.append(m_uc)
                    exec_lens.append(shift_blind_or_L if (u_ci == 0) else shift_L_b)
                    kinds.append(u_lbl)

            # Slots 13..15: joint_shift_fine, joint_shift_small, joint_shift_wide
            n_rem_nd = K - len(macros)
            if n_rem_nd > 0:
                eps_nd = torch.randn((b, n_rem_nd, m), generator=gen, device="cpu").to(dev)
                nd_joint_specs = (
                    (fine_delta, "joint_shift_fine"),
                    (mid_delta, "joint_shift_small"),
                    (full_delta, "joint_shift_wide"),
                )
                for ji_nd in range(n_rem_nd):
                    sc_nd, nm_nd = nd_joint_specs[ji_nd % len(nd_joint_specs)]
                    m_nd = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                    m_nd[:, 0, :] = (a_orig + eps_nd[:, ji_nd, :] * sc_nd * auth_f).clamp(-1.0, 1.0) * auth_f
                    macros.append(m_nd)
                    exec_lens.append(shift_blind_or_L if (ji_nd == 0) else shift_L_b)
                    kinds.append(nm_nd)

        cand_macro = torch.stack(macros, dim=1)  # (B, K, L, M)
        cand_exec_len = torch.stack(exec_lens, dim=1)  # (B, K)
        cand_macro[:, :, 0, :] = _clip_candidates_at_t0(
            obs_fork, cand_macro[:, :, 0, :], device=dev, use_fp64=use_fp64_clip
        )
        cand_macro[:, 0, 0, :] = a_orig
        cand_macro = (cand_macro.clamp(-1.0, 1.0) * auth_f[:, None, None, :]).contiguous()
        kinds_tup = tuple(kinds)
        if not return_plans:
            return cand_macro, cand_exec_len, kinds_tup
        cand_plan, cand_blend = _build_plans_from_macros(
            cand_macro,
            a_orig=a_orig,
            plan_len=L_plan,
            persistent_shift=use_ps,
            rho=float(getattr(cfg, "shift_decay_rho", 0.85)),
            cand_kinds=kinds_tup,
            lead_lag_plans=lead_lag_plans,
            full_horizon_hold=use_fhh,
        )
        return cand_macro, cand_exec_len, kinds_tup, cand_plan, cand_blend

    # c = 0: "original" — exact unmodified frozen student rollout (exec_len = 1)
    m_orig = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
    m_orig[:, 0, :] = a_orig
    macros.append(m_orig)
    exec_lens.append(ones_b)
    kinds.append("original")

    # c = 1: "hold_full" (when full_horizon_hold=True: zero move for full h_roll_eff on non-blind
    # units, strictly exec_len = 1 on blind POMDP units; tests "is it worth intervening at all?")
    # or legacy "hold" (zero move for L / shift_len ticks).
    m_hold = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
    macros.append(m_hold)
    exec_lens.append(hold_exec_b if use_fhh else blind_or_L)
    kinds.append("hold_full" if use_fhh else "hold")

    if K > len(macros):
        # c = 2: "decel" — 0.5*a_0 at offset 0, 0.25*a_0 at offset 1, 0.0 afterward
        m_decel = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
        m_decel[:, 0, :] = 0.5 * a_orig
        if L >= 2:
            m_decel[:, 1, :] = 0.25 * a_orig
        macros.append(m_decel)
        exec_lens.append(blind_or_L)
        kinds.append("decel")

    if K > len(macros):
        # c = 3: "feasible_inward" — strictly from public (mv_pos, mv_lo, mv_hi) at t_f
        z = _public_mv_rail_fraction(obs_fork, dev)
        inward_0 = torch.where(
            z < 0.05,
            torch.full_like(a_orig, delta),
            torch.where(z > 0.95, torch.full_like(a_orig, -delta), -0.5 * a_orig),
        ) * auth_f
        m_inw = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
        for t in range(L):
            decay = 1.0 if L == 1 else max(0.0, 1.0 - float(t) / float(L - 1))
            m_inw[:, t, :] = inward_0 * decay
        macros.append(m_inw)
        exec_lens.append(blind_or_L)
        kinds.append("feasible_inward")

    dir_pub = _public_direction_hint(obs_v2_fork, prior, a_orig, auth_f, gen, dev)
    half_L = max(1, (L + 1) // 2)

    # In persistent_shift mode, construct closed-loop calibrated shift proposals (graded prior shifts,
    # structured lead-lag brake plans for non-differentiable mech/comp/mother plants, clean single-MV
    # coordinate shifts with zero noise on other MVs, plus coordinated joint shifts).
    if use_ps:
        shift_L_b = torch.full((b,), shift_L, device=dev, dtype=torch.long)
        shift_blind_or_L = torch.where(blind_b, ones_b, shift_L_b)
        # Re-anchor exec_lens for hold/decel/inward to shift_len (still 1 under blind POMDP ambiguity);
        # preserve Full-Horizon Hold STRICTLY on Candidate 1 ("hold") when full_horizon_hold=True!
        for idx_r in range(1, len(exec_lens)):
            exec_lens[idx_r] = hold_exec_b if (idx_r == 1 and use_fhh) else shift_blind_or_L

        # Graded public prior-aligned persistent shifts around a_orig (slots 4, 5, 6)
        # Note: dir_pub uses ONLY publicly-known signed links, so persistent shift_L_b is strictly causal!
        # When full_horizon_hold=True, include an explicit 1-step hold ("hold_1step": a_0=0, exec_len=1,
        # hand back to pi_old at tick 1) side-by-side with "hold_full" (Slot 1) at zero extra K cost:
        #   - K >= 18 (incl. flagship K=24): replaces near-duplicate `prior_shift_0p08` at Slot 10
        #   - 10 <= K < 18: placed cleanly right after Slot 8 / Slot 9
        #   - 6 <= K < 10: placed at Slot 6 (keeping Slot 7 = `small_probe` intact!)
        #   - 4 <= K < 6: placed right after `feasible_inward` / `decel`
        hold_1step_added = False
        if use_fhh and K == 4 and len(macros) == 4:
            macros[3] = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            exec_lens[3] = ones_b
            kinds[3] = "hold_1step"
            hold_1step_added = True
        elif use_fhh and K == 5 and K > len(macros):
            macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
            exec_lens.append(ones_b)
            kinds.append("hold_1step")
            hold_1step_added = True

        prior_specs = (
            ((0.06, "prior_shift_0p06"), (0.16, "prior_shift_0p16"))
            if (use_fhh and 6 <= K < 10)
            else ((0.06, "prior_shift_0p06"), (0.16, "prior_shift_0p16"), (-0.12, "prior_shift_neg0p12"))
        )
        for g_scale, g_name in prior_specs:
            if K > len(macros):
                m_g = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_g[:, 0, :] = (a_orig + dir_pub * g_scale).clamp(-1.0, 1.0) * auth_f
                macros.append(m_g)
                exec_lens.append(shift_L_b)
                kinds.append(g_name)

        if use_fhh and (not hold_1step_added) and (6 <= K < 10) and K > len(macros):
            macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
            exec_lens.append(ones_b)
            kinds.append("hold_1step")
            hold_1step_added = True

        # Slot 7: gentle single-tick probe for blind POMDP dual-control discovery (exec_len=1!)
        if K > len(macros):
            m_probe = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            probe_sgn = (torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0).to(dev)
            m_probe[:, 0, :] = (a_orig + 0.12 * probe_sgn).clamp(-1.0, 1.0) * auth_f
            macros.append(m_probe)
            exec_lens.append(ones_b)
            kinds.append("small_probe")

        # Slot 8: elite reuse (when supplied) or stronger prior-aligned rescue shift
        if K > len(macros):
            if elite_macro_prev is not None and elite_macro_prev.shape == (b, L, m):
                m_elite = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_elite[:, 0, :] = elite_macro_prev.to(device=dev, dtype=torch.float32)[:, 0, :] * auth_f
                macros.append(m_elite)
                exec_lens.append(shift_L_b)
                kinds.append("elite_reuse")
            else:
                m_boost = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_boost[:, 0, :] = (a_orig + dir_pub * 0.30).clamp(-1.0, 1.0) * auth_f
                macros.append(m_boost)
                exec_lens.append(shift_L_b)
                kinds.append("prior_shift_0p30")

        # Surgical fine-scale prior-aligned shifts when K >= 16 (leaves slots 0..8 anchors intact!)
        fine_delta = max(0.03, 0.25 * delta)
        mid_delta = max(0.06, 0.50 * delta)
        full_delta = max(0.12, delta)
        if K >= 16 and K > len(macros):
            fine_prior_neg = min(0.08, fine_delta)
            m_fneg = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_fneg[:, 0, :] = (a_orig - dir_pub * fine_prior_neg).clamp(-1.0, 1.0) * auth_f
            macros.append(m_fneg)
            exec_lens.append(shift_blind_or_L)
            kinds.append("prior_shift_fine_neg")
        if use_fhh and (not hold_1step_added) and K > len(macros):
            # Slot 10 on K >= 18 (replacing near-duplicate prior_shift_0p08) or Slot 9/10 on 10 <= K < 18
            macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
            exec_lens.append(ones_b)
            kinds.append("hold_1step")
            hold_1step_added = True
        elif K >= 18 and K > len(macros):
            m_fpos = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_fpos[:, 0, :] = (a_orig + dir_pub * 0.08).clamp(-1.0, 1.0) * auth_f
            macros.append(m_fpos)
            exec_lens.append(shift_blind_or_L)
            kinds.append("prior_shift_0p08")

        # Structured lead-lag brake candidates for non-differentiable mech/comp/mother & general plants
        # (leaves >= 4 coord + >= 2 joint slots intact; on K=24 leaves 6 coord + 4 tail joint slots!)
        if K >= 20 and (K - len(macros)) >= 9:
            p1 = max(1, L_plan // 3)
            p2 = max(p1 + 1, (2 * L_plan) // 3) if L_plan >= 3 else L_plan
            p_half = max(1, L_plan // 2)
            copy_ll = min(L, L_plan)

            # 1. pulse_then_brake: push +full_delta on [0, p1), counter-brake -0.5*full_delta on [p1, p2), hold 0
            lp_pb = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
            lp_pb[:, :p1, :] = ((a_orig + dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
            if p2 > p1:
                lp_pb[:, p1:p2, :] = ((a_orig - 0.5 * dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
            m_pb = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_pb[:, :copy_ll, :] = lp_pb[:, :copy_ll, :]
            lead_lag_plans[len(macros)] = lp_pb
            macros.append(m_pb)
            exec_lens.append(shift_blind_or_L)
            kinds.append("pulse_then_brake")

            # 2. soft_push_then_hold: push +mid_delta on [0, p_half), then hold 0 on [p_half, L_plan)
            lp_sp = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
            lp_sp[:, :p_half, :] = ((a_orig + dir_pub * mid_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
            m_sp = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_sp[:, :copy_ll, :] = lp_sp[:, :copy_ll, :]
            lead_lag_plans[len(macros)] = lp_sp
            macros.append(m_sp)
            exec_lens.append(shift_blind_or_L)
            kinds.append("soft_push_then_hold")

            # 3. reverse_pulse: brake/reverse -full_delta on [0, p1), then hold 0 on [p1, L_plan)
            lp_rp = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
            lp_rp[:, :p1, :] = ((a_orig - dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
            m_rp = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_rp[:, :copy_ll, :] = lp_rp[:, :copy_ll, :]
            lead_lag_plans[len(macros)] = lp_rp
            macros.append(m_rp)
            exec_lens.append(shift_blind_or_L)
            kinds.append("reverse_pulse")

        # Clean single-MV coordinate shifts (zero noise on other MVs!) + graded coordinated joint shifts
        # Cover surgical fine-scale (`0.25 * delta_scale`) alongside medium (`0.5 * delta_scale`) and full (`1.0 * delta_scale`)
        n_rem = K - len(macros)
        n_joint_reserve = min(5, max(2, n_rem // 3)) if n_rem >= 3 else n_rem
        n_coord_slots = max(0, n_rem - n_joint_reserve)
        if n_coord_slots >= 2 and (n_coord_slots % 2 == 1) and (n_joint_reserve < n_rem):
            n_coord_slots -= 1
            n_joint_reserve += 1
        rot_offset = int((int(search_seed) + int(fork_tick) * 7 + int(cem_round) * 13) % max(1, m))
        coord_mags = (fine_delta, full_delta, fine_delta, mid_delta)
        if use_urg_coord and n_coord_slots > 0:
            mv_urg_leg = _compute_public_mv_urgency(obs_v2_fork, prior, auth_mask, dev)  # (B, M)
            urg_order_leg = torch.argsort(mv_urg_leg, dim=-1, descending=True)
            ar_b_leg = torch.arange(b, device=dev, dtype=torch.long)
        else:
            mv_urg_leg = None
            urg_order_leg = None
            ar_b_leg = None
        for ci in range(n_coord_slots):
            pair_idx = ci // 2
            mv_rr = (rot_offset + pair_idx) % max(1, m)
            step_mag = coord_mags[pair_idx % len(coord_mags)]
            is_fine_coord = step_mag <= (0.35 * delta + 1e-6)
            m_c = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            a_c = a_orig.clone()
            if mv_urg_leg is not None and urg_order_leg is not None and ar_b_leg is not None:
                mv_u = urg_order_leg[:, pair_idx % max(1, m)]
                urg_v = mv_urg_leg[ar_b_leg, mv_u]
                mv_j_b = torch.where(
                    (~blind_b) & (urg_v > 1e-6),
                    mv_u,
                    torch.full((b,), mv_rr, device=dev, dtype=torch.long),
                )
                d_mv_c = dir_pub[ar_b_leg, mv_j_b]
                sgn_base = torch.where(d_mv_c.abs() > 0.5, d_mv_c, torch.ones((b,), device=dev))
                step_dir = sgn_base if (ci % 2 == 0) else -sgn_base
                a_c[ar_b_leg, mv_j_b] = (
                    a_c[ar_b_leg, mv_j_b] + step_mag * step_dir * auth_f[ar_b_leg, mv_j_b]
                ).clamp(-1.0, 1.0)
            else:
                sgn_base = torch.where(dir_pub[:, mv_rr].abs() > 0.5, dir_pub[:, mv_rr], torch.ones((b,), device=dev))
                step_dir = sgn_base if (ci % 2 == 0) else -sgn_base
                a_c[:, mv_rr] = (a_c[:, mv_rr] + step_mag * step_dir * auth_f[:, mv_rr]).clamp(-1.0, 1.0)
            m_c[:, 0, :] = a_c * auth_f
            macros.append(m_c)
            exec_lens.append(shift_blind_or_L if (ci % 2 == 0) else shift_L_b)
            if is_fine_coord:
                kinds.append("coord_fine_pos" if (ci % 2 == 0) else "coord_fine_neg")
            else:
                kinds.append("coord_pos" if (ci % 2 == 0) else "coord_neg")

        # Remaining slots: coordinated multi-MV joint shifts covering surgical fine -> rescue scales
        joint_scales = (
            fine_delta,
            full_delta,
            mid_delta,
            min(0.45, 1.40 * delta),
            max(0.025, 0.15 * delta),
        )
        n_rem_j = K - len(macros)
        if n_rem_j > 0:
            eps_joint_all = torch.randn((b, n_rem_j, m), generator=gen, device="cpu").to(dev)
            for ji in range(n_rem_j):
                scale_j = joint_scales[ji % len(joint_scales)]
                eps_j = eps_joint_all[:, ji, :] * scale_j * auth_f
                m_j = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_j[:, 0, :] = (a_orig + eps_j).clamp(-1.0, 1.0) * auth_f
                macros.append(m_j)
                exec_lens.append(shift_blind_or_L if (ji == 0) else shift_L_b)
                if scale_j <= (0.35 * delta + 1e-6):
                    kinds.append("joint_shift_fine")
                elif scale_j <= (0.75 * delta + 1e-6):
                    kinds.append("joint_shift_small")
                else:
                    kinds.append("joint_shift_wide")
    else:
        hold_1step_added_np = False
        if use_fhh and K == 4 and len(macros) == 4:
            macros[3] = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            exec_lens[3] = ones_b
            kinds[3] = "hold_1step"
            hold_1step_added_np = True
        elif use_fhh and 5 <= K < 10 and K > len(macros):
            macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
            exec_lens.append(ones_b)
            kinds.append("hold_1step")
            hold_1step_added_np = True

        if K > len(macros):
            # c = 4: "pulse_then_hold_pos" — sustained +dir*delta for ceil(L/2) ticks then 0.0
            m_ppos = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_ppos[:, :half_L, :] = (dir_pub * delta)[:, None, :]
            macros.append(m_ppos)
            exec_lens.append(full_L_b)
            kinds.append("pulse_then_hold_pos")

        if K > len(macros):
            # c = 5: "pulse_then_hold_neg" — sustained -dir*delta for ceil(L/2) ticks then 0.0
            m_pneg = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            m_pneg[:, :half_L, :] = (-dir_pub * delta)[:, None, :]
            macros.append(m_pneg)
            exec_lens.append(full_L_b)
            kinds.append("pulse_then_hold_neg")

        if K > len(macros):
            # c = 6: "pulse_then_brake" — push +dir*delta for ceil(L/2) then counter-brake -0.5*dir*delta
            m_pbrk = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            if L == 1:
                m_pbrk[:, 0, :] = dir_pub * (0.75 * delta)
            else:
                m_pbrk[:, :half_L, :] = (dir_pub * delta)[:, None, :]
                m_pbrk[:, half_L:, :] = (-0.5 * dir_pub * delta)[:, None, :]
            macros.append(m_pbrk)
            exec_lens.append(full_L_b)
            kinds.append("pulse_then_brake")

        if K > len(macros):
            # c = 7: "small_probe" — gentle +-0.15*dir on tick 0 then 0.0 (exec_len = 1 for immediate reaction!)
            m_probe = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            probe_sgn = (torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0).to(dev)
            m_probe[:, 0, :] = 0.15 * probe_sgn * auth_f
            macros.append(m_probe)
            exec_lens.append(ones_b)
            kinds.append("small_probe")

        if K > len(macros):
            # c = 8: "elite_reuse" if elite_macro_prev provided, else an extra joint AR(1) candidate
            if elite_macro_prev is not None and elite_macro_prev.shape == (b, L, m):
                m_elite = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                if L > 1:
                    m_elite[:, :-1, :] = elite_macro_prev.to(device=dev, dtype=torch.float32)[:, 1:, :]
                else:
                    m_elite[:, 0, :] = elite_macro_prev.to(device=dev, dtype=torch.float32)[:, 0, :]
                macros.append(m_elite * auth_f[:, None, :])
                exec_lens.append(blind_or_L)
                kinds.append("elite_reuse")
            else:
                # Larger public-aligned corrective pulse (helps near-zero student jump toward setpoint!)
                m_boost = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
                m_boost[:, :half_L, :] = (dir_pub * min(0.85, 2.0 * delta))[:, None, :]
                macros.append(m_boost)
                exec_lens.append(full_L_b)
                kinds.append("pulse_strong")

        if use_fhh and (not hold_1step_added_np) and K > len(macros):
            macros.append(torch.zeros((b, L, m), device=dev, dtype=torch.float32))
            exec_lens.append(ones_b)
            kinds.append("hold_1step")
            hold_1step_added_np = True

        # c = 9..K-1: iCEM temporally-correlated colored-noise multi-MV joint perturbations (AR(1) rho=0.7)
        n_rem = K - len(macros)
        if n_rem > 0:
            eps_all = _ar1_colored_noise((b, n_rem, L, m), rho=0.7, generator=gen, device=dev)
            # Pre-generate sparse 1-2 MV masks on CPU for deterministic sparse candidates
            perm_scores = torch.rand((b, n_rem, m), generator=gen, device="cpu").to(dev)
            # Prefer writable MVs when picking sparse channels
            perm_scores = perm_scores * auth_f[:, None, :] + (auth_f[:, None, :] - 1.0) * 10.0

            scale_mults = (0.25, 0.60, 1.0, 1.5)
            for j in range(n_rem):
                mode = j % 4
                # Vary scale across candidates so surgical fine (`0.25 * delta`) and wider joint moves are covered
                scale_mult = scale_mults[j % len(scale_mults)]
                step_eps = eps_all[:, j] * (delta * scale_mult)
                if mode == 0:
                    # Dense correlated around a_orig
                    cand = a_orig[:, None, :] + step_eps
                    kind_j = "joint_dense_orig"
                elif mode == 1:
                    # Dense correlated around 0
                    cand = step_eps
                    kind_j = "joint_dense_zero"
                elif mode == 2:
                    # Sparse 1-2 MV around a_orig
                    k_sp = min(m, 1 if (j % 8 < 4) else 2)
                    top_idx = torch.topk(perm_scores[:, j], k=k_sp, dim=-1).indices  # (B, k_sp)
                    sp_mask = torch.zeros((b, m), device=dev, dtype=torch.float32)
                    sp_mask.scatter_(1, top_idx, 1.0)
                    cand = a_orig[:, None, :] + step_eps * sp_mask[:, None, :]
                    kind_j = "joint_sparse_orig"
                else:
                    # Sparse 1-2 MV around 0
                    k_sp = min(m, 1 if (j % 8 < 4) else 2)
                    top_idx = torch.topk(perm_scores[:, j], k=k_sp, dim=-1).indices
                    sp_mask = torch.zeros((b, m), device=dev, dtype=torch.float32)
                    sp_mask.scatter_(1, top_idx, 1.0)
                    cand = step_eps * sp_mask[:, None, :]
                    kind_j = "joint_sparse_zero"

                cand = cand.clamp(-1.0, 1.0) * auth_f[:, None, :]
                macros.append(cand)
                # Half of joint candidates branch back to frozen pi at tick 1 under blind ambiguity
                exec_lens.append(blind_or_L if (j % 2 == 0) else full_L_b)
                kinds.append(kind_j)

    cand_macro = torch.stack(macros, dim=1)  # (B, K, L, M)
    cand_exec_len = torch.stack(exec_lens, dim=1)  # (B, K)

    # Strictly clip offset=0 via public write-auth & bounds (leaving slot 0 exact a_orig)
    cand_macro[:, :, 0, :] = _clip_candidates_at_t0(
        obs_fork, cand_macro[:, :, 0, :], device=dev, use_fp64=use_fp64_clip
    )
    cand_macro[:, 0, 0, :] = a_orig
    cand_macro = (cand_macro.clamp(-1.0, 1.0) * auth_f[:, None, None, :]).contiguous()

    kinds_tup = tuple(kinds)
    if not return_plans:
        return cand_macro, cand_exec_len, kinds_tup

    cand_plan, cand_blend = _build_plans_from_macros(
        cand_macro,
        a_orig=a_orig,
        plan_len=L_plan,
        persistent_shift=use_ps,
        rho=float(getattr(cfg, "shift_decay_rho", 0.85)),
        cand_kinds=kinds_tup,
        lead_lag_plans=lead_lag_plans,
        full_horizon_hold=use_fhh,
    )
    return cand_macro, cand_exec_len, kinds_tup, cand_plan, cand_blend


@torch.no_grad()
def _rollout_candidates_single_mc(
    *,
    policy: M5Policy,
    eval_batch_bwk: ProcessBatch,
    sim_state_bw: SimState,
    obs_state: ObsV2State,
    m5_state: M5State,
    prev_req: torch.Tensor,
    prior: torch.Tensor,
    dt: torch.Tensor,
    cand_macro: torch.Tensor,
    cand_exec_len: torch.Tensor,
    n_units: int,
    n_worlds: int,
    fork_tick: int,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    value_head: Optional[Any],
    device: torch.device,
    max_parallel_envs: int,
    cand_plan: Optional[torch.Tensor] = None,
    cand_blend: Optional[torch.Tensor] = None,
    h_roll_eff: Optional[int] = None,
    gamma_eff: Optional[float] = None,
    offset0_cache: Optional[tuple[Mapping[str, Any], torch.Tensor, ObsV2State, M5State]] = None,
    h_roll_u: Optional[Sequence[int]] = None,
    h_no_prune_u: Optional[Sequence[int]] = None,
    gamma_u: Optional[Sequence[float]] = None,
    belief_weights: Optional[torch.Tensor] = None,
    pinned_surv_k_idx: Optional[torch.Tensor] = None,
    enable_tier2_narrowing: bool = False,
    enable_dead_early_exit: bool = False,
    has_tail_hold: bool = False,
) -> dict[str, Any]:
    """Vectorized Hflash rollout of `B * W * K` branches with optional fast/slow split, Tier 2 post-`H_no_prune` narrowing, and dead-branch early exit."""
    b = int(n_units)
    w = int(n_worlds)
    k_cnt = int(cand_macro.shape[1])
    L = int(cand_macro.shape[2])
    m = int(cand_macro.shape[3])
    n_tot = b * w * k_cnt
    h_roll = max(1, int(cfg.horizon_ticks) if h_roll_eff is None else int(h_roll_eff))
    gamma = float(cfg.gamma) if gamma_eff is None else float(gamma_eff)
    sim_dev = eval_batch_bwk.device
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(cfg.use_bf16 and device.type == "cuda")
    use_bootstrap = (value_head is not None) and (float(cfg.bootstrap_weight) > 0.0)
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    lazy_hr = bool(getattr(cfg, "lazy_hist_ring", False))
    tail_ref_mult = max(1, int(getattr(cfg, "search_tail_refresh_mult", 1)))
    ref_cad = max(1, int(policy.cfg.refresh))
    use_fhh = bool(getattr(cfg, "full_horizon_hold", False)) or bool(has_tail_hold)

    # Expand per-branch static tensors into flat (B * W * K) layout: i = ((b * W) + w) * K + k
    idx_bw_to_bwk = torch.arange(b * w, device=sim_dev, dtype=torch.long).repeat_interleave(k_cnt)
    idx_b_to_bwk_dev = torch.arange(b, device=device, dtype=torch.long).repeat_interleave(w * k_cnt)

    # Unified multi-knot (cand_plan, cand_blend) execution tensors `(B*W*K, L_plan, M)` & `(B*W*K, L_plan)`
    use_unified_plan = (cand_plan is not None) and (cand_blend is not None)
    if use_unified_plan:
        assert cand_plan is not None and cand_blend is not None
        L_plan = int(cand_plan.shape[2])
        plan_flat: Optional[torch.Tensor] = (
            cand_plan[:, None, :, :, :].expand(b, w, k_cnt, L_plan, m).reshape(n_tot, L_plan, m).contiguous()
        )
        blend_flat: Optional[torch.Tensor] = (
            cand_blend[:, None, :, :].expand(b, w, k_cnt, L_plan).reshape(n_tot, L_plan).contiguous()
        )
        macro_flat: Optional[torch.Tensor] = None
        t0_flat: Optional[torch.Tensor] = None
        k_idx_flat: Optional[torch.Tensor] = None
        use_pshift = False
        rho_shift = float(getattr(cfg, "shift_decay_rho", 0.85))
        shift_len_cfg = L_plan
    else:
        L_plan = max(L, int(getattr(cfg, "shift_len", 12))) if bool(getattr(cfg, "persistent_shift", True)) else L
        plan_flat = None
        blend_flat = None
        macro_flat = cand_macro[:, None, :, :, :].expand(b, w, k_cnt, L, m).reshape(n_tot, L, m).contiguous()
        use_pshift = bool(getattr(cfg, "persistent_shift", True))
        rho_shift = float(getattr(cfg, "shift_decay_rho", 0.85))
        shift_len_cfg = max(1, int(getattr(cfg, "shift_len", 12)))
        if use_pshift:
            t0_flat = cand_macro[:, :, 0, :][:, None, :, :].expand(b, w, k_cnt, m).reshape(n_tot, m).contiguous()
            k_idx_flat = torch.arange(k_cnt, device=device, dtype=torch.long).repeat(b * w)
        else:
            t0_flat = None
            k_idx_flat = None

    exec_len_flat = cand_exec_len[:, None, :].expand(b, w, k_cnt).reshape(n_tot).contiguous()

    rollout_cost_all = torch.empty((n_tot,), device=device, dtype=torch.float64)
    tail_val_all = torch.empty((n_tot,), device=device, dtype=torch.float64)
    tail_raw_all = torch.empty((n_tot,), device=device, dtype=torch.float64)
    survived_all = torch.empty((n_tot,), device=device, dtype=torch.bool)
    first_fail_all = torch.empty((n_tot,), device=device, dtype=torch.bool)
    surv_ticks_all = torch.empty((n_tot,), device=device, dtype=torch.long)
    valid_cand_all = torch.ones((b, k_cnt), device=device, dtype=torch.bool)
    k_surv_cap = min(5, k_cnt)
    surv_k_out = torch.arange(k_surv_cap, device=device, dtype=torch.long)[None, :].expand(b, k_surv_cap).clone()

    use_alloc_path = (
        (h_roll_u is not None)
        or bool(enable_tier2_narrowing)
        or bool(enable_dead_early_exit)
    )
    dead_early_exit_ticks = 0
    n_narrowed_units = 0
    n_split_buckets = 1

    if not use_alloc_path:
        chunk_sz = max(1, int(max_parallel_envs))
        for start in range(0, n_tot, chunk_sz):
            end = min(n_tot, start + chunk_sz)
            c_n = end - start
            c_idx_sim = torch.arange(start, end, device=sim_dev, dtype=torch.long)

            batch_c = eval_batch_bwk if (start == 0 and end == n_tot) else eval_batch_bwk.select_units(c_idx_sim)
            bw_idx_sim = idx_bw_to_bwk[start:end]
            sim_st = sim_state_bw.select_units(bw_idx_sim)
            b_idx_dev = idx_b_to_bwk_dev[start:end]
            if offset0_cache is None:
                obs_st: Optional[ObsV2State] = _select_obs_v2_state(obs_state, b_idx_dev)
                m5_st: Optional[M5State] = _select_m5_state(m5_state, b_idx_dev)
            else:
                obs_st = None
                m5_st = None
            prev_req_c = prev_req[b_idx_dev].detach().clone()
            prior_c = prior[b_idx_dev].detach().clone()
            dt_c = dt[b_idx_dev].detach().clone()
            exec_c = exec_len_flat[start:end]
            plan_c = None if plan_flat is None else plan_flat[start:end]
            blend_c = None if blend_flat is None else blend_flat[start:end]
            macro_c = None if macro_flat is None else macro_flat[start:end]
            t0_c = None if t0_flat is None else t0_flat[start:end]
            k_idx_c = None if k_idx_flat is None else k_idx_flat[start:end]
            if use_pshift and t0_c is not None and k_idx_c is not None:
                k_is_0_c = (k_idx_c == 0)[:, None]
                k_is_1_c = (k_idx_c == 1)[:, None]
                k_is_2_c = (k_idx_c == 2)[:, None]
                zero_act_c = torch.zeros_like(t0_c)
            else:
                k_is_0_c = None
                k_is_1_c = None
                k_is_2_c = None
                zero_act_c = None

            stopped_sim = (sim_st.fail | sim_st.tripped).to(device=sim_dev, dtype=torch.bool)
            first_fail = sim_st.fail.to(device=device, dtype=torch.bool)
            first_trip = (sim_st.tripped & (~sim_st.fail)).to(device=device, dtype=torch.bool)
            surv_ticks = torch.zeros((c_n,), device=device, dtype=torch.long)
            rc = torch.zeros((c_n,), device=device, dtype=torch.float64)
            zero_f64 = torch.zeros((c_n,), device=device, dtype=torch.float64)
            zero_f32 = torch.zeros((c_n,), device=device, dtype=torch.float32)
            zero_act_u: Optional[torch.Tensor] = (
                torch.zeros((c_n, m), device=device, dtype=torch.float32) if use_fhh else None
            )

            disc = 1.0
            guard_mode: Any = cfg.guard_mode
            cost_field = str(cfg.cost_field)

            for offset in range(h_roll):
                k_sim = int(fork_tick) + offset
                if offset == 0 and offset0_cache is not None:
                    obs_0_bw, mu_0_bw, obs_st_0_bw, m5_0_bw = offset0_cache
                    bw_idx_dev = bw_idx_sim.to(device=device, dtype=torch.long)
                    obs_t: Mapping[str, Any] = _select_obs_dict(obs_0_bw, bw_idx_sim)
                    obs_st = _select_obs_v2_state(obs_st_0_bw, bw_idx_dev)
                    m5_st = _select_m5_state(m5_0_bw, bw_idx_dev, keep_edge_proj=True)
                    mu_f = mu_0_bw[bw_idx_dev]
                else:
                    assert obs_st is not None and m5_st is not None
                    obs_t = hflash_observe(batch_c, sim_st, k_sim, units="normalized", unpaired=unpaired_obs)
                    obs_v2_t, obs_st = build_obs_v2_from_public_obs(
                        obs_t,
                        mv_req=prev_req_c,
                        state=obs_st,
                        units="normalized",
                        device=device,
                    )
                    skip_tail_ref = (
                        tail_ref_mult > 1
                        and h_roll >= 80
                        and offset >= L_plan
                        and ref_cad > 1
                        and m5_st.has_ctx
                        and (m5_st.tick % ref_cad) == 0
                        and (m5_st.tick % (ref_cad * tail_ref_mult)) != 0
                    )
                    orig_tick = m5_st.tick
                    if skip_tail_ref:
                        m5_st.tick = orig_tick + 1
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu_t, _ls_t, m5_st = policy.step_act(
                            obs_v2_t,
                            prior_c,
                            dt_c,
                            m5_st,
                            lazy_hist_ring=lazy_hr,
                        )
                    if skip_tail_ref:
                        m5_st.tick = orig_tick + 1
                    mu_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

                if use_unified_plan and plan_c is not None and blend_c is not None:
                    if offset < L_plan:
                        use_p = offset < exec_c
                        w_b = torch.where(use_p, blend_c[:, offset], zero_f32)
                        p_t = plan_c[:, offset, :]
                        blended = ((1.0 - w_b[:, None]) * mu_f + w_b[:, None] * p_t).clamp(-1.0, 1.0)
                        action_raw = torch.where(
                            w_b[:, None] <= 0.0,
                            mu_f,
                            torch.where(w_b[:, None] >= 1.0, p_t, blended),
                        )
                    elif use_fhh and zero_act_u is not None:
                        use_tail_hold = offset < exec_c
                        action_raw = torch.where(use_tail_hold[:, None], zero_act_u, mu_f)
                    else:
                        action_raw = mu_f
                elif use_pshift and t0_c is not None and k_idx_c is not None and macro_c is not None:
                    if offset == 0:
                        use_macro = offset < exec_c
                        action_raw = torch.where(use_macro[:, None], macro_c[:, 0, :], mu_f)
                    elif offset < shift_len_cfg:
                        use_shift = offset < exec_c
                        w_dec = rho_shift ** offset
                        blended = ((1.0 - w_dec) * mu_f + w_dec * t0_c).clamp(-1.0, 1.0)
                        shifted = torch.where(
                            k_is_0_c,  # type: ignore[arg-type]
                            mu_f,
                            torch.where(
                                k_is_1_c,  # type: ignore[arg-type]
                                zero_act_c,  # type: ignore[arg-type]
                                torch.where(
                                    k_is_2_c,  # type: ignore[arg-type]
                                    0.5 * mu_f,
                                    blended,
                                ),
                            ),
                        )
                        action_raw = torch.where(use_shift[:, None], shifted, mu_f)
                    elif use_fhh and k_is_1_c is not None and zero_act_c is not None:
                        use_tail_hold = k_is_1_c & (offset < exec_c)[:, None]
                        action_raw = torch.where(use_tail_hold, zero_act_c, mu_f)
                    else:
                        action_raw = mu_f
                elif macro_c is not None and offset < L:
                    use_macro = offset < exec_c
                    action_raw = torch.where(use_macro[:, None], macro_c[:, offset, :], mu_f)
                elif use_fhh and zero_act_u is not None:
                    use_tail_hold = offset < exec_c
                    action_raw = torch.where(use_tail_hold[:, None], zero_act_u, mu_f)
                else:
                    action_raw = mu_f

                alive_pre = (~stopped_sim).to(device=device, dtype=torch.bool)
                _auth_t, clipped_t = compute_public_write_auth_and_clip(
                    obs_t, action_raw, device=device, unbatched=False, use_fp64=use_fp64_clip
                )
                exec_act_t = clipped_t * alive_pre[:, None].float()

                sim_st, out = hflash_step(
                    batch_c,
                    sim_st,
                    exec_act_t.to(device=sim_dev, dtype=batch_c.dtype),
                    k_sim,
                    guard_mode=guard_mode,
                    calm=calm,
                    unpermute=True,
                )

                raw_metric = out.loss if cost_field == "loss" else out.cost
                non_finite = ~torch.isfinite(raw_metric)
                fail_k = (out.fail | non_finite).to(device=device, dtype=torch.bool)
                trip_k = (out.trip & (~(out.fail | non_finite))).to(device=device, dtype=torch.bool)
                ev_k = fail_k | trip_k

                had_ev = first_trip | first_fail
                newly_active = ~had_ev
                first_fail = first_fail | (newly_active & fail_k)
                first_trip = first_trip | (newly_active & trip_k)

                live_step = newly_active & (~ev_k)
                surv_ticks = surv_ticks + live_step.to(dtype=torch.long)

                step_cost = (
                    raw_metric.to(device=device, dtype=torch.float64)
                    .nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0)
                    .clamp(0.0, float(L_FAIL))
                )
                rc = rc + torch.where(live_step, disc * step_cost, zero_f64)
                disc *= gamma

                prev_req_c = exec_act_t
                stopped_sim = stopped_sim | ev_k.to(device=sim_dev)

            survived_c = ~(first_trip | first_fail)
            if use_bootstrap:
                assert obs_st is not None and m5_st is not None
                obs_end = hflash_observe(batch_c, sim_st, int(fork_tick) + h_roll, units="normalized", unpaired=unpaired_obs)
                obs_v2_end, _ = build_obs_v2_from_public_obs(
                    obs_end,
                    mv_req=prev_req_c,
                    state=obs_st,
                    units="normalized",
                    device=device,
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    v_logits = value_head.forward_from_state(policy, m5_st, obs_v2_end)
                    v_pred = value_head.predict_value(v_logits)
                v_raw = (
                    v_pred.reshape(c_n)
                    .to(device=device, dtype=torch.float64)
                    .nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                    .clamp_min(0.0)
                )
                v_raw = torch.where(survived_c, v_raw, zero_f64)
                v_tail = float(cfg.bootstrap_weight) * (gamma ** h_roll) * v_raw
            else:
                v_raw = zero_f64
                v_tail = zero_f64

            rollout_cost_all[start:end] = rc
            tail_val_all[start:end] = v_tail
            tail_raw_all[start:end] = v_raw
            survived_all[start:end] = survived_c
            first_fail_all[start:end] = first_fail
            surv_ticks_all[start:end] = surv_ticks

        return {
            "rollout_cost": rollout_cost_all.view(b, w, k_cnt),
            "tail_val": tail_val_all.view(b, w, k_cnt),
            "tail_raw": tail_raw_all.view(b, w, k_cnt),
            "survived": survived_all.view(b, w, k_cnt),
            "first_fail": first_fail_all.view(b, w, k_cnt),
            "survival_ticks": surv_ticks_all.view(b, w, k_cnt),
            "valid_cand_mask": valid_cand_all,
            "surv_k_idx": surv_k_out,
            "dead_early_exit_ticks": 0,
            "n_narrowed_units": 0,
            "n_split_buckets": 1,
        }

    # ------------------------------------------------------------------
    # V4.3 Physics-Safe Adaptive Allocation Rollout Path:
    #   - Per-unit Fast/Slow Split (`h_roll_u.max() >= 1.5 * h_roll_u.median()`)
    #   - Tier 2 Post-`H_no_prune` Tail Narrowing (ONLY when H_roll >= 88 & H_roll - H_cp >= 24)
    #   - Bit-Exact Dead-Branch Early Exit (`stopped_sim.all()`)
    # ------------------------------------------------------------------
    h_roll_list = [h_roll] * b if h_roll_u is None else [max(1, int(x)) for x in h_roll_u]
    gamma_list = [gamma] * b if gamma_u is None else [float(x) for x in gamma_u]
    h_np_list = [h_roll_list[u] for u in range(b)] if h_no_prune_u is None else [max(1, int(x)) for x in h_no_prune_u]
    h_cp_u = [max(h_np_list[u], int(0.65 * h_roll_list[u])) for u in range(b)]
    t2_ok_u = [
        bool(enable_tier2_narrowing) and (k_cnt > 5) and (h_roll_list[u] >= 88) and ((h_roll_list[u] - h_cp_u[u]) >= 24)
        for u in range(b)
    ]

    raw_buckets = _split_horizon_buckets(h_roll_list)
    final_buckets: list[list[int]] = []
    for grp in raw_buckets:
        if bool(enable_tier2_narrowing) and (k_cnt > 5):
            elig_g = [u for u in grp if t2_ok_u[u]]
            inelig_g = [u for u in grp if not t2_ok_u[u]]
            if elig_g and inelig_g:
                final_buckets.append(inelig_g)
                final_buckets.append(elig_g)
                continue
        final_buckets.append(grp)
    n_split_buckets = len(final_buckets)

    rc_3d = rollout_cost_all.view(b, w, k_cnt)
    tv_3d = tail_val_all.view(b, w, k_cnt)
    tr_3d = tail_raw_all.view(b, w, k_cnt)
    surv_3d = survived_all.view(b, w, k_cnt)
    fail_3d = first_fail_all.view(b, w, k_cnt)
    sticks_3d = surv_ticks_all.view(b, w, k_cnt)
    bw_use = (
        torch.full((b, w), 1.0 / float(max(1, w)), device=device, dtype=torch.float64)
        if belief_weights is None
        else belief_weights.to(device=device, dtype=torch.float64)
    )
    guard_mode_a: Any = cfg.guard_mode
    cost_field_a = str(cfg.cost_field)
    dead_stride = 1 if sim_dev.type == "cpu" else max(4, ref_cad)

    for grp in final_buckets:
        if not grp:
            continue
        h_sub = max(h_roll_list[u] for u in grp)
        do_tier2 = bool(enable_tier2_narrowing) and (k_cnt > 5) and all(t2_ok_u[u] for u in grp)
        h_cp_sub = max(h_cp_u[u] for u in grp) if do_tier2 else h_sub
        # Hard invariant check: NEVER prune before ANY unit's H_no_prune_u or when tail < 24 ticks!
        if do_tier2 and not (
            h_cp_sub < h_sub
            and (h_sub - h_cp_sub) >= 24
            and all(h_cp_sub >= h_np_list[u] for u in grp)
            and (w * k_cnt <= int(max_parallel_envs))
        ):
            do_tier2 = False

        chunk_units = max(1, int(max_parallel_envs) // max(1, w * k_cnt))
        for u_start in range(0, len(grp), chunk_units):
            u_chunk = grp[u_start : u_start + chunk_units]
            b_u = len(u_chunk)
            c_n = b_u * w * k_cnt
            u_chunk_dev = torch.tensor(u_chunk, device=device, dtype=torch.long)
            u_chunk_sim = torch.tensor(u_chunk, device=sim_dev, dtype=torch.long)
            is_full_identity = (b_u == b) and (u_chunk == list(range(b)))

            if is_full_identity:
                c_idx_sim = torch.arange(n_tot, device=sim_dev, dtype=torch.long)
                c_idx_dev = torch.arange(n_tot, device=device, dtype=torch.long)
                batch_c = eval_batch_bwk
            else:
                c_idx_sim = (
                    (u_chunk_sim[:, None] * (w * k_cnt))
                    + torch.arange(w * k_cnt, device=sim_dev, dtype=torch.long)[None, :]
                ).reshape(-1)
                c_idx_dev = c_idx_sim.to(device=device, dtype=torch.long)
                batch_c = eval_batch_bwk.select_units(c_idx_sim)

            bw_idx_sim = idx_bw_to_bwk[c_idx_sim]
            sim_st = sim_state_bw.select_units(bw_idx_sim)
            b_idx_dev = idx_b_to_bwk_dev[c_idx_dev]
            if offset0_cache is None:
                obs_st = _select_obs_v2_state(obs_state, b_idx_dev)
                m5_st = _select_m5_state(m5_state, b_idx_dev)
            else:
                obs_st = None
                m5_st = None
            prev_req_c = prev_req[b_idx_dev].detach().clone()
            prior_c = prior[b_idx_dev].detach().clone()
            dt_c = dt[b_idx_dev].detach().clone()
            exec_c = exec_len_flat[c_idx_dev]
            plan_c = None if plan_flat is None else plan_flat[c_idx_dev]
            blend_c = None if blend_flat is None else blend_flat[c_idx_dev]
            macro_c = None if macro_flat is None else macro_flat[c_idx_dev]
            t0_c = None if t0_flat is None else t0_flat[c_idx_dev]
            k_idx_c = None if k_idx_flat is None else k_idx_flat[c_idx_dev]
            if use_pshift and t0_c is not None and k_idx_c is not None:
                k_is_0_c = (k_idx_c == 0)[:, None]
                k_is_1_c = (k_idx_c == 1)[:, None]
                k_is_2_c = (k_idx_c == 2)[:, None]
                zero_act_c = torch.zeros_like(t0_c)
            else:
                k_is_0_c = None
                k_is_1_c = None
                k_is_2_c = None
                zero_act_c = None

            h_u_chunk_t = torch.tensor([h_roll_list[u] for u in u_chunk], device=device, dtype=torch.long)
            g_u_chunk_t = torch.tensor([gamma_list[u] for u in u_chunk], device=device, dtype=torch.float64)
            h_branch = h_u_chunk_t.repeat_interleave(w * k_cnt)  # (c_n,) long
            gamma_c = g_u_chunk_t.repeat_interleave(w * k_cnt)   # (c_n,) float64
            uniform_h = bool(min(h_roll_list[u] for u in u_chunk) == h_sub)

            stopped_sim = (sim_st.fail | sim_st.tripped).to(device=sim_dev, dtype=torch.bool)
            first_fail = sim_st.fail.to(device=device, dtype=torch.bool)
            first_trip = (sim_st.tripped & (~sim_st.fail)).to(device=device, dtype=torch.bool)
            surv_ticks = torch.zeros((c_n,), device=device, dtype=torch.long)
            rc = torch.zeros((c_n,), device=device, dtype=torch.float64)
            disc_c = torch.ones((c_n,), device=device, dtype=torch.float64)
            zero_f64 = torch.zeros((c_n,), device=device, dtype=torch.float64)
            zero_f32 = torch.zeros((c_n,), device=device, dtype=torch.float32)
            zero_act_u = torch.zeros((c_n, m), device=device, dtype=torch.float32) if use_fhh else None

            boot_v_raw = torch.zeros((c_n,), device=device, dtype=torch.float64) if (use_bootstrap and not uniform_h) else None
            boot_v_tail = torch.zeros((c_n,), device=device, dtype=torch.float64) if (use_bootstrap and not uniform_h) else None

            narrowed = False
            surv_k_chunk: Optional[torch.Tensor] = None
            cp_rc_saved: Optional[torch.Tensor] = None
            cp_surv_saved: Optional[torch.Tensor] = None
            cp_fail_saved: Optional[torch.Tensor] = None
            cp_sticks_saved: Optional[torch.Tensor] = None
            early_exited = False

            for offset in range(h_sub):
                # Tier 2 Post-`H_no_prune` Tail Narrowing at exact `offset == h_cp_sub`
                if do_tier2 and (not narrowed) and offset == h_cp_sub:
                    assert obs_st is not None and m5_st is not None
                    surv_cp_flat = ~(first_trip | first_fail)
                    cp_rc_saved = rc.view(b_u, w, k_cnt).clone()
                    cp_surv_saved = surv_cp_flat.view(b_u, w, k_cnt).clone()
                    cp_fail_saved = first_fail.view(b_u, w, k_cnt).clone()
                    cp_sticks_saved = surv_ticks.view(b_u, w, k_cnt).clone()

                    trip_pen_cp = (~surv_cp_flat).to(torch.float64) * (
                        float(L_FAIL) * (h_branch.to(torch.float64) - surv_ticks.to(torch.float64) + 1.0)
                    )
                    if use_bootstrap:
                        obs_cp = hflash_observe(
                            batch_c, sim_st, int(fork_tick) + offset, units="normalized", unpaired=unpaired_obs
                        )
                        obs_v2_cp, _ = build_obs_v2_from_public_obs(
                            obs_cp, mv_req=prev_req_c, state=obs_st, units="normalized", device=device
                        )
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            v_log_cp = value_head.forward_from_state(policy, m5_st, obs_v2_cp)
                            v_pr_cp = value_head.predict_value(v_log_cp)
                        v_raw_cp = (
                            v_pr_cp.reshape(c_n)
                            .to(device=device, dtype=torch.float64)
                            .nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                            .clamp_min(0.0)
                        )
                        boot_cp = torch.where(
                            surv_cp_flat,
                            float(cfg.bootstrap_weight) * (gamma_c ** float(offset)) * v_raw_cp,
                            zero_f64,
                        )
                    else:
                        boot_cp = zero_f64

                    score_bwk = (rc + trip_pen_cp + boot_cp).view(b_u, w, k_cnt)
                    bw_c = bw_use[u_chunk_dev][:, :, None]  # (b_u, w, 1)
                    score_bk = (bw_c * score_bwk).sum(dim=1)  # (b_u, k_cnt)

                    if pinned_surv_k_idx is not None:
                        surv_k_chunk = pinned_surv_k_idx[u_chunk_dev].to(device=device, dtype=torch.long)
                    else:
                        k_rest = min(3, k_cnt - 2)
                        top3_idx = torch.topk(score_bk[:, 2:], k=k_rest, dim=1, largest=False).indices + 2
                        slots_01 = torch.tensor([[0, 1]], device=device, dtype=torch.long).expand(b_u, 2)
                        surv_k_chunk = torch.cat((slots_01, top3_idx), dim=1)  # (b_u, k_surv)

                    k_surv = int(surv_k_chunk.shape[1])
                    u_base = (torch.arange(b_u, device=device, dtype=torch.long) * (w * k_cnt))[:, None, None]
                    w_base = (torch.arange(w, device=device, dtype=torch.long) * k_cnt)[None, :, None]
                    keep_flat_dev = (u_base + w_base + surv_k_chunk[:, None, :]).reshape(-1)
                    keep_flat_sim = keep_flat_dev.to(device=sim_dev, dtype=torch.long)

                    batch_c = batch_c.select_units(keep_flat_sim)
                    sim_st = sim_st.select_units(keep_flat_sim)
                    obs_st = _select_obs_v2_state(obs_st, keep_flat_dev)
                    m5_st = _select_m5_state(m5_st, keep_flat_dev, keep_edge_proj=True)
                    prev_req_c = prev_req_c[keep_flat_dev]
                    prior_c = prior_c[keep_flat_dev]
                    dt_c = dt_c[keep_flat_dev]
                    exec_c = exec_c[keep_flat_dev]
                    if plan_c is not None:
                        plan_c = plan_c[keep_flat_dev]
                    if blend_c is not None:
                        blend_c = blend_c[keep_flat_dev]
                    if macro_c is not None:
                        macro_c = macro_c[keep_flat_dev]
                    if t0_c is not None:
                        t0_c = t0_c[keep_flat_dev]
                    if k_idx_c is not None:
                        k_idx_c = k_idx_c[keep_flat_dev]
                    if k_is_0_c is not None:
                        k_is_0_c = k_is_0_c[keep_flat_dev]
                    if k_is_1_c is not None:
                        k_is_1_c = k_is_1_c[keep_flat_dev]
                    if k_is_2_c is not None:
                        k_is_2_c = k_is_2_c[keep_flat_dev]
                    if zero_act_c is not None:
                        zero_act_c = zero_act_c[keep_flat_dev]
                    if zero_act_u is not None:
                        zero_act_u = zero_act_u[keep_flat_dev]
                    stopped_sim = stopped_sim[keep_flat_sim]
                    first_fail = first_fail[keep_flat_dev]
                    first_trip = first_trip[keep_flat_dev]
                    surv_ticks = surv_ticks[keep_flat_dev]
                    rc = rc[keep_flat_dev]
                    disc_c = disc_c[keep_flat_dev]
                    h_branch = h_branch[keep_flat_dev]
                    gamma_c = gamma_c[keep_flat_dev]
                    zero_f64 = zero_f64[keep_flat_dev]
                    zero_f32 = zero_f32[keep_flat_dev]
                    if boot_v_raw is not None:
                        boot_v_raw = boot_v_raw[keep_flat_dev]
                    if boot_v_tail is not None:
                        boot_v_tail = boot_v_tail[keep_flat_dev]

                    c_n = int(keep_flat_dev.numel())
                    narrowed = True
                    n_narrowed_units += b_u

                k_sim = int(fork_tick) + offset
                if offset == 0 and offset0_cache is not None:
                    obs_0_bw, mu_0_bw, obs_st_0_bw, m5_0_bw = offset0_cache
                    bw_idx_dev = bw_idx_sim.to(device=device, dtype=torch.long)
                    obs_t = _select_obs_dict(obs_0_bw, bw_idx_sim)
                    obs_st = _select_obs_v2_state(obs_st_0_bw, bw_idx_dev)
                    m5_st = _select_m5_state(m5_0_bw, bw_idx_dev, keep_edge_proj=True)
                    mu_f = mu_0_bw[bw_idx_dev]
                else:
                    assert obs_st is not None and m5_st is not None
                    obs_t = hflash_observe(batch_c, sim_st, k_sim, units="normalized", unpaired=unpaired_obs)
                    obs_v2_t, obs_st = build_obs_v2_from_public_obs(
                        obs_t,
                        mv_req=prev_req_c,
                        state=obs_st,
                        units="normalized",
                        device=device,
                    )
                    skip_tail_ref = (
                        tail_ref_mult > 1
                        and h_sub >= 80
                        and offset >= L_plan
                        and ref_cad > 1
                        and m5_st.has_ctx
                        and (m5_st.tick % ref_cad) == 0
                        and (m5_st.tick % (ref_cad * tail_ref_mult)) != 0
                    )
                    orig_tick = m5_st.tick
                    if skip_tail_ref:
                        m5_st.tick = orig_tick + 1
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu_t, _ls_t, m5_st = policy.step_act(
                            obs_v2_t,
                            prior_c,
                            dt_c,
                            m5_st,
                            lazy_hist_ring=lazy_hr,
                        )
                    if skip_tail_ref:
                        m5_st.tick = orig_tick + 1
                    mu_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

                if use_unified_plan and plan_c is not None and blend_c is not None:
                    if offset < L_plan:
                        use_p = offset < exec_c
                        w_b = torch.where(use_p, blend_c[:, offset], zero_f32)
                        p_t = plan_c[:, offset, :]
                        blended = ((1.0 - w_b[:, None]) * mu_f + w_b[:, None] * p_t).clamp(-1.0, 1.0)
                        action_raw = torch.where(
                            w_b[:, None] <= 0.0,
                            mu_f,
                            torch.where(w_b[:, None] >= 1.0, p_t, blended),
                        )
                    elif use_fhh and zero_act_u is not None:
                        use_tail_hold = offset < exec_c
                        action_raw = torch.where(use_tail_hold[:, None], zero_act_u, mu_f)
                    else:
                        action_raw = mu_f
                elif use_pshift and t0_c is not None and k_idx_c is not None and macro_c is not None:
                    if offset == 0:
                        use_macro = offset < exec_c
                        action_raw = torch.where(use_macro[:, None], macro_c[:, 0, :], mu_f)
                    elif offset < shift_len_cfg:
                        use_shift = offset < exec_c
                        w_dec = rho_shift ** offset
                        blended = ((1.0 - w_dec) * mu_f + w_dec * t0_c).clamp(-1.0, 1.0)
                        shifted = torch.where(
                            k_is_0_c,  # type: ignore[arg-type]
                            mu_f,
                            torch.where(
                                k_is_1_c,  # type: ignore[arg-type]
                                zero_act_c,  # type: ignore[arg-type]
                                torch.where(
                                    k_is_2_c,  # type: ignore[arg-type]
                                    0.5 * mu_f,
                                    blended,
                                ),
                            ),
                        )
                        action_raw = torch.where(use_shift[:, None], shifted, mu_f)
                    elif use_fhh and k_is_1_c is not None and zero_act_c is not None:
                        use_tail_hold = k_is_1_c & (offset < exec_c)[:, None]
                        action_raw = torch.where(use_tail_hold, zero_act_c, mu_f)
                    else:
                        action_raw = mu_f
                elif macro_c is not None and offset < L:
                    use_macro = offset < exec_c
                    action_raw = torch.where(use_macro[:, None], macro_c[:, offset, :], mu_f)
                elif use_fhh and zero_act_u is not None:
                    use_tail_hold = offset < exec_c
                    action_raw = torch.where(use_tail_hold[:, None], zero_act_u, mu_f)
                else:
                    action_raw = mu_f

                alive_pre = (~stopped_sim).to(device=device, dtype=torch.bool)
                _auth_t, clipped_t = compute_public_write_auth_and_clip(
                    obs_t, action_raw, device=device, unbatched=False, use_fp64=use_fp64_clip
                )
                exec_act_t = clipped_t * alive_pre[:, None].float()

                sim_st, out = hflash_step(
                    batch_c,
                    sim_st,
                    exec_act_t.to(device=sim_dev, dtype=batch_c.dtype),
                    k_sim,
                    guard_mode=guard_mode_a,
                    calm=calm,
                    unpermute=True,
                )

                raw_metric = out.loss if cost_field_a == "loss" else out.cost
                non_finite = ~torch.isfinite(raw_metric)
                fail_k = (out.fail | non_finite).to(device=device, dtype=torch.bool)
                trip_k = (out.trip & (~(out.fail | non_finite))).to(device=device, dtype=torch.bool)
                ev_k = fail_k | trip_k

                if uniform_h:
                    had_ev = first_trip | first_fail
                    newly_active = ~had_ev
                    first_fail = first_fail | (newly_active & fail_k)
                    first_trip = first_trip | (newly_active & trip_k)
                    live_step = newly_active & (~ev_k)
                else:
                    in_h = offset < h_branch
                    had_ev = first_trip | first_fail
                    newly_active = in_h & (~had_ev)
                    first_fail = first_fail | (newly_active & fail_k)
                    first_trip = first_trip | (newly_active & trip_k)
                    live_step = newly_active & (~ev_k)

                surv_ticks = surv_ticks + live_step.to(dtype=torch.long)

                step_cost = (
                    raw_metric.to(device=device, dtype=torch.float64)
                    .nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0)
                    .clamp(0.0, float(L_FAIL))
                )
                rc = rc + torch.where(live_step, disc_c * step_cost, zero_f64)
                disc_c = disc_c * gamma_c
                prev_req_c = exec_act_t

                # Capture per-branch tail value on exact finishing tick when sub-batch has mixed horizons
                if use_bootstrap and (not uniform_h) and boot_v_raw is not None and boot_v_tail is not None:
                    fin_mask = (offset + 1) == h_branch
                    if bool(fin_mask.any().item()):
                        assert obs_st is not None and m5_st is not None
                        surv_now = ~(first_trip | first_fail)
                        obs_fin = hflash_observe(
                            batch_c, sim_st, int(fork_tick) + offset + 1, units="normalized", unpaired=unpaired_obs
                        )
                        obs_v2_fin, _ = build_obs_v2_from_public_obs(
                            obs_fin, mv_req=prev_req_c, state=obs_st, units="normalized", device=device
                        )
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            v_log_f = value_head.forward_from_state(policy, m5_st, obs_v2_fin)
                            v_pr_f = value_head.predict_value(v_log_f)
                        v_r_f = (
                            v_pr_f.reshape(c_n)
                            .to(device=device, dtype=torch.float64)
                            .nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                            .clamp_min(0.0)
                        )
                        v_r_f = torch.where(surv_now, v_r_f, zero_f64)
                        v_t_f = float(cfg.bootstrap_weight) * (gamma_c ** float(offset + 1)) * v_r_f
                        boot_v_raw = torch.where(fin_mask, v_r_f, boot_v_raw)
                        boot_v_tail = torch.where(fin_mask, v_t_f, boot_v_tail)

                if uniform_h:
                    stopped_sim = stopped_sim | ev_k.to(device=sim_dev)
                else:
                    done_next = (offset + 1) >= h_branch
                    stopped_sim = stopped_sim | ev_k.to(device=sim_dev) | done_next.to(device=sim_dev)

                # Bit-exact dead-branch early exit
                if enable_dead_early_exit and ((offset + 1) % dead_stride == 0):
                    if bool(stopped_sim.all().item()):
                        dead_early_exit_ticks += h_sub - 1 - offset
                        early_exited = True
                        break

            survived_c = ~(first_trip | first_fail)
            if use_bootstrap:
                if not uniform_h and boot_v_raw is not None and boot_v_tail is not None:
                    v_raw = boot_v_raw
                    v_tail = boot_v_tail
                elif early_exited:
                    # Bit-exact: all branches already failed/tripped -> survived_c is all False -> v_raw == v_tail == 0
                    v_raw = zero_f64
                    v_tail = zero_f64
                else:
                    assert obs_st is not None and m5_st is not None
                    obs_end = hflash_observe(
                        batch_c, sim_st, int(fork_tick) + h_sub, units="normalized", unpaired=unpaired_obs
                    )
                    obs_v2_end, _ = build_obs_v2_from_public_obs(
                        obs_end,
                        mv_req=prev_req_c,
                        state=obs_st,
                        units="normalized",
                        device=device,
                    )
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        v_logits = value_head.forward_from_state(policy, m5_st, obs_v2_end)
                        v_pred = value_head.predict_value(v_logits)
                    v_raw = (
                        v_pred.reshape(c_n)
                        .to(device=device, dtype=torch.float64)
                        .nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                        .clamp_min(0.0)
                    )
                    v_raw = torch.where(survived_c, v_raw, zero_f64)
                    v_tail = float(cfg.bootstrap_weight) * (gamma_c ** float(h_sub)) * v_raw
            else:
                v_raw = zero_f64
                v_tail = zero_f64

            if narrowed and surv_k_chunk is not None and cp_rc_saved is not None and cp_surv_saved is not None and cp_fail_saved is not None and cp_sticks_saved is not None:
                k_surv = int(surv_k_chunk.shape[1])
                sc_idx = surv_k_chunk[:, None, :].expand(b_u, w, k_surv)
                rc_u_out = cp_rc_saved.clone()
                tv_u_out = torch.zeros((b_u, w, k_cnt), device=device, dtype=torch.float64)
                tr_u_out = torch.zeros((b_u, w, k_cnt), device=device, dtype=torch.float64)
                surv_u_out = cp_surv_saved.clone()
                fail_u_out = cp_fail_saved.clone()
                sticks_u_out = cp_sticks_saved.clone()

                rc_u_out.scatter_(2, sc_idx, rc.view(b_u, w, k_surv))
                tv_u_out.scatter_(2, sc_idx, v_tail.view(b_u, w, k_surv))
                tr_u_out.scatter_(2, sc_idx, v_raw.view(b_u, w, k_surv))
                surv_u_out.scatter_(2, sc_idx, survived_c.view(b_u, w, k_surv))
                fail_u_out.scatter_(2, sc_idx, first_fail.view(b_u, w, k_surv))
                sticks_u_out.scatter_(2, sc_idx, surv_ticks.view(b_u, w, k_surv))

                rc_3d[u_chunk_dev] = rc_u_out
                tv_3d[u_chunk_dev] = tv_u_out
                tr_3d[u_chunk_dev] = tr_u_out
                surv_3d[u_chunk_dev] = surv_u_out
                fail_3d[u_chunk_dev] = fail_u_out
                sticks_3d[u_chunk_dev] = sticks_u_out
                valid_cand_all[u_chunk_dev] = False
                valid_cand_all[u_chunk_dev[:, None], surv_k_chunk] = True
                surv_k_out[u_chunk_dev, :k_surv] = surv_k_chunk
            else:
                rc_3d[u_chunk_dev] = rc.view(b_u, w, k_cnt)
                tv_3d[u_chunk_dev] = v_tail.view(b_u, w, k_cnt)
                tr_3d[u_chunk_dev] = v_raw.view(b_u, w, k_cnt)
                surv_3d[u_chunk_dev] = survived_c.view(b_u, w, k_cnt)
                fail_3d[u_chunk_dev] = first_fail.view(b_u, w, k_cnt)
                sticks_3d[u_chunk_dev] = surv_ticks.view(b_u, w, k_cnt)

    return {
        "rollout_cost": rc_3d,
        "tail_val": tv_3d,
        "tail_raw": tr_3d,
        "survived": surv_3d,
        "first_fail": fail_3d,
        "survival_ticks": sticks_3d,
        "valid_cand_mask": valid_cand_all,
        "surv_k_idx": surv_k_out,
        "dead_early_exit_ticks": dead_early_exit_ticks,
        "n_narrowed_units": n_narrowed_units,
        "n_split_buckets": n_split_buckets,
    }


def _assign_subset_crn_seeds(
    batch_sub: ProcessBatch,
    unit_seeds: torch.Tensor,
    unit_indices: Sequence[int],
    group_size: int,
) -> ProcessBatch:
    """Assign exact per-unit CRN seeds for a subset of units (100% bit-exact parity with full batch)."""
    idx_sim = torch.tensor(list(unit_indices), device=batch_sub.device, dtype=torch.long)
    sel_seeds = unit_seeds.to(device=batch_sub.device)[idx_sim]
    rep = sel_seeds if group_size == 1 else sel_seeds.repeat_interleave(int(group_size))
    batch_sub.seed = rep.clone()
    batch_sub._rng_row_key = compute_row_key(batch_sub.seed, batch_sub.n, batch_sub.device)
    return batch_sub


@torch.no_grad()
def _evaluate_candidates_over_mc(
    *,
    policy: M5Policy,
    sister_batch_bw: ProcessBatch,
    sister_state_bw: SimState,
    obs_state: ObsV2State,
    m5_state: M5State,
    prev_req: torch.Tensor,
    prior: torch.Tensor,
    dt: torch.Tensor,
    cand_macro: torch.Tensor,
    cand_exec_len: torch.Tensor,
    belief_weights: torch.Tensor,
    n_units: int,
    n_worlds: int,
    fork_tick: int,
    search_seed: int,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    value_head: Optional[Any],
    device: torch.device,
    max_parallel_envs: int,
    cand_plan: Optional[torch.Tensor] = None,
    cand_blend: Optional[torch.Tensor] = None,
    h_roll_eff: Optional[int] = None,
    gamma_eff: Optional[float] = None,
    offset0_cache: Optional[tuple[Mapping[str, Any], torch.Tensor, ObsV2State, M5State]] = None,
    h_roll_u: Optional[Sequence[int]] = None,
    h_no_prune_u: Optional[Sequence[int]] = None,
    gamma_u: Optional[Sequence[float]] = None,
    enable_tier2_narrowing: bool = False,
    enable_dead_early_exit: bool = False,
    has_tail_hold: bool = False,
    calm_unit_indices: Optional[Sequence[int]] = None,
    calm_cand_slots: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Evaluate `cand_macro (B, K, L, M)` across `n_mc_noise` disturbance draws & aggregate over belief worlds."""
    b = int(n_units)
    w = int(n_worlds)
    k_cnt = int(cand_macro.shape[1])
    h_roll = max(1, int(cfg.horizon_ticks) if h_roll_eff is None else int(h_roll_eff))
    n_mc = max(1, int(cfg.n_mc_noise)) if cfg.resample_future_disturbances else 1
    sim_dev = sister_batch_bw.device
    h_roll_b_64 = (
        torch.full((b, 1, 1), float(h_roll), device=device, dtype=torch.float64)
        if h_roll_u is None
        else torch.tensor([float(x) for x in h_roll_u], device=device, dtype=torch.float64)[:, None, None]
    )

    use_mixed_calm = (
        calm_unit_indices is not None
        and calm_cand_slots is not None
        and 0 < len(calm_unit_indices) < b
        and 0 < len(calm_cand_slots) < k_cnt
    )

    rc_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    tv_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    tr_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    q_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    surv_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    sticks_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    valid_cand_mask = torch.ones((b, k_cnt), device=device, dtype=torch.bool)
    dead_exit_tot = 0
    narrowed_tot = 0
    split_buckets_max = 1

    if use_mixed_calm:
        assert calm_unit_indices is not None and calm_cand_slots is not None
        calm_u_list = [int(u) for u in calm_unit_indices]
        calm_set = set(calm_u_list)
        act_u_list = [u for u in range(b) if u not in calm_set]
        slots_list = [int(s) for s in calm_cand_slots]
        k_calm = len(slots_list)

        calm_u_dev = torch.tensor(calm_u_list, device=device, dtype=torch.long)
        act_u_dev = torch.tensor(act_u_list, device=device, dtype=torch.long)
        slots_dev = torch.tensor(slots_list, device=device, dtype=torch.long)

        def _bw_idx(u_list: list[int]) -> torch.Tensor:
            u_t = torch.tensor(u_list, device=sim_dev, dtype=torch.long)
            return (u_t[:, None] * w + torch.arange(w, device=sim_dev, dtype=torch.long)[None, :]).reshape(-1)

        bw_calm_sim = _bw_idx(calm_u_list)
        bw_act_sim = _bw_idx(act_u_list)
        eval_calm_bwk = sister_batch_bw.select_units(bw_calm_sim.repeat_interleave(k_calm))
        eval_act_bwk = sister_batch_bw.select_units(bw_act_sim.repeat_interleave(k_cnt))
        st_calm_bw = sister_state_bw.select_units(bw_calm_sim)
        st_act_bw = sister_state_bw.select_units(bw_act_sim)

        def _slice_o0(bw_sub_sim: torch.Tensor) -> Optional[tuple[Mapping[str, Any], torch.Tensor, ObsV2State, M5State]]:
            if offset0_cache is None:
                return None
            o0, m0, os0, ms0 = offset0_cache
            bw_sub_dev = bw_sub_sim.to(device=device, dtype=torch.long)
            return (
                _select_obs_dict(o0, bw_sub_sim),
                m0[bw_sub_dev],
                _select_obs_v2_state(os0, bw_sub_dev),
                _select_m5_state(ms0, bw_sub_dev, keep_edge_proj=True),
            )

        o0_calm = _slice_o0(bw_calm_sim)
        o0_act = _slice_o0(bw_act_sim)

        obs_st_calm = _select_obs_v2_state(obs_state, calm_u_dev)
        m5_st_calm = _select_m5_state(m5_state, calm_u_dev)
        obs_st_act = _select_obs_v2_state(obs_state, act_u_dev)
        m5_st_act = _select_m5_state(m5_state, act_u_dev)

        h_calm_u = [h_roll_u[u] for u in calm_u_list] if h_roll_u is not None else None
        g_calm_u = [gamma_u[u] for u in calm_u_list] if gamma_u is not None else None
        h_act_u = [h_roll_u[u] for u in act_u_list] if h_roll_u is not None else None
        h_np_act_u = [h_no_prune_u[u] for u in act_u_list] if h_no_prune_u is not None else None
        g_act_u = [gamma_u[u] for u in act_u_list] if gamma_u is not None else None
        pinned_act: Optional[torch.Tensor] = None

        valid_cand_mask[calm_u_dev] = False
        valid_cand_mask[calm_u_dev[:, None], slots_dev[None, :]] = True

        for mc_i in range(n_mc):
            if cfg.resample_future_disturbances:
                mc_seed = (int(search_seed) + mc_i * 0x9E3779B1) & 0x7FFFFFFFFFFFFFFF
                u_seeds = _search_unit_seeds(mc_seed, b, sim_dev)
                _assign_subset_crn_seeds(eval_calm_bwk, u_seeds, calm_u_list, w * k_calm)
                _assign_subset_crn_seeds(eval_act_bwk, u_seeds, act_u_list, w * k_cnt)

            res_c = _rollout_candidates_single_mc(
                policy=policy,
                eval_batch_bwk=eval_calm_bwk,
                sim_state_bw=st_calm_bw,
                obs_state=obs_st_calm,
                m5_state=m5_st_calm,
                prev_req=prev_req[calm_u_dev],
                prior=prior[calm_u_dev],
                dt=dt[calm_u_dev],
                cand_macro=cand_macro[calm_u_dev][:, slots_dev],
                cand_exec_len=cand_exec_len[calm_u_dev][:, slots_dev],
                n_units=len(calm_u_list),
                n_worlds=w,
                fork_tick=fork_tick,
                cfg=cfg,
                unpaired_obs=unpaired_obs,
                calm=calm,
                value_head=value_head,
                device=device,
                max_parallel_envs=max_parallel_envs,
                cand_plan=None if cand_plan is None else cand_plan[calm_u_dev][:, slots_dev],
                cand_blend=None if cand_blend is None else cand_blend[calm_u_dev][:, slots_dev],
                h_roll_eff=h_roll,
                gamma_eff=gamma_eff,
                offset0_cache=o0_calm,
                h_roll_u=h_calm_u,
                gamma_u=g_calm_u,
                belief_weights=belief_weights[calm_u_dev],
                enable_tier2_narrowing=False,
                enable_dead_early_exit=enable_dead_early_exit,
                has_tail_hold=True,
            )
            res_a = _rollout_candidates_single_mc(
                policy=policy,
                eval_batch_bwk=eval_act_bwk,
                sim_state_bw=st_act_bw,
                obs_state=obs_st_act,
                m5_state=m5_st_act,
                prev_req=prev_req[act_u_dev],
                prior=prior[act_u_dev],
                dt=dt[act_u_dev],
                cand_macro=cand_macro[act_u_dev],
                cand_exec_len=cand_exec_len[act_u_dev],
                n_units=len(act_u_list),
                n_worlds=w,
                fork_tick=fork_tick,
                cfg=cfg,
                unpaired_obs=unpaired_obs,
                calm=calm,
                value_head=value_head,
                device=device,
                max_parallel_envs=max_parallel_envs,
                cand_plan=None if cand_plan is None else cand_plan[act_u_dev],
                cand_blend=None if cand_blend is None else cand_blend[act_u_dev],
                h_roll_eff=h_roll,
                gamma_eff=gamma_eff,
                offset0_cache=o0_act,
                h_roll_u=h_act_u,
                h_no_prune_u=h_np_act_u,
                gamma_u=g_act_u,
                belief_weights=belief_weights[act_u_dev],
                pinned_surv_k_idx=pinned_act,
                enable_tier2_narrowing=enable_tier2_narrowing,
                enable_dead_early_exit=enable_dead_early_exit,
                has_tail_hold=has_tail_hold,
            )
            if mc_i == 0:
                valid_cand_mask[act_u_dev] = res_a["valid_cand_mask"]
                if int(res_a.get("n_narrowed_units", 0)) > 0:
                    pinned_act = res_a["surv_k_idx"]
                narrowed_tot = int(res_a.get("n_narrowed_units", 0))
            dead_exit_tot += int(res_c.get("dead_early_exit_ticks", 0)) + int(res_a.get("dead_early_exit_ticks", 0))
            split_buckets_max = max(split_buckets_max, int(res_c.get("n_split_buckets", 1)) + int(res_a.get("n_split_buckets", 1)))

            # Assemble combined (B, W, K) step metrics
            rc_mc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
            tv_mc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
            tr_mc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
            surv_mc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
            sticks_mc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)

            sc_c = slots_dev[None, None, :].expand(len(calm_u_list), w, k_calm)
            rc_c_full = torch.zeros((len(calm_u_list), w, k_cnt), device=device, dtype=torch.float64)
            tv_c_full = torch.zeros((len(calm_u_list), w, k_cnt), device=device, dtype=torch.float64)
            tr_c_full = torch.zeros((len(calm_u_list), w, k_cnt), device=device, dtype=torch.float64)
            surv_c_full = torch.zeros((len(calm_u_list), w, k_cnt), device=device, dtype=torch.float64)
            sticks_c_full = torch.zeros((len(calm_u_list), w, k_cnt), device=device, dtype=torch.float64)
            rc_c_full.scatter_(2, sc_c, res_c["rollout_cost"])
            tv_c_full.scatter_(2, sc_c, res_c["tail_val"])
            tr_c_full.scatter_(2, sc_c, res_c["tail_raw"])
            surv_c_full.scatter_(2, sc_c, res_c["survived"].to(torch.float64))
            sticks_c_full.scatter_(2, sc_c, res_c["survival_ticks"].to(torch.float64))

            rc_mc[calm_u_dev] = rc_c_full
            tv_mc[calm_u_dev] = tv_c_full
            tr_mc[calm_u_dev] = tr_c_full
            surv_mc[calm_u_dev] = surv_c_full
            sticks_mc[calm_u_dev] = sticks_c_full

            rc_mc[act_u_dev] = res_a["rollout_cost"]
            tv_mc[act_u_dev] = res_a["tail_val"]
            tr_mc[act_u_dev] = res_a["tail_raw"]
            surv_mc[act_u_dev] = res_a["survived"].to(torch.float64)
            sticks_mc[act_u_dev] = res_a["survival_ticks"].to(torch.float64)

            trip_pen = (1.0 - surv_mc) * (float(L_FAIL) * (h_roll_b_64 - sticks_mc + 1.0))
            q_mc = rc_mc + tv_mc + trip_pen

            rc_acc = rc_acc + rc_mc
            tv_acc = tv_acc + tv_mc
            tr_acc = tr_acc + tr_mc
            q_acc = q_acc + q_mc
            surv_acc = surv_acc + surv_mc
            sticks_acc = sticks_acc + sticks_mc
    else:
        idx_bwk = torch.arange(b * w, device=sim_dev, dtype=torch.long).repeat_interleave(k_cnt)
        eval_batch_bwk = sister_batch_bw.select_units(idx_bwk)
        pinned_surv: Optional[torch.Tensor] = None

        for mc_i in range(n_mc):
            if cfg.resample_future_disturbances:
                mc_seed = (int(search_seed) + mc_i * 0x9E3779B1) & 0x7FFFFFFFFFFFFFFF
                assign_crn_search_seeds(eval_batch_bwk, n_units=b, group_size=w * k_cnt, search_seed=mc_seed)
            res = _rollout_candidates_single_mc(
                policy=policy,
                eval_batch_bwk=eval_batch_bwk,
                sim_state_bw=sister_state_bw,
                obs_state=obs_state,
                m5_state=m5_state,
                prev_req=prev_req,
                prior=prior,
                dt=dt,
                cand_macro=cand_macro,
                cand_exec_len=cand_exec_len,
                n_units=b,
                n_worlds=w,
                fork_tick=fork_tick,
                cfg=cfg,
                unpaired_obs=unpaired_obs,
                calm=calm,
                value_head=value_head,
                device=device,
                max_parallel_envs=max_parallel_envs,
                cand_plan=cand_plan,
                cand_blend=cand_blend,
                h_roll_eff=h_roll,
                gamma_eff=gamma_eff,
                offset0_cache=offset0_cache,
                h_roll_u=h_roll_u,
                h_no_prune_u=h_no_prune_u,
                gamma_u=gamma_u,
                belief_weights=belief_weights,
                pinned_surv_k_idx=pinned_surv,
                enable_tier2_narrowing=enable_tier2_narrowing,
                enable_dead_early_exit=enable_dead_early_exit,
                has_tail_hold=has_tail_hold,
            )
            if mc_i == 0:
                valid_cand_mask = res["valid_cand_mask"]
                if int(res.get("n_narrowed_units", 0)) > 0:
                    pinned_surv = res["surv_k_idx"]
                narrowed_tot = int(res.get("n_narrowed_units", 0))
            dead_exit_tot += int(res.get("dead_early_exit_ticks", 0))
            split_buckets_max = max(split_buckets_max, int(res.get("n_split_buckets", 1)))

            surv_f = res["survived"].to(torch.float64)
            sticks_f = res["survival_ticks"].to(torch.float64)
            # Strict trip/fail penalty: surviving strictly beats tripping & later trip strictly beats earlier trip
            trip_pen = (1.0 - surv_f) * (float(L_FAIL) * (h_roll_b_64 - sticks_f + 1.0))
            q_mc = res["rollout_cost"] + res["tail_val"] + trip_pen

            rc_acc = rc_acc + res["rollout_cost"]
            tv_acc = tv_acc + res["tail_val"]
            tr_acc = tr_acc + res["tail_raw"]
            q_acc = q_acc + q_mc
            surv_acc = surv_acc + surv_f
            sticks_acc = sticks_acc + sticks_f

    inv_mc = 1.0 / float(n_mc)
    rc_bwk = rc_acc * inv_mc
    tv_bwk = tv_acc * inv_mc
    tr_bwk = tr_acc * inv_mc
    q_bwk = q_acc * inv_mc
    surv_bwk = surv_acc * inv_mc
    sticks_bwk = sticks_acc * inv_mc

    bw = belief_weights.to(device=device, dtype=torch.float64)[:, :, None]  # (B, W, 1)
    cand_rollout_cost = (bw * rc_bwk).sum(dim=1)  # (B, K)
    cand_tail_value = (bw * tv_bwk).sum(dim=1)    # (B, K)
    cand_tail_raw = (bw * tr_bwk).sum(dim=1)      # (B, K)
    cand_q = (bw * q_bwk).sum(dim=1)              # (B, K)
    surv_prob = (bw * surv_bwk).sum(dim=1)        # (B, K)
    cand_survived = (surv_prob >= (1.0 - 0.05)) & valid_cand_mask  # (B, K) bool: unsafe if >=5% belief mass trips!
    cand_survival_ticks = (bw * sticks_bwk).sum(dim=1).round().to(torch.long)

    return {
        "cand_rollout_cost": cand_rollout_cost,
        "cand_tail_value": cand_tail_value,
        "cand_tail_raw": cand_tail_raw,
        "cand_q": cand_q,
        "surv_prob": surv_prob,
        "cand_survived": cand_survived,
        "cand_survival_ticks": cand_survival_ticks,
        "valid_cand_mask": valid_cand_mask,
        "dead_early_exit_ticks": dead_exit_tot,
        "n_narrowed_units": narrowed_tot,
        "n_split_buckets": split_buckets_max,
    }


def _lexicographic_order(
    cand_q: torch.Tensor,
    cand_survived: torch.Tensor,
    surv_prob: torch.Tensor,
    cand_survival_ticks: torch.Tensor,
    valid_cand_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return per-unit lexicographic sort indices `(B, K)`: survived > higher surv_prob > longer ticks > lower Q."""
    b, k = cand_q.shape
    dev = cand_q.device
    # Construct strict monotone scalar rank key (breaking exact ties toward k = 0)
    q_finite = torch.nan_to_num(cand_q, nan=1e18, posinf=1e18, neginf=-1e18)
    q_max = q_finite.amax(dim=1, keepdim=True).clamp_min(1.0)
    q_min = q_finite.amin(dim=1, keepdim=True)
    q_span = (q_max - q_min).clamp_min(1.0)
    q_norm = (q_finite - q_min) / q_span  # in [0, 1]

    # Small tie-breaker favoring k = 0 when tied identically
    idx_tie = torch.arange(k, device=dev, dtype=torch.float64)[None, :] * 1e-9
    # Primary: ~cand_survived (0 for survived, 1 for tripped)
    # Secondary (among non-survived): -round(surv_prob * 1000) / 1000, then -survival_ticks
    # Tertiary: q_norm
    ticks_max = cand_survival_ticks.amax(dim=1, keepdim=True).to(torch.float64).clamp_min(1.0)
    surv_tier = (~cand_survived).to(torch.float64) * 1e6
    prob_pen = (1.0 - surv_prob.clamp(0.0, 1.0)) * 1e4
    ticks_pen = (ticks_max - cand_survival_ticks.to(torch.float64)) / ticks_max * 1e2
    # For survived candidates, ignore tiny surv_prob differences (<0.05) and rank strictly by cand_q!
    non_surv_key = surv_tier + prob_pen + ticks_pen
    key = torch.where(cand_survived, q_norm + idx_tie, non_surv_key + q_norm + idx_tie)
    if valid_cand_mask is not None:
        key = torch.where(valid_cand_mask, key, key + 1e9)
    return torch.argsort(key, dim=1)


def _compute_weights_and_confidence(
    cand_q_64: torch.Tensor,
    cand_surv: torch.Tensor,
    best_surv_tier_mask: torch.Tensor,
    order_final: torch.Tensor,
    best_idx: torch.Tensor,
    orig_q_64: torch.Tensor,
    best_q_64: torch.Tensor,
    tie_thresh: torch.Tensor,
    genuine_improve: torch.Tensor,
    *,
    beta: float,
    top_k_cap: int,
    orig_scale_floor: float = 0.05,
    calm_hold_zero_mixture: bool = False,
    calm_hold_q_thresh: float = 1.0,
    valid_cand_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fully vectorized scale-invariant `cand_weights (B, K)` and `sample_confidence (B,)` (zero CPU-GPU syncs).

    Uses `max(|orig_q|, orig_scale_floor)` (default `0.05`) instead of `1.0` so delicate low-cost
    plants (e.g., `0.13 -> 0.01`, `-92%`) and calm-Hold confirmations (`0.02 -> 0.25`) receive the
    same relative distillation confidence as high-cost linear plants (`1000 -> 80`, `-92%`), while
    preserving exact `sample_confidence == 0.0` on pure noise ties.
    """
    b, K = cand_q_64.shape
    dev = cand_q_64.device
    scale_floor = max(1e-6, float(orig_scale_floor))
    orig_surv = cand_surv[:, 0]
    orig_in_best_tier = best_surv_tier_mask[:, 0]

    # --- Branch A: genuine_improve == True ---
    elig_orig_tier = best_surv_tier_mask & (cand_q_64 <= orig_q_64[:, None] + 1e-12)
    elig = torch.where(orig_in_best_tier[:, None], elig_orig_tier, best_surv_tier_mask)
    if valid_cand_mask is not None:
        elig = elig & valid_cand_mask

    scale_orig = orig_q_64.abs().clamp_min(scale_floor)
    scale_best = best_q_64.abs().clamp_min(scale_floor)
    scale = torch.where(orig_in_best_tier, scale_orig, scale_best)
    ref_q = torch.where(orig_in_best_tier, orig_q_64, best_q_64)
    adv = torch.nan_to_num((ref_q[:, None] - cand_q_64) / scale[:, None], nan=0.0, posinf=0.0, neginf=0.0)

    rel_improv = (orig_q_64 - best_q_64) / scale_orig
    conf_improve = torch.where(
        orig_in_best_tier,
        rel_improv.clamp(min=0.05, max=1.0),
        torch.ones((b,), device=dev, dtype=torch.float64),
    )

    # Sharpen to top-K strictly improving candidates in lexicographic order (fully vectorized)
    cap = max(1, int(top_k_cap))
    elig_ord = torch.gather(elig, 1, order_final)
    elig_rank_ord = elig_ord.to(torch.long).cumsum(dim=1)
    kept_ord = elig_ord & (elig_rank_ord <= cap)
    elig_capped = torch.zeros_like(elig)
    elig_capped.scatter_(1, order_final, kept_ord)

    best_onehot_bool = F.one_hot(best_idx, num_classes=K).to(dtype=torch.bool)
    has_any_elig = elig_capped.any(dim=1, keepdim=True)
    elig_final = torch.where(has_any_elig, elig_capped, best_onehot_bool)

    neg_inf = torch.full_like(adv, -float("inf"))
    logits = torch.where(elig_final, float(beta) * adv, neg_inf)
    w_improve = F.softmax(logits, dim=-1)
    w_improve = torch.where(elig_final, w_improve, torch.zeros_like(w_improve))
    w_improve = w_improve / w_improve.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # V4.2 Calm-Hold Mixture Concentration: when Full-H Hold (k=1) wins cleanly on a calm plant
    # (`best_q <= calm_hold_q_thresh`) OR dominates the runner-up by a large margin (`>= max(thresh, 0.5*|best_q|)`),
    # concentrate mixture weight 100% onto Candidate 1 (`a = 0`) so noisy/counter-shove top-2/3
    # candidates cannot leak weight onto a zero-error calm plant!
    if calm_hold_zero_mixture and K >= 2:
        ar_b_w = torch.arange(b, device=dev, dtype=torch.long)
        best_surv_w = cand_surv[ar_b_w, best_idx]
        second_idx_w = order_final[:, 1]
        second_q_w = torch.nan_to_num(
            cand_q_64[ar_b_w, second_idx_w], nan=1e18, posinf=1e18, neginf=-1e18
        )
        second_surv_w = cand_surv[ar_b_w, second_idx_w]
        is_hold_win_w = (best_idx == 1) & best_surv_w
        thresh_f = max(0.0, float(calm_hold_q_thresh))
        is_calm_hold_w = is_hold_win_w & (best_q_64 <= thresh_f)
        dom_margin_w = torch.maximum(
            torch.full_like(best_q_64, thresh_f),
            0.5 * best_q_64.abs(),
        )
        is_dom_hold_w = is_hold_win_w & ((~second_surv_w) | ((second_q_w - best_q_64) >= dom_margin_w))
        concentrate_hold = is_calm_hold_w | is_dom_hold_w
        w_improve = torch.where(
            concentrate_hold[:, None],
            best_onehot_bool.to(dtype=torch.float64),
            w_improve,
        )

    # --- Branch B: genuine_improve == False (calm confirmation anchor vs pure noise tie) ---
    w_tie = best_onehot_bool.to(dtype=torch.float64)
    if K > 1:
        other_q = cand_q_64[:, 1:]
        if valid_cand_mask is None:
            med_other = torch.median(other_q, dim=1).values
            any_other_trip = (~cand_surv[:, 1:]).any(dim=1)
        else:
            other_valid = valid_cand_mask[:, 1:]
            other_cnt = other_valid.to(torch.long).sum(dim=1)
            has_other = other_cnt > 0
            big_o = torch.full_like(other_q, float("inf"))
            other_s, _ = torch.sort(torch.where(other_valid, other_q, big_o), dim=1)
            med_idx = ((other_cnt.clamp_min(1) - 1) // 2)[:, None]
            med_other = torch.where(has_other, other_s.gather(1, med_idx).squeeze(1), orig_q_64)
            any_other_trip = ((~cand_surv[:, 1:]) & other_valid).any(dim=1)
        margin_other = med_other - orig_q_64
        med_beats_thr = margin_other > tie_thresh
        rel_margin = (margin_other / med_other.abs().clamp_min(scale_floor)).clamp_min(0.0)
        conf_calm = torch.where(
            med_beats_thr,
            rel_margin.clamp(min=0.15, max=0.50),
            torch.where(any_other_trip, torch.full_like(rel_margin, 0.15), torch.zeros_like(rel_margin)),
        )
        conf_tie = torch.where(orig_surv, conf_calm, torch.zeros_like(conf_calm))
    else:
        conf_tie = torch.zeros((b,), device=dev, dtype=torch.float64)

    cand_weights = torch.where(genuine_improve[:, None], w_improve, w_tie)
    sample_confidence = torch.where(genuine_improve, conf_improve, conf_tie)
    return cand_weights, sample_confidence


@torch.no_grad()
def _replay_winner_dense_chunk(
    *,
    policy: M5Policy,
    frozen_b: ProcessBatch,
    sim_state_0: SimState,
    obs_fork: Mapping[str, Any],
    obs_st_after_0: ObsV2State,
    m5_after_0: M5State,
    mu_fork: torch.Tensor,
    prior_b: torch.Tensor,
    dt_b: torch.Tensor,
    best_plan_b: torch.Tensor,
    best_blend_b: torch.Tensor,
    best_exec_b: torch.Tensor,
    target_value_64: torch.Tensor,
    m_b: torch.Tensor,
    fork_tick: int,
    search_seed: int,
    gamma_eff: float,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    device: torch.device,
    gamma_u_64: Optional[torch.Tensor] = None,
) -> tuple[list[ObsV2Step], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """0.3%-compute Winner Mini-Replay extracting exact closed-loop dense chunk targets on world `w = 0`.

    Replays ONLY the `B` winning units (NEVER `B * W * K`) on `frozen_b` (`w = 0`, exact same
    `mc_i = 0` CRN `search_seed`) for `M_max - 1` ticks, enforcing `M_b == 1` strictly for gated
    units via `chunk_valid_mask`.
    """
    b, L_plan, m = best_plan_b.shape
    sim_dev = frozen_b.device
    m_max = max(1, int(m_b.amax().item()))
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(cfg.use_bf16 and device.type == "cuda")
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    lazy_hr = bool(getattr(cfg, "lazy_hist_ring", False))
    guard_mode: Any = cfg.guard_mode
    cost_field = str(cfg.cost_field)

    chunk_actions = torch.zeros((b, m_max, m), device=device, dtype=torch.float32)
    chunk_auth_mask = torch.zeros((b, m_max, m), device=device, dtype=torch.bool)
    chunk_value_targets = torch.zeros((b, m_max), device=device, dtype=torch.float32)
    alive_track = torch.zeros((b, m_max), device=device, dtype=torch.bool)
    chunk_obs_v2: list[ObsV2Step] = []

    zero_f32 = torch.zeros((b,), device=device, dtype=torch.float32)
    zero_f64 = torch.zeros((b,), device=device, dtype=torch.float64)

    sim_st_r = sim_state_0.clone()
    stopped_sim_r = (sim_st_r.fail | sim_st_r.tripped).to(device=sim_dev, dtype=torch.bool)
    had_ev_r = (sim_st_r.fail | sim_st_r.tripped).to(device=device, dtype=torch.bool)

    # tau = 0: reuse exact pre-computed offset=0 policy outputs & obs_fork
    use_p0 = best_exec_b > 0
    w_b0 = torch.where(use_p0, best_blend_b[:, 0], zero_f32)
    p_0 = best_plan_b[:, 0, :]
    blended_0 = ((1.0 - w_b0[:, None]) * mu_fork + w_b0[:, None] * p_0).clamp(-1.0, 1.0)
    action_raw_0 = torch.where(
        w_b0[:, None] <= 0.0,
        mu_fork,
        torch.where(w_b0[:, None] >= 1.0, p_0, blended_0),
    )
    alive_pre_0 = (~stopped_sim_r).to(device=device, dtype=torch.bool)
    auth_0, clipped_0 = compute_public_write_auth_and_clip(
        obs_fork, action_raw_0, device=device, unbatched=False, use_fp64=use_fp64_clip
    )
    exec_act_0 = clipped_0 * alive_pre_0[:, None].float()

    chunk_actions[:, 0, :] = exec_act_0
    chunk_auth_mask[:, 0, :] = auth_0
    chunk_value_targets[:, 0] = target_value_64.to(dtype=torch.float32)
    alive_track[:, 0] = True

    if m_max > 1:
        # Match mc_i = 0 seed in `_evaluate_candidates_over_mc` bit-for-bit!
        replay_batch_b = frozen_b.select_units(torch.arange(b, device=sim_dev, dtype=torch.long))
        if cfg.resample_future_disturbances:
            mc0_seed = int(search_seed) & 0x7FFFFFFFFFFFFFFF
            assign_crn_search_seeds(replay_batch_b, n_units=b, group_size=1, search_seed=mc0_seed)

        sim_st_r, out_0 = hflash_step(
            replay_batch_b,
            sim_st_r,
            exec_act_0.to(device=sim_dev, dtype=replay_batch_b.dtype),
            int(fork_tick),
            guard_mode=guard_mode,
            calm=calm,
            unpermute=True,
        )
        raw_m0 = out_0.loss if cost_field == "loss" else out_0.cost
        nf_0 = ~torch.isfinite(raw_m0)
        ev_0 = (out_0.fail | out_0.trip | nf_0).to(device=device, dtype=torch.bool)
        live_0 = (~had_ev_r) & (~ev_0)
        had_ev_r = had_ev_r | ev_0
        step_c0 = (
            raw_m0.to(device=device, dtype=torch.float64)
            .nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0)
            .clamp(0.0, float(L_FAIL))
        )
        cum_cost = torch.where(live_0, step_c0, zero_f64)
        g_step_64 = (
            torch.full((b,), float(gamma_eff), device=device, dtype=torch.float64)
            if gamma_u_64 is None
            else gamma_u_64.to(device=device, dtype=torch.float64).reshape(b)
        )
        disc_pow = g_step_64.clone()
        stopped_sim_r = stopped_sim_r | ev_0.to(device=sim_dev)
        prev_req_r = exec_act_0
        obs_st_r = obs_st_after_0.clone()
        m5_st_r = m5_after_0.detach().clone()

        for tau in range(1, m_max):
            k_sim = int(fork_tick) + tau
            obs_t = hflash_observe(replay_batch_b, sim_st_r, k_sim, units="normalized", unpaired=unpaired_obs)
            obs_v2_t, obs_st_r = build_obs_v2_from_public_obs(
                obs_t,
                mv_req=prev_req_r,
                state=obs_st_r,
                units="normalized",
                device=device,
            )
            chunk_obs_v2.append(obs_v2_t)

            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_t, _ls_t, m5_st_r = policy.step_act(
                    obs_v2_t,
                    prior_b,
                    dt_b,
                    m5_st_r,
                    lazy_hist_ring=lazy_hr,
                )
            mu_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

            if tau < L_plan:
                use_pt = tau < best_exec_b
                w_bt = torch.where(use_pt, best_blend_b[:, tau], zero_f32)
                p_t = best_plan_b[:, tau, :]
                blended_t = ((1.0 - w_bt[:, None]) * mu_f + w_bt[:, None] * p_t).clamp(-1.0, 1.0)
                action_raw_t = torch.where(
                    w_bt[:, None] <= 0.0,
                    mu_f,
                    torch.where(w_bt[:, None] >= 1.0, p_t, blended_t),
                )
            elif bool(getattr(cfg, "full_horizon_hold", False)) or bool(getattr(cfg, "adaptive_compute_alloc", False)):
                use_tail_hold_t = tau < best_exec_b
                action_raw_t = torch.where(use_tail_hold_t[:, None], torch.zeros_like(mu_f), mu_f)
            else:
                action_raw_t = mu_f

            alive_pre_t = (~stopped_sim_r).to(device=device, dtype=torch.bool)
            auth_t, clipped_t = compute_public_write_auth_and_clip(
                obs_t, action_raw_t, device=device, unbatched=False, use_fp64=use_fp64_clip
            )
            exec_act_t = clipped_t * alive_pre_t[:, None].float()

            # Exact discounted Bellman residual target: V*(tau) = (V*(0) - sum_{s=0}^{tau-1} gamma^s c_s) / gamma^tau
            v_tau = ((target_value_64 - cum_cost) / disc_pow.clamp_min(1e-12)).clamp_min(0.0)
            chunk_actions[:, tau, :] = exec_act_t
            chunk_auth_mask[:, tau, :] = auth_t
            chunk_value_targets[:, tau] = v_tau.to(dtype=torch.float32)
            alive_track[:, tau] = alive_pre_t

            if tau < m_max - 1:
                sim_st_r, out_t = hflash_step(
                    replay_batch_b,
                    sim_st_r,
                    exec_act_t.to(device=sim_dev, dtype=replay_batch_b.dtype),
                    k_sim,
                    guard_mode=guard_mode,
                    calm=calm,
                    unpermute=True,
                )
                raw_mt = out_t.loss if cost_field == "loss" else out_t.cost
                nf_t = ~torch.isfinite(raw_mt)
                ev_t = (out_t.fail | out_t.trip | nf_t).to(device=device, dtype=torch.bool)
                live_t = (~had_ev_r) & (~ev_t)
                had_ev_r = had_ev_r | ev_t
                step_ct = (
                    raw_mt.to(device=device, dtype=torch.float64)
                    .nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0)
                    .clamp(0.0, float(L_FAIL))
                )
                cum_cost = cum_cost + torch.where(live_t, disc_pow * step_ct, zero_f64)
                disc_pow = disc_pow * g_step_64
                stopped_sim_r = stopped_sim_r | ev_t.to(device=sim_dev)
                prev_req_r = exec_act_t

    tau_ar = torch.arange(m_max, device=device, dtype=torch.long)[None, :]
    chunk_valid_mask = (tau_ar < m_b[:, None]) & alive_track
    chunk_valid_mask[:, 0] = True
    return (
        chunk_obs_v2,
        chunk_actions.contiguous(),
        chunk_auth_mask.contiguous(),
        chunk_value_targets.contiguous(),
        chunk_valid_mask.contiguous(),
    )


@torch.no_grad()
def search_at_fork(
    policy: M5Policy,
    batch: ProcessBatch,
    sim_state: SimState,
    obs_state: Optional[ObsV2State] = None,
    m5_state: Optional[M5State] = None,
    prev_req: Optional[torch.Tensor] = None,
    prior: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
    *,
    fork_tick: int = 0,
    cfg: Optional[SearchConfig] = None,
    unpaired_obs: bool = False,
    search_seed: int = 0,
    calm: bool = False,
    value_head: Optional[Any] = None,
    elite_macro_prev: Optional[torch.Tensor] = None,
    prefix_exec_actions: Optional[torch.Tensor] = None,
    prefix_true_obs_y: Optional[torch.Tensor] = None,
    prefix_valid_cv: Optional[torch.Tensor] = None,
    device: Optional[Union[str, torch.device]] = None,
    max_parallel_envs: int = 4096,
) -> ForkSearchResult:
    """Run Sampled-MuZero vectorized local joint-action fork search at decision tick `fork_tick`.

    Strictly zero-future-leakage:
      - Freezes `batch` at `fork_tick` (stripping all future SP/regime/parameter/fault/cap/wiring events).
      - Uses fresh CRN `search_seed` independent of `batch.seed` when `cfg.resample_future_disturbances=True`.
      - Never mutates caller's `batch`, `sim_state`, `obs_state`, or `m5_state`.
    """
    cfg_use = SearchConfig() if cfg is None else cfg
    if cfg_use.cost_field not in ("loss", "cost"):
        raise ValueError(f"Unsupported cost_field={cfg_use.cost_field!r}; expected 'loss' or 'cost'")

    dev = torch.device(device) if device is not None else next(policy.parameters()).device
    sim_dev = batch.device
    b, ncv, nmv = batch.n, batch.ncv, batch.nmv
    k_fork = int(fork_tick)
    K = max(2, int(cfg_use.n_candidates))
    L = max(1, int(cfg_use.macro_len))
    cem_rounds = max(1, int(cfg_use.cem_rounds))
    use_ps = bool(getattr(cfg_use, "persistent_shift", True))
    use_fp64_clip = not bool(getattr(cfg_use, "fast_fp32_clip", False))
    lazy_hr = bool(getattr(cfg_use, "lazy_hist_ring", False))

    # 0. Optional strictly causal, Art. 3 blind-invariant delay/RHP adaptive horizon sizing
    use_adapt_h = bool(getattr(cfg_use, "adaptive_horizon", False))
    use_alloc = bool(getattr(cfg_use, "adaptive_compute_alloc", False))
    use_compact = bool(getattr(cfg_use, "compact_candidate_bank", False))
    horizon_profile: Optional[DelayHorizonProfile] = None
    if use_adapt_h or use_alloc:
        base_h_cfg = max(1, int(cfg_use.horizon_ticks))
        max_h_cfg = (
            max(base_h_cfg, int(getattr(cfg_use, "max_adaptive_horizon", 144)))
            if use_adapt_h
            else base_h_cfg
        )
        horizon_profile = compute_causal_delay_horizon(
            batch,
            sim_state,
            k_fork,
            base_horizon=base_h_cfg,
            max_horizon=max_h_cfg,
            base_diff_horizon=max(1, int(getattr(cfg_use, "diff_grad_horizon", 12))),
            max_diff_horizon=max(1, int(getattr(cfg_use, "max_adaptive_diff_horizon", 136))),
            base_gamma=float(cfg_use.gamma),
            refresh=max(1, int(policy.cfg.refresh)),
        )
    if use_adapt_h and horizon_profile is not None:
        h_roll_eff = int(horizon_profile.h_roll_eff)
        h_diff_eff = int(horizon_profile.h_diff_eff)
        gamma_eff = float(horizon_profile.gamma_eff)
        plan_len_eff = int(horizon_profile.plan_len)
        knot_edges_eff = tuple(horizon_profile.knot_edges)
        is_long_delay = bool(horizon_profile.is_long_delay)
    else:
        h_roll_eff = max(1, int(cfg_use.horizon_ticks))
        h_diff_eff = max(1, int(getattr(cfg_use, "diff_grad_horizon", 12)))
        gamma_eff = float(cfg_use.gamma)
        plan_len_eff = max(1, int(getattr(cfg_use, "shift_len", 12))) if use_ps else L
        knot_edges_eff = _default_knot_edges(plan_len_eff)
        is_long_delay = False

    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(cfg_use.use_bf16 and dev.type == "cuda")

    was_training = policy.training
    policy.eval()
    try:
        # 1. Pre-fork causal public observation & frozen student proposal `a_0` (on frozen batch!)
        frozen_b = (
            make_causal_eval_batch(batch, fork_tick=k_fork, search_seed=int(search_seed), repeat_k=1)
            if cfg_use.resample_future_disturbances
            else batch.freeze_at(k_fork)
        )
        st_clone = sim_state.clone()
        obs_fork = hflash_observe(frozen_b, st_clone, k_fork, units="normalized", unpaired=unpaired_obs)

        if prior is None:
            prior_b = build_prior_v2_from_public_obs(
                obs_fork, is_paired=(not unpaired_obs), device=dev, unbatched=False
            )
        else:
            prior_b = prior.detach().to(device=dev, dtype=torch.float32)

        if dt is None:
            dt_b = obs_fork["dt"].to(device=dev, dtype=torch.float32).reshape(b)
        else:
            dt_b = dt.detach().to(device=dev, dtype=torch.float32).reshape(b)

        obs_st_base = (
            init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
            if obs_state is None
            else obs_state.clone()
        )
        m5_st_base = (
            policy.init_state(b, ncv, nmv, device=dev)
            if m5_state is None
            else m5_state.detach().to(device=dev).clone()
        )
        m5_st_base.cached_edge_proj = None
        prev_req_base = (
            torch.zeros((b, nmv), device=dev, dtype=torch.float32)
            if prev_req is None
            else prev_req.detach().to(device=dev, dtype=torch.float32).clone()
        )

        # Evaluate frozen student at t_f on CLONED states so pre-fork states stay untouched
        obs_v2_fork, obs_st_after_0 = build_obs_v2_from_public_obs(
            obs_fork, mv_req=prev_req_base, state=obs_st_base.clone(), units="normalized", device=dev
        )
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_fork_raw, _ls_fork, m5_after_0 = policy.step_act(
                obs_v2_fork, prior_b, dt_b, m5_st_base.clone(), lazy_hist_ring=lazy_hr
            )
        mu_fork = torch.nan_to_num(mu_fork_raw.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        auth_fork, a_orig = compute_public_write_auth_and_clip(
            obs_fork, mu_fork, device=dev, unbatched=False, use_fp64=use_fp64_clip
        )

        # 2. Build POMDP sister-plant belief worlds (W=1 zero-overhead fast path when known prior / mech / pruned)
        sister_batch_bw, sister_state_bw, belief_weights, belief_entropy = build_belief_sister_worlds(
            batch,
            st_clone,
            fork_tick=k_fork,
            prior=prior_b,
            unpaired_obs=unpaired_obs,
            n_worlds=int(cfg_use.n_belief_worlds),
            obs_sigma=float(cfg_use.belief_obs_sigma),
            prefix_exec_actions=prefix_exec_actions,
            prefix_true_obs_y=prefix_true_obs_y,
            prefix_valid_cv=prefix_valid_cv,
            guard_mode=cfg_use.guard_mode,  # type: ignore[arg-type]
            device=dev,
            search_seed=int(search_seed),
            prune_collapsed_worlds=bool(getattr(cfg_use, "prune_collapsed_worlds", False)),
        )
        w_cnt = int(belief_weights.shape[1])
        is_blind_unit = (w_cnt >= 2) & (belief_entropy > 0.1)

        # 2b. Optional bit-exact `offset=0` state reuse cache (bypasses redundant K-fold offset=0 step_act!)
        offset0_cache: Optional[tuple[Mapping[str, Any], torch.Tensor, ObsV2State, M5State]] = None
        if bool(getattr(cfg_use, "reuse_offset0_state", False)):
            if w_cnt == 1:
                offset0_cache = (obs_fork, mu_fork, obs_st_after_0, m5_after_0)
            else:
                idx_b_to_bw_dev = torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(w_cnt)
                obs_0_bw = hflash_observe(
                    sister_batch_bw, sister_state_bw, k_fork, units="normalized", unpaired=unpaired_obs
                )
                obs_v2_0_bw, obs_st_after_0_bw = build_obs_v2_from_public_obs(
                    obs_0_bw,
                    mv_req=prev_req_base[idx_b_to_bw_dev],
                    state=_select_obs_v2_state(obs_st_base, idx_b_to_bw_dev),
                    units="normalized",
                    device=dev,
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_0_raw_bw, _ls_0_bw, m5_after_0_bw = policy.step_act(
                        obs_v2_0_bw,
                        prior_b[idx_b_to_bw_dev],
                        dt_b[idx_b_to_bw_dev],
                        _select_m5_state(m5_st_base, idx_b_to_bw_dev),
                        lazy_hist_ring=lazy_hr,
                    )
                mu_0_bw = torch.nan_to_num(mu_0_raw_bw.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                offset0_cache = (obs_0_bw, mu_0_bw, obs_st_after_0_bw, m5_after_0_bw)

        # 3. Round 0: Structured + iCEM colored-noise joint candidate proposal & unified (cand_plan, cand_blend)
        compact_domain: Optional[Literal["lin_unwired", "lin_wired", "ndiff"]] = None
        if use_compact:
            if is_differentiable_batch(sister_batch_bw):
                compact_domain = "lin_wired" if (sister_batch_bw.wiring_spec is not None) else "lin_unwired"
            else:
                compact_domain = "ndiff"
        cand_macro, cand_exec_len, cand_kinds, cand_plan, cand_blend = propose_structured_candidates(
            a_orig=a_orig,
            obs_fork=obs_fork,
            obs_v2_fork=obs_v2_fork,
            prior=prior_b,
            auth_mask=auth_fork,
            cfg=cfg_use,
            is_blind_unit=is_blind_unit,
            elite_macro_prev=elite_macro_prev,
            search_seed=int(search_seed),
            fork_tick=k_fork,
            cem_round=0,
            plan_len=plan_len_eff,
            h_roll_eff=h_roll_eff,
            compact_domain=compact_domain,
            return_plans=True,
        )
        K = int(cand_macro.shape[1])
        L_plan = int(cand_plan.shape[2])

        # 3b. Opt-in training-only belief-averaged differentiable Hflash gradient candidates
        #     Supports BOTH legacy 1-param persistent shift AND V4 4-knot lead-lag multi-knot plans!
        #     ALWAYS ON FIX (V4.3): gate diff slot overwrite strictly on `valid_u & active_u`!
        #     On `~active_u & is_blind_unit`, generate/preserve 4 distinct `exec_len=1` blind probes
        #     instead of overwriting exploration slots with 4 identical clones of Slot 0!
        diff_active_u = torch.zeros((b,), device=dev, dtype=torch.bool)
        if bool(getattr(cfg_use, "use_belief_grad_proposal", False)):
            ones_d = torch.ones((b,), device=dev, dtype=torch.long)
            use_mk = bool(getattr(cfg_use, "diff_multi_knot", False))
            exec_base = torch.full(
                (b,),
                plan_len_eff if (use_ps or use_mk) else L,
                device=dev,
                dtype=torch.long,
            )
            diff_exec = torch.where(is_blind_unit, ones_d, exec_base)
            diff_cfg = DiffProposalConfig(
                enabled=True,
                grad_horizon=h_diff_eff,
                n_grad_steps=max(1, int(getattr(cfg_use, "diff_n_grad_steps", 1))),
                step_scales=tuple(float(x) for x in getattr(cfg_use, "diff_step_scales", (0.15, 0.35, 0.65))),
                shift_decay_rho=float(getattr(cfg_use, "shift_decay_rho", 0.85)),
                shift_len=plan_len_eff,
                gamma=gamma_eff,
                cost_field=str(cfg_use.cost_field),
                use_policy_continuation=bool(getattr(cfg_use, "diff_policy_continuation", False)),
                multi_knot=use_mk,
                knot_edges=knot_edges_eff,
                shared_path_steps=max(1, int(getattr(cfg_use, "diff_shared_path_steps", 3))),
                per_mv_partial_prior=True,
                calm_guard=bool(getattr(cfg_use, "diff_calm_guard", False)),
            )
            prop_res: Optional[DiffProposalResult] = propose_belief_grad_result(
                sister_batch_bw=sister_batch_bw,
                sister_state_bw=sister_state_bw,
                belief_weights=belief_weights,
                a_orig=a_orig,
                auth_mask=auth_fork,
                obs_fork=obs_fork,
                fork_tick=k_fork,
                search_seed=int(search_seed),
                cfg=diff_cfg,
                macro_len=L,
                persistent_shift=use_ps,
                exec_len_b=diff_exec,
                resample_future_disturbances=bool(cfg_use.resample_future_disturbances),
                guard_mode=str(cfg_use.guard_mode),
                calm=bool(calm),
                unpaired_obs=bool(unpaired_obs),
                policy=policy,
                obs_state=obs_st_base,
                m5_state=m5_st_base,
                prev_req=prev_req_base,
                prior=prior_b,
                dt=dt_b,
            )
            if prop_res is not None:
                protected = {0, 1}
                for idx_k, kind_k in enumerate(cand_kinds):
                    if kind_k in ("small_probe", "elite_reuse", "hold_1step"):
                        protected.add(idx_k)
                if use_compact and K >= 12:
                    protected.update(range(min(8, K)))
                avail_slots = [idx_k for idx_k in range(K - 1, 1, -1) if idx_k not in protected]
                n_prop = int(prop_res.cand_macro.shape[1])
                inject_slots = list(reversed(avail_slots[:n_prop]))
                valid_u = prop_res.valid_unit_mask.to(device=dev, dtype=torch.bool)
                active_u = prop_res.active_grad_mask.to(device=dev, dtype=torch.bool)
                inject_u = valid_u & active_u
                blind_probe_u = valid_u & (~active_u) & is_blind_unit
                diff_active_u = inject_u
                if inject_slots:
                    any_inject, any_blind_probe = (
                        torch.stack((inject_u.any(), blind_probe_u.any())).detach().cpu().tolist()
                    )
                    if any_inject or any_blind_probe:
                        cand_macro = cand_macro.clone()
                        cand_plan = cand_plan.clone()
                        cand_blend = cand_blend.clone()
                        cand_exec_len = cand_exec_len.clone()
                        kinds_list = list(cand_kinds)
                        has_mk_plans = (prop_res.cand_plans is not None) and use_mk

                        if has_mk_plans and any_inject:
                            assert prop_res.cand_plans is not None
                            l_diff = int(prop_res.cand_plans.shape[2])
                            if l_diff > L_plan:
                                pad_t = l_diff - L_plan
                                cand_plan = torch.cat(
                                    (cand_plan, torch.zeros((b, K, pad_t, nmv), device=dev, dtype=cand_plan.dtype)), dim=2
                                )
                                cand_blend = torch.cat(
                                    (cand_blend, torch.zeros((b, K, pad_t), device=dev, dtype=cand_blend.dtype)), dim=2
                                )
                                if bool(getattr(cfg_use, "full_horizon_hold", False)) and K > 1:
                                    cand_blend[:, 1, L_plan:l_diff] = 1.0
                                L_plan = l_diff

                        if any_blind_probe:
                            bp_macro, bp_plan, bp_blend, bp_exec = _make_distinct_blind_probes(
                                a_orig,
                                auth_fork,
                                obs_fork,
                                n_probes=len(inject_slots),
                                macro_len=L,
                                plan_len=L_plan,
                                search_seed=int(search_seed),
                                fork_tick=k_fork,
                                device=dev,
                                use_fp64_clip=use_fp64_clip,
                            )
                        else:
                            bp_macro = bp_plan = bp_blend = bp_exec = None

                        if has_mk_plans:
                            assert prop_res.cand_plans is not None
                            l_diff = int(prop_res.cand_plans.shape[2])
                            full_diff_b = torch.full((b,), l_diff, device=dev, dtype=torch.long)
                            ones_bl = torch.ones((b, l_diff), device=dev, dtype=cand_blend.dtype)
                            zeros_bl_tail = torch.zeros((b, L_plan - l_diff), device=dev, dtype=cand_blend.dtype)
                            for s_i, slot_idx in enumerate(inject_slots):
                                if any_inject:
                                    cand_macro[:, slot_idx] = torch.where(
                                        inject_u[:, None, None],
                                        prop_res.cand_macro[:, s_i].to(device=dev, dtype=cand_macro.dtype),
                                        cand_macro[:, slot_idx],
                                    )
                                    cand_plan[:, slot_idx, :l_diff, :] = torch.where(
                                        inject_u[:, None, None],
                                        prop_res.cand_plans[:, s_i].to(device=dev, dtype=cand_plan.dtype),
                                        cand_plan[:, slot_idx, :l_diff, :],
                                    )
                                    cand_blend[:, slot_idx, :l_diff] = torch.where(
                                        inject_u[:, None],
                                        ones_bl,
                                        cand_blend[:, slot_idx, :l_diff],
                                    )
                                    if L_plan > l_diff:
                                        cand_blend[:, slot_idx, l_diff:] = torch.where(
                                            inject_u[:, None],
                                            zeros_bl_tail,
                                            cand_blend[:, slot_idx, l_diff:],
                                        )
                                    cand_exec_len[:, slot_idx] = torch.where(
                                        inject_u,
                                        full_diff_b,
                                        cand_exec_len[:, slot_idx],
                                    )
                                if any_blind_probe and bp_macro is not None and bp_plan is not None and bp_blend is not None and bp_exec is not None:
                                    cand_macro[:, slot_idx] = torch.where(
                                        blind_probe_u[:, None, None], bp_macro[:, s_i], cand_macro[:, slot_idx]
                                    )
                                    cand_plan[:, slot_idx] = torch.where(
                                        blind_probe_u[:, None, None], bp_plan[:, s_i], cand_plan[:, slot_idx]
                                    )
                                    cand_blend[:, slot_idx] = torch.where(
                                        blind_probe_u[:, None], bp_blend[:, s_i], cand_blend[:, slot_idx]
                                    )
                                    cand_exec_len[:, slot_idx] = torch.where(
                                        blind_probe_u, bp_exec[:, s_i], cand_exec_len[:, slot_idx]
                                    )
                                if any_inject:
                                    lbl_i = prop_res.cand_labels[s_i] if s_i < len(prop_res.cand_labels) else f"s{s_i + 1}"
                                    kinds_list[slot_idx] = f"diff_plan_{lbl_i}"
                                elif any_blind_probe:
                                    kinds_list[slot_idx] = f"blind_probe_{s_i + 1}"
                        else:
                            scales_used = prop_res.step_scales
                            rho_d = float(getattr(cfg_use, "shift_decay_rho", 0.85))
                            rho_pows_d = torch.tensor(
                                [1.0] + [rho_d ** tau for tau in range(1, L_plan)],
                                device=dev,
                                dtype=cand_blend.dtype,
                            )[None, :].expand(b, L_plan)
                            for s_i, slot_idx in enumerate(inject_slots):
                                if any_inject:
                                    pm_i = prop_res.cand_macro[:, s_i].to(device=dev, dtype=cand_macro.dtype)
                                    cand_macro[:, slot_idx] = torch.where(
                                        inject_u[:, None, None],
                                        pm_i,
                                        cand_macro[:, slot_idx],
                                    )
                                    if use_ps:
                                        plan_i = pm_i[:, 0, :][:, None, :].expand(b, L_plan, nmv)
                                        blend_i = rho_pows_d
                                    else:
                                        plan_i = torch.zeros((b, L_plan, nmv), device=dev, dtype=cand_plan.dtype)
                                        plan_i[:, :L, :] = pm_i
                                        blend_i = torch.zeros((b, L_plan), device=dev, dtype=cand_blend.dtype)
                                        blend_i[:, :L] = 1.0
                                    cand_plan[:, slot_idx] = torch.where(
                                        inject_u[:, None, None],
                                        plan_i,
                                        cand_plan[:, slot_idx],
                                    )
                                    cand_blend[:, slot_idx] = torch.where(
                                        inject_u[:, None],
                                        blend_i,
                                        cand_blend[:, slot_idx],
                                    )
                                    cand_exec_len[:, slot_idx] = torch.where(
                                        inject_u,
                                        diff_exec,
                                        cand_exec_len[:, slot_idx],
                                    )
                                if any_blind_probe and bp_macro is not None and bp_plan is not None and bp_blend is not None and bp_exec is not None:
                                    cand_macro[:, slot_idx] = torch.where(
                                        blind_probe_u[:, None, None], bp_macro[:, s_i], cand_macro[:, slot_idx]
                                    )
                                    cand_plan[:, slot_idx] = torch.where(
                                        blind_probe_u[:, None, None], bp_plan[:, s_i], cand_plan[:, slot_idx]
                                    )
                                    cand_blend[:, slot_idx] = torch.where(
                                        blind_probe_u[:, None], bp_blend[:, s_i], cand_blend[:, slot_idx]
                                    )
                                    cand_exec_len[:, slot_idx] = torch.where(
                                        blind_probe_u, bp_exec[:, s_i], cand_exec_len[:, slot_idx]
                                    )
                                if any_inject:
                                    eta_lbl = f"{float(scales_used[s_i]):.2f}".replace(".", "p")
                                    kinds_list[slot_idx] = f"belief_grad_{eta_lbl}"
                                elif any_blind_probe:
                                    kinds_list[slot_idx] = f"blind_probe_{s_i + 1}"
                        cand_kinds = tuple(kinds_list)

        # 3c. V4.3 Physics-Safe Adaptive Compute Allocation (Tier 0 calm fast-path, Tier 1 fast linear,
        #     Tier 2 post-`H_no_prune` tail narrowing, per-unit fast/slow split, dead-branch early exit)
        h_roll_u_list: Optional[list[int]] = None
        h_no_prune_u_list: Optional[list[int]] = None
        gamma_u_list: Optional[list[float]] = None
        calm_unit_indices: Optional[list[int]] = None
        calm_cand_slots: Optional[tuple[int, ...]] = None
        has_tail_hold_alloc = False
        tier0_calm_frac = 0.0
        tier1_fast_frac = 0.0
        all_tier0_calm = False

        if use_alloc and horizon_profile is not None and len(horizon_profile.h_no_prune_u) == b:
            h_no_prune_u_list = list(horizon_profile.h_no_prune_u)
            h_phys_settle_list = list(horizon_profile.h_phys_settle_u)
            h_no_prune_t = torch.tensor(h_no_prune_u_list, device=dev, dtype=torch.long)

            tier0_calm_u = _compute_tier0_calm_mask(
                obs_v2_fork=obs_v2_fork,
                a_orig=a_orig,
                mu_fork=mu_fork,
                prev_req_base=prev_req_base,
                is_blind_unit=is_blind_unit,
                diff_active_u=diff_active_u,
                h_no_prune_t=h_no_prune_t,
                prefix_exec_actions=prefix_exec_actions,
                device=dev,
            )
            tier0_calm_list = [bool(x) for x in tier0_calm_u.detach().cpu().tolist()]
            tier0_calm_frac = float(sum(1 for x in tier0_calm_list if x)) / float(max(1, b))

            h_roll_u_list = []
            gamma_u_list = []
            tier1_fast_cnt = 0
            bw_cur = float(cfg_use.bootstrap_weight)
            for u_i in range(b):
                h_set_i = int(h_phys_settle_list[u_i])
                if tier0_calm_list[u_i]:
                    # Tier 0: KEEP FULL H_phys_settle_u!
                    h_u_i = h_set_i
                else:
                    dd_i = float(horizon_profile.dd_p90_u[u_i])
                    rev_i = float(horizon_profile.rev_p90_u[u_i])
                    tau_i = float(horizon_profile.tau_p90_u[u_i])
                    wire_i = float(horizon_profile.wire_extra_u[u_i])
                    is_m_i = bool(horizon_profile.is_mech_u[u_i])
                    is_fast_i = (
                        (dd_i <= 6.0)
                        and (rev_i <= 2.0)
                        and (tau_i <= 10.0)
                        and (wire_i <= 2.0)
                        and (not is_m_i)
                        and ((bw_cur >= 0.15) or (tau_i <= 6.0))
                    )
                    if is_fast_i:
                        raw_r_i = dd_i + 1.5 * rev_i + 16.0 + min(0.25 * tau_i, 8.0) + wire_i
                        h_fast_i = max(32, min(48, _align_up(raw_r_i, 8)))
                        h_u_i = min(h_set_i, h_fast_i)
                        if h_u_i < h_set_i:
                            tier1_fast_cnt += 1
                    else:
                        h_u_i = h_set_i
                h_roll_u_list.append(h_u_i)
                g_u_i = (
                    max(float(cfg_use.gamma), 1.0 - 0.72 / float(h_u_i))
                    if use_adapt_h
                    else float(cfg_use.gamma)
                )
                gamma_u_list.append(g_u_i)

            tier1_fast_frac = float(tier1_fast_cnt) / float(max(1, b))
            h_roll_u_t = torch.tensor(h_roll_u_list, device=dev, dtype=torch.long)

            # Update hold_full exec_len per unit to exact h_roll_u_t (still 1 on blind units!)
            if K > 1:
                need_fhh_u = (
                    torch.ones((b,), device=dev, dtype=torch.bool)
                    if bool(getattr(cfg_use, "full_horizon_hold", False))
                    else tier0_calm_u
                )
                if bool(need_fhh_u.any().item()):
                    cand_exec_len = cand_exec_len.clone()
                    cand_plan = cand_plan.clone()
                    cand_blend = cand_blend.clone()
                    hold_exec_u = torch.where(is_blind_unit, torch.ones_like(h_roll_u_t), h_roll_u_t)
                    cand_exec_len[:, 1] = torch.where(need_fhh_u, hold_exec_u, cand_exec_len[:, 1])
                    cand_plan[:, 1] = torch.where(need_fhh_u[:, None, None], torch.zeros_like(cand_plan[:, 1]), cand_plan[:, 1])
                    cand_blend[:, 1] = torch.where(need_fhh_u[:, None], torch.ones_like(cand_blend[:, 1]), cand_blend[:, 1])
                    has_tail_hold_alloc = True

            # Tier 0 Settled/Calm Fast-Path: run compact K_calm = 4 (`original, hold_full, hold_1step, small_probe`)
            if any(tier0_calm_list) and K > 4:
                has_h1 = "hold_1step" in cand_kinds
                has_sp = "small_probe" in cand_kinds
                if all(tier0_calm_list):
                    # Build exact 4-slot compact calm bank directly (zero wasted branches!)
                    all_tier0_calm = True
                    m_h1 = torch.zeros((b, L, nmv), device=dev, dtype=torch.float32)
                    p_h1 = torch.zeros((b, L_plan, nmv), device=dev, dtype=torch.float32)
                    bl_h1 = torch.zeros((b, L_plan), device=dev, dtype=torch.float32)
                    bl_h1[:, 0] = 1.0
                    ex_h1 = torch.ones((b,), device=dev, dtype=torch.long)

                    if has_sp:
                        idx_sp = cand_kinds.index("small_probe")
                        m_sp = cand_macro[:, idx_sp]
                        p_sp = cand_plan[:, idx_sp]
                        bl_sp = cand_blend[:, idx_sp]
                        ex_sp = cand_exec_len[:, idx_sp]
                    else:
                        sp_gen = torch.Generator(device="cpu").manual_seed(
                            ((int(search_seed) * 1000003) ^ (k_fork * 9176) ^ 0x13579BDF) & 0x7FFFFFFF
                        )
                        sp_sgn = (torch.randint(0, 2, (b, nmv), generator=sp_gen, device="cpu").float() * 2.0 - 1.0).to(dev)
                        sp_t0 = _clip_candidates_at_t0(
                            obs_fork,
                            ((a_orig + 0.12 * sp_sgn).clamp(-1.0, 1.0) * auth_fork.float())[:, None, :],
                            device=dev,
                            use_fp64=use_fp64_clip,
                        )[:, 0, :]
                        m_sp = torch.zeros((b, L, nmv), device=dev, dtype=torch.float32)
                        m_sp[:, 0, :] = sp_t0
                        p_sp = torch.zeros((b, L_plan, nmv), device=dev, dtype=torch.float32)
                        p_sp[:, 0, :] = sp_t0
                        bl_sp = torch.zeros((b, L_plan), device=dev, dtype=torch.float32)
                        bl_sp[:, 0] = 1.0
                        ex_sp = torch.ones((b,), device=dev, dtype=torch.long)

                    cand_macro = torch.stack((cand_macro[:, 0], cand_macro[:, 1], m_h1, m_sp), dim=1).contiguous()
                    cand_plan = torch.stack((cand_plan[:, 0], cand_plan[:, 1], p_h1, p_sp), dim=1).contiguous()
                    cand_blend = torch.stack((cand_blend[:, 0], cand_blend[:, 1], bl_h1, bl_sp), dim=1).contiguous()
                    cand_exec_len = torch.stack((cand_exec_len[:, 0], cand_exec_len[:, 1], ex_h1, ex_sp), dim=1).contiguous()
                    cand_kinds = ("original", "hold_full", "hold_1step", "small_probe")
                    K = 4
                elif tier0_calm_frac >= 0.25:
                    # Mixed batch with substantial calm fraction (>= 25%): evaluate Tier 0 calm units ONLY on 4 calm slots!
                    calm_unit_indices = [u_i for u_i in range(b) if tier0_calm_list[u_i]]
                    idx_sp = cand_kinds.index("small_probe") if has_sp else min(3, K - 1)
                    if has_h1:
                        idx_h1 = cand_kinds.index("hold_1step")
                    else:
                        idx_h1 = 2 if idx_sp != 2 else 3
                        cand_macro = cand_macro.clone()
                        cand_plan = cand_plan.clone()
                        cand_blend = cand_blend.clone()
                        cand_exec_len = cand_exec_len.clone()
                        cand_macro[:, idx_h1] = torch.where(tier0_calm_u[:, None, None], torch.zeros_like(cand_macro[:, idx_h1]), cand_macro[:, idx_h1])
                        cand_plan[:, idx_h1] = torch.where(tier0_calm_u[:, None, None], torch.zeros_like(cand_plan[:, idx_h1]), cand_plan[:, idx_h1])
                        bl_h1_row = torch.zeros((b, L_plan), device=dev, dtype=cand_blend.dtype)
                        bl_h1_row[:, 0] = 1.0
                        cand_blend[:, idx_h1] = torch.where(tier0_calm_u[:, None], bl_h1_row, cand_blend[:, idx_h1])
                        cand_exec_len[:, idx_h1] = torch.where(tier0_calm_u, torch.ones((b,), device=dev, dtype=torch.long), cand_exec_len[:, idx_h1])
                    calm_cand_slots = tuple(dict.fromkeys((0, 1, idx_h1, idx_sp)))

        ev = _evaluate_candidates_over_mc(
            policy=policy,
            sister_batch_bw=sister_batch_bw,
            sister_state_bw=sister_state_bw,
            obs_state=obs_st_base,
            m5_state=m5_st_base,
            prev_req=prev_req_base,
            prior=prior_b,
            dt=dt_b,
            cand_macro=cand_macro,
            cand_exec_len=cand_exec_len,
            belief_weights=belief_weights,
            n_units=b,
            n_worlds=w_cnt,
            fork_tick=k_fork,
            search_seed=int(search_seed),
            cfg=cfg_use,
            unpaired_obs=unpaired_obs,
            calm=calm,
            value_head=value_head,
            device=dev,
            max_parallel_envs=max_parallel_envs,
            cand_plan=cand_plan,
            cand_blend=cand_blend,
            h_roll_eff=h_roll_eff,
            gamma_eff=gamma_eff,
            offset0_cache=offset0_cache,
            h_roll_u=h_roll_u_list,
            h_no_prune_u=h_no_prune_u_list,
            gamma_u=gamma_u_list,
            enable_tier2_narrowing=use_alloc,
            enable_dead_early_exit=use_alloc,
            has_tail_hold=has_tail_hold_alloc,
            calm_unit_indices=calm_unit_indices,
            calm_cand_slots=calm_cand_slots,
        )

        # 4. Optional CEM Refinement Rounds (r = 1 .. cem_rounds - 1) on SAME causal eval batch!
        _EV_TENSOR_KEYS = (
            "cand_rollout_cost",
            "cand_tail_value",
            "cand_tail_raw",
            "cand_q",
            "surv_prob",
            "cand_survived",
            "cand_survival_ticks",
            "valid_cand_mask",
        )
        if cem_rounds >= 2 and K >= 4 and (not all_tier0_calm):
            auth_f = auth_fork.to(device=dev, dtype=torch.float32)
            ones_b = torch.ones((b,), device=dev, dtype=torch.long)
            full_L_b = torch.full((b,), L, device=dev, dtype=torch.long)
            blind_or_L = torch.where(is_blind_unit, ones_b, full_L_b)
            ar_b = torch.arange(b, device=dev, dtype=torch.long)

            for r_idx in range(1, cem_rounds):
                order = _lexicographic_order(
                    ev["cand_q"],
                    ev["cand_survived"],
                    ev["surv_prob"],
                    ev["cand_survival_ticks"],
                    valid_cand_mask=ev.get("valid_cand_mask"),
                )
                n_elite = max(2, min(K, K // 4))
                elite_idx = order[:, :n_elite]  # (B, E)
                elites = cand_macro[ar_b[:, None], elite_idx]  # (B, E, L, M)
                elite_surv = ev["cand_survived"][ar_b[:, None], elite_idx]  # (B, E)
                any_surv_r = ev["cand_survived"].any(dim=1, keepdim=True)  # (B, 1)
                # Keep strictly surviving elites whenever at least one candidate survived
                elite_valid = torch.where(any_surv_r, elite_surv, torch.ones_like(elite_surv))
                e_w = elite_valid.to(torch.float32)  # (B, E)
                e_cnt = e_w.sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1)
                mu_e = (elites * e_w[:, :, None, None]).sum(dim=1) / e_cnt[:, :, None]  # (B, L, M)
                var_e = (((elites - mu_e[:, None, :, :]) ** 2) * e_w[:, :, None, None]).sum(dim=1) / e_cnt[:, :, None]
                # When only 1 surviving elite exists, keep healthy exploration std around it
                single_elite = e_cnt[:, :, None] <= 1.5
                std_raw = torch.where(
                    single_elite,
                    torch.full_like(var_e, 0.35 * float(cfg_use.delta_scale)),
                    torch.sqrt(var_e.clamp_min(0.0)),
                )
                std_e = std_raw.clamp(
                    min=0.05 * float(cfg_use.delta_scale),
                    max=max(float(cfg_use.delta_scale), 0.5),
                )

                # Resample K - 3 new candidates around elite distribution (preserving 0=orig, 1=hold, 2=prev_best)
                n_new = K - 3
                r_seed = ((int(search_seed) * 1000003) ^ (k_fork * 9176) ^ (r_idx * 131071) ^ 0x4C11DB7) & 0x7FFFFFFF
                r_gen = torch.Generator(device="cpu").manual_seed(r_seed)
                eps_r = _ar1_colored_noise((b, n_new, L, nmv), rho=0.7, generator=r_gen, device=dev)
                new_macro = (mu_e[:, None, :, :] + std_e[:, None, :, :] * eps_r).clamp(-1.0, 1.0)
                new_macro[:, :, 0, :] = _clip_candidates_at_t0(
                    obs_fork, new_macro[:, :, 0, :], device=dev, use_fp64=use_fp64_clip
                )
                new_macro = (new_macro * auth_f[:, None, None, :]).contiguous()

                new_exec = torch.stack(
                    [blind_or_L if (j % 2 == 0) else full_L_b for j in range(n_new)], dim=1
                )  # (B, n_new)
                new_plan, new_blend = _build_plans_from_macros(
                    new_macro,
                    a_orig=a_orig,
                    plan_len=L_plan,
                    persistent_shift=use_ps,
                    rho=float(getattr(cfg_use, "shift_decay_rho", 0.85)),
                    cand_kinds=None,
                )

                ev_new = _evaluate_candidates_over_mc(
                    policy=policy,
                    sister_batch_bw=sister_batch_bw,
                    sister_state_bw=sister_state_bw,
                    obs_state=obs_st_base,
                    m5_state=m5_st_base,
                    prev_req=prev_req_base,
                    prior=prior_b,
                    dt=dt_b,
                    cand_macro=new_macro,
                    cand_exec_len=new_exec,
                    belief_weights=belief_weights,
                    n_units=b,
                    n_worlds=w_cnt,
                    fork_tick=k_fork,
                    search_seed=int(search_seed),
                    cfg=cfg_use,
                    unpaired_obs=unpaired_obs,
                    calm=calm,
                    value_head=value_head,
                    device=dev,
                    max_parallel_envs=max_parallel_envs,
                    cand_plan=new_plan,
                    cand_blend=new_blend,
                    h_roll_eff=h_roll_eff,
                    gamma_eff=gamma_eff,
                    offset0_cache=offset0_cache,
                    h_roll_u=h_roll_u_list,
                    h_no_prune_u=h_no_prune_u_list,
                    gamma_u=gamma_u_list,
                    enable_tier2_narrowing=use_alloc,
                    enable_dead_early_exit=use_alloc,
                    has_tail_hold=has_tail_hold_alloc,
                )

                # Merge previous pool (0..K-1) + new CEM candidates (K..K+n_new-1) monotonically:
                # Keep slot 0 = orig, slot 1 = hold, and top K-2 best candidates from {2..K+n_new-1}
                pool_macro = torch.cat((cand_macro, new_macro), dim=1)
                pool_plan = torch.cat((cand_plan, new_plan), dim=1)
                pool_blend = torch.cat((cand_blend, new_blend), dim=1)
                pool_exec = torch.cat((cand_exec_len, new_exec), dim=1)
                pool_ev = {
                    key: torch.cat((ev[key], ev_new[key]), dim=1)
                    for key in _EV_TENSOR_KEYS
                }

                # Rank candidates 2..end monotonically so orig(0) and hold(1) stay anchored at 0, 1
                sub_order = _lexicographic_order(
                    pool_ev["cand_q"][:, 2:],
                    pool_ev["cand_survived"][:, 2:],
                    pool_ev["surv_prob"][:, 2:],
                    pool_ev["cand_survival_ticks"][:, 2:],
                    valid_cand_mask=pool_ev["valid_cand_mask"][:, 2:],
                ) + 2  # (B, K - 2 + n_new)
                keep_rest = sub_order[:, : K - 2]  # (B, K - 2)
                keep_01 = torch.tensor([[0, 1]], device=dev, dtype=torch.long).expand(b, 2)
                keep_idx = torch.cat((keep_01, keep_rest), dim=1)  # (B, K)

                cand_macro = pool_macro[ar_b[:, None], keep_idx].contiguous()
                cand_plan = pool_plan[ar_b[:, None], keep_idx].contiguous()
                cand_blend = pool_blend[ar_b[:, None], keep_idx].contiguous()
                cand_exec_len = pool_exec[ar_b[:, None], keep_idx].contiguous()
                ev_next: dict[str, Any] = {
                    key: val[ar_b[:, None], keep_idx].contiguous() for key, val in pool_ev.items()
                }
                ev_next["dead_early_exit_ticks"] = int(ev.get("dead_early_exit_ticks", 0)) + int(ev_new.get("dead_early_exit_ticks", 0))
                ev_next["n_narrowed_units"] = max(int(ev.get("n_narrowed_units", 0)), int(ev_new.get("n_narrowed_units", 0)))
                ev_next["n_split_buckets"] = max(int(ev.get("n_split_buckets", 1)), int(ev_new.get("n_split_buckets", 1)))
                ev = ev_next
                hold_lbl = "hold_full" if bool(getattr(cfg_use, "full_horizon_hold", False)) else "hold"
                cand_kinds = ("original", hold_lbl, "cem_best") + tuple("cem_sample" for _ in range(K - 3))

        # 5. Strict Lexicographic Best Selection, Tie Gate, Improvement Weights & TwoHot Value Target
        cand_q_64 = ev["cand_q"]                    # (B, K) float64
        cand_rc_64 = ev["cand_rollout_cost"]        # (B, K) float64
        cand_tv_64 = ev["cand_tail_value"]          # (B, K) float64
        cand_tr_64 = ev["cand_tail_raw"]            # (B, K) float64
        surv_prob_64 = ev["surv_prob"]              # (B, K) float64
        cand_surv = ev["cand_survived"]             # (B, K) bool
        cand_sticks = ev["cand_survival_ticks"]     # (B, K) long
        valid_cand_mask_ev: Optional[torch.Tensor] = ev.get("valid_cand_mask")
        if valid_cand_mask_ev is not None and bool(valid_cand_mask_ev.all().item()):
            valid_cand_mask_use: Optional[torch.Tensor] = None
        else:
            valid_cand_mask_use = valid_cand_mask_ev

        order_final = _lexicographic_order(
            cand_q_64, cand_surv, surv_prob_64, cand_sticks, valid_cand_mask=valid_cand_mask_use
        )
        raw_best_idx = order_final[:, 0]  # (B,) long

        ar_b = torch.arange(b, device=dev, dtype=torch.long)
        orig_q_64 = cand_q_64[:, 0]
        raw_best_q_64 = cand_q_64[ar_b, raw_best_idx]

        any_surv = cand_surv.any(dim=1)  # (B,) bool
        orig_surv = cand_surv[:, 0]
        if valid_cand_mask_use is not None:
            sp_v = torch.where(valid_cand_mask_use, surv_prob_64, torch.full_like(surv_prob_64, -1.0))
            st_v = torch.where(valid_cand_mask_use, cand_sticks, torch.full_like(cand_sticks, -1))
            fallback_tier = (
                valid_cand_mask_use
                & (sp_v >= sp_v.amax(dim=1, keepdim=True) - 1e-6)
                & (st_v >= st_v.amax(dim=1, keepdim=True))
            )
        else:
            fallback_tier = (
                (surv_prob_64 >= surv_prob_64.amax(dim=1, keepdim=True) - 1e-6)
                & (cand_sticks >= cand_sticks.amax(dim=1, keepdim=True))
            )
        best_surv_tier_mask = torch.where(any_surv[:, None], cand_surv, fallback_tier)  # (B, K) bool
        orig_in_best_tier = best_surv_tier_mask[:, 0]

        cost_scale = torch.maximum(orig_q_64.abs(), raw_best_q_64.abs()).clamp_min(1e-12)
        tie_thresh = torch.maximum(
            torch.full_like(cost_scale, float(cfg_use.tie_abs_tol)),
            float(cfg_use.tie_rel_tol) * cost_scale,
        )
        beat_by_cost = (orig_q_64 - raw_best_q_64) > tie_thresh
        genuine_improve = (raw_best_idx != 0) & ((~orig_in_best_tier) | beat_by_cost)

        # If no candidate beats orig beyond tie tolerance (and orig is in best survival tier), stick with orig(0)
        best_idx = torch.where(genuine_improve, raw_best_idx, torch.where(orig_in_best_tier, torch.zeros_like(raw_best_idx), raw_best_idx))
        best_q_64 = cand_q_64[ar_b, best_idx]
        improvement_64 = (orig_q_64 - best_q_64).clamp_min(0.0)

        # Build scale-invariant improvement-weighted target distribution `cand_weights (B, K)` & `sample_confidence (B,)`
        cand_weights, sample_confidence = _compute_weights_and_confidence(
            cand_q_64,
            cand_surv,
            best_surv_tier_mask,
            order_final,
            best_idx,
            orig_q_64,
            best_q_64,
            tie_thresh,
            genuine_improve,
            beta=float(cfg_use.temp_beta),
            top_k_cap=max(1, int(getattr(cfg_use, "top_k_weights", 3))),
            orig_scale_floor=float(getattr(cfg_use, "orig_scale_floor", 0.05)),
            calm_hold_zero_mixture=bool(getattr(cfg_use, "calm_hold_zero_mixture", False)),
            calm_hold_q_thresh=float(getattr(cfg_use, "calm_hold_q_thresh", 1.0)),
            valid_cand_mask=valid_cand_mask_use,
        )

        # Exact TwoHot Bellman value target:
        #   survived -> cand_rollout_cost[b, best] + gamma_u^H_u * cand_tail_raw[b, best]
        #   failed/tripped -> exact clipped L_FAIL * effective_horizon_u
        best_surv = cand_surv[ar_b, best_idx]
        best_rc = cand_rc_64[ar_b, best_idx]
        best_tr = cand_tr_64[ar_b, best_idx]
        if h_roll_u_list is not None and gamma_u_list is not None:
            h_u_f64 = torch.tensor([float(x) for x in h_roll_u_list], device=dev, dtype=torch.float64)
            g_u_f64 = torch.tensor([float(x) for x in gamma_u_list], device=dev, dtype=torch.float64)
            g_pow_h = torch.pow(g_u_f64, h_u_f64)
            one_m_g = 1.0 - g_u_f64
            eff_h_u = torch.where(one_m_g.abs() > 1e-9, (1.0 - g_pow_h) / one_m_g.clamp_min(1e-9), h_u_f64)
            fail_target_val_t = float(L_FAIL) * eff_h_u
            surv_target_val = best_rc + g_pow_h * best_tr
            target_value_64 = torch.where(best_surv, surv_target_val, fail_target_val_t)
            gamma_u_replay: Optional[torch.Tensor] = g_u_f64
        else:
            eff_horizon = (
                (1.0 - (gamma_eff ** h_roll_eff)) / (1.0 - gamma_eff)
                if abs(1.0 - gamma_eff) > 1e-9
                else float(h_roll_eff)
            )
            fail_target_val = float(L_FAIL) * eff_horizon
            surv_target_val = best_rc + (gamma_eff ** h_roll_eff) * best_tr
            target_value_64 = torch.where(best_surv, surv_target_val, torch.full_like(surv_target_val, fail_target_val))
            gamma_u_replay = None

        cand_actions_t0 = cand_macro[:, :, 0, :].contiguous()
        best_action = cand_actions_t0[ar_b, best_idx].contiguous()
        elite_macro = cand_macro[ar_b, best_idx].contiguous()

        # 6. Optional 0.3%-compute Winner Mini-Replay Dense Chunk Trajectory Extraction (`dense_chunk_len > 1`)
        dense_chunk_cfg = max(1, int(getattr(cfg_use, "dense_chunk_len", 1)))
        chunk_obs_v2_out: Optional[list[ObsV2Step]] = None
        chunk_actions_out: Optional[torch.Tensor] = None
        chunk_auth_mask_out: Optional[torch.Tensor] = None
        chunk_value_targets_out: Optional[torch.Tensor] = None
        chunk_valid_mask_out: Optional[torch.Tensor] = None
        best_plan_out: Optional[torch.Tensor] = (
            cand_plan[ar_b, best_idx].contiguous().to(dtype=torch.float32)
            if (dense_chunk_cfg > 1 or bool(getattr(cfg_use, "diff_multi_knot", False)))
            else None
        )
        mean_chunk_len = 1.0

        if dense_chunk_cfg > 1:
            dense_chunk_eff = (
                12
                if (use_adapt_h and is_long_delay and dense_chunk_cfg >= 8)
                else dense_chunk_cfg
            )
            h_eff_chunk_cap = max(h_roll_u_list) if h_roll_u_list is not None else h_roll_eff
            m_target = max(1, min(dense_chunk_eff, h_eff_chunk_cap))
            # STRICT ART. 3 WORLD-BRANCHING GATE:
            # Units with unresolved POMDP belief entropy (`W >= 2 and H > 0.05`) or non-surviving winner
            # are STRICTLY locked to `M_b = 1` (root tick tau=0 only!).
            # Active-improvement forks AND calm-hold confirmations (`best_idx == 1` hold winner, or
            # `best_idx == 0` calm low-cost confirmation with `orig_q <= 1.0 & best_q <= orig_q + 1e-6`)
            # receive equal dense-chunk supervision (`M_b = min(dense_chunk_eff, h_roll_u, best_sticks_b)`).
            blind_chunk_gate = (w_cnt >= 2) & (belief_entropy.to(device=dev) > 0.05)
            is_hold_win = best_idx == 1
            is_calm_confirm = (best_idx == 0) & (orig_q_64 <= 1.0) & (best_q_64 <= orig_q_64 + 1e-6)
            allow_chunk = (~blind_chunk_gate) & best_surv & (genuine_improve | is_hold_win | is_calm_confirm)
            best_exec_b = cand_exec_len[ar_b, best_idx]
            best_sticks_b = cand_sticks[ar_b, best_idx]
            if h_roll_u_list is not None:
                m_target_t = torch.tensor(
                    [max(1, min(dense_chunk_eff, int(x))) for x in h_roll_u_list],
                    device=dev,
                    dtype=torch.long,
                )
            else:
                m_target_t = torch.full_like(best_exec_b, m_target)
            eff_chunk_cap_b = torch.where(
                is_hold_win | is_calm_confirm,
                m_target_t,
                torch.minimum(m_target_t, best_exec_b),
            )
            raw_m_b = torch.minimum(eff_chunk_cap_b, best_sticks_b).clamp_min(1)
            m_b = torch.where(allow_chunk, raw_m_b, torch.ones_like(raw_m_b))
            mean_chunk_len = float(m_b.to(torch.float64).mean().item())

            best_plan_b = cand_plan[ar_b, best_idx].contiguous()
            best_blend_b = cand_blend[ar_b, best_idx].contiguous()
            (
                chunk_obs_v2_out,
                chunk_actions_out,
                chunk_auth_mask_out,
                chunk_value_targets_out,
                chunk_valid_mask_out,
            ) = _replay_winner_dense_chunk(
                policy=policy,
                frozen_b=frozen_b,
                sim_state_0=st_clone,
                obs_fork=obs_fork,
                obs_st_after_0=obs_st_after_0,
                m5_after_0=m5_after_0,
                mu_fork=mu_fork,
                prior_b=prior_b,
                dt_b=dt_b,
                best_plan_b=best_plan_b,
                best_blend_b=best_blend_b,
                best_exec_b=best_exec_b,
                target_value_64=target_value_64,
                m_b=m_b,
                fork_tick=k_fork,
                search_seed=int(search_seed),
                gamma_eff=gamma_eff,
                cfg=cfg_use,
                unpaired_obs=unpaired_obs,
                calm=calm,
                device=dev,
                gamma_u_64=gamma_u_replay,
            )

        hold_1step_idx = cand_kinds.index("hold_1step") if "hold_1step" in cand_kinds else -1
        hold_1step_win_t = (
            (best_idx == hold_1step_idx).to(torch.float64).mean()
            if hold_1step_idx >= 0
            else torch.zeros((), device=dev, dtype=torch.float64)
        )
        # Single stacked CPU-GPU sync: piggyback per-candidate win counts onto existing scalar stats (ZERO extra syncs!)
        win_counts_k = torch.bincount(best_idx.to(torch.long), minlength=K).to(torch.float64)
        scalar_stats = torch.stack(
            (
                orig_q_64.mean(),
                best_q_64.mean(),
                improvement_64.mean(),
                genuine_improve.to(torch.float64).mean(),
                (sample_confidence == 0.0).to(torch.float64).mean(),
                orig_surv.to(torch.float64).mean(),
                best_surv.to(torch.float64).mean(),
                sample_confidence.mean(),
                belief_entropy.to(device=dev, dtype=torch.float64).mean(),
                (best_idx == 1).to(torch.float64).mean(),
                hold_1step_win_t,
            )
        )
        stat_vals = torch.cat((scalar_stats, win_counts_k), dim=0).detach().cpu().tolist()
        win_cnt_k = [int(round(x)) for x in stat_vals[11 : 11 + K]]
        cand_win_counts_by_kind: dict[str, int] = {}
        for k_i, kind_i in enumerate(cand_kinds):
            cand_win_counts_by_kind[kind_i] = cand_win_counts_by_kind.get(kind_i, 0) + win_cnt_k[k_i]
        inv_b_stat = 1.0 / float(max(1, b))
        cand_win_by_kind: dict[str, float] = {
            kind_k: float(cnt_k) * inv_b_stat for kind_k, cnt_k in cand_win_counts_by_kind.items()
        }
        h_roll_stat = (
            float(sum(h_roll_u_list)) / float(max(1, len(h_roll_u_list)))
            if h_roll_u_list is not None
            else float(h_roll_eff)
        )
        gamma_stat = (
            float(sum(gamma_u_list)) / float(max(1, len(gamma_u_list)))
            if gamma_u_list is not None
            else float(gamma_eff)
        )
        stats: dict[str, Any] = {
            "mean_orig_q": float(stat_vals[0]),
            "mean_best_q": float(stat_vals[1]),
            "mean_improvement": float(stat_vals[2]),
            "improved_frac": float(stat_vals[3]),
            "tie_frac": float(stat_vals[4]),
            "orig_surv_frac": float(stat_vals[5]),
            "best_surv_frac": float(stat_vals[6]),
            "mean_confidence": float(stat_vals[7]),
            "mean_belief_entropy": float(stat_vals[8]),
            "hold_win_frac": float(stat_vals[9]),
            "hold_1step_win_frac": float(stat_vals[10]),
            "cand_win_by_kind": cand_win_by_kind,
            "cand_win_counts_by_kind": cand_win_counts_by_kind,
            "n_belief_worlds": float(w_cnt),
            "n_candidates": float(K),
            "cem_rounds": float(cem_rounds),
            "h_roll_eff": float(h_roll_stat),
            "h_diff_eff": float(h_diff_eff),
            "gamma_eff": float(gamma_stat),
            "is_long_delay": float(1.0 if is_long_delay else 0.0),
            "plan_len": float(L_plan),
            "mean_chunk_len": float(mean_chunk_len),
            "tier0_calm_frac": float(tier0_calm_frac),
            "tier1_fast_frac": float(tier1_fast_frac),
            "tier2_narrow_frac": float(int(ev.get("n_narrowed_units", 0))) / float(max(1, b)),
            "dead_early_exit_ticks": float(int(ev.get("dead_early_exit_ticks", 0))),
            "n_split_buckets": float(int(ev.get("n_split_buckets", 1))),
        }

        return ForkSearchResult(
            cand_actions_t0=cand_actions_t0.to(dtype=torch.float32),
            cand_macro=cand_macro.to(dtype=torch.float32),
            cand_q=cand_q_64.to(dtype=torch.float32),
            cand_rollout_cost=cand_rc_64.to(dtype=torch.float32),
            cand_tail_value=cand_tv_64.to(dtype=torch.float32),
            cand_survived=cand_surv,
            cand_survival_ticks=cand_sticks,
            cand_weights=cand_weights.to(dtype=torch.float32),
            sample_confidence=sample_confidence.to(dtype=torch.float32),
            best_idx=best_idx,
            best_action=best_action.to(dtype=torch.float32),
            orig_q=orig_q_64.to(dtype=torch.float32),
            best_q=best_q_64.to(dtype=torch.float32),
            improvement_over_orig=improvement_64.to(dtype=torch.float32),
            target_value=target_value_64.to(dtype=torch.float32),
            elite_macro=elite_macro.to(dtype=torch.float32),
            belief_weights=belief_weights.to(device=dev, dtype=torch.float32),
            belief_entropy=belief_entropy.to(device=dev, dtype=torch.float32),
            cand_kinds=cand_kinds,
            stats=stats,
            best_plan=best_plan_out,
            chunk_obs_v2=chunk_obs_v2_out,
            chunk_actions=chunk_actions_out,
            chunk_auth_mask=chunk_auth_mask_out,
            chunk_value_targets=chunk_value_targets_out,
            chunk_valid_mask=chunk_valid_mask_out,
        )
    finally:
        policy.train(was_training)
