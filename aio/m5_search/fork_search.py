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

from dataclasses import dataclass, replace as dc_replace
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
from hflash.core.types import (
    BIG,
    FAULT_SLEW_DEGRADE,
    L_FAIL,
    CapSpec,
    FaultSpec,
    ProcessBatch,
    SimState,
)

SHOCK_Y_STEP: int = 0
SHOCK_CLIP_OR_SLIP: int = 1
SHOCK_AUTH_FLIP: int = 2
SHOCK_SP_REV: int = 3
SHOCK_WAKE_Y_STEP: int = 4
SHOCK_WAKE_SP_STEP: int = 5
SHOCK_KIND_NAMES: tuple[str, ...] = (
    "y_step",
    "clip_or_slip",
    "auth_flip",
    "sp_rev",
    "wake_y_step",
    "wake_sp_step",
)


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
    persist_revise_distill: bool = False
    persist_chunk_len: int = 6
    persist_long_delay_chunk_len: int = 10
    persist_midpoint_check: bool = True
    revise_counterfactual_prob: float = 1.0
    wakeup_counterfactual_prob: float = 0.0
    revise_tail_len: int = 3
    handback_consistent_eval: bool = False
    handback_t0_trip_veto: bool = True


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
    rev_obs_v2: Optional[list[ObsV2Step]] = None         # list of L_R_max ObsV2Step (tau=1..L_R_max)
    rev_actions: Optional[torch.Tensor] = None           # (B, M_R_max, M) float32 or None
    rev_auth_mask: Optional[torch.Tensor] = None         # (B, M_R_max, M) bool or None
    rev_valid_mask: Optional[torch.Tensor] = None        # (B, M_R_max) bool or None
    rev_shock_tau: Optional[torch.Tensor] = None         # (B,) long (0 if absent, else tau_s in {1, 2})
    rev_shock_kind: Optional[torch.Tensor] = None        # (B,) long (0..3: Branch R; 4..5: Branch W)
    rev_confidence: Optional[torch.Tensor] = None        # (B,) float32 (0.0 if absent, else [0.1, 1.0])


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


def _make_antipodal_blind_probes(
    a_orig: torch.Tensor,
    auth_mask: torch.Tensor,
    obs_fork: Mapping[str, Any],
    *,
    n_pairs: int,
    macro_len: int,
    plan_len: int,
    search_seed: int,
    fork_tick: int,
    device: torch.device,
    use_fp64_clip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `n_pairs` exact paired antipodal `exec_len=1` blind probes `(a_orig + d_p, a_orig - d_p)`.

    Strictly Art. 3 blind-invariant (depends ONLY on public `a_orig`, `auth_mask`, `obs_fork`,
    `search_seed`, `fork_tick`, ZERO hidden-plant or teacher leakage). Returns tensors of shape
    `(B, 2 * n_pairs, ...)` ordered as `(pos_0, neg_0, pos_1, neg_1, ...)`.
    """
    b, m = a_orig.shape
    np_pairs = max(0, int(n_pairs))
    n_tot = 2 * np_pairs
    L = max(1, int(macro_len))
    L_plan = max(L, int(plan_len))
    if np_pairs == 0:
        return (
            torch.zeros((b, 0, L, m), device=device, dtype=torch.float32),
            torch.zeros((b, 0, L_plan, m), device=device, dtype=torch.float32),
            torch.zeros((b, 0, L_plan), device=device, dtype=torch.float32),
            torch.ones((b, 0), device=device, dtype=torch.long),
        )

    auth_b = auth_mask.to(device=device, dtype=torch.bool)
    auth_f = auth_b.to(dtype=torch.float32)
    gen_seed = ((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176) ^ 0x5A17190D) & 0x7FFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(gen_seed)

    col_sgn = (torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0).to(device=device)
    perm_key = torch.rand((b, m), generator=gen, device="cpu").to(device=device) + (1.0 - auth_f) * 10.0
    order_m = torch.argsort(perm_key, dim=-1)
    rank_w = torch.empty_like(order_m)
    rank_w.scatter_(-1, order_m, torch.arange(m, device=device, dtype=torch.long)[None, :].expand(b, m))
    n_w = auth_b.to(dtype=torch.long).sum(dim=-1)

    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [-1.0, 1.0, 1.0, -1.0],
        ],
        device=device,
        dtype=torch.float32,
    )
    pair_mags = (0.14, 0.22, 0.30, 0.18, 0.26, 0.34)
    rank_mod4 = rank_w % 4

    cands_list: list[torch.Tensor] = []
    for p_i in range(np_pairs):
        row_h = h4[p_i % 4][rank_mod4]
        if (p_i % 4) == 1:
            row_h = torch.where((n_w == 1)[:, None], -row_h, row_h)
        elif (p_i % 4) == 2:
            row_h = torch.where((n_w == 2)[:, None], -row_h, row_h)
        elif (p_i % 4) == 3:
            row_h = torch.where((n_w == 1)[:, None], -row_h, row_h)
        mag_p = pair_mags[p_i % len(pair_mags)]
        delta_p = mag_p * row_h * col_sgn * auth_f
        cands_list.append((a_orig + delta_p).clamp(-1.0, 1.0) * auth_f)
        cands_list.append((a_orig - delta_p).clamp(-1.0, 1.0) * auth_f)

    t0_stack = _clip_candidates_at_t0(
        obs_fork, torch.stack(cands_list, dim=1), device=device, use_fp64=use_fp64_clip
    ) * auth_f[:, None, :]

    probe_macro = torch.zeros((b, n_tot, L, m), device=device, dtype=torch.float32)
    probe_macro[:, :, 0, :] = t0_stack
    probe_plan = torch.zeros((b, n_tot, L_plan, m), device=device, dtype=torch.float32)
    probe_plan[:, :, 0, :] = t0_stack
    probe_blend = torch.zeros((b, n_tot, L_plan), device=device, dtype=torch.float32)
    probe_blend[:, :, 0] = 1.0
    probe_exec = torch.ones((b, n_tot), device=device, dtype=torch.long)
    return probe_macro.contiguous(), probe_plan.contiguous(), probe_blend.contiguous(), probe_exec.contiguous()


def _propose_handback_candidates(
    *,
    a_orig: torch.Tensor,
    obs_fork: Mapping[str, Any],
    obs_v2_fork: ObsV2Step,
    prior: torch.Tensor,
    auth_mask: torch.Tensor,
    cfg: SearchConfig,
    blind_ent_gate: torch.Tensor,
    m_target_t: torch.Tensor,
    use_pr_distill: bool,
    teacher_act_0: Optional[torch.Tensor] = None,
    teacher_plan: Optional[torch.Tensor] = None,
    tea_valid_b: Optional[torch.Tensor] = None,
    elite_macro_prev: Optional[torch.Tensor] = None,
    search_seed: int = 0,
    fork_tick: int = 0,
    plan_len: Optional[int] = None,
    compact_domain: Optional[Literal["lin_unwired", "lin_wired", "ndiff"]] = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    tuple[str, ...],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[int, int]],
    list[int],
]:
    """Build handback-consistent Tier-1 (`exec_len=1`) + Tier-2 (`exec_len<=M_P`) candidate bank.

    Returns:
      `(cand_macro, cand_exec_len, cand_kinds, cand_plan, cand_blend,
        cand_tier, cand_valid_init, cand_blind_safe, antipodal_pairs, tier2_lead_lag_slots)`
    """
    dev = a_orig.device
    b, m = a_orig.shape
    use_compact = bool(getattr(cfg, "compact_candidate_bank", False))
    K_req = max(2, int(cfg.n_candidates))
    if use_compact:
        dom_eff = compact_domain if compact_domain is not None else "ndiff"
        k_cap = 12 if dom_eff == "lin_unwired" else (14 if dom_eff == "lin_wired" else 16)
        K = max(6, min(K_req, k_cap)) if K_req >= 6 else K_req
    else:
        K = K_req

    L = max(1, int(cfg.macro_len))
    m_cap_max = max(1, int(m_target_t.amax().item()))
    L_tea_in = int(teacher_plan.shape[1]) if (teacher_plan is not None and teacher_plan.ndim == 3) else 0
    L_plan = max(L, m_cap_max, int(plan_len) if plan_len is not None else 1)
    delta = float(cfg.delta_scale)
    fine_delta = max(0.03, 0.25 * delta)
    mid_delta = max(0.06, 0.50 * delta)
    full_delta = max(0.12, delta)
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    auth_f = auth_mask.to(device=dev, dtype=torch.float32)
    blind_b = blind_ent_gate.to(device=dev, dtype=torch.bool).reshape(b)

    # Strict Art. 3 Quarantine: ZERO teacher data may ever touch a blind unit!
    if teacher_act_0 is not None and tea_valid_b is not None:
        tea_ok = tea_valid_b.to(device=dev, dtype=torch.bool).reshape(b) & (~blind_b)
        a_tea0_clean = (
            teacher_act_0.detach()
            .to(device=dev, dtype=torch.float32)
            .nan_to_num(0.0, 0.0, 0.0)
            .clamp(-1.0, 1.0)
        )
        _, a_tea0_clip = compute_public_write_auth_and_clip(
            obs_fork, a_tea0_clean, device=dev, unbatched=False, use_fp64=use_fp64_clip
        )
        a_tea0_use = torch.where(tea_ok[:, None], a_tea0_clip, torch.zeros_like(a_orig))
    else:
        tea_ok = torch.zeros((b,), device=dev, dtype=torch.bool)
        a_tea0_use = torch.zeros_like(a_orig)

    has_tplan_tensor = (teacher_plan is not None) and (L_tea_in > 0)
    if has_tplan_tensor:
        assert teacher_plan is not None
        tplan_clean = (
            teacher_plan.detach()
            .to(device=dev, dtype=torch.float32)
            .nan_to_num(0.0, 0.0, 0.0)
            .clamp(-1.0, 1.0)
        )
        _, tp0_clip = compute_public_write_auth_and_clip(
            obs_fork, tplan_clean[:, 0, :], device=dev, unbatched=False, use_fp64=use_fp64_clip
        )
        tplan_padded = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
        copy_tp = min(L_plan, L_tea_in)
        tplan_padded[:, :copy_tp, :] = tplan_clean[:, :copy_tp, :]
        tplan_padded[:, 0, :] = tp0_clip
        tplan_padded = torch.where(tea_ok[:, None, None], tplan_padded, torch.zeros_like(tplan_padded))
        tplan_exec_b = torch.minimum(
            m_target_t,
            torch.full((b,), copy_tp, device=dev, dtype=torch.long),
        ).clamp_min(1)
    else:
        tplan_padded = None
        tplan_exec_b = torch.ones((b,), device=dev, dtype=torch.long)

    allow_tier2_u = (~blind_b) & torch.full((b,), bool(use_pr_distill), device=dev, dtype=torch.bool)
    ones_b = torch.ones((b,), device=dev, dtype=torch.long)
    true_b = torch.ones((b,), device=dev, dtype=torch.bool)
    false_b = torch.zeros((b,), device=dev, dtype=torch.bool)

    gen_seed = ((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176) ^ 0x48414E44) & 0x7FFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(gen_seed)

    # Public direction & rail geometry (purely public obs, zero teacher/plant leakage)
    dir_pub = _public_direction_hint(obs_v2_fork, prior, a_orig, auth_f, gen, dev)
    z_rail = _public_mv_rail_fraction(obs_fork, dev)
    inward_0 = torch.where(
        z_rail < 0.05,
        torch.full_like(a_orig, delta),
        torch.where(z_rail > 0.95, torch.full_like(a_orig, -delta), -0.5 * a_orig),
    ) * auth_f
    decel_0 = (0.5 * a_orig).clamp(-1.0, 1.0) * auth_f

    # Reserve Tier-2 slots at the end of the candidate bank (masked False on ~allow_tier2_u!)
    tier2_specs: list[str] = []
    if K >= 8:
        tier2_specs.append("hold_prefix")
        if has_tplan_tensor and (K >= 9 or (K == 8)):
            tier2_specs.append("teacher_prefix")
        if K >= 11:
            tier2_specs.append("lead_lag_prefix_pb")
        if K >= 13:
            tier2_specs.append("lead_lag_prefix_sp")
        if K >= 16 and not has_tplan_tensor:
            tier2_specs.append("lead_lag_prefix_rp")
    elif K >= 7 and has_tplan_tensor:
        tier2_specs.append("teacher_prefix")

    n_tier2 = len(tier2_specs)
    n_tier1 = max(2, K - n_tier2)
    n_tier2 = K - n_tier1
    tier2_specs = tier2_specs[:n_tier2]

    # Pre-generate paired antipodal blind probes for ALL non-neutral Tier-1 slots on blind units!
    # Neutral slots are {0: student, 1: hold_1step, 4: decel_1step, 5: inward_1step}.
    # Paired slots are (2, 3), and then pairs starting at 6: (6, 7), (8, 9), ...
    n_pairs_needed = 1 + max(0, (n_tier1 - 6) // 2)
    bp_macro, bp_plan, bp_blend, bp_exec = _make_antipodal_blind_probes(
        a_orig,
        auth_mask,
        obs_fork,
        n_pairs=max(1, n_pairs_needed),
        macro_len=L,
        plan_len=L_plan,
        search_seed=search_seed,
        fork_tick=fork_tick,
        device=dev,
        use_fp64_clip=use_fp64_clip,
    )

    plans: list[torch.Tensor] = []      # each (B, L_plan, M)
    blends: list[torch.Tensor] = []     # each (B, L_plan)
    exec_lens: list[torch.Tensor] = []  # each (B,) long
    kinds: list[str] = []
    tiers: list[int] = []               # 1 or 2
    valids: list[torch.Tensor] = []     # each (B,) bool
    blind_safes: list[torch.Tensor] = []  # each (B,) bool (neutral or paired antipodal)
    antipodal_pairs: list[tuple[int, int]] = []
    tier2_ll_slots: list[int] = []

    def _add_tier1(
        act_t0: torch.Tensor,
        kind: str,
        *,
        is_student: bool = False,
        valid_u: Optional[torch.Tensor] = None,
        blind_safe_u: Optional[torch.Tensor] = None,
    ) -> int:
        p = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
        p[:, 0, :] = act_t0
        bl = torch.zeros((b, L_plan), device=dev, dtype=torch.float32)
        if not is_student:
            bl[:, 0] = 1.0
        idx_out = len(plans)
        plans.append(p)
        blends.append(bl)
        exec_lens.append(ones_b)
        kinds.append(kind)
        tiers.append(1)
        valids.append(true_b if valid_u is None else valid_u)
        blind_safes.append(true_b if blind_safe_u is None else blind_safe_u)
        return idx_out

    # k = 0: student (a_orig, exec_len = 1, blend = 0.0 -> pure pi_theta)
    _add_tier1(a_orig, "student", is_student=True, valid_u=true_b, blind_safe_u=true_b)

    # k = 1: hold_1step (0.0 at tau=0, exec_len = 1 -> hand back to pi_theta at tau=1)
    if n_tier1 > 1:
        _add_tier1(torch.zeros_like(a_orig), "hold_1step", valid_u=true_b, blind_safe_u=true_b)

    # k = 2: teacher_t0 (strictly on tea_ok & ~blind_b; fallback prior/decel on ~tea_ok & ~blind_b;
    #        antipodal pair 0 '+' on blind_b)
    if n_tier1 > 2:
        fb_k2 = torch.where(
            dir_pub.abs().amax(dim=-1, keepdim=True) > 1e-4,
            (a_orig + dir_pub * mid_delta).clamp(-1.0, 1.0) * auth_f,
            decel_0,
        )
        non_blind_k2 = torch.where(tea_ok[:, None], a_tea0_use, fb_k2)
        act_k2 = torch.where(blind_b[:, None], bp_plan[:, 0, 0, :], non_blind_k2)
        _add_tier1(act_k2, "teacher_t0", valid_u=true_b, blind_safe_u=blind_b)

    # k = 3: teacher_half_t0 (0.5*(a_orig + a_tea0) on tea_ok & ~blind_b; antipodal pair 0 '-' on blind_b)
    if n_tier1 > 3:
        half_tea = (0.5 * (a_orig + a_tea0_use)).clamp(-1.0, 1.0) * auth_f
        fb_k3 = torch.where(
            dir_pub.abs().amax(dim=-1, keepdim=True) > 1e-4,
            (a_orig - dir_pub * fine_delta).clamp(-1.0, 1.0) * auth_f,
            (0.25 * a_orig).clamp(-1.0, 1.0) * auth_f,
        )
        non_blind_k3 = torch.where(tea_ok[:, None], half_tea, fb_k3)
        act_k3 = torch.where(blind_b[:, None], bp_plan[:, 1, 0, :], non_blind_k3)
        _add_tier1(act_k3, "teacher_half_t0", valid_u=true_b, blind_safe_u=blind_b)
        antipodal_pairs.append((2, 3))

    # k = 4: decel_1step (neutral, blind-safe!)
    if n_tier1 > 4:
        _add_tier1(decel_0, "decel_1step", valid_u=true_b, blind_safe_u=true_b)

    # k = 5: inward_1step (neutral, blind-safe!)
    if n_tier1 > 5:
        _add_tier1(inward_0, "inward_1step", valid_u=true_b, blind_safe_u=true_b)

    # Remaining Tier-1 slots (6 .. n_tier1 - 1): strong 1-step candidates on non-blind,
    # strictly paired antipodal probes on blind_b (and mask any unpaired odd tail slot False on blind_b)!
    rem_t1 = max(0, n_tier1 - len(plans))
    if rem_t1 > 0:
        ar_b_u = torch.arange(b, device=dev, dtype=torch.long)
        rot_off = int((int(search_seed) + int(fork_tick) * 7) % max(1, m))
        mv_urg = _compute_public_mv_urgency(obs_v2_fork, prior, auth_mask, dev)
        mv_star = torch.argmax(mv_urg, dim=-1)
        urg_star = mv_urg[ar_b_u, mv_star]
        rr_mv0 = torch.full((b,), rot_off, device=dev, dtype=torch.long)
        mv_j_b = torch.where((~blind_b) & (urg_star > 1e-6), mv_star, rr_mv0)
        d_mv = dir_pub[ar_b_u, mv_j_b]
        sgn_u = torch.where(d_mv.abs() > 0.5, d_mv, torch.ones((b,), device=dev))

        a_urg_pos = a_orig.clone()
        a_urg_pos[ar_b_u, mv_j_b] = (
            a_urg_pos[ar_b_u, mv_j_b] + mid_delta * sgn_u * auth_f[ar_b_u, mv_j_b]
        ).clamp(-1.0, 1.0)
        a_urg_neg = a_orig.clone()
        a_urg_neg[ar_b_u, mv_j_b] = (
            a_urg_neg[ar_b_u, mv_j_b] - mid_delta * sgn_u * auth_f[ar_b_u, mv_j_b]
        ).clamp(-1.0, 1.0)

        probe_sgn = (torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0).to(dev)
        a_sp_pos = (a_orig + 0.12 * probe_sgn).clamp(-1.0, 1.0) * auth_f
        a_sp_neg = (a_orig - 0.12 * probe_sgn).clamp(-1.0, 1.0) * auth_f

        a_ps_pos = (a_orig + dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f
        a_ps_neg = (a_orig - dir_pub * mid_delta).clamp(-1.0, 1.0) * auth_f

        eps_j_all = torch.randn((b, max(4, rem_t1), m), generator=gen, device="cpu").to(dev)
        a_jf = (a_orig + eps_j_all[:, 0] * fine_delta * auth_f).clamp(-1.0, 1.0) * auth_f
        a_jm = (a_orig + eps_j_all[:, 1] * mid_delta * auth_f).clamp(-1.0, 1.0) * auth_f
        a_jw = (a_orig + eps_j_all[:, 2] * full_delta * auth_f).clamp(-1.0, 1.0) * auth_f

        if elite_macro_prev is not None and elite_macro_prev.shape == (b, L, m):
            a_el = elite_macro_prev.to(device=dev, dtype=torch.float32)[:, 0, :].clamp(-1.0, 1.0) * auth_f
            lbl_el = "elite_reuse_1step"
        else:
            a_el = (a_orig + dir_pub * 0.30).clamp(-1.0, 1.0) * auth_f
            lbl_el = "prior_shift_wide_1step"

        t1_pool: list[tuple[torch.Tensor, str]] = [
            (a_sp_pos, "small_probe"),
            (a_sp_neg, "small_probe_neg"),
            (a_urg_pos * auth_f, "urgency_coord_pos"),
            (a_urg_neg * auth_f, "urgency_coord_neg"),
            (a_ps_pos, "prior_shift_1step"),
            (a_jf, "joint_shift_fine_1step"),
            (a_ps_neg, "prior_shift_neg_1step"),
            (a_jm, "joint_shift_mid_1step"),
            (a_el, lbl_el),
            (a_jw, "joint_shift_wide_1step"),
        ]
        for extra_i in range(max(0, rem_t1 - len(t1_pool))):
            sc_e = fine_delta if (extra_i % 2 == 0) else mid_delta
            ep_idx = min(eps_j_all.shape[1] - 1, 3 + extra_i)
            a_ex = (a_orig + eps_j_all[:, ep_idx] * sc_e * auth_f).clamp(-1.0, 1.0) * auth_f
            t1_pool.append((a_ex, f"joint_shift_extra_{extra_i + 1}"))

        pair_cursor = 1  # pair 0 was used in slots (2, 3)
        n_full_pairs = rem_t1 // 2
        for pi_loc in range(n_full_pairs):
            a_nb_0, k_nb_0 = t1_pool[2 * pi_loc]
            a_nb_1, k_nb_1 = t1_pool[2 * pi_loc + 1]
            bp_idx_0 = 2 * pair_cursor
            bp_idx_1 = 2 * pair_cursor + 1
            pair_cursor += 1
            act_0 = torch.where(blind_b[:, None], bp_plan[:, bp_idx_0, 0, :], a_nb_0)
            act_1 = torch.where(blind_b[:, None], bp_plan[:, bp_idx_1, 0, :], a_nb_1)
            s0 = _add_tier1(act_0, k_nb_0, valid_u=true_b, blind_safe_u=blind_b)
            s1 = _add_tier1(act_1, k_nb_1, valid_u=true_b, blind_safe_u=blind_b)
            antipodal_pairs.append((s0, s1))

        if rem_t1 % 2 == 1:
            a_nb_last, k_nb_last = t1_pool[2 * n_full_pairs]
            # Odd leftover slot has no antipodal twin -> mark invalid & non-blind-safe on blind_b!
            _add_tier1(a_nb_last, k_nb_last, valid_u=(~blind_b), blind_safe_u=false_b)

    # Tier-2 slots (`exec_len = M_c <= M_P`, hands back to pi_theta on [M_c, H_roll) —
    # strictly masked False whenever `not persist_revise_distill` OR `blind_ent_gate`!)
    for t2_kind in tier2_specs:
        p2 = torch.zeros((b, L_plan, m), device=dev, dtype=torch.float32)
        bl2 = torch.zeros((b, L_plan), device=dev, dtype=torch.float32)
        idx_t2 = len(plans)
        if t2_kind == "hold_prefix":
            bl2[:, :m_cap_max] = 1.0
            ex2 = m_target_t.clone()
            val2 = allow_tier2_u
            lbl2 = "hold_prefix"
        elif t2_kind == "teacher_prefix" and tplan_padded is not None:
            p2 = tplan_padded.clone()
            bl2[:, :m_cap_max] = 1.0
            ex2 = tplan_exec_b.clone()
            val2 = allow_tier2_u & tea_ok
            lbl2 = "teacher_prefix"
        else:
            p1_ll = max(1, m_cap_max // 3)
            p2_ll = max(p1_ll + 1, (2 * m_cap_max) // 3) if m_cap_max >= 3 else m_cap_max
            p_half_ll = max(1, m_cap_max // 2)
            if t2_kind == "lead_lag_prefix_pb":
                p2[:, :p1_ll, :] = ((a_orig + dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                if p2_ll > p1_ll:
                    p2[:, p1_ll:p2_ll, :] = ((a_orig - 0.5 * dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                lbl2 = "lead_lag_prefix_pb"
            elif t2_kind == "lead_lag_prefix_sp":
                p2[:, :p_half_ll, :] = ((a_orig + dir_pub * mid_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                lbl2 = "lead_lag_prefix_sp"
            else:
                p2[:, :p1_ll, :] = ((a_orig - dir_pub * full_delta).clamp(-1.0, 1.0) * auth_f)[:, None, :]
                lbl2 = "lead_lag_prefix_rp"
            bl2[:, :m_cap_max] = 1.0
            ex2 = m_target_t.clone()
            val2 = allow_tier2_u
            tier2_ll_slots.append(idx_t2)

        plans.append(p2)
        blends.append(bl2)
        exec_lens.append(torch.where(val2, ex2.clamp(min=1, max=m_cap_max), ones_b))
        kinds.append(lbl2)
        tiers.append(2)
        valids.append(val2)
        blind_safes.append(false_b)

    cand_plan = torch.stack(plans, dim=1)          # (B, K, L_plan, M)
    cand_blend = torch.stack(blends, dim=1)        # (B, K, L_plan)
    cand_exec_len = torch.stack(exec_lens, dim=1)  # (B, K)
    cand_tier = torch.tensor(tiers, device=dev, dtype=torch.long)  # (K,)
    cand_valid_init = torch.stack(valids, dim=1)   # (B, K) bool
    cand_blind_safe = torch.stack(blind_safes, dim=1)  # (B, K) bool

    # Strictly clip offset=0 across all candidates (preserving slot 0 == exact a_orig)
    cand_plan[:, :, 0, :] = _clip_candidates_at_t0(
        obs_fork, cand_plan[:, :, 0, :], device=dev, use_fp64=use_fp64_clip
    )
    cand_plan[:, 0, 0, :] = a_orig
    cand_plan = (cand_plan.clamp(-1.0, 1.0) * auth_f[:, None, None, :]).contiguous()

    cand_macro = torch.zeros((b, len(plans), L, m), device=dev, dtype=torch.float32)
    copy_m = min(L, L_plan)
    cand_macro[:, :, :copy_m, :] = cand_plan[:, :, :copy_m, :]
    cand_macro = cand_macro.contiguous()

    return (
        cand_macro,
        cand_exec_len.contiguous(),
        tuple(kinds),
        cand_plan,
        cand_blend.contiguous(),
        cand_tier,
        cand_valid_init.contiguous(),
        cand_blind_safe.contiguous(),
        antipodal_pairs,
        tier2_ll_slots,
    )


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
      `in_flight_u < 0.02 & max_err_u < 0.25 & max_dy_u < 0.10 & max_viol_u == 0
       & near_rail_u < 0.5 & pi_active_u < 0.05 & ~is_blind_u & ~diff_active_u`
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

    # 2. max_err_u, max_dy_u & max_viol_u over active controlled CVs
    err_abs = obs_v2_fork.err_eff.to(device=device, dtype=torch.float32).abs()
    max_err_u = torch.where(cv_ctrl, err_abs, zero_cv).amax(dim=-1)
    dy_abs = obs_v2_fork.dy_innov.to(device=device, dtype=torch.float32).abs()
    max_dy_u = torch.where(cv_ctrl, dy_abs, zero_cv).amax(dim=-1)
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
        & (max_dy_u < 0.10)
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
    #   - Single-Pass In-Place Horizon Compaction (eliminates 2x GPU serial launch overhead
    #     of 2-pass buckets while matching minimum env-ticks & 100% bit-exact parity!)
    #   - Pure Open-Loop Branch Skip (skips redundant step_act/obs_v2 on always-hold/plan
    #     branches when use_bootstrap=False; 100% bit-exact!)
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
    # Preserve telemetry count of distinct fast/slow horizon tiers while executing in ONE compacted pass
    # whenever possible (only splitting if a non-Tier-2 long unit overlaps past a Tier-2 unit's checkpoint).
    n_split_buckets = len(raw_buckets)
    if bool(enable_tier2_narrowing) and (k_cnt > 5) and any(t2_ok_u):
        min_t2_cp = min(h_cp_u[u] for u in range(b) if t2_ok_u[u])
        inelig_overlap = [u for u in range(b) if (not t2_ok_u[u]) and (h_roll_list[u] > min_t2_cp)]
        if inelig_overlap:
            rest_u = [u for u in range(b) if u not in set(inelig_overlap)]
            final_buckets: list[list[int]] = [inelig_overlap, rest_u] if rest_u else [inelig_overlap]
            n_split_buckets = max(n_split_buckets, len(final_buckets))
        else:
            final_buckets = [list(range(b))]
    else:
        final_buckets = [list(range(b))]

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

    def _build_pol_mask_map(
        cur_c_n: int,
        cur_h_sub: int,
        cur_exec_c: torch.Tensor,
        cur_h_branch: torch.Tensor,
        cur_blend_c: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Identify policy-requiring branches when `not use_bootstrap` & unified plans are active (100% bit-exact)."""
        if (not use_unified_plan) or use_bootstrap or (cur_blend_c is None) or cur_c_n <= 0:
            return None, None
        if cur_h_sub > L_plan and (not use_fhh):
            return None, None
        l_chk = min(L_plan, cur_h_sub)
        all_b1 = (cur_blend_c[:, :l_chk] >= 1.0).all(dim=1)
        always_ol = (cur_exec_c >= cur_h_branch) & all_b1
        need_pol = ~always_ol
        n_pol = int(need_pol.sum().item())
        if n_pol == cur_c_n:
            return None, None
        p_idx = torch.nonzero(need_pol, as_tuple=False).squeeze(-1)
        f2p = torch.full((cur_c_n,), -1, device=device, dtype=torch.long)
        if n_pol > 0:
            f2p[p_idx] = torch.arange(n_pol, device=device, dtype=torch.long)
        return p_idx, f2p

    for grp in final_buckets:
        if not grp:
            continue
        chunk_units = max(1, int(max_parallel_envs) // max(1, w * k_cnt))
        for u_start in range(0, len(grp), chunk_units):
            u_chunk = grp[u_start : u_start + chunk_units]
            active_u = list(u_chunk)
            b_u = len(active_u)
            k_cur = k_cnt
            c_n = b_u * w * k_cur
            h_sub = max(h_roll_list[u] for u in active_u)
            u_chunk_dev = torch.tensor(active_u, device=device, dtype=torch.long)
            u_chunk_sim = torch.tensor(active_u, device=sim_dev, dtype=torch.long)
            is_full_identity = (b_u == b) and (active_u == list(range(b)))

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

            h_u_chunk_t = torch.tensor([h_roll_list[u] for u in active_u], device=device, dtype=torch.long)
            g_u_chunk_t = torch.tensor([gamma_list[u] for u in active_u], device=device, dtype=torch.float64)
            h_branch = h_u_chunk_t.repeat_interleave(w * k_cnt)  # (c_n,) long
            gamma_c = g_u_chunk_t.repeat_interleave(w * k_cnt)   # (c_n,) float64
            uniform_h = bool(min(h_roll_list[u] for u in active_u) == h_sub)
            compact_offsets = {h_roll_list[u] for u in active_u if h_roll_list[u] < h_sub}

            pol_idx_dev, full_to_pol = _build_pol_mask_map(c_n, h_sub, exec_c, h_branch, blend_c)
            if offset0_cache is None:
                if pol_idx_dev is None:
                    obs_st = _select_obs_v2_state(obs_state, b_idx_dev)
                    m5_st = _select_m5_state(m5_state, b_idx_dev)
                elif int(pol_idx_dev.numel()) > 0:
                    pol_b_idx = b_idx_dev[pol_idx_dev]
                    obs_st = _select_obs_v2_state(obs_state, pol_b_idx)
                    m5_st = _select_m5_state(m5_state, pol_b_idx)
                else:
                    obs_st = None
                    m5_st = None
            else:
                obs_st = None
                m5_st = None

            do_tier2 = bool(enable_tier2_narrowing) and (k_cnt > 5) and all(t2_ok_u[u] for u in active_u)
            h_cp_sub = max(h_cp_u[u] for u in active_u) if do_tier2 else h_sub
            if do_tier2 and not (
                h_cp_sub < h_sub
                and (h_sub - h_cp_sub) >= 24
                and all(h_cp_sub >= h_np_list[u] for u in active_u)
                and (w * k_cnt <= int(max_parallel_envs))
            ):
                do_tier2 = False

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

            def _write_out_subset(
                out_u_dev: torch.Tensor,
                b_out: int,
                rc_s: torch.Tensor,
                vt_s: torch.Tensor,
                vr_s: torch.Tensor,
                sv_s: torch.Tensor,
                fl_s: torch.Tensor,
                st_s: torch.Tensor,
                pos_sel: Optional[torch.Tensor] = None,
            ) -> None:
                if (
                    narrowed
                    and surv_k_chunk is not None
                    and cp_rc_saved is not None
                    and cp_surv_saved is not None
                    and cp_fail_saved is not None
                    and cp_sticks_saved is not None
                ):
                    sk_loc = surv_k_chunk if pos_sel is None else surv_k_chunk[pos_sel]
                    k_sv = int(sk_loc.shape[1])
                    sc_i = sk_loc[:, None, :].expand(b_out, w, k_sv)
                    rc_u_o = (cp_rc_saved if pos_sel is None else cp_rc_saved[pos_sel]).clone()
                    tv_u_o = torch.zeros((b_out, w, k_cnt), device=device, dtype=torch.float64)
                    tr_u_o = torch.zeros((b_out, w, k_cnt), device=device, dtype=torch.float64)
                    sv_u_o = (cp_surv_saved if pos_sel is None else cp_surv_saved[pos_sel]).clone()
                    fl_u_o = (cp_fail_saved if pos_sel is None else cp_fail_saved[pos_sel]).clone()
                    st_u_o = (cp_sticks_saved if pos_sel is None else cp_sticks_saved[pos_sel]).clone()
                    rc_u_o.scatter_(2, sc_i, rc_s.view(b_out, w, k_sv))
                    tv_u_o.scatter_(2, sc_i, vt_s.view(b_out, w, k_sv))
                    tr_u_o.scatter_(2, sc_i, vr_s.view(b_out, w, k_sv))
                    sv_u_o.scatter_(2, sc_i, sv_s.view(b_out, w, k_sv))
                    fl_u_o.scatter_(2, sc_i, fl_s.view(b_out, w, k_sv))
                    st_u_o.scatter_(2, sc_i, st_s.view(b_out, w, k_sv))
                    rc_3d[out_u_dev] = rc_u_o
                    tv_3d[out_u_dev] = tv_u_o
                    tr_3d[out_u_dev] = tr_u_o
                    surv_3d[out_u_dev] = sv_u_o
                    fail_3d[out_u_dev] = fl_u_o
                    sticks_3d[out_u_dev] = st_u_o
                    valid_cand_all[out_u_dev] = False
                    valid_cand_all[out_u_dev[:, None], sk_loc] = True
                    surv_k_out[out_u_dev, :k_sv] = sk_loc
                else:
                    rc_3d[out_u_dev] = rc_s.view(b_out, w, k_cnt)
                    tv_3d[out_u_dev] = vt_s.view(b_out, w, k_cnt)
                    tr_3d[out_u_dev] = vr_s.view(b_out, w, k_cnt)
                    surv_3d[out_u_dev] = sv_s.view(b_out, w, k_cnt)
                    fail_3d[out_u_dev] = fl_s.view(b_out, w, k_cnt)
                    sticks_3d[out_u_dev] = st_s.view(b_out, w, k_cnt)

            for offset in range(h_sub):
                # In-Place Horizon Compaction: harvest finished units at exact `offset == h_roll_u[u]`
                # and drop them from `batch_c / sim_st / obs_st / m5_st` with ZERO extra serial ticks!
                if offset in compact_offsets and active_u:
                    fin_pos = [i for i, u in enumerate(active_u) if h_roll_list[u] == offset]
                    if fin_pos:
                        keep_pos = [i for i, u in enumerate(active_u) if h_roll_list[u] > offset]
                        fin_pos_dev = torch.tensor(fin_pos, device=device, dtype=torch.long)
                        fin_u_dev = torch.tensor([active_u[i] for i in fin_pos], device=device, dtype=torch.long)
                        fin_flat_dev = (
                            fin_pos_dev[:, None] * (w * k_cur)
                            + torch.arange(w * k_cur, device=device, dtype=torch.long)[None, :]
                        ).reshape(-1)
                        fin_surv = ~(first_trip[fin_flat_dev] | first_fail[fin_flat_dev])
                        fin_vr = boot_v_raw[fin_flat_dev] if (use_bootstrap and boot_v_raw is not None) else zero_f64[fin_flat_dev]
                        fin_vt = boot_v_tail[fin_flat_dev] if (use_bootstrap and boot_v_tail is not None) else zero_f64[fin_flat_dev]
                        _write_out_subset(
                            fin_u_dev,
                            len(fin_pos),
                            rc[fin_flat_dev],
                            fin_vt,
                            fin_vr,
                            fin_surv,
                            first_fail[fin_flat_dev],
                            surv_ticks[fin_flat_dev],
                            pos_sel=fin_pos_dev if narrowed else None,
                        )
                        if not keep_pos:
                            active_u = []
                            b_u = 0
                            c_n = 0
                            break

                        keep_pos_dev = torch.tensor(keep_pos, device=device, dtype=torch.long)
                        keep_flat_dev = (
                            keep_pos_dev[:, None] * (w * k_cur)
                            + torch.arange(w * k_cur, device=device, dtype=torch.long)[None, :]
                        ).reshape(-1)
                        keep_flat_sim = keep_flat_dev.to(device=sim_dev, dtype=torch.long)

                        batch_c = batch_c.select_units(keep_flat_sim)
                        sim_st = sim_st.select_units(keep_flat_sim)
                        if pol_idx_dev is None:
                            if obs_st is not None:
                                obs_st = _select_obs_v2_state(obs_st, keep_flat_dev)
                            if m5_st is not None:
                                m5_st = _select_m5_state(m5_st, keep_flat_dev, keep_edge_proj=True)
                        else:
                            assert full_to_pol is not None
                            mapped_k = full_to_pol[keep_flat_dev]
                            k_pol_mask = mapped_k >= 0
                            n_pol_new = int(k_pol_mask.sum().item())
                            if n_pol_new > 0:
                                p_sel = mapped_k[k_pol_mask]
                                if obs_st is not None:
                                    obs_st = _select_obs_v2_state(obs_st, p_sel)
                                if m5_st is not None:
                                    m5_st = _select_m5_state(m5_st, p_sel, keep_edge_proj=True)
                                pol_idx_dev = torch.nonzero(k_pol_mask, as_tuple=False).squeeze(-1)
                                full_to_pol = torch.full((int(keep_flat_dev.numel()),), -1, device=device, dtype=torch.long)
                                full_to_pol[pol_idx_dev] = torch.arange(n_pol_new, device=device, dtype=torch.long)
                            else:
                                obs_st = None
                                m5_st = None
                                pol_idx_dev = torch.empty((0,), device=device, dtype=torch.long)
                                full_to_pol = torch.full((int(keep_flat_dev.numel()),), -1, device=device, dtype=torch.long)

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
                        if narrowed:
                            if surv_k_chunk is not None:
                                surv_k_chunk = surv_k_chunk[keep_pos_dev]
                            if cp_rc_saved is not None:
                                cp_rc_saved = cp_rc_saved[keep_pos_dev]
                            if cp_surv_saved is not None:
                                cp_surv_saved = cp_surv_saved[keep_pos_dev]
                            if cp_fail_saved is not None:
                                cp_fail_saved = cp_fail_saved[keep_pos_dev]
                            if cp_sticks_saved is not None:
                                cp_sticks_saved = cp_sticks_saved[keep_pos_dev]

                        active_u = [active_u[i] for i in keep_pos]
                        b_u = len(active_u)
                        u_chunk_dev = torch.tensor(active_u, device=device, dtype=torch.long)
                        c_n = int(keep_flat_dev.numel())
                        uniform_h = bool(min(h_roll_list[u] for u in active_u) == h_sub)
                        if (not narrowed) and (not do_tier2) and bool(enable_tier2_narrowing) and (k_cnt > 5) and all(t2_ok_u[u] for u in active_u):
                            cand_cp = max(h_cp_u[u] for u in active_u)
                            if (
                                cand_cp >= offset
                                and cand_cp < h_sub
                                and (h_sub - cand_cp) >= 24
                                and all(cand_cp >= h_np_list[u] for u in active_u)
                                and (w * k_cnt <= int(max_parallel_envs))
                            ):
                                do_tier2 = True
                                h_cp_sub = cand_cp

                # Tier 2 Post-`H_no_prune` Tail Narrowing at exact `offset == h_cp_sub`
                if do_tier2 and (not narrowed) and offset == h_cp_sub:
                    surv_cp_flat = ~(first_trip | first_fail)
                    cp_rc_saved = rc.view(b_u, w, k_cnt).clone()
                    cp_surv_saved = surv_cp_flat.view(b_u, w, k_cnt).clone()
                    cp_fail_saved = first_fail.view(b_u, w, k_cnt).clone()
                    cp_sticks_saved = surv_ticks.view(b_u, w, k_cnt).clone()

                    trip_pen_cp = (~surv_cp_flat).to(torch.float64) * (
                        float(L_FAIL) * (h_branch.to(torch.float64) - surv_ticks.to(torch.float64) + 1.0)
                    )
                    if use_bootstrap:
                        assert obs_st is not None and m5_st is not None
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
                    if pol_idx_dev is None:
                        assert obs_st is not None and m5_st is not None
                        obs_st = _select_obs_v2_state(obs_st, keep_flat_dev)
                        m5_st = _select_m5_state(m5_st, keep_flat_dev, keep_edge_proj=True)
                    else:
                        assert full_to_pol is not None
                        mapped_k = full_to_pol[keep_flat_dev]
                        k_pol_mask = mapped_k >= 0
                        n_pol_new = int(k_pol_mask.sum().item())
                        if n_pol_new > 0:
                            p_sel = mapped_k[k_pol_mask]
                            if obs_st is not None:
                                obs_st = _select_obs_v2_state(obs_st, p_sel)
                            if m5_st is not None:
                                m5_st = _select_m5_state(m5_st, p_sel, keep_edge_proj=True)
                            pol_idx_dev = torch.nonzero(k_pol_mask, as_tuple=False).squeeze(-1)
                            full_to_pol = torch.full((int(keep_flat_dev.numel()),), -1, device=device, dtype=torch.long)
                            full_to_pol[pol_idx_dev] = torch.arange(n_pol_new, device=device, dtype=torch.long)
                        else:
                            obs_st = None
                            m5_st = None
                            pol_idx_dev = torch.empty((0,), device=device, dtype=torch.long)
                            full_to_pol = torch.full((int(keep_flat_dev.numel()),), -1, device=device, dtype=torch.long)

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

                    k_cur = k_surv
                    c_n = int(keep_flat_dev.numel())
                    narrowed = True
                    n_narrowed_units += b_u

                k_sim = int(fork_tick) + offset
                if offset == 0 and offset0_cache is not None:
                    obs_0_bw, mu_0_bw, obs_st_0_bw, m5_0_bw = offset0_cache
                    bw_idx_dev = bw_idx_sim.to(device=device, dtype=torch.long)
                    obs_t = _select_obs_dict(obs_0_bw, bw_idx_sim)
                    if pol_idx_dev is None:
                        obs_st = _select_obs_v2_state(obs_st_0_bw, bw_idx_dev)
                        m5_st = _select_m5_state(m5_0_bw, bw_idx_dev, keep_edge_proj=True)
                        mu_f = mu_0_bw[bw_idx_dev]
                    elif int(pol_idx_dev.numel()) > 0:
                        pol_bw_dev = bw_idx_dev[pol_idx_dev]
                        obs_st = _select_obs_v2_state(obs_st_0_bw, pol_bw_dev)
                        m5_st = _select_m5_state(m5_0_bw, pol_bw_dev, keep_edge_proj=True)
                        mu_f = torch.zeros((c_n, m), device=device, dtype=torch.float32)
                        mu_f[pol_idx_dev] = mu_0_bw[pol_bw_dev]
                    else:
                        mu_f = torch.zeros((c_n, m), device=device, dtype=torch.float32)
                else:
                    obs_t = hflash_observe(batch_c, sim_st, k_sim, units="normalized", unpaired=unpaired_obs)
                    if pol_idx_dev is None:
                        assert obs_st is not None and m5_st is not None
                        obs_v2_t, obs_st = build_obs_v2_from_public_obs(
                            obs_t,
                            mv_req=prev_req_c,
                            state=obs_st,
                            units="normalized",
                            device=device,
                        )
                        skip_tail_ref = (
                            tail_ref_mult > 1
                            and h_sub >= 24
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
                    elif int(pol_idx_dev.numel()) > 0:
                        assert obs_st is not None and m5_st is not None
                        pol_idx_sim = pol_idx_dev.to(device=sim_dev, dtype=torch.long)
                        obs_t_pol = _select_obs_dict(obs_t, pol_idx_sim)
                        obs_v2_t, obs_st = build_obs_v2_from_public_obs(
                            obs_t_pol,
                            mv_req=prev_req_c[pol_idx_dev],
                            state=obs_st,
                            units="normalized",
                            device=device,
                        )
                        skip_tail_ref = (
                            tail_ref_mult > 1
                            and h_sub >= 24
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
                                prior_c[pol_idx_dev],
                                dt_c[pol_idx_dev],
                                m5_st,
                                lazy_hist_ring=lazy_hr,
                            )
                        if skip_tail_ref:
                            m5_st.tick = orig_tick + 1
                        mu_pol_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                        mu_f = torch.zeros((c_n, m), device=device, dtype=torch.float32)
                        mu_f[pol_idx_dev] = mu_pol_f
                    else:
                        mu_f = torch.zeros((c_n, m), device=device, dtype=torch.float32)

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

            if b_u > 0:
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

                _write_out_subset(u_chunk_dev, b_u, rc, v_tail, v_raw, survived_c, first_fail, surv_ticks)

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
    branch_b_other_mask: Optional[torch.Tensor] = None,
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
        other_mask_b = (
            branch_b_other_mask[:, 1:]
            if branch_b_other_mask is not None
            else (valid_cand_mask[:, 1:] if valid_cand_mask is not None else None)
        )
        if other_mask_b is None:
            med_other = torch.median(other_q, dim=1).values
            any_other_trip = (~cand_surv[:, 1:]).any(dim=1)
        else:
            other_valid = other_mask_b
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


def _index_obs_v2_step(step: ObsV2Step, idx: torch.Tensor) -> ObsV2Step:
    """Slice rows `idx` from an `ObsV2Step` (zero CPU sync)."""
    idx_l = idx.to(device=step.cv_feat.device, dtype=torch.long)
    return ObsV2Step(
        cv_feat=step.cv_feat[idx_l],
        mv_feat=step.mv_feat[idx_l],
        dy_innov=step.dy_innov[idx_l],
        d2y_innov=step.d2y_innov[idx_l],
        du_innov=step.du_innov[idx_l],
        cv_mask=step.cv_mask[idx_l],
        mv_mask=step.mv_mask[idx_l],
        is_dv=step.is_dv[idx_l],
        is_flat=step.is_flat[idx_l],
        err_eff=step.err_eff[idx_l],
        viol_lo=step.viol_lo[idx_l],
        viol_hi=step.viol_hi[idx_l],
        log_stiff=step.log_stiff[idx_l],
        cv_weight=step.cv_weight[idx_l],
        mv_auth=step.mv_auth[idx_l],
    )


def _scatter_obs_v2_step(dst: ObsV2Step, idx: torch.Tensor, src: ObsV2Step) -> ObsV2Step:
    """Return a cloned `ObsV2Step` with rows at `idx` replaced by `src` (zero CPU sync)."""
    idx_l = idx.to(device=dst.cv_feat.device, dtype=torch.long)

    def _put(d: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        out = d.clone()
        out[idx_l] = s.to(device=d.device, dtype=d.dtype)
        return out

    return ObsV2Step(
        cv_feat=_put(dst.cv_feat, src.cv_feat),
        mv_feat=_put(dst.mv_feat, src.mv_feat),
        dy_innov=_put(dst.dy_innov, src.dy_innov),
        d2y_innov=_put(dst.d2y_innov, src.d2y_innov),
        du_innov=_put(dst.du_innov, src.du_innov),
        cv_mask=_put(dst.cv_mask, src.cv_mask),
        mv_mask=_put(dst.mv_mask, src.mv_mask),
        is_dv=_put(dst.is_dv, src.is_dv),
        is_flat=_put(dst.is_flat, src.is_flat),
        err_eff=_put(dst.err_eff, src.err_eff),
        viol_lo=_put(dst.viol_lo, src.viol_lo),
        viol_hi=_put(dst.viol_hi, src.viol_hi),
        log_stiff=_put(dst.log_stiff, src.log_stiff),
        cv_weight=_put(dst.cv_weight, src.cv_weight),
        mv_auth=_put(dst.mv_auth, src.mv_auth),
    )


def _pub_to_int_cv_idx(batch: ProcessBatch, u_idx: int, c_pub: int) -> int:
    if batch.row_perm is None:
        return int(c_pub)
    rp = batch.row_perm
    return int(rp[c_pub].item()) if rp.ndim == 1 else int(rp[u_idx, c_pub].item())


def _pub_to_int_mv_idx(batch: ProcessBatch, u_idx: int, m_pub: int) -> int:
    if batch.mv_perm is None:
        return int(m_pub)
    mp = batch.mv_perm
    return int(mp[m_pub].item()) if mp.ndim == 1 else int(mp[u_idx, m_pub].item())


def _select_primary_cv_internal(batch: ProcessBatch, sim_st: SimState, u_idx: int) -> int:
    """Pick the highest-error controlled CV in internal (unpermuted) row coordinates."""
    c = batch.c
    ctrl = (c["rowm"][u_idx] > 0) & (c["dvr"][u_idx] <= 0)
    if not bool(ctrl.any().item()):
        return 0
    band = c["bandf"][u_idx].clamp_min(1e-12)
    err_abs = (sim_st.y[u_idx] - sim_st.target[u_idx]).abs() / band
    # Add tiny tie-breaker preferring tracked CVs with higher cvw
    seg0 = batch.seg_at(0)[u_idx : u_idx + 1]
    t0 = batch.task(seg0)
    cvw = t0["cvw"][0] if "cvw" in t0 else torch.ones_like(err_abs)
    score = err_abs + 1e-3 * cvw + 1e-4 * (c["trk"][u_idx] > 0).to(err_abs.dtype)
    score = torch.where(ctrl, score, torch.full_like(score, -1e9))
    return int(torch.argmax(score).item())


def _select_primary_mv_public(
    plan_ref: torch.Tensor,
    auth_mask: torch.Tensor,
    u_idx: int,
) -> int:
    """Pick the primary active writable MV in public (permuted) coordinates."""
    auth_u = auth_mask[u_idx].to(dtype=torch.bool)
    mag = plan_ref[u_idx].abs()
    if bool(auth_u.any().item()):
        score = torch.where(auth_u, mag, torch.full_like(mag, -1e9))
        return int(torch.argmax(score).item())
    return int(torch.argmax(mag).item())


@torch.no_grad()
def _run_midpoint_micro_check(
    *,
    policy: M5Policy,
    batch_chk: ProcessBatch,
    sim_st_chk: SimState,
    obs_t_chk: Mapping[str, Any],
    obs_st_pre_chk: ObsV2State,
    obs_st_post_chk: ObsV2State,
    m5_st_pre_chk: M5State,
    m5_st_post_chk: M5State,
    mu_chk: torch.Tensor,
    prev_req_chk: torch.Tensor,
    prior_chk: torch.Tensor,
    dt_chk: torch.Tensor,
    plan_rem_chk: torch.Tensor,
    blend_rem_chk: torch.Tensor,
    exec_rem_chk: torch.Tensor,
    plan_act_chk: torch.Tensor,
    plan_t0_chk: torch.Tensor,
    h_chk_u: list[int],
    gamma_chk_u: list[float],
    k_chk: int,
    search_seed: int,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    value_head: Optional[Any],
    device: torch.device,
    max_parallel_envs: int,
    max_exec_len: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact `K_chk = 4, W = 1, H_chk <= 48` closed-loop midpoint verification micro-search.

    Candidates:
      0: `continue_p*`           (continue remaining winning plan)
      1: `pi_old`                (hand control back to frozen student policy)
      2: `hold_full`             (zero move across `H_chk`, or clamped to `min(h_chk, m_max - tau_r)` in handback mode)
      3: `brake(-0.5 * p*[tau])` (2-tick counter-brake then hold zero, clamped in handback mode)

    Returns:
      `(strict_switch, win_k, brake_act, v_target_win)` on `device`.
    """
    b_c, l_rem, nmv = plan_rem_chk.shape
    sim_dev = batch_chk.device
    k_cnt = 4
    h_chk_max = max(1, max(h_chk_u))
    l_plan_c = max(2, l_rem)
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    use_hb = bool(getattr(cfg, "handback_consistent_eval", False))

    cand_plan = torch.zeros((b_c, k_cnt, l_plan_c, nmv), device=device, dtype=torch.float32)
    cand_blend = torch.zeros((b_c, k_cnt, l_plan_c), device=device, dtype=torch.float32)
    cand_exec = torch.ones((b_c, k_cnt), device=device, dtype=torch.long)

    h_chk_t = torch.tensor(h_chk_u, device=device, dtype=torch.long)
    if use_hb and max_exec_len is not None:
        hb_mid_cap = torch.minimum(h_chk_t, torch.full_like(h_chk_t, max(1, int(max_exec_len))))
    else:
        hb_mid_cap = h_chk_t

    # k = 0: continue_p*
    cand_plan[:, 0, :l_rem, :] = plan_rem_chk
    cand_blend[:, 0, :l_rem] = blend_rem_chk
    cand_exec[:, 0] = torch.minimum(exec_rem_chk.clamp_min(0), hb_mid_cap) if use_hb else exec_rem_chk.clamp_min(0)

    # k = 1: pi_old (blend = 0.0, exec_len = 1)
    cand_plan[:, 1, 0, :] = mu_chk
    cand_blend[:, 1, :] = 0.0
    cand_exec[:, 1] = 1

    # k = 2: hold (clamped to min(h_chk, m_max - tau_r) in handback mode, else full H_chk)
    cand_plan[:, 2, :, :] = 0.0
    cand_blend[:, 2, :] = 1.0
    cand_exec[:, 2] = hb_mid_cap

    # k = 3: brake(-0.5 * p*[tau_r]) for 2 ticks then hold 0.0 (clamped in handback mode)
    p_ref = torch.where(plan_act_chk.abs() > 1e-3, plan_act_chk, plan_t0_chk)
    brake_raw = (-0.5 * p_ref).clamp(-1.0, 1.0)
    _auth_b, brake_clipped = compute_public_write_auth_and_clip(
        obs_t_chk, brake_raw, device=device, unbatched=False, use_fp64=use_fp64_clip
    )
    cand_plan[:, 3, 0, :] = brake_clipped
    if l_plan_c >= 2:
        cand_plan[:, 3, 1, :] = brake_clipped
    cand_blend[:, 3, :] = 1.0
    cand_exec[:, 3] = hb_mid_cap

    cand_macro = cand_plan[:, :, :1, :].contiguous()

    # Build W = 1 eval batch with fresh CRN seed strictly independent of future episode events
    idx_bk = torch.arange(b_c, device=sim_dev, dtype=torch.long).repeat_interleave(k_cnt)
    eval_batch_bk = batch_chk.select_units(idx_bk)
    if cfg.resample_future_disturbances:
        mid_seed = ((int(search_seed) ^ 0x4D494450) + int(k_chk) * 131) & 0x7FFFFFFFFFFFFFFF
        assign_crn_search_seeds(eval_batch_bk, n_units=b_c, group_size=k_cnt, search_seed=mid_seed)

    res_chk = _rollout_candidates_single_mc(
        policy=policy,
        eval_batch_bwk=eval_batch_bk,
        sim_state_bw=sim_st_chk,
        obs_state=obs_st_pre_chk,
        m5_state=m5_st_pre_chk,
        prev_req=prev_req_chk,
        prior=prior_chk,
        dt=dt_chk,
        cand_macro=cand_macro,
        cand_exec_len=cand_exec,
        n_units=b_c,
        n_worlds=1,
        fork_tick=int(k_chk),
        cfg=cfg,
        unpaired_obs=unpaired_obs,
        calm=calm,
        value_head=value_head,
        device=device,
        max_parallel_envs=max_parallel_envs,
        cand_plan=cand_plan,
        cand_blend=cand_blend,
        h_roll_eff=h_chk_max,
        gamma_eff=float(gamma_chk_u[0]),
        offset0_cache=(obs_t_chk, mu_chk, obs_st_post_chk, m5_st_post_chk),
        h_roll_u=h_chk_u,
        gamma_u=gamma_chk_u,
        enable_tier2_narrowing=False,
        enable_dead_early_exit=True,
        has_tail_hold=(not use_hb),
    )

    rc = res_chk["rollout_cost"][:, 0, :]       # (b_c, 4) float64
    tv = res_chk["tail_val"][:, 0, :]           # (b_c, 4) float64
    tr = res_chk["tail_raw"][:, 0, :]           # (b_c, 4) float64
    surv = res_chk["survived"][:, 0, :]         # (b_c, 4) bool
    sticks = res_chk["survival_ticks"][:, 0, :] # (b_c, 4) long

    h_f64 = torch.tensor([float(x) for x in h_chk_u], device=device, dtype=torch.float64)[:, None]
    g_f64 = torch.tensor([float(x) for x in gamma_chk_u], device=device, dtype=torch.float64)
    surv_f = surv.to(torch.float64)
    sticks_f = sticks.to(torch.float64)
    trip_pen = (1.0 - surv_f) * (float(L_FAIL) * (h_f64 - sticks_f + 1.0))
    q_chk = rc + tv + trip_pen

    order = _lexicographic_order(q_chk, surv, surv_f, sticks)
    win_k = order[:, 0]
    ar_c = torch.arange(b_c, device=device, dtype=torch.long)
    q_cont = q_chk[:, 0]
    q_win = q_chk[ar_c, win_k]
    surv_cont = surv[:, 0]
    surv_win = surv[ar_c, win_k]
    sticks_cont = sticks[:, 0]
    sticks_win = sticks[ar_c, win_k]

    cost_sc = torch.maximum(q_cont.abs(), q_win.abs()).clamp_min(1e-12)
    tie_thr = torch.maximum(
        torch.full_like(cost_sc, float(cfg.tie_abs_tol)),
        float(cfg.tie_rel_tol) * cost_sc,
    )
    better_surv = (~surv_cont) & (surv_win | (sticks_win > sticks_cont))
    better_cost = (surv_win == surv_cont) & ((q_cont - q_win) > tie_thr)
    strict_switch = (win_k != 0) & (better_surv | better_cost)

    g_pow_h = torch.pow(g_f64, h_f64.squeeze(1))
    one_m_g = 1.0 - g_f64
    eff_h = torch.where(one_m_g.abs() > 1e-9, (1.0 - g_pow_h) / one_m_g.clamp_min(1e-9), h_f64.squeeze(1))
    win_rc = rc[ar_c, win_k]
    win_tr = tr[ar_c, win_k]
    v_target_win = torch.where(surv_win, win_rc + g_pow_h * win_tr, float(L_FAIL) * eff_h)

    return strict_switch, win_k, brake_clipped, v_target_win


@torch.no_grad()
def _replay_winner_persist_branch(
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
    allow_pr: torch.Tensor,
    m_b: torch.Tensor,
    fork_tick: int,
    search_seed: int,
    h_roll_eff: int,
    gamma_eff: float,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    value_head: Optional[Any],
    device: torch.device,
    max_parallel_envs: int,
    h_roll_u_list: Optional[list[int]] = None,
    gamma_u_64: Optional[torch.Tensor] = None,
    allow_mid_chk: Optional[torch.Tensor] = None,
    is_long_delay_u: Optional[Sequence[bool]] = None,
) -> tuple[
    list[ObsV2Step],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
    torch.Tensor,
    torch.Tensor,
]:
    """Roll closed-loop verified Persist trajectory (`Branch P`) with midpoint check at `tau_r = min(4, M_P // 2)`.

    Strictly frozen on `frozen_b` (`w = 0`, `mc_i = 0` CRN — ZERO future episode events!).
    When `cfg.persist_midpoint_check=True`, verifies `continue_p*` vs `{pi_old, hold_full, brake}`
    at `tau_r`: switches `Branch P` at `tau >= tau_r` to `hold_full`/`brake` (or truncates at `tau_r`
    if `pi_old` wins), catching open-loop overshoot BEFORE it enters replay.
    """
    b, L_plan, nmv = best_plan_b.shape
    sim_dev = frozen_b.device
    m_max = max(1, int(m_b.amax().item()))
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(cfg.use_bf16 and device.type == "cuda")
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    lazy_hr = bool(getattr(cfg, "lazy_hist_ring", False))
    guard_mode: Any = cfg.guard_mode
    cost_field = str(cfg.cost_field)
    do_mid_check = bool(getattr(cfg, "persist_midpoint_check", True)) and (m_max >= 2)

    # Extend working plan/blend buffers to cover at least m_max ticks so midpoint switches apply seamlessly
    l_ext = max(L_plan, m_max)
    plan_work = torch.zeros((b, l_ext, nmv), device=device, dtype=torch.float32)
    blend_work = torch.zeros((b, l_ext), device=device, dtype=torch.float32)
    plan_work[:, :L_plan, :] = best_plan_b
    blend_work[:, :L_plan] = best_blend_b
    if l_ext > L_plan and (
        bool(getattr(cfg, "full_horizon_hold", False)) or bool(getattr(cfg, "adaptive_compute_alloc", False))
    ):
        tail_hold_mask = best_exec_b > L_plan
        blend_work[:, L_plan:] = torch.where(
            tail_hold_mask[:, None],
            torch.ones((b, l_ext - L_plan), device=device, dtype=torch.float32),
            blend_work[:, L_plan:],
        )
    exec_work = best_exec_b.clone()
    m_b_work = m_b.clone()

    # Midpoint tick tau_r = min(3, M_P // 2) strictly for active eligible units with M_P >= 2
    # (unifies M_P=6 and M_P=10 onto ONE single midpoint check per fork instead of 2 serial calls!)
    mid_elig_u = allow_pr if allow_mid_chk is None else (allow_pr & allow_mid_chk)
    tau_r_u = torch.where(
        mid_elig_u & (m_b_work >= 2),
        (m_b_work // 2).clamp(min=1, max=3),
        torch.full_like(m_b_work, -1),
    )

    chunk_actions = torch.zeros((b, m_max, nmv), device=device, dtype=torch.float32)
    chunk_auth_mask = torch.zeros((b, m_max, nmv), device=device, dtype=torch.bool)
    chunk_value_targets = torch.zeros((b, m_max), device=device, dtype=torch.float32)
    alive_track = torch.zeros((b, m_max), device=device, dtype=torch.bool)
    chunk_obs_v2: list[ObsV2Step] = []

    zero_f32 = torch.zeros((b,), device=device, dtype=torch.float32)
    zero_f64 = torch.zeros((b,), device=device, dtype=torch.float64)

    sim_st_r = sim_state_0.clone()
    stopped_sim_r = (sim_st_r.fail | sim_st_r.tripped).to(device=sim_dev, dtype=torch.bool)
    had_ev_r = (sim_st_r.fail | sim_st_r.tripped).to(device=device, dtype=torch.bool)

    # tau = 0: reuse exact pre-computed offset=0 policy outputs & obs_fork
    use_p0 = exec_work > 0
    w_b0 = torch.where(use_p0, blend_work[:, 0], zero_f32)
    p_0 = plan_work[:, 0, :]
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

    n_mid_checked = 0
    n_mid_revised = 0

    if m_max > 1:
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
        v_anchor = target_value_64.clone()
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
            alive_pre_t = (~stopped_sim_r).to(device=device, dtype=torch.bool)
            chk_mask_t = (
                (tau_r_u == tau) & alive_pre_t
                if do_mid_check
                else torch.zeros((b,), device=device, dtype=torch.bool)
            )
            has_mid_chk_t = bool(chk_mask_t.any().item())
            if has_mid_chk_t:
                obs_st_pre_t: Optional[ObsV2State] = obs_st_r.clone()
                m5_st_pre_t: Optional[M5State] = m5_st_r.detach().clone()
                sim_st_pre_t: Optional[SimState] = sim_st_r.clone()
            else:
                obs_st_pre_t = None
                m5_st_pre_t = None
                sim_st_pre_t = None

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

            def _planned_action(tau_cur: int) -> torch.Tensor:
                use_pt = tau_cur < exec_work
                w_bt = torch.where(use_pt, blend_work[:, tau_cur], zero_f32)
                p_t = plan_work[:, tau_cur, :]
                blended_t = ((1.0 - w_bt[:, None]) * mu_f + w_bt[:, None] * p_t).clamp(-1.0, 1.0)
                return torch.where(
                    w_bt[:, None] <= 0.0,
                    mu_f,
                    torch.where(w_bt[:, None] >= 1.0, p_t, blended_t),
                )

            action_raw_t = _planned_action(tau)

            # Closed-Loop Re-Decision Verification at midpoint tau_r = min(4, M_P // 2)
            if has_mid_chk_t and obs_st_pre_t is not None and m5_st_pre_t is not None and sim_st_pre_t is not None:
                chk_idx_dev = torch.nonzero(chk_mask_t, as_tuple=False).squeeze(-1)
                chk_idx_sim = chk_idx_dev.to(device=sim_dev, dtype=torch.long)
                chk_list = chk_idx_dev.detach().cpu().tolist()
                n_mid_checked += len(chk_list)

                h_chk_sub = [
                    max(
                        1,
                        min(
                            32 if (is_long_delay_u is not None and bool(is_long_delay_u[u])) else 24,
                            int(h_roll_u_list[u] if h_roll_u_list is not None else h_roll_eff),
                        ),
                    )
                    for u in chk_list
                ]
                g_chk_sub = [float(g_step_64[u].item()) for u in chk_list]

                strict_sw, win_k, brake_act, v_win_chk = _run_midpoint_micro_check(
                    policy=policy,
                    batch_chk=replay_batch_b.select_units(chk_idx_sim),
                    sim_st_chk=sim_st_pre_t.select_units(chk_idx_sim),
                    obs_t_chk=_select_obs_dict(obs_t, chk_idx_sim),
                    obs_st_pre_chk=_select_obs_v2_state(obs_st_pre_t, chk_idx_dev),
                    obs_st_post_chk=_select_obs_v2_state(obs_st_r, chk_idx_dev),
                    m5_st_pre_chk=_select_m5_state(m5_st_pre_t, chk_idx_dev),
                    m5_st_post_chk=_select_m5_state(m5_st_r, chk_idx_dev, keep_edge_proj=True),
                    mu_chk=mu_f[chk_idx_dev],
                    prev_req_chk=prev_req_r[chk_idx_dev],
                    prior_chk=prior_b[chk_idx_dev],
                    dt_chk=dt_b[chk_idx_dev],
                    plan_rem_chk=plan_work[chk_idx_dev, tau:, :],
                    blend_rem_chk=blend_work[chk_idx_dev, tau:],
                    exec_rem_chk=(exec_work[chk_idx_dev] - tau).clamp_min(0),
                    plan_act_chk=action_raw_t[chk_idx_dev],
                    plan_t0_chk=plan_work[chk_idx_dev, 0, :],
                    h_chk_u=h_chk_sub,
                    gamma_chk_u=g_chk_sub,
                    k_chk=k_sim,
                    search_seed=search_seed,
                    cfg=cfg,
                    unpaired_obs=unpaired_obs,
                    calm=calm,
                    value_head=value_head,
                    device=device,
                    max_parallel_envs=max_parallel_envs,
                    max_exec_len=(max(1, m_max - tau) if bool(getattr(cfg, "handback_consistent_eval", False)) else None),
                )

                sw_flags = strict_sw.detach().cpu().tolist()
                win_k_vals = win_k.detach().cpu().tolist()
                any_sw = False
                for loc_j, u_orig in enumerate(chk_list):
                    if not sw_flags[loc_j]:
                        continue
                    any_sw = True
                    n_mid_revised += 1
                    wk = int(win_k_vals[loc_j])
                    if wk == 1:
                        # pi_old beat continue_p*: truncate Branch P cleanly at tau_r
                        m_b_work[u_orig] = tau
                    elif wk == 2:
                        # hold_full beat continue_p*: switch Branch P at tau >= tau_r to zero hold
                        plan_work[u_orig, tau:, :] = 0.0
                        blend_work[u_orig, tau:] = 1.0
                        exec_work[u_orig] = m_max
                        v_anchor[u_orig] = v_win_chk[loc_j]
                        cum_cost[u_orig] = 0.0
                        disc_pow[u_orig] = 1.0
                    elif wk == 3:
                        # brake beat continue_p*: apply counter-brake for 2 ticks then hold 0.0
                        plan_work[u_orig, tau:, :] = 0.0
                        plan_work[u_orig, tau : min(tau + 2, l_ext), :] = brake_act[loc_j][None, :]
                        blend_work[u_orig, tau:] = 1.0
                        exec_work[u_orig] = m_max
                        v_anchor[u_orig] = v_win_chk[loc_j]
                        cum_cost[u_orig] = 0.0
                        disc_pow[u_orig] = 1.0
                if any_sw:
                    action_raw_t = _planned_action(tau)

            auth_t, clipped_t = compute_public_write_auth_and_clip(
                obs_t, action_raw_t, device=device, unbatched=False, use_fp64=use_fp64_clip
            )
            exec_act_t = clipped_t * alive_pre_t[:, None].float()

            v_tau = ((v_anchor - cum_cost) / disc_pow.clamp_min(1e-12)).clamp_min(0.0)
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
    chunk_valid_mask = (tau_ar < m_b_work[:, None]) & alive_track
    chunk_valid_mask[:, 0] = True
    mid_rev_frac = float(n_mid_revised) / float(max(1, n_mid_checked)) if n_mid_checked > 0 else 0.0
    return (
        chunk_obs_v2,
        chunk_actions.contiguous(),
        chunk_auth_mask.contiguous(),
        chunk_value_targets.contiguous(),
        chunk_valid_mask.contiguous(),
        mid_rev_frac,
        exec_act_0.contiguous(),
        m_b_work.contiguous(),
    )


@torch.no_grad()
def _apply_counterfactual_pre_step_shocks(
    *,
    batch_r: ProcessBatch,
    act_intended: torch.Tensor,
    auth_ref: torch.Tensor,
    plan_ref: torch.Tensor,
    shock_kinds: Sequence[int],
    k_step: int,
    search_seed: int,
) -> tuple[ProcessBatch, torch.Tensor, Optional[torch.Tensor]]:
    """Apply pre-step causal shocks (`auth_flip` override / `clip_or_slip` slew degrade) on cloned `batch_r`.

    Returns `(batch_r_mod, act_to_step, command_mask_opt)`. NEVER mutates caller's `frozen_b`.
    """
    n_sub = int(batch_r.n)
    sim_dev = batch_r.device
    act_step = act_intended.clone()
    cmd_mask: Optional[torch.Tensor] = None
    is_wired = batch_r.wiring_spec is not None

    # 1. auth_flip (kind == 2): override executed move at tau_s - 1 to 0.0 or -0.5 * p*[tau_s - 1]
    has_auth_drop_wired = False
    for loc_i, sk in enumerate(shock_kinds):
        if int(sk) != SHOCK_AUTH_FLIP:
            continue
        flip_mode = ((int(search_seed) + loc_i + int(k_step)) & 1)
        if flip_mode == 0:
            act_step[loc_i] = 0.0
            if is_wired:
                has_auth_drop_wired = True
        else:
            act_step[loc_i] = (-0.5 * act_intended[loc_i]).clamp(-1.0, 1.0)

    if has_auth_drop_wired:
        cmd_mask = torch.ones((n_sub, batch_r.nmv), device=sim_dev, dtype=torch.bool)
        for loc_i, sk in enumerate(shock_kinds):
            if int(sk) == SHOCK_AUTH_FLIP and (((int(search_seed) + loc_i + int(k_step)) & 1) == 0):
                cmd_mask[loc_i] = False

    # 2. clip_or_slip (kind == 1, odd units): FaultSpec(FAULT_SLEW_DEGRADE, param=0.15) at k_step
    slip_units: list[tuple[int, int]] = []
    for loc_i, sk in enumerate(shock_kinds):
        if int(sk) == SHOCK_CLIP_OR_SLIP and (((int(search_seed) + loc_i) & 1) == 1):
            m_pub = _select_primary_mv_public(plan_ref, auth_ref, loc_i)
            m_int = _pub_to_int_mv_idx(batch_r, loc_i, m_pub)
            slip_units.append((loc_i, m_int))

    if slip_units:
        act_f = torch.zeros((n_sub, 1), device=sim_dev, dtype=torch.bool)
        mv_m = torch.zeros((n_sub, 1, batch_r.nmv), device=sim_dev, dtype=torch.bool)
        for loc_i, m_int in slip_units:
            act_f[loc_i, 0] = True
            mv_m[loc_i, 0, m_int] = True
        slip_fault = FaultSpec(
            active=act_f,
            kind=torch.full((n_sub, 1), FAULT_SLEW_DEGRADE, device=sim_dev, dtype=torch.long),
            row_mask=torch.zeros((n_sub, 1, batch_r.ncv), device=sim_dev, dtype=torch.bool),
            mv_mask=mv_m,
            k0=torch.full((n_sub, 1), int(k_step), device=sim_dev, dtype=torch.long),
            dur=torch.full((n_sub, 1), BIG, device=sim_dev, dtype=torch.long),
            param=torch.full((n_sub, 1), 0.15, device=sim_dev, dtype=batch_r.dtype),
            flagged=torch.zeros((n_sub, 1), device=sim_dev, dtype=torch.bool),
        )
        new_faults = (
            FaultSpec.combine([batch_r.faults.clone(), slip_fault])
            if batch_r.faults is not None
            else slip_fault
        )
        batch_r = batch_r.with_faults(new_faults)

        # Expose achieved readback on slip units so act_slip is causally visible at obs_R[tau_s]
        if batch_r.cap is None:
            exp_obs = torch.zeros((n_sub,), device=sim_dev, dtype=torch.bool)
            for loc_i, _ in slip_units:
                exp_obs[loc_i] = True
            cap_exp = CapSpec(
                active=torch.zeros((n_sub, batch_r.nmv), device=sim_dev, dtype=torch.bool),
                k0=torch.zeros((n_sub, batch_r.nmv), device=sim_dev, dtype=torch.long),
                dur=torch.full((n_sub, batch_r.nmv), BIG, device=sim_dev, dtype=torch.long),
                cap_lo=torch.zeros((n_sub, batch_r.nmv), device=sim_dev, dtype=batch_r.dtype),
                cap_hi=torch.ones((n_sub, batch_r.nmv), device=sim_dev, dtype=batch_r.dtype),
                expose_obs=exp_obs,
                narrow_lim=torch.zeros((n_sub,), device=sim_dev, dtype=torch.bool),
            )
            batch_r = batch_r.with_cap(cap_exp)
        else:
            cap_c = batch_r.cap.clone()
            for loc_i, _ in slip_units:
                cap_c.expose_obs[loc_i] = True
            batch_r = batch_r.with_cap(cap_c)

    return batch_r, act_step, cmd_mask


@torch.no_grad()
def _apply_counterfactual_shock_at_tau_s(
    *,
    batch_r: ProcessBatch,
    sim_st_r: SimState,
    plan_ref: torch.Tensor,
    auth_ref: torch.Tensor,
    shock_kinds: Sequence[int],
    k_s: int,
    search_seed: int,
) -> tuple[ProcessBatch, SimState]:
    """Apply post-step / pre-observe causal physical surprises at `tau_s` on cloned `(batch_r, sim_st_r)`.

    Covers:
      - `SHOCK_Y_STEP (0)`: inject `±2.5 * tol` output/load jump on highest-error controlled CV
        into `sim_st_r.od` (+ state & mech `rlo` offset so shock is immediately visible and persistent).
      - `SHOCK_CLIP_OR_SLIP (1)` (even units): attach causal `CapSpec(expose_obs=True, narrow_lim=True)`
        tightening `[cap_lo, cap_hi]` around current `u` in direction of `p*` on primary active MV
        (keeping >= 0.05 inward margin so reversing/braking stays legal).
      - `SHOCK_SP_REV (3)`: shift `tgt`/`rtgt` by `±2.0 * tol` (or tighten zone `[lo, hi]`) in cloned
        `batch_r.T` and `sim_st_r.{target, thist, rhist, lo, hi}`.
      - `SHOCK_AUTH_FLIP (2)`: already applied via pre-step execution override; authority restored at `k_s`.

    NEVER mutates `frozen_b` or caller's `sim_state`.
    """
    n_sub = int(batch_r.n)
    sim_dev = batch_r.device
    dt_p = batch_r.dtype
    st_r = sim_st_r.clone()

    is_wired = batch_r.wiring_spec is not None
    need_y_step = any(int(sk) == SHOCK_Y_STEP for sk in shock_kinds)
    need_cap = any(
        int(sk) == SHOCK_CLIP_OR_SLIP and (is_wired or (((int(search_seed) + i) & 1) == 0))
        for i, sk in enumerate(shock_kinds)
    )
    need_sp = any(int(sk) == SHOCK_SP_REV for sk in shock_kinds)

    # ---- 1. y_step (Unseen Load / Output Jump) ----
    if need_y_step:
        c_mut = {k: v.clone() for k, v in batch_r.c.items()}
        batch_r = batch_r.with_faults(batch_r.faults)  # shallow copy so we replace .c / .mech_groups safely
        batch_r.c = c_mut
        mg_cloned = [dc_replace(g, rlo=g.rlo.clone()) for g in batch_r.mech_groups] if batch_r.mech_groups else []
        batch_r.mech_groups = mg_cloned

        has_trip_b = ("trip_lo" in c_mut) and ("trip_hi" in c_mut)
        has_mrow = "mrow" in c_mut

        for loc_i, sk in enumerate(shock_kinds):
            if int(sk) != SHOCK_Y_STEP:
                continue
            c_int = _select_primary_cv_internal(batch_r, st_r, loc_i)
            tol_c = float(c_mut["bandf"][loc_i, c_int].clamp_min(1e-6).item())
            err_cur = float((st_r.y[loc_i, c_int] - st_r.target[loc_i, c_int]).item())
            # Alternate early arrival/overshoot vs opposing load across units
            base_dir = 1.0 if err_cur >= 0.0 else -1.0
            alt_sgn = 1.0 if (((int(search_seed) + loc_i) & 1) == 0) else -1.0
            delta_y = alt_sgn * base_dir * 2.5 * tol_c

            if has_trip_b:
                yt_cur = float(st_r.yt[loc_i, c_int].item())
                t_lo = float(c_mut["trip_lo"][loc_i, c_int].item()) + 0.5 * tol_c
                t_hi = float(c_mut["trip_hi"][loc_i, c_int].item()) - 0.5 * tol_c
                if t_lo < t_hi:
                    yt_clamped = max(t_lo, min(t_hi, yt_cur + delta_y))
                    delta_y = yt_clamped - yt_cur

            is_mech_row = bool(has_mrow and float(c_mut["mrow"][loc_i, c_int].item()) > 0.5)
            is_integ = bool(float(c_mut["integ"][loc_i, c_int].item()) > 0.5)
            od_delta = (0.35 * delta_y) if is_integ else delta_y

            st_r.od[loc_i, c_int] = st_r.od[loc_i, c_int] + od_delta
            st_r.odr[loc_i, c_int] = st_r.odr[loc_i, c_int] + od_delta
            st_r.y[loc_i, c_int] = st_r.y[loc_i, c_int] + delta_y
            st_r.yt[loc_i, c_int] = st_r.yt[loc_i, c_int] + delta_y
            st_r.ys[loc_i, c_int] = st_r.ys[loc_i, c_int] + delta_y
            st_r.last[loc_i, c_int] = st_r.last[loc_i, c_int] + delta_y
            st_r.held[loc_i, c_int] = st_r.held[loc_i, c_int] + delta_y
            st_r.pend[loc_i, c_int] = st_r.pend[loc_i, c_int] + delta_y
            st_r.v[loc_i, c_int] = st_r.v[loc_i, c_int] + delta_y

            if is_mech_row:
                for g in batch_r.mech_groups:
                    g_idx_list = g.idx.detach().cpu().tolist()
                    for g_loc, orig_u in enumerate(g_idx_list):
                        if int(orig_u) != loc_i:
                            continue
                        orow_list = g.orow[g_loc].detach().cpu().tolist()
                        for y_j, r_id in enumerate(orow_list):
                            if int(r_id) == c_int:
                                g.rlo[g_loc, y_j] = g.rlo[g_loc, y_j] - delta_y * g.rspan[g_loc, y_j]
            else:
                st_r.l1[loc_i, c_int] = st_r.l1[loc_i, c_int] + od_delta
                st_r.l2[loc_i, c_int] = st_r.l2[loc_i, c_int] + od_delta
                st_r.fl[loc_i, c_int] = st_r.fl[loc_i, c_int] + od_delta
                if not is_integ:
                    c_mut["od_l"][loc_i, c_int] = 1.0
                    c_mut["od_a"][loc_i, c_int] = 1.0

    # ---- 2. clip_or_slip (Causal CapSpec Rail Cap at tau_s) ----
    if need_cap:
        seg0 = batch_r.seg_at(int(k_s))
        t_cur = batch_r.task(seg0, int(k_s))
        u_lo_all = t_cur["ulo"]
        u_hi_all = t_cur["uhi"]
        if batch_r.cap is None:
            cap_new = CapSpec(
                active=torch.zeros((n_sub, batch_r.nmv), device=sim_dev, dtype=torch.bool),
                k0=torch.zeros((n_sub, batch_r.nmv), device=sim_dev, dtype=torch.long),
                dur=torch.full((n_sub, batch_r.nmv), BIG, device=sim_dev, dtype=torch.long),
                cap_lo=u_lo_all.clone(),
                cap_hi=u_hi_all.clone(),
                expose_obs=torch.zeros((n_sub,), device=sim_dev, dtype=torch.bool),
                narrow_lim=torch.zeros((n_sub,), device=sim_dev, dtype=torch.bool),
            )
        else:
            cap_new = batch_r.cap.clone()

        if st_r.mv_sat is None:
            st_r.mv_sat = torch.zeros_like(st_r.u)

        w_cloned = batch_r.wiring_spec.clone() if batch_r.wiring_spec is not None else None
        geom_wp: Optional[dict[str, torch.Tensor]] = None
        role_outer_id: int = -1
        if w_cloned is not None:
            from hflash.wiring import ROLE_OUTER_PI_SP, compute_write_point_geometry

            geom_wp = compute_write_point_geometry(batch_r, k=int(k_s), dtype=torch.float64)
            role_outer_id = int(ROLE_OUTER_PI_SP)

        for loc_i, sk in enumerate(shock_kinds):
            if int(sk) != SHOCK_CLIP_OR_SLIP or ((not is_wired) and (((int(search_seed) + loc_i) & 1) != 0)):
                continue
            m_pub = _select_primary_mv_public(plan_ref, auth_ref, loc_i)
            m_int = _pub_to_int_mv_idx(batch_r, loc_i, m_pub)
            p_val = float(plan_ref[loc_i, m_pub].item())
            p_dir = 1.0 if p_val >= 0.0 else -1.0
            u_cur = float(st_r.u[loc_i, m_int].item())
            u_lo_i = float(u_lo_all[loc_i, m_int].item())
            u_hi_i = float(u_hi_all[loc_i, m_int].item())
            min_span = min(0.05, max(1e-3, 0.25 * (u_hi_i - u_lo_i)))

            if p_dir >= 0.0:
                c_lo = u_lo_i
                c_hi = max(u_lo_i + min_span, min(u_hi_i, u_cur))
                sat_sgn = 1.0
            else:
                c_lo = min(u_hi_i - min_span, max(u_lo_i, u_cur))
                c_hi = u_hi_i
                sat_sgn = -1.0

            cap_new.active[loc_i, m_int] = True
            cap_new.k0[loc_i, m_int] = int(k_s)
            cap_new.dur[loc_i, m_int] = BIG
            cap_new.cap_lo[loc_i, m_int] = c_lo
            cap_new.cap_hi[loc_i, m_int] = c_hi
            cap_new.expose_obs[loc_i] = True
            cap_new.narrow_lim[loc_i] = True
            st_r.mv_sat[loc_i, m_int] = sat_sgn
            st_r.xv[loc_i, m_int] = st_r.xv[loc_i, m_int].clamp(c_lo, c_hi)

            if w_cloned is not None and geom_wp is not None:
                # Mirror causal rail cap onto wired write-point limits around actual write-point coordinate
                wo_v = float(w_cloned.write_offset[loc_i, m_int].item())
                ws_v = float(w_cloned.write_scale[loc_i, m_int].item())
                if ws_v > 0.0:
                    wp_lo_i = float(geom_wp["wp_lo_norm"][loc_i, m_int].item())
                    wp_hi_i = float(geom_wp["wp_hi_norm"][loc_i, m_int].item())
                    is_outer_i = int(w_cloned.role_id[loc_i, m_int].item()) == role_outer_id
                    if st_r.wiring_state is not None:
                        wp_cur = float(
                            (
                                st_r.wiring_state.effective_sp[loc_i, m_int]
                                if is_outer_i
                                else st_r.wiring_state.drive_cmd[loc_i, m_int]
                            ).item()
                        )
                    else:
                        wp_cur = u_cur
                    wp_min_span = min(0.05, max(1e-3, 0.25 * max(1e-3, wp_hi_i - wp_lo_i)))
                    if p_dir >= 0.0:
                        wp_c_lo = wp_lo_i
                        wp_c_hi = max(wp_lo_i + wp_min_span, min(wp_hi_i - wp_min_span, wp_cur))
                    else:
                        wp_c_lo = min(wp_hi_i - wp_min_span, max(wp_lo_i + wp_min_span, wp_cur))
                        wp_c_hi = wp_hi_i
                    w_cloned.has_sp_lo[loc_i, m_int] = True
                    w_cloned.has_sp_hi[loc_i, m_int] = True
                    w_cloned.sp_lo[loc_i, m_int] = wo_v + wp_c_lo * ws_v
                    w_cloned.sp_hi[loc_i, m_int] = wo_v + wp_c_hi * ws_v
                    if st_r.wiring_state is not None:
                        if is_outer_i:
                            st_r.wiring_state.effective_sp[loc_i, m_int] = (
                                st_r.wiring_state.effective_sp[loc_i, m_int].clamp(wp_c_lo, wp_c_hi)
                            )
                        else:
                            st_r.wiring_state.drive_cmd[loc_i, m_int] = (
                                st_r.wiring_state.drive_cmd[loc_i, m_int].clamp(wp_c_lo, wp_c_hi)
                            )

        batch_r = batch_r.with_cap(cap_new)
        if w_cloned is not None:
            batch_r = batch_r.with_wiring(w_cloned)

    # ---- 3. sp_rev (Operator Setpoint / Zone Tightening) ----
    if need_sp:
        t_flat = batch_r.T.clone()
        tlay = batch_r.tlay
        batch_r = batch_r.with_faults(batch_r.faults)
        batch_r.T = t_flat
        c_dict = batch_r.c

        def _get_tf(key: str, u_i: int, c_i: int) -> Optional[float]:
            if key not in tlay:
                return None
            a, _b, _s = tlay[key]
            return float(t_flat[u_i, 0, a + c_i].item())

        def _set_tf(key: str, u_i: int, c_i: int, val: float) -> None:
            if key not in tlay:
                return
            a, _b, _s = tlay[key]
            t_flat[u_i, :, a + c_i] = float(val)

        for loc_i, sk in enumerate(shock_kinds):
            if int(sk) != SHOCK_SP_REV:
                continue
            c_int = _select_primary_cv_internal(batch_r, st_r, loc_i)
            tol_c = float(c_dict["bandf"][loc_i, c_int].clamp_min(1e-6).item())
            is_trk = float(c_dict["trk"][loc_i, c_int].item()) > 0.5
            is_zon = float(c_dict["zon"][loc_i, c_int].item()) > 0.5
            y_cur = float(st_r.y[loc_i, c_int].item())
            tgt_cur = float(st_r.target[loc_i, c_int].item())

            if is_trk or (not is_zon):
                # Flip setpoint across y_cur by ±2.0*tol so continuing p* contradicts the new public target
                err_cur = y_cur - tgt_cur
                if abs(err_cur) > 0.25 * tol_c:
                    sp_dir = 1.0 if err_cur > 0.0 else -1.0
                else:
                    sp_dir = 1.0 if (((int(search_seed) + loc_i) & 1) == 0) else -1.0
                new_tgt = max(0.05, min(0.95, tgt_cur + sp_dir * 2.0 * tol_c))
                if abs(new_tgt - tgt_cur) < 0.5 * tol_c:
                    new_tgt = max(0.05, min(0.95, tgt_cur - sp_dir * 2.0 * tol_c))
                _set_tf("tgt", loc_i, c_int, new_tgt)
                _set_tf("rtgt", loc_i, c_int, new_tgt)
                # Keep finite bounds consistent with new_tgt
                lo_v = _get_tf("lo", loc_i, c_int)
                hi_v = _get_tf("hi", loc_i, c_int)
                if lo_v is not None and lo_v > -5e5 and new_tgt < lo_v + 0.5 * tol_c:
                    nlo = new_tgt - tol_c
                    _set_tf("lo", loc_i, c_int, nlo)
                    _set_tf("plo", loc_i, c_int, nlo)
                    st_r.lo[loc_i, :, c_int] = nlo
                if hi_v is not None and hi_v < 5e5 and new_tgt > hi_v - 0.5 * tol_c:
                    nhi = new_tgt + tol_c
                    _set_tf("hi", loc_i, c_int, nhi)
                    _set_tf("phi", loc_i, c_int, nhi)
                    st_r.hi[loc_i, :, c_int] = nhi
                st_r.target[loc_i, c_int] = new_tgt
                st_r.thist[loc_i, :, c_int] = new_tgt
                st_r.rhist[loc_i, :, c_int] = new_tgt
            else:
                # Zone CV: tighten [lo, hi] across y_cur by 2.0*tol so continuing p* breaches the tightened zone
                lo_v = _get_tf("lo", loc_i, c_int)
                hi_v = _get_tf("hi", loc_i, c_int)
                lo_eff = lo_v if (lo_v is not None and lo_v > -5e5) else (y_cur - 4.0 * tol_c)
                hi_eff = hi_v if (hi_v is not None and hi_v < 5e5) else (y_cur + 4.0 * tol_c)
                mid_z = 0.5 * (lo_eff + hi_eff)
                if y_cur >= mid_z:
                    # Tighten upper bound below y_cur
                    new_hi = y_cur - 1.5 * tol_c
                    new_lo = min(lo_eff, new_hi - 2.5 * tol_c)
                else:
                    # Tighten lower bound above y_cur
                    new_lo = y_cur + 1.5 * tol_c
                    new_hi = max(hi_eff, new_lo + 2.5 * tol_c)
                new_mid = 0.5 * (new_lo + new_hi)
                _set_tf("lo", loc_i, c_int, new_lo)
                _set_tf("hi", loc_i, c_int, new_hi)
                _set_tf("plo", loc_i, c_int, new_lo)
                _set_tf("phi", loc_i, c_int, new_hi)
                _set_tf("tgt", loc_i, c_int, new_mid)
                _set_tf("rtgt", loc_i, c_int, new_mid)
                st_r.lo[loc_i, :, c_int] = new_lo
                st_r.hi[loc_i, :, c_int] = new_hi
                st_r.target[loc_i, c_int] = new_mid
                st_r.thist[loc_i, :, c_int] = new_mid
                st_r.rhist[loc_i, :, c_int] = new_mid

    return batch_r, st_r


@torch.no_grad()
def _generate_revise_counterfactual_branch(
    *,
    policy: M5Policy,
    frozen_b: ProcessBatch,
    sim_state_0: SimState,
    obs_v2_fork: ObsV2Step,
    obs_st_after_0: ObsV2State,
    m5_after_0: M5State,
    prior_b: torch.Tensor,
    dt_b: torch.Tensor,
    best_plan_b: torch.Tensor,
    best_blend_b: torch.Tensor,
    best_exec_b: torch.Tensor,
    exec_act_0: torch.Tensor,
    auth_fork: torch.Tensor,
    allow_rev: torch.Tensor,
    fork_tick: int,
    search_seed: int,
    h_roll_eff: int,
    gamma_eff: float,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    value_head: Optional[Any],
    device: torch.device,
    max_parallel_envs: int,
    h_roll_u_list: Optional[list[int]] = None,
    gamma_u_64: Optional[torch.Tensor] = None,
    forced_shock_kinds: Optional[Sequence[int]] = None,
    forced_tau_s: Optional[Sequence[int]] = None,
    is_long_delay_u: Optional[Sequence[bool]] = None,
) -> tuple[
    Optional[list[ObsV2Step]],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    float,
    float,
]:
    """Generate same-prefix contradictory readback counterfactuals (`Branch R`) on `allow_rev` units.

    Starts from the EXACT same `sim_state_0`, `obs_prefix[0..t_f]`, `obs_v2_at_fork`, and `tau = 0`
    `st_after_t0` (`m5_after_0` with bit-identical `intent_h`!) as `Branch P`.
    Stratifies the 4 canonical Hflash physical readback surprises (`y_step`, `clip_or_slip`,
    `auth_flip`, `sp_rev`) 25% each across eligible units on cloned `frozen_b` / `sim_state_R`
    (ZERO future episode leakage!), runs a compact `K_rev = 6, W = 1, H_rev <= 48` micro revision
    search at `tau_s in {1, 2}`, and rolls winning revisions (`k_rev != 0`, `Q_rev < Q_cont - tie_thresh`)
    for `M_R_tail = min(revise_tail_len, 3)` ticks.
    """
    b, L_plan, nmv = best_plan_b.shape
    sim_dev = frozen_b.device
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(cfg.use_bf16 and device.type == "cuda")
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    lazy_hr = bool(getattr(cfg, "lazy_hist_ring", False))
    guard_mode: Any = cfg.guard_mode
    m_r_tail = max(1, min(3, int(getattr(cfg, "revise_tail_len", 3))))
    rev_prob = float(getattr(cfg, "revise_counterfactual_prob", 1.0))

    raw_rev_list = torch.nonzero(allow_rev, as_tuple=False).squeeze(-1).detach().cpu().tolist()
    if rev_prob <= 0.0 or not raw_rev_list:
        return None, None, None, None, None, None, None, 0.0, 0.0

    if rev_prob < 1.0:
        n_raw = len(raw_rev_list)
        n_keep = max(1, int(round(float(n_raw) * rev_prob)))
        if n_keep >= n_raw:
            rev_units = [int(u) for u in raw_rev_list]
        else:
            start_off = int(((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176)) % n_raw)
            stride_f = float(n_raw) / float(n_keep)
            chosen_idx = [int((start_off + int(round(j * stride_f))) % n_raw) for j in range(n_keep)]
            seen_u: set[int] = set()
            rev_units = []
            for idx_c in chosen_idx:
                u_c = int(raw_rev_list[idx_c])
                if u_c not in seen_u:
                    seen_u.add(u_c)
                    rev_units.append(u_c)
            for u_raw in raw_rev_list:
                if len(rev_units) >= n_keep:
                    break
                if int(u_raw) not in seen_u:
                    seen_u.add(int(u_raw))
                    rev_units.append(int(u_raw))
            rev_units.sort()
    else:
        rev_units = [int(u) for u in raw_rev_list]

    n_trig = len(rev_units)
    if n_trig == 0:
        return None, None, None, None, None, None, None, 0.0, 0.0

    trigger_frac = float(n_trig) / float(max(1, b))

    # Stratify 4 shock kinds 25% each across eligible units & pick ONE deterministic tau_s in {1, 2}
    # per fork (alternating 50/50 across forks) so all triggered units batch into ONE GPU rollout call!
    kind_off = int(((int(search_seed) * 131) ^ (int(fork_tick) * 17)) & 3)
    tau_s_fork = 1 + int(((int(search_seed) * 31) ^ (int(fork_tick) * 7)) & 1)
    unit_shock_kind: dict[int, int] = {}
    unit_tau_s: dict[int, int] = {}
    for pos_i, u_orig in enumerate(rev_units):
        sk_i = (
            int(forced_shock_kinds[pos_i]) % 4
            if (forced_shock_kinds is not None and pos_i < len(forced_shock_kinds))
            else ((kind_off + pos_i) & 3)
        )
        ts_i = (
            max(1, min(2, int(forced_tau_s[pos_i])))
            if (forced_tau_s is not None and pos_i < len(forced_tau_s))
            else tau_s_fork
        )
        unit_shock_kind[u_orig] = sk_i
        unit_tau_s[u_orig] = ts_i

    # Group triggered units by tau_s in {1, 2} -> at most 2 compact vectorized sub-batches!
    by_tau: dict[int, list[int]] = {}
    for u_orig in rev_units:
        by_tau.setdefault(unit_tau_s[u_orig], []).append(u_orig)

    max_obs_len = max(ts + m_r_tail - 1 for ts in by_tau.keys())
    rev_obs_steps: list[ObsV2Step] = [obs_v2_fork for _ in range(max_obs_len)]
    rev_actions_out = torch.zeros((b, m_r_tail, nmv), device=device, dtype=torch.float32)
    rev_auth_out = torch.zeros((b, m_r_tail, nmv), device=device, dtype=torch.bool)
    rev_valid_out = torch.zeros((b, m_r_tail), device=device, dtype=torch.bool)
    rev_shock_tau_out = torch.zeros((b,), device=device, dtype=torch.long)
    rev_shock_kind_out = torch.zeros((b,), device=device, dtype=torch.long)
    rev_conf_out = torch.zeros((b,), device=device, dtype=torch.float32)

    n_won_tot = 0
    g_step_all = (
        torch.full((b,), float(gamma_eff), device=device, dtype=torch.float64)
        if gamma_u_64 is None
        else gamma_u_64.to(device=device, dtype=torch.float64).reshape(b)
    )
    delta_s = float(cfg.delta_scale)
    full_delta = max(0.12, delta_s)

    for tau_s, sub_units in sorted(by_tau.items()):
        n_sub = len(sub_units)
        sub_dev = torch.tensor(sub_units, device=device, dtype=torch.long)
        sub_sim = torch.tensor(sub_units, device=sim_dev, dtype=torch.long)
        sub_kinds = [unit_shock_kind[u] for u in sub_units]

        # Clone frozen_b strictly for sub_units with mc0 CRN seed (ZERO future episode leakage!)
        batch_r = frozen_b.select_units(sub_sim)
        if cfg.resample_future_disturbances:
            mc0_seed = int(search_seed) & 0x7FFFFFFFFFFFFFFF
            u_seeds_mc0 = _search_unit_seeds(mc0_seed, b, sim_dev)
            _assign_subset_crn_seeds(batch_r, u_seeds_mc0, sub_units, 1)

        sim_st_r = sim_state_0.select_units(sub_sim)
        obs_st_r = _select_obs_v2_state(obs_st_after_0, sub_dev)
        m5_st_r = _select_m5_state(m5_after_0, sub_dev)
        prior_sub = prior_b[sub_dev]
        dt_sub = dt_b[sub_dev]
        plan_sub = best_plan_b[sub_dev]
        blend_sub = best_blend_b[sub_dev]
        exec_sub = best_exec_b[sub_dev]
        auth_sub0 = auth_fork[sub_dev]
        prev_req_r = exec_act_0[sub_dev].clone()

        # Step tau = 0 -> 1 (apply pre-step shocks here iff tau_s == 1)
        act_step_0 = prev_req_r
        cmd_mask_0: Optional[torch.Tensor] = None
        if tau_s == 1:
            batch_r, act_step_0, cmd_mask_0 = _apply_counterfactual_pre_step_shocks(
                batch_r=batch_r,
                act_intended=prev_req_r,
                auth_ref=auth_sub0,
                plan_ref=plan_sub[:, 0, :],
                shock_kinds=sub_kinds,
                k_step=int(fork_tick),
                search_seed=search_seed,
            )
        step_kw0: dict[str, Any] = dict(guard_mode=guard_mode, calm=calm, unpermute=True)
        if cmd_mask_0 is not None and batch_r.wiring_spec is not None:
            step_kw0["command_mask"] = cmd_mask_0
        sim_st_r, _out0 = hflash_step(
            batch_r,
            sim_st_r,
            act_step_0.to(device=sim_dev, dtype=batch_r.dtype),
            int(fork_tick),
            **step_kw0,
        )

        obs_pre_shock_list: list[ObsV2Step] = []
        # If tau_s == 2, step tau = 1 -> 2 identically to Branch P (except pre-step shocks for tau_s == 2!)
        if tau_s == 2:
            k_1 = int(fork_tick) + 1
            obs_1 = hflash_observe(batch_r, sim_st_r, k_1, units="normalized", unpaired=unpaired_obs)
            obs_v2_1, obs_st_r = build_obs_v2_from_public_obs(
                obs_1, mv_req=prev_req_r, state=obs_st_r, units="normalized", device=device
            )
            obs_pre_shock_list.append(obs_v2_1)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_1, _ls_1, m5_st_r = policy.step_act(
                    obs_v2_1, prior_sub, dt_sub, m5_st_r, lazy_hist_ring=lazy_hr
                )
            mu_1_f = torch.nan_to_num(mu_1.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            if 1 < L_plan:
                use_p1 = 1 < exec_sub
                w_b1 = torch.where(use_p1, blend_sub[:, 1], torch.zeros((n_sub,), device=device, dtype=torch.float32))
                p_1 = plan_sub[:, 1, :]
                bl_1 = ((1.0 - w_b1[:, None]) * mu_1_f + w_b1[:, None] * p_1).clamp(-1.0, 1.0)
                raw_1 = torch.where(w_b1[:, None] <= 0.0, mu_1_f, torch.where(w_b1[:, None] >= 1.0, p_1, bl_1))
            else:
                raw_1 = mu_1_f
            alive_1 = (~(sim_st_r.fail | sim_st_r.tripped)).to(device=device, dtype=torch.bool)
            auth_1, clip_1 = compute_public_write_auth_and_clip(
                obs_1, raw_1, device=device, unbatched=False, use_fp64=use_fp64_clip
            )
            intended_1 = clip_1 * alive_1[:, None].float()
            prev_req_r = intended_1

            batch_r, act_step_1, cmd_mask_1 = _apply_counterfactual_pre_step_shocks(
                batch_r=batch_r,
                act_intended=intended_1,
                auth_ref=auth_1,
                plan_ref=plan_sub[:, min(1, L_plan - 1), :],
                shock_kinds=sub_kinds,
                k_step=k_1,
                search_seed=search_seed,
            )
            step_kw1: dict[str, Any] = dict(guard_mode=guard_mode, calm=calm, unpermute=True)
            if cmd_mask_1 is not None and batch_r.wiring_spec is not None:
                step_kw1["command_mask"] = cmd_mask_1
            sim_st_r, _out1 = hflash_step(
                batch_r,
                sim_st_r,
                act_step_1.to(device=sim_dev, dtype=batch_r.dtype),
                k_1,
                **step_kw1,
            )

        # Apply post-step / pre-observe physical readback surprises at tau_s
        k_s = int(fork_tick) + tau_s
        plan_at_s = plan_sub[:, min(tau_s, L_plan - 1), :]
        batch_r, sim_st_r = _apply_counterfactual_shock_at_tau_s(
            batch_r=batch_r,
            sim_st_r=sim_st_r,
            plan_ref=plan_at_s,
            auth_ref=auth_sub0,
            shock_kinds=sub_kinds,
            k_s=k_s,
            search_seed=search_seed,
        )

        # Observe post-shock state at tau_s (saving pre-tau_s obs_st/m5_st for offset0_cache parity)
        obs_st_pre_s = obs_st_r.clone()
        m5_st_pre_s = m5_st_r.detach().clone()
        obs_s = hflash_observe(batch_r, sim_st_r, k_s, units="normalized", unpaired=unpaired_obs)
        obs_v2_s, obs_st_post_s = build_obs_v2_from_public_obs(
            obs_s, mv_req=prev_req_r, state=obs_st_r, units="normalized", device=device
        )
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_s, _ls_s, m5_st_post_s = policy.step_act(
                obs_v2_s, prior_sub, dt_sub, m5_st_r, lazy_hist_ring=lazy_hr
            )
        mu_s_f = torch.nan_to_num(mu_s.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        auth_s, _ = compute_public_write_auth_and_clip(
            obs_s, mu_s_f, device=device, unbatched=False, use_fp64=use_fp64_clip
        )
        auth_s_f = auth_s.to(device=device, dtype=torch.float32)

        # Build K_rev = 6 micro revision candidates at tau_s:
        #   0: continue_prior_plan
        #   1: hold_full
        #   2: brake_reverse (-0.5 * p* for 2 ticks then 0)
        #   3: feasible_inward
        #   4: pi_old
        #   5: reverse_pulse / gradient correction
        k_rev = 6
        h_rev_u = [
            max(
                1,
                min(
                    48 if (is_long_delay_u is not None and bool(is_long_delay_u[u])) else 32,
                    int(h_roll_u_list[u] if h_roll_u_list is not None else h_roll_eff),
                ),
            )
            for u in sub_units
        ]
        g_rev_u = [float(g_step_all[u].item()) for u in sub_units]
        h_rev_max = max(1, max(h_rev_u))
        h_rev_t = torch.tensor(h_rev_u, device=device, dtype=torch.long)

        l_rem = max(0, L_plan - tau_s)
        l_rev_plan = max(6, l_rem, m_r_tail + 2)
        rev_plan = torch.zeros((n_sub, k_rev, l_rev_plan, nmv), device=device, dtype=torch.float32)
        rev_blend = torch.zeros((n_sub, k_rev, l_rev_plan), device=device, dtype=torch.float32)
        rev_exec = torch.ones((n_sub, k_rev), device=device, dtype=torch.long)

        # k = 0: continue_prior_plan
        if l_rem > 0:
            rev_plan[:, 0, :l_rem, :] = plan_sub[:, tau_s:, :]
            rev_blend[:, 0, :l_rem] = blend_sub[:, tau_s:]
        rev_exec[:, 0] = (exec_sub - tau_s).clamp_min(1)

        # k = 1: hold_full
        rev_plan[:, 1, :, :] = 0.0
        rev_blend[:, 1, :] = 1.0
        rev_exec[:, 1] = h_rev_t

        # k = 2: brake_reverse (-0.5 * p* for 2 ticks then 0)
        p_cur = torch.where(plan_at_s.abs() > 1e-3, plan_at_s, plan_sub[:, 0, :])
        brk_raw = (-0.5 * p_cur).clamp(-1.0, 1.0) * auth_s_f
        rev_plan[:, 2, 0:2, :] = brk_raw[:, None, :]
        rev_blend[:, 2, :] = 1.0
        rev_exec[:, 2] = torch.minimum(h_rev_t, torch.full_like(h_rev_t, l_rev_plan))

        # k = 3: feasible_inward
        z_rail = _public_mv_rail_fraction(obs_s, device)
        inw_0 = torch.where(
            z_rail < 0.05,
            torch.full_like(p_cur, delta_s),
            torch.where(z_rail > 0.95, torch.full_like(p_cur, -delta_s), -0.5 * p_cur),
        ) * auth_s_f
        l_inw = min(4, l_rev_plan)
        for ti_w in range(l_inw):
            dec_w = 1.0 if l_inw == 1 else max(0.0, 1.0 - float(ti_w) / float(l_inw - 1))
            rev_plan[:, 3, ti_w, :] = inw_0 * dec_w
        rev_blend[:, 3, :l_inw] = 1.0
        rev_exec[:, 3] = torch.minimum(h_rev_t, torch.full_like(h_rev_t, l_inw))

        # k = 4: pi_old
        rev_plan[:, 4, 0, :] = mu_s_f
        rev_blend[:, 4, :] = 0.0
        rev_exec[:, 4] = 1

        # k = 5: reverse_pulse / public-direction corrective push from post-shock obs_v2_s
        rev_gen = torch.Generator(device="cpu").manual_seed(
            ((int(search_seed) * 1000003) ^ (k_s * 9176) ^ 0x52455650) & 0x7FFFFFFF
        )
        dir_rev = _public_direction_hint(obs_v2_s, prior_sub, -p_cur, auth_s_f, rev_gen, device)
        rev_pulse = torch.where(
            dir_rev.abs() > 1e-4,
            (dir_rev * full_delta).clamp(-1.0, 1.0),
            (-p_cur).clamp(-1.0, 1.0),
        ) * auth_s_f
        p1_rev = min(l_rev_plan, max(2, m_r_tail))
        rev_plan[:, 5, :p1_rev, :] = rev_pulse[:, None, :]
        rev_blend[:, 5, : min(l_rev_plan, p1_rev + 2)] = 1.0
        rev_exec[:, 5] = torch.minimum(h_rev_t, torch.full_like(h_rev_t, min(l_rev_plan, p1_rev + 2)))

        # Strictly clip offset=0 of all 6 candidates via post-shock public write-auth & bounds
        rev_plan[:, :, 0, :] = _clip_candidates_at_t0(
            obs_s, rev_plan[:, :, 0, :], device=device, use_fp64=use_fp64_clip
        )
        use_hb_rev = bool(getattr(cfg, "handback_consistent_eval", False))
        if use_hb_rev:
            m_r_cap_t = torch.minimum(h_rev_t, torch.full_like(h_rev_t, m_r_tail)).clamp_min(1)
            rev_exec = torch.minimum(rev_exec, m_r_cap_t[:, None])
        rev_macro = rev_plan[:, :, :1, :].contiguous()

        idx_bk_r = torch.arange(n_sub, device=sim_dev, dtype=torch.long).repeat_interleave(k_rev)
        eval_batch_r = batch_r.select_units(idx_bk_r)
        if cfg.resample_future_disturbances:
            rev_crn_seed = ((int(search_seed) ^ 0x52455653) + k_s * 257) & 0x7FFFFFFFFFFFFFFF
            assign_crn_search_seeds(eval_batch_r, n_units=n_sub, group_size=k_rev, search_seed=rev_crn_seed)

        res_rev = _rollout_candidates_single_mc(
            policy=policy,
            eval_batch_bwk=eval_batch_r,
            sim_state_bw=sim_st_r,
            obs_state=obs_st_pre_s,
            m5_state=m5_st_pre_s,
            prev_req=prev_req_r,
            prior=prior_sub,
            dt=dt_sub,
            cand_macro=rev_macro,
            cand_exec_len=rev_exec,
            n_units=n_sub,
            n_worlds=1,
            fork_tick=k_s,
            cfg=cfg,
            unpaired_obs=unpaired_obs,
            calm=calm,
            value_head=value_head,
            device=device,
            max_parallel_envs=max_parallel_envs,
            cand_plan=rev_plan,
            cand_blend=rev_blend,
            h_roll_eff=h_rev_max,
            gamma_eff=float(g_rev_u[0]),
            offset0_cache=(obs_s, mu_s_f, obs_st_post_s, m5_st_post_s),
            h_roll_u=h_rev_u,
            gamma_u=g_rev_u,
            enable_tier2_narrowing=False,
            enable_dead_early_exit=True,
            has_tail_hold=(not use_hb_rev),
        )

        rc_r = res_rev["rollout_cost"][:, 0, :]       # (n_sub, 6)
        tv_r = res_rev["tail_val"][:, 0, :]
        surv_r = res_rev["survived"][:, 0, :]
        sticks_r = res_rev["survival_ticks"][:, 0, :]
        h_r_f64 = torch.tensor([float(x) for x in h_rev_u], device=device, dtype=torch.float64)[:, None]
        surv_r_f = surv_r.to(torch.float64)
        sticks_r_f = sticks_r.to(torch.float64)
        q_r = rc_r + tv_r + (1.0 - surv_r_f) * (float(L_FAIL) * (h_r_f64 - sticks_r_f + 1.0))

        ord_r = _lexicographic_order(q_r, surv_r, surv_r_f, sticks_r)
        win_k_r = ord_r[:, 0]
        ar_s = torch.arange(n_sub, device=device, dtype=torch.long)
        q_cont_r = q_r[:, 0]
        q_win_r = q_r[ar_s, win_k_r]
        surv_cont_r = surv_r[:, 0]
        surv_win_r = surv_r[ar_s, win_k_r]

        cost_sc_r = torch.maximum(q_cont_r.abs(), q_win_r.abs()).clamp_min(1e-12)
        tie_thr_r = torch.maximum(
            torch.full_like(cost_sc_r, float(cfg.tie_abs_tol)),
            float(cfg.tie_rel_tol) * cost_sc_r,
        )
        # Strictly beats continue_prior_plan (Q_rev < Q_cont - tie_thresh or rescues from trip!)
        rev_won_mask = (win_k_r != 0) & surv_win_r & ((~surv_cont_r) | ((q_cont_r - q_win_r) > tie_thr_r))
        if not bool(rev_won_mask.any().item()):
            continue

        won_local = torch.nonzero(rev_won_mask, as_tuple=False).squeeze(-1)
        won_local_list = won_local.detach().cpu().tolist()
        n_won_sub = len(won_local_list)
        n_won_tot += n_won_sub

        won_orig_dev = sub_dev[won_local]
        won_local_sim = won_local.to(device=sim_dev, dtype=torch.long)

        # Confidence: clamp((Q_cont - Q_rev) / max(|Q_cont|, 0.05), 0.1, 1.0) (1.0 on survival rescue)
        raw_rconf = ((q_cont_r[won_local] - q_win_r[won_local]) / q_cont_r[won_local].abs().clamp_min(0.05)).clamp(0.1, 1.0)
        rconf_won = torch.where(surv_cont_r[won_local], raw_rconf, torch.ones_like(raw_rconf)).to(dtype=torch.float32)

        rev_shock_tau_out[won_orig_dev] = int(tau_s)
        rev_shock_kind_out[won_orig_dev] = torch.tensor(
            [sub_kinds[i] for i in won_local_list], device=device, dtype=torch.long
        )
        rev_conf_out[won_orig_dev] = rconf_won

        # Scatter pre-shock obs (tau = 1 when tau_s == 2) for won units
        for pre_j, obs_pre_j in enumerate(obs_pre_shock_list):
            obs_pre_won = ObsV2Step(
                cv_feat=obs_pre_j.cv_feat[won_local],
                mv_feat=obs_pre_j.mv_feat[won_local],
                dy_innov=obs_pre_j.dy_innov[won_local],
                d2y_innov=obs_pre_j.d2y_innov[won_local],
                du_innov=obs_pre_j.du_innov[won_local],
                cv_mask=obs_pre_j.cv_mask[won_local],
                mv_mask=obs_pre_j.mv_mask[won_local],
                is_dv=obs_pre_j.is_dv[won_local],
                is_flat=obs_pre_j.is_flat[won_local],
                err_eff=obs_pre_j.err_eff[won_local],
                viol_lo=obs_pre_j.viol_lo[won_local],
                viol_hi=obs_pre_j.viol_hi[won_local],
                log_stiff=obs_pre_j.log_stiff[won_local],
                cv_weight=obs_pre_j.cv_weight[won_local],
                mv_auth=obs_pre_j.mv_auth[won_local],
            )
            rev_obs_steps[pre_j] = _scatter_obs_v2_step(rev_obs_steps[pre_j], won_orig_dev, obs_pre_won)

        # Roll winning revision plan for M_R_tail ticks (tau = tau_s .. tau_s + M_R_tail - 1) on won units ONLY!
        batch_w = batch_r.select_units(won_local_sim)
        if cfg.resample_future_disturbances:
            rev_crn_seed = ((int(search_seed) ^ 0x52455653) + k_s * 257) & 0x7FFFFFFFFFFFFFFF
            u_seeds_rev = _search_unit_seeds(rev_crn_seed, n_sub, sim_dev)
            _assign_subset_crn_seeds(batch_w, u_seeds_rev, won_local_list, 1)

        sim_w = sim_st_r.select_units(won_local_sim)
        obs_st_w = _select_obs_v2_state(obs_st_post_s, won_local)
        m5_st_w = _select_m5_state(m5_st_post_s, won_local)
        prior_w = prior_sub[won_local]
        dt_w = dt_sub[won_local]
        win_k_w = win_k_r[won_local]
        ar_w = torch.arange(n_won_sub, device=device, dtype=torch.long)
        win_plan_w = rev_plan[won_local][ar_w, win_k_w]    # (n_won, l_rev_plan, nmv)
        win_blend_w = rev_blend[won_local][ar_w, win_k_w]  # (n_won, l_rev_plan)
        win_exec_w = rev_exec[won_local][ar_w, win_k_w]    # (n_won,)
        mu_w_0 = mu_s_f[won_local]
        obs_w_0 = _select_obs_dict(obs_s, won_local_sim)
        obs_v2_w_0 = ObsV2Step(
            cv_feat=obs_v2_s.cv_feat[won_local],
            mv_feat=obs_v2_s.mv_feat[won_local],
            dy_innov=obs_v2_s.dy_innov[won_local],
            d2y_innov=obs_v2_s.d2y_innov[won_local],
            du_innov=obs_v2_s.du_innov[won_local],
            cv_mask=obs_v2_s.cv_mask[won_local],
            mv_mask=obs_v2_s.mv_mask[won_local],
            is_dv=obs_v2_s.is_dv[won_local],
            is_flat=obs_v2_s.is_flat[won_local],
            err_eff=obs_v2_s.err_eff[won_local],
            viol_lo=obs_v2_s.viol_lo[won_local],
            viol_hi=obs_v2_s.viol_hi[won_local],
            log_stiff=obs_v2_s.log_stiff[won_local],
            cv_weight=obs_v2_s.cv_weight[won_local],
            mv_auth=obs_v2_s.mv_auth[won_local],
        )

        stopped_w = (sim_w.fail | sim_w.tripped).to(device=sim_dev, dtype=torch.bool)
        zero_w = torch.zeros((n_won_sub,), device=device, dtype=torch.float32)

        for t_r in range(m_r_tail):
            obs_slot = (tau_s - 1) + t_r
            k_cur = k_s + t_r
            if t_r == 0:
                obs_cur = obs_w_0
                obs_v2_cur = obs_v2_w_0
                mu_cur = mu_w_0
            else:
                obs_cur = hflash_observe(batch_w, sim_w, k_cur, units="normalized", unpaired=unpaired_obs)
                obs_v2_cur, obs_st_w = build_obs_v2_from_public_obs(
                    obs_cur, mv_req=prev_req_w, state=obs_st_w, units="normalized", device=device
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_t_w, _ls_t_w, m5_st_w = policy.step_act(
                        obs_v2_cur, prior_w, dt_w, m5_st_w, lazy_hist_ring=lazy_hr
                    )
                mu_cur = torch.nan_to_num(mu_t_w.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

            rev_obs_steps[obs_slot] = _scatter_obs_v2_step(rev_obs_steps[obs_slot], won_orig_dev, obs_v2_cur)

            if t_r < l_rev_plan:
                use_pw = t_r < win_exec_w
                w_bw = torch.where(use_pw, win_blend_w[:, t_r], zero_w)
                p_w = win_plan_w[:, t_r, :]
                bl_w = ((1.0 - w_bw[:, None]) * mu_cur + w_bw[:, None] * p_w).clamp(-1.0, 1.0)
                raw_w = torch.where(w_bw[:, None] <= 0.0, mu_cur, torch.where(w_bw[:, None] >= 1.0, p_w, bl_w))
            else:
                use_th_w = t_r < win_exec_w
                raw_w = torch.where(use_th_w[:, None], torch.zeros_like(mu_cur), mu_cur)

            alive_w = (~stopped_w).to(device=device, dtype=torch.bool)
            auth_w, clip_w = compute_public_write_auth_and_clip(
                obs_cur, raw_w, device=device, unbatched=False, use_fp64=use_fp64_clip
            )
            exec_w = clip_w * alive_w[:, None].float()

            rev_actions_out[won_orig_dev, t_r, :] = exec_w
            rev_auth_out[won_orig_dev, t_r, :] = auth_w
            rev_valid_out[won_orig_dev, t_r] = alive_w
            prev_req_w = exec_w

            if t_r < m_r_tail - 1:
                sim_w, out_w = hflash_step(
                    batch_w,
                    sim_w,
                    exec_w.to(device=sim_dev, dtype=batch_w.dtype),
                    k_cur,
                    guard_mode=guard_mode,
                    calm=calm,
                    unpermute=True,
                )
                ev_w = out_w.fail | out_w.trip | (~torch.isfinite(out_w.loss))
                stopped_w = stopped_w | ev_w.to(device=sim_dev)

    win_frac = float(n_won_tot) / float(max(1, n_trig))
    if n_won_tot == 0:
        return None, None, None, None, None, None, None, trigger_frac, 0.0

    # Trim rev_obs_steps cleanly to actual maximum length needed across winning units
    actual_max_tau_s = int(rev_shock_tau_out.amax().item())
    actual_obs_len = min(len(rev_obs_steps), max(1, actual_max_tau_s + m_r_tail - 1))
    return (
        rev_obs_steps[:actual_obs_len],
        rev_actions_out.contiguous(),
        rev_auth_out.contiguous(),
        rev_valid_out.contiguous(),
        rev_shock_tau_out.contiguous(),
        rev_shock_kind_out.contiguous(),
        rev_conf_out.contiguous(),
        trigger_frac,
        win_frac,
    )


def _select_wakeup_cv_internal(
    batch: ProcessBatch,
    auth_ref: torch.Tensor,
    loc_i: int,
    k_s: int,
    search_seed: int,
    prior_ref: Optional[torch.Tensor] = None,
) -> int:
    """Select a controllable internal CV for a Branch W wakeup shock.

    Filters `rowm > 0 & dvr <= 0 & (trk > 0 | zon > 0)`, preferring CVs with nonzero causal
    coupling to at least one writable MV (`|K[loc_i, c, m]| > 1e-4` when `"K"` in `batch.lay`;
    all controlled rows on mech) and known public prior link when available, preferring
    `trk > 0`, with deterministic rotation by `(search_seed + loc_i)`.
    """
    c_dict = batch.c
    ncv = int(batch.ncv)
    nmv = int(batch.nmv)
    rowm = c_dict["rowm"][loc_i] > 0
    non_dv = c_dict["dvr"][loc_i] <= 0
    is_trk = c_dict["trk"][loc_i] > 0
    is_zon = c_dict["zon"][loc_i] > 0
    elig_mask = rowm & non_dv & (is_trk | is_zon)
    if not bool(elig_mask.any().item()):
        elig_mask = rowm & non_dv
    if not bool(elig_mask.any().item()):
        return 0

    has_mrow = "mrow" in c_dict
    is_all_mech = bool(batch._has_all_mech is True) or ("K" not in batch.lay)
    auth_pub_i = auth_ref[loc_i].to(dtype=torch.bool)

    if not is_all_mech:
        auth_int_i = torch.zeros((nmv,), device=batch.device, dtype=torch.bool)
        for m_pub in range(int(auth_pub_i.numel())):
            if bool(auth_pub_i[m_pub].item()):
                m_int = _pub_to_int_mv_idx(batch, loc_i, m_pub)
                if 0 <= m_int < nmv:
                    auth_int_i[m_int] = True
        k_s_l, k_e_l, k_sh = batch.lay["K"]
        ncv_k, nu_k = int(k_sh[0]), int(k_sh[1])
        seg_i = int(batch.seg_at(int(k_s))[loc_i].item())
        K_u = batch.P[loc_i, seg_i, k_s_l:k_e_l].view(ncv_k, nu_k)[:, :nmv]
        coupled_lin = ((K_u.abs() > 1e-4) & auth_int_i[None, :]).any(dim=-1)
    else:
        coupled_lin = torch.ones((ncv,), device=batch.device, dtype=torch.bool)

    # Map public prior known-sign links to internal CV indices so partial-prior batches hit linked CVs first
    prior_int_known = torch.zeros((ncv,), device=batch.device, dtype=torch.bool)
    if prior_ref is not None:
        p_u = prior_ref[loc_i].to(device=batch.device, dtype=torch.float32)  # (C_pub, M_pub, 3)
        auth_p_dev = auth_pub_i.to(device=batch.device, dtype=torch.bool)
        has_p_pub = (
            (p_u[..., 0] > 0.5) & (p_u[..., 2] > 0.5) & (p_u[..., 1].abs() > 0.5) & auth_p_dev[None, :]
        ).any(dim=-1)
        for c_pub in range(int(has_p_pub.numel())):
            if bool(has_p_pub[c_pub].item()):
                c_int_p = _pub_to_int_cv_idx(batch, loc_i, c_pub)
                if 0 <= c_int_p < ncv:
                    prior_int_known[c_int_p] = True

    tier_kp_c_trk: list[int] = []
    tier_kp_c_zon: list[int] = []
    tier_c_trk: list[int] = []
    tier_c_zon: list[int] = []
    tier_e_trk: list[int] = []
    tier_e_all: list[int] = []

    elig_idx = torch.nonzero(elig_mask, as_tuple=False).squeeze(-1).detach().cpu().tolist()
    for c_i in elig_idx:
        ci = int(c_i)
        trk_i = bool(is_trk[ci].item())
        mech_i = is_all_mech or (has_mrow and float(c_dict["mrow"][loc_i, ci].item()) > 0.5)
        coup_i = True if mech_i else bool(coupled_lin[ci].item())
        kp_i = bool(prior_int_known[ci].item())
        tier_e_all.append(ci)
        if trk_i:
            tier_e_trk.append(ci)
        if coup_i and trk_i:
            tier_c_trk.append(ci)
            if kp_i:
                tier_kp_c_trk.append(ci)
        elif coup_i:
            tier_c_zon.append(ci)
            if kp_i:
                tier_kp_c_zon.append(ci)

    for tier in (tier_kp_c_trk, tier_kp_c_zon, tier_c_trk, tier_c_zon, tier_e_trk, tier_e_all):
        if tier:
            return int(tier[(int(search_seed) + loc_i) % len(tier)])
    return 0


@torch.no_grad()
def _apply_wakeup_shock_at_tau_s(
    *,
    batch_w: ProcessBatch,
    sim_st_w: SimState,
    auth_ref: torch.Tensor,
    shock_kinds: Sequence[int],
    k_s: int,
    search_seed: int,
    prior_ref: Optional[torch.Tensor] = None,
    forced_shock_mag_tol: Optional[float] = None,
) -> tuple[ProcessBatch, SimState]:
    """Apply causal Hold-to-Act Wakeup shocks at `tau_s` on cloned `(batch_w, sim_st_w)`.

    Covers:
      - `SHOCK_WAKE_Y_STEP (4)`: tracked `±3.0 * tol_c` output/load step (trip-clamped,
        sign-flipped if clamped `< 1.5 * tol_c`); zone jump `2.0 * tol_c` past `lo_eff`/`hi_eff`
        (trip-clamped) using the exact causal state mutation of `SHOCK_Y_STEP`.
      - `SHOCK_WAKE_SP_STEP (5)`: tracked `new_tgt = clamp(tgt ± 3.0 * tol_c, 0.08, 0.92)`
        (trip-safe, sign-flipped if clamped `< 1.5 * tol_c`); zone tighten bound across `y_cur`
        by `2.0 * tol_c` keeping span `>= 3.0 * tol_c` using the exact mutation of `SHOCK_SP_REV`.

    NEVER mutates `frozen_b` or caller's `sim_state`. ZERO `hflash/` edits!
    """
    st_w = sim_st_w.clone()
    need_y_step = any(int(sk) == SHOCK_WAKE_Y_STEP for sk in shock_kinds)
    need_sp_step = any(int(sk) == SHOCK_WAKE_SP_STEP for sk in shock_kinds)

    tlay = batch_w.tlay

    def _get_tf_ro(t_src: torch.Tensor, key: str, u_i: int, seg_i: int, c_i: int) -> Optional[float]:
        if key not in tlay:
            return None
        a, _b, _s = tlay[key]
        return float(t_src[u_i, seg_i, a + c_i].item())

    # ---- 1. SHOCK_WAKE_Y_STEP (4) ----
    if need_y_step:
        c_mut = {k: v.clone() for k, v in batch_w.c.items()}
        batch_w = batch_w.with_faults(batch_w.faults)
        batch_w.c = c_mut
        mg_cloned = [dc_replace(g, rlo=g.rlo.clone()) for g in batch_w.mech_groups] if batch_w.mech_groups else []
        batch_w.mech_groups = mg_cloned

        has_trip_b = ("trip_lo" in c_mut) and ("trip_hi" in c_mut)
        has_mrow = "mrow" in c_mut

        for loc_i, sk in enumerate(shock_kinds):
            if int(sk) != SHOCK_WAKE_Y_STEP:
                continue
            c_int = _select_wakeup_cv_internal(batch_w, auth_ref, loc_i, k_s, search_seed, prior_ref=prior_ref)
            tol_c = float(c_mut["bandf"][loc_i, c_int].clamp_min(1e-6).item())
            is_trk = float(c_mut["trk"][loc_i, c_int].item()) > 0.5
            is_zon = float(c_mut["zon"][loc_i, c_int].item()) > 0.5
            wake_sgn = 1.0 if (((int(search_seed) + loc_i) & 1) == 0) else -1.0
            y_cur = float(st_w.y[loc_i, c_int].item())
            seg_i = int(batch_w.seg_at(int(k_s))[loc_i].item())

            if is_trk or (not is_zon):
                mag_t = 3.0 if forced_shock_mag_tol is None else float(forced_shock_mag_tol)
                raw_dy = wake_sgn * mag_t * tol_c
                delta_y = raw_dy
                if has_trip_b:
                    yt_cur = float(st_w.yt[loc_i, c_int].item())
                    t_lo = float(c_mut["trip_lo"][loc_i, c_int].item()) + 0.5 * tol_c
                    t_hi = float(c_mut["trip_hi"][loc_i, c_int].item()) - 0.5 * tol_c
                    if t_lo < t_hi:
                        dy1 = max(t_lo, min(t_hi, yt_cur + raw_dy)) - yt_cur
                        if forced_shock_mag_tol is None and abs(dy1) < 1.5 * tol_c:
                            dy2 = max(t_lo, min(t_hi, yt_cur - raw_dy)) - yt_cur
                            delta_y = dy2 if abs(dy2) > abs(dy1) else dy1
                        else:
                            delta_y = dy1
            else:
                lo_v = _get_tf_ro(batch_w.T, "lo", loc_i, seg_i, c_int)
                hi_v = _get_tf_ro(batch_w.T, "hi", loc_i, seg_i, c_int)
                has_lo = (lo_v is not None) and (lo_v > -5e5)
                has_hi = (hi_v is not None) and (hi_v < 5e5)
                lo_eff = lo_v if has_lo else (y_cur - 2.0 * tol_c)
                hi_eff = hi_v if has_hi else (y_cur + 2.0 * tol_c)
                if forced_shock_mag_tol is not None:
                    delta_y = wake_sgn * float(forced_shock_mag_tol) * tol_c
                else:
                    if wake_sgn > 0.0 and has_hi:
                        y_tgt_j = hi_eff + 2.0 * tol_c
                    elif wake_sgn < 0.0 and has_lo:
                        y_tgt_j = lo_eff - 2.0 * tol_c
                    elif has_hi:
                        y_tgt_j = hi_eff + 2.0 * tol_c
                    elif has_lo:
                        y_tgt_j = lo_eff - 2.0 * tol_c
                    else:
                        y_tgt_j = y_cur + wake_sgn * 3.0 * tol_c
                    delta_y = y_tgt_j - y_cur
                if has_trip_b:
                    yt_cur = float(st_w.yt[loc_i, c_int].item())
                    t_lo = float(c_mut["trip_lo"][loc_i, c_int].item()) + 0.5 * tol_c
                    t_hi = float(c_mut["trip_hi"][loc_i, c_int].item()) - 0.5 * tol_c
                    if t_lo < t_hi:
                        yt_c1 = max(t_lo, min(t_hi, yt_cur + delta_y))
                        dy1 = yt_c1 - yt_cur
                        if forced_shock_mag_tol is None and has_lo and has_hi:
                            broke1 = (
                                (yt_c1 >= hi_eff + 1.0 * tol_c)
                                if delta_y > 0.0
                                else (yt_c1 <= lo_eff - 1.0 * tol_c)
                            )
                            if not broke1:
                                y_alt = (lo_eff - 2.0 * tol_c) if delta_y > 0.0 else (hi_eff + 2.0 * tol_c)
                                dy2 = max(t_lo, min(t_hi, yt_cur + (y_alt - y_cur))) - yt_cur
                                delta_y = dy2 if abs(dy2) > abs(dy1) else dy1
                            else:
                                delta_y = dy1
                        else:
                            delta_y = dy1

            is_mech_row = bool(has_mrow and float(c_mut["mrow"][loc_i, c_int].item()) > 0.5)
            is_integ = bool(float(c_mut["integ"][loc_i, c_int].item()) > 0.5)
            od_delta = (0.35 * delta_y) if is_integ else delta_y

            st_w.od[loc_i, c_int] = st_w.od[loc_i, c_int] + od_delta
            st_w.odr[loc_i, c_int] = st_w.odr[loc_i, c_int] + od_delta
            st_w.y[loc_i, c_int] = st_w.y[loc_i, c_int] + delta_y
            st_w.yt[loc_i, c_int] = st_w.yt[loc_i, c_int] + delta_y
            st_w.ys[loc_i, c_int] = st_w.ys[loc_i, c_int] + delta_y
            st_w.last[loc_i, c_int] = st_w.last[loc_i, c_int] + delta_y
            st_w.held[loc_i, c_int] = st_w.held[loc_i, c_int] + delta_y
            st_w.pend[loc_i, c_int] = st_w.pend[loc_i, c_int] + delta_y
            st_w.v[loc_i, c_int] = st_w.v[loc_i, c_int] + delta_y

            if is_mech_row:
                for g in batch_w.mech_groups:
                    g_idx_list = g.idx.detach().cpu().tolist()
                    for g_loc, orig_u in enumerate(g_idx_list):
                        if int(orig_u) != loc_i:
                            continue
                        orow_list = g.orow[g_loc].detach().cpu().tolist()
                        for y_j, r_id in enumerate(orow_list):
                            if int(r_id) == c_int:
                                g.rlo[g_loc, y_j] = g.rlo[g_loc, y_j] - delta_y * g.rspan[g_loc, y_j]
            else:
                st_w.l1[loc_i, c_int] = st_w.l1[loc_i, c_int] + od_delta
                st_w.l2[loc_i, c_int] = st_w.l2[loc_i, c_int] + od_delta
                st_w.fl[loc_i, c_int] = st_w.fl[loc_i, c_int] + od_delta
                if not is_integ:
                    c_mut["od_l"][loc_i, c_int] = 1.0
                    c_mut["od_a"][loc_i, c_int] = 1.0

    # ---- 2. SHOCK_WAKE_SP_STEP (5) ----
    if need_sp_step:
        t_flat = batch_w.T.clone()
        batch_w = batch_w.with_faults(batch_w.faults)
        batch_w.T = t_flat
        c_dict = batch_w.c
        has_trip_b = ("trip_lo" in c_dict) and ("trip_hi" in c_dict)

        def _set_tf(key: str, u_i: int, c_i: int, val: float) -> None:
            if key not in tlay:
                return
            a, _b, _s = tlay[key]
            t_flat[u_i, :, a + c_i] = float(val)

        for loc_i, sk in enumerate(shock_kinds):
            if int(sk) != SHOCK_WAKE_SP_STEP:
                continue
            c_int = _select_wakeup_cv_internal(batch_w, auth_ref, loc_i, k_s, search_seed, prior_ref=prior_ref)
            tol_c = float(c_dict["bandf"][loc_i, c_int].clamp_min(1e-6).item())
            is_trk = float(c_dict["trk"][loc_i, c_int].item()) > 0.5
            is_zon = float(c_dict["zon"][loc_i, c_int].item()) > 0.5
            wake_sgn = 1.0 if (((int(search_seed) + loc_i) & 1) == 0) else -1.0
            y_cur = float(st_w.y[loc_i, c_int].item())
            tgt_cur = float(st_w.target[loc_i, c_int].item())
            seg_i = int(batch_w.seg_at(int(k_s))[loc_i].item())

            if is_trk or (not is_zon):
                lo_c, hi_c = 0.08, 0.92
                if has_trip_b:
                    t_lo = float(c_dict["trip_lo"][loc_i, c_int].item()) + 1.0 * tol_c
                    t_hi = float(c_dict["trip_hi"][loc_i, c_int].item()) - 1.0 * tol_c
                    if t_lo < t_hi:
                        lo_c = max(lo_c, t_lo)
                        hi_c = min(hi_c, t_hi)
                if lo_c >= hi_c:
                    lo_c, hi_c = 0.08, 0.92
                mag_sp = (3.0 if forced_shock_mag_tol is None else float(forced_shock_mag_tol)) * tol_c
                new_tgt = max(lo_c, min(hi_c, tgt_cur + wake_sgn * mag_sp))
                if forced_shock_mag_tol is None and abs(new_tgt - tgt_cur) < 1.5 * tol_c:
                    alt_tgt = max(lo_c, min(hi_c, tgt_cur - wake_sgn * mag_sp))
                    if abs(alt_tgt - tgt_cur) > abs(new_tgt - tgt_cur):
                        new_tgt = alt_tgt
                _set_tf("tgt", loc_i, c_int, new_tgt)
                _set_tf("rtgt", loc_i, c_int, new_tgt)
                lo_v = _get_tf_ro(t_flat, "lo", loc_i, seg_i, c_int)
                hi_v = _get_tf_ro(t_flat, "hi", loc_i, seg_i, c_int)
                if lo_v is not None and lo_v > -5e5 and new_tgt < lo_v + 0.5 * tol_c:
                    nlo = new_tgt - tol_c
                    _set_tf("lo", loc_i, c_int, nlo)
                    _set_tf("plo", loc_i, c_int, nlo)
                    st_w.lo[loc_i, :, c_int] = nlo
                if hi_v is not None and hi_v < 5e5 and new_tgt > hi_v - 0.5 * tol_c:
                    nhi = new_tgt + tol_c
                    _set_tf("hi", loc_i, c_int, nhi)
                    _set_tf("phi", loc_i, c_int, nhi)
                    st_w.hi[loc_i, :, c_int] = nhi
                st_w.target[loc_i, c_int] = new_tgt
                st_w.thist[loc_i, :, c_int] = new_tgt
                st_w.rhist[loc_i, :, c_int] = new_tgt
            else:
                lo_v = _get_tf_ro(t_flat, "lo", loc_i, seg_i, c_int)
                hi_v = _get_tf_ro(t_flat, "hi", loc_i, seg_i, c_int)
                lo_eff = lo_v if (lo_v is not None and lo_v > -5e5) else (y_cur - 4.0 * tol_c)
                hi_eff = hi_v if (hi_v is not None and hi_v < 5e5) else (y_cur + 4.0 * tol_c)
                if forced_shock_mag_tol is not None and float(forced_shock_mag_tol) < 1.0:
                    sh = wake_sgn * float(forced_shock_mag_tol) * tol_c
                    new_lo = min(lo_eff + sh, y_cur - 0.5 * tol_c)
                    new_hi = max(hi_eff + sh, y_cur + 0.5 * tol_c)
                else:
                    breach_m = (2.0 if forced_shock_mag_tol is None else float(forced_shock_mag_tol)) * tol_c
                    if wake_sgn > 0.0:
                        new_lo = y_cur + breach_m
                        new_hi = max(hi_eff, new_lo + 3.0 * tol_c)
                    else:
                        new_hi = y_cur - breach_m
                        new_lo = min(lo_eff, new_hi - 3.0 * tol_c)
                    if has_trip_b:
                        t_lo = float(c_dict["trip_lo"][loc_i, c_int].item()) + 1.0 * tol_c
                        t_hi = float(c_dict["trip_hi"][loc_i, c_int].item()) - 1.0 * tol_c
                        if t_lo < t_hi:
                            if wake_sgn > 0.0 and new_lo > t_hi - 1.5 * tol_c:
                                new_hi = max(t_lo + 1.5 * tol_c, y_cur - breach_m)
                                new_lo = min(lo_eff, new_hi - 3.0 * tol_c)
                            elif wake_sgn <= 0.0 and new_hi < t_lo + 1.5 * tol_c:
                                new_lo = min(t_hi - 1.5 * tol_c, y_cur + breach_m)
                                new_hi = max(hi_eff, new_lo + 3.0 * tol_c)
                new_mid = 0.5 * (new_lo + new_hi)
                _set_tf("lo", loc_i, c_int, new_lo)
                _set_tf("hi", loc_i, c_int, new_hi)
                _set_tf("plo", loc_i, c_int, new_lo)
                _set_tf("phi", loc_i, c_int, new_hi)
                _set_tf("tgt", loc_i, c_int, new_mid)
                _set_tf("rtgt", loc_i, c_int, new_mid)
                st_w.lo[loc_i, :, c_int] = new_lo
                st_w.hi[loc_i, :, c_int] = new_hi
                st_w.target[loc_i, c_int] = new_mid
                st_w.thist[loc_i, :, c_int] = new_mid
                st_w.rhist[loc_i, :, c_int] = new_mid

    return batch_w, st_w


@torch.no_grad()
def _generate_wakeup_counterfactual_branch(
    *,
    policy: M5Policy,
    frozen_b: ProcessBatch,
    sim_state_0: SimState,
    obs_v2_fork: ObsV2Step,
    obs_st_after_0: ObsV2State,
    m5_after_0: M5State,
    prior_b: torch.Tensor,
    dt_b: torch.Tensor,
    exec_act_0: torch.Tensor,
    chunk_actions_p: Optional[torch.Tensor],
    auth_fork: torch.Tensor,
    allow_wake: torch.Tensor,
    fork_tick: int,
    search_seed: int,
    h_roll_eff: int,
    gamma_eff: float,
    cfg: SearchConfig,
    unpaired_obs: bool,
    calm: bool,
    value_head: Optional[Any],
    device: torch.device,
    max_parallel_envs: int,
    h_roll_u_list: Optional[list[int]] = None,
    h_no_prune_u_list: Optional[list[int]] = None,
    gamma_u_64: Optional[torch.Tensor] = None,
    forced_shock_kinds: Optional[Sequence[int]] = None,
    forced_tau_s: Optional[Sequence[int]] = None,
    forced_shock_mag_tol: Optional[float] = None,
) -> tuple[
    Optional[list[ObsV2Step]],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    float,
    float,
    float,
]:
    """Generate same-prefix Hold-to-Act Wakeup counterfactuals (`Branch W`, Issue #591 Comment #14).

    Executes the EXACT calm/hold Branch P prefix (`tau < tau_s`, zero future leakage, bit-identical
    `intent_h` & `obs_v2[0]`), injects a causal `SHOCK_WAKE_Y_STEP (4)` or `SHOCK_WAKE_SP_STEP (5)`
    at `tau_s in {1, 2}` (ONE deterministic `tau_s` per fork matching PR #628's vectorized pattern!),
    runs a `K_wake = 6, W = 1` micro-search respecting `H_no_prune_u` with sparse public directions
    (exact `0.0` on uncoupled MVs), and lets Hflash decide whether moving strictly beats `hold_full`.
    """
    b = int(exec_act_0.shape[0])
    nmv = int(exec_act_0.shape[1])
    sim_dev = frozen_b.device
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(cfg.use_bf16 and device.type == "cuda")
    use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
    lazy_hr = bool(getattr(cfg, "lazy_hist_ring", False))
    guard_mode: Any = cfg.guard_mode
    m_w_tail = max(1, min(3, int(getattr(cfg, "revise_tail_len", 3))))
    wake_prob = float(getattr(cfg, "wakeup_counterfactual_prob", 0.0))

    raw_wake_list = torch.nonzero(allow_wake, as_tuple=False).squeeze(-1).detach().cpu().tolist()
    if wake_prob <= 0.0 or not raw_wake_list:
        return None, None, None, None, None, None, None, 0.0, 0.0, 0.0

    if wake_prob < 1.0:
        n_raw = len(raw_wake_list)
        exact_f = float(n_raw) * wake_prob
        n_lo = int(math.floor(exact_f))
        rem_p = exact_f - float(n_lo)
        h_cnt = float(
            (((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176) ^ 0x57414B45) & 0xFFFFFFFF)
        ) / 4294967296.0
        n_keep = min(n_raw, n_lo + (1 if h_cnt < rem_p else 0))
        if n_keep <= 0:
            return None, None, None, None, None, None, None, 0.0, 0.0, 0.0
        if n_keep >= n_raw:
            wake_units = [int(u) for u in raw_wake_list]
        else:
            start_off = int(((int(search_seed) * 1000003) ^ (int(fork_tick) * 9176) ^ 0x57414B45) % n_raw)
            stride_f = float(n_raw) / float(n_keep)
            chosen_idx = [int((start_off + int(round(j * stride_f))) % n_raw) for j in range(n_keep)]
            seen_u: set[int] = set()
            wake_units = []
            for idx_c in chosen_idx:
                u_c = int(raw_wake_list[idx_c])
                if u_c not in seen_u:
                    seen_u.add(u_c)
                    wake_units.append(u_c)
            for u_raw in raw_wake_list:
                if len(wake_units) >= n_keep:
                    break
                if int(u_raw) not in seen_u:
                    seen_u.add(int(u_raw))
                    wake_units.append(int(u_raw))
            wake_units.sort()
    else:
        wake_units = [int(u) for u in raw_wake_list]

    n_trig = len(wake_units)
    if n_trig == 0:
        return None, None, None, None, None, None, None, 0.0, 0.0, 0.0

    trigger_frac = float(n_trig) / float(max(1, b))

    # 50/50 SHOCK_WAKE_Y_STEP (4) / SHOCK_WAKE_SP_STEP (5) & ONE deterministic tau_s in {1, 2} per fork!
    kind_off = int(((int(search_seed) * 131) ^ (int(fork_tick) * 17) ^ 0x57414B45) & 1)
    tau_s_fork = 1 + ((int(search_seed) ^ 0x57414B45) & 1)
    unit_shock_kind: dict[int, int] = {}
    unit_tau_s: dict[int, int] = {}
    for pos_i, u_orig in enumerate(wake_units):
        if forced_shock_kinds is not None and pos_i < len(forced_shock_kinds):
            sk_raw = int(forced_shock_kinds[pos_i])
            sk_i = sk_raw if sk_raw in (SHOCK_WAKE_Y_STEP, SHOCK_WAKE_SP_STEP) else (SHOCK_WAKE_Y_STEP + (sk_raw & 1))
        else:
            sk_i = SHOCK_WAKE_Y_STEP + ((kind_off + pos_i) & 1)
        ts_i = (
            max(1, min(2, int(forced_tau_s[pos_i])))
            if (forced_tau_s is not None and pos_i < len(forced_tau_s))
            else tau_s_fork
        )
        unit_shock_kind[u_orig] = sk_i
        unit_tau_s[u_orig] = ts_i

    by_tau: dict[int, list[int]] = {}
    for u_orig in wake_units:
        by_tau.setdefault(unit_tau_s[u_orig], []).append(u_orig)

    max_obs_len = max(ts + m_w_tail - 1 for ts in by_tau.keys())
    wake_obs_steps: list[ObsV2Step] = [obs_v2_fork for _ in range(max_obs_len)]
    wake_actions_out = torch.zeros((b, m_w_tail, nmv), device=device, dtype=torch.float32)
    wake_auth_out = torch.zeros((b, m_w_tail, nmv), device=device, dtype=torch.bool)
    wake_valid_out = torch.zeros((b, m_w_tail), device=device, dtype=torch.bool)
    wake_shock_tau_out = torch.zeros((b,), device=device, dtype=torch.long)
    wake_shock_kind_out = torch.zeros((b,), device=device, dtype=torch.long)
    wake_conf_out = torch.zeros((b,), device=device, dtype=torch.float32)

    n_won_tot = 0
    g_step_all = (
        torch.full((b,), float(gamma_eff), device=device, dtype=torch.float64)
        if gamma_u_64 is None
        else gamma_u_64.to(device=device, dtype=torch.float64).reshape(b)
    )
    delta_s = float(cfg.delta_scale)
    soft_d = max(0.06, 0.45 * delta_s)
    mid_d = max(0.18, 1.00 * delta_s)
    strong_d = max(0.30, 1.40 * delta_s)

    for tau_s, sub_units in sorted(by_tau.items()):
        n_sub = len(sub_units)
        sub_dev = torch.tensor(sub_units, device=device, dtype=torch.long)
        sub_sim = torch.tensor(sub_units, device=sim_dev, dtype=torch.long)
        sub_kinds = [unit_shock_kind[u] for u in sub_units]

        # Clone frozen_b strictly for sub_units with IDENTICAL mc0 CRN seeds (ZERO future leakage!)
        batch_w = frozen_b.select_units(sub_sim)
        if cfg.resample_future_disturbances:
            mc0_seed = int(search_seed) & 0x7FFFFFFFFFFFFFFF
            u_seeds_mc0 = _search_unit_seeds(mc0_seed, b, sim_dev)
            _assign_subset_crn_seeds(batch_w, u_seeds_mc0, sub_units, 1)

        sim_st_w = sim_state_0.select_units(sub_sim)
        obs_st_w = _select_obs_v2_state(obs_st_after_0, sub_dev)
        m5_st_w = _select_m5_state(m5_after_0, sub_dev)
        prior_sub = prior_b[sub_dev]
        dt_sub = dt_b[sub_dev]
        auth_sub0 = auth_fork[sub_dev]
        prev_req_w = exec_act_0[sub_dev].clone()

        # Exact prefix parity at tau = 0 (exec_act_0 == Branch P!)
        sim_st_w, _out0 = hflash_step(
            batch_w,
            sim_st_w,
            prev_req_w.to(device=sim_dev, dtype=batch_w.dtype),
            int(fork_tick),
            guard_mode=guard_mode,
            calm=calm,
            unpermute=True,
        )

        obs_pre_shock_list: list[ObsV2Step] = []
        # Exact prefix parity at tau = 1 when tau_s == 2 (executes exact Branch P action chunk_actions_p[:, 1]!)
        if tau_s == 2:
            k_1 = int(fork_tick) + 1
            obs_1 = hflash_observe(batch_w, sim_st_w, k_1, units="normalized", unpaired=unpaired_obs)
            obs_v2_1, obs_st_w = build_obs_v2_from_public_obs(
                obs_1, mv_req=prev_req_w, state=obs_st_w, units="normalized", device=device
            )
            obs_pre_shock_list.append(obs_v2_1)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                _mu_1, _ls_1, m5_st_w = policy.step_act(
                    obs_v2_1, prior_sub, dt_sub, m5_st_w, lazy_hist_ring=lazy_hr
                )
            alive_1 = (~(sim_st_w.fail | sim_st_w.tripped)).to(device=device, dtype=torch.bool)
            if chunk_actions_p is not None and int(chunk_actions_p.shape[1]) > 1:
                act_1 = chunk_actions_p[sub_dev, 1, :].to(device=device, dtype=torch.float32) * alive_1[:, None].float()
            else:
                act_1 = torch.zeros((n_sub, nmv), device=device, dtype=torch.float32)
            prev_req_w = act_1
            sim_st_w, _out1 = hflash_step(
                batch_w,
                sim_st_w,
                act_1.to(device=sim_dev, dtype=batch_w.dtype),
                k_1,
                guard_mode=guard_mode,
                calm=calm,
                unpermute=True,
            )

        # Apply causal wakeup shock at tau_s (post-step / pre-observe -> ZERO pre-shock leakage!)
        k_s = int(fork_tick) + tau_s
        batch_w, sim_st_w = _apply_wakeup_shock_at_tau_s(
            batch_w=batch_w,
            sim_st_w=sim_st_w,
            auth_ref=auth_sub0,
            shock_kinds=sub_kinds,
            k_s=k_s,
            search_seed=search_seed,
            prior_ref=prior_sub,
            forced_shock_mag_tol=forced_shock_mag_tol,
        )

        # Observe post-shock state at tau_s (saving pre-tau_s obs_st/m5_st for offset0_cache parity)
        obs_st_pre_s = obs_st_w.clone()
        m5_st_pre_s = m5_st_w.detach().clone()
        obs_s = hflash_observe(batch_w, sim_st_w, k_s, units="normalized", unpaired=unpaired_obs)
        obs_v2_s, obs_st_post_s = build_obs_v2_from_public_obs(
            obs_s, mv_req=prev_req_w, state=obs_st_w, units="normalized", device=device
        )
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_s, _ls_s, m5_st_post_s = policy.step_act(
                obs_v2_s, prior_sub, dt_sub, m5_st_w, lazy_hist_ring=lazy_hr
            )
        mu_s_f = torch.nan_to_num(mu_s.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        auth_s, _ = compute_public_write_auth_and_clip(
            obs_s, mu_s_f, device=device, unbatched=False, use_fp64=use_fp64_clip
        )
        auth_s_f = auth_s.to(device=device, dtype=torch.float32)
        # On period-2 wired closed ticks where auth_s is momentarily all False, keep auth_sub0 for plan direction
        # while strictly clipping offset=0 with obs_s (so t=0 stays 0.0 and t=1 wakes cleanly on the open tick!)
        auth_dir_b = torch.where(auth_s.any(dim=-1, keepdim=True), auth_s, auth_sub0)
        auth_dir_f = auth_dir_b.to(device=device, dtype=torch.float32)

        # Per-unit physical horizon respecting H_no_prune_u barrier:
        # FULL h_roll_u[u] when h_no_prune_u[u] > 48 (long_delay_rhp NEVER prunes before dead-time/RHP trough!);
        # max(h_no_prune_u[u], min(h_roll_u[u], 64)) otherwise.
        h_wake_u: list[int] = []
        for u in sub_units:
            h_r_u = max(1, int(h_roll_u_list[u]) if h_roll_u_list is not None else int(h_roll_eff))
            h_np_u = (
                max(1, int(h_no_prune_u_list[u]))
                if (h_no_prune_u_list is not None and u < len(h_no_prune_u_list))
                else min(h_r_u, 48)
            )
            if h_np_u > 48:
                h_w_u = h_r_u
            else:
                h_w_u = min(h_r_u, max(h_np_u, min(h_r_u, 64)))
            h_wake_u.append(max(1, h_w_u))

        g_wake_u = [float(g_step_all[u].item()) for u in sub_units]
        h_wake_max = max(1, max(h_wake_u))
        h_wake_t = torch.tensor(h_wake_u, device=device, dtype=torch.long)

        # Sparse public direction `dir_sparse`: exact 0.0 on uncoupled MVs!
        err_s = obs_v2_s.err_eff.to(device=device, dtype=torch.float32)  # (n_sub, C)
        wt_s = (
            (obs_v2_s.cv_weight.to(device=device, dtype=torch.float32) + 0.5)
            * obs_v2_s.cv_mask.to(device=device, dtype=torch.float32)
            * (1.0 - obs_v2_s.is_dv.to(device=device, dtype=torch.float32))
        )
        p_s = prior_sub.to(device=device, dtype=torch.float32)
        known_sgn_s = p_s[..., 1] * (p_s[..., 0] > 0.5).float() * (p_s[..., 2] > 0.5).float()  # (n_sub, C, M)
        mv_score_s = torch.einsum("bc,bcm->bm", err_s * wt_s, known_sgn_s) * auth_dir_f  # (n_sub, M)
        score_max_s = mv_score_s.abs().amax(dim=-1, keepdim=True)  # (n_sub, 1)
        has_known = score_max_s.squeeze(-1) > 1e-4  # (n_sub,) bool

        dir_sparse = torch.where(
            has_known[:, None],
            mv_score_s / score_max_s.clamp_min(1e-6),
            torch.zeros_like(mv_score_s),
        ) * auth_dir_f

        # Rare non-blind partial-prior fallback: single deterministic writable MV (+1 in k=2,3,4; -1 in k=5)
        fb_onehot = torch.zeros((n_sub, nmv), device=device, dtype=torch.float32)
        if not bool(has_known.all().item()):
            for loc_i in range(n_sub):
                if bool(has_known[loc_i].item()):
                    continue
                w_mvs = torch.nonzero(auth_dir_b[loc_i], as_tuple=False).squeeze(-1).detach().cpu().tolist()
                if w_mvs:
                    mv_fb = int(w_mvs[(int(search_seed) + loc_i) % len(w_mvs)])
                    fb_onehot[loc_i, mv_fb] = 1.0

        dir_use = torch.where(has_known[:, None], dir_sparse, fb_onehot) * auth_dir_f

        # Top-1 coupled MV direction (when has_known), else -fb_onehot (gives opposite sign on fallback!)
        top1_onehot = torch.zeros((n_sub, nmv), device=device, dtype=torch.float32)
        top1_idx = torch.argmax(mv_score_s.abs(), dim=-1)  # (n_sub,)
        ar_s = torch.arange(n_sub, device=device, dtype=torch.long)
        top1_sgn = mv_score_s[ar_s, top1_idx].sign()
        top1_onehot.scatter_(1, top1_idx[:, None], top1_sgn[:, None])
        dir_top1 = torch.where(has_known[:, None], top1_onehot, -fb_onehot) * auth_dir_f

        # K_wake = 6 candidate bank:
        #   0: hold_full        (0.0, exec_len = h_wake_t)
        #   1: pi_old           (mu_s_f, exec_len = 1)
        #   2: wake_soft_push   (gentle sparse push then hold)
        #   3: wake_pulse_brake (push-then-brake lead-lag then hold)
        #   4: wake_strong_push (stronger sparse push then hold)
        #   5: wake_top1_mv     (single top coupled MV / -fb_onehot fallback then hold)
        k_wake = 6
        l_wake_plan = max(6, min(12, h_wake_max), m_w_tail + 2)
        wake_plan = torch.zeros((n_sub, k_wake, l_wake_plan, nmv), device=device, dtype=torch.float32)
        wake_blend = torch.zeros((n_sub, k_wake, l_wake_plan), device=device, dtype=torch.float32)
        wake_exec = torch.ones((n_sub, k_wake), device=device, dtype=torch.long)

        # k = 0: hold_full
        wake_plan[:, 0, :, :] = 0.0
        wake_blend[:, 0, :] = 1.0
        wake_exec[:, 0] = h_wake_t

        # k = 1: pi_old
        wake_plan[:, 1, 0, :] = mu_s_f
        wake_blend[:, 1, :] = 0.0
        wake_exec[:, 1] = 1

        # k = 2: wake_soft_push (3-tick tapered sparse push then open-loop hold)
        soft_taper = (1.0, 0.80, 0.60)
        for ti_s, w_s in enumerate(soft_taper):
            if ti_s < l_wake_plan:
                wake_plan[:, 2, ti_s, :] = (dir_use * (soft_d * w_s)).clamp(-1.0, 1.0)
        wake_blend[:, 2, :] = 1.0
        wake_exec[:, 2] = h_wake_t

        # k = 3: wake_pulse_brake (2-tick pulse + 2-tick -0.5 brake then open-loop hold)
        pb_push = (dir_use * mid_d).clamp(-1.0, 1.0)
        pb_brk = (-0.5 * dir_use * mid_d).clamp(-1.0, 1.0)
        wake_plan[:, 3, 0:2, :] = pb_push[:, None, :]
        wake_plan[:, 3, 2:4, :] = pb_brk[:, None, :]
        wake_blend[:, 3, :] = 1.0
        wake_exec[:, 3] = h_wake_t

        # k = 4: wake_strong_push (4-tick tapered strong push then open-loop hold)
        strong_taper = (1.0, 0.90, 0.75, 0.50)
        for ti_s, w_s in enumerate(strong_taper):
            if ti_s < l_wake_plan:
                wake_plan[:, 4, ti_s, :] = (dir_use * (strong_d * w_s)).clamp(-1.0, 1.0)
        wake_blend[:, 4, :] = 1.0
        wake_exec[:, 4] = h_wake_t

        # k = 5: wake_top1_mv (3-tick single top-coupled MV push then open-loop hold)
        top1_act = (dir_top1 * mid_d).clamp(-1.0, 1.0)
        wake_plan[:, 5, 0:min(3, l_wake_plan), :] = top1_act[:, None, :]
        wake_blend[:, 5, :] = 1.0
        wake_exec[:, 5] = h_wake_t

        # Strictly clip offset=0 of all 6 candidates via post-shock public write-auth & bounds
        wake_plan[:, :, 0, :] = _clip_candidates_at_t0(
            obs_s, wake_plan[:, :, 0, :], device=device, use_fp64=use_fp64_clip
        )
        use_hb_wake = bool(getattr(cfg, "handback_consistent_eval", False))
        if use_hb_wake:
            m_w_cap_t = torch.minimum(h_wake_t, torch.full_like(h_wake_t, m_w_tail)).clamp_min(1)
            wake_exec = torch.minimum(wake_exec, m_w_cap_t[:, None])
        wake_macro = wake_plan[:, :, :1, :].contiguous()

        idx_bk_w = torch.arange(n_sub, device=sim_dev, dtype=torch.long).repeat_interleave(k_wake)
        eval_batch_w = batch_w.select_units(idx_bk_w)
        if cfg.resample_future_disturbances:
            wake_crn_seed = ((int(search_seed) ^ 0x57414B53) + k_s * 257) & 0x7FFFFFFFFFFFFFFF
            assign_crn_search_seeds(eval_batch_w, n_units=n_sub, group_size=k_wake, search_seed=wake_crn_seed)

        res_wake = _rollout_candidates_single_mc(
            policy=policy,
            eval_batch_bwk=eval_batch_w,
            sim_state_bw=sim_st_w,
            obs_state=obs_st_pre_s,
            m5_state=m5_st_pre_s,
            prev_req=prev_req_w,
            prior=prior_sub,
            dt=dt_sub,
            cand_macro=wake_macro,
            cand_exec_len=wake_exec,
            n_units=n_sub,
            n_worlds=1,
            fork_tick=k_s,
            cfg=cfg,
            unpaired_obs=unpaired_obs,
            calm=calm,
            value_head=value_head,
            device=device,
            max_parallel_envs=max_parallel_envs,
            cand_plan=wake_plan,
            cand_blend=wake_blend,
            h_roll_eff=h_wake_max,
            gamma_eff=float(g_wake_u[0]),
            offset0_cache=(obs_s, mu_s_f, obs_st_post_s, m5_st_post_s),
            h_roll_u=h_wake_u,
            gamma_u=g_wake_u,
            enable_tier2_narrowing=False,
            enable_dead_early_exit=True,
            has_tail_hold=(not use_hb_wake),
        )

        rc_w = res_wake["rollout_cost"][:, 0, :]       # (n_sub, 6)
        tv_w = res_wake["tail_val"][:, 0, :]
        surv_w = res_wake["survived"][:, 0, :]
        sticks_w = res_wake["survival_ticks"][:, 0, :]
        h_w_f64 = torch.tensor([float(x) for x in h_wake_u], device=device, dtype=torch.float64)[:, None]
        surv_w_f = surv_w.to(torch.float64)
        sticks_w_f = sticks_w.to(torch.float64)
        q_w = rc_w + tv_w + (1.0 - surv_w_f) * (float(L_FAIL) * (h_w_f64 - sticks_w_f + 1.0))

        ord_w = _lexicographic_order(q_w, surv_w, surv_w_f, sticks_w)
        win_k_w = ord_w[:, 0]
        q_hold_w = q_w[:, 0]
        q_win_w = q_w[ar_s, win_k_w]
        surv_hold_w = surv_w[:, 0]
        surv_win_w = surv_w[ar_s, win_k_w]

        cost_sc_w = torch.maximum(q_hold_w.abs(), q_win_w.abs()).clamp_min(1e-12)
        tie_thr_w = torch.maximum(
            torch.full_like(cost_sc_w, float(cfg.tie_abs_tol)),
            float(cfg.tie_rel_tol) * cost_sc_w,
        )
        # Hflash decides (NO hardcoded "must move"): must strictly beat hold_full (k=0)!
        wake_won_mask = (win_k_w != 0) & surv_win_w & ((~surv_hold_w) | ((q_hold_w - q_win_w) > tie_thr_w))
        if not bool(wake_won_mask.any().item()):
            continue

        won_local = torch.nonzero(wake_won_mask, as_tuple=False).squeeze(-1)
        won_local_list = won_local.detach().cpu().tolist()
        n_won_sub = len(won_local_list)
        n_won_tot += n_won_sub

        won_orig_dev = sub_dev[won_local]
        won_local_sim = won_local.to(device=sim_dev, dtype=torch.long)

        raw_wconf = ((q_hold_w[won_local] - q_win_w[won_local]) / q_hold_w[won_local].abs().clamp_min(0.05)).clamp(
            0.1, 1.0
        )
        wconf_won = torch.where(surv_hold_w[won_local], raw_wconf, torch.ones_like(raw_wconf)).to(dtype=torch.float32)

        wake_shock_tau_out[won_orig_dev] = int(tau_s)
        wake_shock_kind_out[won_orig_dev] = torch.tensor(
            [sub_kinds[i] for i in won_local_list], device=device, dtype=torch.long
        )
        wake_conf_out[won_orig_dev] = wconf_won

        # Scatter pre-shock obs (tau = 1 when tau_s == 2) — bit-identical to chunk_obs_v2[0]!
        for pre_j, obs_pre_j in enumerate(obs_pre_shock_list):
            wake_obs_steps[pre_j] = _scatter_obs_v2_step(
                wake_obs_steps[pre_j], won_orig_dev, _index_obs_v2_step(obs_pre_j, won_local)
            )

        # Roll winning wake-up plan for M_W_tail ticks on won_local units ONLY!
        batch_won = batch_w.select_units(won_local_sim)
        if cfg.resample_future_disturbances:
            wake_crn_seed = ((int(search_seed) ^ 0x57414B53) + k_s * 257) & 0x7FFFFFFFFFFFFFFF
            u_seeds_wake = _search_unit_seeds(wake_crn_seed, n_sub, sim_dev)
            _assign_subset_crn_seeds(batch_won, u_seeds_wake, won_local_list, 1)

        sim_won = sim_st_w.select_units(won_local_sim)
        obs_st_won = _select_obs_v2_state(obs_st_post_s, won_local)
        m5_st_won = _select_m5_state(m5_st_post_s, won_local)
        prior_won = prior_sub[won_local]
        dt_won = dt_sub[won_local]
        win_k_won = win_k_w[won_local]
        ar_won = torch.arange(n_won_sub, device=device, dtype=torch.long)
        win_plan_won = wake_plan[won_local][ar_won, win_k_won]
        win_blend_won = wake_blend[won_local][ar_won, win_k_won]
        win_exec_won = wake_exec[won_local][ar_won, win_k_won]
        mu_won_0 = mu_s_f[won_local]
        obs_won_0 = _select_obs_dict(obs_s, won_local_sim)
        obs_v2_won_0 = _index_obs_v2_step(obs_v2_s, won_local)

        stopped_won = (sim_won.fail | sim_won.tripped).to(device=sim_dev, dtype=torch.bool)
        zero_won = torch.zeros((n_won_sub,), device=device, dtype=torch.float32)
        prev_req_won = prev_req_w[won_local]

        for t_w in range(m_w_tail):
            obs_slot = (tau_s - 1) + t_w
            k_cur = k_s + t_w
            if t_w == 0:
                obs_cur = obs_won_0
                obs_v2_cur = obs_v2_won_0
                mu_cur = mu_won_0
            else:
                obs_cur = hflash_observe(batch_won, sim_won, k_cur, units="normalized", unpaired=unpaired_obs)
                obs_v2_cur, obs_st_won = build_obs_v2_from_public_obs(
                    obs_cur, mv_req=prev_req_won, state=obs_st_won, units="normalized", device=device
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_t_w, _ls_t_w, m5_st_won = policy.step_act(
                        obs_v2_cur, prior_won, dt_won, m5_st_won, lazy_hist_ring=lazy_hr
                    )
                mu_cur = torch.nan_to_num(mu_t_w.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

            wake_obs_steps[obs_slot] = _scatter_obs_v2_step(wake_obs_steps[obs_slot], won_orig_dev, obs_v2_cur)

            if t_w < l_wake_plan:
                use_pw = t_w < win_exec_won
                w_bw = torch.where(use_pw, win_blend_won[:, t_w], zero_won)
                p_w = win_plan_won[:, t_w, :]
                bl_w = ((1.0 - w_bw[:, None]) * mu_cur + w_bw[:, None] * p_w).clamp(-1.0, 1.0)
                raw_w = torch.where(w_bw[:, None] <= 0.0, mu_cur, torch.where(w_bw[:, None] >= 1.0, p_w, bl_w))
            else:
                use_th_w = t_w < win_exec_won
                raw_w = torch.where(use_th_w[:, None], torch.zeros_like(mu_cur), mu_cur)

            alive_w = (~stopped_won).to(device=device, dtype=torch.bool)
            auth_w, clip_w = compute_public_write_auth_and_clip(
                obs_cur, raw_w, device=device, unbatched=False, use_fp64=use_fp64_clip
            )
            exec_w = clip_w * alive_w[:, None].float()

            wake_actions_out[won_orig_dev, t_w, :] = exec_w
            wake_auth_out[won_orig_dev, t_w, :] = auth_w
            wake_valid_out[won_orig_dev, t_w] = alive_w
            prev_req_won = exec_w

            if t_w < m_w_tail - 1:
                sim_won, out_w = hflash_step(
                    batch_won,
                    sim_won,
                    exec_w.to(device=sim_dev, dtype=batch_won.dtype),
                    k_cur,
                    guard_mode=guard_mode,
                    calm=calm,
                    unpermute=True,
                )
                ev_w = out_w.fail | out_w.trip | (~torch.isfinite(out_w.loss))
                stopped_won = stopped_won | ev_w.to(device=sim_dev)

    win_frac = float(n_won_tot) / float(max(1, n_trig))
    if n_won_tot == 0:
        return None, None, None, None, None, None, None, trigger_frac, 0.0, 0.0

    # Mean wakeup action magnitude over valid writable MVs of winning Branch W targets
    mag_mask = wake_valid_out[:, :, None] & wake_auth_out
    mag_cnt = int(mag_mask.sum().item())
    wakeup_mag_mean = (
        float((wake_actions_out.abs() * mag_mask.float()).sum().item()) / float(mag_cnt)
        if mag_cnt > 0
        else 0.0
    )

    actual_max_tau_s = int(wake_shock_tau_out.amax().item())
    actual_obs_len = min(len(wake_obs_steps), max(1, actual_max_tau_s + m_w_tail - 1))
    return (
        wake_obs_steps[:actual_obs_len],
        wake_actions_out.contiguous(),
        wake_auth_out.contiguous(),
        wake_valid_out.contiguous(),
        wake_shock_tau_out.contiguous(),
        wake_shock_kind_out.contiguous(),
        wake_conf_out.contiguous(),
        trigger_frac,
        win_frac,
        wakeup_mag_mean,
    )


def _merge_counterfactual_branches(
    *,
    obs_v2_fork: ObsV2Step,
    rev_obs_r: Optional[list[ObsV2Step]],
    rev_act_r: Optional[torch.Tensor],
    rev_auth_r: Optional[torch.Tensor],
    rev_valid_r: Optional[torch.Tensor],
    rev_tau_r: Optional[torch.Tensor],
    rev_kind_r: Optional[torch.Tensor],
    rev_conf_r: Optional[torch.Tensor],
    rev_obs_w: Optional[list[ObsV2Step]],
    rev_act_w: Optional[torch.Tensor],
    rev_auth_w: Optional[torch.Tensor],
    rev_valid_w: Optional[torch.Tensor],
    rev_tau_w: Optional[torch.Tensor],
    rev_kind_w: Optional[torch.Tensor],
    rev_conf_w: Optional[torch.Tensor],
) -> tuple[
    Optional[list[ObsV2Step]],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Merge disjoint `Branch R` (kinds 0..3) and `Branch W` (kinds 4..5) into one `rev_*` bundle."""
    has_r = (rev_obs_r is not None) and (rev_act_r is not None) and (rev_tau_r is not None) and (rev_conf_r is not None)
    has_w = (rev_obs_w is not None) and (rev_act_w is not None) and (rev_tau_w is not None) and (rev_conf_w is not None)
    if not has_r and not has_w:
        return None, None, None, None, None, None, None
    if not has_r:
        return rev_obs_w, rev_act_w, rev_auth_w, rev_valid_w, rev_tau_w, rev_kind_w, rev_conf_w
    if not has_w:
        return rev_obs_r, rev_act_r, rev_auth_r, rev_valid_r, rev_tau_r, rev_kind_r, rev_conf_r

    assert (
        rev_obs_r is not None
        and rev_act_r is not None
        and rev_auth_r is not None
        and rev_valid_r is not None
        and rev_tau_r is not None
        and rev_kind_r is not None
        and rev_conf_r is not None
        and rev_obs_w is not None
        and rev_act_w is not None
        and rev_auth_w is not None
        and rev_valid_w is not None
        and rev_tau_w is not None
        and rev_kind_w is not None
        and rev_conf_w is not None
    )
    rev_mask = (rev_tau_r > 0) & (rev_conf_r > 0.0)
    wake_mask = (rev_tau_w > 0) & (rev_conf_w > 0.0) & (~rev_mask)
    if not bool(wake_mask.any().item()):
        return rev_obs_r, rev_act_r, rev_auth_r, rev_valid_r, rev_tau_r, rev_kind_r, rev_conf_r

    wake_idx = torch.nonzero(wake_mask, as_tuple=False).squeeze(-1)
    obs_len = max(len(rev_obs_r), len(rev_obs_w))
    merged_obs: list[ObsV2Step] = [
        rev_obs_r[t] if t < len(rev_obs_r) else obs_v2_fork for t in range(obs_len)
    ]
    for t in range(len(rev_obs_w)):
        merged_obs[t] = _scatter_obs_v2_step(merged_obs[t], wake_idx, _index_obs_v2_step(rev_obs_w[t], wake_idx))

    b_m, m_r, nmv_m = rev_act_r.shape
    m_w = int(rev_act_w.shape[1])
    m_max = max(m_r, m_w)
    if m_r == m_max:
        merged_act = rev_act_r.clone()
        merged_auth = rev_auth_r.clone()
        merged_valid = rev_valid_r.clone()
    else:
        merged_act = torch.zeros((b_m, m_max, nmv_m), device=rev_act_r.device, dtype=rev_act_r.dtype)
        merged_auth = torch.zeros((b_m, m_max, nmv_m), device=rev_auth_r.device, dtype=rev_auth_r.dtype)
        merged_valid = torch.zeros((b_m, m_max), device=rev_valid_r.device, dtype=rev_valid_r.dtype)
        merged_act[:, :m_r, :] = rev_act_r
        merged_auth[:, :m_r, :] = rev_auth_r
        merged_valid[:, :m_r] = rev_valid_r

    merged_act[wake_idx, :m_w, :] = rev_act_w[wake_idx]
    merged_auth[wake_idx, :m_w, :] = rev_auth_w[wake_idx]
    merged_valid[wake_idx, :m_w] = rev_valid_w[wake_idx]
    if m_w < m_max:
        merged_act[wake_idx, m_w:, :] = 0.0
        merged_auth[wake_idx, m_w:, :] = False
        merged_valid[wake_idx, m_w:] = False

    merged_tau = rev_tau_r.clone()
    merged_kind = rev_kind_r.clone()
    merged_conf = rev_conf_r.clone()
    merged_tau[wake_idx] = rev_tau_w[wake_idx]
    merged_kind[wake_idx] = rev_kind_w[wake_idx]
    merged_conf[wake_idx] = rev_conf_w[wake_idx]

    return (
        merged_obs,
        merged_act.contiguous(),
        merged_auth.contiguous(),
        merged_valid.contiguous(),
        merged_tau.contiguous(),
        merged_kind.contiguous(),
        merged_conf.contiguous(),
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
    teacher_act_0: Optional[torch.Tensor] = None,
    teacher_plan: Optional[torch.Tensor] = None,
    teacher_valid_u: Optional[torch.Tensor] = None,
    force_full_eval: bool = False,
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
    use_alloc = bool(getattr(cfg_use, "adaptive_compute_alloc", False)) and (not bool(force_full_eval))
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
        # Unified Art. 3 Blind POMDP threshold across candidate generation, diff/teacher quarantine,
        # Branch P chunk lock, and Branch R / Branch W counterfactual gating!
        blind_ent_gate = (w_cnt >= 2) & (belief_entropy.to(device=dev) > 0.05)
        is_blind_unit = blind_ent_gate
        use_handback = bool(getattr(cfg_use, "handback_consistent_eval", False))
        use_pr_distill_cfg = bool(getattr(cfg_use, "persist_revise_distill", False))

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

        # 3. Round 0: Structured + iCEM colored-noise joint candidate proposal (or Handback-Consistent Bank)
        compact_domain: Optional[Literal["lin_unwired", "lin_wired", "ndiff"]] = None
        if use_compact:
            if is_differentiable_batch(sister_batch_bw):
                compact_domain = "lin_wired" if (sister_batch_bw.wiring_spec is not None) else "lin_unwired"
            else:
                compact_domain = "ndiff"

        hb_cand_tier: Optional[torch.Tensor] = None
        hb_cand_valid: Optional[torch.Tensor] = None
        hb_cand_blind_safe: Optional[torch.Tensor] = None
        hb_antipodal_pairs: list[tuple[int, int]] = []
        hb_tier2_ll_slots: list[int] = []
        tea_valid_b_hb = torch.zeros((b,), device=dev, dtype=torch.bool)
        m_target_t_hb: Optional[torch.Tensor] = None

        if use_handback:
            p_nom_hb = max(1, int(getattr(cfg_use, "persist_chunk_len", 6)))
            p_ld_hb = max(1, int(getattr(cfg_use, "persist_long_delay_chunk_len", 10)))
            if (
                horizon_profile is not None
                and len(horizon_profile.dd_p90_u) == b
                and len(horizon_profile.rev_p90_u) == b
            ):
                is_ld_hb = [
                    bool((horizon_profile.dd_p90_u[u] >= 24.0) or (horizon_profile.rev_p90_u[u] >= 12.0))
                    for u in range(b)
                ]
            else:
                is_ld_hb = [bool(is_long_delay)] * b
            m_target_t_hb = torch.tensor(
                [max(1, min(p_ld_hb if is_ld_hb[u] else p_nom_hb, h_roll_eff)) for u in range(b)],
                device=dev,
                dtype=torch.long,
            )
            if teacher_act_0 is not None:
                raw_tv = (
                    torch.ones((b,), device=dev, dtype=torch.bool)
                    if teacher_valid_u is None
                    else teacher_valid_u.detach().to(device=dev, dtype=torch.bool).reshape(b)
                )
                # STRICT ART. 3 QUARANTINE: teacher_act_0 & teacher_plan NEVER touch blind units!
                tea_valid_b_hb = raw_tv & (~blind_ent_gate)
            (
                cand_macro,
                cand_exec_len,
                cand_kinds,
                cand_plan,
                cand_blend,
                hb_cand_tier,
                hb_cand_valid,
                hb_cand_blind_safe,
                hb_antipodal_pairs,
                hb_tier2_ll_slots,
            ) = _propose_handback_candidates(
                a_orig=a_orig,
                obs_fork=obs_fork,
                obs_v2_fork=obs_v2_fork,
                prior=prior_b,
                auth_mask=auth_fork,
                cfg=cfg_use,
                blind_ent_gate=blind_ent_gate,
                m_target_t=m_target_t_hb,
                use_pr_distill=use_pr_distill_cfg,
                teacher_act_0=teacher_act_0,
                teacher_plan=teacher_plan,
                tea_valid_b=tea_valid_b_hb,
                elite_macro_prev=elite_macro_prev,
                search_seed=int(search_seed),
                fork_tick=k_fork,
                plan_len=plan_len_eff,
                compact_domain=compact_domain,
            )
        else:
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
            if use_handback:
                assert m_target_t_hb is not None
                exec_base = m_target_t_hb if use_pr_distill_cfg else ones_d
            else:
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
                valid_u = prop_res.valid_unit_mask.to(device=dev, dtype=torch.bool)
                active_u = prop_res.active_grad_mask.to(device=dev, dtype=torch.bool)
                # Quarantine diff_proposal strictly on blind_ent_gate when handback_consistent_eval=True!
                inject_u = (valid_u & active_u & (~blind_ent_gate)) if use_handback else (valid_u & active_u)
                blind_probe_u = (
                    torch.zeros((b,), device=dev, dtype=torch.bool)
                    if use_handback
                    else (valid_u & (~active_u) & is_blind_unit)
                )
                diff_active_u = inject_u
                n_prop = int(prop_res.cand_macro.shape[1])
                if use_handback:
                    assert m_target_t_hb is not None
                    if use_pr_distill_cfg and hb_tier2_ll_slots:
                        inject_slots = list(hb_tier2_ll_slots[:n_prop])
                    else:
                        protected_hb = {0, 1, 2, 3, 4, 5}
                        for idx_k, kind_k in enumerate(cand_kinds):
                            if kind_k in ("small_probe", "small_probe_neg", "hold_prefix", "teacher_prefix"):
                                protected_hb.add(idx_k)
                        avail_hb = [idx_k for idx_k in range(K - 1, 1, -1) if idx_k not in protected_hb]
                        inject_slots = list(reversed(avail_hb[:n_prop]))
                else:
                    protected = {0, 1}
                    for idx_k, kind_k in enumerate(cand_kinds):
                        if kind_k in ("small_probe", "elite_reuse", "hold_1step"):
                            protected.add(idx_k)
                    if use_compact and K >= 12:
                        protected.update(range(min(8, K)))
                    avail_slots = [idx_k for idx_k in range(K - 1, 1, -1) if idx_k not in protected]
                    inject_slots = list(reversed(avail_slots[:n_prop]))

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

                        if use_handback:
                            assert m_target_t_hb is not None
                            if any_inject:
                                for s_i, slot_idx in enumerate(inject_slots):
                                    is_t2_slot = (hb_cand_tier is not None) and (int(hb_cand_tier[slot_idx].item()) == 2)
                                    pm_i = prop_res.cand_macro[:, s_i].to(device=dev, dtype=cand_macro.dtype)
                                    cand_macro[:, slot_idx] = torch.where(
                                        inject_u[:, None, None], pm_i, cand_macro[:, slot_idx]
                                    )
                                    if is_t2_slot and use_pr_distill_cfg:
                                        if has_mk_plans:
                                            assert prop_res.cand_plans is not None
                                            l_use = min(L_plan, int(prop_res.cand_plans.shape[2]))
                                            p_i = torch.zeros((b, L_plan, nmv), device=dev, dtype=cand_plan.dtype)
                                            p_i[:, :l_use, :] = prop_res.cand_plans[:, s_i, :l_use, :].to(
                                                device=dev, dtype=cand_plan.dtype
                                            )
                                            ex_i = torch.minimum(
                                                m_target_t_hb,
                                                torch.full((b,), l_use, device=dev, dtype=torch.long),
                                            ).clamp_min(1)
                                        else:
                                            l_use = min(L_plan, int(m_target_t_hb.amax().item()))
                                            p_i = torch.zeros((b, L_plan, nmv), device=dev, dtype=cand_plan.dtype)
                                            p_i[:, :l_use, :] = pm_i[:, 0:1, :]
                                            ex_i = m_target_t_hb.clamp_min(1)
                                        bl_i = torch.zeros((b, L_plan), device=dev, dtype=cand_blend.dtype)
                                        bl_i[:, :l_use] = 1.0
                                        cand_plan[:, slot_idx] = torch.where(inject_u[:, None, None], p_i, cand_plan[:, slot_idx])
                                        cand_blend[:, slot_idx] = torch.where(inject_u[:, None], bl_i, cand_blend[:, slot_idx])
                                        cand_exec_len[:, slot_idx] = torch.where(inject_u, ex_i, cand_exec_len[:, slot_idx])
                                        lbl_i = prop_res.cand_labels[s_i] if s_i < len(prop_res.cand_labels) else f"s{s_i + 1}"
                                        kinds_list[slot_idx] = f"diff_mk_prefix_{lbl_i}"
                                    else:
                                        # Tier-1 1-step handback diff proposal (`exec_len = 1`, `~blind_ent_gate`)
                                        p_i = torch.zeros((b, L_plan, nmv), device=dev, dtype=cand_plan.dtype)
                                        p_i[:, 0, :] = pm_i[:, 0, :]
                                        bl_i = torch.zeros((b, L_plan), device=dev, dtype=cand_blend.dtype)
                                        bl_i[:, 0] = 1.0
                                        cand_plan[:, slot_idx] = torch.where(inject_u[:, None, None], p_i, cand_plan[:, slot_idx])
                                        cand_blend[:, slot_idx] = torch.where(inject_u[:, None], bl_i, cand_blend[:, slot_idx])
                                        cand_exec_len[:, slot_idx] = torch.where(inject_u, ones_d, cand_exec_len[:, slot_idx])
                                        kinds_list[slot_idx] = f"diff_1step_{s_i + 1}"
                            cand_kinds = tuple(kinds_list)
                        else:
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
                if use_adapt_h:
                    # Keep per-unit horizon bounded by the batch causal p90 horizon `h_roll_eff`
                    # so 1-2 tail outlier units in nominal batches never double serial GPU rollout ticks
                    # beyond the compute-neutral `n_forks_ep` budget (long_delay batches have h_roll_eff=144!).
                    h_set_i = min(h_set_i, h_roll_eff)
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

            if use_handback:
                assert m_target_t_hb is not None
                m_target_t_hb = torch.minimum(m_target_t_hb, h_roll_u_t).clamp_min(1)
                if hb_cand_tier is not None:
                    is_t2_k = (hb_cand_tier == 2)[None, :]
                    cand_exec_len = torch.where(
                        is_t2_k,
                        torch.minimum(cand_exec_len, m_target_t_hb[:, None]),
                        cand_exec_len,
                    )
                has_tail_hold_alloc = False
            else:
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
            enable_tier2_narrowing=(
                use_alloc
                and not (use_handback and hb_cand_valid is not None and not bool(hb_cand_valid.all().item()))
            ),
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
        if cem_rounds >= 2 and K >= 4 and (not all_tier0_calm) and (not use_handback):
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
        if hb_cand_valid is not None:
            valid_cand_mask_use: Optional[torch.Tensor] = (
                (valid_cand_mask_ev & hb_cand_valid) if valid_cand_mask_ev is not None else hb_cand_valid.clone()
            )
        elif valid_cand_mask_ev is not None and bool(valid_cand_mask_ev.all().item()):
            valid_cand_mask_use = None
        else:
            valid_cand_mask_use = valid_cand_mask_ev

        # Handback 1-Step Trip Veto (`handback_t0_trip_veto=True`):
        # If `teacher_t0` trips while `student` or `hold_1step` survives, mask out `teacher_prefix`
        # unless `teacher_prefix` survives `[0, H_roll)` AND `Branch P` will distill all M_P ticks.
        handback_t0_veto_frac = 0.0
        if use_handback:
            assert valid_cand_mask_use is not None and m_target_t_hb is not None
            cand_surv = cand_surv & valid_cand_mask_use
            if (
                bool(getattr(cfg_use, "handback_t0_trip_veto", True))
                and ("teacher_t0" in cand_kinds)
                and ("teacher_prefix" in cand_kinds)
            ):
                idx_tea0 = cand_kinds.index("teacher_t0")
                idx_teap = cand_kinds.index("teacher_prefix")
                tea0_tripped = tea_valid_b_hb & (~cand_surv[:, idx_tea0])
                safe_alt_surv = cand_surv[:, 0] | cand_surv[:, 1]
                teap_surv_full = cand_surv[:, idx_teap]
                bp_distills_all = (
                    torch.full((b,), use_pr_distill_cfg, device=dev, dtype=torch.bool)
                    & (~blind_ent_gate)
                    & (cand_exec_len[:, idx_teap] <= m_target_t_hb)
                    & (cand_sticks[:, idx_teap] >= m_target_t_hb)
                )
                veto_teap = tea0_tripped & safe_alt_surv & valid_cand_mask_use[:, idx_teap] & (~(teap_surv_full & bp_distills_all))
                if bool(veto_teap.any().item()):
                    valid_cand_mask_use = valid_cand_mask_use.clone()
                    valid_cand_mask_use[:, idx_teap] = valid_cand_mask_use[:, idx_teap] & (~veto_teap)
                    cand_surv = cand_surv & valid_cand_mask_use
                    handback_t0_veto_frac = float(veto_teap.to(torch.float64).mean().item())

            # Antipodal Blind Pair Tie Canonicalization (Art. 3 exact sign-flip invariance under K -> -K):
            # When two antipodal blind probes `(kp, kn)` have identical survival and Q within 1e-5 relative
            # tolerance on a blind root, snap both to their exact mean so FP row-ordering rounding can never
            # flip the winning sign between +K and -K!
            if hb_antipodal_pairs and bool(blind_ent_gate.any().item()):
                cand_q_64 = cand_q_64.clone()
                for kp, kn in hb_antipodal_pairs:
                    if kp >= K or kn >= K:
                        continue
                    pair_ok = (
                        blind_ent_gate
                        & valid_cand_mask_use[:, kp]
                        & valid_cand_mask_use[:, kn]
                        & (cand_surv[:, kp] == cand_surv[:, kn])
                        & (cand_sticks[:, kp] == cand_sticks[:, kn])
                    )
                    q_p = cand_q_64[:, kp]
                    q_n = cand_q_64[:, kn]
                    p_sc = torch.maximum(torch.ones_like(q_p), torch.maximum(q_p.abs(), q_n.abs()))
                    q_tied = pair_ok & ((q_p - q_n).abs() <= 1e-5 * p_sc)
                    q_mid = 0.5 * (q_p + q_n)
                    cand_q_64[:, kp] = torch.where(q_tied, q_mid, q_p)
                    cand_q_64[:, kn] = torch.where(q_tied, q_mid, q_n)
            if bool(valid_cand_mask_use.all().item()):
                valid_cand_mask_use = None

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
        # On 4-slot Tier-0 calm fast-path `(original, hold_full, hold_1step, small_probe)`, exclude the two
        # hold duplicates (`hold_full`, `hold_1step`) from Branch-B moving-probe median so calm-hold confirmations
        # (`orig ≈ 0`, `small_probe > tie_thresh`) keep full confirmation confidence instead of collapsing to 0.0!
        branch_b_other_mask_use: Optional[torch.Tensor] = None
        if all_tier0_calm and K == 4:
            branch_b_other_mask_use = torch.zeros((b, K), device=dev, dtype=torch.bool)
            branch_b_other_mask_use[:, 3] = True
        elif calm_unit_indices is not None and calm_cand_slots is not None and len(calm_cand_slots) == 4:
            branch_b_other_mask_use = (
                valid_cand_mask_use.clone()
                if valid_cand_mask_use is not None
                else torch.ones((b, K), device=dev, dtype=torch.bool)
            )
            calm_u_dev = torch.tensor(calm_unit_indices, device=dev, dtype=torch.long)
            branch_b_other_mask_use[calm_u_dev] = False
            branch_b_other_mask_use[calm_u_dev, int(calm_cand_slots[-1])] = True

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
            branch_b_other_mask=branch_b_other_mask_use,
        )

        # Art. 3 Zero Privileged-Sign Leak Lock: if any non-antipodal directional candidate wins
        # while `blind_ent_gate[b] == True`, strictly zero its `sample_confidence = 0.0`!
        handback_blind_conf_zeroed_frac = 0.0
        if use_handback and hb_cand_blind_safe is not None:
            non_anti_blind_win = blind_ent_gate & (~hb_cand_blind_safe[ar_b, best_idx])
            if bool(non_anti_blind_win.any().item()):
                sample_confidence = torch.where(
                    non_anti_blind_win, torch.zeros_like(sample_confidence), sample_confidence
                )
                handback_blind_conf_zeroed_frac = float(non_anti_blind_win.to(torch.float64).mean().item())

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

        # 6. Optional Winner Trajectory Extraction:
        #    - V4.3 Persist-vs-Revise Paired Counterfactual Distillation (`persist_revise_distill=True`):
        #      Closed-loop midpoint-verified Branch P + same-prefix physical readback surprise Branch R!
        #    - Legacy V4 Dense Winner Chunk (`dense_chunk_len > 1`, `persist_revise_distill=False`):
        #      100% backward-compatible winner mini-replay.
        use_pr_distill = bool(getattr(cfg_use, "persist_revise_distill", False))
        dense_chunk_cfg = max(1, int(getattr(cfg_use, "dense_chunk_len", 1)))
        chunk_obs_v2_out: Optional[list[ObsV2Step]] = None
        chunk_actions_out: Optional[torch.Tensor] = None
        chunk_auth_mask_out: Optional[torch.Tensor] = None
        chunk_value_targets_out: Optional[torch.Tensor] = None
        chunk_valid_mask_out: Optional[torch.Tensor] = None
        rev_obs_v2_out: Optional[list[ObsV2Step]] = None
        rev_actions_out: Optional[torch.Tensor] = None
        rev_auth_mask_out: Optional[torch.Tensor] = None
        rev_valid_mask_out: Optional[torch.Tensor] = None
        rev_shock_tau_out: Optional[torch.Tensor] = None
        rev_shock_kind_out: Optional[torch.Tensor] = None
        rev_confidence_out: Optional[torch.Tensor] = None
        persist_midpoint_revised_frac = 0.0
        revise_trigger_frac = 0.0
        revise_win_frac = 0.0
        wakeup_trigger_frac = 0.0
        wakeup_win_frac = 0.0
        wakeup_mag_mean = 0.0
        best_plan_out: Optional[torch.Tensor] = (
            cand_plan[ar_b, best_idx].contiguous().to(dtype=torch.float32)
            if (use_pr_distill or dense_chunk_cfg > 1 or bool(getattr(cfg_use, "diff_multi_knot", False)))
            else None
        )
        mean_chunk_len = 1.0

        idx_hold_prefix = cand_kinds.index("hold_prefix") if "hold_prefix" in cand_kinds else -1
        is_hold_win_all = (
            (best_idx == 1) | ((idx_hold_prefix >= 0) & (best_idx == idx_hold_prefix))
            if use_handback
            else (best_idx == 1)
        )

        if use_pr_distill:
            p_nom_cfg = max(1, int(getattr(cfg_use, "persist_chunk_len", 6)))
            p_ld_cfg = max(1, int(getattr(cfg_use, "persist_long_delay_chunk_len", 10)))
            if (
                horizon_profile is not None
                and len(horizon_profile.dd_p90_u) == b
                and len(horizon_profile.rev_p90_u) == b
            ):
                is_ld_u_list = [
                    bool((horizon_profile.dd_p90_u[u] >= 24.0) or (horizon_profile.rev_p90_u[u] >= 12.0))
                    for u in range(b)
                ]
            else:
                is_ld_u_list = [bool(is_long_delay)] * b

            # STRICT ART. 3 WORLD-BRANCHING LOCK (unified with `blind_ent_gate`):
            # When `W >= 2 and belief_entropy > 0.05`, force `M_P = 1` and ZERO `Branch R` / `Branch W`!
            blind_chunk_gate = blind_ent_gate
            is_hold_win = is_hold_win_all
            is_calm_confirm = (best_idx == 0) & (orig_q_64 <= 1.0) & (best_q_64 <= orig_q_64 + 1e-6)
            allow_pr = (~blind_chunk_gate) & best_surv & (genuine_improve | is_hold_win | is_calm_confirm)
            # Midpoint overshoot is impossible on `student` (0) or `hold_1step` / `hold_prefix` / `hold_full`!
            allow_mid_chk = allow_pr & (best_idx != 0) & (~is_hold_win)

            best_exec_b = cand_exec_len[ar_b, best_idx]
            best_sticks_b = cand_sticks[ar_b, best_idx]
            m_target_t = torch.tensor(
                [
                    max(
                        1,
                        min(
                            p_ld_cfg if is_ld_u_list[u] else p_nom_cfg,
                            int(h_roll_u_list[u] if h_roll_u_list is not None else h_roll_eff),
                        ),
                    )
                    for u in range(b)
                ],
                device=dev,
                dtype=torch.long,
            )
            # CRITICAL Branch P Fix for Handback-Consistent Eval:
            # When a Tier-1 (`exec_len = 1`) winner wins on `~blind_ent_gate`, NEVER collapse
            # `eff_chunk_cap_b` to 1 — keep `eff_chunk_cap_b = m_target_t` (M_P = 6..10) so Branch P
            # rolls tau=0 (winning a*_0) + tau=1..M_P-1 under closed-loop pi_theta (the exact
            # continuation that realized Q^{pi_theta}(s_0, a*_0)!), preserving full Branch P + R + W!
            if use_handback:
                eff_chunk_cap_b = m_target_t
            else:
                eff_chunk_cap_b = torch.where(
                    is_hold_win | is_calm_confirm,
                    m_target_t,
                    torch.minimum(m_target_t, best_exec_b),
                )
            raw_m_b = torch.minimum(eff_chunk_cap_b, best_sticks_b).clamp_min(1)
            m_b = torch.where(allow_pr, raw_m_b, torch.ones_like(raw_m_b))

            best_plan_b = cand_plan[ar_b, best_idx].contiguous()
            best_blend_b = cand_blend[ar_b, best_idx].contiguous()
            (
                chunk_obs_v2_out,
                chunk_actions_out,
                chunk_auth_mask_out,
                chunk_value_targets_out,
                chunk_valid_mask_out,
                persist_midpoint_revised_frac,
                exec_act_0,
                m_b_final,
            ) = _replay_winner_persist_branch(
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
                allow_pr=allow_pr,
                m_b=m_b,
                fork_tick=k_fork,
                search_seed=int(search_seed),
                h_roll_eff=h_roll_eff,
                gamma_eff=gamma_eff,
                cfg=cfg_use,
                unpaired_obs=unpaired_obs,
                calm=calm,
                value_head=value_head,
                device=dev,
                max_parallel_envs=max_parallel_envs,
                h_roll_u_list=h_roll_u_list,
                gamma_u_64=gamma_u_replay,
                allow_mid_chk=allow_mid_chk,
                is_long_delay_u=is_ld_u_list,
            )
            mean_chunk_len = float(m_b_final.to(torch.float64).mean().item())

            # Disjoint Counterfactual Eligibility (STRICT Art. 3 Blind POMDP Lock on BOTH Branch R & Branch W!):
            #   - Branch R: active non-hold maneuvers (`genuine_improve & ~blind & best_surv & ~is_hold_win & m_b_final >= 3`)
            #   - Branch W: hold/calm roots (`~blind & best_surv & has_auth & conf > 0 & m_b_final >= 3 & (hold | calm_hold) & ~allow_rev`)
            allow_rev = genuine_improve & (~blind_chunk_gate) & best_surv & (~is_hold_win) & (m_b_final >= 3)
            is_hold_act0 = exec_act_0.abs().amax(dim=-1) < 0.02
            has_auth_u = auth_fork.any(dim=-1)
            allow_wake = (
                (~blind_chunk_gate)
                & best_surv
                & has_auth_u
                & (sample_confidence > 0.0)
                & (m_b_final >= 3)
                & (is_hold_win | (is_calm_confirm & is_hold_act0))
                & (~allow_rev)
            )
            (
                rev_obs_r,
                rev_act_r,
                rev_auth_r,
                rev_valid_r,
                rev_tau_r,
                rev_kind_r,
                rev_conf_r,
                revise_trigger_frac,
                revise_win_frac,
            ) = _generate_revise_counterfactual_branch(
                policy=policy,
                frozen_b=frozen_b,
                sim_state_0=st_clone,
                obs_v2_fork=obs_v2_fork,
                obs_st_after_0=obs_st_after_0,
                m5_after_0=m5_after_0,
                prior_b=prior_b,
                dt_b=dt_b,
                best_plan_b=best_plan_b,
                best_blend_b=best_blend_b,
                best_exec_b=best_exec_b,
                exec_act_0=exec_act_0,
                auth_fork=auth_fork,
                allow_rev=allow_rev,
                fork_tick=k_fork,
                search_seed=int(search_seed),
                h_roll_eff=h_roll_eff,
                gamma_eff=gamma_eff,
                cfg=cfg_use,
                unpaired_obs=unpaired_obs,
                calm=calm,
                value_head=value_head,
                device=dev,
                max_parallel_envs=max_parallel_envs,
                h_roll_u_list=h_roll_u_list,
                gamma_u_64=gamma_u_replay,
                is_long_delay_u=is_ld_u_list,
            )
            h_no_prune_u_wake = (
                list(horizon_profile.h_no_prune_u)
                if (horizon_profile is not None and len(horizon_profile.h_no_prune_u) == b)
                else h_no_prune_u_list
            )
            (
                rev_obs_w,
                rev_act_w,
                rev_auth_w,
                rev_valid_w,
                rev_tau_w,
                rev_kind_w,
                rev_conf_w,
                wakeup_trigger_frac,
                wakeup_win_frac,
                wakeup_mag_mean,
            ) = _generate_wakeup_counterfactual_branch(
                policy=policy,
                frozen_b=frozen_b,
                sim_state_0=st_clone,
                obs_v2_fork=obs_v2_fork,
                obs_st_after_0=obs_st_after_0,
                m5_after_0=m5_after_0,
                prior_b=prior_b,
                dt_b=dt_b,
                exec_act_0=exec_act_0,
                chunk_actions_p=chunk_actions_out,
                auth_fork=auth_fork,
                allow_wake=allow_wake,
                fork_tick=k_fork,
                search_seed=int(search_seed),
                h_roll_eff=h_roll_eff,
                gamma_eff=gamma_eff,
                cfg=cfg_use,
                unpaired_obs=unpaired_obs,
                calm=calm,
                value_head=value_head,
                device=dev,
                max_parallel_envs=max_parallel_envs,
                h_roll_u_list=h_roll_u_list,
                h_no_prune_u_list=h_no_prune_u_wake,
                gamma_u_64=gamma_u_replay,
            )
            (
                rev_obs_v2_out,
                rev_actions_out,
                rev_auth_mask_out,
                rev_valid_mask_out,
                rev_shock_tau_out,
                rev_shock_kind_out,
                rev_confidence_out,
            ) = _merge_counterfactual_branches(
                obs_v2_fork=obs_v2_fork,
                rev_obs_r=rev_obs_r,
                rev_act_r=rev_act_r,
                rev_auth_r=rev_auth_r,
                rev_valid_r=rev_valid_r,
                rev_tau_r=rev_tau_r,
                rev_kind_r=rev_kind_r,
                rev_conf_r=rev_conf_r,
                rev_obs_w=rev_obs_w,
                rev_act_w=rev_act_w,
                rev_auth_w=rev_auth_w,
                rev_valid_w=rev_valid_w,
                rev_tau_w=rev_tau_w,
                rev_kind_w=rev_kind_w,
                rev_conf_w=rev_conf_w,
            )
        elif dense_chunk_cfg > 1:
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
            blind_chunk_gate = blind_ent_gate
            is_hold_win = is_hold_win_all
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
            if use_handback:
                eff_chunk_cap_b = m_target_t
            else:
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
                is_hold_win_all.to(torch.float64).mean(),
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
            "persist_midpoint_revised_frac": float(persist_midpoint_revised_frac),
            "revise_trigger_frac": float(revise_trigger_frac),
            "revise_win_frac": float(revise_win_frac),
            "wakeup_trigger_frac": float(wakeup_trigger_frac),
            "wakeup_win_frac": float(wakeup_win_frac),
            "wakeup_mag_mean": float(wakeup_mag_mean),
        }
        if bool(force_full_eval):
            stats["force_full_eval"] = 1.0
        if use_handback and hb_cand_tier is not None:
            best_tier_u = hb_cand_tier[best_idx]
            best_exec_u = cand_exec_len[ar_b, best_idx]
            stats["handback_consistent_eval"] = 1.0
            stats["handback_t0_veto_frac"] = float(handback_t0_veto_frac)
            stats["handback_tier1_win_frac"] = float((best_tier_u == 1).to(torch.float64).mean().item())
            stats["handback_tier2_win_frac"] = float((best_tier_u == 2).to(torch.float64).mean().item())
            stats["handback_best_exec_len_mean"] = float(best_exec_u.to(torch.float64).mean().item())
            stats["handback_blind_conf_zeroed_frac"] = float(handback_blind_conf_zeroed_frac)
            stats["handback_cand_exec_len_max_tier2"] = (
                int(cand_exec_len[:, hb_cand_tier == 2].amax().item())
                if bool((hb_cand_tier == 2).any().item())
                else 0
            )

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
            rev_obs_v2=rev_obs_v2_out,
            rev_actions=rev_actions_out,
            rev_auth_mask=rev_auth_mask_out,
            rev_valid_mask=rev_valid_mask_out,
            rev_shock_tau=rev_shock_tau_out,
            rev_shock_kind=rev_shock_kind_out,
            rev_confidence=rev_confidence_out,
        )
    finally:
        policy.train(was_training)
