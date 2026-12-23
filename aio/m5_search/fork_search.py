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
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from aio.m4.core_v5 import M5Policy, M5State
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
)
from aio.m4.obs_v2 import (
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m5_search.belief_forks import (
    assign_crn_search_seeds,
    build_belief_sister_worlds,
    make_causal_eval_batch,
)
from aio.m5_search.diff_proposal import (
    DiffProposalConfig,
    DiffProposalResult,
    propose_belief_grad_candidates,
    propose_belief_grad_result,
)
from aio.m5_search.horizon_adapt import (
    DelayHorizonProfile,
    compute_causal_delay_horizon,
)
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
    stats: dict[str, float]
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
    K = max(2, int(cfg.n_candidates))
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
    hold_len = max(1, int(h_roll_eff) if h_roll_eff is not None else int(cfg.horizon_ticks))
    hold_len_b = torch.full((b,), hold_len, device=dev, dtype=torch.long)
    hold_exec_b = torch.where(blind_b, ones_b, hold_len_b)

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
        for ci in range(n_coord_slots):
            mv_j = (rot_offset + (ci // 2)) % max(1, m)
            sgn_base = torch.where(dir_pub[:, mv_j].abs() > 0.5, dir_pub[:, mv_j], torch.ones((b,), device=dev))
            step_dir = sgn_base if (ci % 2 == 0) else -sgn_base
            step_mag = coord_mags[(ci // 2) % len(coord_mags)]
            is_fine_coord = step_mag <= (0.35 * delta + 1e-6)
            m_c = torch.zeros((b, L, m), device=dev, dtype=torch.float32)
            a_c = a_orig.clone()
            a_c[:, mv_j] = (a_c[:, mv_j] + step_mag * step_dir * auth_f[:, mv_j]).clamp(-1.0, 1.0)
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
) -> dict[str, torch.Tensor]:
    """Vectorized Hflash rollout of `B * W * K` branches (chunked safely if `B * W * K > max_parallel_envs`)."""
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
    use_fhh = bool(getattr(cfg, "full_horizon_hold", False))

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
    }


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
) -> dict[str, torch.Tensor]:
    """Evaluate `cand_macro (B, K, L, M)` across `n_mc_noise` disturbance draws & aggregate over belief worlds."""
    b = int(n_units)
    w = int(n_worlds)
    k_cnt = int(cand_macro.shape[1])
    h_roll = max(1, int(cfg.horizon_ticks) if h_roll_eff is None else int(h_roll_eff))
    n_mc = max(1, int(cfg.n_mc_noise)) if cfg.resample_future_disturbances else 1
    sim_dev = sister_batch_bw.device

    idx_bwk = torch.arange(b * w, device=sim_dev, dtype=torch.long).repeat_interleave(k_cnt)
    eval_batch_bwk = sister_batch_bw.select_units(idx_bwk)

    rc_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    tv_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    tr_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    q_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    surv_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)
    sticks_acc = torch.zeros((b, w, k_cnt), device=device, dtype=torch.float64)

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
        )
        surv_f = res["survived"].to(torch.float64)
        sticks_f = res["survival_ticks"].to(torch.float64)
        # Strict trip/fail penalty: surviving strictly beats tripping & later trip strictly beats earlier trip
        trip_pen = (1.0 - surv_f) * (float(L_FAIL) * (float(h_roll) - sticks_f + 1.0))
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
    cand_survived = surv_prob >= (1.0 - 0.05)     # (B, K) bool: unsafe if >=5% belief mass trips!
    cand_survival_ticks = (bw * sticks_bwk).sum(dim=1).round().to(torch.long)

    return {
        "cand_rollout_cost": cand_rollout_cost,
        "cand_tail_value": cand_tail_value,
        "cand_tail_raw": cand_tail_raw,
        "cand_q": cand_q,
        "surv_prob": surv_prob,
        "cand_survived": cand_survived,
        "cand_survival_ticks": cand_survival_ticks,
    }


def _lexicographic_order(
    cand_q: torch.Tensor,
    cand_survived: torch.Tensor,
    surv_prob: torch.Tensor,
    cand_survival_ticks: torch.Tensor,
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
        med_other = torch.median(other_q, dim=1).values
        margin_other = med_other - orig_q_64
        med_beats_thr = margin_other > tie_thresh
        any_other_trip = (~cand_surv[:, 1:]).any(dim=1)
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
        disc_pow = float(gamma_eff)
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
            elif bool(getattr(cfg, "full_horizon_hold", False)):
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
            v_tau = ((target_value_64 - cum_cost) / max(disc_pow, 1e-12)).clamp_min(0.0)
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
                disc_pow *= float(gamma_eff)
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
    horizon_profile: Optional[DelayHorizonProfile] = None
    if bool(getattr(cfg_use, "adaptive_horizon", False)):
        horizon_profile = compute_causal_delay_horizon(
            batch,
            sim_state,
            k_fork,
            base_horizon=max(1, int(cfg_use.horizon_ticks)),
            max_horizon=max(1, int(getattr(cfg_use, "max_adaptive_horizon", 144))),
            base_diff_horizon=max(1, int(getattr(cfg_use, "diff_grad_horizon", 12))),
            max_diff_horizon=max(1, int(getattr(cfg_use, "max_adaptive_diff_horizon", 136))),
            base_gamma=float(cfg_use.gamma),
            refresh=max(1, int(policy.cfg.refresh)),
        )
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
            return_plans=True,
        )
        L_plan = int(cand_plan.shape[2])

        # 3b. Opt-in training-only belief-averaged differentiable Hflash gradient candidates
        #     Supports BOTH legacy 1-param persistent shift AND V4 4-knot lead-lag multi-knot plans!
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
                avail_slots = [idx_k for idx_k in range(K - 1, 1, -1) if idx_k not in protected]
                n_prop = int(prop_res.cand_macro.shape[1])
                inject_slots = list(reversed(avail_slots[:n_prop]))
                if inject_slots:
                    cand_macro = cand_macro.clone()
                    cand_plan = cand_plan.clone()
                    cand_blend = cand_blend.clone()
                    cand_exec_len = cand_exec_len.clone()
                    kinds_list = list(cand_kinds)
                    valid_u = prop_res.valid_unit_mask.to(device=dev, dtype=torch.bool)
                    active_u = prop_res.active_grad_mask.to(device=dev, dtype=torch.bool)
                    has_mk_plans = (prop_res.cand_plans is not None) and use_mk

                    if has_mk_plans:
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
                        full_diff_b = torch.full((b,), l_diff, device=dev, dtype=torch.long)
                        # Known/identified/partial-prior active units execute full multi-knot plan;
                        # fully-blind unexcited units (`~active_u & is_blind_unit`) stay at exec_len = 1!
                        mk_exec_b = torch.where(active_u, full_diff_b, diff_exec)
                        ones_bl = torch.ones((b, l_diff), device=dev, dtype=cand_blend.dtype)
                        zeros_bl_tail = torch.zeros((b, L_plan - l_diff), device=dev, dtype=cand_blend.dtype)
                        for s_i, slot_idx in enumerate(inject_slots):
                            cand_macro[:, slot_idx] = torch.where(
                                valid_u[:, None, None],
                                prop_res.cand_macro[:, s_i].to(device=dev, dtype=cand_macro.dtype),
                                cand_macro[:, slot_idx],
                            )
                            cand_plan[:, slot_idx, :l_diff, :] = torch.where(
                                valid_u[:, None, None],
                                prop_res.cand_plans[:, s_i].to(device=dev, dtype=cand_plan.dtype),
                                cand_plan[:, slot_idx, :l_diff, :],
                            )
                            cand_blend[:, slot_idx, :l_diff] = torch.where(
                                valid_u[:, None],
                                ones_bl,
                                cand_blend[:, slot_idx, :l_diff],
                            )
                            if L_plan > l_diff:
                                cand_blend[:, slot_idx, l_diff:] = torch.where(
                                    valid_u[:, None],
                                    zeros_bl_tail,
                                    cand_blend[:, slot_idx, l_diff:],
                                )
                            cand_exec_len[:, slot_idx] = torch.where(
                                valid_u,
                                mk_exec_b,
                                cand_exec_len[:, slot_idx],
                            )
                            lbl_i = prop_res.cand_labels[s_i] if s_i < len(prop_res.cand_labels) else f"s{s_i + 1}"
                            kinds_list[slot_idx] = f"diff_plan_{lbl_i}"
                    else:
                        scales_used = prop_res.step_scales
                        rho_d = float(getattr(cfg_use, "shift_decay_rho", 0.85))
                        rho_pows_d = torch.tensor(
                            [1.0] + [rho_d ** tau for tau in range(1, L_plan)],
                            device=dev,
                            dtype=cand_blend.dtype,
                        )[None, :].expand(b, L_plan)
                        for s_i, slot_idx in enumerate(inject_slots):
                            pm_i = prop_res.cand_macro[:, s_i].to(device=dev, dtype=cand_macro.dtype)
                            cand_macro[:, slot_idx] = torch.where(
                                valid_u[:, None, None],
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
                                valid_u[:, None, None],
                                plan_i,
                                cand_plan[:, slot_idx],
                            )
                            cand_blend[:, slot_idx] = torch.where(
                                valid_u[:, None],
                                blend_i,
                                cand_blend[:, slot_idx],
                            )
                            cand_exec_len[:, slot_idx] = torch.where(
                                valid_u,
                                diff_exec,
                                cand_exec_len[:, slot_idx],
                            )
                            eta_lbl = f"{float(scales_used[s_i]):.2f}".replace(".", "p")
                            kinds_list[slot_idx] = f"belief_grad_{eta_lbl}"
                    cand_kinds = tuple(kinds_list)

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
        )

        # 4. Optional CEM Refinement Rounds (r = 1 .. cem_rounds - 1) on SAME causal eval batch!
        if cem_rounds >= 2 and K >= 4:
            auth_f = auth_fork.to(device=dev, dtype=torch.float32)
            ones_b = torch.ones((b,), device=dev, dtype=torch.long)
            full_L_b = torch.full((b,), L, device=dev, dtype=torch.long)
            blind_or_L = torch.where(is_blind_unit, ones_b, full_L_b)
            ar_b = torch.arange(b, device=dev, dtype=torch.long)

            for r_idx in range(1, cem_rounds):
                order = _lexicographic_order(
                    ev["cand_q"], ev["cand_survived"], ev["surv_prob"], ev["cand_survival_ticks"]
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
                )

                # Merge previous pool (0..K-1) + new CEM candidates (K..K+n_new-1) monotonically:
                # Keep slot 0 = orig, slot 1 = hold, and top K-2 best candidates from {2..K+n_new-1}
                pool_macro = torch.cat((cand_macro, new_macro), dim=1)
                pool_plan = torch.cat((cand_plan, new_plan), dim=1)
                pool_blend = torch.cat((cand_blend, new_blend), dim=1)
                pool_exec = torch.cat((cand_exec_len, new_exec), dim=1)
                pool_ev = {
                    key: torch.cat((ev[key], ev_new[key]), dim=1)
                    for key in ev.keys()
                }

                # Rank candidates 2..end monotonically so orig(0) and hold(1) stay anchored at 0, 1
                sub_order = _lexicographic_order(
                    pool_ev["cand_q"][:, 2:],
                    pool_ev["cand_survived"][:, 2:],
                    pool_ev["surv_prob"][:, 2:],
                    pool_ev["cand_survival_ticks"][:, 2:],
                ) + 2  # (B, K - 2 + n_new)
                keep_rest = sub_order[:, : K - 2]  # (B, K - 2)
                keep_01 = torch.tensor([[0, 1]], device=dev, dtype=torch.long).expand(b, 2)
                keep_idx = torch.cat((keep_01, keep_rest), dim=1)  # (B, K)

                cand_macro = pool_macro[ar_b[:, None], keep_idx].contiguous()
                cand_plan = pool_plan[ar_b[:, None], keep_idx].contiguous()
                cand_blend = pool_blend[ar_b[:, None], keep_idx].contiguous()
                cand_exec_len = pool_exec[ar_b[:, None], keep_idx].contiguous()
                ev = {key: val[ar_b[:, None], keep_idx].contiguous() for key, val in pool_ev.items()}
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

        order_final = _lexicographic_order(cand_q_64, cand_surv, surv_prob_64, cand_sticks)
        raw_best_idx = order_final[:, 0]  # (B,) long

        ar_b = torch.arange(b, device=dev, dtype=torch.long)
        orig_q_64 = cand_q_64[:, 0]
        raw_best_q_64 = cand_q_64[ar_b, raw_best_idx]

        any_surv = cand_surv.any(dim=1)  # (B,) bool
        orig_surv = cand_surv[:, 0]
        best_surv_tier_mask = torch.where(
            any_surv[:, None],
            cand_surv,
            (surv_prob_64 >= surv_prob_64.amax(dim=1, keepdim=True) - 1e-6)
            & (cand_sticks >= cand_sticks.amax(dim=1, keepdim=True)),
        )  # (B, K) bool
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
        )

        # Exact TwoHot Bellman value target:
        #   survived -> cand_rollout_cost[b, best] + gamma_eff^H_eff * cand_tail_raw[b, best]
        #   failed/tripped -> exact clipped L_FAIL * effective_horizon
        eff_horizon = (
            (1.0 - (gamma_eff ** h_roll_eff)) / (1.0 - gamma_eff)
            if abs(1.0 - gamma_eff) > 1e-9
            else float(h_roll_eff)
        )
        fail_target_val = float(L_FAIL) * eff_horizon

        best_surv = cand_surv[ar_b, best_idx]
        best_rc = cand_rc_64[ar_b, best_idx]
        best_tr = cand_tr_64[ar_b, best_idx]
        surv_target_val = best_rc + (gamma_eff ** h_roll_eff) * best_tr
        target_value_64 = torch.where(best_surv, surv_target_val, torch.full_like(surv_target_val, fail_target_val))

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
                if (bool(getattr(cfg_use, "adaptive_horizon", False)) and is_long_delay and dense_chunk_cfg >= 8)
                else dense_chunk_cfg
            )
            m_target = max(1, min(dense_chunk_eff, h_roll_eff))
            # STRICT ART. 3 WORLD-BRANCHING GATE:
            # Units with unresolved POMDP belief entropy (`W >= 2 and H > 0.05`) or non-surviving winner
            # are STRICTLY locked to `M_b = 1` (root tick tau=0 only!).
            # Active-improvement forks AND calm-hold confirmations (`best_idx == 1` hold winner, or
            # `best_idx == 0` calm low-cost confirmation with `orig_q <= 1.0 & best_q <= orig_q + 1e-6`)
            # receive equal dense-chunk supervision (`M_b = min(dense_chunk_eff, h_roll_eff, best_sticks_b)`).
            blind_chunk_gate = (w_cnt >= 2) & (belief_entropy.to(device=dev) > 0.05)
            is_hold_win = best_idx == 1
            is_calm_confirm = (best_idx == 0) & (orig_q_64 <= 1.0) & (best_q_64 <= orig_q_64 + 1e-6)
            allow_chunk = (~blind_chunk_gate) & best_surv & (genuine_improve | is_hold_win | is_calm_confirm)
            best_exec_b = cand_exec_len[ar_b, best_idx]
            best_sticks_b = cand_sticks[ar_b, best_idx]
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
            )

        hold_1step_idx = cand_kinds.index("hold_1step") if "hold_1step" in cand_kinds else -1
        hold_1step_win_t = (
            (best_idx == hold_1step_idx).to(torch.float64).mean()
            if hold_1step_idx >= 0
            else torch.zeros((), device=dev, dtype=torch.float64)
        )
        stat_vals = (
            torch.stack(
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
            .detach()
            .cpu()
            .tolist()
        )
        stats: dict[str, float] = {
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
            "n_belief_worlds": float(w_cnt),
            "n_candidates": float(K),
            "cem_rounds": float(cem_rounds),
            "h_roll_eff": float(h_roll_eff),
            "h_diff_eff": float(h_diff_eff),
            "gamma_eff": float(gamma_eff),
            "is_long_delay": float(1.0 if is_long_delay else 0.0),
            "plan_len": float(L_plan),
            "mean_chunk_len": float(mean_chunk_len),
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
