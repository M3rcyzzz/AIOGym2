"""#584 Pillar 3B: Simulation-Only Local-Fork Counterfactual Action-Comparison Replay & Aux Loss.

Training/simulation-only module (ZERO deploy imports or deploy-controller dependencies!).

Scientific guarantees matching #584 Pillar 3B:
  1. **Strict Simulation-Only Counterfactual Forking** (`generate_local_action_comparisons`):
     - Field/historical actions are used ONLY as causal prehistory warmup (`0 .. t_f - 1`);
       cloning and local action forking operate strictly inside Hflash simulation.
     - At fork tick `t_f`, clones the EXACT identical `ProcessBatch` (including identical
       stateless SplitMix64 future exogenous disturbances, setpoint trajectories, caps, wiring,
       and declarative faults), `SimState`, `ObsV2State`, and `M5State` across `K` local branches:
         * Branch `0`: original proposed action `a_0 = mu_frozen(t_f)` (clipped via public write auth)
         * Branches `1..K-1`: local `+/- delta` perturbations strictly on writable MVs (`auth_mask == 1`),
           cleanly clipped via `compute_public_write_auth_and_clip`.
     - **Identical Frozen Continuation**: For EVERY tick `t = t_f + 1 .. t_f + H_phys - 1` over the
       exact fixed physical duration `H_phys = round(horizon_phys_s / dt)`, ALL branches are rolled
       forward by the EXACT SAME frozen snapshot policy (deterministic `mu`, `torch.no_grad()`,
       zero noise, zero privileged inputs).
  2. **Strict Lexicographic Ranking & Bias-Free 4-Bucket Retention** (`rank_comparison_branches`):
     - Tier 1 (Real Termination First):
       `survived > safety_trip (ranked by strictly longer survival time) > hard_fail (longer survival)`.
     - Tier 2 (Fixed-Horizon Physical Performance):
       Among equally surviving branches, lower cumulative physical operational cost over exact
       `H_phys` wins, gated by configurable relative/absolute tie margin (`tie_rel_tol`, `tie_abs_tol`).
     - Retains and classifies ALL 4 outcome buckets honestly (ZERO cherry-picking!):
       `"perturbation_wins"`, `"original_wins"`, `"all_failed"`, `"tie"`.
  3. **Diverging-Action-Only Separate Auxiliary Preference Loss** (`compute_action_compare_aux_loss`):
     - Evaluates `policy.step_act` ONLY at the single fork decision tick `t_f` using detached
       `m5_state_fork` (NEVER imitating post-fork trajectory ticks `t_f + 1 .. t_f + H_phys - 1`!).
     - Applies Bradley-Terry / margin pairwise preference loss STRICTLY on `diverging_mv_mask`
       (exact `0.0` gradient on non-diverging MVs and non-authorized MVs).
     - Explicitly gates and discounts stale samples by `(current_policy_version - rejudged_version)`
       and skips samples beyond `max_version_lag` until re-judged.
     - Strictly an independent auxiliary loss term — NEVER mixed into `logp_old` or PPO IS ratios!
  4. **Versioned Balanced Replay Buffer & Periodic Re-Judger**
     (`ActionComparisonReplayBuffer`, `rejudge_stale_samples`):
     - Bounded per-bucket ring buffers with balanced quotas so `"original_wins"` and `"all_failed"`
       are NEVER silently evicted by bursts of `"perturbation_wins"` or `"tie"`.
     - Re-runs exact fixed-horizon continuations from deterministic `SimForkSnapshot`s under a
       NEW frozen `current_policy`, updates `rejudged_version`, reclassifies/drops invalidated
       records, and reports exact `flip_count` / `rejudge_flip_rate` and bucket transitions.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
from typing import Any, Literal, Mapping, Optional, Sequence, Union
import warnings

import torch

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
    stack_obs_v2_steps,
)
from aio.m4.temporal_v5 import LearnedPairState
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.work_order import splitmix64_u64

OutcomeKind = Literal["perturbation_wins", "original_wins", "all_failed", "tie"]
BranchStatus = Literal["survived", "safety_trip", "hard_fail"]
RankingTier = Literal["survival_tier", "survival_time", "cost_tier", "none"]
BranchKind = Literal[
    "original",
    "hold",
    "feasible_inward",
    "joint_plus",
    "joint_minus",
    "single_mv_delta",
]
PerturbationMode = Literal["single_mv", "subset_mvs", "hold_inward_joint"]

OUTCOME_KINDS: tuple[OutcomeKind, ...] = (
    "perturbation_wins",
    "original_wins",
    "all_failed",
    "tie",
)

BRANCH_KINDS: tuple[BranchKind, ...] = (
    "original",
    "hold",
    "feasible_inward",
    "joint_plus",
    "joint_minus",
    "single_mv_delta",
)

_STATUS_TIER: dict[BranchStatus, int] = {
    "hard_fail": 0,
    "safety_trip": 1,
    "survived": 2,
}

_NEXT_SAMPLE_ID: int = 1


def _alloc_sample_id() -> int:
    global _NEXT_SAMPLE_ID
    sid = _NEXT_SAMPLE_ID
    _NEXT_SAMPLE_ID += 1
    return sid


def _mix_u64(*parts: int) -> int:
    acc = 0x9E3779B97F4A7C15
    for p in parts:
        acc = splitmix64_u64(acc ^ (int(p) & ((1 << 64) - 1)))
    return acc


# ==============================================================================
# Pure-Tensor State Selection, Stacking & Device Helpers
# ==============================================================================
def compute_fixed_physical_horizon_ticks(
    dt: Union[float, torch.Tensor],
    horizon_phys_s: float,
    *,
    min_ticks: int = 1,
    max_ticks: Optional[int] = None,
) -> Union[int, torch.Tensor]:
    """Convert fixed physical horizon `horizon_phys_s` (seconds) to decision ticks `round(H_s / dt)`.

    Guarantees fixed physical duration across differing `dt` (e.g. `horizon_phys_s=64.0`:
    `dt=1.0s -> 64 ticks`, `dt=2.0s -> 32 ticks`), with explicit floor `min_ticks >= 1`
    and optional upper cap `max_ticks`.
    """
    h_s = float(horizon_phys_s)
    if not math.isfinite(h_s) or h_s <= 0.0:
        raise ValueError(f"horizon_phys_s must be finite and > 0, got {horizon_phys_s!r}")
    lo = int(min_ticks)
    if lo < 1:
        raise ValueError(f"min_ticks must be >= 1, got {min_ticks!r}")
    hi = None if max_ticks is None else int(max_ticks)
    if hi is not None and hi < lo:
        raise ValueError(f"max_ticks ({hi}) must be >= min_ticks ({lo})")

    if isinstance(dt, torch.Tensor):
        dt_f = dt.to(dtype=torch.float64).clamp_min(1e-9)
        ticks = torch.round(h_s / dt_f).to(dtype=torch.long).clamp_min(lo)
        if hi is not None:
            ticks = ticks.clamp_max(hi)
        return ticks

    dt_val = float(dt)
    if not math.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt!r}")
    ticks_i = max(lo, int(round(h_s / dt_val)))
    if hi is not None:
        ticks_i = min(hi, ticks_i)
    return ticks_i


def _select_obs_v2_state(st: ObsV2State, idx: torch.Tensor) -> ObsV2State:
    idx_dev = idx.to(device=st.prev_cv.device, dtype=torch.long)
    return ObsV2State(
        prev_cv=st.prev_cv[idx_dev].detach().clone(),
        prev_cv_valid=st.prev_cv_valid[idx_dev].detach().clone(),
        prev_ref=st.prev_ref[idx_dev].detach().clone(),
        prev_dy_tol=st.prev_dy_tol[idx_dev].detach().clone(),
        prev_dy_valid=st.prev_dy_valid[idx_dev].detach().clone(),
        flat_run=st.flat_run[idx_dev].detach().clone(),
        prev_mv_acc=st.prev_mv_acc[idx_dev].detach().clone(),
        prev_mv_valid=st.prev_mv_valid[idx_dev].detach().clone(),
        act_slip_ema=st.act_slip_ema[idx_dev].detach().clone(),
    )


def _obs_v2_state_to(st: ObsV2State, device: Union[str, torch.device]) -> ObsV2State:
    dev = torch.device(device)
    return ObsV2State(
        prev_cv=st.prev_cv.detach().to(device=dev).clone(),
        prev_cv_valid=st.prev_cv_valid.detach().to(device=dev).clone(),
        prev_ref=st.prev_ref.detach().to(device=dev).clone(),
        prev_dy_tol=st.prev_dy_tol.detach().to(device=dev).clone(),
        prev_dy_valid=st.prev_dy_valid.detach().to(device=dev).clone(),
        flat_run=st.flat_run.detach().to(device=dev).clone(),
        prev_mv_acc=st.prev_mv_acc.detach().to(device=dev).clone(),
        prev_mv_valid=st.prev_mv_valid.detach().to(device=dev).clone(),
        act_slip_ema=st.act_slip_ema.detach().to(device=dev).clone(),
    )


def _select_obs_v2_step(step: ObsV2Step, idx: torch.Tensor) -> ObsV2Step:
    idx_dev = idx.to(device=step.cv_feat.device, dtype=torch.long)
    return ObsV2Step(
        cv_feat=step.cv_feat[idx_dev].detach().clone(),
        mv_feat=step.mv_feat[idx_dev].detach().clone(),
        dy_innov=step.dy_innov[idx_dev].detach().clone(),
        d2y_innov=step.d2y_innov[idx_dev].detach().clone(),
        du_innov=step.du_innov[idx_dev].detach().clone(),
        cv_mask=step.cv_mask[idx_dev].detach().clone(),
        mv_mask=step.mv_mask[idx_dev].detach().clone(),
        is_dv=step.is_dv[idx_dev].detach().clone(),
        is_flat=step.is_flat[idx_dev].detach().clone(),
        err_eff=step.err_eff[idx_dev].detach().clone(),
        viol_lo=step.viol_lo[idx_dev].detach().clone(),
        viol_hi=step.viol_hi[idx_dev].detach().clone(),
        log_stiff=step.log_stiff[idx_dev].detach().clone(),
        cv_weight=step.cv_weight[idx_dev].detach().clone(),
        mv_auth=step.mv_auth[idx_dev].detach().clone(),
    )


def _cat_obs_v2_steps(steps: Sequence[ObsV2Step], device: torch.device) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=torch.cat([s.cv_feat for s in steps], dim=0).to(device=device),
        mv_feat=torch.cat([s.mv_feat for s in steps], dim=0).to(device=device),
        dy_innov=torch.cat([s.dy_innov for s in steps], dim=0).to(device=device),
        d2y_innov=torch.cat([s.d2y_innov for s in steps], dim=0).to(device=device),
        du_innov=torch.cat([s.du_innov for s in steps], dim=0).to(device=device),
        cv_mask=torch.cat([s.cv_mask for s in steps], dim=0).to(device=device),
        mv_mask=torch.cat([s.mv_mask for s in steps], dim=0).to(device=device),
        is_dv=torch.cat([s.is_dv for s in steps], dim=0).to(device=device),
        is_flat=torch.cat([s.is_flat for s in steps], dim=0).to(device=device),
        err_eff=torch.cat([s.err_eff for s in steps], dim=0).to(device=device),
        viol_lo=torch.cat([s.viol_lo for s in steps], dim=0).to(device=device),
        viol_hi=torch.cat([s.viol_hi for s in steps], dim=0).to(device=device),
        log_stiff=torch.cat([s.log_stiff for s in steps], dim=0).to(device=device),
        cv_weight=torch.cat([s.cv_weight for s in steps], dim=0).to(device=device),
        mv_auth=torch.cat([s.mv_auth for s in steps], dim=0).to(device=device),
    )


def _select_m5_state(st: M5State, idx: torch.Tensor) -> M5State:
    out = st.detach().index_select(idx, dim=0).clone()
    out.cached_edge_proj = None
    return out


def _m5_state_to(st: M5State, device: Union[str, torch.device]) -> M5State:
    out = st.detach().to(device=torch.device(device)).clone()
    out.cached_edge_proj = None
    return out


def _cat_m5_states(states: Sequence[M5State], device: torch.device) -> M5State:
    detached = [s.detach() for s in states]
    out = M5State.cat_batch(detached, dim=0, strict_tick=False).to(device=device)
    out.cached_edge_proj = None
    return out


def compute_policy_fingerprint(policy: M5Policy) -> str:
    """Compute deterministic SHA-256 fingerprint of `policy`'s config, parameters, and buffers."""
    h = hashlib.sha256()
    cfg_json = json.dumps(policy.cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    h.update(cfg_json.encode("utf-8"))
    with torch.no_grad():
        for name, p in policy.named_parameters():
            h.update(b"\x00P:")
            h.update(name.encode("utf-8"))
            t = p.detach().to(device="cpu").contiguous()
            h.update(str((tuple(t.shape), str(t.dtype))).encode("utf-8"))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        for name, buf in policy.named_buffers():
            h.update(b"\x00B:")
            h.update(name.encode("utf-8"))
            t = buf.detach().to(device="cpu").contiguous()
            h.update(str((tuple(t.shape), str(t.dtype))).encode("utf-8"))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _opaque_latent_state_norms(st: M5State) -> tuple[float, float]:
    """Quantify (Linf, L2) norm of policy-weight-dependent opaque latent tensors in `st`."""
    tensors: list[torch.Tensor] = [
        st.ms_e1,
        st.ms_e2,
        st.gru_h,
        st.cached_edge,
        st.cached_ctx_cv,
        st.cached_ctx_mv,
    ]
    if st.glr_h is not None:
        tensors.append(st.glr_h)
    if st.intent_h is not None:
        tensors.append(st.intent_h)
    if st.learned_pair_state is not None:
        tensors.extend(st.learned_pair_state.to_tuple())
    linf = 0.0
    l2_sq = 0.0
    for t in tensors:
        if t.numel() > 0:
            tf = t.detach().float()
            linf = max(linf, float(tf.abs().amax().item()))
            l2_sq += float(tf.pow(2).sum().item())
    return linf, math.sqrt(l2_sq)


def _build_prior_for_mode(
    obs: Mapping[str, Any],
    *,
    prior_mode: Literal["full", "primary_only", "mixed", "none"],
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    if prior_mode == "none":
        return build_prior_v2_from_public_obs(obs, is_paired=False, device=device, unbatched=False)
    if prior_mode == "primary_only":
        obs_p = dict(obs)
        obs_p.pop("pair_sign", None)
        return build_prior_v2_from_public_obs(obs_p, is_paired=True, device=device, unbatched=False)
    prior = build_prior_v2_from_public_obs(obs, is_paired=True, device=device, unbatched=False)
    if prior_mode == "mixed":
        b, c, m, _ = prior.shape
        g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        keep = (torch.rand((b, c, m), generator=g) > 0.5).to(device=device)
        drop = (prior[..., 0] > 0.5) & (~keep)
        s_dir = torch.where(drop, torch.zeros_like(prior[..., 1]), prior[..., 1])
        d_kn = torch.where(drop, torch.zeros_like(prior[..., 2]), prior[..., 2])
        return torch.stack((prior[..., 0], s_dir, d_kn), dim=-1)
    return prior


def _causal_prehistory_action(
    obs: Mapping[str, Any],
    *,
    mode: str,
    k: int,
    b: int,
    m: int,
    gen: torch.Generator,
    pi_int: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate strictly causal bounded warmup moves for simulation prehistory `0 .. prehistory_steps - 1`."""
    if mode == "zero":
        z = torch.zeros((b, m), device=device, dtype=torch.float32)
        return z, pi_int
    if mode == "prbs":
        if (k % 3) == 0:
            raw = torch.randint(0, 2, (b, m), generator=gen, device="cpu").float() * 2.0 - 1.0
            amp = 0.25 + 0.35 * torch.rand((b, m), generator=gen, device="cpu")
            a = (raw * amp).to(device=device)
            return a, a
        return pi_int, pi_int
    if mode == "random":
        step_r = torch.randn((b, m), generator=gen, device="cpu").to(device=device) * 0.35
        a = (0.5 * pi_int + step_r).clamp(-0.7, 0.7)
        return a, a

    cv_val = obs["cv_value"].to(device=device, dtype=torch.float32)
    cv_tgt = obs["cv_target"].to(device=device, dtype=torch.float32)
    cv_tol = obs["cv_tol"].to(device=device, dtype=torch.float32).clamp_min(1e-6)
    cv_ok = obs["cv_known"].to(device=device, dtype=torch.float32)
    cv_m = obs["cv_mask"].to(device=device, dtype=torch.float32)
    is_dv = obs["cv_is_dv"].to(device=device, dtype=torch.float32)
    err = ((cv_tgt - cv_val) / cv_tol).clamp(-5.0, 5.0) * cv_ok * cv_m * (1.0 - is_dv)

    pairing = obs["pairing"].to(device=device, dtype=torch.float32)
    gs = obs["gain_sign"].to(device=device, dtype=torch.float32)
    w_cm = pairing * gs[:, None, :]
    denom = pairing.sum(dim=1).clamp_min(1.0)
    mv_err = torch.einsum("bc,bcm->bm", err, w_cm) / denom
    next_int = (0.92 * pi_int + 0.08 * mv_err).clamp(-2.0, 2.0)
    a = (0.20 * mv_err + 0.10 * next_int).clamp(-0.75, 0.75)
    if mode == "confounded_pi":
        shared = torch.randn((b, 1), generator=gen, device="cpu").to(device=device) * 0.22
        a = (a + shared).clamp(-0.85, 0.85)
    return a, next_int


# ==============================================================================
# Core Data Structures: BranchOutcome, BranchRanking, SimForkSnapshot, Sample
# ==============================================================================
@dataclass(frozen=True)
class BranchOutcome:
    """Fixed-horizon physical outcome of a single local-fork branch `k`."""

    branch_idx: int
    status: BranchStatus
    survival_ticks: int
    survival_time_s: float
    horizon_ticks: int
    dt: float
    cum_phys_cost: float
    mean_step_cost: float
    first_event_offset: Optional[int] = None
    action_delta_linf: float = 0.0
    perturbed_mv_idx: Optional[int] = None
    perturb_sign: int = 0
    branch_kind: Optional[str] = None

    @property
    def status_tier(self) -> int:
        return _STATUS_TIER[self.status]

    @property
    def survived(self) -> bool:
        return self.status == "survived"


@dataclass(frozen=True)
class BranchRanking:
    """Strict lexicographic ranking result across `K` local-fork branches."""

    outcome_kind: OutcomeKind
    ranking_tier: RankingTier
    winner_idx: Optional[int]
    loser_idxs: tuple[int, ...]
    ordered_idxs: tuple[int, ...]
    cost_gap_abs: float = 0.0
    cost_gap_rel: float = 0.0
    survival_gap_ticks: int = 0


@dataclass
class SimForkSnapshot:
    """Deterministic single-unit Hflash snapshot at fork tick `t_f` enabling exact re-judging.

    Strictly simulation-only (NEVER exported to deploy controllers). Stores exact single-unit
    `ProcessBatch` (carrying stateless PRNG seed, disturbances, faults, caps, wiring), pre-`t_f`
    `SimState`, pre-`t_f` `ObsV2State`, and pre-`t_f` `prev_req` on CPU.
    """

    batch_unit: ProcessBatch
    sim_state_fork: SimState
    obs_state_fork: ObsV2State
    prev_req_fork: torch.Tensor
    fork_tick: int
    horizon_ticks: int
    horizon_phys_s: float
    unpaired_obs: bool
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    cost_field: Literal["loss", "cost"] = "loss"
    calm: bool = False


@dataclass(frozen=True)
class CausalPrefixHistory:
    """Compact shared causal public prefix & execution history (`t = 0 .. fork_tick - 1`) for one unit.

    Stores ONLY pure-public causal inputs (all public obs/mask/auth/readback features via `obs_seq`,
    actual executed clipped actions `exec_actions`, public write-auth masks `auth_masks`, `prior`,
    and `dt`) — ZERO privileged plant state and ZERO source-policy opaque latent tensors. Shared by
    reference across all fork samples generated from the same base unit trajectory so any target
    policy can reconstruct its own gauge-consistent `M5State` from `policy.init_state(...)`.
    """

    obs_seq: Optional[ObsV2Step]      # (1, T_pre, ...) float32 CPU, or None when prefix_steps == 0
    exec_actions: torch.Tensor        # (1, T_pre, M) float32 CPU
    auth_masks: torch.Tensor          # (1, T_pre, M) bool CPU
    prior: torch.Tensor               # (1, C, M, 3) float32 CPU
    dt: torch.Tensor                  # (1,) float32 CPU
    prefix_steps: int
    ncv: int
    nmv: int


@dataclass
class ActionComparisonSample:
    """Single-tick local-fork counterfactual comparison sample at fork tick `t_f`.

    Stores ONLY the exact causal pre-fork context needed to evaluate the SINGLE diverging decision
    at tick `t_f` (NEVER post-fork observations or actions from ticks `t_f + 1 .. t_f + H_phys - 1`!).
    """

    obs_fork: ObsV2Step
    m5_state_fork: M5State
    prior: torch.Tensor                  # (1, C, M, 3) float32 CPU
    dt: torch.Tensor                     # (1,) float32 CPU
    auth_mask_fork: torch.Tensor         # (M,) bool CPU
    a_orig: torch.Tensor                 # (M,) float32 CPU (branch 0 clipped action)
    a_candidates: torch.Tensor           # (K, M) float32 CPU (branch 0 == a_orig)
    diverging_mv_mask: torch.Tensor      # (M,) bool CPU (True ONLY on perturbed writable MV(s))
    branch_outcomes: tuple[BranchOutcome, ...]
    outcome_kind: OutcomeKind
    winner_idx: Optional[int]
    loser_idxs: tuple[int, ...]
    policy_version: int
    rejudged_version: int
    created_step: int
    sim_fork_snapshot: Optional[SimForkSnapshot] = None
    ranking_tier: RankingTier = "none"
    fork_tick: int = 0
    horizon_ticks: int = 1
    horizon_phys_s: float = 64.0
    tie_rel_tol: float = 0.01
    tie_abs_tol: float = 1e-3
    sample_id: int = field(default_factory=_alloc_sample_id)
    rejudge_count: int = 0
    last_rejudge_flipped: bool = False
    orig_action_drift: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    policy_fingerprint: Optional[str] = None
    causal_prefix: Optional[CausalPrefixHistory] = None
    branch_kinds: tuple[str, ...] = ()

    @property
    def has_supervision(self) -> bool:
        return (
            self.winner_idx is not None
            and len(self.loser_idxs) > 0
            and bool(self.diverging_mv_mask.any().item())
        )


# ==============================================================================
# Canonical Fork Policy State Reconstruction (Gauge-Invariant Across Versions!)
# ==============================================================================
@torch.no_grad()
def reconstruct_fork_policy_states_batch(
    policy: M5Policy,
    samples: Sequence[ActionComparisonSample],
    *,
    device: Optional[Union[str, torch.device]] = None,
    use_bf16: bool = False,
    allow_legacy_same_policy: bool = True,
    allow_approx_state_mismatch: bool = False,
    policy_fingerprint: Optional[str] = None,
) -> tuple[list[M5State], list[dict[str, Any]]]:
    """Canonical fork `M5State` reconstruction for `samples` under target `policy` weights.

    Shared by BOTH `rejudge_sample` / `rejudge_stale_samples` AND `compute_action_compare_aux_loss`:
      - When `sample.causal_prefix` is present: ALWAYS reconstructs `M5State` cleanly from
        `policy.init_state(...)` by replaying the pure-public causal prefix `0 .. t_f - 1` under
        the CURRENT/TARGET `policy` weights (gauge-invariant across weight/sign symmetries and
        valid across policy versions, temporal modes, and pair-memory modes!).
      - When `sample.causal_prefix` is absent (legacy / stripped): strictly enforces same-weight
        identity via `policy_fingerprint` match, raising `ValueError` on mismatch unless
        `allow_approx_state_mismatch=True` is explicitly passed (which emits a quantified
        `RuntimeWarning` and returns mismatch norm diagnostics).
    """
    if not samples:
        return [], []

    dev = torch.device(device) if device is not None else next(policy.parameters()).device
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")

    out_states: list[Optional[M5State]] = [None] * len(samples)
    out_diags: list[Optional[dict[str, Any]]] = [None] * len(samples)

    # Deduplicate shared CausalPrefixHistory objects by id() and group by (ncv, nmv, prefix_steps)
    prefix_by_id: dict[int, CausalPrefixHistory] = {}
    prefix_users: dict[int, list[int]] = {}
    legacy_indices: list[int] = []

    for i, s in enumerate(samples):
        pref = s.causal_prefix
        if pref is not None:
            pid = id(pref)
            if pid not in prefix_by_id:
                prefix_by_id[pid] = pref
                prefix_users[pid] = []
            prefix_users[pid].append(i)
        else:
            legacy_indices.append(i)

    # 1. Reconstruct all prefix-backed samples from policy.init_state(...) under current policy weights
    if prefix_by_id:
        zero_pids: list[int] = []
        nonzero_groups: dict[tuple[int, int, int], list[int]] = {}
        for pid, pref in prefix_by_id.items():
            if int(pref.prefix_steps) <= 0 or pref.obs_seq is None:
                zero_pids.append(pid)
            else:
                gkey = (int(pref.ncv), int(pref.nmv), int(pref.prefix_steps))
                nonzero_groups.setdefault(gkey, []).append(pid)

        for pid in zero_pids:
            pref = prefix_by_id[pid]
            st0 = policy.init_state(1, int(pref.ncv), int(pref.nmv), device=dev)
            diag0 = {
                "reconstructed_from_prefix": True,
                "prefix_steps": 0,
                "same_policy_verified": True,
                "approx_state_mismatch": False,
                "stale_latent_linf": 0.0,
                "stale_latent_l2": 0.0,
                "warning": None,
            }
            for s_idx in prefix_users[pid]:
                out_states[s_idx] = st0.clone()
                out_diags[s_idx] = dict(diag0)

        if nonzero_groups:
            was_training = policy.training
            policy.eval()
            try:
                for (ncv_g, nmv_g, t_pre_g), pids in nonzero_groups.items():
                    prefs = [prefix_by_id[pid] for pid in pids]
                    obs_seq_b = _cat_obs_v2_steps([p.obs_seq for p in prefs if p.obs_seq is not None], device=dev)
                    prior_b = torch.cat([p.prior.detach() for p in prefs], dim=0).to(device=dev, dtype=torch.float32)
                    dt_b = torch.cat([p.dt.detach() for p in prefs], dim=0).to(device=dev, dtype=torch.float32)
                    init_st = policy.init_state(len(pids), ncv_g, nmv_g, device=dev)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        _mu_pre, _ls_pre, end_st_b = policy.forward_sequence(
                            obs_seq_b,
                            prior_b,
                            dt_b,
                            init_state=init_st,
                        )
                    for local_i, pid in enumerate(pids):
                        idx_1 = torch.tensor([local_i], device=dev, dtype=torch.long)
                        st_u = _select_m5_state(end_st_b, idx_1)
                        diag_u = {
                            "reconstructed_from_prefix": True,
                            "prefix_steps": int(t_pre_g),
                            "same_policy_verified": True,
                            "approx_state_mismatch": False,
                            "stale_latent_linf": 0.0,
                            "stale_latent_l2": 0.0,
                            "warning": None,
                        }
                        for s_idx in prefix_users[pid]:
                            out_states[s_idx] = st_u.clone()
                            out_diags[s_idx] = dict(diag_u)
            finally:
                policy.train(was_training)

    # 2. Legacy / stripped samples without stored causal_prefix: strictly enforce policy_fingerprint
    if legacy_indices:
        target_fp = compute_policy_fingerprint(policy) if policy_fingerprint is None else str(policy_fingerprint)
        for s_idx in legacy_indices:
            s = samples[s_idx]
            fp_match = (s.policy_fingerprint is not None) and (s.policy_fingerprint == target_fp)
            if fp_match:
                if not allow_legacy_same_policy:
                    raise ValueError(
                        f"Sample {s.sample_id} has no causal_prefix and allow_legacy_same_policy=False; "
                        "refusing to reuse opaque m5_state_fork."
                    )
                out_states[s_idx] = _m5_state_to(s.m5_state_fork, dev)
                out_diags[s_idx] = {
                    "reconstructed_from_prefix": False,
                    "prefix_steps": int(s.fork_tick),
                    "same_policy_verified": True,
                    "approx_state_mismatch": False,
                    "stale_latent_linf": 0.0,
                    "stale_latent_l2": 0.0,
                    "warning": None,
                }
            else:
                linf, l2 = _opaque_latent_state_norms(s.m5_state_fork)
                src_fp_short = "None" if s.policy_fingerprint is None else s.policy_fingerprint[:12]
                tgt_fp_short = target_fp[:12]
                if not allow_approx_state_mismatch:
                    raise ValueError(
                        f"Cannot reuse opaque m5_state_fork on sample {s.sample_id} (fork_tick={s.fork_tick}) "
                        f"across mismatched policy weights (sample_fp={src_fp_short}, target_fp={tgt_fp_short}, "
                        f"opaque_latent_linf={linf:.4g}, opaque_latent_l2={l2:.4g}) without stored causal_prefix. "
                        "Generate samples with store_causal_prefix=True, or pass allow_approx_state_mismatch=True "
                        "explicitly for diagnostic use only."
                    )
                warn_msg = (
                    f"Diagnostic approx_state_mismatch on sample {s.sample_id}: reusing opaque m5_state_fork "
                    f"without causal_prefix across mismatched weights (sample_fp={src_fp_short} != "
                    f"target_fp={tgt_fp_short}, fork_tick={s.fork_tick}, opaque_latent_linf={linf:.4g}, "
                    f"opaque_latent_l2={l2:.4g}). Re-judging / gradients may suffer latent gauge or warmup error."
                )
                warnings.warn(warn_msg, RuntimeWarning, stacklevel=3)
                out_states[s_idx] = _m5_state_to(s.m5_state_fork, dev)
                out_diags[s_idx] = {
                    "reconstructed_from_prefix": False,
                    "prefix_steps": int(s.fork_tick),
                    "same_policy_verified": False,
                    "approx_state_mismatch": True,
                    "stale_latent_linf": float(linf),
                    "stale_latent_l2": float(l2),
                    "warning": warn_msg,
                }

    final_states = [st for st in out_states if st is not None]
    final_diags = [d for d in out_diags if d is not None]
    assert len(final_states) == len(samples) and len(final_diags) == len(samples)
    return final_states, final_diags


@torch.no_grad()
def reconstruct_fork_policy_state(
    policy: M5Policy,
    sample: ActionComparisonSample,
    *,
    device: Optional[Union[str, torch.device]] = None,
    use_bf16: bool = False,
    allow_legacy_same_policy: bool = True,
    allow_approx_state_mismatch: bool = False,
    policy_fingerprint: Optional[str] = None,
    return_diagnostics: bool = False,
) -> Union[M5State, tuple[M5State, dict[str, Any]]]:
    """Reconstruct single-unit fork `M5State` for `sample` under `policy` via the canonical path."""
    states, diags = reconstruct_fork_policy_states_batch(
        policy,
        [sample],
        device=device,
        use_bf16=use_bf16,
        allow_legacy_same_policy=allow_legacy_same_policy,
        allow_approx_state_mismatch=allow_approx_state_mismatch,
        policy_fingerprint=policy_fingerprint,
    )
    return (states[0], diags[0]) if return_diagnostics else states[0]


# ==============================================================================
# Strict Lexicographic Branch Ranker (Tier 1 Termination > Tier 2 Physical Cost)
# ==============================================================================
def _resolve_tie_tolerances(
    *,
    tie_rel_tol: float = 0.01,
    tie_abs_tol: float = 1e-3,
    tie_tol: Optional[float] = None,
) -> tuple[float, float]:
    if tie_tol is not None:
        t = float(tie_tol)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"tie_tol must be finite and >= 0, got {tie_tol!r}")
        return t, t
    rel = float(tie_rel_tol)
    ab = float(tie_abs_tol)
    if not math.isfinite(rel) or rel < 0.0:
        raise ValueError(f"tie_rel_tol must be finite and >= 0, got {tie_rel_tol!r}")
    if not math.isfinite(ab) or ab < 0.0:
        raise ValueError(f"tie_abs_tol must be finite and >= 0, got {tie_abs_tol!r}")
    return rel, ab


def _strictly_beats_tier1(a: BranchOutcome, b: BranchOutcome, *, survival_tie_ticks: int = 0) -> bool:
    """Tier 1 strict termination order: survived > safety_trip (longer survival) > hard_fail (longer survival)."""
    if a.status_tier != b.status_tier:
        return a.status_tier > b.status_tier
    if a.status_tier < 2:
        return (a.survival_ticks - b.survival_ticks) > int(survival_tie_ticks)
    return False


def _strictly_beats_tier2_cost(
    a: BranchOutcome,
    b: BranchOutcome,
    *,
    rel_tol: float,
    abs_tol: float,
) -> bool:
    """Tier 2 strict fixed-horizon physical cost order among equally surviving branches."""
    if not (a.survived and b.survived):
        return False
    if not (math.isfinite(a.mean_step_cost) and math.isfinite(b.mean_step_cost)):
        return math.isfinite(a.mean_step_cost) and (not math.isfinite(b.mean_step_cost))
    diff = b.mean_step_cost - a.mean_step_cost
    if diff <= 0.0:
        return False
    scale = max(abs(a.mean_step_cost), abs(b.mean_step_cost), 1e-12)
    thresh = max(abs_tol, rel_tol * scale)
    return diff > thresh


def rank_comparison_branches(
    outcomes: Sequence[BranchOutcome],
    *,
    tie_rel_tol: float = 0.01,
    tie_abs_tol: float = 1e-3,
    tie_tol: Optional[float] = None,
    survival_tie_ticks: int = 0,
) -> BranchRanking:
    """Rank `K >= 2` local-fork branch outcomes with strict lexicographic ordering and 4-way classification.

    Ordering:
      - **Tier 1 (Real Termination First)**:
        `survived (tier=2) > safety_trip (tier=1, longer survival_ticks) > hard_fail (tier=0, longer survival_ticks)`.
      - **Tier 2 (Fixed-Horizon Physical Cost)**:
        Among surviving branches over identical `H_phys`, lower cumulative physical operational cost
        wins strictly iff separation exceeds `max(abs_tol, rel_tol * max(|c_a|, |c_b|))` on `mean_step_cost`.

    4-Bucket Bias-Free Classification:
      - `"all_failed"`: Every branch tripped or failed (survival-time/status contrast if distinct,
        otherwise `winner_idx=None, loser_idxs=()` for identically fatal forks).
      - `"perturbation_wins"`: At least one perturbation strictly beats branch `0` (`a_0`) on Tier 1 or Tier 2.
      - `"original_wins"`: Branch `0` (`a_0`) survived, no perturbation strictly beats `a_0`, and `a_0`
        strictly beats at least one perturbation (on Tier 1 or Tier 2 when `a_0` is lowest-cost).
      - `"tie"`: No statistically meaningful separation beyond tie margin (`winner_idx=None, loser_idxs=()`).
    """
    k = len(outcomes)
    if k < 2:
        raise ValueError(f"rank_comparison_branches requires at least 2 branches, got {k}")
    if outcomes[0].branch_idx != 0:
        raise ValueError(f"Branch 0 must be the original action (branch_idx=0), got {outcomes[0].branch_idx}")

    rel_tol, abs_tol = _resolve_tie_tolerances(
        tie_rel_tol=tie_rel_tol,
        tie_abs_tol=tie_abs_tol,
        tie_tol=tie_tol,
    )
    surv_tie = max(0, int(survival_tie_ticks))

    def _beats(i: int, j: int) -> bool:
        oi, oj = outcomes[i], outcomes[j]
        if _strictly_beats_tier1(oi, oj, survival_tie_ticks=surv_tie):
            return True
        if _strictly_beats_tier1(oj, oi, survival_tie_ticks=surv_tie):
            return False
        return _strictly_beats_tier2_cost(oi, oj, rel_tol=rel_tol, abs_tol=abs_tol)

    def _sort_key(idx: int) -> tuple[int, int, float, int]:
        o = outcomes[idx]
        c_val = o.cum_phys_cost if (o.survived and math.isfinite(o.cum_phys_cost)) else float("inf")
        return (-o.status_tier, -o.survival_ticks, c_val, idx)

    ordered = tuple(sorted(range(k), key=_sort_key))

    # ---- Bucket 1: ALL branches failed or tripped ----
    if all(not o.survived for o in outcomes):
        top_key = max((o.status_tier, o.survival_ticks) for o in outcomes)
        top_idxs = [i for i, o in enumerate(outcomes) if (o.status_tier, o.survival_ticks) == top_key]
        best_ref = 0 if 0 in top_idxs else top_idxs[0]
        worse_idxs = tuple(
            j for j in range(k) if j != best_ref and _strictly_beats_tier1(outcomes[best_ref], outcomes[j], survival_tie_ticks=surv_tie)
        )
        if not worse_idxs:
            return BranchRanking(
                outcome_kind="all_failed",
                ranking_tier="none",
                winner_idx=None,
                loser_idxs=(),
                ordered_idxs=ordered,
            )
        # Only assign a directional preference if there is an unambiguous winner (unique best, or original tied at top)
        if len(top_idxs) == 1 or (0 in top_idxs):
            win = best_ref
            has_tier_diff = any(outcomes[j].status_tier < outcomes[win].status_tier for j in worse_idxs)
            r_tier: RankingTier = "survival_tier" if has_tier_diff else "survival_time"
            max_surv_gap = max(outcomes[win].survival_ticks - outcomes[j].survival_ticks for j in worse_idxs)
            return BranchRanking(
                outcome_kind="all_failed",
                ranking_tier=r_tier,
                winner_idx=win,
                loser_idxs=worse_idxs,
                ordered_idxs=ordered,
                survival_gap_ticks=int(max_surv_gap),
            )
        # Multiple opposite perturbations tied at top survival; avoid arbitrary tie-breaking
        return BranchRanking(
            outcome_kind="all_failed",
            ranking_tier="none",
            winner_idx=None,
            loser_idxs=(),
            ordered_idxs=ordered,
        )

    # ---- At least one branch survived ----
    survivors = [i for i, o in enumerate(outcomes) if o.survived]
    # Exact cost ties among survivors break in favor of branch 0 (original action) first, then lowest index.
    best_surv = min(
        survivors,
        key=lambda i: (
            outcomes[i].cum_phys_cost if math.isfinite(outcomes[i].cum_phys_cost) else float("inf"),
            0 if i == 0 else 1,
            i,
        ),
    )

    o0 = outcomes[0]
    ob = outcomes[best_surv]

    # ---- Bucket 2: Perturbation strictly beats original action a_0 ----
    if best_surv != 0 and _beats(best_surv, 0):
        losers = tuple(j for j in range(k) if j != best_surv and _beats(best_surv, j))
        r_tier_p: RankingTier = "survival_tier" if (not o0.survived) else "cost_tier"
        gap_abs = 0.0
        gap_rel = 0.0
        if o0.survived and ob.survived and math.isfinite(o0.mean_step_cost) and math.isfinite(ob.mean_step_cost):
            gap_abs = max(0.0, o0.mean_step_cost - ob.mean_step_cost)
            gap_rel = gap_abs / max(abs(o0.mean_step_cost), abs(ob.mean_step_cost), 1e-12)
        surv_gap = max(0, ob.survival_ticks - o0.survival_ticks)
        return BranchRanking(
            outcome_kind="perturbation_wins",
            ranking_tier=r_tier_p,
            winner_idx=best_surv,
            loser_idxs=losers,
            ordered_idxs=ordered,
            cost_gap_abs=float(gap_abs),
            cost_gap_rel=float(gap_rel),
            survival_gap_ticks=int(surv_gap),
        )

    # ---- Bucket 3: Original action a_0 wins ----
    if o0.survived:
        if best_surv == 0:
            losers_0 = tuple(j for j in range(1, k) if _beats(0, j))
            if losers_0:
                has_t1 = any(not outcomes[j].survived for j in losers_0)
                r_tier_o: RankingTier = "survival_tier" if has_t1 else "cost_tier"
                surv_losers = [outcomes[j] for j in losers_0 if outcomes[j].survived]
                gap_abs = 0.0
                gap_rel = 0.0
                if surv_losers and math.isfinite(o0.mean_step_cost):
                    worst_diff = max(
                        (ol.mean_step_cost - o0.mean_step_cost)
                        for ol in surv_losers
                        if math.isfinite(ol.mean_step_cost)
                    )
                    gap_abs = max(0.0, worst_diff)
                    gap_rel = gap_abs / max(abs(o0.mean_step_cost), abs(o0.mean_step_cost + gap_abs), 1e-12)
                surv_gap = max((o0.survival_ticks - outcomes[j].survival_ticks for j in losers_0), default=0)
                return BranchRanking(
                    outcome_kind="original_wins",
                    ranking_tier=r_tier_o,
                    winner_idx=0,
                    loser_idxs=losers_0,
                    ordered_idxs=ordered,
                    cost_gap_abs=float(gap_abs),
                    cost_gap_rel=float(gap_rel),
                    survival_gap_ticks=int(surv_gap),
                )
        else:
            # Original survived and best perturbation was only within tie_tol of original,
            # yet another perturbation tripped/failed -> confirm a_0 strictly over the tripped/failed branch(es).
            tier1_losers = tuple(j for j in range(1, k) if not outcomes[j].survived)
            if tier1_losers:
                surv_gap = max(o0.survival_ticks - outcomes[j].survival_ticks for j in tier1_losers)
                return BranchRanking(
                    outcome_kind="original_wins",
                    ranking_tier="survival_tier",
                    winner_idx=0,
                    loser_idxs=tier1_losers,
                    ordered_idxs=ordered,
                    survival_gap_ticks=int(surv_gap),
                )

    # ---- Bucket 4: Noise-level Tie (zero spurious preference supervision!) ----
    return BranchRanking(
        outcome_kind="tie",
        ranking_tier="none",
        winner_idx=None,
        loser_idxs=(),
        ordered_idxs=ordered,
    )


# ==============================================================================
# Core Frozen-Continuation Rollout Kernel (Shared by Generator & Re-Judger!)
# ==============================================================================
@torch.no_grad()
def _execute_fork_and_frozen_continuation(
    *,
    policy: M5Policy,
    batch_k: ProcessBatch,
    sim_state_k: SimState,
    obs_state_k: ObsV2State,
    m5_state_k: M5State,
    prev_req_k: torch.Tensor,
    prior_k: torch.Tensor,
    dt_k: torch.Tensor,
    cand_actions_k: torch.Tensor,
    horizon_ticks_k: torch.Tensor,
    fork_tick: int,
    unpaired_obs: bool,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    cost_field: Literal["loss", "cost"],
    calm: bool,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    """Run tick `t_f` with `cand_actions_k` and ticks `t_f+1 .. t_f+H_phys-1` with identical frozen `policy`.

    Returns per-branch termination flags, survival tick counts, cumulative physical operational costs,
    and the deterministic `mu` computed at `t_f` under `policy`.
    """
    n_tot = batch_k.n
    sim_dev = batch_k.device
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and device.type == "cuda")

    h_ticks_dev = horizon_ticks_k.to(device=device, dtype=torch.long).clamp_min(1)
    h_max = int(h_ticks_dev.max().item())
    dt_f64 = dt_k.to(device=device, dtype=torch.float64).reshape(n_tot)

    # Track per-branch outcomes strictly within each branch's own `[0, horizon_ticks_k)` window
    stopped_sim = (sim_state_k.fail | sim_state_k.tripped).to(device=sim_dev, dtype=torch.bool)
    first_trip = torch.zeros((n_tot,), device=device, dtype=torch.bool)
    first_fail = torch.zeros((n_tot,), device=device, dtype=torch.bool)
    first_ev_offset = torch.full((n_tot,), -1, device=device, dtype=torch.long)
    survival_ticks = torch.zeros((n_tot,), device=device, dtype=torch.long)
    cum_phys_cost = torch.zeros((n_tot,), device=device, dtype=torch.float64)

    mu_at_fork: Optional[torch.Tensor] = None
    clipped_mu_at_fork: Optional[torch.Tensor] = None
    obs_v2_at_fork: Optional[ObsV2Step] = None

    for offset in range(h_max):
        k_sim = int(fork_tick) + offset
        in_h = offset < h_ticks_dev  # (N_tot,) bool

        obs_t = hflash_observe(batch_k, sim_state_k, k_sim, units="normalized", unpaired=unpaired_obs)
        obs_v2_t, obs_state_k = build_obs_v2_from_public_obs(
            obs_t,
            mv_req=prev_req_k,
            state=obs_state_k,
            units="normalized",
            device=device,
        )
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_t, _ls_t, m5_state_k = policy.step_act(obs_v2_t, prior_k, dt_k, m5_state_k)
        mu_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

        if offset == 0:
            obs_v2_at_fork = obs_v2_t
            mu_at_fork = mu_f
            _, clipped_mu_at_fork = compute_public_write_auth_and_clip(
                obs_t, mu_f, device=device, unbatched=False
            )
            action_raw = cand_actions_k.to(device=device, dtype=torch.float32)
        else:
            action_raw = mu_f

        alive_pre_sim = (~stopped_sim).to(device=sim_dev, dtype=torch.bool)
        alive_pre = alive_pre_sim.to(device=device, dtype=torch.bool)

        _auth_t, clipped_t = compute_public_write_auth_and_clip(
            obs_t, action_raw, device=device, unbatched=False
        )
        exec_act_t = clipped_t * alive_pre[:, None].float()

        sim_state_k, out = hflash_step(
            batch_k,
            sim_state_k,
            exec_act_t.to(device=sim_dev, dtype=batch_k.dtype),
            k_sim,
            guard_mode=guard_mode,
            calm=calm,
            unpermute=True,
        )

        raw_metric = out.loss if cost_field == "loss" else out.cost
        non_finite = ~torch.isfinite(raw_metric)
        fail_k_sim = out.fail | non_finite
        trip_k_sim = out.trip & (~fail_k_sim)
        ev_k_sim = fail_k_sim | trip_k_sim

        # First event within horizon (hard_fail strictly takes precedence over safety_trip on same tick)
        had_ev = first_trip | first_fail
        newly_active = in_h & (~had_ev)
        fail_k = fail_k_sim.to(device=device, dtype=torch.bool)
        trip_k = trip_k_sim.to(device=device, dtype=torch.bool)

        new_fail = newly_active & fail_k
        new_trip = newly_active & trip_k & (~fail_k)
        new_ev = new_fail | new_trip

        first_fail = first_fail | new_fail
        first_trip = first_trip | new_trip
        first_ev_offset = torch.where(new_ev, torch.full_like(first_ev_offset, offset), first_ev_offset)

        live_step = newly_active & (~(fail_k | trip_k))
        survival_ticks = survival_ticks + live_step.to(dtype=torch.long)

        step_cost = (
            raw_metric.to(device=device, dtype=torch.float64)
            .nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0)
            .clamp(0.0, float(L_FAIL))
        )
        cum_phys_cost = cum_phys_cost + torch.where(live_step, step_cost * dt_f64, torch.zeros_like(cum_phys_cost))

        prev_req_k = clipped_t * alive_pre[:, None].float()
        stopped_sim = stopped_sim | ev_k_sim

    return {
        "first_trip": first_trip.detach().cpu(),
        "first_fail": first_fail.detach().cpu(),
        "first_ev_offset": first_ev_offset.detach().cpu(),
        "survival_ticks": survival_ticks.detach().cpu(),
        "horizon_ticks": h_ticks_dev.detach().cpu(),
        "dt": dt_f64.detach().cpu(),
        "cum_phys_cost": cum_phys_cost.detach().cpu(),
        "mu_at_fork": None if mu_at_fork is None else mu_at_fork.detach().cpu(),
        "clipped_mu_at_fork": None if clipped_mu_at_fork is None else clipped_mu_at_fork.detach().cpu(),
        "obs_v2_at_fork": obs_v2_at_fork,
    }


def _outcomes_from_rollout_slice(
    rollout: Mapping[str, Any],
    start_idx: int,
    count: int,
    *,
    a_candidates: torch.Tensor,
    branch_mv_idxs: Sequence[Optional[int]],
    branch_signs: Sequence[int],
    branch_kinds: Optional[Sequence[Optional[str]]] = None,
) -> tuple[BranchOutcome, ...]:
    a_orig = a_candidates[0]
    outcomes: list[BranchOutcome] = []
    for k in range(count):
        gi = start_idx + k
        is_fail = bool(rollout["first_fail"][gi].item())
        is_trip = bool(rollout["first_trip"][gi].item())
        status: BranchStatus = "hard_fail" if is_fail else ("safety_trip" if is_trip else "survived")
        s_ticks = int(rollout["survival_ticks"][gi].item())
        h_ticks = int(rollout["horizon_ticks"][gi].item())
        dt_val = float(rollout["dt"][gi].item())
        s_time = float(s_ticks) * dt_val
        cum_c = float(rollout["cum_phys_cost"][gi].item())
        mean_c = (cum_c / max(s_time, 1e-12)) if s_ticks > 0 else float(L_FAIL)
        ev_off_raw = int(rollout["first_ev_offset"][gi].item())
        ev_off = None if ev_off_raw < 0 else ev_off_raw
        d_linf = float((a_candidates[k] - a_orig).abs().amax().item()) if a_candidates.shape[1] > 0 else 0.0
        b_kind = (
            branch_kinds[k]
            if (branch_kinds is not None and k < len(branch_kinds) and branch_kinds[k] is not None)
            else ("original" if k == 0 else "single_mv_delta")
        )
        outcomes.append(
            BranchOutcome(
                branch_idx=k,
                status=status,
                survival_ticks=s_ticks,
                survival_time_s=s_time,
                horizon_ticks=h_ticks,
                dt=dt_val,
                cum_phys_cost=cum_c,
                mean_step_cost=mean_c,
                first_event_offset=ev_off,
                action_delta_linf=d_linf,
                perturbed_mv_idx=branch_mv_idxs[k],
                perturb_sign=int(branch_signs[k]),
                branch_kind=b_kind,
            )
        )
    return tuple(outcomes)


# ==============================================================================
# 1. Simulation-Only Local-Fork Counterfactual Action Comparison Generator
# ==============================================================================
@torch.no_grad()
def generate_local_action_comparisons(
    policy: M5Policy,
    batch: ProcessBatch,
    state: SimState,
    *,
    horizon_phys_s: float = 64.0,
    prehistory_steps: int = 0,
    prehistory_mode: Literal["pi", "prbs", "random", "confounded_pi", "policy", "zero"] = "pi",
    prehistory_actions: Optional[torch.Tensor] = None,
    fork_tick: Optional[int] = None,
    delta: float = 0.20,
    deltas: Optional[Sequence[float]] = None,
    perturbation_mode: PerturbationMode = "single_mv",
    mvs_per_unit: Optional[int] = 1,
    mv_indices: Optional[Sequence[int]] = None,
    prior_mode: Literal["full", "primary_only", "mixed", "none"] = "full",
    prior: Optional[torch.Tensor] = None,
    policy_version: int = 0,
    created_step: int = 0,
    tie_rel_tol: float = 0.01,
    tie_abs_tol: float = 1e-3,
    tie_tol: Optional[float] = None,
    survival_tie_ticks: int = 0,
    min_horizon_ticks: int = 1,
    max_horizon_ticks: Optional[int] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    cost_field: Literal["loss", "cost"] = "loss",
    calm: bool = False,
    store_sim_snapshot: bool = True,
    store_causal_prefix: bool = True,
    seed: int = 0,
    device: Optional[Union[str, torch.device]] = None,
    use_bf16: bool = False,
    return_diagnostics: bool = False,
) -> Union[list[ActionComparisonSample], tuple[list[ActionComparisonSample], dict[str, Any]]]:
    """Generate simulation-only local-fork counterfactual action comparisons at fork tick `t_f`.

    Strict simulation boundary:
      - Historical/prehistory actions (`prehistory_actions` or `prehistory_mode`) are used ONLY
        for causal prehistory warmup (`0 .. prehistory_steps - 1`) establishing `(SimState, ObsV2State, M5State)`.
      - Optional frozen-policy ticks run for `prehistory_steps .. fork_tick - 1`.
      - Cloning and local `+/- delta` forking occur strictly inside Hflash simulation at `t_f`,
        followed by identical frozen continuation over fixed physical horizon `H_phys = round(horizon_phys_s / dt)`.
      - Retains ALL 4 outcome buckets (`perturbation_wins`, `original_wins`, `all_failed`, `tie`) honestly.
    """
    if perturbation_mode not in ("single_mv", "subset_mvs", "hold_inward_joint"):
        raise ValueError(f"Unsupported perturbation_mode={perturbation_mode!r}")
    if cost_field not in ("loss", "cost"):
        raise ValueError(f"Unsupported cost_field={cost_field!r}")

    eff_deltas = tuple(float(d) for d in (deltas if deltas is not None else (delta,)))
    if not eff_deltas or any((not math.isfinite(d) or d <= 0.0) for d in eff_deltas):
        raise ValueError(f"Perturbation delta(s) must be finite and > 0, got {eff_deltas!r}")

    rel_tol, abs_tol = _resolve_tie_tolerances(
        tie_rel_tol=tie_rel_tol,
        tie_abs_tol=tie_abs_tol,
        tie_tol=tie_tol,
    )

    if prehistory_actions is not None:
        if prehistory_actions.ndim != 3 or prehistory_actions.shape[0] != batch.n or prehistory_actions.shape[2] != batch.nmv:
            raise ValueError(
                f"Expected prehistory_actions shape {(batch.n, 'T_pre', batch.nmv)}, got {tuple(prehistory_actions.shape)}"
            )
        pre_steps = int(prehistory_actions.shape[1])
    else:
        pre_steps = max(0, int(prehistory_steps))

    t_f = pre_steps if fork_tick is None else int(fork_tick)
    if t_f < pre_steps:
        raise ValueError(f"fork_tick ({t_f}) must be >= prehistory_steps ({pre_steps})")

    dev = (
        torch.device(device)
        if device is not None
        else next(policy.parameters()).device
    )
    sim_dev = batch.device
    unpaired_obs = prior_mode == "none"
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")

    b, ncv, nmv = batch.n, batch.ncv, batch.nmv
    was_training = policy.training
    policy.eval()
    try:
        # Never mutate caller's SimState!
        st = state.clone()

        obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=unpaired_obs)
        if prior is not None:
            prior_b = prior.detach().to(device=dev, dtype=torch.float32)
        else:
            prior_b = _build_prior_for_mode(obs0, prior_mode=prior_mode, seed=seed, device=dev)
        dt_b = obs0["dt"].to(device=dev, dtype=torch.float32).reshape(b)

        obs_state = init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
        m5_state = policy.init_state(b, ncv, nmv, device=dev)
        prev_req = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
        pol_fp = compute_policy_fingerprint(policy)

        prefix_obs_steps: list[ObsV2Step] = []
        prefix_exec_actions: list[torch.Tensor] = []
        prefix_auth_masks: list[torch.Tensor] = []

        # ---- Phase 1: Causal Prehistory Warmup (0 .. pre_steps - 1) ----
        if pre_steps > 0:
            pre_gen = torch.Generator(device="cpu").manual_seed(int(seed ^ 0x5A5A5A5A) & 0x7FFFFFFF)
            pi_int = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
            for k_pre in range(pre_steps):
                obs_p = hflash_observe(batch, st, k_pre, units="normalized", unpaired=unpaired_obs)
                obs_v2_p, obs_state = build_obs_v2_from_public_obs(
                    obs_p, mv_req=prev_req, state=obs_state, units="normalized", device=dev
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_p, _ls_p, m5_state = policy.step_act(obs_v2_p, prior_b, dt_b, m5_state)
                if prehistory_actions is not None:
                    a_pre = prehistory_actions[:, k_pre, :].to(device=dev, dtype=torch.float32)
                elif prehistory_mode == "policy":
                    a_pre = torch.nan_to_num(mu_p.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                else:
                    a_pre, pi_int = _causal_prehistory_action(
                        obs_p,
                        mode=prehistory_mode,
                        k=k_pre,
                        b=b,
                        m=nmv,
                        gen=pre_gen,
                        pi_int=pi_int,
                        device=dev,
                    )
                alive_p = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
                auth_p, clip_p = compute_public_write_auth_and_clip(
                    obs_p, a_pre, device=dev, unbatched=False
                )
                exec_p = clip_p * alive_p[:, None].float()
                if store_causal_prefix:
                    prefix_obs_steps.append(obs_v2_p.to("cpu"))
                    prefix_exec_actions.append(exec_p.detach().cpu())
                    prefix_auth_masks.append(auth_p.detach().cpu())
                st, _ = hflash_step(
                    batch,
                    st,
                    exec_p.to(device=sim_dev, dtype=batch.dtype),
                    k_pre,
                    guard_mode=guard_mode,
                    calm=calm,
                    unpermute=True,
                )
                prev_req = exec_p

        # ---- Phase 2: Optional Frozen Policy Rollout (pre_steps .. t_f - 1) ----
        for k_mid in range(pre_steps, t_f):
            obs_m = hflash_observe(batch, st, k_mid, units="normalized", unpaired=unpaired_obs)
            obs_v2_m, obs_state = build_obs_v2_from_public_obs(
                obs_m, mv_req=prev_req, state=obs_state, units="normalized", device=dev
            )
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_m, _ls_m, m5_state = policy.step_act(obs_v2_m, prior_b, dt_b, m5_state)
            mu_mf = torch.nan_to_num(mu_m.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            alive_m = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
            auth_m, clip_m = compute_public_write_auth_and_clip(
                obs_m, mu_mf, device=dev, unbatched=False
            )
            exec_m = clip_m * alive_m[:, None].float()
            if store_causal_prefix:
                prefix_obs_steps.append(obs_v2_m.to("cpu"))
                prefix_exec_actions.append(exec_m.detach().cpu())
                prefix_auth_masks.append(auth_m.detach().cpu())
            st, _ = hflash_step(
                batch,
                st,
                exec_m.to(device=sim_dev, dtype=batch.dtype),
                k_mid,
                guard_mode=guard_mode,
                calm=calm,
                unpermute=True,
            )
            prev_req = exec_m

        # ---- Phase 3: Snapshot Pre-Fork State & Propose Local +/- Delta Candidates at t_f ----
        # Important: observe & score on a CLONED obs_state/m5_state so pre-fork states remain untouched!
        alive_at_fork = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
        obs_fork_raw = hflash_observe(batch, st, t_f, units="normalized", unpaired=unpaired_obs)
        obs_v2_fork_base, _obs_state_after = build_obs_v2_from_public_obs(
            obs_fork_raw, mv_req=prev_req, state=obs_state.clone(), units="normalized", device=dev
        )
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_fork_raw, _ls_fork_raw, _m5_after = policy.step_act(
                obs_v2_fork_base, prior_b, dt_b, m5_state.clone()
            )
        mu_fork = torch.nan_to_num(mu_fork_raw.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        auth_fork, a_orig_b = compute_public_write_auth_and_clip(
            obs_fork_raw, mu_fork, device=dev, unbatched=False
        )

        # Precompute fixed physical horizon ticks per unit: H_phys[u] = round(horizon_phys_s / dt[u])
        h_ticks_b = compute_fixed_physical_horizon_ticks(
            dt_b,
            horizon_phys_s,
            min_ticks=min_horizon_ticks,
            max_ticks=max_horizon_ticks,
        )
        assert isinstance(h_ticks_b, torch.Tensor)

        # Build local perturbation jobs per live unit (strictly on writable MVs where auth_mask == 1!)
        @dataclass
        class _ForkJob:
            unit_idx: int
            a_candidates: torch.Tensor       # (K, M) float32 on dev
            branch_mv_idxs: list[Optional[int]]
            branch_signs: list[int]
            branch_kinds: list[str]
            diverging_mv_mask: torch.Tensor  # (M,) bool on dev
            start_offset: int = 0

        jobs: list[_ForkJob] = []
        n_skipped_pre_dead = 0
        n_skipped_no_auth = 0
        n_skipped_pinned = 0

        # Slice single-unit obs dict helper for exact clipping of candidate perturbations
        def _slice_obs_unit(obs_d: Mapping[str, Any], u: int) -> dict[str, Any]:
            out_u: dict[str, Any] = {}
            for k_obs, v_obs in obs_d.items():
                if isinstance(v_obs, torch.Tensor) and v_obs.ndim >= 1 and v_obs.shape[0] == b:
                    out_u[k_obs] = v_obs[u : u + 1]
                else:
                    out_u[k_obs] = v_obs
            return out_u

        for u in range(b):
            if not bool(alive_at_fork[u].item()):
                n_skipped_pre_dead += 1
                continue
            writable_mvs = [m_i for m_i in range(nmv) if bool(auth_fork[u, m_i].item())]
            if not writable_mvs:
                n_skipped_no_auth += 1
                continue

            if mv_indices is not None:
                selected_mvs = [int(m_i) for m_i in mv_indices if int(m_i) in writable_mvs]
                if not selected_mvs:
                    n_skipped_no_auth += 1
                    continue
            elif perturbation_mode == "hold_inward_joint":
                selected_mvs = list(writable_mvs)
            else:
                if mvs_per_unit is None or int(mvs_per_unit) >= len(writable_mvs):
                    selected_mvs = list(writable_mvs)
                else:
                    cnt = max(1, int(mvs_per_unit))
                    # Deterministic unit/tick hash rotation so every writable MV gets uniform coverage
                    start_pos = int(_mix_u64(seed, created_step, t_f, u) % len(writable_mvs))
                    selected_mvs = [writable_mvs[(start_pos + j) % len(writable_mvs)] for j in range(cnt)]

            obs_u = _slice_obs_unit(obs_fork_raw, u)
            a0_u = a_orig_b[u]  # (M,) already clipped & zeroed where auth==0

            def _clip_cand_vec(cand_raw_1d: torch.Tensor) -> torch.Tensor:
                _am_u, clipped_u = compute_public_write_auth_and_clip(
                    obs_u,
                    cand_raw_1d.clamp(-1.0, 1.0).unsqueeze(0),
                    device=dev,
                    unbatched=False,
                )
                return clipped_u[0]

            def _make_clipped_probe(mv_j: int, signed_delta: float) -> torch.Tensor:
                cand_raw = a0_u.clone()
                cand_raw[mv_j] = (cand_raw[mv_j] + signed_delta).clamp(-1.0, 1.0)
                return _clip_cand_vec(cand_raw)

            if perturbation_mode == "single_mv":
                unit_added_any = False
                for mv_j in selected_mvs:
                    cands: list[torch.Tensor] = [a0_u.clone()]
                    mv_list: list[Optional[int]] = [None]
                    sign_list: list[int] = [0]
                    kind_list: list[str] = ["original"]
                    for d_mag in eff_deltas:
                        for sgn in (+1, -1):
                            c_vec = _make_clipped_probe(mv_j, float(sgn) * d_mag)
                            # Keep ONLY genuinely distinct clipped branches (avoid rail-clipped duplicates!)
                            if all(float((c_vec - prev_c).abs().amax().item()) > 1e-6 for prev_c in cands):
                                cands.append(c_vec)
                                mv_list.append(mv_j)
                                sign_list.append(sgn)
                                kind_list.append("single_mv_delta")
                    if len(cands) < 2:
                        continue
                    cand_t = torch.stack(cands, dim=0)  # (K, M)
                    div_mask = ((cand_t - a0_u[None, :]).abs().amax(dim=0) > 1e-6) & auth_fork[u]
                    if not bool(div_mask.any().item()):
                        continue
                    jobs.append(
                        _ForkJob(
                            unit_idx=u,
                            a_candidates=cand_t,
                            branch_mv_idxs=mv_list,
                            branch_signs=sign_list,
                            branch_kinds=kind_list,
                            diverging_mv_mask=div_mask,
                        )
                    )
                    unit_added_any = True
                if not unit_added_any:
                    n_skipped_pinned += 1
            elif perturbation_mode == "subset_mvs":
                # subset_mvs: single multi-branch fork comparing a_0 against +/- delta on selected_mvs
                cands = [a0_u.clone()]
                mv_list = [None]
                sign_list = [0]
                kind_list = ["original"]
                for mv_j in selected_mvs:
                    for d_mag in eff_deltas:
                        for sgn in (+1, -1):
                            c_vec = _make_clipped_probe(mv_j, float(sgn) * d_mag)
                            if all(float((c_vec - prev_c).abs().amax().item()) > 1e-6 for prev_c in cands):
                                cands.append(c_vec)
                                mv_list.append(mv_j)
                                sign_list.append(sgn)
                                kind_list.append("single_mv_delta")
                if len(cands) < 2:
                    n_skipped_pinned += 1
                    continue
                cand_t = torch.stack(cands, dim=0)
                div_mask = ((cand_t - a0_u[None, :]).abs().amax(dim=0) > 1e-6) & auth_fork[u]
                if not bool(div_mask.any().item()):
                    n_skipped_pinned += 1
                    continue
                jobs.append(
                    _ForkJob(
                        unit_idx=u,
                        a_candidates=cand_t,
                        branch_mv_idxs=mv_list,
                        branch_signs=sign_list,
                        branch_kinds=kind_list,
                        diverging_mv_mask=div_mask,
                    )
                )
            else:
                # hold_inward_joint: compare original vs hold vs feasible_inward vs joint_plus / joint_minus
                # strictly over writable MVs using public (mv_pos, mv_lo, mv_hi) bounds (ZERO hardcoded winner!)
                cands = [a0_u.clone()]
                mv_list = [None]
                sign_list = [0]
                kind_list = ["original"]

                def _try_add_cand(c_vec: torch.Tensor, mv_i: Optional[int], sgn: int, b_kind: str) -> None:
                    if all(float((c_vec - prev_c).abs().amax().item()) > 1e-6 for prev_c in cands):
                        cands.append(c_vec)
                        mv_list.append(mv_i)
                        sign_list.append(sgn)
                        kind_list.append(b_kind)

                # 1. Exact Hold (0.0 on all selected writable MVs)
                hold_raw = a0_u.clone()
                for mv_j in selected_mvs:
                    hold_raw[mv_j] = 0.0
                _try_add_cand(_clip_cand_vec(hold_raw), None, 0, "hold")

                # 2. Feasible inward strictly from public normalized position z = (pos - lo) / (hi - lo)
                use_wp_u = (
                    obs_u.get("mv_write_point_pos") is not None
                    and obs_u.get("mv_write_point_lo") is not None
                    and obs_u.get("mv_write_point_hi") is not None
                    and obs_u.get("mv_write_point_slew_nom") is not None
                )
                if use_wp_u:
                    pos_u = obs_u["mv_write_point_pos"][0].to(device=dev, dtype=torch.float64)
                    lo_u = obs_u["mv_write_point_lo"][0].to(device=dev, dtype=torch.float64)
                    hi_u = obs_u["mv_write_point_hi"][0].to(device=dev, dtype=torch.float64)
                else:
                    pos_u = obs_u["mv_pos"][0].to(device=dev, dtype=torch.float64)
                    lo_u = obs_u["mv_lo"][0].to(device=dev, dtype=torch.float64)
                    hi_u = obs_u["mv_hi"][0].to(device=dev, dtype=torch.float64)
                z_u = (pos_u - lo_u) / (hi_u - lo_u).clamp_min(1e-12)
                a0_raw_u = mu_fork[u]

                for d_idx, d_mag in enumerate(eff_deltas):
                    inward_raw = a0_u.clone()
                    for mv_j in selected_mvs:
                        zj = float(z_u[mv_j].item())
                        a_orig_j = float(a0_u[mv_j].item())
                        a_raw_j = float(a0_raw_u[mv_j].item())
                        push_lo_rail = (a_raw_j < -1e-5) and ((a_orig_j - a_raw_j) > 1e-5)
                        push_hi_rail = (a_raw_j > 1e-5) and ((a_raw_j - a_orig_j) > 1e-5)
                        if (zj < 0.05) or push_lo_rail:
                            inward_raw[mv_j] = d_mag
                        elif (zj > 0.95) or push_hi_rail:
                            inward_raw[mv_j] = -d_mag
                        else:
                            if a_orig_j > 0.0:
                                inward_raw[mv_j] = a_orig_j - min(a_orig_j, d_mag)
                            elif a_orig_j < 0.0:
                                inward_raw[mv_j] = a_orig_j + min(-a_orig_j, d_mag)
                            else:
                                inward_raw[mv_j] = 0.0
                    _try_add_cand(_clip_cand_vec(inward_raw), None, 0, "feasible_inward")

                    # 3. Deterministic unit-scaled joint perturbations (+/- delta * dir_vec)
                    dir_vec = torch.zeros_like(a0_u)
                    inv_norm = 1.0 / math.sqrt(float(max(1, len(selected_mvs))))
                    for mv_j in selected_mvs:
                        h_bit = _mix_u64(seed, created_step, t_f, u, d_idx, mv_j) & 1
                        dir_vec[mv_j] = (1.0 if h_bit == 1 else -1.0) * inv_norm
                    _try_add_cand(_clip_cand_vec(a0_u + d_mag * dir_vec), None, +1, "joint_plus")
                    _try_add_cand(_clip_cand_vec(a0_u - d_mag * dir_vec), None, -1, "joint_minus")

                if len(cands) < 2:
                    n_skipped_pinned += 1
                    continue
                cand_t = torch.stack(cands, dim=0)
                div_mask = ((cand_t - a0_u[None, :]).abs().amax(dim=0) > 1e-6) & auth_fork[u]
                if not bool(div_mask.any().item()):
                    n_skipped_pinned += 1
                    continue
                jobs.append(
                    _ForkJob(
                        unit_idx=u,
                        a_candidates=cand_t,
                        branch_mv_idxs=mv_list,
                        branch_signs=sign_list,
                        branch_kinds=kind_list,
                        diverging_mv_mask=div_mask,
                    )
                )

        if not jobs:
            empty_diag = {
                "n_samples": 0,
                "n_branches_total": 0,
                "fork_tick": t_f,
                "horizon_phys_s": float(horizon_phys_s),
                "perturbation_mode": perturbation_mode,
                "branch_kind_counts": {},
                "winner_kind_counts": {},
                "max_fork_obs_diff": 0.0,
                "n_skipped_pre_dead": n_skipped_pre_dead,
                "n_skipped_no_auth": n_skipped_no_auth,
                "n_skipped_pinned": n_skipped_pinned,
                "horizon_ticks_by_unit": h_ticks_b.detach().cpu().tolist(),
            }
            return ([], empty_diag) if return_diagnostics else []

        # ---- Phase 4: Clone Exact Identical Pre-Fork State Across ALL K Branches & Roll Forward ----
        unit_idx_flat: list[int] = []
        cand_flat: list[torch.Tensor] = []
        cursor = 0
        for job in jobs:
            job.start_offset = cursor
            k_j = int(job.a_candidates.shape[0])
            unit_idx_flat.extend([job.unit_idx] * k_j)
            cand_flat.append(job.a_candidates)
            cursor += k_j

        idx_sim = torch.tensor(unit_idx_flat, device=sim_dev, dtype=torch.long)
        idx_dev = torch.tensor(unit_idx_flat, device=dev, dtype=torch.long)

        batch_k = batch.select_units(idx_sim)
        sim_state_k = st.select_units(idx_sim)
        obs_state_k = _select_obs_v2_state(obs_state, idx_dev)
        m5_state_k = _select_m5_state(m5_state, idx_dev)
        prev_req_k = prev_req[idx_dev].detach().clone()
        prior_k = prior_b[idx_dev].detach().clone()
        dt_k = dt_b[idx_dev].detach().clone()
        cand_actions_k = torch.cat(cand_flat, dim=0).to(device=dev, dtype=torch.float32)
        h_ticks_k = h_ticks_b[idx_dev]

        rollout = _execute_fork_and_frozen_continuation(
            policy=policy,
            batch_k=batch_k,
            sim_state_k=sim_state_k,
            obs_state_k=obs_state_k,
            m5_state_k=m5_state_k,
            prev_req_k=prev_req_k,
            prior_k=prior_k,
            dt_k=dt_k,
            cand_actions_k=cand_actions_k,
            horizon_ticks_k=h_ticks_k,
            fork_tick=t_f,
            unpaired_obs=unpaired_obs,
            guard_mode=guard_mode,
            cost_field=cost_field,
            calm=calm,
            device=dev,
            use_bf16=use_bf16,
        )

        # Verify exact bit-level pre-fork observation equality across sibling branches at t_f!
        obs_v2_fork_all: Optional[ObsV2Step] = rollout["obs_v2_at_fork"]
        max_fork_obs_diff = 0.0

        # Cache per-unit SimForkSnapshot & CausalPrefixHistory on CPU so sibling MV jobs share them cleanly
        unique_units = sorted({job.unit_idx for job in jobs})
        unit_snapshots: dict[int, SimForkSnapshot] = {}
        if store_sim_snapshot:
            for u in unique_units:
                u_idx_sim = torch.tensor([u], device=sim_dev, dtype=torch.long)
                u_idx_dev = torch.tensor([u], device=dev, dtype=torch.long)
                unit_snapshots[u] = SimForkSnapshot(
                    batch_unit=batch.select_units(u_idx_sim).to("cpu"),
                    sim_state_fork=st.select_units(u_idx_sim).to("cpu"),
                    obs_state_fork=_obs_v2_state_to(_select_obs_v2_state(obs_state, u_idx_dev), "cpu"),
                    prev_req_fork=prev_req[u : u + 1].detach().cpu().clone(),
                    fork_tick=t_f,
                    horizon_ticks=int(h_ticks_b[u].item()),
                    horizon_phys_s=float(horizon_phys_s),
                    unpaired_obs=unpaired_obs,
                    guard_mode=guard_mode,
                    cost_field=cost_field,
                    calm=calm,
                )

        unit_prefixes: dict[int, CausalPrefixHistory] = {}
        if store_causal_prefix:
            if prefix_obs_steps:
                stacked_obs_b = stack_obs_v2_steps(prefix_obs_steps, dim=1)  # (B, T_pre, ...) on CPU
                exec_seq_b = torch.stack(prefix_exec_actions, dim=1)         # (B, T_pre, M) on CPU
                auth_seq_b = torch.stack(prefix_auth_masks, dim=1)           # (B, T_pre, M) on CPU
            else:
                stacked_obs_b = None
                exec_seq_b = torch.zeros((b, 0, nmv), dtype=torch.float32)
                auth_seq_b = torch.zeros((b, 0, nmv), dtype=torch.bool)
            for u in unique_units:
                u_idx_cpu = torch.tensor([u], dtype=torch.long)
                obs_seq_u = None if stacked_obs_b is None else _select_obs_v2_step(stacked_obs_b, u_idx_cpu)
                unit_prefixes[u] = CausalPrefixHistory(
                    obs_seq=obs_seq_u,
                    exec_actions=exec_seq_b[u : u + 1].detach().clone(),
                    auth_masks=auth_seq_b[u : u + 1].detach().clone(),
                    prior=prior_b[u : u + 1].detach().cpu().clone(),
                    dt=dt_b[u : u + 1].detach().cpu().clone(),
                    prefix_steps=int(len(prefix_obs_steps)),
                    ncv=int(ncv),
                    nmv=int(nmv),
                )

        # ---- Phase 5: Lexicographic Ranking & Bias-Free Sample Construction ----
        samples: list[ActionComparisonSample] = []
        branch_kind_counts: dict[str, int] = {}
        winner_kind_counts: dict[str, int] = {}
        for job in jobs:
            u = job.unit_idx
            s0 = job.start_offset
            k_j = int(job.a_candidates.shape[0])

            job_obs_diff = 0.0
            if obs_v2_fork_all is not None and k_j >= 2:
                cv_diff = (obs_v2_fork_all.cv_feat[s0 : s0 + k_j] - obs_v2_fork_all.cv_feat[s0 : s0 + 1]).abs().amax().item()
                mv_diff = (obs_v2_fork_all.mv_feat[s0 : s0 + k_j] - obs_v2_fork_all.mv_feat[s0 : s0 + 1]).abs().amax().item()
                job_obs_diff = float(max(cv_diff, mv_diff))
                if job_obs_diff > max_fork_obs_diff:
                    max_fork_obs_diff = job_obs_diff

            cand_cpu = job.a_candidates.detach().cpu().clone()
            outcomes = _outcomes_from_rollout_slice(
                rollout,
                s0,
                k_j,
                a_candidates=cand_cpu,
                branch_mv_idxs=job.branch_mv_idxs,
                branch_signs=job.branch_signs,
                branch_kinds=job.branch_kinds,
            )
            ranking = rank_comparison_branches(
                outcomes,
                tie_rel_tol=rel_tol,
                tie_abs_tol=abs_tol,
                survival_tie_ticks=survival_tie_ticks,
            )

            for bk in job.branch_kinds:
                branch_kind_counts[bk] = branch_kind_counts.get(bk, 0) + 1
            win_kind: Optional[str] = (
                job.branch_kinds[ranking.winner_idx]
                if (ranking.winner_idx is not None and ranking.winner_idx < len(job.branch_kinds))
                else None
            )
            if win_kind is not None:
                winner_kind_counts[win_kind] = winner_kind_counts.get(win_kind, 0) + 1

            u_idx_dev = torch.tensor([u], device=dev, dtype=torch.long)
            obs_fork_u = _select_obs_v2_step(obs_v2_fork_base, u_idx_dev).to("cpu")
            m5_fork_u = _m5_state_to(_select_m5_state(m5_state, u_idx_dev), "cpu")

            sample = ActionComparisonSample(
                obs_fork=obs_fork_u,
                m5_state_fork=m5_fork_u,
                prior=prior_b[u : u + 1].detach().cpu().clone(),
                dt=dt_b[u : u + 1].detach().cpu().clone(),
                auth_mask_fork=auth_fork[u].detach().cpu().clone(),
                a_orig=cand_cpu[0].clone(),
                a_candidates=cand_cpu,
                diverging_mv_mask=job.diverging_mv_mask.detach().cpu().clone(),
                branch_outcomes=outcomes,
                outcome_kind=ranking.outcome_kind,
                winner_idx=ranking.winner_idx,
                loser_idxs=ranking.loser_idxs,
                policy_version=int(policy_version),
                rejudged_version=int(policy_version),
                created_step=int(created_step),
                sim_fork_snapshot=unit_snapshots.get(u),
                ranking_tier=ranking.ranking_tier,
                fork_tick=t_f,
                horizon_ticks=int(h_ticks_b[u].item()),
                horizon_phys_s=float(horizon_phys_s),
                tie_rel_tol=rel_tol,
                tie_abs_tol=abs_tol,
                metadata={
                    "unit_idx": int(u),
                    "perturbation_mode": perturbation_mode,
                    "branch_kinds": list(job.branch_kinds),
                    "winner_kind": win_kind,
                    "fork_obs_max_diff": job_obs_diff,
                    "cost_gap_abs": ranking.cost_gap_abs,
                    "cost_gap_rel": ranking.cost_gap_rel,
                    "survival_gap_ticks": ranking.survival_gap_ticks,
                },
                policy_fingerprint=pol_fp,
                causal_prefix=unit_prefixes.get(u),
                branch_kinds=tuple(job.branch_kinds),
            )
            samples.append(sample)

        diagnostics = {
            "n_samples": len(samples),
            "n_branches_total": cursor,
            "fork_tick": t_f,
            "horizon_phys_s": float(horizon_phys_s),
            "perturbation_mode": perturbation_mode,
            "branch_kind_counts": dict(sorted(branch_kind_counts.items())),
            "winner_kind_counts": dict(sorted(winner_kind_counts.items())),
            "max_fork_obs_diff": float(max_fork_obs_diff),
            "n_skipped_pre_dead": n_skipped_pre_dead,
            "n_skipped_no_auth": n_skipped_no_auth,
            "n_skipped_pinned": n_skipped_pinned,
            "horizon_ticks_by_unit": h_ticks_b.detach().cpu().tolist(),
        }
        return (samples, diagnostics) if return_diagnostics else samples
    finally:
        policy.train(was_training)


# ==============================================================================
# 2. Diverging-Action-Only Separate Auxiliary Preference Loss (NEVER Mixed in PPO!)
# ==============================================================================
def compute_diverging_action_preference_loss(
    mu_cur: torch.Tensor,
    std_ref: torch.Tensor,
    a_candidates: torch.Tensor,
    winner_idx: int,
    loser_idxs: Sequence[int],
    diverging_mv_mask: torch.Tensor,
    auth_mask: torch.Tensor,
    *,
    beta_pref: float = 2.0,
    margin: float = 0.0,
    overshoot_weight: float = 0.5,
) -> tuple[torch.Tensor, int, int]:
    """Compute bounded-bracket preference loss STRICTLY on diverging authorized MV(s) at tick `t_f`.

    For each `(winner, loser)` pair on `pair_mask = diverging_mv_mask & auth_mask & (|a_win - a_lose| > 1e-7)`:
      - Let `s = sign(a_win - a_lose) in {-1, +1}` be the verified improving direction on each diverging MV.
      - Winner-capped coordinate:
        `mu_cap = a_win - s * relu(s * (a_win - mu))`
        (equals `mu` up to `a_win`, and saturates strictly at `a_win` whenever `mu` moves past `a_win`
        in the winning direction — eliminating unbounded linear extrapolation beyond tested `+/- delta`!).
      - Bounded preference margin:
        `delta_lp = mean_{m in pair_mask} [ ((a_lose[m] - mu_cap[m])^2 - (a_win[m] - mu_cap[m])^2) / (2 * std_ref[m]^2) ]`
      - Explicit overshoot trust-region penalty whenever `mu` overshoots past `a_win`:
        `overshoot_pen = 0.5 * overshoot_weight * mean_{m in pair_mask} [ (relu(s[m] * (mu[m] - a_win[m])) / std_ref[m])^2 ]`
      - `loss_pair = softplus(margin - beta_pref * delta_lp) + overshoot_pen`

    Mathematical guarantees (for all `beta_pref > 0`, `overshoot_weight > 0`):
      - Strictly convex in `mu[m]` on every diverging MV with UNIQUE global minimum at `mu[m] == a_win[m]`
        (strictly inside the verified tested action bracket — NEVER rewards extrapolating past `a_win`!).
      - `dL / d(mu_cur[m]) == 0.0` IDENTICALLY for every MV `m` where `diverging_mv_mask[m] == 0` or `auth_mask[m] == 0`!
      - `std_ref` is detached so preference supervision never induces Gaussian variance collapse.
    """
    over_w = float(overshoot_weight)
    if not math.isfinite(over_w) or over_w < 0.0:
        raise ValueError(f"overshoot_weight must be finite and >= 0, got {overshoot_weight!r}")

    dev = mu_cur.device
    mu_f = mu_cur.float()
    s_ref = std_ref.detach().to(device=dev, dtype=torch.float32).clamp_min(1e-3)
    inv_2var = 0.5 / s_ref.pow(2)

    a_cands = a_candidates.to(device=dev, dtype=torch.float32)
    div_b = diverging_mv_mask.to(device=dev, dtype=torch.bool)
    auth_b = auth_mask.to(device=dev, dtype=torch.bool)
    base_mask = div_b & auth_b

    a_win = a_cands[int(winner_idx)]
    beta = float(beta_pref)
    marg = float(margin)

    pair_losses: list[torch.Tensor] = []
    n_correct = 0
    for l_idx in loser_idxs:
        li = int(l_idx)
        if li == int(winner_idx):
            continue
        a_lose = a_cands[li]
        pair_mask_b = base_mask & ((a_win - a_lose).abs() > 1e-7)
        if not bool(pair_mask_b.any().item()):
            continue
        pm_f = pair_mask_b.to(dtype=torch.float32)
        n_div = pm_f.sum().clamp_min(1.0)
        # Strictly zero out non-diverging MVs BEFORE any arithmetic with mu_f!
        mu_masked = mu_f * pm_f
        aw_masked = a_win * pm_f
        al_masked = a_lose * pm_f
        dir_sgn = torch.sign(aw_masked - al_masked) * pm_f
        # Cap preference progress strictly at a_win (never reward extrapolating beyond verified step!)
        mu_cap = (aw_masked - dir_sgn * torch.relu(dir_sgn * (aw_masked - mu_masked))) * pm_f
        dist_lose = (al_masked - mu_cap).pow(2) * inv_2var
        dist_win = (aw_masked - mu_cap).pow(2) * inv_2var
        delta_lp = ((dist_lose - dist_win) * pm_f).sum() / n_div
        # Explicit quadratic trust-region restoring penalty for overshooting past a_win
        overshoot = (torch.relu(dir_sgn * (mu_masked - aw_masked)) / s_ref) * pm_f
        overshoot_pen = (0.5 * over_w) * (overshoot.pow(2).sum() / n_div)
        pair_losses.append(torch.nn.functional.softplus(marg - beta * delta_lp) + overshoot_pen)
        if float(delta_lp.detach().item()) > 0.0:
            n_correct += 1

    if not pair_losses:
        return torch.zeros((), device=dev, dtype=torch.float32), 0, 0
    return torch.stack(pair_losses).mean(), len(pair_losses), n_correct


def compute_action_compare_aux_loss(
    policy: M5Policy,
    samples: Sequence[ActionComparisonSample],
    *,
    current_policy_version: int,
    max_version_lag: int = 4,
    beta_pref: float = 2.0,
    margin: float = 0.0,
    overshoot_weight: float = 0.5,
    version_decay: float = 0.85,
    allow_legacy_same_policy: bool = True,
    allow_approx_state_mismatch: bool = False,
    use_bf16: bool = False,
    return_mu: bool = False,
) -> dict[str, Any]:
    """Compute independent diverging-action-only auxiliary preference loss over `samples`.

    CRITICAL #584 Rules Enforced:
      1. Reconstructs detached fork `M5State` cleanly under the CURRENT `policy` weights via
         `reconstruct_fork_policy_states_batch` (replaying pure-public `causal_prefix`, or enforcing
         same-weight `policy_fingerprint` when legacy/stripped), and evaluates differentiable
         `policy.step_act` ONLY at the single fork tick `t_f` (ZERO post-fork trajectory imitation!).
      2. Supervises ONLY `diverging_mv_mask` with bounded-bracket preference loss (exact `0.0`
         gradient on non-diverging MVs, zero unbounded extrapolation past verified `+/- delta`!).
      3. Strictly skips stale samples where `current_policy_version - rejudged_version > max_version_lag`,
         and smoothly discounts non-stale older samples by `version_decay ** lag`.
      4. Returned loss is strictly an independent auxiliary term (NEVER mixed into `logp_old` / PPO IS ratio!).
    """
    if max_version_lag < 0:
        raise ValueError(f"max_version_lag must be >= 0, got {max_version_lag!r}")
    if not (0.0 < float(version_decay) <= 1.0):
        raise ValueError(f"version_decay must be in (0, 1], got {version_decay!r}")

    dev = next(policy.parameters()).device
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")
    s_lo = float(policy.cfg.sigma_min)
    s_hi = float(policy.cfg.sigma_max)

    n_orig_wins = 0
    n_pert_wins = 0
    n_all_failed = 0
    n_tie = 0
    n_stale_skipped = 0
    used_by_kind: dict[str, int] = {k: 0 for k in OUTCOME_KINDS}
    used_by_winner_kind: dict[str, int] = {}

    active_items: list[tuple[int, ActionComparisonSample, int, float]] = []
    for idx, s in enumerate(samples):
        if s.outcome_kind == "original_wins":
            n_orig_wins += 1
        elif s.outcome_kind == "perturbation_wins":
            n_pert_wins += 1
        elif s.outcome_kind == "all_failed":
            n_all_failed += 1
        elif s.outcome_kind == "tie":
            n_tie += 1

        lag = int(current_policy_version) - int(s.rejudged_version)
        if lag > int(max_version_lag):
            n_stale_skipped += 1
            continue
        if not s.has_supervision:
            continue
        eff_lag = max(0, lag)
        weight = float(version_decay) ** eff_lag
        active_items.append((idx, s, eff_lag, weight))

    if not active_items:
        out_empty: dict[str, Any] = {
            "aux_compare_loss": torch.zeros((), device=dev, dtype=torch.float32),
            "n_used": 0,
            "n_pairs": 0,
            "n_stale_skipped": n_stale_skipped,
            "n_orig_wins": n_orig_wins,
            "n_pert_wins": n_pert_wins,
            "n_all_failed": n_all_failed,
            "n_tie": n_tie,
            "n_used_by_kind": used_by_kind,
            "n_used_by_winner_kind": used_by_winner_kind,
            "pairwise_acc": 0.0,
            "mean_version_lag": 0.0,
            "n_reconstructed_from_prefix": 0,
            "n_approx_state_mismatch": 0,
            "warmup_error_warnings": [],
        }
        if return_mu:
            out_empty["mu_cur_by_sample_idx"] = {}
        return out_empty

    # Reconstruct detached gauge-consistent fork M5State under CURRENT policy weights via canonical helper!
    recon_states, recon_diags = reconstruct_fork_policy_states_batch(
        policy,
        [it[1] for it in active_items],
        device=dev,
        use_bf16=use_bf16,
        allow_legacy_same_policy=allow_legacy_same_policy,
        allow_approx_state_mismatch=allow_approx_state_mismatch,
    )
    n_recon_prefix = sum(1 for d in recon_diags if d["reconstructed_from_prefix"])
    n_approx_mismatch = sum(1 for d in recon_diags if d["approx_state_mismatch"])
    warmup_warnings = [str(d["warning"]) for d in recon_diags if d.get("warning") is not None]

    # Group active samples by exact (C, M, has_ctx, need_refresh, has_hist_ring, has_glr, has_lp, has_intent) for bit-exact batched step_act!
    refresh = int(policy.cfg.refresh)
    groups: dict[
        tuple[int, int, bool, bool, bool, bool, bool, bool],
        list[tuple[int, ActionComparisonSample, M5State, int, float]],
    ] = {}
    for item, st_f in zip(active_items, recon_states):
        orig_idx, s, eff_lag, w_s = item
        ncv = int(s.obs_fork.cv_feat.shape[1])
        nmv = int(s.obs_fork.mv_feat.shape[1])
        need_ref = (not bool(st_f.has_ctx)) or ((int(st_f.tick) % refresh) == 0)
        gkey = (
            ncv,
            nmv,
            bool(st_f.has_ctx),
            need_ref,
            st_f.hist_ring is not None,
            st_f.glr_h is not None,
            st_f.learned_pair_state is not None,
            st_f.intent_h is not None,
        )
        groups.setdefault(gkey, []).append((orig_idx, s, st_f, eff_lag, w_s))

    weighted_loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
    weight_total = 0.0
    n_used = 0
    n_pairs_tot = 0
    n_correct_tot = 0
    lag_sum = 0.0
    mu_cur_map: dict[int, torch.Tensor] = {}

    for group_items in groups.values():
        obs_b = _cat_obs_v2_steps([it[1].obs_fork for it in group_items], device=dev)
        st_b = _cat_m5_states([it[2] for it in group_items], device=dev)
        prior_b = torch.cat([it[1].prior.detach() for it in group_items], dim=0).to(device=dev, dtype=torch.float32)
        dt_b = torch.cat([it[1].dt.detach() for it in group_items], dim=0).to(device=dev, dtype=torch.float32)

        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            mu_b, ls_b, _st_unused = policy.step_act(obs_b, prior_b, dt_b, st_b)

        mu_f = mu_b.float()
        std_f = torch.exp(ls_b.float()).clamp(s_lo, s_hi)

        for local_i, (orig_idx, s, _st_f, eff_lag, w_s) in enumerate(group_items):
            assert s.winner_idx is not None
            mu_i = mu_f[local_i]
            if return_mu:
                if mu_i.requires_grad:
                    mu_i.retain_grad()
                mu_cur_map[orig_idx] = mu_i
            loss_i, n_p, n_ok = compute_diverging_action_preference_loss(
                mu_i,
                std_f[local_i],
                s.a_candidates,
                s.winner_idx,
                s.loser_idxs,
                s.diverging_mv_mask,
                s.auth_mask_fork,
                beta_pref=beta_pref,
                margin=margin,
                overshoot_weight=overshoot_weight,
            )
            if n_p > 0:
                weighted_loss_sum = weighted_loss_sum + w_s * loss_i
                weight_total += w_s
                n_used += 1
                n_pairs_tot += n_p
                n_correct_tot += n_ok
                lag_sum += float(eff_lag)
                used_by_kind[s.outcome_kind] = used_by_kind.get(s.outcome_kind, 0) + 1
                wk: Optional[str] = None
                if s.branch_kinds and s.winner_idx < len(s.branch_kinds):
                    wk = s.branch_kinds[s.winner_idx]
                elif s.branch_outcomes and s.winner_idx < len(s.branch_outcomes):
                    wk = s.branch_outcomes[s.winner_idx].branch_kind
                if wk is not None:
                    used_by_winner_kind[wk] = used_by_winner_kind.get(wk, 0) + 1

    if n_used > 0 and weight_total > 0.0:
        aux_loss = weighted_loss_sum / float(weight_total)
        pair_acc = float(n_correct_tot) / float(max(n_pairs_tot, 1))
        mean_lag = lag_sum / float(n_used)
    else:
        aux_loss = torch.zeros((), device=dev, dtype=torch.float32)
        pair_acc = 0.0
        mean_lag = 0.0

    result: dict[str, Any] = {
        "aux_compare_loss": aux_loss,
        "n_used": n_used,
        "n_pairs": n_pairs_tot,
        "n_stale_skipped": n_stale_skipped,
        "n_orig_wins": n_orig_wins,
        "n_pert_wins": n_pert_wins,
        "n_all_failed": n_all_failed,
        "n_tie": n_tie,
        "n_used_by_kind": used_by_kind,
        "n_used_by_winner_kind": dict(sorted(used_by_winner_kind.items())),
        "pairwise_acc": pair_acc,
        "mean_version_lag": mean_lag,
        "n_reconstructed_from_prefix": n_recon_prefix,
        "n_approx_state_mismatch": n_approx_mismatch,
        "warmup_error_warnings": warmup_warnings,
    }
    if return_mu:
        result["mu_cur_by_sample_idx"] = mu_cur_map
    return result


# ==============================================================================
# 3. Versioned Balanced Replay Buffer & Periodic Re-Judger
# ==============================================================================
def _default_bucket_quotas(capacity: int) -> dict[OutcomeKind, int]:
    cap = int(capacity)
    if cap < 1:
        raise ValueError(f"capacity must be >= 1, got {capacity!r}")
    base, rem = divmod(cap, len(OUTCOME_KINDS))
    quotas: dict[OutcomeKind, int] = {}
    for i, kind in enumerate(OUTCOME_KINDS):
        quotas[kind] = base + (1 if i < rem else 0)
    return quotas


class ActionComparisonReplayBuffer:
    """Bounded versioned replay buffer with explicit per-outcome-bucket quotas (zero silent eviction!).

    Maintains separate bounded ring buffers for all 4 outcome kinds (`perturbation_wins`,
    `original_wins`, `all_failed`, `tie`) so bursts of one kind can NEVER silently evict
    `original_wins` or `all_failed` records.
    """

    def __init__(
        self,
        capacity: int = 1024,
        *,
        bucket_quotas: Optional[Mapping[str, int]] = None,
    ) -> None:
        if bucket_quotas is not None:
            q_map: dict[OutcomeKind, int] = {}
            for k in OUTCOME_KINDS:
                qv = int(bucket_quotas.get(k, 0))
                if qv < 0:
                    raise ValueError(f"Bucket quota for {k!r} must be >= 0, got {qv}")
                q_map[k] = qv
            if sum(q_map.values()) <= 0:
                raise ValueError("Sum of bucket_quotas must be > 0")
            self.bucket_quotas: dict[OutcomeKind, int] = q_map
            self.capacity: int = sum(q_map.values())
        else:
            self.bucket_quotas = _default_bucket_quotas(capacity)
            self.capacity = int(capacity)

        self._buckets: dict[OutcomeKind, deque[ActionComparisonSample]] = {
            k: deque() for k in OUTCOME_KINDS
        }
        self._id_to_kind: dict[int, OutcomeKind] = {}
        self.total_added_by_kind: dict[OutcomeKind, int] = {k: 0 for k in OUTCOME_KINDS}
        self.total_evicted_by_kind: dict[OutcomeKind, int] = {k: 0 for k in OUTCOME_KINDS}
        self.total_dropped_invalid: int = 0
        self.total_reclassified: int = 0

    def __len__(self) -> int:
        return sum(len(q) for q in self._buckets.values())

    def contains(self, sample_id: int) -> bool:
        return int(sample_id) in self._id_to_kind

    def bucket_counts(self) -> dict[OutcomeKind, int]:
        return {k: len(self._buckets[k]) for k in OUTCOME_KINDS}

    def add(self, sample: ActionComparisonSample) -> bool:
        """Insert one sample into its outcome bucket, evicting oldest ONLY within that same bucket."""
        kind = sample.outcome_kind
        if kind not in self._buckets:
            raise ValueError(f"Unknown outcome_kind={kind!r}; expected one of {OUTCOME_KINDS}")
        quota = self.bucket_quotas[kind]
        self.total_added_by_kind[kind] += 1
        if quota <= 0:
            self.total_evicted_by_kind[kind] += 1
            return False

        # Remove duplicate sample_id if re-inserted
        if sample.sample_id in self._id_to_kind:
            self.remove(sample.sample_id)

        q = self._buckets[kind]
        while len(q) >= quota:
            evicted = q.popleft()
            self._id_to_kind.pop(evicted.sample_id, None)
            self.total_evicted_by_kind[kind] += 1

        q.append(sample)
        self._id_to_kind[sample.sample_id] = kind
        return True

    def extend(self, samples: Sequence[ActionComparisonSample]) -> int:
        added = 0
        for s in samples:
            if self.add(s):
                added += 1
        return added

    def remove(self, sample_id: int, *, invalid: bool = False) -> bool:
        kind = self._id_to_kind.pop(sample_id, None)
        if kind is None:
            return False
        q = self._buckets[kind]
        for i, item in enumerate(q):
            if item.sample_id == sample_id:
                del q[i]
                if invalid:
                    self.total_dropped_invalid += 1
                return True
        return False

    def reclassify(self, sample: ActionComparisonSample, old_kind: OutcomeKind) -> bool:
        """Move `sample` from `old_kind` bucket to `sample.outcome_kind` bucket after re-judging."""
        new_kind = sample.outcome_kind
        if new_kind == old_kind:
            return True
        if new_kind not in self._buckets:
            raise ValueError(f"Unknown new outcome_kind={new_kind!r}")

        # Remove from old bucket
        if sample.sample_id in self._id_to_kind:
            cur_k = self._id_to_kind.pop(sample.sample_id)
            q_old = self._buckets[cur_k]
            for i, item in enumerate(q_old):
                if item.sample_id == sample.sample_id:
                    del q_old[i]
                    break

        quota = self.bucket_quotas[new_kind]
        self.total_reclassified += 1
        if quota <= 0:
            self.total_evicted_by_kind[new_kind] += 1
            return False

        q_new = self._buckets[new_kind]
        while len(q_new) >= quota:
            evicted = q_new.popleft()
            self._id_to_kind.pop(evicted.sample_id, None)
            self.total_evicted_by_kind[new_kind] += 1

        q_new.append(sample)
        self._id_to_kind[sample.sample_id] = new_kind
        return True

    def all_samples(self) -> list[ActionComparisonSample]:
        out: list[ActionComparisonSample] = []
        for k in OUTCOME_KINDS:
            out.extend(self._buckets[k])
        return out

    def get_stale_samples(
        self,
        current_policy_version: int,
        *,
        min_version_lag: int = 1,
        max_samples: Optional[int] = None,
    ) -> list[ActionComparisonSample]:
        """Return stored samples with `current_policy_version - rejudged_version >= min_version_lag`, oldest first."""
        cur_v = int(current_policy_version)
        min_lag = int(min_version_lag)
        stale = [s for s in self.all_samples() if (cur_v - int(s.rejudged_version)) >= min_lag]
        stale.sort(key=lambda s: (int(s.rejudged_version), int(s.created_step), int(s.sample_id)))
        if max_samples is not None:
            return stale[: max(0, int(max_samples))]
        return stale

    def sample(
        self,
        batch_size: int,
        *,
        current_policy_version: Optional[int] = None,
        max_version_lag: Optional[int] = None,
        balanced: bool = False,
        rng: Optional[random.Random] = None,
    ) -> list[ActionComparisonSample]:
        """Draw up to `batch_size` samples (optionally filtered to fresh versions and/or bucket-balanced)."""
        n_req = max(0, int(batch_size))
        if n_req == 0 or len(self) == 0:
            return []
        r = rng if rng is not None else random.Random()

        def _is_ok(s: ActionComparisonSample) -> bool:
            if current_policy_version is not None and max_version_lag is not None:
                return (int(current_policy_version) - int(s.rejudged_version)) <= int(max_version_lag)
            return True

        if not balanced:
            pool = [s for s in self.all_samples() if _is_ok(s)]
            if len(pool) <= n_req:
                r.shuffle(pool)
                return pool
            return r.sample(pool, n_req)

        pools: dict[OutcomeKind, list[ActionComparisonSample]] = {
            k: [s for s in self._buckets[k] if _is_ok(s)] for k in OUTCOME_KINDS
        }
        non_empty = [k for k in OUTCOME_KINDS if pools[k]]
        if not non_empty:
            return []
        for k in non_empty:
            r.shuffle(pools[k])
        picked: list[ActionComparisonSample] = []
        ptrs = {k: 0 for k in non_empty}
        while len(picked) < n_req:
            progressed = False
            for k in non_empty:
                if len(picked) >= n_req:
                    break
                if ptrs[k] < len(pools[k]):
                    picked.append(pools[k][ptrs[k]])
                    ptrs[k] += 1
                    progressed = True
            if not progressed:
                break
        return picked

    def stats(self, *, current_policy_version: Optional[int] = None, max_version_lag: int = 4) -> dict[str, Any]:
        counts = self.bucket_counts()
        tot = sum(counts.values())
        fracs = {k: (float(counts[k]) / float(tot) if tot > 0 else 0.0) for k in OUTCOME_KINDS}
        out: dict[str, Any] = {
            "total_size": tot,
            "capacity": self.capacity,
            "bucket_quotas": dict(self.bucket_quotas),
            "counts": dict(counts),
            "fractions": fracs,
            "total_added_by_kind": dict(self.total_added_by_kind),
            "total_evicted_by_kind": dict(self.total_evicted_by_kind),
            "total_dropped_invalid": self.total_dropped_invalid,
            "total_reclassified": self.total_reclassified,
        }
        if current_policy_version is not None:
            cur_v = int(current_policy_version)
            lags = [max(0, cur_v - int(s.rejudged_version)) for s in self.all_samples()]
            out["n_stale"] = sum(1 for lg in lags if lg > int(max_version_lag))
            out["mean_version_lag"] = (sum(lags) / float(len(lags))) if lags else 0.0
            out["max_version_lag"] = max(lags) if lags else 0
        return out


@torch.no_grad()
def rejudge_sample(
    sample: ActionComparisonSample,
    current_policy: M5Policy,
    *,
    current_policy_version: int,
    tie_rel_tol: Optional[float] = None,
    tie_abs_tol: Optional[float] = None,
    tie_tol: Optional[float] = None,
    survival_tie_ticks: int = 0,
    allow_legacy_same_policy: bool = True,
    allow_approx_state_mismatch: bool = False,
    policy_fingerprint: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Re-run fixed-horizon continuation from `sample.sim_fork_snapshot` under frozen `current_policy`.

    Always reconstructs `current_policy`'s own causal fork `M5State` from `sample.causal_prefix`
    via `reconstruct_fork_policy_state` (never reusing stale opaque latent states across weights!).
    """
    snap = sample.sim_fork_snapshot
    if snap is None:
        raise ValueError("Cannot rejudge ActionComparisonSample without sim_fork_snapshot")

    dev = torch.device(device) if device is not None else next(current_policy.parameters()).device
    k_cnt = int(sample.a_candidates.shape[0])
    sim_dev = snap.batch_unit.device

    idx_sim = torch.zeros((k_cnt,), device=sim_dev, dtype=torch.long)
    idx_dev = torch.zeros((k_cnt,), device=dev, dtype=torch.long)

    m5_state_u, recon_diag = reconstruct_fork_policy_state(
        current_policy,
        sample,
        device=dev,
        use_bf16=use_bf16,
        allow_legacy_same_policy=allow_legacy_same_policy,
        allow_approx_state_mismatch=allow_approx_state_mismatch,
        policy_fingerprint=policy_fingerprint,
        return_diagnostics=True,
    )

    batch_k = snap.batch_unit.select_units(idx_sim)
    sim_state_k = snap.sim_state_fork.select_units(idx_sim)
    obs_state_k = _select_obs_v2_state(_obs_v2_state_to(snap.obs_state_fork, dev), idx_dev)
    m5_state_k = _select_m5_state(m5_state_u, idx_dev)
    prev_req_k = snap.prev_req_fork.detach().to(device=dev, dtype=torch.float32).repeat(k_cnt, 1)
    prior_k = sample.prior.detach().to(device=dev, dtype=torch.float32).repeat(k_cnt, 1, 1, 1)
    dt_k = sample.dt.detach().to(device=dev, dtype=torch.float32).repeat(k_cnt)
    h_ticks_k = torch.full((k_cnt,), int(snap.horizon_ticks), device=dev, dtype=torch.long)

    was_training = current_policy.training
    current_policy.eval()
    try:
        rollout = _execute_fork_and_frozen_continuation(
            policy=current_policy,
            batch_k=batch_k,
            sim_state_k=sim_state_k,
            obs_state_k=obs_state_k,
            m5_state_k=m5_state_k,
            prev_req_k=prev_req_k,
            prior_k=prior_k,
            dt_k=dt_k,
            cand_actions_k=sample.a_candidates.to(device=dev, dtype=torch.float32),
            horizon_ticks_k=h_ticks_k,
            fork_tick=int(snap.fork_tick),
            unpaired_obs=bool(snap.unpaired_obs),
            guard_mode=snap.guard_mode,
            cost_field=snap.cost_field,
            calm=bool(snap.calm),
            device=dev,
            use_bf16=use_bf16,
        )
    finally:
        current_policy.train(was_training)

    mv_idxs = [o.perturbed_mv_idx for o in sample.branch_outcomes]
    signs = [o.perturb_sign for o in sample.branch_outcomes]
    b_kinds: list[str] = (
        list(sample.branch_kinds)
        if len(sample.branch_kinds) == k_cnt
        else [
            (o.branch_kind if o.branch_kind is not None else ("original" if o.branch_idx == 0 else "single_mv_delta"))
            for o in sample.branch_outcomes
        ]
    )
    new_outcomes = _outcomes_from_rollout_slice(
        rollout,
        0,
        k_cnt,
        a_candidates=sample.a_candidates,
        branch_mv_idxs=mv_idxs,
        branch_signs=signs,
        branch_kinds=b_kinds,
    )

    eff_rel = sample.tie_rel_tol if tie_rel_tol is None else float(tie_rel_tol)
    eff_abs = sample.tie_abs_tol if tie_abs_tol is None else float(tie_abs_tol)
    if tie_tol is not None:
        eff_rel = float(tie_tol)
        eff_abs = float(tie_tol)

    new_ranking = rank_comparison_branches(
        new_outcomes,
        tie_rel_tol=eff_rel,
        tie_abs_tol=eff_abs,
        survival_tie_ticks=survival_tie_ticks,
    )

    mu_cur_fork = rollout.get("clipped_mu_at_fork")
    if mu_cur_fork is None:
        mu_cur_fork = rollout.get("mu_at_fork")
    orig_drift = 0.0
    if mu_cur_fork is not None and sample.a_orig.numel() > 0:
        orig_drift = float((mu_cur_fork[0] - sample.a_orig).abs().amax().item())

    old_kind = sample.outcome_kind
    old_winner = sample.winner_idx
    old_winner_kind: Optional[str] = (
        b_kinds[old_winner] if (old_winner is not None and old_winner < len(b_kinds)) else None
    )
    new_winner_kind: Optional[str] = (
        b_kinds[new_ranking.winner_idx]
        if (new_ranking.winner_idx is not None and new_ranking.winner_idx < len(b_kinds))
        else None
    )
    winner_flipped = new_ranking.winner_idx != old_winner
    kind_flipped = new_ranking.outcome_kind != old_kind
    flipped = winner_flipped or kind_flipped
    invalidated = (old_winner is not None) and (new_ranking.winner_idx != old_winner)

    if recon_diag["reconstructed_from_prefix"]:
        sample.m5_state_fork = _m5_state_to(m5_state_u, "cpu")
        sample.policy_fingerprint = (
            compute_policy_fingerprint(current_policy) if policy_fingerprint is None else str(policy_fingerprint)
        )
    sample.branch_outcomes = new_outcomes
    sample.branch_kinds = tuple(b_kinds)
    sample.outcome_kind = new_ranking.outcome_kind
    sample.ranking_tier = new_ranking.ranking_tier
    sample.winner_idx = new_ranking.winner_idx
    sample.loser_idxs = new_ranking.loser_idxs
    sample.rejudged_version = int(current_policy_version)
    sample.rejudge_count += 1
    sample.last_rejudge_flipped = bool(flipped)
    sample.orig_action_drift = float(orig_drift)
    sample.metadata["branch_kinds"] = list(b_kinds)
    sample.metadata["winner_kind"] = new_winner_kind

    return {
        "old_kind": old_kind,
        "new_kind": new_ranking.outcome_kind,
        "old_winner": old_winner,
        "new_winner": new_ranking.winner_idx,
        "old_winner_kind": old_winner_kind,
        "new_winner_kind": new_winner_kind,
        "flipped": flipped,
        "winner_flipped": winner_flipped,
        "kind_flipped": kind_flipped,
        "invalidated": invalidated,
        "orig_action_drift": orig_drift,
        "reconstructed_from_prefix": bool(recon_diag["reconstructed_from_prefix"]),
        "approx_state_mismatch": bool(recon_diag["approx_state_mismatch"]),
        "stale_latent_linf": float(recon_diag["stale_latent_linf"]),
        "stale_latent_l2": float(recon_diag["stale_latent_l2"]),
        "warmup_error_warning": recon_diag["warning"],
    }


@torch.no_grad()
def rejudge_stale_samples(
    buffer: ActionComparisonReplayBuffer,
    current_policy: M5Policy,
    *,
    current_policy_version: int,
    min_version_lag: int = 1,
    max_samples: Optional[int] = None,
    tie_rel_tol: Optional[float] = None,
    tie_abs_tol: Optional[float] = None,
    tie_tol: Optional[float] = None,
    survival_tie_ticks: int = 0,
    drop_unrejudgeable: bool = True,
    drop_invalidated: bool = False,
    max_action_drift: Optional[float] = None,
    allow_legacy_same_policy: bool = True,
    allow_approx_state_mismatch: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Periodically re-judge stale replay samples under the NEW frozen `current_policy`.

    Re-runs exact fixed-horizon Hflash continuations from stored `SimForkSnapshot`s after
    reconstructing `current_policy`'s causal fork `M5State` from `causal_prefix`, updates
    `rejudged_version = current_policy_version`, reclassifies samples across buckets or drops
    un-rejudgeable / drift-invalidated samples cleanly, and returns exact flip-rate telemetry.
    """
    candidates = buffer.get_stale_samples(
        current_policy_version,
        min_version_lag=min_version_lag,
        max_samples=max_samples,
    )
    target_fp = compute_policy_fingerprint(current_policy) if candidates else None

    n_checked = len(candidates)
    n_rejudged = 0
    n_unrejudgeable = 0
    n_dropped = 0
    n_reclassified = 0
    n_invalidated = 0
    n_recon_prefix = 0
    n_approx_mismatch = 0
    warmup_warnings: list[str] = []
    flip_count = 0
    winner_flip_count = 0
    kind_flip_count = 0
    drift_sum = 0.0
    transitions: dict[str, int] = {}

    for s in candidates:
        if not buffer.contains(s.sample_id):
            continue
        if s.sim_fork_snapshot is None:
            n_unrejudgeable += 1
            if drop_unrejudgeable:
                if buffer.remove(s.sample_id, invalid=True):
                    n_dropped += 1
            continue

        info = rejudge_sample(
            s,
            current_policy,
            current_policy_version=current_policy_version,
            tie_rel_tol=tie_rel_tol,
            tie_abs_tol=tie_abs_tol,
            tie_tol=tie_tol,
            survival_tie_ticks=survival_tie_ticks,
            allow_legacy_same_policy=allow_legacy_same_policy,
            allow_approx_state_mismatch=allow_approx_state_mismatch,
            policy_fingerprint=target_fp,
            device=device,
            use_bf16=use_bf16,
        )
        n_rejudged += 1
        if info["reconstructed_from_prefix"]:
            n_recon_prefix += 1
        if info["approx_state_mismatch"]:
            n_approx_mismatch += 1
            if info["warmup_error_warning"] is not None:
                warmup_warnings.append(str(info["warmup_error_warning"]))
        drift_sum += float(info["orig_action_drift"])
        tkey = f"{info['old_kind']}->{info['new_kind']}"
        transitions[tkey] = transitions.get(tkey, 0) + 1

        if info["flipped"]:
            flip_count += 1
        if info["winner_flipped"]:
            winner_flip_count += 1
        if info["kind_flipped"]:
            kind_flip_count += 1
        if info["invalidated"]:
            n_invalidated += 1

        drift_invalid = (max_action_drift is not None) and (float(info["orig_action_drift"]) > float(max_action_drift))
        drop_now = drift_invalid or (drop_invalidated and bool(info["invalidated"]) and s.winner_idx is None)
        if drop_now:
            if buffer.remove(s.sample_id, invalid=True):
                n_dropped += 1
        elif info["kind_flipped"]:
            buffer.reclassify(s, info["old_kind"])
            n_reclassified += 1

    denom = float(n_rejudged) if n_rejudged > 0 else 1.0
    return {
        "n_checked": n_checked,
        "n_rejudged": n_rejudged,
        "n_unrejudgeable": n_unrejudgeable,
        "n_dropped": n_dropped,
        "n_reclassified": n_reclassified,
        "n_invalidated": n_invalidated,
        "n_reconstructed_from_prefix": n_recon_prefix,
        "n_approx_state_mismatch": n_approx_mismatch,
        "warmup_error_warnings": warmup_warnings,
        "flip_count": flip_count,
        "winner_flip_count": winner_flip_count,
        "kind_flip_count": kind_flip_count,
        "rejudge_flip_rate": (float(flip_count) / denom) if n_rejudged > 0 else 0.0,
        "winner_flip_rate": (float(winner_flip_count) / denom) if n_rejudged > 0 else 0.0,
        "kind_flip_rate": (float(kind_flip_count) / denom) if n_rejudged > 0 else 0.0,
        "mean_orig_action_drift": (drift_sum / denom) if n_rejudged > 0 else 0.0,
        "transition_counts": dict(sorted(transitions.items())),
    }


# ==============================================================================
# Summary & Audit Helpers
# ==============================================================================
def summarize_comparison_samples(samples: Sequence[ActionComparisonSample]) -> dict[str, Any]:
    """Compute exact 4-bucket counts/fractions and Tier-1 survival vs Tier-2 cost breakdown."""
    n = len(samples)
    counts: dict[OutcomeKind, int] = {k: 0 for k in OUTCOME_KINDS}
    tier_counts: dict[RankingTier, int] = {
        "survival_tier": 0,
        "survival_time": 0,
        "cost_tier": 0,
        "none": 0,
    }
    pert_surv = 0
    pert_cost = 0
    orig_surv = 0
    orig_cost = 0
    all_fail_contrast = 0
    all_fail_fatal_tie = 0
    n_supervised = 0
    branch_kind_counts: dict[str, int] = {}
    winner_kind_counts: dict[str, int] = {}

    for s in samples:
        counts[s.outcome_kind] += 1
        tier_counts[s.ranking_tier] += 1
        if s.has_supervision:
            n_supervised += 1
        b_kinds_s = (
            s.branch_kinds
            if s.branch_kinds
            else tuple(
                (o.branch_kind if o.branch_kind is not None else ("original" if o.branch_idx == 0 else "single_mv_delta"))
                for o in s.branch_outcomes
            )
        )
        for bk in b_kinds_s:
            branch_kind_counts[bk] = branch_kind_counts.get(bk, 0) + 1
        if s.winner_idx is not None and s.winner_idx < len(b_kinds_s):
            wk = b_kinds_s[s.winner_idx]
            winner_kind_counts[wk] = winner_kind_counts.get(wk, 0) + 1
        if s.outcome_kind == "perturbation_wins":
            if s.ranking_tier in ("survival_tier", "survival_time"):
                pert_surv += 1
            elif s.ranking_tier == "cost_tier":
                pert_cost += 1
        elif s.outcome_kind == "original_wins":
            if s.ranking_tier in ("survival_tier", "survival_time"):
                orig_surv += 1
            elif s.ranking_tier == "cost_tier":
                orig_cost += 1
        elif s.outcome_kind == "all_failed":
            if s.has_supervision:
                all_fail_contrast += 1
            else:
                all_fail_fatal_tie += 1

    denom = float(n) if n > 0 else 1.0
    surv_total = tier_counts["survival_tier"] + tier_counts["survival_time"]
    cost_total = tier_counts["cost_tier"]
    return {
        "n_samples": n,
        "n_supervised": n_supervised,
        "counts": dict(counts),
        "fractions": {k: (float(counts[k]) / denom if n > 0 else 0.0) for k in OUTCOME_KINDS},
        "ranking_tier_counts": dict(tier_counts),
        "survival_tier_total": surv_total,
        "survival_tier_frac": (float(surv_total) / denom) if n > 0 else 0.0,
        "cost_tier_total": cost_total,
        "cost_tier_frac": (float(cost_total) / denom) if n > 0 else 0.0,
        "perturbation_wins_survival_tier": pert_surv,
        "perturbation_wins_cost_tier": pert_cost,
        "original_wins_survival_tier": orig_surv,
        "original_wins_cost_tier": orig_cost,
        "all_failed_with_survival_contrast": all_fail_contrast,
        "all_failed_identically_fatal": all_fail_fatal_tie,
        "branch_kind_counts": dict(sorted(branch_kind_counts.items())),
        "winner_kind_counts": dict(sorted(winner_kind_counts.items())),
    }


__all__ = [
    "OUTCOME_KINDS",
    "BRANCH_KINDS",
    "OutcomeKind",
    "BranchStatus",
    "RankingTier",
    "BranchKind",
    "PerturbationMode",
    "BranchOutcome",
    "BranchRanking",
    "SimForkSnapshot",
    "CausalPrefixHistory",
    "ActionComparisonSample",
    "ActionComparisonReplayBuffer",
    "compute_policy_fingerprint",
    "reconstruct_fork_policy_state",
    "reconstruct_fork_policy_states_batch",
    "compute_fixed_physical_horizon_ticks",
    "rank_comparison_branches",
    "generate_local_action_comparisons",
    "compute_diverging_action_preference_loss",
    "compute_action_compare_aux_loss",
    "rejudge_sample",
    "rejudge_stale_samples",
    "summarize_comparison_samples",
]
