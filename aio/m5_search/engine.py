"""Unified Improvement-Weighted Self-Distillation Engine for M.5 Real-Hflash Fork Search.

ONE clean, unified off-policy training loop (ZERO PPO, ZERO GAE, ZERO MPC teacher!):
  1. **Multi-Domain Real-Hflash Collection (`collect_search_step`)**:
     - Samples canonical Hflash episodes covering ALL 7 DEV axes with strong balance:
       `12x5` (normal, wired, fault, blind), `24x10`, `48x20`, all 34 `split="train"` MIT
       mechanistic plants (with boosted focus on the 6 representative `mech-train6` plants),
       all 60 compositional training combos, and `TRAIN_MOTHER_TOPOLOGIES` mother graphs
       when available — with ZERO overlap with frozen eval packs or the 20 eval mech plants.
     - Rolls out realistic handover prehistory + `episode_steps` under frozen `policy`,
       maintaining compact CPU causal prefix history (`obs_prefix`, `prefix_exec_actions`,
       `prefix_true_obs_y`, `prefix_valid_cv`).
     - Calls `search_at_fork` at `n_forks_per_ep` diverse anchor ticks (handover / disturbance
       / mid-late), carrying `elite_macro_prev` across consecutive forks and ramping TwoHot
       tail bootstrapping via `wrapper.bootstrap_weight(recent_val_ce, max_weight=...)`.
     - Inserts compact fork search records into `SearchReplayBuffer`, keeping frozen 1-unit
       CPU `(ProcessBatch, SimState, ObsV2State)` snapshots on `reanalyze_store_frac` of forks.
  2. **Unified Improvement-Weighted Self-Distillation (`distill_update`)**:
     - Replays each item's `obs_prefix` with detached early warmup + differentiable tail
       (`prefix_grad_len`, default 16 ticks) through `obs_v2_at_fork`, so temporal, channel,
       pair-memory, Transformer, AxialPairMix, and readout blocks all learn from search!
     - Computes writable-masked SmoothL1 (`beta=0.1`) policy loss weighted by `cand_weights`
       and `sample_confidence`, gentle EMA trust-region anchor (`beta_ema`), and DreamerV3
       Symlog TwoHot value cross-entropy loss (`w_val`).
     - Zero policy update when `sample_confidence == 0` (noise ties).
  3. **Periodic Vectorized Reanalyze**:
     - Every `reanalyze_every` iterations, refreshes high-value stale snapshot records under
       the latest `policy` and `value_head` with exact zero-staleness `M5State` reconstruction.
  4. **Checkpoint-Before-Eval + Live Telemetry (`train_status.py` compatible)**:
     - Writes `config.json`, `metrics.jsonl`, `eval_history.jsonl`, `coverage_ledger.json`,
       resumable `last.pt`, and clean deploy checkpoints (`actor.pt`, `best.pt`, `best_actor.pt`,
       `best_full720.pt`) strictly via `export_deploy_actor_checkpoint`.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import copy
from dataclasses import asdict, dataclass, fields as dc_fields
import inspect
import io
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from aio.m4.core_v5 import (
    M5_SIZES,
    M5Config,
    M5Policy,
    M5State,
    m5_model_name,
    m5_model_size,
)
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    DEV_MECH_TRAIN6_PLANTS,
    format_hold_window_split_line,
    summarize_hold_window_split,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
    M5_FROZEN_EVAL_MECH_PLANTS,
    M5_LINEAR_FAMILIES,
    M5_TRAIN_MECH_DAE,
    M5_TRAIN_MECH_NX,
    M5_TRAIN_MECH_PLANTS,
    M5_TRAIN_SEED_MAX,
    M5_TRAIN_SEED_MIN,
    M5Ticket,
    _build_training_prior,
    _build_work_order_recipe,
    _clean_metric_json,
    _cosine_lr,
    _deck_pick,
    _incumbent_prehistory_action,
    _mix_hash,
    _resolve_device,
    _resolve_ticket_hash,
    _sample_linear_builtin_regulators,
    _train_seed,
    _u64_float,
    build_hflash_batch_for_ticket,
    run_m5_dev_eval,
    save_torch_atomic,
    write_text_atomic,
)
from aio.m4.obs_v2 import (
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    stack_obs_v2_steps,
)
from aio.m5_search.disagreement_roots import (
    DisagreementRootConfig,
    DisagreementRootScorer,
    ROOT_SOURCE_DISAGREEMENT,
    ROOT_SOURCE_FALLBACK,
    ROOT_SOURCE_FIXED,
    ROOT_SOURCE_RANDOM_FLOOR,
    default_m5_ring_slots,
    lookup_m5_state_ring,
    push_m5_state_ring,
)
from aio.m5_search.horizon_adapt import compute_causal_delay_horizon
from aio.m5_search.replay_reanalyze import (
    ChunkForwardGroup,
    PairedPersistReviseGroup,
    PreparedPrefixGroup,
    ReanalyzeResult,
    SearchReplayBuffer,
    SearchReplayItem,
    _cat_obs_v2_time,
    _slice_obs_v2_time,
    can_pre_freeze_snapshot,
    compute_top2_margin_rel,
    forward_items_chunk_with_prefix_grad,
    forward_items_paired_persist_revise,
    forward_items_with_prefix_grad,
    invoke_search_at_fork,
    m5_state_to_cpu,
    obs_v2_state_to,
    obs_v2_step_to_cpu,
    pre_freeze_snapshot_batch,
    prepare_obs_prefix_groups,
    select_m5_state_unit_cpu,
    select_obs_v2_state,
    select_obs_v2_step,
    split_obs_v2_full_seq,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import (
    BIG,
    DMAX,
    HORIZON,
    L_FAIL,
    NSEG,
    CapSpec,
    FaultSpec,
    ProcessBatch,
    SimState,
    flatten_fields,
    pack_layout,
    view_fields,
)
from hflash.plants import prior as PR
from hflash.work_order import HflashWorkOrder, compile_work_order

try:
    from hflash.plants.mother_graph import (
        TRAIN_MOTHER_TOPOLOGIES,
        compile_mother_graph_batch,
    )

    _HAS_MOTHER_GRAPH = True
except Exception:  # pragma: no cover - optional domain module
    TRAIN_MOTHER_TOPOLOGIES = ()  # type: ignore[assignment]
    compile_mother_graph_batch = None  # type: ignore[assignment]
    _HAS_MOTHER_GRAPH = False

# Locked imports from Line A (`fork_search`) & Line B (`policy_init`, `twohot_critic`).
# Guarded cleanly so CLI `--help` and isolated pre-merge unit tests (using sys.modules fakes)
# can import this module before integration merge; `_resolve_search_deps()` resolves them at runtime.
try:
    from aio.m5_search.policy_init import (
        apply_safe_near_zero_action_init,
        export_deploy_actor_checkpoint,
    )
    from aio.m5_search.twohot_critic import (
        M5SearchTrainWrapper,
        SymlogTwoHotValueHead,
        symexp,
        symlog,
    )
    from aio.m5_search.fork_search import (
        ForkSearchResult,
        SearchConfig,
        search_at_fork,
    )

    _SEARCH_DEPS_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as _dep_exc:  # pragma: no cover - resolved via _resolve_search_deps()
    apply_safe_near_zero_action_init = None  # type: ignore[assignment]
    export_deploy_actor_checkpoint = None  # type: ignore[assignment]
    SymlogTwoHotValueHead = None  # type: ignore[assignment]
    M5SearchTrainWrapper = None  # type: ignore[assignment]
    symlog = None  # type: ignore[assignment]
    symexp = None  # type: ignore[assignment]
    SearchConfig = None  # type: ignore[assignment]
    ForkSearchResult = None  # type: ignore[assignment]
    search_at_fork = None  # type: ignore[assignment]
    _SEARCH_DEPS_IMPORT_ERROR = _dep_exc


def _resolve_search_deps() -> None:
    """Resolve locked Line A & Line B imports (supports dynamic mock registration in tests)."""
    global apply_safe_near_zero_action_init
    global export_deploy_actor_checkpoint
    global SymlogTwoHotValueHead
    global M5SearchTrainWrapper
    global symlog
    global symexp
    global SearchConfig
    global ForkSearchResult
    global search_at_fork
    global _SEARCH_DEPS_IMPORT_ERROR

    if all(
        x is not None
        for x in (
            apply_safe_near_zero_action_init,
            export_deploy_actor_checkpoint,
            SymlogTwoHotValueHead,
            M5SearchTrainWrapper,
            symlog,
            symexp,
            SearchConfig,
            ForkSearchResult,
            search_at_fork,
        )
    ):
        return

    from aio.m5_search.fork_search import (
        ForkSearchResult as _ForkSearchResult,
        SearchConfig as _SearchConfig,
        search_at_fork as _search_at_fork,
    )
    from aio.m5_search.policy_init import (
        apply_safe_near_zero_action_init as _apply_safe_init,
        export_deploy_actor_checkpoint as _export_deploy,
    )
    from aio.m5_search.twohot_critic import (
        M5SearchTrainWrapper as _M5SearchTrainWrapper,
        SymlogTwoHotValueHead as _SymlogTwoHotValueHead,
        symexp as _symexp,
        symlog as _symlog,
    )

    apply_safe_near_zero_action_init = _apply_safe_init
    export_deploy_actor_checkpoint = _export_deploy
    SymlogTwoHotValueHead = _SymlogTwoHotValueHead
    M5SearchTrainWrapper = _M5SearchTrainWrapper
    symlog = _symlog
    symexp = _symexp
    SearchConfig = _SearchConfig
    ForkSearchResult = _ForkSearchResult
    search_at_fork = _search_at_fork
    _SEARCH_DEPS_IMPORT_ERROR = None


# ==============================================================================
# Multi-Domain Search Curriculum Constants (Zero Frozen-Eval Leakage!)
# ==============================================================================
_SEARCH_LINEAR_SHAPE_DIMS: dict[str, tuple[int, int, int, int]] = {
    "1x1": (1, 1, 0, 0),
    "1x1_dv": (1, 1, 1, 0),
    "2x1": (2, 1, 1, 0),
    "2x2": (2, 2, 1, 0),
    "12x5": (12, 5, 2, 2),
    "24x10": (24, 10, 4, 4),
    "48x20": (48, 20, 8, 8),
}

# Balanced 100-slot domain schedule giving strong coverage to all 7 DEV axes:
#   60% linear (12x5 normal/wired/fault/blind + 24x10 + 48x20)
#   28% mech (all 34 split="train" MIT plants, boosted focus on DEV_MECH_TRAIN6_PLANTS)
#    7% comp (all 60 compositional training combos)
#    5% mother_graph (strictly TRAIN_MOTHER_TOPOLOGIES when enabled; else hflash_mech)
_SEARCH_DOMAIN_SLOTS_100: tuple[str, ...] = (
    ("hflash_linear",) * 60 + ("hflash_mech",) * 28 + ("hflash_comp",) * 7 + ("hflash_mother",) * 5
)
_SEARCH_DOMAIN_SLOTS_NO_MOTHER_100: tuple[str, ...] = (
    ("hflash_linear",) * 60 + ("hflash_mech",) * 33 + ("hflash_comp",) * 7
)

# SISO + Multi-Loop Stitch 100-slot domain schedule (active ONLY when include_siso=True;
# include_siso=False stays 100% bit-exact on _SEARCH_DOMAIN_SLOTS_100):
#   52% hflash_linear (15.6% pure 1x1, 23.4% SISO/tiny-MIMO, 28.6% MIMO linear)
#   16% hflash_stitch (8.0% independent_stitch + 8.0% shared_resource_stitch across N in {4, 8, 12, 24})
#   21% hflash_mech   (26% when mother_graph disabled)
#    6% hflash_comp
#    5% hflash_mother
_SEARCH_DOMAIN_SLOTS_SISO_100: tuple[str, ...] = (
    ("hflash_linear",) * 52
    + ("hflash_stitch",) * 16
    + ("hflash_mech",) * 21
    + ("hflash_comp",) * 6
    + ("hflash_mother",) * 5
)
_SEARCH_DOMAIN_SLOTS_SISO_NO_MOTHER_100: tuple[str, ...] = (
    ("hflash_linear",) * 52
    + ("hflash_stitch",) * 16
    + ("hflash_mech",) * 26
    + ("hflash_comp",) * 6
)

# 50% 12x5, 25% 24x10, 25% 48x20 so 12x5 normal/wired/fault/blind AND large MIMO all improve together
_SEARCH_LINEAR_SHAPE_SLOTS_20: tuple[str, ...] = ("12x5",) * 10 + ("24x10",) * 5 + ("48x20",) * 5

# SISO-enabled 20-slot linear schedule: with 52% linear share -> 15.6% pure 1x1, 23.4% SISO/tiny-MIMO,
# while preserving 13.0% 12x5, 7.8% 24x10, and 7.8% 48x20 MIMO linear.
_SEARCH_LINEAR_SHAPE_SLOTS_SISO_20: tuple[str, ...] = (
    ("1x1",) * 4
    + ("1x1_dv",) * 2
    + ("2x1",) * 1
    + ("2x2",) * 2
    + ("12x5",) * 5
    + ("24x10",) * 3
    + ("48x20",) * 3
)

# Multi-Loop Block-Diagonal Stitching & Shared-Resource Contention constants (#591)
_SEARCH_STITCH_MODES: tuple[str, ...] = ("independent_stitch", "shared_resource_stitch")
_SEARCH_STITCH_LOOP_COUNTS: tuple[int, ...] = (4, 8, 12, 24)
_SEARCH_STITCH_COMBO_DECK_8: tuple[tuple[str, int], ...] = (
    ("independent_stitch", 4),
    ("independent_stitch", 8),
    ("independent_stitch", 12),
    ("independent_stitch", 24),
    ("shared_resource_stitch", 4),
    ("shared_resource_stitch", 8),
    ("shared_resource_stitch", 12),
    ("shared_resource_stitch", 24),
)
_SEARCH_STITCH_COUPLED_SHAPES_SMALL: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 2),
    (3, 3),
)
_SEARCH_STITCH_COUPLED_SHAPES_LARGE: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 2),
    (3, 3),
    (4, 3),
    (4, 4),
)
_SEARCH_STITCH_LOOP_MIXTURE: dict[str, float] = {
    "standard_v2": 0.25,
    "boundary_park": 0.15,
    "long_delay_rhp": 0.15,
    "grade_transition": 0.15,
    "periodic_disturbance": 0.15,
    "strong_nonlinear": 0.15,
}
_SEARCH_STITCH_COUPLED_FAMILIES: tuple[str, ...] = (
    "constraint_conflict_cascade",
    "constraint_conflict_cascade",
    "boundary_park",
    "standard_v2",
    "long_delay_rhp",
    "grade_transition",
    "periodic_disturbance",
    "strong_nonlinear",
)

# 35% full, 20% primary_only, 15% mixed, 30% blind (prior_mode="none")
_SEARCH_PRIOR_SLOTS_20: tuple[str, ...] = (
    ("full",) * 7 + ("primary_only",) * 4 + ("mixed",) * 3 + ("none",) * 6
)

# All 14 canonical linear families + boosted focus on normal, delay/RHP, zone conflict, shock, and fault
_BOOSTED_LINEAR_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "long_delay_rhp",
    "boundary_park",
    "step_load_shock",
    "multi_fault_stress",
)
_SEARCH_LINEAR_FAMILY_DECK: tuple[str, ...] = M5_LINEAR_FAMILIES + tuple(
    f for f in _BOOSTED_LINEAR_FAMILIES if f in M5_LINEAR_FAMILIES
)

# Strictly split="train" MIT mech plants (all 34 + 2x weight on representative train6!)
assert frozenset(DEV_MECH_TRAIN6_PLANTS).issubset(frozenset(M5_TRAIN_MECH_PLANTS))
assert frozenset(DEV_MECH_TRAIN6_PLANTS).isdisjoint(M5_FROZEN_EVAL_MECH_PLANTS)
_SEARCH_MECH_PLANT_DECK: tuple[str, ...] = M5_TRAIN_MECH_PLANTS + DEV_MECH_TRAIN6_PLANTS

_SEARCH_PREHIST_MODES: tuple[str, ...] = ("prbs", "pi", "confounded_pi", "random")
_SEARCH_PREHIST_MODES_BLIND: tuple[str, ...] = ("prbs", "random", "confounded_pi", "prbs")
_SEARCH_PREHIST_LEN_CHOICES: tuple[int, ...] = (32, 64, 96)


# ==============================================================================
# Configuration (`SearchDistillConfig`) & Multi-Domain Ticket Sampler
# ==============================================================================
@dataclass
class SearchDistillConfig:
    """Unified configuration for M.5 Sampled-MuZero Fork Search + Iterative Self-Distillation."""

    out_dir: str = "runs/m5_search"

    # Architecture (Blackwell G4 flagship defaults: gated_linear + learned_gated)
    size: str = "small"
    window: int = 128
    patch: int = 8
    refresh: int = 8
    deadband: float = 0.0
    sigma_min: float = 0.15
    sigma_max: float = 0.35
    use_temporal_transformer: bool = True
    grad_ckpt: bool = False
    temporal_mode: Literal["gru_ms", "gated_linear"] = "gated_linear"
    pair_mem_mode: Literal["fixed_stats", "learned_gated"] = "learned_gated"
    use_intent_memory: bool = False

    # Multi-domain Hflash episode & VRAM-safe shape scaling (Blackwell G4 defaults)
    batch_size: int = 48
    max_batch_24: int = 32
    max_batch_48: int = 16
    max_batch_mech: int = 24
    max_batch_mech_heavy: int = 12
    max_batch_comp: int = 16
    max_batch_mother: int = 12
    episode_steps: int = 192
    stream_segments: int = 1
    stream_pool_size: int = 4
    max_prehistory: int = 96
    use_work_order: bool = True
    use_mother_graph: bool = True
    include_siso: bool = False
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    env_workers: int = 0
    env_prefetch: int = 16

    # Fork Search hyperparameters (forwarded to SearchConfig)
    n_candidates: int = 24
    cem_rounds: int = 1
    macro_len: int = 4
    horizon_ticks: int = 48
    n_forks_per_ep: int = 6
    n_belief_worlds: int = 2
    max_bootstrap_weight: float = 0.5
    persistent_shift: bool = True
    shift_decay_rho: float = 0.85
    shift_len: int = 12
    orig_scale_floor: float = 0.05
    guided_rollout_prob: float = 0.75
    late_segment_guided_prob: float = 0.0
    use_belief_grad_proposal: bool = False
    diff_grad_horizon: int = 12
    diff_n_grad_steps: int = 1
    diff_step_scales: tuple[float, ...] = (0.15, 0.35, 0.65)
    diff_policy_continuation: bool = False

    # V4 / V4.1 / V4.2 Search & Distillation Upgrades (100% backward-compatible legacy defaults!)
    distill_target_mode: Literal["mixture", "best", "expected_target"] = "mixture"
    dense_chunk_len: int = 1
    chunk_omega_decay: float = 0.92
    full_horizon_hold: bool = False
    calm_hold_zero_mixture: bool = False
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
    lambda_revise: float = 0.40
    persist_omega_decay: float = 0.85
    adaptive_horizon: bool = False
    max_adaptive_horizon: int = 144
    max_adaptive_diff_horizon: int = 136
    diff_multi_knot: bool = False
    diff_shared_path_steps: int = 3
    prune_collapsed_worlds: bool = False
    lazy_hist_ring: bool = False
    fast_fp32_clip: bool = False
    reuse_offset0_state: bool = False
    search_tail_refresh_mult: int = 1
    collect_with_ema: bool = False
    ema_step_per_iter: bool = False
    policy_age_half_life: float = 0.0
    max_policy_age_iters: int = 35
    fresh_mix_frac: float = 0.0
    long_stream_prob: float = 1.0
    prioritize_long_cross: bool = False
    jitter_wired_fork_parity: bool = False
    allow_tf32: bool = False
    compile_policy: bool = False

    # V5 Stage 2 Disagreement-Focused Root Scheduler + Handback-Consistent Search (opt-in!)
    disagreement_roots: bool = False
    random_fork_floor_frac: float = 0.20
    disagree_refractory_ticks: int = 16
    handback_consistent_eval: bool = False

    # Off-Policy Replay & Periodic Reanalyze
    replay_capacity: int = 2048
    max_prefix_len: int = 128
    reanalyze_store_frac: float = 0.35
    reanalyze_every: int = 10
    reanalyze_batch_size: int = 24
    reanalyze_min_age: int = 3
    targeted_reanalyze: bool = False
    reanalyze_audit_frac: float = 0.20
    reanalyze_adaptive_cadence: bool = False
    priority_floor: float = 0.25

    # Improvement-Weighted Self-Distillation + TwoHot Value Loss + EMA Trust Region
    distill_updates: int = 12
    distill_batch_size: int = 32
    prefix_grad_len: int = 16
    lr: float = 2e-4
    lr_min_ratio: float = 0.15
    warmup_frac: float = 0.04
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_tau: float = 0.05
    w_val: float = 0.25
    beta_ema: float = 0.02
    huber_beta: float = 0.05
    safe_init_gain: float = 3e-6
    bf16: Optional[bool] = None

    # Execution, Telemetry, Checkpointing, Pure-DEV Eval & Resume
    iters: int = 2000
    seed: int = 5001
    device: str = "auto"
    cuda_empty_cache_every: int = 0
    log_every: int = 1
    save_every: int = 25
    save_milestones: bool = True
    eval_every: int = 25
    eval_steps: int = 384
    eval_n_scale: float = 0.5
    eval_suites: tuple[str, ...] = DEV_DIAG_SUITE_ORDER
    full_eval_every: int = 100
    full_eval_steps: int = 720
    full_eval_n_scale: float = 1.0
    final_full_eval: Optional[bool] = None
    resume: Optional[str] = None
    stop_after: Optional[int] = None
    mix_profile: str = "m5_search_v1_multidomain"
    ticket_hash_mode: Literal["full", "legacy_8b"] = "full"

    def __post_init__(self) -> None:
        _resolve_ticket_hash(self.ticket_hash_mode)
        if self.size not in M5_SIZES:
            raise ValueError(f"Unsupported size={self.size!r}; valid: {tuple(M5_SIZES.keys())}")
        if self.temporal_mode not in ("gru_ms", "gated_linear"):
            raise ValueError(f"Unsupported temporal_mode={self.temporal_mode!r}")
        if self.pair_mem_mode not in ("fixed_stats", "learned_gated"):
            raise ValueError(f"Unsupported pair_mem_mode={self.pair_mem_mode!r}")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if int(self.episode_steps) < 1:
            raise ValueError(f"episode_steps must be >= 1, got {self.episode_steps!r}")
        if int(self.stream_segments) < 1:
            raise ValueError(f"stream_segments must be >= 1, got {self.stream_segments!r}")
        if int(self.stream_pool_size) < 1:
            raise ValueError(f"stream_pool_size must be >= 1, got {self.stream_pool_size!r}")
        if not (0.0 <= float(self.late_segment_guided_prob) <= 1.0):
            raise ValueError(
                f"late_segment_guided_prob must be in [0, 1], got {self.late_segment_guided_prob!r}"
            )
        if int(self.n_forks_per_ep) < 1:
            raise ValueError(f"n_forks_per_ep must be >= 1, got {self.n_forks_per_ep!r}")
        if int(self.replay_capacity) < 1:
            raise ValueError(f"replay_capacity must be >= 1, got {self.replay_capacity!r}")
        if not (0.0 <= float(self.reanalyze_store_frac) <= 1.0):
            raise ValueError(f"reanalyze_store_frac must be in [0, 1], got {self.reanalyze_store_frac!r}")
        if not (0.0 <= float(self.reanalyze_audit_frac) <= 1.0):
            raise ValueError(f"reanalyze_audit_frac must be in [0, 1], got {self.reanalyze_audit_frac!r}")
        if int(self.cuda_empty_cache_every) < 0:
            raise ValueError(
                f"cuda_empty_cache_every must be >= 0, got {self.cuda_empty_cache_every!r}"
            )
        if self.distill_target_mode not in ("mixture", "best", "expected_target"):
            raise ValueError(
                f"Unsupported distill_target_mode={self.distill_target_mode!r}; "
                "expected 'mixture', 'best', or 'expected_target'"
            )
        if int(self.dense_chunk_len) < 1:
            raise ValueError(f"dense_chunk_len must be >= 1, got {self.dense_chunk_len!r}")
        if not (0.0 < float(self.chunk_omega_decay) <= 1.0):
            raise ValueError(f"chunk_omega_decay must be in (0, 1], got {self.chunk_omega_decay!r}")
        if int(self.max_adaptive_horizon) < 1:
            raise ValueError(f"max_adaptive_horizon must be >= 1, got {self.max_adaptive_horizon!r}")
        if int(self.max_adaptive_diff_horizon) < 1:
            raise ValueError(f"max_adaptive_diff_horizon must be >= 1, got {self.max_adaptive_diff_horizon!r}")
        if int(self.diff_shared_path_steps) < 1:
            raise ValueError(f"diff_shared_path_steps must be >= 1, got {self.diff_shared_path_steps!r}")
        if int(self.search_tail_refresh_mult) < 1:
            raise ValueError(f"search_tail_refresh_mult must be >= 1, got {self.search_tail_refresh_mult!r}")
        if float(self.policy_age_half_life) < 0.0:
            raise ValueError(f"policy_age_half_life must be >= 0, got {self.policy_age_half_life!r}")
        if int(self.max_policy_age_iters) < 0:
            raise ValueError(f"max_policy_age_iters must be >= 0, got {self.max_policy_age_iters!r}")
        if not (0.0 <= float(self.fresh_mix_frac) <= 1.0):
            raise ValueError(f"fresh_mix_frac must be in [0, 1], got {self.fresh_mix_frac!r}")
        if not (0.0 <= float(self.long_stream_prob) <= 1.0):
            raise ValueError(f"long_stream_prob must be in [0, 1], got {self.long_stream_prob!r}")
        if int(self.persist_chunk_len) < 1:
            raise ValueError(f"persist_chunk_len must be >= 1, got {self.persist_chunk_len!r}")
        if int(self.persist_long_delay_chunk_len) < 1:
            raise ValueError(
                f"persist_long_delay_chunk_len must be >= 1, got {self.persist_long_delay_chunk_len!r}"
            )
        if not (0.0 <= float(self.revise_counterfactual_prob) <= 1.0):
            raise ValueError(
                f"revise_counterfactual_prob must be in [0, 1], got {self.revise_counterfactual_prob!r}"
            )
        if not (0.0 <= float(self.wakeup_counterfactual_prob) <= 1.0):
            raise ValueError(
                f"wakeup_counterfactual_prob must be in [0, 1], got {self.wakeup_counterfactual_prob!r}"
            )
        if int(self.revise_tail_len) < 1:
            raise ValueError(f"revise_tail_len must be >= 1, got {self.revise_tail_len!r}")
        if float(self.lambda_revise) < 0.0:
            raise ValueError(f"lambda_revise must be >= 0, got {self.lambda_revise!r}")
        if not (0.0 < float(self.persist_omega_decay) <= 1.0):
            raise ValueError(f"persist_omega_decay must be in (0, 1], got {self.persist_omega_decay!r}")
        if not (0.0 <= float(self.random_fork_floor_frac) <= 1.0):
            raise ValueError(
                f"random_fork_floor_frac must be in [0, 1], got {self.random_fork_floor_frac!r}"
            )
        if int(self.disagree_refractory_ticks) < 0:
            raise ValueError(
                f"disagree_refractory_ticks must be >= 0, got {self.disagree_refractory_ticks!r}"
            )

    def to_m5_config(self) -> M5Config:
        return M5Config(
            size=self.size,
            window=int(self.window),
            patch=int(self.patch),
            refresh=int(self.refresh),
            deadband=float(self.deadband),
            sigma_min=float(self.sigma_min),
            sigma_max=float(self.sigma_max),
            use_temporal_transformer=bool(self.use_temporal_transformer),
            grad_ckpt=bool(self.grad_ckpt),
            temporal_mode=self.temporal_mode,
            pair_mem_mode=self.pair_mem_mode,
            use_intent_memory=bool(self.use_intent_memory),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_suites"] = list(self.eval_suites)
        return d


@dataclass(frozen=True)
class SearchTicket:
    """Deterministic multi-domain episode ticket for one fork-search collection step."""

    iter_idx: int
    domain: Literal["hflash_linear", "hflash_mech", "hflash_comp", "hflash_mother", "hflash_stitch"]
    domain_draw_idx: int
    family: str
    shape: str
    dims: Optional[tuple[int, int, int, int]]
    comp_z: Optional[int]
    comp_topology: Optional[str]
    mother_topology: Optional[str]
    prior_mode: Literal["full", "primary_only", "mixed", "none"]
    prehistory_steps: int
    prehistory_mode: str
    quiet: bool
    use_work_order: bool
    batch_size: int
    env_seed: int
    wo_seed: int
    search_seed: int
    outer_pi_certified_dir_prob: float = 0.0
    wiring_mode_weights: Optional[tuple[float, ...]] = None
    outer_pi_cross_pv_cascade_prob: float = 0.0


def _search_slot_domain_and_index(
    iter_idx: int,
    base_seed: int,
    *,
    enable_mother: bool,
    include_siso: bool = False,
    hash_fn: Optional[Callable[..., int]] = None,
) -> tuple[str, int]:
    has_mother = enable_mother and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0
    if include_siso:
        slots_base = _SEARCH_DOMAIN_SLOTS_SISO_100 if has_mother else _SEARCH_DOMAIN_SLOTS_SISO_NO_MOTHER_100
        salt = "m5_search_domain_siso_v1"
    else:
        slots_base = _SEARCH_DOMAIN_SLOTS_100 if has_mother else _SEARCH_DOMAIN_SLOTS_NO_MOTHER_100
        salt = "m5_search_domain_v1"
    ep, rem = divmod(int(iter_idx), 100)
    rng = random.Random((_mix_hash if hash_fn is None else hash_fn)(base_seed, ep, salt))
    slots = list(slots_base)
    rng.shuffle(slots)
    dom = slots[rem]
    quota = slots_base.count(dom)
    prior_in_ep = sum(1 for x in slots[:rem] if x == dom)
    return dom, ep * quota + prior_in_ep


_HIGH_PRIORITY_LONG_FAMILIES: frozenset[str] = frozenset(
    (
        "long_delay_rhp",
        "multi_fault_stress",
        "constraint_conflict_cascade",
        "safety_trip_unstable",
        "grade_transition",
    )
)


def _effective_long_stream_prob(tkt: SearchTicket, cfg: SearchDistillConfig) -> float:
    """Return effective long-stream probability for `tkt` (budget-neutral priority reallocation when enabled)."""
    lsp = float(getattr(cfg, "long_stream_prob", 1.0))
    if lsp <= 0.0:
        return 0.0
    if lsp >= 1.0:
        return 1.0
    if not bool(getattr(cfg, "prioritize_long_cross", False)):
        return lsp
    if bool(tkt.quiet):
        return min(lsp, 0.10)
    is_high_prio = (
        (tkt.shape in ("24x10", "48x20"))
        or (tkt.family in _HIGH_PRIORITY_LONG_FAMILIES)
        or (tkt.domain == "hflash_mother")
        or (bool(tkt.use_work_order) and (tkt.domain in ("hflash_mech", "hflash_mother")))
    )
    if is_high_prio:
        return min(0.70, 2.0 * lsp)
    return max(0.10, 0.45 * lsp)


def _linear_shape_and_draw_index(
    dom_idx: int,
    base_seed: int,
    *,
    hash_fn: Optional[Callable[..., int]] = None,
    shape_slots: tuple[str, ...] = _SEARCH_LINEAR_SHAPE_SLOTS_20,
    salt: str = "m5_search_lin_shape_v1",
) -> tuple[str, int]:
    """Deterministically pick linear shape from `shape_slots` and its O(1) per-shape draw index."""
    n_slots = len(shape_slots)
    ep_s, pos_s = divmod(int(dom_idx), n_slots)
    rng_s = random.Random((_mix_hash if hash_fn is None else hash_fn)(base_seed, ep_s, salt))
    order_s = list(range(n_slots))
    rng_s.shuffle(order_s)
    shape = str(shape_slots[order_s[pos_s]])
    quota_s = shape_slots.count(shape)
    prior_in_ep = sum(1 for idx_p in order_s[:pos_s] if shape_slots[idx_p] == shape)
    return shape, ep_s * quota_s + prior_in_ep


def sample_search_ticket(iter_idx: int, cfg: SearchDistillConfig) -> SearchTicket:
    """Statelessly sample one multi-domain Hflash ticket at `iter_idx` (strictly train seed band)."""
    base_seed = int(cfg.seed)
    include_siso = bool(getattr(cfg, "include_siso", False))
    hfn = _resolve_ticket_hash(getattr(cfg, "ticket_hash_mode", "full"))
    dom, dom_idx = _search_slot_domain_and_index(
        iter_idx,
        base_seed,
        enable_mother=bool(cfg.use_mother_graph),
        include_siso=include_siso,
        hash_fn=hfn,
    )
    env_seed = _train_seed(iter_idx, base_seed, "search_env", hash_fn=hfn)
    wo_seed = _train_seed(iter_idx, base_seed, "search_wo", hash_fn=hfn)
    search_seed = _train_seed(iter_idx, base_seed, "search_act", hash_fn=hfn)

    prior_mode: Literal["full", "primary_only", "mixed", "none"] = _deck_pick(
        _SEARCH_PRIOR_SLOTS_20, iter_idx, base_seed, "m5_search_prior_v1", hash_fn=hfn
    )

    h_cold = _u64_float(hfn(base_seed, iter_idx, "m5_search_cold_v1"))
    cold_prob = 0.40 if prior_mode == "none" else 0.25
    if (h_cold < cold_prob) or int(cfg.max_prehistory) <= 0:
        pre_steps = 0
        pre_mode = "cold_start"
    else:
        raw_pre = int(
            _SEARCH_PREHIST_LEN_CHOICES[
                int(hfn(base_seed, iter_idx, "m5_search_prelen_v1") % len(_SEARCH_PREHIST_LEN_CHOICES))
            ]
        )
        cap_pre = min(int(cfg.max_prehistory), max(4, int(cfg.episode_steps) // 2))
        pre_steps = min(raw_pre, cap_pre)
        modes = _SEARCH_PREHIST_MODES_BLIND if prior_mode == "none" else _SEARCH_PREHIST_MODES
        pre_mode = str(modes[int(hfn(base_seed, iter_idx, "m5_search_premode_v1") % len(modes))])

    h_quiet = _u64_float(hfn(base_seed, iter_idx, "m5_search_quiet_v1"))
    h_wired = _u64_float(hfn(base_seed, iter_idx, "m5_search_wired_v1"))

    if dom == "hflash_linear":
        shape_slots = _SEARCH_LINEAR_SHAPE_SLOTS_SISO_20 if include_siso else _SEARCH_LINEAR_SHAPE_SLOTS_20
        shape_salt = "m5_search_lin_shape_siso_v1" if include_siso else "m5_search_lin_shape_v1"
        if bool(getattr(cfg, "prioritize_long_cross", False)):
            shape, shape_draw_idx = _linear_shape_and_draw_index(
                dom_idx, base_seed, hash_fn=hfn, shape_slots=shape_slots, salt=shape_salt
            )
            dims = _SEARCH_LINEAR_SHAPE_DIMS[shape]
            family = str(_deck_pick(_SEARCH_LINEAR_FAMILY_DECK, shape_draw_idx, base_seed, f"m5_search_lin_fam_{shape}_v2", hash_fn=hfn))
            quiet = (h_quiet < 0.08) and (
                family not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition")
            )
            if include_siso:
                wired_prob = (
                    0.65
                    if family == "multi_fault_stress"
                    else (0.50 if shape in ("1x1", "1x1_dv", "2x1", "2x2", "12x5") else 0.35)
                )
            else:
                wired_prob = 0.65 if family == "multi_fault_stress" else 0.50
        else:
            shape = str(_deck_pick(shape_slots, dom_idx, base_seed, shape_salt, hash_fn=hfn))
            dims = _SEARCH_LINEAR_SHAPE_DIMS[shape]
            family = str(_deck_pick(_SEARCH_LINEAR_FAMILY_DECK, dom_idx, base_seed, "m5_search_lin_fam_v1", hash_fn=hfn))
            quiet = (h_quiet < 0.08) and (
                family not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition")
            )
            # Mix wired & unwired cleanly so BOTH dev-linear-* (unwired) AND dev-wired-normal / dev-fault improve!
            if include_siso:
                wired_prob = (
                    0.65
                    if family == "multi_fault_stress"
                    else (0.50 if shape in ("1x1", "1x1_dv", "2x1", "2x2", "12x5") else 0.35)
                )
            else:
                wired_prob = 0.65 if family == "multi_fault_stress" else (0.50 if shape == "12x5" else 0.35)
        wired = bool(cfg.use_work_order) and (h_wired < wired_prob)
        if shape == "48x20":
            bsz = min(int(cfg.batch_size), int(cfg.max_batch_48))
        elif shape == "24x10":
            bsz = min(int(cfg.batch_size), int(cfg.max_batch_24))
        else:
            bsz = int(cfg.batch_size)
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_linear",
            domain_draw_idx=int(dom_idx),
            family=family,
            shape=shape,
            dims=dims,
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    if dom == "hflash_stitch":
        stitch_mode, n_loops = _deck_pick(
            _SEARCH_STITCH_COMBO_DECK_8,
            dom_idx,
            base_seed,
            "m5_search_stitch_combo_v1",
            hash_fn=hfn,
        )
        n_loops = int(n_loops)
        if stitch_mode == "independent_stitch":
            c_tot, m_tot, n_blk = n_loops, n_loops, n_loops
            shape_str = f"stitch_indep_{n_loops}x{n_loops}"
            comp_topo: Optional[str] = None
        else:
            cpl_deck = (
                _SEARCH_STITCH_COUPLED_SHAPES_SMALL
                if n_loops <= 4
                else _SEARCH_STITCH_COUPLED_SHAPES_LARGE
            )
            c_sub, m_sub = _deck_pick(
                cpl_deck,
                dom_idx,
                base_seed,
                f"m5_search_stitch_cpl_{n_loops}_v1",
                hash_fn=hfn,
            )
            n_indep = max(1, n_loops - int(c_sub))
            c_tot = int(c_sub) + n_indep
            m_tot = int(m_sub) + n_indep
            n_blk = 1 + n_indep
            shape_str = f"stitch_shared_{c_tot}x{m_tot}_c{int(c_sub)}x{int(m_sub)}"
            comp_topo = f"{int(c_sub)}x{int(m_sub)}"
        bsz = min(int(cfg.batch_size), int(cfg.max_batch_24)) if c_tot >= 24 else int(cfg.batch_size)
        wired = bool(cfg.use_work_order) and (h_wired < 0.45)
        quiet = h_quiet < 0.08
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_stitch",
            domain_draw_idx=int(dom_idx),
            family=str(stitch_mode),
            shape=shape_str,
            dims=(int(c_tot), int(m_tot), 0, int(n_blk)),
            comp_z=None,
            comp_topology=comp_topo,
            mother_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    if dom == "hflash_mech":
        plant_name = str(_deck_pick(_SEARCH_MECH_PLANT_DECK, dom_idx, base_seed, "m5_search_mech_v1", hash_fn=hfn))
        nx = M5_TRAIN_MECH_NX.get(plant_name, 8)
        is_heavy = (nx >= 40) or (plant_name in M5_TRAIN_MECH_DAE)
        bsz = min(
            int(cfg.batch_size),
            int(cfg.max_batch_mech_heavy if is_heavy else cfg.max_batch_mech),
        )
        wired = bool(cfg.use_work_order) and (h_wired < 0.40)
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_mech",
            domain_draw_idx=int(dom_idx),
            family=plant_name,
            shape="mech",
            dims=None,
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=(h_quiet < 0.08),
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    if dom == "hflash_mother" and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0:
        topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, dom_idx, base_seed, "m5_search_mother_v1", hash_fn=hfn))
        bsz = min(int(cfg.batch_size), int(cfg.max_batch_mother))
        wired = bool(cfg.use_work_order) and (h_wired < 0.50)
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_mother",
            domain_draw_idx=int(dom_idx),
            family=f"mother:{topo}",
            shape="mother",
            dims=None,
            comp_z=None,
            comp_topology=None,
            mother_topology=topo,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=(h_quiet < 0.06),
            use_work_order=wired,
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            search_seed=search_seed,
        )

    # hflash_comp: 60/60 stratified train compositional combos
    c_fam, c_z, c_topo = _deck_pick(M5_COMP_COMBOS, dom_idx, base_seed, "m5_search_comp_v1", hash_fn=hfn)
    bsz = min(int(cfg.batch_size), int(cfg.max_batch_comp))
    wired = bool(cfg.use_work_order) and (h_wired < 0.40)
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_comp",
        domain_draw_idx=int(dom_idx),
        family=f"{c_fam}:{c_z}z:{c_topo}",
        shape=f"comp_{c_z}z",
        dims=None,
        comp_z=int(c_z),
        comp_topology=str(c_topo),
        mother_topology=None,
        prior_mode=prior_mode,
        prehistory_steps=pre_steps,
        prehistory_mode=pre_mode,
        quiet=(h_quiet < 0.06),
        use_work_order=wired,
        batch_size=max(1, bsz),
        env_seed=env_seed,
        wo_seed=wo_seed,
        search_seed=search_seed,
    )


# ==============================================================================
# Hflash Multi-Loop Block-Diagonal Stitching & Shared-Resource Contention (#591)
# ==============================================================================
def _parse_stitch_ticket_spec(ticket: SearchTicket) -> tuple[str, int, int, int]:
    """Resolve `(stitch_mode, n_loops, c_sub, m_sub)` cleanly from `SearchTicket`."""
    mode = str(ticket.family).strip()
    if mode not in _SEARCH_STITCH_MODES:
        raise ValueError(
            f"Unsupported hflash_stitch family={mode!r}; expected one of {_SEARCH_STITCH_MODES}"
        )
    if ticket.dims is not None and len(ticket.dims) >= 2 and int(ticket.dims[0]) >= 2:
        n_loops = int(ticket.dims[0])
    else:
        n_loops = 8
        for tok in str(ticket.shape).replace("-", "_").split("_"):
            if "x" in tok and not tok.startswith("c"):
                left = tok.split("x", 1)[0]
                if left.isdigit():
                    n_loops = int(left)
                    break

    if mode == "independent_stitch":
        return mode, max(2, n_loops), 0, 0

    c_sub, m_sub = 0, 0
    topo_str = str(ticket.comp_topology or "").strip()
    if "x" in topo_str:
        parts = topo_str.split("x", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            c_sub, m_sub = int(parts[0]), int(parts[1])
    if c_sub <= 0 or m_sub <= 0:
        for tok in str(ticket.shape).split("_"):
            if tok.startswith("c") and "x" in tok[1:]:
                parts = tok[1:].split("x", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    c_sub, m_sub = int(parts[0]), int(parts[1])
                    break
    if c_sub <= 0 or m_sub <= 0:
        cpl_deck = (
            _SEARCH_STITCH_COUPLED_SHAPES_SMALL
            if n_loops <= 4
            else _SEARCH_STITCH_COUPLED_SHAPES_LARGE
        )
        c_sub, m_sub = cpl_deck[int(_mix_hash(ticket.env_seed, n_loops, "stitch_cpl_fb") % len(cpl_deck))]

    c_sub = max(2, min(c_sub, max(2, n_loops - 1)))
    m_sub = max(2, min(m_sub, c_sub))
    return mode, max(c_sub + 1, n_loops), c_sub, m_sub


def _enforce_shared_resource_coupling(
    b_cpl: ProcessBatch,
    *,
    seed: int,
    quiet: bool,
    handover_tick: int,
    control_horizon: int,
) -> ProcessBatch:
    """Guarantee strong physical shared-resource off-diagonal coupling (`0.5-2.0x` diag) + equilibrium.

    Operates strictly on canonical CPU float32 `b_cpl` (`permute_slots=False`, shape `(c_sub, m_sub)`):
      - Preserves primary paired gain signs (100% consistent with `c['psign']`).
      - Populates all off-diagonal `(i, j)` inside `(c_sub, m_sub)` (including shared header CV rows
        `i >= m_sub` in `3x2`/`4x3`) with strong physical coupling `0.55-1.85x` primary gain magnitude,
        guaranteed strictly well-conditioned (`sv_min / sv_max >= 0.16` via skew-sign fallback when a
        symmetric header draw lands near singularity).
      - Populates realistic stable FOPDT dynamics (`p1r`, `p2r`, `c0r=1`, `c1r=0`, `dead in [0, 6]`)
        on any newly activated off-diagonal edge.
      - Compensates `P['bias']` and `c['bias']` by `-dK @ start['ue']` for exact `k=0` equilibrium.
      - Adds realistic shared-resource slew disparity & `CapSpec` curtailment inside `[0:m_sub]` on
        non-quiet episodes without ever touching outside independent loops.
    """
    n = int(b_cpl.n)
    c_sub = int(b_cpl.ncv)
    m_sub = int(b_cpl.nmv)
    nseg = int(b_cpl.nseg)
    dt = b_cpl.dtype

    p_segs = [view_fields(b_cpl.P[:, e], b_cpl.lay) for e in range(nseg)]
    p_segs = [{k: v.clone() for k, v in d.items()} for d in p_segs]
    c_new = {k: v.clone() for k, v in b_cpl.c.items()}
    link0 = (c_new["link"] > 0.5).cpu()  # (B, c_sub, m_sub)
    ue0 = b_cpl.start["ue"].clone()  # (B, m_sub)
    K0 = p_segs[0]["K"][:, :, :m_sub].clone()
    dK = torch.zeros_like(K0)

    rng = random.Random(int(_mix_hash(seed, c_sub, m_sub, "stitch_shared_cpl_v1")) & 0x7FFFFFFF)

    for u in range(n):
        k_u = K0[u].clone()  # (c_sub, m_sub)
        p_rows: list[int] = []
        used_rows: set[int] = set()
        for j in range(m_sub):
            linked = [i for i in range(c_sub) if bool(link0[u, i, j].item()) and i not in used_rows]
            if linked:
                r_j = linked[0]
            else:
                cand_r = [i for i in range(c_sub) if i not in used_rows]
                r_j = max(cand_r, key=lambda i: abs(float(k_u[i, j].item()))) if cand_r else (j % c_sub)
            p_rows.append(r_j)
            used_rows.add(r_j)

        # Ensure primary paired gains are well above zero while keeping exact original sign
        diag_abs = []
        diag_sgn = []
        for j in range(m_sub):
            r_j = p_rows[j]
            val = float(k_u[r_j, j].item())
            sgn = 1.0 if val >= 0.0 else -1.0
            mag = max(abs(val), 0.50)
            k_u[r_j, j] = sgn * mag
            diag_abs.append(mag)
            diag_sgn.append(sgn)

        med_diag = sorted(diag_abs)[len(diag_abs) // 2]
        # Archetype A (shared utility header, coherent header sign) vs B (coupled recycle/cascade)
        use_header_arch = rng.random() < 0.55
        hdr_sign = -1.0 if rng.random() < 0.5 else 1.0

        # Populate square cross-loop off-diagonal entries with 0.55..1.85x primary gain
        for r_idx in range(m_sub):
            row_i = p_rows[r_idx]
            d_i = diag_abs[r_idx]
            for j in range(m_sub):
                if j == r_idx:
                    continue
                cur_val = float(k_u[row_i, j].item())
                if 0.52 * d_i <= abs(cur_val) <= 1.95 * d_i:
                    continue
                if use_header_arch:
                    alpha = rng.uniform(0.55, 1.35)
                    sgn_ij = -diag_sgn[r_idx] * diag_sgn[j] if rng.random() < 0.75 else (diag_sgn[r_idx] * diag_sgn[j])
                else:
                    alpha = rng.uniform(0.65, 1.85) if ((r_idx + 1) % m_sub == j) else rng.uniform(0.52, 1.25)
                    sgn_ij = (1.0 if r_idx < j else -1.0) * diag_sgn[r_idx] * diag_sgn[j]
                k_u[row_i, j] = sgn_ij * alpha * d_i

        # Check conditioning of the m_sub x m_sub primary balance matrix; skew-sign fallback guarantees nonsingular
        A_sq = torch.stack([k_u[p_rows[r_idx]] for r_idx in range(m_sub)], dim=0)
        sv = torch.linalg.svdvals(A_sq.float())
        if float(sv[-1].item()) < max(0.15, 0.18 * float(sv[0].item())):
            for r_idx in range(m_sub):
                row_i = p_rows[r_idx]
                for j in range(r_idx + 1, m_sub):
                    row_j = p_rows[j]
                    # Make D^{-1} K_off skew-symmetric in sign -> mathematically guaranteed sv_min >= min(|d|)
                    desired_prod = -diag_sgn[r_idx] * diag_sgn[j]
                    cur_ji = float(k_u[row_j, r_idx].item())
                    sgn_ji = 1.0 if cur_ji >= 0.0 else -1.0
                    k_u[row_i, j] = (desired_prod * sgn_ji) * abs(float(k_u[row_i, j].item()))

        # Extra shared-header / shared-inventory CV rows (e.g. row 2 in 3x2, row 3 in 4x3) couple to ALL m_sub MVs!
        extra_rows = [i for i in range(c_sub) if i not in used_rows]
        for ex_i in extra_rows:
            for j in range(m_sub):
                cur_val = float(k_u[ex_i, j].item())
                if 0.52 * med_diag <= abs(cur_val) <= 1.95 * med_diag:
                    continue
                alpha_ex = rng.uniform(0.60, 1.75)
                sgn_ex = hdr_sign * diag_sgn[j] if use_header_arch else (1.0 if rng.random() < 0.5 else -1.0)
                k_u[ex_i, j] = sgn_ex * alpha_ex * med_diag

        dK[u] = k_u - K0[u]

        # Populate clean stable FOPDT dynamics on any newly activated off-diagonal edge
        for i in range(c_sub):
            for j in range(m_sub):
                if abs(float(K0[u, i, j].item())) < 1e-4 and abs(float(k_u[i, j].item())) >= 1e-4:
                    tau1 = rng.uniform(3.0, 18.0)
                    tau2 = tau1 * rng.uniform(0.30, 0.70)
                    dead_ij = float(rng.randint(0, 6))
                    for e in range(nseg):
                        p_segs[e]["p1r"][u, i, j] = -1.0 / tau1
                        p_segs[e]["p2r"][u, i, j] = -1.0 / tau2
                        p_segs[e]["p1i"][u, i, j] = 0.0
                        p_segs[e]["p2i"][u, i, j] = 0.0
                        p_segs[e]["c0r"][u, i, j] = 1.0
                        p_segs[e]["c0i"][u, i, j] = 0.0
                        p_segs[e]["c1r"][u, i, j] = 0.0
                        p_segs[e]["c1i"][u, i, j] = 0.0
                        p_segs[e]["dead"][u, i, j] = dead_ij

    # Apply K_new proportionally across all segments (prevents additive cancellation on PROC segments!)
    # and apply exact k=0 equilibrium bias compensation.
    K0_new = K0 + dK
    bias_shift0 = torch.bmm(dK, ue0.unsqueeze(-1)).squeeze(-1)  # (B, c_sub)
    for e in range(nseg):
        K_orig_e = p_segs[e]["K"][:, :, :m_sub]
        if e == 0:
            K_e_new = K0_new
        else:
            changed = (K_orig_e - K0).abs() > 1e-6
            has_k0 = K0.abs() > 1e-4
            safe_k0 = torch.where(has_k0, K0, torch.ones_like(K0))
            ratio_e = (K_orig_e / safe_k0).clamp(0.55, 1.80)
            K_e_new = torch.where(changed & has_k0, K0_new * ratio_e, K0_new)
        dK_e = K_e_new - K_orig_e
        p_segs[e]["K"][:, :, :m_sub] = K_e_new
        p_segs[e]["bias"] = p_segs[e]["bias"] - torch.bmm(dK_e, ue0.unsqueeze(-1)).squeeze(-1)
    c_new["bias"] = c_new["bias"] - bias_shift0
    P_new = torch.stack([flatten_fields(p_e, PR.SEG_FIELDS) for p_e in p_segs], dim=1)

    # Shared-resource MV slew disparity + curtailment conflict (CapSpec) strictly inside [0:m_sub]
    cap_new = b_cpl.cap
    if not quiet:
        slew_new = c_new["slew"].clone()
        for u in range(n):
            if rng.random() < 0.50 and m_sub >= 2:
                j_slow = rng.randrange(m_sub)
                slew_new[u, j_slow] = (slew_new[u, j_slow] * rng.uniform(0.42, 0.68)).clamp_min(0.008)
        c_new["slew"] = slew_new

        if cap_new is None and m_sub >= 2:
            cap_act = torch.zeros((n, m_sub), dtype=torch.bool)
            cap_k0 = torch.zeros((n, m_sub), dtype=torch.long)
            cap_dur = torch.ones((n, m_sub), dtype=torch.long)
            cap_lo = torch.zeros((n, m_sub), dtype=dt)
            cap_hi = torch.ones((n, m_sub), dtype=dt)
            expose_obs = torch.zeros((n,), dtype=torch.bool)
            narrow_lim = torch.zeros((n,), dtype=torch.bool)
            un0 = b_cpl.start["un"]
            k0_lo = max(6, int(handover_tick) // 2)
            k0_hi = max(k0_lo + 12, int(handover_tick) + max(24, int(control_horizon) // 2))
            dur_hi = max(48, min(140, max(48, int(control_horizon))))
            for u in range(n):
                if rng.random() < 0.65:
                    j_cap = rng.randrange(m_sub)
                    cap_act[u, j_cap] = True
                    cap_k0[u, j_cap] = rng.randint(k0_lo, k0_hi)
                    cap_dur[u, j_cap] = rng.randint(36, dur_hi)
                    d_cut = rng.uniform(0.16, 0.32)
                    u_nom = float(un0[u, j_cap].item())
                    if rng.random() < 0.50:
                        cap_hi[u, j_cap] = max(0.08, min(0.82, u_nom - d_cut))
                    else:
                        cap_lo[u, j_cap] = max(0.18, min(0.92, u_nom + d_cut))
                    exp_u = rng.random() < 0.85
                    expose_obs[u] = exp_u
                    narrow_lim[u] = exp_u and (rng.random() < 0.50)
            if bool(cap_act.any()):
                cap_new = CapSpec(
                    active=cap_act,
                    k0=cap_k0,
                    dur=cap_dur,
                    cap_lo=cap_lo,
                    cap_hi=cap_hi,
                    expose_obs=expose_obs,
                    narrow_lim=narrow_lim,
                )

    return ProcessBatch(
        n=b_cpl.n,
        dims=(b_cpl.ncv, b_cpl.nmv, b_cpl.nd, b_cpl.nq),
        P=P_new,
        lay=b_cpl.lay,
        T=b_cpl.T.clone(),
        tlay=b_cpl.tlay,
        c=c_new,
        start={k: v.clone() for k, v in b_cpl.start.items()},
        seg_k=b_cpl.seg_k.clone(),
        kinds=b_cpl.kinds.clone(),
        ramp=b_cpl.ramp.clone(),
        hold_k=b_cpl.hold_k.clone(),
        k_first=b_cpl.k_first.clone(),
        settled_k=b_cpl.settled_k.clone(),
        tgt_ramp=b_cpl.tgt_ramp.clone() if b_cpl.tgt_ramp is not None else None,
        s0=b_cpl.s0,
        dmax=b_cpl.dmax,
        seed=b_cpl.seed,
        faults=b_cpl.faults,
        cap=cap_new,
        row_perm=None,
        mv_perm=None,
        blind=b_cpl.blind,
        family_id=b_cpl.family_id.clone() if b_cpl.family_id is not None else None,
        meta=dict(b_cpl.meta),
    )


def _stitch_linear_sub_batches(
    sub_batches: Sequence[ProcessBatch],
    *,
    seed: int,
    quiet: bool,
    total_h: int,
    permute_slots: bool = True,
    zone_loop_indices: Sequence[int] = (),
    row_names: Optional[Sequence[str]] = None,
    mv_names: Optional[Sequence[str]] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> ProcessBatch:
    """Block-diagonally stitch `L` canonical linear `ProcessBatch`es into one unified `ProcessBatch`.

    Guarantees:
      - Exact zero off-block `K` across all `(CV, MV)`, `(CV, D)`, and `(CV, Q)` pairs on all segments.
      - `c['warp'] == 0` (`phi == 1.0` strictly), eliminating cross-loop scalar time-scale leakage.
      - `c['mech'] == 0`, `c['linear'] == 1` (`has_linear == 1.0`).
      - Staggered independent sub-block event timelines merged into `nseg_out <= NSEG` slots with exact
        carry-forward (`P1 == P0` and `T1 == T0` on non-transitioning blocks).
      - Optional conversion of selected `1x1` loops to true zone CVs (`zon=1, trk=0`).
      - Full per-unit random `(row_perm, mv_perm)` permutation when `permute_slots=True`.
    """
    if not sub_batches:
        raise ValueError("_stitch_linear_sub_batches requires at least one sub-batch")
    b0 = sub_batches[0]
    B = int(b0.n)
    dt = b0.dtype
    L = len(sub_batches)
    dmax = int(b0.dmax)

    c_offs: list[int] = []
    m_offs: list[int] = []
    d_offs: list[int] = []
    q_offs: list[int] = []
    C_tot = M_tot = D_tot = Q_tot = 0
    for sb in sub_batches:
        assert int(sb.n) == B, f"Mismatched sub-batch size {sb.n} != {B}"
        c_offs.append(C_tot)
        m_offs.append(M_tot)
        d_offs.append(D_tot)
        q_offs.append(Q_tot)
        C_tot += int(sb.ncv)
        M_tot += int(sb.nmv)
        D_tot += int(sb.nd)
        Q_tot += int(sb.nq)
    assert D_tot == Q_tot, f"Expected equal D and Q storage dims, got D={D_tot}, Q={Q_tot}"
    NDQ_tot = D_tot + Q_tot
    NU_tot = M_tot + NDQ_tot

    # 1. Merge asynchronous sub-block event timelines into `nseg_out <= NSEG` slots
    nseg_out = 1 if quiet else min(NSEG, max(4, int(total_h) // 48 + 2))
    seg_k_out = torch.full((B, nseg_out), BIG, dtype=torch.long)
    seg_k_out[:, 0] = 0
    kinds_out = torch.full((B, nseg_out), -1, dtype=torch.long)
    ramp_out = torch.zeros((B, nseg_out), dtype=dt)
    tgt_ramp_out = torch.zeros((B, nseg_out), dtype=torch.long)
    hold_k_out = torch.full((B, nseg_out), BIG, dtype=torch.long)
    hold_k_out[:, 0] = 0
    settled_k_out = torch.full((B, nseg_out), BIG, dtype=torch.long)
    settled_k_out[:, 0] = 0
    slot_sub_seg = torch.zeros((B, nseg_out, L), dtype=torch.long)

    max_ev_tick = max(HORIZON, int(total_h) + 64)
    if nseg_out > 1:
        s_max = nseg_out - 1
        sb_seg_k = [sb.seg_k.cpu() for sb in sub_batches]
        sb_kinds = [sb.kinds.cpu() for sb in sub_batches]
        sb_ramp = [sb.ramp.cpu() for sb in sub_batches]
        sb_tramp = [sb.tgt_ramp.cpu() if sb.tgt_ramp is not None else torch.zeros_like(sb.seg_k.cpu()) for sb in sub_batches]
        sb_hold = [sb.hold_k.cpu() for sb in sub_batches]
        sb_set = [sb.settled_k.cpu() for sb in sub_batches]
        for u in range(B):
            events: list[tuple[int, int, int]] = []
            for l_i, sb in enumerate(sub_batches):
                for e_i in range(1, int(sb.nseg)):
                    kv = int(sb_seg_k[l_i][u, e_i].item())
                    if 0 < kv < max_ev_tick:
                        events.append((kv, l_i, e_i))
            if not events:
                continue
            events.sort(key=lambda x: (x[0], x[1], x[2]))
            # Group exact tick ties
            tick_groups: list[tuple[int, list[tuple[int, int, int]]]] = []
            for ev in events:
                if tick_groups and tick_groups[-1][0] == ev[0]:
                    tick_groups[-1][1].append(ev)
                else:
                    tick_groups.append((ev[0], [ev]))
            # Coalesce evenly into <= s_max contiguous time buckets if needed
            if len(tick_groups) <= s_max:
                buckets = tick_groups
            else:
                buckets = []
                g_cnt = len(tick_groups)
                for b_i in range(s_max):
                    lo_g = (b_i * g_cnt) // s_max
                    hi_g = ((b_i + 1) * g_cnt) // s_max
                    merged_evs = [ev for _t, evs in tick_groups[lo_g:hi_g] for ev in evs]
                    t_rep = tick_groups[lo_g][0]
                    buckets.append((t_rep, merged_evs))
            # Enforce strictly increasing slot ticks
            slot_ticks: list[int] = []
            prev_t = 0
            for t_raw, _evs in buckets:
                t_eff = max(prev_t + 1, int(t_raw))
                slot_ticks.append(t_eff)
                prev_t = t_eff
            cur_e = [0] * L
            n_b = len(buckets)
            for s_i in range(n_b):
                s_slot = s_i + 1
                t_s = slot_ticks[s_i]
                _t_raw, evs = buckets[s_i]
                seg_k_out[u, s_slot] = t_s
                max_r = 0.0
                max_tr = 0
                max_hd = 0
                max_sd = 0
                first_kind = -1
                for _kv, l_i, e_i in evs:
                    if e_i > cur_e[l_i]:
                        cur_e[l_i] = e_i
                    k_orig = int(sb_seg_k[l_i][u, e_i].item())
                    r_v = float(sb_ramp[l_i][u, e_i].item())
                    tr_v = int(sb_tramp[l_i][u, e_i].item())
                    hd_v = max(0, int(sb_hold[l_i][u, e_i].item()) - k_orig)
                    sd_v = max(0, int(sb_set[l_i][u, e_i].item()) - k_orig)
                    if first_kind < 0:
                        first_kind = int(sb_kinds[l_i][u, e_i].item())
                    if r_v > max_r:
                        max_r = r_v
                    if tr_v > max_tr:
                        max_tr = tr_v
                    if hd_v > max_hd:
                        max_hd = hd_v
                    if sd_v > max_sd:
                        max_sd = sd_v
                if s_i + 1 < n_b:
                    max_span = max(0, slot_ticks[s_i + 1] - t_s - 1)
                    max_r = min(max_r, float(max_span))
                    max_tr = min(max_tr, max_span)
                kinds_out[u, s_slot] = first_kind
                ramp_out[u, s_slot] = max_r
                tgt_ramp_out[u, s_slot] = max_tr
                hold_k_out[u, s_slot] = t_s + max_hd
                settled_k_out[u, s_slot] = t_s + max_sd
                for l_i in range(L):
                    slot_sub_seg[u, s_slot, l_i] = cur_e[l_i]
            for s_slot in range(n_b + 1, nseg_out):
                for l_i in range(L):
                    slot_sub_seg[u, s_slot, l_i] = cur_e[l_i]

    k_first_out = (
        seg_k_out[:, 1].clamp(0, max(HORIZON, int(total_h)))
        if nseg_out > 1
        else torch.zeros((B,), dtype=torch.long)
    )

    # 2. Unpack sub-block P and T across segments and assemble exact block-diagonal P_out & T_out
    sb_P_views = [[view_fields(sb.P[:, e], sb.lay) for e in range(int(sb.nseg))] for sb in sub_batches]
    sb_T_views = [[view_fields(sb.T[:, e], sb.tlay) for e in range(int(sb.nseg))] for sb in sub_batches]
    sb_P_stacked = [
        {q: torch.stack([sb_P_views[l_i][e][q] for e in range(int(sub_batches[l_i].nseg))], dim=1) for q in PR.SEG_FIELDS}
        for l_i in range(L)
    ]
    sb_T_stacked = [
        {q: torch.stack([sb_T_views[l_i][e][q] for e in range(int(sub_batches[l_i].nseg))], dim=1) for q in PR.TASK_FIELDS}
        for l_i in range(L)
    ]

    def _gather_sub(tensor_b_s: torch.Tensor, idx_b_s: torch.Tensor) -> torch.Tensor:
        # tensor_b_s: (B, nseg_sub, *rest), idx_b_s: (B, nseg_out) -> (B, nseg_out, *rest)
        extra_dims = tensor_b_s.ndim - 2
        idx_exp = idx_b_s.view(B, nseg_out, *([1] * extra_dims)).expand(B, nseg_out, *tensor_b_s.shape[2:])
        return torch.gather(tensor_b_s, 1, idx_exp)

    # Allocate stitched segment dicts `(B, nseg_out, ...)` with exact off-block zeros for K and safe poles
    P_out_d: dict[str, torch.Tensor] = {
        "K": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "p1r": torch.full((B, nseg_out, C_tot, NU_tot), -0.1, dtype=dt),
        "p1i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "p2r": torch.full((B, nseg_out, C_tot, NU_tot), -0.2, dtype=dt),
        "p2i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c0r": torch.ones((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c0i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c1r": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "c1i": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "dead": torch.zeros((B, nseg_out, C_tot, NU_tot), dtype=dt),
        "gam": torch.zeros((B, nseg_out, M_tot), dtype=dt),
        "fs": torch.zeros((B, nseg_out, M_tot), dtype=dt),
        "fd": torch.zeros((B, nseg_out, M_tot), dtype=dt),
        "tlag": torch.ones((B, nseg_out, C_tot), dtype=dt),
        "wa": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "wb": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "wc": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "bias": torch.zeros((B, nseg_out, C_tot), dtype=dt),
        "dlev": torch.zeros((B, nseg_out, NDQ_tot), dtype=dt),
    }
    T_out_d: dict[str, torch.Tensor] = {}
    for q in PR.TASK_FIELDS:
        dim_sz = M_tot if q in ("ulo", "uhi") else C_tot
        T_out_d[q] = torch.zeros((B, nseg_out, dim_sz), dtype=dt)

    _PAIR_SEG_KEYS = ("K", "p1r", "p1i", "p2r", "p2i", "c0r", "c0i", "c1r", "c1i", "dead")
    _MV_SEG_KEYS = ("gam", "fs", "fd")
    _CV_SEG_KEYS = ("tlag", "wa", "wb", "wc", "bias")

    for l_i, sb in enumerate(sub_batches):
        c0, c1 = c_offs[l_i], c_offs[l_i] + int(sb.ncv)
        m0, m1 = m_offs[l_i], m_offs[l_i] + int(sb.nmv)
        d0, d1 = d_offs[l_i], d_offs[l_i] + int(sb.nd)
        q0, q1 = q_offs[l_i], q_offs[l_i] + int(sb.nq)
        idx_l = slot_sub_seg[:, :, l_i]
        m_sb, d_sb, q_sb = int(sb.nmv), int(sb.nd), int(sb.nq)

        for key in _PAIR_SEG_KEYS:
            val_l = _gather_sub(sb_P_stacked[l_i][key], idx_l)  # (B, nseg_out, c_l, nu_l)
            P_out_d[key][:, :, c0:c1, m0:m1] = val_l[:, :, :, :m_sb]
            if d_sb > 0:
                P_out_d[key][:, :, c0:c1, M_tot + d0 : M_tot + d1] = val_l[:, :, :, m_sb : m_sb + d_sb]
            if q_sb > 0:
                P_out_d[key][:, :, c0:c1, M_tot + D_tot + q0 : M_tot + D_tot + q1] = val_l[
                    :, :, :, m_sb + d_sb : m_sb + d_sb + q_sb
                ]
        for key in _MV_SEG_KEYS:
            P_out_d[key][:, :, m0:m1] = _gather_sub(sb_P_stacked[l_i][key], idx_l)
        for key in _CV_SEG_KEYS:
            P_out_d[key][:, :, c0:c1] = _gather_sub(sb_P_stacked[l_i][key], idx_l)
        if d_sb > 0 or q_sb > 0:
            dlev_l = _gather_sub(sb_P_stacked[l_i]["dlev"], idx_l)
            if d_sb > 0:
                P_out_d["dlev"][:, :, d0:d1] = dlev_l[:, :, :d_sb]
            if q_sb > 0:
                P_out_d["dlev"][:, :, D_tot + q0 : D_tot + q1] = dlev_l[:, :, d_sb : d_sb + q_sb]

        for key in PR.TASK_FIELDS:
            tv_l = _gather_sub(sb_T_stacked[l_i][key], idx_l)
            if key in ("ulo", "uhi"):
                T_out_d[key][:, :, m0:m1] = tv_l
            else:
                T_out_d[key][:, :, c0:c1] = tv_l

    # Recompute exact blo/bhi across merged timeline
    T_out_d["blo"][:, 0] = T_out_d["alo"][:, 0]
    T_out_d["bhi"][:, 0] = T_out_d["ahi"][:, 0]
    for s_i in range(1, nseg_out):
        T_out_d["blo"][:, s_i] = torch.minimum(T_out_d["alo"][:, s_i], T_out_d["alo"][:, s_i - 1])
        T_out_d["bhi"][:, s_i] = torch.maximum(T_out_d["ahi"][:, s_i], T_out_d["ahi"][:, s_i - 1])

    # 3. Assemble static `c` dict (exact block-diagonal link, warp=0 -> phi==1, mech=0 -> has_linear==1)
    _CV_C_KEYS_FLOAT = (
        "trk", "zon", "dvr", "prc", "rst", "spr", "stock", "iz", "integ", "tint", "lam",
        "vc", "nlag", "bias", "bandf", "sband", "rowm", "mrow", "as", "nw", "cn_a", "cn_s",
        "quant", "an_T", "an_ph", "spike", "bad", "od_a", "od_l", "od_s",
    )
    _MV_C_KEYS_FLOAT = ("mvm", "aa", "slew", "c_seat", "psign")
    _DIST_C_KEYS = ("dact", "ou_a", "ou_s", "pulse_amp", "pulse_duty", "pulse_ph", "pulse_sharp", "pulse_w")
    _PER_C_KEYS = ("per_amp", "per_ph", "per_w")

    c_out: dict[str, torch.Tensor] = {}
    for key in _CV_C_KEYS_FLOAT:
        c_out[key] = torch.cat([sb.c[key] for sb in sub_batches], dim=1)
    c_out["curve_kind"] = torch.cat([sb.c["curve_kind"].long() for sb in sub_batches], dim=1)
    dvsel_parts = [sb.c["dvsel"].long() + d_offs[l_i] for l_i, sb in enumerate(sub_batches)]
    c_out["dvsel"] = torch.cat(dvsel_parts, dim=1)
    if any("trip_lo" in sb.c for sb in sub_batches):
        c_out["trip_lo"] = torch.cat(
            [
                sb.c["trip_lo"] if "trip_lo" in sb.c else torch.full((B, int(sb.ncv)), float("-inf"), dtype=dt)
                for sb in sub_batches
            ],
            dim=1,
        )
        c_out["trip_hi"] = torch.cat(
            [
                sb.c["trip_hi"] if "trip_hi" in sb.c else torch.full((B, int(sb.ncv)), float("inf"), dtype=dt)
                for sb in sub_batches
            ],
            dim=1,
        )

    for key in _MV_C_KEYS_FLOAT:
        c_out[key] = torch.cat([sb.c[key] for sb in sub_batches], dim=1)
    if any("mvf" in sb.c for sb in sub_batches):
        c_out["mvf"] = torch.cat([sb.c.get("mvf", sb.c["mvm"]) for sb in sub_batches], dim=1)

    link_out = torch.zeros((B, C_tot, M_tot), dtype=dt)
    for l_i, sb in enumerate(sub_batches):
        c0, c1 = c_offs[l_i], c_offs[l_i] + int(sb.ncv)
        m0, m1 = m_offs[l_i], m_offs[l_i] + int(sb.nmv)
        link_out[:, c0:c1, m0:m1] = sb.c["link"]
    c_out["link"] = link_out

    for key in _DIST_C_KEYS:
        d_parts = [sb.c[key][:, : int(sb.nd)] for sb in sub_batches if int(sb.nd) > 0]
        q_parts = [sb.c[key][:, int(sb.nd) : int(sb.nd) + int(sb.nq)] for sb in sub_batches if int(sb.nq) > 0]
        if d_parts or q_parts:
            c_out[key] = torch.cat(d_parts + q_parts, dim=1)
        else:
            c_out[key] = torch.zeros((B, 0), dtype=dt)

    h_per = next((int(sb.c["per_amp"].shape[-1]) for sb in sub_batches if "per_amp" in sb.c), 3)
    for key in _PER_C_KEYS:
        d_parts = [sb.c[key][:, : int(sb.nd)] for sb in sub_batches if int(sb.nd) > 0]
        q_parts = [sb.c[key][:, int(sb.nd) : int(sb.nd) + int(sb.nq)] for sb in sub_batches if int(sb.nq) > 0]
        if d_parts or q_parts:
            c_out[key] = torch.cat(d_parts + q_parts, dim=1)
        else:
            c_out[key] = torch.zeros((B, 0, h_per), dtype=dt)

    c_out["uact"] = torch.cat((c_out["mvm"], c_out["dact"]), dim=1)
    c_out["dt"] = b0.c["dt"].clone()
    c_out["warp"] = torch.zeros((B,), dtype=dt)  # Exact phi == 1.0 (zero cross-loop throughput warp leakage)
    c_out["jload"] = torch.zeros((B,), dtype=torch.long)
    c_out["uref"] = torch.full((B,), 0.5, dtype=dt)
    c_out["kap"] = torch.zeros((B,), dtype=dt)
    c_out["nm"] = c_out["mvm"].sum(dim=1)
    c_out["T"] = torch.stack([sb.c["T"] for sb in sub_batches], dim=1).amax(dim=1)
    c_out["rth"] = b0.c["rth"].clone()
    c_out["store"] = torch.zeros((B,), dtype=dt)
    c_out["arch"] = torch.zeros((B,), dtype=dt)
    c_out["linear"] = torch.ones((B,), dtype=dt)
    c_out["mech"] = torch.zeros((B,), dtype=dt)

    # 4. Assemble `start`
    start_out: dict[str, torch.Tensor] = {
        "un": torch.cat([sb.start["un"] for sb in sub_batches], dim=1),
        "u": torch.cat([sb.start["u"] for sb in sub_batches], dim=1),
        "ue": torch.cat([sb.start["ue"] for sb in sub_batches], dim=1),
        "v": torch.cat([sb.start["v"] for sb in sub_batches], dim=1),
        "tgt": T_out_d["tgt"][:, 0].clone(),
        "mx": torch.zeros((B, 1), dtype=dt),
    }

    # 5. Optionally convert selected 1x1 loops to true zone CVs (`zon=1, trk=0`)
    if zone_loop_indices:
        rng_z = random.Random(int(_mix_hash(seed, C_tot, "stitch_zone_cv_v1")) & 0x7FFFFFFF)
        for z_i in zone_loop_indices:
            zi = int(z_i)
            if not (0 <= zi < C_tot):
                continue
            c_out["trk"][:, zi] = 0.0
            c_out["zon"][:, zi] = 1.0
            c_out["prc"][:, zi] = 1.0
            mult = torch.tensor([rng_z.uniform(1.8, 3.2) for _ in range(B)], dtype=dt)
            half_w = (c_out["bandf"][:, zi] * mult).clamp(0.05, 0.16)
            for s_i in range(nseg_out):
                c_mid = T_out_d["tgt"][:, s_i, zi].clone()
                lo_z = c_mid - half_w
                hi_z = c_mid + half_w
                T_out_d["lo"][:, s_i, zi] = lo_z
                T_out_d["hi"][:, s_i, zi] = hi_z
                T_out_d["plo"][:, s_i, zi] = lo_z
                T_out_d["phi"][:, s_i, zi] = hi_z
                T_out_d["scale"][:, s_i, zi] = half_w.clamp_min(1e-6)
                T_out_d["tgt"][:, s_i, zi] = c_mid
                T_out_d["rtgt"][:, s_i, zi] = c_mid
                T_out_d["alo"][:, s_i, zi] = 0.0
                T_out_d["ahi"][:, s_i, zi] = 0.0
                T_out_d["blo"][:, s_i, zi] = 0.0
                T_out_d["bhi"][:, s_i, zi] = 0.0
            start_out["tgt"][:, zi] = T_out_d["tgt"][:, 0, zi]

    # 6. Flatten P_out & T_out using canonical PR layouts
    lay_out, _ = pack_layout({q: P_out_d[q][:, 0] for q in PR.SEG_FIELDS}, PR.SEG_FIELDS)
    P_flat_out = torch.stack(
        [flatten_fields({q: P_out_d[q][:, s_i] for q in PR.SEG_FIELDS}, PR.SEG_FIELDS) for s_i in range(nseg_out)],
        dim=1,
    )
    tlay_out, _ = pack_layout({q: T_out_d[q][:, 0] for q in PR.TASK_FIELDS}, PR.TASK_FIELDS)
    T_flat_out = torch.stack(
        [flatten_fields({q: T_out_d[q][:, s_i] for q in PR.TASK_FIELDS}, PR.TASK_FIELDS) for s_i in range(nseg_out)],
        dim=1,
    )

    # 7. Embed FaultSpec & CapSpec strictly within their originating block slices
    fault_parts: list[FaultSpec] = []
    for l_i, sb in enumerate(sub_batches):
        if sb.faults is None or sb.faults.n_slots <= 0:
            continue
        f_l = sb.faults
        ns_f = int(f_l.n_slots)
        rm_emb = torch.zeros((B, ns_f, C_tot), dtype=torch.bool)
        mm_emb = torch.zeros((B, ns_f, M_tot), dtype=torch.bool)
        rm_emb[:, :, c_offs[l_i] : c_offs[l_i] + int(sb.ncv)] = f_l.row_mask.bool()
        mm_emb[:, :, m_offs[l_i] : m_offs[l_i] + int(sb.nmv)] = f_l.mv_mask.bool()
        fault_parts.append(
            FaultSpec(
                active=f_l.active.clone(),
                kind=f_l.kind.clone(),
                row_mask=rm_emb,
                mv_mask=mm_emb,
                k0=f_l.k0.clone(),
                dur=f_l.dur.clone(),
                param=f_l.param.clone(),
                flagged=f_l.flagged.clone(),
            )
        )
    faults_out = FaultSpec.combine(fault_parts) if fault_parts else None

    cap_out: Optional[CapSpec] = None
    if any(sb.cap is not None for sb in sub_batches):
        cap_act = torch.zeros((B, M_tot), dtype=torch.bool)
        cap_k0 = torch.zeros((B, M_tot), dtype=torch.long)
        cap_dur = torch.ones((B, M_tot), dtype=torch.long)
        cap_lo = torch.zeros((B, M_tot), dtype=dt)
        cap_hi = torch.ones((B, M_tot), dtype=dt)
        exp_obs = torch.zeros((B,), dtype=torch.bool)
        nar_lim = torch.zeros((B,), dtype=torch.bool)
        for l_i, sb in enumerate(sub_batches):
            if sb.cap is None:
                continue
            m0, m1 = m_offs[l_i], m_offs[l_i] + int(sb.nmv)
            cap_act[:, m0:m1] = sb.cap.active
            cap_k0[:, m0:m1] = sb.cap.k0
            cap_dur[:, m0:m1] = sb.cap.dur
            cap_lo[:, m0:m1] = sb.cap.cap_lo
            cap_hi[:, m0:m1] = sb.cap.cap_hi
            exp_obs = exp_obs | sb.cap.expose_obs
            nar_lim = nar_lim | sb.cap.narrow_lim
        if bool(cap_act.any()):
            cap_out = CapSpec(
                active=cap_act,
                k0=cap_k0,
                dur=cap_dur,
                cap_lo=cap_lo,
                cap_hi=cap_hi,
                expose_obs=exp_obs,
                narrow_lim=nar_lim,
            )

    # 8. Per-unit family_id for pathology-aware oracle relinearization & damping
    fid_nl = int(PR.FAMILY_IDS["strong_nonlinear"])
    fid_rhp = int(PR.FAMILY_IDS["long_delay_rhp"])
    fid_ccc = int(PR.FAMILY_IDS["constraint_conflict_cascade"])
    fid_std = int(PR.FAMILY_IDS["standard_v2"])
    sub_fids = torch.stack(
        [
            sb.family_id.long().cpu() if sb.family_id is not None else torch.full((B,), fid_std, dtype=torch.long)
            for sb in sub_batches
        ],
        dim=1,
    )
    fid_out = torch.full((B,), fid_std, dtype=torch.long)
    fid_out = torch.where((sub_fids == fid_ccc).any(dim=1), torch.full_like(fid_out, fid_ccc), fid_out)
    fid_out = torch.where((sub_fids == fid_rhp).any(dim=1), torch.full_like(fid_out, fid_rhp), fid_out)
    fid_out = torch.where((sub_fids == fid_nl).any(dim=1), torch.full_like(fid_out, fid_nl), fid_out)

    # 9. Full per-unit random slot permutation so index locality can never be memorized
    row_perm: Optional[torch.Tensor] = None
    mv_perm: Optional[torch.Tensor] = None
    if permute_slots:
        gen_p = torch.Generator(device="cpu").manual_seed(
            int(_mix_hash(seed, C_tot, M_tot, "stitch_perm_v1")) & 0x7FFFFFFF
        )
        row_perm = torch.argsort(torch.rand((B, C_tot), generator=gen_p), dim=-1)
        mv_perm = torch.argsort(torch.rand((B, M_tot), generator=gen_p), dim=-1)

    meta_out: dict[str, Any] = {
        "family": "hflash_stitch",
        "logical_dims": [C_tot, M_tot, 0, Q_tot],
        "storage_dims": [C_tot, M_tot, D_tot, Q_tot],
        "continuable": False,
    }
    if extra_meta:
        meta_out.update(dict(extra_meta))

    return ProcessBatch(
        n=B,
        dims=(C_tot, M_tot, D_tot, Q_tot),
        P=P_flat_out,
        lay=lay_out,
        T=T_flat_out,
        tlay=tlay_out,
        c=c_out,
        start=start_out,
        seg_k=seg_k_out,
        kinds=kinds_out,
        ramp=ramp_out,
        hold_k=hold_k_out,
        k_first=k_first_out,
        settled_k=settled_k_out,
        tgt_ramp=tgt_ramp_out,
        s0=0,
        dmax=dmax,
        seed=int(seed) + 90_001,
        faults=faults_out,
        cap=cap_out,
        row_perm=row_perm,
        mv_perm=mv_perm,
        blind=False,
        row_names=row_names,
        mv_names=mv_names,
        family_id=fid_out,
        meta=meta_out,
    )


def _apply_stitch_unpaired_loop_mask(
    batch: ProcessBatch,
    unpaired_cv_mv_pairs: Sequence[tuple[int, int]],
) -> ProcessBatch:
    """Zero public `pairing` & `gain_sign` on selected loops while keeping companion loops paired."""
    if not unpaired_cv_mv_pairs:
        return batch
    c_mod = dict(batch.c)
    link_m = c_mod["link"].clone()
    psign_m = c_mod["psign"].clone()
    wspec = batch.wiring_spec.clone() if batch.wiring_spec is not None else None
    for cv_i, mv_i in unpaired_cv_mv_pairs:
        if 0 <= cv_i < batch.ncv:
            link_m[:, cv_i, :] = 0.0
        if 0 <= mv_i < batch.nmv:
            link_m[:, :, mv_i] = 0.0
            psign_m[:, mv_i] = 0.0
            if wspec is not None:
                wspec.write_point_prior_known[:, mv_i] = False
                wspec.certified_gain_sign[:, mv_i] = 0.0
    c_mod["link"] = link_m
    c_mod["psign"] = psign_m
    out = copy.copy(batch)
    out.c = c_mod
    out.wiring_spec = wspec
    out.meta = dict(batch.meta)
    return out


def build_stitch_batch_for_search_ticket(
    ticket: SearchTicket,
    *,
    steps: int,
    device: Union[str, torch.device] = "cpu",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build one canonical `hflash_stitch` (`independent_stitch` | `shared_resource_stitch`) batch."""
    stitch_mode, n_loops, c_sub, m_sub = _parse_stitch_ticket_spec(ticket)
    B = max(1, int(ticket.batch_size))
    handover_tick = int(ticket.prehistory_steps)
    control_horizon = int(steps)
    total_h = handover_tick + control_horizon
    nseg_sub = 1 if ticket.quiet else 3
    ep_horizon = None if ticket.quiet else max(HORIZON, total_h + 32)
    env_seed = int(ticket.env_seed)

    rng_s = random.Random(int(_mix_hash(env_seed, n_loops, stitch_mode, "stitch_build_v1")) & 0x7FFFFFFF)
    sub_batches: list[ProcessBatch] = []

    if stitch_mode == "independent_stitch":
        pool = PR.build(
            B * n_loops,
            seed=int(_mix_hash(env_seed, "stitch_indep_pool_v1") & 0x3FFFFFFF),
            dims=(1, 1, 0, 1),
            mixture=_SEARCH_STITCH_LOOP_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(ticket.quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=("legacy" if ticket.quiet else "five_regime"),
        )
        for l_i in range(n_loops):
            sub_batches.append(pool.select_units(range(l_i * B, (l_i + 1) * B)))
        row_names = tuple(f"loop{i}_cv" for i in range(n_loops))
        mv_names = tuple(f"loop{i}_mv" for i in range(n_loops))
        # On ~50% of independent_stitch batches, convert 1-2 loops into true zone CVs
        zone_loops: list[int] = []
        if rng_s.random() < 0.50:
            k_z = 1 if n_loops <= 4 else rng_s.randint(1, 2)
            zone_loops = sorted(rng_s.sample(range(n_loops), k=min(k_z, n_loops - 1)))
        # Mixed-prior unpaired loops (1-2 loops pairing=0 while companion loops remain paired;
        # avoid double-dropping small N=4 batches when prior_mode=='mixed' already drops 50% of edges)
        unpaired_pairs: list[tuple[int, int]] = []
        if ticket.prior_mode in ("full", "primary_only") and rng_s.random() < 0.45:
            k_unp = 1 if n_loops <= 4 else rng_s.randint(1, 2)
            unp_idxs = sorted(rng_s.sample(range(n_loops), k=min(k_unp, max(1, n_loops - 2))))
            unpaired_pairs = [(i, i) for i in unp_idxs]
        elif ticket.prior_mode == "mixed" and n_loops >= 8:
            k_unp = rng_s.randint(1, 2)
            unp_idxs = sorted(rng_s.sample(range(n_loops), k=min(k_unp, max(1, n_loops - 2))))
            unpaired_pairs = [(i, i) for i in unp_idxs]
        coupled_dims = (0, 0)
        cpl_fam_name = "none"
    else:
        n_indep = max(1, n_loops - c_sub)
        cpl_fam_name = str(
            _SEARCH_STITCH_COUPLED_FAMILIES[
                int(_mix_hash(env_seed, c_sub, m_sub, "stitch_cpl_fam_v1") % len(_SEARCH_STITCH_COUPLED_FAMILIES))
            ]
        )
        b_cpl_raw = PR.build(
            B,
            seed=int(_mix_hash(env_seed, "stitch_cpl_block_v1") & 0x3FFFFFFF),
            dims=(c_sub, m_sub, 0, 1),
            family=cpl_fam_name,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(ticket.quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=("legacy" if ticket.quiet else "five_regime"),
        )
        b_cpl = _enforce_shared_resource_coupling(
            b_cpl_raw,
            seed=env_seed,
            quiet=bool(ticket.quiet),
            handover_tick=handover_tick,
            control_horizon=control_horizon,
        )
        sub_batches.append(b_cpl)
        pool_indep = PR.build(
            B * n_indep,
            seed=int(_mix_hash(env_seed, "stitch_shared_indep_pool_v1") & 0x3FFFFFFF),
            dims=(1, 1, 0, 1),
            mixture=_SEARCH_STITCH_LOOP_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(ticket.quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=("legacy" if ticket.quiet else "five_regime"),
        )
        for l_i in range(n_indep):
            sub_batches.append(pool_indep.select_units(range(l_i * B, (l_i + 1) * B)))
        row_names = tuple(f"shared_cv{i}" for i in range(c_sub)) + tuple(f"indep{i}_cv" for i in range(n_indep))
        mv_names = tuple(f"shared_mv{j}" for j in range(m_sub)) + tuple(f"indep{i}_mv" for i in range(n_indep))
        zone_loops = []
        if n_indep >= 2 and rng_s.random() < 0.35:
            k_z = 1 if n_indep <= 3 else rng_s.randint(1, 2)
            zone_loops = sorted(c_sub + idx for idx in rng_s.sample(range(n_indep), k=min(k_z, n_indep - 1)))
        unpaired_pairs = []
        if ticket.prior_mode in ("full", "primary_only") and n_indep >= 2 and rng_s.random() < 0.35:
            k_unp = 1 if n_indep <= 3 else rng_s.randint(1, 2)
            sel = sorted(rng_s.sample(range(n_indep), k=min(k_unp, n_indep - 1)))
            unpaired_pairs = [(c_sub + idx, m_sub + idx) for idx in sel]
        elif ticket.prior_mode == "mixed" and n_indep >= 4:
            k_unp = rng_s.randint(1, 2)
            sel = sorted(rng_s.sample(range(n_indep), k=min(k_unp, n_indep - 1)))
            unpaired_pairs = [(c_sub + idx, m_sub + idx) for idx in sel]
        coupled_dims = (int(c_sub), int(m_sub))

    extra_meta: dict[str, Any] = {
        "stitch_mode": stitch_mode,
        "stitch_n_loops": int(n_loops),
        "stitch_coupled_dims": coupled_dims,
        "stitch_coupled_family": cpl_fam_name,
        "stitch_zone_loops": tuple(int(i) for i in zone_loops),
        "stitch_unpaired_loops": tuple((int(ci), int(mi)) for ci, mi in unpaired_pairs),
    }
    batch = _stitch_linear_sub_batches(
        sub_batches,
        seed=env_seed,
        quiet=bool(ticket.quiet),
        total_h=total_h,
        permute_slots=True,
        zone_loop_indices=zone_loops,
        row_names=row_names,
        mv_names=mv_names,
        extra_meta=extra_meta,
    )

    role_counts: dict[str, int] = {}
    work_order_id: Optional[str] = None
    if ticket.use_work_order:
        m5_stub = M5Ticket(
            step_idx=ticket.iter_idx,
            domain="hflash_linear",
            domain_draw_idx=ticket.domain_draw_idx,
            family=ticket.family,
            shape=ticket.shape,
            dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
            comp_z=None,
            comp_topology=ticket.comp_topology,
            prior_mode=ticket.prior_mode,
            prehistory_steps=ticket.prehistory_steps,
            prehistory_mode=ticket.prehistory_mode,
            quiet=ticket.quiet,
            use_work_order=True,
            batch_size=ticket.batch_size,
            env_seed=ticket.env_seed,
            wo_seed=ticket.wo_seed,
            action_seed=ticket.search_seed,
            outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
            wiring_mode_weights=ticket.wiring_mode_weights,
            outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
        )
        recipe = _build_work_order_recipe(m5_stub, steps=control_horizon)
        lin_builtin_reg = _sample_linear_builtin_regulators(batch, seed=ticket.wo_seed)
        wo: HflashWorkOrder = compile_work_order(
            batch,
            recipe,
            seed=int(ticket.wo_seed),
            builtin_regulators=lin_builtin_reg,
            calm_reset=bool(ticket.quiet),
        )
        batch = wo.batch
        state = wo.initial_state
        work_order_id = wo.work_order_id
        for u_roles in wo.unit_wiring_roles:
            for r_nm in u_roles:
                role_counts[r_nm] = role_counts.get(r_nm, 0) + 1
    else:
        state = hflash_reset(batch, calm=bool(ticket.quiet))

    # Apply mixed-prior unpaired masking AFTER work-order compilation so outer_pi_sp never cross-wires loops
    if unpaired_pairs:
        batch = _apply_stitch_unpaired_loop_mask(batch, unpaired_pairs)

    for k_drop in ("tail", "sub_tails", "mech_tail"):
        batch.meta.pop(k_drop, None)

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        batch = batch.pin_memory().to(target_dev)
        state = state.to(target_dev)

    wo_meta: dict[str, Any] = {
        "wired": bool(ticket.use_work_order),
        "roles": dict(role_counts),
        "wiring_role_counts": dict(role_counts),
        "handover_tick": handover_tick,
        "control_horizon": control_horizon,
        "event_phase_mode": stitch_mode,
        "stitch_mode": stitch_mode,
        "stitch_n_loops": int(n_loops),
        "stitch_coupled_dims": coupled_dims,
    }
    if work_order_id is not None:
        wo_meta["work_order_id"] = work_order_id
    return batch, state, wo_meta


def build_batch_for_search_ticket(
    ticket: SearchTicket,
    *,
    steps: int,
    device: Union[str, torch.device] = "cpu",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build one canonical Hflash `(ProcessBatch, SimState, wo_meta)` for `SearchTicket`."""
    if ticket.domain == "hflash_stitch":
        return build_stitch_batch_for_search_ticket(ticket, steps=int(steps), device=device)
    if ticket.domain != "hflash_mother":
        m5_ticket = M5Ticket(
            step_idx=ticket.iter_idx,
            domain=ticket.domain,  # type: ignore[arg-type]
            domain_draw_idx=ticket.domain_draw_idx,
            family=ticket.family,
            shape=ticket.shape,
            dims=ticket.dims,
            comp_z=ticket.comp_z,
            comp_topology=ticket.comp_topology,
            prior_mode=ticket.prior_mode,
            prehistory_steps=ticket.prehistory_steps,
            prehistory_mode=ticket.prehistory_mode,
            quiet=ticket.quiet,
            use_work_order=ticket.use_work_order,
            batch_size=ticket.batch_size,
            env_seed=ticket.env_seed,
            wo_seed=ticket.wo_seed,
            action_seed=ticket.search_seed,
            outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
            wiring_mode_weights=ticket.wiring_mode_weights,
            outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
        )
        return build_hflash_batch_for_ticket(m5_ticket, steps=int(steps), device=device)

    # Strictly train-only Mother-Graph batch (`TRAIN_MOTHER_TOPOLOGIES` ONLY!)
    assert _HAS_MOTHER_GRAPH and compile_mother_graph_batch is not None
    topo = str(ticket.mother_topology)
    if topo not in TRAIN_MOTHER_TOPOLOGIES:
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: mother topology {topo!r} not in TRAIN_MOTHER_TOPOLOGIES "
            f"{TRAIN_MOTHER_TOPOLOGIES}"
        )
    handover_tick = int(ticket.prehistory_steps)
    control_horizon = int(steps)
    total_h = handover_tick + control_horizon
    nseg = 1 if ticket.quiet else min(NSEG, max(4, total_h // 80 + 2))
    batch = compile_mother_graph_batch(
        topo,
        n=int(ticket.batch_size),
        seed=int(ticket.env_seed),
        device="cpu",
        dtype=torch.float32,
        nseg=nseg,
        dmax=DMAX,
        permute_slots=True,
        quiet=bool(ticket.quiet),
        fast_train=True,
    )
    role_counts: dict[str, int] = {}
    work_order_id: Optional[str] = None
    if ticket.use_work_order:
        m5_stub = M5Ticket(
            step_idx=ticket.iter_idx,
            domain="hflash_mech",
            domain_draw_idx=ticket.domain_draw_idx,
            family=ticket.family,
            shape=ticket.shape,
            dims=None,
            comp_z=None,
            comp_topology=topo,
            prior_mode=ticket.prior_mode,
            prehistory_steps=ticket.prehistory_steps,
            prehistory_mode=ticket.prehistory_mode,
            quiet=ticket.quiet,
            use_work_order=True,
            batch_size=ticket.batch_size,
            env_seed=ticket.env_seed,
            wo_seed=ticket.wo_seed,
            action_seed=ticket.search_seed,
            outer_pi_certified_dir_prob=float(ticket.outer_pi_certified_dir_prob),
            wiring_mode_weights=ticket.wiring_mode_weights,
            outer_pi_cross_pv_cascade_prob=float(ticket.outer_pi_cross_pv_cascade_prob),
        )
        recipe = _build_work_order_recipe(m5_stub, steps=control_horizon)
        wo: HflashWorkOrder = compile_work_order(
            batch,
            recipe,
            seed=int(ticket.wo_seed),
            calm_reset=bool(ticket.quiet),
        )
        batch = wo.batch
        state = wo.initial_state
        work_order_id = wo.work_order_id
        for u_roles in wo.unit_wiring_roles:
            for r in u_roles:
                role_counts[r] = role_counts.get(r, 0) + 1
    else:
        state = hflash_reset(batch, calm=bool(ticket.quiet))

    for k_drop in ("tail", "sub_tails", "mech_tail"):
        batch.meta.pop(k_drop, None)

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        batch = batch.pin_memory().to(target_dev)
        state = state.to(target_dev)

    wo_meta: dict[str, Any] = {
        "wired": bool(ticket.use_work_order),
        "roles": dict(role_counts),
        "handover_tick": handover_tick,
        "control_horizon": control_horizon,
        "event_phase_mode": "mother_graph",
    }
    if work_order_id is not None:
        wo_meta["work_order_id"] = work_order_id
    return batch, state, wo_meta


# ==============================================================================
# Zero-SHM Async Batch Prefetcher for Search Tickets
# ==============================================================================
def _search_prefetch_worker_init() -> None:
    torch.set_num_threads(1)


def _search_prefetch_build_bytes(ticket: SearchTicket, steps: int) -> bytes:
    batch, state, wo_meta = build_batch_for_search_ticket(ticket, steps=steps, device="cpu")
    buf = io.BytesIO()
    torch.save((batch, state, wo_meta), buf)
    return buf.getvalue()


class SearchBatchPrefetcher:
    """Zero-SHM async ProcessPool prefetcher for `SearchTicket` Hflash batches."""

    def __init__(self, *, workers: int, max_prefetch: int, steps: int) -> None:
        self.workers = max(0, int(workers))
        self.max_prefetch = max(1, int(max_prefetch))
        self.steps = int(steps)
        self._executor: Optional[ProcessPoolExecutor] = None
        self._pending: dict[int, tuple[SearchTicket, Future[bytes]]] = {}
        self._respawns: int = 0
        if self.workers > 0:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_search_prefetch_worker_init,
            )

    def submit(self, ticket: SearchTicket, *, steps: Optional[int] = None) -> None:
        if self._executor is None or ticket.iter_idx in self._pending:
            return
        if len(self._pending) >= self.max_prefetch:
            return
        eff_steps = self.steps if steps is None else int(steps)
        try:
            fut = self._executor.submit(_search_prefetch_build_bytes, ticket, eff_steps)
            self._pending[ticket.iter_idx] = (ticket, fut)
        except (BrokenProcessPool, OSError, RuntimeError):
            self._recover_pool()

    def _recover_pool(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self._pending.clear()
        self._respawns += 1
        if self._respawns <= 3 and self.workers > 0:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_search_prefetch_worker_init,
            )
        else:
            self._executor = None

    def get(
        self,
        ticket: SearchTicket,
        *,
        device: Union[str, torch.device],
        steps: Optional[int] = None,
    ) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
        eff_steps = self.steps if steps is None else int(steps)
        if ticket.iter_idx in self._pending:
            _t, fut = self._pending.pop(ticket.iter_idx)
            try:
                raw = fut.result()
                batch, state, wo_meta = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                dev = torch.device(device)
                if dev.type == "cuda":
                    batch = batch.pin_memory().to(dev)
                    state = state.to(dev)
                return batch, state, wo_meta
            except (BrokenProcessPool, OSError, EOFError, RuntimeError):
                self._recover_pool()
        return build_batch_for_search_ticket(ticket, steps=eff_steps, device=device)

    def close(self) -> None:
        self._pending.clear()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._executor = None


# ==============================================================================
# Signature-Safe Adapters for Locked Line A & Line B Interfaces
# ==============================================================================
def _build_search_config(cfg: SearchDistillConfig, *, use_bf16: bool = False) -> Any:
    _resolve_search_deps()
    assert SearchConfig is not None
    raw_fields: dict[str, Any] = {
        "n_candidates": int(cfg.n_candidates),
        "cem_rounds": int(cfg.cem_rounds),
        "macro_len": int(cfg.macro_len),
        "horizon_ticks": int(cfg.horizon_ticks),
        "n_belief_worlds": int(cfg.n_belief_worlds),
        "bootstrap_weight": 0.0,
        "persistent_shift": bool(cfg.persistent_shift),
        "shift_decay_rho": float(cfg.shift_decay_rho),
        "shift_len": int(cfg.shift_len),
        "orig_scale_floor": float(cfg.orig_scale_floor),
        "guard_mode": str(cfg.guard_mode),
        "use_bf16": bool(use_bf16),
        "use_belief_grad_proposal": bool(cfg.use_belief_grad_proposal),
        "diff_grad_horizon": int(cfg.diff_grad_horizon),
        "diff_n_grad_steps": int(cfg.diff_n_grad_steps),
        "diff_step_scales": tuple(float(x) for x in cfg.diff_step_scales),
        "diff_policy_continuation": bool(getattr(cfg, "diff_policy_continuation", False)),
        "adaptive_horizon": bool(getattr(cfg, "adaptive_horizon", False)),
        "max_adaptive_horizon": int(getattr(cfg, "max_adaptive_horizon", 144)),
        "max_adaptive_diff_horizon": int(getattr(cfg, "max_adaptive_diff_horizon", 136)),
        "diff_multi_knot": bool(getattr(cfg, "diff_multi_knot", False)),
        "diff_shared_path_steps": int(getattr(cfg, "diff_shared_path_steps", 3)),
        "dense_chunk_len": int(getattr(cfg, "dense_chunk_len", 1)),
        "prune_collapsed_worlds": bool(getattr(cfg, "prune_collapsed_worlds", False)),
        "lazy_hist_ring": bool(getattr(cfg, "lazy_hist_ring", False)),
        "fast_fp32_clip": bool(getattr(cfg, "fast_fp32_clip", False)),
        "reuse_offset0_state": bool(getattr(cfg, "reuse_offset0_state", False)),
        "search_tail_refresh_mult": int(getattr(cfg, "search_tail_refresh_mult", 1)),
        "full_horizon_hold": bool(getattr(cfg, "full_horizon_hold", False)),
        "calm_hold_zero_mixture": bool(getattr(cfg, "calm_hold_zero_mixture", False)),
        "diff_calm_guard": bool(getattr(cfg, "diff_calm_guard", False)),
        "compact_candidate_bank": bool(getattr(cfg, "compact_candidate_bank", False)),
        "urgency_coord": getattr(cfg, "urgency_coord", None),
        "adaptive_compute_alloc": bool(getattr(cfg, "adaptive_compute_alloc", False)),
        "persist_revise_distill": bool(getattr(cfg, "persist_revise_distill", False)),
        "persist_chunk_len": int(getattr(cfg, "persist_chunk_len", 6)),
        "persist_long_delay_chunk_len": int(getattr(cfg, "persist_long_delay_chunk_len", 10)),
        "persist_midpoint_check": bool(getattr(cfg, "persist_midpoint_check", True)),
        "revise_counterfactual_prob": float(getattr(cfg, "revise_counterfactual_prob", 1.0)),
        "wakeup_counterfactual_prob": float(getattr(cfg, "wakeup_counterfactual_prob", 0.0)),
        "revise_tail_len": int(getattr(cfg, "revise_tail_len", 3)),
        "handback_consistent_eval": bool(getattr(cfg, "handback_consistent_eval", False)),
    }
    try:
        accepted = {f.name for f in dc_fields(SearchConfig)}
    except TypeError:
        sig = inspect.signature(SearchConfig)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        accepted = set(raw_fields.keys()) if has_varkw else set(sig.parameters.keys())
    kw = {k: v for k, v in raw_fields.items() if k in accepted}
    return SearchConfig(**kw)


def _build_train_wrapper(m5_cfg: M5Config, cfg: SearchDistillConfig) -> tuple[Any, bool]:
    """Instantiate `M5SearchTrainWrapper` and return `(wrapper, safe_init_already_applied)`."""
    _resolve_search_deps()
    assert M5SearchTrainWrapper is not None
    sig = inspect.signature(M5SearchTrainWrapper.__init__)
    params = [p for nm, p in sig.parameters.items() if nm != "self"]
    extra_kw: dict[str, Any] = {}
    safe_init_applied = False
    if "ema_tau" in sig.parameters:
        extra_kw["ema_tau"] = float(cfg.ema_tau)
    if "safe_init_gain" in sig.parameters and float(cfg.safe_init_gain) > 0.0:
        extra_kw["safe_init_gain"] = float(cfg.safe_init_gain)
        safe_init_applied = True
    if params and params[0].name in ("policy", "actor"):
        policy = M5Policy(m5_cfg)
        return M5SearchTrainWrapper(policy, **extra_kw), safe_init_applied
    return M5SearchTrainWrapper(m5_cfg, **extra_kw), safe_init_applied


def _call_safe_action_init(policy: M5Policy, gain: float) -> Any:
    _resolve_search_deps()
    assert apply_safe_near_zero_action_init is not None
    sig = inspect.signature(apply_safe_near_zero_action_init)
    params = sig.parameters
    for kw_name in ("gain", "init_gain", "scale", "std"):
        if kw_name in params:
            return apply_safe_near_zero_action_init(policy, **{kw_name: float(gain)})
    return apply_safe_near_zero_action_init(policy, float(gain))


def _get_ema_policy(wrapper: Any) -> M5Policy:
    ema_p = getattr(wrapper, "ema_policy", None)
    if isinstance(ema_p, M5Policy):
        return ema_p
    ema_p2 = getattr(wrapper, "ema", None)
    if isinstance(ema_p2, M5Policy):
        return ema_p2
    return wrapper.policy


def _export_deploy_actor(
    path: Path,
    policy_or_wrapper: Any,
    *,
    step_idx: int,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> None:
    _resolve_search_deps()
    assert export_deploy_actor_checkpoint is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    sig = inspect.signature(export_deploy_actor_checkpoint)
    params = list(sig.parameters.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    kw: dict[str, Any] = {}
    meta_merged: dict[str, Any] = dict(extra_meta) if extra_meta is not None else {}
    step_passed = False
    for step_nm in ("step_idx", "step", "iter_idx", "checkpoint_step"):
        if step_nm in sig.parameters:
            kw[step_nm] = int(step_idx)
            step_passed = True
            break
    if not step_passed:
        meta_merged.setdefault("checkpoint_step", int(step_idx))

    if meta_merged:
        for meta_nm in ("meta", "extra_meta", "metadata"):
            if meta_nm in sig.parameters:
                kw[meta_nm] = meta_merged
                break
        else:
            if has_varkw:
                kw["meta"] = meta_merged

    p0_name = params[0].name.lower() if len(params) >= 1 else ""
    if p0_name in ("path", "out_path", "ckpt_path", "filepath", "file_path", "dest", "save_path"):
        res = export_deploy_actor_checkpoint(path, policy_or_wrapper, **kw)
    elif len(params) >= 2 and params[1].name.lower() in (
        "path",
        "out_path",
        "ckpt_path",
        "filepath",
        "file_path",
        "dest",
        "save_path",
    ):
        res = export_deploy_actor_checkpoint(policy_or_wrapper, path, **kw)
    elif "path" in sig.parameters:
        res = export_deploy_actor_checkpoint(policy_or_wrapper, path=path, **kw)
    elif "out_path" in sig.parameters:
        res = export_deploy_actor_checkpoint(policy_or_wrapper, out_path=path, **kw)
    else:
        res = export_deploy_actor_checkpoint(policy_or_wrapper, path, **kw)

    if (not path.is_file()) and isinstance(res, Mapping):
        save_torch_atomic(path, dict(res))


def _call_bootstrap_weight(wrapper: Any, recent_val_ce: float, max_weight: float) -> float:
    fn = getattr(wrapper, "bootstrap_weight", None)
    if fn is None or not callable(fn):
        return 0.0
    sig = inspect.signature(fn)
    if "max_weight" in sig.parameters:
        val = float(fn(float(recent_val_ce), max_weight=float(max_weight)))
    else:
        val = float(fn(float(recent_val_ce)))
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(float(max_weight), val))


def _call_update_ema(wrapper: Any, ema_tau: float) -> None:
    fn = getattr(wrapper, "update_ema", None)
    if fn is not None and callable(fn):
        sig = inspect.signature(fn)
        if "tau" in sig.parameters:
            fn(tau=float(ema_tau))
        elif "ema_tau" in sig.parameters:
            fn(ema_tau=float(ema_tau))
        else:
            fn(float(ema_tau))


# ==============================================================================
# Fork Anchor Selection & Coverage Ledger Helpers
# ==============================================================================
def select_fork_anchor_ticks(
    episode_steps: int,
    n_forks: int,
    *,
    seed: int,
    horizon_ticks: int = 48,
    align: int = 8,
    parity_jitter: bool = False,
) -> list[int]:
    """Select `n_forks` diverse anchor ticks across `[0, episode_steps)` covering handover/disturbance/late.

    Anchors `1 .. k-1` snap to clean multiples of `align` (default `8`, matching M.5 `patch=8` /
    `refresh=8` cadence) while still jittering across episodes, consolidating replay prefix lengths
    and increasing GPU distillation micro-batch size cleanly without sacrificing temporal diversity.
    Anchor `0` remains near handover (`[0, min(8, steps // 16)]`), stepping by `max(1, align // 2)`
    so both exact handover (`0`), mid-refresh (`4`), and first-patch (`8`) phases stay represented.
    When `parity_jitter=True` (for wired batches with `period_ticks=2`), adds deterministic `{0, +1}`
    parity jitter per anchor so both even (open) and odd (closed-gate) ticks are covered!
    """
    steps = max(1, int(episode_steps))
    k = max(1, min(int(n_forks), steps))
    if k == 1:
        rng = random.Random(int(seed) & 0x7FFFFFFF)
        if steps <= 4:
            if parity_jitter and steps >= 2:
                return [rng.randint(0, 1)]
            return [0]
        hi = max(1, min(steps - 1, max(1, steps - max(4, horizon_ticks // 2))))
        return [rng.randint(0, hi)]

    rng = random.Random(int(seed) & 0x7FFFFFFF)
    stride = max(1, int(align))
    # Anchor 0: near handover (0..min(8, steps//16)); later anchors span disturbance & mid-late phases.
    upper = max(k - 1, int(round(0.82 * float(steps - 1))))
    anchors: list[int] = []
    used: set[int] = set()
    for i in range(k):
        if i == 0:
            jit_hi = min(8, max(0, steps // 16))
            if jit_hi > 0:
                a0_step = max(1, stride // 2) if stride > 1 else 1
                a0_choices = list(range(0, jit_hi + 1, a0_step))
                cand = rng.choice(a0_choices)
            else:
                cand = 0
        else:
            frac = float(i) / float(k - 1)
            base = int(round(frac * float(upper)))
            span = max(stride, upper // max(4, 2 * k))
            jit_lo, jit_hi = -span // 2, span // 2
            raw = max(0, min(steps - 1, base + (rng.randint(jit_lo, jit_hi) if jit_hi > jit_lo else 0)))
            if stride > 1 and steps > stride:
                max_aligned = ((steps - 1) // stride) * stride
                snapped = int(round(float(raw) / float(stride))) * stride
                cand = max(stride, min(max_aligned, snapped))
                if cand in used:
                    found = False
                    for off in range(stride, steps, stride):
                        if cand + off <= max_aligned and (cand + off) not in used:
                            cand = cand + off
                            found = True
                            break
                        if cand - off >= stride and (cand - off) not in used:
                            cand = cand - off
                            found = True
                            break
                    if not found:
                        cand = raw
            else:
                cand = raw
        if parity_jitter and steps >= 2:
            if rng.randint(0, 1) == 1 and (cand + 1) < steps and (cand + 1) not in used:
                cand += 1
        while cand in used and cand + 1 < steps:
            cand += 1
        while cand in used and cand - 1 >= 0:
            cand -= 1
        used.add(cand)
        anchors.append(cand)
    anchors.sort()
    return anchors


def _init_search_coverage_ledger(cfg: SearchDistillConfig) -> dict[str, Any]:
    include_siso = bool(getattr(cfg, "include_siso", False))
    dom_counts: dict[str, int] = {
        "hflash_linear": 0,
        "hflash_mech": 0,
        "hflash_comp": 0,
        "hflash_mother": 0,
    }
    if include_siso:
        dom_counts["hflash_stitch"] = 0
    ledger: dict[str, Any] = {
        "schema": "aio-m5-search-coverage-ledger/1.0",
        "mix_profile": cfg.mix_profile,
        "total_steps": 0,
        "domain_counts": dom_counts,
        "linear_shape_counts": (
            {k: 0 for k in _SEARCH_LINEAR_SHAPE_DIMS}
            if include_siso
            else {"12x5": 0, "24x10": 0, "48x20": 0}
        ),
        "linear_family_counts": {f: 0 for f in M5_LINEAR_FAMILIES},
        "mech_plant_counts": {p: 0 for p in M5_TRAIN_MECH_PLANTS},
        "comp_combo_counts": {f"{f}:{z}z:{t}": 0 for (f, z, t) in M5_COMP_COMBOS},
        "mother_topology_counts": {t: 0 for t in TRAIN_MOTHER_TOPOLOGIES},
        "prior_counts": {"full": 0, "primary_only": 0, "mixed": 0, "none": 0},
        "cold_start_count": 0,
        "cold_blind_count": 0,
        "wired_batch_count": 0,
        "unwired_batch_count": 0,
        "cand_win_counts_by_kind": {},
        "cand_win_total_units": 0,
        "cand_win_by_kind": {},
    }
    if include_siso:
        ledger["stitch_family_counts"] = {m: 0 for m in _SEARCH_STITCH_MODES}
    return ledger


def _update_search_coverage_ledger(
    ledger: dict[str, Any],
    ticket: SearchTicket,
    wo_meta: Mapping[str, Any],
    *,
    cand_win_counts: Optional[Mapping[str, int]] = None,
) -> None:
    ledger["total_steps"] = int(ledger["total_steps"]) + 1
    ledger["domain_counts"][ticket.domain] = int(ledger["domain_counts"].get(ticket.domain, 0)) + 1
    if ticket.domain == "hflash_linear":
        ledger["linear_shape_counts"][ticket.shape] = int(ledger["linear_shape_counts"].get(ticket.shape, 0)) + 1
        ledger["linear_family_counts"][ticket.family] = int(ledger["linear_family_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_stitch":
        sf = ledger.setdefault("stitch_family_counts", {})
        sf[ticket.family] = int(sf.get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_mech":
        ledger["mech_plant_counts"][ticket.family] = int(ledger["mech_plant_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_comp":
        ledger["comp_combo_counts"][ticket.family] = int(ledger["comp_combo_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_mother" and ticket.mother_topology is not None:
        mt = ledger.setdefault("mother_topology_counts", {})
        mt[ticket.mother_topology] = int(mt.get(ticket.mother_topology, 0)) + 1

    ledger["prior_counts"][ticket.prior_mode] = int(ledger["prior_counts"].get(ticket.prior_mode, 0)) + 1
    if ticket.prehistory_steps == 0:
        ledger["cold_start_count"] = int(ledger["cold_start_count"]) + 1
        if ticket.prior_mode == "none":
            ledger["cold_blind_count"] = int(ledger["cold_blind_count"]) + 1
    if wo_meta.get("wired"):
        ledger["wired_batch_count"] = int(ledger["wired_batch_count"]) + 1
    else:
        ledger["unwired_batch_count"] = int(ledger["unwired_batch_count"]) + 1

    if cand_win_counts:
        cwk = ledger.setdefault("cand_win_counts_by_kind", {})
        added_tot = 0
        for kind_k, cnt_v in cand_win_counts.items():
            iv = int(cnt_v)
            if iv > 0:
                cwk[str(kind_k)] = int(cwk.get(str(kind_k), 0)) + iv
                added_tot += iv
        tot_u = int(ledger.get("cand_win_total_units", 0)) + added_tot
        ledger["cand_win_total_units"] = tot_u
        if tot_u > 0:
            ledger["cand_win_by_kind"] = {
                k_nm: round(float(v_cnt) / float(tot_u), 6) for k_nm, v_cnt in sorted(cwk.items())
            }


def _finalize_search_ledger(ledger: Mapping[str, Any]) -> dict[str, Any]:
    snap = copy.deepcopy(dict(ledger))
    cwk = snap.setdefault("cand_win_counts_by_kind", {})
    tot_u = int(snap.get("cand_win_total_units", sum(int(v) for v in cwk.values())))
    snap["cand_win_total_units"] = tot_u
    snap["cand_win_by_kind"] = (
        {k_nm: round(float(v_cnt) / float(tot_u), 6) for k_nm, v_cnt in sorted(cwk.items())}
        if tot_u > 0
        else {}
    )
    mech_seen = sum(1 for v in snap.get("mech_plant_counts", {}).values() if int(v) > 0)
    lin_seen = sum(1 for v in snap.get("linear_family_counts", {}).values() if int(v) > 0)
    comp_seen = sum(1 for v in snap.get("comp_combo_counts", {}).values() if int(v) > 0)
    snap["summary"] = {
        "mech_covered": f"{mech_seen}/{len(M5_TRAIN_MECH_PLANTS)}",
        "linear_covered": f"{lin_seen}/{len(M5_LINEAR_FAMILIES)}",
        "comp_covered": f"{comp_seen}/{len(M5_COMP_COMBOS)}",
        "zero_frozen_eval_overlap": True,
    }
    return snap


def _flush_pending_obs_to_cpu_ring(
    pending_obs: list[ObsV2Step],
    ring: deque[ObsV2Step],
    max_len: int,
) -> None:
    """Batch-transfer buffered GPU `ObsV2Step`s to CPU ring once per fork anchor (zero per-tick D2H syncs)."""
    if not pending_obs:
        return
    keep = pending_obs[-max_len:] if len(pending_obs) > max_len else pending_obs
    stacked_cpu = obs_v2_step_to_cpu(stack_obs_v2_steps(keep, dim=0))
    t_cnt = int(stacked_cpu.cv_feat.shape[0])
    for t_i in range(t_cnt):
        ring.append(
            ObsV2Step(
                cv_feat=stacked_cpu.cv_feat[t_i],
                mv_feat=stacked_cpu.mv_feat[t_i],
                dy_innov=stacked_cpu.dy_innov[t_i],
                d2y_innov=stacked_cpu.d2y_innov[t_i],
                du_innov=stacked_cpu.du_innov[t_i],
                cv_mask=stacked_cpu.cv_mask[t_i],
                mv_mask=stacked_cpu.mv_mask[t_i],
                is_dv=stacked_cpu.is_dv[t_i],
                is_flat=stacked_cpu.is_flat[t_i],
                err_eff=stacked_cpu.err_eff[t_i],
                viol_lo=stacked_cpu.viol_lo[t_i],
                viol_hi=stacked_cpu.viol_hi[t_i],
                log_stiff=stacked_cpu.log_stiff[t_i],
                cv_weight=stacked_cpu.cv_weight[t_i],
                mv_auth=stacked_cpu.mv_auth[t_i],
            )
        )
    pending_obs.clear()


@dataclass
class _StreamingEpisodeSlot:
    """CPU-parked persistent state for one active multi-segment streaming episode (0 MiB GPU VRAM)."""

    ticket: SearchTicket
    wo_meta: dict[str, Any]
    batch: ProcessBatch
    state: SimState
    obs_state: ObsV2State
    m5_state: M5State
    prev_req: torch.Tensor
    prior_b: torch.Tensor
    dt_b: torch.Tensor
    obs_v2_ring: deque[ObsV2Step]
    saved_m5_by_tick: dict[int, M5State]
    needed_m5_refcounts: dict[int, int]
    seg_anchors: list[list[int]]
    hist_exec_act_cpu: torch.Tensor
    hist_true_obs_y_cpu: torch.Tensor
    hist_valid_cv_cpu: torch.Tensor
    stopped: torch.Tensor
    ever_tripped: torch.Tensor
    ever_failed: torch.Tensor
    elite_macro_prev: Optional[torch.Tensor]
    guided_shift: torch.Tensor
    guided_age: torch.Tensor
    k_offset: int
    seg_idx: int
    target_segments: int = 1
    h_roll_ep: int = 48
    quiet: bool = False
    n_forks_ep: int = 6
    saved_m5_ring: Optional[deque[tuple[int, M5State]]] = None
    last_fork_tick_cpu: Optional[torch.Tensor] = None
    prev_err_abs_cpu: Optional[torch.Tensor] = None
    prev_auth_mask_cpu: Optional[torch.Tensor] = None


def _episode_control_horizon(cfg: SearchDistillConfig) -> int:
    """Return total control horizon passed to Hflash batch builders for single or multi-segment episodes."""
    h_runway = max(
        int(cfg.horizon_ticks),
        int(cfg.max_adaptive_horizon) if bool(getattr(cfg, "adaptive_horizon", False)) else int(cfg.horizon_ticks),
    )
    if int(cfg.stream_segments) <= 1:
        if bool(getattr(cfg, "adaptive_horizon", False)):
            return int(cfg.episode_steps) + h_runway + 16
        return int(cfg.episode_steps)
    return (
        max(0, int(cfg.max_prehistory))
        + int(cfg.stream_segments) * int(cfg.episode_steps)
        + h_runway
        + 16
    )


def _plan_episode_segment_anchors(
    *,
    episode_steps: int,
    n_forks_per_ep: int,
    stream_segments: int,
    search_seed: int,
    horizon_ticks: int,
    align: int,
    parity_jitter: bool = False,
) -> list[list[int]]:
    """Pre-compute deterministic per-segment fork anchor offsets for all segments of an episode."""
    out: list[list[int]] = []
    for seg_i in range(max(1, int(stream_segments))):
        seg_seed = (
            int(search_seed)
            if seg_i == 0
            else int(_mix_hash(search_seed, seg_i, "stream_seg_anchors") & 0x7FFFFFFF)
        )
        out.append(
            select_fork_anchor_ticks(
                episode_steps,
                n_forks_per_ep,
                seed=seg_seed,
                horizon_ticks=horizon_ticks,
                align=align,
                parity_jitter=parity_jitter,
            )
        )
    return out


def _concat_prefix_hist(
    base_dev: torch.Tensor,
    seg_steps: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Concatenate carried previous-segment history `(B, T_prev, ...)` with current-segment step tensors."""
    if not seg_steps:
        return base_dev
    seg_stack = torch.stack(list(seg_steps), dim=1)
    if int(base_dev.shape[1]) <= 0:
        return seg_stack
    return torch.cat((base_dev, seg_stack), dim=1)


@torch.no_grad()
def _compute_ema_mu_at_fork(
    ema_policy: M5Policy,
    items: Sequence[SearchReplayItem],
    *,
    device: torch.device,
    use_bf16: bool,
    prepared_groups: Optional[Mapping[Any, PreparedPrefixGroup]] = None,
) -> torch.Tensor:
    """Compute exact gauge-consistent `mu_ema` at fork tick for shape-homogeneous `items`."""
    if not items:
        return torch.empty((0, 0), device=device, dtype=torch.float32)
    ncv = items[0].ncv
    nmv = items[0].nmv
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and device.type == "cuda")
    refresh_cadence = max(1, int(ema_policy.cfg.refresh))

    groups = (
        prepared_groups
        if prepared_groups is not None
        else prepare_obs_prefix_groups(items, device=device, refresh_cadence=refresh_cadence)
    )

    out_mu = torch.empty((len(items), nmv), device=device, dtype=torch.float32)
    was_training = ema_policy.training
    ema_policy.eval()
    try:
        for grp in groups.values():
            init_st = (
                grp.init_m5_state.detach()
                if grp.init_m5_state is not None
                else ema_policy.init_state(len(grp.idxs), ncv, nmv, device=device)
            )
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_seq, _ls_seq, _end_st = ema_policy.forward_sequence(
                    grp.obs_full, grp.prior, grp.dt, init_state=init_st
                )
            mu_last = mu_seq[:, -1].float()
            if len(grp.idxs) == len(items) and grp.idxs == list(range(len(items))):
                out_mu.copy_(mu_last)
            else:
                idx_t = torch.tensor(grp.idxs, device=device, dtype=torch.long)
                out_mu.index_copy_(0, idx_t, mu_last)
    finally:
        ema_policy.train(was_training)
    return out_mu


# ==============================================================================
# Unified Self-Distillation Engine (`M5SearchDistillEngine`)
# ==============================================================================
class M5SearchDistillEngine:
    """End-to-end Sampled-MuZero Real-Hflash Fork Search + Iterative Self-Distillation Engine."""

    def __init__(
        self,
        cfg: SearchDistillConfig,
        *,
        wrapper: Optional[Any] = None,
        search_cfg: Optional[Any] = None,
        search_fn: Optional[Callable[..., Any]] = None,
        eval_fn: Optional[Callable[..., dict[str, Any]]] = None,
    ) -> None:
        _resolve_search_deps()
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.use_bf16 = (
            (self.device.type == "cuda") if cfg.bf16 is None else bool(cfg.bf16 and self.device.type == "cuda")
        )
        if self.device.type == "cuda":
            enable_tf32 = bool(getattr(cfg, "allow_tf32", False) and self.use_bf16)
            torch.backends.cuda.matmul.allow_tf32 = enable_tf32
            torch.backends.cudnn.allow_tf32 = enable_tf32

        self.out_dir = Path(cfg.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.eval_history_path = self.out_dir / "eval_history.jsonl"
        self.ledger_path = self.out_dir / "coverage_ledger.json"
        self.last_ckpt_path = self.out_dir / "last.pt"
        self.actor_ckpt_path = self.out_dir / "actor.pt"
        self.best_ckpt_path = self.out_dir / "best.pt"
        self.best_actor_ckpt_path = self.out_dir / "best_actor.pt"
        self.best_eval_path = self.out_dir / "best_eval.json"
        self.best_full720_ckpt_path = self.out_dir / "best_full720.pt"
        self.best_full720_eval_path = self.out_dir / "best_full720_eval.json"
        self.milestones_dir = self.out_dir / "milestones"

        torch.manual_seed(int(cfg.seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(cfg.seed))

        self.m5_cfg = cfg.to_m5_config()
        self.search_cfg = search_cfg if search_cfg is not None else _build_search_config(cfg, use_bf16=self.use_bf16)
        self.search_fn = search_fn if search_fn is not None else search_at_fork
        self.eval_fn = eval_fn if eval_fn is not None else run_m5_dev_eval
        assert self.search_fn is not None

        if wrapper is not None:
            self.wrapper = wrapper.to(self.device)
        else:
            built_wrapper, safe_applied = _build_train_wrapper(self.m5_cfg, cfg)
            self.wrapper = built_wrapper.to(self.device)
            if float(cfg.safe_init_gain) > 0.0 and (not safe_applied):
                _call_safe_action_init(self.wrapper.policy, float(cfg.safe_init_gain))
                ema_p = _get_ema_policy(self.wrapper)
                if ema_p is not self.wrapper.policy:
                    ema_p.load_state_dict(self.wrapper.policy.state_dict(), strict=True)
                    ema_p.eval()

        self.ema_policy: M5Policy = _get_ema_policy(self.wrapper)
        self.ema_policy.eval()

        if bool(getattr(cfg, "compile_policy", False)) and self.device.type == "cuda":
            if hasattr(self.wrapper.policy, "compile_modules"):
                self.wrapper.policy.compile_modules(mode="default", dynamic=True, inference_only=True)
            if self.ema_policy is not self.wrapper.policy and hasattr(self.ema_policy, "compile_modules"):
                self.ema_policy.compile_modules(mode="default", dynamic=True, inference_only=True)

        trainable_params = self._trainable_params()
        adamw_kw: dict[str, Any] = {
            "lr": float(cfg.lr),
            "weight_decay": float(cfg.weight_decay),
            "betas": (0.9, 0.99),
        }
        self._optimizer_fused: bool = False
        if self.device.type == "cuda":
            try:
                self.optimizer = torch.optim.AdamW(trainable_params, **adamw_kw, fused=True)
                self._optimizer_fused = True
            except (RuntimeError, TypeError, ValueError):
                self.optimizer = torch.optim.AdamW(trainable_params, **adamw_kw)
        else:
            self.optimizer = torch.optim.AdamW(trainable_params, **adamw_kw)

        use_loss_age_decay = float(getattr(cfg, "policy_age_half_life", 0.0)) > 0.0
        age_hl_buf = float(cfg.policy_age_half_life) if use_loss_age_decay else 15.0
        self.replay_buffer = SearchReplayBuffer(
            max_items=int(cfg.replay_capacity),
            priority_floor=float(cfg.priority_floor),
            orig_scale_floor=float(cfg.orig_scale_floor),
            max_policy_age_iters=int(getattr(cfg, "max_policy_age_iters", 35)),
            policy_age_half_life=age_hl_buf,
            # Single-application policy_age_decay: apply in distill_update loss weight when
            # cfg.policy_age_half_life > 0 (never double-counted in sampling priority!), or
            # in sampling priority only when legacy loss age decay is disabled.
            apply_age_decay_in_priority=(not use_loss_age_decay),
        )
        self._py_rng = random.Random(int(cfg.seed) ^ 0x5EED1234)
        self._recent_val_ce: float = 10.0  # Starts high so bootstrap_weight ramps smoothly from 0
        self.start_step: int = 0
        self.best_dev_score: float = -1e18
        self.best_score_metric: Optional[str] = None
        self.best_step: int = -1
        self.best_full720_score: float = -1e18
        self.best_full720_metric: Optional[str] = None
        self.best_full720_step: int = -1
        self.gpu_wall_s: float = 0.0
        self.ledger: dict[str, Any] = _init_search_coverage_ledger(cfg)
        # Round-robin persistent CPU-parked streaming rollout pool (0 MiB GPU VRAM when parked)
        self._stream_pool_size: int = max(1, int(cfg.stream_pool_size))
        self._stream_pool: list[Optional[_StreamingEpisodeSlot]] = [None] * self._stream_pool_size
        self._stream_cursor: int = 0
        self._next_episode_ticket_idx: int = 0
        self._last_fresh_items: list[SearchReplayItem] = []
        self._long_slots_opened: int = 0
        self._total_slots_opened: int = 0
        self._reanalyze_cadence_level: int = 0
        self._reanalyze_low_change_streak: int = 0
        self._last_reanalyze_step: int = 0

    def _trainable_params(self) -> list[torch.nn.Parameter]:
        """Collect trainable parameters of online `policy` and `value_head` (excluding frozen EMA)."""
        seen: set[int] = set()
        params: list[torch.nn.Parameter] = []
        modules: list[Any] = [self.wrapper.policy]
        if getattr(self.wrapper, "value_head", None) is not None:
            modules.append(self.wrapper.value_head)
        for mod in modules:
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def _write_config_json(self) -> None:
        try:
            search_cfg_dict = asdict(self.search_cfg)
        except Exception:
            search_cfg_dict = dict(getattr(self.search_cfg, "__dict__", {}))
        write_text_atomic(
            self.out_dir / "config.json",
            json.dumps(
                {
                    "trainer": "m5_search_distill",
                    "model_name": m5_model_name(self.m5_cfg),
                    "params": int(m5_model_size(self.m5_cfg)),
                    "m5_cfg": self.m5_cfg.to_dict(),
                    "train_cfg": self.cfg.to_dict(),
                    "search_cfg": search_cfg_dict,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
        )

    def _resolve_resume_path(self) -> Optional[Path]:
        raw = self.cfg.resume
        if raw is None or raw == "":
            return None
        if raw == "AUTO":
            return self.last_ckpt_path if self.last_ckpt_path.is_file() else None
        p = Path(raw).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        return p

    def load_checkpoint(self, ckpt_path: Path) -> None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "wrapper_state_dict" in ck:
            self.wrapper.load_state_dict(ck["wrapper_state_dict"], strict=True)
        else:
            if "policy_state_dict" in ck:
                self.wrapper.policy.load_state_dict(ck["policy_state_dict"], strict=True)
            if "ema_state_dict" in ck and self.ema_policy is not self.wrapper.policy:
                self.ema_policy.load_state_dict(ck["ema_state_dict"], strict=True)
            if "value_head_state_dict" in ck and getattr(self.wrapper, "value_head", None) is not None:
                self.wrapper.value_head.load_state_dict(ck["value_head_state_dict"], strict=True)
        if "optimizer_state_dict" in ck:
            self.optimizer.load_state_dict(ck["optimizer_state_dict"])
            for pg in self.optimizer.param_groups:
                pg["fused"] = bool(self._optimizer_fused)
                for p in pg["params"]:
                    st = self.optimizer.state.get(p)
                    if isinstance(st, dict) and isinstance(st.get("step"), torch.Tensor):
                        target_step_dev = p.device if self._optimizer_fused else torch.device("cpu")
                        if st["step"].device != target_step_dev or st["step"].dtype != torch.float32:
                            st["step"] = st["step"].to(device=target_step_dev, dtype=torch.float32)
        self.start_step = int(ck.get("step", 0))
        self.best_dev_score = float(ck.get("best_dev_score", -1e18))
        self.best_score_metric = ck.get("best_score_metric")
        self.best_step = int(ck.get("best_step", -1))
        self.best_full720_score = float(ck.get("best_full720_score", -1e18))
        self.best_full720_metric = ck.get("best_full720_metric")
        self.best_full720_step = int(ck.get("best_full720_step", -1))
        self.gpu_wall_s = float(ck.get("gpu_wall_s", 0.0))
        self._recent_val_ce = float(ck.get("recent_val_ce", self._recent_val_ce))
        if isinstance(ck.get("ledger"), Mapping):
            self.ledger = copy.deepcopy(dict(ck["ledger"]))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])
        # Streaming pool slots cleanly re-seed on --resume without bloating last.pt!
        self._stream_pool = [None] * self._stream_pool_size
        self._stream_cursor = int(ck.get("stream_cursor", self.start_step % self._stream_pool_size))
        self._next_episode_ticket_idx = int(ck.get("next_episode_ticket_idx", self.start_step))
        self._long_slots_opened = int(ck.get("long_slots_opened", 0))
        self._total_slots_opened = int(ck.get("total_slots_opened", 0))
        self._reanalyze_cadence_level = int(ck.get("reanalyze_cadence_level", 0))
        self._reanalyze_low_change_streak = int(ck.get("reanalyze_low_change_streak", 0))
        self._last_reanalyze_step = int(ck.get("last_reanalyze_step", 0))

    def save_checkpoint(self, completed_step: int) -> None:
        """Save resumable `last.pt`, clean deploy `actor.pt`, and `coverage_ledger.json`."""
        _export_deploy_actor(self.actor_ckpt_path, self.ema_policy, step_idx=completed_step)
        if not self.best_ckpt_path.is_file():
            _export_deploy_actor(self.best_ckpt_path, self.ema_policy, step_idx=completed_step)
        if not self.best_actor_ckpt_path.is_file():
            _export_deploy_actor(self.best_actor_ckpt_path, self.ema_policy, step_idx=completed_step)
        save_torch_atomic(
            self.last_ckpt_path,
            {
                "step": int(completed_step),
                "cfg": self.m5_cfg.to_dict(),
                "train_cfg": self.cfg.to_dict(),
                "wrapper_state_dict": self.wrapper.state_dict(),
                "ema_state_dict": self.ema_policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_dev_score": float(self.best_dev_score),
                "best_score_metric": self.best_score_metric,
                "best_step": int(self.best_step),
                "best_full720_score": float(self.best_full720_score),
                "best_full720_metric": self.best_full720_metric,
                "best_full720_step": int(self.best_full720_step),
                "recent_val_ce": float(self._recent_val_ce),
                "gpu_wall_s": float(self.gpu_wall_s),
                "ledger": self.ledger,
                "torch_rng_state": torch.get_rng_state(),
                "stream_cursor": int(self._stream_cursor),
                "next_episode_ticket_idx": int(self._next_episode_ticket_idx),
                "long_slots_opened": int(self._long_slots_opened),
                "total_slots_opened": int(self._total_slots_opened),
                "reanalyze_cadence_level": int(self._reanalyze_cadence_level),
                "reanalyze_low_change_streak": int(self._reanalyze_low_change_streak),
                "last_reanalyze_step": int(self._last_reanalyze_step),
            },
        )
        write_text_atomic(
            self.ledger_path,
            json.dumps(_finalize_search_ledger(self.ledger), indent=2, allow_nan=False) + "\n",
        )

    def save_milestone_actor(
        self,
        completed_step: int,
        *,
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Save lightweight deploy-only `milestones/actor_iter{step:04d}.pt` for flywheel evaluation."""
        meta: dict[str, Any] = {"milestone": True}
        if extra_meta is not None:
            meta.update(dict(extra_meta))
        milestone_path = self.milestones_dir / f"actor_iter{int(completed_step):04d}.pt"
        _export_deploy_actor(
            milestone_path,
            self.ema_policy,
            step_idx=int(completed_step),
            extra_meta=meta,
        )
        return milestone_path

    # ------------------------------------------------------------------
    # Phase 1: Real-Hflash Rollout + Fork Search Collection
    # ------------------------------------------------------------------
    @torch.no_grad()
    def collect_search_step(
        self,
        iter_idx: int,
        *,
        ticket: Optional[SearchTicket] = None,
        batch_override: Optional[tuple[ProcessBatch, SimState, dict[str, Any]]] = None,
        prefetcher: Optional[SearchBatchPrefetcher] = None,
        return_end_state: bool = False,
        disagreement_cfg: Optional[DisagreementRootConfig] = None,
        teacher_act_fn: Optional[Callable[..., tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> dict[str, Any]:
        """Collect one rollout segment (starting a fresh episode or continuing a parked streaming slot)."""
        cfg = self.cfg
        dev = self.device
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")

        n_stream_segs = max(1, int(cfg.stream_segments))
        use_stream_pool = n_stream_segs > 1
        ep_steps = int(cfg.episode_steps)
        max_pre_buf = max(1, int(cfg.max_prefix_len))

        slot_idx = 0
        resumed_slot: Optional[_StreamingEpisodeSlot] = None
        if use_stream_pool:
            slot_idx = self._stream_cursor % self._stream_pool_size
            self._stream_cursor += 1
            if batch_override is None and self._stream_pool[slot_idx] is not None:
                resumed_slot = self._stream_pool[slot_idx]
                self._stream_pool[slot_idx] = None

        use_ema_collect = bool(getattr(cfg, "collect_with_ema", False))
        policy = self.ema_policy if use_ema_collect else self.wrapper.policy
        value_head = getattr(self.wrapper, "value_head", None)
        was_training = policy.training
        policy.eval()

        pending_obs_gpu: list[ObsV2Step] = []
        seg_exec_act_hist: list[torch.Tensor] = []
        seg_true_obs_y_hist: list[torch.Tensor] = []
        seg_valid_cv_hist: list[torch.Tensor] = []
        fresh_items: list[SearchReplayItem] = []
        lazy_hr = bool(getattr(cfg, "lazy_hist_ring", False))
        use_fp64_clip = not bool(getattr(cfg, "fast_fp32_clip", False))
        use_disagree = bool(getattr(cfg, "disagreement_roots", False))
        refresh_cadence = max(1, int(cfg.refresh))
        m5_ring_slots = default_m5_ring_slots(max_pre_buf, refresh_cadence)
        root_scorer: Optional[DisagreementRootScorer] = None
        if use_disagree:
            d_cfg = (
                disagreement_cfg
                if disagreement_cfg is not None
                else DisagreementRootConfig(
                    refresh=refresh_cadence,
                    random_fork_floor_frac=float(getattr(cfg, "random_fork_floor_frac", 0.20)),
                    refractory_ticks=int(getattr(cfg, "disagree_refractory_ticks", 16)),
                    gamma=float(getattr(self.search_cfg, "gamma", 0.985)),
                    guard_mode=str(cfg.guard_mode),
                    cost_field=str(getattr(self.search_cfg, "cost_field", "loss")),
                )
            )
            root_scorer = DisagreementRootScorer(d_cfg)
        saved_m5_ring: deque[tuple[int, M5State]] = deque(maxlen=m5_ring_slots)
        carry_last_fork_tick: Optional[torch.Tensor] = None
        carry_prev_err_abs: Optional[torch.Tensor] = None
        carry_prev_auth_mask: Optional[torch.Tensor] = None

        try:
            if resumed_slot is not None:
                tkt = resumed_slot.ticket
                ep_calm = bool(getattr(resumed_slot, "quiet", tkt.quiet))
                wo_meta = resumed_slot.wo_meta
                seg_idx = int(resumed_slot.seg_idx)
                target_segments = max(1, int(getattr(resumed_slot, "target_segments", n_stream_segs)))
                h_roll_ep = max(1, int(getattr(resumed_slot, "h_roll_ep", int(cfg.horizon_ticks))))
                n_forks_ep = max(1, int(getattr(resumed_slot, "n_forks_ep", int(cfg.n_forks_per_ep))))
                k_offset = int(resumed_slot.k_offset)
                batch_cpu_cache: Optional[ProcessBatch] = resumed_slot.batch
                if dev.type == "cuda":
                    batch = resumed_slot.batch.pin_memory().to(dev)
                    state = resumed_slot.state.to(dev)
                else:
                    batch = resumed_slot.batch
                    state = resumed_slot.state
                b = int(batch.n)
                ncv = int(batch.ncv)
                nmv = int(batch.nmv)
                sim_dev = batch.device
                unpaired_obs = tkt.prior_mode == "none"
                is_wired = batch.wiring_spec is not None
                obs_state = obs_v2_state_to(resumed_slot.obs_state, dev)
                m5_state = resumed_slot.m5_state.to(device=dev)
                m5_state.cached_edge_proj = None
                prev_req = resumed_slot.prev_req.to(device=dev, dtype=torch.float32)
                prior_b = resumed_slot.prior_b.to(device=dev, dtype=torch.float32)
                dt_b = resumed_slot.dt_b.to(device=dev, dtype=torch.float32)
                obs_v2_ring = resumed_slot.obs_v2_ring
                saved_m5_by_tick = resumed_slot.saved_m5_by_tick
                needed_m5_refcounts = resumed_slot.needed_m5_refcounts
                seg_anchors = resumed_slot.seg_anchors
                if resumed_slot.saved_m5_ring is not None:
                    saved_m5_ring = resumed_slot.saved_m5_ring
                carry_last_fork_tick = resumed_slot.last_fork_tick_cpu
                carry_prev_err_abs = resumed_slot.prev_err_abs_cpu
                carry_prev_auth_mask = resumed_slot.prev_auth_mask_cpu
                hist_exec_act_dev = resumed_slot.hist_exec_act_cpu.to(device=dev, dtype=torch.float32)
                hist_true_obs_y_dev = resumed_slot.hist_true_obs_y_cpu.to(device=dev, dtype=torch.float32)
                hist_valid_cv_dev = resumed_slot.hist_valid_cv_cpu.to(device=dev, dtype=torch.bool)
                stopped = resumed_slot.stopped.to(device=sim_dev, dtype=torch.bool)
                ever_tripped = resumed_slot.ever_tripped.to(device=sim_dev, dtype=torch.bool)
                ever_failed = resumed_slot.ever_failed.to(device=sim_dev, dtype=torch.bool)
                elite_macro_prev: Optional[torch.Tensor] = (
                    resumed_slot.elite_macro_prev.to(device=dev, dtype=torch.float32)
                    if resumed_slot.elite_macro_prev is not None
                    else None
                )
                guided_shift = resumed_slot.guided_shift.to(device=dev, dtype=torch.float32)
                guided_age = resumed_slot.guided_age.to(device=dev, dtype=torch.long)
            else:
                if ticket is not None:
                    tkt = ticket
                    if use_stream_pool:
                        self._next_episode_ticket_idx = max(self._next_episode_ticket_idx, int(tkt.iter_idx) + 1)
                elif use_stream_pool:
                    tkt = sample_search_ticket(self._next_episode_ticket_idx, cfg)
                    self._next_episode_ticket_idx += 1
                else:
                    tkt = sample_search_ticket(iter_idx, cfg)

                # Issue #591 Mixed Short-and-Long Trajectories: deterministically draw slot length
                # (with Comment #15 budget-neutral priority cross-combination allocation when enabled!)
                if use_stream_pool:
                    eff_lsp = _effective_long_stream_prob(tkt, cfg)
                    if eff_lsp >= 1.0:
                        target_segments = n_stream_segs
                    elif eff_lsp <= 0.0:
                        target_segments = 1
                    else:
                        u_long = _u64_float(_mix_hash(cfg.seed, tkt.iter_idx, "long_stream_slot"))
                        target_segments = n_stream_segs if (u_long < eff_lsp) else 1
                else:
                    target_segments = 1
                self._total_slots_opened += 1
                if target_segments > 1:
                    self._long_slots_opened += 1

                ep_horizon = _episode_control_horizon(cfg)
                if batch_override is not None:
                    batch, state, wo_meta = batch_override
                elif prefetcher is not None:
                    batch, state, wo_meta = prefetcher.get(tkt, device=dev)
                else:
                    batch, state, wo_meta = build_batch_for_search_ticket(tkt, steps=ep_horizon, device=dev)

                b = int(batch.n)
                ncv = int(batch.ncv)
                nmv = int(batch.nmv)
                sim_dev = batch.device
                unpaired_obs = tkt.prior_mode == "none"
                ep_calm = bool(tkt.quiet)
                is_wired = batch.wiring_spec is not None
                seg_idx = 0
                pre_steps = int(tkt.prehistory_steps)
                k_offset = pre_steps
                batch_cpu_cache = None

                # Adaptive n_forks_eff via strictly causal DelayHorizonProfile (compute-neutral on long-delay!)
                n_forks_ep = int(cfg.n_forks_per_ep)
                h_roll_ep = int(cfg.horizon_ticks)
                if bool(getattr(cfg, "adaptive_horizon", False)):
                    ep_prof = compute_causal_delay_horizon(
                        batch,
                        state,
                        fork_tick=pre_steps,
                        base_horizon=max(1, int(cfg.horizon_ticks)),
                        max_horizon=max(1, int(getattr(cfg, "max_adaptive_horizon", 144))),
                        base_diff_horizon=max(1, int(getattr(cfg, "diff_grad_horizon", 12))),
                        max_diff_horizon=max(1, int(getattr(cfg, "max_adaptive_diff_horizon", 136))),
                        base_forks=max(1, int(cfg.n_forks_per_ep)),
                        min_forks=min(3, max(1, int(cfg.n_forks_per_ep))),
                        refresh=max(1, int(cfg.refresh)),
                    )
                    n_forks_ep = int(ep_prof.n_forks_eff)
                    h_roll_ep = int(ep_prof.h_roll_eff)

                obs_v2_ring = deque(maxlen=max_pre_buf)
                saved_m5_by_tick = {}
                needed_m5_refcounts = {}
                if use_disagree:
                    seg_anchors = [[] for _ in range(max(1, target_segments))]
                    saved_m5_ring = deque(maxlen=m5_ring_slots)
                else:
                    seg_anchors = _plan_episode_segment_anchors(
                        episode_steps=ep_steps,
                        n_forks_per_ep=n_forks_ep,
                        stream_segments=target_segments,
                        search_seed=tkt.search_seed,
                        horizon_ticks=h_roll_ep,
                        align=refresh_cadence,
                        parity_jitter=bool(getattr(cfg, "jitter_wired_fork_parity", False) and is_wired),
                    )
                    for s_i, anchors_s in enumerate(seg_anchors):
                        k_off_s = pre_steps + s_i * ep_steps
                        for ti_a in anchors_s:
                            t_need = (k_off_s + ti_a) - max_pre_buf
                            if t_need > 0:
                                needed_m5_refcounts[t_need] = needed_m5_refcounts.get(t_need, 0) + 1

                obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired_obs)
                prior_b = _build_training_prior(obs0, prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
                dt_b = obs0["dt"].to(device=dev, dtype=torch.float32).reshape(b)
                obs_state = init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
                m5_state = policy.init_state(b, ncv, nmv, device=dev)
                prev_req = torch.zeros((b, nmv), device=dev, dtype=torch.float32)

                hist_exec_act_dev = torch.zeros((b, 0, nmv), device=dev, dtype=torch.float32)
                hist_true_obs_y_dev = torch.zeros((b, 0, ncv), device=dev, dtype=torch.float32)
                hist_valid_cv_dev = torch.zeros((b, 0, ncv), device=dev, dtype=torch.bool)

                # 1. Causal Prehistory before Handover (seg_idx == 0 only)
                if pre_steps > 0:
                    pre_gen = torch.Generator(device="cpu").manual_seed(int(tkt.env_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF)
                    pi_int = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
                    for k_pre in range(pre_steps):
                        obs_p = hflash_observe(batch, state, k_pre, units="normalized", unpaired=unpaired_obs)
                        obs_v2_p, obs_state = build_obs_v2_from_public_obs(
                            obs_p, mv_req=prev_req, state=obs_state, units="normalized", device=dev
                        )
                        if use_disagree:
                            push_m5_state_ring(saved_m5_ring, k_pre, m5_state, refresh=refresh_cadence)
                        elif needed_m5_refcounts.get(k_pre, 0) > 0:
                            saved_m5_by_tick[k_pre] = m5_state_to_cpu(m5_state, clone=True)
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            _mu_p, _ls_p, m5_state = policy.step_act(
                                obs_v2_p, prior_b, dt_b, m5_state, lazy_hist_ring=lazy_hr
                            )
                        a_inc, pi_int = _incumbent_prehistory_action(
                            obs_p,
                            mode=tkt.prehistory_mode,
                            k=k_pre,
                            b=b,
                            m=nmv,
                            gen=pre_gen,
                            pi_int=pi_int,
                            device=dev,
                        )
                        auth_p, clip_p = compute_public_write_auth_and_clip(
                            obs_p, a_inc, device=dev, unbatched=False, use_fp64=use_fp64_clip
                        )
                        a_send = clip_p if is_wired else (a_inc * auth_p.float())
                        state, _ = hflash_step(
                            batch,
                            state,
                            a_send.to(device=sim_dev, dtype=batch.dtype),
                            k_pre,
                            guard_mode=cfg.guard_mode,
                            calm=ep_calm,
                            unpermute=True,
                        )
                        if use_disagree and root_scorer is not None:
                            root_scorer.observe_tick(obs_v2_p, obs_raw=obs_p)
                        pending_obs_gpu.append(obs_v2_p)
                        seg_exec_act_hist.append(a_send.detach().to(device=dev, dtype=torch.float32))
                        seg_true_obs_y_hist.append(obs_p["cv_value"].detach().to(device=dev, dtype=torch.float32))
                        cv_dv_p = obs_p.get("cv_is_dv")
                        non_dv_p = (
                            (cv_dv_p.detach().to(device=dev) <= 0.5)
                            if isinstance(cv_dv_p, torch.Tensor)
                            else torch.ones((b, ncv), device=dev, dtype=torch.bool)
                        )
                        valid_cv_p = (
                            (obs_p["cv_known"].detach().to(device=dev) > 0.5)
                            & (obs_p["cv_mask"].detach().to(device=dev) > 0.5)
                            & non_dv_p
                        )
                        seg_valid_cv_hist.append(valid_cv_p.to(dtype=torch.bool))
                        prev_req = clip_p
                    if use_disagree and root_scorer is not None:
                        carry_prev_err_abs = root_scorer.prev_err_abs
                        carry_prev_auth_mask = root_scorer.prev_auth_mask

                stopped = (state.fail | state.tripped).to(device=sim_dev, dtype=torch.bool)
                ever_tripped = state.tripped.to(device=sim_dev, dtype=torch.bool).clone()
                ever_failed = state.fail.to(device=sim_dev, dtype=torch.bool).clone()
                elite_macro_prev = None
                guided_shift = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
                guided_age = torch.full((b,), 999999, device=dev, dtype=torch.long)

            # 2. Roll out `episode_steps` ticks for current segment `seg_idx` + side-branch fork search
            anchor_ticks = seg_anchors[seg_idx] if not use_disagree else []
            anchor_set = set(anchor_ticks)
            if use_disagree and root_scorer is not None:
                seg_budget_seed = (
                    int(tkt.search_seed)
                    if seg_idx == 0
                    else int(_mix_hash(tkt.search_seed, seg_idx, "disagree_seg_budget") & 0x7FFFFFFF)
                )
                seg_budget = root_scorer.plan_segment_budget(
                    episode_steps=ep_steps,
                    n_forks_ep=n_forks_ep,
                    seed=seg_budget_seed,
                    horizon_ticks=h_roll_ep,
                    k_offset=k_offset,
                    parity_jitter=bool(getattr(cfg, "jitter_wired_fork_parity", False) and is_wired),
                    anchor_fn=select_fork_anchor_ticks,
                )
                root_scorer.reset_segment(
                    b,
                    budget=seg_budget,
                    device=dev,
                    carry_last_fork_tick=carry_last_fork_tick,
                    carry_prev_err_abs=carry_prev_err_abs,
                    carry_prev_auth_mask=carry_prev_auth_mask,
                )

            raw_op_sum_t = torch.zeros((), device=sim_dev, dtype=torch.float64)
            live_step_cnt_t = torch.zeros((), device=sim_dev, dtype=torch.long)

            bw = _call_bootstrap_weight(self.wrapper, self._recent_val_ce, float(cfg.max_bootstrap_weight))
            eff_guided_prob = (
                float(cfg.guided_rollout_prob) if seg_idx == 0 else float(cfg.late_segment_guided_prob)
            )
            use_guided = (
                eff_guided_prob > 0.0
                and _u64_float(_mix_hash(cfg.seed, iter_idx, "guided_rollout")) < eff_guided_prob
            )
            pure_student_rollout = not use_guided
            shift_rho = float(getattr(cfg, "shift_decay_rho", 0.85))
            shift_len_ep = max(1, int(getattr(cfg, "shift_len", 12)))

            orig_q_vals: list[float] = []
            best_q_vals: list[float] = []
            improv_vals: list[float] = []
            fork_tick_vals: list[float] = []
            h_eff_vals: list[float] = []
            chunk_len_vals: list[float] = []
            persist_mid_rev_vals: list[float] = []
            revise_trig_vals: list[float] = []
            revise_win_vals: list[float] = []
            wakeup_trig_vals: list[float] = []
            wakeup_win_vals: list[float] = []
            wakeup_mag_vals: list[float] = []
            ep_cand_win_counts: dict[str, int] = {}
            win_cnt = 0
            total_searched = 0
            belief_ent_vals: list[float] = []
            n_items_added = 0
            n_snapshots_stored = 0
            n_root_disagree = 0
            n_root_rand_floor = 0
            n_root_fallback = 0
            disagree_score_vals: list[float] = []
            empty_p_act_cpu = torch.zeros((0, nmv), dtype=torch.float32)
            empty_p_y_cpu = torch.zeros((0, ncv), dtype=torch.float32)
            empty_p_v_cpu = torch.zeros((0, ncv), dtype=torch.bool)

            for ti in range(ep_steps):
                k_sim = k_offset + ti
                obs = hflash_observe(batch, state, k_sim, units="normalized", unpaired=unpaired_obs)
                is_cand_tick = (
                    (root_scorer is not None and root_scorer.is_candidate_tick(ti))
                    if use_disagree
                    else (ti in anchor_set)
                )
                obs_state_pre = obs_state.clone() if is_cand_tick else None
                obs_v2, obs_state_next = build_obs_v2_from_public_obs(
                    obs, mv_req=prev_req, state=obs_state, units="normalized", device=dev
                )

                # Snapshot detached CPU M5State: 18-slot refresh-aligned ring (disagreement mode) or static refcounts
                if use_disagree:
                    push_m5_state_ring(saved_m5_ring, k_sim, m5_state, refresh=refresh_cadence)
                elif needed_m5_refcounts.get(k_sim, 0) > 0:
                    saved_m5_by_tick[k_sim] = m5_state_to_cpu(m5_state, clone=True)

                fork_res: Optional[Any] = None
                alive_indices = torch.empty((0,), device=sim_dev, dtype=torch.long)
                all_alive = False
                did_fork_tick = False
                fork_unit_list: list[int] = []
                fork_root_sources: list[str] = []
                fork_disagree_scores: list[float] = []
                fork_force_full_eval = False
                m5_state_pre_for_fork: M5State = m5_state
                precomputed_step_act: Optional[tuple[torch.Tensor, M5State]] = None

                if use_disagree and root_scorer is not None and is_cand_tick:
                    m5_state_pre_for_fork = m5_state.clone()
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu_pre, _ls_pre, m5_state_after_0 = policy.step_act(
                            obs_v2, prior_b, dt_b, m5_state, lazy_hist_ring=lazy_hr
                        )
                    mu_pre_f = torch.nan_to_num(mu_pre.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                    precomputed_step_act = (mu_pre_f, m5_state_after_0)
                    auth_cur, a_stu_cur = compute_public_write_auth_and_clip(
                        obs, mu_pre_f, device=dev, unbatched=False, use_fp64=use_fp64_clip
                    )

                    a_tea_cur: Optional[torch.Tensor] = None
                    tea_active_cur: Optional[torch.Tensor] = None
                    if teacher_act_fn is not None:
                        a_tea_cur, tea_active_cur = teacher_act_fn(
                            obs=obs,
                            obs_v2=obs_v2,
                            batch=batch,
                            sim_state=state,
                            k_sim=k_sim,
                            prior=prior_b,
                            unpaired_obs=unpaired_obs,
                        )
                    # Strictly causal blind gate for teacher disagreement masking (Art. 3)
                    if unpaired_obs or bool(batch.blind):
                        blind_gate_u = torch.ones((b,), device=dev, dtype=torch.bool)
                    elif tkt.prior_mode != "full":
                        p_poss = prior_b[..., 0] > 0.5
                        p_sgn = prior_b[..., 1].abs() > 0.5
                        p_kn = prior_b[..., 2] > 0.5
                        mv_kn = (p_poss & p_sgn & p_kn).any(dim=1)
                        mv_act_b = obs_v2.mv_mask > 0.5
                        blind_gate_u = (mv_act_b & (~mv_kn)).any(dim=1)
                    else:
                        blind_gate_u = torch.zeros((b,), device=dev, dtype=torch.bool)

                    screen_seed = int(
                        _mix_hash(tkt.search_seed, iter_idx, k_sim, "disagree_qgap_screen") & 0x7FFFFFFF
                    )
                    decision = root_scorer.decide_at_tick(
                        ti=ti,
                        k_sim=k_sim,
                        alive_mask=(~stopped),
                        obs_v2=obs_v2,
                        a_stu=a_stu_cur,
                        auth_mask=auth_cur,
                        obs_raw=obs,
                        a_tea=a_tea_cur,
                        teacher_active_u=tea_active_cur,
                        blind_ent_gate=blind_gate_u,
                        unpaired_obs=unpaired_obs,
                        policy=policy,
                        value_head=value_head,
                        batch=batch,
                        sim_state=state,
                        obs_state_after_0=obs_state_next,
                        m5_state_after_0=m5_state_after_0,
                        prior=prior_b,
                        dt=dt_b,
                        bootstrap_weight=bw,
                        calm=ep_calm,
                        use_bf16=self.use_bf16,
                        search_seed=screen_seed,
                        lazy_hist_ring=lazy_hr,
                        use_fp64_clip=use_fp64_clip,
                    )
                    if decision.should_fork and len(decision.unit_indices) > 0:
                        did_fork_tick = True
                        fork_unit_list = list(decision.unit_indices)
                        fork_root_sources = list(decision.root_sources)
                        fork_disagree_scores = list(decision.disagree_scores)
                        fork_force_full_eval = bool(decision.force_full_eval)
                        alive_indices = torch.tensor(fork_unit_list, device=sim_dev, dtype=torch.long)
                elif (not use_disagree) and (ti in anchor_set):
                    alive_mask_sim = ~stopped
                    alive_indices = torch.nonzero(alive_mask_sim, as_tuple=False).squeeze(-1)
                    if int(alive_indices.numel()) > 0:
                        did_fork_tick = True
                        fork_unit_list = alive_indices.detach().cpu().tolist()
                        fork_root_sources = [ROOT_SOURCE_FIXED] * len(fork_unit_list)
                        fork_disagree_scores = [0.0] * len(fork_unit_list)
                        fork_force_full_eval = False
                    else:
                        t_start_dead = k_sim - min(k_sim, max_pre_buf)
                        if t_start_dead > 0 and t_start_dead in needed_m5_refcounts:
                            needed_m5_refcounts[t_start_dead] -= 1
                            if needed_m5_refcounts[t_start_dead] <= 0:
                                needed_m5_refcounts.pop(t_start_dead, None)
                                saved_m5_by_tick.pop(t_start_dead, None)

                # Fork search on selected units using exact pre-step causal state
                if did_fork_tick and len(fork_unit_list) > 0:
                    alive_list = fork_unit_list
                    all_alive = len(alive_list) == b
                    if all_alive:
                        b_srch = batch
                        st_srch = state
                        os_srch = obs_state_pre
                        m5_srch = m5_state_pre_for_fork
                        prq_srch = prev_req
                        pri_srch = prior_b
                        dt_srch = dt_b
                        em_prev_srch = elite_macro_prev
                    else:
                        idx_dev = alive_indices.to(device=dev, dtype=torch.long)
                        b_srch = batch.select_units(alive_indices)
                        st_srch = state.select_units(alive_indices)
                        os_srch = select_obs_v2_state(obs_state_pre, idx_dev, device=dev)  # type: ignore[arg-type]
                        m5_srch = m5_state_pre_for_fork.detach().index_select(idx_dev, dim=0).clone()
                        m5_srch.cached_edge_proj = None
                        prq_srch = prev_req.index_select(0, idx_dev)
                        pri_srch = prior_b.index_select(0, idx_dev)
                        dt_srch = dt_b.index_select(0, idx_dev)
                        em_prev_srch = (
                            elite_macro_prev.index_select(0, idx_dev) if elite_macro_prev is not None else None
                        )

                    # Build full t=0..k_sim-1 prefix tensors `(B_a, T_pre, ...)` on `dev` for exact belief-set weighting
                    full_act_dev = _concat_prefix_hist(hist_exec_act_dev, seg_exec_act_hist)
                    full_y_dev = _concat_prefix_hist(hist_true_obs_y_dev, seg_true_obs_y_hist)
                    full_v_dev = _concat_prefix_hist(hist_valid_cv_dev, seg_valid_cv_hist)
                    if int(full_act_dev.shape[1]) > 0:
                        if all_alive:
                            p_act_dev = full_act_dev
                            p_y_dev = full_y_dev
                            p_v_dev = full_v_dev
                        else:
                            idx_dev_p = alive_indices.to(device=dev, dtype=torch.long)
                            p_act_dev = full_act_dev.index_select(0, idx_dev_p)
                            p_y_dev = full_y_dev.index_select(0, idx_dev_p)
                            p_v_dev = full_v_dev.index_select(0, idx_dev_p)
                    else:
                        p_act_dev = torch.zeros((len(alive_list), 0, nmv), device=dev, dtype=torch.float32)
                        p_y_dev = torch.zeros((len(alive_list), 0, ncv), device=dev, dtype=torch.float32)
                        p_v_dev = torch.zeros((len(alive_list), 0, ncv), device=dev, dtype=torch.bool)

                    fork_tick_key = ti if seg_idx == 0 else k_sim
                    fork_seed = int(_mix_hash(tkt.search_seed, iter_idx, fork_tick_key, "fork_search") & 0x7FFFFFFF)
                    res = invoke_search_at_fork(
                        self.search_fn,
                        policy=policy,
                        value_head=value_head,
                        batch=b_srch,
                        sim_state=st_srch,
                        obs_state=os_srch,  # type: ignore[arg-type]
                        m5_state=m5_srch,
                        prev_req=prq_srch,
                        prior=pri_srch,
                        dt=dt_srch,
                        fork_tick=k_sim,
                        search_cfg=self.search_cfg,
                        unpaired_obs=unpaired_obs,
                        prefix_exec_actions=p_act_dev,
                        prefix_true_obs_y=p_y_dev,
                        prefix_valid_cv=p_v_dev,
                        bootstrap_weight=bw,
                        elite_macro_prev=em_prev_srch,
                        device=dev,
                        use_bf16=self.use_bf16,
                        seed=fork_seed,
                        guard_mode=cfg.guard_mode,
                        calm=ep_calm,
                        force_full_eval=fork_force_full_eval,
                    )
                    fork_res = res

                    # Carry elite macro warm-start to subsequent forks in this episode
                    em_out = res.elite_macro.detach().to(device=dev, dtype=torch.float32)
                    if elite_macro_prev is None or elite_macro_prev.shape[1:] != em_out.shape[1:]:
                        elite_macro_prev = torch.zeros((b, *em_out.shape[1:]), device=dev, dtype=torch.float32)
                    if all_alive:
                        elite_macro_prev = em_out.clone()
                    else:
                        elite_macro_prev[alive_indices.to(device=dev, dtype=torch.long)] = em_out

                    # Flush buffered GPU obs steps in ONE batched D2H transfer per fork anchor
                    _flush_pending_obs_to_cpu_ring(pending_obs_gpu, obs_v2_ring, max_pre_buf)
                    # Lazily transfer full prefix traces to CPU ONLY if at least one unit stores a snapshot!
                    p_act_cpu: Optional[torch.Tensor] = None
                    p_y_cpu: Optional[torch.Tensor] = None
                    p_v_cpu: Optional[torch.Tensor] = None

                    # Resolve exact long-horizon `init_m5_state` entering `obs_prefix[0]`
                    obs_slice_offset = 0
                    t_start = k_sim - len(obs_v2_ring)
                    init_m5_batch_cpu: Optional[M5State] = None
                    if use_disagree:
                        init_m5_batch_cpu, obs_slice_offset = lookup_m5_state_ring(
                            saved_m5_ring,
                            fork_tick=k_sim,
                            obs_ring_len=len(obs_v2_ring),
                        )
                    elif t_start > 0:
                        init_m5_batch_cpu = saved_m5_by_tick.get(t_start)
                        if init_m5_batch_cpu is not None and int(init_m5_batch_cpu.tick) != t_start:
                            raise RuntimeError(
                                f"Streaming M5State tick mismatch at fork_tick={k_sim}: "
                                f"expected init tick={t_start}, got {int(init_m5_batch_cpu.tick)}"
                            )

                    # Public write-authority mask at fork tick `t_f`
                    auth_fork_all, _ = compute_public_write_auth_and_clip(
                        obs,
                        torch.zeros((b, nmv), device=dev, dtype=torch.float32),
                        device=dev,
                        unbatched=False,
                        use_fp64=use_fp64_clip,
                    )
                    auth_fork_cpu = auth_fork_all.detach().to(device="cpu", dtype=torch.bool)
                    prior_cpu = prior_b.detach().to(device="cpu", dtype=torch.float32)
                    dt_vals = dt_b.detach().to(device="cpu", dtype=torch.float32).tolist()
                    prev_req_cpu = prev_req.detach().to(device="cpu", dtype=torch.float32)
                    obs_v2_fork_cpu = obs_v2_step_to_cpu(obs_v2)

                    obs_ring_list = list(obs_v2_ring)
                    if obs_slice_offset > 0:
                        obs_ring_list = obs_ring_list[obs_slice_offset:]
                    full_seq_batch_cpu = stack_obs_v2_steps(obs_ring_list + [obs_v2_fork_cpu], dim=1)
                    sim_state_cpu: Optional[SimState] = None
                    obs_state_pre_cpu: Optional[ObsV2State] = None

                    cand_t0_cpu = res.cand_actions_t0.detach().to(device="cpu", dtype=torch.float32)
                    cand_w_cpu = res.cand_weights.detach().to(device="cpu", dtype=torch.float32)
                    conf_vals = res.sample_confidence.detach().to(device="cpu", dtype=torch.float32).tolist()
                    tval_vals = res.target_value.detach().to(device="cpu", dtype=torch.float32).tolist()
                    elite_cpu = res.elite_macro.detach().to(device="cpu", dtype=torch.float32)
                    orig_q_list = res.orig_q.detach().to(device="cpu", dtype=torch.float32).tolist()
                    best_q_list = res.best_q.detach().to(device="cpu", dtype=torch.float32).tolist()
                    improv_list = res.improvement_over_orig.detach().to(device="cpu", dtype=torch.float32).tolist()
                    bent_list = res.belief_entropy.detach().to(device="cpu", dtype=torch.float32).tolist()
                    top2_margin_list = compute_top2_margin_rel(
                        res, orig_scale_floor=float(cfg.orig_scale_floor)
                    )
                    res_cand_surv = getattr(res, "cand_survived", None)
                    res_best_idx = getattr(res, "best_idx", None)
                    n_alive_cur = len(alive_list)
                    if (
                        isinstance(res_cand_surv, torch.Tensor)
                        and isinstance(res_best_idx, torch.Tensor)
                        and res_cand_surv.ndim == 2
                        and int(res_cand_surv.shape[0]) == n_alive_cur
                        and int(res_best_idx.numel()) == n_alive_cur
                    ):
                        cs_cpu_f = res_cand_surv.detach().to(device="cpu", dtype=torch.bool)
                        bi_cpu_f = res_best_idx.detach().to(device="cpu", dtype=torch.long).reshape(n_alive_cur)
                        k_cs_f = int(cs_cpu_f.shape[1])
                        bi_safe_f = bi_cpu_f.clamp(0, max(0, k_cs_f - 1))
                        best_surv_list = [
                            bool(cs_cpu_f[j, int(bi_safe_f[j].item())].item()) for j in range(n_alive_cur)
                        ]
                    else:
                        best_surv_list = [True] * n_alive_cur

                    res_stats = getattr(res, "stats", None) or {}
                    h_eff_vals.append(float(res_stats.get("h_roll_eff", h_roll_ep)))
                    if "persist_midpoint_revised_frac" in res_stats:
                        persist_mid_rev_vals.append(float(res_stats["persist_midpoint_revised_frac"]))
                    if "revise_trigger_frac" in res_stats:
                        revise_trig_vals.append(float(res_stats["revise_trigger_frac"]))
                    if "revise_win_frac" in res_stats:
                        revise_win_vals.append(float(res_stats["revise_win_frac"]))
                    if "wakeup_trigger_frac" in res_stats:
                        wakeup_trig_vals.append(float(res_stats["wakeup_trigger_frac"]))
                    if "wakeup_win_frac" in res_stats:
                        wakeup_win_vals.append(float(res_stats["wakeup_win_frac"]))
                    if "wakeup_mag_mean" in res_stats and float(res_stats["wakeup_mag_mean"]) > 0.0:
                        wakeup_mag_vals.append(float(res_stats["wakeup_mag_mean"]))
                    cw_counts_f = res_stats.get("cand_win_counts_by_kind")
                    if isinstance(cw_counts_f, Mapping):
                        for k_nm, k_cnt_v in cw_counts_f.items():
                            iv_k = int(k_cnt_v)
                            if iv_k > 0:
                                ep_cand_win_counts[str(k_nm)] = ep_cand_win_counts.get(str(k_nm), 0) + iv_k
                    else:
                        cw_rates_f = res_stats.get("cand_win_by_kind")
                        if isinstance(cw_rates_f, Mapping):
                            n_al_f = len(alive_list)
                            for k_nm, k_rate_v in cw_rates_f.items():
                                iv_k = int(round(float(k_rate_v) * float(n_al_f)))
                                if iv_k > 0:
                                    ep_cand_win_counts[str(k_nm)] = ep_cand_win_counts.get(str(k_nm), 0) + iv_k

                    # Optional dense winner chunk outputs (ONE batched D2H transfer per fork anchor!)
                    res_ca = getattr(res, "chunk_actions", None)
                    res_cam = getattr(res, "chunk_auth_mask", None)
                    res_cvt = getattr(res, "chunk_value_targets", None)
                    res_cvm = getattr(res, "chunk_valid_mask", None)
                    res_cobs = getattr(res, "chunk_obs_v2", None)
                    has_res_chunks = res_ca is not None and res_cvm is not None
                    ca_cpu = res_ca.detach().to(device="cpu", dtype=torch.float32) if has_res_chunks else None
                    cam_cpu = (
                        res_cam.detach().to(device="cpu", dtype=torch.bool)
                        if (has_res_chunks and res_cam is not None)
                        else None
                    )
                    cvt_cpu = (
                        res_cvt.detach().to(device="cpu", dtype=torch.float32)
                        if (has_res_chunks and res_cvt is not None)
                        else None
                    )
                    cvm_cpu = res_cvm.detach().to(device="cpu", dtype=torch.bool) if has_res_chunks else None
                    cobs_seq_cpu = (
                        obs_v2_step_to_cpu(stack_obs_v2_steps(res_cobs, dim=1))
                        if (has_res_chunks and res_cobs is not None and len(res_cobs) > 0)
                        else None
                    )

                    # Optional V4.3 same-prefix contradictory readback counterfactual (`Branch R`)
                    res_ra = getattr(res, "rev_actions", None)
                    res_ram = getattr(res, "rev_auth_mask", None)
                    res_rvm = getattr(res, "rev_valid_mask", None)
                    res_robs = getattr(res, "rev_obs_v2", None)
                    res_rtau = getattr(res, "rev_shock_tau", None)
                    res_rkind = getattr(res, "rev_shock_kind", None)
                    res_rconf = getattr(res, "rev_confidence", None)
                    has_res_rev = (
                        res_ra is not None
                        and res_rvm is not None
                        and res_robs is not None
                        and len(res_robs) > 0
                        and res_rtau is not None
                        and res_rconf is not None
                    )
                    ra_cpu = res_ra.detach().to(device="cpu", dtype=torch.float32) if has_res_rev else None
                    ram_cpu = (
                        res_ram.detach().to(device="cpu", dtype=torch.bool)
                        if (has_res_rev and res_ram is not None)
                        else None
                    )
                    rvm_cpu = res_rvm.detach().to(device="cpu", dtype=torch.bool) if has_res_rev else None
                    rtau_list = res_rtau.detach().to(device="cpu", dtype=torch.long).tolist() if has_res_rev else None
                    rkind_list = (
                        res_rkind.detach().to(device="cpu", dtype=torch.long).tolist()
                        if (has_res_rev and res_rkind is not None)
                        else None
                    )
                    rconf_list = res_rconf.detach().to(device="cpu", dtype=torch.float32).tolist() if has_res_rev else None
                    robs_seq_cpu = obs_v2_step_to_cpu(stack_obs_v2_steps(res_robs, dim=1)) if has_res_rev else None

                    for loc_i, orig_u in enumerate(alive_list):
                        o_q = float(orig_q_list[loc_i])
                        b_q = float(best_q_list[loc_i])
                        imp = float(improv_list[loc_i])
                        b_ent = float(bent_list[loc_i])
                        if math.isfinite(o_q):
                            orig_q_vals.append(o_q)
                        if math.isfinite(b_q):
                            best_q_vals.append(b_q)
                        if math.isfinite(imp):
                            improv_vals.append(imp)
                            if imp > 0.0:
                                win_cnt += 1
                        if math.isfinite(b_ent):
                            belief_ent_vals.append(b_ent)
                        fork_tick_vals.append(float(k_sim))
                        total_searched += 1

                        r_src_i = (
                            str(fork_root_sources[loc_i])
                            if loc_i < len(fork_root_sources)
                            else ROOT_SOURCE_FIXED
                        )
                        d_sc_i = (
                            float(fork_disagree_scores[loc_i])
                            if loc_i < len(fork_disagree_scores)
                            else 0.0
                        )
                        if r_src_i == ROOT_SOURCE_DISAGREEMENT:
                            n_root_disagree += 1
                        elif r_src_i == ROOT_SOURCE_RANDOM_FLOOR:
                            n_root_rand_floor += 1
                        elif r_src_i == ROOT_SOURCE_FALLBACK:
                            n_root_fallback += 1
                        if use_disagree and math.isfinite(d_sc_i):
                            disagree_score_vals.append(d_sc_i)

                        store_snap = (
                            float(cfg.reanalyze_store_frac) > 0.0
                            and _u64_float(_mix_hash(cfg.seed, iter_idx, fork_tick_key, orig_u, "store_snap"))
                            < float(cfg.reanalyze_store_frac)
                        )
                        pb_u: Optional[ProcessBatch] = None
                        ss_u: Optional[SimState] = None
                        os_u: Optional[ObsV2State] = None
                        item_is_pre_frozen = False
                        if store_snap:
                            if batch_cpu_cache is None:
                                batch_cpu_cache = batch.to("cpu")
                            if sim_state_cpu is None:
                                sim_state_cpu = state.to("cpu")
                            if obs_state_pre_cpu is None and obs_state_pre is not None:
                                obs_state_pre_cpu = obs_v2_state_to(obs_state_pre, "cpu")
                            pb_u_raw = batch_cpu_cache.select_units([orig_u])
                            ss_u = sim_state_cpu.select_units([orig_u])
                            os_u = (
                                select_obs_v2_state(obs_state_pre_cpu, orig_u, device="cpu")
                                if obs_state_pre_cpu is not None
                                else None
                            )
                            n_snapshots_stored += 1
                            if can_pre_freeze_snapshot(
                                pb_u_raw,
                                k_sim,
                                wired=is_wired,
                                prior_mode=tkt.prior_mode,
                                unpaired_obs=unpaired_obs,
                                prior=prior_cpu[orig_u],
                            ):
                                pb_u = pre_freeze_snapshot_batch(pb_u_raw, k_sim)
                                item_is_pre_frozen = True
                                item_p_act = empty_p_act_cpu
                                item_p_y = empty_p_y_cpu
                                item_p_v = empty_p_v_cpu
                            else:
                                pb_u = pb_u_raw
                                if p_act_cpu is None:
                                    p_act_cpu = p_act_dev.detach().to(device="cpu", dtype=torch.float32)
                                    p_y_cpu = p_y_dev.detach().to(device="cpu", dtype=torch.float32)
                                    p_v_cpu = p_v_dev.detach().to(device="cpu", dtype=torch.bool)
                                assert p_act_cpu is not None and p_y_cpu is not None and p_v_cpu is not None
                                item_p_act = p_act_cpu[loc_i].clone()
                                item_p_y = p_y_cpu[loc_i].clone()
                                item_p_v = p_v_cpu[loc_i].clone()
                        else:
                            item_p_act = empty_p_act_cpu
                            item_p_y = empty_p_y_cpu
                            item_p_v = empty_p_v_cpu

                        u_full_seq_cpu = select_obs_v2_step(full_seq_batch_cpu, orig_u, device="cpu")
                        u_obs_prefix, u_obs_fork = split_obs_v2_full_seq(u_full_seq_cpu)
                        init_m5_u = (
                            select_m5_state_unit_cpu(init_m5_batch_cpu, orig_u)
                            if init_m5_batch_cpu is not None
                            else None
                        )

                        u_chunk_obs: Optional[ObsV2Step] = None
                        u_chunk_act: Optional[torch.Tensor] = None
                        u_chunk_auth: Optional[torch.Tensor] = None
                        u_chunk_val: Optional[torch.Tensor] = None
                        u_chunk_valid: Optional[torch.Tensor] = None
                        u_chunk_len = 1
                        if has_res_chunks and ca_cpu is not None and cvm_cpu is not None:
                            m_i = max(1, int(cvm_cpu[loc_i].sum().item()))
                            if (
                                m_i > 1
                                and cobs_seq_cpu is not None
                                and int(cobs_seq_cpu.cv_feat.shape[1]) >= (m_i - 1)
                            ):
                                u_chunk_len = m_i
                                u_chunk_obs = _slice_obs_v2_time(
                                    select_obs_v2_step(cobs_seq_cpu, loc_i, device="cpu"),
                                    0,
                                    m_i - 1,
                                    contiguous=True,
                                )
                                u_chunk_act = ca_cpu[loc_i, :m_i].clone()
                                u_chunk_auth = cam_cpu[loc_i, :m_i].clone() if cam_cpu is not None else None
                                u_chunk_val = cvt_cpu[loc_i, :m_i].clone() if cvt_cpu is not None else None
                                u_chunk_valid = cvm_cpu[loc_i, :m_i].clone()
                        chunk_len_vals.append(float(u_chunk_len))

                        u_rev_obs: Optional[ObsV2Step] = None
                        u_rev_act: Optional[torch.Tensor] = None
                        u_rev_auth: Optional[torch.Tensor] = None
                        u_rev_tau = 0
                        u_rev_kind = 0
                        u_rev_conf = 0.0
                        if (
                            has_res_rev
                            and ra_cpu is not None
                            and rvm_cpu is not None
                            and rtau_list is not None
                            and rconf_list is not None
                            and robs_seq_cpu is not None
                        ):
                            r_tau_i = int(rtau_list[loc_i])
                            r_conf_i = float(rconf_list[loc_i])
                            m_r_i = int(rvm_cpu[loc_i].sum().item())
                            obs_r_len_i = r_tau_i + m_r_i - 1
                            if (
                                r_tau_i >= 1
                                and r_conf_i > 0.0
                                and m_r_i >= 1
                                and int(robs_seq_cpu.cv_feat.shape[1]) >= obs_r_len_i
                            ):
                                u_rev_obs = _slice_obs_v2_time(
                                    select_obs_v2_step(robs_seq_cpu, loc_i, device="cpu"),
                                    0,
                                    obs_r_len_i,
                                    contiguous=True,
                                )
                                u_rev_act = ra_cpu[loc_i, :m_r_i].clone()
                                u_rev_auth = ram_cpu[loc_i, :m_r_i].clone() if ram_cpu is not None else None
                                u_rev_tau = r_tau_i
                                u_rev_kind = int(rkind_list[loc_i]) if rkind_list is not None else 0
                                u_rev_conf = r_conf_i

                        item = SearchReplayItem(
                            obs_prefix=u_obs_prefix,
                            obs_v2_at_fork=u_obs_fork,
                            prefix_exec_actions=item_p_act,
                            prefix_true_obs_y=item_p_y,
                            prefix_valid_cv=item_p_v,
                            prior=prior_cpu[orig_u].clone(),
                            dt=float(dt_vals[orig_u]),
                            auth_mask=auth_fork_cpu[orig_u].clone(),
                            cand_actions_t0=cand_t0_cpu[loc_i].clone(),
                            cand_weights=cand_w_cpu[loc_i].clone(),
                            sample_confidence=float(conf_vals[loc_i]),
                            target_value=float(tval_vals[loc_i]),
                            elite_macro=elite_cpu[loc_i].clone(),
                            orig_q=o_q,
                            best_q=b_q,
                            improvement_over_orig=imp,
                            plant_batch_unit=pb_u,
                            sim_state_unit=ss_u,
                            obs_state_unit=os_u,
                            prev_req_unit=prev_req_cpu[orig_u].clone(),
                            init_m5_state=init_m5_u,
                            fork_tick=int(k_sim),
                            unpaired_obs=unpaired_obs,
                            domain=tkt.domain,
                            family=tkt.family,
                            family_tag=tkt.family,
                            shape=tkt.shape,
                            prior_mode=tkt.prior_mode,
                            created_iter=int(iter_idx) + 1,
                            reanalyzed_iter=int(iter_idx) + 1,
                            wired=is_wired,
                            quiet=ep_calm,
                            guard_mode=cfg.guard_mode,
                            chunk_obs_v2=u_chunk_obs,
                            chunk_actions=u_chunk_act,
                            chunk_auth_mask=u_chunk_auth,
                            chunk_value_targets=u_chunk_val,
                            chunk_valid_mask=u_chunk_valid,
                            chunk_len=u_chunk_len,
                            rev_obs_v2=u_rev_obs,
                            rev_actions=u_rev_act,
                            rev_auth_mask=u_rev_auth,
                            rev_shock_tau=u_rev_tau,
                            rev_shock_kind=u_rev_kind,
                            rev_confidence=u_rev_conf,
                            is_pre_frozen=item_is_pre_frozen,
                            top2_margin_rel=float(top2_margin_list[loc_i]) if loc_i < len(top2_margin_list) else 1.0,
                            best_survived=bool(best_surv_list[loc_i]),
                            root_source=r_src_i,
                            disagree_score=d_sc_i,
                            copy_obs=False,
                        )
                        self.replay_buffer.add(item)
                        fresh_items.append(item)
                        n_items_added += 1

                    if (not use_disagree) and t_start > 0 and t_start in needed_m5_refcounts:
                        needed_m5_refcounts[t_start] -= 1
                        if needed_m5_refcounts[t_start] <= 0:
                            needed_m5_refcounts.pop(t_start, None)
                            saved_m5_by_tick.pop(t_start, None)

                # Advance episode under frozen current policy (or search-guided persistent shift when active)
                if precomputed_step_act is not None:
                    mu_f, m5_state = precomputed_step_act
                else:
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu, _log_std, m5_state = policy.step_act(
                            obs_v2, prior_b, dt_b, m5_state, lazy_hist_ring=lazy_hr
                        )
                    mu_f = torch.nan_to_num(mu.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                if use_guided and did_fork_tick and fork_res is not None and int(alive_indices.numel()) > 0:
                    ba_dev = fork_res.best_action.detach().to(device=dev, dtype=torch.float32)
                    if all_alive:
                        guided_shift = ba_dev - mu_f
                        guided_age.zero_()
                    else:
                        idx_g = alive_indices.to(device=dev, dtype=torch.long)
                        guided_shift[idx_g] = ba_dev - mu_f.index_select(0, idx_g)
                        guided_age[idx_g] = 0
                if use_guided:
                    active_g = guided_age < shift_len_ep
                    decay_g = torch.where(
                        active_g,
                        torch.pow(
                            torch.full((b,), shift_rho, device=dev, dtype=torch.float32),
                            guided_age.clamp(0, shift_len_ep).to(dtype=torch.float32),
                        ),
                        torch.zeros((b,), device=dev, dtype=torch.float32),
                    )
                    cmd_raw = (mu_f + decay_g[:, None] * guided_shift).clamp(-1.0, 1.0)
                    guided_age = guided_age + 1
                else:
                    cmd_raw = mu_f
                alive_pre_sim = ~stopped
                alive_pre_dev = alive_pre_sim.to(device=dev, dtype=torch.float32)

                auth_mask, clipped_req = compute_public_write_auth_and_clip(
                    obs, cmd_raw, device=dev, unbatched=False, use_fp64=use_fp64_clip
                )
                exec_act = (clipped_req if is_wired else (cmd_raw * auth_mask.float())) * alive_pre_dev[:, None]

                state, out = hflash_step(
                    batch,
                    state,
                    exec_act.to(device=sim_dev, dtype=batch.dtype),
                    k_sim,
                    guard_mode=cfg.guard_mode,
                    calm=ep_calm,
                    unpermute=True,
                )

                fail_k = out.fail | (~torch.isfinite(out.loss))
                trip_k = out.trip
                stopped_next = stopped | fail_k | trip_k
                ever_tripped = ever_tripped | trip_k
                ever_failed = ever_failed | fail_k

                live_after = ~stopped_next
                raw_op_k = torch.where(
                    live_after,
                    out.loss.float().nan_to_num(0.0, 0.0, 0.0).clamp(0.0, L_FAIL),
                    torch.zeros_like(out.loss, dtype=torch.float32),
                )
                raw_op_sum_t = raw_op_sum_t + (raw_op_k * alive_pre_sim.float()).to(torch.float64).sum()
                live_step_cnt_t = live_step_cnt_t + alive_pre_sim.to(torch.long).sum()

                pending_obs_gpu.append(obs_v2)
                seg_exec_act_hist.append(exec_act.detach().to(device=dev, dtype=torch.float32))
                seg_true_obs_y_hist.append(obs["cv_value"].detach().to(device=dev, dtype=torch.float32))
                cv_dv_t = obs.get("cv_is_dv")
                non_dv_t = (
                    (cv_dv_t.detach().to(device=dev) <= 0.5)
                    if isinstance(cv_dv_t, torch.Tensor)
                    else torch.ones((b, ncv), device=dev, dtype=torch.bool)
                )
                valid_cv_t = (
                    (obs["cv_known"].detach().to(device=dev) > 0.5)
                    & (obs["cv_mask"].detach().to(device=dev) > 0.5)
                    & non_dv_t
                )
                seg_valid_cv_hist.append(valid_cv_t.to(dtype=torch.bool))

                if use_disagree and root_scorer is not None:
                    root_scorer.observe_tick(obs_v2, obs_raw=obs)

                obs_state = obs_state_next
                prev_req = clipped_req * alive_pre_dev[:, None]
                stopped = stopped_next

            # 3. Park streaming episode slot cleanly on CPU (0 MiB GPU VRAM) if more segments remain & alive
            if use_stream_pool and (seg_idx < target_segments - 1) and bool((~stopped).any().item()):
                _flush_pending_obs_to_cpu_ring(pending_obs_gpu, obs_v2_ring, max_pre_buf)
                hist_act_cpu = (
                    _concat_prefix_hist(hist_exec_act_dev, seg_exec_act_hist)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
                hist_y_cpu = (
                    _concat_prefix_hist(hist_true_obs_y_dev, seg_true_obs_y_hist)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
                hist_v_cpu = (
                    _concat_prefix_hist(hist_valid_cv_dev, seg_valid_cv_hist)
                    .detach()
                    .to(device="cpu", dtype=torch.bool)
                    .contiguous()
                )
                batch_park_cpu = batch_cpu_cache if batch_cpu_cache is not None else batch.to("cpu")
                self._stream_pool[slot_idx] = _StreamingEpisodeSlot(
                    ticket=tkt,
                    wo_meta=wo_meta,
                    batch=batch_park_cpu,
                    state=state.to("cpu"),
                    obs_state=obs_v2_state_to(obs_state, "cpu"),
                    m5_state=m5_state_to_cpu(m5_state, clone=True),
                    prev_req=prev_req.detach().to(device="cpu", dtype=torch.float32).clone(),
                    prior_b=prior_b.detach().to(device="cpu", dtype=torch.float32).clone(),
                    dt_b=dt_b.detach().to(device="cpu", dtype=torch.float32).clone(),
                    obs_v2_ring=obs_v2_ring,
                    saved_m5_by_tick=saved_m5_by_tick,
                    needed_m5_refcounts=needed_m5_refcounts,
                    seg_anchors=seg_anchors,
                    hist_exec_act_cpu=hist_act_cpu,
                    hist_true_obs_y_cpu=hist_y_cpu,
                    hist_valid_cv_cpu=hist_v_cpu,
                    stopped=stopped.detach().to(device="cpu", dtype=torch.bool).clone(),
                    ever_tripped=ever_tripped.detach().to(device="cpu", dtype=torch.bool).clone(),
                    ever_failed=ever_failed.detach().to(device="cpu", dtype=torch.bool).clone(),
                    elite_macro_prev=(
                        elite_macro_prev.detach().to(device="cpu", dtype=torch.float32).clone()
                        if elite_macro_prev is not None
                        else None
                    ),
                    guided_shift=guided_shift.detach().to(device="cpu", dtype=torch.float32).clone(),
                    guided_age=guided_age.detach().to(device="cpu", dtype=torch.long).clone(),
                    k_offset=int(k_offset + ep_steps),
                    seg_idx=int(seg_idx + 1),
                    target_segments=int(target_segments),
                    h_roll_ep=int(h_roll_ep),
                    quiet=bool(ep_calm),
                    n_forks_ep=int(n_forks_ep),
                    saved_m5_ring=(saved_m5_ring if use_disagree else None),
                    last_fork_tick_cpu=(
                        root_scorer.last_fork_tick.detach().to(device="cpu", dtype=torch.long).clone()
                        if (use_disagree and root_scorer is not None and root_scorer.last_fork_tick is not None)
                        else None
                    ),
                    prev_err_abs_cpu=(
                        root_scorer.prev_err_abs.detach().to(device="cpu", dtype=torch.float32).clone()
                        if (use_disagree and root_scorer is not None and root_scorer.prev_err_abs is not None)
                        else None
                    ),
                    prev_auth_mask_cpu=(
                        root_scorer.prev_auth_mask.detach().to(device="cpu", dtype=torch.bool).clone()
                        if (use_disagree and root_scorer is not None and root_scorer.prev_auth_mask is not None)
                        else None
                    ),
                )
        finally:
            if use_ema_collect and (self.ema_policy is not self.wrapper.policy):
                self.ema_policy.eval()
            else:
                policy.train(was_training)

        self._last_fresh_items = fresh_items
        ep_summary_vals = (
            torch.stack(
                (
                    raw_op_sum_t,
                    live_step_cnt_t.to(torch.float64),
                    ever_tripped.to(torch.float64).mean(),
                    ever_failed.to(torch.float64).mean(),
                )
            )
            .detach()
            .cpu()
            .tolist()
        )
        raw_op_sum = float(ep_summary_vals[0])
        live_step_cnt = int(round(ep_summary_vals[1]))
        mean_raw_op = raw_op_sum / float(max(1, live_step_cnt))
        trip_rate = float(ep_summary_vals[2])
        fail_rate = float(ep_summary_vals[3])
        mean_orig_q = sum(orig_q_vals) / float(len(orig_q_vals)) if orig_q_vals else 0.0
        mean_best_q = sum(best_q_vals) / float(len(best_q_vals)) if best_q_vals else 0.0
        mean_improv = sum(improv_vals) / float(len(improv_vals)) if improv_vals else 0.0
        search_improv_pct = 100.0 * mean_improv / max(abs(mean_orig_q), 1e-4)
        search_win_rate = float(win_cnt) / float(max(1, total_searched))
        mean_belief_ent = sum(belief_ent_vals) / float(len(belief_ent_vals)) if belief_ent_vals else 0.0
        mean_fork_tick = (
            sum(fork_tick_vals) / float(len(fork_tick_vals)) if fork_tick_vals else float(k_offset)
        )
        h_roll_eff_mean = sum(h_eff_vals) / float(len(h_eff_vals)) if h_eff_vals else float(h_roll_ep)
        mean_chunk_len = sum(chunk_len_vals) / float(len(chunk_len_vals)) if chunk_len_vals else 1.0
        persist_mid_rev_mean = (
            sum(persist_mid_rev_vals) / float(len(persist_mid_rev_vals)) if persist_mid_rev_vals else 0.0
        )
        revise_trig_mean = sum(revise_trig_vals) / float(len(revise_trig_vals)) if revise_trig_vals else 0.0
        revise_win_mean = sum(revise_win_vals) / float(len(revise_win_vals)) if revise_win_vals else 0.0
        wakeup_trig_mean = sum(wakeup_trig_vals) / float(len(wakeup_trig_vals)) if wakeup_trig_vals else 0.0
        wakeup_win_mean = sum(wakeup_win_vals) / float(len(wakeup_win_vals)) if wakeup_win_vals else 0.0
        wakeup_mag_mean = sum(wakeup_mag_vals) / float(len(wakeup_mag_vals)) if wakeup_mag_vals else 0.0
        long_slots_frac = float(self._long_slots_opened) / float(max(1, self._total_slots_opened))
        late_improv_mean = float(mean_improv) if seg_idx >= 1 else 0.0
        n_roots_denom = float(max(1, n_items_added))
        root_frac_disagreement = float(n_root_disagree) / n_roots_denom if n_items_added > 0 else 0.0
        root_frac_random_floor = float(n_root_rand_floor) / n_roots_denom if n_items_added > 0 else 0.0
        root_frac_fallback = float(n_root_fallback) / n_roots_denom if n_items_added > 0 else 0.0
        mean_disagree_score = (
            sum(disagree_score_vals) / float(len(disagree_score_vals)) if disagree_score_vals else 0.0
        )

        _update_search_coverage_ledger(self.ledger, tkt, wo_meta, cand_win_counts=ep_cand_win_counts)

        out_dict: dict[str, Any] = {
            "ticket": tkt,
            "wo_meta": wo_meta,
            "domain": tkt.domain,
            "family": tkt.family,
            "family_tag": tkt.family,
            "shape": tkt.shape,
            "prior": tkt.prior_mode,
            "wired": bool(wo_meta.get("wired", is_wired)),
            "quiet": bool(ep_calm),
            "seg_idx": int(seg_idx),
            "target_segments": int(target_segments),
            "stream_slot": int(slot_idx),
            "mean_fork_tick": float(mean_fork_tick),
            "h_roll_eff": float(h_roll_eff_mean),
            "mean_chunk_len": float(mean_chunk_len),
            "persist_midpoint_revised_frac": float(persist_mid_rev_mean),
            "revise_trigger_frac": float(revise_trig_mean),
            "revise_win_frac": float(revise_win_mean),
            "wakeup_trigger_frac": float(wakeup_trig_mean),
            "wakeup_win_frac": float(wakeup_win_mean),
            "wakeup_mag_mean": float(wakeup_mag_mean),
            "long_slots_frac": float(long_slots_frac),
            "pure_student_rollout": bool(pure_student_rollout),
            "late_improv_mean": float(late_improv_mean),
            "mean_raw_op": mean_raw_op,
            "trip_rate": trip_rate,
            "fail_rate": fail_rate,
            "search_orig_q": mean_orig_q,
            "search_best_q": mean_best_q,
            "search_improv": mean_improv,
            "search_improv_pct": search_improv_pct,
            "search_win_rate": search_win_rate,
            "belief_entropy": mean_belief_ent,
            "bootstrap_w": bw,
            "n_forks_added": n_items_added,
            "n_snapshots_stored": n_snapshots_stored,
            "root_frac_disagreement": float(root_frac_disagreement),
            "root_frac_random_floor": float(root_frac_random_floor),
            "root_frac_fallback": float(root_frac_fallback),
            "mean_disagree_score": float(mean_disagree_score),
        }
        if return_end_state:
            out_dict["end_state"] = state.to("cpu")
            out_dict["end_obs_state"] = obs_v2_state_to(obs_state, "cpu")
            out_dict["end_m5_state"] = m5_state_to_cpu(m5_state, clone=True)
        return out_dict

    # ------------------------------------------------------------------
    # Phase 2: Unified Improvement-Weighted Self-Distillation Update
    # ------------------------------------------------------------------
    def _sample_distill_batch(self, completed_step: int) -> dict[tuple[int, int], list[SearchReplayItem]]:
        """Sample one shape-grouped distillation batch with optional `fresh_mix_frac` current-iter mix."""
        cfg = self.cfg
        bsz = int(cfg.distill_batch_size)
        f_frac = float(getattr(cfg, "fresh_mix_frac", 0.0))
        fresh = self._last_fresh_items
        if f_frac <= 0.0 or not fresh or len(self.replay_buffer) == 0:
            return self.replay_buffer.sample_grouped_by_shape(
                bsz, rng=self._py_rng, current_iter=completed_step
            )

        n_fresh_target = min(len(fresh), max(1, int(round(f_frac * float(bsz)))))
        if n_fresh_target >= len(fresh):
            chosen_fresh = list(fresh)
        else:
            chosen_fresh = self._py_rng.sample(fresh, n_fresh_target)
        fresh_ids = {it.item_id for it in chosen_fresh}
        n_buf_req = max(0, bsz - len(chosen_fresh))

        grouped: dict[tuple[int, int], list[SearchReplayItem]] = {}
        for it in chosen_fresh:
            grouped.setdefault(it.shape_key, []).append(it)

        if n_buf_req > 0:
            buf_grp = self.replay_buffer.sample_grouped_by_shape(
                n_buf_req,
                rng=self._py_rng,
                current_iter=completed_step,
                exclude_ids=fresh_ids,
            )
            n_got = 0
            for sk, items_sk in buf_grp.items():
                grouped.setdefault(sk, []).extend(items_sk)
                n_got += len(items_sk)
            rem_need = n_buf_req - n_got
            if rem_need > 0 and len(fresh) > len(chosen_fresh):
                rem_fresh = [it for it in fresh if it.item_id not in fresh_ids]
                extra = rem_fresh if len(rem_fresh) <= rem_need else self._py_rng.sample(rem_fresh, rem_need)
                for it in extra:
                    grouped.setdefault(it.shape_key, []).append(it)
        return grouped

    def distill_update(
        self,
        batch_items: Union[Sequence[SearchReplayItem], Mapping[tuple[int, int], Sequence[SearchReplayItem]]],
        *,
        step_optimizer: bool = True,
        update_ema: Optional[bool] = None,
        current_iter: Optional[int] = None,
    ) -> dict[str, float]:
        """Run one unified improvement-weighted distillation + TwoHot value + EMA anchor update.

        Supports:
          - Legacy `"mixture"`, V4 zero-cancellation `"best"`, and `"expected_target"` modes.
          - Dense closed-loop winner trajectory chunks (`chunk_len >= 1`) with normalized temporal
            weights `omega_tau = 0.92^tau` so `M=1`, `M=8`, and `M=12` share exact gradient scale.
          - Smooth `policy_age_decay` attenuating stale un-reanalyzed policy targets while training
            `value_head` at full weight across all valid chunk ticks.
          - 5x faster tail-only EMA trust-region anchor starting from detached `st_after_warmup`.
        """
        if isinstance(batch_items, Mapping):
            shape_groups: dict[tuple[int, int], list[SearchReplayItem]] = {
                k: list(v) for k, v in batch_items.items() if len(v) > 0
            }
        else:
            shape_groups = {}
            for it in batch_items:
                shape_groups.setdefault(it.shape_key, []).append(it)

        all_items = [it for grp in shape_groups.values() for it in grp]
        total_n = len(all_items)
        if total_n == 0:
            return {
                "distill_loss": 0.0,
                "policy_loss": 0.0,
                "loss_pi_root": 0.0,
                "loss_pi_persist": 0.0,
                "loss_pi_revise": 0.0,
                "loss_pi_wakeup": 0.0,
                "revise_frac": 0.0,
                "wakeup_frac": 0.0,
                "val_twohot_ce": 0.0,
                "ema_loss": 0.0,
                "grad_norm": 0.0,
                "active_conf_frac": 0.0,
                "stepped": 0.0,
            }

        cfg = self.cfg
        dev = self.device
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")
        target_mode = str(getattr(cfg, "distill_target_mode", "mixture"))
        use_age_decay = float(getattr(cfg, "policy_age_half_life", 0.0)) > 0.0
        use_pr_distill = bool(getattr(cfg, "persist_revise_distill", False))
        lambda_revise = float(getattr(cfg, "lambda_revise", 0.40))
        persist_omega = float(getattr(cfg, "persist_omega_decay", 0.85))

        # Global denominators across all shape groups for exact gradient invariance
        total_conf = 0.0
        total_rev_conf = 0.0
        total_rev_items = 0
        total_wake_items = 0
        total_has_auth = 0
        active_conf_n = 0
        age_decay_by_obj: dict[int, float] = {}
        for it in all_items:
            if (
                it.chunk_actions is not None
                and it.chunk_len > 1
                and it.chunk_auth_mask is not None
                and it.chunk_valid_mask is not None
            ):
                m_c = min(int(it.chunk_len), int(it.chunk_auth_mask.shape[0]), int(it.chunk_valid_mask.shape[0]))
                has_a = bool((it.chunk_auth_mask[:m_c].any(dim=-1) & it.chunk_valid_mask[:m_c]).any().item())
            else:
                has_a = bool(it.auth_mask.any().item())
            if use_age_decay:
                age_i = self.replay_buffer.item_policy_age(it, current_iter=current_iter)
                decay_i = float(self.replay_buffer.policy_age_decay(age_i))
            else:
                decay_i = 1.0
            age_decay_by_obj[id(it)] = decay_i
            if has_a:
                total_has_auth += 1
                c_val = max(0.0, float(it.sample_confidence)) * decay_i
                total_conf += c_val
                if c_val > 0.0:
                    active_conf_n += 1
            if use_pr_distill and it.has_revise_branch:
                r_auth_ok = (
                    bool(it.rev_auth_mask.any().item())
                    if it.rev_auth_mask is not None
                    else bool(it.auth_mask.any().item())
                )
                if r_auth_ok:
                    total_rev_items += 1
                    total_rev_conf += max(0.0, float(it.rev_confidence)) * decay_i
                    if it.is_wakeup_branch:
                        total_wake_items += 1

        self.wrapper.policy.train()
        value_head = getattr(self.wrapper, "value_head", None)
        want_val = (value_head is not None) and (float(cfg.w_val) > 0.0)
        if value_head is not None:
            value_head.train()
        self.ema_policy.eval()

        self.optimizer.zero_grad(set_to_none=True)

        acc_total_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_pi_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_pi_root_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_pi_persist_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_pi_revise_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_pi_wakeup_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_val_t = torch.zeros((), device=dev, dtype=torch.float64)
        acc_ema_t = torch.zeros((), device=dev, dtype=torch.float64)
        any_grad_term = False

        need_ema = float(cfg.beta_ema) > 0.0 and total_has_auth > 0 and total_conf > 1e-8

        if use_pr_distill:
            rev_denom_global = max(total_conf, total_rev_conf, 1e-6)
            for _shape_key, grp_items in shape_groups.items():
                pr_groups: list[PairedPersistReviseGroup] = forward_items_paired_persist_revise(
                    self.wrapper.policy,
                    grp_items,
                    device=dev,
                    use_bf16=self.use_bf16,
                    prefix_grad_len=int(cfg.prefix_grad_len),
                    value_head=value_head,
                    compute_value=want_val,
                )

                for pg in pr_groups:
                    ord_items = [grp_items[i] for i in pg.idxs]
                    mu_root = pg.mu_root                  # (B_g, M) FP32 with grad!
                    mu_p_tail = pg.mu_p_tail              # (B_g, max_t_p, M) or None
                    mu_r_tail = pg.mu_r_tail              # (N_rev, max_t_r, M) or None
                    b_g, nmv = mu_root.shape
                    m_p_g = 1 + int(pg.max_t_p)

                    # Assemble Branch P targets on CPU once, then ONE H2D transfer per subgroup
                    tgt_act_cpu = torch.zeros((b_g, m_p_g, nmv), dtype=torch.float32)
                    tgt_auth_cpu = torch.zeros((b_g, m_p_g, nmv), dtype=torch.float32)
                    tgt_valid_cpu = torch.zeros((b_g, m_p_g), dtype=torch.bool)
                    tgt_val_cpu = torch.zeros((b_g, m_p_g), dtype=torch.float32)
                    conf_list: list[float] = []
                    decay_list: list[float] = []

                    if target_mode == "mixture":
                        k_max = max(int(it.cand_actions_t0.shape[0]) for it in ord_items)
                        cand_act_cpu: Optional[torch.Tensor] = torch.zeros((b_g, k_max, nmv), dtype=torch.float32)
                        cand_w_cpu: Optional[torch.Tensor] = torch.zeros((b_g, k_max), dtype=torch.float32)
                    else:
                        cand_act_cpu = None
                        cand_w_cpu = None

                    sub_has_active_conf = False
                    for row_i, it in enumerate(ord_items):
                        c_i = max(0.0, float(it.sample_confidence))
                        d_i = float(age_decay_by_obj.get(id(it), 1.0))
                        conf_list.append(c_i)
                        decay_list.append(d_i)

                        if cand_act_cpu is not None and cand_w_cpu is not None:
                            ki = int(it.cand_actions_t0.shape[0])
                            cand_act_cpu[row_i, :ki] = it.cand_actions_t0
                            cand_w_cpu[row_i, :ki] = it.cand_weights

                        if target_mode == "expected_target":
                            w_sum = it.cand_weights.sum().clamp_min(1e-12)
                            a0_tgt = ((it.cand_weights / w_sum)[:, None] * it.cand_actions_t0).sum(dim=0)
                        elif it.chunk_actions is not None and int(it.chunk_actions.shape[0]) >= 1:
                            a0_tgt = it.chunk_actions[0]
                        else:
                            best_k = int(it.cand_weights.argmax().item())
                            a0_tgt = it.cand_actions_t0[best_k]

                        if it.chunk_actions is not None and it.chunk_len > 1 and m_p_g > 1:
                            m_i = min(m_p_g, int(it.chunk_len), int(it.chunk_actions.shape[0]))
                            tgt_act_cpu[row_i, :m_i] = it.chunk_actions[:m_i]
                            if target_mode == "expected_target":
                                tgt_act_cpu[row_i, 0] = a0_tgt
                            if it.chunk_auth_mask is not None and int(it.chunk_auth_mask.shape[0]) >= m_i:
                                tgt_auth_cpu[row_i, :m_i] = it.chunk_auth_mask[:m_i].float()
                            else:
                                tgt_auth_cpu[row_i, :m_i] = it.auth_mask[None, :].expand(m_i, nmv).float()
                            if it.chunk_valid_mask is not None and int(it.chunk_valid_mask.shape[0]) >= m_i:
                                tgt_valid_cpu[row_i, :m_i] = it.chunk_valid_mask[:m_i]
                            else:
                                tgt_valid_cpu[row_i, :m_i] = True
                            if it.chunk_value_targets is not None and int(it.chunk_value_targets.shape[0]) >= m_i:
                                tgt_val_cpu[row_i, :m_i] = it.chunk_value_targets[:m_i]
                            else:
                                tgt_val_cpu[row_i, :m_i] = float(it.target_value)
                        else:
                            tgt_act_cpu[row_i, 0] = a0_tgt
                            tgt_auth_cpu[row_i, 0] = it.auth_mask.float()
                            tgt_valid_cpu[row_i, 0] = True
                            tgt_val_cpu[row_i, 0] = float(it.target_value)

                        if c_i * d_i > 0.0 and bool(
                            (tgt_auth_cpu[row_i].sum(dim=-1) > 0.5).logical_and(tgt_valid_cpu[row_i]).any().item()
                        ):
                            sub_has_active_conf = True

                    tgt_act = tgt_act_cpu.to(device=dev, dtype=torch.float32)
                    tgt_auth = tgt_auth_cpu.to(device=dev, dtype=torch.float32)
                    tgt_valid = tgt_valid_cpu.to(device=dev, dtype=torch.bool)
                    tgt_val = tgt_val_cpu.to(device=dev, dtype=torch.float32)
                    conf_t = torch.tensor(conf_list, device=dev, dtype=torch.float32)
                    decay_t = torch.tensor(decay_list, device=dev, dtype=torch.float32)

                    auth_denom_bm = tgt_auth.sum(dim=-1).clamp_min(1.0)
                    has_auth_bm = tgt_auth.sum(dim=-1) > 0.5
                    tick_active_p = tgt_valid & has_auth_bm
                    has_auth_root = tick_active_p[:, 0]
                    has_auth_tail = (
                        tick_active_p[:, 1:].any(dim=-1)
                        if m_p_g > 1
                        else torch.zeros((b_g,), device=dev, dtype=torch.bool)
                    )
                    has_auth_any = tick_active_p.any(dim=-1).to(dtype=torch.float32)
                    eff_conf = conf_t * decay_t * has_auth_any

                    # Balance L_root & L_persist cleanly: (0.50, 0.50) when M_P > 1; (1.0, 0.0) when M_P == 1
                    w_root = torch.where(
                        has_auth_root,
                        torch.where(has_auth_tail, torch.full_like(eff_conf, 0.50), torch.ones_like(eff_conf)),
                        torch.zeros_like(eff_conf),
                    )
                    w_persist = torch.where(
                        has_auth_tail,
                        torch.where(has_auth_root, torch.full_like(eff_conf, 0.50), torch.ones_like(eff_conf)),
                        torch.zeros_like(eff_conf),
                    )

                    loss_pi_root_sub: Optional[torch.Tensor] = None
                    loss_pi_persist_sub: Optional[torch.Tensor] = None
                    loss_pi_revise_sub: Optional[torch.Tensor] = None

                    # 1a. Root tau = 0 (soft top-K "mixture" with calm_hold_zero_mixture, or best/expected)
                    if total_conf > 1e-8 and sub_has_active_conf:
                        if target_mode == "mixture":
                            assert cand_act_cpu is not None and cand_w_cpu is not None
                            cand_act = cand_act_cpu.to(device=dev, dtype=torch.float32)
                            cand_w = cand_w_cpu.to(device=dev, dtype=torch.float32)
                            mu0_exp = mu_root.unsqueeze(1).expand_as(cand_act)
                            elem_h0 = F.smooth_l1_loss(
                                mu0_exp, cand_act, reduction="none", beta=float(cfg.huber_beta)
                            )
                            d_bk0 = (elem_h0 * tgt_auth[:, 0:1, :]).sum(dim=-1) / auth_denom_bm[:, 0:1]
                            d_0 = (cand_w * d_bk0).sum(dim=-1)
                        else:
                            elem_h0 = F.smooth_l1_loss(
                                mu_root, tgt_act[:, 0, :], reduction="none", beta=float(cfg.huber_beta)
                            )
                            d_0 = (elem_h0 * tgt_auth[:, 0, :]).sum(dim=-1) / auth_denom_bm[:, 0]
                        loss_pi_root_sub = (eff_conf * w_root * d_0).sum() / max(total_conf, 1e-6)
                        acc_pi_root_t = acc_pi_root_t + loss_pi_root_sub.detach().to(torch.float64)
                        acc_pi_t = acc_pi_t + loss_pi_root_sub.detach().to(torch.float64)

                        # 1b. Verified Persist Tail tau = 1 .. M_P - 1 (weighted by omega_tau = 0.85^tau * eff_conf)
                        if m_p_g > 1 and mu_p_tail is not None and bool(has_auth_tail.any().item()):
                            omega_p = torch.pow(
                                torch.full((m_p_g - 1,), persist_omega, device=dev, dtype=torch.float32),
                                torch.arange(1, m_p_g, device=dev, dtype=torch.float32),
                            )
                            w_p_raw = omega_p[None, :] * tick_active_p[:, 1:].to(dtype=torch.float32)
                            w_p_norm = w_p_raw / w_p_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                            elem_p = F.smooth_l1_loss(
                                mu_p_tail, tgt_act[:, 1:, :], reduction="none", beta=float(cfg.huber_beta)
                            )
                            d_p_tail = (elem_p * tgt_auth[:, 1:, :]).sum(dim=-1) / auth_denom_bm[:, 1:]
                            per_item_p = (w_p_norm * d_p_tail).sum(dim=-1)
                            loss_pi_persist_sub = (eff_conf * w_persist * per_item_p).sum() / max(total_conf, 1e-6)
                            acc_pi_persist_t = acc_pi_persist_t + loss_pi_persist_sub.detach().to(torch.float64)
                            acc_pi_t = acc_pi_t + loss_pi_persist_sub.detach().to(torch.float64)

                    # 1c. Contrastive Revise Tail tau = tau_s .. tau_s + M_R_tail - 1
                    #     STRICTLY masked to ticks >= rev_shock_tau where readback surprise is causally visible!
                    if (
                        mu_r_tail is not None
                        and len(pg.has_rev_idx) > 0
                        and lambda_revise > 0.0
                        and total_rev_conf > 1e-8
                    ):
                        n_r = len(pg.has_rev_idx)
                        max_t_r = int(pg.max_t_r)
                        rev_act_cpu = torch.zeros((n_r, max_t_r, nmv), dtype=torch.float32)
                        rev_auth_cpu = torch.zeros((n_r, max_t_r, nmv), dtype=torch.float32)
                        rev_valid_cpu = torch.zeros((n_r, max_t_r), dtype=torch.bool)
                        rev_conf_list: list[float] = []
                        rev_decay_list: list[float] = []

                        for r_pos, row_i in enumerate(pg.has_rev_idx):
                            it_r = ord_items[row_i]
                            assert it_r.rev_actions is not None
                            tau_s_i = int(it_r.rev_shock_tau)
                            start_t = max(0, tau_s_i - 1)
                            m_r_i = min(int(it_r.rev_actions.shape[0]), max(0, max_t_r - start_t))
                            if m_r_i > 0:
                                rev_act_cpu[r_pos, start_t : start_t + m_r_i] = it_r.rev_actions[:m_r_i]
                                if it_r.rev_auth_mask is not None and int(it_r.rev_auth_mask.shape[0]) >= m_r_i:
                                    rev_auth_cpu[r_pos, start_t : start_t + m_r_i] = it_r.rev_auth_mask[:m_r_i].float()
                                else:
                                    rev_auth_cpu[r_pos, start_t : start_t + m_r_i] = (
                                        it_r.auth_mask[None, :].expand(m_r_i, nmv).float()
                                    )
                                rev_valid_cpu[r_pos, start_t : start_t + m_r_i] = True
                            rev_conf_list.append(max(0.0, float(it_r.rev_confidence)))
                            rev_decay_list.append(float(age_decay_by_obj.get(id(it_r), 1.0)))

                        rev_act = rev_act_cpu.to(device=dev, dtype=torch.float32)
                        rev_auth = rev_auth_cpu.to(device=dev, dtype=torch.float32)
                        rev_valid = rev_valid_cpu.to(device=dev, dtype=torch.bool)
                        rev_conf_t = torch.tensor(rev_conf_list, device=dev, dtype=torch.float32)
                        rev_decay_t = torch.tensor(rev_decay_list, device=dev, dtype=torch.float32)

                        rev_auth_denom = rev_auth.sum(dim=-1).clamp_min(1.0)
                        rev_tick_active = rev_valid & (rev_auth.sum(dim=-1) > 0.5)
                        has_rev_auth = rev_tick_active.any(dim=-1).to(dtype=torch.float32)
                        if bool(rev_tick_active.any().item()):
                            elem_r = F.smooth_l1_loss(
                                mu_r_tail, rev_act, reduction="none", beta=float(cfg.huber_beta)
                            )
                            d_r = (elem_r * rev_auth).sum(dim=-1) / rev_auth_denom
                            rev_f = rev_tick_active.to(dtype=torch.float32)
                            per_item_rev = (d_r * rev_f).sum(dim=-1) / rev_f.sum(dim=-1).clamp_min(1.0)
                            eff_rev_w = rev_conf_t * rev_decay_t * has_rev_auth
                            loss_pi_revise_sub = lambda_revise * (eff_rev_w * per_item_rev).sum() / rev_denom_global
                            acc_pi_revise_t = acc_pi_revise_t + loss_pi_revise_sub.detach().to(torch.float64)
                            acc_pi_t = acc_pi_t + loss_pi_revise_sub.detach().to(torch.float64)
                            wake_flags_sub = [bool(ord_items[row_i].is_wakeup_branch) for row_i in pg.has_rev_idx]
                            if any(wake_flags_sub):
                                wake_mask_t = torch.tensor(wake_flags_sub, device=dev, dtype=torch.float32)
                                wake_contrib = (
                                    lambda_revise * (eff_rev_w * per_item_rev * wake_mask_t).sum() / rev_denom_global
                                )
                                acc_pi_wakeup_t = acc_pi_wakeup_t + wake_contrib.detach().to(torch.float64)

                    # 2. Tail-Only EMA Trust-Region Anchor on Branch P (starts directly at tau = 0 when `st_before_t0` available!)
                    loss_ema_sub: Optional[torch.Tensor] = None
                    if need_ema:
                        mu_p_all = (
                            torch.cat((mu_root.unsqueeze(1), mu_p_tail), dim=1)
                            if (m_p_g > 1 and mu_p_tail is not None)
                            else mu_root.unsqueeze(1)
                        )
                        if pg.st_before_t0 is not None:
                            obs_root_1 = _slice_obs_v2_time(pg.obs_pre_root, pg.g_len, pg.g_len + 1)
                            obs_ema_p = (
                                _cat_obs_v2_time((obs_root_1, pg.obs_p_tail))
                                if pg.obs_p_tail is not None
                                else obs_root_1
                            )
                            ema_init_st = pg.st_before_t0.detach()
                        else:
                            obs_ema_p = (
                                _cat_obs_v2_time((pg.obs_pre_root, pg.obs_p_tail))
                                if pg.obs_p_tail is not None
                                else pg.obs_pre_root
                            )
                            ema_init_st = pg.st_after_warmup.detach()
                        with torch.no_grad():
                            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                mu_ema_seq, _ls_ema, _end_ema = self.ema_policy.forward_sequence(
                                    obs_ema_p,
                                    pg.prior,
                                    pg.dt,
                                    init_state=ema_init_st,
                                )
                            mu_ema_p = mu_ema_seq[:, -m_p_g:].float()
                        omega_ema = torch.pow(
                            torch.full((m_p_g,), persist_omega, device=dev, dtype=torch.float32),
                            torch.arange(m_p_g, device=dev, dtype=torch.float32),
                        )
                        w_ema_raw = omega_ema[None, :] * tick_active_p.to(dtype=torch.float32)
                        w_ema_norm = w_ema_raw / w_ema_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        ema_sq_bm = ((mu_p_all - mu_ema_p.detach()).pow(2) * tgt_auth).sum(dim=-1) / auth_denom_bm
                        ema_per_item = (w_ema_norm * ema_sq_bm).sum(dim=-1)
                        loss_ema_sub = (ema_per_item * has_auth_any).sum() / float(max(1, total_has_auth))
                        acc_ema_t = acc_ema_t + loss_ema_sub.detach().to(torch.float64)

                    # 3. Dense DreamerV3 Symlog TwoHot Value Loss across Branch P ticks
                    loss_v_sub: Optional[torch.Tensor] = None
                    if want_val and value_head is not None and pg.val_logits_p is not None:
                        lv_bm = value_head.loss(pg.val_logits_p, tgt_val, reduction="none")
                        valid_f = tgt_valid.to(dtype=torch.float32)
                        lv_per_item = (lv_bm * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
                        loss_v_sub = lv_per_item.sum() / float(max(1, total_n))
                        acc_val_t = acc_val_t + loss_v_sub.detach().to(torch.float64)

                    terms: list[torch.Tensor] = []
                    if loss_pi_root_sub is not None:
                        terms.append(loss_pi_root_sub)
                    if loss_pi_persist_sub is not None:
                        terms.append(loss_pi_persist_sub)
                    if loss_pi_revise_sub is not None:
                        terms.append(loss_pi_revise_sub)
                    if loss_v_sub is not None:
                        terms.append(float(cfg.w_val) * loss_v_sub)
                    if loss_ema_sub is not None:
                        terms.append(float(cfg.beta_ema) * loss_ema_sub)

                    if terms:
                        sub_total = terms[0]
                        for t_extra in terms[1:]:
                            sub_total = sub_total + t_extra
                        acc_total_t = acc_total_t + sub_total.detach().to(torch.float64)
                        if sub_total.requires_grad:
                            sub_total.backward()
                            any_grad_term = True
        else:
            for _shape_key, grp_items in shape_groups.items():
                chunk_groups: list[ChunkForwardGroup] = forward_items_chunk_with_prefix_grad(
                    self.wrapper.policy,
                    grp_items,
                    device=dev,
                    use_bf16=self.use_bf16,
                    prefix_grad_len=int(cfg.prefix_grad_len),
                    value_head=value_head,
                    compute_value=want_val,
                )

                for cg in chunk_groups:
                    ord_items = [grp_items[i] for i in cg.idxs]
                    mu_chunk = cg.mu_chunk  # (B_g, M_g, M) FP32 with grad!
                    b_g, m_g, nmv = mu_chunk.shape

                    # Assemble chunk targets on CPU once, then ONE H2D transfer per subgroup
                    tgt_act_cpu = torch.zeros((b_g, m_g, nmv), dtype=torch.float32)
                    tgt_auth_cpu = torch.zeros((b_g, m_g, nmv), dtype=torch.float32)
                    tgt_valid_cpu = torch.zeros((b_g, m_g), dtype=torch.bool)
                    tgt_val_cpu = torch.zeros((b_g, m_g), dtype=torch.float32)
                    conf_list = []
                    decay_list = []

                    if target_mode == "mixture":
                        k_max = max(int(it.cand_actions_t0.shape[0]) for it in ord_items)
                        cand_act_cpu = torch.zeros((b_g, k_max, nmv), dtype=torch.float32)
                        cand_w_cpu = torch.zeros((b_g, k_max), dtype=torch.float32)
                    else:
                        cand_act_cpu = None
                        cand_w_cpu = None

                    sub_has_active_conf = False
                    for row_i, it in enumerate(ord_items):
                        c_i = max(0.0, float(it.sample_confidence))
                        d_i = float(age_decay_by_obj.get(id(it), 1.0))
                        conf_list.append(c_i)
                        decay_list.append(d_i)

                        if cand_act_cpu is not None and cand_w_cpu is not None:
                            ki = int(it.cand_actions_t0.shape[0])
                            cand_act_cpu[row_i, :ki] = it.cand_actions_t0
                            cand_w_cpu[row_i, :ki] = it.cand_weights

                        if target_mode == "expected_target":
                            w_sum = it.cand_weights.sum().clamp_min(1e-12)
                            a0_tgt = ((it.cand_weights / w_sum)[:, None] * it.cand_actions_t0).sum(dim=0)
                        else:
                            if it.chunk_actions is not None and int(it.chunk_actions.shape[0]) >= 1:
                                a0_tgt = it.chunk_actions[0]
                            else:
                                best_k = int(it.cand_weights.argmax().item())
                                a0_tgt = it.cand_actions_t0[best_k]

                        if it.chunk_actions is not None and it.chunk_len > 1 and m_g > 1:
                            m_i = min(m_g, int(it.chunk_len), int(it.chunk_actions.shape[0]))
                            tgt_act_cpu[row_i, :m_i] = it.chunk_actions[:m_i]
                            if target_mode == "expected_target":
                                tgt_act_cpu[row_i, 0] = a0_tgt
                            if it.chunk_auth_mask is not None and int(it.chunk_auth_mask.shape[0]) >= m_i:
                                tgt_auth_cpu[row_i, :m_i] = it.chunk_auth_mask[:m_i].float()
                            else:
                                tgt_auth_cpu[row_i, :m_i] = it.auth_mask[None, :].expand(m_i, nmv).float()
                            if it.chunk_valid_mask is not None and int(it.chunk_valid_mask.shape[0]) >= m_i:
                                tgt_valid_cpu[row_i, :m_i] = it.chunk_valid_mask[:m_i]
                            else:
                                tgt_valid_cpu[row_i, :m_i] = True
                            if it.chunk_value_targets is not None and int(it.chunk_value_targets.shape[0]) >= m_i:
                                tgt_val_cpu[row_i, :m_i] = it.chunk_value_targets[:m_i]
                            else:
                                tgt_val_cpu[row_i, :m_i] = float(it.target_value)
                        else:
                            tgt_act_cpu[row_i, 0] = a0_tgt
                            tgt_auth_cpu[row_i, 0] = it.auth_mask.float()
                            tgt_valid_cpu[row_i, 0] = True
                            tgt_val_cpu[row_i, 0] = float(it.target_value)

                        if c_i * d_i > 0.0 and bool(
                            (tgt_auth_cpu[row_i].sum(dim=-1) > 0.5).logical_and(tgt_valid_cpu[row_i]).any().item()
                        ):
                            sub_has_active_conf = True

                    tgt_act = tgt_act_cpu.to(device=dev, dtype=torch.float32)
                    tgt_auth = tgt_auth_cpu.to(device=dev, dtype=torch.float32)
                    tgt_valid = tgt_valid_cpu.to(device=dev, dtype=torch.bool)
                    tgt_val = tgt_val_cpu.to(device=dev, dtype=torch.float32)
                    conf_t = torch.tensor(conf_list, device=dev, dtype=torch.float32)
                    decay_t = torch.tensor(decay_list, device=dev, dtype=torch.float32)

                    auth_denom_bm = tgt_auth.sum(dim=-1).clamp_min(1.0)  # (B_g, M_g)
                    has_auth_bm = tgt_auth.sum(dim=-1) > 0.5  # (B_g, M_g)
                    tick_active = tgt_valid & has_auth_bm  # (B_g, M_g)
                    has_auth_any = tick_active.any(dim=-1).to(dtype=torch.float32)  # (B_g,)
                    eff_conf = conf_t * decay_t * has_auth_any  # (B_g,)

                    # Normalized temporal chunk weights omega_tau = chunk_omega_decay^tau (identical scale for M=1 & M>1!)
                    if m_g == 1:
                        w_tau_norm = tick_active.to(dtype=torch.float32)
                    else:
                        omega_base = float(getattr(cfg, "chunk_omega_decay", 0.92))
                        omega_tau = torch.pow(
                            torch.full((m_g,), omega_base, device=dev, dtype=torch.float32),
                            torch.arange(m_g, device=dev, dtype=torch.float32),
                        )
                        w_tau_raw = omega_tau[None, :] * tick_active.to(dtype=torch.float32)
                        w_tau_norm = w_tau_raw / w_tau_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

                    # 1. Unified Policy Loss (FP32 SmoothL1): "best" / "expected_target" / legacy "mixture"
                    loss_pi_sub: Optional[torch.Tensor] = None
                    if total_conf > 1e-8 and sub_has_active_conf:
                        if target_mode == "mixture":
                            assert cand_act_cpu is not None and cand_w_cpu is not None
                            cand_act = cand_act_cpu.to(device=dev, dtype=torch.float32)
                            cand_w = cand_w_cpu.to(device=dev, dtype=torch.float32)
                            mu0_exp = mu_chunk[:, 0, :].unsqueeze(1).expand_as(cand_act)
                            elem_h0 = F.smooth_l1_loss(
                                mu0_exp, cand_act, reduction="none", beta=float(cfg.huber_beta)
                            )
                            d_bk0 = (elem_h0 * tgt_auth[:, 0:1, :]).sum(dim=-1) / auth_denom_bm[:, 0:1]
                            d_0 = (cand_w * d_bk0).sum(dim=-1)  # (B_g,)
                            if m_g == 1:
                                per_item_pi = d_0
                            else:
                                elem_h_rest = F.smooth_l1_loss(
                                    mu_chunk[:, 1:, :],
                                    tgt_act[:, 1:, :],
                                    reduction="none",
                                    beta=float(cfg.huber_beta),
                                )
                                d_rest = (elem_h_rest * tgt_auth[:, 1:, :]).sum(dim=-1) / auth_denom_bm[:, 1:]
                                d_bm = torch.cat((d_0.unsqueeze(1), d_rest), dim=1)
                                per_item_pi = (w_tau_norm * d_bm).sum(dim=-1)
                        else:
                            elem_huber = F.smooth_l1_loss(
                                mu_chunk, tgt_act, reduction="none", beta=float(cfg.huber_beta)
                            )
                            d_bm = (elem_huber * tgt_auth).sum(dim=-1) / auth_denom_bm  # (B_g, M_g)
                            per_item_pi = (w_tau_norm * d_bm).sum(dim=-1)  # (B_g,)
                        loss_pi_sub = (eff_conf * per_item_pi).sum() / max(total_conf, 1e-6)
                        acc_pi_t = acc_pi_t + loss_pi_sub.detach().to(torch.float64)
                        acc_pi_root_t = acc_pi_root_t + loss_pi_sub.detach().to(torch.float64)

                    # 2. 5x Faster Tail-Only EMA Trust-Region Anchor (starts from detached `st_after_warmup`!)
                    loss_ema_sub = None
                    if need_ema:
                        with torch.no_grad():
                            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                mu_ema_seq, _ls_ema, _end_ema = self.ema_policy.forward_sequence(
                                    cg.obs_tail,
                                    cg.prior,
                                    cg.dt,
                                    init_state=cg.st_after_warmup.detach(),
                                )
                            mu_ema_chunk = mu_ema_seq[:, -m_g:].float()
                        ema_sq_bm = ((mu_chunk - mu_ema_chunk.detach()).pow(2) * tgt_auth).sum(dim=-1) / auth_denom_bm
                        ema_per_item = (w_tau_norm * ema_sq_bm).sum(dim=-1)
                        loss_ema_sub = (ema_per_item * has_auth_any).sum() / float(max(1, total_has_auth))
                        acc_ema_t = acc_ema_t + loss_ema_sub.detach().to(torch.float64)

                    # 3. Dense DreamerV3 Symlog TwoHot Value Loss across ALL valid chunk ticks (FP32)
                    loss_v_sub = None
                    if want_val and value_head is not None and cg.val_logits_chunk is not None:
                        lv_bm = value_head.loss(cg.val_logits_chunk, tgt_val, reduction="none")  # (B_g, M_g)
                        valid_f = tgt_valid.to(dtype=torch.float32)
                        lv_per_item = (lv_bm * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
                        loss_v_sub = lv_per_item.sum() / float(max(1, total_n))
                        acc_val_t = acc_val_t + loss_v_sub.detach().to(torch.float64)

                    # Combine active loss terms strictly in FP32
                    terms = []
                    if loss_pi_sub is not None:
                        terms.append(loss_pi_sub)
                    if loss_v_sub is not None:
                        terms.append(float(cfg.w_val) * loss_v_sub)
                    if loss_ema_sub is not None:
                        terms.append(float(cfg.beta_ema) * loss_ema_sub)

                    if terms:
                        sub_total = terms[0]
                        for t_extra in terms[1:]:
                            sub_total = sub_total + t_extra
                        acc_total_t = acc_total_t + sub_total.detach().to(torch.float64)
                        if sub_total.requires_grad:
                            sub_total.backward()
                            any_grad_term = True

        acc_vals = (
            torch.stack(
                (
                    acc_total_t,
                    acc_pi_t,
                    acc_pi_root_t,
                    acc_pi_persist_t,
                    acc_pi_revise_t,
                    acc_pi_wakeup_t,
                    acc_val_t,
                    acc_ema_t,
                )
            )
            .detach()
            .cpu()
            .tolist()
        )
        acc_total = float(acc_vals[0])
        acc_pi = float(acc_vals[1])
        acc_pi_root = float(acc_vals[2])
        acc_pi_persist = float(acc_vals[3])
        acc_pi_revise = float(acc_vals[4])
        acc_pi_wakeup = float(acc_vals[5])
        acc_val = float(acc_vals[6])
        acc_ema = float(acc_vals[7])

        trainable = self._trainable_params()
        params_with_grad = [p for p in trainable if p.grad is not None]
        grad_norm_f = 0.0
        stepped = 0.0
        do_ema = (not bool(getattr(cfg, "ema_step_per_iter", False))) if update_ema is None else bool(update_ema)

        if any_grad_term and params_with_grad:
            if step_optimizer:
                gn_t = torch.nn.utils.clip_grad_norm_(params_with_grad, float(cfg.grad_clip))
                grad_norm_f = float(gn_t.item()) if isinstance(gn_t, torch.Tensor) else float(gn_t)
                if math.isfinite(grad_norm_f) and grad_norm_f > 0.0 and math.isfinite(acc_total):
                    self.optimizer.step()
                    if do_ema:
                        _call_update_ema(self.wrapper, float(cfg.ema_tau))
                    stepped = 1.0
                self.optimizer.zero_grad(set_to_none=True)
            else:
                grad_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params_with_grad)
                grad_norm_f = math.sqrt(grad_sq)
        elif step_optimizer:
            self.optimizer.zero_grad(set_to_none=True)

        if want_val and math.isfinite(acc_val) and acc_val > 0.0:
            self._recent_val_ce = 0.8 * self._recent_val_ce + 0.2 * acc_val

        return {
            "distill_loss": float(acc_total),
            "policy_loss": float(acc_pi),
            "loss_pi_root": float(acc_pi_root),
            "loss_pi_persist": float(acc_pi_persist),
            "loss_pi_revise": float(acc_pi_revise),
            "loss_pi_wakeup": float(acc_pi_wakeup),
            "revise_frac": float(total_rev_items) / float(max(1, total_n)),
            "wakeup_frac": float(total_wake_items) / float(max(1, total_n)),
            "val_twohot_ce": float(acc_val),
            "ema_loss": float(acc_ema),
            "grad_norm": float(grad_norm_f),
            "active_conf_frac": float(active_conf_n) / float(max(1, total_n)),
            "stepped": stepped,
        }

    # ------------------------------------------------------------------
    # Phase 3: Periodic / Targeted Reanalyze
    # ------------------------------------------------------------------
    @property
    def effective_reanalyze_every(self) -> int:
        base = int(self.cfg.reanalyze_every)
        if base <= 0 or (not bool(getattr(self.cfg, "reanalyze_adaptive_cadence", False))):
            return base
        lvl = max(0, min(2, int(self._reanalyze_cadence_level)))
        if lvl == 0:
            return base
        if lvl == 1:
            return max(1, int(1.6 * base))
        return max(1, int(2.4 * base))

    def _update_reanalyze_cadence(self, change_rate: float) -> None:
        if not bool(getattr(self.cfg, "reanalyze_adaptive_cadence", False)):
            return
        rate = float(change_rate)
        if not math.isfinite(rate):
            return
        if rate >= 0.25:
            self._reanalyze_cadence_level = 0
            self._reanalyze_low_change_streak = 0
        elif rate < 0.10:
            self._reanalyze_low_change_streak += 1
            if self._reanalyze_low_change_streak >= 3:
                self._reanalyze_cadence_level = min(2, self._reanalyze_cadence_level + 1)
                self._reanalyze_low_change_streak = 0
        else:
            self._reanalyze_low_change_streak = 0

    def maybe_reanalyze(self, completed_step: int) -> ReanalyzeResult:
        cfg = self.cfg
        base_every = int(cfg.reanalyze_every)
        eff_every = self.effective_reanalyze_every
        if base_every <= 0 or len(self.replay_buffer) == 0:
            return ReanalyzeResult(reanalyze_effective_every=eff_every)

        if bool(getattr(cfg, "reanalyze_adaptive_cadence", False)):
            if self._last_reanalyze_step > 0:
                due = (int(completed_step) - int(self._last_reanalyze_step)) >= eff_every
            else:
                due = (int(completed_step) > 0) and (int(completed_step) % eff_every == 0)
        else:
            due = (int(completed_step) % base_every) == 0
        if not due:
            return ReanalyzeResult(reanalyze_effective_every=eff_every)

        bw = _call_bootstrap_weight(self.wrapper, self._recent_val_ce, float(cfg.max_bootstrap_weight))
        re_seed = int(_mix_hash(cfg.seed, completed_step, "reanalyze") & 0x7FFFFFFF)
        use_ema_collect = bool(getattr(cfg, "collect_with_ema", False))
        re_policy = self.ema_policy if use_ema_collect else self.wrapper.policy
        val_head = getattr(self.wrapper, "value_head", None)

        if bool(getattr(cfg, "targeted_reanalyze", False)):
            sel = self.replay_buffer.select_targeted_for_reanalyze(
                int(cfg.reanalyze_batch_size),
                current_iter=completed_step,
                policy=re_policy,
                value_head=val_head,
                device=self.device,
                min_age=int(cfg.reanalyze_min_age),
                audit_frac=float(getattr(cfg, "reanalyze_audit_frac", 0.20)),
                use_bf16=self.use_bf16,
                rng=re_seed,
            )
            if not sel.selected_items:
                if use_ema_collect and (self.ema_policy is not self.wrapper.policy):
                    self.ema_policy.eval()
                return ReanalyzeResult(reanalyze_effective_every=eff_every)
            res_re = self.replay_buffer.reanalyze_items(
                sel.selected_items,
                policy=re_policy,
                value_head=val_head,
                search_fn=self.search_fn,
                search_cfg=self.search_cfg,
                device=self.device,
                seed=re_seed,
                current_iter=completed_step,
                bootstrap_weight=bw,
                use_bf16=self.use_bf16,
                cached_m5_states=sel.cached_m5_states,
                item_roles=sel.item_roles,
            )
        else:
            stale_groups = self.replay_buffer.select_for_reanalyze(
                int(cfg.reanalyze_batch_size),
                current_iter=completed_step,
                min_age=int(cfg.reanalyze_min_age),
            )
            if not stale_groups:
                return ReanalyzeResult(reanalyze_effective_every=eff_every)
            res_re = self.replay_buffer.reanalyze_items(
                stale_groups,
                policy=re_policy,
                value_head=val_head,
                search_fn=self.search_fn,
                search_cfg=self.search_cfg,
                device=self.device,
                seed=re_seed,
                current_iter=completed_step,
                bootstrap_weight=bw,
                use_bf16=self.use_bf16,
            )

        if use_ema_collect and (self.ema_policy is not self.wrapper.policy):
            self.ema_policy.eval()

        if int(res_re["reanalyze_n"]) > 0:
            self._last_reanalyze_step = int(completed_step)
            if bool(getattr(cfg, "reanalyze_adaptive_cadence", False)):
                rate_for_cadence = (
                    float(res_re["reanalyze_tgt_change_rate"])
                    if int(res_re["reanalyze_tgt_n"]) > 0
                    else float(res_re["reanalyze_change_rate"])
                )
                self._update_reanalyze_cadence(rate_for_cadence)
        res_re["reanalyze_effective_every"] = int(self.effective_reanalyze_every)
        return res_re

    # ------------------------------------------------------------------
    # Main Training Loop
    # ------------------------------------------------------------------
    def train(self) -> dict[str, Any]:
        """Run full Sampled-MuZero Fork Search + Self-Distillation training loop."""
        cfg = self.cfg
        resume_path = self._resolve_resume_path()
        if resume_path is None:
            if self.metrics_path.is_file():
                self.metrics_path.unlink()
            if self.eval_history_path.is_file():
                self.eval_history_path.unlink()

        self._write_config_json()
        if resume_path is not None:
            self.load_checkpoint(resume_path)

        target_end = int(cfg.iters)
        if cfg.stop_after is not None:
            target_end = min(target_end, self.start_step + int(cfg.stop_after))

        prefetcher = SearchBatchPrefetcher(
            workers=int(cfg.env_workers),
            max_prefetch=int(cfg.env_prefetch),
            steps=_episode_control_horizon(cfg),
        )

        t_run_start = time.perf_counter()
        last_row: dict[str, Any] = {}
        last_dev_eval: Optional[dict[str, Any]] = None
        last_full720_eval: Optional[dict[str, Any]] = None
        use_stream_pool = int(cfg.stream_segments) > 1
        prefetched_up_to = int(self._next_episode_ticket_idx) if use_stream_pool else int(self.start_step)

        try:
            if prefetcher.workers > 0:
                max_init_pre = min(target_end - self.start_step, prefetcher.max_prefetch)
                for _ in range(max(0, max_init_pre)):
                    prefetcher.submit(sample_search_ticket(prefetched_up_to, cfg))
                    prefetched_up_to += 1

            for iter_idx in range(self.start_step, target_end):
                t_step0 = time.perf_counter()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)

                if prefetcher.workers > 0:
                    rem_iters = target_end - iter_idx
                    cur_tkt_base = int(self._next_episode_ticket_idx) if use_stream_pool else int(iter_idx)
                    while (
                        len(prefetcher._pending) < prefetcher.max_prefetch
                        and (prefetched_up_to - cur_tkt_base) < rem_iters
                    ):
                        prefetcher.submit(sample_search_ticket(prefetched_up_to, cfg))
                        prefetched_up_to += 1

                cur_lr = _cosine_lr(
                    iter_idx,
                    int(cfg.iters),
                    float(cfg.lr),
                    float(cfg.lr_min_ratio),
                    float(cfg.warmup_frac),
                )
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                t_gpu0 = time.perf_counter()
                tkt_in = None if use_stream_pool else sample_search_ticket(iter_idx, cfg)
                col = self.collect_search_step(iter_idx, ticket=tkt_in, prefetcher=prefetcher)
                tkt = col["ticket"]
                completed_step = iter_idx + 1

                # Run K off-policy shape-grouped distillation updates
                n_upd = max(1, int(cfg.distill_updates))
                upd_rows: list[dict[str, float]] = []
                if len(self.replay_buffer) > 0:
                    for _ in range(n_upd):
                        sampled_groups = self._sample_distill_batch(completed_step)
                        upd_rows.append(
                            self.distill_update(
                                sampled_groups,
                                step_optimizer=True,
                                current_iter=completed_step,
                            )
                        )
                    if bool(getattr(cfg, "ema_step_per_iter", False)) and any(
                        float(u.get("stepped", 0.0)) > 0.5 for u in upd_rows
                    ):
                        _call_update_ema(self.wrapper, float(cfg.ema_tau))

                def _avg_upd(key: str) -> float:
                    if not upd_rows:
                        return 0.0
                    return sum(float(u[key]) for u in upd_rows) / float(len(upd_rows))

                distill_loss = _avg_upd("distill_loss")
                policy_loss = _avg_upd("policy_loss")
                loss_pi_root = _avg_upd("loss_pi_root")
                loss_pi_persist = _avg_upd("loss_pi_persist")
                loss_pi_revise = _avg_upd("loss_pi_revise")
                loss_pi_wakeup = _avg_upd("loss_pi_wakeup")
                revise_frac = _avg_upd("revise_frac")
                wakeup_frac = _avg_upd("wakeup_frac")
                val_twohot_ce = _avg_upd("val_twohot_ce")
                ema_loss = _avg_upd("ema_loss")
                grad_norm = _avg_upd("grad_norm")

                re_stats = self.maybe_reanalyze(completed_step)

                empty_cache_every = int(cfg.cuda_empty_cache_every)
                if (
                    self.device.type == "cuda"
                    and empty_cache_every > 0
                    and (completed_step % empty_cache_every == 0)
                ):
                    torch.cuda.empty_cache()

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t_gpu_dt = time.perf_counter() - t_gpu0
                step_s = time.perf_counter() - t_step0
                self.gpu_wall_s += t_gpu_dt
                peak_vram_gb = (
                    float(torch.cuda.max_memory_allocated(self.device)) / (1024.0**3)
                    if self.device.type == "cuda"
                    else 0.0
                )

                row = _clean_metric_json(
                    {
                        "step": completed_step,
                        "iter": completed_step,
                        "domain": col["domain"],
                        "family": col["family"],
                        "family_tag": col.get("family_tag", col["family"]),
                        "shape": col["shape"],
                        "prior": col["prior"],
                        "wired": bool(col["wired"]),
                        "batch_size": int(tkt.batch_size),
                        "seg_idx": int(col["seg_idx"]),
                        "target_segments": int(col.get("target_segments", 1)),
                        "mean_fork_tick": round(float(col["mean_fork_tick"]), 2),
                        "h_roll_eff": round(float(col.get("h_roll_eff", cfg.horizon_ticks)), 1),
                        "mean_chunk_len": round(float(col.get("mean_chunk_len", 1.0)), 2),
                        "persist_midpoint_revised_frac": round(float(col.get("persist_midpoint_revised_frac", 0.0)), 4),
                        "revise_trigger_frac": round(float(col.get("revise_trigger_frac", 0.0)), 4),
                        "revise_win_frac": round(float(col.get("revise_win_frac", 0.0)), 4),
                        "wakeup_trigger_frac": round(float(col.get("wakeup_trigger_frac", 0.0)), 4),
                        "wakeup_win_frac": round(float(col.get("wakeup_win_frac", 0.0)), 4),
                        "wakeup_mag_mean": round(float(col.get("wakeup_mag_mean", 0.0)), 4),
                        "long_slots_frac": round(float(col.get("long_slots_frac", 1.0)), 3),
                        "pure_student_rollout": bool(col["pure_student_rollout"]),
                        "late_improv_mean": float(col["late_improv_mean"]),
                        "lr": float(cur_lr),
                        "mean_raw_op": float(col["mean_raw_op"]),
                        "search_orig_q": float(col["search_orig_q"]),
                        "search_best_q": float(col["search_best_q"]),
                        "search_improv_pct": float(col["search_improv_pct"]),
                        "search_win_rate": float(col["search_win_rate"]),
                        "distill_loss": float(distill_loss),
                        "loss_total": float(distill_loss),
                        "policy_loss": float(policy_loss),
                        "loss_pi_root": float(loss_pi_root),
                        "loss_pi_persist": float(loss_pi_persist),
                        "loss_pi_revise": float(loss_pi_revise),
                        "loss_pi_wakeup": float(loss_pi_wakeup),
                        "revise_frac": float(revise_frac),
                        "wakeup_frac": float(wakeup_frac),
                        "val_twohot_ce": float(val_twohot_ce),
                        "ema_loss": float(ema_loss),
                        "kl_ema": float(ema_loss),
                        "grad_norm": float(grad_norm),
                        "trip_rate": float(col["trip_rate"]),
                        "fail_rate": float(col["fail_rate"]),
                        "belief_entropy": float(col["belief_entropy"]),
                        "bootstrap_w": float(col["bootstrap_w"]),
                        "buffer_size": int(len(self.replay_buffer)),
                        "n_forks_added": int(col["n_forks_added"]),
                        "root_frac_disagreement": round(float(col.get("root_frac_disagreement", 0.0)), 4),
                        "root_frac_random_floor": round(float(col.get("root_frac_random_floor", 0.0)), 4),
                        "root_frac_fallback": round(float(col.get("root_frac_fallback", 0.0)), 4),
                        "mean_disagree_score": round(float(col.get("mean_disagree_score", 0.0)), 4),
                        "reanalyze_improv": float(re_stats["reanalyze_mean_improv"]),
                        "reanalyze_n": int(re_stats["reanalyze_n"]),
                        "reanalyze_improved_frac": float(re_stats["reanalyze_improved_frac"]),
                        "reanalyze_tgt_change_rate": float(re_stats.get("reanalyze_tgt_change_rate", 0.0)),
                        "reanalyze_audit_change_rate": float(re_stats.get("reanalyze_audit_change_rate", 0.0)),
                        "reanalyze_targeting_lift": float(re_stats.get("reanalyze_targeting_lift", 0.0)),
                        "reanalyze_tgt_improv": float(re_stats.get("reanalyze_tgt_improv", 0.0)),
                        "reanalyze_audit_improv": float(re_stats.get("reanalyze_audit_improv", 0.0)),
                        "reanalyze_subgroups_count": int(re_stats.get("reanalyze_subgroups_count", 0)),
                        "reanalyze_effective_every": int(
                            re_stats.get("reanalyze_effective_every", self.effective_reanalyze_every)
                        ),
                        "step_s": round(step_s, 4),
                        "peak_vram_gb": round(peak_vram_gb, 3),
                        "elapsed_s": round(time.perf_counter() - t_run_start, 3),
                    }
                )
                last_row = row
                with self.metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, allow_nan=False) + "\n")

                if (completed_step % max(1, int(cfg.log_every)) == 0) or (completed_step == target_end):
                    seg_tag = (
                        f" seg={row['seg_idx']}/{max(0, int(row['target_segments']) - 1)} fk={row['mean_fork_tick']:.0f} "
                        f"pure={int(row['pure_student_rollout'])}"
                        if int(cfg.stream_segments) > 1
                        else ""
                    )
                    v4_tag = (
                        f" H={int(round(row['h_roll_eff']))} M={row['mean_chunk_len']:.1f}"
                        + (f" lslot={row['long_slots_frac']:.2f}" if int(cfg.stream_segments) > 1 else "")
                    )
                    print(
                        f"[m5_search {completed_step}/{cfg.iters}] {tkt.domain}:{tkt.family} "
                        f"({tkt.shape}, prior={tkt.prior_mode}, wired={row['wired']}){seg_tag}{v4_tag} "
                        f"op={col['mean_raw_op']:.3f} trip={col['trip_rate']:.3f} "
                        f"improv={col['search_improv_pct']:+.1f}% win={col['search_win_rate']:.2f} "
                        f"L={distill_loss:.4f} (pi={policy_loss:.4f} v={val_twohot_ce:.3f} ema={ema_loss:.4f}) "
                        f"gn={grad_norm:.2f} bw={col['bootstrap_w']:.2f} buf={len(self.replay_buffer)} "
                        f"re_n={re_stats['reanalyze_n']} step={step_s:.2f}s vram={peak_vram_gb:.2f}GB",
                        flush=True,
                    )

                run_screen_eval = int(cfg.eval_every) > 0 and (completed_step % int(cfg.eval_every) == 0)
                eff_final_full = (
                    bool(cfg.final_full_eval)
                    if cfg.final_full_eval is not None
                    else (
                        int(cfg.full_eval_every) > 0
                        or (int(cfg.eval_every) > 0 and int(cfg.iters) >= 100)
                    )
                )
                run_full_eval = (
                    (int(cfg.full_eval_every) > 0 and (completed_step % int(cfg.full_eval_every) == 0))
                    or (eff_final_full and completed_step == target_end)
                )
                need_periodic_save = (
                    (completed_step % max(1, int(cfg.save_every)) == 0)
                    or (completed_step == target_end)
                    or run_screen_eval
                    or run_full_eval
                )

                # ALWAYS save resumable last.pt + clean deploy actor.pt BEFORE any periodic DEV eval!
                if need_periodic_save:
                    self.save_checkpoint(completed_step)
                if bool(cfg.save_milestones) and (run_screen_eval or run_full_eval):
                    self.save_milestone_actor(completed_step)

                did_eval_update = False
                if run_screen_eval:
                    dev_res = self.eval_fn(
                        self.ema_policy,
                        suites=cfg.eval_suites,
                        steps=int(cfg.eval_steps),
                        n_scale=float(cfg.eval_n_scale),
                        device=self.device,
                        units="physical",
                        eval_mode="screen",
                    )
                    last_dev_eval = dev_res
                    did_eval_update = True
                    with self.eval_history_path.open("a", encoding="utf-8") as efh:
                        efh.write(
                            json.dumps(
                                _clean_metric_json(
                                    {
                                        "step": completed_step,
                                        "iter": completed_step,
                                        "mode": "screen",
                                        "elapsed_s": round(self.gpu_wall_s, 3),
                                        "ts": round(time.time(), 3),
                                        **dev_res,
                                    }
                                ),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    b_sc = dev_res.get("bench_score")
                    b_safe = float(dev_res.get("safe_pct", dev_res.get("mean_safe_pct", 0.0)))
                    if b_sc is not None and math.isfinite(float(b_sc)):
                        sel_metric = "bench_0_100"
                        sel_score = float(b_sc) - max(0.0, 100.0 - b_safe)
                        refs_d = dev_res.get("bench_refs") or {}
                        sm_r = refs_d.get("static_mpc")
                        op_r = refs_d.get("omniplan")
                        ref_tail = (
                            f" | refs: Hold=0.0 StaticMPC={float(sm_r):.1f} OmniPlan={float(op_r):.1f} Oracle=100.0"
                            if (sm_r is not None and op_r is not None)
                            else ""
                        )
                        print(
                            f"[m5_search dev-screen @ step {completed_step}] score={float(b_sc):.1f}/100 "
                            f"safe={b_safe:.1f}% (loss={dev_res['mean_loss']:.2f}){ref_tail}",
                            flush=True,
                        )
                    else:
                        sel_metric = "legacy_dev_score"
                        sel_score = float(dev_res["dev_score"])
                        print(
                            f"[m5_search dev-screen @ step {completed_step}] safe={b_safe:.1f}% "
                            f"(loss={dev_res['mean_loss']:.2f})",
                            flush=True,
                        )
                    if (
                        (self.best_score_metric is not None and self.best_score_metric != sel_metric)
                        or (self.best_score_metric is None and self.best_step >= 0 and sel_metric == "bench_0_100")
                    ):
                        self.best_dev_score = -1e18
                    self.best_score_metric = sel_metric
                    if sel_score > self.best_dev_score:
                        self.best_dev_score = sel_score
                        self.best_step = completed_step
                        _export_deploy_actor(
                            self.best_ckpt_path,
                            self.ema_policy,
                            step_idx=completed_step,
                            extra_meta={"dev_eval": dev_res},
                        )
                        _export_deploy_actor(
                            self.best_actor_ckpt_path,
                            self.ema_policy,
                            step_idx=completed_step,
                            extra_meta={"dev_eval": dev_res},
                        )
                        write_text_atomic(
                            self.best_eval_path,
                            json.dumps({"step": completed_step, "dev_eval": dev_res}, indent=2, allow_nan=False)
                            + "\n",
                        )

                if run_full_eval:
                    full_res_raw = self.eval_fn(
                        self.ema_policy,
                        suites=cfg.eval_suites,
                        steps=int(cfg.full_eval_steps),
                        n_scale=float(cfg.full_eval_n_scale),
                        device=self.device,
                        units="physical",
                        eval_mode="full_720",
                        return_full_report=True,
                    )
                    full_report = full_res_raw.pop("full_report", None)
                    last_full720_eval = full_res_raw
                    did_eval_update = True
                    with self.eval_history_path.open("a", encoding="utf-8") as efh:
                        efh.write(
                            json.dumps(
                                _clean_metric_json(
                                    {
                                        "step": completed_step,
                                        "iter": completed_step,
                                        "mode": "full_720",
                                        "elapsed_s": round(self.gpu_wall_s, 3),
                                        "ts": round(time.time(), 3),
                                        **full_res_raw,
                                    }
                                ),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    full_json_path = self.out_dir / f"eval_full_720_step{completed_step}.json"
                    eval_payload = {"step": completed_step, "dev_eval": full_res_raw, "report": full_report}
                    write_text_atomic(
                        full_json_path,
                        json.dumps(
                            eval_payload,
                            indent=2,
                            allow_nan=False,
                        )
                        + "\n",
                    )
                    f_sc = full_res_raw.get("bench_score")
                    f_safe = float(full_res_raw.get("safe_pct", full_res_raw.get("mean_safe_pct", 0.0)))
                    if f_sc is not None and math.isfinite(float(f_sc)):
                        f_metric = "bench_0_100"
                        f_sel = float(f_sc) - max(0.0, 100.0 - f_safe)
                        refs_f = full_res_raw.get("bench_refs") or {}
                        sm_f = refs_f.get("static_mpc")
                        op_f = refs_f.get("omniplan")
                        ref_f_tail = (
                            f" | refs: Hold=0.0 StaticMPC={float(sm_f):.1f} OmniPlan={float(op_f):.1f} Oracle=100.0"
                            if (sm_f is not None and op_f is not None)
                            else ""
                        )
                        print(
                            f"[m5_search dev-full720 @ step {completed_step}] score={float(f_sc):.1f}/100 "
                            f"safe={f_safe:.1f}% (loss={full_res_raw['mean_loss']:.2f}){ref_f_tail} -> {full_json_path.name}",
                            flush=True,
                        )
                    else:
                        f_metric = "legacy_dev_score"
                        f_sel = float(full_res_raw["dev_score"])
                        print(
                            f"[m5_search dev-full720 @ step {completed_step}] safe={f_safe:.1f}% "
                            f"(loss={full_res_raw['mean_loss']:.2f}) -> {full_json_path.name}",
                            flush=True,
                        )
                    try:
                        if full_report is not None:
                            hw_summary = summarize_hold_window_split(eval_payload)
                            print(
                                format_hold_window_split_line(
                                    hw_summary,
                                    prefix=f"[m5_search dev-full720 @ step {completed_step}]",
                                ),
                                flush=True,
                            )
                    except Exception:
                        pass
                    if (
                        (self.best_full720_metric is not None and self.best_full720_metric != f_metric)
                        or (self.best_full720_metric is None and self.best_full720_step >= 0 and f_metric == "bench_0_100")
                    ):
                        self.best_full720_score = -1e18
                    self.best_full720_metric = f_metric
                    if f_sel > self.best_full720_score:
                        self.best_full720_score = f_sel
                        self.best_full720_step = completed_step
                        _export_deploy_actor(
                            self.best_full720_ckpt_path,
                            self.ema_policy,
                            step_idx=completed_step,
                            extra_meta={"dev_full720_eval": full_res_raw},
                        )
                        write_text_atomic(
                            self.best_full720_eval_path,
                            json.dumps(
                                {"step": completed_step, "dev_eval": full_res_raw}, indent=2, allow_nan=False
                            )
                            + "\n",
                        )

                if did_eval_update:
                    self.save_checkpoint(completed_step)
                    if self.device.type == "cuda" and empty_cache_every > 0:
                        torch.cuda.empty_cache()
        finally:
            prefetcher.close()

        return {
            "model_name": m5_model_name(self.m5_cfg),
            "params": int(m5_model_size(self.m5_cfg)),
            "completed_step": target_end,
            "best_step": self.best_step,
            "best_dev_score": None if self.best_step < 0 else self.best_dev_score,
            "best_full720_step": self.best_full720_step,
            "best_full720_score": None if self.best_full720_step < 0 else self.best_full720_score,
            "buffer_size": len(self.replay_buffer),
            "gpu_wall_s": round(self.gpu_wall_s, 4),
            "last_metrics": last_row,
            "last_dev_eval": last_dev_eval,
            "last_full720_eval": last_full720_eval,
        }


def train_m5_search(cfg: SearchDistillConfig) -> dict[str, Any]:
    """Convenience entrypoint creating `M5SearchDistillEngine(cfg)` and executing `.train()`."""
    engine = M5SearchDistillEngine(cfg)
    return engine.train()


__all__ = [
    "SearchDistillConfig",
    "SearchTicket",
    "SearchBatchPrefetcher",
    "M5SearchDistillEngine",
    "sample_search_ticket",
    "build_batch_for_search_ticket",
    "build_stitch_batch_for_search_ticket",
    "select_fork_anchor_ticks",
    "train_m5_search",
]
