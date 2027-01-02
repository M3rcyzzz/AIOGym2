"""Clean, Radically Simple Two-Phase Trainer for AIO M.6 (`M6Policy`).

  - Phase 1: Single causal `AdaptiveCausalOracleM2` + separate `M6AuxPhysicsHeads` (`[S4, S16, S48, S128]`,
    RHP, dead-time, frozen/stuck, in-flight, dist, 5-step plan) + Smooth DAgger + `MuonAdamW`.
    Strict Art. 3, silent-fault, unobserved-cap, `outer_pi_sp`, and Hold-quality gates; `warmup_len=0` ALWAYS.
  - Phase 2: 100% teacher-free, 100% aux-free long-horizon Cloned-Fork-Tree RLOO with frozen Phase-1
    EMA anchor KL, CRN fork cloning via `select_units` + `clone_expand_state`, exact Leave-One-Out
    RLOO advantages, and chunked PPO-clipped updates strictly on horizon ticks `k0..k0+H-1`.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
import copy
from dataclasses import asdict, dataclass
import inspect, io, json, math, random, time, warnings
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from aio.dense_apc import extract_privileged_snapshot
from aio.m2_env import AdaptiveCausalOracleM2, extract_fault_targets_m2
from aio.m2_net import AIOM2Controller, AIOM2Net, _clean_state_dict_m2, encode_public_obs_m2_dual, load_aio_m2_policy, resolve_mv_unit_slew
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, format_hold_window_split_line,
    run_dev_720_diagnostic, score_dev_report_0_100, summarize_hold_window_split,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS, M5_LINEAR_FAMILIES, M5_TRAIN_MECH_DAE, M5_TRAIN_MECH_NX,
    _build_training_prior, _clean_metric_json, _cosine_lr, _deck_pick, _incumbent_prehistory_action,
    _mix_hash, _resolve_device, _resolve_ticket_hash, _train_seed, _u64_float, save_torch_atomic, write_text_atomic,
)
from aio.m6.curriculum_defs import (
    _HAS_MOTHER_GRAPH, _SEARCH_LINEAR_SHAPE_DIMS, _SEARCH_MECH_PLANT_DECK, TRAIN_MOTHER_TOPOLOGIES,
    SearchBatchPrefetcher, SearchDistillConfig, SearchTicket, build_batch_for_search_ticket,
    compute_art3_identifiable_mask, compute_obs_clean_mask, compute_outer_pi_sp_mask, sample_search_ticket,
)
from aio.m6.controller import (
    AIOM6PublicController,
    _policy_arch_version,
    _policy_model_name,
    load_m6_or_m7_deep_checkpoint,
)
from aio.m6.edge_pipe_v2 import (
    VALID_EDGE_PRIOR_MODES,
    _SOFTMAX_SINK_INIT_PRIOR,
    migrate_legacy_softor_sel_priors,
)
from aio.m6.gauge_aug import (
    DEFAULT_GAUGE_AUG_PROB, apply_gauge_to_obs, gauge_action_to_sim, resolve_student_prev_act_gauge,
    sample_gauge_aug, scale_sr_targets_for_gauge, sim_action_to_gauge,
)
from aio.m6.model import (
    BOX_V2_CUBIC, BOX_V2_LINEAR, BOX_V2_MAX_DELTA, CLEAN_OBS_VERSIONS, LOG_STD_INIT_BIAS, M6_ARCH_VERSION, M6_SIZES,
    VALID_ACTION_SPACES, VALID_EDGE_GATE_MODES, VALID_EDGE_PIPE_MODES, VALID_OBS_VERSIONS, M6AuxPhysicsHeads, M6Config,
    M6ObsTracker, M6Policy, M6State, _align_mv_leading, _cat_m6_states, _obs_for_mv_slew, box_v2_to_slew_action,
    box_v2_to_y, clip_delta_box_to_bounds, compute_aux_physics_loss, compute_selective_edge_bce_loss,
    extract_m6_step_features, load_deploy_checkpoint, m6_model_name, m6_param_count, resolve_mv_box_span,
    save_deploy_checkpoint, slew_action_to_box_v2, y_to_box_v2,
)
from aio.m7.deep_policy import (
    M7_DEEP_SIZES, M7DeepConfig, M7DeepPolicy, M7DeepState, m7_deep_model_name, m7_deep_param_count,
)
from aio.m6.privileged import (
    M6LatentAlignHead, M6PrivConfig, M6PrivState, M6PrivTeacher, M6PrivilegedCritic,
    cat_priv_states, compute_gae_advantages, compute_rma_latent_align_loss,
    extract_m6_priv_step_features, load_priv_teacher_checkpoint, select_priv_state,
)
from aio.m6.dual_rollout import (
    BestOf3RolloutSelection,
    compute_best_of_3_outcomes_and_weights,
    compute_dual_outcomes_and_weights,
    compute_dual_pub_flip_telemetry,
    compute_public_target_step_cost,
    mask_survival_crash_tail,
    pack_dual_trajectory,
    pack_tri_trajectory,
    stack_dual_frames,
    stack_tri_frames,
)
from aio.m6.day1_curriculum import (
    DAY1_WIRED_RICH_PROFILE,
    sample_day1_wired_rich_ticket,
)
from aio.m6.handover_curriculum import (
    DEFAULT_PRIOR_MODE_WEIGHTS,
    GENERALIZED_PRIOR_MODES,
    PriorDisclosureMask,
    apply_generalized_prior_mask,
    build_continuous_mixed_scale_batch,
    sample_continuous_mixed_scale_spec,
    sample_generalized_prior_mode,
    sample_prior_disclosure_mask,
)
from aio.m6.paired_recovery import (
    PairedForkSnapshot, capture_paired_fork_snapshot, choose_paired_fork_plan, collect_paired_recovery_traj,
    select_obs_tracker,
)
from aio.m6.shape_bucket import (
    BucketScratchPool,
    DEFAULT_BATCH_BUCKETS,
    DEFAULT_SHAPE_BUCKETS,
    ShapeBucketSpec,
    pad_m2_inputs,
    pad_m6_seq_inputs,
    pad_m6_state,
    pad_m6_step_inputs,
    resolve_shape_bucket,
    unpad_m2_outputs,
    unpad_m6_aux_outputs,
    unpad_m6_seq_outputs,
    unpad_m6_state,
    unpad_m6_step_outputs,
)
from aio.m6.step_fastpath import (
    CUDAGraphM6Stepper,
    CUDAGraphM7DeepStepper,
    PreallocatedRolloutFrameBuffer,
    ZeroSyncAIOM2Stepper,
)
from aio.m6.b3_fastpath import (
    CachedAdaptiveCausalOracleM2,
    ColdDualCausalProbeGate,
    FastWCLOracleRunner,
    FastWCLOracleStepOut,
    _compute_b3_mv_need_id_mask,
    attach_tbptt_init_states,
    canonicalize_policy_state_rings,
    clone_policy_state_to_device,
    compute_b3_cascade_visibility_block_mask,
    compute_b3_handoff_eligibility,
    init_expanded_aux_oracle_at_handoff,
    pack_compacted_b3_trajectory,
    replay_shared_prehistory_then_expand,
    resolve_relabel_micro_batch,
    run_fast_best_of_3_rollout,
    scatter_b3_outcomes,
    slice_box_geom_contiguous,
    slice_obs_contiguous,
    slice_policy_state,
    slice_sim_state_contiguous,
)
from aio.train import MuonAdamW
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import permute_action
from hflash.warm_history import WarmHistoryGenerator
from monitoring.train_status import _extract_unit_losses_payload

_ORIG_M2_CTL_ACT = AIOM2Controller.act
_ORIG_ADAPTIVE_ORACLE_CLS = AdaptiveCausalOracleM2
_AUX_BUF_KEYS: tuple[str, ...] = (
    "keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck",
)
_MUON_EXCLUDE = (
    "mu_head.3.", "latent_readout.delta_a_head.", "log_std_head.",
    "cv_proj", "mv_proj", "role_emb", "role_cv", "role_mv",
)
_READOUT_MU_PFX = ("mu_head.3.", "latent_readout.delta_a_head.")
_READOUT_LS_PFX = ("log_std_head.",)
_ROUTING_MUON_TOKENS = (
    "edge_pipe.edge_proj.", "edge_pipe.edge_odd_", "edge_pipe.edge_even_",
    "edge_pipe.axial_", "edge_pipe.pipe_edge_kern.", "edge_pipe.pipe_out.", "edge_pipe.pipe_out_",
    ".edge_to_bias_",
)
_SELECTIVE_GRAPH_KEY_TOKENS = (
    ".sel_c2m.", ".sel_m2c.", ".sel_prior_", ".null_", ".attn_sink_",
    ".pipe_sel", ".pipe_null",
)
_LATENT_COORD_V2_KEY_PREFIXES = (
    "ms_ema.",
    "mid_edge_refiner.",
    "latent_readout.",
)
_BICAUSAL_BRIDGE_KEY_PREFIX = "edge_pipe_bridge."
_ROUTING_ADAM_TOKENS = (
    "edge_pipe.k_cur.", "edge_pipe.k_dif.", "edge_pipe.decay_logits", "edge_pipe.cv_gate.",
    "edge_pipe.fwd_fast_logits", "edge_pipe.fwd_slow_logits", "edge_pipe.rev_fast_logits", "edge_pipe.rev_slow_logits",
    "edge_pipe.exc_scale", "edge_pipe.shrink_prior_raw", "edge_pipe.exc_mod.",
    ".prior_bias_",
    *_SELECTIVE_GRAPH_KEY_TOKENS,
)


def _is_allowed_warmstart_missing_key(key: str, m6_cfg: M6Config) -> bool:
    """Return True iff `key` belongs to an explicitly opted-in zero-init / selective upgrade."""
    if m6_cfg.selective_graph and any(tok in key for tok in _SELECTIVE_GRAPH_KEY_TOKENS):
        return True
    if m6_cfg.use_latent_coord_v2 and (
        key.startswith(_LATENT_COORD_V2_KEY_PREFIXES) or ".two_hop_bias." in key
    ):
        return True
    if m6_cfg.edge_pipe_mode == "bicausal_bridge" and key.startswith(_BICAUSAL_BRIDGE_KEY_PREFIX):
        return True
    return False
_NON_QUIET_LINEAR_FAMILIES: frozenset[str] = frozenset(("multi_fault_stress", "safety_trip_unstable", "grade_transition"))
PHASE1_QUIET_PROB: float = 0.16
BLIND_START, BLIND_WEIGHT = 40, 0.5  # Unknown-sign MVs: PRBS + zero action labels for k_sim < 40, 0.5 weight for k_sim >= 40
_SEQ_KEYS = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
_PRIV_KEYS = ("priv_cv", "priv_mv", "priv_edge")
_CLIP_OBS_KEYS = (
    "mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi", "mv_write_point_slew_nom", "mv_write_point_slew",
    "mv_pos", "mv_lo", "mv_hi", "mv_slew", "mv_slew_nom", "mv_mask",
    "mv_lim_conflict", "mv_write_auth", "mv_issue_eligible", "mv_write_window_open",
)

_P2_DOM_20 = ("hflash_linear",) * 9 + ("hflash_mech",) * 6 + ("hflash_comp",) * 3 + ("hflash_mother",) * 2
_P2_DOM_NO_MO_20 = ("hflash_linear",) * 9 + ("hflash_mech",) * 8 + ("hflash_comp",) * 3
_P2_PRIOR_20 = ("none",) * 9 + ("mixed",) * 5 + ("primary_only",) * 3 + ("full",) * 3
_P2_SHAPE_20 = ("12x5",) * 10 + ("24x10",) * 4 + ("48x20",) * 6
_P2_SHAPE_SISO_20 = ("1x1",) * 3 + ("1x1_dv",) * 2 + ("2x2",) * 2 + ("12x5",) * 5 + ("24x10",) * 3 + ("48x20",) * 5
_P2_LIN_FAM = M5_LINEAR_FAMILIES + (
    "multi_fault_stress", "multi_fault_stress", "long_delay_rhp", "standard_v2",
    "boundary_park", "constraint_conflict_cascade", "safety_trip_unstable",
)
_EVENT_TIMING_BIG_SENTINEL: int = 10**8


def apply_event_timing_augmentation(
    batch: ProcessBatch,
    *,
    pre_steps: int,
    t_ctrl: int,
    prob: float,
    seed: int,
    quiet: bool = False,
    calm_horizon: Optional[int] = None,
) -> dict[str, int]:
    """Decouple regime-switch timing from episode length on fresh training batches (#591).

    For each eligible unit (`seg_k[u, 0] == 0` and finite `seg_k[u, 1] > 0`), with probability `prob`
    randomly reassigns post-segment-0 transition ticks (`seg_k[:, 1:]`) into one of three buckets:
      - early post-handover shock (`pre + 4 .. pre + min(36, t_ctrl // 4)`),
      - late post-steady shock (`pre + max(64, t_ctrl // 2) .. pre + max(65, t_ctrl - 48)`),
      - extended calm run (shifts `seg_k[:, 1:]` to `pre + max(t_ctrl, calm_horizon) + 64`).
    When `calm_horizon` is specified (e.g. `t_bptt + t_tail` in CRN-RLOO v2 while `t_ctrl = t_bptt`),
    both `early` and `late` shocks land strictly inside the active PPO window `[pre + 4, pre + t_ctrl - 48]`
    while `calm` clears the full `t_bptt + t_tail` rollout horizon.
    Preserves `hold_k - seg_k`, `settled_k - seg_k`, `seg_k[:, 0] == 0`, and `BIG` sentinels exactly,
    keeping `reset(batch)` at `k = 0` bit-exact valid. Strictly training-side.
    """
    stats = {"n_early": 0, "n_late": 0, "n_calm": 0}
    if calm_horizon is not None and int(calm_horizon) < 0:
        raise ValueError(f"calm_horizon must be >= 0 or None, got {calm_horizon}")
    p_aug = float(prob)
    if p_aug <= 0.0 or bool(quiet) or int(t_ctrl) < 96 or int(batch.n) <= 0:
        return stats
    seg_k_orig = getattr(batch, "seg_k", None)
    if seg_k_orig is None or seg_k_orig.ndim != 2 or int(seg_k_orig.shape[1]) < 2:
        return stats

    n_u, n_seg = int(seg_k_orig.shape[0]), int(seg_k_orig.shape[1])
    pre = max(0, int(pre_steps))
    ctrl_h = int(t_ctrl)
    calm_h = ctrl_h if calm_horizon is None else max(ctrl_h, int(calm_horizon))
    total_h = pre + calm_h
    early_lo = max(1, pre + 4)
    early_hi = max(early_lo, pre + min(36, ctrl_h // 4))
    late_lo = max(early_hi + 1, pre + max(64, ctrl_h // 2))
    late_hi = max(late_lo, pre + max(65, ctrl_h - 48))
    calm_k = total_h + 64

    rng = random.Random(int(seed) & 0x7FFFFFFF)
    seg_cpu = seg_k_orig.detach().cpu().clone()
    hold_cpu = batch.hold_k.detach().cpu().clone()
    settled_cpu = batch.settled_k.detach().cpu().clone()
    k_first_cpu = batch.k_first.detach().cpu().clone()
    changed = False

    for u in range(n_u):
        s0 = int(seg_cpu[u, 0].item())
        s1 = int(seg_cpu[u, 1].item())
        if s0 != 0 or s1 <= 0 or s1 >= _EVENT_TIMING_BIG_SENTINEL:
            continue
        if rng.random() >= p_aug:
            continue
        bucket = rng.randrange(3)
        if bucket == 0:
            k_target = rng.randint(early_lo, early_hi)
            stats["n_early"] += 1
        elif bucket == 1:
            k_target = rng.randint(late_lo, late_hi)
            stats["n_late"] += 1
        else:
            k_target = calm_k
            stats["n_calm"] += 1
        delta = int(k_target) - s1
        prev_s = 0
        for j in range(1, n_seg):
            sj = int(seg_cpu[u, j].item())
            if sj >= _EVENT_TIMING_BIG_SENTINEL:
                continue
            new_s = max(prev_s + 1, sj + delta)
            act_d = new_s - sj
            seg_cpu[u, j] = new_s
            prev_s = new_s
            hj = int(hold_cpu[u, j].item())
            if hj < _EVENT_TIMING_BIG_SENTINEL:
                hold_cpu[u, j] = max(0, hj + act_d)
            stj = int(settled_cpu[u, j].item())
            if stj < _EVENT_TIMING_BIG_SENTINEL:
                settled_cpu[u, j] = max(0, stj + act_d)
        k_first_cpu[u] = min(max(0, int(seg_cpu[u, 1].item())), total_h)
        changed = True

    if changed:
        batch.seg_k = seg_cpu.to(device=seg_k_orig.device, dtype=seg_k_orig.dtype)
        batch.hold_k = hold_cpu.to(device=batch.hold_k.device, dtype=batch.hold_k.dtype)
        batch.settled_k = settled_cpu.to(device=batch.settled_k.device, dtype=batch.settled_k.dtype)
        batch.k_first = k_first_cpu.to(device=batch.k_first.device, dtype=batch.k_first.dtype)
    return stats


@dataclass
class M6TrainConfig:
    """Unified two-phase configuration for AIO M.6."""

    # Model & Runtime
    arch: Literal["m6", "m7_deep"] = "m6"
    size: str = "flagship"
    m7_preset: str = "deep"
    max_lag: int = 128
    temp_window: int = 128
    box_v2_linear: Optional[float] = None
    box_v2_cubic: Optional[float] = None
    selective_graph: Optional[bool] = None
    obs_version: Optional[Literal["m2_legacy", "clean_v2", "clean_v3"]] = None
    action_space: Optional[Literal["slew_v1", "box_v2"]] = None
    edge_gate_mode: Optional[Literal["sigmoid_sq", "softmax_sink"]] = None
    edge_prior_mode: Optional[Literal["soft_or", "additive"]] = None
    use_latent_coord_v2: bool = False
    edge_pipe_mode: Literal["gapless", "bicausal_bridge", "bicausal"] = "gapless"
    single_slot_mv: bool = False
    out_dir: str = "runs/m6"
    seed: int = 6001
    device: str = "cuda"
    bf16: bool = True
    compile_model: bool = False
    grad_ckpt: Optional[bool] = True
    grad_ckpt_min_nodes: int = 48
    stage: Literal["all", "phase1", "phase2"] = "all"
    init_from: Optional[str] = None

    # Phase 1: Causal Oracle (or public OmniPlan / privileged neural teacher) + optional Aux/RMA Heads + Smooth DAgger + MuonAdamW
    phase1_teacher: Literal["oracle", "omniplan", "priv_teacher"] = "oracle"
    phase1_teacher_ckpt: Optional[str] = None
    phase1_readout_lr_mult: float = 0.5
    phase1_p_stu_max: float = 0.60
    phase1_p_stu_ramp: int = 70
    phase1_quiet_weight: float = 1.5
    phase1_dual_rollout: bool = False
    phase1_dual_w_min: float = 0.15
    phase1_dual_w_max: float = 3.0
    phase1_dual_self_anchor: float = 0.15
    phase1_dual_dagger_mult: float = 0.50
    phase1_best_of_3: bool = False
    phase1_best_of_3_ora_margin: float = 0.02
    phase1_best_of_3_damping: float = 0.85
    phase1_frozen_ref_ckpt: Optional[str] = None
    phase1_frozen_ref_prob: float = 0.0
    phase1_b3_balanced: bool = False
    b3_profile: Literal["legacy", "day1_wired_rich"] = "legacy"
    warm_history_mode: Literal["auto", "legacy", "natural_rich"] = "auto"
    phase1_event_timing_aug_prob: float = 0.0
    handover_curriculum: bool = False
    handover_prior_mix: Optional[dict[str, float]] = None
    handover_continuous_scale_prob: float = 0.35
    handover_max_loops: int = 48
    edge_log_n_margin: bool = False
    edge_log_n_margin_coef: float = 1.0
    edge_phys_log_n: Optional[bool] = None
    compact_ms: bool = True
    shape_bucketing: bool = False
    cuda_graph_rollout: bool = False
    b3_fastpath: bool = False
    b3_allow_cold_dual_oracle: bool = False
    b3_strict_cascade_visibility: bool = False
    b3_all_trip_survival_tiebreak: bool = False
    b3_survival_margin_steps: int = 16
    b3_survival_min_steps: int = 32
    b3_survival_crash_tail_steps: int = 16
    b3_survival_weight_cap: float = 0.25
    matched_wiring_swap_prob: float = 0.0
    rma_align_coef: float = 0.0
    phase1_iters: int = 500
    phase1_lr: float = 1.5e-4
    muon_lr_mult: float = 2.0
    routing_lr_mult: float = 3.0
    lr_warmup_steps: int = 10
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_tau: float = 0.015
    phase1_batch_size: int = 64
    max_batch_24: int = 32
    max_batch_48: int = 16
    max_batch_mech: int = 32
    max_batch_mech_heavy: int = 16
    max_batch_comp: int = 24
    max_batch_mother: int = 16
    episode_steps: int = 192
    phase1_long_horizon_every: int = 0
    phase1_long_horizon_segments: int = 2
    phase1_long_horizon_batch_scale: float = 0.5
    max_prehistory: int = 96
    updates_per_iter: int = 6
    update_micro_batch: int = 16
    update_micro_batch_24: int = 8
    update_micro_batch_48: int = 4
    update_mem_budget_units: float = 145_000.0
    update_mem_budget_units_nogc: float = 60_000.0
    recent_ring_size: int = 12
    aux_coef: float = 0.20
    aux_coef_final: Optional[float] = None
    aux_sprof_symlog: bool = True
    sel_bce_coef: float = 0.25
    sel_bce_coef_final: Optional[float] = None
    grad_share_every: int = 10
    oracle_replan_every: int = 2
    oracle_replan_every_stu: int = 1
    oracle_stu_dev_tol: float = 0.35
    oracle_horizon: int = 80
    wired_closed_loop_aux: bool = True
    wired_closed_loop_oracle: bool = False
    omni_wcl_outer_pi: bool = False
    omni_wcl_whole_unit: bool = False
    omni_wcl_tanh_cap: float = 0.35
    exec_noise_std: float = 0.10
    exec_noise_prob: float = 0.35
    use_work_order: bool = True
    use_mother_graph: bool = True
    include_siso: bool = True
    gauge_invariance_aug: bool = False
    gauge_aug_prob: float = DEFAULT_GAUGE_AUG_PROB
    paired_recovery_prob: float = 0.0
    paired_recovery_horizon: int = 48
    paired_recovery_max_units: int = 8
    paired_recovery_diff_coef: float = 0.50
    paired_recovery_id_ticks: int = 6
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    ticket_hash_mode: Literal["full", "legacy_8b"] = "full"

    # Phase 2: 100% Teacher-Free, 100% Aux-Free Black-Box RLOO or Asymmetric Actor-Critic (AAC)
    phase2_algo: Literal["rloo", "aac"] = "rloo"
    phase2_gae_lambda: float = 0.95
    phase2_critic_lr: float = 3e-4
    phase2_critic_coef: float = 0.5
    phase2_critic_warmup: int = 15
    phase2_critic_epochs: int = 3
    phase2_critic_d: int = 256
    phase2_critic_layers: int = 3
    phase2_iters: int = 160
    phase2_lr: float = 2e-5
    phase2_kl_coef: float = 0.02
    phase2_ppo_clip: float = 0.15
    phase2_ppo_epochs: int = 2
    phase2_groups: int = 4
    phase2_batch_units: int = 16
    phase2_max_units_48: int = 4
    phase2_max_units_mech: int = 8
    phase2_horizon: int = 192
    phase2_tail_horizon: int = 0
    phase2_tail_choices: Optional[tuple[int, ...]] = None
    phase2_late_fork_prob: float = 0.0
    phase2_amp_burst_steps: int = 0
    phase2_amp_burst_corr: float = 0.0
    phase2_anchor_fork: bool = False
    phase2_explore_window: int = 0
    phase2_gamma: float = 0.99
    phase2_ent_coef: float = 1e-3
    phase2_std_min: float = 0.04
    phase2_std_max: float = 0.15
    phase2_prefix_choices: tuple[int, ...] = (0, 32, 64, 128)
    phase2_outer_pi_kl_mult: float = 1.0
    phase2_quiet_kl_mult: float = 1.0
    phase2_aux_coef: float = 0.0
    phase2_teacher_anneal_from: float = 0.7
    phase2_teacher_anneal_to: float = 0.0

    # Pure-DEV Evaluation, Artifacts & Checkpointing
    eval_every: int = 25
    eval_steps: int = 384
    eval_n_scale: float = 0.5
    eval_suites: tuple[str, ...] = DEV_DIAG_SUITE_ORDER
    full_eval_steps: tuple[int, ...] = (50, 120, 200, 350, 500, 580, 660)
    full_eval_horizon: int = 720
    full_eval_n_scale: float = 1.0
    save_every: int = 25
    env_workers: int = 4
    env_prefetch: int = 8
    resume: Optional[str] = "AUTO"
    stop_after: Optional[int] = None

    def __post_init__(self) -> None:
        _resolve_ticket_hash(self.ticket_hash_mode)
        arch_s = str(self.arch).strip()
        if arch_s not in ("m6", "m7_deep"):
            raise ValueError(f"Unsupported arch={self.arch!r}; valid: ('m6', 'm7_deep')")
        self.arch = arch_s  # type: ignore[assignment]
        if self.arch == "m7_deep":
            mp = str(self.m7_preset).strip()
            if mp not in M7_DEEP_SIZES:
                raise ValueError(f"Unsupported m7_preset={self.m7_preset!r}; valid: {tuple(M7_DEEP_SIZES)}")
            self.m7_preset = mp
        elif self.size not in M6_SIZES:
            raise ValueError(f"Unsupported M.6 size={self.size!r}; valid: {tuple(M6_SIZES)}")
        self.max_lag = int(self.max_lag)
        self.temp_window = int(self.temp_window)
        if self.max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {self.max_lag}")
        if self.temp_window < 1:
            raise ValueError(f"temp_window must be >= 1, got {self.temp_window}")
        if self.box_v2_linear is not None:
            b_lin = float(self.box_v2_linear)
            if not (math.isfinite(b_lin) and 0.0 < b_lin <= BOX_V2_MAX_DELTA + 1e-9):
                raise ValueError(f"box_v2_linear must be in (0, {BOX_V2_MAX_DELTA}], got {self.box_v2_linear}")
            self.box_v2_linear = b_lin
        if self.box_v2_cubic is not None:
            b_cub = float(self.box_v2_cubic)
            if not (math.isfinite(b_cub) and b_cub >= 0.0):
                raise ValueError(f"box_v2_cubic must be finite and >= 0, got {self.box_v2_cubic}")
            self.box_v2_cubic = b_cub
        if self.box_v2_linear is not None and self.box_v2_cubic is not None:
            if self.box_v2_linear + self.box_v2_cubic > BOX_V2_MAX_DELTA + 1e-9:
                raise ValueError(
                    f"box_v2_linear + box_v2_cubic ({self.box_v2_linear + self.box_v2_cubic:.4f}) exceeds {BOX_V2_MAX_DELTA}"
                )
        is_m7d = self.arch == "m7_deep"
        if self.selective_graph is None:
            self.selective_graph = True if is_m7d else False
        if self.obs_version is None:
            self.obs_version = "clean_v2" if is_m7d else "m2_legacy"
        if self.action_space is None:
            self.action_space = "box_v2" if is_m7d else "slew_v1"
        if self.edge_gate_mode is None:
            self.edge_gate_mode = "softmax_sink" if is_m7d else "sigmoid_sq"
        if self.edge_prior_mode is None:
            self.edge_prior_mode = "soft_or" if str(self.edge_gate_mode) == "softmax_sink" else "additive"
        if self.edge_phys_log_n is None:
            self.edge_phys_log_n = True if is_m7d else False
        if self.stage not in ("all", "phase1", "phase2"):
            raise ValueError(f"Unsupported stage={self.stage!r}")
        if self.phase1_teacher not in ("oracle", "omniplan", "priv_teacher"):
            raise ValueError(f"Unsupported phase1_teacher={self.phase1_teacher!r}; valid: ('oracle', 'omniplan', 'priv_teacher')")
        if (
            self.phase1_teacher in ("omniplan", "priv_teacher")
            and self.stage in ("all", "phase1")
            and int(self.phase1_iters) > 0
            and not (self.phase1_teacher_ckpt and str(self.phase1_teacher_ckpt).strip())
        ):
            raise ValueError(f"phase1_teacher={self.phase1_teacher!r} requires non-empty phase1_teacher_ckpt")
        if float(self.rma_align_coef) < 0.0 or not math.isfinite(float(self.rma_align_coef)):
            raise ValueError(f"rma_align_coef must be finite and >= 0, got {self.rma_align_coef}")
        if not (math.isfinite(float(self.phase1_readout_lr_mult)) and float(self.phase1_readout_lr_mult) > 0.0):
            raise ValueError(f"phase1_readout_lr_mult must be > 0, got {self.phase1_readout_lr_mult}")
        if not (math.isfinite(float(self.phase1_p_stu_max)) and 0.0 <= float(self.phase1_p_stu_max) <= 1.0):
            raise ValueError(f"phase1_p_stu_max must be in [0.0, 1.0], got {self.phase1_p_stu_max}")
        if int(self.phase1_p_stu_ramp) < 0:
            raise ValueError(f"phase1_p_stu_ramp must be >= 0, got {self.phase1_p_stu_ramp}")
        if not (math.isfinite(float(self.phase1_quiet_weight)) and float(self.phase1_quiet_weight) >= 0.0):
            raise ValueError(f"phase1_quiet_weight must be finite and >= 0, got {self.phase1_quiet_weight}")
        self.phase1_dual_rollout = bool(self.phase1_dual_rollout)
        for _dn in ("phase1_dual_w_min", "phase1_dual_w_max", "phase1_dual_self_anchor", "phase1_dual_dagger_mult"):
            _dv = float(getattr(self, _dn))
            if not (math.isfinite(_dv) and _dv >= 0.0):
                raise ValueError(f"{_dn} must be finite and >= 0, got {getattr(self, _dn)}")
            setattr(self, _dn, _dv)
        if self.phase1_dual_w_max < self.phase1_dual_w_min:
            raise ValueError(
                f"phase1_dual_w_max ({self.phase1_dual_w_max}) must be >= phase1_dual_w_min ({self.phase1_dual_w_min})"
            )
        self.phase1_best_of_3 = bool(self.phase1_best_of_3)
        if self.phase1_best_of_3 and self.phase1_teacher == "priv_teacher":
            raise ValueError("phase1_best_of_3 requires phase1_teacher in ('omniplan', 'oracle'), got 'priv_teacher'")
        _b3_m = float(self.phase1_best_of_3_ora_margin)
        if not (math.isfinite(_b3_m) and 0.0 <= _b3_m < 1.0):
            raise ValueError(f"phase1_best_of_3_ora_margin must be finite in [0.0, 1.0), got {self.phase1_best_of_3_ora_margin}")
        self.phase1_best_of_3_ora_margin = _b3_m
        _b3_d = float(self.phase1_best_of_3_damping)
        if not (math.isfinite(_b3_d) and 0.0 < _b3_d <= 1.0):
            raise ValueError(f"phase1_best_of_3_damping must be finite in (0.0, 1.0], got {self.phase1_best_of_3_damping}")
        self.phase1_best_of_3_damping = _b3_d
        _fref_p = float(self.phase1_frozen_ref_prob)
        if not (math.isfinite(_fref_p) and 0.0 <= _fref_p <= 1.0):
            raise ValueError(f"phase1_frozen_ref_prob must be finite in [0.0, 1.0], got {self.phase1_frozen_ref_prob}")
        self.phase1_frozen_ref_prob = _fref_p
        if _fref_p > 0.0 and not (self.phase1_frozen_ref_ckpt and str(self.phase1_frozen_ref_ckpt).strip()):
            raise ValueError("phase1_frozen_ref_prob > 0 requires non-empty phase1_frozen_ref_ckpt")
        self.phase1_b3_balanced = bool(self.phase1_b3_balanced)
        if str(self.b3_profile) not in ("legacy", DAY1_WIRED_RICH_PROFILE):
            raise ValueError(f"Unsupported b3_profile={self.b3_profile!r}; valid: ('legacy', {DAY1_WIRED_RICH_PROFILE!r})")
        self.b3_profile = str(self.b3_profile)  # type: ignore[assignment]
        if str(self.warm_history_mode) not in ("auto", "legacy", "natural_rich"):
            raise ValueError(
                f"Unsupported warm_history_mode={self.warm_history_mode!r}; valid: ('auto', 'legacy', 'natural_rich')"
            )
        self.warm_history_mode = str(self.warm_history_mode)  # type: ignore[assignment]
        _et_p = float(self.phase1_event_timing_aug_prob)
        if not (math.isfinite(_et_p) and 0.0 <= _et_p <= 1.0):
            raise ValueError(f"phase1_event_timing_aug_prob must be finite in [0.0, 1.0], got {self.phase1_event_timing_aug_prob}")
        self.phase1_event_timing_aug_prob = _et_p
        self.handover_curriculum = bool(self.handover_curriculum)
        if self.handover_prior_mix is not None:
            self.handover_prior_mix = parse_handover_prior_mix(self.handover_prior_mix)
        _hc_p = float(self.handover_continuous_scale_prob)
        if not (math.isfinite(_hc_p) and 0.0 <= _hc_p <= 1.0):
            raise ValueError(f"handover_continuous_scale_prob must be in [0.0, 1.0], got {self.handover_continuous_scale_prob}")
        self.handover_continuous_scale_prob = _hc_p
        if int(self.handover_max_loops) < 2:
            raise ValueError(f"handover_max_loops must be >= 2, got {self.handover_max_loops}")
        self.handover_max_loops = int(self.handover_max_loops)
        self.edge_log_n_margin = bool(self.edge_log_n_margin)
        _em_c = float(self.edge_log_n_margin_coef)
        if not (math.isfinite(_em_c) and _em_c >= 0.0):
            raise ValueError(f"edge_log_n_margin_coef must be finite and >= 0.0, got {self.edge_log_n_margin_coef}")
        self.edge_log_n_margin_coef = _em_c
        self.edge_phys_log_n = bool(self.edge_phys_log_n)
        self.single_slot_mv = bool(self.single_slot_mv)
        self.compact_ms = bool(self.compact_ms)
        self.shape_bucketing = bool(self.shape_bucketing)
        self.cuda_graph_rollout = bool(self.cuda_graph_rollout)
        self.b3_fastpath = bool(self.b3_fastpath)
        if self.phase2_algo not in ("rloo", "aac"):
            raise ValueError(f"Unsupported phase2_algo={self.phase2_algo!r}; valid: ('rloo', 'aac')")
        if self.phase2_algo == "rloo" and int(self.phase2_groups) < 2 and self.stage in ("all", "phase2") and int(self.phase2_iters) > 0:
            raise ValueError(f"phase2_groups must be >= 2 for LOO RLOO, got {self.phase2_groups}")
        if self.phase2_algo == "aac" and bool(self.phase2_anchor_fork):
            raise ValueError("phase2_anchor_fork is RLOO-only and cannot be used with phase2_algo='aac'")
        if not (0.0 <= float(self.phase2_gae_lambda) <= 1.0):
            raise ValueError(f"phase2_gae_lambda must be in [0.0, 1.0], got {self.phase2_gae_lambda}")
        if not (math.isfinite(float(self.phase2_critic_lr)) and float(self.phase2_critic_lr) > 0.0):
            raise ValueError(f"phase2_critic_lr must be > 0, got {self.phase2_critic_lr}")
        if float(self.phase2_critic_coef) < 0.0 or not math.isfinite(float(self.phase2_critic_coef)):
            raise ValueError(f"phase2_critic_coef must be finite and >= 0, got {self.phase2_critic_coef}")
        if int(self.phase2_critic_warmup) < 0:
            raise ValueError(f"phase2_critic_warmup must be >= 0, got {self.phase2_critic_warmup}")
        if int(self.phase2_critic_epochs) < 1:
            raise ValueError(f"phase2_critic_epochs must be >= 1, got {self.phase2_critic_epochs}")
        if int(self.phase2_critic_d) < 32 or int(self.phase2_critic_layers) < 1:
            raise ValueError(f"Invalid critic dimensions: d={self.phase2_critic_d}, layers={self.phase2_critic_layers}")
        if int(self.phase2_tail_horizon) < 0:
            raise ValueError(f"phase2_tail_horizon must be >= 0, got {self.phase2_tail_horizon}")
        if self.phase2_tail_choices is not None:
            self.phase2_tail_choices = tuple(int(k) for k in self.phase2_tail_choices) or None
            if self.phase2_tail_choices and any(k < 0 for k in self.phase2_tail_choices):
                raise ValueError(f"phase2_tail_choices entries must be >= 0, got {self.phase2_tail_choices}")
        if not (0.0 <= float(self.phase2_late_fork_prob) <= 1.0):
            raise ValueError(f"phase2_late_fork_prob must be in [0.0, 1.0], got {self.phase2_late_fork_prob}")
        if int(self.phase2_amp_burst_steps) < 0:
            raise ValueError(f"phase2_amp_burst_steps must be >= 0, got {self.phase2_amp_burst_steps}")
        if not (0.0 <= float(self.phase2_amp_burst_corr) <= 0.95):
            raise ValueError(f"phase2_amp_burst_corr must be in [0.0, 0.95], got {self.phase2_amp_burst_corr}")
        if int(self.phase2_explore_window) < 0:
            raise ValueError(f"phase2_explore_window must be >= 0, got {self.phase2_explore_window}")
        if (bool(self.phase2_anchor_fork) or int(self.phase2_explore_window) > 0) and int(self.phase2_amp_burst_steps) > 0 and float(self.phase2_amp_burst_corr) > 0.0:
            raise ValueError("phase2_anchor_fork/phase2_explore_window cannot be combined with phase2_amp_burst")
        if float(self.phase2_std_min) <= 0.0 or float(self.phase2_std_min) >= float(self.phase2_std_max):
            raise ValueError(f"Invalid phase2_std bounds: [{self.phase2_std_min}, {self.phase2_std_max}]")
        if float(self.phase2_outer_pi_kl_mult) < 0.0:
            raise ValueError(f"phase2_outer_pi_kl_mult must be >= 0, got {self.phase2_outer_pi_kl_mult}")
        if not (math.isfinite(float(self.phase2_quiet_kl_mult)) and float(self.phase2_quiet_kl_mult) >= 0.0):
            raise ValueError(f"phase2_quiet_kl_mult must be finite and >= 0, got {self.phase2_quiet_kl_mult}")
        if not (math.isfinite(float(self.phase2_aux_coef)) and float(self.phase2_aux_coef) >= 0.0):
            raise ValueError(f"phase2_aux_coef must be finite and >= 0, got {self.phase2_aux_coef}")
        if float(self.phase2_teacher_anneal_from) < 0.0 or float(self.phase2_teacher_anneal_to) < 0.0:
            raise ValueError(
                f"phase2_teacher_anneal bounds must be >= 0, got ({self.phase2_teacher_anneal_from}, {self.phase2_teacher_anneal_to})"
            )
        if float(self.update_mem_budget_units) < 0.0:
            raise ValueError(f"update_mem_budget_units must be >= 0, got {self.update_mem_budget_units}")
        if float(self.update_mem_budget_units_nogc) < 0.0:
            raise ValueError(f"update_mem_budget_units_nogc must be >= 0, got {self.update_mem_budget_units_nogc}")
        if not (math.isfinite(float(self.aux_coef)) and float(self.aux_coef) >= 0.0):
            raise ValueError(f"aux_coef must be finite and >= 0, got {self.aux_coef}")
        if self.aux_coef_final is not None:
            _af = float(self.aux_coef_final)
            if not (math.isfinite(_af) and _af >= 0.0):
                raise ValueError(f"aux_coef_final must be finite and >= 0, got {self.aux_coef_final}")
            self.aux_coef_final = _af
        if not (math.isfinite(float(self.sel_bce_coef)) and float(self.sel_bce_coef) >= 0.0):
            raise ValueError(f"sel_bce_coef must be finite and >= 0, got {self.sel_bce_coef}")
        if self.sel_bce_coef_final is not None:
            _sf = float(self.sel_bce_coef_final)
            if not (math.isfinite(_sf) and _sf >= 0.0):
                raise ValueError(f"sel_bce_coef_final must be finite and >= 0, got {self.sel_bce_coef_final}")
            self.sel_bce_coef_final = _sf
        self.grad_share_every = int(self.grad_share_every)
        if self.grad_share_every < 0:
            raise ValueError(f"grad_share_every must be >= 0, got {self.grad_share_every}")
        self.aux_sprof_symlog = bool(self.aux_sprof_symlog)
        if not (math.isfinite(float(self.matched_wiring_swap_prob)) and 0.0 <= float(self.matched_wiring_swap_prob) <= 1.0):
            raise ValueError(f"matched_wiring_swap_prob must be in [0.0, 1.0], got {self.matched_wiring_swap_prob}")
        self.matched_wiring_swap_prob = float(self.matched_wiring_swap_prob)
        self.b3_allow_cold_dual_oracle = bool(self.b3_allow_cold_dual_oracle)
        self.b3_strict_cascade_visibility = bool(self.b3_strict_cascade_visibility)
        self.phase1_long_horizon_every = int(self.phase1_long_horizon_every)
        if self.phase1_long_horizon_every < 0:
            raise ValueError(
                f"phase1_long_horizon_every must be >= 0, got {self.phase1_long_horizon_every}"
            )
        self.phase1_long_horizon_segments = int(self.phase1_long_horizon_segments)
        if self.phase1_long_horizon_segments < 1:
            raise ValueError(
                f"phase1_long_horizon_segments must be >= 1, got {self.phase1_long_horizon_segments}"
            )
        _lh_bs = float(self.phase1_long_horizon_batch_scale)
        if not (math.isfinite(_lh_bs) and 0.0 < _lh_bs <= 1.0):
            raise ValueError(
                f"phase1_long_horizon_batch_scale must be finite in (0.0, 1.0], got {self.phase1_long_horizon_batch_scale}"
            )
        self.phase1_long_horizon_batch_scale = _lh_bs
        self.b3_all_trip_survival_tiebreak = bool(self.b3_all_trip_survival_tiebreak)
        self.b3_survival_margin_steps = max(1, int(self.b3_survival_margin_steps))
        self.b3_survival_min_steps = max(1, int(self.b3_survival_min_steps))
        self.b3_survival_crash_tail_steps = max(0, int(self.b3_survival_crash_tail_steps))
        _swc = float(self.b3_survival_weight_cap)
        if not (math.isfinite(_swc) and 0.0 < _swc <= 1.0):
            raise ValueError(f"b3_survival_weight_cap must be in (0.0, 1.0], got {self.b3_survival_weight_cap}")
        self.b3_survival_weight_cap = _swc
        self.selective_graph = bool(self.selective_graph)
        if str(self.obs_version) not in VALID_OBS_VERSIONS:
            raise ValueError(f"Unsupported obs_version={self.obs_version!r}; valid: {VALID_OBS_VERSIONS}")
        if str(self.action_space) not in VALID_ACTION_SPACES:
            raise ValueError(f"Unsupported action_space={self.action_space!r}; valid: {VALID_ACTION_SPACES}")
        if str(self.edge_gate_mode) not in VALID_EDGE_GATE_MODES:
            raise ValueError(f"Unsupported edge_gate_mode={self.edge_gate_mode!r}; valid: {VALID_EDGE_GATE_MODES}")
        if str(self.edge_prior_mode) not in VALID_EDGE_PRIOR_MODES:
            raise ValueError(f"Unsupported edge_prior_mode={self.edge_prior_mode!r}; valid: {VALID_EDGE_PRIOR_MODES}")
        self.use_latent_coord_v2 = bool(self.use_latent_coord_v2)
        ep_m = str(self.edge_pipe_mode).strip()
        if ep_m not in VALID_EDGE_PIPE_MODES:
            raise ValueError(f"Unsupported edge_pipe_mode={self.edge_pipe_mode!r}; valid: {VALID_EDGE_PIPE_MODES}")
        self.edge_pipe_mode = ep_m  # type: ignore[assignment]
        self.gauge_invariance_aug = bool(self.gauge_invariance_aug)
        if not (math.isfinite(float(self.gauge_aug_prob)) and 0.0 <= float(self.gauge_aug_prob) <= 1.0):
            raise ValueError(f"gauge_aug_prob must be in [0.0, 1.0], got {self.gauge_aug_prob}")
        if not (math.isfinite(float(self.paired_recovery_prob)) and 0.0 <= float(self.paired_recovery_prob) <= 1.0):
            raise ValueError(f"paired_recovery_prob must be in [0.0, 1.0], got {self.paired_recovery_prob}")
        self.paired_recovery_prob = float(self.paired_recovery_prob)
        if int(self.paired_recovery_horizon) < 1:
            raise ValueError(f"paired_recovery_horizon must be >= 1, got {self.paired_recovery_horizon}")
        self.paired_recovery_horizon = int(self.paired_recovery_horizon)
        if int(self.paired_recovery_max_units) < 1:
            raise ValueError(f"paired_recovery_max_units must be >= 1, got {self.paired_recovery_max_units}")
        self.paired_recovery_max_units = int(self.paired_recovery_max_units)
        if not (math.isfinite(float(self.paired_recovery_diff_coef)) and float(self.paired_recovery_diff_coef) >= 0.0):
            raise ValueError(f"paired_recovery_diff_coef must be finite and >= 0, got {self.paired_recovery_diff_coef}")
        self.paired_recovery_diff_coef = float(self.paired_recovery_diff_coef)
        if int(self.paired_recovery_id_ticks) < 1:
            raise ValueError(f"paired_recovery_id_ticks must be >= 1, got {self.paired_recovery_id_ticks}")
        self.paired_recovery_id_ticks = int(self.paired_recovery_id_ticks)
        self.oracle_replan_every = max(1, int(self.oracle_replan_every))
        self.oracle_replan_every_stu = max(1, int(self.oracle_replan_every_stu))
        if not (math.isfinite(float(self.oracle_stu_dev_tol)) and float(self.oracle_stu_dev_tol) >= 0.0):
            raise ValueError(f"oracle_stu_dev_tol must be finite and >= 0, got {self.oracle_stu_dev_tol}")
        self.wired_closed_loop_aux = bool(self.wired_closed_loop_aux)
        self.wired_closed_loop_oracle = bool(self.wired_closed_loop_oracle)
        self.omni_wcl_outer_pi = bool(self.omni_wcl_outer_pi)
        self.omni_wcl_whole_unit = bool(self.omni_wcl_whole_unit)
        if self.omni_wcl_whole_unit:
            self.omni_wcl_outer_pi = True
        if not (math.isfinite(float(self.omni_wcl_tanh_cap)) and float(self.omni_wcl_tanh_cap) >= 0.0):
            raise ValueError(f"omni_wcl_tanh_cap must be finite and >= 0.0, got {self.omni_wcl_tanh_cap}")
        self.omni_wcl_tanh_cap = float(self.omni_wcl_tanh_cap)
        self.full_eval_steps = tuple(sorted({int(s) for s in self.full_eval_steps if int(s) > 0}))
        self.phase2_prefix_choices = tuple(max(0, int(k)) for k in self.phase2_prefix_choices) or (0, 32, 64, 128)

    @property
    def effective_warm_history_mode(self) -> Literal["legacy", "natural_rich"]:
        if self.warm_history_mode == "auto":
            return "natural_rich" if self.b3_profile == DAY1_WIRED_RICH_PROFILE else "legacy"
        return self.warm_history_mode  # type: ignore[return-value]

    @property
    def planned_total_steps(self) -> int:
        if self.stage == "phase1":
            return max(0, int(self.phase1_iters))
        if self.stage == "phase2":
            return max(0, int(self.phase2_iters))
        return max(0, int(self.phase1_iters)) + max(0, int(self.phase2_iters))

    def to_m6_config(self) -> M6Config:
        return M6Config(
            size=self.size,
            max_lag=int(self.max_lag),
            temp_window=int(self.temp_window),
            selective_graph=bool(self.selective_graph),
            obs_version=str(self.obs_version),
            action_space=str(self.action_space),
            edge_gate_mode=str(self.edge_gate_mode),
            edge_prior_mode=str(self.edge_prior_mode),
            phys_log_n=bool(self.edge_phys_log_n),
            use_latent_coord_v2=bool(self.use_latent_coord_v2),
            edge_pipe_mode=str(self.edge_pipe_mode),
            single_slot_mv=bool(self.single_slot_mv),
        )

    def to_m7_deep_config(self) -> M7DeepConfig:
        kw: dict[str, Any] = {
            "max_lag": int(self.max_lag),
            "temp_window": int(self.temp_window),
            "selective_graph": bool(self.selective_graph),
            "obs_version": str(self.obs_version),
            "action_space": str(self.action_space),
            "edge_gate_mode": str(self.edge_gate_mode),
            "edge_prior_mode": str(self.edge_prior_mode),
            "phys_log_n": bool(self.edge_phys_log_n),
            "single_slot_mv": bool(self.single_slot_mv),
        }
        if self.box_v2_linear is not None:
            kw["box_v2_linear"] = float(self.box_v2_linear)
        if self.box_v2_cubic is not None:
            kw["box_v2_cubic"] = float(self.box_v2_cubic)
        return M7DeepConfig.from_preset(str(self.m7_preset), **kw)

    def to_policy_config(self) -> Union[M6Config, M7DeepConfig]:
        return self.to_m7_deep_config() if self.arch == "m7_deep" else self.to_m6_config()

    def to_phase1_ticket_config(self) -> SearchDistillConfig:
        return SearchDistillConfig(
            size="small", batch_size=int(self.phase1_batch_size), max_batch_24=int(self.max_batch_24),
            max_batch_48=int(self.max_batch_48), max_batch_mech=int(self.max_batch_mech),
            max_batch_mech_heavy=int(self.max_batch_mech_heavy), max_batch_comp=int(self.max_batch_comp),
            max_batch_mother=int(self.max_batch_mother), episode_steps=int(self.episode_steps),
            max_prehistory=int(self.max_prehistory), use_work_order=bool(self.use_work_order),
            use_mother_graph=bool(self.use_mother_graph), include_siso=bool(self.include_siso),
            guard_mode=self.guard_mode,
            seed=int(self.seed), prioritize_long_cross=True,
            ticket_hash_mode=getattr(self, "ticket_hash_mode", "full"),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_suites"] = list(self.eval_suites)
        d["full_eval_steps"] = list(self.full_eval_steps)
        d["phase2_prefix_choices"] = list(self.phase2_prefix_choices)
        d["phase2_tail_choices"] = list(self.phase2_tail_choices) if self.phase2_tail_choices is not None else None
        return d


def phase1_student_prob(step: int, *, p_max: float = 0.60, ramp: int = 70) -> float:
    """Smooth DAgger `p_student`: 0 for 1..10 or every 4th step, linear 0->p_max over 11..10+ramp, hold p_max."""
    pm = float(p_max)
    s = int(step)
    if pm <= 0.0 or s <= 10 or (s % 4 == 0):
        return 0.0
    r = int(ramp)
    if r <= 0:
        return pm
    return (pm * float(s - 10) / float(r)) if s <= (10 + r) else pm


def phase1_lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int = 10, min_ratio: float = 0.15) -> float:
    """Linear warmup over `1..warmup_steps` then cosine decay to `min_ratio * base_lr`."""
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    w = max(0, min(int(warmup_steps), tot))
    if w > 0 and s <= w:
        return float(base_lr) * float(s) / float(w)
    if tot <= w:
        return float(base_lr)
    prog = min(1.0, max(0.0, float(s - w) / float(max(1, tot - w))))
    return float(base_lr) * (float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _phase1_scheduled_coef(start: float, final: Optional[float], step: int, total_steps: int) -> float:
    """Linear Phase 1 schedule from `start` at step 1 to `final` at `total_steps` (`final=None` returns `start`)."""
    s0 = float(start)
    if final is None:
        return s0
    sf = float(final)
    tot = int(total_steps)
    if tot <= 1:
        return sf
    prog = min(1.0, max(0.0, float(int(step) - 1) / float(tot - 1)))
    return s0 + (sf - s0) * prog


def _phase1_is_long_horizon_step(step: int, every: int, seed: int = 0) -> bool:
    """Stateless de-aliased super-block permutation schedule for Phase 1 long-horizon steps.

    Preserves exact `1 / every` frequency per `every`-step sub-block while hitting each
    curriculum slot `(step - 1) % every` exactly once per `every * every`-step super-block,
    eliminating modulo phase-aliasing against 4-slot curricula (e.g. `day1_wired_rich`).
    """
    ev = int(every)
    s = int(step)
    if ev <= 0 or s <= 0:
        return False
    if ev == 1:
        return True
    idx0 = s - 1
    sub_block, pos_in_sub = divmod(idx0, ev)
    super_block, sub_in_super = divmod(sub_block, ev)
    perm = list(range(ev))
    random.Random(_mix_hash(int(seed), int(super_block), "m6_lh_perm_v1")).shuffle(perm)
    return pos_in_sub == perm[sub_in_super]


def _policy_term_grad_norm(
    term: Optional[torch.Tensor],
    policy_params: Sequence[nn.Parameter],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Exact L2 norm `||∇_policy term||_2` on the live graph (`retain_graph=True`, zero `.item()` syncs)."""
    sq_sum = torch.zeros((), device=device, dtype=torch.float32)
    if term is None or (not policy_params) or (not term.requires_grad):
        return sq_sum
    grads = torch.autograd.grad(term, policy_params, retain_graph=True, allow_unused=True)
    for g in grads:
        if g is not None:
            sq_sum = sq_sum + torch.linalg.vector_norm(g.detach(), dtype=torch.float32).square()
    del grads
    return sq_sum.sqrt()


def _m6_unit_mem_cost(
    n_cv: int,
    n_mv: int,
    seq_len: int,
    cfg: M6TrainConfig,
    *,
    m6_cfg: Optional[Union[M6Config, M7DeepConfig]] = None,
    compact_ms: bool = False,
) -> float:
    """Compute per-unit activation memory cost units for `(T, C, M)` scaled to flagship `(1536, 320)`."""
    mc = m6_cfg if m6_cfg is not None else cfg.to_policy_config()
    c, m, t = max(1, int(n_cv)), max(1, int(n_mv)), max(1, int(seq_len))
    ms_mult = 1 if (bool(getattr(mc, "single_slot_mv", False)) or bool(compact_ms)) else 2
    return float(t) * (
        float(c + ms_mult * m) * (float(mc.d_ch) / 1536.0)
        + 0.08 * float(c * ms_mult * m) * (float(mc.d_edge) / 320.0)
    )


def resolve_micro_batch(
    n_cv: int,
    cfg: M6TrainConfig,
    *,
    n_mv: Optional[int] = None,
    seq_len: Optional[int] = None,
    m6_cfg: Optional[Union[M6Config, M7DeepConfig]] = None,
    use_grad_ckpt: Optional[bool] = None,
    compact_ms: bool = False,
) -> int:
    """Shape- and `(T, C, M)` memory-budget-aware micro-batch cap (backwards-compatible when `n_mv`/`seq_len` omitted)."""
    if n_mv is not None and seq_len is not None:
        is_ss = bool(getattr(m6_cfg, "single_slot_mv", False)) if m6_cfg is not None else bool(cfg.single_slot_mv)
        ms_eff = int(n_mv) if (is_ss or bool(compact_ms)) else (2 * int(n_mv))
        if int(n_cv) * ms_eff > 2400:
            return 1
    if int(n_cv) >= 40:
        mb_cap = max(1, min(int(cfg.update_micro_batch), int(cfg.update_micro_batch_48)))
    elif int(n_cv) >= 20:
        mb_cap = max(1, min(int(cfg.update_micro_batch), int(cfg.update_micro_batch_24)))
    else:
        mb_cap = max(1, int(cfg.update_micro_batch))
    base_budget = float(cfg.update_mem_budget_units)
    if n_mv is None or seq_len is None or base_budget <= 0.0:
        return mb_cap
    gc = (
        bool(use_grad_ckpt)
        if use_grad_ckpt is not None
        else should_use_grad_ckpt(
            n_cv, n_mv, cfg, seq_len=seq_len, m6_cfg=m6_cfg, compact_ms=compact_ms
        )
    )
    budget = base_budget if gc else float(cfg.update_mem_budget_units_nogc)
    if budget <= 0.0:
        return mb_cap
    unit_cost = _m6_unit_mem_cost(n_cv, n_mv, seq_len, cfg, m6_cfg=m6_cfg, compact_ms=compact_ms)
    raw = int(budget // max(unit_cost, 1.0))
    mb_mem = 1 if raw <= 1 else (1 << (raw.bit_length() - 1))
    return max(1, min(mb_cap, mb_mem))


def should_use_grad_ckpt(
    n_cv: int,
    n_mv: int,
    cfg: M6TrainConfig,
    *,
    seq_len: Optional[int] = None,
    m6_cfg: Optional[Union[M6Config, M7DeepConfig]] = None,
    compact_ms: bool = False,
) -> bool:
    """Enable per-block grad checkpointing on large graphs or when activation memory exceeds `update_mem_budget_units_nogc`."""
    if cfg.grad_ckpt is not None:
        return bool(cfg.grad_ckpt)
    is_ss = bool(getattr(m6_cfg, "single_slot_mv", False)) if m6_cfg is not None else bool(cfg.single_slot_mv)
    ms_mult = 1 if (is_ss or bool(compact_ms)) else 2
    node_over = (int(n_cv) + ms_mult * int(n_mv)) >= int(cfg.grad_ckpt_min_nodes)
    if node_over or seq_len is None:
        return node_over
    budget_nogc = float(cfg.update_mem_budget_units_nogc)
    if budget_nogc <= 0.0:
        return False
    return _m6_unit_mem_cost(n_cv, n_mv, seq_len, cfg, m6_cfg=m6_cfg, compact_ms=compact_ms) > budget_nogc


def build_m6_optimizer(
    policy: M6Policy,
    aux_heads: Optional[M6AuxPhysicsHeads] = None,
    *,
    rma_align_head: Optional[nn.Module] = None,
    lr: float = 1.5e-4,
    muon_lr_mult: float = 2.0,
    routing_lr_mult: float = 3.0,
    readout_lr_mult: float = 0.5,
    weight_decay: float = 1e-2,
) -> MuonAdamW:
    """MuonAdamW covering 100% of trainable params with routing boost & isolated μP readout pools."""
    muon_ps: list[nn.Parameter] = []
    muon_route_ps: list[nn.Parameter] = []
    adam_wd_ps: list[nn.Parameter] = []
    adam_no_wd_ps: list[nn.Parameter] = []
    adam_route_wd_ps: list[nn.Parameter] = []
    adam_route_fanin_wd_ps: list[nn.Parameter] = []
    adam_route_no_wd_ps: list[nn.Parameter] = []
    readout_mu_ps: list[nn.Parameter] = []
    readout_ls_ps: list[nn.Parameter] = []
    seen: set[int] = set()
    ls_lr_mult = min(1.0, 256.0 / float(policy.cfg.d_ch))
    mu_route_mult = float(muon_lr_mult) * 1.5
    route_fanin_mult = float(routing_lr_mult) * ls_lr_mult

    for name, p in policy.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith(_READOUT_MU_PFX):
            readout_mu_ps.append(p)
        elif name.startswith(_READOUT_LS_PFX):
            readout_ls_ps.append(p)
        elif any(tok in name for tok in _ROUTING_MUON_TOKENS):
            if p.ndim == 2 and min(p.shape) >= 16:
                muon_route_ps.append(p)
            elif p.ndim >= 2:
                adam_route_wd_ps.append(p)
            else:
                adam_no_wd_ps.append(p)
        elif any(tok in name for tok in _ROUTING_ADAM_TOKENS):
            if p.ndim >= 2 and p.shape[-1] == int(policy.cfg.d_ch):
                adam_route_fanin_wd_ps.append(p)
            elif p.ndim >= 2:
                adam_route_wd_ps.append(p)
            else:
                adam_route_no_wd_ps.append(p)
        elif p.ndim < 2:
            adam_no_wd_ps.append(p)
        elif p.ndim == 2 and min(p.shape) >= 16 and not name.startswith(_MUON_EXCLUDE):
            muon_ps.append(p)
        else:
            adam_wd_ps.append(p)
    for extra_mod in (aux_heads, rma_align_head):
        if extra_mod is not None:
            for _, p in extra_mod.named_parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                (adam_wd_ps if p.ndim >= 2 else adam_no_wd_ps).append(p)
    groups = [
        dict(params=muon_ps, kind="muon", lr=float(lr) * float(muon_lr_mult), lr_mult=float(muon_lr_mult), weight_decay=float(weight_decay), momentum=0.95),
        dict(params=muon_route_ps, kind="muon", lr=float(lr) * mu_route_mult, lr_mult=mu_route_mult, weight_decay=float(weight_decay), momentum=0.95),
        dict(params=adam_wd_ps, kind="adamw", lr=float(lr), lr_mult=1.0, weight_decay=float(weight_decay), betas=(0.9, 0.95)),
        dict(params=adam_no_wd_ps, kind="adamw", lr=float(lr), lr_mult=1.0, weight_decay=0.0, betas=(0.9, 0.95)),
        dict(params=adam_route_wd_ps, kind="adamw", lr=float(lr) * float(routing_lr_mult), lr_mult=float(routing_lr_mult), weight_decay=float(weight_decay), betas=(0.9, 0.95)),
        dict(params=adam_route_fanin_wd_ps, kind="adamw", lr=float(lr) * route_fanin_mult, lr_mult=route_fanin_mult, weight_decay=float(weight_decay), betas=(0.9, 0.95)),
        dict(params=adam_route_no_wd_ps, kind="adamw", lr=float(lr) * float(routing_lr_mult), lr_mult=float(routing_lr_mult), weight_decay=0.0, betas=(0.9, 0.95)),
        dict(params=readout_mu_ps, kind="adamw", lr=float(lr) * float(readout_lr_mult), lr_mult=float(readout_lr_mult), weight_decay=0.0, betas=(0.9, 0.95), is_readout=True),
        dict(params=readout_ls_ps, kind="adamw", lr=float(lr) * ls_lr_mult, lr_mult=ls_lr_mult, weight_decay=0.0, betas=(0.9, 0.95), is_readout=True),
    ]
    return MuonAdamW([g for g in groups if g["params"]], lr=float(lr))


def build_phase2_optimizer(
    policy: M6Policy,
    aux_heads: Optional[M6AuxPhysicsHeads] = None,
    *,
    lr: float = 3e-5,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """Decoupled AdamW for Phase 2 PPO fine-tuning (zero weight decay on readout & 1D, exact μP readout scaling)."""
    wd_ps, no_wd_ps, readout_mu_ps, readout_ls_ps = [], [], [], []
    seen: set[int] = set()
    ls_lr_mult = min(1.0, 256.0 / float(policy.cfg.d_ch))
    for name, p in policy.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith(_READOUT_MU_PFX):
            readout_mu_ps.append(p)
        elif name.startswith(_READOUT_LS_PFX):
            readout_ls_ps.append(p)
        elif p.ndim < 2:
            no_wd_ps.append(p)
        else:
            wd_ps.append(p)
    if aux_heads is not None:
        for _, p in aux_heads.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (wd_ps if p.ndim >= 2 else no_wd_ps).append(p)
    groups = [
        dict(params=wd_ps, lr=float(lr), lr_mult=1.0, weight_decay=float(weight_decay)),
        dict(params=no_wd_ps, lr=float(lr), lr_mult=1.0, weight_decay=0.0),
        dict(params=readout_mu_ps, lr=float(lr) * 0.5, lr_mult=0.5, weight_decay=0.0, is_readout=True),
        dict(params=readout_ls_ps, lr=float(lr) * ls_lr_mult, lr_mult=ls_lr_mult, weight_decay=0.0, is_readout=True),
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=float(lr), betas=(0.9, 0.99))


def _clip_m6_grads(opt: torch.optim.Optimizer, clip: float) -> float:
    """Clip gradients independently across Muon, non-readout AdamW trunk, and readout pools."""
    if isinstance(opt, MuonAdamW):
        mu = [p for g in opt.param_groups if g.get("kind") == "muon" for p in g["params"] if p.grad is not None]
        ad_tr = [p for g in opt.param_groups if g.get("kind") != "muon" and not g.get("is_readout") for p in g["params"] if p.grad is not None]
        ad_ro = [p for g in opt.param_groups if g.get("kind") != "muon" and g.get("is_readout") for p in g["params"] if p.grad is not None]
        gm = float(torch.nn.utils.clip_grad_norm_(mu, float(clip)).item()) if mu else 0.0
        gt = float(torch.nn.utils.clip_grad_norm_(ad_tr, float(clip)).item()) if ad_tr else 0.0
        gr = float(torch.nn.utils.clip_grad_norm_(ad_ro, float(clip)).item()) if ad_ro else 0.0
        return math.sqrt(gm * gm + gt * gt + gr * gr)
    ad_tr = [p for g in opt.param_groups if not g.get("is_readout") for p in g["params"] if p.grad is not None]
    ad_ro = [p for g in opt.param_groups if g.get("is_readout") for p in g["params"] if p.grad is not None]
    if ad_ro:
        gt = float(torch.nn.utils.clip_grad_norm_(ad_tr, float(clip)).item()) if ad_tr else 0.0
        gr = float(torch.nn.utils.clip_grad_norm_(ad_ro, float(clip)).item()) if ad_ro else 0.0
        return math.hypot(gt, gr)
    return float(torch.nn.utils.clip_grad_norm_(ad_tr, float(clip)).item()) if ad_tr else 0.0


def phase2_ema_tau(ema_tau: float, updates_per_iter: int) -> float:
    """Scale single per-iter Phase 2 EMA tau to match Phase 1's `updates_per_iter` EMA updates per step."""
    return 1.0 - (1.0 - float(ema_tau)) ** max(1, int(updates_per_iter))


def phase2_teacher_weight(p2_idx: int, total_iters: int, anneal_from: float, anneal_to: float) -> float:
    """Linearly anneal Phase 2 BC teacher weight from `anneal_from` to `anneal_to` (0.0 when disabled)."""
    if float(anneal_to) <= 0.0:
        return 0.0
    if int(total_iters) <= 1:
        return float(anneal_to)
    frac = min(1.0, max(0.0, float(int(p2_idx)) / float(int(total_iters) - 1)))
    return float(anneal_from) + frac * (float(anneal_to) - float(anneal_from))


@torch.no_grad()
def _update_ema(ema_policy: M6Policy, policy: M6Policy, tau: float) -> None:
    t = float(tau)
    buckets: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for ep, p in zip(ema_policy.parameters(), policy.parameters()):
        if ep.is_floating_point() and p.device == ep.device and p.dtype == ep.dtype:
            key = (ep.device, ep.dtype)
            if key not in buckets:
                buckets[key] = ([], [])
            buckets[key][0].append(ep.data)
            buckets[key][1].append(p.data)
        else:
            ep.data.lerp_(p.data.to(device=ep.device, dtype=ep.dtype), t)
    for dsts, srcs in buckets.values():
        torch._foreach_lerp_(dsts, srcs, t)


def _mask_obs_by_prior(obs: Mapping[str, Any], prior_b: torch.Tensor, prior_mode: str) -> Mapping[str, Any]:
    """Enforce `prior_mode` (`full|primary_only|mixed|none`) strictly on public `obs`."""
    if prior_mode == "full":
        return obs
    out = dict(obs)
    ref = obs["pairing"]
    dev = ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu")
    dt = ref.dtype if isinstance(ref, torch.Tensor) else torch.float32
    if prior_mode == "none":
        out["pairing"] = torch.zeros_like(ref) if isinstance(ref, torch.Tensor) else torch.zeros_like(torch.as_tensor(ref, dtype=dt))
        gs = obs["gain_sign"]
        out["gain_sign"] = torch.zeros_like(gs) if isinstance(gs, torch.Tensor) else torch.zeros_like(torch.as_tensor(gs, dtype=dt))
        out.pop("pair_sign", None)
        return out
    if prior_mode == "primary_only":
        out.pop("pair_sign", None)
        return out
    pr = prior_b.detach().to(device=dev, dtype=torch.float32)
    ke = (pr[..., 0] > 0.5) & (pr[..., 2] > 0.5) & (pr[..., 1].abs() > 0.5)
    mv_kn = ke.any(dim=-2)
    p_t = ref if isinstance(ref, torch.Tensor) else torch.as_tensor(ref, device=dev, dtype=dt)
    gs_t = obs["gain_sign"] if isinstance(obs["gain_sign"], torch.Tensor) else torch.as_tensor(obs["gain_sign"], device=dev, dtype=dt)
    out["pairing"] = p_t * ke.to(dtype=p_t.dtype)
    out["gain_sign"] = gs_t * mv_kn.to(device=gs_t.device, dtype=gs_t.dtype)
    if out.get("pair_sign") is not None:
        ps_t = out["pair_sign"] if isinstance(out["pair_sign"], torch.Tensor) else torch.as_tensor(out["pair_sign"], device=dev, dtype=dt)
        out["pair_sign"] = ps_t * ke.to(device=ps_t.device, dtype=ps_t.dtype)
    return out


def _slice_obs_rows(obs: Mapping[str, Any], idx: torch.Tensor, batch_size: int) -> dict[str, Any]:
    """Slice batched dim-0 tensors in public `obs` to row indices `idx`."""
    return {
        k: (v.index_select(0, idx if v.device == idx.device else idx.to(v.device))
            if (isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == batch_size) else v)
        for k, v in obs.items()
    }


def parse_handover_prior_mix(raw: Union[str, Mapping[str, float]]) -> dict[str, float]:
    """Parse and validate generalized handover prior weights across `GENERALIZED_PRIOR_MODES`."""
    if isinstance(raw, Mapping):
        items = {str(k).strip(): float(v) for k, v in raw.items()}
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return dict(DEFAULT_PRIOR_MODE_WEIGHTS)
        if s.startswith("{"):
            parsed = json.loads(s)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"handover_prior_mix JSON must decode to a dict, got {type(parsed).__name__}")
            items = {str(k).strip(): float(v) for k, v in parsed.items()}
        else:
            items = {}
            for tok in s.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if ":" in tok:
                    k, v = tok.split(":", 1)
                elif "=" in tok:
                    k, v = tok.split("=", 1)
                else:
                    raise ValueError(f"Invalid handover_prior_mix entry {tok!r}; expected 'mode:weight'")
                items[k.strip()] = float(v.strip())
    else:
        raise TypeError(f"handover_prior_mix must be a str or mapping, got {type(raw).__name__}")

    if not items:
        raise ValueError("handover_prior_mix must specify at least one prior mode weight")
    out: dict[str, float] = {}
    for k, v in items.items():
        if k not in GENERALIZED_PRIOR_MODES:
            raise ValueError(f"Unknown handover_prior_mix mode {k!r}; valid: {GENERALIZED_PRIOR_MODES}")
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"handover_prior_mix weight for {k!r} must be finite and >= 0.0, got {v!r}")
        out[k] = float(v)
    if sum(out.values()) <= 0.0:
        raise ValueError("handover_prior_mix weights must sum to > 0.0")
    return out


def _repeat_prior_disclosure_mask(mask: Optional[PriorDisclosureMask], k: int) -> Optional[PriorDisclosureMask]:
    if mask is None:
        return None
    return PriorDisclosureMask(
        mode=mask.mode,
        sign_mask=mask.sign_mask.repeat_interleave(int(k), dim=0),
        pair_mask=mask.pair_mask.repeat_interleave(int(k), dim=0),
        sign_prob=mask.sign_prob,
        pair_prob=mask.pair_prob,
    )


def _select_prior_disclosure_mask(mask: Optional[PriorDisclosureMask], idx: torch.Tensor) -> Optional[PriorDisclosureMask]:
    if mask is None:
        return None
    return PriorDisclosureMask(
        mode=mask.mode,
        sign_mask=mask.sign_mask.index_select(0, idx.to(device=mask.sign_mask.device, dtype=torch.long)).detach().clone(),
        pair_mask=mask.pair_mask.index_select(0, idx.to(device=mask.pair_mask.device, dtype=torch.long)).detach().clone(),
        sign_prob=mask.sign_prob,
        pair_prob=mask.pair_prob,
    )


def _can_use_compact_ms_from_obs(obs_m: Mapping[str, Any], *, enabled: bool) -> bool:
    """Hoisted once-per-episode check for PR #756 compact `Ms=M` fast-path (0 per-tick syncs)."""
    if not enabled:
        return False
    mm = obs_m["mv_mask"]
    gs = obs_m["gain_sign"]
    mm_t = mm if isinstance(mm, torch.Tensor) else torch.as_tensor(mm)
    gs_t = gs if isinstance(gs, torch.Tensor) else torch.as_tensor(gs, device=mm_t.device)
    any_dual = ((mm_t > 0.5) & (gs_t.to(device=mm_t.device).abs() <= 0.5)).any()
    return not bool(any_dual.item())


def _bad_compact_ms_tensor(seq: Mapping[str, Any]) -> torch.Tensor:
    """Return 0-D bool tensor that is True iff any active dual slot or time-varying sign prevents compact `Ms=M`."""
    dm_raw = seq["dual_mv"]
    dm = (dm_raw > 0.5) if dm_raw.is_floating_point() else dm_raw.to(dtype=torch.bool)
    mm_on = seq["mv_mask"] > 0.5
    ss = seq["s_sign"]
    bad = (dm & mm_on).any()
    if int(ss.shape[1]) > 1:
        bad = bad | (((ss[:, 1:] != ss[:, :1]) & mm_on[:, 1:] & mm_on[:, :1]).any())
    return bad


def _can_use_compact_ms_from_seq(seq: Mapping[str, Any], *, enabled: bool) -> bool:
    """Hoisted once-per-batch check for PR #756 compact `Ms=M` fast-path (0 per-microbatch syncs)."""
    if not enabled:
        return False
    if "compact_ms" in seq:
        return bool(seq["compact_ms"])
    return not bool(_bad_compact_ms_tensor(seq).item())


def sample_phase2_ticket(p2_idx: int, cfg: M6TrainConfig) -> SearchTicket:
    """Deterministic Phase 2 ticket; preserves `day1_wired_rich` parity when configured, else legacy deck."""
    if str(getattr(cfg, "b3_profile", "legacy")) == DAY1_WIRED_RICH_PROFILE:
        max_pre = max(int(k) for k in cfg.phase2_prefix_choices) if cfg.phase2_prefix_choices else 128
        max_b24 = min(int(cfg.phase2_batch_units), max(2, int(cfg.phase2_batch_units) // 2))
        tkt = sample_day1_wired_rich_ticket(
            int(p2_idx),
            base_seed=int(cfg.seed),
            batch_size=int(cfg.phase2_batch_units),
            max_batch_24=max_b24,
            max_batch_48=int(cfg.phase2_max_units_48),
            max_batch_mech=int(cfg.phase2_max_units_mech),
            max_prehistory=max(0, max_pre),
            prefix_choices=cfg.phase2_prefix_choices,
            use_work_order=bool(cfg.use_work_order),
            use_mother_graph=bool(cfg.use_mother_graph),
            include_siso=bool(getattr(cfg, "include_siso", True)),
            include_stitch=False,
            exclude_unstable_trip=True,
            quiet_prob=PHASE1_QUIET_PROB,
            ticket_id_offset=1_000_000,
        )
        if cfg.effective_warm_history_mode == "natural_rich":
            eff_pm = "quiet_calm" if bool(tkt.quiet) else ("cold_start" if int(tkt.prehistory_steps) <= 0 else "warm_natural")
            tkt = SearchTicket(**{**asdict(tkt), "prehistory_mode": eff_pm})
        return tkt

    bs = int(cfg.seed) + 77_000
    en_mo = bool(cfg.use_mother_graph) and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0
    dom = str(_deck_pick(_P2_DOM_20 if en_mo else _P2_DOM_NO_MO_20, p2_idx, bs, "m6_p2_dom_v1"))
    pmode: Literal["full", "primary_only", "mixed", "none"] = _deck_pick(_P2_PRIOR_20, p2_idx, bs, "m6_p2_prior_v1")
    e_seed, w_seed, a_seed = _train_seed(p2_idx, bs, "m6_p2_env"), _train_seed(p2_idx, bs, "m6_p2_wo"), _train_seed(p2_idx, bs, "m6_p2_act")
    hq, hw = _u64_float(_mix_hash(bs, p2_idx, "m6_p2_quiet")), _u64_float(_mix_hash(bs, p2_idx, "m6_p2_wired"))
    k0 = int(cfg.phase2_prefix_choices[int(_mix_hash(bs, p2_idx, "m6_p2_k0") % len(cfg.phase2_prefix_choices))])
    pre_m = "prbs" if pmode == "none" else "policy"
    t_id = 1_000_000 + int(p2_idx)  # disjoint from Phase 1 prefetcher keys

    if dom == "hflash_linear":
        use_siso = bool(getattr(cfg, "include_siso", True))
        sh = str(
            _deck_pick(
                _P2_SHAPE_SISO_20 if use_siso else _P2_SHAPE_20,
                p2_idx,
                bs,
                "m6_p2_shape_siso_v1" if use_siso else "m6_p2_shape",
            )
        )
        fam = str(_deck_pick(_P2_LIN_FAM, p2_idx, bs, "m6_p2_linfam"))
        quiet = (hq < 0.12) and (fam not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition"))
        wired = bool(cfg.use_work_order) and (hw < (0.75 if fam == "multi_fault_stress" else 0.65))
        bsz = int(cfg.phase2_max_units_48) if sh == "48x20" else (min(int(cfg.phase2_batch_units), max(2, int(cfg.phase2_batch_units) // 2)) if sh == "24x10" else int(cfg.phase2_batch_units))
        return SearchTicket(t_id, "hflash_linear", int(p2_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh], None, None, None, pmode, k0, pre_m, quiet, wired, max(1, bsz), e_seed, w_seed, a_seed)
    if dom == "hflash_mech":
        pl = str(_deck_pick(_SEARCH_MECH_PLANT_DECK, p2_idx, bs, "m6_p2_mech"))
        heavy = (M5_TRAIN_MECH_NX.get(pl, 8) >= 40) or (pl in M5_TRAIN_MECH_DAE)
        bsz = max(1, int(cfg.phase2_max_units_mech) // 2) if heavy else int(cfg.phase2_max_units_mech)
        return SearchTicket(t_id, "hflash_mech", int(p2_idx), pl, "mech", None, None, None, None, pmode, k0, pre_m, hq < 0.12, bool(cfg.use_work_order) and (hw < 0.55), max(1, min(int(cfg.phase2_batch_units), bsz)), e_seed, w_seed, a_seed)
    if dom == "hflash_mother" and en_mo:
        topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, p2_idx, bs, "m6_p2_mother"))
        return SearchTicket(t_id, "hflash_mother", int(p2_idx), f"mother:{topo}", "mother", None, None, None, topo, pmode, k0, pre_m, hq < 0.10, bool(cfg.use_work_order) and (hw < 0.60), max(1, min(int(cfg.phase2_batch_units), int(cfg.phase2_max_units_mech))), e_seed, w_seed, a_seed)
    cf, cz, ct = _deck_pick(M5_COMP_COMBOS, p2_idx, bs, "m6_p2_comp")
    return SearchTicket(t_id, "hflash_comp", int(p2_idx), f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None, int(cz), str(ct), None, pmode, k0, pre_m, hq < 0.10, bool(cfg.use_work_order) and (hw < 0.55), max(1, min(int(cfg.phase2_batch_units), int(cfg.phase2_max_units_mech))), e_seed, w_seed, a_seed)


def resolve_phase2_tail_horizon(p2_idx: int, cfg: M6TrainConfig) -> int:
    if cfg.phase2_tail_choices:
        return max(0, int(cfg.phase2_tail_choices[int(_mix_hash(int(cfg.seed) + 77_000, int(p2_idx), "m6_p2_tail") % len(cfg.phase2_tail_choices))]))
    return max(0, int(cfg.phase2_tail_horizon))


def resolve_phase2_fork_shift(p2_idx: int, tail_h: int, cfg: M6TrainConfig) -> int:
    p, h = float(cfg.phase2_late_fork_prob), int(cfg.phase2_horizon)
    if p <= 0.0 or h <= 0 or int(tail_h) < 2 * h:
        return 0
    return h if _u64_float(_mix_hash(int(cfg.seed) + 91_000, int(p2_idx), "m6_p2_lfork")) < p else 0


def _sample_phase2_amp_burst(b_u: int, g: int, gen: torch.Generator) -> torch.Tensor:
    z = torch.randn((b_u, g // 2), generator=gen, dtype=torch.float32)
    s = torch.cat((z, -z), dim=1) if (g % 2 == 0) else torch.cat((z, -z, torch.zeros((b_u, 1))), dim=1) * math.sqrt(g / float(2 * (g // 2)))
    return s.gather(1, torch.argsort(torch.rand((b_u, g), generator=gen), dim=1))


def _phase2_burst_cond_params(
    mu: torch.Tensor, sig: torch.Tensor, burst_cz: torch.Tensor, burst_dir: torch.Tensor, burst_s: float
) -> tuple[torch.Tensor, torch.Tensor]:
    act = burst_dir != 0
    return torch.where(act, mu + sig * burst_cz * burst_dir.to(dtype=mu.dtype), mu), torch.where(act, sig * float(burst_s), sig)


def _phase2_std(log_std: torch.Tensor, std_min: float, std_max: float) -> torch.Tensor:
    return float(std_min) + float(std_max - std_min) * torch.sigmoid(log_std.float() - float(LOG_STD_INIT_BIAS))


def _squashed_gaussian_log_prob(u_raw: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s = sigma.clamp_min(1e-6)
    z = (u_raw - mu) / s
    return -0.5 * (z.square() + 2.0 * torch.log(s) + math.log(2.0 * math.pi)) - 2.0 * (math.log(2.0) - u_raw - F.softplus(-2.0 * u_raw))


def _gaussian_kl(mu: torch.Tensor, sigma: torch.Tensor, mu0: torch.Tensor, sigma0: torch.Tensor) -> torch.Tensor:
    s, s0 = sigma.clamp_min(1e-6), sigma0.clamp_min(1e-6)
    return torch.log(s0 / s) + (s.square() + (mu - mu0).square()) / (2.0 * s0.square()) - 0.5


def _discounted_returns(costs: torch.Tensor, gamma: float) -> torch.Tensor:
    R = torch.zeros_like(costs, dtype=torch.float32)
    run = torch.zeros(costs.shape[0], device=costs.device, dtype=torch.float32)
    for t in range(costs.shape[1] - 1, -1, -1):
        run = -costs[:, t].float() + float(gamma) * run
        R[:, t] = run
    return R


def _compute_rloo_returns_and_advantages(
    costs: torch.Tensor, alive_pre: torch.Tensor, G: int, gamma: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact discounted returns `R_{g,t}` and alive-sibling Leave-One-Out RLOO advantages `A_{g,t}`."""
    bg, H = costs.shape
    B_u = bg // int(G)
    R = _discounted_returns(costs, gamma)
    Rg = R.reshape(B_u, int(G), H)
    a_g = alive_pre.reshape(B_u, int(G), H).to(device=costs.device, dtype=torch.bool)
    af = a_g.float()
    n_alive = af.sum(dim=1, keepdim=True)
    n_other = (n_alive - af).clamp_min(0.0)
    sum_alive = (Rg * af).sum(dim=1, keepdim=True)
    loo = (sum_alive - Rg * af) / n_other.clamp_min(1.0)
    mean_alive = sum_alive / n_alive.clamp_min(1.0)
    var_alive = ((Rg - mean_alive).square() * af).sum(dim=1, keepdim=True) / n_alive.clamp_min(1.0)
    sd = var_alive.clamp_min(0.0).sqrt()
    has_peer = a_g & (n_alive >= 1.5) & (sd > 1e-6)
    adv = torch.where(has_peer, (Rg - loo) / (sd + 1e-4), torch.zeros_like(Rg)).clamp(-5.0, 5.0)
    return R, adv.reshape(bg, H)


def _compute_anchor_returns_and_advantages(
    costs: torch.Tensor, alive_pre: torch.Tensor, G: int, gamma: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact discounted returns and noiseless-anchor (`g=0`) relative advantages (alive-masked RMS)."""
    bg, H = costs.shape
    B_u = bg // int(G)
    R = _discounted_returns(costs, gamma)
    Rg = R.reshape(B_u, int(G), H)
    a_g = alive_pre.reshape(B_u, int(G), H).to(device=costs.device, dtype=torch.bool)
    a_exp = a_g[:, 1:, :] & a_g[:, :1, :]
    diff = torch.where(a_exp, Rg[:, 1:, :] - Rg[:, :1, :], torch.zeros_like(Rg[:, 1:, :]))
    n_exp = a_exp.float().sum(dim=1, keepdim=True)
    rms = (diff.square().sum(dim=1, keepdim=True) / n_exp.clamp_min(1.0)).sqrt()
    adv_exp = torch.where(a_exp & (rms > 1e-6), diff / (rms + 1e-4), torch.zeros_like(diff)).clamp(-5.0, 5.0)
    adv = torch.cat((torch.zeros((B_u, 1, H), device=costs.device, dtype=torch.float32), adv_exp), dim=1)
    adv = torch.where(a_g, adv, torch.zeros_like(adv))
    return R, adv.reshape(bg, H)


def _expand_obs_tracker(tr: Optional[M6ObsTracker], G: int) -> Optional[M6ObsTracker]:
    if tr is None:
        return None
    return tr.repeat_interleave(int(G))


def _scale_sr_targets_for_box_v2(
    keff: torch.Tensor,
    sprof: torch.Tensor,
    obs: Mapping[str, Any],
    *,
    use_nominal_slew: bool = True,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale step-response aux targets `(keff, sprof)` from per-slew to per-full-valve-stroke `W_mv`."""
    _, _, _, w_mv, open_box, _ = resolve_mv_box_span(obs, device=device, dtype=torch.float32)
    slew_unit, ok = resolve_mv_unit_slew(
        _obs_for_mv_slew(obs), use_nominal_slew=use_nominal_slew, device=device, dtype=torch.float32
    )
    if slew_unit.ndim == 1 and w_mv.ndim == 2:
        slew_unit, ok = slew_unit.unsqueeze(0), ok.unsqueeze(0)
    ratio = torch.where(open_box & ok, w_mv / slew_unit.clamp_min(1e-9), torch.zeros_like(w_mv))
    r_k = ratio.to(device=keff.device, dtype=keff.dtype)[:, None, :]
    r_s = ratio.to(device=sprof.device, dtype=sprof.dtype)[:, None, :, None]
    return (keff * r_k).clamp(-150.0, 150.0), (sprof * r_s).clamp(-150.0, 150.0)


def _slew_to_box_v2_y_target(
    a_slew: torch.Tensor,
    obs: Mapping[str, Any],
    *,
    use_nominal_slew: bool = True,
    device: torch.device,
    linear: float = BOX_V2_LINEAR,
    cubic: float = BOX_V2_CUBIC,
) -> torch.Tensor:
    """Convert canonical/public teacher action(s) in true simulator slew units into `box_v2` `y`-space `[-1, 1]`."""
    delta_box = slew_action_to_box_v2(
        a_slew, obs, use_nominal_slew=use_nominal_slew, device=device, dtype=torch.float32
    ).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
    return box_v2_to_y(delta_box, linear=linear, cubic=cubic)


def _to_cpu_pinned(t: torch.Tensor, pin: bool) -> torch.Tensor:
    c = t.detach().cpu()
    return c.pin_memory() if pin else c


def _resolve_tick_box_geom(
    obs: Mapping[str, Any], *, use_nominal_slew: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache `(u, u_lo, u_hi, w_mv, open_box, slew_unit, slew_ok)` once per tick for bit-exact box_v2 conversions."""
    use_f64 = (
        device.type == "cpu"
        or any(
            isinstance(obs.get(k), torch.Tensor) and obs[k].dtype == torch.float64
            for k in ("mv_lo", "mv_hi", "mv_write_point_lo", "mv_write_point_hi", "mv_slew_nom", "mv_write_point_slew_nom")
        )
    )
    work_dt = torch.float64 if use_f64 else torch.float32
    u, u_lo, u_hi, w_mv, open_box, _ = resolve_mv_box_span(obs, device=device, dtype=work_dt)
    slew_unit, ok = resolve_mv_unit_slew(_obs_for_mv_slew(obs), use_nominal_slew=use_nominal_slew, device=device, dtype=work_dt)
    if slew_unit.ndim == 1 and w_mv.ndim == 2:
        slew_unit, ok = slew_unit.unsqueeze(0), ok.unsqueeze(0)
    return u, u_lo, u_hi, w_mv, open_box, slew_unit, ok


def _slew_to_box_with_geom(
    a_slew: torch.Tensor,
    geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    _, _, _, w_mv, open_box, slew_unit, ok = geom
    a_w = a_slew.to(device=w_mv.device, dtype=w_mv.dtype)
    w_a = _align_mv_leading(w_mv, a_w)
    ob_a = _align_mv_leading(open_box, a_w)
    su_a = _align_mv_leading(slew_unit, a_w)
    ok_a = _align_mv_leading(ok, a_w)
    return torch.where(ok_a & ob_a, (a_w * su_a) / w_a, torch.zeros_like(a_w)).to(dtype=torch.float32)


def _box_to_slew_with_geom(
    delta_box_pub: torch.Tensor,
    geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    _, _, _, w_mv, open_box, slew_unit, ok = geom
    d_w = delta_box_pub.to(device=w_mv.device, dtype=w_mv.dtype)
    w_a = _align_mv_leading(w_mv, d_w)
    ob_a = _align_mv_leading(open_box, d_w)
    su_a = _align_mv_leading(slew_unit, d_w)
    ok_a = _align_mv_leading(ok, d_w)
    return torch.where(ok_a & ob_a, ((d_w * w_a) / su_a).clamp(-1.0, 1.0), torch.zeros_like(d_w)).to(dtype=torch.float32)


def _clip_delta_box_with_geom(
    delta_box_pub: torch.Tensor,
    write_auth_mask: torch.Tensor,
    geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    u, u_lo, u_hi, w_mv, open_box, _, _ = geom
    u_f, lo_f, hi_f, w_f = u.float(), u_lo.float(), u_hi.float(), w_mv.float()
    d_w = delta_box_pub.to(device=u_f.device, dtype=torch.float32)
    if d_w.ndim == 1 and u_f.ndim == 2:
        d_w = d_w.unsqueeze(0)
    auth = write_auth_mask.to(device=u_f.device, dtype=torch.bool)
    if auth.ndim == 1 and u_f.ndim == 2:
        auth = auth.unsqueeze(0)
    clipped = torch.minimum(torch.maximum(d_w, (lo_f - u_f) / w_f), (hi_f - u_f) / w_f)
    return torch.where(open_box & auth, clipped, torch.zeros_like(clipped))


def _scale_sr_targets_with_geom(
    keff: torch.Tensor,
    sprof: torch.Tensor,
    geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, _, w_mv, open_box, slew_unit, ok = geom
    w_f, su_f = w_mv.float(), slew_unit.float()
    ratio = torch.where(open_box & ok, w_f / su_f.clamp_min(1e-9), torch.zeros_like(w_f))
    r_k = ratio.to(device=keff.device, dtype=keff.dtype)[:, None, :]
    r_s = ratio.to(device=sprof.device, dtype=sprof.dtype)[:, None, :, None]
    return (keff * r_k).clamp(-150.0, 150.0), (sprof * r_s).clamp(-150.0, 150.0)


@torch.no_grad()
def _teacher_act_from_encoded(
    ctl: AIOM2Controller,
    enc: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool],
) -> torch.Tensor:
    """Step `AIOM2Controller` from pre-encoded public features (exact parity with `AIOM2Controller.act`)."""
    cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, pair_is_signed = enc
    B, ncv = int(cv_f.shape[0]), int(cv_f.shape[1])
    if ctl.max_batch is not None:
        eff_max_b = max(1, int(ctl.max_batch))
    elif ctl.device.type == "cuda":
        eff_max_b = 16 if ncv >= 40 else (32 if ncv >= 20 else 64)
    else:
        eff_max_b = B
    with torch.amp.autocast(device_type=ctl.device.type, dtype=torch.bfloat16, enabled=ctl.amp):
        if B <= eff_max_b:
            mu, _, _, _, _, next_state = ctl.net.forward_step(
                cv_f, mv_f, pair, cm, mm, ctl._state,
                dual_mv=dual_mv, pair_is_signed=pair_is_signed,
                canonical_sign=s_sign, force_dual=ctl.physical_slots,
            )
            ctl._state = next_state
        else:
            n_chunks = (B + eff_max_b - 1) // eff_max_b
            cur_states = ctl._states if len(ctl._states) == n_chunks else [None] * n_chunks
            next_states: list[Any] = [None] * n_chunks
            mus = []
            for ci in range(n_chunks):
                b0 = ci * eff_max_b
                b1 = min(b0 + eff_max_b, B)
                mu_c, _, _, _, _, st_c = ctl.net.forward_step(
                    cv_f[b0:b1], mv_f[b0:b1], pair[b0:b1], cm[b0:b1], mm[b0:b1], cur_states[ci],
                    dual_mv=dual_mv[b0:b1], pair_is_signed=pair_is_signed,
                    canonical_sign=s_sign[b0:b1], force_dual=ctl.physical_slots,
                )
                next_states[ci] = st_c
                mus.append(mu_c)
            ctl._states = next_states
            mu = torch.cat(mus, dim=0)
    a_pub = (torch.tanh(mu.float()) * mm) * s_sign
    ctl._step_cnt += 1
    return a_pub


def _step_cost(out_step: Any, dev: torch.device, extra_dead: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    rl = out_step.loss.to(device=dev, dtype=torch.float32)
    ev = (out_step.fail | out_step.trip | (~torch.isfinite(out_step.loss))).to(device=dev, dtype=torch.bool)
    bad = ev if extra_dead is None else (ev | extra_dead)
    return torch.where(bad, torch.full_like(rl, float(L_FAIL)), rl.nan_to_num(float(L_FAIL), float(L_FAIL), 0.0).clamp(0.0, float(L_FAIL))), ev


@torch.no_grad()
def run_m6_dev_eval(
    ema_policy: M6Policy, *, suites: Sequence[str] = DEV_DIAG_SUITE_ORDER, steps: int = 384,
    n_scale: float = 0.5, device: Union[str, torch.device] = "cpu", eval_mode: Literal["screen", "full_720"] = "screen",
    use_cuda_graph: Optional[bool] = None, amp: Optional[bool] = None, cuda_graph_max_cache: Optional[int] = None,
) -> dict[str, Any]:
    """Evaluate EMA `M6Policy` / `M7DeepPolicy` wrapped in `AIOM6PublicController` on isolated Pure-DEV suites."""
    dev_obj = torch.device(device)
    dev_str = str(dev_obj) if dev_obj.type in ("cpu", "cuda", "mps") else "cpu"
    eff_use_cg = (dev_obj.type == "cuda" and torch.cuda.is_available()) if use_cuda_graph is None else bool(use_cuda_graph)
    eff_amp = (False if amp is None else bool(amp)) and (dev_obj.type == "cuda" and torch.cuda.is_available())
    ctl_kw: dict[str, Any] = {"device": dev_str, "units": "physical"}
    if eff_use_cg or eff_amp or cuda_graph_max_cache is not None:
        try:
            sig = inspect.signature(AIOM6PublicController.__init__)
            if "use_cuda_graph" in sig.parameters:
                ctl_kw["use_cuda_graph"] = eff_use_cg
            if "amp" in sig.parameters:
                ctl_kw["amp"] = eff_amp
            if cuda_graph_max_cache is not None and "cuda_graph_max_cache" in sig.parameters:
                ctl_kw["cuda_graph_max_cache"] = int(cuda_graph_max_cache)
        except (TypeError, ValueError):
            pass
    ctl = AIOM6PublicController(ema_policy.eval(), **ctl_kw)
    try:
        report = run_dev_720_diagnostic(
            ctl,
            controller_meta={
                "name": _policy_model_name(ema_policy),
                "class": type(ctl).__name__,
                "arch": _policy_arch_version(ema_policy),
                "privileged": False,
            },
            suites=list(suites), steps=int(steps), n_scale=float(n_scale), device=dev_str, units="physical", calm=False,
        )
    finally:
        rel_fn = getattr(ctl, "release_cuda_graphs", None)
        if callable(rel_fn):
            rel_fn()
    sl, sib, ssf = {}, {}, {}

    def _fw(e: Mapping[str, Any]) -> Mapping[str, Any]:
        w, fl = e.get("windows") or {}, e.get("full_window_label")
        return w[fl] if (isinstance(fl, str) and fl in w) else next((v for v in w.values() if isinstance(v, Mapping) and v.get("slot") == "full"), {})

    for sn, sr in report["suites"].items():
        entries = [sr["arms"][a] for a in ("real_history", "no_probe", "allow_probe") if isinstance((sr.get("arms") or {}).get(a), Mapping)] if (sr.get("kind") == "blind_counterfactual" or "arms" in sr) else [sr]
        fws = [_fw(e) for e in entries]
        for dst, key in ((sl, "mean_loss"), (sib, "in_band_pct"), (ssf, "safe_pct")):
            vs = [float(f[key]) for f in fws if f.get(key) is not None]
            if vs:
                dst[sn] = sum(vs) / len(vs)

    ml, mib, msf = sum(sl.values()) / max(len(sl), 1), sum(sib.values()) / max(len(sib), 1), sum(ssf.values()) / max(len(ssf), 1)
    mll = sum(math.log1p(max(0.0, v)) for v in sl.values()) / max(len(sl), 1)
    bench = score_dev_report_0_100(report)
    bs = bench.get("bench_score")
    hold_split = None
    if eval_mode == "full_720":
        try:
            hold_split = summarize_hold_window_split(report)
        except Exception:
            hold_split = None
    return {
        "pure_dev_only": True, "mode": eval_mode, "eval_mode": eval_mode, "steps": int(steps), "n_scale": float(n_scale),
        "bench_score": round(float(bs), 4) if bs is not None else None,
        "dev_score": round(-mll + 0.01 * mib - 2.0 * (1.0 - msf / 100.0), 6),
        "safe_pct": round(float(msf), 2), "mean_loss": round(float(ml), 4), "mean_in_band_pct": round(float(mib), 2),
        "suite_bench_scores": bench.get("suite_bench_scores"),
        "suite_losses": {k: round(v, 4) for k, v in sl.items()}, "suite_safe_pct": {k: round(v, 2) for k, v in ssf.items()},
        "unit_scored_losses": _extract_unit_losses_payload(report), "hold_window_split": hold_split, "report": report,
    }


def _cont_scale_prefetch_worker_init() -> None:
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def _cont_scale_prefetch_build_bytes(
    spec: Any,
    batch_size: int,
    steps: int,
    prehistory_steps: int,
    quiet: bool,
    seed: int,
) -> bytes:
    batch, state, info = build_continuous_mixed_scale_batch(
        spec,
        batch_size=int(batch_size),
        steps=int(steps),
        prehistory_steps=int(prehistory_steps),
        quiet=bool(quiet),
        seed=int(seed),
        device="cpu",
    )
    buf = io.BytesIO()
    torch.save((batch, state, info), buf)
    return buf.getvalue()


class _ContinuousScalePrefetcher:
    """Zero-SHM async ProcessPool prefetcher for `handover_continuous_scale` packs."""

    def __init__(self, *, workers: int, max_prefetch: int) -> None:
        self.workers = max(0, int(workers))
        self.max_prefetch = max(1, int(max_prefetch))
        self._executor: Optional[ProcessPoolExecutor] = None
        self._pending: dict[int, Future[bytes]] = {}
        self._respawns: int = 0
        if self.workers > 0:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_cont_scale_prefetch_worker_init,
            )

    def submit(
        self,
        step_idx: int,
        spec: Any,
        *,
        batch_size: int,
        steps: int,
        prehistory_steps: int,
        quiet: bool,
        seed: int,
    ) -> None:
        if self._executor is None or int(step_idx) in self._pending:
            return
        if len(self._pending) >= self.max_prefetch:
            return
        try:
            fut = self._executor.submit(
                _cont_scale_prefetch_build_bytes,
                spec, int(batch_size), int(steps), int(prehistory_steps), bool(quiet), int(seed),
            )
            self._pending[int(step_idx)] = fut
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
                initializer=_cont_scale_prefetch_worker_init,
            )
        else:
            self._executor = None

    def get(
        self,
        step_idx: int,
        spec: Any,
        *,
        batch_size: int,
        steps: int,
        prehistory_steps: int,
        quiet: bool,
        seed: int,
        device: Union[str, torch.device],
    ) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
        key = int(step_idx)
        if key in self._pending:
            fut = self._pending.pop(key)
            try:
                raw = fut.result()
                batch, state, info = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                dev = torch.device(device)
                if dev.type == "cuda":
                    batch = batch.pin_memory().to(dev)
                    state = state.to(dev)
                elif dev.type != "cpu":
                    batch = batch.to(dev)
                    state = state.to(dev)
                return batch, state, info
            except (BrokenProcessPool, OSError, EOFError, RuntimeError):
                self._recover_pool()
        return build_continuous_mixed_scale_batch(
            spec,
            batch_size=int(batch_size),
            steps=int(steps),
            prehistory_steps=int(prehistory_steps),
            quiet=bool(quiet),
            seed=int(seed),
            device=device,
        )

    def close(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._executor = None
        self._pending.clear()


class _RolloutPolicyStepProxy:
    """Thin `.step(...)` adapter letting `b3_fastpath` helpers invoke `_RolloutPolicyStepper`."""

    def __init__(self, stepper: "_RolloutPolicyStepper") -> None:
        self._stepper = stepper

    def step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        state: Optional[M6State] = None,
        *,
        inplace_state: bool = True,
        compact_ms: bool = False,
    ) -> dict[str, Any]:
        return self._stepper.step(
            cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv,
            state=state, compact_ms=compact_ms,
        )


class _RolloutPolicyStepper:
    """Unified M.6 / M.7-Deep single-tick rollout stepper: CUDA-Graph + autocast BF16 + optional bucketing + fallback."""

    def __init__(
        self,
        policy: nn.Module,
        *,
        cuda_graph_rollout: bool = False,
        shape_bucketing: bool = False,
        use_bf16: bool = False,
        max_cache_size: Optional[int] = None,
        graph_pool: Optional[Any] = None,
        backend: str = "auto",
    ) -> None:
        self.policy = policy
        self._is_m7_deep = isinstance(policy, M7DeepPolicy)
        self._is_m6_gapless = (
            isinstance(policy, M6Policy)
            and (not self._is_m7_deep)
            and getattr(policy.cfg, "edge_pipe_mode", "gapless") == "gapless"
            and (getattr(policy, "edge_pipe_bridge", None) is None)
        )
        self._fastpath_ok = self._is_m6_gapless or self._is_m7_deep
        self.use_cuda_graph = bool(cuda_graph_rollout) and self._fastpath_ok
        self.shape_bucketing = bool(shape_bucketing) and self._fastpath_ok
        try:
            pol_dev = next(policy.parameters()).device
        except StopIteration:
            pol_dev = torch.device("cpu")
        self._device = pol_dev
        self.use_bf16 = bool(use_bf16) and pol_dev.type == "cuda"
        self._cg_stepper: Optional[Union[CUDAGraphM6Stepper, CUDAGraphM7DeepStepper]] = None
        if self.use_cuda_graph and isinstance(policy, M6Policy):
            if max_cache_size is not None:
                eff_cache = max(1, int(max_cache_size))
            elif pol_dev.type == "cuda" and torch.cuda.is_available():
                try:
                    gpu_gib = float(torch.cuda.get_device_properties(pol_dev).total_memory) / float(1024**3)
                except Exception:
                    gpu_gib = 16.0
                eff_cache = (2 if gpu_gib <= 24.0 else 4) if self._is_m7_deep else (4 if gpu_gib <= 24.0 else 12)
            else:
                eff_cache = 4 if self._is_m7_deep else 12

            ac_dt: Optional[torch.dtype] = torch.bfloat16 if self.use_bf16 else None
            if self._is_m7_deep:
                assert isinstance(policy, M7DeepPolicy)
                self._cg_stepper = CUDAGraphM7DeepStepper(
                    policy,
                    max_cache_size=eff_cache,
                    backend=backend,  # type: ignore[arg-type]
                    autocast_dtype=ac_dt,
                    graph_pool=graph_pool,
                )
            else:
                self._cg_stepper = CUDAGraphM6Stepper(
                    policy,
                    max_cache_size=eff_cache,
                    backend=backend,  # type: ignore[arg-type]
                    autocast_dtype=ac_dt,
                    graph_pool=graph_pool,
                )
        self._pool: Optional[BucketScratchPool] = BucketScratchPool() if self.shape_bucketing else None
        self._state: Optional[Any] = None
        self._last_spec: Optional[ShapeBucketSpec] = None
        self._last_compact_ms: bool = False

    def reset_episode(self) -> None:
        if self._cg_stepper is not None:
            self._cg_stepper.reset()
        self._state = None
        self._last_spec = None
        self._last_compact_ms = False

    def invalidate(self) -> None:
        if self._cg_stepper is not None:
            self._cg_stepper.invalidate_cache()
        if self._pool is not None:
            self._pool.clear()
        self._state = None
        self._last_spec = None

    def as_policy_proxy(self) -> _RolloutPolicyStepProxy:
        return _RolloutPolicyStepProxy(self)

    @torch.no_grad()
    def step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pair_prior: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        s_sign: torch.Tensor,
        dual_mv: torch.Tensor,
        *,
        state: Optional[Any] = None,
        compact_ms: bool = False,
        clone_outputs: bool = False,
    ) -> dict[str, Any]:
        if state is None:
            self._state = None
        elif state is not self._state:
            self._state = state

        if self.shape_bucketing:
            padded = pad_m6_step_inputs(
                cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv,
                buckets=DEFAULT_SHAPE_BUCKETS,
                b_buckets=DEFAULT_BATCH_BUCKETS,
                compact_ms=bool(compact_ms),
                pool=self._pool,
            )
            spec: Optional[ShapeBucketSpec] = padded.spec
            args = padded.as_args()
            if (
                spec is not None
                and (not spec.is_exact)
                and self._state is not None
                and int(self._state.gru_h.shape[0]) == spec.orig_b
                and int(self._state.gru_h.shape[1]) != (spec.bucket_cv + (spec.bucket_mv if compact_ms else 2 * spec.bucket_mv))
            ):
                self._state = pad_m6_state(self._state, spec, compact_ms=bool(compact_ms))
        else:
            spec = None
            args = (cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv)

        if self._cg_stepper is not None:
            out = self._cg_stepper.step(
                *args,
                state=self._state,
                compact_ms=bool(compact_ms),
                return_state=True,
                clone_outputs=clone_outputs,
            )
        else:
            out = self.policy.step(
                *args, self._state, inplace_state=True, compact_ms=bool(compact_ms)
            )
        self._state = out["state"]
        self._last_spec = spec
        self._last_compact_ms = bool(compact_ms)

        if spec is not None and not spec.is_exact:
            out = unpad_m6_step_outputs(out, spec, unpad_state=False, compact_ms=bool(compact_ms))
        return out

    @torch.no_grad()
    def export_unpadded_state(self) -> Optional[Any]:
        if self._state is None:
            return None
        if self._cg_stepper is not None:
            st: Optional[Any] = self._cg_stepper.export_state(clone=True)
        else:
            st = self._state
        if st is not None and self._last_spec is not None and not self._last_spec.is_exact:
            st = unpad_m6_state(st, self._last_spec, compact_ms=self._last_compact_ms)
        return st


class _ZeroSyncM2NetAdapter:
    """Zero-sync `AIOM2Net` single-step adapter routing `forward_step` through `ZeroSyncAIOM2Stepper` + optional bucketing."""

    def __init__(
        self,
        stepper: ZeroSyncAIOM2Stepper,
        *,
        use_dual: bool,
        shape_bucketing: bool = False,
        pool: Optional[BucketScratchPool] = None,
    ) -> None:
        self.stepper = stepper
        self.use_dual = bool(use_dual)
        self.shape_bucketing = bool(shape_bucketing)
        self.pool = pool

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stepper.net, name)

    @torch.no_grad()
    def forward_step(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        state: Optional[Any] = None,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        pair_is_signed: bool = True,
        canonical_sign: Optional[torch.Tensor] = None,
        force_dual: bool = False,
        known_no_dual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        eff_dual = self.use_dual or bool(force_dual)
        if self.shape_bucketing:
            padded = pad_m2_inputs(
                cv_feat, mv_feat, pairing, cv_mask, mv_mask,
                dual_mv=dual_mv,
                canonical_sign=canonical_sign,
                buckets=DEFAULT_SHAPE_BUCKETS,
                b_buckets=DEFAULT_BATCH_BUCKETS,
                compact_ms=(not eff_dual),
                pool=self.pool,
            )
            self.stepper.set_state(state, use_dual=eff_dual)
            out = self.stepper.step(
                *padded.as_args(),
                dual_mv=padded.dual_mv,
                canonical_sign=padded.canonical_sign,
                pair_is_signed=pair_is_signed,
                use_dual=eff_dual,
            )
            return unpad_m2_outputs(
                (out["mu"], out["log_std"], out["h_cv"], out["h_mv"], out["z_pair"], out["state"]),
                padded.spec,
                unpad_state=False,
            )
        self.stepper.set_state(state, use_dual=eff_dual)
        out = self.stepper.step(
            cv_feat, mv_feat, pairing, cv_mask, mv_mask,
            dual_mv=dual_mv,
            canonical_sign=canonical_sign,
            pair_is_signed=pair_is_signed,
            use_dual=eff_dual,
        )
        return out["mu"], out["log_std"], out["h_cv"], out["h_mv"], out["z_pair"], out["state"]


class _BucketedM2SeqAdapter:
    """Static-bucketed `AIOM2Net.forward_seq` adapter for zero-recompile OmniPlan DAgger relabeling."""

    def __init__(self, net: AIOM2Net, *, use_dual: bool) -> None:
        self.net = net
        self.use_dual = bool(use_dual)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.net, name)

    @torch.no_grad()
    def forward_seq(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        pairing: torch.Tensor,
        cv_mask: torch.Tensor,
        mv_mask: torch.Tensor,
        *,
        dual_mv: Optional[torch.Tensor] = None,
        canonical_sign: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        eff_dual = self.use_dual or bool(kwargs.get("force_dual", False))
        padded = pad_m2_inputs(
            cv_feat, mv_feat, pairing, cv_mask, mv_mask,
            dual_mv=dual_mv,
            canonical_sign=canonical_sign,
            buckets=DEFAULT_SHAPE_BUCKETS,
            b_buckets=DEFAULT_BATCH_BUCKETS,
            compact_ms=(not eff_dual),
        )
        out = self.net.forward_seq(
            *padded.as_args(),
            dual_mv=padded.dual_mv,
            canonical_sign=padded.canonical_sign,
            **kwargs,
        )
        return unpad_m2_outputs(out, padded.spec)


@contextmanager
def _cuda_tf32_matmul_scope(*, enabled: bool) -> Iterator[None]:
    """Scope TF32 Tensor Core acceleration strictly to CUDA training updates, restoring prior IEEE FP32 state on exit."""
    if not enabled:
        yield
        return
    prev_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
    has_cuda_matmul = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    prev_cuda_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if has_cuda_matmul else None
    has_cudnn = hasattr(torch.backends, "cudnn")
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if has_cudnn else None
    try:
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if has_cuda_matmul:
            torch.backends.cuda.matmul.allow_tf32 = True
        if has_cudnn:
            torch.backends.cudnn.allow_tf32 = True
        yield
    finally:
        if prev_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(prev_prec)
        if prev_cuda_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


class M6Trainer:
    """Two-phase AIO M.6 trainer: Phase 1 (Oracle+Aux+Smooth DAgger) -> Phase 2 (Teacher-Free RLOO)."""

    def __init__(
        self,
        cfg: M6TrainConfig,
        *,
        ticket_sampler: Optional[Callable[[int, SearchDistillConfig], SearchTicket]] = None,
        phase2_ticket_sampler: Optional[Callable[[int, M6TrainConfig], SearchTicket]] = None,
        batch_builder: Optional[Callable[..., tuple[ProcessBatch, SimState, dict[str, Any]]]] = None,
        phase1_teacher_policy: Optional[nn.Module] = None,
    ) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.use_bf16 = bool(cfg.bf16 and self.device.type == "cuda")
        self.ac_type = self.device.type if self.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        self.is_m7_deep: bool = (cfg.arch == "m7_deep")
        self.m6_cfg: Union[M6Config, M7DeepConfig] = cfg.to_policy_config()
        self.p1_ticket_cfg = cfg.to_phase1_ticket_config()
        self.ticket_sampler = sample_search_ticket if ticket_sampler is None else ticket_sampler
        self.phase2_ticket_sampler = sample_phase2_ticket if phase2_ticket_sampler is None else phase2_ticket_sampler
        self.batch_builder = build_batch_for_search_ticket if batch_builder is None else batch_builder

        self.out_dir = Path(cfg.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last_ckpt_path = self.out_dir / "last.pt"
        self.actor_ckpt_path = self.out_dir / "actor.pt"
        self.best_actor_ckpt_path = self.out_dir / "best_actor.pt"
        self.best_full720_ckpt_path = self.out_dir / "best_full720.pt"
        self.best_full720_eval_path = self.out_dir / "best_full720_eval.json"
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.eval_history_path = self.out_dir / "eval_history.jsonl"

        torch.manual_seed(int(cfg.seed))
        self._rng = random.Random(int(cfg.seed) ^ 0x6001A106)
        self.policy: M6Policy = (
            M7DeepPolicy(self.m6_cfg).to(self.device)  # type: ignore[arg-type]
            if self.is_m7_deep
            else M6Policy(self.m6_cfg).to(self.device)  # type: ignore[arg-type]
        )
        self.ema_policy = copy.deepcopy(self.policy).to(self.device).eval()
        for p in self.ema_policy.parameters():
            p.requires_grad_(False)
        self._forward_seq_fn: Callable[..., dict[str, Any]] = self.policy.forward_seq
        self._stu_rollout_stepper: Optional[_RolloutPolicyStepper] = None
        self._ema_rollout_stepper: Optional[_RolloutPolicyStepper] = None
        self._fref_rollout_stepper: Optional[_RolloutPolicyStepper] = None
        self._rollout_graph_pool: Optional[Any] = None
        self._m2_rollout_stepper: Optional[ZeroSyncAIOM2Stepper] = None
        self._m2_step_scratch_pool: BucketScratchPool = BucketScratchPool()
        self._cont_prefetcher: Optional[_ContinuousScalePrefetcher] = None
        self._last_b3_fast_stats: Optional[dict[str, Any]] = None

        if self.is_m7_deep:
            self.n_params = int(m7_deep_param_count(self.policy))
            self.model_display_name = m7_deep_model_name(self.policy)  # type: ignore[arg-type]
        else:
            self.n_params = int(m6_param_count(self.policy))
            is_m62 = (
                self.m6_cfg.obs_version in CLEAN_OBS_VERSIONS
                or self.m6_cfg.action_space == "box_v2"
                or self.m6_cfg.edge_gate_mode == "softmax_sink"
            )
            self.model_display_name = (
                f"AIO M.6.2.{int(round(self.n_params / 1e6))}M.ZeroKnob"
                if is_m62
                else f"AIO M.6.{int(round(self.n_params / 1e6))}M"
            )
        self.phase: Literal["phase1", "phase2"] = "phase2" if cfg.stage == "phase2" else "phase1"
        has_p1_aux = (float(cfg.aux_coef) > 0.0) or (cfg.aux_coef_final is not None and float(cfg.aux_coef_final) > 0.0)
        self.aux_heads: Optional[M6AuxPhysicsHeads] = (
            M6AuxPhysicsHeads(self.m6_cfg.d_ch, self.m6_cfg.d_edge).to(self.device)
            if (self.phase == "phase1" and has_p1_aux)
            else None
        )
        self.phase1_teacher_net: Optional[nn.Module] = None
        self.phase1_frozen_ref_net: Optional[M6Policy] = None
        self.rma_align_head: Optional[M6LatentAlignHead] = None
        self.priv_critic: Optional[M6PrivilegedCritic] = None
        self.critic_optimizer: Optional[torch.optim.Optimizer] = None
        if self.phase == "phase1" and cfg.phase1_teacher == "omniplan":
            if phase1_teacher_policy is not None:
                self.phase1_teacher_net = phase1_teacher_policy.to(self.device).eval().requires_grad_(False)
            else:
                t_path = Path(str(cfg.phase1_teacher_ckpt)).expanduser()
                if not t_path.is_file():
                    raise FileNotFoundError(f"phase1_teacher_ckpt not found: {t_path}")
                t_net, t_ck = load_aio_m2_policy(str(t_path), device=self.device)
                if isinstance(t_ck, Mapping) and t_ck.get("policy_ema") is not None:
                    t_net.load_state_dict(_clean_state_dict_m2(t_ck["policy_ema"]), strict=True)
                self.phase1_teacher_net = t_net.eval().requires_grad_(False)
        elif self.phase == "phase1" and cfg.phase1_teacher == "priv_teacher":
            if phase1_teacher_policy is not None:
                if not isinstance(phase1_teacher_policy, M6PrivTeacher):
                    raise TypeError(f"phase1_teacher='priv_teacher' expects M6PrivTeacher, got {type(phase1_teacher_policy).__name__}")
                t_priv = phase1_teacher_policy.to(self.device).eval().requires_grad_(False)
            else:
                t_path = Path(str(cfg.phase1_teacher_ckpt)).expanduser()
                t_priv, _ = load_priv_teacher_checkpoint(t_path, device=self.device)
                t_priv = t_priv.eval().requires_grad_(False)
            self.phase1_teacher_net = t_priv
            if float(cfg.rma_align_coef) > 0.0:
                self.rma_align_head = M6LatentAlignHead(
                    self.m6_cfg.d_ch, self.m6_cfg.d_edge, t_priv.cfg.d_z, t_priv.cfg.d_z_edge
                ).to(self.device)
        if self.phase == "phase1" and cfg.phase1_frozen_ref_ckpt and str(cfg.phase1_frozen_ref_ckpt).strip():
            fref_path = Path(str(cfg.phase1_frozen_ref_ckpt)).expanduser()
            if not fref_path.is_file():
                raise FileNotFoundError(f"phase1_frozen_ref_ckpt not found: {fref_path}")
            fref_net, _ = load_m6_or_m7_deep_checkpoint(fref_path, device=self.device)
            if (
                fref_net.cfg.obs_version != self.m6_cfg.obs_version
                or fref_net.cfg.action_space != self.m6_cfg.action_space
            ):
                raise ValueError(
                    f"phase1_frozen_ref_ckpt contract mismatch: ref=({fref_net.cfg.obs_version}, {fref_net.cfg.action_space}) "
                    f"vs student=({self.m6_cfg.obs_version}, {self.m6_cfg.action_space})"
                )
            self.phase1_frozen_ref_net = fref_net.eval().requires_grad_(False)
        if bool(cfg.compile_model):
            self._compile_trainer_modules()
        self.anchor_policy: Optional[M6Policy] = None
        self.recent_ring: deque[dict[str, Any]] = deque(maxlen=max(1, int(cfg.recent_ring_size)))
        self.pair_ring: deque[dict[str, Any]] = deque(maxlen=4)
        self._pair_fresh_this_step: bool = False

        init_aux_sd = None
        self._init_from_stats: Optional[dict[str, Any]] = None
        if cfg.init_from:
            p_init = Path(cfg.init_from).expanduser()
            if not p_init.is_file():
                raise FileNotFoundError(f"init_from checkpoint not found: {p_init}")
            src_prior_mode: Optional[str] = None
            try:
                loaded_init_pol, _ = load_deploy_checkpoint(p_init, device=self.device)
                sd = loaded_init_pol.state_dict()
                src_prior_mode = str(getattr(loaded_init_pol.cfg, "edge_prior_mode", "additive"))
            except Exception:
                raw = torch.load(p_init, map_location="cpu", weights_only=False)
                raw_sd = raw.get("ema_policy_state_dict") or raw.get("policy_state_dict") or raw["state_dict"]
                sd = {str(k).replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in raw_sd.items()}
                init_aux_sd = raw.get("aux_heads_state_dict")
                raw_cfg = raw.get("m7_deep_cfg") or raw.get("m6_cfg") or raw.get("config")
                src_prior_mode = (
                    str(raw_cfg.get("edge_prior_mode", "additive"))
                    if isinstance(raw_cfg, Mapping)
                    else "additive"
                )
            allow_zero_init_missing = (not self.is_m7_deep) and (
                self.m6_cfg.selective_graph
                or getattr(self.m6_cfg, "use_latent_coord_v2", False)
                or (getattr(self.m6_cfg, "edge_pipe_mode", "gapless") == "bicausal_bridge")
            )
            if allow_zero_init_missing:
                incompat = self.policy.load_state_dict(sd, strict=False)
                bad_missing = [
                    k for k in incompat.missing_keys
                    if not _is_allowed_warmstart_missing_key(k, self.m6_cfg)
                ]
                if incompat.unexpected_keys or bad_missing:
                    raise RuntimeError(
                        f"init_from checkpoint incompatible with M6Policy("
                        f"selective_graph={self.m6_cfg.selective_graph}, "
                        f"use_latent_coord_v2={self.m6_cfg.use_latent_coord_v2}, "
                        f"edge_pipe_mode={self.m6_cfg.edge_pipe_mode!r}): "
                        f"unexpected={incompat.unexpected_keys}, missing={bad_missing}"
                    )
                missing_set = set(incompat.missing_keys)
            else:
                self.policy.load_state_dict(sd, strict=True)
                missing_set = set()
            n_migrated = migrate_legacy_softor_sel_priors(self.policy, src_prior_mode=src_prior_mode)
            if n_migrated > 0:
                print(
                    f"[m6] migrated {n_migrated} legacy sel_prior params -> {_SOFTMAX_SINK_INIT_PRIOR:.2f}",
                    flush=True,
                )
            matched_params = sum(p.numel() for k, p in self.policy.named_parameters() if k not in missing_set)
            newly_init_params = sum(p.numel() for k, p in self.policy.named_parameters() if k in missing_set)
            matched_keys = len(self.policy.state_dict()) - len(missing_set)
            newly_init_keys = len(missing_set)
            self._init_from_stats = {
                "path": str(p_init),
                "matched_keys": int(matched_keys),
                "matched_params": int(matched_params),
                "newly_init_keys": int(newly_init_keys),
                "newly_init_params": int(newly_init_params),
                "newly_init_key_names": sorted(missing_set),
                "migrated_legacy_sel_priors": int(n_migrated),
            }
            if newly_init_keys > 0:
                print(
                    f"[m6] init_from warm-start ({p_init.name}): "
                    f"matched={matched_keys} keys ({matched_params:,} params), "
                    f"newly_zero_init={newly_init_keys} keys ({newly_init_params:,} params) "
                    f"[use_latent_coord_v2={self.m6_cfg.use_latent_coord_v2}, "
                    f"edge_pipe_mode={self.m6_cfg.edge_pipe_mode}, "
                    f"selective_graph={self.m6_cfg.selective_graph}]",
                    flush=True,
                )
            self.ema_policy.load_state_dict(self.policy.state_dict(), strict=True)

        def _load_matching_aux(raw_sd: Mapping[str, Any]) -> None:
            if self.aux_heads is None:
                return
            cur_sd = self.aux_heads.state_dict()
            clean_sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
            matched = {
                k: clean_sd[k.replace("_orig_mod.", "")]
                for k, cur_v in cur_sd.items()
                if (
                    k.replace("_orig_mod.", "") in clean_sd
                    and isinstance(clean_sd[k.replace("_orig_mod.", "")], torch.Tensor)
                    and tuple(clean_sd[k.replace("_orig_mod.", "")].shape) == tuple(cur_v.shape)
                )
            }
            if matched:
                self.aux_heads.load_state_dict(matched, strict=False)

        if self.phase == "phase1":
            if init_aux_sd is not None:
                _load_matching_aux(init_aux_sd)
            self.optimizer: torch.optim.Optimizer = build_m6_optimizer(
                self.policy, self.aux_heads, rma_align_head=self.rma_align_head, lr=float(cfg.phase1_lr),
                muon_lr_mult=float(cfg.muon_lr_mult), routing_lr_mult=float(cfg.routing_lr_mult),
                readout_lr_mult=float(cfg.phase1_readout_lr_mult), weight_decay=float(cfg.weight_decay),
            )
        else:
            self.enter_phase2()
            if init_aux_sd is not None:
                _load_matching_aux(init_aux_sd)

        self.completed_step = 0
        self.cum_sim_ticks = 0
        self.best_screen_score, self.best_screen_step = -1e18, -1
        self.best_full720_score, self.best_full720_step = -1e18, -1
        self._full_eval_done: set[int] = set()
        self._elapsed_offset_s, self._t_start = 0.0, time.perf_counter()

    def _resolve_compile_backend(self, backend: Optional[str] = None) -> Optional[str]:
        if backend is not None:
            return str(backend)
        if self.device.type == "cuda":
            return "inductor"
        # Preserve CPU eager default when shape_bucketing=False; enable static aot_eager when shape_bucketing=True.
        if self.device.type == "cpu" and bool(self.cfg.shape_bucketing):
            return "aot_eager"
        return None

    def _compile_trainer_modules(
        self,
        *,
        backend: Optional[str] = None,
        dynamic: Optional[bool] = None,
    ) -> None:
        """Attach `torch.compile` hooks cleanly to `policy`, `aux_heads`, and `phase1_teacher_net`."""
        eff_backend = self._resolve_compile_backend(backend)
        if eff_backend is None:
            return
        if self.phase == "phase1" and int(self.cfg.grad_share_every) > 0:
            # Grad-share probes call `torch.autograd.grad(..., retain_graph=True)` on the live
            # compiled graph; disable AOTAutograd donated buffers ONLY when grad-share is active
            # so `grad_share_every=0` keeps full `donated_buffer=True` roofline speed.
            try:
                import torch._functorch.config as _ft_cfg

                if hasattr(_ft_cfg, "donated_buffer"):
                    _ft_cfg.donated_buffer = False
            except Exception:
                pass
        eff_dynamic = (not bool(self.cfg.shape_bucketing)) if dynamic is None else bool(dynamic)
        try:
            self.policy.compile_modules(
                seq=True, step=True, mode="default", dynamic=eff_dynamic, backend=eff_backend, allow_b1=True
            )
        except Exception:
            self.policy.uncompile_modules()
        if self.aux_heads is not None:
            try:
                self.aux_heads.compile_modules(
                    mode="default", dynamic=eff_dynamic, backend=eff_backend, allow_b1=True
                )
            except Exception:
                self.aux_heads.uncompile_modules()
        if self.phase1_teacher_net is not None and hasattr(self.phase1_teacher_net, "compile_modules"):
            try:
                self.phase1_teacher_net.compile_modules(
                    seq=True, step=True, seq_mode="default", step_mode="default", backend=eff_backend
                )
            except Exception:
                pass

    def _get_rollout_graph_pool(self) -> Optional[Any]:
        if (
            self._rollout_graph_pool is None
            and bool(self.cfg.cuda_graph_rollout)
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and hasattr(torch.cuda, "graph_pool_handle")
        ):
            self._rollout_graph_pool = torch.cuda.graph_pool_handle()
        return self._rollout_graph_pool

    def _get_policy_rollout_stepper(self) -> _RolloutPolicyStepper:
        if self._stu_rollout_stepper is None:
            self._stu_rollout_stepper = _RolloutPolicyStepper(
                self.policy,
                cuda_graph_rollout=bool(self.cfg.cuda_graph_rollout),
                shape_bucketing=bool(self.cfg.shape_bucketing),
                use_bf16=self.use_bf16,
                graph_pool=self._get_rollout_graph_pool(),
            )
        return self._stu_rollout_stepper

    def _get_ema_rollout_stepper(self) -> _RolloutPolicyStepper:
        if self._ema_rollout_stepper is None:
            self._ema_rollout_stepper = _RolloutPolicyStepper(
                self.ema_policy,
                cuda_graph_rollout=bool(self.cfg.cuda_graph_rollout),
                shape_bucketing=bool(self.cfg.shape_bucketing),
                use_bf16=self.use_bf16,
                graph_pool=self._get_rollout_graph_pool(),
            )
        return self._ema_rollout_stepper

    def _get_fref_rollout_stepper(self) -> Optional[_RolloutPolicyStepper]:
        if self.phase1_frozen_ref_net is None:
            return None
        if self._fref_rollout_stepper is None:
            self._fref_rollout_stepper = _RolloutPolicyStepper(
                self.phase1_frozen_ref_net,
                cuda_graph_rollout=bool(self.cfg.cuda_graph_rollout),
                shape_bucketing=bool(self.cfg.shape_bucketing),
                use_bf16=self.use_bf16,
                graph_pool=self._get_rollout_graph_pool(),
            )
        return self._fref_rollout_stepper

    def _get_m2_rollout_stepper(self) -> Optional[ZeroSyncAIOM2Stepper]:
        if self.phase1_teacher_net is None or not isinstance(self.phase1_teacher_net, AIOM2Net):
            return None
        if self._m2_rollout_stepper is None:
            self._m2_rollout_stepper = ZeroSyncAIOM2Stepper(
                self.phase1_teacher_net, device=self.device, amp=self.use_bf16
            )
        return self._m2_rollout_stepper

    def _invalidate_rollout_steppers(self) -> None:
        if self._stu_rollout_stepper is not None:
            self._stu_rollout_stepper.invalidate()
        if self._ema_rollout_stepper is not None:
            self._ema_rollout_stepper.invalidate()
        if self._fref_rollout_stepper is not None:
            self._fref_rollout_stepper.invalidate()
        if self._m2_rollout_stepper is not None:
            self._m2_rollout_stepper.reset()
        self._m2_step_scratch_pool.clear()

    def enter_phase2(self) -> None:
        """Drop Teacher, RMA Align (and Aux unless Phase 2 AAC aux is enabled), freeze Phase-1 EMA anchor, and build Phase 2 optimizer(s)."""
        self.phase = "phase2"
        eff_backend = self._resolve_compile_backend() if bool(self.cfg.compile_model) else None
        eff_dynamic = not bool(self.cfg.shape_bucketing)
        if self.cfg.phase2_algo == "aac" and float(self.cfg.phase2_aux_coef) > 0.0:
            if self.aux_heads is None:
                self.aux_heads = M6AuxPhysicsHeads(self.m6_cfg.d_ch, self.m6_cfg.d_edge).to(self.device)
                if eff_backend is not None:
                    try:
                        self.aux_heads.compile_modules(
                            mode="default", dynamic=eff_dynamic, backend=eff_backend, allow_b1=True
                        )
                    except Exception:
                        self.aux_heads.uncompile_modules()
        else:
            if float(self.cfg.phase2_aux_coef) > 0.0:
                warnings.warn(
                    f"phase2_aux_coef={self.cfg.phase2_aux_coef} is ignored when phase2_algo={self.cfg.phase2_algo!r}; "
                    "Phase 2 RLOO drops aux_heads (aux supervision in Phase 2 requires phase2_algo='aac').",
                    UserWarning,
                    stacklevel=2,
                )
            self.aux_heads = None
        self.phase1_teacher_net = None
        self.phase1_frozen_ref_net = None
        self._m2_rollout_stepper = None
        self._invalidate_rollout_steppers()
        self.rma_align_head = None
        self.recent_ring.clear()
        self.pair_ring.clear()
        self._pair_fresh_this_step = False
        self.policy.load_state_dict(self.ema_policy.state_dict(), strict=True)
        self.anchor_policy = copy.deepcopy(self.ema_policy).to(self.device).eval()
        for p in self.anchor_policy.parameters():
            p.requires_grad_(False)
        if eff_backend is not None:
            try:
                self.anchor_policy.compile_modules(
                    seq=True, step=False, mode="default", dynamic=eff_dynamic, backend=eff_backend, allow_b1=True
                )
            except Exception:
                self.anchor_policy.uncompile_modules()
        self.optimizer = build_phase2_optimizer(
            self.policy, self.aux_heads, lr=float(self.cfg.phase2_lr), weight_decay=float(self.cfg.weight_decay)
        )
        if self.cfg.phase2_algo == "aac":
            c_d = int(self.cfg.phase2_critic_d)
            c_h = max(1, c_d // 64)
            while c_h > 1 and (c_d % c_h != 0):
                c_h -= 1
            c_cfg = M6PrivConfig(
                d_ch=c_d, d_edge=max(32, c_d // 4), n_layers=int(self.cfg.phase2_critic_layers), n_heads=c_h,
                mf_dim=self.m6_cfg.mf_dim,
            )
            self.priv_critic = M6PrivilegedCritic(c_cfg).to(self.device)
            self.critic_optimizer = torch.optim.AdamW(
                self.priv_critic.parameters(), lr=float(self.cfg.phase2_critic_lr), weight_decay=1e-2, betas=(0.9, 0.99)
            )
        else:
            self.priv_critic = None
            self.critic_optimizer = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _box_v2_coeffs(self) -> tuple[float, float]:
        return (
            float(getattr(self.m6_cfg, "box_v2_linear", BOX_V2_LINEAR)),
            float(getattr(self.m6_cfg, "box_v2_cubic", BOX_V2_CUBIC)),
        )

    def _write_config_json(self) -> None:
        doc: dict[str, Any] = {
            "trainer": "m6_train", "arch": str(self.cfg.arch), "model_name": self.model_display_name,
            "params": int(self.n_params),
            "size": str(self.cfg.m7_preset if self.is_m7_deep else self.cfg.size), "seed": int(self.cfg.seed),
            "planned_total_steps": int(self.cfg.planned_total_steps), "iters": int(self.cfg.planned_total_steps),
            "m6_cfg": self.m6_cfg.to_dict(), "train_cfg": self.cfg.to_dict(),
        }
        if self.is_m7_deep:
            doc["m7_deep_cfg"] = self.m6_cfg.to_dict()
        write_text_atomic(self.out_dir / "config.json", json.dumps(_clean_metric_json(doc), indent=2, allow_nan=False) + "\n")

    def _resolve_resume_path(self) -> Optional[Path]:
        raw = self.cfg.resume
        if not raw or not str(raw).strip():
            return None
        if str(raw).strip().upper() == "AUTO":
            return self.last_ckpt_path if self.last_ckpt_path.is_file() else None
        p = Path(raw).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        return p

    def save_checkpoint(self, completed_step: int) -> None:
        meta = {"phase": self.phase, "seed": int(self.cfg.seed)}
        save_deploy_checkpoint(self.ema_policy, self.actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
        if not self.best_actor_ckpt_path.is_file():
            save_deploy_checkpoint(self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
        last_doc: dict[str, Any] = {
            "step": int(completed_step), "phase": str(self.phase), "arch": str(self.cfg.arch),
            "m6_cfg": self.m6_cfg.to_dict(),
            "train_cfg": self.cfg.to_dict(), "policy_state_dict": self.policy.state_dict(),
            "ema_policy_state_dict": self.ema_policy.state_dict(),
            "aux_heads_state_dict": (self.aux_heads.state_dict() if self.aux_heads is not None else None),
            "privileged_rma_align_state_dict": (self.rma_align_head.state_dict() if self.rma_align_head is not None else None),
            "anchor_policy_state_dict": (self.anchor_policy.state_dict() if self.anchor_policy is not None else None),
            "privileged_critic_state_dict": (self.priv_critic.state_dict() if self.priv_critic is not None else None),
            "critic_optimizer_state_dict": (self.critic_optimizer.state_dict() if self.critic_optimizer is not None else None),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_screen_score": float(self.best_screen_score), "best_screen_step": int(self.best_screen_step),
            "best_full720_score": float(self.best_full720_score), "best_full720_step": int(self.best_full720_step),
            "full_eval_done": sorted(int(s) for s in self._full_eval_done),
            "cum_sim_ticks": int(self.cum_sim_ticks),
            "elapsed_s": float(self._elapsed_offset_s + (time.perf_counter() - self._t_start)),
            "torch_rng_state": torch.get_rng_state(), "py_rng_state": self._rng.getstate(),
        }
        if self.is_m7_deep:
            last_doc["m7_deep_cfg"] = self.m6_cfg.to_dict()
        save_torch_atomic(self.last_ckpt_path, last_doc)

    def load_checkpoint(self, path: Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        saved_phase = str(ck.get("phase", "phase1"))
        self.completed_step = int(ck.get("step", 0))
        if saved_phase == "phase2" and self.phase != "phase2":
            self.enter_phase2()
        self.policy.load_state_dict(ck["policy_state_dict"], strict=True)
        self.ema_policy.load_state_dict(ck["ema_policy_state_dict"], strict=True)
        if saved_phase == "phase2":
            if ck.get("anchor_policy_state_dict") is not None and self.anchor_policy is not None:
                self.anchor_policy.load_state_dict(ck["anchor_policy_state_dict"], strict=True)
            if ck.get("aux_heads_state_dict") is not None and self.aux_heads is not None:
                self.aux_heads.load_state_dict(ck["aux_heads_state_dict"], strict=True)
            if ck.get("optimizer_state_dict") is not None:
                self.optimizer.load_state_dict(ck["optimizer_state_dict"])
            if ck.get("privileged_critic_state_dict") is not None and self.priv_critic is not None:
                self.priv_critic.load_state_dict(ck["privileged_critic_state_dict"], strict=True)
            if ck.get("critic_optimizer_state_dict") is not None and self.critic_optimizer is not None:
                self.critic_optimizer.load_state_dict(ck["critic_optimizer_state_dict"])
        else:
            if self.aux_heads is not None and ck.get("aux_heads_state_dict") is not None:
                self.aux_heads.load_state_dict(ck["aux_heads_state_dict"], strict=True)
            if self.rma_align_head is not None and ck.get("privileged_rma_align_state_dict") is not None:
                self.rma_align_head.load_state_dict(ck["privileged_rma_align_state_dict"], strict=True)
            if ck.get("optimizer_state_dict") is not None and self.phase == "phase1":
                self.optimizer.load_state_dict(ck["optimizer_state_dict"])
        self.best_screen_score, self.best_screen_step = float(ck.get("best_screen_score", -1e18)), int(ck.get("best_screen_step", -1))
        self.best_full720_score, self.best_full720_step = float(ck.get("best_full720_score", -1e18)), int(ck.get("best_full720_step", -1))
        self._full_eval_done = set(int(s) for s in ck.get("full_eval_done", ()))
        self.cum_sim_ticks = int(ck.get("cum_sim_ticks", 0))
        self._elapsed_offset_s = float(ck.get("elapsed_s", 0.0))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])
        if ck.get("py_rng_state") is not None:
            self._rng.setstate(ck["py_rng_state"])
        self._invalidate_rollout_steppers()

    # ------------------------------------------------------------------
    # Phase 1: Causal Oracle + Edge Physics Aux Heads + Smooth DAgger
    # ------------------------------------------------------------------
    def _phase1_is_long_horizon_step(self, step_idx: int) -> bool:
        return int(self.cfg.phase1_long_horizon_segments) > 1 and _phase1_is_long_horizon_step(
            step_idx, int(self.cfg.phase1_long_horizon_every), int(self.cfg.seed)
        )

    def _phase1_long_horizon_segments_for_step(self, step_idx: int) -> int:
        if self._phase1_is_long_horizon_step(step_idx):
            return int(self.cfg.phase1_long_horizon_segments)
        return 1

    def _phase1_episode_steps_for_step(self, step_idx: int) -> int:
        return int(self.cfg.episode_steps) * self._phase1_long_horizon_segments_for_step(step_idx)

    def _sample_phase1_ticket(self, iter_idx: int) -> SearchTicket:
        if self.cfg.b3_profile == DAY1_WIRED_RICH_PROFILE and self.ticket_sampler is sample_search_ticket:
            tkt = sample_day1_wired_rich_ticket(
                iter_idx,
                base_seed=int(self.cfg.seed),
                batch_size=int(self.cfg.phase1_batch_size),
                max_batch_24=int(self.cfg.max_batch_24),
                max_batch_48=int(self.cfg.max_batch_48),
                max_batch_mech=int(self.cfg.max_batch_mech),
                max_batch_mech_heavy=int(self.cfg.max_batch_mech_heavy),
                max_batch_comp=int(self.cfg.max_batch_comp),
                max_batch_mother=int(self.cfg.max_batch_mother),
                max_prehistory=int(self.cfg.max_prehistory),
                use_work_order=bool(self.cfg.use_work_order),
                use_mother_graph=bool(self.cfg.use_mother_graph),
                include_siso=bool(self.cfg.include_siso),
                include_stitch=True,
                exclude_unstable_trip=False,
                quiet_prob=PHASE1_QUIET_PROB,
                ticket_id_offset=3_000_000,
                matched_wiring_swap_prob=float(self.cfg.matched_wiring_swap_prob),
            )
        else:
            tkt = self.ticket_sampler(iter_idx, self.p1_ticket_cfg)
            if self.ticket_sampler is sample_search_ticket and (not tkt.quiet):
                hfn = _resolve_ticket_hash(getattr(self.p1_ticket_cfg, "ticket_hash_mode", "full"))
                h_q = _u64_float(hfn(int(self.p1_ticket_cfg.seed), int(iter_idx), "m5_search_quiet_v1"))
                if (h_q < PHASE1_QUIET_PROB) and (tkt.domain != "hflash_linear" or tkt.family not in _NON_QUIET_LINEAR_FAMILIES):
                    tkt = SearchTicket(**{**asdict(tkt), "quiet": True})
        if self.cfg.effective_warm_history_mode == "natural_rich":
            eff_pm = "quiet_calm" if bool(tkt.quiet) else ("cold_start" if int(tkt.prehistory_steps) <= 0 else "warm_natural")
            tkt = SearchTicket(**{**asdict(tkt), "prehistory_mode": eff_pm})
        if self.cfg.phase1_best_of_3:
            tkt = SearchTicket(**{**asdict(tkt), "batch_size": max(1, int(tkt.batch_size) // 3)})
        elif self.cfg.phase1_dual_rollout:
            tkt = SearchTicket(**{**asdict(tkt), "batch_size": max(1, int(tkt.batch_size) // 2)})
        if self._phase1_long_horizon_segments_for_step(int(iter_idx) + 1) > 1:
            b_lh = max(2, int(round(float(tkt.batch_size) * float(self.cfg.phase1_long_horizon_batch_scale))))
            tkt = SearchTicket(**{**asdict(tkt), "batch_size": b_lh})
        return tkt

    def _will_use_continuous_scale(self, step_idx: int) -> bool:
        cfg = self.cfg
        if (
            (not bool(cfg.handover_curriculum))
            or float(cfg.handover_continuous_scale_prob) <= 0.0
            or (self.batch_builder is not build_batch_for_search_ticket)
        ):
            return False
        hc_rng = random.Random(_mix_hash(int(cfg.seed), int(step_idx), "m63_handover_curr_v1") & 0x7FFFFFFF)
        return hc_rng.random() < float(cfg.handover_continuous_scale_prob)

    def _plan_continuous_scale_episode(
        self, step_idx: int, tkt: SearchTicket, *, branch_div: int
    ) -> Optional[tuple[Any, int, int, bool, int, random.Random]]:
        """Deterministically resolve continuous-scale handover pack spec & RNG state (None if not continuous-scale)."""
        cfg = self.cfg
        if (
            (not bool(cfg.handover_curriculum))
            or float(cfg.handover_continuous_scale_prob) <= 0.0
            or (self.batch_builder is not build_batch_for_search_ticket)
        ):
            return None
        hc_rng = random.Random(_mix_hash(int(cfg.seed), int(step_idx), "m63_handover_curr_v1") & 0x7FFFFFFF)
        if hc_rng.random() >= float(cfg.handover_continuous_scale_prob):
            return None
        spec = sample_continuous_mixed_scale_spec(
            hc_rng, max_loops=int(cfg.handover_max_loops), prior_weights=cfg.handover_prior_mix,
        )
        b_cap = int(cfg.phase1_batch_size)
        if spec.total_cv >= 40:
            b_cap = min(b_cap, int(cfg.max_batch_48))
        elif spec.total_cv >= 20:
            b_cap = min(b_cap, int(cfg.max_batch_24))
        b_cont = max(1, b_cap // max(1, int(branch_div)))
        if self._phase1_long_horizon_segments_for_step(step_idx) > 1:
            b_cont = max(2, int(round(float(b_cont) * float(cfg.phase1_long_horizon_batch_scale))))
        pre_ep = min(int(cfg.max_prehistory), int(tkt.prehistory_steps))
        quiet_ep = bool(tkt.quiet)
        cont_seed = _train_seed(step_idx - 1, int(cfg.seed) + 63_000, "m63_cont_env")
        return spec, b_cont, pre_ep, quiet_ep, cont_seed, hc_rng

    def _load_phase1_episode(
        self,
        step_idx: int,
        t_ctrl: int,
        prefetcher: Optional[SearchBatchPrefetcher],
        *,
        branch_div: int,
    ) -> tuple[ProcessBatch, SimState, SearchTicket, str, str, str, str, int, bool, Optional[PriorDisclosureMask], float]:
        """Load one Phase 1 episode batch, optionally applying M.6.3 generalized handover curriculum."""
        cfg, dev = self.cfg, self.device
        t0 = time.perf_counter()
        tkt = self._sample_phase1_ticket(step_idx - 1)
        if not bool(cfg.handover_curriculum):
            batch, state, _ = (
                prefetcher.get(tkt, device=dev, steps=t_ctrl)
                if (prefetcher is not None and self.batch_builder is build_batch_for_search_ticket)
                else self.batch_builder(tkt, steps=t_ctrl, device=dev)
            )
            if (
                float(cfg.phase1_event_timing_aug_prob) > 0.0
                and str(tkt.domain) == "hflash_linear"
                and (not bool(tkt.quiet))
            ):
                apply_event_timing_augmentation(
                    batch,
                    pre_steps=int(tkt.prehistory_steps),
                    t_ctrl=int(t_ctrl),
                    prob=float(cfg.phase1_event_timing_aug_prob),
                    seed=_mix_hash(int(cfg.seed), int(step_idx), "m6_event_timing_aug_v1"),
                    quiet=bool(tkt.quiet),
                )
            return (
                batch, state, tkt,
                str(tkt.domain), str(tkt.family), str(tkt.prior_mode), str(tkt.prehistory_mode),
                int(tkt.prehistory_steps), bool(tkt.quiet), None, time.perf_counter() - t0,
            )

        cont_plan = self._plan_continuous_scale_episode(step_idx, tkt, branch_div=branch_div)
        if cont_plan is not None:
            spec, b_cont, pre_ep, quiet_ep, cont_seed, hc_rng = cont_plan
            if self._cont_prefetcher is not None:
                batch, state, _ = self._cont_prefetcher.get(
                    step_idx, spec, batch_size=b_cont, steps=t_ctrl,
                    prehistory_steps=pre_ep, quiet=quiet_ep, seed=cont_seed, device=dev,
                )
            else:
                batch, state, _ = build_continuous_mixed_scale_batch(
                    spec, batch_size=b_cont, steps=t_ctrl, prehistory_steps=pre_ep,
                    quiet=quiet_ep, seed=cont_seed, device=dev,
                )
            eff_domain = "hflash_handover_cont"
            eff_family = f"cont_{spec.pack_kind}_n{spec.total_cv}x{spec.total_mv}"
            eff_prior_mode = str(spec.prior_mode)
            eff_pre_mode = (
                "prbs"
                if (eff_prior_mode == "none" or (eff_prior_mode != "full" and pre_ep > 0 and hc_rng.random() < 0.5))
                else str(tkt.prehistory_mode)
            )
        else:
            hc_rng = random.Random(_mix_hash(int(cfg.seed), int(step_idx), "m63_handover_curr_v1") & 0x7FFFFFFF)
            if float(cfg.handover_continuous_scale_prob) > 0.0 and (self.batch_builder is build_batch_for_search_ticket):
                hc_rng.random()
            batch, state, _ = (
                prefetcher.get(tkt, device=dev, steps=t_ctrl)
                if (prefetcher is not None and self.batch_builder is build_batch_for_search_ticket)
                else self.batch_builder(tkt, steps=t_ctrl, device=dev)
            )
            eff_domain = str(tkt.domain)
            eff_family = str(tkt.family)
            eff_prior_mode = str(sample_generalized_prior_mode(hc_rng, weights=cfg.handover_prior_mix))
            pre_ep = int(tkt.prehistory_steps)
            quiet_ep = bool(tkt.quiet)
            eff_pre_mode = "prbs" if eff_prior_mode == "none" else str(tkt.prehistory_mode)

        obs0_raw = hflash_observe(batch, state, 0, units="normalized", unpaired=False)
        gen_prior_mask = sample_prior_disclosure_mask(obs0_raw, eff_prior_mode, hc_rng)
        if cfg.effective_warm_history_mode == "natural_rich":
            eff_pre_mode = "quiet_calm" if quiet_ep else ("cold_start" if pre_ep <= 0 else "warm_natural")
        return (
            batch, state, tkt,
            eff_domain, eff_family, eff_prior_mode, eff_pre_mode,
            pre_ep, quiet_ep, gen_prior_mask, time.perf_counter() - t0,
        )

    def _build_b3_teacher_adapters(
        self,
        *,
        b_tri: int,
        ep_has_dual: bool,
        use_zero_sync: bool,
        shape_bucketing: bool,
    ) -> tuple[AIOM2Controller, Any]:
        """Build `AIOM2Controller` + sequence teacher net with optional `ZeroSyncAIOM2Stepper` & static bucketing."""
        assert self.phase1_teacher_net is not None
        dev = self.device
        big_gpu = (
            dev.type == "cuda"
            and torch.cuda.is_available()
            and int(torch.cuda.get_device_properties(dev).total_memory) >= 40_000_000_000
        )
        can_zero_sync = (
            bool(use_zero_sync)
            and isinstance(self.phase1_teacher_net, AIOM2Net)
            and (AIOM2Controller.act is _ORIG_M2_CTL_ACT)
        )
        if can_zero_sync:
            m2_stepper = self._get_m2_rollout_stepper()
            assert m2_stepper is not None
            m2_stepper.reset(use_dual=ep_has_dual)
            t_net_step: Any = _ZeroSyncM2NetAdapter(
                m2_stepper,
                use_dual=ep_has_dual,
                shape_bucketing=bool(shape_bucketing),
                pool=self._m2_step_scratch_pool,
            )
        else:
            t_net_step = self.phase1_teacher_net
        teacher_ctl = AIOM2Controller(
            t_net_step,
            device=dev,
            amp=self.use_bf16,
            max_batch=(max(1, int(b_tri)) if big_gpu else None),
            sync_every=0,
            strict_finite=False,
        )
        teacher_ctl.reset()
        teacher_ctl._units = "normalized"
        t_net_seq: Any = (
            _BucketedM2SeqAdapter(self.phase1_teacher_net, use_dual=ep_has_dual)
            if (bool(shape_bucketing) and isinstance(self.phase1_teacher_net, AIOM2Net))
            else self.phase1_teacher_net
        )
        return teacher_ctl, t_net_seq

    @torch.no_grad()
    def _relabel_public_ref_dagger(
        self,
        *,
        f_dag: tuple[torch.Tensor, ...],
        stu_clip_l: Sequence[Mapping[str, Any]],
        dag_u_idx: torch.Tensor,
        mm_dag: torch.Tensor,
        alive_dag: torch.Tensor,
        gauge_orig: Optional[GaugeAugBatch],
        pre: int,
        t_ctrl: int,
        C: int,
        M: int,
        ep_compact_ms: bool,
        is_box_v2: bool,
        fp64: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Relabel Student's own visited public states using frozen public-obs reference policy."""
        assert self.phase1_frozen_ref_net is not None
        dev = self.device
        k_dag = int(dag_u_idx.numel())
        mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(f_dag[0].shape[1]), is_public_ref=True)
        act_chunks_d: list[torch.Tensor] = []
        for b0 in range(0, k_dag, mb_t):
            b1 = min(k_dag, b0 + mb_t)
            f_mb = tuple(x[b0:b1] for x in f_dag)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                out_d = self.phase1_frozen_ref_net.forward_seq(*f_mb, compact_ms=ep_compact_ms)
            if is_box_v2:
                act_chunks_d.append(
                    out_d["delta_box_pub"][:, pre:].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                )
            else:
                act_chunks_d.append(
                    out_d["a_pub"][:, pre:].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                )
        clip_flat = {
            k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * t_ctrl, M)
            for k in stu_clip_l[0]
        }
        ss_dag = f_dag[5][:, pre:]
        if is_box_v2:
            b_lin, b_cub = self._box_v2_coeffs()
            db_dag_flat = torch.cat(act_chunks_d, dim=0).reshape(k_dag * t_ctrl, M)
            a_dag_sim = box_v2_to_slew_action(
                db_dag_flat, clip_flat, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev
            )
            auth_d_f, pub_d_f = compute_public_write_auth_and_clip(
                clip_flat, a_dag_sim, device=dev, unbatched=False, use_fp64=fp64
            )
            ora_dag_can = (pub_d_f.reshape(k_dag, t_ctrl, M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
            ora_dag_g = _slew_to_box_v2_y_target(
                ora_dag_can.reshape(k_dag * t_ctrl, M), clip_flat,
                use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev,
                linear=b_lin, cubic=b_cub,
            ).reshape(k_dag, t_ctrl, M)
        else:
            a_dag_raw = torch.cat(act_chunks_d, dim=0)
            g_dag = gauge_orig.select_units(dag_u_idx) if gauge_orig is not None else None
            a_dag_sim = gauge_action_to_sim(a_dag_raw, g_dag) if g_dag is not None else a_dag_raw
            auth_d_f, pub_d_f = compute_public_write_auth_and_clip(
                clip_flat, a_dag_sim.reshape(k_dag * t_ctrl, M), device=dev, unbatched=False, use_fp64=fp64
            )
            ora_dag_can = (pub_d_f.reshape(k_dag, t_ctrl, M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
            ora_dag_g = sim_action_to_gauge(ora_dag_can, g_dag) if g_dag is not None else ora_dag_can
        am_dag = auth_d_f.reshape(k_dag, t_ctrl, M) & (mm_dag > 0.5) & alive_dag[:, :, None]
        return ora_dag_g, am_dag

    @torch.no_grad()
    def _phase1_collect_best_of_3_fastpath(
        self,
        *,
        step_idx: int,
        t_ctrl: int,
        batch: ProcessBatch,
        state: SimState,
        tkt: SearchTicket,
        eff_domain: str,
        eff_family: str,
        eff_prior_mode: str,
        eff_pre_mode: str,
        pre: int,
        quiet_ep: bool,
        gen_prior_mask: Optional[PriorDisclosureMask],
        t_env_s: float,
        t0_r: float,
        obs0: Mapping[str, Any],
        mm_orig: torch.Tensor,
        prior_b: torch.Tensor,
        obs0_m: Mapping[str, Any],
        ep_has_dual: bool,
        ep_compact_ms: bool,
        mv_sign_known_0: torch.Tensor,
        art3_ora_bm: torch.Tensor,
        outer_pi_orig: torch.Tensor,
        has_outer_pi: bool,
        wcl_tanh_cap: float,
        ora_damping: float,
        told_u: torch.Tensor,
        gen: torch.Generator,
        gauge_orig: Optional[GaugeAugBatch],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Full G4 Roof-Line Best-of-3 collector uniting PR #776 + #777 + #778 with `< 1e-5` FP32 parity."""
        cfg, dev = self.cfg, self.device
        sim_dev, B_tri, C, M = batch.device, int(batch.n), int(batch.ncv), int(batch.nmv)
        fp64 = dev.type == "cpu"
        use_hc = gen_prior_mask is not None
        obs_unpaired = (not use_hc) and (eff_prior_mode == "none")
        use_omni_cfg = cfg.phase1_teacher == "omniplan"
        step_use_fref = (
            (self.phase1_frozen_ref_net is not None)
            and (float(cfg.phase1_frozen_ref_prob) > 0.0)
            and (_u64_float(_mix_hash(int(cfg.seed), int(step_idx), "m6_b3_fref_v1")) < float(cfg.phase1_frozen_ref_prob))
        )
        use_omni = use_omni_cfg and (not step_use_fref)
        max_aux_c = max(float(cfg.aux_coef), float(cfg.aux_coef_final) if cfg.aux_coef_final is not None else 0.0)
        max_sel_c = max(float(cfg.sel_bce_coef), float(cfg.sel_bce_coef_final) if cfg.sel_bce_coef_final is not None else 0.0)
        need_aux = ((self.aux_heads is not None) and (max_aux_c > 0.0)) or (
            bool(self.m6_cfg.selective_graph) and (max_sel_c > 0.0)
        )
        wcl_aux = bool(cfg.wired_closed_loop_aux)
        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space
        is_box_v2 = act_s == "box_v2"
        need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
        self._pair_fresh_this_step = False
        pair_max_u = min(
            int(cfg.paired_recovery_max_units),
            2 if (C >= 40 or str(eff_domain) in ("hflash_mech", "hflash_mother")) else (4 if C >= 20 else int(cfg.paired_recovery_max_units)),
        )
        do_pair, pair_h_rec, pair_t_fork, pair_rng = choose_paired_fork_plan(
            cfg.paired_recovery_prob, t_ctrl, pre, cfg.paired_recovery_horizon,
            need_blind_wait=(eff_prior_mode != "full" or has_outer_pi), seed=cfg.seed, step_idx=step_idx,
            quiet=bool(quiet_ep), prior_mode=str(eff_prior_mode),
        )

        use_pol_stepper = bool(cfg.cuda_graph_rollout) or bool(cfg.shape_bucketing)
        stu_stepper: Optional[_RolloutPolicyStepper] = None
        ema_stepper: Optional[_RolloutPolicyStepper] = None
        if use_pol_stepper:
            stu_stepper = self._get_policy_rollout_stepper()
            stu_stepper.reset_episode()
            pol_for_rollout: Any = stu_stepper.as_policy_proxy()
            if step_use_fref:
                fref_stepper = self._get_fref_rollout_stepper()
                if fref_stepper is not None:
                    fref_stepper.reset_episode()
                    ema_for_rollout = fref_stepper.as_policy_proxy()
                else:
                    ema_for_rollout = self.phase1_frozen_ref_net
            elif not use_omni:
                ema_stepper = self._get_ema_rollout_stepper()
                ema_stepper.reset_episode()
                ema_for_rollout = ema_stepper.as_policy_proxy()
            else:
                ema_for_rollout = None
        else:
            pol_for_rollout = self.policy
            ema_for_rollout = (
                self.phase1_frozen_ref_net if step_use_fref else (None if use_omni else self.ema_policy)
            )

        teacher_ctl: Optional[AIOM2Controller] = None
        t_net_seq: Any = self.phase1_teacher_net
        if use_omni:
            teacher_ctl, t_net_seq = self._build_b3_teacher_adapters(
                b_tri=B_tri,
                ep_has_dual=ep_has_dual,
                use_zero_sync=True,
                shape_bucketing=bool(cfg.shape_bucketing),
            )

        ora_cls: type[AdaptiveCausalOracleM2] = (
            CachedAdaptiveCausalOracleM2
            if (AdaptiveCausalOracleM2 is _ORIG_ADAPTIVE_ORACLE_CLS)
            else AdaptiveCausalOracleM2
        )

        # Direct PR #778 fast-path when PreallocatedRolloutFrameBuffer & paired_recovery are not needed
        if (not bool(cfg.cuda_graph_rollout)) and (not do_pair) and (AIOM2Controller.act is _ORIG_M2_CTL_ACT):
            traj, fast_tel, ora_stats = run_fast_best_of_3_rollout(
                batch=batch,
                state=state,
                pre_steps=pre,
                t_ctrl=t_ctrl,
                prior_b=prior_b,
                prior_mode=eff_prior_mode,
                prehistory_mode=eff_pre_mode,
                quiet=bool(quiet_ep),
                policy=pol_for_rollout,
                m6_cfg=self.m6_cfg,
                device=dev,
                use_omni=use_omni,
                teacher_ctl=teacher_ctl,
                teacher_net=t_net_seq,
                ema_policy=ema_for_rollout,
                branch1_is_public_ref=step_use_fref,
                gen_prior_mask=gen_prior_mask,
                gauge_orig=gauge_orig,
                guard_mode=cfg.guard_mode,
                gen=gen,
                ac_type=self.ac_type,
                use_bf16=self.use_bf16,
                compact_ms=ep_compact_ms,
                need_aux=need_aux,
                wcl_aux=wcl_aux,
                oracle_horizon=int(cfg.oracle_horizon),
                oracle_replan_every=max(1, int(cfg.oracle_replan_every)),
                ora_damping=ora_damping,
                ora_margin=float(cfg.phase1_best_of_3_ora_margin),
                wcl_tanh_cap=wcl_tanh_cap,
                w_min=float(cfg.phase1_dual_w_min),
                w_max=float(cfg.phase1_dual_w_max),
                self_anchor=float(cfg.phase1_dual_self_anchor),
                dagger_mult=float(cfg.phase1_dual_dagger_mult),
                quiet_weight=1.0,
                enable_factor_cache=True,
                skip_tripped_units=True,
                oracle_cls=ora_cls,
                allow_cold_dual_oracle=bool(cfg.b3_allow_cold_dual_oracle),
                strict_cascade_visibility=bool(cfg.b3_strict_cascade_visibility),
                all_trip_survival_tiebreak=bool(cfg.b3_all_trip_survival_tiebreak),
                survival_margin_steps=int(cfg.b3_survival_margin_steps),
                survival_min_steps=int(cfg.b3_survival_min_steps),
                survival_crash_tail_steps=int(cfg.b3_survival_crash_tail_steps),
                survival_weight_cap=float(cfg.b3_survival_weight_cap),
                tbptt_seg_len=(int(cfg.episode_steps) if int(t_ctrl) > int(cfg.episode_steps) else None),
                policy_for_seq=self.policy,
                export_pol_state_fn=(stu_stepper.export_unpadded_state if stu_stepper is not None else None),
            )
            self._last_b3_fast_stats = ora_stats.to_dict()
            n_segs_fp = max(1, int(t_ctrl) // max(1, int(cfg.episode_steps)))
            return traj, {
                "domain": eff_domain, "family": eff_family, "prior_mode": eff_prior_mode,
                "op_cost": float(fast_tel["b3_op_stu"]),
                "trip_rate": float(fast_tel["b3_trip_stu"]),
                "tbh": float("nan"),
                "t_env_s": float(t_env_s),
                "b3_branch1_fref": int(step_use_fref),
                "p1_t_ctrl": int(t_ctrl),
                "p1_segments": int(n_segs_fp),
                **fast_tel,
            }

        # Full Roof-Line Best-of-3: PR #778 (1x prehistory + 2B+K sparse compaction + CachedOracle)
        # + PR #777 (CUDAGraphM6Stepper + ZeroSyncAIOM2Stepper + PreallocatedRolloutFrameBuffer)
        # + PR #776 (Static 9-bucket step/teacher padding) + Paired Recovery!
        def _mask_obs_local(obs_in: Mapping[str, Any], pb: torch.Tensor, gpm: Optional[PriorDisclosureMask]) -> Mapping[str, Any]:
            if gpm is not None:
                return apply_generalized_prior_mask(obs_in, eff_prior_mode, mask=gpm)
            return _mask_obs_by_prior(obs_in, pb, eff_prior_mode)

        t_use_nom = (
            getattr(self.phase1_teacher_net, "slew_coord_version", "capped_v1") == "nominal_v2"
            if (use_omni and self.phase1_teacher_net is not None) else False
        )
        m2_act_patched = use_omni and (AIOM2Controller.act is not _ORIG_M2_CTL_ACT)
        batch_orig, prior_orig, gen_prior_mask_orig = batch, prior_b, gen_prior_mask

        pre_res = replay_shared_prehistory_then_expand(
            batch=batch,
            state=state,
            pre_steps=pre,
            prior_b=prior_b,
            prior_mode=eff_prior_mode,
            prehistory_mode=eff_pre_mode,
            quiet=bool(quiet_ep),
            policy=pol_for_rollout,
            m6_cfg=self.m6_cfg,
            device=dev,
            ema_policy=ema_for_rollout,
            teacher_ctl=(teacher_ctl if (use_omni and not m2_act_patched) else None),
            record_student_m2_buf=use_omni,
            gen_prior_mask=gen_prior_mask,
            gauge_orig=gauge_orig,
            outer_pi_orig=outer_pi_orig,
            told_u=told_u,
            guard_mode=cfg.guard_mode,
            gen=gen,
            ac_type=self.ac_type,
            use_bf16=self.use_bf16,
            compact_ms=ep_compact_ms,
            obs_unpaired=obs_unpaired,
            compact_branches=True,
            allow_cold_dual_oracle=bool(cfg.b3_allow_cold_dual_oracle),
            strict_cascade_visibility=bool(cfg.b3_strict_cascade_visibility),
        )
        assert pre_res.compactor is not None and pre_res.compacted_rollout is not None
        comp = pre_res.compactor
        crs = pre_res.compacted_rollout
        B_comp = comp.b_comp
        K_ora = comp.k_ora

        cold_gate: Optional[ColdDualCausalProbeGate] = None
        if bool(cfg.b3_allow_cold_dual_oracle) and comp.has_oracle and pre_res.mv_need_id_bm is not None:
            need_id_k = pre_res.mv_need_id_bm.index_select(0, comp.ora_elig_units)
            if bool(need_id_k.any().item()):
                cold_gate = ColdDualCausalProbeGate(
                    need_id_km=need_id_k,
                    cum_du_km=pre_res.cum_du_bm.index_select(0, comp.ora_elig_units),
                    pre_steps=int(pre),
                )

        batch_c, state_c, obs_tr = crs.batch, crs.state, crs.obs_tr
        prior_c, gpm_c, gauge_c = crs.prior, crs.gen_prior_mask, crs.gauge
        assert prior_c is not None and crs.outer_pi is not None and crs.told_u is not None and crs.prev_yt is not None
        outer_pi_c, told_c, prev_yt = crs.outer_pi, crs.told_u, crs.prev_yt
        pol_st, ema_st = pre_res.pol_st, pre_res.ema_st
        t_stu_buf = pre_res.t_stu_buf
        t_pis = pre_res.t_pis
        prev_act_stu = pre_res.prev_act_stu
        stu_clip_l: list[dict[str, Any]] = []

        ora_runner = FastWCLOracleRunner(
            batch_ora=crs.batch_ora,
            outer_pi_ora=crs.outer_pi_ora,
            nmv=M,
            device=dev,
            horizon=int(cfg.oracle_horizon),
            replan_every=max(1, int(cfg.oracle_replan_every)),
            ora_damping=ora_damping,
            wcl_tanh_cap=wcl_tanh_cap,
            enable_factor_cache=True,
            skip_tripped_units=True,
            oracle_cls=ora_cls,
        )

        aux_oracle: Optional[AdaptiveCausalOracleM2] = None
        if need_aux and t_ctrl > 0:
            aux_oracle = init_expanded_aux_oracle_at_handoff(
                batch_1x=pre_res.batch_1x,
                state_1x=pre_res.state_1x,
                batch_exp=batch_c,
                expand_idx=comp.expand_idx,
                k_handoff=int(pre),
                wcl_aux=wcl_aux,
            )

        post_fb: Optional[PreallocatedRolloutFrameBuffer] = None
        if t_ctrl > 0:
            extra_specs: dict[str, tuple[Sequence[int], torch.dtype]] = {}
            if need_aux:
                extra_specs["a_fut"] = ((M, 5), torch.float32)
                if wcl_aux:
                    extra_specs["aux_trusted_mask"] = ((M,), torch.bool)
            post_fb = PreallocatedRolloutFrameBuffer.for_m6_rollout(
                t_ctrl,
                B_comp,
                C,
                M,
                cf_dim=self.m6_cfg.cf_dim,
                mf_dim=self.m6_cfg.mf_dim,
                device=dev,
                include_outputs=False,
                include_training_masks=True,
                include_aux=need_aux,
                extra_specs=(extra_specs if extra_specs else None),
            )

        trip_comp = (state_c.fail | state_c.tripped).to(device=dev, dtype=torch.bool)
        clean_c_l: list[torch.Tensor] = []
        ucap_c_l: list[torch.Tensor] = []
        tr_c_l: list[torch.Tensor] = []
        has_lin: Optional[torch.Tensor] = None
        pair_snap: Optional[PairedForkSnapshot] = None
        seg_len_fp = int(cfg.episode_steps)
        n_segs_fp = (int(t_ctrl) + seg_len_fp - 1) // seg_len_fp if (seg_len_fp > 0 and int(t_ctrl) > seg_len_fp) else 1
        stu_seg_snaps_fp: list[Union[M6State, M7DeepState]] = []

        for t_i in range(t_ctrl):
            k_sim = pre + t_i
            if n_segs_fp > 1 and t_i > 0 and (t_i % seg_len_fp == 0):
                st_snap_fp = stu_stepper.export_unpadded_state() if stu_stepper is not None else pol_st
                if st_snap_fp is not None:
                    stu_seg_snaps_fp.append(
                        clone_policy_state_to_device(canonicalize_policy_state_rings(st_snap_fp), "cpu")
                    )
            if do_pair and t_i == pair_t_fork and pair_rng is not None:
                pol_st_pair = stu_stepper.export_unpadded_state() if stu_stepper is not None else pol_st
                pair_snap = capture_paired_fork_snapshot(
                    t_i, k_sim, slice_sim_state_contiguous(state_c, 0, B_tri), pol_st_pair,
                    select_obs_tracker(obs_tr, comp.stu_idx), prev_yt[comp.stu_slice],
                    stu_idx=torch.arange(B_tri, device=dev, dtype=torch.long), need_stu=True,
                    max_units=pair_max_u, rng=pair_rng, device=dev, sim_device=sim_dev,
                    prefer_mask=outer_pi_orig.any(dim=-1) if has_outer_pi else None,
                )
            obs_t = hflash_observe(batch_c, state_c, k_sim, units="normalized", unpaired=obs_unpaired)
            obs_t_m = _mask_obs_local(obs_t, prior_c, gpm_c)
            obs_t_stu = apply_gauge_to_obs(obs_t_m, gauge_c)
            box_geom_t = (
                _resolve_tick_box_geom(obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                if need_box_tr else None
            )
            feats = extract_m6_step_features(
                obs_t_stu, obs_tr, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            _, _, _, _, mm, s_sign, _, obs_tr = feats
            assert post_fb is not None
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                post_fb.write(k_nm, t_i, ft)
            alive_pre = (~(state_c.fail | state_c.tripped)).to(device=dev, dtype=torch.bool)

            # Branch 0: Student (zero-copy contiguous slice `[0:B]`)
            stu_f = tuple(t[comp.stu_slice] for t in feats[:7])
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                out_s = pol_for_rollout.step(*stu_f, pol_st, inplace_state=True, compact_ms=ep_compact_ms)
            pol_st = out_s["state"]
            obs_s_raw = slice_obs_contiguous(obs_t, 0, B_tri, B_comp)
            obs_s_stu = slice_obs_contiguous(obs_t_stu, 0, B_tri, B_comp)
            box_geom_s = slice_box_geom_contiguous(box_geom_t, 0, B_tri)
            du_req_box_stu: Optional[torch.Tensor] = None
            if is_box_v2:
                assert box_geom_s is not None
                db_s = out_s["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_s_sim = _box_to_slew_with_geom(db_s, box_geom_s)
                auth_s, a_stu = compute_public_write_auth_and_clip(obs_s_raw, a_s_sim, device=dev, unbatched=False, use_fp64=fp64)
                du_req_box_stu = _clip_delta_box_with_geom(db_s, auth_s & alive_pre[comp.stu_slice, None], box_geom_s)
                a_stu_gauge = sim_action_to_gauge(a_stu, gauge_orig)
            else:
                a_s_raw = out_s["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                auth_s_g, a_stu_g = compute_public_write_auth_and_clip(
                    (obs_s_stu if gauge_orig is not None else obs_s_raw), a_s_raw, device=dev, unbatched=False, use_fp64=fp64
                )
                a_stu_gauge = a_stu_g
                if gauge_orig is not None:
                    auth_s, a_stu = compute_public_write_auth_and_clip(
                        obs_s_raw, gauge_action_to_sim(a_stu_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64
                    )
                else:
                    auth_s, a_stu = auth_s_g, a_stu_g
            a_stu_can = (a_stu * s_sign[comp.stu_slice] * mm[comp.stu_slice]).clamp(-1.0, 1.0)

            # Branch 1: OmniPlan (single-pass contiguous `2*B` M2 encode + ZeroSyncAIOM2Stepper) or EMA
            obs_o_raw = slice_obs_contiguous(obs_t, B_tri, 2 * B_tri, B_comp)
            du_req_box_omni: Optional[torch.Tensor] = None
            if use_omni:
                assert teacher_ctl is not None
                if m2_act_patched:
                    obs_o_m = slice_obs_contiguous(obs_t_m, B_tri, 2 * B_tri, B_comp)
                    a_omni_raw = teacher_ctl.act(obs_o_m).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    enc_s = encode_public_obs_m2_dual(
                        slice_obs_contiguous(obs_t_m, 0, B_tri, B_comp),
                        prev_act_stu, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom,
                    )
                    for i_t in range(7):
                        t_stu_buf[i_t].append(enc_s[i_t])
                    t_pis = bool(enc_s[7])
                else:
                    obs_so_m = slice_obs_contiguous(obs_t_m, 0, 2 * B_tri, B_comp)
                    if prev_act_stu is not None and teacher_ctl._prev_act is not None:
                        prev_act_so: Optional[torch.Tensor] = torch.cat((prev_act_stu, teacher_ctl._prev_act), dim=0)
                    elif prev_act_stu is None and teacher_ctl._prev_act is None:
                        prev_act_so = None
                    else:
                        z_b = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
                        prev_act_so = torch.cat(
                            (prev_act_stu if prev_act_stu is not None else z_b, teacher_ctl._prev_act if teacher_ctl._prev_act is not None else z_b),
                            dim=0,
                        )
                    enc_so = encode_public_obs_m2_dual(
                        obs_so_m, prev_act_so, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom
                    )
                    enc_omni = (*(t[B_tri : 2 * B_tri] for t in enc_so[:7]), bool(enc_so[7]))
                    a_omni_raw = _teacher_act_from_encoded(teacher_ctl, enc_omni).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    for i_t in range(7):
                        t_stu_buf[i_t].append(enc_so[i_t][:B_tri])
                    t_pis = bool(enc_so[7])
                auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, a_omni_raw, device=dev, unbatched=False, use_fp64=fp64)
                stu_clip_l.append({ck: obs_s_raw[ck] for ck in _CLIP_OBS_KEYS if obs_s_raw.get(ck) is not None})
            else:
                assert ema_for_rollout is not None
                omni_f = tuple(t[comp.omni_slice] for t in feats[:7])
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out_e = ema_for_rollout.step(*omni_f, ema_st, inplace_state=True, compact_ms=ep_compact_ms)
                ema_st = out_e["state"]
                if is_box_v2:
                    box_geom_o = slice_box_geom_contiguous(box_geom_t, B_tri, 2 * B_tri)
                    assert box_geom_o is not None
                    db_e = out_e["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                    auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, _box_to_slew_with_geom(db_e, box_geom_o), device=dev, unbatched=False, use_fp64=fp64)
                    du_req_box_omni = _clip_delta_box_with_geom(db_e, auth_o & alive_pre[comp.omni_slice, None], box_geom_o)
                else:
                    a_e_raw = out_e["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    obs_o_stu = slice_obs_contiguous(obs_t_stu, B_tri, 2 * B_tri, B_comp)
                    auth_o_g, a_e_g = compute_public_write_auth_and_clip(
                        (obs_o_stu if gauge_orig is not None else obs_o_raw), a_e_raw, device=dev, unbatched=False, use_fp64=fp64
                    )
                    if gauge_orig is not None:
                        auth_o, a_omni = compute_public_write_auth_and_clip(
                            obs_o_raw, gauge_action_to_sim(a_e_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64
                        )
                    else:
                        auth_o, a_omni = auth_o_g, a_e_g
                if step_use_fref:
                    stu_clip_l.append({ck: obs_s_raw[ck] for ck in _CLIP_OBS_KEYS if obs_s_raw.get(ck) is not None})
            a_omni_can = (a_omni * s_sign[comp.omni_slice] * mm[comp.omni_slice]).clamp(-1.0, 1.0)

            # Branch 2: Compacted `K`-unit Damped-WCL-Oracle (0 calls when K == 0 or all tripped!)
            if comp.has_oracle:
                st_c = slice_sim_state_contiguous(state_c, 2 * B_tri, B_comp)
                obs_c = slice_obs_contiguous(obs_t, 2 * B_tri, B_comp, B_comp)
                mm_ora_t = mm[comp.ora_slice]
                alive_ora_t = alive_pre[comp.ora_slice]
                if cold_gate is not None:
                    mv_ready_t, ora_alive_q = cold_gate.pre_oracle_masks(
                        k_sim=k_sim, mm_ora=mm_ora_t, alive_ora=alive_ora_t
                    )
                else:
                    mv_ready_t, ora_alive_q = None, alive_ora_t
                ora_out = ora_runner.step(
                    state_ora=st_c,
                    obs_ora=obs_c,
                    s_sign_ora=s_sign[comp.ora_slice],
                    mm_ora=mm_ora_t,
                    alive_ora=ora_alive_q,
                    k_sim=k_sim,
                )
                if cold_gate is not None and mv_ready_t is not None:
                    a_ora_g, a_ora_can_g, a_ora_plan_g, auth_ora_g = cold_gate.apply_gate_and_step(
                        obs_ora=obs_c,
                        mm_ora=mm_ora_t,
                        alive_ora=alive_ora_t,
                        k_sim=k_sim,
                        mv_causal_ready=mv_ready_t,
                        a_ora=ora_out.a_ora,
                        a_ora_can=ora_out.a_ora_can,
                        a_ora_plan=ora_out.a_ora_plan,
                        auth_ora=ora_out.auth_ora,
                        fp64=fp64,
                    )
                    ora_out = FastWCLOracleStepOut(
                        a_ora=a_ora_g,
                        a_ora_can=a_ora_can_g,
                        a_ora_plan=a_ora_plan_g,
                        auth_ora=auth_ora_g,
                        obs_clean=ora_out.obs_clean,
                        cap_unobs=ora_out.cap_unobs,
                        tr_step=ora_out.tr_step,
                    )
                clean_c_l.append(ora_out.obs_clean)
                ucap_c_l.append(ora_out.cap_unobs)
                tr_c_l.append(ora_out.tr_step)
                a_can_c = torch.cat((a_stu_can, a_omni_can, ora_out.a_ora_can), dim=0)
                auth_c_all = torch.cat((auth_s, auth_o, ora_out.auth_ora), dim=0)
                exec_c = torch.cat((a_stu, a_omni, ora_out.a_ora), dim=0) * alive_pre[:, None].float()
            else:
                ora_out = ora_runner.step(
                    state_ora=None, obs_ora=None, s_sign_ora=None, mm_ora=None, alive_ora=None, k_sim=k_sim
                )
                a_can_c = torch.cat((a_stu_can, a_omni_can), dim=0)
                auth_c_all = torch.cat((auth_s, auth_o), dim=0)
                exec_c = torch.cat((a_stu, a_omni), dim=0) * alive_pre[:, None].float()

            if is_box_v2:
                assert box_geom_t is not None
                b_lin, b_cub = self._box_v2_coeffs()
                ora_tick = box_v2_to_y(
                    _slew_to_box_with_geom(a_can_c, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                    linear=b_lin, cubic=b_cub,
                )
            else:
                ora_tick = sim_action_to_gauge(a_can_c, gauge_c)
            post_fb.write("oracle_a_can", t_i, ora_tick)
            post_fb.write("auth_mask", t_i, auth_c_all)
            post_fb.write("alive", t_i, alive_pre)

            if need_aux:
                a_plan_c = torch.zeros((B_comp, M, 5), device=dev, dtype=torch.float32)
                if comp.has_oracle:
                    a_plan_c[comp.ora_slice] = ora_out.a_ora_plan
                if is_box_v2:
                    assert box_geom_t is not None
                    b_lin, b_cub = self._box_v2_coeffs()
                    post_fb.write(
                        "a_fut", t_i,
                        box_v2_to_y(
                            _slew_to_box_with_geom(a_plan_c, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                            linear=b_lin, cubic=b_cub,
                        ),
                    )
                else:
                    post_fb.write("a_fut", t_i, sim_action_to_gauge(a_plan_c, gauge_c))
                priv = extract_privileged_snapshot(batch_c, state_c, prev_yt, k_sim, told_mask=told_c, s_sign=s_sign, device=dev)
                has_lin = priv["has_linear"].detach().clone() if has_lin is None else has_lin
                assert aux_oracle is not None
                aux_oracle.ensure_linearized(batch_c, state_c, k_sim)
                sr_t = aux_oracle.extract_step_response_targets(batch_c, s_sign, mm, k_sim)
                if wcl_aux:
                    tr_aux_t = (
                        aux_oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                        if aux_oracle._wired_trusted_pub is not None
                        else (mm > 0.5)
                    )
                    post_fb.write("aux_trusted_mask", t_i, tr_aux_t)
                keff_t, sprof_t, rhp_t = (sr_t[0].to(dev), sr_t[1].to(dev), sr_t[2].to(dev)) if sr_t is not None else (
                    priv["k_eff_raw"], torch.zeros((B_comp, C, M, 4), device=dev), torch.zeros((B_comp, C, M), device=dev)
                )
                if is_box_v2:
                    assert box_geom_t is not None
                    keff_t, sprof_t = _scale_sr_targets_with_geom(keff_t, sprof_t, box_geom_t)
                else:
                    keff_t, sprof_t = scale_sr_targets_for_gauge(keff_t, sprof_t, gauge_c)
                fr_t, stk_t = extract_fault_targets_m2(batch_c, state_c, k_sim, device=dev)
                for k_a, v_a in zip(
                    _AUX_BUF_KEYS,
                    (keff_t, priv["dd_norm"], sprof_t, rhp_t, fr_t, priv["err_true"], priv["p_cv"][..., 10], priv["p_cv"][..., 12], stk_t),
                ):
                    post_fb.write(k_a, t_i, v_a)

            prev_act_g = sim_action_to_gauge(exec_c, gauge_c)
            prev_act_g[comp.stu_slice] = a_stu_gauge * alive_pre[comp.stu_slice, None].float()
            if need_box_tr:
                assert box_geom_t is not None
                du_req_box_next = _slew_to_box_with_geom(exec_c, box_geom_t)
                if is_box_v2 and du_req_box_stu is not None:
                    du_req_box_next[comp.stu_slice] = du_req_box_stu
                    if du_req_box_omni is not None:
                        du_req_box_next[comp.omni_slice] = du_req_box_omni
                elif (not is_box_v2) and gauge_c is not None:
                    du_req_box_next = slew_action_to_box_v2(
                        prev_act_g, obs_t_stu, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
                    )
                obs_tr = obs_tr.with_prev_act(prev_act_g, prev_du_req_box=du_req_box_next)
            else:
                obs_tr = obs_tr.with_prev_act(prev_act_g)
            prev_yt = state_c.yt.clone()
            if teacher_ctl is not None:
                teacher_ctl._prev_act = exec_c[comp.omni_slice].detach().clone()
                prev_act_stu = exec_c[comp.stu_slice].detach().clone()

            state_c, out_t = hflash_step(
                batch_c, state_c, exec_c.to(sim_dev, batch_c.dtype), k_sim,
                guard_mode=cfg.guard_mode, calm=bool(quiet_ep), unpermute=True,
            )
            ct, evt = _step_cost(out_t, dev, extra_dead=~alive_pre)
            trip_comp = trip_comp | (~alive_pre) | evt
            post_fb.write("cost", t_i, ct)

        pin_cpu = (dev.type == "cuda") and torch.cuda.is_available()
        c_post = post_fb.get("cost", time_dim=1) if post_fb is not None else torch.zeros((B_comp, 0), device=dev, dtype=torch.float32)
        if post_fb is not None:
            ora_all_c = post_fb.get("oracle_a_can", time_dim=1).clone()
            auth_all_c = post_fb.get("auth_mask", time_dim=1)
            alive_all_c = post_fb.get("alive", time_dim=1)
            mm_ctrl_c = post_fb.get("mv_mask", time_dim=1)
        else:
            ora_all_c = torch.zeros((B_comp, 0, M), device=dev, dtype=torch.float32)
            auth_all_c = torch.zeros((B_comp, 0, M), device=dev, dtype=torch.bool)
            alive_all_c = torch.zeros((B_comp, 0), device=dev, dtype=torch.bool)
            mm_ctrl_c = torch.zeros((B_comp, 0, M), device=dev, dtype=torch.float32)
        alive_steps_comp = alive_all_c.long().sum(dim=1)
        eff_blind_mask = (
            cold_gate.effective_blind_mask(pre_res.blind_unexcited_u, comp.ora_elig_units)
            if cold_gate is not None
            else pre_res.blind_unexcited_u
        )
        b3_out = scatter_b3_outcomes(
            comp,
            costs_comp=c_post,
            trip_comp=trip_comp,
            quiet_mask=pre_res.quiet_mask_u,
            dagger_eligible=torch.ones(B_tri, device=dev, dtype=torch.bool),
            blind_mask=eff_blind_mask,
            ora_margin=float(cfg.phase1_best_of_3_ora_margin),
            quiet_weight=1.0,
            w_min=float(cfg.phase1_dual_w_min),
            w_max=float(cfg.phase1_dual_w_max),
            self_anchor=float(cfg.phase1_dual_self_anchor),
            dagger_mult=float(cfg.phase1_dual_dagger_mult),
            use_omni=(use_omni or step_use_fref),
            alive_steps_comp=alive_steps_comp,
            all_trip_survival_tiebreak=bool(cfg.b3_all_trip_survival_tiebreak),
            survival_margin_steps=int(cfg.b3_survival_margin_steps),
            survival_min_steps=int(cfg.b3_survival_min_steps),
            survival_weight_cap=float(cfg.b3_survival_weight_cap),
        )
        b3_sel = b3_out.selection
        keep_comp = b3_out.keep_comp_rows
        keep_units = b3_out.keep_units
        act_mask_c = auth_all_c & (mm_ctrl_c > 0.5) & alive_all_c[:, :, None]

        # Strict H2 + H3 + anti-leak supervision mask on compacted Branch 2 rows `[2*B : 2*B + K]`
        if comp.has_oracle and t_ctrl > 0:
            tr_c_all = torch.stack(tr_c_l, dim=1)
            clean_c_all = torch.stack(clean_c_l, dim=1)
            ucap_c_all = torch.stack(ucap_c_l, dim=1)
            assert crs.outer_pi_ora is not None
            port_ok_c = tr_c_all | (crs.outer_pi_ora[:, None, :] & (~tr_c_all))
            act_mask_c[comp.ora_slice] = (
                act_mask_c[comp.ora_slice]
                & clean_c_all[:, :, None]
                & port_ok_c
                & (~ucap_c_all)
            )

        unrescued_all_trip = (
            b3_sel.is_all_trip & (~b3_sel.is_survival_win)
            if b3_sel.is_survival_win is not None
            else b3_sel.is_all_trip
        )
        if bool(unrescued_all_trip.any().item()):
            act_mask_c[keep_comp[unrescued_all_trip]] = False
        mask_survival_crash_tail(
            act_mask_c,
            alive_all_c,
            keep_comp,
            b3_sel.is_survival_win,
            crash_tail_steps=int(cfg.b3_survival_crash_tail_steps),
        )
        if float(cfg.phase1_dual_self_anchor) <= 0.0 and bool(b3_sel.is_stu_win.any().item()):
            act_mask_c[keep_comp[b3_sel.is_stu_win]] = False

        # Public-teacher student-state DAgger relabeling (decoupled from Oracle win)
        t_relabel_s = 0.0
        k_dag = int(b3_sel.is_stu_dagger.sum().item())
        if use_omni and k_dag > 0 and t_net_seq is not None and t_ctrl > 0:
            t0_relabel = time.perf_counter()
            dag_u_idx = keep_units[b3_sel.is_stu_dagger]
            t_cv, t_mv, t_pair, t_cm, t_mm, t_ss, t_dual = (
                torch.stack(buf, dim=1).index_select(0, dag_u_idx) for buf in t_stu_buf
            )
            mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(t_cv.shape[1]), is_public_ref=False)
            mu_chunks_d: list[torch.Tensor] = []
            for b0 in range(0, k_dag, mb_t):
                b1 = min(k_dag, b0 + mb_t)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    mu_c, *_ = t_net_seq.forward_seq(
                        t_cv[b0:b1], t_mv[b0:b1], t_pair[b0:b1], t_cm[b0:b1], t_mm[b0:b1],
                        dual_mv=t_dual[b0:b1], pair_is_signed=t_pis, canonical_sign=t_ss[b0:b1], force_dual=False,
                    )
                mu_chunks_d.append(mu_c[:, pre:].float())
            a_dag_raw = (
                torch.tanh(torch.cat(mu_chunks_d, dim=0)) * t_mm[:, pre:] * t_ss[:, pre:]
            ).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            clip_flat = {
                k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * t_ctrl, M)
                for k in stu_clip_l[0]
            }
            auth_d_f, pub_d_f = compute_public_write_auth_and_clip(
                clip_flat, a_dag_raw.reshape(k_dag * t_ctrl, M), device=dev, unbatched=False, use_fp64=fp64
            )
            assert post_fb is not None
            ss_dag = post_fb.get("s_sign", time_dim=1)[comp.stu_slice].index_select(0, dag_u_idx)
            mm_dag = mm_ctrl_c[comp.stu_slice].index_select(0, dag_u_idx)
            ora_dag_can = (pub_d_f.reshape(k_dag, t_ctrl, M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
            if is_box_v2:
                b_lin, b_cub = self._box_v2_coeffs()
                ora_dag_g = _slew_to_box_v2_y_target(
                    ora_dag_can.reshape(k_dag * t_ctrl, M), clip_flat,
                    use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev,
                    linear=b_lin, cubic=b_cub,
                ).reshape(k_dag, t_ctrl, M)
            else:
                ora_dag_g = sim_action_to_gauge(ora_dag_can, gauge_orig.select_units(dag_u_idx)) if gauge_orig is not None else ora_dag_can
            am_dag = auth_d_f.reshape(k_dag, t_ctrl, M) & (mm_dag > 0.5) & alive_all_c.index_select(0, dag_u_idx)[:, :, None]
            ora_all_c[dag_u_idx] = ora_dag_g
            act_mask_c[dag_u_idx] = am_dag
            t_relabel_s = float(time.perf_counter() - t0_relabel)
        elif step_use_fref and k_dag > 0 and self.phase1_frozen_ref_net is not None and t_ctrl > 0:
            t0_relabel = time.perf_counter()
            assert post_fb is not None
            dag_u_idx = keep_units[b3_sel.is_stu_dagger]
            f_dag_l: list[torch.Tensor] = []
            for k_nm in _SEQ_KEYS:
                p_dag: list[torch.Tensor] = []
                if pre > 0:
                    p_dag.append(torch.stack(pre_res.seq_buf[k_nm], dim=1).index_select(0, dag_u_idx))
                p_dag.append(post_fb.get(k_nm, time_dim=1)[comp.stu_slice].index_select(0, dag_u_idx))
                f_dag_l.append(p_dag[0] if len(p_dag) == 1 else torch.cat(p_dag, dim=1))
            mm_dag = mm_ctrl_c[comp.stu_slice].index_select(0, dag_u_idx)
            ora_dag_g, am_dag = self._relabel_public_ref_dagger(
                f_dag=tuple(f_dag_l), stu_clip_l=stu_clip_l, dag_u_idx=dag_u_idx,
                mm_dag=mm_dag, alive_dag=alive_all_c.index_select(0, dag_u_idx),
                gauge_orig=gauge_orig, pre=pre, t_ctrl=t_ctrl, C=C, M=M,
                ep_compact_ms=ep_compact_ms, is_box_v2=is_box_v2, fp64=fp64,
            )
            ora_all_c[dag_u_idx] = ora_dag_g
            act_mask_c[dag_u_idx] = am_dag
            t_relabel_s = float(time.perf_counter() - t0_relabel)

        dir_known_c = torch.ones((B_comp, M), device=dev, dtype=torch.bool)
        if not (use_omni or step_use_fref):
            dir_known_c[comp.stu_slice] = art3_ora_bm
            dir_known_c[comp.omni_slice] = art3_ora_bm
        if comp.has_oracle:
            dir_known_c[comp.ora_slice] = art3_ora_bm.index_select(0, comp.ora_elig_units)

        has_lin_c = has_lin if has_lin is not None else torch.ones(B_comp, device=dev, dtype=torch.float32)

        # Direct gather from prehistory + PreallocatedRolloutFrameBuffer (zero full-3B torch.stack peak!)
        traj: dict[str, Any] = {}
        for k_nm in _SEQ_KEYS:
            parts: list[torch.Tensor] = []
            if pre > 0:
                parts.append(torch.stack(pre_res.seq_buf[k_nm], dim=1).index_select(0, keep_units))
            if post_fb is not None:
                parts.append(post_fb.get(k_nm, time_dim=1).index_select(0, keep_comp))
            seq_k = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            traj[k_nm] = _to_cpu_pinned(seq_k, pin_cpu)

        aux_targets: dict[str, torch.Tensor] = {}
        if need_aux and post_fb is not None:
            aux_keys = (*_AUX_BUF_KEYS, "a_fut")
            aux_targets = post_fb.gather_rows(
                keep_comp, time_dim=1, to_cpu=True, pin_cpu=pin_cpu, half_keys=aux_keys, keys=aux_keys
            )
        traj.update({
            "pre_steps": int(pre),
            "dir_known": _to_cpu_pinned(dir_known_c.index_select(0, keep_comp), pin_cpu),
            "outer_pi_bm": _to_cpu_pinned(outer_pi_c.index_select(0, keep_comp), pin_cpu),
            "oracle_a_can": _to_cpu_pinned(ora_all_c.index_select(0, keep_comp), pin_cpu),
            "action_mask": _to_cpu_pinned(act_mask_c.index_select(0, keep_comp), pin_cpu),
            "alive_ctrl": _to_cpu_pinned(alive_all_c.index_select(0, keep_comp), pin_cpu),
            "has_linear": _to_cpu_pinned(has_lin_c.index_select(0, keep_comp), pin_cpu),
            "aux_targets": aux_targets,
            "rma_targets": {},
            "unit_w": _to_cpu_pinned(b3_sel.unit_w.to(dtype=torch.float32), pin_cpu),
            "regret_score": float(b3_sel.unit_w.float().mean().item()) if b3_sel.unit_w.numel() > 0 else 0.0,
            "compact_ms": bool(ep_compact_ms),
        })
        if need_aux and wcl_aux and post_fb is not None and post_fb.has_field("aux_trusted_mask"):
            traj["aux_trusted_mask"] = post_fb.gather_rows(
                keep_comp, time_dim=1, to_cpu=True, pin_cpu=pin_cpu, keys=("aux_trusted_mask",)
            )["aux_trusted_mask"]
        if need_aux and t_ctrl > 0:
            is_ora_comp = comp.comp_to_branch == 2
            plan_mask_c = act_mask_c & is_ora_comp[:, None, None]
            if b3_sel.is_survival_win is not None and bool(b3_sel.is_survival_win.any().item()):
                plan_mask_c = plan_mask_c.clone()
                plan_mask_c[keep_comp[b3_sel.is_survival_win]] = False
            traj["plan_mask"] = _to_cpu_pinned(plan_mask_c.index_select(0, keep_comp), pin_cpu)
        if b3_sel.is_survival_win is not None and bool(b3_sel.is_survival_win.any().item()):
            traj["is_survival_win"] = _to_cpu_pinned(b3_sel.is_survival_win.to(dtype=torch.bool), pin_cpu)
        if n_segs_fp > 1:
            stu_mask_keep_fp = (b3_sel.keep_rows % 3) == 0
            stu_traj_rows_fp = stu_mask_keep_fp.nonzero(as_tuple=False).flatten()
            stu_snap_idx_fp = b3_sel.keep_rows[stu_mask_keep_fp] // 3
            attach_tbptt_init_states(
                traj,
                policy=self.policy,
                seg_len=seg_len_fp,
                n_segs=n_segs_fp,
                compact_ms=bool(ep_compact_ms),
                device=dev,
                ac_type=self.ac_type,
                use_bf16=self.use_bf16,
                stu_seg_snaps=stu_seg_snaps_fp,
                stu_traj_rows=stu_traj_rows_fp,
                stu_snap_indices=stu_snap_idx_fp,
                pin_cpu=pin_cpu,
            )

        pair_sim_ticks = 0
        if pair_snap is not None and pair_rng is not None:
            p_idx_dev = pair_snap.pair_idx
            batch_A_pair = batch_orig.select_units(p_idx_dev.to(sim_dev))
            prior_A_pair = prior_orig.index_select(0, p_idx_dev).detach().clone()
            gauge_A_pair = gauge_orig.select_units(p_idx_dev) if gauge_orig is not None else None
            gpm_pair = _select_prior_disclosure_mask(gen_prior_mask_orig, p_idx_dev)
            pair_mask_fn = (
                (lambda o, _pb, _pm: apply_generalized_prior_mask(o, eff_prior_mode, mask=gpm_pair))
                if gpm_pair is not None
                else _mask_obs_by_prior
            )
            n_pre_take = min(pre, pair_snap.k_fork)
            n_post_take = max(0, pair_snap.k_fork - pre)
            pair_main_cpu: dict[str, torch.Tensor] = {}
            for k_nm in _SEQ_KEYS:
                if pair_snap.k_fork <= 0:
                    pair_main_cpu[k_nm] = torch.empty((B_tri, 0))
                else:
                    p_parts: list[torch.Tensor] = []
                    if n_pre_take > 0:
                        p_parts.append(torch.stack(pre_res.seq_buf[k_nm][:n_pre_take], dim=1))
                    if n_post_take > 0 and post_fb is not None:
                        p_parts.append(post_fb.get(k_nm, time_dim=1)[comp.stu_slice, :n_post_take])
                    pair_main_cpu[k_nm] = (p_parts[0] if len(p_parts) == 1 else torch.cat(p_parts, dim=1)).detach().cpu()
            del batch_c, state_c, pol_st, ema_st, obs_tr, aux_oracle, teacher_ctl, post_fb
            del ora_all_c, auth_all_c, act_mask_c, mm_ctrl_c, alive_all_c, t_stu_buf, stu_clip_l
            pair_traj, pair_st = collect_paired_recovery_traj(
                policy=self.policy, m6_cfg=self.m6_cfg, batch_A=batch_A_pair, snap=pair_snap,
                main_traj_cpu=pair_main_cpu, prior_single=prior_A_pair, prior_mode=eff_prior_mode,
                gauge_single=gauge_A_pair, H_rec=pair_h_rec, oracle_horizon=int(cfg.oracle_horizon),
                guard_mode=cfg.guard_mode, calm=bool(quiet_ep), wcl_tanh_cap=wcl_tanh_cap,
                omni_wcl_whole_unit=bool(cfg.omni_wcl_whole_unit), id_ticks=int(cfg.paired_recovery_id_ticks),
                device=dev, ac_type=self.ac_type, use_bf16=self.use_bf16, rng=pair_rng,
                mask_obs_fn=pair_mask_fn,
            )
            if bool(pair_traj["pair_diff_mask"].any().item()):
                self.pair_ring.append(pair_traj)
                self._pair_fresh_this_step = True
            pair_sim_ticks = int(pair_st["sim_ticks"])

        ora_stats_d = ora_runner.stats.to_dict()
        self._last_b3_fast_stats = ora_stats_d
        casc_blk_fp = (
            int(pre_res.cascade_ora_blocked_u.sum().item())
            if pre_res.cascade_ora_blocked_u is not None
            else 0
        )
        return traj, {
            "domain": eff_domain, "family": eff_family, "prior_mode": eff_prior_mode,
            "op_cost": float(b3_sel.telemetry["b3_op_stu"]),
            "trip_rate": float(b3_sel.telemetry["b3_trip_stu"]),
            "tbh": float("nan"),
            "sim_ticks": int(B_tri * pre + B_comp * t_ctrl) + pair_sim_ticks,
            "t_env_s": float(t_env_s), "t_rollout_s": float(time.perf_counter() - t0_r),
            "t_relabel_s": float(t_relabel_s),
            "b3_branch1_fref": int(step_use_fref),
            "p1_t_ctrl": int(t_ctrl),
            "p1_segments": int(n_segs_fp),
            **b3_sel.telemetry,
            "b3_cascade_ora_blocked": casc_blk_fp,
            "b3_b_comp": int(B_comp),
            "b3_k_ora": int(K_ora),
            "b3_row_savings_frac": float(comp.rollout_row_savings_frac),
            **{f"b3_fast_{k}": v for k, v in ora_stats_d.items()},
        }

    @torch.no_grad()
    def _phase1_collect_best_of_3(
        self, step_idx: int, prefetcher: Optional[SearchBatchPrefetcher] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Outcome-verified Best-of-3 CRN Phase 1 collection: `argmin(Student, OmniPlan, Damped-WCL-Oracle)`."""
        cfg, dev = self.cfg, self.device
        seg_len = int(cfg.episode_steps)
        n_segs = self._phase1_long_horizon_segments_for_step(step_idx)
        t_ctrl = seg_len * n_segs
        fp64 = dev.type == "cpu"
        was_train = self.policy.training
        self.policy.eval()

        (
            batch, state, tkt,
            eff_domain, eff_family, eff_prior_mode, eff_pre_mode,
            pre, quiet_ep, gen_prior_mask, t_env_s,
        ) = self._load_phase1_episode(step_idx, t_ctrl, prefetcher, branch_div=3)
        t0_r = time.perf_counter()
        sim_dev, B_tri, C, M = batch.device, int(batch.n), int(batch.ncv), int(batch.nmv)
        use_hc = gen_prior_mask is not None
        obs_unpaired = (not use_hc) and (eff_prior_mode == "none")

        use_omni_cfg = cfg.phase1_teacher == "omniplan"
        step_use_fref = (
            (self.phase1_frozen_ref_net is not None)
            and (float(cfg.phase1_frozen_ref_prob) > 0.0)
            and (_u64_float(_mix_hash(int(cfg.seed), int(step_idx), "m6_b3_fref_v1")) < float(cfg.phase1_frozen_ref_prob))
        )
        use_omni = use_omni_cfg and (not step_use_fref)
        max_aux_c = max(float(cfg.aux_coef), float(cfg.aux_coef_final) if cfg.aux_coef_final is not None else 0.0)
        max_sel_c = max(float(cfg.sel_bce_coef), float(cfg.sel_bce_coef_final) if cfg.sel_bce_coef_final is not None else 0.0)
        need_aux = ((self.aux_heads is not None) and (max_aux_c > 0.0)) or (
            bool(self.m6_cfg.selective_graph) and (max_sel_c > 0.0)
        )
        obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=obs_unpaired)
        mm_orig = (obs0["mv_mask"].to(dev) > 0.5)
        prior_b = (
            _build_training_prior(obs0, prior_mode="full", seed=tkt.env_seed, device=dev)
            if use_hc
            else _build_training_prior(obs0, prior_mode=eff_prior_mode, seed=tkt.env_seed, device=dev)
        )

        def _mask_obs(obs_in: Mapping[str, Any], pb: torch.Tensor, gpm: Optional[PriorDisclosureMask]) -> Mapping[str, Any]:
            if gpm is not None:
                return apply_generalized_prior_mask(obs_in, eff_prior_mode, mask=gpm)
            return _mask_obs_by_prior(obs_in, pb, eff_prior_mode)

        obs0_m = _mask_obs(obs0, prior_b, gen_prior_mask)
        ep_has_dual = not _can_use_compact_ms_from_obs(obs0_m, enabled=True)
        ep_compact_ms = True if bool(self.m6_cfg.single_slot_mv) else (bool(cfg.compact_ms) and (not ep_has_dual))
        mv_sign_known_0 = obs0_m["gain_sign"].to(dev).abs() > 0.5
        art3_ora_bm = (
            mv_sign_known_0
            if use_hc
            else compute_art3_identifiable_mask(prior_b, teacher_kind="oracle_m2", prior_mode=eff_prior_mode, device=dev)
        )
        outer_pi_orig = compute_outer_pi_sp_mask(batch, device=dev)
        has_outer_pi = bool(outer_pi_orig.any().item())
        wcl_tanh_cap = float(cfg.omni_wcl_tanh_cap)
        ora_damping = float(cfg.phase1_best_of_3_damping)
        told_u = (~(mm_orig & (~mv_sign_known_0))).all(dim=-1)

        gen = torch.Generator(device="cpu").manual_seed(((int(cfg.seed) * 1000003) ^ (int(step_idx) * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
        gauge_orig = sample_gauge_aug(
            B_tri, C, M, prob=(float(cfg.gauge_aug_prob) if cfg.gauge_invariance_aug else 0.0),
            seed=((int(cfg.seed) * 1000003) ^ (int(step_idx) * 31337) ^ 0x47415547), device=dev,
        )

        if bool(cfg.b3_fastpath):
            traj, tel = self._phase1_collect_best_of_3_fastpath(
                step_idx=step_idx, t_ctrl=t_ctrl, batch=batch, state=state, tkt=tkt,
                eff_domain=eff_domain, eff_family=eff_family, eff_prior_mode=eff_prior_mode, eff_pre_mode=eff_pre_mode,
                pre=pre, quiet_ep=quiet_ep, gen_prior_mask=gen_prior_mask, t_env_s=t_env_s, t0_r=t0_r,
                obs0=obs0, mm_orig=mm_orig, prior_b=prior_b, obs0_m=obs0_m,
                ep_has_dual=ep_has_dual, ep_compact_ms=ep_compact_ms, mv_sign_known_0=mv_sign_known_0,
                art3_ora_bm=art3_ora_bm, outer_pi_orig=outer_pi_orig, has_outer_pi=has_outer_pi,
                wcl_tanh_cap=wcl_tanh_cap, ora_damping=ora_damping, told_u=told_u,
                gen=gen, gauge_orig=gauge_orig,
            )
            if was_train:
                self.policy.train()
            return traj, tel

        batch_orig, prior_orig, gen_prior_mask_orig = batch, prior_b, gen_prior_mask

        use_step_fastpath = bool(cfg.cuda_graph_rollout) or bool(cfg.shape_bucketing)
        stu_stepper_leg: Optional[_RolloutPolicyStepper] = None
        ema_stepper_leg: Optional[_RolloutPolicyStepper] = None
        if use_step_fastpath:
            stu_stepper_leg = self._get_policy_rollout_stepper()
            stu_stepper_leg.reset_episode()
            pol_step_obj: Any = stu_stepper_leg.as_policy_proxy()
            if step_use_fref:
                fref_stepper_leg = self._get_fref_rollout_stepper()
                if fref_stepper_leg is not None:
                    fref_stepper_leg.reset_episode()
                    ema_step_obj: Any = fref_stepper_leg.as_policy_proxy()
                else:
                    ema_step_obj = self.phase1_frozen_ref_net
            elif not use_omni:
                ema_stepper_leg = self._get_ema_rollout_stepper()
                ema_stepper_leg.reset_episode()
                ema_step_obj = ema_stepper_leg.as_policy_proxy()
            else:
                ema_step_obj = self.ema_policy
        else:
            pol_step_obj = self.policy
            ema_step_obj = self.phase1_frozen_ref_net if step_use_fref else self.ema_policy

        teacher_ctl: Optional[AIOM2Controller] = None
        t_net_seq_leg: Any = self.phase1_teacher_net
        t_use_nom, t_pis, prev_act_stu = False, False, None
        t_stu_buf: list[list[torch.Tensor]] = [[] for _ in range(7)]
        stu_clip_l: list[dict[str, Any]] = []
        if use_omni:
            assert self.phase1_teacher_net is not None
            t_use_nom = getattr(self.phase1_teacher_net, "slew_coord_version", "capped_v1") == "nominal_v2"
            if use_step_fastpath:
                teacher_ctl, t_net_seq_leg = self._build_b3_teacher_adapters(
                    b_tri=B_tri,
                    ep_has_dual=ep_has_dual,
                    use_zero_sync=bool(cfg.cuda_graph_rollout),
                    shape_bucketing=bool(cfg.shape_bucketing),
                )
            else:
                big_gpu = dev.type == "cuda" and torch.cuda.is_available() and int(torch.cuda.get_device_properties(dev).total_memory) >= 40_000_000_000
                teacher_ctl = AIOM2Controller(
                    self.phase1_teacher_net, device=dev, amp=self.use_bf16,
                    max_batch=(max(1, B_tri) if big_gpu else None), sync_every=0, strict_finite=False,
                )
                teacher_ctl.reset()
                teacher_ctl._units = "normalized"

        damped_ora = AdaptiveCausalOracleM2(
            horizon=int(cfg.oracle_horizon),
            replan_every=max(1, int(cfg.oracle_replan_every)),
            move_suppression=1.25,
            nonlinear_move_suppression=2.40,
            damped_move_suppression=3.50,
            mech_move_suppression=1.25,
            unstable_move_suppression=0.25,
            fast_linear_kernels=True,
            wired_closed_loop=True,
        )
        damped_ora.reset(batch_orig)

        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space
        is_box_v2 = act_s == "box_v2"
        need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
        obs_tr: Optional[M6ObsTracker] = None
        pol_st: Optional[M6State] = None
        ema_st: Optional[M6State] = None
        prev_yt = state.yt.clone()
        seq_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
        pi_int = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
        cum_du_bm = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)

        def _rec_stu_b3(obs_m_sub: Mapping[str, Any], obs_clip_sub: Optional[Mapping[str, Any]] = None) -> None:
            nonlocal t_pis
            enc = encode_public_obs_m2_dual(
                obs_m_sub, prev_act_stu, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom,
            )
            for i_t in range(7):
                t_stu_buf[i_t].append(enc[i_t])
            t_pis = bool(enc[7])
            if obs_clip_sub is not None:
                stu_clip_l.append({ck: obs_clip_sub[ck] for ck in _CLIP_OBS_KEYS if obs_clip_sub.get(ck) is not None})

        # Shared causal prehistory (identical across all 3 CRN branches)
        warm_gen_b3: Optional[WarmHistoryGenerator] = None
        if pre > 0 and eff_pre_mode == "warm_natural":
            w_seed_b3 = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
            warm_gen_b3 = WarmHistoryGenerator(
                B_tri, M, steps=pre, seed=w_seed_b3, quiet_mask=bool(quiet_ep), device=dev
            )
        for k_p in range(pre):
            obs_p = hflash_observe(batch, state, k_p, units="normalized", unpaired=obs_unpaired)
            obs_p_m = _mask_obs(obs_p, prior_b, gen_prior_mask)
            feats = extract_m6_step_features(
                apply_gauge_to_obs(obs_p_m, gauge_orig), obs_tr, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            obs_tr = feats[7]
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                seq_buf[k_nm].append(ft)
            if teacher_ctl is not None:
                teacher_ctl.act(obs_p_m)
                _rec_stu_b3(obs_p_m)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                pol_st = pol_step_obj.step(*feats[:7], pol_st, inplace_state=True, compact_ms=ep_compact_ms)["state"]
                if not use_omni:
                    ema_st = ema_step_obj.step(*feats[:7], ema_st, inplace_state=True, compact_ms=ep_compact_ms)["state"]
            if eff_pre_mode == "quiet_calm":
                a_inc = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
            elif warm_gen_b3 is not None:
                a_inc = warm_gen_b3.act(obs_p_m, k_p)
            else:
                a_inc, pi_int = _incumbent_prehistory_action(obs_p, mode=eff_pre_mode, k=k_p, b=B_tri, m=M, gen=gen, pi_int=pi_int, device=dev)
            _, clip_p = compute_public_write_auth_and_clip(obs_p, a_inc, device=dev, unbatched=False, use_fp64=fp64)
            exec_p = clip_p * (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            cum_du_bm = cum_du_bm + exec_p.abs()
            if need_box_tr:
                du_req_box_p = slew_action_to_box_v2(exec_p, obs_p, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge_orig), prev_du_req_box=du_req_box_p)
            else:
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge_orig))
            prev_yt = state.yt.clone()
            if teacher_ctl is not None:
                teacher_ctl._prev_act = exec_p.detach().clone()
                prev_act_stu = exec_p.detach().clone()
            state, _ = hflash_step(batch, state, exec_p.to(sim_dev, batch.dtype), k_p, guard_mode=cfg.guard_mode, calm=bool(quiet_ep), unpermute=True)

        # Hard Art. 3 + quiet + optional cascade visibility anti-leak eligibility gate computed strictly at handoff
        mv_need_id_leg = _compute_b3_mv_need_id_mask(
            mm_orig=mm_orig,
            mv_sign_known_0=mv_sign_known_0,
            cum_du_bm=cum_du_bm,
            pre_steps=pre,
            ncv=C,
            gen_prior_mask=gen_prior_mask_orig,
        )
        obs_h_casc_leg: Optional[Mapping[str, Any]] = None
        if bool(cfg.b3_strict_cascade_visibility) and has_outer_pi:
            obs_h_casc_leg = obs0 if pre == 0 else hflash_observe(batch, state, pre, units="normalized", unpaired=obs_unpaired)
        ora_eligible_u, quiet_mask_u, blind_unexcited_u = compute_b3_handoff_eligibility(
            mm_orig=mm_orig,
            mv_sign_known_0=mv_sign_known_0,
            cum_du_bm=cum_du_bm,
            pre_steps=pre,
            quiet=bool(quiet_ep),
            ncv=C,
            gen_prior_mask=gen_prior_mask_orig,
            allow_cold_dual_oracle=bool(cfg.b3_allow_cold_dual_oracle),
            strict_cascade_visibility=bool(cfg.b3_strict_cascade_visibility),
            outer_pi_orig=outer_pi_orig,
            mv_wp_dir_known_0=(obs0_m.get("mv_wp_dir_known") if obs_h_casc_leg is not None else None),
            mv_write_auth_h=(obs_h_casc_leg.get("mv_write_auth") if obs_h_casc_leg is not None else None),
            mv_confirmed_h=(obs_h_casc_leg.get("mv_confirmed") if obs_h_casc_leg is not None else None),
            mv_lim_conflict_h=(obs_h_casc_leg.get("mv_lim_conflict") if obs_h_casc_leg is not None else None),
        )
        casc_blk_leg = (
            int(
                (
                    compute_b3_cascade_visibility_block_mask(
                        mm_orig=mm_orig,
                        outer_pi_orig=outer_pi_orig,
                        mv_sign_known_0=mv_sign_known_0,
                        mv_wp_dir_known_0=obs0_m.get("mv_wp_dir_known"),
                        mv_write_auth_h=obs_h_casc_leg.get("mv_write_auth"),
                        mv_confirmed_h=obs_h_casc_leg.get("mv_confirmed"),
                        mv_lim_conflict_h=obs_h_casc_leg.get("mv_lim_conflict"),
                    )
                    & (~quiet_mask_u)
                ).sum().item()
            )
            if obs_h_casc_leg is not None
            else 0
        )
        any_ora_elig = bool(ora_eligible_u.any().item())
        cold_gate_leg: Optional[ColdDualCausalProbeGate] = None
        if bool(cfg.b3_allow_cold_dual_oracle) and any_ora_elig and bool((mv_need_id_leg & ora_eligible_u[:, None]).any().item()):
            cold_gate_leg = ColdDualCausalProbeGate(
                need_id_km=mv_need_id_leg & ora_eligible_u[:, None],
                cum_du_km=cum_du_bm,
                pre_steps=int(pre),
            )

        # Exact 3-branch CRN fork: 3*u+0 = Student, 3*u+1 = OmniPlan (or EMA), 3*u+2 = Damped-WCL-Oracle
        rep_idx = torch.arange(B_tri, device=sim_dev, dtype=torch.long).repeat_interleave(3)
        batch, state = batch.select_units(rep_idx), state.select_units(rep_idx)
        B3 = 3 * B_tri
        obs_tr = _expand_obs_tracker(obs_tr, 3)
        prior_3 = prior_b.repeat_interleave(3, dim=0)
        gen_prior_mask_3 = _repeat_prior_disclosure_mask(gen_prior_mask, 3)
        gauge_3 = gauge_orig.repeat_interleave(3) if gauge_orig is not None else None
        outer_pi_3 = outer_pi_orig.repeat_interleave(3, dim=0)
        told_3 = told_u.repeat_interleave(3, dim=0)
        prev_yt = prev_yt.repeat_interleave(3, dim=0)
        stu_idx = torch.arange(0, B3, 3, device=dev, dtype=torch.long)
        omni_idx = torch.arange(1, B3, 3, device=dev, dtype=torch.long)
        ora_idx = torch.arange(2, B3, 3, device=dev, dtype=torch.long)
        stu_idx_sim, ora_idx_sim = stu_idx.to(sim_dev), ora_idx.to(sim_dev)

        aux_oracle: Optional[AdaptiveCausalOracleM2] = None
        wcl_aux = bool(cfg.wired_closed_loop_aux)
        if need_aux:
            aux_oracle = AdaptiveCausalOracleM2(
                horizon=128, replan_every=999999, fast_linear_kernels=True, wired_closed_loop=wcl_aux,
            )
            aux_oracle.reset(batch)

        tri_trip_s = (state.fail | state.tripped).to(device=dev, dtype=torch.bool)[0::3]
        tri_trip_o = tri_trip_s.clone()
        tri_trip_c = tri_trip_s.clone()

        ora_l, fut_l, auth_l, alive_l, cost_l = [], [], [], [], []
        clean_c_l: list[torch.Tensor] = []
        ucap_c_l: list[torch.Tensor] = []
        tr_c_l: list[torch.Tensor] = []
        aux_tr_l: list[torch.Tensor] = []
        aux_buf: dict[str, list[torch.Tensor]] = {k: [] for k in ("keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck")}
        has_lin: Optional[torch.Tensor] = None
        self._pair_fresh_this_step = False
        pair_max_u = min(
            int(cfg.paired_recovery_max_units),
            2 if (C >= 40 or str(eff_domain) in ("hflash_mech", "hflash_mother")) else (4 if C >= 20 else int(cfg.paired_recovery_max_units)),
        )
        do_pair, pair_h_rec, pair_t_fork, pair_rng = choose_paired_fork_plan(
            cfg.paired_recovery_prob, t_ctrl, pre, cfg.paired_recovery_horizon,
            need_blind_wait=(eff_prior_mode != "full" or has_outer_pi), seed=cfg.seed, step_idx=step_idx,
            quiet=bool(quiet_ep), prior_mode=str(eff_prior_mode),
        )
        pair_snap: Optional[PairedForkSnapshot] = None
        stu_seg_snaps_leg: list[Union[M6State, M7DeepState]] = []

        for t_i in range(t_ctrl):
            k_sim = pre + t_i
            if n_segs > 1 and t_i > 0 and (t_i % seg_len == 0):
                st_snap_leg = stu_stepper_leg.export_unpadded_state() if stu_stepper_leg is not None else pol_st
                if st_snap_leg is not None:
                    stu_seg_snaps_leg.append(
                        clone_policy_state_to_device(canonicalize_policy_state_rings(st_snap_leg), "cpu")
                    )
            if do_pair and t_i == pair_t_fork and pair_rng is not None:
                pol_st_leg_pair = stu_stepper_leg.export_unpadded_state() if stu_stepper_leg is not None else pol_st
                pair_snap = capture_paired_fork_snapshot(
                    t_i, k_sim, state.select_units(stu_idx_sim), pol_st_leg_pair,
                    select_obs_tracker(obs_tr, stu_idx), prev_yt.index_select(0, stu_idx.to(prev_yt.device)),
                    stu_idx=torch.arange(B_tri, device=dev, dtype=torch.long), need_stu=True,
                    max_units=pair_max_u, rng=pair_rng, device=dev, sim_device=sim_dev,
                    prefer_mask=outer_pi_orig.any(dim=-1) if has_outer_pi else None,
                )
            obs_t = hflash_observe(batch, state, k_sim, units="normalized", unpaired=obs_unpaired)
            obs_t_m = _mask_obs(obs_t, prior_3, gen_prior_mask_3)
            obs_t_stu = apply_gauge_to_obs(obs_t_m, gauge_3)
            box_geom_t = (
                _resolve_tick_box_geom(obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                if need_box_tr else None
            )
            feats = extract_m6_step_features(
                obs_t_stu, obs_tr, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            cv_f, mv_f, pair_pr, cm, mm, s_sign, dual_mv, obs_tr = feats
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                seq_buf[k_nm].append(ft)
            alive_pre = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)

            # Branch 0: Student
            stu_f = tuple(t.index_select(0, stu_idx) for t in feats[:7])
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                out_s = pol_step_obj.step(*stu_f, pol_st, inplace_state=True, compact_ms=ep_compact_ms)
            pol_st = out_s["state"]
            obs_s_raw = _slice_obs_rows(obs_t, stu_idx, B3)
            obs_s_stu = _slice_obs_rows(obs_t_stu, stu_idx, B3)
            box_geom_s = _resolve_tick_box_geom(obs_s_raw, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev) if need_box_tr else None
            du_req_box_stu: Optional[torch.Tensor] = None
            if is_box_v2:
                assert box_geom_s is not None
                db_s = out_s["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_s_sim = _box_to_slew_with_geom(db_s, box_geom_s)
                auth_s, a_stu = compute_public_write_auth_and_clip(obs_s_raw, a_s_sim, device=dev, unbatched=False, use_fp64=fp64)
                du_req_box_stu = _clip_delta_box_with_geom(db_s, auth_s & alive_pre[0::3, None], box_geom_s)
                a_stu_gauge = sim_action_to_gauge(a_stu, gauge_orig)
            else:
                a_s_raw = out_s["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                auth_s_g, a_stu_g = compute_public_write_auth_and_clip(
                    (obs_s_stu if gauge_orig is not None else obs_s_raw), a_s_raw, device=dev, unbatched=False, use_fp64=fp64
                )
                a_stu_gauge = a_stu_g
                if gauge_orig is not None:
                    auth_s, a_stu = compute_public_write_auth_and_clip(
                        obs_s_raw, gauge_action_to_sim(a_stu_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64
                    )
                else:
                    auth_s, a_stu = auth_s_g, a_stu_g
            a_stu_can = (a_stu * s_sign[0::3] * mm[0::3]).clamp(-1.0, 1.0)

            # Branch 1: OmniPlan (or EMA Student public baseline when phase1_teacher=='oracle')
            obs_o_raw = _slice_obs_rows(obs_t, omni_idx, B3)
            obs_o_m = _slice_obs_rows(obs_t_m, omni_idx, B3)
            du_req_box_omni: Optional[torch.Tensor] = None
            if use_omni:
                assert teacher_ctl is not None
                a_omni_raw = teacher_ctl.act(obs_o_m).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, a_omni_raw, device=dev, unbatched=False, use_fp64=fp64)
                _rec_stu_b3(_slice_obs_rows(obs_t_m, stu_idx, B3), obs_s_raw)
            else:
                omni_f = tuple(t.index_select(0, omni_idx) for t in feats[:7])
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out_e = ema_step_obj.step(*omni_f, ema_st, inplace_state=True, compact_ms=ep_compact_ms)
                ema_st = out_e["state"]
                if is_box_v2:
                    box_geom_o = _resolve_tick_box_geom(obs_o_raw, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                    db_e = out_e["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                    auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, _box_to_slew_with_geom(db_e, box_geom_o), device=dev, unbatched=False, use_fp64=fp64)
                    du_req_box_omni = _clip_delta_box_with_geom(db_e, auth_o & alive_pre[1::3, None], box_geom_o)
                else:
                    a_e_raw = out_e["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    obs_o_stu = _slice_obs_rows(obs_t_stu, omni_idx, B3)
                    auth_o_g, a_e_g = compute_public_write_auth_and_clip(
                        (obs_o_stu if gauge_orig is not None else obs_o_raw), a_e_raw, device=dev, unbatched=False, use_fp64=fp64
                    )
                    if gauge_orig is not None:
                        auth_o, a_omni = compute_public_write_auth_and_clip(
                            obs_o_raw, gauge_action_to_sim(a_e_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64
                        )
                    else:
                        auth_o, a_omni = auth_o_g, a_e_g
                if step_use_fref:
                    stu_clip_l.append({ck: obs_s_raw[ck] for ck in _CLIP_OBS_KEYS if obs_s_raw.get(ck) is not None})
            a_omni_can = (a_omni * s_sign[1::3] * mm[1::3]).clamp(-1.0, 1.0)

            # Branch 2: Damped-WCL-Oracle (STRICTLY skipped on quiet & unexcited blind units!)
            if any_ora_elig:
                st_c = state.select_units(ora_idx_sim)
                obs_c = _slice_obs_rows(obs_t, ora_idx, B3)
                ss_c, mm_c = s_sign[2::3], mm[2::3]
                obs_clean_c = compute_obs_clean_mask(batch_orig, st_c, obs_c, k_sim, teacher_kind="oracle_m2", device=dev)
                if batch_orig.cap is not None:
                    cu_p = (batch_orig.cap.active_at(k_sim) & (~damped_ora._observable_cap_mask(batch_orig, st_c, k_sim))).to(torch.float32)
                    cap_unobs_c = ((permute_action(cu_p, batch_orig.mv_perm) > 0.5) if batch_orig.mv_perm is not None else (cu_p > 0.5)).to(dev)
                else:
                    cap_unobs_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
                mv_conf_raw = obs_c.get("mv_confirmed")
                mv_conf_c = (
                    (mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor)
                    else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)
                ) if mv_conf_raw is not None else torch.ones((B_tri, M), device=dev, dtype=torch.bool)
                if cold_gate_leg is not None:
                    mv_ready_leg, ora_um_leg = cold_gate_leg.pre_oracle_masks(
                        k_sim=k_sim, mm_ora=mm_c, alive_ora=ora_eligible_u & alive_pre[2::3]
                    )
                else:
                    mv_ready_leg, ora_um_leg = None, ora_eligible_u
                a_oc_r, a_op_r = damped_ora.query(
                    batch_orig, st_c, k_sim, ss_c, mm_c * mv_conf_c.float(), unit_mask=ora_um_leg,
                )
                tr_step_c = (
                    damped_ora._wired_trusted_pub.to(dev, dtype=torch.bool)
                    if damped_ora._wired_trusted_pub is not None
                    else torch.ones((B_tri, M), device=dev, dtype=torch.bool)
                )
                a_pub_c = (a_oc_r.to(dev) * ss_c).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step_c, 0.0)
                a_pub_c = (a_pub_c * ora_damping).masked_fill(~ora_eligible_u[:, None], 0.0)
                auth_c, a_ora = compute_public_write_auth_and_clip(obs_c, a_pub_c, device=dev, unbatched=False, use_fp64=fp64)
                a_ora = a_ora.masked_fill((~tr_step_c) | (~ora_eligible_u[:, None]), 0.0)
                if wcl_tanh_cap > 0.0 and has_outer_pi:
                    opi_act = outer_pi_orig & tr_step_c & ora_eligible_u[:, None]
                    a_ora = torch.where(opi_act, wcl_tanh_cap * torch.tanh(a_ora / wcl_tanh_cap), a_ora)
                auth_c = auth_c & ora_eligible_u[:, None]
                a_ora_can = (a_ora * ss_c * mm_c).clamp(-1.0, 1.0)
                a_ora_plan = (a_op_r.to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0) * ora_damping).masked_fill(~ora_eligible_u[:, None, None], 0.0)
                if cold_gate_leg is not None and mv_ready_leg is not None:
                    a_ora, a_ora_can, a_ora_plan, auth_c = cold_gate_leg.apply_gate_and_step(
                        obs_ora=obs_c,
                        mm_ora=mm_c,
                        alive_ora=ora_eligible_u & alive_pre[2::3],
                        k_sim=k_sim,
                        mv_causal_ready=mv_ready_leg,
                        a_ora=a_ora,
                        a_ora_can=a_ora_can,
                        a_ora_plan=a_ora_plan,
                        auth_ora=auth_c,
                        fp64=fp64,
                    )
            else:
                obs_clean_c = torch.zeros(B_tri, device=dev, dtype=torch.bool)
                cap_unobs_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
                tr_step_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
                auth_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
                a_ora = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
                a_ora_can = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
                a_ora_plan = torch.zeros((B_tri, M, 5), device=dev, dtype=torch.float32)

            clean_c_l.append(obs_clean_c)
            ucap_c_l.append(cap_unobs_c)
            tr_c_l.append(tr_step_c)

            a_can_3 = torch.zeros((B3, M), device=dev, dtype=torch.float32)
            a_can_3[0::3] = a_stu_can
            a_can_3[1::3] = a_omni_can
            a_can_3[2::3] = a_ora_can
            auth_3 = torch.zeros((B3, M), device=dev, dtype=torch.bool)
            auth_3[0::3] = auth_s
            auth_3[1::3] = auth_o
            auth_3[2::3] = auth_c

            if is_box_v2:
                assert box_geom_t is not None
                b_lin, b_cub = self._box_v2_coeffs()
                ora_l.append(
                    box_v2_to_y(
                        _slew_to_box_with_geom(a_can_3, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                        linear=b_lin, cubic=b_cub,
                    )
                )
            else:
                ora_l.append(sim_action_to_gauge(a_can_3, gauge_3))
            auth_l.append(auth_3)
            alive_l.append(alive_pre)

            if need_aux:
                a_plan_3 = torch.zeros((B3, M, 5), device=dev, dtype=torch.float32)
                a_plan_3[2::3] = a_ora_plan
                if is_box_v2:
                    assert box_geom_t is not None
                    b_lin, b_cub = self._box_v2_coeffs()
                    fut_l.append(
                        box_v2_to_y(
                            _slew_to_box_with_geom(a_plan_3, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                            linear=b_lin, cubic=b_cub,
                        )
                    )
                else:
                    fut_l.append(sim_action_to_gauge(a_plan_3, gauge_3))
                priv = extract_privileged_snapshot(batch, state, prev_yt, k_sim, told_mask=told_3, s_sign=s_sign, device=dev)
                has_lin = priv["has_linear"].detach().clone() if has_lin is None else has_lin
                assert aux_oracle is not None
                aux_oracle.ensure_linearized(batch, state, k_sim)
                sr_t = aux_oracle.extract_step_response_targets(batch, s_sign, mm, k_sim)
                if wcl_aux:
                    tr_aux_t = (
                        aux_oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                        if aux_oracle._wired_trusted_pub is not None
                        else (mm > 0.5)
                    )
                    aux_tr_l.append(tr_aux_t)
                keff_t, sprof_t, rhp_t = (sr_t[0].to(dev), sr_t[1].to(dev), sr_t[2].to(dev)) if sr_t is not None else (
                    priv["k_eff_raw"], torch.zeros((B3, C, M, 4), device=dev), torch.zeros((B3, C, M), device=dev)
                )
                if is_box_v2:
                    assert box_geom_t is not None
                    keff_t, sprof_t = _scale_sr_targets_with_geom(keff_t, sprof_t, box_geom_t)
                else:
                    keff_t, sprof_t = scale_sr_targets_for_gauge(keff_t, sprof_t, gauge_3)
                fr_t, stk_t = extract_fault_targets_m2(batch, state, k_sim, device=dev)
                for k_a, v_a in zip(aux_buf, (keff_t, priv["dd_norm"], sprof_t, rhp_t, fr_t, priv["err_true"], priv["p_cv"][..., 10], priv["p_cv"][..., 12], stk_t)):
                    aux_buf[k_a].append(v_a)

            exec_t = torch.zeros((B3, M), device=dev, dtype=torch.float32)
            exec_t[0::3] = a_stu
            exec_t[1::3] = a_omni
            exec_t[2::3] = a_ora
            exec_t = exec_t * alive_pre[:, None].float()

            prev_act_g = sim_action_to_gauge(exec_t, gauge_3)
            prev_act_g[0::3] = a_stu_gauge * alive_pre[0::3, None].float()
            if need_box_tr:
                assert box_geom_t is not None
                du_req_box_next = _slew_to_box_with_geom(exec_t, box_geom_t)
                if is_box_v2 and du_req_box_stu is not None:
                    du_req_box_next[0::3] = du_req_box_stu
                    if du_req_box_omni is not None:
                        du_req_box_next[1::3] = du_req_box_omni
                elif (not is_box_v2) and gauge_3 is not None:
                    du_req_box_next = slew_action_to_box_v2(prev_act_g, obs_t_stu, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                obs_tr = obs_tr.with_prev_act(prev_act_g, prev_du_req_box=du_req_box_next)
            else:
                obs_tr = obs_tr.with_prev_act(prev_act_g)
            prev_yt = state.yt.clone()
            if teacher_ctl is not None:
                teacher_ctl._prev_act = exec_t[1::3].detach().clone()
                prev_act_stu = exec_t[0::3].detach().clone()

            state, out_t = hflash_step(batch, state, exec_t.to(sim_dev, batch.dtype), k_sim, guard_mode=cfg.guard_mode, calm=bool(quiet_ep), unpermute=True)
            ct, evt = _step_cost(out_t, dev, extra_dead=~alive_pre)
            tri_trip_s = tri_trip_s | (~alive_pre[0::3]) | evt[0::3]
            tri_trip_o = tri_trip_o | (~alive_pre[1::3]) | evt[1::3]
            tri_trip_c = tri_trip_c | (~alive_pre[2::3]) | evt[2::3]
            cost_l.append(ct)

        pin_cpu = (dev.type == "cuda") and torch.cuda.is_available()
        if t_ctrl > 0:
            c_post = torch.stack(cost_l, dim=1)
            costs_stu, costs_omni, costs_ora = c_post[0::3], c_post[1::3], c_post[2::3]
        else:
            costs_stu = torch.zeros((B_tri, 0), device=dev, dtype=torch.float32)
            costs_omni = torch.zeros((B_tri, 0), device=dev, dtype=torch.float32)
            costs_ora = torch.zeros((B_tri, 0), device=dev, dtype=torch.float32)
        safe_stu = ~tri_trip_s
        safe_omni = ~tri_trip_o
        safe_ora = (~tri_trip_c) & ora_eligible_u
        dagger_eligible_b3 = torch.ones(B_tri, device=dev, dtype=torch.bool)
        eff_blind_leg = (
            cold_gate_leg.effective_blind_mask(blind_unexcited_u, None)
            if cold_gate_leg is not None
            else blind_unexcited_u
        )
        alive_c = stack_tri_frames(alive_l, B_tri)
        alive_steps_tri = alive_c.long().sum(dim=1)
        b3_sel = compute_best_of_3_outcomes_and_weights(
            costs_stu, safe_stu,
            costs_omni, safe_omni,
            costs_ora, safe_ora,
            quiet_mask=quiet_mask_u,
            ora_eligible=ora_eligible_u,
            dagger_eligible=dagger_eligible_b3,
            ora_margin=float(cfg.phase1_best_of_3_ora_margin),
            quiet_weight=1.0,
            w_min=float(cfg.phase1_dual_w_min),
            w_max=float(cfg.phase1_dual_w_max),
            self_anchor=float(cfg.phase1_dual_self_anchor),
            dagger_mult=float(cfg.phase1_dual_dagger_mult),
            use_omni=(use_omni or step_use_fref),
            blind_mask=eff_blind_leg,
            alive_steps_stu=alive_steps_tri[0::3],
            alive_steps_omni=alive_steps_tri[1::3],
            alive_steps_ora=alive_steps_tri[2::3],
            all_trip_survival_tiebreak=bool(cfg.b3_all_trip_survival_tiebreak),
            survival_margin_steps=int(cfg.b3_survival_margin_steps),
            survival_min_steps=int(cfg.b3_survival_min_steps),
            survival_weight_cap=float(cfg.b3_survival_weight_cap),
        )

        ora_all = stack_tri_frames(ora_l, B_tri)
        auth_all = stack_tri_frames(auth_l, B_tri)
        mm_ctrl = stack_tri_frames(seq_buf["mv_mask"][pre:], B_tri)
        act_mask = auth_all & (mm_ctrl > 0.5) & alive_c[:, :, None]

        # Strict H2 + H3 + anti-leak supervision mask on Branch 2 (Damped-WCL-Oracle)
        tr_c_all = torch.stack(tr_c_l, dim=1)
        clean_c_all = torch.stack(clean_c_l, dim=1)
        ucap_c_all = torch.stack(ucap_c_l, dim=1)
        port_ok_c = tr_c_all | (outer_pi_orig[:, None, :] & (~tr_c_all))
        act_mask[2::3] = (
            act_mask[2::3]
            & clean_c_all[:, :, None]
            & port_ok_c
            & (~ucap_c_all)
            & ora_eligible_u[:, None, None]
        )

        unrescued_all_trip_leg = (
            b3_sel.is_all_trip & (~b3_sel.is_survival_win)
            if b3_sel.is_survival_win is not None
            else b3_sel.is_all_trip
        )
        if bool(unrescued_all_trip_leg.any().item()):
            act_mask[b3_sel.keep_rows[unrescued_all_trip_leg]] = False
        mask_survival_crash_tail(
            act_mask,
            alive_c,
            b3_sel.keep_rows,
            b3_sel.is_survival_win,
            crash_tail_steps=int(cfg.b3_survival_crash_tail_steps),
        )
        if float(cfg.phase1_dual_self_anchor) <= 0.0 and bool(b3_sel.is_stu_win.any().item()):
            act_mask[b3_sel.keep_rows[b3_sel.is_stu_win]] = False

        # Public-teacher student-state DAgger relabeling (decoupled from Oracle win)
        t_relabel_s = 0.0
        k_dag = int(b3_sel.is_stu_dagger.sum().item())
        if use_omni and k_dag > 0 and t_ctrl > 0:
            t0_relabel = time.perf_counter()
            assert self.phase1_teacher_net is not None
            dag_src_rows = b3_sel.keep_rows[b3_sel.is_stu_dagger]
            dag_u_idx = dag_src_rows // 3
            t_cv, t_mv, t_pair, t_cm, t_mm, t_ss, t_dual = (
                torch.stack(buf, dim=1).index_select(0, dag_u_idx) for buf in t_stu_buf
            )
            mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(t_cv.shape[1]), is_public_ref=False)
            mu_chunks_d: list[torch.Tensor] = []
            for b0 in range(0, k_dag, mb_t):
                b1 = min(k_dag, b0 + mb_t)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    mu_c, *_ = t_net_seq_leg.forward_seq(
                        t_cv[b0:b1], t_mv[b0:b1], t_pair[b0:b1], t_cm[b0:b1], t_mm[b0:b1],
                        dual_mv=t_dual[b0:b1], pair_is_signed=t_pis, canonical_sign=t_ss[b0:b1], force_dual=False,
                    )
                mu_chunks_d.append(mu_c[:, pre:].float())
            a_dag_raw = (torch.tanh(torch.cat(mu_chunks_d, dim=0)) * t_mm[:, pre:] * t_ss[:, pre:]).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            clip_flat = {
                k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * t_ctrl, M)
                for k in stu_clip_l[0]
            }
            auth_d_f, pub_d_f = compute_public_write_auth_and_clip(clip_flat, a_dag_raw.reshape(k_dag * t_ctrl, M), device=dev, unbatched=False, use_fp64=fp64)
            ss_dag = torch.stack([t[0::3] for t in seq_buf["s_sign"][pre:]], dim=1).index_select(0, dag_u_idx)
            mm_dag = mm_ctrl[0::3].index_select(0, dag_u_idx)
            ora_dag_can = (pub_d_f.reshape(k_dag, t_ctrl, M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
            if is_box_v2:
                b_lin, b_cub = self._box_v2_coeffs()
                ora_dag_g = _slew_to_box_v2_y_target(
                    ora_dag_can.reshape(k_dag * t_ctrl, M), clip_flat,
                    use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev,
                    linear=b_lin, cubic=b_cub,
                ).reshape(k_dag, t_ctrl, M)
            else:
                ora_dag_g = sim_action_to_gauge(ora_dag_can, gauge_orig.select_units(dag_u_idx)) if gauge_orig is not None else ora_dag_can
            am_dag = auth_d_f.reshape(k_dag, t_ctrl, M) & (mm_dag > 0.5) & alive_c.index_select(0, dag_src_rows)[:, :, None]
            ora_all[dag_src_rows] = ora_dag_g
            act_mask[dag_src_rows] = am_dag
            t_relabel_s = float(time.perf_counter() - t0_relabel)
        elif step_use_fref and k_dag > 0 and self.phase1_frozen_ref_net is not None and t_ctrl > 0:
            t0_relabel = time.perf_counter()
            dag_src_rows = b3_sel.keep_rows[b3_sel.is_stu_dagger]
            dag_u_idx = dag_src_rows // 3
            f_dag = tuple(
                torch.stack(seq_buf[k_nm][:pre] + [t[0::3] for t in seq_buf[k_nm][pre:]], dim=1).index_select(0, dag_u_idx)
                for k_nm in _SEQ_KEYS
            )
            mm_dag = mm_ctrl[0::3].index_select(0, dag_u_idx)
            ora_dag_g, am_dag = self._relabel_public_ref_dagger(
                f_dag=f_dag, stu_clip_l=stu_clip_l, dag_u_idx=dag_u_idx,
                mm_dag=mm_dag, alive_dag=alive_c.index_select(0, dag_src_rows),
                gauge_orig=gauge_orig, pre=pre, t_ctrl=t_ctrl, C=C, M=M,
                ep_compact_ms=ep_compact_ms, is_box_v2=is_box_v2, fp64=fp64,
            )
            ora_all[dag_src_rows] = ora_dag_g
            act_mask[dag_src_rows] = am_dag
            t_relabel_s = float(time.perf_counter() - t0_relabel)

        dir_known_3 = torch.ones((B3, M), device=dev, dtype=torch.bool)
        if not (use_omni or step_use_fref):
            dir_known_3[0::3] = art3_ora_bm
            dir_known_3[1::3] = art3_ora_bm
        dir_known_3[2::3] = art3_ora_bm

        aux_in = ({**aux_buf, **({"a_fut": fut_l} if fut_l else {})} if need_aux else {})
        if need_aux and fut_l:
            plan_mask_3: Optional[torch.Tensor] = act_mask & ((torch.arange(B3, device=dev) % 3) == 2)[:, None, None]
            if b3_sel.is_survival_win is not None and bool(b3_sel.is_survival_win.any().item()):
                plan_mask_3 = plan_mask_3.clone()
                plan_mask_3[b3_sel.keep_rows[b3_sel.is_survival_win]] = False
        else:
            plan_mask_3 = None
        has_lin_3 = has_lin if has_lin is not None else torch.ones(B3, device=dev, dtype=torch.float32)
        traj = pack_tri_trajectory(
            keep_rows=b3_sel.keep_rows, unit_w=b3_sel.unit_w, b_tri=B_tri, pre_steps=pre,
            seq_buf=seq_buf, oracle_a_can=ora_all, action_mask=act_mask, alive_ctrl=alive_c,
            has_linear=has_lin_3, dir_known=dir_known_3, outer_pi_bm=outer_pi_3,
            aux_targets=aux_in, aux_trusted_mask=(aux_tr_l if aux_tr_l else None),
            plan_mask=plan_mask_3, is_survival_win=b3_sel.is_survival_win, pin_cpu=pin_cpu,
        )
        traj["compact_ms"] = bool(ep_compact_ms)
        if n_segs > 1:
            stu_mask_keep_leg = (b3_sel.keep_rows % 3) == 0
            stu_traj_rows_leg = stu_mask_keep_leg.nonzero(as_tuple=False).flatten()
            stu_snap_idx_leg = b3_sel.keep_rows[stu_mask_keep_leg] // 3
            attach_tbptt_init_states(
                traj,
                policy=self.policy,
                seg_len=seg_len,
                n_segs=n_segs,
                compact_ms=bool(ep_compact_ms),
                device=dev,
                ac_type=self.ac_type,
                use_bf16=self.use_bf16,
                stu_seg_snaps=stu_seg_snaps_leg,
                stu_traj_rows=stu_traj_rows_leg,
                stu_snap_indices=stu_snap_idx_leg,
                pin_cpu=pin_cpu,
            )

        pair_sim_ticks = 0
        if pair_snap is not None and pair_rng is not None:
            p_idx_dev = pair_snap.pair_idx
            batch_A_pair = batch_orig.select_units(p_idx_dev.to(sim_dev))
            prior_A_pair = prior_orig.index_select(0, p_idx_dev).detach().clone()
            gauge_A_pair = gauge_orig.select_units(p_idx_dev) if gauge_orig is not None else None
            gpm_pair = _select_prior_disclosure_mask(gen_prior_mask_orig, p_idx_dev)
            pair_mask_fn = (
                (lambda o, _pb, _pm: apply_generalized_prior_mask(o, eff_prior_mode, mask=gpm_pair))
                if gpm_pair is not None
                else _mask_obs_by_prior
            )
            pair_main_cpu: Mapping[str, Any] = {
                k: (
                    torch.stack([t if int(t.shape[0]) == B_tri else t[0::3] for t in seq_buf[k][: pair_snap.k_fork]], dim=1).detach().cpu()
                    if pair_snap.k_fork > 0 else torch.empty((B_tri, 0))
                )
                for k in _SEQ_KEYS
            }
            del batch, state, pol_st, ema_st, obs_tr, damped_ora, aux_oracle, teacher_ctl
            del seq_buf, ora_l, fut_l, auth_l, alive_l, cost_l, clean_c_l, ucap_c_l, tr_c_l, aux_buf
            del ora_all, auth_all, act_mask, mm_ctrl, alive_c, t_stu_buf, stu_clip_l
            pair_traj, pair_st = collect_paired_recovery_traj(
                policy=self.policy, m6_cfg=self.m6_cfg, batch_A=batch_A_pair, snap=pair_snap,
                main_traj_cpu=pair_main_cpu, prior_single=prior_A_pair, prior_mode=eff_prior_mode,
                gauge_single=gauge_A_pair, H_rec=pair_h_rec, oracle_horizon=int(cfg.oracle_horizon),
                guard_mode=cfg.guard_mode, calm=bool(quiet_ep), wcl_tanh_cap=wcl_tanh_cap,
                omni_wcl_whole_unit=bool(cfg.omni_wcl_whole_unit), id_ticks=int(cfg.paired_recovery_id_ticks),
                device=dev, ac_type=self.ac_type, use_bf16=self.use_bf16, rng=pair_rng,
                mask_obs_fn=pair_mask_fn,
            )
            if bool(pair_traj["pair_diff_mask"].any().item()):
                self.pair_ring.append(pair_traj)
                self._pair_fresh_this_step = True
            pair_sim_ticks = int(pair_st["sim_ticks"])

        if was_train:
            self.policy.train()
        return traj, {
            "domain": eff_domain, "family": eff_family, "prior_mode": eff_prior_mode,
            "op_cost": float(b3_sel.telemetry["b3_op_stu"]),
            "trip_rate": float(b3_sel.telemetry["b3_trip_stu"]),
            "tbh": float("nan"),
            "sim_ticks": int(3 * B_tri * t_ctrl) + pair_sim_ticks,
            "t_env_s": float(t_env_s), "t_rollout_s": float(time.perf_counter() - t0_r),
            "t_relabel_s": float(t_relabel_s),
            "b3_branch1_fref": int(step_use_fref),
            "p1_t_ctrl": int(t_ctrl),
            "p1_segments": int(n_segs),
            **b3_sel.telemetry,
            "b3_cascade_ora_blocked": int(casc_blk_leg),
        }

    @torch.no_grad()
    def phase1_collect(
        self, step_idx: int, p_student: float, prefetcher: Optional[SearchBatchPrefetcher] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg, dev = self.cfg, self.device
        if bool(cfg.phase1_best_of_3):
            return self._phase1_collect_best_of_3(step_idx, prefetcher=prefetcher)
        seg_len = int(cfg.episode_steps)
        n_segs = self._phase1_long_horizon_segments_for_step(step_idx)
        t_ctrl = seg_len * n_segs
        dual = bool(cfg.phase1_dual_rollout)
        fp64 = dev.type == "cpu"
        was_train = self.policy.training
        self.policy.eval()

        (
            batch, state, tkt,
            eff_domain, eff_family, eff_prior_mode, eff_pre_mode,
            pre, quiet_ep, gen_prior_mask, t_env_s,
        ) = self._load_phase1_episode(step_idx, t_ctrl, prefetcher, branch_div=(2 if dual else 1))
        t0_r = time.perf_counter()
        sim_dev, B, C, M = batch.device, int(batch.n), int(batch.ncv), int(batch.nmv)
        use_hc = gen_prior_mask is not None
        obs_unpaired = (not use_hc) and (eff_prior_mode == "none")
        unpaired = eff_prior_mode == "none"

        use_omni = cfg.phase1_teacher == "omniplan"
        use_priv_t = cfg.phase1_teacher == "priv_teacher"
        use_oracle = (not use_omni) and (not use_priv_t)
        max_aux_c = max(float(cfg.aux_coef), float(cfg.aux_coef_final) if cfg.aux_coef_final is not None else 0.0)
        max_sel_c = max(float(cfg.sel_bce_coef), float(cfg.sel_bce_coef_final) if cfg.sel_bce_coef_final is not None else 0.0)
        need_aux = ((self.aux_heads is not None) and (max_aux_c > 0.0)) or (
            bool(self.m6_cfg.selective_graph) and (max_sel_c > 0.0)
        )
        need_rma = use_priv_t and (self.rma_align_head is not None) and (float(cfg.rma_align_coef) > 0.0)
        obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=obs_unpaired)
        mm_orig = (obs0["mv_mask"].to(dev) > 0.5)
        prior_b = (
            _build_training_prior(obs0, prior_mode="full", seed=tkt.env_seed, device=dev)
            if use_hc
            else _build_training_prior(obs0, prior_mode=eff_prior_mode, seed=tkt.env_seed, device=dev)
        )
        obs0_m = (
            apply_generalized_prior_mask(obs0, eff_prior_mode, mask=gen_prior_mask)
            if use_hc
            else _mask_obs_by_prior(obs0, prior_b, eff_prior_mode)
        )
        ep_has_dual_p1 = not _can_use_compact_ms_from_obs(obs0_m, enabled=True)
        ep_compact_ms = True if bool(self.m6_cfg.single_slot_mv) else (bool(cfg.compact_ms) and (not ep_has_dual_p1))
        art3_bm = (
            torch.ones((B, M), device=dev, dtype=torch.bool)
            if use_omni
            else (
                (obs0_m["gain_sign"].to(dev).abs() > 0.5)
                if use_hc
                else compute_art3_identifiable_mask(prior_b, teacher_kind="oracle_m2", prior_mode=eff_prior_mode, device=dev)
            )
        )
        outer_pi_bm = compute_outer_pi_sp_mask(batch, device=dev)
        has_outer_pi = bool(outer_pi_bm.any().item())
        outer_pi_u = outer_pi_bm.any(dim=-1)
        omni_wcl = use_omni and bool(cfg.omni_wcl_outer_pi) and has_outer_pi
        wcl_bm = outer_pi_u[:, None].expand(B, M) if (omni_wcl and bool(cfg.omni_wcl_whole_unit)) else outer_pi_bm
        wcl_tanh_cap = float(cfg.omni_wcl_tanh_cap)
        all_wcl = omni_wcl and bool(cfg.omni_wcl_whole_unit) and bool(outer_pi_u.all().item())
        need_omni_ctl = use_omni and (not all_wcl)
        if omni_wcl:
            art3_wcl = (
                (obs0_m["gain_sign"].to(dev).abs() > 0.5)
                if use_hc
                else compute_art3_identifiable_mask(prior_b, teacher_kind="oracle_m2", prior_mode=eff_prior_mode, device=dev)
            )
            art3_bm = torch.where(wcl_bm, art3_wcl, art3_bm)
        told_u = (
            (~(mm_orig & (~(obs0_m["gain_sign"].to(dev).abs() > 0.5)))).all(dim=-1)
            if use_hc
            else torch.full((B,), not unpaired, device=dev, dtype=torch.bool)
        )
        gen_prior_mask_orig = gen_prior_mask

        gen = torch.Generator(device="cpu").manual_seed(((int(cfg.seed) * 1000003) ^ (int(step_idx) * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
        gauge = sample_gauge_aug(
            B, C, M, prob=(float(cfg.gauge_aug_prob) if cfg.gauge_invariance_aug else 0.0),
            seed=((int(cfg.seed) * 1000003) ^ (int(step_idx) * 31337) ^ 0x47415547), device=dev,
        )
        B_dual = B
        batch_orig, prior_orig, gauge_orig, outer_pi_orig, wcl_orig = batch, prior_b, gauge, outer_pi_bm, wcl_bm
        if dual:
            is_stu_u = torch.zeros(B, device=dev, dtype=torch.bool)
            need_stu, has_orc = True, True
            stu_idx = orc_idx = torch.arange(B, device=dev, dtype=torch.long)
            stu_blind_prbs_u = torch.zeros(B, device=dev, dtype=torch.bool)
        else:
            is_stu_u = torch.zeros(B, device=dev, dtype=torch.bool) if p_student <= 0.0 else (torch.rand(B, generator=gen) < float(p_student)).to(dev)
            need_stu = bool(is_stu_u.any().item())
            stu_idx, orc_idx = is_stu_u.nonzero().flatten(), (~is_stu_u).nonzero().flatten()
            has_orc = int(orc_idx.numel()) > 0
            stu_blind_prbs_u = (torch.rand(B, generator=gen) < 0.5).to(dev) if (unpaired and need_stu and not use_omni) else torch.zeros(B, device=dev, dtype=torch.bool)

        teacher_ctl: Optional[AIOM2Controller] = None
        oracle: Optional[AdaptiveCausalOracleM2] = None
        omni_wcl_oracle: Optional[AdaptiveCausalOracleM2] = None
        aux_oracle: Optional[AdaptiveCausalOracleM2] = None
        priv_t_st: Optional[M6PrivState] = None
        t_use_nom, t_pis, prev_act_stu, prev_act_omni = False, False, None, None
        t_stu_buf: list[list[torch.Tensor]] = [[] for _ in range(7)]
        stu_clip_l: list[dict[str, Any]] = []
        omni_dual_encode = need_omni_ctl and need_stu and has_orc and (AIOM2Controller.act is _ORIG_M2_CTL_ACT)

        def _make_phase1_oracle(wired_cl: bool) -> AdaptiveCausalOracleM2:
            stu_replan = max(1, int(cfg.oracle_replan_every_stu))
            orc_replan = max(1, int(cfg.oracle_replan_every))
            replan_eff = orc_replan if dual else (stu_replan if (need_stu and not has_orc) else orc_replan)
            ora = AdaptiveCausalOracleM2(
                horizon=int(cfg.oracle_horizon), replan_every=replan_eff, fast_linear_kernels=True,
                wired_closed_loop=bool(wired_cl),
            )
            ora.reset(batch)
            if not dual:
                if need_stu and has_orc:
                    r_vec = torch.where(
                        is_stu_u.to(sim_dev),
                        torch.full((B,), stu_replan, dtype=torch.long, device=sim_dev),
                        torch.full((B,), orc_replan, dtype=torch.long, device=sim_dev),
                    )
                    ora.set_replan_schedule(
                        r_vec,
                        student_mask=is_stu_u.to(sim_dev),
                        stu_dev_replan_tol=(float(cfg.oracle_stu_dev_tol) if stu_replan > 1 else 0.0),
                    )
                elif need_stu and stu_replan > 1 and float(cfg.oracle_stu_dev_tol) > 0.0:
                    ora.set_replan_schedule(
                        torch.full((B,), stu_replan, dtype=torch.long, device=sim_dev),
                        student_mask=is_stu_u.to(sim_dev),
                        stu_dev_replan_tol=float(cfg.oracle_stu_dev_tol),
                    )
            return ora

        use_p1_step_fp = bool(cfg.cuda_graph_rollout) or bool(cfg.shape_bucketing)
        stu_stepper_p1: Optional[_RolloutPolicyStepper] = None
        if use_p1_step_fp and need_stu:
            stu_stepper_p1 = self._get_policy_rollout_stepper()
            stu_stepper_p1.reset_episode()
            pol_step_p1: Any = stu_stepper_p1.as_policy_proxy()
        else:
            pol_step_p1 = self.policy

        t_net_seq_p1: Any = self.phase1_teacher_net
        if use_omni:
            assert self.phase1_teacher_net is not None
            t_use_nom = getattr(self.phase1_teacher_net, "slew_coord_version", "capped_v1") == "nominal_v2"
            if need_omni_ctl and has_orc:
                if use_p1_step_fp:
                    teacher_ctl, t_net_seq_p1 = self._build_b3_teacher_adapters(
                        b_tri=max(1, int(orc_idx.numel())),
                        ep_has_dual=ep_has_dual_p1,
                        use_zero_sync=bool(cfg.cuda_graph_rollout),
                        shape_bucketing=bool(cfg.shape_bucketing),
                    )
                else:
                    big_gpu = dev.type == "cuda" and torch.cuda.is_available() and int(torch.cuda.get_device_properties(dev).total_memory) >= 40_000_000_000
                    teacher_ctl = AIOM2Controller(
                        self.phase1_teacher_net, device=dev, amp=self.use_bf16,
                        max_batch=(max(1, int(orc_idx.numel())) if big_gpu else None), sync_every=0, strict_finite=False,
                    )
                    teacher_ctl.reset()
                    teacher_ctl._units = "normalized"
            elif use_p1_step_fp and bool(cfg.shape_bucketing) and isinstance(self.phase1_teacher_net, AIOM2Net):
                t_net_seq_p1 = _BucketedM2SeqAdapter(self.phase1_teacher_net, use_dual=ep_has_dual_p1)
            if omni_wcl:
                omni_wcl_oracle = _make_phase1_oracle(True)
        elif use_oracle:
            oracle = _make_phase1_oracle(bool(cfg.wired_closed_loop_oracle))
        if need_aux and oracle is None and omni_wcl_oracle is None:
            aux_oracle = AdaptiveCausalOracleM2(
                horizon=128, replan_every=999999, fast_linear_kernels=True,
                wired_closed_loop=bool(cfg.wired_closed_loop_aux),
            )
            aux_oracle.reset(batch)
        wcl_oracle = use_oracle and bool(cfg.wired_closed_loop_oracle)
        wcl_aux = (
            (oracle is not None and bool(cfg.wired_closed_loop_oracle))
            or (omni_wcl_oracle is not None)
            or (aux_oracle is not None and bool(cfg.wired_closed_loop_aux))
        )

        def _rec_stu(obs_m: Mapping[str, Any], obs_clip: Optional[Mapping[str, Any]] = None) -> None:
            nonlocal t_pis
            enc = encode_public_obs_m2_dual(
                obs_m if not has_orc else _slice_obs_rows(obs_m, stu_idx, B),
                prev_act_stu, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom,
            )
            for i_t in range(7):
                t_stu_buf[i_t].append(enc[i_t])
            t_pis = bool(enc[7])
            if obs_clip is not None:
                c_sub = {ck: obs_clip[ck] for ck in _CLIP_OBS_KEYS if obs_clip.get(ck) is not None}
                stu_clip_l.append(c_sub if not has_orc else _slice_obs_rows(c_sub, stu_idx, B))

        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space
        is_box_v2 = act_s == "box_v2"
        need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
        priv_t_obs_v = (
            ("clean_v2" if int(self.phase1_teacher_net.cfg.mf_dim) == 20 else "m2_legacy")
            if (use_priv_t and isinstance(self.phase1_teacher_net, M6PrivTeacher))
            else obs_v
        )
        priv_separate_feats = (gauge is not None) or (priv_t_obs_v != obs_v)

        obs_tr: Optional[M6ObsTracker] = None
        priv_obs_tr: Optional[M6ObsTracker] = None
        pol_st: Optional[M6State] = None
        prev_yt = state.yt.clone()
        seq_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
        pi_int = torch.zeros((B, M), device=dev, dtype=torch.float32)
        cum_du_bm = torch.zeros((B, M), device=dev, dtype=torch.float32)
        warm_gen_p1: Optional[WarmHistoryGenerator] = None
        if pre > 0 and eff_pre_mode == "warm_natural":
            w_seed_p1 = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
            warm_gen_p1 = WarmHistoryGenerator(
                B, M, steps=pre, seed=w_seed_p1, quiet_mask=bool(quiet_ep), device=dev
            )

        for k_p in range(pre):
            obs_p = hflash_observe(batch, state, k_p, units="normalized", unpaired=obs_unpaired)
            obs_p_m = (
                apply_generalized_prior_mask(obs_p, eff_prior_mode, mask=gen_prior_mask)
                if gen_prior_mask is not None
                else _mask_obs_by_prior(obs_p, prior_b, eff_prior_mode)
            )
            feats = extract_m6_step_features(
                apply_gauge_to_obs(obs_p_m, gauge), obs_tr, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            obs_tr = feats[7]
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                seq_buf[k_nm].append(ft)
            if omni_dual_encode:
                assert teacher_ctl is not None
                enc_full = encode_public_obs_m2_dual(
                    obs_p_m, prev_act_omni, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom
                )
                _teacher_act_from_encoded(
                    teacher_ctl, (*(t.index_select(0, orc_idx) for t in enc_full[:7]), bool(enc_full[7]))
                )
                for i_t in range(7):
                    t_stu_buf[i_t].append(enc_full[i_t].index_select(0, stu_idx))
                t_pis = bool(enc_full[7])
            else:
                if teacher_ctl is not None:
                    teacher_ctl.act(obs_p_m if not need_stu else _slice_obs_rows(obs_p_m, orc_idx, B))
                if need_omni_ctl and need_stu:
                    _rec_stu(obs_p_m)
            if use_priv_t:
                assert isinstance(self.phase1_teacher_net, M6PrivTeacher)
                p_feats = (
                    extract_m6_step_features(
                        obs_p_m, priv_obs_tr, units="normalized",
                        use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=priv_t_obs_v, device=dev,
                    )
                    if priv_separate_feats else feats
                )
                priv_obs_tr = p_feats[7] if priv_separate_feats else None
                p_cv_p, p_mv_p, p_edge_p = extract_m6_priv_step_features(
                    batch, state, prev_yt, k_p, told_mask=told_u, s_sign=p_feats[5], outer_pi_bm=outer_pi_bm, device=dev
                )
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    priv_t_st = self.phase1_teacher_net.step(
                        p_feats[0], p_feats[1], p_feats[2], p_cv_p, p_mv_p, p_edge_p, p_feats[3], p_feats[4], p_feats[5], priv_t_st
                    )["state"]
            if need_stu:
                stu_f = feats[:7] if not has_orc else tuple(t.index_select(0, stu_idx) for t in feats[:7])
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    pol_st = pol_step_p1.step(*stu_f, pol_st, inplace_state=True, compact_ms=ep_compact_ms)["state"]
            if eff_pre_mode == "quiet_calm":
                a_inc = torch.zeros((B, M), device=dev, dtype=torch.float32)
            elif warm_gen_p1 is not None:
                a_inc = warm_gen_p1.act(obs_p_m, k_p)
            else:
                a_inc, pi_int = _incumbent_prehistory_action(obs_p, mode=eff_pre_mode, k=k_p, b=B, m=M, gen=gen, pi_int=pi_int, device=dev)
            _, clip_p = compute_public_write_auth_and_clip(obs_p, a_inc, device=dev, unbatched=False, use_fp64=fp64)
            exec_p = clip_p * (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            cum_du_bm = cum_du_bm + exec_p.abs()
            if need_box_tr:
                du_req_box_p = slew_action_to_box_v2(exec_p, obs_p, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge), prev_du_req_box=du_req_box_p)
            else:
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge))
            prev_yt = state.yt.clone()
            if priv_obs_tr is not None:
                priv_obs_tr = priv_obs_tr.with_prev_act(exec_p)
            if omni_dual_encode:
                prev_act_omni = exec_p.detach().clone()
            else:
                if teacher_ctl is not None:
                    teacher_ctl._prev_act = (exec_p if not need_stu else exec_p.index_select(0, orc_idx)).detach().clone()
                if need_omni_ctl and need_stu:
                    prev_act_stu = (exec_p if not has_orc else exec_p.index_select(0, stu_idx)).detach().clone()
            state, _ = hflash_step(batch, state, exec_p.to(sim_dev, batch.dtype), k_p, guard_mode=cfg.guard_mode, calm=bool(quiet_ep), unpermute=True)

        t_handoff = 0 if ((use_omni and not all_wcl) or not unpaired) else max(0, BLIND_START - pre)
        st_handoff: Optional[SimState] = None
        use_noise = (not dual) and (not bool(quiet_ep)) and (not unpaired) and float(cfg.exec_noise_std) > 0.0 and float(cfg.exec_noise_prob) > 0.0
        n_mask = (torch.rand((t_ctrl, B, M), generator=gen) < float(cfg.exec_noise_prob)).to(dev) if use_noise else None
        n_val = (torch.randn((t_ctrl, B, M), generator=gen) * float(cfg.exec_noise_std)).to(dev) if use_noise else None
        dual_forked = False
        dual_pub_has_rst = False
        stu_rows_sim: Optional[torch.Tensor] = None
        orc_idx_sim: Optional[torch.Tensor] = None
        dual_trip_s = torch.zeros(B_dual, device=dev, dtype=torch.bool)
        dual_trip_t = torch.zeros(B_dual, device=dev, dtype=torch.bool)

        ora_l, fut_l, auth_l, alive_l, clean_l, ucap_l, cost_l, evt_l = [], [], [], [], [], [], [], []
        cost_pub_l: list[torch.Tensor] = []
        orc_tr_l: list[torch.Tensor] = []
        exc_ok_l: list[torch.Tensor] = []
        aux_tr_l: list[torch.Tensor] = []
        aux_buf: dict[str, list[torch.Tensor]] = {k: [] for k in ("keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck")}
        rma_buf: dict[str, list[torch.Tensor]] = {k: [] for k in ("z_cv", "z_mv", "z_edge")}
        roll_trip = torch.zeros(B, device=dev, dtype=torch.bool)
        has_lin: Optional[torch.Tensor] = None
        self._pair_fresh_this_step = False
        pair_max_u = min(
            int(cfg.paired_recovery_max_units),
            2 if (C >= 40 or str(eff_domain) in ("hflash_mech", "hflash_mother")) else (4 if C >= 20 else int(cfg.paired_recovery_max_units)),
        )
        do_pair, pair_h_rec, pair_t_fork, pair_rng = choose_paired_fork_plan(
            cfg.paired_recovery_prob, t_ctrl, pre, cfg.paired_recovery_horizon,
            need_blind_wait=(unpaired or has_outer_pi), seed=cfg.seed, step_idx=step_idx,
            quiet=bool(quiet_ep), prior_mode=str(eff_prior_mode),
        )
        pair_snap: Optional[PairedForkSnapshot] = None
        stu_seg_snaps_p1: list[Union[M6State, M7DeepState]] = []

        for t_i in range(t_ctrl):
            k_sim = pre + t_i
            if n_segs > 1 and need_stu and t_i > 0 and (t_i % seg_len == 0):
                st_snap_p1 = stu_stepper_p1.export_unpadded_state() if stu_stepper_p1 is not None else pol_st
                if st_snap_p1 is not None:
                    stu_seg_snaps_p1.append(
                        clone_policy_state_to_device(canonicalize_policy_state_rings(st_snap_p1), "cpu")
                    )
            if dual and (not dual_forked) and t_i == t_handoff:
                rep_idx = torch.arange(B_dual, device=sim_dev, dtype=torch.long).repeat_interleave(2)
                batch, state = batch.select_units(rep_idx), state.select_units(rep_idx)
                B = 2 * B_dual
                obs_tr = _expand_obs_tracker(obs_tr, 2)
                prior_b = prior_b.repeat_interleave(2, dim=0)
                gen_prior_mask = _repeat_prior_disclosure_mask(gen_prior_mask, 2)
                gauge = gauge.repeat_interleave(2) if gauge is not None else None
                outer_pi_bm = outer_pi_bm.repeat_interleave(2, dim=0)
                outer_pi_u = outer_pi_bm.any(dim=-1)
                wcl_bm = wcl_bm.repeat_interleave(2, dim=0)
                art3_bm = art3_bm.repeat_interleave(2, dim=0)
                told_u = told_u.repeat_interleave(2, dim=0)
                prev_yt = prev_yt.repeat_interleave(2, dim=0)
                pi_int = pi_int.repeat_interleave(2, dim=0)
                cum_du_bm = cum_du_bm.repeat_interleave(2, dim=0)
                if prev_act_omni is not None:
                    prev_act_omni = prev_act_omni.repeat_interleave(2, dim=0)
                if has_lin is not None and int(has_lin.shape[0]) == B_dual:
                    has_lin = has_lin.repeat_interleave(2, dim=0)
                is_stu_u = (torch.arange(B, device=dev) % 2) == 0
                stu_idx = torch.arange(0, B, 2, device=dev, dtype=torch.long)
                orc_idx = torch.arange(1, B, 2, device=dev, dtype=torch.long)
                stu_rows_sim, orc_idx_sim = stu_idx.to(sim_dev), orc_idx.to(sim_dev)
                if use_priv_t and need_rma:
                    if priv_t_st is not None:
                        priv_t_st = select_priv_state(priv_t_st, rep_idx.to(dev))
                    priv_obs_tr = _expand_obs_tracker(priv_obs_tr, 2)
                if need_aux:
                    aux_oracle = AdaptiveCausalOracleM2(
                        horizon=128, replan_every=999999, fast_linear_kernels=True, wired_closed_loop=wcl_aux
                    )
                    aux_oracle.reset(batch)
                dual_trip_s = (state.fail | state.tripped).to(device=dev, dtype=torch.bool)[0::2]
                dual_trip_t = dual_trip_s.clone()
                dual_pub_has_rst = ("rst" in batch.c) and bool((batch.c["rst"] > 0).any().item())
                dual_forked = True
            if do_pair and t_i == pair_t_fork and pair_rng is not None:
                pol_st_p1_pair = stu_stepper_p1.export_unpadded_state() if stu_stepper_p1 is not None else pol_st
                if dual_forked:
                    assert stu_rows_sim is not None
                    pair_snap = capture_paired_fork_snapshot(
                        t_i, k_sim, state.select_units(stu_rows_sim), pol_st_p1_pair,
                        select_obs_tracker(obs_tr, stu_idx), prev_yt.index_select(0, stu_idx.to(prev_yt.device)),
                        stu_idx=torch.arange(B_dual, device=dev, dtype=torch.long), need_stu=True,
                        max_units=pair_max_u, rng=pair_rng, device=dev, sim_device=sim_dev,
                        prefer_mask=outer_pi_orig.any(dim=-1) if has_outer_pi else None,
                    )
                else:
                    pair_snap = capture_paired_fork_snapshot(
                        t_i, k_sim, state, pol_st_p1_pair, obs_tr, prev_yt,
                        stu_idx=stu_idx, need_stu=need_stu, max_units=pair_max_u,
                        rng=pair_rng, device=dev, sim_device=sim_dev,
                        prefer_mask=outer_pi_u if has_outer_pi else None,
                    )
            if (not dual) and has_orc and t_i == t_handoff:
                st_handoff = state.clone()
            obs_t = hflash_observe(batch, state, k_sim, units="normalized", unpaired=obs_unpaired)
            obs_t_m = (
                apply_generalized_prior_mask(obs_t, eff_prior_mode, mask=gen_prior_mask)
                if gen_prior_mask is not None
                else _mask_obs_by_prior(obs_t, prior_b, eff_prior_mode)
            )
            obs_t_stu = apply_gauge_to_obs(obs_t_m, gauge)
            box_geom_t = (
                _resolve_tick_box_geom(obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                if need_box_tr else None
            )
            feats = extract_m6_step_features(
                obs_t_stu, obs_tr, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            cv_f, mv_f, pair_pr, cm, mm, s_sign, dual_mv, obs_tr = feats
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                seq_buf[k_nm].append(ft)

            alive_pre = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
            exc_ok_t = cum_du_bm > 1e-3
            exc_ok_l.append(exc_ok_t)
            if use_omni:
                if teacher_ctl is not None and not need_stu:
                    a_t_raw = teacher_ctl.act(obs_t_m).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    auth_t, a_o_pub = compute_public_write_auth_and_clip(obs_t, a_t_raw, device=dev, unbatched=False, use_fp64=fp64)
                    a_o_can = (a_o_pub * s_sign * mm).clamp(-1.0, 1.0)
                else:
                    auth_t, a_o_pub, a_o_can = torch.zeros((B, M), device=dev, dtype=torch.bool), torch.zeros((B, M), device=dev), torch.zeros((B, M), device=dev)
                    if omni_dual_encode:
                        assert teacher_ctl is not None
                        enc_full = encode_public_obs_m2_dual(
                            obs_t_m, prev_act_omni, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom
                        )
                        a_t_raw = _teacher_act_from_encoded(
                            teacher_ctl, (*(t.index_select(0, orc_idx) for t in enc_full[:7]), bool(enc_full[7]))
                        ).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                        auth_o, pub_o = compute_public_write_auth_and_clip(_slice_obs_rows(obs_t, orc_idx, B), a_t_raw, device=dev, unbatched=False, use_fp64=fp64)
                        auth_t[orc_idx], a_o_pub[orc_idx], a_o_can[orc_idx] = auth_o, pub_o, (pub_o * s_sign.index_select(0, orc_idx) * mm.index_select(0, orc_idx)).clamp(-1.0, 1.0)
                        for i_t in range(7):
                            t_stu_buf[i_t].append(enc_full[i_t].index_select(0, stu_idx))
                        t_pis = bool(enc_full[7])
                        c_sub = {ck: obs_t[ck] for ck in _CLIP_OBS_KEYS if obs_t.get(ck) is not None}
                        stu_clip_l.append(_slice_obs_rows(c_sub, stu_idx, B))
                    else:
                        if teacher_ctl is not None:
                            a_t_raw = teacher_ctl.act(_slice_obs_rows(obs_t_m, orc_idx, B)).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                            auth_o, pub_o = compute_public_write_auth_and_clip(_slice_obs_rows(obs_t, orc_idx, B), a_t_raw, device=dev, unbatched=False, use_fp64=fp64)
                            auth_t[orc_idx], a_o_pub[orc_idx], a_o_can[orc_idx] = auth_o, pub_o, (pub_o * s_sign.index_select(0, orc_idx) * mm.index_select(0, orc_idx)).clamp(-1.0, 1.0)
                        if need_omni_ctl and need_stu:
                            _rec_stu(obs_t_m, obs_t)
                if omni_wcl:
                    assert omni_wcl_oracle is not None
                    b_w = batch_orig if dual_forked else batch
                    st_w = state.select_units(orc_idx_sim) if (dual_forked and orc_idx_sim is not None) else state
                    obs_w = _slice_obs_rows(obs_t, orc_idx, B) if dual_forked else obs_t
                    ss_w, mm_w = (s_sign[1::2], mm[1::2]) if dual_forked else (s_sign, mm)
                    bw_n = int(b_w.n)
                    obs_clean_w = compute_obs_clean_mask(b_w, st_w, obs_w, k_sim, teacher_kind="oracle_m2", device=dev)
                    if b_w.cap is not None:
                        cu_p = (b_w.cap.active_at(k_sim) & (~omni_wcl_oracle._observable_cap_mask(b_w, st_w, k_sim))).to(torch.float32)
                        cap_unobs_w = ((permute_action(cu_p, b_w.mv_perm) > 0.5) if b_w.mv_perm is not None else (cu_p > 0.5)).to(dev)
                    else:
                        cap_unobs_w = torch.zeros((bw_n, M), device=dev, dtype=torch.bool)
                    if unpaired and k_sim < BLIND_START:
                        omni_wcl_oracle.ensure_linearized(b_w, st_w, k_sim)
                        tr_step_w = (
                            omni_wcl_oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                            if omni_wcl_oracle._wired_trusted_pub is not None
                            else torch.ones((bw_n, M), device=dev, dtype=torch.bool)
                        )
                        a_wcl_pub_w = torch.zeros((bw_n, M), device=dev, dtype=torch.float32)
                        auth_wcl_w, _ = compute_public_write_auth_and_clip(obs_w, a_wcl_pub_w, device=dev, unbatched=False, use_fp64=fp64)
                    else:
                        mv_conf_raw = obs_w.get("mv_confirmed")
                        mv_conf_t = (
                            (mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor)
                            else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)
                        ) if mv_conf_raw is not None else torch.ones((bw_n, M), device=dev, dtype=torch.bool)
                        a_wc_r, _ = omni_wcl_oracle.query(
                            b_w, st_w, k_sim, ss_w, mm_w * mv_conf_t.float(),
                            unit_mask=(outer_pi_orig.any(dim=-1) if dual_forked else outer_pi_u),
                        )
                        tr_step_w = (
                            omni_wcl_oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                            if omni_wcl_oracle._wired_trusted_pub is not None
                            else torch.ones((bw_n, M), device=dev, dtype=torch.bool)
                        )
                        a_pub_w = (a_wc_r.to(dev) * ss_w).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step_w, 0.0)
                        if unpaired:
                            exc_ok_w = exc_ok_t[1::2] if dual_forked else exc_ok_t
                            a_pub_w = a_pub_w.masked_fill(~exc_ok_w, 0.0)
                        auth_wcl_w, a_wcl_pub_w = compute_public_write_auth_and_clip(obs_w, a_pub_w, device=dev, unbatched=False, use_fp64=fp64)
                        wcl_active_w = tr_step_w & (exc_ok_w if unpaired else torch.ones_like(tr_step_w))
                        if wcl_tanh_cap > 0.0:
                            a_wcl_pub_w = torch.where(
                                wcl_active_w, wcl_tanh_cap * torch.tanh(a_wcl_pub_w / wcl_tanh_cap), torch.zeros_like(a_wcl_pub_w)
                            )
                        else:
                            a_wcl_pub_w = a_wcl_pub_w.masked_fill(~wcl_active_w, 0.0)
                    a_wcl_can_w = torch.where(
                        (tr_step_w & (exc_ok_t[1::2] if dual_forked else exc_ok_t)) if unpaired else tr_step_w,
                        (a_wcl_pub_w * ss_w * mm_w).clamp(-1.0, 1.0),
                        torch.zeros_like(a_wcl_pub_w),
                    )
                    if dual_forked:
                        tr_step = torch.zeros((B, M), device=dev, dtype=torch.bool); tr_step[orc_idx] = tr_step_w
                        obs_clean = torch.zeros(B, device=dev, dtype=torch.bool); obs_clean[orc_idx] = obs_clean_w
                        cap_unobs = torch.zeros((B, M), device=dev, dtype=torch.bool); cap_unobs[orc_idx] = cap_unobs_w
                        auth_wcl = torch.zeros((B, M), device=dev, dtype=torch.bool); auth_wcl[orc_idx] = auth_wcl_w
                        a_wcl_pub = torch.zeros((B, M), device=dev, dtype=torch.float32); a_wcl_pub[orc_idx] = a_wcl_pub_w
                        a_wcl_can = torch.zeros((B, M), device=dev, dtype=torch.float32); a_wcl_can[orc_idx] = a_wcl_can_w
                    else:
                        tr_step, obs_clean, cap_unobs = tr_step_w, obs_clean_w, cap_unobs_w
                        auth_wcl, a_wcl_pub, a_wcl_can = auth_wcl_w, a_wcl_pub_w, a_wcl_can_w
                    auth_t = torch.where(wcl_bm, auth_wcl, auth_t)
                    a_o_pub = torch.where(wcl_bm, a_wcl_pub, a_o_pub)
                    a_o_can = torch.where(wcl_bm, a_wcl_can, a_o_can)
                    orc_tr_l.append(tr_step)
                    clean_l.append(obs_clean)
                    ucap_l.append(cap_unobs)
            elif use_priv_t:
                assert isinstance(self.phase1_teacher_net, M6PrivTeacher)
                priv_sub = dual_forked and (not need_rma)
                b_p = batch_orig if priv_sub else batch
                st_p = state.select_units(orc_idx_sim) if (priv_sub and orc_idx_sim is not None) else state
                obs_p_t = _slice_obs_rows(obs_t, orc_idx, B) if priv_sub else obs_t
                obs_p_tm = _slice_obs_rows(obs_t_m, orc_idx, B) if priv_sub else obs_t_m
                obs_clean_p = compute_obs_clean_mask(b_p, st_p, obs_p_t, k_sim, teacher_kind="oracle_m2", device=dev)
                p_feats_t = (
                    extract_m6_step_features(
                        obs_p_tm, priv_obs_tr, units="normalized",
                        use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=priv_t_obs_v, device=dev,
                    )
                    if priv_separate_feats else (tuple(f[1::2] for f in feats[:7]) if priv_sub else feats)
                )
                priv_obs_tr = p_feats_t[7] if priv_separate_feats else None
                p_cv_t, p_mv_t, p_edge_t = extract_m6_priv_step_features(
                    b_p, st_p, (prev_yt[1::2] if priv_sub else prev_yt), k_sim,
                    told_mask=(told_u[1::2] if priv_sub else told_u), s_sign=p_feats_t[5],
                    outer_pi_bm=(outer_pi_orig if priv_sub else outer_pi_bm), device=dev,
                )
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    t_out = self.phase1_teacher_net.step(
                        p_feats_t[0], p_feats_t[1], p_feats_t[2], p_cv_t, p_mv_t, p_edge_t, p_feats_t[3], p_feats_t[4], p_feats_t[5], priv_t_st
                    )
                priv_t_st = t_out["state"]
                if need_rma:
                    rma_buf["z_cv"].append(t_out["z_cv"])
                    rma_buf["z_mv"].append(t_out["z_mv"])
                    rma_buf["z_edge"].append(t_out["z_edge"])
                if unpaired and k_sim < BLIND_START:
                    a_o_can = torch.zeros((B, M), device=dev, dtype=torch.float32)
                    a_o_pub = torch.zeros((B, M), device=dev, dtype=torch.float32)
                    auth_t, _ = compute_public_write_auth_and_clip(obs_t, a_o_pub, device=dev, unbatched=False, use_fp64=fp64)
                    obs_clean = obs_clean_p if not priv_sub else torch.zeros(B, device=dev, dtype=torch.bool).index_copy(0, orc_idx, obs_clean_p)
                elif priv_sub:
                    a_t_raw = t_out["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    auth_p, pub_p = compute_public_write_auth_and_clip(obs_p_t, a_t_raw, device=dev, unbatched=False, use_fp64=fp64)
                    auth_t = torch.zeros((B, M), device=dev, dtype=torch.bool); auth_t[orc_idx] = auth_p
                    a_o_pub = torch.zeros((B, M), device=dev, dtype=torch.float32); a_o_pub[orc_idx] = pub_p
                    a_o_can = torch.zeros((B, M), device=dev, dtype=torch.float32); a_o_can[orc_idx] = (pub_p * s_sign[1::2] * mm[1::2]).clamp(-1.0, 1.0)
                    obs_clean = torch.zeros(B, device=dev, dtype=torch.bool); obs_clean[orc_idx] = obs_clean_p
                else:
                    a_t_raw = t_out["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    auth_t, a_o_pub = compute_public_write_auth_and_clip(obs_t, a_t_raw, device=dev, unbatched=False, use_fp64=fp64)
                    a_o_can = (a_o_pub * s_sign * mm).clamp(-1.0, 1.0)
                    obs_clean = obs_clean_p
                clean_l.append(obs_clean)
            else:
                assert oracle is not None
                b_o = batch_orig if dual_forked else batch
                st_o = state.select_units(orc_idx_sim) if (dual_forked and orc_idx_sim is not None) else state
                obs_o = _slice_obs_rows(obs_t, orc_idx, B) if dual_forked else obs_t
                ss_o, mm_o, opi_o = (s_sign[1::2], mm[1::2], outer_pi_orig) if dual_forked else (s_sign, mm, outer_pi_bm)
                bo_n = int(b_o.n)
                obs_clean_o = compute_obs_clean_mask(b_o, st_o, obs_o, k_sim, teacher_kind="oracle_m2", device=dev)
                if b_o.cap is not None:
                    cu_p = (b_o.cap.active_at(k_sim) & (~oracle._observable_cap_mask(b_o, st_o, k_sim))).to(torch.float32)
                    cap_unobs_o = ((permute_action(cu_p, b_o.mv_perm) > 0.5) if b_o.mv_perm is not None else (cu_p > 0.5)).to(dev)
                else:
                    cap_unobs_o = torch.zeros((bo_n, M), device=dev, dtype=torch.bool)

                if unpaired and k_sim < BLIND_START:
                    oracle.ensure_linearized(b_o, st_o, k_sim)
                    tr_step_o = (
                        oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                        if (wcl_oracle and oracle._wired_trusted_pub is not None)
                        else (~opi_o)
                    )
                    a_o_can_o = torch.zeros((bo_n, M), device=dev, dtype=torch.float32)
                    a_o_pub_o = torch.zeros((bo_n, M), device=dev, dtype=torch.float32)
                    a_o_plan_o = torch.zeros((bo_n, M, 5), device=dev, dtype=torch.float32)
                    auth_o, _ = compute_public_write_auth_and_clip(obs_o, a_o_pub_o, device=dev, unbatched=False, use_fp64=fp64)
                else:
                    mv_conf_raw = obs_o.get("mv_confirmed")
                    mv_conf_t = (
                        (mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor)
                        else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)
                    ) if mv_conf_raw is not None else torch.ones((bo_n, M), device=dev, dtype=torch.bool)
                    if wcl_oracle:
                        a_oc_r, a_op_r = oracle.query(b_o, st_o, k_sim, ss_o, mm_o * mv_conf_t.float())
                        tr_step_o = (
                            oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                            if oracle._wired_trusted_pub is not None
                            else torch.ones((bo_n, M), device=dev, dtype=torch.bool)
                        )
                        a_pub_r = (a_oc_r.to(dev) * ss_o).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step_o, 0.0)
                        auth_o, a_o_pub_o = compute_public_write_auth_and_clip(obs_o, a_pub_r, device=dev, unbatched=False, use_fp64=fp64)
                        a_o_pub_o = a_o_pub_o.masked_fill(~tr_step_o, 0.0)
                    else:
                        tr_step_o = ~opi_o
                        mm_oracle = mm_o * mv_conf_t.float() * (~opi_o).float()
                        a_oc_r, a_op_r = oracle.query(b_o, st_o, k_sim, ss_o, mm_oracle)
                        a_pub_r = (a_oc_r.to(dev) * ss_o).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(opi_o, 0.0)
                        auth_o, a_o_pub_o = compute_public_write_auth_and_clip(obs_o, a_pub_r, device=dev, unbatched=False, use_fp64=fp64)
                        a_o_pub_o = a_o_pub_o.masked_fill(opi_o, 0.0)
                    a_o_can_o = (a_o_pub_o * ss_o * mm_o).clamp(-1.0, 1.0)
                    a_o_plan_o = a_op_r.to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                if dual_forked:
                    tr_step = torch.zeros((B, M), device=dev, dtype=torch.bool); tr_step[orc_idx] = tr_step_o
                    obs_clean = torch.zeros(B, device=dev, dtype=torch.bool); obs_clean[orc_idx] = obs_clean_o
                    cap_unobs = torch.zeros((B, M), device=dev, dtype=torch.bool); cap_unobs[orc_idx] = cap_unobs_o
                    auth_t = torch.zeros((B, M), device=dev, dtype=torch.bool); auth_t[orc_idx] = auth_o
                    a_o_pub = torch.zeros((B, M), device=dev, dtype=torch.float32); a_o_pub[orc_idx] = a_o_pub_o
                    a_o_can = torch.zeros((B, M), device=dev, dtype=torch.float32); a_o_can[orc_idx] = a_o_can_o
                    a_o_plan = torch.zeros((B, M, 5), device=dev, dtype=torch.float32); a_o_plan[orc_idx] = a_o_plan_o
                else:
                    tr_step, obs_clean, cap_unobs = tr_step_o, obs_clean_o, cap_unobs_o
                    auth_t, a_o_pub, a_o_can, a_o_plan = auth_o, a_o_pub_o, a_o_can_o, a_o_plan_o
                if wcl_oracle:
                    orc_tr_l.append(tr_step)
                clean_l.append(obs_clean); ucap_l.append(cap_unobs)
                if need_aux:
                    if is_box_v2:
                        assert box_geom_t is not None
                        b_lin, b_cub = self._box_v2_coeffs()
                        fut_l.append(
                            box_v2_to_y(
                                _slew_to_box_with_geom(a_o_plan, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                                linear=b_lin, cubic=b_cub,
                            )
                        )
                    else:
                        fut_l.append(sim_action_to_gauge(a_o_plan, gauge))

            if is_box_v2:
                assert box_geom_t is not None
                b_lin, b_cub = self._box_v2_coeffs()
                a_o_can_t = a_o_can
                if use_oracle:
                    if wcl_oracle and has_outer_pi:
                        a_o_can_t = torch.where(outer_pi_bm, 0.35 * torch.tanh(a_o_can_t / 0.35), a_o_can_t)
                    if need_stu and (not dual):
                        stu_cap_step = is_stu_u[:, None] & (~outer_pi_bm if wcl_oracle else torch.ones((B, M), device=dev, dtype=torch.bool))
                        a_o_can_t = torch.where(stu_cap_step, 0.55 * torch.tanh(a_o_can_t / 0.55), a_o_can_t)
                ora_l.append(
                    box_v2_to_y(
                        _slew_to_box_with_geom(a_o_can_t, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                        linear=b_lin, cubic=b_cub,
                    )
                )
            else:
                ora_l.append(sim_action_to_gauge(a_o_can, gauge))
            auth_l.append(auth_t); alive_l.append(alive_pre)
            if need_aux:
                priv = extract_privileged_snapshot(batch, state, prev_yt, k_sim, told_mask=told_u, s_sign=s_sign, device=dev)
                has_lin = priv["has_linear"].detach().clone() if has_lin is None else has_lin
                if dual_forked and aux_oracle is not None:
                    aux_oracle.ensure_linearized(batch, state, k_sim)
                    sr_t = aux_oracle.extract_step_response_targets(batch, s_sign, mm, k_sim)
                    src_ora = aux_oracle
                elif oracle is not None:
                    sr_t = oracle.extract_step_response_targets(batch, s_sign, mm, k_sim)
                    src_ora = oracle
                elif omni_wcl_oracle is not None:
                    sr_t = omni_wcl_oracle.extract_step_response_targets(batch, s_sign, mm, k_sim)
                    src_ora = omni_wcl_oracle
                elif aux_oracle is not None:
                    aux_oracle.ensure_linearized(batch, state, k_sim)
                    sr_t = aux_oracle.extract_step_response_targets(batch, s_sign, mm, k_sim)
                    src_ora = aux_oracle
                else:
                    sr_t = None
                    src_ora = None
                if wcl_aux:
                    tr_aux_t = (
                        src_ora._wired_trusted_pub.to(dev, dtype=torch.bool)
                        if (src_ora is not None and src_ora._wired_trusted_pub is not None)
                        else (mm > 0.5)
                    )
                    aux_tr_l.append(tr_aux_t)
                keff_t, sprof_t, rhp_t = (sr_t[0].to(dev), sr_t[1].to(dev), sr_t[2].to(dev)) if sr_t is not None else (
                    priv["k_eff_raw"], torch.zeros((B, C, M, 4), device=dev), torch.zeros((B, C, M), device=dev)
                )
                if is_box_v2:
                    assert box_geom_t is not None
                    keff_t, sprof_t = _scale_sr_targets_with_geom(keff_t, sprof_t, box_geom_t)
                else:
                    keff_t, sprof_t = scale_sr_targets_for_gauge(keff_t, sprof_t, gauge)
                fr_t, stk_t = extract_fault_targets_m2(batch, state, k_sim, device=dev)
                for k_a, v_a in zip(aux_buf, (keff_t, priv["dd_norm"], sprof_t, rhp_t, fr_t, priv["err_true"], priv["p_cv"][..., 10], priv["p_cv"][..., 12], stk_t)):
                    aux_buf[k_a].append(v_a)

            a_stu_gauge: Optional[torch.Tensor] = None
            du_req_box_stu: Optional[torch.Tensor] = None
            auth_s_stu: Optional[torch.Tensor] = None
            if need_stu:
                stu_f = feats[:7] if not has_orc else tuple(t.index_select(0, stu_idx) for t in feats[:7])
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out_s = pol_step_p1.step(*stu_f, pol_st, inplace_state=True, compact_ms=ep_compact_ms)
                pol_st = out_s["state"]
                if is_box_v2:
                    assert box_geom_t is not None
                    db_sub = out_s["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                    db_raw = db_sub if not has_orc else torch.zeros((B, M), device=dev, dtype=torch.float32).index_copy(0, stu_idx, db_sub)
                    if use_oracle and (not wcl_oracle):
                        db_raw = db_raw.masked_fill(outer_pi_bm, 0.0)
                    a_s_sim = _box_to_slew_with_geom(db_raw, box_geom_t)
                    auth_s, a_stu = compute_public_write_auth_and_clip(obs_t, a_s_sim, device=dev, unbatched=False, use_fp64=fp64)
                    if use_oracle and (not wcl_oracle):
                        a_stu = a_stu.masked_fill(outer_pi_bm, 0.0)
                    du_req_box_stu = _clip_delta_box_with_geom(db_raw, auth_s & alive_pre[:, None], box_geom_t)
                    a_stu_gauge = sim_action_to_gauge(a_stu, gauge)
                    auth_s_stu = auth_s
                else:
                    a_s_sub = out_s["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                    a_s_raw = a_s_sub if not has_orc else torch.zeros((B, M), device=dev, dtype=torch.float32).index_copy(0, stu_idx, a_s_sub)
                    if use_oracle and (not wcl_oracle):
                        a_s_raw = a_s_raw.masked_fill(outer_pi_bm, 0.0)
                    auth_s_g, a_stu_g = compute_public_write_auth_and_clip(
                        (obs_t_stu if gauge is not None else obs_t), a_s_raw, device=dev, unbatched=False, use_fp64=fp64
                    )
                    if use_oracle and (not wcl_oracle):
                        a_stu_g = a_stu_g.masked_fill(outer_pi_bm, 0.0)
                    a_stu_gauge = a_stu_g
                    if gauge is not None:
                        auth_s_stu, a_stu = compute_public_write_auth_and_clip(
                            obs_t, gauge_action_to_sim(a_stu_g, gauge), device=dev, unbatched=False, use_fp64=fp64
                        )
                        if use_oracle and (not wcl_oracle):
                            a_stu = a_stu.masked_fill(outer_pi_bm, 0.0)
                    else:
                        auth_s_stu, a_stu = auth_s_g, a_stu_g
                if dual_forked and auth_s_stu is not None:
                    a_sc = (a_stu * s_sign * mm).clamp(-1.0, 1.0)
                    if is_box_v2:
                        assert box_geom_t is not None
                        b_lin, b_cub = self._box_v2_coeffs()
                        ora_l[-1][stu_idx] = box_v2_to_y(
                            _slew_to_box_with_geom(a_sc, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                            linear=b_lin, cubic=b_cub,
                        )[stu_idx]
                    else:
                        ora_l[-1][stu_idx] = sim_action_to_gauge(a_sc, gauge)[stu_idx]
                    auth_l[-1][stu_idx] = auth_s_stu[stu_idx]
            else:
                a_stu = a_o_pub

            if unpaired and (not use_omni):
                if k_sim >= BLIND_START:
                    a_exc = a_o_pub if dual else (0.85 * a_o_pub)
                else:
                    a_exc, pi_int = _incumbent_prehistory_action(obs_t, mode="prbs", k=k_sim, b=B, m=M, gen=gen, pi_int=pi_int, device=dev)
                _, a_orc = compute_public_write_auth_and_clip(obs_t, a_exc, device=dev, unbatched=False, use_fp64=fp64)
            elif unpaired and omni_wcl and k_sim < BLIND_START:
                a_prbs, pi_int = _incumbent_prehistory_action(obs_t, mode="prbs", k=k_sim, b=B, m=M, gen=gen, pi_int=pi_int, device=dev)
                _, a_prbs_clip = compute_public_write_auth_and_clip(obs_t, a_prbs, device=dev, unbatched=False, use_fp64=fp64)
                a_orc = torch.where(wcl_bm, a_prbs_clip, a_o_pub)
            elif n_mask is not None and n_val is not None:
                a_nsy = torch.where(n_mask[t_i], (a_o_pub + n_val[t_i]).clamp(-1.0, 1.0), a_o_pub)
                if use_oracle:
                    a_nsy = a_nsy.masked_fill(~tr_step, 0.0)
                elif omni_wcl:
                    a_nsy = a_nsy.masked_fill(wcl_bm & (~tr_step), 0.0)
                _, a_orc = compute_public_write_auth_and_clip(obs_t, a_nsy, device=dev, unbatched=False, use_fp64=fp64)
                if use_oracle:
                    a_orc = a_orc.masked_fill(~tr_step, 0.0)
                elif omni_wcl:
                    a_orc = a_orc.masked_fill(wcl_bm & (~tr_step), 0.0)
            else:
                a_orc = a_o_pub

            if (not dual) and unpaired and (not use_omni) and k_sim < BLIND_START and need_stu:
                b_noise = torch.randn((B, M), generator=gen, dtype=torch.float32).to(dev)
                a_sp_in = (a_stu + 0.22 * b_noise).clamp(-1.0, 1.0)
                if use_oracle and (not wcl_oracle):
                    a_sp_in = a_sp_in.masked_fill(outer_pi_bm, 0.0)
                _, a_stu_probe = compute_public_write_auth_and_clip(
                    obs_t, a_sp_in, device=dev, unbatched=False, use_fp64=fp64,
                )
                if use_oracle and (not wcl_oracle):
                    a_stu_probe = a_stu_probe.masked_fill(outer_pi_bm, 0.0)
                a_stu_exec = torch.where(stu_blind_prbs_u[:, None], a_orc, a_stu_probe)
            else:
                a_stu_exec = a_stu

            exec_t = torch.where(is_stu_u[:, None], a_stu_exec, a_orc) * alive_pre[:, None].float()
            cum_du_bm = cum_du_bm + exec_t.abs()
            use_direct_stu = not (unpaired and (not use_omni) and k_sim < BLIND_START and need_stu)
            prev_act_stu_g = resolve_student_prev_act_gauge(
                exec_t, a_stu_gauge, is_stu_u, alive_pre, gauge,
                use_direct_student_cmd=use_direct_stu,
            )
            if need_box_tr:
                assert box_geom_t is not None
                du_req_box_exec = _slew_to_box_with_geom(exec_t, box_geom_t)
                if is_box_v2 and use_direct_stu and du_req_box_stu is not None:
                    du_req_box_next = torch.where(is_stu_u[:, None], du_req_box_stu, du_req_box_exec)
                elif (not is_box_v2) and gauge is not None:
                    du_req_box_next = slew_action_to_box_v2(prev_act_stu_g, obs_t_stu, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                else:
                    du_req_box_next = du_req_box_exec
                obs_tr = obs_tr.with_prev_act(prev_act_stu_g, prev_du_req_box=du_req_box_next)
            else:
                obs_tr = obs_tr.with_prev_act(prev_act_stu_g)
            prev_yt = state.yt.clone()
            if priv_obs_tr is not None:
                priv_obs_tr = priv_obs_tr.with_prev_act(exec_t.index_select(0, orc_idx) if (dual_forked and not need_rma) else exec_t)
            if omni_dual_encode:
                prev_act_omni = exec_t.detach().clone()
            else:
                if teacher_ctl is not None:
                    teacher_ctl._prev_act = (exec_t if not need_stu else exec_t.index_select(0, orc_idx)).detach().clone()
                if need_omni_ctl and need_stu:
                    prev_act_stu = (exec_t if not has_orc else exec_t.index_select(0, stu_idx)).detach().clone()
            state, out_t = hflash_step(batch, state, exec_t.to(sim_dev, batch.dtype), k_sim, guard_mode=cfg.guard_mode, calm=bool(quiet_ep), unpermute=True)
            ct, evt = _step_cost(out_t, dev, extra_dead=(~alive_pre if dual_forked else None))
            if dual_forked:
                dual_trip_s = dual_trip_s | (~alive_pre[0::2]) | evt[0::2]
                dual_trip_t = dual_trip_t | (~alive_pre[1::2]) | evt[1::2]
                if dual_pub_has_rst:
                    cost_pub_l.append(compute_public_target_step_cost(batch, out_t, k_sim, dev, extra_dead=~alive_pre))
            else:
                roll_trip = roll_trip | evt
            cost_l.append(ct)
            evt_l.append(evt)

        pin_cpu = (dev.type == "cuda") and torch.cuda.is_available()
        dual_telemetry: dict[str, Any] = {}
        if dual:
            if dual_forked and t_handoff < t_ctrl:
                c_post = torch.stack(cost_l[t_handoff:], dim=1)
                costs_stu, costs_tea = c_post[0::2], c_post[1::2]
            else:
                costs_stu = torch.zeros((B_dual, 0), device=dev, dtype=torch.float32)
                costs_tea = torch.zeros((B_dual, 0), device=dev, dtype=torch.float32)
                dual_trip_s = (state.fail | state.tripped).to(device=dev, dtype=torch.bool)
                dual_trip_t = dual_trip_s.clone()
            dagger_eligible = (mm_orig & (~wcl_orig)).any(dim=-1) if omni_wcl else None
            sel = compute_dual_outcomes_and_weights(
                costs_stu, costs_tea, dual_trip_s, dual_trip_t,
                w_min=float(cfg.phase1_dual_w_min), w_max=float(cfg.phase1_dual_w_max),
                self_anchor=float(cfg.phase1_dual_self_anchor), dagger_mult=float(cfg.phase1_dual_dagger_mult),
                use_omni=(need_omni_ctl and dual_forked),
                dagger_eligible=dagger_eligible,
            )
            if dual_forked and dual_pub_has_rst and len(cost_pub_l) > 0:
                cp_post = torch.stack(cost_pub_l, dim=1)
                pub_flip_tel = compute_dual_pub_flip_telemetry(
                    costs_stu, costs_tea, cp_post[0::2], cp_post[1::2],
                    dual_trip_s, dual_trip_t,
                    has_rst_u=(batch_orig.c["rst"] > 0).any(dim=-1).to(device=dev, dtype=torch.bool),
                    w_min=float(cfg.phase1_dual_w_min), w_max=float(cfg.phase1_dual_w_max),
                )
            else:
                pub_flip_tel = {
                    "dual_pub_rst_units": 0,
                    "dual_pub_flip_rate": 0.0,
                    "dual_pub_flip_hiw_n": 0,
                    "dual_pub_flip_hiw_rate": 0.0,
                }
            dual_telemetry = {**sel.telemetry, **pub_flip_tel}
            ora_all = stack_dual_frames(ora_l, B_dual)
            auth_all = stack_dual_frames(auth_l, B_dual)
            alive_c = stack_dual_frames(alive_l, B_dual)
            mm_ctrl = stack_dual_frames(seq_buf["mv_mask"][pre:], B_dual)
            art3_2 = art3_bm if dual_forked else art3_bm.repeat_interleave(2, dim=0)
            outer_pi_2 = outer_pi_bm if dual_forked else outer_pi_bm.repeat_interleave(2, dim=0)
            wcl_2 = wcl_bm if dual_forked else wcl_bm.repeat_interleave(2, dim=0)
            known = art3_2[:, None, :] | (torch.arange(pre, pre + t_ctrl, device=dev)[None, :, None] >= BLIND_START)
            if use_omni:
                act_mask_t = auth_all & (mm_ctrl > 0.5) & alive_c[:, :, None]
                if omni_wcl:
                    tr_all = stack_dual_frames(orc_tr_l, B_dual)
                    exc_all = stack_dual_frames(exc_ok_l, B_dual)
                    untrusted_opi = outer_pi_2[:, None, :] & (~tr_all)
                    port_ok_wcl = tr_all | untrusted_opi
                    post_blind = torch.arange(pre, pre + t_ctrl, device=dev)[None, :, None] >= BLIND_START
                    known_wcl = art3_2[:, None, :] | ((post_blind & exc_all) if unpaired else post_blind)
                    known_eff = known_wcl | (untrusted_opi if not unpaired else torch.zeros_like(untrusted_opi))
                    act_mask_wcl = (
                        act_mask_t & stack_dual_frames(clean_l, B_dual)[:, :, None] & known_eff
                        & port_ok_wcl & (~stack_dual_frames(ucap_l, B_dual))
                    )
                    act_mask_t = torch.where(wcl_2[:, None, :], act_mask_wcl, act_mask_t)
            elif use_priv_t:
                act_mask_t = auth_all & (mm_ctrl > 0.5) & alive_c[:, :, None] & stack_dual_frames(clean_l, B_dual)[:, :, None] & known
            else:
                if (not is_box_v2) and wcl_oracle and has_outer_pi:
                    ora_all[1::2] = torch.where(outer_pi_orig[:, None, :], 0.35 * torch.tanh(ora_all[1::2] / 0.35), ora_all[1::2])
                if wcl_oracle and orc_tr_l:
                    tr_all = stack_dual_frames(orc_tr_l, B_dual)
                    untrusted_opi = outer_pi_2[:, None, :] & (~tr_all)
                    port_ok = tr_all | untrusted_opi
                    known_eff = known | (untrusted_opi if not unpaired else torch.zeros_like(untrusted_opi))
                else:
                    port_ok = ~outer_pi_2[:, None, :]
                    known_eff = known
                act_mask_t = (
                    auth_all & (mm_ctrl > 0.5) & alive_c[:, :, None]
                    & stack_dual_frames(clean_l, B_dual)[:, :, None] & known_eff
                    & port_ok & (~stack_dual_frames(ucap_l, B_dual))
                )
            act_mask = act_mask_t.clone()
            am_stu_base = auth_all[0::2] & (mm_ctrl[0::2] > 0.5) & alive_c[0::2, :, None]
            if use_oracle and (not wcl_oracle):
                am_stu_base = am_stu_base & (~outer_pi_orig[:, None, :])
            if t_handoff > 0:
                am_stu_base[:, : min(t_handoff, t_ctrl), :] = False
                act_mask[:, : min(t_handoff, t_ctrl), :] = False
            act_mask[0::2] = am_stu_base
            if bool(sel.is_both_trip.any().item()):
                act_mask[sel.keep_rows[sel.is_both_trip]] = False
            if float(cfg.phase1_dual_self_anchor) <= 0.0 and bool(sel.is_stu_win.any().item()):
                act_mask[sel.keep_rows[sel.is_stu_win]] = False
            k_dag = int(sel.is_stu_dagger.sum().item())
            if need_omni_ctl and dual_forked and k_dag > 0:
                assert self.phase1_teacher_net is not None
                dag_src_rows = sel.keep_rows[sel.is_stu_dagger]
                dag_u_idx = dag_src_rows // 2
                t_cv, t_mv, t_pair, t_cm, t_mm, t_ss, t_dual = (
                    torch.stack(buf, dim=1).index_select(0, dag_u_idx) for buf in t_stu_buf
                )
                mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(t_cv.shape[1]), is_public_ref=False)
                mu_chunks_d: list[torch.Tensor] = []
                for b0 in range(0, k_dag, mb_t):
                    b1 = min(k_dag, b0 + mb_t)
                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        mu_c, *_ = t_net_seq_p1.forward_seq(
                            t_cv[b0:b1], t_mv[b0:b1], t_pair[b0:b1], t_cm[b0:b1], t_mm[b0:b1],
                            dual_mv=t_dual[b0:b1], pair_is_signed=t_pis, canonical_sign=t_ss[b0:b1], force_dual=False,
                        )
                    mu_chunks_d.append(mu_c[:, pre:].float())
                a_dag_raw = (torch.tanh(torch.cat(mu_chunks_d, dim=0)) * t_mm[:, pre:] * t_ss[:, pre:]).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                clip_flat = {
                    k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * t_ctrl, M)
                    for k in stu_clip_l[0]
                }
                auth_d_f, pub_d_f = compute_public_write_auth_and_clip(clip_flat, a_dag_raw.reshape(k_dag * t_ctrl, M), device=dev, unbatched=False, use_fp64=fp64)
                ss_dag = torch.stack([t[0::2] for t in seq_buf["s_sign"][pre:]], dim=1).index_select(0, dag_u_idx)
                mm_dag = mm_ctrl[0::2].index_select(0, dag_u_idx)
                ora_dag_can = (pub_d_f.reshape(k_dag, t_ctrl, M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
                if is_box_v2:
                    b_lin, b_cub = self._box_v2_coeffs()
                    ora_dag_g = _slew_to_box_v2_y_target(
                        ora_dag_can.reshape(k_dag * t_ctrl, M), clip_flat,
                        use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev,
                        linear=b_lin, cubic=b_cub,
                    ).reshape(k_dag, t_ctrl, M)
                else:
                    ora_dag_g = sim_action_to_gauge(ora_dag_can, gauge_orig.select_units(dag_u_idx)) if gauge_orig is not None else ora_dag_can
                am_dag = auth_d_f.reshape(k_dag, t_ctrl, M) & (mm_dag > 0.5) & alive_c.index_select(0, dag_src_rows)[:, :, None]
                if omni_wcl:
                    am_dag = am_dag & (~wcl_orig.index_select(0, dag_u_idx)[:, None, :])
                ora_all[dag_src_rows] = ora_dag_g
                act_mask[dag_src_rows] = am_dag
            aux_in = ({**aux_buf, **({"a_fut": fut_l} if fut_l else {})} if need_aux else {})
            rma_in = (rma_buf if (need_rma and rma_buf["z_cv"]) else {})
            plan_mask_2 = (act_mask & ((torch.arange(2 * B_dual, device=dev) % 2) == 1)[:, None, None]) if (need_aux and fut_l) else None
            has_lin_2 = (
                (has_lin if int(has_lin.shape[0]) == 2 * B_dual else has_lin.repeat_interleave(2, dim=0))
                if has_lin is not None else torch.ones(2 * B_dual, device=dev, dtype=torch.float32)
            )
            traj = pack_dual_trajectory(
                keep_rows=sel.keep_rows, unit_w=sel.unit_w, b_dual=B_dual, pre_steps=pre,
                seq_buf=seq_buf, oracle_a_can=ora_all, action_mask=act_mask, alive_ctrl=alive_c,
                has_linear=has_lin_2, dir_known=art3_2, outer_pi_bm=outer_pi_2,
                aux_targets=aux_in, aux_trusted_mask=(aux_tr_l if aux_tr_l else None),
                rma_targets=rma_in, plan_mask=plan_mask_2, pin_cpu=pin_cpu,
            )
            traj["compact_ms"] = bool(ep_compact_ms)
            if n_segs > 1:
                stu_mask_d = (sel.keep_rows % 2) == 0
                stu_traj_rows_d = stu_mask_d.nonzero(as_tuple=False).flatten()
                stu_snap_idx_d = sel.keep_rows[stu_mask_d] // 2
                attach_tbptt_init_states(
                    traj,
                    policy=self.policy,
                    seg_len=seg_len,
                    n_segs=n_segs,
                    compact_ms=bool(ep_compact_ms),
                    device=dev,
                    ac_type=self.ac_type,
                    use_bf16=self.use_bf16,
                    stu_seg_snaps=stu_seg_snaps_p1,
                    stu_traj_rows=stu_traj_rows_d,
                    stu_snap_indices=stu_snap_idx_d,
                    pin_cpu=pin_cpu,
                )
            op_cost_v = float(sel.telemetry["dual_op_stu"])
            trip_rate_v = float(sel.telemetry["dual_trip_stu"])
            tbh = float("nan")
            sim_ticks_main = int(B_dual * min(t_handoff, t_ctrl) + 2 * B_dual * max(0, t_ctrl - t_handoff))
            costs, evt_t, mm_full = costs_stu, costs_tea, mm_ctrl
        else:
            costs = torch.stack(cost_l, dim=1)
            evt_t = torch.stack(evt_l, dim=1)
            hold_ok = torch.ones(B, device=dev, dtype=torch.bool)
            if st_handoff is not None and orc_idx.numel() > 0:
                idx_s = orc_idx.to(sim_dev)
                bh, sth = batch.select_units(idx_s), st_handoff.select_units(idx_s)
                za = torch.zeros((bh.n, M), device=sim_dev, dtype=batch.dtype)
                init_dead = (sth.fail | sth.tripped).to(device=dev, dtype=torch.bool)
                htrip = init_dead.clone()
                hsum = torch.zeros(bh.n, device=dev, dtype=torch.float32)
                for th in range(t_handoff, t_ctrl):
                    sth, oh = hflash_step(bh, sth, za, pre + th, guard_mode=cfg.guard_mode, calm=bool(quiet_ep), unpermute=True)
                    ch, evh = _step_cost(oh, dev)
                    htrip, hsum = htrip | evh, hsum + ch
                hl = hsum / float(max(1, t_ctrl - t_handoff))
                ol = costs[orc_idx, t_handoff:].mean(dim=1)
                ot = init_dead | evt_t[orc_idx, t_handoff:].any(dim=1)
                ok_o = ((~ot) & htrip) | ((~ot) & (ol <= hl * (1.15 if quiet_ep else 1.05) + 0.5))
                hold_ok[orc_idx] = ok_o
                tbh = float(ok_o.float().mean().item())
            else:
                tbh = float("nan")

            mm_full = torch.stack(seq_buf["mv_mask"], dim=1)
            alive_c = torch.stack(alive_l, dim=1)
            ora_all, auth_all = torch.stack(ora_l, dim=1), torch.stack(auth_l, dim=1)
            if need_omni_ctl and need_stu:
                assert self.phase1_teacher_net is not None
                b_stu = int(stu_idx.numel())
                t_cv, t_mv, t_pair, t_cm, t_mm, t_ss, t_dual = (torch.stack(buf, dim=1) for buf in t_stu_buf)
                mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(t_cv.shape[1]), is_public_ref=False)
                mu_chunks: list[torch.Tensor] = []
                for b0 in range(0, b_stu, mb_t):
                    b1 = min(b_stu, b0 + mb_t)
                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        mu_c, *_ = t_net_seq_p1.forward_seq(
                            t_cv[b0:b1], t_mv[b0:b1], t_pair[b0:b1], t_cm[b0:b1], t_mm[b0:b1],
                            dual_mv=t_dual[b0:b1], pair_is_signed=t_pis, canonical_sign=t_ss[b0:b1], force_dual=False,
                        )
                    mu_chunks.append(mu_c[:, pre:].float())
                a_stu_raw = (torch.tanh(torch.cat(mu_chunks, dim=0)) * t_mm[:, pre:] * t_ss[:, pre:]).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                clip_flat = {k: torch.stack([d[k] for d in stu_clip_l], dim=1).reshape(b_stu * t_ctrl, M) for k in stu_clip_l[0]}
                auth_s_f, pub_s_f = compute_public_write_auth_and_clip(clip_flat, a_stu_raw.reshape(b_stu * t_ctrl, M), device=dev, unbatched=False, use_fp64=fp64)
                ss_m6_stu = torch.stack(seq_buf["s_sign"], dim=1).index_select(0, stu_idx)[:, pre:]
                ora_stu_can = (pub_s_f.reshape(b_stu, t_ctrl, M) * ss_m6_stu * mm_full.index_select(0, stu_idx)[:, pre:]).clamp(-1.0, 1.0)
                if is_box_v2:
                    b_lin, b_cub = self._box_v2_coeffs()
                    ora_stu_g = _slew_to_box_v2_y_target(
                        ora_stu_can.reshape(b_stu * t_ctrl, M), clip_flat,
                        use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev,
                        linear=b_lin, cubic=b_cub,
                    ).reshape(b_stu, t_ctrl, M)
                else:
                    ora_stu_g = sim_action_to_gauge(ora_stu_can, gauge.select_units(stu_idx)) if gauge is not None else ora_stu_can
                auth_stu = auth_s_f.reshape(b_stu, t_ctrl, M)
                if omni_wcl:
                    wcl_stu = wcl_bm.index_select(0, stu_idx)[:, None, :]
                    ora_all[stu_idx] = torch.where(wcl_stu, ora_all.index_select(0, stu_idx), ora_stu_g)
                    auth_all[stu_idx] = torch.where(wcl_stu, auth_all.index_select(0, stu_idx), auth_stu)
                else:
                    ora_all[stu_idx] = ora_stu_g
                    auth_all[stu_idx] = auth_stu

            if use_omni:
                act_mask_omni = auth_all & (mm_full[:, pre:] > 0.5) & alive_c[:, :, None] & hold_ok[:, None, None]
                if omni_wcl:
                    tr_all = torch.stack(orc_tr_l, dim=1)
                    exc_all = torch.stack(exc_ok_l, dim=1)
                    untrusted_opi = outer_pi_bm[:, None, :] & (~tr_all)
                    port_ok_wcl = tr_all | untrusted_opi
                    post_blind = torch.arange(pre, pre + t_ctrl, device=dev)[None, :, None] >= BLIND_START
                    known_wcl = art3_bm[:, None, :] | ((post_blind & exc_all) if unpaired else post_blind)
                    known_eff = known_wcl | (untrusted_opi if not unpaired else torch.zeros_like(untrusted_opi))
                    act_mask_wcl = (
                        act_mask_omni & torch.stack(clean_l, dim=1)[:, :, None] & known_eff
                        & port_ok_wcl & (~torch.stack(ucap_l, dim=1))
                    )
                    act_mask = torch.where(wcl_bm[:, None, :], act_mask_wcl, act_mask_omni)
                else:
                    act_mask = act_mask_omni
            elif use_priv_t:
                known = art3_bm[:, None, :] | (torch.arange(pre, pre + t_ctrl, device=dev)[None, :, None] >= BLIND_START)
                act_mask = (
                    auth_all & (mm_full[:, pre:] > 0.5) & alive_c[:, :, None]
                    & torch.stack(clean_l, dim=1)[:, :, None] & known & hold_ok[:, None, None]
                )
            else:
                if not is_box_v2:
                    if wcl_oracle and has_outer_pi:
                        ora_all = torch.where(outer_pi_bm[:, None, :], 0.35 * torch.tanh(ora_all / 0.35), ora_all)
                    if need_stu:
                        stu_cap_m = is_stu_u[:, None, None] & (~outer_pi_bm[:, None, :] if wcl_oracle else torch.ones((B, 1, M), device=dev, dtype=torch.bool))
                        ora_all = torch.where(stu_cap_m, 0.55 * torch.tanh(ora_all / 0.55), ora_all)
                known = art3_bm[:, None, :] | (torch.arange(pre, pre + t_ctrl, device=dev)[None, :, None] >= BLIND_START)
                if wcl_oracle and orc_tr_l:
                    tr_all = torch.stack(orc_tr_l, dim=1)
                    untrusted_opi = outer_pi_bm[:, None, :] & (~tr_all)
                    port_ok = tr_all | untrusted_opi
                    known_eff = known | (untrusted_opi if not unpaired else torch.zeros_like(untrusted_opi))
                else:
                    port_ok = ~outer_pi_bm[:, None, :]
                    known_eff = known
                act_mask = (
                    auth_all & (mm_full[:, pre:] > 0.5) & alive_c[:, :, None]
                    & torch.stack(clean_l, dim=1)[:, :, None] & known_eff
                    & port_ok & (~torch.stack(ucap_l, dim=1)) & hold_ok[:, None, None]
                )
            aux_targets = (
                {**{k: _to_cpu_pinned(torch.stack(v, dim=1).half(), pin_cpu) for k, v in aux_buf.items()},
                 **({"a_fut": _to_cpu_pinned(torch.stack(fut_l, dim=1).half(), pin_cpu)} if fut_l else {})}
                if need_aux else {}
            )
            rma_targets = (
                {k: _to_cpu_pinned(torch.stack(v, dim=1).half(), pin_cpu) for k, v in rma_buf.items()}
                if (need_rma and rma_buf["z_cv"]) else {}
            )
            traj = {k: _to_cpu_pinned(torch.stack(v, dim=1), pin_cpu) for k, v in seq_buf.items()}
            traj.update({
                "pre_steps": int(pre),
                "dir_known": _to_cpu_pinned(art3_bm, pin_cpu),
                "outer_pi_bm": _to_cpu_pinned(outer_pi_bm, pin_cpu),
                "oracle_a_can": _to_cpu_pinned(ora_all, pin_cpu),
                "action_mask": _to_cpu_pinned(act_mask, pin_cpu),
                "alive_ctrl": _to_cpu_pinned(alive_c, pin_cpu),
                "has_linear": _to_cpu_pinned((has_lin if has_lin is not None else torch.ones(B)), pin_cpu),
                "aux_targets": aux_targets,
                "rma_targets": rma_targets,
            })
            if aux_tr_l:
                traj["aux_trusted_mask"] = _to_cpu_pinned(torch.stack(aux_tr_l, dim=1), pin_cpu)
            traj["compact_ms"] = bool(ep_compact_ms)
            if n_segs > 1:
                attach_tbptt_init_states(
                    traj,
                    policy=self.policy,
                    seg_len=seg_len,
                    n_segs=n_segs,
                    compact_ms=bool(ep_compact_ms),
                    device=dev,
                    ac_type=self.ac_type,
                    use_bf16=self.use_bf16,
                    stu_seg_snaps=(stu_seg_snaps_p1 if need_stu else None),
                    stu_traj_rows=(stu_idx if need_stu else None),
                    stu_snap_indices=(torch.arange(int(stu_idx.numel()), device=dev, dtype=torch.long) if need_stu else None),
                    pin_cpu=pin_cpu,
                )
            op_cost_v = float(costs.mean().item())
            trip_rate_v = float(roll_trip.float().mean().item())
            sim_ticks_main = int(B * t_ctrl)
        pair_sim_ticks = 0
        if pair_snap is not None and pair_rng is not None:
            p_idx_dev = pair_snap.pair_idx
            batch_A_pair = (batch_orig if dual else batch).select_units(p_idx_dev.to(sim_dev))
            prior_A_pair = (prior_orig if dual else prior_b).index_select(0, p_idx_dev).detach().clone()
            g_src = gauge_orig if dual else gauge
            gauge_A_pair = g_src.select_units(p_idx_dev) if g_src is not None else None
            gpm_pair = _select_prior_disclosure_mask(gen_prior_mask_orig, p_idx_dev)
            pair_mask_fn = (
                (lambda o, _pb, _pm: apply_generalized_prior_mask(o, eff_prior_mode, mask=gpm_pair))
                if gpm_pair is not None
                else _mask_obs_by_prior
            )
            pair_main_cpu: Mapping[str, Any] = (
                {
                    k: (
                        torch.stack([t if int(t.shape[0]) == B_dual else t[0::2] for t in seq_buf[k][: pair_snap.k_fork]], dim=1).detach().cpu()
                        if pair_snap.k_fork > 0 else torch.empty((B_dual, 0))
                    )
                    for k in _SEQ_KEYS
                }
                if dual else traj
            )
            del batch, state, st_handoff, pol_st, obs_tr, priv_obs_tr, oracle, omni_wcl_oracle, aux_oracle, teacher_ctl
            del seq_buf, ora_l, fut_l, auth_l, alive_l, clean_l, ucap_l, cost_l, cost_pub_l, evt_l, aux_buf, rma_buf, costs, evt_t
            del ora_all, auth_all, act_mask, mm_full, alive_c, t_stu_buf, stu_clip_l
            pair_traj, pair_st = collect_paired_recovery_traj(
                policy=self.policy, m6_cfg=self.m6_cfg, batch_A=batch_A_pair, snap=pair_snap,
                main_traj_cpu=pair_main_cpu, prior_single=prior_A_pair, prior_mode=eff_prior_mode,
                gauge_single=gauge_A_pair, H_rec=pair_h_rec, oracle_horizon=int(cfg.oracle_horizon),
                guard_mode=cfg.guard_mode, calm=bool(quiet_ep), wcl_tanh_cap=wcl_tanh_cap,
                omni_wcl_whole_unit=bool(cfg.omni_wcl_whole_unit), id_ticks=int(cfg.paired_recovery_id_ticks),
                device=dev, ac_type=self.ac_type, use_bf16=self.use_bf16, rng=pair_rng,
                mask_obs_fn=pair_mask_fn,
            )
            if bool(pair_traj["pair_diff_mask"].any().item()):
                self.pair_ring.append(pair_traj)
                self._pair_fresh_this_step = True
            pair_sim_ticks = int(pair_st["sim_ticks"])
        if was_train:
            self.policy.train()
        return traj, {
            "domain": eff_domain, "family": eff_family, "prior_mode": eff_prior_mode,
            "op_cost": op_cost_v, "trip_rate": trip_rate_v,
            "tbh": float(tbh), "sim_ticks": sim_ticks_main + pair_sim_ticks,
            "t_env_s": float(t_env_s), "t_rollout_s": float(time.perf_counter() - t0_r),
            "p1_t_ctrl": int(t_ctrl),
            "p1_segments": int(n_segs),
            **dual_telemetry,
        }

    def phase1_update(self, lr_now: float, step: Optional[int] = None) -> dict[str, Any]:
        """Run `updates_per_iter` MuonAdamW steps with `forward_seq` from `t=0` (`warmup_len=0` ALWAYS)."""
        with _cuda_tf32_matmul_scope(enabled=(self.device.type == "cuda")):
            return self._phase1_update_impl(lr_now, step=step)

    def _phase1_update_impl(self, lr_now: float, *, step: Optional[int] = None) -> dict[str, Any]:
        cfg, dev = self.cfg, self.device
        step_i = int(step) if step is not None else (int(self.completed_step) + 1)
        p1_total = max(1, int(cfg.phase1_iters))
        aux_coef_now = _phase1_scheduled_coef(float(cfg.aux_coef), cfg.aux_coef_final, step_i, p1_total)
        sel_bce_coef_now = _phase1_scheduled_coef(float(cfg.sel_bce_coef), cfg.sel_bce_coef_final, step_i, p1_total)
        gs_every = int(cfg.grad_share_every)
        do_grad_share = (gs_every > 0) and (step_i == 1 or (step_i % gs_every == 0))
        use_aux = (self.aux_heads is not None) and (aux_coef_now > 0.0)
        use_sel_bce = bool(self.m6_cfg.selective_graph) and (sel_bce_coef_now > 0.0)
        use_rma = (self.rma_align_head is not None) and (float(cfg.rma_align_coef) > 0.0)
        self.policy.train()
        if self.aux_heads is not None:
            self.aux_heads.train()
        if self.rma_align_head is not None:
            self.rma_align_head.train()
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr_now) * float(pg.get("lr_mult", 1.0))

        t0 = time.perf_counter()
        n_upd = max(1, int(cfg.updates_per_iter))
        tot_a = pi_a = z_a = aux_a = sel_bce_a = rma_a = gn_a = agree_s = agree_n = pabs_s = tabs_s = 0.0
        mu_abs_max = 0.0
        aux_sgn_s_tot = aux_sgn_n_tot = 0.0
        sel_bg_s_tot = sel_bg_n_tot = 0.0
        sel_bce_hits = 0
        pair_diff_a = pair_sgn_s = pair_sgn_n = pair_zmae_s = pair_zmae_n = pair_obs_s = pair_obs_n = 0.0
        pair_hits = 0
        g_norm_pi_val: Optional[float] = None
        g_norm_aux_val: Optional[float] = None
        g_norm_sel_val: Optional[float] = None
        g_pi_share_val: Optional[float] = None
        pair_fresh = bool(self._pair_fresh_this_step)
        self._pair_fresh_this_step = False

        for u_i in range(n_upd):
            if len(self.pair_ring) > 0 and u_i == n_upd - 1:
                traj = self.pair_ring[-1] if (pair_fresh or len(self.pair_ring) == 1) else self._rng.choice(list(self.pair_ring))
            elif (cfg.phase1_dual_rollout or cfg.phase1_best_of_3) and (not bool(cfg.phase1_b3_balanced)):
                if u_i == 0 or len(self.recent_ring) == 1:
                    traj = self.recent_ring[-1]
                else:
                    ring_l = list(self.recent_ring)
                    w_fl = max(float(cfg.phase1_dual_w_min), 1e-6)
                    traj = self._rng.choices(
                        ring_l, weights=[max(w_fl, float(tr.get("regret_score", 1.0))) for tr in ring_l], k=1
                    )[0]
            else:
                traj = self.recent_ring[-1] if (u_i % 2 == 0 or len(self.recent_ring) == 1) else self._rng.choice(list(self.recent_ring))
            B, T, C, M, pre = (
                int(traj["cv_feat"].shape[0]), int(traj["cv_feat"].shape[1]), int(traj["cv_feat"].shape[2]),
                int(traj["mv_feat"].shape[2]), int(traj["pre_steps"]),
            )
            is_pair_traj = "pair_diff_mask" in traj
            if bool(self.m6_cfg.single_slot_mv):
                need_compact_chk = False
                batch_compact_ms = True
            else:
                need_compact_chk = bool(cfg.compact_ms) and ("compact_ms" not in traj)
                batch_compact_ms = (bool(traj["compact_ms"]) if ("compact_ms" in traj) else False) if bool(cfg.compact_ms) else False
            unit_w_all = traj.get("unit_w")
            surv_mask_all = traj.get("is_survival_win")
            has_surv_rows = (
                unit_w_all is not None
                and surv_mask_all is not None
                and bool(surv_mask_all.any().item())
            )
            if unit_w_all is not None:
                base_w_all = (
                    traj["action_mask"].float()
                    * torch.where(traj["dir_known"][:, None, :], 1.0, BLIND_WEIGHT)
                    * torch.where(traj["oracle_a_can"].abs() < 0.02, float(cfg.phase1_quiet_weight), 1.0)
                )
                am_sum_t = (base_w_all * unit_w_all[:, None, None]).sum()
                if has_surv_rows:
                    assert surv_mask_all is not None
                    is_surv_b = surv_mask_all.to(dtype=torch.bool)
                    base_w_safe = base_w_all * (~is_surv_b)[:, None, None].float()
                    safe_sum_t = (base_w_safe * unit_w_all[:, None, None]).sum()
                    if bool(cfg.phase1_b3_balanced):
                        am_denom = safe_sum_t.clamp_min(1.0).to(dev)
                    else:
                        am_denom = base_w_safe.sum().clamp_min(1.0).to(dev)
                    # Unweighted batch token denominator so survival scalar down-weights `unit_w <= cap`
                    # are applied AFTER normalization and NEVER cancel in `b3_balanced` mode.
                    surv_unw_denom = base_w_all.sum().clamp_min(1.0).to(dev)
                else:
                    if bool(cfg.phase1_b3_balanced):
                        am_denom = am_sum_t.clamp_min(1.0).to(dev)
                    else:
                        am_denom = base_w_all.sum().clamp_min(1.0).to(dev)
                    surv_unw_denom = am_denom
            else:
                am_sum_t = (
                    traj["action_mask"].float()
                    * torch.where(traj["oracle_a_can"].abs() < 0.02, float(cfg.phase1_quiet_weight), 1.0)
                ).sum()
                am_denom = am_sum_t.clamp_min(1.0).to(dev)
                surv_unw_denom = am_denom
            if need_compact_chk:
                bad_cmp_t = _bad_compact_ms_tensor(traj).to(device=am_sum_t.device, dtype=am_sum_t.dtype)
                am_sum_v, bad_cmp_v = torch.stack((am_sum_t, bad_cmp_t)).tolist()
                has_am = float(am_sum_v) > 1e-8
                batch_compact_ms = float(bad_cmp_v) < 0.5
            else:
                has_am = float(am_sum_t.item()) > 1e-8
            tbptt_init_states = traj.get("tbptt_init_states")
            tbptt_seg_len = int(traj.get("tbptt_seg_len", 0))
            t_ctrl_traj = T - pre
            if (
                (not is_pair_traj)
                and tbptt_init_states is not None
                and tbptt_seg_len > 0
                and len(tbptt_init_states) > 1
                and t_ctrl_traj > tbptt_seg_len
            ):
                tbptt_segs: list[tuple[int, int, int, int, int, Optional[Any]]] = []
                for seg_i_s, init_st_s in enumerate(tbptt_init_states):
                    c0_s = seg_i_s * tbptt_seg_len
                    if c0_s >= t_ctrl_traj:
                        break
                    c1_s = min(t_ctrl_traj, (seg_i_s + 1) * tbptt_seg_len)
                    if seg_i_s == 0:
                        s0_s, s1_s, pre_s_i = 0, pre + c1_s, pre
                    else:
                        s0_s, s1_s, pre_s_i = pre + c0_s, pre + c1_s, 0
                    tbptt_segs.append((s0_s, s1_s, c0_s, c1_s, pre_s_i, init_st_s))
                max_seg_seq_len = max(s1_s - s0_s for s0_s, s1_s, _, _, _, _ in tbptt_segs)
            else:
                tbptt_segs = [(0, T, 0, t_ctrl_traj, pre, None)]
                max_seg_seq_len = T
            if bool(cfg.shape_bucketing):
                c_eff, m_eff = resolve_shape_bucket(
                    C, M, buckets=DEFAULT_SHAPE_BUCKETS, compact_ms=batch_compact_ms
                )
            else:
                c_eff, m_eff = C, M
            use_gc = should_use_grad_ckpt(
                c_eff, m_eff, cfg, seq_len=max_seg_seq_len, m6_cfg=self.m6_cfg, compact_ms=batch_compact_ms
            )
            mb = max(
                1,
                min(
                    B,
                    resolve_micro_batch(
                        c_eff, cfg, n_mv=m_eff, seq_len=max_seg_seq_len, m6_cfg=self.m6_cfg,
                        use_grad_ckpt=use_gc, compact_ms=batch_compact_ms,
                    ),
                ),
            )
            if is_pair_traj:
                if mb < 2:
                    use_gc = True
                    mb = max(
                        2,
                        min(
                            B,
                            resolve_micro_batch(
                                c_eff, cfg, n_mv=m_eff, seq_len=max_seg_seq_len, m6_cfg=self.m6_cfg,
                                use_grad_ckpt=True, compact_ms=batch_compact_ms,
                            ),
                        ),
                    )
                mb = min(B, max(2, (mb // 2) * 2))
            if is_pair_traj:
                total_pd_s = traj["pair_diff_mask"].float().sum()
                has_pd = float(total_pd_s.item()) > 0.5
                pd_denom = total_pd_s.clamp_min(1.0).to(dev)
                pair_obs_s += float(total_pd_s.item())
                pair_obs_n += float(traj["action_mask"][0::2].float().sum().item())
            else:
                has_pd = False
                pd_denom = torch.ones((), device=dev, dtype=torch.float32)
            mb_aux = use_aux and bool(traj.get("aux_targets"))
            mb_sel_bce = use_sel_bce and bool(traj.get("aux_targets")) and ("keff" in traj["aux_targets"])
            mb_rma = use_rma and bool(traj.get("rma_targets"))
            self.optimizer.zero_grad(set_to_none=True)
            any_g = False
            z0 = torch.zeros((), device=dev, dtype=torch.float32)
            u_tot_t = z0.clone()
            u_pi_t = z0.clone()
            u_z_t = z0.clone()
            u_aux_t = z0.clone()
            u_sel_bce_t = z0.clone()
            u_rma_t = z0.clone()
            u_mu_max = z0.clone()
            u_agree_s = z0.clone()
            u_agree_n = z0.clone()
            u_pabs = z0.clone()
            u_tabs = z0.clone()
            u_aux_sgn_s = z0.clone()
            u_aux_sgn_n = z0.clone()
            u_sel_bg_s = z0.clone()
            u_sel_bg_n = z0.clone()
            u_pd_t = z0.clone()
            u_pd_sgn_s = z0.clone()
            u_pd_sgn_n = z0.clone()
            u_pd_zm_s = z0.clone()
            u_pd_zm_n = z0.clone()
            u_gpi_t = z0
            u_gaux_t = z0
            u_gsel_t = z0
            grad_share_measured_u = False
            for seg_i, (s0, s1, c0, c1, pre_s, init_st_cpu) in enumerate(tbptt_segs):
                seg_frac = float(c1 - c0) / float(max(1, t_ctrl_traj))
                t_rel_c = torch.arange(pre + c0, pre + c1, device=dev, dtype=torch.long) if (mb_aux or mb_sel_bce) else None
                for b0 in range(0, B, mb):
                    b1 = min(B, b0 + mb)
                    sl, w = slice(b0, b1), float(b1 - b0) / float(B)
                    w_seg = w * seg_frac
                    seq_in = tuple(traj[k][sl, s0:s1].to(dev, non_blocking=True) for k in _SEQ_KEYS)
                    pair_pr, cm, mm = seq_in[2], seq_in[3], seq_in[4]
                    ora = traj["oracle_a_can"][sl, c0:c1].to(dev, non_blocking=True)
                    am = traj["action_mask"][sl, c0:c1].to(dev, non_blocking=True)
                    alive_c = traj["alive_ctrl"][sl, c0:c1].to(dev, non_blocking=True)
                    hlin = traj["has_linear"][sl].to(dev, non_blocking=True)
                    init_st_mb: Optional[Any] = (
                        clone_policy_state_to_device(slice_policy_state(init_st_cpu, sl), dev, non_blocking=True)
                        if init_st_cpu is not None
                        else None
                    )

                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        if bool(cfg.shape_bucketing):
                            padded_mb = pad_m6_seq_inputs(
                                *seq_in,
                                buckets=DEFAULT_SHAPE_BUCKETS,
                                b_buckets=DEFAULT_BATCH_BUCKETS,
                                compact_ms=batch_compact_ms,
                            )
                            mb_spec = padded_mb.spec
                            init_st_p = (
                                pad_m6_state(init_st_mb, mb_spec, compact_ms=batch_compact_ms)
                                if init_st_mb is not None
                                else None
                            )
                            out_p = self._forward_seq_fn(
                                *padded_mb.as_args(), state=init_st_p, return_features=(mb_aux or mb_rma), return_aux=mb_sel_bce,
                                grad_ckpt=use_gc, compact_ms=batch_compact_ms,
                            )
                            ap_p = (
                                self.aux_heads(out_p["h_cv"][:, pre_s:], out_p["h_mv_phys"][:, pre_s:], out_p["e_cm_phys"][:, pre_s:])
                                if (mb_aux and self.aux_heads is not None) else None
                            )
                            out = unpad_m6_seq_outputs(out_p, mb_spec, unpad_state=False, compact_ms=batch_compact_ms)
                            ap = unpad_m6_aux_outputs(ap_p, mb_spec) if ap_p is not None else None
                        else:
                            out = self._forward_seq_fn(
                                *seq_in, state=init_st_mb, return_features=(mb_aux or mb_rma), return_aux=mb_sel_bce,
                                grad_ckpt=use_gc, compact_ms=batch_compact_ms,
                            )
                            ap = (
                                self.aux_heads(out["h_cv"][:, pre_s:], out["h_mv_phys"][:, pre_s:], out["e_cm_phys"][:, pre_s:])
                                if (mb_aux and self.aux_heads is not None) else None
                            )
                        a_can = out["a_can"][:, pre_s:].float()
                        mu_c = out["mu_phys"][:, pre_s:].float()

                    if mu_c.numel() > 0:
                        u_mu_max = torch.maximum(u_mu_max, mu_c.detach().abs().amax())
                    if has_am:
                        quiet_w = torch.where(ora.abs() < 0.02, float(cfg.phase1_quiet_weight), 1.0)
                        am_f = (
                            am.float()
                            * torch.where(traj["dir_known"][sl].to(dev, non_blocking=True)[:, None, :], 1.0, BLIND_WEIGHT)
                            * quiet_w
                        )
                        if unit_w_all is not None:
                            am_f = am_f * unit_w_all[sl].to(dev, dtype=torch.float32, non_blocking=True)[:, None, None]
                        pi_el = F.smooth_l1_loss(a_can, ora.float(), beta=0.03, reduction="none")
                        rail_el = 1e-2 * F.relu(mu_c.abs() - 1.65).square()
                        if has_surv_rows:
                            assert surv_mask_all is not None
                            is_surv_mb = surv_mask_all[sl].to(dev, dtype=torch.bool, non_blocking=True)[:, None, None]
                            am_f_safe = am_f * (~is_surv_mb).float()
                            am_f_surv = am_f * is_surv_mb.float()
                            l_pi = (pi_el * am_f_safe).sum() / am_denom + (pi_el * am_f_surv).sum() / surv_unw_denom
                            l_rail = (rail_el * am_f_safe).sum() / am_denom + (rail_el * am_f_surv).sum() / surv_unw_denom
                        else:
                            l_pi = (pi_el * am_f).sum() / am_denom
                            l_rail = (rail_el * am_f).sum() / am_denom
                        with torch.no_grad():
                            z_el = F.smooth_l1_loss(torch.zeros_like(ora), ora.float(), beta=0.03, reduction="none")
                            if has_surv_rows:
                                l_z = (z_el * am_f_safe).sum() / am_denom + (z_el * am_f_surv).sum() / surv_unw_denom
                            else:
                                l_z = (z_el * am_f).sum() / am_denom
                            big = am & (ora.abs() > 0.05)
                            u_agree_s = u_agree_s + (((a_can * ora) > 0) & big).sum().to(torch.float32)
                            u_agree_n = u_agree_n + big.sum().to(torch.float32)
                            u_pabs = u_pabs + (a_can.abs() * am_f).sum()
                            u_tabs = u_tabs + (ora.abs() * am_f).sum()
                    else:
                        l_pi = l_z = l_rail = z0

                    if is_pair_traj and has_pd:
                        da_stu = a_can[1::2] - a_can[0::2]
                        da_ora = ora[1::2].float() - ora[0::2].float()
                        pdm = traj["pair_diff_mask"][b0 // 2 : b1 // 2].to(dev, non_blocking=True)
                        dk_p = traj["dir_known"][sl][0::2].to(dev, non_blocking=True)
                        pdm_f = pdm.float() * torch.where(dk_p[:, None, :], 1.0, BLIND_WEIGHT)
                        l_pair_diff = (F.smooth_l1_loss(da_stu, da_ora, beta=0.03, reduction="none") * pdm_f).sum() / pd_denom
                        with torch.no_grad():
                            big_pd = pdm & (da_ora.abs() > 0.02)
                            zero_pd = pdm & (da_ora.abs() <= 0.02)
                            u_pd_sgn_s = u_pd_sgn_s + (((da_stu * da_ora) > 0) & big_pd).sum().to(torch.float32)
                            u_pd_sgn_n = u_pd_sgn_n + big_pd.sum().to(torch.float32)
                            u_pd_zm_s = u_pd_zm_s + ((da_stu - da_ora).abs() * zero_pd.float()).sum()
                            u_pd_zm_n = u_pd_zm_n + zero_pd.sum().to(torch.float32)
                    else:
                        l_pair_diff = z0

                    l_sel_bce = z0
                    l_aux = z0
                    need_aux_mm = (ap is not None) or (mb_sel_bce and "aux" in out)
                    if need_aux_mm:
                        assert t_rel_c is not None
                        aux_tr = traj.get("aux_trusted_mask")
                        if aux_tr is not None:
                            mm_aux = mm[:, pre_s:] * aux_tr[sl, c0:c1].to(dev, non_blocking=True).float()
                        else:
                            outer_pi = traj.get("outer_pi_bm")
                            mm_aux = mm[:, pre_s:] * (~outer_pi[sl].to(dev, non_blocking=True)[:, None, :]).float() if outer_pi is not None else mm[:, pre_s:]
                        if ap is not None:
                            aux_t = {k: v[sl, c0:c1].to(dev, dtype=torch.float32, non_blocking=True) for k, v in traj["aux_targets"].items()}
                            l_aux, ad = compute_aux_physics_loss(
                                ap, aux_t,
                                {"alive": alive_c, "cv_mask": cm[:, pre_s:], "mv_mask": mm_aux,
                                 "t_rel": t_rel_c,
                                 "is_unpub": ~(pair_pr[:, pre_s:, :, :, 1] > 0.5), "has_linear": hlin,
                                 "plan_mask": (traj["plan_mask"][sl, c0:c1].to(dev, non_blocking=True) if "plan_mask" in traj else am)},
                                plan_coef=0.8,
                                sprof_symlog=bool(cfg.aux_sprof_symlog),
                                return_metrics=False,
                            )
                            u_aux_sgn_s = u_aux_sgn_s + ad["unpub_sgn_acc_t"]
                            u_aux_sgn_n = u_aux_sgn_n + ad["unpub_sgn_has_t"]
                            keff_sel = aux_t["keff"]
                        else:
                            keff_sel = traj["aux_targets"]["keff"][sl, c0:c1].to(dev, dtype=torch.float32, non_blocking=True)
                        if mb_sel_bce and "aux" in out:
                            l_sel_bce, sel_d = compute_selective_edge_bce_loss(
                                out["aux"], keff_sel,
                                cv_mask=cm[:, pre_s:], mv_mask=mm_aux,
                                dual_mv=seq_in[6][:, pre_s:], s_sign=seq_in[5][:, pre_s:],
                                alive=alive_c, has_prior=pair_pr[:, pre_s:, :, :, 2],
                                t_rel=t_rel_c, pre=pre_s,
                                edge_gate_mode=self.m6_cfg.edge_gate_mode,
                                policy=(self.policy if bool(cfg.edge_log_n_margin) else None),
                                log_n_margin=bool(cfg.edge_log_n_margin),
                                log_n_margin_coef=float(cfg.edge_log_n_margin_coef),
                                return_metrics=False,
                            )
                            u_sel_bg_s = u_sel_bg_s + sel_d["sel_bg_frac_t"]
                            u_sel_bg_n = u_sel_bg_n + sel_d["sel_bg_has_t"]

                    if mb_rma and self.rma_align_head is not None:
                        rt = traj["rma_targets"]
                        l_rma = compute_rma_latent_align_loss(
                            self.rma_align_head,
                            out["h_cv"][:, pre_s:], out["h_mv_phys"][:, pre_s:], out["e_cm_phys"][:, pre_s:],
                            rt["z_cv"][sl, c0:c1], rt["z_mv"][sl, c0:c1], rt["z_edge"][sl, c0:c1],
                            cm[:, pre_s:], mm[:, pre_s:], alive_c,
                        )
                    else:
                        l_rma = z0

                    term_pi = l_pi + l_rail
                    term_aux = (aux_coef_now * w_seg * l_aux) if (ap is not None) else None
                    term_sel = (sel_bce_coef_now * w_seg * l_sel_bce) if (mb_sel_bce and "aux" in out) else None
                    loss_mb = (
                        term_pi
                        + (float(cfg.paired_recovery_diff_coef) * l_pair_diff if (is_pair_traj and has_pd and float(cfg.paired_recovery_diff_coef) > 0.0) else 0.0)
                        + (term_aux if term_aux is not None else 0.0)
                        + (term_sel if term_sel is not None else 0.0)
                        + (float(cfg.rma_align_coef) * w_seg * l_rma if (mb_rma and self.rma_align_head is not None) else 0.0)
                    )
                    if do_grad_share and u_i == 0 and seg_i == 0 and b0 == 0:
                        pol_params = [p for p in self.policy.parameters() if p.requires_grad]
                        u_gpi_t = _policy_term_grad_norm(term_pi, pol_params, device=dev)
                        u_gaux_t = _policy_term_grad_norm(term_aux, pol_params, device=dev)
                        u_gsel_t = _policy_term_grad_norm(term_sel, pol_params, device=dev)
                        grad_share_measured_u = True
                    if loss_mb.requires_grad:
                        loss_mb.backward()
                        any_g = True
                    u_tot_t = u_tot_t + loss_mb.detach()
                    u_pi_t = u_pi_t + l_pi.detach()
                    u_z_t = u_z_t + l_z.detach()
                    u_aux_t = u_aux_t + l_aux.detach() * w_seg
                    u_sel_bce_t = u_sel_bce_t + l_sel_bce.detach() * w_seg
                    u_rma_t = u_rma_t + l_rma.detach() * w_seg
                    u_pd_t = u_pd_t + l_pair_diff.detach()

            (
                u_tot, u_pi, u_z, u_aux, u_sel_bce, u_rma, u_pd,
                u_mu_max_v, u_ag_s, u_ag_n, u_pabs_v, u_tabs_v,
                u_asgn_s, u_asgn_n, u_sbg_s, u_sbg_n,
                u_pds_s, u_pds_n, u_pdz_s, u_pdz_n,
                u_gpi, u_gaux, u_gsel,
            ) = torch.stack((
                u_tot_t, u_pi_t, u_z_t, u_aux_t, u_sel_bce_t, u_rma_t, u_pd_t,
                u_mu_max, u_agree_s, u_agree_n, u_pabs, u_tabs,
                u_aux_sgn_s, u_aux_sgn_n, u_sel_bg_s, u_sel_bg_n,
                u_pd_sgn_s, u_pd_sgn_n, u_pd_zm_s, u_pd_zm_n,
                u_gpi_t, u_gaux_t, u_gsel_t,
            )).tolist()
            if grad_share_measured_u:
                g_norm_pi_val = float(u_gpi)
                g_norm_aux_val = float(u_gaux)
                g_norm_sel_val = float(u_gsel)
                g_pi_share_val = g_norm_pi_val / (g_norm_pi_val + g_norm_aux_val + g_norm_sel_val + 1e-12)
            mu_abs_max = max(mu_abs_max, u_mu_max_v)
            agree_s += u_ag_s; agree_n += u_ag_n
            pabs_s += u_pabs_v; tabs_s += u_tabs_v
            aux_sgn_s_tot += u_asgn_s; aux_sgn_n_tot += u_asgn_n
            sel_bg_s_tot += u_sbg_s; sel_bg_n_tot += u_sbg_n
            if is_pair_traj:
                pair_diff_a += u_pd
                pair_sgn_s += u_pds_s; pair_sgn_n += u_pds_n
                pair_zmae_s += u_pdz_s; pair_zmae_n += u_pdz_n
                pair_hits += 1

            gn = 0.0
            if any_g:
                gn = _clip_m6_grads(self.optimizer, float(cfg.grad_clip))
                if math.isfinite(gn) and gn > 0.0 and math.isfinite(u_tot):
                    if isinstance(self.optimizer, MuonAdamW):
                        self.optimizer.step(skip_finite_check=True)
                    else:
                        self.optimizer.step()
                    _update_ema(self.ema_policy, self.policy, float(cfg.ema_tau))
            self.optimizer.zero_grad(set_to_none=True)
            tot_a += u_tot; pi_a += u_pi; z_a += u_z; aux_a += u_aux; rma_a += u_rma; gn_a += gn
            if mb_sel_bce:
                sel_bce_a += u_sel_bce
                sel_bce_hits += 1

        d = float(n_upd)
        return {
            "loss_total": tot_a / d, "loss_pi": pi_a / d, "loss_aux": aux_a / d, "loss_rma": rma_a / d,
            "sel_bce": (sel_bce_a / float(sel_bce_hits)) if sel_bce_hits > 0 else None,
            "sel_bg_frac": (sel_bg_s_tot / sel_bg_n_tot) if sel_bg_n_tot > 0.5 else None,
            "loss_pair_diff": (pair_diff_a / float(pair_hits)) if pair_hits > 0 else None,
            "pair_diff_sign_agree": (pair_sgn_s / pair_sgn_n) if pair_sgn_n > 0.5 else None,
            "pair_diff_zero_mae": (pair_zmae_s / pair_zmae_n) if pair_zmae_n > 0.5 else None,
            "pair_diff_obs_frac": (pair_obs_s / pair_obs_n) if pair_obs_n > 0.5 else None,
            "mu_abs_max": float(mu_abs_max),
            "pi_over_z": (pi_a / max(z_a, 1e-8)) if z_a > 1e-8 else None,
            "sign_agree": (agree_s / agree_n) if agree_n > 0.0 else None,
            "amp_ratio": (pabs_s / max(tabs_s, 1e-8)) if tabs_s > 1e-8 else 0.0,
            "aux_sign_acc": (aux_sgn_s_tot / aux_sgn_n_tot) if aux_sgn_n_tot > 0.5 else None,
            "aux_coef_now": float(aux_coef_now),
            "sel_bce_coef_now": float(sel_bce_coef_now),
            "g_norm_pi": g_norm_pi_val,
            "g_norm_aux": g_norm_aux_val,
            "g_norm_sel": g_norm_sel_val,
            "g_pi_share": g_pi_share_val,
            "grad_norm": gn_a / d, "kl_ema": 0.0, "t_update_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------
    # Phase 2: 100% Teacher-Free, Aux-Free Cloned-Fork-Tree RLOO
    # ------------------------------------------------------------------
    @torch.no_grad()
    def phase2_collect(
        self, p2_idx: int, prefetcher: Optional[SearchBatchPrefetcher] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.aux_heads is None and self.anchor_policy is not None
        cfg, dev, G, H = self.cfg, self.device, int(self.cfg.phase2_groups), int(self.cfg.phase2_horizon)
        tail_H = resolve_phase2_tail_horizon(p2_idx, cfg)
        fork_shift = resolve_phase2_fork_shift(p2_idx, tail_H, cfg)
        fp64 = dev.type == "cpu"
        was_train = self.policy.training
        self.policy.eval()

        t0 = time.perf_counter()
        tkt = self.phase2_ticket_sampler(p2_idx, cfg)
        k0 = int(tkt.prehistory_steps)
        k_fork, tail_eff = k0 + fork_shift, tail_H - fork_shift
        tkt_b = SearchTicket(**{**asdict(tkt), "prehistory_steps": 0})
        batch, state, _ = (
            prefetcher.get(tkt_b, device=dev, steps=k0 + H + tail_H)
            if (prefetcher is not None and self.batch_builder is build_batch_for_search_ticket)
            else self.batch_builder(tkt_b, steps=k0 + H + tail_H, device=dev)
        )
        t_env_s, t0_r = time.perf_counter() - t0, time.perf_counter()
        sim_dev, B_u, C, M, unpaired = batch.device, int(batch.n), int(batch.ncv), int(batch.nmv), (tkt.prior_mode == "none")
        obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired)
        prior_b = _build_training_prior(obs0, prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
        p2_compact_ms = (
            True
            if bool(self.m6_cfg.single_slot_mv)
            else _can_use_compact_ms_from_obs(_mask_obs_by_prior(obs0, prior_b, tkt.prior_mode), enabled=bool(cfg.compact_ms))
        )
        outer_pi_u = compute_outer_pi_sp_mask(batch, device=dev)
        outer_pi_bm = outer_pi_u.repeat_interleave(G, dim=0)
        teacher_w = phase2_teacher_weight(
            p2_idx, int(cfg.phase2_iters), float(cfg.phase2_teacher_anneal_from), float(cfg.phase2_teacher_anneal_to)
        )
        use_teacher = (float(cfg.phase2_teacher_anneal_to) > 0.0) and (teacher_w > 0.0)

        gen = torch.Generator(device="cpu").manual_seed(((int(cfg.seed) * 1000003) ^ (int(p2_idx) * 104729) ^ 0x524C4F4F) & 0x7FFFFFFF)
        gauge = sample_gauge_aug(
            B_u, C, M, prob=(float(cfg.gauge_aug_prob) if cfg.gauge_invariance_aug else 0.0),
            seed=((int(cfg.seed) * 1000003) ^ (int(p2_idx) * 31337) ^ 0x47503252), device=dev,
        )
        use_warm_nat = (k0 > 0) and (str(tkt.prehistory_mode) == "warm_natural")
        use_quiet_calm = (k0 > 0) and (str(tkt.prehistory_mode) == "quiet_calm")
        warm_gen_p2: Optional[WarmHistoryGenerator] = (
            WarmHistoryGenerator(
                B_u, M, steps=k0,
                seed=int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item()),
                quiet_mask=bool(tkt.quiet), device=dev,
            )
            if use_warm_nat else None
        )
        if use_warm_nat or use_quiet_calm:
            ext_pre_u = torch.ones(B_u, device=dev, dtype=torch.bool)
        else:
            ext_pre_u = (torch.rand(B_u, generator=gen) < 0.5).to(dev) if unpaired else torch.zeros(B_u, device=dev, dtype=torch.bool)
        pi_int = torch.zeros((B_u, M), device=dev, dtype=torch.float32)

        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space
        is_box_v2 = act_s == "box_v2"
        need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
        obs_tr: Optional[M6ObsTracker] = None
        pol_st: Optional[M6State] = None
        pre_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}

        for k in range(k_fork):
            obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
            obs_k_m = _mask_obs_by_prior(obs_k, prior_b, tkt.prior_mode)
            obs_k_aug = apply_gauge_to_obs(obs_k_m, gauge)
            feats = extract_m6_step_features(
                obs_k_aug, obs_tr, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            obs_tr = feats[7]
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                pre_buf[k_nm].append(ft)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                op = self.policy.step(*feats[:7], pol_st, inplace_state=True, compact_ms=p2_compact_ms)
            pol_st = op["state"]
            alive_k = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            if is_box_v2:
                db_k = op["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_sim_k = box_v2_to_slew_action(db_k, obs_k, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                is_ext_k = ext_pre_u if (k < k0 and bool(ext_pre_u.any().item())) else None
                if is_ext_k is not None:
                    if use_quiet_calm:
                        a_ext = torch.zeros((B_u, M), device=dev, dtype=torch.float32)
                    elif warm_gen_p2 is not None:
                        a_ext = warm_gen_p2.act(obs_k_m, k)
                    else:
                        a_ext, pi_int = _incumbent_prehistory_action(obs_k, mode="prbs", k=k, b=B_u, m=M, gen=gen, pi_int=pi_int, device=dev)
                    a_sim_k = torch.where(is_ext_k[:, None], a_ext, a_sim_k)
                auth_k, clip_k = compute_public_write_auth_and_clip(obs_k, a_sim_k, device=dev, unbatched=False, use_fp64=fp64)
                exec_k = clip_k * alive_k
                du_req_box_pol = clip_delta_box_to_bounds(db_k, obs_k, auth_k & (alive_k > 0.5), device=dev, dtype=torch.float32)
                if is_ext_k is not None:
                    du_req_box_ext = slew_action_to_box_v2(exec_k, obs_k, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    du_req_box_k = torch.where(is_ext_k[:, None], du_req_box_ext, du_req_box_pol)
                else:
                    du_req_box_k = du_req_box_pol
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_k, gauge), prev_du_req_box=du_req_box_k)
            else:
                a_raw = op["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                if k < k0 and bool(ext_pre_u.any().item()):
                    if use_quiet_calm:
                        a_ext = torch.zeros((B_u, M), device=dev, dtype=torch.float32)
                    elif warm_gen_p2 is not None:
                        a_ext = warm_gen_p2.act(obs_k_m, k)
                    else:
                        a_ext, pi_int = _incumbent_prehistory_action(obs_k, mode="prbs", k=k, b=B_u, m=M, gen=gen, pi_int=pi_int, device=dev)
                    a_raw = torch.where(ext_pre_u[:, None], sim_action_to_gauge(a_ext, gauge), a_raw)
                _, clip_k = compute_public_write_auth_and_clip((obs_k_aug if gauge is not None else obs_k), a_raw, device=dev, unbatched=False, use_fp64=fp64)
                exec_k_g = clip_k * alive_k
                exec_k = (gauge_action_to_sim(exec_k_g, gauge) * alive_k) if gauge is not None else exec_k_g
                if need_box_tr:
                    du_req_box_k = slew_action_to_box_v2(exec_k_g, (obs_k_aug if gauge is not None else obs_k), use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    obs_tr = obs_tr.with_prev_act(exec_k_g, prev_du_req_box=du_req_box_k)
                else:
                    obs_tr = obs_tr.with_prev_act(exec_k_g)
            state, _ = hflash_step(batch, state, exec_k.to(sim_dev, batch.dtype), k, guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True)

        # Clone into `G` identical CRN forks via select_units + clone_expand_state!
        rep_idx = torch.arange(B_u, device=sim_dev, dtype=torch.long).repeat_interleave(G)
        batch_g, state_g = batch.select_units(rep_idx), state.select_units(rep_idx)
        pol_st_g = M6Policy.clone_expand_state(pol_st, G) if pol_st is not None else None
        pol_st = None
        obs_tr_g, prior_g = _expand_obs_tracker(obs_tr, G), prior_b.repeat_interleave(G, dim=0)
        gauge_g = gauge.repeat_interleave(G) if gauge is not None else None

        bg = B_u * G
        art3_g: Optional[torch.Tensor] = None
        oracle: Optional[AdaptiveCausalOracleM2] = None
        if use_teacher:
            art3_g = compute_art3_identifiable_mask(prior_b, teacher_kind="oracle_m2", prior_mode=tkt.prior_mode, device=dev).repeat_interleave(G, dim=0)
            oracle = AdaptiveCausalOracleM2(horizon=int(cfg.oracle_horizon), replan_every=1, fast_linear_kernels=True)
            oracle.reset(batch_g)

        eps_all = torch.randn((H, bg, M), generator=gen, dtype=torch.float32).to(dev)
        burst_W, burst_c = min(H, max(0, int(cfg.phase2_amp_burst_steps))), float(cfg.phase2_amp_burst_corr)
        s_burst = _sample_phase2_amp_burst(B_u, G, gen).to(dev) if (burst_W > 0 and burst_c > 0.0) else None
        burst_cz_bg, burst_s = (burst_c * s_burst.reshape(bg, 1), math.sqrt(max(0.0, 1.0 - burst_c * burst_c))) if s_burst is not None else (None, 1.0)
        use_anchor, exp_W = bool(cfg.phase2_anchor_fork), min(H, max(0, int(cfg.phase2_explore_window)))
        use_stoch_mask = use_anchor or (exp_W > 0)
        stoch_fork_g = ((torch.arange(bg, device=dev) % G) != 0) if use_anchor else torch.ones(bg, device=dev, dtype=torch.bool)
        w_start_u = torch.randint(0, H - exp_W + 1, (B_u,), generator=gen).to(dev) if exp_W > 0 else None
        w_start_bg = w_start_u.repeat_interleave(G) if w_start_u is not None else None
        w_end_bg = (w_start_bg + exp_W) if w_start_bg is not None else None
        h_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
        ur_l, lp_l, am_l, al_l, c_l, ex_l, ora_l, bcm_l, bdir_l, st_l = [], [], [], [], [], [], [], [], [], []
        std_sum, trip_g = 0.0, torch.zeros(bg, device=dev, dtype=torch.bool)

        for t_i in range(H):
            k_abs = k_fork + t_i
            obs_t = hflash_observe(batch_g, state_g, k_abs, units="normalized", unpaired=unpaired)
            obs_t_aug = apply_gauge_to_obs(_mask_obs_by_prior(obs_t, prior_g, tkt.prior_mode), gauge_g)
            feats = extract_m6_step_features(
                obs_t_aug, obs_tr_g, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            mm, s_sign, obs_tr_g = feats[4], feats[5], feats[7]
            for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
                h_buf[k_nm].append(ft)
            alive_pre = (~(state_g.fail | state_g.tripped)).to(device=dev, dtype=torch.bool)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                og = self.policy.step(*feats[:7], pol_st_g, inplace_state=True, compact_ms=p2_compact_ms)
            pol_st_g = og["state"]
            mu_t = og["mu_phys"].float()
            sig_t = _phase2_std(og["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max)
            std_sum += float(sig_t.mean().item())
            if burst_cz_bg is not None and t_i < burst_W:
                dir_t = torch.where(mu_t.abs() > 1e-3, mu_t.sign(), torch.zeros_like(mu_t)).to(torch.int8)
                bdir_l.append(dir_t)
                mu_lp, sig_lp = _phase2_burst_cond_params(mu_t, sig_t, burst_cz_bg, dir_t, burst_s)
            else:
                mu_lp, sig_lp = mu_t, sig_t
            u_raw = (mu_lp + sig_lp * eps_all[t_i]).clamp(-6.0, 6.0)
            if use_stoch_mask:
                stoch_t = (stoch_fork_g & (t_i >= w_start_bg) & (t_i < w_end_bg)) if (w_start_bg is not None and w_end_bg is not None) else stoch_fork_g
                u_raw = torch.where(stoch_t[:, None], u_raw, mu_t.clamp(-6.0, 6.0))
                st_l.append(stoch_t)
            if is_box_v2:
                b_lin, b_cub = self._box_v2_coeffs()
                y_can = torch.tanh(u_raw) * mm
                db_pub = (
                    y_to_box_v2(y_can, linear=b_lin, cubic=b_cub) * s_sign
                ).nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_sim_in = box_v2_to_slew_action(db_pub, obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                auth_t, clip_t = compute_public_write_auth_and_clip(obs_t, a_sim_in, device=dev, unbatched=False, use_fp64=fp64)
                act_m = auth_t & (mm > 0.5) & alive_pre[:, None]
                am_f = act_m.float()
                lp_old = (_squashed_gaussian_log_prob(u_raw, mu_lp, sig_lp) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                exec_t = clip_t * alive_pre[:, None].float()
                exec_t_g = sim_action_to_gauge(exec_t, gauge_g)
                du_req_box_t = clip_delta_box_to_bounds(db_pub, obs_t, auth_t & alive_pre[:, None], device=dev, dtype=torch.float32)
            else:
                a_pub = (torch.tanh(u_raw) * mm * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                auth_t, clip_t = compute_public_write_auth_and_clip((obs_t_aug if gauge_g is not None else obs_t), a_pub, device=dev, unbatched=False, use_fp64=fp64)
                act_m = auth_t & (mm > 0.5) & alive_pre[:, None]
                am_f = act_m.float()
                lp_old = (_squashed_gaussian_log_prob(u_raw, mu_lp, sig_lp) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                exec_t_g = clip_t * alive_pre[:, None].float()
                exec_t = (gauge_action_to_sim(exec_t_g, gauge_g) * alive_pre[:, None].float()) if gauge_g is not None else exec_t_g
                du_req_box_t = (
                    slew_action_to_box_v2(exec_t_g, (obs_t_aug if gauge_g is not None else obs_t), use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    if need_box_tr else None
                )
            if oracle is not None and art3_g is not None:
                obs_clean_t = compute_obs_clean_mask(batch_g, state_g, obs_t, k_abs, teacher_kind="oracle_m2", device=dev)
                if batch_g.cap is not None:
                    cu_p = (batch_g.cap.active_at(k_abs) & (~oracle._observable_cap_mask(batch_g, state_g, k_abs))).to(torch.float32)
                    cap_unobs_t = ((permute_action(cu_p, batch_g.mv_perm) > 0.5) if batch_g.mv_perm is not None else (cu_p > 0.5)).to(dev)
                else:
                    cap_unobs_t = torch.zeros((bg, M), device=dev, dtype=torch.bool)
                mv_conf_raw = obs_t.get("mv_confirmed")
                mv_conf_t = (
                    (mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor)
                    else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)
                ) if mv_conf_raw is not None else torch.ones((bg, M), device=dev, dtype=torch.bool)
                known_t = torch.ones_like(art3_g) if k_abs >= BLIND_START else art3_g
                bc_m_t = act_m & obs_clean_t[:, None] & known_t & mv_conf_t & (~outer_pi_bm) & (~cap_unobs_t)
                if (unpaired and k_abs < BLIND_START) or (not bool(bc_m_t.any().item())):
                    a_o_can = torch.zeros((bg, M), device=dev, dtype=torch.float32)
                else:
                    mm_oracle = mm * mv_conf_t.float() * (~outer_pi_bm).float()
                    a_oc_r, _ = oracle.query(batch_g, state_g, k_abs, s_sign, mm_oracle)
                    a_pub_r = (a_oc_r.to(dev) * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(outer_pi_bm, 0.0)
                    _, a_o_pub = compute_public_write_auth_and_clip(obs_t, a_pub_r, device=dev, unbatched=False, use_fp64=fp64)
                    a_o_can = (a_o_pub.masked_fill(outer_pi_bm, 0.0) * s_sign * mm).clamp(-1.0, 1.0)
                if is_box_v2:
                    b_lin, b_cub = self._box_v2_coeffs()
                    ora_l.append(
                        _slew_to_box_v2_y_target(
                            a_o_can, obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev,
                            linear=b_lin, cubic=b_cub,
                        )
                    )
                else:
                    ora_l.append(sim_action_to_gauge(a_o_can, gauge_g))
                bcm_l.append(bc_m_t)
            if du_req_box_t is not None:
                obs_tr_g = obs_tr_g.with_prev_act(exec_t_g, prev_du_req_box=du_req_box_t)
            else:
                obs_tr_g = obs_tr_g.with_prev_act(exec_t_g)
            state_g, os_t = hflash_step(batch_g, state_g, exec_t.to(sim_dev, batch.dtype), k_abs, guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True)
            ct, evt = _step_cost(os_t, dev, extra_dead=~alive_pre)
            trip_g = trip_g | evt
            ur_l.append(u_raw); lp_l.append(lp_old); am_l.append(act_m); al_l.append(alive_pre); c_l.append(ct); ex_l.append(exec_t)

        tc_l, tal_l = [], []
        for t_tail in range(tail_eff):
            k_abs = k_fork + H + t_tail
            obs_t = hflash_observe(batch_g, state_g, k_abs, units="normalized", unpaired=unpaired)
            obs_t_aug = apply_gauge_to_obs(_mask_obs_by_prior(obs_t, prior_g, tkt.prior_mode), gauge_g)
            feats = extract_m6_step_features(
                obs_t_aug, obs_tr_g, units="normalized",
                use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
            )
            obs_tr_g = feats[7]
            alive_t = (~(state_g.fail | state_g.tripped)).to(device=dev, dtype=torch.bool)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                og = self.policy.step(*feats[:7], pol_st_g, inplace_state=True, compact_ms=p2_compact_ms)
            pol_st_g = og["state"]
            if is_box_v2:
                db_pub = og["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_sim_in = box_v2_to_slew_action(db_pub, obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                auth_t, clip_t = compute_public_write_auth_and_clip(obs_t, a_sim_in, device=dev, unbatched=False, use_fp64=fp64)
                exec_t = clip_t * alive_t[:, None].float()
                du_req_box_t = clip_delta_box_to_bounds(db_pub, obs_t, auth_t & alive_t[:, None], device=dev, dtype=torch.float32)
                obs_tr_g = obs_tr_g.with_prev_act(sim_action_to_gauge(exec_t, gauge_g), prev_du_req_box=du_req_box_t)
            else:
                a_pub = og["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                _, clip_t = compute_public_write_auth_and_clip((obs_t_aug if gauge_g is not None else obs_t), a_pub, device=dev, unbatched=False, use_fp64=fp64)
                exec_t_g = clip_t * alive_t[:, None].float()
                exec_t = (gauge_action_to_sim(exec_t_g, gauge_g) * alive_t[:, None].float()) if gauge_g is not None else exec_t_g
                if need_box_tr:
                    du_req_box_t = slew_action_to_box_v2(exec_t_g, (obs_t_aug if gauge_g is not None else obs_t), use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    obs_tr_g = obs_tr_g.with_prev_act(exec_t_g, prev_du_req_box=du_req_box_t)
                else:
                    obs_tr_g = obs_tr_g.with_prev_act(exec_t_g)
            state_g, os_t = hflash_step(batch_g, state_g, exec_t.to(sim_dev, batch.dtype), k_abs, guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True)
            ct, evt = _step_cost(os_t, dev, extra_dead=~alive_t)
            trip_g = trip_g | evt
            tc_l.append(ct); tal_l.append(alive_t)

        costs, alive_seq, act_seq = torch.stack(c_l, dim=1), torch.stack(al_l, dim=1), torch.stack(am_l, dim=1)
        stoch_seq = torch.stack(st_l, dim=1) if use_stoch_mask else None
        tail_costs = torch.stack(tc_l, dim=1) if tc_l else None
        adv_fn = _compute_anchor_returns_and_advantages if use_anchor else _compute_rloo_returns_and_advantages
        if tail_costs is not None:
            ret_full, adv_full = adv_fn(
                torch.cat((costs, tail_costs), dim=1), torch.cat((alive_seq, torch.stack(tal_l, dim=1)), dim=1), G, float(cfg.phase2_gamma)
            )
            ret_seq, adv_seq = ret_full[:, :H], adv_full[:, :H]
            ret_h0 = -(costs.float() * (float(cfg.phase2_gamma) ** torch.arange(H, device=dev, dtype=torch.float32))[None, :]).sum(dim=1)
            tail_rank_flip_rate: Optional[float] = float((ret_h0.reshape(B_u, G).argmax(dim=1) != ret_seq[:, 0].reshape(B_u, G).argmax(dim=1)).float().mean().item())
        else:
            ret_seq, adv_seq = adv_fn(costs, alive_seq, G, float(cfg.phase2_gamma))
            tail_rank_flip_rate = None
        if use_anchor:
            r_start = (
                ret_seq.reshape(B_u, G, H)[torch.arange(B_u, device=dev), :, w_start_u]
                if w_start_u is not None else ret_seq.reshape(B_u, G, H)[:, :, 0]
            )
            r_beat = r_start[:, 1:] > r_start[:, :1]
            anchor_beat_rate: Optional[float] = float(r_beat.float().mean().item())
            anchor_any_beat_rate: Optional[float] = float(r_beat.any(dim=1).float().mean().item())
            anchor_op_cost: Optional[float] = float(costs.reshape(B_u, G, H)[:, 0, :].mean().item())
        else:
            anchor_beat_rate = anchor_any_beat_rate = anchor_op_cost = None
        amp_burst_ret_corr: Optional[float] = None
        amp_burst_restrain_win_rate: Optional[float] = None
        if s_burst is not None:
            r0_g = ret_seq[:, 0].reshape(B_u, G)
            sc, rc = s_burst - s_burst.mean(dim=1, keepdim=True), r0_g - r0_g.mean(dim=1, keepdim=True)
            den = sc.norm(dim=1) * rc.norm(dim=1)
            v_c = den > 1e-12
            amp_burst_ret_corr = float(((sc * rc).sum(dim=1)[v_c] / den[v_c]).clamp(-1.0, 1.0).mean().item()) if bool(v_c.any().item()) else 0.0
            amp_burst_restrain_win_rate = float((s_burst.gather(1, r0_g.argmax(dim=1, keepdim=True)) < 0.0).float().mean().item())
        ex_g, am_g = torch.stack(ex_l, dim=1).reshape(B_u, G, H, M), act_seq.reshape(B_u, G, H, M)
        am_gf = am_g.float()
        cnt_g = am_gf.sum(dim=1).clamp_min(1.0)
        mean_g = (ex_g * am_gf).sum(dim=1, keepdim=True) / cnt_g[:, None]
        var_g = ((ex_g - mean_g).square() * am_gf).sum(dim=1) / cnt_g
        opi_w_m = outer_pi_u[:, None, :] & (am_g.sum(dim=1) >= 2)
        opi_active_ports = int((opi_w_m & (var_g > 1e-12)).any(dim=1).sum().item())
        opi_act_spread = float(var_g[opi_w_m].clamp_min(0.0).sqrt().mean().item()) if bool(opi_w_m.any().item()) else None
        ret_g, al_g = ret_seq.reshape(B_u, G, H), alive_seq.reshape(B_u, G, H)
        al_gf = al_g.float()
        al_cnt = al_gf.sum(dim=1).clamp_min(1.0)
        ret_mean = (ret_g * al_gf).sum(dim=1, keepdim=True) / al_cnt[:, None]
        ret_grp_std = (((ret_g - ret_mean).square() * al_gf).sum(dim=1) / al_cnt).clamp_min(0.0).sqrt()
        ret_valid, has_opi_u = (al_g.sum(dim=1) >= 2), outer_pi_u.any(dim=-1)
        m_ret_opi, m_ret_non = ret_valid & has_opi_u[:, None], ret_valid & (~has_opi_u[:, None])
        opi_raw_ret_std = (float(ret_grp_std[m_ret_opi].mean().item()) if bool(m_ret_opi.any().item()) else 0.0) if bool(has_opi_u.any().item()) else None
        non_opi_raw_ret_std = (float(ret_grp_std[m_ret_non].mean().item()) if bool(m_ret_non.any().item()) else 0.0) if bool((~has_opi_u).any().item()) else None
        rollout: dict[str, Any] = {
            "B_u": B_u, "G": G, "k0": k_fork, "teacher_w": float(teacher_w),
            "compact_ms": bool(p2_compact_ms),
            "quiet": bool(tkt.quiet),
            "outer_pi_bm": outer_pi_bm.detach().cpu(),
            "prefix": ({k: torch.stack(v, dim=1).detach().cpu() for k, v in pre_buf.items()} if k_fork > 0 else None),
            **{k: torch.stack(v, dim=1).detach().cpu() for k, v in h_buf.items()},
            "u_raw": torch.stack(ur_l, dim=1).detach().cpu(), "lp_old": torch.stack(lp_l, dim=1).detach().cpu(),
            "act_mask": act_seq.detach().cpu(), "alive_pre": alive_seq.detach().cpu(),
            "adv": adv_seq.detach().cpu(),
        }
        if stoch_seq is not None:
            rollout["stoch_mask"] = stoch_seq.detach().cpu()
        if s_burst is not None:
            rollout.update(burst_z=s_burst.reshape(bg).detach().cpu(), burst_dir=torch.stack(bdir_l, dim=1).to(torch.int8).detach().cpu(), burst_c=float(burst_c))
        if oracle is not None and art3_g is not None:
            rollout.update({
                "oracle_a_can": torch.stack(ora_l, dim=1).detach().cpu(),
                "bc_mask": torch.stack(bcm_l, dim=1).detach().cpu(),
                "dir_known": art3_g.detach().cpu(),
            })
        if was_train:
            self.policy.train()
        v_adv = adv_seq[alive_seq & stoch_seq] if stoch_seq is not None else adv_seq[alive_seq]
        return rollout, {
            "domain": str(tkt.domain), "family": str(tkt.family), "prior_mode": str(tkt.prior_mode),
            "op_cost": float(costs.mean().item()), "tail_horizon": int(tail_eff), "fork_shift": int(fork_shift), "tail_cost": (float(tail_costs.mean().item()) if tail_costs is not None else None),
            "tail_rank_flip_rate": tail_rank_flip_rate,
            "amp_burst_ret_corr": amp_burst_ret_corr, "amp_burst_restrain_win_rate": amp_burst_restrain_win_rate,
            "anchor_beat_rate": anchor_beat_rate, "anchor_any_beat_rate": anchor_any_beat_rate, "anchor_op_cost": anchor_op_cost,
            "trip_rate": float(trip_g.float().mean().item()),
            "adv_std": float(v_adv.std().item()) if v_adv.numel() > 1 else 0.0,
            "outer_pi_active_ports": opi_active_ports, "outer_pi_action_spread": opi_act_spread,
            "outer_pi_raw_ret_std": opi_raw_ret_std, "non_outer_pi_raw_ret_std": non_opi_raw_ret_std,
            "teacher_w": float(teacher_w),
            "mean_std": std_sum / float(max(1, H)), "sim_ticks": int(bg * (H + tail_eff) + B_u * fork_shift),
            "t_env_s": float(t_env_s), "t_rollout_s": float(time.perf_counter() - t0_r),
        }

    def phase2_update(self, rollout: dict[str, Any], lr_now: float, teacher_w: Optional[float] = None) -> dict[str, Any]:
        """Chunked PPO-clipped update on horizon `k0..k0+H-1` with per-port anchor KL & optional BC anneal."""
        with _cuda_tf32_matmul_scope(enabled=(self.device.type == "cuda")):
            return M6Trainer._phase2_update_impl(self, rollout, lr_now, teacher_w)

    def _phase2_update_impl(self, rollout: dict[str, Any], lr_now: float, teacher_w: Optional[float] = None) -> dict[str, Any]:
        assert self.anchor_policy is not None and self.aux_heads is None
        cfg, dev = self.cfg, self.device
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr_now) * float(pg.get("lr_mult", 1.0))

        t0 = time.perf_counter()
        B_u, G, k0, prefix = int(rollout["B_u"]), int(rollout["G"]), int(rollout["k0"]), rollout["prefix"]
        bg, T, C, M = B_u * G, int(rollout["cv_feat"].shape[1]), int(rollout["cv_feat"].shape[2]), int(rollout["mv_feat"].shape[2])
        is_single_slot = bool(getattr(self.m6_cfg, "single_slot_mv", False))
        batch_compact_ms = (
            True
            if is_single_slot
            else _can_use_compact_ms_from_seq(rollout, enabled=bool(cfg.compact_ms))
        )
        if (not is_single_slot) and batch_compact_ms and prefix is not None and k0 > 0 and ("compact_ms" not in rollout):
            batch_compact_ms = _can_use_compact_ms_from_seq(prefix, enabled=True)
        use_gc = should_use_grad_ckpt(C, M, cfg, seq_len=T, m6_cfg=self.m6_cfg, compact_ms=batch_compact_ms)
        mb = max(
            1,
            min(
                bg,
                resolve_micro_batch(
                    C, cfg, n_mv=M, seq_len=T, m6_cfg=self.m6_cfg,
                    use_grad_ckpt=use_gc, compact_ms=batch_compact_ms,
                ),
            ),
        )
        tw = float(rollout.get("teacher_w", 0.0)) if teacher_w is None else float(teacher_w)
        use_bc = (tw > 0.0) and ("oracle_a_can" in rollout) and ("bc_mask" in rollout)
        outer_pi_raw = rollout.get("outer_pi_bm")
        bz_all, bdir_all = rollout.get("burst_z"), rollout.get("burst_dir")
        burst_c = float(rollout.get("burst_c", 0.0)) if (bz_all is not None and bdir_all is not None) else 0.0
        burst_W, burst_s = (min(T, int(bdir_all.shape[1])) if (bdir_all is not None and burst_c > 0.0) else 0), math.sqrt(max(0.0, 1.0 - burst_c * burst_c))
        am_all, stoch_all = rollout["act_mask"], rollout.get("stoch_mask")
        valid_step_all = rollout["alive_pre"] & am_all.any(dim=-1)
        if stoch_all is not None:
            valid_step_all = valid_step_all & stoch_all
        total_vs = valid_step_all.float().sum()
        has_vs = float(total_vs.item()) > 0.5
        vs_denom, am_denom = total_vs.clamp_min(1.0).to(dev), am_all.float().sum().clamp_min(1.0).to(dev)
        if use_bc:
            bc_all = rollout["bc_mask"] & (~outer_pi_raw[:, None, :]) if outer_pi_raw is not None else rollout["bc_mask"]
            total_bc_s = bc_all.float().sum()
            has_bc, bc_denom = float(total_bc_s.item()) > 0.5, total_bc_s.clamp_min(1.0).to(dev)
        else:
            has_bc, bc_denom = False, torch.ones((), device=dev, dtype=torch.float32)

        def _prefix_state(fn: Callable[..., dict[str, Any]]) -> Optional[M6State]:
            if prefix is None or k0 <= 0:
                return None
            sts: list[M6State] = []
            for b0 in range(0, B_u, mb):
                b1 = min(B_u, b0 + mb)
                st_b: Optional[M6State] = None
                for t0 in range(0, k0, T):
                    pin = tuple(prefix[k][b0:b1, t0 : min(k0, t0 + T)].to(dev) for k in _SEQ_KEYS)
                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        st_b = fn(*pin, state=st_b, compact_ms=batch_compact_ms)["state"].detach()
                assert st_b is not None
                sts.append(st_b)
            return sts[0] if len(sts) == 1 else M6Policy.cat_states(sts)

        with torch.no_grad():
            anc_st = _prefix_state(self.anchor_policy.forward_seq)
            ma_l, sa_l = [], []
            for b0 in range(0, bg, mb):
                b1 = min(bg, b0 + mb)
                st_m = (
                    M6Policy.select_state(anc_st, torch.arange(b0, b1, device=dev, dtype=torch.long) // G)
                    if anc_st is not None
                    else None
                )
                hin = tuple(rollout[k][b0:b1].to(dev) for k in _SEQ_KEYS)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    ao = self.anchor_policy.forward_seq(*hin, state=st_m, compact_ms=batch_compact_ms)
                ma_l.append(ao["mu_phys"].float().cpu())
                sa_l.append(_phase2_std(ao["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max).cpu())
                del st_m, hin, ao
            del anc_st
            mu_anc_all, sig_anc_all = torch.cat(ma_l, dim=0), torch.cat(sa_l, dim=0)
            del ma_l, sa_l

        self.policy.train()
        ppo_a = kl_a = ent_a = bc_a = tot_a = gn_a = mu_abs_max = 0.0
        kl_opi_s = kl_opi_n = kl_oth_s = kl_oth_n = 0.0
        n_ep = max(1, int(cfg.phase2_ppo_epochs))

        for _ in range(n_ep):
            with torch.no_grad():
                st_k0 = _prefix_state(self._forward_seq_fn)
            self.optimizer.zero_grad(set_to_none=True)
            any_g, ep_ppo, ep_kl, ep_ent, ep_bc, ep_tot = False, 0.0, 0.0, 0.0, 0.0, 0.0

            for b0 in range(0, bg, mb):
                b1 = min(bg, b0 + mb)
                sl = slice(b0, b1)
                st_m = (
                    M6Policy.select_state(st_k0, torch.arange(b0, b1, device=dev, dtype=torch.long) // G)
                    if st_k0 is not None
                    else None
                )
                hin = tuple(rollout[k][sl].to(dev, non_blocking=True) for k in _SEQ_KEYS)
                u_r, lp_o = rollout["u_raw"][sl].to(dev, non_blocking=True), rollout["lp_old"][sl].to(dev, non_blocking=True)
                am, al, adv = rollout["act_mask"][sl].to(dev, non_blocking=True), rollout["alive_pre"][sl].to(dev, non_blocking=True), rollout["adv"][sl].to(dev, non_blocking=True)
                mu0, s0 = mu_anc_all[sl].to(dev, non_blocking=True), sig_anc_all[sl].to(dev, non_blocking=True)
                outer_pi_sl = (
                    outer_pi_raw[sl].to(dev, non_blocking=True)
                    if outer_pi_raw is not None
                    else torch.zeros((b1 - b0, M), device=dev, dtype=torch.bool)
                )

                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out = self._forward_seq_fn(*hin, state=st_m, grad_ckpt=use_gc, compact_ms=batch_compact_ms)
                mu, sig = out["mu_phys"].float(), _phase2_std(out["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max)
                if mu.numel() > 0:
                    mu_abs_max = max(mu_abs_max, float(mu.detach().abs().max().item()))
                vs_b = al & am.any(dim=-1)
                if stoch_all is not None:
                    vs_b = vs_b & stoch_all[sl].to(dev, non_blocking=True)
                am_f, vs = am.float(), vs_b.float()
                if burst_W > 0 and bz_all is not None and bdir_all is not None:
                    bcz = (burst_c * bz_all[sl].to(dev, non_blocking=True, dtype=mu.dtype)).reshape(b1 - b0, 1, 1)
                    mu_w, sig_w = _phase2_burst_cond_params(mu[:, :burst_W], sig[:, :burst_W], bcz, bdir_all[sl, :burst_W].to(dev, non_blocking=True), burst_s)
                    mu_lp, sig_lp = (mu_w, sig_w) if burst_W == T else (torch.cat((mu_w, mu[:, burst_W:]), dim=1), torch.cat((sig_w, sig[:, burst_W:]), dim=1))
                else:
                    mu_lp, sig_lp = mu, sig
                lp_n = (_squashed_gaussian_log_prob(u_r, mu_lp, sig_lp) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                ratio = torch.exp((lp_n - lp_o).clamp(-10.0, 10.0))
                ce = float(cfg.phase2_ppo_clip)
                l_ppo = -(torch.minimum(ratio * adv, ratio.clamp(1.0 - ce, 1.0 + ce) * adv) * vs).sum() / vs_denom if has_vs else torch.zeros((), device=dev, dtype=torch.float32)
                kl_raw = _gaussian_kl(mu, sig, mu0, s0)
                q_mult = float(cfg.phase2_quiet_kl_mult)
                opi_mult = float(cfg.phase2_outer_pi_kl_mult)
                if bool(rollout.get("quiet", False)):
                    kl_mult = torch.full_like(mu0, q_mult)
                else:
                    kl_mult = torch.where(mu0.abs() < 0.02, q_mult, 1.0) if q_mult != 1.0 else torch.ones_like(mu0)
                    if opi_mult != 1.0 or q_mult != 1.0:
                        kl_mult = torch.where(outer_pi_sl[:, None, :], opi_mult, kl_mult)
                kl_w = kl_mult * am_f
                l_kl = (kl_raw * kl_w).sum() / am_denom
                with torch.no_grad():
                    opi_m, oth_m = (am & outer_pi_sl[:, None, :]).float(), (am & (~outer_pi_sl[:, None, :])).float()
                    kl_opi_s += float((kl_raw.detach() * opi_m).sum().item()); kl_opi_n += float(opi_m.sum().item())
                    kl_oth_s += float((kl_raw.detach() * oth_m).sum().item()); kl_oth_n += float(oth_m.sum().item())
                l_ent = ((0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sig.clamp_min(1e-6))) * am_f).sum() / am_denom
                mb_has_bc = False
                if has_bc:
                    ora = rollout["oracle_a_can"][sl].to(dev, non_blocking=True)
                    bc_m = rollout["bc_mask"][sl].to(dev, non_blocking=True) & (~outer_pi_sl[:, None, :])
                    mb_has_bc = bool(bc_m.any().item())
                    if mb_has_bc:
                        dk_raw = rollout.get("dir_known")
                        dk = dk_raw[sl].to(dev, non_blocking=True) if dk_raw is not None else torch.ones((b1 - b0, M), device=dev, dtype=torch.bool)
                        bc_w = bc_m.float() * torch.where(dk[:, None, :], 1.0, BLIND_WEIGHT) * torch.where(ora.abs() < 0.02, 1.5, 1.0)
                        l_bc = (F.smooth_l1_loss(out["a_can"].float(), ora.float(), beta=0.03, reduction="none") * bc_w).sum() / bc_denom
                    else:
                        l_bc = torch.zeros((), device=dev, dtype=torch.float32)
                else:
                    l_bc = torch.zeros((), device=dev, dtype=torch.float32)
                loss_mb = l_ppo + float(cfg.phase2_kl_coef) * l_kl - float(cfg.phase2_ent_coef) * l_ent + tw * l_bc
                if loss_mb.requires_grad and (float(vs.sum().item()) > 0.5 or float(am_f.sum().item()) > 0.5 or mb_has_bc):
                    loss_mb.backward()
                    any_g = True
                ep_ppo += float(l_ppo.detach().item()); ep_kl += float(l_kl.detach().item())
                ep_ent += float(l_ent.detach().item()); ep_bc += float(l_bc.detach().item())
                ep_tot += float(loss_mb.detach().item())
                del st_m, hin, out, mu, sig, mu_lp, sig_lp, lp_n, ratio, kl_raw, l_ppo, l_kl, l_ent, l_bc, loss_mb

            st_k0 = None
            gn = 0.0
            if any_g:
                gn = _clip_m6_grads(self.optimizer, float(cfg.grad_clip))
                if math.isfinite(gn) and gn > 0.0 and math.isfinite(ep_tot):
                    self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            ppo_a += ep_ppo; kl_a += ep_kl; ent_a += ep_ent; bc_a += ep_bc; tot_a += ep_tot; gn_a += gn

        _update_ema(self.ema_policy, self.policy, phase2_ema_tau(cfg.ema_tau, cfg.updates_per_iter))
        d = float(n_ep)
        return {
            "loss_total": tot_a / d, "loss_ppo": ppo_a / d, "kl_ema": kl_a / d,
            "kl_outer_pi": (kl_opi_s / kl_opi_n) if kl_opi_n > 0.5 else None,
            "kl_other": (kl_oth_s / kl_oth_n) if kl_oth_n > 0.5 else None,
            "loss_bc": bc_a / d, "teacher_w": float(tw),
            "entropy": ent_a / d, "mu_abs_max": float(mu_abs_max),
            "grad_norm": gn_a / d, "t_update_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------
    # Phase 2 (Route 1): Asymmetric Actor-Critic PPO/GAE (Single-Stream G=1)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def phase2_collect_aac(
        self, p2_idx: int, prefetcher: Optional[SearchBatchPrefetcher] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.anchor_policy is not None and self.priv_critic is not None
        cfg, dev, H = self.cfg, self.device, int(self.cfg.phase2_horizon)
        need_aux = (self.aux_heads is not None) and (float(cfg.phase2_aux_coef) > 0.0)
        fp64 = dev.type == "cpu"
        was_pol_train, was_crit_train = self.policy.training, self.priv_critic.training
        self.policy.eval()
        self.priv_critic.eval()

        t0 = time.perf_counter()
        tkt = self.phase2_ticket_sampler(p2_idx, cfg)
        k0 = int(tkt.prehistory_steps)
        tkt_b = SearchTicket(**{**asdict(tkt), "prehistory_steps": 0})
        batch, state, _ = (
            prefetcher.get(tkt_b, device=dev, steps=k0 + H + 1)
            if (prefetcher is not None and self.batch_builder is build_batch_for_search_ticket)
            else self.batch_builder(tkt_b, steps=k0 + H + 1, device=dev)
        )
        t_env_s, t0_r = time.perf_counter() - t0, time.perf_counter()
        sim_dev, B_u, C, M, unpaired = batch.device, int(batch.n), int(batch.ncv), int(batch.nmv), (tkt.prior_mode == "none")
        obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired)
        prior_b = _build_training_prior(obs0, prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
        aac_compact_ms = (
            True
            if bool(self.m6_cfg.single_slot_mv)
            else _can_use_compact_ms_from_obs(_mask_obs_by_prior(obs0, prior_b, tkt.prior_mode), enabled=bool(cfg.compact_ms))
        )
        outer_pi_bm = compute_outer_pi_sp_mask(batch, device=dev)
        told_u = torch.full((B_u,), not unpaired, device=dev, dtype=torch.bool)

        gen = torch.Generator(device="cpu").manual_seed(((int(cfg.seed) * 1000003) ^ (int(p2_idx) * 104729) ^ 0x41414331) & 0x7FFFFFFF)
        gauge = sample_gauge_aug(
            B_u, C, M, prob=(float(cfg.gauge_aug_prob) if cfg.gauge_invariance_aug else 0.0),
            seed=((int(cfg.seed) * 1000003) ^ (int(p2_idx) * 31337) ^ 0x47503241), device=dev,
        )
        use_warm_nat = (k0 > 0) and (str(tkt.prehistory_mode) == "warm_natural")
        use_quiet_calm = (k0 > 0) and (str(tkt.prehistory_mode) == "quiet_calm")
        warm_gen_aac: Optional[WarmHistoryGenerator] = (
            WarmHistoryGenerator(
                B_u, M, steps=k0,
                seed=int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item()),
                quiet_mask=bool(tkt.quiet), device=dev,
            )
            if use_warm_nat else None
        )
        if use_warm_nat or use_quiet_calm:
            ext_pre_u = torch.ones(B_u, device=dev, dtype=torch.bool)
        else:
            ext_pre_u = (torch.rand(B_u, generator=gen) < 0.5).to(dev) if unpaired else torch.zeros(B_u, device=dev, dtype=torch.bool)
        pi_int = torch.zeros((B_u, M), device=dev, dtype=torch.float32)

        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space
        is_box_v2 = act_s == "box_v2"
        need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
        obs_tr: Optional[M6ObsTracker] = None
        pol_st: Optional[M6State] = None
        crit_st: Optional[M6PrivState] = None
        prev_yt = state.yt.clone()
        pre_buf: dict[str, list[torch.Tensor]] = {k: [] for k in (*_SEQ_KEYS, *_PRIV_KEYS)}

        for k in range(k0):
            obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
            obs_k_m = _mask_obs_by_prior(obs_k, prior_b, tkt.prior_mode)
            obs_k_aug = apply_gauge_to_obs(obs_k_m, gauge)
            feats = extract_m6_step_features(
                obs_k_aug, obs_tr,
                units="normalized", use_nominal_slew=self.m6_cfg.use_nominal_slew,
                obs_version=obs_v, action_space=act_s, device=dev,
            )
            cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = feats
            p_cv, p_mv, p_edge = extract_m6_priv_step_features(
                batch, state, prev_yt, k, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev
            )
            for k_nm, ft in zip((*_SEQ_KEYS, *_PRIV_KEYS), (*feats[:7], p_cv, p_mv, p_edge)):
                pre_buf[k_nm].append(ft)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                op = self.policy.step(*feats[:7], pol_st, inplace_state=True, compact_ms=aac_compact_ms)
                oc = self.priv_critic.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, crit_st)
            pol_st, crit_st = op["state"], oc["state"]
            alive_k = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            if is_box_v2:
                db_k = op["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_sim_k = box_v2_to_slew_action(db_k, obs_k, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                is_ext_k = ext_pre_u if bool(ext_pre_u.any().item()) else None
                if is_ext_k is not None:
                    if use_quiet_calm:
                        a_ext = torch.zeros((B_u, M), device=dev, dtype=torch.float32)
                    elif warm_gen_aac is not None:
                        a_ext = warm_gen_aac.act(obs_k_m, k)
                    else:
                        a_ext, pi_int = _incumbent_prehistory_action(obs_k, mode="prbs", k=k, b=B_u, m=M, gen=gen, pi_int=pi_int, device=dev)
                    a_sim_k = torch.where(is_ext_k[:, None], a_ext, a_sim_k)
                auth_k, clip_k = compute_public_write_auth_and_clip(obs_k, a_sim_k, device=dev, unbatched=False, use_fp64=fp64)
                exec_k = clip_k * alive_k
                du_req_box_pol = clip_delta_box_to_bounds(db_k, obs_k, auth_k & (alive_k > 0.5), device=dev, dtype=torch.float32)
                if is_ext_k is not None:
                    du_req_box_ext = slew_action_to_box_v2(exec_k, obs_k, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    du_req_box_k = torch.where(is_ext_k[:, None], du_req_box_ext, du_req_box_pol)
                else:
                    du_req_box_k = du_req_box_pol
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_k, gauge), prev_du_req_box=du_req_box_k)
            else:
                a_raw = op["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                if bool(ext_pre_u.any().item()):
                    if use_quiet_calm:
                        a_ext = torch.zeros((B_u, M), device=dev, dtype=torch.float32)
                    elif warm_gen_aac is not None:
                        a_ext = warm_gen_aac.act(obs_k_m, k)
                    else:
                        a_ext, pi_int = _incumbent_prehistory_action(obs_k, mode="prbs", k=k, b=B_u, m=M, gen=gen, pi_int=pi_int, device=dev)
                    a_raw = torch.where(ext_pre_u[:, None], sim_action_to_gauge(a_ext, gauge), a_raw)
                _, clip_k = compute_public_write_auth_and_clip((obs_k_aug if gauge is not None else obs_k), a_raw, device=dev, unbatched=False, use_fp64=fp64)
                exec_k_g = clip_k * alive_k
                exec_k = (gauge_action_to_sim(exec_k_g, gauge) * alive_k) if gauge is not None else exec_k_g
                if need_box_tr:
                    du_req_box_k = slew_action_to_box_v2(exec_k_g, (obs_k_aug if gauge is not None else obs_k), use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    obs_tr = obs_tr.with_prev_act(exec_k_g, prev_du_req_box=du_req_box_k)
                else:
                    obs_tr = obs_tr.with_prev_act(exec_k_g)
            prev_yt = state.yt.clone()
            state, _ = hflash_step(batch, state, exec_k.to(sim_dev, batch.dtype), k, guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True)

        eps_all = torch.randn((H, B_u, M), generator=gen, dtype=torch.float32).to(dev)
        exp_W = min(H, max(0, int(cfg.phase2_explore_window)))
        w_start_u = torch.randint(0, H - exp_W + 1, (B_u,), generator=gen).to(dev) if exp_W > 0 else None
        w_end_u = (w_start_u + exp_W) if w_start_u is not None else None

        h_buf: dict[str, list[torch.Tensor]] = {k: [] for k in (*_SEQ_KEYS, *_PRIV_KEYS)}
        aux_oracle: Optional[AdaptiveCausalOracleM2] = None
        if need_aux:
            aux_oracle = AdaptiveCausalOracleM2(
                horizon=128, replan_every=999999, fast_linear_kernels=True,
                wired_closed_loop=bool(cfg.wired_closed_loop_aux),
            )
            aux_oracle.reset(batch)
        aux_tr_l_aac: list[torch.Tensor] = []
        aux_buf: dict[str, list[torch.Tensor]] = {
            k: [] for k in ("keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck")
        }
        has_lin: Optional[torch.Tensor] = None
        ur_l, lp_l, am_l, al_l, c_l, vs_l, st_l = [], [], [], [], [], [], []
        std_sum, trip_u = 0.0, torch.zeros(B_u, device=dev, dtype=torch.bool)

        for t_i in range(H):
            k_abs = k0 + t_i
            obs_t = hflash_observe(batch, state, k_abs, units="normalized", unpaired=unpaired)
            obs_t_aug = apply_gauge_to_obs(_mask_obs_by_prior(obs_t, prior_b, tkt.prior_mode), gauge)
            feats = extract_m6_step_features(
                obs_t_aug, obs_tr,
                units="normalized", use_nominal_slew=self.m6_cfg.use_nominal_slew,
                obs_version=obs_v, action_space=act_s, device=dev,
            )
            cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = feats
            p_cv, p_mv, p_edge = extract_m6_priv_step_features(
                batch, state, prev_yt, k_abs, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev
            )
            for k_nm, ft in zip((*_SEQ_KEYS, *_PRIV_KEYS), (*feats[:7], p_cv, p_mv, p_edge)):
                h_buf[k_nm].append(ft)
            if need_aux and aux_oracle is not None:
                priv = extract_privileged_snapshot(batch, state, prev_yt, k_abs, told_mask=told_u, s_sign=s_sign, device=dev)
                has_lin = priv["has_linear"].detach().clone() if has_lin is None else has_lin
                aux_oracle.ensure_linearized(batch, state, k_abs)
                sr_t = aux_oracle.extract_step_response_targets(batch, s_sign, mm, k_abs)
                if bool(cfg.wired_closed_loop_aux):
                    tr_aac = (
                        aux_oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                        if aux_oracle._wired_trusted_pub is not None
                        else (mm > 0.5)
                    )
                    aux_tr_l_aac.append(tr_aac)
                keff_t, sprof_t, rhp_t = (sr_t[0].to(dev), sr_t[1].to(dev), sr_t[2].to(dev)) if sr_t is not None else (
                    priv["k_eff_raw"], torch.zeros((B_u, C, M, 4), device=dev), torch.zeros((B_u, C, M), device=dev)
                )
                if is_box_v2:
                    keff_t, sprof_t = _scale_sr_targets_for_box_v2(keff_t, sprof_t, obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                else:
                    keff_t, sprof_t = scale_sr_targets_for_gauge(keff_t, sprof_t, gauge)
                fr_t, stk_t = extract_fault_targets_m2(batch, state, k_abs, device=dev)
                for k_a, v_a in zip(
                    aux_buf,
                    (keff_t, priv["dd_norm"], sprof_t, rhp_t, fr_t, priv["err_true"], priv["p_cv"][..., 10], priv["p_cv"][..., 12], stk_t),
                ):
                    aux_buf[k_a].append(v_a)
            alive_pre = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                op = self.policy.step(*feats[:7], pol_st, inplace_state=True, compact_ms=aac_compact_ms)
                oc = self.priv_critic.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, crit_st)
            pol_st, crit_st = op["state"], oc["state"]
            mu_t = op["mu_phys"].float()
            sig_t = _phase2_std(op["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max)
            v_sym_t = oc["v_sym"].float()
            std_sum += float(sig_t.mean().item())
            u_raw = (mu_t + sig_t * eps_all[t_i]).clamp(-6.0, 6.0)
            if w_start_u is not None and w_end_u is not None:
                stoch_t = (t_i >= w_start_u) & (t_i < w_end_u)
                u_raw = torch.where(stoch_t[:, None], u_raw, mu_t.clamp(-6.0, 6.0))
                st_l.append(stoch_t)
            if is_box_v2:
                b_lin, b_cub = self._box_v2_coeffs()
                y_can = torch.tanh(u_raw) * mm
                db_pub = (
                    y_to_box_v2(y_can, linear=b_lin, cubic=b_cub) * s_sign
                ).nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                a_sim_in = box_v2_to_slew_action(db_pub, obs_t, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev)
                auth_t, clip_t = compute_public_write_auth_and_clip(obs_t, a_sim_in, device=dev, unbatched=False, use_fp64=fp64)
                act_m = auth_t & (mm > 0.5) & alive_pre[:, None]
                am_f = act_m.float()
                lp_old = (_squashed_gaussian_log_prob(u_raw, mu_t, sig_t) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                exec_t = clip_t * alive_pre[:, None].float()
                du_req_box_t = clip_delta_box_to_bounds(db_pub, obs_t, auth_t & alive_pre[:, None], device=dev, dtype=torch.float32)
                obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_t, gauge), prev_du_req_box=du_req_box_t)
            else:
                a_pub = (torch.tanh(u_raw) * mm * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                auth_t, clip_t = compute_public_write_auth_and_clip((obs_t_aug if gauge is not None else obs_t), a_pub, device=dev, unbatched=False, use_fp64=fp64)
                act_m = auth_t & (mm > 0.5) & alive_pre[:, None]
                am_f = act_m.float()
                lp_old = (_squashed_gaussian_log_prob(u_raw, mu_t, sig_t) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                exec_t_g = clip_t * alive_pre[:, None].float()
                exec_t = (gauge_action_to_sim(exec_t_g, gauge) * alive_pre[:, None].float()) if gauge is not None else exec_t_g
                if need_box_tr:
                    du_req_box_t = slew_action_to_box_v2(exec_t_g, (obs_t_aug if gauge is not None else obs_t), use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                    obs_tr = obs_tr.with_prev_act(exec_t_g, prev_du_req_box=du_req_box_t)
                else:
                    obs_tr = obs_tr.with_prev_act(exec_t_g)
            prev_yt = state.yt.clone()
            state, os_t = hflash_step(batch, state, exec_t.to(sim_dev, batch.dtype), k_abs, guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True)
            ct, evt = _step_cost(os_t, dev, extra_dead=~alive_pre)
            trip_u = trip_u | evt
            ur_l.append(u_raw); lp_l.append(lp_old); am_l.append(act_m); al_l.append(alive_pre); c_l.append(ct); vs_l.append(v_sym_t)

        # Bootstrap value at tick k0 + H
        k_boot = k0 + H
        obs_b = hflash_observe(batch, state, k_boot, units="normalized", unpaired=unpaired)
        feats_b = extract_m6_step_features(
            apply_gauge_to_obs(_mask_obs_by_prior(obs_b, prior_b, tkt.prior_mode), gauge), obs_tr,
            units="normalized", use_nominal_slew=self.m6_cfg.use_nominal_slew,
            obs_version=obs_v, action_space=act_s, device=dev,
        )
        p_cv_b, p_mv_b, p_edge_b = extract_m6_priv_step_features(
            batch, state, prev_yt, k_boot, told_mask=told_u, s_sign=feats_b[5], outer_pi_bm=outer_pi_bm, device=dev
        )
        alive_end = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
        with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
            v_boot_sym = self.priv_critic.step(
                feats_b[0], feats_b[1], feats_b[2], p_cv_b, p_mv_b, p_edge_b, feats_b[3], feats_b[4], crit_st
            )["v_sym"].float()

        costs, alive_seq, act_seq, v_sym_seq = torch.stack(c_l, dim=1), torch.stack(al_l, dim=1), torch.stack(am_l, dim=1), torch.stack(vs_l, dim=1)
        stoch_seq = torch.stack(st_l, dim=1) if st_l else None
        ret_sym_target, adv_seq, _ = compute_gae_advantages(
            costs, alive_seq, v_sym_seq, v_boot_sym, alive_end=alive_end,
            gamma=float(cfg.phase2_gamma), gae_lambda=float(cfg.phase2_gae_lambda),
        )
        rollout: dict[str, Any] = {
            "B_u": B_u, "G": 1, "k0": k0, "compact_ms": bool(aac_compact_ms), "quiet": bool(tkt.quiet), "outer_pi_bm": outer_pi_bm.detach().cpu(),
            "prefix": ({k: torch.stack(v, dim=1).detach().cpu() for k, v in pre_buf.items()} if k0 > 0 else None),
            **{k: torch.stack(v, dim=1).detach().cpu() for k, v in h_buf.items()},
            "u_raw": torch.stack(ur_l, dim=1).detach().cpu(), "lp_old": torch.stack(lp_l, dim=1).detach().cpu(),
            "act_mask": act_seq.detach().cpu(), "alive_pre": alive_seq.detach().cpu(),
            "adv": adv_seq.detach().cpu(), "ret_sym_target": ret_sym_target.detach().cpu(),
            "v_sym_old": v_sym_seq.detach().cpu(),
        }
        if stoch_seq is not None:
            rollout["stoch_mask"] = stoch_seq.detach().cpu()
        if need_aux:
            rollout["aux_targets"] = {k: torch.stack(v, dim=1).half().cpu() for k, v in aux_buf.items()}
            rollout["has_linear"] = (has_lin if has_lin is not None else torch.ones(B_u)).detach().cpu()
            if aux_tr_l_aac:
                rollout["aux_trusted_mask"] = torch.stack(aux_tr_l_aac, dim=1).detach().cpu()
        if was_pol_train:
            self.policy.train()
        if was_crit_train:
            self.priv_critic.train()
        v_adv = adv_seq[alive_seq & stoch_seq] if stoch_seq is not None else adv_seq[alive_seq]
        return rollout, {
            "domain": str(tkt.domain), "family": str(tkt.family), "prior_mode": str(tkt.prior_mode),
            "op_cost": float(costs.mean().item()), "trip_rate": float(trip_u.float().mean().item()),
            "adv_std": float(v_adv.std().item()) if v_adv.numel() > 1 else 0.0,
            "mean_std": std_sum / float(max(1, H)), "v_pred_mean": float(v_sym_seq[alive_seq].mean().item()) if bool(alive_seq.any().item()) else 0.0,
            "sim_ticks": int(B_u * H), "t_env_s": float(t_env_s), "t_rollout_s": float(time.perf_counter() - t0_r),
        }

    def phase2_update_aac(self, rollout: dict[str, Any], lr_now: float, p2_idx: int) -> dict[str, Any]:
        """Update Privileged Critic (TD(lambda) SmoothL1 in symlog space) + post-warmup Actor PPO."""
        with _cuda_tf32_matmul_scope(enabled=(self.device.type == "cuda")):
            return self._phase2_update_aac_impl(rollout, lr_now, p2_idx)

    def _phase2_update_aac_impl(self, rollout: dict[str, Any], lr_now: float, p2_idx: int) -> dict[str, Any]:
        assert self.anchor_policy is not None
        assert self.priv_critic is not None and self.critic_optimizer is not None
        cfg, dev = self.cfg, self.device
        use_aux = (self.aux_heads is not None) and (float(cfg.phase2_aux_coef) > 0.0) and bool(rollout.get("aux_targets"))
        t0 = time.perf_counter()
        B_u, k0, prefix = int(rollout["B_u"]), int(rollout["k0"]), rollout["prefix"]
        T, C, M = int(rollout["cv_feat"].shape[1]), int(rollout["cv_feat"].shape[2]), int(rollout["mv_feat"].shape[2])
        batch_compact_ms = (
            True
            if bool(self.m6_cfg.single_slot_mv)
            else _can_use_compact_ms_from_seq(rollout, enabled=bool(cfg.compact_ms))
        )
        if (not bool(self.m6_cfg.single_slot_mv)) and batch_compact_ms and prefix is not None and k0 > 0 and ("compact_ms" not in rollout):
            batch_compact_ms = _can_use_compact_ms_from_seq(prefix, enabled=True)
        use_gc = should_use_grad_ckpt(C, M, cfg, seq_len=T, m6_cfg=self.m6_cfg, compact_ms=batch_compact_ms)
        mb = max(
            1,
            min(
                B_u,
                resolve_micro_batch(
                    C, cfg, n_mv=M, seq_len=T, m6_cfg=self.m6_cfg,
                    use_grad_ckpt=use_gc, compact_ms=batch_compact_ms,
                ),
            ),
        )

        def _critic_prefix_state() -> Optional[M6PrivState]:
            if prefix is None or k0 <= 0:
                return None
            assert self.priv_critic is not None
            sts: list[M6PrivState] = []
            for b0 in range(0, B_u, mb):
                b1 = min(B_u, b0 + mb)
                st_b: Optional[M6PrivState] = None
                for t_s in range(0, k0, T):
                    t_e = min(k0, t_s + T)
                    pin = tuple(prefix[k][b0:b1, t_s:t_e].to(dev) for k in ("cv_feat", "mv_feat", "pair_prior", "priv_cv", "priv_mv", "priv_edge", "cv_mask", "mv_mask"))
                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        st_b = self.priv_critic.forward_seq(*pin, state=st_b)["state"].detach()
                assert st_b is not None
                sts.append(st_b)
            return sts[0] if len(sts) == 1 else cat_priv_states(sts)

        # 1. Critic updates
        for pg in self.critic_optimizer.param_groups:
            pg["lr"] = float(cfg.phase2_critic_lr)
        self.priv_critic.train()
        al_all = rollout["alive_pre"]
        al_total = al_all.float().sum()
        has_al = float(al_total.item()) > 0.5
        al_denom = al_total.clamp_min(1.0).to(dev)
        n_cep = max(1, int(cfg.phase2_critic_epochs))
        vloss_a = cgn_a = 0.0
        v_pred_last: Optional[torch.Tensor] = None

        for cep in range(n_cep):
            with torch.no_grad():
                cst_k0 = _critic_prefix_state()
            self.critic_optimizer.zero_grad(set_to_none=True)
            any_cg, ep_val = False, 0.0
            vp_l: list[torch.Tensor] = []
            for b0 in range(0, B_u, mb):
                b1 = min(B_u, b0 + mb)
                sl = slice(b0, b1)
                st_c = select_priv_state(cst_k0, torch.arange(b0, b1, device=dev)) if cst_k0 is not None else None
                cin = tuple(rollout[k][sl].to(dev, non_blocking=True) for k in ("cv_feat", "mv_feat", "pair_prior", "priv_cv", "priv_mv", "priv_edge", "cv_mask", "mv_mask"))
                v_tgt = rollout["ret_sym_target"][sl].to(dev, non_blocking=True)
                al = al_all[sl].to(dev, non_blocking=True)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    v_pred = self.priv_critic.forward_seq(*cin, state=st_c, grad_ckpt=use_gc)["v_sym"].float()
                if cep == n_cep - 1:
                    vp_l.append(v_pred.detach().cpu())
                if has_al and bool(al.any().item()):
                    l_val = (0.5 * (v_pred - v_tgt.float()).square() * al.float()).sum() / al_denom
                else:
                    l_val = torch.zeros((), device=dev, dtype=torch.float32)
                loss_c = float(cfg.phase2_critic_coef) * l_val
                if loss_c.requires_grad and bool(al.any().item()):
                    loss_c.backward()
                    any_cg = True
                ep_val += float(l_val.detach().item())
                del st_c, cin, v_pred, l_val, loss_c
            cst_k0 = None
            if cep == n_cep - 1:
                v_pred_last = torch.cat(vp_l, dim=0)
            cgn = 0.0
            if any_cg:
                cgn = float(torch.nn.utils.clip_grad_norm_(self.priv_critic.parameters(), float(cfg.grad_clip)).item())
                if math.isfinite(cgn) and cgn > 0.0 and math.isfinite(ep_val):
                    self.critic_optimizer.step()
            self.critic_optimizer.zero_grad(set_to_none=True)
            vloss_a += ep_val; cgn_a += cgn

        vloss_mean, cgn_mean = vloss_a / float(n_cep), cgn_a / float(n_cep)
        assert v_pred_last is not None
        y_al = rollout["ret_sym_target"][al_all].float()
        yp_al = v_pred_last[al_all].float()
        if y_al.numel() >= 2:
            var_y = float(y_al.var(unbiased=False).item())
            explained_var = float(1.0 - float((y_al - yp_al).var(unbiased=False).item()) / var_y) if var_y > 1e-8 else 0.0
        else:
            explained_var = 0.0
        v_pred_mean = float(yp_al.mean().item()) if yp_al.numel() > 0 else 0.0

        # 2. Critic warmup gate: freeze actor bit-identically while critic calibrates
        if int(p2_idx) < int(cfg.phase2_critic_warmup):
            return {
                "loss_total": float(vloss_mean), "loss_ppo": 0.0, "kl_ema": 0.0,
                "kl_outer_pi": None, "kl_other": None, "loss_bc": 0.0, "loss_aux": 0.0,
                "aux_sign_acc": None, "teacher_w": 0.0,
                "entropy": 0.0, "mu_abs_max": 0.0, "grad_norm": 0.0,
                "value_loss": float(vloss_mean), "critic_grad_norm": float(cgn_mean),
                "explained_var": float(explained_var), "v_pred_mean": float(v_pred_mean),
                "critic_warmup": True, "t_update_s": time.perf_counter() - t0,
            }

        # 3. Post-warmup Actor PPO update (exact same per-port PPO + anchor KL + entropy as RLOO)
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr_now) * float(pg.get("lr_mult", 1.0))
        am_all, stoch_all = rollout["act_mask"], rollout.get("stoch_mask")
        outer_pi_raw = rollout.get("outer_pi_bm")
        valid_step_all = al_all & am_all.any(dim=-1)
        if stoch_all is not None:
            valid_step_all = valid_step_all & stoch_all
        total_vs = valid_step_all.float().sum()
        has_vs = float(total_vs.item()) > 0.5
        vs_denom, am_denom = total_vs.clamp_min(1.0).to(dev), am_all.float().sum().clamp_min(1.0).to(dev)

        def _actor_prefix_state(fn: Callable[..., dict[str, Any]]) -> Optional[M6State]:
            if prefix is None or k0 <= 0:
                return None
            sts: list[M6State] = []
            for b0 in range(0, B_u, mb):
                b1 = min(B_u, b0 + mb)
                st_b: Optional[M6State] = None
                for t_s in range(0, k0, T):
                    pin = tuple(prefix[k][b0:b1, t_s : min(k0, t_s + T)].to(dev) for k in _SEQ_KEYS)
                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        st_b = fn(*pin, state=st_b, compact_ms=batch_compact_ms)["state"].detach()
                assert st_b is not None
                sts.append(st_b)
            return sts[0] if len(sts) == 1 else M6Policy.cat_states(sts)

        with torch.no_grad():
            anc_st = _actor_prefix_state(self.anchor_policy.forward_seq)
            ma_l, sa_l = [], []
            for b0 in range(0, B_u, mb):
                b1 = min(B_u, b0 + mb)
                st_m = M6Policy.select_state(anc_st, torch.arange(b0, b1, device=dev)) if anc_st is not None else None
                hin = tuple(rollout[k][b0:b1].to(dev) for k in _SEQ_KEYS)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    ao = self.anchor_policy.forward_seq(*hin, state=st_m, compact_ms=batch_compact_ms)
                ma_l.append(ao["mu_phys"].float().cpu())
                sa_l.append(_phase2_std(ao["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max).cpu())
                del st_m, hin, ao
            del anc_st
            mu_anc_all, sig_anc_all = torch.cat(ma_l, dim=0), torch.cat(sa_l, dim=0)
            del ma_l, sa_l

        self.policy.train()
        use_sel_bce = use_aux and self.m6_cfg.selective_graph and (float(cfg.sel_bce_coef) > 0.0)
        if use_aux and self.aux_heads is not None:
            self.aux_heads.train()
        ppo_a = kl_a = ent_a = aux_a = tot_a = gn_a = mu_abs_max = 0.0
        kl_opi_s = kl_opi_n = kl_oth_s = kl_oth_n = 0.0
        sgn_accs: list[float] = []
        n_ep = max(1, int(cfg.phase2_ppo_epochs))

        for _ in range(n_ep):
            with torch.no_grad():
                st_k0 = _actor_prefix_state(self._forward_seq_fn)
            self.optimizer.zero_grad(set_to_none=True)
            any_g, ep_ppo, ep_kl, ep_ent, ep_aux, ep_tot = False, 0.0, 0.0, 0.0, 0.0, 0.0
            for b0 in range(0, B_u, mb):
                b1 = min(B_u, b0 + mb)
                sl, w = slice(b0, b1), float(b1 - b0) / float(B_u)
                st_m = M6Policy.select_state(st_k0, torch.arange(b0, b1, device=dev)) if st_k0 is not None else None
                hin = tuple(rollout[k][sl].to(dev, non_blocking=True) for k in _SEQ_KEYS)
                pair_pr, cm, mm = hin[2], hin[3], hin[4]
                u_r, lp_o = rollout["u_raw"][sl].to(dev, non_blocking=True), rollout["lp_old"][sl].to(dev, non_blocking=True)
                am, al, adv = am_all[sl].to(dev, non_blocking=True), al_all[sl].to(dev, non_blocking=True), rollout["adv"][sl].to(dev, non_blocking=True)
                mu0, s0 = mu_anc_all[sl].to(dev, non_blocking=True), sig_anc_all[sl].to(dev, non_blocking=True)
                outer_pi_sl = (
                    outer_pi_raw[sl].to(dev, non_blocking=True)
                    if outer_pi_raw is not None else torch.zeros((b1 - b0, M), device=dev, dtype=torch.bool)
                )
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out = self._forward_seq_fn(
                        *hin, state=st_m, return_features=use_aux, return_aux=use_sel_bce,
                        grad_ckpt=use_gc, compact_ms=batch_compact_ms,
                    )
                    ap = (
                        self.aux_heads(out["h_cv"], out["h_mv_phys"], out["e_cm_phys"])
                        if (use_aux and self.aux_heads is not None) else None
                    )
                mu, sig = out["mu_phys"].float(), _phase2_std(out["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max)
                if mu.numel() > 0:
                    mu_abs_max = max(mu_abs_max, float(mu.detach().abs().max().item()))
                vs_b = al & am.any(dim=-1)
                if stoch_all is not None:
                    vs_b = vs_b & stoch_all[sl].to(dev, non_blocking=True)
                am_f, vs = am.float(), vs_b.float()
                lp_n = (_squashed_gaussian_log_prob(u_r, mu, sig) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                ratio = torch.exp((lp_n - lp_o).clamp(-10.0, 10.0))
                ce = float(cfg.phase2_ppo_clip)
                l_ppo = -(torch.minimum(ratio * adv, ratio.clamp(1.0 - ce, 1.0 + ce) * adv) * vs).sum() / vs_denom if has_vs else torch.zeros((), device=dev, dtype=torch.float32)
                kl_raw = _gaussian_kl(mu, sig, mu0, s0)
                q_mult = float(cfg.phase2_quiet_kl_mult)
                opi_mult = float(cfg.phase2_outer_pi_kl_mult)
                if bool(rollout.get("quiet", False)):
                    kl_mult = torch.full_like(mu0, q_mult)
                else:
                    kl_mult = torch.where(mu0.abs() < 0.02, q_mult, 1.0) if q_mult != 1.0 else torch.ones_like(mu0)
                    if opi_mult != 1.0 or q_mult != 1.0:
                        kl_mult = torch.where(outer_pi_sl[:, None, :], opi_mult, kl_mult)
                kl_w = kl_mult * am_f
                l_kl = (kl_raw * kl_w).sum() / am_denom
                with torch.no_grad():
                    opi_m, oth_m = (am & outer_pi_sl[:, None, :]).float(), (am & (~outer_pi_sl[:, None, :])).float()
                    kl_opi_s += float((kl_raw.detach() * opi_m).sum().item()); kl_opi_n += float(opi_m.sum().item())
                    kl_oth_s += float((kl_raw.detach() * oth_m).sum().item()); kl_oth_n += float(oth_m.sum().item())
                l_ent = ((0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sig.clamp_min(1e-6))) * am_f).sum() / am_denom
                l_sel_bce = torch.zeros((), device=dev, dtype=torch.float32)
                if ap is not None:
                    aux_t = {k: v[sl].to(dev, dtype=torch.float32, non_blocking=True) for k, v in rollout["aux_targets"].items()}
                    aux_tr_r = rollout.get("aux_trusted_mask")
                    mm_aux = mm * aux_tr_r[sl].to(dev, non_blocking=True).float() if aux_tr_r is not None else mm * (~outer_pi_sl[:, None, :]).float()
                    hlin = (
                        rollout["has_linear"][sl].to(dev, non_blocking=True)
                        if "has_linear" in rollout else torch.ones((b1 - b0,), device=dev, dtype=torch.float32)
                    )
                    t_rel_h = torch.arange(k0, k0 + T, device=dev, dtype=torch.long)
                    l_aux, ad = compute_aux_physics_loss(
                        ap, aux_t,
                        {"alive": al, "cv_mask": cm, "mv_mask": mm_aux,
                         "t_rel": t_rel_h,
                         "is_unpub": ~(pair_pr[:, :, :, :, 1] > 0.5), "has_linear": hlin},
                        plan_coef=0.0,
                        sprof_symlog=bool(cfg.aux_sprof_symlog),
                    )
                    if math.isfinite(ad.get("unpub_sgn_acc", float("nan"))):
                        sgn_accs.append(float(ad["unpub_sgn_acc"]))
                    if use_sel_bce and "aux" in out:
                        l_sel_bce, _ = compute_selective_edge_bce_loss(
                            out["aux"], aux_t["keff"],
                            cv_mask=cm, mv_mask=mm_aux,
                            dual_mv=hin[6], s_sign=hin[5],
                            alive=al, has_prior=pair_pr[:, :, :, :, 2],
                            t_rel=t_rel_h, pre=0,
                            edge_gate_mode=self.m6_cfg.edge_gate_mode,
                            policy=(self.policy if bool(cfg.edge_log_n_margin) else None),
                            log_n_margin=bool(cfg.edge_log_n_margin),
                            log_n_margin_coef=float(cfg.edge_log_n_margin_coef),
                        )
                else:
                    l_aux = torch.zeros((), device=dev, dtype=torch.float32)
                p2_sel_w = float(cfg.sel_bce_coef) * (float(cfg.phase2_aux_coef) / max(float(cfg.aux_coef), 0.20))
                loss_mb = (
                    l_ppo + float(cfg.phase2_kl_coef) * l_kl - float(cfg.phase2_ent_coef) * l_ent
                    + (float(cfg.phase2_aux_coef) * w * l_aux if ap is not None else 0.0)
                    + (p2_sel_w * w * l_sel_bce if (ap is not None and use_sel_bce) else 0.0)
                )
                if loss_mb.requires_grad and (float(vs.sum().item()) > 0.5 or float(am_f.sum().item()) > 0.5 or ap is not None):
                    loss_mb.backward()
                    any_g = True
                ep_ppo += float(l_ppo.detach().item()); ep_kl += float(l_kl.detach().item())
                ep_ent += float(l_ent.detach().item()); ep_aux += float(l_aux.detach().item()) * w
                ep_tot += float(loss_mb.detach().item())
                del st_m, hin, out, ap, mu, sig, lp_n, ratio, kl_raw, l_ppo, l_kl, l_ent, l_aux, l_sel_bce, loss_mb

            st_k0 = None
            gn = 0.0
            if any_g:
                gn = _clip_m6_grads(self.optimizer, float(cfg.grad_clip))
                if math.isfinite(gn) and gn > 0.0 and math.isfinite(ep_tot):
                    self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            ppo_a += ep_ppo; kl_a += ep_kl; ent_a += ep_ent; aux_a += ep_aux; tot_a += ep_tot; gn_a += gn

        _update_ema(self.ema_policy, self.policy, phase2_ema_tau(cfg.ema_tau, cfg.updates_per_iter))
        d = float(n_ep)
        return {
            "loss_total": tot_a / d, "loss_ppo": ppo_a / d, "kl_ema": kl_a / d,
            "kl_outer_pi": (kl_opi_s / kl_opi_n) if kl_opi_n > 0.5 else None,
            "kl_other": (kl_oth_s / kl_oth_n) if kl_oth_n > 0.5 else None,
            "loss_bc": 0.0, "loss_aux": aux_a / d,
            "aux_sign_acc": (sum(sgn_accs) / len(sgn_accs)) if sgn_accs else None,
            "teacher_w": 0.0,
            "entropy": ent_a / d, "mu_abs_max": float(mu_abs_max), "grad_norm": gn_a / d,
            "value_loss": float(vloss_mean), "critic_grad_norm": float(cgn_mean),
            "explained_var": float(explained_var), "v_pred_mean": float(v_pred_mean),
            "critic_warmup": False, "t_update_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------
    # Pure-DEV Evaluation & Main Loop
    # ------------------------------------------------------------------
    def run_eval(self, completed_step: int, *, full_720: bool) -> tuple[dict[str, Any], float]:
        cfg = self.cfg
        mode_e: Literal["screen", "full_720"] = "full_720" if full_720 else "screen"
        steps_e = int(cfg.full_eval_horizon) if full_720 else int(cfg.eval_steps)
        n_scale_e = float(cfg.full_eval_n_scale) if full_720 else float(cfg.eval_n_scale)

        t0 = time.perf_counter()
        res = run_m6_dev_eval(
            self.ema_policy,
            suites=cfg.eval_suites,
            steps=steps_e,
            n_scale=n_scale_e,
            device=self.device,
            eval_mode=mode_e,
            use_cuda_graph=(self.device.type == "cuda"),
            amp=False,
        )
        t_eval_s = time.perf_counter() - t0
        full_rep, split_sum = res.pop("report", None), res.pop("hold_window_split", None)
        split_line = format_hold_window_split_line(split_sum, prefix=f"[m6 step {completed_step}] ") if (full_720 and isinstance(split_sum, Mapping)) else None
        bs = res.get("bench_score")
        eff = float(bs) if (bs is not None and math.isfinite(float(bs))) else float(res["dev_score"])
        bs_s = f"{float(bs):.2f}" if bs is not None else "n/a"

        if full_720:
            self._full_eval_done.add(int(completed_step))
            if isinstance(full_rep, Mapping):
                write_text_atomic(
                    self.out_dir / f"eval_full_720_step{completed_step}.json",
                    json.dumps(_clean_metric_json({"step": int(completed_step), "dev_eval": res, "hold_window_split": split_sum, "report": full_rep}), indent=2, allow_nan=False) + "\n",
                )
            if eff > self.best_full720_score:
                self.best_full720_score, self.best_full720_step = eff, int(completed_step)
                meta = {"eval_mode": "full_720", "bench_score": eff, "phase": self.phase}
                save_deploy_checkpoint(self.ema_policy, self.best_full720_ckpt_path, checkpoint_step=completed_step, meta=meta)
                save_deploy_checkpoint(self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
                write_text_atomic(
                    self.best_full720_eval_path,
                    json.dumps(_clean_metric_json({"step": int(completed_step), "mode": "full_720", "eval_mode": "full_720", "bench_score": bs, "safe_pct": res["safe_pct"], "mean_loss": res["mean_loss"], "mean_in_band_pct": res["mean_in_band_pct"], "unit_scored_losses": res.get("unit_scored_losses"), "dev_eval": res, "hold_window_split": split_sum}), indent=2, allow_nan=False) + "\n",
                )
            print(f"[m6 dev-full720 @ step {completed_step}] score={bs_s}/100 safe={res['safe_pct']:.1f}% (loss={res['mean_loss']:.3f}, ib={res['mean_in_band_pct']:.1f}%)", flush=True)
            if split_line:
                print(split_line, flush=True)
        else:
            if eff > self.best_screen_score:
                self.best_screen_score, self.best_screen_step = eff, int(completed_step)
                if self.best_full720_step < 0:
                    save_deploy_checkpoint(self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step, meta={"eval_mode": "screen", "bench_score": eff, "phase": self.phase})
            print(f"[m6 dev-screen @ step {completed_step}] score={bs_s}/100 safe={res['safe_pct']:.1f}% (loss={res['mean_loss']:.3f})", flush=True)

        ev_row = {
            "step": int(completed_step), "mode": mode_e, "eval_mode": mode_e, "steps": int(steps_e), "n_scale": float(n_scale_e),
            "bench_score": bs, "dev_score": res["dev_score"], "safe_pct": res["safe_pct"],
            "mean_loss": res["mean_loss"], "mean_in_band_pct": res["mean_in_band_pct"],
            "unit_scored_losses": res.get("unit_scored_losses"), "hold_window_split_line": split_line, "t_eval_s": round(t_eval_s, 3),
        }
        with self.eval_history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_clean_metric_json(ev_row), allow_nan=False) + "\n")
        return ev_row, t_eval_s

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        self._write_config_json()
        r_path = self._resolve_resume_path()
        if r_path is not None:
            self.load_checkpoint(r_path)
            print(f"[m6] resumed from {r_path} at step {self.completed_step} ({self.phase})", flush=True)

        tot = int(cfg.planned_total_steps)
        p1_end = int(cfg.phase1_iters) if cfg.stage in ("all", "phase1") else 0
        target_end = min(tot, int(cfg.stop_after)) if cfg.stop_after is not None else tot
        full_set = set(int(s) for s in cfg.full_eval_steps)
        prefetcher = (
            SearchBatchPrefetcher(workers=int(cfg.env_workers), max_prefetch=int(cfg.env_prefetch), steps=int(cfg.episode_steps))
            if (int(cfg.env_workers) > 0 and self.batch_builder is build_batch_for_search_ticket)
            else None
        )
        use_cont_prefetch = (
            prefetcher is not None
            and bool(cfg.handover_curriculum)
            and float(cfg.handover_continuous_scale_prob) > 0.0
            and bool(cfg.b3_fastpath or cfg.shape_bucketing or cfg.cuda_graph_rollout)
        )
        self._cont_prefetcher = (
            _ContinuousScalePrefetcher(
                workers=max(1, min(2, int(cfg.env_workers))),
                max_prefetch=max(2, int(cfg.env_prefetch)),
            )
            if use_cont_prefetch
            else None
        )
        p1_branch_div = 3 if bool(cfg.phase1_best_of_3) else (2 if bool(cfg.phase1_dual_rollout) else 1)

        self._t_start = time.perf_counter()
        last_row: dict[str, Any] = {}
        try:
            for step in range(self.completed_step + 1, target_end + 1):
                in_p1 = (cfg.stage == "phase1") or (cfg.stage == "all" and step <= p1_end)
                if (not in_p1) and self.phase != "phase2":
                    drop_msg = (
                        "dropping Teacher (keeping Aux heads for AAC)"
                        if (cfg.phase2_algo == "aac" and float(cfg.phase2_aux_coef) > 0.0)
                        else "dropping Oracle & Aux heads"
                    )
                    print(f"[m6] phase1 -> phase2 handoff @ step {step - 1}: {drop_msg}", flush=True)
                    self.enter_phase2()

                if prefetcher is not None:
                    for look in range(1, min(int(cfg.env_prefetch), 4) + 1):
                        nxt = step + look
                        if nxt > target_end:
                            break
                        if (cfg.stage == "phase1") or (cfg.stage == "all" and nxt <= p1_end):
                            tkt_nxt = self._sample_phase1_ticket(nxt - 1)
                            t_ctrl_nxt = self._phase1_episode_steps_for_step(nxt)
                            cont_plan = self._plan_continuous_scale_episode(nxt, tkt_nxt, branch_div=p1_branch_div)
                            if cont_plan is None:
                                prefetcher.submit(tkt_nxt, steps=t_ctrl_nxt)
                            elif self._cont_prefetcher is not None:
                                spec_n, b_cont_n, pre_n, quiet_n, seed_n, _ = cont_plan
                                self._cont_prefetcher.submit(
                                    nxt, spec_n, batch_size=b_cont_n, steps=t_ctrl_nxt,
                                    prehistory_steps=pre_n, quiet=quiet_n, seed=seed_n,
                                )
                        else:
                            nxt_p2 = (nxt - p1_end - 1) if cfg.stage == "all" else (nxt - 1)
                            tk2 = self.phase2_ticket_sampler(nxt_p2, cfg)
                            p2_steps = (
                                int(tk2.prehistory_steps) + int(cfg.phase2_horizon) + 1
                                if cfg.phase2_algo == "aac"
                                else int(tk2.prehistory_steps) + int(cfg.phase2_horizon) + resolve_phase2_tail_horizon(nxt_p2, cfg)
                            )
                            prefetcher.submit(SearchTicket(**{**asdict(tk2), "prehistory_steps": 0}), steps=p2_steps)

                ts0 = time.perf_counter()
                if in_p1:
                    p_stu = (
                        phase1_student_prob(step)
                        if (float(cfg.phase1_p_stu_max) == 0.60 and int(cfg.phase1_p_stu_ramp) == 70)
                        else phase1_student_prob(step, p_max=float(cfg.phase1_p_stu_max), ramp=int(cfg.phase1_p_stu_ramp))
                    )
                    lr = phase1_lr_at(step, int(cfg.phase1_iters), float(cfg.phase1_lr), int(cfg.lr_warmup_steps), 0.15)
                    traj, cs = self.phase1_collect(step, p_stu, prefetcher=prefetcher)
                    self.cum_sim_ticks += int(cs["sim_ticks"])
                    self.recent_ring.append(traj)
                    us = self.phase1_update(lr, step=step)
                    row: dict[str, Any] = {
                        "step": step, "iter": step, "phase": "phase1",
                        "elapsed_s": round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2), "ts": round(time.time(), 3),
                        "step_timers": {"t_env_s": round(cs["t_env_s"], 4), "t_rollout_s": round(cs["t_rollout_s"], 4), "t_update_s": round(us["t_update_s"], 4), "t_eval_s": 0.0},
                        "op_cost": cs["op_cost"], "loss_total": us["loss_total"],
                        "loss_pi": us["loss_pi"], "loss_aux": us["loss_aux"], "loss_rma": us["loss_rma"], "mu_abs_max": us["mu_abs_max"],
                        "aux_coef_now": us["aux_coef_now"], "sel_bce_coef_now": us["sel_bce_coef_now"],
                        "cum_sim_ticks": int(self.cum_sim_ticks),
                        "trip_rate": cs["trip_rate"],
                        "aux_sign_acc": us["aux_sign_acc"], "kl_ema": us["kl_ema"], "grad_norm": us["grad_norm"],
                        "pi_over_z": us["pi_over_z"], "sign_agree": us["sign_agree"], "amp_ratio": us["amp_ratio"],
                        "tbh": cs["tbh"], "lr": lr, "p_student": p_stu, "domain": cs["domain"], "family": cs["family"],
                    }
                    for _gk in ("g_norm_pi", "g_norm_aux", "g_norm_sel", "g_pi_share"):
                        if us.get(_gk) is not None:
                            row[_gk] = us[_gk]
                    if us.get("sel_bce") is not None:
                        row["sel_bce"] = us["sel_bce"]
                    if us.get("sel_bg_frac") is not None:
                        row["sel_bg_frac"] = us["sel_bg_frac"]
                    for _pk in ("loss_pair_diff", "pair_diff_sign_agree", "pair_diff_zero_mae", "pair_diff_obs_frac"):
                        if us.get(_pk) is not None:
                            row[_pk] = us[_pk]
                    if cs.get("dual_b_out") is not None:
                        for _dk in (
                            "dual_op_stu", "dual_op_tea", "dual_tea_win_rate", "dual_stu_win_rate", "dual_tie_rate",
                            "dual_mean_regret", "dual_mean_unit_w", "dual_trip_stu", "dual_trip_tea", "dual_b_out",
                            "dual_pub_rst_units", "dual_pub_flip_rate", "dual_pub_flip_hiw_n", "dual_pub_flip_hiw_rate",
                        ):
                            if _dk in cs:
                                row[_dk] = cs[_dk]
                    if cs.get("b3_b_out") is not None:
                        for _bk in (
                            "b3_stu_win", "b3_omni_win", "b3_ora_win", "b3_tie_rate", "b3_all_trip_rate", "b3_surv_win_rate",
                            "b3_ora_eligible_frac", "b3_quiet_ora_blocked", "b3_blind_ora_blocked", "b3_cascade_ora_blocked",
                            "b3_op_stu", "b3_op_omni", "b3_op_ora",
                            "b3_trip_stu", "b3_trip_omni", "b3_trip_ora",
                            "b3_mean_regret", "b3_mean_unit_w", "b3_b_out",
                            "b3_dag_rate", "b3_dag_on_ora_win",
                            "b3_b_comp", "b3_k_ora", "b3_row_savings_frac", "b3_branch1_fref",
                        ):
                            if _bk in cs:
                                row[_bk] = cs[_bk]
                    if int(cs.get("p1_segments", 1)) > 1:
                        row["p1_t_ctrl"] = int(cs["p1_t_ctrl"])
                        row["p1_segments"] = int(cs["p1_segments"])
                    if "t_relabel_s" in cs:
                        row["t_relabel_s"] = round(float(cs["t_relabel_s"]), 4)
                    pz_s = f"{us['pi_over_z']:.3f}" if us["pi_over_z"] is not None else "n/a"
                    sa_s = f"{us['sign_agree']:.3f}" if us["sign_agree"] is not None else "n/a"
                    ax_s = f"{us['aux_sign_acc']:.3f}" if us["aux_sign_acc"] is not None else "n/a"
                    tbh_s = f"{cs['tbh']:.2f}" if (cs["tbh"] is not None and math.isfinite(cs["tbh"])) else "n/a"
                    rma_s = f" rma={us['loss_rma']:.4f}" if (float(cfg.rma_align_coef) > 0.0 or us["loss_rma"] > 0.0) else ""
                    sel_s = (
                        f" sel={us['sel_bce']:.4f}"
                        + (f"(bg={us['sel_bg_frac']:.2f})" if us.get("sel_bg_frac") is not None else "")
                        if us.get("sel_bce") is not None
                        else ""
                    )
                    pair_s = (
                        f" pair={us['loss_pair_diff']:.4f}"
                        + (f"(s={us['pair_diff_sign_agree']:.2f})" if us.get("pair_diff_sign_agree") is not None else "")
                        if us.get("loss_pair_diff") is not None
                        else ""
                    )
                    pub_flip_s = (
                        f" pub_flip={cs['dual_pub_flip_rate']:.2f}"
                        f"(rst={cs['dual_pub_rst_units']}"
                        + (
                            f",hiw={cs['dual_pub_flip_hiw_rate']:.2f}/{cs['dual_pub_flip_hiw_n']}"
                            if int(cs.get("dual_pub_flip_hiw_n", 0)) > 0
                            else ""
                        )
                        + ")"
                        if int(cs.get("dual_pub_rst_units", 0)) > 0
                        else ""
                    )
                    dual_s = (
                        f" dual(stu={cs['dual_op_stu']:.2f}/tea={cs['dual_op_tea']:.2f} "
                        f"tw={cs['dual_tea_win_rate']:.2f} sw={cs['dual_stu_win_rate']:.2f} "
                        f"w={cs['dual_mean_unit_w']:.2f} b={cs['dual_b_out']}{pub_flip_s})"
                        if cs.get("dual_b_out") is not None
                        else ""
                    )
                    b3_s = (
                        f" b3(sw={cs['b3_stu_win']:.2f}/ow={cs['b3_omni_win']:.2f}/cw={cs['b3_ora_win']:.2f} "
                        f"dag={cs.get('b3_dag_rate', 0.0):.2f}({cs.get('b3_dag_on_ora_win', 0.0):.2f}) "
                        f"elig={cs['b3_ora_eligible_frac']:.2f} qb={cs['b3_quiet_ora_blocked']} bb={cs['b3_blind_ora_blocked']}"
                        + (f" cb={cs['b3_cascade_ora_blocked']}" if int(cs.get("b3_cascade_ora_blocked", 0)) > 0 else "")
                        + f" w={cs['b3_mean_unit_w']:.2f} b={cs['b3_b_out']}"
                        + (" fref=1" if int(cs.get("b3_branch1_fref", 0)) else "")
                        + ")"
                        if cs.get("b3_b_out") is not None
                        else ""
                    )
                    lh_s = (
                        f" lh={int(cs['p1_segments'])}x{int(cfg.episode_steps)}"
                        if int(cs.get("p1_segments", 1)) > 1
                        else ""
                    )
                    gpi_s = f" gpi={100.0 * float(us['g_pi_share']):.1f}%" if us.get("g_pi_share") is not None else ""
                    print(
                        f"[m6:p1 step={step}/{tot}] {cs['domain']}({cs['family']}) p_stu={p_stu:.2f} "
                        f"op={cs['op_cost']:.2f} loss={us['loss_total']:.4f} pi/z={pz_s} sign={sa_s} "
                        f"amp={us['amp_ratio']:.2f} mu={us['mu_abs_max']:.2f} tbh={tbh_s} aux={ax_s}{sel_s}{pair_s}{dual_s}{b3_s}{lh_s}{rma_s} "
                        f"gn={us['grad_norm']:.2f}{gpi_s} ticks={self.cum_sim_ticks / 1e6:.2f}M "
                        f"t={time.perf_counter() - ts0:.1f}s",
                        flush=True,
                    )
                elif cfg.phase2_algo == "aac":
                    p2_i = (step - p1_end - 1) if cfg.stage == "all" else (step - 1)
                    lr = _cosine_lr(p2_i, max(1, int(cfg.phase2_iters)), float(cfg.phase2_lr), 0.20, 0.05)
                    rollout, cs = self.phase2_collect_aac(p2_i, prefetcher=prefetcher)
                    self.cum_sim_ticks += int(cs["sim_ticks"])
                    us = self.phase2_update_aac(rollout, lr, p2_i)
                    row = {
                        "step": step, "iter": step, "phase": "phase2", "phase2_algo": "aac",
                        "elapsed_s": round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2), "ts": round(time.time(), 3),
                        "step_timers": {"t_env_s": round(cs["t_env_s"], 4), "t_rollout_s": round(cs["t_rollout_s"], 4), "t_update_s": round(us["t_update_s"], 4), "t_eval_s": 0.0},
                        "op_cost": cs["op_cost"], "loss_total": us["loss_total"],
                        "loss_pi": None, "loss_aux": (us.get("loss_aux") if float(cfg.phase2_aux_coef) > 0.0 else None), "mu_abs_max": us["mu_abs_max"],
                        "cum_sim_ticks": int(self.cum_sim_ticks), "trip_rate": cs["trip_rate"],
                        "aux_sign_acc": (us.get("aux_sign_acc") if float(cfg.phase2_aux_coef) > 0.0 else None), "kl_ema": us["kl_ema"], "grad_norm": us["grad_norm"],
                        "pi_over_z": None, "sign_agree": None, "amp_ratio": None, "tbh": None,
                        "loss_ppo": us["loss_ppo"], "adv_std": cs["adv_std"], "mean_std": cs["mean_std"],
                        "value_loss": us["value_loss"], "explained_var": us["explained_var"],
                        "v_pred_mean": us["v_pred_mean"], "critic_warmup": bool(us["critic_warmup"]),
                        "critic_grad_norm": us["critic_grad_norm"],
                        "kl_outer_pi": us["kl_outer_pi"], "kl_other": us["kl_other"],
                        "lr": lr, "domain": cs["domain"], "family": cs["family"],
                    }
                    wu_s = " [warmup]" if us["critic_warmup"] else ""
                    aux_s = f" aux={us['loss_aux']:.4f}" if (float(cfg.phase2_aux_coef) > 0.0 and us.get("loss_aux") is not None) else ""
                    print(
                        f"[m6:p2-aac step={step}/{tot}] {cs['domain']}({cs['family']}) op={cs['op_cost']:.2f} "
                        f"trip={cs['trip_rate']:.3f} ppo={us['loss_ppo']:.4f} kl={us['kl_ema']:.4f}{aux_s} "
                        f"vloss={us['value_loss']:.4f} ev={us['explained_var']:.3f} adv_std={cs['adv_std']:.3f} "
                        f"std={cs['mean_std']:.3f} gn={us['grad_norm']:.2f}{wu_s} "
                        f"ticks={self.cum_sim_ticks / 1e6:.2f}M t={time.perf_counter() - ts0:.1f}s",
                        flush=True,
                    )
                else:
                    p2_i = (step - p1_end - 1) if cfg.stage == "all" else (step - 1)
                    lr = _cosine_lr(p2_i, max(1, int(cfg.phase2_iters)), float(cfg.phase2_lr), 0.20, 0.05)
                    rollout, cs = self.phase2_collect(p2_i, prefetcher=prefetcher)
                    self.cum_sim_ticks += int(cs["sim_ticks"])
                    us = self.phase2_update(rollout, lr)
                    row = {
                        "step": step, "iter": step, "phase": "phase2",
                        "elapsed_s": round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2), "ts": round(time.time(), 3),
                        "step_timers": {"t_env_s": round(cs["t_env_s"], 4), "t_rollout_s": round(cs["t_rollout_s"], 4), "t_update_s": round(us["t_update_s"], 4), "t_eval_s": 0.0},
                        "op_cost": cs["op_cost"], "tail_horizon": cs["tail_horizon"], "fork_shift": cs["fork_shift"], "tail_cost": cs["tail_cost"], "tail_rank_flip_rate": cs["tail_rank_flip_rate"], "loss_total": us["loss_total"],
                        "loss_pi": None, "loss_aux": None, "mu_abs_max": us["mu_abs_max"],
                        "cum_sim_ticks": int(self.cum_sim_ticks),
                        "trip_rate": cs["trip_rate"],
                        "aux_sign_acc": None, "kl_ema": us["kl_ema"], "grad_norm": us["grad_norm"],
                        "pi_over_z": None, "sign_agree": None, "amp_ratio": None, "tbh": None,
                        "loss_ppo": us["loss_ppo"], "adv_std": cs["adv_std"], "mean_std": cs["mean_std"],
                        "amp_burst_ret_corr": cs["amp_burst_ret_corr"], "amp_burst_restrain_win_rate": cs["amp_burst_restrain_win_rate"],
                        "anchor_beat_rate": cs["anchor_beat_rate"], "anchor_any_beat_rate": cs["anchor_any_beat_rate"], "anchor_op_cost": cs["anchor_op_cost"],
                        "kl_outer_pi": us["kl_outer_pi"], "kl_other": us["kl_other"],
                        "outer_pi_active_ports": cs["outer_pi_active_ports"],
                        "outer_pi_action_spread": cs["outer_pi_action_spread"],
                        "outer_pi_raw_ret_std": cs["outer_pi_raw_ret_std"],
                        "non_outer_pi_raw_ret_std": cs["non_outer_pi_raw_ret_std"],
                        "loss_bc": us["loss_bc"], "teacher_w": us["teacher_w"],
                        "lr": lr, "domain": cs["domain"], "family": cs["family"],
                    }
                    p2_x = (
                        (f" lfork={cs['fork_shift']}" if cs["fork_shift"] > 0 else "")
                        + (f" tail={cs['tail_cost']:.2f} flip={cs['tail_rank_flip_rate']:.2f}" if cs["tail_cost"] is not None and cs["tail_rank_flip_rate"] is not None else "")
                        + (f" burst_r={cs['amp_burst_ret_corr']:+.2f} rwin={cs['amp_burst_restrain_win_rate']:.2f}" if cs["amp_burst_ret_corr"] is not None else "")
                        + (f" anc_beat={cs['anchor_beat_rate']:.2f} anc_any={cs['anchor_any_beat_rate']:.2f} anc_op={cs['anchor_op_cost']:.2f}" if cs["anchor_beat_rate"] is not None else "")
                        + (f" bc={us['loss_bc']:.4f} tw={us['teacher_w']:.2f}" if us["teacher_w"] > 0.0 else "")
                    ) + (
                        f" opi_p={cs['outer_pi_active_ports']}"
                        + (f" opi_sp={cs['outer_pi_action_spread']:.4f}" if cs["outer_pi_action_spread"] is not None else "")
                        + (f" opi_rstd={cs['outer_pi_raw_ret_std']:.3f}" if cs["outer_pi_raw_ret_std"] is not None else "")
                        + (f" kl_opi={us['kl_outer_pi']:.4f}" if us["kl_outer_pi"] is not None else "")
                        if (cs["outer_pi_active_ports"] > 0 or us["kl_outer_pi"] is not None or cs["outer_pi_raw_ret_std"] is not None) else ""
                    )
                    print(
                        f"[m6:p2 step={step}/{tot}] {cs['domain']}({cs['family']}) op={cs['op_cost']:.2f} "
                        f"trip={cs['trip_rate']:.3f} ppo={us['loss_ppo']:.4f} kl={us['kl_ema']:.4f} "
                        f"adv_std={cs['adv_std']:.3f} std={cs['mean_std']:.3f} mu={us['mu_abs_max']:.2f} "
                        f"gn={us['grad_norm']:.2f} ticks={self.cum_sim_ticks / 1e6:.2f}M{p2_x} "
                        f"t={time.perf_counter() - ts0:.1f}s",
                        flush=True,
                    )

                self.completed_step = step
                if (int(cfg.save_every) > 0 and step % int(cfg.save_every) == 0) or step in (p1_end, target_end) or step in full_set:
                    self.save_checkpoint(step)

                t_ev = 0.0
                if step in full_set and step not in self._full_eval_done:
                    _, t_ev = self.run_eval(step, full_720=True)
                elif int(cfg.eval_every) > 0 and step % int(cfg.eval_every) == 0:
                    _, t_ev = self.run_eval(step, full_720=False)
                if t_ev > 0.0:
                    row["step_timers"]["t_eval_s"] = round(t_ev, 4)
                    row["elapsed_s"] = round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2)

                with self.metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(_clean_metric_json(row), allow_nan=False) + "\n")
                last_row = row

            if self.completed_step > 0:
                self.save_checkpoint(self.completed_step)
        finally:
            if prefetcher is not None:
                prefetcher.close()
            if self._cont_prefetcher is not None:
                self._cont_prefetcher.close()
                self._cont_prefetcher = None

        return {
            "completed_step": int(self.completed_step), "phase": str(self.phase),
            "best_screen_score": (float(self.best_screen_score) if self.best_screen_step > 0 else None),
            "best_screen_step": int(self.best_screen_step),
            "best_full720_score": (float(self.best_full720_score) if self.best_full720_step > 0 else None),
            "best_full720_step": int(self.best_full720_step), "last_metrics": last_row,
        }


__all__ = [
    "BLIND_START", "BLIND_WEIGHT", "M6TrainConfig", "M6Trainer", "build_m6_optimizer", "build_phase2_optimizer",
    "phase1_lr_at", "phase1_student_prob", "phase2_ema_tau", "phase2_teacher_weight",
    "resolve_micro_batch", "resolve_phase2_fork_shift", "resolve_phase2_tail_horizon", "resolve_relabel_micro_batch",
    "run_m6_dev_eval",
    "sample_phase2_ticket", "should_use_grad_ckpt",
]
