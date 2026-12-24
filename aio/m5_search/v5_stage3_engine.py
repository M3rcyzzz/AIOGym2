"""Unified M.5 V5 Stage 3a (Performance-Gated On-Policy PPO + Per-Regime Kickstart) ->
Explicit Stage 3b (100% Teacher-Free Pure Closed-Loop RL) Engine & End-to-End Orchestrator.

Constitutional & algorithmic guarantees:
  1. **100% Autonomous On-Policy PPO**:
       - Collects trajectories strictly via `rollout_m5_batch(..., rollout_source="autonomous_student")`
         on fresh multi-domain tickets from `sample_search_ticket(..., prioritize_long_cross=True)`
         within `M5_TRAIN_SEED_MIN..M5_TRAIN_SEED_MAX` (ZERO DEV / Frozen Bench peeking!).
       - Passes detached `(kickstart_act, kickstart_mask, kickstart_alpha=alpha_r)` into
         `ppo_update_m5`, NEVER touching `raw_act`, `logp_old`, `logp_new`, `ratio`, `adv`, or
         `ppo_update_mask`.
  2. **Per-Regime Performance-Gated Teacher Withdrawal (Comment #18 Compliant)**:
       - Driven strictly by `RegimeWithdrawalTracker` with `auto_lock_stage3b=False` by default,
         updated via paired CRN fresh-train probes (`run_paired_fresh_train_probe`, `min(8, B)`
         units, `H_eval = min(256, ep_steps)`).
       - Queries `CausalTeacherBank` on **student-visited states** ONLY when
         `(not tracker.force_teacher_free) and (alpha_r > 0.0)`, enforcing Art. 3 blind/partial
         identifiability (`compute_art3_identifiable_mask`) and silent-sensor-fault masking
         (`compute_obs_clean_mask`).
       - Executes ZERO teacher calls on already-withdrawn regimes (except 1-in-16 audit probes).
  3. **Explicit Stage 3b Teacher-Free Transition**:
       - Triggered strictly at explicit `stage3b_start_iter` via
         `tracker.enter_teacher_free_phase()`.
       - Immediately releases teacher models from GPU (`teacher_bank.release_gpu()` / CPU drop +
         `torch.cuda.empty_cache()`), exports `actor_stage3b_start.pt`, logs a Pure-DEV baseline
         to `stage3b_entry_eval.json`, and runs all remaining iterations strictly with
         `kickstart_alpha == 0.0` and `teacher_calls_step == 0`.
  4. **Optional Handback-Consistent Fork Search Auxiliary Step (`beta_search >= 0.0`)**:
       - Runs compact `search_at_fork(handback_consistent_eval=True)` on student-visited
         disagreement/high-loss roots every `handback_search_every` iterations, dropping ALL
         teacher candidates whenever `alpha_r == 0.0` or `tracker.force_teacher_free`.
  5. **100% Pure-Neural Zero-Formula Deploy & Full Compute Accounting**:
       - Exports `actor.pt`, `best_actor.pt`, `best_full720.pt`, and `actor_stage3b_start.pt`
         strictly via `export_deploy_actor_checkpoint` (zero teacher/oracle/critic/aux keys!).
       - Persists `ComputeLedger`, `RegimeWithdrawalTracker`, policy, EMA, critic, aux, optimizer,
         and LR scheduler inside `last.pt` for seamless pre-24h Blackwell G4 `--resume`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
    M5AuxSysIDHeads,
    M5Config,
    M5Policy,
    M5State,
    M5TrainWrapper,
    m5_model_name,
    m5_model_size,
)
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    format_hold_window_split_line,
    load_hold_pre32_mask,
    summarize_hold_window_split,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    M5_TRAIN_SEED_MAX,
    M5_TRAIN_SEED_MIN,
    PRIV_DIM_V5,
    M5Ticket,
    M5TrainConfig,
    RolloutBuffer,
    _build_training_prior,
    _incumbent_prehistory_action,
    _resolve_device,
    ppo_update_m5,
    rollout_m5_batch,
    run_m5_dev_eval,
    save_torch_atomic,
    write_text_atomic,
)
from aio.m4.obs_v2 import (
    ObsV2State,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m4.rl_v5 import update_ema
from aio.m5_search.disagreement_roots import (
    DisagreementRootConfig,
    DisagreementRootScorer,
    ROOT_SOURCE_DISAGREEMENT,
    ROOT_SOURCE_RANDOM_FLOOR,
)
from aio.m5_search.engine import (
    SearchBatchPrefetcher,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.fork_search import SearchConfig, search_at_fork
from aio.m5_search.policy_init import (
    apply_safe_near_zero_action_init,
    export_deploy_actor_checkpoint,
)
from aio.m5_search.regime_withdrawal import (
    RegimeKey,
    RegimeWithdrawalConfig,
    RegimeWithdrawalTracker,
    regime_key_from_ticket,
    run_paired_fresh_train_probe,
)
from aio.m5_search.stage1_dagger import (
    M5Stage1DaggerTrainer,
    Stage1DaggerConfig,
    _resolve_stage1_chunk_units,
)
from aio.m5_search.teacher_bank import (
    CausalTeacherBank,
    ComputeLedger,
    TeacherAssignment,
    TeacherKind,
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    compute_outer_pi_sp_mask,
    splitmix64_float,
    splitmix64_key,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import ProcessBatch, SimState


# ==============================================================================
# JSON Sanitization & Helper Utilities
# ==============================================================================
def _sanitize_json_tree(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(v) for v in obj]
    return obj


def _strip_orig_mod(key: str) -> str:
    parts = [p for p in str(key).split(".") if p != "_orig_mod"]
    return ".".join(parts)


def _cosine_lr_multiplier(
    step_idx: int,
    total_steps: int,
    *,
    min_ratio: float,
    warmup_frac: float,
) -> float:
    tot = max(1, int(total_steps))
    w_steps = max(1, int(round(tot * float(warmup_frac))))
    if step_idx < w_steps:
        return float(step_idx + 1) / float(w_steps)
    prog = min(1.0, float(step_idx - w_steps) / float(max(1, tot - w_steps)))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_ratio) + (1.0 - float(min_ratio)) * cos_v


def _search_ticket_to_m5_ticket(tkt: SearchTicket) -> M5Ticket:
    """Convert a `SearchTicket` (including `hflash_mother`) into an `M5Ticket` for `rollout_m5_batch`."""
    return M5Ticket(
        step_idx=int(tkt.iter_idx),
        domain=tkt.domain,  # type: ignore[arg-type]
        domain_draw_idx=int(tkt.domain_draw_idx),
        family=str(tkt.family),
        shape=str(tkt.shape),
        dims=tkt.dims,
        comp_z=tkt.comp_z,
        comp_topology=tkt.comp_topology,
        prior_mode=tkt.prior_mode,
        prehistory_steps=int(tkt.prehistory_steps),
        prehistory_mode=str(tkt.prehistory_mode),
        quiet=bool(tkt.quiet),
        use_work_order=bool(tkt.use_work_order),
        batch_size=int(tkt.batch_size),
        env_seed=int(tkt.env_seed),
        wo_seed=int(tkt.wo_seed),
        action_seed=int(tkt.search_seed),
    )


def _fork_obs_dict(obs: Mapping[str, Any], g: int, b: int) -> dict[str, Any]:
    if g <= 1:
        return dict(obs)
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == b:
            out[k] = v.repeat_interleave(g, dim=0)
        else:
            out[k] = v
    return out


def _slice_obs_dict(obs: Mapping[str, Any], sl: slice, b: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == b:
            out[k] = v[sl]
        else:
            out[k] = v
    return out


def _select_obs_v2_state(st: ObsV2State, idx: Union[slice, torch.Tensor]) -> ObsV2State:
    return ObsV2State(
        prev_cv=st.prev_cv[idx].detach().clone(),
        prev_cv_valid=st.prev_cv_valid[idx].detach().clone(),
        prev_ref=st.prev_ref[idx].detach().clone(),
        prev_dy_tol=st.prev_dy_tol[idx].detach().clone(),
        prev_dy_valid=st.prev_dy_valid[idx].detach().clone(),
        flat_run=st.flat_run[idx].detach().clone(),
        prev_mv_acc=st.prev_mv_acc[idx].detach().clone(),
        prev_mv_valid=st.prev_mv_valid[idx].detach().clone(),
        act_slip_ema=st.act_slip_ema[idx].detach().clone(),
    )


def _format_regime_key(key: RegimeKey) -> str:
    dom, bucket, wired, is_blind = key
    return f"{dom}|{bucket}|wired={int(wired)}|blind={int(is_blind)}"


def _extract_policy_sd_from_checkpoint(ck: Mapping[str, Any]) -> tuple[dict[str, torch.Tensor], Optional[dict[str, torch.Tensor]]]:
    """Extract clean `M5Policy` state_dict and optional `M5AuxSysIDHeads` state_dict from any M.5 checkpoint."""
    aux_sd: Optional[dict[str, torch.Tensor]] = None
    if isinstance(ck.get("aux_heads_state_dict"), Mapping):
        aux_sd = {_strip_orig_mod(k): v for k, v in ck["aux_heads_state_dict"].items()}

    # 1. Stage 3 / pure-RL checkpoint with explicit `ema_state_dict`
    if isinstance(ck.get("ema_state_dict"), Mapping):
        pol_sd = {_strip_orig_mod(k): v for k, v in ck["ema_state_dict"].items()}
        if aux_sd is None and isinstance(ck.get("wrapper_state_dict"), Mapping):
            ext_aux = {
                _strip_orig_mod(k)[len("aux_heads.") :]: v
                for k, v in ck["wrapper_state_dict"].items()
                if _strip_orig_mod(k).startswith("aux_heads.")
            }
            if ext_aux:
                aux_sd = ext_aux
        return pol_sd, aux_sd

    # 2. Deploy actor checkpoint (`actor.pt`, `best_actor.pt`, `best_full720.pt`)
    for key in ("policy_state_dict", "state_dict"):
        if isinstance(ck.get(key), Mapping):
            raw = ck[key]
            clean = {_strip_orig_mod(k): v for k, v in raw.items()}
            if any(k.startswith("policy.") for k in clean):
                clean = {k[len("policy.") :]: v for k, v in clean.items() if k.startswith("policy.")}
            return clean, aux_sd

    # 3. Stage 1 / Stage 2 `last.pt` (`M5SearchTrainWrapper` / `M5TrainWrapper`)
    if isinstance(ck.get("wrapper_state_dict"), Mapping):
        wsd = {_strip_orig_mod(k): v for k, v in ck["wrapper_state_dict"].items()}
        ema_sub = {k[len("ema_policy.") :]: v for k, v in wsd.items() if k.startswith("ema_policy.")}
        pol_sub = {k[len("policy.") :]: v for k, v in wsd.items() if k.startswith("policy.")}
        if aux_sd is None:
            ext_aux = {k[len("aux_heads.") :]: v for k, v in wsd.items() if k.startswith("aux_heads.")}
            if ext_aux:
                aux_sd = ext_aux
        chosen = ema_sub if ema_sub else pol_sub
        if chosen:
            return chosen, aux_sd

    raise ValueError(
        f"Checkpoint does not contain recognizable M5Policy weights; keys={sorted(ck.keys())[:12]}"
    )


def load_init_weights_into_stage3(
    path: Union[str, Path],
    wrapper: M5TrainWrapper,
    ema_policy: M5Policy,
    *,
    ledger: Optional[ComputeLedger] = None,
    inherit_ledger: bool = False,
) -> dict[str, Any]:
    """Load initial student policy (and optional aux_heads / ledger) from a Stage 1 / Stage 2 / actor ckpt."""
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Initial weights checkpoint not found: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type {type(ck).__name__} at {ckpt_path}")

    pol_sd, aux_sd = _extract_policy_sd_from_checkpoint(ck)
    wrapper.policy.load_state_dict(pol_sd, strict=True)
    ema_policy.load_state_dict(pol_sd, strict=True)

    loaded_aux = False
    if aux_sd is not None and wrapper.aux_heads is not None:
        try:
            wrapper.aux_heads.load_state_dict(aux_sd, strict=True)
            loaded_aux = True
        except RuntimeError:
            loaded_aux = False

    loaded_ledger = False
    if inherit_ledger and ledger is not None and isinstance(ck.get("compute_ledger"), Mapping):
        ledger.load_state_dict(ck["compute_ledger"])
        loaded_ledger = True

    return {
        "source_path": str(ckpt_path),
        "source_step": int(ck.get("step", ck.get("checkpoint_step", 0)) or 0),
        "loaded_aux_heads": loaded_aux,
        "loaded_ledger": loaded_ledger,
    }


# ==============================================================================
# Configuration
# ==============================================================================
@dataclass
class V5Stage3Config:
    """Configuration for M.5 V5 Stage 3a (Performance-Gated PPO) -> Explicit Stage 3b (Teacher-Free RL)."""

    out_dir: str = "runs/m5_v5"

    # Architecture (V5.1 default: medium + clean_readout=True, use_intent_memory=False, n_refine_steps=0)
    size: str = "medium"
    temporal_mode: Literal["gru_ms", "gated_linear"] = "gated_linear"
    pair_mem_mode: Literal["fixed_stats", "learned_gated"] = "learned_gated"
    use_intent_memory: bool = False
    clean_readout: bool = True
    n_refine_steps: Optional[int] = None
    window: int = 128
    patch: int = 8
    refresh: int = 8
    deadband: float = 0.0
    sigma_min: float = 0.15
    sigma_max: float = 0.35
    use_temporal_transformer: bool = True
    grad_ckpt: bool = False
    bf16: Optional[bool] = None
    safe_init_gain: float = 0.02

    # Stage 3a -> Explicit Stage 3b Schedule
    stage3a_iters: int = 180
    stage3b_iters: int = 100
    stage3b_start_iter: Optional[int] = None

    # Multi-domain Hflash episodes & shape-adaptive budgets
    batch_size: int = 32
    max_batch_24: int = 24
    max_batch_48: int = 12
    max_batch_mech: int = 16
    max_batch_mech_heavy: int = 8
    max_batch_comp: int = 12
    max_batch_mother: int = 8
    micro_batch: int = 64
    micro_batch_48: int = 16
    time_chunk: int = 128
    time_chunk_48: int = 64
    episode_steps: int = 192
    max_prehistory: int = 96
    groups: int = 4
    use_work_order: bool = True
    use_mother_graph: bool = True
    prioritize_long_cross: bool = True
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"

    # Causal Teacher Bank & Per-Regime Withdrawal (Comment #18: auto_lock_stage3b=False default!)
    omniplan_dir: Optional[str] = None
    allow_partial_oracle: bool = False
    oracle_prob: float = 0.50
    fault_static_mpc_prob: float = 0.20
    oracle_replan_every: int = 2
    compile_omniplan_step: bool = False
    fast_fp32_clip: bool = False
    env_prefetch: bool = False
    env_workers: int = 2
    relabel_chunk_units: Optional[int] = None
    alpha_max: float = 0.25
    smooth_alpha_ceiling: bool = True
    late_warmup_choices: tuple[int, ...] = (0, 96, 224, 352)
    min_stage1_full720_score: Optional[float] = None
    kickstart_huber_beta: float = 0.08
    probe_every: int = 4
    probe_withdrawn_audit_every: int = 16
    probe_max_units: int = 8
    probe_max_steps: int = 256
    withdrawal_min_probes: int = 5
    withdrawal_ema_beta: float = 0.30
    auto_lock_stage3b: bool = False

    # Optional Handback-Consistent Fork Search Aux Step (`search_at_fork(handback_consistent_eval=True)`)
    beta_search: float = 0.0
    handback_search_every: int = 8
    handback_search_units: int = 4
    handback_search_candidates: int = 12
    handback_search_horizon: int = 48
    handback_search_huber_beta: float = 0.08
    handback_random_floor_frac: float = 0.20
    handback_refractory_ticks: int = 16
    handback_enable_qgap_screen: bool = True
    stage3b_disable_handback_search: bool = False

    # On-Policy PPO + Privileged Critic + AuxSysID Hyperparameters
    use_critic: bool = True
    use_aux_sysid: bool = True
    ppo_epochs: int = 2
    det_blind_fork: bool = True
    probe_fork: bool = False
    normalize_critic_targets: bool = True
    refresh_cache_policy: Literal["fp32", "bf16", "recompute"] = "fp32"
    tile_axial_c: int = 0
    lr: float = 1e-4
    lr_min_ratio: float = 0.15
    warmup_frac: float = 0.04
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_tau: float = 0.05
    cost_scale: float = 2.0
    gamma: float = 0.992
    gae_lambda: float = 0.95
    gae_mix: float = 0.5
    tail_mask_steps: int = 64
    return_segment_steps: int = 0
    trip_mode: Literal["absorbing_lex", "absorbing"] = "absorbing_lex"
    surv_weight: float = 1.5
    surv_clip: float = 2.0
    cvar_weight: float = 0.25
    adv_clip: float = 3.0
    clip_eps: float = 0.15
    dual_clip: float = 3.0
    beta_kl: float = 0.01
    ent_coef: float = 0.001
    w_critic: float = 0.5
    w_aux: float = 0.08

    # Execution, Pure-DEV Eval, Init, Checkpoints & Resume
    seed: int = 5001
    device: str = "auto"
    log_every: int = 1
    save_every: int = 25
    eval_every: int = 25
    eval_steps: int = 384
    eval_n_scale: float = 0.5
    eval_suites: tuple[str, ...] = DEV_DIAG_SUITE_ORDER
    full_eval_every: int = 100
    full_eval_milestones: tuple[int, ...] = ()
    full_eval_steps: int = 720
    full_eval_n_scale: float = 1.0
    final_full_eval: bool = False
    init_from: Optional[str] = None
    resume: Optional[str] = None
    stop_after: Optional[int] = None
    step_offset: int = 0
    planned_total_steps: Optional[int] = None
    append_logs: bool = False

    def __post_init__(self) -> None:
        if self.size not in M5_SIZES:
            raise ValueError(f"Unsupported size={self.size!r}; valid: {tuple(M5_SIZES.keys())}")
        if self.temporal_mode not in ("gru_ms", "gated_linear"):
            raise ValueError(f"Unsupported temporal_mode={self.temporal_mode!r}")
        if self.pair_mem_mode not in ("fixed_stats", "learned_gated"):
            raise ValueError(f"Unsupported pair_mem_mode={self.pair_mem_mode!r}")
        if int(self.stage3a_iters) < 0 or int(self.stage3b_iters) < 0:
            raise ValueError("stage3a_iters and stage3b_iters must be >= 0")
        if int(self.stage3a_iters) + int(self.stage3b_iters) < 1:
            raise ValueError("Total Stage 3 iterations (stage3a_iters + stage3b_iters) must be >= 1")
        if self.stage3b_start_iter is not None:
            s3b = int(self.stage3b_start_iter)
            if s3b < 0 or s3b > self.total_iters:
                raise ValueError(
                    f"stage3b_start_iter={s3b} must be in [0, {self.total_iters}]"
                )
        if int(self.episode_steps) < 1:
            raise ValueError(f"episode_steps must be >= 1, got {self.episode_steps!r}")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if int(self.groups) < 1:
            raise ValueError(f"groups must be >= 1, got {self.groups!r}")
        if float(self.alpha_max) < 0.0 or not math.isfinite(float(self.alpha_max)):
            raise ValueError(f"alpha_max must be finite and >= 0, got {self.alpha_max!r}")
        if float(self.beta_search) < 0.0 or not math.isfinite(float(self.beta_search)):
            raise ValueError(f"beta_search must be finite and >= 0, got {self.beta_search!r}")
        if int(self.probe_every) < 0:
            raise ValueError(f"probe_every must be >= 0, got {self.probe_every!r}")
        if int(self.probe_withdrawn_audit_every) < 1:
            raise ValueError(
                f"probe_withdrawn_audit_every must be >= 1, got {self.probe_withdrawn_audit_every!r}"
            )
        if int(self.step_offset) < 0:
            raise ValueError(f"step_offset must be >= 0, got {self.step_offset!r}")
        if int(self.env_workers) < 1:
            raise ValueError(f"env_workers must be >= 1, got {self.env_workers!r}")
        if not (0.0 <= float(self.handback_random_floor_frac) <= 1.0):
            raise ValueError(
                f"handback_random_floor_frac must be in [0, 1], got {self.handback_random_floor_frac!r}"
            )
        if int(self.handback_refractory_ticks) < 0:
            raise ValueError(
                f"handback_refractory_ticks must be >= 0, got {self.handback_refractory_ticks!r}"
            )
        if self.relabel_chunk_units is not None and int(self.relabel_chunk_units) < 1:
            raise ValueError(f"relabel_chunk_units must be None or >= 1, got {self.relabel_chunk_units!r}")
        if self.min_stage1_full720_score is not None and (not math.isfinite(float(self.min_stage1_full720_score))):
            raise ValueError(
                f"min_stage1_full720_score must be None or finite, got {self.min_stage1_full720_score!r}"
            )
        lw_norm = tuple(int(x) for x in self.late_warmup_choices)
        if any(x < 0 for x in lw_norm):
            raise ValueError(f"late_warmup_choices entries must be >= 0, got {lw_norm!r}")
        self.late_warmup_choices = lw_norm
        self.full_eval_milestones = tuple(sorted({int(m) for m in self.full_eval_milestones if int(m) > 0}))

    @property
    def total_iters(self) -> int:
        return int(self.stage3a_iters) + int(self.stage3b_iters)

    @property
    def effective_stage3b_start_iter(self) -> Optional[int]:
        """0-based Stage 3 local iteration where explicit Stage 3b begins, or None if Stage 3b is disabled."""
        if self.stage3b_start_iter is not None:
            return int(self.stage3b_start_iter)
        if int(self.stage3b_iters) > 0:
            return int(self.stage3a_iters)
        return None

    @property
    def total_planned_steps(self) -> int:
        if self.planned_total_steps is not None:
            return int(self.planned_total_steps)
        return int(self.step_offset) + self.total_iters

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
            n_refine_steps=self.n_refine_steps,
            temporal_mode=self.temporal_mode,
            pair_mem_mode=self.pair_mem_mode,
            use_intent_memory=bool(self.use_intent_memory),
            clean_readout=bool(self.clean_readout),
        )

    def to_m5_train_config(self) -> M5TrainConfig:
        return M5TrainConfig(
            out_dir=str(self.out_dir),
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
            clean_readout=bool(self.clean_readout),
            n_refine_steps=self.n_refine_steps,
            refresh_cache_policy=self.refresh_cache_policy,
            tile_axial_c=int(self.tile_axial_c),
            steps=int(self.episode_steps),
            groups=int(self.groups),
            batch=int(self.batch_size),
            max_batch_24=int(self.max_batch_24),
            max_batch_48=int(self.max_batch_48),
            max_batch_mech=int(self.max_batch_mech),
            max_batch_mech_heavy=int(self.max_batch_mech_heavy),
            max_batch_comp=int(self.max_batch_comp),
            micro_batch=int(self.micro_batch),
            micro_batch_48=int(self.micro_batch_48),
            time_chunk=int(self.time_chunk),
            time_chunk_48=int(self.time_chunk_48),
            max_prehistory=int(self.max_prehistory),
            use_critic=bool(self.use_critic),
            use_aux_sysid=bool(self.use_aux_sysid),
            use_work_order=bool(self.use_work_order),
            ppo_epochs=int(self.ppo_epochs),
            det_blind_fork=bool(self.det_blind_fork),
            probe_fork=bool(self.probe_fork),
            normalize_critic_targets=bool(self.normalize_critic_targets),
            lr=float(self.lr),
            lr_min_ratio=float(self.lr_min_ratio),
            warmup_frac=float(self.warmup_frac),
            weight_decay=float(self.weight_decay),
            grad_clip=float(self.grad_clip),
            ema_tau=float(self.ema_tau),
            cost_scale=float(self.cost_scale),
            gamma=float(self.gamma),
            gae_lambda=float(self.gae_lambda),
            gae_mix=float(self.gae_mix),
            tail_mask_steps=int(self.tail_mask_steps),
            return_segment_steps=int(self.return_segment_steps),
            trip_mode=self.trip_mode,
            surv_weight=float(self.surv_weight),
            surv_clip=float(self.surv_clip),
            cvar_weight=float(self.cvar_weight),
            adv_clip=float(self.adv_clip),
            clip_eps=float(self.clip_eps),
            dual_clip=float(self.dual_clip),
            beta_kl=float(self.beta_kl),
            ent_coef=float(self.ent_coef),
            w_critic=float(self.w_critic),
            w_aux=float(self.w_aux),
            iters=self.total_planned_steps,
            seed=int(self.seed),
            device=str(self.device),
            bf16=self.bf16,
            guard_mode=self.guard_mode,
            eval_every=int(self.eval_every),
            eval_steps=int(self.eval_steps),
            eval_n_scale=float(self.eval_n_scale),
            eval_suites=tuple(self.eval_suites),
            full_eval_every=int(self.full_eval_every),
            full_eval_steps=int(self.full_eval_steps),
            full_eval_n_scale=float(self.full_eval_n_scale),
            final_full_eval=bool(self.final_full_eval),
        )

    def to_ticket_config(self) -> SearchDistillConfig:
        return SearchDistillConfig(
            size=self.size,
            batch_size=int(self.batch_size),
            max_batch_24=int(self.max_batch_24),
            max_batch_48=int(self.max_batch_48),
            max_batch_mech=int(self.max_batch_mech),
            max_batch_mech_heavy=int(self.max_batch_mech_heavy),
            max_batch_comp=int(self.max_batch_comp),
            max_batch_mother=int(self.max_batch_mother),
            episode_steps=int(self.episode_steps),
            max_prehistory=int(self.max_prehistory),
            use_work_order=bool(self.use_work_order),
            use_mother_graph=bool(self.use_mother_graph),
            prioritize_long_cross=bool(self.prioritize_long_cross),
            guard_mode=self.guard_mode,
            seed=int(self.seed),
        )

    def to_withdrawal_config(self) -> RegimeWithdrawalConfig:
        return RegimeWithdrawalConfig(
            alpha_max=float(self.alpha_max),
            min_probes=int(self.withdrawal_min_probes),
            ema_beta=float(self.withdrawal_ema_beta),
            auto_lock_stage3b=bool(self.auto_lock_stage3b),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_suites"] = list(self.eval_suites)
        d["full_eval_milestones"] = list(self.full_eval_milestones)
        d["late_warmup_choices"] = list(self.late_warmup_choices)
        d["iters"] = int(self.total_planned_steps)
        d["stage3b_start_iter"] = self.effective_stage3b_start_iter
        return d


# ==============================================================================
# Stage 3a -> Explicit Stage 3b Unified Engine
# ==============================================================================
class V5Stage3Engine:
    """Unified M.5 V5 Stage 3a (Performance-Gated PPO) -> Explicit Stage 3b (Teacher-Free RL) Engine."""

    def __init__(
        self,
        cfg: V5Stage3Config,
        *,
        teacher_bank: Optional[CausalTeacherBank] = None,
        initial_ledger: Optional[ComputeLedger] = None,
        initial_policy: Optional[M5Policy] = None,
        initial_aux_heads: Optional[M5AuxSysIDHeads] = None,
        initial_best: Optional[Mapping[str, Any]] = None,
        ticket_sampler: Optional[Callable[[int, SearchDistillConfig], SearchTicket]] = None,
        batch_builder: Optional[
            Callable[..., tuple[ProcessBatch, SimState, dict[str, Any]]]
        ] = None,
    ) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.use_bf16 = (
            (self.device.type == "cuda")
            if cfg.bf16 is None
            else bool(cfg.bf16 and self.device.type == "cuda")
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.m5_cfg = cfg.to_m5_config()
        self.m5_train_cfg = cfg.to_m5_train_config()
        self.ticket_cfg = cfg.to_ticket_config()
        self.ticket_sampler = sample_search_ticket if ticket_sampler is None else ticket_sampler
        self.batch_builder = build_batch_for_search_ticket if batch_builder is None else batch_builder

        self.out_dir = Path(cfg.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last_ckpt_path = self.out_dir / "last.pt"
        self.actor_ckpt_path = self.out_dir / "actor.pt"
        self.best_actor_ckpt_path = self.out_dir / "best_actor.pt"
        self.best_full720_ckpt_path = self.out_dir / "best_full720.pt"
        self.actor_stage3b_start_path = self.out_dir / "actor_stage3b_start.pt"
        self.stage3b_entry_eval_path = self.out_dir / "stage3b_entry_eval.json"
        self.best_eval_path = self.out_dir / "best_eval.json"
        self.best_full720_eval_path = self.out_dir / "best_full720_eval.json"
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.eval_history_path = self.out_dir / "eval_history.jsonl"

        torch.manual_seed(int(cfg.seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(cfg.seed))

        self.wrapper = M5TrainWrapper(
            self.m5_cfg,
            priv_dim=PRIV_DIM_V5,
            use_critic=bool(cfg.use_critic),
        ).to(self.device)
        apply_safe_near_zero_action_init(
            self.wrapper.policy,
            gain=float(cfg.safe_init_gain),
        )
        self.ema_policy = M5Policy(self.m5_cfg).to(self.device)
        self.ema_policy.load_state_dict(self.wrapper.policy.state_dict(), strict=True)
        self.ema_policy.eval()
        self.wrapper.policy._cache_ema_tag = "online"  # type: ignore[attr-defined]
        self.ema_policy._cache_ema_tag = "ema"  # type: ignore[attr-defined]

        self.ledger: ComputeLedger = (
            ComputeLedger.from_dict(initial_ledger.to_dict())
            if initial_ledger is not None
            else ComputeLedger()
        )
        self.tracker = RegimeWithdrawalTracker(cfg.to_withdrawal_config())

        # Load initial weights from in-memory handoff or --init-from checkpoint
        self.init_info: Optional[dict[str, Any]] = None
        if initial_policy is not None:
            pol_sd = {k: v.detach().to(device=self.device).clone() for k, v in initial_policy.state_dict().items()}
            self.wrapper.policy.load_state_dict(pol_sd, strict=True)
            self.ema_policy.load_state_dict(pol_sd, strict=True)
            if initial_aux_heads is not None and self.wrapper.aux_heads is not None:
                try:
                    self.wrapper.aux_heads.load_state_dict(initial_aux_heads.state_dict(), strict=True)
                except RuntimeError:
                    pass
            self.init_info = {"source": "in_memory_handoff"}
        elif cfg.init_from is not None and str(cfg.init_from).strip() != "":
            self.init_info = load_init_weights_into_stage3(
                cfg.init_from,
                self.wrapper,
                self.ema_policy,
                ledger=self.ledger,
                inherit_ledger=(initial_ledger is None),
            )

        # Only construct/retain teacher_bank when Stage 3a is active! Pure Stage 3b starts teacher-free.
        self.stage3b_start_iter: Optional[int] = cfg.effective_stage3b_start_iter
        pure_stage3b_mode = (self.stage3b_start_iter == 0)
        if pure_stage3b_mode:
            self.teacher_bank: Optional[CausalTeacherBank] = None
        elif teacher_bank is not None:
            self.teacher_bank = teacher_bank
        else:
            self.teacher_bank = CausalTeacherBank(
                omniplan_dir=cfg.omniplan_dir,
                device=self.device,
                use_bf16=self.use_bf16,
                compile_omniplan_step=bool(cfg.compile_omniplan_step),
                fast_fp32_clip=bool(cfg.fast_fp32_clip),
                seed=int(cfg.seed),
                oracle_prob=float(cfg.oracle_prob),
                allow_partial_oracle=bool(cfg.allow_partial_oracle),
                fault_static_mpc_prob=float(cfg.fault_static_mpc_prob),
                oracle_replan_every=int(cfg.oracle_replan_every),
            )

        self.handback_root_scorer = DisagreementRootScorer(
            DisagreementRootConfig(
                refresh=max(1, int(cfg.refresh)),
                random_fork_floor_frac=float(cfg.handback_random_floor_frac),
                refractory_ticks=int(cfg.handback_refractory_ticks),
                gamma=float(cfg.gamma),
                guard_mode=str(cfg.guard_mode),
                enable_qgap_screen=bool(cfg.handback_enable_qgap_screen),
                qgap_micro_horizon=max(4, min(16, int(cfg.episode_steps) // 2)),
            )
        )

        self.optimizer = torch.optim.AdamW(
            self.wrapper.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            betas=(0.9, 0.99),
        )
        total_s3 = max(1, int(cfg.total_iters))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda ep: _cosine_lr_multiplier(
                ep,
                total_s3,
                min_ratio=float(cfg.lr_min_ratio),
                warmup_frac=float(cfg.warmup_frac),
            ),
        )

        self._rng = random.Random(int(cfg.seed) ^ 0x51A6E303)
        self.step_offset: int = int(cfg.step_offset)
        self.start_stage3_iter: int = 0
        self.stage3b_entered: bool = False

        # Comment #19: Stage 3a kickstart_alpha bucket counters & exact handoff full_720 dedup
        self.s3a_alpha_max_steps: int = 0
        self.s3a_alpha_partial_steps: int = 0
        self.s3a_alpha_zero_steps: int = 0
        self._full_eval_milestone_set: frozenset[int] = frozenset(int(m) for m in cfg.full_eval_milestones)
        self._full_eval_completed_steps: set[int] = set()
        self._last_full_eval_cache: Optional[tuple[int, dict[str, Any]]] = None

        self.best_dev_score: float = -1e18
        self.best_step: int = -1
        self.best_score_metric: Optional[str] = None
        self.best_full720_score: float = -1e18
        self.best_full720_step: int = -1
        self.best_full720_metric: Optional[str] = None
        if isinstance(initial_best, Mapping):
            if initial_best.get("best_dev_score") is not None:
                self.best_dev_score = float(initial_best["best_dev_score"])
            if initial_best.get("best_step") is not None:
                self.best_step = int(initial_best["best_step"])
            if initial_best.get("best_score_metric") is not None:
                self.best_score_metric = str(initial_best["best_score_metric"])
            if initial_best.get("best_full720_score") is not None:
                self.best_full720_score = float(initial_best["best_full720_score"])
            if initial_best.get("best_full720_step") is not None:
                self.best_full720_step = int(initial_best["best_full720_step"])
            if initial_best.get("best_full720_metric") is not None:
                self.best_full720_metric = str(initial_best["best_full720_metric"])

        self.stage3b_entry_eval: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Teacher Release & Explicit Stage 3b Transition
    # ------------------------------------------------------------------
    def release_teacher_bank(self) -> None:
        """Immediately release all teacher models from GPU and drop `teacher_bank` reference."""
        if self.teacher_bank is not None:
            rel_fn = getattr(self.teacher_bank, "release_gpu", None)
            if callable(rel_fn):
                rel_fn()
            else:
                omni = getattr(self.teacher_bank, "_omniplan", None)
                if omni is not None:
                    net = getattr(omni, "net", None)
                    if isinstance(net, torch.nn.Module):
                        net.to("cpu")
                    self.teacher_bank._omniplan = None
            self.teacher_bank = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stage3a_alpha_buckets(self) -> dict[str, int]:
        """Return empirical Stage 3a `kickstart_alpha` bucket step counts (Comment #19)."""
        return {
            "s3a_alpha_max_steps": int(self.s3a_alpha_max_steps),
            "s3a_alpha_partial_steps": int(self.s3a_alpha_partial_steps),
            "s3a_alpha_zero_steps": int(self.s3a_alpha_zero_steps),
        }

    def enter_explicit_stage3b(self, completed_global_step: int) -> dict[str, Any]:
        """Execute explicit Stage 3b transition: permanent teacher-free lock + GPU release + entry eval."""
        self.tracker.enter_teacher_free_phase()
        self.release_teacher_bank()
        self.stage3b_entered = True

        self._export_actor(
            self.actor_stage3b_start_path,
            step_idx=completed_global_step,
            extra_meta={
                "stage": "3b_entry",
                "force_teacher_free": True,
                "stage3b_handback_search_disabled": bool(self.cfg.stage3b_disable_handback_search),
            },
        )

        # Run Pure-DEV baseline evaluation at Stage 3b entry:
        #   - If `completed_global_step` is an exact handoff `full_720` milestone, run `full_720=True`
        #     ONCE here (reusing cached result if already run before a `--stop-after`/`--resume` split!).
        step_timers: dict[str, float] = {}
        is_full_milestone = int(completed_global_step) in self._full_eval_milestone_set
        cached_dev_eval: Optional[dict[str, Any]] = None
        if is_full_milestone:
            if (
                int(completed_global_step) in self._full_eval_completed_steps
                and self._last_full_eval_cache is not None
                and self._last_full_eval_cache[0] == int(completed_global_step)
            ):
                cached_dev_eval = dict(self._last_full_eval_cache[1])
            else:
                prior_full_json = self.out_dir / f"eval_full_720_step{int(completed_global_step)}.json"
                if prior_full_json.is_file():
                    try:
                        prior_doc = json.loads(prior_full_json.read_text(encoding="utf-8"))
                        if isinstance(prior_doc, Mapping) and isinstance(prior_doc.get("dev_eval"), Mapping):
                            cached_dev_eval = dict(prior_doc["dev_eval"])
                            self._full_eval_completed_steps.add(int(completed_global_step))
                    except Exception:
                        cached_dev_eval = None

        if cached_dev_eval is not None:
            entry_dev_eval = cached_dev_eval
            entry_eval_mode = "full_720"
        else:
            entry_ev = self.run_dev_eval(
                completed_global_step,
                full_720=bool(is_full_milestone),
                stage_tag="3b_entry",
                step_timers=step_timers,
            )
            entry_dev_eval = entry_ev["dev_eval"]
            entry_eval_mode = "full_720" if is_full_milestone else "screen"

        alpha_buckets = self.stage3a_alpha_buckets()
        entry_payload = _sanitize_json_tree(
            {
                "step": int(completed_global_step),
                "iter": int(completed_global_step),
                "stage": "3b_entry",
                "eval_mode": entry_eval_mode,
                "force_teacher_free": True,
                "stage3b_handback_search_disabled": bool(self.cfg.stage3b_disable_handback_search),
                "actor_stage3b_start": str(self.actor_stage3b_start_path),
                "dev_eval": entry_dev_eval,
                "tracker_summary": self.tracker.summary_dict(),
                "compute_ledger": self.ledger.to_dict(),
                **alpha_buckets,
            }
        )
        write_text_atomic(
            self.stage3b_entry_eval_path,
            json.dumps(entry_payload, indent=2, allow_nan=False) + "\n",
        )
        self.stage3b_entry_eval = entry_payload
        print(
            f"[m5-v5 explicit Stage 3b transition @ step {completed_global_step}] "
            f"force_teacher_free=True teacher_bank=None eval_mode={entry_eval_mode} "
            f"s3b_hs_disabled={bool(self.cfg.stage3b_disable_handback_search)} "
            f"s3a_alpha_buckets=(max={alpha_buckets['s3a_alpha_max_steps']}, "
            f"partial={alpha_buckets['s3a_alpha_partial_steps']}, "
            f"zero={alpha_buckets['s3a_alpha_zero_steps']}) "
            f"exported={self.actor_stage3b_start_path.name} "
            f"entry_eval={self.stage3b_entry_eval_path.name}",
            flush=True,
        )
        return entry_payload

    # ------------------------------------------------------------------
    # Deploy Export, Config & Checkpointing
    # ------------------------------------------------------------------
    def _export_actor(
        self,
        path: Path,
        *,
        step_idx: int,
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        meta: dict[str, Any] = {
            "stage": "3b" if self.tracker.force_teacher_free else "3a",
            "step": int(step_idx),
            "model_name": m5_model_name(self.m5_cfg),
            "params": int(m5_model_size(self.m5_cfg)),
            "force_teacher_free": bool(self.tracker.force_teacher_free),
            "gpu_hours_train": float(self.ledger.gpu_hours_train),
            "gpu_hours_teacher": float(self.ledger.gpu_hours_teacher),
        }
        if extra_meta is not None:
            meta.update(dict(extra_meta))
        return export_deploy_actor_checkpoint(self.ema_policy, path, meta=meta)

    def _write_config_json(self) -> None:
        wcfg = asdict(self.cfg.to_withdrawal_config())
        wcfg["required_auto_lock_buckets"] = list(wcfg["required_auto_lock_buckets"])
        payload = _sanitize_json_tree(
            {
                "trainer": "m5_v5_stage3",
                "model_name": m5_model_name(self.m5_cfg),
                "params": int(m5_model_size(self.m5_cfg)),
                "size": self.cfg.size,
                "seed": int(self.cfg.seed),
                "iters": int(self.cfg.total_planned_steps),
                "stage3b_handback_search_disabled": bool(self.cfg.stage3b_disable_handback_search),
                "full_eval_milestones": list(self.cfg.full_eval_milestones),
                "m5_cfg": self.m5_cfg.to_dict(),
                "train_cfg": self.cfg.to_dict(),
                "withdrawal_cfg": wcfg,
            }
        )
        write_text_atomic(
            self.out_dir / "config.json",
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
        )

    def _resolve_resume_path(self) -> Optional[Path]:
        raw = self.cfg.resume
        if raw is None or str(raw).strip() == "":
            return None
        if str(raw).strip().upper() == "AUTO":
            return self.last_ckpt_path if self.last_ckpt_path.is_file() else None
        p = Path(raw).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        return p

    def load_checkpoint(self, path: Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("trainer") != "m5_v5_stage3":
            raise ValueError(
                f"Expected m5_v5_stage3 checkpoint for V5Stage3Engine.load_checkpoint, "
                f"got trainer={ck.get('trainer')!r} at {path}"
            )
        self.wrapper.load_state_dict(ck["wrapper_state_dict"], strict=True)
        self.ema_policy.load_state_dict(ck["ema_state_dict"], strict=True)
        if ck.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ck["scheduler_state_dict"])
        if isinstance(ck.get("tracker_state_dict"), Mapping):
            self.tracker.load_state_dict(ck["tracker_state_dict"])
        if isinstance(ck.get("compute_ledger"), Mapping):
            self.ledger.load_state_dict(ck["compute_ledger"])
        self.step_offset = int(ck.get("step_offset", self.step_offset))
        self.start_stage3_iter = int(ck.get("stage3_iter", 0))
        self.stage3b_entered = bool(ck.get("stage3b_entered", False))
        self.best_dev_score = float(ck.get("best_dev_score", -1e18))
        self.best_step = int(ck.get("best_step", -1))
        self.best_score_metric = ck.get("best_score_metric")
        self.best_full720_score = float(ck.get("best_full720_score", -1e18))
        self.best_full720_step = int(ck.get("best_full720_step", -1))
        self.best_full720_metric = ck.get("best_full720_metric")
        self.s3a_alpha_max_steps = int(ck.get("s3a_alpha_max_steps", 0))
        self.s3a_alpha_partial_steps = int(ck.get("s3a_alpha_partial_steps", 0))
        self.s3a_alpha_zero_steps = int(ck.get("s3a_alpha_zero_steps", 0))
        self._full_eval_completed_steps = set(int(s) for s in ck.get("full_eval_completed_steps", ()))
        if isinstance(ck.get("last_full_eval_cache"), Mapping):
            lfe = ck["last_full_eval_cache"]
            if lfe.get("step") is not None and isinstance(lfe.get("dev_eval"), Mapping):
                self._last_full_eval_cache = (int(lfe["step"]), dict(lfe["dev_eval"]))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])
        if ck.get("py_rng_state") is not None:
            self._rng.setstate(ck["py_rng_state"])
        # If resuming into Stage 3b, immediately guarantee teacher_bank is released!
        if self.stage3b_entered or self.tracker.force_teacher_free:
            self.tracker.enter_teacher_free_phase()
            self.stage3b_entered = True
            self.release_teacher_bank()

    def save_checkpoint(self, completed_global_step: int, completed_stage3_iter: int) -> None:
        self._export_actor(self.actor_ckpt_path, step_idx=completed_global_step)
        if not self.best_actor_ckpt_path.is_file():
            self._export_actor(self.best_actor_ckpt_path, step_idx=completed_global_step)
        payload: dict[str, Any] = {
            "trainer": "m5_v5_stage3",
            "stage": "3b" if self.tracker.force_teacher_free else "3a",
            "step": int(completed_global_step),
            "stage3_iter": int(completed_stage3_iter),
            "step_offset": int(self.step_offset),
            "stage3b_entered": bool(self.stage3b_entered),
            "m5_cfg": self.m5_cfg.to_dict(),
            "train_cfg": self.cfg.to_dict(),
            "wrapper_state_dict": self.wrapper.state_dict(),
            "ema_state_dict": self.ema_policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "tracker_state_dict": self.tracker.state_dict(),
            "compute_ledger": self.ledger.state_dict(),
            "best_dev_score": float(self.best_dev_score),
            "best_step": int(self.best_step),
            "best_score_metric": self.best_score_metric,
            "best_full720_score": float(self.best_full720_score),
            "best_full720_step": int(self.best_full720_step),
            "best_full720_metric": self.best_full720_metric,
            "s3a_alpha_max_steps": int(self.s3a_alpha_max_steps),
            "s3a_alpha_partial_steps": int(self.s3a_alpha_partial_steps),
            "s3a_alpha_zero_steps": int(self.s3a_alpha_zero_steps),
            "full_eval_completed_steps": sorted(int(s) for s in self._full_eval_completed_steps),
            "last_full_eval_cache": (
                {"step": int(self._last_full_eval_cache[0]), "dev_eval": dict(self._last_full_eval_cache[1])}
                if self._last_full_eval_cache is not None
                else None
            ),
            "torch_rng_state": torch.get_rng_state(),
            "py_rng_state": self._rng.getstate(),
        }
        save_torch_atomic(self.last_ckpt_path, payload)

    # ------------------------------------------------------------------
    # Prehistory Deterministic Replay + Late-Horizon Student Warmup
    # ------------------------------------------------------------------
    def _select_late_warmup_steps(self, global_iter_idx: int) -> int:
        choices = tuple(int(x) for x in self.cfg.late_warmup_choices)
        if not choices:
            return 0
        h = splitmix64_key(int(self.cfg.seed), int(global_iter_idx), "v5_stage3_late_warmup_v1")
        return max(0, int(choices[int(h % len(choices))]))

    @torch.no_grad()
    def _replay_prehistory_base(
        self,
        batch: ProcessBatch,
        state_init: SimState,
        m5_ticket: M5Ticket,
        *,
        prior_b: torch.Tensor,
        dt_b: torch.Tensor,
        warm_ema_policy: bool = False,
        n_ema_units: int = 0,
        extra_warm: int = 0,
    ) -> dict[str, Any]:
        """Deterministically replay incumbent prehistory (`0..pre_steps-1`) + optional late-horizon
        student warmup (`extra_warm` real Hflash ticks driven by `ema_policy`)."""
        dev = self.device
        sim_dev = batch.device
        b, ncv, nmv = int(batch.n), int(batch.ncv), int(batch.nmv)
        pre_steps = int(m5_ticket.prehistory_steps)
        extra_w = max(0, int(extra_warm))
        unpaired_obs = m5_ticket.prior_mode == "none"
        use_fp64_clip = not bool(self.cfg.fast_fp32_clip)

        st = state_init.clone()
        obs_st = init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
        prev_req = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
        last_exec = torch.zeros((b, nmv), device=dev, dtype=torch.float32)

        n_ema = b if extra_w > 0 else (max(0, min(b, int(n_ema_units))) if warm_ema_policy else 0)
        ema_st: Optional[M5State] = (
            self.ema_policy.init_state(n_ema, ncv, nmv, device=dev) if n_ema > 0 else None
        )
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")

        pre_obs_list: list[Mapping[str, Any]] = []
        pre_prev_exec_list: list[torch.Tensor] = []

        if pre_steps > 0:
            pre_gen = torch.Generator(device="cpu").manual_seed(
                int(m5_ticket.env_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF
            )
            pi_int = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
            for k_pre in range(pre_steps):
                obs_p = hflash_observe(batch, st, k_pre, units="normalized", unpaired=unpaired_obs)
                obs_v2_p, obs_st = build_obs_v2_from_public_obs(
                    obs_p, mv_req=prev_req, state=obs_st, units="normalized", device=dev
                )
                pre_obs_list.append(obs_p)
                pre_prev_exec_list.append(last_exec.detach().clone())

                if ema_st is not None and n_ema > 0:
                    obs_v2_sub = obs_v2_p if n_ema == b else _slice_obs_v2_batch(obs_v2_p, slice(0, n_ema))
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        _m_e, _ls_e, ema_st = self.ema_policy.step_act(
                            obs_v2_sub, prior_b[:n_ema], dt_b[:n_ema], ema_st
                        )

                a_inc, pi_int = _incumbent_prehistory_action(
                    obs_p,
                    mode=m5_ticket.prehistory_mode,
                    k=k_pre,
                    b=b,
                    m=nmv,
                    gen=pre_gen,
                    pi_int=pi_int,
                    device=dev,
                )
                auth_p, clip_p = compute_public_write_auth_and_clip(
                    obs_p, a_inc, device=dev, unbatched=False
                )
                a_send = clip_p if (batch.wiring_spec is not None) else (a_inc * auth_p.float())
                st, _ = hflash_step(
                    batch,
                    st,
                    a_send.to(device=sim_dev, dtype=batch.dtype),
                    k_pre,
                    guard_mode=self.cfg.guard_mode,
                    calm=False,
                    unpermute=True,
                )
                prev_req = clip_p
                last_exec = a_send

        # Optional late-horizon student warmup advancing real Hflash physics with `ema_policy`!
        if extra_w > 0:
            assert ema_st is not None
            self.ema_policy.eval()
            for w_i in range(extra_w):
                k_w = pre_steps + w_i
                obs_w = hflash_observe(batch, st, k_w, units="normalized", unpaired=unpaired_obs)
                obs_v2_w, obs_st = build_obs_v2_from_public_obs(
                    obs_w, mv_req=prev_req, state=obs_st, units="normalized", device=dev
                )
                pre_obs_list.append(obs_w)
                pre_prev_exec_list.append(last_exec.detach().clone())

                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_w, _ls_w, ema_st = self.ema_policy.step_act(obs_v2_w, prior_b, dt_b, ema_st)
                mu_wf = torch.nan_to_num(mu_w.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                auth_w, clip_w = compute_public_write_auth_and_clip(
                    obs_w, mu_wf, device=dev, unbatched=False, use_fp64=use_fp64_clip
                )
                alive_w = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
                a_send_w = (
                    (clip_w if (batch.wiring_spec is not None) else (mu_wf * auth_w.float()))
                    * alive_w[:, None].float()
                )
                st, _ = hflash_step(
                    batch,
                    st,
                    a_send_w.to(device=sim_dev, dtype=batch.dtype),
                    k_w,
                    guard_mode=self.cfg.guard_mode,
                    calm=False,
                    unpermute=True,
                )
                prev_req = clip_w * alive_w[:, None].float()
                last_exec = a_send_w

        return {
            "k_offset": int(pre_steps + extra_w),
            "extra_warm": int(extra_w),
            "state_after_pre": st,
            "obs_state_after_pre": obs_st,
            "prev_req_after_pre": prev_req,
            "last_exec_after_pre": last_exec,
            "pre_obs_list": pre_obs_list,
            "pre_prev_exec_list": pre_prev_exec_list,
            "ema_state_after_pre": ema_st,
        }

    # ------------------------------------------------------------------
    # Stage 3a Teacher Bank Relabeling on Student-Visited States
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _query_teacher_on_student_rollout(
        self,
        *,
        tkt: SearchTicket,
        batch: ProcessBatch,
        wo_meta: Mapping[str, Any],
        buf: RolloutBuffer,
        pre_info: Mapping[str, Any],
        step_timers: dict[str, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TeacherAssignment]:
        """Query `CausalTeacherBank` on exact student-visited states in `buf`.

        Strictly respects Art. 3 blind/partial identifiability (`compute_art3_identifiable_mask`)
        and silent sensor fault observability (`compute_obs_clean_mask`), recording ALL teacher
        wall time & ticks into `ComputeLedger`.
        """
        assert self.teacher_bank is not None
        assert not self.tracker.force_teacher_free

        dev = self.device
        sim_dev = batch.device
        b, ncv, nmv = int(batch.n), int(batch.ncv), int(batch.nmv)
        g = max(1, int(buf.groups))
        ng, t_len, _ = buf.exec_act.shape
        pre_steps = int(pre_info.get("k_offset", int(tkt.prehistory_steps)))
        unpaired_obs = tkt.prior_mode == "none"

        # 1. Strict A Priori Teacher Routing
        assignment: TeacherAssignment = self.teacher_bank.assign_for_ticket(
            tkt, batch=batch, wo_meta=wo_meta
        )
        tkind: TeacherKind = assignment.teacher_kind
        timer_field = "t_teacher_omniplan_s" if tkind == "omniplan" else "t_teacher_hflash_s"

        state_after_pre: SimState = pre_info["state_after_pre"]
        pre_obs_list: list[Mapping[str, Any]] = pre_info["pre_obs_list"]
        pre_prev_exec_list: list[torch.Tensor] = pre_info["pre_prev_exec_list"]
        last_exec_after_pre: torch.Tensor = pre_info["last_exec_after_pre"]

        if g > 1:
            idx_g = torch.arange(b, device=sim_dev, dtype=torch.long).repeat_interleave(g)
            batch_g = batch.select_units(idx_g)
            st_g = state_after_pre.select_units(idx_g)
            last_exec_g = last_exec_after_pre.repeat_interleave(g, dim=0)
        else:
            batch_g = batch
            st_g = state_after_pre.clone()
            last_exec_g = last_exec_after_pre.clone()

        obs_clean_list: list[torch.Tensor] = []
        tea_act_list: list[torch.Tensor] = []
        all_obs_omni: list[Mapping[str, Any]] = []
        all_prev_exec_omni: list[torch.Tensor] = []
        use_fp64_clip = not bool(self.cfg.fast_fp32_clip)

        with self.ledger.time_section(timer_field, device=dev, step_accum=step_timers):
            oracle_adapter = None
            static_mpc_adapter = None
            if tkind == "oracle_m2":
                oracle_adapter = self.teacher_bank.make_oracle_adapter(batch_g)
            elif tkind == "static_mpc":
                static_mpc_adapter = self.teacher_bank.make_static_mpc_adapter(batch_g)
                for obs_p in pre_obs_list:
                    _ = static_mpc_adapter.step(
                        _fork_obs_dict(obs_p, g, b), device=dev, use_fp64_clip=use_fp64_clip
                    )
                if pre_steps > 0:
                    self.ledger.add_teacher_ticks("static_mpc", ng * pre_steps)
            else:
                for obs_p, pe_p in zip(pre_obs_list, pre_prev_exec_list):
                    all_obs_omni.append(_fork_obs_dict(obs_p, g, b))
                    all_prev_exec_omni.append(pe_p.repeat_interleave(g, dim=0) if g > 1 else pe_p)

            # Replay exact student-executed actions through Hflash to obtain live student-visited states
            for ti in range(t_len):
                k_sim = pre_steps + ti
                obs_t = hflash_observe(batch_g, st_g, k_sim, units="normalized", unpaired=unpaired_obs)
                obs_clean_t = compute_obs_clean_mask(
                    batch_g, st_g, obs_t, k_sim, teacher_kind=tkind, device=dev
                )
                obs_clean_list.append(obs_clean_t)

                prev_ex_t = last_exec_g if ti == 0 else buf.exec_act[:, ti - 1]
                if tkind == "omniplan":
                    all_obs_omni.append(obs_t)
                    all_prev_exec_omni.append(prev_ex_t)
                elif tkind == "oracle_m2":
                    assert oracle_adapter is not None
                    a_tea_t, _auth_t = oracle_adapter.step(
                        batch_g, st_g, obs_t, k_sim, device=dev, use_fp64_clip=use_fp64_clip
                    )
                    tea_act_list.append(a_tea_t.detach())
                else:
                    assert static_mpc_adapter is not None
                    a_tea_t, _auth_t = static_mpc_adapter.step(
                        obs_t, device=dev, use_fp64_clip=use_fp64_clip
                    )
                    tea_act_list.append(a_tea_t.detach())

                # Step physics using student's EXACT real executed action from `buf`
                st_g, _ = hflash_step(
                    batch_g,
                    st_g,
                    buf.exec_act[:, ti].to(device=sim_dev, dtype=batch_g.dtype),
                    k_sim,
                    guard_mode=self.cfg.guard_mode,
                    calm=False,
                    unpermute=True,
                )

            if tkind == "omniplan":
                t_tot_omni = len(all_obs_omni)
                win_omni = int(self.teacher_bank.omniplan.net.window)
                s_warm = max(0, min(pre_steps, t_tot_omni - win_omni)) if t_tot_omni > win_omni else 0
                # Memory-safe shape-aware chunking (`4` for 48x20, `8` for 24x10, `16` otherwise)
                chunk_b = _resolve_stage1_chunk_units(ncv, self.cfg.relabel_chunk_units)
                if chunk_b >= ng:
                    a_tea_all, _auth_all = self.teacher_bank.omniplan.relabel_sequence(
                        all_obs_omni,
                        all_prev_exec_omni,
                        prior=buf.prior,
                        prior_mode=tkt.prior_mode,
                        units="normalized",
                        warmup_len=s_warm,
                        use_fp64_clip=use_fp64_clip,
                    )
                else:
                    chunks_out: list[torch.Tensor] = []
                    for b0 in range(0, ng, chunk_b):
                        b1 = min(ng, b0 + chunk_b)
                        sl = slice(b0, b1)
                        a_ch, _ = self.teacher_bank.omniplan.relabel_sequence(
                            [_slice_obs_dict(o, sl, ng) for o in all_obs_omni],
                            [pe[sl] for pe in all_prev_exec_omni],
                            prior=buf.prior[sl],
                            prior_mode=tkt.prior_mode,
                            units="normalized",
                            warmup_len=s_warm,
                            use_fp64_clip=use_fp64_clip,
                        )
                        chunks_out.append(a_ch)
                    a_tea_all = torch.cat(chunks_out, dim=0)
                ks_act = a_tea_all[:, -t_len:, :].detach().contiguous()
                self.ledger.add_teacher_ticks("omniplan", ng * t_tot_omni)
            else:
                ks_act = torch.stack(tea_act_list, dim=1).detach().contiguous()
                self.ledger.add_teacher_ticks(tkind, ng * t_len)

        obs_clean_seq = torch.stack(obs_clean_list, dim=1)  # (NG, T) bool
        art3_mask = compute_art3_identifiable_mask(
            buf.prior, teacher_kind=tkind, prior_mode=tkt.prior_mode, device=dev
        )  # (NG, M) bool
        ks_mask_b = (
            (buf.act_mask > 0.5)
            & (buf.alive[:, :, None] > 0.5)
            & art3_mask[:, None, :]
            & obs_clean_seq[:, :, None]
        )
        if tkind == "omniplan":
            outer_pi_mask_g = compute_outer_pi_sp_mask(batch_g, device=dev)  # (NG, M) bool
            ks_mask_b = ks_mask_b & (~outer_pi_mask_g[:, None, :])
        ks_mask = ks_mask_b.to(dtype=torch.float32).detach()
        return ks_act, ks_mask, obs_clean_seq, assignment

    # ------------------------------------------------------------------
    # Paired CRN Fresh-Train Probe (Comment #18 Long Horizon)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run_regime_probe(
        self,
        *,
        tkt: SearchTicket,
        regime: RegimeKey,
        batch: ProcessBatch,
        wo_meta: Mapping[str, Any],
        pre_info: Mapping[str, Any],
        prior_b: torch.Tensor,
        dt_b: torch.Tensor,
        step_timers: dict[str, float],
    ) -> dict[str, Any]:
        """Run paired CRN fresh-train probe (`min(8, B)` units, `H_eval=min(256, ep_steps)`) and update tracker."""
        assert self.teacher_bank is not None
        assert not self.tracker.force_teacher_free

        dev = self.device
        b = int(batch.n)
        n_probe = max(1, min(int(self.cfg.probe_max_units), b))
        h_eval = max(1, min(int(self.cfg.probe_max_steps), int(self.cfg.episode_steps)))
        pre_steps = int(pre_info.get("k_offset", int(tkt.prehistory_steps)))
        unpaired_obs = tkt.prior_mode == "none"

        assignment: TeacherAssignment = self.teacher_bank.assign_for_ticket(
            tkt, batch=batch, wo_meta=wo_meta
        )
        tkind: TeacherKind = assignment.teacher_kind
        timer_field = "t_teacher_omniplan_s" if tkind == "omniplan" else "t_teacher_hflash_s"

        pre_obs_list: list[Mapping[str, Any]] = pre_info["pre_obs_list"]
        pre_prev_exec_list: list[torch.Tensor] = pre_info["pre_prev_exec_list"]
        use_fp64_clip = not bool(self.cfg.fast_fp32_clip)

        teacher_state_init: Any = None
        if tkind == "omniplan" and len(pre_obs_list) > 0:
            # Warm OmniPlan recurrent state across most recent window ticks using BatchedSectionTimer (<= 1 sync!).
            win_omni = int(self.teacher_bank.omniplan.net.window)
            warm_obs = pre_obs_list[-win_omni:] if len(pre_obs_list) > win_omni else pre_obs_list
            warm_pe = pre_prev_exec_list[-win_omni:] if len(pre_prev_exec_list) > win_omni else pre_prev_exec_list
            with self.ledger.batched_timer(device=dev, step_accum=step_timers) as pre_timer:
                omni_st = None
                sl_p = slice(0, n_probe)
                with pre_timer.section("t_teacher_omniplan_s"):
                    for obs_p, pe_p in zip(warm_obs, warm_pe):
                        _a_o, _au_o, omni_st = self.teacher_bank.omniplan.step(
                            _slice_obs_dict(obs_p, sl_p, b),
                            prev_act=pe_p[sl_p],
                            state=omni_st,
                            prior=prior_b[sl_p],
                            prior_mode=tkt.prior_mode,
                            units="normalized",
                            use_fp64_clip=use_fp64_clip,
                        )
                self.ledger.add_teacher_ticks("omniplan", n_probe * len(warm_obs))
                teacher_state_init = omni_st

        # Zero per-tick CUDA syncs inside `_teacher_step`: record CUDA events and flush ONCE after probe!
        probe_timer = self.ledger.batched_timer(device=dev, step_accum=step_timers)

        if tkind == "omniplan":
            def _teacher_step(
                obs: Mapping[str, Any],
                teacher_state: Any,
                prev_req: torch.Tensor,
                prior: torch.Tensor,
            ) -> tuple[torch.Tensor, Any]:
                with probe_timer.section("t_teacher_omniplan_s"):
                    a_exec, _auth, next_st = self.teacher_bank.omniplan.step(  # type: ignore[union-attr]
                        obs,
                        prev_act=prev_req,
                        state=teacher_state,
                        prior=prior,
                        prior_mode=tkt.prior_mode,
                        units="normalized",
                        use_fp64_clip=use_fp64_clip,
                    )
                self.ledger.add_teacher_ticks("omniplan", n_probe)
                return a_exec, next_st

        elif tkind == "oracle_m2":
            def _teacher_step(
                obs: Mapping[str, Any],
                k: int,
                state: SimState,
                batch: ProcessBatch,
                teacher_state: Any,
            ) -> tuple[torch.Tensor, Any]:
                with probe_timer.section("t_teacher_hflash_s"):
                    if teacher_state is None:
                        teacher_state = self.teacher_bank.make_oracle_adapter(batch)  # type: ignore[union-attr]
                    a_exec, _auth = teacher_state.step(
                        batch, state, obs, k, device=dev, use_fp64_clip=use_fp64_clip
                    )
                self.ledger.add_teacher_ticks("oracle_m2", int(batch.n))
                return a_exec, teacher_state

        else:
            def _teacher_step(
                obs: Mapping[str, Any],
                batch: ProcessBatch,
                teacher_state: Any,
            ) -> tuple[torch.Tensor, Any]:
                with probe_timer.section("t_teacher_hflash_s"):
                    if teacher_state is None:
                        teacher_state = self.teacher_bank.make_static_mpc_adapter(batch)  # type: ignore[union-attr]
                        sl_p = slice(0, int(batch.n))
                        for obs_p in pre_obs_list:
                            _ = teacher_state.step(
                                _slice_obs_dict(obs_p, sl_p, b),
                                device=dev,
                                use_fp64_clip=use_fp64_clip,
                            )
                        if pre_steps > 0:
                            self.ledger.add_teacher_ticks("static_mpc", int(batch.n) * pre_steps)
                    a_exec, _auth = teacher_state.step(obs, device=dev, use_fp64_clip=use_fp64_clip)
                self.ledger.add_teacher_ticks("static_mpc", int(batch.n))
                return a_exec, teacher_state

        ema_init_probe = pre_info["ema_state_after_pre"]
        if ema_init_probe is not None and int(ema_init_probe.du_ring.shape[0]) > n_probe:
            ema_init_probe = ema_init_probe.slice_batch(slice(0, n_probe))

        tea_before = self.ledger.t_teacher_s
        t_probe0 = time.perf_counter()
        stu_loss, tea_loss, stu_safe, tea_safe = run_paired_fresh_train_probe(
            batch=batch,
            state_after_pre=pre_info["state_after_pre"],
            student_policy=self.ema_policy,
            teacher_step_fn=_teacher_step,
            obs_state_init=pre_info["obs_state_after_pre"],
            m5_state_init=ema_init_probe,
            prior=prior_b,
            dt=dt_b,
            prev_req_init=pre_info["prev_req_after_pre"],
            k_offset=pre_steps,
            ep_steps=int(self.cfg.episode_steps),
            max_probe_units=n_probe,
            max_eval_steps=h_eval,
            unpaired_obs=unpaired_obs,
            guard_mode=self.cfg.guard_mode,
            calm=False,
            device=dev,
            use_bf16=self.use_bf16,
            teacher_state_init=teacher_state_init,
        )
        # Single end-of-probe CUDA sync flushes ALL teacher events cleanly before measuring wall total!
        probe_timer.flush(sync_if_empty=True)
        probe_total_dt = max(0.0, time.perf_counter() - t_probe0)
        tea_probe_dt = max(0.0, self.ledger.t_teacher_s - tea_before)
        stu_probe_dt = max(0.0, probe_total_dt - tea_probe_dt)
        self.ledger.add_time("t_student_rollout_s", stu_probe_dt)
        step_timers["t_student_rollout_s"] = float(step_timers.get("t_student_rollout_s", 0.0)) + stu_probe_dt
        self.ledger.add_student_env_ticks(n_probe * h_eval)

        rec = self.tracker.record_probe(regime, stu_loss, tea_loss, stu_safe, tea_safe)
        rec["teacher_kind"] = tkind
        rec["h_eval"] = h_eval
        return rec

    # ------------------------------------------------------------------
    # Optional Handback-Consistent Fork Search Aux Step (`beta_search > 0`)
    #   PR #635 x #634 Synergy: DisagreementRootScorer (`D_act` Art. 3 masked
    #   + teacher-free `D_Q` + public urgency `U` + 16-tick cooldown + 15-20%
    #   random full-length floor with `force_full_eval=True`).
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _select_handback_root_with_scorer(
        self,
        *,
        tkt: SearchTicket,
        batch_sub: ProcessBatch,
        st_after_pre: SimState,
        obs_st_after_pre: ObsV2State,
        m5_st_after_pre: M5State,
        prev_req_after_pre: torch.Tensor,
        prior_sub: torch.Tensor,
        dt_sub: torch.Tensor,
        exec_sub: torch.Tensor,
        alive_sub: torch.Tensor,
        teacher_act_seq: Optional[torch.Tensor],
        teacher_active_seq: Optional[torch.Tensor],
        force_random_floor: Optional[bool] = None,
        k_offset: Optional[int] = None,
    ) -> dict[str, Any]:
        """Select handback fork root on student-visited trajectory via PR #635 `DisagreementRootScorer`.

        Constitutional guarantees:
          - When `teacher_act_seq is None` (Stage 3b or withdrawn regime `alpha_r == 0.0`), runs
            100% teacher-free (`D_act == 0.0`, purely student `D_Q` + public `U` + random floor).
          - When `prior_mode == "none"` or blind/partial-unidentified MVs exist, sets Art. 3
            `blind_ent_gate` so privileged teacher actions contribute strictly `0.0` to `D_act`.
          - Preserves 15-20% random full-length floor (`force_full_eval=True`) and 16-tick
            refractory cooldown on the refresh-aligned scan grid.
        """
        cfg = self.cfg
        dev = self.device
        sim_dev = batch_sub.device
        n_hs = int(batch_sub.n)
        t_len = int(exec_sub.shape[1])
        t_max_fork = max(1, t_len - 2)
        pre_steps = int(tkt.prehistory_steps) if k_offset is None else int(k_offset)
        unpaired_obs = tkt.prior_mode == "none"
        is_wired = batch_sub.wiring_spec is not None
        use_fp64_clip = not bool(cfg.fast_fp32_clip)
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")

        # Strict Art. 3 blind gate (identical to PR #635 `engine.py`!)
        if unpaired_obs or bool(batch_sub.blind):
            blind_gate_u = torch.ones((n_hs,), device=dev, dtype=torch.bool)
        elif tkt.prior_mode != "full":
            p_poss = prior_sub[..., 0] > 0.5
            p_sgn = prior_sub[..., 1].abs() > 0.5
            p_kn = prior_sub[..., 2] > 0.5
            mv_kn = (p_poss & p_sgn & p_kn).any(dim=1)
            obs0_tmp = hflash_observe(batch_sub, st_after_pre, pre_steps, units="normalized", unpaired=unpaired_obs)
            mv_act_b = torch.as_tensor(obs0_tmp["mv_mask"], device=dev, dtype=torch.float32) > 0.5
            if mv_act_b.ndim == 1:
                mv_act_b = mv_act_b.unsqueeze(0)
            blind_gate_u = (mv_act_b & (~mv_kn)).any(dim=1)
        else:
            blind_gate_u = torch.zeros((n_hs,), device=dev, dtype=torch.bool)

        # 15-20% Random Full-Length Floor (`force_full_eval=True`)
        rand_floor_frac = float(cfg.handback_random_floor_frac)
        if force_random_floor is not None:
            use_random_floor = bool(force_random_floor)
        elif rand_floor_frac <= 0.0:
            use_random_floor = False
        elif rand_floor_frac >= 1.0:
            use_random_floor = True
        else:
            u_rf = splitmix64_float(
                int(cfg.seed),
                int(tkt.search_seed),
                int(tkt.iter_idx),
                "v5_stage3_handback_random_floor_v1",
            )
            use_random_floor = u_rf < rand_floor_frac

        st_sub = st_after_pre.clone()
        obs_st_sub = obs_st_after_pre.clone()
        m5_st_sub = m5_st_after_pre.detach().clone()
        prev_req_sub = prev_req_after_pre.detach().clone()

        if use_random_floor:
            rf_budget = self.handback_root_scorer.plan_segment_budget(
                episode_steps=t_max_fork,
                n_forks_ep=max(1, min(5, t_max_fork)),
                seed=int(tkt.search_seed),
                horizon_ticks=int(cfg.handback_search_horizon),
                k_offset=pre_steps,
                parity_jitter=is_wired,
            )
            if rf_budget.random_ticks:
                t_f = int(rf_budget.random_ticks[0])
            else:
                g_ticks = rf_budget.scan_grid_ticks or [0]
                t_f = int(g_ticks[int(splitmix64_key(int(tkt.search_seed), int(tkt.iter_idx), "rf_fb")) % len(g_ticks)])
            t_f = max(0, min(t_max_fork - 1, t_f))

            for ti in range(t_f):
                k_sim = pre_steps + ti
                obs_ti = hflash_observe(batch_sub, st_sub, k_sim, units="normalized", unpaired=unpaired_obs)
                obs_v2_ti, obs_st_sub = build_obs_v2_from_public_obs(
                    obs_ti, mv_req=prev_req_sub, state=obs_st_sub, units="normalized", device=dev
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _m_ti, _l_ti, m5_st_sub = self.ema_policy.step_act(obs_v2_ti, prior_sub, dt_sub, m5_st_sub)
                act_ti = exec_sub[:, ti]
                st_sub, _ = hflash_step(
                    batch_sub,
                    st_sub,
                    act_ti.to(device=sim_dev, dtype=batch_sub.dtype),
                    k_sim,
                    guard_mode=cfg.guard_mode,
                    calm=False,
                    unpermute=True,
                )
                prev_req_sub = act_ti

            return {
                "t_f": int(t_f),
                "k_fork": int(pre_steps + t_f),
                "root_source": ROOT_SOURCE_RANDOM_FLOOR,
                "disagree_score": 0.0,
                "d_act_mean": 0.0,
                "d_q_mean": 0.0,
                "urgency_mean": 0.0,
                "force_full_eval": True,
                "state_at_fork": st_sub,
                "obs_state_at_fork": obs_st_sub,
                "m5_state_at_fork": m5_st_sub,
                "prev_req_at_fork": prev_req_sub,
                "triggered_ticks": [],
            }

        # ~80% Disagreement-Focused Root Scan using PR #635 `DisagreementRootScorer` (`D_act` + `D_Q` + `U` + cooldown)
        base_dcfg = self.handback_root_scorer.cfg
        scan_cfg = DisagreementRootConfig(
            refresh=int(base_dcfg.refresh),
            disagree_l2_thresh=float(base_dcfg.disagree_l2_thresh),
            disagree_inf_thresh=float(base_dcfg.disagree_inf_thresh),
            qgap_abs_thresh=float(base_dcfg.qgap_abs_thresh),
            qgap_rel_thresh=float(base_dcfg.qgap_rel_thresh),
            qgap_bootstrap_thresh=float(base_dcfg.qgap_bootstrap_thresh),
            qgap_micro_horizon=max(4, min(int(base_dcfg.qgap_micro_horizon), max(4, t_len // 2))),
            gamma=float(base_dcfg.gamma),
            enable_qgap_screen=bool(base_dcfg.enable_qgap_screen),
            random_fork_floor_frac=0.0,
            refractory_ticks=int(base_dcfg.refractory_ticks),
            batch_trigger_frac=float(base_dcfg.batch_trigger_frac),
            urgent_score_trigger=float(base_dcfg.urgent_score_trigger),
            fallback_start_frac=1.0,
            guard_mode=str(cfg.guard_mode),
        )
        scan_scorer = DisagreementRootScorer(scan_cfg)
        scan_budget = scan_scorer.plan_segment_budget(
            episode_steps=t_max_fork,
            n_forks_ep=max(1, min(6, t_max_fork)),
            seed=int(tkt.search_seed),
            horizon_ticks=int(cfg.handback_search_horizon),
            k_offset=pre_steps,
            parity_jitter=is_wired,
        )
        scan_scorer.reset_segment(n_hs, budget=scan_budget, device=dev)
        grid_tick_set = set(scan_budget.scan_grid_ticks)

        best_triggered: Optional[dict[str, Any]] = None
        best_scored: Optional[dict[str, Any]] = None
        triggered_ticks: list[int] = []

        for ti in range(t_max_fork):
            k_sim = pre_steps + ti
            obs_ti = hflash_observe(batch_sub, st_sub, k_sim, units="normalized", unpaired=unpaired_obs)
            is_grid = ti in grid_tick_set
            obs_st_pre = obs_st_sub.clone() if is_grid else None
            m5_st_pre = m5_st_sub.detach().clone() if is_grid else None

            obs_v2_ti, obs_st_next = build_obs_v2_from_public_obs(
                obs_ti, mv_req=prev_req_sub, state=obs_st_sub, units="normalized", device=dev
            )
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_ti, _l_ti, m5_st_next = self.ema_policy.step_act(obs_v2_ti, prior_sub, dt_sub, m5_st_sub)

            if is_grid:
                assert obs_st_pre is not None and m5_st_pre is not None
                mu_ti_f = torch.nan_to_num(mu_ti.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                auth_ti, a_stu_ti = compute_public_write_auth_and_clip(
                    obs_ti, mu_ti_f, device=dev, unbatched=False, use_fp64=use_fp64_clip
                )
                a_tea_ti = teacher_act_seq[:, ti] if teacher_act_seq is not None else None
                tea_act_u = (
                    teacher_active_seq[:, ti].to(device=dev, dtype=torch.bool)
                    if (teacher_act_seq is not None and teacher_active_seq is not None)
                    else None
                )
                alive_ti = alive_sub[:, ti].to(device=dev, dtype=torch.bool)
                scr_seed = int(splitmix64_key(int(tkt.search_seed), int(tkt.iter_idx), k_sim, "hs_qgap") & 0x7FFFFFFF)
                dec = scan_scorer.decide_at_tick(
                    ti=ti,
                    k_sim=k_sim,
                    alive_mask=alive_ti,
                    obs_v2=obs_v2_ti,
                    a_stu=a_stu_ti,
                    auth_mask=auth_ti,
                    obs_raw=obs_ti,
                    a_tea=a_tea_ti,
                    teacher_active_u=tea_act_u,
                    blind_ent_gate=blind_gate_u,
                    unpaired_obs=unpaired_obs,
                    policy=self.ema_policy,
                    value_head=None,
                    batch=batch_sub,
                    sim_state=st_sub,
                    obs_state_after_0=obs_st_next,
                    m5_state_after_0=m5_st_next,
                    prior=prior_sub,
                    dt=dt_sub,
                    bootstrap_weight=0.0,
                    calm=False,
                    use_bf16=self.use_bf16,
                    search_seed=scr_seed,
                    lazy_hist_ring=True,
                    use_fp64_clip=use_fp64_clip,
                )
                sr = dec.score_result
                if sr is not None:
                    s_mean = float(sr.s_root.float().mean().item())
                    d_act_m = float(sr.d_act.float().mean().item())
                    d_q_m = float(sr.d_q.float().mean().item())
                    urg_m = float(sr.urgency.float().mean().item())
                    if dec.should_fork and any(src == ROOT_SOURCE_DISAGREEMENT for src in dec.root_sources):
                        triggered_ticks.append(int(ti))
                        dis_scores = [
                            float(sc)
                            for sc, src in zip(dec.disagree_scores, dec.root_sources)
                            if src == ROOT_SOURCE_DISAGREEMENT
                        ]
                        trig_score = sum(dis_scores) / float(max(1, len(dis_scores)))
                        if best_triggered is None or trig_score > float(best_triggered["disagree_score"]):
                            best_triggered = {
                                "t_f": int(ti),
                                "k_fork": int(k_sim),
                                "root_source": ROOT_SOURCE_DISAGREEMENT,
                                "disagree_score": float(trig_score),
                                "d_act_mean": float(d_act_m),
                                "d_q_mean": float(d_q_m),
                                "urgency_mean": float(urg_m),
                                "force_full_eval": False,
                                "state_at_fork": st_sub.clone(),
                                "obs_state_at_fork": obs_st_pre,
                                "m5_state_at_fork": m5_st_pre,
                                "prev_req_at_fork": prev_req_sub.detach().clone(),
                            }
                    if best_scored is None or s_mean > float(best_scored["disagree_score"]):
                        best_scored = {
                            "t_f": int(ti),
                            "k_fork": int(k_sim),
                            "root_source": ROOT_SOURCE_DISAGREEMENT,
                            "disagree_score": float(s_mean),
                            "d_act_mean": float(d_act_m),
                            "d_q_mean": float(d_q_m),
                            "urgency_mean": float(urg_m),
                            "force_full_eval": True,
                            "state_at_fork": st_sub.clone(),
                            "obs_state_at_fork": obs_st_pre,
                            "m5_state_at_fork": m5_st_pre,
                            "prev_req_at_fork": prev_req_sub.detach().clone(),
                        }

            scan_scorer.observe_tick(obs_v2_ti, obs_raw=obs_ti)

            act_ti = exec_sub[:, ti]
            st_sub, _ = hflash_step(
                batch_sub,
                st_sub,
                act_ti.to(device=sim_dev, dtype=batch_sub.dtype),
                k_sim,
                guard_mode=cfg.guard_mode,
                calm=False,
                unpermute=True,
            )
            obs_st_sub = obs_st_next
            m5_st_sub = m5_st_next
            prev_req_sub = act_ti

        chosen = best_triggered if best_triggered is not None else best_scored
        if chosen is None:
            chosen = {
                "t_f": 0,
                "k_fork": int(pre_steps),
                "root_source": ROOT_SOURCE_DISAGREEMENT,
                "disagree_score": 0.0,
                "d_act_mean": 0.0,
                "d_q_mean": 0.0,
                "urgency_mean": 0.0,
                "force_full_eval": True,
                "state_at_fork": st_after_pre.clone(),
                "obs_state_at_fork": obs_st_after_pre.clone(),
                "m5_state_at_fork": m5_st_after_pre.detach().clone(),
                "prev_req_at_fork": prev_req_after_pre.detach().clone(),
            }
        chosen["triggered_ticks"] = triggered_ticks
        return chosen

    def _run_handback_search_aux_step(
        self,
        *,
        tkt: SearchTicket,
        batch: ProcessBatch,
        buf: RolloutBuffer,
        pre_info: Mapping[str, Any],
        prior_b: torch.Tensor,
        dt_b: torch.Tensor,
        ks_act: Optional[torch.Tensor],
        ks_mask: Optional[torch.Tensor],
        obs_clean_seq: Optional[torch.Tensor],
        use_teacher_candidates: bool,
        step_timers: dict[str, float],
        force_random_floor: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run compact `search_at_fork(handback_consistent_eval=True)` on a `DisagreementRootScorer`-
        selected student-visited root and apply an isolated SmoothL1 update (`beta_search > 0`).

        Strictly drops ALL teacher signals (`teacher_act_seq=None`, `teacher_act_0=None`) whenever
        `use_teacher_candidates == False` (i.e. whenever `alpha_r == 0.0` or
        `tracker.force_teacher_free == True`).
        """
        cfg = self.cfg
        dev = self.device
        sim_dev = batch.device
        b = int(batch.n)
        g = max(1, int(buf.groups))
        t_len = int(buf.exec_act.shape[1])
        pre_steps = int(pre_info.get("k_offset", int(tkt.prehistory_steps)))
        unpaired_obs = tkt.prior_mode == "none"

        n_hs = max(1, min(int(cfg.handback_search_units), b))
        idx_sim = torch.arange(n_hs, device=sim_dev, dtype=torch.long)
        idx_g_dev = torch.arange(n_hs, device=dev, dtype=torch.long) * g

        batch_sub = batch.select_units(idx_sim)
        st_after_pre = pre_info["state_after_pre"].select_units(idx_sim)
        obs_st_after_pre = _select_obs_v2_state(pre_info["obs_state_after_pre"], slice(0, n_hs))
        prev_req_after_pre = pre_info["prev_req_after_pre"][:n_hs].detach().clone()
        prior_sub = prior_b[:n_hs].detach().clone()
        dt_sub = dt_b[:n_hs].detach().clone()
        m5_st_after_pre: M5State = (
            pre_info["ema_state_after_pre"].slice_batch(slice(0, n_hs)).detach().clone()
            if pre_info.get("ema_state_after_pre") is not None
            else self.ema_policy.init_state(n_hs, int(batch_sub.ncv), int(batch_sub.nmv), device=dev)
        )
        exec_sub = buf.exec_act[idx_g_dev]  # (n_hs, T, M)
        alive_sub = (buf.alive[idx_g_dev] > 0.5)  # (n_hs, T) bool

        # Constitutional invariant: strictly pass teacher_act_seq=None whenever alpha_r == 0 or Stage 3b!
        allow_teacher = bool(use_teacher_candidates) and (not self.tracker.force_teacher_free) and (ks_act is not None)
        teacher_act_seq: Optional[torch.Tensor] = (
            ks_act[idx_g_dev].detach() if (allow_teacher and ks_act is not None) else None
        )
        teacher_active_seq: Optional[torch.Tensor] = (
            obs_clean_seq[idx_g_dev].detach().to(device=dev, dtype=torch.bool)
            if (allow_teacher and obs_clean_seq is not None)
            else None
        )

        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")

        with self.ledger.time_section("t_fork_search_s", device=dev, step_accum=step_timers):
            sel = self._select_handback_root_with_scorer(
                tkt=tkt,
                batch_sub=batch_sub,
                st_after_pre=st_after_pre,
                obs_st_after_pre=obs_st_after_pre,
                m5_st_after_pre=m5_st_after_pre,
                prev_req_after_pre=prev_req_after_pre,
                prior_sub=prior_sub,
                dt_sub=dt_sub,
                exec_sub=exec_sub,
                alive_sub=alive_sub,
                teacher_act_seq=teacher_act_seq,
                teacher_active_seq=teacher_active_seq,
                force_random_floor=force_random_floor,
                k_offset=pre_steps,
            )
            t_f = int(sel["t_f"])
            k_fork = int(sel["k_fork"])
            st_sub: SimState = sel["state_at_fork"]
            obs_st_sub: ObsV2State = sel["obs_state_at_fork"]
            m5_st_sub: M5State = sel["m5_state_at_fork"]
            prev_req_sub: torch.Tensor = sel["prev_req_at_fork"]
            root_source: str = str(sel["root_source"])
            disagree_score: float = float(sel["disagree_score"])
            force_full_eval: bool = bool(sel["force_full_eval"])

            s_cfg = SearchConfig(
                n_candidates=max(6, int(cfg.handback_search_candidates)),
                cem_rounds=1,
                macro_len=4,
                horizon_ticks=max(8, min(int(cfg.handback_search_horizon), max(8, t_len // 2))),
                gamma=float(cfg.gamma),
                n_belief_worlds=2,
                guard_mode=cfg.guard_mode,
                use_bf16=self.use_bf16,
                compact_candidate_bank=True,
                handback_consistent_eval=True,
                handback_t0_trip_veto=True,
                full_horizon_hold=True,
                calm_hold_zero_mixture=True,
                prune_collapsed_worlds=True,
                lazy_hist_ring=True,
                fast_fp32_clip=True,
                reuse_offset0_state=True,
            )

            # Strictly drop teacher candidates whenever `not use_teacher_candidates` or `force_teacher_free`!
            tea_a0: Optional[torch.Tensor] = None
            tea_val_u: Optional[torch.Tensor] = None
            if allow_teacher and teacher_act_seq is not None:
                tea_a0 = teacher_act_seq[:, t_f].detach()
                if teacher_active_seq is not None:
                    tea_val_u = teacher_active_seq[:, t_f].detach().to(device=dev, dtype=torch.bool)
                else:
                    tea_val_u = torch.ones((n_hs,), device=dev, dtype=torch.bool)
                if tkt.prior_mode == "none":
                    tea_val_u = torch.zeros((n_hs,), device=dev, dtype=torch.bool)

            res = search_at_fork(
                self.ema_policy,
                batch_sub,
                st_sub,
                obs_state=obs_st_sub,
                m5_state=m5_st_sub,
                prev_req=prev_req_sub,
                prior=prior_sub,
                dt=dt_sub,
                fork_tick=k_fork,
                cfg=s_cfg,
                unpaired_obs=unpaired_obs,
                search_seed=int(tkt.search_seed ^ (t_f * 131 + 17)),
                calm=False,
                teacher_act_0=tea_a0,
                teacher_plan=None,
                teacher_valid_u=tea_val_u,
                force_full_eval=force_full_eval,
                device=dev,
            )

        # Isolated SmoothL1 update on student policy at fork tick (NEVER touches PPO IS ratios!)
        hs_loss_f = 0.0
        hs_improv_f = float(res.improvement_over_orig.float().mean().item())
        improv_gate = (res.improvement_over_orig > 0.0) & (res.sample_confidence > 0.05)
        if bool(improv_gate.any().item()):
            with self.ledger.time_section("t_student_update_s", device=dev, step_accum=step_timers):
                obs_fork = hflash_observe(batch_sub, st_sub, k_fork, units="normalized", unpaired=unpaired_obs)
                obs_v2_fork, _ = build_obs_v2_from_public_obs(
                    obs_fork, mv_req=prev_req_sub, state=obs_st_sub.clone(), units="normalized", device=dev
                )
                auth_fork, _ = compute_public_write_auth_and_clip(
                    obs_fork,
                    res.best_action.detach(),
                    device=dev,
                    unbatched=False,
                    use_fp64=(not bool(cfg.fast_fp32_clip)),
                )
                w_u = (res.sample_confidence.float() * improv_gate.float()).detach()
                w_um = w_u[:, None] * auth_fork.float()
                denom = w_um.sum().clamp_min(1.0)

                self.wrapper.policy.train()
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu_on, _ls_on, _ = self.wrapper.policy.step_act(
                        obs_v2_fork, prior_sub, dt_sub, m5_st_sub.detach()
                    )
                elem = F.smooth_l1_loss(
                    mu_on.float(),
                    res.best_action.detach().float(),
                    beta=float(cfg.handback_search_huber_beta),
                    reduction="none",
                )
                hs_loss_raw = (elem * w_um).sum() / denom
                hs_loss_f = float(hs_loss_raw.detach().item())
                scaled = float(cfg.beta_search) * hs_loss_raw
                scaled.backward()
                pol_params = [p for p in self.wrapper.policy.parameters() if p.requires_grad and p.grad is not None]
                if pol_params:
                    gn = float(torch.nn.utils.clip_grad_norm_(pol_params, float(cfg.grad_clip)).item())
                    if math.isfinite(gn) and math.isfinite(hs_loss_f):
                        self.optimizer.step()
                        update_ema(self.ema_policy, self.wrapper.policy, tau=float(cfg.ema_tau))
                self.optimizer.zero_grad(set_to_none=True)

        return {
            "handback_search_loss": float(hs_loss_f),
            "handback_search_improv": float(hs_improv_f),
            "handback_search_fork_tick": float(k_fork),
            "handback_root_source": root_source,
            "handback_disagree_score": float(disagree_score),
            "handback_force_full_eval": bool(force_full_eval),
            "handback_d_act_mean": float(sel["d_act_mean"]),
            "handback_d_q_mean": float(sel["d_q_mean"]),
            "handback_urgency_mean": float(sel["urgency_mean"]),
            "handback_triggered_ticks": list(sel["triggered_ticks"]),
        }

    # ------------------------------------------------------------------
    # Pure-DEV Evaluation + PR #627 Hold-Window Split Diagnostic
    # ------------------------------------------------------------------
    def run_dev_eval(
        self,
        completed_step: int,
        *,
        full_720: bool = False,
        stage_tag: Optional[str] = None,
        step_timers: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        steps_e = int(cfg.full_eval_steps) if full_720 else int(cfg.eval_steps)
        n_scale_e = float(cfg.full_eval_n_scale) if full_720 else float(cfg.eval_n_scale)
        mode_e: Literal["screen", "full_720"] = "full_720" if full_720 else "screen"
        st_lbl = stage_tag if stage_tag is not None else ("3b" if self.tracker.force_teacher_free else "3a")

        with self.ledger.time_section("t_eval_s", device=self.device, step_accum=step_timers):
            res = run_m5_dev_eval(
                self.ema_policy,
                suites=cfg.eval_suites,
                steps=steps_e,
                n_scale=n_scale_e,
                device=self.device,
                eval_mode=mode_e,
                return_full_report=True,
            )

        full_report = res.pop("full_report", None)
        split_line: Optional[str] = None
        split_summary: Optional[dict[str, Any]] = None
        if full_720 and isinstance(full_report, Mapping):
            try:
                rep_suites = full_report.get("suites") if isinstance(full_report.get("suites"), Mapping) else {}
                full_mask = load_hold_pre32_mask()
                if all(s in rep_suites for s in full_mask):
                    split_summary = summarize_hold_window_split(full_report, hold_mask=full_mask)
                else:
                    sub_mask = {s: m for s, m in full_mask.items() if s in rep_suites}
                    split_summary = (
                        summarize_hold_window_split(full_report, hold_mask=sub_mask) if sub_mask else None
                    )
                if split_summary is not None:
                    split_line = format_hold_window_split_line(split_summary, prefix=f"[step {completed_step}] ")
            except Exception:
                split_summary = None
                split_line = None

        b_sc = res.get("bench_score")
        b_safe = float(res.get("safe_pct", res.get("mean_safe_pct", 0.0)))
        if b_sc is not None and math.isfinite(float(b_sc)):
            sel_metric = "bench_0_100"
            sel_score = float(b_sc) - max(0.0, 100.0 - b_safe)
        else:
            sel_metric = "legacy_dev_score"
            sel_score = float(res["dev_score"])

        clean_res = _sanitize_json_tree(res)

        if full_720:
            self._full_eval_completed_steps.add(int(completed_step))
            self._last_full_eval_cache = (int(completed_step), dict(clean_res))
            if (
                (self.best_full720_metric is not None and self.best_full720_metric != sel_metric)
                or (self.best_full720_metric is None and self.best_full720_step >= 0 and sel_metric == "bench_0_100")
            ):
                self.best_full720_score = -1e18
            self.best_full720_metric = sel_metric
            if sel_score > self.best_full720_score:
                self.best_full720_score = sel_score
                self.best_full720_step = int(completed_step)
                self._export_actor(
                    self.best_full720_ckpt_path,
                    step_idx=completed_step,
                    extra_meta={"bench_score_full720": b_sc, "safe_pct_full720": b_safe},
                )
                write_text_atomic(
                    self.best_full720_eval_path,
                    json.dumps(
                        _sanitize_json_tree({"step": int(completed_step), "dev_eval": clean_res}),
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n",
                )
            full_json_path = self.out_dir / f"eval_full_720_step{completed_step}.json"
            write_text_atomic(
                full_json_path,
                json.dumps(
                    _sanitize_json_tree(
                        {
                            "step": int(completed_step),
                            "iter": int(completed_step),
                            "stage": st_lbl,
                            "dev_eval": clean_res,
                            "hold_window_split": split_summary,
                            "hold_window_split_line": split_line,
                            "compute_ledger": self.ledger.to_dict(),
                            "report": full_report,
                        }
                    ),
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
            )
            if b_sc is not None and math.isfinite(float(b_sc)):
                print(
                    f"[m5 dev-full720 @ step {completed_step}] score={float(b_sc):.1f}/100 "
                    f"safe={b_safe:.1f}% (loss={clean_res['mean_loss']:.2f}) -> {full_json_path.name}",
                    flush=True,
                )
            else:
                print(
                    f"[m5 dev-full720 @ step {completed_step}] safe={b_safe:.1f}% "
                    f"(loss={clean_res['mean_loss']:.2f}) -> {full_json_path.name}",
                    flush=True,
                )
            if split_line is not None:
                print(split_line, flush=True)
        else:
            if (
                (self.best_score_metric is not None and self.best_score_metric != sel_metric)
                or (self.best_score_metric is None and self.best_step >= 0 and sel_metric == "bench_0_100")
            ):
                self.best_dev_score = -1e18
            self.best_score_metric = sel_metric
            if sel_score > self.best_dev_score:
                self.best_dev_score = sel_score
                self.best_step = int(completed_step)
                self._export_actor(
                    self.best_actor_ckpt_path,
                    step_idx=completed_step,
                    extra_meta={"bench_score_screen": b_sc, "safe_pct_screen": b_safe},
                )
                write_text_atomic(
                    self.best_eval_path,
                    json.dumps(
                        _sanitize_json_tree({"step": int(completed_step), "dev_eval": clean_res}),
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n",
                )
            if b_sc is not None and math.isfinite(float(b_sc)):
                print(
                    f"[m5 dev-screen @ step {completed_step}] score={float(b_sc):.1f}/100 "
                    f"safe={b_safe:.1f}% (loss={clean_res['mean_loss']:.2f})",
                    flush=True,
                )
            else:
                print(
                    f"[m5 dev-screen @ step {completed_step}] safe={b_safe:.1f}% "
                    f"(loss={clean_res['mean_loss']:.2f}, steps={clean_res['steps']}, n_scale={clean_res['n_scale']})",
                    flush=True,
                )

        ev_record = _sanitize_json_tree(
            {
                "step": int(completed_step),
                "iter": int(completed_step),
                "mode": mode_e,
                "eval_mode": mode_e,
                "stage": st_lbl,
                "elapsed_s": round(float(self.ledger.t_total_s), 3),
                "ts": round(time.time(), 3),
                "hold_window_split_line": split_line,
                "compute_ledger": self.ledger.to_dict(),
                **clean_res,
            }
        )
        with self.eval_history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev_record, allow_nan=False) + "\n")
        return {
            "eval_record": ev_record,
            "dev_eval": clean_res,
            "hold_window_split_line": split_line,
        }

    # ------------------------------------------------------------------
    # Main Stage 3a -> Explicit Stage 3b Training Loop
    # ------------------------------------------------------------------
    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        dev = self.device
        resume_path = self._resolve_resume_path()
        if resume_path is not None:
            self.load_checkpoint(resume_path)
        elif not bool(cfg.append_logs):
            if self.metrics_path.is_file():
                self.metrics_path.unlink()
            if self.eval_history_path.is_file():
                self.eval_history_path.unlink()
        self._write_config_json()

        total_stage3 = cfg.total_iters
        if cfg.stop_after is not None:
            max_local = max(0, int(cfg.stop_after) - int(self.step_offset))
            stop_local = min(total_stage3, max_local)
        else:
            stop_local = total_stage3

        last_row: dict[str, Any] = {}
        completed_local = self.start_stage3_iter
        completed_global = self.step_offset + completed_local

        prefetcher: Optional[SearchBatchPrefetcher] = None
        if bool(cfg.env_prefetch) and (self.batch_builder is build_batch_for_search_ticket):
            prefetcher = SearchBatchPrefetcher(
                workers=max(1, int(cfg.env_workers)),
                max_prefetch=2,
                steps=int(cfg.episode_steps),
            )

        prefetched_local_up_to = int(self.start_stage3_iter)
        try:
            if prefetcher is not None:
                init_n = min(stop_local - self.start_stage3_iter, prefetcher.max_prefetch)
                for _ in range(max(0, init_n)):
                    g_idx_pre = self.step_offset + prefetched_local_up_to
                    t_pre = self.ticket_sampler(g_idx_pre, self.ticket_cfg)
                    if M5_TRAIN_SEED_MIN <= int(t_pre.env_seed) <= M5_TRAIN_SEED_MAX:
                        ew_pre = self._select_late_warmup_steps(g_idx_pre)
                        prefetcher.submit(t_pre, steps=int(cfg.episode_steps) + ew_pre)
                    prefetched_local_up_to += 1

            for local_iter in range(self.start_stage3_iter, stop_local):
                t_step0 = time.perf_counter()
                step_timers: dict[str, float] = {}
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)

                # 1. Explicit Stage 3b Transition (triggered strictly at `stage3b_start_iter`)
                if (
                    self.stage3b_start_iter is not None
                    and local_iter >= self.stage3b_start_iter
                    and not self.stage3b_entered
                ):
                    self.enter_explicit_stage3b(completed_global_step=self.step_offset + local_iter)

                stage_tag: Literal["3a", "3b"] = "3b" if self.tracker.force_teacher_free else "3a"
                if stage_tag == "3b":
                    assert self.tracker.force_teacher_free
                    assert self.teacher_bank is None

                global_iter_idx = self.step_offset + local_iter
                completed_local = local_iter + 1
                completed_global = global_iter_idx + 1
                extra_warm = self._select_late_warmup_steps(global_iter_idx)
                eff_build_steps = int(cfg.episode_steps) + int(extra_warm)

                if prefetcher is not None:
                    while (
                        len(prefetcher._pending) < prefetcher.max_prefetch
                        and prefetched_local_up_to < stop_local
                    ):
                        g_idx_pre = self.step_offset + prefetched_local_up_to
                        t_pre = self.ticket_sampler(g_idx_pre, self.ticket_cfg)
                        if M5_TRAIN_SEED_MIN <= int(t_pre.env_seed) <= M5_TRAIN_SEED_MAX:
                            ew_pre = self._select_late_warmup_steps(g_idx_pre)
                            prefetcher.submit(t_pre, steps=int(cfg.episode_steps) + ew_pre)
                        prefetched_local_up_to += 1

                # 2. Sample fresh training ticket (strictly within M5_TRAIN_SEED_MIN..MAX) & build batch
                with self.ledger.time_section("t_env_build_s", device=dev, step_accum=step_timers):
                    tkt = self.ticket_sampler(global_iter_idx, self.ticket_cfg)
                    if not (M5_TRAIN_SEED_MIN <= int(tkt.env_seed) <= M5_TRAIN_SEED_MAX):
                        raise ValueError(
                            f"ZERO-LEAKAGE VIOLATION: ticket env_seed={tkt.env_seed} outside "
                            f"[{M5_TRAIN_SEED_MIN}, {M5_TRAIN_SEED_MAX}]"
                        )
                    if prefetcher is not None:
                        batch, state_init, wo_meta = prefetcher.get(tkt, device=dev, steps=eff_build_steps)
                    else:
                        batch, state_init, wo_meta = self.batch_builder(
                            tkt, steps=eff_build_steps, device=dev
                        )

                is_wired = bool(wo_meta.get("wired", False)) or (batch.wiring_spec is not None)
                regime = regime_key_from_ticket(tkt, wired=is_wired)
                m5_ticket = _search_ticket_to_m5_ticket(tkt)

                # 3. 100% Autonomous Student On-Policy Rollout (`groups=4`, `rollout_source="autonomous_student"`)
                pre_info: Optional[dict[str, Any]] = None
                with self.ledger.time_section("t_student_rollout_s", device=dev, step_accum=step_timers):
                    self.wrapper.eval()
                    if extra_warm > 0:
                        unpaired_obs_r = m5_ticket.prior_mode == "none"
                        obs0_r = hflash_observe(batch, state_init, 0, units="normalized", unpaired=unpaired_obs_r)
                        prior_b_w = _build_training_prior(
                            obs0_r, prior_mode=m5_ticket.prior_mode, seed=m5_ticket.env_seed, device=dev
                        )
                        dt_b_w = obs0_r["dt"].to(device=dev, dtype=torch.float32).reshape(int(batch.n))
                        pre_info = self._replay_prehistory_base(
                            batch,
                            state_init,
                            m5_ticket,
                            prior_b=prior_b_w,
                            dt_b=dt_b_w,
                            warm_ema_policy=True,
                            n_ema_units=int(batch.n),
                            extra_warm=extra_warm,
                        )
                        buf = rollout_m5_batch(
                            self.wrapper,
                            batch,
                            pre_info["state_after_pre"].clone(),
                            m5_ticket,
                            self.m5_train_cfg,
                            device=dev,
                            use_bf16=self.use_bf16,
                            k_offset_override=int(pre_info["k_offset"]),
                            obs_state_init=pre_info["obs_state_after_pre"],
                            m5_state_init=pre_info["ema_state_after_pre"],
                            prev_req_init=pre_info["prev_req_after_pre"],
                            prior_init=prior_b_w,
                            dt_init=dt_b_w,
                        )
                    else:
                        buf = rollout_m5_batch(
                            self.wrapper,
                            batch,
                            state_init.clone(),
                            m5_ticket,
                            self.m5_train_cfg,
                            device=dev,
                            use_bf16=self.use_bf16,
                        )
                assert buf.rollout_source == "autonomous_student"
                live_steps_step = int(buf.alive.sum().item())
                self.ledger.add_student_env_ticks(
                    live_steps_step + int(batch.n) * (int(tkt.prehistory_steps) + int(extra_warm))
                )

                # 4. Determine per-regime alpha (with smooth Stage 3a withdrawal ceiling), probe, & handback cadence
                alpha_raw = float(self.tracker.get_alpha(regime))
                if (
                    bool(cfg.smooth_alpha_ceiling)
                    and int(cfg.stage3a_iters) > 0
                    and not self.tracker.force_teacher_free
                ):
                    ceil_frac = max(0.0, 1.0 - float(local_iter) / float(max(1, int(cfg.stage3a_iters))))
                    alpha_r = min(alpha_raw, float(cfg.alpha_max) * ceil_frac)
                else:
                    alpha_r = alpha_raw
                if stage_tag == "3b":
                    assert alpha_r == 0.0

                need_kickstart = (
                    (not self.tracker.force_teacher_free)
                    and (alpha_r > 0.0)
                    and (self.teacher_bank is not None)
                )

                need_probe = False
                if (
                    (not self.tracker.force_teacher_free)
                    and (self.teacher_bank is not None)
                    and int(cfg.probe_every) > 0
                    and (completed_local % int(cfg.probe_every) == 0)
                ):
                    st_r = self.tracker.get_state(regime)
                    is_withdrawn_r = bool(st_r is not None and st_r.withdrawn)
                    if not is_withdrawn_r:
                        need_probe = True
                    else:
                        probe_slot = completed_local // int(cfg.probe_every)
                        need_probe = (probe_slot % int(cfg.probe_withdrawn_audit_every) == 0)

                stage3b_hs_disabled = bool(cfg.stage3b_disable_handback_search) and bool(
                    self.tracker.force_teacher_free
                )
                need_handback_search = (
                    (not stage3b_hs_disabled)
                    and float(cfg.beta_search) > 0.0
                    and int(cfg.handback_search_every) > 0
                    and (completed_local % int(cfg.handback_search_every) == 0)
                )

                # 5. Replay deterministic base prehistory ONLY when not already computed by late warmup
                g_eff = max(1, int(buf.groups))
                prior_b = buf.prior[::g_eff]
                dt_b = buf.dt[::g_eff]
                if pre_info is None and (need_kickstart or need_probe or need_handback_search):
                    n_ema_warm = 0
                    if need_probe:
                        n_ema_warm = max(n_ema_warm, min(int(cfg.probe_max_units), int(batch.n)))
                    if need_handback_search:
                        n_ema_warm = max(n_ema_warm, min(int(cfg.handback_search_units), int(batch.n)))
                    pre_info = self._replay_prehistory_base(
                        batch,
                        state_init,
                        m5_ticket,
                        prior_b=prior_b,
                        dt_b=dt_b,
                        warm_ema_policy=(n_ema_warm > 0),
                        n_ema_units=n_ema_warm,
                        extra_warm=0,
                    )

                # 6. Query CausalTeacherBank on student-visited states ONLY when Stage 3a & alpha_r > 0.0
                teacher_calls_step = 0
                teacher_kind_used: Optional[str] = None
                ks_act: Optional[torch.Tensor] = None
                ks_mask: Optional[torch.Tensor] = None
                obs_clean_seq: Optional[torch.Tensor] = None

                if need_kickstart:
                    assert pre_info is not None
                    ks_act, ks_mask, obs_clean_seq, assignment = self._query_teacher_on_student_rollout(
                        tkt=tkt,
                        batch=batch,
                        wo_meta=wo_meta,
                        buf=buf,
                        pre_info=pre_info,
                        step_timers=step_timers,
                    )
                    teacher_calls_step += 1
                    teacher_kind_used = assignment.teacher_kind

                # 7. On-Policy PPO + Optional Detached Kickstart Update
                cur_lr = float(self.optimizer.param_groups[0]["lr"])
                eff_alpha = alpha_r if need_kickstart else 0.0
                if stage_tag == "3a":
                    a_max_f = float(cfg.alpha_max)
                    if a_max_f <= 1e-6 or eff_alpha <= 1e-6:
                        self.s3a_alpha_zero_steps += 1
                    elif eff_alpha >= a_max_f - 1e-6:
                        self.s3a_alpha_max_steps += 1
                    else:
                        self.s3a_alpha_partial_steps += 1
                with self.ledger.time_section("t_student_update_s", device=dev, step_accum=step_timers):
                    self.wrapper.train()
                    upd = ppo_update_m5(
                        self.wrapper,
                        self.ema_policy,
                        self.optimizer,
                        buf,
                        self.m5_train_cfg,
                        device=dev,
                        use_bf16=self.use_bf16,
                        kickstart_act=ks_act,
                        kickstart_mask=ks_mask,
                        kickstart_alpha=eff_alpha,
                        kickstart_huber_beta=float(cfg.kickstart_huber_beta),
                    )
                self.scheduler.step()

                # 8. Optional Handback-Consistent Fork Search Aux Step (ZERO teacher candidates when alpha == 0 or 3b!)
                hs_loss = 0.0
                hs_improv = 0.0
                hs_root_source: Optional[str] = None
                hs_disagree_score = 0.0
                if need_handback_search:
                    assert pre_info is not None
                    hs_out = self._run_handback_search_aux_step(
                        tkt=tkt,
                        batch=batch,
                        buf=buf,
                        pre_info=pre_info,
                        prior_b=prior_b,
                        dt_b=dt_b,
                        ks_act=ks_act,
                        ks_mask=ks_mask,
                        obs_clean_seq=obs_clean_seq,
                        use_teacher_candidates=need_kickstart,
                        step_timers=step_timers,
                    )
                    hs_loss = float(hs_out["handback_search_loss"])
                    hs_improv = float(hs_out["handback_search_improv"])
                    hs_root_source = str(hs_out["handback_root_source"])
                    hs_disagree_score = float(hs_out["handback_disagree_score"])

                # 9. Paired CRN Fresh-Train Probe (Stage 3a only; skipped on withdrawn regimes except 1-in-16 audit)
                probe_ran = False
                probe_margin: Optional[float] = None
                if need_probe:
                    assert pre_info is not None
                    probe_rec = self._run_regime_probe(
                        tkt=tkt,
                        regime=regime,
                        batch=batch,
                        wo_meta=wo_meta,
                        pre_info=pre_info,
                        prior_b=prior_b,
                        dt_b=dt_b,
                        step_timers=step_timers,
                    )
                    probe_ran = True
                    probe_margin = float(probe_rec["margin"])
                    teacher_calls_step += 1
                    if teacher_kind_used is None:
                        teacher_kind_used = str(probe_rec.get("teacher_kind"))

                # Hard Stage 3b verification invariant: ZERO teacher calls!
                if stage_tag == "3b":
                    assert teacher_calls_step == 0, (
                        f"Constitutional Stage 3b violation: teacher_calls_step={teacher_calls_step} != 0"
                    )
                    assert eff_alpha == 0.0

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                step_s = max(0.0, time.perf_counter() - t_step0)
                peak_vram_gb = (
                    float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if dev.type == "cuda" else 0.0
                )
                trip_rate = float(buf.ever_tripped.float().mean().item())
                fail_rate = float(buf.ever_failed.float().mean().item())
                mean_raw_op = float((buf.raw_op * buf.alive).sum().item() / max(live_steps_step, 1))
                tracker_sum = self.tracker.summary_dict()

                # 10. Periodic Checkpoint Save (BEFORE evals so interruptions never lose training steps)
                need_save = (
                    int(cfg.save_every) > 0
                    and (completed_global % int(cfg.save_every) == 0 or completed_local == stop_local)
                )
                if need_save:
                    self.save_checkpoint(completed_global, completed_local)

                # 11. Pure-DEV Evaluations (screen & full_720, incl. exact Comment #19 handoff milestones)
                did_eval = False
                eval_bench_score: Optional[float] = None
                eval_mode_step: Optional[str] = None
                if int(cfg.eval_every) > 0 and (completed_global % int(cfg.eval_every) == 0):
                    ev_s = self.run_dev_eval(
                        completed_global, full_720=False, stage_tag=stage_tag, step_timers=step_timers
                    )
                    eval_bench_score = ev_s["dev_eval"].get("bench_score")
                    eval_mode_step = "screen"
                    did_eval = True
                # If `completed_global` is the exact Stage 3a -> 3b handoff step AND Stage 3b starts on the
                # immediately following iteration, defer `full_720` to `enter_explicit_stage3b()` so it runs
                # ONCE (populating `stage3b_entry_eval.json` without duplicating a second `full_720`!).
                defer_full_to_s3b_entry = (
                    self.stage3b_start_iter is not None
                    and (not self.stage3b_entered)
                    and (completed_local == int(self.stage3b_start_iter))
                    and (int(self.stage3b_start_iter) < stop_local)
                    and (int(completed_global) in self._full_eval_milestone_set)
                )
                want_full_eval = (
                    (int(cfg.full_eval_every) > 0 and (completed_global % int(cfg.full_eval_every) == 0))
                    or (int(completed_global) in self._full_eval_milestone_set)
                )
                if (
                    want_full_eval
                    and (not defer_full_to_s3b_entry)
                    and (int(completed_global) not in self._full_eval_completed_steps)
                ):
                    ev_f = self.run_dev_eval(
                        completed_global, full_720=True, stage_tag=stage_tag, step_timers=step_timers
                    )
                    eval_bench_score = ev_f["dev_eval"].get("bench_score")
                    eval_mode_step = "full_720"
                    did_eval = True
                if need_save and did_eval:
                    self.save_checkpoint(completed_global, completed_local)

                # 12. Strict RFC-8259 Metrics Logging
                row = _sanitize_json_tree(
                    {
                        "step": int(completed_global),
                        "iter": int(completed_global),
                        "stage3_iter": int(completed_local),
                        "stage": stage_tag,
                        "domain": str(tkt.domain),
                        "family": str(tkt.family),
                        "shape": str(tkt.shape),
                        "prior": str(tkt.prior_mode),
                        "wired": bool(is_wired),
                        "regime": _format_regime_key(regime),
                        "batch_size": int(tkt.batch_size),
                        "groups": int(buf.groups),
                        "steps": int(cfg.episode_steps),
                        "late_warmup_steps": int(extra_warm),
                        "lr": float(cur_lr),
                        "step_s": round(step_s, 4),
                        "elapsed_s": round(float(self.ledger.t_total_s), 3),
                        "peak_vram_gb": round(peak_vram_gb, 3),
                        "op_cost": round(mean_raw_op, 4),
                        "mean_raw_op": round(mean_raw_op, 4),
                        "loss_total": float(upd["loss_total"]),
                        "ppo_loss": float(upd["policy_loss"]),
                        "policy_loss": float(upd["policy_loss"]),
                        "kl_ema": float(upd["kl_ema"]),
                        "entropy": float(upd["entropy"]),
                        "critic_loss": float(upd["critic_loss"]),
                        "aux_loss": float(upd["aux_loss"]),
                        "aux_sign_acc": upd["aux_sign_acc"],
                        "kickstart_alpha": float(eff_alpha),
                        "kickstart_loss": float(upd["kickstart_loss"]),
                        "handback_search_loss": float(hs_loss),
                        "handback_search_improv": float(hs_improv),
                        "handback_root_source": hs_root_source,
                        "handback_disagree_score": float(hs_disagree_score),
                        "grad_norm": float(upd["grad_norm"]),
                        "adv_rms": float(upd["adv_rms"]),
                        "clip_frac": float(upd["clip_frac"]),
                        "replay_error": float(upd["replay_error"]),
                        "trip_rate": float(trip_rate),
                        "fail_rate": float(fail_rate),
                        "gpu_hours_teacher": float(self.ledger.gpu_hours_teacher),
                        "gpu_hours_student": float(self.ledger.gpu_hours_student),
                        "gpu_hours_train": float(self.ledger.gpu_hours_train),
                        "gpu_hours_total": float(self.ledger.gpu_hours_total),
                        "teacher_compute_frac": float(self.ledger.teacher_compute_frac),
                        "cum_teacher_ticks_omniplan": int(self.ledger.cum_teacher_ticks_omniplan),
                        "cum_teacher_ticks_hflash": int(self.ledger.cum_teacher_ticks_hflash),
                        "cum_student_env_ticks": int(self.ledger.cum_student_env_ticks),
                        "regime_withdrawn_count": int(tracker_sum["n_regimes_withdrawn"]),
                        "regime_seen_count": int(tracker_sum["n_regimes_seen"]),
                        "weighted_mean_alpha": float(tracker_sum["weighted_mean_alpha"]),
                        "force_teacher_free": bool(self.tracker.force_teacher_free),
                        "stage3b_handback_search_disabled": bool(cfg.stage3b_disable_handback_search),
                        "s3a_alpha_max_steps": int(self.s3a_alpha_max_steps),
                        "s3a_alpha_partial_steps": int(self.s3a_alpha_partial_steps),
                        "s3a_alpha_zero_steps": int(self.s3a_alpha_zero_steps),
                        "teacher_calls_step": int(teacher_calls_step),
                        "teacher_kind": teacher_kind_used,
                        "probe_ran": bool(probe_ran),
                        "probe_margin": probe_margin,
                        "eval_bench_score": eval_bench_score,
                        "eval_mode": eval_mode_step,
                        "step_timers": step_timers,
                    }
                )
                last_row = row
                with self.metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, allow_nan=False) + "\n")

                if int(cfg.log_every) > 0 and (
                    completed_global % int(cfg.log_every) == 0 or completed_local == stop_local
                ):
                    print(
                        f"[m5-v5:{stage_tag} step={completed_global}/{cfg.total_planned_steps}] "
                        f"{tkt.domain}:{tkt.family} ({tkt.shape}, prior={tkt.prior_mode}, wired={is_wired}) "
                        f"op={mean_raw_op:.3f} trip={trip_rate:.3f} ppo={upd['policy_loss']:.4f} "
                        f"ks={upd['kickstart_loss']:.4f} (a={eff_alpha:.3f}) "
                        f"t_calls={teacher_calls_step} wd={tracker_sum['n_regimes_withdrawn']} "
                        f"tfree={int(self.tracker.force_teacher_free)} "
                        f"gpu_h_tr={self.ledger.gpu_hours_train:.4f} (tea={self.ledger.teacher_compute_frac:.2%})",
                        flush=True,
                    )
        finally:
            if prefetcher is not None:
                prefetcher.close()

        if (
            bool(cfg.final_full_eval)
            and completed_local == total_stage3
            and (int(completed_global) not in self._full_eval_completed_steps)
        ):
            self.run_dev_eval(completed_global, full_720=True)

        self.save_checkpoint(completed_global, completed_local)
        return {
            "model_name": m5_model_name(self.m5_cfg),
            "params": int(m5_model_size(self.m5_cfg)),
            "completed_step": int(completed_global),
            "completed_stage3_iter": int(completed_local),
            "stage": "3b" if self.tracker.force_teacher_free else "3a",
            "force_teacher_free": bool(self.tracker.force_teacher_free),
            "stage3b_entered": bool(self.stage3b_entered),
            "stage3b_handback_search_disabled": bool(cfg.stage3b_disable_handback_search),
            **self.stage3a_alpha_buckets(),
            "full_eval_completed_steps": sorted(int(s) for s in self._full_eval_completed_steps),
            "actor_ckpt": str(self.actor_ckpt_path),
            "best_actor_ckpt": str(self.best_actor_ckpt_path),
            "best_full720_ckpt": (
                str(self.best_full720_ckpt_path) if self.best_full720_ckpt_path.is_file() else None
            ),
            "actor_stage3b_start_ckpt": (
                str(self.actor_stage3b_start_path) if self.actor_stage3b_start_path.is_file() else None
            ),
            "stage3b_entry_eval_path": (
                str(self.stage3b_entry_eval_path) if self.stage3b_entry_eval_path.is_file() else None
            ),
            "last_ckpt": str(self.last_ckpt_path),
            "best_dev_score": None if self.best_step < 0 else float(self.best_dev_score),
            "best_step": int(self.best_step),
            "best_full720_score": None if self.best_full720_step < 0 else float(self.best_full720_score),
            "best_full720_step": int(self.best_full720_step),
            "tracker_summary": self.tracker.summary_dict(),
            "compute_ledger": self.ledger.to_dict(),
            "last_metrics": last_row,
        }


def _slice_obs_v2_batch(step: Any, b_sl: slice) -> Any:
    from aio.m4.obs_v2 import ObsV2Step

    return ObsV2Step(
        cv_feat=step.cv_feat[b_sl],
        mv_feat=step.mv_feat[b_sl],
        dy_innov=step.dy_innov[b_sl],
        d2y_innov=step.d2y_innov[b_sl],
        du_innov=step.du_innov[b_sl],
        cv_mask=step.cv_mask[b_sl],
        mv_mask=step.mv_mask[b_sl],
        is_dv=step.is_dv[b_sl],
        is_flat=step.is_flat[b_sl],
        err_eff=step.err_eff[b_sl],
        viol_lo=step.viol_lo[b_sl],
        viol_hi=step.viol_hi[b_sl],
        log_stiff=step.log_stiff[b_sl],
        cv_weight=step.cv_weight[b_sl],
        mv_auth=step.mv_auth[b_sl],
    )


# ==============================================================================
# Convenience Entrypoints & Unified End-to-End Orchestrator
# ==============================================================================
def run_v5_stage3(
    cfg: V5Stage3Config,
    *,
    teacher_bank: Optional[CausalTeacherBank] = None,
    initial_ledger: Optional[ComputeLedger] = None,
    initial_policy: Optional[M5Policy] = None,
    initial_aux_heads: Optional[M5AuxSysIDHeads] = None,
    initial_best: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Run Stage 3a -> explicit Stage 3b training via `V5Stage3Engine`."""
    engine = V5Stage3Engine(
        cfg,
        teacher_bank=teacher_bank,
        initial_ledger=initial_ledger,
        initial_policy=initial_policy,
        initial_aux_heads=initial_aux_heads,
        initial_best=initial_best,
    )
    return engine.train()


def _resolve_unified_resume_ckpt(out_dir: Path, resume: Optional[str]) -> Optional[Path]:
    if resume is None or str(resume).strip() == "":
        return None
    if str(resume).strip().upper() == "AUTO":
        cand = out_dir / "last.pt"
        return cand if cand.is_file() else None
    p = Path(resume).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    return p


def run_v5_unified_pipeline(
    *,
    stage: Literal["1", "3a", "3b", "all"] = "all",
    stage1_cfg: Optional[Stage1DaggerConfig] = None,
    stage3_cfg: Optional[V5Stage3Config] = None,
    teacher_bank: Optional[CausalTeacherBank] = None,
    min_stage1_full720_score: Optional[float] = None,
) -> dict[str, Any]:
    """Unified M.5 V5 end-to-end orchestrator supporting `--stage {1, 3a, 3b, all}` & seamless `--resume`.

    When `stage == "all"`:
      1. Inspects resume checkpoint (`last.pt` or explicit `--resume`) if provided:
           - If already inside Stage 3 (`trainer == "m5_v5_stage3"`), skips Stage 1 and resumes
             `V5Stage3Engine` directly with preserved `ComputeLedger` & `RegimeWithdrawalTracker`.
           - If mid-Stage-1 (`step < stage1_total`), resumes `M5Stage1DaggerTrainer` to completion
             (respecting global `--stop-after`), then seamlessly hands off weights + `aux_heads` +
             `ComputeLedger` + `teacher_bank` to `V5Stage3Engine`.
           - If Stage 1 finished right at boundary (`step == stage1_total`), hands off from `last.pt`
             into `V5Stage3Engine` with `step_offset = stage1_total` and `append_logs = True`.
      2. When starting fresh, runs Stage 1a + Stage 1b DAgger via `M5Stage1DaggerTrainer`, then
         hands off in-memory weights, `aux_heads`, `ComputeLedger`, and `teacher_bank` straight
         into `V5Stage3Engine` for Stage 3a + explicit Stage 3b!
    """
    if stage == "1":
        if stage1_cfg is None:
            raise ValueError("stage1_cfg is required when stage == '1'")
        trainer = M5Stage1DaggerTrainer(stage1_cfg, teacher_bank=teacher_bank)
        return trainer.train()

    if stage in ("3a", "3b"):
        if stage3_cfg is None:
            raise ValueError(f"stage3_cfg is required when stage == {stage!r}")
        return run_v5_stage3(stage3_cfg, teacher_bank=teacher_bank)

    if stage != "all":
        raise ValueError(f"Unsupported stage={stage!r}; expected '1', '3a', '3b', or 'all'")

    if stage1_cfg is None or stage3_cfg is None:
        raise ValueError("Both stage1_cfg and stage3_cfg are required when stage == 'all'")

    out_dir = Path(stage3_cfg.out_dir).expanduser()
    stage1_total = stage1_cfg.total_iters
    total_planned = stage1_total + stage3_cfg.total_iters
    global_stop_after = stage3_cfg.stop_after if stage3_cfg.stop_after is not None else stage1_cfg.stop_after
    resume_spec = stage3_cfg.resume if stage3_cfg.resume is not None else stage1_cfg.resume
    resume_ckpt = _resolve_unified_resume_ckpt(out_dir, resume_spec)
    gate_min_score: Optional[float] = (
        float(min_stage1_full720_score)
        if min_stage1_full720_score is not None
        else (
            float(stage3_cfg.min_stage1_full720_score)
            if stage3_cfg.min_stage1_full720_score is not None
            else None
        )
    )

    def _check_readiness_gate(
        *,
        s1_best_full720: Any,
        s1_best_full720_step: int,
        completed_step: int,
        ledger_dict: dict[str, Any],
        s1_res: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        if gate_min_score is None:
            return None
        val_f = float(s1_best_full720) if s1_best_full720 is not None else -1e18
        has_valid = (int(s1_best_full720_step) >= 0) and math.isfinite(val_f) and (val_f > -1e17)
        if (not has_valid) or (val_f < gate_min_score):
            print(
                f"[m5-v5 readiness gate] Stage 1 best_full720_score="
                f"{(f'{val_f:.2f}' if has_valid else 'None')} < "
                f"min_stage1_full720_score={gate_min_score:.2f}; skipping Stage 3 RL.",
                flush=True,
            )
            out_skip: dict[str, Any] = {
                "stage": "1",
                "completed_step": int(completed_step),
                "best_full720_score": (val_f if has_valid else None),
                "min_stage1_full720_score": float(gate_min_score),
                "stage3_skipped_reason": "stage1_below_readiness_gate",
                "compute_ledger": ledger_dict,
            }
            if s1_res is not None:
                out_skip["stage1_result"] = s1_res
            return out_skip
        return None

    # Case 1: Resuming an existing run
    if resume_ckpt is not None:
        ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        if isinstance(ck, Mapping) and ck.get("trainer") == "m5_v5_stage3":
            # Already in Stage 3a / 3b -> resume V5Stage3Engine directly!
            s3_resume_cfg = V5Stage3Config(
                **{
                    **asdict(stage3_cfg),
                    "resume": str(resume_ckpt),
                    "init_from": None,
                    "step_offset": int(ck.get("step_offset", stage1_total)),
                    "planned_total_steps": int(total_planned),
                    "append_logs": True,
                    "stop_after": global_stop_after,
                }
            )
            return run_v5_stage3(s3_resume_cfg, teacher_bank=teacher_bank)

        # Checkpoint is from Stage 1
        ck_step = int(ck.get("step", 0)) if isinstance(ck, Mapping) else 0
        if ck_step >= stage1_total:
            # Stage 1 already finished cleanly at boundary -> enforce readiness gate before Stage 3!
            gate_skip = _check_readiness_gate(
                s1_best_full720=ck.get("best_full720_score", -1e18),
                s1_best_full720_step=int(ck.get("best_full720_step", -1)),
                completed_step=ck_step,
                ledger_dict=(dict(ck.get("compute_ledger") or {}) if isinstance(ck, Mapping) else {}),
            )
            if gate_skip is not None:
                return gate_skip
            s3_handoff_cfg = V5Stage3Config(
                **{
                    **asdict(stage3_cfg),
                    "init_from": str(resume_ckpt),
                    "resume": None,
                    "step_offset": int(ck_step),
                    "planned_total_steps": int(total_planned),
                    "append_logs": True,
                    "stop_after": global_stop_after,
                }
            )
            init_best = {
                "best_dev_score": ck.get("best_dev_score", -1e18),
                "best_step": ck.get("best_step", -1),
                "best_score_metric": "bench_0_100",
                "best_full720_score": ck.get("best_full720_score", -1e18),
                "best_full720_step": ck.get("best_full720_step", -1),
                "best_full720_metric": "bench_0_100",
            }
            return run_v5_stage3(
                s3_handoff_cfg,
                teacher_bank=teacher_bank,
                initial_best=init_best,
            )

        # Mid-Stage-1 resume -> finish Stage 1 up to global_stop_after
        s1_stop = (
            min(stage1_total, int(global_stop_after))
            if global_stop_after is not None
            else stage1_total
        )
        s1_res_cfg = Stage1DaggerConfig(
            **{
                **asdict(stage1_cfg),
                "resume": str(resume_ckpt),
                "stop_after": s1_stop,
            }
        )
        s1_trainer = M5Stage1DaggerTrainer(s1_res_cfg, teacher_bank=teacher_bank)
        s1_res = s1_trainer.train()
        if int(s1_res["completed_step"]) < stage1_total or (
            global_stop_after is not None and int(global_stop_after) <= stage1_total
        ):
            return {
                "stage": "1",
                "completed_step": int(s1_res["completed_step"]),
                "stage1_result": s1_res,
                "compute_ledger": s1_trainer.ledger.to_dict(),
            }
    else:
        # Case 2: Fresh end-to-end run starting from Stage 1
        s1_stop = (
            min(stage1_total, int(global_stop_after))
            if global_stop_after is not None
            else stage1_total
        )
        s1_fresh_cfg = Stage1DaggerConfig(
            **{
                **asdict(stage1_cfg),
                "resume": None,
                "stop_after": s1_stop,
            }
        )
        s1_trainer = M5Stage1DaggerTrainer(s1_fresh_cfg, teacher_bank=teacher_bank)
        s1_res = s1_trainer.train()
        if int(s1_res["completed_step"]) < stage1_total or (
            global_stop_after is not None and int(global_stop_after) <= stage1_total
        ):
            return {
                "stage": "1",
                "completed_step": int(s1_res["completed_step"]),
                "stage1_result": s1_res,
                "compute_ledger": s1_trainer.ledger.to_dict(),
            }

    # Enforce Stage 1 -> Stage 3 readiness gate before entering RL!
    gate_skip = _check_readiness_gate(
        s1_best_full720=s1_trainer.best_full720_score,
        s1_best_full720_step=s1_trainer.best_full720_step,
        completed_step=int(s1_res["completed_step"]),
        ledger_dict=s1_trainer.ledger.to_dict(),
        s1_res=s1_res,
    )
    if gate_skip is not None:
        return gate_skip

    # Seamless in-memory Stage 1 -> Stage 3 handoff (reuses weights, aux_heads, ComputeLedger & teacher_bank!)
    s3_handoff_cfg = V5Stage3Config(
        **{
            **asdict(stage3_cfg),
            "init_from": None,
            "resume": None,
            "step_offset": int(stage1_total),
            "planned_total_steps": int(total_planned),
            "append_logs": True,
            "stop_after": global_stop_after,
        }
    )
    init_best = {
        "best_dev_score": s1_trainer.best_dev_score,
        "best_step": s1_trainer.best_step,
        "best_score_metric": "bench_0_100",
        "best_full720_score": s1_trainer.best_full720_score,
        "best_full720_step": s1_trainer.best_full720_step,
        "best_full720_metric": "bench_0_100",
    }
    s3_res = run_v5_stage3(
        s3_handoff_cfg,
        teacher_bank=s1_trainer.teacher_bank,
        initial_ledger=s1_trainer.ledger,
        initial_policy=s1_trainer.ema_policy,
        initial_aux_heads=s1_trainer.aux_heads,
        initial_best=init_best,
    )
    s3_res["stage1_result"] = s1_res
    return s3_res


__all__ = [
    "V5Stage3Config",
    "V5Stage3Engine",
    "load_init_weights_into_stage3",
    "run_v5_stage3",
    "run_v5_unified_pipeline",
]
