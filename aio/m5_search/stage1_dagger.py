"""Stage 1 Causal Teacher Bank Bulk Imitation (Phase 1a) & Student-Rollout DAgger (Phase 1b) for AIO M.5 V5.

Trains pure-neural `M5Policy` (default `medium` + `use_intent_memory=True` = `25.65M`,
`AIO M.5.26M.PureNeural`, supporting `tiny`/`small`/`medium`/`large`):
  - **Phase 1a (`stage1a_iters`)**:
      Bulk sequence imitation on fresh multi-domain training tickets (`sample_search_ticket` with
      `prioritize_long_cross=True`), prehistory `T_pre` + `T = 192` causal teacher rollout advancing
      strictly via real `exec_act`, SmoothL1 (`beta=0.05`) on
        `loss_mask = auth_mask & alive_pre & art3_identifiable_mask & obs_clean_mask`
      plus optional training-only `M5AuxSysIDHeads` (`w_aux=0.05`) and `SymlogTwoHotValueHead`
      warmup (`w_val=0.25`) from realized episode discounted returns.
  - **Phase 1b (`stage1b_iters`, DAgger)**:
      Student rolls out `T_pre + T = 192` advancing strictly via student's real executed `exec_act`
      (with optional low exploration `dagger_sigma_scale=0.10`), then queries teachers on the
      **student-visited states**:
        * One-shot parallel `warmup_prefix_state` + `forward_seq(..., dual_mv=None)` for `OmniPlan`
        * Online `AdaptiveCausalOracleM2` query on student's live `SimState` for Oracle episodes
        * Online public `StaticMPC` query on student's public `obs_t` for unwired fault episodes
      Logs `disagreement_rms` and `disagreement_max`, and updates via a dual-tag ring replay buffer
      mixing recent Phase 1a + Phase 1b trajectories so basic skills never regress.
  - **100% Pure-Neural Deploy & Accounting**:
      * Export `actor.pt`, `best_actor.pt`, and `best_full720.pt` strictly via
        `export_deploy_actor_checkpoint` (zero teacher/oracle/critic/aux keys).
      * Persist `ComputeLedger` inside `last.pt` and `metrics.jsonl` so `gpu_hours_train` ALWAYS
        includes teacher compute.
      * Run Pure-DEV exact `0-100` eval (`--eval-every`) and full 720-step Hold-Window split
        diagnostic (`--full-eval-every`, `format_hold_window_split_line`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from aio.m4.core_v5 import (
    M5_SIZES,
    M5AuxSysIDHeads,
    M5Config,
    M5Policy,
    M5State,
    m5_model_name,
    m5_model_size,
)
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    format_hold_window_split_line,
    summarize_hold_window_split,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    _active_fault_masks_at_k,
    _build_training_prior,
    _clean_metric_json,
    _cosine_lr,
    _incumbent_prehistory_action,
    _resolve_device,
    extract_static_sysid_targets,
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
from aio.m5_search.engine import (
    SearchBatchPrefetcher,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.policy_init import (
    DEFAULT_SAFE_ACTION_INIT_GAIN,
    export_deploy_actor_checkpoint,
)
from aio.m5_search.teacher_bank import (
    CausalTeacherBank,
    ComputeLedger,
    TeacherAssignment,
    TeacherKind,
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    compute_outer_pi_sp_mask,
)
from aio.m5_search.twohot_critic import M5SearchTrainWrapper, SymlogTwoHotValueHead
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState


def _obs_v2_to_device(step_or_seq: ObsV2Step, device: torch.device) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=step_or_seq.cv_feat.to(device=device),
        mv_feat=step_or_seq.mv_feat.to(device=device),
        dy_innov=step_or_seq.dy_innov.to(device=device),
        d2y_innov=step_or_seq.d2y_innov.to(device=device),
        du_innov=step_or_seq.du_innov.to(device=device),
        cv_mask=step_or_seq.cv_mask.to(device=device),
        mv_mask=step_or_seq.mv_mask.to(device=device),
        is_dv=step_or_seq.is_dv.to(device=device),
        is_flat=step_or_seq.is_flat.to(device=device),
        err_eff=step_or_seq.err_eff.to(device=device),
        viol_lo=step_or_seq.viol_lo.to(device=device),
        viol_hi=step_or_seq.viol_hi.to(device=device),
        log_stiff=step_or_seq.log_stiff.to(device=device),
        cv_weight=step_or_seq.cv_weight.to(device=device),
        mv_auth=step_or_seq.mv_auth.to(device=device),
    )


def _slice_obs_v2_time_stage1(seq: ObsV2Step, t0: int, t1: int) -> ObsV2Step:
    sl = slice(int(t0), int(t1))
    return ObsV2Step(
        cv_feat=seq.cv_feat[:, sl],
        mv_feat=seq.mv_feat[:, sl],
        dy_innov=seq.dy_innov[:, sl],
        d2y_innov=seq.d2y_innov[:, sl],
        du_innov=seq.du_innov[:, sl],
        cv_mask=seq.cv_mask[:, sl],
        mv_mask=seq.mv_mask[:, sl],
        is_dv=seq.is_dv[:, sl],
        is_flat=seq.is_flat[:, sl],
        err_eff=seq.err_eff[:, sl],
        viol_lo=seq.viol_lo[:, sl],
        viol_hi=seq.viol_hi[:, sl],
        log_stiff=seq.log_stiff[:, sl],
        cv_weight=seq.cv_weight[:, sl],
        mv_auth=seq.mv_auth[:, sl],
    )


def _slice_obs_v2_batch_stage1(seq: ObsV2Step, b_sl: slice) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=seq.cv_feat[b_sl],
        mv_feat=seq.mv_feat[b_sl],
        dy_innov=seq.dy_innov[b_sl],
        d2y_innov=seq.d2y_innov[b_sl],
        du_innov=seq.du_innov[b_sl],
        cv_mask=seq.cv_mask[b_sl],
        mv_mask=seq.mv_mask[b_sl],
        is_dv=seq.is_dv[b_sl],
        is_flat=seq.is_flat[b_sl],
        err_eff=seq.err_eff[b_sl],
        viol_lo=seq.viol_lo[b_sl],
        viol_hi=seq.viol_hi[b_sl],
        log_stiff=seq.log_stiff[b_sl],
        cv_weight=seq.cv_weight[b_sl],
        mv_auth=seq.mv_auth[b_sl],
    )


def _slice_obs_dict_stage1(obs: Mapping[str, Any], b_sl: slice, b: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == b:
            out[k] = v[b_sl]
        else:
            out[k] = v
    return out


def _resolve_stage1_chunk_units(ncv: int, explicit: Optional[int] = None) -> int:
    """Shape-adaptive unit chunk size preventing OOM on large `24x10`/`48x20` batches."""
    if explicit is not None:
        return max(1, int(explicit))
    if int(ncv) >= 36:
        return 4
    if int(ncv) >= 20:
        return 8
    return 16


def _compute_realized_discounted_returns(
    step_costs: torch.Tensor,
    alive_pre: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Compute exact realized episode discounted return-to-go `G_t = sum_{j=0}^{T-1-t} gamma^j c_{t+j}`."""
    b, t_len = step_costs.shape
    dev = step_costs.device
    c_clean = torch.where(
        alive_pre.to(device=dev, dtype=torch.bool),
        step_costs.to(device=dev, dtype=torch.float64).nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0).clamp(0.0, float(L_FAIL)),
        torch.full((b, t_len), float(L_FAIL), device=dev, dtype=torch.float64),
    )
    ret = torch.zeros((b, t_len), device=dev, dtype=torch.float64)
    g = float(gamma)
    running = torch.zeros((b,), device=dev, dtype=torch.float64)
    for t_i in range(t_len - 1, -1, -1):
        running = c_clean[:, t_i] + g * running
        ret[:, t_i] = running
    return ret.to(dtype=torch.float32)


@dataclass
class Stage1DaggerConfig:
    """Configuration for M.5 V5 Stage 1 (Phase 1a Bulk Imitation + Phase 1b Student-Rollout DAgger)."""

    out_dir: str = "runs/m5_v5_stage1"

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

    # Causal Teacher Bank & Zero-Effect-Loss Throughput Controls
    omniplan_dir: Optional[str] = None
    allow_partial_oracle: bool = False
    oracle_prob: float = 0.50
    fault_static_mpc_prob: float = 0.20
    oracle_replan_every: int = 2
    compile_omniplan_step: bool = False
    fast_fp32_clip: bool = False
    env_prefetch: bool = False
    env_workers: int = 2

    # Trustworthy Stage 1 Supervision, Memory-Safe Chunking & Optional Offline Demo Cache
    filter_teacher_vs_hold: bool = True
    teacher_exec_noise_std: float = 0.12
    teacher_exec_noise_prob: float = 0.50
    relabel_chunk_units: Optional[int] = None
    update_micro_batch: Optional[int] = None
    demo_cache_dir: Optional[str] = None
    demo_cache_mode: Literal["off", "save", "load"] = "off"

    # Phase 1a / Phase 1b Schedule & Multi-Domain Episode Settings
    stage1a_iters: int = 200
    stage1b_iters: int = 100
    interleave_1a_every: int = 0
    batch_size: int = 32
    max_batch_24: int = 24
    max_batch_48: int = 12
    max_batch_mech: int = 16
    max_batch_mech_heavy: int = 8
    max_batch_comp: int = 12
    max_batch_mother: int = 8
    episode_steps: int = 192
    max_prehistory: int = 96
    use_work_order: bool = True
    use_mother_graph: bool = True
    prioritize_long_cross: bool = True
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    dagger_sigma_scale: float = 0.10
    gamma: float = 0.985

    # Ring Replay Buffer & Optimization
    replay_capacity_trajs: int = 16
    updates_per_iter: int = 4
    replay_mix_1a_frac: float = 0.35
    seq_chunk_len: int = 64
    huber_beta: float = 0.05
    use_aux_sysid: bool = True
    w_aux: float = 0.05
    w_val: float = 0.25
    lr: float = 3e-4
    lr_min_ratio: float = 0.10
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_tau: float = 0.05
    optimizer: Literal["adamw", "muon"] = "adamw"
    muon_lr_mult: float = 3.5

    # Execution, Pure-DEV Eval, Checkpoints & Resume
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
    resume: Optional[str] = None
    stop_after: Optional[int] = None

    def __post_init__(self) -> None:
        if self.size not in M5_SIZES:
            raise ValueError(f"Unsupported size={self.size!r}; valid: {tuple(M5_SIZES.keys())}")
        if self.temporal_mode not in ("gru_ms", "gated_linear"):
            raise ValueError(f"Unsupported temporal_mode={self.temporal_mode!r}")
        if self.pair_mem_mode not in ("fixed_stats", "learned_gated"):
            raise ValueError(f"Unsupported pair_mem_mode={self.pair_mem_mode!r}")
        if int(self.stage1a_iters) < 0 or int(self.stage1b_iters) < 0:
            raise ValueError("stage1a_iters and stage1b_iters must be >= 0")
        if int(self.stage1a_iters) + int(self.stage1b_iters) < 1:
            raise ValueError("Total Stage 1 iterations (stage1a_iters + stage1b_iters) must be >= 1")
        if int(self.interleave_1a_every) < 0:
            raise ValueError(f"interleave_1a_every must be >= 0, got {self.interleave_1a_every!r}")
        if int(self.episode_steps) < 1:
            raise ValueError(f"episode_steps must be >= 1, got {self.episode_steps!r}")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if float(self.dagger_sigma_scale) < 0.0:
            raise ValueError(f"dagger_sigma_scale must be >= 0, got {self.dagger_sigma_scale!r}")
        if int(self.env_workers) < 1:
            raise ValueError(f"env_workers must be >= 1, got {self.env_workers!r}")
        if float(self.teacher_exec_noise_std) < 0.0 or not math.isfinite(float(self.teacher_exec_noise_std)):
            raise ValueError(f"teacher_exec_noise_std must be finite and >= 0, got {self.teacher_exec_noise_std!r}")
        if not (0.0 <= float(self.teacher_exec_noise_prob) <= 1.0):
            raise ValueError(f"teacher_exec_noise_prob must be in [0, 1], got {self.teacher_exec_noise_prob!r}")
        if self.relabel_chunk_units is not None and int(self.relabel_chunk_units) < 1:
            raise ValueError(f"relabel_chunk_units must be None or >= 1, got {self.relabel_chunk_units!r}")
        if self.update_micro_batch is not None and int(self.update_micro_batch) < 1:
            raise ValueError(f"update_micro_batch must be None or >= 1, got {self.update_micro_batch!r}")
        if self.demo_cache_mode not in ("off", "save", "load"):
            raise ValueError(
                f"demo_cache_mode must be 'off', 'save', or 'load', got {self.demo_cache_mode!r}"
            )
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError(f"Unsupported optimizer={self.optimizer!r}; valid: ('adamw', 'muon')")
        if not math.isfinite(float(self.muon_lr_mult)) or float(self.muon_lr_mult) <= 0.0:
            raise ValueError(f"muon_lr_mult must be finite and > 0, got {self.muon_lr_mult!r}")
        self.full_eval_milestones = tuple(sorted({int(m) for m in self.full_eval_milestones if int(m) > 0}))

    @property
    def total_iters(self) -> int:
        return int(self.stage1a_iters) + int(self.stage1b_iters)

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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_suites"] = list(self.eval_suites)
        d["full_eval_milestones"] = list(self.full_eval_milestones)
        return d


@dataclass
class Stage1Trajectory:
    """Compact CPU-stored sequence trajectory for Stage 1a/1b ring replay."""

    phase: Literal["1a", "1b"]
    iter_idx: int
    teacher_kind: TeacherKind
    domain: str
    family: str
    prior_mode: str
    obs_pre_seq: Optional[ObsV2Step]      # (B, T_pre, ...) on CPU or None
    obs_ctrl_seq: ObsV2Step               # (B, T, ...) on CPU
    prior: torch.Tensor                   # (B, C, M, 3) float32 on CPU
    dt: torch.Tensor                      # (B,) float32 on CPU
    target_actions: torch.Tensor          # (B, T, M) float32 on CPU
    loss_mask: torch.Tensor               # (B, T, M) bool on CPU
    alive_pre: torch.Tensor               # (B, T) bool on CPU
    returns_to_go: torch.Tensor           # (B, T) float32 on CPU
    sysid_static: Optional[dict[str, torch.Tensor]] = None
    is_frozen_seq: Optional[torch.Tensor] = None  # (B, T, C) float32 on CPU
    is_stuck_seq: Optional[torch.Tensor] = None   # (B, T, M) float32 on CPU
    prev_exec_seq: Optional[torch.Tensor] = None  # (B, T, M) float32 on CPU (exact executed prev_act)


class Stage1ReplayRing:
    """Dual-phase ring replay buffer mixing Phase 1a + Phase 1b trajectories cleanly."""

    def __init__(self, capacity_trajs: int = 16) -> None:
        cap = max(2, int(capacity_trajs))
        cap_1a = max(1, cap // 2)
        cap_1b = max(1, cap - cap_1a)
        self.buf_1a: deque[Stage1Trajectory] = deque(maxlen=cap_1a)
        self.buf_1b: deque[Stage1Trajectory] = deque(maxlen=cap_1b)

    def add(self, traj: Stage1Trajectory) -> None:
        if traj.phase == "1a":
            self.buf_1a.append(traj)
        else:
            self.buf_1b.append(traj)

    def __len__(self) -> int:
        return len(self.buf_1a) + len(self.buf_1b)

    def sample(
        self,
        *,
        current_phase: Literal["1a", "1b"],
        mix_1a_frac: float,
        rng: random.Random,
    ) -> Stage1Trajectory:
        if current_phase == "1a" or len(self.buf_1b) == 0:
            pool = self.buf_1a if len(self.buf_1a) > 0 else self.buf_1b
            return pool[rng.randrange(len(pool))]
        if len(self.buf_1a) > 0 and rng.random() < float(mix_1a_frac):
            return self.buf_1a[rng.randrange(len(self.buf_1a))]
        return self.buf_1b[rng.randrange(len(self.buf_1b))]


def build_stage1_optimizer(
    policy: torch.nn.Module,
    params: Sequence[torch.nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    kind: str = "adamw",
    muon_lr_mult: float = 3.5,
) -> torch.optim.Optimizer:
    """`adamw`: single-group AdamW (bit-exact default). `muon`: hidden 2D policy weights on Muon, rest on AdamW."""
    if kind != "muon":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.99))
    from aio.train import MuonAdamW

    params_list = list(params)
    param_ids = {id(p) for p in params_list}
    keep = ("mu_head", "log_std_head", "amp_brake", "act_init_head")
    hidden = [
        p
        for n, p in policy.named_parameters()
        if p.requires_grad
        and id(p) in param_ids
        and p.ndim == 2
        and min(p.shape) >= 16
        and not n.startswith(keep)
        and ".act_proj." not in n
    ]
    head = [
        p
        for n, p in policy.named_parameters()
        if p.requires_grad and id(p) in param_ids and n.startswith("mu_head")
    ]
    done = {id(p) for p in hidden + head}
    rest = [p for p in params_list if id(p) not in done]
    groups = [
        dict(
            params=hidden,
            kind="muon",
            lr=float(lr) * float(muon_lr_mult),
            lr_mult=float(muon_lr_mult),
            weight_decay=weight_decay,
            momentum=0.95,
        ),
        dict(params=[p for p in rest if p.ndim >= 2], kind="adamw", weight_decay=weight_decay),
        dict(params=head + [p for p in rest if p.ndim < 2], kind="adamw", weight_decay=0.0),
    ]
    return MuonAdamW([g for g in groups if g["params"]], lr=lr)


class M5Stage1DaggerTrainer:
    """Modular Stage 1 Trainer implementing Phase 1a bulk imitation + Phase 1b DAgger."""

    def __init__(
        self,
        cfg: Stage1DaggerConfig,
        *,
        teacher_bank: Optional[CausalTeacherBank] = None,
        ticket_sampler: Optional[Callable[[int, SearchDistillConfig], SearchTicket]] = None,
        batch_builder: Optional[
            Callable[..., tuple[ProcessBatch, SimState, dict[str, Any]]]
        ] = None,
    ) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.use_bf16 = (self.device.type == "cuda") if cfg.bf16 is None else bool(cfg.bf16 and self.device.type == "cuda")
        self.m5_cfg = cfg.to_m5_config()
        self.ticket_cfg = cfg.to_ticket_config()
        self.ticket_sampler = sample_search_ticket if ticket_sampler is None else ticket_sampler
        self.batch_builder = build_batch_for_search_ticket if batch_builder is None else batch_builder

        self.out_dir = Path(cfg.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last_ckpt_path = self.out_dir / "last.pt"
        self.actor_ckpt_path = self.out_dir / "actor.pt"
        self.best_actor_ckpt_path = self.out_dir / "best_actor.pt"
        self.best_full720_ckpt_path = self.out_dir / "best_full720.pt"
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.eval_history_path = self.out_dir / "eval_history.jsonl"

        torch.manual_seed(int(cfg.seed))
        self.wrapper = M5SearchTrainWrapper(
            self.m5_cfg,
            safe_init_gain=float(cfg.safe_init_gain),
        ).to(self.device)
        self.policy: M5Policy = self.wrapper.policy
        self.ema_policy: M5Policy = self.wrapper.ema_policy
        self.value_head: SymlogTwoHotValueHead = self.wrapper.value_head
        self.aux_heads: Optional[M5AuxSysIDHeads] = (
            M5AuxSysIDHeads(self.m5_cfg).to(self.device) if bool(cfg.use_aux_sysid) else None
        )

        self.teacher_bank: CausalTeacherBank = (
            teacher_bank
            if teacher_bank is not None
            else CausalTeacherBank(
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
        )

        self.optimizer = build_stage1_optimizer(
            self.policy,
            self._trainable_params(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            kind=str(cfg.optimizer),
            muon_lr_mult=float(cfg.muon_lr_mult),
        )
        self.replay = Stage1ReplayRing(capacity_trajs=int(cfg.replay_capacity_trajs))
        self.ledger = ComputeLedger()
        self._rng = random.Random(int(cfg.seed) ^ 0x51A6E101)

        self.start_step: int = 0
        self.best_dev_score: float = -1e18
        self.best_step: int = -1
        self.best_full720_score: float = -1e18
        self.best_full720_step: int = -1
        self._full_eval_milestone_set: frozenset[int] = frozenset(int(m) for m in cfg.full_eval_milestones)
        self._full_eval_completed_steps: set[int] = set()

    def _trainable_params(self) -> list[torch.nn.Parameter]:
        seen: set[int] = set()
        params: list[torch.nn.Parameter] = []
        mods: list[Any] = [self.policy, self.value_head]
        if self.aux_heads is not None:
            mods.append(self.aux_heads)
        for mod in mods:
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def _export_actor(self, path: Path, *, step_idx: int, extra_meta: Optional[Mapping[str, Any]] = None) -> Path:
        meta: dict[str, Any] = {
            "stage": "m5_v5_stage1_dagger",
            "step": int(step_idx),
            "model_name": m5_model_name(self.m5_cfg),
            "params": int(m5_model_size(self.m5_cfg)),
            "gpu_hours_train": float(self.ledger.gpu_hours_train),
            "gpu_hours_teacher": float(self.ledger.gpu_hours_teacher),
        }
        if extra_meta is not None:
            meta.update(dict(extra_meta))
        return export_deploy_actor_checkpoint(self.ema_policy, path, meta=meta)

    def _write_config_json(self) -> None:
        write_text_atomic(
            self.out_dir / "config.json",
            json.dumps(
                {
                    "trainer": "m5_v5_stage1_dagger",
                    "model_name": m5_model_name(self.m5_cfg),
                    "params": int(m5_model_size(self.m5_cfg)),
                    "m5_cfg": self.m5_cfg.to_dict(),
                    "train_cfg": self.cfg.to_dict(),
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

    def load_checkpoint(self, path: Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.wrapper.load_state_dict(ck["wrapper_state_dict"], strict=True)
        if self.aux_heads is not None and ck.get("aux_heads_state_dict") is not None:
            self.aux_heads.load_state_dict(ck["aux_heads_state_dict"], strict=True)
        if ck.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(ck["optimizer_state_dict"])
        if isinstance(ck.get("compute_ledger"), Mapping):
            self.ledger.load_state_dict(ck["compute_ledger"])
        self.start_step = int(ck.get("step", 0))
        self.best_dev_score = float(ck.get("best_dev_score", -1e18))
        self.best_step = int(ck.get("best_step", -1))
        self.best_full720_score = float(ck.get("best_full720_score", -1e18))
        self.best_full720_step = int(ck.get("best_full720_step", -1))
        self._full_eval_completed_steps = set(int(s) for s in ck.get("full_eval_completed_steps", ()))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])

    def save_checkpoint(self, completed_step: int) -> None:
        self._export_actor(self.actor_ckpt_path, step_idx=completed_step)
        if not self.best_actor_ckpt_path.is_file():
            self._export_actor(self.best_actor_ckpt_path, step_idx=completed_step)
        payload: dict[str, Any] = {
            "step": int(completed_step),
            "m5_cfg": self.m5_cfg.to_dict(),
            "train_cfg": self.cfg.to_dict(),
            "wrapper_state_dict": self.wrapper.state_dict(),
            "aux_heads_state_dict": (self.aux_heads.state_dict() if self.aux_heads is not None else None),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "compute_ledger": self.ledger.to_dict(),
            "best_dev_score": float(self.best_dev_score),
            "best_step": int(self.best_step),
            "best_full720_score": float(self.best_full720_score),
            "best_full720_step": int(self.best_full720_step),
            "full_eval_completed_steps": sorted(int(s) for s in self._full_eval_completed_steps),
            "torch_rng_state": torch.get_rng_state(),
        }
        save_torch_atomic(self.last_ckpt_path, payload)

    # ------------------------------------------------------------------
    # Collection: Phase 1a (Teacher Rollout) & Phase 1b (Student-Rollout DAgger)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def collect_trajectory(
        self,
        iter_idx: int,
        *,
        phase: Literal["1a", "1b"],
        step_timers: Optional[dict[str, float]] = None,
        prefetcher: Optional[SearchBatchPrefetcher] = None,
    ) -> tuple[Stage1Trajectory, dict[str, Any]]:
        cfg = self.cfg
        dev = self.device
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")
        use_fp64_clip = not bool(cfg.fast_fp32_clip)
        t_ctrl = int(cfg.episode_steps)

        was_train = self.policy.training
        self.policy.eval()

        # Single BatchedSectionTimer across the full episode -> ZERO per-tick torch.cuda.synchronize()
        # stalls inside prehistory/control loops (flushes with <= 1 CUDA sync at episode exit!).
        with self.ledger.batched_timer(device=dev, step_accum=step_timers) as roll_timer:
            # 1. Sample ticket & build (or fetch prefetched) fresh Hflash episode
            with roll_timer.section("t_env_build_s"):
                tkt = self.ticket_sampler(iter_idx, self.ticket_cfg)
                if prefetcher is not None and self.batch_builder is build_batch_for_search_ticket:
                    batch, state, wo_meta = prefetcher.get(tkt, device=dev)
                else:
                    batch, state, wo_meta = self.batch_builder(tkt, steps=t_ctrl, device=dev)

            sim_dev = batch.device
            b, ncv, nmv = int(batch.n), int(batch.ncv), int(batch.nmv)
            unpaired_obs = tkt.prior_mode == "none"
            pre_steps = int(tkt.prehistory_steps)

            # 2. Strict A Priori Teacher Routing BEFORE running episode!
            assignment: TeacherAssignment = self.teacher_bank.assign_for_ticket(tkt, batch=batch, wo_meta=wo_meta)
            tkind: TeacherKind = assignment.teacher_kind

            obs_init = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired_obs)
            prior_b = _build_training_prior(obs_init, prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
            dt_b = obs_init["dt"].to(device=dev, dtype=torch.float32).reshape(b)

            obs_st: ObsV2State = init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
            prev_exec = torch.zeros((b, nmv), device=dev, dtype=torch.float32)

            # Initialize assigned teacher & (for Phase 1b) student state
            omni_state = None
            oracle_adapter = None
            static_mpc_adapter = None
            if tkind == "oracle_m2":
                with roll_timer.section("t_teacher_hflash_s"):
                    oracle_adapter = self.teacher_bank.make_oracle_adapter(batch)
            elif tkind == "static_mpc":
                with roll_timer.section("t_teacher_hflash_s"):
                    static_mpc_adapter = self.teacher_bank.make_static_mpc_adapter(batch)

            m5_st: Optional[M5State] = self.policy.init_state(b, ncv, nmv, device=dev) if phase == "1b" else None

            obs_pre_v2_list: list[ObsV2Step] = []
            all_obs_for_omni: list[Mapping[str, Any]] = []
            all_prev_exec_for_omni: list[torch.Tensor] = []

            # 3. Prehistory rollout (`0 .. T_pre - 1`) advancing strictly via real executed `exec_act`
            if pre_steps > 0:
                pre_gen = torch.Generator(device="cpu").manual_seed((int(tkt.env_seed) ^ 0x50524548) & 0x7FFFFFFF)
                pi_int = torch.zeros((b, nmv), device=dev, dtype=torch.float32)
                for k_pre in range(pre_steps):
                    obs_p = hflash_observe(batch, state, k_pre, units="normalized", unpaired=unpaired_obs)
                    obs_v2_p, obs_st = build_obs_v2_from_public_obs(
                        obs_p, mv_req=prev_exec, state=obs_st, units="normalized", device=dev
                    )
                    obs_pre_v2_list.append(obs_v2_p)

                    if phase == "1b":
                        assert m5_st is not None
                        with roll_timer.section("t_student_rollout_s"):
                            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                _mu_p, _ls_p, m5_st = self.policy.step_act(obs_v2_p, prior_b, dt_b, m5_st)
                        if tkind == "omniplan":
                            all_obs_for_omni.append(obs_p)
                            all_prev_exec_for_omni.append(prev_exec.detach().clone())
                    elif tkind == "omniplan":
                        with roll_timer.section("t_teacher_omniplan_s"):
                            _a_op, _auth_op, omni_state = self.teacher_bank.omniplan.step(
                                obs_p,
                                prev_act=prev_exec,
                                state=omni_state,
                                prior=prior_b,
                                prior_mode=tkt.prior_mode,
                                units="normalized",
                                use_fp64_clip=use_fp64_clip,
                            )
                        self.ledger.add_teacher_ticks("omniplan", b)

                    if tkind == "static_mpc" and static_mpc_adapter is not None:
                        with roll_timer.section("t_teacher_hflash_s"):
                            _ = static_mpc_adapter.step(obs_p, device=dev, use_fp64_clip=use_fp64_clip)
                        self.ledger.add_teacher_ticks("static_mpc", b)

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
                    _auth_p, clip_p = compute_public_write_auth_and_clip(
                        obs_p, a_inc, device=dev, unbatched=False, use_fp64=use_fp64_clip
                    )
                    alive_pre_p = ~(state.fail | state.tripped).to(device=dev, dtype=torch.bool)
                    exec_p = clip_p * alive_pre_p[:, None].float()
                    state, _out_p = hflash_step(
                        batch,
                        state,
                        exec_p.to(device=sim_dev, dtype=batch.dtype),
                        k_pre,
                        guard_mode=cfg.guard_mode,
                        calm=bool(tkt.quiet),
                        unpermute=True,
                    )
                    prev_exec = exec_p

            # 4. Extract static SysID targets right at handover (`k_handover = pre_steps`)
            state_after_pre: Optional[SimState] = (
                state.clone() if (phase == "1a" and bool(cfg.filter_teacher_vs_hold)) else None
            )
            sysid_static = (
                extract_static_sysid_targets(batch, state, k_handover=pre_steps, device=torch.device("cpu"))
                if self.aux_heads is not None
                else None
            )
            art3_mask_bm = compute_art3_identifiable_mask(
                prior_b, teacher_kind=tkind, prior_mode=tkt.prior_mode, device=dev
            )  # (B, M) bool
            outer_pi_mask_bm = compute_outer_pi_sp_mask(batch, device=dev)  # (B, M) bool

            # 5. Control Rollout (`t = 0 .. T - 1`, `k_sim = pre_steps + t`)
            obs_ctrl_v2_list: list[ObsV2Step] = []
            teacher_act_list: list[torch.Tensor] = []
            prev_exec_list: list[torch.Tensor] = []
            student_mu_list: list[torch.Tensor] = []
            auth_mask_list: list[torch.Tensor] = []
            alive_pre_list: list[torch.Tensor] = []
            obs_clean_list: list[torch.Tensor] = []
            step_cost_list: list[torch.Tensor] = []
            is_frozen_list: list[torch.Tensor] = []
            is_stuck_list: list[torch.Tensor] = []
            tea_trip_u = torch.zeros((b,), device=dev, dtype=torch.bool)

            # Anti-shortcut noisy execution in Stage 1a (clean target_actions preserved!)
            # Skip noise on quiet/calm equilibrium plants so teacher stays calm instead of jiggling valves.
            tea_noise_mask_seq: Optional[torch.Tensor] = None
            tea_noise_val_seq: Optional[torch.Tensor] = None
            if (
                phase == "1a"
                and not bool(tkt.quiet)
                and float(cfg.teacher_exec_noise_std) > 0.0
                and float(cfg.teacher_exec_noise_prob) > 0.0
            ):
                tn_gen = torch.Generator(device="cpu").manual_seed(
                    ((int(cfg.seed) * 1000003) ^ (int(iter_idx) * 7919) ^ 0x7EA0015E) & 0x7FFFFFFF
                )
                tea_noise_mask_seq = (
                    torch.rand((t_ctrl, b, nmv), generator=tn_gen, device="cpu")
                    < float(cfg.teacher_exec_noise_prob)
                ).to(device=dev)
                tea_noise_val_seq = (
                    torch.randn((t_ctrl, b, nmv), generator=tn_gen, device="cpu")
                    * float(cfg.teacher_exec_noise_std)
                ).to(device=dev)

            dagger_sig = float(cfg.dagger_sigma_scale)
            eps_seq: Optional[torch.Tensor] = None
            if phase == "1b" and dagger_sig > 0.0:
                exp_gen = torch.Generator(device="cpu").manual_seed(
                    ((int(cfg.seed) * 1000003) ^ (int(iter_idx) * 9176) ^ 0xDA66E201) & 0x7FFFFFFF
                )
                # Pre-generate on CPU in identical per-tick order and transfer once (zero per-tick H2D!).
                eps_seq = torch.stack(
                    [torch.randn((b, nmv), generator=exp_gen, device="cpu") for _ in range(t_ctrl)],
                    dim=0,
                ).to(device=dev)

            for t_i in range(t_ctrl):
                k_sim = pre_steps + t_i
                obs_t = hflash_observe(batch, state, k_sim, units="normalized", unpaired=unpaired_obs)
                obs_v2_t, obs_st = build_obs_v2_from_public_obs(
                    obs_t, mv_req=prev_exec, state=obs_st, units="normalized", device=dev
                )
                obs_ctrl_v2_list.append(obs_v2_t)
                prev_exec_list.append(prev_exec.detach().clone())
                alive_pre_t = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
                alive_pre_list.append(alive_pre_t)

                obs_clean_t = compute_obs_clean_mask(
                    batch, state, obs_t, k_sim, teacher_kind=tkind, device=dev
                )
                obs_clean_list.append(obs_clean_t)

                if self.aux_heads is not None:
                    # Keep fault masks on `dev` during the tick loop and transfer ONCE after the episode!
                    fr_t, st_t, _ff_t = _active_fault_masks_at_k(batch, k_sim, device=dev)
                    is_frozen_list.append(fr_t)
                    is_stuck_list.append(st_t)

                if phase == "1a":
                    # Phase 1a: Teacher drives the rollout strictly via real executed `exec_act`!
                    if tkind == "omniplan":
                        with roll_timer.section("t_teacher_omniplan_s"):
                            a_tea_t, auth_t, omni_state = self.teacher_bank.omniplan.step(
                                obs_t,
                                prev_act=prev_exec,
                                state=omni_state,
                                prior=prior_b,
                                prior_mode=tkt.prior_mode,
                                units="normalized",
                                use_fp64_clip=use_fp64_clip,
                            )
                        self.ledger.add_teacher_ticks("omniplan", b)
                        # Hold untrusted `ROLE_OUTER_PI_SP` ports when OmniPlan drives (never teach 0!)
                        a_tea_t = a_tea_t.masked_fill(outer_pi_mask_bm, 0.0)
                    elif tkind == "oracle_m2":
                        assert oracle_adapter is not None
                        with roll_timer.section("t_teacher_hflash_s"):
                            a_tea_t, auth_t = oracle_adapter.step(
                                batch, state, obs_t, k_sim, device=dev, use_fp64_clip=use_fp64_clip
                            )
                        self.ledger.add_teacher_ticks("oracle_m2", b)
                    else:
                        assert static_mpc_adapter is not None
                        with roll_timer.section("t_teacher_hflash_s"):
                            a_tea_t, auth_t = static_mpc_adapter.step(
                                obs_t, device=dev, use_fp64_clip=use_fp64_clip
                            )
                        self.ledger.add_teacher_ticks("static_mpc", b)

                    # Keep clean `a_tea_t` as supervision target; optionally perturb executed action!
                    teacher_act_list.append(a_tea_t.detach())
                    auth_mask_list.append(auth_t.detach())
                    if tea_noise_mask_seq is not None and tea_noise_val_seq is not None:
                        a_noisy_raw = torch.where(
                            tea_noise_mask_seq[t_i],
                            (a_tea_t + tea_noise_val_seq[t_i]).clamp(-1.0, 1.0),
                            a_tea_t,
                        )
                        if tkind == "omniplan":
                            a_noisy_raw = a_noisy_raw.masked_fill(outer_pi_mask_bm, 0.0)
                        _auth_n, a_exec_n = compute_public_write_auth_and_clip(
                            obs_t, a_noisy_raw, device=dev, unbatched=False, use_fp64=use_fp64_clip
                        )
                        if tkind == "omniplan":
                            a_exec_n = a_exec_n.masked_fill(outer_pi_mask_bm, 0.0)
                        exec_act_t = a_exec_n * alive_pre_t[:, None].float()
                    else:
                        exec_act_t = a_tea_t * alive_pre_t[:, None].float()
                else:
                    # Phase 1b (DAgger): Student drives the rollout strictly via student's real executed `exec_act`!
                    assert m5_st is not None
                    with roll_timer.section("t_student_rollout_s"):
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            mu_t, ls_t, m5_st = self.policy.step_act(obs_v2_t, prior_b, dt_b, m5_st)
                        mu_f = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                        auth_t, mu_clip_t = compute_public_write_auth_and_clip(
                            obs_t, mu_f, device=dev, unbatched=False, use_fp64=use_fp64_clip
                        )
                        if dagger_sig > 0.0 and eps_seq is not None:
                            std_f = torch.exp(ls_t.float().clamp(-6.0, 1.0))
                            a_stu_raw = (mu_f + dagger_sig * std_f * eps_seq[t_i]).clamp(-1.0, 1.0)
                            _auth_e, a_stu_clip = compute_public_write_auth_and_clip(
                                obs_t, a_stu_raw, device=dev, unbatched=False, use_fp64=use_fp64_clip
                            )
                        else:
                            a_stu_clip = mu_clip_t
                        exec_act_t = a_stu_clip * alive_pre_t[:, None].float()

                    student_mu_list.append(mu_clip_t.detach())
                    auth_mask_list.append(auth_t.detach())
                    self.ledger.add_student_env_ticks(b)

                    # Query teacher on student's LIVE visited state!
                    if tkind == "omniplan":
                        # Record for one-shot parallel `warmup_prefix_state` + `forward_seq` relabeling below!
                        all_obs_for_omni.append(obs_t)
                        all_prev_exec_for_omni.append(prev_exec.detach().clone())
                    elif tkind == "oracle_m2":
                        assert oracle_adapter is not None
                        with roll_timer.section("t_teacher_hflash_s"):
                            a_tea_t, _auth_tea = oracle_adapter.step(
                                batch, state, obs_t, k_sim, device=dev, use_fp64_clip=use_fp64_clip
                            )
                        self.ledger.add_teacher_ticks("oracle_m2", b)
                        teacher_act_list.append(a_tea_t.detach())
                    else:
                        assert static_mpc_adapter is not None
                        with roll_timer.section("t_teacher_hflash_s"):
                            a_tea_t, _auth_tea = static_mpc_adapter.step(
                                obs_t, device=dev, use_fp64_clip=use_fp64_clip
                            )
                        self.ledger.add_teacher_ticks("static_mpc", b)
                        teacher_act_list.append(a_tea_t.detach())

                # Step real Hflash physics
                state, out_t = hflash_step(
                    batch,
                    state,
                    exec_act_t.to(device=sim_dev, dtype=batch.dtype),
                    k_sim,
                    guard_mode=cfg.guard_mode,
                    calm=bool(tkt.quiet),
                    unpermute=True,
                )
                raw_loss = out_t.loss.to(device=dev, dtype=torch.float32)
                ev_t = (out_t.fail | out_t.trip | (~torch.isfinite(out_t.loss))).to(device=dev, dtype=torch.bool)
                tea_trip_u = tea_trip_u | ev_t
                cost_t = torch.where(
                    ev_t,
                    torch.full_like(raw_loss, float(L_FAIL)),
                    raw_loss.nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0).clamp(0.0, float(L_FAIL)),
                )
                step_cost_list.append(cost_t)
                prev_exec = exec_act_t

            # 6. Phase 1b Memory-Safe Chunked Parallel OmniPlan Sequence Relabeling!
            if phase == "1b" and tkind == "omniplan":
                t_tot_omni = len(all_obs_for_omni)
                # Always pass warmup_len=0: `warmup_prefix_state` skips Transformer blocks & `pair_mid`,
                # corrupting relabeled targets when > 0; VRAM is already bounded by `relabel_chunk_units`.
                s_warm = 0
                chunk_b = _resolve_stage1_chunk_units(ncv, cfg.relabel_chunk_units)
                with roll_timer.section("t_teacher_omniplan_s"):
                    if chunk_b >= b:
                        a_tea_all, _auth_all = self.teacher_bank.omniplan.relabel_sequence(
                            all_obs_for_omni,
                            all_prev_exec_for_omni,
                            prior=prior_b,
                            prior_mode=tkt.prior_mode,
                            units="normalized",
                            warmup_len=s_warm,
                            use_fp64_clip=use_fp64_clip,
                        )
                    else:
                        chunks_out: list[torch.Tensor] = []
                        for b0 in range(0, b, chunk_b):
                            b1 = min(b, b0 + chunk_b)
                            sl_b = slice(b0, b1)
                            a_ch, _ = self.teacher_bank.omniplan.relabel_sequence(
                                [_slice_obs_dict_stage1(o, sl_b, b) for o in all_obs_for_omni],
                                [pe[sl_b] for pe in all_prev_exec_for_omni],
                                prior=prior_b[sl_b],
                                prior_mode=tkt.prior_mode,
                                units="normalized",
                                warmup_len=s_warm,
                                use_fp64_clip=use_fp64_clip,
                            )
                            chunks_out.append(a_ch)
                        a_tea_all = torch.cat(chunks_out, dim=0)
                self.ledger.add_teacher_ticks("omniplan", b * t_tot_omni)
                target_actions = a_tea_all[:, -t_ctrl:, :].contiguous()
            else:
                target_actions = torch.stack(teacher_act_list, dim=1).contiguous()

            # 7. Stage 1a Teacher-vs-Hold Unit Quality Filter (Comment #22)
            tea_beats_hold_u: Optional[torch.Tensor] = None
            if phase == "1a" and bool(cfg.filter_teacher_vs_hold) and state_after_pre is not None:
                with roll_timer.section("t_teacher_hflash_s"):
                    hold_st = state_after_pre.clone()
                    a_zero_sim = torch.zeros((b, nmv), device=sim_dev, dtype=batch.dtype)
                    hold_trip_u = (hold_st.fail | hold_st.tripped).to(device=dev, dtype=torch.bool)
                    hold_loss_sum = torch.zeros((b,), device=dev, dtype=torch.float32)
                    for t_h in range(t_ctrl):
                        k_h = pre_steps + t_h
                        hold_st, out_h = hflash_step(
                            batch,
                            hold_st,
                            a_zero_sim,
                            k_h,
                            guard_mode=cfg.guard_mode,
                            calm=bool(tkt.quiet),
                            unpermute=True,
                        )
                        raw_lh = out_h.loss.to(device=dev, dtype=torch.float32)
                        ev_h = (out_h.fail | out_h.trip | (~torch.isfinite(out_h.loss))).to(
                            device=dev, dtype=torch.bool
                        )
                        hold_trip_u = hold_trip_u | ev_h
                        cost_h = torch.where(
                            ev_h,
                            torch.full_like(raw_lh, float(L_FAIL)),
                            raw_lh.nan_to_num(nan=float(L_FAIL), posinf=float(L_FAIL), neginf=0.0).clamp(
                                0.0, float(L_FAIL)
                            ),
                        )
                        hold_loss_sum = hold_loss_sum + cost_h
                    hold_loss_u = hold_loss_sum / float(max(1, t_ctrl))
                    tea_loss_u = torch.stack(step_cost_list, dim=1).mean(dim=1)
                    if bool(tkt.quiet):
                        tea_beats_hold_u = (~tea_trip_u & hold_trip_u) | (
                            (~tea_trip_u) & (tea_loss_u <= hold_loss_u * 1.15 + 0.5)
                        )
                    else:
                        tea_beats_hold_u = (~tea_trip_u & hold_trip_u) | ((~tea_trip_u) & (tea_loss_u < hold_loss_u))

        auth_mask_seq = torch.stack(auth_mask_list, dim=1)       # (B, T, M) bool
        alive_pre_seq = torch.stack(alive_pre_list, dim=1)       # (B, T) bool
        obs_clean_seq = torch.stack(obs_clean_list, dim=1)       # (B, T) bool
        step_costs_seq = torch.stack(step_cost_list, dim=1)      # (B, T) float32
        prev_exec_seq = torch.stack(prev_exec_list, dim=1)       # (B, T, M) float32
        returns_seq = _compute_realized_discounted_returns(step_costs_seq, alive_pre_seq, gamma=float(cfg.gamma))

        # Exact Art. 3 + Observability + Authority + Untrusted Outer-PI + Quality Loss Mask
        loss_mask_seq = (
            auth_mask_seq
            & alive_pre_seq[:, :, None]
            & art3_mask_bm[:, None, :]
            & obs_clean_seq[:, :, None]
        )
        if tkind == "omniplan":
            loss_mask_seq = loss_mask_seq & (~outer_pi_mask_bm[:, None, :])
        if tea_beats_hold_u is not None:
            loss_mask_seq = loss_mask_seq & tea_beats_hold_u[:, None, None]
            teacher_beats_hold_frac = float(tea_beats_hold_u.float().mean().item())
        else:
            teacher_beats_hold_frac = 1.0

        # Compute DAgger disagreement metrics when phase == "1b"
        disagreement_rms = 0.0
        disagreement_max = 0.0
        if phase == "1b" and student_mu_list:
            stu_mu_seq = torch.stack(student_mu_list, dim=1)
            diff_abs = (stu_mu_seq.float() - target_actions.float()).abs()
            lm_f = loss_mask_seq.float()
            cnt_lm = float(lm_f.sum().item())
            if cnt_lm > 0.0:
                disagreement_rms = float(
                    torch.sqrt((diff_abs.pow(2) * lm_f).sum() / max(1.0, cnt_lm)).item()
                )
                disagreement_max = float(
                    torch.where(loss_mask_seq, diff_abs, torch.zeros_like(diff_abs)).amax().item()
                )

        if was_train:
            self.policy.train()

        obs_pre_cpu = (
            _obs_v2_to_device(stack_obs_v2_steps(obs_pre_v2_list), torch.device("cpu"))
            if obs_pre_v2_list
            else None
        )
        obs_ctrl_cpu = _obs_v2_to_device(stack_obs_v2_steps(obs_ctrl_v2_list), torch.device("cpu"))
        traj = Stage1Trajectory(
            phase=phase,
            iter_idx=int(iter_idx),
            teacher_kind=tkind,
            domain=str(tkt.domain),
            family=str(tkt.family),
            prior_mode=str(tkt.prior_mode),
            obs_pre_seq=obs_pre_cpu,
            obs_ctrl_seq=obs_ctrl_cpu,
            prior=prior_b.detach().to("cpu"),
            dt=dt_b.detach().to("cpu"),
            target_actions=target_actions.detach().to("cpu"),
            loss_mask=loss_mask_seq.detach().to("cpu"),
            alive_pre=alive_pre_seq.detach().to("cpu"),
            returns_to_go=returns_seq.detach().to("cpu"),
            sysid_static=sysid_static,
            is_frozen_seq=(torch.stack(is_frozen_list, dim=1).detach().to("cpu") if is_frozen_list else None),
            is_stuck_seq=(torch.stack(is_stuck_list, dim=1).detach().to("cpu") if is_stuck_list else None),
            prev_exec_seq=prev_exec_seq.detach().to("cpu"),
        )

        trip_frac = float((~alive_pre_seq[:, -1]).float().mean().item())
        collect_info: dict[str, Any] = {
            "phase": phase,
            "teacher_kind": tkind,
            "teacher_reason": assignment.reason,
            "domain": str(tkt.domain),
            "family": str(tkt.family),
            "prior_mode": str(tkt.prior_mode),
            "batch_size": b,
            "prehistory_steps": pre_steps,
            "rollout_mean_loss": float(step_costs_seq.mean().item()),
            "rollout_trip_frac": trip_frac,
            "loss_mask_frac": float(loss_mask_seq.float().mean().item()),
            "obs_clean_frac": float(obs_clean_seq.float().mean().item()),
            "teacher_beats_hold_frac": float(teacher_beats_hold_frac),
            "disagreement_rms": float(disagreement_rms),
            "disagreement_max": float(disagreement_max),
        }
        return traj, collect_info

    # ------------------------------------------------------------------
    # Student Sequence Imitation + Aux SysID + TwoHot Value Warmup Update
    # ------------------------------------------------------------------
    def update_on_trajectory(
        self,
        traj: Stage1Trajectory,
        *,
        lr_now: float,
        step_timers: Optional[dict[str, float]] = None,
        step_optimizer: bool = True,
    ) -> dict[str, float]:
        cfg = self.cfg
        dev = self.device
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(self.use_bf16 and dev.type == "cuda")

        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr_now) * float(pg.get("lr_mult", 1.0))

        # Safe skip when all units were filtered out (e.g. Teacher-vs-Hold or all-masked)
        if not bool(traj.loss_mask.any().item()):
            return {
                "loss_total": 0.0,
                "loss_pi": 0.0,
                "loss_val": 0.0,
                "loss_aux": 0.0,
                "grad_norm": 0.0,
                "loss_zero": 0.0,
                "loss_copy": 0.0,
                "pi_over_zero": 1.0,
                "pi_over_copy": 1.0,
                "sign_agree_big": 0.0,
                "amp_ratio": 0.0,
            }

        self.policy.train()
        self.value_head.train()
        if self.aux_heads is not None:
            self.aux_heads.train()

        b, t_len, c, _ = traj.obs_ctrl_seq.cv_feat.shape
        m = int(traj.obs_ctrl_seq.mv_feat.shape[2])

        want_aux = (
            self.aux_heads is not None
            and float(cfg.w_aux) > 0.0
            and traj.sysid_static is not None
            and traj.is_frozen_seq is not None
            and traj.is_stuck_seq is not None
        )
        want_val = float(cfg.w_val) > 0.0
        chunk_len = max(1, min(int(cfg.seq_chunk_len), t_len))
        mb_units = min(b, _resolve_stage1_chunk_units(c, cfg.update_micro_batch))

        prev_exec_cpu = (
            traj.prev_exec_seq
            if traj.prev_exec_seq is not None
            else torch.cat((torch.zeros_like(traj.target_actions[:, :1]), traj.target_actions[:, :-1]), dim=1)
        )

        acc_total = 0.0
        acc_pi = 0.0
        acc_val = 0.0
        acc_aux = 0.0
        acc_zero = 0.0
        acc_copy = 0.0
        big_agree_sum = 0.0
        big_cnt_sum = 0.0
        mu_abs_sum = 0.0
        tgt_abs_sum = 0.0
        grad_norm_f = 0.0

        with self.ledger.time_section("t_student_update_s", device=dev, step_accum=step_timers):
            self.optimizer.zero_grad(set_to_none=True)

            # Global full-batch denominators for exact `(update_micro_batch, seq_chunk_len)` gradient parity!
            total_pi_denom = traj.loss_mask.float().sum().clamp_min(1.0).to(device=dev)
            total_val_denom = traj.alive_pre.float().sum().clamp_min(1.0).to(device=dev)
            aux_denoms: Optional[dict[str, torch.Tensor]] = None
            if want_aux and traj.sysid_static is not None:
                valid_u_sum_cpu = traj.alive_pre.float().sum(dim=1)  # (B,)
                aux_denoms = {
                    "edge": (traj.sysid_static["edge_mask_lin"] * valid_u_sum_cpu[:, None, None])
                    .sum()
                    .clamp_min(1.0)
                    .to(device=dev),
                    "coupled": (traj.sysid_static["coupled_mask"] * valid_u_sum_cpu[:, None, None])
                    .sum()
                    .clamp_min(1.0)
                    .to(device=dev),
                    "sign_k": (
                        traj.sysid_static["coupled_mask"]
                        * (traj.sysid_static["sign_k"].abs() > 0.5).float()
                        * valid_u_sum_cpu[:, None, None]
                    )
                    .sum()
                    .clamp_min(1.0)
                    .to(device=dev),
                    "cv": (traj.obs_ctrl_seq.cv_mask * traj.alive_pre.float()[:, :, None])
                    .sum()
                    .clamp_min(1.0)
                    .to(device=dev),
                    "mv": (traj.obs_ctrl_seq.mv_mask * traj.alive_pre.float()[:, :, None])
                    .sum()
                    .clamp_min(1.0)
                    .to(device=dev),
                }

            any_grad = False
            for b0 in range(0, b, mb_units):
                b1 = min(b, b0 + mb_units)
                b_sl = slice(b0, b1)
                b_mb = b1 - b0

                prior_mb = traj.prior[b_sl].to(device=dev)
                dt_mb = traj.dt[b_sl].to(device=dev)
                obs_ctrl_mb = _obs_v2_to_device(_slice_obs_v2_batch_stage1(traj.obs_ctrl_seq, b_sl), dev)
                tgt_mb = traj.target_actions[b_sl].to(device=dev)
                prev_exec_mb = prev_exec_cpu[b_sl].to(device=dev)
                lm_mb = traj.loss_mask[b_sl].to(device=dev)
                al_mb = traj.alive_pre[b_sl].to(device=dev)
                ret_mb = traj.returns_to_go[b_sl].to(device=dev)
                sys_mb = (
                    {k: v[b_sl].to(device=dev) for k, v in traj.sysid_static.items()}
                    if (want_aux and traj.sysid_static is not None)
                    else None
                )
                frozen_mb = (
                    traj.is_frozen_seq[b_sl].to(device=dev)
                    if (want_aux and traj.is_frozen_seq is not None)
                    else None
                )
                stuck_mb = (
                    traj.is_stuck_seq[b_sl].to(device=dev)
                    if (want_aux and traj.is_stuck_seq is not None)
                    else None
                )

                # Detached warmup over prehistory `obs_pre_seq` (freeze RunningStandardize stats during detached warmup)
                with torch.no_grad():
                    m5_st = self.policy.init_state(b_mb, c, m, device=dev)
                    if traj.obs_pre_seq is not None and int(traj.obs_pre_seq.cv_feat.shape[1]) > 0:
                        prev_rs = [
                            (_m, bool(_m.freeze_stats))
                            for _m in self.policy.modules()
                            if hasattr(_m, "freeze_stats")
                        ]
                        self.policy.set_running_stats_frozen(True)
                        try:
                            obs_pre_mb = _obs_v2_to_device(_slice_obs_v2_batch_stage1(traj.obs_pre_seq, b_sl), dev)
                            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                _mp, _lsp, m5_st = self.policy.forward_sequence(
                                    obs_pre_mb, prior_mb, dt_mb, m5_st, state_only=True
                                )
                            m5_st = m5_st.detach()
                        finally:
                            for _m, _wf in prev_rs:
                                _m.freeze_stats = _wf

                for t0 in range(0, t_len, chunk_len):
                    t1 = min(t_len, t0 + chunk_len)
                    obs_c = _slice_obs_v2_time_stage1(obs_ctrl_mb, t0, t1)
                    tgt_c = tgt_mb[:, t0:t1]
                    pe_c = prev_exec_mb[:, t0:t1]
                    lm_c = lm_mb[:, t0:t1]
                    al_c = al_mb[:, t0:t1]
                    ret_c = ret_mb[:, t0:t1]

                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        fwd_out = self.policy.forward_sequence(
                            obs_c,
                            prior_mb,
                            dt_mb,
                            m5_st.detach(),
                            return_features=want_aux,
                            expand_edge_feat=False,
                            return_paired_aux=want_val,
                            val_start_tick=(0 if want_val else None),
                        )
                    mu_c, _ls_c, m5_st = fwd_out[0], fwd_out[1], fwd_out[2]
                    feats_c: Optional[dict[str, Any]] = fwd_out[3] if len(fwd_out) >= 4 else None

                    terms: list[torch.Tensor] = []

                    # 1. Policy SmoothL1 imitation loss + exact anti-delusion diagnostics
                    lm_f = lm_c.float()
                    if bool((lm_f > 0.5).any().item()):
                        pi_elem = F.smooth_l1_loss(
                            mu_c.float(), tgt_c.float(), beta=float(cfg.huber_beta), reduction="none"
                        )
                        loss_pi_c = (pi_elem * lm_f).sum() / total_pi_denom
                        terms.append(loss_pi_c)
                        acc_pi += float(loss_pi_c.detach().item())

                        with torch.no_grad():
                            mu_d = mu_c.detach().float()
                            tgt_d = tgt_c.detach().float()
                            pe_d = pe_c.detach().float()
                            zero_elem = F.smooth_l1_loss(
                                torch.zeros_like(tgt_d), tgt_d, beta=float(cfg.huber_beta), reduction="none"
                            )
                            copy_elem = F.smooth_l1_loss(
                                pe_d, tgt_d, beta=float(cfg.huber_beta), reduction="none"
                            )
                            acc_zero += float(((zero_elem * lm_f).sum() / total_pi_denom).item())
                            acc_copy += float(((copy_elem * lm_f).sum() / total_pi_denom).item())
                            big_m = lm_c & (tgt_d.abs() > 0.1)
                            big_cnt_sum += float(big_m.float().sum().item())
                            big_agree_sum += float((((mu_d * tgt_d) > 0.0) & big_m).float().sum().item())
                            mu_abs_sum += float((mu_d.abs() * lm_f).sum().item())
                            tgt_abs_sum += float((tgt_d.abs() * lm_f).sum().item())

                    # 2. DreamerV3 Symlog TwoHot Value Head warmup from realized episode discounted returns
                    if (
                        want_val
                        and feats_c is not None
                        and "val_h_all" in feats_c
                        and bool(al_c.any().item())
                    ):
                        v_feats = self.value_head.extract_features_sequence(
                            feats_c["val_h_all"],
                            feats_c["val_ctx_cv"],
                            feats_c["val_ctx_mv"],
                            feats_c["val_pair_corr_abs"],
                            obs_v2_seq=obs_c,
                        )
                        v_logits = self.value_head(v_feats)
                        v_elem = self.value_head.loss(v_logits, ret_c, reduction="none")
                        loss_val_c = (v_elem * al_c.float()).sum() / total_val_denom
                        terms.append(float(cfg.w_val) * loss_val_c)
                        acc_val += float(loss_val_c.detach().item())

                    # 3. Optional training-only M5AuxSysIDHeads supervision (`w_aux = 0.05`)
                    if (
                        want_aux
                        and self.aux_heads is not None
                        and feats_c is not None
                        and sys_mb is not None
                        and frozen_mb is not None
                        and stuck_mb is not None
                    ):
                        edge_seg_c = feats_c["edge_feat_seg"]
                        seg_spans_c = feats_c["seg_spans"]
                        s_cnt = len(seg_spans_c)
                        al_f = al_c.float()
                        seg_w = torch.stack([al_f[:, ta:tb].sum(dim=1) for (ta, tb) in seg_spans_c], dim=1)
                        aux_preds = self.aux_heads(edge_seg_c, feats_c["cv_feat"], feats_c["mv_feat"])
                        em_lin_s = sys_mb["edge_mask_lin"][:, None] * seg_w[:, :, None, None]
                        cm_coup_s = sys_mb["coupled_mask"][:, None] * seg_w[:, :, None, None]
                        cv_m_t = obs_c.cv_mask * al_f[:, :, None]
                        mv_m_t = obs_c.mv_mask * al_f[:, :, None]
                        chunk_tgts = {
                            "sign_k": sys_mb["sign_k"][:, None].expand(-1, s_cnt, -1, -1),
                            "log_abs_k": sys_mb["log_abs_k"][:, None].expand(-1, s_cnt, -1, -1),
                            "dead_bin": sys_mb["dead_bin"][:, None].expand(-1, s_cnt, -1, -1),
                            "is_coupled": sys_mb["is_coupled"][:, None].expand(-1, s_cnt, -1, -1),
                            "is_rhp": sys_mb["is_rhp"][:, None].expand(-1, s_cnt, -1, -1),
                            "is_frozen": frozen_mb[:, t0:t1],
                            "is_integrating": sys_mb["is_integrating"][:, None].expand(-1, t1 - t0, -1),
                            "is_stuck": stuck_mb[:, t0:t1],
                        }
                        aux_out = self.aux_heads.compute_loss(
                            aux_preds,
                            chunk_tgts,
                            edge_mask=em_lin_s,
                            coupled_mask=cm_coup_s,
                            cv_mask=cv_m_t,
                            mv_mask=mv_m_t,
                            denominators=aux_denoms,
                        )
                        loss_aux_c = aux_out["total_loss"]
                        terms.append(float(cfg.w_aux) * loss_aux_c)
                        acc_aux += float(loss_aux_c.detach().item())

                    if terms:
                        sub_loss = terms[0]
                        for te in terms[1:]:
                            sub_loss = sub_loss + te
                        if sub_loss.requires_grad:
                            sub_loss.backward()
                            any_grad = True
                        acc_total += float(sub_loss.detach().item())

            pol_aux_params = [
                p
                for mod in ((self.policy, self.aux_heads) if self.aux_heads is not None else (self.policy,))
                for p in mod.parameters()
                if p.requires_grad and p.grad is not None
            ]
            val_params = [
                p for p in self.value_head.parameters() if p.requires_grad and p.grad is not None
            ]
            if step_optimizer:
                if any_grad and (pol_aux_params or val_params):
                    gn_pol = (
                        float(torch.nn.utils.clip_grad_norm_(pol_aux_params, float(cfg.grad_clip)).item())
                        if pol_aux_params
                        else 0.0
                    )
                    gn_val = (
                        float(torch.nn.utils.clip_grad_norm_(val_params, float(cfg.grad_clip)).item())
                        if val_params
                        else 0.0
                    )
                    grad_norm_f = math.hypot(gn_pol, gn_val)
                    if math.isfinite(grad_norm_f) and grad_norm_f > 0.0 and math.isfinite(acc_total):
                        self.optimizer.step()
                        self.wrapper.update_ema(float(cfg.ema_tau))
                self.optimizer.zero_grad(set_to_none=True)
            else:
                all_p = pol_aux_params + val_params
                grad_norm_f = math.sqrt(
                    sum(float(p.grad.detach().float().pow(2).sum().item()) for p in all_p if p.grad is not None)
                )

        pi_over_zero = float(acc_pi / max(acc_zero, 1e-8))
        pi_over_copy = float(acc_pi / max(acc_copy, 1e-8))
        sign_agree_big = float(big_agree_sum / big_cnt_sum) if big_cnt_sum > 0.0 else 0.0
        amp_ratio = float(mu_abs_sum / max(tgt_abs_sum, 1e-8))

        return {
            "loss_total": float(acc_total),
            "loss_pi": float(acc_pi),
            "loss_val": float(acc_val),
            "loss_aux": float(acc_aux),
            "grad_norm": float(grad_norm_f),
            "loss_zero": float(acc_zero),
            "loss_copy": float(acc_copy),
            "pi_over_zero": float(pi_over_zero),
            "pi_over_copy": float(pi_over_copy),
            "sign_agree_big": float(sign_agree_big),
            "amp_ratio": float(amp_ratio),
        }

    # ------------------------------------------------------------------
    # Pure-DEV Evaluation + PR #627 Hold-Window Split Diagnostic
    # ------------------------------------------------------------------
    def run_dev_eval(
        self,
        completed_step: int,
        *,
        full_720: bool = False,
        step_timers: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        steps_e = int(cfg.full_eval_steps) if full_720 else int(cfg.eval_steps)
        n_scale_e = float(cfg.full_eval_n_scale) if full_720 else float(cfg.eval_n_scale)
        mode_e: Literal["screen", "full_720"] = "full_720" if full_720 else "screen"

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
                split_summary = summarize_hold_window_split(full_report)
                split_line = format_hold_window_split_line(split_summary, prefix=f"[step {completed_step}] ")
            except Exception:
                split_summary = None
                split_line = None

        score_val = res.get("bench_score")
        eff_score = float(score_val) if (score_val is not None and math.isfinite(float(score_val))) else float(res["dev_score"])
        if full_720:
            self._full_eval_completed_steps.add(int(completed_step))
            if eff_score > self.best_full720_score:
                self.best_full720_score = eff_score
                self.best_full720_step = int(completed_step)
                self._export_actor(
                    self.best_full720_ckpt_path,
                    step_idx=completed_step,
                    extra_meta={"bench_score_full720": eff_score},
                )
            if isinstance(full_report, Mapping):
                write_text_atomic(
                    self.out_dir / f"eval_full_720_step{completed_step}.json",
                    json.dumps(
                        {
                            "step": int(completed_step),
                            "dev_eval": _clean_metric_json(res),
                            "hold_window_split": split_summary,
                            "report": full_report,
                        },
                        indent=2,
                        allow_nan=True,
                    )
                    + "\n",
                )
        else:
            if eff_score > self.best_dev_score:
                self.best_dev_score = eff_score
                self.best_step = int(completed_step)
                self._export_actor(
                    self.best_actor_ckpt_path,
                    step_idx=completed_step,
                    extra_meta={"bench_score_screen": eff_score},
                )

        ev_record = {
            "step": int(completed_step),
            "eval_mode": mode_e,
            "bench_score": res.get("bench_score"),
            "dev_score": res.get("dev_score"),
            "safe_pct": res.get("safe_pct"),
            "mean_loss": res.get("mean_loss"),
            "mean_in_band_pct": res.get("mean_in_band_pct"),
            "hold_window_split_line": split_line,
            "compute_ledger": self.ledger.to_dict(),
        }
        with self.eval_history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_clean_metric_json(ev_record), allow_nan=False) + "\n")
        if split_line is not None:
            print(split_line, flush=True)
        return ev_record

    # ------------------------------------------------------------------
    # Main Stage 1 Training Loop (Phase 1a -> Phase 1b)
    # ------------------------------------------------------------------
    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        resume_path = self._resolve_resume_path()
        if resume_path is not None:
            self.load_checkpoint(resume_path)
        else:
            if self.metrics_path.is_file():
                self.metrics_path.unlink()
            if self.eval_history_path.is_file():
                self.eval_history_path.unlink()
        self._write_config_json()

        total_iters = cfg.total_iters
        stop_step = total_iters if cfg.stop_after is None else min(total_iters, int(cfg.stop_after))
        last_row: dict[str, Any] = {}

        # Optional zero-SHM async ProcessPool prefetcher (100% isolated from main-thread RNG & CUDA).
        prefetcher: Optional[SearchBatchPrefetcher] = None
        if bool(cfg.env_prefetch) and (self.batch_builder is build_batch_for_search_ticket):
            prefetcher = SearchBatchPrefetcher(
                workers=max(1, int(cfg.env_workers)),
                max_prefetch=2,
                steps=int(cfg.episode_steps),
            )

        def _collect_phase(idx_check: int) -> Literal["1a", "1b"]:
            if idx_check < int(cfg.stage1a_iters):
                return "1a"
            k_1a = int(cfg.interleave_1a_every)
            return "1a" if (k_1a > 0 and ((idx_check - int(cfg.stage1a_iters)) % k_1a == (k_1a - 1))) else "1b"

        def _is_cached_1a(idx_check: int) -> bool:
            if (
                _collect_phase(idx_check) == "1a"
                and cfg.demo_cache_mode == "load"
                and cfg.demo_cache_dir is not None
                and str(cfg.demo_cache_dir).strip() != ""
            ):
                return (Path(cfg.demo_cache_dir).expanduser() / f"traj_{idx_check:04d}.pt").is_file()
            return False

        prefetched_up_to = int(self.start_step)
        try:
            if prefetcher is not None:
                while (
                    len(prefetcher._pending) < prefetcher.max_prefetch
                    and prefetched_up_to < stop_step
                ):
                    if not _is_cached_1a(prefetched_up_to):
                        prefetcher.submit(self.ticket_sampler(prefetched_up_to, self.ticket_cfg))
                    prefetched_up_to += 1

            for iter_idx in range(self.start_step, stop_step):
                completed_step = iter_idx + 1
                in_1b_regime = iter_idx >= int(cfg.stage1a_iters)
                collect_phase: Literal["1a", "1b"] = _collect_phase(iter_idx)
                sample_phase: Literal["1a", "1b"] = "1b" if in_1b_regime else "1a"
                step_timers: dict[str, float] = {}

                if prefetcher is not None:
                    while (
                        len(prefetcher._pending) < prefetcher.max_prefetch
                        and prefetched_up_to < stop_step
                    ):
                        if not _is_cached_1a(prefetched_up_to):
                            prefetcher.submit(self.ticket_sampler(prefetched_up_to, self.ticket_cfg))
                        prefetched_up_to += 1

                cache_path: Optional[Path] = (
                    Path(cfg.demo_cache_dir).expanduser() / f"traj_{iter_idx:04d}.pt"
                    if (
                        collect_phase == "1a"
                        and cfg.demo_cache_dir is not None
                        and str(cfg.demo_cache_dir).strip() != ""
                        and cfg.demo_cache_mode in ("save", "load")
                    )
                    else None
                )
                loaded_cached = False
                if cache_path is not None and cfg.demo_cache_mode == "load" and cache_path.is_file():
                    cached_obj = torch.load(cache_path, map_location="cpu", weights_only=False)
                    if isinstance(cached_obj, Stage1Trajectory):
                        traj = cached_obj
                        collect_info = {
                            "phase": collect_phase,
                            "teacher_kind": traj.teacher_kind,
                            "teacher_reason": "demo_cache_load",
                            "domain": traj.domain,
                            "family": traj.family,
                            "prior_mode": traj.prior_mode,
                            "batch_size": int(traj.target_actions.shape[0]),
                            "prehistory_steps": (
                                int(traj.obs_pre_seq.cv_feat.shape[1]) if traj.obs_pre_seq is not None else 0
                            ),
                            "rollout_mean_loss": 0.0,
                            "rollout_trip_frac": float((~traj.alive_pre[:, -1]).float().mean().item()),
                            "loss_mask_frac": float(traj.loss_mask.float().mean().item()),
                            "obs_clean_frac": 1.0,
                            "teacher_beats_hold_frac": 1.0,
                            "disagreement_rms": 0.0,
                            "disagreement_max": 0.0,
                            "demo_cache_hit": True,
                        }
                        loaded_cached = True
                    elif isinstance(cached_obj, Mapping) and isinstance(cached_obj.get("traj"), Stage1Trajectory):
                        traj = cached_obj["traj"]
                        collect_info = dict(cached_obj.get("collect_info") or {})
                        collect_info.setdefault("teacher_beats_hold_frac", 1.0)
                        collect_info.setdefault("disagreement_rms", 0.0)
                        collect_info.setdefault("disagreement_max", 0.0)
                        collect_info["demo_cache_hit"] = True
                        loaded_cached = True
                if not loaded_cached:
                    traj, collect_info = self.collect_trajectory(
                        iter_idx, phase=collect_phase, step_timers=step_timers, prefetcher=prefetcher
                    )
                    if cache_path is not None and cfg.demo_cache_mode == "save":
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        save_torch_atomic(cache_path, {"traj": traj, "collect_info": collect_info})
                self.replay.add(traj)

                lr_now = _cosine_lr(
                    iter_idx,
                    total_iters,
                    base_lr=float(cfg.lr),
                    min_ratio=float(cfg.lr_min_ratio),
                    warmup_frac=float(cfg.warmup_frac),
                )

                upd_metrics_list: list[dict[str, float]] = []
                upd_valid_list: list[dict[str, float]] = []
                n_upd = max(1, int(cfg.updates_per_iter))
                for u_i in range(n_upd):
                    if u_i == 0:
                        chosen_traj = traj
                    else:
                        chosen_traj = self.replay.sample(
                            current_phase=sample_phase,
                            mix_1a_frac=float(cfg.replay_mix_1a_frac),
                            rng=self._rng,
                        )
                    has_valid = bool(chosen_traj.loss_mask.any().item())
                    upd_m = self.update_on_trajectory(chosen_traj, lr_now=lr_now, step_timers=step_timers)
                    upd_metrics_list.append(upd_m)
                    if has_valid:
                        upd_valid_list.append(upd_m)

                upd_src = upd_valid_list if upd_valid_list else upd_metrics_list
                mean_upd = {
                    k: sum(m[k] for m in upd_src) / float(len(upd_src))
                    for k in upd_src[0].keys()
                }

                if int(cfg.save_every) > 0 and (completed_step % int(cfg.save_every) == 0 or completed_step == stop_step):
                    self.save_checkpoint(completed_step)

                eval_out: Optional[dict[str, Any]] = None
                if int(cfg.eval_every) > 0 and (completed_step % int(cfg.eval_every) == 0):
                    eval_out = self.run_dev_eval(completed_step, full_720=False, step_timers=step_timers)
                want_full_eval = (
                    (int(cfg.full_eval_every) > 0 and (completed_step % int(cfg.full_eval_every) == 0))
                    or (int(completed_step) in self._full_eval_milestone_set)
                )
                if want_full_eval and (int(completed_step) not in self._full_eval_completed_steps):
                    eval_out = self.run_dev_eval(completed_step, full_720=True, step_timers=step_timers)

                row: dict[str, Any] = {
                    "step": int(completed_step),
                    "phase": collect_phase,
                    "lr": float(lr_now),
                    "replay_size_1a": len(self.replay.buf_1a),
                    "replay_size_1b": len(self.replay.buf_1b),
                    **collect_info,
                    **mean_upd,
                    "step_timers": step_timers,
                    "gpu_hours_teacher": float(self.ledger.gpu_hours_teacher),
                    "gpu_hours_student": float(self.ledger.gpu_hours_student),
                    "gpu_hours_train": float(self.ledger.gpu_hours_train),
                    "gpu_hours_total": float(self.ledger.gpu_hours_total),
                    "teacher_compute_frac": float(self.ledger.teacher_compute_frac),
                    "cum_teacher_ticks_omniplan": int(self.ledger.cum_teacher_ticks_omniplan),
                    "cum_teacher_ticks_hflash": int(self.ledger.cum_teacher_ticks_hflash),
                    "cum_student_env_ticks": int(self.ledger.cum_student_env_ticks),
                }
                if eval_out is not None:
                    row["eval_bench_score"] = eval_out.get("bench_score")
                    row["eval_mode"] = eval_out.get("eval_mode")
                last_row = row

                with self.metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(_clean_metric_json(row), allow_nan=False) + "\n")

                if int(cfg.log_every) > 0 and (completed_step % int(cfg.log_every) == 0 or completed_step == stop_step):
                    print(
                        f"[stage1:{collect_phase} step={completed_step}/{total_iters}] "
                        f"teacher={collect_info['teacher_kind']} dom={collect_info['domain']}:{collect_info['family']} "
                        f"prior={collect_info['prior_mode']} "
                        f"pi={mean_upd['loss_pi']:.4f} pi/z={mean_upd['pi_over_zero']:.3f} "
                        f"pi/cp={mean_upd['pi_over_copy']:.3f} sign={mean_upd['sign_agree_big']:.1%} "
                        f"amp={mean_upd['amp_ratio']:.1%} tbh={collect_info.get('teacher_beats_hold_frac', 1.0):.1%} "
                        f"val={mean_upd['loss_val']:.4f} aux={mean_upd['loss_aux']:.4f} "
                        f"dis_rms={collect_info['disagreement_rms']:.4f} "
                        f"gpu_h_train={self.ledger.gpu_hours_train:.4f} (tea={self.ledger.teacher_compute_frac:.2%})",
                        flush=True,
                    )
        finally:
            if prefetcher is not None:
                prefetcher.close()

        if (
            bool(cfg.final_full_eval)
            and stop_step == total_iters
            and (int(stop_step) not in self._full_eval_completed_steps)
        ):
            self.run_dev_eval(stop_step, full_720=True)

        self.save_checkpoint(stop_step)
        return {
            "completed_step": int(stop_step),
            "actor_ckpt": str(self.actor_ckpt_path),
            "best_actor_ckpt": str(self.best_actor_ckpt_path),
            "best_full720_ckpt": (str(self.best_full720_ckpt_path) if self.best_full720_ckpt_path.is_file() else None),
            "last_ckpt": str(self.last_ckpt_path),
            "best_dev_score": float(self.best_dev_score),
            "best_full720_score": float(self.best_full720_score),
            "compute_ledger": self.ledger.to_dict(),
            "last_metrics": last_row,
        }


def train_m5_v5_stage1(
    cfg: Stage1DaggerConfig,
    *,
    teacher_bank: Optional[CausalTeacherBank] = None,
) -> dict[str, Any]:
    """Convenience entrypoint to run Stage 1a + Stage 1b DAgger training."""
    trainer = M5Stage1DaggerTrainer(cfg, teacher_bank=teacher_bank)
    return trainer.train()


__all__ = [
    "Stage1DaggerConfig",
    "Stage1Trajectory",
    "Stage1ReplayRing",
    "build_stage1_optimizer",
    "M5Stage1DaggerTrainer",
    "train_m5_v5_stage1",
]
