"""Same-Start Base-Contrastive RLOO/PPO RL Trainer for AIO M.7 (`OmniGrow`, `#591 #106`).

Core algorithm:
  1. Step-0 Function-Preserving Init:
     - Loads `AIO M.2.30M.OmniPlan` weights into `policy.base` (frozen by default; optional
       `--unfreeze-base-after`), leaves `grow_mu_out` / `grow_ls_out` exact zero, copies `ema_policy`.
     - Optional Step-0 sanity eval (`--eval-step0`) verifies & logs exact `OmniPlan` scores at step 0.
  2. Balanced Weakness-Attack + Anti-Forgetting Task Mix:
     - `wired` (30%): `outer_pi_sp`, `built_in_sp`, `mixed` write-point, stale readback, auth drop/recovery.
     - `stitch` (15%): `independent_stitch` & `shared_resource_stitch` (`N=2..48`).
     - `siso_1x1` (10%): `1x1` / `1x1_dv` across normal, delay/RHP, unstable/integrating, wired.
     - `blind` (10%): `prior_mode="none"` `12x5` with PRBS prehistory.
     - `retention_core` (35%): linear `12x5`/`24x10`/`48x20` (quiet & active), mech, comp, mother.
     - Applies training-only `--gauge-invariance-aug` (`prob=0.25`) identically to BOTH `M.7` branches
       AND the paired frozen-base branch!
  3. Same-Start Base-Contrastive Multi-Branch Rollout (`1 + G` parallel CRN branches):
     - Runs `pre` (`32..64`) incumbent prehistory ticks on `B` plants.
     - Clones exact handover `SimState` & `M7State` into `1 + G` parallel branches:
       * Branch `0`: frozen Step-0 `OmniPlan` (deterministic `delta_mu = 0`).
       * Branches `1..G`: stochastic `M.7` policy (`u_raw ~ Normal(mu, std)`, `a = tanh(u_raw)`).
     - Computes discounted return-to-go `R_{g,t}` (`gamma = 0.985`), Base-Anchored RLOO Advantage
       against `0.5 * LOO_M7 + 0.5 * R_base` (or union mean), and logs `win_vs_base_pct` &
       `cost_delta_vs_base` every step!
  4. Chunked Micro-Batch PPO Update (`ppo_epochs = 2`):
     - Clipped PPO (`clip_eps = 0.15`), regime-aware Frozen-Base KL Trust Region
       (`kl_quiet_mult = 2.5` on quiet/calm retention ticks, `kl_outer_pi_mult = 0.25` on outer-PI ports),
       gentle `delta_mu` L2 damping (`res_l2_coef = 1e-3`), `l_rail` on `|mu| > 2.2`,
       `MuonAdamW` / `AdamW` with warmup + cosine LR + EMA (`ema_tau = 0.02`).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1, SLEW_COORD_NOMINAL_V2
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    format_hold_window_split_line,
    run_dev_720_diagnostic,
    score_dev_report_0_100,
    summarize_hold_window_split,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
    M5_LINEAR_FAMILIES,
    M5_TRAIN_MECH_DAE,
    M5_TRAIN_MECH_NX,
    _build_training_prior,
    _clean_metric_json,
    _cosine_lr,
    _deck_pick,
    _incumbent_prehistory_action,
    _mix_hash,
    _resolve_device,
    _train_seed,
    _u64_float,
    save_torch_atomic,
    write_text_atomic,
)
from aio.m5_search.engine import (
    _HAS_MOTHER_GRAPH,
    _SEARCH_LINEAR_SHAPE_DIMS,
    _SEARCH_MECH_PLANT_DECK,
    _SEARCH_STITCH_COUPLED_SHAPES_LARGE,
    _SEARCH_STITCH_COUPLED_SHAPES_SMALL,
    TRAIN_MOTHER_TOPOLOGIES,
    SearchBatchPrefetcher,
    SearchTicket,
    build_batch_for_search_ticket,
)
from aio.m5_search.teacher_bank import compute_outer_pi_sp_mask
from aio.m6.gauge_aug import (
    apply_gauge_to_obs,
    gauge_action_to_sim,
    sample_gauge_aug,
    sim_action_to_gauge,
)
from aio.m6.trainer import (
    _clip_m6_grads,
    _discounted_returns,
    _gaussian_kl,
    _mask_obs_by_prior,
    _squashed_gaussian_log_prob,
    _step_cost,
)
from aio.m7.controller import AIOM7PublicController
from aio.m7.model import (
    M7_ARCH_VERSION,
    M7_SIZES,
    M7Config,
    M7ObsTracker,
    M7Policy,
    M7State,
    extract_base_cfg_from_ckpt,
    extract_m7_step_features,
    load_base_omniplan_into_m7,
    m7_grow_param_count,
    m7_model_name,
    m7_param_count,
    save_m7_checkpoint,
)
from aio.train import MuonAdamW
from hflash.core.step import observe as hflash_observe, step as hflash_step
from monitoring.train_status import _extract_unit_losses_payload

_M7_SEQ_KEYS: tuple[str, ...] = (
    "cv_f_base", "mv_f_base", "pair_base",
    "cv_f_rich", "mv_f_rich", "pair_prior",
    "cv_mask", "mv_mask", "s_sign", "dual_mv",
)

_WIRED_FAMILIES: tuple[str, ...] = (
    "standard_v2", "long_delay_rhp", "step_load_shock", "grade_transition",
    "boundary_park", "multi_fault_stress", "constraint_conflict_cascade",
)
_WIRED_SHAPES: tuple[str, ...] = ("12x5", "12x5", "12x5", "24x10", "1x1")
_SISO_FAMILIES: tuple[str, ...] = (
    "standard_v2", "long_delay_rhp", "safety_trip_unstable", "boundary_park",
    "step_load_shock", "grade_transition", "strong_nonlinear",
)
_SISO_SHAPES: tuple[str, ...] = ("1x1", "1x1", "1x1_dv")
_RETENTION_LINEAR_FAMILIES: tuple[str, ...] = (
    "standard_v2", "grade_transition", "step_load_shock", "boundary_park",
    "long_delay_rhp", "multi_fault_stress", "periodic_disturbance", "strong_nonlinear",
    "ill_conditioned_rga", "constraint_conflict_cascade",
)
_RETENTION_SHAPES: tuple[str, ...] = ("12x5", "12x5", "24x10", "48x20")
_STITCH_COMBOS: tuple[tuple[str, int], ...] = (
    ("independent_stitch", 2),
    ("independent_stitch", 4),
    ("independent_stitch", 8),
    ("independent_stitch", 12),
    ("independent_stitch", 24),
    ("independent_stitch", 48),
    ("shared_resource_stitch", 4),
    ("shared_resource_stitch", 8),
    ("shared_resource_stitch", 12),
    ("shared_resource_stitch", 24),
    ("shared_resource_stitch", 48),
)
_NON_QUIET_FAMILIES: frozenset[str] = frozenset(("multi_fault_stress", "safety_trip_unstable", "grade_transition"))
_GROW_MUON_EXCLUDE: tuple[str, ...] = (
    "grow.grow_mu_out.", "grow.grow_ls_out.", "grow.cv_rich_proj.", "grow.mv_rich_proj.",
    "grow.cv_base_proj.", "grow.mv_base_proj.", "grow.z_base_proj.", "grow.gru.",
)


@dataclass
class M7TrainConfig:
    """Configuration for AIO M.7 (`OmniGrow`) Same-Start Base-Contrastive RLOO/PPO RL."""

    # Model & Initialization
    size: str = "pilot"
    base_ckpt: Optional[str] = None
    base_cfg: Optional[dict[str, Any]] = None
    freeze_base: bool = True
    unfreeze_base_after: Optional[int] = None
    temp_window: int = 128
    max_lag: int = 128
    out_dir: str = "runs/m7"
    seed: int = 7001
    device: str = "auto"
    bf16: bool = True
    grad_ckpt: bool = True
    grad_ckpt_min_nodes: int = 32

    # Same-Start Base-Contrastive RLOO / PPO
    iters: int = 400
    batch_units: int = 12
    max_units_24: int = 6
    max_units_48: int = 4
    max_units_stitch: int = 6
    max_units_mech: int = 6
    max_units_comp: int = 6
    max_units_mother: int = 4
    groups: int = 4  # Stochastic M.7 branches 1..G (+ Branch 0 frozen OmniPlan = 1+G parallel branches)
    prehistory_choices: tuple[int, ...] = (32, 48, 64)
    episode_steps: int = 160
    gamma: float = 0.985
    base_adv_mode: Literal["blend", "union"] = "blend"
    base_adv_blend: float = 0.5
    min_explore_std: float = 0.04
    max_explore_std: float = 0.20
    ppo_epochs: int = 2
    clip_eps: float = 0.15
    update_micro_batch: int = 8
    update_micro_batch_24: int = 4
    update_micro_batch_48: int = 2

    # Regularization & Trust Region
    kl_base_coef: float = 0.02
    kl_quiet_mult: float = 2.5
    kl_outer_pi_mult: float = 0.25
    res_l2_coef: float = 1e-3
    rail_coef: float = 1e-2
    rail_thresh: float = 2.2
    ent_coef: float = 1e-3

    # Optimizer & EMA
    opt_type: Literal["muon", "adamw"] = "muon"
    lr: float = 1.0e-4
    lr_min_ratio: float = 0.10
    lr_warmup_steps: int = 10
    muon_lr_mult: float = 2.0
    base_lr_mult: float = 0.10
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_tau: float = 0.02

    # Balanced Task Mix (defaults: 30% wired, 15% stitch, 10% siso, 10% blind, 35% retention)
    frac_wired: float = 0.30
    frac_stitch: float = 0.15
    frac_siso: float = 0.10
    frac_blind: float = 0.10
    frac_retention: float = 0.35
    use_mother_graph: bool = True
    gauge_invariance_aug: bool = True
    gauge_aug_prob: float = 0.25
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"

    # Pure-DEV Evaluation, Artifacts & Resume
    eval_step0: bool = False
    eval_every: int = 25
    eval_steps: int = 384
    eval_n_scale: float = 0.5
    eval_suites: tuple[str, ...] = DEV_DIAG_SUITE_ORDER
    full_eval_steps: tuple[int, ...] = (50, 100, 200, 300, 400)
    full_eval_horizon: int = 720
    full_eval_n_scale: float = 1.0
    save_every: int = 25
    env_workers: int = 0
    env_prefetch: int = 8
    resume: Optional[str] = "AUTO"
    stop_after: Optional[int] = None

    def __post_init__(self) -> None:
        if self.size not in M7_SIZES:
            raise ValueError(f"Unsupported M.7 size={self.size!r}; valid: {tuple(M7_SIZES)}")
        if int(self.groups) < 1:
            raise ValueError(f"groups must be >= 1, got {self.groups}")
        if int(self.episode_steps) < 1:
            raise ValueError(f"episode_steps must be >= 1, got {self.episode_steps}")
        if self.base_adv_mode not in ("blend", "union"):
            raise ValueError(f"Unsupported base_adv_mode={self.base_adv_mode!r}")
        if not (0.0 <= float(self.base_adv_blend) <= 1.0):
            raise ValueError(f"base_adv_blend must be in [0, 1], got {self.base_adv_blend}")
        if self.opt_type not in ("muon", "adamw"):
            raise ValueError(f"Unsupported opt_type={self.opt_type!r}")
        if float(self.min_explore_std) <= 0.0 or float(self.min_explore_std) >= float(self.max_explore_std):
            raise ValueError(f"Invalid explore std bounds: [{self.min_explore_std}, {self.max_explore_std}]")
        tot_f = (
            float(self.frac_wired) + float(self.frac_stitch) + float(self.frac_siso)
            + float(self.frac_blind) + float(self.frac_retention)
        )
        if tot_f <= 0.0 or any(
            x < 0.0 for x in (self.frac_wired, self.frac_stitch, self.frac_siso, self.frac_blind, self.frac_retention)
        ):
            raise ValueError("Task mix fractions must be non-negative with positive sum")
        self.prehistory_choices = tuple(max(0, int(k)) for k in self.prehistory_choices) or (32,)
        self.full_eval_steps = tuple(sorted({int(s) for s in self.full_eval_steps if int(s) > 0}))

    def to_m7_config(self) -> M7Config:
        bcfg = self.base_cfg
        if bcfg is None and self.base_ckpt:
            bcfg = extract_base_cfg_from_ckpt(self.base_ckpt)
        return M7Config(
            size=self.size,
            temp_window=int(self.temp_window),
            max_lag=int(self.max_lag),
            base_cfg=bcfg,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _m7_explore_std(log_std: torch.Tensor, min_std: float, max_std: float) -> torch.Tensor:
    return torch.exp(log_std.float()).clamp(min=float(min_std), max=float(max_std))


def m7_lr_at(step: int, total_iters: int, base_lr: float, warmup: int, min_ratio: float) -> float:
    s = max(1, int(step))
    w = max(0, int(warmup))
    if w > 0 and s <= w:
        return float(base_lr) * (float(s) / float(w))
    return float(_cosine_lr(s - w - 1, max(1, int(total_iters) - w), float(base_lr), float(min_ratio), 0.0))


def build_m7_optimizer(
    policy: M7Policy,
    *,
    opt_type: Literal["muon", "adamw"] = "muon",
    lr: float = 1e-4,
    muon_lr_mult: float = 2.0,
    base_lr_mult: float = 0.1,
    weight_decay: float = 1e-2,
) -> torch.optim.Optimizer:
    """Build `MuonAdamW` or `AdamW` strictly over trainable parameters (never includes frozen base)."""
    muon_ps: list[nn.Parameter] = []
    grow_wd_ps: list[nn.Parameter] = []
    grow_nowd_ps: list[nn.Parameter] = []
    base_wd_ps: list[nn.Parameter] = []
    base_nowd_ps: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in policy.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_base = name.startswith("base.")
        if is_base:
            (base_wd_ps if p.ndim >= 2 else base_nowd_ps).append(p)
        elif (
            opt_type == "muon"
            and p.ndim == 2
            and min(p.shape) >= 16
            and not any(name.startswith(pfx) for pfx in _GROW_MUON_EXCLUDE)
        ):
            muon_ps.append(p)
        elif p.ndim >= 2 and not name.startswith(("grow.grow_mu_out.", "grow.grow_ls_out.")):
            grow_wd_ps.append(p)
        else:
            grow_nowd_ps.append(p)

    if opt_type == "muon":
        groups = [
            dict(params=muon_ps, kind="muon", lr=float(lr) * float(muon_lr_mult), lr_mult=float(muon_lr_mult), weight_decay=float(weight_decay), momentum=0.95),
            dict(params=grow_wd_ps, kind="adamw", lr=float(lr), lr_mult=1.0, weight_decay=float(weight_decay), betas=(0.9, 0.95)),
            dict(params=grow_nowd_ps, kind="adamw", lr=float(lr), lr_mult=1.0, weight_decay=0.0, betas=(0.9, 0.95)),
            dict(params=base_wd_ps, kind="adamw", lr=float(lr) * float(base_lr_mult), lr_mult=float(base_lr_mult), weight_decay=float(weight_decay), betas=(0.9, 0.95)),
            dict(params=base_nowd_ps, kind="adamw", lr=float(lr) * float(base_lr_mult), lr_mult=float(base_lr_mult), weight_decay=0.0, betas=(0.9, 0.95)),
        ]
        return MuonAdamW([g for g in groups if g["params"]], lr=float(lr))

    adam_groups = [
        dict(params=grow_wd_ps, lr=float(lr), lr_mult=1.0, weight_decay=float(weight_decay), betas=(0.9, 0.95)),
        dict(params=grow_nowd_ps, lr=float(lr), lr_mult=1.0, weight_decay=0.0, betas=(0.9, 0.95)),
        dict(params=base_wd_ps, lr=float(lr) * float(base_lr_mult), lr_mult=float(base_lr_mult), weight_decay=float(weight_decay), betas=(0.9, 0.95)),
        dict(params=base_nowd_ps, lr=float(lr) * float(base_lr_mult), lr_mult=float(base_lr_mult), weight_decay=0.0, betas=(0.9, 0.95)),
    ]
    return torch.optim.AdamW([g for g in adam_groups if g["params"]], lr=float(lr))


def _update_ema_m7(ema_policy: M7Policy, policy: M7Policy, tau: float) -> None:
    t = float(tau)
    for ep, p in zip(ema_policy.parameters(), policy.parameters()):
        if p.requires_grad:
            ep.data.lerp_(p.data.to(device=ep.device, dtype=ep.dtype), t)


# ==============================================================================
# Balanced Weakness-Attack + Retention Task Sampler
# ==============================================================================
def _pick_bucket(idx: int, cfg: M7TrainConfig) -> str:
    u = _u64_float(_mix_hash(int(cfg.seed) + 71_000, int(idx), "m7_bucket_v1"))
    weights = (
        ("wired", float(cfg.frac_wired)),
        ("stitch", float(cfg.frac_stitch)),
        ("siso_1x1", float(cfg.frac_siso)),
        ("blind", float(cfg.frac_blind)),
        ("retention_core", float(cfg.frac_retention)),
    )
    tot = sum(w for _, w in weights)
    acc = 0.0
    for name, w in weights:
        acc += w / tot
        if u < acc:
            return name
    return "retention_core"


def sample_m7_ticket(step_idx: int, cfg: M7TrainConfig) -> tuple[SearchTicket, str]:
    """Sample deterministic `(SearchTicket, bucket_name)` across wired/stitch/siso/blind/retention."""
    bs = int(cfg.seed) + 71_000
    bucket = _pick_bucket(step_idx, cfg)
    e_seed = _train_seed(step_idx, bs, "m7_env")
    w_seed = _train_seed(step_idx, bs, "m7_wo")
    a_seed = _train_seed(step_idx, bs, "m7_act")
    pre = int(cfg.prehistory_choices[int(_mix_hash(bs, step_idx, "m7_pre") % len(cfg.prehistory_choices))])
    hq = _u64_float(_mix_hash(bs, step_idx, "m7_quiet"))
    hw = _u64_float(_mix_hash(bs, step_idx, "m7_wired"))
    t_id = 7_000_000 + int(step_idx)

    if bucket == "wired":
        sh = str(_deck_pick(_WIRED_SHAPES, step_idx, bs, "m7_wired_sh"))
        fam = str(_deck_pick(_WIRED_FAMILIES, step_idx, bs, "m7_wired_fam"))
        pmode: Literal["full", "primary_only", "mixed", "none"] = _deck_pick(
            ("full", "primary_only", "mixed"), step_idx, bs, "m7_wired_pm"
        )
        bsz = min(int(cfg.batch_units), int(cfg.max_units_24)) if sh == "24x10" else int(cfg.batch_units)
        pre_m = str(_deck_pick(("pi", "prbs", "confounded_pi", "policy"), step_idx, bs, "m7_wired_prem"))
        tkt = SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pmode, pre, pre_m, False, True, max(1, bsz), e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    if bucket == "stitch":
        stitch_mode, n_loops = _deck_pick(_STITCH_COMBOS, step_idx, bs, "m7_stitch_combo")
        pmode = _deck_pick(("full", "primary_only", "mixed", "none"), step_idx, bs, "m7_stitch_pm")
        if stitch_mode == "independent_stitch":
            dims: tuple[int, int, int, int] = (int(n_loops), int(n_loops), 0, 0)
            shape_s = f"stitch_indep_{n_loops}x{n_loops}"
            cpl_topo: Optional[str] = None
        else:
            cpl_deck = _SEARCH_STITCH_COUPLED_SHAPES_SMALL if n_loops <= 4 else _SEARCH_STITCH_COUPLED_SHAPES_LARGE
            c_sub, m_sub = _deck_pick(cpl_deck, step_idx, bs, f"m7_stitch_cpl_{n_loops}")
            c_sub = max(2, min(int(c_sub), max(2, int(n_loops) - 1)))
            m_sub = max(2, min(int(m_sub), c_sub))
            dims = (int(n_loops), int(n_loops), 0, 0)
            shape_s = f"stitch_shared_{n_loops}x{n_loops}_c{c_sub}x{m_sub}"
            cpl_topo = f"{c_sub}x{m_sub}"
        if n_loops >= 48:
            bsz = min(int(cfg.batch_units), max(1, int(cfg.max_units_48) // 2))
        elif n_loops >= 24:
            bsz = min(int(cfg.batch_units), int(cfg.max_units_48))
        else:
            bsz = min(int(cfg.batch_units), int(cfg.max_units_stitch))
        pre_m = "prbs" if pmode == "none" else str(_deck_pick(("pi", "prbs", "policy"), step_idx, bs, "m7_stitch_prem"))
        tkt = SearchTicket(
            t_id, "hflash_stitch", int(step_idx), str(stitch_mode), shape_s, dims,
            None, cpl_topo, None, pmode, pre, pre_m, hq < 0.15, hw < 0.45, max(1, bsz), e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    if bucket == "siso_1x1":
        sh = str(_deck_pick(_SISO_SHAPES, step_idx, bs, "m7_siso_sh"))
        fam = str(_deck_pick(_SISO_FAMILIES, step_idx, bs, "m7_siso_fam"))
        pmode = _deck_pick(("full", "primary_only", "none"), step_idx, bs, "m7_siso_pm")
        wired = hw < 0.40
        quiet = (hq < 0.15) and (fam not in _NON_QUIET_FAMILIES)
        pre_m = "prbs" if pmode == "none" else str(_deck_pick(("pi", "prbs", "policy"), step_idx, bs, "m7_siso_prem"))
        tkt = SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pmode, pre, pre_m, quiet, wired, max(1, int(cfg.batch_units)), e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    if bucket == "blind":
        fam = str(_deck_pick(M5_LINEAR_FAMILIES, step_idx, bs, "m7_blind_fam"))
        wired = hw < 0.30
        quiet = (hq < 0.12) and (fam not in _NON_QUIET_FAMILIES)
        tkt = SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, "12x5", _SEARCH_LINEAR_SHAPE_DIMS["12x5"],
            None, None, None, "none", pre, "prbs", quiet, wired, max(1, int(cfg.batch_units)), e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    # retention_core (linear 12x5/24x10/48x20 quiet+active, mech, comp, mother)
    en_mo = bool(cfg.use_mother_graph) and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0
    sub_deck = (
        ("hflash_linear",) * 10 + ("hflash_mech",) * 5 + ("hflash_comp",) * 3 + ("hflash_mother",) * 2
        if en_mo
        else ("hflash_linear",) * 11 + ("hflash_mech",) * 6 + ("hflash_comp",) * 3
    )
    dom = str(_deck_pick(sub_deck, step_idx, bs, "m7_ret_dom"))
    pmode = _deck_pick(("full", "full", "primary_only", "mixed"), step_idx, bs, "m7_ret_pm")
    pre_m = str(_deck_pick(("pi", "policy", "prbs"), step_idx, bs, "m7_ret_prem"))

    if dom == "hflash_linear":
        sh = str(_deck_pick(_RETENTION_SHAPES, step_idx, bs, "m7_ret_sh"))
        fam = str(_deck_pick(_RETENTION_LINEAR_FAMILIES, step_idx, bs, "m7_ret_fam"))
        quiet = (hq < 0.25) and (fam not in _NON_QUIET_FAMILIES)
        wired = hw < 0.25
        if sh == "48x20":
            bsz = min(int(cfg.batch_units), int(cfg.max_units_48))
        elif sh == "24x10":
            bsz = min(int(cfg.batch_units), int(cfg.max_units_24))
        else:
            bsz = int(cfg.batch_units)
        tkt = SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pmode, pre, pre_m, quiet, wired, max(1, bsz), e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    if dom == "hflash_mech":
        pl = str(_deck_pick(_SEARCH_MECH_PLANT_DECK, step_idx, bs, "m7_ret_mech"))
        heavy = (M5_TRAIN_MECH_NX.get(pl, 8) >= 40) or (pl in M5_TRAIN_MECH_DAE)
        bsz = max(1, int(cfg.max_units_mech) // 2) if heavy else int(cfg.max_units_mech)
        tkt = SearchTicket(
            t_id, "hflash_mech", int(step_idx), pl, "mech", None,
            None, None, None, pmode, pre, pre_m, hq < 0.20, hw < 0.25, max(1, min(int(cfg.batch_units), bsz)),
            e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    if dom == "hflash_mother" and en_mo:
        topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, step_idx, bs, "m7_ret_mother"))
        tkt = SearchTicket(
            t_id, "hflash_mother", int(step_idx), f"mother:{topo}", "mother", None,
            None, None, topo, pmode, pre, pre_m, hq < 0.15, hw < 0.25,
            max(1, min(int(cfg.batch_units), int(cfg.max_units_mother))), e_seed, w_seed, a_seed,
        )
        return tkt, bucket

    cf, cz, ct = _deck_pick(M5_COMP_COMBOS, step_idx, bs, "m7_ret_comp")
    tkt = SearchTicket(
        t_id, "hflash_comp", int(step_idx), f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None,
        int(cz), str(ct), None, pmode, pre, pre_m, hq < 0.15, hw < 0.25,
        max(1, min(int(cfg.batch_units), int(cfg.max_units_comp))), e_seed, w_seed, a_seed,
    )
    return tkt, bucket


# ==============================================================================
# Base-Anchored RLOO Advantage & DEV Evaluator
# ==============================================================================
def compute_base_contrastive_rloo_advantages(
    costs: torch.Tensor,
    alive_pre: torch.Tensor,
    G: int,
    gamma: float,
    *,
    mode: Literal["blend", "union"] = "blend",
    blend: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute discounted returns & Base-Anchored RLOO advantages for `1 + G` parallel branches.

    Branch `0` is frozen Step-0 `OmniPlan`; branches `1..G` are stochastic `M.7` branches.
    Returns `(R_all (B_u, 1+G, T), adv_m7 (B_u * G, T), stats_dict)`.
    """
    K = 1 + int(G)
    bk, T = costs.shape
    B_u = bk // K
    R = _discounted_returns(costs, gamma).reshape(B_u, K, T)
    R_base = R[:, 0:1, :]   # (B_u, 1, T)
    R_m7 = R[:, 1:, :]      # (B_u, G, T)

    a_all = alive_pre.reshape(B_u, K, T).to(device=costs.device, dtype=torch.bool)
    a_base = a_all[:, 0:1, :]
    a_m7 = a_all[:, 1:, :]
    af_all = a_all.float()
    af_base = a_base.float()
    af_m7 = a_m7.float()

    # Alive-sibling-only LOO baseline & spread at each tick `t` (never poisoned by already-dead forks)
    n_alive_m7 = af_m7.sum(dim=1, keepdim=True)
    other_m7 = (n_alive_m7 - af_m7).clamp_min(0.0)
    has_other_m7 = other_m7 > 0.5
    sum_m7_alive = (R_m7 * af_m7).sum(dim=1, keepdim=True)
    loo_m7 = (sum_m7_alive - R_m7 * af_m7) / other_m7.clamp_min(1.0)

    other_union = other_m7 + af_base
    has_other_union = other_union > 0.5

    if mode == "union":
        baseline = (sum_m7_alive - R_m7 * af_m7 + R_base * af_base) / other_union.clamp_min(1.0)
    else:
        w_b = float(blend)
        w_m7 = torch.where(has_other_m7, torch.full_like(R_m7, 1.0 - w_b), torch.zeros_like(R_m7))
        w_base = torch.where(a_base.expand_as(R_m7), torch.full_like(R_m7, w_b), torch.zeros_like(R_m7))
        w_sum = w_m7 + w_base
        fallback_peer = torch.where(has_other_m7, loo_m7, R_base)
        baseline = torch.where(
            w_sum > 1e-8,
            (w_m7 * loo_m7 + w_base * R_base) / w_sum.clamp_min(1e-8),
            fallback_peer,
        )

    raw_adv = R_m7 - baseline
    # Robust per-unit normalization across ONLY branches alive at tick `t`, clipped strictly to [-4, +4]
    n_alive_all = af_all.sum(dim=1, keepdim=True)
    mean_all = (R * af_all).sum(dim=1, keepdim=True) / n_alive_all.clamp_min(1.0)
    var_all = ((R - mean_all).square() * af_all).sum(dim=1, keepdim=True) / n_alive_all.clamp_min(1.0)
    sd = var_all.clamp_min(0.0).sqrt()
    valid_m7 = a_m7 & has_other_union & (sd > 1e-6)
    adv = torch.where(valid_m7, raw_adv / (sd + 1e-4), torch.zeros_like(raw_adv)).clamp(-4.0, 4.0)

    costs_u = costs.float().reshape(B_u, K, T)
    base_unit_cost = costs_u[:, 0, :].mean(dim=-1)          # (B_u,)
    m7_unit_cost = costs_u[:, 1:, :].mean(dim=(1, 2))       # (B_u,)
    win_vs_base_pct = float((m7_unit_cost < base_unit_cost).float().mean().item() * 100.0)
    cost_delta_vs_base = float((m7_unit_cost - base_unit_cost).mean().item())
    stats = {
        "win_vs_base_pct": win_vs_base_pct,
        "cost_delta_vs_base": cost_delta_vs_base,
        "base_op_cost": float(base_unit_cost.mean().item()),
        "m7_op_cost": float(m7_unit_cost.mean().item()),
    }
    return R, adv.reshape(B_u * int(G), T), stats


@torch.no_grad()
def run_m7_dev_eval(
    ema_policy: M7Policy,
    *,
    suites: Sequence[str] = DEV_DIAG_SUITE_ORDER,
    steps: int = 384,
    n_scale: float = 0.5,
    device: Union[str, torch.device] = "cpu",
    eval_mode: Literal["screen", "full_720"] = "screen",
) -> dict[str, Any]:
    """Evaluate EMA `M7Policy` wrapped in `AIOM7PublicController` on isolated Pure-DEV suites."""
    dev_str = torch.device(device).type if torch.device(device).type in ("cpu", "cuda", "mps") else "cpu"
    ctl = AIOM7PublicController(ema_policy.eval(), device=dev_str, units="physical")
    report = run_dev_720_diagnostic(
        ctl,
        controller_meta={
            "name": m7_model_name(ema_policy),
            "class": type(ctl).__name__,
            "arch": M7_ARCH_VERSION,
            "privileged": False,
        },
        suites=list(suites),
        steps=int(steps),
        n_scale=float(n_scale),
        device=dev_str,
        units="physical",
        calm=False,
    )
    sl, sib, ssf = {}, {}, {}

    def _fw(e: Mapping[str, Any]) -> Mapping[str, Any]:
        w, fl = e.get("windows") or {}, e.get("full_window_label")
        return w[fl] if (isinstance(fl, str) and fl in w) else next(
            (v for v in w.values() if isinstance(v, Mapping) and v.get("slot") == "full"), {}
        )

    for sn, sr in report["suites"].items():
        entries = (
            [sr["arms"][a] for a in ("real_history", "no_probe", "allow_probe") if isinstance((sr.get("arms") or {}).get(a), Mapping)]
            if (sr.get("kind") == "blind_counterfactual" or "arms" in sr)
            else [sr]
        )
        fws = [_fw(e) for e in entries]
        for dst, key in ((sl, "mean_loss"), (sib, "in_band_pct"), (ssf, "safe_pct")):
            vs = [float(f[key]) for f in fws if f.get(key) is not None]
            if vs:
                dst[sn] = sum(vs) / len(vs)

    ml = sum(sl.values()) / max(len(sl), 1)
    mib = sum(sib.values()) / max(len(sib), 1)
    msf = sum(ssf.values()) / max(len(ssf), 1)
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
        "pure_dev_only": True,
        "mode": eval_mode,
        "eval_mode": eval_mode,
        "steps": int(steps),
        "n_scale": float(n_scale),
        "bench_score": round(float(bs), 4) if bs is not None else None,
        "dev_score": round(-mll + 0.01 * mib - 2.0 * (1.0 - msf / 100.0), 6),
        "safe_pct": round(float(msf), 2),
        "mean_loss": round(float(ml), 4),
        "mean_in_band_pct": round(float(mib), 2),
        "suite_bench_scores": bench.get("suite_bench_scores"),
        "unit_scored_losses": _extract_unit_losses_payload(report),
        "hold_window_split": hold_split,
        "report": report,
    }


# ==============================================================================
# Main Trainer (`M7Trainer`)
# ==============================================================================
class M7Trainer:
    """Same-Start Base-Contrastive RLOO/PPO RL trainer for AIO M.7 (`OmniGrow`)."""

    def __init__(
        self,
        cfg: M7TrainConfig,
        *,
        ticket_sampler: Optional[Callable[[int, M7TrainConfig], tuple[SearchTicket, str]]] = None,
        batch_builder: Callable[..., Any] = build_batch_for_search_ticket,
    ) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.ac_type = "cuda" if self.device.type == "cuda" else "cpu"
        self.use_bf16 = bool(cfg.bf16) and self.device.type == "cuda"
        self.out_dir = Path(cfg.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ticket_sampler = ticket_sampler if ticket_sampler is not None else sample_m7_ticket
        self.batch_builder = batch_builder

        torch.manual_seed(int(cfg.seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(cfg.seed))

        self.m7_cfg = cfg.to_m7_config()
        self.policy = M7Policy(self.m7_cfg, freeze_base=bool(cfg.freeze_base)).to(self.device)
        if cfg.base_ckpt:
            load_base_omniplan_into_m7(self.policy, cfg.base_ckpt, prefer_ema=True)
            self.policy.to(self.device)
            self.policy.set_freeze_base(bool(cfg.freeze_base))

        self.ema_policy = copy.deepcopy(self.policy).eval()
        for p in self.ema_policy.parameters():
            p.requires_grad_(False)

        # Separate Step-0 frozen base anchor ONLY needed if base is unfrozen!
        self.frozen_base_anchor: Optional[AIOM2Net] = None
        if not bool(cfg.freeze_base):
            self._ensure_frozen_base_anchor()

        self.n_params = int(m7_param_count(self.policy))
        self.n_grow_params = int(m7_grow_param_count(self.policy))
        self.model_display_name = m7_model_name(self.policy)
        self.optimizer = self._build_optimizer()

        # Telemetry & checkpoint paths (exact `monitoring/train_status.py` schema!)
        self.config_path = self.out_dir / "config.json"
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.eval_history_path = self.out_dir / "eval_history.jsonl"
        self.train_log_path = self.out_dir / "train.log"
        self.last_ckpt_path = self.out_dir / "last.pt"
        self.actor_ckpt_path = self.out_dir / "actor.pt"
        self.best_actor_ckpt_path = self.out_dir / "best_actor.pt"
        self.best_full720_ckpt_path = self.out_dir / "best_full720.pt"
        self.best_full720_eval_path = self.out_dir / "best_full720_eval.json"

        self.completed_step: int = 0
        self.cum_sim_ticks: int = 0
        self.best_screen_score: float = -1e18
        self.best_screen_step: int = -1
        self.best_full720_score: float = -1e18
        self.best_full720_step: int = -1
        self._full_eval_done: set[int] = set()
        self._elapsed_offset_s: float = 0.0
        self._t_start: float = time.perf_counter()

    def _log(self, msg: str) -> None:
        print(msg, flush=True)
        with self.train_log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    def _ensure_frozen_base_anchor(self) -> AIOM2Net:
        if self.frozen_base_anchor is None:
            self.frozen_base_anchor = copy.deepcopy(self.policy.base).to(self.device).eval()
            for p in self.frozen_base_anchor.parameters():
                p.requires_grad_(False)
        return self.frozen_base_anchor

    def _build_optimizer(self) -> torch.optim.Optimizer:
        return build_m7_optimizer(
            self.policy,
            opt_type=self.cfg.opt_type,
            lr=float(self.cfg.lr),
            muon_lr_mult=float(self.cfg.muon_lr_mult),
            base_lr_mult=float(self.cfg.base_lr_mult),
            weight_decay=float(self.cfg.weight_decay),
        )

    def _maybe_unfreeze_base(self, step: int) -> None:
        if (
            self.cfg.unfreeze_base_after is not None
            and self.policy.freeze_base
            and int(step) > int(self.cfg.unfreeze_base_after)
        ):
            self._ensure_frozen_base_anchor()
            self.policy.set_freeze_base(False)
            self.optimizer = self._build_optimizer()
            self._log(
                f"[m7] step {step}: unfreezing base OmniPlan (base_lr_mult={self.cfg.base_lr_mult}; "
                "frozen Step-0 anchor preserved for KL & contrast)"
            )

    def _write_config_json(self) -> None:
        doc = {
            "trainer": "m7_train",
            "arch": M7_ARCH_VERSION,
            "model_name": self.model_display_name,
            "size": self.cfg.size,
            "params": int(self.n_params),
            "grow_params": int(self.n_grow_params),
            "iters": int(self.cfg.iters),
            "seed": int(self.cfg.seed),
            "m7_cfg": self.m7_cfg.to_dict(),
            "train_cfg": self.cfg.to_dict(),
        }
        write_text_atomic(self.config_path, json.dumps(_clean_metric_json(doc), indent=2, allow_nan=False) + "\n")

    def _resolve_resume_path(self) -> Optional[Path]:
        r = self.cfg.resume
        if not r:
            return None
        if str(r).upper() == "AUTO":
            return self.last_ckpt_path if self.last_ckpt_path.is_file() else None
        p = Path(r).expanduser()
        return p if p.is_file() else None

    def save_checkpoint(self, completed_step: int) -> None:
        save_m7_checkpoint(
            self.ema_policy, self.actor_ckpt_path, checkpoint_step=completed_step,
            meta={"stage": "rl_omnigrow"},
        )
        payload: dict[str, Any] = {
            "arch": M7_ARCH_VERSION,
            "step": int(completed_step),
            "m7_cfg": self.m7_cfg.to_dict(),
            "freeze_base": bool(self.policy.freeze_base),
            "policy_state_dict": {k: v.detach().cpu() for k, v in self.policy.state_dict().items()},
            "ema_state_dict": {k: v.detach().cpu() for k, v in self.ema_policy.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "cum_sim_ticks": int(self.cum_sim_ticks),
            "best_screen_score": float(self.best_screen_score),
            "best_screen_step": int(self.best_screen_step),
            "best_full720_score": float(self.best_full720_score),
            "best_full720_step": int(self.best_full720_step),
            "full_eval_done": sorted(int(x) for x in self._full_eval_done),
            "elapsed_s": float(self._elapsed_offset_s + (time.perf_counter() - self._t_start)),
        }
        if self.frozen_base_anchor is not None:
            payload["frozen_base_anchor"] = {k: v.detach().cpu() for k, v in self.frozen_base_anchor.state_dict().items()}
        save_torch_atomic(self.last_ckpt_path, payload)

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        raw = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
        self.policy.load_state_dict(raw["policy_state_dict"], strict=True)
        self.ema_policy.load_state_dict(raw["ema_state_dict"], strict=True)
        fb = bool(raw.get("freeze_base", self.cfg.freeze_base))
        self.policy.set_freeze_base(fb)
        if raw.get("frozen_base_anchor") is not None:
            anc = self._ensure_frozen_base_anchor()
            anc.load_state_dict(raw["frozen_base_anchor"], strict=True)
        elif not fb:
            self._ensure_frozen_base_anchor()
        self.optimizer = self._build_optimizer()
        if raw.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(raw["optimizer_state_dict"])
        self.completed_step = int(raw.get("step", 0))
        self.cum_sim_ticks = int(raw.get("cum_sim_ticks", 0))
        self.best_screen_score = float(raw.get("best_screen_score", -1e18))
        self.best_screen_step = int(raw.get("best_screen_step", -1))
        self.best_full720_score = float(raw.get("best_full720_score", -1e18))
        self.best_full720_step = int(raw.get("best_full720_step", -1))
        self._full_eval_done = set(int(x) for x in raw.get("full_eval_done", ()))
        self._elapsed_offset_s = float(raw.get("elapsed_s", 0.0))

    # ------------------------------------------------------------------
    # Pass 1: Same-Start Base-Contrastive Multi-Branch Rollout
    # ------------------------------------------------------------------
    @torch.no_grad()
    def collect(
        self,
        step_idx: int,
        prefetcher: Optional[SearchBatchPrefetcher] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg, dev, G, T = self.cfg, self.device, int(self.cfg.groups), int(self.cfg.episode_steps)
        K = 1 + G  # Branch 0: frozen Step-0 OmniPlan; Branches 1..G: stochastic M.7
        fp64 = dev.type == "cpu"
        was_train = self.policy.training
        self.policy.eval()

        t0 = time.perf_counter()
        tkt, bucket = self.ticket_sampler(step_idx, cfg)
        pre = int(tkt.prehistory_steps)
        tkt_b = SearchTicket(**{**asdict(tkt), "prehistory_steps": 0})
        batch, state, _ = (
            prefetcher.get(tkt_b, device=dev, steps=pre + T)
            if (prefetcher is not None and self.batch_builder is build_batch_for_search_ticket)
            else self.batch_builder(tkt_b, steps=pre + T, device=dev)
        )
        t_env_s = time.perf_counter() - t0
        t0_r = time.perf_counter()

        sim_dev = batch.device
        B_u, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
        unpaired = tkt.prior_mode == "none"
        use_nom_base = getattr(self.policy.base, "slew_coord_version", SLEW_COORD_CAPPED_V1) == SLEW_COORD_NOMINAL_V2

        obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired)
        prior_b = _build_training_prior(obs0, prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
        outer_pi_u = compute_outer_pi_sp_mask(batch, device=dev)

        gen = torch.Generator(device="cpu").manual_seed(
            ((int(cfg.seed) * 1000003) ^ (int(step_idx) * 104729) ^ 0x4D37524C) & 0x7FFFFFFF
        )
        gauge = sample_gauge_aug(
            B_u, C, M,
            prob=(float(cfg.gauge_aug_prob) if cfg.gauge_invariance_aug else 0.0),
            seed=((int(cfg.seed) * 1000003) ^ (int(step_idx) * 31337) ^ 0x4D374741),
            device=dev,
        )
        pi_int = torch.zeros((B_u, M), device=dev, dtype=torch.float32)

        obs_tr: Optional[M7ObsTracker] = None
        pol_st: Optional[M7State] = None
        anc_base_st = None
        use_sep_anc = self.frozen_base_anchor is not None
        pre_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _M7_SEQ_KEYS}
        pair_is_signed = False

        # 1. Prehistory ticks `0 .. pre - 1` under incumbent / frozen-base handover
        for k in range(pre):
            obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
            obs_k_m = _mask_obs_by_prior(obs_k, prior_b, tkt.prior_mode)
            obs_k_aug = apply_gauge_to_obs(obs_k_m, gauge)
            sin_k, obs_tr = extract_m7_step_features(
                obs_k_aug, obs_tr, units="normalized",
                use_nominal_slew_base=use_nom_base,
                use_nominal_slew_grow=self.m7_cfg.use_nominal_slew_grow,
                device=dev,
            )
            pair_is_signed = bool(sin_k["pair_is_signed"])
            for k_nm in _M7_SEQ_KEYS:
                pre_buf[k_nm].append(sin_k[k_nm])
            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                op = self.policy.forward_step(
                    sin_k["cv_f_base"], sin_k["mv_f_base"], sin_k["pair_base"],
                    sin_k["cv_f_rich"], sin_k["mv_f_rich"], sin_k["pair_prior"],
                    sin_k["cv_mask"], sin_k["mv_mask"], sin_k["s_sign"], sin_k["dual_mv"],
                    pol_st, pair_is_signed=pair_is_signed,
                )
                if use_sep_anc:
                    assert self.frozen_base_anchor is not None
                    mu_anc_p, _, _, _, _, anc_base_st = self.frozen_base_anchor.forward_step(
                        sin_k["cv_f_base"], sin_k["mv_f_base"], sin_k["pair_base"],
                        sin_k["cv_mask"], sin_k["mv_mask"], anc_base_st,
                        dual_mv=sin_k["dual_mv"], pair_is_signed=pair_is_signed,
                        canonical_sign=sin_k["s_sign"],
                    )
                else:
                    mu_anc_p = op["mu_base_phys"]
            pol_st = op["state"]

            if tkt.prehistory_mode in ("prbs", "pi", "confounded_pi", "random"):
                a_ext, pi_int = _incumbent_prehistory_action(
                    obs_k, mode=tkt.prehistory_mode, k=k, b=B_u, m=M, gen=gen, pi_int=pi_int, device=dev
                )
                a_raw = sim_action_to_gauge(a_ext, gauge)
            else:
                a_raw = (torch.tanh(mu_anc_p.float()) * sin_k["mv_mask"].float() * sin_k["s_sign"].float()).clamp(-1.0, 1.0)
            _, clip_k = compute_public_write_auth_and_clip(
                (obs_k_aug if gauge is not None else obs_k), a_raw, device=dev, unbatched=False, use_fp64=fp64
            )
            alive_k = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            exec_k_g = clip_k * alive_k
            exec_k = (gauge_action_to_sim(exec_k_g, gauge) * alive_k) if gauge is not None else exec_k_g
            obs_tr = obs_tr.with_prev_act(exec_k_g)
            state, _ = hflash_step(
                batch, state, exec_k.to(sim_dev, batch.dtype), k,
                guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True,
            )

        # 2. Clone exact handover state into `1 + G` parallel CRN branches
        rep_idx = torch.arange(B_u, device=sim_dev, dtype=torch.long).repeat_interleave(K)
        batch_k = batch.select_units(rep_idx)
        state_k = state.select_units(rep_idx)
        pol_st_k = M7Policy.clone_expand_state(pol_st, K) if pol_st is not None else None
        obs_tr_k = obs_tr.repeat_interleave(K) if obs_tr is not None else None
        prior_k = prior_b.repeat_interleave(K, dim=0)
        gauge_k = gauge.repeat_interleave(K) if gauge is not None else None

        bk = B_u * K
        is_base_k = (torch.arange(bk, device=dev) % K) == 0
        m7_branch_idx = torch.arange(bk, device=dev)[~is_base_k]  # exact (B_u * G,) indices of M.7 branches

        eps_all = torch.randn((T, bk, M), generator=gen, dtype=torch.float32).to(dev)
        h_buf_m7: dict[str, list[torch.Tensor]] = {k: [] for k in _M7_SEQ_KEYS}
        ur_l, lp_l, am_l, al_m7_l = [], [], [], []
        c_all_l, al_all_l = [], []
        trip_k = torch.zeros(bk, device=dev, dtype=torch.bool)
        std_sum = 0.0
        dmu_abs_sum = 0.0

        # 3. Roll out `T` parallel steps across all `(1 + G) * B_u` branches
        for t_i in range(T):
            k_abs = pre + t_i
            obs_t = hflash_observe(batch_k, state_k, k_abs, units="normalized", unpaired=unpaired)
            obs_t_m = _mask_obs_by_prior(obs_t, prior_k, tkt.prior_mode)
            obs_t_aug = apply_gauge_to_obs(obs_t_m, gauge_k)
            sin_t, obs_tr_k = extract_m7_step_features(
                obs_t_aug, obs_tr_k, units="normalized",
                use_nominal_slew_base=use_nom_base,
                use_nominal_slew_grow=self.m7_cfg.use_nominal_slew_grow,
                device=dev,
            )
            pair_is_signed = bool(sin_t["pair_is_signed"])
            mm, s_sign = sin_t["mv_mask"], sin_t["s_sign"]
            alive_pre = (~(state_k.fail | state_k.tripped)).to(device=dev, dtype=torch.bool)

            with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                ot = self.policy.forward_step(
                    sin_t["cv_f_base"], sin_t["mv_f_base"], sin_t["pair_base"],
                    sin_t["cv_f_rich"], sin_t["mv_f_rich"], sin_t["pair_prior"],
                    sin_t["cv_mask"], mm, s_sign, sin_t["dual_mv"],
                    pol_st_k, pair_is_signed=pair_is_signed,
                )
                if use_sep_anc:
                    assert self.frozen_base_anchor is not None
                    b0_idx = torch.arange(0, bk, K, device=dev, dtype=torch.long)
                    mu_b0, _, _, _, _, anc_base_st = self.frozen_base_anchor.forward_step(
                        sin_t["cv_f_base"][b0_idx], sin_t["mv_f_base"][b0_idx], sin_t["pair_base"][b0_idx],
                        sin_t["cv_mask"][b0_idx], mm[b0_idx], anc_base_st,
                        dual_mv=sin_t["dual_mv"][b0_idx], pair_is_signed=pair_is_signed,
                        canonical_sign=s_sign[b0_idx],
                    )
                    mu_base_k = ot["mu_base_phys"].float().clone()
                    mu_base_k[b0_idx] = mu_b0.float()
                else:
                    mu_base_k = ot["mu_base_phys"].float()
            pol_st_k = ot["state"]

            mu_m7_k = ot["mu_phys"].float()
            sig_k = _m7_explore_std(ot["log_std_phys"], cfg.min_explore_std, cfg.max_explore_std)
            std_sum += float(sig_k[m7_branch_idx].mean().item())
            dmu_abs_sum += float((mu_m7_k[m7_branch_idx] - ot["mu_base_phys"].float()[m7_branch_idx]).abs().mean().item())

            u_stoch = (mu_m7_k + sig_k * eps_all[t_i]).clamp(-6.0, 6.0)
            # Branch 0: deterministic frozen Step-0 OmniPlan (`delta_mu = 0`); Branches 1..G: stochastic M.7
            u_raw_k = torch.where(is_base_k[:, None], mu_base_k.clamp(-6.0, 6.0), u_stoch)
            a_pub_k = (torch.tanh(u_raw_k) * mm.float() * s_sign.float()).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)

            auth_t, clip_t = compute_public_write_auth_and_clip(
                (obs_t_aug if gauge_k is not None else obs_t), a_pub_k, device=dev, unbatched=False, use_fp64=fp64
            )
            act_m_k = auth_t & (mm > 0.5) & alive_pre[:, None]

            # Record Pass-2 training tensors STRICTLY for M.7 branches `1..G`
            for k_nm in _M7_SEQ_KEYS:
                h_buf_m7[k_nm].append(sin_t[k_nm][m7_branch_idx])
            u_m7 = u_stoch[m7_branch_idx]
            mu_m7 = mu_m7_k[m7_branch_idx]
            sig_m7 = sig_k[m7_branch_idx]
            am_m7 = act_m_k[m7_branch_idx]
            am_m7_f = am_m7.float()
            lp_old_m7 = (_squashed_gaussian_log_prob(u_m7, mu_m7, sig_m7) * am_m7_f).sum(dim=-1) / am_m7_f.sum(dim=-1).clamp_min(1.0)
            ur_l.append(u_m7)
            lp_l.append(lp_old_m7)
            am_l.append(am_m7)
            al_m7_l.append(alive_pre[m7_branch_idx])

            exec_t_g = clip_t * alive_pre[:, None].float()
            exec_t = (gauge_action_to_sim(exec_t_g, gauge_k) * alive_pre[:, None].float()) if gauge_k is not None else exec_t_g
            obs_tr_k = obs_tr_k.with_prev_act(exec_t_g)
            state_k, os_t = hflash_step(
                batch_k, state_k, exec_t.to(sim_dev, batch.dtype), k_abs,
                guard_mode=cfg.guard_mode, calm=bool(tkt.quiet), unpermute=True,
            )
            ct, evt = _step_cost(os_t, dev, extra_dead=~alive_pre)
            trip_k = trip_k | evt
            c_all_l.append(ct)
            al_all_l.append(alive_pre)

        costs_all = torch.stack(c_all_l, dim=1)       # (B_u * (1+G), T)
        alive_all = torch.stack(al_all_l, dim=1)      # (B_u * (1+G), T)
        _, adv_m7, cmp_stats = compute_base_contrastive_rloo_advantages(
            costs_all, alive_all, G, float(cfg.gamma),
            mode=cfg.base_adv_mode, blend=float(cfg.base_adv_blend),
        )
        alive_m7 = torch.stack(al_m7_l, dim=1)
        act_m7 = torch.stack(am_l, dim=1)
        outer_pi_m7 = outer_pi_u.repeat_interleave(G, dim=0)
        v_adv = adv_m7[alive_m7]

        rollout: dict[str, Any] = {
            "B_u": B_u,
            "G": G,
            "pre": pre,
            "pair_is_signed": bool(pair_is_signed),
            "quiet": bool(tkt.quiet),
            "outer_pi_m7": outer_pi_m7.detach().cpu(),
            "prefix": ({k: torch.stack(v, dim=1).detach().cpu() for k, v in pre_buf.items()} if pre > 0 else None),
            **{k: torch.stack(v, dim=1).detach().cpu() for k, v in h_buf_m7.items()},
            "u_raw": torch.stack(ur_l, dim=1).detach().cpu(),
            "lp_old": torch.stack(lp_l, dim=1).detach().cpu(),
            "act_mask": act_m7.detach().cpu(),
            "alive_pre": alive_m7.detach().cpu(),
            "adv": adv_m7.detach().cpu(),
        }
        if was_train:
            self.policy.train()

        trip_u = trip_k.reshape(B_u, K)
        return rollout, {
            "bucket": bucket,
            "domain": str(tkt.domain),
            "family": str(tkt.family),
            "shape": str(tkt.shape),
            "prior_mode": str(tkt.prior_mode),
            "wired": bool(tkt.use_work_order),
            "quiet": bool(tkt.quiet),
            "gauge_active": bool(gauge is not None),
            "op_cost": cmp_stats["m7_op_cost"],
            "base_op_cost": cmp_stats["base_op_cost"],
            "win_vs_base_pct": cmp_stats["win_vs_base_pct"],
            "cost_delta_vs_base": cmp_stats["cost_delta_vs_base"],
            "trip_rate": float(trip_u[:, 1:].float().mean().item()),
            "base_trip_rate": float(trip_u[:, 0].float().mean().item()),
            "adv_std": float(v_adv.std().item()) if v_adv.numel() > 1 else 0.0,
            "mean_std": std_sum / float(max(1, T)),
            "delta_mu_abs": dmu_abs_sum / float(max(1, T)),
            "sim_ticks": int(B_u * pre + bk * T),
            "t_env_s": float(t_env_s),
            "t_rollout_s": float(time.perf_counter() - t0_r),
        }

    # ------------------------------------------------------------------
    # Pass 2: Chunked Micro-Batch PPO + Frozen-Base KL Trust Region
    # ------------------------------------------------------------------
    def _resolve_micro_batch(self, C: int, M: int, bg_m7: int) -> int:
        if C >= 40 or (C + M) >= 60:
            mb = int(self.cfg.update_micro_batch_48)
        elif C >= 20 or (C + M) >= 32:
            mb = int(self.cfg.update_micro_batch_24)
        else:
            mb = int(self.cfg.update_micro_batch)
        return max(1, min(int(bg_m7), mb))

    def update(self, rollout: dict[str, Any], lr_now: float) -> dict[str, Any]:
        cfg, dev = self.cfg, self.device
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr_now) * float(pg.get("lr_mult", 1.0))

        t0 = time.perf_counter()
        B_u, G, pre = int(rollout["B_u"]), int(rollout["G"]), int(rollout["pre"])
        pair_is_signed = bool(rollout["pair_is_signed"])
        is_quiet = bool(rollout["quiet"])
        prefix = rollout["prefix"]
        bg_m7 = B_u * G
        T = int(rollout["cv_f_base"].shape[1])
        C = int(rollout["cv_f_base"].shape[2])
        M = int(rollout["mv_f_base"].shape[2])

        mb = self._resolve_micro_batch(C, M, bg_m7)
        use_gc = bool(cfg.grad_ckpt) and ((C + M) >= int(cfg.grad_ckpt_min_nodes))
        base_gc = "half" if (use_gc and not self.policy.freeze_base) else False

        am_all = rollout["act_mask"]
        al_all = rollout["alive_pre"]
        valid_step_all = al_all & am_all.any(dim=-1)
        total_vs = valid_step_all.float().sum()
        has_vs = float(total_vs.item()) > 0.5
        vs_denom = total_vs.clamp_min(1.0).to(dev)
        am_denom = am_all.float().sum().clamp_min(1.0).to(dev)
        outer_pi_raw = rollout["outer_pi_m7"]

        self.policy.train()
        n_ep = max(1, int(cfg.ppo_epochs))
        ppo_a = kl_a = res_a = rail_a = ent_a = tot_a = gn_a = 0.0
        mu_abs_max = dmu_abs_max = 0.0
        use_sep_anc = self.frozen_base_anchor is not None

        for _ in range(n_ep):
            self.optimizer.zero_grad(set_to_none=True)
            any_g = False
            ep_ppo = ep_kl = ep_res = ep_rail = ep_ent = ep_tot = 0.0

            for b0 in range(0, bg_m7, mb):
                b1 = min(bg_m7, b0 + mb)
                sl = slice(b0, b1)
                if pre > 0 and prefix is not None:
                    u_idx = torch.arange(b0, b1, dtype=torch.long) // G
                    full_in = tuple(
                        torch.cat((prefix[k][u_idx], rollout[k][sl]), dim=1).to(dev, non_blocking=True)
                        for k in _M7_SEQ_KEYS
                    )
                else:
                    full_in = tuple(rollout[k][sl].to(dev, non_blocking=True) for k in _M7_SEQ_KEYS)

                u_r = rollout["u_raw"][sl].to(dev, non_blocking=True)
                lp_o = rollout["lp_old"][sl].to(dev, non_blocking=True)
                am = am_all[sl].to(dev, non_blocking=True)
                al = al_all[sl].to(dev, non_blocking=True)
                adv = rollout["adv"][sl].to(dev, non_blocking=True)
                outer_pi_sl = outer_pi_raw[sl].to(dev, non_blocking=True)

                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out = self.policy.forward_seq(
                        *full_in,
                        pair_is_signed=pair_is_signed,
                        grad_ckpt=use_gc,
                        base_grad_ckpt=base_gc,
                    )
                    if use_sep_anc:
                        assert self.frozen_base_anchor is not None
                        with torch.no_grad():
                            mu_a_f, ls_a_f, _, _, _, _ = self.frozen_base_anchor.forward_seq(
                                full_in[0], full_in[1], full_in[2], full_in[6], full_in[7],
                                dual_mv=full_in[9], pair_is_signed=pair_is_signed, canonical_sign=full_in[8],
                            )
                        mu_base = mu_a_f[:, pre:].float()
                        ls_base = ls_a_f[:, pre:].float()
                    else:
                        mu_base = out["mu_base_phys"][:, pre:].float().detach()
                        ls_base = out["log_std_base_phys"][:, pre:].float().detach()

                mu = out["mu_phys"][:, pre:].float()
                ls = out["log_std_phys"][:, pre:].float()
                sig = _m7_explore_std(ls, cfg.min_explore_std, cfg.max_explore_std)
                sig_base = _m7_explore_std(ls_base, cfg.min_explore_std, cfg.max_explore_std)
                delta_mu = mu - mu_base

                if mu.numel() > 0:
                    mu_abs_max = max(mu_abs_max, float(mu.detach().abs().max().item()))
                    dmu_abs_max = max(dmu_abs_max, float(delta_mu.detach().abs().max().item()))

                am_f = am.float()
                vs = (al & am.any(dim=-1)).float()

                lp_n = (_squashed_gaussian_log_prob(u_r, mu, sig) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                ratio = torch.exp((lp_n - lp_o).clamp(-10.0, 10.0))
                ce = float(cfg.clip_eps)
                if has_vs:
                    l_ppo = -(torch.minimum(ratio * adv, ratio.clamp(1.0 - ce, 1.0 + ce) * adv) * vs).sum() / vs_denom
                else:
                    l_ppo = torch.zeros((), device=dev, dtype=torch.float32)

                # Regime-aware Frozen-Base KL trust region
                kl_raw = _gaussian_kl(mu, sig, mu_base, sig_base)
                kl_w = am_f
                if is_quiet:
                    kl_w = kl_w * float(cfg.kl_quiet_mult)
                elif float(cfg.kl_quiet_mult) != 1.0:
                    kl_w = kl_w * torch.where(mu_base.abs() < 0.02, float(cfg.kl_quiet_mult), 1.0)
                if float(cfg.kl_outer_pi_mult) != 1.0:
                    kl_w = kl_w * torch.where(outer_pi_sl[:, None, :], float(cfg.kl_outer_pi_mult), 1.0)
                l_kl = (kl_raw * kl_w).sum() / am_denom

                l_res = (delta_mu.square() * am_f).sum() / am_denom
                l_rail = (F.relu(mu.abs() - float(cfg.rail_thresh)).square() * am_f).sum() / am_denom
                l_ent = ((0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sig.clamp_min(1e-6))) * am_f).sum() / am_denom

                loss_mb = (
                    l_ppo
                    + float(cfg.kl_base_coef) * l_kl
                    + float(cfg.res_l2_coef) * l_res
                    + float(cfg.rail_coef) * l_rail
                    - float(cfg.ent_coef) * l_ent
                )
                if loss_mb.requires_grad and (float(vs.sum().item()) > 0.5 or float(am_f.sum().item()) > 0.5):
                    loss_mb.backward()
                    any_g = True

                ep_ppo += float(l_ppo.detach().item())
                ep_kl += float(l_kl.detach().item())
                ep_res += float(l_res.detach().item())
                ep_rail += float(l_rail.detach().item())
                ep_ent += float(l_ent.detach().item())
                ep_tot += float(loss_mb.detach().item())

            gn = 0.0
            if any_g:
                gn = _clip_m6_grads(self.optimizer, float(cfg.grad_clip))
                if math.isfinite(gn) and gn > 0.0 and math.isfinite(ep_tot):
                    self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            ppo_a += ep_ppo
            kl_a += ep_kl
            res_a += ep_res
            rail_a += ep_rail
            ent_a += ep_ent
            tot_a += ep_tot
            gn_a += gn

        _update_ema_m7(self.ema_policy, self.policy, float(cfg.ema_tau))
        d = float(n_ep)
        return {
            "loss_total": tot_a / d,
            "loss_ppo": ppo_a / d,
            "kl_base": kl_a / d,
            "kl_ema": kl_a / d,
            "loss_res": res_a / d,
            "loss_rail": rail_a / d,
            "entropy": ent_a / d,
            "mu_abs_max": float(mu_abs_max),
            "delta_mu_abs_max": float(dmu_abs_max),
            "grad_norm": gn_a / d,
            "t_update_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------
    # Pure-DEV Evaluation & Training Loop
    # ------------------------------------------------------------------
    def run_eval(self, completed_step: int, *, full_720: bool) -> tuple[dict[str, Any], float]:
        cfg = self.cfg
        mode_e: Literal["screen", "full_720"] = "full_720" if full_720 else "screen"
        steps_e = int(cfg.full_eval_horizon) if full_720 else int(cfg.eval_steps)
        n_scale_e = float(cfg.full_eval_n_scale) if full_720 else float(cfg.eval_n_scale)

        t0 = time.perf_counter()
        res = run_m7_dev_eval(
            self.ema_policy, suites=cfg.eval_suites, steps=steps_e,
            n_scale=n_scale_e, device=self.device, eval_mode=mode_e,
        )
        t_eval_s = time.perf_counter() - t0
        full_rep, split_sum = res.pop("report", None), res.pop("hold_window_split", None)
        split_line = (
            format_hold_window_split_line(split_sum, prefix=f"[m7 step {completed_step}] ")
            if (full_720 and isinstance(split_sum, Mapping))
            else None
        )
        bs = res.get("bench_score")
        eff = float(bs) if (bs is not None and math.isfinite(float(bs))) else float(res["dev_score"])
        bs_s = f"{float(bs):.2f}" if bs is not None else "n/a"

        if full_720:
            self._full_eval_done.add(int(completed_step))
            if isinstance(full_rep, Mapping):
                write_text_atomic(
                    self.out_dir / f"eval_full_720_step{completed_step}.json",
                    json.dumps(
                        _clean_metric_json({
                            "step": int(completed_step), "dev_eval": res,
                            "hold_window_split": split_sum, "report": full_rep,
                        }),
                        indent=2, allow_nan=False,
                    ) + "\n",
                )
            if eff > self.best_full720_score:
                self.best_full720_score, self.best_full720_step = eff, int(completed_step)
                meta = {"eval_mode": "full_720", "bench_score": eff}
                save_m7_checkpoint(self.ema_policy, self.best_full720_ckpt_path, checkpoint_step=completed_step, meta=meta)
                save_m7_checkpoint(self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
                write_text_atomic(
                    self.best_full720_eval_path,
                    json.dumps(
                        _clean_metric_json({
                            "step": int(completed_step), "mode": "full_720", "eval_mode": "full_720",
                            "bench_score": bs, "safe_pct": res["safe_pct"],
                            "mean_loss": res["mean_loss"], "mean_in_band_pct": res["mean_in_band_pct"],
                            "unit_scored_losses": res.get("unit_scored_losses"),
                            "dev_eval": res, "hold_window_split": split_sum,
                        }),
                        indent=2, allow_nan=False,
                    ) + "\n",
                )
            self._log(
                f"[m7 dev-full720 @ step {completed_step}] score={bs_s}/100 safe={res['safe_pct']:.1f}% "
                f"(loss={res['mean_loss']:.3f}, ib={res['mean_in_band_pct']:.1f}%)"
            )
            if split_line:
                self._log(split_line)
        else:
            if eff > self.best_screen_score:
                self.best_screen_score, self.best_screen_step = eff, int(completed_step)
                if self.best_full720_step < 0:
                    save_m7_checkpoint(
                        self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step,
                        meta={"eval_mode": "screen", "bench_score": eff},
                    )
            self._log(
                f"[m7 dev-screen @ step {completed_step}] score={bs_s}/100 safe={res['safe_pct']:.1f}% "
                f"(loss={res['mean_loss']:.3f})"
            )

        ev_row = {
            "step": int(completed_step),
            "mode": mode_e,
            "eval_mode": mode_e,
            "steps": int(steps_e),
            "n_scale": float(n_scale_e),
            "bench_score": bs,
            "dev_score": res["dev_score"],
            "safe_pct": res["safe_pct"],
            "mean_loss": res["mean_loss"],
            "mean_in_band_pct": res["mean_in_band_pct"],
            "unit_scored_losses": res.get("unit_scored_losses"),
            "hold_window_split_line": split_line,
            "t_eval_s": round(t_eval_s, 3),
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
            self._log(f"[m7] resumed from {r_path} at step {self.completed_step}")

        self._log(
            f"[m7] {self.model_display_name} (size={cfg.size}, total={self.n_params:,}, "
            f"grow={self.n_grow_params:,}, freeze_base={self.policy.freeze_base}, device={self.device})"
        )

        # Optional Step-0 sanity eval (verifies exact OmniPlan baseline before Step 1!)
        if bool(cfg.eval_step0) and self.completed_step == 0:
            self.run_eval(0, full_720=False)
            self.run_eval(0, full_720=True)

        tot = int(cfg.iters)
        target_end = min(tot, int(cfg.stop_after)) if cfg.stop_after is not None else tot
        full_set = set(int(s) for s in cfg.full_eval_steps)
        prefetcher = (
            SearchBatchPrefetcher(
                workers=int(cfg.env_workers),
                max_prefetch=int(cfg.env_prefetch),
                steps=int(cfg.episode_steps) + max(cfg.prehistory_choices),
            )
            if (int(cfg.env_workers) > 0 and self.batch_builder is build_batch_for_search_ticket)
            else None
        )

        self._t_start = time.perf_counter()
        last_row: dict[str, Any] = {}
        try:
            for step in range(self.completed_step + 1, target_end + 1):
                self._maybe_unfreeze_base(step)
                if prefetcher is not None:
                    for look in range(1, min(int(cfg.env_prefetch), 4) + 1):
                        nxt = step + look
                        if nxt > target_end:
                            break
                        tk_n, _ = self.ticket_sampler(nxt - 1, cfg)
                        prefetcher.submit(
                            SearchTicket(**{**asdict(tk_n), "prehistory_steps": 0}),
                            steps=int(tk_n.prehistory_steps) + int(cfg.episode_steps),
                        )

                ts0 = time.perf_counter()
                lr = m7_lr_at(step, tot, float(cfg.lr), int(cfg.lr_warmup_steps), float(cfg.lr_min_ratio))
                rollout, cs = self.collect(step - 1, prefetcher=prefetcher)
                self.cum_sim_ticks += int(cs["sim_ticks"])
                us = self.update(rollout, lr)

                row: dict[str, Any] = {
                    "step": step,
                    "iter": step,
                    "phase": "omnigrow_rl",
                    "elapsed_s": round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2),
                    "ts": round(time.time(), 3),
                    "step_timers": {
                        "t_env_s": round(cs["t_env_s"], 4),
                        "t_rollout_s": round(cs["t_rollout_s"], 4),
                        "t_update_s": round(us["t_update_s"], 4),
                        "t_eval_s": 0.0,
                    },
                    "bucket": cs["bucket"],
                    "domain": cs["domain"],
                    "family": cs["family"],
                    "shape": cs["shape"],
                    "prior_mode": cs["prior_mode"],
                    "wired": cs["wired"],
                    "quiet": cs["quiet"],
                    "gauge_active": cs["gauge_active"],
                    "op_cost": cs["op_cost"],
                    "base_op_cost": cs["base_op_cost"],
                    "win_vs_base_pct": cs["win_vs_base_pct"],
                    "cost_delta_vs_base": cs["cost_delta_vs_base"],
                    "trip_rate": cs["trip_rate"],
                    "base_trip_rate": cs["base_trip_rate"],
                    "adv_std": cs["adv_std"],
                    "mean_std": cs["mean_std"],
                    "delta_mu_abs": cs["delta_mu_abs"],
                    "delta_mu_abs_max": us["delta_mu_abs_max"],
                    "mu_abs_max": us["mu_abs_max"],
                    "loss_total": us["loss_total"],
                    "loss_ppo": us["loss_ppo"],
                    "kl_base": us["kl_base"],
                    "kl_ema": us["kl_ema"],
                    "loss_res": us["loss_res"],
                    "loss_rail": us["loss_rail"],
                    "entropy": us["entropy"],
                    "grad_norm": us["grad_norm"],
                    "lr": lr,
                    "freeze_base": bool(self.policy.freeze_base),
                    "cum_sim_ticks": int(self.cum_sim_ticks),
                }
                self._log(
                    f"[m7 step={step}/{tot}] {cs['bucket']}:{cs['domain']}({cs['family']},{cs['shape']}) "
                    f"m7={cs['op_cost']:.2f} base={cs['base_op_cost']:.2f} "
                    f"win={cs['win_vs_base_pct']:.1f}% dcost={cs['cost_delta_vs_base']:+.3f} "
                    f"trip={cs['trip_rate']:.3f} ppo={us['loss_ppo']:.4f} kl={us['kl_base']:.4f} "
                    f"dmu={us['delta_mu_abs_max']:.3f} gn={us['grad_norm']:.2f} "
                    f"ticks={self.cum_sim_ticks / 1e6:.2f}M t={time.perf_counter() - ts0:.1f}s"
                )

                self.completed_step = step
                if (int(cfg.save_every) > 0 and step % int(cfg.save_every) == 0) or step == target_end or step in full_set:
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

        return {
            "completed_step": int(self.completed_step),
            "model_name": self.model_display_name,
            "params": int(self.n_params),
            "grow_params": int(self.n_grow_params),
            "best_screen_score": (float(self.best_screen_score) if self.best_screen_step >= 0 else None),
            "best_screen_step": int(self.best_screen_step),
            "best_full720_score": (float(self.best_full720_score) if self.best_full720_step >= 0 else None),
            "best_full720_step": int(self.best_full720_step),
            "last_metrics": last_row,
        }


__all__ = [
    "M7TrainConfig",
    "M7Trainer",
    "build_m7_optimizer",
    "compute_base_contrastive_rloo_advantages",
    "m7_lr_at",
    "run_m7_dev_eval",
    "sample_m7_ticket",
]
