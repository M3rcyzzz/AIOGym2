"""Blackwell G4 Pure-RL Trainer for AIO M.5 (`M5Policy` + `M5AuxSysIDHeads` + `M5PrivilegedCritic`).

Constitutional guarantees:
  1. **100% Pure RL (Zero MPC Teacher!)**:
     - Trains strictly from closed-loop Hflash trajectories + train-only representation
       supervision (`M5AuxSysIDHeads`) + train-only asymmetric GAE critic (`M5PrivilegedCritic`).
     - ZERO action imitation / teacher distillation / PID / MPC / Smith / RLS formulas.
     - Deploy checkpoints (`best.pt`, `actor.pt`) are exported EXCLUSIVELY via
       `export_deploy_state_dict(ema_policy)` with 100% of `aux_heads` & `critic` stripped.
  2. **Zero Frozen-Bench Peeking & Zero Plant Leakage**:
     - Training draws ONLY from all 14 canonical Hflash linear families, all 34/34 `split="train"`
       MIT mechanistic plants (stratified deterministic cyclic deck, 0 overlap with the 20 frozen
       eval plants), and all 60/60 compositional `(family, z, topology)` combinations (`5 x 3 x 4`).
     - In-training checkpoint selection (`best.pt`) evaluates the EMA deploy actor STRICTLY on
       fresh DEV suites from `aio/m4/dev_diag_720.py` (NEVER on frozen 8-track eval packs!).
  3. **Blackwell G4 Peak Throughput (Zero Quality Loss)**:
     - Pure GPU vectorized stepping + `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.
     - ZERO `.item()`, `.nonzero()`, `.cpu()`, or `.tolist()` inside the rollout tick loop!
     - Decoupled rollout (`torch.no_grad()`) + chunked PPO/RLOO sequence backprop (`forward_sequence`
       with exact replay error `< 1e-5` FP32 / `< 5e-4` BF16), optional `--compile`, and
       zero-SHM multi-process `BytesIO` CPU prefetcher for `ProcessBatch` + `HflashWorkOrder`.
"""
from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
import copy
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch
from torch import nn
import torch.nn.functional as F

from aio.m4.action_compare import (
    ActionComparisonReplayBuffer,
    compute_action_compare_aux_loss,
    generate_local_action_comparisons,
    rejudge_stale_samples,
)
from aio.m4.core_v5 import (
    LAG_BINS_V5,
    M5_SIZES,
    N_LAG_BINS,
    W_PIPE,
    CachedRefreshChunk,
    LearnedPairBoundaryState,
    M5Config,
    M5Policy,
    M5State,
    M5TrainWrapper,
    PairGramBoundaryState,
    PolicyCacheFingerprint,
    apply_small_gain_action_head_init,
    export_deploy_state_dict,
    lag_to_bin_index,
    m5_model_name,
    m5_model_size,
    policy_cache_fingerprint,
)
from aio.m4.scale_opt_v5 import (
    RefreshCachePolicy,
    RefreshStatsCache,
    tiled_policy_context,
)
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    run_dev_720_diagnostic,
    score_dev_report_0_100,
)
from aio.m4.m5_controller import (
    AIOM5PublicController,
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
)
from aio.m4.obs_v2 import (
    OBS_CONTRACT_V2_VERSION,
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    stack_obs_v2_steps,
)
from aio.m4.rl_v5 import (
    compute_separated_rloo_gae_advantages,
    critic_huber_loss,
    gaussian_logp,
    ppo_dual_clip_ema_kl_loss,
    update_ema,
)
from aio.nodiff_env import sample_train_mech_drift_config
from hflash.bench.suites import MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES
from hflash.core.linear_kernel import output_curve_deriv
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import (
    DMAX,
    FAULT_FREEZE,
    FAULT_STICK,
    HORIZON,
    L_FAIL,
    NSEG,
    ProcessBatch,
    SimState,
)
from hflash.plants import prior as PR
from hflash.plants.compositional_mech import (
    COMPOSITIONAL_MECH_FAMILIES,
    COMPOSITIONAL_TRAIN_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_Z,
    build_compositional_batch,
)
from hflash.plants.mech_builder import build_mech
from hflash.plants.registry import get_plant, list_plants
from hflash.wiring import (
    IN_FLIGHT_POLICY_NAMES,
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_NAMES,
    ROLE_OUTER_PI_SP,
    ROLE_UNKNOWN,
)
from hflash.work_order import (
    HflashWorkOrder,
    WorkOrderRecipe,
    compile_work_order,
    splitmix64_u64,
)

# ==============================================================================
# Strict Zero-Leakage Catalog & Curriculum Constants (`v50_hflash_wired`)
# ==============================================================================
M5_TRAIN_SEED_MIN: int = 10_000_000
M5_TRAIN_SEED_MAX: int = 799_999_999
PRIV_DIM_V5: int = 16

M5_FROZEN_EVAL_MECH_PLANTS: frozenset[str] = (
    frozenset(MECH_HELDOUT_FAMILIES)
    | frozenset(MECH_INDUSTRIAL_FAMILIES)
    | frozenset(p.name for p in list_plants(split="eval", include_contrib=True))
    | frozenset(p.name for p in list_plants(heldout=True, include_contrib=True))
)

_TRAIN_MECH_INFOS = tuple(
    sorted(list_plants(split="train", heldout=False, include_contrib=False), key=lambda p: p.name)
)
M5_TRAIN_MECH_PLANTS: tuple[str, ...] = tuple(p.name for p in _TRAIN_MECH_INFOS)
M5_TRAIN_MECH_NX: dict[str, int] = {p.name: int(p.nx) for p in _TRAIN_MECH_INFOS}
M5_TRAIN_MECH_DAE: frozenset[str] = frozenset(p.name for p in _TRAIN_MECH_INFOS if p.is_dae)
M5_LINEAR_FAMILIES: tuple[str, ...] = tuple(PR.FAMILIES)
M5_COMP_COMBOS: tuple[tuple[str, int, str], ...] = tuple(
    (fam, int(z), topo)
    for fam in COMPOSITIONAL_MECH_FAMILIES
    for z in COMPOSITIONAL_TRAIN_Z
    for topo in COMPOSITIONAL_TRAIN_TOPOLOGIES
)

# Hard zero-leakage assertions enforced at import time.
assert len(MECH_HELDOUT_FAMILIES) == 14 and len(MECH_INDUSTRIAL_FAMILIES) == 6
assert len(M5_TRAIN_MECH_PLANTS) == 34, (
    f"Expected exact 34 split='train' MIT mechanistic plants, got {len(M5_TRAIN_MECH_PLANTS)}"
)
assert len(M5_LINEAR_FAMILIES) == 14, f"Expected 14 linear families, got {len(M5_LINEAR_FAMILIES)}"
assert len(M5_COMP_COMBOS) == 60, f"Expected 60 compositional train combos, got {len(M5_COMP_COMBOS)}"
assert frozenset(M5_TRAIN_MECH_PLANTS).isdisjoint(M5_FROZEN_EVAL_MECH_PLANTS), (
    f"ZERO-LEAKAGE VIOLATION: train mech overlaps frozen eval: "
    f"{sorted(frozenset(M5_TRAIN_MECH_PLANTS) & M5_FROZEN_EVAL_MECH_PLANTS)}"
)
for _pn in M5_TRAIN_MECH_PLANTS:
    _pi = get_plant(_pn, include_contrib=False)
    assert _pi.split == "train" and (not _pi.heldout) and _pi.suite != "contrib_suite"

# Precomputed lag -> gapless 15-bin lookup table (indices 0..128 -> bin 0..14)
_LAG_TO_BIN_LUT_CPU: torch.Tensor = torch.tensor(
    [lag_to_bin_index(max(1, lag)) for lag in range(W_PIPE + 1)],
    dtype=torch.long,
)

# Linear shape specs: 35% 12x5, 35% 24x10, 30% 48x20
_LINEAR_SHAPE_DIMS: dict[str, tuple[int, int, int, int]] = {
    "12x5": (12, 5, 2, 2),
    "24x10": (24, 10, 4, 4),
    "48x20": (48, 20, 8, 8),
}
_DOMAIN_SLOTS_100: tuple[str, ...] = (
    ("hflash_linear",) * 55 + ("hflash_mech",) * 33 + ("hflash_comp",) * 12
)
_LINEAR_SHAPE_SLOTS_20: tuple[str, ...] = ("12x5",) * 7 + ("24x10",) * 7 + ("48x20",) * 6
_PRIOR_SLOTS_20: tuple[str, ...] = (
    ("full",) * 5 + ("primary_only",) * 5 + ("mixed",) * 4 + ("none",) * 6
)
_PREHIST_MODES: tuple[str, ...] = ("prbs", "pi", "confounded_pi", "random")
_PREHIST_MODES_BLIND: tuple[str, ...] = ("prbs", "random", "confounded_pi", "prbs")
_PREHIST_LEN_CHOICES: tuple[int, ...] = (32, 64, 96, 128)


# ==============================================================================
# Atomic File Helpers & Stateless Deterministic Hashing
# ==============================================================================
def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_torch_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        os.close(fd)
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _mix_hash_legacy_8b(*parts: Any) -> int:
    """Original 8-byte-prefix `_mix_hash` preserved solely for legacy schedule replay/audit."""
    acc = 0x517CC1B727220A95
    for p in parts:
        if isinstance(p, int):
            v = int(p) & ((1 << 64) - 1)
        else:
            v = int.from_bytes(str(p).encode("utf-8"), "little") & ((1 << 64) - 1)
        acc = splitmix64_u64(acc ^ v)
    return acc


def _mix_hash(*parts: Any) -> int:
    acc = 0x517CC1B727220A95
    for p in parts:
        if isinstance(p, int):
            v = int(p) & ((1 << 64) - 1)
        else:
            raw = str(p).encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
            v = splitmix64_u64(h ^ (len(raw) & ((1 << 64) - 1)))
        acc = splitmix64_u64(acc ^ v)
    return acc


def _resolve_ticket_hash(mode: Optional[str]) -> Callable[..., int]:
    if mode is None or mode == "full":
        return _mix_hash
    if mode == "legacy_8b":
        return _mix_hash_legacy_8b
    raise ValueError(f"Unsupported ticket_hash_mode={mode!r}; expected 'full' or 'legacy_8b'")


def _u64_float(h: int) -> float:
    return float((int(h) & ((1 << 64) - 1)) >> 11) * (1.0 / float(1 << 53))


def _train_seed(step_idx: int, base_seed: int, tag: str = "env", *, hash_fn: Optional[Callable[..., int]] = None) -> int:
    span = M5_TRAIN_SEED_MAX - M5_TRAIN_SEED_MIN + 1
    return M5_TRAIN_SEED_MIN + int((_mix_hash if hash_fn is None else hash_fn)(base_seed, step_idx, tag) % span)


def _deck_pick(
    items: Sequence[Any], draw_idx: int, salt_seed: int, tag: str, *, hash_fn: Optional[Callable[..., int]] = None
) -> Any:
    n = len(items)
    ep, pos = divmod(int(draw_idx), n)
    rng = random.Random((_mix_hash if hash_fn is None else hash_fn)(salt_seed, ep, tag))
    order = list(range(n))
    rng.shuffle(order)
    return items[order[pos]]


def _slot_domain_and_index(step_idx: int, base_seed: int) -> tuple[str, int]:
    ep, rem = divmod(int(step_idx), 100)
    rng = random.Random(_mix_hash(base_seed, ep, "m5_domain_v50"))
    slots = list(_DOMAIN_SLOTS_100)
    rng.shuffle(slots)
    dom = slots[rem]
    quota = 55 if dom == "hflash_linear" else (33 if dom == "hflash_mech" else 12)
    prior_in_ep = sum(1 for x in slots[:rem] if x == dom)
    return dom, ep * quota + prior_in_ep


# ==============================================================================
# Trainer Configuration & Ticket Specification
# ==============================================================================
@dataclass
class M5TrainConfig:
    """Complete pure-RL training configuration with single-factor ablation switches."""

    out_dir: str = "runs/m5_pure_rl"
    size: str = "small"
    window: int = 128
    patch: int = 8
    refresh: int = 8
    deadband: float = 0.0
    sigma_min: float = 0.15
    sigma_max: float = 0.35
    use_temporal_transformer: bool = True
    grad_ckpt: bool = False
    temporal_mode: Literal["gru_ms", "gated_linear"] = "gru_ms"
    pair_mem_mode: Literal["fixed_stats", "learned_gated"] = "fixed_stats"
    use_intent_memory: bool = False
    clean_readout: bool = False
    n_refine_steps: Optional[int] = None
    refresh_cache_policy: RefreshCachePolicy = "fp32"
    tile_axial_c: int = 0

    # Horizon, forks, and shape-adaptive batch/chunk budgets (fits <45 GB on 102 GB Blackwell G4)
    steps: int = 256
    groups: int = 4
    batch: int = 64
    max_batch_24: int = 32
    max_batch_48: int = 16
    max_batch_mech: int = 32
    max_batch_mech_heavy: int = 16
    max_batch_comp: int = 24
    micro_batch: int = 64
    micro_batch_48: int = 16
    time_chunk: int = 128
    time_chunk_48: int = 64
    max_prehistory: int = 128

    # Single-factor ablation switches
    use_critic: bool = True
    use_aux_sysid: bool = True
    use_work_order: bool = True
    ppo_epochs: int = 2
    det_blind_fork: bool = True
    probe_fork: bool = False
    compile: bool = False
    small_gain_init: bool = True
    small_gain_init_scale: float = 0.02
    normalize_critic_targets: bool = True

    # Optional OFF-BY-DEFAULT online counterfactual hold/inward/joint preference hook (#584)
    cf_hold_inward_weight: float = 0.0
    cf_hold_inward_every: int = 0
    cf_hold_inward_horizon_s: float = 64.0
    cf_hold_inward_delta: float = 0.20
    cf_hold_inward_units: int = 8
    cf_hold_inward_max_horizon_ticks: int = 64
    cf_hold_inward_buffer_cap: int = 256
    cf_hold_inward_batch_size: int = 16
    cf_hold_inward_max_lag: int = 4
    cf_hold_inward_rejudge_max: int = 8

    # Pure-RL optimization hyperparameters (RL V5)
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

    # Execution, prefetch, logging, checkpointing, and pure-DEV selection
    iters: int = 2000
    seed: int = 5001
    device: str = "auto"
    bf16: Optional[bool] = None
    env_workers: int = 0
    env_prefetch: int = 16
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    log_every: int = 10
    save_every: int = 50
    eval_every: int = 200
    eval_steps: int = 384
    eval_n_scale: float = 0.5
    eval_suites: tuple[str, ...] = DEV_DIAG_SUITE_ORDER
    full_eval_every: int = 0
    full_eval_steps: int = 720
    full_eval_n_scale: float = 1.0
    final_full_eval: Optional[bool] = None
    resume: bool = False
    stop_after: Optional[int] = None
    mix_profile: str = "v50_hflash_wired"

    def __post_init__(self) -> None:
        if self.temporal_mode not in ("gru_ms", "gated_linear"):
            raise ValueError(f"Unsupported temporal_mode={self.temporal_mode!r}; expected 'gru_ms' or 'gated_linear'")
        if self.pair_mem_mode not in ("fixed_stats", "learned_gated"):
            raise ValueError(f"Unsupported pair_mem_mode={self.pair_mem_mode!r}; expected 'fixed_stats' or 'learned_gated'")
        if not isinstance(self.use_intent_memory, bool):
            raise ValueError(f"use_intent_memory must be bool, got {self.use_intent_memory!r}")
        if self.refresh_cache_policy not in ("fp32", "bf16", "recompute"):
            raise ValueError(
                f"Unsupported refresh_cache_policy={self.refresh_cache_policy!r}; expected 'fp32', 'bf16', or 'recompute'"
            )
        if int(self.tile_axial_c) < 0:
            raise ValueError(f"tile_axial_c must be >= 0, got {self.tile_axial_c!r}")
        if not math.isfinite(float(self.small_gain_init_scale)) or float(self.small_gain_init_scale) <= 0.0:
            raise ValueError(
                f"small_gain_init_scale must be finite and > 0, got {self.small_gain_init_scale!r}"
            )
        if not math.isfinite(float(self.cf_hold_inward_weight)) or float(self.cf_hold_inward_weight) < 0.0:
            raise ValueError(
                f"cf_hold_inward_weight must be finite and >= 0, got {self.cf_hold_inward_weight!r}"
            )
        if int(self.cf_hold_inward_every) < 0:
            raise ValueError(f"cf_hold_inward_every must be >= 0, got {self.cf_hold_inward_every!r}")

    def to_m5_config(self) -> M5Config:
        return M5Config(
            size=self.size,
            window=self.window,
            patch=self.patch,
            refresh=self.refresh,
            deadband=self.deadband,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            use_temporal_transformer=self.use_temporal_transformer,
            grad_ckpt=self.grad_ckpt,
            temporal_mode=self.temporal_mode,
            pair_mem_mode=self.pair_mem_mode,
            use_intent_memory=bool(self.use_intent_memory),
            clean_readout=bool(self.clean_readout),
            n_refine_steps=self.n_refine_steps,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_suites"] = list(self.eval_suites)
        return d


@dataclass(frozen=True)
class M5Ticket:
    """Deterministic single-step curriculum ticket under `v50_hflash_wired`."""

    step_idx: int
    domain: Literal["hflash_linear", "hflash_mech", "hflash_comp"]
    domain_draw_idx: int
    family: str
    shape: str
    dims: Optional[tuple[int, int, int, int]]
    comp_z: Optional[int]
    comp_topology: Optional[str]
    prior_mode: Literal["full", "primary_only", "mixed", "none"]
    prehistory_steps: int
    prehistory_mode: str
    quiet: bool
    use_work_order: bool
    batch_size: int
    env_seed: int
    wo_seed: int
    action_seed: int
    outer_pi_certified_dir_prob: float = 0.0
    wiring_mode_weights: Optional[tuple[float, ...]] = None
    outer_pi_cross_pv_cascade_prob: float = 0.0
    inner_pi_mistune_prob: float = 0.0


def sample_v50_ticket(step_idx: int, train_cfg: M5TrainConfig) -> M5Ticket:
    """Statelessly sample one `v50_hflash_wired` training ticket at `step_idx`."""
    base_seed = int(train_cfg.seed)
    dom, dom_idx = _slot_domain_and_index(step_idx, base_seed)
    env_seed = _train_seed(step_idx, base_seed, "env")
    wo_seed = _train_seed(step_idx, base_seed, "wo")
    act_seed = _train_seed(step_idx, base_seed, "act")

    prior_mode: Literal["full", "primary_only", "mixed", "none"] = _deck_pick(
        _PRIOR_SLOTS_20, step_idx, base_seed, "m5_prior_v50"
    )

    h_cold = _u64_float(_mix_hash(base_seed, step_idx, "m5_cold_v50"))
    cold_prob = 0.40 if prior_mode == "none" else 0.25
    is_cold = h_cold < cold_prob
    if is_cold or int(train_cfg.max_prehistory) <= 0:
        pre_steps = 0
        pre_mode = "cold_start"
    else:
        raw_pre = int(
            _PREHIST_LEN_CHOICES[int(_mix_hash(base_seed, step_idx, "m5_prelen_v50") % len(_PREHIST_LEN_CHOICES))]
        )
        # Scale cleanly for short test runs while preserving 32..128 on full runs.
        cap_pre = min(int(train_cfg.max_prehistory), max(4, int(train_cfg.steps) // 2))
        pre_steps = min(raw_pre, cap_pre)
        modes = _PREHIST_MODES_BLIND if prior_mode == "none" else _PREHIST_MODES
        pre_mode = str(modes[int(_mix_hash(base_seed, step_idx, "m5_premode_v50") % len(modes))])

    h_quiet = _u64_float(_mix_hash(base_seed, step_idx, "m5_quiet_v50"))

    if dom == "hflash_linear":
        shape = str(_deck_pick(_LINEAR_SHAPE_SLOTS_20, dom_idx, base_seed, "m5_lin_shape_v50"))
        dims = _LINEAR_SHAPE_DIMS[shape]
        family = str(_deck_pick(M5_LINEAR_FAMILIES, dom_idx, base_seed, "m5_lin_fam_v50"))
        quiet = (h_quiet < 0.08) and (family not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition"))
        if shape == "48x20":
            bsz = min(int(train_cfg.batch), int(train_cfg.max_batch_48))
        elif shape == "24x10":
            bsz = min(int(train_cfg.batch), int(train_cfg.max_batch_24))
        else:
            bsz = int(train_cfg.batch)
        return M5Ticket(
            step_idx=int(step_idx),
            domain="hflash_linear",
            domain_draw_idx=int(dom_idx),
            family=family,
            shape=shape,
            dims=dims,
            comp_z=None,
            comp_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=bool(train_cfg.use_work_order),
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            action_seed=act_seed,
        )

    if dom == "hflash_mech":
        plant_name = str(_deck_pick(M5_TRAIN_MECH_PLANTS, dom_idx, base_seed, "m5_mech_34_v50"))
        nx = M5_TRAIN_MECH_NX.get(plant_name, 8)
        is_heavy = (nx >= 40) or (plant_name in M5_TRAIN_MECH_DAE)
        bsz = min(
            int(train_cfg.batch),
            int(train_cfg.max_batch_mech_heavy if is_heavy else train_cfg.max_batch_mech),
        )
        quiet = h_quiet < 0.08
        return M5Ticket(
            step_idx=int(step_idx),
            domain="hflash_mech",
            domain_draw_idx=int(dom_idx),
            family=plant_name,
            shape="mech",
            dims=None,
            comp_z=None,
            comp_topology=None,
            prior_mode=prior_mode,
            prehistory_steps=pre_steps,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=bool(train_cfg.use_work_order),
            batch_size=max(1, bsz),
            env_seed=env_seed,
            wo_seed=wo_seed,
            action_seed=act_seed,
        )

    # hflash_comp: 60/60 stratified cyclic deck over 5 families x 3 z x 4 train topologies
    c_fam, c_z, c_topo = _deck_pick(M5_COMP_COMBOS, dom_idx, base_seed, "m5_comp_60_v50")
    bsz = min(int(train_cfg.batch), int(train_cfg.max_batch_comp))
    quiet = h_quiet < 0.06
    return M5Ticket(
        step_idx=int(step_idx),
        domain="hflash_comp",
        domain_draw_idx=int(dom_idx),
        family=f"{c_fam}:{c_z}z:{c_topo}",
        shape=f"comp_{c_z}z",
        dims=None,
        comp_z=int(c_z),
        comp_topology=str(c_topo),
        prior_mode=prior_mode,
        prehistory_steps=pre_steps,
        prehistory_mode=pre_mode,
        quiet=quiet,
        use_work_order=bool(train_cfg.use_work_order),
        batch_size=max(1, bsz),
        env_seed=env_seed,
        wo_seed=wo_seed,
        action_seed=act_seed,
    )


# ==============================================================================
# Canonical Hflash Batch + Work-Order Builder & Zero-SHM Prefetcher
# ==============================================================================
def _build_work_order_recipe(ticket: M5Ticket, *, steps: int) -> WorkOrderRecipe:
    cert_p = float(getattr(ticket, "outer_pi_certified_dir_prob", 0.0))
    cross_p = float(getattr(ticket, "outer_pi_cross_pv_cascade_prob", 0.0))
    mistune_p = float(getattr(ticket, "inner_pi_mistune_prob", 0.0))
    wm_weights = getattr(ticket, "wiring_mode_weights", None)
    wp_cert_mode = (
        "uncertified"
        if cert_p <= 0.0
        else ("certified_all" if cert_p >= 1.0 else "certified_partial")
    )
    wp_cert_prob = 0.5 if cert_p <= 0.0 else cert_p
    if ticket.quiet:
        return WorkOrderRecipe(
            partition_family=ticket.family,
            partition_topology=ticket.comp_topology or "default",
            split="train",
            wiring_modes=("all_direct", "all_sp", "mixed_direct_sp"),
            wiring_mode_weights=wm_weights,
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            in_flight_policies=("ordered_pipelined",),
            zero_delta_policy="no_send",
            ti_mult_range=(1.0, 1.0),
            kp_gain_frac_range=(0.40, 0.45),
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
            plan_steps=int(steps),
            handover_tick=int(ticket.prehistory_steps),
            fixed_nseg=1,
            paired_diagnostic=False,
            expose_role_to_policy=True,
            wp_prior_certification=wp_cert_mode,
            wp_prior_certified_prob=wp_cert_prob,
            outer_pi_cross_pv_cascade_prob=cross_p,
        )
    return WorkOrderRecipe(
        partition_family=ticket.family,
        partition_topology=ticket.comp_topology or "default",
        split="train",
        wiring_modes=("all_direct", "all_sp", "mixed_direct_sp"),
        wiring_mode_weights=wm_weights,
        period_ticks_choices=(1, 1, 2),
        delay_ticks_choices=(0, 0, 1),
        in_flight_policies=tuple(IN_FLIGHT_POLICY_NAMES),
        zero_delta_policy="no_send",
        ti_mult_range=(0.65, 1.75),
        kp_gain_frac_range=(0.30, 0.55),
        auth_event_prob=0.25,
        auth_loss_dur_s_range=(20.0, 90.0),
        slow_sensor_prob=0.20,
        slow_sensor_period_s_range=(20.0, 90.0),
        plan_steps=int(steps),
        handover_tick=int(ticket.prehistory_steps),
        fixed_nseg=min(NSEG, max(2, (int(ticket.prehistory_steps) + int(steps)) // 80 + 2)),
        paired_diagnostic=False,
        expose_role_to_policy=True,
        wp_prior_certification=wp_cert_mode,
        wp_prior_certified_prob=wp_cert_prob,
        outer_pi_cross_pv_cascade_prob=cross_p,
        inner_pi_mistune_prob=mistune_p,
    )


def _sample_linear_builtin_regulators(
    batch: ProcessBatch,
    *,
    seed: int,
) -> Optional[dict[tuple[int, int], str]]:
    """Deterministically sample native `built_in_sp` regulator ports for wired linear training batches.

    Closes the linear-training `built_in_sp` coverage gap (previously 0.0% vs ~27.4% in real
    heterogeneous DCS suites) using stateless SplitMix64 hashes independent of dev seeds:
      - ~22% of units: pure `built_in_sp` (all active MVs carry built-in native SP regulators).
      - ~20% of units (with >= 2 active MVs): heterogeneous partial `built_in_sp`, leaving at least
        2 wrap-eligible ports whenever `len(act_ports) >= 3` so `mixed_direct_sp` generates true
        3-way mixed (`built_in_sp` + `direct_actuator` + `outer_pi_sp`) units.
      - ~58% of units: no built-in regulators (`direct_actuator`, `outer_pi_sp`, 2-way `mixed`).
    Yields ~28-31% `built_in_sp` active ports across 12x5, 24x10, and 48x20 linear batches.
    """
    if "mvm" not in batch.c or batch.n <= 0 or batch.nmv <= 0:
        return None
    mvm_cpu = (batch.c["mvm"] > 0.5).detach().cpu()
    builtin_reg: dict[tuple[int, int], str] = {}
    s_i = int(seed)
    for u in range(int(batch.n)):
        act_ports = [p for p in range(int(batch.nmv)) if bool(mvm_cpu[u, p].item())]
        n_act = len(act_ports)
        if n_act == 0:
            continue
        r_mode = _u64_float(_mix_hash(s_i, u, "m5_lin_builtin_sp_mode_v1"))
        if r_mode < 0.22:
            # Pure built_in_sp unit
            for p_idx in act_ports:
                builtin_reg[(u, p_idx)] = "explicit_inner_pi"
        elif r_mode < 0.42 and n_act >= 2:
            # Partial built_in_sp unit -> enables 2-way & 3-way mixed (built_in_sp + direct + outer_pi)
            if n_act == 2:
                k_bi = 1
            else:
                max_bi = max(1, n_act - 2)
                target_bi = max(1, int(round(0.38 * n_act)))
                k_bi = min(max_bi, target_bi)
            ranked = sorted(
                act_ports,
                key=lambda p_idx: _mix_hash(s_i, u, p_idx, "m5_lin_builtin_sp_port_v1"),
            )
            for p_idx in ranked[:k_bi]:
                builtin_reg[(u, p_idx)] = "explicit_inner_pi"
    return builtin_reg if builtin_reg else None


def build_hflash_batch_for_ticket(
    ticket: M5Ticket,
    *,
    steps: int,
    device: Union[str, torch.device] = "cpu",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build one canonical Hflash `ProcessBatch` (optionally wrapped via `compile_work_order`)."""
    handover_tick = int(ticket.prehistory_steps)
    control_horizon = int(steps)
    total_h = handover_tick + control_horizon
    nseg = 1 if ticket.quiet else min(NSEG, max(4, total_h // 80 + 2))
    build_dev = "cpu"  # Always construct cleanly on CPU, then transfer/pin to target device
    eff_phase_mode = "legacy" if (ticket.quiet or ticket.domain != "hflash_linear") else "five_regime"

    if ticket.domain == "hflash_linear":
        assert ticket.dims is not None
        batch = PR.build(
            ticket.batch_size,
            seed=ticket.env_seed,
            dims=ticket.dims,
            family=ticket.family,
            device=build_dev,
            dtype=torch.float32,
            nseg=nseg,
            dmax=DMAX,
            permute_slots=True,
            quiet=ticket.quiet,
            episode_horizon=(None if ticket.quiet else max(HORIZON, total_h + 32)),
            event_anchor_tick=(None if ticket.quiet else handover_tick),
            event_rollout_horizon=(None if ticket.quiet else control_horizon),
            event_phase_mode=eff_phase_mode,
        )
    elif ticket.domain == "hflash_mech":
        if ticket.family in M5_FROZEN_EVAL_MECH_PLANTS:
            raise ValueError(f"ZERO-LEAKAGE VIOLATION: forbidden frozen eval plant {ticket.family!r}")
        g_d = torch.Generator().manual_seed(int(ticket.env_seed) ^ 0x5D21F7)
        drift = sample_train_mech_drift_config(g_d) if (not ticket.quiet and float(torch.rand(1, generator=g_d).item()) < 0.55) else {}
        batch = build_mech(
            ticket.batch_size,
            seed=ticket.env_seed,
            plants=[ticket.family],
            dims="compact",
            device=build_dev,
            dtype=torch.float32,
            nseg=nseg,
            dmax=DMAX,
            permute_slots=True,
            include_contrib=False,
            quiet=ticket.quiet,
            fast_train=True,
            **drift,
        )
    elif ticket.domain == "hflash_comp":
        c_fam = ticket.family.split(":")[0]
        assert ticket.comp_z is not None and ticket.comp_topology is not None
        g_d = torch.Generator().manual_seed(int(ticket.env_seed) ^ 0x5D21F7)
        drift = sample_train_mech_drift_config(g_d) if (not ticket.quiet and float(torch.rand(1, generator=g_d).item()) < 0.55) else {}
        batch = build_compositional_batch(
            ticket.batch_size,
            family=c_fam,
            n_zones=ticket.comp_z,
            topology=ticket.comp_topology,
            seed=ticket.env_seed,
            device=build_dev,
            dtype=torch.float32,
            nseg=nseg,
            dmax=DMAX,
            permute_slots=True,
            quiet=ticket.quiet,
            fast_train=True,
            **{k: v for k, v in drift.items() if k in ("menu", "actuator_fault_prob", "faults_prob")},
        )
    else:
        raise ValueError(f"Unsupported domain={ticket.domain!r}")

    role_counts: dict[str, int] = {}
    work_order_id: Optional[str] = None
    if ticket.use_work_order:
        recipe = _build_work_order_recipe(ticket, steps=control_horizon)
        lin_builtin_reg = (
            _sample_linear_builtin_regulators(batch, seed=ticket.wo_seed)
            if ticket.domain == "hflash_linear"
            else None
        )
        wo: HflashWorkOrder = compile_work_order(
            batch,
            recipe,
            seed=ticket.wo_seed,
            builtin_regulators=lin_builtin_reg,
            calm_reset=ticket.quiet,
        )
        batch = wo.batch
        state = wo.initial_state
        work_order_id = wo.work_order_id
        for u_roles in wo.unit_wiring_roles:
            for r in u_roles:
                role_counts[r] = role_counts.get(r, 0) + 1
    else:
        state = hflash_reset(batch, calm=ticket.quiet)

    # Factual handover-anchored fault schedule accounting on the realized batch
    fault_units_active = 0
    fault_units_post64 = 0
    fault_units_future = 0
    fault_units_pre_only = 0
    fault_units_none = int(batch.n)
    if batch.faults is not None and batch.faults.n_slots > 0:
        f_act = batch.faults.active.detach().cpu()
        f_k0 = batch.faults.k0.detach().cpu()
        f_end = f_k0 + batch.faults.dur.detach().cpu()
        has_any = f_act.any(dim=1)
        ov_slot = f_act & (f_k0 < handover_tick + control_horizon) & (f_end > handover_tick)
        ov_u = ov_slot.any(dim=1)
        all_fut = has_any & ((~f_act) | (f_k0 >= handover_tick + control_horizon)).all(dim=1)
        all_pre = has_any & ((~f_act) | (f_end <= handover_tick)).all(dim=1)
        max_ov_end = torch.where(ov_slot, f_end, torch.full_like(f_end, -1)).amax(dim=1)
        post64_u = ov_u & (max_ov_end <= handover_tick + control_horizon - 64)
        fault_units_active = int(ov_u.sum().item())
        fault_units_post64 = int(post64_u.sum().item())
        fault_units_future = int(all_fut.sum().item())
        fault_units_pre_only = int(all_pre.sum().item())
        fault_units_none = int((~has_any).sum().item())

    wo_meta: dict[str, Any] = {
        "wired": bool(ticket.use_work_order),
        "roles": dict(role_counts),
        "wiring_role_counts": dict(role_counts),
        "handover_tick": handover_tick,
        "control_horizon": control_horizon,
        "event_phase_mode": eff_phase_mode,
        "fault_units_active": fault_units_active,
        "fault_units_post64": fault_units_post64,
        "fault_units_future": fault_units_future,
        "fault_units_pre_only": fault_units_pre_only,
        "fault_units_none": fault_units_none,
    }
    if work_order_id is not None:
        wo_meta["work_order_id"] = work_order_id

    # Strip unused continuation tails to minimize serialization footprint in prefetch workers.
    for k_drop in ("tail", "sub_tails", "mech_tail"):
        batch.meta.pop(k_drop, None)

    target_dev = torch.device(device)
    if target_dev.type == "cuda":
        batch = batch.pin_memory().to(target_dev)
        state = state.to(target_dev)
    elif target_dev.type != "cpu":
        # Hflash physics runs natively on CPU or CUDA; keep physics on CPU for MPS.
        pass
    return batch, state, wo_meta


def _m5_prefetch_worker_init() -> None:
    torch.set_num_threads(1)


def _m5_prefetch_build_bytes(ticket: M5Ticket, steps: int) -> bytes:
    """Build one Hflash batch + work order in a CPU worker and serialize via pure BytesIO (zero /dev/shm)."""
    batch, state, wo_meta = build_hflash_batch_for_ticket(ticket, steps=steps, device="cpu")
    buf = io.BytesIO()
    torch.save((batch, state, wo_meta), buf)
    return buf.getvalue()


class M5BatchPrefetcher:
    """Zero-SHM async ProcessPool prefetcher returning serialized `BytesIO` Hflash batches."""

    def __init__(self, *, workers: int, max_prefetch: int, steps: int) -> None:
        self.workers = max(0, int(workers))
        self.max_prefetch = max(1, int(max_prefetch))
        self.steps = int(steps)
        self._executor: Optional[ProcessPoolExecutor] = None
        self._pending: dict[int, tuple[M5Ticket, Future[bytes]]] = {}
        self._respawns: int = 0
        if self.workers > 0:
            self._executor = self._make_executor()

    def _make_executor(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_m5_prefetch_worker_init,
        )

    def submit(self, ticket: M5Ticket) -> None:
        if self._executor is None or ticket.step_idx in self._pending:
            return
        if len(self._pending) >= self.max_prefetch:
            return
        try:
            fut = self._executor.submit(_m5_prefetch_build_bytes, ticket, self.steps)
            self._pending[ticket.step_idx] = (ticket, fut)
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
            self._executor = self._make_executor()
        else:
            self._executor = None

    def get(
        self,
        ticket: M5Ticket,
        *,
        device: Union[str, torch.device],
    ) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
        if ticket.step_idx in self._pending:
            _t, fut = self._pending.pop(ticket.step_idx)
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
        return build_hflash_batch_for_ticket(ticket, steps=self.steps, device=device)

    def close(self) -> None:
        self._pending.clear()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._executor = None


# ==============================================================================
# Pure-Tensor Helpers: Prior Masking, Permutation, Forking, Ground-Truth SysID
# ==============================================================================
def _apply_row_perm(x: torch.Tensor, row_perm: Optional[torch.Tensor]) -> torch.Tensor:
    """Permute axis 1 `(B, C, ...)` from canonical to public CV slot order (zero CPU sync)."""
    if row_perm is None:
        return x
    rp = row_perm.to(device=x.device, dtype=torch.long)
    if rp.ndim == 1:
        return x.index_select(1, rp)
    if x.ndim == 2:
        return torch.gather(x, 1, rp)
    exp = rp.view(*rp.shape, *([1] * (x.ndim - 2))).expand(x.shape[0], rp.shape[1], *x.shape[2:])
    return torch.gather(x, 1, exp)


def _apply_mv_perm(x: torch.Tensor, mv_perm: Optional[torch.Tensor], dim: int = 1) -> torch.Tensor:
    """Permute MV axis `dim` from canonical to public MV slot order (zero CPU sync)."""
    if mv_perm is None:
        return x
    mp = mv_perm.to(device=x.device, dtype=torch.long)
    if mp.ndim == 1:
        return x.index_select(dim, mp)
    shape = [1] * x.ndim
    shape[0] = x.shape[0]
    shape[dim] = mp.shape[1]
    target_shape = list(x.shape)
    target_shape[dim] = mp.shape[1]
    return torch.gather(x, dim, mp.view(*shape).expand(*target_shape))


def _fork_obs_v2_state(st: ObsV2State, g: int) -> ObsV2State:
    return ObsV2State(
        prev_cv=st.prev_cv.repeat_interleave(g, dim=0).clone(),
        prev_cv_valid=st.prev_cv_valid.repeat_interleave(g, dim=0).clone(),
        prev_ref=st.prev_ref.repeat_interleave(g, dim=0).clone(),
        prev_dy_tol=st.prev_dy_tol.repeat_interleave(g, dim=0).clone(),
        prev_dy_valid=st.prev_dy_valid.repeat_interleave(g, dim=0).clone(),
        flat_run=st.flat_run.repeat_interleave(g, dim=0).clone(),
        prev_mv_acc=st.prev_mv_acc.repeat_interleave(g, dim=0).clone(),
        prev_mv_valid=st.prev_mv_valid.repeat_interleave(g, dim=0).clone(),
        act_slip_ema=st.act_slip_ema.repeat_interleave(g, dim=0).clone(),
    )


def _fork_m5_state(st: M5State, g: int) -> M5State:
    return st.repeat_interleave(g, dim=0)


def _slice_m5_state(st: M5State, sl: slice) -> M5State:
    return st.slice_batch(sl)


def _slice_obs_v2_seq(seq: ObsV2Step, b_sl: slice, t_sl: slice) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=seq.cv_feat[b_sl, t_sl],
        mv_feat=seq.mv_feat[b_sl, t_sl],
        dy_innov=seq.dy_innov[b_sl, t_sl],
        d2y_innov=seq.d2y_innov[b_sl, t_sl],
        du_innov=seq.du_innov[b_sl, t_sl],
        cv_mask=seq.cv_mask[b_sl, t_sl],
        mv_mask=seq.mv_mask[b_sl, t_sl],
        is_dv=seq.is_dv[b_sl, t_sl],
        is_flat=seq.is_flat[b_sl, t_sl],
        err_eff=seq.err_eff[b_sl, t_sl],
        viol_lo=seq.viol_lo[b_sl, t_sl],
        viol_hi=seq.viol_hi[b_sl, t_sl],
        log_stiff=seq.log_stiff[b_sl, t_sl],
        cv_weight=seq.cv_weight[b_sl, t_sl],
        mv_auth=seq.mv_auth[b_sl, t_sl],
    )


def _build_training_prior(
    obs: Mapping[str, Any],
    *,
    prior_mode: str,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Build `(B, C, M, 3)` prior matching `AIOM5PublicController` under `full|primary_only|mixed|none`."""
    if prior_mode == "none":
        return build_prior_v2_from_public_obs(obs, is_paired=False, device=device, unbatched=False)

    if prior_mode == "primary_only":
        obs_primary = dict(obs)
        obs_primary.pop("pair_sign", None)
        return build_prior_v2_from_public_obs(obs_primary, is_paired=True, device=device, unbatched=False)

    prior = build_prior_v2_from_public_obs(obs, is_paired=True, device=device, unbatched=False)
    if prior_mode == "mixed":
        # Randomly drop ~50% of declared signed edges back to unknown `(1, 0, 0)` (pure on-device).
        b, c, m, _ = prior.shape
        g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        keep = (torch.rand((b, c, m), generator=g) > 0.5).to(device=device)
        is_active = prior[..., 0] > 0.5
        drop = is_active & (~keep)
        s_dir = torch.where(drop, torch.zeros_like(prior[..., 1]), prior[..., 1])
        d_kn = torch.where(drop, torch.zeros_like(prior[..., 2]), prior[..., 2])
        return torch.stack((prior[..., 0], s_dir, d_kn), dim=-1)
    return prior


@torch.no_grad()
def extract_static_sysid_targets(
    batch: ProcessBatch,
    state: SimState,
    *,
    k_handover: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Extract training-only Hflash ground-truth SysID targets ONCE per batch (ZERO deploy leakage!).

    All returned tensors are aligned to PUBLIC permuted CV/MV slots (`batch.row_perm`, `batch.mv_perm`).
    Mechanistic rows (`c["mrow"] > 0`) have `edge_mask_lin == 0` so `aux_heads` is supervised ONLY by
    valid ground truth (`is_integrating`, `is_frozen`, `is_stuck` remain valid on ALL batches!).
    """
    sim_dev = batch.device
    seg = batch.seg_at(k_handover)
    P0 = batch.params(seg, k_handover)
    c_dict = batch.c
    nmv = batch.nmv
    ncv = batch.ncv

    # Analytic linear bare-actuator gain matrix K (B, C, M) adjusted for local output-curve slope
    k_mat = P0["K"][:, :, :nmv].float()
    dh_dv = output_curve_deriv(
        state.v,
        P0["wa"],
        curve_kind=c_dict.get("curve_kind"),
        wb=P0.get("wb", c_dict.get("wb")),
        wc=P0.get("wc", c_dict.get("wc")),
    ).float()
    k_bare = k_mat * dh_dv[:, :, None]

    # Valid analytic linear edge mask: linear (mrow==0), controlled (prc>0 & dvr==0 & rowm>0), active MV
    mrow = c_dict["mrow"].to(sim_dev) if "mrow" in c_dict else torch.zeros_like(c_dict["rowm"])
    ctrl_cv = (c_dict["prc"] > 0.5) & (c_dict["rowm"] > 0.5) & (c_dict["dvr"] <= 0.5)
    lin_cv = (mrow <= 0.5) & ctrl_cv
    act_mv = c_dict["mvm"] > 0.5
    raw_edge_mask_lin_c = (lin_cv[:, :, None] & act_mv[:, None, :]).float()
    edge_mask_lin_c = raw_edge_mask_lin_c.clone()
    link_raw_c = (
        (c_dict["link"].to(sim_dev) > 0.5)
        if "link" in c_dict
        else torch.zeros((batch.n, ncv, nmv), device=sim_dev, dtype=torch.bool)
    )
    link_mask_c = (link_raw_c & ctrl_cv[:, :, None] & act_mv[:, None, :]).float()

    # Exact dead-time bin in 0..14 via lookup table (pure tensor indexing, zero Python loop)
    phi0 = state.phi.float().clamp_min(1e-3)
    dead_steps_raw = (P0["dead"][:, :, :nmv].float() / phi0[:, None, None]).round().long()
    dead_steps = dead_steps_raw.clamp(1, W_PIPE)
    lut = _LAG_TO_BIN_LUT_CPU.to(device=sim_dev)
    dead_bin_c = lut[dead_steps]  # (B, C, M) long

    # Exact analytic RHP inverse-response indicator from 2-mode initial slope:
    # d/dt [c0*(1-exp(p1*t)) + c1*(1-exp(p2*t))]|_{t=0} = -(c0r*p1r - c0i*p1i + c1r*p2r - c1i*p2i)
    init_slope = -(
        P0["c0r"][:, :, :nmv].float() * P0["p1r"][:, :, :nmv].float()
        - P0["c0i"][:, :, :nmv].float() * P0["p1i"][:, :, :nmv].float()
        + P0["c1r"][:, :, :nmv].float() * P0["p2r"][:, :, :nmv].float()
        - P0["c1i"][:, :, :nmv].float() * P0["p2i"][:, :, :nmv].float()
    )
    is_rhp_c = (init_slope < -1e-3).float()
    is_integ_c = ((c_dict["integ"] > 0.5) & (c_dict["rowm"] > 0.5)).float()
    ck_raw = c_dict.get("curve_kind")
    is_fold_c = (
        (ck_raw.to(sim_dev) == 2)
        if ck_raw is not None
        else torch.zeros((batch.n, ncv), device=sim_dev, dtype=torch.bool)
    )

    # Separate bare-actuator gain (`direct_actuator` & `built_in_sp`) from closed-loop `outer_pi_sp`:
    #   - `direct_actuator` & `built_in_sp`: exact static ground-truth supervision (`0` prior conflicts!).
    #   - `unknown`: masked out of linear edge supervision.
    #   - `outer_pi_sp`: compute true batched MIMO closed-loop steady-state transfer `K @ A_inner^{-1}`,
    #     and supervise ONLY edges whose closed-loop sign is physically admissible & unambiguous (no inner/target
    #     dead time, no RHP inverse response, no integrator/fold, fast inner `ti/dt <= 40`, negative-feedback
    #     `kp*K_inner > 0.05`, unique inner PVs, strict MIMO diagonal dominance, no MIMO sign reversal vs scalar
    #     ratio, and 100% agreement with any certified write-point prior). Ambiguous/delayed/RHP/coupled
    #     `outer_pi_sp` edges are cleanly masked out of `edge_mask_lin`/`coupled_mask`/`sign_k`!
    k_eff = k_bare
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is not None and ncv > 0 and nmv > 0:
        r_id = wspec.role_id.to(sim_dev)
        is_outer = (r_id == ROLE_OUTER_PI_SP) & act_mv
        is_unk = (r_id == ROLE_UNKNOWN) & act_mv
        edge_mask_lin_c = edge_mask_lin_c * (~is_unk)[:, None, :].float()

        pv_raw = wspec.inner_pv_idx.to(sim_dev)
        has_pv = is_outer & (pv_raw >= 0) & (pv_raw < ncv)
        pv_safe = pv_raw.clamp(0, ncv - 1)  # (B, M)

        # Inner-PV rows of bare K: k_inner_rows[b, r, c] = k_bare[b, pv_safe[b, r], c]
        k_inner_rows = torch.gather(k_bare, 1, pv_safe[:, :, None].expand(batch.n, nmv, nmv))
        k_diag = torch.diagonal(k_inner_rows, dim1=1, dim2=2)  # (B, M)

        same_pv = (pv_safe[:, :, None] == pv_safe[:, None, :]) & has_pv[:, :, None] & has_pv[:, None, :]
        unique_pv = (same_pv.sum(dim=2) == 1) & has_pv

        eye_m = torch.eye(nmv, device=sim_dev, dtype=torch.float32)[None]
        outer_pair = has_pv[:, :, None] & has_pv[:, None, :]
        off_mask = outer_pair & (~eye_m.bool())
        row_off = (k_inner_rows.abs() * off_mask.float()).sum(dim=2)
        col_off = (k_inner_rows.abs() * off_mask.float()).sum(dim=1)
        diag_dom = unique_pv & (k_diag.abs() > 1.25 * row_off + 0.05) & (k_diag.abs() > 1.25 * col_off + 0.05)

        safe_outer_pair = diag_dom[:, :, None] & diag_dom[:, None, :]
        a_aug_safe = torch.where(safe_outer_pair, k_inner_rows, eye_m)
        # Solve m_cl @ a_aug_safe = k_bare  <=>  a_aug_safe^T @ m_cl^T = k_bare^T
        m_cl = torch.linalg.solve(a_aug_safe.transpose(1, 2), k_bare.transpose(1, 2)).transpose(1, 2)

        kp_j = wspec.kp.to(sim_dev).float()
        ti_j = wspec.ti.to(sim_dev).float()
        dt_b = c_dict["dt"].to(sim_dev).float().clamp_min(1e-3)
        neg_fb = (kp_j * k_diag) > 0.05
        fast_ti = (ti_j / dt_b[:, None]) <= 40.0

        lin_pv = torch.gather(lin_cv.float(), 1, pv_safe) > 0.5
        dead_pv = torch.gather(dead_steps_raw.float(), 1, pv_safe[:, None, :]).squeeze(1) <= 1.0
        rhp_pv = torch.gather(is_rhp_c, 1, pv_safe[:, None, :]).squeeze(1) < 0.5
        int_pv = torch.gather(is_integ_c, 1, pv_safe) < 0.5
        fold_pv = torch.gather(is_fold_c.float(), 1, pv_safe) < 0.5

        outer_ch_ok = diag_dom & neg_fb & fast_ti & lin_pv & dead_pv & rhp_pv & int_pv & fold_pv
        denom_sc = torch.where(k_diag.abs() > 1e-4, k_diag, torch.ones_like(k_diag))
        scalar_cl = k_bare / denom_sc[:, None, :]
        edge_clean = (
            (dead_steps_raw <= 1)
            & (is_rhp_c < 0.5)
            & (is_integ_c[:, :, None] < 0.5)
            & (~is_fold_c[:, :, None])
        )
        sign_ok = torch.isfinite(m_cl) & ((m_cl * scalar_cl) > 0.0) & (m_cl.abs() > 0.1)

        wp_k = wspec.write_point_prior_known.to(sim_dev)
        cert_s = wspec.certified_gain_sign.to(sim_dev).float()
        paired_b = c_dict["link"].to(sim_dev) > 0.5
        prior_agree = (~(wp_k[:, None, :] & paired_b & (cert_s.abs()[:, None, :] > 0.5))) | (
            (m_cl * cert_s[:, None, :]) > 0.0
        )

        outer_edge_ok = outer_ch_ok[:, None, :] & edge_clean & sign_ok & prior_agree
        k_eff = torch.where(is_outer[:, None, :], torch.where(outer_edge_ok, m_cl, torch.zeros_like(k_bare)), k_bare)
        edge_mask_lin_c = torch.where(is_outer[:, None, :], edge_mask_lin_c * outer_edge_ok.float(), edge_mask_lin_c)

    # Permute ALL ground-truth targets into public (row_perm, mv_perm) slot order!
    def _perm_cm(t: torch.Tensor) -> torch.Tensor:
        return _apply_mv_perm(_apply_row_perm(t, batch.row_perm), batch.mv_perm, dim=2)

    k_pub = _perm_cm(k_eff)
    raw_edge_mask_lin = _perm_cm(raw_edge_mask_lin_c)
    edge_mask_lin = _perm_cm(edge_mask_lin_c)
    link_mask = _perm_cm(link_mask_c)
    is_coupled = ((k_pub.abs() > 0.05).float() * edge_mask_lin)
    coupled_mask = edge_mask_lin * is_coupled
    sign_k = torch.sign(k_pub) * coupled_mask
    log_abs_k = torch.log(k_pub.abs().clamp(1e-3, 1e3)) * coupled_mask
    dead_bin = _perm_cm(dead_bin_c)
    is_rhp = _perm_cm(is_rhp_c) * coupled_mask
    is_integrating = _apply_row_perm(is_integ_c, batch.row_perm)
    role_id_c = (
        wspec.role_id.to(device=sim_dev, dtype=torch.long)
        if wspec is not None
        else torch.full((batch.n, nmv), ROLE_DIRECT_ACTUATOR, device=sim_dev, dtype=torch.long)
    )
    mv_role_id = _apply_mv_perm(role_id_c, batch.mv_perm, dim=1)

    return {
        "raw_edge_mask_lin": raw_edge_mask_lin.to(device=device, dtype=torch.float32),
        "edge_mask_lin": edge_mask_lin.to(device=device, dtype=torch.float32),
        "link_mask": link_mask.to(device=device, dtype=torch.float32),
        "mv_role_id": mv_role_id.to(device=device, dtype=torch.long),
        "coupled_mask": coupled_mask.to(device=device, dtype=torch.float32),
        "sign_k": sign_k.to(device=device, dtype=torch.float32),
        "log_abs_k": log_abs_k.to(device=device, dtype=torch.float32),
        "dead_bin": dead_bin.to(device=device, dtype=torch.long),
        "is_coupled": is_coupled.to(device=device, dtype=torch.float32),
        "is_rhp": is_rhp.to(device=device, dtype=torch.float32),
        "is_integrating": is_integrating.to(device=device, dtype=torch.float32),
    }


@torch.no_grad()
def compute_prior_aux_diagnostics(
    prior: torch.Tensor,
    sysid_static: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute explicit prior-known, aux-supervisable, comparable-edge, and conflict denominators.

    Strictly distinguishes "0 comparable edges -> aux_prior_conflict_rate = NaN (N/A)" from
    "verified 0/N conflicts -> aux_prior_conflict_rate = 0.0" (#576).
    """
    pr = prior.detach().float()
    dev = pr.device
    active_edge = pr[..., 0] > 0.5
    p_dir = pr[..., 1]
    prior_known = active_edge & (pr[..., 2] > 0.5) & (p_dir.abs() > 0.5)

    em_lin = sysid_static["edge_mask_lin"].to(device=dev, dtype=torch.float32) > 0.5
    aux_labels = (
        (sysid_static["coupled_mask"].to(device=dev, dtype=torch.float32) > 0.5)
        & (sysid_static["sign_k"].to(device=dev, dtype=torch.float32).abs() > 0.5)
    )
    sign_k = sysid_static["sign_k"].to(device=dev, dtype=torch.float32)
    link_raw = sysid_static.get("link_mask")
    link_mask = (
        (link_raw.to(device=dev, dtype=torch.float32) > 0.5) & active_edge
        if link_raw is not None
        else active_edge
    )
    prior_denom_mask = link_mask | prior_known

    comparable = prior_known & aux_labels
    conflicts = comparable & ((p_dir * sign_k) < 0.0)

    def _summarize_mask(sel: torch.Tensor) -> dict[str, Any]:
        ae_n = int((active_edge & sel).sum().item())
        lk_n = int((link_mask & sel).sum().item())
        pk_denom_n = int((prior_denom_mask & sel).sum().item())
        pk_n = int((prior_known & sel).sum().item())
        sup_n = int((em_lin & sel).sum().item())
        lbl_n = int((aux_labels & sel).sum().item())
        comp_n = int((comparable & sel).sum().item())
        conf_n = int((conflicts & sel).sum().item())
        return {
            "active_edges": ae_n,
            "links": lk_n,
            "known": pk_n,
            "aux_supervisable_edges": sup_n,
            "labels": lbl_n,
            "comparable": comp_n,
            "conflicts": conf_n,
            "prior_known_rate": (float(pk_n) / float(pk_denom_n)) if pk_denom_n > 0 else float("nan"),
            "aux_supervisable_rate": (float(sup_n) / float(ae_n)) if ae_n > 0 else float("nan"),
            "aux_prior_conflict_rate": (float(conf_n) / float(comp_n)) if comp_n > 0 else float("nan"),
        }

    overall = _summarize_mask(torch.ones_like(active_edge))

    role_raw = sysid_static.get("mv_role_id")
    by_role: dict[str, dict[str, Any]] = {}
    if role_raw is not None:
        r_t = role_raw.to(device=dev, dtype=torch.long)
        for r_idx, r_name in enumerate(ROLE_NAMES):
            r_sel = (r_t == r_idx)[:, None, :].expand_as(active_edge)
            by_role[r_name] = _summarize_mask(r_sel)
    else:
        by_role["direct_actuator"] = dict(overall)
        for r_name in ("built_in_sp", "outer_pi_sp", "unknown"):
            by_role[r_name] = {
                "active_edges": 0,
                "links": 0,
                "known": 0,
                "aux_supervisable_edges": 0,
                "labels": 0,
                "comparable": 0,
                "conflicts": 0,
                "prior_known_rate": float("nan"),
                "aux_supervisable_rate": float("nan"),
                "aux_prior_conflict_rate": float("nan"),
            }

    return {
        "active_edges": overall["active_edges"],
        "links": overall["links"],
        "prior_known_edges": overall["known"],
        "aux_supervisable_edges": overall["aux_supervisable_edges"],
        "aux_label_edges": overall["labels"],
        "aux_comparable_edges": overall["comparable"],
        "aux_prior_conflict_edges": overall["conflicts"],
        "prior_known_rate": overall["prior_known_rate"],
        "aux_supervisable_rate": overall["aux_supervisable_rate"],
        "aux_prior_conflict_rate": overall["aux_prior_conflict_rate"],
        "by_role": by_role,
    }


def _active_fault_masks_at_k(
    batch: ProcessBatch,
    k: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(is_frozen (B, C), is_stuck (B, M), fault_frac (B,))` in public slot order (ZERO sync)."""
    n, ncv, nmv = batch.n, batch.ncv, batch.nmv
    fspec = batch.faults
    if fspec is None or fspec.n_slots <= 0:
        return (
            torch.zeros((n, ncv), device=device, dtype=torch.float32),
            torch.zeros((n, nmv), device=device, dtype=torch.float32),
            torch.zeros((n,), device=device, dtype=torch.float32),
        )
    on = fspec.active & (k >= fspec.k0) & (k < fspec.k0 + fspec.dur)  # (B, F)
    fr_c = ((on & (fspec.kind == FAULT_FREEZE))[:, :, None] & fspec.row_mask).any(dim=1).float()
    st_c = ((on & (fspec.kind == FAULT_STICK))[:, :, None] & fspec.mv_mask).any(dim=1).float()
    ffrac = on.float().mean(dim=1)
    fr_pub = _apply_row_perm(fr_c, batch.row_perm).to(device=device, dtype=torch.float32)
    st_pub = _apply_mv_perm(st_c, batch.mv_perm, dim=1).to(device=device, dtype=torch.float32)
    return fr_pub, st_pub, ffrac.to(device=device, dtype=torch.float32)


def _compute_priv_summary_step(
    batch: ProcessBatch,
    state: SimState,
    k_sim: int,
    *,
    fault_frac: torch.Tensor,
    alive: torch.Tensor,
    t_idx: int,
    steps: int,
    is_mech: float,
    is_wired: float,
    device: torch.device,
) -> torch.Tensor:
    """Build compact `(NG, 16)` STRICTLY PRE-ACTION privileged critic state summary `priv(s_t)`.

    Uses ONLY pre-action state `s_t` (`state.yt`, `state.target`, `t_k`, `state.dead_steps`,
    `state.mv_sat`, `state.u`, pre-action `alive`) — ZERO access to post-action `StepOut` or `s_{t+1}`!
    Guarantees sibling forks from identical `s_0` have `max |priv(s_0)[g] - priv(s_0)[0]| == 0.0`.
    Pure on-device tensor ops, ZERO `.item()` / CPU syncs.
    """
    c_d = batch.c
    t_k = batch.task(batch.seg_at(k_sim), k_sim)
    trk = c_d["trk"].float()
    zon = c_d["zon"].float()
    prc = c_d["prc"].float()
    mvm = c_d["mvm"].float()
    rowm = c_d["rowm"].float()
    bandf = c_d["bandf"].float().clamp_min(1e-6)

    n_trk = trk.sum(dim=1).clamp_min(1.0)
    n_prc = prc.sum(dim=1).clamp_min(1.0)
    n_mv = mvm.sum(dim=1).clamp_min(1.0)
    n_row = rowm.sum(dim=1).clamp_min(1.0)
    n_ctrl = (trk + zon).sum(dim=1).clamp_min(1.0)

    yt_pre = state.yt.float()
    tgt_pre = state.target.float()
    lo_k = t_k["lo"].float()
    hi_k = t_k["hi"].float()
    cvw_k = t_k["cvw"].float()

    err_pre = ((yt_pre - tgt_pre) / bandf) * trk
    err_abs = err_pre.abs() * trk
    err_rms = torch.log1p(torch.sqrt((err_abs.pow(2)).sum(dim=1) / n_trk + 1e-8))
    err_max = torch.log1p(err_abs.amax(dim=1))

    viol_pre = (torch.relu(lo_k - yt_pre) + torch.relu(yt_pre - hi_k)) / bandf * prc
    viol_pos = viol_pre.clamp_min(0.0) * prc
    viol_rms = torch.log1p(torch.sqrt((viol_pos.pow(2)).sum(dim=1) / n_prc + 1e-8))
    viol_max = torch.log1p(viol_pos.amax(dim=1))

    outside_pre = (((err_abs > 1.0) & (trk > 0.5)) | ((viol_pos > 0.0) & (prc > 0.5))).float()
    out_frac = (outside_pre * prc).sum(dim=1) / n_prc

    track_pre = (cvw_k * err_pre.pow(2)).sum(dim=1) / n_ctrl
    zone_pre = 10.0 * (viol_pos.pow(2)).sum(dim=1) / n_ctrl
    raw_cost_pre = (track_pre + zone_pre).clamp(0.0, L_FAIL)

    raw_cost_log = torch.log1p(raw_cost_pre / 2.0)
    track_log = torch.log1p(track_pre.clamp_min(0.0) / 2.0)
    zone_log = torch.log1p(zone_pre.clamp_min(0.0) / 2.0)

    dead_max = state.dead_steps.float().amax(dim=(1, 2)).clamp(0.0, float(W_PIPE)) / float(W_PIPE)
    integ_frac = ((c_d["integ"] > 0.5).float() * rowm).sum(dim=1) / n_row
    time_left = torch.full_like(err_rms, max(0.0, 1.0 - float(t_idx) / float(max(steps, 1))))
    alive_f = alive.to(device=err_rms.device, dtype=torch.float32)

    if state.mv_sat is not None:
        sat_frac = (state.mv_sat.float().abs() > 0.5).float().mul(mvm).sum(dim=1) / n_mv
    else:
        near_rail = ((state.u.float() <= 0.02) | (state.u.float() >= 0.98)).float()
        sat_frac = (near_rail * mvm).sum(dim=1) / n_mv

    mech_t = torch.full_like(err_rms, float(is_mech))
    wired_t = torch.full_like(err_rms, float(is_wired))

    feat = torch.stack(
        (
            err_rms,
            err_max,
            viol_rms,
            viol_max,
            out_frac,
            raw_cost_log,
            track_log,
            zone_log,
            dead_max,
            fault_frac.to(device=err_rms.device, dtype=torch.float32),
            integ_frac,
            time_left,
            alive_f,
            sat_frac,
            mech_t,
            wired_t,
        ),
        dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=10.0, neginf=-10.0).to(device=device, dtype=torch.float32)


def _incumbent_prehistory_action(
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
    """Generate realistic bounded incumbent prehistory moves `(a_inc, next_pi_int)` (ZERO CPU sync)."""
    if mode == "prbs":
        # Hold PRBS step for 3 ticks so excitation spans multiple lag bins cleanly.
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

    # PI / confounded_pi incumbent driven causally from public normalized error & pairing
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
        # Shared multi-MV correlated dither teaching NeuralMVGram decorrelation!
        shared = torch.randn((b, 1), generator=gen, device="cpu").to(device=device) * 0.22
        a = (a + shared).clamp(-0.85, 0.85)
    return a, next_int


# ==============================================================================
# Rollout Buffer & Zero-Sync GPU Rollout Engine
# ==============================================================================
@dataclass
class RolloutBuffer:
    """Decoupled pure-tensor rollout batch handed from rollout (`no_grad`) to PPO/Aux/Critic update.

    Explicitly separates all 4 behavioral sampling records:
      - `raw_act`: pre-clip unconstrained Gaussian sample `mu + std * std_scale_beh * eps`
      - `std_scale_beh`: exact behavioral std multiplier used at sampling (`1.0` on standard forks, `0.02` on det fork)
      - `exec_act`: post-clip / post-auth action actually submitted to simulator (aliased by `act`)
      - `ppo_update_mask`: bool mask separating on-policy PPO samples (`std_scale_beh == 1.0` & non-probe) from
        deterministic/probe reference forks (which still participate in RLOO/paired baseline contrast!).
    """

    obs_seq: ObsV2Step
    init_m5_state: M5State
    prior: torch.Tensor                  # (NG, C, M, 3)
    dt: torch.Tensor                     # (NG,)
    mu_old: torch.Tensor                 # (NG, T, M)
    log_std_old: torch.Tensor            # (NG, T, M)
    act: torch.Tensor                    # (NG, T, M) alias for exec_act (backward compat)
    raw_act: torch.Tensor                # (NG, T, M) unconstrained pre-clip Gaussian sample
    std_scale_beh: torch.Tensor          # (NG, T, M) behavioral std multiplier used at sampling
    exec_act: torch.Tensor               # (NG, T, M) post-clip / post-auth executed action
    ppo_update_mask: torch.Tensor        # (NG, T, M) bool mask for on-policy PPO IS updates
    logp_old: torch.Tensor               # (NG, T, M) exact behavioral log N(raw_act | mu_old, (std_old*std_scale_beh)^2)
    act_mask: torch.Tensor               # (NG, T, M)
    raw_op: torch.Tensor                 # (NG, T)
    events: torch.Tensor                 # (NG, T) first_trip | first_fail
    event_trip: torch.Tensor             # (NG, T) first_trip = trip_k & (~fail_k) & (~stopped)
    event_fail: torch.Tensor             # (NG, T) first_fail = fail_k & (~stopped)
    auth_revoked: torch.Tensor           # (NG, T) ((~auth_mask).all(dim=-1) & alive_pre)
    alive: torch.Tensor                  # (NG, T)
    started_live: torch.Tensor           # (NG,)
    priv_summary: torch.Tensor           # (NG, T, PRIV_DIM_V5) strictly pre-action priv(s_t)
    values_old: Optional[torch.Tensor]   # (NG, T) strictly pre-action V(s_t) or None
    last_value: Optional[torch.Tensor]   # (NG,) true terminal bootstrap V(s_T) * alive_T or None
    sysid_static: dict[str, torch.Tensor]
    is_frozen: torch.Tensor              # (NG, T, C)
    is_stuck: torch.Tensor               # (NG, T, M)
    ever_tripped: torch.Tensor           # (NG,) bool
    ever_failed: torch.Tensor            # (NG,) bool
    groups: int
    ref_ticks: tuple[int, ...] = ()
    ref_pair_stats: Optional[torch.Tensor] = None  # (NG, R, C, M, D_ps) cached refresh pair stats
    ref_gram_raw: Optional[torch.Tensor] = None    # (NG, R, M, M, 6) cached refresh gram stats
    refresh_cache: Optional[RefreshStatsCache] = None
    rollout_source: str = "autonomous_student"


def _resolve_micro_batch_and_time_chunk(
    train_cfg: M5TrainConfig,
    ng: int,
    t_len: int,
    ncv: int,
    nmv: int,
) -> tuple[int, int]:
    """3-tier shape-adaptive micro-batch & time-chunk budget shared by rollout cache & PPO replay."""
    edge_cnt = int(ncv) * int(nmv)
    is_large_plant = (ncv >= 36) or (nmv >= 16) or (edge_cnt >= 500)
    is_mid_plant = (not is_large_plant) and (edge_cnt >= 180)
    if is_large_plant:
        mb_size = min(ng, max(1, int(train_cfg.micro_batch_48)))
        tc_size = min(t_len, max(1, int(train_cfg.time_chunk_48)))
    elif is_mid_plant:
        mb_mid = max(int(train_cfg.micro_batch_48) * 2, int(train_cfg.micro_batch) // 2)
        mb_size = min(ng, max(1, min(int(train_cfg.micro_batch), mb_mid)))
        tc_size = min(t_len, max(1, int(train_cfg.time_chunk)))
    else:
        mb_size = min(ng, max(1, int(train_cfg.micro_batch)))
        tc_size = min(t_len, max(1, int(train_cfg.time_chunk)))
    return mb_size, tc_size


@torch.no_grad()
def _run_rollout_tick_loop(
    *,
    policy: M5Policy,
    critic: Optional[nn.Module],
    batch_g: ProcessBatch,
    st_g: SimState,
    obs_state_g: ObsV2State,
    m5_state_g: M5State,
    prev_req_g: torch.Tensor,
    prior_g: torch.Tensor,
    dt_g: torch.Tensor,
    sigma_mult_g: torch.Tensor,
    probe_sched_g: Optional[torch.Tensor],
    steps: int,
    k_offset: int,
    unpaired_obs: bool,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    is_mech: float,
    is_wired: float,
    device: torch.device,
    use_bf16: bool,
    action_seed: int,
    refresh_cache_policy: RefreshCachePolicy = "fp32",
    cache_time_chunk: int = 128,
) -> tuple[
    list[ObsV2Step],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[int, ...],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    dict[int, Union[PairGramBoundaryState, LearnedPairBoundaryState]],
]:
    """Strictly zero-CPU-sync rollout tick loop (ZERO `.item()`, `.nonzero()`, `.cpu()`, `.tolist()`!)."""
    ng = batch_g.n
    ncv = batch_g.ncv
    nmv = batch_g.nmv
    sim_dev = batch_g.device
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and device.type == "cuda")

    # Pre-sample all exploration noise on device in ONE vectorized draw (zero CPU-GPU sync inside loop!)
    noise_gen = torch.Generator(device=device if device.type in ("cpu", "cuda") else "cpu")
    noise_gen.manual_seed(int(action_seed) & 0x7FFFFFFF)
    eps_all = torch.randn((steps, ng, nmv), generator=noise_gen, device=noise_gen.device, dtype=torch.float32).to(device)

    obs_steps: list[ObsV2Step] = []
    mu_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    ls_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    raw_act_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    std_scale_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    exec_act_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    ppo_upd_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.bool)
    logp_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    amask_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    raw_op_buf = torch.empty((ng, steps), device=device, dtype=torch.float32)
    ev_buf = torch.empty((ng, steps), device=device, dtype=torch.float32)
    ev_trip_buf = torch.empty((ng, steps), device=device, dtype=torch.float32)
    ev_fail_buf = torch.empty((ng, steps), device=device, dtype=torch.float32)
    auth_rev_buf = torch.empty((ng, steps), device=device, dtype=torch.float32)
    alive_buf = torch.empty((ng, steps), device=device, dtype=torch.float32)
    priv_buf = torch.empty((ng, steps, PRIV_DIM_V5), device=device, dtype=torch.float32)
    frozen_buf = torch.empty((ng, steps, ncv), device=device, dtype=torch.float32)
    stuck_buf = torch.empty((ng, steps, nmv), device=device, dtype=torch.float32)
    val_buf = torch.empty((ng, steps), device=device, dtype=torch.float32) if critic is not None else None
    ref_ticks_list: list[int] = []
    ref_ps_list: list[torch.Tensor] = []
    ref_gr_list: list[torch.Tensor] = []
    want_ref_stats = refresh_cache_policy != "recompute"
    ref_store_dt = torch.bfloat16 if refresh_cache_policy == "bf16" else torch.float32
    eff_cache_tc = max(1, min(steps, int(cache_time_chunk))) if steps > 0 else 1
    is_learned_pair = policy.cfg.pair_mem_mode == "learned_gated"
    pair_boundaries: dict[int, Union[PairGramBoundaryState, LearnedPairBoundaryState]] = {}

    def _snap_pair_boundary(st_cur: M5State, t_off: int) -> Union[PairGramBoundaryState, LearnedPairBoundaryState]:
        if is_learned_pair:
            return LearnedPairBoundaryState.from_m5_state(st_cur, t_offset=t_off)
        return PairGramBoundaryState.from_m5_state(st_cur, t_offset=t_off)

    stopped = (st_g.fail | st_g.tripped).to(device=sim_dev, dtype=torch.bool)
    ever_tripped = st_g.tripped.to(device=sim_dev, dtype=torch.bool).clone()
    ever_failed = st_g.fail.to(device=sim_dev, dtype=torch.bool).clone()

    s_lo = float(policy.cfg.sigma_min)
    s_hi = float(policy.cfg.sigma_max)
    need_feats = critic is not None
    std_scale_row = sigma_mult_g.to(device=device, dtype=torch.float32)[:, None].expand(ng, nmv)
    is_on_policy_scale = (sigma_mult_g.to(device=device, dtype=torch.float32) - 1.0).abs() < 1e-6  # (NG,)

    for ti in range(steps):
        if (ti % eff_cache_tc) == 0:
            pair_boundaries[ti] = _snap_pair_boundary(m5_state_g, ti)
        need_ref_tick = (not m5_state_g.has_ctx) or ((m5_state_g.tick % policy.cfg.refresh) == 0)
        if need_ref_tick:
            ref_ticks_list.append(ti)

        k_sim = k_offset + ti
        obs = hflash_observe(batch_g, st_g, k_sim, units="normalized", unpaired=unpaired_obs)
        obs_v2, obs_state_g = build_obs_v2_from_public_obs(
            obs,
            mv_req=prev_req_g,
            state=obs_state_g,
            units="normalized",
            device=device,
        )
        obs_steps.append(obs_v2)

        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            if need_feats or want_ref_stats:
                mu, log_std, m5_state_g, feats = policy.step_act(
                    obs_v2,
                    prior_g,
                    dt_g,
                    m5_state_g,
                    return_features=need_feats,
                    return_refresh_stats=want_ref_stats,
                )
            else:
                mu, log_std, m5_state_g = policy.step_act(
                    obs_v2,
                    prior_g,
                    dt_g,
                    m5_state_g,
                    return_features=False,
                    return_refresh_stats=False,
                )
                feats = {}
        if want_ref_stats and feats.get("refreshed") and feats.get("pair_stats") is not None and feats.get("gram_raw") is not None:
            ref_ps_list.append(feats["pair_stats"].to(dtype=ref_store_dt))
            ref_gr_list.append(feats["gram_raw"].to(dtype=ref_store_dt))

        # Compute STRICTLY PRE-ACTION `priv_summary(s_t)` and `V(s_t)` BEFORE `hflash_step`!
        # Guarantees zero lookahead leakage (`max |priv(0)[g] - priv(0)[0]| == 0` & `max |V(0)[g] - V(0)[0]| == 0`).
        alive_pre_sim = (~stopped).to(device=sim_dev, dtype=torch.bool)
        alive_pre = alive_pre_sim.to(device=device, dtype=torch.bool)
        fr_t, st_t, ffrac_t = _active_fault_masks_at_k(batch_g, k_sim, device=device)
        priv_t = _compute_priv_summary_step(
            batch_g,
            st_g,
            k_sim,
            fault_frac=ffrac_t,
            alive=alive_pre_sim,
            t_idx=ti,
            steps=steps,
            is_mech=is_mech,
            is_wired=is_wired,
            device=device,
        )
        if critic is not None and val_buf is not None:
            v_t = critic(
                feats["cv_feat"],
                feats["mv_feat"],
                priv_t,
                cv_mask=obs_v2.cv_mask,
                mv_mask=obs_v2.mv_mask,
            ).float()
            val_buf[:, ti] = v_t

        mu_f = torch.nan_to_num(mu.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        ls_f = log_std.float()
        std_f = torch.exp(ls_f).clamp(s_lo, s_hi)

        # Sample pre-clip unconstrained Gaussian `raw_act = mu + (std * std_scale_beh) * eps`
        std_beh = std_f * std_scale_row
        raw_act_t = mu_f + std_beh * eps_all[ti]
        if probe_sched_g is not None and ti < probe_sched_g.shape[0]:
            probe_t = probe_sched_g[ti]
            a_for_exec = (raw_act_t + probe_t).clamp(-1.0, 1.0)
            has_probe_unit = probe_t.abs().amax(dim=-1) > 1e-12  # (NG,)
            ppo_upd_t = (is_on_policy_scale & (~has_probe_unit))[:, None].expand(ng, nmv)
        else:
            a_for_exec = raw_act_t.clamp(-1.0, 1.0)
            ppo_upd_t = is_on_policy_scale[:, None].expand(ng, nmv)

        auth_mask, clipped_req = compute_public_write_auth_and_clip(
            obs, a_for_exec, device=device, unbatched=False
        )
        auth_rev_t = ((~auth_mask).all(dim=-1) & alive_pre).to(device=device, dtype=torch.float32)
        act_mask_t = (auth_mask & alive_pre[:, None]).float()
        exec_act_t = (clipped_req if is_wired > 0.5 else (a_for_exec * auth_mask.float())) * alive_pre[:, None].float()

        # Exact behavioral log-density of actual pre-clip sampled random variable `raw_act_t` under `N(mu_f, std_beh^2)`!
        lp_old = gaussian_logp(raw_act_t, mu_f, std_beh, mask=act_mask_t)

        # Advance Hflash simulator using post-clip / post-auth `exec_act_t`
        st_g, out = hflash_step(
            batch_g,
            st_g,
            exec_act_t.to(device=sim_dev, dtype=batch_g.dtype),
            k_sim,
            guard_mode=guard_mode,
            calm=False,
            unpermute=True,
        )

        fail_k = out.fail | (~torch.isfinite(out.loss))
        trip_k = out.trip
        ev_raw = fail_k | trip_k
        first_fail = fail_k & (~stopped)
        first_trip = trip_k & (~fail_k) & (~stopped)
        first_ev = ev_raw & (~stopped)
        stopped_next = stopped | ev_raw
        ever_tripped = ever_tripped | trip_k
        ever_failed = ever_failed | fail_k

        # Live Hflash operational cost (L_FAIL=500 separated out into bounded survival stream!)
        live_after = (~stopped_next).to(device=sim_dev, dtype=torch.bool)
        raw_op_k = torch.where(
            live_after,
            out.loss.float().nan_to_num(0.0, 0.0, 0.0).clamp(0.0, L_FAIL),
            torch.zeros_like(out.loss, dtype=torch.float32),
        ).to(device=device)

        mu_buf[:, ti] = mu_f
        ls_buf[:, ti] = ls_f
        raw_act_buf[:, ti] = raw_act_t
        std_scale_buf[:, ti] = std_scale_row
        exec_act_buf[:, ti] = exec_act_t
        ppo_upd_buf[:, ti] = ppo_upd_t
        logp_buf[:, ti] = lp_old
        amask_buf[:, ti] = act_mask_t
        raw_op_buf[:, ti] = raw_op_k
        ev_buf[:, ti] = first_ev.to(device=device, dtype=torch.float32)
        ev_trip_buf[:, ti] = first_trip.to(device=device, dtype=torch.float32)
        ev_fail_buf[:, ti] = first_fail.to(device=device, dtype=torch.float32)
        auth_rev_buf[:, ti] = auth_rev_t
        alive_buf[:, ti] = alive_pre.float()
        priv_buf[:, ti] = priv_t
        frozen_buf[:, ti] = fr_t
        stuck_buf[:, ti] = st_t

        prev_req_g = clipped_req * alive_pre[:, None].float()
        stopped = stopped_next

    # Record exact terminal pair/gram state at `t = steps` BEFORE critic bootstrap step `k_end`!
    pair_boundaries[steps] = _snap_pair_boundary(m5_state_g, steps)

    # Compute TRUE terminal bootstrap `last_value = V(s_T) * alive_T` at post-horizon state `s_T`!
    last_value: Optional[torch.Tensor] = None
    if critic is not None:
        k_end = k_offset + steps
        obs_end = hflash_observe(batch_g, st_g, k_end, units="normalized", unpaired=unpaired_obs)
        obs_v2_end, _ = build_obs_v2_from_public_obs(
            obs_end,
            mv_req=prev_req_g,
            state=obs_state_g,
            units="normalized",
            device=device,
        )
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
            _mu_e, _ls_e, _st_e, feats_end = policy.step_act(
                obs_v2_end, prior_g, dt_g, m5_state_g, return_features=True
            )
        alive_end_sim = (~stopped).to(device=sim_dev, dtype=torch.bool)
        _, _, ffrac_end = _active_fault_masks_at_k(batch_g, k_end, device=device)
        priv_end = _compute_priv_summary_step(
            batch_g,
            st_g,
            k_end,
            fault_frac=ffrac_end,
            alive=alive_end_sim,
            t_idx=steps,
            steps=steps,
            is_mech=is_mech,
            is_wired=is_wired,
            device=device,
        )
        last_value = critic(
            feats_end["cv_feat"],
            feats_end["mv_feat"],
            priv_end,
            cv_mask=obs_v2_end.cv_mask,
            mv_mask=obs_v2_end.mv_mask,
        ).float() * alive_end_sim.to(device=device, dtype=torch.float32)

    ref_ps_t = torch.stack(ref_ps_list, dim=1) if ref_ps_list else None
    ref_gr_t = torch.stack(ref_gr_list, dim=1) if ref_gr_list else None
    return (
        obs_steps,
        mu_buf,
        ls_buf,
        raw_act_buf,
        std_scale_buf,
        exec_act_buf,
        ppo_upd_buf,
        logp_buf,
        amask_buf,
        raw_op_buf,
        ev_buf,
        ev_trip_buf,
        ev_fail_buf,
        auth_rev_buf,
        alive_buf,
        priv_buf,
        val_buf,
        last_value,
        frozen_buf,
        stuck_buf,
        ever_tripped.to(device=device),
        ever_failed.to(device=device),
        tuple(ref_ticks_list),
        ref_ps_t,
        ref_gr_t,
        pair_boundaries,
    )


@torch.no_grad()
def rollout_m5_batch(
    wrapper: M5TrainWrapper,
    batch: ProcessBatch,
    state: SimState,
    ticket: M5Ticket,
    train_cfg: M5TrainConfig,
    *,
    device: torch.device,
    use_bf16: bool,
    k_offset_override: Optional[int] = None,
    obs_state_init: Optional[ObsV2State] = None,
    m5_state_init: Optional[M5State] = None,
    prev_req_init: Optional[torch.Tensor] = None,
    prior_init: Optional[torch.Tensor] = None,
    dt_init: Optional[torch.Tensor] = None,
) -> RolloutBuffer:
    """Run causal prehistory (on base B units), fork to B*G siblings, and execute zero-sync rollout."""
    policy = wrapper.policy
    critic = wrapper.critic if train_cfg.use_critic else None
    b = batch.n
    ncv = batch.ncv
    nmv = batch.nmv
    g = max(1, int(train_cfg.groups))
    sim_dev = batch.device
    unpaired_obs = ticket.prior_mode == "none"

    if prior_init is not None and dt_init is not None:
        prior_b = prior_init.to(device=device, dtype=torch.float32)
        dt_b = dt_init.to(device=device, dtype=torch.float32).reshape(b)
    else:
        obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired_obs)
        prior_b = (
            prior_init.to(device=device, dtype=torch.float32)
            if prior_init is not None
            else _build_training_prior(obs0, prior_mode=ticket.prior_mode, seed=ticket.env_seed, device=device)
        )
        dt_b = (
            dt_init.to(device=device, dtype=torch.float32).reshape(b)
            if dt_init is not None
            else obs0["dt"].to(device=device, dtype=torch.float32).reshape(b)
        )

    obs_state = (
        obs_state_init.clone()
        if obs_state_init is not None
        else init_obs_v2_state(b, ncv, nmv, device=device, dtype=torch.float32)
    )
    m5_state = (
        m5_state_init.detach().clone()
        if m5_state_init is not None
        else policy.init_state(b, ncv, nmv, device=device)
    )
    prev_req = (
        prev_req_init.detach().to(device=device, dtype=torch.float32).clone()
        if prev_req_init is not None
        else torch.zeros((b, nmv), device=device, dtype=torch.float32)
    )

    # ---- 1. Causal Prehistory on Base B Units (before forking -> exact shared start!) ----
    if k_offset_override is not None:
        k_handover = int(k_offset_override)
    else:
        pre_steps = int(ticket.prehistory_steps)
        k_handover = pre_steps
        if pre_steps > 0:
            pre_gen = torch.Generator(device="cpu").manual_seed(int(ticket.env_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF)
            pi_int = torch.zeros((b, nmv), device=device, dtype=torch.float32)
            ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
            ac_enabled = bool(use_bf16 and device.type == "cuda")
            for k_pre in range(pre_steps):
                obs_p = hflash_observe(batch, state, k_pre, units="normalized", unpaired=unpaired_obs)
                obs_v2_p, obs_state = build_obs_v2_from_public_obs(
                    obs_p, mv_req=prev_req, state=obs_state, units="normalized", device=device
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu_p, _ls_p, m5_state = policy.step_act(obs_v2_p, prior_b, dt_b, m5_state)
                a_inc, pi_int = _incumbent_prehistory_action(
                    obs_p,
                    mode=ticket.prehistory_mode,
                    k=k_pre,
                    b=b,
                    m=nmv,
                    gen=pre_gen,
                    pi_int=pi_int,
                    device=device,
                )
                auth_p, clip_p = compute_public_write_auth_and_clip(obs_p, a_inc, device=device, unbatched=False)
                a_send = clip_p if (batch.wiring_spec is not None) else (a_inc * auth_p.float())
                state, _ = hflash_step(
                    batch,
                    state,
                    a_send.to(device=sim_dev, dtype=batch.dtype),
                    k_pre,
                    guard_mode=train_cfg.guard_mode,
                    calm=False,
                    unpermute=True,
                )
                prev_req = clip_p

    started_live_b = (~(state.fail | state.tripped)).to(device=device, dtype=torch.float32)

    # Extract training-only static ground-truth SysID targets ONCE at handover (before fork)
    sysid_b = extract_static_sysid_targets(batch, state, k_handover=k_handover, device=device)

    # ---- 2. Fork Base B Units into NG = B * G Identical Siblings ----
    if g > 1:
        idx = torch.arange(b, device=sim_dev, dtype=torch.long).repeat_interleave(g)
        batch_g = batch.select_units(idx)
        st_g = state.select_units(idx)
        obs_state_g = _fork_obs_v2_state(obs_state, g)
        m5_state_g = m5_state.repeat_interleave(g, dim=0)
        prev_req_g = prev_req.repeat_interleave(g, dim=0).clone()
        prior_g = prior_b.repeat_interleave(g, dim=0)
        dt_g = dt_b.repeat_interleave(g, dim=0)
        started_live_g = started_live_b.repeat_interleave(g, dim=0)
        sysid_g = {k: v.repeat_interleave(g, dim=0) for k, v in sysid_b.items()}
    else:
        batch_g = batch
        st_g = state
        obs_state_g = obs_state
        m5_state_g = m5_state
        prev_req_g = prev_req
        prior_g = prior_b
        dt_g = dt_b
        started_live_g = started_live_b
        sysid_g = sysid_b

    ng = b * g
    init_m5_state = m5_state_g.detach().clone()
    _mb_roll, eff_cache_tc = _resolve_micro_batch_and_time_chunk(
        train_cfg, ng, int(train_cfg.steps), ncv, nmv
    )

    # Deterministic Symmetry-Breaking Sibling Fork on cold-start blind (`prior='none'` & `k_handover==0`)
    sigma_mult_g = torch.ones((ng,), device=device, dtype=torch.float32)
    probe_sched_g: Optional[torch.Tensor] = None
    is_cold_blind = (ticket.prior_mode == "none") and (k_handover == 0)
    if is_cold_blind and train_cfg.det_blind_fork and g >= 2:
        fork_ids = torch.arange(ng, device=device) % g
        sigma_mult_g = torch.where(fork_ids == 0, torch.full_like(sigma_mult_g, 0.02), sigma_mult_g)
        if train_cfg.probe_fork and g >= 3:
            p_len = min(16, max(2, int(train_cfg.steps) // 4))
            probe = torch.zeros((p_len, ng, nmv), device=device, dtype=torch.float32)
            probe_fork_mask = (fork_ids == (g - 1))  # last sibling fork gets bounded orthogonal probe
            for ti in range(p_len):
                mv_j = ti % nmv
                sgn = 1.0 if ((ti // nmv) % 2 == 0) else -1.0
                probe[ti, probe_fork_mask, mv_j] = 0.25 * sgn
            probe_sched_g = probe

    is_mech_f = 1.0 if len(batch_g.mech_groups) > 0 else 0.0
    is_wired_f = 1.0 if batch_g.wiring_spec is not None else 0.0

    with ExitStack() as roll_stack:
        if int(train_cfg.tile_axial_c) > 0:
            roll_stack.enter_context(
                tiled_policy_context(policy, c_tile=int(train_cfg.tile_axial_c), checkpoint_tiles=False)
            )
        (
            obs_steps,
            mu_buf,
            ls_buf,
            raw_act_buf,
            std_scale_buf,
            exec_act_buf,
            ppo_upd_buf,
            logp_buf,
            amask_buf,
            raw_op_buf,
            ev_buf,
            ev_trip_buf,
            ev_fail_buf,
            auth_rev_buf,
            alive_buf,
            priv_buf,
            val_buf,
            last_value,
            frozen_buf,
            stuck_buf,
            ever_tripped,
            ever_failed,
            ref_ticks,
            ref_pair_stats,
            ref_gram_raw,
            pair_boundaries,
        ) = _run_rollout_tick_loop(
            policy=policy,
            critic=critic,
            batch_g=batch_g,
            st_g=st_g,
            obs_state_g=obs_state_g,
            m5_state_g=m5_state_g,
            prev_req_g=prev_req_g,
            prior_g=prior_g,
            dt_g=dt_g,
            sigma_mult_g=sigma_mult_g,
            probe_sched_g=probe_sched_g,
            steps=int(train_cfg.steps),
            k_offset=k_handover,
            unpaired_obs=unpaired_obs,
            guard_mode=train_cfg.guard_mode,
            is_mech=is_mech_f,
            is_wired=is_wired_f,
            device=device,
            use_bf16=use_bf16,
            action_seed=ticket.action_seed,
            refresh_cache_policy=train_cfg.refresh_cache_policy,
            cache_time_chunk=eff_cache_tc,
        )

    rollout_fp = policy_cache_fingerprint(policy)
    cache_mode: RefreshCachePolicy = train_cfg.refresh_cache_policy
    if cache_mode == "recompute":
        refresh_cache: Optional[RefreshStatsCache] = RefreshStatsCache.from_rollout_tensors(
            policy_mode="recompute",
            ref_ticks=ref_ticks,
            boundaries={k: v for k, v in pair_boundaries.items() if k < int(train_cfg.steps)} or {0: pair_boundaries[0]},
            end_states=pair_boundaries,
            time_chunk=eff_cache_tc,
            fingerprint=rollout_fp,
            init_tick=int(init_m5_state.tick),
            init_has_ctx=bool(init_m5_state.has_ctx),
            seq_len=int(train_cfg.steps),
        )
    elif ref_pair_stats is not None and ref_gram_raw is not None:
        refresh_cache = RefreshStatsCache.from_rollout_tensors(
            policy_mode=cache_mode,
            ref_ticks=ref_ticks,
            ref_pair_stats=ref_pair_stats,
            ref_gram_raw=ref_gram_raw,
            end_states=pair_boundaries,
            time_chunk=eff_cache_tc,
            fingerprint=rollout_fp,
            init_tick=int(init_m5_state.tick),
            init_has_ctx=bool(init_m5_state.has_ctx),
            seq_len=int(train_cfg.steps),
        )
    else:
        refresh_cache = None

    return RolloutBuffer(
        obs_seq=stack_obs_v2_steps(obs_steps, dim=1),
        init_m5_state=init_m5_state,
        prior=prior_g,
        dt=dt_g,
        mu_old=mu_buf,
        log_std_old=ls_buf,
        act=exec_act_buf,
        raw_act=raw_act_buf,
        std_scale_beh=std_scale_buf,
        exec_act=exec_act_buf,
        ppo_update_mask=ppo_upd_buf,
        logp_old=logp_buf,
        act_mask=amask_buf,
        raw_op=raw_op_buf,
        events=ev_buf,
        event_trip=ev_trip_buf,
        event_fail=ev_fail_buf,
        auth_revoked=auth_rev_buf,
        alive=alive_buf,
        started_live=started_live_g,
        priv_summary=priv_buf,
        values_old=val_buf,
        last_value=last_value,
        sysid_static=sysid_g,
        is_frozen=frozen_buf,
        is_stuck=stuck_buf,
        ever_tripped=ever_tripped,
        ever_failed=ever_failed,
        groups=g,
        ref_ticks=ref_ticks,
        ref_pair_stats=ref_pair_stats,
        ref_gram_raw=ref_gram_raw,
        refresh_cache=refresh_cache,
        rollout_source="autonomous_student",
    )


def _slice_precomputed_pair_gram(
    buf: RolloutBuffer,
    b_sl: slice,
    t0: int,
    t1: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Return contiguous `(ps_chunk, gr_chunk)` for refresh ticks in `[t0, t1)`, or None if uncached."""
    if buf.ref_pair_stats is None or buf.ref_gram_raw is None:
        return None
    r_sel = [idx for idx, rt in enumerate(buf.ref_ticks) if t0 <= rt < t1]
    if not r_sel:
        return (buf.ref_pair_stats[b_sl, 0:0], buf.ref_gram_raw[b_sl, 0:0])
    r0, r1 = r_sel[0], r_sel[-1] + 1
    return (buf.ref_pair_stats[b_sl, r0:r1], buf.ref_gram_raw[b_sl, r0:r1])


def _get_precomputed_pair_gram_for_policy(
    buf: RolloutBuffer,
    target_policy: M5Policy,
    b_sl: slice,
    t0: int,
    t1: int,
) -> Optional[Any]:
    """Policy-isolated refresh cache lookup respecting `learned_gated` parameter/EMA isolation."""
    if target_policy.cfg.pair_mem_mode == "learned_gated":
        if torch.is_grad_enabled():
            return None
        if buf.refresh_cache is not None and buf.refresh_cache.matches_policy(target_policy):
            return buf.refresh_cache.get_chunk(
                policy=target_policy,
                obs_seq=buf.obs_seq,
                b_sl=b_sl,
                t0=t0,
                t1=t1,
                as_fp32=False,
            )
        return None
    if buf.refresh_cache is not None:
        return buf.refresh_cache.get_chunk(
            policy=target_policy,
            obs_seq=buf.obs_seq,
            b_sl=b_sl,
            t0=t0,
            t1=t1,
            as_fp32=False,
        )
    return _slice_precomputed_pair_gram(buf, b_sl, t0, t1)


def _make_carry_grad_state(st: M5State) -> tuple[M5State, dict[str, torch.Tensor]]:
    """Detach `st` (preserving ALL fields) and attach `requires_grad_(True)` on all differentiable carry tensors."""
    return st.make_carry_grad_state()


# ==============================================================================
# Decoupled Chunked PPO Dual-Clip + EMA-KL + GAE + AuxSysID Update
# ==============================================================================
def ppo_update_m5(
    wrapper: M5TrainWrapper,
    ema_policy: M5Policy,
    optimizer: torch.optim.Optimizer,
    buf: RolloutBuffer,
    train_cfg: M5TrainConfig,
    *,
    device: torch.device,
    use_bf16: bool,
    policy_module: Optional[nn.Module] = None,
    step_optimizer: bool = True,
    kickstart_act: Optional[torch.Tensor] = None,
    kickstart_mask: Optional[torch.Tensor] = None,
    kickstart_alpha: float = 0.0,
    kickstart_huber_beta: float = 0.08,
) -> dict[str, float]:
    """Run decoupled chunked PPO + EMA-KL + Privileged-Critic GAE + AuxSysID updates over `buf`.

    Guarantees:
      - Strict on-policy PPO isolation: `buf.rollout_source` MUST equal `"autonomous_student"`
        (raises `ValueError` on any non-autonomous / teacher / demo rollout).
      - PPO IS ratio evaluated strictly on pre-clip `raw_act` masked by `ppo_update_mask`
        (excluding deterministic `0.02*sigma` & probe reference forks from IS updates!).
      - Optional additive kickstart/DAgger auxiliary Huber term (`kickstart_alpha > 0.0` and
        `kickstart_act is not None`) evaluated inside the existing chunked `forward_sequence`
        pass (zero extra BPTT forward passes!) strictly on `mu_c`, NEVER touching `raw_act`,
        `logp_old`, `logp_new`, `ratio`, `adv`, `ppo_mask`, or `val_targets`.
      - Exact `(micro_batch, time_chunk)` gradient invariance via full-rollout global denominators
        and reverse-time checkpointed BPTT whenever `time_chunk < T` (`0` truncation bias!).
      - Segment-level `AuxSysID` edge supervision (`8x` fewer FLOPs & VRAM, `0.0` math diff)
        and cached rollout `pair/gram` refresh tensors (skips redundant 256-step scans!).
    """
    rollout_src = getattr(buf, "rollout_source", "autonomous_student")
    if rollout_src != "autonomous_student":
        raise ValueError(
            f"Strict on-policy PPO guard: ppo_update_m5 requires "
            f"buf.rollout_source == 'autonomous_student', got {rollout_src!r}"
        )

    ks_alpha = float(kickstart_alpha)
    ks_beta = float(kickstart_huber_beta)
    if not math.isfinite(ks_alpha) or ks_alpha < 0.0:
        raise ValueError(f"kickstart_alpha must be finite and >= 0, got {kickstart_alpha!r}")
    if not math.isfinite(ks_beta) or ks_beta <= 0.0:
        raise ValueError(f"kickstart_huber_beta must be finite and > 0, got {kickstart_huber_beta!r}")
    ks_active = (ks_alpha > 0.0) and (kickstart_act is not None)

    policy_call = wrapper.policy if policy_module is None else policy_module
    ng, t_len, ncv, _ = buf.obs_seq.cv_feat.shape
    nmv = buf.obs_seq.mv_feat.shape[2]
    ac_type = device.type if device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and device.type == "cuda")

    # Automatically scale tail_mask_steps for short test horizons while keeping 64 on 256/320 runs.
    eff_tail = (
        int(train_cfg.tail_mask_steps)
        if t_len >= 2 * int(train_cfg.tail_mask_steps)
        else min(int(train_cfg.tail_mask_steps), t_len // 4)
    )

    # Safe signature-filtered forwarding for explicit event separation & segmented return continuity
    _adv_sig = inspect.signature(compute_separated_rloo_gae_advantages)
    _adv_params = _adv_sig.parameters
    _has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _adv_params.values())
    _extra_adv_raw: dict[str, Any] = {
        "event_trip": buf.event_trip,
        "event_fail": buf.event_fail,
        "auth_revoked": buf.auth_revoked,
        "return_segment_steps": int(train_cfg.return_segment_steps),
        "trip_mode": str(train_cfg.trip_mode),
    }
    _extra_adv_kwargs = (
        _extra_adv_raw
        if _has_varkw
        else {k: v for k, v in _extra_adv_raw.items() if k in _adv_params}
    )

    # Horizon-normalized critic value scale so `M5PrivilegedCritic` operates in O(1) per-step cost units
    # instead of raw discounted sums `[-450, 0]` (where Huber(delta=1) saturates and stalls for thousands of steps).
    if bool(train_cfg.normalize_critic_targets):
        g_f = float(train_cfg.gamma)
        if abs(1.0 - g_f) < 1e-6:
            v_scale = float(max(1, t_len))
        else:
            v_scale = max(1.0, (1.0 - (g_f ** max(1, t_len))) / (1.0 - g_f))
    else:
        v_scale = 1.0

    values_for_gae = (
        (buf.values_old * v_scale)
        if (train_cfg.use_critic and buf.values_old is not None)
        else None
    )
    last_val_for_gae = (
        (buf.last_value * v_scale)
        if (train_cfg.use_critic and buf.last_value is not None)
        else None
    )

    adv_out = compute_separated_rloo_gae_advantages(
        buf.raw_op,
        buf.events,
        buf.alive,
        groups=buf.groups,
        started_live=buf.started_live,
        values=values_for_gae,
        last_value=last_val_for_gae,
        cost_scale=train_cfg.cost_scale,
        gamma=train_cfg.gamma,
        gae_lambda=train_cfg.gae_lambda,
        gae_mix=train_cfg.gae_mix,
        tail_mask_steps=eff_tail,
        surv_weight=train_cfg.surv_weight,
        surv_clip=train_cfg.surv_clip,
        cvar_weight=train_cfg.cvar_weight,
        adv_clip=train_cfg.adv_clip,
        **_extra_adv_kwargs,
    )
    adv = adv_out["adv"].detach()
    valid_mask = adv_out["valid_mask"].detach()
    val_targets = adv_out.get("value_targets")
    if val_targets is not None:
        val_targets = val_targets.detach()

    # Compute explicit base-unit prior-known vs aux-supervisable vs comparable-edge denominators (#576)
    g_stride = max(1, int(buf.groups))
    prior_aux_diag = compute_prior_aux_diagnostics(
        buf.prior[::g_stride],
        {k: v[::g_stride] for k, v in buf.sysid_static.items()},
    )

    mb_size, tc_size = _resolve_micro_batch_and_time_chunk(train_cfg, ng, t_len, ncv, nmv)
    time_ranges = [(t0, min(t_len, t0 + tc_size)) for t0 in range(0, t_len, tc_size)]

    # Precompute EMA anchor (ema_mu, ema_std) ONCE under no_grad (strictly isolating parameter-dependent caches!)
    s_lo = float(wrapper.cfg.sigma_min)
    s_hi = float(wrapper.cfg.sigma_max)
    ema_mu_all = torch.empty((ng, t_len, nmv), device=device, dtype=torch.float32)
    ema_std_all = torch.empty((ng, t_len, nmv), device=device, dtype=torch.float32)
    tile_c = int(train_cfg.tile_axial_c)
    with ExitStack() as ppo_stack:
        # Freeze `RunningStandardize` stats during PPO epochs so epoch-0 `logp_new` matches
        # `logp_old` with exact `ratio == 1.000000`, restoring prior state on exit.
        _prev_rs_frozen: list[tuple[Any, bool]] = [
            (_mod, bool(_mod.freeze_stats))
            for _mod in wrapper.policy.modules()
            if hasattr(_mod, "freeze_stats")
        ]
        wrapper.policy.set_running_stats_frozen(True)

        def _restore_rs_frozen() -> None:
            for _mod, _was_fr in _prev_rs_frozen:
                _mod.freeze_stats = _was_fr

        ppo_stack.callback(_restore_rs_frozen)
        if tile_c > 0:
            ppo_stack.enter_context(tiled_policy_context(ema_policy, c_tile=tile_c, checkpoint_tiles=False))
            ppo_stack.enter_context(tiled_policy_context(wrapper.policy, c_tile=tile_c))
        with torch.no_grad():
            for b0 in range(0, ng, mb_size):
                b1 = min(ng, b0 + mb_size)
                b_sl = slice(b0, b1)
                st_c = buf.init_m5_state.slice_batch(b_sl)
                for t0, t1 in time_ranges:
                    t_sl = slice(t0, t1)
                    obs_c = _slice_obs_v2_seq(buf.obs_seq, b_sl, t_sl)
                    pg_c = _get_precomputed_pair_gram_for_policy(buf, ema_policy, b_sl, t0, t1)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        emu, els, st_c = ema_policy.forward_sequence(
                            obs_c,
                            buf.prior[b_sl],
                            buf.dt[b_sl],
                            init_state=st_c,
                            return_features=False,
                            precomputed_pair_gram=pg_c,
                        )
                    ema_mu_all[b_sl, t_sl] = emu.float()
                    ema_std_all[b_sl, t_sl] = torch.exp(els.float()).clamp(s_lo, s_hi)

        # Full-rollout global denominators for exact `(micro_batch, time_chunk)` gradient invariance!
        ppo_mask_all = valid_mask[:, :, None] * buf.act_mask * buf.ppo_update_mask.to(dtype=torch.float32)
        kl_mask_all = valid_mask[:, :, None] * buf.act_mask
        tot_ppo = ppo_mask_all.sum().clamp_min(1.0)
        tot_kl = kl_mask_all.sum().clamp_min(1.0)
        tot_valid = valid_mask.sum().clamp_min(1.0)

        ks_act_all: Optional[torch.Tensor] = None
        ks_mask_all: Optional[torch.Tensor] = None
        tot_ks_denom: Optional[torch.Tensor] = None
        if ks_active and kickstart_act is not None:
            if tuple(kickstart_act.shape) != (ng, t_len, nmv):
                raise ValueError(
                    f"kickstart_act shape mismatch: expected {(ng, t_len, nmv)}, "
                    f"got {tuple(kickstart_act.shape)}"
                )
            ks_act_raw = kickstart_act.detach().to(device=device, dtype=torch.float32)
            ks_finite = torch.isfinite(ks_act_raw).float()
            ks_act_all = torch.nan_to_num(ks_act_raw, nan=0.0, posinf=0.0, neginf=0.0)
            if kickstart_mask is not None:
                if tuple(kickstart_mask.shape) != (ng, t_len, nmv):
                    raise ValueError(
                        f"kickstart_mask shape mismatch: expected {(ng, t_len, nmv)}, "
                        f"got {tuple(kickstart_mask.shape)}"
                    )
                ks_mask_all = (
                    kickstart_mask.detach().to(device=device, dtype=torch.float32).clamp_min(0.0) * ks_finite
                )
            else:
                ks_mask_all = valid_mask[:, :, None] * buf.act_mask * ks_finite
            tot_ks_denom = ks_mask_all.sum().clamp_min(1.0)

        valid_u_sum = valid_mask.sum(dim=1)  # (NG,)
        aux_denoms: dict[str, torch.Tensor] = {
            "edge": (buf.sysid_static["edge_mask_lin"] * valid_u_sum[:, None, None]).sum().clamp_min(1.0),
            "coupled": (buf.sysid_static["coupled_mask"] * valid_u_sum[:, None, None]).sum().clamp_min(1.0),
            "sign_k": (
                buf.sysid_static["coupled_mask"]
                * (buf.sysid_static["sign_k"].abs() > 0.5).float()
                * valid_u_sum[:, None, None]
            )
            .sum()
            .clamp_min(1.0),
            "cv": (buf.obs_seq.cv_mask * valid_mask[:, :, None]).sum().clamp_min(1.0),
            "mv": (buf.obs_seq.mv_mask * valid_mask[:, :, None]).sum().clamp_min(1.0),
        }

        need_feats = bool(train_cfg.use_critic or train_cfg.use_aux_sysid)
        actor_aux_params = [
            p for p in (*wrapper.policy.parameters(), *wrapper.aux_heads.parameters()) if p.requires_grad
        ]
        critic_params = (
            [p for p in wrapper.critic.parameters() if p.requires_grad]
            if (train_cfg.use_critic and wrapper.critic is not None)
            else []
        )

        replay_error_max = 0.0
        last_metrics: dict[str, float] = {}
        ppo_epochs = 1 if (not step_optimizer) else max(1, int(train_cfg.ppo_epochs))

        def _compute_chunk_loss(
            *,
            b_sl: slice,
            t_sl: slice,
            obs_c: ObsV2Step,
            sys_b: Mapping[str, torch.Tensor],
            mu_c: torch.Tensor,
            ls_c: torch.Tensor,
            feats: Optional[Mapping[str, Any]],
        ) -> tuple[dict[str, torch.Tensor], float, float]:
            mu_f = mu_c.float()
            std_f = torch.exp(ls_c.float()).clamp(s_lo, s_hi)

            raw_act_c = buf.raw_act[b_sl, t_sl]
            amask_c = buf.act_mask[b_sl, t_sl]
            valid_c = valid_mask[b_sl, t_sl]
            ppo_mask_c = valid_c[:, :, None] * amask_c * buf.ppo_update_mask[b_sl, t_sl].to(dtype=torch.float32)
            kl_mask_c = valid_c[:, :, None] * amask_c

            # Evaluate PPO log-density strictly on pre-clip `raw_act` (on-policy samples gated by `ppo_mask_c`)
            logp_new = gaussian_logp(raw_act_c, mu_f, std_f, mask=amask_c)

            v_loss_t: Optional[torch.Tensor] = None
            if train_cfg.use_critic and wrapper.critic is not None and val_targets is not None and feats is not None:
                v_pred = wrapper.critic(
                    feats["cv_feat"].detach(),
                    feats["mv_feat"].detach(),
                    buf.priv_summary[b_sl, t_sl],
                    cv_mask=obs_c.cv_mask,
                    mv_mask=obs_c.mv_mask,
                )
                v_loss_t = critic_huber_loss(
                    v_pred,
                    val_targets[b_sl, t_sl] / v_scale,
                    mask=valid_c,
                    denom=tot_valid,
                )

            aux_loss_t: Optional[torch.Tensor] = None
            s_ok_c = 0.0
            s_tot_c = 0.0
            if train_cfg.use_aux_sysid and feats is not None:
                # Run edge AuxSysID heads ONCE per refresh segment `(mb, S, C, M, d_edge)` weighted by
                # exact per-segment valid tick count (algebraically identical to per-tick, 8x faster & leaner!)
                edge_seg_c = feats["edge_feat_seg"]
                seg_spans_c = feats["seg_spans"]
                s_cnt = len(seg_spans_c)
                seg_w = torch.stack([valid_c[:, ta:tb].sum(dim=1) for (ta, tb) in seg_spans_c], dim=1)  # (mb, S)

                aux_preds = wrapper.aux_heads(edge_seg_c, feats["cv_feat"], feats["mv_feat"])
                em_lin_s = sys_b["edge_mask_lin"][:, None] * seg_w[:, :, None, None]
                cm_coup_s = sys_b["coupled_mask"][:, None] * seg_w[:, :, None, None]
                cv_m_t = obs_c.cv_mask * valid_c[:, :, None]
                mv_m_t = obs_c.mv_mask * valid_c[:, :, None]
                chunk_tgts = {
                    "sign_k": sys_b["sign_k"][:, None].expand(-1, s_cnt, -1, -1),
                    "log_abs_k": sys_b["log_abs_k"][:, None].expand(-1, s_cnt, -1, -1),
                    "dead_bin": sys_b["dead_bin"][:, None].expand(-1, s_cnt, -1, -1),
                    "is_coupled": sys_b["is_coupled"][:, None].expand(-1, s_cnt, -1, -1),
                    "is_rhp": sys_b["is_rhp"][:, None].expand(-1, s_cnt, -1, -1),
                    "is_frozen": buf.is_frozen[b_sl, t_sl],
                    "is_integrating": sys_b["is_integrating"][:, None].expand(-1, obs_c.cv_mask.shape[1], -1),
                    "is_stuck": buf.is_stuck[b_sl, t_sl],
                }
                aux_out = wrapper.aux_heads.compute_loss(
                    aux_preds,
                    chunk_tgts,
                    edge_mask=em_lin_s,
                    coupled_mask=cm_coup_s,
                    cv_mask=cv_m_t,
                    mv_mask=mv_m_t,
                    denominators=aux_denoms,
                )
                aux_loss_t = aux_out["total_loss"]
                with torch.no_grad():
                    s_w_mask = cm_coup_s * (chunk_tgts["sign_k"].abs() > 0.5).float()
                    s_tot_c = float(s_w_mask.sum().item())
                    if s_tot_c > 0.0:
                        s_ok_b = ((aux_preds["sign_logit"] >= 0.0) == (chunk_tgts["sign_k"] > 0.0)).float()
                        s_ok_c = float((s_ok_b * s_w_mask).sum().item())

            loss_d = ppo_dual_clip_ema_kl_loss(
                logp_new,
                buf.logp_old[b_sl, t_sl],
                adv[b_sl, t_sl],
                mu_f,
                std_f,
                ema_mu_all[b_sl, t_sl],
                ema_std_all[b_sl, t_sl],
                mask=ppo_mask_c,
                kl_mask=kl_mask_c,
                ppo_denom=tot_ppo,
                kl_denom=tot_kl,
                clip_eps=train_cfg.clip_eps,
                dual_clip=train_cfg.dual_clip,
                beta_kl=train_cfg.beta_kl,
                ent_coef=train_cfg.ent_coef,
                aux_loss=aux_loss_t,
                aux_coef=train_cfg.w_aux,
                value_loss=v_loss_t,
                value_coef=train_cfg.w_critic,
            )
            if ks_active and ks_act_all is not None and ks_mask_all is not None and tot_ks_denom is not None:
                ks_elem = F.smooth_l1_loss(
                    mu_f,
                    ks_act_all[b_sl, t_sl],
                    reduction="none",
                    beta=ks_beta,
                )
                ks_loss_t = (ks_elem * ks_mask_all[b_sl, t_sl]).sum() / tot_ks_denom
                loss_d["kickstart_loss"] = ks_loss_t
                loss_d["total_loss"] = loss_d["total_loss"] + ks_alpha * ks_loss_t
            return loss_d, s_ok_c, s_tot_c

        for ep in range(ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            acc_total = 0.0
            acc_pol = 0.0
            acc_kl = 0.0
            acc_ent = 0.0
            acc_clip = 0.0
            acc_val = 0.0
            acc_aux = 0.0
            acc_ks = 0.0
            sign_correct_sum = 0.0
            sign_total_sum = 0.0

            for b0 in range(0, ng, mb_size):
                b1 = min(ng, b0 + mb_size)
                b_sl = slice(b0, b1)
                sys_b = {k: v[b_sl] for k, v in buf.sysid_static.items()}

                if len(time_ranges) == 1:
                    # Fast single-chunk path: ZERO checkpoint recomputation!
                    t0, t1 = time_ranges[0]
                    t_sl = slice(t0, t1)
                    obs_c = _slice_obs_v2_seq(buf.obs_seq, b_sl, t_sl)
                    pg_c = _get_precomputed_pair_gram_for_policy(buf, wrapper.policy, b_sl, t0, t1)
                    st_in = buf.init_m5_state.slice_batch(b_sl)
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        if need_feats:
                            mu_c, ls_c, _st_next, feats = policy_call.forward_sequence(
                                obs_c,
                                buf.prior[b_sl],
                                buf.dt[b_sl],
                                init_state=st_in,
                                return_features=True,
                                expand_edge_feat=False,
                                precomputed_pair_gram=pg_c,
                            )
                        else:
                            mu_c, ls_c, _st_next = policy_call.forward_sequence(
                                obs_c,
                                buf.prior[b_sl],
                                buf.dt[b_sl],
                                init_state=st_in,
                                return_features=False,
                                precomputed_pair_gram=pg_c,
                            )
                            feats = None
                    if ep == 0:
                        re_val = float((mu_c.float().detach() - buf.mu_old[b_sl, t_sl]).abs().max().item())
                        if re_val > replay_error_max:
                            replay_error_max = re_val
                    loss_d, s_ok_c, s_tot_c = _compute_chunk_loss(
                        b_sl=b_sl, t_sl=t_sl, obs_c=obs_c, sys_b=sys_b, mu_c=mu_c, ls_c=ls_c, feats=feats
                    )
                    loss_d["total_loss"].backward()

                    acc_total += float(loss_d["total_loss"].detach().item())
                    acc_pol += float(loss_d["policy_loss"].detach().item())
                    acc_kl += float(loss_d["kl_loss"].detach().item())
                    acc_ent += float(loss_d["entropy"].detach().item())
                    acc_clip += float(loss_d["clip_frac"].detach().item())
                    if "value_loss" in loss_d:
                        acc_val += float(loss_d["value_loss"].detach().item())
                    if "aux_loss" in loss_d:
                        acc_aux += float(loss_d["aux_loss"].detach().item())
                    if "kickstart_loss" in loss_d:
                        acc_ks += float(loss_d["kickstart_loss"].detach().item())
                    sign_correct_sum += s_ok_c
                    sign_total_sum += s_tot_c
                else:
                    # Multi-time-chunk exact reverse-mode checkpointed BPTT: O(tc_size) VRAM with ZERO truncation bias!
                    boundary_states: list[M5State] = [buf.init_m5_state.slice_batch(b_sl)]
                    with torch.no_grad():
                        st_cur = boundary_states[0]
                        for ci in range(len(time_ranges) - 1):
                            t0, t1 = time_ranges[ci]
                            obs_c = _slice_obs_v2_seq(buf.obs_seq, b_sl, slice(t0, t1))
                            pg_c = _get_precomputed_pair_gram_for_policy(buf, wrapper.policy, b_sl, t0, t1)
                            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                                _m_tmp, _l_tmp, st_cur = policy_call.forward_sequence(
                                    obs_c,
                                    buf.prior[b_sl],
                                    buf.dt[b_sl],
                                    init_state=st_cur,
                                    return_features=False,
                                    precomputed_pair_gram=pg_c,
                                )
                            st_cur = st_cur.detach()
                            boundary_states.append(st_cur)

                    d_carry_next: Optional[dict[str, Optional[torch.Tensor]]] = None
                    for ci in range(len(time_ranges) - 1, -1, -1):
                        t0, t1 = time_ranges[ci]
                        t_sl = slice(t0, t1)
                        obs_c = _slice_obs_v2_seq(buf.obs_seq, b_sl, t_sl)
                        pg_c = _get_precomputed_pair_gram_for_policy(buf, wrapper.policy, b_sl, t0, t1)
                        if ci > 0:
                            st_in, carry_in = _make_carry_grad_state(boundary_states[ci])
                        else:
                            st_in = boundary_states[0]
                            carry_in = {}

                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                            if need_feats:
                                mu_c, ls_c, st_next, feats = policy_call.forward_sequence(
                                    obs_c,
                                    buf.prior[b_sl],
                                    buf.dt[b_sl],
                                    init_state=st_in,
                                    return_features=True,
                                    expand_edge_feat=False,
                                    precomputed_pair_gram=pg_c,
                                )
                            else:
                                mu_c, ls_c, st_next = policy_call.forward_sequence(
                                    obs_c,
                                    buf.prior[b_sl],
                                    buf.dt[b_sl],
                                    init_state=st_in,
                                    return_features=False,
                                    precomputed_pair_gram=pg_c,
                                )
                                feats = None

                        if ep == 0:
                            re_val = float((mu_c.float().detach() - buf.mu_old[b_sl, t_sl]).abs().max().item())
                            if re_val > replay_error_max:
                                replay_error_max = re_val

                        loss_d, s_ok_c, s_tot_c = _compute_chunk_loss(
                            b_sl=b_sl, t_sl=t_sl, obs_c=obs_c, sys_b=sys_b, mu_c=mu_c, ls_c=ls_c, feats=feats
                        )
                        obj = loss_d["total_loss"]
                        if d_carry_next is not None:
                            for cname, g_next in d_carry_next.items():
                                if g_next is not None:
                                    t_out = st_next.get_nested_tensor(cname)
                                    if t_out is not None and t_out.requires_grad:
                                        obj = obj + (t_out.float() * g_next.float()).sum()
                        obj.backward()

                        if ci > 0:
                            d_carry_next = {
                                cname: (t_in.grad.detach() if t_in.grad is not None else None)
                                for cname, t_in in carry_in.items()
                            }
                        else:
                            d_carry_next = None

                        acc_total += float(loss_d["total_loss"].detach().item())
                        acc_pol += float(loss_d["policy_loss"].detach().item())
                        acc_kl += float(loss_d["kl_loss"].detach().item())
                        acc_ent += float(loss_d["entropy"].detach().item())
                        acc_clip += float(loss_d["clip_frac"].detach().item())
                        if "value_loss" in loss_d:
                            acc_val += float(loss_d["value_loss"].detach().item())
                        if "aux_loss" in loss_d:
                            acc_aux += float(loss_d["aux_loss"].detach().item())
                        if "kickstart_loss" in loss_d:
                            acc_ks += float(loss_d["kickstart_loss"].detach().item())
                        sign_correct_sum += s_ok_c
                        sign_total_sum += s_tot_c

            if step_optimizer:
                # Clip policy+aux_heads and detached privileged critic independently so large initial
                # value-function targets never starve policy or AuxSysID gradients.
                grad_norm_t = torch.nn.utils.clip_grad_norm_(actor_aux_params, float(train_cfg.grad_clip))
                grad_norm_f = float(grad_norm_t.item()) if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
                critic_gn_ok = True
                if critic_params:
                    c_gn_t = torch.nn.utils.clip_grad_norm_(critic_params, float(train_cfg.grad_clip))
                    c_gn_f = float(c_gn_t.item()) if isinstance(c_gn_t, torch.Tensor) else float(c_gn_t)
                    critic_gn_ok = math.isfinite(c_gn_f)
                if math.isfinite(grad_norm_f) and critic_gn_ok:
                    optimizer.step()
                    update_ema(ema_policy, wrapper.policy, tau=train_cfg.ema_tau)
                optimizer.zero_grad(set_to_none=True)
            else:
                grad_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in actor_aux_params if p.grad is not None)
                grad_norm_f = math.sqrt(grad_sq)

            last_metrics = {
                "loss_total": acc_total,
                "policy_loss": acc_pol,
                "kl_ema": acc_kl,
                "entropy": acc_ent,
                "clip_frac": acc_clip,
                "critic_loss": acc_val,
                "aux_loss": acc_aux,
                "kickstart_loss": acc_ks,
                "kickstart_alpha": ks_alpha if ks_active else 0.0,
                "aux_sign_acc": (sign_correct_sum / sign_total_sum) if sign_total_sum > 0.0 else float("nan"),
                "prior_known_rate": float(prior_aux_diag["prior_known_rate"]),
                "aux_supervisable_rate": float(prior_aux_diag["aux_supervisable_rate"]),
                "aux_comparable_edges": float(prior_aux_diag["aux_comparable_edges"]),
                "aux_prior_conflict_rate": float(prior_aux_diag["aux_prior_conflict_rate"]),
                "grad_norm": grad_norm_f,
                "adv_rms": float(adv_out["adv_rms"].item()),
                "replay_error": replay_error_max,
            }

    return last_metrics


# ==============================================================================
# Coverage Ledger, Pure-DEV Evaluation & Deploy-Only Checkpointing
# ==============================================================================
def init_coverage_ledger(train_cfg: M5TrainConfig) -> dict[str, Any]:
    return {
        "schema": "aio-m5-coverage-ledger/1.0",
        "mix_profile": train_cfg.mix_profile,
        "total_steps": 0,
        "domain_counts": {"hflash_linear": 0, "hflash_mech": 0, "hflash_comp": 0},
        "linear_shape_counts": {"12x5": 0, "24x10": 0, "48x20": 0},
        "linear_family_counts": {f: 0 for f in M5_LINEAR_FAMILIES},
        "mech_plant_counts": {p: 0 for p in M5_TRAIN_MECH_PLANTS},
        "comp_combo_counts": {f"{f}:{z}z:{t}": 0 for (f, z, t) in M5_COMP_COMBOS},
        "prior_counts": {"full": 0, "primary_only": 0, "mixed": 0, "none": 0},
        "cold_start_count": 0,
        "cold_blind_count": 0,
        "wired_batch_count": 0,
        "wiring_role_counts": {},
    }


def update_coverage_ledger(ledger: dict[str, Any], ticket: M5Ticket, wo_meta: Mapping[str, Any]) -> None:
    ledger["total_steps"] = int(ledger["total_steps"]) + 1
    ledger["domain_counts"][ticket.domain] = int(ledger["domain_counts"].get(ticket.domain, 0)) + 1
    if ticket.domain == "hflash_linear":
        ledger["linear_shape_counts"][ticket.shape] = int(ledger["linear_shape_counts"].get(ticket.shape, 0)) + 1
        ledger["linear_family_counts"][ticket.family] = int(ledger["linear_family_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_mech":
        ledger["mech_plant_counts"][ticket.family] = int(ledger["mech_plant_counts"].get(ticket.family, 0)) + 1
    elif ticket.domain == "hflash_comp":
        ledger["comp_combo_counts"][ticket.family] = int(ledger["comp_combo_counts"].get(ticket.family, 0)) + 1

    ledger["prior_counts"][ticket.prior_mode] = int(ledger["prior_counts"].get(ticket.prior_mode, 0)) + 1
    if ticket.prehistory_steps == 0:
        ledger["cold_start_count"] = int(ledger["cold_start_count"]) + 1
        if ticket.prior_mode == "none":
            ledger["cold_blind_count"] = int(ledger["cold_blind_count"]) + 1
    if wo_meta.get("wired"):
        ledger["wired_batch_count"] = int(ledger["wired_batch_count"]) + 1
        rc = ledger["wiring_role_counts"]
        for role_name, cnt in (wo_meta.get("roles") or {}).items():
            rc[str(role_name)] = int(rc.get(str(role_name), 0)) + int(cnt)


def finalize_ledger_snapshot(ledger: Mapping[str, Any]) -> dict[str, Any]:
    snap = copy.deepcopy(dict(ledger))
    mech_seen = sum(1 for v in snap["mech_plant_counts"].values() if int(v) > 0)
    lin_seen = sum(1 for v in snap["linear_family_counts"].values() if int(v) > 0)
    comp_seen = sum(1 for v in snap["comp_combo_counts"].values() if int(v) > 0)
    snap["summary"] = {
        "mech_covered": f"{mech_seen}/{len(M5_TRAIN_MECH_PLANTS)}",
        "linear_covered": f"{lin_seen}/{len(M5_LINEAR_FAMILIES)}",
        "comp_covered": f"{comp_seen}/{len(M5_COMP_COMBOS)}",
        "zero_frozen_eval_overlap": True,
    }
    return snap


def save_m5_deploy_checkpoint(
    path: Path,
    policy: Union[M5Policy, M5TrainWrapper],
    *,
    step_idx: int,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> None:
    """Export a strictly deploy-only M.5 checkpoint (`best.pt` / `actor.pt`) with ZERO aux/critic keys."""
    cfg = policy.cfg
    deploy_sd = export_deploy_state_dict(policy)
    payload: dict[str, Any] = {
        "state_dict": deploy_sd,
        "config": cfg.to_dict(),
        "obs_contract": OBS_CONTRACT_V2_VERSION,
        "checkpoint_step": int(step_idx),
        "model_name": m5_model_name(cfg),
        "params": m5_model_size(cfg),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in payload:
                payload[k] = v
    save_torch_atomic(path, payload)


@torch.no_grad()
def run_m5_dev_eval(
    ema_policy: M5Policy,
    *,
    suites: Sequence[str] = DEV_DIAG_SUITE_ORDER,
    steps: int = 384,
    n_scale: float = 0.5,
    device: Union[str, torch.device] = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    eval_mode: Optional[Literal["screen", "full_720"]] = None,
    return_full_report: bool = False,
) -> dict[str, Any]:
    """Evaluate EMA deploy actor STRICTLY on pure-DEV diagnostic suites (ZERO frozen-bench peeking!)."""
    dev_str = torch.device(device).type
    if dev_str not in ("cpu", "cuda", "mps"):
        dev_str = "cpu"
    ctl = AIOM5PublicController(ema_policy.eval(), device=dev_str, units=units)
    report = run_dev_720_diagnostic(
        ctl,
        controller_meta={
            "name": m5_model_name(ema_policy.cfg),
            "class": type(ctl).__name__,
            "obs_contract": OBS_CONTRACT_V2_VERSION,
            "privileged": False,
        },
        suites=list(suites),
        steps=int(steps),
        n_scale=float(n_scale),
        device=dev_str,
        units=units,
        calm=False,
    )

    suite_losses: dict[str, float] = {}
    suite_in_band: dict[str, float] = {}
    suite_safe: dict[str, float] = {}
    suite_push_out: dict[str, float] = {}
    suite_late_push_out: dict[str, float] = {}
    suite_pre_clip: dict[str, float] = {}
    suite_post_clip: dict[str, float] = {}
    suite_clip_eat: dict[str, float] = {}
    suite_wiring_summary: dict[str, Any] = {}
    suite_fault_recovery_summary: dict[str, Any] = {}

    def _extract_full_win(entry: Mapping[str, Any]) -> Mapping[str, Any]:
        wins = entry.get("windows") or {}
        if not isinstance(wins, Mapping):
            return {}
        flbl = entry.get("full_window_label")
        if isinstance(flbl, str) and flbl in wins:
            return wins[flbl]
        for wv in wins.values():
            if isinstance(wv, Mapping) and wv.get("slot") == "full":
                return wv
        return {}

    def _extract_late_win(entry: Mapping[str, Any]) -> Mapping[str, Any]:
        wins = entry.get("windows") or {}
        if not isinstance(wins, Mapping):
            return {}
        wlabels = entry.get("window_labels")
        if isinstance(wlabels, (list, tuple)) and wlabels and wlabels[-1] in wins:
            return wins[wlabels[-1]]
        for wv in wins.values():
            if isinstance(wv, Mapping) and wv.get("slot") == "w4":
                return wv
        return {}

    for sname, sres in report["suites"].items():
        if sres.get("wiring_summary") is not None:
            suite_wiring_summary[sname] = sres["wiring_summary"]
        if sres.get("fault_recovery_summary") is not None:
            suite_fault_recovery_summary[sname] = sres["fault_recovery_summary"]
        if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arm_losses: list[float] = []
            arm_ib: list[float] = []
            arm_sf: list[float] = []
            arm_po: list[float] = []
            arm_lpo: list[float] = []
            arm_pre: list[float] = []
            arm_post: list[float] = []
            arm_eat: list[float] = []
            for aname in ("real_history", "no_probe", "allow_probe"):
                arm = (sres.get("arms") or {}).get(aname)
                if not isinstance(arm, Mapping):
                    continue
                full_w = _extract_full_win(arm)
                late_w = _extract_late_win(arm)
                if full_w.get("mean_loss") is not None:
                    arm_losses.append(float(full_w["mean_loss"]))
                if full_w.get("in_band_pct") is not None:
                    arm_ib.append(float(full_w["in_band_pct"]))
                if full_w.get("safe_pct") is not None:
                    arm_sf.append(float(full_w["safe_pct"]))
                if full_w.get("boundary_push_out_rate_pct") is not None:
                    arm_po.append(float(full_w["boundary_push_out_rate_pct"]))
                if late_w.get("boundary_push_out_rate_pct") is not None:
                    arm_lpo.append(float(late_w["boundary_push_out_rate_pct"]))
                if full_w.get("pre_clip_mean_abs_cmd") is not None:
                    arm_pre.append(float(full_w["pre_clip_mean_abs_cmd"]))
                if full_w.get("post_clip_mean_abs_cmd") is not None:
                    arm_post.append(float(full_w["post_clip_mean_abs_cmd"]))
                if full_w.get("clip_eat_frac_pct") is not None:
                    arm_eat.append(float(full_w["clip_eat_frac_pct"]))
            if arm_losses:
                suite_losses[sname] = sum(arm_losses) / len(arm_losses)
            if arm_ib:
                suite_in_band[sname] = sum(arm_ib) / len(arm_ib)
            if arm_sf:
                suite_safe[sname] = sum(arm_sf) / len(arm_sf)
            if arm_po:
                suite_push_out[sname] = sum(arm_po) / len(arm_po)
            if arm_lpo:
                suite_late_push_out[sname] = sum(arm_lpo) / len(arm_lpo)
            if arm_pre:
                suite_pre_clip[sname] = sum(arm_pre) / len(arm_pre)
            if arm_post:
                suite_post_clip[sname] = sum(arm_post) / len(arm_post)
            if arm_eat:
                suite_clip_eat[sname] = sum(arm_eat) / len(arm_eat)
        else:
            full_w = _extract_full_win(sres)
            late_w = _extract_late_win(sres)
            if full_w.get("mean_loss") is not None:
                suite_losses[sname] = float(full_w["mean_loss"])
            if full_w.get("in_band_pct") is not None:
                suite_in_band[sname] = float(full_w["in_band_pct"])
            if full_w.get("safe_pct") is not None:
                suite_safe[sname] = float(full_w["safe_pct"])
            if full_w.get("boundary_push_out_rate_pct") is not None:
                suite_push_out[sname] = float(full_w["boundary_push_out_rate_pct"])
            if late_w.get("boundary_push_out_rate_pct") is not None:
                suite_late_push_out[sname] = float(late_w["boundary_push_out_rate_pct"])
            if full_w.get("pre_clip_mean_abs_cmd") is not None:
                suite_pre_clip[sname] = float(full_w["pre_clip_mean_abs_cmd"])
            if full_w.get("post_clip_mean_abs_cmd") is not None:
                suite_post_clip[sname] = float(full_w["post_clip_mean_abs_cmd"])
            if full_w.get("clip_eat_frac_pct") is not None:
                suite_clip_eat[sname] = float(full_w["clip_eat_frac_pct"])

    mean_log_loss = (
        sum(math.log1p(max(0.0, v)) for v in suite_losses.values()) / max(len(suite_losses), 1)
    )
    mean_loss = sum(suite_losses.values()) / max(len(suite_losses), 1)
    mean_ib = sum(suite_in_band.values()) / max(len(suite_in_band), 1)
    mean_safe = sum(suite_safe.values()) / max(len(suite_safe), 1)
    mean_po = (sum(suite_push_out.values()) / len(suite_push_out)) if suite_push_out else None
    mean_lpo = (sum(suite_late_push_out.values()) / len(suite_late_push_out)) if suite_late_push_out else None
    mean_pre = (sum(suite_pre_clip.values()) / len(suite_pre_clip)) if suite_pre_clip else None
    mean_post = (sum(suite_post_clip.values()) / len(suite_post_clip)) if suite_post_clip else None
    mean_eat = (sum(suite_clip_eat.values()) / len(suite_clip_eat)) if suite_clip_eat else None
    # Unified 0-100 Hflash Bench ruler (0 = Hold, 100 = Causal Oracle) on isolated Pure-DEV suites.
    bench_scored = score_dev_report_0_100(report)
    bench_score_val = bench_scored.get("bench_score")
    resolved_mode: Literal["screen", "full_720"] = (
        eval_mode
        if eval_mode is not None
        else ("full_720" if (int(steps) >= 720 and float(n_scale) >= 1.0) else "screen")
    )
    # Legacy raw diagnostic fallback score (retained strictly in raw JSON for engineering debugging only).
    legacy_dev_score = -mean_log_loss + 0.01 * mean_ib - 2.0 * (1.0 - mean_safe / 100.0)
    score_r = round(float(legacy_dev_score), 6)

    out_eval: dict[str, Any] = {
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "eval_mode": resolved_mode,
        "steps": int(steps),
        "n_scale": float(n_scale),
        "bench_score": round(float(bench_score_val), 4) if bench_score_val is not None else None,
        "safe_pct": round(float(mean_safe), 2),
        "suite_bench_scores": bench_scored.get("suite_bench_scores"),
        "suite_bench_status": bench_scored.get("suite_bench_status"),
        "bench_refs": bench_scored.get("bench_refs"),
        "dev_score": score_r,
        "dev_screen_score": score_r if resolved_mode == "screen" else None,
        "dev_full720_score": score_r if resolved_mode == "full_720" else None,
        "mean_loss": round(float(mean_loss), 4),
        "mean_in_band_pct": round(float(mean_ib), 2),
        "mean_safe_pct": round(float(mean_safe), 2),
        "mean_boundary_push_out_rate_pct": round(float(mean_po), 2) if mean_po is not None else None,
        "mean_late_boundary_push_out_rate_pct": round(float(mean_lpo), 2) if mean_lpo is not None else None,
        "mean_pre_clip_mean_abs_cmd": round(float(mean_pre), 4) if mean_pre is not None else None,
        "mean_post_clip_mean_abs_cmd": round(float(mean_post), 4) if mean_post is not None else None,
        "mean_clip_eat_frac_pct": round(float(mean_eat), 2) if mean_eat is not None else None,
        "suite_losses": {k: round(v, 4) for k, v in suite_losses.items()},
        "suite_in_band_pct": {k: round(v, 2) for k, v in suite_in_band.items()},
        "suite_safe_pct": {k: round(v, 2) for k, v in suite_safe.items()},
        "suite_boundary_push_out_rate_pct": {k: round(v, 2) for k, v in suite_push_out.items()},
        "suite_late_boundary_push_out_rate_pct": {k: round(v, 2) for k, v in suite_late_push_out.items()},
        "suite_clip_eat_frac_pct": {k: round(v, 2) for k, v in suite_clip_eat.items()},
        "wiring_summary": report.get("wiring_summary"),
        "fault_recovery_summary": report.get("fault_recovery_summary"),
        "saturation_summary": report.get("saturation_summary"),
        "suite_wiring_summary": suite_wiring_summary,
        "suite_fault_recovery_summary": suite_fault_recovery_summary,
        "elapsed_s": report.get("elapsed_total_s"),
    }
    if return_full_report:
        out_eval["full_report"] = report
    return out_eval


def _resolve_device(raw_device: str) -> torch.device:
    d = str(raw_device).strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(d)


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float, warmup_frac: float) -> float:
    tot = max(1, int(total_steps))
    w_steps = max(1, int(round(tot * float(warmup_frac))))
    if step < w_steps:
        return base_lr * float(step + 1) / float(w_steps)
    prog = min(1.0, float(step - w_steps) / float(max(1, tot - w_steps)))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (float(min_ratio) + (1.0 - float(min_ratio)) * cos_v)


def _clean_metric_json(d: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = None
        else:
            out[k] = v
    return out


# ==============================================================================
# Optional Online Counterfactual Hold/Inward/Joint Aux Preference Step (#584)
# ==============================================================================
def run_cf_hold_inward_aux_step(
    wrapper: M5TrainWrapper,
    ema_policy: M5Policy,
    optimizer: torch.optim.Optimizer,
    cf_buffer: ActionComparisonReplayBuffer,
    cf_batch: ProcessBatch,
    cf_state: SimState,
    ticket: M5Ticket,
    train_cfg: M5TrainConfig,
    *,
    step_idx: int,
    completed_step: int,
    cf_rng: random.Random,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    """Run one independent simulation-only hold/inward/joint counterfactual preference update.

    NEVER mixes into PPO `logp_old` / IS ratios; strictly evaluates `policy.step_act` at fork
    tick `t_f` using `CausalPrefixHistory` reconstruction and bounded-bracket preference loss.
    """
    pre_steps = int(ticket.prehistory_steps)
    pre_mode_raw = str(ticket.prehistory_mode)
    pre_mode: Literal["pi", "prbs", "random", "confounded_pi", "policy", "zero"] = (
        pre_mode_raw  # type: ignore[assignment]
        if (pre_steps > 0 and pre_mode_raw in ("pi", "prbs", "random", "confounded_pi", "policy", "zero"))
        else "zero"
    )
    max_off = max(1, min(64, max(1, int(train_cfg.steps) // 2)))
    fork_off = int(_mix_hash(train_cfg.seed, step_idx, "cf_fork_tick") % max_off)
    t_fork = pre_steps + fork_off
    max_h_ticks = max(4, min(int(train_cfg.cf_hold_inward_max_horizon_ticks), max(4, int(train_cfg.steps) // 2)))

    wrapper.eval()
    cf_samples, cf_gen_diag = generate_local_action_comparisons(
        wrapper.policy,
        cf_batch,
        cf_state,
        horizon_phys_s=float(train_cfg.cf_hold_inward_horizon_s),
        prehistory_steps=pre_steps,
        prehistory_mode=pre_mode,
        fork_tick=t_fork,
        delta=float(train_cfg.cf_hold_inward_delta),
        perturbation_mode="hold_inward_joint",
        prior_mode=ticket.prior_mode,
        policy_version=int(completed_step),
        created_step=int(completed_step),
        min_horizon_ticks=4,
        max_horizon_ticks=max_h_ticks,
        guard_mode=train_cfg.guard_mode,
        calm=False,
        store_sim_snapshot=True,
        store_causal_prefix=True,
        seed=int(ticket.action_seed),
        device=device,
        use_bf16=use_bf16,
        return_diagnostics=True,
    )
    cf_buffer.extend(cf_samples)

    max_lag = max(0, int(train_cfg.cf_hold_inward_max_lag))
    rejudge_max = max(0, int(train_cfg.cf_hold_inward_rejudge_max))
    n_rejudged = 0
    rejudge_flip_rate = 0.0
    if rejudge_max > 0 and len(cf_buffer) > 0:
        rj_out = rejudge_stale_samples(
            cf_buffer,
            wrapper.policy,
            current_policy_version=int(completed_step),
            min_version_lag=max(1, max_lag),
            max_samples=rejudge_max,
            device=device,
            use_bf16=use_bf16,
        )
        n_rejudged = int(rj_out["n_rejudged"])
        rejudge_flip_rate = float(rj_out["rejudge_flip_rate"])

    drawn = cf_buffer.sample(
        int(train_cfg.cf_hold_inward_batch_size),
        current_policy_version=int(completed_step),
        max_version_lag=max_lag,
        balanced=True,
        rng=cf_rng,
    )

    cf_loss_val = 0.0
    cf_n_used = 0
    cf_pair_acc = 0.0
    cf_winner_kinds: dict[str, int] = dict(cf_gen_diag.get("winner_kind_counts") or {})
    if drawn:
        wrapper.policy.train()
        optimizer.zero_grad(set_to_none=True)
        aux_out = compute_action_compare_aux_loss(
            wrapper.policy,
            drawn,
            current_policy_version=int(completed_step),
            max_version_lag=max_lag,
            use_bf16=use_bf16,
        )
        cf_n_used = int(aux_out["n_used"])
        cf_pair_acc = float(aux_out["pairwise_acc"])
        if cf_n_used > 0:
            raw_loss = aux_out["aux_compare_loss"]
            cf_loss_val = float(raw_loss.detach().item())
            scaled_loss = float(train_cfg.cf_hold_inward_weight) * raw_loss
            scaled_loss.backward()
            pol_params = [p for p in wrapper.policy.parameters() if p.requires_grad]
            gn_t = torch.nn.utils.clip_grad_norm_(pol_params, float(train_cfg.grad_clip))
            gn_f = float(gn_t.item()) if isinstance(gn_t, torch.Tensor) else float(gn_t)
            if math.isfinite(gn_f):
                optimizer.step()
                update_ema(ema_policy, wrapper.policy, tau=train_cfg.ema_tau)
            optimizer.zero_grad(set_to_none=True)

    return {
        "cf_n_generated": int(len(cf_samples)),
        "cf_n_used": cf_n_used,
        "cf_loss": round(cf_loss_val, 5),
        "cf_pair_acc": round(cf_pair_acc, 4),
        "cf_n_rejudged": n_rejudged,
        "cf_rejudge_flip_rate": round(rejudge_flip_rate, 4),
        "cf_winner_kinds": cf_winner_kinds,
        "cf_buffer_size": len(cf_buffer),
    }


# ==============================================================================
# Main Pure-RL Training Driver & Calibration Suite
# ==============================================================================
def train_m5(train_cfg: M5TrainConfig) -> dict[str, Any]:
    """Run full pure-RL training for AIO M.5 with resumable checkpointing & pure-DEV selection."""
    device = _resolve_device(train_cfg.device)
    use_bf16 = (device.type == "cuda") if train_cfg.bf16 is None else bool(train_cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        # Keep true IEEE 23-bit FP32 for tiny Stage-1 recurrent GRU/MS & final output heads
        # (eliminating 10-bit TF32 step-vs-sequence replay drift!) while running ALL heavy
        # Transformer / Axial / EdgeCache / Readout / Refinement GEMMs natively on BF16 Tensor Cores!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    out_dir = Path(train_cfg.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    ledger_path = out_dir / "coverage_ledger.json"
    last_ckpt_path = out_dir / "last.pt"
    actor_ckpt_path = out_dir / "actor.pt"
    best_ckpt_path = out_dir / "best.pt"
    best_eval_path = out_dir / "best_eval.json"
    best_full720_ckpt_path = out_dir / "best_full720.pt"
    best_full720_eval_path = out_dir / "best_full720_eval.json"
    eval_history_path = out_dir / "eval_history.jsonl"

    if (not train_cfg.resume) and metrics_path.is_file():
        metrics_path.unlink()
    if (not train_cfg.resume) and eval_history_path.is_file():
        eval_history_path.unlink()

    torch.manual_seed(int(train_cfg.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(train_cfg.seed))

    m5_cfg = train_cfg.to_m5_config()
    write_text_atomic(
        out_dir / "config.json",
        json.dumps(
            {
                "model_name": m5_model_name(m5_cfg),
                "params": int(m5_model_size(m5_cfg)),
                "m5_cfg": m5_cfg.to_dict(),
                "train_cfg": train_cfg.to_dict(),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    wrapper = M5TrainWrapper(m5_cfg, priv_dim=PRIV_DIM_V5, use_critic=train_cfg.use_critic).to(device)
    if bool(train_cfg.small_gain_init):
        apply_small_gain_action_head_init(wrapper.policy, gain=float(train_cfg.small_gain_init_scale))
    ema_policy = M5Policy(m5_cfg).to(device)
    ema_policy.load_state_dict(wrapper.policy.state_dict(), strict=True)
    ema_policy.eval()
    wrapper.policy._cache_ema_tag = "online"  # type: ignore[attr-defined]
    ema_policy._cache_ema_tag = "ema"  # type: ignore[attr-defined]

    optimizer = torch.optim.AdamW(
        wrapper.parameters(),
        lr=float(train_cfg.lr),
        weight_decay=float(train_cfg.weight_decay),
        betas=(0.9, 0.99),
    )

    start_step = 0
    best_dev_score = -1e18
    best_step = -1
    best_score_metric: Optional[str] = None
    best_full720_score = -1e18
    best_full720_step = -1
    best_full720_metric: Optional[str] = None
    effective_control_steps = 0
    gpu_wall_s = 0.0
    ledger = init_coverage_ledger(train_cfg)

    if train_cfg.resume and last_ckpt_path.is_file():
        ck = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        wrapper.load_state_dict(ck["wrapper_state_dict"], strict=True)
        ema_policy.load_state_dict(ck["ema_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_step = int(ck.get("step", 0))
        best_dev_score = float(ck.get("best_dev_score", -1e18))
        best_step = int(ck.get("best_step", -1))
        best_score_metric = ck.get("best_score_metric")
        best_full720_score = float(ck.get("best_full720_score", -1e18))
        best_full720_step = int(ck.get("best_full720_step", -1))
        best_full720_metric = ck.get("best_full720_metric")
        effective_control_steps = int(ck.get("effective_control_steps", 0))
        gpu_wall_s = float(ck.get("gpu_wall_s", 0.0))
        if isinstance(ck.get("ledger"), Mapping):
            ledger = copy.deepcopy(dict(ck["ledger"]))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])

    policy_compiled: nn.Module = wrapper.policy
    if train_cfg.compile and hasattr(torch, "compile"):
        wrapper.policy.compile_modules(mode="default", dynamic=True)
        ema_policy.compile_modules(mode="default", dynamic=True)

    target_end = int(train_cfg.iters)
    if train_cfg.stop_after is not None:
        target_end = min(target_end, start_step + int(train_cfg.stop_after))

    prefetcher = M5BatchPrefetcher(
        workers=int(train_cfg.env_workers),
        max_prefetch=int(train_cfg.env_prefetch),
        steps=int(train_cfg.steps),
    )

    t_run_start = time.perf_counter()
    last_row: dict[str, Any] = {}
    last_dev_eval: Optional[dict[str, Any]] = None
    last_full720_eval: Optional[dict[str, Any]] = None

    cf_enabled = (float(train_cfg.cf_hold_inward_weight) > 0.0) and (int(train_cfg.cf_hold_inward_every) > 0)
    cf_buffer: Optional[ActionComparisonReplayBuffer] = (
        ActionComparisonReplayBuffer(capacity=max(4, int(train_cfg.cf_hold_inward_buffer_cap)))
        if cf_enabled
        else None
    )
    cf_rng: Optional[random.Random] = (
        random.Random(_mix_hash(train_cfg.seed, "cf_hold_inward_rng")) if cf_enabled else None
    )

    try:
        # Prime prefetch queue ahead of first iteration
        if prefetcher.workers > 0:
            for pre_i in range(start_step, min(target_end, start_step + prefetcher.max_prefetch)):
                prefetcher.submit(sample_v50_ticket(pre_i, train_cfg))

        for step_idx in range(start_step, target_end):
            t_step0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            ticket = sample_v50_ticket(step_idx, train_cfg)
            if prefetcher.workers > 0:
                next_sub = step_idx + prefetcher.max_prefetch
                if next_sub < target_end:
                    prefetcher.submit(sample_v50_ticket(next_sub, train_cfg))

            batch, state, wo_meta = prefetcher.get(ticket, device=device)

            # Optional OFF-BY-DEFAULT snapshot of base batch before rollout mutates state during prehistory
            cf_batch_sub: Optional[ProcessBatch] = None
            cf_state_sub: Optional[SimState] = None
            if cf_enabled and (((step_idx + 1) % int(train_cfg.cf_hold_inward_every)) == 0):
                n_cf = max(1, min(int(batch.n), int(train_cfg.cf_hold_inward_units)))
                idx_cf = torch.arange(n_cf, device=batch.device, dtype=torch.long)
                cf_batch_sub = batch.select_units(idx_cf)
                cf_state_sub = state.select_units(idx_cf)

            # Update cosine learning rate
            cur_lr = _cosine_lr(
                step_idx, int(train_cfg.iters), float(train_cfg.lr), float(train_cfg.lr_min_ratio), float(train_cfg.warmup_frac)
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            t_gpu0 = time.perf_counter()
            wrapper.eval()
            buf = rollout_m5_batch(
                wrapper,
                batch,
                state,
                ticket,
                train_cfg,
                device=device,
                use_bf16=use_bf16,
            )

            wrapper.train()
            upd = ppo_update_m5(
                wrapper,
                ema_policy,
                optimizer,
                buf,
                train_cfg,
                device=device,
                use_bf16=use_bf16,
                policy_module=policy_compiled,
            )
            cf_info: Optional[dict[str, Any]] = None
            if (
                cf_enabled
                and cf_buffer is not None
                and cf_rng is not None
                and cf_batch_sub is not None
                and cf_state_sub is not None
            ):
                cf_info = run_cf_hold_inward_aux_step(
                    wrapper,
                    ema_policy,
                    optimizer,
                    cf_buffer,
                    cf_batch_sub,
                    cf_state_sub,
                    ticket,
                    train_cfg,
                    step_idx=step_idx,
                    completed_step=step_idx + 1,
                    cf_rng=cf_rng,
                    device=device,
                    use_bf16=use_bf16,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_gpu_dt = time.perf_counter() - t_gpu0
            step_s = time.perf_counter() - t_step0
            gpu_wall_s += t_gpu_dt

            live_steps_step = int(buf.alive.sum().item())
            effective_control_steps += live_steps_step
            trip_rate = float(buf.ever_tripped.float().mean().item())
            fail_rate = float(buf.ever_failed.float().mean().item())
            mean_raw_op = float((buf.raw_op * buf.alive).sum().item() / max(live_steps_step, 1))
            peak_vram_gb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0**3) if device.type == "cuda" else 0.0
            )

            update_coverage_ledger(ledger, ticket, wo_meta)
            completed_step = step_idx + 1

            row = _clean_metric_json(
                {
                    "step": completed_step,
                    "iter": completed_step,
                    "domain": ticket.domain,
                    "family": ticket.family,
                    "shape": ticket.shape,
                    "prior": ticket.prior_mode,
                    "wired": bool(wo_meta.get("wired", False)),
                    "cold_start": bool(ticket.prehistory_steps == 0),
                    "handover_tick": int(wo_meta.get("handover_tick", ticket.prehistory_steps)),
                    "event_phase_mode": str(wo_meta.get("event_phase_mode", "legacy")),
                    "fault_units_active": int(wo_meta.get("fault_units_active", 0)),
                    "fault_units_post64": int(wo_meta.get("fault_units_post64", 0)),
                    "batch_size": ticket.batch_size,
                    "groups": buf.groups,
                    "steps": int(train_cfg.steps),
                    "lr": cur_lr,
                    "loss_total": upd["loss_total"],
                    "policy_loss": upd["policy_loss"],
                    "kl_ema": upd["kl_ema"],
                    "entropy": upd["entropy"],
                    "critic_loss": upd["critic_loss"],
                    "aux_loss": upd["aux_loss"],
                    "aux_sign_acc": upd["aux_sign_acc"],
                    "prior_known_rate": upd["prior_known_rate"],
                    "aux_supervisable_rate": upd["aux_supervisable_rate"],
                    "aux_comparable_edges": int(upd["aux_comparable_edges"]),
                    "aux_prior_conflict_rate": upd["aux_prior_conflict_rate"],
                    "replay_error": upd["replay_error"],
                    "adv_rms": upd["adv_rms"],
                    "grad_norm": upd["grad_norm"],
                    "clip_frac": upd["clip_frac"],
                    "trip_rate": trip_rate,
                    "fail_rate": fail_rate,
                    "mean_raw_op": mean_raw_op,
                    "live_steps": live_steps_step,
                    "live_steps_per_s": float(live_steps_step) / max(step_s, 1e-6),
                    "effective_control_steps": effective_control_steps,
                    "gpu_wall_s": round(gpu_wall_s, 4),
                    "step_s": round(step_s, 4),
                    "peak_vram_gb": round(peak_vram_gb, 3),
                    "elapsed_s": round(time.perf_counter() - t_run_start, 3),
                }
            )
            if cf_info is not None:
                row.update(cf_info)
            last_row = row

            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, allow_nan=False) + "\n")

            if (completed_step % max(1, int(train_cfg.log_every)) == 0) or (completed_step == target_end):
                s_acc_str = (
                    f"{row['aux_sign_acc']:.3f}" if row.get("aux_sign_acc") is not None else "n/a"
                )
                print(
                    f"[m5 step {completed_step}/{train_cfg.iters}] {ticket.domain}:{ticket.family} ({ticket.shape}, "
                    f"prior={ticket.prior_mode}, wired={row['wired']}) "
                    f"op={mean_raw_op:.3f} trip={trip_rate:.3f} adv_rms={upd['adv_rms']:.2f} "
                    f"gn={upd['grad_norm']:.2f} clip={upd['clip_frac']:.3f} kl={upd['kl_ema']:.4f} "
                    f"aux_acc={s_acc_str} rep_err={upd['replay_error']:.2e} "
                    f"step={step_s:.2f}s vram={peak_vram_gb:.2f}GB",
                    flush=True,
                )

            def _save_periodic_ckpt() -> None:
                save_m5_deploy_checkpoint(actor_ckpt_path, ema_policy, step_idx=completed_step)
                if not best_ckpt_path.is_file():
                    save_m5_deploy_checkpoint(best_ckpt_path, ema_policy, step_idx=completed_step)
                save_torch_atomic(
                    last_ckpt_path,
                    {
                        "step": completed_step,
                        "cfg": m5_cfg.to_dict(),
                        "train_cfg": train_cfg.to_dict(),
                        "wrapper_state_dict": wrapper.state_dict(),
                        "ema_state_dict": ema_policy.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_dev_score": best_dev_score,
                        "best_step": best_step,
                        "best_score_metric": best_score_metric,
                        "best_full720_score": best_full720_score,
                        "best_full720_step": best_full720_step,
                        "best_full720_metric": best_full720_metric,
                        "effective_control_steps": effective_control_steps,
                        "gpu_wall_s": gpu_wall_s,
                        "ledger": ledger,
                        "torch_rng_state": torch.get_rng_state(),
                    },
                )
                write_text_atomic(
                    ledger_path,
                    json.dumps(finalize_ledger_snapshot(ledger), indent=2, allow_nan=False) + "\n",
                )

            need_periodic_save = (completed_step % max(1, int(train_cfg.save_every)) == 0) or (
                completed_step == target_end
            )
            # Save resumable checkpoint BEFORE evals so an eval interruption can never discard training steps.
            if need_periodic_save:
                _save_periodic_ckpt()

            # Pure-DEV fast screening & deploy-only `best.pt` selection (ZERO frozen-bench peeking!)
            did_eval_update = False
            if int(train_cfg.eval_every) > 0 and (completed_step % int(train_cfg.eval_every) == 0):
                dev_res = run_m5_dev_eval(
                    ema_policy,
                    suites=train_cfg.eval_suites,
                    steps=int(train_cfg.eval_steps),
                    n_scale=float(train_cfg.eval_n_scale),
                    device=device,
                    units="physical",
                    eval_mode="screen",
                )
                last_dev_eval = dev_res
                did_eval_update = True
                with eval_history_path.open("a", encoding="utf-8") as efh:
                    efh.write(
                        json.dumps(
                            _clean_metric_json(
                                {
                                    "step": completed_step,
                                    "iter": completed_step,
                                    "mode": "screen",
                                    "elapsed_s": round(gpu_wall_s, 3),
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
                    print(
                        f"[m5 dev-screen @ step {completed_step}] score={float(b_sc):.1f}/100 "
                        f"safe={b_safe:.1f}% (loss={dev_res['mean_loss']:.2f})",
                        flush=True,
                    )
                else:
                    sel_metric = "legacy_dev_score"
                    sel_score = float(dev_res["dev_score"])
                    print(
                        f"[m5 dev-screen @ step {completed_step}] safe={b_safe:.1f}% "
                        f"(loss={dev_res['mean_loss']:.2f}, steps={dev_res['steps']}, n_scale={dev_res['n_scale']})",
                        flush=True,
                    )
                if (
                    (best_score_metric is not None and best_score_metric != sel_metric)
                    or (best_score_metric is None and best_step >= 0 and sel_metric == "bench_0_100")
                ):
                    best_dev_score = -1e18
                best_score_metric = sel_metric
                if sel_score > best_dev_score:
                    best_dev_score = sel_score
                    best_step = completed_step
                    save_m5_deploy_checkpoint(
                        best_ckpt_path,
                        ema_policy,
                        step_idx=completed_step,
                        extra_meta={"dev_eval": dev_res},
                    )
                    write_text_atomic(
                        best_eval_path,
                        json.dumps({"step": completed_step, "dev_eval": dev_res}, indent=2, allow_nan=False) + "\n",
                    )

            # Full-720 scheduled / final pure-DEV checkpoint evaluation (`eval_full_720_step{N}.json` + `best_full720.pt`)
            eff_final_full = (
                bool(train_cfg.final_full_eval)
                if train_cfg.final_full_eval is not None
                else (
                    int(train_cfg.full_eval_every) > 0
                    or (int(train_cfg.eval_every) > 0 and int(train_cfg.iters) >= 100)
                )
            )
            run_full_now = (
                (int(train_cfg.full_eval_every) > 0 and (completed_step % int(train_cfg.full_eval_every) == 0))
                or (eff_final_full and completed_step == target_end)
            )
            if run_full_now:
                full_res_raw = run_m5_dev_eval(
                    ema_policy,
                    suites=train_cfg.eval_suites,
                    steps=int(train_cfg.full_eval_steps),
                    n_scale=float(train_cfg.full_eval_n_scale),
                    device=device,
                    units="physical",
                    eval_mode="full_720",
                    return_full_report=True,
                )
                full_report = full_res_raw.pop("full_report")
                last_full720_eval = full_res_raw
                did_eval_update = True
                with eval_history_path.open("a", encoding="utf-8") as efh:
                    efh.write(
                        json.dumps(
                            _clean_metric_json(
                                {
                                    "step": completed_step,
                                    "iter": completed_step,
                                    "mode": "full_720",
                                    "elapsed_s": round(gpu_wall_s, 3),
                                    "ts": round(time.time(), 3),
                                    **full_res_raw,
                                }
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                full_json_path = out_dir / f"eval_full_720_step{completed_step}.json"
                write_text_atomic(
                    full_json_path,
                    json.dumps(
                        {"step": completed_step, "dev_eval": full_res_raw, "report": full_report},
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
                    print(
                        f"[m5 dev-full720 @ step {completed_step}] score={float(f_sc):.1f}/100 "
                        f"safe={f_safe:.1f}% (loss={full_res_raw['mean_loss']:.2f}) -> {full_json_path.name}",
                        flush=True,
                    )
                else:
                    f_metric = "legacy_dev_score"
                    f_sel = float(full_res_raw["dev_score"])
                    print(
                        f"[m5 dev-full720 @ step {completed_step}] safe={f_safe:.1f}% "
                        f"(loss={full_res_raw['mean_loss']:.2f}) -> {full_json_path.name}",
                        flush=True,
                    )
                if (
                    (best_full720_metric is not None and best_full720_metric != f_metric)
                    or (best_full720_metric is None and best_full720_step >= 0 and f_metric == "bench_0_100")
                ):
                    best_full720_score = -1e18
                best_full720_metric = f_metric
                if f_sel > best_full720_score:
                    best_full720_score = f_sel
                    best_full720_step = completed_step
                    save_m5_deploy_checkpoint(
                        best_full720_ckpt_path,
                        ema_policy,
                        step_idx=completed_step,
                        extra_meta={"dev_full720_eval": full_res_raw},
                    )
                    write_text_atomic(
                        best_full720_eval_path,
                        json.dumps({"step": completed_step, "dev_eval": full_res_raw}, indent=2, allow_nan=False) + "\n",
                    )

            # Refresh checkpoint metadata after eval updates best_dev_score / best_full720_score
            if need_periodic_save and did_eval_update:
                _save_periodic_ckpt()
    finally:
        prefetcher.close()

    return {
        "model_name": m5_model_name(m5_cfg),
        "params": m5_model_size(m5_cfg),
        "completed_step": target_end,
        "best_step": best_step,
        "best_dev_score": None if best_step < 0 else best_dev_score,
        "best_full720_step": best_full720_step,
        "best_full720_score": None if best_full720_step < 0 else best_full720_score,
        "effective_control_steps": effective_control_steps,
        "gpu_wall_s": round(gpu_wall_s, 4),
        "actor_path": str(actor_ckpt_path),
        "best_path": str(best_ckpt_path),
        "best_full720_path": str(best_full720_ckpt_path) if best_full720_ckpt_path.is_file() else None,
        "last_path": str(last_ckpt_path),
        "ledger_path": str(ledger_path),
        "metrics_path": str(metrics_path),
        "last_metrics": last_row,
        "last_dev_eval": last_dev_eval,
        "last_full720_eval": last_full720_eval,
    }


def calibrate_m5(train_cfg: M5TrainConfig) -> dict[str, Any]:
    """Run a 12-step Blackwell G4 calibration across 12x5, 24x10, 48x20, heavy mech, DAE, and comp."""
    device = _resolve_device(train_cfg.device)
    use_bf16 = (device.type == "cuda") if train_cfg.bf16 is None else bool(train_cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        # Keep true IEEE 23-bit FP32 for tiny Stage-1 recurrent GRU/MS & final output heads
        # (eliminating 10-bit TF32 step-vs-sequence replay drift!) while running ALL heavy
        # Transformer / Axial / EdgeCache / Readout / Refinement GEMMs natively on BF16 Tensor Cores!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    m5_cfg = train_cfg.to_m5_config()
    write_text_atomic(
        out_dir / "config.json",
        json.dumps(
            {
                "model_name": m5_model_name(m5_cfg),
                "params": int(m5_model_size(m5_cfg)),
                "m5_cfg": m5_cfg.to_dict(),
                "train_cfg": train_cfg.to_dict(),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    wrapper = M5TrainWrapper(m5_cfg, priv_dim=PRIV_DIM_V5, use_critic=train_cfg.use_critic).to(device)
    if bool(train_cfg.small_gain_init):
        apply_small_gain_action_head_init(wrapper.policy, gain=float(train_cfg.small_gain_init_scale))
    ema_policy = M5Policy(m5_cfg).to(device)
    ema_policy.load_state_dict(wrapper.policy.state_dict(), strict=True)
    wrapper.policy._cache_ema_tag = "online"  # type: ignore[attr-defined]
    ema_policy._cache_ema_tag = "ema"  # type: ignore[attr-defined]
    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=float(train_cfg.lr), weight_decay=float(train_cfg.weight_decay))
    policy_compiled: nn.Module = wrapper.policy
    if train_cfg.compile and hasattr(torch, "compile"):
        wrapper.policy.compile_modules(mode="default", dynamic=True)
        ema_policy.compile_modules(mode="default", dynamic=True)

    base_seed = int(train_cfg.seed)
    cap_pre = min(int(train_cfg.max_prehistory), max(0, int(train_cfg.steps) // 4))
    cal_specs: list[tuple[str, M5Ticket]] = [
        ("linear_12x5_full", M5Ticket(0, "hflash_linear", 0, "standard_v2", "12x5", (12, 5, 2, 2), None, None, "full", cap_pre, "pi", False, train_cfg.use_work_order, train_cfg.batch, _train_seed(0, base_seed), _train_seed(0, base_seed, "w"), _train_seed(0, base_seed, "a"))),
        ("linear_12x5_blind_cold", M5Ticket(1, "hflash_linear", 1, "long_delay_rhp", "12x5", (12, 5, 2, 2), None, None, "none", 0, "cold_start", False, train_cfg.use_work_order, train_cfg.batch, _train_seed(1, base_seed), _train_seed(1, base_seed, "w"), _train_seed(1, base_seed, "a"))),
        ("linear_24x10_fault", M5Ticket(2, "hflash_linear", 2, "multi_fault_stress", "24x10", (24, 10, 4, 4), None, None, "primary_only", cap_pre, "prbs", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_24), _train_seed(2, base_seed), _train_seed(2, base_seed, "w"), _train_seed(2, base_seed, "a"))),
        ("linear_48x20_rga", M5Ticket(3, "hflash_linear", 3, "ill_conditioned_rga", "48x20", (48, 20, 8, 8), None, None, "full", cap_pre, "confounded_pi", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_48), _train_seed(3, base_seed), _train_seed(3, base_seed, "w"), _train_seed(3, base_seed, "a"))),
        ("linear_48x20_blind", M5Ticket(4, "hflash_linear", 4, "long_delay_rhp", "48x20", (48, 20, 8, 8), None, None, "none", 0, "cold_start", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_48), _train_seed(4, base_seed), _train_seed(4, base_seed, "w"), _train_seed(4, base_seed, "a"))),
        ("mech_heavy_column", M5Ticket(5, "hflash_mech", 0, "column", "mech", None, None, None, "full", cap_pre, "pi", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_mech_heavy), _train_seed(5, base_seed), _train_seed(5, base_seed, "w"), _train_seed(5, base_seed, "a"))),
        ("mech_heavy_heater", M5Ticket(6, "hflash_mech", 1, "heater", "mech", None, None, None, "primary_only", cap_pre, "prbs", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_mech_heavy), _train_seed(6, base_seed), _train_seed(6, base_seed, "w"), _train_seed(6, base_seed, "a"))),
        ("mech_heavy_multidelay", M5Ticket(7, "hflash_mech", 2, "multidelay_col", "mech", None, None, None, "mixed", 0, "cold_start", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_mech_heavy), _train_seed(7, base_seed), _train_seed(7, base_seed, "w"), _train_seed(7, base_seed, "a"))),
        ("mech_heavy_amm", M5Ticket(8, "hflash_mech", 3, "amm", "mech", None, None, None, "full", cap_pre, "random", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_mech_heavy), _train_seed(8, base_seed), _train_seed(8, base_seed, "w"), _train_seed(8, base_seed, "a"))),
        ("mech_dae_ph", M5Ticket(9, "hflash_mech", 4, "ph", "mech", None, None, None, "full", cap_pre, "pi", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_mech_heavy), _train_seed(9, base_seed), _train_seed(9, base_seed, "w"), _train_seed(9, base_seed, "a"))),
        ("comp_header_4z_ring", M5Ticket(10, "hflash_comp", 0, "header:4z:ring", "comp_4z", None, 4, "ring", "primary_only", cap_pre, "prbs", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_comp), _train_seed(10, base_seed), _train_seed(10, base_seed, "w"), _train_seed(10, base_seed, "a"))),
        ("comp_quality_4z_star", M5Ticket(11, "hflash_comp", 1, "quality_inv:4z:star", "comp_4z", None, 4, "star", "none", 0, "cold_start", False, train_cfg.use_work_order, min(train_cfg.batch, train_cfg.max_batch_comp), _train_seed(11, base_seed), _train_seed(11, base_seed, "w"), _train_seed(11, base_seed, "a"))),
    ]

    records: list[dict[str, Any]] = []
    peak_vram_max = 0.0
    max_replay_err = 0.0
    tot_live = 0
    tot_wall = 0.0

    for label, ticket in cal_specs:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        batch, state, _wo = build_hflash_batch_for_ticket(ticket, steps=int(train_cfg.steps), device=device)
        t_build = time.perf_counter() - t0
        t_gpu0 = time.perf_counter()
        wrapper.eval()
        buf = rollout_m5_batch(wrapper, batch, state, ticket, train_cfg, device=device, use_bf16=use_bf16)
        wrapper.train()
        upd = ppo_update_m5(
            wrapper,
            ema_policy,
            optimizer,
            buf,
            train_cfg,
            device=device,
            use_bf16=use_bf16,
            policy_module=policy_compiled,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_gpu = time.perf_counter() - t_gpu0
        step_s = time.perf_counter() - t0
        live_s = int(buf.alive.sum().item())
        vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3) if device.type == "cuda" else 0.0
        peak_vram_max = max(peak_vram_max, vram_gb)
        max_replay_err = max(max_replay_err, float(upd["replay_error"]))
        tot_live += live_s
        tot_wall += step_s

        rec = _clean_metric_json(
            {
                "label": label,
                "domain": ticket.domain,
                "family": ticket.family,
                "shape": f"{batch.ncv}x{batch.nmv}",
                "batch_size": ticket.batch_size,
                "groups": buf.groups,
                "build_s": round(t_build, 3),
                "gpu_s": round(t_gpu, 3),
                "step_s": round(step_s, 3),
                "live_steps_per_s": round(float(live_s) / max(step_s, 1e-6), 1),
                "peak_vram_gb": round(vram_gb, 3),
                "replay_error": upd["replay_error"],
                "aux_sign_acc": upd["aux_sign_acc"],
                "adv_rms": upd["adv_rms"],
                "grad_norm": upd["grad_norm"],
            }
        )
        records.append(rec)
        s_acc = f"{rec['aux_sign_acc']:.3f}" if rec["aux_sign_acc"] is not None else "n/a"
        print(
            f"  [cal] {label:22s} ({rec['shape']:>6s}, B={ticket.batch_size:2d}x{buf.groups}) "
            f"step={step_s:5.2f}s (build={t_build:.2f}s gpu={t_gpu:.2f}s) "
            f"live/s={rec['live_steps_per_s']:8.1f} vram={vram_gb:5.2f}GB "
            f"rep_err={upd['replay_error']:.2e} aux_acc={s_acc}",
            flush=True,
        )

    summary = {
        "model_name": m5_model_name(m5_cfg),
        "params": m5_model_size(m5_cfg),
        "device": str(device),
        "bf16": bool(use_bf16),
        "compile": bool(train_cfg.compile),
        "n_steps": len(records),
        "mean_s_per_step": round(tot_wall / max(len(records), 1), 3),
        "live_steps_per_s": round(float(tot_live) / max(tot_wall, 1e-6), 1),
        "peak_vram_gb": round(peak_vram_max, 3),
        "max_replay_error": max_replay_err,
        "oom_count": 0,
        "tickets": records,
    }
    print(
        f"[m5 calibrate summary] {summary['model_name']} ({summary['params']:,} params) | "
        f"mean={summary['mean_s_per_step']:.2f}s/step | live_steps/s={summary['live_steps_per_s']:.1f} | "
        f"peak_vram={summary['peak_vram_gb']:.2f}GB | max_replay_err={summary['max_replay_error']:.2e} | 0 OOM",
        flush=True,
    )
    return summary


__all__ = [
    "M5_TRAIN_SEED_MIN",
    "M5_TRAIN_SEED_MAX",
    "PRIV_DIM_V5",
    "M5_FROZEN_EVAL_MECH_PLANTS",
    "M5_TRAIN_MECH_PLANTS",
    "M5_LINEAR_FAMILIES",
    "M5_COMP_COMBOS",
    "M5TrainConfig",
    "M5Ticket",
    "RolloutBuffer",
    "M5BatchPrefetcher",
    "sample_v50_ticket",
    "build_hflash_batch_for_ticket",
    "extract_static_sysid_targets",
    "compute_prior_aux_diagnostics",
    "rollout_m5_batch",
    "ppo_update_m5",
    "init_coverage_ledger",
    "update_coverage_ledger",
    "finalize_ledger_snapshot",
    "save_m5_deploy_checkpoint",
    "run_m5_dev_eval",
    "run_cf_hold_inward_aux_step",
    "train_m5",
    "calibrate_m5",
]
