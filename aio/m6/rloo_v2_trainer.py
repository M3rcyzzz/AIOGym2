"""Pure Black-Box, Teacher-Free, Zero-Critic Phase 2 `CRN-RLOO v2` Trainer for AIO M.6 / M.7-Deep.

Constitutional & Mathematical Guarantees:
  - 100% pure black-box forward-only RL: ZERO differentiable simulator gradients,
    ZERO critic network, ZERO teacher / MPC / Oracle / aux-head calls during rollout or update.
  - Strict training seed isolation: enforces `[10_000_000, 799_999_999]` inclusive on every
    generated HFlash batch (`assert_train_seed_in_band`), matching PR #751.
  - Pure-neural deploy output: `actor.pt`, `best_actor.pt`, and `best_full720.pt` contain ONLY
    clean `M6Policy` or `M7DeepPolicy` `state_dict` + config (`save_rloo_v2_deploy_checkpoint`),
    reloadable directly with `weights_only=True` and zero simulation, anchor, or optimizer references.
  - Reuses EVERY verified `CRN-RLOO v2` primitive directly from `aio/m6/rloo_v2.py` (PR #750)
    and generalized handover / continuous mixed-scale curriculum from
    `aio/m6/handover_curriculum.py` (PR #748), plus zero-sync `compact_ms` fast-path (PR #756)
    and Swarm N's opt-in quiet-then-step cold-blind dual-control slice (`dual_control_blind_prob`).
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import asdict, dataclass, fields as dc_fields, is_dataclass, replace as dc_replace
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
import threading
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn

from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    format_hold_window_split_line,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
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
    _sample_linear_builtin_regulators,
    _train_seed,
    _u64_float,
    save_torch_atomic,
    write_text_atomic,
)
from aio.m6.curriculum_defs import (
    _HAS_MOTHER_GRAPH,
    _SEARCH_LINEAR_SHAPE_DIMS,
    _SEARCH_MECH_PLANT_DECK,
    TRAIN_MOTHER_TOPOLOGIES,
    SearchBatchPrefetcher,
    SearchTicket,
    build_batch_for_search_ticket,
    compute_outer_pi_sp_mask,
)
from aio.m6.day1_curriculum import (
    DAY1_INNER_PI_MISTUNE_PROB,
    DAY1_OUTER_PI_CERT_PROB,
    DAY1_OUTER_PI_CROSS_PV_PROB,
    DAY1_WIRED_RICH_PROFILE,
    DAY1_WIRING_MODE_WEIGHTS,
    sample_day1_wired_rich_ticket,
)
from aio.m6.handover_curriculum import (
    DEFAULT_PRIOR_MODE_WEIGHTS,
    GENERALIZED_PRIOR_MODES,
    PriorDisclosureMask,
    PriorMode,
    apply_generalized_prior_mask,
    build_continuous_mixed_scale_batch,
    sample_continuous_mixed_scale_spec,
    sample_generalized_prior_mode,
    sample_prior_disclosure_mask,
)
from aio.m6.model import (
    BOX_V2_CUBIC,
    BOX_V2_LINEAR,
    BOX_V2_MAX_DELTA,
    CLEAN_OBS_VERSIONS,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    _assert_clean_m6_state_dict,
    box_v2_to_slew_action,
    clip_delta_box_to_bounds,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
    slew_action_to_box_v2,
    y_to_box_v2,
)
from aio.m7.deep_policy import (
    M7_DEEP_ARCH_VERSION,
    M7DeepConfig,
    M7DeepPolicy,
    M7DeepState,
    cat_m7_deep_states,
    export_m7_deep_deploy_state_dict,
    m7_deep_model_name,
    m7_deep_param_count,
)
from aio.m6.edge_pipe_v2 import (
    VALID_EDGE_PRIOR_MODES,
    _SOFTMAX_SINK_INIT_PRIOR,
    migrate_legacy_softor_sel_priors,
    set_policy_edge_prior_mode,
)
from aio.m6.rloo_v2 import (
    DeferCounterfactualOutput,
    apply_dual_mv_sigma_floor,
    ar1_sequence_gaussian_log_prob,
    compute_defer_counterfactual_weights,
    compute_defer_restraint_loss,
    compute_delta_box_anchor_loss,
    compute_delta_box_anchor_loss_with_breakdown,
    compute_log_std_anchor_loss,
    compute_tail_augmented_rloo_advantages,
    resolve_rloo_v2_std,
    sample_ar1_exploration_step,
    sample_subset_mv_explore_mask,
)
from aio.m6.shape_bucket import (
    BucketScratchPool,
    DEFAULT_BATCH_BUCKETS,
    DEFAULT_SHAPE_BUCKETS,
    ShapeBucketSpec,
    build_shape_bucket_spec,
    pad_m6_seq_inputs,
    pad_m6_state,
    pad_m6_step_inputs,
    resolve_shape_bucket,
    unpad_m6_seq_outputs,
    unpad_m6_state,
)
from aio.m6.step_fastpath import (
    CUDAGraphM6Stepper,
    CUDAGraphM7DeepStepper,
    FusedObsFeaturePacker,
    PreallocatedRolloutFrameBuffer,
    StepperBackend,
    _has_inductor_triton,
)
from aio.m6.trainer import (
    _EVENT_TIMING_BIG_SENTINEL,
    _P2_DOM_20,
    _P2_DOM_NO_MO_20,
    _P2_LIN_FAM,
    _P2_PRIOR_20,
    _P2_SHAPE_20,
    _P2_SHAPE_SISO_20,
    _SEQ_KEYS,
    _cat_m6_states,
    _clip_m6_grads,
    _cuda_tf32_matmul_scope,
    _expand_obs_tracker,
    _mask_obs_by_prior,
    _step_cost,
    _update_ema,
    apply_event_timing_augmentation,
    build_m6_optimizer,
    build_phase2_optimizer,
    run_m6_dev_eval,
)
from aio.train import MuonAdamW
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import BIG, DMAX, HORIZON, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.warm_history import WarmHistoryGenerator
from hflash.work_order import compile_work_order

RLOO_V2_TRAIN_SEED_MIN: int = int(M5_TRAIN_SEED_MIN)  # 10_000_000
RLOO_V2_TRAIN_SEED_MAX: int = int(M5_TRAIN_SEED_MAX)  # 799_999_999

_M7_DEEP_CONFIG_ONLY_KEYS: tuple[str, ...] = (
    "k_rev",
    "rev_lags",
    "skip_cv_tail",
    "use_cascaded_ms",
    "use_two_hop",
    "use_mid_refiner",
    "use_latent_readout",
)

# Swarm N Quiet-Then-Step Cold-Blind & Incumbent-PI Partial-Prior Dual-Control Slice
_DUAL_CONTROL_COLD_SHAPES_SISO: tuple[tuple[int, int, int, int], ...] = (
    (1, 1, 0, 0),
    (1, 1, 0, 0),
    (1, 1, 0, 0),
    (1, 1, 0, 0),
    (1, 1, 0, 0),
    (4, 2, 0, 0),
    (6, 3, 0, 0),
    (12, 5, 0, 0),
    (12, 5, 0, 0),
    (24, 10, 0, 0),
)
_DUAL_CONTROL_COLD_SHAPES_MIMO: tuple[tuple[int, int, int, int], ...] = (
    (4, 2, 0, 0),
    (6, 3, 0, 0),
    (12, 5, 0, 0),
    (24, 10, 0, 0),
)
_DUAL_CONTROL_COLD_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "standard_v2",
    "standard_v2",
    "long_delay_rhp",
    "long_delay_rhp",
)
_DUAL_CONTROL_HANDOVER_PRIOR_WEIGHTS: dict[PriorMode, float] = {
    "full": 0.0,
    "sign_only": 0.35,
    "pair_only": 0.15,
    "partial_both": 0.30,
    "none": 0.20,
}

# Balanced Phase 2 sampling decks (prevents unwired prior=full linear starvation when
# combined with dual_control_blind_prob & handover_continuous_prob)
_P2_DOM_BALANCED_20: tuple[str, ...] = (
    ("hflash_linear",) * 12
    + ("hflash_mech",) * 3
    + ("hflash_mother",) * 3
    + ("hflash_comp",) * 2
)
_P2_DOM_BALANCED_NO_MO_20: tuple[str, ...] = (
    ("hflash_linear",) * 13
    + ("hflash_mech",) * 4
    + ("hflash_comp",) * 3
)
_P2_PRIOR_BALANCED_20: tuple[Literal["full", "primary_only", "mixed", "none"], ...] = (
    ("full",) * 10
    + ("primary_only",) * 3
    + ("mixed",) * 3
    + ("none",) * 4
)

# Mainline 4-slot stratified decks (guarantees every grad_accum=4 optimizer step spans
# unwired full-prior linear, wired normal/fault, broad MIMO scale, and mech/comp/blind)
_MAINLINE_CORE_LIN_FAMS: tuple[str, ...] = (
    "standard_v2",
    "boundary_park",
    "long_delay_rhp",
    "step_load_shock",
    "ill_conditioned_rga",
)
_MAINLINE_SLOT0_SHAPES_SISO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "1x1", "2x2",
)
_MAINLINE_SLOT0_SHAPES_MIMO: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "12x5",
    "24x10", "24x10", "24x10",
    "48x20", "48x20",
    "2x2",
)
_MAINLINE_SLOT1_FAMS: tuple[str, ...] = (
    "standard_v2",
    "boundary_park",
    "long_delay_rhp",
    "step_load_shock",
    "grade_transition",
    "strong_nonlinear",
    "multi_fault_stress",
    "multi_fault_stress",
    "multi_fault_stress",
    "multi_fault_stress",
)
_MAINLINE_SLOT1_SHAPES: tuple[str, ...] = (
    "12x5", "12x5", "12x5", "24x10",
)
_MAINLINE_SLOT2_SHAPES_SISO: tuple[str, ...] = (
    "24x10", "24x10", "24x10", "24x10",
    "12x5", "12x5", "12x5", "12x5",
    "48x20", "48x20",
    "1x1", "2x2",
)
_MAINLINE_SLOT2_SHAPES_MIMO: tuple[str, ...] = (
    "24x10", "24x10", "24x10", "24x10",
    "12x5", "12x5", "12x5", "12x5",
    "48x20", "48x20",
    "2x2",
)
_MAINLINE_SLOT3_DOMS_20: tuple[str, ...] = (
    ("hflash_mech",) * 8
    + ("hflash_comp",) * 3
    + ("hflash_mother",) * 2
    + ("hflash_blind",) * 7
)
_MAINLINE_SLOT3_DOMS_NO_MO_20: tuple[str, ...] = (
    ("hflash_mech",) * 9
    + ("hflash_comp",) * 4
    + ("hflash_blind",) * 7
)
_MAINLINE_BLIND_SHAPES_SISO: tuple[str, ...] = ("12x5", "12x5", "12x5", "2x2", "1x1", "1x1")
_MAINLINE_BLIND_SHAPES_MIMO: tuple[str, ...] = ("12x5", "12x5", "12x5", "2x2", "24x10")

_P2_LIN_FAM_NO_UNSTABLE: tuple[str, ...] = tuple(
    f for f in _P2_LIN_FAM if f != "safety_trip_unstable"
)

# Mainline v2 4-slot stratified decks (Swarm S11 causal stability fixes: excludes
# safety_trip_unstable from all slots, boosts long_delay_rhp across slots, and strengthens
# mechanistic safety coverage incl. excstr & exothermic_cstr_direct with gapless deck picks)
_MAINLINE_V2_SLOT0_FAMS: tuple[str, ...] = (
    "standard_v2",
    "boundary_park",
    "long_delay_rhp",
    "long_delay_rhp",
    "step_load_shock",
    "ill_conditioned_rga",
)
_MAINLINE_V2_SLOT1_FAMS: tuple[str, ...] = (
    "standard_v2",
    "boundary_park",
    "long_delay_rhp",
    "long_delay_rhp",
    "long_delay_rhp",
    "step_load_shock",
    "grade_transition",
    "strong_nonlinear",
    "ill_conditioned_rga",
    "multi_fault_stress",
    "multi_fault_stress",
    "multi_fault_stress",
)
_MAINLINE_V2_SLOT2_FAMS: tuple[str, ...] = (
    tuple(f for f in M5_LINEAR_FAMILIES if f != "safety_trip_unstable")
    + (
        "long_delay_rhp",
        "long_delay_rhp",
        "long_delay_rhp",
        "standard_v2",
        "boundary_park",
        "multi_fault_stress",
        "constraint_conflict_cascade",
    )
)
_MAINLINE_V2_SLOT3_DOMS_20: tuple[str, ...] = (
    ("hflash_mech",) * 8
    + ("hflash_blind",) * 5
    + ("hflash_comp",) * 4
    + ("hflash_mother",) * 3
)
_MAINLINE_V2_SLOT3_DOMS_NO_MO_20: tuple[str, ...] = (
    ("hflash_mech",) * 10
    + ("hflash_blind",) * 5
    + ("hflash_comp",) * 5
)
_MAINLINE_V2_MECH_DECK: tuple[str, ...] = M5_TRAIN_MECH_PLANTS + (
    "exothermic_cstr_direct",
    "exothermic_cstr_direct",
    "excstr",
    "excstr",
    "qtank",
    "bldg",
)
assert frozenset(_MAINLINE_V2_MECH_DECK) == frozenset(M5_TRAIN_MECH_PLANTS)


def _deck_pick_with_count(
    items: Sequence[Any], draw_idx: int, salt_seed: int, tag: str
) -> tuple[Any, int]:
    """Deterministic `_deck_pick` returning `(picked, sub_draw_idx)` with gapless per-value indices."""
    n = len(items)
    ep, pos = divmod(int(draw_idx), n)
    rng = random.Random(_mix_hash(salt_seed, ep, tag))
    order = list(range(n))
    rng.shuffle(order)
    picked = items[order[pos]]
    per_ep = sum(1 for x in items if x == picked)
    before = sum(1 for idx_i in order[:pos] if items[idx_i] == picked)
    return picked, ep * per_ep + before


def assert_train_seed_in_band(seed: int, *, context: str = "env_seed") -> int:
    """Enforce strict training seed isolation `[10_000_000, 799_999_999]` inclusive (PR #751)."""
    s = int(seed)
    if not (RLOO_V2_TRAIN_SEED_MIN <= s <= RLOO_V2_TRAIN_SEED_MAX):
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: CRN-RLOO v2 training {context} must lie in "
            f"[{RLOO_V2_TRAIN_SEED_MIN}, {RLOO_V2_TRAIN_SEED_MAX}] inclusive, got {s}"
        )
    return s


def _fn_supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Check via `inspect.signature` whether `fn` accepts `kwarg` (zero breakage across model versions)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if kwarg in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _clean_policy_state_dict(raw_sd: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    clean: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = str(k).replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        clean[nk] = v
    return clean


def _is_m7_deep_payload(raw: Mapping[str, Any]) -> bool:
    """Detect whether a deploy or training checkpoint dict belongs to `M7DeepPolicy`."""
    arch_s = str(raw.get("arch") or "").strip().lower()
    arch_v = str(raw.get("arch_version") or "").strip().lower()
    if "m7_deep" in arch_s or "m7.deep" in arch_s or "m7_deep" in arch_v or "m7.deep" in arch_v:
        return True
    if isinstance(raw.get("m7_deep_cfg"), Mapping):
        return True
    cfg_d = raw.get("config")
    if isinstance(cfg_d, Mapping) and any(k in cfg_d for k in _M7_DEEP_CONFIG_ONLY_KEYS):
        return True
    return False


def _clone_expand_policy_state(
    state: Union[M6State, M7DeepState], K: int
) -> Union[M6State, M7DeepState]:
    if isinstance(state, M7DeepState):
        return state.clone_expand(int(K))
    return M6Policy.clone_expand_state(state, int(K))


def _select_policy_state(
    state: Union[M6State, M7DeepState], idx: torch.Tensor
) -> Union[M6State, M7DeepState]:
    if isinstance(state, M7DeepState):
        return state.select(idx)
    return M6Policy.select_state(state, idx)


def _cat_policy_states(
    sts: Sequence[Union[M6State, M7DeepState]],
) -> Union[M6State, M7DeepState]:
    if isinstance(sts[0], M7DeepState):
        return cat_m7_deep_states(sts)  # type: ignore[arg-type]
    return _cat_m6_states(sts)  # type: ignore[arg-type]


def _move_policy_state_to_device(
    state: Any, device: Union[str, torch.device]
) -> Any:
    """Recursively move detached tensor fields of `M6State` / `M7DeepState` to `device`."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach().to(device=device)
    if is_dataclass(state) and not isinstance(state, type):
        kw = {f.name: _move_policy_state_to_device(getattr(state, f.name), device) for f in dc_fields(state)}
        return type(state)(**kw)
    if isinstance(state, tuple):
        return tuple(_move_policy_state_to_device(v, device) for v in state)
    if isinstance(state, list):
        return [_move_policy_state_to_device(v, device) for v in state]
    return state


def _convert_model_to_bf16_keep_gru_fp32(mod: M6Policy) -> M6Policy:
    """Convert frozen inference/anchor policy to BF16 while keeping recurrent `gru` weights in FP32."""
    mod.to(dtype=torch.bfloat16)
    gru_mod = getattr(mod, "gru", None)
    if isinstance(gru_mod, nn.Module):
        gru_mod.to(dtype=torch.float32)
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def _cast_seq_inputs_for_model(
    model: M6Policy, seq_args: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """Cast the 6 float sequence/step inputs to BF16 when `model` holds native BF16 weights (`dual_mv` untouched)."""
    if model.cv_proj.weight.dtype != torch.bfloat16:
        return seq_args
    return tuple(
        (t.to(dtype=torch.bfloat16) if (i < 6 and t.is_floating_point() and t.dtype != torch.bfloat16) else t)
        for i, t in enumerate(seq_args)
    )


@torch.no_grad()
def _copy_policy_weights_inplace(dst: M6Policy, src: M6Policy) -> None:
    """Copy parameters from `src` to `dst` in-place, preserving `dst` storage pointers and dtypes."""
    for p_dst, p_src in zip(dst.parameters(), src.parameters()):
        if p_src.device == p_dst.device and p_src.dtype == p_dst.dtype:
            p_dst.data.copy_(p_src.data)
        else:
            p_dst.data.copy_(p_src.data.to(device=p_dst.device, dtype=p_dst.dtype))


def save_rloo_v2_deploy_checkpoint(
    policy: M6Policy,
    path: Union[str, Path],
    *,
    checkpoint_step: Optional[int] = None,
    meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a pure-neural deploy checkpoint for either `M6Policy` or `M7DeepPolicy`.

    Preserves exact `M6Policy` format via `save_deploy_checkpoint`, and writes
    `"arch": "m7_deep"` + `"m7_deep_cfg"` (alongside `"config"` & `"arch_version"` for full
    `load_m7_deep_checkpoint` & deploy autoload compatibility) when saving `M7DeepPolicy`.
    """
    if not isinstance(policy, M7DeepPolicy):
        return save_deploy_checkpoint(policy, path, checkpoint_step=checkpoint_step, meta=meta)

    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = policy.cfg.to_dict()
    payload: dict[str, Any] = {
        "arch": "m7_deep",
        "arch_version": M7_DEEP_ARCH_VERSION,
        "model_name": m7_deep_model_name(policy),
        "params": int(m7_deep_param_count(policy)),
        "config": cfg_dict,
        "m7_deep_cfg": cfg_dict,
        "state_dict": export_m7_deep_deploy_state_dict(policy),
    }
    if checkpoint_step is not None:
        payload["checkpoint_step"] = int(checkpoint_step)
    if meta:
        for mk in meta:
            if any(frag in str(mk).lower() for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS):
                raise ValueError(f"Forbidden training-only metadata key {mk!r}")
        payload["meta"] = dict(meta)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


def load_m6_policy_from_checkpoint(
    path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
) -> tuple[M6Policy, dict[str, Any]]:
    """Autoload pure `M6Policy` or `M7DeepPolicy` from a deploy checkpoint (`actor.pt`/`best_full720.pt`) or `last.pt`."""
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Policy init checkpoint not found: {ckpt_path}")

    # Peek with weights_only=True first (secure for deploy checkpoints), falling back for last.pt RNG tuples
    try:
        raw: Any = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint at {ckpt_path}, got {type(raw).__name__}")

    if _is_m7_deep_payload(raw):
        is_training_ckpt = ("ema_policy_state_dict" in raw) or ("policy_state_dict" in raw)
        if not is_training_ckpt:
            for top_k in raw:
                if any(
                    frag in str(top_k).lower()
                    for frag in (*FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper", "ema_state")
                ):
                    raise ValueError(f"Checkpoint {ckpt_path} contains forbidden training-only section {top_k!r}")
        cfg_dict = raw.get("m7_deep_cfg") or raw.get("config")
        if not isinstance(cfg_dict, Mapping):
            raise ValueError(f"M7Deep checkpoint {ckpt_path} missing 'm7_deep_cfg'/'config' dict")
        m7_cfg = M7DeepConfig.from_dict(cfg_dict)
        if is_training_ckpt:
            sd_raw = raw.get("ema_policy_state_dict") or raw.get("policy_state_dict") or raw.get("state_dict")
            if not isinstance(sd_raw, Mapping):
                raise ValueError(f"M7Deep checkpoint {ckpt_path} missing policy state_dict")
            clean_sd = _clean_policy_state_dict(sd_raw)
        else:
            sd_raw = raw.get("state_dict")
            if not isinstance(sd_raw, Mapping):
                raise ValueError(f"M7Deep deploy checkpoint {ckpt_path} missing 'state_dict'")
            clean_sd = _assert_clean_m6_state_dict(sd_raw)
        pol_m7 = M7DeepPolicy(m7_cfg)
        pol_m7.load_state_dict(clean_sd, strict=True)
        pol_m7.to(torch.device(device)).eval()
        meta_m7: dict[str, Any] = {
            "arch": "m7_deep",
            "arch_version": str(raw.get("arch_version") or M7_DEEP_ARCH_VERSION),
            "model_name": str(raw.get("model_name") or m7_deep_model_name(pol_m7)),
            "params": int(raw.get("params") or m7_deep_param_count(pol_m7)),
            "config": m7_cfg.to_dict(),
            "m7_deep_cfg": m7_cfg.to_dict(),
            "checkpoint_step": raw.get("step") or raw.get("checkpoint_step"),
            "path": str(ckpt_path),
        }
        return pol_m7, meta_m7

    try:
        return load_deploy_checkpoint(ckpt_path, device=device)
    except Exception:
        cfg_dict = raw.get("m6_cfg") or raw.get("config")
        if not isinstance(cfg_dict, Mapping):
            raise ValueError(f"Checkpoint {ckpt_path} missing 'm6_cfg'/'config' dict")
        m6_cfg = M6Config.from_dict(cfg_dict)
        sd_raw = raw.get("ema_policy_state_dict") or raw.get("policy_state_dict") or raw.get("state_dict")
        if not isinstance(sd_raw, Mapping):
            raise ValueError(f"Checkpoint {ckpt_path} missing policy state_dict")
        pol = M6Policy(m6_cfg)
        pol.load_state_dict(_clean_policy_state_dict(sd_raw), strict=True)
        pol.to(torch.device(device)).eval()
        meta = {
            "arch": "m6",
            "config": m6_cfg.to_dict(),
            "checkpoint_step": raw.get("step") or raw.get("checkpoint_step"),
            "path": str(ckpt_path),
        }
        return pol, meta


def _repeat_disclosure_mask(mask: PriorDisclosureMask, group_size: int) -> PriorDisclosureMask:
    g = int(group_size)
    return PriorDisclosureMask(
        mode=mask.mode,
        sign_mask=mask.sign_mask.repeat_interleave(g, dim=0),
        pair_mask=mask.pair_mask.repeat_interleave(g, dim=0),
        sign_prob=mask.sign_prob,
        pair_prob=mask.pair_prob,
    )


def _select_disclosure_mask(mask: PriorDisclosureMask, idx: torch.Tensor) -> PriorDisclosureMask:
    i_s = idx.to(device=mask.sign_mask.device, dtype=torch.long)
    i_p = idx.to(device=mask.pair_mask.device, dtype=torch.long)
    return PriorDisclosureMask(
        mode=mask.mode,
        sign_mask=mask.sign_mask.index_select(0, i_s).clone(),
        pair_mask=mask.pair_mask.index_select(0, i_p).clone(),
        sign_prob=mask.sign_prob,
        pair_prob=mask.pair_prob,
    )


def _select_obs_tracker(tr: Optional[M6ObsTracker], idx: torch.Tensor) -> Optional[M6ObsTracker]:
    if tr is None:
        return None
    i = idx.to(device=tr.prev_u.device, dtype=torch.long)
    return M6ObsTracker(
        prev_y=tr.prev_y.index_select(0, i).clone(),
        prev_tgt=tr.prev_tgt.index_select(0, i).clone(),
        prev_u=tr.prev_u.index_select(0, i).clone(),
        prev_act=tr.prev_act.index_select(0, i).clone(),
        has_prev=tr.has_prev.index_select(0, i).clone(),
        prev_du_req_box=(tr.prev_du_req_box.index_select(0, i).clone() if tr.prev_du_req_box is not None else None),
        prev_ach=(tr.prev_ach.index_select(0, i).clone() if tr.prev_ach is not None else None),
        has_prev_ach=(tr.has_prev_ach.index_select(0, i).clone() if tr.has_prev_ach is not None else None),
        readback_stale_steps=(
            tr.readback_stale_steps.index_select(0, i).clone() if tr.readback_stale_steps is not None else None
        ),
    )


def _display_name_for_policy(policy: M6Policy) -> tuple[str, int]:
    if isinstance(policy, M7DeepPolicy):
        return m7_deep_model_name(policy), int(m7_deep_param_count(policy))
    n_params = int(m6_param_count(policy))
    cfg = policy.cfg
    is_m62 = (
        cfg.obs_version in CLEAN_OBS_VERSIONS
        or cfg.action_space == "box_v2"
        or cfg.edge_gate_mode == "softmax_sink"
    )
    m_tag = max(1, int(round(n_params / 1e6))) if n_params >= 500_000 else 0
    if is_m62:
        name = f"AIO M.6.2.{m_tag}M.ZeroKnob" if m_tag > 0 else "AIO M.6.2.ZeroKnob"
    else:
        name = f"AIO M.6.{m_tag}M" if m_tag > 0 else "AIO M.6"
    return name, n_params


@dataclass
class RLOOV2TrainConfig:
    """Configuration for pure black-box, zero-critic, teacher-free Phase 2 `CRN-RLOO v2`."""

    # Core CRN-RLOO v2 algorithmic hyperparameters (Blueprint §3)
    group_size: int = 8
    t_bptt: int = 192
    t_tail: int = 192
    gamma: float = 0.996
    ar1_rho: float = 0.88
    sigma_min: float = 0.08
    sigma_max: float = 0.16
    sigma_init: float = 0.12
    dual_mv_sigma_floor: float = 0.0
    max_explore_mvs: int = 4
    share_mv_mask_across_group: bool = True
    ppo_clip: float = 0.15
    ppo_epochs: int = 2
    target_kl: float = 0.015
    microbatch_units: int = 2
    grad_accum_batches: int = 1
    anchor_weight: float = 0.25
    anchor_beta: float = 0.05
    anchor_space: Literal["delta_box", "y_tanh"] = "delta_box"
    anchor_active_mode: Literal["frozen", "ema"] = "frozen"
    anchor_ema_refresh_steps: int = 10
    anchor_outer_pi_mult: float = 2.0
    anchor_quiet_mult: float = 3.0
    anchor_quiet_thresh: float = 0.02
    defer_cf_weight: float = 0.0
    defer_cf_window: int = 1
    defer_cf_margin: float = 0.02
    defer_cf_scale: float = 5.0
    log_std_anchor_weight: float = 0.0
    surv_weight: float = 4.0
    surv_std_floor: float = 0.0
    op_std_floor: float = 0.5
    quiet_op_std_floor: Optional[float] = None
    adv_clip: float = 4.0
    lr: float = 1e-5
    lr_min_ratio: float = 0.15
    lr_warmup_steps: int = 5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_tau: float = 0.05
    ent_coef: float = 0.0
    bf16: bool = True
    grad_ckpt: Optional[bool] = True
    grad_ckpt_min_nodes: int = 48
    grad_ckpt_max_edges: Optional[int] = None
    use_handover_curriculum: bool = True
    handover_continuous_prob: float = 0.20
    handover_max_loops: int = 48
    dual_control_blind_prob: float = 0.0
    event_timing_aug_prob: float = 0.0
    event_centered_window_prob: float = 0.0
    use_compact_ms: bool = True
    single_slot_mv: bool = False
    edge_prior_mode: Literal["soft_or", "additive"] = "soft_or"
    shape_bucketing: bool = False
    cuda_graph_rollout: bool = False
    compile_model: bool = False
    compile_backend: str = "auto"

    # Run, batching, curriculum, eval & checkpoint settings
    out_dir: str = "runs/m6_rloo_v2"
    init_from: Optional[str] = None
    arch: Literal["auto", "m6", "m7_deep"] = "auto"
    steps: int = 500
    seed: int = 6210
    device: str = "auto"
    batch_units: int = 8
    max_units_24: int = 4
    max_units_48: int = 2
    max_units_mech: int = 4
    prefix_choices: tuple[int, ...] = (0, 32, 64, 128)
    use_work_order: bool = True
    use_mother_graph: bool = True
    include_siso: bool = True
    sampling_profile: Literal["legacy", "balanced", "mainline", "mainline_v2", "day1_wired_rich"] = "legacy"
    warm_history_mode: Literal["auto", "legacy", "natural_rich"] = "auto"
    exclude_unstable_trip: bool = False
    mainline_quiet_prob: Optional[float] = None
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast"
    optimizer: Literal["adamw", "muon_adamw"] = "adamw"
    eval_every: int = 25
    eval_mode: Literal["full_720", "screen_384", "none"] = "screen_384"
    full_eval_steps: tuple[int, ...] = (50, 100, 200, 350, 500)
    eval_suites: tuple[str, ...] = DEV_DIAG_SUITE_ORDER
    save_every: int = 25
    env_workers: int = 0
    env_prefetch: int = 8
    resume: Optional[str] = "AUTO"
    model_size: str = "small"

    def __post_init__(self) -> None:
        if self.sampling_profile not in ("legacy", "balanced", "mainline", "mainline_v2", DAY1_WIRED_RICH_PROFILE):
            raise ValueError(
                f"sampling_profile must be 'legacy', 'balanced', 'mainline', 'mainline_v2', or {DAY1_WIRED_RICH_PROFILE!r}, "
                f"got {self.sampling_profile!r}"
            )
        if str(self.warm_history_mode) not in ("auto", "legacy", "natural_rich"):
            raise ValueError(
                f"warm_history_mode must be 'auto', 'legacy', or 'natural_rich', got {self.warm_history_mode!r}"
            )
        self.warm_history_mode = str(self.warm_history_mode)  # type: ignore[assignment]
        if self.anchor_space not in ("delta_box", "y_tanh"):
            raise ValueError(f"anchor_space must be 'delta_box' or 'y_tanh', got {self.anchor_space!r}")
        if self.anchor_active_mode not in ("frozen", "ema"):
            raise ValueError(
                f"anchor_active_mode must be 'frozen' or 'ema', got {self.anchor_active_mode!r}"
            )
        if int(self.anchor_ema_refresh_steps) < 1:
            raise ValueError(
                f"anchor_ema_refresh_steps must be >= 1, got {self.anchor_ema_refresh_steps}"
            )
        self.anchor_ema_refresh_steps = int(self.anchor_ema_refresh_steps)
        if self.grad_ckpt_max_edges is not None:
            gme = int(self.grad_ckpt_max_edges)
            if gme < 0:
                raise ValueError(f"grad_ckpt_max_edges must be >= 0 or None, got {self.grad_ckpt_max_edges}")
            self.grad_ckpt_max_edges = gme
        if self.mainline_quiet_prob is not None:
            mqp = float(self.mainline_quiet_prob)
            if not (math.isfinite(mqp) and 0.0 <= mqp <= 1.0):
                raise ValueError(f"mainline_quiet_prob must be in [0, 1] or None, got {self.mainline_quiet_prob}")
            self.mainline_quiet_prob = mqp
        if self.quiet_op_std_floor is not None:
            qosf = float(self.quiet_op_std_floor)
            if not (math.isfinite(qosf) and qosf >= 0.0):
                raise ValueError(
                    f"quiet_op_std_floor must be finite and >= 0 or None, got {self.quiet_op_std_floor}"
                )
            self.quiet_op_std_floor = qosf
        if int(self.group_size) < 2:
            raise ValueError(f"group_size must be >= 2 for LOO baseline, got {self.group_size}")
        if int(self.t_bptt) < 1:
            raise ValueError(f"t_bptt must be >= 1, got {self.t_bptt}")
        if int(self.t_tail) < 0:
            raise ValueError(f"t_tail must be >= 0, got {self.t_tail}")
        if not (math.isfinite(self.gamma) and 0.0 < float(self.gamma) <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if not (math.isfinite(self.ar1_rho) and 0.0 <= float(self.ar1_rho) < 1.0):
            raise ValueError(f"ar1_rho must be in [0, 1), got {self.ar1_rho}")
        if not (
            math.isfinite(self.sigma_min)
            and math.isfinite(self.sigma_max)
            and math.isfinite(self.sigma_init)
            and 0.0 < float(self.sigma_min) <= float(self.sigma_init) <= float(self.sigma_max)
        ):
            raise ValueError(
                f"Expected 0 < sigma_min <= sigma_init <= sigma_max, "
                f"got ({self.sigma_min}, {self.sigma_init}, {self.sigma_max})"
            )
        if not (math.isfinite(self.dual_mv_sigma_floor) and 0.0 <= float(self.dual_mv_sigma_floor) <= 0.5):
            raise ValueError(
                f"dual_mv_sigma_floor must be finite and in [0.0, 0.5], got {self.dual_mv_sigma_floor}"
            )
        self.dual_mv_sigma_floor = float(self.dual_mv_sigma_floor)
        if int(self.max_explore_mvs) < 1:
            raise ValueError(f"max_explore_mvs must be >= 1, got {self.max_explore_mvs}")
        if not (math.isfinite(self.ppo_clip) and float(self.ppo_clip) > 0.0):
            raise ValueError(f"ppo_clip must be > 0, got {self.ppo_clip}")
        if int(self.ppo_epochs) < 1:
            raise ValueError(f"ppo_epochs must be >= 1, got {self.ppo_epochs}")
        if int(self.microbatch_units) < 1:
            raise ValueError(f"microbatch_units must be >= 1, got {self.microbatch_units}")
        if int(self.grad_accum_batches) < 1:
            raise ValueError(f"grad_accum_batches must be >= 1, got {self.grad_accum_batches}")
        if not (math.isfinite(self.event_timing_aug_prob) and 0.0 <= float(self.event_timing_aug_prob) <= 1.0):
            raise ValueError(f"event_timing_aug_prob must be in [0, 1], got {self.event_timing_aug_prob}")
        if not (
            math.isfinite(self.event_centered_window_prob)
            and 0.0 <= float(self.event_centered_window_prob) <= 1.0
        ):
            raise ValueError(
                f"event_centered_window_prob must be in [0, 1], got {self.event_centered_window_prob}"
            )
        self.event_centered_window_prob = float(self.event_centered_window_prob)
        for nm in (
            "target_kl",
            "anchor_weight",
            "anchor_outer_pi_mult",
            "anchor_quiet_mult",
            "anchor_quiet_thresh",
            "defer_cf_weight",
            "defer_cf_margin",
            "log_std_anchor_weight",
            "surv_weight",
            "surv_std_floor",
            "op_std_floor",
            "weight_decay",
            "ent_coef",
        ):
            val = float(getattr(self, nm))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{nm} must be finite and >= 0, got {val}")
        for nm in ("anchor_beta", "defer_cf_scale", "adv_clip", "lr", "grad_clip"):
            val = float(getattr(self, nm))
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{nm} must be finite and > 0, got {val}")
        if int(self.defer_cf_window) < 1:
            raise ValueError(f"defer_cf_window must be >= 1, got {self.defer_cf_window}")
        if not (math.isfinite(self.ema_tau) and 0.0 < float(self.ema_tau) <= 1.0):
            raise ValueError(f"ema_tau must be in (0, 1], got {self.ema_tau}")
        if not (math.isfinite(self.handover_continuous_prob) and 0.0 <= float(self.handover_continuous_prob) <= 1.0):
            raise ValueError(f"handover_continuous_prob must be in [0, 1], got {self.handover_continuous_prob}")
        if not (math.isfinite(self.dual_control_blind_prob) and 0.0 <= float(self.dual_control_blind_prob) <= 1.0):
            raise ValueError(f"dual_control_blind_prob must be in [0, 1], got {self.dual_control_blind_prob}")
        if int(self.handover_max_loops) < 2:
            raise ValueError(f"handover_max_loops must be >= 2, got {self.handover_max_loops}")
        if self.arch not in ("auto", "m6", "m7_deep"):
            raise ValueError(f"Unsupported arch={self.arch!r}; expected 'auto', 'm6', or 'm7_deep'")
        if int(self.steps) < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        if int(self.batch_units) < 1:
            raise ValueError(f"batch_units must be >= 1, got {self.batch_units}")
        if self.eval_mode not in ("full_720", "screen_384", "none"):
            raise ValueError(f"Unsupported eval_mode={self.eval_mode!r}; expected 'full_720', 'screen_384', or 'none'")
        if self.optimizer not in ("adamw", "muon_adamw"):
            raise ValueError(f"Unsupported optimizer={self.optimizer!r}; expected 'adamw' or 'muon_adamw'")
        self.prefix_choices = tuple(max(0, int(k)) for k in self.prefix_choices) or (0,)
        self.full_eval_steps = tuple(sorted({int(s) for s in self.full_eval_steps if int(s) > 0}))
        self.eval_suites = tuple(str(s) for s in self.eval_suites)
        self.share_mv_mask_across_group = bool(self.share_mv_mask_across_group)
        self.use_handover_curriculum = bool(self.use_handover_curriculum)
        self.use_compact_ms = bool(self.use_compact_ms)
        self.single_slot_mv = bool(self.single_slot_mv)
        if str(self.edge_prior_mode) not in VALID_EDGE_PRIOR_MODES:
            raise ValueError(
                f"Unsupported edge_prior_mode={self.edge_prior_mode!r}; valid: {VALID_EDGE_PRIOR_MODES}"
            )
        self.shape_bucketing = bool(self.shape_bucketing)
        self.cuda_graph_rollout = bool(self.cuda_graph_rollout)
        self.compile_model = bool(self.compile_model)
        self.compile_backend = str(self.compile_backend).strip() or "auto"
        self.bf16 = bool(self.bf16)
        self.exclude_unstable_trip = bool(self.exclude_unstable_trip)

    @property
    def effective_warm_history_mode(self) -> Literal["legacy", "natural_rich"]:
        if self.warm_history_mode == "auto":
            return "natural_rich" if self.sampling_profile == DAY1_WIRED_RICH_PROFILE else "legacy"
        return self.warm_history_mode  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prefix_choices"] = list(self.prefix_choices)
        d["full_eval_steps"] = list(self.full_eval_steps)
        d["eval_suites"] = list(self.eval_suites)
        return d


# ==============================================================================
# Strict Train-Seed Batch Sampling & HFlash Builders
# ==============================================================================
def sample_rloo_v2_ticket(step_idx: int, cfg: RLOOV2TrainConfig) -> SearchTicket:
    """Deterministically sample a multi-domain Phase 2 HFlash ticket strictly in `[10_000_000, 799_999_999]`."""
    bs = int(cfg.seed) + 77_000
    en_mo = bool(cfg.use_mother_graph) and _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0
    profile = str(cfg.sampling_profile)

    e_seed = assert_train_seed_in_band(_train_seed(step_idx, bs, "m6_rloov2_env"), context="env_seed")
    w_seed = assert_train_seed_in_band(_train_seed(step_idx, bs, "m6_rloov2_wo"), context="wo_seed")
    a_seed = assert_train_seed_in_band(_train_seed(step_idx, bs, "m6_rloov2_act"), context="act_seed")

    hq = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_quiet"))
    hw = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_wired"))
    k0 = int(cfg.prefix_choices[int(_mix_hash(bs, step_idx, "m6_rloov2_k0") % len(cfg.prefix_choices))])
    t_id = 2_000_000 + int(step_idx)

    def _linear_bsz(sh_name: str) -> int:
        if sh_name == "48x20":
            return max(1, min(int(cfg.batch_units), int(cfg.max_units_48)))
        if sh_name == "24x10":
            return max(1, min(int(cfg.batch_units), int(cfg.max_units_24)))
        return max(1, int(cfg.batch_units))

    if profile == DAY1_WIRED_RICH_PROFILE:
        max_pre = max(int(k) for k in cfg.prefix_choices) if cfg.prefix_choices else 128
        return sample_day1_wired_rich_ticket(
            step_idx,
            base_seed=int(cfg.seed),
            batch_size=int(cfg.batch_units),
            max_batch_24=int(cfg.max_units_24),
            max_batch_48=int(cfg.max_units_48),
            max_batch_mech=int(cfg.max_units_mech),
            max_prehistory=max(max_pre, 0),
            prefix_choices=cfg.prefix_choices,
            use_work_order=bool(cfg.use_work_order),
            use_mother_graph=bool(cfg.use_mother_graph),
            include_siso=bool(cfg.include_siso),
            include_stitch=False,
            exclude_unstable_trip=bool(cfg.exclude_unstable_trip),
            quiet_prob=cfg.mainline_quiet_prob,
            ticket_id_offset=2_000_000,
        )

    if profile == "mainline":
        slot = int(step_idx) % 4
        cycle = int(step_idx) // 4
        ml_qp: Optional[float] = None if cfg.mainline_quiet_prob is None else float(cfg.mainline_quiet_prob)
        if slot == 0:
            # Slot 0: Unwired full-prior linear MIMO across core closed-loop regimes
            sh = str(
                _deck_pick(
                    _MAINLINE_SLOT0_SHAPES_SISO if cfg.include_siso else _MAINLINE_SLOT0_SHAPES_MIMO,
                    cycle, bs, "m6_rloov2_ml_s0_sh",
                )
            )
            fam = str(_deck_pick(_MAINLINE_CORE_LIN_FAMS, cycle, bs, "m6_rloov2_ml_s0_fam"))
            quiet = hq < (0.12 if ml_qp is None else ml_qp)
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, "full", k0, "policy", quiet, False, _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        if slot == 1:
            # Slot 1: Wired normal + concurrent fault linear MIMO (incl. calm preservation when ml_qp is set)
            sh = str(_deck_pick(_MAINLINE_SLOT1_SHAPES, cycle, bs, "m6_rloov2_ml_s1_sh"))
            fam = str(_deck_pick(_MAINLINE_SLOT1_FAMS, cycle, bs, "m6_rloov2_ml_s1_fam"))
            hp = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_ml_s1_prior"))
            pm_s1: Literal["full", "primary_only", "mixed", "none"] = "full" if hp < 0.75 else "mixed"
            quiet_s1 = False if ml_qp is None else ((hq < ml_qp) and (fam != "safety_trip_unstable"))
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, pm_s1, k0, "policy", quiet_s1, bool(cfg.use_work_order),
                _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        if slot == 2:
            # Slot 2: Broad multi-scale linear generalist (all regimes + calm preservation incl. 48x20)
            sh = str(
                _deck_pick(
                    _MAINLINE_SLOT2_SHAPES_SISO if cfg.include_siso else _MAINLINE_SLOT2_SHAPES_MIMO,
                    cycle, bs, "m6_rloov2_ml_s2_sh",
                )
            )
            lin_fam_deck = _P2_LIN_FAM_NO_UNSTABLE if cfg.exclude_unstable_trip else _P2_LIN_FAM
            fam = str(_deck_pick(lin_fam_deck, cycle, bs, "m6_rloov2_ml_s2_fam"))
            hp = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_ml_s2_prior"))
            pm_s2: Literal["full", "primary_only", "mixed", "none"] = "full" if hp < 0.70 else "mixed"
            if ml_qp is None:
                quiet = (hq < 0.15) and (fam not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition"))
            else:
                quiet = (hq < ml_qp) and (fam != "safety_trip_unstable")
            wired = bool(cfg.use_work_order) and (hw < (0.75 if fam == "multi_fault_stress" else 0.35))
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, pm_s2, k0, "policy", quiet, wired, _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        # Slot 3: Generalist safety (mech, comp/mother) & blind control
        s3_dom = str(
            _deck_pick(
                _MAINLINE_SLOT3_DOMS_20 if en_mo else _MAINLINE_SLOT3_DOMS_NO_MO_20,
                cycle, bs, "m6_rloov2_ml_s3_dom",
            )
        )
        if s3_dom == "hflash_blind":
            sh = str(
                _deck_pick(
                    _MAINLINE_BLIND_SHAPES_SISO if cfg.include_siso else _MAINLINE_BLIND_SHAPES_MIMO,
                    cycle, bs, "m6_rloov2_ml_s3_bsh",
                )
            )
            fam = str(_deck_pick(_MAINLINE_CORE_LIN_FAMS, cycle, bs, "m6_rloov2_ml_s3_bfam"))
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, "none", k0, "prbs", hq < (0.10 if ml_qp is None else ml_qp),
                False, _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        if s3_dom == "hflash_mech":
            pl = str(_deck_pick(_SEARCH_MECH_PLANT_DECK, cycle, bs, "m6_rloov2_ml_s3_mech"))
            heavy = (M5_TRAIN_MECH_NX.get(pl, 8) >= 40) or (pl in M5_TRAIN_MECH_DAE)
            bsz = max(1, int(cfg.max_units_mech) // 2) if heavy else int(cfg.max_units_mech)
            return SearchTicket(
                t_id, "hflash_mech", int(step_idx), pl, "mech", None, None, None, None, "full", k0, "policy",
                hq < (0.12 if ml_qp is None else ml_qp), bool(cfg.use_work_order) and (hw < 0.50),
                max(1, min(int(cfg.batch_units), bsz)), e_seed, w_seed, a_seed,
            )
        if s3_dom == "hflash_mother" and en_mo:
            topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, cycle, bs, "m6_rloov2_ml_s3_mo"))
            return SearchTicket(
                t_id, "hflash_mother", int(step_idx), f"mother:{topo}", "mother", None, None, None, topo,
                "full", k0, "policy", hq < (0.10 if ml_qp is None else ml_qp),
                bool(cfg.use_work_order) and (hw < 0.50),
                max(1, min(int(cfg.batch_units), int(cfg.max_units_mech))), e_seed, w_seed, a_seed,
            )
        cf, cz, ct = _deck_pick(M5_COMP_COMBOS, cycle, bs, "m6_rloov2_ml_s3_comp")
        return SearchTicket(
            t_id, "hflash_comp", int(step_idx), f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None, int(cz), str(ct), None,
            "full", k0, "policy", hq < (0.10 if ml_qp is None else ml_qp),
            bool(cfg.use_work_order) and (hw < 0.50),
            max(1, min(int(cfg.batch_units), int(cfg.max_units_mech))), e_seed, w_seed, a_seed,
        )

    if profile == "mainline_v2":
        slot = int(step_idx) % 4
        cycle = int(step_idx) // 4
        ml_qp = None if cfg.mainline_quiet_prob is None else float(cfg.mainline_quiet_prob)
        if slot == 0:
            # Slot 0: Unwired full-prior linear MIMO with 33% long_delay_rhp (0% safety_trip_unstable)
            sh = str(
                _deck_pick(
                    _MAINLINE_SLOT0_SHAPES_SISO if cfg.include_siso else _MAINLINE_SLOT0_SHAPES_MIMO,
                    cycle, bs, "m6_rloov2_mlv2_s0_sh",
                )
            )
            fam = str(_deck_pick(_MAINLINE_V2_SLOT0_FAMS, cycle, bs, "m6_rloov2_mlv2_s0_fam"))
            quiet = hq < (0.12 if ml_qp is None else ml_qp)
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, "full", k0, "policy", quiet, False, _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        if slot == 1:
            # Slot 1: Wired normal + multi_fault_stress + long_delay_rhp (0% safety_trip_unstable)
            sh = str(_deck_pick(_MAINLINE_SLOT1_SHAPES, cycle, bs, "m6_rloov2_mlv2_s1_sh"))
            fam = str(_deck_pick(_MAINLINE_V2_SLOT1_FAMS, cycle, bs, "m6_rloov2_mlv2_s1_fam"))
            hp = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_mlv2_s1_prior"))
            pm_s1 = "full" if hp < 0.75 else "mixed"
            quiet_s1 = False if ml_qp is None else (hq < ml_qp)
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, pm_s1, k0, "policy", quiet_s1, bool(cfg.use_work_order),
                _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        if slot == 2:
            # Slot 2: Broad multi-scale linear generalist excluding safety_trip_unstable
            sh = str(
                _deck_pick(
                    _MAINLINE_SLOT2_SHAPES_SISO if cfg.include_siso else _MAINLINE_SLOT2_SHAPES_MIMO,
                    cycle, bs, "m6_rloov2_mlv2_s2_sh",
                )
            )
            fam = str(_deck_pick(_MAINLINE_V2_SLOT2_FAMS, cycle, bs, "m6_rloov2_mlv2_s2_fam"))
            hp = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_mlv2_s2_prior"))
            pm_s2 = "full" if hp < 0.70 else "mixed"
            if ml_qp is None:
                quiet = (hq < 0.15) and (fam not in ("multi_fault_stress", "grade_transition"))
            else:
                quiet = hq < ml_qp
            wired = bool(cfg.use_work_order) and (hw < (0.75 if fam == "multi_fault_stress" else 0.35))
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, pm_s2, k0, "policy", quiet, wired, _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        # Slot 3: Balanced generalist with stronger mechanistic safety share (40% mech, 25% blind, 20% comp, 15% mother)
        s3_dom_raw, s3_sub_idx = _deck_pick_with_count(
            _MAINLINE_V2_SLOT3_DOMS_20 if en_mo else _MAINLINE_V2_SLOT3_DOMS_NO_MO_20,
            cycle, bs, "m6_rloov2_mlv2_s3_dom",
        )
        s3_dom = str(s3_dom_raw)
        if s3_dom == "hflash_blind":
            sh = str(
                _deck_pick(
                    _MAINLINE_BLIND_SHAPES_SISO if cfg.include_siso else _MAINLINE_BLIND_SHAPES_MIMO,
                    s3_sub_idx, bs, "m6_rloov2_mlv2_s3_bsh",
                )
            )
            fam = str(_deck_pick(_MAINLINE_V2_SLOT0_FAMS, s3_sub_idx, bs, "m6_rloov2_mlv2_s3_bfam"))
            return SearchTicket(
                t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
                None, None, None, "none", k0, "prbs", hq < (0.10 if ml_qp is None else ml_qp),
                False, _linear_bsz(sh), e_seed, w_seed, a_seed,
            )
        if s3_dom == "hflash_mech":
            pl = str(_deck_pick(_MAINLINE_V2_MECH_DECK, s3_sub_idx, bs, "m6_rloov2_mlv2_s3_mech"))
            heavy = (M5_TRAIN_MECH_NX.get(pl, 8) >= 40) or (pl in M5_TRAIN_MECH_DAE)
            bsz = max(1, int(cfg.max_units_mech) // 2) if heavy else int(cfg.max_units_mech)
            return SearchTicket(
                t_id, "hflash_mech", int(step_idx), pl, "mech", None, None, None, None, "full", k0, "policy",
                hq < (0.12 if ml_qp is None else ml_qp), bool(cfg.use_work_order) and (hw < 0.50),
                max(1, min(int(cfg.batch_units), bsz)), e_seed, w_seed, a_seed,
            )
        if s3_dom == "hflash_mother" and en_mo:
            topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, s3_sub_idx, bs, "m6_rloov2_mlv2_s3_mo"))
            return SearchTicket(
                t_id, "hflash_mother", int(step_idx), f"mother:{topo}", "mother", None, None, None, topo,
                "full", k0, "policy", hq < (0.10 if ml_qp is None else ml_qp),
                bool(cfg.use_work_order) and (hw < 0.50),
                max(1, min(int(cfg.batch_units), int(cfg.max_units_mech))), e_seed, w_seed, a_seed,
            )
        cf, cz, ct = _deck_pick(M5_COMP_COMBOS, s3_sub_idx, bs, "m6_rloov2_mlv2_s3_comp")
        return SearchTicket(
            t_id, "hflash_comp", int(step_idx), f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None, int(cz), str(ct), None,
            "full", k0, "policy", hq < (0.10 if ml_qp is None else ml_qp),
            bool(cfg.use_work_order) and (hw < 0.50),
            max(1, min(int(cfg.batch_units), int(cfg.max_units_mech))), e_seed, w_seed, a_seed,
        )

    balanced = profile == "balanced"
    dom_deck = (_P2_DOM_BALANCED_20 if en_mo else _P2_DOM_BALANCED_NO_MO_20) if balanced else (_P2_DOM_20 if en_mo else _P2_DOM_NO_MO_20)
    prior_deck = _P2_PRIOR_BALANCED_20 if balanced else _P2_PRIOR_20
    dom = str(_deck_pick(dom_deck, step_idx, bs, "m6_rloov2_dom_v1"))
    pmode: Literal["full", "primary_only", "mixed", "none"] = _deck_pick(prior_deck, step_idx, bs, "m6_rloov2_prior_v1")
    pre_m = "prbs" if pmode == "none" else "policy"

    if dom == "hflash_linear":
        sh = str(
            _deck_pick(
                _P2_SHAPE_SISO_20 if cfg.include_siso else _P2_SHAPE_20,
                step_idx,
                bs,
                "m6_rloov2_shape_siso_v1" if cfg.include_siso else "m6_rloov2_shape",
            )
        )
        lin_fam_deck = _P2_LIN_FAM_NO_UNSTABLE if cfg.exclude_unstable_trip else _P2_LIN_FAM
        fam = str(_deck_pick(lin_fam_deck, step_idx, bs, "m6_rloov2_linfam"))
        quiet = (hq < 0.12) and (fam not in ("multi_fault_stress", "safety_trip_unstable", "grade_transition"))
        normal_wired_p = 0.50 if balanced else 0.65
        wired = bool(cfg.use_work_order) and (hw < (0.75 if fam == "multi_fault_stress" else normal_wired_p))
        return SearchTicket(
            t_id, "hflash_linear", int(step_idx), fam, sh, _SEARCH_LINEAR_SHAPE_DIMS[sh],
            None, None, None, pmode, k0, pre_m, quiet, wired, _linear_bsz(sh), e_seed, w_seed, a_seed,
        )
    if dom == "hflash_mech":
        pl = str(_deck_pick(_SEARCH_MECH_PLANT_DECK, step_idx, bs, "m6_rloov2_mech"))
        heavy = (M5_TRAIN_MECH_NX.get(pl, 8) >= 40) or (pl in M5_TRAIN_MECH_DAE)
        bsz = max(1, int(cfg.max_units_mech) // 2) if heavy else int(cfg.max_units_mech)
        return SearchTicket(
            t_id, "hflash_mech", int(step_idx), pl, "mech", None, None, None, None, pmode, k0, pre_m,
            hq < 0.12, bool(cfg.use_work_order) and (hw < 0.55), max(1, min(int(cfg.batch_units), bsz)),
            e_seed, w_seed, a_seed,
        )
    if dom == "hflash_mother" and en_mo:
        topo = str(_deck_pick(TRAIN_MOTHER_TOPOLOGIES, step_idx, bs, "m6_rloov2_mother"))
        return SearchTicket(
            t_id, "hflash_mother", int(step_idx), f"mother:{topo}", "mother", None, None, None, topo, pmode, k0, pre_m,
            hq < 0.10, bool(cfg.use_work_order) and (hw < 0.60), max(1, min(int(cfg.batch_units), int(cfg.max_units_mech))),
            e_seed, w_seed, a_seed,
        )
    cf, cz, ct = _deck_pick(M5_COMP_COMBOS, step_idx, bs, "m6_rloov2_comp")
    return SearchTicket(
        t_id, "hflash_comp", int(step_idx), f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None, int(cz), str(ct), None,
        pmode, k0, pre_m, hq < 0.10, bool(cfg.use_work_order) and (hw < 0.55),
        max(1, min(int(cfg.batch_units), int(cfg.max_units_mech))), e_seed, w_seed, a_seed,
    )


def build_hflash_linear_arena_batch(
    *,
    batch_units: int,
    dims: Union[str, Sequence[int]],
    seed: int,
    steps: int,
    device: Union[str, torch.device] = "cpu",
    prior: str = "full",
    quiet: bool = False,
    family: Optional[str] = None,
    use_work_order: bool = False,
    wo_seed: Optional[int] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build a linear HFlash batch directly via `HflashLinearArena` with strict `[10M, 799_999_999]` guard."""
    from types import SimpleNamespace
    from aio.m4.hflash_arena import HflashLinearArena
    from hflash.core.step import reset as hflash_reset

    env_seed = assert_train_seed_in_band(seed, context="HflashLinearArena.seed")
    arena_cfg = SimpleNamespace(window=64, archive=0)
    arena = HflashLinearArena(
        arena_cfg,
        b=max(1, int(batch_units)),
        dims=dims,
        seed=env_seed,
        device=device,
        steps=max(1, int(steps)),
        prior=prior,
        history="cold_start",
        guard_mode=guard_mode,
        family=family,
        quiet=bool(quiet),
        allow_eval_seed=False,
    )
    batch: ProcessBatch = arena._batch
    if use_work_order:
        ws = assert_train_seed_in_band(
            env_seed if wo_seed is None else int(wo_seed),
            context="HflashLinearArena.wo_seed",
        )
        m5_stub = M5Ticket(
            step_idx=0, domain="hflash_linear", domain_draw_idx=0, family=str(family or "standard_v2"),
            shape=f"{batch.ncv}x{batch.nmv}", dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
            comp_z=None, comp_topology=None, prior_mode="full", prehistory_steps=0, prehistory_mode="cold_start",
            quiet=bool(quiet), use_work_order=True, batch_size=int(batch.n),
            env_seed=env_seed, wo_seed=ws, action_seed=env_seed,
        )
        recipe = _build_work_order_recipe(m5_stub, steps=max(1, int(steps)))
        lin_reg = _sample_linear_builtin_regulators(batch, seed=ws)
        wo = compile_work_order(batch.to("cpu"), recipe, seed=ws, builtin_regulators=lin_reg, calm_reset=bool(quiet))
        dev = torch.device(device)
        batch = wo.batch.to(dev) if dev.type != "cpu" else wo.batch
        state = wo.initial_state.to(dev) if dev.type != "cpu" else wo.initial_state
    else:
        state = hflash_reset(batch, calm=bool(quiet))
    return batch, state, {
        "domain": "hflash_linear",
        "family": str(family or "mixed_linear"),
        "prior_mode": str(prior),
        "prehistory_steps": 0,
        "quiet": bool(quiet),
        "wired": bool(use_work_order),
        "env_seed": env_seed,
    }


def _build_continuous_handover_batch(
    step_idx: int,
    cfg: RLOOV2TrainConfig,
    *,
    device: torch.device,
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build a continuous mixed-scale (`2..handover_max_loops`) batch with strict train-seed isolation."""
    bs = int(cfg.seed) + 93_000
    env_seed = assert_train_seed_in_band(_train_seed(step_idx, bs, "m6_rloov2_cont_env"), context="cont_env_seed")
    wo_seed = assert_train_seed_in_band(_train_seed(step_idx, bs, "m6_rloov2_cont_wo"), context="cont_wo_seed")
    py_rng = random.Random(int(_mix_hash(bs, step_idx, "m6_rloov2_cont_spec")) & 0x7FFFFFFF)
    spec = sample_continuous_mixed_scale_spec(py_rng, max_loops=int(cfg.handover_max_loops))

    if spec.total_cv >= 32:
        bsz = min(int(cfg.batch_units), int(cfg.max_units_48))
    elif spec.total_cv >= 18:
        bsz = min(int(cfg.batch_units), int(cfg.max_units_24))
    else:
        bsz = int(cfg.batch_units)
    bsz = max(1, bsz)

    k0 = int(cfg.prefix_choices[int(_mix_hash(bs, step_idx, "m6_rloov2_cont_k0") % len(cfg.prefix_choices))])
    cont_qp = (
        float(cfg.mainline_quiet_prob)
        if (str(cfg.sampling_profile) in ("mainline", "mainline_v2", DAY1_WIRED_RICH_PROFILE) and cfg.mainline_quiet_prob is not None)
        else 0.10
    )
    quiet = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_cont_quiet")) < cont_qp
    wired = bool(cfg.use_work_order) and (_u64_float(_mix_hash(bs, step_idx, "m6_rloov2_cont_wired")) < 0.50)
    ctrl_steps = int(cfg.t_bptt) + int(cfg.t_tail)

    batch, state, info = build_continuous_mixed_scale_batch(
        spec,
        batch_size=bsz,
        steps=ctrl_steps,
        prehistory_steps=k0,
        quiet=quiet,
        seed=env_seed,
        device="cpu" if wired else device,
    )
    if wired:
        use_day1_w = str(cfg.sampling_profile) == DAY1_WIRED_RICH_PROFILE
        m5_stub = M5Ticket(
            step_idx=int(step_idx),
            domain="hflash_linear",
            domain_draw_idx=int(step_idx),
            family=f"cont_{spec.pack_kind}",
            shape=f"{batch.ncv}x{batch.nmv}",
            dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
            comp_z=None,
            comp_topology=None,
            prior_mode="full",
            prehistory_steps=k0,
            prehistory_mode="policy",
            quiet=quiet,
            use_work_order=True,
            batch_size=bsz,
            env_seed=env_seed,
            wo_seed=wo_seed,
            action_seed=env_seed,
            outer_pi_certified_dir_prob=(DAY1_OUTER_PI_CERT_PROB if use_day1_w else 0.0),
            wiring_mode_weights=(DAY1_WIRING_MODE_WEIGHTS if use_day1_w else None),
            outer_pi_cross_pv_cascade_prob=(DAY1_OUTER_PI_CROSS_PV_PROB if use_day1_w else 0.0),
            inner_pi_mistune_prob=(DAY1_INNER_PI_MISTUNE_PROB if (use_day1_w and not quiet) else 0.0),
        )
        recipe = _build_work_order_recipe(m5_stub, steps=ctrl_steps)
        lin_reg = _sample_linear_builtin_regulators(batch, seed=wo_seed)
        wo = compile_work_order(batch, recipe, seed=wo_seed, builtin_regulators=lin_reg, calm_reset=quiet)
        batch, state = wo.batch, wo.initial_state
        if device.type != "cpu":
            batch = batch.pin_memory().to(device) if device.type == "cuda" else batch.to(device)
            state = state.to(device)

    cont_pre_mode = (
        ("quiet_calm" if quiet else ("none" if k0 <= 0 else "warm_natural"))
        if cfg.effective_warm_history_mode == "natural_rich"
        else "auto"
    )
    return batch, state, {
        "domain": "hflash_handover_cont",
        "family": f"{spec.pack_kind}:n{spec.total_cv}x{spec.total_mv}",
        "prior_mode": str(spec.prior_mode),
        "prehistory_steps": k0,
        "k0_used": int(k0),
        "event_centered_window": False,
        "prehistory_mode": cont_pre_mode,
        "quiet": quiet,
        "wired": wired,
        "env_seed": env_seed,
        "continuous_spec": info["spec"],
    }


def _pad_quiet_batch_nseg(bq: ProcessBatch, target_nseg: int) -> ProcessBatch:
    """Pad a `quiet=True, nseg=1` batch to `target_nseg` with `seg_k[:, 1:] = BIG` (zero setpoint steps)."""
    if bq.nseg == target_nseg:
        return bq
    if bq.nseg > target_nseg:
        raise ValueError(f"Cannot pad quiet batch with nseg={bq.nseg} > target_nseg={target_nseg}")
    rep = int(target_nseg) - int(bq.nseg)
    P = torch.cat([bq.P, bq.P[:, -1:].expand(-1, rep, -1).clone()], dim=1)
    T = torch.cat([bq.T, bq.T[:, -1:].expand(-1, rep, -1).clone()], dim=1)
    big_pad = torch.full((bq.n, rep), BIG, dtype=bq.seg_k.dtype, device=bq.device)
    seg_k = torch.cat([bq.seg_k, big_pad], dim=1)
    hold_k = torch.cat([bq.hold_k, big_pad], dim=1)
    settled_k = torch.cat([bq.settled_k, big_pad], dim=1)
    kinds = torch.cat([bq.kinds, torch.full((bq.n, rep), -1, dtype=bq.kinds.dtype, device=bq.device)], dim=1)
    ramp = torch.cat([bq.ramp, torch.zeros((bq.n, rep), dtype=bq.ramp.dtype, device=bq.device)], dim=1)
    tgt_ramp = (
        torch.cat([bq.tgt_ramp, torch.zeros((bq.n, rep), dtype=bq.tgt_ramp.dtype, device=bq.device)], dim=1)
        if bq.tgt_ramp is not None
        else None
    )
    return ProcessBatch(
        n=bq.n,
        dims=(bq.ncv, bq.nmv, bq.nd, bq.nq),
        P=P,
        lay=bq.lay,
        T=T,
        tlay=bq.tlay,
        c=bq.c,
        start=bq.start,
        seg_k=seg_k,
        kinds=kinds,
        ramp=ramp,
        hold_k=hold_k,
        k_first=torch.full((bq.n,), BIG, dtype=bq.k_first.dtype, device=bq.device),
        settled_k=settled_k,
        tgt_ramp=tgt_ramp,
        s0=bq.s0,
        dmax=bq.dmax,
        seed=bq.seed,
        mech_groups=bq.mech_groups,
        faults=bq.faults,
        cap=bq.cap,
        row_perm=bq.row_perm,
        mv_perm=bq.mv_perm,
        blind=bq.blind,
        row_names=bq.row_names,
        mv_names=bq.mv_names,
        family_id=bq.family_id,
        meta=dict(bq.meta),
        wiring_spec=bq.wiring_spec,
    )


def _build_quiet_then_step_active_blind_units(
    n_units: int,
    *,
    dims: tuple[int, int, int, int],
    family: str,
    step_idx: int,
    base_seed: int,
    nseg: int,
    ep_horizon: int,
    k_lo: int,
    k_hi: int,
) -> tuple[ProcessBatch, int]:
    """Build `n_units` verified cold-start quiet-then-step active blind plants strictly in train seed band.

    Every selected unit satisfies:
      1. Zero initial displacement (`u0 == un`, `loss@k=0 < 1e-4`, calm equilibrium for `0 <= k < k_first`).
      2. Crisp reachable nonzero setpoint step (`ramp[:, 1] == 0`, `step_mag >= 1.5 * bandf`) at `k_first in [k_lo, k_hi]`.
      3. Non-degenerate physical headroom (`|un - 0.5| >= 0.02`, off the measure-zero `M_0` manifold) so
         equivariant headroom-directed active probing is strictly reward-positive over sitting idle.
    """
    n_need = max(1, int(n_units))
    sp_only_menu = PR.Menu(rate=(1.0, 0.0, 0.0, 0.0, 0.0), wander=0.0, exc=0.0)
    picked: list[ProcessBatch] = []
    picked_n = 0
    first_seed = assert_train_seed_in_band(
        _train_seed(step_idx, base_seed, "m6_rloov2_dc_act_0"),
        context="dual_control_act_env_seed",
    )

    for attempt in range(8):
        cand_seed = assert_train_seed_in_band(
            _train_seed(step_idx + 997 * attempt, base_seed, f"m6_rloov2_dc_act_{attempt}"),
            context="dual_control_act_env_seed",
        )
        n_cand = max(16, 4 * (n_need - picked_n))
        cand = PR.build(
            n_cand,
            seed=cand_seed,
            dims=dims,
            family=str(family),
            device="cpu",
            dtype=torch.float32,
            nseg=int(nseg),
            dmax=DMAX,
            permute_slots=True,
            quiet=False,
            faults=0.0,
            menu=sp_only_menu,
            episode_horizon=int(ep_horizon),
        )
        # Filter strictly for zero initial displacement (calm prefix) + real reachable setpoint step
        u_disp = (cand.start["u"] - cand.start["un"] * cand.c["mvm"]).abs().amax(dim=-1)
        st_c = hflash_reset(cand, calm=True, cold_start_prev_u="current", cold_start_held_sample="observed")
        _, os_c0 = hflash_step(cand, st_c, torch.zeros((cand.n, cand.nmv), dtype=cand.dtype), 0, calm=True)
        t0 = cand.task(torch.zeros(cand.n, dtype=torch.long))["tgt"]
        t1 = cand.task(torch.ones(cand.n, dtype=torch.long))["tgt"]
        step_mag = ((t1 - t0).abs() / cand.c["bandf"].clamp_min(1e-6) * cand.c["trk"]).amax(dim=-1)
        un_off = ((cand.start["un"] - 0.5).abs() * cand.c["mvm"]).amax(dim=-1)

        min_off = 0.02 if attempt < 6 else 0.0
        good = (u_disp < 1e-6) & (os_c0.loss < 1e-4) & (cand.kinds[:, 1] >= 0) & (step_mag >= 1.5) & (un_off >= min_off)
        idx = torch.nonzero(good, as_tuple=False).reshape(-1)
        if idx.numel() == 0:
            continue
        take = idx[: max(0, n_need - picked_n)]
        picked.append(cand.select_units(take))
        picked_n += int(take.numel())
        if picked_n >= n_need:
            break

    if picked_n < n_need:
        raise RuntimeError(
            f"Failed to sample {n_need} quiet-then-step active blind units for family={family!r}, dims={dims!r}"
        )

    ba = picked[0] if len(picked) == 1 else PR.concat_batches(picked)
    # Schedule crisp setpoint step at k_first in [k_lo, k_hi] after brief calm prefix
    py_rng = random.Random(int(_mix_hash(base_seed, step_idx, "m6_rloov2_dc_kf")) & 0x7FFFFFFF)
    kf_new = torch.tensor(
        [py_rng.randint(int(k_lo), int(k_hi)) for _ in range(ba.n)],
        dtype=torch.long,
        device=ba.device,
    )
    dk = kf_new - ba.seg_k[:, 1]
    ba.seg_k[:, 1] = kf_new
    if ba.nseg > 2:
        ba.seg_k[:, 2:] = (ba.seg_k[:, 2:] + dk[:, None]).clamp_min(kf_new[:, None] + 12)
    ba.hold_k[:, 1:] = (ba.hold_k[:, 1:] + dk[:, None]).clamp_min(0)
    ba.settled_k[:, 1:] = (ba.settled_k[:, 1:] + dk[:, None]).clamp_min(0)
    ba.ramp[:, 1] = 0.0
    if ba.tgt_ramp is not None:
        ba.tgt_ramp[:, 1] = 0
    ba.k_first = kf_new.clone()
    return ba, first_seed


def build_dual_control_blind_batch(
    step_idx: int,
    cfg: RLOOV2TrainConfig,
    *,
    device: Union[str, torch.device] = "cpu",
    mode: Literal["auto", "cold_blind", "handover_pi"] = "auto",
) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
    """Build Swarm N's Dual-Control Blind & Real Incumbent-PI Handover batch (`exec_noise = 0.0`).

    Two pure black-box regimes targeting `SISO blind_unknown_sign` & `U1 N=48` closed-loop deadlock:
      - `cold_blind` (~65%): `prior_mode="none"`, flat zero prehistory (`k0=0`, `cold_start_prev_u="current"`),
        ZERO `exec_noise` crutch, split 50/50 inside the batch into:
          * Active blind units: brief quiet start `[0, k_first)` followed by crisp nonzero setpoint step so
            emergent headroom-directed active probing is strictly reward-positive over sitting idle.
          * Pure quiet blind units: zero setpoint step, zero disturbances, in-band throughout so sitting
            silent is strictly reward-positive (preserving `0%` `quiet33` chatter!).
      - `handover_pi` (~35%): multi-loop continuous mixed-scale (`N in [2..handover_max_loops]`) partial-prior
        handover (`sign_only`/`U1`, `partial_both`, `pair_only`, `none`) reusing `aio/m6/handover_curriculum.py`
        with real incumbent PI / confounded-PI prehistory (`exec_noise = 0.0`).

    Strictly enforces `[10_000_000, 799_999_999]` training seed isolation on every generated seed.
    """
    if mode not in ("auto", "cold_blind", "handover_pi"):
        raise ValueError(f"Unsupported dual-control mode={mode!r}; expected 'auto', 'cold_blind', or 'handover_pi'")

    dev = torch.device(device)
    bs = int(cfg.seed) + 109_000
    eff_mode: Literal["cold_blind", "handover_pi"]
    if mode == "auto":
        eff_mode = (
            "cold_blind"
            if (_u64_float(_mix_hash(bs, step_idx, "m6_rloov2_dc_mode")) < 0.65)
            else "handover_pi"
        )
    else:
        eff_mode = mode

    ctrl_steps = int(cfg.t_bptt) + int(cfg.t_tail)

    if eff_mode == "cold_blind":
        shape_pool = _DUAL_CONTROL_COLD_SHAPES_SISO if cfg.include_siso else _DUAL_CONTROL_COLD_SHAPES_MIMO
        dims = _deck_pick(shape_pool, step_idx, bs, "m6_rloov2_dc_shape")
        fam = str(_deck_pick(_DUAL_CONTROL_COLD_FAMILIES, step_idx, bs, "m6_rloov2_dc_fam"))

        if dims[0] >= 24:
            bsz = min(int(cfg.batch_units), int(cfg.max_units_24))
        else:
            bsz = int(cfg.batch_units)
        bsz = max(1, bsz)

        if bsz >= 2:
            n_act = (bsz // 2) if ((bsz % 2 == 0) or ((int(step_idx) % 2) == 1)) else ((bsz + 1) // 2)
            n_quiet = bsz - n_act
        else:
            n_act = 1 if ((int(step_idx) % 2) == 0) else 0
            n_quiet = 1 - n_act

        nseg = 3
        ep_horizon = max(HORIZON, ctrl_steps + 64)
        k_lo = max(2, min(16, max(2, int(cfg.t_bptt) // 4)))
        k_hi = max(k_lo, min(48, max(k_lo, int(cfg.t_bptt) // 2)))

        parts: list[ProcessBatch] = []
        act_seed: Optional[int] = None
        quiet_seed: Optional[int] = None
        if n_act > 0:
            b_act, act_seed = _build_quiet_then_step_active_blind_units(
                n_act,
                dims=dims,
                family=fam,
                step_idx=step_idx,
                base_seed=bs,
                nseg=nseg,
                ep_horizon=ep_horizon,
                k_lo=k_lo,
                k_hi=k_hi,
            )
            parts.append(b_act)
        if n_quiet > 0:
            quiet_seed = assert_train_seed_in_band(
                _train_seed(step_idx, bs, "m6_rloov2_dc_quiet"),
                context="dual_control_quiet_env_seed",
            )
            b_quiet_raw = PR.build(
                n_quiet,
                seed=quiet_seed,
                dims=dims,
                family=fam,
                device="cpu",
                dtype=torch.float32,
                nseg=1,
                dmax=DMAX,
                permute_slots=True,
                quiet=True,
                faults=0.0,
                episode_horizon=ep_horizon,
            )
            parts.append(_pad_quiet_batch_nseg(b_quiet_raw, nseg))

        batch = parts[0] if len(parts) == 1 else PR.concat_batches(parts)
        if dev.type != "cpu":
            batch = batch.pin_memory().to(dev) if dev.type == "cuda" else batch.to(dev)
        # Flat/zero prehistory (`cold_start_prev_u="current"` => `mv_prev_pos == mv_pos`), realistic noise (`calm=False`)
        state = hflash_reset(
            batch,
            calm=False,
            cold_start_prev_u="current",
            cold_start_held_sample="observed",
        )
        unit_quiet_mask = torch.tensor([False] * n_act + [True] * n_quiet, dtype=torch.bool)
        primary_seed = act_seed if act_seed is not None else int(quiet_seed or RLOO_V2_TRAIN_SEED_MIN)
        return batch, state, {
            "domain": "hflash_dual_control",
            "family": f"cold_blind:{fam}:{dims[0]}x{dims[1]}",
            "prior_mode": "none",
            "prehistory_steps": 0,
            "k0_used": 0,
            "event_centered_window": False,
            "prehistory_mode": "none",
            "quiet": bool(n_act == 0),
            "unit_quiet_mask": unit_quiet_mask,
            "wired": False,
            "env_seed": int(primary_seed),
            "quiet_env_seed": quiet_seed,
            "exec_noise_std": 0.0,
            "dual_control_mode": "cold_blind",
            "n_active_units": int(n_act),
            "n_quiet_units": int(n_quiet),
            "k_first_range": (int(k_lo), int(k_hi)),
        }

    # eff_mode == "handover_pi": real incumbent-PI / confounded-PI multi-loop partial-prior handover
    env_seed = assert_train_seed_in_band(
        _train_seed(step_idx, bs, "m6_rloov2_dc_pi_env"),
        context="dual_control_handover_env_seed",
    )
    wo_seed = assert_train_seed_in_band(
        _train_seed(step_idx, bs, "m6_rloov2_dc_pi_wo"),
        context="dual_control_handover_wo_seed",
    )
    py_rng = random.Random(int(_mix_hash(bs, step_idx, "m6_rloov2_dc_pi_spec")) & 0x7FFFFFFF)
    spec = sample_continuous_mixed_scale_spec(
        py_rng,
        max_loops=int(cfg.handover_max_loops),
        prior_weights=_DUAL_CONTROL_HANDOVER_PRIOR_WEIGHTS,
    )

    if spec.total_cv >= 32:
        bsz = min(int(cfg.batch_units), int(cfg.max_units_48))
    elif spec.total_cv >= 18:
        bsz = min(int(cfg.batch_units), int(cfg.max_units_24))
    else:
        bsz = int(cfg.batch_units)
    bsz = max(1, bsz)

    pos_prefixes = tuple(k for k in cfg.prefix_choices if int(k) > 0)
    if pos_prefixes:
        k0 = int(pos_prefixes[int(_mix_hash(bs, step_idx, "m6_rloov2_dc_pi_k0") % len(pos_prefixes))])
    else:
        k0 = min(32, max(4, int(cfg.t_bptt) // 2))

    pre_mode: Literal["pi", "confounded_pi"] = (
        "pi" if (_u64_float(_mix_hash(bs, step_idx, "m6_rloov2_dc_pi_kind")) < 0.50) else "confounded_pi"
    )
    pi_qp = (
        float(cfg.mainline_quiet_prob)
        if (str(cfg.sampling_profile) in ("mainline", "mainline_v2") and cfg.mainline_quiet_prob is not None)
        else 0.15
    )
    quiet = _u64_float(_mix_hash(bs, step_idx, "m6_rloov2_dc_pi_quiet")) < pi_qp
    wired = bool(cfg.use_work_order) and (_u64_float(_mix_hash(bs, step_idx, "m6_rloov2_dc_pi_wired")) < 0.40)

    batch, state, info = build_continuous_mixed_scale_batch(
        spec,
        batch_size=bsz,
        steps=ctrl_steps,
        prehistory_steps=k0,
        quiet=quiet,
        seed=env_seed,
        device="cpu" if wired else dev,
    )
    if wired:
        m5_stub = M5Ticket(
            step_idx=int(step_idx),
            domain="hflash_linear",
            domain_draw_idx=int(step_idx),
            family=f"dc_pi_{spec.pack_kind}",
            shape=f"{batch.ncv}x{batch.nmv}",
            dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
            comp_z=None,
            comp_topology=None,
            prior_mode="full",
            prehistory_steps=k0,
            prehistory_mode=pre_mode,
            quiet=quiet,
            use_work_order=True,
            batch_size=bsz,
            env_seed=env_seed,
            wo_seed=wo_seed,
            action_seed=env_seed,
        )
        recipe = _build_work_order_recipe(m5_stub, steps=ctrl_steps)
        lin_reg = _sample_linear_builtin_regulators(batch, seed=wo_seed)
        wo = compile_work_order(batch, recipe, seed=wo_seed, builtin_regulators=lin_reg, calm_reset=quiet)
        batch, state = wo.batch, wo.initial_state
        if dev.type != "cpu":
            batch = batch.pin_memory().to(dev) if dev.type == "cuda" else batch.to(dev)
            state = state.to(dev)

    return batch, state, {
        "domain": "hflash_dual_control",
        "family": f"handover_{pre_mode}:{spec.pack_kind}:n{spec.total_cv}x{spec.total_mv}",
        "prior_mode": str(spec.prior_mode),
        "prehistory_steps": int(k0),
        "k0_used": int(k0),
        "event_centered_window": False,
        "prehistory_mode": pre_mode,
        "quiet": bool(quiet),
        "unit_quiet_mask": None,
        "wired": bool(wired),
        "env_seed": int(env_seed),
        "exec_noise_std": 0.0,
        "dual_control_mode": f"handover_{pre_mode}",
        "continuous_spec": info["spec"],
    }


_EVENT_CENTERED_MAX_PREFIX: int = 384


def _should_use_event_centered_window(
    step_idx: int,
    tkt: SearchTicket,
    cfg: RLOOV2TrainConfig,
) -> bool:
    """Deterministically decide whether a non-quiet `hflash_linear` draw uses event-centered prefix selection."""
    p = float(cfg.event_centered_window_prob)
    if p <= 0.0 or str(tkt.domain) != "hflash_linear" or bool(tkt.quiet):
        return False
    if p >= 1.0:
        return True
    return _u64_float(_mix_hash(int(cfg.seed) + 131_000, int(step_idx), "m6_rloov2_ev_win")) < p


def _resolve_ticket_build_steps(
    step_idx: int,
    tkt: SearchTicket,
    cfg: RLOOV2TrainConfig,
) -> tuple[int, bool]:
    """Compute `(total_sim_steps, want_event_centered_window)` consistently for batch builder & prefetcher."""
    k0 = int(tkt.prehistory_steps)
    ctrl_steps = int(cfg.t_bptt) + int(cfg.t_tail)
    use_ev_win = _should_use_event_centered_window(step_idx, tkt, cfg)
    if not use_ev_win:
        return k0 + ctrl_steps, False
    return max(k0, _EVENT_CENTERED_MAX_PREFIX) + ctrl_steps, True


def select_event_centered_prefix(
    batch: ProcessBatch,
    *,
    t_bptt: int,
    t_tail: int,
    total_sim_steps: int,
    fallback_k0: int,
    seed: int,
    max_prefix_cap: int = _EVENT_CENTERED_MAX_PREFIX,
    margin_min: int = 16,
    margin_max: int = 48,
) -> tuple[int, bool, Optional[int]]:
    """Training-side event-centered prefix selector (`#591 #8267710161`, ZERO student leakage).

    Inspects the batch's actual regime transition ticks (`seg_k[:, 1:]`, falling back to `k_first`,
    excluding `BIG` sentinels) purely on the training side and selects a shared valid prefix length
    `k0_ev in [0, max_prefix]` straddling a real transition tick `k_ev` (`k0_ev ~ k_ev - m`,
    `m in [margin_min, margin_max]`) so the active PPO window `[k0_ev, k0_ev + t_bptt)` covers
    calm pre-shock -> transition -> action -> pullback, followed by the full `t_tail` tail.
    Aligns `k0_ev` to 32-tick multiples when `t_bptt >= 96` and `margin_max - margin_min >= 32`
    to preserve static `torch.compile` prefix shapes on Blackwell G4 while keeping `k_ev - k0_ev`
    strictly inside `[margin_min, margin_max]` for all interior events.
    """
    tb = int(t_bptt)
    tt = int(t_tail)
    ctrl_steps = tb + tt
    eff_horizon = int(total_sim_steps)
    batch_steps = getattr(batch, "steps", None)
    if isinstance(batch_steps, (int, float)) and int(batch_steps) > 0:
        eff_horizon = min(eff_horizon, int(batch_steps))
    meta = getattr(batch, "meta", None)
    if isinstance(meta, Mapping):
        ev_sched = meta.get("event_schedule")
        if isinstance(ev_sched, Mapping) and ev_sched.get("episode_horizon") is not None:
            ep_h = int(ev_sched["episode_horizon"])
            if ep_h > 0:
                eff_horizon = min(eff_horizon, ep_h)

    if tb < 1 or eff_horizon < ctrl_steps:
        return int(fallback_k0), False, None

    max_prefix = min(max(0, int(max_prefix_cap)), max(0, eff_horizon - ctrl_steps))
    m_hi = min(max(1, int(margin_max)), max(1, tb // 3))
    m_lo = min(max(0, int(margin_min)), m_hi)
    min_post = min(48, max(1, tb // 4))
    align_step = 32 if (tb >= 96 and (m_hi - m_lo) >= 32) else 1

    centered_cands: list[int] = []
    straddle_cands: list[int] = []
    seg_k = getattr(batch, "seg_k", None)
    if seg_k is not None and seg_k.ndim == 2 and int(seg_k.shape[0]) > 0 and int(seg_k.shape[1]) >= 2:
        seg_cpu = seg_k.detach().cpu()
        n_u, n_seg = int(seg_cpu.shape[0]), int(seg_cpu.shape[1])
        for j in range(1, n_seg):
            vals = sorted(
                int(seg_cpu[u, j].item())
                for u in range(n_u)
                if 0 < int(seg_cpu[u, j].item()) < _EVENT_TIMING_BIG_SENTINEL
            )
            if len(vals) * 2 < n_u:
                continue
            med = vals[(len(vals) - 1) // 2]
            if med <= max_prefix + m_hi:
                centered_cands.append(med)
            elif med <= max_prefix + tb - min_post:
                straddle_cands.append(med)
        if not centered_cands and not straddle_cands:
            pooled = sorted(
                int(seg_cpu[u, j].item())
                for u in range(n_u)
                for j in range(1, n_seg)
                if 0 < int(seg_cpu[u, j].item()) < _EVENT_TIMING_BIG_SENTINEL
            )
            if pooled:
                med = pooled[(len(pooled) - 1) // 2]
                if med <= max_prefix + m_hi:
                    centered_cands.append(med)
                elif med <= max_prefix + tb - min_post:
                    straddle_cands.append(med)
    else:
        kf = getattr(batch, "k_first", None)
        if kf is not None and kf.numel() > 0:
            kf_cpu = kf.detach().cpu().reshape(-1)
            vals = sorted(
                int(x.item()) for x in kf_cpu if 0 < int(x.item()) < _EVENT_TIMING_BIG_SENTINEL
            )
            if vals:
                med = vals[(len(vals) - 1) // 2]
                if med <= max_prefix + m_hi:
                    centered_cands.append(med)
                elif med <= max_prefix + tb - min_post:
                    straddle_cands.append(med)

    cands = centered_cands if centered_cands else straddle_cands
    if not cands:
        return int(fallback_k0), False, None

    k_ev = cands[int(_mix_hash(int(seed), len(cands), "m6_rloov2_ev_cand") % len(cands))]
    lo = max(0, k_ev - m_hi)
    hi = min(max_prefix, max(0, k_ev - m_lo))
    if lo > hi:
        k0_ev = hi
    elif align_step > 1:
        first_m = ((lo + align_step - 1) // align_step) * align_step
        last_m = (hi // align_step) * align_step
        if first_m <= last_m:
            mults = list(range(first_m, last_m + 1, align_step))
            k0_ev = mults[int(_mix_hash(int(seed), k_ev, "m6_rloov2_ev_k0") % len(mults))]
        else:
            k0_ev = lo + int(_mix_hash(int(seed), k_ev, "m6_rloov2_ev_k0") % (hi - lo + 1))
    else:
        k0_ev = lo + int(_mix_hash(int(seed), k_ev, "m6_rloov2_ev_k0") % (hi - lo + 1))

    if not (0 <= k0_ev <= max_prefix and k0_ev + ctrl_steps <= eff_horizon and k0_ev <= k_ev < k0_ev + tb):
        return int(fallback_k0), False, None
    return int(k0_ev), True, int(k_ev)


def _is_dual_control_step(step_idx: int, cfg: RLOOV2TrainConfig, *, custom_env_pipeline: bool = False) -> bool:
    if custom_env_pipeline or float(cfg.dual_control_blind_prob) <= 0.0:
        return False
    if str(cfg.sampling_profile) in ("mainline", "mainline_v2", DAY1_WIRED_RICH_PROFILE) and (int(step_idx) % 4) != 3:
        return False
    return (
        _u64_float(_mix_hash(int(cfg.seed) + 109_000, int(step_idx), "m6_rloov2_use_dual_ctrl"))
        < float(cfg.dual_control_blind_prob)
    )


def _is_continuous_handover_step(step_idx: int, cfg: RLOOV2TrainConfig, *, custom_env_pipeline: bool = False) -> bool:
    if custom_env_pipeline or (not bool(cfg.use_handover_curriculum)):
        return False
    if str(cfg.sampling_profile) in ("mainline", "mainline_v2", DAY1_WIRED_RICH_PROFILE) and (int(step_idx) % 4) != 3:
        return False
    return (
        _u64_float(_mix_hash(int(cfg.seed) + 93_000, int(step_idx), "m6_rloov2_use_cont"))
        < float(cfg.handover_continuous_prob)
    )


def _should_use_grad_ckpt(
    n_cv: int,
    n_mv: int,
    cfg: RLOOV2TrainConfig,
    *,
    compact_ms: bool = False,
) -> bool:
    if cfg.grad_ckpt is not None:
        return bool(cfg.grad_ckpt)
    ms_eff = int(n_mv) if compact_ms else (2 * int(n_mv))
    if cfg.grad_ckpt_max_edges is not None:
        return (int(n_cv) * ms_eff) > int(cfg.grad_ckpt_max_edges)
    return (int(n_cv) + ms_eff) >= int(cfg.grad_ckpt_min_nodes)


def _resolve_microbatch_size(
    bg: int,
    c_eff: int,
    m_eff: int,
    *,
    compact_ms: bool,
    cfg: RLOOV2TrainConfig,
    t_len: int = 0,
    gpu_mem_gib: Optional[float] = None,
) -> int:
    """Resolve activation-memory-safe microbatch size capped by graph edge count `C * Ms` and device VRAM."""
    g = int(cfg.group_size)
    mb = min(int(bg), max(1, int(cfg.microbatch_units) * g))
    ms_eff = int(m_eff) if compact_ms else (2 * int(m_eff))
    edges = int(c_eff) * ms_eff
    if edges >= 2000:
        mb = 1
    elif edges >= 1200:
        mb = min(mb, 2)
    elif edges >= 500 or int(c_eff) >= 40:
        mb = min(mb, max(1, min(4, g)))
    elif edges >= 200 or int(c_eff) >= 20:
        mb = min(mb, max(1, min(8, g)))
    # Respect <= 60 GiB GPUs (e.g., 46.7 GiB Blackwell MIG / 24-48 GB cards) without penalizing 96 GB G4
    if gpu_mem_gib is not None and float(gpu_mem_gib) <= 60.0:
        if edges >= 800 or int(c_eff) >= 40:
            mb = 1
        elif edges >= 200 or int(c_eff) >= 20:
            mb = min(mb, 2)
        if int(t_len) > 0:
            nodes = max(1, int(c_eff) + ms_eff)
            # Target <= 24,000 node-ticks per microbatch (~22-26 GiB peak for 250M flagship with grad_ckpt)
            tok_budget = 24_000 if float(gpu_mem_gib) >= 40.0 else 12_000
            mb_tok = max(1, int(tok_budget // (nodes * int(t_len))))
            mb = min(mb, mb_tok)
    mb = max(1, int(mb))
    # Prevent `mb=5 -> 8` / `mb=7 -> 8` batch-bucket pad explosions under static bucketing / compile
    if mb > 2 and (bool(cfg.shape_bucketing) or bool(cfg.compile_model)):
        mb = 1 << (mb.bit_length() - 1)
    return max(1, int(mb))


def _make_zero_sync_obs_masker(
    disc_mask: Optional[PriorDisclosureMask],
    prior_b: Optional[torch.Tensor],
    eff_prior_mode: str,
    obs_ref: Mapping[str, Any],
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    """Build an episode-hoisted prior masker with ZERO per-tick `.item()` syncs across all prior modes."""
    if disc_mask is None:
        assert prior_b is not None
        if eff_prior_mode == "full":
            return lambda obs_in: obs_in
        return lambda obs_in: _mask_obs_by_prior(obs_in, prior_b, eff_prior_mode)

    mode = disc_mask.mode
    if mode == "full":
        return lambda obs_in: obs_in

    p_ref = obs_ref["pairing"]
    gs_ref = obs_ref["gain_sign"]
    p_dev = p_ref.device if isinstance(p_ref, torch.Tensor) else torch.device("cpu")
    p_dt = p_ref.dtype if isinstance(p_ref, torch.Tensor) else torch.float32
    gs_dev = gs_ref.device if isinstance(gs_ref, torch.Tensor) else p_dev
    gs_dt = gs_ref.dtype if isinstance(gs_ref, torch.Tensor) else p_dt

    if mode == "none":
        def _mask_none(obs_in: Mapping[str, Any]) -> Mapping[str, Any]:
            out = dict(obs_in)
            pr = obs_in["pairing"]
            gs = obs_in["gain_sign"]
            out["pairing"] = torch.zeros_like(pr) if isinstance(pr, torch.Tensor) else torch.zeros_like(torch.as_tensor(pr, device=p_dev, dtype=p_dt))
            out["gain_sign"] = torch.zeros_like(gs) if isinstance(gs, torch.Tensor) else torch.zeros_like(torch.as_tensor(gs, device=gs_dev, dtype=gs_dt))
            out.pop("pair_sign", None)
            return out
        return _mask_none

    sm_b = disc_mask.sign_mask.to(device=gs_dev, dtype=torch.bool)
    pm_b = disc_mask.pair_mask.to(device=p_dev, dtype=torch.bool)

    def _mask_clean_zero(val: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
        zero = torch.zeros_like(val)
        out_t = torch.where(keep_mask, val, zero)
        return torch.where(out_t == 0, zero, out_t)

    if mode == "sign_only":
        def _mask_sign_only(obs_in: Mapping[str, Any]) -> Mapping[str, Any]:
            out = dict(obs_in)
            pr = obs_in["pairing"]
            gs = obs_in["gain_sign"]
            gs_t = gs if isinstance(gs, torch.Tensor) else torch.as_tensor(gs, device=gs_dev, dtype=gs_dt)
            out["pairing"] = torch.zeros_like(pr) if isinstance(pr, torch.Tensor) else torch.zeros_like(torch.as_tensor(pr, device=p_dev, dtype=p_dt))
            out["gain_sign"] = _mask_clean_zero(gs_t, sm_b)
            out.pop("pair_sign", None)
            return out
        return _mask_sign_only

    if mode == "pair_only":
        def _mask_pair_only(obs_in: Mapping[str, Any]) -> Mapping[str, Any]:
            out = dict(obs_in)
            pr = obs_in["pairing"]
            gs = obs_in["gain_sign"]
            p_t = pr if isinstance(pr, torch.Tensor) else torch.as_tensor(pr, device=p_dev, dtype=p_dt)
            out["pairing"] = _mask_clean_zero(p_t, pm_b)
            out["gain_sign"] = torch.zeros_like(gs) if isinstance(gs, torch.Tensor) else torch.zeros_like(torch.as_tensor(gs, device=gs_dev, dtype=gs_dt))
            out.pop("pair_sign", None)
            return out
        return _mask_pair_only

    # mode == "partial_both": hoist `joint_m.any()` ONCE at episode start (eliminates per-tick sync!)
    joint_b = pm_b & sm_b.to(device=p_dev).unsqueeze(-2)
    has_joint_ps = bool(joint_b.any().item())
    ps_ref = obs_ref.get("pair_sign")
    ps_dev = ps_ref.device if isinstance(ps_ref, torch.Tensor) else p_dev
    ps_dt = ps_ref.dtype if isinstance(ps_ref, torch.Tensor) else p_dt
    joint_b_ps = joint_b.to(device=ps_dev, dtype=torch.bool) if has_joint_ps else None

    def _mask_partial_both(obs_in: Mapping[str, Any]) -> Mapping[str, Any]:
        out = dict(obs_in)
        pr = obs_in["pairing"]
        gs = obs_in["gain_sign"]
        p_t = pr if isinstance(pr, torch.Tensor) else torch.as_tensor(pr, device=p_dev, dtype=p_dt)
        gs_t = gs if isinstance(gs, torch.Tensor) else torch.as_tensor(gs, device=gs_dev, dtype=gs_dt)
        out["pairing"] = _mask_clean_zero(p_t, pm_b)
        out["gain_sign"] = _mask_clean_zero(gs_t, sm_b)
        if out.get("pair_sign") is not None:
            if has_joint_ps and joint_b_ps is not None:
                ps = out["pair_sign"]
                ps_t = ps if isinstance(ps, torch.Tensor) else torch.as_tensor(ps, device=ps_dev, dtype=ps_dt)
                out["pair_sign"] = _mask_clean_zero(ps_t, joint_b_ps)
            else:
                out.pop("pair_sign", None)
        return out

    return _mask_partial_both


class _PreemptedStop(Exception):
    """Internal control-flow signal raised at clean pre-mutation rollout boundaries on SIGTERM."""


def _trim_jsonl_after_step(path: Path, max_step: int) -> int:
    """Atomically prune trailing JSONL rows with `step > max_step` (or truncated lines) on `--resume`."""
    if not path.is_file():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    trimmed = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            trimmed += 1
            continue
        rec_step = rec.get("step", rec.get("iter"))
        if isinstance(rec_step, (int, float)) and int(rec_step) > int(max_step):
            trimmed += 1
            continue
        kept.append(s)
    if trimmed > 0:
        write_text_atomic(path, ("\n".join(kept) + ("\n" if kept else "")))
    return trimmed


# ==============================================================================
# Pure Black-Box `CRN-RLOO v2` Trainer
# ==============================================================================
class RLOOV2Trainer:
    """Zero-critic, 100% teacher-free Phase 2 `CRN-RLOO v2` trainer on top of `aio/m6/rloo_v2.py`."""

    def __init__(
        self,
        cfg: RLOOV2TrainConfig,
        *,
        model: Optional[M6Policy] = None,
        ticket_sampler: Optional[Callable[[int, RLOOV2TrainConfig], SearchTicket]] = None,
        batch_builder: Optional[Callable[..., tuple[ProcessBatch, SimState, dict[str, Any]]]] = None,
    ) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self._gpu_mem_gib: Optional[float] = (
            float(torch.cuda.get_device_properties(self.device).total_memory) / float(1024**3)
            if (self.device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        self.use_bf16 = bool(cfg.bf16 and self.device.type == "cuda")
        self.ac_type = self.device.type if self.device.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        self.ticket_sampler = sample_rloo_v2_ticket if ticket_sampler is None else ticket_sampler
        self.batch_builder = build_batch_for_search_ticket if batch_builder is None else batch_builder
        self._custom_env_pipeline = (ticket_sampler is not None) or (batch_builder is not None)

        self.out_dir = Path(cfg.out_dir).expanduser()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.out_dir / "config.json"
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.eval_history_path = self.out_dir / "eval_history.jsonl"
        self.last_ckpt_path = self.out_dir / "last.pt"
        self.actor_ckpt_path = self.out_dir / "actor.pt"
        self.best_actor_ckpt_path = self.out_dir / "best_actor.pt"
        self.best_full720_ckpt_path = self.out_dir / "best_full720.pt"
        self.best_full720_eval_path = self.out_dir / "best_full720_eval.json"

        torch.manual_seed(int(cfg.seed))
        self._py_rng = random.Random(int(cfg.seed) ^ 0x524C3032)

        if model is not None:
            if not isinstance(model, M6Policy):
                raise TypeError(f"RLOOV2Trainer requires M6Policy or M7DeepPolicy, got {type(model).__name__}")
            self.model: M6Policy = model.to(self.device)
            self.init_meta: dict[str, Any] = {"source": "in_memory"}
        elif cfg.init_from:
            self.model, self.init_meta = load_m6_policy_from_checkpoint(cfg.init_from, device=self.device)
            if (
                bool(getattr(self.model.cfg, "selective_graph", False))
                and str(getattr(self.model.cfg, "edge_gate_mode", "")) == "softmax_sink"
            ):
                src_prior_mode = str(getattr(self.model.cfg, "edge_prior_mode", "additive"))
                set_policy_edge_prior_mode(self.model, str(cfg.edge_prior_mode))
                n_migrated = migrate_legacy_softor_sel_priors(self.model, src_prior_mode=src_prior_mode)
                if n_migrated > 0:
                    self.init_meta["migrated_legacy_sel_priors"] = int(n_migrated)
                    print(
                        f"[rloo_v2] migrated {n_migrated} legacy sel_prior params -> {_SOFTMAX_SINK_INIT_PRIOR:.2f}",
                        flush=True,
                    )
        else:
            resume_peek = self._resolve_resume_path()
            if resume_peek is not None:
                self.model, self.init_meta = load_m6_policy_from_checkpoint(resume_peek, device=self.device)
            elif cfg.arch == "m7_deep":
                self.model = M7DeepPolicy(
                    M7DeepConfig(
                        size=str(cfg.model_size),
                        single_slot_mv=bool(cfg.single_slot_mv),
                        edge_prior_mode=str(cfg.edge_prior_mode),
                    )
                ).to(self.device)
                self.init_meta = {"source": f"fresh:m7_deep:{cfg.model_size}"}
            else:
                self.model = M6Policy(
                    M6Config(size=str(cfg.model_size), single_slot_mv=bool(cfg.single_slot_mv))
                ).to(self.device)
                self.init_meta = {"source": f"fresh:{cfg.model_size}"}

        self.is_m7_deep: bool = isinstance(self.model, M7DeepPolicy)
        if cfg.arch == "m7_deep" and not self.is_m7_deep:
            raise ValueError(
                f"cfg.arch='m7_deep' requested, but resolved policy is {type(self.model).__name__} "
                f"(init_from={cfg.init_from!r})"
            )
        if cfg.arch == "m6" and self.is_m7_deep:
            raise ValueError(
                f"cfg.arch='m6' requested, but resolved policy is M7DeepPolicy "
                f"(init_from={cfg.init_from!r})"
            )
        if bool(cfg.single_slot_mv) and not bool(getattr(self.model.cfg, "single_slot_mv", False)):
            self.model.cfg = dc_replace(self.model.cfg, single_slot_mv=True)
        self.policy_arch: Literal["m6", "m7_deep"] = "m7_deep" if self.is_m7_deep else "m6"
        self.m6_cfg: Union[M6Config, M7DeepConfig] = self.model.cfg
        self._is_single_slot: bool = bool(getattr(self.m6_cfg, "single_slot_mv", False))
        self.model_display_name, self.n_params = _display_name_for_policy(self.model)

        # Frozen Step-0 reference anchor & clean EMA deploy copy (ZERO critic, ZERO teacher, ZERO aux heads!)
        self.ema_policy: M6Policy = copy.deepcopy(self.model).to(self.device).eval()
        self.anchor_model: M6Policy = copy.deepcopy(self.model).to(self.device).eval()
        for frozen_mod in (self.ema_policy, self.anchor_model):
            for p in frozen_mod.parameters():
                p.requires_grad_(False)
        if self.use_bf16:
            _convert_model_to_bf16_keep_gru_fp32(self.anchor_model)

        # Opt-in moving-EMA reference for active (`~unit_quiet_mask`) plants; permanent Step-0
        # `self.anchor_model` ALWAYS anchors quiet (`unit_quiet_mask == True`) plants!
        self.active_anchor_model: Optional[M6Policy] = None
        self._anchor_ema_steps_since_refresh: int = 0
        self._anchor_ema_refresh_count: int = 0
        if cfg.anchor_active_mode == "ema":
            self.active_anchor_model = copy.deepcopy(self.model).to(self.device).eval()
            for p in self.active_anchor_model.parameters():
                p.requires_grad_(False)
            if self.use_bf16:
                _convert_model_to_bf16_keep_gru_fp32(self.active_anchor_model)

        # Detect zero-sync compact_ms support gracefully (works before & after PR #756)
        self._supports_compact_ms_step: bool = _fn_supports_kwarg(self.model.step, "compact_ms")
        self._supports_compact_ms_seq: bool = _fn_supports_kwarg(self.model.forward_seq, "compact_ms")

        # Opt-in Blackwell G4 roof-line fast paths (default False => 100% OFF parity).
        # Gapless M6Policy uses CUDAGraphM6Stepper; M7DeepPolicy uses CUDAGraphM7DeepStepper;
        # non-gapless M6Policy variants cleanly fall back to eager stepper/bucketing.
        self._m6_gapless_fastpath_ok: bool = (
            (not self.is_m7_deep)
            and (getattr(self.m6_cfg, "edge_pipe_mode", "gapless") == "gapless")
            and (getattr(self.model, "edge_pipe_bridge", None) is None)
        )
        self._fastpath_stepper_ok: bool = self._m6_gapless_fastpath_ok or self.is_m7_deep
        self._use_shape_bucketing: bool = (
            ((bool(cfg.shape_bucketing) or bool(cfg.compile_model)) and self._m6_gapless_fastpath_ok)
            or (bool(cfg.shape_bucketing) and self.is_m7_deep)
        )
        self._use_fast_rollout: bool = bool(cfg.cuda_graph_rollout) or bool(cfg.compile_model)
        self._use_cuda_graph_stepper: bool = self._use_fast_rollout and self._fastpath_stepper_ok
        self._use_compile: bool = (
            bool(cfg.compile_model)
            and (self._m6_gapless_fastpath_ok or self.is_m7_deep)
            and (self.device.type != "mps")
        )
        self._bucket_pool: Optional[BucketScratchPool] = (
            BucketScratchPool() if self._use_shape_bucketing else None
        )
        self._packer_cache: OrderedDict[tuple[int, int, int], FusedObsFeaturePacker] = OrderedDict()
        self._packer_cache_max: int = 16
        self._compile_backend_resolved: Optional[str] = None
        self._rollout_bf16_model: Optional[M6Policy] = None
        self._rollout_stepper: Optional[Union[CUDAGraphM6Stepper, CUDAGraphM7DeepStepper]] = None
        self._pre_rollout_stepper: Optional[CUDAGraphM7DeepStepper] = None

        if self._use_compile:
            cb_raw = str(cfg.compile_backend).strip()
            if cb_raw == "auto":
                if self.device.type == "cuda":
                    eff_seq_backend: Optional[str] = "inductor" if _has_inductor_triton() else None
                else:
                    eff_seq_backend = "aot_eager"
            elif cb_raw == "inductor" and self.device.type == "cuda" and (not _has_inductor_triton()):
                eff_seq_backend = None
            else:
                eff_seq_backend = cb_raw

            if eff_seq_backend is None:
                self._use_compile = False
                self._compile_backend_resolved = None
            else:
                self._compile_backend_resolved = eff_seq_backend
                eff_compile_dynamic = not self._use_shape_bucketing
                compile_model_step = bool(self.is_m7_deep or (not self._use_cuda_graph_stepper))
                try:
                    self.model.compile_modules(
                        seq=True,
                        step=compile_model_step,
                        mode="default",
                        dynamic=eff_compile_dynamic,
                        backend=eff_seq_backend,
                        allow_b1=True,
                    )
                    self.anchor_model.compile_modules(
                        seq=True,
                        step=False,
                        mode="default",
                        dynamic=eff_compile_dynamic,
                        backend=eff_seq_backend,
                        allow_b1=True,
                    )
                    if self.active_anchor_model is not None:
                        self.active_anchor_model.compile_modules(
                            seq=True,
                            step=False,
                            mode="default",
                            dynamic=eff_compile_dynamic,
                            backend=eff_seq_backend,
                            allow_b1=True,
                        )
                except Exception:
                    self.model.uncompile_modules()
                    self.anchor_model.uncompile_modules()
                    if self.active_anchor_model is not None:
                        self.active_anchor_model.uncompile_modules()
                    self._use_compile = False
                    self._compile_backend_resolved = None

        if self._use_cuda_graph_stepper:
            if self.device.type == "cuda":
                stepper_backend: StepperBackend = "auto"
            elif self._use_compile:
                stepper_backend = "aot_eager"
            else:
                stepper_backend = "eager"
            if self.use_bf16:
                self._rollout_bf16_model = _convert_model_to_bf16_keep_gru_fp32(
                    copy.deepcopy(self.model).to(self.device).eval()
                )
                stepper_pol = self._rollout_bf16_model
            else:
                stepper_pol = self.model
            # Cap CUDA-graph stepper cache at 4 buckets (2 on <=24 GiB cards) to avoid permanent KV bloat
            stepper_cache_sz = 2 if (self._gpu_mem_gib is not None and self._gpu_mem_gib <= 24.0) else 4
            ac_dt = torch.bfloat16 if self.use_bf16 else None
            if self.is_m7_deep:
                assert isinstance(stepper_pol, M7DeepPolicy)
                self._rollout_stepper = CUDAGraphM7DeepStepper(
                    stepper_pol,
                    max_cache_size=stepper_cache_sz,
                    backend=stepper_backend,
                    autocast_dtype=ac_dt,
                )
                shared_pool = self._rollout_stepper.cache._resolve_graph_pool(self.device)
                self._pre_rollout_stepper = CUDAGraphM7DeepStepper(
                    stepper_pol,
                    max_cache_size=2,
                    backend=stepper_backend,
                    autocast_dtype=ac_dt,
                    graph_pool=shared_pool,
                )
            else:
                self._rollout_stepper = CUDAGraphM6Stepper(
                    stepper_pol,
                    max_cache_size=stepper_cache_sz,
                    backend=stepper_backend,
                    autocast_dtype=ac_dt,
                )

        # Calibrated logit offset so resolve_rloo_v2_std starts at cfg.sigma_init without mutating weights
        span = float(cfg.sigma_max) - float(cfg.sigma_min)
        if span > 1e-8:
            p0 = min(1.0 - 1e-4, max(1e-4, (float(cfg.sigma_init) - float(cfg.sigma_min)) / span))
            self._sigma_bias_offset: float = math.log(p0 / (1.0 - p0))
        else:
            self._sigma_bias_offset = 0.0

        # Optimizer (reuses verified M.6 optimizers from aio/m6/trainer.py)
        if cfg.optimizer == "muon_adamw":
            self.optimizer: torch.optim.Optimizer = build_m6_optimizer(
                self.model, None, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
            )
        else:
            self.optimizer = build_phase2_optimizer(
                self.model, None, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
            )

        self.completed_step: int = 0
        self.cum_sim_ticks: int = 0
        self.best_screen_score: float = -1e18
        self.best_screen_step: int = -1
        self.best_full720_score: float = -1e18
        self.best_full720_step: int = -1
        self._full_eval_done: set[int] = set()
        self._elapsed_offset_s: float = 0.0
        self._t_start: float = time.perf_counter()
        self._stop_requested: bool = False
        self._stop_signal: Optional[int] = None

    def request_stop(self, signum: Optional[int] = None) -> None:
        """Request graceful preemption stop at the next safe checkpoint boundary (signal-handler safe)."""
        self._stop_requested = True
        if signum is not None:
            self._stop_signal = int(signum)

    def _check_preempt(self) -> None:
        if self._stop_requested:
            raise _PreemptedStop()

    def _resolve_std(self, log_std: torch.Tensor) -> torch.Tensor:
        """Map policy `log_std_phys` smoothly into `[sigma_min, sigma_max]` centered at `sigma_init`."""
        ls_in = log_std if self._sigma_bias_offset == 0.0 else (log_std.float() + self._sigma_bias_offset)
        return resolve_rloo_v2_std(ls_in, std_min=float(self.cfg.sigma_min), std_max=float(self.cfg.sigma_max))

    def _resolve_effective_std(
        self,
        log_std: torch.Tensor,
        *,
        dual_mv: torch.Tensor,
        mv_mask: torch.Tensor,
        quiet_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve `(sigma_eff, sigma_base, dual_boost_mask)` applying opt-in `dual_mv_sigma_floor`."""
        sig_base = self._resolve_std(log_std)
        sig_eff, dual_boost = apply_dual_mv_sigma_floor(
            sig_base,
            dual_mv=dual_mv,
            mv_mask=mv_mask,
            quiet_mask=quiet_mask,
            dual_mv_sigma_floor=float(self.cfg.dual_mv_sigma_floor),
        )
        return sig_eff, sig_base, dual_boost

    def _sync_rollout_bf16_model(self) -> None:
        """Sync FP32 master policy weights into the BF16 rollout shadow in-place (0 CUDA graph recaptures)."""
        if self._rollout_bf16_model is not None:
            _copy_policy_weights_inplace(self._rollout_bf16_model, self.model)

    def _refresh_active_anchor_from_ema(self) -> None:
        """Refresh the moving active-plant EMA reference snapshot in-place from `self.ema_policy`."""
        if self.active_anchor_model is not None:
            _copy_policy_weights_inplace(self.active_anchor_model, self.ema_policy)

    def _step_policy(
        self,
        model: M6Policy,
        *seq_args: torch.Tensor,
        state: Optional[Union[M6State, M7DeepState]],
        inplace_state: bool = True,
        compact_ms: bool = False,
    ) -> dict[str, Any]:
        args_c = _cast_seq_inputs_for_model(model, seq_args)
        if self._supports_compact_ms_step:
            return model.step(*args_c, state, inplace_state=inplace_state, compact_ms=bool(compact_ms))
        return model.step(*args_c, state, inplace_state=inplace_state)

    def _forward_seq_policy(
        self,
        model: M6Policy,
        *seq_args: torch.Tensor,
        state: Optional[Union[M6State, M7DeepState]],
        grad_ckpt: bool = False,
        compact_ms: bool = False,
    ) -> dict[str, Any]:
        args_c = _cast_seq_inputs_for_model(model, seq_args)
        if self._supports_compact_ms_seq:
            return model.forward_seq(*args_c, state=state, grad_ckpt=grad_ckpt, compact_ms=bool(compact_ms))
        return model.forward_seq(*args_c, state=state, grad_ckpt=grad_ckpt)

    def _forward_seq_bucketed(
        self,
        model: M6Policy,
        *seq_args: torch.Tensor,
        state: Optional[Union[M6State, M7DeepState]],
        grad_ckpt: bool = False,
        compact_ms: bool = False,
        use_batch_buckets: bool = True,
        unpad_state: bool = False,
    ) -> dict[str, Any]:
        """Run `forward_seq` with static `(B_b, C_b, M_b)` bucketing when `shape_bucketing`/`compile_model` is active."""
        if not self._use_shape_bucketing:
            return self._forward_seq_policy(
                model, *seq_args, state=state, grad_ckpt=grad_ckpt, compact_ms=compact_ms
            )
        padded = pad_m6_seq_inputs(
            *seq_args,
            buckets=DEFAULT_SHAPE_BUCKETS,
            b_buckets=(DEFAULT_BATCH_BUCKETS if use_batch_buckets else None),
            compact_ms=compact_ms,
        )
        st_in = (
            pad_m6_state(state, padded.spec, compact_ms=compact_ms)  # type: ignore[arg-type]
            if (state is not None and (not padded.spec.is_exact))
            else state
        )
        out_p = self._forward_seq_policy(
            model, *padded.as_args(), state=st_in, grad_ckpt=grad_ckpt, compact_ms=compact_ms
        )
        return unpad_m6_seq_outputs(
            out_p, padded.spec, unpad_state=unpad_state, compact_ms=compact_ms
        )

    def _get_obs_packer(self, batch_size: int, n_cv: int, n_mv: int) -> FusedObsFeaturePacker:
        """LRU-cached preallocated zero-sync feature packer for `(B, C, M)`."""
        key = (int(batch_size), int(n_cv), int(n_mv))
        packer = self._packer_cache.get(key)
        if packer is not None:
            self._packer_cache.move_to_end(key)
            return packer
        while len(self._packer_cache) >= self._packer_cache_max:
            self._packer_cache.popitem(last=False)
        packer = FusedObsFeaturePacker(
            batch_size=int(batch_size),
            n_cv=int(n_cv),
            n_mv=int(n_mv),
            obs_version=self.m6_cfg.obs_version,  # type: ignore[arg-type]
            action_space=self.m6_cfg.action_space,  # type: ignore[arg-type]
            units="normalized",
            use_nominal_slew=self.m6_cfg.use_nominal_slew,
            device=self.device,
            dtype=torch.float32,
            compile_pack=False,
        )
        self._packer_cache[key] = packer
        return packer

    def _y_to_box_v2_for_cfg(self, y_can: torch.Tensor) -> torch.Tensor:
        b_lin = float(getattr(self.m6_cfg, "box_v2_linear", BOX_V2_LINEAR))
        b_cub = float(getattr(self.m6_cfg, "box_v2_cubic", BOX_V2_CUBIC))
        if b_lin == BOX_V2_LINEAR and b_cub == BOX_V2_CUBIC:
            return y_to_box_v2(y_can)
        return y_can * (b_lin + b_cub * y_can * y_can)

    def _compute_exec_and_du_req(
        self,
        y_can: torch.Tensor,
        s_sign: torch.Tensor,
        obs: Mapping[str, Any],
        alive_pre: torch.Tensor,
        *,
        fp64: bool,
        override_slew: Optional[torch.Tensor] = None,
        override_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Map canonical `y_can in (-1, 1)` to write-auth clipped simulator slew action and optional `du_req_box`."""
        dev = self.device
        is_box_v2 = self.m6_cfg.action_space == "box_v2"
        need_box_tr = is_box_v2 or (self.m6_cfg.obs_version in CLEAN_OBS_VERSIONS)
        alive_col = alive_pre.to(device=dev, dtype=torch.bool)[:, None]
        alive_f = alive_col.float()

        if is_box_v2:
            db_pub = (
                (self._y_to_box_v2_for_cfg(y_can) * s_sign)
                .nan_to_num(0.0, 0.0, 0.0)
                .clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            )
            a_sim_in = box_v2_to_slew_action(
                db_pub, obs, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev
            )
            if override_slew is not None and override_mask is not None:
                a_sim_in = torch.where(override_mask[:, None], override_slew, a_sim_in)
            auth_t, clip_t = compute_public_write_auth_and_clip(
                obs, a_sim_in, device=dev, unbatched=False, use_fp64=fp64
            )
            exec_t = clip_t * alive_f
            du_req_box_pol = clip_delta_box_to_bounds(
                db_pub, obs, auth_t & alive_col, device=dev, dtype=torch.float32
            )
            if override_slew is not None and override_mask is not None:
                du_req_box_ext = slew_action_to_box_v2(
                    exec_t, obs, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
                )
                du_req_box: Optional[torch.Tensor] = torch.where(override_mask[:, None], du_req_box_ext, du_req_box_pol)
            else:
                du_req_box = du_req_box_pol
        else:
            a_pub = (y_can * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            if override_slew is not None and override_mask is not None:
                a_pub = torch.where(override_mask[:, None], override_slew, a_pub)
            auth_t, clip_t = compute_public_write_auth_and_clip(
                obs, a_pub, device=dev, unbatched=False, use_fp64=fp64
            )
            exec_t = clip_t * alive_f
            du_req_box = (
                slew_action_to_box_v2(
                    exec_t, obs, use_nominal_slew=self.m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
                )
                if need_box_tr
                else None
            )
        return auth_t, exec_t, du_req_box

    def _convert_y_to_exec_and_track(
        self,
        y_can: torch.Tensor,
        s_sign: torch.Tensor,
        obs: Mapping[str, Any],
        alive_pre: torch.Tensor,
        obs_tr: M6ObsTracker,
        *,
        fp64: bool,
        override_slew: Optional[torch.Tensor] = None,
        override_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, M6ObsTracker]:
        """Map canonical `y_can in (-1, 1)` to write-auth clipped simulator slew action and advance `obs_tr`."""
        auth_t, exec_t, du_req_box = self._compute_exec_and_du_req(
            y_can,
            s_sign,
            obs,
            alive_pre,
            fp64=fp64,
            override_slew=override_slew,
            override_mask=override_mask,
        )
        if du_req_box is not None:
            next_tr = obs_tr.with_prev_act(exec_t, prev_du_req_box=du_req_box)
        else:
            next_tr = obs_tr.with_prev_act(exec_t)
        return auth_t, exec_t, next_tr

    @torch.no_grad()
    def _rollout_defer_counterfactual(
        self,
        batch: ProcessBatch,
        state: SimState,
        *,
        k0: int,
        t_total: int,
        defer_window: int,
        pol_st: Optional[Union[M6State, M7DeepState]],
        obs_tr: Optional[M6ObsTracker],
        disc_mask: Optional[PriorDisclosureMask],
        prior_b: Optional[torch.Tensor],
        eff_prior_mode: str,
        obs0_raw: Mapping[str, Any],
        unpaired_obs: bool,
        quiet: bool,
        batch_compact_ms: bool,
        c_buck: int,
        m_buck: int,
    ) -> tuple[DeferCounterfactualOutput, int, Optional[dict[str, Any]]]:
        """Run one batched `2 * U` deterministic `det_move` vs `det_defer` rollout from post-prefix state `k0`.

        Rows `[0 : U]` execute the student deterministically for all `t_total = T_bptt + T_tail` ticks.
        Rows `[U : 2*U]` send zero supervisory delta during `[0, W)` (letting inner PI loops and
        in-flight writes evolve normally in HFlash while keeping the student's recurrent state synced
        with realized feedback), then hand control right back to the exact same deterministic student
        for ticks `[W, t_total)`. When `W > 1`, also records `det_defer`'s own `[0, W)` observation
        features and valid masks (`(U, W, ...)`) so restraint loss is NEVER applied to divergent
        stochastic rollout states `s_{g, t}` (`t >= 1`). Never mixed into PPO importance sampling!
        """
        cfg, dev = self.cfg, self.device
        sim_dev = batch.device
        u_base, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
        cf_b = 2 * u_base
        fp64 = dev.type == "cpu"
        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space
        w_defer = max(0, min(int(t_total), int(defer_window)))

        cf_idx_sim = torch.arange(u_base, device=sim_dev, dtype=torch.long).repeat(2)
        cf_idx_dev = cf_idx_sim.to(dev)
        batch_cf = batch.select_units(cf_idx_sim)
        state_cf = state.select_units(cf_idx_sim)
        pol_st_cf = _select_policy_state(pol_st, cf_idx_dev) if pol_st is not None else None
        obs_tr_cf = _select_obs_tracker(obs_tr, cf_idx_dev)
        disc_mask_cf = _select_disclosure_mask(disc_mask, cf_idx_dev) if disc_mask is not None else None
        prior_cf = prior_b.index_select(0, cf_idx_dev.to(prior_b.device)) if prior_b is not None else None
        _mask_obs_cf = _make_zero_sync_obs_masker(disc_mask_cf, prior_cf, eff_prior_mode, obs0_raw)

        use_bucket = self._use_shape_bucketing
        use_fast_rollout = self._use_fast_rollout
        stepper = self._rollout_stepper
        if use_bucket:
            cf_spec: Optional[ShapeBucketSpec] = build_shape_bucket_spec(
                cf_b,
                C,
                M,
                target_shape=(c_buck, m_buck),
                b_buckets=DEFAULT_BATCH_BUCKETS,
                compact_ms=batch_compact_ms,
            )
            if pol_st_cf is not None and (not cf_spec.is_exact):
                pol_st_cf = pad_m6_state(pol_st_cf, cf_spec, compact_ms=batch_compact_ms)  # type: ignore[arg-type]
            cf_slice_out = not cf_spec.is_exact
        else:
            cf_spec = None
            cf_slice_out = False

        packer_cf: Optional[FusedObsFeaturePacker] = None
        cf_fb: Optional[PreallocatedRolloutFrameBuffer] = None
        if use_fast_rollout:
            packer_cf = self._get_obs_packer(cf_b, C, M)
            packer_cf.load_tracker(obs_tr_cf)
            cf_fb = PreallocatedRolloutFrameBuffer(
                t_total,
                cf_b,
                {"cost_t": ((), torch.float32), "alive_pre": ((), torch.bool), "tripped": ((), torch.bool)},
                device=dev,
            )

        defer_row_mask = torch.zeros((cf_b,), device=dev, dtype=torch.bool)
        defer_row_mask[u_base:] = True
        zero_y = torch.zeros((cf_b, M), device=dev, dtype=torch.float32)
        record_defer = w_defer > 1
        defer_obs_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
        defer_act_l: list[torch.Tensor] = []
        defer_alive_l: list[torch.Tensor] = []

        c_l: list[torch.Tensor] = []
        al_l: list[torch.Tensor] = []
        tr_l: list[torch.Tensor] = []

        for t_i in range(t_total):
            self._check_preempt()
            k_abs = k0 + t_i
            obs_t = hflash_observe(batch_cf, state_cf, k_abs, units="normalized", unpaired=unpaired_obs)
            obs_t_m = _mask_obs_cf(obs_t)
            if use_fast_rollout:
                assert packer_cf is not None
                feats_7 = packer_cf.pack(obs_t_m, clone_outputs=False)
            else:
                feats = extract_m6_step_features(
                    obs_t_m,
                    obs_tr_cf,
                    units="normalized",
                    use_nominal_slew=self.m6_cfg.use_nominal_slew,
                    obs_version=obs_v,
                    action_space=act_s,
                    device=dev,
                )
                feats_7 = feats[:7]
                obs_tr_cf = feats[7]
            mm_cf, s_sign = feats_7[4], feats_7[5]
            alive_t = (~(state_cf.fail | state_cf.tripped)).to(device=dev, dtype=torch.bool)
            if record_defer and t_i < w_defer:
                for k_nm, ft in zip(_SEQ_KEYS, feats_7):
                    defer_obs_buf[k_nm].append(ft[u_base:].detach().clone())
                defer_alive_l.append(alive_t[u_base:].detach().clone())

            if use_bucket:
                assert cf_spec is not None
                p_in = pad_m6_step_inputs(
                    *feats_7,
                    target_shape=(c_buck, m_buck),
                    target_batch=cf_spec.bucket_b,
                    compact_ms=batch_compact_ms,
                    pool=self._bucket_pool,
                )
                step_args_t = p_in.as_args()
            else:
                step_args_t = feats_7

            if stepper is not None:
                st_in_cf = (
                    _cast_seq_inputs_for_model(self._rollout_bf16_model, step_args_t)
                    if self._rollout_bf16_model is not None
                    else step_args_t
                )
                if t_i == 0:
                    og = stepper.step(
                        *st_in_cf,
                        state=pol_st_cf,
                        compact_ms=batch_compact_ms,
                        return_state=False,
                        clone_outputs=False,
                    )
                else:
                    og = stepper.step(
                        *st_in_cf,
                        compact_ms=batch_compact_ms,
                        return_state=False,
                        clone_outputs=False,
                    )
            else:
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    og = self._step_policy(
                        self.model, *step_args_t, state=pol_st_cf, inplace_state=True, compact_ms=batch_compact_ms
                    )
                pol_st_cf = og["state"]

            a_can_cf = og["a_can"][:cf_b, :M].float() if cf_slice_out else og["a_can"].float()
            y_exec_cf = torch.where(defer_row_mask[:, None], zero_y, a_can_cf) if t_i < w_defer else a_can_cf

            if use_fast_rollout:
                assert packer_cf is not None
                auth_t, exec_t, du_req_box_t = self._compute_exec_and_du_req(
                    y_exec_cf, s_sign, obs_t, alive_t, fp64=fp64
                )
                packer_cf.update_prev_action(exec_t, prev_du_req_box=du_req_box_t)
            else:
                assert obs_tr_cf is not None
                auth_t, exec_t, obs_tr_cf = self._convert_y_to_exec_and_track(
                    y_exec_cf, s_sign, obs_t, alive_t, obs_tr_cf, fp64=fp64
                )
            if record_defer and t_i < w_defer:
                act_m_def = auth_t[u_base:] & (mm_cf[u_base:] > 0.5) & alive_t[u_base:, None]
                defer_act_l.append(act_m_def.detach().clone())

            state_cf, os_cf = hflash_step(
                batch_cf,
                state_cf,
                exec_t.to(sim_dev, batch.dtype),
                k_abs,
                guard_mode=cfg.guard_mode,
                calm=bool(quiet),
                unpermute=True,
                record_history=False,
            )
            cost_cf, trip_cf = _step_cost(os_cf, dev, extra_dead=~alive_t)
            if use_fast_rollout:
                assert cf_fb is not None
                cf_fb.record(t_i, {"cost_t": cost_cf, "alive_pre": alive_t, "tripped": trip_cf})
            else:
                c_l.append(cost_cf)
                al_l.append(alive_t)
                tr_l.append(trip_cf)

        if use_fast_rollout:
            assert cf_fb is not None
            cost_all = cf_fb.get("cost_t", time_dim=1, contiguous=True)
            alive_all = cf_fb.get("alive_pre", time_dim=1, contiguous=True)
            trip_all = cf_fb.get("tripped", time_dim=1, contiguous=True)
        else:
            cost_all = torch.stack(c_l, dim=1)
            alive_all = torch.stack(al_l, dim=1)
            trip_all = torch.stack(tr_l, dim=1)

        cf_out = compute_defer_counterfactual_weights(
            cost_all[:u_base],
            alive_all[:u_base],
            trip_all[:u_base],
            cost_all[u_base:],
            alive_all[u_base:],
            trip_all[u_base:],
            gamma=float(cfg.gamma),
            defer_margin=float(cfg.defer_cf_margin),
            defer_scale=float(cfg.defer_cf_scale),
        )
        defer_traj: Optional[dict[str, Any]] = None
        if record_defer and len(defer_act_l) > 0:
            defer_traj = {
                "obs_features": {k: torch.stack(v, dim=1).detach().cpu() for k, v in defer_obs_buf.items()},
                "act_mask": torch.stack(defer_act_l, dim=1).detach().cpu(),
                "alive_pre": torch.stack(defer_alive_l, dim=1).detach().cpu(),
            }
        return cf_out, int(cf_b * t_total), defer_traj

    # ------------------------------------------------------------------
    # True CRN Rollout Engine (`_rollout_crn_group`)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _rollout_crn_group(
        self,
        batch: ProcessBatch,
        state: SimState,
        *,
        step_idx: int = 0,
        prehistory_steps: int = 0,
        prehistory_mode: Literal["auto", "none", "pi", "confounded_pi", "prbs", "policy", "warm_natural", "quiet_calm"] = "auto",
        prior_mode: str = "full",
        quiet: bool = False,
        unit_quiet_mask: Optional[torch.Tensor] = None,
        dual_control_mode: str = "none",
        domain: str = "hflash_linear",
        family: str = "unknown",
        env_seed: Optional[int] = None,
        wired: bool = False,
        event_centered_window: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute two-segment CRN-RLOO v2 rollout (Segment 1 AR(1) `t_bptt` + Segment 2 greedy `t_tail`)."""
        cfg, dev = self.cfg, self.device
        G, t_bptt, t_tail = int(cfg.group_size), int(cfg.t_bptt), int(cfg.t_tail)
        k0 = 0 if prehistory_mode == "none" else max(0, int(prehistory_steps))
        sim_dev = batch.device
        u_base, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
        bg = u_base * G
        fp64 = dev.type == "cpu"
        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space

        t0_roll = time.perf_counter()
        was_train = self.model.training
        self.model.eval()
        try:
            return self._rollout_crn_group_body(
                batch,
                state,
                step_idx=step_idx,
                prehistory_steps=prehistory_steps,
                prehistory_mode=prehistory_mode,
                prior_mode=prior_mode,
                quiet=quiet,
                unit_quiet_mask=unit_quiet_mask,
                dual_control_mode=dual_control_mode,
                domain=domain,
                family=family,
                env_seed=env_seed,
                wired=wired,
                event_centered_window=event_centered_window,
                generator=generator,
                t0_roll=t0_roll,
            )
        finally:
            if was_train:
                self.model.train()

    def _rollout_crn_group_body(
        self,
        batch: ProcessBatch,
        state: SimState,
        *,
        step_idx: int,
        prehistory_steps: int,
        prehistory_mode: Literal["auto", "none", "pi", "confounded_pi", "prbs", "policy", "warm_natural", "quiet_calm"],
        prior_mode: str,
        quiet: bool,
        unit_quiet_mask: Optional[torch.Tensor],
        dual_control_mode: str,
        domain: str,
        family: str,
        env_seed: Optional[int],
        wired: bool,
        event_centered_window: bool,
        generator: Optional[torch.Generator],
        t0_roll: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg, dev = self.cfg, self.device
        G, t_bptt, t_tail = int(cfg.group_size), int(cfg.t_bptt), int(cfg.t_tail)
        k0 = 0 if prehistory_mode == "none" else max(0, int(prehistory_steps))
        sim_dev = batch.device
        u_base, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
        bg = u_base * G
        fp64 = dev.type == "cpu"
        obs_v, act_s = self.m6_cfg.obs_version, self.m6_cfg.action_space

        if generator is None:
            gen_seed = ((int(cfg.seed) * 1000003) ^ (int(step_idx) * 104729) ^ 0x524C5632) & 0x7FFFFFFF
            gen = torch.Generator(device="cpu").manual_seed(gen_seed)
        else:
            gen = generator

        # Episode-consistent prior masking (generalized handover curriculum or legacy 4-mode prior)
        obs0_raw = hflash_observe(batch, state, 0, units="normalized", unpaired=False)
        use_gen_prior = bool(cfg.use_handover_curriculum) or (prior_mode in ("sign_only", "pair_only", "partial_both"))
        disc_mask: Optional[PriorDisclosureMask] = None
        prior_b: Optional[torch.Tensor] = None
        eff_prior_mode: str

        if use_gen_prior:
            p_rng = random.Random(int(_mix_hash(int(cfg.seed), int(step_idx), "m6_rloov2_genprior")) & 0x7FFFFFFF)
            if prior_mode in GENERALIZED_PRIOR_MODES:
                gen_mode: PriorMode = prior_mode  # type: ignore[assignment]
            else:
                gen_mode = sample_generalized_prior_mode(p_rng, weights=DEFAULT_PRIOR_MODE_WEIGHTS)
            disc_mask = sample_prior_disclosure_mask(obs0_raw, gen_mode, p_rng)
            eff_prior_mode = str(gen_mode)
            unpaired_obs = gen_mode == "none"
        else:
            eff_prior_mode = str(prior_mode) if prior_mode in ("full", "primary_only", "mixed", "none") else "full"
            unpaired_obs = eff_prior_mode == "none"
            p_seed = int(env_seed) if env_seed is not None else int(_mix_hash(int(cfg.seed), int(step_idx), "m6_rloov2_pb") & 0x7FFFFFFF)
            prior_b = _build_training_prior(obs0_raw, prior_mode=eff_prior_mode, seed=p_seed, device=dev)

        _mask_obs_u = _make_zero_sync_obs_masker(disc_mask, prior_b, eff_prior_mode, obs0_raw)

        # Hoist `batch_compact_ms` & `dual_mv_frac` ONCE per rollout batch (zero per-tick host-device sync!)
        obs0_masked = _mask_obs_u(obs0_raw)
        mm0 = obs0_masked["mv_mask"].to(dev) > 0.5
        gs0 = obs0_masked["gain_sign"].to(dev)
        dual_mask0 = mm0 & (gs0.abs() <= 0.5)
        n_active_mv0 = float(mm0.float().sum().item())
        n_dual_mv0 = float(dual_mask0.float().sum().item())
        dual_mv_frac = (n_dual_mv0 / n_active_mv0) if n_active_mv0 > 0.5 else 0.0
        batch_has_dual = n_dual_mv0 > 0.5
        batch_compact_ms = (
            True
            if self._is_single_slot
            else (bool(cfg.use_compact_ms) and self._supports_compact_ms_step and (not batch_has_dual))
        )

        use_bucket = self._use_shape_bucketing
        use_fast_rollout = self._use_fast_rollout
        stepper = self._rollout_stepper
        if stepper is not None:
            stepper.cache.validate_params_or_invalidate()
        if self._pre_rollout_stepper is not None:
            self._pre_rollout_stepper.cache.validate_params_or_invalidate()
        if use_bucket:
            c_buck, m_buck = resolve_shape_bucket(
                C, M, buckets=DEFAULT_SHAPE_BUCKETS, compact_ms=batch_compact_ms
            )
            pre_spec: Optional[ShapeBucketSpec] = build_shape_bucket_spec(
                u_base,
                C,
                M,
                target_shape=(c_buck, m_buck),
                b_buckets=DEFAULT_BATCH_BUCKETS,
                compact_ms=batch_compact_ms,
            )
            seg_spec: Optional[ShapeBucketSpec] = build_shape_bucket_spec(
                bg,
                C,
                M,
                target_shape=(c_buck, m_buck),
                b_buckets=DEFAULT_BATCH_BUCKETS,
                compact_ms=batch_compact_ms,
            )
            shape_bucket_str = f"{c_buck}x{m_buck}"
        else:
            c_buck, m_buck = C, M
            pre_spec = None
            seg_spec = None
            shape_bucket_str = f"{C}x{M}"

        outer_pi_u = compute_outer_pi_sp_mask(batch, device=dev)  # (U_base, M) bool
        outer_pi_bm = outer_pi_u.repeat_interleave(G, dim=0)      # (B, M) bool
        warm_gen_rloo: Optional[WarmHistoryGenerator] = None
        if prehistory_mode == "warm_natural":
            ext_pre_u = torch.ones(u_base, device=dev, dtype=torch.bool)
            has_ext_pre = True
            ext_inc_mode = "warm_natural"
            pre_obs_unpaired = unpaired_obs
            if k0 > 0:
                uqm_pre = (
                    unit_quiet_mask.to(device=dev, dtype=torch.bool).reshape(u_base)
                    if unit_quiet_mask is not None
                    else torch.full((u_base,), bool(quiet), device=dev, dtype=torch.bool)
                )
                w_seed_r = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
                warm_gen_rloo = WarmHistoryGenerator(
                    u_base, M, steps=k0, seed=w_seed_r, quiet_mask=uqm_pre, device=dev
                )
        elif prehistory_mode == "quiet_calm":
            ext_pre_u = torch.ones(u_base, device=dev, dtype=torch.bool)
            has_ext_pre = True
            ext_inc_mode = "quiet_calm"
            pre_obs_unpaired = unpaired_obs
        elif prehistory_mode in ("pi", "confounded_pi", "prbs"):
            ext_pre_u = torch.ones(u_base, device=dev, dtype=torch.bool)
            has_ext_pre = True
            ext_inc_mode = str(prehistory_mode)
            pre_obs_unpaired = False if prehistory_mode in ("pi", "confounded_pi") else unpaired_obs
        elif prehistory_mode in ("none", "policy"):
            ext_pre_u = torch.zeros(u_base, device=dev, dtype=torch.bool)
            has_ext_pre = False
            ext_inc_mode = "prbs"
            pre_obs_unpaired = unpaired_obs
        else:
            if unpaired_obs:
                ext_pre_cpu = torch.rand(u_base, generator=gen) < 0.5
                has_ext_pre = bool(ext_pre_cpu.any().item())
                ext_pre_u = ext_pre_cpu.to(dev)
            else:
                ext_pre_u = torch.zeros(u_base, device=dev, dtype=torch.bool)
                has_ext_pre = False
            ext_inc_mode = "prbs"
            pre_obs_unpaired = unpaired_obs
        pi_int = torch.zeros((u_base, M), device=dev, dtype=torch.float32)

        cf_dim, mf_dim = int(self.m6_cfg.cf_dim), int(self.m6_cfg.mf_dim)
        seq_frame_specs: dict[str, tuple[Sequence[int], torch.dtype]] = {
            "cv_feat": ((C, cf_dim), torch.float32),
            "mv_feat": ((M, mf_dim), torch.float32),
            "pair_prior": ((C, M, 3), torch.float32),
            "cv_mask": ((C,), torch.float32),
            "mv_mask": ((M,), torch.float32),
            "s_sign": ((M,), torch.float32),
            "dual_mv": ((M,), torch.bool),
        }

        obs_tr: Optional[M6ObsTracker] = None
        pol_st: Optional[Union[M6State, M7DeepState]] = None
        pre_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
        pre_fb: Optional[PreallocatedRolloutFrameBuffer] = None
        packer_u: Optional[FusedObsFeaturePacker] = None
        if k0 > 0 and use_fast_rollout:
            packer_u = self._get_obs_packer(u_base, C, M)
            packer_u.reset()
            pre_fb = PreallocatedRolloutFrameBuffer(k0, u_base, seq_frame_specs, device=dev)

        # Prehistory rollout on `U_base` base units before CRN fork cloning.
        # Reserve `self._rollout_stepper` cache slots strictly for `seg_spec` (`t_bptt + t_tail`) when
        # `pre_spec != seg_spec`, routing M7Deep prehistory through `self._pre_rollout_stepper` (shared pool).
        pre_stepper = (
            stepper
            if ((stepper is not None) and ((not use_bucket) or (pre_spec == seg_spec)))
            else self._pre_rollout_stepper
        )
        use_pre_stepper = pre_stepper is not None
        pre_eager_pol: M6Policy = (
            self._rollout_bf16_model
            if (self._rollout_bf16_model is not None)
            else self.model
        )
        for k in range(k0):
            self._check_preempt()
            obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=pre_obs_unpaired)
            obs_k_m = _mask_obs_u(obs_k)
            if use_fast_rollout:
                assert packer_u is not None and pre_fb is not None
                feats_7 = packer_u.pack_into(pre_fb, k, obs_k_m)
            else:
                feats = extract_m6_step_features(
                    obs_k_m, obs_tr, units="normalized",
                    use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
                )
                feats_7 = feats[:7]
                obs_tr = feats[7]
                for k_nm, ft in zip(_SEQ_KEYS, feats_7):
                    pre_buf[k_nm].append(ft)

            if use_bucket and use_pre_stepper:
                assert pre_spec is not None
                p_in = pad_m6_step_inputs(
                    *feats_7,
                    target_shape=(c_buck, m_buck),
                    target_batch=pre_spec.bucket_b,
                    compact_ms=batch_compact_ms,
                    pool=self._bucket_pool,
                )
                step_args_k = p_in.as_args()
            else:
                step_args_k = feats_7

            if use_pre_stepper and pre_stepper is not None:
                st_in_k = (
                    _cast_seq_inputs_for_model(self._rollout_bf16_model, step_args_k)
                    if self._rollout_bf16_model is not None
                    else step_args_k
                )
                if k == 0:
                    op = pre_stepper.step(
                        *st_in_k, state=None, compact_ms=batch_compact_ms, return_state=False, clone_outputs=False
                    )
                else:
                    op = pre_stepper.step(
                        *st_in_k, compact_ms=batch_compact_ms, return_state=False, clone_outputs=False
                    )
            else:
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    op = self._step_policy(
                        pre_eager_pol, *step_args_k, state=pol_st, inplace_state=True, compact_ms=batch_compact_ms
                    )
                pol_st = op["state"]

            a_can_k = (
                op["a_can"][:u_base, :M].float()
                if (use_bucket and use_pre_stepper and pre_spec is not None and not pre_spec.is_exact)
                else op["a_can"].float()
            )
            alive_k = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
            a_ext: Optional[torch.Tensor] = None
            ext_m: Optional[torch.Tensor] = None
            if has_ext_pre:
                if ext_inc_mode == "quiet_calm":
                    a_ext = torch.zeros((u_base, M), device=dev, dtype=torch.float32)
                elif warm_gen_rloo is not None:
                    a_ext = warm_gen_rloo.act(obs_k_m, k)
                else:
                    a_ext, pi_int = _incumbent_prehistory_action(
                        obs_k, mode=ext_inc_mode, k=k, b=u_base, m=M, gen=gen, pi_int=pi_int, device=dev
                    )
                ext_m = ext_pre_u
            if use_fast_rollout:
                assert packer_u is not None
                _, exec_k, du_req_box_k = self._compute_exec_and_du_req(
                    a_can_k, feats_7[5], obs_k, alive_k, fp64=fp64, override_slew=a_ext, override_mask=ext_m
                )
                packer_u.update_prev_action(exec_k, prev_du_req_box=du_req_box_k)
            else:
                assert obs_tr is not None
                _, exec_k, obs_tr = self._convert_y_to_exec_and_track(
                    a_can_k, feats_7[5], obs_k, alive_k, obs_tr,
                    fp64=fp64, override_slew=a_ext, override_mask=ext_m,
                )
            state, _ = hflash_step(
                batch, state, exec_k.to(sim_dev, batch.dtype), k,
                guard_mode=cfg.guard_mode, calm=bool(quiet), unpermute=True, record_history=False,
            )

        if k0 > 0:
            if use_pre_stepper and pre_stepper is not None:
                pol_st = pre_stepper.export_state(clone=True)
                if use_bucket and pre_spec is not None and pol_st is not None and (not pre_spec.is_exact):
                    pol_st = unpad_m6_state(pol_st, pre_spec, compact_ms=batch_compact_ms)  # type: ignore[arg-type]
            if use_fast_rollout:
                assert packer_u is not None
                obs_tr = packer_u.export_tracker(clone=True)
        pol_st_k0_cpu = _move_policy_state_to_device(pol_st, "cpu") if (k0 > 0 and pol_st is not None) else None

        # Clone `U_base` post-prehistory states `G` times for exact CRN sibling trajectories
        rep_idx = torch.arange(u_base, device=sim_dev, dtype=torch.long).repeat_interleave(G)
        batch_g = batch.select_units(rep_idx)
        state_g = state.select_units(rep_idx)
        pol_st_g = _clone_expand_policy_state(pol_st, G) if pol_st is not None else None
        if use_bucket and seg_spec is not None and pol_st_g is not None and (not seg_spec.is_exact):
            pol_st_g = pad_m6_state(pol_st_g, seg_spec, compact_ms=batch_compact_ms)  # type: ignore[arg-type]
        obs_tr_g = _expand_obs_tracker(obs_tr, G)
        disc_mask_g = _repeat_disclosure_mask(disc_mask, G) if disc_mask is not None else None
        prior_g = prior_b.repeat_interleave(G, dim=0) if prior_b is not None else None
        _mask_obs_g = _make_zero_sync_obs_masker(disc_mask_g, prior_g, eff_prior_mode, obs0_raw)

        # Sample subset-MV exploration mask (`<= min(M_active, max_explore_mvs)` shared across siblings).
        # On wired batches, prioritize currently write-authorized & confirmed MVs at handover `k0`
        # before filling any remaining exploration slots from other active MVs (100% public obs!).
        obs_k0_u = hflash_observe(batch, state, k0, units="normalized", unpaired=unpaired_obs)
        mm_k0 = obs_k0_u["mv_mask"].to(dev) > 0.5
        elig_k0 = mm_k0.clone()
        if obs_k0_u.get("mv_write_auth") is not None:
            elig_k0 = elig_k0 & (obs_k0_u["mv_write_auth"].to(dev) > 0.5)
        if obs_k0_u.get("mv_confirmed") is not None:
            elig_k0 = elig_k0 & (obs_k0_u["mv_confirmed"].to(dev) > 0.5)
        if obs_k0_u.get("mv_lim_conflict") is not None:
            elig_k0 = elig_k0 & (~(obs_k0_u["mv_lim_conflict"].to(dev) > 0.5))

        mv_mask_ug = mm_k0.unsqueeze(1).expand(u_base, G, M)
        elig_ug = elig_k0.unsqueeze(1).expand(u_base, G, M)
        sel_elig_ug = sample_subset_mv_explore_mask(
            elig_ug,
            max_explore_mvs=int(cfg.max_explore_mvs),
            share_across_group=bool(cfg.share_mv_mask_across_group),
            generator=gen,
        )
        rem_pool_ug = mv_mask_ug & (~sel_elig_ug)
        need_more = (sel_elig_ug.sum(dim=-1, keepdim=True) < int(cfg.max_explore_mvs)) & rem_pool_ug.any(dim=-1, keepdim=True)
        if bool(need_more.any().item()):
            rem_budget = (int(cfg.max_explore_mvs) - sel_elig_ug.sum(dim=-1, keepdim=True)).clamp_min(0)
            key_shape = (u_base, 1, M) if bool(cfg.share_mv_mask_across_group) else (u_base, G, M)
            r_keys = torch.rand(key_shape, generator=gen, dtype=torch.float32).to(dev)
            r_scores = torch.where(
                rem_pool_ug,
                r_keys.expand_as(rem_pool_ug),
                torch.full_like(rem_pool_ug, -1.0, dtype=torch.float32),
            )
            r_order = torch.argsort(r_scores, dim=-1, descending=True)
            r_ranks = torch.empty_like(r_order)
            r_ranks.scatter_(-1, r_order, torch.arange(M, device=dev, dtype=r_order.dtype).expand_as(r_order))
            sel_rem_ug = rem_pool_ug & (r_ranks < rem_budget)
            explore_mask_ug = sel_elig_ug | sel_rem_ug
        else:
            explore_mask_ug = sel_elig_ug
        explore_mask_bg = explore_mask_ug.reshape(bg, M)  # (B, M) bool

        # Segment 1 (`t_bptt` ticks, no_grad): AR(1) temporally-correlated subset-MV exploration
        packer_g: Optional[FusedObsFeaturePacker] = None
        seg1_fb: Optional[PreallocatedRolloutFrameBuffer] = None
        seg2_fb: Optional[PreallocatedRolloutFrameBuffer] = None
        if use_fast_rollout:
            packer_g = self._get_obs_packer(bg, C, M)
            packer_g.load_tracker(obs_tr_g)
            seg1_specs = dict(seq_frame_specs)
            seg1_specs.update(
                {
                    "u_raw": ((M,), torch.float32),
                    "y_taken": ((M,), torch.float32),
                    "mu_old": ((M,), torch.float32),
                    "logp_old": ((), torch.float32),
                    "ar1_prev_e": ((M,), torch.float32),
                    "ar1_is_reset": ((), torch.bool),
                    "explore_mask": ((M,), torch.bool),
                    "act_mask": ((M,), torch.bool),
                    "cost_t": ((), torch.float32),
                    "alive_pre": ((), torch.bool),
                    "tripped": ((), torch.bool),
                }
            )
            seg1_fb = PreallocatedRolloutFrameBuffer(t_bptt, bg, seg1_specs, device=dev)
            if t_tail > 0:
                seg2_fb = PreallocatedRolloutFrameBuffer(
                    t_tail,
                    bg,
                    {"cost_t": ((), torch.float32), "alive_pre": ((), torch.bool), "tripped": ((), torch.bool)},
                    device=dev,
                )

        if unit_quiet_mask is not None:
            uqm = unit_quiet_mask.to(device=dev, dtype=torch.bool).reshape(u_base)
            quiet_mask_bg = uqm.repeat_interleave(G, dim=0)
            quiet_mask_bt = quiet_mask_bg[:, None].expand(bg, t_bptt).clone()
            quiet_unit_frac = float(uqm.float().mean().item())
        else:
            uqm = torch.full((u_base,), bool(quiet), device=dev, dtype=torch.bool)
            quiet_mask_bg = torch.full((bg,), bool(quiet), device=dev, dtype=torch.bool)
            quiet_mask_bt = torch.full((bg, t_bptt), bool(quiet), device=dev, dtype=torch.bool)
            quiet_unit_frac = 1.0 if bool(quiet) else 0.0

        dual_floor = float(cfg.dual_mv_sigma_floor)
        dual_boost_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)
        active_mv_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)

        h_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
        ur_l: list[torch.Tensor] = []
        yt_l: list[torch.Tensor] = []
        mu_l: list[torch.Tensor] = []
        lp_l: list[torch.Tensor] = []
        ep_l: list[torch.Tensor] = []
        rst_l: list[torch.Tensor] = []
        exm_l: list[torch.Tensor] = []
        act_l: list[torch.Tensor] = []
        c_l: list[torch.Tensor] = []
        al_l: list[torch.Tensor] = []
        tr_l: list[torch.Tensor] = []
        e_state: Optional[torch.Tensor] = None
        std_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
        rst_true = torch.ones((bg,), device=dev, dtype=torch.bool)
        rst_false = torch.zeros((bg,), device=dev, dtype=torch.bool)
        seg_slice_out = bool(use_bucket and seg_spec is not None and not seg_spec.is_exact)

        for t_i in range(t_bptt):
            self._check_preempt()
            k_abs = k0 + t_i
            obs_t = hflash_observe(batch_g, state_g, k_abs, units="normalized", unpaired=unpaired_obs)
            obs_t_m = _mask_obs_g(obs_t)
            if use_fast_rollout:
                assert packer_g is not None and seg1_fb is not None
                feats_7 = packer_g.pack_into(seg1_fb, t_i, obs_t_m)
            else:
                feats = extract_m6_step_features(
                    obs_t_m, obs_tr_g, units="normalized",
                    use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
                )
                feats_7 = feats[:7]
                obs_tr_g = feats[7]
                for k_nm, ft in zip(_SEQ_KEYS, feats_7):
                    h_buf[k_nm].append(ft)
            mm, s_sign, dual_mv_t = feats_7[4], feats_7[5], feats_7[6]
            alive_pre = (~(state_g.fail | state_g.tripped)).to(device=dev, dtype=torch.bool)

            if use_bucket:
                assert seg_spec is not None
                p_in = pad_m6_step_inputs(
                    *feats_7,
                    target_shape=(c_buck, m_buck),
                    target_batch=seg_spec.bucket_b,
                    compact_ms=batch_compact_ms,
                    pool=self._bucket_pool,
                )
                step_args_t = p_in.as_args()
            else:
                step_args_t = feats_7

            if stepper is not None:
                st_in_t = (
                    _cast_seq_inputs_for_model(self._rollout_bf16_model, step_args_t)
                    if self._rollout_bf16_model is not None
                    else step_args_t
                )
                if t_i == 0:
                    og = stepper.step(
                        *st_in_t,
                        state=pol_st_g,
                        compact_ms=batch_compact_ms,
                        return_state=False,
                        clone_outputs=False,
                    )
                else:
                    og = stepper.step(
                        *st_in_t,
                        compact_ms=batch_compact_ms,
                        return_state=False,
                        clone_outputs=False,
                    )
            else:
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    og = self._step_policy(
                        self.model, *step_args_t, state=pol_st_g, inplace_state=True, compact_ms=batch_compact_ms
                    )
                pol_st_g = og["state"]

            mu_t = og["mu_phys"][:bg, :M].float() if seg_slice_out else og["mu_phys"].float()
            ls_t = og["log_std_phys"][:bg, :M] if seg_slice_out else og["log_std_phys"]
            sig_t, sig_base_t, dual_boost_t = self._resolve_effective_std(
                ls_t,
                dual_mv=dual_mv_t,
                mv_mask=mm,
                quiet_mask=quiet_mask_bg,
            )
            std_sum_t.add_(sig_t.mean())
            if dual_floor > 0.0:
                active_mv_cnt_t.add_((mm > 0.5).float().sum())
                dual_boost_cnt_t.add_((dual_boost_t & (sig_t > sig_base_t)).float().sum())

            rst_t = rst_true if t_i == 0 else rst_false
            ar1_s = sample_ar1_exploration_step(
                mu_t,
                sig_t,
                e_state,
                rho=float(cfg.ar1_rho),
                is_reset=rst_t,
                explore_mask=explore_mask_bg,
                generator=gen,
                u_clip=6.0,
            )
            e_state = ar1_s.e_next
            y_taken = ar1_s.y * mm

            if use_fast_rollout:
                assert packer_g is not None and seg1_fb is not None
                auth_t, exec_t, du_req_box_t = self._compute_exec_and_du_req(
                    y_taken, s_sign, obs_t, alive_pre, fp64=fp64
                )
                packer_g.update_prev_action(exec_t, prev_du_req_box=du_req_box_t)
            else:
                assert obs_tr_g is not None
                auth_t, exec_t, obs_tr_g = self._convert_y_to_exec_and_track(
                    y_taken, s_sign, obs_t, alive_pre, obs_tr_g, fp64=fp64
                )
            act_m = auth_t & (mm > 0.5) & alive_pre[:, None]
            eff_exp_m = act_m & explore_mask_bg
            eff_f = eff_exp_m.float()
            lp_old = (ar1_s.log_prob * eff_f).sum(dim=-1) / eff_f.sum(dim=-1).clamp_min(1.0)

            state_g, os_t = hflash_step(
                batch_g, state_g, exec_t.to(sim_dev, batch.dtype), k_abs,
                guard_mode=cfg.guard_mode, calm=bool(quiet), unpermute=True, record_history=False,
            )
            cost_t, trip_evt = _step_cost(os_t, dev, extra_dead=~alive_pre)

            if use_fast_rollout:
                assert seg1_fb is not None
                seg1_fb.record(
                    t_i,
                    {
                        "u_raw": ar1_s.u_raw,
                        "y_taken": y_taken,
                        "mu_old": mu_t,
                        "logp_old": lp_old,
                        "ar1_prev_e": ar1_s.e_prev,
                        "ar1_is_reset": rst_t,
                        "explore_mask": eff_exp_m,
                        "act_mask": act_m,
                        "cost_t": cost_t,
                        "alive_pre": alive_pre,
                        "tripped": trip_evt,
                    },
                )
            else:
                ur_l.append(ar1_s.u_raw)
                yt_l.append(y_taken)
                mu_l.append(mu_t)
                lp_l.append(lp_old)
                ep_l.append(ar1_s.e_prev)
                rst_l.append(rst_t)
                exm_l.append(eff_exp_m)
                act_l.append(act_m)
                c_l.append(cost_t)
                al_l.append(alive_pre)
                tr_l.append(trip_evt)

        # Segment 2 (`t_tail` ticks, no_grad, greedy mean `mu_t`): delayed consequences without BPTT buffers
        tc_l: list[torch.Tensor] = []
        tal_l: list[torch.Tensor] = []
        ttr_l: list[torch.Tensor] = []
        for t_ti in range(t_tail):
            self._check_preempt()
            k_abs = k0 + t_bptt + t_ti
            obs_t = hflash_observe(batch_g, state_g, k_abs, units="normalized", unpaired=unpaired_obs)
            obs_t_m = _mask_obs_g(obs_t)
            if use_fast_rollout:
                assert packer_g is not None
                feats_7 = packer_g.pack(obs_t_m, clone_outputs=False)
            else:
                feats = extract_m6_step_features(
                    obs_t_m, obs_tr_g, units="normalized",
                    use_nominal_slew=self.m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
                )
                feats_7 = feats[:7]
                obs_tr_g = feats[7]
            s_sign = feats_7[5]
            alive_t = (~(state_g.fail | state_g.tripped)).to(device=dev, dtype=torch.bool)

            if use_bucket:
                assert seg_spec is not None
                p_in = pad_m6_step_inputs(
                    *feats_7,
                    target_shape=(c_buck, m_buck),
                    target_batch=seg_spec.bucket_b,
                    compact_ms=batch_compact_ms,
                    pool=self._bucket_pool,
                )
                step_args_t = p_in.as_args()
            else:
                step_args_t = feats_7

            if stepper is not None:
                st_in_tail = (
                    _cast_seq_inputs_for_model(self._rollout_bf16_model, step_args_t)
                    if self._rollout_bf16_model is not None
                    else step_args_t
                )
                og = stepper.step(
                    *st_in_tail, compact_ms=batch_compact_ms, return_state=False, clone_outputs=False
                )
            else:
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    og = self._step_policy(
                        self.model, *step_args_t, state=pol_st_g, inplace_state=True, compact_ms=batch_compact_ms
                    )
                pol_st_g = og["state"]

            a_can_tail = og["a_can"][:bg, :M].float() if seg_slice_out else og["a_can"].float()
            if use_fast_rollout:
                assert packer_g is not None
                _, exec_t, du_req_box_t = self._compute_exec_and_du_req(
                    a_can_tail, s_sign, obs_t, alive_t, fp64=fp64
                )
                packer_g.update_prev_action(exec_t, prev_du_req_box=du_req_box_t)
            else:
                assert obs_tr_g is not None
                _, exec_t, obs_tr_g = self._convert_y_to_exec_and_track(
                    a_can_tail, s_sign, obs_t, alive_t, obs_tr_g, fp64=fp64
                )
            state_g, os_t = hflash_step(
                batch_g, state_g, exec_t.to(sim_dev, batch.dtype), k_abs,
                guard_mode=cfg.guard_mode, calm=bool(quiet), unpermute=True, record_history=False,
            )
            ct_tail, evt_tail = _step_cost(os_t, dev, extra_dead=~alive_t)
            if use_fast_rollout:
                assert seg2_fb is not None
                seg2_fb.record(t_ti, {"cost_t": ct_tail, "alive_pre": alive_t, "tripped": evt_tail})
            else:
                tc_l.append(ct_tail)
                tal_l.append(alive_t)
                ttr_l.append(evt_tail)

        # Exact alive-only separated operational + bounded survival advantages via `aio/m6/rloo_v2.py`
        if use_fast_rollout:
            assert seg1_fb is not None
            cost_act = seg1_fb.get("cost_t", time_dim=1, contiguous=True)
            alive_act = seg1_fb.get("alive_pre", time_dim=1, contiguous=True)
            trip_act = seg1_fb.get("tripped", time_dim=1, contiguous=True)
            if t_tail > 0:
                assert seg2_fb is not None
                cost_tail: Optional[torch.Tensor] = seg2_fb.get("cost_t", time_dim=1, contiguous=True)
                alive_tail: Optional[torch.Tensor] = seg2_fb.get("alive_pre", time_dim=1, contiguous=True)
                trip_tail: Optional[torch.Tensor] = seg2_fb.get("tripped", time_dim=1, contiguous=True)
            else:
                cost_tail = alive_tail = trip_tail = None
        else:
            cost_act = torch.stack(c_l, dim=1)     # (B, T_bptt)
            alive_act = torch.stack(al_l, dim=1)   # (B, T_bptt)
            trip_act = torch.stack(tr_l, dim=1)    # (B, T_bptt)

            cost_tail = torch.stack(tc_l, dim=1) if t_tail > 0 else None
            alive_tail = torch.stack(tal_l, dim=1) if t_tail > 0 else None
            trip_tail = torch.stack(ttr_l, dim=1) if t_tail > 0 else None

        if dual_floor > 0.0:
            active_mv_cnt = float(active_mv_cnt_t.item())
            dual_mv_boost_frac = (float(dual_boost_cnt_t.item()) / active_mv_cnt) if active_mv_cnt > 0.5 else 0.0
        else:
            dual_mv_boost_frac = 0.0

        rloo_out = compute_tail_augmented_rloo_advantages(
            cost_act.reshape(u_base, G, t_bptt),
            alive_act.reshape(u_base, G, t_bptt),
            trip_act.reshape(u_base, G, t_bptt),
            tail_op_cost=(cost_tail.reshape(u_base, G, t_tail) if cost_tail is not None else None),
            tail_alive_pre=(alive_tail.reshape(u_base, G, t_tail) if alive_tail is not None else None),
            tail_tripped=(trip_tail.reshape(u_base, G, t_tail) if trip_tail is not None else None),
            gamma=float(cfg.gamma),
            survival_weight=float(cfg.surv_weight),
            survival_clip=float(cfg.adv_clip),
            op_clip=float(cfg.adv_clip),
            op_std_floor=float(cfg.op_std_floor),
            quiet_op_std_floor=cfg.quiet_op_std_floor,
            unit_quiet_mask=(uqm if cfg.quiet_op_std_floor is not None else None),
            surv_std_floor=float(cfg.surv_std_floor),
            adv_clip=float(cfg.adv_clip),
        )
        adv_ugt = rloo_out.adv
        max_abs_group_mean = float(rloo_out.telemetry["max_abs_alive_mean"])

        # Rich scientific diagnostics
        r_op_ugt = rloo_out.r_op                    # (U, G, T_bptt)
        al_ugt = alive_act.reshape(u_base, G, t_bptt)
        al_f = al_ugt.float()
        n_al_ut = rloo_out.n_alive                  # (U, T_bptt)
        has_pair_ut = n_al_ut >= 2

        if bool(al_ugt.any().item()):
            adv_alive_mean = float(adv_ugt[al_ugt].mean().item())
        else:
            adv_alive_mean = 0.0

        r_mean_ut = (r_op_ugt * al_f).sum(dim=1, keepdim=True) / n_al_ut.clamp_min(1).float()[:, None, :]
        r_var_ut = ((r_op_ugt - r_mean_ut).square() * al_f).sum(dim=1) / n_al_ut.clamp_min(1).float()
        r_std_ut = r_var_ut.clamp_min(0.0).sqrt()
        ret_grp_std = float(r_std_ut[has_pair_ut].mean().item()) if bool(has_pair_ut.any().item()) else 0.0

        full_trip_fork = trip_act.any(dim=1) if trip_tail is None else (trip_act.any(dim=1) | trip_tail.any(dim=1))
        clean_mask = alive_act & (~trip_act)
        clean_op_cost = float(cost_act[clean_mask].mean().item()) if bool(clean_mask.any().item()) else float(cost_act.mean().item())

        # Opt-in deterministic counterfactual defer-vs-move comparison (#591 #8264263777).
        # Runs strictly in torch.no_grad() on cloned post-prefix (k0) state and NEVER touches PPO samples!
        defer_unit_weight_cpu: Optional[torch.Tensor] = None
        defer_traj: Optional[dict[str, Any]] = None
        eff_defer_window = min(t_bptt, int(cfg.defer_cf_window))
        cf_sim_ticks = 0
        defer_telem: dict[str, float] = {
            "defer_win_frac": 0.0,
            "defer_move_win_frac": 0.0,
            "defer_trip_save_frac": 0.0,
            "defer_mean_net_gain": 0.0,
            "defer_mean_weight": 0.0,
        }
        if float(cfg.defer_cf_weight) > 0.0:
            cf_out, cf_sim_ticks, defer_traj = self._rollout_defer_counterfactual(
                batch,
                state,
                k0=k0,
                t_total=t_bptt + t_tail,
                defer_window=eff_defer_window,
                pol_st=pol_st,
                obs_tr=obs_tr,
                disc_mask=disc_mask,
                prior_b=prior_b,
                eff_prior_mode=eff_prior_mode,
                obs0_raw=obs0_raw,
                unpaired_obs=unpaired_obs,
                quiet=bool(quiet),
                batch_compact_ms=batch_compact_ms,
                c_buck=c_buck,
                m_buck=m_buck,
            )
            defer_unit_weight_cpu = cf_out.weights.detach().cpu()
            defer_telem = dict(cf_out.telemetry)

        defer_obs_features_cpu = defer_traj["obs_features"] if defer_traj is not None else None
        defer_act_mask_cpu = defer_traj["act_mask"] if defer_traj is not None else None
        defer_alive_pre_cpu = defer_traj["alive_pre"] if defer_traj is not None else None

        if use_fast_rollout:
            assert seg1_fb is not None
            prefix_out = (
                {k: pre_fb.get(k, time_dim=1, contiguous=True).detach().cpu() for k in _SEQ_KEYS}
                if (k0 > 0 and pre_fb is not None)
                else None
            )
            obs_features = {k: seg1_fb.get(k, time_dim=1, contiguous=True).detach().cpu() for k in _SEQ_KEYS}
            rollout: dict[str, Any] = {
                "B_u": u_base,
                "G": G,
                "k0": k0,
                "k0_used": int(k0),
                "event_centered_window": bool(event_centered_window),
                "compact_ms": bool(batch_compact_ms),
                "dual_mv_frac": float(dual_mv_frac),
                "dual_mv_sigma_floor": float(dual_floor),
                "dual_mv_boost_frac": float(dual_mv_boost_frac),
                "shape_bucket": shape_bucket_str,
                "dual_control_mode": str(dual_control_mode),
                "exec_noise_std": 0.0,
                "prefix": prefix_out,
                "pol_st_k0": pol_st_k0_cpu,
                "obs_features": obs_features,
                "u_raw": seg1_fb.get("u_raw", time_dim=1, contiguous=True).detach().cpu(),
                "y_taken": seg1_fb.get("y_taken", time_dim=1, contiguous=True).detach().cpu(),
                "mu_old": seg1_fb.get("mu_old", time_dim=1, contiguous=True).detach().cpu(),
                "logp_old": seg1_fb.get("logp_old", time_dim=1, contiguous=True).detach().cpu(),
                "ar1_prev_e": seg1_fb.get("ar1_prev_e", time_dim=1, contiguous=True).detach().cpu(),
                "ar1_is_reset": seg1_fb.get("ar1_is_reset", time_dim=1, contiguous=True).detach().cpu(),
                "mv_explore_mask": explore_mask_bg.detach().cpu(),
                "explore_mask": seg1_fb.get("explore_mask", time_dim=1, contiguous=True).detach().cpu(),
                "act_mask": seg1_fb.get("act_mask", time_dim=1, contiguous=True).detach().cpu(),
                "cost_t": cost_act.detach().cpu(),
                "alive_pre": alive_act.detach().cpu(),
                "tripped": trip_act.detach().cpu(),
                "quiet_mask": quiet_mask_bt.detach().cpu(),
                "outer_pi_mask": outer_pi_bm.detach().cpu(),
                "defer_unit_weight": defer_unit_weight_cpu,
                "defer_cf_window": int(eff_defer_window),
                "defer_obs_features": defer_obs_features_cpu,
                "defer_act_mask": defer_act_mask_cpu,
                "defer_alive_pre": defer_alive_pre_cpu,
                "adv": adv_ugt.reshape(bg, t_bptt).detach().cpu(),
                "r_op": r_op_ugt.reshape(bg, t_bptt).detach().cpu(),
                "r_surv": rloo_out.r_surv.reshape(bg, t_bptt).detach().cpu(),
            }
        else:
            obs_features = {k: torch.stack(v, dim=1).detach().cpu() for k, v in h_buf.items()}
            rollout = {
                "B_u": u_base,
                "G": G,
                "k0": k0,
                "k0_used": int(k0),
                "event_centered_window": bool(event_centered_window),
                "compact_ms": bool(batch_compact_ms),
                "dual_mv_frac": float(dual_mv_frac),
                "dual_mv_sigma_floor": float(dual_floor),
                "dual_mv_boost_frac": float(dual_mv_boost_frac),
                "shape_bucket": shape_bucket_str,
                "dual_control_mode": str(dual_control_mode),
                "exec_noise_std": 0.0,
                "prefix": ({k: torch.stack(v, dim=1).detach().cpu() for k, v in pre_buf.items()} if k0 > 0 else None),
                "pol_st_k0": pol_st_k0_cpu,
                "obs_features": obs_features,
                "u_raw": torch.stack(ur_l, dim=1).detach().cpu(),
                "y_taken": torch.stack(yt_l, dim=1).detach().cpu(),
                "mu_old": torch.stack(mu_l, dim=1).detach().cpu(),
                "logp_old": torch.stack(lp_l, dim=1).detach().cpu(),
                "ar1_prev_e": torch.stack(ep_l, dim=1).detach().cpu(),
                "ar1_is_reset": torch.stack(rst_l, dim=1).detach().cpu(),
                "mv_explore_mask": explore_mask_bg.detach().cpu(),
                "explore_mask": torch.stack(exm_l, dim=1).detach().cpu(),
                "act_mask": torch.stack(act_l, dim=1).detach().cpu(),
                "cost_t": cost_act.detach().cpu(),
                "alive_pre": alive_act.detach().cpu(),
                "tripped": trip_act.detach().cpu(),
                "quiet_mask": quiet_mask_bt.detach().cpu(),
                "outer_pi_mask": outer_pi_bm.detach().cpu(),
                "defer_unit_weight": defer_unit_weight_cpu,
                "defer_cf_window": int(eff_defer_window),
                "defer_obs_features": defer_obs_features_cpu,
                "defer_act_mask": defer_act_mask_cpu,
                "defer_alive_pre": defer_alive_pre_cpu,
                "adv": adv_ugt.reshape(bg, t_bptt).detach().cpu(),
                "r_op": r_op_ugt.reshape(bg, t_bptt).detach().cpu(),
                "r_surv": rloo_out.r_surv.reshape(bg, t_bptt).detach().cpu(),
            }

        sim_ticks = int(u_base * k0 + bg * (t_bptt + t_tail) + cf_sim_ticks)
        stats: dict[str, Any] = {
            "domain": str(domain),
            "family": str(family),
            "prior_mode": eff_prior_mode,
            "wired": bool(wired),
            "quiet": bool(quiet),
            "quiet_unit_frac": quiet_unit_frac,
            "k0_used": int(k0),
            "event_centered_window": bool(event_centered_window),
            "dual_control_mode": str(dual_control_mode),
            "exec_noise_std": 0.0,
            "compact_ms": bool(batch_compact_ms),
            "dual_mv_frac": float(dual_mv_frac),
            "dual_mv_sigma_floor": float(dual_floor),
            "dual_mv_boost_frac": float(dual_mv_boost_frac),
            "shape_bucket": shape_bucket_str,
            "op_cost": float(cost_act.mean().item()),
            "clean_op_cost": clean_op_cost,
            "tail_cost": (float(cost_tail.mean().item()) if cost_tail is not None else None),
            "trip_rate": float(full_trip_fork.float().mean().item()),
            "alive_frac": float(rloo_out.telemetry["alive_frac"]),
            "adv_alive_mean": adv_alive_mean,
            "adv_alive_max_abs_group_mean": max_abs_group_mean,
            "ret_grp_std": ret_grp_std,
            "tail_rank_flip_rate": float(rloo_out.telemetry["tail_rank_flip_rate"]),
            "defer_win_frac": float(defer_telem["defer_win_frac"]),
            "defer_move_win_frac": float(defer_telem["defer_move_win_frac"]),
            "defer_trip_save_frac": float(defer_telem["defer_trip_save_frac"]),
            "defer_mean_net_gain": float(defer_telem["defer_mean_net_gain"]),
            "defer_mean_weight": float(defer_telem["defer_mean_weight"]),
            "mean_std": float(std_sum_t.item()) / float(max(1, t_bptt)),
            "sim_ticks": sim_ticks,
            "t_rollout_s": time.perf_counter() - t0_roll,
        }
        return rollout, stats

    # ------------------------------------------------------------------
    # Microbatched PPO + Sigma-Decoupled `delta_box` Anchor Update
    # ------------------------------------------------------------------
    def _build_prefix_state(
        self,
        model: M6Policy,
        prefix: Optional[Mapping[str, torch.Tensor]],
        u_base: int,
        k0: int,
        chunk_t: int,
        mb: int,
        *,
        compact_ms: bool,
        use_batch_buckets: bool = True,
    ) -> Optional[Union[M6State, M7DeepState]]:
        if prefix is None or k0 <= 0:
            return None
        dev = self.device
        sts: list[Union[M6State, M7DeepState]] = []
        mb_u = max(1, min(u_base, mb))
        for b0 in range(0, u_base, mb_u):
            b1 = min(u_base, b0 + mb_u)
            st_b: Optional[Union[M6State, M7DeepState]] = None
            for t_s in range(0, k0, max(1, chunk_t)):
                t_e = min(k0, t_s + max(1, chunk_t))
                pin = tuple(prefix[k][b0:b1, t_s:t_e].to(dev) for k in _SEQ_KEYS)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    st_b = self._forward_seq_bucketed(
                        model,
                        *pin,
                        state=st_b,
                        grad_ckpt=False,
                        compact_ms=compact_ms,
                        use_batch_buckets=use_batch_buckets,
                        unpad_state=True,
                    )["state"].detach()
            assert st_b is not None
            sts.append(st_b)
        return sts[0] if len(sts) == 1 else _cat_policy_states(sts)

    @torch.no_grad()
    def _compute_anchor_targets_for_rollout(
        self,
        *,
        prefix: Optional[Mapping[str, torch.Tensor]],
        obs_feats: Mapping[str, torch.Tensor],
        quiet_mask_all: Optional[torch.Tensor],
        u_base: int,
        G: int,
        k0: int,
        T: int,
        bg: int,
        mb: int,
        use_compact: bool,
        use_b_buck: bool,
        need_sig_anc: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute `(y_anc_all, sig_anc_all)` on CPU using permanent frozen anchor on quiet plants and
        (when `anchor_active_mode=='ema'`) moving `active_anchor_model` on active plants."""
        dev = self.device

        def _eval_ref(ref_model: M6Policy) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            anc_st = self._build_prefix_state(
                ref_model, prefix, u_base, k0, T, mb, compact_ms=use_compact, use_batch_buckets=use_b_buck
            )
            ya_l: list[torch.Tensor] = []
            sa_l: list[torch.Tensor] = []
            for b0 in range(0, bg, mb):
                b1 = min(bg, b0 + mb)
                st_m = (
                    _select_policy_state(anc_st, torch.arange(b0, b1, device=dev, dtype=torch.long) // G)
                    if anc_st is not None
                    else None
                )
                hin = tuple(obs_feats[k][b0:b1].to(dev) for k in _SEQ_KEYS)
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    ao = self._forward_seq_bucketed(
                        ref_model,
                        *hin,
                        state=st_m,
                        grad_ckpt=False,
                        compact_ms=use_compact,
                        use_batch_buckets=use_b_buck,
                    )
                ya_l.append(ao["a_can"].float().cpu())
                if need_sig_anc:
                    sa_l.append(self._resolve_std(ao["log_std_phys"]).cpu())
                del st_m, hin, ao
            del anc_st
            return torch.cat(ya_l, dim=0), (torch.cat(sa_l, dim=0) if need_sig_anc else None)

        if self.active_anchor_model is None:
            return _eval_ref(self.anchor_model)

        has_quiet = (quiet_mask_all is not None) and bool(quiet_mask_all.to(dtype=torch.bool).any().item())
        all_quiet = (quiet_mask_all is not None) and bool(quiet_mask_all.to(dtype=torch.bool).all().item())
        if all_quiet:
            return _eval_ref(self.anchor_model)
        if not has_quiet:
            return _eval_ref(self.active_anchor_model)
        # Mixed quiet + active batch: permanent Step-0 frozen anchor on quiet units, moving EMA on active units!
        y_frz, s_frz = _eval_ref(self.anchor_model)
        y_act, s_act = _eval_ref(self.active_anchor_model)
        assert quiet_mask_all is not None
        qm_cpu = quiet_mask_all.to(device="cpu", dtype=torch.bool).unsqueeze(-1)
        y_out = torch.where(qm_cpu, y_frz, y_act)
        s_out = (
            torch.where(qm_cpu, s_frz, s_act)
            if (need_sig_anc and s_frz is not None and s_act is not None)
            else None
        )
        return y_out, s_out

    @torch.no_grad()
    def evaluate_anchor_loss(self, rollout: Mapping[str, Any]) -> float:
        """Evaluate exact no-grad `compute_delta_box_anchor_loss` against the active/quiet reference anchor(s)."""
        with _cuda_tf32_matmul_scope(enabled=(self.device.type == "cuda")):
            return self._evaluate_anchor_loss_impl(rollout)

    @torch.no_grad()
    def _evaluate_anchor_loss_impl(self, rollout: Mapping[str, Any]) -> float:
        cfg, dev = self.cfg, self.device
        u_base, G, k0 = int(rollout["B_u"]), int(rollout["G"]), int(rollout["k0"])
        prefix = rollout.get("prefix")
        obs_feats = rollout["obs_features"]
        bg = u_base * G
        T, C, M = int(obs_feats["cv_feat"].shape[1]), int(obs_feats["cv_feat"].shape[2]), int(obs_feats["mv_feat"].shape[2])

        dual_any = bool((obs_feats["dual_mv"] > 0.5).any().item())
        if prefix is not None and k0 > 0:
            dual_any = dual_any or bool((prefix["dual_mv"] > 0.5).any().item())
        use_compact = (
            True
            if self._is_single_slot
            else (bool(cfg.use_compact_ms) and self._supports_compact_ms_seq and (not dual_any))
        )

        c_eff, m_eff = (
            resolve_shape_bucket(C, M, buckets=DEFAULT_SHAPE_BUCKETS, compact_ms=use_compact)
            if self._use_shape_bucketing
            else (C, M)
        )
        mb = _resolve_microbatch_size(
            bg, c_eff, m_eff, compact_ms=use_compact, cfg=cfg, t_len=T, gpu_mem_gib=self._gpu_mem_gib
        )
        use_b_buck = mb >= 2

        act_all = rollout["act_mask"]
        al_all = rollout["alive_pre"]
        outer_pi_all = rollout["outer_pi_mask"]
        quiet_mask_all = rollout.get("quiet_mask")
        valid_mv_all = act_all & al_all[:, :, None]
        total_vmv = valid_mv_all.float().sum()
        if float(total_vmv.item()) <= 0.5:
            return 0.0
        vmv_denom = total_vmv.clamp_min(1.0).to(dev)

        was_train = self.model.training
        self.model.eval()
        try:
            y_anc_all, _ = self._compute_anchor_targets_for_rollout(
                prefix=prefix,
                obs_feats=obs_feats,
                quiet_mask_all=quiet_mask_all,
                u_base=u_base,
                G=G,
                k0=k0,
                T=T,
                bg=bg,
                mb=mb,
                use_compact=use_compact,
                use_b_buck=use_b_buck,
                need_sig_anc=False,
            )
            cur_st = self._build_prefix_state(
                self.model, prefix, u_base, k0, T, mb, compact_ms=use_compact, use_batch_buckets=use_b_buck
            )
            tot = 0.0
            for b0 in range(0, bg, mb):
                b1 = min(bg, b0 + mb)
                sl = slice(b0, b1)
                u_idx = torch.arange(b0, b1, device=dev, dtype=torch.long) // G
                hin = tuple(obs_feats[k][sl].to(dev) for k in _SEQ_KEYS)
                act_m = act_all[sl].to(dev)
                al = al_all[sl].to(dev)
                opi_sl = outer_pi_all[sl].to(dev)
                quiet_mask_sl = quiet_mask_all[sl].to(dev) if quiet_mask_all is not None else None
                mb_vmv = (act_m & al[:, :, None]).float().sum()
                if float(mb_vmv.item()) <= 0.5:
                    continue
                st_m = _select_policy_state(cur_st, u_idx) if cur_st is not None else None
                with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    co = self._forward_seq_bucketed(
                        self.model,
                        *hin,
                        state=st_m,
                        grad_ckpt=False,
                        compact_ms=use_compact,
                        use_batch_buckets=use_b_buck,
                    )
                l_mb = compute_delta_box_anchor_loss(
                    co["a_can"].float(),
                    y_anc_all[sl].to(dev),
                    act_m,
                    al,
                    anchor_beta=float(cfg.anchor_beta),
                    anchor_space=cfg.anchor_space,
                    outer_pi_mask=opi_sl,
                    outer_pi_mult=float(cfg.anchor_outer_pi_mult),
                    quiet_mult=float(cfg.anchor_quiet_mult),
                    quiet_thresh=float(cfg.anchor_quiet_thresh),
                    unit_quiet_mask=quiet_mask_sl,
                    box_v2_linear=float(getattr(self.m6_cfg, "box_v2_linear", BOX_V2_LINEAR)),
                    box_v2_cubic=float(getattr(self.m6_cfg, "box_v2_cubic", BOX_V2_CUBIC)),
                )
                tot += float((l_mb * (mb_vmv / vmv_denom)).item())
                del st_m, hin, co
            cur_st = None
            return float(tot)
        finally:
            if was_train:
                self.model.train()

    def step_update(
        self,
        rollout: Mapping[str, Any],
        lr_now: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run microbatched PPO + `compute_delta_box_anchor_loss` updates against frozen `anchor_model`."""
        return self.step_update_multi([rollout], lr_now=lr_now)

    def step_update_multi(
        self,
        rollouts: Sequence[Mapping[str, Any]],
        lr_now: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run exact multi-domain gradient-accumulated PPO + `delta_box` anchor updates.

        When `len(rollouts) == 1`, executes bit-identical single-rollout PPO+anchor updates.
        When `len(rollouts) > 1` (`K = grad_accum_batches`), accumulates `1/K`-scaled gradients
        across all `K` diverse rollouts sequentially (ZERO extra peak GPU VRAM!) before taking
        one unified optimizer step per PPO epoch, eliminating cross-domain step shock.
        """
        with _cuda_tf32_matmul_scope(enabled=(self.device.type == "cuda")):
            return self._step_update_multi_impl(rollouts, lr_now=lr_now)

    def _step_update_multi_impl(
        self,
        rollouts: Sequence[Mapping[str, Any]],
        lr_now: Optional[float] = None,
    ) -> dict[str, Any]:
        if not rollouts:
            raise ValueError("step_update_multi requires at least one rollout")
        cfg, dev = self.cfg, self.device
        eff_lr = float(cfg.lr) if lr_now is None else float(lr_now)
        for pg in self.optimizer.param_groups:
            pg["lr"] = eff_lr * float(pg.get("lr_mult", 1.0))

        t0 = time.perf_counter()
        k_acc = len(rollouts)
        scale = 1.0 / float(k_acc)
        need_sig_anc = float(cfg.log_std_anchor_weight) > 0.0
        defer_cf_w = float(cfg.defer_cf_weight)

        # Prepare per-rollout microbatch geometry & frozen anchor targets once (CPU cache)
        prepped: list[dict[str, Any]] = []
        mb_min = 10**9
        all_compact = True
        for rollout in rollouts:
            u_base, G, k0 = int(rollout["B_u"]), int(rollout["G"]), int(rollout["k0"])
            prefix = rollout.get("prefix")
            obs_feats = rollout["obs_features"]
            bg = u_base * G
            T = int(obs_feats["cv_feat"].shape[1])
            C = int(obs_feats["cv_feat"].shape[2])
            M = int(obs_feats["mv_feat"].shape[2])

            defer_obs_feats_raw = rollout.get("defer_obs_features")
            dual_any = bool((obs_feats["dual_mv"] > 0.5).any().item())
            if prefix is not None and k0 > 0:
                dual_any = dual_any or bool((prefix["dual_mv"] > 0.5).any().item())
            if defer_obs_feats_raw is not None:
                dual_any = dual_any or bool((defer_obs_feats_raw["dual_mv"] > 0.5).any().item())
            use_compact = (
                True
                if self._is_single_slot
                else (bool(cfg.use_compact_ms) and self._supports_compact_ms_seq and (not dual_any))
            )
            all_compact = all_compact and use_compact
            c_eff, m_eff = (
                resolve_shape_bucket(C, M, buckets=DEFAULT_SHAPE_BUCKETS, compact_ms=use_compact)
                if self._use_shape_bucketing
                else (C, M)
            )
            use_gc = _should_use_grad_ckpt(c_eff, m_eff, cfg, compact_ms=use_compact)
            mb = _resolve_microbatch_size(
                bg, c_eff, m_eff, compact_ms=use_compact, cfg=cfg, t_len=T, gpu_mem_gib=self._gpu_mem_gib
            )
            mb_min = min(mb_min, mb)
            use_b_buck = mb >= 2

            exp_all = rollout["explore_mask"]
            act_all = rollout["act_mask"]
            al_all = rollout["alive_pre"]
            outer_pi_all = rollout["outer_pi_mask"]
            quiet_mask_all = rollout.get("quiet_mask")

            valid_step_all = al_all & exp_all.any(dim=-1)
            total_vs = valid_step_all.float().sum()
            has_vs = float(total_vs.item()) > 0.5
            vs_denom = total_vs.clamp_min(1.0).to(dev)

            valid_mv_all = act_all & al_all[:, :, None]
            total_vmv = valid_mv_all.float().sum()
            has_vmv = float(total_vmv.item()) > 0.5
            vmv_denom = total_vmv.clamp_min(1.0).to(dev)

            duw_u_raw = rollout.get("defer_unit_weight")
            defer_win = 0
            defer_use_traj = False
            duw_u: Optional[torch.Tensor] = None
            duw_bg: Optional[torch.Tensor] = None
            defer_obs_feats: Optional[Mapping[str, torch.Tensor]] = None
            defer_act_all: Optional[torch.Tensor] = None
            defer_al_all: Optional[torch.Tensor] = None
            defer_active_u: Optional[torch.Tensor] = None
            has_vmv_w = False
            vmv_w_denom: Optional[torch.Tensor] = None
            if defer_cf_w > 0.0 and duw_u_raw is not None:
                duw_u_cand = duw_u_raw.detach().to(device="cpu", dtype=torch.float32).reshape(u_base)
                defer_win_cand = min(T, int(rollout.get("defer_cf_window", cfg.defer_cf_window)))
                if defer_win_cand > 0 and bool((duw_u_cand > 0.0).any().item()):
                    duw_u = duw_u_cand
                    if defer_win_cand == 1:
                        # Exact single-tick common decision point s_0: all G siblings share bit-identical
                        # s_0 at t=0, so slicing y_cur[:, :1] needs ZERO extra forward pass and NEVER
                        # touches any divergent stochastic state s_{g, t} (t >= 1).
                        defer_win = 1
                        defer_use_traj = False
                        duw_bg = duw_u.repeat_interleave(G)
                        valid_mv_w_all = act_all[:, :1] & al_all[:, :1, None]
                        total_vmv_w = valid_mv_w_all.float().sum()
                        has_vmv_w = float(total_vmv_w.item()) > 0.5
                        vmv_w_denom = total_vmv_w.clamp_min(1.0).to(dev)
                    else:
                        # W > 1: NEVER apply restraint loss to divergent stochastic states s_{g, t} (t >= 1).
                        # Evaluate strictly on det_defer's own recorded [0, W) trajectory for active units only.
                        defer_obs_feats = defer_obs_feats_raw
                        defer_act_all = rollout.get("defer_act_mask")
                        defer_al_all = rollout.get("defer_alive_pre")
                        if defer_obs_feats is None or defer_act_all is None or defer_al_all is None:
                            raise ValueError(
                                f"defer_cf_window={defer_win_cand} > 1 requires det_defer's recorded [0, W) "
                                "trajectory ('defer_obs_features', 'defer_act_mask', 'defer_alive_pre') to "
                                "prevent off-state supervision on divergent stochastic rollout states."
                            )
                        defer_win = min(defer_win_cand, int(defer_obs_feats["cv_feat"].shape[1]))
                        defer_use_traj = True
                        defer_active_u = torch.nonzero(duw_u > 0.0, as_tuple=False).reshape(-1)
                        valid_mv_w_all = defer_act_all[:, :defer_win] & defer_al_all[:, :defer_win, None]
                        total_vmv_w = valid_mv_w_all.float().sum()
                        has_vmv_w = (
                            defer_win > 0
                            and float(total_vmv_w.item()) > 0.5
                            and int(defer_active_u.numel()) > 0
                        )
                        vmv_w_denom = total_vmv_w.clamp_min(1.0).to(dev)

            y_anc_all, sig_anc_all = self._compute_anchor_targets_for_rollout(
                prefix=prefix,
                obs_feats=obs_feats,
                quiet_mask_all=quiet_mask_all,
                u_base=u_base,
                G=G,
                k0=k0,
                T=T,
                bg=bg,
                mb=mb,
                use_compact=use_compact,
                use_b_buck=use_b_buck,
                need_sig_anc=need_sig_anc,
            )

            prepped.append(
                {
                    "rollout": rollout,
                    "u_base": u_base,
                    "G": G,
                    "k0": k0,
                    "prefix": prefix,
                    "pol_st_k0": rollout.get("pol_st_k0"),
                    "obs_feats": obs_feats,
                    "bg": bg,
                    "T": T,
                    "use_compact": use_compact,
                    "use_gc": use_gc,
                    "mb": mb,
                    "use_b_buck": use_b_buck,
                    "exp_all": exp_all,
                    "act_all": act_all,
                    "al_all": al_all,
                    "valid_step_all": valid_step_all,
                    "valid_mv_all": valid_mv_all,
                    "outer_pi_all": outer_pi_all,
                    "quiet_mask_all": quiet_mask_all,
                    "has_vs": has_vs,
                    "vs_denom": vs_denom,
                    "has_vmv": has_vmv,
                    "vmv_denom": vmv_denom,
                    "defer_win": defer_win,
                    "defer_use_traj": defer_use_traj,
                    "duw_u": duw_u,
                    "duw_bg": duw_bg,
                    "defer_obs_feats": defer_obs_feats,
                    "defer_act_all": defer_act_all,
                    "defer_al_all": defer_al_all,
                    "defer_active_u": defer_active_u,
                    "has_vmv_w": has_vmv_w,
                    "vmv_w_denom": vmv_w_denom,
                    "y_anc_all": y_anc_all,
                    "sig_anc_all": sig_anc_all,
                }
            )

        self.model.train()
        n_ep = max(1, int(cfg.ppo_epochs))
        target_kl = float(cfg.target_kl)
        ppo_a = anc_a = anc_quiet_a = anc_active_a = defer_a = clip_a = kl_a = ent_a = tot_a = gn_a = mu_abs_max = 0.0
        anchor_loss_ep0 = 0.0
        kl_early_stop = 0
        kl_abort_val = 0.0
        n_ep_ran = 0
        did_opt_step = False

        for ep in range(n_ep):
            self.optimizer.zero_grad(set_to_none=True)
            any_g = False
            aborted_ep = False
            ep_ppo_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_anc_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_defer_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_clip_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_kl_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_ent_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_tot_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_anc_q_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_anc_q_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_anc_a_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_anc_a_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)
            ep_mu_max_t = torch.zeros((), device=dev, dtype=torch.float32)

            for pr in prepped:
                rollout = pr["rollout"]
                u_base, G, k0 = pr["u_base"], pr["G"], pr["k0"]
                prefix, pol_st_k0_cpu, obs_feats, bg, T = (
                    pr["prefix"],
                    pr["pol_st_k0"],
                    pr["obs_feats"],
                    pr["bg"],
                    pr["T"],
                )
                use_compact, use_gc, mb, use_b_buck = pr["use_compact"], pr["use_gc"], pr["mb"], pr["use_b_buck"]
                exp_all, act_all, al_all, valid_step_all, valid_mv_all, outer_pi_all, quiet_mask_all = (
                    pr["exp_all"],
                    pr["act_all"],
                    pr["al_all"],
                    pr["valid_step_all"],
                    pr["valid_mv_all"],
                    pr["outer_pi_all"],
                    pr["quiet_mask_all"],
                )
                has_vs, vs_denom, has_vmv, vmv_denom = pr["has_vs"], pr["vs_denom"], pr["has_vmv"], pr["vmv_denom"]
                defer_win, defer_use_traj, duw_u, duw_bg, has_vmv_w, vmv_w_denom = (
                    pr["defer_win"],
                    pr["defer_use_traj"],
                    pr["duw_u"],
                    pr["duw_bg"],
                    pr["has_vmv_w"],
                    pr["vmv_w_denom"],
                )
                defer_obs_feats, defer_act_all, defer_al_all, defer_active_u = (
                    pr["defer_obs_feats"],
                    pr["defer_act_all"],
                    pr["defer_al_all"],
                    pr["defer_active_u"],
                )
                y_anc_all, sig_anc_all = pr["y_anc_all"], pr["sig_anc_all"]

                with torch.no_grad():
                    if ep == 0 and k0 > 0 and pol_st_k0_cpu is not None:
                        st_k0 = _move_policy_state_to_device(pol_st_k0_cpu, dev)
                    else:
                        st_k0 = self._build_prefix_state(
                            self.model, prefix, u_base, k0, T, mb, compact_ms=use_compact, use_batch_buckets=use_b_buck
                        )

                for b0 in range(0, bg, mb):
                    b1 = min(bg, b0 + mb)
                    sl = slice(b0, b1)
                    mb_has_vs = has_vs and bool(valid_step_all[sl].any().item())
                    mb_vmv_cnt = float(valid_mv_all[sl].float().sum().item()) if has_vmv else 0.0
                    mb_has_vmv = mb_vmv_cnt > 0.5
                    mb_has_vmv_w = (
                        has_vmv_w
                        and (not defer_use_traj)
                        and defer_win == 1
                        and duw_bg is not None
                        and vmv_w_denom is not None
                        and bool(valid_mv_all[sl, :1].any().item())
                    )

                    st_m = (
                        _select_policy_state(st_k0, torch.arange(b0, b1, device=dev, dtype=torch.long) // G)
                        if st_k0 is not None
                        else None
                    )
                    hin = tuple(obs_feats[k][sl].to(dev, non_blocking=True) for k in _SEQ_KEYS)
                    u_r = rollout["u_raw"][sl].to(dev, non_blocking=True)
                    lp_o = rollout["logp_old"][sl].to(dev, non_blocking=True)
                    rst_seq = rollout["ar1_is_reset"][sl].to(dev, non_blocking=True)
                    exp_m = exp_all[sl].to(dev, non_blocking=True)
                    mv_exp_raw = rollout.get("mv_explore_mask")
                    mv_exp_m = (
                        mv_exp_raw[sl].to(dev, non_blocking=True)
                        if mv_exp_raw is not None
                        else exp_m.any(dim=1)
                    )
                    act_m = act_all[sl].to(dev, non_blocking=True)
                    al = al_all[sl].to(dev, non_blocking=True)
                    adv = rollout["adv"][sl].to(dev, non_blocking=True)
                    y_anc = y_anc_all[sl].to(dev, non_blocking=True)
                    opi_sl = outer_pi_all[sl].to(dev, non_blocking=True)
                    quiet_mask_sl = (
                        quiet_mask_all[sl].to(dev, non_blocking=True)
                        if quiet_mask_all is not None
                        else None
                    )

                    with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        out = self._forward_seq_bucketed(
                            self.model,
                            *hin,
                            state=st_m,
                            grad_ckpt=use_gc,
                            compact_ms=use_compact,
                            use_batch_buckets=use_b_buck,
                        )
                    mu = out["mu_phys"].float()
                    sig, sig_base, _ = self._resolve_effective_std(
                        out["log_std_phys"],
                        dual_mv=hin[6],
                        mv_mask=hin[4],
                        quiet_mask=quiet_mask_sl,
                    )
                    y_cur = out["a_can"].float()
                    if mu.numel() > 0:
                        ep_mu_max_t = torch.maximum(ep_mu_max_t, mu.detach().abs().amax())

                    vs_b = al & exp_m.any(dim=-1)
                    vs = vs_b.float()
                    lp_mv = ar1_sequence_gaussian_log_prob(
                        u_r,
                        mu,
                        sig,
                        rho=float(cfg.ar1_rho),
                        is_reset=rst_seq,
                        mask=mv_exp_m,
                        reduce_mv=False,
                    )
                    exp_f = exp_m.float()
                    lp_n = (lp_mv * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)
                    log_ratio = (lp_n - lp_o).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    ce = float(cfg.ppo_clip)

                    if mb_has_vs:
                        surr1 = ratio * adv
                        surr2 = ratio.clamp(1.0 - ce, 1.0 + ce) * adv
                        l_ppo = -(torch.minimum(surr1, surr2) * vs).sum() / vs_denom
                        with torch.no_grad():
                            mb_clip = (((ratio - 1.0).abs() > ce).float() * vs).sum() / vs_denom
                            mb_kl = (((ratio - 1.0) - log_ratio).clamp_min(0.0) * vs).sum() / vs_denom
                    else:
                        l_ppo = (mu * 0.0).sum()
                        mb_clip = torch.zeros((), device=dev, dtype=torch.float32)
                        mb_kl = torch.zeros((), device=dev, dtype=torch.float32)

                    ep_kl_t = ep_kl_t + mb_kl.detach() * scale

                    if mb_has_vmv:
                        mb_vmv = (act_m & al[:, :, None]).float().sum()
                        w_anc = mb_vmv / vmv_denom
                        l_anc_raw, anc_bd = compute_delta_box_anchor_loss_with_breakdown(
                            y_cur,
                            y_anc,
                            act_m,
                            al,
                            anchor_beta=float(cfg.anchor_beta),
                            anchor_space=cfg.anchor_space,
                            outer_pi_mask=opi_sl,
                            outer_pi_mult=float(cfg.anchor_outer_pi_mult),
                            quiet_mult=float(cfg.anchor_quiet_mult),
                            quiet_thresh=float(cfg.anchor_quiet_thresh),
                            unit_quiet_mask=quiet_mask_sl,
                            box_v2_linear=float(getattr(self.m6_cfg, "box_v2_linear", BOX_V2_LINEAR)),
                            box_v2_cubic=float(getattr(self.m6_cfg, "box_v2_cubic", BOX_V2_CUBIC)),
                            return_tensors=True,
                        )
                        l_anc = l_anc_raw * w_anc
                        ep_anc_q_sum_t = ep_anc_q_sum_t + anc_bd["quiet_sum_t"]
                        ep_anc_q_cnt_t = ep_anc_q_cnt_t + anc_bd["quiet_count_t"]
                        ep_anc_a_sum_t = ep_anc_a_sum_t + anc_bd["active_sum_t"]
                        ep_anc_a_cnt_t = ep_anc_a_cnt_t + anc_bd["active_count_t"]
                        if need_sig_anc and sig_anc_all is not None:
                            l_sanc = compute_log_std_anchor_loss(
                                sig_base, sig_anc_all[sl].to(dev, non_blocking=True), act_m, al
                            ) * w_anc
                        else:
                            l_sanc = torch.zeros((), device=dev, dtype=torch.float32)
                        if float(cfg.ent_coef) > 0.0:
                            ent_elem = 0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sig.clamp_min(1e-6))
                            l_ent = (ent_elem * (act_m & al[:, :, None]).float()).sum() / vmv_denom
                        else:
                            l_ent = torch.zeros((), device=dev, dtype=torch.float32)
                    else:
                        l_anc = (y_cur * 0.0).sum()
                        l_sanc = torch.zeros((), device=dev, dtype=torch.float32)
                        l_ent = torch.zeros((), device=dev, dtype=torch.float32)

                    if mb_has_vmv_w:
                        assert duw_bg is not None and vmv_w_denom is not None
                        mb_vmv_w = (act_m[:, :1] & al[:, :1, None]).float().sum()
                        duw_sl = duw_bg[sl].to(dev, non_blocking=True)
                        l_defer = compute_defer_restraint_loss(
                            y_cur, act_m, al, duw_sl, 1, beta=0.05
                        ) * (mb_vmv_w / vmv_w_denom)
                    else:
                        l_defer = torch.zeros((), device=dev, dtype=torch.float32)

                    loss_mb = (
                        l_ppo
                        + float(cfg.anchor_weight) * l_anc
                        + defer_cf_w * l_defer
                        + float(cfg.log_std_anchor_weight) * l_sanc
                        - float(cfg.ent_coef) * l_ent
                    )
                    if loss_mb.requires_grad and (mb_has_vs or mb_has_vmv):
                        (loss_mb * scale if k_acc > 1 else loss_mb).backward()
                        any_g = True

                    ep_ppo_t = ep_ppo_t + l_ppo.detach() * scale
                    ep_anc_t = ep_anc_t + l_anc.detach() * scale
                    ep_defer_t = ep_defer_t + l_defer.detach() * scale
                    ep_clip_t = ep_clip_t + mb_clip.detach() * scale
                    ep_ent_t = ep_ent_t + l_ent.detach() * scale
                    ep_tot_t = ep_tot_t + loss_mb.detach() * scale
                    del st_m, hin, out, mu, sig, sig_base, y_cur, lp_mv, lp_n, log_ratio, ratio, l_ppo, l_anc, l_sanc, l_ent, l_defer, loss_mb

                # Check target_kl ONCE per rollout slot instead of every microbatch (eliminates per-mb GPU sync!)
                if target_kl > 0.0:
                    cur_kl_val = float(ep_kl_t.item())
                    if cur_kl_val > target_kl:
                        st_k0 = None
                        kl_early_stop = 1
                        kl_abort_val = cur_kl_val
                        aborted_ep = True
                        break

                if (
                    has_vmv_w
                    and defer_use_traj
                    and defer_win > 1
                    and duw_u is not None
                    and defer_obs_feats is not None
                    and defer_act_all is not None
                    and defer_al_all is not None
                    and defer_active_u is not None
                    and vmv_w_denom is not None
                ):
                    n_act = int(defer_active_u.numel())
                    mb_def = max(1, min(n_act, mb))
                    for d0 in range(0, n_act, mb_def):
                        d1 = min(n_act, d0 + mb_def)
                        u_idx_cpu = defer_active_u[d0:d1]
                        d_act_cpu = defer_act_all.index_select(0, u_idx_cpu.to(defer_act_all.device))[:, :defer_win]
                        d_al_cpu = defer_al_all.index_select(0, u_idx_cpu.to(defer_al_all.device))[:, :defer_win]
                        if not bool((d_act_cpu & d_al_cpu[:, :, None]).any().item()):
                            continue
                        d_act = d_act_cpu.to(dev, non_blocking=True)
                        d_al = d_al_cpu.to(dev, non_blocking=True)
                        mb_vmv_w = (d_act & d_al[:, :, None]).float().sum()
                        st_d = (
                            _select_policy_state(st_k0, u_idx_cpu.to(dev))
                            if st_k0 is not None
                            else None
                        )
                        din = tuple(
                            defer_obs_feats[k].index_select(0, u_idx_cpu.to(defer_obs_feats[k].device))[
                                :, :defer_win
                            ].to(dev, non_blocking=True)
                            for k in _SEQ_KEYS
                        )
                        d_w = duw_u.index_select(0, u_idx_cpu).to(dev, non_blocking=True)
                        with torch.amp.autocast(self.ac_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                            out_d = self._forward_seq_bucketed(
                                self.model,
                                *din,
                                state=st_d,
                                grad_ckpt=use_gc,
                                compact_ms=use_compact,
                                use_batch_buckets=use_b_buck,
                            )
                        y_def = out_d["a_can"].float()
                        l_def_mb = compute_defer_restraint_loss(
                            y_def, d_act, d_al, d_w, defer_win, beta=0.05
                        ) * (mb_vmv_w / vmv_w_denom)
                        loss_d = defer_cf_w * l_def_mb
                        if loss_d.requires_grad:
                            (loss_d * scale if k_acc > 1 else loss_d).backward()
                            any_g = True
                        ep_defer_t = ep_defer_t + l_def_mb.detach() * scale
                        ep_tot_t = ep_tot_t + loss_d.detach() * scale
                        del st_d, din, out_d, y_def, l_def_mb, loss_d

                st_k0 = None

            if aborted_ep:
                self.optimizer.zero_grad(set_to_none=True)
                break

            (
                ep_ppo,
                ep_anc,
                ep_defer,
                ep_clip,
                ep_kl,
                ep_ent,
                ep_tot,
                ep_anc_q_sum,
                ep_anc_q_cnt,
                ep_anc_a_sum,
                ep_anc_a_cnt,
                ep_mu_max,
            ) = torch.stack(
                (
                    ep_ppo_t,
                    ep_anc_t,
                    ep_defer_t,
                    ep_clip_t,
                    ep_kl_t,
                    ep_ent_t,
                    ep_tot_t,
                    ep_anc_q_sum_t,
                    ep_anc_q_cnt_t,
                    ep_anc_a_sum_t,
                    ep_anc_a_cnt_t,
                    ep_mu_max_t,
                )
            ).tolist()
            mu_abs_max = max(mu_abs_max, float(ep_mu_max))

            if ep == 0:
                anchor_loss_ep0 = ep_anc

            gn = 0.0
            if any_g:
                gn = _clip_m6_grads(self.optimizer, float(cfg.grad_clip))
                if math.isfinite(gn) and gn > 0.0 and math.isfinite(ep_tot):
                    if isinstance(self.optimizer, MuonAdamW):
                        self.optimizer.step(skip_finite_check=True)
                    else:
                        self.optimizer.step()
                    did_opt_step = True
            self.optimizer.zero_grad(set_to_none=True)

            ppo_a += ep_ppo
            anc_a += ep_anc
            anc_quiet_a += (ep_anc_q_sum / ep_anc_q_cnt) if ep_anc_q_cnt > 0.5 else 0.0
            anc_active_a += (ep_anc_a_sum / ep_anc_a_cnt) if ep_anc_a_cnt > 0.5 else 0.0
            defer_a += ep_defer
            clip_a += ep_clip
            kl_a += ep_kl
            ent_a += ep_ent
            tot_a += ep_tot
            gn_a += gn
            n_ep_ran += 1

        if did_opt_step:
            self._sync_rollout_bf16_model()
        _update_ema(self.ema_policy, self.model, float(cfg.ema_tau))
        if self.active_anchor_model is not None:
            self._anchor_ema_steps_since_refresh += 1
            if self._anchor_ema_steps_since_refresh >= int(cfg.anchor_ema_refresh_steps):
                self._refresh_active_anchor_from_ema()
                self._anchor_ema_steps_since_refresh = 0
                self._anchor_ema_refresh_count += 1
        d = float(max(1, n_ep_ran))
        approx_kl_out = max(kl_a / d, kl_abort_val) if kl_early_stop else (kl_a / d)
        return {
            "loss_total": tot_a / d,
            "ppo_loss": ppo_a / d,
            "loss_ppo": ppo_a / d,
            "clip_frac": clip_a / d,
            "approx_kl": approx_kl_out,
            "kl_ema": approx_kl_out,
            "kl_early_stop": int(kl_early_stop),
            "ppo_epochs_ran": int(n_ep_ran),
            "microbatch_size": int(mb_min),
            "grad_accum_batches": int(k_acc),
            "anchor_space": str(cfg.anchor_space),
            "anchor_active_mode": str(cfg.anchor_active_mode),
            "anchor_ema_refreshes": int(self._anchor_ema_refresh_count),
            "anchor_loss": anc_a / d,
            "anchor_loss_ep0": float(anchor_loss_ep0),
            "anchor_loss_quiet": anc_quiet_a / d,
            "anchor_loss_active": anc_active_a / d,
            "defer_loss": defer_a / d,
            "entropy": ent_a / d,
            "grad_norm": gn_a / d,
            "mu_abs_max": float(mu_abs_max),
            "compact_ms": bool(all_compact),
            "t_update_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------
    # Single Training Step, Pure-DEV Eval, Checkpointing & Full Loop
    # ------------------------------------------------------------------
    def _sample_and_build_batch(
        self,
        step_idx: int,
        *,
        prefetcher: Optional[SearchBatchPrefetcher] = None,
    ) -> tuple[ProcessBatch, SimState, dict[str, Any]]:
        cfg, dev = self.cfg, self.device
        if _is_dual_control_step(step_idx, cfg, custom_env_pipeline=self._custom_env_pipeline):
            return build_dual_control_blind_batch(step_idx, cfg, device=dev)
        if _is_continuous_handover_step(step_idx, cfg, custom_env_pipeline=self._custom_env_pipeline):
            return _build_continuous_handover_batch(step_idx, cfg, device=dev)

        tkt = self.ticket_sampler(step_idx, cfg)
        assert_train_seed_in_band(tkt.env_seed, context="ticket.env_seed")
        assert_train_seed_in_band(tkt.wo_seed, context="ticket.wo_seed")
        k0 = int(tkt.prehistory_steps)
        ctrl_steps = int(cfg.t_bptt) + int(cfg.t_tail)
        total_steps, want_ev_window = _resolve_ticket_build_steps(step_idx, tkt, cfg)
        tkt_b = SearchTicket(**{**asdict(tkt), "prehistory_steps": 0})
        batch, state, _ = (
            prefetcher.get(tkt_b, device=dev, steps=total_steps)
            if (prefetcher is not None and self.batch_builder is build_batch_for_search_ticket)
            else self.batch_builder(tkt_b, steps=total_steps, device=dev)
        )
        k0_used = k0
        event_centered_window = False
        event_centered_target_tick: Optional[int] = None
        if want_ev_window:
            ev_win_seed = int(_mix_hash(int(cfg.seed) + 131_000, int(step_idx), "m6_rloov2_ev_win_k0") & 0x7FFFFFFF)
            k0_used, event_centered_window, event_centered_target_tick = select_event_centered_prefix(
                batch,
                t_bptt=int(cfg.t_bptt),
                t_tail=int(cfg.t_tail),
                total_sim_steps=total_steps,
                fallback_k0=k0,
                seed=ev_win_seed,
            )
        ev_stats = {"n_early": 0, "n_late": 0, "n_calm": 0}
        if (
            float(cfg.event_timing_aug_prob) > 0.0
            and str(tkt.domain) == "hflash_linear"
            and (not bool(tkt.quiet))
        ):
            aug_seed = int(_mix_hash(int(cfg.seed) + 127_000, int(step_idx), "m6_rloov2_evtime") & 0x7FFFFFFF)
            ev_stats = apply_event_timing_augmentation(
                batch,
                pre_steps=k0_used,
                t_ctrl=int(cfg.t_bptt),
                calm_horizon=ctrl_steps,
                prob=float(cfg.event_timing_aug_prob),
                seed=aug_seed,
                quiet=bool(tkt.quiet),
            )
        eff_pre_mode_batch = (
            ("quiet_calm" if bool(tkt.quiet) else ("none" if int(k0_used) <= 0 else "warm_natural"))
            if cfg.effective_warm_history_mode == "natural_rich"
            else "auto"
        )
        return batch, state, {
            "domain": str(tkt.domain),
            "family": str(tkt.family),
            "prior_mode": str(tkt.prior_mode),
            "prehistory_steps": int(k0_used),
            "k0_used": int(k0_used),
            "event_centered_window": bool(event_centered_window),
            "event_centered_target_tick": event_centered_target_tick,
            "prehistory_mode": eff_pre_mode_batch,
            "quiet": bool(tkt.quiet),
            "unit_quiet_mask": None,
            "wired": bool(tkt.use_work_order),
            "env_seed": int(tkt.env_seed),
            "exec_noise_std": 0.0,
            "dual_control_mode": "none",
            "event_timing_aug": ev_stats,
        }

    def train_step(
        self,
        step: int,
        *,
        prefetcher: Optional[SearchBatchPrefetcher] = None,
    ) -> dict[str, Any]:
        """Run one full pure black-box `CRN-RLOO v2` step (K rollouts -> unified PPO+anchor update)."""
        cfg = self.cfg
        step_i = int(step) - 1
        k_acc = max(1, int(cfg.grad_accum_batches))
        ts0 = time.perf_counter()

        # Linear warmup -> cosine decay schedule
        if int(cfg.lr_warmup_steps) > 0 and int(step) <= int(cfg.lr_warmup_steps):
            lr_now = float(cfg.lr) * float(step) / float(cfg.lr_warmup_steps)
        else:
            lr_now = _cosine_lr(
                max(0, step_i - int(cfg.lr_warmup_steps)),
                max(1, int(cfg.steps) - int(cfg.lr_warmup_steps)),
                float(cfg.lr),
                float(cfg.lr_min_ratio),
                0.0,
            )

        rollouts: list[dict[str, Any]] = []
        rstats_list: list[dict[str, Any]] = []
        t_env_s = 0.0
        t_rollout_s = 0.0
        step_sim_ticks = 0

        for sub_i in range(k_acc):
            self._check_preempt()
            draw_idx = step_i * k_acc + sub_i
            t_e0 = time.perf_counter()
            batch, state, bmeta = self._sample_and_build_batch(draw_idx, prefetcher=prefetcher)
            t_env_s += time.perf_counter() - t_e0
            self._check_preempt()

            rollout, rstats = self._rollout_crn_group(
                batch,
                state,
                step_idx=draw_idx,
                prehistory_steps=int(bmeta["prehistory_steps"]),
                prehistory_mode=str(bmeta.get("prehistory_mode", "auto")),  # type: ignore[arg-type]
                prior_mode=str(bmeta["prior_mode"]),
                quiet=bool(bmeta["quiet"]),
                unit_quiet_mask=bmeta.get("unit_quiet_mask"),
                dual_control_mode=str(bmeta.get("dual_control_mode", "none")),
                domain=str(bmeta["domain"]),
                family=str(bmeta["family"]),
                env_seed=int(bmeta["env_seed"]),
                wired=bool(bmeta["wired"]),
                event_centered_window=bool(bmeta.get("event_centered_window", False)),
            )
            step_sim_ticks += int(rstats["sim_ticks"])
            t_rollout_s += float(rstats["t_rollout_s"])
            rollouts.append(rollout)
            rstats_list.append(rstats)

        self._check_preempt()
        self.cum_sim_ticks += step_sim_ticks
        ustats = self.step_update(rollouts[0], lr_now=lr_now) if k_acc == 1 else self.step_update_multi(rollouts, lr_now=lr_now)

        def _mean_r(key: str) -> float:
            vals = [float(rs[key]) for rs in rstats_list if rs.get(key) is not None]
            return (sum(vals) / float(len(vals))) if vals else 0.0

        tail_vals = [float(rs["tail_cost"]) for rs in rstats_list if rs.get("tail_cost") is not None]
        tail_cost_agg: Optional[float] = (sum(tail_vals) / float(len(tail_vals))) if tail_vals else None
        r0 = rstats_list[0]
        dom_s = str(r0["domain"]) if k_acc == 1 else f"multi({k_acc})"
        fam_s = (
            str(r0["family"])
            if k_acc == 1
            else "+".join(f"{rs['domain'].removeprefix('hflash_')}:{rs['family']}" for rs in rstats_list)
        )
        pm_s = str(r0["prior_mode"]) if k_acc == 1 else "+".join(str(rs["prior_mode"]) for rs in rstats_list)
        sb_s = str(r0["shape_bucket"]) if k_acc == 1 else "+".join(str(rs["shape_bucket"]) for rs in rstats_list)

        step_s = max(1e-6, time.perf_counter() - ts0)
        ticks_per_s = float(step_sim_ticks) / step_s
        row: dict[str, Any] = {
            "step": int(step),
            "iter": int(step),
            "phase": "phase2",
            "phase2_algo": "rloo_v2",
            "elapsed_s": round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2),
            "ts": round(time.time(), 3),
            "step_s": round(step_s, 4),
            "t_row": round(step_s, 4),
            "ticks_per_s": round(ticks_per_s, 2),
            "step_timers": {
                "t_env_s": round(t_env_s, 4),
                "t_rollout_s": round(t_rollout_s, 4),
                "t_update_s": round(float(ustats["t_update_s"]), 4),
                "t_eval_s": 0.0,
            },
            "op_cost": _mean_r("op_cost"),
            "clean_op_cost": _mean_r("clean_op_cost"),
            "tail_cost": tail_cost_agg,
            "trip_rate": _mean_r("trip_rate"),
            "alive_frac": _mean_r("alive_frac"),
            "adv_alive_mean": _mean_r("adv_alive_mean"),
            "adv_alive_max_abs_group_mean": max(float(rs["adv_alive_max_abs_group_mean"]) for rs in rstats_list),
            "ret_grp_std": _mean_r("ret_grp_std"),
            "tail_rank_flip_rate": _mean_r("tail_rank_flip_rate"),
            "loss_total": ustats["loss_total"],
            "ppo_loss": ustats["ppo_loss"],
            "loss_ppo": ustats["loss_ppo"],
            "clip_frac": ustats["clip_frac"],
            "approx_kl": ustats["approx_kl"],
            "kl_ema": ustats["kl_ema"],
            "kl_early_stop": int(ustats["kl_early_stop"]),
            "ppo_epochs_ran": int(ustats["ppo_epochs_ran"]),
            "microbatch_size": int(ustats["microbatch_size"]),
            "grad_accum_batches": int(k_acc),
            "anchor_space": str(cfg.anchor_space),
            "anchor_active_mode": str(cfg.anchor_active_mode),
            "anchor_ema_refreshes": int(ustats["anchor_ema_refreshes"]),
            "anchor_loss": ustats["anchor_loss"],
            "anchor_loss_ep0": ustats["anchor_loss_ep0"],
            "anchor_loss_quiet": ustats["anchor_loss_quiet"],
            "anchor_loss_active": ustats["anchor_loss_active"],
            "defer_win_frac": _mean_r("defer_win_frac"),
            "defer_move_win_frac": _mean_r("defer_move_win_frac"),
            "defer_trip_save_frac": _mean_r("defer_trip_save_frac"),
            "defer_mean_net_gain": _mean_r("defer_mean_net_gain"),
            "defer_mean_weight": _mean_r("defer_mean_weight"),
            "defer_loss": ustats["defer_loss"],
            "grad_norm": ustats["grad_norm"],
            "mu_abs_max": ustats["mu_abs_max"],
            "mean_std": _mean_r("mean_std"),
            "cum_sim_ticks": int(self.cum_sim_ticks),
            "lr": float(lr_now),
            "domain": dom_s,
            "family": fam_s,
            "prior_mode": pm_s,
            "wired": bool(any(bool(rs["wired"]) for rs in rstats_list)),
            "quiet": bool(all(bool(rs["quiet"]) for rs in rstats_list)),
            "quiet_unit_frac": _mean_r("quiet_unit_frac"),
            "k0_used": (int(r0["k0_used"]) if k_acc == 1 else round(_mean_r("k0_used"), 2)),
            "event_centered_window": bool(any(bool(rs.get("event_centered_window", False)) for rs in rstats_list)),
            "event_centered_window_frac": _mean_r("event_centered_window"),
            "dual_control_mode": str(r0["dual_control_mode"]) if k_acc == 1 else "+".join(str(rs["dual_control_mode"]) for rs in rstats_list),
            "exec_noise_std": 0.0,
            "arch": self.policy_arch,
            "compact_ms": bool(ustats["compact_ms"]),
            "dual_mv_frac": _mean_r("dual_mv_frac"),
            "dual_mv_sigma_floor": float(cfg.dual_mv_sigma_floor),
            "dual_mv_boost_frac": _mean_r("dual_mv_boost_frac"),
            "shape_bucket": sb_s,
            "shape_bucketing": bool(self._use_shape_bucketing),
            "cuda_graph_rollout": bool(self._use_cuda_graph_stepper),
            "compile_model": bool(self._use_compile),
            "group_size": int(cfg.group_size),
            "t_bptt": int(cfg.t_bptt),
            "t_tail": int(cfg.t_tail),
        }
        return row

    def run_eval(self, completed_step: int, *, full_720: bool) -> tuple[dict[str, Any], float]:
        cfg = self.cfg
        mode_e: Literal["screen", "full_720"] = "full_720" if full_720 else "screen"
        steps_e = 720 if full_720 else 384
        n_scale_e = 1.0 if full_720 else 0.5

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
        full_rep = res.pop("report", None)
        split_sum = res.pop("hold_window_split", None)
        split_line = (
            format_hold_window_split_line(split_sum, prefix=f"[m6 step {completed_step}] ")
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
                            "step": int(completed_step),
                            "dev_eval": res,
                            "hold_window_split": split_sum,
                            "report": full_rep,
                        }),
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n",
                )
            if eff > self.best_full720_score:
                self.best_full720_score, self.best_full720_step = eff, int(completed_step)
                meta = {"eval_mode": "full_720", "bench_score": eff, "phase": "phase2", "algo": "rloo_v2"}
                save_rloo_v2_deploy_checkpoint(self.ema_policy, self.best_full720_ckpt_path, checkpoint_step=completed_step, meta=meta)
                save_rloo_v2_deploy_checkpoint(self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
                write_text_atomic(
                    self.best_full720_eval_path,
                    json.dumps(
                        _clean_metric_json({
                            "step": int(completed_step),
                            "mode": "full_720",
                            "eval_mode": "full_720",
                            "bench_score": bs,
                            "safe_pct": res["safe_pct"],
                            "mean_loss": res["mean_loss"],
                            "mean_in_band_pct": res["mean_in_band_pct"],
                            "unit_scored_losses": res.get("unit_scored_losses"),
                            "dev_eval": res,
                            "hold_window_split": split_sum,
                        }),
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n",
                )
            print(
                f"[m6 dev-full720 @ step {completed_step}] score={bs_s}/100 "
                f"safe={res['safe_pct']:.1f}% (loss={res['mean_loss']:.3f}, ib={res['mean_in_band_pct']:.1f}%)",
                flush=True,
            )
            if split_line:
                print(split_line, flush=True)
        else:
            if eff > self.best_screen_score:
                self.best_screen_score, self.best_screen_step = eff, int(completed_step)
                if self.best_full720_step < 0:
                    save_rloo_v2_deploy_checkpoint(
                        self.ema_policy,
                        self.best_actor_ckpt_path,
                        checkpoint_step=completed_step,
                        meta={"eval_mode": "screen", "bench_score": eff, "phase": "phase2", "algo": "rloo_v2"},
                    )
            print(
                f"[m6 dev-screen @ step {completed_step}] score={bs_s}/100 "
                f"safe={res['safe_pct']:.1f}% (loss={res['mean_loss']:.3f})",
                flush=True,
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
            fh.flush()
        return ev_row, t_eval_s

    def _write_config_json(self) -> None:
        doc: dict[str, Any] = {
            "trainer": "m6_rloo_v2",
            "stage": "phase2",
            "phase2_algo": "rloo",
            "rl_mode": "rloo",
            "arch": self.policy_arch,
            "model_name": self.model_display_name,
            "params": int(self.n_params),
            "size": str(self.m6_cfg.size),
            "seed": int(self.cfg.seed),
            "planned_total_steps": int(self.cfg.steps),
            "iters": int(self.cfg.steps),
            "train_cfg": self.cfg.to_dict(),
            "init_meta": self.init_meta,
        }
        if self.is_m7_deep:
            doc["m7_deep_cfg"] = self.m6_cfg.to_dict()
        else:
            doc["m6_cfg"] = self.m6_cfg.to_dict()
        write_text_atomic(self.config_path, json.dumps(_clean_metric_json(doc), indent=2, allow_nan=False) + "\n")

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
        meta = {"phase": "phase2", "algo": "rloo_v2", "seed": int(self.cfg.seed)}
        save_rloo_v2_deploy_checkpoint(self.ema_policy, self.actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
        if not self.best_actor_ckpt_path.is_file():
            save_rloo_v2_deploy_checkpoint(self.ema_policy, self.best_actor_ckpt_path, checkpoint_step=completed_step, meta=meta)
        last_payload: dict[str, Any] = {
            "step": int(completed_step),
            "phase": "phase2",
            "algo": "rloo_v2",
            "train_cfg": self.cfg.to_dict(),
            "policy_state_dict": self.model.state_dict(),
            "ema_policy_state_dict": self.ema_policy.state_dict(),
            "anchor_policy_state_dict": self.anchor_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_screen_score": float(self.best_screen_score),
            "best_screen_step": int(self.best_screen_step),
            "best_full720_score": float(self.best_full720_score),
            "best_full720_step": int(self.best_full720_step),
            "full_eval_done": sorted(int(s) for s in self._full_eval_done),
            "cum_sim_ticks": int(self.cum_sim_ticks),
            "elapsed_s": float(self._elapsed_offset_s + (time.perf_counter() - self._t_start)),
            "torch_rng_state": torch.get_rng_state(),
            "py_rng_state": self._py_rng.getstate(),
        }
        if self.active_anchor_model is not None:
            last_payload["active_anchor_policy_state_dict"] = self.active_anchor_model.state_dict()
            last_payload["anchor_ema_steps_since_refresh"] = int(self._anchor_ema_steps_since_refresh)
            last_payload["anchor_ema_refresh_count"] = int(self._anchor_ema_refresh_count)
        if self.is_m7_deep:
            last_payload["arch"] = "m7_deep"
            last_payload["m7_deep_cfg"] = self.m6_cfg.to_dict()
        else:
            last_payload["m6_cfg"] = self.m6_cfg.to_dict()
        save_torch_atomic(self.last_ckpt_path, last_payload)

    def load_checkpoint(self, path: Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ck_is_m7 = _is_m7_deep_payload(ck) if isinstance(ck, Mapping) else False
        if ck_is_m7 != self.is_m7_deep:
            raise ValueError(
                f"Resume architecture mismatch at {path}: checkpoint is "
                f"{'m7_deep' if ck_is_m7 else 'm6'}, but trainer policy is {self.policy_arch}"
            )
        self.completed_step = int(ck.get("step", 0))
        self.model.load_state_dict(_clean_policy_state_dict(ck["policy_state_dict"]), strict=True)
        self.ema_policy.load_state_dict(_clean_policy_state_dict(ck["ema_policy_state_dict"]), strict=True)
        if ck.get("anchor_policy_state_dict") is not None:
            self.anchor_model.load_state_dict(_clean_policy_state_dict(ck["anchor_policy_state_dict"]), strict=True)
        if self.active_anchor_model is not None:
            if ck.get("active_anchor_policy_state_dict") is not None:
                self.active_anchor_model.load_state_dict(
                    _clean_policy_state_dict(ck["active_anchor_policy_state_dict"]), strict=True
                )
            else:
                self._refresh_active_anchor_from_ema()
            self._anchor_ema_steps_since_refresh = int(ck.get("anchor_ema_steps_since_refresh", 0))
            self._anchor_ema_refresh_count = int(ck.get("anchor_ema_refresh_count", 0))
        if ck.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(ck["optimizer_state_dict"])
        self._sync_rollout_bf16_model()
        self.best_screen_score = float(ck.get("best_screen_score", -1e18))
        self.best_screen_step = int(ck.get("best_screen_step", -1))
        self.best_full720_score = float(ck.get("best_full720_score", -1e18))
        self.best_full720_step = int(ck.get("best_full720_step", -1))
        self._full_eval_done = set(int(s) for s in ck.get("full_eval_done", ()))
        self.cum_sim_ticks = int(ck.get("cum_sim_ticks", 0))
        self._elapsed_offset_s = float(ck.get("elapsed_s", 0.0))
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])
        if ck.get("py_rng_state") is not None:
            self._py_rng.setstate(ck["py_rng_state"])
        if self._rollout_stepper is not None:
            self._rollout_stepper.reset()
        if self._pre_rollout_stepper is not None:
            self._pre_rollout_stepper.reset()
        if self._bucket_pool is not None:
            self._bucket_pool.clear()

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        self._write_config_json()
        r_path = self._resolve_resume_path()
        if r_path is not None:
            self.load_checkpoint(r_path)
            _trim_jsonl_after_step(self.metrics_path, self.completed_step)
            _trim_jsonl_after_step(self.eval_history_path, self.completed_step)
            print(f"[m6:rloo-v2] resumed from {r_path} at step {self.completed_step}", flush=True)

        total_steps = int(cfg.steps)
        full_set = set(int(s) for s in cfg.full_eval_steps)
        prefetcher = (
            SearchBatchPrefetcher(
                workers=int(cfg.env_workers),
                max_prefetch=int(cfg.env_prefetch),
                steps=int(cfg.t_bptt) + int(cfg.t_tail),
            )
            if (int(cfg.env_workers) > 0 and self.batch_builder is build_batch_for_search_ticket)
            else None
        )

        prev_sigterm: Any = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            def _handle_sigterm(signum: int, _frame: Any) -> None:
                self.request_stop(signum)

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_sigterm)
            installed_sigterm = True

        self._t_start = time.perf_counter()
        last_row: dict[str, Any] = {}
        last_saved_step: int = int(self.completed_step)
        try:
            for step in range(self.completed_step + 1, total_steps + 1):
                if self._stop_requested:
                    break
                if prefetcher is not None:
                    k_acc = max(1, int(cfg.grad_accum_batches))
                    base_draw = (step - 1) * k_acc
                    max_draw = total_steps * k_acc
                    for look in range(1, min(int(cfg.env_prefetch), 4 * k_acc) + 1):
                        nxt_i = base_draw + look
                        if nxt_i >= max_draw:
                            break
                        is_dc = _is_dual_control_step(nxt_i, cfg, custom_env_pipeline=self._custom_env_pipeline)
                        is_cont = _is_continuous_handover_step(nxt_i, cfg, custom_env_pipeline=self._custom_env_pipeline)
                        if (not is_dc) and (not is_cont):
                            tk = self.ticket_sampler(nxt_i, cfg)
                            p_steps, _ = _resolve_ticket_build_steps(nxt_i, tk, cfg)
                            prefetcher.submit(SearchTicket(**{**asdict(tk), "prehistory_steps": 0}), steps=p_steps)

                try:
                    row = self.train_step(step, prefetcher=prefetcher)
                except _PreemptedStop:
                    print(
                        f"[m6:rloo-v2] SIGTERM received mid-rollout (step {step}); "
                        f"aborting before update to save clean checkpoint @ step {self.completed_step}",
                        flush=True,
                    )
                    break
                self.completed_step = step

                kles_s = " kles=1" if row.get("kl_early_stop") else ""
                def_s = (
                    f" defw={row['defer_win_frac']:.2f} defl={row['defer_loss']:.4f}"
                    if float(cfg.defer_cf_weight) > 0.0
                    else ""
                )
                dmf_s = (
                    f" dmbf={row['dual_mv_boost_frac']:.2f}"
                    if float(cfg.dual_mv_sigma_floor) > 0.0
                    else ""
                )
                print(
                    f"[m6:rloo-v2 step={step}/{total_steps}] {row['domain']}({row['family']}) "
                    f"prior={row['prior_mode']} op={row['op_cost']:.3f} trip={row['trip_rate']:.3f} "
                    f"alive={row['alive_frac']:.3f} ppo={row['ppo_loss']:.4f} anc={row['anchor_loss']:.5f}{def_s}{dmf_s} "
                    f"clip={row['clip_frac']:.3f} kl={row['approx_kl']:.5f}{kles_s} rstd={row['ret_grp_std']:.3f} "
                    f"flip={row['tail_rank_flip_rate']:.2f} gn={row['grad_norm']:.2f} "
                    f"tps={row['ticks_per_s']:.0f} t={row['step_s']:.1f}s",
                    flush=True,
                )

                if self._stop_requested:
                    with self.metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(_clean_metric_json(row), allow_nan=False) + "\n")
                        fh.flush()
                    last_row = row
                    self.save_checkpoint(step)
                    last_saved_step = step
                    print(
                        f"[m6:rloo-v2] SIGTERM received; saved clean checkpoint @ step {step} and exiting",
                        flush=True,
                    )
                    break

                need_save = (
                    (int(cfg.save_every) > 0 and step % int(cfg.save_every) == 0)
                    or step == total_steps
                    or (cfg.eval_mode != "none" and step in full_set)
                )
                if need_save:
                    self.save_checkpoint(step)
                    last_saved_step = step

                t_ev = 0.0
                if cfg.eval_mode == "full_720":
                    if (int(cfg.eval_every) > 0 and step % int(cfg.eval_every) == 0) or step in full_set:
                        if step not in self._full_eval_done:
                            _, t_ev = self.run_eval(step, full_720=True)
                elif cfg.eval_mode == "screen_384":
                    if step in full_set and step not in self._full_eval_done:
                        _, t_ev = self.run_eval(step, full_720=True)
                    elif int(cfg.eval_every) > 0 and step % int(cfg.eval_every) == 0:
                        _, t_ev = self.run_eval(step, full_720=False)

                if t_ev > 0.0:
                    row["step_timers"]["t_eval_s"] = round(t_ev, 4)
                    row["elapsed_s"] = round(self._elapsed_offset_s + (time.perf_counter() - self._t_start), 2)

                with self.metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(_clean_metric_json(row), allow_nan=False) + "\n")
                    fh.flush()
                last_row = row

                if self._stop_requested:
                    self.save_checkpoint(step)
                    last_saved_step = step
                    print(
                        f"[m6:rloo-v2] SIGTERM received during eval; saved clean checkpoint @ step {step} and exiting",
                        flush=True,
                    )
                    break

            if self.completed_step > 0 and self.completed_step != last_saved_step:
                self.save_checkpoint(self.completed_step)
                last_saved_step = int(self.completed_step)
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prefetcher is not None:
                prefetcher.close()

        return {
            "completed_step": int(self.completed_step),
            "phase": "phase2",
            "algo": "rloo_v2",
            "preempted": bool(self._stop_requested),
            "stop_signal": self._stop_signal,
            "best_screen_score": (float(self.best_screen_score) if self.best_screen_step > 0 else None),
            "best_screen_step": int(self.best_screen_step),
            "best_full720_score": (float(self.best_full720_score) if self.best_full720_step > 0 else None),
            "best_full720_step": int(self.best_full720_step),
            "last_metrics": last_row,
        }


__all__ = [
    "RLOO_V2_TRAIN_SEED_MAX",
    "RLOO_V2_TRAIN_SEED_MIN",
    "RLOOV2TrainConfig",
    "RLOOV2Trainer",
    "assert_train_seed_in_band",
    "build_dual_control_blind_batch",
    "build_hflash_linear_arena_batch",
    "load_m6_policy_from_checkpoint",
    "sample_rloo_v2_ticket",
    "save_rloo_v2_deploy_checkpoint",
    "select_event_centered_prefix",
]
