"""AIO M.2 (`OmniPlan`) Long-Horizon Tail-Masked Counterfactual RL + Deep-Supervised World-Model Trainer.

Run naming follows the project standard `AIO M.<ver>.<params>.<feature>`:
  - `AIO M.2.21M.OmniPlan` (`d=320, layers=8, heads=8, d_pair=32, plan_iters=3`)
  - `AIO M.2.30M.OmniPlan` (`d=384, layers=8, heads=8, d_pair=48, plan_iters=3`)
  - `AIO M.2.36M.OmniPlan` (`d=384, layers=10, heads=8, d_pair=48, plan_iters=3`)
  - `AIO M.2.50M.OmniPlan` (`d=448, layers=10, heads=8, d_pair=64, plan_iters=3`)
  - `AIO M.2.58M.OmniPlan` (`d=448, layers=12, heads=8, d_pair=64, plan_iters=3`)

Key algorithmic upgrades over `dense_v3_train.py`:
  1. Uses `OmniPathologyEnvFactory` (4x2/12x5/24x10/48x20 + 18 MIT `mech-dev` + 2x boosted
     `long_delay_rhp`, `strong_nonlinear`, `multi_fault_stress`, `boundary_park`, high-stock integrating).
  2. `AdaptiveCausalOracleM2` with immediate segment-change relinearization, pathology-aware damping,
     and full-batch `Hold` verification gating (zero poisoned `-100` teacher targets).
  3. Long-horizon (`H_fork = 256 / 192`) Cloned-Tree RL with **Tail Credit-Assignment Masking**
     (`t < H_f - 64` so every updated action sees its full dead-time arrival & RHP recovery!) and
     8 structured counterfactual branches (including RHP-gentle/MV-drop, Safe-Hold, and orthogonal
     active probing on `unpaired` blind units!).
  4. Rich 4-horizon step-response (`[S_4, S_16, S_48, S_128]`), `is_rhp`, `fut4..160`, `is_frozen`,
     and `is_stuck` supervision directly shaping `NeuralPipelineMemoryM2` and `LatentMPCPlannerM2`.
  5. Joint evaluation on frozen 720-step 8-track `AIOGym Bench` + 10-case Classical Integrating /
     Dead-Time / Non-Minimum-Phase Stress Suite.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import hflash
from aio.dense_train import (
    DEFAULT_CANARY_SUITES_720,
    FULL_8TRACK_SUITES_720,
    _cosine_lr,
    _maybe_sleep_quiet_hours,
    _maybe_trim_cuda_cache,
    soft_update,
)
from aio.dense_v3_train import (
    _cuda_sync_yield,
    _fast_hold_loss,
    _mv_mean_log_prob,
    _sample_replay_v3,
    _set_opt_lr,
    slice_sim_state,
)
from aio.dense_apc import extract_privileged_snapshot, symlog
from aio.dev_val import (
    DEV_VAL_PROTOCOL,
    DEV_VAL_SCORE_MAX,
    DEV_VAL_SPECS,
    DevValCache,
    bind_dev_val_cache,
    build_ckpt_controller_factory,
    canonicalize_policy_cfg,
    dev_eval_id,
    dev_selection_eligibility_spec,
    dev_val_scoring_spec,
    evaluate_dev_candidate_eligibility,
    evaluate_dev_validation,
    policy_identity_from_module,
    rescore_checkpoint_paths,
    resolve_sim_device_tag,
    resolve_track_sim_device,
    should_promote_dev_candidate,
)
from aio.m2_env import (
    AdaptiveCausalOracleM2,
    AsyncPathologyPrefetcher,
    OmniPathologyEnvFactory,
    compute_sampling_exposure_table,
    evaluate_classical_pathologies_m2,
    exposure_matched_sampling_plan,
    extract_fault_targets_m2,
    parse_size_weights_m2,
)
from aio.m2_net import (
    AIOM2Controller,
    AIOM2Net,
    AuxWorldHeadsM2,
    CF_M2,
    CascadedEMACache,
    GaplessPairCache,
    MF_M2,
    PipeRingCache,
    PolicyStateM2,
    SLEW_COORD_CAPPED_V1,
    SLEW_COORD_NOMINAL_V2,
    _clean_state_dict_m2,
    clone_expand_policy_state_m2,
    encode_public_obs_m2,
    encode_public_obs_m2_dual,
    flip_mv_feat_m2,
    parse_grad_ckpt_mode,
    resolve_mv_unit_slew,
    save_aio_m2_ckpt,
    snapshot_policy_state_m2,
)
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    SurpriseCacheM3,
    WORLD_PRED_UNITS_TOL,
    clone_expand_policy_state_m3,
    migrate_aio_m3_surprise_norm_to_v2,
    migrate_aio_m3_world_pred_to_band,
    resolve_aio_m3_policy_cfg,
    save_aio_m3_ckpt,
    snapshot_policy_state_m3,
    validate_aio_m3_surprise_norm_version,
    validate_aio_m3_world_pred_units,
)
from aio.nodiff_env import AsyncBatchPrefetcher, ReadyBatch, assert_zero_leakage
from aio.train import MuonAdamW
from aio.frozen_eval import (
    bench_eval_id,
    format_bench_summary_line,
    load_eval_track_detailed,
    preflight_bench_suites,
    require_selectable_bench_preflight,
    resume_best,
    summarize_bench_eval,
    summarize_raw_track_result,
)
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import per_unit_recovery
from hflash.protocol.obs import permute_action
from hflash.control.oracle import compute_batch_sha256
from hflash.core.types import L_FAIL, ProcessBatch, SimState


RESUME_STATE_SCHEMA: str = "aio_resume_v1"
REPLAY_STATE_SCHEMA: str = "aio_replay_v1"
TRAIN_RECIPE_SCHEMA: str = "aio_train_recipe_v1"

# Single-source termination bitmask shared between trainer & throughput meter (#303):
# bit 0 (1) = safety trip, bit 1 (2) = solver/numeric fail, 3 = both on same step.
TERM_CAUSE_NONE: int = 0
TERM_CAUSE_TRIP: int = 1
TERM_CAUSE_FAIL: int = 2
TERM_CAUSE_BOTH: int = TERM_CAUSE_TRIP | TERM_CAUSE_FAIL


def _norm_recipe_val(v: Any) -> Any:
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return 0.0 if v == 0.0 else float(v)
    if isinstance(v, Mapping):
        return {str(k): _norm_recipe_val(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_norm_recipe_val(x) for x in v]
    return v


def build_train_recipe(
    args: argparse.Namespace,
    *,
    arch: str,
    policy_cfg: Mapping[str, Any],
    factory_cfg_sha256: str,
    device: torch.device,
) -> dict[str, Any]:
    """Canonical versioned training-dynamics recipe for `--resume-mode exact` (#297).

    Captures all resolved runtime semantics that affect rollouts, replay sampling,
    phase transitions, optimization, losses, precision, or policy behavior while
    intentionally excluding non-substantive operational flags (CLI arg order,
    `--out`, `--name`, `--max-iters`, `--hours`, `--save-every`, `--eval-*`,
    `--quiet-hours`, `--prefetch-workers`, `--cpu-threads`, etc.).
    """
    amp_effective = bool(args.amp and device.type == "cuda")
    sim_device_effective = resolve_sim_device_tag(str(args.sim_device), device)
    recipe: dict[str, Any] = {
        "schema": TRAIN_RECIPE_SCHEMA,
        "arch": str(arch).lower(),
        "policy_cfg": _norm_recipe_val(dict(policy_cfg)),
        "factory_cfg_sha256": str(factory_cfg_sha256),
        # Optimizer & LR schedule
        "opt": str(args.opt),
        "lr": float(args.lr),
        "muon_lr_mult": float(args.muon_lr_mult),
        "routing_lr_mult": float(args.routing_lr_mult),
        "lr_min_frac": float(args.lr_min_frac),
        "lr_decay_iters": int(args.lr_decay_iters),
        "warmup_iters": int(args.warmup_iters),
        "rl_lr_mult": float(args.rl_lr_mult),
        "tau_ema": float(args.tau_ema),
        # Phase & curriculum schedule
        "phase1_base_steps": int(args.phase1_base_steps),
        "phase1_oracle_prob": float(args.phase1_oracle_prob),
        "phase1_prbs_prob": float(args.phase1_prbs_prob),
        "phase2_min_iter": int(args.phase2_min_iter),
        "phase2_max_iter": int(args.phase2_max_iter),
        "phase2_score_thresh": float(args.phase2_score_thresh),
        "tree_start_iter": int(args.tree_start_iter),
        "tree_every": int(args.tree_every),
        "skip_easy_tree_thresh": float(args.skip_easy_tree_thresh),
        # Replay & update cadence / micro-batching
        "replay_cap": int(args.replay_cap),
        "replay_priority": float(args.replay_priority),
        "base_steps": int(args.base_steps),
        "rl_epochs": int(args.rl_epochs),
        "chunk_len": int(args.chunk_len),
        "mb_by_ncv": {"4": int(args.mb_4), "12": int(args.mb_12), "24": int(args.mb_24), "48": int(args.mb_48)},
        "tb_by_ncv": {"4": int(args.tb_4), "12": int(args.tb_12), "24": int(args.tb_24), "48": int(args.tb_48)},
        "max_branch_chunk": int(args.max_branch_chunk),
        # Losses & objectives
        "gamma": float(args.gamma),
        "oracle_coef": float(args.oracle_coef),
        "oracle_floor": float(args.oracle_floor),
        "oracle_decay_iters": int(args.oracle_decay_iters),
        "world_coef": float(args.world_coef),
        "plan_coef": float(args.plan_coef),
        "tr_coef": float(args.tr_coef),
        "ppo_coef": float(args.ppo_coef),
        "awr_coef": float(args.awr_coef),
        "kl_coef": float(args.kl_coef),
        "kl_stop": float(args.kl_stop),
        "target_std": float(args.target_std),
        "std_anchor_coef": float(args.std_anchor_coef),
        "tail_weight_max": float(args.tail_weight_max),
        "blind_dag_start": int(args.blind_dag_start),
        "blind_dag_mult": float(args.blind_dag_mult),
        # Rollout, oracle, prior masking, & tree branching
        "steps": int(args.steps),
        "long_steps": int(args.long_steps),
        "long_rollout_prob": float(args.long_rollout_prob),
        "carry_prob": float(args.carry_prob),
        "carry_steps": int(args.carry_steps),
        "pair_drop_prob": float(args.pair_drop_prob),
        "pair_sign_prob": float(args.pair_sign_prob),
        "base_noise_scale": float(args.base_noise_scale),
        "blind_probe_std": float(args.blind_probe_std),
        "replan_every": int(args.replan_every),
        "relinearize_every": int(args.relinearize_every),
        "calm_sync_every": int(args.calm_sync_every),
        "move_suppression": float(args.move_suppression),
        "damped_move_suppression": float(args.damped_move_suppression),
        "n_forks": int(args.n_forks),
        "fork_batch_by_ncv": {
            "4": int(args.fork_batch_4),
            "12": int(args.fork_batch_12),
            "24": int(args.fork_batch_24),
            "48": int(args.fork_batch_48),
        },
        "fork_k": int(args.fork_k),
        "fork_horizon": int(args.fork_horizon),
        "fork_horizon_48": int(args.fork_horizon_48),
        "tail_mask_steps": int(args.tail_mask_steps),
        "turbo_oracle_skip_pol": bool(args.turbo_oracle_skip_pol),
        "active_branches_only": bool(args.active_branches_only),
        # Resolved runtime precision & device semantics
        "amp_effective": amp_effective,
        "sim_device_effective": sim_device_effective,
        "device_type": str(device.type),
    }
    if bool(getattr(args, "async_rollout", False)):
        recipe["async_rollout"] = True
    gc_val = float(getattr(args, "grad_clip", 1.5))
    if abs(gc_val - 1.5) > 1e-12:
        recipe["grad_clip"] = gc_val
    rl_gc_val = float(getattr(args, "rl_grad_clip", 1.0))
    if abs(rl_gc_val - 1.0) > 1e-12:
        recipe["rl_grad_clip"] = rl_gc_val
    return _norm_recipe_val(recipe)


def train_recipe_sha256(recipe: Mapping[str, Any]) -> str:
    payload = json.dumps(_norm_recipe_val(recipe), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def diff_train_recipe(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    prefix: str = "",
) -> list[str]:
    """Return sorted human-readable field-level diffs between two normalized training recipes (#297)."""
    diffs: list[str] = []
    keys = sorted(set(saved.keys()) | set(current.keys()), key=str)
    for k in keys:
        path = f"{prefix}.{k}" if prefix else str(k)
        if k not in saved:
            diffs.append(f"{path}: saved=<missing> != current={current[k]!r}")
        elif k not in current:
            diffs.append(f"{path}: saved={saved[k]!r} != current=<missing>")
        else:
            sv, cv = saved[k], current[k]
            if isinstance(sv, Mapping) and isinstance(cv, Mapping):
                diffs.extend(diff_train_recipe(sv, cv, prefix=path))
            elif _norm_recipe_val(sv) != _norm_recipe_val(cv):
                diffs.append(f"{path}: saved={sv!r} != current={cv!r}")
    return diffs


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _capture_rng_states(rng: torch.Generator, device: torch.device) -> dict[str, Any]:
    np_st = np.random.get_state()
    state: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state().clone(),
        "local_rng": rng.get_state().clone(),
        "py_random": random.getstate(),
        "np_random": (np_st[0], np_st[1].copy(), int(np_st[2]), int(np_st[3]), float(np_st[4])),
        "device_type": device.type,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device).clone()
    return state


def _restore_rng_states(states: Mapping[str, Any], rng: torch.Generator, device: torch.device) -> None:
    if "torch_cpu" in states and isinstance(states["torch_cpu"], torch.Tensor):
        torch.set_rng_state(states["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8).clone())
    if "local_rng" in states and isinstance(states["local_rng"], torch.Tensor):
        rng.set_state(states["local_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
    if "py_random" in states:
        random.setstate(states["py_random"])
    if "np_random" in states:
        np.random.set_state(states["np_random"])
    if device.type == "cuda" and torch.cuda.is_available() and isinstance(states.get("torch_cuda"), torch.Tensor):
        torch.cuda.set_rng_state(states["torch_cuda"].detach().to(device="cpu", dtype=torch.uint8).clone(), device=device)


def _reconcile_jsonl_high_water(path: Path, *, max_iter: int) -> int:
    """Trim any trailing JSONL rows whose `iter` exceeds the committed checkpoint high-water mark (#280)."""
    if not path.exists():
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
        rec_it = rec.get("iter")
        if isinstance(rec_it, (int, float)) and int(rec_it) > int(max_iter):
            trimmed += 1
            continue
        kept.append(s)
    if trimmed > 0:
        bak = path.with_suffix(path.suffix + ".pre_resume.bak")
        shutil.copy2(path, bak)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(("\n".join(kept) + ("\n" if kept else "")), encoding="utf-8")
        os.replace(tmp, path)
    return trimmed


def _append_replay_dedup(replay: deque[dict[str, Any]], ep: dict[str, Any]) -> bool:
    """Append episode to replay idempotently: skip duplicate `(ticket, batch_sha256)` deliveries (#280)."""
    tk = ep.get("ticket")
    sha = ep.get("batch_sha256")
    if tk is not None and sha is not None:
        key = (int(tk), str(sha))
        for prev in replay:
            if prev.get("ticket") is not None and prev.get("batch_sha256") is not None:
                if (int(prev["ticket"]), str(prev["batch_sha256"])) == key:
                    return False
    replay.append(ep)
    return True


def _resolve_auto_grad_ckpt_map(vram_gib: float) -> dict[int, str]:
    """Return VRAM-aware per-size `grad_ckpt` defaults for `--grad-ckpt-* auto` (#413)."""
    if vram_gib >= 70.0:
        return {4: "off", 12: "off", 24: "half", 48: "half"}
    if vram_gib >= 35.0:
        return {4: "off", 12: "half", 24: "full", 48: "full"}
    return {4: "full", 12: "full", 24: "full", 48: "full"}


def _resolve_grad_ckpt_by_ncv(
    raw_by_ncv: Mapping[int, str],
    *,
    default_mode: str,
    vram_gib: float,
) -> dict[int, str]:
    """Resolve per-size `--grad-ckpt-{4,12,24,48}` strings including `auto` and validate each tier."""
    auto_map = _resolve_auto_grad_ckpt_map(vram_gib)
    resolved: dict[int, str] = {}
    for tier in (4, 12, 24, 48):
        raw = str(raw_by_ncv.get(tier, "")).strip()
        mode = auto_map[tier] if raw.lower() == "auto" else (raw or default_mode)
        parse_grad_ckpt_mode(mode)
        resolved[tier] = mode
    return resolved


def _offload_episode_to_cpu(ep: dict[str, Any]) -> int:
    """Offload CUDA episode tensors (excluding transient `tree_records`) to CPU on `<48 GiB` GPUs (#413)."""
    moved = 0
    for k, v in list(ep.items()):
        if k != "tree_records" and isinstance(v, torch.Tensor) and v.device.type == "cuda":
            ep[k] = v.cpu()
            moved += 1
    return moved


def _resolve_tree_rl_chunking(
    ncv: int,
    *,
    vram_gib: float,
    requested_micro_units: int,
    requested_max_branch_chunk: int,
) -> tuple[int, Optional[int]]:
    """Bound Tree-RL micro-unit & branch chunking on `<35 GiB` GPUs without enlarging explicit tighter caps (#413)."""
    req_mu = max(1, int(requested_micro_units))
    req_br = int(requested_max_branch_chunk) if int(requested_max_branch_chunk) > 0 else None
    if 0.0 < vram_gib < 35.0:
        ncv_i = int(ncv)
        if ncv_i >= 24:
            mu = 1
            br = 2 if ncv_i >= 48 else 4
        elif ncv_i >= 12:
            mu = min(2, req_mu)
            br = 4
        else:
            mu = min(2, req_mu)
            br = 6
        if req_br is not None:
            br = min(br, req_br)
        return mu, br
    return req_mu, req_br


def _backup_then_replace(src_tmp: Path, dst: Path, prev_backup: Path) -> None:
    if dst.exists():
        bak_tmp = prev_backup.with_suffix(prev_backup.suffix + ".tmp")
        shutil.copy2(dst, bak_tmp)
        os.replace(bak_tmp, prev_backup)
    os.replace(src_tmp, dst)


def _save_atomic_last_checkpoint(
    save_fn: Any,
    out_dir: Path,
    policy: nn.Module,
    aux: Optional[AuxWorldHeadsM2],
    *,
    policy_ema: Optional[nn.Module],
    opt: Optional[torch.optim.Optimizer],
    meta: dict[str, Any],
    resume_state: dict[str, Any],
    replay: Sequence[dict[str, Any]],
    save_replay: bool = True,
) -> dict[str, Any]:
    """Atomically commit replay sidecar + `last.pt` with `.prev.pt` crash-recovery backups (#280)."""
    rs = copy.deepcopy(resume_state)
    replay_path = out_dir / "replay_state.pt"
    replay_prev = out_dir / "replay_state.prev.pt"
    if save_replay:
        rep_payload = {
            "schema": REPLAY_STATE_SCHEMA,
            "iter": int(rs["iter"]),
            "consumed_ticket": int(rs["consumed_ticket"]),
            "episodes": list(replay),
        }
        rep_tmp = out_dir / "replay_state.pt.tmp"
        torch.save(rep_payload, str(rep_tmp))
        rep_sha = _file_sha256(rep_tmp)
        _backup_then_replace(rep_tmp, replay_path, replay_prev)
        rs["replay_file"] = replay_path.name
        rs["replay_sha256"] = rep_sha
        rs["replay_len"] = len(replay)
    else:
        rs["replay_file"] = None
        rs["replay_sha256"] = None
        rs["replay_len"] = 0

    last_path = out_dir / "last.pt"
    last_prev = out_dir / "last.prev.pt"
    last_stage = out_dir / "last.stage.pt"
    save_fn(
        str(last_stage),
        policy,
        aux,
        policy_ema=policy_ema,
        opt=opt,
        meta=meta,
        resume_state=rs,
    )
    _backup_then_replace(last_stage, last_path, last_prev)
    return rs


def _load_checkpoint_with_fallback(
    path: Path | str,
    device: torch.device,
) -> tuple[dict[str, Any], Path, bool]:
    """Load checkpoint; if primary was truncated/corrupted mid-save, fall back to `.prev.pt` (#280)."""
    p = Path(path)
    prev = p.with_name(f"{p.stem}.prev{p.suffix}")
    try:
        ck = torch.load(str(p), map_location=device, weights_only=False)
        if not isinstance(ck, Mapping) or "policy" not in ck:
            raise RuntimeError("incomplete checkpoint payload")
        return dict(ck), p, False
    except Exception as primary_exc:
        if prev.exists():
            ck_prev = torch.load(str(prev), map_location=device, weights_only=False)
            if isinstance(ck_prev, Mapping) and "policy" in ck_prev:
                print(
                    f"[resume] Primary checkpoint {p} unreadable ({primary_exc}); "
                    f"falling back to intact previous commit {prev}.",
                    flush=True,
                )
                return dict(ck_prev), prev, True
        raise


def _load_verified_replay_sidecar(
    ckpt_loaded_path: Path,
    resume_state: Mapping[str, Any],
    *,
    used_prev_ckpt: bool,
) -> list[dict[str, Any]]:
    """Load and SHA-256-verify the exact replay sidecar paired with a committed checkpoint (#280)."""
    rep_name = resume_state.get("replay_file")
    exp_sha = resume_state.get("replay_sha256")
    if not rep_name or not exp_sha:
        raise ValueError("exact resume requires a verified replay_state sidecar (missing replay_file/replay_sha256)")
    base_dir = ckpt_loaded_path.parent
    candidates = [base_dir / str(rep_name)]
    prev_cand = base_dir / (Path(str(rep_name)).stem + ".prev" + Path(str(rep_name)).suffix)
    if used_prev_ckpt:
        candidates = [prev_cand, base_dir / str(rep_name)]
    else:
        candidates.append(prev_cand)
    last_err = "sidecar not found"
    for cand in candidates:
        if not cand.exists():
            continue
        got_sha = _file_sha256(cand)
        if got_sha != str(exp_sha):
            last_err = f"{cand.name} sha256 {got_sha[:12]} != expected {str(exp_sha)[:12]}"
            continue
        payload = torch.load(str(cand), map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping) or payload.get("schema") != REPLAY_STATE_SCHEMA:
            last_err = f"{cand.name} invalid schema"
            continue
        eps = payload.get("episodes")
        if not isinstance(eps, list):
            last_err = f"{cand.name} missing episodes list"
            continue
        return eps
    raise ValueError(f"exact resume replay sidecar verification failed: {last_err}")


def build_muon_adamw_m2(
    policy: AIOM2Net,
    aux: AuxWorldHeadsM2,
    *,
    lr: float,
    weight_decay: float = 1e-2,
    muon_mom: float = 0.95,
    muon_lr_mult: float = 3.5,
    routing_lr_mult: float = 6.0,
    opt_kind: str = "muon",
) -> torch.optim.Optimizer:
    use_muon = str(opt_kind).lower() == "muon"
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    adam_routing: list[nn.Parameter] = []

    routing_keys = (
        "lag_bias",
        "lag_pair_bias",
        "pair_bias",
        "z_edge_bias",
        "z_lag_bias",
        "log_n_scale",
        "decay_logits",
        "cv_gate",
        "att_c2m",
        "att_m2c",
        "pv_att_",
        "pair_axial",
        "z_mv_",
        "z_cv_",
        "mv_gram",
        "gram_",
        "z_gram_bias",
        "pair_mem_mid",
        "pipe_mem",
        "surprise_mod",
        "planner.att_",
        "planner.mu_init",
        "planner.delta_mu",
        "planner.scale_gate",
    )
    non_muon_prefixes = (
        "cv_enc",
        "mv_enc",
        "type_emb",
        "gru",
        "world_pred",
        "planner.mu_",
        "planner.delta_mu",
        "planner.plant_gate",
        "planner.scale_gate",
        "planner.log_std_head",
    )

    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in routing_keys):
            adam_routing.append(p)
        elif use_muon and p.ndim == 2 and not name.startswith(non_muon_prefixes) and min(p.shape) >= 16:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    for _, p in aux.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    groups = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "kind": "muon",
                "lr": lr * muon_lr_mult,
                "lr_mult": muon_lr_mult,
                "weight_decay": weight_decay,
                "momentum": muon_mom,
            }
        )
    if adam_decay:
        groups.append({"params": adam_decay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay})
    if adam_nodecay:
        groups.append({"params": adam_nodecay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0})
    if adam_routing:
        groups.append(
            {
                "params": adam_routing,
                "kind": "adamw",
                "lr": lr * routing_lr_mult,
                "lr_mult": routing_lr_mult,
                "weight_decay": 0.0,
            }
        )
    if not use_muon:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    return MuonAdamW(groups, lr=lr)


def _is_m3(policy: nn.Module) -> bool:
    return isinstance(policy, AIOM3Net) or hasattr(policy, "surprise_mod")


def _snapshot_policy_state(policy: nn.Module, state: Any, *, dst_device: Optional[torch.device] = None) -> Any:
    if _is_m3(policy):
        return snapshot_policy_state_m3(state, dst_device=dst_device)
    return snapshot_policy_state_m2(state, dst_device=dst_device)


def _clone_expand_policy_state(
    policy: nn.Module,
    state: Any,
    idx_b: torch.Tensor,
    K: int,
    *,
    B_orig: int,
    N: int,
    dst_device: Optional[torch.device] = None,
) -> Any:
    if _is_m3(policy):
        return clone_expand_policy_state_m3(state, idx_b, K, B_orig=B_orig, N=N, dst_device=dst_device)
    return clone_expand_policy_state_m2(state, idx_b, K, B_orig=B_orig, N=N, dst_device=dst_device)


def _warmup_prefix_any(
    policy: nn.Module,
    cv_obs: torch.Tensor,
    mv_obs: torch.Tensor,
    pair: torch.Tensor,
    cm: torch.Tensor,
    mm: torch.Tensor,
    *,
    dual_mv: Optional[torch.Tensor] = None,
    pair_is_signed: bool = True,
    canonical_sign: Optional[torch.Tensor] = None,
    force_dual: bool = False,
    sync_chunks: bool = False,
) -> tuple[torch.Tensor, CascadedEMACache, GaplessPairCache, PipeRingCache, torch.Tensor, Optional[SurpriseCacheM3]]:
    res = policy.warmup_prefix_state(
        cv_obs, mv_obs, pair, cm, mm,
        dual_mv=dual_mv, pair_is_signed=pair_is_signed,
        canonical_sign=canonical_sign, force_dual=force_dual,
        sync_chunks=sync_chunks,
    )
    if len(res) == 6:
        return res[0], res[1], res[2], res[3], res[4], res[5]
    return res[0], res[1], res[2], res[3], res[4], None


def _extract_public_fixed_origin_cv(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly public fixed-origin measured CV & origin bandwidth (zero hidden `state.yt` leak, #313).

    Identical in semantics to `hflash.observe(..., units='physical', apply_phys_map=False)` for
    `(cv_value, cv_band)`: masks bad/dropped sensors to 0, applies `rowm` and `batch.row_perm`,
    and keeps a fixed engineering origin independent of setpoint or band changes.
    """
    c = batch.c
    t = batch.task(batch.seg_at(k), k)
    rowm = c["rowm"] * (1.0 - c["dvr"]) if batch.blind else c["rowm"]
    y_f32 = state.y.to(dtype=torch.float32)
    rowm_f32 = rowm.to(dtype=torch.float32)
    known = (state.bad <= 0) & (~state.dropped) & torch.isfinite(y_f32)
    y_pub = torch.where(known, y_f32, torch.zeros_like(y_f32)) * rowm_f32
    band_f32 = t["scale"].to(dtype=torch.float32)
    band_ok = torch.isfinite(band_f32) & (band_f32 > 1e-12)
    band_safe = torch.where(band_ok, band_f32, torch.ones_like(band_f32)).clamp_min(1e-12)
    band_pub = band_safe * rowm_f32 + (1.0 - rowm_f32)
    if batch.row_perm is not None:
        rp = batch.row_perm.to(device=y_pub.device, dtype=torch.long)
        y_pub = torch.gather(y_pub, -1, rp)
        band_pub = torch.gather(band_pub, -1, rp)
    return (
        y_pub.to(device=device, dtype=torch.float32),
        band_pub.to(device=device, dtype=torch.float32).clamp_min(1e-12),
    )


def _forward_seq_any(
    policy: nn.Module,
    cv_obs: torch.Tensor,
    mv_obs: torch.Tensor,
    pair: torch.Tensor,
    cm: torch.Tensor,
    mm: torch.Tensor,
    *,
    gru_h0: Optional[torch.Tensor] = None,
    ms_ema0: Optional[CascadedEMACache] = None,
    pair0_state0: Optional[GaplessPairCache] = None,
    pipe_state0: Optional[PipeRingCache] = None,
    gram_ema0: Optional[torch.Tensor] = None,
    surprise_state0: Optional[SurpriseCacheM3] = None,
    t_offset: int = 0,
    grad_ckpt: bool | int | str = False,
    sync_layers: bool = False,
    dual_mv: Optional[torch.Tensor] = None,
    pair_is_signed: bool = True,
    canonical_sign: Optional[torch.Tensor] = None,
    force_dual: bool = False,
    cv_value: Optional[torch.Tensor] = None,
    cv_band: Optional[torch.Tensor] = None,
    cv_frame_id: Optional[torch.Tensor] = None,
    cv_age_steps: Optional[torch.Tensor] = None,
    mv_ach_known: Optional[torch.Tensor] = None,
    mv_du_real: Optional[torch.Tensor] = None,
    mv_du_real_valid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], Optional[torch.Tensor]]:
    kw: dict[str, Any] = dict(
        gru_h0=gru_h0,
        ms_ema0=ms_ema0,
        pair0_state0=pair0_state0,
        pipe_state0=pipe_state0,
        gram_ema0=gram_ema0,
        t_offset=t_offset,
        grad_ckpt=grad_ckpt,
        sync_layers=sync_layers,
        dual_mv=dual_mv,
        pair_is_signed=pair_is_signed,
        canonical_sign=canonical_sign,
        force_dual=force_dual,
    )
    if _is_m3(policy):
        kw["surprise_state0"] = surprise_state0
        if cv_value is not None:
            kw["cv_value"] = cv_value
        if cv_band is not None:
            kw["cv_band"] = cv_band
        if cv_frame_id is not None:
            kw["cv_frame_id"] = cv_frame_id
        if cv_age_steps is not None:
            kw["cv_age_steps"] = cv_age_steps
        if mv_ach_known is not None:
            kw["mv_ach_known"] = mv_ach_known
        if mv_du_real is not None:
            kw["mv_du_real"] = mv_du_real
        if mv_du_real_valid is not None:
            kw["mv_du_real_valid"] = mv_du_real_valid
        out = policy.forward_seq(cv_obs, mv_obs, pair, cm, mm, **kw)
        return out[0], out[1], out[2], out[3], out[4], out[5], out[6]
    out = policy.forward_seq(cv_obs, mv_obs, pair, cm, mm, **kw)
    return out[0], out[1], out[2], out[3], out[4], out[5], None


def _make_controller(policy: nn.Module, *, device: torch.device, amp: bool = True) -> Any:
    if _is_m3(policy):
        return AIOM3Controller(policy, device=device, amp=amp)
    return AIOM2Controller(policy, device=device, amp=amp)


def _tier_lookup(ncv: int, tbl: dict[int, int], default: int) -> int:
    """Conservative nearest-upper-tier lookup so arbitrary continuous plant sizes (`8x4`, `16x7`, `32x14`, etc.)
    automatically receive VRAM-safe micro-batch, train-batch, and fork-batch settings."""
    if ncv in tbl:
        return max(1, int(tbl[ncv]))
    for tier in sorted(tbl.keys()):
        if ncv <= tier:
            return max(1, int(tbl[tier]))
    return max(1, int(tbl[max(tbl.keys())])) if tbl else max(1, int(default))


def _bucket_name_m2(ncv: int, is_mech: bool) -> str:
    if is_mech:
        return "mech"
    if ncv <= 8:
        return "small"
    if ncv <= 12:
        return "12x5"
    if ncv <= 24:
        return "mid"
    return "large"


@torch.no_grad()
def _hold_rollout_losses(
    batch: ProcessBatch,
    *,
    steps: int,
    st0: Optional[SimState] = None,
    k0: int = 0,
    guard_mode: str = "fixed",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unclamped per-step Hold rollout losses `(B, steps)` and terminal dead mask `(B,)`."""
    B = batch.n
    dev = batch.device
    st = st0.clone() if st0 is not None else hflash.reset(batch)
    zero_a = torch.zeros(B, batch.nmv, dtype=batch.dtype, device=dev)
    losses = torch.empty((B, steps), dtype=torch.float32, device=dev)
    dead = (st.fail | st.tripped).clone()
    for t in range(steps):
        st, out = hflash.step(batch, st, zero_a, k0 + t, guard_mode=guard_mode, unpermute=False)
        dead = dead | out.fail | out.trip
        ls = out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
        losses[:, t] = torch.where(dead, torch.full_like(ls, L_FAIL), ls)
    return losses, dead


def _equivariant_probe_order(
    mv_obs0: torch.Tensor,
    mm0: torch.Tensor,
    *,
    tol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute a strictly MV-permutation-equivariant active-MV probe ordering from public MV features (#167).

    Uses ONLY public per-MV features visible to the policy (`slew_norm`, `u_can`, `log_head_lo_slew`,
    `log_head_hi_slew`, `du_can`, `pa_can`) quantized to `tol` so floating-point noise never breaks
    exact symmetry ties (`Pz = z`).

    Returns:
      - `order`: `(B, nmv)` LongTensor mapping probe rank `r < n_act[b]` -> active MV slot index.
      - `n_act`: `(B,)` LongTensor of active (`mm0 > 0.5`) MV counts per unit.
      - `rank_tied`: `(B, nmv)` BoolTensor marking whether rank `r` belongs to an exact-tie
        equivalence class (>= 2 active MVs sharing identical initial public features).
    """
    dev = mv_obs0.device
    B, nmv = int(mv_obs0.shape[0]), int(mv_obs0.shape[1])
    sig = mv_obs0[..., (3, 0, 10, 11, 1, 2)].detach().float().cpu()
    q_sig = torch.round(sig / float(tol)).clamp(-10**9, 10**9).to(torch.int64)
    mm_b = (mm0.detach().cpu() > 0.5)

    order = torch.zeros((B, nmv), dtype=torch.long)
    n_act = torch.zeros((B,), dtype=torch.long)
    rank_tied = torch.zeros((B, nmv), dtype=torch.bool)

    for b in range(B):
        act_slots = [m for m in range(nmv) if bool(mm_b[b, m].item())]
        na = len(act_slots)
        n_act[b] = na
        if na == 0:
            continue
        keys: dict[int, tuple[int, ...]] = {m: tuple(int(v) for v in q_sig[b, m].tolist()) for m in act_slots}
        counts: dict[tuple[int, ...], int] = {}
        for k_t in keys.values():
            counts[k_t] = counts.get(k_t, 0) + 1
        # Descending by public feature signature -> identical physical MV order under ANY MV permutation P
        # whenever features are distinct; tied slots retain deterministic execution order and are flagged.
        ranked = sorted(act_slots, key=lambda m: keys[m], reverse=True)
        for r, m in enumerate(ranked):
            order[b, r] = m
            rank_tied[b, r] = counts[keys[m]] > 1

    return order.to(device=dev), n_act.to(device=dev), rank_tied.to(device=dev)


def _equivariant_probe_action(
    order: torch.Tensor,
    n_act: torch.Tensor,
    rank_tied: torch.Tensor,
    mm: torch.Tensor,
    step_idx: int,
    *,
    block_steps: int = 4,
    amp: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate active-MV equivariant bipolar probe action `(B, nmv)` and tied-symmetry mask `(B,)` (#167)."""
    B, nmv = int(mm.shape[0]), int(mm.shape[1])
    a_pr = torch.zeros((B, nmv), dtype=torch.float32, device=mm.device)
    has_act = n_act > 0
    if not bool(has_act.any().item()):
        return a_pr, torch.zeros((B,), dtype=torch.bool, device=mm.device)

    blk = max(1, int(block_steps))
    half = max(1, blk // 2)
    sgn_pr = float(amp) if ((int(step_idx) // half) % 2 == 0) else -float(amp)
    rank_idx = (int(step_idx) // blk) % n_act.clamp_min(1)  # (B,)
    ar = torch.arange(B, device=mm.device, dtype=torch.long)
    slots = order[ar, rank_idx]
    step_tied = rank_tied[ar, rank_idx] & has_act
    a_pr[ar[has_act], slots[has_act]] = sgn_pr
    return a_pr * mm, step_tied


def _mv_step_sign_reflection_broken(
    mv_seq: torch.Tensor,
    pair_seq: torch.Tensor,
    mm_seq: torch.Tensor,
    dual_seq: torch.Tensor,
    *,
    pair_is_signed: bool = True,
    mv_dur_seq: Optional[torch.Tensor] = None,
    mv_duv_seq: Optional[torch.Tensor] = None,
    tol: float = 1e-5,
) -> torch.Tensor:
    """Return `(..., T, nmv)` bool marking where MV column `j` breaks single-column sign reflection `R_j` (#372).

    Under single-MV reflection `R_j` (flipping MV `j`'s sign while holding all CVs and other MVs fixed),
    step `t` is reflection-invariant for active MV `j` iff:
      1. `dual_seq[..., t, j]` is True (no 1-D `gain_sign` prior on MV `j`);
      2. `|flip_mv_feat_m2(mv_seq) - mv_seq| <= tol` across ALL features of MV `j` (position, headrooms,
         previous command/proposal `pa_can`, realized readback gap, saturation);
      3. if `pair_is_signed`, `|pair_seq[..., t, :, j]| <= tol` across all CV rows (no signed 2-D edge);
      4. if `mv_dur_seq` is present, realized displacement `mv_du_real` is invalid or `|mv_du_real| <= tol`.
    """
    mv_f = mv_seq.detach().float()
    mm_b = mm_seq.detach().float() > 0.5
    dual_b = dual_seq.detach().to(device=mv_f.device, dtype=torch.bool) & mm_b
    feat_asym = (flip_mv_feat_m2(mv_f) - mv_f).abs().amax(dim=-1) > float(tol)
    if pair_is_signed:
        pair_asym = pair_seq.detach().float().abs().amax(dim=-2) > float(tol)
    else:
        pair_asym = torch.zeros_like(feat_asym)
    if mv_dur_seq is not None:
        dur_f = mv_dur_seq.detach().float()
        if mv_duv_seq is not None:
            duv_b = mv_duv_seq.detach().to(device=dur_f.device, dtype=torch.bool)
            dur_asym = duv_b & (dur_f.abs() > float(tol))
        else:
            dur_asym = dur_f.abs() > float(tol)
    else:
        dur_asym = torch.zeros_like(feat_asym)
    step_invariant = dual_b & (~feat_asym) & (~pair_asym) & (~dur_asym)
    return ~step_invariant


def _mv_reflection_unlearnable_awr_mask(
    mv_win: torch.Tensor,
    pair_win: torch.Tensor,
    mm_win: torch.Tensor,
    dual_win: torch.Tensor,
    a_tgt_win: torch.Tensor,
    *,
    pair_is_signed: bool = True,
    mv_dur_win: Optional[torch.Tensor] = None,
    mv_duv_win: Optional[torch.Tensor] = None,
    prefix_broken: Optional[torch.Tensor] = None,
    tol: float = 1e-5,
    act_tol: float = 1e-6,
) -> torch.Tensor:
    """Return `(Bf, H_f, nmv)` bool of unlearnable nonzero deterministic AWR targets under `R_j` (#372).

    An active MV entry `(b, t, j)` is strictly reflection-invariant across the ENTIRE history `0..k0+t`
    iff `prefix_broken[b, j]` is False AND no step `s <= t` breaks `R_j`. Under any deterministic
    odd-equivariant policy, `pi_j(h) = -pi_j(h) = 0` and `grad_theta pi_j(h) = 0`; any nonzero
    deterministic target `|a_tgt[b, t, j]| > act_tol` on that `[unit, time, MV]` entry is excluded
    from BOTH AWR numerator and denominator without masking learnable MVs on the same step.
    """
    step_broken = _mv_step_sign_reflection_broken(
        mv_win,
        pair_win,
        mm_win,
        dual_win,
        pair_is_signed=pair_is_signed,
        mv_dur_seq=mv_dur_win,
        mv_duv_seq=mv_duv_win,
        tol=tol,
    )
    cum_broken = torch.cumsum(step_broken.long(), dim=1) > 0
    if prefix_broken is not None:
        cum_broken = cum_broken | prefix_broken.to(device=cum_broken.device, dtype=torch.bool)[:, None, :]
    mm_b = mm_win.detach().float() > 0.5
    tgt_nz = a_tgt_win.detach().float().abs() > float(act_tol)
    return (~cum_broken) & mm_b & tgt_nz


def _score_and_select_tree_branches_m2(
    L_bk: torch.Tensor,
    dead_bk: torch.Tensor,
    alive_pol: torch.Tensor,
    *,
    hs_f: torch.Tensor,
    hold_fork_raw: torch.Tensor,
    told_bf: torch.Tensor,
    K_pol: int,
    n_ppo_br: int,
    gentle_g: int,
    hold_g: int,
    hyb_g: int,
    tail_mask_steps: int,
    gamma: float,
) -> dict[str, Any]:
    """Score tree branches with alive-only PPO advantages and safe-first AWR winner selection (#228, #239)."""
    Bf, K, H_f = L_bk.shape
    G = torch.zeros_like(L_bk)
    g_acc = torch.zeros(Bf, K, dtype=torch.float32)
    for t in range(H_f - 1, -1, -1):
        g_acc = L_bk[:, :, t] + float(gamma) * g_acc
        G[:, :, t] = g_acc

    J_mean = L_bk.mean(dim=-1)
    J_det = J_mean[:, 0]
    J_orc = J_mean[:, K - 1]
    trip_det = dead_bk[:, 0]
    trip_orc = dead_bk[:, K - 1]

    # Unclamped, matched-start, matched-horizon Hold verification (#239)
    orc_ok = (J_orc < 0.80 * hold_fork_raw) & (trip_orc < 0.5)
    J_ref = torch.where(orc_ok, torch.minimum(J_orc, hs_f), hs_f)
    bench_denom = (hs_f - J_ref).clamp_min(0.5)
    bench_drop = F.relu(J_det - J_ref) / bench_denom
    lose_hold = (J_det > hs_f).float()
    # Tail-risk asymmetric recovery weighting (emphasizes rescuing <0 / tripped units!)
    gap_w = (1.0 + 1.8 * bench_drop + 2.0 * lose_hold + 2.5 * trip_det).clamp(1.0, 6.0)

    # Tail Credit-Assignment Mask: zero PPO advantages on final `t_tail` steps whose dead-time/RHP
    # arrival lies outside H_f! (eliminates dead-time & RHP truncation bias!)
    eff_tail = min(int(tail_mask_steps), H_f // 3) if H_f >= 96 else 0
    credit_len = H_f - eff_tail
    t_credit_w = torch.ones(H_f, dtype=torch.float32)
    if eff_tail > 0:
        t_credit_w[credit_len:] = 0.20

    # Alive-only PPO group advantage normalization (#228): post-termination steps receive exact 0.0
    # advantage and dead branches never distort living branches' baseline mean/std.
    adv_full = torch.zeros(Bf, K_pol, H_f, dtype=torch.float32)
    if n_ppo_br >= 2:
        b_start = 1 if n_ppo_br >= 3 else 0
        G_sub = G[:, b_start:n_ppo_br, :]
        a_sub = alive_pol[:, b_start:n_ppo_br, :]
        a_f = a_sub.float()
        cnt = a_f.sum(dim=1, keepdim=True)
        has_pair = cnt >= 2.0
        g_mu = (G_sub * a_f).sum(dim=1, keepdim=True) / cnt.clamp_min(1.0)
        g_var = (((G_sub - g_mu) ** 2) * a_f).sum(dim=1, keepdim=True) / (cnt - 1.0).clamp_min(1.0)
        g_sd = g_var.sqrt().clamp_min(1e-2)
        adv_sub = torch.where(has_pair & a_sub, (-(G_sub - g_mu) / g_sd).clamp(-3.0, 3.0), torch.zeros_like(G_sub))
        if b_start == 1:
            adv_full[:, 1:n_ppo_br, :] = adv_sub
        else:
            adv_full[:, 1:n_ppo_br, :] = adv_sub[:, 1:, :]
    if eff_tail > 0:
        adv_full[:, :, credit_len:] = 0.0
    adv_full = torch.where(alive_pol, adv_full, torch.zeros_like(adv_full))

    # Safe-first best-of-K realizable branch selection (#228): tripped/failed branches are NEVER
    # eligible as positive AWR imitation targets; all-failed units get won=False, awr_w=0.0.
    J_pol = J_mean[:, :K_pol].clone()
    inf_val = float("inf")
    hyb_allowed = torch.where(told_bf, orc_ok, torch.ones_like(orc_ok))
    J_pol[:, hyb_g] = torch.where(hyb_allowed, J_pol[:, hyb_g], torch.full_like(J_pol[:, hyb_g], inf_val))
    if gentle_g >= 0:
        fragile_g = (trip_det > 0.5) | (J_det > 0.70 * hs_f)
        J_pol[:, gentle_g] = torch.where(fragile_g, J_pol[:, gentle_g], torch.full_like(J_pol[:, gentle_g], inf_val))
    if hold_g >= 0:
        severe_det = (trip_det > 0.5) | (J_det > 1.25 * hs_f)
        hold_safe = dead_bk[:, hold_g] < 0.5
        hold_helps = ((trip_det > 0.5) & hold_safe) | (severe_det & (J_pol[:, hold_g] < 0.75 * J_det))
        J_pol[:, hold_g] = torch.where(hold_helps, J_pol[:, hold_g], torch.full_like(J_pol[:, hold_g], inf_val))

    safe_pol = dead_bk[:, :K_pol] < 0.5
    J_pol_safe = torch.where(safe_pol, J_pol, torch.full_like(J_pol, inf_val))
    has_safe = torch.isfinite(J_pol_safe).any(dim=1)
    best_g = torch.where(has_safe, J_pol_safe.argmin(dim=1), torch.zeros(Bf, dtype=torch.long))
    ar_bf = torch.arange(Bf)
    J_best = J_pol_safe[ar_bf, best_g]
    trip_best = dead_bk[ar_bf, best_g]
    saved_trip = has_safe & (best_g > 0) & (trip_det > 0.5) & (trip_best < 0.5)
    won = has_safe & (best_g > 0) & (trip_best < 0.5) & (saved_trip | (J_best < J_det - 1e-3))
    rescued_hold = won & (hold_g >= 0) & (best_g == hold_g) & (saved_trip | (J_det > 1.25 * hs_f))
    if bool(rescued_hold.any()):
        adv_full[rescued_hold] = 0.0
    awr_raw = ((J_det - J_best).clamp_min(0.0) / (J_det - J_ref).abs().clamp_min(0.5)).clamp(0.20, 2.2) * won.float()
    awr_w = torch.where(saved_trip | rescued_hold, torch.full_like(awr_raw, 2.2), awr_raw)

    return {
        "J_mean": J_mean,
        "J_det": J_det,
        "J_orc": J_orc,
        "trip_det": trip_det,
        "trip_orc": trip_orc,
        "orc_ok": orc_ok,
        "gap_w": gap_w,
        "credit_len": credit_len,
        "t_credit_w": t_credit_w,
        "adv_full": adv_full,
        "best_g": best_g,
        "J_best": J_best,
        "trip_best": trip_best,
        "won": won,
        "saved_trip": saved_trip,
        "rescued_hold": rescued_hold,
        "awr_w": awr_w,
    }


# ==============================================================================
# 1. Base Rollout + Long-Horizon Tail-Masked Structured Counterfactual Tree RL
# ==============================================================================
@torch.no_grad()
def collect_base_and_tree_m2(
    ready: ReadyBatch,
    policy: AIOM2Net,
    *,
    steps: int = 360,
    device: torch.device,
    amp: bool = True,
    mode: str = "policy",  # "policy" | "oracle_noisy" | "prbs"
    blind_probe_steps: int = 40,
    blind_probe_std: float = 0.22,
    base_noise_scale: float = 0.25,
    pair_drop_prob: float = 0.25,
    pair_sign_prob: float = 0.0,
    replan_every: int = 2,
    relinearize_every: int = 16,
    calm_sync_every: int = 16,
    move_suppression: float = 0.90,
    damped_move_suppression: float = 2.80,
    carry_switch_steps: int = 0,
    do_tree: bool = True,
    n_forks: int = 3,
    fork_batch: int = 8,
    fork_k: int = 8,
    fork_horizon: int = 256,
    fork_horizon_48: int = 192,
    tail_mask_steps: int = 64,
    gamma: float = 0.992,
    cuda_sync_every: int = 16,
    wddm_yield_ms: float = 0.0,
    sim_device: str = "auto",
    turbo_oracle_skip_pol: bool = True,
    skip_easy_tree_thresh: float = 88.0,
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    is_mech = bool(ready.is_mech)
    # GPU-native Triton single-launch DAG VM makes mechanistic ODE/DAE rollouts 100x+ faster directly on CUDA,
    # while `hybrid` routes synthetic rollouts/DMC onto CPU and `smart` keeps mech + ncv>=24 on CUDA.
    sim_dev = resolve_track_sim_device(sim_device, device, is_mech=is_mech, ncv=ready.batch.ncv)
    batch = ready.batch.to(sim_dev)
    step_gm = "adaptive_fast" if is_mech else "fixed"
    B, ncv, nmv = batch.n, batch.ncv, batch.nmv
    N_tok = ncv + nmv

    # Online-forgetting / regime-switch carryover: prefix `switch_k` steps run on rolled unit `batch_pre`
    # and switch live to `batch` at `k == switch_k` WITHOUT resetting neural memory!
    switch_k = int(carry_switch_steps) if (int(carry_switch_steps) > 0 and B >= 2 and not do_tree and steps > int(carry_switch_steps) + 64) else 0
    if switch_k > 0:
        roll_idx = (torch.arange(B, dtype=torch.long) + 1) % B
        batch_pre = batch.select_units(roll_idx.to(sim_dev))
    else:
        batch_pre = None

    unp_sim = ready.unpaired.to(device=sim_dev, dtype=torch.bool)
    told_sim = ~unp_sim
    keep_pair = told_sim.to(dtype=batch.dtype)
    told_dev = told_sim.to(device=device)
    is_mech_b = (batch.c["mech"] > 0) if "mech" in batch.c else torch.zeros(B, dtype=torch.bool, device=sim_dev)

    # Partial pairing-dropout augmentation on a fraction of told episodes (teaches live unpublished ID!)
    ep_pair_keep = torch.ones(B, ncv, nmv, device=sim_dev, dtype=batch.dtype)
    has_pair_drop = False
    if pair_drop_prob > 0.0 and bool(told_sim.any()):
        u_drop = torch.rand(B, generator=rng).to(sim_dev) < float(pair_drop_prob)
        drop_u = told_sim & u_drop
        if bool(drop_u.any()):
            rates = 0.30 + 0.40 * torch.rand(B, 1, 1, generator=rng).to(sim_dev)
            edge_keep = (torch.rand(B, ncv, nmv, generator=rng).to(sim_dev) >= rates).to(dtype=batch.dtype)
            ep_pair_keep = torch.where(drop_u[:, None, None], edge_keep, ep_pair_keep)
            has_pair_drop = True

    # Signed multi-CV qualitative prior matrix augmentation (`pair_sign` in {-1, 0, +1}^{ncv x nmv}):
    # teaches zero-step opposing-sign coupling (same MV pushing one CV +1 and another -1) across
    # tracked & zone CVs under both pure 2-D sign (gain_sign=0) and combined 1-D+2-D modes.
    use_ps = torch.zeros(B, device=sim_dev, dtype=torch.bool)
    zero_gs_ps = torch.zeros(B, device=sim_dev, dtype=torch.bool)
    has_pair_sign = False
    if pair_sign_prob > 0.0 and bool(told_sim.any()):
        use_ps = told_sim & (torch.rand(B, generator=rng).to(sim_dev) < float(pair_sign_prob))
        if bool(use_ps.any()):
            zero_gs_ps = use_ps & (torch.rand(B, generator=rng).to(sim_dev) < 0.5)
            has_pair_sign = True

    def _build_commissioning_pair_sign(b_cur: ProcessBatch, st_cur: Any, orc_cur: AdaptiveCausalOracleM2) -> torch.Tensor:
        orc_cur.ensure_linearized(b_cur, st_cur, 0)
        o0 = hflash.observe(b_cur, st_cur, 0, units="normalized", unpaired=False)
        sr0 = orc_cur.extract_step_response_targets(
            b_cur,
            torch.ones((B, nmv), device=sim_dev, dtype=torch.float32),
            o0["mv_mask"].to(device=sim_dev, dtype=torch.float32),
            0,
        )
        if sr0 is None:
            return torch.zeros(B, ncv, nmv, device=sim_dev, dtype=b_cur.dtype)
        g_phys = sr0[0].to(device=sim_dev, dtype=torch.float32)
        row_max = g_phys.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        valid_e = (
            (o0["cv_mask"].to(sim_dev)[..., :, None] > 0.5)
            & (o0["mv_mask"].to(sim_dev)[..., None, :] > 0.5)
            & (o0["cv_is_dv"].to(sim_dev)[..., :, None] < 0.5)
        )
        sig_e = valid_e & (g_phys.abs() > (0.12 * row_max))
        raw_ps = torch.where(sig_e, g_phys.sign(), torch.zeros_like(g_phys))
        keep_r = 0.25 + 0.75 * torch.rand((B, 1, 1), generator=rng).to(sim_dev)
        e_keep = torch.rand((B, ncv, nmv), generator=rng).to(sim_dev) < keep_r
        return torch.where(use_ps[:, None, None] & e_keep, raw_ps, torch.zeros_like(raw_ps)).to(dtype=b_cur.dtype)

    eval_steps_main = max(1, steps - switch_k)
    hold_steps_main: Optional[torch.Tensor]
    if (
        ready.hold_steps_loss is not None
        and int(ready.hold_steps_loss.shape[0]) == B
        and int(ready.hold_steps_loss.shape[1]) >= eval_steps_main
    ):
        hold_steps_main = ready.hold_steps_loss[:, :eval_steps_main].to(device=sim_dev, dtype=torch.float32)
        hold_full_raw = hold_steps_main.mean(dim=1)
    elif mode != "oracle_noisy" and ready.hold_loss is not None and int(ready.hold_loss.shape[0]) == B:
        # On policy/prbs rollouts with precomputed `ready.hold_loss`, skip the redundant B-wide 720-step
        # Hold rollout (e.g. saves ~33s on 12x5 mech); k0==0 tree forks still compute exact matched Hold
        # strictly for their `Bf` (2..8) selected units below.
        hold_steps_main = None
        hold_full_raw = ready.hold_loss.to(device=sim_dev, dtype=torch.float32)
    else:
        hold_steps_main, _ = _hold_rollout_losses(batch, steps=eval_steps_main, guard_mode=step_gm)
        hold_full_raw = hold_steps_main.mean(dim=1)
    hold_scale = (
        ready.hold_loss.to(device=sim_dev, dtype=torch.float32).clamp(0.5, 200.0)
        if ready.hold_loss is not None
        else hold_full_raw.clamp(0.5, 200.0)
    )

    oracle = AdaptiveCausalOracleM2(
        horizon=80,
        replan_every=replan_every,
        relinearize_every=relinearize_every,
        calm_sync_every=calm_sync_every,
        move_suppression=move_suppression,
        damped_move_suppression=damped_move_suppression,
    )
    use_oracle = mode != "prbs"
    cur_batch = batch_pre if (batch_pre is not None) else batch
    oracle.reset(cur_batch)

    st = hflash.reset(cur_batch)
    ep_pair_sign = _build_commissioning_pair_sign(cur_batch, st, oracle) if has_pair_sign else None
    prev_yt = st.yt.clone()
    prev_act_pub = torch.zeros(B, nmv, device=device, dtype=torch.float32)
    pol_state: Optional[PolicyStateM2] = None

    # Keep rollout buffers on GPU to eliminate 25,000+ per-step PCIe D2H sync stalls!
    # Scale the buffer cap for high-VRAM datacenter GPUs (>=40 GB, e.g. G4 96 GB Blackwell).
    est_edge_elems = B * steps * ncv * nmv
    max_edge_elems = (
        200_000_000
        if (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 40 * (1024 ** 3))
        else 40_000_000
    )
    buf_dev = device if (device.type == "cuda" and est_edge_elems <= max_edge_elems) else torch.device("cpu")
    has_unp_sim = bool(unp_sim.any().item())

    cv_obs_seq = torch.zeros(B, steps, ncv, CF_M2, dtype=torch.float16, device=buf_dev)
    pol_raw = getattr(policy, "_orig_mod", policy)
    mv_dim_pol = int(getattr(pol_raw, "d_mv_in", MF_M2))
    use_nom_slew_pol = getattr(pol_raw, "slew_coord_version", SLEW_COORD_CAPPED_V1) == SLEW_COORD_NOMINAL_V2
    mv_obs_seq = torch.zeros(B, steps, nmv, mv_dim_pol, dtype=torch.float16, device=buf_dev)
    pair_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    cm_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    mm_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=buf_dev)
    dual_mv_seq = torch.zeros(B, steps, nmv, dtype=torch.bool, device=buf_dev)
    s_sign_seq = torch.ones(B, steps, nmv, dtype=torch.int8, device=buf_dev)
    cap_unobs_seq = torch.zeros(B, steps, nmv, dtype=torch.bool, device=buf_dev)
    ep_pair_is_signed = bool(has_pair_sign)
    oracle_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=buf_dev)
    oracle_plan_seq = torch.zeros(B, steps, nmv, 5, dtype=torch.float16, device=buf_dev)
    a_exec_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=buf_dev)

    keff_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    sprof_seq = torch.zeros(B, steps, ncv, nmv, 4, dtype=torch.float16, device=buf_dev)
    is_rhp_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    is_frozen_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    is_stuck_seq = torch.zeros(B, steps, nmv, dtype=torch.float16, device=buf_dev)
    integ_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    err_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    zon_viol_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    log_stiff_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    dy_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    yt_bandf_seq = torch.zeros(B, steps, ncv, dtype=torch.float32, device=buf_dev)
    cv_val_seq = torch.zeros(B, steps, ncv, dtype=torch.float32, device=buf_dev)
    cv_band_seq = torch.ones(B, steps, ncv, dtype=torch.float32, device=buf_dev)
    cv_frame_seq = torch.zeros(B, steps, ncv, dtype=torch.int16, device=buf_dev)
    cv_age_seq = torch.zeros(B, steps, ncv, dtype=torch.float32, device=buf_dev)
    mv_ach_known_seq = torch.zeros(B, steps, nmv, dtype=torch.bool, device=buf_dev)
    mv_du_real_seq = torch.zeros(B, steps, nmv, dtype=torch.float32, device=buf_dev)
    mv_du_real_valid_seq = torch.zeros(B, steps, nmv, dtype=torch.bool, device=buf_dev)
    tol_over_band_seq = torch.ones(B, steps, ncv, dtype=torch.float32, device=buf_dev)
    dd_norm_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16, device=buf_dev)
    inflight_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)
    dist_eff_seq = torch.zeros(B, steps, ncv, dtype=torch.float16, device=buf_dev)

    raw_loss_sum = torch.zeros(B, dtype=torch.float32, device=sim_dev)
    step_losses_buf = torch.zeros(B, steps, dtype=torch.float32, device=buf_dev)
    alive_before_seq = torch.zeros(B, steps, dtype=torch.bool, device=buf_dev)
    alive_after_seq = torch.zeros(B, steps, dtype=torch.bool, device=buf_dev)
    u_cmd_moved_seq = torch.zeros(B, steps, dtype=torch.bool, device=buf_dev)
    u_cmd_moved_bit_seq = torch.zeros(B, steps, dtype=torch.bool, device=buf_dev)
    xv_real_moved_seq = torch.zeros(B, steps, dtype=torch.bool, device=buf_dev)
    xv_real_moved_bit_seq = torch.zeros(B, steps, dtype=torch.bool, device=buf_dev)
    first_term_k = torch.full((B,), steps, dtype=torch.long, device=sim_dev)
    term_cause = torch.zeros(B, dtype=torch.int8, device=sim_dev)  # bitmask: TERM_CAUSE_TRIP=1, TERM_CAUSE_FAIL=2, BOTH=3
    dead = torch.zeros(B, dtype=torch.bool, device=sim_dev)

    eff_k = min(max(6, fork_k), 8) if is_mech else max(6, fork_k)
    eff_h = min(fork_horizon, 160) if is_mech else (int(fork_horizon_48) if ncv >= 48 else int(fork_horizon))
    eff_fb = min(B, fork_batch if sim_dev.type == "cuda" else max(2, fork_batch // 2)) if is_mech else min(B, fork_batch)

    # Zero-replay PolicyStateM2 crisis grid (at most 4 grid snapshots, offloaded cleanly to CPU if large/WDDM!)
    max_k0 = max(0, steps - eff_h)
    grid_stride = max(64, int(math.ceil(max(1, max_k0) / 3.0 / 32.0)) * 32) if max_k0 > 0 else 64
    fork_steps: set[int] = set()
    if do_tree and mode == "policy" and steps >= 64 and n_forks > 0:
        fork_steps = set(range(0, max_k0 + 1, grid_stride))
        fork_steps.add(0)
    snaps: list[dict[str, Any]] = []
    # Always offload full-batch PolicyStateM2 crisis snapshots to CPU: holding 3-4 copies of
    # B-sized multi-layer KV ring caches on GPU costs 5-12 GB VRAM on 24x10/48x20 rollouts while
    # only `fork_batch` (2-8) units are ever restored back to GPU during Tree-RL branching.
    snap_pol_dev = torch.device("cpu")

    nb = int((1, 4, 8, 16)[int(torch.randint(0, 4, (1,), generator=rng).item())])
    nb_orc = min(nb, 4)
    orc_jit_std = 0.045 / math.sqrt(max(1.0, float(nmv) / 5.0))
    probe_len = min(max(24, 4 * nmv), max(32, blind_probe_steps))
    post_start = min(steps - 1, switch_k + probe_len)
    st_post_probe: Optional[SimState] = None
    eps_blk = torch.zeros(B, nmv, device=device)
    eps_orc = torch.zeros(B, nmv, device=device)
    skip_pol_in_oracle = bool(turbo_oracle_skip_pol) and (mode == "oracle_noisy")
    turbo_pr_order: Optional[torch.Tensor] = None
    turbo_pr_nact: Optional[torch.Tensor] = None
    turbo_pr_tied: Optional[torch.Tensor] = None
    turbo_pr_len: Optional[torch.Tensor] = None

    policy.eval()
    t_base0 = time.time()
    cur_has_dual_cache: Optional[bool] = None
    for k in range(steps):
        if switch_k > 0 and k == switch_k:
            # Seamless live plant switch WITHOUT resetting pol_state -> teaches online forgetting & rapid re-ID!
            cur_batch = batch
            st = hflash.reset(cur_batch)
            prev_yt = st.yt.clone()
            oracle.reset(cur_batch)
            if has_pair_sign:
                ep_pair_sign = _build_commissioning_pair_sign(cur_batch, st, oracle)
            dead.zero_()
            raw_loss_sum.zero_()
            first_term_k.fill_(steps)
            term_cause.zero_()
            cur_has_dual_cache = None

        k_env = (k - switch_k) if (switch_k > 0 and k >= switch_k) else k
        if (
            mode == "oracle_noisy"
            and st_post_probe is None
            and k == post_start
            and bool((~told_sim).any())
        ):
            st_post_probe = st.clone()
        if k in fork_steps:
            snaps.append(
                {
                    "k0": int(k),
                    "st": st.clone(),
                    "pol_st": _snapshot_policy_state(policy, pol_state, dst_device=snap_pol_dev) if (k > 0 and pol_state is not None) else None,
                    "prev_act": prev_act_pub.cpu().clone(),
                    "dead_so_far": dead.clone(),
                }
            )

        obs_raw = hflash.observe(cur_batch, st, k_env, units="normalized", unpaired=False)
        if has_pair_sign and ep_pair_sign is not None:
            obs = dict(obs_raw)
            leg_pair = obs_raw["pairing"] * keep_pair[:, None, None] * ep_pair_keep
            leg_gs = obs_raw["gain_sign"] * keep_pair[:, None]
            leg_ps = leg_pair * leg_gs[:, None, :]
            obs["pair_sign"] = torch.where(use_ps[:, None, None], ep_pair_sign, leg_ps)
            obs["pairing"] = torch.where(use_ps[:, None, None], ep_pair_sign.abs(), leg_pair)
            obs["gain_sign"] = torch.where(zero_gs_ps[:, None], torch.zeros_like(leg_gs), leg_gs)
        elif has_unp_sim or has_pair_drop:
            obs = dict(obs_raw)
            obs["pairing"] = obs_raw["pairing"] * keep_pair[:, None, None] * ep_pair_keep
            obs["gain_sign"] = obs_raw["gain_sign"] * keep_pair[:, None]
        else:
            obs = obs_raw

        cv_meas_k, cv_band_meas_k = _extract_public_fixed_origin_cv(cur_batch, st, k_env, device=device)
        cv_frame_val = 1 if (switch_k > 0 and k >= switch_k) else 0
        cv_frame_k = torch.full((B, ncv), cv_frame_val, device=device, dtype=torch.long)
        cv_age_k = obs_raw["cv_age"].to(device=device, dtype=torch.float32)
        cv_f, mv_f, pair, cm, mm, s_sign, dual_mv_k, pair_is_signed_k = encode_public_obs_m2_dual(
            obs, prev_act_pub, device=device, dtype=torch.float32, units="normalized",
            mv_dim=mv_dim_pol, use_nominal_slew=use_nom_slew_pol,
        )
        ep_pair_is_signed = bool(pair_is_signed_k)
        priv = extract_privileged_snapshot(cur_batch, st, prev_yt, k_env, told_mask=told_dev, s_sign=s_sign, device=device)
        fr_cv, st_mv = extract_fault_targets_m2(cur_batch, st, k_env, device=device)

        if k % nb == 0:
            eps_blk = torch.randn(B, nmv, device=device)
        if k % nb_orc == 0:
            eps_orc = torch.randn(B, nmv, device=device)

        cap_unobs_k: Optional[torch.Tensor] = None
        if cur_batch.cap is not None:
            cap_on_cur = cur_batch.cap.active_at(k_env)
            cap_vis_cur = oracle._observable_cap_mask(cur_batch, st, k_env)
            cap_unobs_phys = (cap_on_cur & (~cap_vis_cur)).to(dtype=torch.float32)
            if cur_batch.mv_perm is not None:
                cap_unobs_pub = permute_action(cap_unobs_phys, cur_batch.mv_perm) > 0.5
            else:
                cap_unobs_pub = cap_unobs_phys > 0.5
            cap_unobs_k = cap_unobs_pub.to(device=buf_dev)

        a_o_can: Optional[torch.Tensor] = None
        if use_oracle:
            a_o_can, a_o_plan = oracle.query(cur_batch, st, k_env, s_sign, mm)
            oracle_can_seq[:, k] = a_o_can.to(device=buf_dev)
            oracle_plan_seq[:, k] = a_o_plan.half().to(device=buf_dev)
            a_o_can = a_o_can.to(device=device)
        else:
            oracle.ensure_linearized(cur_batch, st, k_env)

        if mode == "prbs":
            if k % max(4, nb) == 0:
                eps_blk = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
                    0.15 + 0.40 * torch.rand(B, 1, device=device)
                )
            a_can = eps_blk.clamp(-1.0, 1.0) * mm
        elif skip_pol_in_oracle and a_o_can is not None:
            # Zero-policy Turbo Oracle rollout (~50x faster!): told units follow size-scaled crisp jittered Oracle;
            # unpaired units run equivariant active-MV probing (k_env < probe_len_b) then crisp Oracle tracking (#167)!
            a_jit = (a_o_can + orc_jit_std * eps_orc).clamp(-1.0, 1.0) * mm
            if bool((~told_dev).any()):
                if turbo_pr_order is None:
                    turbo_pr_order, turbo_pr_nact, turbo_pr_tied = _equivariant_probe_order(mv_f, mm)
                    turbo_pr_len = (4 * turbo_pr_nact).clamp_max(probe_len)
                assert turbo_pr_nact is not None and turbo_pr_tied is not None and turbo_pr_len is not None
                in_pr = (~told_dev) & (k_env < turbo_pr_len)
                a_unp = (0.85 * a_o_can + (1.6 * orc_jit_std) * eps_orc).clamp(-1.0, 1.0) * mm
                if bool(in_pr.any().item()):
                    a_pr_raw, _ = _equivariant_probe_action(turbo_pr_order, turbo_pr_nact, turbo_pr_tied, mm, k_env, block_steps=4, amp=0.25)
                    a_pr_jit = (a_pr_raw + 0.03 * eps_orc).clamp(-1.0, 1.0) * mm
                    a_unp = torch.where(in_pr[:, None], a_pr_jit, a_unp)
                a_can = torch.where(told_dev[:, None], a_jit, a_unp)
            else:
                a_can = a_jit
        else:
            if cur_has_dual_cache is None:
                cur_has_dual_cache = bool(dual_mv_k.any().item())
                just_switched = switch_k > 0 and k == switch_k
            else:
                just_switched = False
            st_already_dual = (
                pol_state is not None
                and pol_state.pipe is not None
                and int(pol_state.pipe.mv_ring.shape[1]) == 2 * nmv
            )
            if cur_has_dual_cache or st_already_dual:
                step_kw: dict[str, Any] = dict(
                    dual_mv=dual_mv_k, pair_is_signed=pair_is_signed_k,
                    canonical_sign=s_sign, force_dual=True,
                )
            elif just_switched:
                step_kw = dict(
                    dual_mv=dual_mv_k, pair_is_signed=pair_is_signed_k,
                    canonical_sign=s_sign, force_dual=False,
                )
            else:
                step_kw = dict(
                    dual_mv=dual_mv_k, pair_is_signed=pair_is_signed_k,
                    canonical_sign=s_sign, force_dual=False, known_no_dual=True,
                )
            if _is_m3(policy):
                step_kw["cv_value"] = cv_meas_k
                step_kw["cv_band"] = cv_band_meas_k
                step_kw["cv_frame_id"] = cv_frame_k
                step_kw["cv_age_steps"] = cv_age_k
                if obs_raw.get("mv_ach_known") is not None:
                    ak_k = (obs_raw["mv_ach_known"].to(device=device, dtype=torch.float32) > 0.5).to(torch.float32) * mm
                elif obs_raw.get("mv_achieved") is not None:
                    ak_k = mm
                else:
                    ak_k = torch.zeros_like(mm)
                step_kw["mv_ach_known"] = ak_k
                if obs_raw.get("mv_achieved") is not None and obs_raw.get("mv_prev_achieved") is not None:
                    pak_k = (
                        (obs_raw["mv_prev_ach_known"].to(device=device, dtype=torch.float32) > 0.5).to(torch.float32) * ak_k
                        if obs_raw.get("mv_prev_ach_known") is not None
                        else ak_k
                    )
                    slew_den_k, den_ok_k = resolve_mv_unit_slew(
                        obs_raw, use_nominal_slew=use_nom_slew_pol, device=device, dtype=torch.float32
                    )
                    pak_k = pak_k * den_ok_k.to(dtype=torch.float32)
                    dur_k = (
                        torch.where(
                            den_ok_k,
                            (obs_raw["mv_achieved"].to(device=device, dtype=torch.float32) - obs_raw["mv_prev_achieved"].to(device=device, dtype=torch.float32))
                            / slew_den_k,
                            torch.zeros_like(slew_den_k),
                        )
                    ) * s_sign * pak_k
                    step_kw["mv_du_real"] = dur_k
                    step_kw["mv_du_real_valid"] = pak_k
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu, log_std, _, _, _, pol_state = policy.forward_step(
                    cv_f, mv_f, pair, cm, mm, pol_state, **step_kw
                )
            mu_f = mu.float()
            std_f = log_std.float().exp()
            blind_early = (~told_dev) & (k_env < blind_probe_steps)
            sigma = torch.where(blind_early[:, None], torch.full_like(std_f, float(blind_probe_std)), std_f * float(base_noise_scale))
            a_pol_can = torch.tanh((mu_f + sigma * eps_blk).clamp(-4.0, 4.0)) * mm
            if mode == "oracle_noisy" and a_o_can is not None:
                a_jit = (a_o_can + orc_jit_std * eps_orc).clamp(-1.0, 1.0) * mm
                a_can = torch.where(told_dev[:, None], a_jit, a_pol_can)
            else:
                a_can = a_pol_can

        a_pub_dev = a_can * s_sign
        prev_yt = st.yt.clone()
        u_before_step = st.u.clone()
        xv_before_step = st.xv.clone()
        alive_before_seq[:, k] = (~dead).to(device=buf_dev)
        st, out = hflash.step(cur_batch, st, a_pub_dev.to(device=sim_dev, dtype=cur_batch.dtype), k_env, guard_mode=step_gm)
        prev_act_pub = a_pub_dev
        u_cmd_moved_seq[:, k] = ((st.u - u_before_step).abs() > 1e-6).any(dim=-1).to(device=buf_dev)
        u_cmd_moved_bit_seq[:, k] = (st.u != u_before_step).any(dim=-1).to(device=buf_dev)
        xv_real_moved_seq[:, k] = ((st.xv - xv_before_step).abs() > 1e-6).any(dim=-1).to(device=buf_dev)
        xv_real_moved_bit_seq[:, k] = (st.xv != xv_before_step).any(dim=-1).to(device=buf_dev)

        newly_dead = (~dead) & (out.fail | out.trip)
        if k >= switch_k:
            first_term_k = torch.where(newly_dead, torch.full_like(first_term_k, k), first_term_k)
            cause_now = (
                out.trip.to(torch.int8) * TERM_CAUSE_TRIP + out.fail.to(torch.int8) * TERM_CAUSE_FAIL
            )
            term_cause = torch.where(newly_dead, cause_now, term_cause)
        dead = dead | out.fail | out.trip
        alive_after_seq[:, k] = (~dead).to(device=buf_dev)
        l_step = out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
        l_eff = torch.where(dead, torch.full_like(l_step, L_FAIL), l_step)
        if k >= switch_k:
            raw_loss_sum += l_eff
        step_losses_buf[:, k] = l_eff.to(device=buf_dev)

        cv_obs_seq[:, k] = cv_f.half().to(device=buf_dev)
        mv_obs_seq[:, k] = mv_f.half().to(device=buf_dev)
        pair_seq[:, k] = pair.half().to(device=buf_dev)
        cm_seq[:, k] = cm.half().to(device=buf_dev)
        mm_seq[:, k] = mm.half().to(device=buf_dev)
        dual_mv_seq[:, k] = dual_mv_k.to(device=buf_dev)
        s_sign_seq[:, k] = torch.where(s_sign < 0, -1, 1).to(device=buf_dev, dtype=torch.int8)
        if cap_unobs_k is not None:
            cap_unobs_seq[:, k] = cap_unobs_k
        a_exec_seq[:, k] = a_can.half().to(device=buf_dev)

        sr_t = oracle.extract_step_response_targets(cur_batch, s_sign, mm, k_env)
        if sr_t is not None:
            g_loc, s_pr, rhp_m = sr_t
            keff_seq[:, k] = g_loc.half().to(device=buf_dev)
            sprof_seq[:, k] = s_pr.half().to(device=buf_dev)
            is_rhp_seq[:, k] = rhp_m.half().to(device=buf_dev)
        else:
            keff_seq[:, k] = priv["k_eff_raw"].half().to(device=buf_dev)
        is_frozen_seq[:, k] = fr_cv.half().to(device=buf_dev)
        is_stuck_seq[:, k] = st_mv.half().to(device=buf_dev)
        integ_seq[:, k] = priv["integ"].half().to(device=buf_dev)
        err_true_seq[:, k] = priv["err_true"].half().to(device=buf_dev)
        zon_viol_seq[:, k] = (priv["p_cv"][..., 2] + priv["p_cv"][..., 3]).half().to(device=buf_dev)
        log_stiff_seq[:, k] = priv["p_cv"][..., 13].half().to(device=buf_dev)
        dy_true_seq[:, k] = priv["dy_true"].half().to(device=buf_dev)
        yt_bandf_seq[:, k] = priv["yt_bandf"].to(device=buf_dev)
        cv_val_seq[:, k] = cv_meas_k.to(device=buf_dev, dtype=torch.float32)
        cv_band_seq[:, k] = cv_band_meas_k.to(device=buf_dev, dtype=torch.float32)
        cv_frame_seq[:, k] = cv_frame_val
        cv_age_seq[:, k] = cv_age_k.to(device=buf_dev, dtype=torch.float32)
        if obs_raw.get("mv_ach_known") is not None:
            ak_b_k = (obs_raw["mv_ach_known"].to(device=buf_dev) > 0.5) & (mm.to(device=buf_dev) > 0.5)
        elif obs_raw.get("mv_achieved") is not None:
            ak_b_k = mm.to(device=buf_dev) > 0.5
        else:
            ak_b_k = torch.zeros((B, nmv), dtype=torch.bool, device=buf_dev)
        mv_ach_known_seq[:, k] = ak_b_k
        if obs_raw.get("mv_achieved") is not None and obs_raw.get("mv_prev_achieved") is not None:
            pak_b_k = (
                (obs_raw["mv_prev_ach_known"].to(device=buf_dev) > 0.5) & ak_b_k
                if obs_raw.get("mv_prev_ach_known") is not None
                else ak_b_k
            )
            slew_den_bk, den_ok_bk = resolve_mv_unit_slew(
                obs_raw, use_nominal_slew=use_nom_slew_pol, device=buf_dev, dtype=torch.float32
            )
            pak_b_k = pak_b_k & den_ok_bk
            mv_du_real_valid_seq[:, k] = pak_b_k
            mv_du_real_seq[:, k] = (
                torch.where(
                    den_ok_bk,
                    (obs_raw["mv_achieved"].to(device=buf_dev, dtype=torch.float32) - obs_raw["mv_prev_achieved"].to(device=buf_dev, dtype=torch.float32))
                    / slew_den_bk,
                    torch.zeros_like(slew_den_bk),
                )
            ) * s_sign.to(device=buf_dev, dtype=torch.float32) * pak_b_k.to(torch.float32)
        else:
            mv_du_real_valid_seq[:, k] = False
            mv_du_real_seq[:, k] = 0.0
        tol_over_band_seq[:, k] = (
            obs_raw["cv_tol"].to(dtype=torch.float32) / obs_raw["cv_band"].to(dtype=torch.float32).clamp_min(1e-12)
        ).to(device=buf_dev)
        dd_norm_seq[:, k] = priv["dd_norm"].half().to(device=buf_dev)
        inflight_seq[:, k] = priv["p_cv"][..., 10].half().to(device=buf_dev)
        dist_eff_seq[:, k] = priv["p_cv"][..., 12].half().to(device=buf_dev)

        if device.type == "cuda" and cuda_sync_every > 0 and ((k + 1) % cuda_sync_every == 0):
            _cuda_sync_yield(device, wddm_yield_ms)

    # Single bulk GPU -> CPU transfer at episode end (zero per-step sync overhead!)
    if buf_dev.type != "cpu":
        cv_obs_seq = cv_obs_seq.cpu()
        mv_obs_seq = mv_obs_seq.cpu()
        pair_seq = pair_seq.cpu()
        cm_seq = cm_seq.cpu()
        mm_seq = mm_seq.cpu()
        dual_mv_seq = dual_mv_seq.cpu()
        s_sign_seq = s_sign_seq.cpu()
        cap_unobs_seq = cap_unobs_seq.cpu()
        oracle_can_seq = oracle_can_seq.cpu()
        oracle_plan_seq = oracle_plan_seq.cpu()
        a_exec_seq = a_exec_seq.cpu()
        keff_seq = keff_seq.cpu()
        sprof_seq = sprof_seq.cpu()
        is_rhp_seq = is_rhp_seq.cpu()
        is_frozen_seq = is_frozen_seq.cpu()
        is_stuck_seq = is_stuck_seq.cpu()
        integ_seq = integ_seq.cpu()
        err_true_seq = err_true_seq.cpu()
        zon_viol_seq = zon_viol_seq.cpu()
        log_stiff_seq = log_stiff_seq.cpu()
        dy_true_seq = dy_true_seq.cpu()
        yt_bandf_seq = yt_bandf_seq.cpu()
        cv_val_seq = cv_val_seq.cpu()
        cv_band_seq = cv_band_seq.cpu()
        cv_frame_seq = cv_frame_seq.cpu()
        cv_age_seq = cv_age_seq.cpu()
        mv_ach_known_seq = mv_ach_known_seq.cpu()
        mv_du_real_seq = mv_du_real_seq.cpu()
        mv_du_real_valid_seq = mv_du_real_valid_seq.cpu()
        tol_over_band_seq = tol_over_band_seq.cpu()
        dd_norm_seq = dd_norm_seq.cpu()
        inflight_seq = inflight_seq.cpu()
        dist_eff_seq = dist_eff_seq.cpu()
        alive_before_seq = alive_before_seq.cpu()
        alive_after_seq = alive_after_seq.cpu()
        u_cmd_moved_seq = u_cmd_moved_seq.cpu()
        u_cmd_moved_bit_seq = u_cmd_moved_bit_seq.cpu()
        xv_real_moved_seq = xv_real_moved_seq.cpu()
        xv_real_moved_bit_seq = xv_real_moved_bit_seq.cpu()
        step_losses_cpu = step_losses_buf.cpu()
        del step_losses_buf
    else:
        step_losses_cpu = step_losses_buf

    dt_base = time.time() - t_base0
    del pol_state
    if device.type == "cuda":
        _cuda_sync_yield(device, wddm_yield_ms)
        if wddm_yield_ms <= 0.0:
            _maybe_trim_cuda_cache(device, frac=0.85)

    mean_loss = raw_loss_sum / float(eval_steps_main)
    score_est = (100.0 * (hold_scale - mean_loss) / hold_scale.clamp_min(1.0)).clamp(-100.0, 110.0)
    oracle_gate = torch.ones(B, dtype=torch.float32)
    oracle_verified = torch.zeros(B, dtype=torch.bool)
    oracle_full_verified = torch.zeros(B, dtype=torch.bool)
    oracle_post_verified = torch.zeros(B, dtype=torch.bool)
    hold_full_raw_cpu = hold_full_raw.cpu()
    post_off_main = max(0, min(eval_steps_main - 1, post_start - switch_k))
    hold_post_cont_raw_cpu = (
        hold_steps_main[:, post_off_main:].mean(dim=1).cpu()
        if hold_steps_main is not None
        else hold_full_raw_cpu.clone()
    )
    if mode == "oracle_noisy":
        # Unclamped, matched-horizon, matched-start Hold verification (#239):
        # - Full-episode value (`oracle_full_verified`): compares full main rollout from t=0 against
        #   unclamped full-horizon Hold from t=0.
        # - Post-probe continuation eligibility (`oracle_post_verified`): for unpaired units, branches
        #   an exact Hold continuation from the SAME post-probe state `st_post_probe` over `[post_start, steps)`
        #   so probe exploration cost and post-probe continuation quality are cleanly separated.
        dead_cpu = dead.cpu()
        told_cpu = told_sim.cpu()
        mean_loss_cpu = mean_loss.cpu()
        post_loss_cpu = step_losses_cpu[:, post_start:].mean(dim=1)
        if st_post_probe is not None and bool((~told_sim).any()):
            unp_idx = (~told_sim).nonzero().flatten()
            post_steps = max(1, steps - post_start)
            hp_sub, _ = _hold_rollout_losses(
                batch.select_units(unp_idx),
                steps=post_steps,
                st0=slice_sim_state(st_post_probe, unp_idx),
                k0=post_start - switch_k,
                guard_mode=step_gm,
            )
            hold_post_cont_raw_cpu = hold_post_cont_raw_cpu.clone()
            hold_post_cont_raw_cpu.index_copy_(0, unp_idx.cpu(), hp_sub.mean(dim=1).cpu())
        full_thresh = torch.where(told_cpu, torch.full((B,), 0.85), torch.full((B,), 0.95))
        oracle_full_verified = (~dead_cpu) & (mean_loss_cpu < full_thresh * hold_full_raw_cpu)
        oracle_post_verified = torch.where(
            told_cpu,
            oracle_full_verified,
            (~dead_cpu) & (post_loss_cpu < 0.95 * hold_post_cont_raw_cpu),
        )
        ok_b = torch.where(told_cpu, oracle_full_verified, oracle_post_verified)
        oracle_gate = torch.where(ok_b, oracle_gate, torch.zeros_like(oracle_gate))
        oracle_verified = ok_b

    # Selective Crisis-Only Tree Gate: skip tree forks when ALL units are already >=88 & safe & told!
    if snaps and skip_easy_tree_thresh > 0.0:
        need_rl = ((score_est < float(skip_easy_tree_thresh)) | dead | unp_sim)
        if not bool(need_rl.any()):
            snaps = []

    # Adaptive pre-crisis fork selection
    if len(snaps) > 1:
        snaps_by_k0 = {int(s["k0"]): s for s in snaps}
        avail_nz = sorted(k0 for k0 in snaps_by_k0.keys() if k0 > 0)
        max_grid = avail_nz[-1] if avail_nz else 0
        hs_cpu = hold_scale.cpu().clamp_min(0.5)
        sc_cpu = score_est.cpu()
        bucket_mass: dict[int, float] = {k0: 0.0 for k0 in avail_nz}
        bucket_units: dict[int, list[int]] = {k0: [] for k0 in avail_nz}
        for bi in range(B):
            ls_b = step_losses_cpu[bi]
            tr_idx = (ls_b >= 0.9 * L_FAIL).nonzero().flatten()
            if tr_idx.numel() > 0:
                t_c = int(tr_idx[0].item())
            else:
                r16 = F.avg_pool1d(ls_b[None, None, :], min(16, steps), stride=1)[0, 0]
                bad_idx = (r16 > 1.4 * float(hs_cpu[bi].item())).nonzero().flatten()
                t_c = int(bad_idx[0].item()) if bad_idx.numel() > 0 else int(r16.argmax().item())
            k_pre = min(max_grid, max(0, ((t_c - 24) // grid_stride) * grid_stride))
            if k_pre in bucket_mass:
                w_u = max(1.0, 80.0 - float(sc_cpu[bi].item())) + (60.0 if tr_idx.numel() > 0 else 0.0)
                bucket_mass[k_pre] += w_u
                bucket_units[k_pre].append(bi)
        picked_k0 = [0]
        for kk in sorted(avail_nz, key=lambda kk: (-bucket_mass[kk], kk)):
            if len(picked_k0) >= n_forks:
                break
            if bucket_mass[kk] > 0.0:
                picked_k0.append(kk)
        if len(picked_k0) < n_forks and avail_nz:
            for frac in (0.5, 0.75, 0.33, 0.67):
                if len(picked_k0) >= n_forks:
                    break
                cand_k = avail_nz[min(len(avail_nz) - 1, int(round(frac * (len(avail_nz) - 1))))]
                if cand_k not in picked_k0:
                    picked_k0.append(cand_k)
        snaps = [dict(snaps_by_k0[kk], crisis_units=set(bucket_units.get(kk, ()))) for kk in sorted(picked_k0)]

    # ------------------------------------------------------------------
    # Long-Horizon Structured Counterfactual Cloned-Tree RL Rollouts
    # ------------------------------------------------------------------
    t_tree0 = time.time()
    tree_records: list[dict[str, Any]] = []
    tree_env_steps = 0
    oracle_gap_vals: list[float] = []
    win_rate_vals: list[float] = []

    for snap in snaps:
        k0 = int(snap["k0"])
        H_f = min(eff_h, max(16, steps - k0))
        if H_f < 16:
            continue

        alive_k0 = (~snap["dead_so_far"]).cpu()
        if not bool(alive_k0.any()):
            continue
        crisis_u = snap.get("crisis_units") or set()
        crisis_bonus = torch.tensor([80.0 if ci in crisis_u else 0.0 for ci in range(B)], dtype=torch.float32)
        prio = -score_est.cpu() + 45.0 * unp_sim.cpu().float() + crisis_bonus
        prio = torch.where(alive_k0, prio, torch.full_like(prio, -1e9))
        n_pick = min(eff_fb, int(alive_k0.sum().item()))
        idx_b = torch.topk(prio, k=n_pick).indices.sort().values

        Bf = int(idx_b.numel())
        K = int(eff_k)
        K_pol = K - 1  # g=0..K-2 are policy/counterfactuals; g=K-1 is pure AdaptiveCausalOracleM2
        BK = Bf * K
        rep_idx = idx_b.repeat_interleave(K)

        sub_batch = batch.select_units(rep_idx)
        sub_st = slice_sim_state(snap["st"], rep_idx)
        sub_unp_sim = unp_sim[rep_idx.to(sim_dev)]
        sub_told_sim = ~sub_unp_sim
        sub_keep_pair = sub_told_sim.to(dtype=sub_batch.dtype)
        sub_ep_pair_keep = ep_pair_keep[rep_idx.to(sim_dev)]
        sub_use_ps = use_ps[rep_idx.to(sim_dev)] if has_pair_sign else None
        sub_zero_gs_ps = zero_gs_ps[rep_idx.to(sim_dev)] if has_pair_sign else None
        sub_ep_pair_sign = ep_pair_sign[rep_idx.to(sim_dev)] if (has_pair_sign and ep_pair_sign is not None) else None
        sub_told_dev = sub_told_sim.to(device=device)

        pol_mask_bk = (torch.arange(BK) % K) < K_pol
        pol_idx_bk = pol_mask_bk.nonzero().flatten()
        pol_idx_dev = pol_idx_bk.to(device=device)

        # Zero-replay exact PolicyStateM2 expansion from direct snapshot (eliminates 256..448 serial replay steps!)
        if k0 > 0:
            if snap.get("pol_st") is not None:
                sub_pol_st = _clone_expand_policy_state(
                    policy, snap["pol_st"], idx_b, K_pol, B_orig=B, N=N_tok, dst_device=device
                )
            else:
                st_rec: Any = None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    for kr in range(k0):
                        rec_kw: dict[str, Any] = dict(
                            dual_mv=dual_mv_seq[idx_b, kr].to(device=device, dtype=torch.bool),
                            pair_is_signed=ep_pair_is_signed,
                            canonical_sign=s_sign_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                        )
                        if _is_m3(policy):
                            rec_kw["cv_value"] = cv_val_seq[idx_b, kr].to(device=device, dtype=torch.float32)
                            rec_kw["cv_band"] = cv_band_seq[idx_b, kr].to(device=device, dtype=torch.float32)
                            rec_kw["cv_frame_id"] = cv_frame_seq[idx_b, kr].to(device=device, dtype=torch.long)
                            rec_kw["cv_age_steps"] = cv_age_seq[idx_b, kr].to(device=device, dtype=torch.float32)
                            rec_kw["mv_ach_known"] = mv_ach_known_seq[idx_b, kr].to(device=device, dtype=torch.float32)
                            rec_kw["mv_du_real"] = mv_du_real_seq[idx_b, kr].to(device=device, dtype=torch.float32)
                            rec_kw["mv_du_real_valid"] = mv_du_real_valid_seq[idx_b, kr].to(device=device, dtype=torch.float32)
                        _, _, _, _, _, st_rec = policy.forward_step(
                            cv_obs_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            mv_obs_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            pair_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            cm_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            mm_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                            st_rec,
                            **rec_kw,
                        )
                sub_pol_st = _clone_expand_policy_state(policy, st_rec, torch.arange(Bf, dtype=torch.long), K_pol, B_orig=Bf, N=N_tok, dst_device=device)
                del st_rec
        else:
            sub_pol_st = None
        snap["pol_st"] = None
        prev_act_pol = snap["prev_act"][idx_b].to(device=device).repeat_interleave(K_pol, dim=0).clone()

        # Oracle runs ONLY on hybrid branch (K-2) and pure Oracle branch (K-1) -> 2*Bf units
        orc_mask_bk = (torch.arange(BK) % K) >= (K - 2)
        orc_idx_sim = orc_mask_bk.nonzero().flatten().to(sim_dev)
        orc_batch = sub_batch.select_units(orc_idx_sim)
        orc_ctl = AdaptiveCausalOracleM2(
            horizon=80,
            replan_every=replan_every,
            relinearize_every=relinearize_every,
            calm_sync_every=calm_sync_every,
            move_suppression=move_suppression,
            damped_move_suppression=damped_move_suppression,
        )
        orc_ctl.reset(orc_batch)

        # Structured branch roles (for K=8, K_pol=7):
        #   g=0: det | g=1,2,3: corr Gaussian (blk=1,8,32) | g=4: Gentle-0.4x / MV-Drop
        #   g=5: Safe-Hold | g=6: Hybrid-Oracle (told) OR Ortho-Active-Probe (unpaired, k0=0)
        has_struct = K_pol >= 7
        gentle_g = K_pol - 3 if has_struct else -1
        hold_g = K_pol - 2 if K_pol >= 5 else -1
        hyb_g = K_pol - 1
        n_ppo_br = gentle_g if has_struct else (hold_g if hold_g >= 2 else max(2, K_pol - 1))

        blk_choices = (1, 8, 32, 4, 16)
        br_ids_pol = torch.arange(K_pol, device=device).repeat(Bf)
        br_blk = torch.tensor(
            [1 if g == 0 else blk_choices[(g - 1) % len(blk_choices)] for g in range(K_pol)],
            device=device,
            dtype=torch.long,
        ).repeat(Bf)
        eps_br = torch.randn(Bf * K_pol, nmv, device=device)

        # For g=4 (gentle/drop): half units get 0.40x RHP-gentle damping, half get 1-MV zero-drop reroute
        unit_ids_pol = torch.arange(Bf, device=device).repeat_interleave(K_pol)
        use_mv_drop = (unit_ids_pol % 2 == 1) & (nmv >= 2)
        drop_mv_j = torch.randint(0, nmv, (Bf,), generator=rng).to(device).repeat_interleave(K_pol)

        max_br_elems = (
            150_000_000
            if (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 40 * (1024 ** 3))
            else 25_000_000
        )
        br_buf_dev = device if (device.type == "cuda" and (Bf * K_pol * H_f * ncv * nmv) <= max_br_elems) else torch.device("cpu")
        has_sub_unp_sim = bool(sub_unp_sim.any().item())
        br_cv = torch.zeros(Bf * K_pol, H_f, ncv, CF_M2, dtype=torch.float16, device=br_buf_dev)
        br_cv_val = torch.zeros(Bf * K_pol, H_f, ncv, dtype=torch.float32, device=br_buf_dev)
        br_cv_band = torch.ones(Bf * K_pol, H_f, ncv, dtype=torch.float32, device=br_buf_dev)
        br_cv_frame = torch.zeros(Bf * K_pol, H_f, ncv, dtype=torch.int16, device=br_buf_dev)
        br_cv_age = torch.zeros(Bf * K_pol, H_f, ncv, dtype=torch.float32, device=br_buf_dev)
        br_frame_val = 1 if (switch_k > 0 and k0 >= switch_k) else 0
        br_mv_ak = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.bool, device=br_buf_dev)
        br_mv_dur = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_mv_duv = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.bool, device=br_buf_dev)
        br_mv = torch.zeros(Bf * K_pol, H_f, nmv, mv_dim_pol, dtype=torch.float16, device=br_buf_dev)
        br_pair = torch.zeros(Bf * K_pol, H_f, ncv, nmv, dtype=torch.float16, device=br_buf_dev)
        br_cm = torch.zeros(Bf * K_pol, H_f, ncv, dtype=torch.float16, device=br_buf_dev)
        br_mm = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float16, device=br_buf_dev)
        br_dual = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.bool, device=br_buf_dev)
        br_s_sign = torch.ones(Bf * K_pol, H_f, nmv, dtype=torch.int8, device=br_buf_dev)
        br_araw = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_aexec = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_u_cmd = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_xv_real = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32, device=br_buf_dev)
        br_oldlp = torch.zeros(Bf * K_pol, H_f, dtype=torch.float32, device=br_buf_dev)
        br_losses = torch.zeros(BK, H_f, dtype=torch.float32, device=sim_dev)
        br_alive_before = torch.zeros(BK, H_f, dtype=torch.bool, device=sim_dev)
        br_first_term_t = torch.full((BK,), H_f, dtype=torch.long, device=sim_dev)
        br_term_cause = torch.zeros(BK, dtype=torch.int8, device=sim_dev)  # 0=none/truncated, 1=trip, 2=fail
        br_dead = torch.zeros(BK, dtype=torch.bool, device=sim_dev)
        hyb_pr_order: Optional[torch.Tensor] = None
        hyb_pr_nact: Optional[torch.Tensor] = None
        hyb_pr_tied: Optional[torch.Tensor] = None
        hyb_pr_steps: Optional[torch.Tensor] = None
        hyb_tied_steps = torch.zeros((Bf, H_f), dtype=torch.bool, device=device)
        hyb_probe_steps_mask = torch.zeros((Bf, H_f), dtype=torch.bool, device=device)

        sub_has_dual_cache: Optional[bool] = None
        for t in range(H_f):
            kt = k0 + t
            obs_all_raw = hflash.observe(sub_batch, sub_st, kt, units="normalized", unpaired=False)
            if has_pair_sign and sub_ep_pair_sign is not None and sub_use_ps is not None and sub_zero_gs_ps is not None:
                obs_all = dict(obs_all_raw)
                sub_leg_pair = obs_all_raw["pairing"] * sub_keep_pair[:, None, None] * sub_ep_pair_keep
                sub_leg_gs = obs_all_raw["gain_sign"] * sub_keep_pair[:, None]
                sub_leg_ps = sub_leg_pair * sub_leg_gs[:, None, :]
                obs_all["pair_sign"] = torch.where(sub_use_ps[:, None, None], sub_ep_pair_sign, sub_leg_ps)
                obs_all["pairing"] = torch.where(sub_use_ps[:, None, None], sub_ep_pair_sign.abs(), sub_leg_pair)
                obs_all["gain_sign"] = torch.where(sub_zero_gs_ps[:, None], torch.zeros_like(sub_leg_gs), sub_leg_gs)
            elif has_sub_unp_sim or has_pair_drop:
                obs_all = dict(obs_all_raw)
                obs_all["pairing"] = obs_all_raw["pairing"] * sub_keep_pair[:, None, None] * sub_ep_pair_keep
                obs_all["gain_sign"] = obs_all_raw["gain_sign"] * sub_keep_pair[:, None]
            else:
                obs_all = obs_all_raw

            obs_pol = {
                kk: (vv[pol_idx_bk.to(vv.device)] if isinstance(vv, torch.Tensor) and vv.ndim > 0 and vv.shape[0] == BK else vv)
                for kk, vv in obs_all.items()
            }
            cv_p, mv_p, pair_p, cm_p, mm_p, s_sgn_p, dual_p, pis_p = encode_public_obs_m2_dual(
                obs_pol, prev_act_pol, device=device, dtype=torch.float32, units="normalized",
                mv_dim=mv_dim_pol, use_nominal_slew=use_nom_slew_pol,
            )

            if sub_has_dual_cache is None:
                sub_has_dual_cache = bool(dual_p.any().item())
            sub_st_dual = (
                sub_pol_st is not None
                and sub_pol_st.pipe is not None
                and int(sub_pol_st.pipe.mv_ring.shape[1]) == 2 * nmv
            )
            if sub_has_dual_cache or sub_st_dual:
                br_step_kw: dict[str, Any] = dict(
                    dual_mv=dual_p, pair_is_signed=pis_p,
                    canonical_sign=s_sgn_p, force_dual=True,
                )
            else:
                br_step_kw = dict(
                    dual_mv=dual_p, pair_is_signed=pis_p,
                    canonical_sign=s_sgn_p, force_dual=False, known_no_dual=True,
                )
            br_meas_all, br_band_all = _extract_public_fixed_origin_cv(sub_batch, sub_st, kt, device=device)
            br_meas_p = br_meas_all[pol_idx_dev]
            br_band_p = br_band_all[pol_idx_dev]
            br_frame_p = torch.full((Bf * K_pol, ncv), br_frame_val, device=device, dtype=torch.long)
            br_age_p = obs_pol["cv_age"].to(device=device, dtype=torch.float32)
            if _is_m3(policy):
                br_step_kw["cv_value"] = br_meas_p
                br_step_kw["cv_band"] = br_band_p
                br_step_kw["cv_frame_id"] = br_frame_p
                br_step_kw["cv_age_steps"] = br_age_p
                if obs_pol.get("mv_ach_known") is not None:
                    ak_p = (obs_pol["mv_ach_known"].to(device=device, dtype=torch.float32) > 0.5).to(torch.float32) * mm_p
                elif obs_pol.get("mv_achieved") is not None:
                    ak_p = mm_p
                else:
                    ak_p = torch.zeros_like(mm_p)
                br_step_kw["mv_ach_known"] = ak_p
                if obs_pol.get("mv_achieved") is not None and obs_pol.get("mv_prev_achieved") is not None:
                    pak_p = (
                        (obs_pol["mv_prev_ach_known"].to(device=device, dtype=torch.float32) > 0.5).to(torch.float32) * ak_p
                        if obs_pol.get("mv_prev_ach_known") is not None
                        else ak_p
                    )
                    slew_den_p, den_ok_p = resolve_mv_unit_slew(
                        obs_pol, use_nominal_slew=use_nom_slew_pol, device=device, dtype=torch.float32
                    )
                    pak_p = pak_p * den_ok_p.to(dtype=torch.float32)
                    br_step_kw["mv_du_real"] = (
                        torch.where(
                            den_ok_p,
                            (obs_pol["mv_achieved"].to(device=device, dtype=torch.float32) - obs_pol["mv_prev_achieved"].to(device=device, dtype=torch.float32))
                            / slew_den_p,
                            torch.zeros_like(slew_den_p),
                        )
                    ) * s_sgn_p * pak_p
                    br_step_kw["mv_du_real_valid"] = pak_p
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu_p, lstd_p, _, _, _, sub_pol_st = policy.forward_step(
                    cv_p, mv_p, pair_p, cm_p, mm_p, sub_pol_st, **br_step_kw
                )
            mu_pf = mu_p.float()
            lstd_pf = lstd_p.float()
            std_pf = lstd_pf.exp()

            refresh = (t % br_blk) == 0
            if bool(refresh.any()):
                eps_br = torch.where(refresh[:, None], torch.randn(Bf * K_pol, nmv, device=device), eps_br)

            is_det = br_ids_pol == 0
            is_gen = (br_ids_pol == gentle_g) if gentle_g >= 0 else torch.zeros_like(is_det)
            is_hld = (br_ids_pol == hold_g) if hold_g >= 0 else torch.zeros_like(is_det)
            is_hyb = br_ids_pol == hyb_g

            blind_probe_m = (~sub_told_dev[pol_idx_dev]) & (kt < blind_probe_steps)
            std_base = torch.where(blind_probe_m[:, None], (std_pf * 1.8).clamp(0.14, 0.45), std_pf)
            std_eff = torch.where((is_det | is_gen | is_hld | is_hyb)[:, None], torch.zeros_like(std_pf), std_base)
            a_raw_p = (mu_pf + std_eff * eps_br).clamp(-4.0, 4.0)
            a_can_p = torch.tanh(a_raw_p) * mm_p

            # Branch g=4: Gentle-0.4x (RHP/delay anti-ringing) OR 1-MV zero-drop (stuck-valve reroute)
            if gentle_g >= 0 and bool(is_gen.any()):
                a_det_now = torch.tanh(mu_pf) * mm_p
                a_g_damp = (0.40 * a_det_now).clamp(-0.995, 0.995)
                mv_ar = torch.arange(nmv, device=device)[None, :]
                a_g_drop = torch.where(mv_ar == drop_mv_j[:, None], torch.zeros_like(a_det_now), a_det_now)
                a_gen_can = torch.where(use_mv_drop[:, None], a_g_drop, a_g_damp) * mm_p
                a_can_p = torch.where(is_gen[:, None], a_gen_can, a_can_p)
                a_raw_p = torch.where(is_gen[:, None], torch.atanh(a_gen_can.clamp(-0.995, 0.995)), a_raw_p)

            # Branch g=5: Realizable Safe-Hold (4-step 0.20x causal probe on k0=0, then clean 0.0)
            if hold_g >= 0 and bool(is_hld.any()):
                if (k0 == 0) and (t < 4):
                    a_hold_can = (0.20 * torch.tanh(mu_pf)).clamp(-0.995, 0.995) * mm_p
                else:
                    a_hold_can = torch.zeros_like(a_can_p)
                a_can_p = torch.where(is_hld[:, None], a_hold_can, a_can_p)
                a_raw_p = torch.where(is_hld[:, None], torch.atanh(a_hold_can.clamp(-0.995, 0.995)), a_raw_p)

            # Query AdaptiveCausalOracleM2 on hybrid (g=6) + pure Oracle (g=7)
            st_orc = slice_sim_state(sub_st, orc_idx_sim)
            gs_orc = obs_all_raw["gain_sign"][orc_idx_sim].to(device=sim_dev, dtype=torch.float32)
            s_orc_raw = torch.where(gs_orc < -0.5, -torch.ones_like(gs_orc), torch.ones_like(gs_orc))
            mm_orc = obs_all_raw["mv_mask"][orc_idx_sim].to(device=sim_dev, dtype=torch.float32)
            a_orc_can, _ = orc_ctl.query(orc_batch, st_orc, kt, s_orc_raw, mm_orc)
            a_orc_pub = (a_orc_can * s_orc_raw).to(device=device, dtype=torch.float32)

            # Branch g=6: Hybrid Oracle blend on told units (t < 32), OR Structured Orthogonal Active Probe
            # on unpaired blind units (k0 == 0, t < min(24, 4*nmv)) -> teaches active dual control to pure NN!
            hyb_pos = is_hyb.nonzero().flatten()
            told_h = sub_told_dev[pol_idx_dev[hyb_pos]][:, None]
            if t < 32:
                a_hyb_orc_can = a_orc_pub[0::2] * s_sgn_p[hyb_pos] * mm_p[hyb_pos]
                a_blend = (0.5 * torch.tanh(mu_pf[hyb_pos]) + 0.5 * a_hyb_orc_can).clamp(-0.995, 0.995) * mm_p[hyb_pos]
                a_can_p = a_can_p.clone()
                a_raw_p = a_raw_p.clone()
                a_can_p[hyb_pos] = torch.where(told_h, a_blend, a_can_p[hyb_pos])
                a_raw_p[hyb_pos] = torch.where(told_h, torch.atanh(a_blend.clamp(-0.995, 0.995)), a_raw_p[hyb_pos])
            if k0 == 0 and t < min(24, 4 * nmv):
                if hyb_pr_order is None:
                    hyb_pr_order, hyb_pr_nact, hyb_pr_tied = _equivariant_probe_order(mv_p[hyb_pos], mm_p[hyb_pos])
                    hyb_pr_steps = (4 * hyb_pr_nact).clamp_max(min(24, 4 * nmv))
                assert hyb_pr_nact is not None and hyb_pr_tied is not None and hyb_pr_steps is not None
                in_pr_h = (~told_h[:, 0]) & (t < hyb_pr_steps)
                if bool(in_pr_h.any().item()):
                    a_pr, step_tied_h = _equivariant_probe_action(
                        hyb_pr_order, hyb_pr_nact, hyb_pr_tied, mm_p[hyb_pos], t, block_steps=4, amp=0.25
                    )
                    hyb_probe_steps_mask[:, t] = in_pr_h
                    hyb_tied_steps[:, t] = in_pr_h & step_tied_h
                    a_can_p = a_can_p.clone()
                    a_raw_p = a_raw_p.clone()
                    a_can_p[hyb_pos] = torch.where(in_pr_h[:, None], a_pr, a_can_p[hyb_pos])
                    a_raw_p[hyb_pos] = torch.where(in_pr_h[:, None], torch.atanh(a_pr.clamp(-0.995, 0.995)), a_raw_p[hyb_pos])

            old_lp_p, _ = _mv_mean_log_prob(a_raw_p, mu_pf, lstd_pf, mm_p)
            a_pub_pol = a_can_p * s_sgn_p
            a_pub_full = torch.zeros(BK, nmv, device=device, dtype=torch.float32)
            a_pub_full[pol_idx_dev] = a_pub_pol
            a_pub_full[orc_idx_sim.to(device)[1::2]] = a_orc_pub[1::2]

            br_alive_before[:, t] = ~br_dead
            sub_st, sub_out = hflash.step(
                sub_batch, sub_st, a_pub_full.to(device=sim_dev, dtype=sub_batch.dtype), kt, guard_mode=step_gm
            )
            prev_act_pol = a_pub_pol

            br_newly_dead = (~br_dead) & (sub_out.fail | sub_out.trip)
            br_first_term_t = torch.where(br_newly_dead, torch.full_like(br_first_term_t, t), br_first_term_t)
            br_cause_now = (
                sub_out.trip.to(torch.int8) * TERM_CAUSE_TRIP + sub_out.fail.to(torch.int8) * TERM_CAUSE_FAIL
            )
            br_term_cause = torch.where(br_newly_dead, br_cause_now, br_term_cause)
            br_dead = br_dead | sub_out.fail | sub_out.trip
            ls = sub_out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
            br_losses[:, t] = torch.where(br_dead, torch.full_like(ls, L_FAIL), ls)

            pol_idx_sim = pol_idx_bk.to(device=sim_dev)
            br_cv[:, t] = cv_p.half().to(device=br_buf_dev)
            br_cv_val[:, t] = br_meas_p.to(device=br_buf_dev, dtype=torch.float32)
            br_cv_band[:, t] = br_band_p.to(device=br_buf_dev, dtype=torch.float32)
            br_cv_frame[:, t] = br_frame_val
            br_cv_age[:, t] = br_age_p.to(device=br_buf_dev, dtype=torch.float32)
            if obs_pol.get("mv_ach_known") is not None:
                ak_pb = (obs_pol["mv_ach_known"].to(device=br_buf_dev) > 0.5) & (mm_p.to(device=br_buf_dev) > 0.5)
            elif obs_pol.get("mv_achieved") is not None:
                ak_pb = mm_p.to(device=br_buf_dev) > 0.5
            else:
                ak_pb = torch.zeros((Bf * K_pol, nmv), dtype=torch.bool, device=br_buf_dev)
            br_mv_ak[:, t] = ak_pb
            if obs_pol.get("mv_achieved") is not None and obs_pol.get("mv_prev_achieved") is not None:
                pak_pb = (
                    (obs_pol["mv_prev_ach_known"].to(device=br_buf_dev) > 0.5) & ak_pb
                    if obs_pol.get("mv_prev_ach_known") is not None
                    else ak_pb
                )
                slew_den_pb, den_ok_pb = resolve_mv_unit_slew(
                    obs_pol, use_nominal_slew=use_nom_slew_pol, device=br_buf_dev, dtype=torch.float32
                )
                pak_pb = pak_pb & den_ok_pb
                br_mv_duv[:, t] = pak_pb
                br_mv_dur[:, t] = (
                    torch.where(
                        den_ok_pb,
                        (obs_pol["mv_achieved"].to(device=br_buf_dev, dtype=torch.float32) - obs_pol["mv_prev_achieved"].to(device=br_buf_dev, dtype=torch.float32))
                        / slew_den_pb,
                        torch.zeros_like(slew_den_pb),
                    )
                ) * s_sgn_p.to(device=br_buf_dev, dtype=torch.float32) * pak_pb.to(torch.float32)
            else:
                br_mv_duv[:, t] = False
                br_mv_dur[:, t] = 0.0
            br_mv[:, t] = mv_p.half().to(device=br_buf_dev)
            br_pair[:, t] = pair_p.half().to(device=br_buf_dev)
            br_cm[:, t] = cm_p.half().to(device=br_buf_dev)
            br_mm[:, t] = mm_p.half().to(device=br_buf_dev)
            br_dual[:, t] = dual_p.to(device=br_buf_dev)
            br_s_sign[:, t] = torch.where(s_sgn_p < 0, -1, 1).to(device=br_buf_dev, dtype=torch.int8)
            br_araw[:, t] = a_raw_p.to(device=br_buf_dev)
            br_aexec[:, t] = a_can_p.to(device=br_buf_dev)
            br_u_cmd[:, t] = sub_st.u[pol_idx_sim].float().to(device=br_buf_dev)
            br_xv_real[:, t] = sub_st.xv[pol_idx_sim].float().to(device=br_buf_dev)
            br_oldlp[:, t] = old_lp_p.to(device=br_buf_dev)

            if device.type == "cuda" and cuda_sync_every > 0 and ((t + 1) % cuda_sync_every == 0):
                _cuda_sync_yield(device, wddm_yield_ms)

        if br_buf_dev.type != "cpu":
            br_cv = br_cv.cpu()
            br_cv_val = br_cv_val.cpu()
            br_cv_band = br_cv_band.cpu()
            br_cv_frame = br_cv_frame.cpu()
            br_cv_age = br_cv_age.cpu()
            br_mv_ak = br_mv_ak.cpu()
            br_mv_dur = br_mv_dur.cpu()
            br_mv_duv = br_mv_duv.cpu()
            br_mv = br_mv.cpu()
            br_pair = br_pair.cpu()
            br_cm = br_cm.cpu()
            br_mm = br_mm.cpu()
            br_dual = br_dual.cpu()
            br_s_sign = br_s_sign.cpu()
            br_araw = br_araw.cpu()
            br_aexec = br_aexec.cpu()
            br_u_cmd = br_u_cmd.cpu()
            br_xv_real = br_xv_real.cpu()
            br_oldlp = br_oldlp.cpu()

        tree_env_steps += BK * H_f

        L_bk = br_losses.reshape(Bf, K, H_f).cpu()
        dead_bk = br_dead.reshape(Bf, K).float().cpu()
        alive_pol = br_alive_before.reshape(Bf, K, H_f)[:, :K_pol, :].cpu()
        first_term_pol = br_first_term_t.reshape(Bf, K)[:, :K_pol].cpu()
        term_cause_pol = br_term_cause.reshape(Bf, K)[:, :K_pol].cpu()
        hs_f = hold_scale[idx_b.to(sim_dev)].cpu().clamp_min(0.5)
        told_bf = told_sim[idx_b.to(sim_dev)].cpu()

        # Matched-start, matched-horizon unclamped Hold for fork teacher verification (#239)
        if k0 == 0 and switch_k == 0 and hold_steps_main is not None and H_f <= hold_steps_main.shape[1]:
            hold_fork_raw = hold_steps_main[idx_b.to(sim_dev), :H_f].mean(dim=1).cpu()
        elif k0 > 0 and hold_g >= 0:
            hold_fork_raw = L_bk[:, hold_g, :].mean(dim=-1)
        else:
            hf_l, _ = _hold_rollout_losses(
                batch.select_units(idx_b.to(sim_dev)),
                steps=H_f,
                st0=slice_sim_state(snap["st"], idx_b.to(sim_dev)),
                k0=k0,
                guard_mode=step_gm,
            )
            hold_fork_raw = hf_l.mean(dim=1).cpu()

        sel = _score_and_select_tree_branches_m2(
            L_bk,
            dead_bk,
            alive_pol,
            hs_f=hs_f,
            hold_fork_raw=hold_fork_raw,
            told_bf=told_bf,
            K_pol=K_pol,
            n_ppo_br=n_ppo_br,
            gentle_g=gentle_g,
            hold_g=hold_g,
            hyb_g=hyb_g,
            tail_mask_steps=tail_mask_steps,
            gamma=gamma,
        )
        J_det = sel["J_det"]
        J_orc = sel["J_orc"]
        trip_det = sel["trip_det"]
        orc_ok = sel["orc_ok"]
        gap_w = sel["gap_w"]
        credit_len = sel["credit_len"]
        t_credit_w = sel["t_credit_w"]
        adv_full = sel["adv_full"]
        best_g = sel["best_g"]
        awr_w = sel["awr_w"]
        won = sel["won"]
        # Mask exact-symmetry-tie probe steps out of deterministic AWR when g6 wins on an unpaired unit (#167):
        # a deterministic equivariant policy satisfies P f(z) = f(Pz) = f(z) and cannot imitate symmetry-breaking
        # tie-break targets; distinct-feature units keep full equivariant probing supervision, while tied units
        # supervise post-probe feedback steps and stochastic PPO exploration branches cleanly.
        hyb_tied_cpu = hyb_tied_steps.cpu()
        awr_t_mask = torch.where(
            ((best_g == hyb_g) & (~told_bf))[:, None] & hyb_tied_cpu,
            torch.zeros((Bf, H_f), dtype=torch.float32),
            torch.ones((Bf, H_f), dtype=torch.float32),
        )

        # Per-[unit, time, MV] single-column sign-reflection unlearnability mask across ALL winning
        # branches (g6 probe AND stochastic PPO branches) over full prefix + branch history (#372).
        br_mv_4d = br_mv.reshape(Bf, K_pol, H_f, nmv, mv_dim_pol)
        br_pair_4d = br_pair.reshape(Bf, K_pol, H_f, ncv, nmv)
        br_mm_4d = br_mm.reshape(Bf, K_pol, H_f, nmv)
        br_dual_4d = br_dual.reshape(Bf, K_pol, H_f, nmv)
        br_aexec_4d = br_aexec.reshape(Bf, K_pol, H_f, nmv)
        br_mv_dur_4d = br_mv_dur.reshape(Bf, K_pol, H_f, nmv)
        br_mv_duv_4d = br_mv_duv.reshape(Bf, K_pol, H_f, nmv)
        ar_bf_loc = torch.arange(Bf, dtype=torch.long)
        bg_safe_loc = best_g.clamp(0, max(0, K_pol - 1))
        if k0 > 0:
            pref_br_t = _mv_step_sign_reflection_broken(
                mv_obs_seq[idx_b, :k0],
                pair_seq[idx_b, :k0],
                mm_seq[idx_b, :k0],
                dual_mv_seq[idx_b, :k0],
                pair_is_signed=ep_pair_is_signed,
                mv_dur_seq=mv_du_real_seq[idx_b, :k0],
                mv_duv_seq=mv_du_real_valid_seq[idx_b, :k0],
            ).any(dim=1)
        else:
            pref_br_t = torch.zeros((Bf, nmv), dtype=torch.bool)
        refl_unlearn_mv = _mv_reflection_unlearnable_awr_mask(
            br_mv_4d[ar_bf_loc, bg_safe_loc],
            br_pair_4d[ar_bf_loc, bg_safe_loc],
            br_mm_4d[ar_bf_loc, bg_safe_loc],
            br_dual_4d[ar_bf_loc, bg_safe_loc],
            br_aexec_4d[ar_bf_loc, bg_safe_loc],
            pair_is_signed=ep_pair_is_signed,
            mv_dur_win=br_mv_dur_4d[ar_bf_loc, bg_safe_loc],
            mv_duv_win=br_mv_duv_4d[ar_bf_loc, bg_safe_loc],
            prefix_broken=pref_br_t,
        )
        awr_mv_mask = torch.where(
            refl_unlearn_mv,
            torch.zeros((Bf, H_f, nmv), dtype=torch.float32),
            torch.ones((Bf, H_f, nmv), dtype=torch.float32),
        )
        # Diagnostic frequency & weight-mass counters (mech/synth, step0 vs later, per winning branch)
        eff_refl_m = refl_unlearn_mv & (awr_t_mask[:, :, None] > 0.5) & (awr_w > 0.0)[:, None, None] & alive_pol[ar_bf_loc, bg_safe_loc][:, :, None]
        refl_w_map = (awr_w * gap_w)[:, None, None] * t_credit_w[None, :H_f, None] * eff_refl_m.float()
        by_branch_cnt: dict[int, int] = {}
        by_branch_w: dict[int, float] = {}
        for li in range(Bf):
            c_i = int(eff_refl_m[li].sum().item())
            if c_i > 0:
                bg_i = int(best_g[li].item())
                by_branch_cnt[bg_i] = by_branch_cnt.get(bg_i, 0) + c_i
                by_branch_w[bg_i] = by_branch_w.get(bg_i, 0.0) + float(refl_w_map[li].sum().item())
        refl_awr_stats = {
            "is_mech": bool(is_mech),
            "k0": int(k0),
            "masked_elems": int(eff_refl_m.sum().item()),
            "masked_step0_elems": int(eff_refl_m[:, 0, :].sum().item()) if H_f > 0 else 0,
            "masked_later_elems": int(eff_refl_m[:, 1:, :].sum().item()) if H_f > 1 else 0,
            "masked_weight_mass": float(refl_w_map.sum().item()),
            "by_branch_elems": by_branch_cnt,
            "by_branch_weight_mass": by_branch_w,
        }

        oracle_gap_vals.append(float((J_det - J_orc).mean().item()))
        win_rate_vals.append(float(won.float().mean().item()))

        for li, orig_b in enumerate(idx_b.tolist()):
            if not bool(orc_ok[li].item()):
                oracle_gate[orig_b] = 0.0
                oracle_verified[orig_b] = False
            else:
                oracle_verified[orig_b] = True
                if trip_det[li] < 0.5 and float(J_det[li]) <= 1.02 * float(J_orc[li]) + 0.05:
                    oracle_gate[orig_b] = min(float(oracle_gate[orig_b]), 0.05)

        tree_records.append(
            {
                "k0": k0,
                "H": H_f,
                "credit_len": credit_len,
                "t_credit_w": t_credit_w,
                "Bf": Bf,
                "K_pol": K_pol,
                "n_ppo_br": n_ppo_br,
                "idx_b": idx_b,
                "cv_obs": br_cv.reshape(Bf, K_pol, H_f, ncv, CF_M2),
                "cv_value": br_cv_val.reshape(Bf, K_pol, H_f, ncv),
                "cv_band": br_cv_band.reshape(Bf, K_pol, H_f, ncv),
                "cv_frame_id": br_cv_frame.reshape(Bf, K_pol, H_f, ncv),
                "cv_age": br_cv_age.reshape(Bf, K_pol, H_f, ncv),
                "mv_ach_known": br_mv_ak.reshape(Bf, K_pol, H_f, nmv),
                "mv_du_real": br_mv_dur_4d,
                "mv_du_real_valid": br_mv_duv_4d,
                "mv_obs": br_mv_4d,
                "pair": br_pair_4d,
                "cm": br_cm.reshape(Bf, K_pol, H_f, ncv),
                "mm": br_mm_4d,
                "dual_mv": br_dual_4d,
                "s_sign": br_s_sign.reshape(Bf, K_pol, H_f, nmv),
                "a_raw": br_araw.reshape(Bf, K_pol, H_f, nmv),
                "a_exec": br_aexec_4d,
                "u_cmd": br_u_cmd.reshape(Bf, K_pol, H_f, nmv),
                "xv_real": br_xv_real.reshape(Bf, K_pol, H_f, nmv),
                "old_lp": br_oldlp.reshape(Bf, K_pol, H_f),
                "alive_before": alive_pol,
                "first_term_t": first_term_pol,
                "term_cause": term_cause_pol,
                "adv": adv_full,
                "best_g": best_g,
                "awr_w": awr_w,
                "awr_t_mask": awr_t_mask,
                "awr_mv_mask": awr_mv_mask,
                "hyb_probe_mask": hyb_probe_steps_mask.cpu(),
                "hyb_tied_mask": hyb_tied_cpu,
                "refl_unlearn_mask": refl_unlearn_mv,
                "refl_awr_stats": refl_awr_stats,
                "gap_w": gap_w,
            }
        )
        del sub_pol_st, sub_batch, sub_st, orc_batch, orc_ctl
        if device.type == "cuda":
            _cuda_sync_yield(device, wddm_yield_ms)
            if wddm_yield_ms <= 0.0:
                _maybe_trim_cuda_cache(device, frac=0.85)

    dt_tree = time.time() - t_tree0
    return {
        "B": B,
        "T": steps,
        "switch_k": switch_k,
        "ncv": ncv,
        "nmv": nmv,
        "mode": mode,
        "is_mech": is_mech,
        "told_mask": told_sim.cpu(),
        "has_linear": (~is_mech_b).float().cpu(),
        "has_keff": torch.ones(B, dtype=torch.float32),
        "has_oracle": torch.full((B,), bool(use_oracle), dtype=torch.bool),
        "oracle_gate": oracle_gate,
        "oracle_verified": oracle_verified,
        "oracle_full_verified": oracle_full_verified,
        "oracle_post_verified": oracle_post_verified,
        "hold_scale": hold_scale.cpu(),
        "hold_full_raw": hold_full_raw_cpu,
        "hold_post_cont_raw": hold_post_cont_raw_cpu,
        "alive_before": alive_before_seq,
        "alive_after": alive_after_seq,
        "u_cmd_moved": u_cmd_moved_seq,
        "u_cmd_moved_bit": u_cmd_moved_bit_seq,
        "xv_real_moved": xv_real_moved_seq,
        "xv_real_moved_bit": xv_real_moved_bit_seq,
        "first_term_k": first_term_k.cpu(),
        "term_cause": term_cause.cpu(),
        "cv_obs": cv_obs_seq,
        "mv_obs": mv_obs_seq,
        "pair": pair_seq,
        "cm": cm_seq,
        "mm": mm_seq,
        "dual_mv": dual_mv_seq,
        "s_sign": s_sign_seq,
        "cap_unobs": cap_unobs_seq,
        "pair_is_signed": ep_pair_is_signed,
        "oracle_can": oracle_can_seq,
        "oracle_plan": oracle_plan_seq,
        "a_exec": a_exec_seq,
        "keff": keff_seq,
        "sprof": sprof_seq,
        "is_rhp": is_rhp_seq,
        "is_frozen": is_frozen_seq,
        "is_stuck": is_stuck_seq,
        "integ": integ_seq,
        "err_true": err_true_seq,
        "zon_viol": zon_viol_seq,
        "log_stiff": log_stiff_seq,
        "dy_true": dy_true_seq,
        "yt_bandf": yt_bandf_seq,
        "cv_value": cv_val_seq,
        "cv_band": cv_band_seq,
        "cv_frame_id": cv_frame_seq,
        "cv_age": cv_age_seq,
        "mv_ach_known": mv_ach_known_seq,
        "mv_du_real": mv_du_real_seq,
        "mv_du_real_valid": mv_du_real_valid_seq,
        "tol_over_band": tol_over_band_seq,
        "dd_norm": dd_norm_seq,
        "in_flight": inflight_seq,
        "dist_eff": dist_eff_seq,
        "tree_records": tree_records,
        "ep_loss": float(mean_loss.mean().item()),
        "ep_score_est": float(score_est.mean().item()),
        "trip_rate": float(dead.float().mean().item()),
        "unit_score": score_est.cpu(),
        "unit_trip": dead.float().cpu(),
        "oracle_gap": float(np.mean(oracle_gap_vals)) if oracle_gap_vals else float("nan"),
        "tree_win_rate": float(np.mean(win_rate_vals)) if win_rate_vals else float("nan"),
        "tree_env_steps": tree_env_steps,
        "dt_base": dt_base,
        "dt_tree": dt_tree,
    }


# ==============================================================================
# 2. World-Model + 4-Horizon Impulse Profile + Deep-Supervised Planner Steps
# ==============================================================================
def _safe_zero(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace masked-out elements with 0.0 safely so NaN/Inf in dead suffixes never leak gradients."""
    return torch.where(mask, x, torch.zeros_like(x))


def _norm_den(raw_sum: float) -> float:
    """Return global denominator matching `.clamp_min(1.0)` when active, or `0.0` when globally empty."""
    return max(float(raw_sum), 1.0) if float(raw_sum) > 0.0 else 0.0


def _ep_alive_before_full(ep: dict[str, Any], b_sl: slice | torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return `(B_sub, T)` bool mask of timesteps alive BEFORE action execution (#233)."""
    if "alive_before" in ep:
        return ep["alive_before"][b_sl].to(device=device, dtype=torch.bool)
    b_len = int(ep["cm"][b_sl].shape[0])
    return torch.ones((b_len, int(ep["T"])), device=device, dtype=torch.bool)


def _world_masks_and_targets_m2(
    ep: dict[str, Any],
    b_sl: slice | torch.Tensor,
    t0: int,
    t1: int,
    device: torch.device,
    *,
    plan_coef: float,
) -> dict[str, Any]:
    """Shared alive-masked, NaN-safe weights and targets for `_compute_world_and_plan_loss_m2` (#233, #234)."""
    T_tot = int(ep["T"])
    switch_k = int(ep.get("switch_k", 0))
    alive_full = _ep_alive_before_full(ep, b_sl, device)
    alive_c = alive_full[:, t0:t1]

    cm = _safe_zero(ep["cm"][b_sl, t0:t1].to(device=device, dtype=torch.float32), alive_c[:, :, None])
    mm = _safe_zero(ep["mm"][b_sl, t0:t1].to(device=device, dtype=torch.float32), alive_c[:, :, None])
    cm_m = cm > 0.5
    mm_m = mm > 0.5
    pm_m = cm_m[:, :, :, None] & mm_m[:, :, None, :]

    keff = _safe_zero(ep["keff"][b_sl, t0:t1].to(device=device, dtype=torch.float32), pm_m)
    sprof = _safe_zero(ep["sprof"][b_sl, t0:t1].to(device=device, dtype=torch.float32), pm_m[..., None])
    is_rhp = _safe_zero(ep["is_rhp"][b_sl, t0:t1].to(device=device, dtype=torch.float32), pm_m)
    is_frozen = _safe_zero(ep["is_frozen"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m)
    is_stuck = _safe_zero(ep["is_stuck"][b_sl, t0:t1].to(device=device, dtype=torch.float32), mm_m)
    dd_n = _safe_zero(ep["dd_norm"][b_sl, t0:t1].to(device=device, dtype=torch.float32), pm_m)
    pair_pub = _safe_zero(ep["pair"][b_sl, t0:t1].to(device=device, dtype=torch.float32), pm_m)
    has_lin_b = ep["has_linear"][b_sl].to(device=device, dtype=torch.float32)
    has_lin = has_lin_b[:, None, None, None]
    told = ep["told_mask"][b_sl].to(device=device, dtype=torch.bool)

    integ = _safe_zero(ep["integ"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m)
    err_t = _safe_zero(ep["err_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m)
    dy_t = _safe_zero(ep["dy_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m)
    infl_t = _safe_zero(ep["in_flight"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m)
    dist_t = _safe_zero(ep["dist_eff"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m)
    yt_full = ep["yt_bandf"][b_sl].to(device=device, dtype=torch.float32)

    t_idx = torch.arange(t0, t1, device=device)
    fut_specs: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
    for ci, h_off in ((3, 4), (4, 16), (5, 48), (6, 96), (7, 160)):
        tf = (t_idx + h_off).clamp_max(T_tot - 1)
        valid_h = (t_idx + h_off) < T_tot
        if switch_k > 0:
            valid_h = valid_h & ~((t_idx < switch_k) & ((t_idx + h_off) >= switch_k))
        alive_end = alive_full[:, tf]
        valid_f = valid_h[None, :, None] & alive_end[:, :, None] & cm_m
        mf = valid_f.float() * cm
        yt_cur = _safe_zero(yt_full[:, t0:t1], valid_f)
        yt_end = _safe_zero(yt_full[:, tf], valid_f)
        ft = symlog((yt_end - yt_cur).clamp(-200.0, 200.0))
        fut_specs.append((ci, h_off, mf, ft))

    lin_cv = cm * has_lin_b[:, None, None]
    w_fr = cm * (1.0 + 3.0 * is_frozen)
    w_st = mm * (1.0 + 3.0 * is_stuck)

    pm_k = cm[:, :, :, None] * mm[:, :, None, :]
    pm_lin = pm_k * has_lin
    zon_v = _safe_zero(ep["zon_viol"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m).clamp(0.0, 3.0)
    log_stiff = _safe_zero(ep["log_stiff"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m).clamp(0.0, 5.5)
    stiff_boost = 1.0 + 0.5 * log_stiff[..., None]
    disclosed = told[:, None, None, None] & (pair_pub.abs() >= 0.5)
    is_unpub = ~disclosed
    unpub_w = torch.where(
        is_unpub,
        (5.0 + 2.5 * zon_v[..., None]) * stiff_boost,
        (1.0 + 1.5 * zon_v[..., None]) * (1.0 + 0.25 * log_stiff[..., None]),
    )
    t_rel = torch.where(t_idx >= switch_k, t_idx - switch_k, t_idx) if switch_k > 0 else t_idx
    t_ge_12 = (t_rel >= 12).float()[None, :, None, None]
    pm_id = pm_k * t_ge_12
    pm_lin_id = pm_lin * t_ge_12
    active_k = (keff.abs() > 0.05).float()
    sgn_tgt = torch.where(active_k > 0.5, torch.sign(keff), torch.zeros_like(keff))
    logk_tgt = torch.log(keff.abs() + 1e-2)

    w_sgn = pm_id * unpub_w * (0.3 + 2.0 * active_k)
    w_k = pm_id * active_k * torch.where(is_unpub, 2.5 * stiff_boost, torch.ones_like(stiff_boost))
    w_dead = pm_lin_id * active_k
    w_coup = pm_id * torch.where(is_unpub, 2.0 * stiff_boost, torch.ones_like(stiff_boost))
    w_sp = (pm_id * (0.25 + 1.5 * active_k) * torch.where(is_unpub, 2.0 * stiff_boost, torch.ones_like(stiff_boost)))[..., None]
    w_rhp = pm_id * active_k * (1.0 + 4.0 * is_rhp)

    if plan_coef > 0.0 and bool(ep["has_oracle"][b_sl].any()):
        ho = ep["has_oracle"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
        og = ep["oracle_gate"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
        elig_pl = torch.where(told[:, None, None], torch.ones_like(mm), (t_rel >= 40).float()[None, :, None] * 0.5)[..., None]
        if "cap_unobs" in ep:
            cap_ok_pl = (~ep["cap_unobs"][b_sl, t0:t1].to(device=device, dtype=torch.bool)).float()[..., None]
            elig_pl = elig_pl * cap_ok_pl
        w_pl = (ho * og * elig_pl * mm[..., None]).expand(mm.shape[0], mm.shape[1], mm.shape[2], 5)
        p_tgt = _safe_zero(ep["oracle_plan"][b_sl, t0:t1].to(device=device, dtype=torch.float32), w_pl > 0.0)
    else:
        w_pl = torch.zeros((mm.shape[0], mm.shape[1], mm.shape[2], 5), device=device, dtype=torch.float32)
        p_tgt = torch.zeros_like(w_pl)

    return {
        "cm": cm,
        "mm": mm,
        "cm_m": cm_m,
        "mm_m": mm_m,
        "alive_full": alive_full,
        "alive_c": alive_c,
        "told": told,
        "pair_pub": pair_pub,
        "disclosed": disclosed,
        "is_unpub": is_unpub,
        "keff": keff,
        "sprof": sprof,
        "is_rhp": is_rhp,
        "is_frozen": is_frozen,
        "is_stuck": is_stuck,
        "dd_n": dd_n,
        "integ": integ,
        "err_t": err_t,
        "dy_t": dy_t,
        "infl_t": infl_t,
        "dist_t": dist_t,
        "fut_specs": fut_specs,
        "lin_cv": lin_cv,
        "w_fr": w_fr,
        "w_st": w_st,
        "pm_id": pm_id,
        "active_k": active_k,
        "sgn_tgt": sgn_tgt,
        "logk_tgt": logk_tgt,
        "w_sgn": w_sgn,
        "w_k": w_k,
        "w_dead": w_dead,
        "w_coup": w_coup,
        "w_sp": w_sp,
        "w_rhp": w_rhp,
        "w_pl": w_pl,
        "p_tgt": p_tgt,
    }


def _oracle_weights_and_target_m2(
    ep: dict[str, Any],
    b_sl: slice | torch.Tensor,
    t0: int,
    t1: int,
    cm_alive: torch.Tensor,
    mm_alive: torch.Tensor,
    tail_w: torch.Tensor,
    *,
    blind_dag_start: int,
    blind_dag_mult: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared alive-masked, NaN-safe oracle action weights & target (#233, #234)."""
    if not bool(ep["has_oracle"][b_sl].any()):
        z = torch.zeros_like(mm_alive)
        return z, z
    ho = ep["has_oracle"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
    told = ep["told_mask"][b_sl].to(device=device, dtype=torch.bool)[:, None, None]
    og = ep["oracle_gate"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
    t_idx = torch.arange(t0, t1, device=device)[None, :, None]
    switch_k_ep = int(ep.get("switch_k", 0))
    t_rel_o = torch.where(t_idx >= switch_k_ep, t_idx - switch_k_ep, t_idx) if switch_k_ep > 0 else t_idx
    blind_post = (t_rel_o >= int(blind_dag_start)).float() * float(blind_dag_mult)
    elig = torch.where(told, torch.ones_like(mm_alive), blind_post.expand_as(mm_alive))
    cm_m = cm_alive > 0.5
    err_mag = _safe_zero(ep["err_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m).abs().amax(dim=-1, keepdim=True)
    zon_mag = _safe_zero(ep["zon_viol"][b_sl, t0:t1].to(device=device, dtype=torch.float32), cm_m).abs().amax(dim=-1, keepdim=True)
    shock_w = (1.0 + 0.35 * err_mag + 1.25 * zon_mag).clamp(1.0, 5.0)
    ov_b = ep["oracle_verified"][b_sl].to(device=device, dtype=torch.bool)
    tail_orc = torch.where(ov_b, tail_w, tail_w.clamp_max(1.0))
    w_o = ho * og * elig * shock_w * tail_orc[:, None, None] * mm_alive
    if "cap_unobs" in ep:
        cap_ok_o = (~ep["cap_unobs"][b_sl, t0:t1].to(device=device, dtype=torch.bool)).float()
        w_o = w_o * cap_ok_o
    o_can = _safe_zero(ep["oracle_can"][b_sl, t0:t1].to(device=device, dtype=torch.float32), w_o > 0.0)
    return w_o, o_can


def _compute_world_and_plan_loss_m2(
    aux: AuxWorldHeadsM2,
    h_cv: torch.Tensor,
    h_mv: torch.Tensor,
    z_pair: torch.Tensor,
    ep: dict[str, Any],
    b_sl: slice | torch.Tensor,
    t0: int,
    t1: int,
    device: torch.device,
    plan_coef: float = 0.8,
    denoms: Optional[dict[str, float]] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pair_pred, cv_pred, mv_pred = aux(h_cv, h_mv, z_pair)
    wt = _world_masks_and_targets_m2(ep, b_sl, t0, t1, device, plan_coef=plan_coef)

    def _div_loss(num: torch.Tensor, w: torch.Tensor, key: str, scale_mult: float = 1.0) -> torch.Tensor:
        if denoms is not None:
            d = denoms[key]
        else:
            d = _norm_den(float(w.sum().item()) * scale_mult)
        if d <= 0.0:
            return torch.zeros((), device=device)
        return num / d

    cm = wt["cm"]
    l_err = _div_loss((F.smooth_l1_loss(cv_pred[..., 1], wt["err_t"], reduction="none") * cm).sum(), cm, "cm")
    l_dy = _div_loss((F.smooth_l1_loss(cv_pred[..., 2], wt["dy_t"], reduction="none") * cm).sum(), cm, "cm")

    fut_losses = []
    for ci, h_off, mf, ft in wt["fut_specs"]:
        fut_losses.append(
            _div_loss((F.smooth_l1_loss(cv_pred[..., ci], ft, reduction="none") * mf).sum(), mf, f"fut_{h_off}")
        )

    lin_cv = wt["lin_cv"]
    l_integ = _div_loss(
        (F.binary_cross_entropy_with_logits(cv_pred[..., 0], wt["integ"], reduction="none") * lin_cv).sum(),
        lin_cv,
        "lin_cv",
    )
    l_infl = _div_loss((F.smooth_l1_loss(cv_pred[..., 8], wt["infl_t"], reduction="none") * lin_cv).sum(), lin_cv, "lin_cv")
    l_dist = _div_loss((F.smooth_l1_loss(cv_pred[..., 9], wt["dist_t"], reduction="none") * lin_cv).sum(), lin_cv, "lin_cv")

    w_fr = wt["w_fr"]
    l_frozen = _div_loss(
        (F.binary_cross_entropy_with_logits(cv_pred[..., 10], wt["is_frozen"], reduction="none") * w_fr).sum(),
        w_fr,
        "fr",
    )
    w_st = wt["w_st"]
    l_stuck = _div_loss(
        (F.binary_cross_entropy_with_logits(mv_pred[..., 5], wt["is_stuck"], reduction="none") * w_st).sum(),
        w_st,
        "st",
    )

    sgn_pred = torch.tanh(pair_pred[..., 0])
    w_sgn = wt["w_sgn"]
    l_sgn = _div_loss((F.smooth_l1_loss(sgn_pred, wt["sgn_tgt"], reduction="none") * w_sgn).sum(), w_sgn, "sgn")
    w_k = wt["w_k"]
    l_logk = _div_loss((F.smooth_l1_loss(pair_pred[..., 1], wt["logk_tgt"], reduction="none") * w_k).sum(), w_k, "k")
    w_dead = wt["w_dead"]
    l_dead = _div_loss(
        (F.smooth_l1_loss(torch.sigmoid(pair_pred[..., 2]), wt["dd_n"], reduction="none") * w_dead).sum(),
        w_dead,
        "dead",
    )
    w_coup = wt["w_coup"]
    l_coup = _div_loss(
        (F.binary_cross_entropy_with_logits(pair_pred[..., 3], wt["active_k"], reduction="none") * w_coup).sum(),
        w_coup,
        "coup",
    )

    w_sp = wt["w_sp"]
    l_sprof = _div_loss(
        (F.smooth_l1_loss(pair_pred[..., 4:8], wt["sprof"], reduction="none") * w_sp).sum(),
        w_sp,
        "sp",
        scale_mult=4.0,
    )
    w_rhp = wt["w_rhp"]
    l_rhp = _div_loss(
        (F.binary_cross_entropy_with_logits(pair_pred[..., 8], wt["is_rhp"], reduction="none") * w_rhp).sum(),
        w_rhp,
        "rhp",
    )

    w_pl = wt["w_pl"]
    if plan_coef > 0.0:
        l_plan = _div_loss(
            (F.smooth_l1_loss(mv_pred[..., :5], wt["p_tgt"], beta=0.10, reduction="none") * w_pl).sum(),
            w_pl,
            "pl",
        )
    else:
        l_plan = torch.zeros((), device=device)

    total = (
        2.2 * l_sgn
        + 0.8 * l_logk
        + 0.6 * l_dead
        + 0.4 * l_coup
        + 1.0 * l_sprof
        + 0.7 * l_rhp
        + 0.6 * l_integ
        + 0.4 * l_err
        + 0.4 * l_dy
        + 0.25 * sum(fut_losses)
        + 0.7 * l_infl
        + 0.35 * l_dist
        + 0.6 * l_frozen
        + 0.6 * l_stuck
        + float(plan_coef) * l_plan
    )

    with torch.no_grad():
        keff = wt["keff"]
        pm_id = wt["pm_id"]
        told = wt["told"]
        strong = (keff.abs() > 0.25) & (pm_id > 0.5)
        unpub_m = strong & wt["is_unpub"]
        blind_m = strong & (~told[:, None, None, None])
        hit = (sgn_pred * wt["sgn_tgt"]) > 0
        unpub_cnt = float(unpub_m.sum().item())
        unpub_hit = float(hit[unpub_m].float().sum().item()) if unpub_cnt > 0 else 0.0
        blind_cnt = float(blind_m.sum().item())
        blind_hit = float(hit[blind_m].float().sum().item()) if blind_cnt > 0 else 0.0
        wk_m = w_k > 0.5
        logk_cnt = float(wk_m.sum().item())
        logk_sum = float((pair_pred[..., 1] - wt["logk_tgt"]).abs()[wk_m].sum().item()) if logk_cnt > 0 else 0.0
        lcv_m = lin_cv > 0.5
        infl_cnt = float(lcv_m.sum().item())
        infl_sum = float((cv_pred[..., 8] - wt["infl_t"]).abs()[lcv_m].sum().item()) if infl_cnt > 0 else 0.0

    return total, {
        "l_world": float(total.item()),
        "l_plan": float(l_plan.item()),
        "l_sprof": float(l_sprof.item()),
        "l_rhp": float(l_rhp.item()),
        "unpub_sgn": (unpub_hit / unpub_cnt) if unpub_cnt > 0 else float("nan"),
        "blind_sgn": (blind_hit / blind_cnt) if blind_cnt > 0 else float("nan"),
        "logk_mae": (logk_sum / logk_cnt) if logk_cnt > 0 else float("nan"),
        "infl_mae": (infl_sum / infl_cnt) if infl_cnt > 0 else float("nan"),
        "_unpub_hit": unpub_hit,
        "_unpub_cnt": unpub_cnt,
        "_blind_hit": blind_hit,
        "_blind_cnt": blind_cnt,
        "_logk_sum": logk_sum,
        "_logk_cnt": logk_cnt,
        "_infl_sum": infl_sum,
        "_infl_cnt": infl_cnt,
    }


def _tail_weights_m2(ep: dict[str, Any], b_sl: slice | torch.Tensor, max_w: float, device: torch.device) -> torch.Tensor:
    u_sc = ep["unit_score"][b_sl].to(device=device, dtype=torch.float32)
    if max_w <= 1.0 or ep.get("mode") == "prbs":
        return torch.ones_like(u_sc)
    u_tr = ep["unit_trip"][b_sl].to(device=device, dtype=torch.float32)
    return (1.0 + (50.0 - u_sc).clamp_min(0.0) / 50.0 + 1.5 * u_tr).clamp(1.0, float(max_w))


@torch.no_grad()
def _precompute_base_global_denoms_m2(
    ep: dict[str, Any],
    pool_sl: slice | torch.Tensor,
    t0: int,
    t1: int,
    *,
    oracle_coef: float,
    world_coef: float,
    tr_coef: float,
    plan_coef: float,
    blind_dag_start: int,
    blind_dag_mult: float,
    tail_weight_max: float,
    is_m3: bool,
    has_public_world: bool,
    device: torch.device,
) -> dict[str, float]:
    """Precompute exact global-batch denominators across `pool_sl` before micro-batching (#233, #234)."""
    wt = _world_masks_and_targets_m2(ep, pool_sl, t0, t1, device, plan_coef=plan_coef)
    denoms: dict[str, float] = {
        "cm": _norm_den(float(wt["cm"].sum().item())),
        "mm": _norm_den(float(wt["mm"].sum().item())),
        "lin_cv": _norm_den(float(wt["lin_cv"].sum().item())),
        "fr": _norm_den(float(wt["w_fr"].sum().item())),
        "st": _norm_den(float(wt["w_st"].sum().item())),
        "sgn": _norm_den(float(wt["w_sgn"].sum().item())),
        "k": _norm_den(float(wt["w_k"].sum().item())),
        "dead": _norm_den(float(wt["w_dead"].sum().item())),
        "coup": _norm_den(float(wt["w_coup"].sum().item())),
        "sp": _norm_den(float(wt["w_sp"].sum().item()) * 4.0),
        "rhp": _norm_den(float(wt["w_rhp"].sum().item())),
        "pl": _norm_den(float(wt["w_pl"].sum().item())) if plan_coef > 0.0 else 0.0,
    }
    for _, h_off, mf, _ in wt["fut_specs"]:
        denoms[f"fut_{h_off}"] = _norm_den(float(mf.sum().item()))

    if is_m3:
        T_e = int(ep["T"])
        sw_k = int(ep.get("switch_k", 0))
        t_idx = torch.arange(t0, t1, device=device)
        m_s = (t_idx >= 1) & ((t_idx != sw_k) if sw_k > 0 else torch.ones_like(t_idx, dtype=torch.bool))
        m_surp = m_s.float()[None, :, None] * wt["cm"]
        denoms["surp"] = _norm_den(float(m_surp.sum().item()))
        if has_public_world and "a_exec" in ep:
            alive_full = wt["alive_full"]
            cm_m = wt["cm_m"]
            for h_off_w in (1, 4, 16):
                tf_w = (t_idx + h_off_w).clamp_max(T_e - 1)
                vh_w = (t_idx + h_off_w) < T_e
                if sw_k > 0:
                    vh_w = vh_w & ~((t_idx < sw_k) & ((t_idx + h_off_w) >= sw_k))
                valid_w = vh_w[None, :, None] & alive_full[:, tf_w][:, :, None] & cm_m
                mw_w = valid_w.float() * wt["cm"]
                denoms[f"wp_{h_off_w}"] = _norm_den(float(mw_w.sum().item()))
        else:
            for h_off_w in (1, 4, 16):
                denoms[f"wp_{h_off_w}"] = 0.0
    else:
        denoms["surp"] = 0.0
        for h_off_w in (1, 4, 16):
            denoms[f"wp_{h_off_w}"] = 0.0

    if oracle_coef > 0.0:
        tail_w = _tail_weights_m2(ep, pool_sl, tail_weight_max, device)
        w_o, _ = _oracle_weights_and_target_m2(
            ep,
            pool_sl,
            t0,
            t1,
            wt["cm"],
            wt["mm"],
            tail_w,
            blind_dag_start=blind_dag_start,
            blind_dag_mult=blind_dag_mult,
            device=device,
        )
        denoms["orc"] = _norm_den(float(w_o.sum().item()))
    else:
        denoms["orc"] = 0.0

    world_keys = (
        "cm",
        "lin_cv",
        "fr",
        "st",
        "sgn",
        "k",
        "dead",
        "coup",
        "sp",
        "rhp",
        "pl",
        "fut_4",
        "fut_16",
        "fut_48",
        "fut_96",
        "fut_160",
        "surp",
        "wp_1",
        "wp_4",
        "wp_16",
    )
    denoms["_has_world"] = 1.0 if (world_coef > 0.0 and any(denoms[k] > 0.0 for k in world_keys)) else 0.0
    denoms["_has_orc"] = 1.0 if (oracle_coef > 0.0 and denoms["orc"] > 0.0) else 0.0
    denoms["_has_tr"] = 1.0 if (tr_coef > 0.0 and denoms["mm"] > 0.0) else 0.0
    return denoms


def train_base_step_m2(
    policy: AIOM2Net,
    policy_ema: AIOM2Net,
    aux: AuxWorldHeadsM2,
    opt: torch.optim.Optimizer,
    ep: dict[str, Any],
    *,
    chunk_len: int,
    micro_batch: int,
    train_batch: Optional[int] = None,
    oracle_coef: float,
    world_coef: float,
    tr_coef: float,
    plan_coef: float = 0.8,
    blind_dag_start: int = 40,
    blind_dag_mult: float = 0.50,
    tail_weight_max: float = 4.0,
    amp: bool = True,
    device: torch.device,
    wddm_yield_ms: float = 0.0,
    sync_layers: bool = False,
    grad_ckpt: bool | int | str = True,
    grad_clip: float = 1.5,
) -> dict[str, float]:
    B, T = ep["B"], ep["T"]
    t0 = int(torch.randint(0, max(1, T - chunk_len + 1), (1,)).item())
    t1 = min(t0 + chunk_len, T)
    ctx = min(t0, 128)
    s_start = t0 - ctx

    policy.train()
    aux.train()
    policy_ema.eval()
    opt.zero_grad(set_to_none=True)

    # Decouple large rollout batch B (for max env_steps/s) from lean optimizer step batch size!
    if train_batch is not None and 0 < int(train_batch) < B:
        B_eff = int(train_batch)
        idx_pool = torch.randperm(B)[:B_eff].sort().values
        pool_sl: slice | torch.Tensor = idx_pool
    else:
        B_eff = B
        idx_pool = None
        pool_sl = slice(0, B_eff)

    is_m3 = _is_m3(policy)
    has_pub_world = hasattr(policy, "predict_public_world")
    denoms = _precompute_base_global_denoms_m2(
        ep,
        pool_sl,
        t0,
        t1,
        oracle_coef=oracle_coef,
        world_coef=world_coef,
        tr_coef=tr_coef,
        plan_coef=plan_coef,
        blind_dag_start=blind_dag_start,
        blind_dag_mult=blind_dag_mult,
        tail_weight_max=tail_weight_max,
        is_m3=is_m3,
        has_public_world=has_pub_world,
        device=device,
    )

    if denoms["_has_world"] <= 0.0 and denoms["_has_orc"] <= 0.0 and denoms["_has_tr"] <= 0.0:
        # All-invalid / empty-weight chunk (#233): skip backward & opt.step so AdamW momentum/WD never fires!
        return {
            "l_orc": 0.0,
            "l_tr": 0.0,
            "l_world": 0.0,
            "l_plan": 0.0,
            "l_sprof": 0.0,
            "l_rhp": 0.0,
            "unpub_sgn": float("nan"),
            "blind_sgn": float("nan"),
            "logk_mae": float("nan"),
            "infl_mae": float("nan"),
            "act_rms": float("nan"),
            "std_mean": float("nan"),
            "gn": 0.0,
            "skipped_step": 1.0,
        }

    mb = max(1, min(int(micro_batch), B_eff))
    l_orc_tot = 0.0
    l_tr_tot = 0.0
    l_world_tot = 0.0
    l_plan_tot = 0.0
    l_sprof_tot = 0.0
    l_rhp_tot = 0.0
    unpub_hit_tot = unpub_cnt_tot = 0.0
    blind_hit_tot = blind_cnt_tot = 0.0
    logk_sum_tot = logk_cnt_tot = 0.0
    infl_sum_tot = infl_cnt_tot = 0.0
    act_sq_tot = std_sum_tot = mm_cnt_tot = 0.0
    has_any_backward = False
    nonfinite_hit = False

    for b0 in range(0, B_eff, mb):
        b1 = min(b0 + mb, B_eff)
        b_sl: slice | torch.Tensor = idx_pool[b0:b1] if idx_pool is not None else slice(b0, b1)

        alive_full_mb = _ep_alive_before_full(ep, b_sl, device)
        alive_pre = alive_full_mb[:, :t1]
        alive_c = alive_full_mb[:, t0:t1]
        if not bool(alive_c.any().item()):
            continue

        # Sanitize dead post-termination timesteps before forward so NaN/Inf in suffixes never leaks (#233)
        cv_obs = _safe_zero(ep["cv_obs"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None, None])
        cv_val_full = (
            _safe_zero(ep["cv_value"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None])
            if "cv_value" in ep
            else None
        )
        cv_band_full = (
            torch.where(
                alive_pre[:, :, None],
                ep["cv_band"][b_sl, :t1].to(device=device, dtype=torch.float32).clamp_min(1e-12),
                torch.ones((cv_obs.shape[0], t1, ep["ncv"]), device=device, dtype=torch.float32),
            )
            if "cv_band" in ep
            else None
        )
        cv_frame_full = (
            ep["cv_frame_id"][b_sl, :t1].to(device=device, dtype=torch.long)
            if "cv_frame_id" in ep
            else None
        )
        cv_age_full = (
            _safe_zero(ep["cv_age"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None])
            if "cv_age" in ep
            else _safe_zero(torch.expm1(cv_obs[..., 17].clamp(0.0, 6.0)).clamp(0.0, 256.0).round(), alive_pre[:, :, None])
        )
        mv_ak_full = (
            (ep["mv_ach_known"][b_sl, :t1].to(device=device, dtype=torch.bool) & alive_pre[:, :, None]).to(torch.float32)
            if "mv_ach_known" in ep
            else None
        )
        mv_dur_full = (
            _safe_zero(ep["mv_du_real"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None])
            if "mv_du_real" in ep
            else None
        )
        mv_duv_full = (
            (ep["mv_du_real_valid"][b_sl, :t1].to(device=device, dtype=torch.bool) & alive_pre[:, :, None]).to(torch.float32)
            if "mv_du_real_valid" in ep
            else None
        )
        mv_obs = _safe_zero(ep["mv_obs"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None, None])
        pair = _safe_zero(ep["pair"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None, None])
        cm_full = _safe_zero(ep["cm"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None])
        mm_full = _safe_zero(ep["mm"][b_sl, :t1].to(device=device, dtype=torch.float32), alive_pre[:, :, None])
        dual_full = (
            (ep["dual_mv"][b_sl, :t1].to(device=device, dtype=torch.bool) & alive_pre[:, :, None])
            if "dual_mv" in ep
            else None
        )
        ss_full = (
            ep["s_sign"][b_sl, :t1].to(device=device, dtype=torch.float32)
            if "s_sign" in ep
            else None
        )
        ep_pis = bool(ep.get("pair_is_signed", True))
        ss_flip_mb = (
            ss_full is not None
            and ss_full.shape[1] > 1
            and bool((ss_full[:, 1:] * ss_full[:, :-1] < 0).any().item())
        )
        use_dual_mb = (dual_full is not None) and (bool(dual_full.any().item()) or ss_flip_mb)

        a_ema = None
        if tr_coef > 0.0 and denoms["_has_tr"] > 0.0:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                if s_start > 0:
                    e_gh0, e_ms0, e_p0, e_pp0, e_gr0, e_su0 = _warmup_prefix_any(
                        policy_ema, cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start],
                        dual_mv=(dual_full[:, :s_start] if use_dual_mb else None),
                        pair_is_signed=ep_pis,
                        canonical_sign=(ss_full[:, :s_start] if (use_dual_mb and ss_full is not None) else None),
                        force_dual=use_dual_mb,
                        sync_chunks=bool(sync_layers or wddm_yield_ms > 0.0),
                    )
                    _cuda_sync_yield(device, wddm_yield_ms)
                else:
                    e_gh0 = e_ms0 = e_p0 = e_pp0 = e_gr0 = e_su0 = None
                mu_e, _, _, _, _, _, _ = _forward_seq_any(
                    policy_ema,
                    cv_obs[:, s_start:t1], mv_obs[:, s_start:t1], pair[:, s_start:t1], cm_full[:, s_start:t1], mm_full[:, s_start:t1],
                    gru_h0=e_gh0, ms_ema0=e_ms0, pair0_state0=e_p0, pipe_state0=e_pp0, gram_ema0=e_gr0, surprise_state0=e_su0,
                    t_offset=s_start, sync_layers=sync_layers,
                    dual_mv=(dual_full[:, s_start:t1] if use_dual_mb else None),
                    pair_is_signed=ep_pis,
                    canonical_sign=(ss_full[:, s_start:t1] if (use_dual_mb and ss_full is not None) else None),
                    force_dual=use_dual_mb,
                    cv_value=(cv_val_full[:, s_start:t1] if cv_val_full is not None else None),
                    cv_band=(cv_band_full[:, s_start:t1] if cv_band_full is not None else None),
                    cv_frame_id=(cv_frame_full[:, s_start:t1] if cv_frame_full is not None else None),
                    cv_age_steps=cv_age_full[:, s_start:t1],
                    mv_ach_known=(mv_ak_full[:, s_start:t1] if mv_ak_full is not None else None),
                    mv_du_real=(mv_dur_full[:, s_start:t1] if mv_dur_full is not None else None),
                    mv_du_real_valid=(mv_duv_full[:, s_start:t1] if mv_duv_full is not None else None),
                )
                raw_ema_b = getattr(policy_ema, "_orig_mod", policy_ema)
                if hasattr(raw_ema_b, "pop_belief_aux"):
                    raw_ema_b.pop_belief_aux()
                a_ema = torch.tanh(mu_e[:, ctx:].float()) * mm_full[:, t0:t1]
                del mu_e, e_gh0, e_ms0, e_p0, e_pp0, e_gr0, e_su0
            _cuda_sync_yield(device, wddm_yield_ms)

        if s_start > 0:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                gh0, ms0, p0, pp0, gr0, su0 = _warmup_prefix_any(
                    policy, cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start],
                    dual_mv=(dual_full[:, :s_start] if use_dual_mb else None),
                    pair_is_signed=ep_pis,
                    canonical_sign=(ss_full[:, :s_start] if (use_dual_mb and ss_full is not None) else None),
                    force_dual=use_dual_mb,
                    sync_chunks=bool(sync_layers or wddm_yield_ms > 0.0),
                )
            _cuda_sync_yield(device, wddm_yield_ms)
        else:
            gh0 = ms0 = p0 = pp0 = gr0 = su0 = None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            mu_w, lstd_w, hcv_w, hmv_w, zp_w, mus_w, dy0_w = _forward_seq_any(
                policy,
                cv_obs[:, s_start:t1], mv_obs[:, s_start:t1], pair[:, s_start:t1], cm_full[:, s_start:t1], mm_full[:, s_start:t1],
                gru_h0=gh0, ms_ema0=ms0, pair0_state0=p0, pipe_state0=pp0, gram_ema0=gr0, surprise_state0=su0,
                t_offset=s_start, grad_ckpt=grad_ckpt, sync_layers=sync_layers,
                dual_mv=(dual_full[:, s_start:t1] if use_dual_mb else None),
                pair_is_signed=ep_pis,
                canonical_sign=(ss_full[:, s_start:t1] if (use_dual_mb and ss_full is not None) else None),
                force_dual=use_dual_mb,
                cv_value=(cv_val_full[:, s_start:t1] if cv_val_full is not None else None),
                cv_band=(cv_band_full[:, s_start:t1] if cv_band_full is not None else None),
                cv_frame_id=(cv_frame_full[:, s_start:t1] if cv_frame_full is not None else None),
                cv_age_steps=cv_age_full[:, s_start:t1],
                mv_ach_known=(mv_ak_full[:, s_start:t1] if mv_ak_full is not None else None),
                mv_du_real=(mv_dur_full[:, s_start:t1] if mv_dur_full is not None else None),
                mv_du_real_valid=(mv_duv_full[:, s_start:t1] if mv_duv_full is not None else None),
            )
            raw_pol_b = getattr(policy, "_orig_mod", policy)
            belief_pred_dy, _ = raw_pol_b.pop_belief_aux() if hasattr(raw_pol_b, "pop_belief_aux") else (None, None)
        _cuda_sync_yield(device, wddm_yield_ms)

        mu = mu_w[:, ctx:].float()
        lstd = lstd_w[:, ctx:].float()
        h_cv = hcv_w[:, ctx:].float()
        h_mv = hmv_w[:, ctx:].float()
        z_pair = zp_w[:, ctx:].float()
        cm_sl = cm_full[:, t0:t1]
        mm = mm_full[:, t0:t1]
        a_det = torch.tanh(mu) * mm

        if world_coef > 0.0:
            l_world, w_stats = _compute_world_and_plan_loss_m2(
                aux, h_cv, h_mv, z_pair, ep, b_sl, t0, t1, device, plan_coef=plan_coef, denoms=denoms
            )
        else:
            with torch.no_grad():
                l_world, w_stats = _compute_world_and_plan_loss_m2(
                    aux, h_cv, h_mv, z_pair, ep, b_sl, t0, t1, device, plan_coef=plan_coef, denoms=denoms
                )

        # M.3 self-supervised public predictive-surprise & pre-calibrated deployable world head losses
        if is_m3 and world_coef > 0.0:
            t_idx_m3 = torch.arange(t0, t1, device=device)
            sw_k = int(ep.get("switch_k", 0))
            if dy0_w is not None and denoms["surp"] > 0.0:
                dy0_sl = dy0_w[:, ctx:].float()
                m_s = (t_idx_m3 >= 1) & ((t_idx_m3 != sw_k) if sw_k > 0 else torch.ones_like(t_idx_m3, dtype=torch.bool))
                m_surp = m_s.float()[None, :, None] * cm_sl
                dy_pub_sl = _safe_zero(cv_obs[:, t0:t1, :, 1].float(), m_surp > 0.0)
                l_surp = (F.smooth_l1_loss(dy0_sl, dy_pub_sl, beta=0.20, reduction="none") * m_surp).sum() / denoms["surp"]
                l_world = l_world + 0.40 * l_surp
            if "a_exec" in ep and has_pub_world:
                a_ex_sl = _safe_zero(ep["a_exec"][b_sl, t0:t1].to(device=device, dtype=torch.float32), mm > 0.5)
                w_pred = policy.predict_public_world(h_cv, z_pair, a_ex_sl, cm_sl, mm)
                yt_f = ep["yt_bandf"][b_sl].to(device=device, dtype=torch.float32)
                wp_units = validate_aio_m3_world_pred_units(policy, label="train_base_step_m2(policy)")
                if wp_units == "band":
                    if "tol_over_band" not in ep:
                        raise KeyError(
                            "M.3 policy with world_pred_units='band' requires ep['tol_over_band'] "
                            "for observation-bandwidth world_pred supervision"
                        )
                    tob_raw_sl = ep["tol_over_band"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
                else:
                    tob_raw_sl = None
                T_e = int(ep["T"])
                wp_losses = []
                bp_losses = []
                for hi_w, h_off_w in enumerate((1, 4, 16)):
                    dw = denoms[f"wp_{h_off_w}"]
                    if dw <= 0.0:
                        wp_losses.append(torch.zeros((), device=device))
                        continue
                    tf_w = (t_idx_m3 + h_off_w).clamp_max(T_e - 1)
                    vh_w = (t_idx_m3 + h_off_w) < T_e
                    if sw_k > 0:
                        vh_w = vh_w & ~((t_idx_m3 < sw_k) & ((t_idx_m3 + h_off_w) >= sw_k))
                    valid_w = vh_w[None, :, None] & alive_full_mb[:, tf_w][:, :, None] & (cm_sl > 0.5)
                    mw_w = valid_w.float() * cm_sl
                    yt_cur_w = _safe_zero(yt_f[:, t0:t1], valid_w)
                    yt_end_w = _safe_zero(yt_f[:, tf_w], valid_w)
                    dy_raw_w = yt_end_w - yt_cur_w
                    if tob_raw_sl is not None:
                        # Convert `dy / tol` to observation-bandwidth `dy / band_t` BEFORE clamping (#265),
                        # matching OnlineFieldLearner's `(y_{t+h} - y_t) / band_t` across setpoint & scale changes.
                        dy_raw_w = dy_raw_w * _safe_zero(tob_raw_sl, valid_w)
                    dy_t_w = dy_raw_w.clamp(-20.0, 20.0)
                    wp_losses.append(
                        (F.smooth_l1_loss(w_pred[..., hi_w], dy_t_w, beta=0.20, reduction="none") * mw_w).sum() / dw
                    )
                    if belief_pred_dy is not None:
                        bp_sl = belief_pred_dy[:, ctx:, :, hi_w].float()
                        # Align belief readback predictor with publicly observable readback `(y_{t+h}-y_t)/band_t`
                        # whenever both endpoints are known zero-delay samples (#298); fall back to band-scaled
                        # process delta on held slow-analyzer channels (where raw `y` is held).
                        dy_t_belief = symlog(dy_t_w)
                        bp_mw = mw_w
                        if "cv_value" in ep and "cv_band" in ep:
                            cv_v_ep = ep["cv_value"][b_sl].to(device=device, dtype=torch.float32)
                            cv_b_ep = ep["cv_band"][b_sl].to(device=device, dtype=torch.float32).clamp_min(1e-12)
                            cv_o_ep = ep["cv_obs"][b_sl].to(device=device, dtype=torch.float32)
                            kn_cur = cv_o_ep[:, t0:t1, :, 16] > 0.5
                            kn_end = cv_o_ep[:, tf_w, :, 16] > 0.5
                            ag_cur = cv_o_ep[:, t0:t1, :, 17] < 0.40  # log1p(0.5) ~= 0.405
                            ag_end = cv_o_ep[:, tf_w, :, 17] < 0.40
                            pub_pair_ok = valid_w & kn_cur & kn_end & ag_cur & ag_end
                            if "cv_frame_id" in ep:
                                cv_f_ep = ep["cv_frame_id"][b_sl].to(device=device, dtype=torch.long)
                                pub_pair_ok = pub_pair_ok & (cv_f_ep[:, t0:t1] == cv_f_ep[:, tf_w])
                            y_pub_cur = _safe_zero(cv_v_ep[:, t0:t1], pub_pair_ok)
                            y_pub_end = _safe_zero(cv_v_ep[:, tf_w], pub_pair_ok)
                            b_pub_cur = torch.where(pub_pair_ok, cv_b_ep[:, t0:t1], torch.ones_like(y_pub_cur))
                            dy_pub_w = symlog(((y_pub_end - y_pub_cur) / b_pub_cur).clamp(-20.0, 20.0))
                            dy_t_belief = torch.where(pub_pair_ok, dy_pub_w, dy_t_belief)
                            # Skip bad/dropped zero-delay endpoints that cannot be verified publicly
                            bp_ok = valid_w & ((kn_cur & kn_end) | (~ag_cur) | (~ag_end))
                            bp_mw = bp_ok.float() * cm_sl
                        bp_losses.append(
                            (F.smooth_l1_loss(bp_sl, dy_t_belief, beta=0.20, reduction="none") * bp_mw).sum() / dw
                        )
                l_world = l_world + 0.35 * (sum(wp_losses) / float(len(wp_losses)))
                if bp_losses:
                    l_world = l_world + 0.25 * (sum(bp_losses) / float(len(bp_losses)))

        l_orc = torch.zeros((), device=device)
        if oracle_coef > 0.0 and denoms["orc"] > 0.0 and bool(ep["has_oracle"][b_sl].any()):
            tail_w = _tail_weights_m2(ep, b_sl, tail_weight_max, device)
            w_o, o_can = _oracle_weights_and_target_m2(
                ep,
                b_sl,
                t0,
                t1,
                cm_sl,
                mm,
                tail_w,
                blind_dag_start=blind_dag_start,
                blind_dag_mult=blind_dag_mult,
                device=device,
            )
            if float(w_o.sum().item()) > 0.0:
                w_den = denoms["orc"]
                l_orc = (F.smooth_l1_loss(a_det, o_can, beta=0.08, reduction="none") * w_o).sum() / w_den
                # Deep supervision on intermediate LatentMPCPlannerM2 iterations (grounds every refinement pass!)
                if len(mus_w) > 1:
                    l_mid = torch.zeros((), device=device)
                    for mu_i in mus_w[:-1]:
                        a_i = torch.tanh(mu_i[:, ctx:].float()) * mm
                        l_mid = l_mid + (F.smooth_l1_loss(a_i, o_can, beta=0.10, reduction="none") * w_o).sum() / w_den
                    l_orc = l_orc + 0.15 * (l_mid / float(len(mus_w) - 1))

        if a_ema is not None and denoms["mm"] > 0.0:
            l_tr = ((a_det - a_ema).square() * mm).sum() / denoms["mm"]
        else:
            l_tr = torch.zeros((), device=device)

        loss_terms: list[torch.Tensor] = []
        if oracle_coef > 0.0 and l_orc.requires_grad:
            loss_terms.append(float(oracle_coef) * l_orc)
        if world_coef > 0.0 and l_world.requires_grad:
            loss_terms.append(float(world_coef) * l_world)
        if tr_coef > 0.0 and l_tr.requires_grad:
            loss_terms.append(float(tr_coef) * l_tr)
        if loss_terms:
            loss = sum(loss_terms)
            if not bool(torch.isfinite(loss).all().item()):
                nonfinite_hit = True
                opt.zero_grad(set_to_none=True)
                break
            loss.backward()
            has_any_backward = True
        _cuda_sync_yield(device, wddm_yield_ms)

        l_orc_tot += float(l_orc.item())
        l_tr_tot += float(l_tr.item())
        l_world_tot += float(l_world.item())
        l_plan_tot += float(w_stats["l_plan"])
        l_sprof_tot += float(w_stats["l_sprof"])
        l_rhp_tot += float(w_stats["l_rhp"])
        unpub_hit_tot += float(w_stats["_unpub_hit"])
        unpub_cnt_tot += float(w_stats["_unpub_cnt"])
        blind_hit_tot += float(w_stats["_blind_hit"])
        blind_cnt_tot += float(w_stats["_blind_cnt"])
        logk_sum_tot += float(w_stats["_logk_sum"])
        logk_cnt_tot += float(w_stats["_logk_cnt"])
        infl_sum_tot += float(w_stats["_infl_sum"])
        infl_cnt_tot += float(w_stats["_infl_cnt"])
        with torch.no_grad():
            act_sq_tot += float((a_det.square() * mm).sum().item())
            std_sum_tot += float((lstd.exp() * mm).sum().item())
            mm_cnt_tot += float(mm.sum().item())

    step_applied = False
    if has_any_backward and not nonfinite_hit:
        gn = float(nn.utils.clip_grad_norm_(list(policy.parameters()) + list(aux.parameters()), float(grad_clip)).item())
        if math.isfinite(gn):
            opt.step()
            step_applied = True
        else:
            nonfinite_hit = True
            opt.zero_grad(set_to_none=True)
        _cuda_sync_yield(device, wddm_yield_ms)
    else:
        gn = float("nan") if nonfinite_hit else 0.0
        if nonfinite_hit:
            opt.zero_grad(set_to_none=True)

    return {
        "l_orc": l_orc_tot,
        "l_tr": l_tr_tot,
        "l_world": l_world_tot,
        "l_plan": l_plan_tot,
        "l_sprof": l_sprof_tot,
        "l_rhp": l_rhp_tot,
        "unpub_sgn": (unpub_hit_tot / unpub_cnt_tot) if unpub_cnt_tot > 0.0 else float("nan"),
        "blind_sgn": (blind_hit_tot / blind_cnt_tot) if blind_cnt_tot > 0.0 else float("nan"),
        "logk_mae": (logk_sum_tot / logk_cnt_tot) if logk_cnt_tot > 0.0 else float("nan"),
        "infl_mae": (infl_sum_tot / infl_cnt_tot) if infl_cnt_tot > 0.0 else float("nan"),
        "act_rms": math.sqrt(act_sq_tot / max(1.0, mm_cnt_tot)) if mm_cnt_tot > 0.0 else float("nan"),
        "std_mean": (std_sum_tot / max(1.0, mm_cnt_tot)) if mm_cnt_tot > 0.0 else float("nan"),
        "gn": gn,
        "skipped_step": 0.0 if step_applied else 1.0,
        "nonfinite_grad": 1.0 if nonfinite_hit else 0.0,
    }


def train_tree_rl_step_m2(
    policy: AIOM2Net,
    policy_ema: AIOM2Net,
    opt: torch.optim.Optimizer,
    ep: dict[str, Any],
    rec: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    micro_units: int = 1,
    ppo_coef: float = 0.45,
    awr_coef: float = 0.65,
    kl_coef: float = 0.22,
    target_std: float = 0.15,
    std_anchor_coef: float = 0.06,
    clip_eps: float = 0.20,
    dual_clip_c: float = 3.0,
    snap_old_lp: bool = False,
    max_branch_chunk: Optional[int] = None,
    active_branches_only: bool = True,
    cache_ema: bool = True,
    wddm_yield_ms: float = 0.0,
    sync_layers: bool = False,
    grad_ckpt: bool | int | str = True,
    grad_clip: float = 1.0,
    amp: bool = True,
    device: torch.device,
) -> dict[str, float]:
    rec_list = [rec] if isinstance(rec, dict) else list(rec)
    if not rec_list:
        return {"l_ppo": 0.0, "l_awr": 0.0, "l_kl": 0.0, "approx_kl": 0.0, "rl_gn": 0.0}

    policy.train()
    policy_ema.eval()
    opt.zero_grad(set_to_none=True)

    scale_rec = 1.0 / float(len(rec_list))
    target_lstd = math.log(max(0.04, float(target_std)))
    ppo_vals, awr_vals, kl_vals, akl_vals = [], [], [], []
    has_any_backward = False
    nonfinite_hit = False

    for r in rec_list:
        k0 = int(r["k0"])
        H_f = int(r["H"])
        credit_len = min(H_f, max(1, int(r["credit_len"])))
        eval_len = credit_len
        t_cw = r["t_credit_w"][:eval_len].to(device=device, dtype=torch.float32)  # (eval_len,)
        t_cw_cpu = r["t_credit_w"][:eval_len].to(device="cpu", dtype=torch.float32)
        Bf = int(r["Bf"])
        K_pol = int(r["K_pol"])
        n_ppo_br = int(r["n_ppo_br"])
        idx_b = r["idx_b"]

        max_ctx = 64 if ep["ncv"] >= 48 else 96
        ctx = min(k0, max_ctx)
        s_start = k0 - ctx

        mu_step = max(1, min(int(micro_units), Bf))
        br_step = (
            max(1, min(int(max_branch_chunk), K_pol))
            if max_branch_chunk is not None
            else (1 if ep["ncv"] >= 48 else (2 if ep["ncv"] >= 24 else 4))
        )
        if snap_old_lp:
            r["old_lp_seq"] = r["old_lp"][:, :, :eval_len].clone()
        ema_cache: Optional[dict[tuple[int, int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]]] = None
        if cache_ema and kl_coef > 0.0:
            if "_ema_cache" not in r or snap_old_lp:
                r["_ema_cache"] = {}
            ema_cache = r["_ema_cache"]

        # Exact per-unit active-branch mask and global record denominators BEFORE micro-unit chunking (#227, #228)
        gap_w_all = r["gap_w"].to(device="cpu", dtype=torch.float32)
        best_g_all = r["best_g"].to(device="cpu", dtype=torch.long)
        awr_w_all = r["awr_w"].to(device="cpu", dtype=torch.float32)
        mm_all_cpu = r["mm"][:, :, :eval_len].to(device="cpu", dtype=torch.float32)
        if "alive_before" in r:
            alive_all_cpu = r["alive_before"][:, :, :eval_len].to(device="cpu", dtype=torch.bool)
        else:
            alive_all_cpu = torch.ones((Bf, K_pol, eval_len), dtype=torch.bool)
        mm_alive_all_cpu = _safe_zero(mm_all_cpu, alive_all_cpu.unsqueeze(-1))

        if active_branches_only:
            unit_br_active = torch.zeros((Bf, K_pol), dtype=torch.bool)
            if n_ppo_br > 1:
                unit_br_active[:, 1 : min(n_ppo_br, K_pol)] = True
            for li in range(Bf):
                bg_i = int(best_g_all[li].item())
                if float(awr_w_all[li].item()) > 0.0 and 0 <= bg_i < K_pol:
                    unit_br_active[li, bg_i] = True
                if not bool(unit_br_active[li].any().item()) and K_pol > 0:
                    unit_br_active[li, 0] = True
        else:
            unit_br_active = torch.ones((Bf, K_pol), dtype=torch.bool)

        if n_ppo_br > 1:
            ppo_valid_all = alive_all_cpu[:, 1 : min(n_ppo_br, K_pol), :] & (
                mm_alive_all_cpu[:, 1 : min(n_ppo_br, K_pol), :].sum(dim=-1) > 0.5
            )
            ppo_denom_global = _norm_den(float((gap_w_all[:, None, None] * ppo_valid_all.float()).sum().item()))
        else:
            ppo_denom_global = 0.0

        ar_bf_cpu = torch.arange(Bf, dtype=torch.long)
        bg_safe_cpu = best_g_all.clamp(0, max(0, K_pol - 1))
        awr_mm_all = mm_alive_all_cpu[ar_bf_cpu, bg_safe_cpu]
        if "awr_t_mask" in r:
            awr_tm_all = r["awr_t_mask"][:, :eval_len].to(device="cpu", dtype=torch.float32)
        else:
            awr_tm_all = torch.ones((Bf, eval_len), dtype=torch.float32)
        if "awr_mv_mask" in r:
            awr_mvm_all = r["awr_mv_mask"][:, :eval_len].to(device="cpu", dtype=torch.float32)
        else:
            awr_mvm_all = torch.ones_like(awr_mm_all)
        awr_denom_global = _norm_den(
            float(((awr_w_all * gap_w_all)[:, None, None] * (t_cw_cpu[None, :] * awr_tm_all)[:, :, None] * awr_mvm_all * awr_mm_all).sum().item())
        )
        kl_mask_all = mm_alive_all_cpu * unit_br_active[:, :, None, None].float()
        kl_denom_global = _norm_den(float(kl_mask_all.sum().item()))

        rec_active = (
            (ppo_coef > 0.0 and ppo_denom_global > 0.0)
            or (awr_coef > 0.0 and awr_denom_global > 0.0)
            or ((kl_coef > 0.0 or std_anchor_coef > 0.0) and kl_denom_global > 0.0)
        )
        if not rec_active:
            ppo_vals.append(0.0)
            awr_vals.append(0.0)
            kl_vals.append(0.0)
            akl_vals.append(0.0)
            continue

        r_ppo_sum = r_awr_sum = r_kl_sum = r_akl_sum = r_clip_den = 0.0

        for u0 in range(0, Bf, mu_step):
            u1 = min(u0 + mu_step, Bf)
            Bu = u1 - u0
            orig_idx = idx_b[u0:u1]
            N_tok = ep["ncv"] + ep["nmv"]

            gap_w = gap_w_all[u0:u1].to(device=device, dtype=torch.float32)
            best_g = best_g_all[u0:u1].to(device=device, dtype=torch.long)
            awr_w = awr_w_all[u0:u1].to(device=device, dtype=torch.float32)
            awr_tm_u = awr_tm_all[u0:u1].to(device=device, dtype=torch.float32)
            awr_mvm_u = awr_mvm_all[u0:u1].to(device=device, dtype=torch.float32)
            ub_u = unit_br_active[u0:u1]

            active_gs = [g_i for g_i in range(K_pol) if bool(ub_u[:, g_i].any().item())]
            if not active_gs:
                continue

            chunks_g: list[list[int]] = [active_gs[i : i + br_step] for i in range(0, len(active_gs), br_step)]
            need_ema_warmup = (kl_coef > 0.0) and (s_start > 0) and (
                ema_cache is None or any((u0, u1, tuple(cg)) not in ema_cache for cg in chunks_g)
            )

            ep_pis_r = bool(ep.get("pair_is_signed", True))
            has_dual_r = ("dual_mv" in ep) and ("dual_mv" in r)
            has_ss_r = ("s_sign" in ep) and ("s_sign" in r)
            use_dual_u = bool(
                has_dual_r
                and (
                    bool(ep["dual_mv"][orig_idx, :k0].any().item())
                    or bool(r["dual_mv"][u0:u1, active_gs, :eval_len].any().item())
                )
            )
            if s_start > 0:
                p_cv0 = ep["cv_obs"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_mv0 = ep["mv_obs"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_pr0 = ep["pair"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_cm0 = ep["cm"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_mm0 = ep["mm"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_dm0 = ep["dual_mv"][orig_idx, :s_start].to(device=device, dtype=torch.bool) if use_dual_u else None
                p_ss0 = ep["s_sign"][orig_idx, :s_start].to(device=device, dtype=torch.float32) if (use_dual_u and has_ss_r) else None
                if "alive_before" in ep:
                    al_p0 = ep["alive_before"][orig_idx, :s_start].to(device=device, dtype=torch.bool)
                    p_cv0 = _safe_zero(p_cv0, al_p0[:, :, None, None])
                    p_mv0 = _safe_zero(p_mv0, al_p0[:, :, None, None])
                    p_pr0 = _safe_zero(p_pr0, al_p0[:, :, None, None])
                    p_cm0 = _safe_zero(p_cm0, al_p0[:, :, None])
                    p_mm0 = _safe_zero(p_mm0, al_p0[:, :, None])
                    if p_dm0 is not None:
                        p_dm0 = p_dm0 & al_p0[:, :, None]
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    gh_b, ms_b, p0_b, pp_b, gr_b, su_b = _warmup_prefix_any(
                        policy, p_cv0, p_mv0, p_pr0, p_cm0, p_mm0,
                        dual_mv=p_dm0, pair_is_signed=ep_pis_r, canonical_sign=p_ss0, force_dual=use_dual_u,
                        sync_chunks=bool(sync_layers or wddm_yield_ms > 0.0),
                    )
                    _cuda_sync_yield(device, wddm_yield_ms)
                    if need_ema_warmup:
                        e_gh_b, e_ms_b, e_p0_b, e_pp_b, e_gr_b, e_su_b = _warmup_prefix_any(
                            policy_ema, p_cv0, p_mv0, p_pr0, p_cm0, p_mm0,
                            dual_mv=p_dm0, pair_is_signed=ep_pis_r, canonical_sign=p_ss0, force_dual=use_dual_u,
                            sync_chunks=bool(sync_layers or wddm_yield_ms > 0.0),
                        )
                        _cuda_sync_yield(device, wddm_yield_ms)
                    else:
                        e_gh_b = e_ms_b = e_p0_b = e_pp_b = e_gr_b = e_su_b = None
            else:
                gh_b = ms_b = p0_b = pp_b = gr_b = su_b = e_gh_b = e_ms_b = e_p0_b = e_pp_b = e_gr_b = e_su_b = None

            if ctx > 0:
                c_cv_u = ep["cv_obs"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_cvv_u = (
                    ep["cv_value"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                    if "cv_value" in ep
                    else None
                )
                c_cvb_u = (
                    ep["cv_band"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32).clamp_min(1e-12)
                    if "cv_band" in ep
                    else None
                )
                c_cvf_u = (
                    ep["cv_frame_id"][orig_idx, s_start:k0].to(device=device, dtype=torch.long)
                    if "cv_frame_id" in ep
                    else None
                )
                c_cva_u = (
                    ep["cv_age"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                    if "cv_age" in ep
                    else torch.expm1(c_cv_u[..., 17].clamp(0.0, 6.0)).clamp(0.0, 256.0).round()
                )
                c_mvak_u = (
                    ep["mv_ach_known"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                    if "mv_ach_known" in ep
                    else None
                )
                c_mvdur_u = (
                    ep["mv_du_real"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                    if "mv_du_real" in ep
                    else None
                )
                c_mvduv_u = (
                    ep["mv_du_real_valid"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                    if "mv_du_real_valid" in ep
                    else None
                )
                c_mv_u = ep["mv_obs"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_pr_u = ep["pair"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_cm_u = ep["cm"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_mm_u = ep["mm"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_dm_u = ep["dual_mv"][orig_idx, s_start:k0].to(device=device, dtype=torch.bool) if use_dual_u else None
                c_ss_u = ep["s_sign"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32) if (use_dual_u and has_ss_r) else None
                if "alive_before" in ep:
                    al_c0 = ep["alive_before"][orig_idx, s_start:k0].to(device=device, dtype=torch.bool)
                    c_cv_u = _safe_zero(c_cv_u, al_c0[:, :, None, None])
                    if c_cvv_u is not None:
                        c_cvv_u = _safe_zero(c_cvv_u, al_c0[:, :, None])
                    if c_cvb_u is not None:
                        c_cvb_u = torch.where(al_c0[:, :, None], c_cvb_u, torch.ones_like(c_cvb_u))
                    if c_cva_u is not None:
                        c_cva_u = _safe_zero(c_cva_u, al_c0[:, :, None])
                    if c_mvak_u is not None:
                        c_mvak_u = _safe_zero(c_mvak_u, al_c0[:, :, None])
                    if c_mvdur_u is not None:
                        c_mvdur_u = _safe_zero(c_mvdur_u, al_c0[:, :, None])
                    if c_mvduv_u is not None:
                        c_mvduv_u = _safe_zero(c_mvduv_u, al_c0[:, :, None])
                    c_mv_u = _safe_zero(c_mv_u, al_c0[:, :, None, None])
                    c_pr_u = _safe_zero(c_pr_u, al_c0[:, :, None, None])
                    c_cm_u = _safe_zero(c_cm_u, al_c0[:, :, None])
                    c_mm_u = _safe_zero(c_mm_u, al_c0[:, :, None])
                    if c_dm_u is not None:
                        c_dm_u = c_dm_u & al_c0[:, :, None]
            else:
                c_cv_u = c_cvv_u = c_cvb_u = c_cvf_u = c_cva_u = c_mvak_u = c_mvdur_u = c_mvduv_u = c_mv_u = c_pr_u = c_cm_u = c_mm_u = c_dm_u = c_ss_u = None

            for g_list in chunks_g:
                Kg = len(g_list)
                g_key = (u0, u1, tuple(g_list))
                has_cached_ema = (ema_cache is not None) and (g_key in ema_cache)

                alive_cg = alive_all_cpu[u0:u1, g_list].to(device=device, dtype=torch.bool)  # (Bu, Kg, eval_len)
                if not bool(alive_cg.any().item()):
                    continue

                if s_start > 0:
                    assert gh_b is not None and ms_b is not None and p0_b is not None and pp_b is not None and gr_b is not None
                    N_st_b = int(ms_b.e1.shape[1])
                    rep_k = torch.arange(Bu, device=device).repeat_interleave(Kg)
                    gh0 = gh_b.reshape(2, Bu, N_st_b, policy.d)[:, rep_k].reshape(2, Bu * Kg * N_st_b, policy.d).contiguous()
                    ms0 = CascadedEMACache(e1=ms_b.e1[rep_k].contiguous(), e2=ms_b.e2[rep_k].contiguous())
                    p0_0 = dataclasses.replace(p0_b, ema=p0_b.ema[rep_k].contiguous(), km_ring=p0_b.km_ring[rep_k].contiguous(), prev_cv=p0_b.prev_cv[rep_k].contiguous(), prev_mv=p0_b.prev_mv[rep_k].contiguous())
                    pp0 = PipeRingCache(mv_ring=pp_b.mv_ring[rep_k].contiguous(), ptr=pp_b.ptr, filled=pp_b.filled)
                    gr0 = gr_b[rep_k].contiguous()
                    su0 = (
                        SurpriseCacheM3(prev_hcv=su_b.prev_hcv[rep_k].contiguous(), prev_zp=su_b.prev_zp[rep_k].contiguous(), has_prev=su_b.has_prev)
                        if su_b is not None
                        else None
                    )

                    if kl_coef > 0.0 and not has_cached_ema:
                        assert e_gh_b is not None and e_ms_b is not None and e_p0_b is not None and e_pp_b is not None and e_gr_b is not None
                        e_gh0 = e_gh_b.reshape(2, Bu, N_st_b, policy.d)[:, rep_k].reshape(2, Bu * Kg * N_st_b, policy.d).contiguous()
                        e_ms0 = CascadedEMACache(e1=e_ms_b.e1[rep_k].contiguous(), e2=e_ms_b.e2[rep_k].contiguous())
                        e_p0_0 = dataclasses.replace(e_p0_b, ema=e_p0_b.ema[rep_k].contiguous(), km_ring=e_p0_b.km_ring[rep_k].contiguous(), prev_cv=e_p0_b.prev_cv[rep_k].contiguous(), prev_mv=e_p0_b.prev_mv[rep_k].contiguous())
                        e_pp0 = PipeRingCache(mv_ring=e_pp_b.mv_ring[rep_k].contiguous(), ptr=e_pp_b.ptr, filled=e_pp_b.filled)
                        e_gr0 = e_gr_b[rep_k].contiguous()
                        e_su0 = (
                            SurpriseCacheM3(prev_hcv=e_su_b.prev_hcv[rep_k].contiguous(), prev_zp=e_su_b.prev_zp[rep_k].contiguous(), has_prev=e_su_b.has_prev)
                            if e_su_b is not None
                            else None
                        )
                    else:
                        e_gh0 = e_ms0 = e_p0_0 = e_pp0 = e_gr0 = e_su0 = None
                else:
                    gh0 = ms0 = p0_0 = pp0 = gr0 = su0 = e_gh0 = e_ms0 = e_p0_0 = e_pp0 = e_gr0 = e_su0 = None

                # Sanitize dead post-termination timesteps before forward so NaN/Inf in suffixes never leaks (#228)
                b_cv = _safe_zero(r["cv_obs"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None, None])
                b_cvv = (
                    _safe_zero(r["cv_value"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                    if "cv_value" in r
                    else None
                )
                b_cvb = (
                    torch.where(
                        alive_cg[:, :, :, None],
                        r["cv_band"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32).clamp_min(1e-12),
                        torch.ones((Bu, Kg, eval_len, ep["ncv"]), device=device, dtype=torch.float32),
                    )
                    if "cv_band" in r
                    else None
                )
                b_cvf = (
                    r["cv_frame_id"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.long)
                    if "cv_frame_id" in r
                    else None
                )
                b_cva = (
                    _safe_zero(r["cv_age"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                    if "cv_age" in r
                    else _safe_zero(torch.expm1(b_cv[..., 17].clamp(0.0, 6.0)).clamp(0.0, 256.0).round(), alive_cg[:, :, :, None])
                )
                b_mvak = (
                    _safe_zero(r["mv_ach_known"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                    if "mv_ach_known" in r
                    else None
                )
                b_mvdur = (
                    _safe_zero(r["mv_du_real"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                    if "mv_du_real" in r
                    else None
                )
                b_mvduv = (
                    _safe_zero(r["mv_du_real_valid"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                    if "mv_du_real_valid" in r
                    else None
                )
                b_mv = _safe_zero(r["mv_obs"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None, None])
                b_pr = _safe_zero(r["pair"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None, None])
                b_cm = _safe_zero(r["cm"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                b_mm = _safe_zero(r["mm"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32), alive_cg[:, :, :, None])
                b_dm = (
                    (r["dual_mv"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.bool) & alive_cg[:, :, :, None])
                    if use_dual_u
                    else None
                )
                b_ss = (
                    r["s_sign"][u0:u1, g_list, :eval_len].to(device=device, dtype=torch.float32)
                    if (use_dual_u and has_ss_r)
                    else None
                )

                if ctx > 0:
                    assert c_cv_u is not None and c_mv_u is not None and c_pr_u is not None and c_cm_u is not None and c_mm_u is not None
                    cv_in = torch.cat((c_cv_u[:, None].expand(-1, Kg, -1, -1, -1), b_cv), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"], CF_M2)
                    cvv_in = (
                        torch.cat((c_cvv_u[:, None].expand(-1, Kg, -1, -1), b_cvv), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"])
                        if (c_cvv_u is not None and b_cvv is not None)
                        else None
                    )
                    cvb_in = (
                        torch.cat((c_cvb_u[:, None].expand(-1, Kg, -1, -1), b_cvb), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"])
                        if (c_cvb_u is not None and b_cvb is not None)
                        else None
                    )
                    cvf_in = (
                        torch.cat((c_cvf_u[:, None].expand(-1, Kg, -1, -1), b_cvf), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"])
                        if (c_cvf_u is not None and b_cvf is not None)
                        else None
                    )
                    cva_in = (
                        torch.cat((c_cva_u[:, None].expand(-1, Kg, -1, -1), b_cva), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"])
                        if (c_cva_u is not None and b_cva is not None)
                        else None
                    )
                    mvak_in = (
                        torch.cat((c_mvak_u[:, None].expand(-1, Kg, -1, -1), b_mvak), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                        if (c_mvak_u is not None and b_mvak is not None)
                        else None
                    )
                    mvdur_in = (
                        torch.cat((c_mvdur_u[:, None].expand(-1, Kg, -1, -1), b_mvdur), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                        if (c_mvdur_u is not None and b_mvdur is not None)
                        else None
                    )
                    mvduv_in = (
                        torch.cat((c_mvduv_u[:, None].expand(-1, Kg, -1, -1), b_mvduv), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                        if (c_mvduv_u is not None and b_mvduv is not None)
                        else None
                    )
                    mv_in = torch.cat((c_mv_u[:, None].expand(-1, Kg, -1, -1, -1), b_mv), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"], int(b_mv.shape[-1]))
                    pr_in = torch.cat((c_pr_u[:, None].expand(-1, Kg, -1, -1, -1), b_pr), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"], ep["nmv"])
                    cm_in = torch.cat((c_cm_u[:, None].expand(-1, Kg, -1, -1), b_cm), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["ncv"])
                    mm_in = torch.cat((c_mm_u[:, None].expand(-1, Kg, -1, -1), b_mm), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                    dm_in = (
                        torch.cat((c_dm_u[:, None].expand(-1, Kg, -1, -1), b_dm), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                        if (use_dual_u and c_dm_u is not None and b_dm is not None)
                        else None
                    )
                    ss_in = (
                        torch.cat((c_ss_u[:, None].expand(-1, Kg, -1, -1), b_ss), dim=2).reshape(Bu * Kg, ctx + eval_len, ep["nmv"])
                        if (use_dual_u and c_ss_u is not None and b_ss is not None)
                        else None
                    )
                else:
                    cv_in = b_cv.reshape(Bu * Kg, eval_len, ep["ncv"], CF_M2)
                    cvv_in = b_cvv.reshape(Bu * Kg, eval_len, ep["ncv"]) if b_cvv is not None else None
                    cvb_in = b_cvb.reshape(Bu * Kg, eval_len, ep["ncv"]) if b_cvb is not None else None
                    cvf_in = b_cvf.reshape(Bu * Kg, eval_len, ep["ncv"]) if b_cvf is not None else None
                    cva_in = b_cva.reshape(Bu * Kg, eval_len, ep["ncv"]) if b_cva is not None else None
                    mvak_in = b_mvak.reshape(Bu * Kg, eval_len, ep["nmv"]) if b_mvak is not None else None
                    mvdur_in = b_mvdur.reshape(Bu * Kg, eval_len, ep["nmv"]) if b_mvdur is not None else None
                    mvduv_in = b_mvduv.reshape(Bu * Kg, eval_len, ep["nmv"]) if b_mvduv is not None else None
                    mv_in = b_mv.reshape(Bu * Kg, eval_len, ep["nmv"], int(b_mv.shape[-1]))
                    pr_in = b_pr.reshape(Bu * Kg, eval_len, ep["ncv"], ep["nmv"])
                    cm_in = b_cm.reshape(Bu * Kg, eval_len, ep["ncv"])
                    mm_in = b_mm.reshape(Bu * Kg, eval_len, ep["nmv"])
                    dm_in = b_dm.reshape(Bu * Kg, eval_len, ep["nmv"]) if (use_dual_u and b_dm is not None) else None
                    ss_in = b_ss.reshape(Bu * Kg, eval_len, ep["nmv"]) if (use_dual_u and b_ss is not None) else None

                mu_ema = lstd_ema = None
                if kl_coef > 0.0 and kl_denom_global > 0.0:
                    if has_cached_ema and ema_cache is not None:
                        mu_ema_c, lstd_ema_c = ema_cache[g_key]
                        mu_ema = mu_ema_c.to(device=device, dtype=torch.float32)
                        lstd_ema = lstd_ema_c.to(device=device, dtype=torch.float32)
                    else:
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                            mu_e_all, lstd_e_all, _, _, _, _, _ = _forward_seq_any(
                                policy_ema,
                                cv_in, mv_in, pr_in, cm_in, mm_in,
                                gru_h0=e_gh0, ms_ema0=e_ms0, pair0_state0=e_p0_0, pipe_state0=e_pp0, gram_ema0=e_gr0, surprise_state0=e_su0,
                                t_offset=s_start, sync_layers=sync_layers,
                                dual_mv=dm_in, pair_is_signed=ep_pis_r, canonical_sign=ss_in, force_dual=use_dual_u,
                                cv_value=cvv_in, cv_band=cvb_in, cv_frame_id=cvf_in, cv_age_steps=cva_in, mv_ach_known=mvak_in,
                                mv_du_real=mvdur_in, mv_du_real_valid=mvduv_in,
                            )
                            raw_ema_t = getattr(policy_ema, "_orig_mod", policy_ema)
                            if hasattr(raw_ema_t, "pop_belief_aux"):
                                raw_ema_t.pop_belief_aux()
                            mu_ema = mu_e_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])
                            lstd_ema = lstd_e_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])
                            del mu_e_all, lstd_e_all
                        if ema_cache is not None:
                            ema_cache[g_key] = (mu_ema.half().cpu(), lstd_ema.half().cpu())
                        _cuda_sync_yield(device, wddm_yield_ms)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    mu_all, lstd_all, _, _, _, _, _ = _forward_seq_any(
                        policy,
                        cv_in, mv_in, pr_in, cm_in, mm_in,
                        gru_h0=gh0, ms_ema0=ms0, pair0_state0=p0_0, pipe_state0=pp0, gram_ema0=gr0, surprise_state0=su0,
                        t_offset=s_start, grad_ckpt=grad_ckpt, sync_layers=sync_layers,
                        dual_mv=dm_in, pair_is_signed=ep_pis_r, canonical_sign=ss_in, force_dual=use_dual_u,
                        cv_value=cvv_in, cv_band=cvb_in, cv_frame_id=cvf_in, cv_age_steps=cva_in, mv_ach_known=mvak_in,
                        mv_du_real=mvdur_in, mv_du_real_valid=mvduv_in,
                    )
                    raw_pol_t = getattr(policy, "_orig_mod", policy)
                    if hasattr(raw_pol_t, "pop_belief_aux"):
                        raw_pol_t.pop_belief_aux()
                _cuda_sync_yield(device, wddm_yield_ms)

                mu = mu_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])
                lstd = lstd_all[:, ctx:].float().reshape(Bu, Kg, eval_len, ep["nmv"])

                l_ppo = torch.zeros((), device=device)
                ppo_pairs = [(loc_i, g_orig) for loc_i, g_orig in enumerate(g_list) if 1 <= g_orig < n_ppo_br]
                if ppo_coef > 0.0 and ppo_denom_global > 0.0 and ppo_pairs:
                    loc_idx = [p[0] for p in ppo_pairs]
                    orig_gs = [p[1] for p in ppo_pairs]
                    ppo_mm = b_mm[:, loc_idx]
                    ppo_valid = alive_cg[:, loc_idx] & (ppo_mm.sum(dim=-1) > 0.5)
                    if bool(ppo_valid.any().item()):
                        a_raw_s = _safe_zero(r["a_raw"][u0:u1, orig_gs, :eval_len].to(device=device, dtype=torch.float32), ppo_valid.unsqueeze(-1))
                        adv_s = _safe_zero(r["adv"][u0:u1, orig_gs, :eval_len].to(device=device, dtype=torch.float32), ppo_valid)
                        new_lp, _ = _mv_mean_log_prob(a_raw_s, mu[:, loc_idx], lstd[:, loc_idx], ppo_mm)
                        if snap_old_lp:
                            old_lp_s = new_lp.detach()
                            r["old_lp_seq"][u0:u1, orig_gs] = old_lp_s.cpu()
                        else:
                            old_lp_s = _safe_zero(
                                r.get("old_lp_seq", r["old_lp"][:, :, :eval_len])[u0:u1, orig_gs].to(device=device, dtype=torch.float32),
                                ppo_valid,
                            )
                        log_ratio = _safe_zero((new_lp - old_lp_s).clamp(-2.5, 2.5), ppo_valid)
                        ratio = log_ratio.exp()
                        ppo_min = torch.minimum(ratio * adv_s, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_s)
                        ppo_obj = torch.where(adv_s < 0.0, torch.maximum(ppo_min, float(dual_clip_c) * adv_s), ppo_min)
                        ppo_w = gap_w[:, None, None] * ppo_valid.float()
                        l_ppo = -(ppo_obj * ppo_w).sum() / ppo_denom_global
                        r_akl_sum += float((log_ratio.abs() * ppo_valid.float()).sum().item())
                        r_clip_den += float(ppo_valid.float().sum().item())

                l_awr = torch.zeros((), device=device)
                if awr_coef > 0.0 and awr_denom_global > 0.0:
                    g_to_loc = {g_orig: loc_i for loc_i, g_orig in enumerate(g_list)}
                    win_u: list[int] = []
                    win_loc: list[int] = []
                    win_orig: list[int] = []
                    for li in range(Bu):
                        bg_i = int(best_g[li].item())
                        if float(awr_w[li].item()) > 0.0 and bg_i in g_to_loc:
                            win_u.append(li)
                            win_loc.append(g_to_loc[bg_i])
                            win_orig.append(bg_i)
                    if win_u:
                        wi = torch.tensor(win_u, device=device, dtype=torch.long)
                        gi = torch.tensor(win_loc, device=device, dtype=torch.long)
                        mm_win = b_mm[wi, gi]
                        w_win = (
                            (awr_w[wi] * gap_w[wi])[:, None, None]
                            * (t_cw[None, :] * awr_tm_u[wi])[:, :, None]
                            * awr_mvm_u[wi]
                            * mm_win
                        )
                        if float(w_win.sum().item()) > 0.0:
                            a_det_win = torch.tanh(mu[wi, gi]) * mm_win
                            a_tgt_win = _safe_zero(
                                r["a_exec"][u0:u1][win_u, win_orig, :eval_len].to(device=device, dtype=torch.float32),
                                w_win > 0.0,
                            )
                            l_awr = (F.smooth_l1_loss(a_det_win, a_tgt_win, beta=0.08, reduction="none") * w_win).sum() / awr_denom_global

                # Per-unit active-branch mask eliminates micro-batch union leakage into KL & std regularizers (#227)
                ub_cg = ub_u[:, g_list].to(device=device, dtype=torch.float32)[:, :, None, None]
                kl_m = b_mm * ub_cg
                l_kl = torch.zeros((), device=device)
                l_std = torch.zeros((), device=device)
                if kl_denom_global > 0.0 and float(kl_m.sum().item()) > 0.0:
                    if kl_coef > 0.0 and mu_ema is not None and lstd_ema is not None:
                        kl_u_w = torch.where(awr_w > 1.5, torch.full_like(awr_w, 0.50), torch.ones_like(awr_w))[:, None, None, None]
                        kl_j = (torch.tanh(mu) - torch.tanh(mu_ema)).square() + 0.15 * (lstd - lstd_ema).square()
                        l_kl = (kl_j * kl_u_w * kl_m).sum() / kl_denom_global
                    if std_anchor_coef > 0.0:
                        l_std = ((lstd - target_lstd).square() * kl_m).sum() / kl_denom_global

                loss_terms: list[torch.Tensor] = []
                if ppo_coef > 0.0 and l_ppo.requires_grad:
                    loss_terms.append(float(ppo_coef) * l_ppo)
                if awr_coef > 0.0 and l_awr.requires_grad:
                    loss_terms.append(float(awr_coef) * l_awr)
                if kl_coef > 0.0 and l_kl.requires_grad:
                    loss_terms.append(float(kl_coef) * l_kl)
                if std_anchor_coef > 0.0 and l_std.requires_grad:
                    loss_terms.append(float(std_anchor_coef) * l_std)
                if loss_terms:
                    loss = sum(loss_terms) * scale_rec
                    if not bool(torch.isfinite(loss).all().item()):
                        nonfinite_hit = True
                        opt.zero_grad(set_to_none=True)
                        del loss
                        break
                    loss.backward()
                    has_any_backward = True
                    del loss
                _cuda_sync_yield(device, wddm_yield_ms)
                r_ppo_sum += float(l_ppo.item())
                r_awr_sum += float(l_awr.item())
                r_kl_sum += float(l_kl.item())
                del mu_all, lstd_all, mu, lstd, mu_ema, lstd_ema
            if nonfinite_hit:
                break

        if nonfinite_hit:
            break
        ppo_vals.append(r_ppo_sum)
        awr_vals.append(r_awr_sum)
        kl_vals.append(r_kl_sum)
        akl_vals.append(r_akl_sum / max(1.0, r_clip_den))

    step_applied = False
    if has_any_backward and not nonfinite_hit:
        gn = float(nn.utils.clip_grad_norm_(policy.parameters(), float(grad_clip)).item())
        if math.isfinite(gn):
            opt.step()
            step_applied = True
        else:
            nonfinite_hit = True
            opt.zero_grad(set_to_none=True)
        _cuda_sync_yield(device, wddm_yield_ms)
    else:
        gn = float("nan") if nonfinite_hit else 0.0
        if nonfinite_hit:
            opt.zero_grad(set_to_none=True)
    return {
        "l_ppo": float(np.mean(ppo_vals)) if ppo_vals else 0.0,
        "l_awr": float(np.mean(awr_vals)) if awr_vals else 0.0,
        "l_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
        "approx_kl": float(np.mean(akl_vals)) if akl_vals else 0.0,
        "rl_gn": gn,
        "skipped_step": 0.0 if step_applied else 1.0,
        "nonfinite_grad": 1.0 if nonfinite_hit else 0.0,
    }


# ==============================================================================
# 3. Exact Frozen 720-Step AIOGym Bench + 10-Case Classical Pathology Evaluator
# ==============================================================================
@torch.no_grad()
def evaluate_aiogym_bench_m2(
    policy: AIOM2Net,
    refs_dir: Path,
    device: torch.device,
    *,
    suites: tuple[tuple[str, int, str], ...] = FULL_8TRACK_SUITES_720,
    steps: int = 720,
    cached_batches: Optional[dict[str, Any]] = None,
    amp: bool = True,
    sim_device: str = "auto",
    skip_mech_below_gpu_mean: Optional[float] = None,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    policy.eval()
    _maybe_trim_cuda_cache(device, force=True)
    results: dict[str, dict[str, float]] = {}
    ordered_suites = tuple(s for s in suites if not s[0].startswith("mech-")) + tuple(s for s in suites if s[0].startswith("mech-"))
    gpu_scores_main: list[float] = []
    for name, n_units, ref_file in ordered_suites:
        if name.startswith("mech-") and skip_mech_below_gpu_mean is not None and gpu_scores_main:
            g_mean = float(np.mean(gpu_scores_main))
            if g_mean < float(skip_mech_below_gpu_mean):
                print(
                    f"    [eval] Skipping CPU {name:16s} while GPU mean {g_mean:+.1f} < {float(skip_mech_below_gpu_mean):+.1f}",
                    flush=True,
                )
                continue
        track = load_eval_track_detailed(refs_dir, name, n_units, ref_file, steps, cached_batches)
        if not track.runnable or track.batches is None:
            print(f"[eval] Skipping {name} ({ref_file}): {track.reason}. Check the frozen pack and refs.", flush=True)
            continue
        batches_cpu = track.batches
        t_s0 = time.time()
        run_batches = batches_cpu if (name.startswith("mech-") or sim_device in ("cpu", "hybrid")) else [b.to(device) for b in batches_cpu]
        ctl = _make_controller(policy, device=device, amp=amp)
        res = PublicRunner(unpaired=(name == "unpaired-12x5")).run(run_batches, ctl, steps=steps)
        ul = res.unit_losses.detach().cpu().numpy()
        if track.normalizable and track.scale is not None:
            _, unit_sc, _ = per_unit_recovery(ul, track.scale.hold_losses, track.scale.oracle_losses, tau_floor=track.scale.tau_floor)
            results[name] = {
                "status": "scored",
                "score": round(float(np.mean(unit_sc)), 2),
                "med": round(float(np.median(unit_sc)), 2),
                "loss": round(float(ul.mean()), 2),
                "safe": round(float(res.safe_pct), 1),
                "in_spec_pct": round(float(res.in_spec_pct), 1),
                "action_tv": round(float(res.mean_tv), 4),
            }
            if (not name.startswith("mech-")) and name != "unpaired-12x5":
                gpu_scores_main.append(results[name]["score"])
            print(f"    [eval] {name:16s} score={results[name]['score']:+6.1f} med={results[name]['med']:+6.1f} safe={results[name]['safe']:5.1f}% ({time.time()-t_s0:.1f}s)", flush=True)
        else:
            raw_sum = summarize_raw_track_result(res, track)
            results[name] = raw_sum
            print(
                f"    [eval] {name:16s} RAW_ONLY loss={raw_sum['loss']:.2f} safe={raw_sum['safe']:5.1f}% "
                f"in_spec={raw_sum['in_spec_pct']:5.1f}% tv={raw_sum['action_tv']:.3f} "
                f"({track.reason}) ({time.time()-t_s0:.1f}s)",
                flush=True,
            )
        del run_batches, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ctl_cls = _make_controller(policy, device=device, amp=amp)
    classical = evaluate_classical_pathologies_m2(ctl_cls, device)
    return results, classical


def _archive_legacy_best_dev(
    meta: dict[str, Any],
    *,
    current_best_dev_id: str,
    migrated_at_iter: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Preserve historical `best_dev` records for audit whenever the dev scoring protocol changes."""
    history: list[dict[str, Any]] = [
        dict(item) for item in (meta.get("legacy_best_dev_history") or []) if isinstance(item, dict)
    ]
    raw_score = meta.get("best_dev")
    old_id = meta.get("best_dev_id")
    has_finite_score = isinstance(raw_score, (int, float)) and math.isfinite(raw_score) and float(raw_score) > -1e8
    if not has_finite_score:
        return history, False
    mismatched = (old_id != current_best_dev_id) or (float(raw_score) > DEV_VAL_SCORE_MAX + 1e-6)
    if not mismatched:
        return history, False
    entry = {
        "best_dev": round(float(raw_score), 4),
        "best_dev_id": old_id,
        "dev_protocol": meta.get("dev_protocol", "legacy"),
        "dev_val_steps": meta.get("dev_val_steps"),
        "iter": int(meta.get("iter", 0)),
        "migrated_at_iter": int(migrated_at_iter),
    }
    key = (entry["best_dev_id"], entry["best_dev"], entry["iter"])
    seen = {(h.get("best_dev_id"), h.get("best_dev"), h.get("iter")) for h in history}
    if key not in seen:
        history.append(entry)
    return history, True


def _read_last_metrics_phase(out_dir: Path, *, expected_iter: int) -> Optional[str]:
    """Fallback for pre-versioning checkpoints lacking `meta['in_phase2']`: inspect tail of `metrics.jsonl`."""
    mpath = out_dir / "metrics.jsonl"
    if expected_iter <= 0 or not mpath.exists():
        return None
    try:
        with mpath.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().decode("utf-8", errors="ignore").splitlines()
        for raw in reversed(lines):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if isinstance(row, dict) and int(row.get("iter", -1)) == int(expected_iter):
                phase = row.get("phase")
                return str(phase).upper() if phase is not None else None
    except (OSError, ValueError, TypeError):
        return None
    return None


def _resolve_initial_phase2(
    *,
    start_iter: int,
    reset_iter: bool,
    meta: dict[str, Any],
    best_anchor: float,
    phase2_min_iter: int,
    phase2_max_iter: int,
    tree_start_iter: int,
    phase2_score_thresh: float,
    metrics_last_phase: Optional[str] = None,
) -> tuple[bool, Optional[float]]:
    """Determine startup/resume Phase-2 state without letting a dev-scoring migration demote Phase 2."""
    if reset_iter:
        prev_p2 = False
        saved_ema = None
    else:
        prev_p2 = (
            bool(meta.get("in_phase2", False))
            or (str(meta.get("phase", "")).upper() == "P2")
            or (str(metrics_last_phase or "").upper() == "P2")
        )
        raw_ema = meta.get("pol_score_ema")
        saved_ema = float(raw_ema) if isinstance(raw_ema, (int, float)) and math.isfinite(raw_ema) else None

    in_p2 = bool(
        prev_p2
        or (int(start_iter) >= max(int(phase2_max_iter), int(tree_start_iter)))
        or (float(best_anchor) >= float(phase2_score_thresh) and int(start_iter) >= int(phase2_min_iter))
    )
    if saved_ema is not None:
        pol_ema: Optional[float] = saved_ema
    elif float(best_anchor) > -1e8:
        pol_ema = float(best_anchor)
    else:
        pol_ema = None
    return in_p2, pol_ema


def _resume_dev_selection_state(
    meta: dict[str, Any],
    *,
    best_dev_id: str,
    reset_best: bool,
    start_iter: int,
    out_dir: Path,
    select_by: str,
    dev_val_every: int,
    dev_val_steps: int,
    policy_template: nn.Module,
    device: torch.device,
    amp: bool,
    eval_ema: bool,
    sim_device: str,
    dev_val_cache: DevValCache,
    run_name: str,
    rescore_legacy_candidates: bool = True,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    unit_scale: float = 1.0,
    allow_cross_config: bool = True,
    verbose: bool = True,
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Restore a same-version `best_dev` threshold or cleanly migrate across scoring versions.

    Cross-version scores are archived in `legacy_best_dev_history` and NEVER reused as selection
    thresholds. When legacy candidate checkpoints exist in `out_dir` and `rescore_legacy_candidates`
    is enabled, each unique `(arch, policy_cfg, weights)` candidate is constructed strictly from its
    own checkpoint `policy_cfg` (never copied from `policy_template`, which could silently alter
    non-persistent buffers like `lags`), re-scored on the new protocol, and disk-reload-verified
    from a temporary file before replacing `best_dev.pt` / `best.pt`.
    """
    legacy_history, had_legacy_mismatch = _archive_legacy_best_dev(
        meta,
        current_best_dev_id=best_dev_id,
        migrated_at_iter=start_iter,
    )
    if reset_best:
        return -1e9, legacy_history, []

    best_dev = resume_best(meta, "best_dev", best_dev_id)
    if best_dev > DEV_VAL_SCORE_MAX + 1e-6:
        print(
            f"[{run_name}] Ignoring out-of-range best_dev={best_dev:+.2f} (> {DEV_VAL_SCORE_MAX:.1f}) -> -1e9",
            flush=True,
        )
        best_dev = -1e9

    eligibility_rules = dev_selection_eligibility_spec()
    missing_elig_telemetry = False
    if best_dev > -1e8:
        prior_elig = evaluate_dev_candidate_eligibility(
            meta.get("dev_audit"),
            dev_main=best_dev,
            rules=eligibility_rules,
        )
        if prior_elig["status"] == "ineligible":
            print(
                f"[{run_name}] Incumbent best_dev={best_dev:+.2f} is ineligible ({prior_elig['reasons']}); "
                "clearing incumbent best_dev -> -1e9.",
                flush=True,
            )
            best_dev = -1e9
        elif prior_elig["status"] == "unknown":
            missing_elig_telemetry = True

    rescore_rows: list[dict[str, Any]] = []
    need_rescore = (best_dev <= -1e8 and had_legacy_mismatch) or (
        missing_elig_telemetry and rescore_legacy_candidates
    )
    if not need_rescore or not rescore_legacy_candidates or dev_val_every <= 0:
        return best_dev, legacy_history, rescore_rows

    tmpl_arch_family, tmpl_arch, _, tmpl_cfg_sha = policy_identity_from_module(policy_template)

    cand_paths: list[Path] = [out_dir / "best_dev.pt"]
    if select_by == "dev":
        cand_paths.append(out_dir / "best.pt")
    loaded_cands: list[tuple[Path, dict[str, Any], dict[str, Any], Any, dict[str, Any]]] = []
    seen_candidate_keys: set[str] = set()
    for p in cand_paths:
        if not p.exists():
            continue
        try:
            cand_ck = torch.load(str(p), map_location="cpu", weights_only=False)
            cand_meta = dict(cand_ck.get("meta") or {})
            cand_factory, _, cand_receipt = build_ckpt_controller_factory(
                cand_ck,
                device=device,
                amp=amp,
                use_ema=bool(eval_ema),
                strict_ema=False,
                eval_source_hint=cand_meta.get("eval_source"),
                ckpt_label=str(p),
            )
        except Exception as exc:
            print(f"[{run_name}] Skipping legacy candidate {p.name} during dev rescore ({exc})", flush=True)
            continue

        if (not allow_cross_config) and (
            cand_receipt["arch_family"] != tmpl_arch_family
            or cand_receipt["policy_cfg_sha256"] != tmpl_cfg_sha
        ):
            print(
                f"[{run_name}] Rejecting incompatible legacy candidate {p.name} during dev rescore "
                f"(candidate={cand_receipt['arch_family']}:{cand_receipt['policy_cfg_sha256'][:12]} != "
                f"template={tmpl_arch_family}:{tmpl_cfg_sha[:12]}); preserving original file.",
                flush=True,
            )
            rescore_rows.append(
                {
                    "kind": "dev_val_rescore_rejected",
                    "reason": "incompatible_policy_cfg",
                    "model": run_name,
                    "source_ckpt": p.name,
                    "source_iter": int(cand_meta.get("iter", 0)),
                    "iter": int(start_iter),
                    "candidate_arch": cand_receipt["arch"],
                    "candidate_arch_family": cand_receipt["arch_family"],
                    "candidate_policy_cfg_sha256": cand_receipt["policy_cfg_sha256"],
                    "candidate_weight_source": cand_receipt["weight_source"],
                    "candidate_weight_sha256": cand_receipt["weight_sha256"],
                    "template_arch": tmpl_arch,
                    "template_arch_family": tmpl_arch_family,
                    "template_policy_cfg_sha256": tmpl_cfg_sha,
                }
            )
            del cand_factory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        cand_key = str(cand_receipt["candidate_key"])
        if cand_key in seen_candidate_keys:
            del cand_factory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        seen_candidate_keys.add(cand_key)
        loaded_cands.append((p, cand_ck, cand_meta, cand_factory, cand_receipt))
    if not loaded_cands:
        return (best_dev if missing_elig_telemetry else -1e9), legacy_history, rescore_rows
    if missing_elig_telemetry:
        # Force fresh eligibility verification from actual candidate checkpoints before trusting legacy best_dev.
        best_dev = -1e9

    print(
        f"[{run_name}] Dev scoring protocol changed ({DEV_VAL_PROTOCOL}); re-scoring "
        f"{len(loaded_cands)} unique legacy candidate(s) on the new scale to reconstruct best_dev.",
        flush=True,
    )
    best_cand_ck: Optional[dict[str, Any]] = None
    best_cand_row: Optional[dict[str, Any]] = None
    best_cand_receipt: Optional[dict[str, Any]] = None
    for p, cand_ck, cand_meta, cand_factory, cand_receipt in loaded_cands:
        t0 = time.time()
        dv_res, dev_main = evaluate_dev_validation(
            cand_factory,
            device,
            steps=int(dev_val_steps),
            cache=dev_val_cache,
            specs=specs,
            unit_scale=unit_scale,
            sim_device=sim_device,
            amp=bool(amp),
            verbose=verbose,
        )
        del cand_factory
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cand_hist, _ = _archive_legacy_best_dev(
            cand_meta,
            current_best_dev_id=best_dev_id,
            migrated_at_iter=start_iter,
        )
        merged_hist = list(legacy_history)
        seen_hist = {(h.get("best_dev_id"), h.get("best_dev"), h.get("iter")) for h in merged_hist}
        for h in cand_hist:
            hk = (h.get("best_dev_id"), h.get("best_dev"), h.get("iter"))
            if hk not in seen_hist:
                seen_hist.add(hk)
                merged_hist.append(h)
        legacy_history = merged_hist

        audit_copy = copy.deepcopy(dev_val_cache.last_audit)
        cand_elig = evaluate_dev_candidate_eligibility(audit_copy, dev_main=dev_main, rules=eligibility_rules)
        promotes = should_promote_dev_candidate(dev_main, best_dev, cand_elig)
        next_best_dev = dev_main if promotes else best_dev
        row = {
            "kind": "dev_val_rescore",
            "model": run_name,
            "source_ckpt": p.name,
            "source_iter": int(cand_meta.get("iter", 0)),
            "iter": int(start_iter),
            "dev_main": round(dev_main, 2),
            "best_dev": round(next_best_dev, 2) if next_best_dev > -1e8 else -1e9,
            "best_dev_id": best_dev_id,
            "dev_protocol": DEV_VAL_PROTOCOL,
            "dev_scoring": dev_val_scoring_spec(steps=int(dev_val_steps), specs=specs, unit_scale=unit_scale),
            "dev_selection_eligibility": eligibility_rules,
            "dev_eligibility": cand_elig,
            "eligible": bool(cand_elig["eligible"]),
            "dev_val_steps": int(dev_val_steps),
            "arch": cand_receipt["arch"],
            "arch_family": cand_receipt["arch_family"],
            "policy_cfg_sha256": cand_receipt["policy_cfg_sha256"],
            "eval_source": cand_receipt["weight_source"],
            "weight_source": cand_receipt["weight_source"],
            "weight_sha256": cand_receipt["weight_sha256"],
            "fallback_from_missing_ema": cand_receipt["fallback_from_missing_ema"],
            "suites": dv_res,
            "dev_audit": audit_copy,
            "legacy_best_dev_history": legacy_history,
        }
        rescore_rows.append(row)
        elig_tag = "ELIGIBLE" if cand_elig["eligible"] else f"INELIGIBLE({','.join(cand_elig['reasons'])})"
        print(
            f"*** [DEV-RESCORE {run_name} {p.name} (iter={row['source_iter']}) | {time.time()-t0:.1f}s] "
            f"dev_main={dev_main:+.2f} [{elig_tag}] (legacy={cand_meta.get('best_dev')}, "
            f"src={cand_receipt['weight_source']}, cfg={cand_receipt['policy_cfg_sha256'][:10]})",
            flush=True,
        )
        if promotes:
            best_dev = dev_main
            best_cand_ck = cand_ck
            best_cand_row = row
            best_cand_receipt = cand_receipt

    if best_cand_ck is not None and best_cand_row is not None and best_cand_receipt is not None:
        updated_meta = dict(best_cand_ck.get("meta") or {})
        updated_meta.update(
            {
                "dev_main": best_cand_row["dev_main"],
                "best_dev": round(best_dev, 2),
                "best_dev_id": best_dev_id,
                "dev_protocol": DEV_VAL_PROTOCOL,
                "dev_scoring": best_cand_row["dev_scoring"],
                "dev_selection_eligibility": eligibility_rules,
                "dev_eligibility": best_cand_row["dev_eligibility"],
                "eligible": True,
                "dev_val_steps": int(dev_val_steps),
                "arch": best_cand_receipt["arch"],
                "arch_family": best_cand_receipt["arch_family"],
                "policy_cfg_sha256": best_cand_receipt["policy_cfg_sha256"],
                "eval_source": best_cand_receipt["weight_source"],
                "weight_source": best_cand_receipt["weight_source"],
                "weight_sha256": best_cand_receipt["weight_sha256"],
                "suites": best_cand_row["suites"],
                "dev_audit": best_cand_row["dev_audit"],
                "legacy_best_dev_history": legacy_history,
            }
        )
        best_cand_ck["meta"] = updated_meta
        targets = [out_dir / "best_dev.pt"] + ([out_dir / "best.pt"] if select_by == "dev" else [])

        # Write to a temporary path and verify by reloading through the public file rescore path
        # BEFORE replacing the live checkpoint file(s), guaranteeing persisted config + weights + per-unit losses match.
        verify_tmp = targets[0].with_suffix(".pt.rescore.tmp")
        torch.save(best_cand_ck, str(verify_tmp))
        try:
            verify_use_ema = best_cand_receipt["weight_source"] == "policy_ema"
            verify_rep = rescore_checkpoint_paths(
                [verify_tmp],
                device,
                steps=int(dev_val_steps),
                cache=dev_val_cache,
                specs=specs,
                unit_scale=unit_scale,
                sim_device=sim_device,
                amp=amp,
                use_ema=verify_use_ema,
                strict_ema=verify_use_ema,
                verbose=False,
            )
            vc = verify_rep["candidates"][0]
            if not bool(vc.get("eligible", False)) or verify_rep.get("best_label") is None:
                raise RuntimeError(f"Reload verification failed eligibility gate: {vc.get('eligibility')}")
            if (
                vc.get("arch_family") != best_cand_receipt["arch_family"]
                or vc.get("policy_cfg_sha256") != best_cand_receipt["policy_cfg_sha256"]
                or vc.get("weight_source") != best_cand_receipt["weight_source"]
                or vc.get("weight_sha256") != best_cand_receipt["weight_sha256"]
            ):
                raise RuntimeError(
                    "Reload verification receipt mismatch on migrated checkpoint: "
                    f"got {(vc.get('arch_family'), vc.get('policy_cfg_sha256'), vc.get('weight_source'), vc.get('weight_sha256'))} "
                    f"!= expected {(best_cand_receipt['arch_family'], best_cand_receipt['policy_cfg_sha256'], best_cand_receipt['weight_source'], best_cand_receipt['weight_sha256'])}"
                )
            exp_tracks = best_cand_row["dev_audit"]["tracks"]
            got_tracks = vc["audit"]["tracks"]
            for tr_name, tr_exp in exp_tracks.items():
                tr_got = got_tracks[tr_name]
                if tr_got["batch_sha256"] != tr_exp["batch_sha256"]:
                    raise RuntimeError(f"Reload verification batch_sha256 mismatch on track {tr_name}")
                got_losses = tr_got["candidate_losses"]
                exp_losses = tr_exp["candidate_losses"]
                if len(got_losses) != len(exp_losses) or not all(
                    math.isclose(float(g), float(e), rel_tol=1e-5, abs_tol=1e-5)
                    for g, e in zip(got_losses, exp_losses)
                ):
                    raise RuntimeError(
                        f"Reload verification per-unit loss mismatch on track {tr_name}: "
                        f"reloaded={got_losses} vs scored={exp_losses}"
                    )
        except Exception:
            verify_tmp.unlink(missing_ok=True)
            raise

        verify_tmp.replace(targets[0])
        for dst in targets[1:]:
            tmp = dst.with_suffix(".pt.rescore.tmp")
            torch.save(best_cand_ck, str(tmp))
            tmp.replace(dst)
    return best_dev, legacy_history, rescore_rows


# ==============================================================================
# 4. Main Training Loop (`AIO M.2`)
# ==============================================================================
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AIO M.2 OmniPlan Universal APC Trainer")
    ap.add_argument("--name", type=str, default="AIO M.2.36M.OmniPlan")
    ap.add_argument("--arch", type=str, default="m2", choices=["m2", "m3"])
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--refs-dir", type=str, default="/mnt/d/aiogym2-runs/h5_bench_v2/refs")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-pair", type=int, default=48)
    ap.add_argument("--plan-iters", type=int, default=3)
    ap.add_argument(
        "--use-belief",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable #277 clearable fast/slow OnlineBeliefModuleM3 between encoder & planner on fresh M.3 runs.",
    )
    ap.add_argument("--sizes", type=str, default="4x2:0.08,8x4:0.10,12x5:0.24,16x7:0.12,24x10:0.22,48x20:0.24")
    ap.add_argument("--batch-4", type=int, default=48)
    ap.add_argument("--batch-12", type=int, default=48)
    ap.add_argument("--batch-24", type=int, default=24)
    ap.add_argument("--batch-48", type=int, default=12)
    ap.add_argument("--mb-4", type=int, default=16)
    ap.add_argument("--mb-12", type=int, default=12)
    ap.add_argument("--mb-24", type=int, default=4)
    ap.add_argument("--mb-48", type=int, default=2)
    ap.add_argument("--tb-4", type=int, default=16)
    ap.add_argument("--tb-12", type=int, default=16)
    ap.add_argument("--tb-24", type=int, default=8)
    ap.add_argument("--tb-48", type=int, default=4)
    ap.add_argument("--mech-prob", type=float, default=0.24)
    ap.add_argument("--mech-batch", type=int, default=12)
    ap.add_argument("--mech-batch-12", type=int, default=0, help="Optional per-size mechanistic batch override for 12x5 (#279).")
    ap.add_argument("--mech-batch-24", type=int, default=0, help="Optional per-size mechanistic batch override for 24x10 (#279).")
    ap.add_argument("--mech-batch-48", type=int, default=0, help="Optional per-size mechanistic batch override for 48x20 (#279).")
    ap.add_argument(
        "--target-mech-share",
        type=float,
        default=0.0,
        help="Optional target mechanistic *instance* exposure share in (0, 1); decouples logical exposure from hardware batch sizes (#279).",
    )
    ap.add_argument("--mech-sizes", type=str, default="12x5:0.65,24x10:0.20,48x20:0.15")
    ap.add_argument("--mech-drift-prob", type=float, default=0.55)
    ap.add_argument("--unpaired", type=float, default=0.22)
    ap.add_argument("--pair-drop-prob", type=float, default=0.25)
    ap.add_argument("--pair-sign-prob", type=float, default=0.35)
    ap.add_argument("--faults", type=float, default=0.30)
    ap.add_argument("--stock-p", type=float, default=0.35)
    ap.add_argument("--iz-p", type=float, default=0.45)
    ap.add_argument("--carry-prob", type=float, default=0.20)
    ap.add_argument("--carry-steps", type=int, default=48)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--long-steps", type=int, default=720)
    ap.add_argument("--long-rollout-prob", type=float, default=0.65)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--relinearize-every", type=int, default=48)
    ap.add_argument("--calm-sync-every", type=int, default=32)
    ap.add_argument("--move-suppression", type=float, default=0.90)
    ap.add_argument("--damped-move-suppression", type=float, default=2.80)
    ap.add_argument("--n-forks", type=int, default=3)
    ap.add_argument("--fork-batch-4", type=int, default=10)
    ap.add_argument("--fork-batch-12", type=int, default=8)
    ap.add_argument("--fork-batch-24", type=int, default=4)
    ap.add_argument("--fork-batch-48", type=int, default=2)
    ap.add_argument("--fork-k", type=int, default=8)
    ap.add_argument("--fork-horizon", type=int, default=224)
    ap.add_argument("--fork-horizon-48", type=int, default=192)
    ap.add_argument("--tail-mask-steps", type=int, default=64)
    ap.add_argument("--tree-start-iter", type=int, default=25)
    ap.add_argument("--tree-every", type=int, default=1)
    ap.add_argument("--cuda-sync-every", type=int, default=8)
    ap.add_argument("--max-branch-chunk", type=int, default=0)
    ap.add_argument("--wddm-yield-ms", type=float, default=0.0)
    ap.add_argument("--sim-device", type=str, default="auto", choices=["auto", "cpu", "cuda", "hybrid", "smart"])
    ap.add_argument("--sync-layers", action="store_true", default=False)
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--oracle-coef", type=float, default=1.0)
    ap.add_argument("--oracle-floor", type=float, default=0.22)
    ap.add_argument("--oracle-decay-iters", type=int, default=500)
    ap.add_argument("--world-coef", type=float, default=0.50)
    ap.add_argument("--plan-coef", type=float, default=0.80)
    ap.add_argument("--tr-coef", type=float, default=0.16)
    ap.add_argument("--ppo-coef", type=float, default=0.45)
    ap.add_argument("--awr-coef", type=float, default=0.65)
    ap.add_argument("--kl-coef", type=float, default=0.22)
    ap.add_argument("--target-std", type=float, default=0.15)
    ap.add_argument("--std-anchor-coef", type=float, default=0.06)
    ap.add_argument("--base-noise-scale", type=float, default=0.25)
    ap.add_argument("--rl-lr-mult", type=float, default=0.45)
    ap.add_argument("--kl-stop", type=float, default=0.05)
    ap.add_argument("--blind-dag-start", type=int, default=40)
    ap.add_argument("--blind-dag-mult", type=float, default=0.50)
    ap.add_argument("--blind-probe-std", type=float, default=0.22)
    ap.add_argument("--tail-weight-max", type=float, default=4.0)
    ap.add_argument("--replay-priority", type=float, default=1.5)
    ap.add_argument("--base-steps", type=int, default=6)
    ap.add_argument("--rl-epochs", type=int, default=2)
    ap.add_argument("--replay-cap", type=int, default=14)
    ap.add_argument("--tau-ema", type=float, default=0.025)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--opt", type=str, default="muon", choices=["muon", "adamw"])
    ap.add_argument("--muon-lr-mult", type=float, default=3.5)
    ap.add_argument("--routing-lr-mult", type=float, default=6.0)
    ap.add_argument("--lr-min-frac", type=float, default=0.10)
    ap.add_argument("--lr-decay-iters", type=int, default=1600)
    ap.add_argument("--warmup-iters", type=int, default=20)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--max-iters", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--dev-val-every", type=int, default=0, help="Run zero-leakage dev-split validation every N iters (0 disables).")
    ap.add_argument("--dev-val-steps", type=int, default=360, help="Horizon steps per dev-val track.")
    ap.add_argument("--select-by", type=str, default="bench", choices=["bench", "dev"], help="Which split selects best.pt ('dev' prevents adaptive overfitting to frozen AIOGym Bench).")
    ap.add_argument("--eval-full", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-ema", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--quiet-hours", type=str, default="")
    ap.add_argument("--quiet-eval-margin-min", type=float, default=20.0)
    ap.add_argument(
        "--resume-mode",
        type=str,
        default="auto",
        choices=["auto", "exact", "fork"],
        help="Resume contract (#280, #297): 'exact' requires intact resume_state + verified replay + matching factory AND versioned training recipe (refuses silent fork before touching logs/queues); 'fork' starts a new lineage branch; 'auto' picks exact if compatible else forks with field diffs.",
    )
    ap.add_argument(
        "--fork-reset-opt",
        action="store_true",
        default=False,
        help="Reset optimizer moment state when forking (always forced true when --resume-from-ema is set).",
    )
    ap.add_argument(
        "--save-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist atomic replay_state.pt sidecar alongside last.pt for bit-exact resume (#280).",
    )
    ap.add_argument("--resume-from-ema", action="store_true", default=False)
    ap.add_argument(
        "--migrate-world-pred-to-band",
        action="store_true",
        default=False,
        help="Explicitly migrate a resumed legacy M.3 'tol' world_pred head to 'band' by resetting world_pred on policy & EMA and clearing its optimizer state.",
    )
    ap.add_argument(
        "--migrate-surprise-norm",
        action="store_true",
        default=False,
        help="Explicitly migrate a resumed legacy M.3 CausalSurpriseModuleM3 ('legacy_v1') to size-invariant 'norm_v2' (symlog + 1/sqrt(n_mv*d_pipe)) on policy & EMA, resetting only surprise_mod/pipe_mem.mv_proj optimizer moments.",
    )
    ap.add_argument("--grad-clip", type=float, default=1.5, help="Global grad-norm clip for base update steps (default 1.5).")
    ap.add_argument("--rl-grad-clip", type=float, default=1.0, help="Global grad-norm clip for Tree-RL update steps (default 1.0).")
    ap.add_argument("--reset-iter", action="store_true", default=False)
    ap.add_argument("--reset-best", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20261301)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing during base/tree updates (disable with --no-grad-ckpt on >=48 GB GPUs to avoid double-forward recomputation).",
    )
    ap.add_argument("--grad-ckpt-4", type=str, default="", help="Per-size grad_ckpt override for ncv<=4: ''(inherit)|auto|off|light|half|full.")
    ap.add_argument("--grad-ckpt-12", type=str, default="", help="Per-size grad_ckpt override for ncv<=12: ''(inherit)|auto|off|light|half|full.")
    ap.add_argument("--grad-ckpt-24", type=str, default="", help="Per-size grad_ckpt override for ncv<=24: ''(inherit)|auto|off|light|half|full.")
    ap.add_argument("--grad-ckpt-48", type=str, default="", help="Per-size grad_ckpt override for ncv>24: ''(inherit)|auto|off|light|half|full.")
    ap.add_argument("--grad-ckpt-tree", type=str, default="", help="Optional grad_ckpt override for Tree-RL updates: ''(per-size)|auto|off|light|half|full.")
    ap.add_argument("--compile-seq", action=argparse.BooleanOptionalAction, default=False, help="Compile forward_seq blocks & planner with torch.compile.")
    ap.add_argument("--compile-seq-mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--compile-step", action=argparse.BooleanOptionalAction, default=False, help="Compile static-shape forward_step blocks & planner with torch.compile.")
    ap.add_argument("--compile-step-mode", type=str, default="reduce-overhead", choices=["default", "reduce-overhead", "max-autotune"])
    ap.add_argument(
        "--async-rollout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Double-buffered async rollout worker overlapping next rollout with GPU dt_upd (1-iter bounded off-policy actor with exact behavior PPO old_lp).",
    )
    ap.add_argument(
        "--tree-micro-units",
        type=int,
        default=1,
        help="Micro-unit batch size for Tree-RL updates (raise on high-VRAM GPUs to batch tree units in parallel).",
    )
    ap.add_argument("--prefetch-workers", type=int, default=3)
    # Two-Phase Turbo Engine (100x effective efficiency: fast high-UTD P1 foundation -> surgical P2 Tree-RL!)
    ap.add_argument("--phase1-base-steps", type=int, default=14)
    ap.add_argument("--phase1-oracle-prob", type=float, default=0.45)
    ap.add_argument("--phase1-prbs-prob", type=float, default=0.15)
    ap.add_argument("--phase2-min-iter", type=int, default=40)
    ap.add_argument("--phase2-max-iter", type=int, default=160)
    ap.add_argument("--phase2-score-thresh", type=float, default=35.0)
    ap.add_argument("--skip-easy-tree-thresh", type=float, default=88.0)
    ap.add_argument("--no-turbo-oracle-skip-pol", dest="turbo_oracle_skip_pol", action="store_false", default=True)
    ap.add_argument("--no-active-branches-only", dest="active_branches_only", action="store_false", default=True)
    ap.add_argument(
        "--no-rescore-legacy-dev",
        dest="rescore_legacy_dev",
        action="store_false",
        default=True,
        help="Disable automatic re-scoring of local best_dev.pt/best.pt when migrating across dev-val scoring versions.",
    )
    ap.add_argument(
        "--allow-unselectable-bench",
        action="store_true",
        default=False,
        help="Continue training for monitoring even if frozen bench inputs cannot produce a complete selectable best.pt.",
    )
    args = ap.parse_args(argv)
    if args.eval_every < 0:
        ap.error("--eval-every must be non-negative")
    if args.select_by == "dev" and (args.dev_val_every <= 0 or args.dev_val_steps <= 0):
        ap.error("--select-by dev requires positive --dev-val-every and --dev-val-steps")
    if args.resume_mode == "exact" and not args.resume:
        ap.error("--resume-mode exact requires --resume <checkpoint_path>")
    out_dir = Path(args.out)
    torch.set_num_threads(max(1, int(args.cpu_threads)))
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    _default_gc_mode = "full" if bool(args.grad_ckpt) else "off"
    gc_by_ncv = _resolve_grad_ckpt_by_ncv(
        {
            4: str(args.grad_ckpt_4),
            12: str(args.grad_ckpt_12),
            24: str(args.grad_ckpt_24),
            48: str(args.grad_ckpt_48),
        },
        default_mode=_default_gc_mode,
        vram_gib=vram_gib,
    )
    gc_tree_override = str(args.grad_ckpt_tree).strip()
    if gc_tree_override.lower() == "auto":
        gc_tree_override = ""
    if gc_tree_override:
        parse_grad_ckpt_mode(gc_tree_override)

    def _grad_ckpt_for_ncv(ncv_val: int) -> str:
        for tier in (4, 12, 24, 48):
            if int(ncv_val) <= tier:
                return gc_by_ncv[tier]
        return gc_by_ncv[48]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 19)
    assert_zero_leakage(seed=None)

    size_weights = parse_size_weights_m2(args.sizes)
    mech_size_weights = parse_size_weights_m2(args.mech_sizes)
    batch_by_size = {(4, 2): args.batch_4, (12, 5): args.batch_12, (24, 10): args.batch_24, (48, 20): args.batch_48}
    mech_batch_by_size: Optional[dict[tuple[int, int], int]] = {}
    if int(args.mech_batch_12) > 0:
        mech_batch_by_size[(12, 5)] = int(args.mech_batch_12)
    if int(args.mech_batch_24) > 0:
        mech_batch_by_size[(24, 10)] = int(args.mech_batch_24)
    if int(args.mech_batch_48) > 0:
        mech_batch_by_size[(48, 20)] = int(args.mech_batch_48)
    if not mech_batch_by_size:
        mech_batch_by_size = None
    eff_mech_prob = float(args.mech_prob)
    eff_mech_size_weights = mech_size_weights
    if float(args.target_mech_share) > 0.0:
        eff_mech_prob, eff_mech_size_weights, _exp_tbl = exposure_matched_sampling_plan(
            target_mech_share=float(args.target_mech_share),
            size_weights=size_weights,
            batch_by_size=batch_by_size,
            mech_size_shares=mech_size_weights,
            mech_batch=args.mech_batch,
            mech_batch_by_size=mech_batch_by_size,
        )
    mb_by_ncv = {4: args.mb_4, 12: args.mb_12, 24: args.mb_24, 48: args.mb_48}
    tb_by_ncv = {4: args.tb_4, 12: args.tb_12, 24: args.tb_24, 48: args.tb_48}
    fb_by_ncv = {4: args.fork_batch_4, 12: args.fork_batch_12, 24: args.fork_batch_24, 48: args.fork_batch_48}
    _probe_factory = OmniPathologyEnvFactory(
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mech_prob=eff_mech_prob,
        mech_batch=args.mech_batch,
        mech_batch_by_size=mech_batch_by_size,
        mech_size_weights=eff_mech_size_weights,
        mech_fams_per_batch=3,
        mech_drift_prob=args.mech_drift_prob,
        unpaired_prob=args.unpaired,
        faults_prob=args.faults,
        stock_p=args.stock_p,
        iz_p=args.iz_p,
        base_seed=args.seed,
    )
    expected_factory_sha = _probe_factory.cfg_sha256()

    is_m3_cli = str(args.arch).lower() == "m3"
    net_cls = AIOM3Net if is_m3_cli else AIOM2Net
    save_fn = save_aio_m3_ckpt if is_m3_cli else save_aio_m2_ckpt
    resumed_ck: Optional[dict[str, Any]] = None
    resumed_loaded_path: Optional[Path] = None
    resumed_used_prev = False
    if args.resume:
        resumed_ck, resumed_loaded_path, resumed_used_prev = _load_checkpoint_with_fallback(args.resume, device)
        ck_arch = str(resumed_ck.get("arch", "")).strip()
        if ck_arch and (("m3" in ck_arch.lower()) != is_m3_cli):
            raise ValueError(
                f"--resume checkpoint arch={ck_arch!r} does not match --arch={args.arch!r}"
            )
        if "policy_cfg" in resumed_ck and isinstance(resumed_ck["policy_cfg"], Mapping):
            pol_cfg = (
                resolve_aio_m3_policy_cfg(
                    resumed_ck["policy_cfg"],
                    from_checkpoint=True,
                    ckpt_arch=ck_arch or None,
                )
                if is_m3_cli
                else canonicalize_policy_cfg(resumed_ck["policy_cfg"], is_m3=False)
            )
        else:
            if args.resume_mode == "exact":
                raise ValueError("--resume-mode exact requires policy_cfg in checkpoint")
            pol_cfg = {
                "d": args.d,
                "n_layers": args.layers,
                "n_heads": args.heads,
                "d_pair": args.d_pair,
                "n_plan_iters": args.plan_iters,
            }
            if is_m3_cli:
                pol_cfg["world_pred_units"] = WORLD_PRED_UNITS_TOL
        policy = net_cls(**pol_cfg).to(device)
    else:
        fresh_kw: dict[str, Any] = {
            "d": args.d,
            "n_layers": args.layers,
            "n_heads": args.heads,
            "d_pair": args.d_pair,
            "n_plan_iters": args.plan_iters,
        }
        if is_m3_cli:
            fresh_kw["use_belief"] = bool(args.use_belief)
        policy = net_cls(**fresh_kw).to(device)

    expected_train_recipe = build_train_recipe(
        args,
        arch=str(args.arch).lower(),
        policy_cfg=policy.config(),
        factory_cfg_sha256=expected_factory_sha,
        device=device,
    )
    expected_train_recipe_sha = train_recipe_sha256(expected_train_recipe)

    # Pre-validate resume contract BEFORE any filesystem mutation, log trim, queue start, or eval preflight (#297)!
    pre_exact_blockers: list[str] = []
    pre_recipe_diffs: list[str] = []
    pre_compat_level = "fresh_recipe_v1"
    pre_cand_replay_eps: Optional[list[dict[str, Any]]] = None
    if resumed_ck is not None:
        assert resumed_loaded_path is not None
        rs_pre = resumed_ck.get("resume_state") if isinstance(resumed_ck.get("resume_state"), Mapping) else None
        if args.resume_from_ema:
            pre_exact_blockers.append("--resume-from-ema")
        if args.fork_reset_opt:
            pre_exact_blockers.append("--fork-reset-opt")
        if args.reset_iter:
            pre_exact_blockers.append("--reset-iter")
        if args.reset_best:
            pre_exact_blockers.append("--reset-best")
        if args.migrate_world_pred_to_band:
            pre_exact_blockers.append("--migrate-world-pred-to-band")
        if args.migrate_surprise_norm:
            pre_exact_blockers.append("--migrate-surprise-norm")
        if rs_pre is None or rs_pre.get("schema") != RESUME_STATE_SCHEMA:
            pre_exact_blockers.append("missing_or_legacy_resume_state")
            pre_compat_level = "legacy_no_resume_state"
        else:
            if rs_pre.get("consumed_ticket") is None:
                pre_exact_blockers.append("missing_consumed_ticket")
            if rs_pre.get("factory_cfg_sha256") != expected_factory_sha:
                pre_exact_blockers.append(
                    f"factory_cfg_sha256_mismatch({str(rs_pre.get('factory_cfg_sha256'))[:10]}!={expected_factory_sha[:10]})"
                )
            if "opt" not in resumed_ck:
                pre_exact_blockers.append("missing_optimizer_state")
            if "rng_states" not in rs_pre:
                pre_exact_blockers.append("missing_rng_states")
            saved_recipe = rs_pre.get("train_recipe")
            saved_recipe_sha = rs_pre.get("train_recipe_sha256")
            if not isinstance(saved_recipe, Mapping) or not saved_recipe_sha:
                pre_exact_blockers.append("missing_train_recipe_legacy_v1")
                pre_compat_level = "legacy_resume_v1_no_recipe"
            else:
                pre_recipe_diffs = diff_train_recipe(saved_recipe, expected_train_recipe)
                if pre_recipe_diffs or str(saved_recipe_sha) != expected_train_recipe_sha:
                    diff_summary = ", ".join(pre_recipe_diffs) if pre_recipe_diffs else (
                        f"sha256 {str(saved_recipe_sha)[:10]} != {expected_train_recipe_sha[:10]}"
                    )
                    pre_exact_blockers.append(f"train_recipe_mismatch({diff_summary})")
                    pre_compat_level = "recipe_mismatch_fork"
                else:
                    pre_compat_level = "exact_recipe_v1"

        if not pre_exact_blockers and rs_pre is not None:
            try:
                pre_cand_replay_eps = _load_verified_replay_sidecar(
                    resumed_loaded_path, rs_pre, used_prev_ckpt=resumed_used_prev
                )
            except Exception as exc:
                pre_exact_blockers.append(str(exc))
                pre_compat_level = "replay_mismatch_fork"

        if args.resume_mode == "exact" and pre_exact_blockers:
            raise ValueError(
                f"--resume-mode exact refused to silently fork from {resumed_loaded_path} "
                f"[compat={pre_compat_level}]: " + "; ".join(pre_exact_blockers)
            )
        if args.resume_mode == "fork" and not pre_exact_blockers:
            pre_compat_level = "explicit_fork"

    out_dir.mkdir(parents=True, exist_ok=True)
    policy_ema = copy.deepcopy(policy).to(device)
    for p in policy_ema.parameters():
        p.requires_grad_(False)
    aux = AuxWorldHeadsM2(d=policy.d, d_pair_in=policy.d_pair).to(device)
    opt = build_muon_adamw_m2(
        policy, aux, lr=args.lr, muon_lr_mult=args.muon_lr_mult, routing_lr_mult=args.routing_lr_mult, opt_kind=args.opt
    )

    eval_suites = FULL_8TRACK_SUITES_720 if args.eval_full else DEFAULT_CANARY_SUITES_720
    eval_cache: dict[str, Any] = {}
    bench_preflight: Optional[dict[str, Any]] = None
    if args.eval_every > 0:
        bench_preflight = preflight_bench_suites(
            Path(args.refs_dir),
            eval_suites,
            steps=720,
            cached_batches=eval_cache,
            verbose=True,
        )
        require_selectable_bench_preflight(
            bench_preflight,
            select_by=str(args.select_by),
            run_name=str(args.name),
            allow_unselectable=bool(args.allow_unselectable_bench),
        )
    best_main_id = None
    dev_device = resolve_sim_device_tag(str(args.sim_device), device)
    dev_scoring_cfg = dev_val_scoring_spec(steps=int(args.dev_val_steps), specs=DEV_VAL_SPECS)
    dev_val_cache = DevValCache(steps=int(args.dev_val_steps))
    if args.dev_val_every > 0:
        best_dev_id, _, _ = bind_dev_val_cache(
            dev_val_cache,
            device,
            steps=int(args.dev_val_steps),
            specs=DEV_VAL_SPECS,
            sim_device=args.sim_device,
            amp=bool(args.amp),
        )
    else:
        best_dev_id = dev_eval_id(
            steps=int(args.dev_val_steps),
            specs=DEV_VAL_SPECS,
            sim_device=dev_device,
            eval_device=device.type,
            amp=bool(args.amp),
        )
    start_iter = 0
    best_main = -1e9
    best_dev = -1e9
    total_env_steps = 0
    total_grad_steps = 0
    total_grad_attempts = 0
    total_grad_skipped_empty = 0
    total_grad_skipped_nonfinite = 0
    total_tree_attempts = 0
    total_tree_applied = 0
    total_tree_skipped_empty = 0
    total_tree_skipped_nonfinite = 0
    total_base_attempts = 0
    total_base_applied = 0
    total_base_skipped_empty = 0
    total_base_skipped_nonfinite = 0
    inherited_env_steps = 0
    inherited_grad_steps = 0
    inherited_grad_attempts = 0
    session_env_steps = 0
    session_grad_steps = 0
    session_grad_attempts = 0
    meta_r: dict[str, Any] = {}
    legacy_best_dev_history: list[dict[str, Any]] = []
    world_pred_migration: Optional[dict[str, Any]] = None
    surprise_norm_migration: Optional[dict[str, Any]] = None
    rescore_rows: list[dict[str, Any]] = []

    active_resume_mode = "fresh"
    branch_id = f"root-{args.seed}"
    lineage: dict[str, Any] = {
        "mode": "fresh",
        "branch_id": branch_id,
        "parent_ckpt_sha256": None,
        "resume_compat_level": "fresh_recipe_v1",
        "train_recipe_sha256": expected_train_recipe_sha,
    }
    factory_base_seed = int(args.seed)
    factory_start_ticket: Optional[int] = None
    consumed_ticket = int(args.seed)
    restored_replay_eps: Optional[list[dict[str, Any]]] = None
    restored_rng_states: Optional[dict[str, Any]] = None
    restored_bucket_ema: dict[str, float] = {}
    restored_prev_ncv: Optional[int] = None
    restored_phase2: Optional[bool] = None
    restored_pol_score_ema: Optional[float] = None
    phase2_enter_iter: Optional[int] = None

    if resumed_ck is not None:
        assert resumed_loaded_path is not None
        ck = resumed_ck
        meta_r = dict(ck.get("meta") or {})
        rs_raw = ck.get("resume_state") if isinstance(ck.get("resume_state"), Mapping) else None
        parent_sha = _file_sha256(resumed_loaded_path)

        exact_blockers = list(pre_exact_blockers)
        cand_replay_eps = pre_cand_replay_eps

        if args.resume_mode == "exact":
            active_resume_mode = "exact"
        elif args.resume_mode == "fork":
            active_resume_mode = "fork"
        else:
            active_resume_mode = "exact" if not exact_blockers else "fork"
            if exact_blockers:
                print(
                    f"[{args.name}] --resume-mode auto -> FORK [compat={pre_compat_level}] ({'; '.join(exact_blockers)})",
                    flush=True,
                )

        if active_resume_mode == "exact":
            assert rs_raw is not None and cand_replay_eps is not None
            policy.load_state_dict(_clean_state_dict_m2(ck["policy"]), strict=True)
            policy_ema.load_state_dict(_clean_state_dict_m2(ck.get("policy_ema", ck["policy"])), strict=True)
            if "aux" in ck:
                aux.load_state_dict(_clean_state_dict_m2(ck["aux"]))
            saved_mults = [pg.get("lr_mult", 1.0) for pg in opt.param_groups]
            opt.load_state_dict(ck["opt"])
            for pg, mult in zip(opt.param_groups, saved_mults):
                pg["lr_mult"] = mult
            start_iter = int(rs_raw["iter"])
            consumed_ticket = int(rs_raw["consumed_ticket"])
            factory_base_seed = int(rs_raw.get("factory_base_seed", args.seed))
            factory_start_ticket = consumed_ticket
            total_env_steps = int(rs_raw.get("total_env_steps", meta_r.get("env_steps", 0)))
            total_grad_steps = int(rs_raw.get("total_grad_steps", meta_r.get("grad_steps", 0)))
            total_grad_attempts = int(rs_raw.get("total_grad_attempts", meta_r.get("grad_attempts", total_grad_steps)))
            total_grad_skipped_empty = int(rs_raw.get("total_grad_skipped_empty", 0))
            total_grad_skipped_nonfinite = int(rs_raw.get("total_grad_skipped_nonfinite", 0))
            total_tree_attempts = int(rs_raw.get("total_tree_attempts", 0))
            total_tree_applied = int(rs_raw.get("total_tree_applied", 0))
            total_tree_skipped_empty = int(rs_raw.get("total_tree_skipped_empty", 0))
            total_tree_skipped_nonfinite = int(rs_raw.get("total_tree_skipped_nonfinite", 0))
            total_base_attempts = int(rs_raw.get("total_base_attempts", 0))
            total_base_applied = int(rs_raw.get("total_base_applied", 0))
            total_base_skipped_empty = int(rs_raw.get("total_base_skipped_empty", 0))
            total_base_skipped_nonfinite = int(rs_raw.get("total_base_skipped_nonfinite", 0))
            inherited_env_steps = int(rs_raw.get("inherited_env_steps", 0))
            inherited_grad_steps = int(rs_raw.get("inherited_grad_steps", 0))
            inherited_grad_attempts = int(rs_raw.get("inherited_grad_attempts", inherited_grad_steps))
            session_env_steps = total_env_steps - inherited_env_steps
            session_grad_steps = total_grad_steps - inherited_grad_steps
            session_grad_attempts = total_grad_attempts - inherited_grad_attempts
            restored_bucket_ema = {str(k): float(v) for k, v in (rs_raw.get("bucket_ema") or {}).items()}
            restored_prev_ncv = rs_raw.get("prev_ncv")
            restored_phase2 = bool(rs_raw.get("in_phase2", False))
            restored_pol_score_ema = (
                float(rs_raw["pol_score_ema"]) if rs_raw.get("pol_score_ema") is not None else None
            )
            phase2_enter_iter = (
                int(rs_raw["phase2_enter_iter"]) if rs_raw.get("phase2_enter_iter") is not None else None
            )
            restored_replay_eps = cand_replay_eps
            restored_rng_states = dict(rs_raw["rng_states"])
            branch_id = str(rs_raw.get("branch_id") or meta_r.get("branch_id") or f"root-{factory_base_seed}")
            lineage = dict(meta_r.get("lineage") or {"mode": "exact", "branch_id": branch_id})
            lineage["last_exact_resume_from"] = str(resumed_loaded_path)
            lineage["last_exact_resume_sha256"] = parent_sha
            lineage["used_prev_fallback"] = bool(resumed_used_prev)
            lineage["resume_compat_level"] = pre_compat_level
            lineage["train_recipe_sha256"] = expected_train_recipe_sha
        else:
            pol_src = _clean_state_dict_m2(ck.get("policy_ema", ck["policy"]) if args.resume_from_ema else ck["policy"])
            ema_src = _clean_state_dict_m2(ck.get("policy_ema", ck["policy"]))
            policy.load_state_dict(pol_src, strict=True)
            policy_ema.load_state_dict(ema_src, strict=True)
            if "aux" in ck:
                aux.load_state_dict(_clean_state_dict_m2(ck["aux"]))
            load_opt_on_fork = ("opt" in ck) and (not args.resume_from_ema) and (not args.fork_reset_opt)
            if load_opt_on_fork:
                saved_mults = [pg.get("lr_mult", 1.0) for pg in opt.param_groups]
                try:
                    opt.load_state_dict(ck["opt"])
                    for pg, mult in zip(opt.param_groups, saved_mults):
                        pg["lr_mult"] = mult
                except ValueError as exc:
                    print(f"[{args.name}] Fork optimizer group layout changed ({exc}); starting fresh opt state.", flush=True)
                    load_opt_on_fork = False
            start_iter = 0 if args.reset_iter else int(meta_r.get("iter", 0))
            inherited_env_steps = 0 if args.reset_iter else int(meta_r.get("env_steps", 0))
            inherited_grad_steps = 0 if args.reset_iter else int(meta_r.get("grad_steps", 0))
            inherited_grad_attempts = 0 if args.reset_iter else int(meta_r.get("grad_attempts", inherited_grad_steps))
            total_env_steps = inherited_env_steps
            total_grad_steps = inherited_grad_steps
            total_grad_attempts = inherited_grad_attempts
            session_env_steps = 0
            session_grad_steps = 0
            session_grad_attempts = 0
            parent_consumed = (
                int(rs_raw["consumed_ticket"])
                if (rs_raw is not None and rs_raw.get("consumed_ticket") is not None)
                else int(args.seed + start_iter * 23)
            )
            fork_salt = int(hashlib.sha256(f"{parent_sha}:{start_iter}:{args.seed}:{expected_train_recipe_sha}".encode()).hexdigest()[:6], 16)
            factory_base_seed = max(int(args.seed), parent_consumed) + 100_000 + (fork_salt % 900_000)
            consumed_ticket = factory_base_seed
            branch_id = f"fork-{parent_sha[:8]}-it{start_iter}-{fork_salt % 10000:04d}"
            lineage = {
                "mode": "fork",
                "branch_id": branch_id,
                "parent_ckpt_path": str(resumed_loaded_path),
                "parent_ckpt_sha256": parent_sha,
                "parent_branch_id": (
                    (rs_raw or {}).get("branch_id") or meta_r.get("branch_id") or "unknown"
                ),
                "parent_iter": int(meta_r.get("iter", 0)),
                "parent_weight_source": ("policy_ema" if args.resume_from_ema else "policy"),
                "opt_restored": bool(load_opt_on_fork),
                "inherited_env_steps": int(inherited_env_steps),
                "inherited_grad_steps": int(inherited_grad_steps),
                "fork_factory_base_seed": int(factory_base_seed),
                "resume_compat_level": pre_compat_level,
                "train_recipe_sha256": expected_train_recipe_sha,
                "parent_train_recipe_sha256": (rs_raw or {}).get("train_recipe_sha256"),
                "recipe_diffs": list(pre_recipe_diffs),
                "fork_reasons": exact_blockers if exact_blockers else ["explicit_fork"],
            }

        if isinstance(meta_r.get("world_pred_migration"), Mapping):
            world_pred_migration = dict(meta_r["world_pred_migration"])
        if isinstance(meta_r.get("surprise_norm_migration"), Mapping):
            surprise_norm_migration = dict(meta_r["surprise_norm_migration"])
        if is_m3_cli:
            validate_aio_m3_world_pred_units(policy, label="resumed policy")
            validate_aio_m3_world_pred_units(policy_ema, label="resumed policy_ema")
            validate_aio_m3_surprise_norm_version(policy, label="resumed policy")
            validate_aio_m3_surprise_norm_version(policy_ema, label="resumed policy_ema")
            migrated_cfg = False
            if args.migrate_world_pred_to_band:
                world_pred_migration = migrate_aio_m3_world_pred_to_band(
                    policy,
                    policy_ema=policy_ema,
                    opt=opt,
                    at_iter=start_iter,
                )
                migrated_cfg = migrated_cfg or bool(world_pred_migration.get("migrated", False))
                print(
                    f"[{args.name}] Explicit world_pred migration: {world_pred_migration}",
                    flush=True,
                )
            if args.migrate_surprise_norm:
                surprise_norm_migration = migrate_aio_m3_surprise_norm_to_v2(
                    policy,
                    policy_ema=policy_ema,
                    opt=opt,
                    at_iter=start_iter,
                )
                migrated_cfg = migrated_cfg or bool(surprise_norm_migration.get("migrated", False))
                print(
                    f"[{args.name}] Explicit surprise_norm migration: {surprise_norm_migration}",
                    flush=True,
                )
            if migrated_cfg:
                expected_train_recipe = build_train_recipe(
                    args,
                    arch=str(args.arch).lower(),
                    policy_cfg=policy.config(),
                    factory_cfg_sha256=expected_factory_sha,
                    device=device,
                )
                expected_train_recipe_sha = train_recipe_sha256(expected_train_recipe)
                lineage["train_recipe_sha256"] = expected_train_recipe_sha
        if not args.reset_best and args.eval_every > 0:
            best_main_id = bench_eval_id(Path(args.refs_dir), eval_suites)
            best_main = resume_best(meta_r, "best_main", best_main_id)
        best_dev, legacy_best_dev_history, rescore_rows = _resume_dev_selection_state(
            meta_r,
            best_dev_id=best_dev_id,
            reset_best=bool(args.reset_best),
            start_iter=start_iter,
            out_dir=out_dir,
            select_by=str(args.select_by),
            dev_val_every=int(args.dev_val_every),
            dev_val_steps=int(args.dev_val_steps),
            policy_template=policy,
            device=device,
            amp=bool(args.amp),
            eval_ema=bool(args.eval_ema),
            sim_device=str(args.sim_device),
            dev_val_cache=dev_val_cache,
            run_name=str(args.name),
            rescore_legacy_candidates=bool(args.rescore_legacy_dev),
            verbose=True,
        )
        wp_tag = f" world_pred_units={policy.world_pred_units}" if is_m3_cli else ""
        print(
            f"[{args.name}] Resumed ({active_resume_mode}, branch={branch_id}) {resumed_loaded_path} "
            f"iter={start_iter} ticket={consumed_ticket}{wp_tag} best_main={best_main:+.2f} "
            f"best_dev={best_dev:+.2f} ({DEV_VAL_PROTOCOL}) select_by={args.select_by}",
            flush=True,
        )

    n_pol = sum(p.numel() for p in policy.parameters())
    n_aux = sum(p.numel() for p in aux.parameters())
    sim_tag = resolve_sim_device_tag(str(args.sim_device), device).upper()
    use_async_rollout = bool(args.async_rollout) and (device.type == "cuda")
    policy_actor: Optional[nn.Module] = None
    rollout_stream: Optional[torch.cuda.Stream] = None
    rollout_pool: Optional[ThreadPoolExecutor] = None
    if use_async_rollout:
        policy_actor = copy.deepcopy(policy).to(device).eval()
        for p in policy_actor.parameters():
            p.requires_grad_(False)
        rollout_stream = torch.cuda.Stream(device=device)
        rollout_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aio_rollout")

    def _sync_actor_weights(dst: nn.Module, src: nn.Module) -> None:
        with torch.no_grad():
            for pa, pp in zip(dst.parameters(), src.parameters()):
                pa.data.copy_(pp.data)
            for ba, bp in zip(dst.buffers(), src.buffers()):
                ba.data.copy_(bp.data)

    if bool(args.compile_seq) or bool(args.compile_step):
        if use_async_rollout and policy_actor is not None:
            if bool(args.compile_seq) and hasattr(policy, "compile_modules"):
                policy.compile_modules(seq=True, step=False, seq_mode=str(args.compile_seq_mode))
            if bool(args.compile_step) and hasattr(policy_actor, "compile_modules"):
                policy_actor.compile_modules(seq=False, step=True, step_mode=str(args.compile_step_mode))
            # Synchronously pre-warm ALL compiled graphs on the main thread BEFORE rollout_pool ever
            # runs concurrently, preventing PyTorch Dynamo/Inductor multi-thread compile deadlocks.
            t_pw_s = 0.0
            t_pw_q = 0.0
            if bool(args.compile_step) and hasattr(policy_actor, "warmup_compiled_modules"):
                t_pw_s = float(policy_actor.warmup_compiled_modules(seq=False, step=True, device=device, amp=args.amp))
            if bool(args.compile_seq) and hasattr(policy, "warmup_compiled_modules"):
                t_pw_q = float(policy.warmup_compiled_modules(seq=True, step=False, device=device, amp=args.amp))
            print(
                f"[{args.name}] pre-warmed compiled graphs synchronously on main thread "
                f"(step={t_pw_s:.1f}s, seq={t_pw_q:.1f}s; zero async compile contention)",
                flush=True,
            )
        elif hasattr(policy, "compile_modules"):
            policy.compile_modules(
                seq=bool(args.compile_seq),
                step=bool(args.compile_step),
                seq_mode=str(args.compile_seq_mode),
                step_mode=str(args.compile_step_mode),
            )

    gc_tag = f"{gc_by_ncv[4]}/{gc_by_ncv[12]}/{gc_by_ncv[24]}/{gc_by_ncv[48]}"
    if gc_tree_override:
        gc_tag += f"(tree={gc_tree_override})"
    comp_tag = (
        f"seq={args.compile_seq_mode if args.compile_seq else 'off'},"
        f"step={args.compile_step_mode if args.compile_step else 'off'},"
        f"async={use_async_rollout}"
    )
    print(
        f"[{args.name}] device={device} | policy={n_pol/1e6:.2f}M (pure neural, 0 formulas, R={args.plan_iters}) | "
        f"aux={n_aux/1e6:.2f}M | B={args.batch_4}/{args.batch_12}/{args.batch_24}/{args.batch_48} "
        f"mech={args.mech_batch}({args.mech_batch_12}/{args.mech_batch_24}/{args.mech_batch_48},sim={sim_tag}) | "
        f"grad_ckpt={gc_tag} compile=({comp_tag}) tree_mu={max(1, int(args.tree_micro_units))} | "
        f"tree K={args.fork_k} H={args.fork_horizon}/{args.fork_horizon_48} tail_mask={args.tail_mask_steps} | "
        f"{args.opt} lr={args.lr} | mode={active_resume_mode} branch={branch_id} | quiet='{args.quiet_hours}' | out={out_dir}",
        flush=True,
    )

    pre_hold_steps = max(int(args.steps), int(args.long_steps)) if int(args.prefetch_workers) > 0 else 0
    factory = OmniPathologyEnvFactory(
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mech_prob=eff_mech_prob,
        mech_batch=args.mech_batch,
        mech_batch_by_size=mech_batch_by_size,
        mech_size_weights=eff_mech_size_weights,
        mech_fams_per_batch=3,
        mech_drift_prob=args.mech_drift_prob,
        unpaired_prob=args.unpaired,
        faults_prob=args.faults,
        stock_p=args.stock_p,
        iz_p=args.iz_p,
        base_seed=factory_base_seed,
        start_ticket=factory_start_ticket,
        precompute_hold_steps=pre_hold_steps,
    )
    prefetch = AsyncPathologyPrefetcher(factory, workers=max(1, args.prefetch_workers), maxsize=6)
    if args.prefetch_workers > 0:
        prefetch.start()

    replay: deque[dict[str, Any]] = deque(maxlen=args.replay_cap)
    if restored_replay_eps is not None:
        for ep_old in restored_replay_eps:
            if device.type == "cuda" and 0.0 < vram_gib < 48.0:
                _offload_episode_to_cpu(ep_old)
            _append_replay_dedup(replay, ep_old)

    if active_resume_mode == "exact":
        trimmed_m = _reconcile_jsonl_high_water(out_dir / "metrics.jsonl", max_iter=start_iter)
        trimmed_e = _reconcile_jsonl_high_water(out_dir / "eval_history.jsonl", max_iter=start_iter)
        if trimmed_m or trimmed_e:
            print(
                f"[{args.name}] Reconciled log high-water to iter={start_iter} "
                f"(trimmed metrics={trimmed_m}, eval={trimmed_e}).",
                flush=True,
            )

    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    eval_f = (out_dir / "eval_history.jsonl").open("a", encoding="utf-8")
    for rs_row in rescore_rows:
        eval_f.write(json.dumps(rs_row) + "\n")
    if rescore_rows:
        eval_f.flush()
    t_start = time.time()
    best_anchor = best_dev if args.select_by == "dev" else best_main
    if restored_phase2 is not None:
        in_phase2 = bool(restored_phase2)
        pol_score_ema = restored_pol_score_ema
    else:
        metrics_last_phase = None if args.reset_iter else _read_last_metrics_phase(out_dir, expected_iter=start_iter)
        in_phase2, pol_score_ema = _resolve_initial_phase2(
            start_iter=start_iter,
            reset_iter=bool(args.reset_iter),
            meta=meta_r,
            best_anchor=best_anchor,
            phase2_min_iter=int(args.phase2_min_iter),
            phase2_max_iter=int(args.phase2_max_iter),
            tree_start_iter=int(args.tree_start_iter),
            phase2_score_thresh=float(args.phase2_score_thresh),
            metrics_last_phase=metrics_last_phase,
        )
    bucket_ema: dict[str, float] = dict(restored_bucket_ema)
    prev_ncv: Optional[int] = restored_prev_ncv
    trim_frac = 0.58 if args.wddm_yield_ms > 0.0 else 0.75

    if restored_rng_states is not None:
        _restore_rng_states(restored_rng_states, rng, device)

    pending_rollout: Optional[dict[str, Any]] = None

    def _prepare_iter_plan(it_target: int, eff_p2_min_val: int, in_p2_val: bool) -> dict[str, Any]:
        rdy = prefetch.get()
        tkt = int(rdy.ticket)
        b_sha = compute_batch_sha256([rdy.batch])
        in_w = it_target <= args.warmup_iters
        u_v = float(torch.rand(1, generator=rng).item())
        if not in_p2_val:
            p_orc = float(args.phase1_oracle_prob)
            p_prbs = float(args.phase1_prbs_prob)
            md = "oracle_noisy" if u_v < p_orc else ("prbs" if u_v < (p_orc + p_prbs) else "policy")
            ow = float(args.oracle_coef)
        else:
            md = "oracle_noisy" if u_v < 0.10 else ("prbs" if u_v < 0.16 else "policy")
            prog = min(1.0, float(max(0, it_target - eff_p2_min_val)) / float(max(1, args.oracle_decay_iters)))
            ow = float(args.oracle_floor) + (float(args.oracle_coef) - float(args.oracle_floor)) * 0.5 * (
                1.0 + math.cos(math.pi * prog)
            )
        u_long = (
            in_p2_val
            and md == "policy"
            and args.long_rollout_prob > 0.0
            and args.long_steps > args.steps
            and float(torch.rand(1, generator=rng).item()) < args.long_rollout_prob
        )
        r_steps = int(args.long_steps) if u_long else int(args.steps)
        d_tree = in_p2_val and md == "policy" and (it_target % max(1, args.tree_every) == 0) and args.n_forks > 0
        fb = _tier_lookup(rdy.batch.ncv, fb_by_ncv, args.fork_batch_12)
        d_carry = (
            (not in_w)
            and (not d_tree)
            and (md in ("policy", "oracle_noisy"))
            and (float(args.carry_prob) > 0.0)
            and (int(args.carry_steps) > 0)
            and (float(torch.rand(1, generator=rng).item()) < float(args.carry_prob))
        )
        return {
            "it": int(it_target),
            "ready": rdy,
            "consumed_ticket": tkt,
            "batch_sha": b_sha,
            "mode": md,
            "orc_w": ow,
            "roll_steps": r_steps,
            "do_tree": d_tree,
            "f_batch": fb,
            "do_carry": d_carry,
        }

    def _run_collect(plan: dict[str, Any], actor_mod: nn.Module, roll_rng: torch.Generator) -> dict[str, Any]:
        return collect_base_and_tree_m2(
            plan["ready"],
            actor_mod,
            steps=plan["roll_steps"],
            device=device,
            amp=args.amp,
            mode=plan["mode"],
            blind_probe_steps=args.blind_dag_start,
            blind_probe_std=args.blind_probe_std,
            base_noise_scale=args.base_noise_scale,
            pair_drop_prob=args.pair_drop_prob,
            pair_sign_prob=args.pair_sign_prob,
            replan_every=args.replan_every,
            relinearize_every=args.relinearize_every,
            calm_sync_every=args.calm_sync_every,
            move_suppression=args.move_suppression,
            damped_move_suppression=args.damped_move_suppression,
            carry_switch_steps=(int(args.carry_steps) if plan["do_carry"] else 0),
            do_tree=plan["do_tree"],
            n_forks=args.n_forks,
            fork_batch=plan["f_batch"],
            fork_k=args.fork_k,
            fork_horizon=args.fork_horizon,
            fork_horizon_48=args.fork_horizon_48,
            tail_mask_steps=args.tail_mask_steps,
            gamma=args.gamma,
            cuda_sync_every=args.cuda_sync_every,
            wddm_yield_ms=args.wddm_yield_ms,
            sim_device=args.sim_device,
            turbo_oracle_skip_pol=args.turbo_oracle_skip_pol,
            skip_easy_tree_thresh=args.skip_easy_tree_thresh,
            rng=roll_rng,
        )

    try:
        for it in range(start_iter + 1, start_iter + args.max_iters + 1):
            t_iter0 = time.time()
            _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=120.0)
            if (time.time() - t_start) / 3600.0 >= args.hours:
                print(f"[{args.name}] Reached budget {args.hours}h at iter {it-1}, stopping cleanly.", flush=True)
                break

            if args.warmup_iters > 0 and it <= args.warmup_iters:
                lr_cur = float(args.lr) * (0.15 + 0.85 * float(it) / float(args.warmup_iters))
            else:
                lr_cur = _cosine_lr(args.lr, it, args.warmup_iters, args.lr_decay_iters, args.lr_min_frac)
            _set_opt_lr(opt, lr_cur)

            # Automatic Phase 1 (Turbo High-UTD Foundation + DAgger) -> Phase 2 (Turbo Surgical Tree-RL) handoff!
            eff_p2_min = max(int(args.phase2_min_iter), int(args.tree_start_iter), int(args.warmup_iters) + 1)
            if not in_phase2:
                score_ready = (pol_score_ema is not None) and (pol_score_ema >= float(args.phase2_score_thresh))
                if (it >= eff_p2_min and score_ready) or (it >= max(eff_p2_min, int(args.phase2_max_iter))):
                    in_phase2 = True
                    phase2_enter_iter = int(it)
                    policy_ema.load_state_dict(policy.state_dict())
                    print(
                        f"*** [{args.name} it={it}] AUTO-HANDOFF Phase 1 -> Phase 2 (Surgical Tree-RL) "
                        f"| pol_score_ema={pol_score_ema if pol_score_ema is not None else float('nan'):+.1f} | synced policy_ema ***",
                        flush=True,
                    )

            ep_is_async = False
            if pending_rollout is not None and int(pending_rollout["plan"]["it"]) == int(it):
                ep, done_ev = pending_rollout["fut"].result()
                if done_ev is not None and device.type == "cuda":
                    torch.cuda.default_stream(device).wait_event(done_ev)
                cur_plan = pending_rollout["plan"]
                pending_rollout = None
                ep_is_async = True
            else:
                cur_plan = _prepare_iter_plan(it, eff_p2_min, in_phase2)
                if use_async_rollout and policy_actor is not None:
                    _sync_actor_weights(policy_actor, policy)
                    ep = _run_collect(cur_plan, policy_actor, rng)
                else:
                    ep = _run_collect(cur_plan, policy, rng)

            consumed_ticket = int(cur_plan["consumed_ticket"])
            batch_sha = str(cur_plan["batch_sha"])
            mode = str(cur_plan["mode"])
            orc_w = float(cur_plan["orc_w"])
            ep["is_async_actor"] = bool(ep_is_async)
            if mode == "policy":
                sc_now = float(ep["ep_score_est"])
                pol_score_ema = sc_now if pol_score_ema is None else (0.75 * pol_score_ema + 0.25 * sc_now)
                bname = _bucket_name_m2(ep["ncv"], ep["is_mech"])
                bucket_ema[bname] = sc_now if bname not in bucket_ema else (0.75 * bucket_ema[bname] + 0.25 * sc_now)
            iter_steps = ep["B"] * ep["T"] + int(ep["tree_env_steps"])
            total_env_steps += iter_steps
            session_env_steps += iter_steps
            ep["ticket"] = consumed_ticket
            ep["iter"] = int(it)
            ep["batch_sha256"] = batch_sha
            if device.type == "cuda" and 0.0 < vram_gib < 48.0:
                _offload_episode_to_cpu(ep)
            _append_replay_dedup(replay, ep)
            if device.type == "cuda" and not use_async_rollout:
                if 0.0 < vram_gib < 35.0:
                    torch.cuda.empty_cache()
                elif ep["ncv"] >= 24:
                    _maybe_trim_cuda_cache(device, frac=trim_frac)

            is_dev_val_iter = (args.dev_val_every > 0) and (it % args.dev_val_every == 0)
            is_eval_iter = (args.eval_every > 0) and ((it % args.eval_every == 0) or (args.warmup_iters > 0 and it == args.warmup_iters))
            is_final_iter = it == (start_iter + args.max_iters)
            is_save_iter = (args.save_every > 0) and ((it % args.save_every == 0) or is_final_iter)
            near_hours_limit = ((time.time() - t_start) / 3600.0) >= (float(args.hours) - 0.05)
            phase_boundary_next = (not in_phase2) and ((it + 1) >= eff_p2_min)
            can_overlap_next = (
                use_async_rollout
                and policy_actor is not None
                and rollout_stream is not None
                and rollout_pool is not None
                and (not is_save_iter)
                and (not is_eval_iter)
                and (not is_dev_val_iter)
                and (not is_final_iter)
                and (not near_hours_limit)
                and (not phase_boundary_next)
                and (not str(args.quiet_hours).strip())
            )
            if can_overlap_next:
                assert policy_actor is not None and rollout_stream is not None and rollout_pool is not None
                _sync_actor_weights(policy_actor, policy)
                sync_ev = torch.cuda.Event()
                sync_ev.record(torch.cuda.default_stream(device))
                rollout_stream.wait_event(sync_ev)
                next_plan = _prepare_iter_plan(it + 1, eff_p2_min, in_phase2)
                worker_seed = int(torch.randint(0, (1 << 31) - 1, (1,), generator=rng).item())
                worker_rng = torch.Generator().manual_seed(worker_seed)

                def _worker_fn(
                    p_loc: dict[str, Any] = next_plan,
                    r_loc: torch.Generator = worker_rng,
                ) -> tuple[dict[str, Any], torch.cuda.Event]:
                    assert policy_actor is not None and rollout_stream is not None
                    with torch.no_grad(), torch.cuda.stream(rollout_stream):
                        ep_n = _run_collect(p_loc, policy_actor, r_loc)
                        d_ev = torch.cuda.Event()
                        d_ev.record(rollout_stream)
                    return ep_n, d_ev

                pending_rollout = {
                    "plan": next_plan,
                    "fut": rollout_pool.submit(_worker_fn),
                }

            t_u0 = time.time()
            rl_stats: list[dict[str, float]] = []
            if ep["tree_records"] and args.rl_epochs > 0:
                _set_opt_lr(opt, lr_cur * float(args.rl_lr_mult))
                gc_tree_now = gc_tree_override or _grad_ckpt_for_ncv(ep["ncv"])
                eff_tree_mu, eff_max_br_chunk = _resolve_tree_rl_chunking(
                    ep["ncv"],
                    vram_gib=vram_gib,
                    requested_micro_units=int(args.tree_micro_units),
                    requested_max_branch_chunk=int(args.max_branch_chunk),
                )
                if device.type == "cuda" and 0.0 < vram_gib < 35.0:
                    _maybe_trim_cuda_cache(device, frac=0.88)
                for ep_idx in range(args.rl_epochs):
                    st_r = train_tree_rl_step_m2(
                        policy,
                        policy_ema,
                        opt,
                        ep,
                        ep["tree_records"],
                        micro_units=eff_tree_mu,
                        ppo_coef=args.ppo_coef,
                        awr_coef=args.awr_coef,
                        kl_coef=args.kl_coef,
                        target_std=args.target_std,
                        std_anchor_coef=args.std_anchor_coef,
                        snap_old_lp=(ep_idx == 0) and (not ep_is_async),
                        max_branch_chunk=eff_max_br_chunk,
                        active_branches_only=args.active_branches_only,
                        cache_ema=True,
                        wddm_yield_ms=args.wddm_yield_ms,
                        sync_layers=args.sync_layers,
                        grad_ckpt=gc_tree_now,
                        grad_clip=float(args.rl_grad_clip),
                        amp=args.amp,
                        device=device,
                    )
                    rl_stats.append(st_r)
                    total_grad_attempts += 1
                    session_grad_attempts += 1
                    total_tree_attempts += 1
                    if st_r.get("skipped_step", 0.0) < 0.5:
                        total_grad_steps += 1
                        session_grad_steps += 1
                        total_tree_applied += 1
                    elif st_r.get("nonfinite_grad", 0.0) >= 0.5:
                        total_grad_skipped_nonfinite += 1
                        total_tree_skipped_nonfinite += 1
                    else:
                        total_grad_skipped_empty += 1
                        total_tree_skipped_empty += 1
                    if ep_idx > 0 and st_r.get("approx_kl", 0.0) > float(args.kl_stop):
                        break
                for rec_r in ep["tree_records"]:
                    rec_r.pop("_ema_cache", None)
                _set_opt_lr(opt, lr_cur)
                ep["tree_records"] = []

            eff_base_steps = int(args.phase1_base_steps) if (not in_phase2) else int(args.base_steps)
            eff_tr_coef = float(args.tr_coef) if in_phase2 else 0.0
            base_stats: list[dict[str, float]] = []
            replay_tickets_iter: list[int] = []
            for bi in range(eff_base_steps):
                ep_b = replay[-1] if bi == 0 else _sample_replay_v3(replay, args.replay_priority, rng=rng)
                replay_tickets_iter.append(int(ep_b.get("ticket", -1)))
                mb = _tier_lookup(ep_b["ncv"], mb_by_ncv, args.mb_12)
                tb = _tier_lookup(ep_b["ncv"], tb_by_ncv, args.tb_12)
                gc_b = _grad_ckpt_for_ncv(ep_b["ncv"])
                st_b = train_base_step_m2(
                    policy,
                    policy_ema,
                    aux,
                    opt,
                    ep_b,
                    chunk_len=args.chunk_len,
                    micro_batch=mb,
                    train_batch=(tb if tb > 0 else None),
                    oracle_coef=orc_w,
                    world_coef=args.world_coef,
                    tr_coef=eff_tr_coef,
                    plan_coef=args.plan_coef,
                    blind_dag_start=args.blind_dag_start,
                    blind_dag_mult=args.blind_dag_mult,
                    tail_weight_max=args.tail_weight_max,
                    amp=args.amp,
                    device=device,
                    wddm_yield_ms=args.wddm_yield_ms,
                    sync_layers=args.sync_layers,
                    grad_ckpt=gc_b,
                    grad_clip=float(args.grad_clip),
                )
                base_stats.append(st_b)
                total_grad_attempts += 1
                session_grad_attempts += 1
                total_base_attempts += 1
                if st_b.get("skipped_step", 0.0) < 0.5:
                    total_grad_steps += 1
                    session_grad_steps += 1
                    total_base_applied += 1
                elif st_b.get("nonfinite_grad", 0.0) >= 0.5:
                    total_grad_skipped_nonfinite += 1
                    total_base_skipped_nonfinite += 1
                else:
                    total_grad_skipped_empty += 1
                    total_base_skipped_empty += 1
                if args.wddm_yield_ms > 0.0:
                    _maybe_trim_cuda_cache(device, frac=0.62)

            any_step_applied = any(s.get("skipped_step", 0.0) < 0.5 for s in base_stats) or any(
                s.get("skipped_step", 0.0) < 0.5 for s in rl_stats
            )
            n_nonfinite_iter = int(sum(1 for s in base_stats + rl_stats if s.get("nonfinite_grad", 0.0) >= 0.5))
            if n_nonfinite_iter > 0:
                print(
                    f"  [warn] [{args.name}] it={it} skipped {n_nonfinite_iter} non-finite grad step(s); weights preserved",
                    flush=True,
                )
            if any_step_applied:
                soft_update(policy, policy_ema, args.tau_ema if in_phase2 else 0.10)
            if args.warmup_iters > 0 and it == args.warmup_iters:
                policy_ema.load_state_dict(policy.state_dict())
            dim_jump_large = (prev_ncv is not None) and (ep["ncv"] != prev_ncv) and (max(prev_ncv, ep["ncv"]) >= 24)
            _maybe_trim_cuda_cache(
                device,
                frac=trim_frac,
                force=bool(args.wddm_yield_ms > 0.0 and dim_jump_large),
            )
            prev_ncv = int(ep["ncv"])
            dt_upd = time.time() - t_u0

            def _avg(lst: list[dict[str, float]], key: str) -> float:
                vals = [x[key] for x in lst if key in x and math.isfinite(x[key])]
                return float(np.mean(vals)) if vals else float("nan")

            def _step_status(st: Mapping[str, float]) -> str:
                if st.get("nonfinite_grad", 0.0) >= 0.5:
                    return "skipped_nonfinite"
                if st.get("skipped_step", 0.0) >= 0.5:
                    return "skipped_empty"
                return "applied"

            def _gn_or_null(st: Mapping[str, float], key: str) -> Optional[float]:
                v = float(st.get(key, 0.0))
                return round(v, 6) if math.isfinite(v) else None

            dt_tot = max(1e-3, ep["dt_base"] + ep["dt_tree"] + dt_upd)
            dt_wall = max(1e-3, time.time() - t_iter0)
            dt_eff = dt_wall if use_async_rollout else dt_tot
            tree_statuses = [_step_status(s) for s in rl_stats]
            base_statuses = [_step_status(s) for s in base_stats]
            iter_tree_applied = sum(1 for st_s in tree_statuses if st_s == "applied")
            iter_tree_skip_nf = sum(1 for st_s in tree_statuses if st_s == "skipped_nonfinite")
            iter_tree_skip_em = len(tree_statuses) - iter_tree_applied - iter_tree_skip_nf
            iter_base_applied = sum(1 for st_s in base_statuses if st_s == "applied")
            iter_base_skip_nf = sum(1 for st_s in base_statuses if st_s == "skipped_nonfinite")
            iter_base_skip_em = len(base_statuses) - iter_base_applied - iter_base_skip_nf
            iter_attempts = len(rl_stats) + len(base_stats)
            iter_applied = iter_tree_applied + iter_base_applied
            gs_per_min = 60.0 * float(iter_applied) / dt_eff
            grad_attempts_per_min = 60.0 * float(iter_attempts) / dt_eff
            grad_norms_iter = [_gn_or_null(s, "rl_gn") for s in rl_stats] + [_gn_or_null(s, "gn") for s in base_stats]
            grad_step_statuses = tree_statuses + base_statuses
            grad_step_kinds = (["tree"] * len(rl_stats)) + (["base"] * len(base_stats))
            grad_step_counts = {
                "tree": {
                    "attempts": len(rl_stats),
                    "applied": iter_tree_applied,
                    "skipped_empty": iter_tree_skip_em,
                    "skipped_nonfinite": iter_tree_skip_nf,
                },
                "base": {
                    "attempts": len(base_stats),
                    "applied": iter_base_applied,
                    "skipped_empty": iter_base_skip_em,
                    "skipped_nonfinite": iter_base_skip_nf,
                },
            }
            grad_digest = hashlib.sha256(
                json.dumps(
                    {
                        "replay_tickets": replay_tickets_iter,
                        "grad_norms": grad_norms_iter,
                        "grad_step_statuses": grad_step_statuses,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:16]
            row = {
                "model": args.name,
                "phase": "P2" if in_phase2 else "P1",
                "iter": it,
                "ticket": consumed_ticket,
                "batch_sha256": batch_sha,
                "branch_id": branch_id,
                "resume_mode": active_resume_mode,
                "train_recipe_sha256": expected_train_recipe_sha[:16],
                "replay_tickets": replay_tickets_iter,
                "grad_norms": grad_norms_iter,
                "grad_step_kinds": grad_step_kinds,
                "grad_step_statuses": grad_step_statuses,
                "grad_step_counts": grad_step_counts,
                "grad_digest": grad_digest,
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                "env_steps": total_env_steps,
                "grad_steps": total_grad_steps,
                "grad_attempts": total_grad_attempts,
                "grad_skipped_empty": total_grad_skipped_empty,
                "grad_skipped_nonfinite": total_grad_skipped_nonfinite,
                "session_env_steps": session_env_steps,
                "session_grad_steps": session_grad_steps,
                "session_grad_attempts": session_grad_attempts,
                "inherited_env_steps": inherited_env_steps,
                "inherited_grad_steps": inherited_grad_steps,
                "inherited_grad_attempts": inherited_grad_attempts,
                "gs_per_min": round(gs_per_min, 1),
                "grad_attempts_per_min": round(grad_attempts_per_min, 1),
                "steps_per_s": round(iter_steps / dt_eff, 1),
                "mode": mode,
                "dims": f"{ep['ncv']}x{ep['nmv']}",
                "mech": ep["is_mech"],
                "switch_k": int(ep.get("switch_k", 0)),
                "bucket_ema": {bk: round(bv, 1) for bk, bv in sorted(bucket_ema.items())},
                "ep_loss": round(ep["ep_loss"], 3),
                "ep_score_est": round(ep["ep_score_est"], 2),
                "ep_p10": round(float(torch.quantile(ep["unit_score"], 0.10).item()), 1),
                "trip": round(ep["trip_rate"], 3),
                "orc_gap": round(ep["oracle_gap"], 3) if math.isfinite(ep["oracle_gap"]) else None,
                "win_rate": round(ep["tree_win_rate"], 3) if math.isfinite(ep["tree_win_rate"]) else None,
                "l_orc": round(_avg(base_stats, "l_orc"), 4),
                "l_world": round(_avg(base_stats, "l_world"), 4),
                "l_sprof": round(_avg(base_stats, "l_sprof"), 4),
                "l_rhp": round(_avg(base_stats, "l_rhp"), 4),
                "l_ppo": round(_avg(rl_stats, "l_ppo"), 4) if rl_stats else None,
                "l_awr": round(_avg(rl_stats, "l_awr"), 4) if rl_stats else None,
                "l_kl": round(_avg(rl_stats, "l_kl"), 4) if rl_stats else None,
                "unpub_sgn": round(_avg(base_stats, "unpub_sgn"), 3),
                "blind_sgn": round(_avg(base_stats, "blind_sgn"), 3),
                "logk_mae": round(_avg(base_stats, "logk_mae"), 3),
                "infl_mae": round(_avg(base_stats, "infl_mae"), 3),
                "rms": round(_avg(base_stats, "act_rms"), 3),
                "std": round(_avg(base_stats, "std_mean"), 3),
                "orc_w": round(orc_w, 3),
                "lr": round(lr_cur, 7),
                "dt_base": round(ep["dt_base"], 2),
                "dt_tree": round(ep["dt_tree"], 2),
                "dt_upd": round(dt_upd, 2),
                "t_wall": round(dt_wall, 2),
                "t_row": round(dt_eff, 2),
            }
            metrics_f.write(json.dumps(row) + "\n")
            metrics_f.flush()

            if it == start_iter + 1 or it % 5 == 0:
                rl_str = (
                    f"RL: ppo={row['l_ppo']:+.3f} awr={row['l_awr']:.3f} win={row['win_rate']:.2f} gap={row['orc_gap']:.2f}"
                    if row["l_ppo"] is not None
                    else f"RL: {row['phase']}"
                )
                print(
                    f"[{args.name} {row['phase']} it {it:4d} | {row['elapsed_min']:5.1f}m | {total_env_steps/1e6:5.2f}M ({row['steps_per_s']:5.0f}/s, {row['gs_per_min']:4.1f}gs/m) | "
                    f"{row['dims']:5s}{'*' if row['mech'] else ' '} {mode:12s}] "
                    f"sc~{row['ep_score_est']:+5.1f}(p10={row['ep_p10']:+5.1f}) tr={row['trip']:.2f} | "
                    f"orc={row['l_orc']:.3f} sp={row['l_sprof']:.3f} rhp={row['l_rhp']:.3f} {rl_str} | "
                    f"ID: unp={row['unpub_sgn']:.2f} bld={row['blind_sgn']:.2f} km={row['logk_mae']:.2f} inf={row['infl_mae']:.2f} | "
                    f"rms={row['rms']:.2f} ({row['dt_base']:.0f}+{row['dt_tree']:.0f}+{row['dt_upd']:.0f}s)",
                    flush=True,
                )

            # Capture exact post-update + post-EMA resume state BEFORE any evaluation so eval never perturbs training RNG (#280)
            post_update_rng = _capture_rng_states(rng, device)
            resume_state_now: dict[str, Any] = {
                "schema": RESUME_STATE_SCHEMA,
                "iter": int(it),
                "consumed_ticket": int(consumed_ticket),
                "factory_base_seed": int(factory_base_seed),
                "factory_cfg_sha256": expected_factory_sha,
                "train_recipe_schema": TRAIN_RECIPE_SCHEMA,
                "train_recipe": expected_train_recipe,
                "train_recipe_sha256": expected_train_recipe_sha,
                "branch_id": branch_id,
                "in_phase2": bool(in_phase2),
                "phase2_enter_iter": phase2_enter_iter,
                "pol_score_ema": (float(pol_score_ema) if pol_score_ema is not None else None),
                "bucket_ema": {str(k): float(v) for k, v in bucket_ema.items()},
                "prev_ncv": (int(prev_ncv) if prev_ncv is not None else None),
                "total_env_steps": int(total_env_steps),
                "total_grad_steps": int(total_grad_steps),
                "total_grad_attempts": int(total_grad_attempts),
                "total_grad_skipped_empty": int(total_grad_skipped_empty),
                "total_grad_skipped_nonfinite": int(total_grad_skipped_nonfinite),
                "total_tree_attempts": int(total_tree_attempts),
                "total_tree_applied": int(total_tree_applied),
                "total_tree_skipped_empty": int(total_tree_skipped_empty),
                "total_tree_skipped_nonfinite": int(total_tree_skipped_nonfinite),
                "total_base_attempts": int(total_base_attempts),
                "total_base_applied": int(total_base_applied),
                "total_base_skipped_empty": int(total_base_skipped_empty),
                "total_base_skipped_nonfinite": int(total_base_skipped_nonfinite),
                "inherited_env_steps": int(inherited_env_steps),
                "inherited_grad_steps": int(inherited_grad_steps),
                "inherited_grad_attempts": int(inherited_grad_attempts),
                "metrics_high_water_iter": int(it),
                "rng_states": post_update_rng,
            }

            if is_save_iter and not is_eval_iter and not is_dev_val_iter:
                _save_atomic_last_checkpoint(
                    save_fn,
                    out_dir,
                    policy,
                    aux,
                    policy_ema=policy_ema,
                    opt=opt,
                    meta={
                        "model": args.name,
                        "phase": "P2" if in_phase2 else "P1",
                        "in_phase2": bool(in_phase2),
                        "pol_score_ema": round(pol_score_ema, 2) if pol_score_ema is not None else None,
                        "iter": it,
                        "ticket": consumed_ticket,
                        "batch_sha256": batch_sha,
                        "branch_id": branch_id,
                        "lineage": lineage,
                        "elapsed_min": row["elapsed_min"],
                        "env_steps": total_env_steps,
                        "grad_steps": total_grad_steps,
                        "grad_attempts": total_grad_attempts,
                        "grad_skipped_empty": total_grad_skipped_empty,
                        "grad_skipped_nonfinite": total_grad_skipped_nonfinite,
                        "session_env_steps": session_env_steps,
                        "session_grad_steps": session_grad_steps,
                        "session_grad_attempts": session_grad_attempts,
                        "inherited_env_steps": inherited_env_steps,
                        "inherited_grad_steps": inherited_grad_steps,
                        "inherited_grad_attempts": inherited_grad_attempts,
                        "best_main": round(best_main, 2) if best_main > -1e8 else -1e9,
                        "best_main_id": best_main_id,
                        "best_dev": round(best_dev, 2) if best_dev > -1e8 else -1e9,
                        "best_dev_id": best_dev_id,
                        "dev_protocol": DEV_VAL_PROTOCOL,
                        "dev_scoring": dev_scoring_cfg,
                        "dev_val_steps": args.dev_val_steps,
                        "legacy_best_dev_history": legacy_best_dev_history,
                        **({"world_pred_migration": world_pred_migration} if world_pred_migration is not None else {}),
                        **({"surprise_norm_migration": surprise_norm_migration} if surprise_norm_migration is not None else {}),
                    },
                    resume_state=resume_state_now,
                    replay=replay,
                    save_replay=bool(args.save_replay),
                )

            if is_dev_val_iter:
                _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=max(180.0, float(args.quiet_eval_margin_min) * 30.0))
                t_dv0 = time.time()
                use_ema_dv = bool(args.eval_ema and it > args.warmup_iters)
                dv_pol = policy_ema if use_ema_dv else policy
                dv_pol.eval()
                dv_res, dev_main = evaluate_dev_validation(
                    lambda: _make_controller(dv_pol, device=device, amp=args.amp),
                    device,
                    steps=int(args.dev_val_steps),
                    cache=dev_val_cache,
                    sim_device=args.sim_device,
                    amp=bool(args.amp),
                    verbose=True,
                )
                dt_dv = time.time() - t_dv0
                dv_audit = copy.deepcopy(dev_val_cache.last_audit)
                dv_elig_rules = dev_selection_eligibility_spec()
                dv_elig = evaluate_dev_candidate_eligibility(dv_audit, dev_main=dev_main, rules=dv_elig_rules)
                is_new_best_dev = should_promote_dev_candidate(dev_main, best_dev, dv_elig)
                if is_new_best_dev:
                    best_dev = dev_main
                dv_row = {
                    "kind": "dev_val",
                    "model": args.name,
                    "phase": "P2" if in_phase2 else "P1",
                    "in_phase2": bool(in_phase2),
                    "pol_score_ema": round(pol_score_ema, 2) if pol_score_ema is not None else None,
                    "iter": it,
                    "ticket": consumed_ticket,
                    "branch_id": branch_id,
                    "lineage": lineage,
                    "elapsed_min": row["elapsed_min"],
                    "env_steps": total_env_steps,
                    "grad_steps": total_grad_steps,
                    "grad_attempts": total_grad_attempts,
                    "grad_skipped_empty": total_grad_skipped_empty,
                    "grad_skipped_nonfinite": total_grad_skipped_nonfinite,
                    "session_env_steps": session_env_steps,
                    "session_grad_steps": session_grad_steps,
                    "session_grad_attempts": session_grad_attempts,
                    "inherited_env_steps": inherited_env_steps,
                    "inherited_grad_steps": inherited_grad_steps,
                    "inherited_grad_attempts": inherited_grad_attempts,
                    "dev_main": round(dev_main, 2),
                    "best_dev": round(best_dev, 2) if best_dev > -1e8 else -1e9,
                    "best_dev_id": best_dev_id,
                    "dev_protocol": DEV_VAL_PROTOCOL,
                    "dev_scoring": dev_scoring_cfg,
                    "dev_selection_eligibility": dv_elig_rules,
                    "dev_eligibility": dv_elig,
                    "eligible": bool(dv_elig["eligible"]),
                    "promoted_best_dev": bool(is_new_best_dev),
                    "dev_val_steps": args.dev_val_steps,
                    "best_main": round(best_main, 2) if best_main > -1e8 else -1e9,
                    "best_main_id": best_main_id,
                    "eval_source": "policy_ema" if use_ema_dv else "policy",
                    "lr": round(lr_cur, 7),
                    "suites": dv_res,
                    "dev_audit": dv_audit,
                    "legacy_best_dev_history": legacy_best_dev_history,
                    **({"world_pred_migration": world_pred_migration} if world_pred_migration is not None else {}),
                    **({"surprise_norm_migration": surprise_norm_migration} if surprise_norm_migration is not None else {}),
                }
                eval_f.write(json.dumps(dv_row) + "\n")
                eval_f.flush()
                dv_sum = " | ".join(f"{k}={v['score']:+.1f}(m{v['med']:+.0f},s{v['safe']:.0f}%)" for k, v in dv_res.items())
                elig_tag = "ELIGIBLE" if dv_elig["eligible"] else f"INELIGIBLE({','.join(dv_elig['reasons'])})"
                print(
                    f"*** [DEV-VAL {args.name} it={it}{' EMA' if use_ema_dv else ''} | {row['elapsed_min']:.1f}m | {dt_dv:.1f}s] "
                    f"dev_main={dev_main:+.2f} [{elig_tag}] | {dv_sum}",
                    flush=True,
                )
                _save_atomic_last_checkpoint(
                    save_fn,
                    out_dir,
                    policy,
                    aux,
                    policy_ema=policy_ema,
                    opt=opt,
                    meta=dv_row,
                    resume_state=resume_state_now,
                    replay=replay,
                    save_replay=bool(args.save_replay),
                )
                if is_new_best_dev:
                    save_fn(str(out_dir / "best_dev.pt"), dv_pol, aux, policy_ema=policy_ema, opt=opt, meta=dv_row)
                    if args.select_by == "dev":
                        save_fn(str(out_dir / "best.pt"), dv_pol, aux, policy_ema=policy_ema, opt=opt, meta=dv_row)
                        print(f"    -> NEW BEST (dev-selected) {args.name} saved (dev_main={best_dev:+.2f})", flush=True)
                    else:
                        print(f"    -> NEW BEST_DEV {args.name} saved (dev_main={best_dev:+.2f})", flush=True)
                elif not dv_elig["eligible"]:
                    print(
                        f"    -> REJECTED for best_dev/best promotion ({dv_elig['reasons']}); "
                        f"preserving prior eligible best_dev={best_dev:+.2f}",
                        flush=True,
                    )
                _restore_rng_states(post_update_rng, rng, device)

            if is_eval_iter:
                _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=max(0.0, float(args.quiet_eval_margin_min)) * 60.0)
                t_e0 = time.time()
                is_warmup_only_eval = (args.warmup_iters > 0 and it == args.warmup_iters) and (it % args.eval_every != 0)
                use_ema_eval = bool(args.eval_ema and it > args.warmup_iters)
                eval_pol = policy_ema if use_ema_eval else policy
                # Warmup-end sanity eval runs fast GPU suites + 10-case classical suite (~2m); in Phase 1, also skip
                # slow CPU stiff-ODE mech-* suites if GPU mean < 0.0 to avoid 40m untrained ODE stalls!
                suites_now = tuple(s for s in eval_suites if not s[0].startswith("mech-")) if is_warmup_only_eval else eval_suites
                ev, classical = evaluate_aiogym_bench_m2(
                    eval_pol,
                    Path(args.refs_dir),
                    device,
                    suites=suites_now,
                    steps=720,
                    cached_batches=eval_cache,
                    amp=args.amp,
                    sim_device=args.sim_device,
                    skip_mech_below_gpu_mean=(0.0 if (not in_phase2 and not is_warmup_only_eval) else None),
                )
                dt_ev = time.time() - t_e0
                ev_meta = summarize_bench_eval(ev, eval_suites, is_partial_suite_subset=is_warmup_only_eval)
                ran_full = bool(ev_meta["complete"])
                main_mean_opt = ev_meta["main_mean"]
                current_id = bench_eval_id(Path(args.refs_dir), eval_suites, cached_batches=eval_cache) if ran_full else None
                is_new_best = (
                    ran_full
                    and main_mean_opt is not None
                    and (current_id != best_main_id or float(main_mean_opt) > best_main)
                )
                if is_new_best and main_mean_opt is not None:
                    best_main_id = current_id
                    best_main = float(main_mean_opt)
                ev_row = {
                    "kind": "bench",
                    "model": args.name,
                    "phase": "P2" if in_phase2 else "P1",
                    "in_phase2": bool(in_phase2),
                    "pol_score_ema": round(pol_score_ema, 2) if pol_score_ema is not None else None,
                    "iter": it,
                    "ticket": consumed_ticket,
                    "branch_id": branch_id,
                    "lineage": lineage,
                    "elapsed_min": row["elapsed_min"],
                    "env_steps": total_env_steps,
                    "grad_steps": total_grad_steps,
                    "grad_attempts": total_grad_attempts,
                    "grad_skipped_empty": total_grad_skipped_empty,
                    "grad_skipped_nonfinite": total_grad_skipped_nonfinite,
                    "session_env_steps": session_env_steps,
                    "session_grad_steps": session_grad_steps,
                    "session_grad_attempts": session_grad_attempts,
                    "inherited_env_steps": inherited_env_steps,
                    "inherited_grad_steps": inherited_grad_steps,
                    "inherited_grad_attempts": inherited_grad_attempts,
                    "complete": ran_full,
                    "main_mean": main_mean_opt,
                    "partial_main_mean": ev_meta["partial_main_mean"],
                    "scored_tracks": ev_meta["scored_tracks"],
                    "raw_only_tracks": ev_meta["raw_only_tracks"],
                    "missing_tracks": ev_meta["missing_tracks"],
                    "best_main": round(best_main, 2) if best_main > -1e8 else None,
                    "best_main_id": best_main_id,
                    "best_dev": round(best_dev, 2) if best_dev > -1e8 else -1e9,
                    "best_dev_id": best_dev_id,
                    "dev_protocol": DEV_VAL_PROTOCOL,
                    "dev_scoring": dev_scoring_cfg,
                    "dev_val_steps": args.dev_val_steps,
                    "eval_source": "policy_ema" if use_ema_eval else "policy",
                    "lr": round(lr_cur, 7),
                    "suites": ev,
                    "classical_pathologies": classical,
                    "legacy_best_dev_history": legacy_best_dev_history,
                    **({"world_pred_migration": world_pred_migration} if world_pred_migration is not None else {}),
                    **({"surprise_norm_migration": surprise_norm_migration} if surprise_norm_migration is not None else {}),
                }
                eval_f.write(json.dumps(ev_row) + "\n")
                eval_f.flush()
                summary = format_bench_summary_line(ev)
                cls_s = (
                    f"Classical={classical['mean']:+.1f}% "
                    f"(intD20={classical['integ_dead20']:+.0f}, d40={classical['fopdt_d40_t10']:+.0f}, d80={classical['fopdt_d80_t10']:+.0f}, "
                    f"rhp25={classical['rhp_z25_t10']:+.0f}, rhpD16={classical['rhp_z25_d16']:+.0f}, bss={classical['boiler_shrink_swell']:+.0f})"
                )
                main_str = (
                    f"{main_mean_opt:+.2f}"
                    if main_mean_opt is not None
                    else (
                        f"MISSING(partial={ev_meta['partial_main_mean']:+.2f})"
                        if ev_meta["partial_main_mean"] is not None
                        else "MISSING"
                    )
                )
                print(
                    f"*** [{args.name} it={it}{' EMA' if use_ema_eval else ''} | {row['elapsed_min']:.1f}m | {dt_ev:.1f}s] "
                    f"main={main_str} | {summary}\n    {cls_s}",
                    flush=True,
                )
                _save_atomic_last_checkpoint(
                    save_fn,
                    out_dir,
                    policy,
                    aux,
                    policy_ema=policy_ema,
                    opt=opt,
                    meta=ev_row,
                    resume_state=resume_state_now,
                    replay=replay,
                    save_replay=bool(args.save_replay),
                )
                if is_new_best and args.select_by == "bench":
                    save_fn(str(out_dir / "best.pt"), eval_pol, aux, policy_ema=policy_ema, opt=opt, meta=ev_row)
                    print(f"    -> NEW BEST {args.name} saved (main={best_main:+.2f})", flush=True)
                elif is_new_best and args.select_by == "dev":
                    print(f"    -> [read-only milestone] new bench main={best_main:+.2f} (best.pt remains dev-selected)", flush=True)
                _restore_rng_states(post_update_rng, rng, device)
    finally:
        if pending_rollout is not None:
            try:
                pending_rollout["fut"].result()
            except Exception:
                pass
            pending_rollout = None
        if rollout_pool is not None:
            rollout_pool.shutdown(wait=True)
        prefetch.stop()
        metrics_f.close()
        eval_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
