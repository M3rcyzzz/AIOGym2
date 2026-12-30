"""Production single-GPU / Colab G4 pure on-policy RLOO trainer for AIO M.4 (`python -m aio.m4.train`).

Features:
  - 100% pure on-policy Leave-One-Out RL (`shared_update` or `update`) with zero teacher/critic/labels.
  - Full `monitoring/colab_job.py` checkpoint & log sync compatibility:
      * Atomic writes (hidden `.tmp` + `fsync` + `os.replace`) for `last.pt`, `best.pt`, `actor.pt`,
        `recipe.json`, and truncated JSONL logs.
      * `--resume` starts cleanly from step 0 if `last.pt` does not exist yet (VM #1 -> VM #2+ handoff).
      * Pure-stdlib-readable `resume_state` and `meta` inside `last.pt` for Colab generation verification.
      * Validates `config` + `recipe_key` on resume and warns (rather than crashing) on benign VM hardware drift
        unless `--strict-hw-key` is requested.
  - Deterministic memory-aware batch/micro scaling per shape (`48x20`, `24x10`, `ThermalNetwork`, etc.).
  - Independent 6-pillar `dev-val` selection (`best.pt`) strictly on held-out dev seeds (`M4_DEV_SEED_BASE`),
    with explicit single-loop non-regression penalty and hard trip penalty.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import inspect
import io
import json
import math
import multiprocessing
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from aio.m4.arena import (
    M4_DEV_SEED_BASE,
    M4_TRAIN_SEED_MAX,
    M4_TRAIN_SEED_MIN,
    CVCoordinateScaleWrapper,
    build_env,
    profile_catalog_spec,
    sample_ticket,
)
from aio.m4.hflash_arena import (
    FROZEN_EVAL_PLANTS,
    HFLASH_LINEAR_FAMILIES,
    HFLASH_LINEAR_TRAIN_SEED_MAX,
    HFLASH_LINEAR_TRAIN_SEED_MIN,
    HFLASH_TRAIN_MECH_DAE,
    HFLASH_TRAIN_MECH_NX,
    HFLASH_TRAIN_MECH_PLANTS,
    PLANT_SOLVER_FIDELITIES,
    PORT_EXECUTION_MODES,
    SHADOW_LEGACY_MEAN_ERR_DEFINITION,
    SHADOW_MECHANISM_GROUPS,
    SHADOW_OUTCOME_CLASSES,
    HflashCompositionalArena,
    HflashLinearArena,
    HflashPretrainArena,
    _assert_not_frozen_mech_token,
    build_hflash_catalog_manifest,
    summarize_port_execution_modes,
    verify_training_catalog_coverage,
)
from aio.m4.core import (
    SIZES,
    DirectPolicy,
    M4Config,
    load_m4_actor,
    model_name,
    model_size,
)
from aio.m4.eval_envs import (
    DEV_CASE_MAP,
    BumplessPI,
    PairRig,
    hold_policy,
    make_eval_env,
)
from aio.m4.problem_slice import WiringCoverageLedger
from aio.m4.rl import (
    DEFAULT_FAMILY_RISK_BUDGETS,
    OBJECTIVE_MODES,
    ReplayDivergenceError,
    check_family_risk_budgets,
    digest,
    resolve_family_risk_budget,
    roll,
    segment,
    shared_update,
    summarize_fork_events,
    summarize_handover,
    update,
)


def source_id() -> str:
    """Deterministic SHA-256 fingerprint of the M.4 core/arena/RL/trainer Python sources."""
    base = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ("core.py", "arena.py", "hflash_arena.py", "rl.py", "train.py", "eval_envs.py"):
        p = base / fname
        if p.is_file():
            h.update(fname.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()


def device_info(dev: str) -> dict[str, Any]:
    """Collect pure-stdlib hardware and runtime metadata (safe for torch zip metadata inspection)."""
    info: dict[str, Any] = dict(
        backend=str(dev),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda) if torch.version.cuda is not None else None,
        python=platform.python_version(),
        threads=int(torch.get_num_threads()),
        source=source_id(),
    )
    if dev == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=str(props.name),
            gb=round(props.total_memory / 1e9, 2),
            cc=[int(props.major), int(props.minor)],
            bf16=bool(torch.cuda.is_bf16_supported()),
        )
    return info


def _syncdir(folder: Path) -> None:
    try:
        fd = os.open(str(folder), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def save_atomic(path: Path, obj: Any) -> None:
    """Atomically write a PyTorch checkpoint via hidden `.tmp` + `fsync` + `os.replace`.

    Hidden `.tmp` naming ensures `monitoring/colab_job.py` never syncs an in-flight partial write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part.tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _syncdir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via hidden `.tmp` + `fsync` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _syncdir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _cpu_state_dict(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def _truncate_jsonl(path: Path, max_step: int) -> list[dict[str, Any]]:
    """Keep strictly valid JSON lines with `step <= max_step` and rewrite atomically."""
    if not path.is_file():
        return []
    kept_lines: list[str] = []
    parsed: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if isinstance(row, dict) and int(row.get("step", -1)) <= max_step:
            kept_lines.append(json.dumps(row, allow_nan=False))
            parsed.append(row)
    write_text_atomic(path, "".join(s + "\n" for s in kept_lines))
    return parsed


_CST_TZ = timezone(timedelta(hours=8))


def _now_cst() -> datetime:
    """Return current wall-clock time in CST (Asia/Shanghai, UTC+8)."""
    return datetime.now(_CST_TZ)


def _parse_int_choices(raw: str, *, min_val: int, name: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integers into a validated tuple."""
    text = str(raw).strip()
    if not text:
        return ()
    out: list[int] = []
    for tok in text.split(","):
        tok_s = tok.strip()
        if not tok_s:
            raise ValueError(f"{name} contains an empty entry in {raw!r}")
        val = int(tok_s)
        if val < min_val:
            raise ValueError(f"{name} entries must be >= {min_val}, got {val} in {raw!r}")
        out.append(val)
    return tuple(out)


def _stable_step_rng(seed: int, step: int, tag: str) -> random.Random:
    """Cross-process deterministic per-step RNG (never depends on salted Python `hash`)."""
    digest_bytes = hashlib.blake2b(f"{int(seed)}:{int(step)}:{tag}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest_bytes, "little"))


def _select_archive_k(seed: int, step: int, default_k: int, choices: tuple[int, ...]) -> int:
    """Deterministically select per-step archive chunk count `K`."""
    if not choices:
        return int(default_k)
    if len(choices) == 1:
        return int(choices[0])
    return int(_stable_step_rng(seed, step, "archive_k").choice(choices))


def _effective_archive_k(
    seed: int,
    step: int,
    desc: Mapping[str, Any],
    default_k: int,
    choices: tuple[int, ...],
) -> int:
    """Select per-step archive chunk count `K`, forcing 0 on `cold_start` or `mask_history`."""
    if bool(desc.get("mask_history")) or str(desc.get("history", "")) == "cold_start":
        return 0
    return _select_archive_k(seed, step, default_k, choices)


def _select_noise_hold(
    seed: int,
    step: int,
    desc: Mapping[str, Any],
    default_hold: int,
    choices: tuple[int, ...],
) -> int:
    """Deterministically select per-step coherent `noise_hold` (biasing longer hold on slow/deadtime regimes)."""
    if not choices:
        return int(default_hold)
    if len(choices) == 1:
        return int(choices[0])
    rng = _stable_step_rng(seed, step, "noise_hold")
    regime = str(desc.get("regime", "")).lower()
    pname = str(desc.get("plant_name", "")).lower()
    is_quiet = ("quiet" in regime) or bool(desc.get("quiet", False))
    is_slow = (
        regime in ("long_deadtime", "slow", "inventory", "bio", "bldg")
        or "deadtime" in regime
        or "slow" in regime
        or pname in ("multidelay_col", "bio", "bldg", "column", "rsr")
        or any(tok in regime for tok in ("multidelay_col", "column", "rsr"))
        or regime.endswith(("_bio", "_bldg"))
    )
    if is_quiet:
        # Quiet / boundary_quiet steps NEVER get noise_hold >= 4 so steady-state anti-chatter stays crisp.
        short_choices = tuple(h for h in choices if h < 4)
        if short_choices:
            weights = [1.0 / float(h) for h in short_choices]
            return int(rng.choices(short_choices, weights=weights, k=1)[0])
        return int(min(choices))
    elif is_slow:
        weights = [float(h) for h in choices]
    else:
        weights = [1.0 for _ in choices]
    return int(rng.choices(choices, weights=weights, k=1)[0])


def _parse_hm(value: Union[str, tuple[int, int]], *, allow_24: bool = False) -> int:
    """Parse `(hour, minute)` or `'HH:MM'` into minutes since midnight."""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f"Expected (hour, minute) 2-tuple, got {value!r}")
        h, m = int(value[0]), int(value[1])
    elif isinstance(value, str):
        parts = value.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"Expected 'HH:MM' time string, got {value!r}")
        h, m = int(parts[0]), int(parts[1])
    else:
        raise TypeError(f"Expected 'HH:MM' str or (H, M) tuple, got {type(value).__name__}")
    if allow_24 and h == 24 and m == 0:
        return 24 * 60
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Time out of range: {value!r}")
    return h * 60 + m


def _parse_quiet_spec(spec: str) -> list[tuple[int, int, str]]:
    """Parse quiet-hours spec such as `'00:00-10:30'` or `'23:00-07:30'` into `(start_min, end_min, end_label)`."""
    text = str(spec).strip()
    if not text:
        return []
    windows: list[tuple[int, int, str]] = []
    for seg in text.split(","):
        seg_s = seg.strip()
        if not seg_s:
            continue
        parts = seg_s.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid quiet-hours window {seg_s!r}; expected 'HH:MM-HH:MM'")
        start_min = _parse_hm(parts[0].strip(), allow_24=False)
        end_str = parts[1].strip()
        end_min = _parse_hm(end_str, allow_24=True)
        windows.append((start_min, end_min, end_str))
    if not windows:
        raise ValueError(f"Invalid empty quiet-hours spec: {spec!r}")
    return windows


def _in_quiet_window(now_hm: Union[str, tuple[int, int]], spec: str) -> bool:
    """Return True iff wall-clock time `now_hm` (`(H, M)` or `'HH:MM'`) falls in `spec` (`[start, end)`).

    Supports both same-day windows (e.g. `'00:00-10:30'`) and midnight-wrapping windows
    (e.g. `'22:30-06:00'`). Empty `spec` returns False.
    """
    windows = _parse_quiet_spec(spec)
    if not windows:
        return False
    now_min = _parse_hm(now_hm, allow_24=False)
    for start_min, end_min, _ in windows:
        if start_min == end_min:
            continue
        if start_min < end_min:
            if start_min <= now_min < end_min:
                return True
        else:
            if now_min >= start_min or now_min < end_min:
                return True
    return False


def _quiet_window_end_label(now_hm: Union[str, tuple[int, int]], spec: str) -> str:
    """Return the end-time string (e.g. `'10:30'`) of the active quiet window for `now_hm`."""
    windows = _parse_quiet_spec(spec)
    now_min = _parse_hm(now_hm, allow_24=False)
    for start_min, end_min, end_str in windows:
        if start_min == end_min:
            continue
        if (start_min < end_min and start_min <= now_min < end_min) or (
            start_min > end_min and (now_min >= start_min or now_min < end_min)
        ):
            return end_str
    return windows[0][2] if windows else ""


def _arch_cfg(cfg: M4Config) -> M4Config:
    """Strip runtime-only `grad_ckpt` flag for architectural compatibility checks."""
    return replace(cfg, grad_ckpt=False)


def _build_env_with_archive(
    cfg: M4Config,
    desc: dict[str, Any],
    batch: int,
    steps: int,
    device: str,
    archive_k: int,
) -> Any:
    """Call `build_env`, passing `archive_k` cleanly if supported by the arena version."""
    step_cfg = cfg if cfg.archive == archive_k else replace(cfg, archive=archive_k)
    params = inspect.signature(build_env).parameters
    if "archive_k" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return build_env(step_cfg, desc, batch, steps, device, archive_k=archive_k)
    return build_env(step_cfg, desc, batch, steps, device)


PREFETCH_HEAVY_FAMILIES: tuple[str, ...] = ("hflash_linear", "hflash_mech", "hflash_comp")


def _prefetch_worker_init() -> None:
    """Keep each CPU prefetch worker bounded to 2 intra-op threads so EPYC cores never oversubscribe."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    try:
        torch.set_num_threads(2)
    except Exception:
        pass


def _prefetch_build_env(
    cfg_dict: dict[str, Any],
    desc: dict[str, Any],
    eff_batch: int,
    steps: int,
    archive_k: int,
    catalog_manifest_sha256: str = "",
    mix_profile_version: str = "",
) -> tuple[str, str, bytes]:
    """Build one heavy Hflash arena on CPU inside a worker process and serialize via pure BytesIO.

    Returning pure bytes (`torch.save` into `io.BytesIO`) completely eliminates PyTorch's
    `/dev/shm` POSIX shared-memory / file-descriptor tensor reduction across stdlib
    `ProcessPoolExecutor`, preventing `BrokenProcessPool` crashes on Linux and WSL2.
    Carries `(catalog_manifest_sha256, mix_profile_version)` so stale/mismatched workers are rejected (#552).
    """
    cfg = M4Config.from_dict(cfg_dict)
    env = _build_env_with_archive(cfg, desc, int(eff_batch), int(steps), "cpu", int(archive_k))
    # Strip unused continuation metadata & lazy CPU packed caches before serialization (shrinks BytesIO 25-50%)
    # while keeping CompiledWiring, WiringSimState, cached masks, and work-order tensors 100% intact (#558).
    batches_to_trim = []
    batch_obj = getattr(env, "_batch", None)
    if batch_obj is not None:
        batches_to_trim.append(batch_obj)
    wo_obj = getattr(env, "work_order", None)
    if wo_obj is not None and getattr(wo_obj, "batch", None) is not None and wo_obj.batch is not batch_obj:
        batches_to_trim.append(wo_obj.batch)
    for b_trim in batches_to_trim:
        b_meta = getattr(b_trim, "meta", None)
        if isinstance(b_meta, dict):
            for _mk in ("tail", "sub_tails", "mech_tail", "sub_counts", "order"):
                b_meta.pop(_mk, None)
        for _g in (getattr(b_trim, "mech_groups", None) or ()):
            _gm = getattr(_g, "m", None)
            if _gm is not None:
                if hasattr(_gm, "_pk") and isinstance(_gm._pk, dict):
                    _gm._pk.clear()
                if hasattr(_gm, "_base") and isinstance(_gm._base, dict):
                    _gm._base.clear()
    buf = io.BytesIO()
    torch.save(env, buf)
    return str(catalog_manifest_sha256), str(mix_profile_version), buf.getvalue()


def _blank_cov_entry() -> dict[str, float]:
    return dict(
        sampled_batches=0.0,
        built_ok_batches=0.0,
        build_failed=0.0,
        units_total=0.0,
        branches_started_live=0.0,
        branches_pre_dead=0.0,
        live_control_steps=0.0,
        updated_steps=0.0,
        effective_grad_weight_l1=0.0,
        all_masked_batches=0.0,
        process_trips=0.0,
        numeric_fails=0.0,
    )


_DYNAMIC_EVENT_SCALAR_KEYS: tuple[str, ...] = (
    "generated",
    "handover_alive",
    "time_overlap",
    "triggered",
    "writable",
    "entered_update",
    "entered_update_during_event",
    "observed_release",
    "sustained_recovery",
    "task_in_spec_recovery",
    "reachable_ref_recovery",
    "hard_bound_recovery",
    "mean_err_8tick_fall",
    "relapse_count",
    "held_at_horizon_end",
    "terminated_trip",
    "infeasible",
    "numerical_fail",
    "short_window_unobserved",
    "fault_slots_scheduled",
    "fault_slots_triggered",
)
_DYNAMIC_EVENT_FAILURE_KEYS: tuple[str, ...] = (
    "terminated_trip",
    "infeasible",
    "numerical_fail",
    "short_window_unobserved",
)
_DYNAMIC_EVENT_OUTCOME_KEYS: tuple[str, ...] = SHADOW_OUTCOME_CLASSES
_DYNAMIC_EVENT_PHASE_NAMES: tuple[str, ...] = (
    "history_only",
    "straddle_handover",
    "post_handover_release",
    "post_handover_sustained",
    "no_event_control",
)


def _blank_fidelity_accum() -> dict[str, Any]:
    return dict(
        batches=0,
        counters={k: dict(sum=0, known_batches=0, unknown_batches=0) for k in _DYNAMIC_EVENT_SCALAR_KEYS},
        outcome_breakdown=dict(
            sums={nm: 0 for nm in _DYNAMIC_EVENT_OUTCOME_KEYS},
            known_batches=0,
            unknown_batches=0,
        ),
        sustained_recovery_s=dict(sum=0.0, count=0, known_batches=0, unknown_batches=0),
        phase_counts=dict(
            sums={nm: 0 for nm in _DYNAMIC_EVENT_PHASE_NAMES},
            known_batches=0,
            unknown_batches=0,
        ),
    )


def _blank_dynamic_event_totals() -> dict[str, Any]:
    return dict(
        batches_observed=0,
        batches_by_execution_fidelity={},
        batches_by_solver_fidelity={},
        batches_by_port_execution_mode={},
        ports_by_execution_mode={},
        groups={
            g: dict(
                batches=0,
                fidelities={},
                solver_fidelities={},
                port_execution_modes={},
                plant_background_port_execution_modes={},
            )
            for g in SHADOW_MECHANISM_GROUPS
        },
    )


def _metadata_only_event_coverage(
    desc: Mapping[str, Any],
    *,
    n_base_units: int,
    groups: int,
    updated_mask: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Honest Stage-1 `metadata_only` fallback for non-Hflash aux arenas (never fabricates 0)."""
    n_traj = int(n_base_units) * max(1, int(groups))
    ent_upd: Any = int(updated_mask.detach().cpu().bool().sum().item()) if updated_mask is not None else "unknown"
    is_cold = (str(desc.get("history", "")) == "cold_start") or bool(desc.get("cold_start_mask", False))
    is_quiet = (str(desc.get("history", "")) == "quiet") or ("quiet" in str(desc.get("regime", "")))

    def _mk(active: bool) -> dict[str, Any]:
        if not active:
            return dict(
                execution_fidelity="metadata_only",
                plant_solver_fidelity="metadata_only",
                port_execution_modes={},
                port_execution_mode_counts={},
                generated=0,
                handover_alive=0,
                time_overlap=0,
                triggered=0,
                writable=0,
                entered_update=0 if updated_mask is not None else "unknown",
                entered_update_during_event=0 if updated_mask is not None else "unknown",
                observed_release="unknown",
                sustained_recovery="unknown",
                task_in_spec_recovery="unknown",
                reachable_ref_recovery="unknown",
                hard_bound_recovery="unknown",
                mean_err_8tick_fall="unknown",
                sustained_recovery_s_sum="unknown",
                sustained_recovery_s_count="unknown",
                sustained_recovery_s_mean="unknown",
                relapse_count="unknown",
                held_at_horizon_end="unknown",
                terminated_trip=0,
                infeasible=0,
                numerical_fail=0,
                short_window_unobserved="unknown",
                failure_breakdown=dict(
                    terminated_trip=0,
                    infeasible=0,
                    numerical_fail=0,
                    short_window_unobserved="unknown",
                ),
                outcome_breakdown="unknown",
                phase_counts="unknown",
            )
        return dict(
            execution_fidelity="metadata_only",
            plant_solver_fidelity="metadata_only",
            port_execution_modes={},
            port_execution_mode_counts={},
            generated=n_traj,
            handover_alive="unknown",
            time_overlap="unknown",
            triggered="unknown",
            writable="unknown",
            entered_update=ent_upd,
            entered_update_during_event="unknown",
            observed_release="unknown",
            sustained_recovery="unknown",
            task_in_spec_recovery="unknown",
            reachable_ref_recovery="unknown",
            hard_bound_recovery="unknown",
            mean_err_8tick_fall="unknown",
            sustained_recovery_s_sum="unknown",
            sustained_recovery_s_count="unknown",
            sustained_recovery_s_mean="unknown",
            relapse_count="unknown",
            held_at_horizon_end="unknown",
            terminated_trip="unknown",
            infeasible="unknown",
            numerical_fail="unknown",
            short_window_unobserved="unknown",
            failure_breakdown=dict(
                terminated_trip="unknown",
                infeasible="unknown",
                numerical_fail="unknown",
                short_window_unobserved="unknown",
            ),
            outcome_breakdown="unknown",
            phase_counts="unknown",
        )

    return dict(
        schema="m4-shadow-event-coverage/v1",
        arena_class=f"aux:{desc.get('family', 'unknown')}",
        execution_fidelity="metadata_only",
        plant_solver_fidelity="metadata_only",
        port_execution_modes={},
        port_execution_mode_counts={},
        legacy_mean_err_definition=SHADOW_LEGACY_MEAN_ERR_DEFINITION,
        n_base_units=int(n_base_units),
        groups=max(1, int(groups)),
        n_trajectories=n_traj,
        anchor_tick=None,
        rollout_steps=None,
        planned_steps=None,
        by_mechanism_group=dict(
            inner_loop_cap=_mk(False),
            faults=_mk(False),
            mech_drift=_mk(False),
            cold_start=_mk(is_cold),
            quiet=_mk(is_quiet),
            comp_networks=_mk(False),
        ),
    )


def _infer_solver_fidelity(raw_solver: Any, legacy_fid: str) -> str:
    s = str(raw_solver).strip() if raw_solver is not None else ""
    if s in PLANT_SOLVER_FIDELITIES:
        return s
    if legacy_fid == "approx_first_order":
        return "linear_discrete"
    if legacy_fid == "metadata_only":
        return "metadata_only"
    return "exact_symbolic_ode"


def _extract_port_mode_counts(obj: Mapping[str, Any]) -> dict[str, int]:
    pm_raw = obj.get("port_execution_modes")
    if isinstance(pm_raw, Mapping) and len(pm_raw) > 0:
        return summarize_port_execution_modes(pm_raw)
    cnt_raw = obj.get("port_execution_mode_counts")
    if isinstance(cnt_raw, Mapping) and len(cnt_raw) > 0:
        out: dict[str, int] = {}
        for k, v in cnt_raw.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
                mk = str(k) if str(k) in PORT_EXECUTION_MODES else "unknown"
                out[mk] = out.get(mk, 0) + int(v)
        return {k: out[k] for k in sorted(out)}
    return {}


def _accumulate_into_event_bucket(
    f_acc: dict[str, Any],
    entry: Mapping[str, Any],
    *,
    ports_delta: Optional[int] = None,
) -> None:
    """Merge one mechanism-group batch entry into a single fidelity/solver/port-mode accumulator."""
    f_acc["batches"] = int(f_acc.get("batches", 0)) + 1
    if ports_delta is not None:
        f_acc["ports_observed"] = int(f_acc.get("ports_observed", 0)) + int(ports_delta)
    c_map = f_acc.setdefault("counters", {})
    for k in _DYNAMIC_EVENT_SCALAR_KEYS:
        c_acc = c_map.setdefault(k, dict(sum=0, known_batches=0, unknown_batches=0))
        v = entry.get(k, "unknown")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            c_acc["sum"] = int(c_acc.get("sum", 0)) + int(v)
            c_acc["known_batches"] = int(c_acc.get("known_batches", 0)) + 1
        else:
            c_acc["unknown_batches"] = int(c_acc.get("unknown_batches", 0)) + 1

    o_acc = f_acc.setdefault(
        "outcome_breakdown",
        dict(sums={nm: 0 for nm in _DYNAMIC_EVENT_OUTCOME_KEYS}, known_batches=0, unknown_batches=0),
    )
    ob_raw = entry.get("outcome_breakdown")
    if isinstance(ob_raw, Mapping) and all(
        isinstance(ob_raw.get(nm), (int, float))
        and not isinstance(ob_raw.get(nm), bool)
        and math.isfinite(float(ob_raw.get(nm, 0)))
        for nm in _DYNAMIC_EVENT_OUTCOME_KEYS
    ):
        o_sums = o_acc.setdefault("sums", {nm: 0 for nm in _DYNAMIC_EVENT_OUTCOME_KEYS})
        for nm in _DYNAMIC_EVENT_OUTCOME_KEYS:
            o_sums[nm] = int(o_sums.get(nm, 0)) + int(ob_raw[nm])
        o_acc["known_batches"] = int(o_acc.get("known_batches", 0)) + 1
    else:
        o_acc["unknown_batches"] = int(o_acc.get("unknown_batches", 0)) + 1

    sr_acc = f_acc.setdefault(
        "sustained_recovery_s",
        dict(sum=0.0, count=0, known_batches=0, unknown_batches=0),
    )
    sr_sum_v = entry.get("sustained_recovery_s_sum", "unknown")
    sr_cnt_v = entry.get("sustained_recovery_s_count", "unknown")
    if (
        isinstance(sr_sum_v, (int, float))
        and not isinstance(sr_sum_v, bool)
        and math.isfinite(float(sr_sum_v))
        and isinstance(sr_cnt_v, (int, float))
        and not isinstance(sr_cnt_v, bool)
        and math.isfinite(float(sr_cnt_v))
    ):
        sr_acc["sum"] = float(sr_acc.get("sum", 0.0)) + float(sr_sum_v)
        sr_acc["count"] = int(sr_acc.get("count", 0)) + int(sr_cnt_v)
        sr_acc["known_batches"] = int(sr_acc.get("known_batches", 0)) + 1
    else:
        sr_acc["unknown_batches"] = int(sr_acc.get("unknown_batches", 0)) + 1

    pc_raw = entry.get("phase_counts")
    p_acc = f_acc.setdefault(
        "phase_counts",
        dict(sums={nm: 0 for nm in _DYNAMIC_EVENT_PHASE_NAMES}, known_batches=0, unknown_batches=0),
    )
    if isinstance(pc_raw, Mapping):
        p_sums = p_acc.setdefault("sums", {nm: 0 for nm in _DYNAMIC_EVENT_PHASE_NAMES})
        for nm in _DYNAMIC_EVENT_PHASE_NAMES:
            pv = pc_raw.get(nm, 0)
            if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                p_sums[nm] = int(p_sums.get(nm, 0)) + int(pv)
        p_acc["known_batches"] = int(p_acc.get("known_batches", 0)) + 1
    else:
        p_acc["unknown_batches"] = int(p_acc.get("unknown_batches", 0)) + 1


def merge_dynamic_event_coverage(totals: dict[str, Any], step_cov: Mapping[str, Any]) -> None:
    """Accumulate one batch's `shadow_event_coverage()` into cumulative `totals` (#558, #554)."""
    totals["batches_observed"] = int(totals.get("batches_observed", 0)) + 1
    top_fid = str(step_cov.get("execution_fidelity", "metadata_only"))
    bfid = totals.setdefault("batches_by_execution_fidelity", {})
    bfid[top_fid] = int(bfid.get(top_fid, 0)) + 1

    top_solver = _infer_solver_fidelity(step_cov.get("plant_solver_fidelity"), top_fid)
    bsolv = totals.setdefault("batches_by_solver_fidelity", {})
    bsolv[top_solver] = int(bsolv.get(top_solver, 0)) + 1

    top_pm_counts = _extract_port_mode_counts(step_cov)
    bpm = totals.setdefault("batches_by_port_execution_mode", {})
    ppm = totals.setdefault("ports_by_execution_mode", {})
    if top_pm_counts:
        for pm_k, pm_cnt in top_pm_counts.items():
            bpm[pm_k] = int(bpm.get(pm_k, 0)) + 1
            ppm[pm_k] = int(ppm.get(pm_k, 0)) + int(pm_cnt)
    else:
        bpm["unknown"] = int(bpm.get("unknown", 0)) + 1

    by_grp = step_cov.get("by_mechanism_group")
    if not isinstance(by_grp, Mapping):
        return
    groups_map = totals.setdefault("groups", {})
    for g_name in SHADOW_MECHANISM_GROUPS:
        g_acc = groups_map.setdefault(
            g_name,
            dict(
                batches=0,
                fidelities={},
                solver_fidelities={},
                port_execution_modes={},
                plant_background_port_execution_modes={},
            ),
        )
        entry = by_grp.get(g_name)
        if not isinstance(entry, Mapping):
            continue
        gen_v = entry.get("generated", 0)
        has_gen = isinstance(gen_v, (int, float)) and not isinstance(gen_v, bool) and int(gen_v) > 0
        pc_raw = entry.get("phase_counts")
        has_ctrl_phase = (
            isinstance(pc_raw, Mapping)
            and any(
                isinstance(pc_raw.get(nm), (int, float))
                and not isinstance(pc_raw.get(nm), bool)
                and int(pc_raw.get(nm, 0)) > 0
                for nm in _DYNAMIC_EVENT_PHASE_NAMES
            )
        )
        if not (has_gen or has_ctrl_phase):
            continue
        fid = str(entry.get("execution_fidelity", top_fid))
        entry_solver = _infer_solver_fidelity(entry.get("plant_solver_fidelity", top_solver), fid)
        entry_pm_counts = _extract_port_mode_counts(entry) or top_pm_counts

        g_acc["batches"] = int(g_acc.get("batches", 0)) + 1
        f_map = g_acc.setdefault("fidelities", {})
        f_acc = f_map.setdefault(fid, _blank_fidelity_accum())
        _accumulate_into_event_bucket(f_acc, entry)

        s_map = g_acc.setdefault("solver_fidelities", {})
        s_acc = s_map.setdefault(entry_solver, _blank_fidelity_accum())
        _accumulate_into_event_bucket(s_acc, entry)

        # Always preserve plant-presence background statistics separately (explicitly labeled as background, #558).
        bg_pm_map = g_acc.setdefault("plant_background_port_execution_modes", {})
        bg_pm_raw = entry.get("plant_background_by_port_execution_mode")
        if isinstance(bg_pm_raw, Mapping) and len(bg_pm_raw) > 0:
            for pm_k, bg_entry in bg_pm_raw.items():
                if not isinstance(bg_entry, Mapping):
                    continue
                pm_key = str(pm_k)
                pm_cnt = int(bg_entry.get("ports_observed", entry_pm_counts.get(pm_key, 0)))
                bg_acc = bg_pm_map.setdefault(pm_key, _blank_fidelity_accum())
                _accumulate_into_event_bucket(bg_acc, bg_entry, ports_delta=pm_cnt)
        elif entry_pm_counts:
            for pm_k, pm_cnt in entry_pm_counts.items():
                bg_acc = bg_pm_map.setdefault(pm_k, _blank_fidelity_accum())
                _accumulate_into_event_bucket(bg_acc, entry, ports_delta=pm_cnt)
        else:
            bg_acc = bg_pm_map.setdefault("unknown", _blank_fidelity_accum())
            _accumulate_into_event_bucket(bg_acc, entry, ports_delta=0)

        # Exact per-affected-port attribution when provided by the arena (NEVER broadcasting unit-level
        # MV faults/caps onto unaffected sibling ports on the same plant, #558!).
        pm_map = g_acc.setdefault("port_execution_modes", {})
        aff_pm_raw = entry.get("affected_by_port_execution_mode")
        if isinstance(aff_pm_raw, Mapping) and len(aff_pm_raw) > 0:
            for pm_k, pm_entry in aff_pm_raw.items():
                if not isinstance(pm_entry, Mapping):
                    continue
                pm_key = str(pm_k)
                pm_acc = pm_map.setdefault(pm_key, _blank_fidelity_accum())
                pm_gen_v = pm_entry.get("generated", 0)
                pm_has_gen = (
                    isinstance(pm_gen_v, (int, float))
                    and not isinstance(pm_gen_v, bool)
                    and int(pm_gen_v) > 0
                )
                if pm_has_gen:
                    pm_ports_delta = int(pm_entry.get("ports_observed", pm_entry.get("affected_ports", 0)))
                    _accumulate_into_event_bucket(pm_acc, pm_entry, ports_delta=pm_ports_delta)
        elif entry_pm_counts:
            for pm_k, pm_cnt in entry_pm_counts.items():
                pm_acc = pm_map.setdefault(pm_k, _blank_fidelity_accum())
                _accumulate_into_event_bucket(pm_acc, entry, ports_delta=pm_cnt)
        else:
            pm_acc = pm_map.setdefault("unknown", _blank_fidelity_accum())
            _accumulate_into_event_bucket(pm_acc, entry, ports_delta=0)


def _serialize_event_accum_body(f_acc: Mapping[str, Any]) -> dict[str, Any]:
    n_batches = int(f_acc.get("batches", 0))
    out: dict[str, Any] = dict(batches=n_batches)
    c_map = f_acc.get("counters", {})
    unk_metrics: dict[str, int] = {}
    for k in _DYNAMIC_EVENT_SCALAR_KEYS:
        ca = c_map.get(k, {})
        kb = int(ca.get("known_batches", 0))
        ub = int(ca.get("unknown_batches", 0))
        if kb == 0 and (ub > 0 or n_batches > 0):
            out[k] = "unknown"
        else:
            out[k] = int(ca.get("sum", 0))
            if ub > 0:
                unk_metrics[k] = ub
    if out.get("mean_err_8tick_fall") != "unknown":
        out["legacy_mean_err_definition"] = SHADOW_LEGACY_MEAN_ERR_DEFINITION

    sr_acc = f_acc.get("sustained_recovery_s", {})
    sr_kb = int(sr_acc.get("known_batches", 0))
    sr_ub = int(sr_acc.get("unknown_batches", 0))
    if sr_kb == 0 and (sr_ub > 0 or n_batches > 0):
        out["sustained_recovery_s_sum"] = "unknown"
        out["sustained_recovery_s_count"] = "unknown"
        out["sustained_recovery_s_mean"] = "unknown"
    else:
        sr_sum_val = float(sr_acc.get("sum", 0.0))
        sr_cnt_val = int(sr_acc.get("count", 0))
        out["sustained_recovery_s_sum"] = round(sr_sum_val, 6)
        out["sustained_recovery_s_count"] = sr_cnt_val
        out["sustained_recovery_s_mean"] = (
            round(sr_sum_val / float(sr_cnt_val), 6) if sr_cnt_val > 0 else None
        )
        if sr_ub > 0:
            unk_metrics["sustained_recovery_s"] = sr_ub

    out["failure_breakdown"] = {k: out[k] for k in _DYNAMIC_EVENT_FAILURE_KEYS}

    o_acc = f_acc.get("outcome_breakdown", {})
    o_kb = int(o_acc.get("known_batches", 0))
    o_ub = int(o_acc.get("unknown_batches", 0))
    if o_kb == 0 and (o_ub > 0 or n_batches > 0):
        out["outcome_breakdown"] = "unknown"
    else:
        o_sums = o_acc.get("sums", {})
        out["outcome_breakdown"] = {nm: int(o_sums.get(nm, 0)) for nm in _DYNAMIC_EVENT_OUTCOME_KEYS}
        if o_ub > 0:
            unk_metrics["outcome_breakdown"] = o_ub

    p_acc = f_acc.get("phase_counts", {})
    p_kb = int(p_acc.get("known_batches", 0))
    p_ub = int(p_acc.get("unknown_batches", 0))
    if p_kb == 0 and (p_ub > 0 or n_batches > 0):
        out["phase_counts"] = "unknown"
    else:
        p_sums = p_acc.get("sums", {})
        out["phase_counts"] = {nm: int(p_sums.get(nm, 0)) for nm in _DYNAMIC_EVENT_PHASE_NAMES}
        if p_ub > 0:
            unk_metrics["phase_counts"] = p_ub
    if unk_metrics:
        out["unknown_batches_by_metric"] = unk_metrics
    return out


def _serialize_fidelity_accum(f_acc: Mapping[str, Any], *, execution_fidelity: str) -> dict[str, Any]:
    return dict(execution_fidelity=str(execution_fidelity), **_serialize_event_accum_body(f_acc))


def _serialize_solver_accum(f_acc: Mapping[str, Any], *, plant_solver_fidelity: str) -> dict[str, Any]:
    return dict(plant_solver_fidelity=str(plant_solver_fidelity), **_serialize_event_accum_body(f_acc))


def _serialize_port_mode_accum(
    f_acc: Mapping[str, Any],
    *,
    port_execution_mode: str,
    attribution_scope: Optional[str] = None,
) -> dict[str, Any]:
    out = dict(
        port_execution_mode=str(port_execution_mode),
        ports_observed=int(f_acc.get("ports_observed", 0)),
        **_serialize_event_accum_body(f_acc),
    )
    if attribution_scope is not None:
        out["attribution_scope"] = str(attribution_scope)
    return out


def serialize_dynamic_event_coverage(totals: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize cumulative Stage-1 shadow dynamic event coverage for `coverage_ledger.json` (#558, #554)."""
    groups_raw = totals.get("groups", {})
    by_group_out: dict[str, Any] = {}
    top_by_solver: dict[str, dict[str, Any]] = {}
    top_by_port_mode: dict[str, dict[str, Any]] = {}
    top_bg_by_port_mode: dict[str, dict[str, Any]] = {}

    batches_by_solver = {
        str(k): int(v) for k, v in sorted((totals.get("batches_by_solver_fidelity") or {}).items())
    }
    batches_by_pm = {
        str(k): int(v) for k, v in sorted((totals.get("batches_by_port_execution_mode") or {}).items())
    }
    ports_by_pm = {
        str(k): int(v) for k, v in sorted((totals.get("ports_by_execution_mode") or {}).items())
    }

    for sfid, b_cnt in batches_by_solver.items():
        top_by_solver[sfid] = dict(
            plant_solver_fidelity=sfid,
            batches=b_cnt,
            by_mechanism_group={},
        )
    for pm_k, b_cnt in batches_by_pm.items():
        top_by_port_mode[pm_k] = dict(
            port_execution_mode=pm_k,
            batches=b_cnt,
            ports_observed=int(ports_by_pm.get(pm_k, 0)),
            by_mechanism_group={},
        )
        top_bg_by_port_mode[pm_k] = dict(
            port_execution_mode=pm_k,
            attribution_scope="plant_background",
            batches=b_cnt,
            ports_observed=int(ports_by_pm.get(pm_k, 0)),
            by_mechanism_group={},
        )

    for g_name in SHADOW_MECHANISM_GROUPS:
        g_acc = groups_raw.get(g_name, {}) if isinstance(groups_raw, Mapping) else {}
        f_map = g_acc.get("fidelities", {}) if isinstance(g_acc, Mapping) else {}
        s_map = g_acc.get("solver_fidelities", {}) if isinstance(g_acc, Mapping) else {}
        pm_map = g_acc.get("port_execution_modes", {}) if isinstance(g_acc, Mapping) else {}
        bg_pm_map = g_acc.get("plant_background_port_execution_modes", {}) if isinstance(g_acc, Mapping) else {}
        fids_seen = sorted(str(f) for f in f_map.keys())
        solvers_seen = sorted(str(s) for s in s_map.keys())
        pms_seen = sorted(str(p) for p in pm_map.keys())
        bg_pms_seen = sorted(str(p) for p in bg_pm_map.keys())
        if len(fids_seen) == 0:
            default_unk = g_name not in ("inner_loop_cap", "faults")
            is_faults = g_name == "faults"
            empty_g: dict[str, Any] = dict(
                execution_fidelity="unobserved",
                execution_fidelities_seen=[],
                by_execution_fidelity={},
                plant_solver_fidelity="unobserved",
                solver_fidelities_seen=[],
                by_solver_fidelity={},
                port_execution_modes_seen=[],
                by_port_execution_mode={},
                plant_background_by_port_execution_mode={},
                batches=0,
                generated=0,
                handover_alive=0,
                time_overlap=0,
                triggered=0,
                writable=0,
                entered_update=0,
                entered_update_during_event=0,
                observed_release=("unknown" if default_unk else 0),
                sustained_recovery=("unknown" if default_unk else 0),
                task_in_spec_recovery=("unknown" if default_unk else 0),
                reachable_ref_recovery=("unknown" if default_unk else 0),
                hard_bound_recovery=("unknown" if default_unk else 0),
                mean_err_8tick_fall=("unknown" if default_unk else 0),
                sustained_recovery_s_sum=("unknown" if default_unk else 0.0),
                sustained_recovery_s_count=("unknown" if default_unk else 0),
                sustained_recovery_s_mean=("unknown" if default_unk else None),
                relapse_count=("unknown" if default_unk else 0),
                held_at_horizon_end=("unknown" if default_unk else 0),
                terminated_trip=0,
                infeasible=0,
                numerical_fail=0,
                short_window_unobserved=("unknown" if default_unk else 0),
                fault_slots_scheduled=(0 if is_faults else "unknown"),
                fault_slots_triggered=(0 if is_faults else "unknown"),
                failure_breakdown=dict(
                    terminated_trip=0,
                    infeasible=0,
                    numerical_fail=0,
                    short_window_unobserved=("unknown" if default_unk else 0),
                ),
                outcome_breakdown=(
                    "unknown"
                    if default_unk
                    else {nm: 0 for nm in _DYNAMIC_EVENT_OUTCOME_KEYS}
                ),
                phase_counts=(
                    "unknown"
                    if default_unk
                    else {nm: 0 for nm in _DYNAMIC_EVENT_PHASE_NAMES}
                ),
            )
            if not default_unk:
                empty_g["legacy_mean_err_definition"] = SHADOW_LEGACY_MEAN_ERR_DEFINITION
            by_group_out[g_name] = empty_g
            continue

        by_fid_ser = {
            fid: _serialize_fidelity_accum(f_map[fid], execution_fidelity=fid)
            for fid in fids_seen
        }
        by_solver_ser = {
            sfid: _serialize_solver_accum(s_map[sfid], plant_solver_fidelity=sfid)
            for sfid in solvers_seen
        }
        is_episodic_grp = g_name in ("inner_loop_cap", "faults")
        by_pm_ser = {
            pm_k: _serialize_port_mode_accum(
                pm_map[pm_k],
                port_execution_mode=pm_k,
                attribution_scope=(
                    "sensor_cv_only"
                    if pm_k == "sensor_cv_only"
                    else ("affected_ports" if is_episodic_grp else "plant_regime")
                ),
            )
            for pm_k in pms_seen
        }
        bg_pm_ser = {
            pm_k: _serialize_port_mode_accum(
                bg_pm_map[pm_k],
                port_execution_mode=pm_k,
                attribution_scope="plant_background",
            )
            for pm_k in bg_pms_seen
        }
        for sfid, s_ser in by_solver_ser.items():
            top_by_solver.setdefault(
                sfid, dict(plant_solver_fidelity=sfid, batches=int(batches_by_solver.get(sfid, 0)), by_mechanism_group={})
            )["by_mechanism_group"][g_name] = s_ser
        for pm_k, pm_ser in by_pm_ser.items():
            if pm_k not in PORT_EXECUTION_MODES:
                continue
            top_by_port_mode.setdefault(
                pm_k,
                dict(
                    port_execution_mode=pm_k,
                    batches=int(batches_by_pm.get(pm_k, 0)),
                    ports_observed=int(ports_by_pm.get(pm_k, 0)),
                    by_mechanism_group={},
                ),
            )["by_mechanism_group"][g_name] = pm_ser
        for pm_k, bg_ser in bg_pm_ser.items():
            if pm_k not in PORT_EXECUTION_MODES:
                continue
            top_bg_by_port_mode.setdefault(
                pm_k,
                dict(
                    port_execution_mode=pm_k,
                    attribution_scope="plant_background",
                    batches=int(batches_by_pm.get(pm_k, 0)),
                    ports_observed=int(ports_by_pm.get(pm_k, 0)),
                    by_mechanism_group={},
                ),
            )["by_mechanism_group"][g_name] = bg_ser

        # Merge across fidelities for the group summary while keeping per-fidelity, per-solver, & per-port-mode breakdowns explicit.
        merged_acc = _blank_fidelity_accum()
        for fid in fids_seen:
            fa = f_map[fid]
            merged_acc["batches"] += int(fa.get("batches", 0))
            for k in _DYNAMIC_EVENT_SCALAR_KEYS:
                src_c = fa.get("counters", {}).get(k, {})
                dst_c = merged_acc["counters"][k]
                dst_c["sum"] += int(src_c.get("sum", 0))
                dst_c["known_batches"] += int(src_c.get("known_batches", 0))
                dst_c["unknown_batches"] += int(src_c.get("unknown_batches", 0))
            src_o = fa.get("outcome_breakdown", {})
            merged_acc["outcome_breakdown"]["known_batches"] += int(src_o.get("known_batches", 0))
            merged_acc["outcome_breakdown"]["unknown_batches"] += int(src_o.get("unknown_batches", 0))
            for nm in _DYNAMIC_EVENT_OUTCOME_KEYS:
                merged_acc["outcome_breakdown"]["sums"][nm] += int(src_o.get("sums", {}).get(nm, 0))
            src_sr = fa.get("sustained_recovery_s", {})
            merged_acc["sustained_recovery_s"]["sum"] += float(src_sr.get("sum", 0.0))
            merged_acc["sustained_recovery_s"]["count"] += int(src_sr.get("count", 0))
            merged_acc["sustained_recovery_s"]["known_batches"] += int(src_sr.get("known_batches", 0))
            merged_acc["sustained_recovery_s"]["unknown_batches"] += int(src_sr.get("unknown_batches", 0))
            src_p = fa.get("phase_counts", {})
            merged_acc["phase_counts"]["known_batches"] += int(src_p.get("known_batches", 0))
            merged_acc["phase_counts"]["unknown_batches"] += int(src_p.get("unknown_batches", 0))
            for nm in _DYNAMIC_EVENT_PHASE_NAMES:
                merged_acc["phase_counts"]["sums"][nm] += int(src_p.get("sums", {}).get(nm, 0))
        grp_fid = fids_seen[0] if len(fids_seen) == 1 else "mixed"
        grp_solver = (
            solvers_seen[0]
            if len(solvers_seen) == 1
            else ("mixed" if len(solvers_seen) > 1 else "unobserved")
        )
        grp_ser = _serialize_fidelity_accum(merged_acc, execution_fidelity=grp_fid)
        grp_ser["execution_fidelities_seen"] = fids_seen
        grp_ser["by_execution_fidelity"] = by_fid_ser
        grp_ser["plant_solver_fidelity"] = grp_solver
        grp_ser["solver_fidelities_seen"] = solvers_seen
        grp_ser["by_solver_fidelity"] = by_solver_ser
        grp_ser["port_execution_modes_seen"] = pms_seen
        grp_ser["by_port_execution_mode"] = by_pm_ser
        grp_ser["plant_background_by_port_execution_mode"] = bg_pm_ser
        by_group_out[g_name] = grp_ser

    return dict(
        schema="m4-dynamic-event-coverage/v1",
        stage="shadow_stage1",
        legacy_mean_err_definition=SHADOW_LEGACY_MEAN_ERR_DEFINITION,
        batches_observed=int(totals.get("batches_observed", 0)),
        batches_by_execution_fidelity={
            str(k): int(v)
            for k, v in sorted((totals.get("batches_by_execution_fidelity") or {}).items())
        },
        batches_by_solver_fidelity=batches_by_solver,
        batches_by_port_execution_mode=batches_by_pm,
        ports_by_execution_mode=ports_by_pm,
        by_solver_fidelity={k: top_by_solver[k] for k in sorted(top_by_solver)},
        by_port_execution_mode={k: top_by_port_mode[k] for k in sorted(top_by_port_mode)},
        plant_background_by_port_execution_mode={
            k: top_bg_by_port_mode[k] for k in sorted(top_bg_by_port_mode)
        },
        by_mechanism_group=by_group_out,
    )


def _build_checkpoint_obs_contract(cfg: M4Config) -> dict[str, Any]:
    """Build checkpoint `obs_contract` metadata via lazy import (zero conflict if module absent)."""
    try:
        from aio.m4.obs_contract import build_obs_contract  # type: ignore[import-not-found]

        raw: Any = None
        for call_fn in (
            lambda: build_obs_contract(cfg),
            lambda: build_obs_contract(cfg.to_dict()),
            lambda: build_obs_contract(),
        ):
            try:
                raw = call_fn()
                break
            except TypeError:
                continue
        if isinstance(raw, Mapping):
            return {str(k): v for k, v in raw.items()}
        if hasattr(raw, "to_dict") and callable(raw.to_dict):
            return {str(k): v for k, v in raw.to_dict().items()}
    except ImportError:
        pass
    return dict(
        schema="m4-obs-contract/v1-fallback",
        spec_dim=int(getattr(cfg, "spec_dim", 6)),
        window=int(getattr(cfg, "window", 0)),
        archive=int(getattr(cfg, "archive", 0)),
        work_order_input=bool(getattr(cfg, "work_order_input", False)),
        bound_active_input=bool(getattr(cfg, "bound_active_input", False)),
        rel_cv_encode=bool(getattr(cfg, "rel_cv_encode", False)),
    )


def audit_training_plan(
    a: argparse.Namespace,
    catalog_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Pre-train full-schedule plan audit (`1..iters`) enforcing zero leakage and catalog coverage (#552)."""
    active_mech = tuple(catalog_manifest["active_mech"])
    active_mech_set = set(active_mech)
    active_linear = tuple(catalog_manifest["active_linear_families"])

    verify_training_catalog_coverage(
        catalog_manifest,
        candidate_mech=active_mech,
        candidate_linear=active_linear,
        require_full_mech=(len(catalog_manifest.get("excluded_mech", ())) == 0),
        require_full_linear=(len(catalog_manifest.get("excluded_linear", ())) == 0),
        train_seed_min=M4_TRAIN_SEED_MIN,
        train_seed_max=M4_TRAIN_SEED_MAX,
    )

    prof_spec = profile_catalog_spec(a.mix_profile)
    pure_pb = bool(prof_spec.get("pure_processbatch", False))
    canonical_pb_families = ("hflash_linear", "hflash_mech", "hflash_comp")
    planned_by_family: dict[str, int] = {}
    planned_mech: dict[str, int] = {p: 0 for p in active_mech}
    planned_comp: dict[str, int] = {}
    iters_n = int(a.iters)
    for step_idx in range(1, iters_n + 1):
        desc, action_seed = sample_ticket(
            int(a.seed),
            step_idx,
            iters_n,
            shapes_mode=a.shapes,
            mix_profile=a.mix_profile,
            fixed=a.fixed,
        )
        env_seed = int(desc.get("seed", -1))
        if not (M4_TRAIN_SEED_MIN <= env_seed <= M4_TRAIN_SEED_MAX):
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION in pre-train plan at step {step_idx}: "
                f"env_seed={env_seed} outside [{M4_TRAIN_SEED_MIN}, {M4_TRAIN_SEED_MAX}]"
            )
        if not (M4_TRAIN_SEED_MIN <= int(action_seed) <= M4_TRAIN_SEED_MAX):
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION in pre-train plan at step {step_idx}: "
                f"action_seed={action_seed} outside [{M4_TRAIN_SEED_MIN}, {M4_TRAIN_SEED_MAX}]"
            )
        fam = str(desc.get("family", "unknown"))
        if pure_pb and (not a.fixed) and fam not in canonical_pb_families:
            raise ValueError(
                f"PURE-HFLASH VIOLATION in pre-train plan at step {step_idx}: "
                f"mix_profile={a.mix_profile!r} sampled non-ProcessBatch family={fam!r}"
            )
        planned_by_family[fam] = planned_by_family.get(fam, 0) + 1
        if fam == "hflash_mech":
            pname = str(desc.get("plant_name", ""))
            _assert_not_frozen_mech_token(pname)
            if pname not in active_mech_set:
                raise ValueError(
                    f"Pre-train plan violation at step {step_idx}: plant {pname!r} not in active_mech "
                    f"for mix_profile={a.mix_profile!r}"
                )
            planned_mech[pname] = planned_mech.get(pname, 0) + 1
        elif fam == "hflash_comp":
            cfam = str(desc.get("comp_family", ""))
            planned_comp[cfam] = planned_comp.get(cfam, 0) + 1
        elif fam == "hflash_linear":
            if not (HFLASH_LINEAR_TRAIN_SEED_MIN <= env_seed < HFLASH_LINEAR_TRAIN_SEED_MAX):
                raise ValueError(
                    f"ZERO-LEAKAGE VIOLATION in pre-train plan at step {step_idx}: "
                    f"linear seed={env_seed} outside [{HFLASH_LINEAR_TRAIN_SEED_MIN}, {HFLASH_LINEAR_TRAIN_SEED_MAX})"
                )

    if (not a.fixed) and a.shapes == "mixed" and iters_n >= 1000 and len(active_mech) > 0:
        missing_planned = sorted(p for p, cnt in planned_mech.items() if cnt <= 0)
        if missing_planned:
            raise ValueError(
                f"Pre-train plan audit failed for mix_profile={a.mix_profile!r} over {iters_n} steps: "
                f"active_mech plants never sampled: {missing_planned}"
            )
    if pure_pb and (not a.fixed) and a.shapes == "mixed" and iters_n >= 1000:
        from hflash.plants.compositional_mech import COMPOSITIONAL_MECH_FAMILIES
        missing_comp = sorted(f for f in COMPOSITIONAL_MECH_FAMILIES if planned_comp.get(f, 0) <= 0)
        if missing_comp:
            raise ValueError(
                f"Pre-train plan audit failed for {a.mix_profile!r}: compositional ProcessBatch families never sampled: {missing_comp}"
            )

    return dict(
        iters=iters_n,
        seed=int(a.seed),
        shapes=str(a.shapes),
        fixed=str(a.fixed),
        mix_profile=str(a.mix_profile),
        mix_profile_version=str(catalog_manifest["profile_version"]),
        pure_processbatch=pure_pb,
        catalog_manifest_sha256=str(catalog_manifest["catalog_manifest_sha256"]),
        planned_by_family=dict(sorted(planned_by_family.items())),
        planned_mech_covered=sum(1 for cnt in planned_mech.values() if cnt > 0),
        planned_mech_expected=len(active_mech),
        planned_mech_batches=dict(sorted(planned_mech.items())),
        planned_comp_batches=dict(sorted(planned_comp.items())),
    )


class _EnvPrefetcher:
    """Self-healing background CPU worker pool that pre-builds heavy `hflash_linear` / `hflash_mech` arenas.

    Training tickets are 100% deterministic from `(seed, step, iters, shapes, mix_profile, ...)`, so CPU
    workers build multi-second `hflash_linear` / `hflash_mech` warmups asynchronously while the GPU
    executes neural rollouts and backward passes, returning pure `BytesIO` payloads (zero `/dev/shm` FDs).
    Infrastructure crashes (`BrokenProcessPool` / `OSError`) transparently respawn the pool (bounded to
    3 recoveries), while genuine environment construction errors are never silently swallowed (#552).
    """

    def __init__(
        self,
        args: argparse.Namespace,
        cfg: M4Config,
        *,
        start: int,
        end: int,
        archive_k_choices: tuple[int, ...],
        max_workers: int,
        prefetch_count: int,
        catalog_manifest_sha256: str = "",
        mix_profile_version: str = "",
    ) -> None:
        self._args = args
        self._cfg = cfg
        self._cfg_dict = cfg.to_dict()
        self._end = int(end)
        self._archive_k_choices = tuple(archive_k_choices)
        self._max_workers = max(1, int(max_workers))
        self._prefetch_count = max(1, int(prefetch_count))
        self._catalog_manifest_sha256 = str(catalog_manifest_sha256)
        self._mix_profile_version = str(mix_profile_version)
        self._scan_cursor = int(start) + 1
        self._futures: dict[int, Future[tuple[str, str, bytes]]] = {}
        self._recoveries: int = 0
        self._disabled: bool = False
        self._executor: Optional[ProcessPoolExecutor] = self._make_executor()
        # Prime the prefetch queue immediately so step 1 never stalls synchronously.
        self._fill(int(start) + 1)

    def _make_executor(self) -> ProcessPoolExecutor:
        ctx = multiprocessing.get_context("spawn")
        kw: dict[str, Any] = dict(
            max_workers=self._max_workers,
            mp_context=ctx,
            initializer=_prefetch_worker_init,
        )
        if sys.version_info >= (3, 11):
            kw["max_tasks_per_child"] = 512
        return ProcessPoolExecutor(**kw)

    def _handle_pool_failure(self, exc: Exception, next_step: int) -> None:
        self._futures.clear()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._executor = None
        self._recoveries += 1
        if self._recoveries <= 3:
            print(
                f"[env-prefetch] worker pool error ({type(exc).__name__}); "
                f"respawning pool ({self._recoveries}/3) from step {next_step}",
                flush=True,
            )
            self._scan_cursor = int(next_step)
            try:
                self._executor = self._make_executor()
            except Exception as exc2:
                print(f"[env-prefetch] respawn failed ({exc2!r}); falling back to sync build", flush=True)
                self._disabled = True
        else:
            print(
                f"[env-prefetch] pool exceeded recovery budget ({type(exc).__name__}); "
                f"disabling async prefetch and continuing synchronously",
                flush=True,
            )
            self._disabled = True

    def _fill(self, from_step: int) -> None:
        if self._disabled or self._executor is None:
            return
        a = self._args
        scan_hi = min(self._end, max(int(from_step), self._scan_cursor) + max(32, self._prefetch_count * 10))
        j = max(int(from_step), self._scan_cursor)
        try:
            while j <= scan_hi and len(self._futures) < self._prefetch_count:
                desc, _ = sample_ticket(
                    int(a.seed),
                    j,
                    int(a.iters),
                    shapes_mode=a.shapes,
                    mix_profile=a.mix_profile,
                    fixed=a.fixed,
                )
                if desc.get("family") in PREFETCH_HEAVY_FAMILIES:
                    eff_batch, _ = effective_batch_micro(a, desc)
                    step_archive_k = _effective_archive_k(
                        int(a.seed), j, desc, self._cfg.archive, self._archive_k_choices
                    )
                    self._futures[j] = self._executor.submit(
                        _prefetch_build_env,
                        self._cfg_dict,
                        dict(desc),
                        int(eff_batch),
                        int(a.steps),
                        int(step_archive_k),
                        self._catalog_manifest_sha256,
                        self._mix_profile_version,
                    )
                j += 1
            if j > self._scan_cursor:
                self._scan_cursor = j
        except (BrokenProcessPool, OSError, RuntimeError) as exc:
            self._handle_pool_failure(exc, int(from_step))

    def get(
        self,
        step_idx: int,
        desc: dict[str, Any],
        eff_batch: int,
        step_archive_k: int,
        dev: str,
    ) -> Any:
        fut = self._futures.pop(int(step_idx), None)
        self._fill(int(step_idx) + 1)
        if fut is not None:
            try:
                worker_sha, worker_pver, raw = fut.result()
                if (
                    self._catalog_manifest_sha256
                    and worker_sha != self._catalog_manifest_sha256
                ) or (
                    self._mix_profile_version
                    and worker_pver != self._mix_profile_version
                ):
                    raise ValueError(
                        f"Prefetch worker manifest/profile mismatch: got ({worker_sha}, {worker_pver}), "
                        f"expected ({self._catalog_manifest_sha256}, {self._mix_profile_version})"
                    )
                env = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                if hasattr(env, "to"):
                    env = env.to(dev)
                return env
            except (BrokenProcessPool, OSError, EOFError) as exc:
                self._handle_pool_failure(exc, int(step_idx) + 1)
        return _build_env_with_archive(self._cfg, desc, int(eff_batch), int(self._args.steps), dev, int(step_archive_k))

    def close(self) -> None:
        self._futures.clear()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._executor = None


def _desc_dims(desc: Mapping[str, Any]) -> tuple[int, int, int]:
    """Infer `(C, M, N=C+M)` from a ticket descriptor returned by `sample_ticket`."""
    if "c" in desc and "m" in desc and desc["c"] is not None and desc["m"] is not None:
        c, m = int(desc["c"]), int(desc["m"])
        return c, m, c + m
    if "z" in desc and desc["z"] is not None:
        z = int(desc["z"])
        fam = str(desc.get("family", desc.get("kind", ""))).lower()
        if "header" in fam:
            c, m = 2 * z, 2 * z + 1
            return c, m, c + m
        c, m = 2 * z, 3 * z + 1
        return c, m, c + m
    return 1, 1, 2


def effective_batch_micro(args: argparse.Namespace, desc: Mapping[str, Any]) -> tuple[int, int]:
    """Deterministic memory-aware `(batch, micro)` scaling by total channel count `N = C + M`."""
    _, _, n_ch = _desc_dims(desc)
    b = int(args.batch)
    micro = int(args.micro)
    if args.batch_scale_large:
        max_b16 = int(getattr(args, "max_batch_16", 0))
        max_m16 = int(getattr(args, "max_micro_16", 0))
        z_val = desc.get("z")
        fam = str(desc.get("family", desc.get("kind", ""))).lower()
        is_mid_tier = (
            n_ch >= 16
            or (z_val is not None and int(z_val) >= 4)
            or ("hflash" in fam and ("c" not in desc or desc.get("c") is None))
        )
        if is_mid_tier:
            if max_b16 > 0:
                b = min(b, max_b16)
            if max_m16 > 0:
                micro = min(micro, max_m16)
        if n_ch >= 30:
            b = min(b, int(args.max_batch_24))
            micro = min(micro, int(args.max_micro_24))
        if n_ch >= 50:
            b = min(b, int(args.max_batch_48))
            micro = min(micro, int(args.max_micro_48))
        # Large-state ODE (`nx >= 40`: column=82, heater=70, multidelay_col=67, amm=60, rsr=46)
        # and stiff DAE (`ph`) mechanistic plants cap batch so CPU warmup never stalls while
        # preserving high GPU occupancy (`micro = min(b*groups, max_micro_16)`) on small-channel plants.
        if fam == "hflash_mech":
            pname = str(desc.get("plant_name", ""))
            groups_eff = max(1, int(getattr(args, "groups", 4)))
            if pname in ("amm", "heater"):
                b = min(b, min(32, int(args.max_batch_24)))
                m_cap = min(b * groups_eff, max_m16 if max_m16 > 0 else b * groups_eff)
                micro = min(micro, m_cap)
            elif HFLASH_TRAIN_MECH_NX.get(pname, 0) >= 40 or pname in HFLASH_TRAIN_MECH_DAE:
                b = min(b, int(args.max_batch_24))
                m_cap = min(b * groups_eff, max_m16 if max_m16 > 0 else b * groups_eff)
                micro = min(micro, m_cap)
    return max(1, b), max(1, micro)


def _roll_eval(
    net: DirectPolicy,
    cpu_mirror_box: list[Optional[DirectPolicy]],
    env: Any,
    steps: int,
    seed: int,
    amp: bool = False,
    baseline: Any = None,
    history: str = "truth",
) -> dict[str, Any]:
    """Run deterministic (`sigma=0`) rollout matching `env`'s actual tensor device seamlessly."""
    env_dev = env.hist.device
    net_dev = next(net.parameters()).device
    if env_dev == net_dev:
        actor = net
        use_amp = bool(amp and env_dev.type == "cuda")
    elif env_dev.type == "cpu":
        if cpu_mirror_box[0] is None:
            mirror = DirectPolicy(net.cfg).to("cpu").eval()
            mirror.load_state_dict(_cpu_state_dict(net))
            cpu_mirror_box[0] = mirror
        actor = cpu_mirror_box[0]
        use_amp = False
    else:
        raise RuntimeError(f"Unsupported eval device mismatch: env={env_dev}, net={net_dev}")
    return roll(actor, env, steps, 1, seed, 0.0, amp=use_amp, baseline=baseline, history=history)


def _summarize_digest(d: dict[str, torch.Tensor]) -> dict[str, float]:
    j = d["J"].numpy()
    n = len(j)
    tail_k = max(1, math.ceil(n * 0.10))
    j_sorted = sorted(float(x) for x in j)
    tail10 = sum(j_sorted[-tail_k:]) / tail_k
    out = dict(
        J=round(float(d["J"].mean().item()), 6),
        tail10=round(float(tail10), 6),
        trip=round(float(d["trip"].mean().item()), 6),
        travel=round(float(d["travel"].mean().item()), 6),
        in_band=round(float(d["in_band"].mean().item()), 6),
        iae=round(float(d["iae"].mean().item()), 6),
    )
    for k in ("max_viol", "max_viol_dur", "recovery_steps", "econ_cost"):
        if k in d:
            out[k] = round(float(d[k].mean().item()), 6)
    return out


DEV_SINGLE_NAMES: tuple[str, ...] = (
    "single",
    "slow",
    "long_deadtime",
    "inverse",
    "quiet",
    "boundary_quiet",
)
DEV_OOD_COMP_EXTRA_NAMES: tuple[str, ...] = (
    "hx_tree_5z_stress",
    "utility_tree_5z_stress",
    "quality_tree_5z_stress",
)
DEV_MIMO_NAMES: tuple[str, ...] = (
    "big_12x5",
    "mimo_24x10",
    "outage",
    "zoh_quant",
    "stiction",
)


@torch.no_grad()
def run_dev_val(
    net: DirectPolicy,
    cfg: M4Config,
    *,
    dev: str,
    eval_batch: int = 16,
    eval_steps: int = 96,
    amp: bool = False,
    ref_cache: Optional[dict[Any, dict[str, Any]]] = None,
    ledger_out_dir: Optional[Path] = None,
    checkpoint_ref: str = "",
    step: Optional[int] = None,
    include_hflash: bool = True,
) -> dict[str, Any]:
    """Run strictly held-out 6-pillar + zero-cheating Hflash ProcessBatch dev validation on `M4_DEV_SEED_BASE`."""
    was_training = net.training
    net.eval()
    cpu_mirror: list[Optional[DirectPolicy]] = [None]
    b = max(2, int(eval_batch))
    steps = max(8, int(eval_steps))
    t0 = time.perf_counter()
    all_dev_j: list[float] = []
    prog_obs: list[dict[str, Any]] = []

    def _record_digest_units(
        group: str,
        family: str,
        d_ep: Mapping[str, torch.Tensor],
        ep_raw: Mapping[str, Any],
        *,
        horizon_steps: int,
        permissions: Literal["public", "unpaired"] = "public",
        origin_prefix: Optional[str] = None,
        origin_ids: Optional[Sequence[str]] = None,
        variant_names: Optional[Sequence[str]] = None,
        unit_permissions: Optional[Sequence[Literal["public", "unpaired"]]] = None,
        is_quiet: bool = False,
    ) -> None:
        j_list = d_ep["J"].tolist()
        tr_list = d_ep["travel"].tolist()
        tp_list = d_ep["trip"].tolist()
        mv_list = d_ep["max_viol"].tolist()
        iae_list = d_ep["iae"].tolist()
        live_t = ep_raw.get("live")
        exec_list = (
            [int(x) for x in live_t.to(dtype=torch.long).sum(dim=1).tolist()]
            if isinstance(live_t, torch.Tensor)
            else [int(horizon_steps)] * len(j_list)
        )
        settled_steps = int(ep_raw["cost"].shape[1]) if isinstance(ep_raw.get("cost"), torch.Tensor) else int(horizon_steps)
        opref = origin_prefix or f"{group}:{family}"
        if origin_ids is not None and len(origin_ids) != len(j_list):
            raise ValueError(f"origin_ids length {len(origin_ids)} != batch size {len(j_list)}")
        if variant_names is not None and len(variant_names) != len(j_list):
            raise ValueError(f"variant_names length {len(variant_names)} != batch size {len(j_list)}")
        if unit_permissions is not None and len(unit_permissions) != len(j_list):
            raise ValueError(f"unit_permissions length {len(unit_permissions)} != batch size {len(j_list)}")
        for u_i in range(len(j_list)):
            prog_obs.append(
                dict(
                    unit_id=f"{group}:{family}:u{u_i}",
                    group=group,
                    family=family,
                    origin_id=str(origin_ids[u_i]) if origin_ids is not None else f"{opref}:u{u_i}",
                    variant_name=str(variant_names[u_i]) if variant_names is not None else "",
                    horizon=int(horizon_steps),
                    executed_steps=int(exec_list[u_i]),
                    settled_steps=int(settled_steps),
                    permissions=unit_permissions[u_i] if unit_permissions is not None else permissions,
                    cost=float(j_list[u_i]),
                    travel=float(tr_list[u_i]),
                    drift=float(iae_list[u_i]),
                    tripped=bool(tp_list[u_i] > 0.5),
                    hard_violation=bool(mv_list[u_i] > 1e-6),
                    is_quiet=bool(is_quiet),
                )
            )

    try:
        # 1) Pillar 1: dev_single (ordinary, slow, long_deadtime, inverse, quiet, boundary_quiet)
        single_cases: dict[str, dict[str, float]] = {}
        quiet_j_vals: list[float] = []
        for idx, cname in enumerate(DEV_SINGLE_NAMES):
            case = DEV_CASE_MAP[cname]
            env = make_eval_env(cfg, case, b=b, steps=steps, seed=case.seed, device=dev)
            ep = _roll_eval(net, cpu_mirror, env, steps, 9001 + idx, amp=amp)
            d_ep = digest(ep)
            all_dev_j.extend(float(v) for v in d_ep["J"].tolist())
            st = _summarize_digest(d_ep)
            single_cases[cname] = st
            is_q = "quiet" in cname
            _record_digest_units(
                "single",
                cname,
                d_ep,
                ep,
                horizon_steps=steps,
                permissions="unpaired" if getattr(case, "prior", "full") == "none" else "public",
                is_quiet=is_q,
            )
            if is_q:
                quiet_j_vals.append(st["J"])
            del ep, env

        j_single = sum(v["J"] for v in single_cases.values()) / len(single_cases)
        trip_single = sum(v["trip"] for v in single_cases.values()) / len(single_cases)
        j_single_quiet = sum(quiet_j_vals) / len(quiet_j_vals) if quiet_j_vals else j_single

        # Stationary dev reference baselines (cached once per shape/steps for zero steady-state overhead)
        cache_key = (cfg.window, cfg.archive, b, steps)
        if ref_cache is not None and cache_key in ref_cache:
            ref_vals = ref_cache[cache_key]
        else:
            pi_js: list[float] = []
            hold_quiet_js: list[float] = []
            base_costs: dict[str, float] = {}
            for idx, cname in enumerate(DEV_SINGLE_NAMES):
                case = DEV_CASE_MAP[cname]
                env_pi = make_eval_env(cfg, case, b=b, steps=steps, seed=case.seed, device=dev)
                ep_pi = _roll_eval(net, cpu_mirror, env_pi, steps, 9001 + idx, amp=False, baseline=BumplessPI(0.42, 0.09))
                d_pi = digest(ep_pi)
                pi_js.append(float(d_pi["J"].mean().item()))
                for u_i, jv in enumerate(d_pi["J"].tolist()):
                    base_costs[f"single:{cname}:u{u_i}"] = float(jv)
                del ep_pi, env_pi
                if "quiet" in cname:
                    env_h = make_eval_env(cfg, case, b=b, steps=steps, seed=case.seed, device=dev)
                    ep_h = _roll_eval(net, cpu_mirror, env_h, steps, 9001 + idx, amp=False, baseline=hold_policy)
                    hold_quiet_js.append(float(digest(ep_h)["J"].mean().item()))
                    del ep_h, env_h

            # Equal-information stationary baselines for pair/ood_comp/ood_tanks/mimo (#543 read-only ruler)
            n_pairs_r = max(2, b // 2)
            pair_steps_r = min(steps, 40)
            wheres_r = ("recent", "archive") if cfg.archive > 0 else ("recent",)
            for task_r in ("sign", "delay"):
                for where_r in wheres_r:
                    cname_r = f"pair_{task_r}_{where_r}"
                    case_r = DEV_CASE_MAP[cname_r]
                    env_r = PairRig(
                        cfg,
                        n=n_pairs_r,
                        steps=pair_steps_r,
                        seed=case_r.seed,
                        task=task_r,
                        where=where_r,
                        view="right",
                        device=dev,
                        lag_pair=case_r.lag_pair,
                    )
                    ep_r = _roll_eval(net, cpu_mirror, env_r, pair_steps_r, case_r.seed + 1, amp=False, baseline=hold_policy)
                    for u_i, jv in enumerate(digest(ep_r)["J"].tolist()):
                        base_costs[f"pair_{task_r}:{where_r}:u{u_i}"] = float(jv)
                    del ep_r, env_r

            b_therm_r = min(b, 16)
            comp_list_r = ["thermal_tree_5z_stress"] + [
                cn for cn in DEV_OOD_COMP_EXTRA_NAMES if cn in DEV_CASE_MAP
            ]
            for c_i, cname_r in enumerate(comp_list_r):
                case_r = DEV_CASE_MAP[cname_r]
                b_c = min(b, 8) if case_r.c + case_r.m >= 30 else b_therm_r
                env_r = make_eval_env(cfg, case_r, b=b_c, steps=steps, seed=case_r.seed, device=dev)
                ep_r = _roll_eval(net, cpu_mirror, env_r, steps, 9401 + c_i, amp=False, baseline=BumplessPI(0.42, 0.09))
                for u_i, jv in enumerate(digest(ep_r)["J"].tolist()):
                    base_costs[f"ood_comp:{cname_r}:u{u_i}"] = float(jv)
                del ep_r, env_r

            for t_i, (tname_r, cname_r) in enumerate((("direct", "transfer_direct"), ("inner", "transfer_inner"))):
                case_r = DEV_CASE_MAP[cname_r]
                env_r = make_eval_env(cfg, case_r, b=b, steps=steps, seed=case_r.seed, device=dev)
                ep_r = _roll_eval(net, cpu_mirror, env_r, steps, 9501 + t_i, amp=False, baseline=BumplessPI(0.42, 0.09))
                for u_i, jv in enumerate(digest(ep_r)["J"].tolist()):
                    base_costs[f"ood_tanks:{tname_r}:u{u_i}"] = float(jv)
                del ep_r, env_r

            for m_i, cname_r in enumerate(DEV_MIMO_NAMES):
                case_r = DEV_CASE_MAP[cname_r]
                b_c = min(b, 8) if case_r.c + case_r.m >= 30 else b
                env_r = make_eval_env(cfg, case_r, b=b_c, steps=steps, seed=case_r.seed, device=dev)
                ep_r = _roll_eval(net, cpu_mirror, env_r, steps, 9601 + m_i, amp=False, baseline=BumplessPI(0.42, 0.09))
                for u_i, jv in enumerate(digest(ep_r)["J"].tolist()):
                    base_costs[f"mimo:{cname_r}:u{u_i}"] = float(jv)
                del ep_r, env_r

            ref_vals = dict(
                j_single_pi=sum(pi_js) / len(pi_js),
                j_single_quiet_hold=(sum(hold_quiet_js) / len(hold_quiet_js)) if hold_quiet_js else 0.0,
                progress_base_costs=base_costs,
            )
            if ref_cache is not None:
                ref_cache[cache_key] = ref_vals

        dev_single = dict(
            J=round(j_single, 6),
            trip=round(trip_single, 6),
            j_quiet=round(j_single_quiet, 6),
            j_pi_ref=round(ref_vals["j_single_pi"], 6),
            cases=single_cases,
        )

        # 2 & 3) Pillars 2 & 3: dev_pair_sign & dev_pair_delay (recent & archive)
        n_pairs = max(2, b // 2)
        pair_steps = min(steps, 40)
        wheres = ("recent", "archive") if cfg.archive > 0 else ("recent",)

        def _eval_pair(task: str) -> dict[str, Any]:
            per_where: dict[str, dict[str, float]] = {}
            for where in wheres:
                cname = f"pair_{task}_{where}"
                case = DEV_CASE_MAP[cname]
                views_j: dict[str, float] = {}
                right_dir = 0.0
                right_travel = 0.0
                for view in ("right", "flat"):
                    env = PairRig(
                        cfg,
                        n=n_pairs,
                        steps=pair_steps,
                        seed=case.seed,
                        task=task,
                        where=where,
                        view=view,
                        device=dev,
                        lag_pair=case.lag_pair,
                    )
                    ep = _roll_eval(net, cpu_mirror, env, pair_steps, case.seed + 1, amp=amp)
                    d = digest(ep)
                    views_j[view] = float(d["J"].mean().item())
                    if view == "right":
                        action0 = ep["cmd"][:, 0, 0]
                        correct = (action0 * env.target[:, 0] * env.sign) > 0
                        right_dir = float(correct.float().mean().item())
                        right_travel = float(d["travel"].mean().item())
                        # Use generator-emitted physical parent IDs, variant names & actual prior visibility (#547):
                        # twins (2k, 2k+1) within one PairRig share parent_id; recent vs archive use independent seeds.
                        _record_digest_units(
                            f"pair_{task}",
                            where,
                            d,
                            ep,
                            horizon_steps=pair_steps,
                            origin_ids=env.parent_ids,
                            variant_names=env.variant_names,
                            unit_permissions=env.unit_permissions,
                        )
                    del ep, env
                per_where[where] = dict(
                    J_right=round(views_j["right"], 6),
                    J_flat=round(views_j["flat"], 6),
                    J_right_minus_flat=round(views_j["right"] - views_j["flat"], 6),
                    right_direction=round(right_dir, 6),
                    travel=round(right_travel, 6),
                )
            mean_j_right = sum(v["J_right"] for v in per_where.values()) / len(per_where)
            mean_delta = sum(v["J_right_minus_flat"] for v in per_where.values()) / len(per_where)
            mean_dir = sum(v["right_direction"] for v in per_where.values()) / len(per_where)
            return dict(
                J_right=round(mean_j_right, 6),
                J_right_minus_flat=round(mean_delta, 6),
                right_direction=round(mean_dir, 6),
                sources=per_where,
            )

        dev_pair_sign = _eval_pair("sign")
        dev_pair_delay = _eval_pair("delay")

        # 4) Pillar 4: dev_ood_thermal + optional v4.2 OOD compositional tree cases
        b_therm = min(b, 16)
        case_th = DEV_CASE_MAP["thermal_tree_5z_stress"]
        env_th = make_eval_env(cfg, case_th, b=b_therm, steps=steps, seed=case_th.seed, device=dev)
        ep_th = _roll_eval(net, cpu_mirror, env_th, steps, 9401, amp=amp)
        d_th = digest(ep_th)
        all_dev_j.extend(float(v) for v in d_th["J"].tolist())
        _record_digest_units(
            "ood_comp",
            "thermal_tree_5z_stress",
            d_th,
            ep_th,
            horizon_steps=steps,
            permissions="unpaired" if getattr(case_th, "prior", "full") == "none" else "public",
        )
        dev_ood_thermal = _summarize_digest(d_th)
        del ep_th, env_th

        comp_cases: dict[str, dict[str, float]] = {"thermal_tree_5z_stress": dev_ood_thermal}
        extra_comp_names = [cname for cname in DEV_OOD_COMP_EXTRA_NAMES if cname in DEV_CASE_MAP]
        for c_idx, cname in enumerate(extra_comp_names):
            case_c = DEV_CASE_MAP[cname]
            b_comp = min(b, 8) if case_c.c + case_c.m >= 30 else b_therm
            env_c = make_eval_env(cfg, case_c, b=b_comp, steps=steps, seed=case_c.seed, device=dev)
            ep_c = _roll_eval(net, cpu_mirror, env_c, steps, 9402 + c_idx, amp=amp)
            d_c = digest(ep_c)
            all_dev_j.extend(float(v) for v in d_c["J"].tolist())
            _record_digest_units(
                "ood_comp",
                cname,
                d_c,
                ep_c,
                horizon_steps=steps,
                permissions="unpaired" if getattr(case_c, "prior", "full") == "none" else "public",
            )
            comp_cases[cname] = _summarize_digest(d_c)
            del ep_c, env_c

        j_ood_comp = sum(v["J"] for v in comp_cases.values()) / len(comp_cases)
        trip_ood_comp = sum(v["trip"] for v in comp_cases.values()) / len(comp_cases)
        dev_ood_comp = dict(
            J=round(j_ood_comp, 6),
            trip=round(trip_ood_comp, 6),
            cases=comp_cases,
        )

        # 5) Pillar 5: dev_ood_tanks (IndependentTanks direct + inner)
        tanks_cases: dict[str, dict[str, float]] = {}
        for t_idx, (tname, cname) in enumerate((("direct", "transfer_direct"), ("inner", "transfer_inner"))):
            case_tk = DEV_CASE_MAP[cname]
            env_tk = make_eval_env(cfg, case_tk, b=b, steps=steps, seed=case_tk.seed, device=dev)
            ep_tk = _roll_eval(net, cpu_mirror, env_tk, steps, 9501 + t_idx, amp=amp)
            d_tk = digest(ep_tk)
            all_dev_j.extend(float(v) for v in d_tk["J"].tolist())
            _record_digest_units(
                "ood_tanks",
                tname,
                d_tk,
                ep_tk,
                horizon_steps=steps,
                permissions="unpaired" if getattr(case_tk, "prior", "full") == "none" else "public",
            )
            tanks_cases[tname] = _summarize_digest(d_tk)
            del ep_tk, env_tk
        dev_ood_tanks = dict(
            J=round(sum(v["J"] for v in tanks_cases.values()) / len(tanks_cases), 6),
            trip=round(sum(v["trip"] for v in tanks_cases.values()) / len(tanks_cases), 6),
            cases=tanks_cases,
        )

        # 6) Pillar 6: dev_mimo (12x5, 24x10, outage, zoh_quant, stiction)
        mimo_cases: dict[str, dict[str, float]] = {}
        for idx, cname in enumerate(DEV_MIMO_NAMES):
            case_m = DEV_CASE_MAP[cname]
            b_case = min(b, 8) if case_m.c + case_m.m >= 30 else b
            env_m = make_eval_env(cfg, case_m, b=b_case, steps=steps, seed=case_m.seed, device=dev)
            ep_m = _roll_eval(net, cpu_mirror, env_m, steps, 9601 + idx, amp=amp)
            d_m = digest(ep_m)
            all_dev_j.extend(float(v) for v in d_m["J"].tolist())
            _record_digest_units(
                "mimo",
                cname,
                d_m,
                ep_m,
                horizon_steps=steps,
                permissions="unpaired" if getattr(case_m, "prior", "full") == "none" else "public",
            )
            mimo_cases[cname] = _summarize_digest(d_m)
            del ep_m, env_m
        j_mimo = sum(v["J"] for v in mimo_cases.values()) / len(mimo_cases)
        trip_mimo = sum(v["trip"] for v in mimo_cases.values()) / len(mimo_cases)
        dev_mimo = dict(
            J=round(j_mimo, 6),
            trip=round(trip_mimo, 6),
            cases=mimo_cases,
        )

        # Frozen-dev CVaR 90th-percentile threshold (independent held-out dev episodes only)
        if all_dev_j:
            dev_j_sorted = sorted(all_dev_j)
            q90_idx = min(len(dev_j_sorted) - 1, max(0, math.ceil(0.90 * len(dev_j_sorted)) - 1))
            dev_cvar_q = float(dev_j_sorted[q90_idx])
        else:
            dev_cvar_q = 0.0

        # Composite dev selection objective (lower is better; stationary across steps)
        trips = [trip_single, trip_ood_comp, dev_ood_tanks["trip"], trip_mimo]
        mean_trip = sum(trips) / len(trips)
        max_trip = max(trips)

        # Explicit 5% single-loop non-regression gate vs stationary PI and quiet-hold references
        single_nonreg_pen = 3.0 * max(0.0, j_single - 1.05 * ref_vals["j_single_pi"]) + 2.0 * max(
            0.0, j_single_quiet - max(0.02, 1.05 * ref_vals["j_single_quiet_hold"])
        )
        pair_sign_term = (
            dev_pair_sign["J_right"]
            + max(0.0, 0.90 - dev_pair_sign["right_direction"])
            + max(0.0, dev_pair_sign["J_right_minus_flat"])
        )
        pair_delay_term = dev_pair_delay["J_right"] + max(0.0, dev_pair_delay["J_right_minus_flat"])

        dev_score = (
            0.25 * j_single
            + 0.25 * j_mimo
            + 0.20 * j_ood_comp
            + 0.15 * dev_ood_tanks["J"]
            + 0.075 * pair_sign_term
            + 0.075 * pair_delay_term
            + 2.5 * mean_trip
            + 2.5 * max_trip
            + single_nonreg_pen
        )

        # 7) Zero-cheating Hflash ProcessBatch Dev-Val Pillar (strictly M4_DEV_SEED_BASE, ZERO frozen eval seeds/plants!)
        dev_hflash: Optional[dict[str, Any]] = None
        dev_hflash_score: Optional[float] = None
        dev_combined_score: Optional[float] = None
        if include_hflash:
            # Each dev_hflash entry carries an explicit `generalization_axis` (#558) so in-dist
            # checks, scale/param shifts, blind-prior linear control, and true non-isomorphic
            # structural topology shifts (`5-zone branched tree`, NEVER 4-zone tree isomorphic to line!)
            # are never conflated.
            hf_specs: list[tuple[str, str, Callable[[], Any]]] = [
                (
                    "hf_unpaired_12x5",
                    "linear_blind",
                    lambda: HflashLinearArena(
                        cfg,
                        b=min(b, 12),
                        dims=(12, 5),
                        seed=M4_DEV_SEED_BASE + 710_101,
                        device=dev,
                        steps=steps,
                        prior="none",
                        history="cold_start",
                        archive_k=0,
                        allow_eval_seed=True,
                    ),
                ),
                (
                    "hf_scale_24x10",
                    "scale_shift",
                    lambda: HflashLinearArena(
                        cfg,
                        b=min(b, 8),
                        dims=(24, 10),
                        seed=M4_DEV_SEED_BASE + 710_102,
                        device=dev,
                        steps=steps,
                        prior="full",
                        history="cold_start",
                        archive_k=0,
                        allow_eval_seed=True,
                    ),
                ),
            ]
            if not (b <= 2 and dev == "cpu"):
                hf_specs.append(
                    (
                        "hf_scale_48x20",
                        "scale_shift",
                        lambda: HflashLinearArena(
                            cfg,
                            b=min(b, 6),
                            dims=(48, 20),
                            seed=M4_DEV_SEED_BASE + 710_103,
                            device=dev,
                            steps=steps,
                            prior="full",
                            history="cold_start",
                            archive_k=0,
                            allow_eval_seed=True,
                        ),
                    )
                )
            hf_specs.extend(
                [
                    (
                        "hf_fault_12x5",
                        "param_shift",
                        lambda: HflashLinearArena(
                            cfg,
                            b=min(b, 10),
                            dims=(12, 5),
                            seed=M4_DEV_SEED_BASE + 710_104,
                            device=dev,
                            steps=steps,
                            family="multi_fault_stress",
                            faults=0.85,
                            prior="full",
                            history="cold_start",
                            archive_k=0,
                            allow_eval_seed=True,
                        ),
                    ),
                    (
                        "hf_comp_tree_5z",
                        "structural_topology_shift",
                        lambda: HflashCompositionalArena(
                            cfg,
                            b=min(b, 6),
                            comp_family="thermal",
                            n_zones=5,
                            topology="tree",
                            seed=M4_DEV_SEED_BASE + 710_105,
                            device=dev,
                            steps=steps,
                            prior="full",
                            history="cold_start",
                            archive_k=0,
                        ),
                    ),
                    (
                        "hf_mech_drift_cstr",
                        "in_dist_mech",
                        lambda: HflashPretrainArena(
                            cfg,
                            b=min(b, 8),
                            plant_name="exothermic_cstr_direct",
                            seed=M4_DEV_SEED_BASE + 710_106,
                            device=dev,
                            steps=steps,
                            prior="full",
                            history="cold_start",
                            archive_k=0,
                            industrial_drift=True,
                        ),
                    ),
                    (
                        "hf_mech_drift_dc6z",
                        "in_dist_mech",
                        lambda: HflashPretrainArena(
                            cfg,
                            b=min(b, 6),
                            plant_name="district_cooling_6z",
                            seed=M4_DEV_SEED_BASE + 710_107,
                            device=dev,
                            steps=steps,
                            prior="full",
                            history="cold_start",
                            archive_k=0,
                            industrial_drift=True,
                        ),
                    ),
                ]
            )
            hf_hold_map: dict[str, float] = dict(ref_vals.get("hflash_hold_j") or {})
            hf_cases: dict[str, dict[str, Any]] = {}
            hf_norm_js: list[float] = []
            hf_trips: list[float] = []
            hf_hold_updated = False
            for h_idx, (hname, h_axis, h_build) in enumerate(hf_specs):
                if hname not in hf_hold_map:
                    env_hh = h_build()
                    ep_hh = _roll_eval(net, cpu_mirror, env_hh, steps, 9801 + h_idx, amp=False, baseline=hold_policy)
                    hf_hold_map[hname] = float(digest(ep_hh)["J"].mean().item())
                    hf_hold_updated = True
                    del ep_hh, env_hh
                env_hf = h_build()
                ep_hf = _roll_eval(net, cpu_mirror, env_hf, steps, 9801 + h_idx, amp=amp)
                d_hf = digest(ep_hf)
                st_hf: dict[str, Any] = dict(_summarize_digest(d_hf))
                h_ref = max(0.05, float(hf_hold_map[hname]))
                norm_j = float(st_hf["J"]) / h_ref
                st_hf["j_hold_ref"] = round(float(hf_hold_map[hname]), 6)
                st_hf["norm_J"] = round(norm_j, 6)
                st_hf["generalization_axis"] = h_axis
                hf_cases[hname] = st_hf
                hf_norm_js.append(norm_j)
                hf_trips.append(float(st_hf["trip"]))
                del ep_hf, env_hf
            if hf_hold_updated:
                ref_vals["hflash_hold_j"] = hf_hold_map
            hf_mean_norm_j = sum(hf_norm_js) / len(hf_norm_js)
            hf_mean_trip = sum(hf_trips) / len(hf_trips)
            hf_max_trip = max(hf_trips)
            dev_hflash_score = hf_mean_norm_j + 2.5 * hf_mean_trip + 2.5 * hf_max_trip
            dev_combined_score = 0.5 * dev_score + 0.5 * dev_hflash_score
            dev_hflash = dict(
                score=round(float(dev_hflash_score), 6),
                mean_norm_J=round(float(hf_mean_norm_j), 6),
                mean_trip=round(float(hf_mean_trip), 6),
                max_trip=round(float(hf_max_trip), 6),
                generalization_axes={hname: str(hf_cases[hname]["generalization_axis"]) for hname in hf_cases},
                cases=hf_cases,
            )

        # Read-only side-by-side fixed-baseline log-ratio progress ruler (#543, #545; does NOT alter dev_score selection)
        dev_progress: Optional[dict[str, Any]] = None
        dev_progress_ledger: Optional[dict[str, Any]] = None
        base_costs_map = ref_vals.get("progress_base_costs")
        if isinstance(base_costs_map, Mapping) and prog_obs:
            from hflash.bench.progress import (
                ProgressBaselineSpec,
                ProgressObservation,
                ProgressUnitSpec,
                build_progress_ledger,
                save_progress_ledger,
                score_progress_run,
            )

            _DEV_GROUP_WEIGHTS = {
                "single": 0.25,
                "mimo": 0.25,
                "ood_comp": 0.20,
                "ood_tanks": 0.15,
                "pair_sign": 0.075,
                "pair_delay": 0.075,
            }
            p_units: list[ProgressUnitSpec] = []
            p_obs_objs: list[ProgressObservation] = []
            missing_baseline_units: list[str] = []
            for rec in prog_obs:
                uid = rec["unit_id"]
                has_base = uid in base_costs_map and base_costs_map[uid] is not None and math.isfinite(float(base_costs_map[uid]))
                if not has_base:
                    missing_baseline_units.append(uid)
                    # Never fabricate baseline from candidate cost (#545): record sentinel unit & omit observation so complete=False!
                    p_units.append(
                        ProgressUnitSpec(
                            unit_id=uid,
                            group=rec["group"],
                            family=rec["family"],
                            origin_id=rec["origin_id"],
                            base_cost=0.0,
                            epsilon=1e-3,
                            permissions=rec["permissions"],
                            is_quiet=bool(rec["is_quiet"]),
                            horizon=int(rec["horizon"]),
                            variant_name=str(rec.get("variant_name", "")),
                        )
                    )
                    continue
                bcost = float(base_costs_map[uid])
                p_units.append(
                    ProgressUnitSpec(
                        unit_id=uid,
                        group=rec["group"],
                        family=rec["family"],
                        origin_id=rec["origin_id"],
                        base_cost=max(0.0, bcost),
                        epsilon=1e-3,
                        permissions=rec["permissions"],
                        is_quiet=bool(rec["is_quiet"]),
                        horizon=int(rec["horizon"]),
                        variant_name=str(rec.get("variant_name", "")),
                    )
                )
                p_obs_objs.append(
                    ProgressObservation(
                        unit_id=uid,
                        cost=rec["cost"],
                        travel=rec["travel"],
                        drift=rec["drift"],
                        tripped=rec["tripped"],
                        hard_violation=rec["hard_violation"],
                        executed_steps=int(rec["executed_steps"]),
                        settled_steps=int(rec["settled_steps"]),
                    )
                )

            task_identity_payload = {
                "panel": "m4_dev_val",
                "origin_scheme": "generator_parent_v1",
                "window": int(cfg.window),
                "archive": int(cfg.archive),
                "eval_batch": int(b),
                "eval_steps": int(steps),
                "pair_steps": int(pair_steps),
                "units": [
                    (u.unit_id, u.origin_id, u.variant_name, int(u.horizon), u.permissions)
                    for u in p_units
                ],
            }
            dev_task_sha = hashlib.sha256(
                json.dumps(task_identity_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            p_spec = ProgressBaselineSpec(
                name="m4_dev_val",
                version=f"v3-b{b}-s{steps}-ps{pair_steps}",
                baseline_controller="BumplessPI(0.42,0.09)_and_Hold(pair_tasks)",
                baseline_permissions="public",
                units=tuple(p_units),
                group_weights=_DEV_GROUP_WEIGHTS,
                task_sha256=dev_task_sha,
                cost_version="m4_dev_digest/v1",
                epsilon_source="fixed_1e-3_sensor_and_resolution_floor",
            )
            full_rep = score_progress_run(
                p_spec,
                p_obs_objs,
                candidate_name=checkpoint_ref or (f"step_{step:06d}" if step is not None else "m4_dev"),
                n_bootstrap=500,
                require_settled_steps=True,
            )
            if missing_baseline_units:
                full_rep["complete"] = False
                full_rep["full_score"] = None
                full_rep["eligibility"]["eligible"] = False
                full_rep["eligibility"]["complete"] = False
                full_rep["eligibility"]["missing_baseline_units"] = missing_baseline_units

            dev_progress_ledger = build_progress_ledger(
                p_spec,
                full_rep,
                checkpoint_ref=checkpoint_ref,
                step=step,
            )
            ledger_rel: Optional[str] = None
            if ledger_out_dir is not None:
                fname = f"step_{int(step):06d}.json" if step is not None else "eval_latest.json"
                save_progress_ledger(Path(ledger_out_dir) / fname, dev_progress_ledger)
                ledger_rel = f"{Path(ledger_out_dir).name}/{fname}"

            dev_progress = {
                "schema": full_rep["schema"],
                "contract_sha256": full_rep["contract_sha256"],
                "task_sha256": full_rep["task_sha256"],
                "ledger_file": ledger_rel,
                "full_score": full_rep["full_score"],
                "ci95": full_rep["ci95"],
                "worst10_progress": full_rep["worst10_progress"],
                "mean_raw_cost": full_rep["mean_raw_cost"],
                "mean_realized_travel": full_rep["mean_realized_travel"],
                "group_scores": full_rep["group_scores"],
                "quiet_slice": {
                    k: v for k, v in (full_rep.get("quiet_slice") or {}).items() if k != "units"
                } if full_rep.get("quiet_slice") else None,
                "eligibility": {
                    "eligible": full_rep["eligibility"]["eligible"],
                    "complete": full_rep["eligibility"]["complete"],
                    "settlement_verified": full_rep["eligibility"]["settlement_verified"],
                    "n_disqualifying_events": full_rep["eligibility"]["n_disqualifying_events"],
                    "missing_baseline_units": missing_baseline_units,
                },
            }

        out_summary: dict[str, Any] = dict(
            dev_score=round(float(dev_score), 6),
            dev_cvar_q=round(float(dev_cvar_q), 6),
            mean_trip=round(float(mean_trip), 6),
            max_trip=round(float(max_trip), 6),
            single_nonreg_pen=round(float(single_nonreg_pen), 6),
            eval_s=round(time.perf_counter() - t0, 3),
            dev_single=dev_single,
            dev_pair_sign=dev_pair_sign,
            dev_pair_delay=dev_pair_delay,
            dev_ood_thermal=dev_ood_thermal,
            dev_ood_tanks=dev_ood_tanks,
            dev_mimo=dev_mimo,
        )
        if dev_hflash is not None and dev_hflash_score is not None and dev_combined_score is not None:
            out_summary["dev_hflash_score"] = round(float(dev_hflash_score), 6)
            out_summary["dev_combined_score"] = round(float(dev_combined_score), 6)
            out_summary["dev_hflash"] = dev_hflash
        if dev_progress is not None:
            out_summary["dev_progress"] = dev_progress
        if dev_progress_ledger is not None:
            out_summary["dev_progress_ledger"] = dev_progress_ledger
        if extra_comp_names:
            out_summary["dev_ood_comp"] = dev_ood_comp
        return out_summary
    finally:
        if was_training:
            net.train()


def recompute_m4_dev_v2_ledger(
    ledger: Mapping[str, Any],
    *,
    n_bootstrap: int = 500,
    bootstrap_seed: int = 202612,
) -> dict[str, Any]:
    """Offline zero-rerun remap of confirmed `m4_dev_val` `v2-*` ledgers to true PairRig parent origins (#547).

    Refuses unknown generator versions so ledgers with unverified sampling rules stay untouched.
    """
    from hflash.bench.progress import ProgressBaselineSpec, remap_progress_ledger_origins

    spec = ProgressBaselineSpec.from_dict(ledger["spec"])
    if spec.name != "m4_dev_val" or not spec.version.startswith("v2-"):
        raise ValueError(
            f"recompute_m4_dev_v2_ledger only accepts confirmed 'm4_dev_val' v2-* ledgers, "
            f"got name={spec.name!r}, version={spec.version!r}"
        )

    origin_map: dict[str, str] = {}
    permissions_map: dict[str, Literal["public", "unpaired"]] = {}
    variant_name_map: dict[str, str] = {}
    for u in spec.units:
        if u.group in ("pair_sign", "pair_delay"):
            task = u.group.split("_", 1)[1]
            cname = f"pair_{task}_{u.family}"
            if cname not in DEV_CASE_MAP:
                raise ValueError(f"Unknown DEV pair case {cname!r} in v2 ledger unit {u.unit_id!r}")
            case = DEV_CASE_MAP[cname]
            try:
                idx = int(u.unit_id.rsplit("u", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Unexpected unit_id format {u.unit_id!r} in v2 ledger") from exc
            origin_map[u.unit_id] = f"{u.group}:{u.family}:s{int(case.seed)}:p{idx // 2}"
            if task == "sign":
                permissions_map[u.unit_id] = "unpaired"
                variant_name_map[u.unit_id] = "pos" if idx % 2 == 0 else "neg"
            else:
                permissions_map[u.unit_id] = "public"
                l0, l1 = case.lag_pair
                variant_name_map[u.unit_id] = f"lag{l0}" if idx % 2 == 0 else f"lag{l1}"

    new_version = "v3" + spec.version[2:] + "-remapped"
    return remap_progress_ledger_origins(
        ledger,
        origin_map,
        new_spec_version=new_version,
        permissions_map=permissions_map,
        variant_name_map=variant_name_map,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m aio.m4.train",
        description="AIO M.4 pure on-policy RLOO trainer (Colab G4 & local GPU ready).",
    )
    p.add_argument("--out", "--run", dest="out", type=str, default="runs/m4", help="Output directory.")
    p.add_argument("--size", choices=list(SIZES), default="small")
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--refresh", type=int, default=8)
    p.add_argument("--fast", type=int, default=5)
    p.add_argument("--deadband", type=float, default=0.10)
    p.add_argument(
        "--archive",
        "--archive-k",
        dest="archive",
        type=int,
        default=1,
        help="Archive chunk count K (0, 1, 2, 4).",
    )
    p.add_argument(
        "--archive-k-choices",
        type=str,
        default="",
        help="Optional comma-separated archive chunk counts e.g. '1,2,4' randomized deterministically per step.",
    )
    p.add_argument(
        "--r-dim",
        type=int,
        default=0,
        help="Optional edge/readout latent width r (0 => auto min(128, d)).",
    )
    p.add_argument(
        "--grad-ckpt",
        action="store_true",
        help="Enable activation checkpointing on Temporal/Spatial blocks and edge MLP.",
    )
    p.add_argument(
        "--dv-fast-path",
        action="store_true",
        help="Enable narrow per-tick read-only DV feedforward fast path in DirectPolicy (#453).",
    )
    p.add_argument(
        "--archive-order",
        choices=("none", "last", "age_gate", "age_scan"),
        default="none",
        help="Multi-chunk archive ordering/recency aggregation mode (#472; default 'none' preserves v4.3).",
    )
    p.add_argument(
        "--cross-loop",
        choices=("none", "context_hop", "act_hop"),
        default="none",
        help="Sparse-graph 2-hop cross-loop coordination mode (#477; default 'none' preserves v4.3).",
    )
    p.add_argument(
        "--work-order-input",
        action="store_true",
        help="Enable dedicated column 6 (F_SPEC_V2=7) work-order strict_band input separate from price (#486).",
    )
    p.add_argument(
        "--bound-active-input",
        action="store_true",
        help="Enable dedicated columns 7-8 (F_SPEC_V3=9) explicit cv_lo_active/cv_hi_active one-sided zone inputs (#508).",
    )
    p.add_argument(
        "--rel-cv-encode",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable shift/scale-relative CV encoding inside DirectPolicy (default: False).",
    )
    p.add_argument(
        "--cv-scale-aug",
        action="store_true",
        help="Enable input-only per-unit, per-CV log-uniform coordinate reparameterization during RL training (#490).",
    )
    p.add_argument(
        "--cv-scale-aug-min",
        type=float,
        default=0.25,
        help="Lower bound for --cv-scale-aug log-uniform CV coordinate scale factor (> 0).",
    )
    p.add_argument(
        "--cv-scale-aug-max",
        type=float,
        default=4.0,
        help="Upper bound for --cv-scale-aug log-uniform CV coordinate scale factor (>= min).",
    )
    p.add_argument(
        "--priority-conflict-mix",
        action="store_true",
        help="Enable stratified anti-shortcut tick-0 priority-conflict handover mix on ThermalNetwork (requires --work-order-input, #494).",
    )

    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=128)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--seed", type=int, default=871)

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.17)
    p.add_argument("--warmup-frac", type=float, default=0.035)
    p.add_argument("--weight-decay", type=float, default=0.006)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.30)
    p.add_argument("--sigma-end", type=float, default=0.14)
    p.add_argument("--noise-hold", type=int, default=1)
    p.add_argument(
        "--noise-hold-choices",
        type=str,
        default="",
        help="Optional comma-separated coherent noise_hold choices e.g. '1,2,4' sampled per step.",
    )
    p.add_argument(
        "--cvar-coef",
        type=float,
        default=0.0,
        help="Optional frozen-dev CVaR tail penalty weight (0.0 disables).",
    )
    p.add_argument(
        "--objective-mode",
        choices=OBJECTIVE_MODES,
        default="scalar",
        help="Training objective (#437): 'scalar' (default), 'constrained' (separate LOO event constraint), or 'bounded_lex' (bounded operating cost + separate failure tier).",
    )
    p.add_argument(
        "--event-lambda",
        type=float,
        default=4.0,
        help="Initial per-family dual multiplier for --objective-mode constrained (>= 0).",
    )
    p.add_argument(
        "--event-lambda-lr",
        type=float,
        default=2.0,
        help="Projected dual-ascent step size for per-family event_lambda (0.0 keeps lambda fixed).",
    )
    p.add_argument(
        "--event-lambda-max",
        type=float,
        default=40.0,
        help="Upper bound for per-family dual multiplier in --objective-mode constrained.",
    )
    p.add_argument(
        "--risk-budget",
        type=float,
        default=-1.0,
        help="Optional uniform unplanned-event risk budget in [0,1]; <0 uses pre-specified per-family budgets.",
    )
    p.add_argument(
        "--bounded-bmax",
        type=float,
        default=2.0,
        help="Operating cost upper asymptote B for --objective-mode bounded_lex (> 0).",
    )
    p.add_argument(
        "--failure-tier",
        type=float,
        default=-1.0,
        help="Separate failure tier multiplier for --objective-mode bounded_lex (<0 defaults to --bounded-bmax).",
    )
    p.add_argument(
        "--quiet-hours",
        type=str,
        default="",
        help="Optional CST (UTC+8) quiet window e.g. '00:00-10:30' to checkpoint & sleep at 0%% GPU.",
    )

    p.add_argument("--mix-profile", type=str, default="v4_balanced")
    p.add_argument("--shapes", type=str, default="mixed")
    p.add_argument("--fixed", type=str, default="", help="Optional fixed physical shape e.g. 12x5")
    p.add_argument(
        "--shared",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use single-VJP shared-archive policy gradient (default: True).",
    )

    p.add_argument(
        "--batch-scale-large",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deterministic per-shape batch/micro cap for large plants (N>=16, 24x10, 48x20).",
    )
    p.add_argument("--max-batch-16", type=int, default=0)
    p.add_argument("--max-micro-16", type=int, default=0)
    p.add_argument("--max-batch-24", type=int, default=24)
    p.add_argument("--max-batch-48", type=int, default=16)
    p.add_argument("--max-micro-24", type=int, default=64)
    p.add_argument("--max-micro-48", type=int, default=32)

    p.add_argument("--save", type=int, default=100)
    p.add_argument("--log", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=200, help="Run independent 6-pillar dev-val every N steps (0=off).")
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=0, help="0 => min(steps, 96)")
    p.add_argument("--stop-after", type=int, default=0, help="Optional early stop step for staged/resume testing.")

    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--env-workers",
        type=int,
        default=0,
        help="Background CPU multiprocessing workers prefetching heavy Hflash arenas (0=sync; use 6-8 on multi-core G4).",
    )
    p.add_argument(
        "--env-prefetch",
        type=int,
        default=12,
        help="Number of upcoming training steps to scan/prefetch when --env-workers > 0.",
    )
    p.add_argument("--compile", action="store_true", help="Compile segment replay (best for fixed shapes).")
    p.add_argument("--fp32", action="store_true", help="Disable CUDA BF16 autocast.")
    p.add_argument("--resume", action="store_true", help="Resume from last.pt if present; else start cleanly at step 0.")
    p.add_argument("--strict-hw-key", action="store_true", help="Reject resume if GPU/driver/source hash changed.")
    p.add_argument("--init", type=str, default="", help="Optional warm-start actor checkpoint for a fresh run.")
    p.add_argument("--sizes-only", action="store_true", help="Print parameter counts & model names for all tiers and exit.")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def train(a: argparse.Namespace) -> dict[str, Any]:
    """Run AIO M.4 pure on-policy RLOO training and return final summary metadata."""
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))

    if int(a.r_dim) < 0:
        raise ValueError(f"--r-dim must be >= 0 (0=auto), got {a.r_dim}")
    r_dim: Optional[int] = None if int(a.r_dim) == 0 else int(a.r_dim)

    _cfg_has_rce = "rel_cv_encode" in inspect.signature(M4Config).parameters
    _rce_kw: dict[str, Any] = (
        dict(rel_cv_encode=bool(getattr(a, "rel_cv_encode", False)))
        if (_cfg_has_rce or bool(getattr(a, "rel_cv_encode", False)))
        else {}
    )

    if a.sizes_only:
        table = {}
        for k in SIZES:
            c = M4Config(
                size=k,
                window=a.window,
                patch=a.patch,
                refresh=a.refresh,
                fast=a.fast,
                deadband=a.deadband,
                archive=a.archive,
                r_dim=r_dim,
                grad_ckpt=bool(a.grad_ckpt),
                dv_fast_path=bool(a.dv_fast_path),
                archive_order=str(a.archive_order),
                cross_loop=str(a.cross_loop),
                work_order_input=bool(a.work_order_input),
                bound_active_input=bool(a.bound_active_input),
                **_rce_kw,
            )
            table[k] = dict(params=model_size(c), name=model_name(c), effective_r=c.effective_r)
        print(json.dumps(table, indent=2), flush=True)
        return table

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    gpu = dev == "cuda"
    if gpu and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but no CUDA device is available")

    archive_k_choices = _parse_int_choices(a.archive_k_choices, min_val=0, name="--archive-k-choices")
    noise_hold_choices = _parse_int_choices(a.noise_hold_choices, min_val=1, name="--noise-hold-choices")
    quiet_spec = str(a.quiet_hours).strip()
    if quiet_spec:
        _parse_quiet_spec(quiet_spec)
    cvar_coef = float(a.cvar_coef)
    if not math.isfinite(cvar_coef) or cvar_coef < 0.0:
        raise ValueError(f"--cvar-coef must be finite and >= 0.0, got {a.cvar_coef!r}")
    obj_mode = str(getattr(a, "objective_mode", "scalar"))
    if obj_mode not in OBJECTIVE_MODES:
        raise ValueError(f"--objective-mode must be one of {OBJECTIVE_MODES}, got {obj_mode!r}")
    event_lambda_init = float(getattr(a, "event_lambda", 4.0))
    event_lambda_lr = float(getattr(a, "event_lambda_lr", 2.0))
    event_lambda_max = float(getattr(a, "event_lambda_max", 40.0))
    if (
        not math.isfinite(event_lambda_init)
        or event_lambda_init < 0.0
        or not math.isfinite(event_lambda_lr)
        or event_lambda_lr < 0.0
        or not math.isfinite(event_lambda_max)
        or event_lambda_max < 0.0
    ):
        raise ValueError("Invalid event-lambda hyperparameters (must be finite and >= 0)")
    raw_rb = float(getattr(a, "risk_budget", -1.0))
    risk_budget_override: Optional[float] = None if raw_rb < 0.0 else raw_rb
    if risk_budget_override is not None and (not math.isfinite(risk_budget_override) or risk_budget_override > 1.0):
        raise ValueError(f"--risk-budget must be < 0 (per-family default) or in [0, 1], got {raw_rb!r}")
    bounded_bmax = float(getattr(a, "bounded_bmax", 2.0))
    if not math.isfinite(bounded_bmax) or bounded_bmax <= 0.0:
        raise ValueError(f"--bounded-bmax must be finite and > 0, got {bounded_bmax!r}")
    raw_ft = float(getattr(a, "failure_tier", -1.0))
    failure_tier_eff: Optional[float] = None if raw_ft < 0.0 else raw_ft
    if failure_tier_eff is not None and (not math.isfinite(failure_tier_eff) or failure_tier_eff < 0.0):
        raise ValueError(f"--failure-tier must be < 0 (auto=bmax) or finite >= 0, got {raw_ft!r}")

    if (
        a.steps % a.refresh != 0
        or a.groups < 2
        or a.noise_hold < 1
        or min(a.iters, a.steps, a.batch, a.micro, a.log, a.save) <= 0
        or a.sigma <= 0.0
        or a.sigma_end <= 0.0
    ):
        raise ValueError("Require positive counts, groups>=2, noise_hold>=1, sigma>0, steps divisible by refresh")

    cfg = M4Config(
        size=a.size,
        window=a.window,
        patch=a.patch,
        refresh=a.refresh,
        fast=a.fast,
        deadband=a.deadband,
        archive=a.archive,
        r_dim=r_dim,
        grad_ckpt=bool(a.grad_ckpt),
        dv_fast_path=bool(a.dv_fast_path),
        archive_order=str(a.archive_order),
        cross_loop=str(a.cross_loop),
        work_order_input=bool(a.work_order_input),
        bound_active_input=bool(a.bound_active_input),
        **_rce_kw,
    )
    mname = model_name(cfg)
    n_params = model_size(cfg)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / "last.pt"
    best_path = out / "best.pt"
    best_hflash_path = out / "best_hflash.pt"
    actor_path = out / "actor.pt"
    metrics_path = out / "metrics.jsonl"
    eval_hist_path = out / "eval_history.jsonl"
    recipe_path = out / "recipe.json"
    wall_path = out / "wall.jsonl"

    torch.manual_seed(int(a.seed))
    net = DirectPolicy(cfg).to(dev)
    if a.init and not (a.resume and last_path.is_file()):
        init_net = load_m4_actor(a.init, device=dev)
        init_arch = replace(
            init_net.cfg,
            grad_ckpt=False,
            archive=cfg.archive,
            r_dim=init_net.cfg.effective_r,
        )
        cur_arch = replace(cfg, grad_ckpt=False, r_dim=cfg.effective_r)
        if init_arch != cur_arch:
            raise ValueError(f"--init config mismatch: {init_net.cfg} vs {cfg}")
        net.load_state_dict(init_net.state_dict(), strict=True)
        del init_net

    amp = bool(gpu and (not a.fp32) and torch.cuda.is_bf16_supported())
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=float(a.lr),
        weight_decay=float(a.weight_decay),
        betas=(0.9, 0.98),
        fused=gpu,
    )

    prof_spec = profile_catalog_spec(a.mix_profile)
    catalog_manifest = build_hflash_catalog_manifest(
        mix_profile=prof_spec["mix_profile"],
        profile_version=prof_spec["profile_version"],
        excluded_mech=prof_spec["excluded_mech"],
        excluded_linear=prof_spec["excluded_linear"],
        exclusion_reason=prof_spec["exclusion_reason"],
    )
    catalog_manifest_sha256 = str(catalog_manifest["catalog_manifest_sha256"])
    mix_profile_version = str(catalog_manifest["profile_version"])
    plan_audit = audit_training_plan(a, catalog_manifest)

    meta = device_info(dev)
    non_recipe_keys = {
        "out",
        "resume",
        "sizes_only",
        "log",
        "save",
        "stop_after",
        "device",
        "threads",
        "env_workers",
        "env_prefetch",
        "compile",
        "strict_hw_key",
        "grad_ckpt",
        "quiet_hours",
    }
    spec = {k: v for k, v in vars(a).items() if k not in non_recipe_keys}
    spec["mix_profile_version"] = mix_profile_version
    spec["catalog_manifest_sha256"] = catalog_manifest_sha256
    if not bool(getattr(a, "rel_cv_encode", False)):
        spec.pop("rel_cv_encode", None)
    if not bool(getattr(a, "cv_scale_aug", False)):
        for _k in ("cv_scale_aug", "cv_scale_aug_min", "cv_scale_aug_max"):
            spec.pop(_k, None)
    if not bool(getattr(a, "priority_conflict_mix", False)):
        spec.pop("priority_conflict_mix", None)
    elif not bool(a.work_order_input):
        raise ValueError("--priority-conflict-mix requires --work-order-input (#494)")
    recipe_cfg_dict = _arch_cfg(cfg).to_dict()
    recipe_key = hashlib.sha256(
        json.dumps([recipe_cfg_dict, spec], sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    key = hashlib.sha256(
        json.dumps([recipe_cfg_dict, spec, meta], sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()

    start = 0
    best_dev: Optional[float] = None
    best_step = 0
    best_hflash: Optional[float] = None
    best_hflash_step = 0
    cvar_q: Optional[float] = None
    dual_lambdas: dict[str, float] = {}
    family_totals: dict[str, dict[str, float]] = {}
    coverage_totals: dict[str, dict[str, float]] = {}
    dynamic_event_totals: dict[str, Any] = _blank_dynamic_event_totals()
    wiring_coverage_ledger: WiringCoverageLedger = WiringCoverageLedger()
    effective_control_steps_total: int = 0
    gpu_wall_s_prior: float = 0.0
    obs_contract_meta: dict[str, Any] = _build_checkpoint_obs_contract(cfg)
    last_saved_step = -1

    if a.resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=True)
        ck_cfg = M4Config.from_dict(ck["config"])
        if _arch_cfg(ck_cfg) != _arch_cfg(cfg):
            raise ValueError(f"Resume config mismatch: checkpoint={ck_cfg} vs current={cfg}")
        ck_rkey = ck.get("recipe_key")
        if ck_rkey is not None and ck_rkey != recipe_key:
            raise ValueError("Resume recipe mismatch (seed/iters/schedule/hyperparams changed); start a separate --out")
        if ck.get("key") != key:
            if a.strict_hw_key:
                raise ValueError("Resume hardware/source key mismatch under --strict-hw-key")
            old_meta = ck.get("meta") if isinstance(ck.get("meta"), dict) else {}
            diffs = {
                k: (old_meta.get(k), meta.get(k))
                for k in sorted(set(old_meta) | set(meta))
                if k != "iter" and old_meta.get(k) != meta.get(k)
            }
            print(f"[resume] Hardware/source metadata changed (allowed on Colab rollover): {diffs}", flush=True)
        net.load_state_dict(ck["policy"], strict=True)
        opt.load_state_dict(ck["opt"])
        for pg in opt.param_groups:
            if "fused" in pg:
                pg["fused"] = gpu
        start = int(ck["step"])
        last_saved_step = start
        raw_best = ck.get("best_dev")
        best_dev = float(raw_best) if raw_best is not None and math.isfinite(float(raw_best)) else None
        best_step = int(ck.get("best_step", 0))
        raw_bhf = ck.get("best_hflash")
        best_hflash = float(raw_bhf) if raw_bhf is not None and math.isfinite(float(raw_bhf)) else None
        best_hflash_step = int(ck.get("best_hflash_step", 0))
        raw_cvar_q = ck.get("cvar_q")
        cvar_q = float(raw_cvar_q) if raw_cvar_q is not None and math.isfinite(float(raw_cvar_q)) else None
        raw_dual = ck.get("dual_lambdas")
        if isinstance(raw_dual, dict):
            dual_lambdas = {str(k): float(v) for k, v in raw_dual.items()}
        raw_fam = ck.get("family_totals")
        if isinstance(raw_fam, dict):
            family_totals = {str(k): {str(sk): float(sv) for sk, sv in v.items()} for k, v in raw_fam.items() if isinstance(v, dict)}
        raw_cov = ck.get("coverage_totals")
        if isinstance(raw_cov, dict):
            coverage_totals = {str(k): {str(sk): float(sv) for sk, sv in v.items()} for k, v in raw_cov.items() if isinstance(v, dict)}
        raw_dyn = ck.get("dynamic_event_totals")
        if isinstance(raw_dyn, dict) and isinstance(raw_dyn.get("groups"), dict):
            dynamic_event_totals = raw_dyn
        raw_wcl = ck.get("wiring_coverage_ledger")
        if isinstance(raw_wcl, Mapping):
            wiring_coverage_ledger = WiringCoverageLedger.from_state_dict(raw_wcl)
        effective_control_steps_total = int(ck.get("effective_control_steps_total", 0))
        gpu_wall_s_prior = float(ck.get("gpu_wall_s_total", 0.0))
        _truncate_jsonl(metrics_path, start)
        _truncate_jsonl(eval_hist_path, start)
        del ck
    elif (not a.resume) and (last_path.exists() or metrics_path.exists()):
        raise FileExistsError(f"Run directory {out} already exists; choose a new --out or pass --resume")
    else:
        # Fresh start (either without --resume, or --resume on VM #1 before any last.pt exists)
        write_text_atomic(
            recipe_path,
            json.dumps(
                dict(
                    model_name=mname,
                    params=n_params,
                    config=cfg.to_dict(),
                    args=spec,
                    meta=meta,
                    mix_profile_version=mix_profile_version,
                    catalog_manifest_sha256=catalog_manifest_sha256,
                    catalog_manifest=dict(
                        manifest_version=catalog_manifest["manifest_version"],
                        mix_profile=catalog_manifest["mix_profile"],
                        profile_version=catalog_manifest["profile_version"],
                        active_mech=catalog_manifest["active_mech"],
                        excluded_mech=catalog_manifest["excluded_mech"],
                        active_linear_families=catalog_manifest["active_linear_families"],
                        excluded_linear=catalog_manifest["excluded_linear"],
                        exclusion_reason=catalog_manifest["exclusion_reason"],
                        mech_dev_in_dist=catalog_manifest["mech_dev_in_dist"],
                        mech_dev_in_dist_note=catalog_manifest["mech_dev_in_dist_note"],
                        frozen_eval_heldout_14=catalog_manifest["frozen_eval_heldout_14"],
                        frozen_eval_industrial_6=catalog_manifest["frozen_eval_industrial_6"],
                        catalog_manifest_sha256=catalog_manifest_sha256,
                    ),
                    plan_audit=plan_audit,
                    recipe_key=recipe_key,
                    key=key,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n",
        )

    header = dict(
        **meta,
        model_name=mname,
        params=n_params,
        effective_r=cfg.effective_r,
        grad_ckpt=cfg.grad_ckpt,
        bf16_used=amp,
        shared=bool(a.shared),
        objective_mode=obj_mode,
        event_lambda=event_lambda_init if obj_mode == "constrained" else 0.0,
        bounded_bmax=bounded_bmax if obj_mode == "bounded_lex" else None,
        failure_tier=(bounded_bmax if failure_tier_eff is None else failure_tier_eff) if obj_mode == "bounded_lex" else None,
        cvar_coef=cvar_coef,
        quiet_hours=quiet_spec,
        mix_profile=str(a.mix_profile),
        mix_profile_version=mix_profile_version,
        catalog_manifest_sha256=catalog_manifest_sha256,
        env_workers=int(getattr(a, "env_workers", 0)),
        env_prefetch=int(getattr(a, "env_prefetch", 0)),
        start=start,
        best_dev=best_dev,
    )
    print(json.dumps(header, allow_nan=False), flush=True)

    fn = None
    if a.compile:
        dyn = not bool(a.fixed)
        if a.shared and (cfg.archive > 0 or any(k > 0 for k in archive_k_choices)):
            fn = torch.compile(segment, dynamic=dyn)
        else:
            fn = torch.compile(net, dynamic=dyn)

    end = a.iters if a.stop_after <= 0 else min(int(a.stop_after), int(a.iters))
    if end <= start:
        return dict(
            step=start,
            best_dev=best_dev,
            best_step=best_step,
            model_name=mname,
            out=str(out),
            effective_control_steps=int(effective_control_steps_total),
            gpu_wall_s=round(float(gpu_wall_s_prior), 6),
        )

    eval_steps = int(a.eval_steps) if int(a.eval_steps) > 0 else min(int(a.steps), 96)
    dev_ref_cache: dict[Any, dict[str, float]] = {}

    def _current_gpu_wall_s() -> float:
        return float(gpu_wall_s_prior) + max(0.0, time.perf_counter() - t0)

    def _write_coverage_ledger(step_idx: int) -> None:
        exp_mech = list(catalog_manifest["active_mech"])
        exp_lin = list(catalog_manifest["active_linear_families"])
        seen_mech_upd = [
            p for p in exp_mech if coverage_totals.get(f"mech:{p}", {}).get("updated_steps", 0.0) > 0.0
        ]
        seen_lin_upd = [
            f for f in exp_lin if coverage_totals.get(f"linear:{f}", {}).get("updated_steps", 0.0) > 0.0
        ]
        payload = dict(
            schema="m4-coverage-ledger/v1",
            coverage_authority="wiring_coverage",
            step=int(step_idx),
            iters=int(a.iters),
            mix_profile=str(a.mix_profile),
            mix_profile_version=mix_profile_version,
            catalog_manifest_sha256=catalog_manifest_sha256,
            excluded_mech=list(catalog_manifest["excluded_mech"]),
            excluded_linear=list(catalog_manifest["excluded_linear"]),
            exclusion_reason=str(catalog_manifest["exclusion_reason"]),
            effective_control_steps=int(effective_control_steps_total),
            gpu_wall_s=round(_current_gpu_wall_s(), 6),
            mech_coverage=dict(
                expected=len(exp_mech),
                updated=len(seen_mech_upd),
                missing_updated=sorted(set(exp_mech) - set(seen_mech_upd)),
            ),
            linear_coverage=dict(
                expected=len(exp_lin),
                updated=len(seen_lin_upd),
                missing_updated=[f for f in exp_lin if f not in set(seen_lin_upd)],
            ),
            totals_by_identity={
                k: {sk: round(float(sv), 6) for sk, sv in v.items()}
                for k, v in sorted(coverage_totals.items())
            },
            wiring_coverage=wiring_coverage_ledger.to_dict(),
            legacy_dynamic_event_coverage_note=(
                "Legacy unit-level shadow dynamic_event_coverage retained unchanged for backward "
                "compatibility; authoritative per-channel/per-instance factual ledger is `wiring_coverage`."
            ),
            dynamic_event_coverage=serialize_dynamic_event_coverage(dynamic_event_totals),
        )
        write_text_atomic(out / "coverage_ledger.json", json.dumps(payload, indent=2, allow_nan=False) + "\n")

    def _save_checkpoint(step_idx: int) -> None:
        nonlocal last_saved_step
        cpu_policy = _cpu_state_dict(net)
        actor_state = dict(
            policy=cpu_policy,
            step=step_idx,
            config=cfg.to_dict(),
            obs_contract=obs_contract_meta,
            model_name=mname,
            key=key,
            recipe_key=recipe_key,
            mix_profile_version=mix_profile_version,
            catalog_manifest_sha256=catalog_manifest_sha256,
        )
        last_state = dict(
            **actor_state,
            opt=opt.state_dict(),
            best_dev=best_dev,
            best_step=best_step,
            best_hflash=best_hflash,
            best_hflash_step=best_hflash_step,
            cvar_q=cvar_q,
            dual_lambdas=dict(sorted(dual_lambdas.items())),
            family_totals={k: dict(v) for k, v in sorted(family_totals.items())},
            coverage_totals={k: dict(v) for k, v in sorted(coverage_totals.items())},
            dynamic_event_totals=dynamic_event_totals,
            wiring_coverage_ledger=wiring_coverage_ledger.state_dict(),
            effective_control_steps_total=int(effective_control_steps_total),
            gpu_wall_s_total=float(_current_gpu_wall_s()),
            meta=dict(meta, iter=step_idx),
            resume_state=dict(
                iter=step_idx,
                consumed_ticket=step_idx,
                train_recipe_sha256=recipe_key,
                catalog_manifest_sha256=catalog_manifest_sha256,
                mix_profile_version=mix_profile_version,
                replay_sha256="",
                factory_cfg_sha256="",
                branch_id=f"m4_seed{a.seed}",
            ),
        )
        save_atomic(actor_path, actor_state)
        save_atomic(last_path, last_state)
        _write_coverage_ledger(step_idx)
        last_saved_step = step_idx

    if gpu:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    live_total = 0
    step_fn = shared_update if a.shared else update
    env_workers = max(0, int(getattr(a, "env_workers", 0)))
    env_prefetch = max(1, int(getattr(a, "env_prefetch", 8)))
    prefetcher: Optional[_EnvPrefetcher] = (
        _EnvPrefetcher(
            a,
            cfg,
            start=start,
            end=end,
            archive_k_choices=archive_k_choices,
            max_workers=env_workers,
            prefetch_count=env_prefetch,
            catalog_manifest_sha256=catalog_manifest_sha256,
            mix_profile_version=mix_profile_version,
        )
        if env_workers > 0
        else None
    )

    try:
      for i in range(start + 1, end + 1):
        if quiet_spec:
            now_cst = _now_cst()
            now_hm = (now_cst.hour, now_cst.minute)
            if _in_quiet_window(now_hm, quiet_spec):
                save_step = i - 1
                if (not last_path.is_file()) or save_step != last_saved_step:
                    _save_checkpoint(save_step)
                gc.collect()
                if gpu:
                    torch.cuda.empty_cache()
                until_str = _quiet_window_end_label(now_hm, quiet_spec)
                print(
                    f"[quiet-hours] {now_cst.strftime('%H:%M')} CST inside {quiet_spec}; "
                    f"sleeping until {until_str} CST (0% GPU)",
                    flush=True,
                )
                while True:
                    time.sleep(60.0)
                    now_cst = _now_cst()
                    if not _in_quiet_window((now_cst.hour, now_cst.minute), quiet_spec):
                        break
                print(
                    f"[quiet-hours] {now_cst.strftime('%H:%M')} CST window ended; resuming at step {i}",
                    flush=True,
                )

        desc, noise_id = sample_ticket(
            int(a.seed),
            i,
            int(a.iters),
            shapes_mode=a.shapes,
            mix_profile=a.mix_profile,
            fixed=a.fixed,
        )
        p = i / float(a.iters)
        warmup = max(8.0, float(a.warmup_frac) * float(a.iters))
        lr = (
            float(a.lr)
            * min(1.0, i / warmup)
            * (float(a.lr_min_ratio) + (1.0 - float(a.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * p)))
        )
        sigma = float(a.sigma) + (float(a.sigma_end) - float(a.sigma)) * p
        for pg in opt.param_groups:
            pg["lr"] = lr

        eff_batch, eff_micro = effective_batch_micro(a, desc)
        step_archive_k = _effective_archive_k(int(a.seed), i, desc, cfg.archive, archive_k_choices)
        step_noise_hold = _select_noise_hold(int(a.seed), i, desc, int(a.noise_hold), noise_hold_choices)
        if bool(getattr(a, "priority_conflict_mix", False)) and desc.get("family") == "thermal":
            desc = dict(desc, priority_conflict_mix=True)
        try:
            if prefetcher is not None:
                env = prefetcher.get(i, desc, eff_batch, step_archive_k, dev)
            else:
                env = _build_env_with_archive(cfg, desc, eff_batch, int(a.steps), dev, step_archive_k)
        except Exception:
            fail_ident = (
                f"mech:{desc['plant_name']}"
                if desc.get("family") == "hflash_mech" and "plant_name" in desc
                else (
                    f"comp_mech:{desc.get('comp_family', 'unknown')}:{desc.get('topology', 'line')}:z{desc.get('z', 3)}"
                    if desc.get("family") == "hflash_comp"
                    else (
                        f"linear:{desc.get('regime', 'hflash_linear')}"
                        if desc.get("family") == "hflash_linear"
                        else f"aux:{desc.get('family', 'unknown')}"
                    )
                )
            )
            fc = coverage_totals.setdefault(fail_ident, _blank_cov_entry())
            fc["sampled_batches"] += 1.0
            fc["build_failed"] += 1.0
            _write_coverage_ledger(i - 1)
            raise
        if hasattr(env, "realized_unit_identities"):
            unit_identities = list(env.realized_unit_identities())
        else:
            unit_identities = [f"aux:{desc.get('family', 'unknown')}"] * int(eff_batch)
        if bool(getattr(a, "cv_scale_aug", False)):
            env = CVCoordinateScaleWrapper(
                env,
                seed=int(desc["seed"]) ^ (i * 2654435761),
                scale_min=float(a.cv_scale_aug_min),
                scale_max=float(a.cv_scale_aug_max),
            )
        ep = roll(
            net,
            env,
            int(a.steps),
            int(a.groups),
            int(noise_id),
            sigma,
            amp=amp,
            noise_hold=step_noise_hold,
            ctx_chunk=eff_micro,
        )
        active_cvar_q = cvar_q if cvar_coef > 0.0 else None
        cat_key = str(desc.get("category", desc.get("family", "default")))
        dual_key = str(desc.get("plant_name", cat_key)) if desc.get("family") == "hflash_mech" else cat_key
        step_event_lambda = (
            float(dual_lambdas.get(dual_key, event_lambda_init)) if obj_mode == "constrained" else 0.0
        )
        try:
            vals = step_fn(
                net,
                ep,
                opt,
                amp=amp,
                clip=float(a.clip),
                micro=eff_micro,
                model_fn=fn,
                cvar_q=active_cvar_q,
                cvar_coef=cvar_coef,
                objective_mode=obj_mode,
                event_lambda=step_event_lambda,
                bounded_bmax=bounded_bmax,
                failure_tier=failure_tier_eff,
            ).tolist()
        except ReplayDivergenceError as exc:
            # Persist pre-update diagnostic evidence in an isolated directory without relaxing
            # the 0.045 / 0.0005 abort gate or mutating weights (#441).
            # Always save raw binary tensors + pre-update weights BEFORE strict JSON serialization
            # and sanitize any NaN/Inf floats to JSON null + explicit non_finite_fields tags so a
            # non-finite divergence never fails with a secondary json.dumps ValueError.
            diag_dir = out / "diagnostics"
            diag_dir.mkdir(parents=True, exist_ok=True)
            policy_sd = _cpu_state_dict(net)
            w_hash = hashlib.sha256()
            for k_w in sorted(policy_sd.keys()):
                t_w = policy_sd[k_w].contiguous()
                w_hash.update(k_w.encode("utf-8"))
                w_hash.update(t_w.numpy().tobytes())
            w_sha = w_hash.hexdigest()
            src_hash = str(meta.get("source", ""))
            ng_ep = int(ep["tape"].shape[0])
            g_cnt = max(1, int(ep.get("groups", 1)))
            chunk_sz = min(ng_ep, max(1, int(eff_micro)))

            policy_pt_name = f"replay_divergence_step_{i:05d}_policy.pt"
            group_pt_name = f"replay_divergence_step_{i:05d}_group.pt"
            batch_pt_name = f"replay_divergence_step_{i:05d}_batch.pt"

            save_atomic(
                diag_dir / policy_pt_name,
                dict(
                    step=int(i),
                    model_name=mname,
                    params=n_params,
                    config=cfg.to_dict(),
                    pre_update_weight_sha256=w_sha,
                    source_hash=src_hash,
                    policy=policy_sd,
                ),
            )

            bad_plant = int(exc.report.get("argmax_all", {}).get("plant", 0))
            lo_tr = bad_plant * g_cnt
            hi_tr = min(ng_ep, lo_tr + g_cnt)
            mu_rep_full = exc.mu_replay
            snap_pt = dict(
                step=int(i),
                plant_idx=bad_plant,
                groups=g_cnt,
                noise_hold=int(step_noise_hold),
                eff_batch=int(eff_batch),
                eff_micro=int(eff_micro),
                chunk_layout="segment_major",
                chunk_size=chunk_sz,
                amp=bool(amp),
                orig_shape=dict(exc.report.get("shape", {})),
                tape=ep["tape"][lo_tr:hi_tr].detach().cpu(),
                spec=ep["spec"][lo_tr:hi_tr].detach().cpu(),
                prior=ep["prior"][lo_tr:hi_tr].detach().cpu(),
                dt=ep["dt"][lo_tr:hi_tr].detach().cpu(),
                archive=None if ep["archive"] is None else ep["archive"][lo_tr:hi_tr].detach().cpu(),
                mu=ep["mu"][lo_tr:hi_tr].detach().cpu(),
                mu_replay=None if mu_rep_full is None else mu_rep_full[lo_tr:hi_tr].detach().cpu(),
                ok=ep["ok"][lo_tr:hi_tr].detach().cpu(),
                scores=ep["scores"][lo_tr:hi_tr].detach().cpu(),
                pre_update_weight_sha256=w_sha,
                source_hash=src_hash,
            )
            save_atomic(diag_dir / group_pt_name, snap_pt)

            # Also preserve the exact full original-shape batch tape (with archive deduplicated
            # per base plant) so an independent process can re-run exact original CUDA kernels.
            arch_full = ep["archive"]
            arch_base = None if arch_full is None else arch_full[::g_cnt].detach().cpu()
            batch_pt = dict(
                step=int(i),
                groups=g_cnt,
                noise_hold=int(step_noise_hold),
                eff_batch=int(eff_batch),
                eff_micro=int(eff_micro),
                chunk_layout="segment_major",
                chunk_size=chunk_sz,
                amp=bool(amp),
                ticket=dict(desc),
                action_seed=int(noise_id),
                archive_k=int(step_archive_k),
                tape=ep["tape"].detach().cpu(),
                spec=ep["spec"].detach().cpu(),
                prior=ep["prior"].detach().cpu(),
                dt=ep["dt"].detach().cpu(),
                archive_base=arch_base,
                mu=ep["mu"].detach().cpu(),
                mu_replay=mu_rep_full,
                ok=ep["ok"].detach().cpu(),
                scores=ep["scores"].detach().cpu(),
                pre_update_weight_sha256=w_sha,
                source_hash=src_hash,
            )
            save_atomic(diag_dir / batch_pt_name, batch_pt)

            def _sanitize_json_strict(val: Any, path_str: str, nf_map: dict[str, str]) -> Any:
                if isinstance(val, float):
                    if math.isnan(val):
                        nf_map[path_str] = "NaN"
                        return None
                    if math.isinf(val):
                        nf_map[path_str] = "+Inf" if val > 0.0 else "-Inf"
                        return None
                    return val
                if isinstance(val, dict):
                    return {
                        k: _sanitize_json_strict(v, f"{path_str}.{k}" if path_str else str(k), nf_map)
                        for k, v in val.items()
                    }
                if isinstance(val, (list, tuple)):
                    return [
                        _sanitize_json_strict(v, f"{path_str}[{idx}]", nf_map)
                        for idx, v in enumerate(val)
                    ]
                return val

            raw_diag_payload = dict(
                step=int(i),
                model_name=mname,
                params=n_params,
                config=cfg.to_dict(),
                pre_update_weight_sha256=w_sha,
                source_hash=src_hash,
                ticket=dict(desc),
                action_seed=int(noise_id),
                eff_batch=int(eff_batch),
                eff_micro=int(eff_micro),
                chunk_layout="segment_major",
                chunk_size=chunk_sz,
                archive_k=int(step_archive_k),
                noise_hold=int(step_noise_hold),
                amp=bool(amp),
                lr=float(lr),
                sigma=float(sigma),
                artifacts=dict(
                    policy=policy_pt_name,
                    group=group_pt_name,
                    batch=batch_pt_name,
                ),
                divergence=exc.report,
            )
            nf_fields: dict[str, str] = {}
            diag_payload = _sanitize_json_strict(raw_diag_payload, "", nf_fields)
            diag_payload["non_finite_fields"] = nf_fields
            diag_json = diag_dir / f"replay_divergence_step_{i:05d}.json"
            write_text_atomic(diag_json, json.dumps(diag_payload, indent=2, allow_nan=False) + "\n")
            print(f"[replay-divergence-diag] saved pre-update evidence -> {diag_json}", flush=True)
            raise

        if not all(math.isfinite(v) for v in vals):
            raise FloatingPointError(f"Non-finite training metrics at step {i}: {vals}")

        ep_dig = digest(ep)
        fork_ev = summarize_fork_events(
            ep,
            objective_mode=obj_mode,
            event_lambda=step_event_lambda,
            bounded_bmax=bounded_bmax,
            failure_tier=failure_tier_eff,
        )
        # Update per-family dual multiplier strictly AFTER policy update so step i's gradient
        # remains strictly unbiased with respect to step i's rollout noise (#437).
        if (
            obj_mode == "constrained"
            and event_lambda_lr > 0.0
            and fork_ev["unplanned_event_rate_started_live"] is not None
        ):
            fam_budget = resolve_family_risk_budget(cat_key, override=risk_budget_override)
            next_lam = step_event_lambda + event_lambda_lr * (
                float(fork_ev["unplanned_event_rate_started_live"]) - fam_budget
            )
            dual_lambdas[dual_key] = float(min(event_lambda_max, max(0.0, next_lam)))

        # Accumulate read-only per-family risk & ranking-inversion counters.
        ft = family_totals.setdefault(
            cat_key,
            dict(
                steps=0.0,
                n_started_live=0.0,
                events_process_trip=0.0,
                events_numeric_fail=0.0,
                events_auth_safe_exit=0.0,
                events_pre_dead=0.0,
                groups_mixed=0.0,
                mixed_ended_lowest_J=0.0,
                mixed_ended_costlier_pre_event=0.0,
                mixed_ended_lowest_obj=0.0,
            ),
        )
        ft["steps"] += 1.0
        ft["n_started_live"] += float(fork_ev["n_started_live"])
        ft["events_process_trip"] += float(fork_ev["events_process_trip"])
        ft["events_numeric_fail"] += float(fork_ev["events_numeric_fail"])
        ft["events_auth_safe_exit"] += float(fork_ev["events_auth_safe_exit"])
        ft["events_pre_dead"] += float(fork_ev["events_pre_dead"])
        ft["groups_mixed"] += float(fork_ev["groups_mixed"])
        ft["mixed_ended_lowest_J"] += float(fork_ev["mixed_ended_lowest_J"])
        ft["mixed_ended_costlier_pre_event"] += float(fork_ev["mixed_ended_costlier_pre_event"])
        ft["mixed_ended_lowest_obj"] += float(fork_ev["mixed_ended_lowest_obj"])

        # Per-stage realized-identity reconciliation ledger (#552): keyed by actual plant name
        # (`mech:<name>`) or actual generated linear family (`linear:<FAMILIES[fid]>`), never
        # nominal mixture weights.
        g_step = int(a.groups)
        sl_cpu = ep["started_live"].detach().cpu().tolist()
        live_cpu = ep["scores"][:, :, 4].sum(dim=1).detach().cpu().tolist()
        ev_cpu = ep["events"].detach().cpu()
        pt_cpu = ev_cpu[:, :, 0].sum(dim=1).tolist()
        nf_cpu = ev_cpu[:, :, 1].sum(dim=1).tolist()
        upd_steps_raw = ep.get("_last_updated_steps_per_traj")
        upd_l1_raw = ep.get("_last_update_l1_per_traj")
        upd_steps_cpu = (
            upd_steps_raw.tolist() if isinstance(upd_steps_raw, torch.Tensor) else [0.0] * len(sl_cpu)
        )
        upd_l1_cpu = (
            upd_l1_raw.tolist() if isinstance(upd_l1_raw, torch.Tensor) else [0.0] * len(sl_cpu)
        )
        grouped_units: dict[str, list[int]] = {}
        for u_idx, ident in enumerate(unit_identities):
            grouped_units.setdefault(ident, []).append(u_idx)
        for ident, u_indices in grouped_units.items():
            ce = coverage_totals.setdefault(ident, _blank_cov_entry())
            ce["sampled_batches"] += 1.0
            ce["built_ok_batches"] += 1.0
            ce["units_total"] += float(len(u_indices))
            ident_upd_steps = 0.0
            for u_idx in u_indices:
                b0 = u_idx * g_step
                b1 = min(len(sl_cpu), b0 + g_step)
                for tr in range(b0, b1):
                    if sl_cpu[tr]:
                        ce["branches_started_live"] += 1.0
                    else:
                        ce["branches_pre_dead"] += 1.0
                    ce["live_control_steps"] += float(live_cpu[tr])
                    us_v = float(upd_steps_cpu[tr])
                    ident_upd_steps += us_v
                    ce["updated_steps"] += us_v
                    ce["effective_grad_weight_l1"] += float(upd_l1_cpu[tr])
                    ce["process_trips"] += float(pt_cpu[tr])
                    ce["numeric_fails"] += float(nf_cpu[tr])
            if ident_upd_steps <= 0.0:
                ce["all_masked_batches"] += 1.0

        # #558 Stage-1 shadow dynamic event coverage aggregation (ONE reduction per episode, zero GPU stall).
        upd_mask_step: Optional[torch.Tensor] = (
            (upd_steps_raw > 0) if isinstance(upd_steps_raw, torch.Tensor) else None
        )
        if hasattr(env, "shadow_event_coverage"):
            step_ev_cov = env.shadow_event_coverage(updated_mask=upd_mask_step)
        else:
            step_ev_cov = _metadata_only_event_coverage(
                desc,
                n_base_units=int(eff_batch),
                groups=g_step,
                updated_mask=upd_mask_step,
            )
        merge_dynamic_event_coverage(dynamic_event_totals, step_ev_cov)
        wiring_coverage_ledger.record_training_step(
            env,
            ep,
            optimizer_step_applied=True,
            adv_rms=float(vals[3]),
            grad_norm=float(vals[4]),
        )

        c_dim, m_dim, _ = _desc_dims(desc)
        live_step = int(round(vals[2]))
        live_total += live_step
        raw_ecs = ep.get("effective_control_steps")
        step_eff_ctrl_steps = (
            int(raw_ecs.detach().cpu().item())
            if isinstance(raw_ecs, torch.Tensor)
            else int(raw_ecs if raw_ecs is not None else live_step)
        )
        effective_control_steps_total += step_eff_ctrl_steps
        elapsed_s = time.perf_counter() - t0
        gpu_wall_s_now = float(gpu_wall_s_prior) + elapsed_s

        ho = summarize_handover(ep_dig)
        sl_frac = ho["started_live_frac"]
        j_sl = ho["J_started_live"]
        tr_sl = ho["trip_rate_started_live"]
        pre_dead_branches = int(round(ho["n_pre_dead"]))

        row: dict[str, Any] = dict(
            step=i,
            c=c_dim,
            m=m_dim,
            **{k: v for k, v in desc.items() if k not in ("c", "m")},
            action_seed=int(noise_id),
            eff_batch=eff_batch,
            eff_micro=eff_micro,
            archive_k=step_archive_k,
            objective_mode=obj_mode,
            loss=round(float(vals[0]), 7),
            loss_started_live=round(j_sl, 7) if math.isfinite(j_sl) else None,
            raw_op_cost_started_live=(
                round(float(fork_ev["raw_op_cost_started_live"]), 7)
                if fork_ev["raw_op_cost_started_live"] is not None
                else None
            ),
            raw_post_event_cost_started_live=(
                round(float(fork_ev["raw_post_event_cost_started_live"]), 7)
                if fork_ev["raw_post_event_cost_started_live"] is not None
                else None
            ),
            objective_J_started_live=(
                round(float(fork_ev["objective_J_started_live"]), 7)
                if fork_ev["objective_J_started_live"] is not None
                else None
            ),
            trip_rate=round(float(vals[1]), 6),
            trip_rate_started_live=round(tr_sl, 6) if math.isfinite(tr_sl) else None,
            started_live_frac=round(sl_frac, 6),
            pre_dead_branches=pre_dead_branches,
            groups_started_live=int(fork_ev["groups_started_live"]),
            groups_pre_dead=int(fork_ev["groups_pre_dead"]),
            groups_all_live=int(fork_ev["groups_all_live"]),
            groups_all_ended=int(fork_ev["groups_all_ended"]),
            groups_mixed=int(fork_ev["groups_mixed"]),
            mixed_ended_lowest_J=int(fork_ev["mixed_ended_lowest_J"]),
            mixed_ended_costlier_pre_event=int(fork_ev["mixed_ended_costlier_pre_event"]),
            mixed_ended_lowest_obj=int(fork_ev["mixed_ended_lowest_obj"]),
            events_process_trip=int(fork_ev["events_process_trip"]),
            events_numeric_fail=int(fork_ev["events_numeric_fail"]),
            events_auth_safe_exit=int(fork_ev["events_auth_safe_exit"]),
            first_event_tick_mean=(
                round(float(fork_ev["first_event_tick_mean"]), 3)
                if fork_ev["first_event_tick_mean"] is not None
                else None
            ),
            live_steps=live_step,
            effective_control_steps_step=step_eff_ctrl_steps,
            effective_control_steps=int(effective_control_steps_total),
            gpu_wall_s=round(gpu_wall_s_now, 6),
            work_order_id=ep.get("work_order_id"),
            adv_rms=round(float(vals[3]), 7),
            grad_norm=round(float(vals[4]), 7),
            replay_error=round(float(vals[5]), 8),
            replay_error_auth=round(float(ep.get("_last_replay_err_auth", vals[5])), 8),
            in_band=round(float(ep_dig["in_band"].mean().item()), 6),
            iae=round(float(ep_dig["iae"].mean().item()), 6),
            travel=round(float(ep_dig["travel"].mean().item()), 6),
            max_viol=round(float(ep_dig["max_viol"].mean().item()), 6),
            max_viol_dur=round(float(ep_dig["max_viol_dur"].mean().item()), 6),
            recovery_steps=round(float(ep_dig["recovery_steps"].mean().item()), 6),
            econ_cost=round(float(ep_dig["econ_cost"].mean().item()), 6),
            sigma=round(float(sigma), 6),
            lr=float(f"{lr:.8g}"),
            noise_hold=step_noise_hold,
            elapsed_s=round(elapsed_s, 3),
        )
        if obj_mode == "constrained":
            row["event_lambda"] = round(float(step_event_lambda), 6)
        if hasattr(env, "pre_failed_initial"):
            row["pre_failed_initial"] = int(getattr(env, "pre_failed_initial", 0))
            row["pre_recovered_count"] = int(getattr(env, "pre_recovered_count", 0))
            row["pre_dead_count"] = int(getattr(env, "pre_dead_count", 0))
            row["pre_dead_tripped"] = int(getattr(env, "pre_dead_tripped", 0))
            row["pre_dead_fail"] = int(getattr(env, "pre_dead_fail", 0))
        if active_cvar_q is not None:
            row["cvar_q"] = round(float(active_cvar_q), 6)
        del ep, env

        # Independent 6-pillar dev-val (never touches EVAL_CASES or Hflash frozen bench).
        # Trigger strictly on scheduled absolute steps or full planned `iters`, NEVER on an
        # intermediate `--stop-after` split point `end < iters`, so split-resume preserves
        # exact best.pt, eval schedule, cvar_q updates, and final weights (#433).
        if a.eval_every > 0 and (i % a.eval_every == 0 or i == int(a.iters)):
            dev_summary = run_dev_val(
                net,
                cfg,
                dev=dev,
                eval_batch=int(a.eval_batch),
                eval_steps=eval_steps,
                amp=amp,
                ref_cache=dev_ref_cache,
                ledger_out_dir=out / "progress_ledgers",
                checkpoint_ref=f"step_{i:06d}",
                step=i,
            )
            # Keep main logs compact: sidecar ledger is persisted atomically under out/progress_ledgers/ (#545)
            dev_summary.pop("dev_progress_ledger", None)
            dev_score = float(dev_summary["dev_score"])
            if not math.isfinite(dev_score):
                raise FloatingPointError(f"Non-finite dev_score at step {i}: {dev_summary}")
            raw_hf_score = dev_summary.get("dev_hflash_score")
            dev_hflash_score = float(raw_hf_score) if raw_hf_score is not None else None
            raw_comb_score = dev_summary.get("dev_combined_score")
            dev_combined_score = float(raw_comb_score) if raw_comb_score is not None else None
            if dev_hflash_score is not None and not math.isfinite(dev_hflash_score):
                raise FloatingPointError(f"Non-finite dev_hflash_score at step {i}: {dev_summary}")
            # Update frozen CVaR tail threshold strictly from independent dev-val (never current batch).
            if "dev_cvar_q" in dev_summary and math.isfinite(float(dev_summary["dev_cvar_q"])):
                cvar_q = float(dev_summary["dev_cvar_q"])
            use_combined_sel = (a.mix_profile == "v46_hflash100") and (dev_combined_score is not None)
            sel_score = float(dev_combined_score) if use_combined_sel and dev_combined_score is not None else dev_score
            is_best = (best_dev is None) or (sel_score < best_dev)
            if is_best:
                best_dev = sel_score
                best_step = i
                save_atomic(
                    best_path,
                    dict(
                        policy=_cpu_state_dict(net),
                        step=i,
                        config=cfg.to_dict(),
                        obs_contract=obs_contract_meta,
                        model_name=mname,
                        best_dev=best_dev,
                        selection_metric=("dev_combined_score" if use_combined_sel else "dev_score"),
                        dev_metrics=dev_summary,
                    ),
                )
            is_best_hflash = False
            if dev_hflash_score is not None and ((best_hflash is None) or (dev_hflash_score < best_hflash)):
                best_hflash = dev_hflash_score
                best_hflash_step = i
                is_best_hflash = True
                save_atomic(
                    best_hflash_path,
                    dict(
                        policy=_cpu_state_dict(net),
                        step=i,
                        config=cfg.to_dict(),
                        obs_contract=obs_contract_meta,
                        model_name=mname,
                        best_hflash=best_hflash,
                        dev_metrics=dev_summary,
                    ),
                )
            row["dev_score"] = dev_score
            if dev_hflash_score is not None:
                row["dev_hflash_score"] = dev_hflash_score
            if dev_combined_score is not None:
                row["dev_combined_score"] = dev_combined_score
            row["best_dev"] = best_dev
            row["best_step"] = best_step
            row["best_hflash"] = best_hflash
            row["best_hflash_step"] = best_hflash_step
            row["dev_val"] = dev_summary
            ev_rec = dict(
                step=i,
                best_dev=best_dev,
                best_step=best_step,
                is_best=bool(is_best),
                best_hflash=best_hflash,
                best_hflash_step=best_hflash_step,
                is_best_hflash=bool(is_best_hflash),
                selection_metric=("dev_combined_score" if use_combined_sel else "dev_score"),
                **dev_summary,
            )
            with eval_hist_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(ev_rec, allow_nan=False) + "\n")
                ef.flush()
            hf_log = (
                f" hf={dev_hflash_score:.4f} comb={dev_combined_score:.4f}"
                if (dev_hflash_score is not None and dev_combined_score is not None)
                else ""
            )
            print(
                f"[dev-val] step={i:05d} score={dev_score:.4f}{hf_log} (best={best_dev:.4f}@{best_step}) "
                f"single={dev_summary['dev_single']['J']:.4f} "
                f"sign_dir={dev_summary['dev_pair_sign']['right_direction']:.3f} "
                f"delay_dJ={dev_summary['dev_pair_delay']['J_right_minus_flat']:+.4f} "
                f"therm={dev_summary['dev_ood_thermal']['J']:.4f}/t{dev_summary['dev_ood_thermal']['trip']:.3f} "
                f"tanks={dev_summary['dev_ood_tanks']['J']:.4f}/t{dev_summary['dev_ood_tanks']['trip']:.3f} "
                f"mimo={dev_summary['dev_mimo']['J']:.4f}/t{dev_summary['dev_mimo']['trip']:.3f} "
                f"({dev_summary['eval_s']:.1f}s)",
                flush=True,
            )

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row, allow_nan=False) + "\n")
            mf.flush()

        if i % a.save == 0 or i == end:
            _save_checkpoint(i)

        if i % a.log == 0 or i == end or i == start + 1:
            timing = dict(
                first=start + 1,
                last=i,
                elapsed=round(time.perf_counter() - t0, 3),
                live=live_total,
                peak_allocated=torch.cuda.max_memory_allocated() if gpu else None,
                peak_reserved=torch.cuda.max_memory_reserved() if gpu else None,
            )
            with wall_path.open("a", encoding="utf-8") as wf:
                wf.write(json.dumps(timing, allow_nan=False) + "\n")
                wf.flush()
            tag = str(desc.get("kind", desc.get("regime", "env")))
            print(
                f"{i:05d}/{a.iters} {c_dim}x{m_dim} {tag} B={eff_batch} "
                f"J/t={vals[0]:.4f} trips={vals[1]:.3f} gnorm={vals[4]:.3f} "
                f"replay={vals[5]:.2g} lr={lr:.2e} sig={sigma:.3f} elapsed={timing['elapsed']:.1f}s",
                flush=True,
            )
    finally:
        if prefetcher is not None:
            prefetcher.close()

    _write_coverage_ledger(end)
    fam_risk_check = check_family_risk_budgets(family_totals, override=risk_budget_override)
    write_text_atomic(
        out / "family_risk_summary.json",
        json.dumps(
            dict(
                step=end,
                objective_mode=obj_mode,
                dual_lambdas=dict(sorted(dual_lambdas.items())),
                family_totals=family_totals,
                risk_budget_check=fam_risk_check,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )
    print(f"ready {actor_path} (best={best_path} @ step {best_step}, dev_score={best_dev})", flush=True)
    return dict(
        step=end,
        best_dev=best_dev,
        best_step=best_step,
        model_name=mname,
        params=n_params,
        out=str(out),
        objective_mode=obj_mode,
        family_risk_check=fam_risk_check,
        effective_control_steps=int(effective_control_steps_total),
        gpu_wall_s=round(_current_gpu_wall_s(), 6),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    train(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
