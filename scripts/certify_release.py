#!/usr/bin/env python3
"""Official Go/No-Go Release Certification & Zero-Leakage Gate Harness for AIOGym2.

Enforces every Constitution §2 & §4 publication gate before any candidate checkpoint can replace
`AIO M.2.30M.OmniPlan` on Hugging Face / ModelScope / `m3rcyzzz.club/aio/`:

  - Gate 1: Purity & Deploy-Zero-Formula / `aio.control/v1` Contract Audit
      * Pre-deserialization static pickle opcode allowlist scan (blocks arbitrary globals/sim objects)
      * `torch.load(..., weights_only=True)` & tensor finiteness / forbidden-key rejection
      * AST zero-formula & zero-leakage static audit of deploy modules (Python 3.10+ syntax)
      * Runtime controller attribute/object-graph isolation (`PRIVILEGED is False`, zero sim/formula refs)
      * Single-forward-pass compliance (exact 1 neural forward pass per tick) & write-auth clipping
      * Live `aio.control/v1` session contract smoke (capabilities, idempotency, forbidden-field rejection)
  - Gate 2: `hflash.conform()` 7/7 + Locked Reference File SHA-256 & Schema Verification
      * Runs canonical `hflash.conform()` (requires 7/7 PASS)
      * Verifies exact SHA-256 + schema of `aio/bench_v2_refs.json` & `aio/m4/dev_bench_refs.json`
      * Verifies anti-leakage seed disjointness across DEV, legacy DEV-720, and Official Bench v2
  - Gate 3: Legacy 720-Step Full DEV & 9-Track Pure-DEV v2 (`pure_dev_only=True`)
      * Exact per-unit `0-100` scores (`dev_v1_score`, `dev_v2_new3_score`, `dev_v2_score`), Safety %,
        raw `J`, worst-10% tail recovery, and `quiet33 / active25` Hold-Window Split diagnostics
  - Gate 4 (opt-in `--include-official-bench-v2`): Official 11-Track `AIOGym Bench v2`
      * Explicit opt-in flag so routine dev runs NEVER touch official exam suites
      * Reuses `aio.bench_v2` (+ frozen v1 manifest verification when `--v1-refs-dir` / `--v1-eval-json`
        is provided) vs `AIO M.2.30M.OmniPlan` (`57.38`) & `Static-model MPC` (`68.56` paired 8-track)
  - Gate 5 (opt-in `--include-blind-audit --audit-seed <fresh_seed>`): Fresh-Seed Sealed `blind_audit`
      * External SciPy stiff-ODE + unseen extreme MIMO + multi-stage simulator object isolation

Fail-closed Go/No-Go Verdict Engine (`evaluate_go_no_go(report)`):
  Returns `GO` ONLY if ALL 5 hard gates pass AND candidate strictly beats `AIO M.2.30M.OmniPlan`
  (`57.38`) on official 11-track overall score with zero safety regression (`>= 99.0%` or
  `>= OmniPlan` safety), zero catastrophic tail collapse, and zero `quiet33` blowup.

Examples:
  # Fast CPU preflight-only gate check (Gate 1 + Gate 2, zero official exam touched):
  python scripts/certify_release.py --checkpoint runs/m6/best_full720.pt --preflight-only

  # Routine Pure-DEV certification (Gates 1-3, official exam untouched -> verdict NO-GO by design):
  python scripts/certify_release.py --checkpoint runs/m6/best_full720.pt --out-dir reports/cert_dev --device cuda

  # Full Official Release Go/No-Go Certification (all 5 gates):
  python scripts/certify_release.py \\
      --checkpoint runs/m6/best_full720.pt \\
      --out-dir reports/cert_release \\
      --device cuda \\
      --include-official-bench-v2 \\
      --v1-refs-dir /path/to/frozen_v1_refs \\
      --include-blind-audit \\
      --audit-seed 1187654321
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickletools
import re
import subprocess
import sys
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union
import zipfile

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.bench_v2 import (
    ARCHIVED_V1_RAW_ONLY,
    BENCH_V2_REFS_PATH,
    BENCH_V2_REFS_SCHEMA,
    V1_CORE_6_TRACKS,
    V2_ALL_11_TRACKS,
    V2_NEW_TRACKS,
    build_bench_v2_composite_summary,
    compare_track_controllers,
    extract_locked_static_mpc_v2_tracks,
    load_bench_v2_controller,
    load_bench_v2_refs,
    resolve_device,
    run_bench_v2,
    score_per_unit_v2,
    verify_bench_v2_seed_disjointness,
)
from aio.blind_audit import (
    ExternalPlantSpec,
    _check_sim_isolation,
    assert_fresh_audit_seed,
    canonical_tensor_sha256,
    run_blind_release_audit,
)
from aio.frozen_eval import (
    CANONICAL_8_TRACK_NAMES,
    OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION,
    OFFICIAL_FROZEN_EVAL_MANIFESTS,
    load_eval_track_detailed,
    preflight_bench_suites,
    summarize_bench_eval,
    summarize_raw_track_result,
    verify_frozen_eval_manifest,
)
from aio.m4.control_v1 import INTERFACE_VERSION, ControlV1Session
from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEV_BENCH_REFS_PATH,
    _extract_unit_scored_losses,
    load_dev_bench_refs,
    load_hold_pre32_mask,
    resolve_dev_bench_mode,
    summarize_hold_window_split,
    verify_dev_diag_disjointness,
)
from aio.m4.dev_v2 import (
    DEV_V1_SCORED_TRACKS,
    DEV_V2_SCORED_TRACKS,
    PROBE_A_SCORED_VARIANTS,
    PROBE_B_SCORED_PROBES,
    evaluate_dev_v2,
    verify_dev_v2_disjointness,
)
from aio.m6.controller import (
    AIOM6ControlV1Session,
    AIOM6PublicController,
    is_m7_deep_checkpoint_payload,
)
from aio.m6.model import FORBIDDEN_DEPLOY_KEY_FRAGMENTS, M6Policy
from aio.m7.controller import AIOM7ControlV1Session, AIOM7PublicController
from aio.m7.model import M7Policy
from hflash.bench.audit import _contains_forbidden_ref, audit_suite_anchors, conform as hflash_conform
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import dumps_strict
from hflash.bench.suites import get_suite
from hflash.core.types import ProcessBatch, SimState
from hflash.protocol.obs import PublicSpec

# ==============================================================================
# Canonical Constants & Locked Reference Digests
# ==============================================================================
CERTIFICATION_SCHEMA: str = "aio-release-certification/1.0"

OMNIPLAN_MODEL_NAME: str = "AIO M.2.30M.OmniPlan"
OMNIPLAN_BENCH_V2_OVERALL_11: float = 58.54
OMNIPLAN_BENCH_V2_SAFE_PCT: float = 100.0
OMNIPLAN_BENCH_V2_PAIRED_8: float = 62.64
STATIC_MPC_BENCH_V2_PAIRED_8: float = 66.77

LOCKED_REFERENCE_SHA256: dict[str, str] = {
    "aio/bench_v2_refs.json": "c4a9e060f113f3497c19c820548ae0ed535ace6e4b317096e907e2d8a7aa1805",
    "aio/m4/dev_bench_refs.json": "8f63d4e226e33106389fefbc51a257bbbc685107650a5935b5e9955a3214327e",
}

ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_tensor_v3"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_qtensor"),
        ("torch.storage", "_load_from_bytes"),
        ("torch", "FloatStorage"),
        ("torch", "DoubleStorage"),
        ("torch", "HalfStorage"),
        ("torch", "BFloat16Storage"),
        ("torch", "IntStorage"),
        ("torch", "LongStorage"),
        ("torch", "ShortStorage"),
        ("torch", "CharStorage"),
        ("torch", "ByteStorage"),
        ("torch", "BoolStorage"),
        ("torch", "TypedStorage"),
        ("torch", "UntypedStorage"),
        ("torch", "Size"),
        ("builtins", "slice"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "tuple"),
        ("builtins", "complex"),
        ("builtins", "bytearray"),
        ("_codecs", "encode"),
    }
)

FORBIDDEN_CHECKPOINT_KEY_FRAGMENTS: tuple[str, ...] = (
    *FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    "optimizer",
    "opt_state",
    "scheduler",
    "scaler",
    "wrapper",
    "ema_state",
    "resume_state",
    "teacher",
    "replay_buffer",
    "process_batch",
    "sim_state",
    "pid_gain",
    "mpc_solver",
    "smith_predictor",
    "electricity_price",
    "steam_price",
    "work_order",
)
FORBIDDEN_CHECKPOINT_EXACT_TOP_KEYS: frozenset[str] = frozenset({"opt", "aux", "critic", "optimizer", "resume_state", "price"})

FORBIDDEN_DEPLOY_IMPORT_TOKENS: tuple[str, ...] = (
    "oracle",
    "privileged",
    "critic",
    "m2_env",
    "m2_train",
    "m6.trainer",
    "m7.trainer",
    "m5_trainer",
    "hflash.control",
    "hflash.core.step",
    "hflash.engine",
    "scipy.optimize",
    "cvxpy",
    "osqp",
    "casadi",
    "processbatch",
    "simstate",
    "externalplantspec",
)

FORBIDDEN_DEPLOY_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "StaticMPC",
        "AdaptiveMPC",
        "OracleNMPC",
        "ExactLinearNow",
        "AdaptiveCausalOracleM2",
        "SmithPredictor",
        "PIDController",
        "solve_qp",
        "solve_ivp",
        "electricity_price",
        "steam_price",
        "strict_delivery",
    }
)

FORBIDDEN_CONTROLLER_ATTR_TOKENS: frozenset[str] = frozenset(
    {
        "oracle",
        "critic",
        "aux",
        "privileged",
        "teacher",
        "sysid",
        "mpc",
        "pid",
        "smith",
        "qp",
        "processbatch",
        "simstate",
        "externalplantspec",
        "true_gain",
        "true_k",
        "formula",
    }
)

FORBIDDEN_OBJECT_MODULE_PREFIXES: tuple[str, ...] = (
    "hflash.control",
    "hflash.core",
    "hflash.engine",
    "scipy.optimize",
    "cvxpy",
    "osqp",
)

FORBIDDEN_OBJECT_CLASS_FRAGMENTS: tuple[str, ...] = (
    "ProcessBatch",
    "SimState",
    "ExternalPlantSpec",
    "StaticMPC",
    "AdaptiveMPC",
    "OracleNMPC",
    "ExactLinearNow",
    "AdaptiveCausalOracle",
    "AuxPhysicsHeads",
    "AuxWorldHeads",
    "PrivTeacher",
    "Critic",
    "PIDController",
    "SmithPredictor",
)

_FROZEN_V1_DEFAULTS: dict[str, tuple[int, str]] = {
    "synth-12x5": (64, "synth-12x5_n64_w1_s720.refs.json"),
    "synth-24x10": (32, "synth-24x10_n32_w1_s720.refs.json"),
    "synth-48x20": (16, "synth-48x20_n16_w1_s720.refs.json"),
    "shift-12x5": (32, "shift-12x5_n32_w1_s720.refs.json"),
    "fault-12x5": (32, "fault-12x5_n32_w1_s720.refs.json"),
    "mech-heldout": (14, "mech-heldout_n14_w1_s720.refs.json"),
    "mech-industrial": (6, "mech-industrial_n6_w1_s720.refs.json"),
    "unpaired-12x5": (64, "synth-12x5_n64_w1_s720.refs.json"),
}


@dataclass(frozen=True)
class GoNoGoThresholds:
    """Explicit, auditable fail-closed thresholds for Release Go/No-Go certification."""

    omniplan_overall_11: float = OMNIPLAN_BENCH_V2_OVERALL_11
    omniplan_safe_pct: float = OMNIPLAN_BENCH_V2_SAFE_PCT
    static_mpc_paired_8: float = STATIC_MPC_BENCH_V2_PAIRED_8
    min_overall_margin: float = 0.0
    min_safety_pct: float = 99.0
    min_track_safety_pct: float = 90.0
    min_track_score_floor: float = -20.0
    min_worst10_raw_recovery: float = -500.0
    min_quiet33_pre32_in_band_pct: float = 85.0
    max_quiet33_pre32_loss: float = 5.0
    max_quiet33_knocked_out_frac: float = 0.50
    require_blind_audit: bool = True


# ==============================================================================
# Low-Level Utilities
# ==============================================================================
def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _git_short_commit(repo_root: Path = _REPO_ROOT) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        val = out.decode("utf-8", errors="ignore").strip()
        return val or None
    except Exception:
        return None


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _tokenize_identifier(name: str) -> set[str]:
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name)).lower()
    parts = [p for p in re.split(r"[^a-z0-9]+", raw) if p]
    tokens = set(parts)
    for i in range(len(parts) - 1):
        tokens.add(f"{parts[i]}_{parts[i + 1]}")
    return tokens


# ==============================================================================
# Gate 1: Purity & Deploy-Zero-Formula / `aio.control/v1` Contract Audit
# ==============================================================================
def inspect_pickle_globals(data: bytes) -> list[tuple[str, str]]:
    """Statically extract all referenced `(module, name)` globals from a pickle stream without executing it."""
    _OTHER = object()
    _MARK = object()
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    found: set[tuple[str, str]] = set()

    for op, arg, _pos in pickletools.genops(data):
        name = op.name
        if name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"):
            stack.append(str(arg))
        elif name == "MARK":
            stack.append(_MARK)
        elif name in ("GLOBAL", "INST"):
            text = str(arg).strip()
            parts = text.split(None, 1)
            mod, attr = (parts[0], parts[1]) if len(parts) == 2 else (text, "")
            found.add((mod, attr))
            if name == "INST":
                while stack and stack[-1] is not _MARK:
                    stack.pop()
                if stack and stack[-1] is _MARK:
                    stack.pop()
            stack.append(_OTHER)
        elif name == "STACK_GLOBAL":
            attr_obj = stack.pop() if stack else _OTHER
            mod_obj = stack.pop() if stack else _OTHER
            if isinstance(mod_obj, str) and isinstance(attr_obj, str):
                found.add((mod_obj, attr_obj))
            else:
                found.add(("<UNKNOWN_STACK_GLOBAL>", f"{type(mod_obj).__name__}:{type(attr_obj).__name__}"))
            stack.append(_OTHER)
        elif name in ("EXT1", "EXT2", "EXT4"):
            found.add(("<PICKLE_EXT_REGISTRY>", str(arg)))
            stack.append(_OTHER)
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else _OTHER
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[int(arg)] = stack[-1] if stack else _OTHER
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo.get(int(arg), _OTHER))
        elif name == "DUP":
            stack.append(stack[-1] if stack else _OTHER)
        elif name == "POP":
            if stack:
                stack.pop()
        elif name == "POP_MARK":
            while stack and stack[-1] is not _MARK:
                stack.pop()
            if stack and stack[-1] is _MARK:
                stack.pop()
        elif name in ("TUPLE1",):
            if stack:
                stack.pop()
            stack.append(_OTHER)
        elif name in ("APPEND",):
            if stack:
                stack.pop()
        elif name in ("SETITEM",):
            for _ in range(2):
                if stack:
                    stack.pop()
        elif name in ("TUPLE2", "REDUCE", "NEWOBJ", "BUILD"):
            for _ in range(2):
                if stack:
                    stack.pop()
            stack.append(_OTHER)
        elif name in ("TUPLE3", "NEWOBJ_EX"):
            for _ in range(3):
                if stack:
                    stack.pop()
            stack.append(_OTHER)
        elif name in ("TUPLE", "LIST", "DICT", "FROZENSET", "OBJ", "APPENDS", "SETITEMS", "ADDITEMS"):
            while stack and stack[-1] is not _MARK:
                stack.pop()
            if stack and stack[-1] is _MARK:
                stack.pop()
            if name in ("TUPLE", "LIST", "DICT", "FROZENSET", "OBJ"):
                stack.append(_OTHER)
        elif name in (
            "PROTO",
            "FRAME",
            "STOP",
            "PERSID",
            "BINPERSID",
            "NEXT_BUFFER",
            "READONLY_BUFFER",
        ):
            if name in ("PERSID", "NEXT_BUFFER"):
                stack.append(_OTHER)
        else:
            # Primitive literals push one non-string item onto the symbolic stack
            stack.append(_OTHER)

    return sorted(found)


def _scan_checkpoint_pickle(ckpt_path: Path) -> tuple[bool, list[str], list[str]]:
    """Inspect all pickle streams inside a `.pt` file (zip archive or legacy pickle) before loading."""
    violations: list[str] = []
    observed_globals: set[str] = set()
    try:
        if zipfile.is_zipfile(ckpt_path):
            with zipfile.ZipFile(ckpt_path, "r") as zf:
                pkl_entries = [n for n in zf.namelist() if n.endswith(".pkl")]
                if not pkl_entries:
                    violations.append("zip_checkpoint_missing_pickle_stream")
                    return False, [], violations
                for entry_name in pkl_entries:
                    raw = zf.read(entry_name)
                    for mod, attr in inspect_pickle_globals(raw):
                        observed_globals.add(f"{mod}.{attr}")
                        if (mod, attr) not in ALLOWED_PICKLE_GLOBALS:
                            violations.append(f"disallowed_pickle_global:{entry_name}:{mod}.{attr}")
        else:
            raw = ckpt_path.read_bytes()
            for mod, attr in inspect_pickle_globals(raw):
                observed_globals.add(f"{mod}.{attr}")
                if (mod, attr) not in ALLOWED_PICKLE_GLOBALS:
                    violations.append(f"disallowed_pickle_global:{mod}.{attr}")
    except Exception as exc:
        violations.append(f"pickle_scan_error:{type(exc).__name__}:{exc}")
    return len(violations) == 0, sorted(observed_globals), violations


def _extract_state_dict_from_payload(payload: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    for key in ("state_dict", "policy_state_dict", "model_state_dict", "model", "policy_ema", "policy"):
        val = payload.get(key)
        if isinstance(val, Mapping) and val:
            return val
    if payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        return payload
    return None


def _audit_payload_objects_and_keys(obj: Any, *, path: str = "root", violations: list[str]) -> None:
    """Recursively ensure no forbidden simulator objects or training-only keys exist inside a checkpoint."""
    if isinstance(obj, (ProcessBatch, SimState, ExternalPlantSpec)):
        violations.append(f"forbidden_sim_object:{path}:{type(obj).__name__}")
        return
    cls_name = type(obj).__name__
    cls_mod = getattr(type(obj), "__module__", "") or ""
    if any(cls_mod.startswith(pfx) for pfx in FORBIDDEN_OBJECT_MODULE_PREFIXES):
        violations.append(f"forbidden_object_module:{path}:{cls_mod}.{cls_name}")
        return
    if any(frag in cls_name for frag in FORBIDDEN_OBJECT_CLASS_FRAGMENTS):
        violations.append(f"forbidden_object_class:{path}:{cls_name}")
        return

    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() or obj.is_complex():
            if not bool(torch.isfinite(obj).all().item()):
                violations.append(f"non_finite_tensor:{path}")
        return
    if isinstance(obj, (int, float, str, bytes, bool, type(None))):
        if isinstance(obj, float) and not math.isfinite(obj):
            violations.append(f"non_finite_scalar:{path}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            k_low = k_str.lower()
            if path == "root" and k_low in FORBIDDEN_CHECKPOINT_EXACT_TOP_KEYS:
                violations.append(f"forbidden_top_key:{k_str}")
            for frag in FORBIDDEN_CHECKPOINT_KEY_FRAGMENTS:
                if frag in k_low:
                    violations.append(f"forbidden_key_fragment:{path}.{k_str}(matched={frag})")
                    break
            _audit_payload_objects_and_keys(v, path=f"{path}.{k_str}", violations=violations)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for idx, item in enumerate(obj):
            _audit_payload_objects_and_keys(item, path=f"{path}[{idx}]", violations=violations)
        return
    violations.append(f"unexpected_object_type:{path}:{cls_mod}.{cls_name}")


def audit_checkpoint_purity(
    checkpoint_path: Union[str, Path],
    *,
    controller_type: str = "auto",
) -> dict[str, Any]:
    """Fail-closed checkpoint purity audit (pre-load pickle allowlist, weights_only, tensor finiteness, zero leaks)."""
    p = Path(checkpoint_path).expanduser().resolve()
    violations: list[str] = []
    out: dict[str, Any] = {
        "passed": False,
        "path": str(p),
        "kind": "missing",
        "sha256": None,
        "canonical_tensor_sha256": None,
        "n_tensors": 0,
        "n_params": 0,
        "weights_only_load_ok": False,
        "pickle_globals": [],
        "violations": violations,
    }
    if not p.exists():
        violations.append(f"checkpoint_not_found:{p}")
        return out

    if p.is_dir():
        out["kind"] = "hf_safetensors_dir"
        sf_path = p / "model.safetensors"
        cfg_path = p / "config.json"
        if not sf_path.is_file():
            violations.append("missing_model_safetensors")
        if not cfg_path.is_file():
            violations.append("missing_config_json")
        if violations:
            return out
        out["sha256"] = _file_sha256(sf_path)
        try:
            from safetensors.torch import load_file as load_safetensors

            sd = load_safetensors(str(sf_path), device="cpu")
            cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            violations.append(f"safetensors_load_failed:{type(exc).__name__}:{exc}")
            return out
        out["weights_only_load_ok"] = True
        _audit_payload_objects_and_keys(cfg_doc, path="config", violations=violations)
        _audit_payload_objects_and_keys(sd, path="state_dict", violations=violations)
        if not sd:
            violations.append("empty_state_dict")
        elif all(isinstance(v, torch.Tensor) for v in sd.values()):
            t_sha, n_t, n_p = canonical_tensor_sha256(sd)
            out["canonical_tensor_sha256"] = t_sha
            out["n_tensors"] = n_t
            out["n_params"] = n_p
        out["passed"] = len(violations) == 0
        return out

    out["kind"] = "pytorch_pt"
    out["sha256"] = _file_sha256(p)

    # 1. Static zero-execution pickle global allowlist scan BEFORE calling torch.load!
    pkl_ok, observed_globals, pkl_viols = _scan_checkpoint_pickle(p)
    out["pickle_globals"] = observed_globals
    violations.extend(pkl_viols)
    if not pkl_ok:
        return out

    # 2. Safe weights_only=True load (fail-closed if any arbitrary unpickler hook is required)
    try:
        raw = torch.load(p, map_location="cpu", weights_only=True)
        out["weights_only_load_ok"] = True
    except Exception as exc:
        violations.append(f"weights_only_load_failed:{type(exc).__name__}:{exc}")
        return out

    if not isinstance(raw, Mapping):
        violations.append(f"checkpoint_not_mapping:{type(raw).__name__}")
        return out

    # 3. Recursive key & value audit (forbidden keys, simulator objects, non-finite weights)
    _audit_payload_objects_and_keys(raw, path="root", violations=violations)

    sd = _extract_state_dict_from_payload(raw)
    if sd is None or not sd:
        violations.append("missing_or_empty_state_dict")
    else:
        non_tensors = [str(k) for k, v in sd.items() if not isinstance(v, torch.Tensor)]
        if non_tensors:
            violations.append(f"non_tensor_entries_in_state_dict:{non_tensors[:5]}")
        else:
            t_sha, n_t, n_p = canonical_tensor_sha256(sd)
            out["canonical_tensor_sha256"] = t_sha
            out["n_tensors"] = n_t
            out["n_params"] = n_p

    # 4. Enforce canonical config/state_dict structure for explicit M.6/M.7/M.7-Deep types
    is_m7_deep = is_m7_deep_checkpoint_payload(raw)
    has_m7_deep_cfg = isinstance(raw.get("m7_deep_cfg"), Mapping) or isinstance(raw.get("config"), Mapping)
    if is_m7_deep and (not has_m7_deep_cfg or sd is None):
        violations.append("m7_deep_checkpoint_missing_config_or_state_dict")
    if controller_type == "m7_deep":
        if not is_m7_deep:
            violations.append(f"m7_deep_checkpoint_arch_mismatch:{raw.get('arch')!r}")
    elif controller_type == "m6":
        if (not is_m7_deep) and ("config" not in raw or "state_dict" not in raw):
            violations.append("m6_checkpoint_missing_config_or_state_dict")
    elif controller_type == "m7" and ("config" not in raw or "state_dict" not in raw):
        violations.append("m7_checkpoint_missing_config_or_state_dict")

    out["passed"] = len(violations) == 0
    return out


def _load_certification_controller(
    checkpoint_path: Union[str, Path],
    *,
    controller_type: str = "auto",
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
) -> tuple[Any, str, dict[str, Any]]:
    """Load candidate deploy controller with native auto-detection for `M7DeepPolicy` checkpoints."""
    p = Path(checkpoint_path).expanduser().resolve()
    if p.is_file() and controller_type in ("auto", "m7_deep", "m6"):
        raw = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(raw, Mapping) and is_m7_deep_checkpoint_payload(raw):
            ctl = AIOM6PublicController.from_checkpoint(
                p, device=device, units=units, weights_only=True
            )
            return ctl, "public", {
                "name": str(ctl.checkpoint_meta.get("model_name") or "AIO M.7.Deep"),
                "class": type(ctl).__name__,
                "type": "m7_deep",
                "arch": str(ctl.checkpoint_meta.get("arch") or ""),
                "params": int(ctl.checkpoint_meta.get("params") or 0),
                "source": str(p),
                "privileged": False,
            }
        if controller_type == "m7_deep":
            got_arch = raw.get("arch") if isinstance(raw, Mapping) else type(raw).__name__
            raise ValueError(f"Checkpoint {p} is not an M7DeepPolicy checkpoint (arch={got_arch!r})")
    return load_bench_v2_controller(
        ckpt=checkpoint_path,
        controller_type=controller_type,  # type: ignore[arg-type]
        device=device,
        units=units,
    )


def audit_deploy_ast(
    controller_type: str = "auto",
    *,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Static AST zero-formula, zero-leakage, and Python 3.10+ syntax audit of deploy modules."""
    target_files: list[str] = [
        "aio/m6/model.py",
        "aio/m6/controller.py",
        "aio/m4/control_v1.py",
    ]
    for extra_rel in (
        "aio/m6/edge_pipe_v2.py",
        "aio/m6/latent_coord_v2.py",
        "aio/m7/deep_policy.py",
    ):
        if controller_type == "m7_deep" or (repo_root / extra_rel).is_file():
            target_files.append(extra_rel)
    if controller_type in ("auto", "m7") and (repo_root / "aio/m7/model.py").is_file():
        target_files.extend(["aio/m7/model.py", "aio/m7/controller.py"])

    violations: list[str] = []
    audited_files: list[str] = []

    for rel in target_files:
        fpath = repo_root / rel
        if not fpath.is_file():
            violations.append(f"missing_deploy_module:{rel}")
            continue
        audited_files.append(rel)
        src = fpath.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        except SyntaxError as exc:
            violations.append(f"py310_syntax_error:{rel}:{exc}")
            continue

        # Check all imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    low = alias.name.lower()
                    for bad in FORBIDDEN_DEPLOY_IMPORT_TOKENS:
                        if bad in low:
                            violations.append(f"forbidden_import:{rel}:{alias.name}(matched={bad})")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                for bad in FORBIDDEN_DEPLOY_IMPORT_TOKENS:
                    if bad in mod:
                        violations.append(f"forbidden_import_from:{rel}:{node.module}(matched={bad})")
                for alias in node.names:
                    low = alias.name.lower()
                    if alias.name in FORBIDDEN_DEPLOY_IDENTIFIERS:
                        violations.append(f"forbidden_import_identifier:{rel}:{node.module}.{alias.name}")
                    for bad in FORBIDDEN_DEPLOY_IMPORT_TOKENS:
                        if bad in low:
                            violations.append(f"forbidden_import_symbol:{rel}:{node.module}.{alias.name}(matched={bad})")
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in FORBIDDEN_DEPLOY_IDENTIFIERS:
                    violations.append(f"forbidden_formula_or_dispatch_definition:{rel}:{node.name}")
            elif isinstance(node, (ast.Name, ast.Attribute)):
                ident = node.id if isinstance(node, ast.Name) else node.attr
                if ident in FORBIDDEN_DEPLOY_IDENTIFIERS:
                    violations.append(f"forbidden_formula_or_dispatch_identifier:{rel}:{ident}")

        # Inside deploy controller modules, also forbid referencing train-only M6AuxPhysicsHeads / AuxWorldHeadsM2
        if rel.endswith("controller.py") or rel.endswith("control_v1.py"):
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in ("M6AuxPhysicsHeads", "AuxWorldHeadsM2", "M6PrivTeacher"):
                    violations.append(f"forbidden_train_only_class_in_controller:{rel}:{node.id}")

    return {
        "passed": len(violations) == 0,
        "audited_files": audited_files,
        "violations": violations,
    }


def _resolve_policy_module(ctl: Any) -> Optional[nn.Module]:
    for attr in ("policy", "net"):
        mod = getattr(ctl, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def audit_controller_attributes(ctl: Any) -> dict[str, Any]:
    """Verify controller `PRIVILEGED` is non-privileged, zero simulator references, and zero formula/privileged attributes."""
    violations: list[str] = []

    has_priv = hasattr(ctl, "PRIVILEGED")
    priv_attr = getattr(ctl, "PRIVILEGED", False)
    if priv_attr is not False:
        violations.append(f"privileged_flag_not_false:{priv_attr!r}")
    elif isinstance(ctl, (AIOM6PublicController, AIOM7PublicController)) and not has_priv:
        violations.append("missing_explicit_privileged_flag")

    sim_hit_hf = _contains_forbidden_ref(ctl)
    if sim_hit_hf is not None:
        violations.append(f"hflash_forbidden_ref:{sim_hit_hf}")

    sim_hit_ext = _check_sim_isolation(ctl)
    if sim_hit_ext is not None:
        violations.append(f"sim_isolation_ref:{sim_hit_ext}")

    # Inspect direct controller instance attributes
    if hasattr(ctl, "__dict__"):
        for attr_name, val in vars(ctl).items():
            tokens = _tokenize_identifier(attr_name)
            bad_toks = sorted(tokens & FORBIDDEN_CONTROLLER_ATTR_TOKENS)
            if bad_toks:
                violations.append(f"forbidden_controller_attr:{attr_name}(tokens={bad_toks})")
            if val is not None:
                v_cls = type(val).__name__
                v_mod = getattr(type(val), "__module__", "") or ""
                if any(v_mod.startswith(pfx) for pfx in FORBIDDEN_OBJECT_MODULE_PREFIXES):
                    violations.append(f"forbidden_attr_module:{attr_name}:{v_mod}.{v_cls}")
                if any(frag in v_cls for frag in FORBIDDEN_OBJECT_CLASS_FRAGMENTS):
                    violations.append(f"forbidden_attr_class:{attr_name}:{v_cls}")

    # Inspect underlying neural policy submodules (if any)
    policy_mod = _resolve_policy_module(ctl)
    if isinstance(policy_mod, nn.Module):
        for mod_name, submod in policy_mod.named_modules():
            if mod_name:
                m_tokens = _tokenize_identifier(mod_name)
                bad_m_toks = sorted(m_tokens & FORBIDDEN_CONTROLLER_ATTR_TOKENS)
                if bad_m_toks:
                    violations.append(f"forbidden_policy_submodule:{mod_name}(tokens={bad_m_toks})")
            s_cls = type(submod).__name__
            if any(frag in s_cls for frag in FORBIDDEN_OBJECT_CLASS_FRAGMENTS):
                violations.append(f"forbidden_policy_submodule_class:{mod_name}:{s_cls}")

    return {
        "passed": len(violations) == 0,
        "controller_class": f"{type(ctl).__module__}.{type(ctl).__qualname__}",
        "privileged": priv_attr,
        "forbidden_sim_ref": sim_hit_ext or sim_hit_hf,
        "violations": violations,
    }


def _make_synthetic_public_obs(
    batch_size: int = 2,
    ncv: int = 4,
    nmv: int = 2,
    *,
    device: str = "cpu",
    step_idx: int = 0,
    write_auth: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Build a purely synthetic public `Obs` dict (zero simulator/eval seeds touched)."""
    dev = torch.device(device)
    b, c, m = int(batch_size), int(ncv), int(nmv)
    shift = 0.05 * float(step_idx)
    cv_val = torch.linspace(48.0, 52.0, c, device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1).clone() + shift
    mv_pos = torch.full((b, m), 50.0, device=dev, dtype=torch.float32)
    pair = torch.zeros((b, c, m), device=dev, dtype=torch.float32)
    pair[:, 0, 0] = 1.0
    if c > 1 and m > 1:
        pair[:, 1, 1] = 1.0
    gs = torch.ones((b, m), device=dev, dtype=torch.float32)
    if m > 1:
        gs[:, 1] = -1.0
    pair_sign = pair * gs[:, None, :]
    obs: dict[str, Any] = {
        "cv_value": cv_val,
        "cv_prev": cv_val - 0.02,
        "cv_target": torch.full((b, c), 50.0, device=dev, dtype=torch.float32),
        "cv_prev_target": torch.full((b, c), 50.0, device=dev, dtype=torch.float32),
        "cv_lo": torch.full((b, c), 40.0, device=dev, dtype=torch.float32),
        "cv_hi": torch.full((b, c), 60.0, device=dev, dtype=torch.float32),
        "cv_band": torch.full((b, c), 2.0, device=dev, dtype=torch.float32),
        "cv_tol": torch.full((b, c), 2.0, device=dev, dtype=torch.float32),
        "cv_mask": torch.ones((b, c), device=dev, dtype=torch.float32),
        "cv_is_tracked": torch.ones((b, c), device=dev, dtype=torch.float32),
        "cv_is_zone": torch.zeros((b, c), device=dev, dtype=torch.float32),
        "cv_is_dv": torch.zeros((b, c), device=dev, dtype=torch.float32),
        "cv_known": torch.ones((b, c), device=dev, dtype=torch.float32),
        "cv_age": torch.zeros((b, c), device=dev, dtype=torch.float32),
        "cv_priority": torch.ones((b, c), device=dev, dtype=torch.float32),
        "mv_pos": mv_pos,
        "mv_prev_pos": mv_pos.clone(),
        "mv_lo": torch.full((b, m), 0.0, device=dev, dtype=torch.float32),
        "mv_hi": torch.full((b, m), 100.0, device=dev, dtype=torch.float32),
        "mv_slew": torch.full((b, m), 5.0, device=dev, dtype=torch.float32),
        "mv_slew_nom": torch.full((b, m), 5.0, device=dev, dtype=torch.float32),
        "mv_mask": torch.ones((b, m), device=dev, dtype=torch.float32),
        "mv_achieved": mv_pos.clone(),
        "mv_ach_known": torch.ones((b, m), device=dev, dtype=torch.float32),
        "mv_sat": torch.zeros((b, m), device=dev, dtype=torch.float32),
        "mv_confirmed": torch.ones((b, m), device=dev, dtype=torch.float32),
        "pairing": pair,
        "pair_sign": pair_sign,
        "gain_sign": gs,
        "dt": torch.full((b,), 10.0, device=dev, dtype=torch.float32),
    }
    if write_auth is not None:
        obs["mv_write_auth"] = write_auth.to(device=dev, dtype=torch.float32)
    return obs


def _make_synthetic_control_v1_point_table() -> dict[str, Any]:
    """Minimal pure-control `aio.control/v1` point table with 2 CVs and 2 MVs (direct + pid_sp)."""
    return {
        "version": INTERFACE_VERSION,
        "id": "cert_synthetic_unit",
        "revision": "rev-1",
        "period_s": 10.0,
        "max_age_s": 60.0,
        "ttl_s": 20.0,
        "cv": {
            "cv_temp": {
                "pv": "TIC101.PV",
                "unit": "C",
                "range": [0.0, 200.0],
                "target": 100.0,
                "tolerance": 2.0,
                "limits": {"low": 20.0, "high": 180.0},
                "priority": 1.0,
            },
            "cv_press": {
                "pv": "PIC102.PV",
                "unit": "kPa",
                "range": [0.0, 500.0],
                "zone": {"low": 200.0, "high": 260.0},
                "tolerance": 5.0,
                "limits": {"low": 50.0, "high": 450.0},
                "priority": 1.0,
            },
        },
        "mv": {
            "mv_valve": {
                "kind": "direct",
                "command": "FV101.OUT",
                "applied": "FV101.OUT",
                "actual": "FV101.POS",
                "unit": "%",
                "range": [0.0, 100.0],
                "limits": {"low": 5.0, "high": 95.0},
                "max_step": 5.0,
            },
            "mv_sp": {
                "kind": "pid_sp",
                "command": "FIC102.SP",
                "applied": "FIC102.SP",
                "actual": "FIC102.PV",
                "unit": "t/h",
                "range": [0.0, 100.0],
                "limits": {"low": 10.0, "high": 90.0},
                "max_step": 4.0,
            },
        },
        "links": [
            {"from": "mv_valve", "to": "cv_temp", "direction": "negative", "connected": True},
            {"from": "mv_sp", "to": "cv_press", "direction": "positive", "connected": True},
        ],
    }


def _make_synthetic_control_v1_events(ts: datetime, *, seq_base: int, write_allowed_mv0: bool = True) -> list[dict[str, Any]]:
    iso = ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    evs = [
        {"signal": "cv_temp.pv", "value": 104.5, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "cv_press.pv", "value": 240.0, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_valve.applied", "value": 50.0, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_valve.actual", "value": 50.0, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_valve.write_allowed", "value": bool(write_allowed_mv0), "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_valve.mode", "value": "auto" if write_allowed_mv0 else "manual", "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_sp.applied", "value": 45.0, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_sp.actual", "value": 45.0, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_sp.write_allowed", "value": True, "quality": "good", "sampled_at": iso, "available_at": iso},
        {"signal": "mv_sp.mode", "value": "auto", "quality": "good", "sampled_at": iso, "available_at": iso},
    ]
    for idx, ev in enumerate(evs):
        ev["sequence"] = seq_base + idx
    return evs


def audit_controller_contract(
    ctl: Any,
    *,
    controller_type: str = "auto",
    device: str = "cpu",
) -> dict[str, Any]:
    """Runtime audit of attribute isolation, single-forward-pass compliance, write-auth clip, and `aio.control/v1`."""
    violations: list[str] = []

    # 1. Attribute & object-graph isolation BEFORE reset
    attr_audit_fresh = audit_controller_attributes(ctl)
    if not attr_audit_fresh["passed"]:
        violations.extend(f"fresh:{v}" for v in attr_audit_fresh["violations"])

    # 2. Single-forward-pass compliance on synthetic public Obs
    policy_mod = _resolve_policy_module(ctl)
    forward_attr_name: Optional[str] = None
    if isinstance(policy_mod, nn.Module):
        for cand_attr in ("step", "forward_step", "forward"):
            if callable(getattr(policy_mod, cand_attr, None)):
                forward_attr_name = cand_attr
                break

    call_counts: list[int] = []
    write_auth_zeroed_ok: Optional[bool] = None
    if forward_attr_name is None:
        violations.append("missing_neural_policy_module_on_controller")
    else:
        orig_fn = getattr(policy_mod, forward_attr_name)
        counter = {"n": 0}

        def _counted_forward(*args: Any, **kwargs: Any) -> Any:
            counter["n"] += 1
            return orig_fn(*args, **kwargs)

        setattr(policy_mod, forward_attr_name, _counted_forward)
        try:
            spec = PublicSpec(ncv=4, nmv=2, dt=10.0, units="physical", paired=True)
            ctl.reset(spec)
            after_reset_ref = _check_sim_isolation(ctl)
            if after_reset_ref is not None:
                violations.append(f"after_reset_sim_ref:{after_reset_ref}")

            for k in range(2):
                counter["n"] = 0
                obs_k = _make_synthetic_public_obs(2, 4, 2, device=device, step_idx=k)
                act_k = ctl.act(obs_k)
                call_counts.append(int(counter["n"]))
                a_t = act_k if isinstance(act_k, torch.Tensor) else torch.as_tensor(act_k)
                if tuple(a_t.shape) != (2, 2):
                    violations.append(f"unexpected_action_shape:tick={k}:got={tuple(a_t.shape)}")
                if not bool(torch.isfinite(a_t).all().item()):
                    violations.append(f"non_finite_action:tick={k}")
                elif float(a_t.abs().max().item()) > 1.0 + 1e-5:
                    violations.append(f"action_out_of_bounds:tick={k}:max={float(a_t.abs().max().item()):.4f}")

            if call_counts != [1, 1]:
                violations.append(f"single_forward_pass_violated:calls_per_tick={call_counts}")

            # Verify write-authority revocation zeroes unauthorized channels on M.6 / M.7
            if isinstance(ctl, (AIOM6PublicController, AIOM7PublicController)):
                counter["n"] = 0
                wa = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
                obs_wa = _make_synthetic_public_obs(2, 4, 2, device=device, step_idx=2, write_auth=wa)
                act_wa = ctl.act(obs_wa)
                if counter["n"] != 1:
                    violations.append(f"write_auth_tick_forward_pass_count:{counter['n']}")
                wa_zero_ok = (abs(float(act_wa[0, 0].item())) <= 1e-9) and (abs(float(act_wa[1, 1].item())) <= 1e-9)
                write_auth_zeroed_ok = bool(wa_zero_ok)
                if not wa_zero_ok:
                    violations.append(
                        f"write_auth_revocation_leaked_move:u0_mv0={float(act_wa[0, 0].item())},u1_mv1={float(act_wa[1, 1].item())}"
                    )

            after_act_ref = _check_sim_isolation(ctl)
            if after_act_ref is not None:
                violations.append(f"after_act_sim_ref:{after_act_ref}")
        finally:
            setattr(policy_mod, forward_attr_name, orig_fn)

    # 3. `aio.control/v1` contract verification (forbidden commercial fields, capabilities, idempotency, single pass)
    v1_audit: dict[str, Any] = {
        "checked": False,
        "native_session": False,
        "passed": False,
        "forbidden_economic_fields_rejected": False,
        "idempotent": None,
        "write_revoke_enforced": None,
        "forward_passes_per_suggest": [],
        "violations": [],
    }
    v1_viols: list[str] = v1_audit["violations"]

    pt_clean = _make_synthetic_control_v1_point_table()
    # Commercial / economic dispatch fields MUST be rejected explicitly per Constitution §2.1 & §2.3
    rejected_all = True
    for bad_field, bad_val in (("price", 42.0), ("work_order", {"strict_delivery": True})):
        pt_bad = dict(pt_clean)
        pt_bad[bad_field] = bad_val
        try:
            ControlV1Session(pt_bad, decision_mode="shadow")
            rejected_all = False
            v1_viols.append(f"control_v1_accepted_forbidden_field:{bad_field}")
        except ValueError:
            pass
    v1_audit["forbidden_economic_fields_rejected"] = rejected_all

    if isinstance(policy_mod, (M6Policy, M7Policy)):
        v1_audit["checked"] = True
        v1_audit["native_session"] = True
        sess_cls = AIOM6ControlV1Session if isinstance(policy_mod, M6Policy) else AIOM7ControlV1Session
        fwd_name = "step" if isinstance(policy_mod, M6Policy) else "forward_step"
        orig_v1_fwd = getattr(policy_mod, fwd_name)
        v1_cnt = {"n": 0}

        def _v1_counted(*args: Any, **kwargs: Any) -> Any:
            v1_cnt["n"] += 1
            return orig_v1_fwd(*args, **kwargs)

        setattr(policy_mod, fwd_name, _v1_counted)
        try:
            session = sess_cls(pt_clean, policy=policy_mod, device=device, decision_mode="shadow")
            if getattr(session, "PRIVILEGED", True) is not False:
                v1_viols.append("control_v1_session_privileged_not_false")
            if _check_sim_isolation(session) is not None:
                v1_viols.append(f"control_v1_session_sim_ref:{_check_sim_isolation(session)}")
            caps = getattr(session, "capabilities", None)
            if caps is None or getattr(caps, "interface_version", None) != INTERFACE_VERSION:
                v1_viols.append("control_v1_missing_or_invalid_capabilities")

            t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
            session.ingest(_make_synthetic_control_v1_events(t0, seq_base=1, write_allowed_mv0=True))
            v1_cnt["n"] = 0
            dec0 = session.suggest(t0)
            c0 = int(v1_cnt["n"])
            v1_cnt["n"] = 0
            dec0_repeat = session.suggest(t0)
            c0_rep = int(v1_cnt["n"])

            t1 = t0 + timedelta(seconds=10.0)
            session.ingest(_make_synthetic_control_v1_events(t1, seq_base=20, write_allowed_mv0=False))
            v1_cnt["n"] = 0
            dec1 = session.suggest(t1)
            c1 = int(v1_cnt["n"])

            v1_audit["forward_passes_per_suggest"] = [c0, c0_rep, c1]
            v1_audit["idempotent"] = bool(dec0 == dec0_repeat)
            if dec0.get("interface_version") != INTERFACE_VERSION:
                v1_viols.append(f"control_v1_bad_interface_version:{dec0.get('interface_version')!r}")
            if dec0 != dec0_repeat:
                v1_viols.append("control_v1_suggest_not_idempotent")
            if [c0, c0_rep, c1] != [1, 0, 1]:
                v1_viols.append(f"control_v1_forward_pass_violation:{[c0, c0_rep, c1]}")

            mv0_dec1 = (dec1.get("moves") or {}).get("mv_valve") or {}
            mv0_revoked_ok = (mv0_dec1.get("status") != "suggest") and (
                mv0_dec1.get("delta") in (None, 0.0) or abs(float(mv0_dec1.get("delta", 0.0))) <= 1e-9
            )
            v1_audit["write_revoke_enforced"] = bool(mv0_revoked_ok)
            if not mv0_revoked_ok:
                v1_viols.append(f"control_v1_write_revoke_failed:{mv0_dec1}")
        except Exception as exc:
            v1_viols.append(f"control_v1_session_error:{type(exc).__name__}:{exc}")
        finally:
            setattr(policy_mod, fwd_name, orig_v1_fwd)
        v1_audit["passed"] = len(v1_viols) == 0
    else:
        # Legacy M.2 or custom PublicController: schema contract rejection still verified
        v1_audit["checked"] = True
        v1_audit["native_session"] = False
        v1_audit["passed"] = bool(rejected_all and len(v1_viols) == 0)

    if not v1_audit["passed"]:
        violations.extend(f"control_v1:{v}" for v in v1_viols)

    return {
        "passed": len(violations) == 0,
        "attribute_isolation": attr_audit_fresh,
        "forward_method": forward_attr_name,
        "forward_passes_per_tick": call_counts,
        "single_forward_pass_ok": call_counts == [1, 1],
        "write_auth_zeroed_ok": write_auth_zeroed_ok,
        "control_v1": v1_audit,
        "violations": violations,
    }


def run_gate1_purity_and_contract(
    checkpoint_path: Optional[Union[str, Path]] = None,
    *,
    controller_type: str = "auto",
    device: str = "cpu",
    ctl: Any = None,
    ctl_meta: Optional[Mapping[str, Any]] = None,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Run Gate 1: Checkpoint Purity + Static AST Zero-Formula + Controller & `aio.control/v1` Audit."""
    t0 = time.perf_counter()
    violations: list[str] = []

    ast_audit = audit_deploy_ast(controller_type=controller_type, repo_root=repo_root)
    if not ast_audit["passed"]:
        violations.extend(f"ast:{v}" for v in ast_audit["violations"])

    ckpt_audit: Optional[dict[str, Any]] = None
    loaded_ctl = ctl
    loaded_meta = dict(ctl_meta) if ctl_meta is not None else {}

    if checkpoint_path is not None:
        ckpt_audit = audit_checkpoint_purity(checkpoint_path, controller_type=controller_type)
        if not ckpt_audit["passed"]:
            violations.extend(f"ckpt:{v}" for v in ckpt_audit["violations"])
        elif loaded_ctl is None:
            try:
                loaded_ctl, _mode, loaded_meta = _load_certification_controller(
                    checkpoint_path,
                    controller_type=controller_type,
                    device=device,
                    units="physical",
                )
            except Exception as exc:
                violations.append(f"controller_load_failed:{type(exc).__name__}:{exc}")

    contract_audit: Optional[dict[str, Any]] = None
    if loaded_ctl is not None:
        contract_audit = audit_controller_contract(
            loaded_ctl,
            controller_type=str(loaded_meta.get("type", controller_type)),
            device=device,
        )
        if not contract_audit["passed"]:
            violations.extend(f"contract:{v}" for v in contract_audit["violations"])

    passed = len(violations) == 0 and ast_audit["passed"] and (
        ckpt_audit is None or ckpt_audit["passed"]
    ) and (
        contract_audit is None or contract_audit["passed"]
    )

    return {
        "gate": "gate1_purity_and_contract",
        "status": "PASS" if passed else "FAIL",
        "passed": bool(passed),
        "checkpoint_provided": checkpoint_path is not None,
        "controller_meta": loaded_meta,
        "ast_zero_formula": ast_audit,
        "checkpoint_purity": ckpt_audit,
        "controller_contract": contract_audit,
        "violations": violations,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# Gate 2: `hflash.conform()` 7/7 + Locked Reference Hash & Schema Verification
# ==============================================================================
def verify_locked_references(
    *,
    bench_v2_refs_path: Path = BENCH_V2_REFS_PATH,
    dev_bench_refs_path: Path = DEV_BENCH_REFS_PATH,
    expected_sha256: Mapping[str, str] = LOCKED_REFERENCE_SHA256,
) -> dict[str, Any]:
    """Verify exact SHA-256, schema, anchors, and seed-disjointness of all locked reference files."""
    violations: list[str] = []
    files_report: dict[str, dict[str, Any]] = {}

    file_targets = (
        ("aio/bench_v2_refs.json", Path(bench_v2_refs_path)),
        ("aio/m4/dev_bench_refs.json", Path(dev_bench_refs_path)),
    )
    for rel_key, fpath in file_targets:
        entry: dict[str, Any] = {
            "path": str(fpath),
            "exists": fpath.is_file(),
            "expected_sha256": expected_sha256.get(rel_key),
            "actual_sha256": None,
            "sha256_match": False,
            "schema_ok": False,
        }
        if not fpath.is_file():
            violations.append(f"missing_ref_file:{rel_key}")
            files_report[rel_key] = entry
            continue
        actual_sha = _file_sha256(fpath)
        entry["actual_sha256"] = actual_sha
        exp_sha = expected_sha256.get(rel_key)
        entry["sha256_match"] = bool(exp_sha is not None and actual_sha == exp_sha)
        if not entry["sha256_match"]:
            violations.append(f"ref_sha256_mismatch:{rel_key}:expected={exp_sha},actual={actual_sha}")
        files_report[rel_key] = entry

    # Validate Bench v2 refs schema, anchors & v1 manifest alignment
    bench_v2_meta: dict[str, Any] = {}
    if files_report["aio/bench_v2_refs.json"]["exists"]:
        try:
            bv2 = load_bench_v2_refs(bench_v2_refs_path)
            comp = bv2.get("composite_11_track") or {}
            tracks = bv2.get("tracks") or {}
            arch_v1 = bv2.get("archived_v1_tracks") or {}
            v1_manifest = OFFICIAL_FROZEN_EVAL_MANIFESTS[OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION]

            schema_issues: list[str] = []
            if bv2.get("schema") != BENCH_V2_REFS_SCHEMA:
                schema_issues.append(f"bad_schema:{bv2.get('schema')!r}")
            for tname in V2_NEW_TRACKS:
                tr = tracks.get(tname)
                if not isinstance(tr, Mapping):
                    schema_issues.append(f"missing_v2_track:{tname}")
                    continue
                for req_k in ("hold_losses", "oracle_losses", "tau_floor", "batch_sha256"):
                    if req_k not in tr:
                        schema_issues.append(f"missing_field:{tname}.{req_k}")
            for v1_k in V1_CORE_6_TRACKS + ("unpaired-12x5",):
                a_entry = arch_v1.get(v1_k)
                if not isinstance(a_entry, Mapping):
                    schema_issues.append(f"missing_archived_v1_track:{v1_k}")
                elif a_entry.get("batch_sha256") != v1_manifest[v1_k]["batch_sha256"]:
                    schema_issues.append(f"v1_batch_sha256_mismatch:{v1_k}")

            op_11 = comp.get("v2_overall_11_mean")
            mpc_8 = comp.get("mpc_comparable_mean")
            if not (_is_finite_num(op_11) and abs(float(op_11) - OMNIPLAN_BENCH_V2_OVERALL_11) <= 1e-2):
                schema_issues.append(f"unexpected_omniplan_overall_11:{op_11!r}")
            if not (_is_finite_num(mpc_8) and abs(float(mpc_8) - STATIC_MPC_BENCH_V2_PAIRED_8) <= 1e-2):
                schema_issues.append(f"unexpected_static_mpc_paired_8:{mpc_8!r}")

            files_report["aio/bench_v2_refs.json"]["schema_ok"] = len(schema_issues) == 0
            violations.extend(f"bench_v2_refs:{x}" for x in schema_issues)
            bench_v2_meta = {
                "schema": bv2.get("schema"),
                "omniplan_overall_11": op_11,
                "static_mpc_paired_8": mpc_8,
                "omniplan_safe_pct": comp.get("mean_safe_pct"),
            }
        except Exception as exc:
            violations.append(f"bench_v2_refs_parse_error:{type(exc).__name__}:{exc}")

    # Validate DEV bench refs schema, modes & hold_pre32 quiet33/active25 mask
    dev_refs_meta: dict[str, Any] = {}
    if files_report["aio/m4/dev_bench_refs.json"]["exists"]:
        try:
            drefs = load_dev_bench_refs(dev_bench_refs_path)
            dev_issues: list[str] = []
            if drefs.get("schema") != "aio-dev-bench-refs/1.0":
                dev_issues.append(f"bad_schema:{drefs.get('schema')!r}")
            if drefs.get("pure_dev_only") is not True or drefs.get("frozen_eval_touched") is not False:
                dev_issues.append("anti_overfit_flags_invalid")
            modes = drefs.get("modes") or {}
            for mkey in ("screen_384", "full_720"):
                if not isinstance(modes.get(mkey), Mapping):
                    dev_issues.append(f"missing_mode:{mkey}")
            mask = load_hold_pre32_mask(dev_bench_refs_path)
            n_quiet = sum(1 for v in mask.values() for b in v if b)
            n_active = sum(1 for v in mask.values() for b in v if not b)
            if (n_quiet, n_active) != (33, 25):
                dev_issues.append(f"unexpected_hold_split_counts:quiet={n_quiet},active={n_active}")
            files_report["aio/m4/dev_bench_refs.json"]["schema_ok"] = len(dev_issues) == 0
            violations.extend(f"dev_bench_refs:{x}" for x in dev_issues)
            dev_refs_meta = {
                "schema": drefs.get("schema"),
                "quiet33_count": n_quiet,
                "active25_count": n_active,
                "omniplan_full720_score": ((modes.get("full_720") or {}).get("summary") or {}).get("omniplan_score"),
                "omniplan_full720_safe_pct": ((modes.get("full_720") or {}).get("summary") or {}).get("omniplan_safe_pct"),
            }
        except Exception as exc:
            violations.append(f"dev_bench_refs_parse_error:{type(exc).__name__}:{exc}")

    # Seed disjointness checks across DEV, DEV v2, and Official Bench v2
    seed_audits: dict[str, Any] = {}
    for label, fn in (
        ("dev_diag_720", verify_dev_diag_disjointness),
        ("dev_v2", verify_dev_v2_disjointness),
        ("bench_v2", verify_bench_v2_seed_disjointness),
    ):
        try:
            seed_audits[label] = {"passed": True, "summary": fn()}
        except Exception as exc:
            seed_audits[label] = {"passed": False, "error": str(exc)}
            violations.append(f"seed_disjointness_failed:{label}:{exc}")

    passed = len(violations) == 0
    return {
        "passed": passed,
        "files": files_report,
        "bench_v2_anchors": bench_v2_meta,
        "dev_refs_anchors": dev_refs_meta,
        "seed_disjointness": seed_audits,
        "violations": violations,
    }


def run_gate2_conform_and_refs(
    *,
    conform_steps: int = 24,
    bench_v2_refs_path: Path = BENCH_V2_REFS_PATH,
    dev_bench_refs_path: Path = DEV_BENCH_REFS_PATH,
    expected_sha256: Mapping[str, str] = LOCKED_REFERENCE_SHA256,
) -> dict[str, Any]:
    """Run Gate 2: `hflash.conform()` 7/7 + Locked Reference File SHA-256 & Schema Audit."""
    t0 = time.perf_counter()
    violations: list[str] = []

    conform_gates = hflash_conform(steps=int(conform_steps))
    conform_rows = [
        {
            "name": g.name,
            "passed": bool(g.passed),
            "detail": g.detail,
            "elapsed_s": round(float(g.elapsed_s), 3),
        }
        for g in conform_gates
    ]
    n_passed = sum(1 for g in conform_rows if g["passed"])
    n_total = len(conform_rows)
    conform_ok = (n_total == 7) and (n_passed == 7)
    if not conform_ok:
        failed_names = [g["name"] for g in conform_rows if not g["passed"]]
        violations.append(f"hflash_conform_failed:{n_passed}/{n_total}:failed={failed_names}")

    refs_audit = verify_locked_references(
        bench_v2_refs_path=bench_v2_refs_path,
        dev_bench_refs_path=dev_bench_refs_path,
        expected_sha256=expected_sha256,
    )
    if not refs_audit["passed"]:
        violations.extend(refs_audit["violations"])

    passed = bool(conform_ok and refs_audit["passed"])
    return {
        "gate": "gate2_conform_and_refs",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "conform": {
            "passed": conform_ok,
            "passed_count": n_passed,
            "total_count": n_total,
            "gates": conform_rows,
        },
        "references": refs_audit,
        "violations": violations,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# Gate 3: Legacy 720-Step Full DEV & 9-Track Pure-DEV v2
# ==============================================================================
def _compute_dev_track_tail_and_raw_j(
    dev_v2_report: Mapping[str, Any],
    dev_refs: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute exact per-track `bench_score`, `safe_pct`, `mean_raw_loss`, and `worst_10pct_raw_recovery`."""
    details = dev_v2_report.get("details") or {}
    tracks_summary = dev_v2_report.get("tracks") or {}
    legacy_rep = details.get("legacy_720") or {}
    legacy_cfg = legacy_rep.get("config") or {}
    mode_key = resolve_dev_bench_mode(
        steps=legacy_cfg.get("steps"),
        n_scale=legacy_cfg.get("n_scale"),
    )
    ref_suites = ((dev_refs.get("modes") or {}).get(mode_key) or {}).get("suites") or {}

    per_track: dict[str, dict[str, Any]] = {}

    # Legacy 6 suites
    legacy_suites = legacy_rep.get("suites") or {}
    for sname in DEV_V1_SCORED_TRACKS:
        tr_meta = tracks_summary.get(sname) or {}
        sres = legacy_suites.get(sname) or {}
        sref = ref_suites.get(sname) or {}
        mean_j: Optional[float] = None
        w10_raw: Optional[float] = None

        if sname == "dev-blind-12x5":
            arms = sres.get("arms") or {}
            ref_arms = sref.get("arms") or {}
            arm_j_vals: list[float] = []
            arm_w10_vals: list[float] = []
            for aname in BLIND_PRIMARY_ARMS:
                ul = _extract_unit_scored_losses(arms.get(aname) or {})
                aref = ref_arms.get(aname) or {}
                hl, ol = aref.get("hold_losses"), aref.get("oracle_losses")
                if ul and isinstance(hl, list) and isinstance(ol, list) and len(ul) == len(hl) == len(ol):
                    sc = score_per_unit_v2(ul, hl, ol, tau_floor=aref.get("tau_floor"))
                    arm_j_vals.append(float(sc["mean_raw_loss"]))
                    arm_w10_vals.append(float(sc["worst_10pct_raw_recovery"]))
            if arm_j_vals:
                mean_j = round(float(np.mean(arm_j_vals)), 6)
            if arm_w10_vals:
                w10_raw = round(float(min(arm_w10_vals)), 4)
        else:
            ul = _extract_unit_scored_losses(sres)
            hl, ol = sref.get("hold_losses"), sref.get("oracle_losses")
            if ul and isinstance(hl, list) and isinstance(ol, list) and len(ul) == len(hl) == len(ol):
                sc = score_per_unit_v2(ul, hl, ol, tau_floor=sref.get("tau_floor"))
                mean_j = float(sc["mean_raw_loss"])
                w10_raw = float(sc["worst_10pct_raw_recovery"])

        per_track[sname] = {
            "group": "legacy_v1",
            "bench_score": tr_meta.get("bench_score"),
            "safe_pct": tr_meta.get("safe_pct"),
            "mean_raw_loss": mean_j,
            "worst_10pct_raw_recovery": w10_raw,
            "n_units": tr_meta.get("n_units"),
        }

    # Track 7: dev-siso-1x1
    siso_det = details.get("dev_siso_1x1") or {}
    siso_units = siso_det.get("units") or []
    siso_w10: Optional[float] = None
    if siso_units:
        sc_siso = score_per_unit_v2(
            [float(u["loss"]) for u in siso_units],
            [float(u["hold_loss"]) for u in siso_units],
            [float(u["oracle_loss"]) for u in siso_units],
            tau_floor=siso_det.get("tau_floor"),
        )
        siso_w10 = float(sc_siso["worst_10pct_raw_recovery"])
    per_track["dev-siso-1x1"] = {
        "group": "new3_v2",
        "bench_score": (tracks_summary.get("dev-siso-1x1") or {}).get("bench_score"),
        "safe_pct": (tracks_summary.get("dev-siso-1x1") or {}).get("safe_pct"),
        "mean_raw_loss": siso_det.get("mean_loss"),
        "worst_10pct_raw_recovery": siso_w10,
        "n_units": (tracks_summary.get("dev-siso-1x1") or {}).get("n_units"),
    }

    # Track 8: dev-stitch-n48
    st_det = details.get("dev_stitch_n48") or {}
    st_modes = st_det.get("modes") or {}
    st_c, st_h, st_o = [], [], []
    for m_data in st_modes.values():
        for u in (m_data.get("units") or []):
            st_c.append(float(u["loss_n48"]))
            st_h.append(float(u["hold_loss"]))
            st_o.append(float(u["oracle_loss"]))
    st_mean_j: Optional[float] = None
    st_w10: Optional[float] = None
    if st_c:
        sc_st = score_per_unit_v2(st_c, st_h, st_o, tau_floor=st_det.get("tau_floor"))
        st_mean_j = float(sc_st["mean_raw_loss"])
        st_w10 = float(sc_st["worst_10pct_raw_recovery"])
    per_track["dev-stitch-n48"] = {
        "group": "new3_v2",
        "bench_score": (tracks_summary.get("dev-stitch-n48") or {}).get("bench_score"),
        "safe_pct": (tracks_summary.get("dev-stitch-n48") or {}).get("safe_pct"),
        "mean_raw_loss": st_mean_j,
        "worst_10pct_raw_recovery": st_w10,
        "n_units": (tracks_summary.get("dev-stitch-n48") or {}).get("n_units"),
    }

    # Track 9: dev-invariance-adaptation
    inv_det = details.get("dev_invariance_adaptation") or {}
    pa_vars = (inv_det.get("probe_a_invariance") or {}).get("variants") or {}
    pb_map = inv_det.get("probe_b_adaptation") or {}
    inv_losses = [
        float(pa_vars[v]["mean_loss"]) for v in PROBE_A_SCORED_VARIANTS if v in pa_vars
    ] + [
        float(pb_map[p]["mean_loss"]) for p in PROBE_B_SCORED_PROBES if p in pb_map
    ]
    inv_arm_scores = [
        float(pa_vars[v]["bench_score"]) for v in PROBE_A_SCORED_VARIANTS if v in pa_vars
    ] + [
        float(pb_map[p]["bench_score"]) for p in PROBE_B_SCORED_PROBES if p in pb_map
    ]
    per_track["dev-invariance-adaptation"] = {
        "group": "new3_v2",
        "bench_score": (tracks_summary.get("dev-invariance-adaptation") or {}).get("bench_score"),
        "safe_pct": (tracks_summary.get("dev-invariance-adaptation") or {}).get("safe_pct"),
        "mean_raw_loss": round(float(np.mean(inv_losses)), 6) if inv_losses else None,
        "worst_10pct_raw_recovery": round(float(min(inv_arm_scores)), 4) if inv_arm_scores else None,
        "n_units": (tracks_summary.get("dev-invariance-adaptation") or {}).get("n_units"),
    }

    return per_track


def run_gate3_pure_dev(
    ctl: Any,
    *,
    controller_meta: Mapping[str, Any],
    device: str = "cpu",
    mode: Literal["full", "fast"] = "full",
    dev_bench_refs_path: Path = DEV_BENCH_REFS_PATH,
) -> dict[str, Any]:
    """Run Gate 3: Legacy 720-step Full DEV + 9-track Pure-DEV v2 + `quiet33` Hold-Window Split."""
    t0 = time.perf_counter()
    dev_refs = load_dev_bench_refs(dev_bench_refs_path)
    dev_v2_report = evaluate_dev_v2(
        ctl,
        controller_meta=controller_meta,
        mode=mode,
        only_new3=False,
        device=device,
        units="physical",
    )
    per_track = _compute_dev_track_tail_and_raw_j(dev_v2_report, dev_refs)

    # Hold-window split (`quiet33` / `active25`) on full_720 legacy report
    hold_split: Optional[dict[str, Any]] = None
    legacy_720 = (dev_v2_report.get("details") or {}).get("legacy_720")
    if mode == "full" and isinstance(legacy_720, Mapping):
        hold_mask = load_hold_pre32_mask(dev_bench_refs_path)
        hold_split = summarize_hold_window_split(legacy_720, hold_mask=hold_mask)

    w10_vals = [
        float(v["worst_10pct_raw_recovery"])
        for v in per_track.values()
        if _is_finite_num(v.get("worst_10pct_raw_recovery"))
    ]
    j_vals = [
        float(v["mean_raw_loss"])
        for v in per_track.values()
        if _is_finite_num(v.get("mean_raw_loss"))
    ]

    pure_dev_ok = (
        dev_v2_report.get("pure_dev_only") is True
        and dev_v2_report.get("frozen_eval_touched") is False
        and _is_finite_num(dev_v2_report.get("dev_v2_score"))
        and _is_finite_num(dev_v2_report.get("dev_v1_score"))
        and _is_finite_num(dev_v2_report.get("safe_pct"))
    )

    return {
        "gate": "gate3_pure_dev",
        "status": "PASS" if pure_dev_ok else "FAIL",
        "passed": bool(pure_dev_ok),
        "mode": mode,
        "pure_dev_only": bool(dev_v2_report.get("pure_dev_only", False)),
        "frozen_eval_touched": bool(dev_v2_report.get("frozen_eval_touched", True)),
        "dev_v1_score": dev_v2_report.get("dev_v1_score"),
        "dev_v2_new3_score": dev_v2_report.get("dev_v2_new3_score"),
        "dev_v2_score": dev_v2_report.get("dev_v2_score"),
        "safe_pct": dev_v2_report.get("safe_pct"),
        "mean_track_safe_pct": dev_v2_report.get("mean_track_safe_pct"),
        "mean_raw_loss": round(float(np.mean(j_vals)), 6) if j_vals else None,
        "worst_track_10pct_raw_recovery": round(float(min(w10_vals)), 4) if w10_vals else None,
        "legacy_refs": dev_v2_report.get("legacy_refs"),
        "tracks": per_track,
        "raw_diag_tracks": dev_v2_report.get("raw_diag_tracks"),
        "hold_window_split": hold_split,
        "quiet33": (hold_split.get("quiet33") if isinstance(hold_split, Mapping) else None),
        "active25": (hold_split.get("active25") if isinstance(hold_split, Mapping) else None),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# Gate 4 (Opt-in): Official 11-Track `AIOGym Bench v2`
# ==============================================================================
@torch.no_grad()
def _evaluate_frozen_v1_tracks(
    ctl: Any,
    *,
    model_name: str,
    ckpt_path: Optional[Union[str, Path]],
    ckpt_sha256: Optional[str],
    refs_dir: Path,
    device: str,
    units: str = "physical",
) -> dict[str, Any]:
    """Evaluate all 8 locked v1 frozen packs via `PublicRunner` and verify manifest SHA-256."""
    cached_batches: dict[str, Any] = {}
    tracks_res: dict[str, Any] = {}
    eval_tuples: list[tuple[str, int, str]] = []
    pack_sha_map: dict[str, Optional[str]] = {}
    ref_sha_map: dict[str, Optional[str]] = {}

    for sname in CANONICAL_8_TRACK_NAMES:
        spec = get_suite(sname)
        n_units, ref_file = _FROZEN_V1_DEFAULTS[sname]
        eval_tuples.append((sname, n_units, ref_file))
        tr = load_eval_track_detailed(refs_dir, sname, n_units, ref_file, 720, cached_batches)
        tr_ref_sha = tr.key[0] if tr.key is not None else None
        tr_pack_sha = tr.key[1] if tr.key is not None else None
        ref_sha_map[sname] = tr_ref_sha
        pack_sha_map[sname] = tr_pack_sha
        if not tr.runnable or tr.batches is None:
            tracks_res[sname] = {
                "status": "unreadable",
                "reason": tr.reason,
                "n_units": n_units,
                "n_windows": 1,
                "steps": 720,
                "unpaired": bool(spec.unpaired),
                "ref_source": "frozen_refs",
                "ref_file": ref_file,
                "ref_sha256": tr_ref_sha,
                "pack_sha256": tr_pack_sha,
                "batch_sha256": tr.batch_sha256,
            }
            continue

        run_batches = tr.batches if (sname.startswith("mech-") or device == "cpu") else [b.to(device) for b in tr.batches]
        runner = PublicRunner(units=units, unpaired=spec.unpaired)  # type: ignore[arg-type]
        t0 = time.perf_counter()
        res = runner.run(run_batches, ctl, steps=720)
        dt_s = time.perf_counter() - t0
        if tr.normalizable and tr.scale is not None:
            ag = audit_suite_anchors(
                tr.scale.hold_losses,
                tr.scale.oracle_losses,
                hold_failed=tr.refs.get("hold_failed") if isinstance(tr.refs, Mapping) else None,
                hold_tripped=tr.refs.get("hold_tripped") if isinstance(tr.refs, Mapping) else None,
                baseline_losses=(
                    {"static_mpc": tr.refs["static_mpc_losses"]}
                    if isinstance(tr.refs, Mapping) and "static_mpc_losses" in tr.refs
                    else None
                ),
            )
            track_official = bool(ag.passed)
            track_audit_status = "passed" if track_official else "failed"
            track_meta: dict[str, Any] = {
                "actor": str(ckpt_path or ""),
                "elapsed_s": round(dt_s, 3),
                "audit_status": track_audit_status,
                "anchor_gate": {"passed": bool(ag.passed), "detail": ag.detail},
            }
            if not track_official:
                track_meta["official_failure_reasons"] = [f"suite_anchors_failed: {ag.detail}"]
            card = tr.scale.scorecard(
                res.unit_losses,
                safe_pct=res.safe_pct,
                in_spec_pct=res.in_spec_pct,
                controller=model_name,
                privileged=False,
                official=track_official,
                is_integrating=res.is_integrating,
                pre_event_losses=res.pre_event_losses,
                post_event_losses=res.post_event_losses,
                meta=track_meta,
            )
            sc_v2 = score_per_unit_v2(
                res.unit_losses.detach().cpu().numpy(),
                tr.scale.hold_losses,
                tr.scale.oracle_losses,
                tau_floor=float(tr.scale.tau_floor),
            )
            tracks_res[sname] = {
                "status": "scored" if track_official else "anchor_audit_failed",
                "official": track_official,
                "audit_status": track_audit_status,
                "score": round(float(card["aiogym_score"]), 3),
                "med": round(float(card["median_score"]), 3),
                "worst10": round(float(card["worst10"]), 3),
                "worst_10pct_raw_recovery": float(sc_v2["worst_10pct_raw_recovery"]),
                "loss": round(float(res.unit_losses.mean().item()), 6),
                "median_loss": card["median_loss"],
                "p90_loss": card["p90_loss"],
                "safe": round(float(res.safe_pct), 2),
                "in_spec_pct": None if res.in_spec_pct is None else round(float(res.in_spec_pct), 2),
                "action_tv": round(float(res.mean_tv), 4),
                "elapsed_s": round(dt_s, 3),
                "n_units": n_units,
                "n_windows": 1,
                "steps": 720,
                "unpaired": bool(spec.unpaired),
                "ref_source": "frozen_refs",
                "ref_file": ref_file,
                "ref_sha256": tr_ref_sha,
                "pack_sha256": tr_pack_sha,
                "batch_sha256": tr.batch_sha256,
                "anchor_gate": {"passed": bool(ag.passed), "detail": ag.detail},
                **(
                    {"official_failure_reasons": track_meta["official_failure_reasons"]}
                    if not track_official
                    else {}
                ),
            }
        else:
            raw_sum = summarize_raw_track_result(res, tr)
            raw_sum.update(
                elapsed_s=round(dt_s, 3),
                n_units=n_units,
                n_windows=1,
                steps=720,
                unpaired=bool(spec.unpaired),
                ref_source="frozen_refs",
                ref_file=ref_file,
                ref_sha256=tr_ref_sha,
                pack_sha256=tr_pack_sha,
            )
            tracks_res[sname] = raw_sum

    summary = summarize_bench_eval(
        tracks_res,
        eval_tuples,
        is_partial_suite_subset=False,
        required_suites=CANONICAL_8_TRACK_NAMES,
    )
    payload: dict[str, Any] = {
        "model_name": model_name,
        "units": units,
        "steps": 720,
        "refs_dir": str(refs_dir),
        "ref_source": "frozen_refs",
        "with_anchors": False,
        "checkpoint_sha256": ckpt_sha256,
        "pack_sha256": pack_sha_map,
        "ref_sha256": ref_sha_map,
        "summary": summary,
        "tracks": tracks_res,
    }
    manifest_ver = verify_frozen_eval_manifest(payload, refs_dir=refs_dir)
    payload["manifest_verification"] = manifest_ver
    return payload


def run_gate4_official_bench_v2(
    ctl: Any,
    *,
    controller_meta: Mapping[str, Any],
    checkpoint_path: Optional[Union[str, Path]] = None,
    checkpoint_sha256: Optional[str] = None,
    device: str = "cpu",
    bench_v2_refs_path: Path = BENCH_V2_REFS_PATH,
    v1_refs_dir: Optional[Union[str, Path]] = None,
    v1_eval_json: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Run Gate 4 (opt-in): Official 11-Track `AIOGym Bench v2` vs OmniPlan (57.38) & Static-MPC (68.56)."""
    t0 = time.perf_counter()
    refs_doc = load_bench_v2_refs(bench_v2_refs_path)
    model_name = str(controller_meta.get("name", "candidate"))
    violations: list[str] = []

    archived_v1_preflight: Optional[dict[str, Any]] = None
    if v1_refs_dir is not None:
        v1_dir_res = Path(v1_refs_dir).expanduser().resolve()
        pf_v1 = preflight_bench_suites(
            v1_dir_res,
            [(n, *_FROZEN_V1_DEFAULTS[n]) for n in CANONICAL_8_TRACK_NAMES],
            steps=720,
            verbose=False,
        )
        pf_tracks = pf_v1.get("tracks") or {}
        runnable_tracks = [n for n in CANONICAL_8_TRACK_NAMES if bool((pf_tracks.get(n) or {}).get("runnable"))]
        missing_or_superseded = {
            n: str((pf_tracks.get(n) or {}).get("reason") or "unreadable")
            for n in CANONICAL_8_TRACK_NAMES
            if not bool((pf_tracks.get(n) or {}).get("runnable"))
        }
        archived_v1_preflight = {
            "refs_dir": str(v1_dir_res),
            "runnable_count": len(runnable_tracks),
            "total_count": len(CANONICAL_8_TRACK_NAMES),
            "runnable_tracks": runnable_tracks,
            "missing_or_superseded_tracks": missing_or_superseded,
        }
        if missing_or_superseded:
            omni_ref_comp = refs_doc.get("composite_11_track") or {}
            return {
                "gate": "gate4_official_bench_v2",
                "status": "INCOMPLETE",
                "opted_in": True,
                "passed": False,
                "complete_11_tracks": False,
                "archived_v1_preflight": archived_v1_preflight,
                "composite_11_track": None,
                "baselines": {
                    "omniplan_overall_11": float(omni_ref_comp.get("v2_overall_11_mean", OMNIPLAN_BENCH_V2_OVERALL_11)),
                    "omniplan_safe_pct": float(omni_ref_comp.get("mean_safe_pct", OMNIPLAN_BENCH_V2_SAFE_PCT)),
                    "omniplan_paired_8": float(omni_ref_comp.get("aio_on_mpc_comparable_mean", OMNIPLAN_BENCH_V2_PAIRED_8)),
                    "static_mpc_paired_8": float(omni_ref_comp.get("mpc_comparable_mean", STATIC_MPC_BENCH_V2_PAIRED_8)),
                },
                "deltas": {"vs_omniplan_overall_11": None, "vs_static_mpc_paired_8": None},
                "vs_omniplan_v2_tracks": {},
                "score_vs_j_divergent_tracks": [],
                "v1_manifest_verification": None,
                "mech_heldout_footnote": None,
                "violations": ["archived_v1_packs_unreadable_or_superseded"],
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

    v2_report = run_bench_v2(
        ctl=ctl,
        mode="public",
        controller_meta=controller_meta,
        tracks=V2_NEW_TRACKS,
        device=device,
        refs=refs_doc,
        refs_path=bench_v2_refs_path,
    )

    # Resolve locked v1 7-track + mech-heldout evaluation (NEVER borrow OmniPlan scores for another candidate!)
    v1_scores: dict[str, Optional[float]] = {k: None for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
    v1_safes: dict[str, Optional[float]] = {k: None for k in V1_CORE_6_TRACKS + ("unpaired-12x5",)}
    v1_track_details: dict[str, dict[str, Any]] = {}
    v1_manifest_ver: Optional[dict[str, Any]] = None
    mech_heldout_footnote: Optional[dict[str, Any]] = None

    v1_doc: Optional[Mapping[str, Any]] = None
    if v1_refs_dir is not None:
        v1_doc = _evaluate_frozen_v1_tracks(
            ctl,
            model_name=model_name,
            ckpt_path=checkpoint_path,
            ckpt_sha256=checkpoint_sha256,
            refs_dir=Path(v1_refs_dir).expanduser().resolve(),
            device=device,
            units="physical",
        )
        v1_manifest_ver = v1_doc.get("manifest_verification")
    elif v1_eval_json is not None:
        v1_p = Path(v1_eval_json).expanduser().resolve()
        if not v1_p.is_file():
            violations.append(f"v1_eval_json_not_found:{v1_p}")
        else:
            v1_doc = json.loads(v1_p.read_text(encoding="utf-8"))
            v1_manifest_ver = verify_frozen_eval_manifest(v1_doc)
            if checkpoint_sha256 and v1_doc.get("checkpoint_sha256") and v1_doc.get("checkpoint_sha256") != checkpoint_sha256:
                violations.append("v1_eval_json_checkpoint_sha256_mismatch")

    if v1_doc is not None:
        if not isinstance(v1_manifest_ver, Mapping) or not v1_manifest_ver.get("official_comparable"):
            violations.append(
                f"v1_manifest_verification_failed:{(v1_manifest_ver or {}).get('reasons', ['unverified'])}"
            )
        else:
            v1_tracks = v1_doc.get("tracks") or {}
            for k in V1_CORE_6_TRACKS + ("unpaired-12x5",):
                tk = v1_tracks.get(k) or {}
                if tk.get("official") is False:
                    violations.append(f"track_not_official:{k}")
                elif _is_finite_num(tk.get("score")) and _is_finite_num(tk.get("safe")):
                    v1_scores[k] = float(tk["score"])
                    v1_safes[k] = float(tk["safe"])
                else:
                    violations.append(f"missing_v1_track_score:{k}")
                v1_track_details[k] = {
                    "official": tk.get("official"),
                    "audit_status": tk.get("audit_status")
                    or (
                        "failed"
                        if tk.get("official") is False
                        else ("passed" if tk.get("official") is True else "unaudited")
                    ),
                    "score": tk.get("score"),
                    "safe_pct": tk.get("safe"),
                    "mean_raw_loss": tk.get("loss"),
                    "worst_10pct_raw_recovery": tk.get("worst_10pct_raw_recovery", tk.get("worst10")),
                    **(
                        {"official_failure_reasons": tk["official_failure_reasons"]}
                        if "official_failure_reasons" in tk
                        else {}
                    ),
                }
            mh = v1_tracks.get("mech-heldout")
            if isinstance(mh, Mapping):
                mech_heldout_footnote = {
                    "track": "mech-heldout",
                    "status": "raw_only",
                    "n_units": mh.get("n_units", 14),
                    "mean_raw_loss": mh.get("loss"),
                    "safe_pct": mh.get("safe"),
                    "omniplan_mean_loss": ARCHIVED_V1_RAW_ONLY["mech-heldout"]["omniplan_mean_loss"],
                    "static_mpc_mean_loss": ARCHIVED_V1_RAW_ONLY["mech-heldout"]["static_mpc_mean_loss"],
                }
    else:
        violations.append("missing_v1_frozen_tracks_for_11_track_overall")

    # Assemble locked Static-MPC v2 reference map (canonical helper shared with run_bench_v2, Issue #808)
    refs_tracks = refs_doc.get("tracks") or {}
    mpc_v2_ref = extract_locked_static_mpc_v2_tracks(refs_doc)

    composite = build_bench_v2_composite_summary(
        v2_report["tracks"],
        v1_scores=v1_scores,
        v1_safes=v1_safes,
        mpc_v2_tracks=mpc_v2_ref,
        controller_name=model_name,
        static_mpc_ref_source="locked_refs",
        evaluated_v2_source="live_rerun",
    )
    # Attach v1 raw_loss, worst_10pct_raw_recovery, and per-track audit status onto composite tracks
    # without altering the official overall denominator when any track fails its audit.
    for k, det in v1_track_details.items():
        if k in composite["tracks"]:
            composite["tracks"][k]["mean_raw_loss"] = det["mean_raw_loss"]
            composite["tracks"][k]["worst_10pct_raw_recovery"] = det["worst_10pct_raw_recovery"]
            if det.get("official") is not None:
                composite["tracks"][k]["official"] = det["official"]
            composite["tracks"][k]["audit_status"] = det["audit_status"]
            if "official_failure_reasons" in det:
                composite["tracks"][k]["official_failure_reasons"] = det["official_failure_reasons"]
            if det.get("official") is False:
                if det.get("safe_pct") is not None:
                    composite["tracks"][k]["raw_safe_pct"] = det["safe_pct"]
                if det.get("score") is not None:
                    composite["tracks"][k]["diagnostic_score"] = det["score"]

    # Side-by-side Issue #731 audit against OmniPlan on the 4 locked v2 tracks
    vs_omniplan_v2: dict[str, Any] = {}
    divergent_tracks: list[str] = []
    for tname in V2_NEW_TRACKS:
        cand_tr = v2_report["tracks"].get(tname) or {}
        ref_tr = refs_tracks.get(tname) or {}
        if (
            isinstance(cand_tr.get("per_unit_loss"), Sequence)
            and isinstance(ref_tr.get("omniplan_losses"), Sequence)
            and isinstance(ref_tr.get("hold_losses"), Sequence)
            and isinstance(ref_tr.get("oracle_losses"), Sequence)
        ):
            cmp_t = compare_track_controllers(
                ref_tr["omniplan_losses"],
                cand_tr["per_unit_loss"],
                ref_tr["hold_losses"],
                ref_tr["oracle_losses"],
                safe_b=cand_tr.get("per_unit_safe"),
                tau_floor=ref_tr.get("tau_floor"),
                track=tname,
                controller_a=OMNIPLAN_MODEL_NAME,
                controller_b=model_name,
            )
            vs_omniplan_v2[tname] = {
                "omniplan_score": cmp_t["score_a"],
                "candidate_score": cmp_t["score_b"],
                "delta_score": cmp_t["delta_score"],
                "omniplan_mean_raw_loss": cmp_t["mean_raw_loss_a"],
                "candidate_mean_raw_loss": cmp_t["mean_raw_loss_b"],
                "omniplan_worst_10pct_raw_recovery": cmp_t["worst_10pct_raw_recovery_a"],
                "candidate_worst_10pct_raw_recovery": cmp_t["worst_10pct_raw_recovery_b"],
                "wins": cmp_t["wins"],
                "losses": cmp_t["losses"],
                "ties": cmp_t["ties"],
                "score_vs_j_divergent": cmp_t["score_vs_j_divergent"],
                "divergence_note": cmp_t["divergence_note"],
            }
            if cmp_t["score_vs_j_divergent"]:
                divergent_tracks.append(tname)

    cand_overall = composite.get("v2_overall_11_mean")
    cand_paired8 = composite.get("aio_on_mpc_comparable_mean")
    omni_ref_comp = refs_doc.get("composite_11_track") or {}
    omni_overall = float(omni_ref_comp.get("v2_overall_11_mean", OMNIPLAN_BENCH_V2_OVERALL_11))
    omni_safe = float(omni_ref_comp.get("mean_safe_pct", OMNIPLAN_BENCH_V2_SAFE_PCT))
    mpc_paired8 = float(omni_ref_comp.get("mpc_comparable_mean", STATIC_MPC_BENCH_V2_PAIRED_8))

    complete_11 = _is_finite_num(cand_overall) and len(violations) == 0
    return {
        "gate": "gate4_official_bench_v2",
        "status": "COMPLETED" if complete_11 else "INCOMPLETE",
        "opted_in": True,
        "passed": bool(complete_11),
        "complete_11_tracks": bool(complete_11),
        "archived_v1_preflight": archived_v1_preflight,
        "composite_11_track": composite,
        "baselines": {
            "omniplan_overall_11": omni_overall,
            "omniplan_safe_pct": omni_safe,
            "omniplan_paired_8": float(omni_ref_comp.get("aio_on_mpc_comparable_mean", OMNIPLAN_BENCH_V2_PAIRED_8)),
            "static_mpc_paired_8": mpc_paired8,
        },
        "deltas": {
            "vs_omniplan_overall_11": (
                round(float(cand_overall) - omni_overall, 2) if _is_finite_num(cand_overall) else None
            ),
            "vs_static_mpc_paired_8": (
                round(float(cand_paired8) - mpc_paired8, 2) if _is_finite_num(cand_paired8) else None
            ),
        },
        "vs_omniplan_v2_tracks": vs_omniplan_v2,
        "score_vs_j_divergent_tracks": divergent_tracks,
        "v1_manifest_verification": v1_manifest_ver,
        "mech_heldout_footnote": mech_heldout_footnote,
        "violations": violations,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# Gate 5 (Opt-in): Fresh-Seed Sealed `blind_audit`
# ==============================================================================
def run_gate5_blind_audit(
    make_controller: Callable[[], Any],
    *,
    model_name: str,
    audit_seed: int,
    device: str = "cpu",
    scipy_steps: int = 240,
    scipy_episodes: int = 2,
    mimo_steps: int = 900,
    mimo_units: int = 12,
) -> dict[str, Any]:
    """Run Gate 5 (opt-in): Fresh-seed sealed external SciPy ODE + unseen extreme MIMO + object isolation."""
    t0 = time.perf_counter()
    seed = assert_fresh_audit_seed(int(audit_seed))
    audit_report = run_blind_release_audit(
        make_controller,
        model_name=model_name,
        audit_seed=seed,
        device=torch.device(device),
        scipy_steps=int(scipy_steps),
        scipy_episodes=int(scipy_episodes),
        mimo_steps=int(mimo_steps),
        mimo_units=int(mimo_units),
        check_isolation=True,
    )
    iso_ok = bool((audit_report.get("simulator_isolation") or {}).get("no_sim_internal_ref") is True)
    passed = (audit_report.get("verdict") == "PASS") and iso_ok
    return {
        "gate": "gate5_blind_audit",
        "status": "COMPLETED",
        "opted_in": True,
        "passed": bool(passed),
        "audit_seed": seed,
        "verdict": audit_report.get("verdict"),
        "simulator_isolation_passed": iso_ok,
        "report": audit_report,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# Explicit Fail-Closed Go / No-Go Verdict Engine
# ==============================================================================
def evaluate_go_no_go(
    report: Mapping[str, Any],
    *,
    thresholds: Optional[GoNoGoThresholds] = None,
) -> dict[str, Any]:
    """Fail-closed Go/No-Go verdict engine enforcing Constitution §2 & §4 publication gates.

    Returns `verdict == "GO"` (`go == True`) ONLY when ALL hard gates pass AND:
      1. Gate 1 (Purity, Zero-Formula AST, Controller Isolation, Single Forward Pass, `aio.control/v1`) passes.
      2. Gate 2 (`hflash.conform()` 7/7 + Locked Reference SHA-256 & Seed Disjointness) passes.
      3. Gate 3 (Pure-DEV v2 & Legacy 720-step Full DEV) passes with zero `quiet33` blowup and safe rollout.
      4. Gate 4 (Official 11-track `AIOGym Bench v2`) is COMPLETED (not skipped/partial) AND candidate
         strictly beats `AIO M.2.30M.OmniPlan` (`57.38`) on official 11-track overall score with zero
         safety regression (`>= 99.0%` or `>= OmniPlan` safety, plus per-track floor) and zero catastrophic
         tail collapse (bounded track score & worst-10% raw recovery).
      5. Gate 5 (Fresh-seed sealed `blind_audit`) is COMPLETED with `verdict == "PASS"` and simulator isolation.
    """
    th = thresholds if thresholds is not None else GoNoGoThresholds()
    gates = report.get("gates") if isinstance(report, Mapping) else None
    if not isinstance(gates, Mapping):
        gates = {}

    reasons: list[str] = []
    warnings: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    def _rec(name: str, ok: bool, detail: str, reason_code: Optional[str] = None) -> None:
        checks[name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            reasons.append(reason_code or f"{name}_failed:{detail}")

    # ---- 1. Gate 1: Purity & Contract
    g1 = gates.get("gate1_purity_and_contract")
    if not isinstance(g1, Mapping):
        _rec("gate1_purity_and_contract", False, "missing gate1_purity_and_contract", "missing_gate1_purity_and_contract")
    else:
        ckpt_p = g1.get("checkpoint_purity")
        g1_ok = (
            g1.get("passed") is True
            and isinstance(ckpt_p, Mapping)
            and ckpt_p.get("passed") is True
            and isinstance(g1.get("ast_zero_formula"), Mapping)
            and g1["ast_zero_formula"].get("passed") is True
            and isinstance(g1.get("controller_contract"), Mapping)
            and g1["controller_contract"].get("passed") is True
        )
        g1_viols = list(g1.get("violations") or [])
        _rec(
            "gate1_purity_and_contract",
            g1_ok,
            "all purity, AST, isolation, single-pass & control/v1 checks passed"
            if g1_ok
            else f"failed ({'; '.join(str(x) for x in g1_viols[:4]) or 'incomplete'})",
            "gate1_purity_or_contract_failed",
        )

    # ---- 2. Gate 2: hflash.conform() 7/7 + Reference Hashes
    g2 = gates.get("gate2_conform_and_refs")
    if not isinstance(g2, Mapping):
        _rec("gate2_conform_and_refs", False, "missing gate2_conform_and_refs", "missing_gate2_conform_and_refs")
    else:
        conf = g2.get("conform") or {}
        refs = g2.get("references") or {}
        c_pass = int(conf.get("passed_count", 0)) if isinstance(conf, Mapping) else 0
        c_tot = int(conf.get("total_count", 0)) if isinstance(conf, Mapping) else 0
        g2_ok = (
            g2.get("passed") is True
            and isinstance(conf, Mapping)
            and conf.get("passed") is True
            and c_pass == 7
            and c_tot == 7
            and isinstance(refs, Mapping)
            and refs.get("passed") is True
        )
        _rec(
            "gate2_conform_and_refs",
            g2_ok,
            f"hflash.conform={c_pass}/{c_tot}, locked_refs_ok={bool(refs.get('passed')) if isinstance(refs, Mapping) else False}",
            "gate2_conform_or_refs_failed",
        )

    # ---- 3. Gate 3: Pure-DEV v2 + quiet33 blowup guard
    g3 = gates.get("gate3_pure_dev")
    cand_dev_v2: Optional[float] = None
    cand_dev_v1: Optional[float] = None
    cand_dev_safe: Optional[float] = None
    q33_ib: Optional[float] = None
    q33_ko: Optional[int] = None
    q33_loss: Optional[float] = None
    if not isinstance(g3, Mapping):
        _rec("gate3_pure_dev", False, "missing gate3_pure_dev", "missing_gate3_pure_dev")
        _rec("gate3_no_quiet33_blowup", False, "missing gate3_pure_dev quiet33", "missing_quiet33_diagnostic")
    else:
        cand_dev_v2 = float(g3["dev_v2_score"]) if _is_finite_num(g3.get("dev_v2_score")) else None
        cand_dev_v1 = float(g3["dev_v1_score"]) if _is_finite_num(g3.get("dev_v1_score")) else None
        cand_dev_safe = float(g3["safe_pct"]) if _is_finite_num(g3.get("safe_pct")) else None
        omni_dev_safe = (
            float((g3.get("legacy_refs") or {}).get("omniplan_safe_full720"))
            if _is_finite_num((g3.get("legacy_refs") or {}).get("omniplan_safe_full720"))
            else 97.62
        )
        dev_safe_floor = min(th.min_safety_pct, omni_dev_safe)
        g3_ok = (
            g3.get("passed") is True
            and g3.get("pure_dev_only") is True
            and g3.get("frozen_eval_touched") is False
            and cand_dev_v2 is not None
            and cand_dev_safe is not None
            and cand_dev_safe >= dev_safe_floor - 1e-6
        )
        _rec(
            "gate3_pure_dev",
            g3_ok,
            f"dev_v2={cand_dev_v2}, dev_v1={cand_dev_v1}, safe={cand_dev_safe}% (floor={dev_safe_floor:.2f}%)",
            "gate3_pure_dev_failed_or_unsafe",
        )

        # quiet33 blowup check
        q33 = g3.get("quiet33")
        if not isinstance(q33, Mapping):
            _rec("gate3_no_quiet33_blowup", False, "missing quiet33 hold-window split", "missing_quiet33_diagnostic")
        else:
            q_n = int(q33.get("n", 0)) if isinstance(q33.get("n"), int) else 0
            q33_ko = int(q33["knocked_out"]) if isinstance(q33.get("knocked_out"), int) else None
            q33_ib = float(q33["pre32_in_band_pct"]) if _is_finite_num(q33.get("pre32_in_band_pct")) else None
            q33_loss = float(q33["pre32_loss"]) if _is_finite_num(q33.get("pre32_loss")) else None
            ko_frac = (float(q33_ko) / float(q_n)) if (q_n > 0 and q33_ko is not None) else None
            q33_ok = (
                q_n > 0
                and q33_ib is not None
                and q33_loss is not None
                and ko_frac is not None
                and q33_ib >= th.min_quiet33_pre32_in_band_pct - 1e-6
                and q33_loss <= th.max_quiet33_pre32_loss + 1e-6
                and ko_frac <= th.max_quiet33_knocked_out_frac + 1e-6
            )
            _rec(
                "gate3_no_quiet33_blowup",
                q33_ok,
                f"quiet{q_n}: knocked_out={q33_ko}/{q_n}, pre32_in_band={q33_ib}%, pre32_loss={q33_loss}",
                "quiet33_blowup",
            )

    # ---- 4. Gate 4: Official 11-track AIOGym Bench v2
    g4 = gates.get("gate4_official_bench_v2")
    cand_overall: Optional[float] = None
    cand_paired8: Optional[float] = None
    cand_safe: Optional[float] = None
    omni_overall = th.omniplan_overall_11
    omni_safe = th.omniplan_safe_pct
    mpc_paired8 = th.static_mpc_paired_8
    worst_track_score: Optional[float] = None
    worst_track_w10: Optional[float] = None

    if not isinstance(g4, Mapping) or g4.get("status") != "COMPLETED" or g4.get("passed") is not True:
        st_str = g4.get("status") if isinstance(g4, Mapping) else "MISSING"
        _rec(
            "gate4_official_bench_v2_present",
            False,
            f"official Bench v2 not completed (status={st_str})",
            "missing_or_incomplete_official_bench_v2",
        )
        _rec("gate4_beats_omniplan_overall", False, "official Bench v2 unavailable", "missing_official_score_comparison")
        _rec("gate4_safety_no_regression", False, "official Bench v2 unavailable", "missing_official_safety")
        _rec("gate4_no_catastrophic_tail", False, "official Bench v2 unavailable", "missing_official_tail_audit")
    else:
        comp = g4.get("composite_11_track") or {}
        baselines = g4.get("baselines") or {}
        if _is_finite_num(baselines.get("omniplan_overall_11")):
            omni_overall = float(baselines["omniplan_overall_11"])
        if _is_finite_num(baselines.get("omniplan_safe_pct")):
            omni_safe = float(baselines["omniplan_safe_pct"])
        if _is_finite_num(baselines.get("static_mpc_paired_8")):
            mpc_paired8 = float(baselines["static_mpc_paired_8"])

        cand_overall = float(comp["v2_overall_11_mean"]) if _is_finite_num(comp.get("v2_overall_11_mean")) else None
        cand_paired8 = (
            float(comp["aio_on_mpc_comparable_mean"])
            if _is_finite_num(comp.get("aio_on_mpc_comparable_mean"))
            else None
        )
        cand_safe = float(comp["mean_safe_pct"]) if _is_finite_num(comp.get("mean_safe_pct")) else None
        tracks_11 = comp.get("tracks") if isinstance(comp.get("tracks"), Mapping) else {}

        all_11_present = (
            cand_overall is not None
            and cand_safe is not None
            and all(
                isinstance(tracks_11.get(t), Mapping)
                and tracks_11[t].get("official") is not False
                and _is_finite_num(tracks_11[t].get("score"))
                and _is_finite_num(tracks_11[t].get("safe_pct"))
                for t in V2_ALL_11_TRACKS
            )
        )
        _rec(
            "gate4_official_bench_v2_present",
            all_11_present,
            f"11/11 official Bench v2 tracks scored={all_11_present}",
            "incomplete_11_track_bench_v2",
        )

        # Strictly beat AIO M.2.30M.OmniPlan overall score
        beats_omni = (
            cand_overall is not None
            and (cand_overall > omni_overall + th.min_overall_margin)
        )
        _rec(
            "gate4_beats_omniplan_overall",
            beats_omni,
            f"candidate={cand_overall} vs OmniPlan={omni_overall} (required strictly > {omni_overall + th.min_overall_margin:.2f})",
            "failed_to_beat_omniplan_overall",
        )

        # Zero safety regression (>= 99.0% OR >= OmniPlan safety, plus per-track safety floor)
        overall_safe_ok = (
            cand_safe is not None
            and (cand_safe >= th.min_safety_pct - 1e-6 or cand_safe >= omni_safe - 1e-6)
        )
        bad_safe_tracks = [
            f"{t}={float(tracks_11[t]['safe_pct']):.1f}%"
            for t in V2_ALL_11_TRACKS
            if isinstance(tracks_11.get(t), Mapping)
            and _is_finite_num(tracks_11[t].get("safe_pct"))
            and float(tracks_11[t]["safe_pct"]) < th.min_track_safety_pct - 1e-6
        ]
        safe_ok = overall_safe_ok and len(bad_safe_tracks) == 0
        _rec(
            "gate4_safety_no_regression",
            safe_ok,
            f"overall_safe={cand_safe}% (req >= min({th.min_safety_pct:.1f}%, OmniPlan {omni_safe:.1f}%)), low_tracks={bad_safe_tracks}",
            "safety_regression",
        )

        # Zero catastrophic tail collapse (across official Bench v2 tracks & DEV tracks if present)
        track_scores: list[tuple[str, float]] = []
        track_w10s: list[tuple[str, float]] = []
        for t in V2_ALL_11_TRACKS:
            tr = tracks_11.get(t)
            if isinstance(tr, Mapping):
                if _is_finite_num(tr.get("score")):
                    track_scores.append((t, float(tr["score"])))
                if _is_finite_num(tr.get("worst_10pct_raw_recovery")):
                    track_w10s.append((t, float(tr["worst_10pct_raw_recovery"])))
        if isinstance(g3, Mapping) and isinstance(g3.get("tracks"), Mapping):
            for t, tr in g3["tracks"].items():
                if isinstance(tr, Mapping) and _is_finite_num(tr.get("worst_10pct_raw_recovery")):
                    track_w10s.append((f"dev:{t}", float(tr["worst_10pct_raw_recovery"])))

        if track_scores:
            worst_track_score = min(v for _, v in track_scores)
        if track_w10s:
            worst_track_w10 = min(v for _, v in track_w10s)

        bad_score_tracks = [f"{t}={v:.2f}" for t, v in track_scores if v < th.min_track_score_floor]
        bad_w10_tracks = [f"{t}={v:.2f}" for t, v in track_w10s if v < th.min_worst10_raw_recovery]
        tail_ok = (len(track_scores) > 0) and (len(bad_score_tracks) == 0) and (len(bad_w10_tracks) == 0)
        _rec(
            "gate4_no_catastrophic_tail",
            tail_ok,
            f"min_track_score={worst_track_score} (floor={th.min_track_score_floor}), "
            f"min_worst10_raw={worst_track_w10} (floor={th.min_worst10_raw_recovery}), "
            f"collapsed_tracks={bad_score_tracks + bad_w10_tracks}",
            "catastrophic_tail_collapse",
        )

        # Non-blocking informative warnings
        div_t = list(g4.get("score_vs_j_divergent_tracks") or [])
        if div_t:
            warnings.append(f"score_vs_j_divergent_vs_omniplan:{','.join(div_t)}")
        if cand_paired8 is not None and cand_paired8 < mpc_paired8:
            warnings.append(
                f"below_static_mpc_paired_8:candidate={cand_paired8:.2f}_vs_mpc={mpc_paired8:.2f}"
            )

    # ---- 5. Gate 5: Fresh-seed sealed blind_audit
    g5 = gates.get("gate5_blind_audit")
    blind_verdict: Optional[str] = None
    if th.require_blind_audit:
        if not isinstance(g5, Mapping) or g5.get("status") != "COMPLETED":
            st5 = g5.get("status") if isinstance(g5, Mapping) else "MISSING"
            _rec(
                "gate5_blind_audit",
                False,
                f"sealed blind_audit not completed (status={st5})",
                "missing_or_incomplete_blind_audit",
            )
        else:
            blind_verdict = str(g5.get("verdict"))
            g5_ok = (
                g5.get("passed") is True
                and blind_verdict == "PASS"
                and g5.get("simulator_isolation_passed") is True
            )
            _rec(
                "gate5_blind_audit",
                g5_ok,
                f"verdict={blind_verdict}, simulator_isolation={g5.get('simulator_isolation_passed')}, seed={g5.get('audit_seed')}",
                "blind_audit_failed",
            )
    else:
        checks["gate5_blind_audit"] = {"passed": True, "detail": "optional (require_blind_audit=False)"}

    go = len(reasons) == 0 and all(c["passed"] for c in checks.values())
    return {
        "verdict": "GO" if go else "NO-GO",
        "go": bool(go),
        "fail_closed": True,
        "reasons": reasons,
        "warnings": warnings,
        "checks": checks,
        "metrics": {
            "candidate_official_overall_11": cand_overall,
            "omniplan_official_overall_11": omni_overall,
            "delta_vs_omniplan_overall_11": (
                round(cand_overall - omni_overall, 2) if cand_overall is not None else None
            ),
            "candidate_paired_8_mean": cand_paired8,
            "static_mpc_paired_8_mean": mpc_paired8,
            "delta_vs_static_mpc_paired_8": (
                round(cand_paired8 - mpc_paired8, 2) if cand_paired8 is not None else None
            ),
            "candidate_official_safe_pct": cand_safe,
            "omniplan_official_safe_pct": omni_safe,
            "candidate_dev_v2_score": cand_dev_v2,
            "candidate_dev_v1_score": cand_dev_v1,
            "candidate_dev_safe_pct": cand_dev_safe,
            "worst_track_score": round(worst_track_score, 4) if worst_track_score is not None else None,
            "worst_track_10pct_raw_recovery": round(worst_track_w10, 4) if worst_track_w10 is not None else None,
            "quiet33_pre32_in_band_pct": q33_ib,
            "quiet33_knocked_out": q33_ko,
            "quiet33_pre32_loss": q33_loss,
            "blind_audit_verdict": blind_verdict,
        },
        "thresholds": asdict(th),
    }


# ==============================================================================
# Clean Neutral Bilingual-Ready Markdown Summary Renderer
# ==============================================================================
def _fmt_opt(val: Any, prec: int = 2, suffix: str = "", signed: bool = False) -> str:
    if not _is_finite_num(val):
        return "—"
    fv = float(val)
    if abs(fv) < 5e-7:
        fv = 0.0
    return f"{fv:+.{prec}f}{suffix}" if signed else f"{fv:.{prec}f}{suffix}"


def render_certification_summary_md(report: Mapping[str, Any]) -> str:
    """Render a concise, factual, bilingual-ready (`EN / 中文`) Markdown certification summary."""
    meta = report.get("metadata") or {}
    gates = report.get("gates") or {}
    decision = report.get("decision") or {}
    metrics = decision.get("metrics") or {}

    verdict = str(decision.get("verdict", "NO-GO"))
    cand_name = str(meta.get("model_name") or "N/A")
    mode_str = str(meta.get("mode") or "unknown")

    lines: list[str] = [
        "# AIO Release Certification Report / AIO 发布验收报告",
        "",
        f"- **Verdict / 结论**: `{verdict}` (fail-closed / 默认拒绝)",
        f"- **Candidate / 候选模型**: `{cand_name}` (`{meta.get('controller_type', 'auto')}`)",
        f"- **Mode / 模式**: `{mode_str}` | **Device / 设备**: `{meta.get('device', 'cpu')}`",
        f"- **Checkpoint SHA-256**: `{meta.get('checkpoint_sha256') or '—'}`",
        f"- **Canonical Tensor SHA-256**: `{meta.get('canonical_tensor_sha256') or '—'}`",
        f"- **Git Commit**: `{meta.get('git_commit') or '—'}` | **UTC**: `{meta.get('generated_at_utc') or '—'}`",
        "",
        "## 1. Gate Summary / 门禁汇总",
        "",
        "| Gate / 门禁 | Status / 状态 | Key Evidence / 关键依据 |",
        "|---|---|---|",
    ]

    g1 = gates.get("gate1_purity_and_contract") or {}
    g2 = gates.get("gate2_conform_and_refs") or {}
    g3 = gates.get("gate3_pure_dev") or {}
    g4 = gates.get("gate4_official_bench_v2") or {}
    g5 = gates.get("gate5_blind_audit") or {}

    g1_ev = (
        f"AST={bool((g1.get('ast_zero_formula') or {}).get('passed'))}, "
        f"ckpt={((g1.get('checkpoint_purity') or {}).get('passed'))}, "
        f"single_pass={((g1.get('controller_contract') or {}).get('single_forward_pass_ok'))}"
    )
    conf = g2.get("conform") or {}
    g2_ev = (
        f"conform={conf.get('passed_count', 0)}/{conf.get('total_count', 0)}, "
        f"refs_sha256={bool((g2.get('references') or {}).get('passed'))}"
    )
    g3_ev = (
        f"Pure-DEV v2={_fmt_opt(g3.get('dev_v2_score'))}/100, "
        f"DEV-v1={_fmt_opt(g3.get('dev_v1_score'))}/100, "
        f"Safe={_fmt_opt(g3.get('safe_pct'), 1, '%')}"
        if g3.get("status") not in (None, "SKIPPED")
        else str(g3.get("reason") or "not run")
    )
    g4_ev = (
        f"Overall-11={_fmt_opt(metrics.get('candidate_official_overall_11'))}/100 "
        f"(vs OmniPlan {OMNIPLAN_BENCH_V2_OVERALL_11:.2f}: {_fmt_opt(metrics.get('delta_vs_omniplan_overall_11'), signed=True)}), "
        f"Safe={_fmt_opt(metrics.get('candidate_official_safe_pct'), 1, '%')}"
        if g4.get("status") == "COMPLETED"
        else str(g4.get("reason") or f"status={g4.get('status', 'SKIPPED')}")
    )
    g5_ev = (
        f"verdict={g5.get('verdict')}, seed={g5.get('audit_seed')}, iso={g5.get('simulator_isolation_passed')}"
        if g5.get("status") == "COMPLETED"
        else str(g5.get("reason") or f"status={g5.get('status', 'SKIPPED')}")
    )

    lines.extend(
        [
            f"| Gate 1: Purity & `aio.control/v1` / 纯净度与接口 | `{g1.get('status', 'MISSING')}` | {g1_ev} |",
            f"| Gate 2: `hflash.conform()` & Refs / 合规与基准哈希 | `{g2.get('status', 'MISSING')}` | {g2_ev} |",
            f"| Gate 3: Pure-DEV v2 & Legacy 720 / 纯开发集评测 | `{g3.get('status', 'SKIPPED')}` | {g3_ev} |",
            f"| Gate 4: Official Bench v2 (11-track) / 官方11轨 | `{g4.get('status', 'SKIPPED')}` | {g4_ev} |",
            f"| Gate 5: Sealed `blind_audit` / 盲审闭环 | `{g5.get('status', 'SKIPPED')}` | {g5_ev} |",
            "",
            "## 2. Go / No-Go Decision Checklist / 放行判定清单",
            "",
            "| Check / 检查项 | Result / 结果 | Detail / 详情 |",
            "|---|---|---|",
        ]
    )
    for cname, cinfo in (decision.get("checks") or {}).items():
        st = "PASS" if cinfo.get("passed") else "FAIL"
        lines.append(f"| `{cname}` | `{st}` | {cinfo.get('detail', '')} |")

    reasons = list(decision.get("reasons") or [])
    if reasons:
        lines.extend(["", "### Blocking Reasons / 阻断原因", ""])
        for r in reasons:
            lines.append(f"- `{r}`")

    warns = list(decision.get("warnings") or [])
    if warns:
        lines.extend(["", "### Non-Blocking Warnings / 非阻断提示", ""])
        for w in warns:
            lines.append(f"- `{w}`")

    # Gate 3 breakdown table
    if isinstance(g3.get("tracks"), Mapping) and g3["tracks"]:
        lines.extend(
            [
                "",
                "## 3. Gate 3 — Pure-DEV v2 (9-Track 0-100) & Quiet-33 / 纯开发集明细",
                "",
                "| Track / 赛道 | Score (0-100) | Safety % | Raw Mean `J` | Worst-10% Raw Rec |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for tname in DEV_V2_SCORED_TRACKS:
            tr = g3["tracks"].get(tname) or {}
            lines.append(
                f"| `{tname}` | {_fmt_opt(tr.get('bench_score'))} | {_fmt_opt(tr.get('safe_pct'), 1, '%')} "
                f"| {_fmt_opt(tr.get('mean_raw_loss'), 4)} | {_fmt_opt(tr.get('worst_10pct_raw_recovery'))} |"
            )
        q33 = g3.get("quiet33")
        if isinstance(q33, Mapping):
            lines.extend(
                [
                    "",
                    f"- **Quiet-33**: `knocked_out={q33.get('knocked_out')}/{q33.get('n')}`, "
                    f"`pre32_in_band={_fmt_opt(q33.get('pre32_in_band_pct'), 2, '%')}`, "
                    f"`pre32_cmd_tv={_fmt_opt(q33.get('pre32_cmd_tv'), 4)}`, "
                    f"`pre32_loss={_fmt_opt(q33.get('pre32_loss'), 4)}`",
                ]
            )

    # Gate 4 breakdown table
    comp4 = g4.get("composite_11_track") if isinstance(g4, Mapping) else None
    if isinstance(comp4, Mapping) and isinstance(comp4.get("tracks"), Mapping):
        lines.extend(
            [
                "",
                "## 4. Gate 4 — Official 11-Track AIOGym Bench v2 / 官方11轨总表",
                "",
                "| Track / 赛道 | Score (0-100) | Safety % | Raw Mean `J` | Worst-10% Raw Rec | Static-MPC |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for tname in V2_ALL_11_TRACKS:
            tr = comp4["tracks"].get(tname) or {}
            lines.append(
                f"| `{tname}` | {_fmt_opt(tr.get('score'))} | {_fmt_opt(tr.get('safe_pct'), 1, '%')} "
                f"| {_fmt_opt(tr.get('mean_raw_loss'), 4)} | {_fmt_opt(tr.get('worst_10pct_raw_recovery'))} "
                f"| {_fmt_opt(tr.get('static_mpc_score'))} |"
            )
        lines.extend(
            [
                "",
                f"- **11-Track Overall / 11轨总分**: `{_fmt_opt(comp4.get('v2_overall_11_mean'))}/100` "
                f"(vs `{OMNIPLAN_MODEL_NAME}` `{OMNIPLAN_BENCH_V2_OVERALL_11:.2f}`)",
                f"- **Paired 8-Track vs Static-MPC / 可比8轨对比**: "
                f"Candidate `{_fmt_opt(comp4.get('aio_on_mpc_comparable_mean'))}` vs "
                f"Static-MPC `{_fmt_opt(comp4.get('mpc_comparable_mean'))}` (ref `{STATIC_MPC_BENCH_V2_PAIRED_8:.2f}`)",
            ]
        )
        mh = g4.get("mech_heldout_footnote")
        if isinstance(mh, Mapping):
            lines.append(
                f"- **Held-Out Mechanistic Footnote (`mech-heldout`, 14 plants)**: "
                f"Mean Raw `J={_fmt_opt(mh.get('mean_raw_loss'), 2)}`, Safe `{_fmt_opt(mh.get('safe_pct'), 1, '%')}` "
                f"(OmniPlan raw `J={mh.get('omniplan_mean_loss')}`, Static-MPC raw `J={mh.get('static_mpc_mean_loss')}`)"
            )

    return "\n".join(lines).rstrip() + "\n"


# ==============================================================================
# Top-Level Certification Orchestrator & CLI
# ==============================================================================
def certify_release(
    *,
    checkpoint: Optional[Union[str, Path]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    device: str = "auto",
    controller_type: Literal["auto", "m7", "m7_deep", "m6", "m2"] = "auto",
    preflight_only: bool = False,
    dev_mode: Literal["full", "fast"] = "full",
    include_official_bench_v2: bool = False,
    v1_refs_dir: Optional[Union[str, Path]] = None,
    v1_eval_json: Optional[Union[str, Path]] = None,
    include_blind_audit: bool = False,
    audit_seed: Optional[int] = None,
    blind_scipy_steps: int = 240,
    blind_scipy_episodes: int = 2,
    blind_mimo_steps: int = 900,
    blind_mimo_units: int = 12,
    conform_steps: int = 24,
    bench_v2_refs_path: Path = BENCH_V2_REFS_PATH,
    dev_bench_refs_path: Path = DEV_BENCH_REFS_PATH,
    thresholds: Optional[GoNoGoThresholds] = None,
) -> dict[str, Any]:
    """Orchestrate the full (or preflight-only) AIOGym2 release certification pipeline."""
    t_all = time.perf_counter()
    dev = resolve_device("cpu" if preflight_only and device == "auto" else device)

    if (not preflight_only) and checkpoint is None:
        raise ValueError("Full certification mode requires --checkpoint <path> (or pass --preflight-only / --dry-run)")
    if include_blind_audit and audit_seed is None:
        raise ValueError("--include-blind-audit requires an explicit fresh disjoint --audit-seed <int>")
    if audit_seed is not None:
        assert_fresh_audit_seed(int(audit_seed))

    # Load candidate controller once after static purity passes inside Gate 1
    gate1 = run_gate1_purity_and_contract(
        checkpoint_path=checkpoint,
        controller_type=controller_type,
        device=dev,
    )
    gate2 = run_gate2_conform_and_refs(
        conform_steps=conform_steps,
        bench_v2_refs_path=bench_v2_refs_path,
        dev_bench_refs_path=dev_bench_refs_path,
    )

    ckpt_purity = gate1.get("checkpoint_purity") or {}
    ctl_meta = dict(gate1.get("controller_meta") or {})
    ckpt_sha = ckpt_purity.get("sha256")
    tensor_sha = ckpt_purity.get("canonical_tensor_sha256")

    gate3: dict[str, Any]
    gate4: dict[str, Any]
    gate5: dict[str, Any]

    if preflight_only:
        gate3 = {"gate": "gate3_pure_dev", "status": "SKIPPED", "passed": False, "reason": "preflight_only mode"}
        gate4 = {
            "gate": "gate4_official_bench_v2",
            "status": "SKIPPED",
            "opted_in": False,
            "passed": False,
            "reason": "preflight_only mode (official exam untouched)",
        }
        gate5 = {
            "gate": "gate5_blind_audit",
            "status": "SKIPPED",
            "opted_in": False,
            "passed": False,
            "reason": "preflight_only mode",
        }
    else:
        if not gate1["passed"] or not gate2["passed"]:
            # Fail fast: do not burn GPU compute or touch official exam if Gate 1 or Gate 2 failed!
            block_reason = "blocked_by_failed_gate1_or_gate2"
            gate3 = {"gate": "gate3_pure_dev", "status": "SKIPPED", "passed": False, "reason": block_reason}
            gate4 = {
                "gate": "gate4_official_bench_v2",
                "status": "SKIPPED",
                "opted_in": bool(include_official_bench_v2),
                "passed": False,
                "reason": block_reason,
            }
            gate5 = {
                "gate": "gate5_blind_audit",
                "status": "SKIPPED",
                "opted_in": bool(include_blind_audit),
                "passed": False,
                "reason": block_reason,
            }
        else:
            assert checkpoint is not None
            ctl, _mode, loaded_meta = _load_certification_controller(
                checkpoint,
                controller_type=controller_type,
                device=dev,
                units="physical",
            )
            ctl_meta = loaded_meta

            gate3 = run_gate3_pure_dev(
                ctl,
                controller_meta=ctl_meta,
                device=dev,
                mode=dev_mode,
                dev_bench_refs_path=dev_bench_refs_path,
            )

            if include_official_bench_v2:
                gate4 = run_gate4_official_bench_v2(
                    ctl,
                    controller_meta=ctl_meta,
                    checkpoint_path=checkpoint,
                    checkpoint_sha256=ckpt_sha,
                    device=dev,
                    bench_v2_refs_path=bench_v2_refs_path,
                    v1_refs_dir=v1_refs_dir,
                    v1_eval_json=v1_eval_json,
                )
            else:
                gate4 = {
                    "gate": "gate4_official_bench_v2",
                    "status": "SKIPPED",
                    "opted_in": False,
                    "passed": False,
                    "reason": "Opt-in flag --include-official-bench-v2 not set (official exam untouched)",
                }

            if include_blind_audit:
                assert audit_seed is not None

                def _make_fresh_ctl() -> Any:
                    c_i, _, _ = _load_certification_controller(
                        checkpoint,
                        controller_type=controller_type,
                        device=dev,
                        units="physical",
                    )
                    return c_i

                gate5 = run_gate5_blind_audit(
                    _make_fresh_ctl,
                    model_name=str(ctl_meta.get("name", Path(checkpoint).stem)),
                    audit_seed=int(audit_seed),
                    device=dev,
                    scipy_steps=blind_scipy_steps,
                    scipy_episodes=blind_scipy_episodes,
                    mimo_steps=blind_mimo_steps,
                    mimo_units=blind_mimo_units,
                )
            else:
                gate5 = {
                    "gate": "gate5_blind_audit",
                    "status": "SKIPPED",
                    "opted_in": False,
                    "passed": False,
                    "reason": "Opt-in flag --include-blind-audit not set",
                }

    report: dict[str, Any] = {
        "schema": CERTIFICATION_SCHEMA,
        "metadata": {
            "mode": "preflight_only" if preflight_only else "full_certification",
            "model_name": ctl_meta.get("name") or (Path(checkpoint).stem if checkpoint else None),
            "controller_type": ctl_meta.get("type", controller_type),
            "checkpoint": str(Path(checkpoint).expanduser().resolve()) if checkpoint else None,
            "checkpoint_sha256": ckpt_sha,
            "canonical_tensor_sha256": tensor_sha,
            "device": dev,
            "git_commit": _git_short_commit(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "official_exam_touched": bool((not preflight_only) and include_official_bench_v2 and gate1["passed"] and gate2["passed"]),
            "elapsed_total_s": round(time.perf_counter() - t_all, 3),
        },
        "preflight_passed": bool(gate1["passed"] and gate2["passed"]),
        "gates": {
            "gate1_purity_and_contract": gate1,
            "gate2_conform_and_refs": gate2,
            "gate3_pure_dev": gate3,
            "gate4_official_bench_v2": gate4,
            "gate5_blind_audit": gate5,
        },
    }
    report["decision"] = evaluate_go_no_go(report, thresholds=thresholds)
    report["metadata"]["elapsed_total_s"] = round(time.perf_counter() - t_all, 3)

    # Validate strict RFC-8259 JSON serialization before writing/returning
    json_payload = dumps_strict(report, indent=2) + "\n"
    summary_md = render_certification_summary_md(report)

    if out_dir is not None:
        out_p = Path(out_dir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(out_p / "certification_report.json", json_payload)
        _write_text_atomic(out_p / "certification_summary.md", summary_md)

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Official Go/No-Go Release Certification & Zero-Leakage Gate Harness for AIOGym2"
    )
    ap.add_argument(
        "--checkpoint",
        "--ckpt",
        dest="checkpoint",
        type=str,
        default=None,
        help="Path to deployable candidate checkpoint (.pt or HF snapshot dir)",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory to write certification_report.json and certification_summary.md",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Execution device (default: auto; defaults to cpu in --preflight-only)",
    )
    ap.add_argument(
        "--controller-type",
        type=str,
        default="auto",
        choices=("auto", "m7", "m7_deep", "m6", "m2"),
        help="Candidate controller architecture loader mode (default: auto)",
    )
    ap.add_argument(
        "--preflight-only",
        "--dry-run",
        dest="preflight_only",
        action="store_true",
        default=False,
        help="Fast CPU preflight gate check (Gate 1 purity/AST/contract + Gate 2 hflash.conform 7/7 & ref hashes)",
    )
    ap.add_argument(
        "--dev-mode",
        type=str,
        default="full",
        choices=("full", "fast"),
        help="Gate 3 Pure-DEV mode (default: full = 720-step Full DEV + 9-track Pure-DEV v2)",
    )
    ap.add_argument(
        "--include-official-bench-v2",
        action="store_true",
        default=False,
        help="EXPLICIT OPT-IN: run Gate 4 official 11-track AIOGym Bench v2 (never enabled by default!)",
    )
    ap.add_argument(
        "--v1-refs-dir",
        type=str,
        default=None,
        help="Directory containing locked frozen H5 v1 *.refs.json packs (for live 7-track v1 + mech-heldout scoring)",
    )
    ap.add_argument(
        "--v1-eval-json",
        type=str,
        default=None,
        help="Path to manifest-verified v1 hflash_eval.json (alternative to --v1-refs-dir)",
    )
    ap.add_argument(
        "--include-blind-audit",
        action="store_true",
        default=False,
        help="EXPLICIT OPT-IN: run Gate 5 fresh-seed sealed blind_audit (requires --audit-seed)",
    )
    ap.add_argument(
        "--audit-seed",
        type=int,
        default=None,
        help="Fresh caller-supplied seed disjoint from train/dev/bench bands (required with --include-blind-audit)",
    )
    ap.add_argument("--blind-scipy-steps", type=int, default=240)
    ap.add_argument("--blind-scipy-episodes", type=int, default=2)
    ap.add_argument("--blind-mimo-steps", type=int, default=900)
    ap.add_argument("--blind-mimo-units", type=int, default=12)
    ap.add_argument("--quiet", action="store_true", default=False, help="Suppress stdout summary")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = certify_release(
        checkpoint=args.checkpoint,
        out_dir=args.out_dir,
        device=args.device,
        controller_type=args.controller_type,
        preflight_only=bool(args.preflight_only),
        dev_mode=args.dev_mode,
        include_official_bench_v2=bool(args.include_official_bench_v2),
        v1_refs_dir=args.v1_refs_dir,
        v1_eval_json=args.v1_eval_json,
        include_blind_audit=bool(args.include_blind_audit),
        audit_seed=args.audit_seed,
        blind_scipy_steps=int(args.blind_scipy_steps),
        blind_scipy_episodes=int(args.blind_scipy_episodes),
        blind_mimo_steps=int(args.blind_mimo_steps),
        blind_mimo_units=int(args.blind_mimo_units),
    )
    if not args.quiet:
        print(render_certification_summary_md(report), flush=True)
    if args.preflight_only:
        return 0 if report["preflight_passed"] else 1
    return 0 if report["decision"]["go"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
