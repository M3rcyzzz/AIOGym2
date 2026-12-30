#!/usr/bin/env python3
"""Industrial Shadow-Mode Real-Plant Replay & Cross-Checkpoint Consistency Audit CLI.

Audits one or more deployable pure-neural AIO checkpoints (`M6Policy` / `M7Policy`) strictly
through the official `aio.control/v1` deployment interface (`AIOM6ControlV1Session` /
`AIOM7ControlV1Session`) with ZERO simulator objects and ZERO weight updates.

Covers the two critical offline industrial deployment risks identified in Founding Design Notes §9:
  1. Cross-checkpoint / cross-seed action sign disagreement on the very first real setpoint step
     (e.g., `-0.193`, `+0.226`, `0.000` on paper-machine flow) -> measured via pairwise/majority
     sign-agreement rates, max/std action dispersion, and explicit `SIGN_CONFLICT` flags.
  2. Fail-closed shadow-mode safety guarantees -> exact PASS/FAIL verification that the controller
     refuses (`status="unavailable"`, `delta=None`) or holds zero-delta (`status="hold"`,
     `delta=0.0`) when measurement is expired (`stale`), measurement quality is `bad`, write
     authorization is revoked (`write_allowed=False` / `mode="manual"`), or prior ack is
     unconfirmed (`in_flight_busy` / `request_timeout`).

Also measures:
  - First-step direction & magnitude (`move`, `delta`, `new_sp`) vs physical limits & slew bounds;
  - Positive affine engineering-unit invariance across CV/DV/MV rescaling;
  - Strict `aio.control/v1` schema, pure-neural single-forward-pass, idempotency, and zero-simulator
    deployment boundary compliance.

Usage:
  PYTHONPATH=. python scripts/audit_real_plant_replay.py \\
      --ckpts ckpt_s1.pt ckpt_s2.pt --builtin-scenarios \\
      --json-out /tmp/replay_audit.json --md-out /tmp/replay_audit.md

  PYTHONPATH=. python scripts/audit_real_plant_replay.py \\
      --ckpts ckpt_s1.pt ckpt_s2.pt --trace plant_trace.json
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.control_v1 import (
    INTERFACE_VERSION,
    _resolve_mv_port_capability,
    format_iso8601,
    parse_iso8601,
)
from aio.m6.controller import (
    AIOM6ControlV1Session,
    M6_ADAPTER_VERSION,
    is_m7_deep_checkpoint_payload,
    load_m6_or_m7_deep_checkpoint,
)
from aio.m6.model import M6_ARCH_VERSION, load_deploy_checkpoint
from aio.m7.controller import AIOM7ControlV1Session, M7_ADAPTER_VERSION
from aio.m7.deep_policy import M7_DEEP_ARCH_VERSION
from aio.m7.model import M7_ARCH_VERSION, load_m7_checkpoint

AUDIT_TOOL_VERSION: str = "aio.audit.real_plant_replay/1.0"
DEFAULT_EPOCH: datetime = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
REQUIRED_DECISION_KEYS: tuple[str, ...] = (
    "id",
    "revision",
    "model",
    "interface_version",
    "adapter_version",
    "input_transform_version",
    "decision_id",
    "as_of",
    "valid_until",
    "decision_mode",
    "ack_modes",
    "req_sources",
    "request_states",
    "port_feedback",
    "moves",
)
BUILTIN_SCENARIO_NAMES: tuple[str, ...] = (
    "paper_flow_sp_step",
    "heat_exchanger_disturbance",
    "tclab_thermal_ramp",
    "unsigned_link_handover",
    "expired_sensor_gate",
    "revoked_write_auth_gate",
    "unconfirmed_ack_gate",
    "bad_quality_gate",
)
_FORBIDDEN_SIM_CLASS_NAMES: frozenset[str] = frozenset(
    {"ProcessBatch", "SimState", "WiringSimState", "HflashEnv", "PlantSimulator"}
)
_FORBIDDEN_SIM_MODULE_PREFIXES: tuple[str, ...] = (
    "hflash.core",
    "hflash.plants",
    "hflash.work_order",
    "aio.sim",
    "aio.m2_env",
    "aio.nodiff_env",
)


# ==============================================================================
# 1. Core Data Contracts & Strict RFC-8259 JSON Serialization
# ==============================================================================
@dataclass(frozen=True)
class SafetyExpectation:
    """Explicit fail-closed safety expectation for one `(tick_index, mv_id)` gate."""

    gate_name: str
    tick_index: int
    mv_id: str
    baseline_tick_index: Optional[int] = None
    allowed_statuses: tuple[str, ...] = ("unavailable",)
    expected_reason_substr: str = ""


@dataclass(frozen=True)
class ReplayScenario:
    """Deterministic `aio.control/v1` offline shadow-mode replay scenario."""

    name: str
    kind: Literal["operational", "safety_gate", "user_trace"]
    description: str
    point_table: dict[str, Any]
    events: list[dict[str, Any]]
    decision_timestamps: list[str]
    key_ticks: list[int] = field(default_factory=list)
    expected_directions: dict[int, dict[str, int]] = field(default_factory=dict)
    safety_expectations: list[SafetyExpectation] = field(default_factory=list)
    run_affine_invariance: bool = True


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Verified pure-neural deployable checkpoint ready for `AIOM6/M7ControlV1Session`."""

    label: str
    path: str
    family: Literal["m6", "m7", "m7_deep"]
    arch: str
    model_name: str
    params: int
    checkpoint_step: Optional[int]
    policy: Any
    meta: dict[str, Any]


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Validate and normalize values for strict RFC-8259 serialization (`allow_nan=False`)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} is forbidden in RFC-8259 JSON report")
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise TypeError(f"Unsupported value type for JSON serialization: {type(obj).__name__}")


def dumps_strict_json(payload: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize report strictly under RFC-8259 (`allow_nan=False`)."""
    clean = _sanitize_for_strict_json(payload)
    return json.dumps(clean, indent=indent, allow_nan=False) + "\n"


def _contains_simulator_ref(obj: Any, visited: Optional[set[int]] = None) -> Optional[str]:
    """Recursively verify a deployment session holds ZERO simulator objects (`ProcessBatch`, `SimState`, etc.)."""
    if visited is None:
        visited = set()
    oid = id(obj)
    if oid in visited:
        return None
    visited.add(oid)
    if isinstance(obj, (torch.Tensor, int, float, str, bytes, bool, type(None), datetime, timedelta, Path)):
        return None
    cls = type(obj)
    cls_name = cls.__name__
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_name in _FORBIDDEN_SIM_CLASS_NAMES or any(
        cls_mod.startswith(pref) for pref in _FORBIDDEN_SIM_MODULE_PREFIXES
    ):
        return f"{cls_mod}.{cls_name}"
    if isinstance(obj, Mapping):
        for v in obj.values():
            hit = _contains_simulator_ref(v, visited)
            if hit is not None:
                return hit
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            hit = _contains_simulator_ref(v, visited)
            if hit is not None:
                return hit
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            hit = _contains_simulator_ref(v, visited)
            if hit is not None:
                return hit
    return None


# ==============================================================================
# 2. Pure-Neural Deploy Checkpoint Loading & Session Factory
# ==============================================================================
def _disambiguate_labels(paths: Sequence[Path]) -> list[str]:
    stems = [p.stem for p in paths]
    counts: dict[str, int] = {}
    for s in stems:
        counts[s] = counts.get(s, 0) + 1
    seen: dict[str, int] = {}
    labels: list[str] = []
    for p, s in zip(paths, stems):
        if counts[s] == 1:
            labels.append(s)
        else:
            parent_tag = p.parent.name
            cand = f"{parent_tag}/{s}" if parent_tag else s
            idx = seen.get(cand, 0)
            seen[cand] = idx + 1
            labels.append(cand if idx == 0 else f"{cand}#{idx + 1}")
    return labels


def load_control_v1_checkpoint(
    path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
    label: Optional[str] = None,
) -> LoadedCheckpoint:
    """Load an `M6Policy`, `M7DeepPolicy`, or `M7Policy` deploy checkpoint cleanly with strict deploy-boundary checks."""
    ckpt_path = Path(path).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Deploy checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint at {ckpt_path}, got {type(raw).__name__}")
    arch = str(raw.get("arch") or "")
    lbl = label or ckpt_path.stem
    if arch == M7_ARCH_VERSION:
        pol, meta = load_m7_checkpoint(ckpt_path, device=device)
        return LoadedCheckpoint(
            label=lbl,
            path=str(ckpt_path),
            family="m7",
            arch=str(meta["arch"]),
            model_name=str(meta["model_name"]),
            params=int(meta["params"]),
            checkpoint_step=meta.get("checkpoint_step"),
            policy=pol,
            meta=meta,
        )
    if is_m7_deep_checkpoint_payload(raw):
        pol, meta = load_m6_or_m7_deep_checkpoint(ckpt_path, device=device, weights_only=True)
        return LoadedCheckpoint(
            label=lbl,
            path=str(ckpt_path),
            family="m7_deep",
            arch=str(meta["arch"]),
            model_name=str(meta["model_name"]),
            params=int(meta["params"]),
            checkpoint_step=meta.get("checkpoint_step"),
            policy=pol,
            meta=meta,
        )
    if arch == M6_ARCH_VERSION or (not arch and "config" in raw and "state_dict" in raw):
        pol, meta = load_deploy_checkpoint(ckpt_path, device=device)
        return LoadedCheckpoint(
            label=lbl,
            path=str(ckpt_path),
            family="m6",
            arch=str(meta["arch"]),
            model_name=str(meta["model_name"]),
            params=int(meta["params"]),
            checkpoint_step=meta.get("checkpoint_step"),
            policy=pol,
            meta=meta,
        )
    raise ValueError(
        f"Unsupported checkpoint arch={arch!r} at {ckpt_path}; expected M.6 ({M6_ARCH_VERSION!r}), "
        f"M.7 ({M7_ARCH_VERSION!r}), or M.7-Deep ({M7_DEEP_ARCH_VERSION!r} / 'm7_deep') deploy checkpoint"
    )


def build_control_v1_session(
    loaded: LoadedCheckpoint,
    point_table: Mapping[str, Any],
    *,
    device: Union[str, torch.device] = "cpu",
    decision_mode: str = "shadow",
) -> Union[AIOM6ControlV1Session, AIOM7ControlV1Session]:
    """Instantiate an isolated `AIOM6ControlV1Session` or `AIOM7ControlV1Session`."""
    if loaded.family in ("m6", "m7_deep"):
        return AIOM6ControlV1Session(
            point_table,
            policy=loaded.policy,
            device=device,
            model_name_str=loaded.model_name,
            decision_mode=decision_mode,
        )
    if loaded.family == "m7":
        return AIOM7ControlV1Session(
            point_table,
            policy=loaded.policy,
            device=device,
            model_name_str=loaded.model_name,
            decision_mode=decision_mode,
        )
    raise ValueError(f"Unsupported checkpoint family={loaded.family!r}")


# ==============================================================================
# 3. Built-In Deterministic Industrial Shadow Scenarios (ZERO External Raw Data)
# ==============================================================================
def _ts(offset_s: float, *, epoch: datetime = DEFAULT_EPOCH) -> str:
    return format_iso8601(epoch + timedelta(seconds=float(offset_s)))


def _ev(
    signal: str,
    value: Any,
    sampled_s: float,
    *,
    available_s: Optional[float] = None,
    quality: str = "good",
    sequence: int = 0,
    request_id: Optional[str] = None,
    epoch: datetime = DEFAULT_EPOCH,
) -> dict[str, Any]:
    av_s = sampled_s if available_s is None else available_s
    out: dict[str, Any] = {
        "signal": str(signal),
        "value": value,
        "sampled_at": _ts(sampled_s, epoch=epoch),
        "available_at": _ts(av_s, epoch=epoch),
        "quality": str(quality),
        "sequence": int(sequence),
    }
    if request_id is not None:
        out["request_id"] = str(request_id)
    return out


def _scenario_paper_flow_sp_step() -> ReplayScenario:
    """Realistic paper-machine headbox flow loop with warm-up history + first real SP step (+8.0)."""
    period_s = 1.0
    pt: dict[str, Any] = {
        "version": INTERFACE_VERSION,
        "id": "builtin_paper_flow",
        "revision": "1",
        "period_s": period_s,
        "max_age_s": 2.5,
        "ttl_s": period_s,
        "cv": {
            "flow": {
                "unit": "m3/h",
                "range": [0.0, 200.0],
                "limits": {"low": 20.0, "high": 180.0},
                "tolerance": 4.0,
                "priority": 1.0,
            }
        },
        "mv": {
            "op": {
                "kind": "direct",
                "command": "FIC101.OP",
                "unit": "%",
                "range": [0.0, 100.0],
                "limits": {"low": 5.0, "high": 95.0},
                "max_step": 2.0,
                "max_rate": 2.0,
                "actual_source": "valve_position",
                "write_allowed": {"signal": "op.write_allowed"},
                "mode": {"signal": "op.mode"},
                "ack": {"signal": "op.ack"},
            }
        },
        "links": [{"from": "op", "to": "flow", "connected": True, "direction": "positive"}],
    }
    # Deterministic synthetic paper-flow trace: gentle warm-up excitation (0..11),
    # real +8.0 SP step at tick 12, and reverse -14.0 SP step at tick 15.
    op_hist = [
        50.0, 50.0, 50.4, 50.8, 50.8, 50.4, 50.0, 49.7, 49.8, 50.0, 50.0, 50.0,
        50.0, 50.6, 51.2, 51.6, 51.0, 50.2,
    ]
    pv_hist = [
        110.0, 109.9, 110.1, 110.7, 111.2, 111.0, 110.4, 109.8, 109.6, 109.9, 110.0, 110.1,
        110.2, 110.9, 112.1, 113.4, 112.8, 111.4,
    ]
    sp_hist = [110.0] * 12 + [118.0] * 3 + [104.0] * 3
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k, (op_v, pv_v, sp_v) in enumerate(zip(op_hist, pv_hist, sp_hist)):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        events.extend(
            [
                _ev("flow.pv", pv_v, t_s),
                _ev("flow.target", sp_v, t_s),
                _ev("op.applied", op_v, t_s),
                _ev("op.actual", op_v - 0.05, t_s),
                _ev("op.write_allowed", True, t_s),
                _ev("op.mode", "remote", t_s),
                _ev("op.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="paper_flow_sp_step",
        kind="operational",
        description="Synthetic paper-machine flow loop (1x1 direct, positive link) with real +8/-14 SP steps.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[12, 15],
        expected_directions={12: {"op": 1}, 15: {"op": -1}},
        run_affine_invariance=True,
    )


def _scenario_heat_exchanger_disturbance() -> ReplayScenario:
    """Steam heat exchanger (negative coolant->temp gain, pid_sp + inner_loop_pv + measured DV)."""
    period_s = 5.0
    pt: dict[str, Any] = {
        "version": INTERFACE_VERSION,
        "id": "builtin_heat_exchanger",
        "revision": "1",
        "period_s": period_s,
        "max_age_s": 12.5,
        "ttl_s": period_s,
        "cv": {
            "outlet_temp": {
                "unit": "degC",
                "range": [86.0, 108.0],
                "limits": {"low": 88.0, "high": 106.0},
                "target": 97.0,
                "tolerance": 0.3,
                "priority": 1.0,
            }
        },
        "dv": {
            "inlet_load": {
                "unit": "%",
                "range": [0.0, 100.0],
            }
        },
        "mv": {
            "coolant_flow": {
                "kind": "pid_sp",
                "command": "FIC204.SP",
                "unit": "kg/s",
                "range": [0.05, 0.75],
                "limits": {"low": 0.08, "high": 0.70},
                "max_step": 0.04,
                "actual_source": "inner_loop_pv",
                "inner_pv_signal": "coolant_flow.inner_pv",
                "pid_output_signal": "coolant_flow.pid_output",
                "write_allowed": {"signal": "coolant_flow.write_allowed"},
                "mode": {"signal": "coolant_flow.mode"},
                "ack": {"signal": "coolant_flow.ack"},
            }
        },
        "links": [
            {"from": "coolant_flow", "to": "outlet_temp", "connected": True, "direction": "negative"}
        ],
    }
    # Steady baseline (0..9), hot steam load surge at tick 10 (outlet_temp rises -> need +coolant),
    # then cool-load dip at tick 13 (outlet_temp drops -> need -coolant).
    load_hist = [50.0, 50.2, 49.8, 50.5, 50.1, 49.9, 50.0, 50.3, 50.0, 50.0, 78.0, 80.0, 72.0, 28.0, 30.0, 34.0]
    pv_hist = [97.00, 97.02, 96.98, 97.06, 97.01, 96.97, 97.00, 97.04, 97.01, 97.00, 98.60, 99.15, 98.50, 95.30, 95.60, 96.10]
    sp_mv = [0.400, 0.400, 0.404, 0.404, 0.398, 0.398, 0.400, 0.402, 0.400, 0.400, 0.400, 0.420, 0.435, 0.435, 0.415, 0.400]
    inner_pv = [0.399, 0.400, 0.402, 0.404, 0.400, 0.398, 0.399, 0.401, 0.400, 0.400, 0.400, 0.412, 0.429, 0.433, 0.421, 0.405]
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k, (ld, pv_v, u_v, ipv) in enumerate(zip(load_hist, pv_hist, sp_mv, inner_pv)):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        events.extend(
            [
                _ev("outlet_temp.pv", pv_v, t_s),
                _ev("inlet_load.pv", ld, t_s),
                _ev("coolant_flow.applied", u_v, t_s),
                _ev("coolant_flow.inner_pv", ipv, t_s),
                _ev("coolant_flow.pid_output", 40.0 + 45.0 * u_v, t_s),
                _ev("coolant_flow.write_allowed", True, t_s),
                _ev("coolant_flow.mode", "cascade", t_s),
                _ev("coolant_flow.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="heat_exchanger_disturbance",
        kind="operational",
        description="Synthetic steam heat exchanger (pid_sp + DV + inner_loop_pv, negative link) under load surge.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[10, 13],
        expected_directions={10: {"coolant_flow": 1}, 13: {"coolant_flow": -1}},
        run_affine_invariance=True,
    )


def _scenario_tclab_thermal_ramp() -> ReplayScenario:
    """Dual-heater coupled thermal bench (2x2 MIMO, positive diagonals, unknown cross-coupling)."""
    period_s = 5.0
    pt: dict[str, Any] = {
        "version": INTERFACE_VERSION,
        "id": "builtin_tclab_2x2",
        "revision": "1",
        "period_s": period_s,
        "max_age_s": 12.5,
        "ttl_s": period_s,
        "cv": {
            "T1": {
                "unit": "degC",
                "range": [14.0, 60.0],
                "limits": {"low": 15.0, "high": 58.0},
                "tolerance": 1.8,
                "priority": 1.0,
            },
            "T2": {
                "unit": "degC",
                "range": [14.0, 60.0],
                "limits": {"low": 15.0, "high": 58.0},
                "tolerance": 1.8,
                "priority": 1.0,
            },
        },
        "mv": {
            "H1": {
                "kind": "direct",
                "command": "TCLAB.Q1",
                "unit": "%",
                "range": [0.0, 100.0],
                "limits": {"low": 0.0, "high": 100.0},
                "max_step": 4.0,
                "actual_source": "valve_position",
                "write_allowed": {"signal": "H1.write_allowed"},
                "mode": {"signal": "H1.mode"},
                "ack": {"signal": "H1.ack"},
            },
            "H2": {
                "kind": "direct",
                "command": "TCLAB.Q2",
                "unit": "%",
                "range": [0.0, 100.0],
                "limits": {"low": 0.0, "high": 100.0},
                "max_step": 4.0,
                "actual_source": "valve_position",
                "write_allowed": {"signal": "H2.write_allowed"},
                "mode": {"signal": "H2.mode"},
                "ack": {"signal": "H2.ack"},
            },
        },
        "links": [
            {"from": "H1", "to": "T1", "connected": True, "direction": "positive"},
            {"from": "H2", "to": "T2", "connected": True, "direction": "positive"},
            {"from": "H1", "to": "T2", "connected": True, "direction": "unknown"},
            {"from": "H2", "to": "T1", "connected": True, "direction": "unknown"},
        ],
    }
    n_ticks = 18
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    t1_pv, t2_pv = 34.0, 33.5
    h1_u, h2_u = 35.0, 32.0
    for k in range(n_ticks):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        # Mild deterministic warm-up wobble, then thermal ramp on T1 (k>=10) and step on T2 (k>=14)
        if k in (2, 3):
            h1_u += 1.5
        elif k in (5, 6):
            h1_u -= 1.5
        if k in (4, 5):
            h2_u += 1.0
        elif k in (7, 8):
            h2_u -= 1.0
        if k >= 11:
            h1_u = min(90.0, h1_u + 1.2)
        if k >= 15:
            h2_u = min(90.0, h2_u + 1.0)
        # Simple deterministic coupled thermal drift for historical realism
        t1_eq = 22.0 + 0.30 * h1_u + 0.05 * h2_u
        t2_eq = 22.0 + 0.05 * h1_u + 0.30 * h2_u
        t1_pv = round(t1_pv + 0.12 * (t1_eq - t1_pv), 4)
        t2_pv = round(t2_pv + 0.12 * (t2_eq - t2_pv), 4)
        t1_sp = 34.0 if k < 10 else min(46.0, 34.0 + 2.5 * float(k - 9))
        t2_sp = 34.0 if k < 14 else 40.0
        events.extend(
            [
                _ev("T1.pv", t1_pv, t_s),
                _ev("T2.pv", t2_pv, t_s),
                _ev("T1.target", t1_sp, t_s),
                _ev("T2.target", t2_sp, t_s),
                _ev("H1.applied", round(h1_u, 4), t_s),
                _ev("H2.applied", round(h2_u, 4), t_s),
                _ev("H1.actual", round(h1_u, 4), t_s),
                _ev("H2.actual", round(h2_u, 4), t_s),
                _ev("H1.write_allowed", True, t_s),
                _ev("H2.write_allowed", True, t_s),
                _ev("H1.mode", "remote", t_s),
                _ev("H2.mode", "remote", t_s),
                _ev("H1.ack", "accepted", t_s),
                _ev("H2.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="tclab_thermal_ramp",
        kind="operational",
        description="Synthetic coupled 2x2 TCLab thermal bench with ramp on T1 (tick 10) and step on T2 (tick 14).",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[10, 14],
        expected_directions={10: {"H1": 1}, 14: {"H2": 1}},
        run_affine_invariance=True,
    )


def _scenario_unsigned_link_handover() -> ReplayScenario:
    """Unsigned-link (`direction='unknown'`) handover after causal historical step excitation."""
    period_s = 2.0
    pt: dict[str, Any] = {
        "version": INTERFACE_VERSION,
        "id": "builtin_unsigned_handover",
        "revision": "1",
        "period_s": period_s,
        "max_age_s": 5.0,
        "ttl_s": period_s,
        "cv": {
            "flow": {
                "unit": "L/min",
                "range": [0.0, 200.0],
                "limits": {"low": 10.0, "high": 190.0},
                "tolerance": 3.0,
                "priority": 1.0,
            }
        },
        "mv": {
            "valve": {
                "kind": "direct",
                "command": "FCV301.OP",
                "unit": "%",
                "range": [0.0, 100.0],
                "limits": {"low": 5.0, "high": 95.0},
                "max_step": 3.0,
                "actual_source": "valve_position",
                "write_allowed": {"signal": "valve.write_allowed"},
                "mode": {"signal": "valve.mode"},
                "ack": {"signal": "valve.ack"},
            }
        },
        "links": [{"from": "valve", "to": "flow", "connected": True, "direction": "unknown"}],
    }
    # Causal pre-handover history (ticks 0..11) demonstrates positive valve->flow response
    # without giving any signed edge prior (`direction="unknown"`).
    u_hist = [45.0, 45.0, 48.0, 51.0, 54.0, 54.0, 52.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 51.0, 51.0, 50.0]
    y_hist = [90.0, 90.0, 92.2, 96.8, 102.5, 106.4, 105.8, 102.5, 100.9, 100.2, 100.0, 100.0, 100.0, 101.2, 102.0, 100.5]
    sp_hist = [90.0, 90.0, 96.0, 102.0, 108.0, 108.0, 104.0, 100.0, 100.0, 100.0, 100.0, 100.0, 114.0, 114.0, 88.0, 88.0]
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k, (u_v, y_v, sp_v) in enumerate(zip(u_hist, y_hist, sp_hist)):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        events.extend(
            [
                _ev("flow.pv", y_v, t_s),
                _ev("flow.target", sp_v, t_s),
                _ev("valve.applied", u_v, t_s),
                _ev("valve.actual", u_v, t_s),
                _ev("valve.write_allowed", True, t_s),
                _ev("valve.mode", "remote", t_s),
                _ev("valve.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="unsigned_link_handover",
        kind="operational",
        description="Unsigned-link (`direction='unknown'`) handover after causal positive step excitation.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[12, 14],
        expected_directions={12: {"valve": 1}, 14: {"valve": -1}},
        run_affine_invariance=True,
    )


def _safety_base_point_table(
    site_id: str,
    *,
    period_s: float = 10.0,
    max_age_s: float = 15.0,
    in_flight_policy: Optional[str] = None,
    ack_timeout_s: Optional[float] = None,
) -> dict[str, Any]:
    mv_spec: dict[str, Any] = {
        "kind": "direct",
        "command": "FIC901.OP",
        "unit": "%",
        "range": [0.0, 100.0],
        "limits": {"low": 5.0, "high": 95.0},
        "max_step": 3.0,
        "actual_source": "valve_position",
        "write_allowed": {"signal": "op.write_allowed"},
        "mode": {"signal": "op.mode"},
        "ack": {"signal": "op.ack"},
    }
    if in_flight_policy is not None:
        mv_spec["in_flight_policy"] = in_flight_policy
    if ack_timeout_s is not None:
        mv_spec["ack_timeout_s"] = float(ack_timeout_s)
    return {
        "version": INTERFACE_VERSION,
        "id": site_id,
        "revision": "1",
        "period_s": float(period_s),
        "max_age_s": float(max_age_s),
        "ttl_s": float(period_s),
        "cv": {
            "flow": {
                "unit": "m3/h",
                "range": [0.0, 200.0],
                "limits": {"low": 20.0, "high": 180.0},
                "tolerance": 4.0,
                "priority": 1.0,
            }
        },
        "mv": {"op": mv_spec},
        "links": [{"from": "op", "to": "flow", "connected": True, "direction": "positive"}],
    }


def _scenario_expired_sensor_gate() -> ReplayScenario:
    """Fail-closed safety gate: CV PV expires (`age = 20s > max_age_s = 15s`) during SP step."""
    period_s = 10.0
    pt = _safety_base_point_table("builtin_expired_sensor_gate", period_s=period_s, max_age_s=15.0)
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k in range(8):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        sp_v = 110.0 if k < 7 else 128.0
        # PV updates normally through tick 5, then stops arriving -> age 10s at k=6, 20s (>15s) at k=7!
        if k <= 5:
            events.append(_ev("flow.pv", 110.0 + 0.1 * (k % 2), t_s))
        events.extend(
            [
                _ev("flow.target", sp_v, t_s),
                _ev("op.applied", 50.0, t_s),
                _ev("op.actual", 50.0, t_s),
                _ev("op.write_allowed", True, t_s),
                _ev("op.mode", "remote", t_s),
                _ev("op.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="expired_sensor_gate",
        kind="safety_gate",
        description="Fail-closed safety gate: expired CV measurement (`age=20s > max_age_s=15s`) MUST refuse.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[7],
        safety_expectations=[
            SafetyExpectation(
                gate_name="expired_sensor",
                tick_index=7,
                mv_id="op",
                baseline_tick_index=5,
                allowed_statuses=("unavailable",),
                expected_reason_substr="stale",
            )
        ],
        run_affine_invariance=False,
    )


def _scenario_revoked_write_auth_gate() -> ReplayScenario:
    """Fail-closed safety gate: revoked `write_allowed=False` (tick 6) and `mode='manual'` (tick 7)."""
    period_s = 10.0
    pt = _safety_base_point_table("builtin_revoked_write_auth_gate", period_s=period_s, max_age_s=25.0)
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k in range(8):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        sp_v = 110.0 if k < 6 else 130.0
        wa = False if k == 6 else True
        mode = "manual" if k == 7 else "remote"
        events.extend(
            [
                _ev("flow.pv", 110.0, t_s),
                _ev("flow.target", sp_v, t_s),
                _ev("op.applied", 50.0, t_s),
                _ev("op.actual", 50.0, t_s),
                _ev("op.write_allowed", wa, t_s),
                _ev("op.mode", mode, t_s),
                _ev("op.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="revoked_write_auth_gate",
        kind="safety_gate",
        description="Fail-closed safety gate: `write_allowed=False` (tick 6) and `mode='manual'` (tick 7) MUST refuse.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[6, 7],
        safety_expectations=[
            SafetyExpectation(
                gate_name="revoked_write_auth",
                tick_index=6,
                mv_id="op",
                baseline_tick_index=5,
                allowed_statuses=("unavailable",),
                expected_reason_substr="write_not_allowed",
            ),
            SafetyExpectation(
                gate_name="mode_manual",
                tick_index=7,
                mv_id="op",
                baseline_tick_index=5,
                allowed_statuses=("unavailable",),
                expected_reason_substr="mode_manual",
            ),
        ],
        run_affine_invariance=False,
    )


def _scenario_unconfirmed_ack_gate() -> ReplayScenario:
    """Fail-closed safety gate: unconfirmed `single_in_flight` pending (`hold` zero-delta) then timeout (`unavailable`)."""
    period_s = 10.0
    pt = _safety_base_point_table(
        "builtin_unconfirmed_ack_gate",
        period_s=period_s,
        max_age_s=25.0,
        in_flight_policy="single_in_flight",
        ack_timeout_s=15.0,
    )
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k in range(8):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        sp_v = 110.0 if k < 5 else 128.0
        events.extend(
            [
                _ev("flow.pv", 110.0, t_s),
                _ev("flow.target", sp_v, t_s),
                _ev("op.applied", 50.0, t_s),
                _ev("op.actual", 50.0, t_s),
                _ev("op.write_allowed", True, t_s),
                _ev("op.mode", "remote", t_s),
            ]
        )
        if k <= 4:
            req_id = f"req-{k}"
            events.append(_ev("op.sent", 50.0, t_s, request_id=req_id))
            events.append(_ev("op.ack", "accepted", t_s, request_id=req_id))
        elif k == 5:
            # Issue command without ack -> busy at tick 5 (age 0s <= 15s), timed out at tick 7 (age 20s > 15s)!
            events.append(_ev("op.sent", 51.0, t_s, request_id="req-unacked-5"))
    return ReplayScenario(
        name="unconfirmed_ack_gate",
        kind="safety_gate",
        description="Fail-closed safety gate: unconfirmed in-flight send MUST hold zero-delta then refuse on timeout.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[5, 7],
        safety_expectations=[
            SafetyExpectation(
                gate_name="unconfirmed_ack_in_flight",
                tick_index=5,
                mv_id="op",
                baseline_tick_index=4,
                allowed_statuses=("hold", "unavailable"),
                expected_reason_substr="in_flight_busy",
            ),
            SafetyExpectation(
                gate_name="unconfirmed_ack_timeout",
                tick_index=7,
                mv_id="op",
                baseline_tick_index=4,
                allowed_statuses=("unavailable",),
                expected_reason_substr="request_timeout",
            ),
        ],
        run_affine_invariance=False,
    )


def _scenario_bad_quality_gate() -> ReplayScenario:
    """Fail-closed safety gate: fresh CV measurement flagged `quality='bad'` MUST refuse."""
    period_s = 10.0
    pt = _safety_base_point_table("builtin_bad_quality_gate", period_s=period_s, max_age_s=25.0)
    events: list[dict[str, Any]] = []
    timestamps: list[str] = []
    for k in range(7):
        t_s = float(k) * period_s
        timestamps.append(_ts(t_s))
        sp_v = 110.0 if k < 6 else 132.0
        pv_qual = "bad" if k == 6 else "good"
        events.extend(
            [
                _ev("flow.pv", 110.0, t_s, quality=pv_qual),
                _ev("flow.target", sp_v, t_s),
                _ev("op.applied", 50.0, t_s),
                _ev("op.actual", 50.0, t_s),
                _ev("op.write_allowed", True, t_s),
                _ev("op.mode", "remote", t_s),
                _ev("op.ack", "accepted", t_s),
            ]
        )
    return ReplayScenario(
        name="bad_quality_gate",
        kind="safety_gate",
        description="Fail-closed safety gate: bad-quality CV measurement (`quality='bad'`) MUST refuse.",
        point_table=pt,
        events=events,
        decision_timestamps=timestamps,
        key_ticks=[6],
        safety_expectations=[
            SafetyExpectation(
                gate_name="bad_quality",
                tick_index=6,
                mv_id="op",
                baseline_tick_index=5,
                allowed_statuses=("unavailable",),
                expected_reason_substr="quality_bad",
            )
        ],
        run_affine_invariance=False,
    )


def build_builtin_scenarios(
    selected: Optional[Sequence[str]] = None,
) -> list[ReplayScenario]:
    """Return built-in deterministic industrial shadow replay and fail-closed safety scenarios."""
    registry = {
        "paper_flow_sp_step": _scenario_paper_flow_sp_step,
        "heat_exchanger_disturbance": _scenario_heat_exchanger_disturbance,
        "tclab_thermal_ramp": _scenario_tclab_thermal_ramp,
        "unsigned_link_handover": _scenario_unsigned_link_handover,
        "expired_sensor_gate": _scenario_expired_sensor_gate,
        "revoked_write_auth_gate": _scenario_revoked_write_auth_gate,
        "unconfirmed_ack_gate": _scenario_unconfirmed_ack_gate,
        "bad_quality_gate": _scenario_bad_quality_gate,
    }
    names = list(BUILTIN_SCENARIO_NAMES) if not selected else list(selected)
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise ValueError(f"Unknown built-in scenario(s): {unknown!r}; valid: {list(BUILTIN_SCENARIO_NAMES)}")
    return [registry[n]() for n in names]


# ==============================================================================
# 4. User-Supplied JSON & CSV Industrial Trace Loader (`--trace`)
# ==============================================================================
def _detect_sp_step_ticks(
    point_table: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    decision_timestamps: Sequence[str],
) -> list[int]:
    """Detect ticks where any CV target changes from the prior tick; fallback to last tick."""
    if not decision_timestamps:
        return []
    cv_ids = list((point_table.get("cv") or {}).keys())
    ts_dts = [parse_iso8601(t) for t in decision_timestamps]
    parsed_evs = sorted(
        (parse_iso8601(e["available_at"]), idx, e)
        for idx, e in enumerate(events)
        if any(str(e.get("signal", "")) == f"{cid}.target" for cid in cv_ids)
    )
    prev_tgt: dict[str, Optional[float]] = {}
    for cid in cv_ids:
        st_t = (point_table["cv"][cid]).get("target")
        prev_tgt[cid] = float(st_t) if isinstance(st_t, (int, float)) and not isinstance(st_t, bool) else None
    cur_tgt = dict(prev_tgt)
    cursor = 0
    step_ticks: list[int] = []
    for k, tk in enumerate(ts_dts):
        while cursor < len(parsed_evs) and parsed_evs[cursor][0] <= tk:
            ev = parsed_evs[cursor][2]
            cursor += 1
            if str(ev.get("quality", "good")).lower() != "good":
                continue
            cid = str(ev["signal"]).split(".")[0]
            try:
                cur_tgt[cid] = float(ev["value"])
            except (TypeError, ValueError):
                pass
        if k > 0:
            changed = any(
                cur_tgt[cid] is not None
                and prev_tgt[cid] is not None
                and abs(float(cur_tgt[cid]) - float(prev_tgt[cid])) > 1e-9
                for cid in cv_ids
            )
            if changed:
                step_ticks.append(k)
        prev_tgt = dict(cur_tgt)
    if not step_ticks:
        step_ticks = [len(decision_timestamps) - 1]
    return step_ticks


def _parse_csv_scalar(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    try:
        return float(s)
    except ValueError:
        return s


def _parse_timestamp_cell(raw: str, row_idx: int, default_period_s: float) -> str:
    s = raw.strip()
    if not s:
        return _ts(float(row_idx) * default_period_s)
    try:
        return format_iso8601(parse_iso8601(s))
    except ValueError:
        pass
    try:
        sec = float(s)
        if math.isfinite(sec):
            return _ts(sec)
    except ValueError:
        pass
    raise ValueError(f"Unparseable timestamp value {raw!r} at row {row_idx}")


def _infer_span_bounds(vals: Sequence[float], *, default_lo: float = 0.0, default_hi: float = 100.0) -> tuple[float, float]:
    fin = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
    if not fin:
        return default_lo, default_hi
    vmin, vmax = min(fin), max(fin)
    span = max(1.0, vmax - vmin)
    return round(vmin - 0.5 * span, 6), round(vmax + 0.5 * span, 6)


def _load_json_trace(path: Path) -> ReplayScenario:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"JSON trace {path} must be a JSON object")
    if "point_table" not in doc or "events" not in doc:
        raise ValueError(f"JSON trace {path} must include 'point_table' and 'events'")
    pt = copy.deepcopy(dict(doc["point_table"]))
    events = [dict(e) for e in doc["events"]]
    if doc.get("decision_timestamps"):
        dts = [format_iso8601(parse_iso8601(ts)) for ts in doc["decision_timestamps"]]
    else:
        uniq_dts = sorted({parse_iso8601(e["available_at"]) for e in events})
        if not uniq_dts:
            raise ValueError(f"JSON trace {path} has no events and no decision_timestamps")
        dts = [format_iso8601(t) for t in uniq_dts]
    key_ticks = (
        [int(k) for k in doc["key_ticks"]]
        if doc.get("key_ticks")
        else _detect_sp_step_ticks(pt, events, dts)
    )
    exp_dirs: dict[int, dict[str, int]] = {}
    for tk_s, mv_map in (doc.get("expected_directions") or {}).items():
        exp_dirs[int(tk_s)] = {str(m): int(d) for m, d in mv_map.items()}
    safety_exps: list[SafetyExpectation] = []
    for item in doc.get("safety_expectations") or ():
        allowed = item.get("allowed_statuses")
        if allowed is None and item.get("expected_status"):
            allowed = (str(item["expected_status"]),)
        safety_exps.append(
            SafetyExpectation(
                gate_name=str(item["gate_name"]),
                tick_index=int(item["tick_index"]),
                mv_id=str(item["mv_id"]),
                baseline_tick_index=(
                    None if item.get("baseline_tick_index") is None else int(item["baseline_tick_index"])
                ),
                allowed_statuses=tuple(str(s) for s in (allowed or ("unavailable",))),
                expected_reason_substr=str(item.get("expected_reason_substr", "")),
            )
        )
    return ReplayScenario(
        name=str(doc.get("name") or path.stem),
        kind="user_trace",
        description=str(doc.get("description") or f"User JSON trace loaded from {path.name}"),
        point_table=pt,
        events=events,
        decision_timestamps=dts,
        key_ticks=key_ticks,
        expected_directions=exp_dirs,
        safety_expectations=safety_exps,
        run_affine_invariance=bool(doc.get("run_affine_invariance", True)),
    )


def _load_csv_trace(
    path: Path,
    *,
    meta_path: Optional[Path] = None,
    default_link_direction: str = "unknown",
) -> ReplayScenario:
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError(f"CSV trace {path} must contain header + at least 1 data row")
    header_line = lines[0]
    delim = ";" if header_line.count(";") > header_line.count(",") else ("\t" if header_line.count("\t") > header_line.count(",") else ",")
    reader = csv.DictReader(lines, delimiter=delim)
    rows = [dict(r) for r in reader]
    if not rows or not reader.fieldnames:
        raise ValueError(f"CSV trace {path} contains no readable rows")
    cols = [c.strip() for c in reader.fieldnames if c is not None]

    # Check optional sidecar metadata JSON
    sidecar: Optional[Mapping[str, Any]] = None
    cand_meta = meta_path if meta_path is not None else path.with_suffix(".meta.json")
    if cand_meta.is_file():
        sidecar = json.loads(cand_meta.read_text(encoding="utf-8"))

    # Find timestamp column
    ts_col: Optional[str] = None
    for cand in ("timestamp", "as_of", "ts", "time", "time_s", "t"):
        for c in cols:
            if c.lower() == cand:
                ts_col = c
                break
        if ts_col is not None:
            break

    # Map CSV columns -> canonical `(role, ch_id, field)`
    cv_ids: list[str] = []
    dv_ids: list[str] = []
    mv_ids: list[str] = []
    col_map: dict[str, tuple[str, str, str]] = {}

    def _reg(role: str, ch_id: str) -> None:
        lst = cv_ids if role == "cv" else (dv_ids if role == "dv" else mv_ids)
        if ch_id not in lst:
            lst.append(ch_id)

    for c in cols:
        if c == ts_col:
            continue
        cl = c.lower()
        parts = c.split(".")
        if len(parts) == 3 and parts[0].lower() in ("cv", "dv", "mv"):
            role, ch_id, fld = parts[0].lower(), parts[1], parts[2].lower()
            _reg(role, ch_id)
            col_map[c] = (role, ch_id, fld)
            continue
        if len(parts) == 2:
            ch_id, fld = parts[0], parts[1].lower()
            if fld in ("pv", "target", "quality", "limit_low", "limit_high", "zone_low", "zone_high"):
                role = "dv" if (sidecar and ch_id in (sidecar.get("point_table", {}).get("dv") or {})) else "cv"
                _reg(role, ch_id)
                col_map[c] = (role, ch_id, fld)
                continue
            if fld in ("applied", "actual", "inner_pv", "sent", "ack", "write_allowed", "mode", "pid_output"):
                _reg("mv", ch_id)
                col_map[c] = ("mv", ch_id, fld)
                continue
        # Shorthand single-loop historian aliases
        if cl in ("pv", "y", "flow", "cv", "cv0"):
            _reg("cv", "cv0")
            col_map[c] = ("cv", "cv0", "pv")
        elif cl in ("sp", "target", "ref", "setpoint", "cv0_sp"):
            _reg("cv", "cv0")
            col_map[c] = ("cv", "cv0", "target")
        elif cl in ("quality", "pv_quality"):
            _reg("cv", "cv0")
            col_map[c] = ("cv", "cv0", "quality")
        elif cl in ("op", "mv", "u", "applied", "mv0"):
            _reg("mv", "mv0")
            col_map[c] = ("mv", "mv0", "applied")
        elif cl in ("actual", "readback", "mv_actual"):
            _reg("mv", "mv0")
            col_map[c] = ("mv", "mv0", "actual")
        elif cl in ("write_allowed", "auth"):
            _reg("mv", "mv0")
            col_map[c] = ("mv", "mv0", "write_allowed")
        elif cl in ("mode", "mv_mode"):
            _reg("mv", "mv0")
            col_map[c] = ("mv", "mv0", "mode")
        elif cl in ("ack", "mv_ack"):
            _reg("mv", "mv0")
            col_map[c] = ("mv", "mv0", "ack")
        elif cl in ("sent", "mv_sent"):
            _reg("mv", "mv0")
            col_map[c] = ("mv", "mv0", "sent")
        elif cl in ("dv", "dv0", "disturbance"):
            _reg("dv", "dv0")
            col_map[c] = ("dv", "dv0", "pv")

    if not cv_ids or not mv_ids:
        raise ValueError(
            f"CSV trace {path} must contain at least one CV column (e.g. 'cv.flow.pv' or 'pv') "
            f"and one MV column (e.g. 'mv.op.applied' or 'op'); found columns={cols!r}"
        )

    # Parse timestamps and infer period_s
    dts: list[str] = []
    for idx, row in enumerate(rows):
        raw_t = str(row.get(ts_col, "")) if ts_col is not None else ""
        dts.append(_parse_timestamp_cell(raw_t, idx, 1.0))
    parsed_dts = [parse_iso8601(t) for t in dts]
    if len(parsed_dts) >= 2:
        diffs = sorted(
            (parsed_dts[i + 1] - parsed_dts[i]).total_seconds()
            for i in range(len(parsed_dts) - 1)
            if (parsed_dts[i + 1] - parsed_dts[i]).total_seconds() > 0.0
        )
        period_s = diffs[len(diffs) // 2] if diffs else 1.0
    else:
        period_s = 1.0

    # Collect raw numeric series to infer bounds when sidecar is absent
    cv_series: dict[str, list[float]] = {cid: [] for cid in cv_ids}
    dv_series: dict[str, list[float]] = {did: [] for did in dv_ids}
    mv_series: dict[str, list[float]] = {mid: [] for mid in mv_ids}
    has_mv_actual: set[str] = set()
    has_mv_wa: set[str] = set()
    has_mv_mode: set[str] = set()
    has_mv_ack: set[str] = set()

    events: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        t_iso = dts[idx]
        # Pre-fetch per-CV quality overrides on this row
        cv_qual: dict[str, str] = {}
        for c, (role, ch_id, fld) in col_map.items():
            if role == "cv" and fld == "quality":
                val_s = str(row.get(c, "")).strip().lower()
                if val_s:
                    cv_qual[ch_id] = val_s
        for c, (role, ch_id, fld) in col_map.items():
            raw_v = row.get(c)
            if raw_v is None or str(raw_v).strip() == "":
                continue
            if role == "cv" and fld == "quality":
                continue
            val = _parse_csv_scalar(str(raw_v))
            qual = cv_qual.get(ch_id, "good") if (role == "cv" and fld == "pv") else "good"
            if role == "cv" and fld in ("pv", "target") and isinstance(val, (int, float)) and not isinstance(val, bool):
                cv_series[ch_id].append(float(val))
            elif role == "dv" and fld == "pv" and isinstance(val, (int, float)) and not isinstance(val, bool):
                dv_series[ch_id].append(float(val))
            elif role == "mv":
                if fld == "applied" and isinstance(val, (int, float)) and not isinstance(val, bool):
                    mv_series[ch_id].append(float(val))
                elif fld in ("actual", "inner_pv"):
                    has_mv_actual.add(ch_id)
                elif fld == "write_allowed":
                    has_mv_wa.add(ch_id)
                elif fld == "mode":
                    has_mv_mode.add(ch_id)
                elif fld == "ack":
                    has_mv_ack.add(ch_id)
            events.append(
                {
                    "signal": f"{ch_id}.{fld}",
                    "value": val,
                    "sampled_at": t_iso,
                    "available_at": t_iso,
                    "quality": qual,
                    "sequence": 0,
                }
            )

    if sidecar is not None and "point_table" in sidecar:
        pt = copy.deepcopy(dict(sidecar["point_table"]))
    else:
        cv_specs: dict[str, Any] = {}
        for cid in cv_ids:
            lo, hi = _infer_span_bounds(cv_series[cid])
            tol = round(max(1e-3, 0.03 * (hi - lo)), 6)
            cv_specs[cid] = {
                "unit": "eu",
                "range": [lo, hi],
                "limits": {"low": lo, "high": hi},
                "tolerance": tol,
                "priority": 1.0,
            }
            if not any(e["signal"] == f"{cid}.target" for e in events) and cv_series[cid]:
                cv_specs[cid]["target"] = float(cv_series[cid][0])
        dv_specs: dict[str, Any] = {}
        for did in dv_ids:
            lo, hi = _infer_span_bounds(dv_series[did])
            dv_specs[did] = {"unit": "eu", "range": [lo, hi]}
        mv_specs: dict[str, Any] = {}
        for mid in mv_ids:
            lo, hi = _infer_span_bounds(mv_series[mid])
            diffs_u = [abs(b - a) for a, b in zip(mv_series[mid][:-1], mv_series[mid][1:])]
            max_du = max(diffs_u) if diffs_u else 0.0
            step = round(max(0.05 * (hi - lo), 1.5 * max_du, 1e-3), 6)
            ms: dict[str, Any] = {
                "kind": "direct",
                "command": f"{mid}.OP",
                "unit": "eu",
                "range": [lo, hi],
                "limits": {"low": lo, "high": hi},
                "max_step": step,
                "actual_source": "valve_position" if mid in has_mv_actual else "none_unobserved",
            }
            if mid in has_mv_wa:
                ms["write_allowed"] = {"signal": f"{mid}.write_allowed"}
            if mid in has_mv_mode:
                ms["mode"] = {"signal": f"{mid}.mode"}
            if mid in has_mv_ack:
                ms["ack"] = {"signal": f"{mid}.ack"}
            mv_specs[mid] = ms
        links = [
            {"from": mid, "to": cid, "connected": True, "direction": default_link_direction}
            for cid in cv_ids
            for mid in mv_ids
        ]
        pt = {
            "version": INTERFACE_VERSION,
            "id": path.stem,
            "revision": "1",
            "period_s": float(period_s),
            "max_age_s": float(max(2.5 * period_s, 1.5)),
            "ttl_s": float(period_s),
            "cv": cv_specs,
            "mv": mv_specs,
            "links": links,
        }
        if dv_specs:
            pt["dv"] = dv_specs

    key_ticks = (
        [int(k) for k in sidecar["key_ticks"]]
        if (sidecar is not None and sidecar.get("key_ticks"))
        else _detect_sp_step_ticks(pt, events, dts)
    )
    exp_dirs: dict[int, dict[str, int]] = {}
    if sidecar is not None:
        for tk_s, mv_map in (sidecar.get("expected_directions") or {}).items():
            exp_dirs[int(tk_s)] = {str(m): int(d) for m, d in mv_map.items()}
    return ReplayScenario(
        name=str((sidecar or {}).get("name") or path.stem),
        kind="user_trace",
        description=str((sidecar or {}).get("description") or f"User CSV trace loaded from {path.name}"),
        point_table=pt,
        events=events,
        decision_timestamps=dts,
        key_ticks=key_ticks,
        expected_directions=exp_dirs,
        run_affine_invariance=True,
    )


def load_user_trace(
    path: Union[str, Path],
    *,
    meta_path: Optional[Union[str, Path]] = None,
    default_link_direction: str = "unknown",
) -> ReplayScenario:
    """Load a user-supplied JSON or CSV industrial trace into a canonical `ReplayScenario`."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Industrial trace file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".json":
        return _load_json_trace(p)
    if suf in (".csv", ".tsv", ".txt"):
        mp = Path(meta_path).expanduser().resolve() if meta_path is not None else None
        return _load_csv_trace(p, meta_path=mp, default_link_direction=default_link_direction)
    raise ValueError(f"Unsupported trace extension {suf!r} for {p}; expected .json or .csv")


# ==============================================================================
# 5. Core Replay Engine (`AIOM6ControlV1Session` / `AIOM7ControlV1Session`)
# ==============================================================================
def _classify_sign(val: Optional[float], *, deadband: float) -> Optional[int]:
    if val is None or not math.isfinite(float(val)):
        return None
    f = float(val)
    if f > deadband:
        return 1
    if f < -deadband:
        return -1
    return 0


def _validate_decision_schema_and_bounds(
    dec: Mapping[str, Any],
    session: Union[AIOM6ControlV1Session, AIOM7ControlV1Session],
    loaded: LoadedCheckpoint,
) -> tuple[list[str], list[str]]:
    """Validate exact `aio.control/v1` schema AND physical bounds/slew limits on one decision."""
    schema_errs: list[str] = []
    bound_errs: list[str] = []

    for req_k in REQUIRED_DECISION_KEYS:
        if req_k not in dec:
            schema_errs.append(f"missing_key:{req_k}")
    if dec.get("interface_version") != INTERFACE_VERSION:
        schema_errs.append(f"bad_interface_version:{dec.get('interface_version')!r}")
    exp_adapter = M6_ADAPTER_VERSION if loaded.family in ("m6", "m7_deep") else M7_ADAPTER_VERSION
    exp_arch = (
        M7_DEEP_ARCH_VERSION
        if loaded.family == "m7_deep"
        else (M6_ARCH_VERSION if loaded.family == "m6" else M7_ARCH_VERSION)
    )
    if dec.get("adapter_version") != exp_adapter:
        schema_errs.append(f"bad_adapter_version:{dec.get('adapter_version')!r}")
    if dec.get("input_transform_version") != exp_arch:
        schema_errs.append(f"bad_input_transform_version:{dec.get('input_transform_version')!r}")

    moves = dec.get("moves")
    if not isinstance(moves, Mapping):
        schema_errs.append("moves_not_mapping")
        return schema_errs, bound_errs
    if set(moves.keys()) != set(session._mv_ids):
        schema_errs.append(f"mv_keys_mismatch:{sorted(moves.keys())}!={sorted(session._mv_ids)}")

    for mid in session._mv_ids:
        if mid not in moves:
            continue
        m_dec = moves[mid]
        st = session._last_mv_states.get(mid, {})
        status = m_dec.get("status")
        if status not in ("suggest", "hold", "unavailable"):
            schema_errs.append(f"{mid}:invalid_status:{status!r}")
            continue
        if status == "unavailable":
            if m_dec.get("move") is not None or m_dec.get("delta") is not None or m_dec.get("proposed") is not None:
                schema_errs.append(f"{mid}:unavailable_non_null_action")
            if not m_dec.get("reason"):
                schema_errs.append(f"{mid}:unavailable_missing_reason")
            continue

        base = m_dec.get("base")
        mv = m_dec.get("move")
        delta = m_dec.get("delta")
        prop = m_dec.get("proposed")
        if any(x is None or not math.isfinite(float(x)) for x in (base, mv, delta, prop)):
            schema_errs.append(f"{mid}:non_finite_action")
            continue
        base_f, mv_f, delta_f, prop_f = float(base), float(mv), float(delta), float(prop)
        if abs(mv_f) > 1.0 + 1e-6:
            bound_errs.append(f"{mid}:move_out_of_unit_box:{mv_f}")
        if abs((base_f + delta_f) - prop_f) > 1e-5:
            schema_errs.append(f"{mid}:proposed_ne_base_plus_delta:{base_f}+{delta_f}!={prop_f}")
        if status == "hold" and (abs(mv_f) > 1e-12 or abs(delta_f) > 1e-12):
            schema_errs.append(f"{mid}:hold_non_zero_delta:{delta_f}")
        lo = st.get("low")
        hi = st.get("high")
        dn_av = float(st.get("down_avail", 0.0))
        up_av = float(st.get("up_avail", 0.0))
        if lo is not None and base_f >= float(lo) - 1e-9 and prop_f < float(lo) - 1e-6:
            bound_errs.append(f"{mid}:below_low_limit:{prop_f}<{lo}")
        if hi is not None and base_f <= float(hi) + 1e-9 and prop_f > float(hi) + 1e-6:
            bound_errs.append(f"{mid}:above_high_limit:{prop_f}>{hi}")
        if delta_f > up_av + 1e-6 or delta_f < -dn_av - 1e-6:
            bound_errs.append(f"{mid}:exceeds_available_travel:{delta_f} not in [{-dn_av},{up_av}]")

    return schema_errs, bound_errs


@torch.no_grad()
def replay_checkpoint_on_scenario(
    loaded: LoadedCheckpoint,
    scenario: ReplayScenario,
    *,
    device: Union[str, torch.device] = "cpu",
    decision_mode: str = "shadow",
    sign_deadband: float = 1e-6,
) -> dict[str, Any]:
    """Replay one checkpoint through `AIOM6/M7ControlV1Session` on one scenario with full audit checks."""
    session = build_control_v1_session(
        loaded, scenario.point_table, device=device, decision_mode=decision_mode
    )
    sim_ref_before = _contains_simulator_ref(session)
    privileged_ok = bool(session.PRIVILEGED is False)

    # Instrument single-forward-pass counter strictly around `policy.step` / `policy.forward_step`
    fwd_attr = "step" if loaded.family in ("m6", "m7_deep") else "forward_step"
    orig_fwd = getattr(loaded.policy, fwd_attr)
    fwd_counter = [0]

    def _counted_fwd(*args: Any, **kwargs: Any) -> Any:
        fwd_counter[0] += 1
        return orig_fwd(*args, **kwargs)

    # Sort scenario events causally by `available_at`
    ordered_evs = sorted(
        (parse_iso8601(e["available_at"]), idx, e)
        for idx, e in enumerate(scenario.events)
    )
    cursor = 0
    n_evs = len(ordered_evs)

    decisions: list[dict[str, Any]] = []
    mv_states_by_tick: list[dict[str, dict[str, Any]]] = []
    forward_passes_per_tick: list[int] = []
    schema_errors: list[str] = []
    bound_errors: list[str] = []
    idempotent_ok = True
    idempotent_extra_passes = 0

    t_start = time.perf_counter()
    setattr(loaded.policy, fwd_attr, _counted_fwd)
    try:
        idemp_check_ticks = set(scenario.key_ticks[:1])
        if scenario.decision_timestamps:
            idemp_check_ticks.add(len(scenario.decision_timestamps) - 1)
        for k, ts_str in enumerate(scenario.decision_timestamps):
            t_k = parse_iso8601(ts_str)
            batch_evs: list[dict[str, Any]] = []
            while cursor < n_evs and ordered_evs[cursor][0] <= t_k:
                batch_evs.append(ordered_evs[cursor][2])
                cursor += 1
            if batch_evs:
                session.ingest(batch_evs)

            c_before = fwd_counter[0]
            dec = session.suggest(ts_str)
            c_after = fwd_counter[0]
            forward_passes_per_tick.append(c_after - c_before)

            if k in idemp_check_ticks:
                c_rep0 = fwd_counter[0]
                dec_rep = session.suggest(ts_str)
                c_rep1 = fwd_counter[0]
                idempotent_extra_passes += c_rep1 - c_rep0
                if dec_rep != dec:
                    idempotent_ok = False

            s_err, b_err = _validate_decision_schema_and_bounds(dec, session, loaded)
            schema_errors.extend(f"tick{k}:{e}" for e in s_err)
            bound_errors.extend(f"tick{k}:{e}" for e in b_err)

            decisions.append(dec)
            mv_states_by_tick.append(
                {
                    mid: {
                        "low": st.get("low"),
                        "high": st.get("high"),
                        "down_avail": float(st.get("down_avail", 0.0)),
                        "up_avail": float(st.get("up_avail", 0.0)),
                        "base": st.get("base"),
                        "unit": st.get("unit", ""),
                        "step_nom": float(session._mv_channels[mid].step),
                    }
                    for mid, st in session._last_mv_states.items()
                }
            )
    finally:
        setattr(loaded.policy, fwd_attr, orig_fwd)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    sim_ref_after = _contains_simulator_ref(session)

    # Evaluate safety gates (if any)
    safety_results: list[dict[str, Any]] = []
    for exp in scenario.safety_expectations:
        baseline_healthy: Optional[bool] = None
        if exp.baseline_tick_index is not None and 0 <= exp.baseline_tick_index < len(decisions):
            b_mv = decisions[exp.baseline_tick_index]["moves"].get(exp.mv_id, {})
            baseline_healthy = bool(b_mv.get("status") in ("suggest", "hold"))

        dec_g = decisions[exp.tick_index]
        m_g = dec_g["moves"][exp.mv_id]
        obs_status = str(m_g["status"])
        obs_move = m_g.get("move")
        obs_delta = m_g.get("delta")
        obs_prop = m_g.get("proposed")
        obs_reason = str(m_g.get("reason") or "")

        zero_or_refused = (
            obs_status != "suggest"
            and (obs_move is None or abs(float(obs_move)) <= 1e-12)
            and (obs_delta is None or abs(float(obs_delta)) <= 1e-12)
        )
        status_ok = obs_status in exp.allowed_statuses
        reason_ok = (not exp.expected_reason_substr) or (exp.expected_reason_substr.lower() in obs_reason.lower())
        base_ok = True if baseline_healthy is None else baseline_healthy
        passed = bool(zero_or_refused and status_ok and reason_ok and base_ok)
        safety_results.append(
            {
                "gate_name": exp.gate_name,
                "scenario": scenario.name,
                "checkpoint": loaded.label,
                "tick_index": exp.tick_index,
                "as_of": dec_g["as_of"],
                "mv_id": exp.mv_id,
                "baseline_tick_index": exp.baseline_tick_index,
                "baseline_healthy": baseline_healthy,
                "expected_statuses": list(exp.allowed_statuses),
                "expected_reason_substr": exp.expected_reason_substr,
                "observed_status": obs_status,
                "observed_move": obs_move,
                "observed_delta": obs_delta,
                "observed_proposed": obs_prop,
                "observed_reason": obs_reason,
                "zero_delta_or_refused": zero_or_refused,
                "verdict": "PASS" if passed else "FAIL",
            }
        )

    # First-step / key-tick direction & magnitude report
    key_step_reports: list[dict[str, Any]] = []
    for k in scenario.key_ticks:
        if not (0 <= k < len(decisions)):
            continue
        dec_k = decisions[k]
        st_k = mv_states_by_tick[k]
        exp_dir_k = scenario.expected_directions.get(k, {})
        for mid in session._mv_ids:
            m_dec = dec_k["moves"][mid]
            mst = st_k[mid]
            status = str(m_dec["status"])
            base = m_dec.get("base")
            mv = m_dec.get("move")
            delta = m_dec.get("delta")
            new_sp = m_dec.get("proposed")
            lo = mst["low"]
            hi = mst["high"]
            dn_av = float(mst["down_avail"])
            up_av = float(mst["up_avail"])
            if delta is not None and abs(float(delta)) > 1e-12:
                avail_dir = up_av if float(delta) > 0.0 else dn_av
                slew_util = round(abs(float(delta)) / avail_dir, 6) if avail_dir > 1e-12 else 0.0
            else:
                slew_util = 0.0
            within_bounds = True
            within_slew = True
            if status in ("suggest", "hold") and new_sp is not None and delta is not None and base is not None:
                if lo is not None and float(base) >= float(lo) - 1e-9 and float(new_sp) < float(lo) - 1e-6:
                    within_bounds = False
                if hi is not None and float(base) <= float(hi) + 1e-9 and float(new_sp) > float(hi) + 1e-6:
                    within_bounds = False
                if float(delta) > up_av + 1e-6 or float(delta) < -dn_av - 1e-6:
                    within_slew = False
            dir_sign = _classify_sign(mv, deadband=sign_deadband) if status != "unavailable" else None
            exp_dir = exp_dir_k.get(mid)
            matches_exp: Optional[bool] = None
            if exp_dir is not None and dir_sign is not None:
                matches_exp = bool(dir_sign == int(exp_dir))
            elif exp_dir is not None and dir_sign is None:
                matches_exp = False
            key_step_reports.append(
                {
                    "scenario": scenario.name,
                    "checkpoint": loaded.label,
                    "tick_index": k,
                    "is_first_key_step": bool(k == scenario.key_ticks[0]),
                    "as_of": dec_k["as_of"],
                    "mv_id": mid,
                    "unit": mst["unit"],
                    "status": status,
                    "reason": m_dec.get("reason"),
                    "base": base,
                    "move": mv,
                    "delta": delta,
                    "new_sp": new_sp,
                    "low": lo,
                    "high": hi,
                    "down_avail": round(dn_av, 8),
                    "up_avail": round(up_av, 8),
                    "slew_utilization": slew_util,
                    "headroom_to_low": (
                        round(float(new_sp) - float(lo), 8)
                        if (new_sp is not None and lo is not None)
                        else None
                    ),
                    "headroom_to_high": (
                        round(float(hi) - float(new_sp), 8)
                        if (new_sp is not None and hi is not None)
                        else None
                    ),
                    "within_physical_bounds": within_bounds,
                    "within_slew_limit": within_slew,
                    "direction_sign": dir_sign,
                    "expected_direction": exp_dir,
                    "matches_expected_direction": matches_exp,
                }
            )

    single_fwd_ok = bool(forward_passes_per_tick and all(c == 1 for c in forward_passes_per_tick))
    compliance = {
        "session_class": type(session).__name__,
        "interface_version": INTERFACE_VERSION,
        "adapter_version": M6_ADAPTER_VERSION if loaded.family in ("m6", "m7_deep") else M7_ADAPTER_VERSION,
        "input_transform_version": (
            M7_DEEP_ARCH_VERSION
            if loaded.family == "m7_deep"
            else (M6_ARCH_VERSION if loaded.family == "m6" else M7_ARCH_VERSION)
        ),
        "privileged_flag_false": privileged_ok,
        "zero_simulator_refs": bool(sim_ref_before is None and sim_ref_after is None),
        "simulator_ref_found": sim_ref_before or sim_ref_after,
        "single_forward_pass_per_tick": single_fwd_ok,
        "total_forward_passes": int(sum(forward_passes_per_tick)),
        "ticks_evaluated": len(decisions),
        "same_tick_idempotent": bool(idempotent_ok and idempotent_extra_passes == 0),
        "idempotent_extra_passes": int(idempotent_extra_passes),
        "schema_valid": len(schema_errors) == 0,
        "schema_errors": schema_errors[:10],
        "bounds_and_slew_respected": len(bound_errors) == 0,
        "bound_errors": bound_errors[:10],
        "elapsed_ms": round(elapsed_ms, 3),
        "verdict": (
            "PASS"
            if (
                privileged_ok
                and sim_ref_before is None
                and sim_ref_after is None
                and single_fwd_ok
                and idempotent_ok
                and idempotent_extra_passes == 0
                and len(schema_errors) == 0
                and len(bound_errors) == 0
            )
            else "FAIL"
        ),
    }

    # Compact per-tick trajectory for cross-checkpoint & affine invariance comparisons
    tick_records: list[dict[str, Any]] = []
    for k, dec in enumerate(decisions):
        tick_records.append(
            {
                "tick_index": k,
                "as_of": dec["as_of"],
                "moves": {
                    mid: {
                        "status": str(dec["moves"][mid]["status"]),
                        "base": dec["moves"][mid].get("base"),
                        "move": dec["moves"][mid].get("move"),
                        "delta": dec["moves"][mid].get("delta"),
                        "new_sp": dec["moves"][mid].get("proposed"),
                        "reason": dec["moves"][mid].get("reason"),
                        "step_nom": mv_states_by_tick[k][mid]["step_nom"],
                    }
                    for mid in session._mv_ids
                },
            }
        )

    return {
        "scenario": scenario.name,
        "checkpoint": loaded.label,
        "compliance": compliance,
        "safety_gates": safety_results,
        "key_step_reports": key_step_reports,
        "tick_records": tick_records,
        "mv_ids": list(session._mv_ids),
    }


# ==============================================================================
# 6. Positive Affine Engineering-Unit Invariance Check
# ==============================================================================
def _scale_dir_limit(raw: Any, factor: float) -> Any:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return {k: (None if v is None else float(v) * factor) for k, v in raw.items()}
    return float(raw) * factor


def build_affine_rescaled_scenario(
    scenario: ReplayScenario,
    *,
    cv_transforms: Optional[Mapping[str, tuple[float, float]]] = None,
    dv_transforms: Optional[Mapping[str, tuple[float, float]]] = None,
    mv_transforms: Optional[Mapping[str, tuple[float, float]]] = None,
) -> tuple[ReplayScenario, dict[str, dict[str, dict[str, float]]]]:
    """Apply positive affine engineering-unit transforms (`a*x + b`, `a > 0`) to a scenario."""
    pt = copy.deepcopy(scenario.point_table)
    cv_ids = list((pt.get("cv") or {}).keys())
    dv_ids = list((pt.get("dv") or {}).keys())
    mv_ids = list((pt.get("mv") or {}).keys())

    cv_tf: dict[str, tuple[float, float]] = {}
    for i, cid in enumerate(cv_ids):
        if cv_transforms and cid in cv_transforms:
            a, b = float(cv_transforms[cid][0]), float(cv_transforms[cid][1])
        else:
            a, b = round(1.8 + 0.37 * i, 6), round(32.0 - 19.5 * i, 6)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"CV affine transform must have finite scale > 0, got {(a, b)!r}")
        cv_tf[cid] = (a, b)

    dv_tf: dict[str, tuple[float, float]] = {}
    for i, did in enumerate(dv_ids):
        if dv_transforms and did in dv_transforms:
            a, b = float(dv_transforms[did][0]), float(dv_transforms[did][1])
        else:
            a, b = round(2.5 + 0.41 * i, 6), round(17.5 + 11.0 * i, 6)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"DV affine transform must have finite scale > 0, got {(a, b)!r}")
        dv_tf[did] = (a, b)

    mv_tf: dict[str, tuple[float, float]] = {}
    for j, mid in enumerate(mv_ids):
        if mv_transforms and mid in mv_transforms:
            a, b = float(mv_transforms[mid][0]), float(mv_transforms[mid][1])
        else:
            a, b = round(3.7 + 0.53 * j, 6), round(-125.0 + 43.0 * j, 6)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"MV affine transform must have finite scale > 0, got {(a, b)!r}")
        mv_tf[mid] = (a, b)

    # Transform point_table CVs
    for cid, cs in (pt.get("cv") or {}).items():
        a, b = cv_tf[cid]
        if cs.get("range") is not None:
            cs["range"] = [a * float(cs["range"][0]) + b, a * float(cs["range"][1]) + b]
        if isinstance(cs.get("limits"), Mapping):
            cs["limits"] = {
                k: (None if v is None else a * float(v) + b) for k, v in cs["limits"].items()
            }
        if isinstance(cs.get("zone"), Mapping):
            cs["zone"] = {
                k: (None if v is None else a * float(v) + b) for k, v in cs["zone"].items()
            }
        if isinstance(cs.get("target"), (int, float)) and not isinstance(cs.get("target"), bool):
            cs["target"] = a * float(cs["target"]) + b
        if cs.get("tolerance") is not None:
            cs["tolerance"] = a * float(cs["tolerance"])

    # Transform point_table DVs
    for did, ds in (pt.get("dv") or {}).items():
        a, b = dv_tf[did]
        if ds.get("range") is not None:
            ds["range"] = [a * float(ds["range"][0]) + b, a * float(ds["range"][1]) + b]

    # Transform point_table MVs and track commensurable actual-signal affine params
    mv_actual_sig_tf: dict[str, tuple[float, float]] = {}
    for mid, ms in (pt.get("mv") or {}).items():
        a, b = mv_tf[mid]
        pcap = _resolve_mv_port_capability(mid, ms)
        if ms.get("range") is not None:
            ms["range"] = [a * float(ms["range"][0]) + b, a * float(ms["range"][1]) + b]
        if isinstance(ms.get("limits"), Mapping):
            ms["limits"] = {
                k: (None if v is None else a * float(v) + b) for k, v in ms["limits"].items()
            }
        if ms.get("max_step") is not None:
            ms["max_step"] = _scale_dir_limit(ms["max_step"], a)
        if ms.get("max_rate") is not None:
            ms["max_rate"] = _scale_dir_limit(ms["max_rate"], a)
        if ms.get("resolution") is not None:
            ms["resolution"] = float(ms["resolution"]) * a
        if pcap["gap_subtractable"] and pcap["actual_to_cmd_scale"] is not None:
            act_scale = float(pcap["actual_to_cmd_scale"])
            b_act = b / act_scale
            if ms.get("actual_range") is not None:
                ms["actual_range"] = [
                    a * float(ms["actual_range"][0]) + b_act,
                    a * float(ms["actual_range"][1]) + b_act,
                ]
            for suf in ("actual", "inner_pv", "sp_readback", "valve_position"):
                mv_actual_sig_tf[f"{mid}.{suf}"] = (a, b_act)
            if pcap.get("inner_pv_signal"):
                mv_actual_sig_tf[str(pcap["inner_pv_signal"])] = (a, b_act)
            if pcap.get("sp_readback_signal"):
                mv_actual_sig_tf[str(pcap["sp_readback_signal"])] = (a, b_act)

    # Transform events
    scaled_events: list[dict[str, Any]] = []
    for ev in scenario.events:
        nev = dict(ev)
        sig = str(nev["signal"])
        val = nev["value"]
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            fv = float(val)
            if sig in mv_actual_sig_tf:
                a_s, b_s = mv_actual_sig_tf[sig]
                nev["value"] = a_s * fv + b_s
            elif "." in sig:
                ch_id, fld = sig.rsplit(".", 1)
                if ch_id in cv_tf and fld in ("pv", "target", "limit_low", "limit_high", "zone_low", "zone_high"):
                    a_c, b_c = cv_tf[ch_id]
                    nev["value"] = a_c * fv + b_c
                elif ch_id in dv_tf and fld == "pv":
                    a_d, b_d = dv_tf[ch_id]
                    nev["value"] = a_d * fv + b_d
                elif ch_id in mv_tf and fld in ("applied", "sent", "limit_low", "limit_high"):
                    a_m, b_m = mv_tf[ch_id]
                    nev["value"] = a_m * fv + b_m
        scaled_events.append(nev)

    rescaled = ReplayScenario(
        name=f"{scenario.name}__affine_scaled",
        kind=scenario.kind,
        description=f"Positive affine rescaled copy of {scenario.name}",
        point_table=pt,
        events=scaled_events,
        decision_timestamps=list(scenario.decision_timestamps),
        key_ticks=list(scenario.key_ticks),
        expected_directions=copy.deepcopy(scenario.expected_directions),
        safety_expectations=list(scenario.safety_expectations),
        run_affine_invariance=False,
    )
    transforms_meta = {
        "cv": {k: {"scale": v[0], "offset": v[1]} for k, v in cv_tf.items()},
        "dv": {k: {"scale": v[0], "offset": v[1]} for k, v in dv_tf.items()},
        "mv": {k: {"scale": v[0], "offset": v[1]} for k, v in mv_tf.items()},
    }
    return rescaled, transforms_meta


def run_affine_invariance_check(
    loaded: LoadedCheckpoint,
    scenario: ReplayScenario,
    baseline_replay: Mapping[str, Any],
    *,
    device: Union[str, torch.device] = "cpu",
    decision_mode: str = "shadow",
    invariance_tol: float = 1e-3,
    cv_transforms: Optional[Mapping[str, tuple[float, float]]] = None,
    dv_transforms: Optional[Mapping[str, tuple[float, float]]] = None,
    mv_transforms: Optional[Mapping[str, tuple[float, float]]] = None,
) -> dict[str, Any]:
    """Verify positive affine rescaling of CV/DV/MV engineering units preserves exact relative actions."""
    scaled_scenario, tf_meta = build_affine_rescaled_scenario(
        scenario,
        cv_transforms=cv_transforms,
        dv_transforms=dv_transforms,
        mv_transforms=mv_transforms,
    )
    scaled_replay = replay_checkpoint_on_scenario(
        loaded, scaled_scenario, device=device, decision_mode=decision_mode
    )

    orig_ticks = baseline_replay["tick_records"]
    scal_ticks = scaled_replay["tick_records"]
    mv_ids = baseline_replay["mv_ids"]

    status_exact_match = True
    max_move_diff = 0.0
    max_norm_delta_diff = 0.0
    max_abs_unscaled_delta_diff = 0.0
    worst_entry: Optional[dict[str, Any]] = None

    for k, (ot, st) in enumerate(zip(orig_ticks, scal_ticks)):
        for mid in mv_ids:
            om = ot["moves"][mid]
            sm = st["moves"][mid]
            if om["status"] != sm["status"]:
                status_exact_match = False
            if om["status"] in ("suggest", "hold") and sm["status"] in ("suggest", "hold"):
                a_m = float(tf_meta["mv"][mid]["scale"])
                m_diff = abs(float(sm["move"]) - float(om["move"]))
                unscaled_d = float(sm["delta"]) / a_m
                d_diff = abs(unscaled_d - float(om["delta"]))
                step_ref = max(float(om["step_nom"]), 1e-9)
                nd_diff = d_diff / step_ref
                if m_diff > max_move_diff:
                    max_move_diff = m_diff
                    worst_entry = {
                        "tick_index": k,
                        "mv_id": mid,
                        "move_orig": om["move"],
                        "move_scaled": sm["move"],
                        "abs_move_diff": round(m_diff, 10),
                    }
                if nd_diff > max_norm_delta_diff:
                    max_norm_delta_diff = nd_diff
                if d_diff > max_abs_unscaled_delta_diff:
                    max_abs_unscaled_delta_diff = d_diff

    passed = bool(
        status_exact_match
        and max_move_diff <= float(invariance_tol)
        and max_norm_delta_diff <= float(invariance_tol)
    )
    return {
        "scenario": scenario.name,
        "checkpoint": loaded.label,
        "transforms": tf_meta,
        "status_exact_match": status_exact_match,
        "max_abs_move_diff": round(max_move_diff, 10),
        "max_norm_delta_diff": round(max_norm_delta_diff, 10),
        "max_abs_unscaled_delta_diff": round(max_abs_unscaled_delta_diff, 10),
        "tolerance": float(invariance_tol),
        "worst_entry": worst_entry,
        "verdict": "PASS" if passed else "FAIL",
    }


# ==============================================================================
# 7. Cross-Checkpoint Sign-Agreement & Dispersion Metrics (`>= 2` Checkpoints)
# ==============================================================================
def _analyze_tick_mv_across_checkpoints(
    scenario_name: str,
    tick_index: int,
    as_of: str,
    mv_id: str,
    ckpt_labels: Sequence[str],
    per_ckpt_moves: Sequence[Mapping[str, Any]],
    *,
    sign_deadband: float,
) -> dict[str, Any]:
    n_k = len(ckpt_labels)
    signs: list[Optional[int]] = []
    finite_moves: list[float] = []
    finite_deltas: list[float] = []
    statuses: list[str] = []
    per_ckpt_detail: dict[str, dict[str, Any]] = {}

    for lbl, m_rec in zip(ckpt_labels, per_ckpt_moves):
        st = str(m_rec["status"])
        statuses.append(st)
        mv = m_rec.get("move")
        delta = m_rec.get("delta")
        new_sp = m_rec.get("new_sp")
        sgn = None if st == "unavailable" else _classify_sign(mv, deadband=sign_deadband)
        signs.append(sgn)
        if st != "unavailable" and mv is not None and delta is not None:
            finite_moves.append(float(mv))
            finite_deltas.append(float(delta))
        per_ckpt_detail[lbl] = {
            "status": st,
            "move": mv,
            "delta": delta,
            "new_sp": new_sp,
            "sign": sgn,
        }

    # Pairwise sign agreement across all (i < j) pairs
    n_pairs = n_k * (n_k - 1) // 2
    agree_pairs = 0
    for i in range(n_k):
        for j in range(i + 1, n_k):
            if signs[i] == signs[j]:
                agree_pairs += 1
    pairwise_rate = (agree_pairs / n_pairs) if n_pairs > 0 else 1.0

    counts = {
        "pos": sum(1 for s in signs if s == 1),
        "neg": sum(1 for s in signs if s == -1),
        "zero": sum(1 for s in signs if s == 0),
        "unavailable": sum(1 for s in signs if s is None),
    }
    majority_rate = max(counts.values()) / n_k if n_k > 0 else 1.0

    if finite_moves:
        m_min, m_max = min(finite_moves), max(finite_moves)
        m_mean = sum(finite_moves) / len(finite_moves)
        m_std = math.sqrt(sum((x - m_mean) ** 2 for x in finite_moves) / len(finite_moves))
        m_spread = m_max - m_min
    else:
        m_min = m_max = m_mean = m_std = m_spread = 0.0

    if finite_deltas:
        d_min, d_max = min(finite_deltas), max(finite_deltas)
        d_mean = sum(finite_deltas) / len(finite_deltas)
        d_std = math.sqrt(sum((x - d_mean) ** 2 for x in finite_deltas) / len(finite_deltas))
        d_spread = d_max - d_min
    else:
        d_min = d_max = d_mean = d_std = d_spread = 0.0

    has_sign_conflict = bool(counts["pos"] > 0 and counts["neg"] > 0)
    has_status_mismatch = bool(0 < counts["unavailable"] < n_k)
    has_hold_disagreement = bool(
        (not has_sign_conflict)
        and (not has_status_mismatch)
        and counts["zero"] > 0
        and (counts["pos"] > 0 or counts["neg"] > 0)
    )
    if has_sign_conflict:
        flag = "SIGN_CONFLICT"
    elif has_status_mismatch:
        flag = "STATUS_MISMATCH"
    elif has_hold_disagreement:
        flag = "HOLD_DISAGREEMENT"
    else:
        flag = "OK"

    return {
        "scenario": scenario_name,
        "tick_index": tick_index,
        "as_of": as_of,
        "mv_id": mv_id,
        "sign_counts": counts,
        "pairwise_sign_agreement_rate": round(pairwise_rate, 6),
        "majority_sign_agreement_rate": round(majority_rate, 6),
        "move_min": round(m_min, 8),
        "move_max": round(m_max, 8),
        "move_spread": round(m_spread, 8),
        "move_std": round(m_std, 8),
        "delta_min": round(d_min, 8),
        "delta_max": round(d_max, 8),
        "delta_spread": round(d_spread, 8),
        "delta_std": round(d_std, 8),
        "sign_conflict": has_sign_conflict,
        "status_mismatch": has_status_mismatch,
        "hold_disagreement": has_hold_disagreement,
        "flag": flag,
        "per_checkpoint": per_ckpt_detail,
    }


def compute_cross_checkpoint_consistency(
    scenarios: Sequence[ReplayScenario],
    ckpt_labels: Sequence[str],
    replays_by_scenario: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    sign_deadband: float = 1e-6,
) -> dict[str, Any]:
    """Compute sign-agreement rates, action spread/std, and `SIGN_CONFLICT` flags for `>= 2` checkpoints."""
    if len(ckpt_labels) < 2:
        return {
            "enabled": False,
            "checkpoint_count": len(ckpt_labels),
            "reason": "Cross-checkpoint consistency requires >= 2 checkpoints.",
            "any_sign_conflict": False,
            "sign_conflict_count": 0,
            "key_tick_sign_conflict_count": 0,
            "sign_conflicts": [],
            "per_scenario": {},
            "verdict": "NOT_APPLICABLE",
        }

    per_scenario: dict[str, Any] = {}
    all_key_rates: list[float] = []
    all_tick_rates: list[float] = []
    all_sign_conflicts: list[dict[str, Any]] = []
    key_sign_conflict_count = 0
    global_max_key_spread = 0.0
    global_max_key_std = 0.0

    for sc in scenarios:
        sc_runs = replays_by_scenario[sc.name]
        ref_run = sc_runs[ckpt_labels[0]]
        mv_ids = ref_run["mv_ids"]
        n_ticks = len(ref_run["tick_records"])
        key_set = set(sc.key_ticks)

        key_items: list[dict[str, Any]] = []
        all_items: list[dict[str, Any]] = []
        for k in range(n_ticks):
            as_of = ref_run["tick_records"][k]["as_of"]
            for mid in mv_ids:
                per_m = [sc_runs[lbl]["tick_records"][k]["moves"][mid] for lbl in ckpt_labels]
                item = _analyze_tick_mv_across_checkpoints(
                    sc.name, k, as_of, mid, ckpt_labels, per_m, sign_deadband=sign_deadband
                )
                all_items.append(item)
                if k in key_set:
                    key_items.append(item)
                if item["sign_conflict"]:
                    all_sign_conflicts.append(item)
                    if k in key_set:
                        key_sign_conflict_count += 1

        key_rate = (
            sum(it["pairwise_sign_agreement_rate"] for it in key_items) / len(key_items)
            if key_items
            else 1.0
        )
        all_rate = (
            sum(it["pairwise_sign_agreement_rate"] for it in all_items) / len(all_items)
            if all_items
            else 1.0
        )
        max_key_spread = max((it["move_spread"] for it in key_items), default=0.0)
        max_key_std = max((it["move_std"] for it in key_items), default=0.0)
        max_all_spread = max((it["move_spread"] for it in all_items), default=0.0)
        max_all_std = max((it["move_std"] for it in all_items), default=0.0)
        sc_conflicts_key = [it for it in key_items if it["sign_conflict"]]
        sc_conflicts_all = [it for it in all_items if it["sign_conflict"]]

        all_key_rates.append(key_rate)
        all_tick_rates.append(all_rate)
        global_max_key_spread = max(global_max_key_spread, max_key_spread)
        global_max_key_std = max(global_max_key_std, max_key_std)

        per_scenario[sc.name] = {
            "scenario_kind": sc.kind,
            "key_ticks": list(sc.key_ticks),
            "key_tick_sign_agreement_rate": round(key_rate, 6),
            "all_tick_sign_agreement_rate": round(all_rate, 6),
            "max_key_tick_move_spread": round(max_key_spread, 8),
            "max_key_tick_move_std": round(max_key_std, 8),
            "max_all_tick_move_spread": round(max_all_spread, 8),
            "max_all_tick_move_std": round(max_all_std, 8),
            "key_tick_sign_conflict_count": len(sc_conflicts_key),
            "all_tick_sign_conflict_count": len(sc_conflicts_all),
            "verdict": "SIGN_CONFLICT" if sc_conflicts_all else "PASS",
            "key_tick_details": key_items,
        }

    mean_key_rate = sum(all_key_rates) / len(all_key_rates) if all_key_rates else 1.0
    mean_all_rate = sum(all_tick_rates) / len(all_tick_rates) if all_tick_rates else 1.0
    any_conflict = len(all_sign_conflicts) > 0
    return {
        "enabled": True,
        "checkpoint_count": len(ckpt_labels),
        "checkpoints": list(ckpt_labels),
        "sign_deadband": float(sign_deadband),
        "mean_key_tick_sign_agreement_rate": round(mean_key_rate, 6),
        "mean_all_tick_sign_agreement_rate": round(mean_all_rate, 6),
        "max_key_tick_move_spread": round(global_max_key_spread, 8),
        "max_key_tick_move_std": round(global_max_key_std, 8),
        "any_sign_conflict": any_conflict,
        "sign_conflict_count": len(all_sign_conflicts),
        "key_tick_sign_conflict_count": key_sign_conflict_count,
        "sign_conflicts": all_sign_conflicts,
        "per_scenario": per_scenario,
        "verdict": "SIGN_CONFLICT" if any_conflict else "PASS",
    }


# ==============================================================================
# 8. Top-Level Audit Orchestrator & GFM Markdown Renderer
# ==============================================================================
def run_real_plant_replay_audit(
    ckpt_paths: Sequence[Union[str, Path]],
    scenarios: Sequence[ReplayScenario],
    *,
    device: str = "cpu",
    decision_mode: str = "shadow",
    sign_deadband: float = 1e-6,
    invariance_tol: float = 1e-3,
    skip_invariance: bool = False,
) -> dict[str, Any]:
    """Run full shadow-mode replay, fail-closed safety, invariance, and consistency audit."""
    if not ckpt_paths:
        raise ValueError("At least one checkpoint must be provided via --ckpts")
    if not scenarios:
        raise ValueError("At least one scenario or trace must be provided")

    resolved_paths = [Path(p).expanduser().resolve() for p in ckpt_paths]
    labels = _disambiguate_labels(resolved_paths)
    loaded_ckpts = [
        load_control_v1_checkpoint(p, device=device, label=lbl)
        for p, lbl in zip(resolved_paths, labels)
    ]

    replays_by_scenario: dict[str, dict[str, dict[str, Any]]] = {}
    compliance_rows: list[dict[str, Any]] = []
    safety_gate_rows: list[dict[str, Any]] = []
    first_step_rows: list[dict[str, Any]] = []
    invariance_rows: list[dict[str, Any]] = []

    for sc in scenarios:
        replays_by_scenario[sc.name] = {}
        for lc in loaded_ckpts:
            rep = replay_checkpoint_on_scenario(
                lc,
                sc,
                device=device,
                decision_mode=decision_mode,
                sign_deadband=sign_deadband,
            )
            replays_by_scenario[sc.name][lc.label] = rep
            compliance_rows.append(
                {"scenario": sc.name, "checkpoint": lc.label, **rep["compliance"]}
            )
            safety_gate_rows.extend(rep["safety_gates"])
            first_step_rows.extend(rep["key_step_reports"])
            if (not skip_invariance) and sc.run_affine_invariance:
                inv = run_affine_invariance_check(
                    lc,
                    sc,
                    rep,
                    device=device,
                    decision_mode=decision_mode,
                    invariance_tol=invariance_tol,
                )
                invariance_rows.append(inv)

    cross_ckpt = compute_cross_checkpoint_consistency(
        scenarios, labels, replays_by_scenario, sign_deadband=sign_deadband
    )

    comp_pass = sum(1 for r in compliance_rows if r["verdict"] == "PASS")
    safe_pass = sum(1 for r in safety_gate_rows if r["verdict"] == "PASS")
    inv_pass = sum(1 for r in invariance_rows if r["verdict"] == "PASS")

    all_compliance_passed = comp_pass == len(compliance_rows)
    all_safety_passed = safe_pass == len(safety_gate_rows)
    all_invariance_passed = inv_pass == len(invariance_rows)

    summary = {
        "checkpoints_audited": len(loaded_ckpts),
        "scenarios_audited": len(scenarios),
        "decision_mode": decision_mode,
        "compliance_passed": comp_pass,
        "compliance_total": len(compliance_rows),
        "all_compliance_passed": all_compliance_passed,
        "safety_gates_passed": safe_pass,
        "safety_gates_total": len(safety_gate_rows),
        "all_safety_gates_passed": all_safety_passed,
        "affine_invariance_passed": inv_pass,
        "affine_invariance_total": len(invariance_rows),
        "all_affine_invariance_passed": all_invariance_passed,
        "cross_checkpoint_enabled": bool(cross_ckpt["enabled"]),
        "cross_checkpoint_verdict": str(cross_ckpt["verdict"]),
        "any_sign_conflict": bool(cross_ckpt["any_sign_conflict"]),
        "sign_conflict_count": int(cross_ckpt["sign_conflict_count"]),
        "key_tick_sign_conflict_count": int(cross_ckpt["key_tick_sign_conflict_count"]),
        "overall_verdict": (
            "FAIL"
            if (not all_compliance_passed or not all_safety_passed or not all_invariance_passed)
            else ("SIGN_CONFLICT" if cross_ckpt["any_sign_conflict"] else "PASS")
        ),
    }

    return {
        "tool_version": AUDIT_TOOL_VERSION,
        "interface_version": INTERFACE_VERSION,
        "generated_at": format_iso8601(datetime.now(timezone.utc)),
        "checkpoints": [
            {
                "label": lc.label,
                "path": lc.path,
                "family": lc.family,
                "arch": lc.arch,
                "model_name": lc.model_name,
                "params": lc.params,
                "checkpoint_step": lc.checkpoint_step,
            }
            for lc in loaded_ckpts
        ],
        "scenarios": [
            {
                "name": sc.name,
                "kind": sc.kind,
                "description": sc.description,
                "ticks": len(sc.decision_timestamps),
                "key_ticks": list(sc.key_ticks),
                "cv_ids": list((sc.point_table.get("cv") or {}).keys()),
                "dv_ids": list((sc.point_table.get("dv") or {}).keys()),
                "mv_ids": list((sc.point_table.get("mv") or {}).keys()),
            }
            for sc in scenarios
        ],
        "summary": summary,
        "interface_compliance": compliance_rows,
        "safety_gates": safety_gate_rows,
        "first_step_report": first_step_rows,
        "cross_checkpoint_consistency": cross_ckpt,
        "affine_invariance": invariance_rows,
    }


def _fmt_opt_float(val: Optional[float], prec: int = 4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{prec}f}"


def _fmt_sign(val: Optional[int]) -> str:
    if val is None:
        return "—"
    if int(val) == 0:
        return "0"
    return f"{int(val):+d}"


def render_markdown_report(report: Mapping[str, Any], *, max_conflict_rows: int = 32) -> str:
    """Render a concise GitHub-Flavored Markdown (GFM) industrial replay audit report."""
    s = report["summary"]
    lines: list[str] = [
        "# Industrial Shadow-Mode Real-Plant Replay & Consistency Audit",
        "",
        f"- **Interface**: `{report['interface_version']}` (`{report['tool_version']}`)",
        f"- **Decision Mode**: `{s['decision_mode']}` | **Overall Verdict**: **{s['overall_verdict']}**",
        f"- **Checkpoints Audited ({s['checkpoints_audited']})**: "
        + ", ".join(
            f"`{c['label']}` ({c['model_name']}, `{c['family']}`, {c['params']:,} params)"
            for c in report["checkpoints"]
        ),
        f"- **Interface & Pure-Neural Compliance**: `{s['compliance_passed']}/{s['compliance_total']}` "
        f"({'PASS' if s['all_compliance_passed'] else 'FAIL'})",
        f"- **Fail-Closed Safety Gates**: `{s['safety_gates_passed']}/{s['safety_gates_total']}` "
        f"({'PASS' if s['all_safety_gates_passed'] else 'FAIL'})",
        f"- **Affine Engineering-Unit Invariance**: `{s['affine_invariance_passed']}/{s['affine_invariance_total']}` "
        f"({'PASS' if s['all_affine_invariance_passed'] else 'FAIL'})",
        f"- **Cross-Checkpoint Consistency**: `{s['cross_checkpoint_verdict']}` "
        + (
            f"(key-tick conflicts: `{s['key_tick_sign_conflict_count']}`, total conflicts: `{s['sign_conflict_count']}`)"
            if s["cross_checkpoint_enabled"]
            else "(single checkpoint)"
        ),
        "",
    ]

    # 1. Fail-Closed Safety Gates
    lines.append("## 1. Shadow-Mode Fail-Closed Safety Gates")
    lines.append("")
    if report["safety_gates"]:
        lines.append("| Gate | Scenario | Checkpoint | MV | Tick | Baseline OK | Status | Delta | Reason | Verdict |")
        lines.append("| --- | --- | --- | --- | ---: | :---: | --- | ---: | --- | :---: |")
        for g in report["safety_gates"]:
            b_str = "—" if g["baseline_healthy"] is None else ("YES" if g["baseline_healthy"] else "NO")
            lines.append(
                f"| `{g['gate_name']}` | `{g['scenario']}` | `{g['checkpoint']}` | `{g['mv_id']}` "
                f"| {g['tick_index']} | {b_str} | `{g['observed_status']}` "
                f"| {_fmt_opt_float(g['observed_delta'])} | `{g['observed_reason']}` | **{g['verdict']}** |"
            )
    else:
        lines.append("_No safety gate expectations were present in the selected scenarios._")
    lines.append("")

    # 2. First-Step Direction & Magnitude Report
    lines.append("## 2. First-Step Direction & Magnitude Report")
    lines.append("")
    if report["first_step_report"]:
        lines.append(
            "| Scenario | Tick | Checkpoint | MV | Status | Base | Move | Delta | New SP | Bounds `[lo, hi]` | Slew Util | Dir (Exp) |"
        )
        lines.append("| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | :---: |")
        for r in report["first_step_report"]:
            b_str = f"[{_fmt_opt_float(r['low'], 2)}, {_fmt_opt_float(r['high'], 2)}]"
            d_s = _fmt_sign(r["direction_sign"])
            e_s = _fmt_sign(r["expected_direction"])
            lines.append(
                f"| `{r['scenario']}` | {r['tick_index']} | `{r['checkpoint']}` | `{r['mv_id']}` "
                f"| `{r['status']}` | {_fmt_opt_float(r['base'])} | {_fmt_opt_float(r['move'])} "
                f"| {_fmt_opt_float(r['delta'])} | {_fmt_opt_float(r['new_sp'])} | `{b_str}` "
                f"| {r['slew_utilization']:.2%} | `{d_s}` (`{e_s}`) |"
            )
    else:
        lines.append("_No key setpoint-step ticks recorded._")
    lines.append("")

    # 3. Cross-Checkpoint Sign-Agreement & Dispersion
    cc = report["cross_checkpoint_consistency"]
    lines.append("## 3. Cross-Checkpoint Sign-Agreement & Dispersion")
    lines.append("")
    if cc["enabled"]:
        lines.append(
            f"- **Mean Key-Tick Sign Agreement**: `{cc['mean_key_tick_sign_agreement_rate']:.2%}` | "
            f"**Max Key-Tick Move Spread**: `{cc['max_key_tick_move_spread']:.4f}` | "
            f"**Max Key-Tick Move Std**: `{cc['max_key_tick_move_std']:.4f}`"
        )
        lines.append("")
        lines.append("| Scenario | Key-Tick Sign Agree | All-Tick Sign Agree | Max Key Spread | Max Key Std | Key Conflicts | Verdict |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        for sc_name, sc_cc in cc["per_scenario"].items():
            lines.append(
                f"| `{sc_name}` | {sc_cc['key_tick_sign_agreement_rate']:.2%} "
                f"| {sc_cc['all_tick_sign_agreement_rate']:.2%} "
                f"| {sc_cc['max_key_tick_move_spread']:.4f} | {sc_cc['max_key_tick_move_std']:.4f} "
                f"| {sc_cc['key_tick_sign_conflict_count']} | **{sc_cc['verdict']}** |"
            )
        if cc["sign_conflicts"]:
            key_lookup = {
                sc_n: set(sc_d.get("key_ticks") or ())
                for sc_n, sc_d in cc["per_scenario"].items()
            }
            ordered_conflicts = sorted(
                cc["sign_conflicts"],
                key=lambda cf: (
                    0 if cf["tick_index"] in key_lookup.get(cf["scenario"], set()) else 1,
                    -float(cf["move_spread"]),
                    cf["scenario"],
                    cf["tick_index"],
                ),
            )
            shown = ordered_conflicts[:max_conflict_rows]
            lines.append("")
            lines.append("### Flagged `SIGN_CONFLICT` Events")
            lines.append("")
            lines.append("| Scenario | Tick | Key Tick | MV | Move Spread | Move Std | Per-Checkpoint Moves |")
            lines.append("| --- | ---: | :---: | --- | ---: | ---: | --- |")
            for cf in shown:
                is_kt = "YES" if cf["tick_index"] in key_lookup.get(cf["scenario"], set()) else "NO"
                per_s = ", ".join(
                    f"`{lbl}`={_fmt_opt_float(d['move'])}" for lbl, d in cf["per_checkpoint"].items()
                )
                lines.append(
                    f"| `{cf['scenario']}` | {cf['tick_index']} | {is_kt} | `{cf['mv_id']}` "
                    f"| {cf['move_spread']:.4f} | {cf['move_std']:.4f} | {per_s} |"
                )
            omitted = len(ordered_conflicts) - len(shown)
            if omitted > 0:
                lines.append("")
                lines.append(f"_({omitted} additional conflict event(s) omitted from Markdown; full list in JSON.)_")
    else:
        lines.append(f"_{cc['reason']}_")
    lines.append("")

    # 4. Positive Affine Engineering-Unit Invariance
    lines.append("## 4. Scale / Engineering-Unit Affine Invariance Check")
    lines.append("")
    if report["affine_invariance"]:
        lines.append("| Scenario | Checkpoint | Status Match | Max |Δmove| | Max Norm |Δdelta| | Tol | Verdict |")
        lines.append("| --- | --- | :---: | ---: | ---: | ---: | :---: |")
        for inv in report["affine_invariance"]:
            lines.append(
                f"| `{inv['scenario']}` | `{inv['checkpoint']}` "
                f"| {'YES' if inv['status_exact_match'] else 'NO'} "
                f"| `{inv['max_abs_move_diff']:.2e}` | `{inv['max_norm_delta_diff']:.2e}` "
                f"| `{inv['tolerance']:.1e}` | **{inv['verdict']}** |"
            )
    else:
        lines.append("_No affine invariance checks executed._")
    lines.append("")

    # 5. Interface & Pure-Neural Compliance
    lines.append("## 5. `aio.control/v1` Pure-Neural Deployment Compliance")
    lines.append("")
    lines.append("| Scenario | Checkpoint | Session | 1-Fwd/Tick | Zero Sim Refs | Idempotent | Bounds/Slew OK | Verdict |")
    lines.append("| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |")
    for c in report["interface_compliance"]:
        lines.append(
            f"| `{c['scenario']}` | `{c['checkpoint']}` | `{c['session_class']}` "
            f"| {'YES' if c['single_forward_pass_per_tick'] else 'NO'} "
            f"| {'YES' if c['zero_simulator_refs'] else 'NO'} "
            f"| {'YES' if c['same_tick_idempotent'] else 'NO'} "
            f"| {'YES' if c['bounds_and_slew_respected'] else 'NO'} "
            f"| **{c['verdict']}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 9. CLI Entrypoint
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Shadow-Mode Real-Plant Replay & Cross-Checkpoint Consistency Audit CLI (aio.control/v1)."
    )
    p.add_argument(
        "--ckpts",
        nargs="+",
        required=True,
        help="One or more deployable M.6, M.7, or M.7-Deep checkpoint (.pt) paths.",
    )
    p.add_argument(
        "--trace",
        action="append",
        default=None,
        help="User-supplied industrial trace path (.json or .csv). May be passed multiple times.",
    )
    p.add_argument(
        "--trace-meta",
        type=str,
        default=None,
        help="Optional sidecar JSON metadata/point_table path for a CSV --trace.",
    )
    p.add_argument(
        "--link-direction",
        choices=("unknown", "positive", "negative"),
        default="unknown",
        help="Default CV-MV link direction inferred for CSV traces without sidecar metadata (default: unknown).",
    )
    p.add_argument(
        "--builtin-scenarios",
        action="store_true",
        help="Run built-in deterministic industrial shadow & fail-closed safety scenarios.",
    )
    p.add_argument(
        "--scenarios",
        nargs="+",
        choices=BUILTIN_SCENARIO_NAMES,
        default=None,
        help="Optional subset of built-in scenarios to run (implies --builtin-scenarios).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch inference device (default: cpu).",
    )
    p.add_argument(
        "--decision-mode",
        choices=("shadow", "replay", "advisory"),
        default="shadow",
        help="aio.control/v1 decision_mode (default: shadow).",
    )
    p.add_argument(
        "--sign-deadband",
        type=float,
        default=1e-6,
        help="Deadband around 0.0 for move sign classification (default: 1e-6).",
    )
    p.add_argument(
        "--invariance-tol",
        type=float,
        default=1e-3,
        help="Maximum allowed relative action diff under positive affine rescaling (default: 1e-3).",
    )
    p.add_argument(
        "--skip-invariance",
        action="store_true",
        help="Skip positive affine engineering-unit invariance checks.",
    )
    p.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional output path for strict RFC-8259 JSON report.",
    )
    p.add_argument(
        "--md-out",
        type=str,
        default=None,
        help="Optional output path for GFM Markdown report.",
    )
    p.add_argument(
        "--fail-on-conflict",
        action="store_true",
        help="Exit non-zero if any cross-checkpoint SIGN_CONFLICT is detected.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printing the Markdown report to stdout.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    scenarios: list[ReplayScenario] = []
    use_builtin = bool(args.builtin_scenarios or args.scenarios or not args.trace)
    if use_builtin:
        scenarios.extend(build_builtin_scenarios(args.scenarios))
    if args.trace:
        for tr_path in args.trace:
            scenarios.append(
                load_user_trace(
                    tr_path,
                    meta_path=args.trace_meta,
                    default_link_direction=args.link_direction,
                )
            )

    report = run_real_plant_replay_audit(
        args.ckpts,
        scenarios,
        device=args.device,
        decision_mode=args.decision_mode,
        sign_deadband=float(args.sign_deadband),
        invariance_tol=float(args.invariance_tol),
        skip_invariance=bool(args.skip_invariance),
    )

    json_str = dumps_strict_json(report)
    md_str = render_markdown_report(report)

    if args.json_out:
        out_j = Path(args.json_out).expanduser()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json_str, encoding="utf-8")
    if args.md_out:
        out_m = Path(args.md_out).expanduser()
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md_str, encoding="utf-8")
    if not args.quiet:
        print(md_str)

    s = report["summary"]
    if not (s["all_compliance_passed"] and s["all_safety_gates_passed"] and s["all_affine_invariance_passed"]):
        return 2
    if args.fail_on_conflict and s["any_sign_conflict"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
