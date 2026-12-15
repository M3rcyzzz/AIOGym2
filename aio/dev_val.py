"""Dedicated in-distribution Dev Validation suite (`dev-val`) for routine model selection.

Strictly decoupled from the frozen 8-track `AIOGym Bench` test suites to eliminate
adaptive test-set overfitting:
  - Uses ONLY reserved dev-validation seeds in `[900_000, 909_999]`, disjoint from both
    training seeds `[10M, 150M]` and frozen evaluation seeds `[500k, 600k]` / `[2M, 2.02M]`.
  - Uses ONLY `train`-split mechanistic plants (`ALLOWED_MECH_TRAIN`, `split='train'`,
    `heldout=False`) and `universal_v3` synthetic priors — never touches `mech-heldout`,
    `mech-industrial`, or any frozen benchmark packs/references.
  - Covers broad randomized disturbance/wear/stiction/fault/blind-control/multi-scale
    regimes including harsher-than-exam industrial degradation so `best.pt` selection
    reflects true general APC robustness rather than benchmark-specific tuning.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

import hflash
from aio.frozen_eval import eval_id
from aio.m2_env import AdaptiveCausalOracleM2, UNIVERSAL_M2_MIXTURE
from aio.nodiff_env import (
    ALLOWED_MECH_TRAIN,
    DEV_VAL_SEED_RANGE,
    assert_zero_leakage,
    sample_train_mech_drift_config,
)
from hflash.bench.loss import window_loss
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.control.baselines import Hold
from hflash.control.oracle import compute_batch_sha256
from hflash.core.types import ProcessBatch
from hflash.plants.prior import Menu
from hflash.plants.registry import REGISTRY as HF_PLANT_REGISTRY

# Versioned dev-validation scoring contract. Bump `DEV_VAL_PROTOCOL` (or update the
# scoring constants below, which are also hashed into `dev_eval_id`) whenever the
# formula, floor, clipping bounds, window semantics, or track weights change.
DEV_VAL_PROTOCOL: str = "dev-main-v3"
DEV_VAL_FORMULA: str = "per_unit_recovery_v1_clipped"
DEV_VAL_TAU_FLOOR_MIN: float = 0.5
DEV_VAL_SCORE_MIN: float = -100.0
DEV_VAL_SCORE_MAX: float = 120.0

DEV_SELECTION_ELIGIBILITY_VERSION: str = "dev-elig-v1"
_DEV_TERM_REASONS: tuple[str, ...] = ("ok", "invalid_action", "sim_fail", "trip")


def dev_selection_eligibility_spec(
    *,
    max_invalid_action_units: int = 0,
    max_sim_fail_units: int = 0,
    max_trip_rate: Optional[float] = None,
    require_finite_dev_main: bool = True,
    require_unit_telemetry: bool = True,
) -> dict[str, Any]:
    """Explicit candidate selection eligibility rules persisted alongside dev-val metadata (#278).

    Separates contract violations (non-finite actions while holding control or simulator/numerical
    failures) from physical process trips so score computation stays intact while disqualifying
    invalid policies from becoming `best_label` / `best.pt` / `best_dev.pt`.
    """
    return {
        "version": DEV_SELECTION_ELIGIBILITY_VERSION,
        "max_invalid_action_units": int(max_invalid_action_units),
        "max_sim_fail_units": int(max_sim_fail_units),
        "max_trip_rate": (float(max_trip_rate) if max_trip_rate is not None else None),
        "require_finite_dev_main": bool(require_finite_dev_main),
        "require_unit_telemetry": bool(require_unit_telemetry),
    }


def evaluate_dev_candidate_eligibility(
    audit: Optional[Mapping[str, Any]],
    *,
    dev_main: Optional[float] = None,
    rules: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Single shared candidate eligibility evaluator used across CLI, rescore, and live training (#278)."""
    spec = dev_selection_eligibility_spec()
    if rules is not None:
        spec.update(dict(rules))

    reasons: list[str] = []
    if dev_main is None and isinstance(audit, Mapping) and audit.get("dev_main") is not None:
        try:
            dev_main = float(audit["dev_main"])
        except (TypeError, ValueError):
            dev_main = float("nan")
    if spec["require_finite_dev_main"]:
        if dev_main is None or not math.isfinite(float(dev_main)):
            reasons.append("non_finite_dev_main")

    tracks = audit.get("tracks") if isinstance(audit, Mapping) else None
    if not isinstance(tracks, Mapping) or not tracks:
        status = "unknown" if spec["require_unit_telemetry"] else ("eligible" if not reasons else "ineligible")
        if spec["require_unit_telemetry"]:
            reasons.append("missing_audit_tracks")
        return {
            "eligible": bool(status == "eligible"),
            "status": status,
            "reasons": reasons,
            "rules": spec,
            "summary": {
                "total_units": 0,
                "n_invalid_action_units": None,
                "n_sim_fail_units": None,
                "n_trip_units": None,
                "n_ok_units": None,
                "invalid_action_rate": None,
                "sim_fail_rate": None,
                "trip_rate": None,
                "worst_unit_loss": None,
                "per_track": {},
            },
        }

    total_units = 0
    total_invalid = 0
    total_sim_fail = 0
    total_trip = 0
    total_ok = 0
    worst_loss = -math.inf
    missing_telemetry_tracks: list[str] = []
    per_track: dict[str, dict[str, Any]] = {}

    for tname, tr in tracks.items():
        if not isinstance(tr, Mapping):
            missing_telemetry_tracks.append(str(tname))
            continue
        term_reasons = tr.get("termination_reasons")
        inv_alive = tr.get("invalid_action_while_alive")
        first_anom = tr.get("first_anomaly_steps")
        if (
            not isinstance(term_reasons, Sequence)
            or isinstance(term_reasons, (str, bytes))
            or not isinstance(inv_alive, Sequence)
            or isinstance(inv_alive, (str, bytes))
            or not isinstance(first_anom, Sequence)
            or isinstance(first_anom, (str, bytes))
            or len(term_reasons) == 0
            or len(term_reasons) != len(inv_alive)
            or len(term_reasons) != len(first_anom)
        ):
            missing_telemetry_tracks.append(str(tname))
            continue

        n_u = len(term_reasons)
        n_inv = sum(1 for r, bad in zip(term_reasons, inv_alive) if str(r) == "invalid_action" or bool(bad))
        n_sf = sum(1 for r in term_reasons if str(r) == "sim_fail")
        n_tr = sum(1 for r in term_reasons if str(r) == "trip")
        n_ok = sum(1 for r in term_reasons if str(r) == "ok")
        cand_losses = [float(x) for x in (tr.get("candidate_losses") or [])]
        if cand_losses:
            tr_worst = max(cand_losses)
            if math.isfinite(tr_worst):
                worst_loss = max(worst_loss, tr_worst)
        total_units += n_u
        total_invalid += n_inv
        total_sim_fail += n_sf
        total_trip += n_tr
        total_ok += n_ok

        per_track[str(tname)] = {
            "n_units": n_u,
            "n_invalid_action_units": n_inv,
            "n_sim_fail_units": n_sf,
            "n_trip_units": n_tr,
            "n_ok_units": n_ok,
            "trip_rate": round(float(n_tr) / float(max(1, n_u)), 6),
        }
        if n_inv > 0:
            reasons.append(f"{tname}:invalid_action_while_alive({n_inv}/{n_u})")
        if n_sf > 0:
            reasons.append(f"{tname}:sim_fail({n_sf}/{n_u})")

    if missing_telemetry_tracks and spec["require_unit_telemetry"]:
        reasons.append(f"missing_unit_telemetry({','.join(missing_telemetry_tracks)})")
        return {
            "eligible": False,
            "status": "unknown",
            "reasons": reasons,
            "rules": spec,
            "summary": {
                "total_units": total_units,
                "n_invalid_action_units": None,
                "n_sim_fail_units": None,
                "n_trip_units": None,
                "n_ok_units": None,
                "invalid_action_rate": None,
                "sim_fail_rate": None,
                "trip_rate": None,
                "worst_unit_loss": (round(worst_loss, 6) if math.isfinite(worst_loss) else None),
                "per_track": per_track,
            },
        }

    inv_rate = float(total_invalid) / float(max(1, total_units))
    sf_rate = float(total_sim_fail) / float(max(1, total_units))
    trip_rate = float(total_trip) / float(max(1, total_units))

    if total_invalid > int(spec["max_invalid_action_units"]):
        if not any("invalid_action_while_alive" in r for r in reasons):
            reasons.append(f"invalid_action_while_alive({total_invalid}/{total_units})")
    if total_sim_fail > int(spec["max_sim_fail_units"]):
        if not any("sim_fail" in r for r in reasons):
            reasons.append(f"sim_fail({total_sim_fail}/{total_units})")
    if spec["max_trip_rate"] is not None and trip_rate > float(spec["max_trip_rate"]) + 1e-12:
        reasons.append(f"trip_rate_exceeded({trip_rate:.4f}>{float(spec['max_trip_rate']):.4f})")

    eligible = (
        len(reasons) == 0
        and total_units > 0
        and total_invalid <= int(spec["max_invalid_action_units"])
        and total_sim_fail <= int(spec["max_sim_fail_units"])
    )
    return {
        "eligible": bool(eligible),
        "status": "eligible" if eligible else "ineligible",
        "reasons": reasons,
        "rules": spec,
        "summary": {
            "total_units": total_units,
            "n_invalid_action_units": total_invalid,
            "n_sim_fail_units": total_sim_fail,
            "n_trip_units": total_trip,
            "n_ok_units": total_ok,
            "invalid_action_rate": round(inv_rate, 6),
            "sim_fail_rate": round(sf_rate, 6),
            "trip_rate": round(trip_rate, 6),
            "worst_unit_loss": (round(worst_loss, 6) if math.isfinite(worst_loss) else None),
            "per_track": per_track,
        },
    }


def should_promote_dev_candidate(
    dev_main: float,
    incumbent_best_dev: float,
    eligibility: Mapping[str, Any],
) -> bool:
    """Shared promotion gate for live dev-val and historical candidate rescore (#278)."""
    return bool(eligibility.get("eligible", False)) and math.isfinite(float(dev_main)) and (float(dev_main) > float(incumbent_best_dev))


def select_best_dev_candidate(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[str], float, Optional[Mapping[str, Any]]]:
    """Select the highest-scoring *eligible* candidate from evaluated dev entries (#278)."""
    best_dev = -1e9
    best_label: Optional[str] = None
    best_entry: Optional[Mapping[str, Any]] = None
    for item in entries:
        elig = item.get("eligibility")
        if not isinstance(elig, Mapping):
            continue
        score_raw = item.get("dev_main_raw", item.get("dev_main", -1e9))
        try:
            score_f = float(score_raw)
        except (TypeError, ValueError):
            continue
        if should_promote_dev_candidate(score_f, best_dev, elig):
            best_dev = score_f
            best_label = str(item.get("label"))
            best_entry = item
    return best_label, best_dev, best_entry

# Strictly disjoint dev-validation seeds inside DEV_VAL_SEED_RANGE = [900_000, 909_999]
DEV_VAL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "dev-mimo-12x5",
        "kind": "synth",
        "dims": (12, 5),
        "n_units": 24,
        "seed": 900_101,
        "unpaired": False,
        "faults_prob": 0.25,
        "stock_p": 0.35,
        "iz_p": 0.45,
        "harsh": False,
    },
    {
        "name": "dev-mimo-24x10",
        "kind": "synth",
        "dims": (24, 10),
        "n_units": 16,
        "seed": 900_202,
        "unpaired": False,
        "faults_prob": 0.25,
        "stock_p": 0.35,
        "iz_p": 0.45,
        "harsh": False,
    },
    {
        "name": "dev-mimo-48x20",
        "kind": "synth",
        "dims": (48, 20),
        "n_units": 8,
        "seed": 900_303,
        "unpaired": False,
        "faults_prob": 0.20,
        "stock_p": 0.30,
        "iz_p": 0.40,
        "harsh": False,
    },
    {
        "name": "dev-stress-12x5",
        "kind": "synth",
        "dims": (12, 5),
        "n_units": 24,
        "seed": 900_404,
        "unpaired": False,
        "faults_prob": 0.55,
        "stock_p": 0.45,
        "iz_p": 0.50,
        "harsh": True,
    },
    {
        "name": "dev-unpaired-12x5",
        "kind": "synth",
        "dims": (12, 5),
        "n_units": 24,
        "seed": 900_505,
        "unpaired": True,
        "faults_prob": 0.25,
        "stock_p": 0.35,
        "iz_p": 0.45,
        "harsh": False,
    },
    {
        "name": "dev-mech-harsh",
        "kind": "mech",
        "dims": (12, 5),
        "n_units": 12,
        "seed": 900_606,
        "unpaired": False,
        "harsh": True,
    },
)


def _assert_dev_val_seed(seed: int) -> None:
    lo, hi = DEV_VAL_SEED_RANGE
    if not (lo <= int(seed) <= hi):
        raise ValueError(f"Dev-val seed {seed} must lie strictly inside DEV_VAL_SEED_RANGE [{lo}, {hi}]")


def _normalized_track_weights(
    specs: tuple[dict[str, Any], ...],
    track_weights: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Return normalized positive per-track weights summing to 1.0."""
    names = [str(s["name"]) for s in specs]
    if not names:
        raise ValueError("Dev validation requires at least one track spec")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate track name in dev validation specs")
    if track_weights is None:
        raw = {name: 1.0 for name in names}
    else:
        if set(track_weights.keys()) != set(names):
            raise ValueError(f"track_weights keys {sorted(track_weights)} must match spec names {sorted(names)}")
        raw = {}
        for name in names:
            w = float(track_weights[name])
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"Invalid weight {w!r} for dev track {name!r}; expected finite > 0")
            raw[name] = w
    total = sum(raw.values())
    return {name: round(raw[name] / total, 12) for name in names}


def dev_val_scoring_spec(
    *,
    steps: int = 360,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
) -> dict[str, Any]:
    """Canonical JSON-serializable summary of the dev-val scoring formula, bounds, window, and weights."""
    weights = _normalized_track_weights(specs, track_weights)
    return {
        "protocol": DEV_VAL_PROTOCOL,
        "formula": DEV_VAL_FORMULA,
        "tau_floor_mode": "max(tau_floor_min,compute_tau_floor)",
        "tau_floor_min": float(DEV_VAL_TAU_FLOOR_MIN),
        "score_clip": [float(DEV_VAL_SCORE_MIN), float(DEV_VAL_SCORE_MAX)],
        "window_steps": int(steps),
        "unit_scale": float(unit_scale),
        "track_weights": weights,
        "tracks": [dict(s) for s in specs],
    }


def _dev_distribution_fingerprint() -> dict[str, Any]:
    """Canonical fingerprint of active dev-val sampling mixture and train mechanistic plant pool (#289)."""
    return {
        "universal_m2_mixture": {str(k): round(float(v), 12) for k, v in sorted(UNIVERSAL_M2_MIXTURE.items())},
        "allowed_mech_train": [str(x) for x in ALLOWED_MECH_TRAIN],
    }


def _compute_ref_digest(hold_losses: np.ndarray, oracle_losses: np.ndarray, tau_floor: float) -> str:
    """Deterministic SHA-256 over per-unit Hold/Oracle reference losses and tau_floor (#289)."""
    h = hashlib.sha256()
    hl = np.ascontiguousarray(np.asarray(hold_losses, dtype=np.float64))
    ol = np.ascontiguousarray(np.asarray(oracle_losses, dtype=np.float64))
    tf = np.asarray([float(tau_floor)], dtype=np.float64)
    for tag, arr in ((b"hold", hl), (b"oracle", ol), (b"tau", tf)):
        h.update(tag)
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def resolve_sim_device_tag(sim_device: str, device: torch.device) -> str:
    """Canonical resolved simulation-device tag for recipes & dev-val config IDs.

    - `'cpu'` -> `'cpu'`
    - `'hybrid'` on CUDA -> `'hybrid'` (mechanistic Triton DAG VM on CUDA; synthetic sim/DMC on CPU)
    - `'hybrid'` on non-CUDA -> `'cpu'`
    - `'smart'` on CUDA -> `'smart'` (mechanistic & large `ncv >= 24` synthetic on CUDA; small synthetic on CPU)
    - `'smart'` on non-CUDA -> `'cpu'`
    - `'auto'` / `'cuda'` -> `str(device.type)` (bit-identical to legacy hashes)
    """
    mode = str(sim_device).lower()
    if mode == "cpu":
        return "cpu"
    if mode == "hybrid":
        return "hybrid" if device.type == "cuda" else "cpu"
    if mode == "smart":
        return "smart" if device.type == "cuda" else "cpu"
    return str(device.type)


def resolve_track_sim_device(
    sim_device: str,
    device: torch.device,
    *,
    is_mech: bool,
    ncv: int = 0,
) -> torch.device:
    """Resolve concrete simulator/oracle execution device for one batch or track."""
    mode = str(sim_device).lower()
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "hybrid":
        return device if (bool(is_mech) and device.type == "cuda") else torch.device("cpu")
    if mode == "smart":
        return device if ((bool(is_mech) or int(ncv) >= 24) and device.type == "cuda") else torch.device("cpu")
    return device


def dev_eval_id(
    *,
    steps: int = 360,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
    sim_device: str = "cpu",
    eval_device: str = "cpu",
    amp: bool = False,
    protocol: str = DEV_VAL_PROTOCOL,
    batch_digests: Optional[dict[str, str]] = None,
    ref_digests: Optional[dict[str, str]] = None,
) -> str:
    """Stable identity hash binding protocol, scoring formula/bounds, distribution, window, runtime,
    and (when materialized) exact per-track `batch_digests` + Hold/Oracle `ref_digests` (#289)."""
    scoring = dev_val_scoring_spec(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
    )
    scoring["protocol"] = str(protocol)
    extra: list[Any] = [scoring, _dev_distribution_fingerprint(), str(sim_device), str(eval_device), bool(amp)]
    if batch_digests is not None:
        extra.append({"batch_digests": {str(k): str(v) for k, v in sorted(batch_digests.items())}})
    if ref_digests is not None:
        extra.append({"ref_digests": {str(k): str(v) for k, v in sorted(ref_digests.items())}})
    return eval_id(str(protocol), int(steps), *extra)


@dataclass
class _CachedDevTrack:
    spec: dict[str, Any]
    batch_cpu: ProcessBatch
    batch_sha256: str
    reference_device: torch.device
    hold_losses: np.ndarray
    oracle_losses: np.ndarray
    tau_floor: float = 0.5
    ref_sha256: str = ""
    pinned: bool = False


@dataclass
class DevValCache:
    """In-memory cache of dev-val batches, paired Hold / Oracle reference losses, bound IDs, and latest audit record."""

    steps: int = 360
    tracks: dict[str, _CachedDevTrack] = field(default_factory=dict)
    last_audit: dict[str, Any] = field(default_factory=dict)
    config_id: str = ""
    bound_dev_id: str = ""
    batch_digests: dict[str, str] = field(default_factory=dict)
    ref_digests: dict[str, str] = field(default_factory=dict)


@torch.no_grad()
def bind_dev_val_cache(
    cache: DevValCache,
    device: torch.device,
    *,
    steps: int = 360,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
    sim_device: str = "auto",
    amp: bool = False,
) -> tuple[str, dict[str, str], dict[str, str]]:
    """Materialize (or reuse) dev tracks & Hold/Oracle refs and return exact bound `best_dev_id` (#289)."""
    if cache.steps != steps:
        cache.tracks.clear()
        cache.last_audit = {}
        cache.steps = steps
    batch_digests: dict[str, str] = {}
    ref_digests: dict[str, str] = {}
    for spec in specs:
        name = str(spec["name"])
        is_mech = spec["kind"] == "mech"
        run_dev = resolve_track_sim_device(sim_device, device, is_mech=is_mech)
        n_units = max(2, int(round(int(spec["n_units"]) * float(unit_scale))))
        _assert_dev_val_seed(int(spec["seed"]))
        cached = cache.tracks.get(name)
        if cached is not None and cached.pinned:
            # Pinned cross-generation fixed tracks (#294) must NEVER be silently rebuilt into default batches!
            if cached.batch_cpu.n != n_units:
                raise ValueError(
                    f"Pinned dev track {name!r} has n={cached.batch_cpu.n} units, expected {n_units} "
                    f"for spec/unit_scale; refusing to silently rebuild."
                )
            if tuple(cached.batch_cpu.dims[:2]) != (int(spec["dims"][0]), int(spec["dims"][1])):
                raise ValueError(
                    f"Pinned dev track {name!r} dims {tuple(cached.batch_cpu.dims[:2])} != spec dims {tuple(spec['dims'])}"
                )
            if cached.reference_device != run_dev:
                h_loss, o_loss = _compute_dev_refs(
                    cached.batch_cpu,
                    steps=steps,
                    device=run_dev,
                    is_mech=is_mech,
                )
                tau_f = max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(h_loss, o_loss))
                r_dig = _compute_ref_digest(h_loss, o_loss, tau_f)
                cache.tracks[name] = _CachedDevTrack(
                    spec=dict(cached.spec),
                    batch_cpu=cached.batch_cpu,
                    batch_sha256=cached.batch_sha256,
                    reference_device=run_dev,
                    hold_losses=h_loss,
                    oracle_losses=o_loss,
                    tau_floor=float(tau_f),
                    ref_sha256=r_dig,
                    pinned=True,
                )
        elif (
            cached is None
            or cached.spec != spec
            or cached.batch_cpu.n != n_units
            or cached.reference_device != run_dev
        ):
            batch_cpu = _build_dev_track_batch(spec, n_units=n_units)
            batch_digest = compute_batch_sha256([batch_cpu])
            h_loss, o_loss = _compute_dev_refs(
                batch_cpu,
                steps=steps,
                device=run_dev,
                is_mech=is_mech,
            )
            tau_f = max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(h_loss, o_loss))
            r_dig = _compute_ref_digest(h_loss, o_loss, tau_f)
            cache.tracks[name] = _CachedDevTrack(
                spec=dict(spec),
                batch_cpu=batch_cpu,
                batch_sha256=batch_digest,
                reference_device=run_dev,
                hold_losses=h_loss,
                oracle_losses=o_loss,
                tau_floor=float(tau_f),
                ref_sha256=r_dig,
                pinned=False,
            )
        tr = cache.tracks[name]
        if not tr.ref_sha256:
            tr.tau_floor = float(max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(tr.hold_losses, tr.oracle_losses)))
            tr.ref_sha256 = _compute_ref_digest(tr.hold_losses, tr.oracle_losses, tr.tau_floor)
        batch_digests[name] = tr.batch_sha256
        ref_digests[name] = tr.ref_sha256
    dev_sim = resolve_sim_device_tag(sim_device, device)
    config_id = dev_eval_id(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=dev_sim,
        eval_device=device.type,
        amp=amp,
    )
    bound_id = dev_eval_id(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=dev_sim,
        eval_device=device.type,
        amp=amp,
        batch_digests=batch_digests,
        ref_digests=ref_digests,
    )
    cache.config_id = config_id
    cache.bound_dev_id = bound_id
    cache.batch_digests = dict(batch_digests)
    cache.ref_digests = dict(ref_digests)
    return bound_id, batch_digests, ref_digests


def load_dev_tracks_into_cache(
    cache: DevValCache,
    batches_by_name: Mapping[str, ProcessBatch],
    device: torch.device,
    *,
    steps: int = 360,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
    sim_device: str = "auto",
    amp: bool = False,
    allow_unit_count_override: bool = False,
) -> tuple[str, dict[str, str], dict[str, str]]:
    """Atomically validate & load fixed cross-gen dev packs into `DevValCache` without silent rebuild (#289, #294)."""
    if steps <= 0 or not specs or not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError("load_dev_tracks_into_cache requires positive steps, unit_scale and at least one track")
    spec_names = [str(s["name"]) for s in specs]
    if len(set(spec_names)) != len(spec_names):
        raise ValueError("Duplicate track name in specs")
    extra_keys = sorted(set(str(k) for k in batches_by_name.keys()) - set(spec_names))
    if extra_keys:
        raise ValueError(f"Unexpected preloaded dev track name(s) not in specs: {extra_keys}")

    # Phase 1: Validate ALL tracks BEFORE computing any refs or mutating cache (atomic all-or-nothing!)
    eff_specs_list: list[dict[str, Any]] = []
    validated_batches: list[tuple[str, dict[str, Any], ProcessBatch, str]] = []
    for spec in specs:
        name = str(spec["name"])
        _assert_dev_val_seed(int(spec["seed"]))
        if name not in batches_by_name:
            raise KeyError(f"Missing preloaded dev track batch for {name!r}")
        raw_b = batches_by_name[name]
        if not isinstance(raw_b, ProcessBatch):
            raise TypeError(f"Preloaded dev track {name!r} must be ProcessBatch, got {type(raw_b).__name__}")
        exp_dims = (int(spec["dims"][0]), int(spec["dims"][1]))
        got_dims = (int(raw_b.ncv), int(raw_b.nmv))
        if got_dims != exp_dims:
            raise ValueError(f"Preloaded dev track {name!r} dims mismatch: got {got_dims}, expected {exp_dims}")
        exp_n = max(2, int(round(int(spec["n_units"]) * float(unit_scale))))
        if int(raw_b.n) != exp_n:
            if not allow_unit_count_override:
                raise ValueError(
                    f"Preloaded dev track {name!r} unit count mismatch: got n={raw_b.n}, expected {exp_n} "
                    f"(spec n_units={spec['n_units']}, unit_scale={unit_scale}); adjust specs/unit_scale "
                    f"or pass allow_unit_count_override=True"
                )
            if int(raw_b.n) < 1:
                raise ValueError(f"Preloaded dev track {name!r} must have at least 1 unit")
            eff_spec = dict(spec)
            eff_spec["n_units"] = int(raw_b.n)
        else:
            eff_spec = dict(spec)
        batch_cpu = raw_b.to(torch.device("cpu"))
        batch_digest = compute_batch_sha256([batch_cpu])
        eff_specs_list.append(eff_spec)
        validated_batches.append((name, eff_spec, batch_cpu, batch_digest))

    eff_specs = tuple(eff_specs_list)
    eff_unit_scale = 1.0 if allow_unit_count_override else float(unit_scale)

    # Phase 2: Stage Hold/Oracle refs into a temporary dict, then commit atomically to cache
    staged: dict[str, _CachedDevTrack] = {}
    batch_digests: dict[str, str] = {}
    ref_digests: dict[str, str] = {}
    for name, eff_spec, batch_cpu, batch_digest in validated_batches:
        is_mech = eff_spec["kind"] == "mech"
        run_dev = resolve_track_sim_device(sim_device, device, is_mech=is_mech)
        h_loss, o_loss = _compute_dev_refs(
            batch_cpu,
            steps=steps,
            device=run_dev,
            is_mech=is_mech,
        )
        tau_f = max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(h_loss, o_loss))
        r_dig = _compute_ref_digest(h_loss, o_loss, tau_f)
        staged[name] = _CachedDevTrack(
            spec=dict(eff_spec),
            batch_cpu=batch_cpu,
            batch_sha256=batch_digest,
            reference_device=run_dev,
            hold_losses=h_loss,
            oracle_losses=o_loss,
            tau_floor=float(tau_f),
            ref_sha256=r_dig,
            pinned=True,
        )
        batch_digests[name] = batch_digest
        ref_digests[name] = r_dig

    dev_sim = resolve_sim_device_tag(sim_device, device)
    config_id = dev_eval_id(
        steps=steps,
        specs=eff_specs,
        track_weights=track_weights,
        unit_scale=eff_unit_scale,
        sim_device=dev_sim,
        eval_device=device.type,
        amp=amp,
    )
    bound_id = dev_eval_id(
        steps=steps,
        specs=eff_specs,
        track_weights=track_weights,
        unit_scale=eff_unit_scale,
        sim_device=dev_sim,
        eval_device=device.type,
        amp=amp,
        batch_digests=batch_digests,
        ref_digests=ref_digests,
    )

    # Atomic commit after all validation & ref computation succeeded
    if cache.steps != steps:
        cache.tracks.clear()
        cache.last_audit = {}
        cache.steps = steps
    cache.tracks.update(staged)
    cache.config_id = config_id
    cache.bound_dev_id = bound_id
    cache.batch_digests = dict(batch_digests)
    cache.ref_digests = dict(ref_digests)
    return bound_id, batch_digests, ref_digests


def _build_dev_track_batch(spec: dict[str, Any], *, n_units: int) -> ProcessBatch:
    seed = int(spec["seed"])
    _assert_dev_val_seed(seed)
    dims = tuple(spec["dims"])
    g = torch.Generator(device="cpu").manual_seed(seed + 7919)

    if spec["kind"] == "mech":
        eligible = tuple(
            nm for nm in ALLOWED_MECH_TRAIN if (nm not in HF_PLANT_REGISTRY or HF_PLANT_REGISTRY[nm].nmv <= dims[1])
        )
        # Deterministically pick a broad cross-section of train-only mechanistic plants
        k_fams = min(6, len(eligible))
        perm = torch.randperm(len(eligible), generator=g)[:k_fams].tolist()
        picked = tuple(eligible[i] for i in perm)
        # Draw a harsher-than-exam randomized degradation config (force Tier C severity)
        drift_cfg = sample_train_mech_drift_config(g, include_sensor_faults=True)
        # Guarantee broad harshness on dev-mech-harsh without mirroring any single exam constant
        vcfg = dict(drift_cfg["valve_cfg"])
        vcfg["curve"] = max(0.55, float(vcfg["curve"]))
        vcfg["lag"] = max(0.55, float(vcfg["lag"]))
        vcfg["stick"] = max(0.45, float(vcfg["stick"]))
        vcfg["wear"] = max(0.75, float(vcfg["wear"]))
        vcfg["stick_scale"] = max(1.30, float(vcfg.get("stick_scale", 1.0)))
        vcfg["lag_scale"] = max(1.25, float(vcfg.get("lag_scale", 1.0)))
        vcfg["gain_drift_scale"] = max(1.20, float(vcfg.get("gain_drift_scale", 1.0)))
        drift_cfg["valve_cfg"] = vcfg
        drift_cfg["actuator_fault_prob"] = max(0.50, float(drift_cfg["actuator_fault_prob"]))
        drift_cfg["faults_prob"] = max(0.40, float(drift_cfg.get("faults_prob", 0.40)))
        batch = hflash.build_mech(
            n_units,
            seed=seed,
            plants=picked,
            dims=f"{dims[0]}x{dims[1]}",
            device="cpu",
            dtype=torch.float32,
            permute_slots=True,
            include_contrib=False,
            fast_train=True,
            **drift_cfg,
        )
    else:
        menu = (
            Menu(
                rate=(1.25, 0.70, 1.25, 1.65, 0.65),
                pace=1.15,
                move=1.40,
                step=1.40,
                proc=1.35,
                wander=1.50,
                exc=0.25,
                heavy=1.35,
                shift=1.35,
            )
            if bool(spec.get("harsh", False))
            else None
        )
        batch = hflash.build(
            n_units,
            seed=seed,
            dims=f"{dims[0]}x{dims[1]}",
            device="cpu",
            dtype=torch.float32,
            mixture=UNIVERSAL_M2_MIXTURE,
            permute_slots=True,
            faults=float(spec.get("faults_prob", 0.25)),
            stock_p=float(spec.get("stock_p", 0.35)),
            iz_p=float(spec.get("iz_p", 0.45)),
            menu=menu,
        )
    # The dev range was checked above. Keep the plant and import guards active.
    assert_zero_leakage(batch)
    return batch


@torch.no_grad()
def _run_dev_window(
    batch: ProcessBatch,
    controller: Any,
    *,
    steps: int,
    is_mech: bool,
    unpaired: bool = False,
    oracle: bool = False,
    return_details: bool = False,
) -> tuple[Any, ...]:
    """Score a single window with the benchmark's action and loss rules, retaining per-unit telemetry (#278)."""
    if not oracle and getattr(controller, "PRIVILEGED", False):
        raise PermissionError("A privileged controller cannot be a dev-validation candidate")
    unpaired = not oracle and (unpaired or bool(batch.meta.get("unpaired", False)))
    state = hflash.reset(batch)
    if oracle:
        controller.reset(batch)
    else:
        controller.reset(batch.public_spec(units="normalized", unpaired=unpaired))

    guard_mode = "adaptive_fast" if is_mech else "adaptive"
    losses = torch.empty((steps, batch.n), device=batch.device, dtype=torch.float64)
    failed = torch.empty_like(losses, dtype=torch.bool)
    tripped = torch.empty_like(failed)

    alive = torch.ones(batch.n, device=batch.device, dtype=torch.bool)
    first_anom = torch.full((batch.n,), -1, device=batch.device, dtype=torch.long)
    # 0=ok, 1=invalid_action, 2=sim_fail, 3=trip
    term_code = torch.zeros(batch.n, device=batch.device, dtype=torch.int64)
    invalid_action_while_alive = torch.zeros(batch.n, device=batch.device, dtype=torch.bool)
    post_term_nonfinite_action = torch.zeros(batch.n, device=batch.device, dtype=torch.bool)

    for k in range(steps):
        obs = hflash.observe(batch, state, k, units="normalized", unpaired=unpaired)
        if oracle:
            gain = obs["gain_sign"].float()
            sign = torch.where(gain.abs() > 0.5, gain.sign(), torch.ones_like(gain))
            canonical, _ = controller.query(batch, state, k, sign, obs["mv_mask"].float())
            raw_action = canonical * sign
        else:
            raw_action = controller.act(obs)
        action = _normalize_action(raw_action, batch.n, batch.nmv, batch.device, batch.dtype)
        action_finite = torch.isfinite(action).all(dim=-1)
        bad_action_alive = alive & (~action_finite)
        post_term_nonfinite_action = post_term_nonfinite_action | ((~alive) & (~action_finite))
        # Mask placeholder non-finite proposals emitted strictly AFTER a unit already terminated so
        # dead-unit placeholders never overwrite an earlier physical trip or corrupt live units (#278).
        step_action = torch.where((alive | action_finite)[:, None], action, torch.zeros_like(action))
        state, out = hflash.step(batch, state, step_action, k, guard_mode=guard_mode)

        sim_fail_alive = alive & (~bad_action_alive) & (out.fail | (~torch.isfinite(out.loss)))
        trip_alive = alive & (~bad_action_alive) & (~sim_fail_alive) & out.trip
        newly_term = bad_action_alive | sim_fail_alive | trip_alive
        if bool(newly_term.any().item()):
            first_anom = torch.where(newly_term, torch.full_like(first_anom, int(k)), first_anom)
            code_now = torch.where(
                bad_action_alive,
                torch.ones_like(term_code),
                torch.where(sim_fail_alive, torch.full_like(term_code, 2), torch.full_like(term_code, 3)),
            )
            term_code = torch.where(newly_term, code_now, term_code)
            invalid_action_while_alive = invalid_action_while_alive | bad_action_alive
            alive = alive & (~newly_term)

        losses[k] = out.loss
        failed[k] = out.fail | bad_action_alive | ~torch.isfinite(out.loss)
        tripped[k] = out.trip

    per_unit = window_loss(losses, failed, tripped, batch.k_first)
    safe_pct = 100.0 * float((~(failed | tripped).any(dim=0)).double().mean().item())
    per_unit_np = per_unit.cpu().numpy()
    if not return_details:
        return per_unit_np, safe_pct

    tc_list = term_code.cpu().tolist()
    fa_list = [int(v) if int(v) >= 0 else None for v in first_anom.cpu().tolist()]
    inv_list = [bool(v) for v in invalid_action_while_alive.cpu().tolist()]
    post_nf_list = [bool(v) for v in post_term_nonfinite_action.cpu().tolist()]
    reasons_list = [_DEV_TERM_REASONS[int(c)] for c in tc_list]
    details = {
        "termination_reasons": reasons_list,
        "first_anomaly_steps": fa_list,
        "action_finite_while_alive": [not b for b in inv_list],
        "invalid_action_while_alive": inv_list,
        "post_termination_nonfinite_action": post_nf_list,
        "n_invalid_action_units": sum(1 for r in reasons_list if r == "invalid_action"),
        "n_sim_fail_units": sum(1 for r in reasons_list if r == "sim_fail"),
        "n_trip_units": sum(1 for r in reasons_list if r == "trip"),
        "n_ok_units": sum(1 for r in reasons_list if r == "ok"),
    }
    return per_unit_np, safe_pct, details


@torch.no_grad()
def _compute_dev_refs(
    batch_cpu: ProcessBatch,
    *,
    steps: int,
    device: torch.device,
    is_mech: bool,
) -> tuple[np.ndarray, np.ndarray]:
    run_dev = device if device.type == "cuda" else torch.device("cpu")
    b_run = batch_cpu.to(run_dev)
    hold_losses, _ = _run_dev_window(b_run, Hold(), steps=steps, is_mech=is_mech)
    oracle = AdaptiveCausalOracleM2(
        horizon=60,
        replan_every=4,
        relinearize_every=48,
        calm_sync_every=32,
        move_suppression=0.90,
        damped_move_suppression=2.80,
    )
    # per_unit_recovery floors the denominator even when Oracle loses to Hold.
    oracle_losses, _ = _run_dev_window(b_run, oracle, steps=steps, is_mech=is_mech, oracle=True)
    del b_run
    if run_dev.type == "cuda":
        torch.cuda.empty_cache()
    return hold_losses, oracle_losses


@torch.no_grad()
def evaluate_dev_validation(
    make_controller: Callable[[], Any],
    device: torch.device,
    *,
    steps: int = 360,
    cache: Optional[DevValCache] = None,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
    sim_device: str = "auto",
    amp: bool = False,
    verbose: bool = True,
) -> tuple[dict[str, dict[str, float]], float]:
    """Run the zero-leakage dev-validation panel and return `(per_track, dev_main)`.

    Detailed per-unit audit records (Hold losses, Oracle losses, candidate losses, clipped
    unit scores, `tau_floor`, and `batch_sha256` per track) are stored on `cache.last_audit`.
    """
    if cache is None:
        cache = DevValCache(steps=steps)
    elif cache.steps != steps:
        cache.tracks.clear()
        cache.last_audit = {}
        cache.steps = steps

    if steps <= 0 or not specs or not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError("Dev validation needs positive steps, unit_scale and at least one track")
    scoring = dev_val_scoring_spec(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
    )
    weights = scoring["track_weights"]
    results: dict[str, dict[str, float]] = {}
    audit_tracks: dict[str, dict[str, Any]] = {}

    for spec in specs:
        name = str(spec["name"])
        is_mech = spec["kind"] == "mech"
        unpaired = bool(spec.get("unpaired", False))
        n_units = max(2, int(round(int(spec["n_units"]) * float(unit_scale))))

        _assert_dev_val_seed(int(spec["seed"]))
        if name in results:
            raise ValueError(f"Duplicate dev track: {name}")
        run_dev = resolve_track_sim_device(sim_device, device, is_mech=is_mech)
        cached = cache.tracks.get(name)
        if cached is not None and cached.pinned:
            if cached.batch_cpu.n != n_units:
                raise ValueError(
                    f"Pinned dev track {name!r} has n={cached.batch_cpu.n} units, expected {n_units} "
                    f"for spec/unit_scale; refusing to silently rebuild."
                )
            if tuple(cached.batch_cpu.dims[:2]) != (int(spec["dims"][0]), int(spec["dims"][1])):
                raise ValueError(
                    f"Pinned dev track {name!r} dims {tuple(cached.batch_cpu.dims[:2])} != spec dims {tuple(spec['dims'])}"
                )
            if cached.reference_device != run_dev:
                h_loss, o_loss = _compute_dev_refs(
                    cached.batch_cpu,
                    steps=steps,
                    device=run_dev,
                    is_mech=is_mech,
                )
                tau_f_r = max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(h_loss, o_loss))
                r_dig_r = _compute_ref_digest(h_loss, o_loss, tau_f_r)
                cache.tracks[name] = _CachedDevTrack(
                    spec=dict(cached.spec),
                    batch_cpu=cached.batch_cpu,
                    batch_sha256=cached.batch_sha256,
                    reference_device=run_dev,
                    hold_losses=h_loss,
                    oracle_losses=o_loss,
                    tau_floor=float(tau_f_r),
                    ref_sha256=r_dig_r,
                    pinned=True,
                )
        elif (cached is None or cached.spec != spec or cached.batch_cpu.n != n_units
                or cached.reference_device != run_dev):
            batch_cpu = _build_dev_track_batch(spec, n_units=n_units)
            batch_digest = compute_batch_sha256([batch_cpu])
            h_loss, o_loss = _compute_dev_refs(
                batch_cpu,
                steps=steps,
                device=run_dev,
                is_mech=is_mech,
            )
            cache.tracks[name] = _CachedDevTrack(
                spec=dict(spec),
                batch_cpu=batch_cpu,
                batch_sha256=batch_digest,
                reference_device=run_dev,
                hold_losses=h_loss,
                oracle_losses=o_loss,
                pinned=False,
            )

        tr = cache.tracks[name]
        t0 = time.time()
        b_run = tr.batch_cpu.to(run_dev)
        ctl = make_controller()
        ul, safe_pct, unit_det = _run_dev_window(
            b_run, ctl, steps=steps, is_mech=is_mech, unpaired=unpaired, return_details=True
        )

        tau_f = max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(tr.hold_losses, tr.oracle_losses))
        if not tr.ref_sha256:
            tr.tau_floor = float(tau_f)
            tr.ref_sha256 = _compute_ref_digest(tr.hold_losses, tr.oracle_losses, tau_f)
        _, unit_sc, _ = per_unit_recovery(ul, tr.hold_losses, tr.oracle_losses, tau_floor=tau_f)
        unit_sc = np.clip(unit_sc, DEV_VAL_SCORE_MIN, DEV_VAL_SCORE_MAX)
        sc_mean = round(float(np.mean(unit_sc)), 2)
        sc_med = round(float(np.median(unit_sc)), 2)
        ul_sorted = np.sort(ul)[::-1]
        k_worst = max(1, min(5, int(math.ceil(0.1 * len(ul_sorted)))))
        tail_p90 = float(np.percentile(ul, 90)) if len(ul) > 0 else float("nan")
        results[name] = {
            "score": sc_mean,
            "med": sc_med,
            "loss": round(float(ul.mean()), 2),
            "safe": round(safe_pct, 1),
        }
        audit_tracks[name] = {
            "batch_sha256": tr.batch_sha256,
            "ref_sha256": tr.ref_sha256,
            "n_units": int(tr.batch_cpu.n),
            "weight": float(weights[name]),
            "tau_floor": round(float(tau_f), 6),
            "score": sc_mean,
            "med": sc_med,
            "safe": round(safe_pct, 1),
            "hold_losses": [round(float(x), 6) for x in tr.hold_losses.tolist()],
            "oracle_losses": [round(float(x), 6) for x in tr.oracle_losses.tolist()],
            "candidate_losses": [round(float(x), 6) for x in ul.tolist()],
            "unit_scores": [round(float(x), 4) for x in unit_sc.tolist()],
            "worst_k_losses": [round(float(x), 6) for x in ul_sorted[:k_worst].tolist()],
            "tail_p90_loss": round(tail_p90, 6),
            "failure_loss_gap": round(float(np.mean(ul - tr.hold_losses)), 6),
            **unit_det,
        }
        if verbose:
            print(
                f"    [dev-val] {name:18s} score={sc_mean:+6.1f} med={sc_med:+6.1f} safe={safe_pct:5.1f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
        del b_run, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dev_main = float(sum(float(weights[nm]) * float(results[nm]["score"]) for nm in results)) if results else -1e9
    batch_digests_map = {nm: tr_a["batch_sha256"] for nm, tr_a in audit_tracks.items()}
    ref_digests_map = {nm: tr_a["ref_sha256"] for nm, tr_a in audit_tracks.items()}
    dev_sim_tag = resolve_sim_device_tag(sim_device, device)
    bound_id = dev_eval_id(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=dev_sim_tag,
        eval_device=device.type,
        amp=bool(amp),
        batch_digests=batch_digests_map,
        ref_digests=ref_digests_map,
    )
    cache.bound_dev_id = bound_id
    cache.batch_digests = dict(batch_digests_map)
    cache.ref_digests = dict(ref_digests_map)
    audit_payload: dict[str, Any] = {
        "protocol": DEV_VAL_PROTOCOL,
        "scoring": scoring,
        "dev_main": round(dev_main, 4),
        "best_dev_id": bound_id,
        "batch_digests": batch_digests_map,
        "ref_digests": ref_digests_map,
        "tracks": audit_tracks,
    }
    audit_payload["eligibility"] = evaluate_dev_candidate_eligibility(audit_payload, dev_main=dev_main)
    cache.last_audit = audit_payload
    return results, dev_main


@torch.no_grad()
def rescore_dev_candidates(
    candidates: Sequence[tuple[str, Callable[[], Any]]],
    device: torch.device,
    *,
    steps: int = 360,
    cache: Optional[DevValCache] = None,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
    sim_device: str = "auto",
    amp: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Re-score one or more candidate controllers on one shared dev-val ruler and reference cache."""
    if cache is None:
        cache = DevValCache(steps=steps)
    dev_sim = resolve_sim_device_tag(sim_device, device)
    config_id = dev_eval_id(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=dev_sim,
        eval_device=device.type,
        amp=amp,
    )
    current_id, batch_digests, ref_digests = bind_dev_val_cache(
        cache,
        device,
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=sim_device,
        amp=amp,
    )
    scoring = dev_val_scoring_spec(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
    )
    eligibility_rules = dev_selection_eligibility_spec()
    entries: list[dict[str, Any]] = []
    for label, make_ctl in candidates:
        if verbose:
            print(f"[dev-rescore] Evaluating candidate: {label}", flush=True)
        res, dev_main = evaluate_dev_validation(
            make_ctl,
            device,
            steps=steps,
            cache=cache,
            specs=specs,
            track_weights=track_weights,
            unit_scale=unit_scale,
            sim_device=sim_device,
            amp=amp,
            verbose=verbose,
        )
        audit_copy = copy.deepcopy(cache.last_audit)
        audit_copy["best_dev_id"] = current_id
        elig = evaluate_dev_candidate_eligibility(audit_copy, dev_main=dev_main, rules=eligibility_rules)
        entries.append(
            {
                "label": str(label),
                "dev_main": round(dev_main, 2),
                "dev_main_raw": float(dev_main),
                "eligible": bool(elig["eligible"]),
                "eligibility": elig,
                "suites": res,
                "audit": audit_copy,
            }
        )
    best_label, best_dev, _ = select_best_dev_candidate(entries)
    return {
        "protocol": DEV_VAL_PROTOCOL,
        "best_dev_id": current_id,
        "dev_config_id": config_id,
        "batch_digests": batch_digests,
        "ref_digests": ref_digests,
        "scoring": scoring,
        "dev_selection_eligibility": eligibility_rules,
        "has_eligible_candidate": best_label is not None,
        "best_label": best_label,
        "best_dev": round(best_dev, 2) if best_label is not None else -1e9,
        "candidates": entries,
    }


def _state_dict_sha256(state_dict: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over a cleaned PyTorch state_dict's keys, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k]
        h.update(str(k).encode("utf-8"))
        if isinstance(t, torch.Tensor):
            h.update(str(t.dtype).encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def canonicalize_policy_cfg(
    cfg: Mapping[str, Any],
    *,
    is_m3: bool = False,
    from_checkpoint: bool = True,
    ckpt_arch: Optional[str] = None,
) -> dict[str, Any]:
    """Normalize checkpoint `policy_cfg` fields (e.g. `lags`, `lag_bins`, and M.3 `world_pred_units`) into constructor kwargs."""
    if is_m3:
        from aio.m3_net import resolve_aio_m3_policy_cfg

        return resolve_aio_m3_policy_cfg(cfg, from_checkpoint=from_checkpoint, ckpt_arch=ckpt_arch)
    out = dict(cfg)
    if "lag_bins" in out and out["lag_bins"] is not None:
        out["lag_bins"] = tuple((int(a), int(b)) for a, b in out["lag_bins"])
    if "lags" in out and out["lags"] is not None:
        out["lags"] = tuple(int(x) for x in out["lags"])
    return out


def _json_canonical_value(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _json_canonical_value(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_json_canonical_value(x) for x in v]
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    return str(v)


def _policy_cfg_sha256(arch_family: str, policy_cfg: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over canonical architecture family and all forward-affecting config fields."""
    payload = {
        "arch_family": str(arch_family),
        "policy_cfg": _json_canonical_value(policy_cfg),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def policy_identity_from_module(policy: nn.Module) -> tuple[str, str, dict[str, Any], str]:
    """Return `(arch_family, arch_name, canonical_cfg_json, policy_cfg_sha256)` for a live policy module."""
    raw = getattr(policy, "_orig_mod", policy)
    is_m3 = hasattr(raw, "surprise_mod") or type(raw).__name__ == "AIOM3Net"
    if is_m3:
        from aio.m3_net import validate_aio_m3_world_pred_units

        validate_aio_m3_world_pred_units(raw, label="policy_identity_from_module")
    arch_family = "m3" if is_m3 else "m2"
    arch_name = "aio_m3_omnifound" if is_m3 else "aio_m2_omniplan"
    if not hasattr(raw, "config"):
        raise TypeError(f"Policy module {type(raw).__name__} does not expose .config()")
    eff_cfg = _json_canonical_value(raw.config())
    return arch_family, arch_name, eff_cfg, _policy_cfg_sha256(arch_family, eff_cfg)


def build_ckpt_controller_factory(
    ck: Mapping[str, Any],
    *,
    device: torch.device,
    amp: bool = False,
    use_ema: bool = True,
    strict_ema: bool = False,
    eval_source_hint: Optional[str] = None,
    ckpt_label: str = "<checkpoint>",
) -> tuple[Callable[[], Any], dict[str, Any], dict[str, Any]]:
    """Construct an M.2 or M.3 controller strictly from `ck['policy_cfg']` and return `(factory, meta, receipt)`.

    Shared by both `rescore_checkpoint_paths` and trainer dev-selection migration (`_resume_dev_selection_state`)
    so architecture, canonical forward-affecting config (including non-persistent `lags` buffers), and weight
    selection (`policy_ema` vs `policy`) always resolve identically.
    """
    from aio.m2_net import AIOM2Controller, AIOM2Net, _clean_state_dict_m2
    from aio.m3_net import AIOM3Controller, AIOM3Net, validate_aio_m3_world_pred_units

    if "policy_cfg" not in ck or not isinstance(ck["policy_cfg"], Mapping):
        raise KeyError(f"Checkpoint {ckpt_label} lacks a valid 'policy_cfg' mapping")
    meta = dict(ck.get("meta") or {})
    raw_arch = str(ck.get("arch", "")).strip()
    is_m3 = "m3" in raw_arch.lower()

    hint = str(eval_source_hint).strip().lower() if eval_source_hint else ""
    if hint == "policy":
        raw_sd = ck["policy"]
        weight_source = "policy"
        fallback_from_missing_ema = False
    elif hint == "policy_ema" or (hint == "" and use_ema):
        if "policy_ema" in ck and ck["policy_ema"] is not None:
            raw_sd = ck["policy_ema"]
            weight_source = "policy_ema"
            fallback_from_missing_ema = False
        elif strict_ema:
            raise KeyError(f"Checkpoint {ckpt_label} lacks 'policy_ema' and strict_ema=True")
        else:
            raw_sd = ck["policy"]
            weight_source = "policy"
            fallback_from_missing_ema = True
            print(
                f"[dev-rescore] Warning: {Path(ckpt_label).name} has no 'policy_ema'; "
                "falling back explicitly to 'policy' weights.",
                flush=True,
            )
    else:
        raw_sd = ck["policy"]
        weight_source = "policy"
        fallback_from_missing_ema = False

    clean_sd = _clean_state_dict_m2(raw_sd)
    cfg_kwargs = canonicalize_policy_cfg(
        ck["policy_cfg"],
        is_m3=is_m3,
        from_checkpoint=True,
        ckpt_arch=raw_arch or None,
    )

    net_cls = AIOM3Net if is_m3 else AIOM2Net
    ctl_cls = AIOM3Controller if is_m3 else AIOM2Controller
    pol = net_cls(**cfg_kwargs).to(device)
    pol.load_state_dict(clean_sd, strict=True)
    if is_m3:
        validate_aio_m3_world_pred_units(pol, label=f"build_ckpt_controller_factory({ckpt_label})")
    pol.eval()

    arch_family, eff_arch_name, eff_cfg, cfg_sha256 = policy_identity_from_module(pol)
    w_sha256 = _state_dict_sha256(clean_sd)
    receipt = {
        "arch": raw_arch or eff_arch_name,
        "arch_family": arch_family,
        "policy_cfg": eff_cfg,
        "policy_cfg_sha256": cfg_sha256,
        "requested_use_ema": bool(use_ema),
        "eval_source_hint": eval_source_hint,
        "weight_source": weight_source,
        "fallback_from_missing_ema": bool(fallback_from_missing_ema),
        "weight_sha256": w_sha256,
        "candidate_key": f"{arch_family}:{cfg_sha256}:{w_sha256}",
    }
    return (lambda p=pol, c=ctl_cls: c(p, device=device, amp=amp)), meta, receipt


def _load_ckpt_controller_factory(
    ckpt_path: Path | str,
    *,
    device: torch.device,
    amp: bool = False,
    use_ema: bool = True,
    strict_ema: bool = False,
) -> tuple[Callable[[], Any], dict[str, Any], dict[str, Any]]:
    """Load an M.2 or M.3 checkpoint with explicit `policy_ema` vs `policy` selection and receipt metadata."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return build_ckpt_controller_factory(
        ck,
        device=device,
        amp=amp,
        use_ema=use_ema,
        strict_ema=strict_ema,
        ckpt_label=str(ckpt_path),
    )


@torch.no_grad()
def rescore_checkpoint_paths(
    ckpt_paths: Sequence[Path | str],
    device: torch.device,
    *,
    steps: int = 360,
    cache: Optional[DevValCache] = None,
    specs: tuple[dict[str, Any], ...] = DEV_VAL_SPECS,
    track_weights: Optional[dict[str, float]] = None,
    unit_scale: float = 1.0,
    sim_device: str = "auto",
    amp: bool = False,
    use_ema: bool = True,
    strict_ema: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Re-evaluate historical checkpoint files on the current dev-val scale with full per-unit audits."""
    candidates: list[tuple[str, Callable[[], Any]]] = []
    prior_meta: dict[str, dict[str, Any]] = {}
    receipts: dict[str, dict[str, Any]] = {}
    for p in ckpt_paths:
        path = Path(p)
        label = str(path)
        factory, meta, receipt = _load_ckpt_controller_factory(
            path,
            device=device,
            amp=amp,
            use_ema=use_ema,
            strict_ema=strict_ema,
        )
        candidates.append((label, factory))
        receipts[label] = receipt
        prior_meta[label] = {
            "iter": meta.get("iter"),
            "legacy_best_dev": meta.get("best_dev"),
            "legacy_best_dev_id": meta.get("best_dev_id"),
            "legacy_dev_protocol": meta.get("dev_protocol"),
        }
    report = rescore_dev_candidates(
        candidates,
        device,
        steps=steps,
        cache=cache,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=sim_device,
        amp=amp,
        verbose=verbose,
    )
    for item in report["candidates"]:
        lbl = item["label"]
        item["prior_meta"] = prior_meta.get(lbl, {})
        item.update(receipts.get(lbl, {}))
    return report


def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Re-score one or more AIO checkpoints under the versioned dev-val protocol.")
    ap.add_argument("--ckpt", nargs="+", required=True, help="Checkpoint paths to re-score on the same dev-val ruler")
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--unit-scale", type=float, default=1.0)
    ap.add_argument("--sim-device", choices=["auto", "cpu", "cuda", "hybrid"], default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", default=False)
    ap.add_argument("--no-ema", dest="use_ema", action="store_false", default=True)
    ap.add_argument(
        "--strict-ema",
        action="store_true",
        default=False,
        help="Fail instead of falling back to 'policy' when a checkpoint has no 'policy_ema'.",
    )
    ap.add_argument("--out", default="", help="Optional JSON output path for the full per-unit audit report")
    args = ap.parse_args(argv)

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    report = rescore_checkpoint_paths(
        args.ckpt,
        dev,
        steps=int(args.steps),
        unit_scale=float(args.unit_scale),
        sim_device=str(args.sim_device),
        amp=bool(args.amp),
        use_ema=bool(args.use_ema),
        strict_ema=bool(args.strict_ema),
        verbose=True,
    )
    print(
        f"[dev-rescore] protocol={report['protocol']} best_dev_id={report['best_dev_id'][:16]}... "
        f"best={report['best_label']} ({report['best_dev']:+.2f})",
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[dev-rescore] Wrote full audit report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
