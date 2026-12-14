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
) -> str:
    """Stable identity hash binding protocol, scoring formula/bounds, window, track weights, specs, and runtime."""
    scoring = dev_val_scoring_spec(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
    )
    scoring["protocol"] = str(protocol)
    extra: list[Any] = [scoring, str(sim_device), str(eval_device), bool(amp)]
    if batch_digests is not None:
        extra.append({str(k): str(v) for k, v in sorted(batch_digests.items())})
    return eval_id(str(protocol), int(steps), *extra)


@dataclass
class _CachedDevTrack:
    spec: dict[str, Any]
    batch_cpu: ProcessBatch
    batch_sha256: str
    reference_device: torch.device
    hold_losses: np.ndarray
    oracle_losses: np.ndarray


@dataclass
class DevValCache:
    """In-memory cache of dev-val batches, paired Hold / Oracle reference losses, and latest audit record."""

    steps: int = 360
    tracks: dict[str, _CachedDevTrack] = field(default_factory=dict)
    last_audit: dict[str, Any] = field(default_factory=dict)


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
) -> tuple[np.ndarray, float]:
    """Score a single window with the benchmark's action and loss rules, retaining fast mech steps."""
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
        bad_action = ~torch.isfinite(action).all(dim=-1)
        state, out = hflash.step(batch, state, action, k, guard_mode=guard_mode)
        losses[k] = out.loss
        failed[k] = out.fail | bad_action | ~torch.isfinite(out.loss)
        tripped[k] = out.trip

    per_unit = window_loss(losses, failed, tripped, batch.k_first)
    safe_pct = 100.0 * float((~(failed | tripped).any(dim=0)).double().mean().item())
    return per_unit.cpu().numpy(), safe_pct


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
    use_cuda_sim = (device.type == "cuda") and (sim_device != "cpu")

    for spec in specs:
        name = str(spec["name"])
        is_mech = spec["kind"] == "mech"
        unpaired = bool(spec.get("unpaired", False))
        n_units = max(2, int(round(int(spec["n_units"]) * float(unit_scale))))

        _assert_dev_val_seed(int(spec["seed"]))
        if name in results:
            raise ValueError(f"Duplicate dev track: {name}")
        run_dev = device if use_cuda_sim else torch.device("cpu")
        cached = cache.tracks.get(name)
        if (cached is None or cached.spec != spec or cached.batch_cpu.n != n_units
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
            )

        tr = cache.tracks[name]
        t0 = time.time()
        b_run = tr.batch_cpu.to(run_dev)
        ctl = make_controller()
        ul, safe_pct = _run_dev_window(b_run, ctl, steps=steps, is_mech=is_mech, unpaired=unpaired)

        tau_f = max(DEV_VAL_TAU_FLOOR_MIN, compute_tau_floor(tr.hold_losses, tr.oracle_losses))
        _, unit_sc, _ = per_unit_recovery(ul, tr.hold_losses, tr.oracle_losses, tau_floor=tau_f)
        unit_sc = np.clip(unit_sc, DEV_VAL_SCORE_MIN, DEV_VAL_SCORE_MAX)
        sc_mean = round(float(np.mean(unit_sc)), 2)
        sc_med = round(float(np.median(unit_sc)), 2)
        results[name] = {
            "score": sc_mean,
            "med": sc_med,
            "loss": round(float(ul.mean()), 2),
            "safe": round(safe_pct, 1),
        }
        audit_tracks[name] = {
            "batch_sha256": tr.batch_sha256,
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
    cache.last_audit = {
        "protocol": DEV_VAL_PROTOCOL,
        "scoring": scoring,
        "dev_main": round(dev_main, 4),
        "batch_digests": {nm: tr_a["batch_sha256"] for nm, tr_a in audit_tracks.items()},
        "tracks": audit_tracks,
    }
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
    dev_sim = "cpu" if sim_device == "cpu" else device.type
    current_id = dev_eval_id(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
        sim_device=dev_sim,
        eval_device=device.type,
        amp=amp,
    )
    scoring = dev_val_scoring_spec(
        steps=steps,
        specs=specs,
        track_weights=track_weights,
        unit_scale=unit_scale,
    )
    entries: list[dict[str, Any]] = []
    best_dev = -1e9
    best_label: Optional[str] = None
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
            verbose=verbose,
        )
        audit_copy = copy.deepcopy(cache.last_audit)
        entries.append(
            {
                "label": str(label),
                "dev_main": round(dev_main, 2),
                "suites": res,
                "audit": audit_copy,
            }
        )
        if dev_main > best_dev:
            best_dev = dev_main
            best_label = str(label)
    return {
        "protocol": DEV_VAL_PROTOCOL,
        "best_dev_id": current_id,
        "scoring": scoring,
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
    ap.add_argument("--sim-device", choices=["auto", "cpu"], default="auto")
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
