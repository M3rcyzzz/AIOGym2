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

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch

import hflash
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
from hflash.core.types import ProcessBatch
from hflash.plants.prior import Menu
from hflash.plants.registry import REGISTRY as HF_PLANT_REGISTRY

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


@dataclass
class _CachedDevTrack:
    spec: dict[str, Any]
    batch_cpu: ProcessBatch
    reference_device: torch.device
    hold_losses: np.ndarray
    oracle_losses: np.ndarray


@dataclass
class DevValCache:
    """In-memory cache of dev-val batches and paired Hold / Oracle reference losses."""

    steps: int = 360
    tracks: dict[str, _CachedDevTrack] = field(default_factory=dict)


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
    unit_scale: float = 1.0,
    sim_device: str = "auto",
    verbose: bool = True,
) -> tuple[dict[str, dict[str, float]], float]:
    """Run the zero-leakage dev-validation panel and return `(per_track, dev_main)`."""
    if cache is None:
        cache = DevValCache(steps=steps)
    elif cache.steps != steps:
        cache.tracks.clear()
        cache.steps = steps

    if steps <= 0 or not specs or not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError("Dev validation needs positive steps, unit_scale and at least one track")
    results: dict[str, dict[str, float]] = {}
    all_scores: list[float] = []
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
            h_loss, o_loss = _compute_dev_refs(
                batch_cpu,
                steps=steps,
                device=run_dev,
                is_mech=is_mech,
            )
            cache.tracks[name] = _CachedDevTrack(
                spec=dict(spec),
                reference_device=run_dev,
                batch_cpu=batch_cpu,
                hold_losses=h_loss,
                oracle_losses=o_loss,
            )

        tr = cache.tracks[name]
        t0 = time.time()
        b_run = tr.batch_cpu.to(run_dev)
        ctl = make_controller()
        ul, safe_pct = _run_dev_window(b_run, ctl, steps=steps, is_mech=is_mech, unpaired=unpaired)

        tau_f = max(0.5, compute_tau_floor(tr.hold_losses, tr.oracle_losses))
        _, unit_sc, _ = per_unit_recovery(ul, tr.hold_losses, tr.oracle_losses, tau_floor=tau_f)
        unit_sc = np.clip(unit_sc, -100.0, 120.0)
        sc_mean = round(float(np.mean(unit_sc)), 2)
        sc_med = round(float(np.median(unit_sc)), 2)
        results[name] = {
            "score": sc_mean,
            "med": sc_med,
            "loss": round(float(ul.mean()), 2),
            "safe": round(safe_pct, 1),
        }
        all_scores.append(sc_mean)
        if verbose:
            print(
                f"    [dev-val] {name:18s} score={sc_mean:+6.1f} med={sc_med:+6.1f} safe={safe_pct:5.1f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
        del b_run, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dev_main = float(np.mean(all_scores)) if all_scores else -1e9
    return results, dev_main
