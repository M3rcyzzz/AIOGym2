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
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import per_unit_recovery
from hflash.control.baselines import Hold
from hflash.control.oracle import ExactLinearNow
from hflash.core.types import ProcessBatch
from hflash.plants.prior import Menu
from hflash.plants.registry import REGISTRY as HF_PLANT_REGISTRY
from hflash.protocol.obs import make_spec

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
    assert_zero_leakage(batch, seed=seed)
    return batch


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
    gm = "adaptive_fast" if is_mech else "adaptive"

    # Paired Hold reference
    st_h = hflash.reset(b_run)
    dead_h = torch.zeros(b_run.n, dtype=torch.bool, device=run_dev)
    sum_h = torch.zeros(b_run.n, dtype=torch.float32, device=run_dev)
    u_zero = torch.zeros(b_run.n, b_run.nmv, dtype=b_run.dtype, device=run_dev)
    for k in range(steps):
        st_h, out_h = hflash.step(b_run, st_h, u_zero, k, guard_mode=gm)
        dead_h = dead_h | out_h.fail | out_h.trip
        l_k = out_h.loss.float().nan_to_num(2000.0, 2000.0, 2000.0)
        sum_h += torch.where(dead_h, torch.full_like(l_k, 2000.0), l_k)
    hold_losses = (sum_h / float(steps)).detach().cpu().numpy()

    # Paired causal Oracle reference
    if is_mech:
        oracle = AdaptiveCausalOracleM2(
            horizon=60,
            replan_every=4,
            relinearize_every=48,
            calm_sync_every=32,
            move_suppression=0.90,
            damped_move_suppression=2.80,
        )
        oracle.reset(b_run)
        st_o = hflash.reset(b_run)
        dead_o = torch.zeros(b_run.n, dtype=torch.bool, device=run_dev)
        sum_o = torch.zeros(b_run.n, dtype=torch.float32, device=run_dev)
        mm = torch.ones(b_run.n, b_run.nmv, dtype=torch.float32, device=run_dev)
        s_sign = torch.ones(b_run.n, b_run.nmv, dtype=torch.float32, device=run_dev)
        for k in range(steps):
            obs = hflash.observe(b_run, st_o, k, units="normalized", unpaired=False)
            mm_k = obs["mv_mask"].to(device=run_dev, dtype=torch.float32)
            sg_k = obs["gain_sign"].to(device=run_dev, dtype=torch.float32)
            s_sign_k = torch.where(sg_k.abs() > 0.5, sg_k.sign(), s_sign)
            a_can, _ = oracle.query(b_run, st_o, k, s_sign_k, mm_k)
            a_pub = (a_can.to(device=run_dev) * s_sign_k).to(dtype=b_run.dtype)
            st_o, out_o = hflash.step(b_run, st_o, a_pub, k, guard_mode=gm)
            dead_o = dead_o | out_o.fail | out_o.trip
            l_k = out_o.loss.float().nan_to_num(2000.0, 2000.0, 2000.0)
            sum_o += torch.where(dead_o, torch.full_like(l_k, 2000.0), l_k)
        oracle_losses = (sum_o / float(steps)).detach().cpu().numpy()
    else:
        ctl_o = ExactLinearNow(horizon=60, replan_every=4)
        res_o = PublicRunner(unpaired=False).run([b_run], ctl_o, steps=steps)
        oracle_losses = res_o.unit_losses.detach().cpu().numpy()

    # Ensure oracle_losses <= hold_losses for clean positive denominator
    oracle_losses = np.minimum(oracle_losses, hold_losses)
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

    results: dict[str, dict[str, float]] = {}
    all_scores: list[float] = []
    use_cuda_sim = (device.type == "cuda") and (sim_device != "cpu")

    for spec in specs:
        name = str(spec["name"])
        is_mech = spec["kind"] == "mech"
        unpaired = bool(spec.get("unpaired", False))
        n_units = max(2, int(round(int(spec["n_units"]) * float(unit_scale))))

        if name not in cache.tracks:
            batch_cpu = _build_dev_track_batch(spec, n_units=n_units)
            h_loss, o_loss = _compute_dev_refs(
                batch_cpu,
                steps=steps,
                device=device if use_cuda_sim else torch.device("cpu"),
                is_mech=is_mech,
            )
            cache.tracks[name] = _CachedDevTrack(
                spec=dict(spec),
                batch_cpu=batch_cpu,
                hold_losses=h_loss,
                oracle_losses=o_loss,
            )

        tr = cache.tracks[name]
        t0 = time.time()
        run_dev = device if use_cuda_sim else torch.device("cpu")
        b_run = tr.batch_cpu.to(run_dev)
        ctl = make_controller()
        if is_mech:
            # Fast GPU-native Triton DAG VM step loop (`adaptive_fast`) matching PublicRunner contract
            st = hflash.reset(b_run)
            spec_pub = make_spec(b_run.ncv, b_run.nmv, paired=not unpaired)
            ctl.reset(spec_pub)
            dead = torch.zeros(b_run.n, dtype=torch.bool, device=run_dev)
            sum_l = torch.zeros(b_run.n, dtype=torch.float32, device=run_dev)
            for k in range(steps):
                obs = hflash.observe(b_run, st, k, units="normalized", unpaired=unpaired)
                act = ctl.act(obs)
                st, out = hflash.step(
                    b_run, st, act.to(device=run_dev, dtype=b_run.dtype), k, guard_mode="adaptive_fast"
                )
                dead = dead | out.fail | out.trip
                l_k = out.loss.float().nan_to_num(2000.0, 2000.0, 2000.0)
                sum_l += torch.where(dead, torch.full_like(l_k, 2000.0), l_k)
            ul = (sum_l / float(steps)).detach().cpu().numpy()
            safe_pct = float((~dead).float().mean().item()) * 100.0
        else:
            res = PublicRunner(unpaired=unpaired).run([b_run], ctl, steps=steps)
            ul = res.unit_losses.detach().cpu().numpy()
            safe_pct = float(res.safe_pct)

        _, unit_sc, _ = per_unit_recovery(ul, tr.hold_losses, tr.oracle_losses, tau_floor=1e-3)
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
