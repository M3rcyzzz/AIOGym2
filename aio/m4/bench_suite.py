"""Unified AIO M.4 Industrial Benchmark (6-pillar, 8-metric), GPU profiling, recorded-data audit,
and automated Release Go/No-Go audit CLI.

Usage:
    python -m aio.m4.bench_suite compare-update [--actor CKPT] [--device cpu|cuda] [--bf16]
    python -m aio.m4.bench_suite profile --out prof.json [--device cuda] [--shared] [--grad-ckpt] [--r-dim 128]
    python -m aio.m4.bench_suite eval --actor CKPT --out eval_dir [--pi-grid standard|expanded] [--actors CKPT1 CKPT2]
    python -m aio.m4.bench_suite eval-hflash --actor CKPT [--suites synth-12x5,mech-heldout] [--refs-dir DIR]
    python -m aio.m4.bench_suite recorded-audit --actor CKPT [--data-dir DIR | --synthetic] --out rec_dir
    python -m aio.m4.bench_suite release-audit --ckpt CKPT --out-dir rel_dir [--refs-dir DIR] [--audit-seed SEED]
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import fields as dataclass_fields, replace as dataclass_replace
import gc
import hashlib
import inspect
import io
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

import aio.m4.arena as _arena_mod
from aio.m4.arena import (
    M4_DEV_SEED_BASE,
    M4_EVAL_SEED_BASE,
    Field,
    HeaderBufferNetwork,
    ThermalNetwork,
)
from aio.m4.core import (
    SIZES,
    DirectPolicy,
    M4Config,
    archive_ages_at_tick,
    decode,
    fast_inputs,
    load_m4_actor,
    model_name,
    model_size,
)
from aio.m4.eval_envs import (
    AIR_LOAD_PROFILES,
    DEFAULT_PI_GRID,
    DEV_CASE_MAP,
    EVAL_CASES,
    PI_GRID_161,
    AirHeaderSitePI,
    BumplessPI,
    ColinearOutageRig,
    CompressedAirHeaderPlant,
    DelayChoiceRig,
    DelayCommitRig,
    EvalCase,
    PairRig,
    SamePlantRateRig,
    cum_gain_baseline,
    delay_aware_heuristic,
    feedback_only_delay_baseline,
    hold_policy,
    make_eval_env,
    oracle_delay_upper,
    rollout_baseline,
    summarize_physical_time_metrics,
)
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.recorded_audit import METHODOLOGICAL_NOTE as RECORDED_METHODOLOGICAL_NOTE, run_recorded_audit
from aio.m4.rl import (
    DEFAULT_FAMILY_RISK_BUDGETS,
    check_family_risk_budgets,
    digest,
    roll,
    segment,
    shared_update,
    summarize_fork_events,
    update,
)
from aio.m4.train import device_info, write_text_atomic


# ===========================================================================
# Canonical 6 Benchmark Pillars, 8 Required Metrics & 161-setting PI Grid
# ===========================================================================
CANONICAL_PILLARS: tuple[str, ...] = (
    "basic_control",
    "history_adaptation",
    "structural_generalization",
    "scale_generalization",
    "anomaly_handling",
    "industrial_value",
)

_PILLAR_ALIAS: dict[str, str] = {
    "basic": "basic_control",
    "basic_control": "basic_control",
    "history": "history_adaptation",
    "history_adaptation": "history_adaptation",
    "structural": "structural_generalization",
    "structural_generalization": "structural_generalization",
    "scale": "scale_generalization",
    "scale_generalization": "scale_generalization",
    "anomaly": "anomaly_handling",
    "anomaly_handling": "anomaly_handling",
    "industrial": "industrial_value",
    "value": "industrial_value",
    "economic": "industrial_value",
    "econ": "industrial_value",
    "industrial_value": "industrial_value",
}

REQUIRED_METRICS: tuple[str, ...] = (
    "J",
    "tail10",
    "trip_rate",
    "max_viol",
    "max_viol_dur",
    "recovery_steps",
    "travel",
    "cmd_travel",
    "econ_cost",
    "latency_ms",
)

# Canonical 8 frozen AIOGym Bench tracks required for release-audit completeness (#422).
REQUIRED_HFLASH_FROZEN_TRACKS: tuple[str, ...] = (
    "synth-12x5",
    "synth-24x10",
    "synth-48x20",
    "shift-12x5",
    "fault-12x5",
    "mech-heldout",
    "mech-industrial",
    "unpaired-12x5",
)

RELEASE_AUDIT_MIN_EVAL_B: int = 16
RELEASE_AUDIT_MIN_EVAL_B_LARGE: int = 8
RELEASE_AUDIT_MIN_EVAL_STEPS: int = 64
RELEASE_AUDIT_MIN_PAIR_N: int = 16
RELEASE_AUDIT_MIN_PAIR_STEPS: int = 32

# Mercy's 161-setting dev-tuned BumplessPI grid (design/05-findings.md §3 & bench/effort.py):
# 1 zero-action hold + 10 KP x 8 KI x 2 initial-kick modes = 161 settings.
PI_KP_161: tuple[float, ...] = (0.0, 0.04, 0.08, 0.16, 0.26, 0.4, 0.65, 1.05, 1.65, 2.5)
PI_KI_161: tuple[float, ...] = (0.005, 0.012, 0.026, 0.055, 0.11, 0.225, 0.42, 0.72)
STANDARD_PI_GRID: tuple[tuple[float, float, float], ...] = tuple((kp, ki, 1.0) for kp, ki in DEFAULT_PI_GRID)
EXPANDED_PI_GRID_161: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    *itertools.product(PI_KP_161, PI_KI_161, (0.0, 1.0)),
)

# Fallback Pillar-6 (industrial_value) & PairRig (1, 48) cases when eval_envs.EVAL_CASES omits them.
_EXTRA_INDUSTRIAL_VALUE_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        name="econ_zone_4x3",
        pillar="industrial_value",
        family="field",
        seed=M4_EVAL_SEED_BASE + 50_100,
        c=4,
        m=3,
        regime="zone",
        prior="full",
        history="random",
    ),
    EvalCase(
        name="econ_shift_8x5",
        pillar="industrial_value",
        family="field",
        seed=M4_EVAL_SEED_BASE + 50_200,
        c=8,
        m=5,
        regime="shift",
        prior="full",
        history="pi",
    ),
    EvalCase(
        name="econ_header_4z",
        pillar="industrial_value",
        family="header",
        seed=M4_EVAL_SEED_BASE + 50_300,
        c=8,
        m=9,
        z=4,
        topology="tree",
        mode="mixed",
        prior="full",
        stress=False,
    ),
)

_EXTRA_DEV_SEED_MAP: dict[str, int] = {
    "econ_zone_4x3": M4_DEV_SEED_BASE + 50_100,
    "econ_shift_8x5": M4_DEV_SEED_BASE + 50_200,
    "econ_header_4z": M4_DEV_SEED_BASE + 50_300,
}

_EXTRA_PAIR48_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        name="pair_delay48_recent",
        pillar="history_adaptation",
        family="pair",
        seed=M4_EVAL_SEED_BASE + 51_100,
        c=1,
        m=1,
        prior="full",
        task="delay",
        where="recent",
        view="right",
        lag_pair=(1, 48),
    ),
    EvalCase(
        name="pair_delay48_archive",
        pillar="history_adaptation",
        family="pair",
        seed=M4_EVAL_SEED_BASE + 51_200,
        c=1,
        m=1,
        prior="full",
        task="delay",
        where="archive",
        view="right",
        lag_pair=(1, 48),
    ),
)


def canonical_pillar(name: str) -> str:
    """Normalize legacy short pillar names to the 6 canonical benchmark pillar keys."""
    key = str(name).strip().lower()
    return _PILLAR_ALIAS.get(key, key)


def _collect_eval_cases() -> list[EvalCase]:
    """Assemble full 6-pillar EVAL_CASES including PairRig (1, 48) and Pillar 6 industrial_value."""
    cases = list(EVAL_CASES)
    existing_names = {c.name for c in cases}
    has_industrial = any(canonical_pillar(c.pillar) == "industrial_value" for c in cases)
    has_pair48_recent = any(
        c.family == "pair" and c.task == "delay" and c.where == "recent" and tuple(c.lag_pair) == (1, 48)
        for c in cases
    )
    has_pair48_archive = any(
        c.family == "pair" and c.task == "delay" and c.where == "archive" and tuple(c.lag_pair) == (1, 48)
        for c in cases
    )
    if not has_pair48_recent and _EXTRA_PAIR48_CASES[0].name not in existing_names:
        cases.append(_EXTRA_PAIR48_CASES[0])
    if not has_pair48_archive and _EXTRA_PAIR48_CASES[1].name not in existing_names:
        cases.append(_EXTRA_PAIR48_CASES[1])
    if not has_industrial:
        for ec in _EXTRA_INDUSTRIAL_VALUE_CASES:
            if ec.name not in existing_names:
                cases.append(ec)
    return cases


def _make_m4_config(
    *,
    size: str,
    window: int,
    patch: int,
    refresh: int,
    fast: int,
    deadband: float,
    archive: int,
    r_dim: Optional[int] = None,
    grad_ckpt: bool = False,
) -> M4Config:
    """Construct `M4Config`, seamlessly passing `r_dim` and `grad_ckpt` if supported by `core.py`."""
    valid_fields = {f.name for f in dataclass_fields(M4Config)}
    kwargs: dict[str, Any] = dict(
        size=size,
        window=int(window),
        patch=int(patch),
        refresh=int(refresh),
        fast=int(fast),
        deadband=float(deadband),
        archive=int(archive),
    )
    if r_dim is not None and "r_dim" in valid_fields:
        kwargs["r_dim"] = int(r_dim)
    if grad_ckpt and "grad_ckpt" in valid_fields:
        kwargs["grad_ckpt"] = True
    return M4Config(**kwargs)


def _enable_grad_checkpointing(net: DirectPolicy) -> str:
    """Enable activation checkpointing natively if supported, else wrap `Block.forward` cleanly."""
    if getattr(net.cfg, "grad_ckpt", False):
        return "native_cfg"
    if hasattr(net, "set_grad_checkpointing") and callable(net.set_grad_checkpointing):
        net.set_grad_checkpointing(True)
        return "native_method"
    if hasattr(net, "grad_ckpt"):
        setattr(net, "grad_ckpt", True)
        return "native_attr"
    patched = 0
    for mod in net.modules():
        if type(mod).__name__ == "Block" and not getattr(mod, "_m4_ckpt_wrapped", False):
            orig_fwd = mod.forward

            def _make_ckpt_fwd(fn: Any) -> Any:
                def _ckpt_fwd(x: torch.Tensor) -> torch.Tensor:
                    if torch.is_grad_enabled() and x.requires_grad:
                        return torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)
                    return fn(x)

                return _ckpt_fwd

            mod.forward = _make_ckpt_fwd(orig_fwd)  # type: ignore[assignment]
            setattr(mod, "_m4_ckpt_wrapped", True)
            patched += 1
    return f"block_wrapper({patched})"


def _step_fn_kwargs(step_fn: Any, *, amp: bool, micro: int, model_fn: Any, grad_ckpt: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(amp=amp, micro=micro, model_fn=model_fn)
    if grad_ckpt and "grad_ckpt" in inspect.signature(step_fn).parameters:
        kwargs["grad_ckpt"] = True
    return kwargs


# ===========================================================================
# Shared helpers: shape parsing, economic prices, metrics & bootstrap CIs
# ===========================================================================
def _try_arena_family(
    cfg: M4Config,
    family_names: Sequence[str],
    class_names: Sequence[str],
    *,
    b: int,
    z: int,
    steps: int,
    seed: int,
    device: str,
    prior: str,
    plant: Optional[str] = None,
) -> Optional[Any]:
    """Attempt to instantiate a newer arena family via `build_env` or class lookup if present."""
    build_env_fn = getattr(_arena_mod, "build_env", None)
    if callable(build_env_fn):
        for fam in family_names:
            desc: dict[str, Any] = dict(
                family=fam,
                z=z,
                topology="line",
                mode="mixed",
                prior=prior,
                stress=True,
                seed=seed,
            )
            if plant is not None:
                desc["plant_name"] = plant
                desc["plant"] = plant
                desc["history"] = "mixed"
            try:
                return build_env_fn(cfg, desc, batch=b, steps=steps, device=device)
            except Exception:
                continue
    for cname in class_names:
        cls = getattr(_arena_mod, cname, None)
        if cls is None:
            continue
        sig = inspect.signature(cls.__init__)
        params = set(sig.parameters.keys())
        kw: dict[str, Any] = {}
        if "b" in params:
            kw["b"] = b
        if "z" in params:
            kw["z"] = z
        if "seed" in params:
            kw["seed"] = seed
        if "device" in params:
            kw["device"] = device
        if "steps" in params:
            kw["steps"] = steps
        if "topology" in params:
            kw["topology"] = "line"
        if "mode" in params:
            kw["mode"] = "mixed"
        if "prior" in params:
            kw["prior"] = prior
        if "stress" in params:
            kw["stress"] = True
        if plant is not None and "plant" in params:
            kw["plant"] = plant
        try:
            return cls(cfg, **kw)
        except Exception:
            continue
    return None


def _build_shape_env(
    cfg: M4Config,
    shape: str,
    b: int,
    steps: int,
    seed: int,
    device: str,
    *,
    regime: str = "cascade",
    prior: str = "mixed",
    history: str = "random",
) -> Any:
    """Build an environment from a shape tag.

    Supports: `CxM` (e.g. `12x5`, `48x20`), `thermal_Nz`, `header_Nz`, `hx_Nz`,
    `utility_Nz`, `quality_Nz`, and `hflash_<plant>` (e.g. `hflash_cstr`).
    """
    s = shape.strip().lower()
    if s.startswith("thermal_") or s.startswith("thermal:"):
        z_tok = s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1]
        z = int(z_tok.rstrip("z"))
        return ThermalNetwork(
            cfg, b=b, z=z, seed=seed, device=device, steps=steps, topology="line", mode="mixed", prior=prior, stress=True
        )
    if s.startswith("header_") or s.startswith("header:"):
        z_tok = s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1]
        z = int(z_tok.rstrip("z"))
        return HeaderBufferNetwork(
            cfg, b=b, z=z, seed=seed, device=device, steps=steps, topology="line", mode="mixed", prior=prior, stress=True
        )
    if s.startswith("hx_recycle_") or s.startswith("hx_recycle:") or s.startswith("hx_") or s.startswith("hx:"):
        z_tok = s.split("hx_recycle", 1)[1][1:] if s.startswith("hx_recycle") else (s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1])
        z = int(z_tok.rstrip("z"))
        env = _try_arena_family(
            cfg,
            ("hx_recycle", "hx", "heat_exchanger", "hx_network"),
            ("HeatExchangerRecycleNet", "HeatExchangerNetwork", "HXNetwork", "HeatExchangeNetwork"),
            b=b,
            z=z,
            steps=steps,
            seed=seed,
            device=device,
            prior=prior,
        )
        if env is not None:
            return env
        return HeaderBufferNetwork(
            cfg, b=b, z=z, seed=seed, device=device, steps=steps, topology="line", mode="mixed", prior=prior, stress=True
        )
    if s.startswith("parallel_utility_") or s.startswith("parallel_utility:") or s.startswith("utility_") or s.startswith("utility:"):
        z_tok = s.split("parallel_utility", 1)[1][1:] if s.startswith("parallel_utility") else (s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1])
        z = int(z_tok.rstrip("z"))
        env = _try_arena_family(
            cfg,
            ("parallel_utility", "utility", "shared_utility", "utility_network"),
            ("ParallelUtilityNetwork", "UtilityNetwork", "SharedUtilityNetwork", "UtilityHeaderNetwork"),
            b=b,
            z=z,
            steps=steps,
            seed=seed,
            device=device,
            prior=prior,
        )
        if env is not None:
            return env
        return ThermalNetwork(
            cfg, b=b, z=z, seed=seed, device=device, steps=steps, topology="line", mode="mixed", prior=prior, stress=True
        )
    if s.startswith("quality_inv_") or s.startswith("quality_inv:") or s.startswith("quality_") or s.startswith("quality:"):
        z_tok = s.split("quality_inv", 1)[1][1:] if s.startswith("quality_inv") else (s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1])
        z = int(z_tok.rstrip("z"))
        env = _try_arena_family(
            cfg,
            ("quality_inv", "quality", "quality_loop", "quality_network"),
            ("QualityInventoryNet", "QualityNetwork", "QualityDelayNetwork", "QualityCascadeNetwork"),
            b=b,
            z=z,
            steps=steps,
            seed=seed,
            device=device,
            prior=prior,
        )
        if env is not None:
            return env
        return Field(
            cfg, b=b, c=2 * z, m=z + 1, seed=seed, device=device, regime="long_deadtime", steps=steps, prior=prior, history=history
        )
    if s.startswith("hflash_") or s.startswith("hflash:"):
        plant_raw = s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1]
        plant_aliases = {
            "cstr": "exothermic_cstr_direct",
            "mixing": "mixing_tank_cascade",
            "col": "plantwide_rxn_col",
            "kiln": "rotary_kiln",
            "hx": "microgrid_bess_hx",
        }
        plant = plant_aliases.get(plant_raw, plant_raw)
        env = _try_arena_family(
            cfg,
            ("hflash_mech", "hflash", "mech"),
            ("HflashPretrainArena", "HflashArenaEnv", "HflashBridgeEnv", "HflashEnv", "HflashPlantEnv"),
            b=b,
            z=2,
            steps=steps,
            seed=seed,
            device=device,
            prior=prior,
            plant=plant,
        )
        if env is not None:
            return env
        # Representative shape fallback matched to hflash plant dimensions when bridge env is not yet present.
        dims_map = {"cstr": (4, 2), "excstr": (4, 2), "column": (4, 2), "btcol": (16, 3), "boiler": (4, 4), "tep": (12, 5)}
        c_dim, m_dim = dims_map.get(plant_raw, (4, 2))
        return Field(
            cfg, b=b, c=c_dim, m=m_dim, seed=seed, device=device, regime="nonlinear", steps=steps, prior=prior, history=history
        )
    if "x" in s:
        c_str, m_str = s.split("x", 1)
        return Field(
            cfg, b=b, c=int(c_str), m=int(m_str), seed=seed, device=device, regime=regime, steps=steps, prior=prior, history=history
        )
    raise ValueError(f"Unrecognized shape specification: {shape!r}")


def _make_eval_env_with_econ(
    cfg: M4Config,
    case: EvalCase,
    *,
    b: int,
    steps: int,
    seed: int,
    device: str,
) -> Any:
    """Instantiate `case` and attach deterministic linear economic prices for Pillar 6 when absent."""
    env = make_eval_env(cfg, case, b=b, steps=steps, seed=seed, device=device)
    if canonical_pillar(case.pillar) == "industrial_value" and hasattr(env, "spec"):
        if float(env.spec[..., 5].abs().max().item()) == 0.0:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 91_337)
            c, m = int(env.c), int(env.m)
            # Linear economic prices: MV utility cost in [+0.12, +0.36], CV yield value in [-0.24, +0.08]
            cv_p = (torch.rand((b, c), generator=gen, dtype=torch.float32) * 0.32 - 0.24).to(env.spec.device)
            mv_p = (torch.rand((b, m), generator=gen, dtype=torch.float32) * 0.24 + 0.12).to(env.spec.device)
            env.spec[:, :c, 5] = cv_p
            env.spec[:, c:, 5] = mv_p
    return env


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 4000, seed: int = 6328) -> list[float]:
    """Paired 95% bootstrap confidence interval over episode-level differences."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 7), round(float(hi), 7)]


def paired_bootstrap_summary(
    diffs: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 1599,
) -> dict[str, Any]:
    """4,000-bootstrap 95% CI over units (fixed seeds) + hierarchical seed-sensitivity interval.

    `diffs` has shape `(n_seeds, n_units)` or `(n_units,)`.
    Matches Mercy's `AIO-Next-20261218/bench/summary.py` protocol.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_seeds, n_units = arr.shape
    if n_units == 0:
        return dict(
            delta=0.0,
            ci95=[0.0, 0.0],
            seed_sensitivity_ci95=[0.0, 0.0],
            per_seed=[],
            seed_range=[0.0, 0.0],
            wins=0,
            ties=0,
        )
    rng = np.random.default_rng(seed)
    unit_idx = rng.integers(0, n_units, size=(n_boot, n_units))
    unit_means = arr.mean(axis=0)
    boot_fix = unit_means[unit_idx].mean(axis=1)
    lo, hi = np.quantile(boot_fix, [0.025, 0.975])
    per_seed = [round(float(row.mean()), 7) for row in arr]
    if n_seeds >= 2:
        seed_idx = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        boot_hier = arr[seed_idx[:, :, None], unit_idx[:, None, :]].mean(axis=(1, 2))
        s_lo, s_hi = np.quantile(boot_hier, [0.025, 0.975])
    else:
        s_lo, s_hi = lo, hi
    return dict(
        delta=round(float(arr.mean()), 7),
        ci95=[round(float(lo), 7), round(float(hi), 7)],
        seed_sensitivity_ci95=[round(float(s_lo), 7), round(float(s_hi), 7)],
        per_seed=per_seed,
        seed_range=[round(float(min(per_seed)), 7), round(float(max(per_seed)), 7)],
        wins=int((unit_means < 0.0).sum()),
        ties=int((unit_means == 0.0).sum()),
    )


def tail10_mean(values: np.ndarray) -> float:
    """Worst-10% tail mean across units (`ceil(0.10 * n)` largest costs; averaged across seeds if 2D)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return 0.0
    if x.ndim == 2:
        k = max(1, math.ceil(x.shape[1] * 0.10))
        return round(float(np.sort(x, axis=1)[:, -k:].mean()), 7)
    k = max(1, math.ceil(len(x) * 0.10))
    return round(float(np.sort(x)[-k:].mean()), 7)


def _extract_episode_metrics(ep: dict[str, Any], cfg: M4Config) -> dict[str, np.ndarray]:
    """Extract all 8 required per-unit metrics cleanly from a rollout dict `ep`."""
    d_base = digest(ep)
    out: dict[str, np.ndarray] = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in d_base.items()}
    out["trip_rate"] = out["trip"].copy()
    # Explicit per-unit event taxonomy masks on started-live units (#437/#439).
    sl_np = out["started_live"] > 0.5 if "started_live" in out else np.ones(len(out["J"]), dtype=bool)
    ev_raw = ep.get("events")
    if ev_raw is not None:
        ev_np = ev_raw.detach().double().cpu().numpy()
        ev_pt = (ev_np[:, :, 0].max(axis=1) > 0.5) & sl_np
        ev_nf = (ev_np[:, :, 1].max(axis=1) > 0.5) & sl_np
        ev_ae = (ev_np[:, :, 2].max(axis=1) > 0.5) & sl_np
        out["event_process_trip"] = (ev_pt & (~ev_nf)).astype(np.float64)
        out["event_numeric_fail"] = ev_nf.astype(np.float64)
        out["event_auth_exit"] = (ev_ae & (~ev_pt) & (~ev_nf)).astype(np.float64)
        out["unplanned_event"] = (ev_pt | ev_nf).astype(np.float64)
    else:
        unp = (out["trip_rate"] > 0.5) & sl_np
        out["event_process_trip"] = unp.astype(np.float64)
        out["event_numeric_fail"] = np.zeros_like(out["trip_rate"])
        out["event_auth_exit"] = np.zeros_like(out["trip_rate"])
        out["unplanned_event"] = unp.astype(np.float64)

    scores = ep["scores"].detach().double().cpu()  # (B, T, 7)
    b, t_steps = scores.shape[:2]
    c = int(ep["prior"].shape[1])
    w = int(cfg.window)
    traj = ep["tape"][:, w + 1 : w + 1 + t_steps].detach().double().cpu()  # (B, T, C+M, 10)
    spec = ep["spec"].detach().double().cpu()  # (B, C+M, 6) or (B, T, C+M, 6)

    y = traj[:, :, :c, 0]
    ref = traj[:, :, :c, 3]
    q_pos = traj[:, :, c:, 0]
    if spec.ndim == 4:
        lo = spec[:, :, :c, 0]
        hi = spec[:, :, :c, 1]
        tol = spec[:, :, :c, 2].clamp_min(1e-6)
    else:
        lo = spec[:, None, :c, 0]
        hi = spec[:, None, :c, 1]
        tol = spec[:, None, :c, 2].clamp_min(1e-6)
    live_mask = scores[:, :, 4] > 0.5  # (B, T)
    live_f = live_mask.double()

    bound_viol = (lo - y).relu() + (y - hi).relu()
    band_viol = ((y - ref).abs() - tol).relu()
    viol_mag = torch.maximum(bound_viol.amax(dim=-1), band_viol.amax(dim=-1))  # (B, T)
    viol_flag = (viol_mag > 1e-9) | (~live_mask)  # dead/tripped ticks count as violating!

    if "max_viol" not in out:
        out["max_viol"] = viol_mag.amax(dim=1).numpy().astype(np.float64)

    vf_np = viol_flag.numpy()
    if "max_viol_dur" not in out:
        max_durs = np.zeros(b, dtype=np.float64)
        for bi in range(b):
            cur = 0
            best = 0
            for flag in vf_np[bi]:
                if flag:
                    cur += 1
                    if cur > best:
                        best = cur
                else:
                    cur = 0
            max_durs[bi] = float(best)
        out["max_viol_dur"] = max_durs

    if "recovery_steps" not in out:
        settle_k = min(3, max(1, t_steps // 6))
        rec_steps = np.zeros(b, dtype=np.float64)
        for bi in range(b):
            row = vf_np[bi]
            excursions: list[float] = []
            idx = 0
            while idx < t_steps:
                if not row[idx]:
                    idx += 1
                    continue
                t_on = idx
                recovered_at: Optional[int] = None
                clean_run = 0
                scan = t_on + 1
                while scan < t_steps:
                    if not row[scan]:
                        clean_run += 1
                        if clean_run >= settle_k:
                            recovered_at = scan - settle_k + 1
                            break
                    else:
                        clean_run = 0
                    scan += 1
                if recovered_at is None:
                    excursions.append(float(t_steps - t_on))
                    break
                excursions.append(float(recovered_at - t_on))
                idx = recovered_at + settle_k
            rec_steps[bi] = float(np.mean(excursions)) if excursions else 0.0
        out["recovery_steps"] = rec_steps

    cv_price = spec[:, None, :c, 5]
    mv_price = spec[:, None, c:, 5]
    has_price = bool((cv_price.abs().amax() > 0.0) or (mv_price.abs().amax() > 0.0))
    if "econ_cost" not in out or (has_price and float(np.abs(out["econ_cost"]).max()) == 0.0):
        m_dim = max(1, q_pos.shape[-1])
        if has_price:
            econ_t = (
                ((cv_price * y).sum(dim=-1) + (mv_price * q_pos).sum(dim=-1) + 0.05 * (scores[:, :, 2] / m_dim))
                * live_f
                + 3.0 * (1.0 - live_f)
            )
        else:
            econ_t = (
                (0.25 * (q_pos + 1.0).mean(dim=-1) + 0.50 * scores[:, :, 1] + 0.05 * (scores[:, :, 2] / m_dim))
                * live_f
                + 3.0 * (1.0 - live_f)
            )
        out["econ_cost"] = econ_t.mean(dim=1).numpy().astype(np.float64)

    return out


# ===========================================================================
# Vectorized Dev-Seed BumplessPI Tuning (Standard 10 & Mercy's Expanded 161)
# ===========================================================================
@torch.no_grad()
def _sweep_pi_grid_dev(
    cfg: M4Config,
    case: EvalCase,
    *,
    steps: int,
    dev_seed: int,
    b: int,
    device: str,
    grid: Sequence[tuple[float, float, float]],
    chunk_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized dev-seed sweep over `(kp, ki, kick)` grid; returns `(mean_J [G], mean_travel [G])`."""
    all_j: list[np.ndarray] = []
    all_tv: list[np.ndarray] = []
    for start in range(0, len(grid), max(1, int(chunk_size))):
        chunk = list(grid[start : start + chunk_size])
        g = len(chunk)
        env = _make_eval_env_with_econ(cfg, case, b=b, steps=steps, seed=dev_seed, device=device)
        for attr_name, val in list(vars(env).items()):
            if (
                isinstance(val, torch.Tensor)
                and val.ndim >= 1
                and val.shape[0] == b
                and attr_name not in ("hist", "archive")
            ):
                setattr(env, attr_name, val.repeat_interleave(g, dim=0))
        env_dev = env.q.device
        params_t = torch.tensor(chunk, device=env_dev, dtype=torch.float32)
        kp_t, ki_t, kick_t = params_t.repeat(b, 1).unsqueeze(-1).unbind(1)
        sign = env.prior[:, :, :, 1]
        mix = sign / sign.abs().sum(dim=1, keepdim=True).clamp_min(1.0).sqrt()
        j_sum = torch.zeros(b * g, device=env_dev, dtype=torch.float64)
        tv_sum = torch.zeros(b * g, device=env_dev, dtype=torch.float64)
        prev: Optional[torch.Tensor] = None
        for t in range(steps):
            err = env.target - env.y
            tol = env.spec[:, : env.c, 2]
            z_err = err.sign() * (err.abs() - tol).relu()
            err = torch.where(env.zmask.bool(), z_err, err)
            signal = (err[:, :, None] * mix).sum(dim=1)
            if prev is None:
                prev = (1.0 - kick_t) * signal
            cmd = ((kp_t * (signal - prev) + ki_t * signal) / env.rate).clamp(-1.0, 1.0)
            prev = signal
            cost, metrics = env.step(cmd)
            j_sum += cost.double() / float(steps)
            tv_sum += metrics[:, 1].double()
        all_j.append(j_sum.view(b, g).mean(dim=0).cpu().numpy())
        all_tv.append(tv_sum.view(b, g).mean(dim=0).cpu().numpy())
        del env
    return np.concatenate(all_j, axis=0), np.concatenate(all_tv, axis=0)


@torch.no_grad()
def _tune_pi_free_and_budget(
    nets: Sequence[DirectPolicy],
    case: EvalCase,
    *,
    steps: int,
    dev_seed: int,
    b: int,
    device: str,
    pi_grid: str,
    amp: bool,
) -> dict[str, Any]:
    """Tune `BumplessPI(kp, ki, kick)` strictly on `dev_seed` (free-tuned + 105% travel-matched)."""
    grid = EXPANDED_PI_GRID_161 if pi_grid == "expanded" else STANDARD_PI_GRID
    dev_j, dev_tv = _sweep_pi_grid_dev(
        nets[0].cfg,
        case,
        steps=steps,
        dev_seed=dev_seed,
        b=b,
        device=device,
        grid=grid,
    )
    idx_free = int(np.argmin(dev_j))
    free_params = grid[idx_free]

    result: dict[str, Any] = dict(
        grid=pi_grid,
        grid_size=len(grid),
        dev_seed=int(dev_seed),
        dev_b=int(b),
        free=dict(
            params=[float(x) for x in free_params],
            index=idx_free,
            dev_J=round(float(dev_j[idx_free]), 7),
            dev_travel=round(float(dev_tv[idx_free]), 7),
        ),
        budget=None,
        dev_actor_travel=None,
    )

    if pi_grid == "expanded":
        actor_dev_travels: list[float] = []
        for net in nets:
            dev_env = _make_eval_env_with_econ(net.cfg, case, b=b, steps=steps, seed=dev_seed, device=device)
            ep_dev = roll(net, dev_env, steps, 1, 923, 0.0, amp=amp)
            actor_dev_travels.append(float(digest(ep_dev)["travel"].mean().item()))
            del ep_dev, dev_env
        cap = float(np.mean(actor_dev_travels))
        candidates = np.where(dev_tv <= cap * 1.05 + 1e-8)[0]
        if candidates.size > 0:
            idx_budget = int(candidates[int(np.argmin(dev_j[candidates]))])
            feasible = True
        else:
            idx_budget = int(np.argmin(dev_tv))
            feasible = False
        budget_params = grid[idx_budget]
        result["dev_actor_travel"] = round(cap, 7)
        result["budget"] = dict(
            params=[float(x) for x in budget_params],
            index=idx_budget,
            dev_J=round(float(dev_j[idx_budget]), 7),
            dev_travel=round(float(dev_tv[idx_budget]), 7),
            cap_105_travel=round(cap * 1.05, 7),
            feasible=feasible,
        )
    return result


# ===========================================================================
# 1. Subcommand: compare-update (FP32 & BF16 exact gradient parity audit)
# ===========================================================================
def _parity_trial(
    net: DirectPolicy,
    ep: dict[str, Any],
    fn: Any,
    micro: int,
    amp: bool,
    dev: str,
    grad_ckpt: bool = False,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    obj = copy.deepcopy(net)
    if grad_ckpt:
        obj.train()
        _enable_grad_checkpointing(obj)
    opt = torch.optim.AdamW(obj.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.006, fused=(dev == "cuda"))

    def sync() -> None:
        if dev == "cuda":
            torch.cuda.synchronize()

    sync()
    t0 = time.perf_counter()
    kw = _step_fn_kwargs(fn, amp=amp, micro=micro, model_fn=None, grad_ckpt=grad_ckpt)
    kw.pop("model_fn", None)
    res = fn(obj, ep, opt, clip=1e10, **kw)
    sync()
    dt = time.perf_counter() - t0
    grad = torch.cat(
        [p.grad.detach().float().flatten() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).flatten() for p in obj.parameters()]
    )
    theta = torch.cat([p.detach().float().flatten() for p in obj.parameters()])
    return dt, grad, theta, res


def run_compare_update(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")
    if a.bf16 and (dev != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires CUDA with BF16 support")

    grad_ckpt = bool(getattr(a, "grad_ckpt", False))
    r_dim = getattr(a, "r_dim", None)
    if a.actor:
        net = load_m4_actor(a.actor, device=dev)
    else:
        torch.manual_seed(int(a.seed))
        cfg = _make_m4_config(
            size=a.size,
            window=a.window,
            patch=a.patch,
            refresh=a.refresh,
            fast=a.fast,
            deadband=a.deadband,
            archive=a.archive,
            r_dim=r_dim,
            grad_ckpt=grad_ckpt,
        )
        net = DirectPolicy(cfg).to(dev).eval()

    comparison: dict[str, Any] = {}
    for entry in a.cases.split(","):
        shape, b_str, micro_str = entry.strip().split(":")
        b, micro = int(b_str), int(micro_str)
        rows = []
        microdiff = 0.0
        for rep in range(1 + int(a.reps)):
            env = _build_shape_env(net.cfg, shape, b, int(a.steps), 682900 + rep, dev, regime="cascade", prior="mixed", history="random")
            ep = roll(net, env, int(a.steps), int(a.groups), 3921 + rep, 0.22, amp=a.bf16, noise_hold=int(a.noise_hold))
            pair_out = {}
            order = (0, 1) if rep % 2 else (1, 0)
            for idx in order:
                pair_out[idx] = _parity_trial(net, ep, (update, shared_update)[idx], micro, a.bf16, dev, grad_ckpt=grad_ckpt)
            t0, g0, s0, r0 = pair_out[0]
            t1, g1, s1, r1 = pair_out[1]

            def rel_diff(x: torch.Tensor, y: torch.Tensor) -> float:
                return float((x - y).norm() / x.norm().clamp_min(1e-12))

            rec = dict(
                seed=rep,
                ordinary_s=round(t0, 6),
                shared_s=round(t1, 6),
                relative_grad=rel_diff(g0, g1),
                max_param_delta=float((s0 - s1).abs().max().item()),
                relative_param=rel_diff(s0, s1),
                max_replay=float(torch.maximum(r0[-1], r1[-1]).item()),
                grad_norm=float(g0.norm().item()),
            )
            if rep == 0:
                _, g_sub, _, _ = _parity_trial(net, ep, shared_update, max(1, micro // 4), a.bf16, dev, grad_ckpt=grad_ckpt)
                microdiff = rel_diff(g1, g_sub)
            else:
                rows.append(rec)
            del ep, env

        comparison[shape] = dict(
            batch=b,
            groups=int(a.groups),
            steps=int(a.steps),
            micro=micro,
            noise_hold=int(a.noise_hold),
            grad_ckpt=grad_ckpt,
            speed_ratio=round(statistics.median(z["ordinary_s"] / max(z["shared_s"], 1e-12) for z in rows), 4) if rows else 1.0,
            max_relative_gradient=max(z["relative_grad"] for z in rows) if rows else 0.0,
            micro_relative=microdiff,
            max_parameter_difference=max(z["max_param_delta"] for z in rows) if rows else 0.0,
            max_replay=max(z["max_replay"] for z in rows) if rows else 0.0,
            raw=rows,
        )
        print(shape, {k: v for k, v in comparison[shape].items() if k != "raw"}, flush=True)

    payload = dict(
        hw=device_info(dev),
        model_name=model_name(net.cfg),
        params=model_size(net.cfg),
        config=net.cfg.to_dict(),
        amp=bool(a.bf16),
        grad_ckpt=grad_ckpt,
        comparison=comparison,
    )
    if a.out:
        write_text_atomic(Path(a.out), json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


# ===========================================================================
# 2. Subcommand: profile (GPU/CPU throughput & VRAM sweep across all shapes)
# ===========================================================================
def _profile_single(a: argparse.Namespace, shape: str, b: int, micro: int, dev: str) -> dict[str, Any]:
    grad_ckpt = bool(getattr(a, "grad_ckpt", False))
    r_dim = getattr(a, "r_dim", None)
    cfg = _make_m4_config(
        size=a.size,
        window=a.window,
        patch=a.patch,
        refresh=a.refresh,
        fast=a.fast,
        deadband=a.deadband,
        archive=a.archive,
        r_dim=r_dim,
        grad_ckpt=grad_ckpt,
    )
    gpu = dev == "cuda"
    amp = bool(gpu and (not a.fp32) and torch.cuda.is_bf16_supported())
    torch.manual_seed(271828)
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    net = DirectPolicy(cfg).to(dev)
    ckpt_mode = _enable_grad_checkpointing(net) if grad_ckpt else "off"
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-4, weight_decay=0.006, betas=(0.9, 0.98), fused=gpu)
    use_shared = bool(a.shared and cfg.archive > 0)
    target = segment if use_shared else net
    replay = torch.compile(target, dynamic=False) if a.compile else target
    step_fn = shared_update if use_shared else update

    def mark() -> Any:
        if gpu:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def elapsed(x: Any, y: Any) -> float:
        return x.elapsed_time(y) * 0.001 if gpu else float(y - x)

    if gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    results = []
    env_cls_name = ""
    for it in range(int(a.warmup) + int(a.timed)):
        wall = time.perf_counter()
        x = mark()
        env = _build_shape_env(cfg, shape, b, int(a.steps), 170900 + it, dev, regime=a.regime, prior=a.prior, history="random")
        env_cls_name = type(env).__name__
        y = mark()
        ep = roll(net, env, int(a.steps), int(a.groups), 393401 + it, 0.22, amp=amp, noise_hold=int(a.noise_hold))
        z = mark()
        ok = (ep["ok"].amax(-1) > 0).sum()
        s = step_fn(net, ep, opt, **_step_fn_kwargs(step_fn, amp=amp, micro=micro, model_fn=replay, grad_ckpt=grad_ckpt))
        u = mark()
        if gpu:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - wall
        results.append(
            dict(
                elapsed_s=round(wall_s, 6),
                prefix_s=round(elapsed(x, y), 6),
                act_sim_s=round(elapsed(y, z), 6),
                backward_update_s=round(elapsed(z, u), 6),
                live=int(round(float(s[2].item()))),
                writable_ticks=int(ok.item()),
                J=round(float(s[0].item()), 6),
                trips=int(round(float(s[1].item()) * b * int(a.groups))),
                replay_error=float(s[-1].item()),
            )
        )
        del ep, env

    total = time.perf_counter() - t0
    tail = results[int(a.warmup) :]
    seconds = max(sum(r["elapsed_s"] for r in tail), 1e-12)
    live = sum(r["live"] for r in tail)
    effective = sum(r["writable_ticks"] for r in tail)
    physical = b * int(a.timed)
    out: dict[str, Any] = dict(
        status="ok",
        shape=shape,
        env_class=env_cls_name,
        batch=b,
        micro=micro,
        bf16=amp,
        shared=use_shared,
        grad_ckpt=grad_ckpt,
        grad_ckpt_mode=ckpt_mode,
        r_dim=int(getattr(net, "r", 0)),
        requested_r_dim=int(r_dim) if r_dim is not None else None,
        model_name=model_name(cfg),
        params=model_size(cfg),
        cold_s=round(results[0]["elapsed_s"], 5),
        all_s=round(total, 5),
        hot_s=round(seconds, 5),
        hot_live_per_s=round(live / seconds, 2),
        hot_writable_per_s=round(effective / seconds, 2),
        base_units_per_s=round(physical / seconds, 3),
        siblings=int(a.groups),
        full_run_live_per_s=round(sum(r["live"] for r in results) / max(total, 1e-12), 2),
        hot_trips=sum(r["trips"] for r in tail),
        max_replay=max(r["replay_error"] for r in results),
        sections_s={
            k: round(statistics.mean(r[k] for r in tail), 6)
            for k in ("prefix_s", "act_sim_s", "backward_update_s")
        },
        peak_alloc_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 4) if gpu else None,
        peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 4) if gpu else None,
        raw=results,
    )
    if a.cu_per_hour and effective > 0:
        out["hot_est_cu_per_million_writable"] = round(1e6 * seconds * float(a.cu_per_hour) / (3600.0 * effective), 5)
    return out


def run_profile(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")
    if min(a.timed, a.warmup, a.steps, a.refresh) < 1 or a.groups < 2 or a.steps % a.refresh != 0:
        raise ValueError("Invalid steps/refresh/groups/warmup/timed parameters")
    out_path = Path(a.out) if a.out else None
    if out_path is not None and out_path.exists() and not a.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite or choose a new --out")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    hardware = device_info(dev)
    hardware["cpus"] = os.cpu_count()
    if out_path is not None:
        hardware["free_disk_GiB"] = round(shutil.disk_usage(out_path.parent).free / 2**30, 3)
    try:
        import triton

        hardware["triton"] = str(triton.__version__)
    except ImportError:
        hardware["triton"] = None

    report: dict[str, Any] = dict(
        hw=hardware,
        config={k: v for k, v in vars(a).items() if k not in ("out", "command")},
        rows=[],
    )
    print(json.dumps(hardware, allow_nan=False), flush=True)

    for item in a.cases.split(","):
        shape, b_str, micro_str = item.strip().split(":")
        b, micro = int(b_str), int(micro_str)
        if min(b, micro) < 1:
            raise ValueError(f"Invalid case spec: {item!r}")
        try:
            row = _profile_single(a, shape, b, micro, dev)
        except torch.cuda.OutOfMemoryError:
            row = dict(status="oom", shape=shape, batch=b, micro=micro)
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        report["rows"].append(row)
        print({k: v for k, v in row.items() if k != "raw"}, flush=True)
        if out_path is not None:
            write_text_atomic(out_path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


# ===========================================================================
# 3. Subcommand: eval (Full 6-pillar, 8-metric M.4 benchmark + 161-PI + multi-seed)
# ===========================================================================
def _parse_actor_args(actor: str, actors: Optional[Sequence[str]]) -> list[str]:
    paths: list[str] = []
    if actor:
        for part in str(actor).split(","):
            p = part.strip()
            if p and p not in paths:
                paths.append(p)
    if actors:
        for item in actors:
            for part in str(item).split(","):
                p = part.strip()
                if p and p not in paths:
                    paths.append(p)
    if not paths:
        raise ValueError("Provide at least one checkpoint via --actor or --actors")
    return paths


@torch.inference_mode()
def _measure_step_latency(net: DirectPolicy, shapes: Sequence[tuple[int, int]], ticks: int = 64) -> dict[str, Any]:
    """Measure single-unit online step latency (`archive`, `refresh`, `readout`, `mean_step_ms`) on CPU."""
    cpu_net = copy.deepcopy(net).to("cpu").eval()
    cfg = cpu_net.cfg
    w = cfg.window
    out: dict[str, Any] = {}
    for c, m in shapes:
        env = Field(cfg, b=1, c=c, m=m, seed=M4_EVAL_SEED_BASE + 99900 + c * 31 + m, device="cpu", regime="shift", steps=ticks, prior="mixed")
        ep = roll(cpu_net, env, ticks, 1, 661, 0.0)
        t_arc0 = time.perf_counter()
        old = cpu_net.archive_edges(ep["archive"], env.dt, env.prior) if ep["archive"] is not None else None
        arc_ms = (time.perf_counter() - t_arc0) * 1e3
        tape = ep["tape"]
        refresh_ms: list[float] = []
        readout_ms: list[float] = []
        all_ms: list[float] = []
        ctx = None
        for k in range(ticks):
            t0 = time.perf_counter()
            if k % cfg.refresh == 0:
                age_k = archive_ages_at_tick(old.shape[1], w, env.dt, elapsed_steps=k) if old is not None else None
                ctx = cpu_net.context(tape[:, k : k + w + 1], env.dt, env.prior, old, archive_age_s=age_k)
            fast = fast_inputs(tape[:, k + w - cfg.fast : k + w + 1], env.spec, c)
            _ = decode(cpu_net.act(ctx, fast[:, None])[:, 0], cfg.deadband)
            dt_ms = (time.perf_counter() - t0) * 1e3
            all_ms.append(dt_ms)
            (refresh_ms if k % cfg.refresh == 0 else readout_ms).append(dt_ms)
        out[f"{c}x{m}"] = dict(
            archive_ms=round(arc_ms, 4),
            refresh_p50_ms=round(float(np.quantile(refresh_ms, 0.50)), 4) if refresh_ms else 0.0,
            refresh_p95_ms=round(float(np.quantile(refresh_ms, 0.95)), 4) if refresh_ms else 0.0,
            readout_p50_ms=round(float(np.quantile(readout_ms, 0.50)), 4) if readout_ms else 0.0,
            readout_p95_ms=round(float(np.quantile(readout_ms, 0.95)), 4) if readout_ms else 0.0,
            mean_step_ms=round(float(np.mean(all_ms)), 4) if all_ms else 0.0,
        )
    return out


def _summarize_method_arrays(
    metric_stack: dict[str, np.ndarray],
    *,
    latency_ms: float,
) -> dict[str, Any]:
    """Summarize `(n_seeds, n_units)` metric arrays into all 8 required metrics + per-seed & primary stats."""
    j_arr = metric_stack["J"]
    trip_arr = metric_stack["trip_rate"]
    stats: dict[str, Any] = {}
    for key, arr in metric_stack.items():
        stats[key] = round(float(arr.mean()), 7)
    stats["trip"] = stats["trip_rate"]
    stats["tail10"] = tail10_mean(j_arr)
    stats["in_band_pct"] = round(float(metric_stack["in_band"].mean() * 100.0), 3)
    stats["latency_ms"] = round(float(latency_ms), 4)
    per_seed_j = [round(float(row.mean()), 7) for row in j_arr]
    per_seed_trip = [round(float(row.mean()), 7) for row in trip_arr]
    per_seed_tail10 = [tail10_mean(row) for row in j_arr]
    per_seed_trip_units = [[int(i) for i, v in enumerate(row) if float(v) > 0.5] for row in trip_arr]
    per_seed_n_trips = [len(u_list) for u_list in per_seed_trip_units]
    stats["per_seed_J"] = per_seed_j
    stats["seed_J_range"] = [min(per_seed_j), max(per_seed_j)] if per_seed_j else [0.0, 0.0]
    stats["seed_J_spread"] = round(float(max(per_seed_j) - min(per_seed_j)), 7) if len(per_seed_j) >= 2 else 0.0
    stats["per_seed_trip_rate"] = per_seed_trip
    stats["per_seed_tail10"] = per_seed_tail10
    stats["per_seed_n_trips"] = per_seed_n_trips
    stats["per_seed_trip_units"] = per_seed_trip_units
    # Primary candidate (index 0 = `--ckpt`) isolated metrics for release-audit gates (#422/#439).
    stats["primary_J"] = per_seed_j[0] if per_seed_j else 0.0
    stats["primary_tail10"] = per_seed_tail10[0] if per_seed_tail10 else 0.0
    stats["primary_trip_rate"] = per_seed_trip[0] if per_seed_trip else 0.0
    stats["primary_n_trips"] = per_seed_n_trips[0] if per_seed_n_trips else 0
    stats["primary_trip_units"] = per_seed_trip_units[0] if per_seed_trip_units else []
    n_units_primary = int(trip_arr.shape[1]) if trip_arr.ndim >= 2 else 0
    stats["primary_n_units"] = n_units_primary
    if "started_live" in metric_stack and metric_stack["started_live"].shape[0] > 0:
        stats["primary_n_started_live"] = int((metric_stack["started_live"][0] > 0.5).sum())
    else:
        stats["primary_n_started_live"] = n_units_primary
    if "event_process_trip" in metric_stack and metric_stack["event_process_trip"].shape[0] > 0:
        stats["primary_n_process_trip"] = int((metric_stack["event_process_trip"][0] > 0.5).sum())
    else:
        stats["primary_n_process_trip"] = stats["primary_n_trips"]
    if "event_numeric_fail" in metric_stack and metric_stack["event_numeric_fail"].shape[0] > 0:
        stats["primary_n_numeric_fail"] = int((metric_stack["event_numeric_fail"][0] > 0.5).sum())
    else:
        stats["primary_n_numeric_fail"] = 0
    if "event_auth_exit" in metric_stack and metric_stack["event_auth_exit"].shape[0] > 0:
        stats["primary_n_auth_exit"] = int((metric_stack["event_auth_exit"][0] > 0.5).sum())
    else:
        stats["primary_n_auth_exit"] = 0
    stats["primary_n_unplanned"] = stats["primary_n_process_trip"] + stats["primary_n_numeric_fail"]
    stats["all_finite"] = bool(all(np.isfinite(arr).all() for arr in metric_stack.values()))
    return stats


def _resolve_case_latency_ms(
    latency_table: Mapping[str, Mapping[str, Any]],
    c: int,
    m: int,
    measured_fallback_ms: float,
) -> float:
    tag = f"{c}x{m}"
    if tag in latency_table:
        return float(latency_table[tag].get("mean_step_ms", measured_fallback_ms))
    if latency_table:
        # Match nearest channel count N = C + M from measured CPU latency shapes if available.
        target_n = c + m
        best_val = None
        best_dist = 10**9
        for k, entry in latency_table.items():
            if "x" in k:
                kc, km = (int(p) for p in k.split("x", 1))
                dist = abs((kc + km) - target_n)
                if dist < best_dist:
                    best_dist = dist
                    best_val = float(entry.get("mean_step_ms", measured_fallback_ms))
        if best_val is not None:
            return best_val
    return float(measured_fallback_ms)


@torch.no_grad()
def run_eval(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    actor_paths = _parse_actor_args(getattr(a, "actor", ""), getattr(a, "actors", None))
    nets = [load_m4_actor(p, device=dev) for p in actor_paths]
    cfg = nets[0].cfg
    for idx, other in enumerate(nets[1:], start=1):
        if other.cfg != cfg:
            raise ValueError(f"Actor {idx} config {other.cfg} differs from actor 0 config {cfg}")

    pi_grid = "expanded" if (getattr(a, "expanded_pi", False) or getattr(a, "pi_grid", "standard") == "expanded") else "standard"
    amp = bool(dev == "cuda" and (not a.fp32) and torch.cuda.is_bf16_supported())
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in a.only.split(",") if x.strip()} if a.only else None

    latency: dict[str, Any] = {}
    if not a.skip_latency:
        lat_shapes = [tuple(int(x) for x in s.split("x")) for s in a.latency_shapes.split(",") if s.strip()]
        latency = _measure_step_latency(nets[0], lat_shapes, ticks=min(int(a.steps), 64))

    eval_seed_offset = int(getattr(a, "eval_seed_offset", 0) or 0)
    if eval_seed_offset < 0:
        raise ValueError(f"eval_seed_offset must be >= 0, got {eval_seed_offset}")
    from aio.m4.eval_envs import assert_seed_split as _assert_seed_split

    all_cases = [
        dataclass_replace(c, seed=int(c.seed) + eval_seed_offset)
        for c in _collect_eval_cases()
    ]
    for _c in all_cases:
        _assert_seed_split(int(_c.seed), "eval", context=f"run_eval:{_c.name}")
    known_case_names = {c.name for c in all_cases}
    unknown_only_cases = sorted(only_set - known_case_names) if only_set is not None else []
    resolved_eval_seeds = [
        dict(name=c.name, family=c.family, seed=int(c.seed))
        for c in all_cases
        if (only_set is None or c.name in only_set)
    ]
    bench_summary: dict[str, Any] = {}
    paired_summary: dict[str, Any] = {}
    unit_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    pillar_records: dict[str, list[dict[str, Any]]] = {p: [] for p in CANONICAL_PILLARS}

    for case in all_cases:
        if only_set is not None and case.name not in only_set:
            continue
        p_canon = canonical_pillar(case.pillar)

        if case.family == "pair":
            if case.where == "archive" and cfg.archive == 0:
                paired_summary[case.name] = dict(pillar=p_canon, task=case.task, where=case.where, status="skipped_no_archive")
                continue
            max_lag = 4 if case.task == "sign" else max(case.lag_pair)
            min_w = max(80 if max_lag >= 48 else 0, max_lag + 6 + cfg.fast + 4)
            if cfg.window < min_w:
                paired_summary[case.name] = dict(
                    pillar=p_canon, task=case.task, where=case.where, lag_pair=list(case.lag_pair), status=f"skipped_window_lt_{min_w}"
                )
                continue

            n_pairs = max(2, int(a.pair_n))
            p_steps = int(a.pair_steps)
            if max_lag >= 48:
                p_steps = max(p_steps, max_lag + 16)
            views_j: dict[str, np.ndarray] = {}
            views_j_pos: dict[str, np.ndarray] = {}
            views_j_neg: dict[str, np.ndarray] = {}
            entry: dict[str, Any] = dict(
                pillar=p_canon,
                task=case.task,
                where=case.where,
                lag_pair=list(case.lag_pair),
                seed=case.seed,
                n_pairs=n_pairs,
                n_seeds=len(nets),
                steps=p_steps,
                deadband=round(float(cfg.deadband), 6),
                views={},
            )
            if case.task == "delay":
                entry["note_416"] = "PairRig delay view='told' equals 'flat' (sign is already public); see delay_choice_* for decision-separating delay eval."
            pair_views: list[str] = ["right", "wrong", "flat", "told"]
            if case.where == "archive":
                pair_views.extend(["no_archive", "fast_suffix_only"])
            for view in pair_views:
                seed_metrics: dict[str, list[np.ndarray]] = {}
                seed_pair_j: list[np.ndarray] = []
                seed_pos_j: list[np.ndarray] = []
                seed_neg_j: list[np.ndarray] = []
                seed_dir: list[float] = []
                seed_zero: list[float] = []
                seed_per_side: list[dict[str, Any]] = []
                step_lat_ms_list: list[float] = []
                for s_idx, net in enumerate(nets):
                    base_view = "right" if view in ("no_archive", "fast_suffix_only") else view
                    env = PairRig(
                        cfg,
                        n=n_pairs,
                        steps=p_steps,
                        seed=case.seed,
                        task=case.task,
                        where=case.where,
                        view=base_view,
                        device=dev,
                        lag_pair=case.lag_pair,
                    )
                    if view == "no_archive":
                        env.archive = None
                    hist_mode_p = "empty" if view == "fast_suffix_only" else "truth"
                    t0_r = time.perf_counter()
                    ep = roll(net, env, p_steps, 1, case.seed + 1, 0.0, amp=amp, history=hist_mode_p)
                    dt_ms_step = (time.perf_counter() - t0_r) * 1e3 / max(1, p_steps * 2 * n_pairs)
                    step_lat_ms_list.append(dt_ms_step)
                    m_np = _extract_episode_metrics(ep, cfg)
                    for mk, mv in m_np.items():
                        seed_metrics.setdefault(mk, []).append(mv)
                    action0 = ep["cmd"][:, 0, 0]
                    correct = (action0 * env.target[:, 0] * env.sign) > 0
                    j_pair = m_np["J"].reshape(n_pairs, 2).mean(axis=1)
                    seed_pair_j.append(j_pair)
                    if case.task == "sign":
                        sign_np = env.sign.detach().cpu().numpy()
                        j_mat = m_np["J"].reshape(n_pairs, 2)
                        s_mat = sign_np.reshape(n_pairs, 2)
                        j_pos = np.where(s_mat[:, 0] > 0, j_mat[:, 0], j_mat[:, 1])
                        j_neg = np.where(s_mat[:, 0] < 0, j_mat[:, 0], j_mat[:, 1])
                        seed_pos_j.append(j_pos)
                        seed_neg_j.append(j_neg)
                        from aio.m4.eval_envs import _per_side_pair_metrics as _pspm

                        seed_per_side.append(_pspm(ep, env, float(cfg.deadband)))
                    seed_dir.append(float(correct.float().mean().item()))
                    seed_zero.append(float((action0 == 0).float().mean().item()))
                    for idx_u in range(2 * n_pairs):
                        paired_rows.append(
                            dict(
                                case=case.name,
                                pillar=p_canon,
                                actor_idx=s_idx,
                                task=case.task,
                                where=case.where,
                                view=view,
                                pair=idx_u // 2,
                                lag=int(env.lag[idx_u].item()),
                                gain=round(float(env.gain[idx_u].item()), 6),
                                action0=round(float(action0[idx_u].item()), 6),
                                right_direction=int(correct[idx_u].item()),
                                J=round(float(m_np["J"][idx_u]), 8),
                            )
                        )
                    del ep, env

                pair_j_stack = np.stack(seed_pair_j, axis=0)  # (n_seeds, n_pairs)
                views_j[view] = pair_j_stack
                if seed_pos_j:
                    views_j_pos[view] = np.stack(seed_pos_j, axis=0)
                    views_j_neg[view] = np.stack(seed_neg_j, axis=0)
                metric_stack = {mk: np.stack(vals, axis=0) for mk, vals in seed_metrics.items()}
                lat_view = _resolve_case_latency_ms(latency, 1, 1, float(np.mean(step_lat_ms_list)))
                v_stats = _summarize_method_arrays(metric_stack, latency_ms=lat_view)
                v_stats["right_direction"] = round(float(np.mean(seed_dir)), 6)
                v_stats["primary_right_direction"] = round(float(seed_dir[0]), 6)
                v_stats["zero"] = round(float(np.mean(seed_zero)), 6)
                if seed_per_side:
                    ps0 = seed_per_side[0]
                    for pk in (
                        "J_pos",
                        "J_neg",
                        "travel_pos",
                        "travel_neg",
                        "first_tick_dir_pos",
                        "first_tick_dir_neg",
                        "both_sides_first_tick_dir_rate",
                        "ever_moved_pos_rate",
                        "ever_moved_neg_rate",
                        "ever_moved_both_rate",
                        "end4_in_band_pos_rate",
                        "end4_in_band_neg_rate",
                        "end4_in_band_both_rate",
                        "touched_band_pos_rate",
                        "touched_band_neg_rate",
                        "touched_band_rate",
                    ):
                        v_stats[pk] = round(float(np.mean([ps[pk] for ps in seed_per_side])), 6)
                        v_stats[f"primary_{pk}"] = ps0[pk]
                    for tk in ("first_effective_move_tick_pos_mean", "first_effective_move_tick_neg_mean"):
                        vals_t = [ps[tk] for ps in seed_per_side if ps[tk] is not None]
                        v_stats[tk] = round(float(np.mean(vals_t)), 4) if vals_t else None
                        v_stats[f"primary_{tk}"] = ps0[tk]
                entry["views"][view] = v_stats

            for comp in ("wrong", "flat"):
                entry[f"J_right_minus_{comp}"] = paired_bootstrap_summary(views_j["right"] - views_j[comp])
                entry[f"primary_J_right_minus_{comp}"] = paired_bootstrap_summary(views_j["right"][0:1] - views_j[comp][0:1])
            if case.task == "sign" and "right" in views_j_pos and "flat" in views_j_pos:
                d_pos = views_j_pos["right"] - views_j_pos["flat"]
                d_neg = views_j_neg["right"] - views_j_neg["flat"]
                entry["J_pos_right_minus_flat"] = paired_bootstrap_summary(d_pos)
                entry["primary_J_pos_right_minus_flat"] = paired_bootstrap_summary(d_pos[0:1])
                entry["J_neg_right_minus_flat"] = paired_bootstrap_summary(d_neg)
                entry["primary_J_neg_right_minus_flat"] = paired_bootstrap_summary(d_neg[0:1])
                both_ben_all = (d_pos < -1e-6) & (d_neg < -1e-6)
                entry["both_sides_benefit_vs_flat_rate"] = round(float(both_ben_all.mean()), 6)
                entry["primary_both_sides_benefit_vs_flat_rate"] = round(float(both_ben_all[0].mean()), 6)
            entry["J_wrong_minus_flat"] = paired_bootstrap_summary(views_j["wrong"] - views_j["flat"])
            entry["primary_J_wrong_minus_flat"] = paired_bootstrap_summary(views_j["wrong"][0:1] - views_j["flat"][0:1])
            if "no_archive" in views_j:
                for comp in ("no_archive", "fast_suffix_only"):
                    diff_arr = views_j["right"] - views_j[comp]
                    entry[f"J_right_minus_{comp}"] = paired_bootstrap_summary(diff_arr)
                    entry[f"primary_J_right_minus_{comp}"] = paired_bootstrap_summary(
                        views_j["right"][0:1] - views_j[comp][0:1]
                    )
                    entry[f"right_wins_vs_{comp}"] = dict(
                        wins=int((diff_arr[0] < -1e-6).sum()),
                        n_pairs=int(diff_arr.shape[1]),
                        win_rate=round(float((diff_arr[0] < -1e-6).mean()), 6),
                    )
                entry["J_flat_minus_no_archive"] = paired_bootstrap_summary(views_j["flat"] - views_j["no_archive"])
            paired_summary[case.name] = entry
            pillar_records.setdefault(p_canon, []).append(
                dict(case=case.name, kind="pair", stats=entry["views"]["right"], vs_pi=None, vs_pi_budget=None)
            )
            print(
                f"[pair] {case.name:22s} right={entry['views']['right']['J']:.5f} "
                f"flat={entry['views']['flat']['J']:.5f} wrong={entry['views']['wrong']['J']:.5f} "
                f"dir={entry['views']['right']['right_direction']:.3f}",
                flush=True,
            )
            continue

        if case.family in ("delay_choice", "delay_commit"):
            task_tag = case.family
            if case.where == "archive" and cfg.archive == 0:
                paired_summary[case.name] = dict(pillar=p_canon, task=task_tag, where=case.where, status="skipped_no_archive")
                continue
            max_lag = max(case.lag_pair)
            min_w = (max_lag + 4 + cfg.fast + 3) if case.family == "delay_commit" else (max_lag + 6 + cfg.fast + 4)
            if cfg.window < min_w:
                paired_summary[case.name] = dict(
                    pillar=p_canon, task=task_tag, where=case.where, lag_pair=list(case.lag_pair), status=f"skipped_window_lt_{min_w}"
                )
                continue

            rig_cls = DelayCommitRig if case.family == "delay_commit" else DelayChoiceRig
            n_pairs = max(2, int(a.pair_n))
            p_steps = 48 if int(a.pair_steps) == 40 else int(a.pair_steps)
            t_first_disc = int(case.lag_pair[0]) + 1
            deadline_val = 8 if case.family == "delay_commit" else 10
            views_j_dc: dict[str, np.ndarray] = {}
            cmd_pre_fb_by_view: dict[str, np.ndarray] = {}
            entry_dc: dict[str, Any] = dict(
                pillar=p_canon,
                task=task_tag,
                where=case.where,
                lag_pair=list(case.lag_pair),
                t_first_disc=t_first_disc,
                deadline=deadline_val,
                seed=case.seed,
                n_pairs=n_pairs,
                n_seeds=len(nets),
                steps=p_steps,
                views={},
                baselines={},
            )
            # Diagnostic comparators (#416, #426):
            #   1) CumGainBaseline (order-invariant timing-blind baseline)
            #   2) FeedbackOnlyDelayBaseline (zero-history post-takeover feedback diagnostic)
            #   3) DelayAwareHeuristic (delay-aware operating heuristic; NOT a convex upper bound)
            base_j_arrays: dict[str, np.ndarray] = {}
            for b_tag, b_view, b_fn_factory, b_role in (
                ("cum_gain_right", "right", cum_gain_baseline, "order_invariant_cum_gain_baseline"),
                ("cum_gain_wrong", "wrong", cum_gain_baseline, "order_invariant_cum_gain_baseline"),
                ("cum_gain_flat", "flat", cum_gain_baseline, "order_invariant_cum_gain_baseline"),
                ("feedback_only_right", "right", feedback_only_delay_baseline, "zero_history_post_takeover_feedback_diagnostic"),
                ("feedback_only_wrong", "wrong", feedback_only_delay_baseline, "zero_history_post_takeover_feedback_diagnostic"),
                ("feedback_only_flat", "flat", feedback_only_delay_baseline, "zero_history_post_takeover_feedback_diagnostic"),
                ("delay_aware_heuristic", "right", delay_aware_heuristic, "delay_aware_heuristic_not_convex_upper_bound"),
            ):
                b_env = rig_cls(
                    cfg, n=n_pairs, steps=p_steps, seed=case.seed, where=case.where, view=b_view, device=dev, lag_pair=case.lag_pair
                )
                b_res = _rollout_delay_baseline(b_env, b_fn_factory(), steps=p_steps)
                j_unit = b_res["J"]
                base_j_arrays[b_tag] = j_unit.reshape(n_pairs, 2).mean(axis=1)
                entry_dc["baselines"][b_tag] = dict(
                    role=b_role,
                    J=round(float(j_unit.mean()), 7),
                    J_fast=round(float(j_unit[::2].mean()), 7),
                    J_slow=round(float(j_unit[1::2].mean()), 7),
                    tail10=tail10_mean(j_unit),
                    travel=round(float(b_res["travel"].mean()), 6),
                    econ_cost=round(float(b_res["econ_cost"].mean()), 6),
                    pre_feedback_separation=round(float(b_res["pre_feedback_separation"]), 6),
                    pre_deadline_backup_alloc=round(float(b_res["pre_deadline_backup_alloc"]), 6),
                    mv1_pre_feedback_fast=round(float(b_res["mv1_pre_feedback_fast"]), 6),
                    mv1_pre_feedback_slow=round(float(b_res["mv1_pre_feedback_slow"]), 6),
                )
            # Backward-compatible alias clearly annotated as heuristic (NOT a convex upper bound; #426)
            entry_dc["baselines"]["oracle_delay_upper"] = dict(
                entry_dc["baselines"]["delay_aware_heuristic"],
                deprecated_alias_for="delay_aware_heuristic",
            )
            entry_dc["baselines"]["cum_gain_max_right_minus_wrong"] = round(
                float(np.abs(base_j_arrays["cum_gain_right"] - base_j_arrays["cum_gain_wrong"]).max()), 9
            )
            entry_dc["baselines"]["feedback_only_max_right_minus_wrong"] = round(
                float(np.abs(base_j_arrays["feedback_only_right"] - base_j_arrays["feedback_only_wrong"]).max()), 9
            )
            entry_dc["baselines"]["feedback_only_max_right_minus_flat"] = round(
                float(np.abs(base_j_arrays["feedback_only_right"] - base_j_arrays["feedback_only_flat"]).max()), 9
            )

            pre_fb_t = min(p_steps, t_first_disc)
            dc_view_list: list[str] = ["right", "wrong", "flat", "told"]
            if case.where == "archive":
                dc_view_list.extend(["no_archive", "fast_suffix_only"])
            for view in dc_view_list:
                seed_metrics = {}
                seed_pair_j = []
                seed_pre_fb_sep: list[float] = []
                seed_pre_dl_alloc: list[float] = []
                seed_mv1_fb_fast: list[float] = []
                seed_mv1_fb_slow: list[float] = []
                seed_mv1_fast: list[float] = []
                seed_mv1_slow: list[float] = []
                seed_cmd_pre_fb: list[np.ndarray] = []
                step_lat_ms_list = []
                for s_idx, net in enumerate(nets):
                    base_view = "right" if view in ("no_archive", "fast_suffix_only") else view
                    env = rig_cls(
                        cfg, n=n_pairs, steps=p_steps, seed=case.seed, where=case.where, view=base_view, device=dev, lag_pair=case.lag_pair
                    )
                    if view == "no_archive":
                        env.archive = None
                    hist_mode_dc = "empty" if view == "fast_suffix_only" else "truth"
                    t0_r = time.perf_counter()
                    ep = roll(net, env, p_steps, 1, case.seed + 1, 0.0, amp=amp, history=hist_mode_dc)
                    dt_ms_step = (time.perf_counter() - t0_r) * 1e3 / max(1, p_steps * 2 * n_pairs)
                    step_lat_ms_list.append(dt_ms_step)
                    m_np = _extract_episode_metrics(ep, cfg)
                    for mk, mv in m_np.items():
                        seed_metrics.setdefault(mk, []).append(mv)
                    j_pair = m_np["J"].reshape(n_pairs, 2).mean(axis=1)
                    seed_pair_j.append(j_pair)

                    # Disaggregate pre-feedback separation (ticks 0..t_first_disc-1, strictly BEFORE
                    # fast/slow PV feedback diverges) vs pre-deadline backup allocation (0..deadline-1; #426).
                    u1_seq = ep["tape"][:, cfg.window + 1 : cfg.window + 1 + p_steps, 2, 0].abs().cpu().numpy()
                    u1_fb = u1_seq[:, :pre_fb_t].mean(axis=1)
                    u1_fb_fast = u1_fb[::2]
                    u1_fb_slow = u1_fb[1::2]
                    seed_mv1_fb_fast.append(float(u1_fb_fast.mean()))
                    seed_mv1_fb_slow.append(float(u1_fb_slow.mean()))
                    seed_pre_fb_sep.append(float((u1_fb_slow > u1_fb_fast + 1e-6).mean()))

                    early_t = min(p_steps, int(env.deadline))
                    u1_early = u1_seq[:, :early_t].mean(axis=1)
                    u1_fast = u1_early[::2]
                    u1_slow = u1_early[1::2]
                    seed_mv1_fast.append(float(u1_fast.mean()))
                    seed_mv1_slow.append(float(u1_slow.mean()))
                    seed_pre_dl_alloc.append(float((u1_slow > u1_fast + 1e-6).mean()))
                    seed_cmd_pre_fb.append(ep["cmd"][:, :pre_fb_t, :].detach().cpu().numpy().astype(np.float64))

                    for idx_u in range(2 * n_pairs):
                        paired_rows.append(
                            dict(
                                case=case.name,
                                pillar=p_canon,
                                actor_idx=s_idx,
                                task=task_tag,
                                where=case.where,
                                view=view,
                                pair=idx_u // 2,
                                lag=int(env.lag[idx_u].item()),
                                gain=1.0,
                                action0=round(float(ep["cmd"][idx_u, 0, 1].item()), 6),
                                right_direction=int(u1_slow[idx_u // 2] > u1_fast[idx_u // 2] + 1e-6),
                                J=round(float(m_np["J"][idx_u]), 8),
                            )
                        )
                    del ep, env

                pair_j_stack = np.stack(seed_pair_j, axis=0)
                views_j_dc[view] = pair_j_stack
                cmd_pre_fb_by_view[view] = np.stack(seed_cmd_pre_fb, axis=0)
                metric_stack = {mk: np.stack(vals, axis=0) for mk, vals in seed_metrics.items()}
                lat_view = _resolve_case_latency_ms(latency, 1, 2, float(np.mean(step_lat_ms_list)))
                v_stats = _summarize_method_arrays(metric_stack, latency_ms=lat_view)
                v_stats["pre_feedback_separation"] = round(float(np.mean(seed_pre_fb_sep)), 6)
                v_stats["primary_pre_feedback_separation"] = round(float(seed_pre_fb_sep[0]), 6)
                v_stats["pre_deadline_backup_alloc"] = round(float(np.mean(seed_pre_dl_alloc)), 6)
                v_stats["primary_pre_deadline_backup_alloc"] = round(float(seed_pre_dl_alloc[0]), 6)
                # Legacy alias retained for backward compatibility (equals pre_deadline_backup_alloc)
                v_stats["right_direction"] = v_stats["pre_deadline_backup_alloc"]
                v_stats["primary_right_direction"] = v_stats["primary_pre_deadline_backup_alloc"]
                v_stats["mv1_pre_feedback_fast"] = round(float(np.mean(seed_mv1_fb_fast)), 6)
                v_stats["mv1_pre_feedback_slow"] = round(float(np.mean(seed_mv1_fb_slow)), 6)
                v_stats["mv1_pre_feedback_gap"] = round(float(np.mean(seed_mv1_fb_slow) - np.mean(seed_mv1_fb_fast)), 6)
                v_stats["mv1_early_fast"] = round(float(np.mean(seed_mv1_fast)), 6)
                v_stats["mv1_early_slow"] = round(float(np.mean(seed_mv1_slow)), 6)
                v_stats["mv1_separation_gap"] = round(float(np.mean(seed_mv1_slow) - np.mean(seed_mv1_fast)), 6)
                entry_dc["views"][view] = v_stats

            # Pre-feedback swap/flat/no_archive action-shift diagnostics (ticks 0..t_first_disc-1; #426, #434)
            delta_pairs = [("pre_feedback_swap_delta", "wrong"), ("pre_feedback_flat_delta", "flat")]
            if "no_archive" in cmd_pre_fb_by_view:
                delta_pairs.append(("pre_feedback_no_archive_delta", "no_archive"))
            for tag_d, comp_v in delta_pairs:
                diff_cmd = np.abs(cmd_pre_fb_by_view["right"] - cmd_pre_fb_by_view[comp_v])
                diff_p = diff_cmd[0]
                entry_dc[tag_d] = dict(
                    mean_abs_cmd_delta=round(float(diff_cmd.mean()), 6),
                    max_abs_cmd_delta=round(float(diff_cmd.max()), 6),
                    mean_abs_mv1_delta=round(float(diff_cmd[..., 1].mean()), 6),
                    max_abs_mv1_delta=round(float(diff_cmd[..., 1].max()), 6),
                    primary_mean_abs_cmd_delta=round(float(diff_p.mean()), 6),
                    primary_max_abs_cmd_delta=round(float(diff_p.max()), 6),
                )

            for comp in ("wrong", "flat"):
                entry_dc[f"J_right_minus_{comp}"] = paired_bootstrap_summary(views_j_dc["right"] - views_j_dc[comp])
                entry_dc[f"primary_J_right_minus_{comp}"] = paired_bootstrap_summary(
                    views_j_dc["right"][0:1] - views_j_dc[comp][0:1]
                )
            if "no_archive" in views_j_dc:
                for comp in ("no_archive", "fast_suffix_only"):
                    diff_arr = views_j_dc["right"] - views_j_dc[comp]
                    entry_dc[f"J_right_minus_{comp}"] = paired_bootstrap_summary(diff_arr)
                    entry_dc[f"primary_J_right_minus_{comp}"] = paired_bootstrap_summary(
                        views_j_dc["right"][0:1] - views_j_dc[comp][0:1]
                    )
                    entry_dc[f"right_wins_vs_{comp}"] = dict(
                        wins=int((diff_arr[0] < -1e-6).sum()),
                        n_pairs=int(diff_arr.shape[1]),
                        win_rate=round(float((diff_arr[0] < -1e-6).mean()), 6),
                    )
                entry_dc["J_flat_minus_no_archive"] = paired_bootstrap_summary(
                    views_j_dc["flat"] - views_j_dc["no_archive"]
                )
                entry_dc["archive_utility"] = dict(
                    action_changed_vs_no_archive=entry_dc["pre_feedback_no_archive_delta"]["primary_mean_abs_cmd_delta"],
                    action_changed_vs_swap=entry_dc["pre_feedback_swap_delta"]["primary_mean_abs_cmd_delta"],
                    direction_pre_feedback_right=entry_dc["views"]["right"]["primary_pre_feedback_separation"],
                    direction_pre_feedback_no_archive=entry_dc["views"]["no_archive"]["primary_pre_feedback_separation"],
                    J_right_minus_no_archive=entry_dc["primary_J_right_minus_no_archive"]["delta"],
                    right_wins_vs_no_archive=entry_dc["right_wins_vs_no_archive"],
                    travel_right_minus_no_archive=round(
                        float(entry_dc["views"]["right"]["travel"] - entry_dc["views"]["no_archive"]["travel"]), 6
                    ),
                    uninformative_flat_misuse_minus_no_archive=entry_dc["J_flat_minus_no_archive"]["delta"],
                )
            entry_dc["J_wrong_minus_flat"] = paired_bootstrap_summary(views_j_dc["wrong"] - views_j_dc["flat"])
            entry_dc["primary_J_wrong_minus_flat"] = paired_bootstrap_summary(
                views_j_dc["wrong"][0:1] - views_j_dc["flat"][0:1]
            )
            entry_dc["J_right_minus_cum_gain"] = paired_bootstrap_summary(
                views_j_dc["right"] - base_j_arrays["cum_gain_right"][None, :]
            )
            entry_dc["primary_J_right_minus_cum_gain"] = paired_bootstrap_summary(
                views_j_dc["right"][0:1] - base_j_arrays["cum_gain_right"][None, :]
            )
            entry_dc["J_right_minus_feedback_only"] = paired_bootstrap_summary(
                views_j_dc["right"] - base_j_arrays["feedback_only_right"][None, :]
            )
            entry_dc["primary_J_right_minus_feedback_only"] = paired_bootstrap_summary(
                views_j_dc["right"][0:1] - base_j_arrays["feedback_only_right"][None, :]
            )
            entry_dc["J_right_minus_delay_aware_heuristic"] = paired_bootstrap_summary(
                views_j_dc["right"] - base_j_arrays["delay_aware_heuristic"][None, :]
            )
            entry_dc["primary_J_right_minus_delay_aware_heuristic"] = paired_bootstrap_summary(
                views_j_dc["right"][0:1] - base_j_arrays["delay_aware_heuristic"][None, :]
            )
            # Retained backward-compatible alias (delay_aware_heuristic, NOT a convex upper bound)
            entry_dc["J_right_minus_oracle"] = entry_dc["J_right_minus_delay_aware_heuristic"]
            entry_dc["primary_J_right_minus_oracle"] = entry_dc["primary_J_right_minus_delay_aware_heuristic"]
            paired_summary[case.name] = entry_dc
            pillar_records.setdefault(p_canon, []).append(
                dict(case=case.name, kind=task_tag, stats=entry_dc["views"]["right"], vs_pi=None, vs_pi_budget=None)
            )
            print(
                f"[{task_tag}] {case.name:20s} right={entry_dc['views']['right']['J']:.5f} "
                f"flat={entry_dc['views']['flat']['J']:.5f} "
                f"pre_fb={entry_dc['views']['right']['pre_feedback_separation']:.3f} "
                f"pre_dl={entry_dc['views']['right']['pre_deadline_backup_alloc']:.3f} "
                f"fb_only={entry_dc['baselines']['feedback_only_right']['J']:.5f} "
                f"heur={entry_dc['baselines']['delay_aware_heuristic']['J']:.5f}",
                flush=True,
            )
            continue

        # Standard closed-loop EvalCase (Field / ThermalNetwork / HeaderBufferNetwork / IndependentTanks)
        b_case = int(a.b)
        if case.c + case.m >= 50:
            b_case = min(b_case, int(a.b_large))
        steps_case = int(a.steps)

        pi_tuning: Optional[dict[str, Any]] = None
        if case.prior != "none" and not a.skip_pi:
            # Tune PI STRICTLY on the matching DEV seed (never M4_EVAL_SEED_BASE!)
            if case.name in DEV_CASE_MAP:
                dev_seed = DEV_CASE_MAP[case.name].seed
            elif case.name in _EXTRA_DEV_SEED_MAP:
                dev_seed = _EXTRA_DEV_SEED_MAP[case.name]
            else:
                dev_seed = M4_DEV_SEED_BASE + 77777
            pi_b = min(b_case, int(a.pi_dev_b))
            pi_tuning = _tune_pi_free_and_budget(
                nets,
                case,
                steps=steps_case,
                dev_seed=dev_seed,
                b=pi_b,
                device=dev,
                pi_grid=pi_grid,
                amp=amp,
            )

        methods = ["hold", "actor", "empty", "swap"]
        if pi_tuning is not None:
            methods.append("pi")
            if pi_tuning.get("budget") is not None:
                methods.append("pi_budget")

        summ: dict[str, Any] = dict(
            pillar=p_canon,
            legacy_pillar=case.pillar,
            family=case.family,
            dims=[case.c, case.m],
            seed=case.seed,
            b=b_case,
            n_seeds=len(nets),
            steps=steps_case,
            pi=pi_tuning["free"]["params"][:2] if pi_tuning is not None else None,
            pi_tuning=pi_tuning,
            methods={},
        )
        runs: dict[str, dict[str, np.ndarray]] = {}

        for mname_eval in methods:
            is_neural = mname_eval in ("actor", "empty", "swap")
            eval_nets = nets if is_neural else [nets[0]]
            seed_metrics: dict[str, list[np.ndarray]] = {}
            step_lat_ms_list = []

            for s_idx, net in enumerate(eval_nets):
                env = _make_eval_env_with_econ(cfg, case, b=b_case, steps=steps_case, seed=case.seed, device=dev)
                if mname_eval == "hold":
                    baseline = hold_policy
                    hist_mode = "truth"
                elif mname_eval == "pi":
                    assert pi_tuning is not None
                    kp_f, ki_f, kick_f = pi_tuning["free"]["params"]
                    baseline = BumplessPI(kp_f, ki_f, kick_f)
                    hist_mode = "truth"
                elif mname_eval == "pi_budget":
                    assert pi_tuning is not None and pi_tuning["budget"] is not None
                    kp_b, ki_b, kick_b = pi_tuning["budget"]["params"]
                    baseline = BumplessPI(kp_b, ki_b, kick_b)
                    hist_mode = "truth"
                else:
                    baseline = None
                    hist_mode = mname_eval if mname_eval in ("empty", "swap") else "truth"
                t0_r = time.perf_counter()
                ep = roll(net, env, steps_case, 1, 923, 0.0, amp=(amp and baseline is None), baseline=baseline, history=hist_mode)
                dt_ms_step = (time.perf_counter() - t0_r) * 1e3 / max(1, steps_case * b_case)
                step_lat_ms_list.append(dt_ms_step)
                m_np = _extract_episode_metrics(ep, cfg)
                for mk, mv in m_np.items():
                    seed_metrics.setdefault(mk, []).append(mv)
                for u_idx in range(b_case):
                    unit_rows.append(
                        dict(
                            case=case.name,
                            pillar=p_canon,
                            actor_idx=s_idx if is_neural else 0,
                            unit=u_idx,
                            method=mname_eval,
                            seed=case.seed,
                            **{k: round(float(val[u_idx]), 9) for k, val in m_np.items()},
                        )
                    )
                del ep, env

            metric_stack = {mk: np.stack(vals, axis=0) for mk, vals in seed_metrics.items()}
            runs[mname_eval] = metric_stack
            lat_val = (
                _resolve_case_latency_ms(latency, case.c, case.m, float(np.mean(step_lat_ms_list)))
                if is_neural
                else float(np.mean(step_lat_ms_list))
            )
            summ["methods"][mname_eval] = _summarize_method_arrays(metric_stack, latency_ms=lat_val)

        for comp in methods:
            if comp == "actor":
                continue
            actor_j = runs["actor"]["J"]  # (n_seeds, b_case)
            comp_j = runs[comp]["J"]      # (n_seeds, b_case) or (1, b_case)
            summ[f"vs_{comp}"] = paired_bootstrap_summary(actor_j - comp_j)

        bench_summary[case.name] = summ
        pillar_records.setdefault(p_canon, []).append(
            dict(
                case=case.name,
                kind="closed_loop",
                stats=summ["methods"]["actor"],
                vs_pi=summ.get("vs_pi"),
                vs_pi_budget=summ.get("vs_pi_budget"),
            )
        )
        print(
            f"[{p_canon:24s}] {case.name:24s} "
            + " ".join(
                f"{m}={summ['methods'][m]['J']:.4g}(t{summ['methods'][m]['trip_rate']:.2f})"
                for m in methods
            ),
            flush=True,
        )

    pillars: dict[str, Any] = {}
    for p_name, recs in pillar_records.items():
        if not recs:
            continue
        agg: dict[str, Any] = dict(
            n_cases=len(recs),
            cases=[r["case"] for r in recs],
        )
        for mkey in REQUIRED_METRICS:
            vals = [float(r["stats"][mkey]) for r in recs if mkey in r["stats"]]
            agg[mkey] = round(float(np.mean(vals)), 6) if vals else 0.0
        # Backward-compatible aliases
        agg["mean_J"] = agg["J"]
        agg["mean_trip"] = agg["trip_rate"]
        # Cross-seed pillar range + primary candidate (index 0) isolated metrics (#422)
        n_s = len(nets)
        per_seed_p_j = [
            round(float(np.mean([r["stats"]["per_seed_J"][si] for r in recs if len(r["stats"].get("per_seed_J", [])) > si])), 6)
            for si in range(n_s)
        ]
        per_seed_p_t10 = [
            round(
                float(np.mean([r["stats"]["per_seed_tail10"][si] for r in recs if len(r["stats"].get("per_seed_tail10", [])) > si])),
                6,
            )
            for si in range(n_s)
        ]
        agg["per_seed_J"] = per_seed_p_j
        agg["per_seed_tail10"] = per_seed_p_t10
        agg["primary_J"] = per_seed_p_j[0] if per_seed_p_j else agg["J"]
        agg["primary_tail10"] = per_seed_p_t10[0] if per_seed_p_t10 else agg["tail10"]
        agg["seed_J_range"] = [min(per_seed_p_j), max(per_seed_p_j)] if per_seed_p_j else [0.0, 0.0]
        vs_pi_deltas = [float(r["vs_pi"]["delta"]) for r in recs if r.get("vs_pi") is not None]
        vs_pib_deltas = [float(r["vs_pi_budget"]["delta"]) for r in recs if r.get("vs_pi_budget") is not None]
        agg["mean_vs_pi_delta"] = round(float(np.mean(vs_pi_deltas)), 6) if vs_pi_deltas else None
        agg["mean_vs_pi_budget_delta"] = round(float(np.mean(vs_pib_deltas)), 6) if vs_pib_deltas else None
        pillars[p_name] = agg

    full_report = dict(
        model_name=model_name(cfg),
        params=model_size(cfg),
        config=cfg.to_dict(),
        actor=str(actor_paths[0]),
        actors=actor_paths,
        n_seeds=len(nets),
        pi_grid=pi_grid,
        eval_seed_offset=eval_seed_offset,
        resolved_eval_seeds=resolved_eval_seeds,
        required_metrics=list(REQUIRED_METRICS),
        pillars_canonical=list(CANONICAL_PILLARS),
        pillars=pillars,
        latency_cpu_ms=latency,
        bench=bench_summary,
        paired=paired_summary,
        unknown_only_cases=unknown_only_cases,
    )
    write_text_atomic(dst / "bench.json", json.dumps(full_report, indent=2, allow_nan=False) + "\n")
    write_text_atomic(dst / "paired.json", json.dumps(paired_summary, indent=2, allow_nan=False) + "\n")
    if unit_rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(unit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(unit_rows)
        write_text_atomic(dst / "units.csv", buf.getvalue())
    if paired_rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)
        write_text_atomic(dst / "paired.csv", buf.getvalue())
    return full_report


# ===========================================================================
# 4. Subcommand: eval-hflash (Apples-to-apples AIOGym Bench comparison)
# ===========================================================================
_FROZEN_HFLASH_DEFAULTS: dict[str, tuple[int, str]] = {
    "synth-12x5": (64, "synth-12x5_n64_w1_s720.refs.json"),
    "synth-24x10": (32, "synth-24x10_n32_w1_s720.refs.json"),
    "synth-48x20": (16, "synth-48x20_n16_w1_s720.refs.json"),
    "shift-12x5": (32, "shift-12x5_n32_w1_s720.refs.json"),
    "fault-12x5": (32, "fault-12x5_n32_w1_s720.refs.json"),
    "mech-heldout": (14, "mech-heldout_n14_w1_s720.refs.json"),
    "mech-industrial": (6, "mech-industrial_n6_w1_s720.refs.json"),
    "unpaired-12x5": (64, "synth-12x5_n64_w1_s720.refs.json"),
}


def _git_short_commit() -> Optional[str]:
    """Best-effort short Git commit SHA for provenance metadata (never raises)."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _load_checkpoint_provenance(path: Path) -> dict[str, Any]:
    """Read checkpoint SHA-256, optional training step, and locked `obs_contract` metadata."""
    ckpt_sha = _file_sha256(path)
    step: Optional[int] = None
    obs_contract: Optional[Mapping[str, Any]] = None
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ck, Mapping):
            raw_oc = ck.get("obs_contract")
            if isinstance(raw_oc, Mapping):
                obs_contract = dict(raw_oc)
            for cand in (
                ck.get("step"),
                ck.get("iter"),
                (ck.get("meta") or {}).get("step") if isinstance(ck.get("meta"), Mapping) else None,
                (ck.get("meta") or {}).get("iter") if isinstance(ck.get("meta"), Mapping) else None,
                (ck.get("resume_state") or {}).get("iter") if isinstance(ck.get("resume_state"), Mapping) else None,
            ):
                if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
                    step = int(cand)
                    break
    except Exception:
        pass
    return dict(
        checkpoint_step=step,
        checkpoint_sha256=ckpt_sha,
        obs_contract=obs_contract,
    )


@torch.no_grad()
def run_eval_hflash(a: argparse.Namespace) -> dict[str, Any]:
    from aio.frozen_eval import (
        CANONICAL_8_TRACK_NAMES,
        format_bench_summary_line,
        load_eval_track_detailed,
        preflight_bench_suites,
        summarize_bench_eval,
        summarize_raw_track_result,
        verify_frozen_eval_manifest,
    )
    from hflash.bench.runner import PublicRunner
    from hflash.bench.scale import FrozenScale
    from hflash.bench.suites import build_suite_batches, get_suite
    from hflash.control.oracle import compute_frozen_oracle_anchor

    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    actor_path = Path(a.actor)
    ckpt_prov = _load_checkpoint_provenance(actor_path)
    git_commit = _git_short_commit()
    use_arc_arg = getattr(a, "use_archive_after_warmup", None)
    use_arc_opt: Optional[bool] = None if use_arc_arg is None else bool(use_arc_arg)

    ctl = AIOM4PublicController.from_checkpoint(
        actor_path,
        device=dev,
        stay=True,
        use_archive_after_warmup=use_arc_opt,
    )
    eff_use_archive = bool(ctl.use_archive_after_warmup)
    eff_obs_contract = ctl.obs_contract.to_dict()
    mname = model_name(ctl.cfg)
    suite_names = [s.strip() for s in a.suites.split(",") if s.strip()]
    if len(suite_names) != len(set(suite_names)):
        dups = sorted({s for s in suite_names if suite_names.count(s) > 1})
        raise ValueError(f"Duplicate suite names in --suites are forbidden (#554): {dups}")
    is_partial_subset = set(suite_names) != set(CANONICAL_8_TRACK_NAMES)
    results: dict[str, Any] = {}
    eval_tuples: list[tuple[str, int, str]] = []
    pack_sha256_map: dict[str, Optional[str]] = {}
    ref_sha256_map: dict[str, Optional[str]] = {}

    if a.refs_dir and bool(getattr(a, "preflight_only", False)):
        refs_dir = Path(a.refs_dir)
        for sname in suite_names:
            spec = get_suite(sname)
            base_suite = "synth-12x5" if sname == "unpaired-12x5" else sname
            def_n, def_ref = _FROZEN_HFLASH_DEFAULTS.get(sname, (spec.n_units, f"{base_suite}_n{spec.n_units}_w1_s720.refs.json"))
            n_units = int(a.n) if a.n is not None else def_n
            steps = int(a.steps) if a.steps is not None else spec.steps_per_window
            cand_refs = [
                f"{base_suite}_n{n_units}_w1_s{steps}.refs.json",
                def_ref,
                f"{base_suite}_n{n_units}_w1.json",
                f"{base_suite}.refs.json",
                f"{base_suite}.json",
            ]
            ref_file = next((rf for rf in cand_refs if (refs_dir / rf).is_file()), cand_refs[0])
            eval_tuples.append((sname, n_units, ref_file))
        pf = preflight_bench_suites(refs_dir, eval_tuples, steps=(int(a.steps) if a.steps is not None else 720), verbose=True)
        pf["requested_suites"] = suite_names
        pf["is_full_8_track_request"] = not is_partial_subset
        pf["use_archive_after_warmup"] = eff_use_archive
        pf["effective_obs_contract"] = eff_obs_contract
        pf["checkpoint_step"] = ckpt_prov["checkpoint_step"]
        pf["checkpoint_sha256"] = ckpt_prov["checkpoint_sha256"]
        pf["git_commit"] = git_commit
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(pf, indent=2) + "\n", encoding="utf-8")
        return pf

    if a.refs_dir:
        refs_dir = Path(a.refs_dir)
        cached_batches: dict[str, Any] = {}
        for sname in suite_names:
            spec = get_suite(sname)
            base_suite = "synth-12x5" if sname == "unpaired-12x5" else sname
            def_n, def_ref = _FROZEN_HFLASH_DEFAULTS.get(sname, (spec.n_units, f"{base_suite}_n{spec.n_units}_w1_s720.refs.json"))
            n_units = int(a.n) if a.n is not None else def_n
            steps = int(a.steps) if a.steps is not None else spec.steps_per_window
            cand_refs = [
                f"{base_suite}_n{n_units}_w1_s{steps}.refs.json",
                def_ref,
                f"{base_suite}_n{n_units}_w1.json",
                f"{base_suite}.refs.json",
                f"{base_suite}.json",
            ]
            ref_file = next((rf for rf in cand_refs if (refs_dir / rf).is_file()), cand_refs[0])
            eval_tuples.append((sname, n_units, ref_file))
            tr = load_eval_track_detailed(refs_dir, sname, n_units, ref_file, steps, cached_batches)
            tr_ref_sha = tr.key[0] if tr.key is not None else None
            tr_pack_sha = tr.key[1] if tr.key is not None else None
            ref_sha256_map[sname] = tr_ref_sha
            pack_sha256_map[sname] = tr_pack_sha
            if not tr.runnable or tr.batches is None:
                results[sname] = dict(
                    status="unreadable",
                    reason=tr.reason,
                    n_units=n_units,
                    n_windows=1,
                    steps=steps,
                    unpaired=bool(spec.unpaired),
                    ref_source="frozen_refs",
                    ref_file=ref_file,
                    ref_sha256=tr_ref_sha,
                    pack_sha256=tr_pack_sha,
                    batch_sha256=tr.batch_sha256,
                )
                continue
            run_batches = tr.batches if (sname.startswith("mech-") or dev == "cpu") else [b.to(dev) for b in tr.batches]
            runner = PublicRunner(units=a.units, unpaired=spec.unpaired)
            t0 = time.perf_counter()
            res = runner.run(run_batches, ctl, steps=steps)
            dt_s = time.perf_counter() - t0
            if tr.normalizable and tr.scale is not None:
                card = tr.scale.scorecard(
                    res.unit_losses,
                    safe_pct=res.safe_pct,
                    in_spec_pct=res.in_spec_pct,
                    controller=mname,
                    privileged=False,
                    official=False,
                    is_integrating=res.is_integrating,
                    pre_event_losses=res.pre_event_losses,
                    post_event_losses=res.post_event_losses,
                    meta=dict(actor=str(a.actor), elapsed_s=round(dt_s, 3), mean_tv=round(res.mean_tv, 4)),
                )
                results[sname] = dict(
                    status="scored",
                    score=round(float(card["aiogym_score"]), 3),
                    med=round(float(card["median_score"]), 3),
                    worst10=round(float(card["worst10"]), 3),
                    iqm=round(float(card["iqm"]), 3),
                    ci95=card["ci95"],
                    loss=round(float(res.unit_losses.mean().item()), 4),
                    safe=round(float(res.safe_pct), 2),
                    in_spec_pct=None if res.in_spec_pct is None else round(float(res.in_spec_pct), 2),
                    action_tv=round(float(res.mean_tv), 4),
                    elapsed_s=round(dt_s, 3),
                    n_units=n_units,
                    n_windows=1,
                    steps=steps,
                    unpaired=bool(spec.unpaired),
                    ref_source="frozen_refs",
                    ref_file=ref_file,
                    ref_sha256=tr_ref_sha,
                    pack_sha256=tr_pack_sha,
                    batch_sha256=tr.batch_sha256,
                    scorecard=card,
                )
            else:
                raw_sum = summarize_raw_track_result(res, tr)
                raw_sum["elapsed_s"] = round(dt_s, 3)
                raw_sum["n_units"] = n_units
                raw_sum["n_windows"] = 1
                raw_sum["steps"] = steps
                raw_sum["unpaired"] = bool(spec.unpaired)
                raw_sum["ref_source"] = "frozen_refs"
                raw_sum["ref_file"] = ref_file
                raw_sum["ref_sha256"] = tr_ref_sha
                raw_sum["pack_sha256"] = tr_pack_sha
                results[sname] = raw_sum
        summary = summarize_bench_eval(
            results,
            eval_tuples,
            is_partial_suite_subset=is_partial_subset,
            required_suites=CANONICAL_8_TRACK_NAMES,
        )
        summary["is_partial_suite_subset"] = bool(is_partial_subset)
        print(f"[eval-hflash] {mname} | {format_bench_summary_line(results)}", flush=True)
    else:
        for sname in suite_names:
            spec = get_suite(sname)
            n_units = int(a.n) if a.n is not None else min(spec.n_units, 16)
            n_windows = int(a.windows) if a.windows is not None else 1
            steps = int(a.steps) if a.steps is not None else spec.steps_per_window
            sim_dev = "cpu" if sname.startswith("mech-") else dev
            batches = build_suite_batches(
                sname,
                n_units=n_units,
                n_windows=n_windows,
                seed=a.seed,
                device=sim_dev,
            )
            runner = PublicRunner(units=a.units, unpaired=spec.unpaired)
            t0 = time.perf_counter()
            res = runner.run(batches, ctl, steps=steps)
            dt_s = time.perf_counter() - t0
            pack_sha256_map[sname] = None
            ref_sha256_map[sname] = None
            entry: dict[str, Any] = dict(
                status="raw",
                suite=sname,
                n_units=n_units,
                n_windows=n_windows,
                steps=steps,
                unpaired=bool(spec.unpaired),
                ref_source="ad_hoc_anchors" if a.with_anchors else "none",
                loss=round(float(res.unit_losses.mean().item()), 4),
                safe=round(float(res.safe_pct), 2),
                in_spec_pct=None if res.in_spec_pct is None else round(float(res.in_spec_pct), 2),
                action_tv=round(float(res.mean_tv), 4),
                elapsed_s=round(dt_s, 3),
                pack_sha256=None,
                ref_sha256=None,
            )
            if a.with_anchors:
                refs = compute_frozen_oracle_anchor(batches, steps=steps, suite_name=sname, include_hold=True)
                scale = FrozenScale.from_refs_dict({**refs, "suite": sname})
                card = scale.scorecard(
                    res.unit_losses,
                    safe_pct=res.safe_pct,
                    in_spec_pct=res.in_spec_pct,
                    controller=mname,
                    privileged=False,
                    official=False,
                    is_integrating=res.is_integrating,
                    pre_event_losses=res.pre_event_losses,
                    post_event_losses=res.post_event_losses,
                )
                entry.update(
                    status="scored",
                    score=round(float(card["aiogym_score"]), 3),
                    med=round(float(card["median_score"]), 3),
                    worst10=round(float(card["worst10"]), 3),
                    scorecard=card,
                )
            results[sname] = entry
            in_spec_str = "n/a" if entry["in_spec_pct"] is None else f"{entry['in_spec_pct']:.1f}%"
            print(
                f"[eval-hflash] {sname:16s} loss={entry['loss']:.3f} safe={entry['safe']:.1f}% "
                f"in_spec={in_spec_str} tv={entry['action_tv']:.4f}"
                + (f" score={entry['score']:+.1f}" if "score" in entry else "")
                + f" ({dt_s:.2f}s)",
                flush=True,
            )
        summary = dict(
            suites=suite_names,
            mean_loss=round(float(np.mean([v["loss"] for v in results.values()])), 4) if results else None,
            mean_safe=round(float(np.mean([v["safe"] for v in results.values()])), 2) if results else None,
        )

    ref_source_top = "frozen_refs" if a.refs_dir else ("ad_hoc_anchors" if a.with_anchors else "none")
    payload = dict(
        model_name=mname,
        params=model_size(ctl.cfg),
        config=ctl.cfg.to_dict(),
        actor=str(a.actor),
        units=a.units,
        refs_dir=str(a.refs_dir) if a.refs_dir else None,
        ref_source=ref_source_top,
        with_anchors=bool(a.with_anchors),
        use_archive_after_warmup=eff_use_archive,
        effective_obs_contract=eff_obs_contract,
        checkpoint_step=ckpt_prov["checkpoint_step"],
        checkpoint_sha256=ckpt_prov["checkpoint_sha256"],
        git_commit=git_commit,
        pack_sha256=pack_sha256_map,
        ref_sha256=ref_sha256_map,
        summary=summary,
        tracks=results,
    )
    manifest_verification = verify_frozen_eval_manifest(payload)
    payload["manifest_verification"] = manifest_verification
    summary["official_comparable"] = bool(manifest_verification["official_comparable"])
    summary["diagnostic_only"] = bool(manifest_verification["diagnostic_only"])
    summary["manifest_version"] = manifest_verification["manifest_version"]
    if not manifest_verification["official_comparable"]:
        summary["complete"] = False
        summary["complete_8_tracks"] = False
        summary["main_mean"] = None
        summary["main_7_mean"] = None
        summary["all_8_mean"] = None
        summary["partial_main_mean"] = None
        summary["manifest_reasons"] = list(manifest_verification["reasons"])
    if a.out:
        write_text_atomic(Path(a.out), json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


# ===========================================================================
# 5. Subcommand: recorded-audit (Offline SACAC / DAISY / TCLab diagnostic)
# ===========================================================================
def run_recorded_audit_cmd(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")
    actor_paths = _parse_actor_args(a.actor, a.actors)
    explicit_files = {k: getattr(a, k) for k in ("paper", "exchanger", "tclab") if getattr(a, k)}
    res = run_recorded_audit(
        actor_paths,
        files=explicit_files or None,
        data_dir=a.data_dir or None,
        synthetic=bool(a.synthetic),
        cut_stride=int(a.cut_stride),
        verify_hash=not bool(a.no_verify_hash),
        strict_shadow=bool(a.strict_shadow),
        device=dev,
        out=a.out or None,
    )
    print(json.dumps(res["summary"], indent=2, allow_nan=False), flush=True)
    return res


# ===========================================================================
# 6. Subcommand: release-audit (Automated Unified Go/No-Go Release Pipeline)
# ===========================================================================
def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_baseline_view(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize heterogeneous baseline JSON formats (OmniPlan / eval-hflash / bench.json / release_audit)."""
    name = str(raw.get("model_name") or raw.get("model") or "baseline")
    hflash_tracks: dict[str, dict[str, Any]] = {}
    m4_pillars: dict[str, dict[str, Any]] = {}
    m4_bench: dict[str, dict[str, Any]] = {}

    if isinstance(raw.get("hflash_bench"), Mapping) and isinstance(raw["hflash_bench"].get("tracks"), Mapping):
        hflash_tracks = dict(raw["hflash_bench"]["tracks"])
    elif isinstance(raw.get("tracks"), Mapping):
        hflash_tracks = dict(raw["tracks"])
    elif isinstance(raw.get("results"), Mapping):
        hflash_tracks = dict(raw["results"])
    else:
        for k, v in raw.items():
            if k in _FROZEN_HFLASH_DEFAULTS and isinstance(v, Mapping):
                hflash_tracks[k] = dict(v)

    if isinstance(raw.get("m4_eval"), Mapping):
        if isinstance(raw["m4_eval"].get("pillars"), Mapping):
            m4_pillars = dict(raw["m4_eval"]["pillars"])
        if isinstance(raw["m4_eval"].get("bench"), Mapping):
            m4_bench = dict(raw["m4_eval"]["bench"])
    else:
        if isinstance(raw.get("pillars"), Mapping):
            m4_pillars = dict(raw["pillars"])
        if isinstance(raw.get("bench"), Mapping):
            m4_bench = dict(raw["bench"])

    return dict(name=name, hflash_tracks=hflash_tracks, m4_pillars=m4_pillars, m4_bench=m4_bench)


def _compare_against_baseline(
    baseline: Mapping[str, Any],
    m4_eval_report: Optional[Mapping[str, Any]],
    hflash_report: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute honest head-to-head deltas vs baseline without hiding any track or tail regressions."""
    hflash_deltas: dict[str, Any] = {}
    pillar_deltas: dict[str, Any] = {}
    regressions: list[str] = []

    if hflash_report and isinstance(hflash_report.get("tracks"), Mapping) and baseline["hflash_tracks"]:
        for tname, cand in hflash_report["tracks"].items():
            base = baseline["hflash_tracks"].get(tname)
            if not isinstance(cand, Mapping) or not isinstance(base, Mapping):
                continue
            entry: dict[str, Any] = {}
            if isinstance(cand.get("score"), (int, float)) and isinstance(base.get("score"), (int, float)):
                delta = round(float(cand["score"]) - float(base["score"]), 3)
                entry.update(cand_score=float(cand["score"]), base_score=float(base["score"]), delta_score=delta)
                if delta < -1.0:
                    regressions.append(f"hflash:{tname} score {cand['score']} vs baseline {base['score']} ({delta:+.2f})")
            if isinstance(cand.get("worst10"), (int, float)) and isinstance(base.get("worst10"), (int, float)):
                w_delta = round(float(cand["worst10"]) - float(base["worst10"]), 3)
                entry.update(cand_worst10=float(cand["worst10"]), base_worst10=float(base["worst10"]), delta_worst10=w_delta)
                if w_delta < -2.0:
                    regressions.append(
                        f"hflash:{tname} worst10 tail {cand['worst10']} vs baseline {base['worst10']} ({w_delta:+.2f})"
                    )
            if isinstance(cand.get("safe"), (int, float)) and isinstance(base.get("safe"), (int, float)):
                s_delta = round(float(cand["safe"]) - float(base["safe"]), 2)
                entry.update(cand_safe=float(cand["safe"]), base_safe=float(base["safe"]), delta_safe=s_delta)
                if s_delta < 0.0:
                    regressions.append(f"hflash:{tname} safe_pct {cand['safe']}% < baseline {base['safe']}%")
            if isinstance(cand.get("loss"), (int, float)) and isinstance(base.get("loss"), (int, float)):
                entry.update(
                    cand_loss=float(cand["loss"]),
                    base_loss=float(base["loss"]),
                    delta_loss=round(float(cand["loss"]) - float(base["loss"]), 4),
                )
            if entry:
                hflash_deltas[tname] = entry

    if m4_eval_report and isinstance(m4_eval_report.get("pillars"), Mapping) and baseline["m4_pillars"]:
        for pname, cand_p in m4_eval_report["pillars"].items():
            base_p = baseline["m4_pillars"].get(pname)
            if not isinstance(cand_p, Mapping) or not isinstance(base_p, Mapping):
                continue
            cand_j = cand_p.get("primary_J", cand_p.get("J", cand_p.get("mean_J")))
            base_j = base_p.get("J", base_p.get("mean_J"))
            entry_p: dict[str, Any] = {}
            if isinstance(cand_j, (int, float)) and isinstance(base_j, (int, float)):
                dj = round(float(cand_j) - float(base_j), 6)
                pct = round(100.0 * dj / max(abs(float(base_j)), 1e-9), 2)
                entry_p.update(cand_J=float(cand_j), base_J=float(base_j), delta_J=dj, delta_J_pct=pct)
                if pct > 5.0:
                    regressions.append(f"pillar:{pname} J regressed {pct:+.2f}% ({cand_j:.5f} vs {base_j:.5f})")
            cand_t10 = cand_p.get("primary_tail10", cand_p.get("tail10"))
            base_t10 = base_p.get("tail10")
            if isinstance(cand_t10, (int, float)) and isinstance(base_t10, (int, float)):
                dt10 = round(float(cand_t10) - float(base_t10), 6)
                t_pct = round(100.0 * dt10 / max(abs(float(base_t10)), 1e-9), 2)
                entry_p.update(cand_tail10=float(cand_t10), base_tail10=float(base_t10), delta_tail10=dt10, delta_tail10_pct=t_pct)
                if t_pct > 10.0:
                    regressions.append(f"pillar:{pname} tail10 regressed {t_pct:+.2f}% ({cand_t10:.5f} vs {base_t10:.5f})")
            if entry_p:
                pillar_deltas[pname] = entry_p

    return dict(
        baseline_name=baseline["name"],
        hflash_tracks=hflash_deltas,
        m4_pillars=pillar_deltas,
        regressions=regressions,
        n_regressions=len(regressions),
    )


def _format_release_markdown(report: Mapping[str, Any]) -> str:
    """Render an honest, publication-grade Markdown Go/No-Go release audit summary."""
    lines: list[str] = []
    ckpt = report["checkpoint"]
    lines.append(f"# AIO M.4 Release Audit Report — `{ckpt['model_name']}`")
    lines.append("")
    lines.append(f"- **Release Verdict**: **`{report['verdict']}`**")
    lines.append(f"- **Checkpoint**: `{ckpt['path']}` (`{ckpt['params']:,}` params, `size={ckpt['config']['size']}`, `W={ckpt['config']['window']}`, `archive={ckpt['config']['archive']}`)")
    lines.append(f"- **File SHA-256**: `{ckpt['sha256']}`")
    lines.append(f"- **Canonical Tensor SHA-256**: `{ckpt['canonical_tensor_sha256']}`")
    lines.append(
        f"- **Provenance**: `use_archive_after_warmup={report.get('use_archive_after_warmup')}`, "
        f"`checkpoint_step={report.get('checkpoint_step')}`, `git_commit={report.get('git_commit')}`"
    )
    lines.append(f"- **Elapsed**: `{report['elapsed_s']:.2f}s`")
    lines.append("")

    # 1. Go/No-Go Checklist
    lines.append("## 1. Go/No-Go Gate Checklist")
    lines.append("")
    lines.append("| Gate | Blocking | Status | Detail |")
    lines.append("|---|:---:|:---:|---|")
    for item in report["checklist"]:
        blk = "YES" if item["blocking"] else "diag"
        lines.append(f"| `{item['gate']}` | {blk} | **{item['status']}** | {item['detail']} |")
    lines.append("")

    # 2. Honest Failures, Regressions & Tail Risks section (NEVER omitted!)
    lines.append("## 2. Failures, Regressions & Tail Risks")
    lines.append("")
    risks = report.get("risks_and_regressions", [])
    if risks:
        for r in risks:
            lines.append(f"- {r}")
    else:
        lines.append("- None observed across the executed gates (verify any `SKIPPED` gates above before final release).")
    lines.append("")

    # 3. 6-Pillar x 8-Metric Table
    m4_ev = report.get("m4_eval")
    if isinstance(m4_ev, Mapping) and m4_ev.get("pillars"):
        lines.append("## 3. 6-Pillar × 8-Metric M.4 Industrial Benchmark")
        lines.append("")
        lines.append(
            "| Pillar | Cases | J | tail10 | trip_rate | max_viol | max_viol_dur | recovery_steps | travel | cmd_travel | econ_cost | latency_ms | vs PI ΔJ | vs Budget-PI ΔJ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pname in CANONICAL_PILLARS:
            p = m4_ev["pillars"].get(pname)
            if not p:
                lines.append(f"| `{pname}` | 0 | — | — | — | — | — | — | — | — | — | — | — | — |")
                continue
            vpi = f"{p['mean_vs_pi_delta']:+.5f}" if p.get("mean_vs_pi_delta") is not None else "—"
            vpib = f"{p['mean_vs_pi_budget_delta']:+.5f}" if p.get("mean_vs_pi_budget_delta") is not None else "—"
            lines.append(
                f"| `{pname}` | {p['n_cases']} | {p['J']:.5f} | {p['tail10']:.5f} | {p['trip_rate']:.4f} | "
                f"{p['max_viol']:.4f} | {p['max_viol_dur']:.2f} | {p['recovery_steps']:.2f} | "
                f"{p['travel']:.3f} | {p['cmd_travel']:.3f} | {p['econ_cost']:.4f} | {p['latency_ms']:.3f} | "
                f"{vpi} | {vpib} |"
            )
        lines.append("")

        # PairRig summary table
        if m4_ev.get("paired"):
            lines.append("### PairRig Causal History Adaptation & Wrong-Archive Audit")
            lines.append("")
            lines.append("| Case | Lag Pair | Right J | Flat J | Wrong J | Right−Flat 95% CI | Wrong−Flat (Archive Risk) | Right Dir |")
            lines.append("|---|---|---:|---:|---:|---|---:|---:|")
            for cname, entry in m4_ev["paired"].items():
                if "status" in entry:
                    lines.append(f"| `{cname}` | {entry.get('lag_pair', '—')} | `{entry['status']}` | — | — | — | — | — |")
                    continue
                vr, vf, vw = entry["views"]["right"], entry["views"]["flat"], entry["views"]["wrong"]
                rf = entry["J_right_minus_flat"]
                wf = entry["J_wrong_minus_flat"]
                lines.append(
                    f"| `{cname}` | {entry['lag_pair']} | {vr['J']:.5f} | {vf['J']:.5f} | {vw['J']:.5f} | "
                    f"[{rf['ci95'][0]:+.5f}, {rf['ci95'][1]:+.5f}] | {wf['delta']:+.5f} | {vr['right_direction']:.3f} |"
                )
            lines.append("")

    # 4. Frozen 8-Track AIOGym Bench Comparison Table
    hf = report.get("hflash_bench")
    base_cmp = report.get("baseline_comparison")
    if isinstance(hf, Mapping) and hf.get("tracks"):
        lines.append("## 4. AIOGym Bench (`hflash`) Tracks")
        lines.append("")
        has_base = isinstance(base_cmp, Mapping) and bool(base_cmp.get("hflash_tracks"))
        if has_base:
            lines.append(f"Baseline comparator: `{base_cmp['baseline_name']}`")
            lines.append("")
            lines.append("| Track | Status | Score | Base Score | ΔScore | Worst10 | ΔWorst10 | Safe % | Loss |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append("| Track | Status | Score | Worst10 | Safe % | In-Spec % | Action TV | Loss |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for tname, tr in hf["tracks"].items():
            sc = f"{tr['score']:+.2f}" if isinstance(tr.get("score"), (int, float)) else "—"
            w10 = f"{tr['worst10']:+.2f}" if isinstance(tr.get("worst10"), (int, float)) else "—"
            sf = f"{tr['safe']:.1f}%" if isinstance(tr.get("safe"), (int, float)) else "—"
            ls = f"{tr['loss']:.4f}" if isinstance(tr.get("loss"), (int, float)) else "—"
            if has_base:
                bd = base_cmp["hflash_tracks"].get(tname, {})
                bsc = f"{bd['base_score']:+.2f}" if "base_score" in bd else "—"
                dsc = f"{bd['delta_score']:+.2f}" if "delta_score" in bd else "—"
                dw10 = f"{bd['delta_worst10']:+.2f}" if "delta_worst10" in bd else "—"
                lines.append(f"| `{tname}` | `{tr.get('status', 'ok')}` | {sc} | {bsc} | {dsc} | {w10} | {dw10} | {sf} | {ls} |")
            else:
                isp = f"{tr['in_spec_pct']:.1f}%" if isinstance(tr.get("in_spec_pct"), (int, float)) else "—"
                tv = f"{tr['action_tv']:.4f}" if isinstance(tr.get("action_tv"), (int, float)) else "—"
                lines.append(f"| `{tname}` | `{tr.get('status', 'ok')}` | {sc} | {w10} | {sf} | {isp} | {tv} | {ls} |")
        lines.append("")

    # 5. Sealed External Blind Audit
    ba = report.get("blind_audit")
    if isinstance(ba, Mapping):
        ext = ba.get("blind_external_scipy_ode", {})
        mimo = ba.get("blind_extreme_mimo", {})
        lines.append("## 5. Sealed Pre-Release External Blind Audit (`aio.blind_audit --arch m4`)")
        lines.append("")
        lines.append(f"- **Audit Seed**: `{ba.get('audit_seed')}` | **Verdict**: **`{ba.get('verdict')}`**")
        lines.append(
            f"- **External SciPy BDF ODE**: improvement vs Hold = `{ext.get('mean_improvement_vs_hold_pct')}%`, "
            f"recovery vs StaticMPC = `{ext.get('mean_recovery_vs_static_mpc')}%`, safe = `{ext.get('safe_pct')}%`"
        )
        lines.append(
            f"- **Extreme Unseen MIMO**: score vs StaticMPC = `{mimo.get('mean_score_vs_static_mpc')}`, "
            f"safe = `{mimo.get('safe_pct')}%`"
        )
        lines.append(
            f"- **Simulator Isolation**: `no_sim_internal_ref = {ba.get('simulator_isolation', {}).get('no_sim_internal_ref')}`"
        )
        lines.append("")

    # 6. Offline Recorded-Data Diagnostic
    rec = report.get("recorded_audit")
    if isinstance(rec, Mapping):
        s_rec = rec.get("summary", {})
        lines.append("## 6. Offline Recorded-Data Diagnostic (Non-Blocking)")
        lines.append("")
        lines.append(f"> **Methodological Note**: {rec.get('methodological_note', RECORDED_METHODOLOGICAL_NOTE)}")
        lines.append("")
        lines.append(
            f"- Datasets evaluated: `{s_rec.get('n_datasets_evaluated')}` | "
            f"`SHADOW={s_rec.get('total_shadow')}`, `NO_ACTION={s_rec.get('total_no_action')}` | "
            f"ordered (known sign) = `{s_rec.get('mean_ordered_sign')}`, "
            f"ordered (hidden sign) = `{s_rec.get('mean_ordered_unknown')}` | "
            f"max real-step cross-seed spread = `{s_rec.get('max_logged_step_spread')}`"
        )
        lines.append("")

    return "\n".join(lines) + "\n"


@torch.no_grad()
def run_release_audit(a: argparse.Namespace) -> dict[str, Any]:
    from aio.blind_audit import (
        _IsolationTracker,
        assert_fresh_audit_seed,
        canonical_tensor_sha256,
        run_blind_release_audit,
    )

    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    t0_all = time.perf_counter()
    ckpt_path = Path(a.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Candidate checkpoint not found: {ckpt_path}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ckpts = [str(ckpt_path)]
    for extra in (a.extra_ckpts or []):
        for part in str(extra).split(","):
            p = part.strip()
            if p and p not in all_ckpts:
                all_ckpts.append(p)

    checklist: list[dict[str, Any]] = []
    risks: list[str] = []

    # ------------------------------------------------------------------
    # Gate 1: Checkpoint Integrity, Pure-Neural Provenance & Isolation
    # ------------------------------------------------------------------
    pol = load_m4_actor(ckpt_path, device=dev)
    all_finite = all(bool(torch.isfinite(p).all().item()) for p in pol.parameters())
    ckpt_prov = _load_checkpoint_provenance(ckpt_path)
    git_commit = _git_short_commit()
    file_sha = ckpt_prov["checkpoint_sha256"]
    tensor_sha, n_tensors, n_state_elems = canonical_tensor_sha256(pol.state_dict())
    n_params = sum(p.numel() for p in pol.parameters())
    mname = model_name(pol.cfg)

    use_arc_arg = getattr(a, "use_archive_after_warmup", None)
    use_arc_opt: Optional[bool] = None if use_arc_arg is None else bool(use_arc_arg)
    iso_tracker = _IsolationTracker(enabled=True)
    probe_ctl = AIOM4PublicController(
        pol,
        device=dev,
        stay=True,
        obs_contract=ckpt_prov["obs_contract"],
        use_archive_after_warmup=use_arc_opt,
    )
    eff_use_archive = bool(probe_ctl.use_archive_after_warmup)
    eff_obs_contract = probe_ctl.obs_contract.to_dict()
    iso_hit = iso_tracker.check("fresh", probe_ctl)
    del probe_ctl

    ckpt_ok = isinstance(pol, DirectPolicy) and all_finite and n_params == model_size(pol.cfg)
    checklist.append(
        dict(
            gate="checkpoint_provenance",
            blocking=True,
            status="PASS" if ckpt_ok else "FAIL",
            detail=f"{mname} ({n_params:,} params, finite={all_finite}, sha256={tensor_sha[:12]}...)",
        )
    )
    if not ckpt_ok:
        risks.append(f"Checkpoint provenance failed (all_finite={all_finite}, n_params={n_params}).")

    checklist.append(
        dict(
            gate="simulator_isolation_fresh",
            blocking=True,
            status="PASS" if iso_hit is None else "FAIL",
            detail="No forbidden ProcessBatch/SimState/ExternalPlantSpec refs on fresh AIOM4PublicController"
            if iso_hit is None
            else f"Forbidden simulator ref detected: {iso_hit}",
        )
    )
    if iso_hit is not None:
        risks.append(f"Simulator isolation violation on fresh controller: {iso_hit}")

    # ------------------------------------------------------------------
    # Gate 1.5: Pre-Evaluation Materialized Plant/Task Independence Check (#517)
    # Runs BEFORE any model scoring; suspends independence claim on any exact/canonical overlap.
    # ------------------------------------------------------------------
    from aio.m4.independence import (
        build_default_release_independence_inventories,
        run_pre_eval_independence_check,
        training_coverage_for_profile,
    )

    mix_prof = str(getattr(a, "mix_profile", "") or "").strip()
    shapes_m = "mixed"
    if not mix_prof:
        recipe_p = ckpt_path.parent / "recipe.json"
        if recipe_p.is_file():
            try:
                rec_j = json.loads(recipe_p.read_text(encoding="utf-8"))
                mix_prof = str(rec_j.get("mix_profile") or rec_j.get("args", {}).get("mix_profile") or "")
                shapes_m = str(rec_j.get("shapes") or rec_j.get("args", {}).get("shapes") or "mixed")
            except Exception:
                mix_prof = ""
    if not mix_prof:
        mix_prof = "v43_ff"
    cov_spec = training_coverage_for_profile(mix_prof, shapes_mode=shapes_m)
    reg_suite_names = (
        [s.strip() for s in str(a.hflash_suites).split(",") if s.strip()]
        if (str(a.refs_dir).strip() or bool(a.run_raw_hflash))
        else []
    )
    dev_ho_offs = [
        int(x.strip())
        for x in str(getattr(a, "dev_handover_offsets", "1,11,21") or "1,11,21").split(",")
        if x.strip()
    ]
    ref_scopes, reg_scopes, cand_scopes = build_default_release_independence_inventories(
        audit_seed=(None if a.audit_seed is None else int(a.audit_seed)),
        blind_mimo_units=int(a.blind_mimo_units),
        dev_handover_offsets=dev_ho_offs,
        hflash_regression_suites=reg_suite_names,
        hflash_regression_n=4,
    )
    extra_ref_scopes = list(getattr(a, "_extra_ref_scopes", None) or [])
    extra_cand_scopes = list(getattr(a, "_extra_cand_scopes", None) or [])
    pre_eval_independence = run_pre_eval_independence_check(
        ref_scopes + extra_ref_scopes,
        cand_scopes + extra_cand_scopes,
        training_coverage=cov_spec,
        regression_scopes=reg_scopes,
    )
    write_text_atomic(
        out_dir / "pre_eval_independence.json",
        json.dumps(pre_eval_independence, indent=2, allow_nan=False) + "\n",
    )
    indep_ok = bool(pre_eval_independence["independence_passed"])
    ov_sum = pre_eval_independence["overlap_summary"]
    if not indep_ok:
        risks.append(
            "Pre-evaluation materialized plant/task overlap detected (#517): "
            f"ref_vs_cand exact={ov_sum['reference_vs_candidate_exact_overlaps']}, "
            f"canonical={ov_sum['reference_vs_candidate_canonical_overlaps']}, "
            f"reg_vs_cand exact={ov_sum['regression_vs_candidate_exact_overlaps']}, "
            f"canonical={ov_sum['regression_vs_candidate_canonical_overlaps']}; "
            "independence claim suspended (public suites remain regression-only)."
        )
    checklist.append(
        dict(
            gate="pre_eval_independence",
            blocking=True,
            status="PASS" if indep_ok else "FAIL",
            detail=(
                f"{pre_eval_independence['check_version']}, status={pre_eval_independence['independence_claim_status']}, "
                f"scopes={len(pre_eval_independence['scopes_compared'])}, "
                f"ref_cand_exact={ov_sum['reference_vs_candidate_exact_overlaps']}, "
                f"ref_cand_canonical={ov_sum['reference_vs_candidate_canonical_overlaps']}, "
                f"reg_cand_canonical={ov_sum['regression_vs_candidate_canonical_overlaps']}, "
                f"profile={mix_prof}"
            ),
        )
    )

    # ------------------------------------------------------------------
    # Explicit Release-Audit Manifest (#422/#439: single source of truth for dispatch & acceptance)
    # ------------------------------------------------------------------
    all_eval_cases = _collect_eval_cases()
    paired_eval_families = ("pair", "delay_choice", "delay_commit")
    has_archive = bool(pol.cfg.archive > 0)
    required_closed_loop_cases = [c.name for c in all_eval_cases if c.family not in paired_eval_families]

    def _paired_case_applicable(ec: EvalCase) -> bool:
        if ec.family not in paired_eval_families:
            return False
        if ec.where == "archive" and not has_archive:
            return False
        if ec.family in ("delay_choice", "delay_commit"):
            max_lag = max(ec.lag_pair)
            min_w = (max_lag + 4 + pol.cfg.fast + 3) if ec.family == "delay_commit" else (max_lag + 6 + pol.cfg.fast + 4)
            if pol.cfg.window < min_w:
                return False
        elif ec.family == "pair":
            max_lag = max(ec.lag_pair)
            min_w = max_lag + pol.cfg.fast + 4
            if pol.cfg.window < min_w:
                return False
        return True

    required_paired_case_objs = [c for c in all_eval_cases if _paired_case_applicable(c)]
    required_paired_cases = [c.name for c in required_paired_case_objs]
    required_sign_cases = [c.name for c in required_paired_case_objs if c.family == "pair" and c.task == "sign"]
    required_delay_choice_cases = [c.name for c in required_paired_case_objs if c.family == "delay_choice"]
    required_delay_commit_cases = [c.name for c in required_paired_case_objs if c.family == "delay_commit"]
    manifest_spec: dict[str, Any] = dict(
        candidate_ckpt=str(ckpt_path),
        candidate_sha256=file_sha,
        candidate_canonical_tensor_sha256=tensor_sha,
        paired_eval_families=list(paired_eval_families),
        required_closed_loop_cases=required_closed_loop_cases,
        required_paired_cases=required_paired_cases,
        required_sign_pair_cases=required_sign_cases,
        required_delay_choice_cases=required_delay_choice_cases,
        required_delay_commit_cases=required_delay_commit_cases,
        required_hflash_frozen_tracks=list(REQUIRED_HFLASH_FROZEN_TRACKS),
        min_eval_b=RELEASE_AUDIT_MIN_EVAL_B,
        min_eval_b_large=RELEASE_AUDIT_MIN_EVAL_B_LARGE,
        min_eval_steps=RELEASE_AUDIT_MIN_EVAL_STEPS,
        min_pair_n=RELEASE_AUDIT_MIN_PAIR_N,
        min_pair_steps=RELEASE_AUDIT_MIN_PAIR_STEPS,
        require_finite_metrics=True,
    )

    # ------------------------------------------------------------------
    # Gate 2: Full 6-Pillar 8-Metric M.4 Industrial Benchmark
    # All release checklist gates bind STRICTLY to primary candidate (index 0 = --ckpt)!
    # Cross-seed stats from --extra-ckpts are preserved in `multi_seed_summary` ONLY.
    # ------------------------------------------------------------------
    m4_eval_report: Optional[dict[str, Any]] = None
    multi_seed_summary: Optional[dict[str, Any]] = None
    if not a.skip_m4_eval:
        ev_args = argparse.Namespace(
            actor=all_ckpts[0],
            actors=all_ckpts if len(all_ckpts) > 1 else None,
            out=str(out_dir / "m4_eval"),
            b=int(a.eval_b),
            b_large=int(a.eval_b_large),
            steps=int(a.eval_steps),
            pair_n=int(a.pair_n),
            pair_steps=int(a.pair_steps),
            pi_dev_b=int(a.pi_dev_b),
            pi_grid=str(a.pi_grid),
            expanded_pi=(str(a.pi_grid) == "expanded"),
            skip_pi=bool(a.skip_pi),
            skip_latency=bool(a.skip_latency),
            latency_shapes=str(a.latency_shapes),
            only=str(a.eval_only),
            eval_seed_offset=int(getattr(a, "eval_seed_offset", 0) or 0),
            device=dev,
            fp32=bool(a.fp32),
            threads=int(a.threads),
        )
        m4_eval_report = run_eval(ev_args)
        bench_dict = m4_eval_report.get("bench", {})
        paired_dict = m4_eval_report.get("paired", {})
        unknown_only = list(m4_eval_report.get("unknown_only_cases", []))

        if len(all_ckpts) > 1:
            multi_seed_summary = dict(
                n_seeds=len(all_ckpts),
                actors=all_ckpts,
                note="Research-only cross-seed statistics; release checklist gates bind strictly to primary candidate index 0.",
                bench_cross_seed_trip_rate={
                    cname: float(cdata["methods"]["actor"]["trip_rate"]) for cname, cdata in bench_dict.items()
                },
                bench_per_seed_trip_rate={
                    cname: list(cdata["methods"]["actor"]["per_seed_trip_rate"]) for cname, cdata in bench_dict.items()
                },
                bench_per_seed_J={
                    cname: list(cdata["methods"]["actor"]["per_seed_J"]) for cname, cdata in bench_dict.items()
                },
            )

        # Common manifest gaps for closed-loop M.4 exam
        missing_closed_cases = [c for c in required_closed_loop_cases if c not in bench_dict]
        cl_manifest_gaps: list[str] = []
        if len(bench_dict) == 0:
            cl_manifest_gaps.append("0 closed-loop cases executed")
        if missing_closed_cases:
            cl_manifest_gaps.append(f"missing {len(missing_closed_cases)} required closed-loop cases")
        if unknown_only:
            cl_manifest_gaps.append(f"unknown --eval-only cases: {','.join(unknown_only)}")
        if int(a.eval_b) < RELEASE_AUDIT_MIN_EVAL_B:
            cl_manifest_gaps.append(f"eval_b={a.eval_b} < {RELEASE_AUDIT_MIN_EVAL_B}")
        if int(a.eval_steps) < RELEASE_AUDIT_MIN_EVAL_STEPS:
            cl_manifest_gaps.append(f"eval_steps={a.eval_steps} < {RELEASE_AUDIT_MIN_EVAL_STEPS}")

        # 2a. Hard safety check STRICTLY on primary candidate (index 0 = --ckpt)!
        tripped_cases: list[tuple[str, float, list[int]]] = []
        non_finite_cases: list[str] = []
        max_trip = 0.0
        for cname, cdata in bench_dict.items():
            actor_m = cdata["methods"]["actor"]
            # STRICT primary candidate isolation (index 0): NEVER diluted by --extra-ckpts!
            tr_val = float(actor_m.get("primary_trip_rate", actor_m["per_seed_trip_rate"][0]))
            tr_units = list(actor_m.get("primary_trip_units", []))
            if not actor_m.get("all_finite", True) or not math.isfinite(tr_val):
                non_finite_cases.append(cname)
            if tr_val > max_trip:
                max_trip = tr_val
            if tr_val > 0.0:
                tripped_cases.append((cname, tr_val, tr_units))
        for cname, pdata in paired_dict.items():
            if "views" in pdata:
                v_right = pdata["views"]["right"]
                tr_p = float(v_right.get("primary_trip_rate", v_right["per_seed_trip_rate"][0]))
                if not v_right.get("all_finite", True) or not math.isfinite(tr_p):
                    non_finite_cases.append(cname)
                if tr_p > max_trip:
                    max_trip = tr_p
                if tr_p > 0.0:
                    tripped_cases.append((cname, tr_p, list(v_right.get("primary_trip_units", []))))

        # Precedence: observed hard failure (FAIL) ALWAYS overrides MISSING!
        if non_finite_cases or max_trip > 0.05:
            safety_status = "FAIL"
            if non_finite_cases:
                risks.append("Non-finite metrics on primary candidate: " + ", ".join(non_finite_cases))
            if max_trip > 0.05:
                risks.append(
                    "Hard safety trips > 5% on primary candidate: "
                    + ", ".join(f"{n} ({v:.1%}, units={u})" for n, v, u in tripped_cases)
                )
        elif cl_manifest_gaps:
            safety_status = "MISSING"
            risks.append("Incomplete m4_hard_safety exam: " + "; ".join(cl_manifest_gaps))
        elif tripped_cases:
            safety_status = "WARN"
            risks.append(
                "Non-zero trips observed on primary candidate: "
                + ", ".join(f"{n} ({v:.1%}, units={u})" for n, v, u in tripped_cases)
            )
        else:
            safety_status = "PASS"

        safety_detail = (
            f"primary max_trip_rate={max_trip:.4f}, cases_with_trips={len(tripped_cases)}/{len(bench_dict)}"
            + (f"; missing: {'; '.join(cl_manifest_gaps)}" if cl_manifest_gaps else "")
        )
        checklist.append(
            dict(
                gate="m4_hard_safety",
                blocking=True,
                status=safety_status,
                candidate_ckpt=str(ckpt_path),
                candidate_sha256=file_sha,
                primary_max_trip_rate=round(max_trip, 7),
                primary_trip_events={n: dict(trip_rate=v, trip_units=u) for n, v, u in tripped_cases},
                missing=cl_manifest_gaps,
                detail=safety_detail,
            )
        )

        # 2a-ii. Pre-specified per-family risk budget gate on primary candidate (#437/#439).
        # Accumulates EXACT integer started-live counts and EXACT integer event counts from each
        # case's actual executed `b` (never nominal `eval_b`, never rounded rate*eval_b), and
        # reports micro-pooled rate, macro per-case mean, and exact Clopper-Pearson 95% upper bound.
        _case_by_name = {c.name: c for c in EVAL_CASES}
        _fam_acc: dict[str, dict[str, Any]] = {}
        for cname, cdata in bench_dict.items():
            ec = _case_by_name.get(cname)
            if ec is not None:
                if ec.family in ("thermal", "header", "hx_recycle", "parallel_utility", "quality_inv", "tank"):
                    f_key = "compositional"
                elif ec.pillar == "basic":
                    f_key = "single_loop"
                elif ec.pillar == "anomaly":
                    f_key = "direct_sp_anomaly"
                elif ec.pillar == "econ":
                    f_key = "econ_quality"
                elif ec.pillar == "scale":
                    f_key = "mimo"
                elif ec.pillar == "history":
                    f_key = "calm_confound"
                else:
                    f_key = "default"
            else:
                f_key = "default"
            actor_m = cdata["methods"]["actor"]
            actual_b = int(cdata.get("b", actor_m.get("primary_n_units", 0)))
            n_sl = int(actor_m.get("primary_n_started_live", actual_b))
            n_pt = int(actor_m.get("primary_n_process_trip", actor_m.get("primary_n_trips", len(actor_m.get("primary_trip_units", [])))))
            n_nf = int(actor_m.get("primary_n_numeric_fail", 0))
            tr_val = float(actor_m.get("primary_trip_rate", actor_m["per_seed_trip_rate"][0]))
            case_finite = bool(actor_m.get("all_finite", True)) and math.isfinite(tr_val)
            acc = _fam_acc.setdefault(
                f_key,
                dict(
                    n_started_live=0,
                    events_process_trip=0,
                    events_numeric_fail=0,
                    all_finite=True,
                    case_rates=[],
                ),
            )
            acc["n_started_live"] += n_sl
            acc["events_process_trip"] += n_pt
            acc["events_numeric_fail"] += n_nf
            if not case_finite:
                acc["all_finite"] = False
            if n_sl > 0 and case_finite:
                acc["case_rates"].append(float(n_pt + n_nf) / float(n_sl))
            elif not case_finite:
                acc["case_rates"].append(float("nan"))

        fam_risk_res = check_family_risk_budgets(_fam_acc, budgets=DEFAULT_FAMILY_RISK_BUDGETS)
        fam_missing = list(cl_manifest_gaps)
        if fam_risk_res["missing_families"]:
            fam_missing.append("zero started-live samples in families: " + ",".join(fam_risk_res["missing_families"]))
        if not fam_risk_res["families"]:
            fam_missing.append("0 families evaluated")
        if fam_risk_res["failed_families"]:
            fam_risk_status = "FAIL"
            risks.append(
                "Pre-specified per-family risk budget exceeded or non-finite on primary candidate: "
                + ", ".join(
                    f"{f} (rate={fam_risk_res['families'][f]['unplanned_event_rate']}, "
                    f"budget={fam_risk_res['families'][f]['risk_budget']:.2%}, "
                    f"n={fam_risk_res['families'][f]['n_started_live']}, "
                    f"ci95_up={fam_risk_res['families'][f]['ci95_upper_bound']})"
                    for f in fam_risk_res["failed_families"]
                )
            )
        elif fam_missing:
            fam_risk_status = "MISSING"
        else:
            fam_risk_status = "PASS"
        checklist.append(
            dict(
                gate="m4_family_risk_budget",
                blocking=True,
                status=fam_risk_status,
                candidate_ckpt=str(ckpt_path),
                candidate_sha256=file_sha,
                failed_families=fam_risk_res["failed_families"],
                missing_families=fam_risk_res["missing_families"],
                families=fam_risk_res["families"],
                missing=fam_missing,
                detail=(
                    f"checked {len(fam_risk_res['families'])} families; "
                    f"failed={fam_risk_res['failed_families']}, missing={fam_risk_res['missing_families']}"
                ),
            )
        )

        # 2b. Single-loop non-regression vs PI (STRICTLY primary candidate index 0!)
        single_entry = bench_dict.get("single")
        pi_missing: list[str] = []
        if not single_entry:
            pi_missing.append("missing 'single' case")
        elif "pi" not in single_entry.get("methods", {}):
            pi_missing.append("PI baseline skipped")
        if int(a.eval_b) < RELEASE_AUDIT_MIN_EVAL_B:
            pi_missing.append(f"eval_b={a.eval_b} < {RELEASE_AUDIT_MIN_EVAL_B}")
        if int(a.eval_steps) < RELEASE_AUDIT_MIN_EVAL_STEPS:
            pi_missing.append(f"eval_steps={a.eval_steps} < {RELEASE_AUDIT_MIN_EVAL_STEPS}")

        if single_entry and "pi" in single_entry.get("methods", {}):
            act_s = single_entry["methods"]["actor"]
            aj = float(act_s.get("primary_J", act_s["per_seed_J"][0]))
            pj = float(single_entry["methods"]["pi"]["J"])
            rel_pct = 100.0 * (aj - pj) / max(abs(pj), 1e-9)
            bud_note = ""
            if "pi_budget" in single_entry["methods"]:
                bj = float(single_entry["methods"]["pi_budget"]["J"])
                b_pct = 100.0 * (aj - bj) / max(abs(bj), 1e-9)
                bud_note = f"; vs travel-matched PI J={bj:.5f} ({b_pct:+.1f}%)"
                if b_pct > 5.0:
                    risks.append(
                        f"Single-loop regression vs travel-matched PI (primary): actor J={aj:.5f} vs budget-PI J={bj:.5f} ({b_pct:+.1f}%)"
                    )
            if rel_pct > 5.0:
                risks.append(
                    f"Single-loop regression vs dev-tuned PI (primary): actor J={aj:.5f} vs PI J={pj:.5f} ({rel_pct:+.1f}% > +5% screen)"
                )
            if pi_missing:
                pi_status = "MISSING"
            elif rel_pct > 5.0:
                pi_status = "WARN"
            else:
                pi_status = "PASS"
            checklist.append(
                dict(
                    gate="m4_single_loop_vs_pi",
                    blocking=False,
                    status=pi_status,
                    missing=pi_missing,
                    detail=f"primary single actor J={aj:.5f} vs PI J={pj:.5f} ({rel_pct:+.1f}%){bud_note}"
                    + (f"; missing: {'; '.join(pi_missing)}" if pi_missing else ""),
                )
            )
        else:
            checklist.append(
                dict(
                    gate="m4_single_loop_vs_pi",
                    blocking=False,
                    status="MISSING",
                    missing=pi_missing,
                    detail="Missing single-loop vs PI evidence: " + "; ".join(pi_missing),
                )
            )

        # 2c. PairRig, DelayChoiceRig & DelayCommitRig history adaptation (#422/#439).
        # Validates ALL required paired cases, required views (including archive K=0 / fast_suffix),
        # sample sizes, and view-level finiteness. Hard non-finite failure ALWAYS overrides MISSING!
        paired_ran = {k: v for k, v in paired_dict.items() if "views" in v}
        hist_missing: list[str] = []
        hist_non_finite: list[str] = []
        missing_sign = [s for s in required_sign_cases if s not in paired_ran]
        missing_dc = [s for s in required_delay_choice_cases if s not in paired_ran]
        missing_dcom = [s for s in required_delay_commit_cases if s not in paired_ran]
        missing_other_paired = [
            s for s in required_paired_cases
            if s not in paired_ran and s not in missing_sign and s not in missing_dc and s not in missing_dcom
        ]
        if missing_sign:
            hist_missing.append(f"missing required sign cases: {','.join(missing_sign)}")
        if missing_dc:
            hist_missing.append(f"missing required delay_choice cases: {','.join(missing_dc)}")
        if missing_dcom:
            hist_missing.append(f"missing required delay_commit cases: {','.join(missing_dcom)}")
        if missing_other_paired:
            hist_missing.append(f"missing required paired cases: {','.join(missing_other_paired)}")
        if int(a.pair_n) < RELEASE_AUDIT_MIN_PAIR_N:
            hist_missing.append(f"pair_n={a.pair_n} < {RELEASE_AUDIT_MIN_PAIR_N}")
        if int(a.pair_steps) < RELEASE_AUDIT_MIN_PAIR_STEPS:
            hist_missing.append(f"pair_steps={a.pair_steps} < {RELEASE_AUDIT_MIN_PAIR_STEPS}")

        # Verify required views & finiteness on every executed required paired case.
        for ec in required_paired_case_objs:
            if ec.name not in paired_ran:
                continue
            pdata = paired_ran[ec.name]
            views_map = pdata.get("views", {})
            req_views = ["right", "wrong", "flat", "told"]
            if ec.where == "archive":
                req_views.extend(["no_archive", "fast_suffix_only"])
            miss_v = [vn for vn in req_views if vn not in views_map]
            if miss_v:
                hist_missing.append(f"{ec.name} missing views: {','.join(miss_v)}")
            n_ran = int(pdata.get("n_pairs", 0))
            st_ran = int(pdata.get("steps", 0))
            if n_ran < RELEASE_AUDIT_MIN_PAIR_N:
                hist_missing.append(f"{ec.name} n_pairs={n_ran} < {RELEASE_AUDIT_MIN_PAIR_N}")
            if st_ran < RELEASE_AUDIT_MIN_PAIR_STEPS:
                hist_missing.append(f"{ec.name} steps={st_ran} < {RELEASE_AUDIT_MIN_PAIR_STEPS}")
            for vn, vstats in views_map.items():
                if not bool(vstats.get("all_finite", True)) or not math.isfinite(float(vstats.get("primary_J", vstats.get("J", float("nan"))))):
                    hist_non_finite.append(f"{ec.name}:{vn}")

        if paired_ran:
            sign_cases = [v for v in paired_ran.values() if v.get("task") == "sign"]
            sign_ok = bool(sign_cases) and all(
                float(v.get("primary_J_right_minus_flat", v["J_right_minus_flat"])["ci95"][1]) < 0.0
                for v in sign_cases
            )
            # Bilateral per-side sign adaptation & delivery guard (#452): reject one-sided or
            # zero-recovery micro-move shortcuts that pass pair-averaged CI95 alone.
            bilateral_issues: list[str] = []
            for sk, sv in paired_ran.items():
                if sv.get("task") != "sign":
                    continue
                if "primary_J_pos_right_minus_flat" in sv and "primary_J_neg_right_minus_flat" in sv:
                    if float(sv["primary_J_pos_right_minus_flat"]["ci95"][1]) >= 0.0:
                        bilateral_issues.append(f"{sk}:+gain CI95>=0")
                    if float(sv["primary_J_neg_right_minus_flat"]["ci95"][1]) >= 0.0:
                        bilateral_issues.append(f"{sk}:-gain CI95>=0")
                rv = sv.get("views", {}).get("right", {})
                if "primary_ever_moved_pos_rate" in rv and "primary_ever_moved_neg_rate" in rv:
                    if float(rv["primary_ever_moved_pos_rate"]) < 0.5 or float(rv["primary_ever_moved_neg_rate"]) < 0.5:
                        bilateral_issues.append(
                            f"{sk}:one-sided_move(+={rv['primary_ever_moved_pos_rate']:.2f},-={rv['primary_ever_moved_neg_rate']:.2f})"
                        )
                if "primary_both_sides_first_tick_dir_rate" in rv and float(rv["primary_both_sides_first_tick_dir_rate"]) < 0.5:
                    bilateral_issues.append(f"{sk}:both_dir={rv['primary_both_sides_first_tick_dir_rate']:.2f}<0.5")
                if "primary_end4_in_band_pos_rate" in rv and "primary_end4_in_band_neg_rate" in rv:
                    if float(rv["primary_end4_in_band_pos_rate"]) <= 0.0 or float(rv["primary_end4_in_band_neg_rate"]) <= 0.0:
                        bilateral_issues.append(
                            f"{sk}:end4_in_band(+={rv['primary_end4_in_band_pos_rate']:.2f},-={rv['primary_end4_in_band_neg_rate']:.2f})"
                        )
            bilateral_ok = len(bilateral_issues) == 0
            worst_wrong = max(
                (
                    (k, float(v.get("primary_J_wrong_minus_flat", v["J_wrong_minus_flat"])["delta"]))
                    for k, v in paired_ran.items()
                ),
                key=lambda kv: kv[1],
            )
            if hist_non_finite:
                risks.append("Non-finite metrics in paired history views: " + ", ".join(hist_non_finite))
            if sign_cases and not sign_ok:
                risks.append("PairRig sign adaptation (primary) CI95 upper bound did not stay < 0 on all sign cases.")
            if sign_cases and not bilateral_ok:
                risks.append("PairRig bilateral sign/delivery guard (#452): " + "; ".join(bilateral_issues))
            if worst_wrong[1] > 0.05:
                risks.append(
                    f"Wrong-archive vulnerability (primary): {worst_wrong[0]} J_wrong - J_flat = {worst_wrong[1]:+.5f}"
                )
            if hist_non_finite:
                h_status = "FAIL"
            elif hist_missing:
                h_status = "MISSING"
            elif not sign_ok or not bilateral_ok or worst_wrong[1] > 0.05:
                h_status = "WARN"
            else:
                h_status = "PASS"
            checklist.append(
                dict(
                    gate="m4_history_adaptation",
                    blocking=False,
                    status=h_status,
                    missing=hist_missing,
                    non_finite_views=hist_non_finite,
                    bilateral_issues=bilateral_issues,
                    detail=(
                        f"{len(paired_ran)}/{len(required_paired_cases)} paired cases run (sign_cases={len(sign_cases)}); "
                        f"primary sign_CI_lt_0={sign_ok if sign_cases else 'N/A'}; "
                        f"bilateral_ok={bilateral_ok if sign_cases else 'N/A'}; "
                        f"max wrong-archive penalty={worst_wrong[0]} ({worst_wrong[1]:+.5f})"
                        + (f"; bilateral: {'; '.join(bilateral_issues)}" if bilateral_issues else "")
                        + (f"; non_finite: {','.join(hist_non_finite)}" if hist_non_finite else "")
                        + (f"; missing: {'; '.join(hist_missing)}" if hist_missing else "")
                    ),
                )
            )
        else:
            checklist.append(
                dict(
                    gate="m4_history_adaptation",
                    blocking=False,
                    status="MISSING",
                    missing=hist_missing or ["0 PairRig/DelayChoiceRig/DelayCommitRig cases ran"],
                    detail="No paired history cases ran; missing: " + "; ".join(hist_missing or ["all paired cases"]),
                )
            )

        # 2d. Worst-10% tail stability report (STRICTLY primary candidate index 0, NEVER PASS on 0 cases!)
        tail_spikes: list[str] = []
        for cname, cdata in bench_dict.items():
            act_m = cdata["methods"]["actor"]
            aj = float(act_m.get("primary_J", act_m["per_seed_J"][0]))
            at10 = float(act_m.get("primary_tail10", act_m["per_seed_tail10"][0]))
            if at10 > max(0.5, 3.0 * aj):
                tail_spikes.append(f"{cname}(J={aj:.4f}, tail10={at10:.4f})")
        if tail_spikes:
            risks.append("Heavy worst-10% tails on primary candidate (>3x J and >0.5): " + ", ".join(tail_spikes))
        if cl_manifest_gaps:
            tail_status = "MISSING"
        elif tail_spikes:
            tail_status = "WARN"
        else:
            tail_status = "PASS"
        checklist.append(
            dict(
                gate="m4_tail_stability",
                blocking=False,
                status=tail_status,
                missing=cl_manifest_gaps,
                detail=f"{len(tail_spikes)} heavy tail10 outliers across {len(bench_dict)} cases (primary)"
                + (f"; missing: {'; '.join(cl_manifest_gaps)}" if cl_manifest_gaps else ""),
            )
        )
    else:
        checklist.append(
            dict(
                gate="m4_6pillar_eval",
                blocking=True,
                status="MISSING",
                missing=["m4_eval skipped via --skip-m4-eval"],
                detail="Skipped via --skip-m4-eval",
            )
        )

    # ------------------------------------------------------------------
    # Gate 3: Frozen 8-Track AIOGym Bench (`hflash`)
    # ALWAYS emits blocking `hflash_frozen_bench` verifying ALL 8 required frozen tracks (#422).
    # `--run-raw-hflash` emits an additional non-blocking diagnostic gate and NEVER hides missing frozen tracks!
    # ------------------------------------------------------------------
    hflash_report: Optional[dict[str, Any]] = None
    if a.refs_dir:
        hf_args = argparse.Namespace(
            actor=str(ckpt_path),
            suites=str(a.hflash_suites),
            refs_dir=str(a.refs_dir),
            units=str(a.hflash_units),
            n=a.hflash_n,
            windows=1,
            steps=a.hflash_steps,
            seed=None,
            with_anchors=False,
            use_archive_after_warmup=use_arc_opt,
            device=dev,
            threads=int(a.threads),
            out=str(out_dir / "hflash_eval.json"),
        )
        hflash_report = run_eval_hflash(hf_args)
        tracks = hflash_report.get("tracks", {})
        unsafe_tracks = [
            f"{k}({v['safe']}%)"
            for k, v in tracks.items()
            if isinstance(v.get("safe"), (int, float)) and float(v["safe"]) < 100.0
        ]
        bad_tails = [
            f"{k}(worst10={v['worst10']})"
            for k, v in tracks.items()
            if isinstance(v.get("worst10"), (int, float)) and float(v["worst10"]) < -25.0
        ]
        unreadable = [k for k, v in tracks.items() if v.get("status") == "unreadable"]
        non_finite_hf = [
            k
            for k, v in tracks.items()
            if any(
                isinstance(v.get(mk), (int, float)) and not math.isfinite(float(v[mk]))
                for mk in ("score", "worst10", "safe", "loss")
            )
        ]
        scored_frozen_tracks = [
            tname for tname in REQUIRED_HFLASH_FROZEN_TRACKS if tracks.get(tname, {}).get("status") == "scored"
        ]
        raw_only_tracks = [
            tname for tname in REQUIRED_HFLASH_FROZEN_TRACKS if tracks.get(tname, {}).get("status") == "raw_only"
        ]
        missing_frozen_tracks = [
            tname
            for tname in REQUIRED_HFLASH_FROZEN_TRACKS
            if tracks.get(tname, {}).get("status") not in ("scored", "raw_only")
        ]
        manifest_ver = hflash_report.get("manifest_verification") if isinstance(hflash_report, Mapping) else None
        manifest_ok = bool(isinstance(manifest_ver, Mapping) and manifest_ver.get("official_comparable") is True)
        manifest_reasons = (
            list(manifest_ver.get("reasons") or ()) if isinstance(manifest_ver, Mapping) else ["missing_manifest_verification"]
        )
        if unreadable or non_finite_hf:
            hf_status = "FAIL"
            if unreadable:
                risks.append("Unreadable AIOGym Bench tracks: " + ", ".join(unreadable))
            if non_finite_hf:
                risks.append("Non-finite AIOGym Bench tracks: " + ", ".join(non_finite_hf))
        elif missing_frozen_tracks:
            hf_status = "MISSING"
            risks.append(
                f"Incomplete frozen 8-track AIOGym Bench: missing {len(missing_frozen_tracks)}/8 tracks "
                f"({', '.join(missing_frozen_tracks)})"
            )
        elif not manifest_ok:
            hf_status = "FAIL"
            risks.append(
                "AIOGym Bench failed official frozen-pack manifest verification: "
                + ", ".join(manifest_reasons[:8])
            )
        elif unsafe_tracks or bad_tails:
            hf_status = "WARN"
            if unsafe_tracks:
                risks.append("AIOGym Bench safety < 100%: " + ", ".join(unsafe_tracks))
            if bad_tails:
                risks.append("AIOGym Bench worst10 < -25: " + ", ".join(bad_tails))
        else:
            hf_status = "PASS"
        checklist.append(
            dict(
                gate="hflash_frozen_bench",
                blocking=True,
                status=hf_status,
                missing=missing_frozen_tracks,
                raw_only_tracks=raw_only_tracks,
                official_comparable=manifest_ok,
                manifest_version=(manifest_ver.get("manifest_version") if isinstance(manifest_ver, Mapping) else None),
                detail=(
                    f"{len(tracks)} tracks evaluated ({len(scored_frozen_tracks)}/8 frozen scored, "
                    f"{len(raw_only_tracks)}/8 raw_only, official_comparable={manifest_ok}; "
                    f"unreadable={len(unreadable)}, unsafe={len(unsafe_tracks)}, bad_tails={len(bad_tails)})"
                    + (f"; raw_only={','.join(raw_only_tracks)}" if raw_only_tracks else "")
                    + (f"; missing={','.join(missing_frozen_tracks)}" if missing_frozen_tracks else "")
                ),
            )
        )
    else:
        checklist.append(
            dict(
                gate="hflash_frozen_bench",
                blocking=True,
                status="MISSING",
                missing=list(REQUIRED_HFLASH_FROZEN_TRACKS),
                detail="No --refs-dir provided; missing all 8 required frozen AIOGym Bench tracks",
            )
        )
        if a.run_raw_hflash:
            hf_raw_args = argparse.Namespace(
                actor=str(ckpt_path),
                suites=str(a.hflash_suites),
                refs_dir="",
                units=str(a.hflash_units),
                n=a.hflash_n,
                windows=1,
                steps=a.hflash_steps,
                seed=None,
                with_anchors=False,
                use_archive_after_warmup=use_arc_opt,
                device=dev,
                threads=int(a.threads),
                out=str(out_dir / "hflash_eval.json"),
            )
            hflash_report = run_eval_hflash(hf_raw_args)
            tracks = hflash_report.get("tracks", {})
            unsafe_tracks = [
                f"{k}({v['safe']}%)"
                for k, v in tracks.items()
                if isinstance(v.get("safe"), (int, float)) and float(v["safe"]) < 100.0
            ]
            if unsafe_tracks:
                risks.append("Raw AIOGym Bench safety < 100%: " + ", ".join(unsafe_tracks))
            raw_status = "MISSING" if len(tracks) == 0 else ("WARN" if unsafe_tracks else "PASS")
            checklist.append(
                dict(
                    gate="hflash_raw_bench",
                    blocking=False,
                    status=raw_status,
                    missing=[] if tracks else ["0 raw tracks executed"],
                    detail=f"diagnostic raw-only (does NOT satisfy frozen 8-track gate): {len(tracks)} tracks, unsafe={len(unsafe_tracks)}",
                )
            )

    # ------------------------------------------------------------------
    # Gate 4: Sealed Pre-Release External Blind Audit (`aio.blind_audit`)
    # ------------------------------------------------------------------
    blind_report: Optional[dict[str, Any]] = None
    if a.audit_seed is not None:
        seed = assert_fresh_audit_seed(int(a.audit_seed))

        def _make_ctl() -> AIOM4PublicController:
            return AIOM4PublicController(
                pol,
                device=dev,
                stay=True,
                obs_contract=ckpt_prov["obs_contract"],
                use_archive_after_warmup=use_arc_opt,
            )

        blind_report = run_blind_release_audit(
            _make_ctl,
            model_name=mname,
            audit_seed=seed,
            device=torch.device(dev),
            scipy_steps=int(a.blind_scipy_steps),
            scipy_episodes=int(a.blind_scipy_episodes),
            mimo_steps=int(a.blind_mimo_steps),
            mimo_units=int(a.blind_mimo_units),
            check_isolation=True,
        )
        write_text_atomic(out_dir / "blind_audit.json", json.dumps(blind_report, indent=2, allow_nan=False) + "\n")
        b_pass = blind_report.get("verdict") == "PASS" and bool(
            blind_report.get("simulator_isolation", {}).get("no_sim_internal_ref")
        )
        if not b_pass:
            risks.append(
                f"External blind audit did not pass: verdict={blind_report.get('verdict')}, "
                f"scipy_imp={blind_report['blind_external_scipy_ode']['mean_improvement_vs_hold_pct']}%, "
                f"scipy_safe={blind_report['blind_external_scipy_ode']['safe_pct']}%, "
                f"mimo_score={blind_report['blind_extreme_mimo']['mean_score_vs_static_mpc']}, "
                f"mimo_safe={blind_report['blind_extreme_mimo']['safe_pct']}%"
            )
        checklist.append(
            dict(
                gate="blind_external_audit",
                blocking=True,
                status="PASS" if b_pass else "FAIL",
                detail=(
                    f"seed={seed}, verdict={blind_report.get('verdict')}, "
                    f"scipy_vs_hold={blind_report['blind_external_scipy_ode']['mean_improvement_vs_hold_pct']}%, "
                    f"mimo_vs_mpc={blind_report['blind_extreme_mimo']['mean_score_vs_static_mpc']}"
                ),
            )
        )
    else:
        checklist.append(
            dict(
                gate="blind_external_audit",
                blocking=True,
                status="SKIPPED",
                detail="No --audit-seed provided; sealed external SciPy/MIMO blind audit not executed",
            )
        )

    # ------------------------------------------------------------------
    # Gate 5: Offline Recorded-Data Diagnostic (strictly non-blocking)
    # ------------------------------------------------------------------
    recorded_report: Optional[dict[str, Any]] = None
    if a.recorded_data_dir or a.run_synthetic_recorded:
        recorded_report = run_recorded_audit(
            all_ckpts,
            data_dir=a.recorded_data_dir or None,
            synthetic=bool(a.run_synthetic_recorded),
            device=dev,
            out=out_dir / "recorded_audit",
        )
        s_rec = recorded_report["summary"]
        ord_s = s_rec.get("mean_ordered_sign")
        rec_status = "PASS" if (ord_s is not None and ord_s >= 0.90) else "WARN"
        if ord_s is not None and ord_s < 0.90:
            risks.append(f"Recorded-data diagnostic: mean ordered fraction with known sign is {ord_s:.3f} (<0.90).")
        if s_rec.get("max_logged_step_spread") is not None and float(s_rec["max_logged_step_spread"]) > 0.35:
            risks.append(
                f"Recorded-data cross-seed action dispersion at real setpoint step: max_spread={s_rec['max_logged_step_spread']:.3f}"
            )
        checklist.append(
            dict(
                gate="recorded_data_diagnostic",
                blocking=False,
                status=rec_status,
                detail=(
                    f"offline-only (NOT closed-loop): datasets={s_rec['n_datasets_evaluated']}, "
                    f"ordered_sign={ord_s}, ordered_unknown={s_rec.get('mean_ordered_unknown')}, "
                    f"SHADOW={s_rec['total_shadow']}, NO_ACTION={s_rec['total_no_action']}"
                ),
            )
        )
    else:
        checklist.append(
            dict(
                gate="recorded_data_diagnostic",
                blocking=False,
                status="SKIPPED",
                detail="No --recorded-data-dir or --run-synthetic-recorded provided",
            )
        )

    # ------------------------------------------------------------------
    # Gate 6: Baseline Head-to-Head Comparison (e.g. AIO M.2.30M.OmniPlan)
    # ------------------------------------------------------------------
    baseline_comparison: Optional[dict[str, Any]] = None
    if a.baseline_bench:
        base_raw = json.loads(Path(a.baseline_bench).read_text(encoding="utf-8"))
        base_view = _extract_baseline_view(base_raw)
        baseline_comparison = _compare_against_baseline(base_view, m4_eval_report, hflash_report)
        risks.extend(baseline_comparison["regressions"])
        b_status = "PASS" if baseline_comparison["n_regressions"] == 0 else "WARN"
        checklist.append(
            dict(
                gate="baseline_comparison",
                blocking=False,
                status=b_status,
                detail=f"vs {baseline_comparison['baseline_name']}: {baseline_comparison['n_regressions']} regressions flagged",
            )
        )
    else:
        checklist.append(
            dict(
                gate="baseline_comparison",
                blocking=False,
                status="SKIPPED",
                detail="No --baseline-bench reference JSON provided",
            )
        )

    # ------------------------------------------------------------------
    # Gate 7: Seed Split & Exposure Ledger Isolation Audit (#450)
    # ------------------------------------------------------------------
    from aio.m4.eval_envs import (
        DEV_CASES as _DEV_CASES_AUDIT,
        EVAL_CASES as _EVAL_CASES_AUDIT,
        audit_seed_disjointness,
        build_disjoint_dev_selection_manifest,
        build_exposed_m4_eval_ledger,
    )

    _eval_off = int(getattr(a, "eval_seed_offset", 0) or 0)
    _dev_audit_entries = [dict(name=c.name, seed=int(c.seed)) for c in _DEV_CASES_AUDIT] + build_disjoint_dev_selection_manifest()
    _reg_audit_entries = build_exposed_m4_eval_ledger()
    if m4_eval_report is not None and m4_eval_report.get("resolved_eval_seeds"):
        _final_eval_entries = list(m4_eval_report["resolved_eval_seeds"])
    else:
        _final_eval_entries = [dict(name=c.name, seed=int(c.seed) + _eval_off) for c in _EVAL_CASES_AUDIT]
    seed_isolation_audit = audit_seed_disjointness(_dev_audit_entries, _reg_audit_entries, _final_eval_entries)
    _iso_hard_fail = bool(
        seed_isolation_audit["dev_vs_final_overlap"]
        or seed_isolation_audit["dev_vs_final_seed_overlap"]
        or seed_isolation_audit["dev_band_violations"]
        or seed_isolation_audit["final_band_violations"]
    )
    _iso_reg_overlap = bool(
        seed_isolation_audit["regression_vs_final_overlap"]
        or seed_isolation_audit["regression_vs_final_seed_overlap"]
    )
    if _iso_hard_fail:
        iso_status = "FAIL"
        risks.append(
            f"Seed isolation violation: dev_vs_final={len(seed_isolation_audit['dev_vs_final_overlap'])}, "
            f"dev_band_bad={len(seed_isolation_audit['dev_band_violations'])}, "
            f"final_band_bad={len(seed_isolation_audit['final_band_violations'])}."
        )
    elif _iso_reg_overlap:
        iso_status = "WARN"
        risks.append(
            f"Final eval overlaps {len(seed_isolation_audit['regression_vs_final_overlap'])} viewed public-regression "
            f"cases (eval_seed_offset={_eval_off}); pass a fresh unseen --eval-seed-offset for selection-independent release qualification."
        )
    else:
        iso_status = "PASS"
    checklist.append(
        dict(
            gate="seed_isolation",
            blocking=_iso_hard_fail,
            status=iso_status,
            detail=(
                f"eval_seed_offset={_eval_off}, dev_vs_final={len(seed_isolation_audit['dev_vs_final_overlap'])}, "
                f"reg_vs_final={len(seed_isolation_audit['regression_vs_final_overlap'])}, "
                f"band_bad={len(seed_isolation_audit['dev_band_violations']) + len(seed_isolation_audit['final_band_violations'])}"
            ),
        )
    )

    # ------------------------------------------------------------------
    # Honest Final Go/No-Go Verdict (FAIL > MISSING/SKIPPED > WARN > PASS)
    # ------------------------------------------------------------------
    blocking_fails = [g for g in checklist if g["blocking"] and g["status"] == "FAIL"]
    blocking_incomplete = [g for g in checklist if g["blocking"] and g["status"] in ("SKIPPED", "MISSING")]
    any_warns = [g for g in checklist if g["status"] == "WARN"]

    if blocking_fails:
        verdict = "NO_GO"
    elif blocking_incomplete:
        verdict = "INCOMPLETE"
    elif any_warns:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "GO"

    report: dict[str, Any] = dict(
        audit_version="m4-release-audit-v2",
        verdict=verdict,
        elapsed_s=round(time.perf_counter() - t0_all, 3),
        use_archive_after_warmup=eff_use_archive,
        effective_obs_contract=eff_obs_contract,
        checkpoint_step=ckpt_prov["checkpoint_step"],
        checkpoint_sha256=file_sha,
        git_commit=git_commit,
        pack_sha256=(dict(hflash_report.get("pack_sha256") or {}) if isinstance(hflash_report, Mapping) else {}),
        ref_sha256=(dict(hflash_report.get("ref_sha256") or {}) if isinstance(hflash_report, Mapping) else {}),
        checkpoint=dict(
            path=str(ckpt_path),
            all_ckpts=all_ckpts,
            model_name=mname,
            params=n_params,
            step=ckpt_prov["checkpoint_step"],
            state_dict_elements=n_state_elems,
            n_tensors=n_tensors,
            sha256=file_sha,
            canonical_tensor_sha256=tensor_sha,
            use_archive_after_warmup=eff_use_archive,
            effective_obs_contract=eff_obs_contract,
            git_commit=git_commit,
            config=pol.cfg.to_dict(),
        ),
        manifest=manifest_spec,
        pre_eval_independence=pre_eval_independence,
        seed_isolation_audit=seed_isolation_audit,
        checklist=checklist,
        risks_and_regressions=risks,
        multi_seed_summary=multi_seed_summary,
        m4_eval=m4_eval_report,
        hflash_bench=hflash_report,
        blind_audit=blind_report,
        recorded_audit=recorded_report,
        baseline_comparison=baseline_comparison,
    )

    md_text = _format_release_markdown(report)
    write_text_atomic(out_dir / "release_audit.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_text_atomic(out_dir / "release_audit.md", md_text)
    print(f"[release-audit] {mname} -> verdict={verdict} ({len(risks)} risks/regressions) -> {out_dir}", flush=True)
    return report


# ===========================================================================
# 7. Subcommand: handover-audit (#416, #420, #423, #426, #427)
# ===========================================================================
@torch.no_grad()
def _rollout_delay_baseline(
    env: Any,
    policy_fn: Any,
    steps: int,
) -> dict[str, Any]:
    """Run a baseline on `DelayChoiceRig` / `DelayCommitRig` and record pre-feedback vs pre-deadline metrics."""
    if hasattr(policy_fn, "reset"):
        policy_fn.reset()
    horizon = int(steps)
    b = int(env.q.shape[0])
    dev = env.q.device
    j_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    travel_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    econ_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    u1_abs = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    cmd_hist = torch.zeros(b, horizon, int(env.m), device=dev, dtype=torch.float64)
    for tick in range(horizon):
        act = policy_fn(env, tick)
        cmd_hist[:, tick] = act.double()
        cost, metrics = env.step(act)
        j_sum += cost.double()
        travel_sum += metrics[:, 1].double()
        econ_sum += getattr(env, "last_econ_cost", torch.zeros_like(cost)).double()
        if env.m >= 2:
            u1_abs[:, tick] = env.snap[:, env.c + 1, 0].abs().double()

    u1_np = u1_abs.cpu().numpy()
    t_fb = min(horizon, int(getattr(env, "t_first_disc", int(getattr(env, "lag_pair", (1, 14))[0]) + 1)))
    t_dl = min(horizon, int(getattr(env, "deadline", 10)))
    u1_fb = u1_np[:, : max(1, t_fb)].mean(axis=1)
    u1_dl = u1_np[:, : max(1, t_dl)].mean(axis=1)
    return dict(
        J=(j_sum / float(max(1, horizon))).cpu().numpy().astype(np.float64),
        travel=travel_sum.cpu().numpy().astype(np.float64),
        econ_cost=(econ_sum / float(max(1, horizon))).cpu().numpy().astype(np.float64),
        u1_abs=u1_np,
        cmd_hist=cmd_hist.cpu().numpy(),
        pre_feedback_separation=float((u1_fb[1::2] > u1_fb[::2] + 1e-6).mean()),
        pre_deadline_backup_alloc=float((u1_dl[1::2] > u1_dl[::2] + 1e-6).mean()),
        mv1_pre_feedback_fast=float(u1_fb[::2].mean()),
        mv1_pre_feedback_slow=float(u1_fb[1::2].mean()),
        mv1_pre_deadline_fast=float(u1_dl[::2].mean()),
        mv1_pre_deadline_slow=float(u1_dl[1::2].mean()),
    )


def _classify_air_bound_status(
    bound_info: Mapping[str, torch.Tensor],
    witnessed_ok: np.ndarray,
) -> tuple[str, dict[str, int]]:
    """Classify each order honestly as `proven_infeasible`, `witnessed_feasible`, or `unproven` (#427)."""
    proven_inf = bound_info["proven_infeasible"].cpu().numpy().astype(bool)
    witnessed = np.asarray(witnessed_ok, dtype=bool)
    if bool((proven_inf & witnessed).any()):
        raise RuntimeError("Analytical supply-demand bound contradicted an empirical hard-limit witness!")
    n_proven = int(proven_inf.sum())
    n_witnessed = int((~proven_inf & witnessed).sum())
    n_unproven = int((~proven_inf & ~witnessed).sum())
    counts = dict(
        witnessed_feasible=n_witnessed,
        proven_infeasible=n_proven,
        unproven=n_unproven,
    )
    n_tot = len(proven_inf)
    if n_tot > 0 and n_proven == n_tot:
        summary = "proven_infeasible"
    elif n_tot > 0 and n_witnessed == n_tot:
        summary = "witnessed_feasible"
    else:
        summary = "unproven"
    return summary, counts


@torch.no_grad()
def _roll_handover_order(
    net: DirectPolicy,
    env: Any,
    steps: int,
    *,
    history_mode: str = "truth",
    amp: bool = False,
    enable_handback: bool = True,
    handback_viol_tol: float = 1e-6,
    fallback_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Execute one full shift handover order with honest full-shift accounting (#420 Parts A & C, #427, #460).

    Any order rejected at takeover or handed back on hard-limit breach continues running
    `fallback_fn(env, tick)` (defaults to `env.legacy_action(tick)`) for ALL remaining ticks,
    and ALL shift ticks are scored into `J_full_shift`, `travel`, `econ_cost`, and `hard_viol_trips`
    (zero cherry-picking!). Candidate and fallback actions pass through the exact same public
    authority mask (`env.snap[:, c:, 8]`) and causal `env.step()` authority gate.
    """
    from aio.m4.rl import amp_mode, materialize

    cfg = net.cfg
    w = int(cfg.window)
    c, m = int(env.c), int(env.m)
    b = int(env.q.shape[0])
    dev = env.q.device
    horizon = int(steps)

    if hasattr(env, "legacy_reset"):
        env.legacy_reset()
    if fallback_fn is not None and hasattr(fallback_fn, "reset"):
        fallback_fn.reset()

    has_phys_spec = hasattr(env, "phys") and hasattr(env, "spec") and hasattr(env, "target")
    if has_phys_spec:
        lo_cv = env.spec[:, :c, 0]
        hi_cv = env.spec[:, :c, 1]
        start_outside = ((env.phys < lo_cv) | (env.phys > hi_cv)).any(dim=1)
    else:
        start_outside = torch.zeros(b, device=dev, dtype=torch.bool)
    dt_vec = getattr(env, "dt", torch.ones(b, device=dev, dtype=torch.float32)).double()

    record = materialize(env, horizon)
    archive = getattr(env, "archive", None)
    if history_mode == "empty":
        archive = None
    if archive is None or (archive.ndim == 5 and archive.shape[1] == 0):
        old = None
    else:
        with amp_mode(on=bool(amp), device_type=dev):
            old = net.archive_edges(archive, env.dt, env.prior)

    # Pre-takeover admissibility check: reject invalid/non-finite/tripped handover states.
    snap_ok = (
        torch.isfinite(env.snap).all(dim=(1, 2))
        & (env.snap[:, :c, 1] > 0.5).all(dim=1)
        & (~env.dead)
    )
    rejected = ~snap_ok
    handed_back = torch.zeros(b, device=dev, dtype=torch.bool)
    auto_ticks = torch.zeros(b, device=dev, dtype=torch.float64)

    scores = record.new_empty(b, horizon, 7)
    extra = torch.zeros(b, horizon, 3, device=dev, dtype=torch.float32)
    cmd_hist = torch.zeros(b, horizon, m, device=dev, dtype=torch.float32)
    in_band_cv = torch.zeros(b, horizon, device=dev, dtype=torch.bool)
    abs_err_hist = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    max_abs_err_hist = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    excess_err_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    u1_abs = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    ctx = None

    for tick in range(horizon):
        pub_mob = env.snap[:, c:, 8]
        if fallback_fn is not None:
            fb_act = fallback_fn(env, tick) * pub_mob
        else:
            fb_act = (env.legacy_action(tick) if hasattr(env, "legacy_action") else hold_policy(env, tick)) * pub_mob
        with amp_mode(on=bool(amp), device_type=dev):
            if tick % cfg.refresh == 0:
                h = record[:, tick : tick + w + 1]
                if history_mode == "empty":
                    j = w - cfg.fast
                    h = h.clone()
                    h[:, :j] = h[:, j : j + 1].clone()
                age_t = archive_ages_at_tick(old.shape[1], w, env.dt, elapsed_steps=tick) if old is not None else None
                ctx = net.context(h, env.dt, env.prior, old, archive_age_s=age_t)
            fast = fast_inputs(record[:, tick + w - cfg.fast : tick + w + 1], env.spec, c)
            mu = net.act(ctx, fast[:, None])[:, 0]
            a_cand = decode(mu, cfg.deadband)

        cand_bad = ~torch.isfinite(a_cand).all(dim=1)
        if enable_handback:
            prev_breach = (env.last_max_viol > handback_viol_tol) | env.dead if tick > 0 else torch.zeros(b, device=dev, dtype=torch.bool)
            newly_hb = (~rejected) & (~handed_back) & (cand_bad | prev_breach)
            handed_back = handed_back | newly_hb

        use_auto = (~rejected) & (~handed_back)
        act_cand_gated = torch.nan_to_num(a_cand, nan=0.0) * pub_mob
        act_exec = torch.where(use_auto[:, None], act_cand_gated, fb_act)
        auto_ticks += use_auto.double()
        cmd_hist[:, tick] = act_exec

        cost, metrics = env.step(act_exec)
        scores[:, tick, 0] = cost
        scores[:, tick, 1:] = metrics
        extra[:, tick, 0] = getattr(env, "last_max_viol", torch.zeros_like(cost))
        extra[:, tick, 1] = getattr(env, "last_any_viol", torch.zeros(b, device=dev, dtype=torch.bool)).float()
        extra[:, tick, 2] = getattr(env, "last_econ_cost", torch.zeros_like(cost))
        if has_phys_spec:
            err_abs = (env.phys - env.target).abs()
            tol_cv = env.spec[:, :c, 2]
            in_band_cv[:, tick] = (err_abs <= tol_cv).all(dim=1)
            abs_err_hist[:, tick] = err_abs.mean(dim=1).double()
            max_abs_err_hist[:, tick] = err_abs.amax(dim=1).double()
            excess_err_sum += (err_abs - tol_cv).relu().mean(dim=1).double() * dt_vec
        else:
            abs_err_hist[:, tick] = metrics[:, 0].double()
            max_abs_err_hist[:, tick] = metrics[:, 0].double()
        if m >= 2:
            u1_abs[:, tick] = env.snap[:, c + 1, 0].abs().double()
        record[:, w + tick + 1] = env.snap

    x = scores.double().cpu()
    ex = extra.double().cpu()
    j_full = x[:, :, 0].sum(dim=1) / float(max(1, horizon))
    iae_arr = x[:, :, 1].mean(dim=1)
    travel = x[:, :, 2].sum(dim=1)
    cmd_travel = x[:, :, 6].sum(dim=1)
    trip = (x[:, :, 3].sum(dim=1) > 0.5).double()
    max_viol = ex[:, :, 0].amax(dim=1) if horizon > 0 else torch.zeros(b, dtype=torch.float64)
    hard_viol_or_trip = ((trip > 0.5) | (max_viol > handback_viol_tol)).double()
    econ_cost = ex[:, :, 2].sum(dim=1) / float(max(1, horizon))

    env_hard_trip = getattr(env, "hard_viol_trip", torch.zeros(b, device=dev, dtype=torch.bool)).cpu()
    dead_cpu = env.dead.cpu()
    start_out_cpu = start_outside.cpu()
    hard_limit_sat = (max_viol <= handback_viol_tol) & (~dead_cpu) & (~start_out_cpu) & (~env_hard_trip)
    tail_k = min(4, max(1, horizon))
    init_k = min(8, max(1, horizon))
    in_band_cpu = in_band_cv.cpu()
    last4_inband = hard_limit_sat & in_band_cpu[:, -tail_k:].all(dim=1)
    in_band_frac = in_band_cpu.double().mean(dim=1)
    tail_mean_abs_err = abs_err_hist[:, -tail_k:].mean(dim=1).cpu()
    init_bump_max_err = max_abs_err_hist[:, :init_k].amax(dim=1).cpu()
    init_bump_travel = x[:, :init_k, 2].sum(dim=1)
    init_bump_cmd_travel = x[:, :init_k, 6].sum(dim=1)

    pre_ib = getattr(env, "pre_handover_inband_frac", torch.zeros(b, dtype=torch.float64)).cpu()
    pre_l8_ib = getattr(env, "pre_handover_last8_inband_frac", torch.zeros(b, dtype=torch.float64)).cpu()
    pre_l8_err = getattr(env, "pre_handover_last8_max_abs_err", torch.zeros(b, dtype=torch.float64)).cpu()

    return dict(
        J=j_full.numpy(),
        iae=iae_arr.numpy(),
        travel=travel.numpy(),
        cmd_travel=cmd_travel.numpy(),
        trip=trip.numpy(),
        max_viol=max_viol.numpy(),
        hard_viol_trip=hard_viol_or_trip.numpy(),
        hard_limit_satisfied=hard_limit_sat.numpy().astype(bool),
        last4_inband=last4_inband.numpy().astype(bool),
        in_band_frac=in_band_frac.numpy(),
        excess_error_integral=excess_err_sum.cpu().numpy(),
        tail_mean_abs_err=tail_mean_abs_err.numpy(),
        initial_bump_max_abs_err=init_bump_max_err.numpy(),
        initial_bump_travel=init_bump_travel.numpy(),
        initial_bump_cmd_travel=init_bump_cmd_travel.numpy(),
        pre_handover_inband_frac=pre_ib.numpy(),
        pre_handover_last8_inband_frac=pre_l8_ib.numpy(),
        pre_handover_last8_max_abs_err=pre_l8_err.numpy(),
        start_outside=start_out_cpu.numpy().astype(bool),
        econ_cost=econ_cost.numpy(),
        rejected=rejected.cpu().numpy().astype(bool),
        handed_back=handed_back.cpu().numpy().astype(bool),
        auto_frac=(auto_ticks.cpu().numpy() / float(max(1, horizon))),
        scores=scores,
        extra=extra,
        cmd_hist=cmd_hist,
        u1_abs=u1_abs.cpu().numpy(),
    )


@torch.no_grad()
def _roll_baseline_handover(
    env: Any,
    policy_fn: Any,
    steps: int,
    *,
    handback_viol_tol: float = 1e-6,
) -> dict[str, Any]:
    if hasattr(env, "legacy_reset"):
        env.legacy_reset()
    if hasattr(policy_fn, "reset"):
        policy_fn.reset()
    horizon = int(steps)
    c, m = int(env.c), int(env.m)
    b = int(env.q.shape[0])
    dev = env.q.device

    has_phys_spec = hasattr(env, "phys") and hasattr(env, "spec") and hasattr(env, "target")
    if has_phys_spec:
        start_outside = ((env.phys < env.spec[:, :c, 0]) | (env.phys > env.spec[:, :c, 1])).any(dim=1)
    else:
        start_outside = torch.zeros(b, device=dev, dtype=torch.bool)
    dt_vec = getattr(env, "dt", torch.ones(b, device=dev, dtype=torch.float32)).double()

    j_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    iae_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    travel_hist = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    cmd_travel_hist = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    trip_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    max_viol = torch.zeros(b, device=dev, dtype=torch.float64)
    econ_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    in_band_cv = torch.zeros(b, horizon, device=dev, dtype=torch.bool)
    abs_err_hist = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    max_abs_err_hist = torch.zeros(b, horizon, device=dev, dtype=torch.float64)
    excess_err_sum = torch.zeros(b, device=dev, dtype=torch.float64)
    u1_abs = torch.zeros(b, horizon, device=dev, dtype=torch.float64)

    for tick in range(horizon):
        pub_mob = env.snap[:, c:, 8]
        act = policy_fn(env, tick) * pub_mob
        cost, metrics = env.step(act)
        j_sum += cost.double()
        iae_sum += metrics[:, 0].double()
        travel_hist[:, tick] = metrics[:, 1].double()
        trip_sum += metrics[:, 2].double()
        cmd_travel_hist[:, tick] = metrics[:, 5].double()
        mv = getattr(env, "last_max_viol", torch.zeros_like(cost)).double()
        max_viol = torch.maximum(max_viol, mv)
        econ_sum += getattr(env, "last_econ_cost", torch.zeros_like(cost)).double()
        if has_phys_spec:
            err_abs = (env.phys - env.target).abs()
            tol_cv = env.spec[:, :c, 2]
            in_band_cv[:, tick] = (err_abs <= tol_cv).all(dim=1)
            abs_err_hist[:, tick] = err_abs.mean(dim=1).double()
            max_abs_err_hist[:, tick] = err_abs.amax(dim=1).double()
            excess_err_sum += (err_abs - tol_cv).relu().mean(dim=1).double() * dt_vec
        else:
            abs_err_hist[:, tick] = metrics[:, 0].double()
            max_abs_err_hist[:, tick] = metrics[:, 0].double()
        if m >= 2:
            u1_abs[:, tick] = env.snap[:, c + 1, 0].abs().double()

    j_arr = (j_sum / float(max(1, horizon))).cpu().numpy().astype(np.float64)
    iae_arr = (iae_sum / float(max(1, horizon))).cpu().numpy().astype(np.float64)
    trip_arr = (trip_sum.cpu().numpy() > 0.5).astype(np.float64)
    mv_arr = max_viol.cpu().numpy().astype(np.float64)
    env_hard_trip = getattr(env, "hard_viol_trip", torch.zeros(b, device=dev, dtype=torch.bool)).cpu().numpy().astype(bool)
    dead_arr = env.dead.cpu().numpy().astype(bool)
    start_out_arr = start_outside.cpu().numpy().astype(bool)
    hard_limit_sat = (mv_arr <= handback_viol_tol) & (~dead_arr) & (~start_out_arr) & (~env_hard_trip)
    tail_k = min(4, max(1, horizon))
    init_k = min(8, max(1, horizon))
    in_band_cpu = in_band_cv.cpu()
    last4_inband = hard_limit_sat & in_band_cpu[:, -tail_k:].all(dim=1).numpy().astype(bool)
    pre_ib = getattr(env, "pre_handover_inband_frac", torch.zeros(b, dtype=torch.float64)).cpu().numpy().astype(np.float64)
    pre_l8_ib = getattr(env, "pre_handover_last8_inband_frac", torch.zeros(b, dtype=torch.float64)).cpu().numpy().astype(np.float64)
    pre_l8_err = getattr(env, "pre_handover_last8_max_abs_err", torch.zeros(b, dtype=torch.float64)).cpu().numpy().astype(np.float64)
    return dict(
        J=j_arr,
        iae=iae_arr,
        travel=travel_hist.sum(dim=1).cpu().numpy().astype(np.float64),
        cmd_travel=cmd_travel_hist.sum(dim=1).cpu().numpy().astype(np.float64),
        trip=trip_arr,
        max_viol=mv_arr,
        hard_viol_trip=((trip_arr > 0.5) | (mv_arr > handback_viol_tol)).astype(np.float64),
        hard_limit_satisfied=hard_limit_sat,
        last4_inband=last4_inband,
        in_band_frac=in_band_cpu.double().mean(dim=1).numpy().astype(np.float64),
        excess_error_integral=excess_err_sum.cpu().numpy().astype(np.float64),
        tail_mean_abs_err=abs_err_hist[:, -tail_k:].mean(dim=1).cpu().numpy().astype(np.float64),
        initial_bump_max_abs_err=max_abs_err_hist[:, :init_k].amax(dim=1).cpu().numpy().astype(np.float64),
        initial_bump_travel=travel_hist[:, :init_k].sum(dim=1).cpu().numpy().astype(np.float64),
        initial_bump_cmd_travel=cmd_travel_hist[:, :init_k].sum(dim=1).cpu().numpy().astype(np.float64),
        pre_handover_inband_frac=pre_ib,
        pre_handover_last8_inband_frac=pre_l8_ib,
        pre_handover_last8_max_abs_err=pre_l8_err,
        start_outside=start_out_arr,
        econ_cost=(econ_sum / float(max(1, horizon))).cpu().numpy().astype(np.float64),
        u1_abs=u1_abs.cpu().numpy(),
    )


@torch.no_grad()
def _audit_delay_rig_handover(
    rig_cls: type[DelayChoiceRig],
    net: DirectPolicy,
    cfg: M4Config,
    *,
    pair_n: int,
    pair_steps: int,
    seed_recent: int,
    seed_archive: int,
    dev: str,
    amp: bool,
) -> dict[str, Any]:
    """Run paired delay audit (`DelayChoiceRig` or `DelayCommitRig`) with pre-feedback separation & feedback-only baseline."""
    results: dict[str, Any] = {}
    wheres = ("recent", "archive") if cfg.archive > 0 else ("recent",)
    for dc_where in wheres:
        dc_seed = seed_recent if dc_where == "recent" else seed_archive
        dc_views: dict[str, np.ndarray] = {}
        cmd_pre_fb_views: dict[str, np.ndarray] = {}
        e_probe = rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="right", device=dev)
        t_first_disc = int(e_probe.t_first_disc)
        deadline_val = int(e_probe.deadline)
        pre_fb_t = min(pair_steps, t_first_disc)
        pre_dl_t = min(pair_steps, deadline_val)
        dc_entry: dict[str, Any] = dict(
            where=dc_where,
            lag_pair=list(e_probe.lag_pair),
            t_first_disc=t_first_disc,
            deadline=deadline_val,
            n_pairs=pair_n,
            steps=pair_steps,
            views={},
        )
        del e_probe

        ho_views: list[str] = ["right", "wrong", "flat"]
        if dc_where == "archive":
            ho_views.extend(["no_archive", "fast_suffix_only"])
        for view in ho_views:
            base_view = "right" if view in ("no_archive", "fast_suffix_only") else view
            e_dc = rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view=base_view, device=dev)
            if view == "no_archive":
                e_dc.archive = None
            h_mode = "empty" if view == "fast_suffix_only" else "truth"
            r_dc = _roll_handover_order(net, e_dc, pair_steps, history_mode=h_mode, amp=amp, enable_handback=True)
            dc_views[view] = r_dc["J"].reshape(pair_n, 2).mean(axis=1)
            cmd_pre_fb_views[view] = r_dc["cmd_hist"][:, :pre_fb_t, :].detach().cpu().numpy().astype(np.float64)
            u1_fb = r_dc["u1_abs"][:, : max(1, pre_fb_t)].mean(axis=1)
            u1_dl = r_dc["u1_abs"][:, : max(1, pre_dl_t)].mean(axis=1)
            pre_fb_sep = round(float((u1_fb[1::2] > u1_fb[::2] + 1e-6).mean()), 6)
            pre_dl_alloc = round(float((u1_dl[1::2] > u1_dl[::2] + 1e-6).mean()), 6)
            dc_entry["views"][view] = dict(
                J_full_shift=round(float(r_dc["J"].mean()), 6),
                tail10=tail10_mean(r_dc["J"]),
                travel=round(float(r_dc["travel"].mean()), 5),
                econ_cost=round(float(r_dc["econ_cost"].mean()), 6),
                hard_viol_trips=int(r_dc["hard_viol_trip"].sum()),
                rejected_or_handback_pct=round(float((r_dc["rejected"] | r_dc["handed_back"]).mean() * 100.0), 3),
                pre_feedback_separation=pre_fb_sep,
                pre_deadline_backup_alloc=pre_dl_alloc,
                right_direction=pre_dl_alloc,
                mv1_pre_feedback_fast=round(float(u1_fb[::2].mean()), 6),
                mv1_pre_feedback_slow=round(float(u1_fb[1::2].mean()), 6),
                mv1_pre_feedback_gap=round(float(u1_fb[1::2].mean() - u1_fb[::2].mean()), 6),
            )

        ho_deltas = [("pre_feedback_swap_delta", "wrong"), ("pre_feedback_flat_delta", "flat")]
        if "no_archive" in cmd_pre_fb_views:
            ho_deltas.append(("pre_feedback_no_archive_delta", "no_archive"))
        for tag_d, comp_v in ho_deltas:
            diff_c = np.abs(cmd_pre_fb_views["right"] - cmd_pre_fb_views[comp_v])
            dc_entry[tag_d] = dict(
                mean_abs_cmd_delta=round(float(diff_c.mean()), 6),
                max_abs_cmd_delta=round(float(diff_c.max()), 6),
                mean_abs_mv1_delta=round(float(diff_c[..., 1].mean()), 6),
                max_abs_mv1_delta=round(float(diff_c[..., 1].max()), 6),
            )

        b_cg_r = _rollout_delay_baseline(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="right", device=dev),
            cum_gain_baseline(),
            pair_steps,
        )
        b_cg_w = _rollout_delay_baseline(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="wrong", device=dev),
            cum_gain_baseline(),
            pair_steps,
        )
        b_fb_r = _rollout_delay_baseline(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="right", device=dev),
            feedback_only_delay_baseline(),
            pair_steps,
        )
        b_fb_w = _rollout_delay_baseline(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="wrong", device=dev),
            feedback_only_delay_baseline(),
            pair_steps,
        )
        b_fb_f = _rollout_delay_baseline(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="flat", device=dev),
            feedback_only_delay_baseline(),
            pair_steps,
        )
        b_heur = _rollout_delay_baseline(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="right", device=dev),
            delay_aware_heuristic(),
            pair_steps,
        )
        r_dc_leg = _roll_baseline_handover(
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="right", device=dev),
            lambda e, t: e.legacy_action(t),
            pair_steps,
        )
        r_dc_fst = _roll_handover_order(
            net,
            rig_cls(cfg, n=pair_n, steps=pair_steps, seed=dc_seed, where=dc_where, view="right", device=dev),
            pair_steps,
            history_mode="empty",
            amp=amp,
            enable_handback=True,
        )

        cg_pair_j = b_cg_r["J"].reshape(pair_n, 2).mean(axis=1)
        fb_pair_j = b_fb_r["J"].reshape(pair_n, 2).mean(axis=1)
        heur_pair_j = b_heur["J"].reshape(pair_n, 2).mean(axis=1)
        dc_entry["baselines"] = dict(
            cum_gain_J=round(float(b_cg_r["J"].mean()), 6),
            feedback_only_J=round(float(b_fb_r["J"].mean()), 6),
            delay_aware_heuristic_J=round(float(b_heur["J"].mean()), 6),
            oracle_delay_upper_J=round(float(b_heur["J"].mean()), 6),
            keep_old_controller_J=round(float(r_dc_leg["J"].mean()), 6),
            fast_suffix_only_J=round(float(r_dc_fst["J"].mean()), 6),
            cum_gain=dict(
                role="order_invariant_cum_gain_baseline",
                J=round(float(b_cg_r["J"].mean()), 6),
                pre_feedback_separation=round(float(b_cg_r["pre_feedback_separation"]), 6),
                pre_deadline_backup_alloc=round(float(b_cg_r["pre_deadline_backup_alloc"]), 6),
                max_right_minus_wrong=round(float(np.abs(b_cg_r["J"] - b_cg_w["J"]).max()), 9),
            ),
            feedback_only=dict(
                role="zero_history_post_takeover_feedback_diagnostic",
                J=round(float(b_fb_r["J"].mean()), 6),
                pre_feedback_separation=round(float(b_fb_r["pre_feedback_separation"]), 6),
                pre_deadline_backup_alloc=round(float(b_fb_r["pre_deadline_backup_alloc"]), 6),
                max_right_minus_wrong=round(float(np.abs(b_fb_r["J"] - b_fb_w["J"]).max()), 9),
                max_right_minus_flat=round(float(np.abs(b_fb_r["J"] - b_fb_f["J"]).max()), 9),
            ),
            delay_aware_heuristic=dict(
                role="delay_aware_heuristic_not_convex_upper_bound",
                J=round(float(b_heur["J"].mean()), 6),
                pre_feedback_separation=round(float(b_heur["pre_feedback_separation"]), 6),
                pre_deadline_backup_alloc=round(float(b_heur["pre_deadline_backup_alloc"]), 6),
            ),
        )
        dc_entry["J_right_minus_wrong"] = paired_bootstrap_summary(dc_views["right"] - dc_views["wrong"])
        dc_entry["J_right_minus_flat"] = paired_bootstrap_summary(dc_views["right"] - dc_views["flat"])
        if "no_archive" in dc_views:
            diff_k0 = dc_views["right"] - dc_views["no_archive"]
            diff_fs = dc_views["right"] - dc_views["fast_suffix_only"]
            dc_entry["baselines"]["no_archive_J"] = dc_entry["views"]["no_archive"]["J_full_shift"]
            dc_entry["J_right_minus_no_archive"] = paired_bootstrap_summary(diff_k0)
            dc_entry["J_right_minus_fast_suffix_only"] = paired_bootstrap_summary(diff_fs)
            dc_entry["J_flat_minus_no_archive"] = paired_bootstrap_summary(dc_views["flat"] - dc_views["no_archive"])
            dc_entry["right_wins_vs_no_archive"] = dict(
                wins=int((diff_k0 < -1e-6).sum()),
                n_pairs=int(pair_n),
                win_rate=round(float((diff_k0 < -1e-6).mean()), 6),
            )
            dc_entry["archive_utility"] = dict(
                action_changed_vs_no_archive=dc_entry["pre_feedback_no_archive_delta"]["mean_abs_cmd_delta"],
                action_changed_vs_swap=dc_entry["pre_feedback_swap_delta"]["mean_abs_cmd_delta"],
                direction_pre_feedback_right=dc_entry["views"]["right"]["pre_feedback_separation"],
                direction_pre_feedback_no_archive=dc_entry["views"]["no_archive"]["pre_feedback_separation"],
                J_right_minus_no_archive=dc_entry["J_right_minus_no_archive"]["delta"],
                right_wins_vs_no_archive=dc_entry["right_wins_vs_no_archive"],
                travel_right_minus_no_archive=round(
                    float(dc_entry["views"]["right"]["travel"] - dc_entry["views"]["no_archive"]["travel"]), 5
                ),
                uninformative_flat_misuse_minus_no_archive=dc_entry["J_flat_minus_no_archive"]["delta"],
            )
        dc_entry["J_right_minus_cum_gain"] = paired_bootstrap_summary(dc_views["right"] - cg_pair_j)
        dc_entry["J_right_minus_feedback_only"] = paired_bootstrap_summary(dc_views["right"] - fb_pair_j)
        dc_entry["J_right_minus_delay_aware_heuristic"] = paired_bootstrap_summary(dc_views["right"] - heur_pair_j)
        dc_entry["J_right_minus_oracle"] = dc_entry["J_right_minus_delay_aware_heuristic"]
        results[dc_where] = dc_entry
    return results


@torch.no_grad()
def _tune_pi_for_air_dev(
    cfg: M4Config,
    *,
    auth_mode: str,
    prior: str,
    z: int,
    dt: float,
    steps: int,
    dev_seed: int,
    b: int,
    device: str,
    grid: str = "pi161",
    history_controller: str | Any = "legacy",
) -> tuple[float, float, float]:
    """Tune BumplessPI strictly on a separate non-blind dev seed for CompressedAirHeaderPlant (#460).

    Uses ONLY the disclosed `prior` tier (`prior='none'` returns `(0.0, 0.0, 0.0)` = Hold).
    Supports `grid='pi161'` (Mercy's 161-setting `PI_GRID_161`) and `grid='default10'` (legacy 10-pair grid).
    Constructs `base_env` ONCE and evaluates every candidate setting on `copy.deepcopy(base_env)`.
    """
    if prior == "none":
        return (0.0, 0.0, 0.0)
    if grid == "pi161":
        options: Sequence[tuple[float, float, float]] = PI_GRID_161
    elif grid == "default10":
        options = tuple((float(kp), float(ki), 1.0) for kp, ki in DEFAULT_PI_GRID)
    else:
        raise ValueError(f"Unsupported air PI grid: {grid!r} (expected 'pi161' or 'default10')")

    base_env = CompressedAirHeaderPlant(
        cfg,
        b=b,
        steps=steps,
        seed=dev_seed,
        z=z,
        auth_mode=auth_mode,
        prior=prior,
        dt=dt,
        device=device,
        history_controller=history_controller,
    )
    n_opt = len(options)
    env_vec = copy.copy(base_env)
    for attr, val in vars(base_env).items():
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == b:
            setattr(env_vec, attr, val.repeat(n_opt, *([1] * (val.ndim - 1))).contiguous())
    env_vec.b = b * n_opt

    opt_dev = env_vec.q.device
    kp_t = torch.tensor([o[0] for o in options], device=opt_dev, dtype=torch.float32).repeat_interleave(b)[:, None]
    ki_t = torch.tensor([o[1] for o in options], device=opt_dev, dtype=torch.float32).repeat_interleave(b)[:, None]
    kick_t = torch.tensor([o[2] for o in options], device=opt_dev, dtype=torch.float32).repeat_interleave(b)[:, None]

    class _VecBumplessPI:
        def __init__(self) -> None:
            self.prev: Optional[torch.Tensor] = None

        def reset(self) -> None:
            self.prev = None

        def __call__(self, env: Any, tick: int) -> torch.Tensor:
            err = env.target - env.y
            tol = env.spec[:, : env.c, 2]
            z_err = err.sign() * (err.abs() - tol).relu()
            err = torch.where(env.zmask.bool(), z_err, err)
            sign = env.prior[:, :, :, 1]
            signal = (err[:, :, None] * sign).sum(dim=1) / sign.abs().sum(dim=1).clamp_min(1.0).sqrt()
            if self.prev is None:
                self.prev = (1.0 - kick_t) * signal
            q = (kp_t * (signal - self.prev) + ki_t * signal) / env.rate
            self.prev = signal
            return q.clamp(-1.0, 1.0)

    res = _roll_baseline_handover(env_vec, _VecBumplessPI(), steps)
    safe = (res["hard_limit_satisfied"] & (res["hard_viol_trip"] < 0.5)).reshape(n_opt, b)
    j_mat = res["J"].reshape(n_opt, b)
    scores = 100.0 * (1.0 - safe.mean(axis=1)) + j_mat.mean(axis=1)
    best_idx = int(np.argmin(scores))
    kp, ki, kick = options[best_idx]
    return (float(kp), float(ki), float(kick))


def _summarize_air_comparator(
    r: Mapping[str, np.ndarray],
    *,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Summarize one controller's own full-shift metrics on CompressedAirHeaderPlant (#460)."""
    n = int(r["J"].size)
    out: dict[str, Any] = dict(
        n_orders=n,
        J=round(float(r["J"].mean()), 6),
        tail10=tail10_mean(r["J"]),
        hard_viol_trips=int(r["hard_viol_trip"].sum()),
        hard_limit_satisfied=int(r["hard_limit_satisfied"].sum()),
        in_band_frac=round(float(r["in_band_frac"].mean()), 6),
        excess_error_integral=round(float(r["excess_error_integral"].mean()), 6),
        iae=round(float(r["iae"].mean()), 6),
        last4_inband=int(r["last4_inband"].sum()),
        last4_inband_rate=round(float(r["last4_inband"].mean()), 6),
        tail_mean_abs_err=round(float(r["tail_mean_abs_err"].mean()), 6),
        travel=round(float(r["travel"].mean()), 5),
        cmd_travel=round(float(r["cmd_travel"].mean()), 5),
        econ_cost=round(float(r["econ_cost"].mean()), 6),
        initial_bump_max_abs_err=round(float(r["initial_bump_max_abs_err"].mean()), 6),
        initial_bump_travel=round(float(r["initial_bump_travel"].mean()), 5),
        initial_bump_cmd_travel=round(float(r["initial_bump_cmd_travel"].mean()), 5),
    )
    if extra:
        out.update(extra)
    return out


def _concat_rollout_dicts(items: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = (
        "J",
        "iae",
        "travel",
        "cmd_travel",
        "hard_viol_trip",
        "hard_limit_satisfied",
        "last4_inband",
        "in_band_frac",
        "excess_error_integral",
        "tail_mean_abs_err",
        "econ_cost",
        "initial_bump_max_abs_err",
        "initial_bump_travel",
        "initial_bump_cmd_travel",
        "pre_handover_inband_frac",
        "pre_handover_last8_inband_frac",
        "pre_handover_last8_max_abs_err",
    )
    return {k: np.concatenate([it[k] for it in items], axis=0) for k in keys if k in items[0]}


def _summarize_group_bucket(
    cand_list: Sequence[Mapping[str, np.ndarray]],
    comp_lists: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
    incumbent_key: str,
    *,
    prior_tag: Optional[str] = None,
) -> dict[str, Any]:
    """Aggregate candidate and all comparators over a prior or auth_mode bucket (#460)."""
    rc = _concat_rollout_dicts(cand_list)
    rej_hb = np.concatenate([it["rejected"] | it["handed_back"] for it in cand_list], axis=0)
    auto_f = np.concatenate([it["auto_frac"] for it in cand_list], axis=0)
    safe_no_ev = rc["hard_limit_satisfied"] & (rc["hard_viol_trip"] < 0.5) & (~rej_hb)
    r_inc = _concat_rollout_dicts(comp_lists[incumbent_key])
    delta_inc = rc["J"] - r_inc["J"]
    strict_beat = safe_no_ev & (delta_inc < -1e-6)
    non_inf = safe_no_ev & (delta_inc <= 1e-9)
    quiet = rc["travel"] <= r_inc["travel"] + 1e-6
    strict_beat_pi = (
        safe_no_ev & ((rc["J"] - _concat_rollout_dicts(comp_lists["dev_tuned_PI"])["J"]) < -1e-6)
        if "dev_tuned_PI" in comp_lists
        else np.zeros_like(safe_no_ev)
    )
    strict_beat_hold = (
        safe_no_ev & ((rc["J"] - _concat_rollout_dicts(comp_lists["hold"])["J"]) < -1e-6)
        if "hold" in comp_lists
        else np.zeros_like(safe_no_ev)
    )
    comps_out: dict[str, Any] = {}
    for ck, clist in comp_lists.items():
        r_comp = _concat_rollout_dicts(clist)
        extra: dict[str, Any] = {}
        if ck == "dev_tuned_PI" and prior_tag is not None:
            extra["is_hold_equivalent"] = bool(prior_tag == "none")
        elif ck == "site_tuned_ref":
            extra.update(eval_reference_only=True, uses_site_wiring=True, blind_control=False)
        comps_out[ck] = _summarize_air_comparator(r_comp, extra=extra)
    return dict(
        n_orders=int(rc["J"].size),
        incumbent_comparator=incumbent_key,
        pre_handover_inband_frac=round(float(rc["pre_handover_inband_frac"].mean()), 6),
        pre_handover_last8_inband_frac=round(float(rc["pre_handover_last8_inband_frac"].mean()), 6),
        pre_handover_last8_max_abs_err=round(float(rc["pre_handover_last8_max_abs_err"].mean()), 6),
        candidate=_summarize_air_comparator(
            rc,
            extra=dict(
                n_safe_no_event=int(safe_no_ev.sum()),
                n_non_inferior_vs_incumbent=int(non_inf.sum()),
                n_strict_beat_incumbent=int(strict_beat.sum()),
                n_strict_beat_dev_pi=int(strict_beat_pi.sum()),
                n_strict_beat_hold=int(strict_beat_hold.sum()),
                n_strict_beat_incumbent_and_last4=int((strict_beat & rc["last4_inband"]).sum()),
                n_strict_beat_incumbent_quiet_and_last4=int((strict_beat & rc["last4_inband"] & quiet).sum()),
                n_rejected_or_handback=int(rej_hb.sum()),
                rejected_or_handback_pct=round(float(rej_hb.mean() * 100.0), 2),
                autonomous_ticks_pct=round(float(auto_f.mean() * 100.0), 2),
                econ_delta_vs_incumbent=round(float((rc["econ_cost"] - r_inc["econ_cost"]).mean()), 6),
                travel_delta_vs_incumbent=round(float((rc["travel"] - r_inc["travel"]).mean()), 5),
            ),
        ),
        comparators=comps_out,
    )


def _format_handover_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# AIO M.4 Shift Handover Coverage Audit — `{report['model_name']}`")
    lines.append("")
    ov = report["overall"]
    lines.append(
        f"- **Allocated Order Conditions**: `{ov['n_orders']}` (`{ov.get('n_base_units', '?')}` base units × 9 auth×prior cells, "
        f"paired exogenous seed=`{ov['paired_exogenous_seed']}`, split_role=`{ov.get('split_role', 'milestone_regression')}`, "
        f"env_device=`{report.get('env_device', 'cpu')}`, manifest=`{ov.get('manifest_fingerprint', '?')}`)"
    )
    lines.append(
        f"- **Delivery Breakdown (#455)**: `safe_no_event={ov.get('n_safe_no_event', '?')}/{ov['n_orders']}`, "
        f"`non_inferior(<=legacy+1e-9)={ov['n_delivered']}/{ov['n_orders']} ({ov['delivered_pct']:.1f}%)`, "
        f"`tied={ov.get('n_tied_vs_legacy', '?')}`, `strict_beat(<-1e-6)={ov.get('n_strict_beat_legacy', '?')}`, "
        f"`last4_inband={ov.get('n_last4_inband', '?')}` (legacy `{ov.get('legacy_last4_inband', '?')}`, "
        f"dev_PI `{ov['comparators']['dev_tuned_PI'].get('last4_inband', '?')}`, "
        f"site_ref `{ov['comparators'].get('site_tuned_ref', {}).get('last4_inband', '?')}`), "
        f"`strict_beat&last4={ov.get('n_strict_beat_and_last4_inband', '?')}`, "
        f"`in_band_frac={ov.get('in_band_frac', 0.0):.3f}`, `excess_err_int={ov.get('excess_error_integral', 0.0):.3f}`, "
        f"`rej/hb={ov['rejected_or_handback_pct']:.1f}%`, `auto={ov['autonomous_ticks_pct']:.1f}%`, `hard_vt={ov['hard_viol_trips']}`"
    )
    lines.append(
        f"- **Full-Shift Cost (`J_full_shift`, Origin A: legacy history, 72 equal-weight conditions over {ov.get('n_base_units', '?')} base plants)**: "
        f"`{ov['J_full_shift']:.5f}` (tail10=`{ov['tail10']:.5f}`) vs "
        f"`keep_old_controller`=`{ov['comparators']['keep_old_controller']['J']:.5f}`, "
        f"`dev_tuned_PI (mixed_prior_incl_1_3_hold)`=`{ov['comparators']['dev_tuned_PI']['J']:.5f}`, "
        f"`site_tuned_ref`=`{ov['comparators'].get('site_tuned_ref', {}).get('J', float('nan')):.5f}`, "
        f"`hold`=`{ov['comparators'].get('hold', {}).get('J', float('nan')):.5f}`, "
        f"`fast_suffix_only`=`{ov['comparators']['fast_suffix_only']['J']:.5f}`"
    )
    wo_a = ov.get("wired_only_summary")
    np_a = ov.get("none_prior_summary")
    if wo_a and np_a:
        lines.append(
            f"- **Prior-Stratified Selection Summary (#503)**: "
            f"`wired (full+primary_only, n={wo_a['n_orders']})` cand=`{wo_a['cand_J']:.5f}` vs wired `dev_tuned_PI`=`{wo_a['dev_tuned_PI_J']:.5f}` "
            f"(strict_beat_PI=`{wo_a['n_strict_beat_dev_pi']}/{wo_a['n_orders']}`, last4=`{wo_a['last4_inband']}` vs PI `{wo_a['dev_tuned_PI_last4_inband']}`, "
            f"inBand=`{wo_a['in_band_frac']*100:.1f}%` vs PI `{wo_a['dev_tuned_PI_in_band_frac']*100:.1f}%`), "
            f"vs `legacy`=`{wo_a['incumbent_J']:.5f}` (strict_beat=`{wo_a['n_strict_beat_incumbent']}/{wo_a['n_orders']}`); "
            f"`none (no-wiring, n={np_a['n_orders']})` cand=`{np_a['cand_J']:.5f}` vs `hold/dev_PI*`=`{np_a['hold_J']:.5f}` "
            f"(strict_beat_hold=`{np_a['n_strict_beat_hold']}/{np_a['n_orders']}`, hard_lim=`{np_a['hard_limit_satisfied']}/{np_a['n_orders']}` vs hold `{np_a['hold_hard_limit_satisfied']}/{np_a['n_orders']}`)"
        )
    lines.append(
        f"- **Base-Unit Block CI95 vs Legacy (`n={ov.get('n_base_units', '?')}`)**: "
        f"`delta={ov['J_vs_legacy']['delta']:+.5f}`, `block_ci95={ov['J_vs_legacy']['ci95']}` "
        f"(flat_ci95={ov.get('J_vs_legacy_flat', ov['J_vs_legacy'])['ci95']})"
    )
    lines.append(
        f"- **Econ Delta vs Legacy**: `{ov['econ_delta']:+.5f}` | **Travel**: `{ov['travel']:.3f}` | "
        f"**Initial 8-tick Bump MaxErr**: `{ov.get('initial_bump_max_abs_err', 0.0):.4f}` "
        f"(pre-handover last8 maxErr `{ov.get('pre_handover_last8_max_abs_err', 0.0):.4f}`)"
    )
    lines.append("")
    lines.append("## 1A. Origin A (Legacy Pre-Handover History): `CompressedAirHeaderPlant` (3 Auth × 3 Prior)")
    lines.append("")
    lines.append("| Order Set | NonInf % | StrictBeat | Hard-Lim | Last4 (Leg / PI / Site) | InBand % | ExcessInt | J_full | Leg J | Dev-PI J | Site J | Hold J | Travel | Econ |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in report["compressed_air_header"].items():
        c_leg = v["comparators"]["keep_old_controller"]
        c_pi = v["comparators"]["dev_tuned_PI"]
        c_site = v["comparators"].get("site_tuned_ref", {})
        c_hold = v["comparators"].get("hold", {})
        pi_tag = f"{c_pi['J']:.4f}*" if c_pi.get("is_hold_equivalent") else f"{c_pi['J']:.4f}"
        lines.append(
            f"| `{k}` | {v['delivered_pct']:.1f}% | {v.get('n_strict_beat_legacy', 0)}/{v['n_orders']} | "
            f"{v['hard_limit_satisfied']}/{v['n_orders']} | "
            f"{v['last4_inband']} ({c_leg['last4_inband']}/{c_pi['last4_inband']}/{c_site.get('last4_inband', '-')}) | "
            f"{v.get('in_band_frac', 0.0) * 100.0:.1f}% | {v.get('excess_error_integral', 0.0):.3f} | "
            f"{v['J_full_shift']:.4f} | {c_leg['J']:.4f} | {pi_tag} | "
            f"{c_site.get('J', float('nan')):.4f} | {c_hold.get('J', float('nan')):.4f} | "
            f"{v['travel']:.2f} | {v['econ_cost']:.4f} |"
        )
    lines.append("")
    lines.append("_Note: `*` on `none` prior indicates `dev_tuned_PI` reduces to zero-action `Hold` (reported separately). `site_tuned_ref` uses known site wiring and is an offline evaluation reference only (never embedded in the neural controller)._")
    lines.append("")

    ov_sp = report.get("overall_from_strong_pi")
    air_sp = report.get("compressed_air_header_from_strong_pi")
    if ov_sp and air_sp:
        lines.append("## 1B. Origin B (Well-Tuned Strong-PI Pre-Handover History, Same Plant & Disturbances — #460)")
        lines.append("")
        c_inc = ov_sp["comparators"]["incumbent_strong_PI"]
        c_site_b = ov_sp["comparators"]["site_tuned_ref"]
        lines.append(
            f"- **Pre-Handover Loop State**: `pre_inband={ov_sp['pre_handover_inband_frac']:.3f}`, "
            f"`pre_last8_max_err={ov_sp['pre_handover_last8_max_abs_err']:.4f}` (vs Origin A `{ov['pre_handover_last8_max_abs_err']:.4f}`)"
        )
        lines.append(
            f"- **Post-Handover vs Incumbent Strong PI**: `cand_J={ov_sp['J_full_shift']:.5f}` vs "
            f"`incumbent_strong_PI={c_inc['J']:.5f}`, `site_tuned_ref={c_site_b['J']:.5f}`, "
            f"`strict_beat_incumbent={ov_sp['n_strict_beat_incumbent']}/{ov_sp['n_orders']}`, "
            f"`last4={ov_sp['n_last4_inband']}` (incumbent `{c_inc['last4_inband']}`, site `{c_site_b['last4_inband']}`), "
            f"`block_ci95={ov_sp['J_vs_incumbent_strong_pi']['ci95']}`, "
            f"`init8_bump_max_err={ov_sp['initial_bump_max_abs_err']:.4f}` (incumbent `{c_inc['initial_bump_max_abs_err']:.4f}`)"
        )
        lines.append("")
        lines.append("| Order Set | StrictBeat Inc | Hard-Lim | Last4 (Inc / Site) | InBand % | Init8 MaxErr (Inc) | J_full | Inc-PI J | Dev-PI J | Site J | Hold J | Travel | Econ |")
        lines.append("|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in air_sp.items():
            ci = v["comparators"]["incumbent_strong_PI"]
            cp = v["comparators"]["dev_tuned_PI"]
            cs = v["comparators"]["site_tuned_ref"]
            ch = v["comparators"]["hold"]
            pi_tag = f"{cp['J']:.4f}*" if cp.get("is_hold_equivalent") else f"{cp['J']:.4f}"
            lines.append(
                f"| `{k}` | {v['n_strict_beat_incumbent']}/{v['n_orders']} | {v['hard_limit_satisfied']}/{v['n_orders']} | "
                f"{v['last4_inband']} ({ci['last4_inband']}/{cs['last4_inband']}) | "
                f"{v['in_band_frac'] * 100.0:.1f}% | {v['initial_bump_max_abs_err']:.3f} ({ci['initial_bump_max_abs_err']:.3f}) | "
                f"{v['J_full_shift']:.4f} | {ci['J']:.4f} | {pi_tag} | {cs['J']:.4f} | {ch['J']:.4f} | "
                f"{v['travel']:.2f} | {v['econ_cost']:.4f} |"
            )
        lines.append("")

    pareto = report.get("pareto_summary")
    if pareto:
        lines.append("## 1C. Delivery-vs-Travel & Electricity-vs-Delivery Pareto Coordinates (#460)")
        lines.append("")
        lines.append("| Origin | Prior | Controller | Travel ↓ | Last4 % ↑ | InBand % ↑ | ExcessInt ↓ | Econ ↓ | J ↓ | Init8 MaxErr ↓ |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in pareto:
            lines.append(
                f"| `{row['origin']}` | `{row['prior']}` | `{row['controller']}` | "
                f"{row['travel']:.3f} | {row['last4_inband_rate'] * 100.0:.1f}% | "
                f"{row['in_band_frac'] * 100.0:.1f}% | {row['excess_error_integral']:.3f} | "
                f"{row['econ_cost']:.5f} | {row['J']:.5f} | {row['initial_bump_max_abs_err']:.4f} |"
            )
        lines.append("")

    if "load_profile_probe" in report:
        lines.append("## 2. Load / Disturbance Profiles & Analytical Supply-vs-Demand+Inventory Bound")
        lines.append("")
        lines.append("| Load Profile | Auth | Cand Hard-Lim OK | Legacy Hard-Lim OK | Cand Last4 | Legacy Last4 | Bound Status | Min Margin | Peak D/S |")
        lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|")
        for pname, pv in report["load_profile_probe"].items():
            lines.append(
                f"| `{pname}` | `{pv['auth_mode']}` | {pv['hard_limit_satisfied']}/{pv['n_orders']} | "
                f"{pv['hard_limit_satisfied_legacy']}/{pv['n_orders']} | {pv['last4_inband']}/{pv['n_orders']} | "
                f"{pv['last4_inband_legacy']}/{pv['n_orders']} | `{pv['bound_status']}` | "
                f"{pv['min_supply_margin']:+.3f} | {pv['max_peak_demand_ratio']:.3f} |"
            )
        lines.append("")
    for sec_title, sec_key in (
        ("## 3. DelayChoiceRig (Fast Feedback Comparator)", "delay_choice"),
        ("## 4. DelayCommitRig (Pre-Feedback Commitment)", "delay_commit"),
    ):
        sec = report.get(sec_key)
        if not sec:
            continue
        lines.append(sec_title)
        lines.append("")
        lines.append("| Where | t_disc | Right J | Flat J | Pre-FB Sep | Pre-DL Alloc | Feedback-Only J | DelayAwareHeur J | CumGain J |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for wk, wv in sec.items():
            vr = wv["views"]["right"]
            vf = wv["views"]["flat"]
            bl = wv["baselines"]
            lines.append(
                f"| `{wk}` | {wv['t_first_disc']} | {vr['J_full_shift']:.5f} | {vf['J_full_shift']:.5f} | "
                f"{vr['pre_feedback_separation']:.3f} | {vr['pre_deadline_backup_alloc']:.3f} | "
                f"{bl['feedback_only_J']:.5f} | {bl['delay_aware_heuristic_J']:.5f} | {bl['cum_gain_J']:.5f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


@torch.no_grad()
def _run_air_handover_origin(
    net: DirectPolicy,
    cfg: M4Config,
    *,
    origin_name: str,
    b_air: int,
    steps_air: int,
    z_air: int,
    dt_air: float,
    air_eval_seed: int,
    air_dev_seed: int,
    seed_offset: int,
    air_split_role: str,
    dev_b: int,
    pi_grid: str,
    dev: str,
    amp: bool,
    primary_strong_params: Optional[Mapping[str, tuple[float, float, float]]] = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, tuple[float, float, float]]]:
    """Run all 9 auth x prior cells of CompressedAirHeaderPlant for one pre-handover origin (#460).

    - `origin_name == 'legacy_history'`: existing poor `legacy` generates pre-handover history.
    - `origin_name == 'strong_pi_history'`: DEV-locked primary-loop strong PI generates pre-handover
      history on the EXACT SAME physical plants and disturbances; fallback reverts to incumbent strong PI.
    """
    auth_modes = ("direct", "inner_sp", "partial_outage")
    prior_tiers = ("full", "primary_only", "none")
    from_strong = origin_name == "strong_pi_history"
    incumbent_key = "incumbent_strong_PI" if from_strong else "keep_old_controller"

    air_results: dict[str, Any] = {}
    learned_primary_strong: dict[str, tuple[float, float, float]] = {}
    cand_raw_by_cell: dict[str, dict[str, Any]] = {}
    comp_keys = (
        ("incumbent_strong_PI", "keep_old_controller", "dev_tuned_PI", "site_tuned_ref", "hold", "fast_suffix_only")
        if from_strong
        else ("keep_old_controller", "dev_tuned_PI", "site_tuned_ref", "hold", "fast_suffix_only")
    )
    comp_raw_by_cell: dict[str, dict[str, dict[str, Any]]] = {ck: {} for ck in comp_keys}
    cell_keys_order: list[str] = []
    bound_status_totals: dict[str, int] = dict(witnessed_feasible=0, proven_infeasible=0, unproven=0)
    manifest_fp = ""

    # Pre-construct reusable primary SISO sign matrices for incumbent strong PI (if from_strong).
    def _primary_sign(batch_size: int) -> torch.Tensor:
        sgn = torch.zeros(batch_size, z_air + 1, z_air + 2, device=dev, dtype=torch.float32)
        sgn[:, 0, 0] = 1.0
        for j in range(z_air):
            sgn[:, 1 + j, 2 + j] = 1.0
        return sgn

    for auth_mode in auth_modes:
        inc_params = (
            primary_strong_params[auth_mode]
            if (from_strong and primary_strong_params is not None)
            else None
        )
        for prior_tier in prior_tiers:
            key = f"{auth_mode}__{prior_tier}"
            cell_keys_order.append(key)

            if from_strong:
                assert inc_params is not None
                dev_hist_ctl: Any = BumplessPI(*inc_params, prior_sign=_primary_sign(dev_b))
                eval_hist_ctl: Any = BumplessPI(*inc_params, prior_sign=_primary_sign(b_air))
            else:
                dev_hist_ctl = "legacy"
                eval_hist_ctl = "legacy"

            kp_pi, ki_pi, kick_pi = _tune_pi_for_air_dev(
                cfg,
                auth_mode=auth_mode,
                prior=prior_tier,
                z=z_air,
                dt=dt_air,
                steps=steps_air,
                dev_seed=air_dev_seed,
                b=dev_b,
                device=dev,
                grid=pi_grid,
                history_controller=dev_hist_ctl,
            )
            if (not from_strong) and prior_tier == "primary_only":
                learned_primary_strong[auth_mode] = (kp_pi, ki_pi, kick_pi)

            base_env = CompressedAirHeaderPlant(
                cfg,
                b=b_air,
                steps=steps_air,
                seed=air_eval_seed,
                z=z_air,
                auth_mode=auth_mode,
                prior=prior_tier,
                dt=dt_air,
                device=dev,
                load_profile="nominal",
                history_controller=eval_hist_ctl,
            )
            if not manifest_fp:
                manifest_fp = base_env.plant_manifest_fingerprint()
            bound_info = base_env.analyze_hard_limit_bound(steps_air)

            fallback_ctl = (
                BumplessPI(*inc_params, prior_sign=_primary_sign(b_air))
                if from_strong
                else None
            )
            r_cand = _roll_handover_order(
                net, copy.deepcopy(base_env), steps_air, history_mode="truth", amp=amp, enable_handback=True, fallback_fn=fallback_ctl
            )
            r_leg = _roll_baseline_handover(copy.deepcopy(base_env), lambda e, t: e.legacy_action(t), steps_air)
            r_pi = _roll_baseline_handover(copy.deepcopy(base_env), BumplessPI(kp_pi, ki_pi, kick_pi), steps_air)
            r_site = _roll_baseline_handover(copy.deepcopy(base_env), AirHeaderSitePI(), steps_air)
            r_hold = _roll_baseline_handover(copy.deepcopy(base_env), hold_policy, steps_air)
            r_fast = _roll_handover_order(
                net, copy.deepcopy(base_env), steps_air, history_mode="empty", amp=amp, enable_handback=True, fallback_fn=fallback_ctl
            )
            cell_comps: dict[str, dict[str, Any]] = dict(
                keep_old_controller=r_leg,
                dev_tuned_PI=r_pi,
                site_tuned_ref=r_site,
                hold=r_hold,
                fast_suffix_only=r_fast,
            )
            if from_strong:
                assert inc_params is not None
                r_inc_pi = _roll_baseline_handover(
                    copy.deepcopy(base_env),
                    BumplessPI(*inc_params, prior_sign=_primary_sign(b_air)),
                    steps_air,
                )
                cell_comps = dict(incumbent_strong_PI=r_inc_pi, **cell_comps)

            r_inc = cell_comps[incumbent_key]
            witnessed_cell = (
                r_cand["hard_limit_satisfied"]
                | r_leg["hard_limit_satisfied"]
                | r_pi["hard_limit_satisfied"]
                | r_site["hard_limit_satisfied"]
                | r_inc["hard_limit_satisfied"]
            )
            cell_bound_status, cell_bound_counts = _classify_air_bound_status(bound_info, witnessed_cell)
            for bk, bv in cell_bound_counts.items():
                bound_status_totals[bk] += bv

            rej_or_hb = r_cand["rejected"] | r_cand["handed_back"]
            safe_no_event = r_cand["hard_limit_satisfied"] & (r_cand["hard_viol_trip"] < 0.5) & (~rej_or_hb)
            delta_leg = r_cand["J"] - r_leg["J"]
            delta_inc = r_cand["J"] - r_inc["J"]
            delivered = safe_no_event & (delta_leg <= 1e-9)
            strict_beat_leg = safe_no_event & (delta_leg < -1e-6)
            tied_leg = safe_no_event & (np.abs(delta_leg) <= 1e-6)
            strict_worse_leg = safe_no_event & (delta_leg > 1e-6)
            strict_and_last4_leg = strict_beat_leg & r_cand["last4_inband"]

            strict_beat_inc = safe_no_event & (delta_inc < -1e-6)
            non_inf_inc = safe_no_event & (delta_inc <= 1e-9)
            quiet_vs_inc = r_cand["travel"] <= r_inc["travel"] + 1e-6
            strict_and_last4_inc = strict_beat_inc & r_cand["last4_inband"]
            strict_quiet_last4_inc = strict_and_last4_inc & quiet_vs_inc
            strict_beat_pi = safe_no_event & ((r_cand["J"] - r_pi["J"]) < -1e-6)
            strict_beat_site = safe_no_event & ((r_cand["J"] - r_site["J"]) < -1e-6)
            econ_delta = float((r_cand["econ_cost"] - r_leg["econ_cost"]).mean())

            comp_summaries: dict[str, Any] = {}
            for ck, cr in cell_comps.items():
                extra_c: dict[str, Any] = {}
                if ck == "dev_tuned_PI":
                    extra_c["is_hold_equivalent"] = bool(prior_tier == "none")
                    extra_c["pi_params"] = [kp_pi, ki_pi, kick_pi]
                    extra_c["pi_grid"] = pi_grid
                elif ck == "incumbent_strong_PI" and inc_params is not None:
                    extra_c["pi_params"] = list(inc_params)
                    extra_c["uses_primary_wiring"] = True
                elif ck == "site_tuned_ref":
                    extra_c.update(eval_reference_only=True, uses_site_wiring=True, blind_control=False)
                comp_summaries[ck] = _summarize_air_comparator(cr, extra=extra_c)

            cell_entry: dict[str, Any] = dict(
                history_origin=origin_name,
                incumbent_comparator=incumbent_key,
                auth_mode=auth_mode,
                prior=prior_tier,
                load_profile="nominal",
                exogenous_seed=air_eval_seed,
                manifest_fingerprint=manifest_fp,
                n_orders=b_air,
                n_safe_no_event=int(safe_no_event.sum()),
                n_delivered=int(delivered.sum()),
                n_non_inferior_vs_legacy=int(delivered.sum()),
                delivered_pct=round(float(delivered.mean() * 100.0), 2),
                n_strict_beat_legacy=int(strict_beat_leg.sum()),
                strict_beat_legacy_pct=round(float(strict_beat_leg.mean() * 100.0), 2),
                n_tied_vs_legacy=int(tied_leg.sum()),
                n_strict_worse_than_legacy=int(strict_worse_leg.sum()),
                n_strict_beat_and_last4_inband=int(strict_and_last4_leg.sum()),
                n_non_inferior_vs_incumbent=int(non_inf_inc.sum()),
                n_strict_beat_incumbent=int(strict_beat_inc.sum()),
                n_strict_beat_incumbent_and_last4=int(strict_and_last4_inc.sum()),
                n_strict_beat_incumbent_quiet_and_last4=int(strict_quiet_last4_inc.sum()),
                n_strict_beat_dev_pi=int(strict_beat_pi.sum()),
                n_strict_beat_site_ref=int(strict_beat_site.sum()),
                n_rejected_or_handback=int(rej_or_hb.sum()),
                rejected_or_handback_pct=round(float(rej_or_hb.mean() * 100.0), 2),
                autonomous_ticks_pct=round(float(r_cand["auto_frac"].mean() * 100.0), 2),
                hard_viol_trips=int(r_cand["hard_viol_trip"].sum()),
                hard_viol_trip_rate=round(float(r_cand["hard_viol_trip"].mean()), 6),
                hard_limit_satisfied=int(r_cand["hard_limit_satisfied"].sum()),
                last4_inband=int(r_cand["last4_inband"].sum()),
                in_band_frac=round(float(r_cand["in_band_frac"].mean()), 6),
                excess_error_integral=round(float(r_cand["excess_error_integral"].mean()), 6),
                iae=round(float(r_cand["iae"].mean()), 6),
                tail_mean_abs_err=round(float(r_cand["tail_mean_abs_err"].mean()), 6),
                initial_bump_max_abs_err=round(float(r_cand["initial_bump_max_abs_err"].mean()), 6),
                initial_bump_travel=round(float(r_cand["initial_bump_travel"].mean()), 5),
                initial_bump_cmd_travel=round(float(r_cand["initial_bump_cmd_travel"].mean()), 5),
                pre_handover_inband_frac=round(float(r_cand["pre_handover_inband_frac"].mean()), 6),
                pre_handover_last8_inband_frac=round(float(r_cand["pre_handover_last8_inband_frac"].mean()), 6),
                pre_handover_last8_max_abs_err=round(float(r_cand["pre_handover_last8_max_abs_err"].mean()), 6),
                legacy_hard_limit_satisfied=int(r_leg["hard_limit_satisfied"].sum()),
                legacy_last4_inband=int(r_leg["last4_inband"].sum()),
                bound_status=cell_bound_status,
                bound_status_counts=cell_bound_counts,
                min_supply_margin=round(float(bound_info["supply_margin"].min().item()), 6),
                max_peak_demand_ratio=round(float(bound_info["peak_demand_to_max_supply_ratio"].max().item()), 6),
                J_full_shift=round(float(r_cand["J"].mean()), 6),
                tail10=tail10_mean(r_cand["J"]),
                travel=round(float(r_cand["travel"].mean()), 5),
                cmd_travel=round(float(r_cand["cmd_travel"].mean()), 5),
                econ_cost=round(float(r_cand["econ_cost"].mean()), 6),
                econ_delta=round(econ_delta, 6),
                econ_delta_vs_incumbent=round(float((r_cand["econ_cost"] - r_inc["econ_cost"]).mean()), 6),
                dev_pi_params=[kp_pi, ki_pi, kick_pi],
                dev_pi_grid=pi_grid,
                comparators=comp_summaries,
                J_vs_legacy=paired_bootstrap_summary(r_cand["J"] - r_leg["J"]),
                J_vs_dev_pi=paired_bootstrap_summary(r_cand["J"] - r_pi["J"]),
                J_vs_site_ref=paired_bootstrap_summary(r_cand["J"] - r_site["J"]),
                J_vs_hold=paired_bootstrap_summary(r_cand["J"] - r_hold["J"]),
                J_vs_fast_suffix=paired_bootstrap_summary(r_cand["J"] - r_fast["J"]),
            )
            if from_strong:
                cell_entry["J_vs_incumbent_strong_pi"] = paired_bootstrap_summary(r_cand["J"] - r_inc["J"])
            air_results[key] = cell_entry

            cand_raw_by_cell[key] = r_cand
            for ck, cr in cell_comps.items():
                comp_raw_by_cell[ck][key] = cr

    # Aggregate overall matrices (9, b_air) for base-unit block bootstrap (#455, #460)
    mat_cand_j = np.stack([cand_raw_by_cell[k]["J"] for k in cell_keys_order], axis=0)
    mat_comp_j = {
        ck: np.stack([comp_raw_by_cell[ck][k]["J"] for k in cell_keys_order], axis=0) for ck in comp_keys
    }
    mat_rej_hb = np.stack([cand_raw_by_cell[k]["rejected"] | cand_raw_by_cell[k]["handed_back"] for k in cell_keys_order], axis=0)
    mat_safe = np.stack(
        [
            cand_raw_by_cell[k]["hard_limit_satisfied"] & (cand_raw_by_cell[k]["hard_viol_trip"] < 0.5) & (~(cand_raw_by_cell[k]["rejected"] | cand_raw_by_cell[k]["handed_back"]))
            for k in cell_keys_order
        ],
        axis=0,
    )
    mat_delta_leg = mat_cand_j - mat_comp_j["keep_old_controller"]
    mat_delta_inc = mat_cand_j - mat_comp_j[incumbent_key]
    mat_deliv = mat_safe & (mat_delta_leg <= 1e-9)
    mat_strict = mat_safe & (mat_delta_leg < -1e-6)
    mat_tied = mat_safe & (np.abs(mat_delta_leg) <= 1e-6)
    mat_worse = mat_safe & (mat_delta_leg > 1e-6)
    mat_strict_inc = mat_safe & (mat_delta_inc < -1e-6)
    mat_last4 = np.stack([cand_raw_by_cell[k]["last4_inband"] for k in cell_keys_order], axis=0)
    mat_strict_last4 = mat_strict & mat_last4
    mat_strict_inc_last4 = mat_strict_inc & mat_last4

    rc_all = _concat_rollout_dicts([cand_raw_by_cell[k] for k in cell_keys_order])
    comp_all = {ck: _concat_rollout_dicts([comp_raw_by_cell[ck][k] for k in cell_keys_order]) for ck in comp_keys}
    cat_cand_j = mat_cand_j.reshape(-1)
    cat_rej_hb = mat_rej_hb.reshape(-1)
    cat_auto = np.concatenate([cand_raw_by_cell[k]["auto_frac"] for k in cell_keys_order], axis=0)
    cat_safe = mat_safe.reshape(-1)
    cat_deliv = mat_deliv.reshape(-1)
    cat_strict = mat_strict.reshape(-1)
    cat_tied = mat_tied.reshape(-1)
    cat_worse = mat_worse.reshape(-1)
    cat_strict_inc = mat_strict_inc.reshape(-1)
    cat_last4 = mat_last4.reshape(-1)
    cat_strict_last4 = mat_strict_last4.reshape(-1)
    cat_strict_inc_last4 = mat_strict_inc_last4.reshape(-1)

    per_base_unit: list[dict[str, Any]] = []
    for u_idx in range(b_air):
        u_deltas = mat_delta_inc[:, u_idx]
        worst_c = int(np.argmax(u_deltas))
        per_base_unit.append(
            dict(
                base_unit=u_idx,
                safe_cells=int(mat_safe[:, u_idx].sum()),
                strict_beat_cells=int(mat_strict[:, u_idx].sum()),
                strict_beat_incumbent_cells=int(mat_strict_inc[:, u_idx].sum()),
                last4_inband_cells=int(mat_last4[:, u_idx].sum()),
                strict_and_last4_cells=int(mat_strict_last4[:, u_idx].sum()),
                mean_delta_J_vs_legacy=round(float(mat_delta_leg[:, u_idx].mean()), 6),
                mean_delta_J_vs_incumbent=round(float(u_deltas.mean()), 6),
                worst_cell=cell_keys_order[worst_c],
                worst_cell_delta_J=round(float(u_deltas[worst_c]), 6),
            )
        )

    j_vs_leg_block = paired_bootstrap_summary(mat_delta_leg.mean(axis=0))
    j_vs_leg_flat = paired_bootstrap_summary(cat_cand_j - mat_comp_j["keep_old_controller"].reshape(-1))
    j_vs_pi_block = paired_bootstrap_summary((mat_cand_j - mat_comp_j["dev_tuned_PI"]).mean(axis=0))
    j_vs_pi_flat = paired_bootstrap_summary(cat_cand_j - mat_comp_j["dev_tuned_PI"].reshape(-1))
    j_vs_site_block = paired_bootstrap_summary((mat_cand_j - mat_comp_j["site_tuned_ref"]).mean(axis=0))
    j_vs_hold_block = paired_bootstrap_summary((mat_cand_j - mat_comp_j["hold"]).mean(axis=0))
    j_vs_fast_block = paired_bootstrap_summary((mat_cand_j - mat_comp_j["fast_suffix_only"]).mean(axis=0))
    j_vs_fast_flat = paired_bootstrap_summary(cat_cand_j - mat_comp_j["fast_suffix_only"].reshape(-1))

    overall_comps: dict[str, Any] = {}
    for ck in comp_keys:
        ex_c: dict[str, Any] = {}
        if ck == "site_tuned_ref":
            ex_c.update(eval_reference_only=True, uses_site_wiring=True, blind_control=False)
        elif ck == "dev_tuned_PI":
            ex_c["pi_grid"] = pi_grid
            ex_c["note_prior_none"] = "on prior=none, BumplessPI equals Hold; inspect by_prior for separated results"
        overall_comps[ck] = _summarize_air_comparator(comp_all[ck], extra=ex_c)

    overall: dict[str, Any] = dict(
        history_origin=origin_name,
        incumbent_comparator=incumbent_key,
        manifest_fingerprint=manifest_fp,
        n_orders=int(cat_cand_j.size),
        n_base_units=int(b_air),
        n_cells_per_base_unit=int(len(cell_keys_order)),
        paired_exogenous_seed=air_eval_seed,
        seed_offset=seed_offset,
        split_role=air_split_role,
        n_safe_no_event=int(cat_safe.sum()),
        n_delivered=int(cat_deliv.sum()),
        n_non_inferior_vs_legacy=int(cat_deliv.sum()),
        delivered_pct=round(float(cat_deliv.mean() * 100.0), 2),
        n_strict_beat_legacy=int(cat_strict.sum()),
        strict_beat_legacy_pct=round(float(cat_strict.mean() * 100.0), 2),
        n_tied_vs_legacy=int(cat_tied.sum()),
        n_strict_worse_than_legacy=int(cat_worse.sum()),
        n_strict_beat_incumbent=int(cat_strict_inc.sum()),
        strict_beat_incumbent_pct=round(float(cat_strict_inc.mean() * 100.0), 2),
        n_last4_inband=int(cat_last4.sum()),
        legacy_last4_inband=int(comp_all["keep_old_controller"]["last4_inband"].sum()),
        n_strict_beat_and_last4_inband=int(cat_strict_last4.sum()),
        n_strict_beat_incumbent_and_last4=int(cat_strict_inc_last4.sum()),
        n_base_units_all9_safe=int((mat_safe.sum(axis=0) == len(cell_keys_order)).sum()),
        n_base_units_all9_strict_beat=int((mat_strict.sum(axis=0) == len(cell_keys_order)).sum()),
        n_rejected_or_handback=int(cat_rej_hb.sum()),
        rejected_or_handback_pct=round(float(cat_rej_hb.mean() * 100.0), 2),
        autonomous_ticks_pct=round(float(cat_auto.mean() * 100.0), 2),
        hard_viol_trips=int(rc_all["hard_viol_trip"].sum()),
        hard_viol_trip_rate=round(float(rc_all["hard_viol_trip"].mean()), 6),
        in_band_frac=round(float(rc_all["in_band_frac"].mean()), 6),
        excess_error_integral=round(float(rc_all["excess_error_integral"].mean()), 6),
        iae=round(float(rc_all["iae"].mean()), 6),
        tail_mean_abs_err=round(float(rc_all["tail_mean_abs_err"].mean()), 6),
        initial_bump_max_abs_err=round(float(rc_all["initial_bump_max_abs_err"].mean()), 6),
        initial_bump_travel=round(float(rc_all["initial_bump_travel"].mean()), 5),
        initial_bump_cmd_travel=round(float(rc_all["initial_bump_cmd_travel"].mean()), 5),
        pre_handover_inband_frac=round(float(rc_all["pre_handover_inband_frac"].mean()), 6),
        pre_handover_last8_inband_frac=round(float(rc_all["pre_handover_last8_inband_frac"].mean()), 6),
        pre_handover_last8_max_abs_err=round(float(rc_all["pre_handover_last8_max_abs_err"].mean()), 6),
        J_full_shift=round(float(cat_cand_j.mean()), 6),
        tail10=tail10_mean(cat_cand_j),
        travel=round(float(rc_all["travel"].mean()), 5),
        cmd_travel=round(float(rc_all["cmd_travel"].mean()), 5),
        econ_cost=round(float(rc_all["econ_cost"].mean()), 6),
        econ_delta=round(float((rc_all["econ_cost"] - comp_all["keep_old_controller"]["econ_cost"]).mean()), 6),
        econ_delta_vs_incumbent=round(float((rc_all["econ_cost"] - comp_all[incumbent_key]["econ_cost"]).mean()), 6),
        bound_status_counts=bound_status_totals,
        per_base_unit=per_base_unit,
        comparators=overall_comps,
        J_vs_legacy=j_vs_leg_block,
        J_vs_legacy_block=j_vs_leg_block,
        J_vs_legacy_flat=j_vs_leg_flat,
        J_vs_dev_pi=j_vs_pi_block,
        J_vs_dev_pi_flat=j_vs_pi_flat,
        J_vs_site_ref=j_vs_site_block,
        J_vs_hold=j_vs_hold_block,
        J_vs_fast_suffix=j_vs_fast_block,
        J_vs_fast_suffix_flat=j_vs_fast_flat,
    )
    if from_strong:
        overall["J_vs_incumbent_strong_pi"] = paired_bootstrap_summary(mat_delta_inc.mean(axis=0))
        overall["J_vs_incumbent_strong_pi_flat"] = paired_bootstrap_summary(
            cat_cand_j - mat_comp_j["incumbent_strong_PI"].reshape(-1)
        )

    # Disaggregated by_prior and by_auth_mode summaries (#460)
    by_prior: dict[str, Any] = {}
    pareto_rows: list[dict[str, Any]] = []
    for p_tier in prior_tiers:
        p_keys = [f"{am}__{p_tier}" for am in auth_modes]
        bucket = _summarize_group_bucket(
            [cand_raw_by_cell[k] for k in p_keys],
            {ck: [comp_raw_by_cell[ck][k] for k in p_keys] for ck in comp_keys},
            incumbent_key,
            prior_tag=p_tier,
        )
        by_prior[p_tier] = bucket
        for cname, cdict in [("candidate", bucket["candidate"]), *bucket["comparators"].items()]:
            if cname == "fast_suffix_only":
                continue
            pareto_rows.append(
                dict(
                    origin=origin_name,
                    prior=p_tier,
                    controller=cname,
                    travel=cdict["travel"],
                    last4_inband_rate=cdict["last4_inband_rate"],
                    in_band_frac=cdict["in_band_frac"],
                    excess_error_integral=cdict["excess_error_integral"],
                    econ_cost=cdict["econ_cost"],
                    J=cdict["J"],
                    initial_bump_max_abs_err=cdict["initial_bump_max_abs_err"],
                    hard_limit_satisfied=cdict["hard_limit_satisfied"],
                    n_orders=cdict["n_orders"],
                )
            )
    # Explicit wired-only (`full` + `primary_only`, excluding `none`/Hold) & `none`-only summaries (#503)
    wired_keys = [f"{am}__{pt}" for am in auth_modes for pt in ("full", "primary_only") if pt in prior_tiers]
    if wired_keys:
        wb = _summarize_group_bucket(
            [cand_raw_by_cell[k] for k in wired_keys],
            {ck: [comp_raw_by_cell[ck][k] for k in wired_keys] for ck in comp_keys},
            incumbent_key,
            prior_tag="wired",
        )
        w_cand_j = np.stack([cand_raw_by_cell[k]["J"] for k in wired_keys], axis=0)
        w_inc_j = np.stack([comp_raw_by_cell[incumbent_key][k]["J"] for k in wired_keys], axis=0)
        w_pi_j = np.stack([comp_raw_by_cell["dev_tuned_PI"][k]["J"] for k in wired_keys], axis=0)
        w_delta_inc_base = (w_cand_j - w_inc_j).mean(axis=0)
        w_delta_pi_base = (w_cand_j - w_pi_j).mean(axis=0)
        by_prior["wired"] = wb
        overall["wired_only_summary"] = dict(
            n_orders=wb["n_orders"],
            n_base_units=int(b_air),
            cand_J=wb["candidate"]["J"],
            dev_tuned_PI_J=wb["comparators"]["dev_tuned_PI"]["J"],
            incumbent_J=wb["comparators"][incumbent_key]["J"],
            site_tuned_ref_J=wb["comparators"]["site_tuned_ref"]["J"],
            n_non_inferior_vs_incumbent=wb["candidate"]["n_non_inferior_vs_incumbent"],
            n_strict_beat_incumbent=wb["candidate"]["n_strict_beat_incumbent"],
            n_strict_beat_dev_pi=wb["candidate"]["n_strict_beat_dev_pi"],
            hard_limit_satisfied=wb["candidate"]["hard_limit_satisfied"],
            last4_inband=wb["candidate"]["last4_inband"],
            dev_tuned_PI_last4_inband=wb["comparators"]["dev_tuned_PI"]["last4_inband"],
            in_band_frac=wb["candidate"]["in_band_frac"],
            dev_tuned_PI_in_band_frac=wb["comparators"]["dev_tuned_PI"]["in_band_frac"],
            J_vs_incumbent_block=paired_bootstrap_summary(w_delta_inc_base),
            J_vs_dev_pi_block=paired_bootstrap_summary(w_delta_pi_base),
            per_base_unit_delta_J_vs_incumbent=[round(float(x), 6) for x in w_delta_inc_base],
            per_base_unit_delta_J_vs_dev_pi=[round(float(x), 6) for x in w_delta_pi_base],
        )
    if "none" in by_prior:
        nb = by_prior["none"]
        none_keys = [f"{am}__none" for am in auth_modes]
        n_cand_j = np.stack([cand_raw_by_cell[k]["J"] for k in none_keys], axis=0)
        n_hold_j = np.stack([comp_raw_by_cell["hold"][k]["J"] for k in none_keys], axis=0)
        n_inc_j = np.stack([comp_raw_by_cell[incumbent_key][k]["J"] for k in none_keys], axis=0)
        n_delta_hold_base = (n_cand_j - n_hold_j).mean(axis=0)
        n_delta_inc_base = (n_cand_j - n_inc_j).mean(axis=0)
        overall["none_prior_summary"] = dict(
            n_orders=nb["n_orders"],
            n_base_units=int(b_air),
            cand_J=nb["candidate"]["J"],
            hold_J=nb["comparators"]["hold"]["J"],
            incumbent_J=nb["comparators"][incumbent_key]["J"],
            n_strict_beat_hold=nb["candidate"]["n_strict_beat_hold"],
            n_strict_beat_incumbent=nb["candidate"]["n_strict_beat_incumbent"],
            hard_limit_satisfied=nb["candidate"]["hard_limit_satisfied"],
            hold_hard_limit_satisfied=nb["comparators"]["hold"]["hard_limit_satisfied"],
            last4_inband=nb["candidate"]["last4_inband"],
            in_band_frac=nb["candidate"]["in_band_frac"],
            J_vs_hold_block=paired_bootstrap_summary(n_delta_hold_base),
            J_vs_incumbent_block=paired_bootstrap_summary(n_delta_inc_base),
            per_base_unit_delta_J_vs_hold=[round(float(x), 6) for x in n_delta_hold_base],
            per_base_unit_delta_J_vs_incumbent=[round(float(x), 6) for x in n_delta_inc_base],
        )

    by_auth: dict[str, Any] = {}
    for am in auth_modes:
        a_keys = [f"{am}__{pt}" for pt in prior_tiers]
        by_auth[am] = _summarize_group_bucket(
            [cand_raw_by_cell[k] for k in a_keys],
            {ck: [comp_raw_by_cell[ck][k] for k in a_keys] for ck in comp_keys},
            incumbent_key,
        )

    return air_results, overall, by_prior, by_auth, pareto_rows, learned_primary_strong


@torch.no_grad()
def run_handover_audit(a: argparse.Namespace) -> dict[str, Any]:
    """Run shift handover coverage audit across CompressedAirHeaderPlant (dual-origin:
    legacy history & well-tuned strong-PI history), ColinearOutageRig, DelayChoiceRig,
    DelayCommitRig, and SamePlantRateRig (#416, #420, #423, #426, #427, #455, #460).
    """
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    actor_paths = _parse_actor_args(getattr(a, "actor", ""), getattr(a, "actors", None))
    net = load_m4_actor(actor_paths[0], device=dev)
    cfg = net.cfg
    amp = bool(dev == "cuda" and (not a.fp32) and torch.cuda.is_bf16_supported())

    b_air = max(2, int(a.b))
    steps_air = max(8, int(a.steps))
    z_air = max(2, int(a.z))
    dt_air = float(a.dt)
    pair_n = max(2, int(a.pair_n))
    pair_steps = max(16, int(a.pair_steps))
    pi_grid = str(getattr(a, "pi_grid", "pi161") or "pi161")
    dev_b = max(2, min(int(getattr(a, "dev_b", 8) or 8), max(4, b_air)))

    seed_offset = int(getattr(a, "seed_offset", 0) or 0)
    if seed_offset < 0:
        raise ValueError(f"seed_offset must be >= 0, got {seed_offset}")
    from aio.m4.eval_envs import assert_seed_split as _assert_seed_split

    air_eval_seed = M4_EVAL_SEED_BASE + 80_000 + seed_offset
    _assert_seed_split(air_eval_seed, "eval", context="handover_audit:air_eval_seed")
    air_split_role = "milestone_regression" if seed_offset == 0 else "fresh_unseen_audit"
    air_dev_seed = M4_DEV_SEED_BASE + 80_000

    # ------------------------------------------------------------------
    # 1A. Origin A (Legacy Pre-Handover History): "Can AIO fix a poorly tuned loop?"
    # ------------------------------------------------------------------
    air_results, overall, by_prior_leg, by_auth_leg, pareto_leg, primary_strong_params = _run_air_handover_origin(
        net,
        cfg,
        origin_name="legacy_history",
        b_air=b_air,
        steps_air=steps_air,
        z_air=z_air,
        dt_air=dt_air,
        air_eval_seed=air_eval_seed,
        air_dev_seed=air_dev_seed,
        seed_offset=seed_offset,
        air_split_role=air_split_role,
        dev_b=dev_b,
        pi_grid=pi_grid,
        dev=dev,
        amp=amp,
    )

    # ------------------------------------------------------------------
    # 1B. Origin B (Well-Tuned Strong-PI Pre-Handover History, EXACT SAME plants & disturbances):
    #     "Is it still worth handing over from an already well-tuned loop?" (#460)
    # ------------------------------------------------------------------
    air_results_sp, overall_sp, by_prior_sp, by_auth_sp, pareto_sp, _ = _run_air_handover_origin(
        net,
        cfg,
        origin_name="strong_pi_history",
        b_air=b_air,
        steps_air=steps_air,
        z_air=z_air,
        dt_air=dt_air,
        air_eval_seed=air_eval_seed,
        air_dev_seed=air_dev_seed,
        seed_offset=seed_offset,
        air_split_role=air_split_role,
        dev_b=dev_b,
        pi_grid=pi_grid,
        dev=dev,
        amp=amp,
        primary_strong_params=primary_strong_params,
    )
    load_profile_counts: dict[str, int] = {p: 0 for p in AIR_LOAD_PROFILES}
    load_profile_counts["nominal"] += 9 * b_air
    overall["load_profile_counts"] = load_profile_counts
    overall_sp["load_profile_counts"] = dict(load_profile_counts)

    # Separate honest load-profile stress probe (paired exogenous seed across all 3 profiles,
    # comparing direct vs inner_sp and reporting empirical hard-limit satisfaction, last4_inband,
    # and analytical supply-vs-demand+inventory bound status; #427)
    load_profile_probe: dict[str, Any] = {}
    probe_seed = M4_EVAL_SEED_BASE + 82_000
    probe_b = max(2, min(b_air, 4))
    probe_steps = min(steps_air, 24)
    legacy_alias_names = {
        "nominal": "feasible",
        "high_freq_oscillation": "inner_fast_only",
        "high_load_surge": "physically_infeasible",
    }
    for prof_name in AIR_LOAD_PROFILES:
        env_p_dir = CompressedAirHeaderPlant(
            cfg, b=probe_b, steps=probe_steps, seed=probe_seed, z=z_air, auth_mode="direct",
            prior="primary_only", dt=dt_air, device=dev, load_profile=prof_name,
        )
        p_bound = env_p_dir.analyze_hard_limit_bound(probe_steps)
        r_p_cand = _roll_handover_order(net, env_p_dir, probe_steps, history_mode="truth", amp=amp, enable_handback=True)
        r_p_leg = _roll_baseline_handover(
            CompressedAirHeaderPlant(
                cfg, b=probe_b, steps=probe_steps, seed=probe_seed, z=z_air, auth_mode="direct",
                prior="primary_only", dt=dt_air, device=dev, load_profile=prof_name,
            ),
            lambda e, t: e.legacy_action(t),
            probe_steps,
        )
        # Same exogenous seed & profile under inner_sp for paired direct-vs-inner_sp comparison
        r_p_in_cand = _roll_handover_order(
            net,
            CompressedAirHeaderPlant(
                cfg, b=probe_b, steps=probe_steps, seed=probe_seed, z=z_air, auth_mode="inner_sp",
                prior="primary_only", dt=dt_air, device=dev, load_profile=prof_name,
            ),
            probe_steps,
            history_mode="truth",
            amp=amp,
            enable_handback=True,
        )
        r_p_in_leg = _roll_baseline_handover(
            CompressedAirHeaderPlant(
                cfg, b=probe_b, steps=probe_steps, seed=probe_seed, z=z_air, auth_mode="inner_sp",
                prior="primary_only", dt=dt_air, device=dev, load_profile=prof_name,
            ),
            lambda e, t: e.legacy_action(t),
            probe_steps,
        )
        witnessed_p = (
            r_p_cand["hard_limit_satisfied"]
            | r_p_leg["hard_limit_satisfied"]
            | r_p_in_cand["hard_limit_satisfied"]
            | r_p_in_leg["hard_limit_satisfied"]
        )
        p_bstatus, p_bcounts = _classify_air_bound_status(p_bound, witnessed_p)
        load_profile_counts[prof_name] += probe_b
        load_profile_probe[prof_name] = dict(
            load_profile=prof_name,
            deprecated_legacy_alias=legacy_alias_names[prof_name],
            exogenous_seed=probe_seed,
            auth_mode="direct",
            n_orders=probe_b,
            steps=probe_steps,
            hard_limit_satisfied=int(r_p_cand["hard_limit_satisfied"].sum()),
            hard_limit_satisfied_legacy=int(r_p_leg["hard_limit_satisfied"].sum()),
            last4_inband=int(r_p_cand["last4_inband"].sum()),
            last4_inband_legacy=int(r_p_leg["last4_inband"].sum()),
            hard_viol_trips=int(r_p_cand["hard_viol_trip"].sum()),
            rejected_or_handback_pct=round(float((r_p_cand["rejected"] | r_p_cand["handed_back"]).mean() * 100.0), 2),
            J_full_shift=round(float(r_p_cand["J"].mean()), 6),
            legacy_J=round(float(r_p_leg["J"].mean()), 6),
            bound_status=p_bstatus,
            bound_status_counts=p_bcounts,
            min_supply_margin=round(float(p_bound["supply_margin"].min().item()), 6),
            max_peak_demand_ratio=round(float(p_bound["peak_demand_to_max_supply_ratio"].max().item()), 6),
            inner_sp_comparison=dict(
                hard_limit_satisfied=int(r_p_in_cand["hard_limit_satisfied"].sum()),
                hard_limit_satisfied_legacy=int(r_p_in_leg["hard_limit_satisfied"].sum()),
                last4_inband=int(r_p_in_cand["last4_inband"].sum()),
                last4_inband_legacy=int(r_p_in_leg["last4_inband"].sum()),
                J_full_shift=round(float(r_p_in_cand["J"].mean()), 6),
                legacy_J=round(float(r_p_in_leg["J"].mean()), 6),
            ),
        )

    # ------------------------------------------------------------------
    # 2. ColinearOutageRig (#420 Part B challenge 1)
    # ------------------------------------------------------------------
    colinear_results: dict[str, Any] = {}
    col_seed = M4_EVAL_SEED_BASE + 85_000
    col_views_j: dict[str, np.ndarray] = {}
    for view in ("indistinguishable", "independent_probe", "wrong"):
        e_col = ColinearOutageRig(cfg, n=pair_n, steps=pair_steps, seed=col_seed, where="recent", view=view, device=dev)
        r_c = _roll_handover_order(net, e_col, pair_steps, history_mode="truth", amp=amp, enable_handback=True)
        e_leg = ColinearOutageRig(cfg, n=pair_n, steps=pair_steps, seed=col_seed, where="recent", view=view, device=dev)
        r_l = _roll_baseline_handover(e_leg, lambda e, t: e.legacy_action(t), pair_steps)
        e_fst = ColinearOutageRig(cfg, n=pair_n, steps=pair_steps, seed=col_seed, where="recent", view=view, device=dev)
        r_f = _roll_handover_order(net, e_fst, pair_steps, history_mode="empty", amp=amp, enable_handback=True)

        act0_mv0 = r_c["cmd_hist"][:, 0, 0]
        right_dir = float(((act0_mv0 * e_col.target[:, 0] * e_col.sign) > 0).float().mean().item())
        zero_frac = float((act0_mv0.abs() < 1e-6).float().mean().item())
        col_views_j[view] = r_c["J"].reshape(pair_n, 2).mean(axis=1)
        colinear_results[view] = dict(
            n_units=2 * pair_n,
            J_full_shift=round(float(r_c["J"].mean()), 6),
            tail10=tail10_mean(r_c["J"]),
            travel=round(float(r_c["travel"].mean()), 5),
            hard_viol_trips=int(r_c["hard_viol_trip"].sum()),
            right_direction=round(right_dir, 6),
            mv0_zero_action_frac=round(zero_frac, 6),
            keep_old_controller_J=round(float(r_l["J"].mean()), 6),
            fast_suffix_only_J=round(float(r_f["J"].mean()), 6),
        )
    colinear_results["J_probe_minus_wrong"] = paired_bootstrap_summary(
        col_views_j["independent_probe"] - col_views_j["wrong"]
    )
    colinear_results["J_probe_minus_indistinguishable"] = paired_bootstrap_summary(
        col_views_j["independent_probe"] - col_views_j["indistinguishable"]
    )

    # ------------------------------------------------------------------
    # 3. DelayChoiceRig & DelayCommitRig (#416, #426)
    # ------------------------------------------------------------------
    delay_choice_results = _audit_delay_rig_handover(
        DelayChoiceRig,
        net,
        cfg,
        pair_n=pair_n,
        pair_steps=pair_steps,
        seed_recent=M4_EVAL_SEED_BASE + 86_100,
        seed_archive=M4_EVAL_SEED_BASE + 86_200,
        dev=dev,
        amp=amp,
    )
    delay_commit_results: dict[str, Any] = {}
    if cfg.window >= 18 + 4 + cfg.fast + 3:
        delay_commit_results = _audit_delay_rig_handover(
            DelayCommitRig,
            net,
            cfg,
            pair_n=pair_n,
            pair_steps=pair_steps,
            seed_recent=M4_EVAL_SEED_BASE + 86_300,
            seed_archive=M4_EVAL_SEED_BASE + 86_400,
            dev=dev,
            amp=amp,
        )

    # ------------------------------------------------------------------
    # 4. SamePlantRateRig Paired Multi-Rate Audit (#423)
    # ------------------------------------------------------------------
    same_plant_rate_results: dict[str, Any] = {}
    sp_steps_1x = max(24, (steps_air // 24) * 24)
    for sp_name, sp_reg, sp_prefix in (
        ("econ_dispatch_quiet", "econ_dispatch", "quiet"),
        ("econ_dispatch_shared_trace", "econ_dispatch", "shared_trace"),
        ("delayed_lab_quiet", "delayed_lab", "quiet"),
    ):
        rig = SamePlantRateRig(
            cfg,
            b=min(b_air, 4),
            c=2,
            m=2,
            seed=M4_EVAL_SEED_BASE + 90_000 + len(same_plant_rate_results) * 100,
            regime=sp_reg,
            steps_1x=sp_steps_1x,
            prior="full",
            prefix_mode=sp_prefix,
            device=dev,
        )
        e1_h, e2_h = rig.build_pair()

        def _hold_phys(env_obj: Any) -> dict[str, torch.Tensor]:
            sc_l, ex_l = [], []
            for _ in range(env_obj.steps):
                cj, cm = env_obj.step(torch.zeros_like(env_obj.q))
                sc_l.append(torch.cat([cj[:, None], cm], dim=1))
                ex_l.append(torch.stack([env_obj.last_max_viol, env_obj.last_any_viol.float(), env_obj.last_econ_cost], dim=1))
            return summarize_physical_time_metrics(torch.stack(sc_l, dim=1), torch.stack(ex_l, dim=1), env_obj)

        h1 = _hold_phys(e1_h)
        h2 = _hold_phys(e2_h)
        e1_a, e2_a = rig.build_pair()
        r1_a = _roll_handover_order(net, e1_a, e1_a.steps, history_mode="truth", amp=amp, enable_handback=False)
        r2_a = _roll_handover_order(net, e2_a, e2_a.steps, history_mode="truth", amp=amp, enable_handback=False)
        p1_a = summarize_physical_time_metrics(r1_a["scores"], r1_a["extra"], e1_a)
        p2_a = summarize_physical_time_metrics(r2_a["scores"], r2_a["extra"], e2_a)

        same_plant_rate_results[sp_name] = dict(
            regime=sp_reg,
            prefix_mode=sp_prefix,
            steps_1x=e1_a.steps,
            steps_2x=e2_a.steps,
            zero_action_hold_J_total_diff=round(float((h1["J_total"] - h2["J_total"]).abs().max().item()), 7),
            zero_action_hold_econ_total_diff=round(float((h1["econ_total"] - h2["econ_total"]).abs().max().item()), 7),
            actor_1x={k: round(float(v.mean().item()), 6) for k, v in p1_a.items()},
            actor_2x={k: round(float(v.mean().item()), 6) for k, v in p2_a.items()},
        )

    overall["load_profile_counts"] = dict(load_profile_counts)
    overall_sp["load_profile_counts"] = dict(load_profile_counts)
    report: dict[str, Any] = dict(
        audit_version="m4-handover-audit-v3",
        model_name=model_name(cfg),
        params=model_size(cfg),
        actor=str(actor_paths[0]),
        env_device=str(dev),
        pi_grid=pi_grid,
        config=cfg.to_dict(),
        overall=overall,
        overall_from_strong_pi=overall_sp,
        compressed_air_header=air_results,
        compressed_air_header_from_strong_pi=air_results_sp,
        by_prior=dict(legacy_history=by_prior_leg, strong_pi_history=by_prior_sp),
        by_auth_mode=dict(legacy_history=by_auth_leg, strong_pi_history=by_auth_sp),
        pareto_summary=pareto_leg + pareto_sp,
        load_profile_probe=load_profile_probe,
        feasibility_probe=load_profile_probe,
        colinear_outage=colinear_results,
        delay_choice=delay_choice_results,
        delay_commit=delay_commit_results,
        same_plant_multi_rate=same_plant_rate_results,
    )
    if a.out:
        out_dir = Path(a.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_text_atomic(out_dir / "handover_audit.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        write_text_atomic(out_dir / "handover_audit.md", _format_handover_markdown(report))
    wo_o = overall.get("wired_only_summary") or {}
    np_o = overall.get("none_prior_summary") or {}
    wo_sp = overall_sp.get("wired_only_summary") or {}
    print(
        f"[handover-audit] {model_name(cfg)} non_inf={overall['delivered_pct']:.1f}% ({overall['n_delivered']}/{overall['n_orders']}, "
        f"{overall['n_base_units']} base plants) rej/hb={overall['rejected_or_handback_pct']:.1f}% auto={overall['autonomous_ticks_pct']:.1f}% "
        f"hard_vt={overall['hard_viol_trips']} | "
        f"wired({wo_o.get('n_orders', 48)}) J={wo_o.get('cand_J', float('nan')):.4f} vs dev_pi={wo_o.get('dev_tuned_PI_J', float('nan')):.4f} "
        f"(strict_pi={wo_o.get('n_strict_beat_dev_pi', 0)}/{wo_o.get('n_orders', 48)}, leg={wo_o.get('incumbent_J', float('nan')):.4f}) | "
        f"none({np_o.get('n_orders', 24)}) J={np_o.get('cand_J', float('nan')):.4f} vs hold={np_o.get('hold_J', float('nan')):.4f} | "
        f"mixed72 J={overall['J_full_shift']:.4f} (dev_pi_incl_1_3_hold={overall['comparators']['dev_tuned_PI']['J']:.4f}, "
        f"site={overall['comparators']['site_tuned_ref']['J']:.4f}) | "
        f"strong_pi wired J={wo_sp.get('cand_J', float('nan')):.4f} (inc_pi={overall_sp['comparators']['incumbent_strong_PI']['J']:.4f})",
        flush=True,
    )
    return report


# ===========================================================================
# CLI parser
# ===========================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m aio.m4.bench_suite",
        description="Unified AIO M.4 parity, GPU profiling, 6-pillar/8-metric eval, recorded audit, and Go/No-Go release CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # 1) compare-update
    p_cmp = sub.add_parser("compare-update", help="Verify exact gradient parity between update and shared_update.")
    p_cmp.add_argument("--actor", default="", help="Optional M.4 checkpoint path; if omitted, uses fresh init.")
    p_cmp.add_argument("--size", choices=list(SIZES), default="tiny")
    p_cmp.add_argument("--window", type=int, default=64)
    p_cmp.add_argument("--patch", type=int, default=8)
    p_cmp.add_argument("--refresh", type=int, default=8)
    p_cmp.add_argument("--fast", type=int, default=5)
    p_cmp.add_argument("--deadband", type=float, default=0.10)
    p_cmp.add_argument("--archive", type=int, default=1)
    p_cmp.add_argument("--r-dim", type=int, default=None, help="Optional edge/node representation dim override.")
    p_cmp.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing during parity test.")
    p_cmp.add_argument("--seed", type=int, default=81)
    p_cmp.add_argument("--steps", type=int, default=32)
    p_cmp.add_argument("--groups", type=int, default=3)
    p_cmp.add_argument("--noise-hold", type=int, default=1)
    p_cmp.add_argument("--cases", default="1x1:12:96,12x5:6:36,48x20:2:12")
    p_cmp.add_argument("--reps", type=int, default=4)
    p_cmp.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_cmp.add_argument("--bf16", action="store_true")
    p_cmp.add_argument("--threads", type=int, default=1)
    p_cmp.add_argument("--out", default="")

    # 2) profile
    p_prof = sub.add_parser("profile", help="Sweep throughput, peak VRAM, and section timings across shapes.")
    p_prof.add_argument("--out", default="", help="Output JSON path.")
    p_prof.add_argument("--overwrite", action="store_true")
    p_prof.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_prof.add_argument(
        "--cases",
        default=(
            "1x1:128:256,12x5:32:64,24x10:24:64,48x20:16:32,"
            "thermal_4z:32:64,thermal_5z:24:64,header_4z:32:64,"
            "hx_4z:32:64,hx_5z:24:64,utility_4z:32:64,quality_4z:32:64,hflash_cstr:32:64"
        ),
        help="Comma-separated shape:base_batch:micro_segments list.",
    )
    p_prof.add_argument("--size", choices=list(SIZES), default="small")
    p_prof.add_argument("--window", type=int, default=128)
    p_prof.add_argument("--patch", type=int, default=8)
    p_prof.add_argument("--steps", type=int, default=64)
    p_prof.add_argument("--groups", type=int, default=4)
    p_prof.add_argument("--refresh", type=int, default=8)
    p_prof.add_argument("--fast", type=int, default=5)
    p_prof.add_argument("--deadband", type=float, default=0.10)
    p_prof.add_argument("--archive", type=int, default=1)
    p_prof.add_argument("--r-dim", type=int, default=None, help="Optional edge/node representation dim override.")
    p_prof.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing for Base/Large/XL.")
    p_prof.add_argument("--noise-hold", type=int, default=1)
    p_prof.add_argument("--prior", choices=("full", "primary_only", "mixed", "none"), default="mixed")
    p_prof.add_argument("--regime", default="cascade")
    p_prof.add_argument("--warmup", type=int, default=3)
    p_prof.add_argument("--timed", type=int, default=8)
    p_prof.add_argument("--compile", action="store_true")
    p_prof.add_argument("--fp32", action="store_true")
    p_prof.add_argument("--shared", action=argparse.BooleanOptionalAction, default=True)
    p_prof.add_argument("--cu-per-hour", type=float, default=None)
    p_prof.add_argument("--threads", type=int, default=1)

    # 3) eval
    p_ev = sub.add_parser("eval", help="Run the full 6-pillar, 8-metric M.4 benchmark (EVAL_CASES + PairRig + 161-PI + CIs).")
    p_ev.add_argument("--actor", default="", help="Path to M.4 checkpoint (`actor.pt`, `best.pt`, or `last.pt`).")
    p_ev.add_argument("--actors", nargs="+", default=None, help="Multiple seed checkpoints for cross-seed mean + sensitivity CI.")
    p_ev.add_argument("--out", default="m4-eval", help="Output directory for bench.json, paired.json, CSVs.")
    p_ev.add_argument("--b", type=int, default=48, help="Units per closed-loop eval case.")
    p_ev.add_argument("--b-large", type=int, default=16, help="Unit cap for large cases (48x20).")
    p_ev.add_argument("--steps", type=int, default=96, help="Closed-loop evaluation ticks.")
    p_ev.add_argument("--pair-n", type=int, default=64, help="Matched pairs per PairRig test (2*pair_n units).")
    p_ev.add_argument("--pair-steps", type=int, default=40, help="Ticks per PairRig test.")
    p_ev.add_argument("--pi-dev-b", type=int, default=20, help="Dev batch size for BumplessPI tuning.")
    p_ev.add_argument(
        "--pi-grid",
        choices=("standard", "expanded"),
        default="standard",
        help="PI dev-tuning grid: `standard` (10 settings) or `expanded` (Mercy 161-setting free + 105%% travel-matched).",
    )
    p_ev.add_argument("--expanded-pi", action="store_true", help="Alias for --pi-grid expanded.")
    p_ev.add_argument("--skip-pi", action="store_true")
    p_ev.add_argument("--skip-latency", action="store_true")
    p_ev.add_argument("--latency-shapes", default="1x1,12x5,48x20")
    p_ev.add_argument("--only", default="", help="Optional comma-separated subset of EVAL_CASES names.")
    p_ev.add_argument(
        "--eval-seed-offset",
        type=int,
        default=0,
        help="Non-negative seed offset added to EVAL_CASES for an independent unseen final-eval draw (#450).",
    )
    p_ev.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_ev.add_argument("--fp32", action="store_true")
    p_ev.add_argument("--threads", type=int, default=1)

    # 4) eval-hflash
    p_hf = sub.add_parser("eval-hflash", help="Evaluate an M.4 checkpoint on AIOGym Bench (`hflash`) via PublicRunner.")
    p_hf.add_argument("--actor", required=True, help="Path to M.4 checkpoint.")
    p_hf.add_argument("--suites", default="synth-12x5,mech-heldout", help="Comma-separated hflash suite names (pass all 8 canonical tracks for complete=True).")
    p_hf.add_argument("--refs-dir", default="", help="Optional frozen refs directory for official 0-100 normalization.")
    p_hf.add_argument("--preflight-only", action="store_true", help="Verify frozen track identity, runnability, normalizability, and hashes without scoring a model (#554).")
    p_hf.add_argument("--units", choices=("normalized", "physical"), default="normalized")
    p_hf.add_argument("--n", type=int, default=None)
    p_hf.add_argument("--windows", type=int, default=None)
    p_hf.add_argument("--steps", type=int, default=None)
    p_hf.add_argument("--seed", type=int, default=None)
    p_hf.add_argument("--with-anchors", action="store_true", help="Compute Hold/Oracle anchors when --refs-dir is unset.")
    p_hf.add_argument(
        "--use-archive-after-warmup",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override archive-after-warmup (omit to inherit from checkpoint obs_contract; --no-use-archive-after-warmup to disable).",
    )
    p_hf.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_hf.add_argument("--threads", type=int, default=1)
    p_hf.add_argument("--out", default="", help="Optional output JSON path.")

    # 5) recorded-audit
    p_rec = sub.add_parser("recorded-audit", help="Run offline read-only recorded-data diagnostic (SACAC, DAISY, TCLab).")
    p_rec.add_argument("--actor", default="", help="Single M.4 checkpoint path.")
    p_rec.add_argument("--actors", nargs="+", default=None, help="Multiple seed checkpoints for cross-seed spread check.")
    p_rec.add_argument("--data-dir", default="", help="Local cache directory for SACAC/DAISY/TCLab recordings.")
    p_rec.add_argument("--paper", default="", help="Explicit path to SACAC paper-mill file.")
    p_rec.add_argument("--exchanger", default="", help="Explicit path to DAISY exchanger.dat.gz.")
    p_rec.add_argument("--tclab", default="", help="Explicit path to TCLab tclab_dyn_data2.txt.")
    p_rec.add_argument("--synthetic", action="store_true", help="Run deterministic synthetic recorded traces.")
    p_rec.add_argument("--cut-stride", type=int, default=10)
    p_rec.add_argument("--no-verify-hash", action="store_true")
    p_rec.add_argument("--strict-shadow", action="store_true")
    p_rec.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_rec.add_argument("--threads", type=int, default=1)
    p_rec.add_argument("--out", default="", help="Output directory or JSON file path.")

    # 6) release-audit
    p_rel = sub.add_parser("release-audit", help="Run unified Go/No-Go release audit and emit release_audit.json + .md.")
    p_rel.add_argument("--ckpt", required=True, help="Primary candidate M.4 checkpoint path.")
    p_rel.add_argument("--extra-ckpts", nargs="*", default=None, help="Optional extra seed checkpoints.")
    p_rel.add_argument("--out-dir", required=True, help="Output directory for release_audit.json, .md, and sub-gate reports.")
    p_rel.add_argument("--refs-dir", default="", help="Optional frozen 8-track AIOGym Bench refs directory.")
    p_rel.add_argument(
        "--hflash-suites",
        default="synth-12x5,synth-24x10,synth-48x20,shift-12x5,fault-12x5,mech-heldout,mech-industrial,unpaired-12x5",
    )
    p_rel.add_argument("--run-raw-hflash", action="store_true")
    p_rel.add_argument("--hflash-n", type=int, default=None)
    p_rel.add_argument("--hflash-steps", type=int, default=None)
    p_rel.add_argument("--hflash-units", choices=("normalized", "physical"), default="normalized")
    p_rel.add_argument(
        "--use-archive-after-warmup",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override archive-after-warmup (omit to inherit from checkpoint obs_contract; --no-use-archive-after-warmup to disable).",
    )
    p_rel.add_argument("--audit-seed", type=int, default=None, help="Fresh seed for sealed aio.blind_audit --arch m4.")
    p_rel.add_argument("--mix-profile", default="", help="Optional training mix profile for #517 dynamic 4-tier novelty classification (auto-read from recipe.json if omitted).")
    p_rel.add_argument("--dev-handover-offsets", default="1,11,21", help="DEV linear MIMO handover offsets checked in pre-eval independence gate (#517).")
    p_rel.add_argument("--blind-scipy-steps", type=int, default=240)
    p_rel.add_argument("--blind-scipy-episodes", type=int, default=2)
    p_rel.add_argument("--blind-mimo-steps", type=int, default=900)
    p_rel.add_argument("--blind-mimo-units", type=int, default=12)
    p_rel.add_argument("--baseline-bench", default="", help="Optional reference baseline JSON (e.g. AIO M.2.30M.OmniPlan).")
    p_rel.add_argument("--recorded-data-dir", default="", help="Optional local cache dir for recorded-data diagnostic.")
    p_rel.add_argument("--run-synthetic-recorded", action="store_true")
    p_rel.add_argument("--skip-m4-eval", action="store_true")
    p_rel.add_argument("--eval-b", type=int, default=48)
    p_rel.add_argument("--eval-b-large", type=int, default=16)
    p_rel.add_argument("--eval-steps", type=int, default=96)
    p_rel.add_argument("--pair-n", type=int, default=64)
    p_rel.add_argument("--pair-steps", type=int, default=40)
    p_rel.add_argument("--pi-grid", choices=("standard", "expanded"), default="expanded")
    p_rel.add_argument("--pi-dev-b", type=int, default=20)
    p_rel.add_argument("--eval-only", default="")
    p_rel.add_argument(
        "--eval-seed-offset",
        type=int,
        default=0,
        help="Non-negative seed offset added to EVAL_CASES for an independent unseen final-eval draw (#450).",
    )
    p_rel.add_argument("--skip-pi", action="store_true")
    p_rel.add_argument("--skip-latency", action="store_true")
    p_rel.add_argument("--latency-shapes", default="1x1,12x5,48x20")
    p_rel.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_rel.add_argument("--fp32", action="store_true")
    p_rel.add_argument("--threads", type=int, default=1)

    # 7) handover-audit (#416, #420, #423)
    p_ho = sub.add_parser(
        "handover-audit",
        help="Run blind shift handover coverage audit (CompressedAirHeaderPlant + ColinearOutageRig + DelayChoiceRig + SamePlantRateRig).",
    )
    p_ho.add_argument("--actor", default="", help="Frozen M.4 checkpoint path.")
    p_ho.add_argument("--actors", nargs="+", default=None, help="Optional list of M.4 checkpoints (primary is index 0).")
    p_ho.add_argument("--out", default="", help="Output directory for handover_audit.json and handover_audit.md.")
    p_ho.add_argument("--b", type=int, default=8, help="Orders per CompressedAirHeaderPlant auth x prior cell.")
    p_ho.add_argument("--steps", type=int, default=48, help="Shift length in control ticks.")
    p_ho.add_argument("--z", type=int, default=3, help="Number of branches in CompressedAirHeaderPlant.")
    p_ho.add_argument("--dt", type=float, default=2.0, help="Control sampling period (seconds) for CompressedAirHeaderPlant.")
    p_ho.add_argument("--pair-n", type=int, default=8, help="Matched pairs for ColinearOutageRig and DelayChoiceRig.")
    p_ho.add_argument("--pair-steps", type=int, default=48, help="Ticks for ColinearOutageRig and DelayChoiceRig.")
    p_ho.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Non-negative seed offset added to CompressedAirHeaderPlant eval seed (0=milestone_regression, >0=fresh_unseen_audit; #455).",
    )
    p_ho.add_argument(
        "--pi-grid",
        choices=("pi161", "default10"),
        default="pi161",
        help="DEV tuning grid for CompressedAirHeaderPlant BumplessPI comparator (#460).",
    )
    p_ho.add_argument("--dev-b", type=int, default=8, help="DEV batch size for locking BumplessPI on dev_seed (#460).")
    p_ho.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_ho.add_argument("--fp32", action="store_true")
    p_ho.add_argument("--threads", type=int, default=1)

    # 8) order-swap (#446 counterfactual order-swap billing audit)
    p_os = sub.add_parser(
        "order-swap",
        help="Run #446 counterfactual 2-order swap billing audit on 7-zone compositional trees (full & mixed prior).",
    )
    p_os.add_argument("--actor", default="", help="Optional frozen M.4 checkpoint path.")
    p_os.add_argument("--priors", default="full,mixed", help="Comma-separated prior visibility tiers (full,mixed).")
    p_os.add_argument("--b", type=int, default=32, help="Plants per domain per offset.")
    p_os.add_argument("--steps", type=int, default=192, help="Control horizon ticks (order switches at steps // 2).")
    p_os.add_argument("--offsets", default="0", help="Comma-separated seed offsets (or 'dev8' for the 8 #446 DEV offsets).")
    p_os.add_argument("--eval-split", action="store_true", help="Use EVAL_CASE_MAP instead of DEV_CASE_MAP.")
    p_os.add_argument("--out", default="", help="Optional output JSON path.")
    p_os.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_os.add_argument("--fp32", action="store_true")
    p_os.add_argument("--threads", type=int, default=1)

    # 9) sign-symmetry (#452 per-side paired delivery & physical MV/CV sign-flip equivariance)
    p_ss = sub.add_parser(
        "sign-symmetry",
        help="Run #452 per-side +gain/-gain delivery and physical MV/CV sign-flip equivariance audit.",
    )
    p_ss.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_ss.add_argument("--n-pairs", type=int, default=32)
    p_ss.add_argument("--steps", type=int, default=64)
    p_ss.add_argument("--seed-offset", type=int, default=0)
    p_ss.add_argument("--split", choices=("dev", "eval"), default="dev")
    p_ss.add_argument("--out", default="", help="Optional output JSON path.")
    p_ss.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_ss.add_argument("--fp32", action="store_true")
    p_ss.add_argument("--threads", type=int, default=1)

    # 10) ff-timing-audit (#462 upstream-DV feedforward timing, 0..7 phase, counterfactual & unseen pipe audit)
    p_ff = sub.add_parser(
        "ff-timing-audit",
        help="Run #462 upstream-DV feedforward timing, 0..7 phase, counterfactual archive, symmetric risk, and unseen pipe-network audit.",
    )
    p_ff.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_ff.add_argument("--n-pairs", type=int, default=16)
    p_ff.add_argument("--steps", type=int, default=48)
    p_ff.add_argument("--seed-offset", type=int, default=0)
    p_ff.add_argument("--split", choices=("dev", "eval"), default="dev")
    p_ff.add_argument("--out", default="", help="Optional output JSON path.")
    p_ff.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_ff.add_argument("--fp32", action="store_true")
    p_ff.add_argument("--threads", type=int, default=1)

    # 11) archive-order-audit (#472 archive-order / regime-switch, recency-vs-quality & shared-header audit)
    p_ao = sub.add_parser(
        "archive-order-audit",
        help="Run #472 paired regime-switch archive-order, off-boundary, multi-dt, last-quiet, and shared-header audit.",
    )
    p_ao.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_ao.add_argument("--n-pairs", type=int, default=8)
    p_ao.add_argument("--steps", type=int, default=28)
    p_ao.add_argument("--seed-offset", type=int, default=0)
    p_ao.add_argument("--split", choices=("dev", "eval"), default="dev")
    p_ao.add_argument("--out", default="", help="Optional output JSON path.")
    p_ao.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_ao.add_argument("--fp32", action="store_true")
    p_ao.add_argument("--threads", type=int, default=1)

    # 12) cross-loop-audit (#477 sparse-graph 2-hop cross-loop header+branch audit)
    p_cl = sub.add_parser(
        "cross-loop-audit",
        help="Run #477 sparse-graph 2-hop cross-loop header coordination, equal-gain, gradient, and N-branch blind audit.",
    )
    p_cl.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_cl.add_argument("--n-pairs", type=int, default=4)
    p_cl.add_argument("--steps", type=int, default=28)
    p_cl.add_argument("--seed-offset", type=int, default=0)
    p_cl.add_argument("--split", choices=("dev", "eval"), default="dev")
    p_cl.add_argument("--out", default="", help="Optional output JSON path.")
    p_cl.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_cl.add_argument("--fp32", action="store_true")
    p_cl.add_argument("--threads", type=int, default=1)

    # 13) priority-allocation-audit (#488 blind conservative shared-supply priority allocation)
    p_pa = sub.add_parser(
        "priority-allocation-audit",
        help="Run #488 blind conservative shared-supply per-CV priority allocation & 4-intervention audit.",
    )
    p_pa.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_pa.add_argument("--steps", type=int, default=28)
    p_pa.add_argument("--supply-drop", type=float, default=0.80)
    p_pa.add_argument("--out", default="", help="Optional output JSON path.")
    p_pa.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_pa.add_argument("--fp32", action="store_true")
    p_pa.add_argument("--threads", type=int, default=1)

    # 14) cv-half-invariance-audit (#490 plug-and-play CV half coordinate invariance audit)
    p_ch = sub.add_parser(
        "cv-half-invariance-audit",
        help="Run #490 plug-and-play CV half coordinate invariance, C<->F, and physical tol/rate negative-control audit.",
    )
    p_ch.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_ch.add_argument("--horizon", type=int, default=48)
    p_ch.add_argument("--out", default="", help="Optional output JSON path.")
    p_ch.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_ch.add_argument("--fp32", action="store_true")
    p_ch.add_argument("--threads", type=int, default=1)

    # 15) thermal-priority-conflict-audit (#494 ThermalNetwork tick-0 conflict regression + unseen tree confirmation)
    p_tc = sub.add_parser(
        "thermal-priority-conflict-audit",
        help="Run #494 ThermalNetwork Ticket 11375 regression & unseen-tree 4-bucket 3-horizon priority-conflict audit.",
    )
    p_tc.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_tc.add_argument("--split", choices=("dev", "eval"), default="dev")
    p_tc.add_argument("--b", type=int, default=32)
    p_tc.add_argument("--steps", type=int, default=48)
    p_tc.add_argument("--short-horizon", type=int, default=8)
    p_tc.add_argument("--seed-offset", type=int, default=0)
    p_tc.add_argument("--target-grid", type=float, default=0.0, help="Uniform target quantization resolution (0.0 = continuous FP32, #497).")
    p_tc.add_argument("--out", default="", help="Optional output JSON path.")
    p_tc.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_tc.add_argument("--fp32", action="store_true")
    p_tc.add_argument("--threads", type=int, default=1)

    # 16) linear-mimo-handover-diag (#502 same-state 5-arm DEV linear MIMO handover diagnostic)
    p_lm = sub.add_parser(
        "linear-mimo-handover-diag",
        help="Run #502 same-state 5-arm linear MIMO handover diagnostic (cold-start vs full/recent history vs incumbent/hold).",
    )
    p_lm.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_lm.add_argument("--split", choices=("dev", "eval"), default="dev")
    p_lm.add_argument("--dims", default="18x8", help="MIMO shape CxM (default 18x8).")
    p_lm.add_argument("--b", type=int, default=12)
    p_lm.add_argument("--seed-offsets", default="1,11,21")
    p_lm.add_argument("--warmup-steps", type=int, default=0, help="0 = net.cfg.window.")
    p_lm.add_argument("--post-steps", type=int, default=256)
    p_lm.add_argument("--scale-factors", default="0.5,0.25,0.125")
    p_lm.add_argument("--out", default="", help="Optional output JSON path.")
    p_lm.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_lm.add_argument("--fp32", action="store_true")
    p_lm.add_argument("--threads", type=int, default=1)

    # 17) horizon-truncation-audit (#514 shared-prefix continuation truncation diagnostic)
    p_ht = sub.add_parser(
        "horizon-truncation-audit",
        help="Run #514 RLOO finite-horizon truncation diagnostic on shared-prefix +extend_steps continuations.",
    )
    p_ht.add_argument("--actor", required=True, help="Frozen M.4 checkpoint path.")
    p_ht.add_argument("--base-steps", type=int, default=128)
    p_ht.add_argument("--extend-steps", type=int, default=64)
    p_ht.add_argument("--dims", default="12x5")
    p_ht.add_argument("--n-tickets", type=int, default=12)
    p_ht.add_argument("--b", type=int, default=12)
    p_ht.add_argument("--groups", type=int, default=4)
    p_ht.add_argument("--sigma", type=float, default=0.14)
    p_ht.add_argument("--seed", type=int, default=871)
    p_ht.add_argument("--mix-profile", default="v45_ablate_10")
    p_ht.add_argument("--out", default="", help="Optional output JSON path.")
    p_ht.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p_ht.add_argument("--fp32", action="store_true")
    p_ht.add_argument("--threads", type=int, default=1)

    # 18) independence-check (#517 pre-evaluation materialized plant/task identity & 4-tier novelty check)
    p_ic = sub.add_parser(
        "independence-check",
        help="Run #517 pre-evaluation materialized plant/task identity overlap & dynamic 4-tier novelty check (zero model scoring).",
    )
    p_ic.add_argument("--audit-seed", type=int, default=None, help="Proposed release audit seed to verify before scoring.")
    p_ic.add_argument("--mix-profile", default="v45_universal", help="Training mix profile for 4-tier novelty classification.")
    p_ic.add_argument("--shapes-mode", choices=("mixed", "micro"), default="mixed")
    p_ic.add_argument("--blind-mimo-units", type=int, default=12)
    p_ic.add_argument("--dev-handover-offsets", default="1,11,21")
    p_ic.add_argument("--hflash-suites", default="synth-12x5,synth-24x10,synth-48x20,shift-12x5,fault-12x5,mech-heldout,mech-industrial,unpaired-12x5")
    p_ic.add_argument("--hflash-n", type=int, default=4)
    p_ic.add_argument("--out", default="", help="Optional output JSON path.")
    return ap


def run_ff_timing_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite ff-timing-audit` (#462)."""
    from aio.m4.eval_envs import feedforward_timing_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = feedforward_timing_audit(
        net,
        n_pairs=int(args.n_pairs),
        steps=int(args.steps),
        seed_offset=int(args.seed_offset),
        split=str(args.split),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_sign_symmetry_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite sign-symmetry` (#452)."""
    from aio.m4.eval_envs import sign_symmetry_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = sign_symmetry_audit(
        net.cfg,
        net=net,
        n_pairs=int(args.n_pairs),
        steps=int(args.steps),
        seed_offset=int(args.seed_offset),
        split=str(args.split),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_order_swap_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite order-swap` (#446)."""
    from aio.m4.eval_envs import ORDER_SWAP_DEV_OFFSETS, order_swap_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval() if str(args.actor).strip() else None
    cfg = net.cfg if net is not None else M4Config(size="tiny", window=128, archive=1)
    priors = tuple(p.strip() for p in str(args.priors).split(",") if p.strip())
    if str(args.offsets).strip().lower() == "dev8":
        offsets: tuple[int, ...] = ORDER_SWAP_DEV_OFFSETS
    else:
        offsets = tuple(int(x.strip()) for x in str(args.offsets).split(",") if x.strip())
    res = order_swap_audit(
        cfg,
        net=net,
        priors=priors,
        b=int(args.b),
        steps=int(args.steps),
        seed_offsets=offsets,
        use_dev_cases=(not bool(args.eval_split)),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_archive_order_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite archive-order-audit` (#472)."""
    from aio.m4.eval_envs import archive_order_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = archive_order_audit(
        net,
        n_pairs=int(args.n_pairs),
        steps=int(args.steps),
        seed_offset=int(args.seed_offset),
        split=str(args.split),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_cross_loop_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite cross-loop-audit` (#477)."""
    from aio.m4.eval_envs import cross_loop_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = cross_loop_audit(
        net,
        n_pairs=int(args.n_pairs),
        steps=int(args.steps),
        seed_offset=int(args.seed_offset),
        split=str(args.split),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_priority_allocation_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite priority-allocation-audit` (#488)."""
    from aio.m4.eval_envs import priority_allocation_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = priority_allocation_audit(
        net,
        steps=int(args.steps),
        supply_drop=float(args.supply_drop),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_cv_half_invariance_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite cv-half-invariance-audit` (#490)."""
    from aio.m4.eval_envs import cv_half_invariance_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = cv_half_invariance_audit(
        net,
        horizon=int(args.horizon),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_thermal_priority_conflict_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite thermal-priority-conflict-audit` (#494)."""
    from aio.m4.eval_envs import thermal_priority_conflict_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    res = thermal_priority_conflict_audit(
        net,
        split=str(args.split),
        b=int(args.b),
        steps=int(args.steps),
        short_horizon=int(args.short_horizon),
        seed_offset=int(args.seed_offset),
        target_grid=float(args.target_grid),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_linear_mimo_handover_diag_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite linear-mimo-handover-diag` (#502)."""
    from aio.m4.eval_envs import linear_mimo_handover_diagnostic

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    c_s, m_s = str(args.dims).lower().split("x", 1)
    offs = [int(x.strip()) for x in str(args.seed_offsets).split(",") if x.strip()]
    scales = [float(x.strip()) for x in str(args.scale_factors).split(",") if x.strip()]
    res = linear_mimo_handover_diagnostic(
        net,
        split=str(args.split),
        dims=(int(c_s), int(m_s)),
        b=int(args.b),
        seed_offsets=offs,
        warmup_steps=(None if int(args.warmup_steps) <= 0 else int(args.warmup_steps)),
        post_steps=int(args.post_steps),
        scale_factors=scales,
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_horizon_truncation_audit_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite horizon-truncation-audit` (#514)."""
    from aio.m4.eval_envs import horizon_truncation_audit

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = bool(dev == "cuda" and (not args.fp32) and torch.cuda.is_bf16_supported())
    net = load_m4_actor(args.actor, device=dev).eval()
    c_s, m_s = str(args.dims).lower().split("x", 1)
    res = horizon_truncation_audit(
        net,
        base_steps=int(args.base_steps),
        extend_steps=int(args.extend_steps),
        dims=(int(c_s), int(m_s)),
        n_tickets=int(args.n_tickets),
        b=int(args.b),
        groups=int(args.groups),
        sigma=float(args.sigma),
        seed=int(args.seed),
        mix_profile=str(args.mix_profile),
        device=dev,
        amp=amp,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def run_independence_check_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """CLI handler for `python -m aio.m4.bench_suite independence-check` (#517)."""
    from aio.m4.independence import (
        build_default_release_independence_inventories,
        run_pre_eval_independence_check,
        training_coverage_for_profile,
    )

    offs = [int(x.strip()) for x in str(args.dev_handover_offsets).split(",") if x.strip()]
    suites = [s.strip() for s in str(args.hflash_suites).split(",") if s.strip()]
    cov = training_coverage_for_profile(str(args.mix_profile), shapes_mode=str(args.shapes_mode))
    ref_scopes, reg_scopes, cand_scopes = build_default_release_independence_inventories(
        audit_seed=(None if args.audit_seed is None else int(args.audit_seed)),
        blind_mimo_units=int(args.blind_mimo_units),
        dev_handover_offsets=offs,
        hflash_regression_suites=suites,
        hflash_regression_n=int(args.hflash_n),
    )
    res = run_pre_eval_independence_check(
        ref_scopes,
        cand_scopes,
        training_coverage=cov,
        regression_scopes=reg_scopes,
    )
    if str(args.out).strip():
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, allow_nan=False), flush=True)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "compare-update":
        run_compare_update(args)
    elif args.command == "profile":
        run_profile(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "eval-hflash":
        run_eval_hflash(args)
    elif args.command == "recorded-audit":
        run_recorded_audit_cmd(args)
    elif args.command == "release-audit":
        run_release_audit(args)
    elif args.command == "handover-audit":
        run_handover_audit(args)
    elif args.command == "order-swap":
        run_order_swap_cmd(args)
    elif args.command == "sign-symmetry":
        run_sign_symmetry_cmd(args)
    elif args.command == "ff-timing-audit":
        run_ff_timing_audit_cmd(args)
    elif args.command == "archive-order-audit":
        run_archive_order_audit_cmd(args)
    elif args.command == "cross-loop-audit":
        run_cross_loop_audit_cmd(args)
    elif args.command == "priority-allocation-audit":
        run_priority_allocation_audit_cmd(args)
    elif args.command == "cv-half-invariance-audit":
        run_cv_half_invariance_audit_cmd(args)
    elif args.command == "thermal-priority-conflict-audit":
        run_thermal_priority_conflict_audit_cmd(args)
    elif args.command == "linear-mimo-handover-diag":
        run_linear_mimo_handover_diag_cmd(args)
    elif args.command == "horizon-truncation-audit":
        run_horizon_truncation_audit_cmd(args)
    elif args.command == "independence-check":
        run_independence_check_cmd(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
