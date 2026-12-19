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
from dataclasses import fields as dataclass_fields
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
    decode,
    fast_inputs,
    load_m4_actor,
    model_name,
    model_size,
)
from aio.m4.eval_envs import (
    DEFAULT_PI_GRID,
    DEV_CASE_MAP,
    EVAL_CASES,
    BumplessPI,
    EvalCase,
    PairRig,
    hold_policy,
    make_eval_env,
)
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.recorded_audit import METHODOLOGICAL_NOTE as RECORDED_METHODOLOGICAL_NOTE, run_recorded_audit
from aio.m4.rl import digest, roll, segment, shared_update, update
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

    scores = ep["scores"].detach().double().cpu()  # (B, T, 7)
    b, t_steps = scores.shape[:2]
    c = int(ep["prior"].shape[1])
    w = int(cfg.window)
    traj = ep["tape"][:, w + 1 : w + 1 + t_steps].detach().double().cpu()  # (B, T, C+M, 10)
    spec = ep["spec"].detach().double().cpu()  # (B, C+M, 6)

    y = traj[:, :, :c, 0]
    ref = traj[:, :, :c, 3]
    q_pos = traj[:, :, c:, 0]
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
                ctx = cpu_net.context(tape[:, k : k + w + 1], env.dt, env.prior, old)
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
    """Summarize `(n_seeds, n_units)` metric arrays into all 8 required metrics + cross-seed stats."""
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
    stats["per_seed_J"] = per_seed_j
    stats["seed_J_range"] = [min(per_seed_j), max(per_seed_j)] if per_seed_j else [0.0, 0.0]
    stats["seed_J_spread"] = round(float(max(per_seed_j) - min(per_seed_j)), 7) if len(per_seed_j) >= 2 else 0.0
    stats["per_seed_trip_rate"] = per_seed_trip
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

    all_cases = _collect_eval_cases()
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
                paired_summary[case.name] = dict(pillar=p_canon, status="skipped_no_archive")
                continue
            max_lag = 4 if case.task == "sign" else max(case.lag_pair)
            min_w = max(80 if max_lag >= 48 else 0, max_lag + 6 + cfg.fast + 4)
            if cfg.window < min_w:
                paired_summary[case.name] = dict(pillar=p_canon, lag_pair=list(case.lag_pair), status=f"skipped_window_lt_{min_w}")
                continue

            n_pairs = max(2, int(a.pair_n))
            p_steps = int(a.pair_steps)
            if max_lag >= 48:
                p_steps = max(p_steps, max_lag + 16)
            views_j: dict[str, np.ndarray] = {}
            entry: dict[str, Any] = dict(
                pillar=p_canon,
                task=case.task,
                where=case.where,
                lag_pair=list(case.lag_pair),
                seed=case.seed,
                n_pairs=n_pairs,
                n_seeds=len(nets),
                steps=p_steps,
                views={},
            )
            for view in ("right", "wrong", "flat", "told"):
                seed_metrics: dict[str, list[np.ndarray]] = {}
                seed_pair_j: list[np.ndarray] = []
                seed_dir: list[float] = []
                seed_zero: list[float] = []
                step_lat_ms_list: list[float] = []
                for s_idx, net in enumerate(nets):
                    env = PairRig(
                        cfg,
                        n=n_pairs,
                        steps=p_steps,
                        seed=case.seed,
                        task=case.task,
                        where=case.where,
                        view=view,
                        device=dev,
                        lag_pair=case.lag_pair,
                    )
                    t0_r = time.perf_counter()
                    ep = roll(net, env, p_steps, 1, case.seed + 1, 0.0, amp=amp)
                    dt_ms_step = (time.perf_counter() - t0_r) * 1e3 / max(1, p_steps * 2 * n_pairs)
                    step_lat_ms_list.append(dt_ms_step)
                    m_np = _extract_episode_metrics(ep, cfg)
                    for mk, mv in m_np.items():
                        seed_metrics.setdefault(mk, []).append(mv)
                    action0 = ep["cmd"][:, 0, 0]
                    correct = (action0 * env.target[:, 0] * env.sign) > 0
                    j_pair = m_np["J"].reshape(n_pairs, 2).mean(axis=1)
                    seed_pair_j.append(j_pair)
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
                metric_stack = {mk: np.stack(vals, axis=0) for mk, vals in seed_metrics.items()}
                lat_view = _resolve_case_latency_ms(latency, 1, 1, float(np.mean(step_lat_ms_list)))
                v_stats = _summarize_method_arrays(metric_stack, latency_ms=lat_view)
                v_stats["right_direction"] = round(float(np.mean(seed_dir)), 6)
                v_stats["zero"] = round(float(np.mean(seed_zero)), 6)
                entry["views"][view] = v_stats

            for comp in ("wrong", "flat"):
                entry[f"J_right_minus_{comp}"] = paired_bootstrap_summary(views_j["right"] - views_j[comp])
            entry["J_wrong_minus_flat"] = paired_bootstrap_summary(views_j["wrong"] - views_j["flat"])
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
        # Cross-seed pillar range
        n_s = len(nets)
        per_seed_p_j = [
            round(float(np.mean([r["stats"]["per_seed_J"][si] for r in recs if len(r["stats"].get("per_seed_J", [])) > si])), 6)
            for si in range(n_s)
        ]
        agg["per_seed_J"] = per_seed_p_j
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
        required_metrics=list(REQUIRED_METRICS),
        pillars_canonical=list(CANONICAL_PILLARS),
        pillars=pillars,
        latency_cpu_ms=latency,
        bench=bench_summary,
        paired=paired_summary,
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


@torch.no_grad()
def run_eval_hflash(a: argparse.Namespace) -> dict[str, Any]:
    from aio.frozen_eval import (
        format_bench_summary_line,
        load_eval_track_detailed,
        summarize_bench_eval,
        summarize_raw_track_result,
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

    ctl = AIOM4PublicController.from_checkpoint(
        a.actor,
        device=dev,
        stay=True,
        use_archive_after_warmup=bool(a.use_archive_after_warmup),
    )
    mname = model_name(ctl.cfg)
    suite_names = [s.strip() for s in a.suites.split(",") if s.strip()]
    results: dict[str, Any] = {}
    eval_tuples: list[tuple[str, int, str]] = []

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
            if not tr.runnable or tr.batches is None:
                results[sname] = dict(status="unreadable", reason=tr.reason)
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
                    in_spec_pct=round(float(res.in_spec_pct), 2),
                    action_tv=round(float(res.mean_tv), 4),
                    elapsed_s=round(dt_s, 3),
                    scorecard=card,
                )
            else:
                raw_sum = summarize_raw_track_result(res, tr)
                raw_sum["elapsed_s"] = round(dt_s, 3)
                results[sname] = raw_sum
        summary = summarize_bench_eval(results, eval_tuples, is_partial_suite_subset=False)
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
            entry: dict[str, Any] = dict(
                status="raw",
                suite=sname,
                n_units=n_units,
                n_windows=n_windows,
                steps=steps,
                loss=round(float(res.unit_losses.mean().item()), 4),
                safe=round(float(res.safe_pct), 2),
                in_spec_pct=round(float(res.in_spec_pct), 2),
                action_tv=round(float(res.mean_tv), 4),
                elapsed_s=round(dt_s, 3),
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
            print(
                f"[eval-hflash] {sname:16s} loss={entry['loss']:.3f} safe={entry['safe']:.1f}% "
                f"in_spec={entry['in_spec_pct']:.1f}% tv={entry['action_tv']:.4f}"
                + (f" score={entry['score']:+.1f}" if "score" in entry else "")
                + f" ({dt_s:.2f}s)",
                flush=True,
            )
        summary = dict(
            suites=suite_names,
            mean_loss=round(float(np.mean([v["loss"] for v in results.values()])), 4) if results else None,
            mean_safe=round(float(np.mean([v["safe"] for v in results.values()])), 2) if results else None,
        )

    payload = dict(
        model_name=mname,
        params=model_size(ctl.cfg),
        config=ctl.cfg.to_dict(),
        actor=str(a.actor),
        units=a.units,
        summary=summary,
        tracks=results,
    )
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
            cand_j = cand_p.get("J", cand_p.get("mean_J"))
            base_j = base_p.get("J", base_p.get("mean_J"))
            entry_p: dict[str, Any] = {}
            if isinstance(cand_j, (int, float)) and isinstance(base_j, (int, float)):
                dj = round(float(cand_j) - float(base_j), 6)
                pct = round(100.0 * dj / max(abs(float(base_j)), 1e-9), 2)
                entry_p.update(cand_J=float(cand_j), base_J=float(base_j), delta_J=dj, delta_J_pct=pct)
                if pct > 5.0:
                    regressions.append(f"pillar:{pname} J regressed {pct:+.2f}% ({cand_j:.5f} vs {base_j:.5f})")
            cand_t10 = cand_p.get("tail10")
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
    file_sha = _file_sha256(ckpt_path)
    tensor_sha, n_tensors, n_state_elems = canonical_tensor_sha256(pol.state_dict())
    n_params = sum(p.numel() for p in pol.parameters())
    mname = model_name(pol.cfg)

    iso_tracker = _IsolationTracker(enabled=True)
    probe_ctl = AIOM4PublicController(pol, device=dev)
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
    # Gate 2: Full 6-Pillar 8-Metric M.4 Industrial Benchmark
    # ------------------------------------------------------------------
    m4_eval_report: Optional[dict[str, Any]] = None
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
            device=dev,
            fp32=bool(a.fp32),
            threads=int(a.threads),
        )
        m4_eval_report = run_eval(ev_args)

        # Hard safety check (NEVER hides trips!)
        tripped_cases: list[tuple[str, float]] = []
        max_trip = 0.0
        for cname, cdata in m4_eval_report["bench"].items():
            tr_val = float(cdata["methods"]["actor"]["trip_rate"])
            if tr_val > max_trip:
                max_trip = tr_val
            if tr_val > 0.0:
                tripped_cases.append((cname, tr_val))
        if max_trip > 0.05:
            safety_status = "FAIL"
            risks.append(
                "Hard safety trips > 5%: " + ", ".join(f"{n} ({v:.1%})" for n, v in tripped_cases)
            )
        elif tripped_cases:
            safety_status = "WARN"
            risks.append(
                "Non-zero trips observed: " + ", ".join(f"{n} ({v:.1%})" for n, v in tripped_cases)
            )
        else:
            safety_status = "PASS"
        checklist.append(
            dict(
                gate="m4_hard_safety",
                blocking=True,
                status=safety_status,
                detail=f"max_trip_rate={max_trip:.4f}, cases_with_trips={len(tripped_cases)}/{len(m4_eval_report['bench'])}",
            )
        )

        # Single-loop non-regression vs PI (5% screen per design/04-scale.md §4)
        single_entry = m4_eval_report["bench"].get("single")
        if single_entry and "pi" in single_entry.get("methods", {}):
            aj = float(single_entry["methods"]["actor"]["J"])
            pj = float(single_entry["methods"]["pi"]["J"])
            rel_pct = 100.0 * (aj - pj) / max(abs(pj), 1e-9)
            if rel_pct > 5.0:
                pi_status = "WARN"
                risks.append(
                    f"Single-loop regression vs dev-tuned PI: actor J={aj:.5f} vs PI J={pj:.5f} ({rel_pct:+.1f}% > +5% screen)"
                )
            else:
                pi_status = "PASS"
            bud_note = ""
            if "pi_budget" in single_entry["methods"]:
                bj = float(single_entry["methods"]["pi_budget"]["J"])
                b_pct = 100.0 * (aj - bj) / max(abs(bj), 1e-9)
                bud_note = f"; vs travel-matched PI J={bj:.5f} ({b_pct:+.1f}%)"
                if b_pct > 5.0:
                    risks.append(
                        f"Single-loop regression vs travel-matched PI: actor J={aj:.5f} vs budget-PI J={bj:.5f} ({b_pct:+.1f}%)"
                    )
            checklist.append(
                dict(
                    gate="m4_single_loop_vs_pi",
                    blocking=False,
                    status=pi_status,
                    detail=f"single actor J={aj:.5f} vs PI J={pj:.5f} ({rel_pct:+.1f}%){bud_note}",
                )
            )
        else:
            checklist.append(
                dict(
                    gate="m4_single_loop_vs_pi",
                    blocking=False,
                    status="SKIPPED",
                    detail="single case or PI baseline not executed",
                )
            )

        # PairRig history adaptation & wrong-archive risk
        paired_ran = {k: v for k, v in m4_eval_report["paired"].items() if "views" in v}
        if paired_ran:
            sign_cases = [v for v in paired_ran.values() if v.get("task") == "sign"]
            sign_ok = all(float(v["J_right_minus_flat"]["ci95"][1]) < 0.0 for v in sign_cases) if sign_cases else True
            worst_wrong = max(
                ((k, float(v["J_wrong_minus_flat"]["delta"])) for k, v in paired_ran.items()),
                key=lambda kv: kv[1],
            )
            if not sign_ok:
                risks.append("PairRig sign adaptation CI95 upper bound did not stay < 0 on all sign cases.")
            if worst_wrong[1] > 0.05:
                risks.append(
                    f"Wrong-archive vulnerability: {worst_wrong[0]} J_wrong - J_flat = {worst_wrong[1]:+.5f}"
                )
            checklist.append(
                dict(
                    gate="m4_history_adaptation",
                    blocking=False,
                    status="PASS" if sign_ok else "WARN",
                    detail=(
                        f"{len(paired_ran)} PairRig cases run; sign_CI_lt_0={sign_ok}; "
                        f"max wrong-archive penalty={worst_wrong[0]} ({worst_wrong[1]:+.5f})"
                    ),
                )
            )
        else:
            checklist.append(
                dict(
                    gate="m4_history_adaptation",
                    blocking=False,
                    status="SKIPPED",
                    detail="No PairRig cases ran",
                )
            )

        # Worst-10% tail stability report
        tail_spikes: list[str] = []
        for cname, cdata in m4_eval_report["bench"].items():
            aj = float(cdata["methods"]["actor"]["J"])
            at10 = float(cdata["methods"]["actor"]["tail10"])
            if at10 > max(0.5, 3.0 * aj):
                tail_spikes.append(f"{cname}(J={aj:.4f}, tail10={at10:.4f})")
        if tail_spikes:
            risks.append("Heavy worst-10% tails (>3x J and >0.5): " + ", ".join(tail_spikes))
        checklist.append(
            dict(
                gate="m4_tail_stability",
                blocking=False,
                status="WARN" if tail_spikes else "PASS",
                detail=f"{len(tail_spikes)} heavy tail10 outliers across {len(m4_eval_report['bench'])} cases",
            )
        )
    else:
        checklist.append(
            dict(gate="m4_6pillar_eval", blocking=True, status="SKIPPED", detail="Skipped via --skip-m4-eval")
        )

    # ------------------------------------------------------------------
    # Gate 3: Frozen 8-Track AIOGym Bench (`hflash`)
    # ------------------------------------------------------------------
    hflash_report: Optional[dict[str, Any]] = None
    if a.refs_dir or a.run_raw_hflash:
        hf_args = argparse.Namespace(
            actor=str(ckpt_path),
            suites=str(a.hflash_suites),
            refs_dir=str(a.refs_dir or ""),
            units=str(a.hflash_units),
            n=a.hflash_n,
            windows=1,
            steps=a.hflash_steps,
            seed=None,
            with_anchors=False,
            use_archive_after_warmup=False,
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
        if unreadable or unsafe_tracks:
            hf_status = "FAIL" if unreadable else "WARN"
            if unreadable:
                risks.append("Unreadable AIOGym Bench tracks: " + ", ".join(unreadable))
            if unsafe_tracks:
                risks.append("AIOGym Bench safety < 100%: " + ", ".join(unsafe_tracks))
        elif bad_tails:
            hf_status = "WARN"
            risks.append("AIOGym Bench worst10 < -25: " + ", ".join(bad_tails))
        else:
            hf_status = "PASS"
        checklist.append(
            dict(
                gate="hflash_frozen_bench" if a.refs_dir else "hflash_raw_bench",
                blocking=bool(a.refs_dir),
                status=hf_status,
                detail=f"{len(tracks)} tracks evaluated (unreadable={len(unreadable)}, unsafe={len(unsafe_tracks)}, bad_tails={len(bad_tails)})",
            )
        )
    else:
        checklist.append(
            dict(
                gate="hflash_frozen_bench",
                blocking=True,
                status="SKIPPED",
                detail="No --refs-dir provided; frozen 8-track AIOGym Bench not executed",
            )
        )

    # ------------------------------------------------------------------
    # Gate 4: Sealed Pre-Release External Blind Audit (`aio.blind_audit`)
    # ------------------------------------------------------------------
    blind_report: Optional[dict[str, Any]] = None
    if a.audit_seed is not None:
        seed = assert_fresh_audit_seed(int(a.audit_seed))

        def _make_ctl() -> AIOM4PublicController:
            return AIOM4PublicController(pol, device=dev)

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
    # Honest Final Go/No-Go Verdict (never hides failures or skipped gates)
    # ------------------------------------------------------------------
    blocking_fails = [g for g in checklist if g["blocking"] and g["status"] == "FAIL"]
    blocking_skips = [g for g in checklist if g["blocking"] and g["status"] == "SKIPPED"]
    any_warns = [g for g in checklist if g["status"] == "WARN"]

    if blocking_fails:
        verdict = "NO_GO"
    elif blocking_skips:
        verdict = "INCOMPLETE"
    elif any_warns:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "GO"

    report: dict[str, Any] = dict(
        audit_version="m4-release-audit-v1",
        verdict=verdict,
        elapsed_s=round(time.perf_counter() - t0_all, 3),
        checkpoint=dict(
            path=str(ckpt_path),
            all_ckpts=all_ckpts,
            model_name=mname,
            params=n_params,
            state_dict_elements=n_state_elems,
            n_tensors=n_tensors,
            sha256=file_sha,
            canonical_tensor_sha256=tensor_sha,
            config=pol.cfg.to_dict(),
        ),
        checklist=checklist,
        risks_and_regressions=risks,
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
    p_prof.add_argument("--prior", choices=("full", "mixed", "none"), default="mixed")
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
    p_ev.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_ev.add_argument("--fp32", action="store_true")
    p_ev.add_argument("--threads", type=int, default=1)

    # 4) eval-hflash
    p_hf = sub.add_parser("eval-hflash", help="Evaluate an M.4 checkpoint on AIOGym Bench (`hflash`) via PublicRunner.")
    p_hf.add_argument("--actor", required=True, help="Path to M.4 checkpoint.")
    p_hf.add_argument("--suites", default="synth-12x5,mech-heldout", help="Comma-separated hflash suite names.")
    p_hf.add_argument("--refs-dir", default="", help="Optional frozen refs directory for official 0-100 normalization.")
    p_hf.add_argument("--units", choices=("normalized", "physical"), default="normalized")
    p_hf.add_argument("--n", type=int, default=None)
    p_hf.add_argument("--windows", type=int, default=None)
    p_hf.add_argument("--steps", type=int, default=None)
    p_hf.add_argument("--seed", type=int, default=None)
    p_hf.add_argument("--with-anchors", action="store_true", help="Compute Hold/Oracle anchors when --refs-dir is unset.")
    p_hf.add_argument("--use-archive-after-warmup", action="store_true")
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
    p_rel.add_argument("--audit-seed", type=int, default=None, help="Fresh seed for sealed aio.blind_audit --arch m4.")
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
    p_rel.add_argument("--skip-pi", action="store_true")
    p_rel.add_argument("--skip-latency", action="store_true")
    p_rel.add_argument("--latency-shapes", default="1x1,12x5,48x20")
    p_rel.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_rel.add_argument("--fp32", action="store_true")
    p_rel.add_argument("--threads", type=int, default=1)
    return ap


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
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
