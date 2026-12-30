"""Sealed Pre-Release External Blind Audit Gate (`aio.blind_audit`).

STRICT METHODOLOGY RULE:
  - NEVER import or invoke this module inside training loops, hyperparameter sweeps,
    or architecture-selection scripts.
  - Only invoke as the final pre-release sign-off audit with a fresh caller-supplied
    `--audit-seed` disjoint from all training, dev-validation, and AIOGym Bench seeds.

Audit Pillars:
  1. `blind-external-scipy-ode`: Locally defined closed-loop process
     simulator (`scipy.integrate.solve_ivp(..., method="BDF")`) running 3
     nonlinear industrial topologies completely absent from both H-Flash's 26 train
     plants and 20 AIOGym Bench evaluation plants — with actuator backlash/stiction,
     valve lag, sensor quantization/drift/freeze, heat-transfer fouling, and RHP
     inverse response, benchmarked head-to-head against `Hold` and a nominal
     finite-difference `StaticLinearMPC`.
  2. `blind-extreme-mimo`: Out-of-distribution unseen rectangular plant dimensions
     (`6x3`, `18x8`, `36x15`), a separate disturbance menu, heavy concurrent faults
     (`0.65`), endurance horizon, and both paired and unpaired control,
     benchmarked head-to-head against `Hold` and `StaticMPC`.
  3. `simulator_isolation`: Multi-stage object-graph check (`fresh`, `after_reset`,
     `after_act`) verifying the controller holds no direct references to `ProcessBatch`,
     `SimState`, or `ExternalPlantSpec`, paired with an explicit `policy_provenance`
     record (`control_law_audit = "unverified"` unless audited independently), safe
     survival rate, and online step latency audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from scipy.integrate import solve_ivp

import hflash
from aio.m2_env import UNIVERSAL_M2_MIXTURE
from aio.m2_net import AIOM2Controller, load_aio_m2_policy
from aio.m3_net import AIOM3Controller, load_aio_m3_policy
from aio.m4.arena import (
    M4_DEV_SEED_BASE,
    M4_EVAL_SEED_BASE,
    M4_TRAIN_SEED_MAX,
    M4_TRAIN_SEED_MIN,
)
from aio.m4.core import load_m4_actor, model_name as m4_model_name
from aio.m4.hflash_controller import AIOM4PublicController
from aio.nodiff_env import (
    DEV_VAL_SEED_RANGE,
    EVAL_SEED_RANGES,
    TRAIN_SEED_MAX as _LEGACY_TRAIN_SEED_MAX,
    TRAIN_SEED_MIN as _LEGACY_TRAIN_SEED_MIN,
)
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.control.baselines import Hold, StaticMPC
from hflash.core.types import ProcessBatch, SimState
from hflash.plants.prior import Menu
from hflash.protocol.obs import Obs, PublicSpec, make_spec


def canonical_tensor_sha256(state_dict: Mapping[str, torch.Tensor]) -> tuple[str, int, int]:
    """Compute container-independent canonical FP32 tensor SHA256 across sorted `state_dict` keys (#371).

    For each key in `sorted(state_dict.keys())`, hashes compact JSON `[key, list(shape)] + "\\n"`
    followed by C-order little-endian float32 bytes. Returns `(sha256_hex, n_tensors, n_params)`.
    """
    digest = hashlib.sha256()
    n_tensors = 0
    n_params = 0
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().to(torch.float32).contiguous()
        header = json.dumps([str(key), list(t.shape)], separators=(",", ":")) + "\n"
        digest.update(header.encode("utf-8"))
        digest.update(t.numpy().astype("<f4", copy=False).tobytes(order="C"))
        n_tensors += 1
        n_params += int(t.numel())
    return digest.hexdigest(), n_tensors, n_params


# ==============================================================================
# 0. Strict Audit Seed Isolation Guard
# ==============================================================================
# Active training band spans BOTH legacy M.1-M.3 [10M, 150M] and active M.4-M.7 [10M, 799_999_999].
TRAIN_SEED_MIN: int = min(_LEGACY_TRAIN_SEED_MIN, M4_TRAIN_SEED_MIN)
TRAIN_SEED_MAX: int = max(_LEGACY_TRAIN_SEED_MAX, M4_TRAIN_SEED_MAX)
BENCH_V2_SEED_RANGE: tuple[int, int] = (880_100, 880_999)
PURE_DEV_SEED_RANGE: tuple[int, int] = (900_000, 999_999)
M4_DEV_SEED_RANGE: tuple[int, int] = (M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE - 1)
M4_EVAL_SEED_RANGE: tuple[int, int] = (M4_EVAL_SEED_BASE, 1_049_999_999)
# Sealed blind audit derived seeds live strictly above ALL train, Bench v1/v2, Pure-DEV,
# M4_DEV_SEED_BASE [850M..949_999_999], and M4_EVAL_SEED_BASE [950M..1_049_999_999] bands.
BLIND_AUDIT_SEED_BASE: int = 1_100_000_000


def assert_fresh_audit_seed(audit_seed: int) -> int:
    """Reject any seed overlapping training, dev-validation, Pure-DEV, Bench v1/v2, or M4 dev/eval bands."""
    s = int(audit_seed)
    if s <= 0:
        raise ValueError(f"audit_seed must be a positive integer, got {s}")
    for lo, hi in EVAL_SEED_RANGES:
        if lo <= s <= hi:
            raise ValueError(f"audit_seed {s} collides with frozen AIOGym Bench seed band [{lo}, {hi}]")
    bv2_lo, bv2_hi = BENCH_V2_SEED_RANGE
    if bv2_lo <= s <= bv2_hi:
        raise ValueError(f"audit_seed {s} collides with frozen Bench v2 seed band [{bv2_lo}, {bv2_hi}]")
    dlo, dhi = DEV_VAL_SEED_RANGE
    if dlo <= s <= dhi:
        raise ValueError(f"audit_seed {s} collides with dev-val seed band [{dlo}, {dhi}]")
    pd_lo, pd_hi = PURE_DEV_SEED_RANGE
    if pd_lo <= s <= pd_hi:
        raise ValueError(f"audit_seed {s} collides with Pure-DEV seed band [{pd_lo}, {pd_hi}]")
    if TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX:
        raise ValueError(
            f"audit_seed {s} collides with active M.4-M.7 training seed band [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}]"
        )
    m4d_lo, m4d_hi = M4_DEV_SEED_RANGE
    if m4d_lo <= s <= m4d_hi:
        raise ValueError(f"audit_seed {s} collides with M4_DEV_SEED_BASE band [{m4d_lo}, {m4d_hi}]")
    m4e_lo, m4e_hi = M4_EVAL_SEED_RANGE
    if m4e_lo <= s <= m4e_hi:
        raise ValueError(f"audit_seed {s} collides with M4_EVAL_SEED_BASE band [{m4e_lo}, {m4e_hi}]")
    return s


def derive_blind_mimo_seed(audit_seed: int, idx: int, n_configs: int = 4) -> int:
    """Derive a guaranteed-fresh `blind-extreme-mimo` seed strictly in the disjoint high audit band (>= 1_100_000_000)."""
    seed_ok = assert_fresh_audit_seed(audit_seed)
    s_i = BLIND_AUDIT_SEED_BASE + int(seed_ok) * int(n_configs) + int(idx)
    return assert_fresh_audit_seed(s_i)


def derive_external_scipy_seed(audit_seed: int, plant_idx: int, episode_idx: int) -> int:
    """Derive a guaranteed-fresh `blind-external-scipy-ode` episode seed strictly in the disjoint high audit band."""
    seed_ok = assert_fresh_audit_seed(audit_seed)
    ep_seed = BLIND_AUDIT_SEED_BASE + int(seed_ok) * 101 + int(plant_idx) * 37 + int(episode_idx) * 13 + 7
    return assert_fresh_audit_seed(ep_seed)


# ==============================================================================
# 1. SciPy BDF simulations defined outside Hflash
# ==============================================================================
@dataclass
class ExternalPlantSpec:
    name: str
    ncv: int
    nmv: int
    nx: int
    dt: float
    x0: np.ndarray
    u0: np.ndarray
    y0: np.ndarray
    u_lo: np.ndarray
    u_hi: np.ndarray
    slew: np.ndarray
    band: np.ndarray
    trip_lo: np.ndarray
    trip_hi: np.ndarray
    pairing: np.ndarray       # [ncv, nmv]
    gain_sign: np.ndarray     # [nmv]
    rhs: Callable[[float, np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]
    measure: Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def _make_ext_cascade_exothermic_cstr() -> ExternalPlantSpec:
    """3-stage coupled non-isothermal CSTR train with Arrhenius kinetics, thermal recycle,
    and jacket cooling dynamics (4 CVs x 4 MVs, 6 nonlinear ODE states)."""
    u0 = np.array([0.50, 0.50, 0.50, 0.50], dtype=np.float64)
    # States: [c1, T1, c2, T2, c3, T3] in dimensionless deviation-friendly industrial units
    x0 = np.array([0.62, 0.45, 0.38, 0.52, 0.21, 0.48], dtype=np.float64)

    def _rate(c: float, T: float, k0: float, act: float) -> float:
        return k0 * max(c, 0.0) * math.exp(np.clip(act * (T - 0.5), -3.0, 3.0))

    def rhs(t: float, x: np.ndarray, u: np.ndarray, d: np.ndarray, foul: float) -> np.ndarray:
        c1, T1, c2, T2, c3, T3 = x
        # u: [feed_flow, jacket1, jacket2, recycle_split]
        F = 0.65 + 0.70 * u[0] + 0.18 * d[0]
        q1 = 0.40 + 0.95 * u[1]
        q2 = 0.40 + 0.95 * u[2]
        R = 0.15 + 0.45 * u[3]
        c_in = 1.00 + 0.22 * d[1]
        T_in = 0.32 + 0.14 * d[2]
        ua = max(0.45, 1.0 - 0.28 * foul)

        r1 = _rate(c1, T1, 0.55, 2.2)
        r2 = _rate(c2, T2, 0.62, 2.4)
        r3 = _rate(c3, T3, 0.50, 2.0)

        dc1 = F * (c_in - c1) + R * (c3 - c1) - r1
        dT1 = F * (T_in - T1) + R * (T3 - T1) + 0.58 * r1 - 0.65 * ua * q1 * (T1 - 0.15)
        dc2 = (F + R) * (c1 - c2) - r2
        dT2 = (F + R) * (T1 - T2) + 0.62 * r2 - 0.70 * ua * q2 * (T2 - 0.15)
        dc3 = (F + R) * (c2 - c3) - r3
        dT3 = (F + R) * (T2 - T3) + 0.45 * r3 - 0.35 * ua * (0.5 + 0.5 * q2) * (T3 - 0.18)
        return np.array([dc1, dT1, dc2, dT2, dc3, dT3], dtype=np.float64)

    def measure(x: np.ndarray, u: np.ndarray, foul: float) -> np.ndarray:
        # CVs: [outlet_conv (1 - c3), T1_reactor, T2_reactor, T3_outlet_temp]
        return np.array([1.0 - x[4], x[1], x[3], x[5]], dtype=np.float64)

    # Settle exact steady state at u0
    sol0 = solve_ivp(lambda t, x: rhs(t, x, u0, np.zeros(4), 0.0), (0.0, 40.0), x0, method="BDF", rtol=1e-7, atol=1e-9)
    if not sol0.success:
        raise RuntimeError(f"Initial settle failed for ext_cascade_exothermic_cstr: {sol0.message}")
    xs = sol0.y[:, -1].copy()
    ys = measure(xs, u0, 0.0)
    return ExternalPlantSpec(
        name="ext_cascade_exothermic_cstr",
        ncv=4,
        nmv=4,
        nx=6,
        dt=0.35,
        x0=xs,
        u0=u0,
        y0=ys,
        u_lo=np.zeros(4),
        u_hi=np.ones(4),
        slew=np.full(4, 0.10),
        band=np.array([0.04, 0.04, 0.04, 0.04]),
        trip_lo=ys - np.array([0.55, 0.45, 0.45, 0.45]),
        trip_hi=ys + np.array([0.55, 0.55, 0.55, 0.55]),
        pairing=np.eye(4, dtype=np.float64),
        gain_sign=np.array([-1.0, -1.0, -1.0, 1.0], dtype=np.float64),
        rhs=rhs,
        measure=measure,
    )


def _make_ext_coupled_steam_header() -> ExternalPlantSpec:
    """Coupled drum-boiler + HP/MP steam header with nonlinear shrink-and-swell (RHP
    inverse response) and turbine extraction load shocks (4 CVs x 4 MVs, 6 ODE states)."""
    u0 = np.array([0.50, 0.50, 0.50, 0.50], dtype=np.float64)
    # States: [P_hp, P_mp, L_drum, x_swell, T_sh, q_fuel_lag]
    x0 = np.array([1.0, 0.55, 0.50, 0.0, 0.60, 0.50], dtype=np.float64)

    def rhs(t: float, x: np.ndarray, u: np.ndarray, d: np.ndarray, foul: float) -> np.ndarray:
        P_hp, P_mp, L_d, x_sw, T_sh, qf = x
        # u: [fuel, feedwater, letdown_valve, attemperator_spray]
        u_fuel, u_fw, u_ld, u_sp = u
        dem_hp = 0.42 + 0.16 * d[0]
        dem_mp = 0.36 + 0.18 * d[1]
        eff = max(0.55, 1.0 - 0.22 * foul)

        dqf = (u_fuel - qf) / 1.4
        evap = 0.95 * eff * (0.25 + 0.95 * qf)
        f_ld = (0.25 + 0.85 * u_ld) * math.sqrt(max(P_hp - P_mp, 0.02))
        dP_hp = 0.65 * (evap - f_ld - dem_hp * math.sqrt(max(P_hp, 0.05)))
        dP_mp = 0.85 * (f_ld - dem_mp * math.sqrt(max(P_mp, 0.05)) - 0.15 * (P_mp - 0.55))
        # Integrating drum level with weak natural head self-regulation + RHP swell state
        dL_d = 0.45 * (0.85 * u_fw - 0.72 * evap) - 0.03 * (L_d - 0.50)
        # Shrink-and-swell inverse response: cold feedwater shrinks steam bubbles transiently!
        dx_sw = (-x_sw + 0.38 * (qf - 0.50) - 0.48 * (u_fw - 0.50)) / 1.8
        dT_sh = 0.55 * (0.35 + 0.85 * qf - 0.58 * u_sp - 0.80 * T_sh + 0.10 * d[2])
        return np.array([dP_hp, dP_mp, dL_d, dx_sw, dT_sh, dqf], dtype=np.float64)

    def measure(x: np.ndarray, u: np.ndarray, foul: float) -> np.ndarray:
        P_hp, P_mp, L_d, x_sw, T_sh, _ = x
        # Apparent drum level includes transient RHP swell!
        return np.array([P_hp, P_mp, L_d + 0.42 * x_sw, T_sh], dtype=np.float64)

    sol0 = solve_ivp(lambda t, x: rhs(t, x, u0, np.zeros(4), 0.0), (0.0, 80.0), x0, method="BDF", rtol=1e-7, atol=1e-9)
    if not sol0.success:
        raise RuntimeError(f"Initial settle failed for ext_coupled_steam_header: {sol0.message}")
    xs = sol0.y[:, -1].copy()
    ys = measure(xs, u0, 0.0)
    return ExternalPlantSpec(
        name="ext_coupled_steam_header",
        ncv=4,
        nmv=4,
        nx=6,
        dt=0.40,
        x0=xs,
        u0=u0,
        y0=ys,
        u_lo=np.zeros(4),
        u_hi=np.ones(4),
        slew=np.full(4, 0.09),
        band=np.array([0.04, 0.04, 0.04, 0.04]),
        trip_lo=ys - np.array([0.50, 0.40, 0.50, 0.45]),
        trip_hi=ys + np.array([0.65, 0.55, 0.50, 0.55]),
        pairing=np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        gain_sign=np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64),
        rhs=rhs,
        measure=measure,
    )


def _make_ext_fouling_multi_evap() -> ExternalPlantSpec:
    """2-effect countercurrent evaporator with progressive heat-transfer fouling decay,
    boiling-point elevation nonlinearity, and feed composition surges (3 CVs x 3 MVs, 5 states)."""
    u0 = np.array([0.50, 0.50, 0.50], dtype=np.float64)
    # States: [L1, x1, L2, x2, P2]
    x0 = np.array([0.50, 0.35, 0.50, 0.62, 0.48], dtype=np.float64)

    def rhs(t: float, x: np.ndarray, u: np.ndarray, d: np.ndarray, foul: float) -> np.ndarray:
        L1, x1, L2, x2, P2 = x
        # u: [steam_valve, inter_effect_valve, condenser_cooling]
        u_stm, u_int, u_cnd = u
        F_in = 0.55 + 0.14 * d[0]
        x_in = 0.22 + 0.08 * d[1]
        ua = max(0.42, math.exp(-0.48 * foul))

        # Boiling-point elevation reduces effective delta-T nonlinearly with concentration
        v1 = 0.36 * ua * (0.35 + 1.10 * u_stm) / (1.0 + 0.55 * max(x1, 0.0))
        f12 = (0.28 + 0.60 * u_int) * math.sqrt(max(L1, 0.05))
        v2 = 0.34 * ua * (0.20 + 0.90 * v1 + 0.45 * (1.0 - P2)) / (1.0 + 0.60 * max(x2, 0.0))
        f_out = 0.32 * math.sqrt(max(L2, 0.05))

        dL1 = 0.55 * (F_in - f12 - v1) - 0.04 * (L1 - 0.50)
        dx1 = 0.70 * (F_in * x_in - f12 * x1) / max(L1, 0.15)
        dL2 = 0.55 * (f12 - f_out - v2) - 0.04 * (L2 - 0.50)
        dx2 = 0.70 * (f12 * x1 - f_out * x2) / max(L2, 0.15)
        dP2 = 0.80 * (v2 - (0.24 + 0.55 * u_cnd) * math.sqrt(max(P2, 0.05)) + 0.08 * d[2])
        return np.array([dL1, dx1, dL2, dx2, dP2], dtype=np.float64)

    def measure(x: np.ndarray, u: np.ndarray, foul: float) -> np.ndarray:
        # CVs: [product_conc x2, effect1_level L1, effect2_pressure P2]
        return np.array([x[3], x[0], x[4]], dtype=np.float64)

    sol0 = solve_ivp(lambda t, x: rhs(t, x, u0, np.zeros(4), 0.0), (0.0, 90.0), x0, method="BDF", rtol=1e-7, atol=1e-9)
    if not sol0.success:
        raise RuntimeError(f"Initial settle failed for ext_fouling_multi_evap: {sol0.message}")
    xs = sol0.y[:, -1].copy()
    ys = measure(xs, u0, 0.0)
    return ExternalPlantSpec(
        name="ext_fouling_multi_evap",
        ncv=3,
        nmv=3,
        nx=5,
        dt=0.45,
        x0=xs,
        u0=u0,
        y0=ys,
        u_lo=np.zeros(3),
        u_hi=np.ones(3),
        slew=np.full(3, 0.10),
        band=np.array([0.035, 0.045, 0.04]),
        trip_lo=ys - np.array([0.45, 0.42, 0.40]),
        trip_hi=ys + np.array([0.55, 0.45, 0.55]),
        pairing=np.eye(3, dtype=np.float64),
        gain_sign=np.array([1.0, -1.0, -1.0], dtype=np.float64),
        rhs=rhs,
        measure=measure,
    )


def _check_sim_isolation(obj: Any, visited: Optional[set[int]] = None) -> Optional[str]:
    """Verify `obj` holds no direct references to `ProcessBatch`, `SimState`, or `ExternalPlantSpec`.

    Preserves `hflash.bench.audit._contains_forbidden_ref` while additionally covering
    `ExternalPlantSpec` and slotted attributes (`__slots__`). Note: this checks simulator
    object isolation only and does NOT certify whether a control law is neural or formula-free.
    """
    hit = _contains_forbidden_ref(obj)
    if hit is not None:
        return hit
    if visited is None:
        visited = set()
    oid = id(obj)
    if oid in visited:
        return None
    visited.add(oid)
    if isinstance(obj, (ProcessBatch, SimState, ExternalPlantSpec)):
        return type(obj).__name__
    if isinstance(obj, (torch.Tensor, np.ndarray, int, float, str, bytes, bool, type(None))):
        return None
    if isinstance(obj, dict):
        for v in obj.values():
            sub = _check_sim_isolation(v, visited)
            if sub is not None:
                return sub
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            sub = _check_sim_isolation(v, visited)
            if sub is not None:
                return sub
    else:
        if hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                sub = _check_sim_isolation(v, visited)
                if sub is not None:
                    return sub
        for cls in type(obj).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                try:
                    v = getattr(obj, slot)
                except AttributeError:
                    continue
                sub = _check_sim_isolation(v, visited)
                if sub is not None:
                    return sub
    return None


class _IsolationTracker:
    """Records simulator object isolation checks across controller lifecycle stages."""

    STAGES = ("fresh", "after_reset", "after_act")

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.stage_hits: dict[str, Optional[str]] = {s: None for s in self.STAGES}
        self.stage_checked: dict[str, bool] = {s: False for s in self.STAGES}

    def check(self, stage: str, ctl: Any) -> Optional[str]:
        if not self.enabled:
            return None
        if stage not in self.stage_hits:
            raise ValueError(f"Unknown isolation stage {stage!r}")
        self.stage_checked[stage] = True
        hit = _check_sim_isolation(ctl)
        if hit is not None and self.stage_hits[stage] is None:
            self.stage_hits[stage] = hit
        return hit

    def first_violation(self) -> Optional[str]:
        if not self.enabled:
            return None
        for stage in self.STAGES:
            hit = self.stage_hits[stage]
            if hit is not None:
                return f"{stage}:{hit}"
        return None

    def summary(self) -> dict[str, Any]:
        if not self.enabled:
            return {
                "no_sim_internal_ref": None,
                "forbidden_ref": None,
                "forbidden_types": ["ProcessBatch", "SimState", "ExternalPlantSpec"],
                "checked_stages": [],
                "stage_results": {s: {"checked": False, "passed": None, "forbidden_ref": None} for s in self.STAGES},
                "scope": (
                    "Object-graph reference check verifying the controller does not hold direct "
                    "references to ProcessBatch, SimState, or ExternalPlantSpec at construction, "
                    "after reset, or after stepping. Does NOT verify whether the control law is "
                    "neural, hand-written, or formula-free."
                ),
            }
        first_bad = self.first_violation()
        checked = [s for s in self.STAGES if self.stage_checked[s]]
        all_checked = len(checked) == len(self.STAGES)
        passed = bool(all_checked and first_bad is None)
        return {
            "no_sim_internal_ref": passed,
            "forbidden_ref": first_bad,
            "forbidden_types": ["ProcessBatch", "SimState", "ExternalPlantSpec"],
            "checked_stages": checked,
            "stage_results": {
                s: {
                    "checked": self.stage_checked[s],
                    "passed": (self.stage_hits[s] is None) if self.stage_checked[s] else None,
                    "forbidden_ref": self.stage_hits[s],
                }
                for s in self.STAGES
            },
            "scope": (
                "Object-graph reference check verifying the controller does not hold direct "
                "references to ProcessBatch, SimState, or ExternalPlantSpec at construction, "
                "after reset, or after stepping. Does NOT verify whether the control law is "
                "neural, hand-written, or formula-free."
            ),
        }


class _IsolationProbeProxy:
    """Transparent PublicController proxy that audits simulator isolation after reset and stepping."""

    def __init__(self, ctl: Any, tracker: _IsolationTracker) -> None:
        self._ctl = ctl
        self._tracker = tracker
        self._step_calls = 0
        self.PRIVILEGED = getattr(ctl, "PRIVILEGED", False)

    def reset(self, spec: PublicSpec) -> None:
        self._step_calls = 0
        self._ctl.reset(spec)
        self._tracker.check("after_reset", self._ctl)

    def act(self, obs: Obs) -> Any:
        out = self._ctl.act(obs)
        if self._step_calls == 0:
            self._tracker.check("after_act", self._ctl)
        self._step_calls += 1
        return out

    def resume(self, spec: PublicSpec) -> None:
        if hasattr(self._ctl, "resume"):
            self._ctl.resume(spec)
            self._tracker.check("after_reset", self._ctl)

    def restart(self, mask: torch.Tensor) -> None:
        if hasattr(self._ctl, "restart"):
            self._ctl.restart(mask)
            self._tracker.check("after_reset", self._ctl)


def _integrate_open_loop_trajectory(
    spec: ExternalPlantSpec,
    u: np.ndarray,
    horizon: int,
    *,
    method: str = "BDF",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> np.ndarray:
    """Integrate open-loop response from `(spec.x0, u, d=0, foul=0)` for `horizon` steps."""
    x = spec.x0.copy()
    d_zero = np.zeros(4, dtype=np.float64)
    ys = np.empty((horizon, spec.ncv), dtype=np.float64)
    for h in range(horizon):
        sol = solve_ivp(
            lambda t, xv: spec.rhs(t, xv, u, d_zero, 0.0),
            (0.0, spec.dt),
            x,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if (not sol.success) or (sol.y.size == 0) or (not np.all(np.isfinite(sol.y[:, -1]))):
            raise RuntimeError(
                f"StaticLinearMPC calibration ODE solver failed on {spec.name} at step {h}: "
                f"success={sol.success}, message={sol.message!r}"
            )
        x = sol.y[:, -1]
        y_h = spec.measure(x, u, 0.0)
        if not np.all(np.isfinite(y_h)):
            raise RuntimeError(f"Non-finite measurement during calibration on {spec.name} at step {h}")
        ys[h] = y_h
    return ys


def _build_static_linear_mpc_step_matrix(
    spec: ExternalPlantSpec,
    horizon: int = 24,
    *,
    eps: float = 1e-3,
    central_diff: bool = True,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> np.ndarray:
    """Compute finite-difference step-response matrix S [horizon, ncv, nmv] around `(x0, u0)`.

    Advances unperturbed and perturbed trajectories from the identical initial state `spec.x0`
    and takes same-time differences at step `h`, eliminating nominal-drift contamination when
    `spec.x0` is not an exact steady state (issue #364). Uses central differences when
    `u0[j] ± eps` stays within `[u_lo[j], u_hi[j]]`, falling back to same-time one-sided
    differences against the nominal trajectory at actuator bounds.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if (not np.isfinite(eps)) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    y_nom = _integrate_open_loop_trajectory(spec, spec.u0, horizon, rtol=rtol, atol=atol)
    S = np.zeros((horizon, spec.ncv, spec.nmv), dtype=np.float64)
    for j in range(spec.nmv):
        can_plus = float(spec.u0[j] + eps) <= float(spec.u_hi[j]) + 1e-12
        can_minus = float(spec.u0[j] - eps) >= float(spec.u_lo[j]) - 1e-12
        if central_diff and can_plus and can_minus:
            u_p = spec.u0.copy()
            u_p[j] += eps
            u_m = spec.u0.copy()
            u_m[j] -= eps
            y_p = _integrate_open_loop_trajectory(spec, u_p, horizon, rtol=rtol, atol=atol)
            y_m = _integrate_open_loop_trajectory(spec, u_m, horizon, rtol=rtol, atol=atol)
            S[:, :, j] = (y_p - y_m) / (2.0 * eps)
        elif can_plus:
            u_p = spec.u0.copy()
            u_p[j] += eps
            y_p = _integrate_open_loop_trajectory(spec, u_p, horizon, rtol=rtol, atol=atol)
            S[:, :, j] = (y_p - y_nom) / eps
        elif can_minus:
            u_m = spec.u0.copy()
            u_m[j] -= eps
            y_m = _integrate_open_loop_trajectory(spec, u_m, horizon, rtol=rtol, atol=atol)
            S[:, :, j] = (y_nom - y_m) / eps
        else:
            raise ValueError(
                f"Perturbation eps={eps} exceeds actuator bounds [{spec.u_lo[j]}, {spec.u_hi[j]}] "
                f"for MV {j} on {spec.name}"
            )
    if not np.all(np.isfinite(S)):
        raise RuntimeError(f"Non-finite StaticLinearMPC step-response matrix on {spec.name}")
    return S


class _ExternalStaticLinearMPC:
    """Simple offset-free receding-horizon DMC (`静态模型MPC`) calibrated ONLY at nominal t=0.

    Free-response prediction uses constant-plateau tail extrapolation `S[min(h + k, N - 1)] - S[k - 1]`
    across the full identified step-response length `N` (issue #368), and separates move proposal
    (`propose_du`) from applied-command accounting (`record_applied_du`) so position-saturated
    commands never contaminate `du_hist` with unapplied moves.
    """

    def __init__(
        self,
        spec: ExternalPlantSpec,
        horizon: int = 24,
        ctrl_h: int = 6,
        move_w: float = 0.8,
        step_horizon: Optional[int] = None,
    ) -> None:
        self.spec = spec
        self.H = int(horizon)
        self.M = int(ctrl_h)
        self.N = int(step_horizon) if step_horizon is not None else self.H
        if self.H <= 0 or self.M <= 0 or self.N < self.H:
            raise ValueError(f"Require 0 < H <= N and M > 0, got H={self.H}, N={self.N}, M={self.M}")
        self.S = _build_static_linear_mpc_step_matrix(spec, horizon=self.N)
        # Build Toeplitz dynamic matrix A [(H*ncv), (M*nmv)]
        ncv, nmv = spec.ncv, spec.nmv
        A = np.zeros((self.H * ncv, self.M * nmv), dtype=np.float64)
        for h in range(self.H):
            for m in range(min(h + 1, self.M)):
                A[h * ncv : (h + 1) * ncv, m * nmv : (m + 1) * nmv] = self.S[h - m] / spec.band[:, None]
        G = A.T @ A + (move_w ** 2) * np.eye(self.M * nmv)
        self.K_gain = np.linalg.solve(G, A.T)[:nmv, :]  # [nmv, H*ncv]
        # Precompute free-response past-move increment tensor F_past [H, ncv, N-1, nmv]
        # for past lags k = 1 .. N-1 using constant-tail extrapolation S[min(h+k, N-1)] - S[k-1].
        self.F_past = np.zeros((self.H, ncv, max(self.N - 1, 0), nmv), dtype=np.float64)
        for h in range(self.H):
            for k in range(1, self.N):
                self.F_past[h, :, k - 1, :] = self.S[min(h + k, self.N - 1)] - self.S[k - 1]
        self.du_hist = np.zeros((self.N, nmv), dtype=np.float64)

    def reset(self) -> None:
        self.du_hist.fill(0.0)

    def free_response(self, y_meas: np.ndarray) -> np.ndarray:
        """Predict H-step free response with constant output disturbance bias and full tail."""
        y_free = np.repeat(np.asarray(y_meas, dtype=np.float64)[None, :], self.H, axis=0)
        if self.N > 1:
            y_free = y_free + np.einsum("hckm,km->hc", self.F_past, self.du_hist[: self.N - 1])
        return y_free

    def propose_du(self, y_meas: np.ndarray, sp: np.ndarray) -> np.ndarray:
        """Compute slew-limited incremental move proposal without mutating `du_hist`."""
        y_free = self.free_response(y_meas)
        err = ((np.asarray(sp, dtype=np.float64)[None, :] - y_free) / self.spec.band[None, :]).reshape(-1)
        du = self.K_gain @ err
        return np.clip(du, -self.spec.slew, self.spec.slew)

    def record_applied_du(self, du_applied: np.ndarray) -> None:
        """Record the actually issued (post-position-clip) command increment into `du_hist`."""
        self.du_hist[1:] = self.du_hist[:-1]
        self.du_hist[0] = np.asarray(du_applied, dtype=np.float64)

    def act_du(
        self,
        y_meas: np.ndarray,
        sp: np.ndarray,
        *,
        u_cmd: Optional[np.ndarray] = None,
        record: bool = True,
    ) -> np.ndarray:
        """Propose a move, optionally clip against actuator position bounds, and record applied `du`."""
        du = self.propose_du(y_meas, sp)
        if u_cmd is not None and hasattr(self.spec, "u_lo") and hasattr(self.spec, "u_hi"):
            u_c = np.asarray(u_cmd, dtype=np.float64)
            du_applied = np.clip(u_c + du, self.spec.u_lo, self.spec.u_hi) - u_c
        else:
            du_applied = du
        if record:
            self.record_applied_du(du_applied)
        return du_applied


def _make_external_obs(
    spec: ExternalPlantSpec,
    *,
    y_meas: np.ndarray,
    y_prev: np.ndarray,
    sp: np.ndarray,
    sp_prev: np.ndarray,
    u_cmd: np.ndarray,
    u_prev: np.ndarray,
    known: np.ndarray,
    age: np.ndarray,
    row_perm: np.ndarray,
    mv_perm: np.ndarray,
    unpaired: bool,
) -> Obs:
    ncv, nmv = spec.ncv, spec.nmv
    band = spec.band
    u_span = np.maximum(spec.u_hi - spec.u_lo, 1e-6)
    cv_val = np.where(known > 0.5, (y_meas - sp) / band, 0.0)
    cv_prv = np.where(known > 0.5, (y_prev - sp) / band, 0.0)
    cv_ptg = (sp_prev - sp) / band
    mv_pos = 2.0 * (u_cmd - spec.u_lo) / u_span - 1.0
    mv_prv = 2.0 * (u_prev - spec.u_lo) / u_span - 1.0
    mv_slw = 2.0 * np.minimum(spec.slew, u_span) / u_span

    pair = spec.pairing[np.ix_(row_perm, mv_perm)].copy()
    gsgn = spec.gain_sign[mv_perm].copy()
    if unpaired:
        pair.fill(0.0)
        gsgn.fill(0.0)

    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float32)[None]

    return {
        "cv_value": _t(cv_val[row_perm]),
        "cv_prev": _t(cv_prv[row_perm]),
        "cv_target": _t(np.zeros(ncv, dtype=np.float32)),
        "cv_prev_target": _t(cv_ptg[row_perm]),
        "cv_lo": _t(np.full(ncv, -10.0, dtype=np.float32)),
        "cv_hi": _t(np.full(ncv, 10.0, dtype=np.float32)),
        "cv_band": _t(np.ones(ncv, dtype=np.float32)),
        "cv_tol": _t(np.ones(ncv, dtype=np.float32)),
        "cv_mask": _t(np.ones(ncv, dtype=np.float32)),
        "cv_is_tracked": _t(np.ones(ncv, dtype=np.float32)),
        "cv_is_zone": _t(np.zeros(ncv, dtype=np.float32)),
        "cv_is_dv": _t(np.zeros(ncv, dtype=np.float32)),
        "cv_known": _t(known[row_perm]),
        "cv_age": _t(age[row_perm]),
        "cv_priority": _t(np.ones(ncv, dtype=np.float32)),
        "mv_pos": _t(mv_pos[mv_perm]),
        "mv_prev_pos": _t(mv_prv[mv_perm]),
        "mv_lo": _t(np.full(nmv, -1.0, dtype=np.float32)),
        "mv_hi": _t(np.full(nmv, 1.0, dtype=np.float32)),
        "mv_slew": _t(mv_slw[mv_perm]),
        "mv_mask": _t(np.ones(nmv, dtype=np.float32)),
        "pairing": _t(pair),
        "gain_sign": _t(gsgn),
        "dt": torch.tensor([spec.dt], dtype=torch.float32),
    }


def _run_external_episode(
    spec: ExternalPlantSpec,
    controller_kind: str,
    *,
    ctl: Any,
    mpc_ref: Optional[_ExternalStaticLinearMPC],
    rng_seed: int,
    steps: int,
    unpaired: bool,
    isolation_tracker: Optional[_IsolationTracker] = None,
) -> dict[str, Any]:
    """Run one closed-loop episode inside the independent SciPy BDF stiff-ODE simulator
    with actuator backlash/stiction, valve lag, fouling drift, and sensor glitches."""
    rng = np.random.default_rng(rng_seed)
    ncv, nmv = spec.ncv, spec.nmv
    row_perm = rng.permutation(ncv)
    mv_perm = rng.permutation(nmv)
    inv_mv_perm = np.argsort(mv_perm)

    # Pre-draw identical disturbance / setpoint / noise / sensor-freeze / wear schedules
    d_seq = np.zeros((steps, 4), dtype=np.float64)
    sp_seq = np.repeat(spec.y0[None, :], steps, axis=0)
    d_cur = np.zeros(4, dtype=np.float64)
    sp_cur = spec.y0.copy()
    for k in range(steps):
        if k > 0 and k % max(20, steps // 6) == 0:
            d_cur = np.clip(d_cur + rng.uniform(-0.35, 0.35, size=4), -0.65, 0.65)
            sp_step = rng.uniform(-2.2, 2.2, size=ncv) * spec.band
            sp_cur = np.clip(spec.y0 + sp_step, spec.trip_lo + 2.5 * spec.band, spec.trip_hi - 2.5 * spec.band)
        d_seq[k] = d_cur + 0.08 * np.sin(2.0 * math.pi * k / max(24.0, steps / 3.0))
        sp_seq[k] = sp_cur

    noise_seq = rng.normal(0.0, 0.12, size=(steps, ncv)) * spec.band[None, :]
    quant_step = 0.06 * spec.band
    # Realistic actuator imperfections: backlash deadband + stiction + valve lag + gain wear
    backlash = rng.uniform(0.008, 0.025, size=nmv)
    valve_alpha = rng.uniform(0.55, 0.90, size=nmv)
    valve_gain_drift = rng.uniform(0.75, 1.30, size=nmv)
    # Occasional sensor freeze window on one random CV
    freeze_cv = int(rng.integers(0, ncv))
    freeze_t0 = int(steps * 0.45)
    freeze_t1 = min(steps, freeze_t0 + max(4, steps // 14))

    x = spec.x0.copy()
    u_cmd = spec.u0.copy()
    u_prev = spec.u0.copy()
    u_valve = spec.u0.copy()
    u_stick = spec.u0.copy()
    y_true = spec.y0.copy()
    y_meas = spec.y0.copy()
    y_prev = spec.y0.copy()
    sp_prev = spec.y0.copy()
    known = np.ones(ncv, dtype=np.float64)
    age = np.zeros(ncv, dtype=np.float64)

    if controller_kind == "model":
        if isolation_tracker is not None:
            isolation_tracker.check("fresh", ctl)
        pub_spec = make_spec(ncv, nmv, dt=spec.dt, paired=not unpaired)
        ctl.reset(pub_spec)
        if isolation_tracker is not None:
            isolation_tracker.check("after_reset", ctl)
    elif controller_kind == "mpc" and mpc_ref is not None:
        mpc_ref.reset()

    loss_sum = 0.0
    tv_sum = 0.0
    pos_sat_steps = 0
    max_abs_action = 0.0
    first_any_nonzero_step: Optional[int] = None
    first_nonzero_action_step: Optional[int] = None
    tripped = False
    first_trip_step: Optional[int] = None
    trip_reason: Optional[str] = None
    lat_ms: list[float] = []
    FAIL_LOSS = 250.0
    model_acted = False

    def _latch_trip(step_idx: int, reason: str) -> None:
        nonlocal tripped, first_trip_step, trip_reason
        if not tripped:
            tripped = True
            first_trip_step = int(step_idx)
            trip_reason = reason

    for k in range(steps):
        sp_k = sp_seq[k]
        foul_k = float(k) / float(max(1, steps - 1))
        if not tripped:
            # Sensor measurement with quantization + noise + transient freeze
            y_raw = y_true + noise_seq[k]
            y_q = np.round(y_raw / quant_step) * quant_step
            if freeze_t0 <= k < freeze_t1:
                y_meas_next = y_q.copy()
                y_meas_next[freeze_cv] = y_meas[freeze_cv]
                known_k = np.ones(ncv, dtype=np.float64)
                known_k[freeze_cv] = 0.0
                age[freeze_cv] += 1.0
            else:
                y_meas_next = y_q
                known_k = np.ones(ncv, dtype=np.float64)
                age.fill(0.0)
            y_prev = y_meas.copy()
            y_meas = y_meas_next
            known = known_k

            t_a0 = time.perf_counter()
            if controller_kind == "hold":
                du = np.zeros(nmv, dtype=np.float64)
            elif controller_kind == "mpc" and mpc_ref is not None:
                du = mpc_ref.propose_du(y_meas, sp_k) if hasattr(mpc_ref, "propose_du") else mpc_ref.act_du(y_meas, sp_k)
            else:
                obs = _make_external_obs(
                    spec,
                    y_meas=y_meas,
                    y_prev=y_prev,
                    sp=sp_k,
                    sp_prev=sp_prev,
                    u_cmd=u_cmd,
                    u_prev=u_prev,
                    known=known,
                    age=age,
                    row_perm=row_perm,
                    mv_perm=mv_perm,
                    unpaired=unpaired,
                )
                act_pub = ctl.act(obs)
                if (not model_acted) and isolation_tracker is not None:
                    isolation_tracker.check("after_act", ctl)
                model_acted = True
                act_np = (
                    act_pub.detach().cpu().numpy().reshape(-1)
                    if isinstance(act_pub, torch.Tensor)
                    else np.asarray(act_pub, dtype=np.float64).reshape(-1)
                )
                if act_np.size != nmv or not np.all(np.isfinite(act_np)):
                    _latch_trip(k, "invalid_action")
                    loss_sum += FAIL_LOSS
                    continue
                act_can = np.clip(act_np[inv_mv_perm], -1.0, 1.0)
                step_max_act = float(np.max(np.abs(act_can))) if act_can.size > 0 else 0.0
                if step_max_act > max_abs_action:
                    max_abs_action = step_max_act
                if first_any_nonzero_step is None and step_max_act > 0.0:
                    first_any_nonzero_step = int(k)
                if first_nonzero_action_step is None and step_max_act > 1e-6:
                    first_nonzero_action_step = int(k)
                du = act_can * spec.slew
            lat_ms.append((time.perf_counter() - t_a0) * 1000.0)

            u_prev = u_cmd.copy()
            u_unclipped = u_cmd + du
            u_cmd = np.clip(u_unclipped, spec.u_lo, spec.u_hi)
            du_applied = u_cmd - u_prev
            if np.any(np.abs(u_unclipped - u_cmd) > 1e-12):
                pos_sat_steps += 1
            if controller_kind == "mpc" and mpc_ref is not None and hasattr(mpc_ref, "record_applied_du"):
                mpc_ref.record_applied_du(du_applied)
            tv_sum += float(np.abs(du_applied).mean())

            # Actuator stiction/backlash + valve lag + installed gain wear
            move_mask = np.abs(u_cmd - u_stick) > backlash
            u_stick = np.where(move_mask, u_cmd, u_stick)
            u_valve = valve_alpha * u_valve + (1.0 - valve_alpha) * u_stick
            u_eff = np.clip(spec.u0 + valve_gain_drift * (u_valve - spec.u0), spec.u_lo, spec.u_hi)

            # Independent SciPy BDF stiff-ODE step!
            sol = solve_ivp(
                lambda t, xv: spec.rhs(t, xv, u_eff, d_seq[k], foul_k),
                (0.0, spec.dt),
                x,
                method="BDF",
                rtol=1e-4,
                atol=1e-6,
            )
            if not sol.success:
                _latch_trip(k, "ode_solver_fail")
            elif sol.y.size == 0 or not np.all(np.isfinite(sol.y[:, -1])):
                _latch_trip(k, "nonfinite_state")
            else:
                x = sol.y[:, -1]
                y_true = spec.measure(x, u_eff, foul_k)
                if not np.isfinite(y_true).all():
                    _latch_trip(k, "nonfinite_y")
                else:
                    lo_idx = np.flatnonzero(y_true < spec.trip_lo)
                    hi_idx = np.flatnonzero(y_true > spec.trip_hi)
                    if lo_idx.size > 0 and hi_idx.size > 0:
                        _latch_trip(k, f"trip_lo_hi(lo={lo_idx.tolist()},hi={hi_idx.tolist()})")
                    elif lo_idx.size > 0:
                        _latch_trip(k, f"trip_lo(cv={lo_idx.tolist()})")
                    elif hi_idx.size > 0:
                        _latch_trip(k, f"trip_hi(cv={hi_idx.tolist()})")

        if tripped:
            loss_sum += FAIL_LOSS
        else:
            err_n = (y_true - sp_k) / spec.band
            loss_sum += float(np.mean(err_n * err_n))
        sp_prev = sp_k.copy()

    if controller_kind == "model" and isolation_tracker is not None:
        isolation_tracker.check("after_act", ctl)

    return {
        "loss": float(loss_sum / float(steps)),
        "safe": 0.0 if tripped else 100.0,
        "tripped": bool(tripped),
        "first_trip_step": first_trip_step,
        "trip_reason": trip_reason,
        "pos_sat_steps": int(pos_sat_steps),
        "max_abs_action": float(max_abs_action),
        "first_any_nonzero_step": first_any_nonzero_step,
        "first_nonzero_action_step": first_nonzero_action_step,
        "tv": float(tv_sum / float(steps)),
        "lat_ms": float(np.mean(lat_ms)) if lat_ms else 0.0,
    }


def run_external_scipy_audit(
    make_controller: Callable[[], Any],
    *,
    audit_seed: int,
    steps: int = 240,
    episodes_per_plant: int = 2,
    mpc_step_horizon: Optional[int] = None,
    isolation_tracker: Optional[_IsolationTracker] = None,
) -> dict[str, Any]:
    """Run Track 1: Independent SciPy BDF stiff-ODE audit across 3 unseen nonlinear topologies."""
    assert_fresh_audit_seed(audit_seed)
    if steps <= 0 or episodes_per_plant <= 0:
        raise ValueError("SciPy steps and episodes_per_plant must be positive")
    plants = (
        _make_ext_cascade_exothermic_cstr(),
        _make_ext_coupled_steam_header(),
        _make_ext_fouling_multi_evap(),
    )
    per_plant: dict[str, Any] = {}
    all_valid_vs_mpc: list[float] = []
    all_vs_hold: list[float] = []
    all_safe: list[float] = []
    all_m_safe: list[float] = []
    all_h_safe: list[float] = []
    all_lat: list[float] = []
    total_episodes = 0
    total_mpc_worse_than_hold = 0
    total_mpc_ref_invalid = 0
    all_ep_records: list[dict[str, Any]] = []

    for pi, spec in enumerate(plants):
        mpc_ref = (
            _ExternalStaticLinearMPC(spec, step_horizon=mpc_step_horizon)
            if mpc_step_horizon is not None
            else _ExternalStaticLinearMPC(spec)
        )
        h_losses, m_losses, c_losses = [], [], []
        h_safes, m_safes, c_safes = [], [], []
        episode_seeds = []
        ep_records: list[dict[str, Any]] = []
        plant_valid_recs: list[float] = []
        plant_imps: list[float] = []
        c_tvs, c_lats = [], []
        for ei in range(episodes_per_plant):
            ep_seed = derive_external_scipy_seed(audit_seed, pi, ei)
            episode_seeds.append(ep_seed)
            unp = bool(ei % 2 == 1 and episodes_per_plant >= 2)
            r_h = _run_external_episode(spec, "hold", ctl=None, mpc_ref=None, rng_seed=ep_seed, steps=steps, unpaired=unp)
            r_m = _run_external_episode(spec, "mpc", ctl=None, mpc_ref=mpc_ref, rng_seed=ep_seed, steps=steps, unpaired=unp)
            ctl = make_controller()
            r_c = _run_external_episode(
                spec,
                "model",
                ctl=ctl,
                mpc_ref=None,
                rng_seed=ep_seed,
                steps=steps,
                unpaired=unp,
                isolation_tracker=isolation_tracker,
            )
            h_loss, m_loss, c_loss = r_h["loss"], r_m["loss"], r_c["loss"]
            h_losses.append(h_loss)
            m_losses.append(m_loss)
            c_losses.append(c_loss)
            h_safes.append(r_h["safe"])
            m_safes.append(r_m["safe"])
            c_safes.append(r_c["safe"])
            c_tvs.append(r_c["tv"])
            c_lats.append(r_c["lat_ms"])

            ref_gain = h_loss - m_loss
            ref_valid = bool(ref_gain > 1e-2)
            mpc_worse = bool(m_loss > h_loss)
            ep_imp = float(np.clip(100.0 * (h_loss - c_loss) / max(h_loss, 1e-2), -100.0, 100.0))
            if ref_valid:
                ep_rec: Optional[float] = float(np.clip(100.0 * (h_loss - c_loss) / ref_gain, -100.0, 150.0))
                plant_valid_recs.append(ep_rec)
                all_valid_vs_mpc.append(ep_rec)
            else:
                ep_rec = None
                total_mpc_ref_invalid += 1
            if mpc_worse:
                total_mpc_worse_than_hold += 1
            total_episodes += 1
            plant_imps.append(ep_imp)
            all_vs_hold.append(ep_imp)

            zero_dir_ev = bool(unp and np.allclose(spec.u0, 0.5 * (spec.u_lo + spec.u_hi), atol=1e-12))
            ep_rec_obj = {
                "episode_seed": ep_seed,
                "unpaired": unp,
                "zero_directional_evidence": zero_dir_ev,
                "hold": {
                    "loss": round(h_loss, 3),
                    "safe": r_h["safe"],
                    "first_trip_step": r_h["first_trip_step"],
                    "trip_reason": r_h["trip_reason"],
                },
                "static_mpc": {
                    "loss": round(m_loss, 3),
                    "safe": r_m["safe"],
                    "pos_sat_steps": r_m["pos_sat_steps"],
                    "first_trip_step": r_m["first_trip_step"],
                    "trip_reason": r_m["trip_reason"],
                },
                "model": {
                    "loss": round(c_loss, 3),
                    "safe": r_c["safe"],
                    "pos_sat_steps": r_c["pos_sat_steps"],
                    "max_abs_action": round(r_c["max_abs_action"], 6),
                    "first_any_nonzero_step": r_c["first_any_nonzero_step"],
                    "first_nonzero_action_step": r_c["first_nonzero_action_step"],
                    "tv": round(r_c["tv"], 4),
                    "lat_ms": round(r_c["lat_ms"], 2),
                    "first_trip_step": r_c["first_trip_step"],
                    "trip_reason": r_c["trip_reason"],
                },
                "static_mpc_reference_valid": ref_valid,
                "static_mpc_worse_than_hold": mpc_worse,
                "recovery_vs_static_mpc": round(ep_rec, 2) if ep_rec is not None else None,
                "improvement_vs_hold_pct": round(ep_imp, 2),
            }
            ep_records.append(ep_rec_obj)
            all_ep_records.append(ep_rec_obj)

        h_arr, m_arr, c_arr = np.asarray(h_losses), np.asarray(m_losses), np.asarray(c_losses)
        plant_mpc_worse = sum(1 for e in ep_records if e["static_mpc_worse_than_hold"])
        plant_ref_invalid = sum(1 for e in ep_records if not e["static_mpc_reference_valid"])

        per_plant[spec.name] = {
            "episode_seeds": episode_seeds,
            "recovery_vs_static_mpc": round(float(np.mean(plant_valid_recs)), 2) if plant_valid_recs else None,
            "improvement_vs_hold_pct": round(float(np.mean(plant_imps)), 2),
            "model_loss": round(float(np.mean(c_arr)), 3),
            "static_mpc_loss": round(float(np.mean(m_arr)), 3),
            "hold_loss": round(float(np.mean(h_arr)), 3),
            "safe_pct": round(float(np.mean(c_safes)), 1),
            "static_mpc_safe_pct": round(float(np.mean(m_safes)), 1),
            "hold_safe_pct": round(float(np.mean(h_safes)), 1),
            "static_mpc_reference_valid_episodes": len(plant_valid_recs),
            "static_mpc_reference_invalid_episodes": plant_ref_invalid,
            "static_mpc_worse_than_hold_episodes": plant_mpc_worse,
            "static_mpc_pos_sat_episodes": sum(1 for e in ep_records if e["static_mpc"]["pos_sat_steps"] > 0),
            "static_mpc_pos_sat_steps": sum(int(e["static_mpc"]["pos_sat_steps"]) for e in ep_records),
            "mean_tv": round(float(np.mean(c_tvs)), 4),
            "lat_ms": round(float(np.mean(c_lats)), 2),
            "episodes": ep_records,
        }
        all_safe.extend(c_safes)
        all_m_safe.extend(m_safes)
        all_h_safe.extend(h_safes)
        all_lat.extend(c_lats)

    def _subset_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {
                "episodes": 0,
                "mean_recovery_vs_static_mpc": None,
                "mean_improvement_vs_hold_pct": None,
                "safe_pct": None,
            }
        v_recs = [float(e["recovery_vs_static_mpc"]) for e in subset if e["static_mpc_reference_valid"]]
        imps = [float(e["improvement_vs_hold_pct"]) for e in subset]
        safes = [float(e["model"]["safe"]) for e in subset]
        return {
            "episodes": len(subset),
            "mean_recovery_vs_static_mpc": round(float(np.mean(v_recs)), 2) if v_recs else None,
            "mean_improvement_vs_hold_pct": round(float(np.mean(imps)), 2),
            "safe_pct": round(float(np.mean(safes)), 1),
        }

    paired_eps = [e for e in all_ep_records if not e["unpaired"]]
    unpaired_eps = [e for e in all_ep_records if e["unpaired"]]
    zero_dir_eps = [e for e in all_ep_records if e["zero_directional_evidence"]]

    return {
        "calibration": {
            "method": "matched_nominal_central_diff",
            "horizon": 24,
            "step_horizon": int(mpc_step_horizon) if mpc_step_horizon is not None else 24,
            "eps": 1e-3,
            "rtol": 1e-8,
            "atol": 1e-10,
            "free_response_tail": "constant_plateau_full_N",
            "du_history_accounting": "applied_clipped_command",
        },
        "mean_recovery_vs_static_mpc": round(float(np.mean(all_valid_vs_mpc)), 2) if all_valid_vs_mpc else None,
        "mean_improvement_vs_hold_pct": round(float(np.mean(all_vs_hold)), 2),
        "safe_pct": round(float(np.mean(all_safe)), 1),
        "static_mpc_safe_pct": round(float(np.mean(all_m_safe)), 1),
        "hold_safe_pct": round(float(np.mean(all_h_safe)), 1),
        "static_mpc_reference_valid_episodes": len(all_valid_vs_mpc),
        "static_mpc_reference_invalid_episodes": total_mpc_ref_invalid,
        "static_mpc_worse_than_hold_episodes": total_mpc_worse_than_hold,
        "static_mpc_pos_sat_episodes": sum(p["static_mpc_pos_sat_episodes"] for p in per_plant.values()),
        "static_mpc_pos_sat_steps": sum(p["static_mpc_pos_sat_steps"] for p in per_plant.values()),
        "total_episodes": total_episodes,
        "paired_summary": _subset_summary(paired_eps),
        "unpaired_summary": _subset_summary(unpaired_eps),
        "zero_directional_evidence_summary": _subset_summary(zero_dir_eps),
        "mean_lat_ms": round(float(np.mean(all_lat)), 2),
        "plants": per_plant,
    }


# ==============================================================================
# 2. Track 2: Out-of-Range Extreme-Distribution MIMO Stress (Unseen Shapes!)
# ==============================================================================
@torch.no_grad()
def run_extreme_mimo_audit(
    make_controller: Callable[[], Any],
    device: torch.device,
    *,
    audit_seed: int,
    steps: int = 900,
    n_units: int = 12,
    isolation_tracker: Optional[_IsolationTracker] = None,
) -> dict[str, Any]:
    """Evaluate unseen rectangular MIMO sizes (`6x3`, `18x8`, `36x15`) under harsher-than-exam
    disturbances, heavy concurrent faults (0.65), endurance horizon, and blind pairing."""
    assert_fresh_audit_seed(audit_seed)
    if steps <= 0 or n_units < 2:
        raise ValueError("MIMO requires positive steps and at least two units")
    harsh_menu = Menu(
        rate=(1.45, 0.80, 1.45, 1.85, 0.70),
        pace=1.25,
        move=1.65,
        step=1.65,
        proc=1.60,
        wander=1.80,
        exc=0.35,
        heavy=1.70,
        shift=1.70,
    )
    configs = (
        ("extreme-6x3-told", (6, 3), False, 0),
        ("extreme-18x8-told", (18, 8), False, 1),
        ("extreme-36x15-told", (36, 15), False, 2),
        ("extreme-18x8-blind", (18, 8), True, 3),
    )
    tracks: dict[str, Any] = {}
    all_vs_mpc: list[float] = []
    all_safe: list[float] = []

    for name, dims, unp, idx in configs:
        # Derive strictly inside BLIND_AUDIT_SEED_BASE (>= 1_100_000_000), provably disjoint from
        # active M.4-M.7 training [10M..799_999_999], Bench v1/v2, Pure-DEV, M4_DEV_SEED_BASE, and M4_EVAL_SEED_BASE.
        s_i = derive_blind_mimo_seed(audit_seed, idx, len(configs))
        n_eff = max(2, n_units // 2) if dims[0] >= 36 else max(2, n_units)
        batch = hflash.build(
            n_eff,
            seed=s_i,
            dims=dims,
            mixture=UNIVERSAL_M2_MIXTURE,
            device=device,
            dtype=torch.float32,
            permute_slots=True,
            faults=0.65,
            stock_p=0.55,
            iz_p=0.55,
            menu=harsh_menu,
        )
        res_h = PublicRunner(unpaired=unp).run([batch], Hold(), steps=steps)
        res_m = PublicRunner(unpaired=False).run([batch], StaticMPC.from_batch(batch), steps=steps)
        ctl = make_controller()
        if isolation_tracker is not None:
            isolation_tracker.check("fresh", ctl)
            run_ctl: Any = _IsolationProbeProxy(ctl, isolation_tracker)
        else:
            run_ctl = ctl
        res_c = PublicRunner(unpaired=unp).run([batch], run_ctl, steps=steps)
        if isolation_tracker is not None:
            isolation_tracker.check("after_act", ctl)

        h_l = res_h.unit_losses.detach().cpu().numpy()
        m_l = res_m.unit_losses.detach().cpu().numpy()
        c_l = res_c.unit_losses.detach().cpu().numpy()
        m_anc = np.minimum(m_l, h_l)
        tau_f = max(0.5, compute_tau_floor(h_l, m_anc))
        _, rec_vs_mpc, _ = per_unit_recovery(c_l, h_l, m_anc, tau_floor=tau_f)
        rec_vs_mpc = np.clip(rec_vs_mpc, -100.0, 150.0)
        tracks[name] = {
            "batch_seed": s_i,
            "units": n_eff,
            "model_unpaired": unp,
            "static_mpc_unpaired": False,
            "score_vs_static_mpc": round(float(np.mean(rec_vs_mpc)), 2),
            "med_vs_static_mpc": round(float(np.median(rec_vs_mpc)), 2),
            "model_loss": round(float(c_l.mean()), 2),
            "static_mpc_loss": round(float(m_l.mean()), 2),
            "hold_loss": round(float(h_l.mean()), 2),
            "safe_pct": round(float(res_c.safe_pct), 1),
        }
        all_vs_mpc.append(float(np.mean(rec_vs_mpc)))
        all_safe.append(float(res_c.safe_pct))
        del batch, ctl, run_ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "mean_score_vs_static_mpc": round(float(np.mean(all_vs_mpc)), 2),
        "safe_pct": round(float(np.mean(all_safe)), 1),
        "tracks": tracks,
    }


# ==============================================================================
# 3. Full Release Audit Gate Entrypoint
# ==============================================================================
def run_blind_release_audit(
    make_controller: Callable[[], Any],
    *,
    model_name: str,
    audit_seed: int,
    device: torch.device,
    scipy_steps: int = 240,
    scipy_episodes: int = 2,
    mimo_steps: int = 900,
    mimo_units: int = 12,
    check_isolation: bool = True,
) -> dict[str, Any]:
    """Run the complete sealed external blind audit gate and return a structured report."""
    seed = assert_fresh_audit_seed(audit_seed)
    t0 = time.time()

    tracker = _IsolationTracker(enabled=check_isolation)
    ctl0 = make_controller()
    ctl_cls_name = f"{type(ctl0).__module__}.{type(ctl0).__qualname__}"
    if check_isolation:
        tracker.check("fresh", ctl0)
    del ctl0

    ext_res = run_external_scipy_audit(
        make_controller,
        audit_seed=seed,
        steps=scipy_steps,
        episodes_per_plant=scipy_episodes,
        isolation_tracker=tracker if check_isolation else None,
    )
    mimo_res = run_extreme_mimo_audit(
        make_controller,
        device=device,
        audit_seed=seed,
        steps=mimo_steps,
        n_units=mimo_units,
        isolation_tracker=tracker if check_isolation else None,
    )

    iso_summary = tracker.summary()
    passed_isolation = iso_summary["no_sim_internal_ref"]
    passed_safety = (ext_res["safe_pct"] >= 80.0) and (mimo_res["safe_pct"] >= 85.0)
    passed_control = (ext_res["mean_improvement_vs_hold_pct"] > 20.0) and (mimo_res["mean_score_vs_static_mpc"] > 0.0)
    if not check_isolation:
        verdict = "INCOMPLETE"
    elif not passed_isolation:
        verdict = "FAIL_ISOLATION"
    else:
        verdict = "PASS" if passed_safety and passed_control else "WARN_OR_FAIL"

    return {
        "audit_version": "blind-release-audit-v3",
        "configuration": {"scipy_steps": scipy_steps, "scipy_episodes": scipy_episodes,
                          "mimo_steps": mimo_steps, "mimo_units": mimo_units},
        "runtime": {
            "torch_version": torch.__version__,
            "device": str(device),
            "cpu_threads": int(torch.get_num_threads()),
            "interop_threads": int(torch.get_num_interop_threads()),
            "controller_class": ctl_cls_name,
        },
        "model": model_name,
        "audit_seed": seed,
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "simulator_isolation": iso_summary,
        "policy_provenance": {
            "control_law_audit": "unverified",
            "note": (
                "run_blind_release_audit() checks simulator-object isolation only; it does not "
                "audit source code, weights, or replay equivalence to certify a pure-neural "
                "or formula-free control law."
            ),
        },
        "blind_external_scipy_ode": ext_res,
        "blind_extreme_mimo": mimo_res,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sealed Pre-Release External Blind Audit Gate (NOT for training/tuning!)")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to candidate pure-neural checkpoint (best.pt).")
    ap.add_argument("--arch", type=str, default="m2", choices=["m2", "m3", "m4"])
    ap.add_argument("--audit-seed", type=int, required=True, help="Fresh caller-chosen seed disjoint from train/dev/bench bands.")
    ap.add_argument("--out", type=str, required=True, help="Output path for the JSON audit report.")
    ap.add_argument("--scipy-steps", type=int, default=240)
    ap.add_argument("--scipy-episodes", type=int, default=2)
    ap.add_argument("--mimo-steps", type=int, default=900)
    ap.add_argument("--mimo-units", type=int, default=12)
    ap.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)

    assert_fresh_audit_seed(args.audit_seed)
    if min(args.scipy_steps, args.scipy_episodes, args.mimo_steps) <= 0 or args.mimo_units < 2:
        ap.error("positive horizons and episode count, and at least two MIMO units are required")
    if Path(args.out).resolve() == Path(args.ckpt).resolve():
        ap.error("--out must differ from --ckpt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    before = ckpt.stat()
    if args.arch == "m4":
        pol = load_m4_actor(args.ckpt, device=device)
        ck: dict[str, Any] = {"meta": {"model": m4_model_name(pol.cfg)}}
        using_ema = False

        def make_ctl():
            return AIOM4PublicController(pol, device=device)
    else:
        load, controller = ((load_aio_m3_policy, AIOM3Controller) if args.arch == "m3"
                            else (load_aio_m2_policy, AIOM2Controller))
        pol, ck = load(args.ckpt, device=device)
        using_ema = args.use_ema and ck.get("policy_ema") is not None
        if using_ema:
            pol.load_state_dict(ck["policy_ema"], strict=True)
            pol.eval()

        def make_ctl():
            return controller(pol, device=device, amp=(device.type == "cuda"))

    digest = hashlib.sha256()
    with ckpt.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    after = ckpt.stat()
    if (before.st_ino, before.st_mtime_ns, before.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
        raise RuntimeError("Checkpoint changed during audit loading")

    meta = ck.get("meta") if isinstance(ck, dict) else {}
    model_name = str((meta or {}).get("model", Path(args.ckpt).stem))
    report = run_blind_release_audit(
        make_ctl,
        model_name=model_name,
        audit_seed=args.audit_seed,
        device=device,
        scipy_steps=args.scipy_steps,
        scipy_episodes=args.scipy_episodes,
        mimo_steps=args.mimo_steps,
        mimo_units=args.mimo_units,
    )
    t_sha256, n_tensors, n_params = canonical_tensor_sha256(pol.state_dict())
    report["checkpoint"] = {
        "sha256": digest.hexdigest(),
        "canonical_tensor_sha256": t_sha256,
        "n_tensors": n_tensors,
        "n_params": n_params,
        "arch": args.arch,
        "weights": "policy_ema" if using_ema else "policy",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    out_p.write_text(payload, encoding="utf-8")
    print(payload, flush=True)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
