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
  3. `deployment_purity`: Forbidden-reference check (`_contains_forbidden_ref is None`),
     safe survival rate, and online step latency audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from scipy.integrate import solve_ivp

import hflash
from aio.m2_env import UNIVERSAL_M2_MIXTURE
from aio.m2_net import AIOM2Controller, load_aio_m2_policy
from aio.m3_net import AIOM3Controller, load_aio_m3_policy
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES, TRAIN_SEED_MAX, TRAIN_SEED_MIN
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.control.baselines import Hold, StaticMPC
from hflash.plants.prior import Menu
from hflash.protocol.obs import Obs, PublicSpec, make_spec


# ==============================================================================
# 0. Strict Audit Seed Isolation Guard
# ==============================================================================
def assert_fresh_audit_seed(audit_seed: int) -> int:
    """Reject any seed overlapping training, dev-validation, or frozen AIOGym Bench bands."""
    s = int(audit_seed)
    if s <= 0:
        raise ValueError(f"audit_seed must be a positive integer, got {s}")
    for lo, hi in EVAL_SEED_RANGES:
        if lo <= s <= hi:
            raise ValueError(f"audit_seed {s} collides with frozen AIOGym Bench seed band [{lo}, {hi}]")
    dlo, dhi = DEV_VAL_SEED_RANGE
    if dlo <= s <= dhi:
        raise ValueError(f"audit_seed {s} collides with dev-val seed band [{dlo}, {dhi}]")
    if TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX:
        raise ValueError(f"audit_seed {s} collides with training seed band [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}]")
    return s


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


def _build_static_linear_mpc_step_matrix(spec: ExternalPlantSpec, horizon: int = 24) -> np.ndarray:
    """Compute a clean finite-difference nominal step-response matrix S [horizon, ncv, nmv]
    at `(x0, u0, d=0, foul=0)` to power the external `StaticLinearMPC` reference baseline."""
    eps = 1e-3
    S = np.zeros((horizon, spec.ncv, spec.nmv), dtype=np.float64)
    for j in range(spec.nmv):
        u_p = spec.u0.copy()
        u_p[j] += eps
        x = spec.x0.copy()
        for h in range(horizon):
            sol = solve_ivp(
                lambda t, xv: spec.rhs(t, xv, u_p, np.zeros(4), 0.0),
                (0.0, spec.dt),
                x,
                method="BDF",
                rtol=1e-5,
                atol=1e-7,
            )
            x = sol.y[:, -1]
            y_h = spec.measure(x, u_p, 0.0)
            S[h, :, j] = (y_h - spec.y0) / eps
    return S


class _ExternalStaticLinearMPC:
    """Simple offset-free receding-horizon DMC (`静态模型MPC`) calibrated ONLY at nominal t=0."""

    def __init__(self, spec: ExternalPlantSpec, horizon: int = 24, ctrl_h: int = 6, move_w: float = 0.8) -> None:
        self.spec = spec
        self.H = horizon
        self.M = ctrl_h
        self.S = _build_static_linear_mpc_step_matrix(spec, horizon=horizon)
        # Build Toeplitz dynamic matrix A [(H*ncv), (M*nmv)]
        ncv, nmv = spec.ncv, spec.nmv
        A = np.zeros((horizon * ncv, ctrl_h * nmv), dtype=np.float64)
        for h in range(horizon):
            for m in range(min(h + 1, ctrl_h)):
                A[h * ncv : (h + 1) * ncv, m * nmv : (m + 1) * nmv] = self.S[h - m] / spec.band[:, None]
        G = A.T @ A + (move_w ** 2) * np.eye(ctrl_h * nmv)
        self.K_gain = np.linalg.solve(G, A.T)[:nmv, :]  # [nmv, H*ncv]
        self.du_hist = np.zeros((horizon, nmv), dtype=np.float64)

    def reset(self) -> None:
        self.du_hist.fill(0.0)

    def act_du(self, y_meas: np.ndarray, sp: np.ndarray) -> np.ndarray:
        ncv, nmv = self.spec.ncv, self.spec.nmv
        # Free response prediction with constant output disturbance bias
        y_free = np.repeat(y_meas[None, :], self.H, axis=0)
        for h in range(self.H):
            for k in range(1, self.H - h):
                # Past move contribution increment: S[h+k] - S[k-1]
                y_free[h] += (self.S[h + k] - self.S[k - 1]) @ self.du_hist[k - 1]
        err = ((sp[None, :] - y_free) / self.spec.band[None, :]).reshape(-1)
        du = self.K_gain @ err
        du = np.clip(du, -self.spec.slew, self.spec.slew)
        self.du_hist[1:] = self.du_hist[:-1]
        self.du_hist[0] = du
        return du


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
) -> dict[str, float]:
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
        pub_spec = make_spec(ncv, nmv, dt=spec.dt, paired=not unpaired)
        ctl.reset(pub_spec)
    elif controller_kind == "mpc" and mpc_ref is not None:
        mpc_ref.reset()

    loss_sum = 0.0
    tv_sum = 0.0
    tripped = False
    lat_ms: list[float] = []
    FAIL_LOSS = 250.0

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
                du = mpc_ref.act_du(y_meas, sp_k)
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
                act_np = (
                    act_pub.detach().cpu().numpy().reshape(-1)
                    if isinstance(act_pub, torch.Tensor)
                    else np.asarray(act_pub, dtype=np.float64).reshape(-1)
                )
                if act_np.size != nmv or not np.all(np.isfinite(act_np)):
                    tripped = True
                    loss_sum += FAIL_LOSS
                    continue
                act_can = np.clip(act_np[inv_mv_perm], -1.0, 1.0)
                du = act_can * spec.slew
            lat_ms.append((time.perf_counter() - t_a0) * 1000.0)

            u_prev = u_cmd.copy()
            u_cmd = np.clip(u_cmd + du, spec.u_lo, spec.u_hi)
            tv_sum += float(np.abs(u_cmd - u_prev).mean())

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
            if (not sol.success) or (not np.all(np.isfinite(sol.y[:, -1]))):
                tripped = True
            else:
                x = sol.y[:, -1]
                y_true = spec.measure(x, u_eff, foul_k)
                if not np.isfinite(y_true).all() or np.any(y_true < spec.trip_lo) or np.any(y_true > spec.trip_hi):
                    tripped = True

        if tripped:
            loss_sum += FAIL_LOSS
        else:
            err_n = (y_true - sp_k) / spec.band
            loss_sum += float(np.mean(err_n * err_n))
        sp_prev = sp_k.copy()

    return {
        "loss": float(loss_sum / float(steps)),
        "safe": 0.0 if tripped else 100.0,
        "tv": float(tv_sum / float(steps)),
        "lat_ms": float(np.mean(lat_ms)) if lat_ms else 0.0,
    }


def run_external_scipy_audit(
    make_controller: Callable[[], Any],
    *,
    audit_seed: int,
    steps: int = 240,
    episodes_per_plant: int = 2,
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
    all_vs_mpc: list[float] = []
    all_vs_hold: list[float] = []
    all_safe: list[float] = []
    all_lat: list[float] = []

    for pi, spec in enumerate(plants):
        mpc_ref = _ExternalStaticLinearMPC(spec)
        h_losses, m_losses, c_losses = [], [], []
        episode_seeds = []
        c_safes, c_tvs, c_lats = [], [], []
        for ei in range(episodes_per_plant):
            ep_seed = TRAIN_SEED_MAX + 1 + int(audit_seed) * 101 + pi * 37 + ei * 13 + 7
            episode_seeds.append(ep_seed)
            unp = bool(ei % 2 == 1 and episodes_per_plant >= 2)
            r_h = _run_external_episode(spec, "hold", ctl=None, mpc_ref=None, rng_seed=ep_seed, steps=steps, unpaired=unp)
            r_m = _run_external_episode(spec, "mpc", ctl=None, mpc_ref=mpc_ref, rng_seed=ep_seed, steps=steps, unpaired=unp)
            ctl = make_controller()
            r_c = _run_external_episode(spec, "model", ctl=ctl, mpc_ref=None, rng_seed=ep_seed, steps=steps, unpaired=unp)
            h_losses.append(r_h["loss"])
            m_losses.append(r_m["loss"])
            c_losses.append(r_c["loss"])
            c_safes.append(r_c["safe"])
            c_tvs.append(r_c["tv"])
            c_lats.append(r_c["lat_ms"])

        h_arr, m_arr, c_arr = np.asarray(h_losses), np.asarray(m_losses), np.asarray(c_losses)
        # Recovery vs Hold (0..100+ where 100 = StaticLinearMPC parity, >100 beats StaticLinearMPC!)
        rec_vs_mpc = 100.0 * (h_arr - c_arr) / np.maximum(h_arr - np.minimum(m_arr, h_arr), 1e-2)
        rec_vs_mpc = np.clip(rec_vs_mpc, -100.0, 150.0)
        imp_vs_hold = 100.0 * (h_arr - c_arr) / np.maximum(h_arr, 1e-2)
        imp_vs_hold = np.clip(imp_vs_hold, -100.0, 100.0)

        per_plant[spec.name] = {
            "episode_seeds": episode_seeds,
            "recovery_vs_static_mpc": round(float(np.mean(rec_vs_mpc)), 2),
            "improvement_vs_hold_pct": round(float(np.mean(imp_vs_hold)), 2),
            "model_loss": round(float(np.mean(c_arr)), 3),
            "static_mpc_loss": round(float(np.mean(m_arr)), 3),
            "hold_loss": round(float(np.mean(h_arr)), 3),
            "safe_pct": round(float(np.mean(c_safes)), 1),
            "mean_tv": round(float(np.mean(c_tvs)), 4),
            "lat_ms": round(float(np.mean(c_lats)), 2),
        }
        all_vs_mpc.extend(rec_vs_mpc.tolist())
        all_vs_hold.extend(imp_vs_hold.tolist())
        all_safe.extend(c_safes)
        all_lat.extend(c_lats)

    return {
        "mean_recovery_vs_static_mpc": round(float(np.mean(all_vs_mpc)), 2),
        "mean_improvement_vs_hold_pct": round(float(np.mean(all_vs_hold)), 2),
        "safe_pct": round(float(np.mean(all_safe)), 1),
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
        # v1 checked only the parent seed. For example, 777001 * 97 + 17
        # falls inside the training range, even though 777001 itself does not.
        s_i = TRAIN_SEED_MAX + 1 + int(audit_seed) * len(configs) + idx
        assert_fresh_audit_seed(s_i)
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
        res_c = PublicRunner(unpaired=unp).run([batch], ctl, steps=steps)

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
        del batch, ctl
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
    check_purity: bool = True,
) -> dict[str, Any]:
    """Run the complete sealed external blind audit gate and return a structured report."""
    seed = assert_fresh_audit_seed(audit_seed)
    t0 = time.time()

    purity_bad: Optional[str] = None
    if check_purity:
        ctl0 = make_controller()
        purity_bad = _contains_forbidden_ref(ctl0)
        del ctl0

    ext_res = run_external_scipy_audit(
        make_controller,
        audit_seed=seed,
        steps=scipy_steps,
        episodes_per_plant=scipy_episodes,
    )
    mimo_res = run_extreme_mimo_audit(
        make_controller,
        device=device,
        audit_seed=seed,
        steps=mimo_steps,
        n_units=mimo_units,
    )

    passed_purity = purity_bad is None if check_purity else None
    passed_safety = (ext_res["safe_pct"] >= 80.0) and (mimo_res["safe_pct"] >= 85.0)
    passed_control = (ext_res["mean_improvement_vs_hold_pct"] > 20.0) and (mimo_res["mean_score_vs_static_mpc"] > 0.0)
    if not check_purity:
        verdict = "INCOMPLETE"
    elif not passed_purity:
        verdict = "FAIL_PURITY"
    else:
        verdict = "PASS" if passed_safety and passed_control else "WARN_OR_FAIL"

    return {
        "audit_version": "blind-release-audit-v2",
        "configuration": {"scipy_steps": scipy_steps, "scipy_episodes": scipy_episodes,
                          "mimo_steps": mimo_steps, "mimo_units": mimo_units},
        "model": model_name,
        "audit_seed": seed,
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "deployment_purity": {
            "zero_formula_passed": passed_purity,
            "forbidden_ref": purity_bad,
        },
        "blind_external_scipy_ode": ext_res,
        "blind_extreme_mimo": mimo_res,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sealed Pre-Release External Blind Audit Gate (NOT for training/tuning!)")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to candidate pure-neural checkpoint (best.pt).")
    ap.add_argument("--arch", type=str, default="m2", choices=["m2", "m3"])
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
    load, controller = ((load_aio_m3_policy, AIOM3Controller) if args.arch == "m3"
                        else (load_aio_m2_policy, AIOM2Controller))
    ckpt = Path(args.ckpt)
    before = ckpt.stat()
    pol, ck = load(args.ckpt, device=device)
    using_ema = args.use_ema and ck.get("policy_ema") is not None
    if using_ema:
        pol.load_state_dict(ck["policy_ema"], strict=True)
        pol.eval()
    digest = hashlib.sha256()
    with ckpt.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    after = ckpt.stat()
    if (before.st_ino, before.st_mtime_ns, before.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
        raise RuntimeError("Checkpoint changed during audit loading")

    def make_ctl():
        return controller(pol, device=device, amp=(device.type == "cuda"))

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
    report["checkpoint"] = {"sha256": digest.hexdigest(), "arch": args.arch,
                            "weights": "policy_ema" if using_ema else "policy"}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    out_p.write_text(payload, encoding="utf-8")
    print(payload, flush=True)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
