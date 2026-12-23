"""Independent clean-room mechanistic mother plants for Process Admission & Blind Heldout Evaluation (#558).

Strictly pure Hflash (`hflash.engine.*` only, zero `aio` imports).
None of these plants are registered in `hflash.plants.registry.REGISTRY`, keeping the 34
mechanistic training scenes (`HFLASH_TRAIN_MECH_PLANTS`) 100% unchanged and guaranteeing that
`split_range_absorber` is NEVER seen in training.

Plants:
  1. `build_vapor_recomp_flash`    — Tier-3 clean-room mother plant (`dt=10.0s`, 5 ODE states, 3 MVs:
                                     `P_sp` native `explicit_inner_pi`, `u_feed` direct-drive with RHP
                                     inverse response on `L_drum`, `u_reboil` direct-drive coupled to
                                     shared compressor capacity bottleneck `V_margin`, measured DV `F_in_m`).
  2. `build_split_range_absorber`  — Blind-heldout mother family (`dt=10.0s`, 3 ODE states, 2 MVs:
                                     `F_solv_sp` native `explicit_inner_pi` + `u_gas` direct-drive with
                                     RHP inverse response on `Y_abs` and shared hydraulic flooding
                                     bottleneck `Flood_margin`, measured DV `C_gas_in_m`).
  3. `build_admission_single_loop` — Tier-1 parameterized single-loop ODE (`dt=10.0s`, 2 ODE states, 1 MV)
                                     with physical-second RHP inverse response and capacity saturation.
"""
from __future__ import annotations

import math
from typing import Any

from hflash.engine.expr import clamp, step
from hflash.engine.solver import Plant

INF = float("inf")


def _validate_positive(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _validate_nonneg(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def build_vapor_recomp_flash(
    *,
    substeps: int = 4,
    rhp_gain: float = 0.35,
    bottleneck_scale: float = 1.0,
    inner_ti_s: float = 40.0,
) -> Plant:
    """Clean-room Mechanical Vapor Recompression (MVR) Flash Drum (`dt=10.0s`, 5 ODE states, 3 MVs).

    Actuator ports:
      - `P_sp`     (bar): native `explicit_inner_pi` pressure controller driving compressor speed `u_comp`
                          with anti-windup and physical-second integral time `inner_ti_s`.
      - `u_feed`   (frac): direct-drive feed valve with physical-second RHP inverse response (cold-feed
                          bubble collapse vs slow drum liquid holdup) on `L_drum`.
      - `u_reboil` (frac): direct-drive trim reboiler duty coupled to bottoms purity `X_bot` and the
                          shared vapor-recompression compressor capacity bottleneck `V_margin`.
    Measured disturbance:
      - `F_in_m`   (t/h): upstream feed-flow disturbance (`dv=True`).
    """
    n_sub = int(substeps)
    if n_sub < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps!r}")
    g_rhp = _validate_nonneg("rhp_gain", rhp_gain)
    b_scale = _validate_positive("bottleneck_scale", bottleneck_scale)
    ti_s = _validate_positive("inner_ti_s", inner_ti_s)

    P = Plant("admission_vapor_recomp_flash", dt=10.0, time_unit=1.0, substeps=n_sub, refresh=True)

    # 3 MVs: native explicit_inner_pi + 2 direct-drive actuators
    P_sp = P.mv("P_sp", 2.0, 6.0, 0.25, 4.0)
    u_feed = P.mv("u_feed", 0.15, 0.95, 0.08, 0.55)
    u_reboil = P.mv("u_reboil", 0.15, 0.95, 0.08, 0.50)

    # Measured & unmeasured disturbances + equipment parameters
    F_in = P.load("F_in", 10.0, 7.0, 13.0, measured=True, unit="t/h")
    z_feed = P.load("z_feed", 0.50, 0.40, 0.60)
    ua_eff = P.param("ua_eff", 1.0, 0.84, 1.16)
    comp_eff = P.param("comp_eff", 1.0, 0.86, 1.14)

    # 5 ODE states: (P_drum, I_p, L_core, L_swell, X_bot)
    P_drum = P.state("P_drum", 4.0, lo=1.0, hi=8.0, scale=1.0)
    I_p = P.state("I_p", 0.0, lo=-8.0, hi=8.0, scale=1.0)
    L_core = P.state("L_core", 50.0, lo=5.0, hi=95.0, scale=15.0)
    L_swell = P.state("L_swell", 0.0, lo=-35.0, hi=35.0, scale=5.0)
    X_bot = P.state("X_bot", 75.0, lo=30.0, hi=99.0, scale=10.0)

    # Built-in explicit inner PI on P_sp -> compressor drive u_comp in [0.05, 0.98]
    kp_p = 0.45
    e_p = P_sp - P_drum
    raw_comp = 0.50 + kp_p * e_p + (kp_p / ti_s) * I_p
    u_comp = clamp(raw_comp, 0.05, 0.98)
    aw_gate = 1.0 - step(raw_comp - 0.98) * step(e_p) - step(0.05 - raw_comp) * step(-e_p)

    # Drum vapor pressure balance (exact equilibrium at P_drum=4.0, u_comp=0.50, u_reboil=0.50, u_feed=0.55)
    v_comp = 1.60 * comp_eff * u_comp
    v_reb = 0.80 * ua_eff * u_reboil
    v_flash = 0.04 * (F_in - 10.0) + 0.30 * (u_feed - 0.55)
    v_out = 0.30 * P_drum
    P.der(P_drum, (v_comp + v_reb + v_flash - v_out) / 25.0)
    P.der(I_p, e_p * aw_gate)

    # Drum liquid holdup + fast flash-collapse swell state -> physical-second RHP inverse response on L_drum
    # G_L(s) / du_feed = 45 * [1/(90s + 1) - rhp_gain/(12s + 1)]
    P.der(
        L_core,
        (45.0 * (u_feed - 0.55) - 16.0 * (u_reboil - 0.50) + 2.5 * (F_in - 10.0) - (L_core - 50.0)) / 90.0,
    )
    P.der(L_swell, (45.0 * (u_feed - 0.55) - L_swell) / 12.0)
    L_drum = L_core - g_rhp * L_swell

    # Bottoms purity balance
    P.der(
        X_bot,
        (
            28.0 * ua_eff * (u_reboil - 0.50)
            - 2.5 * (P_drum - 4.0)
            - 10.0 * (u_feed - 0.55)
            - 18.0 * (z_feed - 0.50)
            - (X_bot - 75.0)
        )
        / 65.0,
    )

    # Shared compressor vapor capacity bottleneck (couples P_sp/u_comp, u_reboil, and F_in)
    v_load = 0.55 * u_comp + 0.50 * ua_eff * u_reboil + 0.025 * (F_in - 10.0)
    v_cap = 0.82 * comp_eff * b_scale
    V_margin = (v_cap - v_load) * 100.0

    P.out("P_drum", P_drum, range=(2.0, 6.0), band=0.15, track=True, target=(3.2, 4.8), lo=2.3, hi=5.7, trip=(1.5, 6.8), unit="bar")
    P.out("L_drum", L_drum, range=(15.0, 85.0), band=2.0, track=True, target=(38.0, 62.0), lo=22.0, hi=78.0, trip=(10.0, 90.0), unit="%")
    P.out("X_bot", X_bot, range=(50.0, 95.0), band=1.2, track=True, target=(68.0, 82.0), lo=56.0, hi=92.0, trip=(42.0, 98.0), unit="%")
    P.out("V_margin", V_margin, range=(-10.0, 60.0), band=2.0, lo=8.0, hi=55.0, trip=(0.0, INF), unit="%")
    P.out("u_comp_m", u_comp * 100.0, range=(0.0, 100.0), band=2.5, lo=12.0, hi=88.0, unit="%")
    P.out("F_in_m", F_in, range=(6.0, 14.0), band=0.5, dv=True, unit="t/h")

    # Explicit port units & separated capability metadata (agreeing 100% with symbolic ODE graph)
    P.ws[0].update(
        unit="bar",
        writable=True,
        has_builtin_regulator=True,
        builtin_regulator_kind="explicit_inner_pi",
        device_capability="native_sp_explicit_pi",
        inner_loop_impl="plant_builtin_explicit_pi",
    )
    P.ws[1].update(
        unit="frac",
        writable=True,
        device_capability="direct_drive",
        inner_loop_impl="none",
    )
    P.ws[2].update(
        unit="frac",
        writable=True,
        device_capability="direct_drive",
        inner_loop_impl="none",
    )
    P.meta: dict[str, Any] = {
        "mother_family": "vapor_recomp_flash",
        "topology": "flash_mvr",
        "split": "admission_dev",
        "rhp_gain": g_rhp,
        "bottleneck_scale": b_scale,
        "inner_ti_s": ti_s,
        "port_capabilities": {
            "P_sp": {
                "writable": True,
                "unit": "bar",
                "device_capability": "native_sp_explicit_pi",
                "inner_loop_impl": "plant_builtin_explicit_pi",
            },
            "u_feed": {
                "writable": True,
                "unit": "frac",
                "device_capability": "direct_drive",
                "inner_loop_impl": "none",
            },
            "u_reboil": {
                "writable": True,
                "unit": "frac",
                "device_capability": "direct_drive",
                "inner_loop_impl": "none",
            },
        },
    }
    return P


def build_split_range_absorber(
    *,
    substeps: int = 4,
    rhp_gain: float = 0.30,
    bottleneck_scale: float = 1.0,
    inner_ti_s: float = 35.0,
) -> Plant:
    """Blind-heldout Gas-Liquid Split-Range Solvent Absorber (`dt=10.0s`, 3 ODE states, 2 MVs).

    NEVER included in training! Distinct clean-room mother family with:
      - `F_solv_sp` (m3/h): native `explicit_inner_pi` solvent circulation flow loop driving pump `u_pump`.
      - `u_gas`     (frac): direct-drive split-range gas valve with RHP inverse response on absorption
                            recovery `Y_abs` and shared hydraulic flooding bottleneck `Flood_margin`.
      - `C_gas_in_m` (mol%): measured inlet concentration disturbance (`dv=True`).
    """
    n_sub = int(substeps)
    if n_sub < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps!r}")
    g_rhp = _validate_nonneg("rhp_gain", rhp_gain)
    b_scale = _validate_positive("bottleneck_scale", bottleneck_scale)
    ti_s = _validate_positive("inner_ti_s", inner_ti_s)

    P = Plant("admission_split_range_absorber", dt=10.0, time_unit=1.0, substeps=n_sub, refresh=True)

    # 2 MVs: 1 native explicit_inner_pi + 1 direct-drive
    F_solv_sp = P.mv("F_solv_sp", 4.0, 16.0, 0.80, 10.0)
    u_gas = P.mv("u_gas", 0.15, 0.95, 0.08, 0.55)

    # Measured & unmeasured disturbances + mass-transfer parameter
    C_gas_in = P.load("C_gas_in", 12.0, 8.0, 16.0, measured=True, unit="mol%")
    T_solv = P.load("T_solv", 35.0, 28.0, 42.0)
    k_mass = P.param("k_mass", 1.0, 0.84, 1.16)

    # Exactly 3 ODE states: (F_solv, I_f, Y_lag)
    F_solv = P.state("F_solv", 10.0, lo=1.0, hi=22.0, scale=3.0)
    I_f = P.state("I_f", 0.0, lo=-25.0, hi=25.0, scale=5.0)
    Y_lag = P.state("Y_lag", 80.0, lo=40.0, hi=105.0, scale=10.0)

    # Built-in explicit inner PI on F_solv_sp -> solvent pump drive u_pump in [0.05, 0.98]
    kp_f = 0.14
    e_f = F_solv_sp - F_solv
    raw_pump = 0.50 + kp_f * e_f + (kp_f / ti_s) * I_f
    u_pump = clamp(raw_pump, 0.05, 0.98)
    aw_gate = 1.0 - step(raw_pump - 0.98) * step(e_f) - step(0.05 - raw_pump) * step(-e_f)

    P.der(F_solv, (20.0 * u_pump - F_solv) / 22.0)
    P.der(I_f, e_f * aw_gate)

    # Non-minimum-phase absorption stage with RHP inverse breakthrough response:
    # G_Y(s) / du_gas = 24 * [1/(60s + 1) - rhp_gain]
    P.der(
        Y_lag,
        (
            24.0 * k_mass * (u_gas - 0.55)
            + 1.8 * (F_solv - 10.0)
            - 0.9 * (C_gas_in - 12.0)
            - 0.35 * (T_solv - 35.0)
            - (Y_lag - 80.0)
        )
        / 60.0,
    )
    Y_abs = Y_lag - g_rhp * 24.0 * (u_gas - 0.55)

    # Shared hydraulic flooding capacity bottleneck (couples solvent pump u_pump and gas valve u_gas)
    h_load = 0.50 * u_pump + 0.55 * u_gas + 0.015 * (C_gas_in - 12.0)
    h_cap = 0.84 * b_scale
    Flood_margin = (h_cap - h_load) * 100.0

    P.out("F_solv", F_solv, range=(4.0, 16.0), band=0.4, track=True, target=(7.0, 13.0), lo=4.5, hi=15.5, trip=(2.0, 18.5), unit="m3/h")
    P.out("Y_abs", Y_abs, range=(55.0, 99.0), band=1.2, track=True, target=(72.0, 88.0), lo=62.0, hi=96.0, trip=(45.0, 102.0), unit="%")
    P.out("Flood_margin", Flood_margin, range=(-10.0, 60.0), band=2.0, lo=8.0, hi=55.0, trip=(0.0, INF), unit="%")
    P.out("C_gas_in_m", C_gas_in, range=(6.0, 18.0), band=0.5, dv=True, unit="mol%")

    P.ws[0].update(
        unit="m3/h",
        writable=True,
        has_builtin_regulator=True,
        builtin_regulator_kind="explicit_inner_pi",
        device_capability="native_sp_explicit_pi",
        inner_loop_impl="plant_builtin_explicit_pi",
    )
    P.ws[1].update(
        unit="frac",
        writable=True,
        device_capability="direct_drive",
        inner_loop_impl="none",
    )
    P.meta: dict[str, Any] = {
        "mother_family": "split_range_absorber",
        "topology": "absorber_split_range",
        "split": "heldout_blind",
        "rhp_gain": g_rhp,
        "bottleneck_scale": b_scale,
        "inner_ti_s": ti_s,
        "port_capabilities": {
            "F_solv_sp": {
                "writable": True,
                "unit": "m3/h",
                "device_capability": "native_sp_explicit_pi",
                "inner_loop_impl": "plant_builtin_explicit_pi",
            },
            "u_gas": {
                "writable": True,
                "unit": "frac",
                "device_capability": "direct_drive",
                "inner_loop_impl": "none",
            },
        },
    }
    return P


def build_admission_single_loop(
    *,
    substeps: int = 4,
    rhp_gain: float = 0.30,
    bottleneck_scale: float = 1.0,
) -> Plant:
    """Tier-1 parameterized single-loop ODE (`dt=10.0s`, 2 ODE states, 1 direct-drive MV)
    with physical-second RHP inverse response and actuator saturation bottleneck."""
    n_sub = int(substeps)
    if n_sub < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps!r}")
    g_rhp = _validate_nonneg("rhp_gain", rhp_gain)
    b_scale = _validate_positive("bottleneck_scale", bottleneck_scale)

    P = Plant("admission_single_loop", dt=10.0, time_unit=1.0, substeps=n_sub, refresh=True)

    u_valve = P.mv("u_valve", 0.05, 0.95, 0.10, 0.50)
    d_load = P.load("d_load", 0.0, -1.0, 1.0, measured=True, unit="dimensionless")
    k_proc = P.param("k_proc", 1.0, 0.85, 1.15)

    y_slow = P.state("y_slow", 50.0, lo=0.0, hi=100.0, scale=15.0)
    y_fast = P.state("y_fast", 0.0, lo=-40.0, hi=40.0, scale=5.0)

    u_cap_hi = min(0.95, max(0.58, 0.50 + 0.45 * b_scale))
    u_eff = clamp(u_valve, 0.05, u_cap_hi)

    # G(s) / du_eff = 40 * [1/(75s + 1) - rhp_gain/(14s + 1)]
    P.der(y_slow, (k_proc * 40.0 * (u_eff - 0.50) + 6.0 * d_load - (y_slow - 50.0)) / 75.0)
    P.der(y_fast, (k_proc * 40.0 * (u_eff - 0.50) - y_fast) / 14.0)
    y_pv = y_slow - g_rhp * y_fast
    u_headroom = (u_cap_hi - u_valve) * 100.0

    P.out("y_pv", y_pv, range=(20.0, 80.0), band=1.5, track=True, target=(38.0, 62.0), lo=26.0, hi=74.0, trip=(12.0, 88.0), unit="%")
    P.out("u_headroom", u_headroom, range=(-10.0, 90.0), band=2.0, lo=5.0, hi=85.0, unit="%")
    P.out("d_load_m", d_load, range=(-1.5, 1.5), band=0.2, dv=True, unit="dimensionless")

    P.ws[0].update(
        unit="frac",
        writable=True,
        device_capability="direct_drive",
        inner_loop_impl="none",
    )
    P.meta: dict[str, Any] = {
        "mother_family": "single_loop",
        "topology": "single",
        "split": "admission_dev",
        "rhp_gain": g_rhp,
        "bottleneck_scale": b_scale,
        "port_capabilities": {
            "u_valve": {
                "writable": True,
                "unit": "frac",
                "device_capability": "direct_drive",
                "inner_loop_impl": "none",
            }
        },
    }
    return P


__all__ = [
    "build_admission_single_loop",
    "build_split_range_absorber",
    "build_vapor_recomp_flash",
]
