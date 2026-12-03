"""DWSIM 10.3.0 Pressurized Catalytic Methanol-Carbonylation CSTR (5 CV x 3 MV, non-square MIMO).

Built directly on DWSIM 10.3.0's official `Dynamic Simulation - CSTR.dwxmz` (CH3OH + CO -> CH3COOH)
with zero patches to DWSIM internals:
  - Releases the sample's SPEC-008 valve-lock and uses true Pressure-Flow boundary specs on Feed
    and products streams so V-01, V-02, and jacket duty e1 act as independent physical MVs.
  - Warms up 260 steps to exact dynamic steady state and snapshots via native `IntegratorRunner`
    Historian (`RestoreHistoryState` resets bit-identically with ~0.000-band hold drift).

Channels (non-square 5 CV x 3 MV multi-objective APC):
  Tracked CVs:
    CV0: Throughput W (kg/s)     <-- paired MV0: V-01 feed valve (%)     [sign +1]
    CV1: Pressure   P (bar)      <-- paired MV1: V-02 outlet valve (%)   [sign -1]
    CV2: Temp       T (C)        <-- paired MV2: e1 jacket duty (kW)     [sign +1]
  Safety & Quality Zone CVs:
    CV3: Level      L (cm)       zone [3.75, 4.65] cm (inventory safety)
    CV4: AceticAcid xAc (mol%)   zone [0.125, 0.350] mol% (product conversion floor)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from experiments.external_dynamics.harness import EpisodeSpec, ExternalEnv, PlantConfig


def _extval_dir() -> Path:
    return Path(os.environ.get("AIOGYM_EXTVAL_DIR", str(Path.home() / ".cache" / "aiogym-extval")))


DWSIM10_DIR = str(_extval_dir() / "dwsim10")
DOTNET10_DIR = str(_extval_dir() / "dotnet10")
HOST_RC = str(_extval_dir() / "dwsim10-host.runtimeconfig.json")


def plant_provenance() -> dict[str, Any]:
    return {
        "simulator": "DWSIM",
        "version": "10.3.0",
        "plant_key": "dwsim",
    }

_RUNTIME_READY = False
_DWSIM_MODS: dict[str, Any] = {}
_SHARED_CSTR_CACHE: dict[str, Any] = {}


def ensure_dwsim10_loaded() -> dict[str, Any]:
    global _RUNTIME_READY
    if _RUNTIME_READY:
        return _DWSIM_MODS
    import pythonnet

    pythonnet.load("coreclr", runtime_config=HOST_RC, dotnet_root=DOTNET10_DIR)
    import clr

    if DWSIM10_DIR not in sys.path:
        sys.path.append(DWSIM10_DIR)
    import System
    from System import TimeSpan

    System.Globalization.CultureInfo.DefaultThreadCurrentCulture = System.Globalization.CultureInfo.InvariantCulture
    System.Globalization.CultureInfo.DefaultThreadCurrentUICulture = System.Globalization.CultureInfo.InvariantCulture

    clr.AddReference("DWSIM.Automation")
    clr.AddReference("DWSIM.Automation.DynamicRunner")
    clr.AddReference("DWSIM.DynamicsManager")
    clr.AddReference("DWSIM.Interfaces")
    clr.AddReference("DWSIM.FlowsheetSolver")
    clr.AddReference("DWSIM.UnitOperations")

    from DWSIM.Automation.DynamicRunner import IntegratorRunOptions, IntegratorRunner
    from DWSIM.DynamicRunner import DynamicsAutomation
    from DWSIM.Interfaces.Enums import Dynamics as DynEnums

    _DWSIM_MODS.update(
        System=System,
        TimeSpan=TimeSpan,
        DynamicsAutomation=DynamicsAutomation,
        IntegratorRunner=IntegratorRunner,
        IntegratorRunOptions=IntegratorRunOptions,
        DynEnums=DynEnums,
    )
    _RUNTIME_READY = True
    return _DWSIM_MODS


def _get_or_init_shared_cstr(dt_s: float = 3.0, warmup_steps: int = 260, q0_kw: float = 4000.0) -> dict[str, Any]:
    key = f"{dt_s}_{warmup_steps}_{q0_kw}"
    if key in _SHARED_CSTR_CACHE:
        return _SHARED_CSTR_CACHE[key]

    M = ensure_dwsim10_loaded()
    System, TimeSpan = M["System"], M["TimeSpan"]
    auto = M["DynamicsAutomation"]()
    fs = auto.LoadFlowsheet(os.path.join(DWSIM10_DIR, "samples", "Dynamic Simulation - CSTR.dwxmz"))
    objs = {kv.Value.GetAsObject().GraphicObject.Tag: kv.Value.GetAsObject() for kv in fs.SimulationObjects}

    for skv in fs.DynamicsManager.ScheduleList:
        skv.Value.UseEventList = False
    if "SPEC-008" in objs:
        fs.DeleteSelectedObject(None, System.EventArgs.Empty, objs["SPEC-008"].GraphicObject, False, True)
        del objs["SPEC-008"]

    objs["products"].DynamicsSpec = M["DynEnums"].DynamicsSpecType.Pressure
    objs["Feed"].DynamicsSpec = M["DynEnums"].DynamicsSpecType.Pressure
    objs["e1"].EnergyFlow = float(q0_kw)
    cstr = objs["CSTR-01"]
    cstr.SetDynamicProperty("Reset Contents", System.Double(0.0))

    feed_t0 = float(objs["Feed"].GetTemperature())
    feed_p0 = float(objs["Feed"].GetPressure())
    prod_p0 = float(objs["products"].GetPressure())

    for ikv in fs.DynamicsManager.IntegratorList:
        ikv.Value.IntegrationStep = TimeSpan.FromSeconds(float(dt_s))
        ikv.Value.Duration = TimeSpan.FromDays(365.0)

    runner = M["IntegratorRunner"](fs)
    ropt = M["IntegratorRunOptions"]()
    ropt.RestoreInitialState = False
    ropt.EnableHistorian = True
    ropt.MaxSteps = int(warmup_steps)
    res = runner.Run(ropt)
    if res.Steps < warmup_steps or len(list(res.Exceptions)) > 0:
        raise RuntimeError(f"DWSIM CSTR warmup failed: steps={res.Steps}/{warmup_steps}, excs={list(res.Exceptions)}")

    snap_ts = max(kv.Key for kv in runner.History)
    state = dict(
        fs=fs,
        objs=objs,
        runner=runner,
        snap_ts=snap_ts,
        feed_t0=feed_t0,
        feed_p0=feed_p0,
        prod_p0=prod_p0,
        q0_kw=float(q0_kw),
        dt_s=float(dt_s),
    )
    _SHARED_CSTR_CACHE[key] = state
    return state


class DwsimCstrEnv(ExternalEnv):
    """Pressurized catalytic methanol-carbonylation CSTR backed by DWSIM 10.3.0."""

    disturbance_dim: int = 3

    def __init__(self, dt: float = 3.0, warmup_steps: int = 260, q0_kw: float = 4000.0):
        self.dt = float(dt)
        self._st = _get_or_init_shared_cstr(dt_s=self.dt, warmup_steps=warmup_steps, q0_kw=q0_kw)
        self._started = False
        self._feed_p_delta_bar: float = 0.0
        self._feed_t_delta_c: float = 0.0
        self._prod_p_delta_bar: float = 0.0
        self._mv_eff: np.ndarray = np.ones(3, dtype=np.float64)
        self._mv_gamma: np.ndarray = np.ones(3, dtype=np.float64)
        self._mv_bias: np.ndarray = np.zeros(3, dtype=np.float64)
        self._mv_slew_mult: np.ndarray = np.ones(3, dtype=np.float64)
        self._mv_delay: np.ndarray = np.zeros(3, dtype=np.int64)
        self._u_hist: list[np.ndarray] = []
        y0 = self.reset()
        self.config = PlantConfig(
            name="DWSIM10_Catalytic_CSTR_5x3",
            simulator="DWSIM 10.3.0 (Native .NET 10, Pressure-Flow CSTR)",
            dt=self.dt,
            cv_names=("Throughput_W", "Reactor_P", "Reactor_T", "Level_L", "AceticAcid_xAc"),
            cv_units=("kg/s", "bar", "C", "cm", "mol%"),
            mv_names=("V01_feed", "V02_out", "e1_duty_kW"),
            mv_units=("%", "%", "kW"),
            y0=y0.copy(),
            u0=np.array([50.0, 50.0, q0_kw], dtype=np.float64),
            cv_band=np.array([1.50, 0.40, 0.50, 0.15, 0.015], dtype=np.float64),
            cv_lo=np.array([42.0, 26.5, 70.0, 3.75, 0.125], dtype=np.float64),
            cv_hi=np.array([84.0, 31.8, 82.0, 4.65, 0.350], dtype=np.float64),
            cv_tracked=np.array([1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64),
            cv_zone=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            cv_integ=np.array([False, False, False, False, False], dtype=bool),
            cv_priority=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            cv_noise_std=np.array([0.15, 0.04, 0.05, 0.015, 0.0015], dtype=np.float64),
            cv_trip_lo=np.array([20.0, 22.0, 55.0, 2.00, 0.020], dtype=np.float64),
            cv_trip_hi=np.array([110.0, 35.5, 96.0, 7.00, 1.000], dtype=np.float64),
            mv_lo=np.array([15.0, 15.0, 0.0], dtype=np.float64),
            mv_hi=np.array([85.0, 85.0, 9000.0], dtype=np.float64),
            mv_slew=np.array([4.0, 4.0, 450.0], dtype=np.float64),
            pairing=(0, 1, 2),
            gain_sign=np.array([+1.0, -1.0, +1.0], dtype=np.float64),
        )

    def _read_y(self) -> np.ndarray:
        objs = self._st["objs"]
        cstr = objs["CSTR-01"]
        s3 = objs["3"]
        return np.array(
            [
                float(objs["products"].GetMassFlow()),
                float(cstr.GetDynamicProperty("Operating Pressure") or 0.0) / 1e5,
                float(s3.GetTemperature()) - 273.15,
                float(cstr.GetDynamicProperty("Liquid Level") or 0.0) * 100.0,
                float(s3.Phases[0].Compounds["Acetic acid"].MoleFraction or 0.0) * 100.0,
            ],
            dtype=np.float64,
        )

    def reset(self) -> np.ndarray:
        runner = self._st["runner"]
        ok = runner.RestoreHistoryState(self._st["snap_ts"])
        if not ok:
            raise RuntimeError("DWSIM RestoreHistoryState failed")
        for ikv in self._st["fs"].DynamicsManager.IntegratorList:
            ikv.Value.CurrentTime = _DWSIM_MODS["System"].DateTime.MinValue
        objs = self._st["objs"]
        objs["V-01"].OpeningPct = 50.0
        objs["V-02"].OpeningPct = 50.0
        objs["e1"].EnergyFlow = float(self._st["q0_kw"])
        objs["Feed"].SetTemperature(self._st["feed_t0"])
        objs["Feed"].SetPressure(self._st["feed_p0"])
        objs["products"].SetPressure(self._st["prod_p0"])
        self._feed_p_delta_bar = 0.0
        self._feed_t_delta_c = 0.0
        self._prod_p_delta_bar = 0.0
        self._mv_eff = np.ones(3, dtype=np.float64)
        self._mv_gamma = np.ones(3, dtype=np.float64)
        self._mv_bias = np.zeros(3, dtype=np.float64)
        self._mv_slew_mult = np.ones(3, dtype=np.float64)
        self._mv_delay = np.zeros(3, dtype=np.int64)
        self._u_hist = [self.config.u0.copy() for _ in range(16)] if hasattr(self, "config") else []
        self._started = False
        return self._read_y()

    def set_equipment_drift(
        self,
        *,
        mv_eff: np.ndarray | list[float] | None = None,
        mv_gamma: np.ndarray | list[float] | None = None,
        mv_bias: np.ndarray | list[float] | None = None,
        mv_slew_mult: np.ndarray | list[float] | None = None,
        mv_delay: np.ndarray | list[int] | None = None,
    ) -> None:
        if mv_eff is not None:
            self._mv_eff = np.asarray(mv_eff, dtype=np.float64).copy()
        if mv_gamma is not None:
            self._mv_gamma = np.asarray(mv_gamma, dtype=np.float64).copy()
        if mv_bias is not None:
            self._mv_bias = np.asarray(mv_bias, dtype=np.float64).copy()
        if mv_slew_mult is not None:
            self._mv_slew_mult = np.asarray(mv_slew_mult, dtype=np.float64).copy()
        if mv_delay is not None:
            self._mv_delay = np.clip(np.asarray(mv_delay, dtype=np.int64), 0, 12).copy()

    def _effective_u(self, u: np.ndarray) -> np.ndarray:
        """C^1 bijective installed-valve-authority curve on [mv_lo, mv_hi] anchored at u0 (exact identity at t=0)."""
        cfg = self.config
        lo, hi = cfg.mv_lo, cfg.mv_hi
        span = np.maximum(hi - lo, 1e-12)
        z = np.clip((np.asarray(u, dtype=np.float64) - lo) / span, 0.0, 1.0)
        z0 = np.clip((cfg.u0 - lo) / span, 1e-4, 1.0 - 1e-4)
        g = np.clip(self._mv_eff, 0.15, 6.0)
        hi_m = z >= z0
        sp = np.clip((z - z0) / (1.0 - z0), 0.0, 1.0)
        sm = np.clip((z0 - z) / z0, 0.0, 1.0)
        fp = z0 + (1.0 - z0) * (g * sp) / np.maximum(1.0 + (g - 1.0) * sp, 1e-9)
        fm = z0 - z0 * (g * sm) / np.maximum(1.0 + (g - 1.0) * sm, 1e-9)
        z_eff = np.clip(np.where(hi_m, fp, fm) + self._mv_bias, 0.0, 1.0)
        return lo + span * z_eff

    def current_mv_gain_scale(self, u: np.ndarray) -> np.ndarray:
        """Exact C^1 analytical derivative d(u_eff)/du > 0 everywhere on [mv_lo, mv_hi]."""
        cfg = self.config
        lo, hi = cfg.mv_lo, cfg.mv_hi
        span = np.maximum(hi - lo, 1e-12)
        z = np.clip((np.asarray(u, dtype=np.float64) - lo) / span, 0.0, 1.0)
        z0 = np.clip((cfg.u0 - lo) / span, 1e-4, 1.0 - 1e-4)
        g = np.clip(self._mv_eff, 0.15, 6.0)
        s = np.where(z >= z0, np.clip((z - z0) / (1.0 - z0), 0.0, 1.0), np.clip((z0 - z) / z0, 0.0, 1.0))
        denom = np.maximum(1.0 + (g - 1.0) * s, 1e-6)
        return g / (denom * denom)

    def current_slew_mult(self) -> np.ndarray:
        return self._mv_slew_mult.copy()

    def current_mv_delay(self) -> np.ndarray:
        return self._mv_delay.copy()

    def current_disturbance(self) -> np.ndarray:
        """Normalized causal external disturbance vector [feed_P, feed_T, prod_P] (privileged oracle only)."""
        return np.array(
            [
                self._feed_p_delta_bar / 2.0,
                self._feed_t_delta_c / 5.0,
                self._prod_p_delta_bar / 2.0,
            ],
            dtype=np.float64,
        )

    def apply_disturbance_step(self, idx: int, step_val: float = 1.0) -> None:
        if idx == 0:
            self.set_disturbances(feed_p_delta_bar=2.0 * float(step_val))
        elif idx == 1:
            self.set_disturbances(feed_t_delta_c=5.0 * float(step_val))
        elif idx == 2:
            self.set_disturbances(prod_p_delta_bar=2.0 * float(step_val))
        else:
            raise IndexError(f"DWSIM disturbance idx={idx} out of range (0..2)")

    def set_disturbances(
        self,
        *,
        feed_t_delta_c: float | None = None,
        feed_p_delta_bar: float | None = None,
        prod_p_delta_bar: float | None = None,
    ) -> None:
        objs = self._st["objs"]
        if feed_t_delta_c is not None:
            self._feed_t_delta_c = float(feed_t_delta_c)
            objs["Feed"].SetTemperature(self._st["feed_t0"] + self._feed_t_delta_c)
        if feed_p_delta_bar is not None:
            self._feed_p_delta_bar = float(feed_p_delta_bar)
            objs["Feed"].SetPressure(self._st["feed_p0"] + self._feed_p_delta_bar * 1e5)
        if prod_p_delta_bar is not None:
            self._prod_p_delta_bar = float(prod_p_delta_bar)
            objs["products"].SetPressure(self._st["prod_p0"] + self._prod_p_delta_bar * 1e5)

    def step(self, u: np.ndarray) -> tuple[np.ndarray, bool, str]:
        try:
            M = _DWSIM_MODS
            objs = self._st["objs"]
            ue_now = self._effective_u(u)
            if not self._u_hist:
                self._u_hist = [self.config.u0.copy() for _ in range(16)]
            self._u_hist.append(ue_now.copy())
            if len(self._u_hist) > 24:
                self._u_hist.pop(0)
            ue = np.empty_like(ue_now)
            for j in range(3):
                dj = int(min(max(0, self._mv_delay[j]), len(self._u_hist) - 1))
                ue[j] = self._u_hist[-1 - dj][j]
            objs["V-01"].OpeningPct = float(ue[0])
            objs["V-02"].OpeningPct = float(ue[1])
            objs["e1"].EnergyFlow = float(ue[2])
            ro = M["IntegratorRunOptions"]()
            ro.RestoreInitialState = False
            ro.EnableHistorian = False
            ro.Resume = True
            ro.MaxSteps = 1
            res = self._st["runner"].Run(ro)
            self._started = True
            excs = list(res.Exceptions)
            if len(excs) > 0:
                return np.full(5, np.nan), True, str(excs[0])[:160]
            if int(res.Steps) != 1:
                return np.full(5, np.nan), True, f"DWSIM integrator executed {res.Steps} steps (expected 1)"
            y = self._read_y()
            if not np.all(np.isfinite(y)):
                return y, True, "non-finite DWSIM state"
            return y, False, ""
        except Exception as e:
            return np.full(5, np.nan), True, repr(e)


def dwsim_cstr_episodes(steps: int = 150) -> list[EpisodeSpec]:
    """Six paired multi-objective CSTR industrial episodes with genuine plant-model mismatch (7.5 min each at dt=3s)."""

    def _const_sp(k: int, y0: np.ndarray) -> np.ndarray:
        return y0.copy()

    def _ep1_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if 15 <= k < 80:
            sp[0] = 71.0   # Throughput +8.2 kg/s
            sp[2] = 78.2   # Temp +2.8 C
        elif k >= 80:
            sp[0] = 54.0   # Throughput -8.8 kg/s
            sp[2] = 72.8   # Temp -2.6 C
        return sp

    def _ep1_dist(k: int, env: DwsimCstrEnv) -> None:
        if 15 <= k <= 35:
            f = (k - 15) / 20.0
            # Progressive monotone V-01 erosion (3.2x) + V-02 plugging (0.36x) + jacket fouling (0.32x) + transport delay (+3..4 steps)
            env.set_equipment_drift(
                mv_eff=1.0 + np.array([2.20, -0.64, -0.68]) * f,
                mv_delay=np.round(np.array([3, 3, 4]) * f).astype(np.int64),
            )

    def _ep2_dist(k: int, env: DwsimCstrEnv) -> None:
        if k == 15:
            env.set_disturbances(feed_p_delta_bar=+4.2)
        elif k == 80:
            env.set_disturbances(feed_p_delta_bar=-3.8)
        if 15 <= k <= 35:
            f = (k - 15) / 20.0
            env.set_equipment_drift(
                mv_eff=1.0 + np.array([2.25, -0.62, -0.66]) * f,
                mv_slew_mult=1.0 - np.array([0.0, 0.58, 0.0]) * f,
                mv_delay=np.round(np.array([4, 3, 4]) * f).astype(np.int64),
            )

    def _ep3_dist(k: int, env: DwsimCstrEnv) -> None:
        if k == 15:
            env.set_disturbances(feed_t_delta_c=+9.5)
        elif k == 80:
            env.set_disturbances(feed_t_delta_c=-8.5)
        if 15 <= k <= 35:
            f = (k - 15) / 20.0
            env.set_equipment_drift(
                mv_eff=1.0 + np.array([-0.62, 2.20, -0.68]) * f,
                mv_slew_mult=1.0 - np.array([0.0, 0.0, 0.50]) * f,
                mv_delay=np.round(np.array([3, 4, 4]) * f).astype(np.int64),
            )

    def _ep4_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if 15 <= k < 80:
            sp[1] = 27.5   # Pressure -1.6 bar
            sp[2] = 79.2   # Temp +3.8 C
        elif k >= 80:
            sp[1] = 30.7   # Pressure +1.6 bar
            sp[2] = 72.3   # Temp -3.1 C
        return sp

    def _ep4_dist(k: int, env: DwsimCstrEnv) -> None:
        if 15 <= k <= 35:
            f = (k - 15) / 20.0
            env.set_equipment_drift(
                mv_eff=1.0 + np.array([-0.62, 2.30, -0.66]) * f,
                mv_slew_mult=1.0 - np.array([0.50, 0.0, 0.45]) * f,
                mv_delay=np.round(np.array([3, 4, 4]) * f).astype(np.int64),
            )

    def _ep5_dist(k: int, env: DwsimCstrEnv) -> None:
        if k == 15:
            env.set_disturbances(prod_p_delta_bar=+3.2)
        elif k == 80:
            env.set_disturbances(prod_p_delta_bar=-2.8)
        if 15 <= k <= 35:
            f = (k - 15) / 20.0
            env.set_equipment_drift(
                mv_eff=1.0 + np.array([2.20, -0.64, -0.60]) * f,
                mv_slew_mult=1.0 - np.array([0.0, 0.60, 0.0]) * f,
                mv_delay=np.round(np.array([4, 3, 3]) * f).astype(np.int64),
            )

    def _ep6_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if 15 <= k < 60:
            sp[0] = 69.5
            sp[2] = 77.8
        elif 60 <= k < 105:
            sp[0] = 56.5
            sp[1] = 27.8
            sp[2] = 73.8
        elif k >= 105:
            sp[0] = 66.5
            sp[1] = 30.2
            sp[2] = 78.8
        return sp

    def _ep6_dist(k: int, env: DwsimCstrEnv) -> None:
        if k == 15:
            env.set_disturbances(feed_p_delta_bar=+3.2, feed_t_delta_c=+5.5)
        elif k == 60:
            env.set_disturbances(feed_p_delta_bar=-2.8, feed_t_delta_c=-6.5, prod_p_delta_bar=+2.2)
        elif k == 105:
            env.set_disturbances(feed_p_delta_bar=+2.2, feed_t_delta_c=+4.5, prod_p_delta_bar=-1.8)
        if 15 <= k <= 40:
            f = (k - 15) / 25.0
            env.set_equipment_drift(
                mv_eff=1.0 + np.array([2.25, -0.62, -0.66]) * f,
                mv_slew_mult=1.0 - np.array([0.0, 0.55, 0.45]) * f,
                mv_delay=np.round(np.array([4, 3, 4]) * f).astype(np.int64),
            )

    return [
        EpisodeSpec("ep1_throughput_grade_wear", steps, 15, 2001, _ep1_sp, _ep1_dist, "Throughput/Temp grade shift + V-01/V-02 valve wear & jacket fouling"),
        EpisodeSpec("ep2_feed_P_surge_fouling", steps, 15, 2002, _const_sp, _ep2_dist, "Feed pressure surge + valve erosion/fouling & sluggish outlet valve"),
        EpisodeSpec("ep3_feed_T_exotherm_drift", steps, 15, 2003, _const_sp, _ep3_dist, "Feed temperature exotherm + severe jacket UA drift & nonlinear trim"),
        EpisodeSpec("ep4_P_T_mimo_trim_drift", steps, 15, 2004, _ep4_sp, _ep4_dist, "Pressure/Temp MIMO SP + all-channel trim & capacity mismatch"),
        EpisodeSpec("ep5_backpressure_sluggish", steps, 15, 2005, _const_sp, _ep5_dist, "Downstream back-pressure swing + V-02 plugging & slew degradation"),
        EpisodeSpec("ep6_combined_mismatch", steps, 15, 2006, _ep6_sp, _ep6_dist, "3-segment feed P/T + back-pressure + MIMO SP + severe equipment drift"),
    ]
