"""NeqSim 3.30.0 Two-Stage High-Pressure Oil-Gas Separation & Stabilization Train (5 CV x 5 MV).

Real Equinor NeqSim multiphase SRK thermodynamics + hydraulic valve pressure-flow network:
  Feed (10-component live rich gas/crude, 65 bara, 55 C, 40 t/h)
    -> Wellhead Choke Valve (external disturbance)
    -> HP Separator (45 bara, 50% level, D=2.0m, L=6.0m)
        -> HP Gas Valve  (MV0: controls HP Pressure P1)
        -> HP Liq Valve  (MV1: controls HP Level L1, feeds LP train -> strong cross-stage coupling)
    -> Inter-stage Heater (MV4: controls LP Temperature T2)
    -> LP Separator (12 bara, 50% level, 50 C, D=1.8m, L=5.0m)
        -> LP Gas Valve  (MV2: controls LP Pressure P2)
        -> LP Liq Valve  (MV3: controls LP Level L2)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from experiments.external_dynamics.harness import EpisodeSpec, ExternalEnv, PlantConfig


def _extval_dir() -> Path:
    return Path(os.environ.get("AIOGYM_EXTVAL_DIR", str(Path.home() / ".cache" / "aiogym-extval")))


def ensure_java_home() -> None:
    if os.environ.get("JAVA_HOME"):
        return
    jdk_root = _extval_dir() / "jdk"
    if not jdk_root.is_dir():
        return
    # Support both macOS (Contents/Home/bin/java) and Linux (jdk-21.../bin/java)
    for java_bin in sorted(jdk_root.rglob("bin/java")):
        if java_bin.is_file():
            os.environ["JAVA_HOME"] = str(java_bin.parent.parent)
            return


def plant_provenance() -> dict[str, Any]:
    ensure_java_home()
    import importlib.metadata

    try:
        ver = importlib.metadata.version("neqsim")
    except Exception:
        ver = "unknown"
    return {
        "simulator": "NeqSim",
        "version": ver,
        "plant_key": "neqsim",
    }


def _build_neqsim_flowsheet():
    ensure_java_home()
    from neqsim import jneqsim
    from neqsim.thermo import fluid

    PS = jneqsim.process.processmodel.ProcessSystem
    Stream = jneqsim.process.equipment.stream.Stream
    Separator = jneqsim.process.equipment.separator.Separator
    ThrottlingValve = jneqsim.process.equipment.valve.ThrottlingValve
    Heater = jneqsim.process.equipment.heatexchanger.Heater

    f = fluid("srk")
    comp = [
        ("nitrogen", 0.01),
        ("CO2", 0.02),
        ("methane", 0.58),
        ("ethane", 0.10),
        ("propane", 0.08),
        ("i-butane", 0.03),
        ("n-butane", 0.05),
        ("n-pentane", 0.05),
        ("n-heptane", 0.04),
        ("n-decane", 0.04),
    ]
    for c, z in comp:
        f.addComponent(c, z)
    f.setMixingRule("classic")
    f.setTemperature(55.0, "C")
    f.setPressure(65.0, "bara")

    feed = Stream("feed", f)
    feed.setFlowRate(40000.0, "kg/hr")

    inlet_v = ThrottlingValve("inlet_valve", feed)
    inlet_v.setOutletPressure(45.0, "bara")
    inlet_v.setPercentValveOpening(50.0)

    hp_sep = Separator("HP_sep", inlet_v.getOutletStream())
    hp_sep.setInternalDiameter(2.0)
    hp_sep.setSeparatorLength(6.0)
    hp_sep.setLiquidLevel(0.5)

    hp_gas_v = ThrottlingValve("HP_gas_valve", hp_sep.getGasOutStream())
    hp_gas_v.setOutletPressure(30.0, "bara")
    hp_gas_v.setPercentValveOpening(50.0)

    hp_liq_v = ThrottlingValve("HP_liq_valve", hp_sep.getLiquidOutStream())
    hp_liq_v.setOutletPressure(12.0, "bara")
    hp_liq_v.setPercentValveOpening(50.0)

    lp_heater = Heater("LP_heater", hp_liq_v.getOutletStream())
    lp_heater.setOutTemperature(50.0, "C")

    lp_sep = Separator("LP_sep", lp_heater.getOutletStream())
    lp_sep.setInternalDiameter(1.8)
    lp_sep.setSeparatorLength(5.0)
    lp_sep.setLiquidLevel(0.5)

    lp_gas_v = ThrottlingValve("LP_gas_valve", lp_sep.getGasOutStream())
    lp_gas_v.setOutletPressure(5.0, "bara")
    lp_gas_v.setPercentValveOpening(50.0)

    lp_liq_v = ThrottlingValve("LP_liq_valve", lp_sep.getLiquidOutStream())
    lp_liq_v.setOutletPressure(2.0, "bara")
    lp_liq_v.setPercentValveOpening(50.0)

    ps = PS()
    for u in (feed, inlet_v, hp_sep, hp_gas_v, hp_liq_v, lp_heater, lp_sep, lp_gas_v, lp_liq_v):
        ps.add(u)
    ps.run()

    q_ss_kw = float(lp_heater.getDuty()) / 1000.0
    lp_heater.setDuty(q_ss_kw * 1000.0)
    for u in (inlet_v, hp_sep, hp_gas_v, hp_liq_v, lp_heater, lp_sep, lp_gas_v, lp_liq_v):
        u.setCalculateSteadyState(False)

    units = dict(
        feed=feed,
        inlet_v=inlet_v,
        hp_sep=hp_sep,
        hp_gas_v=hp_gas_v,
        hp_liq_v=hp_liq_v,
        lp_heater=lp_heater,
        lp_sep=lp_sep,
        lp_gas_v=lp_gas_v,
        lp_liq_v=lp_liq_v,
        q_ss_kw=q_ss_kw,
    )
    return ps, units


class NeqSimOilGasEnv(ExternalEnv):
    """Two-stage HP/LP oil-gas separation dynamic environment backed by NeqSim 3.30.0."""

    disturbance_dim: int = 3

    def __init__(self, dt: float = 5.0, substeps: int = 2):
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.ps = None
        self.u: dict[str, Any] = {}
        self._choke_pct: float = 50.0
        self._feed_p_bara: float = 65.0
        self._feed_t_c: float = 55.0
        # Initialize once to read exact steady-state Q_ss_kw
        ps, units = _build_neqsim_flowsheet()
        self.ps, self.u = ps, units
        q_ss = float(units["q_ss_kw"])  # ~196.29 kW
        y0 = self._read_y()
        self.config = PlantConfig(
            name="NeqSim_TwoStage_OilGas_5x5",
            simulator="NeqSim 3.30.0 (SRK EOS, multiphase dynamic)",
            dt=self.dt,
            cv_names=("HP_P", "HP_L", "LP_P", "LP_L", "LP_T"),
            cv_units=("bara", "frac", "bara", "frac", "C"),
            mv_names=("HP_gas_v", "HP_liq_v", "LP_gas_v", "LP_liq_v", "LP_heat_kW"),
            mv_units=("%", "%", "%", "%", "kW"),
            y0=y0.copy(),
            u0=np.array([50.0, 50.0, 50.0, 50.0, q_ss], dtype=np.float64),
            cv_band=np.array([0.40, 0.015, 0.25, 0.015, 0.40], dtype=np.float64),
            cv_lo=np.array([41.0, 0.35, 10.0, 0.35, 45.0], dtype=np.float64),
            cv_hi=np.array([49.0, 0.65, 14.0, 0.65, 55.0], dtype=np.float64),
            cv_tracked=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            cv_zone=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            cv_integ=np.array([False, True, False, True, False], dtype=bool),
            cv_priority=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            cv_noise_std=np.array([0.04, 0.0015, 0.025, 0.0015, 0.04], dtype=np.float64),
            cv_trip_lo=np.array([33.0, 0.08, 6.0, 0.08, 25.0], dtype=np.float64),
            cv_trip_hi=np.array([58.0, 0.92, 19.0, 0.92, 80.0], dtype=np.float64),
            mv_lo=np.array([5.0, 5.0, 5.0, 5.0, 0.0], dtype=np.float64),
            mv_hi=np.array([95.0, 95.0, 95.0, 95.0, 3.0 * q_ss], dtype=np.float64),
            mv_slew=np.array([5.0, 5.0, 5.0, 5.0, 0.15 * q_ss], dtype=np.float64),
            pairing=(0, 1, 2, 3, 4),
            gain_sign=np.array([-1.0, -1.0, -1.0, -1.0, +1.0], dtype=np.float64),
        )

    def _read_y(self) -> np.ndarray:
        return np.array(
            [
                float(self.u["hp_sep"].getPressure("bara")),
                float(self.u["hp_sep"].getLiquidLevel()),
                float(self.u["lp_sep"].getPressure("bara")),
                float(self.u["lp_sep"].getLiquidLevel()),
                float(self.u["lp_sep"].getTemperature("C")),
            ],
            dtype=np.float64,
        )

    def reset(self) -> np.ndarray:
        self.ps, self.u = _build_neqsim_flowsheet()
        self._choke_pct = 50.0
        self._feed_p_bara = 65.0
        self._feed_t_c = 55.0
        return self._read_y()

    def current_disturbance(self) -> np.ndarray:
        """Normalized causal external disturbance vector [choke, feed_P, feed_T] (privileged oracle only)."""
        return np.array(
            [
                (self._choke_pct - 50.0) / 10.0,
                (self._feed_p_bara - 65.0) / 5.0,
                (self._feed_t_c - 55.0) / 5.0,
            ],
            dtype=np.float64,
        )

    def apply_disturbance_step(self, idx: int, step_val: float = 1.0) -> None:
        if idx == 0:
            self.set_wellhead(choke_pct=50.0 + 10.0 * float(step_val))
        elif idx == 1:
            self.set_wellhead(p_bara=65.0 + 5.0 * float(step_val))
        elif idx == 2:
            self.set_wellhead(t_c=55.0 + 5.0 * float(step_val))
        else:
            raise IndexError(f"NeqSim disturbance idx={idx} out of range (0..2)")

    def set_wellhead(self, *, choke_pct: float | None = None, p_bara: float | None = None, t_c: float | None = None):
        if choke_pct is not None:
            self._choke_pct = float(choke_pct)
            self.u["inlet_v"].setPercentValveOpening(self._choke_pct)
        if p_bara is not None:
            self._feed_p_bara = float(p_bara)
            self.u["feed"].setPressure(self._feed_p_bara, "bara")
        if t_c is not None:
            self._feed_t_c = float(t_c)
            self.u["feed"].setTemperature(self._feed_t_c, "C")

    def step(self, u: np.ndarray) -> tuple[np.ndarray, bool, str]:
        try:
            self.u["hp_gas_v"].setPercentValveOpening(float(u[0]))
            self.u["hp_liq_v"].setPercentValveOpening(float(u[1]))
            self.u["lp_gas_v"].setPercentValveOpening(float(u[2]))
            self.u["lp_liq_v"].setPercentValveOpening(float(u[3]))
            self.u["lp_heater"].setDuty(float(u[4]) * 1000.0)
            sub_dt = self.dt / self.substeps
            for _ in range(self.substeps):
                self.ps.runTransient(sub_dt)
            y = self._read_y()
            if not np.all(np.isfinite(y)):
                return y, True, "non-finite NeqSim state"
            return y, False, ""
        except Exception as e:
            return np.full(5, np.nan), True, repr(e)


def neqsim_episodes(steps: int = 180) -> list[EpisodeSpec]:
    """Six paired multi-objective oil-gas industrial episodes (15 min each at dt=5s)."""

    def _const_sp(k: int, y0: np.ndarray) -> np.ndarray:
        return y0.copy()

    def _ep1_dist(k: int, env: NeqSimOilGasEnv) -> None:
        if k == 15:
            env.set_wellhead(choke_pct=68.0)
        elif k == 95:
            env.set_wellhead(choke_pct=38.0)

    def _ep2_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if 15 <= k < 95:
            sp[0] = 43.0   # HP P -2 bar
            sp[2] = 13.0   # LP P +1 bar
            sp[4] = 52.0   # LP T +2 C
        elif k >= 95:
            sp[0] = 46.5   # HP P +1.5 bar
            sp[2] = 11.0   # LP P -1 bar
            sp[4] = 48.0   # LP T -2 C
        return sp

    def _ep3_dist(k: int, env: NeqSimOilGasEnv) -> None:
        if k == 15:
            env.set_wellhead(p_bara=72.0, t_c=62.0)
        elif k == 95:
            env.set_wellhead(p_bara=58.0, t_c=47.0)

    def _ep4_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if 15 <= k < 95:
            sp[1] = 0.56   # HP L +6%
            sp[3] = 0.44   # LP L -6%
        elif k >= 95:
            sp[1] = 0.45
            sp[3] = 0.55
        return sp

    def _ep4_dist(k: int, env: NeqSimOilGasEnv) -> None:
        if k == 15:
            env.set_wellhead(choke_pct=62.0)
        elif k == 95:
            env.set_wellhead(choke_pct=42.0)

    def _ep5_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if k >= 30:
            sp[4] = 47.5
        return sp

    def _ep5_dist(k: int, env: NeqSimOilGasEnv) -> None:
        # Smooth turndown ramp from k=15..65 (choke 50 -> 32%, T 55 -> 46 C)
        if 15 <= k <= 65:
            frac = (k - 15) / 50.0
            env.set_wellhead(choke_pct=50.0 - 18.0 * frac, t_c=55.0 - 9.0 * frac)

    def _ep6_sp(k: int, y0: np.ndarray) -> np.ndarray:
        sp = y0.copy()
        if 15 <= k < 70:
            sp[0] = 43.5
            sp[2] = 12.8
            sp[4] = 51.5
        elif 70 <= k < 125:
            sp[0] = 46.5
            sp[2] = 11.2
            sp[4] = 48.5
        elif k >= 125:
            sp[0] = 44.0
            sp[2] = 12.2
            sp[4] = 50.5
        return sp

    def _ep6_dist(k: int, env: NeqSimOilGasEnv) -> None:
        if k == 15:
            env.set_wellhead(choke_pct=65.0, p_bara=70.0, t_c=60.0)
        elif k == 70:
            env.set_wellhead(choke_pct=40.0, p_bara=60.0, t_c=49.0)
        elif k == 125:
            env.set_wellhead(choke_pct=58.0, p_bara=67.0, t_c=57.0)

    return [
        EpisodeSpec("ep1_wellhead_surge", steps, 15, 1001, _const_sp, _ep1_dist, "Wellhead choke +36% surge then -44% drop"),
        EpisodeSpec("ep2_multivar_sp", steps, 15, 1002, _ep2_sp, lambda k, e: None, "Coordinated HP_P / LP_P / LP_T setpoint steps"),
        EpisodeSpec("ep3_feed_PT_upset", steps, 15, 1003, _const_sp, _ep3_dist, "Wellhead P (+7/-7 bar) & T (+7/-8 C) swing"),
        EpisodeSpec("ep4_level_shift_slug", steps, 15, 1004, _ep4_sp, _ep4_dist, "HP/LP level setpoint moves + feed choke slug"),
        EpisodeSpec("ep5_turndown_ramp", steps, 15, 1005, _ep5_sp, _ep5_dist, "Low-load turndown ramp (choke 50->32%, T 55->46 C)"),
        EpisodeSpec("ep6_combined_stress", steps, 15, 1006, _ep6_sp, _ep6_dist, "3-segment combined wellhead upsets + MIMO SP steps"),
    ]
