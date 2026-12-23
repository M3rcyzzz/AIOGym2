"""Coupled mixing & blending vessel with header-limited inner flow loops (4 MVs, 6 ODE states).

Clean-room MIT mechanistic thermal-concentration-inventory mixing tank where supervisory MVs
write regulatory flow setpoints (`F_hot_sp`, `F_cold_sp`, `F_out_sp`) and coil steam duty
(`Q_coil`). The cold-stream supply header pressure (`P_hdr`) dynamically limits achievable cold
flow via a square-root hydraulic capacity ceiling, creating genuine hard-constraint vs tracking
conflicts (protecting integrating tank level from drain/overflow trips may require sacrificing
tracked throughput `F_out`) and downstream flow saturation.

Units: m, m2, m3/h, kg/m3, K, kW, model time in minutes (`time_unit=60.0`), `dt=20.0` s.
100% clean-room MIT implementation from elementary mass/component/energy conservation laws.
"""
from hflash.engine.expr import clamp, maximum, sqrt
from hflash.engine.solver import Plant

INF = float('inf')

AREA = 2.4                  # tank cross-section area, m2
L_NOM = 1.60                # nominal liquid level, m (V = 3.84 m3)
RHO_CP = 4186.0             # liquid volumetric heat capacity, kJ/(m3 K)
C_HOT = 52.0                # concentrated stream solute conc, kg/m3
C_COLD = 4.0                # dilute stream solute conc, kg/m3
T_HOT_IN = 308.0            # hot-conc stream inlet temp, K
TAU_FLOW = 0.12             # inner flow-loop closed-loop time constant, min (7.2s)
TAU_COIL = 0.65             # heating coil thermal lag, min (39s)
UA_COIL = 42.0              # coil-to-liquid heat transfer conductance, kJ/(min K)
F_COLD_MAX_NOM = 22.0       # max cold flow at P_hdr=1.0, m3/h


def mixing_tank_cascade():
    """4-MV coupled mixing vessel with header-limited inner flow saturation and level trips."""
    P = Plant('mixing_tank_cascade', dt=20.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Nominal steady state:
    # F_hot = 7.0 m3/h, F_cold = 13.0 m3/h -> F_out = 20.0 m3/h
    # C_nom = (7*52 + 13*4) / 20 = 416 / 20 = 20.8 kg/m3
    # T_in_mix = (7*308 + 13*293) / 20 = (2156 + 3809)/20 = 298.25 K
    # T_nom = 333.0 K -> Q_need = (20/60) * 4186 * (333 - 298.25) = 48487.83 kJ/min = 808.13 kW
    # T_coil_nom = 333.0 + 48487.83 / 42.0 = 1487.47 -> scale UA_COIL higher (420 kJ/min K) -> T_coil = 448.45 K

    # ---- Manipulated variables (4: regulatory flow SPs in m3/h + steam duty in kW)
    F_hot_sp = P.mv('F_hot_sp', 1.5, 18.0, 0.9, 7.0, unit='m3/h')
    F_cold_sp = P.mv('F_cold_sp', 1.5, 30.0, 1.5, 13.0, unit='m3/h')
    F_out_sp = P.mv('F_out_sp', 4.0, 32.0, 1.5, 20.0, unit='m3/h')
    Q_coil = P.mv('Q_coil', 100.0, 1600.0, 70.0, 808.13, unit='kW')

    # ---- Loads / disturbances (2)
    P_hdr = P.load('P_hdr', 1.00, 0.55, 1.25, measured=True, unit='1')  # cold supply header pressure ratio
    T_cold_in = P.load('T_cold_in', 293.0, 286.0, 301.0, unit='K')      # cold inlet temperature, K

    # ---- Parameters (2)
    ua_c = P.param('ua_c', 1.0, 0.80, 1.15)                   # coil fouling factor
    c_hot_f = P.param('c_hot_f', 1.0, 0.88, 1.12)             # hot stream conc drift factor

    # ---- States (6 ODE states)
    L = P.state('L', L_NOM, lo=0.10, hi=3.20, scale=0.35)
    C_s = P.state('C_s', 20.8, lo=2.0, hi=55.0, scale=2.5)
    T_m = P.state('T_m', 333.0, lo=285.0, hi=375.0, scale=4.0)
    T_coil = P.state('T_coil', 448.447, lo=310.0, hi=580.0, scale=20.0)
    f_cold = P.state('f_cold', 13.0, lo=0.5, hi=32.0, scale=2.5)
    f_out = P.state('f_out', 20.0, lo=1.0, hi=34.0, scale=2.5)

    # Hydraulic capacity ceiling on cold inner loop (drops with sqrt(P_hdr): at P_hdr=0.55, max=16.3 < peak demand!)
    f_cold_cap = (F_COLD_MAX_NOM * sqrt(maximum(P_hdr, 0.04))).held
    f_cold_tgt = clamp(F_cold_sp, 0.5, f_cold_cap)

    P.der(f_cold, (f_cold_tgt - f_cold) / TAU_FLOW)
    P.der(f_out, (F_out_sp - f_out) / TAU_FLOW)

    # Convert m3/h -> m3/min; gravity-assisted discharge follows Torricelli head sqrt(L/L_NOM)
    qh = F_hot_sp / 60.0
    qc = f_cold / 60.0
    f_out_eff = (f_out * sqrt(maximum(L, 0.05) / L_NOM)).held
    qo = f_out_eff / 60.0
    vol = maximum(AREA * L, 0.30)

    q_tr = (ua_c * 420.0 * (T_coil - T_m)).held               # kJ/min
    q_stm = Q_coil * 60.0                                     # kW -> kJ/min

    P.der(L, (qh + qc - qo) / AREA)
    P.der(C_s, (qh * (c_hot_f * C_HOT - C_s) + qc * (C_COLD - C_s)) / vol)
    P.der(T_m, (qh * (T_HOT_IN - T_m) + qc * (T_cold_in - T_m)) / vol + q_tr / (vol * RHO_CP))
    P.der(T_coil, (q_stm - q_tr) / (420.0 * TAU_COIL))

    # Cold-header saturation headroom (m3/h): approaches 0 when cold loop pins against header pressure limit
    hdr_margin = f_cold_cap - f_cold

    # ---- Outputs & safety interlocks (5 CVs + 1 measured DV = 6; 4 tracked for 4 MVs)
    P.out('T_m', T_m, range=(305.0, 360.0), band=0.8, track=True, target=(324.0, 342.0), unit='K')
    P.out('C_s', C_s, range=(8.0, 40.0), band=0.6, track=True, target=(16.0, 26.0), unit='kg/m3')
    P.out('F_out', f_out_eff, range=(4.0, 32.0), band=0.4, track=True, target=(15.0, 24.0), unit='m3/h')
    P.out('L', L, range=(0.15, 3.10), band=0.06, track=True, target=(1.40, 1.80),
          lo=1.25, hi=1.95, trip=(0.25, 2.95), unit='m')
    P.out('hdr_margin', hdr_margin, range=(-2.0, 24.0), band=0.5, lo=0.2, hi=24.0, unit='m3/h')
    P.out('P_hdr', P_hdr, range=(0.20, 1.30), band=0.10, dv=True, unit='1')
    return P
