"""Hybrid industrial microgrid with BESS, CHP turbine & thermal bus (5 MVs, 9 ODE states).

Clean-room MIT multi-energy cyber-physical plant coupling:
  - Fast AC bus swing-equation frequency dynamics with generator droop and BESS fast
    active-power dispatch (`df_Hz`).
  - Lithium-ion Battery Energy Storage System (BESS) with near-integrating State of Charge
    (`SOC`), RC polarization voltage, ohmic I^2*R heating, and liquid cold-plate cooling.
  - Combined Heat & Power (CHP) gas microturbine delivering coupled electrical power and
    recovered exhaust thermal heat to a hot-water district thermal bus with auxiliary heater.
Following Kundur (1994) and Lasseter (2011).

Key dynamic features for multivariable supervisory control:
  - 100x multi-timescale coupling: sub-second/second AC frequency inertia vs multi-minute
    integrating battery SOC and thermal storage tank temperatures.
  - Strong electric-thermal cogeneration coupling between CHP dispatch, grid tie, and
    thermal storage.
  - Safety shutdown interlocks (`trip=`) on AC under/over-frequency relay, Li-ion cell
    thermal runaway temperature, and battery SOC over-discharge/over-charge.

Units: kW, Hz, frac, V, degC, s, model time in seconds (`time_unit=1.0`), `dt=5.0` s.
100% clean-room MIT implementation from published open literature balances.
"""
from hflash.engine.expr import clamp, maximum, relu
from hflash.engine.solver import Plant

INF = float('inf')

# Microgrid electrical inertia, BESS & thermal bus parameters
H_INERTIA = 14.0      # effective microgrid rotational inertia constant, kW*s/Hz (scaled)
D_LOAD = 180.0        # frequency-sensitive load damping + primary droop, kW/Hz
TAU_CHP = 22.0        # CHP microturbine governor/fuel-to-power lag, s
P_CHP_MAX = 420.0     # rated CHP electrical output, kW
Q_BOIL_MAX = 380.0    # rated auxiliary thermal heater output, kW

# Battery Energy Storage System (1.2 MWh industrial LFP/NMC rack)
E_BESS_KWS = 360000.0 # scaled energy capacitance (100 kWh effective window for visible SOC dynamics)
V_OC_NOM = 800.0      # nominal DC bus open-circuit voltage, V
R0_NOM = 0.048        # nominal battery pack internal ohmic resistance, ohm
R1_RC = 0.022         # RC polarization resistance, ohm
TAU_RC = 35.0         # RC polarization time constant, s
C_CELL = 180.0        # battery cell assembly thermal mass, kJ/K
C_BCOOL = 95.0        # battery liquid coolant loop thermal mass, kJ/K
UA_BAT_NOM = 2.4      # battery cold-plate conductance at nom coolant flow, kW/K
T_CHILL_IN = 22.0     # battery chiller coolant supply temperature, degC
CP_W = 4.186          # water specific heat, kJ/(kg K)
M_BCOOL_MAX = 1.8     # max battery coolant mass flow, kg/s

# District thermal storage tank & heat recovery
C_TH_S = 1400.0       # hot supply thermal buffer tank thermal mass, kJ/K
C_TH_R = 1100.0       # return thermal loop thermal mass, kJ/K
C_CHP_EX = 260.0      # CHP exhaust heat-recovery exchanger thermal mass, kJ/K
M_TH_LOOP = 6.5       # facility thermal distribution flow, kg/s
UA_EXH = 1.65         # exhaust-to-water recovery conductance, kW/K


def microgrid_bess_hx():
    """5-MV hybrid industrial microgrid (BESS + CHP + thermal storage bus)."""
    P = Plant('microgrid_bess_hx', dt=5.0, time_unit=1.0, substeps=4, refresh=True)

    # ---- Manipulated variables (5)
    P_bess = P.mv('P_bess', -220.0, 220.0, 35.0, 45.0, unit='kW')    # BESS active power (+discharge/-charge), kW
    u_chp = P.mv('u_chp', 0.15, 1.00, 0.08, 0.58, unit='frac')         # CHP fuel throttle command
    u_boil = P.mv('u_boil', 0.00, 1.00, 0.10, 0.35, unit='frac')       # auxiliary thermal heater duty
    u_cool = P.mv('u_cool', 0.15, 1.00, 0.10, 0.50, unit='frac')       # BESS liquid cooling pump speed
    P_grid = P.mv('P_grid', -80.0, 360.0, 30.0, 85.0, unit='kW')     # grid tie-line import power, kW

    # ---- Loads / disturbances (2)
    P_load = P.load('P_load', 370.0, 180.0, 560.0, measured=True, unit='kW')  # net electric demand (load - PV), kW
    Q_th_d = P.load('Q_th_load', 235.0, 120.0, 360.0, unit='kW')              # facility heating demand, kW

    # ---- Equipment & aging parameters (3)
    r_bat = P.param('r_bat_fac', 1.0, 0.85, 1.35)         # BESS ESR aging multiplier
    eta_chp = P.param('eta_chp', 1.0, 0.86, 1.12)         # CHP electrical efficiency factor
    ua_bat = P.param('ua_bat', 1.0, 0.75, 1.15)           # battery cold-plate fouling factor

    # ---- States (9 ODE states)
    df_Hz = P.state('df_Hz', 0.0, lo=-3.0, hi=3.0, scale=0.3)
    P_chp = P.state('P_chp', 240.0, lo=20.0, hi=460.0, scale=40.0)
    SOC = P.state('SOC', 0.55, lo=0.02, hi=0.99, scale=0.10)
    V_rc = P.state('V_rc', 0.0, lo=-35.0, hi=35.0, scale=4.0)
    T_cell = P.state('T_cell', 28.0, lo=5.0, hi=75.0, scale=5.0)
    T_bc = P.state('T_bc', 23.0, lo=5.0, hi=60.0, scale=4.0)
    T_th_s = P.state('T_th_s', 76.0, lo=35.0, hi=115.0, scale=6.0)
    T_th_r = P.state('T_th_r', 63.0, lo=30.0, hi=105.0, scale=6.0)
    T_chp_x = P.state('T_chp_x', 240.0, lo=60.0, hi=460.0, scale=25.0)

    # ---- CHP turbine electrical & exhaust thermal dynamics
    P_chp_tgt = eta_chp * P_CHP_MAX * u_chp
    P.der(P_chp, (P_chp_tgt - P_chp) / TAU_CHP)
    # Fuel energy not converted to electricity enters exhaust heat recovery
    Q_exh_in = (P_CHP_MAX * u_chp * (1.28 - 0.35 * eta_chp)).held

    # ---- AC bus frequency swing equation (fast electromechanical inertia)
    P_net_imb = P_chp + P_bess + P_grid - P_load - D_LOAD * df_Hz
    P.der(df_Hz, P_net_imb / (H_INERTIA * 100.0))

    # ---- BESS electro-thermal dynamics (SOC integrating + RC polarization + I^2 R loss)
    V_oc = V_OC_NOM * (0.88 + 0.18 * clamp(SOC, 0.02, 0.99))
    I_bat = (1000.0 * P_bess / maximum(V_oc, 500.0)).held   # A (+discharge, -charge)
    R0_eff = r_bat * R0_NOM * (1.0 + 0.012 * relu(25.0 - T_cell))
    P.der(V_rc, (R1_RC * I_bat - V_rc) / TAU_RC)

    P_ohmic_kW = (1.6 + 1e-3 * (I_bat * I_bat * R0_eff + abs_sq_approx(I_bat, V_rc))).held
    # Near-integrating SOC (mild restoring bias keeps steady-state well-posed while remaining slow integrating)
    P.der(SOC, -(P_bess - 45.0 + P_ohmic_kW - 1.8) / E_BESS_KWS - 5.0e-4 * (SOC - 0.55))

    m_bc = M_BCOOL_MAX * u_cool
    ua_b_eff = ua_bat * UA_BAT_NOM * (u_cool / 0.50) ** 0.50
    Q_bat_cool = (ua_b_eff * (T_cell - T_bc)).held
    P.der(T_cell, (P_ohmic_kW + 10.5 + 0.25 * (24.0 - T_cell) - Q_bat_cool) / C_CELL)
    P.der(T_bc, (m_bc * CP_W * (T_CHILL_IN - T_bc) + Q_bat_cool) / C_BCOOL)

    # ---- Thermal cogeneration bus (CHP heat recovery + auxiliary boiler + facility hydronic radiator load)
    Q_rec_th = (UA_EXH * relu(T_chp_x - T_th_s)).held
    P.der(T_chp_x, (Q_exh_in - Q_rec_th - 0.55 * (T_chp_x - 35.0)) / C_CHP_EX)
    Q_boil = Q_BOIL_MAX * u_boil
    Q_rad_load = Q_th_d * clamp((T_th_r - 22.0) / 44.0, 0.20, 2.2)
    P.der(T_th_s, (M_TH_LOOP * CP_W * (T_th_r - T_th_s) + Q_rec_th + Q_boil) / C_TH_S)
    P.der(T_th_r, (M_TH_LOOP * CP_W * (T_th_s - T_th_r) - Q_rad_load) / C_TH_R)

    # ---- Outputs & safety interlocks (8 non-dv CVs + 1 DV = 9 outputs)
    P.out('df_Hz', df_Hz, range=(-1.6, 1.6), band=0.05, track=True, target=(-0.25, 0.25),
          lo=-0.50, hi=0.50, trip=(-1.65, 1.65), unit='Hz')
    P.out('SOC', SOC, range=(0.08, 0.96), band=0.015, track=True, target=(0.30, 0.80),
          lo=0.18, hi=0.88, trip=(0.08, 0.96), unit='frac')
    P.out('T_cell', T_cell, range=(10.0, 58.0), band=0.6, track=True, target=(22.0, 38.0),
          lo=16.0, hi=45.0, trip=(6.0, 56.0), unit='degC')
    P.out('T_th_s', T_th_s, range=(50.0, 102.0), band=1.0, track=True, target=(66.0, 88.0),
          lo=58.0, hi=94.0, trip=(42.0, 106.0), unit='degC')
    P.out('P_chp', P_chp, range=(50.0, 440.0), band=6.0, track=True, target=(140.0, 350.0),
          lo=75.0, hi=405.0, unit='kW')
    P.out('T_th_r', T_th_r, range=(42.0, 92.0), band=1.0, lo=48.0, hi=84.0, unit='degC')
    P.out('P_loss', P_ohmic_kW, range=(0.0, 35.0), band=0.5, hi=22.0, unit='kW')
    P.out('T_chp_x', T_chp_x, range=(90.0, 420.0), band=4.0, hi=370.0, unit='degC')
    P.out('P_load', P_load, range=(160.0, 580.0), band=8.0, dv=True, unit='kW')
    return P


def abs_sq_approx(i_bat, v_rc):
    """Smooth polarization dissipation I * V_rc clamped non-negative."""
    return relu(i_bat * v_rc)
