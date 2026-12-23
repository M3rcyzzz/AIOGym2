"""Heat-integrated exothermic CSTR with Feed-Effluent Heat Exchanger (FEHE) and bypass.

Mechanistic energy-integrated reactor network following Tyreus & Luyben (1993) and
Luyben, Tyreus & Luyben (1998): cold feed is preheated by hot reactor effluent in a
3-cell counter-current FEHE with a cold-side bypass valve, passes through a trim
preheater, and reacts via exothermic consecutive kinetics (A -> B -> C, E2 > E1) in a
jacket-cooled CSTR whose hot effluent closes the thermal positive-feedback loop.

Key dynamic features:
  - Strong positive thermal feedback through the FEHE: amplifies disturbances, slows the
    snowball thermal mode, and creates thermal runaway / extinction multiplicity when the
    bypass closes or preheat rises into the unstable ignition branch.
  - Consecutive kinetics (E2 > E1) yield an interior peak in desired product concentration
    C_B near T_r ~ 402 K, producing genuine steady-state gain sign reversal across normal
    operating temperatures.
  - Safety shutdown interlock (`trip=`) on reactor runaway overtemperature and blowout /
    extinction undertemperature.

Units: m3, kmol, kJ, K, model time in minutes (`time_unit=60.0`), `dt=15.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
import math

from hflash.engine.expr import clamp, exp, maximum
from hflash.engine.solver import Plant

INF = float('inf')

# Reactor & fluid physical properties
V_R = 4.0                # CSTR liquid volume, m3
V_J = 0.80               # cooling jacket volume, m3
RHO_CP = 3500.0          # process fluid volumetric heat capacity, kJ / (m3 K)
RHO_CP_W = 4186.0        # jacket cooling water volumetric heat capacity, kJ / (m3 K)
T_CW_IN = 320.0          # cooling water supply temperature, K (47 degC tempered water)

# Consecutive exothermic Arrhenius kinetics: A -> B (desired) -> C (over-reaction)
# Peak C_B occurs near T_r ~ 396 K: positive dC_B/dQ_pre at nominal (~370 K), reversing to
# negative dC_B/dQ_pre above ~400 K (genuine steady-state gain sign reversal).
E1_R = 6000.0            # K
E2_R = 8800.0            # K
K10 = 0.45 * math.exp(E1_R / 396.0)    # 1/min (k1 = 0.45 /min at 396 K)
K20 = 0.14 * math.exp(E2_R / 396.0)    # 1/min (k2 = 0.14 /min at 396 K)
DH1 = 8.0e4              # exothermic heat of reaction A -> B, kJ/kmol
DH2 = 9.8e4              # exothermic heat of reaction B -> C, kJ/kmol

# 3-cell counter-current FEHE & CSTR jacket sizing
# Strong positive thermal feedback through FEHE: locally stable at nominal with full-rank
# 3x3 controllability on (T_r, T_in, Th_out), gain-reversing C_B yield, and runaway/extinction trips.
N_HEX = 3
V_HEX_C = 0.45           # cold-side holdup per FEHE cell, m3
V_HEX_H = 0.45           # hot-side holdup per FEHE cell, m3
UA_HEX_NOM = 4200.0      # total FEHE overall conductance, kJ / (min K)
UA_J_NOM = 1600.0        # CSTR jacket conductance at nominal coolant flow, kJ / (min K)


def heat_rxn():
    """Heat-integrated FEHE + exothermic consecutive CSTR: reactor temperature, reactor
    inlet temperature, and FEHE hot-effluent outlet temperature controlled by FEHE bypass
    fraction, trim preheater duty, and jacket cooling water flow."""
    P = Plant('heat_rxn', dt=15.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (3)
    u_byp = P.mv('u_byp', 0.0, 0.85, 0.05, 0.30, unit='frac')            # FEHE cold-side bypass fraction
    Q_pre = P.mv('Q_pre', 0.0, 260000.0, 8000.0, 115000.0, unit='kJ/min')  # trim preheater duty, kJ/min
    F_cw = P.mv('F_cw', 0.15, 3.50, 0.15, 1.10, unit='m3/min')             # CSTR jacket coolant flow, m3/min

    # ---- Loads / disturbances (3)
    F_feed = P.load('F_feed', 1.0, 0.75, 1.25, measured=True, unit='m3/min')  # fresh feed flow, m3/min
    C_A0 = P.load('C_A0', 2.0, 1.70, 2.30, unit='kmol/m3')                     # feed conc of A, kmol/m3
    T_f0 = P.load('T_f0', 310.0, 295.0, 328.0, unit='K')                 # cold feed temperature, K

    # ---- Parameters (3)
    ua_hex = P.param('ua_hex', 1.0, 0.70, 1.15)             # FEHE fouling factor
    act = P.param('act', 1.0, 0.85, 1.15)                   # catalyst activity factor
    ua_j = P.param('ua_j', 1.0, 0.72, 1.12)                 # reactor jacket fouling factor

    # ---- States (10 ODE states, initialized near exact steady state)
    C_A = P.state('C_A', 1.2330, lo=1e-5, hi=3.5, scale=0.3)
    C_B = P.state('C_B', 0.6861, lo=0.0, hi=2.5, scale=0.2)
    T_r = P.state('T_r', 370.05, lo=295.0, hi=540.0, scale=15.0)
    T_j = P.state('T_j', 332.91, lo=290.0, hi=490.0, scale=10.0)
    Tc = [P.state(f'Tc{i + 1}', x0, lo=285.0, hi=520.0, scale=15.0)
          for i, x0 in enumerate((322.97, 334.53, 344.83))]
    Th = [P.state(f'Th{i + 1}', x0, lo=285.0, hi=540.0, scale=15.0)
          for i, x0 in enumerate((345.67, 354.75, 362.84))]

    # ---- Counter-current 3-cell FEHE with cold-side bypass
    byp = clamp(u_byp, 0.0, 0.95)
    F_cold = maximum(F_feed * (1.0 - byp), 0.05)
    # Slight flow dependence of heat exchanger film coefficient
    ua_cell = (ua_hex * UA_HEX_NOM / float(N_HEX)) * ((F_cold / 0.70) ** 0.30)

    for i in range(N_HEX):
        q_i = (ua_cell * (Th[i] - Tc[i])).held
        tc_in = T_f0 if i == 0 else Tc[i - 1]
        th_in = T_r if i == N_HEX - 1 else Th[i + 1]
        P.der(Tc[i], (F_cold * RHO_CP * (tc_in - Tc[i]) + q_i) / (V_HEX_C * RHO_CP))
        P.der(Th[i], (F_feed * RHO_CP * (th_in - Th[i]) - q_i) / (V_HEX_H * RHO_CP))

    # Bypass remix + trim preheater -> reactor inlet temperature T_in
    T_mix = byp * T_f0 + (1.0 - byp) * Tc[-1]
    T_in = (T_mix + Q_pre / maximum(F_feed * RHO_CP, 500.0)).held

    # ---- Exothermic consecutive CSTR (A -> B -> C)
    k1 = act * K10 * exp(-E1_R / T_r)
    k2 = act * K20 * exp(-E2_R / T_r)
    r1 = (k1 * C_A).held
    r2 = (k2 * C_B).held

    P.der(C_A, (F_feed / V_R) * (C_A0 - C_A) - r1)
    P.der(C_B, -(F_feed / V_R) * C_B + r1 - r2)

    Q_rxn = V_R * (r1 * DH1 + r2 * DH2)
    ua_j_eff = ua_j * UA_J_NOM * (F_cw / 1.10) ** 0.35
    Q_cool = (ua_j_eff * (T_r - T_j)).held
    P.der(T_r, (F_feed / V_R) * (T_in - T_r) + (Q_rxn - Q_cool) / (V_R * RHO_CP))
    P.der(T_j, (F_cw / V_J) * (T_CW_IN - T_j) + Q_cool / (V_J * RHO_CP_W))

    # ---- Outputs & safety interlocks
    P.out('T_r', T_r, range=(330.0, 455.0), band=1.0, track=True, target=(352.0, 422.0),
          lo=342.0, hi=438.0, trip=(334.0, 455.0), unit='K')
    P.out('T_in', T_in, range=(325.0, 415.0), band=1.0, track=True, target=(345.0, 395.0),
          lo=330.0, hi=408.0, unit='K')
    P.out('Th_out', Th[0], range=(315.0, 415.0), band=1.5, track=True, target=(330.0, 385.0),
          hi=400.0, unit='K')
    P.out('C_B', C_B, range=(0.15, 0.95), band=0.015, lo=0.20, unit='kmol/m3')
    P.out('C_A', C_A, range=(0.05, 1.90), band=0.03, unit='kmol/m3')
    P.out('F_feed', F_feed, range=(0.70, 1.30), band=0.02, dv=True, unit='m3/min')
    return P
