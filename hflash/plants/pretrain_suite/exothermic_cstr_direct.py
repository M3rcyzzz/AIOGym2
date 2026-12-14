"""Open-loop unstable exothermic CSTR with direct coolant actuation (3 MVs, 5 ODE states).

Clean-room MIT mechanistic exothermic first-order CSTR (A -> B, Arrhenius kinetics) operated
at the middle open-loop unstable thermal equilibrium (dQ_gen/dT > dQ_rem/dT) WITHOUT an inner
reactor-temperature cascade loop, coupled with integrating liquid holdup balance.

Key dynamic features for multivariable supervisory control:
  - Genuine open-loop positive thermal eigenvalue (exponential runaway or extinction unless
    actively stabilized via direct jacket coolant actuation).
  - Reactor temperature is a zone CV with runaway/extinction safety interlocks (`trip=`),
    requiring proactive stabilizing action even while inside the nominal operating band.
  - Coupled integrating liquid holdup with drain/overflow safety interlocks.

Units: m3, m3/h, kmol/m3, K, model time in minutes (`time_unit=60.0`), `dt=20.0` s.
100% clean-room MIT implementation from published CSTR mass/energy balances (Uppal, Ray & Poore 1974).
"""
import math

from hflash.engine.expr import clamp, exp, maximum, sqrt
from hflash.engine.solver import Plant

INF = float('inf')

# Reactor geometry, physical properties & Arrhenius kinetics (chosen so T_nom = 355 K is open-loop unstable)
V_NOM = 1.25                 # nominal liquid volume, m3
V_J = 0.22                   # cooling jacket volume, m3
RHO_CP = 3800.0              # process fluid heat capacity, kJ/(m3 K)
RHO_CP_W = 4186.0            # cooling water heat capacity, kJ/(m3 K)
UA_NOM = 460.0               # jacket heat transfer conductance, kJ/(min K)
DH_RXN = 1.95e5              # exothermic heat of reaction (-dH), kJ/kmol
E_OVER_R = 9600.0            # activation temperature E/R, K
T_REF = 355.0                # unstable nominal reactor temperature, K
K_REF = 0.14                 # rate constant at T_REF, 1/min
K0 = K_REF * math.exp(E_OVER_R / T_REF)
T_CW_IN = 295.0              # cooling water inlet temperature, K


def exothermic_cstr_direct():
    """3-MV open-loop unstable exothermic CSTR with direct coolant flow and integrating level."""
    P = Plant('exothermic_cstr_direct', dt=20.0, time_unit=60.0, substeps=4, refresh=True, allow_unstable=True)

    # ---- Nominal steady state at T_r = 355 K, F = 0.15 m3/min (9.0 m3/h), C_Af = 2.2 kmol/m3:
    # C_A_nom = (F/V)*C_Af / (F/V + k_ref) = 0.12*2.2 / (0.12 + 0.14) = 1.015385 kmol/m3
    # Q_gen = V * k_ref * C_A * DH_RXN = 1.25 * 0.14 * 1.015385 * 1.95e5 = 34650 kJ/min
    # Q_sens = F * RHO_CP * (355 - 320) = 0.15 * 3800 * 35 = 19950 kJ/min
    # Q_j = Q_gen - Q_sens = 14700 kJ/min -> T_j = 355 - 14700/460 = 323.0435 K
    # F_cw = Q_j / (RHO_CP_W * (T_j - 295)) = 14700 / (4186 * 28.0435) = 0.125224 m3/min (7.5134 m3/h)
    # Check slope at T=355 K:
    # dQ_gen/dT = Q_gen * (E/R / T^2) * (F/V)/(F/V + k_ref) = 34650 * 0.076175 * 0.46154 = +1218.2 kJ/(min K)
    # dQ_rem/dT = F*RHO_CP + UA = 570 + 460 = 1030 kJ/(min K) -> net +188.2 kJ/(min K) => UNSTABLE!
    # Eigenvalue ~ +188.2 / (1.25 * 3800) = +0.0396 /min (+0.0132 / 20s step, doubling ~52s/step -> real runaway!)

    # ---- Manipulated variables (4: direct coolant flow, feed flow, effluent flow, reactant A trim injection)
    F_cw = P.mv('F_cw', 1.2, 22.0, 1.4, 7.5134)         # direct jacket cooling water flow, m3/h
    F_in = P.mv('F_in', 4.5, 14.0, 0.7, 9.0)            # bulk feed flow, m3/h
    F_out = P.mv('F_out', 4.5, 14.0, 0.7, 9.0)          # reactor effluent flow, m3/h
    F_trim = P.mv('F_trim', 0.0, 0.12, 0.01, 0.04)      # concentrated reactant-A trim injection, kmol/min

    # ---- Loads / disturbances (2)
    T_f = P.load('T_f', 320.0, 312.0, 328.0, measured=True)  # feed temperature, K
    C_Af = P.load('C_Af', 2.20, 1.95, 2.45)                  # feed concentration, kmol/m3

    # ---- Equipment & kinetic parameters (2)
    act = P.param('act', 1.0, 0.88, 1.12)               # catalyst activity factor
    ua_f = P.param('ua_f', 1.0, 0.85, 1.12)             # jacket fouling factor

    # ---- States (5 ODE states, initialized at exact unstable equilibrium)
    V = P.state('V', V_NOM, lo=0.25, hi=2.40, scale=0.25)
    C_A = P.state('C_A', 1.015385, lo=0.01, hi=3.20, scale=0.15)
    T_r = P.state('T_r', T_REF, lo=300.0, hi=420.0, scale=6.0)
    T_j = P.state('T_j', 323.0435, lo=290.0, hi=400.0, scale=6.0)
    T_meas = P.state('T_meas', T_REF, lo=300.0, hi=420.0, scale=6.0)

    # Convert m3/h -> m3/min; gravity-assisted effluent follows Torricelli head sqrt(V/V_NOM)
    f_in = F_in / 60.0
    f_out_eff = (F_out * sqrt(maximum(V, 0.10) / V_NOM)).held
    f_out = f_out_eff / 60.0
    f_cw = F_cw / 60.0
    v_safe = maximum(V, 0.30)

    k_rxn = (act * K0 * exp(-E_OVER_R / clamp(T_r, 305.0, 415.0))).held
    q_j = (ua_f * UA_NOM * (T_r - T_j)).held

    P.der(V, f_in - f_out)
    P.der(C_A, (f_in * (C_Af - C_A) + (F_trim - 0.04)) / v_safe - k_rxn * C_A)
    P.der(
        T_r,
        (f_in * (T_f - T_r)) / v_safe
        + (DH_RXN / RHO_CP) * k_rxn * C_A
        - q_j / (v_safe * RHO_CP),
    )
    P.der(T_j, (f_cw * (T_CW_IN - T_j)) / V_J + q_j / (V_J * RHO_CP_W))
    P.der(T_meas, (T_r - T_meas) / 0.15)  # 9s thermocouple lag

    # ---- Outputs & safety interlocks (5 CVs + 1 measured DV = 6; >=4 tracked for 4 MVs)
    P.out('C_A', C_A, range=(0.40, 1.70), band=0.03, track=True, target=(0.82, 1.22))
    P.out('F_out', f_out_eff, range=(4.5, 14.0), band=0.25, track=True, target=(7.5, 10.8))
    P.out('T_r', T_meas, range=(330.0, 385.0), band=1.2, track=True, target=(351.0, 359.0),
          lo=349.0, hi=361.0, trip=(332.0, 382.0))
    P.out('V', V, range=(0.35, 2.20), band=0.05, track=True, target=(1.10, 1.40),
          lo=1.00, hi=1.50, trip=(0.40, 2.10))
    P.out('T_j', T_j, range=(295.0, 365.0), band=2.0, track=True, target=(312.0, 338.0), lo=300.0, hi=350.0)
    P.out('T_f', T_f, range=(310.0, 330.0), band=2.0, dv=True)
    return P
