"""Plantwide reactor-separator-two-column complex with shared steam & cooling utilities (12 MVs, 16 ODE states).

Clean-room MIT first-principles plantwide chemical complex coupling four interacting unit operations:
  1. Exothermic catalytic reactor (A + B -> P main, A + P -> S secondary) cooled by the shared site
     cooling-water supply header (`T_cw_hdr`).
  2. High-pressure flash separator with gas recycle and inert purge, also drawing cooling duty from
     the shared cooling-water manifold (`T_cw_hdr`).
  3. Cascaded two-column separation train (primary stripper + finishing purifier) whose reboilers both
     draw steam from the shared site steam header (`P_stm`), creating direct utility-mediated coupling.
  4. Shared site utility island (steam boiler fuel firing + cooling-tower fan rejection) coupling total
     process steam demand and total cooling heat rejection back into every process unit.

Following Luyben, Tyreus & Luyben (1998), Larsson, Skogestad & Hovd (2001), and Ordys et al. (1994).
Units: kmol, m3, bar, kJ, K, model time in minutes (`time_unit=60.0`), `dt=30.0` s.
"""
import math

from hflash.engine.expr import clamp, exp, maximum, relu, sqrt
from hflash.engine.flow import root
from hflash.engine.solver import Plant

# Reactor & flash constants
N_RX_HOL = 18.0
V_RX_TH = 2400.0
V_JK_TH = 480.0
CP_CW = 4186.0
T_FEED = 355.0

E1_R = 3200.0
E2_R = 4600.0
K10 = 16.0 * math.exp(E1_R / 390.0)
K20 = 1.4 * math.exp(E2_R / 390.0)
DH1 = 34000.0
DH2 = 40000.0

UA_R_NOM = 360.0
UA_S_NOM = 640.0
K_RS = 2.85
K_REC = 1.00
K_PRG = 0.90
K_LS = 1.05

N_SEP_GAS = 14.0
A_SEP = 3.2
C_SEP_TH = 1400.0

# Two-column separation constants
A_COL1 = 3.6
M_BOT1 = 8.0
A_COL2 = 3.2
M_BOT2 = 7.5
M_TOP2 = 6.0
K_LB1 = 0.78
K_LB2 = 0.62
DH_VAP = 28000.0

# Shared site utility island constants (steam header + cooling water basin)
C_STM = 180.0
C_CW_BASIN = 42000.0
T_AMB = 296.0


def plantwide_rxn_utility():
    """12-MV coupled plantwide reactor-separator-two-column + shared steam/cooling utility complex."""
    P = Plant('plantwide_rxn_utility', dt=30.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (12)
    F_A = P.mv('F_A', 0.60, 3.20, 0.16, 1.80, unit='kmol/min')             # fresh reactant A feed, kmol/min
    F_B = P.mv('F_B', 0.60, 3.20, 0.16, 1.80, unit='kmol/min')             # fresh reactant B feed, kmol/min
    F_cw_r = P.mv('F_cw_r', 0.40, 3.60, 0.20, 1.80, unit='m3/min')       # reactor jacket coolant flow, m3/min
    F_cw_s = P.mv('F_cw_s', 0.30, 3.20, 0.18, 1.40, unit='m3/min')       # separator condenser coolant flow, m3/min
    u_purge = P.mv('u_purge', 0.04, 0.65, 0.04, 0.16, unit='frac')     # inert gas purge valve
    u_rec = P.mv('u_rec', 0.20, 1.00, 0.06, 0.60, unit='frac')         # gas recycle compressor valve
    u_reb1 = P.mv('u_reb1', 0.20, 1.80, 0.10, 0.90, unit='1')       # column 1 reboiler steam valve
    F_ref1 = P.mv('F_ref1', 0.30, 2.80, 0.15, 1.20, unit='kmol/min')       # column 1 reflux flow, kmol/min
    u_reb2 = P.mv('u_reb2', 0.20, 1.80, 0.10, 0.85, unit='1')       # column 2 reboiler steam valve
    F_ref2 = P.mv('F_ref2', 0.25, 2.60, 0.14, 1.10, unit='kmol/min')       # column 2 reflux flow, kmol/min
    F_fuel_u = P.mv('F_fuel_u', 0.50, 3.80, 0.18, 1.95, unit='kmol/min')   # shared utility boiler fuel firing
    F_fan_cw = P.mv('F_fan_cw', 0.40, 3.60, 0.20, 1.70, unit='m3/min')   # shared cooling-tower fan/air flow

    # ---- Loads / disturbances (2 measured, 1 unmeasured)
    F_dem = P.load('F_dem', 1.00, 0.78, 1.22, measured=True, unit='1')       # downstream product draw factor
    Q_ext_stm = P.load('Q_ext_stm', 260.0, 120.0, 440.0, measured=True, unit='kJ/min')  # external site steam header draw
    y_I0 = P.load('y_I0', 0.030, 0.012, 0.058, unit='frac')                     # fresh feed inert fraction

    # ---- Equipment & kinetic parameters (3)
    k_cat = P.param('k_cat', 1.0, 0.84, 1.16)
    ua_r = P.param('ua_r', 1.0, 0.78, 1.15)
    alpha_c = P.param('alpha_c', 1.0, 0.86, 1.14)

    # ---- States (16 ODE states)
    P_r = P.state('P_r', 17.5, lo=6.0, hi=32.0, scale=2.0)
    T_r = P.state('T_r', 392.0, lo=320.0, hi=490.0, scale=12.0)
    T_j = P.state('T_j', 316.0, lo=295.0, hi=420.0, scale=10.0)
    y_Ar = P.state('y_Ar', 0.32, lo=1e-4, hi=0.95, scale=0.10)
    y_Br = P.state('y_Br', 0.32, lo=1e-4, hi=0.95, scale=0.10)
    y_Ir = P.state('y_Ir', 0.12, lo=1e-4, hi=0.70, scale=0.05)

    P_s = P.state('P_s', 13.5, lo=4.0, hi=26.0, scale=2.0)
    L_s = P.state('L_s', 2.0, lo=0.15, hi=4.5, scale=0.5)
    T_s = P.state('T_s', 328.0, lo=295.0, hi=410.0, scale=8.0)

    L_b1 = P.state('L_b1', 2.0, lo=0.15, hi=4.5, scale=0.5)
    x_bot1 = P.state('x_bot1', 0.86, lo=0.05, hi=0.995, scale=0.04)

    L_b2 = P.state('L_b2', 2.0, lo=0.15, hi=4.5, scale=0.5)
    x_bot2 = P.state('x_bot2', 0.94, lo=0.10, hi=0.999, scale=0.03)
    x_top2 = P.state('x_top2', 0.10, lo=1e-4, hi=0.90, scale=0.05)

    P_stm = P.state('P_stm', 18.0, lo=6.0, hi=32.0, scale=2.0)
    T_cw_hdr = P.state('T_cw_hdr', 305.0, lo=296.0, hi=345.0, scale=5.0)

    # ---- Shared gas hydraulics
    F_rec = (K_REC * u_rec * sqrt(maximum(P_s, 1.0))).held
    F_prg = (K_PRG * u_purge * root(P_s - 2.0, 0.2)).held
    F_rs = (K_RS * root(P_r - P_s, 0.2)).held

    # ---- Unit 1: Exothermic catalytic reactor (coupled to T_cw_hdr and recycle loop)
    F_tot_in = F_A + F_B + F_rec
    y_Pr = relu(1.0 - y_Ar - y_Br - y_Ir)
    rem_rec = relu(1.0 - y_Ir)
    y_Arec = 0.50 * rem_rec
    y_Brec = 0.50 * rem_rec

    k1 = k_cat * K10 * exp(-E1_R / maximum(T_r, 280.0))
    k2 = k_cat * K20 * exp(-E2_R / maximum(T_r, 280.0))
    p_fac = maximum(P_r, 2.0) / 18.0
    r1 = (k1 * relu(y_Ar) * relu(y_Br) * p_fac).held
    r2 = (k2 * relu(y_Ar) * y_Pr * p_fac).held

    P.der(P_r, (18.0 / N_RX_HOL) * (F_tot_in - F_rs - r1 - r2) * (T_r / 395.0))
    P.der(y_Ar, (F_A * (1.0 - y_I0) + F_rec * y_Arec - F_rs * y_Ar - r1 - r2) / N_RX_HOL)
    P.der(y_Br, (F_B * (1.0 - y_I0) + F_rec * y_Brec - F_rs * y_Br - r1) / N_RX_HOL)
    P.der(y_Ir, ((F_A + F_B) * y_I0 + F_rec * clamp(1.30 * y_Ir, 0.0, 0.80) - (F_rs + 0.08 * F_prg) * y_Ir) / N_RX_HOL)

    Q_rxn = r1 * DH1 + r2 * DH2
    ua_r_eff = ua_r * UA_R_NOM * (F_cw_r / 1.80) ** 0.45
    Q_jr = (ua_r_eff * (T_r - T_j)).held
    Q_sens_r = 55.0 * (F_A + F_B) * (T_FEED - T_r) + 45.0 * F_rec * (T_s - T_r)
    P.der(T_r, (Q_sens_r + Q_rxn - Q_jr) / V_RX_TH)
    P.der(T_j, (F_cw_r * CP_CW * (T_cw_hdr - T_j) + Q_jr) / V_JK_TH)

    # ---- Unit 2: High-pressure flash separator (coupled to T_cw_hdr)
    f_cond = clamp(0.28 + 0.48 * y_Pr + 0.004 * (340.0 - T_s) + 0.008 * (P_s - 13.5), 0.12, 0.72)
    F_cond = (F_rs * f_cond).held
    F_vap_s = F_rs - F_cond
    F_liq_s = (K_LS * sqrt(maximum(L_s, 0.05)) * F_dem).held

    P.der(P_s, (14.0 / N_SEP_GAS) * (F_vap_s - F_rec - F_prg) * (T_s / 330.0))
    P.der(L_s, (F_cond - F_liq_s) / A_SEP)

    ua_s_eff = UA_S_NOM * (F_cw_s / 1.40) ** 0.45
    Q_cond_s = (ua_s_eff * (T_s - T_cw_hdr)).held
    P.der(T_s, (55.0 * F_rs * (T_r - T_s) + 6000.0 * F_cond - Q_cond_s) / C_SEP_TH)

    # ---- Unit 3A: Primary stripper column (steam duty coupled to shared P_stm!)
    stm_drive = sqrt(maximum(P_stm - 4.0, 0.5) / 14.0)
    Q_reb1 = (950.0 * u_reb1 * stm_drive).held
    V_boil1 = Q_reb1 / DH_VAP * 18.0
    x_feed1 = clamp(0.58 + 0.30 * y_Pr / maximum(y_Pr + 0.15, 0.25) - 0.14 * y_Ir, 0.42, 0.88)
    F_dist1 = clamp(0.22 * F_liq_s + 0.18 * (V_boil1 - 0.50 * F_ref1), 0.05, 1.50)
    F_bot1 = (K_LB1 * sqrt(maximum(L_b1, 0.05)) * F_dem).held

    P.der(L_b1, (F_liq_s - F_dist1 - F_bot1) / A_COL1)
    sep_k1 = alpha_c * (1.2 + 0.9 * F_ref1 / maximum(F_dist1, 0.15) + 0.55 * V_boil1 / maximum(F_liq_s, 0.3))
    x_bot1_eq = clamp(x_feed1 + (1.0 - x_feed1) * (sep_k1 / (sep_k1 + 4.5)), 0.48, 0.985)
    P.der(x_bot1, (F_liq_s * (x_bot1_eq - x_bot1)) / M_BOT1)

    # ---- Unit 3B: Finishing column (fed by Column 1 bottoms, steam duty ALSO coupled to shared P_stm!)
    Q_reb2 = (820.0 * u_reb2 * stm_drive).held
    V_boil2 = Q_reb2 / DH_VAP * 18.0
    F_dist2 = clamp(0.24 * F_bot1 + 0.20 * (V_boil2 - 0.52 * F_ref2), 0.04, 1.40)
    F_prod2 = (K_LB2 * sqrt(maximum(L_b2, 0.05)) * F_dem).held

    P.der(L_b2, (F_bot1 - F_dist2 - F_prod2) / A_COL2)
    sep_k2 = alpha_c * (1.3 + 0.95 * F_ref2 / maximum(F_dist2, 0.12) + 0.55 * V_boil2 / maximum(F_bot1, 0.25))
    x_bot2_eq = clamp(x_bot1 + (1.0 - x_bot1) * (sep_k2 / (sep_k2 + 4.0)), 0.55, 0.995)
    x_top2_eq = clamp((1.0 - x_bot1) * (3.8 / (sep_k2 + 3.8)), 0.008, 0.55)
    P.der(x_bot2, (F_bot1 * (x_bot2_eq - x_bot2)) / M_BOT2)
    P.der(x_top2, ((F_dist2 + F_ref2) * (x_top2_eq - x_top2)) / M_TOP2)

    # ---- Unit 4: Shared site steam header & cooling-water basin
    Q_stm_gen = 930.0 * F_fuel_u
    Q_stm_use = Q_reb1 + Q_reb2 + Q_ext_stm
    P.der(P_stm, (Q_stm_gen - Q_stm_use - 18.0 * (P_stm - 18.0)) / C_STM)

    Q_cw_load = Q_jr + Q_cond_s + 0.35 * (Q_reb1 + Q_reb2)
    Q_cw_rej = 4200.0 * (F_fan_cw ** 0.72) * maximum(T_cw_hdr - T_AMB, 0.5)
    P.der(T_cw_hdr, (Q_cw_load - Q_cw_rej) / C_CW_BASIN)

    # ---- Outputs & safety interlocks (12 tracked + 4 zone + 2 measured DV = 18 outputs)
    P.out('T_r', T_r, range=(345.0, 465.0), band=1.5, track=True, target=(372.0, 428.0),
          lo=355.0, hi=445.0, trip=(338.0, 468.0), unit='K')
    P.out('P_r', P_r, range=(7.0, 29.0), band=0.4, track=True, target=(10.0, 22.0),
          lo=8.5, hi=25.0, trip=(6.0, 30.0), unit='bar')
    P.out('P_s', P_s, range=(5.0, 23.0), band=0.35, track=True, target=(8.0, 17.5),
          lo=6.5, hi=20.0, trip=(4.0, 24.5), unit='bar')
    P.out('L_s', L_s, range=(0.4, 4.0), band=0.10, track=True, target=(1.2, 2.9),
          lo=0.7, hi=3.4, trip=(0.25, 4.2), unit='m')
    P.out('y_Ar', y_Ar, range=(0.08, 0.65), band=0.012, track=True, target=(0.16, 0.48),
          lo=0.10, hi=0.58, unit='frac')
    P.out('y_Ir', y_Ir, range=(0.02, 0.50), band=0.012, track=True, target=(0.05, 0.28),
          lo=0.03, hi=0.38, unit='frac')
    P.out('L_b1', L_b1, range=(0.4, 4.0), band=0.10, track=True, target=(1.2, 2.9),
          lo=0.7, hi=3.4, trip=(0.25, 4.2), unit='m')
    P.out('x_bot1', x_bot1, range=(0.62, 0.99), band=0.008, track=True, target=(0.74, 0.95),
          lo=0.68, hi=0.98, unit='frac')
    P.out('L_b2', L_b2, range=(0.4, 4.0), band=0.10, track=True, target=(1.0, 3.0),
          lo=0.6, hi=3.5, trip=(0.25, 4.2), unit='m')
    P.out('x_bot2', x_bot2, range=(0.72, 0.998), band=0.006, track=True, target=(0.82, 0.985),
          lo=0.76, hi=0.994, unit='frac')
    P.out('P_stm', P_stm, range=(9.0, 29.0), band=0.40, track=True, target=(14.0, 23.0),
          lo=11.0, hi=26.0, trip=(7.5, 30.0), unit='bar')
    P.out('T_cw_hdr', T_cw_hdr, range=(297.0, 338.0), band=0.60, track=True, target=(300.0, 316.0),
          lo=298.0, hi=325.0, trip=(296.2, 340.0), unit='K')
    P.out('T_s', T_s, range=(302.0, 395.0), band=1.5, lo=305.0, hi=380.0, unit='K')
    P.out('x_top2', x_top2, range=(0.002, 0.45), band=0.010, lo=0.005, hi=0.35, unit='frac')
    P.out('T_j', T_j, range=(298.0, 395.0), band=1.5, lo=300.0, hi=370.0, unit='K')
    P.out('F_prod2', F_prod2, range=(0.3, 3.2), band=0.08, lo=0.5, hi=2.8, unit='kmol/min')
    P.out('F_dem', F_dem, range=(0.70, 1.30), band=0.02, dv=True, unit='1')
    P.out('Q_ext_stm', Q_ext_stm, range=(100.0, 460.0), band=10.0, dv=True, unit='kJ/min')
    return P
