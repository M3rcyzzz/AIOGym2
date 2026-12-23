"""Plantwide reactor-separator-gas-recycle-stripper process (8 MVs, 14 ODE states).

Clean-room MIT first-principles plantwide chemical process combining an exothermic
catalytic gas-liquid reactor (A + B -> P main, A + P -> S consecutive side reaction),
a cooled high-pressure flash separator with gas recycle and inert purge management, and
a bottoms product stripper/distillation column following Luyben, Tyreus & Luyben (1998)
and Larsson, Skogestad & Hovd (2001).

Key dynamic features for multivariable supervisory control:
  - 8 coupled manipulated variables across 3 integrated unit operations (reactor, flash
    recycle loop, and product column) bridging unit-level and plantwide MIMO control.
  - Gas-recycle snowball effect and slow inert accumulation requiring coordinated purge
    management (`u_purge`) and recycle compression (`u_rec`).
  - Exothermic reaction heat coupling with jacket cooling and consecutive selectivity loss.
  - Safety shutdown interlocks (`trip=`) on reactor overtemperature/extinction, reactor
    overpressure, and separator/column sump inventory limits.

Units: kmol, m3, bar, kJ, K, model time in minutes (`time_unit=60.0`), `dt=30.0` s.
100% clean-room MIT implementation from published open literature balances.
"""
import math

from hflash.engine.expr import clamp, exp, maximum, relu, sqrt
from hflash.engine.flow import root
from hflash.engine.solver import Plant

INF = float('inf')

# Reactor, separator, and stripper holdups & thermal constants
N_RX_HOL = 18.0       # reactor gas/vapor molar inventory scale, kmol
V_RX_TH = 2400.0      # reactor liquid+catalyst thermal mass, kJ/K
V_JK_TH = 480.0       # jacket coolant thermal mass, kJ/K
CP_CW = 4186.0        # cooling water volumetric heat capacity, kJ/(m3 K)
T_CW_IN = 305.0       # cooling water supply temperature, K
T_FEED = 355.0        # fresh feed inlet temperature, K

# Reaction kinetics (A + B -> P exothermic main, A + P -> S secondary)
E1_R = 3200.0         # K
E2_R = 4600.0         # K
K10 = 16.0 * math.exp(E1_R / 390.0)
K20 = 1.4 * math.exp(E2_R / 390.0)
DH1 = 34000.0         # kJ/kmol (exothermic main reaction)
DH2 = 40000.0         # kJ/kmol (exothermic side reaction)

# Heat transfer & hydraulic coefficients
UA_R_NOM = 360.0      # reactor jacket UA at nominal coolant flow, kJ/(min K)
UA_S_NOM = 640.0      # separator condenser UA at nominal coolant flow, kJ/(min K)
K_RS = 2.85           # reactor-to-separator vapor conductance, kmol/(min bar^0.5)
K_REC = 1.00          # recycle compressor conductance, kmol/(min bar^0.5)
K_PRG = 0.90          # inert purge valve conductance, kmol/(min bar^0.5)
K_LS = 1.05           # separator liquid drain conductance, kmol/(min m^0.5)
K_LB = 0.78           # column bottoms product conductance, kmol/(min m^0.5)

# Separator and column holdups
N_SEP_GAS = 14.0      # separator vapor holdup scale, kmol
A_SEP = 3.2           # separator liquid cross-section, kmol/m
C_SEP_TH = 1400.0     # separator liquid thermal mass, kJ/K
A_COL = 3.6           # column bottoms sump holdup per meter, kmol/m
M_TOP = 6.0           # column overhead tray+drum molar holdup, kmol
M_BOT = 8.0           # column bottoms composition molar holdup, kmol
C_COL_TH = 1600.0     # column reboiler thermal mass, kJ/K
DH_VAP = 28000.0      # molar latent heat of vaporization, kJ/kmol


def plantwide_rxn_col():
    """8-MV plantwide reactor-separator-recycle-column process."""
    P = Plant('plantwide_rxn_col', dt=30.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (8)
    F_A = P.mv('F_A', 0.60, 3.20, 0.16, 1.80, unit='kmol/min')             # fresh reactant A feed, kmol/min
    F_B = P.mv('F_B', 0.60, 3.20, 0.16, 1.80, unit='kmol/min')             # fresh reactant B feed, kmol/min
    F_cw_r = P.mv('F_cw_r', 0.40, 3.60, 0.20, 1.80, unit='m3/min')       # reactor jacket coolant, m3/min
    F_cw_s = P.mv('F_cw_s', 0.30, 3.20, 0.18, 1.40, unit='m3/min')       # separator condenser coolant, m3/min
    u_purge = P.mv('u_purge', 0.04, 0.65, 0.04, 0.16, unit='frac')     # inert gas purge valve
    u_rec = P.mv('u_rec', 0.20, 1.00, 0.06, 0.60, unit='frac')         # gas recycle compressor valve
    Q_reb = P.mv('Q_reb', 250.0, 1650.0, 75.0, 900.0, unit='kJ/min')     # column reboiler duty, kJ/min
    F_ref = P.mv('F_ref', 0.30, 2.80, 0.15, 1.20, unit='kmol/min')         # column reflux flow, kmol/min

    # ---- Loads / disturbances (2)
    F_dem = P.load('F_dem', 1.00, 0.75, 1.25, measured=True, unit='1')   # downstream draw demand factor
    y_I0 = P.load('y_I0', 0.030, 0.012, 0.060, unit='frac')                 # fresh feed inert fraction

    # ---- Equipment & kinetic parameters (3)
    k_cat = P.param('k_cat', 1.0, 0.82, 1.18)             # catalyst activity multiplier
    ua_r = P.param('ua_r', 1.0, 0.75, 1.15)               # reactor jacket fouling factor
    alpha_c = P.param('alpha_c', 1.0, 0.85, 1.15)         # column relative volatility factor

    # ---- States (14 ODE states, initialized near nominal steady state)
    P_r = P.state('P_r', 17.5, lo=6.0, hi=32.0, scale=2.0)
    T_r = P.state('T_r', 392.0, lo=320.0, hi=490.0, scale=12.0)
    T_j = P.state('T_j', 316.0, lo=295.0, hi=420.0, scale=10.0)
    y_Ar = P.state('y_Ar', 0.32, lo=1e-4, hi=0.95, scale=0.10)
    y_Br = P.state('y_Br', 0.32, lo=1e-4, hi=0.95, scale=0.10)
    y_Ir = P.state('y_Ir', 0.12, lo=1e-4, hi=0.70, scale=0.05)

    P_s = P.state('P_s', 13.5, lo=4.0, hi=26.0, scale=2.0)
    L_s = P.state('L_s', 2.0, lo=0.15, hi=4.5, scale=0.5)
    T_s = P.state('T_s', 328.0, lo=295.0, hi=410.0, scale=8.0)
    y_Is = P.state('y_Is', 0.16, lo=1e-4, hi=0.75, scale=0.05)

    L_b = P.state('L_b', 2.0, lo=0.15, hi=4.5, scale=0.5)
    x_top = P.state('x_top', 0.12, lo=1e-4, hi=0.95, scale=0.05)
    x_bot = P.state('x_bot', 0.90, lo=0.05, hi=0.999, scale=0.04)
    T_b = P.state('T_b', 376.0, lo=320.0, hi=450.0, scale=10.0)

    # ---- Recycle & purge gas hydraulics
    F_rec = (K_REC * u_rec * sqrt(maximum(P_s, 1.0))).held
    F_prg = (K_PRG * u_purge * root(P_s - 2.0, 0.2)).held
    F_rs = (K_RS * root(P_r - P_s, 0.2)).held

    # ---- Reactor material, kinetics & energy balances
    F_tot_in = F_A + F_B + F_rec
    y_Pr = relu(1.0 - y_Ar - y_Br - y_Ir)
    # Recycle gas carries unreacted A, B and concentrated inert y_Is
    rem_rec = relu(1.0 - y_Is)
    y_Arec = 0.50 * rem_rec
    y_Brec = 0.50 * rem_rec

    k1 = k_cat * K10 * exp(-E1_R / maximum(T_r, 280.0))
    k2 = k_cat * K20 * exp(-E2_R / maximum(T_r, 280.0))
    p_fac = maximum(P_r, 2.0) / 18.0
    r1 = (k1 * relu(y_Ar) * relu(y_Br) * p_fac).held      # kmol/min A+B -> P
    r2 = (k2 * relu(y_Ar) * y_Pr * p_fac).held            # kmol/min A+P -> S

    # Net molar change: A+B->P reduces 1 mol; A+P->S reduces 1 mol
    P.der(P_r, (18.0 / N_RX_HOL) * (F_tot_in - F_rs - r1 - r2) * (T_r / 395.0))
    P.der(y_Ar, (F_A * (1.0 - y_I0) + F_rec * y_Arec - F_rs * y_Ar - r1 - r2) / N_RX_HOL)
    P.der(y_Br, (F_B * (1.0 - y_I0) + F_rec * y_Brec - F_rs * y_Br - r1) / N_RX_HOL)
    P.der(y_Ir, ((F_A + F_B) * y_I0 + F_rec * y_Is - F_rs * y_Ir) / N_RX_HOL)

    Q_rxn = r1 * DH1 + r2 * DH2
    ua_r_eff = ua_r * UA_R_NOM * (F_cw_r / 1.80) ** 0.45
    Q_jr = (ua_r_eff * (T_r - T_j)).held
    # Sensible enthalpy of mixed feed entering reactor (~55 kJ/(kmol K))
    Q_sens_r = 55.0 * (F_A + F_B) * (T_FEED - T_r) + 45.0 * F_rec * (T_s - T_r)
    P.der(T_r, (Q_sens_r + Q_rxn - Q_jr) / V_RX_TH)
    P.der(T_j, (F_cw_r * CP_CW * (T_CW_IN - T_j) + Q_jr) / V_JK_TH)

    # ---- High-pressure flash separator (condenses heavy P+S, recycles A+B+I vapor)
    # Condensation fraction rises smoothly when separator cools or pressure rises
    f_cond = clamp(0.28 + 0.48 * y_Pr + 0.004 * (340.0 - T_s) + 0.008 * (P_s - 13.5), 0.12, 0.72)
    F_cond = (F_rs * f_cond).held
    F_vap_s = F_rs - F_cond
    F_liq_s = (K_LS * sqrt(maximum(L_s, 0.05)) * F_dem).held

    P.der(P_s, (14.0 / N_SEP_GAS) * (F_vap_s - F_rec - F_prg) * (T_s / 330.0))
    P.der(L_s, (F_cond - F_liq_s) / A_SEP)
    # Inert stays in vapor phase (enriched by condensation factor)
    y_I_vap = clamp(y_Ir / maximum(1.0 - f_cond, 0.25), 0.0, 0.85)
    P.der(y_Is, (F_vap_s * (y_I_vap - y_Is) - 0.02 * (F_rec + F_prg) * (y_Is - y_Ir)) / N_SEP_GAS)

    ua_s_eff = UA_S_NOM * (F_cw_s / 1.40) ** 0.45
    Q_cond_s = (ua_s_eff * (T_s - T_CW_IN)).held
    P.der(T_s, (55.0 * F_rs * (T_r - T_s) + 6000.0 * F_cond - Q_cond_s) / C_SEP_TH)

    # ---- Product stripper / distillation column (separates light unreacted A+B overhead from pure P bottoms)
    V_boil = Q_reb / DH_VAP * 18.0                        # scaled effective vapor boilup, kmol/min
    x_feed_P = clamp(0.62 + 0.30 * y_Pr / maximum(y_Pr + 0.15, 0.25) - 0.15 * y_Ir, 0.45, 0.90)
    F_dist = clamp(0.32 * F_liq_s + 0.20 * (V_boil - 0.55 * F_ref), 0.08, 1.80)
    F_prod = (K_LB * sqrt(maximum(L_b, 0.05)) * F_dem).held

    P.der(L_b, (F_liq_s - F_dist - F_prod) / A_COL)
    # Separation sharpness improves with reflux ratio & boilup/feed ratio
    sep_k = alpha_c * (1.8 + 1.3 * F_ref / maximum(F_dist, 0.15) + 0.7 * V_boil / maximum(F_liq_s, 0.3))
    x_bot_eq = clamp(x_feed_P + (1.0 - x_feed_P) * (sep_k / (sep_k + 2.4)), 0.50, 0.995)
    x_top_eq = clamp((1.0 - x_feed_P) * (2.2 / (sep_k + 2.2)), 0.005, 0.55)
    P.der(x_bot, (F_liq_s * (x_bot_eq - x_bot)) / M_BOT)
    P.der(x_top, ((F_dist + F_ref) * (x_top_eq - x_top)) / M_TOP)

    T_b_eq = 352.0 + 28.0 * x_bot + 1.2 * (P_s - 13.5)
    P.der(T_b, (Q_reb - 0.85 * V_boil * 1550.0 + 48.0 * F_liq_s * (T_s - T_b) + 120.0 * (T_b_eq - T_b)) / C_COL_TH)

    # ---- Outputs & safety interlocks (12 non-dv CVs + 1 measured DV = 13 outputs)
    P.out('T_r', T_r, range=(345.0, 460.0), band=1.5, track=True, target=(372.0, 418.0),
          lo=355.0, hi=438.0, trip=(338.0, 462.0), unit='K')
    P.out('P_r', P_r, range=(9.0, 29.0), band=0.4, track=True, target=(13.5, 22.0),
          lo=11.0, hi=25.0, trip=(7.0, 30.0), unit='bar')
    P.out('P_s', P_s, range=(6.0, 23.0), band=0.35, track=True, target=(10.0, 17.5),
          lo=8.0, hi=20.0, trip=(4.5, 24.5), unit='bar')
    P.out('L_s', L_s, range=(0.4, 4.0), band=0.10, track=True, target=(1.2, 2.9),
          lo=0.7, hi=3.4, trip=(0.25, 4.2), unit='m')
    P.out('L_b', L_b, range=(0.4, 4.0), band=0.10, track=True, target=(1.2, 2.9),
          lo=0.7, hi=3.4, trip=(0.25, 4.2), unit='m')
    P.out('y_Is', y_Is, range=(0.02, 0.50), band=0.012, track=True, target=(0.08, 0.28),
          lo=0.04, hi=0.36, unit='frac')
    P.out('x_bot', x_bot, range=(0.70, 0.99), band=0.008, track=True, target=(0.82, 0.96),
          lo=0.76, hi=0.985, unit='frac')
    P.out('y_Ar', y_Ar, range=(0.08, 0.65), band=0.012, track=True, target=(0.18, 0.48),
          lo=0.12, hi=0.58, unit='frac')
    P.out('T_s', T_s, range=(305.0, 395.0), band=1.5, lo=308.0, hi=380.0, unit='K')
    P.out('x_top', x_top, range=(0.01, 0.45), band=0.01, hi=0.32, unit='frac')
    P.out('T_b', T_b, range=(335.0, 425.0), band=1.5, lo=345.0, hi=412.0, unit='K')
    P.out('F_prod', F_prod, range=(0.5, 3.5), band=0.08, unit='kmol/min')
    P.out('F_dem', F_dem, range=(0.70, 1.30), band=0.02, dv=True, unit='1')
    return P
