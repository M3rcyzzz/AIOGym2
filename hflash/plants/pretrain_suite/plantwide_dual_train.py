"""Dual-train petrochemical complex with shared recycle, utility headers, and blending column (16 MVs, 20 ODE states).

Clean-room MIT first-principles 16-MV plantwide process integrating five coupled subsystems:
  1. Train A exothermic reactor-separator (5 MVs: F_A1, F_B1, F_cw1, u_rec1, u_liq1).
  2. Train B asymmetric exothermic reactor-separator with distinct kinetics & holdup
     (5 MVs: F_A2, F_B2, F_cw2, u_rec2, u_liq2).
  3. Shared gas-recycle & inert-purge header aggregating off-gas from both trains and
     feeding recycled reactants + inerts back to both reactors (2 MVs: u_purge_h, u_comp_h).
  4. Common downstream purification & blending column fed by both train liquid streams and
     drawing reboiler duty from the shared steam header (2 MVs: u_reb_c, F_ref_c).
  5. Shared site steam & cooling-water utility island supplying reboiler/preheater steam
     (`P_stm`) and cooling water (`T_cw`) to both trains and the common column (2 MVs: F_fuel_s, F_ct_air).

Perturbing any single train MV shifts shared recycle composition/pressure, cooling header
temperature, common column feed/inventory, and steam header pressure across all other units.
Following Luyben, Tyreus & Luyben (1998), Larsson, Skogestad & Hovd (2001), and Ordys et al. (1994).
Units: kmol, m3, bar, kJ, K, model time in minutes (`time_unit=60.0`), `dt=30.0` s.
"""
import math

from hflash.engine.expr import clamp, exp, maximum, relu, sqrt
from hflash.engine.flow import root
from hflash.engine.solver import Plant

CP_CW = 4186.0
T_FEED = 355.0
T_AMB = 296.0
DH_VAP = 28000.0

# Asymmetric Train A / Train B kinetics & thermal masses
E1_A = 3150.0
K10_A = 15.5 * math.exp(E1_A / 390.0)
DH_A = 33500.0
N_RX_A = 16.0
V_TH_A = 2200.0
A_SEP_A = 3.0
UA_A_NOM = 270.0

E1_B = 3450.0
K10_B = 18.0 * math.exp(E1_B / 396.0)
DH_B = 36500.0
N_RX_B = 21.0
V_TH_B = 2750.0
A_SEP_B = 3.8
UA_B_NOM = 310.0

# Shared recycle header, common column, and site utilities
N_HDR = 24.0
C_HDR_TH = 1800.0
A_COL = 5.2
M_BOT = 11.0
M_TOP = 8.5
C_STM = 220.0
C_CW = 55000.0


def plantwide_dual_train():
    """16-MV twin-train coupled petrochemical complex with shared recycle, column, and utility island."""
    P = Plant('plantwide_dual_train', dt=30.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (16)
    # Train A (5)
    F_A1 = P.mv('F_A1', 0.50, 2.80, 0.14, 1.50, unit='kmol/min')
    F_B1 = P.mv('F_B1', 0.50, 2.80, 0.14, 1.50, unit='kmol/min')
    F_cw1 = P.mv('F_cw1', 0.35, 3.40, 0.18, 1.60, unit='m3/min')
    u_rec1 = P.mv('u_rec1', 0.18, 1.00, 0.06, 0.55, unit='frac')
    u_liq1 = P.mv('u_liq1', 0.25, 1.40, 0.08, 0.78, unit='1')

    # Train B (5, distinct nominal sizing)
    F_A2 = P.mv('F_A2', 0.60, 3.20, 0.16, 1.85, unit='kmol/min')
    F_B2 = P.mv('F_B2', 0.60, 3.20, 0.16, 1.85, unit='kmol/min')
    F_cw2 = P.mv('F_cw2', 0.40, 3.80, 0.20, 1.95, unit='m3/min')
    u_rec2 = P.mv('u_rec2', 0.18, 1.00, 0.06, 0.62, unit='frac')
    u_liq2 = P.mv('u_liq2', 0.25, 1.40, 0.08, 0.85, unit='1')

    # Shared recycle/purge gas header (2)
    u_purge_h = P.mv('u_purge_h', 0.05, 0.70, 0.04, 0.22, unit='frac')
    u_comp_h = P.mv('u_comp_h', 0.25, 1.20, 0.07, 0.70, unit='1')

    # Common downstream purification & blending column (2)
    u_reb_c = P.mv('u_reb_c', 0.25, 1.90, 0.10, 1.05, unit='1')
    F_ref_c = P.mv('F_ref_c', 0.40, 3.60, 0.18, 1.65, unit='kmol/min')

    # Shared site steam & cooling-water utility island (2)
    F_fuel_s = P.mv('F_fuel_s', 0.55, 4.00, 0.20, 2.05, unit='kmol/min')
    F_ct_air = P.mv('F_ct_air', 0.45, 4.00, 0.22, 1.95, unit='m3/min')

    # ---- Loads / disturbances (2 measured, 1 unmeasured)
    F_dem = P.load('F_dem', 1.00, 0.80, 1.20, measured=True, unit='1')
    Q_site_stm = P.load('Q_site_stm', 340.0, 160.0, 560.0, measured=True, unit='kJ/min')
    y_I0 = P.load('y_I0', 0.032, 0.014, 0.060, unit='frac')

    # ---- Equipment parameters (3)
    k_cat1 = P.param('k_cat1', 1.0, 0.84, 1.16)
    k_cat2 = P.param('k_cat2', 1.0, 0.84, 1.16)
    alpha_c = P.param('alpha_c', 1.0, 0.86, 1.14)

    # ---- States (20 ODE states)
    # Train A (5)
    P_r1 = P.state('P_r1', 17.0, lo=6.0, hi=32.0, scale=2.0)
    T_r1 = P.state('T_r1', 390.0, lo=320.0, hi=490.0, scale=12.0)
    y_A1 = P.state('y_A1', 0.31, lo=1e-4, hi=0.95, scale=0.10)
    y_B1 = P.state('y_B1', 0.31, lo=1e-4, hi=0.95, scale=0.10)
    L_s1 = P.state('L_s1', 2.0, lo=0.15, hi=4.5, scale=0.5)

    # Train B (5)
    P_r2 = P.state('P_r2', 18.2, lo=6.0, hi=32.0, scale=2.0)
    T_r2 = P.state('T_r2', 396.0, lo=320.0, hi=490.0, scale=12.0)
    y_A2 = P.state('y_A2', 0.30, lo=1e-4, hi=0.95, scale=0.10)
    y_B2 = P.state('y_B2', 0.30, lo=1e-4, hi=0.95, scale=0.10)
    L_s2 = P.state('L_s2', 2.2, lo=0.15, hi=4.5, scale=0.5)

    # Shared gas recycle header (3)
    P_hdr = P.state('P_hdr', 13.0, lo=4.0, hi=26.0, scale=2.0)
    T_hdr = P.state('T_hdr', 332.0, lo=298.0, hi=420.0, scale=8.0)
    y_Ihdr = P.state('y_Ihdr', 0.14, lo=1e-4, hi=0.75, scale=0.05)

    # Common downstream column (4)
    L_col = P.state('L_col', 2.2, lo=0.15, hi=4.8, scale=0.5)
    x_bot_c = P.state('x_bot_c', 0.91, lo=0.10, hi=0.999, scale=0.03)
    x_top_c = P.state('x_top_c', 0.11, lo=1e-4, hi=0.90, scale=0.05)
    T_col = P.state('T_col', 378.0, lo=325.0, hi=450.0, scale=10.0)

    # Shared utility island (3)
    P_stm = P.state('P_stm', 18.5, lo=6.0, hi=32.0, scale=2.0)
    T_cw = P.state('T_cw', 305.5, lo=296.0, hi=345.0, scale=5.0)
    T_stm_trim = P.state('T_stm_trim', 360.0, lo=310.0, hi=430.0, scale=8.0)

    # ---- Shared header hydraulics & independent recycle valves fed by shared compressor discharge
    stm_drive = sqrt(maximum(P_stm - 4.0, 0.5) / 14.5)
    p_comp = maximum(P_hdr * (0.65 + 0.55 * u_comp_h), 1.0)
    F_rec1 = (0.95 * u_rec1 * sqrt(p_comp)).held
    F_rec2 = (1.08 * u_rec2 * sqrt(p_comp)).held
    F_rec_tot = F_rec1 + F_rec2
    F_prg = (1.55 * u_purge_h * root(P_hdr - 2.0, 0.2)).held

    rem_rec = relu(1.0 - y_Ihdr)
    y_Arec = 0.50 * rem_rec
    y_Brec = 0.50 * rem_rec

    # ---- Train A balances
    F_out1 = (2.45 * root(P_r1 - P_hdr, 0.2)).held
    y_P1 = relu(1.0 - y_A1 - y_B1 - y_Ihdr * 0.75)
    k1_a = k_cat1 * K10_A * exp(-E1_A / maximum(T_r1, 280.0))
    r1_a = (k1_a * relu(y_A1) * relu(y_B1) * (maximum(P_r1, 2.0) / 17.5)).held

    P.der(P_r1, (17.5 / N_RX_A) * (F_A1 + F_B1 + F_rec1 - F_out1 - r1_a) * (T_r1 / 392.0))
    P.der(y_A1, (F_A1 * (1.0 - y_I0) + F_rec1 * y_Arec - F_out1 * y_A1 - r1_a) / N_RX_A)
    P.der(y_B1, (F_B1 * (1.0 - y_I0) + F_rec1 * y_Brec - F_out1 * y_B1 - r1_a) / N_RX_A)

    Q_cool1 = (UA_A_NOM * (F_cw1 / 1.60) ** 0.48 * (T_r1 - T_cw)).held
    Q_pre1 = 52.0 * (F_A1 + F_B1) * (T_stm_trim - T_r1) + 42.0 * F_rec1 * (T_hdr - T_r1)
    P.der(T_r1, (Q_pre1 + r1_a * DH_A - Q_cool1) / V_TH_A)

    f_cond1 = clamp(0.26 + 0.46 * y_P1 + 0.003 * (340.0 - T_cw) + 0.006 * (P_r1 - 17.0), 0.12, 0.72)
    F_cond1 = (F_out1 * f_cond1).held
    F_vap1 = F_out1 - F_cond1
    F_liq1 = (1.55 * u_liq1 * sqrt(maximum(L_s1, 0.05))).held
    P.der(L_s1, (F_cond1 - F_liq1) / A_SEP_A)

    # ---- Train B balances (asymmetric)
    F_out2 = (2.85 * root(P_r2 - P_hdr, 0.2)).held
    y_P2 = relu(1.0 - y_A2 - y_B2 - y_Ihdr * 0.75)
    k1_b = k_cat2 * K10_B * exp(-E1_B / maximum(T_r2, 280.0))
    r1_b = (k1_b * relu(y_A2) * relu(y_B2) * (maximum(P_r2, 2.0) / 18.2)).held

    P.der(P_r2, (18.0 / N_RX_B) * (F_A2 + F_B2 + F_rec2 - F_out2 - r1_b) * (T_r2 / 396.0))
    P.der(y_A2, (F_A2 * (1.0 - y_I0) + F_rec2 * y_Arec - F_out2 * y_A2 - r1_b) / N_RX_B)
    P.der(y_B2, (F_B2 * (1.0 - y_I0) + F_rec2 * y_Brec - F_out2 * y_B2 - r1_b) / N_RX_B)

    Q_cool2 = (UA_B_NOM * (F_cw2 / 1.95) ** 0.48 * (T_r2 - T_cw)).held
    Q_pre2 = 54.0 * (F_A2 + F_B2) * (T_stm_trim - T_r2) + 44.0 * F_rec2 * (T_hdr - T_r2)
    P.der(T_r2, (Q_pre2 + r1_b * DH_B - Q_cool2) / V_TH_B)

    f_cond2 = clamp(0.28 + 0.45 * y_P2 + 0.003 * (340.0 - T_cw) + 0.006 * (P_r2 - 18.0), 0.12, 0.72)
    F_cond2 = (F_out2 * f_cond2).held
    F_vap2 = F_out2 - F_cond2
    F_liq2 = (1.72 * u_liq2 * sqrt(maximum(L_s2, 0.05))).held
    P.der(L_s2, (F_cond2 - F_liq2) / A_SEP_B)

    # ---- Shared gas-recycle & inert header (compressor head heats discharge gas)
    F_vap_tot = F_vap1 + F_vap2
    P.der(P_hdr, (13.0 / N_HDR) * (F_vap_tot - F_rec_tot - F_prg) * (T_hdr / 332.0))
    Q_comp_heat = 2800.0 * u_comp_h * F_rec_tot
    Q_hdr_cool = 560.0 * (F_ct_air / 1.95) ** 0.35 * (T_hdr - T_cw)
    P.der(T_hdr, (48.0 * (F_vap1 * (T_r1 - T_hdr) + F_vap2 * (T_r2 - T_hdr)) + Q_comp_heat - Q_hdr_cool) / C_HDR_TH)
    inert_in = (F_A1 + F_B1 + F_A2 + F_B2) * y_I0
    P.der(y_Ihdr, (inert_in - F_prg * y_Ihdr - 0.04 * F_rec_tot * (y_Ihdr - 0.12)) / N_HDR)

    # ---- Common downstream purification & blending column
    F_feed_c = F_liq1 + F_liq2
    Q_reb_c = (1350.0 * u_reb_c * stm_drive).held
    V_boil_c = Q_reb_c / DH_VAP * 20.0
    x_feed_c = clamp(
        0.58 + 0.32 * (F_liq1 * y_P1 + F_liq2 * y_P2) / maximum(F_feed_c, 0.25) - 0.12 * y_Ihdr,
        0.42,
        0.90,
    )
    F_dist_c = clamp(0.28 * F_feed_c + 0.22 * (V_boil_c - 0.50 * F_ref_c), 0.08, 2.80)
    F_prod_c = (1.85 * sqrt(maximum(L_col, 0.05)) * F_dem).held

    P.der(L_col, (F_feed_c - F_dist_c - F_prod_c) / A_COL)
    sep_kc = alpha_c * (1.8 + 1.25 * F_ref_c / maximum(F_dist_c, 0.20) + 0.72 * V_boil_c / maximum(F_feed_c, 0.40))
    x_bot_eq = clamp(x_feed_c + (1.0 - x_feed_c) * (sep_kc / (sep_kc + 2.2)), 0.52, 0.996)
    x_top_eq = clamp((1.0 - x_feed_c) * (2.2 / (sep_kc + 2.2)), 0.005, 0.52)
    P.der(x_bot_c, (F_feed_c * (x_bot_eq - x_bot_c)) / M_BOT)
    P.der(x_top_c, ((F_dist_c + F_ref_c) * (x_top_eq - x_top_c)) / M_TOP)

    T_col_eq = 354.0 + 26.0 * x_bot_c + 1.1 * (P_hdr - 13.0)
    P.der(T_col, (Q_reb_c - 0.82 * V_boil_c * 1400.0 + 45.0 * F_feed_c * (T_hdr - T_col) + 140.0 * (T_col_eq - T_col)) / 1900.0)

    # ---- Shared site steam & cooling-water utility island
    Q_stm_gen = 980.0 * F_fuel_s
    Q_stm_pre = 180.0 * stm_drive * ((F_A1 + F_B1 + F_A2 + F_B2) / 6.7)
    Q_stm_use = Q_reb_c + Q_stm_pre + Q_site_stm
    P.der(P_stm, (Q_stm_gen - Q_stm_use - 20.0 * (P_stm - 18.5)) / C_STM)
    T_trim_eq = T_FEED + 4.5 * (P_stm - 18.5)
    P.der(T_stm_trim, (T_trim_eq - T_stm_trim) / 3.5)

    Q_cw_load = Q_cool1 + Q_cool2 + Q_hdr_cool + 0.35 * Q_reb_c
    Q_cw_rej = 4400.0 * (F_ct_air ** 0.72) * maximum(T_cw - T_AMB, 0.5)
    P.der(T_cw, (Q_cw_load - Q_cw_rej) / C_CW)

    # ---- Outputs & safety interlocks (16 tracked + 3 zone + 2 measured DV = 21 outputs)
    P.out('T_r1', T_r1, range=(345.0, 460.0), band=1.5, track=True, target=(370.0, 422.0),
          lo=355.0, hi=440.0, trip=(338.0, 462.0), unit='K')
    P.out('P_r1', P_r1, range=(8.0, 29.0), band=0.4, track=True, target=(11.0, 22.0),
          lo=9.5, hi=25.0, trip=(6.5, 30.0), unit='bar')
    P.out('y_A1', y_A1, range=(0.08, 0.65), band=0.012, track=True, target=(0.18, 0.48),
          lo=0.12, hi=0.58, unit='frac')
    P.out('y_B1', y_B1, range=(0.08, 0.65), band=0.012, track=True, target=(0.18, 0.48),
          lo=0.12, hi=0.58, unit='frac')
    P.out('L_s1', L_s1, range=(0.4, 4.0), band=0.10, track=True, target=(1.1, 3.0),
          lo=0.65, hi=3.5, trip=(0.25, 4.2), unit='m')

    P.out('T_r2', T_r2, range=(345.0, 465.0), band=1.5, track=True, target=(372.0, 428.0),
          lo=355.0, hi=444.0, trip=(338.0, 468.0), unit='K')
    P.out('P_r2', P_r2, range=(8.0, 29.5), band=0.4, track=True, target=(11.5, 23.0),
          lo=9.5, hi=25.5, trip=(6.5, 30.5), unit='bar')
    P.out('y_A2', y_A2, range=(0.08, 0.65), band=0.012, track=True, target=(0.18, 0.48),
          lo=0.12, hi=0.58, unit='frac')
    P.out('y_B2', y_B2, range=(0.08, 0.65), band=0.012, track=True, target=(0.18, 0.48),
          lo=0.12, hi=0.58, unit='frac')
    P.out('L_s2', L_s2, range=(0.4, 4.2), band=0.10, track=True, target=(1.2, 3.2),
          lo=0.65, hi=3.6, trip=(0.25, 4.3), unit='m')

    P.out('P_hdr', P_hdr, range=(5.0, 23.0), band=0.35, track=True, target=(8.0, 17.5),
          lo=6.5, hi=20.0, trip=(4.0, 24.5), unit='bar')
    P.out('T_hdr', T_hdr, range=(305.0, 410.0), band=1.5, track=True, target=(315.0, 375.0),
          lo=308.0, hi=395.0, unit='K')
    P.out('L_col', L_col, range=(0.4, 4.4), band=0.10, track=True, target=(1.2, 3.3),
          lo=0.65, hi=3.8, trip=(0.25, 4.6), unit='m')
    P.out('x_bot_c', x_bot_c, range=(0.72, 0.995), band=0.007, track=True, target=(0.84, 0.97),
          lo=0.78, hi=0.990, unit='frac')
    P.out('P_stm', P_stm, range=(9.0, 29.0), band=0.40, track=True, target=(14.0, 23.5),
          lo=11.0, hi=26.0, trip=(7.5, 30.0), unit='bar')
    P.out('T_cw', T_cw, range=(297.0, 338.0), band=0.60, track=True, target=(300.0, 316.0),
          lo=298.0, hi=325.0, trip=(296.2, 340.0), unit='K')

    P.out('y_Ihdr', y_Ihdr, range=(0.02, 0.50), band=0.012, lo=0.03, hi=0.38, unit='frac')
    P.out('x_top_c', x_top_c, range=(0.005, 0.48), band=0.010, lo=0.008, hi=0.36, unit='frac')
    P.out('T_col', T_col, range=(335.0, 428.0), band=1.5, lo=345.0, hi=415.0, unit='K')
    P.out('F_dem', F_dem, range=(0.70, 1.30), band=0.02, dv=True, unit='1')
    P.out('Q_site_stm', Q_site_stm, range=(140.0, 580.0), band=12.0, dv=True, unit='kJ/min')
    return P
