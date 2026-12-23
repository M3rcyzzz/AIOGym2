"""Dual-pressure Heat Recovery Steam Generator (HRSG) & steam header (5 MVs, 10 ODE states).

Clean-room MIT mechanistic power-plant steam network behind a gas turbine combining:
  - High-pressure (HP) evaporator drum with steam-bubble void fraction producing genuine
    shrink-and-swell inverse response (RHP zero) on drum water level.
  - Two-stage HP superheater with inter-stage attemperator desuperheating water spray.
  - HP-to-LP steam bypass/letdown valve coupling high- and low-pressure steam headers.
  - Low-pressure (LP) drum and economizer feedwater thermal coupling.
Following Ordys, Pike, Johnson, Katebi & Grimble (1994) and Flynn (2003).

Key dynamic features for multivariable supervisory control:
  - Shrink-and-swell RHP zero on HP drum level (`L_hp`) + slow integrating inventory.
  - Tightly coupled multi-pressure steam header balance (`P_hp`, `P_lp`, `T_sh2`).
  - Safety shutdown interlocks (`trip=`) on HP drum dryout/carryover, superheater creep
    overtemperature, and drum overpressure.

Units: bar, degC, kg/s, m, MW, model time in minutes (`time_unit=60.0`), `dt=10.0` s.
100% clean-room MIT implementation from published open literature balances.
"""
from hflash.engine.expr import clamp, log, maximum, relu
from hflash.engine.flow import root
from hflash.engine.solver import Plant

INF = float('inf')

# HRSG capacities, cross-sections & physical constants
C_P_HP = 18.0         # HP drum pressure storage capacitance, kg/bar (scaled /min)
A_D_HP = 14.0         # HP drum water inventory per meter, (kg/s)*min / m
K_SWELL = 1.85        # apparent level swell sensitivity to void fraction, m
TAU_ALPHA = 0.55      # steam bubble residence/void time constant, min
C_SH1 = 65.0          # primary superheater thermal capacitance, MJ/K
C_SH2 = 55.0          # secondary superheater thermal capacitance, MJ/K
C_P_LP = 12.0         # LP drum pressure capacitance
A_D_LP = 11.0         # LP drum water inventory per meter
C_EC = 70.0           # HP economizer thermal capacitance, MJ/K
C_HDR = 15.0          # common process steam header capacitance

CP_W = 0.0042         # water specific heat, MJ/(kg K)
CP_S = 0.0024         # superheated steam specific heat, MJ/(kg K)
H_FG_HP = 1.55        # HP latent heat of vaporization, MJ/kg
H_FG_LP = 2.02        # LP latent heat of vaporization, MJ/kg
T_FW_IN = 115.0       # deaerator feedwater inlet temp, degC
T_SPRAY = 130.0       # attemperator spray water temp, degC

# Valve flow conductances
K_HP_V = 3.58         # HP turbine admission valve, kg/(s bar^0.5)
K_BYP = 1.35          # HP-to-LP letdown bypass valve, kg/(s bar^0.5)
K_LP_OUT = 3.45       # LP header consumer conductance, kg/(s bar^0.5)
P_TURB_EX = 12.0      # HP turbine back-pressure, bar
P_LP_SINK = 3.0       # LP steam network sink pressure, bar


def hrsg_steam_net():
    """5-MV dual-pressure HRSG steam drum, attemperator superheater & header network."""
    P = Plant('hrsg_steam_net', dt=10.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (5)
    F_fw_hp = P.mv('F_fw_hp', 10.0, 40.0, 2.2, 22.3, unit='kg/s')      # HP feedwater flow, kg/s
    F_fw_lp = P.mv('F_fw_lp', 2.0, 18.0, 1.0, 5.8, unit='kg/s')        # LP feedwater flow, kg/s
    F_spray = P.mv('F_spray', 0.0, 6.0, 0.4, 1.6, unit='kg/s')         # attemperator spray water, kg/s
    u_hp = P.mv('u_hp', 0.20, 1.00, 0.06, 0.65, unit='frac')           # HP turbine admission valve
    u_byp = P.mv('u_byp', 0.05, 0.90, 0.06, 0.30, unit='frac')         # HP-to-LP letdown bypass valve

    # ---- Loads / disturbances (2)
    Q_gt = P.load('Q_gt', 95.0, 65.0, 130.0, measured=True, unit='MW')  # gas turbine exhaust heat load, MW
    dT_exh = P.load('dT_exh', 0.0, -35.0, 35.0, unit='degC')              # exhaust gas temperature offset, degC

    # ---- Equipment parameters (3)
    ua_hp = P.param('ua_hp', 1.0, 0.80, 1.15)             # HP evaporator heat-transfer factor
    ua_sh = P.param('ua_sh', 1.0, 0.78, 1.15)             # superheater fouling factor
    c_vlv = P.param('c_vlv', 1.0, 0.85, 1.15)             # steam valve trim factor

    # ---- States (10 ODE states)
    P_hp = P.state('P_hp', 72.0, lo=25.0, hi=125.0, scale=8.0)
    V_w_hp = P.state('V_w_hp', 24.0, lo=4.0, hi=55.0, scale=4.0)
    alpha_hp = P.state('alpha_hp', 0.28, lo=0.02, hi=0.80, scale=0.08)
    T_sh1 = P.state('T_sh1', 425.0, lo=260.0, hi=620.0, scale=20.0)
    T_sh2 = P.state('T_sh2', 510.0, lo=300.0, hi=660.0, scale=20.0)
    P_lp = P.state('P_lp', 10.5, lo=3.5, hi=26.0, scale=2.0)
    V_w_lp = P.state('V_w_lp', 18.0, lo=3.0, hi=45.0, scale=4.0)
    T_ec = P.state('T_ec', 245.0, lo=110.0, hi=340.0, scale=15.0)
    T_hdr = P.state('T_hdr', 225.0, lo=140.0, hi=380.0, scale=15.0)
    P_hdr = P.state('P_hdr', 9.2, lo=3.2, hi=22.0, scale=2.0)

    # ---- Saturation temperatures (smooth logarithmic steam-table fit, degC)
    T_sat_hp = 100.0 + 44.5 * log(maximum(P_hp, 1.0))
    T_sat_lp = 100.0 + 36.5 * log(maximum(P_lp, 1.0))

    # ---- Gas-path heat split across SH2 -> SH1 -> HP evap -> HP econ -> LP evap
    T_gas_in = 585.0 + dT_exh + 0.55 * (Q_gt - 95.0)
    Q_sh2_g = (ua_sh * 0.14 * Q_gt * clamp((T_gas_in - T_sh2) / 90.0, 0.25, 2.2)).held
    Q_sh1_g = (ua_sh * 0.16 * Q_gt * clamp((T_gas_in - 45.0 - T_sh1) / 115.0, 0.25, 2.2)).held
    Q_ev_hp = (ua_hp * 0.44 * Q_gt * clamp((T_gas_in - 130.0 - T_sat_hp) / 165.0, 0.30, 2.0)).held
    Q_ec_g = 0.12 * Q_gt
    Q_ev_lp = (0.14 * Q_gt * clamp((340.0 + 0.5 * dT_exh - T_sat_lp) / 155.0, 0.30, 2.0)).held

    # ---- HP Economizer & Drum Evaporator (with genuine shrink-and-swell void dynamics)
    P.der(T_ec, (F_fw_hp * CP_W * (T_FW_IN - T_ec) + Q_ec_g) / C_EC)

    # Subcooling condensation reduces effective boiling when cold feedwater increases
    Q_sub_hp = F_fw_hp * CP_W * relu(T_sat_hp - T_ec)
    m_ev_hp = maximum((Q_ev_hp - Q_sub_hp) / H_FG_HP, 1.0)
    F_hp_turb = (c_vlv * K_HP_V * u_hp * root(P_hp - P_TURB_EX, 0.5)).held
    F_hp_byp = (c_vlv * K_BYP * u_byp * root(P_hp - P_lp, 0.5)).held
    F_s_hp = F_hp_turb + F_hp_byp

    # Mild blowdown/inventory bleed keeps steady-state well-posed while preserving slow integrating behavior
    F_bd_hp = 0.08 * (V_w_hp - 24.0)
    P.der(P_hp, (m_ev_hp - F_s_hp) / C_P_HP)
    P.der(V_w_hp, (F_fw_hp - m_ev_hp - F_bd_hp) / 1.0)

    # Steam bubble void fraction: rises with boiling & depressurization, shrinks when cold FW enters!
    alpha_eq = clamp(
        0.16 + 0.0085 * m_ev_hp - 0.0022 * (P_hp - 72.0) - 0.0042 * (F_fw_hp - 22.3),
        0.04,
        0.72,
    )
    P.der(alpha_hp, (alpha_eq - alpha_hp) / TAU_ALPHA)
    L_hp = V_w_hp / A_D_HP + K_SWELL * alpha_hp

    # ---- Two-stage HP Superheater with Inter-Stage Attemperator Spray
    F_sh1 = maximum(F_s_hp, 2.0)
    P.der(T_sh1, (F_sh1 * CP_S * (T_sat_hp - T_sh1) + Q_sh1_g) / C_SH1)
    # Attemperator mixes spray water between SH1 and SH2 (evaporates spray -> sharp cooling)
    F_sh2 = F_sh1 + F_spray
    T_att = T_sh1 - (F_spray * (H_FG_HP + CP_W * relu(T_sat_hp - T_SPRAY))) / maximum(F_sh2 * CP_S, 0.03)
    P.der(T_sh2, (F_sh2 * CP_S * (T_att - T_sh2) + Q_sh2_g) / C_SH2)

    # ---- LP Drum & Process Steam Header
    m_ev_lp = maximum((Q_ev_lp - F_fw_lp * CP_W * relu(T_sat_lp - T_FW_IN)) / H_FG_LP, 0.5)
    F_lp_to_hdr = (4.2 * root(P_lp - P_hdr, 0.2)).held
    F_hdr_out = (K_LP_OUT * root(P_hdr - P_LP_SINK, 0.2)).held
    F_bd_lp = 0.08 * (V_w_lp - 18.0)

    P.der(P_lp, (m_ev_lp + F_hp_byp - F_lp_to_hdr) / C_P_LP)
    P.der(V_w_lp, (F_fw_lp - m_ev_lp - F_bd_lp) / 1.0)
    P.der(P_hdr, (F_lp_to_hdr - F_hdr_out) / C_HDR)
    T_lp_mix = (m_ev_lp * T_sat_lp + F_hp_byp * (0.65 * T_sh1 + 0.35 * T_sat_lp)) / maximum(m_ev_lp + F_hp_byp, 1.0)
    P.der(T_hdr, (F_lp_to_hdr * (T_lp_mix - T_hdr)) / (C_HDR * 1.4))

    L_lp = V_w_lp / A_D_LP
    F_steam_tot = F_sh2 + F_hdr_out

    # ---- Outputs & safety interlocks (8 non-dv CVs + 1 DV = 9 outputs)
    P.out('P_hp', P_hp, range=(42.0, 108.0), band=1.0, track=True, target=(58.0, 88.0),
          lo=48.0, hi=98.0, trip=(34.0, 114.0), unit='bar')
    P.out('L_hp', L_hp, range=(0.5, 4.2), band=0.08, track=True, target=(1.5, 3.0),
          lo=1.0, hi=3.5, trip=(0.45, 4.15), unit='m')
    P.out('T_sh2', T_sh2, range=(380.0, 610.0), band=3.0, track=True, target=(455.0, 555.0),
          lo=410.0, hi=575.0, trip=(340.0, 615.0), unit='degC')
    P.out('P_lp', P_lp, range=(5.0, 22.0), band=0.35, track=True, target=(8.0, 15.5),
          lo=6.0, hi=19.0, trip=(4.0, 23.5), unit='bar')
    P.out('L_lp', L_lp, range=(0.4, 3.6), band=0.08, track=True, target=(1.1, 2.5),
          lo=0.7, hi=3.0, trip=(0.30, 3.7), unit='m')
    P.out('T_sh1', T_sh1, range=(310.0, 560.0), band=3.0, hi=520.0, unit='degC')
    P.out('P_hdr', P_hdr, range=(4.5, 19.0), band=0.35, lo=5.5, hi=16.5, unit='bar')
    P.out('F_steam', F_steam_tot, range=(15.0, 85.0), band=1.5, unit='kg/s')
    P.out('Q_gt', Q_gt, range=(60.0, 135.0), band=2.0, dv=True, unit='MW')
    return P
