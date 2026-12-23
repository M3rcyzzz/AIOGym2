"""Industrial vapor-compression cryogenic heat pump / brine chiller (4 MVs, 8 ODE states).

Clean-room MIT mechanistic refrigeration & heat-pump cycle cooling a sub-zero glycol brine
process loop while rejecting heat to a warm sink, with variable-speed compressor, electronic
expansion valve (EEV), condenser flow, and brine pump following Rasmussen (2005) and
Larsen, Thybo & Stoustrup (2007).

Key dynamic features for multivariable supervisory control:
  - Fast evaporator/condenser refrigerant pressure loops coupled to slow brine & wall
    thermal inertia (~30x timescale separation).
  - Strong cross-coupling between compressor speed and EEV opening on suction superheat
    (`T_sh`) and cooling capacity.
  - Nonlinear compression-ratio COP curve with efficiency drop at high pressure lifts.
  - Safety shutdown interlocks (`trip=`) on low suction superheat (compressor liquid
    floodback), high condenser discharge pressure, and brine evaporator freeze-up.

Units: bar, K, kW, kg/s, s, model time in seconds (`time_unit=1.0`), `dt=5.0` s.
100% clean-room MIT implementation from published open literature cycle balances.
"""
from hflash.engine.expr import clamp, log, maximum, relu
from hflash.engine.flow import root
from hflash.engine.solver import Plant

INF = float('inf')

# Cycle capacities, fluid heat capacities & valve/compressor constants
C_PEV = 2.8           # evaporator refrigerant pressure capacitance, kg/bar
C_PCD = 3.2           # condenser refrigerant pressure capacitance, kg/bar
TAU_SH = 14.0         # suction superheat thermal lag, s
TAU_SC = 18.0         # condenser subcooling thermal lag, s
C_BRINE_S = 520.0     # supply brine header + evaporator thermal mass, kJ/K
C_BRINE_R = 640.0     # process return brine loop thermal mass, kJ/K
C_SINK = 750.0        # condenser cooling water loop thermal mass, kJ/K
C_EV_WALL = 220.0     # evaporator tube-wall thermal mass, kJ/K

CP_BRINE = 3.65       # glycol-water brine specific heat, kJ/(kg K)
CP_WATER = 4.186      # condenser water specific heat, kJ/(kg K)
H_LAT = 165.0         # effective refrigerant latent heat, kJ/kg
K_COMP = 0.88         # compressor swept mass flow constant, kg/(s bar^0.8)
K_EEV = 0.23          # EEV flow conductance, kg/(s bar^0.5)
M_BRINE_MAX = 14.0    # max brine pump mass flow, kg/s
M_COND_MAX = 18.0     # max condenser water mass flow, kg/s
UA_EV_NOM = 24.0      # evaporator wall-to-brine UA, kW/K
UA_CD_NOM = 28.0      # condenser refrigerant-to-water UA, kW/K


def cryo_heatpump():
    """4-MV industrial low-temperature brine chiller / cryogenic heat pump."""
    P = Plant('cryo_heatpump', dt=5.0, time_unit=1.0, substeps=4, refresh=True)

    # ---- Manipulated variables (4)
    u_comp = P.mv('u_comp', 0.15, 1.00, 0.08, 0.58, unit='frac')       # compressor VFD speed command
    u_eev = P.mv('u_eev', 0.12, 1.00, 0.08, 0.52, unit='frac')         # electronic expansion valve opening
    u_cond = P.mv('u_cond', 0.15, 1.00, 0.10, 0.55, unit='frac')       # condenser coolant pump/fan speed
    u_brine = P.mv('u_brine', 0.20, 1.00, 0.10, 0.60, unit='frac')     # cold brine circulation pump speed

    # ---- Loads / disturbances (2)
    Q_load = P.load('Q_load', 110.0, 50.0, 185.0, measured=True, unit='kW')  # process cooling load, kW
    T_sink = P.load('T_sink', 302.0, 290.0, 316.0, unit='K')                # condenser water inlet temp, K

    # ---- Equipment parameters (3)
    eta_v = P.param('eta_v', 1.0, 0.84, 1.12)             # compressor volumetric efficiency factor
    ua_ev = P.param('ua_ev', 1.0, 0.74, 1.15)             # evaporator fouling factor
    ua_cd = P.param('ua_cd', 1.0, 0.74, 1.15)             # condenser fouling factor

    # ---- States (8 ODE states)
    P_ev = P.state('P_ev', 3.4, lo=1.0, hi=10.0, scale=0.8)
    P_cd = P.state('P_cd', 15.2, lo=6.0, hi=30.0, scale=2.0)
    T_sh = P.state('T_sh', 7.5, lo=0.1, hi=35.0, scale=3.0)
    T_sc = P.state('T_sc', 5.5, lo=0.1, hi=25.0, scale=2.5)
    T_br_s = P.state('T_brine_s', 260.0, lo=235.0, hi=295.0, scale=4.0)
    T_br_r = P.state('T_brine_r', 264.0, lo=240.0, hi=305.0, scale=4.0)
    T_snk_o = P.state('T_sink_o', 306.5, lo=288.0, hi=345.0, scale=5.0)
    T_ev_w = P.state('T_ev_wall', 253.0, lo=230.0, hi=295.0, scale=4.0)

    # ---- Saturation temperatures (R410A/CO2-like smooth log curve, K)
    T_sat_ev = 223.0 + 23.0 * log(maximum(P_ev, 0.4))
    T_sat_cd = 223.0 + 33.5 * log(maximum(P_cd, 1.5))

    # ---- Compressor & EEV refrigerant mass flows
    pr_ratio = clamp(P_cd / maximum(P_ev, 0.6), 1.4, 12.0)
    eta_vol = eta_v * maximum(1.0 - 0.032 * (pr_ratio - 1.0), 0.45)
    m_comp = (K_COMP * eta_vol * u_comp * (maximum(P_ev, 0.5) / 3.4) ** 0.85).held
    m_eev = (K_EEV * u_eev * root(P_cd - P_ev, 0.25) * (1.0 + 0.015 * relu(T_sc))).held

    # ---- Evaporator heat transfer & boiling rate
    m_br = M_BRINE_MAX * u_brine
    ua_ev_eff = ua_ev * UA_EV_NOM * (u_brine / 0.60) ** 0.45
    T_br_m = 0.5 * (T_br_s + T_br_r)
    Q_br_to_w = (ua_ev_eff * (T_br_m - T_ev_w)).held
    # Two-phase boiling heat transfer rises with refrigerant mass flow & wall superheat
    Q_evap = (maximum(12.0 + 18.0 * m_eev, 6.0) * relu(T_ev_w - T_sat_ev)).held
    m_boil = Q_evap / H_LAT

    # ---- Compressor electrical power & condenser rejection (1st law)
    # Isentropic-like work scaling with pressure ratio^0.26 - 1
    w_spec = 138.0 * ((pr_ratio ** 0.28) - 1.0) / maximum(0.72 * eta_v, 0.45)
    P_comp = (m_comp * w_spec).held
    m_cd = M_COND_MAX * u_cond
    ua_cd_eff = ua_cd * UA_CD_NOM * (u_cond / 0.55) ** 0.50
    T_cd_m = 0.5 * (T_sink + T_snk_o)
    Q_cond = (ua_cd_eff * relu(T_sat_cd - T_cd_m)).held
    m_cond = Q_cond / H_LAT

    # ---- Pressure & superheat / subcooling dynamics
    P.der(P_ev, (0.55 * m_eev + 0.45 * m_boil - m_comp) / C_PEV)
    P.der(P_cd, (m_comp - 0.55 * m_eev - 0.45 * m_cond) / C_PCD)

    # Suction superheat rises when compressor outpaces EEV liquid feed or wall superheat rises; drops sharply if EEV floods!
    T_sh_eq = clamp(
        7.5 + 18.0 * (u_comp - 1.12 * u_eev) + 12.0 * (m_comp - m_eev) / maximum(m_comp + 0.3, 0.5)
        + 0.40 * (T_ev_w - T_sat_ev - 4.0),
        0.3,
        30.0,
    )
    P.der(T_sh, (T_sh_eq - T_sh) / TAU_SH)

    T_sc_eq = clamp(
        6.0 + 18.0 * (u_cond - 0.85 * u_eev) + 10.0 * (m_cond - m_eev) / maximum(m_comp + 0.3, 0.5)
        + 0.35 * (T_sat_cd - T_cd_m - 6.0),
        0.3,
        22.0,
    )
    P.der(T_sc, (T_sc_eq - T_sc) / TAU_SC)

    # ---- Thermal balances (brine loop, evaporator wall, condenser water)
    P.der(T_ev_w, (Q_br_to_w - Q_evap) / C_EV_WALL)
    P.der(T_br_s, (m_br * CP_BRINE * (T_br_r - T_br_s) - Q_br_to_w) / C_BRINE_S)
    P.der(T_br_r, (m_br * CP_BRINE * (T_br_s - T_br_r) + Q_load) / C_BRINE_R)
    P.der(T_snk_o, (m_cd * CP_WATER * (T_sink - T_snk_o) + Q_cond + 0.15 * P_comp) / C_SINK)

    cop = Q_evap / maximum(P_comp, 2.0)
    dT_brine = T_br_r - T_br_s

    # ---- Outputs & safety interlocks (7 non-dv CVs + 1 DV = 8 outputs)
    P.out('T_brine_s', T_br_s, range=(244.0, 282.0), band=0.5, track=True, target=(252.0, 270.0),
          lo=247.0, hi=276.0, trip=(242.0, 286.0), unit='K')
    P.out('T_sh', T_sh, range=(1.0, 22.0), band=0.4, track=True, target=(4.5, 13.0),
          lo=3.0, hi=18.0, trip=(1.5, 28.0), unit='K')
    P.out('P_cd', P_cd, range=(9.0, 26.5), band=0.35, track=True, target=(12.0, 20.5),
          lo=10.5, hi=23.5, trip=(7.5, 27.0), unit='bar')
    P.out('dT_brine', dT_brine, range=(1.0, 12.0), band=0.20, track=True, target=(2.2, 6.5),
          lo=1.4, hi=9.5, unit='K')
    P.out('P_ev', P_ev, range=(1.5, 7.5), band=0.15, lo=1.8, hi=6.5, trip=(1.2, 8.5), unit='bar')
    P.out('T_sc', T_sc, range=(1.0, 18.0), band=0.4, lo=2.0, hi=15.0, unit='K')
    P.out('COP', cop, range=(1.0, 8.0), band=0.12, unit='1')
    P.out('Q_load', Q_load, range=(45.0, 195.0), band=3.0, dv=True, unit='kW')
    return P
