"""Data center direct-to-chip liquid cooling (CDU) and chiller plant thermal management.

Coupled thermal-hydraulic model linking high-density compute cold plates, a secondary
Coolant Distribution Unit (CDU) plate heat exchanger, a primary chilled-water loop with a
waterside economizer, and a vapor-compression chiller + cooling tower governed by a
Gordon-Ng thermodynamic COP law (Gordon, Ng & Chua 1995; Gordon & Ng 2000).

Key dynamic features:
  - One-sided boundary parking: under low IT compute load and cool wet-bulb conditions, the
    waterside economizer carries the heat and the chiller compressor parks at 0% (free
    cooling boundary); under peak AI compute bursts and hot wet-bulb afternoons, secondary
    supply temperature and die temperature ride their upper thermal limits.
  - Nonlinear chiller COP depending on both evaporator-condenser lift and part-load ratio,
    coupled with cubic pump power laws (energy vs temperature trade-off).
  - Safety shutdown interlocks (`trip=`) on silicon die overtemperature, secondary supply
    condensation/overheating, and chiller evaporator freeze protection.

Units: kW, kg/s, degC (K internally for Carnot COP), kJ/K, model time in seconds
(`time_unit=1.0`), `dt=15.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
from hflash.engine.expr import maximum, relu, sqrt
from hflash.engine.solver import Plant

INF = float('inf')

# Fluid heat capacities (kJ / (kg K))
CP_SEC = 4.00            # secondary water/glycol coolant
CP_PRI = 4.186           # primary chilled water

# Lumped thermal capacitances (kJ / K) for 600 kW nominal AI liquid-cooled pod
C_DIE = 140.0            # silicon + copper cold-plate assembly (fast: tau ~ 8 s)
C_SEC_R = 1100.0         # secondary return manifold & rack piping
C_SEC_S = 1100.0         # secondary supply manifold & CDU secondary side
C_PRI_R = 2400.0         # primary return piping & CDU primary side
C_PRI_S = 2600.0         # chiller evaporator + primary buffer tank
C_CW = 3600.0            # condenser water sump & cooling tower basin

# Maximum flows and rated heat transfer conductances (kW / K)
M_SEC_MAX = 27.0         # secondary CDU pump max mass flow, kg/s
M_PRI_MAX = 26.0         # primary chilled-water pump max mass flow, kg/s
UA_CP_NOM = 18.2         # cold-plate to coolant conductance at nominal flow, kW/K
UA_CDU_NOM = 56.0        # CDU plate HX conductance at nominal flows, kW/K
UA_ECON = 24.0           # waterside free-cooling economizer HX conductance, kW/K
UA_CT_NOM = 105.0        # cooling tower rejection conductance at full fan/flow, kW/K

# Chiller thermodynamic parameters (Gordon-Ng Carnot + internal irreversibility & PLR)
Q_CH_MAX = 1200.0        # rated mechanical chiller capacity at nominal lift, kW
DT_EVAP_APP = 3.0        # evaporator refrigerant approach, K
DT_COND_APP = 4.0        # condenser refrigerant approach, K
ETA_CARNOT = 0.44        # rated second-law Carnot fraction
DT_IRREV = 4.5           # internal thermodynamic loss equivalent lift, K

# Rated auxiliary pump & fan electric powers (cubic affinity law), kW
P_PUMP_SEC_MAX = 18.0
P_PUMP_PRI_MAX = 28.0


def dc_chiller():
    """Data center liquid-cooling CDU and chiller plant: secondary supply temperature,
    rack coolant delta-T, and primary supply temperature controlled by chiller compressor
    speed, secondary CDU pump speed, and primary/tower loop speed."""
    P = Plant('dc_chiller', dt=15.0, time_unit=1.0, substeps=4, refresh=True)

    # ---- Manipulated variables (3)
    u_comp = P.mv('u_comp', 0.0, 1.0, 0.08, 0.50, unit='frac')         # chiller compressor command (0 = off)
    u_sec = P.mv('u_sec', 0.15, 1.0, 0.10, 0.55, unit='frac')          # secondary CDU pump speed
    u_pri = P.mv('u_pri', 0.15, 1.0, 0.10, 0.55, unit='frac')          # primary pump + tower fan command

    # ---- Loads / disturbances (2)
    Q_it = P.load('Q_it', 600.0, 150.0, 1050.0, measured=True, unit='kW')  # IT compute heat load, kW
    T_wb = P.load('T_wb', 20.0, 6.0, 30.0, measured=True, unit='degC')       # outdoor wet-bulb temp, degC

    # ---- Equipment parameters (3)
    ua_cdu = P.param('ua_cdu', 1.0, 0.72, 1.12)           # CDU plate HX fouling factor
    eta_ch = P.param('eta_ch', 1.0, 0.84, 1.10)           # chiller compressor efficiency factor
    ua_ct = P.param('ua_ct', 1.0, 0.75, 1.12)             # cooling tower effectiveness factor

    # ---- States (6 ODE states, degC)
    T_die = P.state('T_die', 66.0, lo=15.0, hi=130.0, scale=10.0)
    T_sec_r = P.state('T_sec_r', 38.0, lo=10.0, hi=85.0, scale=5.0)
    T_sec_s = P.state('T_sec_s', 28.0, lo=5.0, hi=75.0, scale=5.0)
    T_pri_s = P.state('T_pri_s', 17.0, lo=0.0, hi=60.0, scale=5.0)
    T_pri_r = P.state('T_pri_r', 27.0, lo=2.0, hi=65.0, scale=5.0)
    T_cw = P.state('T_cw', 29.0, lo=2.0, hi=65.0, scale=5.0)

    # ---- Hydraulic flows
    m_sec = M_SEC_MAX * u_sec
    m_pri = M_PRI_MAX * u_pri

    # ---- Cold-plate to secondary coolant heat transfer
    T_sec_m = 0.5 * (T_sec_s + T_sec_r)
    ua_cp = UA_CP_NOM * (u_sec / 0.55) ** 0.40
    Q_cp = (ua_cp * (T_die - T_sec_m)).held
    P.der(T_die, (Q_it - Q_cp) / C_DIE)
    P.der(T_sec_r, (m_sec * CP_SEC * (T_sec_s - T_sec_r) + Q_cp) / C_SEC_R)

    # ---- CDU plate heat exchanger (harmonic flow-dependent conductance, exact energy match)
    fs_p = (u_sec / 0.55) ** 0.70
    fp_p = (u_pri / 0.55) ** 0.70
    ua_cdu_eff = ua_cdu * UA_CDU_NOM * (2.0 * fs_p * fp_p) / maximum(fs_p + fp_p, 1e-4)
    T_pri_m = 0.5 * (T_pri_s + T_pri_r)
    Q_cdu = (ua_cdu_eff * (T_sec_m - T_pri_m)).held
    P.der(T_sec_s, (m_sec * CP_SEC * (T_sec_r - T_sec_s) - Q_cdu) / C_SEC_S)
    P.der(T_pri_r, (m_pri * CP_PRI * (T_pri_s - T_pri_r) + Q_cdu) / C_PRI_R)

    # ---- Chiller evaporator + Gordon-Ng COP + waterside free-cooling economizer
    T_evap_K = T_pri_s - DT_EVAP_APP + 273.15
    T_cond_K = T_cw + DT_COND_APP + 273.15
    dT_lift = maximum(T_cond_K - T_evap_K, 5.0)

    # Mechanical capacity degrades slightly with lift; vanishes cleanly at u_comp = 0
    cap_lift = maximum(1.0 - 0.010 * (dT_lift - 19.0), 0.40)
    Q_evap = (Q_CH_MAX * relu(u_comp) * cap_lift).held

    # Gordon-Ng thermodynamic COP with part-load efficiency curve (peaks around u_comp ~ 0.6)
    plr_fac = (relu(u_comp) + 0.08) / (0.12 + 0.84 * relu(u_comp) + 0.22 * relu(u_comp) * relu(u_comp))
    cop = (eta_ch * ETA_CARNOT * (T_evap_K / (dT_lift + DT_IRREV)) * plr_fac).held
    P_comp = Q_evap / maximum(cop, 0.5)

    # Waterside economizer opens smoothly whenever primary return rises above condenser water
    # (C1 smooth softplus avoids singular Jacobian when compressor parks at u_comp = 0)
    dT_ec = T_pri_r - T_cw
    ec_drive = 0.5 * (dT_ec + sqrt(dT_ec * dT_ec + 0.25, 1e-12))
    Q_econ = (UA_ECON * (u_pri / 0.55) ** 0.50 * ec_drive).held

    P.der(T_pri_s, (m_pri * CP_PRI * (T_pri_r - T_pri_s) - Q_evap - Q_econ) / C_PRI_S)

    # ---- Condenser & cooling tower loop (1st law: rejects Q_evap + P_comp + Q_econ)
    Q_ct = ua_ct * UA_CT_NOM * (u_pri ** 0.65) * relu(T_cw - T_wb)
    P.der(T_cw, (Q_evap + P_comp + Q_econ - Q_ct) / C_CW)

    # ---- Total cooling plant electric power
    P_pumps = P_PUMP_SEC_MAX * (u_sec ** 3) + P_PUMP_PRI_MAX * (u_pri ** 3)
    P_tot = P_comp + P_pumps

    # ---- Outputs & safety interlocks
    P.out('T_sec_s', T_sec_s, range=(14.0, 44.0), band=0.4, track=True, target=(22.0, 35.0),
          lo=16.0, hi=40.0, trip=(8.0, 48.0), unit='degC')
    P.out('dT_sec', T_sec_r - T_sec_s, range=(2.0, 20.0), band=0.4, track=True, target=(6.5, 13.5),
          lo=3.0, hi=17.0, unit='degC')
    P.out('T_pri_s', T_pri_s, range=(6.0, 34.0), band=0.4, track=True, target=(12.0, 25.0),
          lo=8.0, hi=32.0, trip=(3.0, 44.0), unit='degC')
    P.out('T_die', T_die, range=(35.0, 95.0), band=1.0, hi=80.0, trip=(-INF, 92.0), unit='degC')
    P.out('P_tot', P_tot, range=(10.0, 320.0), band=5.0, hi=260.0, unit='kW')
    P.out('COP', cop, range=(1.5, 10.0), band=0.1, unit='1')
    P.out('Q_it', Q_it, range=(100.0, 1100.0), band=15.0, dv=True, unit='kW')
    P.out('T_wb', T_wb, range=(4.0, 32.0), band=0.5, dv=True, unit='degC')
    return P
