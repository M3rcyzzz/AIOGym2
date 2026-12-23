"""Counter-current rotary calcining / cement kiln with transport lag (4 MVs, 10 ODE states).

Clean-room MIT mechanistic rotary kiln model combining 3 sequential counter-current solid
bed zones (preheat, calcining, burning/sintering) whose solid advection residence time is
modulated by kiln rotation speed (`N_kiln`), endothermic Arrhenius calcination kinetics
(CaCO3 -> CaO + CO2), burning-zone flame radiation, induced-draft excess oxygen combustion,
and refractory shell heat loss following Spang (1972) and Stadler et al. (2011).

Key dynamic features for multivariable supervisory control:
  - Genuine multi-zone counter-current solid advection lag whose transport speed varies
    with kiln rotation speed (`N_kiln`).
  - Strongly nonlinear flame radiation (T^4) coupled to endothermic calcination heat sink.
  - Combustion stoichiometry coupling between main burner fuel, ID-fan air, and excess O2.
  - Safety shutdown interlocks (`trip=`) on burning-zone refractory melt, low-O2 CO
    explosion hazard, and back-end baghouse gas overtemperature.

Units: kg/min, K, %, rpm, model time in minutes (`time_unit=60.0`), `dt=30.0` s.
100% clean-room MIT implementation from published open literature kiln balances.
"""
import math

from hflash.engine.expr import clamp, exp, maximum, relu
from hflash.engine.solver import Plant

INF = float('inf')

# Solid bed, gas-phase & shell holdups / heat capacities
M_S_ZONE = 420.0      # solid bed mass per axial zone, kg
M_G_ZONE = 75.0       # gas mass per axial zone, kg
C_SHELL = 9500.0      # kiln refractory shell thermal mass, kJ/K
CP_SOL = 1.05         # solid limestone/clinker specific heat, kJ/(kg K)
CP_GAS = 1.18         # hot flue-gas specific heat, kJ/(kg K)
T_RAW_IN = 340.0      # raw meal inlet temperature, K
T_AIR_IN = 420.0      # preheated secondary combustion air temperature, K
T_AMB = 300.0         # ambient temperature, K

# Combustion & endothermic calcination parameters
LHV_FUEL = 34000.0    # pulverized fuel lower heating value, kJ/kg
STOICH_AIR = 10.5     # stoichiometric air-to-fuel mass ratio, kg air / kg fuel
DH_CALC = 1780.0      # endothermic calcination heat per kg raw meal converted, kJ/kg
DH_MOIST = 2450.0     # moisture evaporation enthalpy, kJ/kg
E_CALC_R = 14500.0    # calcination activation energy / R, K
K_CALC0 = 0.24 * math.exp(E_CALC_R / 1180.0)   # 1/min at 1180 K

# Gas-to-solid heat transfer coefficients (kJ/(min K))
UA_GS1 = 360.0        # preheat zone convection
UA_GS2 = 340.0        # calcining zone convection + radiation
UA_GS3 = 520.0        # burning zone intense flame radiation
UA_SHL_IN = 22.0      # bed/gas to refractory shell conductance
UA_SHL_AMB = 36.0     # refractory shell ambient convection/radiation loss


def rotary_kiln():
    """4-MV counter-current rotary calcining kiln."""
    P = Plant('rotary_kiln', dt=30.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (4)
    F_fuel = P.mv('F_fuel', 4.0, 15.0, 0.65, 9.0, unit='kg/min')         # main burner fuel flow, kg/min
    F_air = P.mv('F_air', 55.0, 185.0, 8.0, 118.0, unit='kg/min')        # ID fan combustion air flow, kg/min
    N_kiln = P.mv('N_kiln', 1.2, 4.5, 0.22, 2.6, unit='rpm')          # kiln rotation speed, rpm
    F_raw = P.mv('F_raw', 35.0, 115.0, 5.0, 72.0, unit='kg/min')         # raw meal solid feed rate, kg/min

    # ---- Loads / disturbances (2)
    w_moist = P.load('w_moist', 0.06, 0.02, 0.12, measured=True, unit='frac')  # raw meal moisture mass frac
    h_fuel = P.load('h_fuel', 1.00, 0.85, 1.15, unit='1')                   # fuel heating value drift

    # ---- Equipment & kinetic parameters (3)
    k_calc = P.param('k_calc', 1.0, 0.82, 1.18)           # limestone calcination reactivity
    ua_w = P.param('ua_wall', 1.0, 0.78, 1.22)            # refractory shell heat loss factor
    k_adv = P.param('k_adv', 1.0, 0.84, 1.16)             # solid bed transport speed factor

    # ---- States (10 ODE states)
    T_s1 = P.state('T_s1', 735.0, lo=340.0, hi=1400.0, scale=30.0)
    T_s2 = P.state('T_s2', 1155.0, lo=450.0, hi=1700.0, scale=35.0)
    T_s3 = P.state('T_s3', 1485.0, lo=700.0, hi=1950.0, scale=40.0)
    x_c1 = P.state('x_c1', 0.04, lo=0.0, hi=1.0, scale=0.08)
    x_c2 = P.state('x_c2', 0.56, lo=0.0, hi=1.0, scale=0.08)
    x_c3 = P.state('x_c3', 0.92, lo=0.0, hi=1.0, scale=0.05)
    T_g1 = P.state('T_g1', 760.0, lo=360.0, hi=1300.0, scale=30.0)
    T_g2 = P.state('T_g2', 1620.0, lo=700.0, hi=2250.0, scale=45.0)
    y_O2 = P.state('y_O2', 0.042, lo=1e-4, hi=0.21, scale=0.015)
    T_shl = P.state('T_shell', 680.0, lo=310.0, hi=1100.0, scale=25.0)

    # ---- Solid bed advection rates (modulated by kiln rotation speed N_kiln!)
    F_s12 = (k_adv * F_raw * (0.45 + 0.55 * N_kiln / 2.6)).held
    F_s23 = (k_adv * F_raw * (0.40 + 0.60 * N_kiln / 2.6)).held

    # ---- Combustion heat release & excess oxygen balance
    F_air_req = F_fuel * STOICH_AIR
    # Incomplete combustion caps heat release smoothly if O2 starves
    f_comb = clamp(F_air / maximum(F_air_req, 1.0), 0.35, 1.0)
    Q_burn = (F_fuel * h_fuel * LHV_FUEL * f_comb).held
    F_gas = F_air + F_fuel

    # Excess O2 mass/molar proxy in kiln flue gas (21% in air minus combustion demand)
    y_O2_in = 0.21 * relu(F_air - F_air_req) / maximum(F_gas, 20.0)
    P.der(y_O2, (F_gas * (y_O2_in - y_O2)) / (M_G_ZONE * 1.8))

    # ---- Endothermic calcination rates across the 3 axial solid zones
    r_c1 = (k_calc * K_CALC0 * exp(-E_CALC_R / maximum(T_s1, 320.0)) * relu(1.0 - x_c1)).held
    r_c2 = (k_calc * K_CALC0 * exp(-E_CALC_R / maximum(T_s2, 320.0)) * relu(1.0 - x_c2)).held
    r_c3 = (k_calc * K_CALC0 * exp(-E_CALC_R / maximum(T_s3, 320.0)) * relu(1.0 - x_c3)).held

    P.der(x_c1, (F_raw * (0.0 - x_c1) + M_S_ZONE * r_c1) / M_S_ZONE)
    P.der(x_c2, (F_s12 * (x_c1 - x_c2) + M_S_ZONE * r_c2) / M_S_ZONE)
    P.der(x_c3, (F_s23 * (x_c2 - x_c3) + M_S_ZONE * r_c3) / M_S_ZONE)

    # ---- Counter-current gas-to-solid heat exchange (gas flows 2 -> 1; solid flows 1 -> 2 -> 3)
    # Burning zone (3) gets radiative + convective heat from hot flame gas T_g2
    rad_3 = 1.0 + 0.55 * ((T_g2 / 1600.0) ** 3)
    Q_gs3 = (UA_GS3 * rad_3 * (T_g2 - T_s3)).held
    Q_gs2 = (UA_GS2 * (0.55 * T_g2 + 0.45 * T_g1 - T_s2)).held
    Q_gs1 = (UA_GS1 * (T_g1 - T_s1)).held
    Q_moist = F_raw * w_moist * DH_MOIST
    Q_shl_in = UA_SHL_IN * (0.5 * (T_s3 + T_g2) - T_shl)
    Q_shl_out = ua_w * UA_SHL_AMB * (T_shl - T_AMB)

    P.der(T_s1, (F_raw * CP_SOL * (T_RAW_IN - T_s1) + Q_gs1 - Q_moist - M_S_ZONE * r_c1 * DH_CALC) / (M_S_ZONE * CP_SOL))
    P.der(T_s2, (F_s12 * CP_SOL * (T_s1 - T_s2) + Q_gs2 - M_S_ZONE * r_c2 * DH_CALC) / (M_S_ZONE * CP_SOL))
    P.der(T_s3, (F_s23 * CP_SOL * (T_s2 - T_s3) + Q_gs3 - 0.4 * Q_shl_in - M_S_ZONE * r_c3 * DH_CALC) / (M_S_ZONE * CP_SOL))

    P.der(T_g2, (F_gas * CP_GAS * (T_AIR_IN - T_g2) + Q_burn - Q_gs3 - 0.5 * Q_gs2 - 0.6 * Q_shl_in) / (M_G_ZONE * CP_GAS))
    P.der(T_g1, (F_gas * CP_GAS * (T_g2 - T_g1) - 0.5 * Q_gs2 - Q_gs1) / (M_G_ZONE * CP_GAS))
    P.der(T_shl, (Q_shl_in - Q_shl_out) / C_SHELL)

    O2_pct = 100.0 * y_O2

    # ---- Outputs & safety interlocks (7 non-dv CVs + 1 DV = 8 outputs)
    P.out('T_s3', T_s3, range=(1180.0, 1740.0), band=12.0, track=True, target=(1350.0, 1610.0),
          lo=1240.0, hi=1680.0, trip=(1100.0, 1760.0), unit='K')
    P.out('x_c3', x_c3, range=(0.60, 0.995), band=0.012, track=True, target=(0.82, 0.97),
          lo=0.72, hi=0.992, unit='frac')
    P.out('O2_pct', O2_pct, range=(0.2, 12.0), band=0.25, track=True, target=(2.0, 6.8),
          lo=1.2, hi=9.0, trip=(0.45, 13.5), unit='%')
    P.out('T_g1', T_g1, range=(680.0, 1180.0), band=10.0, track=True, target=(790.0, 1060.0),
          lo=720.0, hi=1110.0, trip=(620.0, 1190.0), unit='K')
    P.out('T_s2', T_s2, range=(850.0, 1450.0), band=12.0, lo=920.0, hi=1380.0, unit='K')
    P.out('T_shell', T_shl, range=(420.0, 920.0), band=8.0, hi=840.0, trip=(-INF, 920.0), unit='K')
    P.out('T_g2', T_g2, range=(1150.0, 2050.0), band=18.0, hi=1950.0, unit='K')
    P.out('w_moist', w_moist, range=(0.015, 0.13), band=0.004, dv=True, unit='frac')
    return P
