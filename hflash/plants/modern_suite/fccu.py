"""Fluid Catalytic Cracking Unit (FCCU) as a mechanistic Plant table.

Coupled reactor-riser and dense-bed catalyst regenerator built from first-principles
material, coke, oxygen, energy, and vessel pressure balances following Hovd & Skogestad
(1993), McFarlane et al. (1993), Grosdidier et al. (1993), Lee & Groves (1985), and
Weekman & Nace (1970) three-lump cracking kinetics.

Key dynamic features for multivariable supervisory control:
  - Strong thermal recycle loop: hot regenerated catalyst supplies endothermic riser
    cracking and feed vaporization, while deposited coke fuels regenerator combustion.
  - High-condition-number MIMO coupling between reactor temperature, regenerator bed
    temperature, and regenerator-to-reactor differential pressure (which hydraulically
    drives catalyst circulation through the slide valve).
  - CO/CO2 combustion selectivity shift and dilute-phase cyclone afterburning at excess
    oxygen and high bed temperature.
  - Safety shutdown interlocks (`trip=`) on regenerator bed overtemperature, cyclone
    afterburning, reactor temperature extremes, and reverse-flow differential pressure.

Units: kg, kmol, kJ, K, kPa, model time in minutes (`time_unit=60.0`), `dt=30.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
from hflash.engine.expr import clamp, exp, maximum, relu, sqrt
from hflash.engine.flow import root
from hflash.engine.solver import Plant

INF = float('inf')

# Universal gas constant (kJ / (kmol K)) and molecular weights (kg / kmol)
R_GAS = 8.314462618
MW_AIR = 28.97
MW_COKE_C = 12.011
MW_FG = 29.6
MW_VG = 95.0

# Holdups and heat capacities (representative industrial Model-IV scale unit)
M_RX = 35000.0        # reactor/stripper catalyst inventory, kg
M_REG = 140000.0      # regenerator dense-bed catalyst inventory, kg
N_GAS_REG = 26.0      # regenerator dense-bed gas molar holdup, kmol
V_REG = 420.0         # regenerator gas volume, m3
V_RX = 280.0          # reactor/disengager vapour volume, m3
CP_CAT = 1.15         # catalyst specific heat, kJ/(kg K)
CP_OIL = 2.65         # gas-oil feed specific heat, kJ/(kg K)
CP_AIR = 1.08         # combustion air/flue-gas specific heat, kJ/(kg K)
DH_VAP = 200.0        # feed vaporization enthalpy, kJ/kg
DH_CRACK = 420.0      # endothermic cracking heat per kg converted, kJ/kg
T_AIR = 460.0         # air blower discharge temperature, K
T_AMB = 300.0         # ambient temperature for vessel heat loss, K
UA_LOSS_NOM = 5.2     # regenerator heat loss coefficient, kW/K (~3.5 MW at 970 K)

# Riser cracking & coking kinetics (Weekman-Nace 3-lump / Lee-Groves structure)
K_CR0 = 9.5e4         # pre-exponential for lumped gas-oil cracking
E_CR = 6.8e4          # activation energy for cracking, kJ/kmol
ALPHA_COKE = 85.0     # catalyst deactivation exponent by residual regenerator coke
K_CK0 = 1.24          # coking pre-exponential (~6.5 wt% coke on fresh oil at 828 K)
E_CK = 1.95e4         # coking activation energy, kJ/kmol

# Regenerator coke combustion & CO/CO2 selectivity (Kurihara / McFarlane structure)
K_BURN0 = 8.0e3       # heterogeneous combustion pre-exponential, 1/(s kPa)
E_BURN = 1.18e5       # coke combustion activation energy, kJ/kmol
SIGMA0 = 2.4e2        # CO/CO2 molar ratio pre-exponential (Arthur-type)
E_SIGMA = 5.2e4       # CO/CO2 selectivity activation energy, kJ/kmol
DH_CO2 = 32800.0      # heat of combustion C -> CO2, kJ/kg C
DH_CO = 9200.0        # heat of combustion C -> CO, kJ/kg C
DH_H_BONUS = 2400.0   # hydrogen-in-coke combustion contribution, kJ/kg coke

# Dilute-phase CO afterburning parameters
K_AB0 = 6.5e5         # homogeneous CO afterburn rate factor, kmol O2 / s
E_AB = 1.35e5         # afterburn activation energy, kJ/kmol
TAU_CYC = 0.8         # cyclone thermal time constant, min

# Hydraulics (slide valve, standpipe static head, flue gas expander & wet gas discharge)
DP_STANDPIPE = 35.0   # catalyst standpipe hydrostatic driving head, kPa
K_SV = 95.0           # regenerated catalyst slide valve coefficient, kg/(s kPa^0.5)
P_STACK = 185.0       # flue-gas power-recovery expander inlet pressure, kPa
P_FRAC = 155.0        # main fractionator overhead pressure, kPa
K_FG = 11.375         # flue-gas slide valve coefficient, kg/(s kPa^0.5)
K_WG = 7.248          # reactor wet-gas line conductance, kg/(s kPa^0.5)


def fccu():
    """Fluid Catalytic Cracking Unit: reactor temperature, regenerator temperature, and
    regenerator-to-reactor pressure differential controlled by catalyst slide valve,
    main combustion air flow, and flue-gas valve."""
    P = Plant('fccu', dt=30.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (3)
    u_sv = P.mv('u_sv', 0.15, 0.95, 0.04, 0.55, unit='frac')          # regenerated catalyst slide valve
    F_air = P.mv('F_air', 24.0, 65.0, 2.0, 46.0, unit='kg/s')         # combustion air mass flow, kg/s
    u_fg = P.mv('u_fg', 0.15, 0.95, 0.04, 0.55, unit='frac')          # flue-gas slide valve

    # ---- Loads / disturbances (3)
    F_oil = P.load('F_oil', 60.0, 48.0, 72.0, measured=True, unit='kg/s')  # fresh gas-oil feed, kg/s
    T_oil = P.load('T_oil', 510.0, 475.0, 545.0, unit='K')              # feed preheat temperature, K
    c_fac = P.load('coke_fac', 1.0, 0.82, 1.22, unit='1')               # feed coking propensity

    # ---- Equipment & kinetic parameters (3)
    k_crack = P.param('k_crack', 1.0, 0.82, 1.18)        # catalyst cracking activity
    k_burn = P.param('k_burn', 1.0, 0.80, 1.20)          # regenerator burn rate factor
    ua_loss = P.param('ua_loss', 1.0, 0.70, 1.30)        # ambient heat loss multiplier

    # ---- States (8 ODE states, initialized near exact ignited steady state)
    Trx = P.state('Trx', 828.62, lo=650.0, hi=950.0, scale=20.0)
    Ccat = P.state('Ccat', 0.01213, lo=1e-5, hi=0.06, scale=0.005)
    Treg = P.state('Treg', 1019.26, lo=750.0, hi=1180.0, scale=25.0)
    Crgc = P.state('Crgc', 0.00113, lo=1e-6, hi=0.04, scale=0.002)
    yO2 = P.state('yO2', 0.01541, lo=1e-6, hi=0.21, scale=0.02)
    Tcyc = P.state('Tcyc', 1020.34, lo=750.0, hi=1250.0, scale=25.0)
    Prg = P.state('Prg', 250.38, lo=120.0, hi=420.0, scale=20.0)
    Prx = P.state('Prx', 226.67, lo=140.0, hi=360.0, scale=20.0)

    # ---- Catalyst circulation through slide valve (hydraulic pressure coupling)
    dP_rg_rx = Prg - Prx
    F_s = (K_SV * u_sv * root(dP_rg_rx + DP_STANDPIPE, 1.0)).held
    cto = F_s / maximum(F_oil, 10.0)                      # catalyst-to-oil mass ratio

    # ---- Reactor / riser 3-lump cracking & coking
    phi_cat = exp(-ALPHA_COKE * relu(Crgc))
    k_cr = k_crack * K_CR0 * exp(-E_CR / (R_GAS * Trx)) * phi_cat
    # Effective riser conversion (saturating contact model)
    sev = k_cr * cto
    X_go = sev / (1.0 + sev)
    # Gasoline selectivity (consecutive overcracking rises with temperature)
    k_ov = 0.28 * exp(-1.5e4 / (R_GAS * Trx) + 1.5e4 / (R_GAS * 800.0))
    Y_gaso = X_go / (1.0 + k_ov * X_go)
    # Coke deposition per kg oil (depends on feed coking factor, temperature, and cto)
    coke_yield = c_fac * K_CK0 * exp(-E_CK / (R_GAS * Trx)) * (cto / 6.5) ** (-0.25)
    R_coke_make = (F_oil * coke_yield).held

    # Reactor balances (convert /s -> /min by * 60.0)
    P.der(Ccat, 60.0 * (F_s * (Crgc - Ccat) + R_coke_make) / M_RX)
    Q_rx_sens = F_s * CP_CAT * (Treg - Trx) + F_oil * CP_OIL * (T_oil - Trx)
    Q_rx_endo = F_oil * (DH_VAP + X_go * DH_CRACK)
    P.der(Trx, 60.0 * (Q_rx_sens - Q_rx_endo) / (M_RX * CP_CAT))

    # ---- Regenerator dense-bed combustion, oxygen, and thermal balances
    k_b = k_burn * K_BURN0 * exp(-E_BURN / (R_GAS * Treg))
    R_c = (k_b * M_REG * relu(Crgc) * Prg * relu(yO2)).held     # kg coke burned / s
    # CO / CO2 molar ratio (increases with Treg, self-moderating heat release)
    sigma = SIGMA0 * exp(-E_SIGMA / (R_GAS * Treg))
    f_co2 = 1.0 / (1.0 + sigma)
    f_co = sigma * f_co2
    nu_o2 = 0.5 * (1.0 + f_co2) + 0.02                          # kmol O2 / kmol C
    dH_comb = f_co2 * DH_CO2 + f_co * DH_CO + DH_H_BONUS        # kJ / kg coke

    # Dilute-phase CO afterburning (driven by excess O2, unburned CO, and high Treg)
    n_air = F_air / MW_AIR                                      # kmol/s air in
    y_co_est = (f_co * (R_c / MW_COKE_C)) / maximum(n_air, 0.2)
    R_ab = (K_AB0 * exp(-E_AB / (R_GAS * Treg)) * relu(yO2) * relu(y_co_est)).held

    P.der(Crgc, 60.0 * (F_s * (Ccat - Crgc) - R_c) / M_REG)
    P.der(yO2, 60.0 * (n_air * (0.21 - yO2) - nu_o2 * (R_c / MW_COKE_C) - R_ab) / N_GAS_REG)

    Q_comb = R_c * dH_comb
    Q_loss = ua_loss * UA_LOSS_NOM * (Treg - T_AMB)
    P.der(Treg, 60.0 * (F_s * CP_CAT * (Trx - Treg) + F_air * CP_AIR * (T_AIR - Treg) + Q_comb - Q_loss) / (M_REG * CP_CAT))

    # Cyclone temperature (tracks Treg plus exothermic CO afterburning heat rise)
    dT_ab = (R_ab * 566000.0) / maximum(F_air * CP_AIR, 10.0)   # 2 CO + O2 -> 2 CO2 (~566 MJ/kmol O2)
    P.der(Tcyc, (Treg + clamp(dT_ab, 0.0, 220.0) - Tcyc) / TAU_CYC)

    # ---- Vessel pressure balances (ideal gas holdup)
    F_fg = K_FG * u_fg * root(Prg - P_STACK, 1.0)
    P.der(Prg, 60.0 * (R_GAS * Treg / (V_REG * MW_FG)) * (F_air + R_c - F_fg))
    F_wg = K_WG * root(Prx - P_FRAC, 1.0)
    P.der(Prx, 60.0 * (R_GAS * Trx / (V_RX * MW_VG)) * (F_oil * (0.92 + 0.14 * X_go) - F_wg))

    # ---- Outputs & safety interlocks
    P.out('Trx', Trx, range=(770.0, 880.0), band=2.0, track=True, target=(805.0, 850.0),
          lo=785.0, hi=862.0, trip=(740.0, 890.0), unit='K')
    P.out('Treg', Treg, range=(950.0, 1075.0), band=3.0, track=True, target=(985.0, 1040.0),
          lo=965.0, hi=1052.0, trip=(860.0, 1075.0), unit='K')
    P.out('dP', dP_rg_rx, range=(5.0, 52.0), band=1.0, track=True, target=(15.0, 36.0),
          lo=10.0, hi=45.0, trip=(4.0, 65.0), unit='kPa')
    P.out('Tcyc', Tcyc, range=(950.0, 1100.0), band=3.0, hi=1060.0, trip=(-INF, 1090.0), unit='K')
    P.out('O2_pct', 100.0 * yO2, range=(0.0, 8.0), band=0.25, lo=0.5, hi=5.0, unit='%')
    P.out('Y_gaso', Y_gaso, range=(0.30, 0.85), band=0.01, unit='frac')
    P.out('F_s', F_s, range=(150.0, 700.0), band=10.0, unit='kg/s')
    P.out('F_oil', F_oil, range=(45.0, 75.0), band=1.0, dv=True, unit='kg/s')
    return P
