"""Proton Exchange Membrane (PEM) water electrolyzer stack as a mechanistic Plant table.

Coupled electrochemical, gas-phase molar/pressure, membrane crossover, and lumped thermal
model following Gorgun (2006) and Yigit & Selamet (2016):
  - Reversible Nernst potential with temperature-dependent water vapor saturation pressure.
  - Anode and cathode Butler-Volmer activation overpotentials (exact asinh formulation).
  - Nafion membrane temperature-dependent ionic conductivity and ohmic heating above the
    thermoneutral voltage (V_tn = 1.481 V).
  - Ideal-gas cathode (H2), anode (O2), and downstream H2 buffer pressure balances with
    trans-membrane pressure-driven gas permeation and backpressure control valves.

Key dynamic features:
  - ~50x fast/slow timescale separation between gas manifold pressures (seconds) and stack
    thermal capacitance (minutes).
  - Tight safety interlocks (`trip=`) on trans-membrane differential pressure (membrane
    rupture / explosive H2-in-O2 crossover), stack overtemperature (Nafion degradation),
    and vessel over/under-pressure.

Units: A, V, W, bar, mol/s, K, kg/s, model time in seconds (`time_unit=1.0`), `dt=5.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
from hflash.engine.expr import exp, log, maximum, relu, sqrt
from hflash.engine.flow import root
from hflash.engine.solver import Plant

INF = float('inf')

# Physical constants
R_GAS = 8.314462618      # J / (mol K)
FARADAY = 96485.33212    # C / mol
V_TN = 1.481             # thermoneutral voltage of liquid water electrolysis, V
P_ATM = 1.01325          # ambient pressure, bar
T_AMB = 298.15           # ambient temperature, K
CP_WATER = 4186.0        # cooling water specific heat, J / (kg K)
NM3H_PER_MOLS = 22.414e-3 * 3600.0   # Nm3/h per mol/s of ideal gas

# 50 kW industrial PEM stack geometry & electrochemistry (Gorgun 2006 / Yigit & Selamet 2016)
N_CELL = 40.0            # cells in series
A_CELL = 300.0           # active membrane area per cell, cm2
T_MEM = 0.0178           # Nafion 117 dry thickness, cm
LAMBDA_MEM = 20.0        # membrane water hydration content (mol H2O / mol SO3-)
R_CONTACT = 1.5e-4       # electronic/contact resistance per cell, ohm
ALPHA_AN = 0.50          # anode charge transfer coefficient
ALPHA_CAT = 0.50         # cathode charge transfer coefficient
J0_AN_REF = 1.5e-3       # anode exchange current density at 333.15 K, A/cm2
J0_CAT_REF = 0.10        # cathode exchange current density at 333.15 K, A/cm2
E_ACT_AN = 52000.0       # anode activation energy, J/mol
E_ACT_CAT = 18000.0      # cathode activation energy, J/mol
T_REF = 333.15           # reference stack operating temperature, K (60 degC)

# Gas manifold volumes (m3), valve trims, and membrane crossover permeability
V_CAT = 0.045            # cathode H2 separator & manifold gas volume, m3
V_AN = 0.045             # anode O2 separator & manifold gas volume, m3
V_BUF = 0.120            # downstream H2 delivery buffer volume, m3
CV_CAT = 0.02665         # cathode backpressure valve conductance, mol/(s bar)
CV_DEL = 0.00911         # buffer-to-grid delivery line conductance, mol/(s bar)
CV_AN = 0.004455         # anode backpressure valve conductance, mol/(s bar)
K_PERM = 1.8e-4          # pressure-driven trans-membrane gas crossover, mol/(s bar)

# Thermal capacitances (J/K) and heat transfer coefficients (W/K)
C_TH_STACK = 95000.0     # stack thermal mass (bipolar plates + endplates + water)
C_TH_CW = 18000.0        # cooling channel & loop water thermal capacitance
UA_COOL_NOM = 215.0      # stack-to-coolant heat transfer coeff at nominal flow, W/K
H_AMB = 12.0             # stack ambient heat loss coeff, W/K


def _asinh(x):
    """Exact inverse hyperbolic sine using log and sqrt."""
    return log(x + sqrt(x * x + 1.0, 1e-12))


def pem_elec():
    """PEM water electrolyzer stack: delivered H2 flow, stack temperature, cathode H2
    pressure, and trans-membrane pressure difference controlled by stack current, cooling
    water flow, cathode backpressure valve, and anode backpressure valve."""
    P = Plant('pem_elec', dt=5.0, time_unit=1.0, substeps=4, refresh=True)

    # ---- Manipulated variables (4)
    I_st = P.mv('I_stack', 60.0, 600.0, 40.0, 300.0, unit='A')        # stack DC current, A
    F_cool = P.mv('F_cool', 0.05, 1.00, 0.08, 0.25, unit='kg/s')         # cooling water mass flow, kg/s
    u_cat = P.mv('u_cat', 0.08, 1.00, 0.08, 0.50, unit='frac')           # cathode H2 backpressure valve
    u_an = P.mv('u_an', 0.08, 1.00, 0.08, 0.50, unit='frac')             # anode O2 backpressure valve

    # ---- Loads / disturbances (2)
    T_cw_in = P.load('T_cw_in', 303.15, 293.15, 313.15, measured=True, unit='K')  # coolant inlet temp, K
    P_grid = P.load('P_grid_h2', 10.0, 7.5, 12.5, unit='bar')                       # H2 grid header, bar

    # ---- Equipment & aging parameters (3)
    r_mem = P.param('r_mem_fac', 1.0, 0.85, 1.35)           # membrane ohmic aging multiplier
    cv_c = P.param('cv_cat', 1.0, 0.85, 1.15)               # cathode valve trim factor
    ua_c = P.param('ua_cool', 1.0, 0.72, 1.12)              # cooler fouling multiplier

    # ---- States (5 ODE states)
    p_H2 = P.state('p_H2', 15.0, lo=1.5, hi=38.0, scale=2.0)
    p_O2 = P.state('p_O2', 14.5, lo=1.5, hi=38.0, scale=2.0)
    T_st = P.state('T_st', T_REF, lo=285.0, hi=380.0, scale=10.0)
    T_cw = P.state('T_cw_out', 308.0, lo=283.0, hi=375.0, scale=10.0)
    p_buf = P.state('p_H2_buf', 13.5, lo=1.5, hi=35.0, scale=2.0)

    # ---- Electrochemistry (Nernst + Butler-Volmer activation + Nafion ohmic)
    j = maximum(I_st, 1.0) / A_CELL                         # current density, A/cm2
    p_h2o = exp(11.6832 - 3816.44 / maximum(T_st - 46.13, 200.0))  # Antoine water vapor, bar

    V_rev = (1.229 - 0.9e-3 * (T_st - 298.15)
             + (R_GAS * T_st / (2.0 * FARADAY))
             * log(maximum(p_H2, 0.1) * sqrt(maximum(p_O2, 0.1)) / maximum(p_h2o, 1e-4)))

    j0_an = J0_AN_REF * exp(-(E_ACT_AN / R_GAS) * (1.0 / T_st - 1.0 / T_REF))
    j0_cat = J0_CAT_REF * exp(-(E_ACT_CAT / R_GAS) * (1.0 / T_st - 1.0 / T_REF))
    V_act = ((R_GAS * T_st / (ALPHA_AN * FARADAY)) * _asinh(j / (2.0 * j0_an))
             + (R_GAS * T_st / (ALPHA_CAT * FARADAY)) * _asinh(j / (2.0 * j0_cat)))

    sigma_mem = (0.005139 * LAMBDA_MEM - 0.00326) * exp(1268.0 * (1.0 / 303.0 - 1.0 / T_st))
    R_cell = r_mem * (T_MEM / (maximum(sigma_mem, 1e-3) * A_CELL)) + R_CONTACT
    V_ohm = I_st * R_cell
    V_cell = (V_rev + V_act + V_ohm).held
    P_elec_kW = N_CELL * I_st * V_cell * 1e-3

    # ---- Gas molar & pressure balances (ideal gas law, bar/s = 1e-5 * Pa/s)
    n_H2_gen = N_CELL * I_st / (2.0 * FARADAY)
    n_O2_gen = N_CELL * I_st / (4.0 * FARADAY)
    dP_mem = p_H2 - p_O2
    n_cross = K_PERM * dP_mem

    n_H2_out = (cv_c * CV_CAT * u_cat * root(p_H2 - p_buf, 0.05) * sqrt(maximum(p_H2, 0.1))).held
    n_H2_del = (CV_DEL * root(p_buf - P_grid, 0.05) * sqrt(maximum(p_buf, 0.1))).held
    n_O2_out = (CV_AN * u_an * root(p_O2 - P_ATM, 0.05) * sqrt(maximum(p_O2, 0.1))).held

    P.der(p_H2, 1e-5 * (R_GAS * T_st / V_CAT) * (n_H2_gen - n_H2_out - n_cross))
    P.der(p_O2, 1e-5 * (R_GAS * T_st / V_AN) * (n_O2_gen - n_O2_out + n_cross))
    P.der(p_buf, 1e-5 * (R_GAS * T_AMB / V_BUF) * (n_H2_out - n_H2_del))

    # ---- Stack & cooling loop thermal balances
    Q_gen = N_CELL * I_st * (V_cell - V_TN)                 # W (exothermic above V_TN)
    ua_eff = ua_c * UA_COOL_NOM * (F_cool / 0.25) ** 0.45
    Q_cool = (ua_eff * (T_st - T_cw)).held
    Q_loss = H_AMB * (T_st - T_AMB)
    P.der(T_st, (Q_gen - Q_cool - Q_loss) / C_TH_STACK)
    P.der(T_cw, (F_cool * CP_WATER * (T_cw_in - T_cw) + Q_cool) / C_TH_CW)

    # ---- Outputs & safety interlocks
    T_st_C = T_st - 273.15
    H2_nm3h = NM3H_PER_MOLS * n_H2_del
    P.out('H2_flow', H2_nm3h, range=(1.0, 12.0), band=0.15, track=True, target=(3.0, 8.5),
          lo=1.5, hi=10.5, unit='Nm3/h')
    P.out('T_st_C', T_st_C, range=(35.0, 88.0), band=0.5, track=True, target=(52.0, 72.0),
          lo=40.0, hi=78.0, trip=(22.0, 86.0), unit='degC')
    P.out('p_H2', p_H2, range=(9.0, 26.0), band=0.25, track=True, target=(12.5, 19.5),
          lo=10.5, hi=23.5, trip=(5.0, 29.0), unit='bar')
    P.out('dP_mem', dP_mem, range=(-3.5, 4.5), band=0.15, track=True, target=(-0.6, 1.4),
          lo=-1.5, hi=2.5, trip=(-3.5, 4.5), unit='bar')
    P.out('p_O2', p_O2, range=(9.0, 26.0), band=0.25, lo=10.0, hi=23.5, trip=(5.0, 29.0), unit='bar')
    P.out('V_cell', V_cell, range=(1.4, 2.5), band=0.02, hi=2.30, unit='V')
    P.out('P_elec', P_elec_kW, range=(3.0, 60.0), band=0.5, unit='kW')
    P.out('T_cw_in', T_cw_in, range=(290.0, 316.0), band=0.5, dv=True, unit='K')
    return P
