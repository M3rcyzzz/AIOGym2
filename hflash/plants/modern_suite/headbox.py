"""Pressurized air-cushioned paper machine headbox and dry-end basis weight system.

First-principles stock level, polytropic air-pad pressure, fiber consistency, and forming
wire-to-reel transport delay model based on Astrom (1967), Ying, Rao & Sun (1992), and
Rao, Xia & Ying (1994).

Key dynamic features:
  - Severe timescale & multivariable coupling: air-pad gauge pressure P_a reacts in ~1-2 s
    to both stock inflow compression (dH/dt shrinks air pad volume) and air bleed valve
    changes, while stock level H evolves over ~30-40 s.
  - Long wire-and-dryer transport delay (tau_wire = 42 s = 21 decision steps at dt = 2 s)
    between slice discharge consistency/flow and dry-end beta-gauge basis weight, modeled
    as a 7-stage mass-conservative advection cascade.
  - Jet-to-wire speed ratio quality constraint and overflow/run-dry/overpressure `trip=`
    safety interlocks.

Units: m, m3/s, kPa (gauge), % consistency, g/m2 (basis weight), model time in seconds
(`time_unit=1.0`), `dt=2.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
from hflash.engine.expr import maximum, relu, sqrt
from hflash.engine.flow import root
from hflash.engine.solver import Plant

INF = float('inf')

# Headbox geometry & fluid/gas physical properties
AREA = 4.0               # headbox horizontal cross-sectional area, m2
H_MAX = 1.10             # total internal headbox height (stock + air pad), m
W_SLICE = 4.50           # slice lip / paper web width, m
RHO = 1000.0             # stock suspension density, kg/m3
GRAV = 9.80665           # gravitational acceleration, m/s2
P_ATM = 101.325          # atmospheric pressure, kPa
P_AIR_SUP = 180.0        # regulated plant compressed-air header gauge pressure, kPa
N_POLY = 1.25            # polytropic air-pad compression exponent
R_AIR = 287.05           # specific gas constant of dry air, J/(kg K)
T_AIR = 300.0            # air-pad temperature, K

# Flow & valve sizing at nominal operating point (H=0.55 m, Pa=32 kPa, Q_slice=0.537 m3/s)
Q_THICK_MAX = 0.230      # max thick-stock flow at u_pump = 1, m3/s
Q_DIL_MAX = 0.750        # max white-water dilution flow at u_dil = 1, m3/s
C_WW = 0.12              # white-water dilution consistency, % fiber mass
K_AIR_SUP = 0.00452      # air supply restrictor conductance, kg/(s kPa^0.5)
K_AIR_BLEED = 0.02025    # air bleed control valve conductance, kg/(s kPa^0.5)
N_WIRE = 7               # wire-to-reel advection transport stages


def headbox():
    """Pressurized air-cushioned headbox and dry-end basis weight: total slice pressure
    head, stock level, and dry basis weight controlled by thick-stock pump, air-pad
    bleed valve, and white-water dilution valve."""
    P = Plant('headbox', dt=2.0, time_unit=1.0, substeps=6, refresh=True)

    # ---- Manipulated variables (3)
    u_pump = P.mv('u_pump', 0.10, 1.00, 0.08, 0.55, unit='frac')         # thick-stock fan-pump command
    u_air = P.mv('u_air', 0.05, 0.95, 0.10, 0.48, unit='frac')           # air-pad bleed valve opening
    u_dil = P.mv('u_dil', 0.05, 0.95, 0.08, 0.55, unit='frac')           # white-water dilution valve

    # ---- Loads / disturbances (3)
    c_thick = P.load('c_thick', 3.20, 2.70, 3.70, unit='%')                     # thick-stock consistency, %
    v_wire = P.load('v_wire', 8.00, 7.00, 9.00, measured=True, unit='m/s')        # machine wire speed, m/s
    b_slice = P.load('b_slice', 0.015, 0.012, 0.018, unit='m')                  # slice lip opening, m

    # ---- Equipment & process parameters (3)
    r_ret = P.param('r_ret', 0.82, 0.72, 0.90)              # first-pass wire fiber retention
    cd_slice = P.param('cd_slice', 0.92, 0.85, 0.98)        # slice discharge coefficient
    tau_wire = P.param('tau_wire', 42.0, 30.0, 56.0)        # wire-to-scanner transport delay, s

    # ---- States (10 ODE states: H, Pa, c_hb + 7 wire basis-weight transport cells)
    H = P.state('H', 0.55, lo=0.04, hi=1.06, scale=0.15)
    Pa = P.state('Pa', 32.0, lo=0.5, hi=95.0, scale=8.0)
    c_hb = P.state('c_hb', 0.84, lo=0.05, hi=4.0, scale=0.2)
    bw_cells = [P.state(f'bw_{i + 1}', 103.0, lo=10.0, hi=280.0, scale=15.0) for i in range(N_WIRE)]

    # ---- Hydraulic inflow, total slice head, and Torricelli slice discharge
    Q_thick = Q_THICK_MAX * u_pump
    Q_dil = Q_DIL_MAX * u_dil
    Q_in = Q_thick + Q_dil

    P_tot = (Pa + (RHO * GRAV * H) * 1e-3).held             # total slice pressure head, kPa gauge
    v_jet = (cd_slice * sqrt(2000.0 * relu(P_tot) / RHO, 1e-4)).held
    Q_slice = (W_SLICE * b_slice * v_jet).held

    # ---- Stock level balance
    dH = ((Q_in - Q_slice) / AREA).held
    P.der(H, dH)

    # ---- Air-pad polytropic pressure balance (coupled directly to dH/dt and bleed valve)
    H_air = maximum(H_MAX - H, 0.04)
    W_air_in = K_AIR_SUP * root(P_AIR_SUP - Pa, 0.5)
    W_air_bleed = K_AIR_BLEED * u_air * root(Pa, 0.5)
    P_abs = Pa + P_ATM
    dPa_comp = (N_POLY * P_abs / H_air) * dH
    dPa_mass = (N_POLY * R_AIR * T_AIR / (1000.0 * AREA * H_air)) * (W_air_in - W_air_bleed)
    P.der(Pa, dPa_comp + dPa_mass)

    # ---- Headbox fiber consistency mass balance (exact for dH/dt != 0)
    H_safe = maximum(H, 0.04)
    P.der(c_hb, (Q_thick * c_thick + Q_dil * C_WW - Q_in * c_hb) / (AREA * H_safe))

    # ---- Forming wire to dry-end reel basis weight advection cascade (g/m2)
    # 10 * rho * Q_slice * c_hb(%) * r_ret / (W_SLICE * v_wire) -> g/m2
    bw_slice = (10.0 * RHO * Q_slice * c_hb * r_ret) / maximum(W_SLICE * v_wire, 1.0)
    cell_tau = (tau_wire * (8.0 / maximum(v_wire, 2.0))) / float(N_WIRE)
    prev = bw_slice
    for cell in bw_cells:
        P.der(cell, (prev - cell) / cell_tau)
        prev = cell
    bw_dry = bw_cells[-1]

    # ---- Outputs & safety interlocks
    P.out('P_tot', P_tot, range=(15.0, 62.0), band=0.5, track=True, target=(28.0, 46.0),
          lo=20.0, hi=55.0, trip=(8.0, 68.0), unit='kPa')
    P.out('H', H, range=(0.15, 0.95), band=0.015, track=True, target=(0.35, 0.75),
          lo=0.25, hi=0.85, trip=(0.10, 0.98), unit='m')
    P.out('BW', bw_dry, range=(55.0, 155.0), band=1.5, track=True, target=(78.0, 128.0),
          lo=65.0, hi=145.0, unit='g/m2')
    P.out('jet_wire', v_jet / maximum(v_wire, 1.0), range=(0.75, 1.25), band=0.015, lo=0.90, hi=1.10, unit='1')
    P.out('c_hb', c_hb, range=(0.35, 1.60), band=0.02, unit='%')
    P.out('v_wire', v_wire, range=(6.8, 9.2), band=0.1, dv=True, unit='m/s')
    return P
