"""Twin-screw reactive polymer extruder with viscous shear heating (4 MVs, 8 ODE states).

Clean-room MIT mechanistic polymer extrusion & visbreaking model coupling starve-fed
screw conveying/metering holdups, Carreau/power-law shear-thinning viscosity depending on
temperature, shear rate and molecular weight, viscous mechanical dissipation heating,
peroxide-driven chain scission kinetics, die head melt pressure, and barrel thermal zones
following Costin, Taylor & Wright (1982) and Tadmor & Gogos (2006).

Key dynamic features for multivariable supervisory control:
  - Strong nonlinear thermo-viscous coupling: screw speed drives BOTH throughput and
    viscous shear heating while higher temperature lowers viscosity and die pressure.
  - Polymer quality control (molecular weight / melt-index grade) coupled to residence time
    and melt temperature.
  - Safety shutdown interlocks (`trip=`) on die rupture-disk overpressure, polymer thermal
    degradation temperature, and screw motor over-torque.

Units: kg/min, rpm, K, bar, kW, N*m, model time in seconds (`time_unit=1.0`), `dt=5.0` s.
100% clean-room MIT implementation from published open literature extrusion balances.
"""
from hflash.engine.expr import clamp, exp, maximum, relu
from hflash.engine.solver import Plant

INF = float('inf')

# Extruder geometry, holdup capacities & thermal constants
C_M1 = 18.0           # zone-1 melt thermal capacitance, kJ/K
C_M2 = 20.0           # zone-2/die melt thermal capacitance, kJ/K
C_B1 = 85.0           # zone-1 steel barrel thermal capacitance, kJ/K
C_B2 = 90.0           # zone-2 steel barrel thermal capacitance, kJ/K
CP_POLY = 2.35        # polymer melt specific heat, kJ/(kg K)
T_RESIN_IN = 310.0    # cold resin pellet feed temperature, K
T_AMB = 298.0         # ambient shop-floor temperature, K

# Power-law / Arrhenius viscosity & die conductance parameters
T_VISC_REF = 490.0    # reference melt temperature, K
B_VISC = 3200.0       # Arrhenius viscosity temperature sensitivity, K
N_PLAW = 0.42         # power-law shear-thinning index (viscosity ~ gamma^(n-1))
K_DIE = 0.0115        # die geometric conductance, kg/(min bar) * (Pa*s)
C_PDIE = 1.8          # die melt compressibility capacitance, kg/bar
UA_B1 = 0.65          # barrel-to-melt zone-1 UA, kW/K
UA_B2 = 0.72          # barrel-to-melt zone-2 UA, kW/K
UA_AMB = 0.08         # barrel ambient heat loss, kW/K


def polymer_extruder():
    """4-MV twin-screw reactive polymer compounding & visbreaking extruder."""
    P = Plant('polymer_extruder', dt=5.0, time_unit=1.0, substeps=4, refresh=True)

    # ---- Manipulated variables (4)
    N_scr = P.mv('N_screw', 60.0, 320.0, 18.0, 180.0, unit='rpm')     # screw rotation speed, rpm
    F_feed = P.mv('F_feed', 1.20, 5.40, 0.35, 3.00, unit='kg/min')       # starve-fed resin rate, kg/min
    Q_z1 = P.mv('Q_z1', -12.0, 32.0, 3.0, 10.0, unit='kW')           # zone-1 barrel heating/cooling duty, kW
    Q_z2 = P.mv('Q_z2', -12.0, 32.0, 3.0, 6.0, unit='kW')            # zone-2/die heating/cooling duty, kW

    # ---- Loads / disturbances (2)
    visc_in = P.load('visc_in', 1.00, 0.72, 1.32, measured=True, unit='1')  # feed resin viscosity grade
    c_init = P.load('c_init', 1.00, 0.65, 1.45, unit='1')                   # initiator concentration drift

    # ---- Equipment & kinetic parameters (3)
    k_visc = P.param('k_visc', 1.0, 0.84, 1.18)           # baseline melt viscosity factor
    k_deg = P.param('k_deg', 1.0, 0.80, 1.22)             # chain-scission reaction factor
    ua_b = P.param('ua_b', 1.0, 0.78, 1.15)               # barrel heat-transfer factor

    # ---- States (8 ODE states)
    M_h1 = P.state('M_h1', 3.0, lo=0.4, hi=10.0, scale=0.8)
    M_h2 = P.state('M_h2', 3.0, lo=0.4, hi=10.0, scale=0.8)
    T_m1 = P.state('T_m1', 465.0, lo=360.0, hi=590.0, scale=12.0)
    T_m2 = P.state('T_m2', 492.0, lo=380.0, hi=600.0, scale=12.0)
    T_b1 = P.state('T_b1', 472.0, lo=350.0, hi=600.0, scale=12.0)
    T_b2 = P.state('T_b2', 494.0, lo=360.0, hi=600.0, scale=12.0)
    Mw_n = P.state('Mw_n', 0.78, lo=0.25, hi=1.30, scale=0.08)
    P_die = P.state('P_die', 115.0, lo=10.0, hi=300.0, scale=20.0)

    # ---- Drag-conveying & pressure-driven die flow (kg/s = (kg/min)/60)
    f_in_s = F_feed / 60.0
    # Screw conveying from zone 1 to zone 2 proportional to fill & RPM
    F_12 = (0.0056 * M_h1 * N_scr).held                   # kg/min
    f_12_s = F_12 / 60.0

    # Shear-thinning, Arrhenius-temperature, Mw-dependent melt viscosity (normalized around 1.0)
    gamma_dot = maximum(N_scr / 180.0, 0.15)
    eta1 = (k_visc * visc_in * exp(B_VISC * (1.0 / maximum(T_m1, 350.0) - 1.0 / T_VISC_REF))
            * (gamma_dot ** (N_PLAW - 1.0))).held
    eta2 = (k_visc * visc_in * (maximum(Mw_n, 0.25) ** 1.35)
            * exp(B_VISC * (1.0 / maximum(T_m2, 350.0) - 1.0 / T_VISC_REF))
            * (gamma_dot ** (N_PLAW - 1.0))).held

    # Die melt discharge increases with die pressure and decreases with viscosity
    F_die = (K_DIE * P_die * (2.4 / maximum(eta2, 0.15))).held   # kg/min
    f_die_s = F_die / 60.0

    # Holdup and die pressure balances
    P.der(M_h1, (F_feed - F_12) / 60.0)
    P.der(M_h2, (F_12 - F_die) / 60.0)
    # Metering drag builds pressure while die discharge relieves it
    F_drag_p = 0.0058 * M_h2 * N_scr
    P.der(P_die, ((F_drag_p - F_die) / 60.0 + 0.015 * (eta2 * F_12 / 3.0 - P_die / 115.0)) / (C_PDIE * 0.08))

    # ---- Viscous shear dissipation heating (W -> kW) & barrel thermal transfer
    Q_visc1 = (9.5 * eta1 * (gamma_dot ** 2) * clamp(M_h1 / 3.0, 0.3, 2.2)).held
    Q_visc2 = (11.0 * eta2 * (gamma_dot ** 2) * clamp(M_h2 / 3.0, 0.3, 2.2)).held
    Q_bm1 = ua_b * UA_B1 * (T_b1 - T_m1)
    Q_bm2 = ua_b * UA_B2 * (T_b2 - T_m2)

    P.der(T_m1, (f_in_s * CP_POLY * (T_RESIN_IN - T_m1) + Q_visc1 + Q_bm1) / C_M1)
    P.der(T_m2, (f_12_s * CP_POLY * (T_m1 - T_m2) + Q_visc2 + Q_bm2) / C_M2)
    P.der(T_b1, (Q_z1 - Q_bm1 - UA_AMB * (T_b1 - T_AMB)) / C_B1)
    P.der(T_b2, (Q_z2 - Q_bm2 - UA_AMB * (T_b2 - T_AMB)) / C_B2)

    # ---- Reactive chain-scission (visbreaking) molecular weight balance
    k_sc = k_deg * c_init * 0.0085 * exp(4800.0 * (1.0 / T_VISC_REF - 1.0 / maximum(T_m2, 350.0)))
    tau_res = maximum(M_h2 / maximum(F_12, 0.4), 0.15) * 60.0   # s
    P.der(Mw_n, (1.0 - Mw_n) / maximum(tau_res, 15.0) - k_sc * relu(Mw_n - 0.30))

    # Screw drive torque proxy (% of rated motor torque)
    tau_trq = 100.0 * (Q_visc1 + Q_visc2) / maximum(0.28 * N_scr, 12.0)

    # ---- Outputs & safety interlocks (7 non-dv CVs + 1 DV = 8 outputs)
    P.out('T_m2', T_m2, range=(440.0, 545.0), band=1.5, track=True, target=(460.0, 512.0),
          lo=448.0, hi=526.0, trip=(430.0, 538.0), unit='K')
    P.out('P_die', P_die, range=(30.0, 215.0), band=3.0, track=True, target=(70.0, 155.0),
          lo=45.0, hi=180.0, trip=(18.0, 205.0), unit='bar')
    P.out('Mw_n', Mw_n, range=(0.40, 1.05), band=0.015, track=True, target=(0.62, 0.92),
          lo=0.48, hi=1.00, unit='1')
    P.out('T_m1', T_m1, range=(415.0, 530.0), band=1.5, track=True, target=(445.0, 492.0),
          lo=425.0, hi=515.0, unit='K')
    P.out('tau_trq', tau_trq, range=(10.0, 120.0), band=2.0, hi=95.0, trip=(-INF, 114.0), unit='%')
    P.out('F_die', F_die, range=(0.8, 6.0), band=0.12, unit='kg/min')
    P.out('T_b2', T_b2, range=(420.0, 560.0), band=2.0, hi=545.0, unit='K')
    P.out('visc_in', visc_in, range=(0.68, 1.36), band=0.02, dv=True, unit='1')
    return P
