"""Nonlinear series-parallel four-tank hydraulic network with pump curves and supply sag.

Pressure-driven multi-vessel inventory chain inspired by Aske & Skogestad (2009)
consistent inventory control and Johansson (2000) coupled tank dynamics, built with
physical pump-valve curves (`hflash.engine.flow.pumped`, `valve`, `root`) and hydrostatic
backpressure coupling across every vessel and header.

Topology & exact mass conservation:
  - Upstream supply header (`P_hdr`) droops quadratically with total intake flow and
    tracks a disturbing source pressure (`P_sup`, subject to major supply pressure sags).
  - Control valves `u1`, `u2` feed Tank 1 and Tank 2 against their hydrostatic heads.
  - Tank 1 <-> Tank 2 share a bidirectional gravity equalizing line (`Q_12`).
  - Pumped line (`u3`, quadratic pump curve) transfers Tank 1 -> Tank 3 against Tank 3
    backpressure; boosted gravity line transfers Tank 2 -> Tank 4 against Tank 4 head.
  - Tank 3 <-> Tank 4 share a bidirectional gravity cascade line (`Q_34`).
  - Tank 3 feeds a secondary consumer branch (`Q_out3`), and Tank 4's main pumped line
    (`u4`, quadratic pump curve) delivers product against a varying downstream header
    pressure (`P_out`).
  - Sum of internal transfers cancels identically: sum_i A_i dh_i/dt = Q_in1 + Q_in2 - Q_del.

Key dynamic features:
  - True pressure-driven flows with supply header coupling (opening u1 sags P_hdr for u2).
  - Valve saturation & degree-of-freedom collapse during deep `P_sup` pressure sags,
    requiring buffer-level inventory yielding to protect delivery flow and pump suction.
  - Safety interlocks (`trip=`) on tank overflow and pump cavitation/run-dry levels.

Units: m, m3/min, kPa, model time in minutes (`time_unit=60.0`), `dt=30.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
import math

from hflash.engine.expr import abs_, maximum, sqrt
from hflash.engine.flow import pumped, root, valve
from hflash.engine.solver import Plant

# Physical constants & vessel geometry
RHO_G_KPA = 9.80665      # hydrostatic head per meter of water, kPa / m
P_ATM = 101.325          # atmospheric tank headspace pressure, kPa
AREAS = (6.0, 5.0, 5.5, 6.5)   # tank cross-sectional areas A1..A4, m2
H_TANK = 4.0             # tank height, m

# Supply header dynamics (kPa, m3/min)
TAU_HDR = 0.25           # header pressure lag, min
K_HDR_DROOP = 2.9586     # common supply line droop: 20 kPa loss at 2.60 m3/min

# Valve & pump-curve sizing at nominal steady state:
#   h = (2.0, 1.9, 2.1, 1.9) m, P_hdr = 175 kPa, P_out = 130 kPa
#   Q_in1 = 1.50, Q_in2 = 1.10, Q_12 = 0.15, Q_13 = 1.35, Q_24 = 1.25, Q_34 = 0.40,
#   Q_out3 = 0.95, Q_out4 = 1.65 (total Q_del = 2.60 m3/min)
CV_1 = 1.50 / (0.55 * math.sqrt(175.0 - (P_ATM + RHO_G_KPA * 2.0)))
CV_2 = 1.10 / (0.55 * math.sqrt(175.0 - (P_ATM + RHO_G_KPA * 1.9)))

# Bidirectional equalizing pipes: Q = k * dh / sqrt(|dh| + d0)
D0_EQ = 0.02
K_12 = 0.15 * math.sqrt(0.10 + D0_EQ) / 0.10
K_34 = 0.40 * math.sqrt(0.20 + D0_EQ) / 0.20

# Pumped transfer Tank 1 -> Tank 3 (head 80 kPa, loses 20% head at nominal flow)
HEAD_13 = 80.0
_DP_13_NOM = RHO_G_KPA * (2.1 - 2.0)
CV_13 = 1.35 / (0.55 * math.sqrt((HEAD_13 - _DP_13_NOM) / 1.25))
KQ_13 = 0.25 / ((CV_13 * 0.55) ** 2)

# Boosted transfer Tank 2 -> Tank 4 (fixed trim + booster head 35 kPa)
HEAD_24 = 35.0
CV_24 = 1.25 / math.sqrt(HEAD_24)

# Tank 3 secondary branch to downstream header P_out (130 kPa), booster head 55 kPa
HEAD_3O = 55.0
_DP_3O_NOM = 130.0 - (P_ATM + RHO_G_KPA * 2.1)
CV_3O = 0.95 / math.sqrt(HEAD_3O - _DP_3O_NOM)

# Main pumped discharge Tank 4 -> downstream header P_out (head 95 kPa, loses 20% at nominal)
HEAD_4O = 95.0
_DP_4O_NOM = 130.0 - (P_ATM + RHO_G_KPA * 1.9)
CV_4O = 1.65 / (0.55 * math.sqrt((HEAD_4O - _DP_4O_NOM) / 1.25))
KQ_4O = 0.25 / ((CV_4O * 0.55) ** 2)


def _bidir(k, dh, d0=D0_EQ):
    """Smooth bidirectional gravity flow: k * dh / sqrt(|dh| + d0), C1 across dh = 0."""
    return k * dh / sqrt(abs_(dh) + d0, 1e-6)


def interacting_tanks():
    """Nonlinear 4-tank series-parallel hydraulic network with pump curves, supply header
    pressure sag, and mass-conservative inventory chain: three buffer levels and total
    downstream delivery flow controlled by four hydraulic valves."""
    P = Plant('interacting_tanks', dt=30.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (4)
    u1 = P.mv('u1_in', 0.05, 1.00, 0.08, 0.55, unit='frac')              # supply valve to Tank 1
    u2 = P.mv('u2_in', 0.05, 1.00, 0.08, 0.55, unit='frac')              # supply valve to Tank 2
    u3 = P.mv('u3_xfer', 0.05, 1.00, 0.08, 0.55, unit='frac')            # pumped transfer valve Tank 1 -> 3
    u4 = P.mv('u4_del', 0.05, 1.00, 0.08, 0.55, unit='frac')             # main delivery pump valve Tank 4

    # ---- Loads / disturbances (2)
    P_sup = P.load('P_sup', 195.0, 132.0, 225.0, measured=True, unit='kPa')  # upstream supply header, kPa
    P_out = P.load('P_out', 130.0, 112.0, 152.0, unit='kPa')                 # downstream backpressure, kPa

    # ---- Equipment & hydraulic parameters (3)
    p_head = P.param('pump_head', 1.0, 0.85, 1.10)          # pump impeller head factor
    k_eq = P.param('k_eq', 1.0, 0.70, 1.35)                 # inter-tank equalizing conductance
    cv_in = P.param('cv_in', 1.0, 0.85, 1.12)               # inlet valve fouling factor

    # ---- States (5 ODE states: 4 tank levels + supply header pressure)
    h1 = P.state('h1', 2.00, lo=0.02, hi=H_TANK, scale=0.5)
    h2 = P.state('h2', 1.90, lo=0.02, hi=H_TANK, scale=0.5)
    h3 = P.state('h3', 2.10, lo=0.02, hi=H_TANK, scale=0.5)
    h4 = P.state('h4', 1.90, lo=0.02, hi=H_TANK, scale=0.5)
    P_hdr = P.state('P_hdr', 175.0, lo=100.0, hi=260.0, scale=15.0)

    # ---- Hydrostatic tank bottom pressures (kPa)
    P1 = P_ATM + RHO_G_KPA * h1
    P2 = P_ATM + RHO_G_KPA * h2
    P3 = P_ATM + RHO_G_KPA * h3
    P4 = P_ATM + RHO_G_KPA * h4

    # ---- Pressure-driven flows (exact conservation across all 4 vessels)
    Q_in1 = (valve(cv_in * CV_1, u1, P_hdr - P1, d0=0.5)).held
    Q_in2 = (valve(cv_in * CV_2, u2, P_hdr - P2, d0=0.5)).held
    Q_in_tot = Q_in1 + Q_in2

    # Common supply header pressure with quadratic line droop
    P_hdr_eq = maximum(P_sup - K_HDR_DROOP * Q_in_tot * Q_in_tot, P_ATM)
    P.der(P_hdr, (P_hdr_eq - P_hdr) / TAU_HDR)

    # Internal series-parallel transfers (bidirectional gravity + pumped curve)
    Q_12 = (_bidir(k_eq * K_12, h1 - h2)).held
    Q_13 = (pumped(CV_13, u3, P3 - P1, p_head * HEAD_13, KQ_13, d0=0.5)).held
    Q_24 = (CV_24 * root(p_head * HEAD_24 + P2 - P4, 0.5)).held
    Q_34 = (_bidir(k_eq * K_34, h3 - h4)).held

    # Downstream deliveries against variable backpressure P_out
    Q_out3 = (CV_3O * root(p_head * HEAD_3O + P3 - P_out, 0.5)).held
    Q_out4 = (pumped(CV_4O, u4, P_out - P4, p_head * HEAD_4O, KQ_4O, d0=0.5)).held
    Q_del = Q_out3 + Q_out4

    # ---- Exact volume/mass conservation ODEs
    P.der(h1, (Q_in1 - Q_12 - Q_13) / AREAS[0])
    P.der(h2, (Q_in2 + Q_12 - Q_24) / AREAS[1])
    P.der(h3, (Q_13 - Q_34 - Q_out3) / AREAS[2])
    P.der(h4, (Q_24 + Q_34 - Q_out4) / AREAS[3])

    # ---- Outputs & safety interlocks (overflow & pump cavitation run-dry trips)
    P.out('h1', h1, range=(0.3, 3.7), band=0.05, track=True, target=(1.1, 2.9),
          lo=0.6, hi=3.3, trip=(0.15, 3.85), unit='m')
    P.out('h2', h2, range=(0.3, 3.7), band=0.05, track=True, target=(1.1, 2.9),
          lo=0.6, hi=3.3, trip=(0.15, 3.85), unit='m')
    P.out('h3', h3, range=(0.3, 3.7), band=0.05, track=True, target=(1.1, 2.9),
          lo=0.6, hi=3.3, trip=(0.15, 3.85), unit='m')
    P.out('Q_del', Q_del, range=(1.0, 4.2), band=0.05, track=True, target=(1.9, 3.3),
          lo=1.3, hi=3.9, unit='m3/min')
    P.out('h4', h4, range=(0.3, 3.7), band=0.05, lo=0.6, hi=3.3, trip=(0.15, 3.85), unit='m')
    P.out('P_hdr', P_hdr, range=(110.0, 225.0), band=2.0, lo=122.0, unit='kPa')
    P.out('P_sup', P_sup, range=(125.0, 230.0), band=2.0, dv=True, unit='kPa')
    return P
