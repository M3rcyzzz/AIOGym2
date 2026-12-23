"""Multivariable coupled distillation column with long unequal transport delays.

Built directly on the classic 3x3 pilot-plant ethanol-water distillation column transfer
structure of Ogunnaike, Lemaire, Morari & Ray (1983) and Ogunnaike & Ray (1979), alongside
multi-channel decoupling principles of Vinante & Luyben (1972).

Each input-output channel passes through an explicit multi-stage plug-flow advection pipe
(mass-conservative finite-volume transport cascade) whose residence time scales inversely
with column throughput, coupled to equal-percentage valve trim, lead-lag tray hydraulics,
and asymmetric high-purity logistic pinch at the distillate and side-stream analyzers.

At the decision interval `dt=12.0` s (`0.2` min), the published unequal delays span
1.0 min to 9.4 min (**5 to 47 decision steps**, a 9.4x spread across coupled channels),
directly exercising long-delay multivariable decoupling without spurious Padé ringing.

Units: gpm (reflux/side draw), psig (reboiler steam), mole fraction (purities), degC (tray
temperature), model time in minutes (`time_unit=60.0`), `dt=12.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
import math

from hflash.engine.expr import clamp, exp, maximum
from hflash.engine.solver import Plant

INF = float('inf')

# Nominal operating point (Ogunnaike, Lemaire, Morari & Ray 1983 pilot column scale)
U_NOM = (0.18, 0.046, 20.0)       # reflux (gpm), side-stream (gpm), steam pressure (psig)
Y_NOM = (0.70, 0.52, 92.0)        # overhead purity (mol frac), side purity, tray-19 temp (degC)
F_NOM = 0.65                      # nominal feed flow rate, gpm
TF_NOM = 78.0                     # nominal feed temperature, degC

# Exact Ogunnaike & Ray (1983) 3x3 gain, lag (min), and transport delay (min) matrices
K_OR = (
    (0.66, -0.61, -0.0049),
    (1.11, -2.36, -0.0100),
    (-34.68, 46.20, 0.87),
)
TAU_OR = (
    (6.70, 8.64, 9.06),
    (3.25, 5.00, 7.09),
    (8.15, 10.90, (3.89, 18.80)),     # G33 has lead-lag (11.61 s + 1) / ((3.89 s + 1)(18.8 s + 1))
)
THETA_OR = (
    (2.6, 3.5, 1.0),
    (6.5, 3.0, 1.2),
    (9.2, 9.4, 1.0),
)
# Transport cascade cell counts per channel (more cells for longer dead times for sharp fronts)
PIPE_CELLS = (
    (5, 5, 3),
    (8, 5, 3),
    (8, 8, 3),
)

# Exact partial-fraction weights for G33 lead-lag: (11.61 s + 1) / ((3.89 s + 1)(18.80 s + 1))
_T33A, _T33B, _Z33 = 3.89, 18.80, 11.61
_W33A = (1.0 - _Z33 / _T33A) / (1.0 - _T33B / _T33A)
_W33B = 1.0 - _W33A

# Disturbance gains and lags (feed flow gpm and feed temp degC)
KD_F = (0.14, 0.53, -11.54)
TAUD_F = (6.20, 6.90, 7.01)
KD_T = (-0.0011, -0.0032, 0.42)
TAUD_T = (12.0, 7.3, 8.7)

# Logistic slopes matching unity derivative at nominal purities (high-purity asymmetric pinch)
_Z1_0 = math.log(Y_NOM[0] / (1.0 - Y_NOM[0]))
_Z2_0 = math.log(Y_NOM[1] / (1.0 - Y_NOM[1]))
_SLOPE_1 = 1.0 / (Y_NOM[0] * (1.0 - Y_NOM[0]))
_SLOPE_2 = 1.0 / (Y_NOM[1] * (1.0 - Y_NOM[1]))


def _eq_pct_trim(u, u_nom, span, alpha=0.55):
    """Smooth nonlinear valve trim around nominal: exact slope 1 at u_nom, asymmetric authority."""
    dn = (u - u_nom) / span
    return span * (exp(alpha * dn) - 1.0) / alpha


def multidelay_col():
    """3x3 multivariable coupled distillation column with long unequal transport delays
    (5 to 47 decision steps at dt=12 s), throughput-dependent dead times, nonlinear valve
    trims, and high-purity composition pinch."""
    P = Plant('multidelay_col', dt=12.0, time_unit=60.0, substeps=2, refresh=True)

    # ---- Manipulated variables (3)
    u_ref = P.mv('reflux', 0.04, 0.36, 0.015, U_NOM[0], unit='gpm')       # reflux flow command, gpm
    u_side = P.mv('side_draw', 0.005, 0.11, 0.006, U_NOM[1], unit='gpm')  # side-stream flow command, gpm
    u_stm = P.mv('steam', 10.0, 34.0, 1.0, U_NOM[2], unit='psig')          # reboiler steam pressure, psig

    # ---- Loads / disturbances (2)
    F_feed = P.load('F_feed', F_NOM, 0.50, 0.82, measured=True, unit='gpm')  # feed flow rate, gpm
    T_feed = P.load('T_feed', TF_NOM, 68.0, 88.0, unit='degC')                # feed temperature, degC

    # ---- Process parameters (3)
    k_gain = P.param('gain_scale', 1.0, 0.85, 1.15)           # thermodynamic volatility/gain shift
    d_scale = P.param('delay_scale', 1.0, 0.80, 1.25)         # transport delay multiplier
    tau_scale = P.param('tau_scale', 1.0, 0.85, 1.20)         # hydraulic time constant factor

    # ---- Actuator states (3 fast valve positioners, time constant 0.25 min)
    v1 = P.state('v_ref', 0.0, lo=-0.3, hi=0.3, scale=0.05)
    v2 = P.state('v_side', 0.0, lo=-0.1, hi=0.1, scale=0.02)
    v3 = P.state('v_stm', 0.0, lo=-20.0, hi=20.0, scale=4.0)

    du1_cmd = _eq_pct_trim(u_ref, U_NOM[0], 0.32, alpha=0.55)
    du2_cmd = _eq_pct_trim(u_side, U_NOM[1], 0.105, alpha=0.60)
    du3_cmd = _eq_pct_trim(u_stm, U_NOM[2], 24.0, alpha=0.35)
    P.der(v1, (du1_cmd - v1) / 0.25)
    P.der(v2, (du2_cmd - v2) / 0.25)
    P.der(v3, (du3_cmd - v3) / 0.30)
    v_in = (v1, v2, v3)

    # Throughput-dependent delay scaling: lower feed flow increases transport dead time
    flow_delay = d_scale * (F_NOM / maximum(F_feed, 0.25))

    # ---- 9 coupled transport pipes + lag channels
    ch_out = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            nc = PIPE_CELLS[i][j]
            theta_ij = THETA_OR[i][j] * flow_delay
            cell_tau = theta_ij / float(nc)
            sc_u = (0.05, 0.02, 4.0)[j]
            prev = v_in[j]
            for c in range(nc):
                st = P.state(f'p{i + 1}{j + 1}_{c + 1}', 0.0, scale=sc_u)
                P.der(st, (prev - st) / cell_tau)
                prev = st
            if i == 2 and j == 2:
                # Exact lead-lag G33(s) via parallel partial-fraction modes
                x33a = P.state('x33a', 0.0, scale=3.0)
                x33b = P.state('x33b', 0.0, scale=3.0)
                P.der(x33a, (k_gain * K_OR[2][2] * prev - x33a) / (tau_scale * _T33A))
                P.der(x33b, (k_gain * K_OR[2][2] * prev - x33b) / (tau_scale * _T33B))
                ch_out[2][2] = _W33A * x33a + _W33B * x33b
            else:
                sc_y = (0.05, 0.05, 2.5)[i]
                xij = P.state(f'x{i + 1}{j + 1}', 0.0, scale=sc_y)
                P.der(xij, (k_gain * K_OR[i][j] * prev - xij) / (tau_scale * TAU_OR[i][j]))
                ch_out[i][j] = xij

    # ---- Disturbance channels (feed flow and feed temperature lags)
    dF = F_feed - F_NOM
    dT = T_feed - TF_NOM
    d_out = []
    for i in range(3):
        sc_y = (0.05, 0.05, 2.5)[i]
        df_st = P.state(f'dF_{i + 1}', 0.0, scale=sc_y)
        dt_st = P.state(f'dT_{i + 1}', 0.0, scale=sc_y)
        P.der(df_st, (KD_F[i] * dF - df_st) / TAUD_F[i])
        P.der(dt_st, (KD_T[i] * dT - dt_st) / TAUD_T[i])
        d_out.append(df_st + dt_st)

    # ---- Nonlinear physical outputs (asymmetric logistic purity pinch + tray temperature)
    dy1 = ch_out[0][0] + ch_out[0][1] + ch_out[0][2] + d_out[0]
    dy2 = ch_out[1][0] + ch_out[1][1] + ch_out[1][2] + d_out[1]
    dy3 = ch_out[2][0] + ch_out[2][1] + ch_out[2][2] + d_out[2]

    z1 = clamp(_Z1_0 + _SLOPE_1 * dy1, -6.0, 6.0)
    z2 = clamp(_Z2_0 + _SLOPE_2 * dy2, -6.0, 6.0)
    xD = 1.0 / (1.0 + exp(-z1))
    xS = 1.0 / (1.0 + exp(-z2))
    T19 = Y_NOM[2] + dy3

    # ---- Outputs & safety interlocks
    P.out('xD', xD, range=(0.45, 0.92), band=0.01, track=True, target=(0.60, 0.80),
          lo=0.52, hi=0.88, trip=(0.35, 0.985), unit='frac')
    P.out('xS', xS, range=(0.25, 0.80), band=0.01, track=True, target=(0.42, 0.64),
          lo=0.32, hi=0.74, trip=(0.15, 0.96), unit='frac')
    P.out('T19', T19, range=(76.0, 108.0), band=0.6, track=True, target=(85.0, 99.0),
          lo=80.0, hi=104.0, trip=(68.0, 115.0), unit='degC')
    P.out('sep_gap', xD - xS, range=(0.0, 0.50), band=0.01, lo=0.06, unit='frac')
    P.out('F_feed', F_feed, range=(0.45, 0.85), band=0.01, dv=True, unit='gpm')
    return P
