"""Petlyuk Dividing-Wall Distillation Column (DWC) for ternary separation (5 MVs, 12 ODE states).

Clean-room MIT mechanistic ternary (A/B/C) thermally coupled Petlyuk / Dividing-Wall
Column separating light key A (overhead distillate), intermediate key B (side draw), and
heavy key C (bottoms) across 6 aggregated tray sections (prefractionator top/bottom +
main column rectifying/mid-upper/mid-lower/stripping) with constant relative volatility
VLE following Halvorsen & Skogestad (1999) and Ling & Luyben (2009).

Key dynamic features for multivariable supervisory control:
  - High-RGA directional ill-conditioning between reflux, boilup, side draw, and internal
    liquid/vapor split ratios across the dividing wall.
  - Logarithmic high-purity composition nonlinearity across all three product streams.
  - Bidirectional thermal coupling linking prefractionator pre-separation to main-column
    intermediate-component purity.
  - Safety shutdown interlocks (`trip=`) on column differential-pressure flooding and
    product purity collapse.

Units: kmol/min, mole fraction, K, kPa, model time in minutes (`time_unit=60.0`), `dt=60.0` s.
100% clean-room MIT implementation from published open literature balances.
"""
from hflash.engine.expr import clamp, maximum, relu
from hflash.engine.solver import Plant

INF = float('inf')

# Aggregated section molar holdups (kmol) and baseline ternary boiling points (K)
M_PF_T = 10.0         # prefractionator top section holdup
M_PF_B = 10.0         # prefractionator bottom section holdup
M_MC_R = 12.0         # main column rectifying section holdup
M_MC_U = 12.0         # main column middle-upper section holdup
M_MC_L = 12.0         # main column middle-lower section holdup
M_MC_S = 14.0         # main column stripping section holdup

ALPHA_A_NOM = 22.0    # effective multi-stage relative volatility A / C per aggregated section
ALPHA_B_NOM = 5.00    # effective multi-stage relative volatility B / C per aggregated section
T_BP_A = 342.0        # pure component A boiling point, K
T_BP_B = 368.0        # pure component B boiling point, K
T_BP_C = 398.0        # pure component C boiling point, K


def _vle(xA, xB, aA, aB):
    """Exact ternary constant-relative-volatility vapor equilibrium (yA, yB)."""
    xA_c = clamp(xA, 1e-5, 0.999)
    xB_c = clamp(xB, 1e-5, 0.999)
    xC_c = maximum(1.0 - xA_c - xB_c, 1e-5)
    den = aA * xA_c + aB * xB_c + xC_c
    return (aA * xA_c / den), (aB * xB_c / den)


def petlyuk_dwcol():
    """5-MV ternary Petlyuk Dividing-Wall Column."""
    P = Plant('petlyuk_dwcol', dt=60.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (5)
    L_ref = P.mv('L_ref', 1.20, 4.50, 0.22, 2.55, unit='kmol/min')         # top reflux flow, kmol/min
    V_reb = P.mv('V_reb', 1.50, 4.90, 0.24, 2.88, unit='kmol/min')         # bottom reboiler vapor boilup, kmol/min
    F_side = P.mv('F_side', 0.12, 0.72, 0.05, 0.34, unit='kmol/min')       # intermediate B side-draw flow, kmol/min
    beta_L = P.mv('beta_L', 0.15, 0.70, 0.05, 0.38, unit='frac')       # liquid split fraction to prefractionator
    beta_V = P.mv('beta_V', 0.15, 0.70, 0.05, 0.42, unit='frac')       # vapor split fraction to prefractionator

    # ---- Loads / disturbances (2)
    F_feed = P.load('F_feed', 1.00, 0.72, 1.28, measured=True, unit='kmol/min')  # ternary feed molar rate, kmol/min
    z_A = P.load('z_A', 0.33, 0.24, 0.42, unit='frac')                       # light-key feed mole fraction

    # ---- Equipment & thermodynamic parameters (3)
    aA_f = P.param('alpha_A_fac', 1.0, 0.88, 1.12)        # A/C relative volatility factor
    aB_f = P.param('alpha_B_fac', 1.0, 0.90, 1.10)        # B/C relative volatility factor
    eff_st = P.param('stage_eff', 1.0, 0.82, 1.12)        # effective equilibrium stage efficiency

    # ---- States (12 ODE states: 6 sections x (x_A, x_B))
    xA_pt = P.state('xA_pft', 0.56, lo=1e-4, hi=0.999, scale=0.06)
    xB_pt = P.state('xB_pft', 0.36, lo=1e-4, hi=0.999, scale=0.06)
    xA_pb = P.state('xA_pfb', 0.14, lo=1e-4, hi=0.999, scale=0.06)
    xB_pb = P.state('xB_pfb', 0.48, lo=1e-4, hi=0.999, scale=0.06)

    xA_r = P.state('xA_rect', 0.86, lo=1e-4, hi=0.999, scale=0.05)
    xB_r = P.state('xB_rect', 0.13, lo=1e-4, hi=0.999, scale=0.05)
    xA_u = P.state('xA_midu', 0.20, lo=1e-4, hi=0.999, scale=0.06)
    xB_u = P.state('xB_midu', 0.72, lo=1e-4, hi=0.999, scale=0.06)
    xA_l = P.state('xA_midl', 0.05, lo=1e-4, hi=0.999, scale=0.05)
    xB_l = P.state('xB_midl', 0.65, lo=1e-4, hi=0.999, scale=0.06)
    xA_s = P.state('xA_strp', 0.008, lo=1e-5, hi=0.999, scale=0.03)
    xB_s = P.state('xB_strp', 0.12, lo=1e-4, hi=0.999, scale=0.05)

    # ---- Feed composition (z_B stays near 0.34, z_C = 1 - z_A - z_B)
    z_B = 0.34
    aA = ALPHA_A_NOM * aA_f
    aB = ALPHA_B_NOM * aB_f

    # ---- Internal liquid & vapor hydraulic splits (constant molar overflow, mass-conserving)
    L_pf = beta_L * L_ref
    L_mc_u = (1.0 - beta_L) * L_ref
    L_mc_l = maximum(L_mc_u - F_side, 0.15)
    L_strip = L_mc_l + L_pf + F_feed
    V_pf = beta_V * V_reb
    V_mc = (1.0 - beta_V) * V_reb

    # Overhead distillate & bottoms flow rates (total molar balance: F_dist + F_side + F_bot = F_feed)
    F_dist = maximum(V_reb - L_ref, 0.12)
    F_bot = maximum(L_strip - V_reb, 0.12)

    # ---- Multi-stage effective VLE (Murphree-blended equilibrium on each aggregated section)
    yA_pt, yB_pt = _vle(xA_pt, xB_pt, aA, aB)
    yA_pb, yB_pb = _vle(xA_pb, xB_pb, aA, aB)
    yA_r, yB_r = _vle(xA_r, xB_r, aA, aB)
    yA_u, yB_u = _vle(xA_u, xB_u, aA, aB)
    yA_l, yB_l = _vle(xA_l, xB_l, aA, aB)
    yA_s, yB_s = _vle(xA_s, xB_s, aA, aB)

    # Apply effective stage efficiency sharpening (>1 -> sharper, <1 -> murphree blend)
    e = clamp(eff_st, 0.70, 1.20)
    def _mix_v(y_eq, x_l):
        return clamp(x_l + e * (y_eq - x_l), 1e-5, 0.999)

    vA_pt, vB_pt = _mix_v(yA_pt, xA_pt), _mix_v(yB_pt, xB_pt)
    vA_pb, vB_pb = _mix_v(yA_pb, xA_pb), _mix_v(yB_pb, xB_pb)
    vA_r, vB_r = _mix_v(yA_r, xA_r), _mix_v(yB_r, xB_r)
    vA_u, vB_u = _mix_v(yA_u, xA_u), _mix_v(yB_u, xB_u)
    vA_l, vB_l = _mix_v(yA_l, xA_l), _mix_v(yB_l, xB_l)
    vA_s, vB_s = _mix_v(yA_s, xA_s), _mix_v(yB_s, xB_s)

    # ---- Section component material balances (6 sections x 2 independent species = 12 ODEs)
    # 1. Prefractionator top (liquid from rectifying, vapor from prefractionator bottom)
    P.der(xA_pt, (L_pf * xA_r + V_pf * vA_pb - L_pf * xA_pt - V_pf * vA_pt) / M_PF_T)
    P.der(xB_pt, (L_pf * xB_r + V_pf * vB_pb - L_pf * xB_pt - V_pf * vB_pt) / M_PF_T)

    # 2. Prefractionator bottom (feed + liquid from pf_top, vapor from main stripping)
    P.der(xA_pb, (F_feed * z_A + L_pf * xA_pt + V_pf * vA_s - (L_pf + F_feed) * xA_pb - V_pf * vA_pb) / M_PF_B)
    P.der(xB_pb, (F_feed * z_B + L_pf * xB_pt + V_pf * vB_s - (L_pf + F_feed) * xB_pb - V_pf * vB_pb) / M_PF_B)

    # 3. Main column rectifying (reflux from total condenser v_r + combined vapor from pf_top & mc_mid_u)
    P.der(xA_r, (L_ref * vA_r + V_pf * vA_pt + V_mc * vA_u - L_ref * xA_r - (L_ref + F_dist) * vA_r) / M_MC_R)
    P.der(xB_r, (L_ref * vB_r + V_pf * vB_pt + V_mc * vB_u - L_ref * xB_r - (L_ref + F_dist) * vB_r) / M_MC_R)

    # 4. Main column middle-upper (liquid from rectifying, vapor from mid-lower, side draw taken here)
    P.der(xA_u, (L_mc_u * xA_r + V_mc * vA_l - (L_mc_l + F_side) * xA_u - V_mc * vA_u) / M_MC_U)
    P.der(xB_u, (L_mc_u * xB_r + V_mc * vB_l - (L_mc_l + F_side) * xB_u - V_mc * vB_u) / M_MC_U)

    # 5. Main column middle-lower (liquid from mid-upper, vapor from stripping)
    P.der(xA_l, (L_mc_l * xA_u + V_mc * vA_s - L_mc_l * xA_l - V_mc * vA_l) / M_MC_L)
    P.der(xB_l, (L_mc_l * xB_u + V_mc * vB_s - L_mc_l * xB_l - V_mc * vB_l) / M_MC_L)

    # 6. Main column stripping (liquid from pf_bot + mc_mid_l, bottoms product & reboiler vapor out)
    P.der(xA_s, ((L_pf + F_feed) * xA_pb + L_mc_l * xA_l - F_bot * xA_s - V_reb * vA_s) / M_MC_S)
    P.der(xB_s, ((L_pf + F_feed) * xB_pb + L_mc_l * xB_l - F_bot * xB_s - V_reb * vB_s) / M_MC_S)

    # ---- Product purities, tray temperature & hydraulic flooding pressure drop
    x_D_A = vA_r                                          # overhead distillate purity of A
    x_S_B = xB_u                                          # side-draw purity of B
    x_B_C = relu(1.0 - xA_s - xB_s)                       # bottoms purity of C
    xC_u = relu(1.0 - xA_u - xB_u)
    T_mid = T_BP_A * xA_u + T_BP_B * xB_u + T_BP_C * xC_u
    dP_col = 1.6 + 0.85 * (V_reb ** 1.6) + 0.25 * (L_ref ** 1.2)

    # ---- Outputs & safety interlocks (8 non-dv CVs + 1 DV = 9 outputs)
    P.out('x_D_A', x_D_A, range=(0.60, 0.995), band=0.008, track=True, target=(0.76, 0.96),
          lo=0.68, hi=0.992, trip=(0.48, INF), unit='frac')
    P.out('x_S_B', x_S_B, range=(0.40, 0.96), band=0.010, track=True, target=(0.56, 0.88),
          lo=0.48, hi=0.94, trip=(0.28, INF), unit='frac')
    P.out('x_B_C', x_B_C, range=(0.55, 0.995), band=0.008, track=True, target=(0.74, 0.96),
          lo=0.64, hi=0.992, trip=(0.45, INF), unit='frac')
    P.out('T_mid', T_mid, range=(350.0, 390.0), band=0.8, track=True, target=(360.0, 380.0),
          lo=354.0, hi=385.0, unit='K')
    P.out('xB_pft', xB_pt, range=(0.15, 0.85), band=0.015, track=True, target=(0.35, 0.75),
          lo=0.20, hi=0.80, unit='frac')
    P.out('dP_col', dP_col, range=(2.0, 15.0), band=0.4, lo=2.5, hi=11.5, trip=(1.2, 13.0), unit='kPa')
    P.out('xA_side', xA_u, range=(0.01, 0.45), band=0.01, hi=0.30, unit='frac')
    P.out('F_dist', F_dist, range=(0.10, 2.20), band=0.05, unit='kmol/min')
    P.out('F_feed', F_feed, range=(0.68, 1.32), band=0.02, dv=True, unit='kmol/min')
    return P
