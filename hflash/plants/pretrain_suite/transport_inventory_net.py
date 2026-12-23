"""Multi-stage coupled transport & inventory network (8 MVs, 12 ODE states).

Clean-room MIT first-principles fluid-transport, inventory-buffering, recycle, and delayed-quality
delivery network (`split='train'`, `heldout=False`):
  - Two parallel feed lines (`F_in1`, `F_in2`) drawing from a pressure-limited shared feed header
    (`P_feed` disturbance) into two coupled intermediate buffer tanks (`L_1`, `L_2`) linked by an
    inter-tank transfer valve (`u_xfr`) and a downstream recycle return (`u_rec`).
  - Shared booster pump (`u_bst`) pushing blended inventory through a 3-stage plug-flow advection
    delay pipeline (`C_p1 -> C_p2 -> C_p3`) into a delivery header (`L_3`, `P_del`) serving two
    delivery branches (`F_del1`, `F_del2`) with an online quality trim injection (`u_trim`).
  - Coupled inventory, hydraulic pressure, recycle composition snowball, and multi-stage transport
    delay ensure shared feed/booster/recycle moves alter every downstream branch's control authority.
  - Physical safety trips on tank drain/overflow (`L_1`, `L_2`, `L_3`), delivery header pressure
    (`P_del`), and outlet product quality specification (`C_out`).

Units: m3, m3/min, bar, mass fraction, model time in minutes (`time_unit=60.0`), `dt=15.0` s.
All internal links satisfy exact volume and solute mass conservation at every steady state and transient:
  - Total volume balance: `d(V1*L1 + V2*L2 + V3*L3)/dt = (q_in1 + q_in2 + q_trim) - (q_del1 + q_del2)`.
  - Total solute balance: `d(V1*L1*C1 + V2*L2*C2 + V_seg*(C_p1+C_p2+C_p3) + V3*L3*C_out + V_rec*C_rec)/dt
    = (q_in1*c_f1 + q_in2*c_f2 + q_trim*0.95) - (q_del1 + q_del2)*C_out`.
100% clean-room MIT implementation from open process-systems conservation balances (Seborg et al.; Larsson & Skogestad).
"""
from __future__ import annotations

from hflash.engine.expr import maximum, sqrt
from hflash.engine.solver import Plant

INF = float("inf")


def transport_inventory_net() -> Plant:
    """8-MV multi-stage coupled transport, inventory, recycle & delayed-quality delivery network."""
    P = Plant("transport_inventory_net", dt=15.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (8)
    F_in1 = P.mv("F_in1", 0.15, 1.00, 0.08, 0.56, unit="frac")      # feed train 1 valve (high-conc stream)
    F_in2 = P.mv("F_in2", 0.15, 1.00, 0.08, 0.54, unit="frac")      # feed train 2 valve (low-conc stream)
    u_xfr = P.mv("u_xfr", -0.80, 0.80, 0.12, 0.05, unit="frac")     # inter-tank transfer pump/valve (tank1 -> tank2)
    u_rec = P.mv("u_rec", 0.05, 0.90, 0.07, 0.30, unit="frac")      # downstream recycle return valve
    u_bst = P.mv("u_bst", 0.25, 1.00, 0.08, 0.60, unit="frac")      # shared pipeline booster pump speed
    F_del1 = P.mv("F_del1", 0.15, 1.00, 0.08, 0.55, unit="frac")    # delivery customer branch 1 valve
    F_del2 = P.mv("F_del2", 0.15, 1.00, 0.08, 0.52, unit="frac")    # delivery customer branch 2 valve
    u_trim = P.mv("u_trim", 0.02, 0.95, 0.09, 0.42, unit="frac")    # outlet quality trim injection valve

    # ---- Loads / disturbances (2: shared upstream feed header pressure [measured] & feed conc shift)
    P_feed = P.load("P_feed", 1.00, 0.65, 1.35, measured=True, unit="1")  # upstream feed header pressure factor
    c_f1 = P.load("c_f1", 0.78, 0.66, 0.88, unit="frac")                     # feed 1 solute mass fraction

    # ---- Equipment parameters (2)
    k_pipe = P.param("k_pipe", 1.00, 0.80, 1.18)                # pipeline hydraulic conductance mult
    c_f2 = P.param("c_f2", 0.28, 0.22, 0.35)                    # feed 2 solute mass fraction

    # ---- States (12 <= 20): 3 buffer inventories, 2 tank compositions, 3 advection pipeline stages,
    #      outlet blended composition, delivery header pressure, recycle temp/viscosity proxy, pipeline flow
    L_1 = P.state("L_1", 0.52, lo=0.05, hi=0.98, scale=0.12)
    C_1 = P.state("C_1", 0.64, lo=0.10, hi=0.95, scale=0.08)
    L_2 = P.state("L_2", 0.50, lo=0.05, hi=0.98, scale=0.12)
    C_2 = P.state("C_2", 0.41, lo=0.10, hi=0.95, scale=0.08)
    L_3 = P.state("L_3", 0.54, lo=0.05, hi=0.98, scale=0.12)
    C_p1 = P.state("C_p1", 0.52, lo=0.10, hi=0.95, scale=0.08)
    C_p2 = P.state("C_p2", 0.52, lo=0.10, hi=0.95, scale=0.08)
    C_p3 = P.state("C_p3", 0.52, lo=0.10, hi=0.95, scale=0.08)
    C_out = P.state("C_out", 0.55, lo=0.10, hi=0.95, scale=0.08)
    P_del = P.state("P_del", 3.60, lo=0.50, hi=8.00, scale=0.60)
    F_pipe = P.state("F_pipe", 1.15, lo=0.15, hi=3.20, scale=0.25)
    C_rec = P.state("C_rec", 0.53, lo=0.10, hi=0.95, scale=0.08)

    # ---- Shared upstream feed header hydraulic curtailment (opening one line drops head for the other!)
    p_hdr_in = P_feed / (0.62 + 0.34 * (F_in1 + F_in2) * (F_in1 + F_in2))
    sqrt_pin = sqrt(maximum(p_hdr_in, 0.08))
    q_in1 = 0.68 * F_in1 * sqrt_pin
    q_in2 = 0.68 * F_in2 * sqrt_pin

    # Tank volume capacities (m3), pipe segment holdup (m3), and recycle return holdup (m3)
    V_1 = 2.4
    V_2 = 2.4
    V_3 = 2.6
    V_SEG = 0.40
    V_REC = 0.25

    # Inter-tank bidirectional transfer (q_12 - q_21 == q_xfr identically) & recycle flow (m3/min)
    q_xfr = 0.25 * u_xfr + 0.14 * (L_1 - L_2)
    q_12 = maximum(q_xfr, 0.0)
    q_21 = maximum(-q_xfr, 0.0)
    q_ex = 0.10  # symmetric inter-tank diffusive mixing exchange (conserves volume & solute)
    q_rec = 0.35 * u_rec * sqrt(maximum(L_3, 0.08))

    # Shared incompressible booster + pipeline hydraulics: k_pipe scales actual suction/transport flow,
    # and the exact same instantaneous flow `F_pipe` is drawn from Tanks 1 & 2 (split by suction weights
    # w1 + w2 == 1) and delivered into Tank 3 (exact volume & solute conservation for any k_pipe & u_bst!).
    g_1 = 1.00 * sqrt(maximum(L_1, 0.06))
    g_2 = 0.90 * sqrt(maximum(L_2, 0.06))
    g_tot = maximum(g_1 + g_2, 1e-6)
    w_1 = g_1 / g_tot
    w_2 = g_2 / g_tot

    f_pipe_tgt = k_pipe * u_bst * g_tot * (1.0 + 0.08 * (u_bst - 0.60))
    P.der(F_pipe, (f_pipe_tgt - F_pipe) / 0.85)
    q_pipe = maximum(F_pipe, 0.05)
    q_out1 = w_1 * q_pipe
    q_out2 = w_2 * q_pipe
    c_blend = w_1 * C_1 + w_2 * C_2

    # 3-stage plug-flow advection delay pipeline (constant segment holdup V_SEG m3 each -> exact solute conservation!)
    P.der(C_p1, q_pipe * (c_blend - C_p1) / V_SEG)
    P.der(C_p2, q_pipe * (C_p1 - C_p2) / V_SEG)
    P.der(C_p3, q_pipe * (C_p2 - C_p3) / V_SEG)

    # Delivery branches driven by delivery header pressure P_del (coupled to booster & L_3)
    sqrt_pdel = sqrt(maximum(P_del / 2.20, 0.08))
    q_del1 = 0.76 * F_del1 * sqrt_pdel
    q_del2 = 0.74 * F_del2 * sqrt_pdel
    q_trim = 0.18 * u_trim

    # ---- Exact volume & solute conservation balances (denominators strictly match V_i * L_i!)
    # Tank 1 receives feed 1 + recycle + reverse transfer q_21, discharges forward transfer q_12 + q_out1
    P.der(L_1, (q_in1 + q_rec - q_xfr - q_out1) / V_1)
    P.der(
        C_1,
        (q_in1 * (c_f1 - C_1) + q_rec * (C_rec - C_1) + (q_21 + q_ex) * (C_2 - C_1))
        / (V_1 * maximum(L_1, 0.05)),
    )

    # Tank 2 receives feed 2 + forward transfer q_12, discharges reverse transfer q_21 + q_out2
    P.der(L_2, (q_in2 + q_xfr - q_out2) / V_2)
    P.der(
        C_2,
        (q_in2 * (c_f2 - C_2) + (q_12 + q_ex) * (C_1 - C_2))
        / (V_2 * maximum(L_2, 0.05)),
    )

    # Downstream header tank 3 receives pipeline flow q_pipe + quality trim, feeds recycle & both delivery branches
    P.der(L_3, (q_pipe + q_trim - q_rec - q_del1 - q_del2) / V_3)
    P.der(
        C_out,
        (q_pipe * (C_p3 - C_out) + q_trim * (0.95 - C_out))
        / (V_3 * maximum(L_3, 0.05)),
    )
    P.der(C_rec, q_rec * (C_out - C_rec) / V_REC)

    # Delivery header pressure dynamics (booster head + tank 3 hydrostatic head vs branch draw)
    p_del_eq = 6.2 * u_bst * u_bst * k_pipe * (0.35 + 1.25 * L_3) / (0.55 + 0.45 * (F_del1 + F_del2))
    P.der(P_del, (p_del_eq - P_del) / 0.75)

    # ---- Tracked CVs (8, full-rank paired with all 8 MVs)
    P.out("L_1", L_1, range=(0.15, 0.90), band=0.06, track=True, target=(0.30, 0.75), lo=0.20, hi=0.84, trip=(0.08, 0.94), unit="frac")
    P.out("L_2", L_2, range=(0.15, 0.90), band=0.06, track=True, target=(0.30, 0.75), lo=0.20, hi=0.84, trip=(0.08, 0.94), unit="frac")
    P.out("Q_xfr", q_xfr, range=(-0.30, 0.30), band=0.03, track=True, target=(-0.12, 0.14), lo=-0.24, hi=0.24, unit="m3/min")
    P.out("Q_rec", q_rec, range=(0.01, 0.40), band=0.025, track=True, target=(0.03, 0.18), lo=0.01, hi=0.30, unit="m3/min")
    P.out("P_del", P_del, range=(0.80, 5.50), band=0.25, track=True, target=(1.40, 3.60), lo=1.10, hi=4.80, trip=(0.55, 6.20), unit="bar")
    P.out("Q_del1", q_del1, range=(0.08, 0.95), band=0.04, track=True, target=(0.24, 0.62), lo=0.12, hi=0.85, unit="m3/min")
    P.out("Q_del2", q_del2, range=(0.08, 0.95), band=0.04, track=True, target=(0.22, 0.60), lo=0.12, hi=0.85, unit="m3/min")
    P.out("C_out", C_out, range=(0.25, 0.85), band=0.03, track=True, target=(0.44, 0.72), lo=0.35, hi=0.80, trip=(0.22, 0.88), unit="frac")

    # ---- Zone CVs with physical interlocks + measured disturbance
    P.out("L_3", L_3, range=(0.15, 0.90), band=0.06, lo=0.20, hi=0.84, trip=(0.08, 0.94), unit="frac")
    P.out("F_pipe", F_pipe, range=(0.20, 2.20), band=0.12, lo=0.30, hi=1.80, trip=(0.14, 2.40), unit="m3/min")
    P.out("C_1", C_1, range=(0.20, 0.90), band=0.05, lo=0.28, hi=0.86, unit="frac")
    P.out("P_feed_m", P_feed, range=(0.55, 1.45), band=0.10, dv=True, unit="1")
    return P
