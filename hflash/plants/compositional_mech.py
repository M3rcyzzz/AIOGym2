"""Canonical `ProcessBatch`-native compositional multi-unit conservation networks for Hflash.

Provides five MIT clean-room, first-principles symbolic `Plant` families compiled natively through
`hflash.plants.mech_builder.build_mech` into standard GPU-batched `ProcessBatch` objects compatible
with `hflash.core.step`, `PhysicsState`, `PublicRunner`, and all 7 `hflash.conform()` gates:

  1. `thermal`          — Multi-zone hydronic/thermal network + shared cooling header + TES balance
  2. `header`           — Multi-vessel Torricelli buffer-tank inventory network + shared header
  3. `hx_recycle`       — Counter-current heat-exchanger train + conserving recycle loop + bypass trim
  4. `parallel_utility` — Parallel compressor/pump train + shared discharge header + surge limits
  5. `quality_inv`      — Multi-stream blending + surge-tank inventory & composition balance

All five families support variable scale (`n_zones` in `2..5`) and explicit inter-unit graph
topologies (`"line"`, `"ring"`, `"star"`, `"islands"`, `"tree"`), strictly follow the Pure Control
Optimizer contract (zero economic pricing, zero commercial work-order channels), and carry measured
upstream disturbance channels (`dv=True`) for native feedforward & cross-loop coupling.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional, Union

import torch

from hflash.core.types import DMAX, NSEG, ProcessBatch
from hflash.engine.expr import clamp, maximum, sqrt
from hflash.engine.solver import Plant
from hflash.plants.mech_builder import PACE, build_mech
from hflash.plants import prior as PR

INF = float("inf")

COMPOSITIONAL_MECH_FAMILIES: tuple[str, ...] = (
    "thermal",
    "header",
    "hx_recycle",
    "parallel_utility",
    "quality_inv",
)
COMPOSITIONAL_MECH_TOPOLOGIES: tuple[str, ...] = ("line", "ring", "star", "islands", "tree")
COMPOSITIONAL_TRAIN_TOPOLOGIES: tuple[str, ...] = ("line", "ring", "star", "islands")
COMPOSITIONAL_OOD_TOPOLOGIES: tuple[str, ...] = ("tree",)
COMPOSITIONAL_TRAIN_Z: tuple[int, ...] = (2, 3, 4)


def _topology_edges(n_zones: int, topology: str) -> list[tuple[int, int]]:
    """Return undirected inter-unit coupling edges for `topology` on `0..n_zones-1`."""
    z = int(n_zones)
    if topology == "line":
        return [(i, i + 1) for i in range(z - 1)]
    if topology == "ring":
        if z <= 2:
            return [(0, 1)]
        return [(i, (i + 1) % z) for i in range(z)]
    if topology == "star":
        return [(0, i) for i in range(1, z)]
    if topology == "islands":
        mid = max(1, z // 2)
        edges = [(i, i + 1) for i in range(mid - 1)]
        edges += [(i, i + 1) for i in range(mid, z - 1)]
        return edges
    if topology == "tree":
        return [((i - 1) // 2, i) for i in range(1, z)]
    raise ValueError(f"Unsupported topology={topology!r}; expected one of {COMPOSITIONAL_MECH_TOPOLOGIES}")


def _neighbor_exchange(states: list[Any], edges: list[tuple[int, int]], coeff: float) -> list[Any]:
    """Compute strictly conserving pairwise exchange `sum_{j in N(i)} coeff * (x_j - x_i)`."""
    n = len(states)
    terms: list[Any] = [0.0 for _ in range(n)]
    for i, j in edges:
        flux = coeff * (states[j] - states[i])
        terms[i] = terms[i] + flux
        terms[j] = terms[j] - flux
    return terms


def _build_thermal_net(n_zones: int, topology: str) -> Plant:
    """Multi-zone thermal energy balance + shared chilled-water header + central TES."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_thermal_{topology}_{Z}z", dt=20.0, time_unit=60.0, substeps=4, refresh=True)

    u_hdr = P.mv("u_hdr", 0.20, 1.00, 0.08, 0.58)
    u_chw = [P.mv(f"u_chw_{i + 1}", 0.12, 1.00, 0.09, 0.52) for i in range(Z)]
    u_trim = [P.mv(f"u_trim_{i + 1}", -0.90, 0.90, 0.12, 0.00) for i in range(Z)]

    T_amb = P.load("T_amb", 31.0, 22.0, 41.0, measured=True)
    q_occ = P.load("q_occ", 1.00, 0.68, 1.38)
    ua_f = P.param("ua_f", 1.00, 0.82, 1.18)

    T_sup = P.state("T_sup", 7.8, lo=1.5, hi=22.0, scale=2.0)
    E_tes = P.state("E_tes", 52.0, lo=0.0, hi=100.0, scale=15.0)
    T_zone = [P.state(f"T_zone_{i + 1}", 22.5 + 0.3 * (i % 3), lo=12.0, hi=38.0, scale=2.0) for i in range(Z)]

    g_avg = sum(u_chw[1:], u_chw[0]) / float(Z)
    P_hdr = (4.6 * u_hdr * u_hdr) / (0.40 + 0.30 * g_avg * g_avg)
    sqrt_p = sqrt(maximum(P_hdr, 0.05))

    flows = [1.70 * u_chw[i] * sqrt_p for i in range(Z)]
    f_tot = sum(flows[1:], flows[0])
    fh_sum = sum((flows[i] * T_zone[i] for i in range(1, Z)), flows[0] * T_zone[0])
    T_ret = fh_sum / maximum(f_tot, 0.25)
    trim_sum = sum(u_trim[1:], u_trim[0])

    q_chill = (8.0 * float(Z) * u_hdr + 0.85 * float(Z) * (T_ret - T_sup)) * (1.0 - 0.010 * (T_amb - 31.0))
    P.der(T_sup, (f_tot * (T_ret - T_sup) * 0.65 - q_chill + 0.08 * float(Z) * (T_amb - T_sup)) / (6.0 * float(Z)))
    P.der(E_tes, -3.0 * (trim_sum / float(Z)) - 0.06 * (E_tes - 52.0))

    exch = _neighbor_exchange(T_zone, edges, 0.28)
    tes_avail = clamp(0.40 + 0.011 * E_tes, 0.25, 1.50)
    q_trims = []
    for i in range(Z):
        bias = 1.0 + 0.07 * ((i % 3) - 1)
        q_ext = q_occ * bias * (7.2 + 0.22 * (T_amb - 22.0))
        q_cool = ua_f * 0.46 * flows[i] * (T_zone[i] - T_sup)
        q_tr = 4.2 * u_trim[i] * tes_avail
        q_trims.append(q_tr)
        P.der(T_zone[i], (q_ext - q_cool - q_tr + exch[i] + 0.28 * (T_amb - T_zone[i])) / 7.5)

    P.out("P_hdr", P_hdr, range=(0.50, 7.20), band=0.45, track=True, target=(1.60, 4.60), lo=0.80, hi=6.20, trip=(0.30, 8.80))
    for i in range(Z):
        k = i + 1
        P.out(f"T_zone_{k}", T_zone[i], range=(15.0, 35.0), band=0.80, track=True, target=(19.5, 26.5), lo=17.5, hi=29.0, trip=(13.5, 36.0))
        P.out(f"Q_trim_{k}", q_trims[i] + 0.15 * (T_zone[i] - 22.5), range=(-6.0, 6.0), band=0.75, track=True, target=(-2.5, 2.5), lo=-5.0, hi=5.0)
    P.out("T_sup", T_sup, range=(2.0, 19.0), band=0.80, lo=4.0, hi=14.5, trip=(2.0, 19.5))
    P.out("E_tes", E_tes, range=(5.0, 96.0), band=6.0, lo=15.0, hi=88.0, trip=(4.0, 97.5))
    P.out("T_amb_m", T_amb, range=(18.0, 45.0), band=3.0, dv=True)
    return P


def _build_header_buffer_net(n_zones: int, topology: str) -> Plant:
    """Multi-vessel Torricelli buffer-tank inventory network + shared supply/discharge header."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_header_{topology}_{Z}z", dt=15.0, time_unit=60.0, substeps=4, refresh=True)

    u_hdr = P.mv("u_hdr", 0.12, 1.00, 0.08, 0.46)
    u_in = [P.mv(f"u_in_{i + 1}", 0.08, 1.00, 0.09, 0.44) for i in range(Z)]
    u_out = [P.mv(f"u_out_{i + 1}", 0.08, 1.00, 0.09, 0.48) for i in range(Z)]

    P_feed = P.load("P_feed", 4.8, 3.4, 6.2, measured=True)
    d_dem = P.load("d_dem", 1.00, 0.76, 1.24)
    cv_f = P.param("cv_f", 1.00, 0.86, 1.16)

    P_hdr = P.state("P_hdr", 3.6, lo=0.5, hi=8.5, scale=0.8)
    L_tk = [P.state(f"L_tk_{i + 1}", 50.0 + 2.0 * ((i % 3) - 1), lo=4.0, hi=96.0, scale=10.0) for i in range(Z)]

    f_hdr_in = cv_f * 2.25 * float(Z) * u_hdr * sqrt(maximum(P_feed - 0.30 * P_hdr, 0.15))
    f_ins = [cv_f * 1.85 * u_in[i] * sqrt(maximum(P_hdr - 0.015 * L_tk[i], 0.15)) for i in range(Z)]
    f_in_tot = sum(f_ins[1:], f_ins[0])
    P.der(P_hdr, (f_hdr_in - f_in_tot - 0.35 * float(Z) * (P_hdr - 3.6)) / (2.4 * float(Z)))

    # Conserving gravity equalization between adjacent tanks defined by `topology`
    exch = _neighbor_exchange(L_tk, edges, 0.16)
    f_outs = []
    for i in range(Z):
        bias = 1.0 + 0.05 * ((i % 3) - 1)
        f_out = cv_f * 1.80 * bias * d_dem * u_out[i] * sqrt(maximum(0.04 * L_tk[i] + 0.4, 0.10))
        f_outs.append(f_out)
        P.der(L_tk[i], (f_ins[i] - f_out) * 5.0 + exch[i] - 0.035 * (L_tk[i] - 50.0))

    P.out("P_hdr", P_hdr, range=(0.8, 7.5), band=0.35, track=True, target=(2.4, 5.0), lo=1.4, hi=6.4, trip=(0.6, 8.0))
    for i in range(Z):
        k = i + 1
        P.out(f"L_tk_{k}", L_tk[i], range=(8.0, 92.0), band=4.0, track=True, target=(32.0, 68.0), lo=20.0, hi=80.0, trip=(6.0, 94.0))
        P.out(f"F_out_{k}", f_outs[i], range=(0.2, 4.5), band=0.22, track=True, target=(0.85, 1.85), lo=0.35, hi=3.8)
    P.out("P_feed_m", P_feed, range=(2.5, 7.0), band=0.5, dv=True)
    return P


def _build_hx_recycle_net(n_zones: int, topology: str) -> Plant:
    """Counter-current HX train + conserving recycle loop + inverse-response bypass + shared utility."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_hx_recycle_{topology}_{Z}z", dt=15.0, time_unit=60.0, substeps=4, refresh=True)

    u_hdr = P.mv("u_hdr", 0.18, 1.00, 0.08, 0.56)
    u_util = [P.mv(f"u_util_{i + 1}", 0.08, 1.00, 0.09, 0.45) for i in range(Z)]
    u_byp = [P.mv(f"u_byp_{i + 1}", 0.04, 0.96, 0.10, 0.54) for i in range(Z)]

    T_feed = P.load("T_feed", 142.0, 126.0, 158.0, measured=True)
    f_load = P.load("f_load", 1.00, 0.78, 1.22)
    ua_f = P.param("ua_f", 1.00, 0.84, 1.16)  # fouling conductance factor

    T_rec = P.state("T_rec", 82.0, lo=40.0, hi=160.0, scale=12.0)
    T_core = [P.state(f"T_core_{i + 1}", 66.0 + 1.5 * (i % 3), lo=35.0, hi=160.0, scale=10.0) for i in range(Z)]
    T_sh = [P.state(f"T_sh_{i + 1}", 52.0 + 1.0 * (i % 2), lo=20.0, hi=130.0, scale=10.0) for i in range(Z)]

    u_avg = sum(u_util[1:], u_util[0]) / float(Z)
    P_util = (4.2 * u_hdr * u_hdr) / (0.42 + 0.28 * u_avg * u_avg)
    sqrt_pu = sqrt(maximum(P_util, 0.05))
    exch = _neighbor_exchange(T_core, edges, 0.18)

    T_outs = []
    for i in range(Z):
        f_proc = f_load * (1.15 + 0.05 * (i % 3))
        f_u = 2.40 * u_util[i] * sqrt_pu
        T_in = 0.72 * T_feed + 0.28 * T_rec
        # Enthalpy-conserving bypass split b_i in both core flow (1 - b_i) and outlet mixing
        b_i = 0.45 * u_byp[i]
        q_hx = ua_f * (0.35 + 1.95 * f_u) * (T_core[i] - T_sh[i])
        P.der(T_core[i], (f_proc * (1.0 - b_i) * (T_in - T_core[i]) - q_hx + exch[i]) / 4.8)
        P.der(T_sh[i], (f_u * (28.0 - T_sh[i]) + 0.85 * q_hx) / 4.2)
        T_out_i = (1.0 - b_i) * T_core[i] + b_i * T_in
        T_outs.append(T_out_i)

    T_out_avg = sum(T_outs[1:], T_outs[0]) / float(Z)
    P.der(T_rec, (T_out_avg - T_rec) / 5.5)

    P.out("P_util", P_util, range=(0.5, 7.0), band=0.40, track=True, target=(1.7, 3.8), lo=0.8, hi=5.8, trip=(0.3, 8.2))
    for i in range(Z):
        k = i + 1
        P.out(f"T_out_{k}", T_outs[i], range=(45.0, 145.0), band=2.2, track=True, target=(78.0, 88.0), lo=55.0, hi=125.0, trip=(40.0, 148.0))
        P.out(f"T_sh_{k}", T_sh[i], range=(25.0, 120.0), band=2.0, track=True, target=(49.0, 57.0), lo=30.0, hi=96.0, trip=(22.0, 124.0))
    P.out("T_rec", T_rec, range=(45.0, 145.0), band=2.8, lo=56.0, hi=120.0, trip=(42.0, 146.0))
    P.out("T_feed_m", T_feed, range=(110.0, 170.0), band=4.0, dv=True)
    return P


def _build_parallel_utility_net(n_zones: int, topology: str) -> Plant:
    """Parallel compressor/pump train feeding shared discharge header + surge protection (pure control)."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_parallel_utility_{topology}_{Z}z", dt=5.0, time_unit=60.0, substeps=4, refresh=True)

    u_let = P.mv("u_let", 0.08, 0.96, 0.09, 0.50)
    u_spd = [P.mv(f"u_spd_{i + 1}", 0.22, 1.00, 0.08, 0.60) for i in range(Z)]
    u_rec = [P.mv(f"u_rec_{i + 1}", 0.05, 0.95, 0.11, 0.45) for i in range(Z)]

    F_dem = P.load("F_dem", 1.00, 0.72, 1.28, measured=True)
    T_suc = P.load("T_suc", 28.0, 18.0, 40.0)
    eff_f = P.param("eff_f", 1.00, 0.86, 1.14)

    P_hdr = P.state("P_hdr", 6.2, lo=1.5, hi=12.5, scale=1.2)
    T_bus = P.state("T_bus", 62.0, lo=25.0, hi=115.0, scale=10.0)
    F_u = [P.state(f"F_u_{i + 1}", 2.2 + 0.10 * (i % 3), lo=0.2, hi=6.0, scale=0.6) for i in range(Z)]

    exch = _neighbor_exchange(F_u, edges, 0.18)
    f_net_sum = None
    heat_sum = None
    f_nets = []
    f_recs = []
    surge_margins = []
    for i in range(Z):
        k_head = (1.0 + 0.05 * ((i % 3) - 1)) * eff_f
        f_eq = k_head * (4.8 * u_spd[i] - 0.18 * P_hdr + 0.85 * u_rec[i])
        P.der(F_u[i], (f_eq - F_u[i] + exch[i]) / 1.8)
        f_net_i = maximum(F_u[i] - 0.90 * u_rec[i], 0.10)
        f_rec_i = 0.90 * u_rec[i] + 0.08 * F_u[i]
        f_nets.append(f_net_i)
        f_recs.append(f_rec_i)
        f_net_sum = f_net_i if f_net_sum is None else (f_net_sum + f_net_i)
        q_i = 18.0 * (u_spd[i] * u_spd[i]) * (1.0 + 0.012 * (T_suc - 28.0))
        heat_sum = q_i if heat_sum is None else (heat_sum + q_i)
        # Surge margin: flow above pressure-dependent surge curve (hard zone safety constraint)
        sm_i = F_u[i] - (0.25 + 0.10 * P_hdr)
        surge_margins.append(sm_i)
    assert f_net_sum is not None and heat_sum is not None

    f_out = float(Z) * (0.95 * F_dem + 1.65 * u_let) * sqrt(maximum(P_hdr / 6.0, 0.10))
    P.der(P_hdr, (f_net_sum - f_out) / (1.8 * float(Z)))
    P.der(T_bus, (heat_sum / float(Z) - 0.26 * (T_bus - T_suc)) / 4.5)

    P.out("P_hdr", P_hdr, range=(2.0, 11.5), band=0.35, track=True, target=(4.8, 7.6), lo=3.0, hi=9.8, trip=(1.8, 11.8))
    for i in range(Z):
        k = i + 1
        P.out(f"F_net_{k}", f_nets[i], range=(0.2, 4.8), band=0.22, track=True, target=(1.35, 2.20), lo=0.45, hi=4.2)
        P.out(f"F_rec_{k}", f_recs[i], range=(0.0, 1.6), band=0.12, track=True, target=(0.35, 0.85), lo=0.10, hi=1.35)
    for i in range(Z):
        k = i + 1
        P.out(f"SM_{k}", surge_margins[i], range=(-0.5, 4.5), band=0.22, lo=0.18, hi=3.8, trip=(0.02, INF))
    P.out("T_bus", T_bus, range=(30.0, 110.0), band=3.5, lo=36.0, hi=92.0, trip=(25.0, 110.0))
    P.out("F_dem_m", F_dem, range=(0.5, 1.5), band=0.12, dv=True)
    return P


def _build_quality_inventory_net(n_zones: int, topology: str) -> Plant:
    """Multi-stream blending + surge-tank inventory & composition balance (pure control).

    Inter-vessel topology edges carry conserving hydrostatic level equalization (`exch_h`)
    and symmetric diffusive solute/composition exchange (`exch_c`, approximating constant-holdup
    bi-directional mixing between neighboring surge vessels).
    """
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_quality_inv_{topology}_{Z}z", dt=20.0, time_unit=60.0, substeps=4, refresh=True)

    u_draw = P.mv("u_draw", 0.12, 0.96, 0.08, 0.52)
    u_hi = [P.mv(f"u_hi_{i + 1}", 0.06, 0.96, 0.09, 0.48) for i in range(Z)]
    u_lo = [P.mv(f"u_lo_{i + 1}", 0.06, 0.96, 0.09, 0.48) for i in range(Z)]

    C_feed = P.load("C_feed", 0.28, 0.16, 0.40, measured=True)
    d_pull = P.load("d_pull", 1.00, 0.78, 1.22)
    k_mix = P.param("k_mix", 1.00, 0.86, 1.14)

    P_blend = P.state("P_blend", 3.5, lo=0.6, hi=8.0, scale=0.8)
    H_tk = [P.state(f"H_tk_{i + 1}", 52.0 + 2.0 * ((i % 3) - 1), lo=6.0, hi=94.0, scale=10.0) for i in range(Z)]
    C_tk = [P.state(f"C_tk_{i + 1}", 0.62 + 0.02 * ((i % 3) - 1), lo=0.10, hi=0.98, scale=0.10) for i in range(Z)]

    u_tot = sum(u_hi[1:], u_hi[0]) + sum(u_lo[1:], u_lo[0])
    P.der(P_blend, (2.2 * float(Z) * (0.72 - 0.62 * u_draw) - 0.85 * u_tot - 0.35 * float(Z) * (P_blend - 3.5)) / (2.5 * float(Z)))

    exch_h = _neighbor_exchange(H_tk, edges, 0.14)
    exch_c = _neighbor_exchange(C_tk, edges, 0.08)
    for i in range(Z):
        f_hi = k_mix * 1.25 * u_hi[i]
        f_lo = k_mix * 1.25 * u_lo[i]
        f_in = f_hi + f_lo
        f_out = d_pull * (0.88 + 0.52 * u_draw) * (0.85 + 0.003 * H_tk[i])
        c_in = (f_hi * 0.95 + f_lo * C_feed) / maximum(f_in, 0.15)
        P.der(H_tk[i], (f_in - f_out) * 5.2 + exch_h[i] - 0.03 * (H_tk[i] - 52.0))
        P.der(C_tk[i], (f_in * (c_in - C_tk[i])) / maximum(0.10 * H_tk[i], 1.2) + exch_c[i])

    P.out("P_blend", P_blend, range=(0.8, 7.2), band=0.35, track=True, target=(2.2, 4.8), lo=1.3, hi=6.4, trip=(0.6, 7.8))
    for i in range(Z):
        k = i + 1
        P.out(f"H_tk_{k}", H_tk[i], range=(10.0, 90.0), band=4.0, track=True, target=(34.0, 68.0), lo=22.0, hi=80.0, trip=(8.0, 92.0))
        P.out(f"C_tk_{k}", C_tk[i], range=(0.15, 0.95), band=0.035, track=True, target=(0.48, 0.76), lo=0.30, hi=0.88, trip=(0.12, 0.96))
    P.out("C_feed_m", C_feed, range=(0.10, 0.50), band=0.05, dv=True)
    return P


_BUILDERS = {
    "thermal": _build_thermal_net,
    "header": _build_header_buffer_net,
    "hx_recycle": _build_hx_recycle_net,
    "parallel_utility": _build_parallel_utility_net,
    "quality_inv": _build_quality_inventory_net,
}


@lru_cache(maxsize=128)
def build_compositional_plant(family: str, n_zones: int = 3, topology: str = "line") -> Plant:
    """Build and cache a canonical symbolic `Plant` for `(family, n_zones, topology)`."""
    fam = str(family).strip().lower()
    topo = str(topology).strip().lower()
    z = int(n_zones)
    if fam not in _BUILDERS:
        raise ValueError(f"Unknown compositional mech family={family!r}; expected one of {COMPOSITIONAL_MECH_FAMILIES}")
    if topo not in COMPOSITIONAL_MECH_TOPOLOGIES:
        raise ValueError(f"Unknown topology={topology!r}; expected one of {COMPOSITIONAL_MECH_TOPOLOGIES}")
    if z < 2 or z > 5:
        raise ValueError(f"n_zones must be in 2..5, got {z}")
    return _BUILDERS[fam](z, topo)


def compositional_mech_dims(family: str, n_zones: int = 3, topology: str = "line") -> tuple[int, int]:
    """Return static `(ncv_total, nmv)` in O(1) without symbolic compilation."""
    fam = str(family).strip().lower()
    z = int(n_zones)
    if fam not in _BUILDERS:
        raise ValueError(f"Unknown compositional mech family={family!r}; expected one of {COMPOSITIONAL_MECH_FAMILIES}")
    if z < 2 or z > 5:
        raise ValueError(f"n_zones must be in 2..5, got {z}")
    m = 1 + 2 * z
    if fam == "thermal":
        return 4 + 2 * z, m
    if fam == "header":
        return 2 + 2 * z, m
    if fam == "hx_recycle":
        return 3 + 2 * z, m
    if fam == "parallel_utility":
        return 3 + 3 * z, m
    if fam == "quality_inv":
        return 2 + 2 * z, m
    raise ValueError(f"Unhandled family={fam!r}")


def build_compositional_batch(
    n: int,
    family: str = "thermal",
    n_zones: int = 3,
    topology: str = "line",
    *,
    seed: int = 0,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    nseg: int = NSEG,
    dmax: int = DMAX,
    permute_slots: bool = True,
    quiet: bool = False,
    blind: bool = False,
    menu: Optional[PR.Menu] = None,
    pace_range: tuple[float, float] = PACE,
    dv_delay_max: int = 8,
    actuator_fault_prob: float = 0.0,
    faults_prob: float = 0.0,
    fast_train: bool = True,
) -> ProcessBatch:
    """Compile a variable-topology compositional network natively into a canonical `ProcessBatch`."""
    plant = build_compositional_plant(family, n_zones, topology)
    batch = build_mech(
        int(n),
        seed=int(seed),
        plants=[plant],
        dims="compact",
        device=device,
        dtype=dtype,
        nseg=int(nseg),
        dmax=int(dmax),
        permute_slots=bool(permute_slots),
        include_contrib=False,
        quiet=bool(quiet),
        blind=bool(blind),
        menu=menu,
        pace_range=pace_range,
        dv_delay_max=int(dv_delay_max),
        actuator_fault_prob=float(actuator_fault_prob),
        faults_prob=float(faults_prob),
        fast_train=bool(fast_train),
    )
    batch.meta["compositional_mech"] = dict(
        family=str(family),
        n_zones=int(n_zones),
        topology=str(topology),
        plant_name=plant.name,
    )
    return batch


__all__ = [
    "COMPOSITIONAL_MECH_FAMILIES",
    "COMPOSITIONAL_MECH_TOPOLOGIES",
    "COMPOSITIONAL_TRAIN_TOPOLOGIES",
    "COMPOSITIONAL_OOD_TOPOLOGIES",
    "COMPOSITIONAL_TRAIN_Z",
    "build_compositional_plant",
    "compositional_mech_dims",
    "build_compositional_batch",
]
