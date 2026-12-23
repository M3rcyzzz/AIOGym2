"""Canonical `ProcessBatch`-native compositional multi-unit conservation networks for Hflash.

Provides five MIT clean-room, first-principles symbolic `Plant` families compiled natively through
`hflash.plants.mech_builder.build_mech` into standard GPU-batched `ProcessBatch` objects compatible
with `hflash.core.step`, `PhysicsState`, `PublicRunner`, and all 7 `hflash.conform()` gates:

  1. `thermal`          — Multi-zone hydronic/thermal network + shared cooling header + TES balance
  2. `header`           — Multi-vessel Torricelli buffer-tank inventory network + shared header
  3. `hx_recycle`       — Counter-current heat-exchanger train + conserving recycle loop + bypass trim
  4. `parallel_utility` — Parallel compressor/pump train + shared discharge header + surge limits
  5. `quality_inv`      — Multi-stream blending + surge-tank inventory & composition balance

All five families support variable scale (`n_zones` in `2..7`) and explicit inter-unit graph
topologies (`"line"`, `"ring"`, `"star"`, `"islands"`, `"tree"`), carry explicit `CONSERVATION_SPECS`
and canonical unlabeled graph isomorphism metadata (`canonical_graph_signature`,
`audit_compositional_topology_uniqueness`), strictly follow the Pure Control Optimizer contract
(zero economic pricing, zero commercial work-order channels), and carry measured upstream
disturbance channels (`dv=True`) for native feedforward & cross-loop coupling.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import itertools
import json
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.types import DMAX, NSEG, ProcessBatch
from hflash.engine.expr import clamp, maximum, sqrt, tanh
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

COMPOSITIONAL_GENERATOR_ID: str = "hflash.compositional_mech"
COMPOSITIONAL_GENERATOR_VERSION: str = "1.0"
COMPOSITIONAL_CLOCK_VERSION: str = "discrete-dt-v1"
SUPPORTED_COMPOSITIONAL_GENERATOR_VERSIONS: tuple[str, ...] = ("1.0",)

CONSERVATION_SPECS: dict[str, dict[str, Any]] = {
    "thermal": {
        "family": "thermal",
        "conserved_quantities": (
            "inter_zone_sensible_thermal_energy: sum_i (7.5 * dT_zone_i/dt_internal) == 0 across all internal topology edges",
            "return_header_enthalpy_mixing: T_ret = sum_i (flow_i * T_zone_i) / sum_i flow_i for sum_i flow_i >= 0.25",
        ),
        "approximations": (
            "uniform per-zone thermal capacitance (C_z = 7.5) and constant specific heat",
            "algebraic chilled-water header pressure curve P_hdr and linearized ambient COP derating",
            "TES state E_tes uses normalized mean trim dispatch and ambient self-discharge -0.06*(E_tes - 52)",
            "coil return temperature proxy uses T_zone_i directly with numerical floor f_tot >= 0.25",
        ),
        "exact_internal_conservation": True,
    },
    "header": {
        "family": "header",
        "conserved_quantities": (
            "inter_vessel_inventory: sum_i (dL_tk_i/dt_internal) == 0 across all internal topology edges",
            "header_branch_flow_split: f_in_tot == sum_i f_ins[i] between shared supply header and buffer vessels",
        ),
        "approximations": (
            "linearized hydrostatic equalization 0.16*(L_j - L_i) between equal-area vessels",
            "weak self-regulating level trim -0.035*(L_tk_i - 50) and header pressure relief -0.35*Z*(P_hdr - 3.6)",
            "Torricelli pressure-drop square roots floored at 0.15 / 0.10 for finite Jacobians",
        ),
        "exact_internal_conservation": True,
    },
    "hx_recycle": {
        "family": "hx_recycle",
        "conserved_quantities": (
            "inter_unit_core_thermal_energy: sum_i (4.8 * dT_core_i/dt_internal) == 0 across all internal topology edges",
            "bypass_enthalpy_split: T_out_i = (1 - b_i) * T_core_i + b_i * T_in matches core flow fraction (1 - b_i)",
            "feed_recycle_mixing: T_in = 0.72 * T_feed + 0.28 * T_rec (weights sum to 1.0)",
        ),
        "approximations": (
            "uniform core holdup (4.8) and shell holdup (4.2) with 15% lumped shell heat loss (0.85 * q_hx)",
            "lumped single-node counter-current driving force (T_core_i - T_sh_i) and equal-weight recycle header mean",
            "algebraic utility header pressure curve P_util floored at 0.05",
        ),
        "exact_internal_conservation": True,
    },
    "parallel_utility": {
        "family": "parallel_utility",
        "conserved_quantities": (
            "inter_train_flow_exchange: sum_i (1.8 * dF_u_i/dt_internal) == 0 across all internal topology edges",
            "discharge_header_flow_aggregation: f_net_sum == sum_i f_net_i feeding shared header pressure balance",
        ),
        "approximations": (
            "anti-surge net discharge floor f_net_i = max(F_u_i - 0.90*u_rec_i, 0.10) and recycle proxy 0.90*u_rec_i + 0.08*F_u_i",
            "linearized compressor head-flow map f_eq and linearized surge margin SM_i = F_u_i - (0.25 + 0.10*P_hdr)",
            "lumped shaft/discharge thermal bus T_bus driven by quadratic speed dissipation 18*u_spd^2",
        ),
        "exact_internal_conservation": True,
    },
    "quality_inv": {
        "family": "quality_inv",
        "conserved_quantities": (
            "inter_vessel_inventory: sum_i (dH_tk_i/dt_internal) == 0 across all internal topology edges",
            "inter_vessel_species_mass: sum_i (H_tk_i * dC_tk_i/dt_internal + C_tk_i * dH_tk_i/dt_internal) == 0 to machine precision for all (H, C)",
            "single_vessel_external_species_balance: d(H_i*C_i)/dt_ext = q_in*c_in - (q_out + 0.03*(H_i - 52))*C_i with matching holdup H_i",
            "blending_inlet_species_conservation: c_in = (f_hi * 0.95 + f_lo * C_feed) / f_in for f_in >= 0.15",
        ),
        "approximations": (
            "smooth C-infinity hyperbolic-tangent upwind face weighting tanh(20*F_ij) preserving exact antisymmetry J_ij + J_ji == 0",
            "linearized hydrostatic internal flow F_ij = 0.14*(H_i - H_j) and constant diffusive species conductance k_diff = 2.0",
            "weak open-loop level stabilization trim -0.03*(H_tk_i - 52) at vessel composition and lumped P_blend header relief",
            "numerical floors H_tk_i >= 1e-3 and f_in >= 0.15",
        ),
        "exact_internal_conservation": True,
    },
}


def _topology_edges(n_zones: int, topology: str) -> list[tuple[int, int]]:
    """Return undirected inter-unit coupling edges for `topology` on `0..n_zones-1`."""
    z = int(n_zones)
    if z < 2:
        raise ValueError(f"n_zones must be >= 2, got {z}")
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
        if z < 5:
            # Note: every tree on z <= 4 vertices is isomorphic to either line (z=2,3,4) or star (z=2,3,4);
            # kept valid when requested while metadata truthfully records `isomorphic_to="line"`.
            return [((i - 1) // 2, i) for i in range(1, z)]
        # True non-path, non-star branched tree for z >= 5:
        # z=5 -> [(0,1), (1,2), (1,3), (2,4)], degree sequence (3,2,1,1,1);
        # z>=6 attaches extra leaves alternating on nodes 2 and 3 so max degree stays in 3..z-2.
        edges = [(0, 1), (1, 2), (1, 3), (2, 4)]
        for k in range(5, z):
            parent = 2 if (k % 2 == 1) else 3
            edges.append((parent, k))
        return edges
    raise ValueError(f"Unsupported topology={topology!r}; expected one of {COMPOSITIONAL_MECH_TOPOLOGIES}")


@lru_cache(maxsize=512)
def _canonical_graph_signature_cached(
    z: int,
    norm_edges: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Exact permutation-minimized canonical unlabeled edge list on `0..z-1`."""
    if not norm_edges:
        return ()
    if len(norm_edges) == 1:
        return ((0, 1),)
    if z > 8:
        raise ValueError(f"Exact canonical_graph_signature supports n_zones <= 8, got {z}")

    adj: list[list[int]] = [[] for _ in range(z)]
    for u, v in norm_edges:
        adj[u].append(v)
        adj[v].append(u)
    degs = [len(a) for a in adj]
    d_max = max(degs)
    # In the lexicographically smallest sorted edge list, vertex label 0 MUST be a maximum-degree
    # vertex and its neighbors MUST receive labels 1..d_max (producing prefix (0,1)..(0,d_max)).
    best: Optional[tuple[tuple[int, int], ...]] = None
    all_nodes = tuple(range(z))
    for root in range(z):
        if degs[root] != d_max:
            continue
        nbrs = tuple(adj[root])
        nbr_set = set(nbrs)
        rest = tuple(v for v in all_nodes if v != root and v not in nbr_set)
        for nbr_order in itertools.permutations(nbrs):
            for rest_order in itertools.permutations(rest):
                inv = (root,) + nbr_order + rest_order
                perm = [0] * z
                for new_lbl, old_v in enumerate(inv):
                    perm[old_v] = new_lbl
                relabeled = tuple(
                    sorted((a, b) if a < b else (b, a) for u, v in norm_edges for a, b in ((perm[u], perm[v]),))
                )
                if best is None or relabeled < best:
                    best = relabeled
    assert best is not None
    return best


def canonical_graph_signature(
    n_zones: int,
    edges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Return the exact canonical unlabeled graph signature (min sorted edge list over S_n)."""
    z = int(n_zones)
    if z < 0:
        raise ValueError(f"n_zones must be >= 0, got {z}")
    norm_set: set[tuple[int, int]] = set()
    for u_raw, v_raw in edges:
        u, v = int(u_raw), int(v_raw)
        if u < 0 or u >= z or v < 0 or v >= z:
            raise ValueError(f"Edge ({u}, {v}) out of bounds for n_zones={z}")
        if u == v:
            continue
        norm_set.add((u, v) if u < v else (v, u))
    return _canonical_graph_signature_cached(z, tuple(sorted(norm_set)))


def _degree_sequence(n_zones: int, edges: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    degs = [0] * int(n_zones)
    for u, v in edges:
        degs[int(u)] += 1
        degs[int(v)] += 1
    return tuple(sorted(degs, reverse=True))


@lru_cache(maxsize=64)
def _topology_metadata(n_zones: int, topology: str) -> dict[str, Any]:
    """Return truthful unlabeled-isomorphism metadata for `(n_zones, topology)`."""
    z = int(n_zones)
    topo = str(topology).strip().lower()
    edges = tuple(_topology_edges(z, topo))
    sig = canonical_graph_signature(z, edges)
    deg_seq = _degree_sequence(z, edges)
    matches = tuple(
        other
        for other in COMPOSITIONAL_MECH_TOPOLOGIES
        if canonical_graph_signature(z, _topology_edges(z, other)) == sig
    )
    canonical_topo = matches[0]
    other_matches = tuple(t for t in matches if t != topo)
    return {
        "edges": edges,
        "canonical_signature": sig,
        "degree_sequence": deg_seq,
        "canonical_topology": canonical_topo,
        "isomorphic_to": None if canonical_topo == topo else canonical_topo,
        "isomorphic_topologies": other_matches,
        "is_unique_topology": len(other_matches) == 0,
    }


def audit_compositional_topology_uniqueness(
    families: Sequence[str] = COMPOSITIONAL_MECH_FAMILIES,
    z_values: Sequence[int] = (2, 3, 4, 5),
    topologies: Sequence[str] = COMPOSITIONAL_MECH_TOPOLOGIES,
) -> dict[str, Any]:
    """Audit named compositional configs vs unique unlabeled graph classes and flag collisions."""
    fams = tuple(str(f).strip().lower() for f in families)
    zs = tuple(int(z) for z in z_values)
    topos = tuple(str(t).strip().lower() for t in topologies)
    for fam in fams:
        if fam not in _BUILDERS:
            raise ValueError(f"Unknown compositional mech family={fam!r}; expected one of {COMPOSITIONAL_MECH_FAMILIES}")
    for topo in topos:
        if topo not in COMPOSITIONAL_MECH_TOPOLOGIES:
            raise ValueError(f"Unknown topology={topo!r}; expected one of {COMPOSITIONAL_MECH_TOPOLOGIES}")
    for z in zs:
        if z < 2 or z > 8:
            raise ValueError(f"z_values entries must be in 2..8, got {z}")

    by_z: dict[int, dict[str, Any]] = {}
    all_duplicate_pairs: list[dict[str, Any]] = []
    tree_collisions: list[dict[str, Any]] = []

    for z in zs:
        sigs: dict[str, tuple[tuple[int, int], ...]] = {}
        degs: dict[str, tuple[int, ...]] = {}
        groups: dict[tuple[tuple[int, int], ...], list[str]] = {}
        for topo in topos:
            edges = _topology_edges(z, topo)
            sig = canonical_graph_signature(z, edges)
            sigs[topo] = sig
            degs[topo] = _degree_sequence(z, edges)
            groups.setdefault(sig, []).append(topo)

        eq_classes: list[dict[str, Any]] = []
        dup_pairs_z: list[dict[str, Any]] = []
        for sig, members in groups.items():
            eq_classes.append(
                {
                    "signature": sig,
                    "topologies": tuple(members),
                    "canonical_topology": members[0],
                    "degree_sequence": degs[members[0]],
                }
            )
            if len(members) > 1:
                for a_idx in range(len(members)):
                    for b_idx in range(a_idx + 1, len(members)):
                        ta, tb = members[a_idx], members[b_idx]
                        pair = {
                            "z": z,
                            "topology_a": ta,
                            "topology_b": tb,
                            "signature": sig,
                            "tree_collision": ("tree" in (ta, tb)),
                        }
                        dup_pairs_z.append(pair)
                        all_duplicate_pairs.append(pair)
                if "tree" in members:
                    non_tree = tuple(m for m in members if m != "tree")
                    tree_collisions.append(
                        {
                            "z": z,
                            "topology": "tree",
                            "isomorphic_to": non_tree[0],
                            "matches": non_tree,
                            "signature": sig,
                        }
                    )

        by_z[z] = {
            "signatures": sigs,
            "degree_sequences": degs,
            "equivalence_classes": eq_classes,
            "named_count": len(topos),
            "unique_count": len(eq_classes),
            "duplicate_pairs": dup_pairs_z,
        }

    named_per_fam = len(zs) * len(topos)
    unique_per_fam = sum(by_z[z]["unique_count"] for z in zs)
    per_family = {
        fam: {
            "named_configs": named_per_fam,
            "unique_graphs": unique_per_fam,
            "duplicate_pairs": [dict(p) for p in all_duplicate_pairs],
        }
        for fam in fams
    }
    z5_tree_unique = (
        5 in by_z
        and "tree" in by_z[5]["signatures"]
        and all(by_z[5]["signatures"]["tree"] != by_z[5]["signatures"][t] for t in topos if t != "tree")
    )
    return {
        "families": fams,
        "z_values": zs,
        "topologies": topos,
        "named_configs_per_family": named_per_fam,
        "unique_graphs_per_family": unique_per_fam,
        "total_named_configs": len(fams) * named_per_fam,
        "total_unique_graphs": len(fams) * unique_per_fam,
        "per_family": per_family,
        "by_z": by_z,
        "duplicate_pairs": all_duplicate_pairs,
        "tree_collisions": tree_collisions,
        "z5_tree_unique": z5_tree_unique,
    }


def _neighbor_exchange(states: list[Any], edges: list[tuple[int, int]], coeff: float) -> list[Any]:
    """Compute strictly conserving pairwise exchange `sum_{j in N(i)} coeff * (x_j - x_i)`."""
    n = len(states)
    terms: list[Any] = [0.0 for _ in range(n)]
    for i, j in edges:
        flux = coeff * (states[j] - states[i])
        terms[i] = terms[i] + flux
        terms[j] = terms[j] - flux
    return terms


def _conserving_species_exchange(
    holdups: list[Any],
    concs: list[Any],
    edges: list[tuple[int, int]],
    k_h: float,
    k_diff: float,
    upwind_beta: float = 20.0,
) -> tuple[list[Any], list[Any]]:
    """Compute exact holdup- and species-mass-conserving internal fluxes over `edges`.

    For each undirected edge `(i, j)`:
      - Hydrostatic flow from `i` to `j`: `F_ij = k_h * (H_i - H_j)`
      - Smooth symmetric upwind face concentration:
          `C_upw_ij = 0.5 * (C_i + C_j) + 0.5 * tanh(upwind_beta * F_ij) * (C_i - C_j)`
      - Antisymmetric total species flux leaving `i` into `j`:
          `J_ij = F_ij * C_upw_ij + k_diff * (C_i - C_j)` (`J_ij + J_ji == 0` identically)

    Returns `(dh_int, dc_num_int)` so that with `dH_i/dt_int = dh_int[i]` and
    `dC_i/dt_int = dc_num_int[i] / maximum(H_i, 1e-3)`:
      - `sum_i dH_i/dt_int == 0` identically,
      - `sum_i (H_i * dC_i/dt_int + C_i * dH_i/dt_int) == 0` identically to machine precision.
    """
    n = len(holdups)
    dh_int: list[Any] = [0.0 for _ in range(n)]
    dc_num_int: list[Any] = [0.0 for _ in range(n)]
    for i, j in edges:
        f_ij = k_h * (holdups[i] - holdups[j])
        c_upw = 0.5 * (concs[i] + concs[j]) + 0.5 * tanh(upwind_beta * f_ij) * (concs[i] - concs[j])
        j_ij = f_ij * c_upw + k_diff * (concs[i] - concs[j])
        dh_int[i] = dh_int[i] - f_ij
        dh_int[j] = dh_int[j] + f_ij
        dc_num_int[i] = dc_num_int[i] - j_ij + concs[i] * f_ij
        dc_num_int[j] = dc_num_int[j] + j_ij - concs[j] * f_ij
    return dh_int, dc_num_int


def _build_thermal_net(n_zones: int, topology: str) -> Plant:
    """Multi-zone thermal energy balance + shared chilled-water header + central TES."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_thermal_{topology}_{Z}z", dt=20.0, time_unit=60.0, substeps=4, refresh=True)

    u_hdr = P.mv("u_hdr", 0.20, 1.00, 0.08, 0.58, unit="frac")
    u_chw = [P.mv(f"u_chw_{i + 1}", 0.12, 1.00, 0.09, 0.52, unit="frac") for i in range(Z)]
    u_trim = [P.mv(f"u_trim_{i + 1}", -0.90, 0.90, 0.12, 0.00, unit="frac") for i in range(Z)]

    T_amb = P.load("T_amb", 31.0, 22.0, 41.0, measured=True, unit="degC")
    q_occ = P.load("q_occ", 1.00, 0.68, 1.38, unit="1")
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

    P.out("P_hdr", P_hdr, range=(0.50, 7.20), band=0.45, track=True, target=(1.60, 4.60), lo=0.80, hi=6.20, trip=(0.30, 8.80), unit="bar")
    for i in range(Z):
        k = i + 1
        P.out(f"T_zone_{k}", T_zone[i], range=(15.0, 35.0), band=0.80, track=True, target=(19.5, 26.5), lo=17.5, hi=29.0, trip=(13.5, 36.0), unit="degC")
        P.out(f"Q_trim_{k}", q_trims[i] + 0.15 * (T_zone[i] - 22.5), range=(-6.0, 6.0), band=0.75, track=True, target=(-2.5, 2.5), lo=-5.0, hi=5.0, unit="kW")
    P.out("T_sup", T_sup, range=(2.0, 19.0), band=0.80, lo=4.0, hi=14.5, trip=(2.0, 19.5), unit="degC")
    P.out("E_tes", E_tes, range=(5.0, 96.0), band=6.0, lo=15.0, hi=88.0, trip=(4.0, 97.5), unit="%")
    P.out("T_amb_m", T_amb, range=(18.0, 45.0), band=3.0, dv=True, unit="degC")
    return P


def _build_header_buffer_net(n_zones: int, topology: str) -> Plant:
    """Multi-vessel Torricelli buffer-tank inventory network + shared supply/discharge header."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_header_{topology}_{Z}z", dt=15.0, time_unit=60.0, substeps=4, refresh=True)

    u_hdr = P.mv("u_hdr", 0.12, 1.00, 0.08, 0.46, unit="frac")
    u_in = [P.mv(f"u_in_{i + 1}", 0.08, 1.00, 0.09, 0.44, unit="frac") for i in range(Z)]
    u_out = [P.mv(f"u_out_{i + 1}", 0.08, 1.00, 0.09, 0.48, unit="frac") for i in range(Z)]

    P_feed = P.load("P_feed", 4.8, 3.4, 6.2, measured=True, unit="bar")
    d_dem = P.load("d_dem", 1.00, 0.76, 1.24, unit="1")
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

    P.out("P_hdr", P_hdr, range=(0.8, 7.5), band=0.35, track=True, target=(2.4, 5.0), lo=1.4, hi=6.4, trip=(0.6, 8.0), unit="bar")
    for i in range(Z):
        k = i + 1
        P.out(f"L_tk_{k}", L_tk[i], range=(8.0, 92.0), band=4.0, track=True, target=(32.0, 68.0), lo=20.0, hi=80.0, trip=(6.0, 94.0), unit="%")
        P.out(f"F_out_{k}", f_outs[i], range=(0.2, 4.5), band=0.22, track=True, target=(0.85, 1.85), lo=0.35, hi=3.8, unit="m3/min")
    P.out("P_feed_m", P_feed, range=(2.5, 7.0), band=0.5, dv=True, unit="bar")
    return P


def _build_hx_recycle_net(n_zones: int, topology: str) -> Plant:
    """Counter-current HX train + conserving recycle loop + inverse-response bypass + shared utility."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_hx_recycle_{topology}_{Z}z", dt=15.0, time_unit=60.0, substeps=4, refresh=True)

    u_hdr = P.mv("u_hdr", 0.18, 1.00, 0.08, 0.56, unit="frac")
    u_util = [P.mv(f"u_util_{i + 1}", 0.08, 1.00, 0.09, 0.45, unit="frac") for i in range(Z)]
    u_byp = [P.mv(f"u_byp_{i + 1}", 0.04, 0.96, 0.10, 0.54, unit="frac") for i in range(Z)]

    T_feed = P.load("T_feed", 142.0, 126.0, 158.0, measured=True, unit="degC")
    f_load = P.load("f_load", 1.00, 0.78, 1.22, unit="1")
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

    P.out("P_util", P_util, range=(0.5, 7.0), band=0.40, track=True, target=(1.7, 3.8), lo=0.8, hi=5.8, trip=(0.3, 8.2), unit="bar")
    for i in range(Z):
        k = i + 1
        P.out(f"T_out_{k}", T_outs[i], range=(45.0, 145.0), band=2.2, track=True, target=(78.0, 88.0), lo=55.0, hi=125.0, trip=(40.0, 148.0), unit="degC")
        P.out(f"T_sh_{k}", T_sh[i], range=(25.0, 120.0), band=2.0, track=True, target=(49.0, 57.0), lo=30.0, hi=96.0, trip=(22.0, 124.0), unit="degC")
    P.out("T_rec", T_rec, range=(45.0, 145.0), band=2.8, lo=56.0, hi=120.0, trip=(42.0, 146.0), unit="degC")
    P.out("T_feed_m", T_feed, range=(110.0, 170.0), band=4.0, dv=True, unit="degC")
    return P


def _build_parallel_utility_net(n_zones: int, topology: str) -> Plant:
    """Parallel compressor/pump train feeding shared discharge header + surge protection (pure control)."""
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_parallel_utility_{topology}_{Z}z", dt=5.0, time_unit=60.0, substeps=4, refresh=True)

    u_let = P.mv("u_let", 0.08, 0.96, 0.09, 0.50, unit="frac")
    u_spd = [P.mv(f"u_spd_{i + 1}", 0.22, 1.00, 0.08, 0.60, unit="frac") for i in range(Z)]
    u_rec = [P.mv(f"u_rec_{i + 1}", 0.05, 0.95, 0.11, 0.45, unit="frac") for i in range(Z)]

    F_dem = P.load("F_dem", 1.00, 0.72, 1.28, measured=True, unit="1")
    T_suc = P.load("T_suc", 28.0, 18.0, 40.0, unit="degC")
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

    P.out("P_hdr", P_hdr, range=(2.0, 11.5), band=0.35, track=True, target=(4.8, 7.6), lo=3.0, hi=9.8, trip=(1.8, 11.8), unit="bar")
    for i in range(Z):
        k = i + 1
        P.out(f"F_net_{k}", f_nets[i], range=(0.2, 4.8), band=0.22, track=True, target=(1.35, 2.20), lo=0.45, hi=4.2, unit="m3/min")
        P.out(f"F_rec_{k}", f_recs[i], range=(0.0, 1.6), band=0.12, track=True, target=(0.35, 0.85), lo=0.10, hi=1.35, unit="m3/min")
    for i in range(Z):
        k = i + 1
        P.out(f"SM_{k}", surge_margins[i], range=(-0.5, 4.5), band=0.22, lo=0.18, hi=3.8, trip=(0.02, INF), unit="m3/min")
    P.out("T_bus", T_bus, range=(30.0, 110.0), band=3.5, lo=36.0, hi=92.0, trip=(25.0, 110.0), unit="degC")
    P.out("F_dem_m", F_dem, range=(0.5, 1.5), band=0.12, dv=True, unit="1")
    return P


def _build_quality_inventory_net(n_zones: int, topology: str) -> Plant:
    """Multi-stream blending + surge-tank inventory & composition balance (pure control).

    Inter-vessel topology edges carry exact holdup- and species-mass-conserving hydrostatic
    advection (smooth upwind `tanh(20 * F_ij)`) plus antisymmetric diffusive solute exchange:
    `d(sum_i H_i)/dt_internal == 0` and `d(sum_i H_i * C_i)/dt_internal == 0` to machine
    precision for arbitrary vessel holdups `H_i` and concentrations `C_i`.
    """
    Z = int(n_zones)
    edges = _topology_edges(Z, topology)
    P = Plant(f"comp_quality_inv_{topology}_{Z}z", dt=20.0, time_unit=60.0, substeps=4, refresh=True)

    u_draw = P.mv("u_draw", 0.12, 0.96, 0.08, 0.52, unit="frac")
    u_hi = [P.mv(f"u_hi_{i + 1}", 0.06, 0.96, 0.09, 0.48, unit="frac") for i in range(Z)]
    u_lo = [P.mv(f"u_lo_{i + 1}", 0.06, 0.96, 0.09, 0.48, unit="frac") for i in range(Z)]

    C_feed = P.load("C_feed", 0.28, 0.16, 0.40, measured=True, unit="frac")
    d_pull = P.load("d_pull", 1.00, 0.78, 1.22, unit="1")
    k_mix = P.param("k_mix", 1.00, 0.86, 1.14)

    P_blend = P.state("P_blend", 3.5, lo=0.6, hi=8.0, scale=0.8)
    H_tk = [P.state(f"H_tk_{i + 1}", 52.0 + 2.0 * ((i % 3) - 1), lo=6.0, hi=94.0, scale=10.0) for i in range(Z)]
    C_tk = [P.state(f"C_tk_{i + 1}", 0.62 + 0.02 * ((i % 3) - 1), lo=0.10, hi=0.98, scale=0.10) for i in range(Z)]

    u_tot = sum(u_hi[1:], u_hi[0]) + sum(u_lo[1:], u_lo[0])
    P.der(P_blend, (2.2 * float(Z) * (0.72 - 0.62 * u_draw) - 0.85 * u_tot - 0.35 * float(Z) * (P_blend - 3.5)) / (2.5 * float(Z)))

    dh_int, dc_num_int = _conserving_species_exchange(H_tk, C_tk, edges, k_h=0.14, k_diff=2.0, upwind_beta=20.0)
    for i in range(Z):
        f_hi = k_mix * 1.25 * u_hi[i]
        f_lo = k_mix * 1.25 * u_lo[i]
        f_in = f_hi + f_lo
        f_out = d_pull * (0.88 + 0.52 * u_draw) * (0.85 + 0.003 * H_tk[i])
        c_in = (f_hi * 0.95 + f_lo * C_feed) / maximum(f_in, 0.15)
        q_in = 5.2 * f_in
        q_out = 5.2 * f_out
        h_safe = maximum(H_tk[i], 1e-3)
        P.der(H_tk[i], q_in - q_out + dh_int[i] - 0.03 * (H_tk[i] - 52.0))
        P.der(C_tk[i], (q_in * (c_in - C_tk[i]) + dc_num_int[i]) / h_safe)

    P.out("P_blend", P_blend, range=(0.8, 7.2), band=0.35, track=True, target=(2.2, 4.8), lo=1.3, hi=6.4, trip=(0.6, 7.8), unit="bar")
    for i in range(Z):
        k = i + 1
        P.out(f"H_tk_{k}", H_tk[i], range=(10.0, 90.0), band=4.0, track=True, target=(34.0, 68.0), lo=22.0, hi=80.0, trip=(8.0, 92.0), unit="%")
        P.out(f"C_tk_{k}", C_tk[i], range=(0.15, 0.95), band=0.035, track=True, target=(0.48, 0.76), lo=0.30, hi=0.88, trip=(0.12, 0.96), unit="frac")
    P.out("C_feed_m", C_feed, range=(0.10, 0.50), band=0.05, dv=True, unit="frac")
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
    if z < 2 or z > 7:
        raise ValueError(f"n_zones must be in 2..7, got {z}")
    plant = _BUILDERS[fam](z, topo)
    topo_meta = _topology_metadata(z, topo)
    plant.meta = {
        "generator": COMPOSITIONAL_GENERATOR_ID,
        "generator_version": COMPOSITIONAL_GENERATOR_VERSION,
        "clock_version": COMPOSITIONAL_CLOCK_VERSION,
        "family": fam,
        "n_zones": z,
        "topology": topo,
        "plant_name": plant.name,
        **topo_meta,
        "conservation_spec": dict(CONSERVATION_SPECS[fam]),
    }
    return plant


def compositional_plant_fingerprint(plant: Plant) -> str:
    """Compute a deterministic SHA-256 structural fingerprint over equations, ports, and canonical signature."""
    h = hashlib.sha256()
    pmeta = getattr(plant, "meta", None)
    topo_sig: dict[str, Any] = {}
    if isinstance(pmeta, Mapping):
        sub = pmeta.get("compositional_mech") if isinstance(pmeta.get("compositional_mech"), Mapping) else pmeta
        if isinstance(sub, Mapping):
            for k_m in ("family", "n_zones", "topology", "canonical_topology", "isomorphic_to"):
                if k_m in sub:
                    topo_sig[k_m] = sub[k_m]
            if "edges" in sub:
                topo_sig["edges"] = [[int(u), int(v)] for u, v in sub["edges"]]
            if "canonical_signature" in sub:
                topo_sig["canonical_signature"] = [[int(u), int(v)] for u, v in sub["canonical_signature"]]
            if "degree_sequence" in sub:
                topo_sig["degree_sequence"] = [int(d) for d in sub["degree_sequence"]]

    def _norm_num(v: Any) -> Any:
        if isinstance(v, float):
            if v == float("inf"):
                return "inf"
            if v == float("-inf"):
                return "-inf"
            if v != v:
                return "nan"
        return v

    def _norm_pair(v: Any) -> Any:
        if v is None:
            return None
        return [_norm_num(float(v[0])), _norm_num(float(v[1]))]

    hdr = json.dumps(
        dict(
            name=str(plant.name),
            dt=float(plant.dt),
            time_unit=float(plant.time_unit),
            substeps=int(plant.substeps),
            refresh=bool(plant.refresh),
            allow_unstable=bool(getattr(plant, "allow_unstable", False)),
            nx=int(plant.nx),
            nw=int(plant.nw),
            np=int(plant.np),
            ny=int(plant.ny),
            xs=[
                [str(s["name"]), _norm_num(float(s["lo"])), _norm_num(float(s["hi"])), float(s["scale"]), float(s["mass"])]
                for s in plant.xs
            ],
            ws=[
                [
                    str(w["name"]),
                    str(w["kind"]),
                    _norm_num(float(w["lo"])),
                    _norm_num(float(w["hi"])),
                    _norm_num(float(w["nom"])),
                    _norm_num(float(w.get("slew", 0.0))),
                    bool(w.get("measured", False)),
                ]
                for w in plant.ws
            ],
            ps=[
                [str(p["name"]), _norm_num(float(p["nom"])), _norm_num(float(p["lo"])), _norm_num(float(p["hi"]))]
                for p in plant.ps
            ],
            ys=[
                [
                    str(o["name"]),
                    _norm_pair(o.get("range")),
                    _norm_num(float(o["band"])) if o.get("band") is not None else None,
                    _norm_num(float(o["lo"])) if o.get("lo") is not None else None,
                    _norm_num(float(o["hi"])) if o.get("hi") is not None else None,
                    _norm_pair(o.get("target")),
                    _norm_pair(o.get("trip")),
                    bool(o.get("track", False)),
                    bool(o.get("integ", False)),
                    bool(o.get("dv", False)),
                ]
                for o in plant.ys
            ],
            topo=topo_sig,
        ),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    h.update(hdr.encode("utf-8"))
    for kind in ("f", "fj", "y"):
        tab = plant.table(kind)
        h.update(kind.encode("ascii"))
        h.update(np.ascontiguousarray(tab.count, dtype=np.int64).tobytes())
        for op_key in sorted(tab.ops.keys()):
            h.update(f"{op_key[0]}:{op_key[1]}".encode("ascii"))
            for arr in tab.ops[op_key]:
                h.update(np.ascontiguousarray(arr).tobytes())
        for out_k in sorted(tab.outs.keys()):
            h.update(out_k.encode("ascii"))
            h.update(np.ascontiguousarray(tab.outs[out_k]).tobytes())
        for idx_k in sorted(tab.idx.keys()):
            h.update(idx_k.encode("ascii"))
            h.update(np.ascontiguousarray(tab.idx[idx_k], dtype=np.int64).tobytes())
    return h.hexdigest()


def compositional_plant_descriptor(
    plant: Plant,
    *,
    batch_meta: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Build a self-describing JSON generator descriptor if `plant` is a compositional mech plant."""
    sub: Optional[Mapping[str, Any]] = None
    pmeta = getattr(plant, "meta", None)
    if isinstance(pmeta, Mapping):
        if isinstance(pmeta.get("compositional_mech"), Mapping):
            sub = pmeta["compositional_mech"]
        elif (
            "family" in pmeta
            and "n_zones" in pmeta
            and "topology" in pmeta
            and (
                pmeta.get("generator") == COMPOSITIONAL_GENERATOR_ID
                or pmeta.get("plant_name") == plant.name
            )
        ):
            sub = pmeta
    if sub is None and isinstance(batch_meta, Mapping):
        b_cm = batch_meta.get("compositional_mech")
        if isinstance(b_cm, Mapping) and "family" in b_cm and "n_zones" in b_cm and "topology" in b_cm:
            exp_name = str(
                b_cm.get("plant_name")
                or f"comp_{str(b_cm['family']).strip().lower()}_{str(b_cm['topology']).strip().lower()}_{int(b_cm['n_zones'])}z"
            )
            if exp_name == plant.name:
                sub = b_cm
    if sub is None:
        return None

    fam = str(sub["family"]).strip().lower()
    topo = str(sub["topology"]).strip().lower()
    z = int(sub["n_zones"])
    topo_meta = _topology_metadata(z, topo) if (topo in COMPOSITIONAL_MECH_TOPOLOGIES and 2 <= z <= 7) else {}
    edges = sub.get("edges", topo_meta.get("edges", ()))
    can_sig = sub.get("canonical_signature", topo_meta.get("canonical_signature", ()))
    deg_seq = sub.get("degree_sequence", topo_meta.get("degree_sequence", ()))
    raw_cons = sub.get("conservation_spec") or (CONSERVATION_SPECS.get(fam) if fam in CONSERVATION_SPECS else {})
    wiring = sub.get("wiring")
    if not isinstance(wiring, Mapping):
        wiring = {
            "edges": [[int(u), int(v)] for u, v in edges],
            "canonical_signature": [[int(u), int(v)] for u, v in can_sig],
            "degree_sequence": [int(d) for d in deg_seq],
            "canonical_topology": str(sub.get("canonical_topology", topo_meta.get("canonical_topology", topo))),
            "isomorphic_to": sub.get("isomorphic_to", topo_meta.get("isomorphic_to")),
        }
    return {
        "generator": COMPOSITIONAL_GENERATOR_ID,
        "generator_version": str(sub.get("generator_version", COMPOSITIONAL_GENERATOR_VERSION)),
        "plant_name": str(plant.name),
        "family": fam,
        "n_zones": z,
        "topology": topo,
        "wiring": dict(wiring),
        "clock_version": str(sub.get("clock_version", COMPOSITIONAL_CLOCK_VERSION)),
        "conservation_spec": {
            "family": str(raw_cons.get("family", fam)),
            "conserved_quantities": [str(x) for x in raw_cons.get("conserved_quantities", ())],
            "approximations": [str(x) for x in raw_cons.get("approximations", ())],
            "exact_internal_conservation": bool(raw_cons.get("exact_internal_conservation", True)),
        },
        "plant_fingerprint": compositional_plant_fingerprint(plant),
    }


def resolve_compositional_plant_from_descriptor(
    plant_name: str,
    descriptor: Any,
    *,
    verify_fingerprint: bool = True,
) -> Plant:
    """Reconstruct a compositional `Plant` strictly from a frozen pack generator descriptor."""
    if not isinstance(descriptor, Mapping):
        raise ValueError(f"Invalid generator descriptor for plant {plant_name!r}: expected mapping")
    gen = descriptor.get("generator")
    if gen != COMPOSITIONAL_GENERATOR_ID:
        raise ValueError(
            f"Unsupported plant generator {gen!r} for plant {plant_name!r}; expected {COMPOSITIONAL_GENERATOR_ID!r}"
        )
    gen_ver = str(descriptor.get("generator_version", ""))
    if gen_ver not in SUPPORTED_COMPOSITIONAL_GENERATOR_VERSIONS:
        raise ValueError(
            f"Unsupported generator_version {gen_ver!r} for plant {plant_name!r}; "
            f"supported: {SUPPORTED_COMPOSITIONAL_GENERATOR_VERSIONS}"
        )
    fam = descriptor.get("family")
    if not isinstance(fam, str) or fam.strip().lower() not in COMPOSITIONAL_MECH_FAMILIES:
        raise ValueError(
            f"Unsupported compositional family {fam!r} for plant {plant_name!r}; "
            f"expected one of {COMPOSITIONAL_MECH_FAMILIES}"
        )
    topo = descriptor.get("topology")
    if not isinstance(topo, str) or topo.strip().lower() not in COMPOSITIONAL_MECH_TOPOLOGIES:
        raise ValueError(
            f"Unsupported compositional topology {topo!r} for plant {plant_name!r}; "
            f"expected one of {COMPOSITIONAL_MECH_TOPOLOGIES}"
        )
    raw_z = descriptor.get("n_zones")
    if isinstance(raw_z, bool) or not isinstance(raw_z, int) or not (2 <= raw_z <= 7):
        raise ValueError(
            f"Unsupported compositional n_zones {raw_z!r} for plant {plant_name!r}; expected integer in 2..7"
        )
    desc_name = descriptor.get("plant_name")
    if desc_name is not None and str(desc_name) != str(plant_name):
        raise ValueError(
            f"Generator descriptor plant_name {desc_name!r} does not match requested plant {plant_name!r}"
        )
    expected_fp = descriptor.get("plant_fingerprint")
    if not isinstance(expected_fp, str) or len(expected_fp.strip()) != 64:
        raise ValueError(
            f"Missing or malformed SHA-256 plant_fingerprint in generator descriptor for plant {plant_name!r}"
        )

    plant = build_compositional_plant(fam.strip().lower(), raw_z, topo.strip().lower())
    if plant.name != str(plant_name):
        raise ValueError(
            f"Reconstructed compositional plant name {plant.name!r} does not match frozen plant {plant_name!r}"
        )
    wiring = descriptor.get("wiring")
    if isinstance(wiring, Mapping) and "canonical_signature" in wiring:
        exp_sig = [[int(u), int(v)] for u, v in plant.meta["canonical_signature"]]
        got_sig = [[int(u), int(v)] for u, v in wiring["canonical_signature"]]
        if got_sig != exp_sig:
            raise ValueError(
                f"Compositional wiring canonical_signature mismatch for {plant_name!r}: "
                f"descriptor has {got_sig}, reconstructed has {exp_sig}"
            )
    if verify_fingerprint:
        actual_fp = compositional_plant_fingerprint(plant)
        if actual_fp.lower() != expected_fp.strip().lower():
            raise ValueError(
                f"Compositional plant_fingerprint SHA-256 mismatch for {plant_name!r}: "
                f"pack has {expected_fp}, reconstructed plant has {actual_fp}"
            )
    return plant


def compositional_mech_dims(family: str, n_zones: int = 3, topology: str = "line") -> tuple[int, int]:
    """Return static `(ncv_total, nmv)` in O(1) without symbolic compilation."""
    fam = str(family).strip().lower()
    z = int(n_zones)
    if fam not in _BUILDERS:
        raise ValueError(f"Unknown compositional mech family={family!r}; expected one of {COMPOSITIONAL_MECH_FAMILIES}")
    if z < 2 or z > 7:
        raise ValueError(f"n_zones must be in 2..7, got {z}")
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
    preserve_track_limits: bool = False,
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
        preserve_track_limits=bool(preserve_track_limits),
    )
    batch.meta["compositional_mech"] = dict(plant.meta)
    batch.meta["conservation_spec"] = dict(plant.meta["conservation_spec"])
    return batch


__all__ = [
    "COMPOSITIONAL_MECH_FAMILIES",
    "COMPOSITIONAL_MECH_TOPOLOGIES",
    "COMPOSITIONAL_TRAIN_TOPOLOGIES",
    "COMPOSITIONAL_OOD_TOPOLOGIES",
    "COMPOSITIONAL_TRAIN_Z",
    "COMPOSITIONAL_GENERATOR_ID",
    "COMPOSITIONAL_GENERATOR_VERSION",
    "COMPOSITIONAL_CLOCK_VERSION",
    "SUPPORTED_COMPOSITIONAL_GENERATOR_VERSIONS",
    "CONSERVATION_SPECS",
    "canonical_graph_signature",
    "audit_compositional_topology_uniqueness",
    "build_compositional_plant",
    "compositional_plant_fingerprint",
    "compositional_plant_descriptor",
    "resolve_compositional_plant_from_descriptor",
    "compositional_mech_dims",
    "build_compositional_batch",
]
