"""Pure-Hflash Dimensional-Port Compositional Mother-Graph Engine (#584 Pillar 3A).

Strictly pure Hflash (`torch` + `numpy` + stdlib + `hflash.*`, zero `aio` imports).
Compiles typed, conservation-enforced continuous-time ODE process graphs directly into
standard `hflash.engine.solver.Plant`, `ProcessBatch`, and `HflashWorkOrder` objects
compatible with `hflash.core.step.{reset,observe,step}`, `AuthScheduleSpec`,
`ReadbackSpec`, `FaultSpec`, `compile_work_order`, and all 7 `hflash.conform()` gates.

Key capabilities:
  1. Explicit SI dimensional ports (`PortKind`, `DimensionalPort`, `PortConnection`)
     with strict compile-time type & unit validation (`TypeError` / `ValueError`).
  2. Exact extensive conservation-form ODE compilation:
       - Mass balance:    dM_i/dt = sum(F_in) - sum(F_out)
       - Species balance: dS_i/dt = sum(F_in * x_in) - sum(F_out * x_i) + R_i
       - Energy balance:  dE_i/dt = sum(F_in * Cp * (T_in - T_ref)) - sum(F_out * Cp * (T_i - T_ref)) + Q_i
       - Nonlinear shared utility supply bottleneck: F_util_avail = F_cap(t) split
         across competing consumers with hydraulic pressure drop P_hdr(G_tot).
       - Conserving multi-stage material+thermal recycle pipe with transport delay
         and recycle ratio r in [0.1, 0.5].
  3. Consistent operating-point steady-state initialization at t=0 (Newton-polished
     exact equilibrium with zero artificial initial conservation residual).
  4. Single physical-time `UnifiedEventClock` coordinating setpoint steps, utility
     supply dips, feed disturbances, `FaultSpec`, `AuthScheduleSpec`, and `ReadbackSpec`.
  5. Generalization split strictly isolated from training & frozen 8-track packs:
       - `TRAIN_MOTHER_TOPOLOGIES`:  ("series_train", "parallel_header", "split_merge_train")
       - `UNSEEN_MOTHER_TOPOLOGIES`: ("recycle_header_branch",)
       - `HELDOUT_MOTHER_FAMILIES`:  ("extractive_recycle_utility",)  [`split="heldout_mother"`]
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.types import (
    BIG,
    DMAX,
    FAULT_KINDS,
    NSEG,
    FaultSpec,
    ProcessBatch,
    flatten_fields,
    view_fields,
)
from hflash.engine.expr import clamp, exp, maximum, sqrt, step
from hflash.engine.solver import Mech, Plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    READBACK_MODE_DELAYED,
    READBACK_MODE_TO_ID,
    AuthScheduleSpec,
    ReadbackMode,
    ReadbackSpec,
)
from hflash.work_order import (
    HflashWorkOrder,
    WorkOrderRecipe,
    build_auth_schedule_from_seconds,
    compile_work_order,
)

INF = float("inf")
CP_DEFAULT_KJ_KG_K: float = 4.0
T_REF_K: float = 300.0
T_AMB_K: float = 298.15

TRAIN_MOTHER_TOPOLOGIES: tuple[str, ...] = (
    "series_train",
    "parallel_header",
    "split_merge_train",
)
UNSEEN_MOTHER_TOPOLOGIES: tuple[str, ...] = ("recycle_header_branch",)
HELDOUT_MOTHER_FAMILIES: tuple[str, ...] = ("extractive_recycle_utility",)
ALL_MOTHER_GRAPHS: tuple[str, ...] = (
    TRAIN_MOTHER_TOPOLOGIES + UNSEEN_MOTHER_TOPOLOGIES + HELDOUT_MOTHER_FAMILIES
)


# ---------------------------------------------------------------------------
# 1. Dimensional Port Schema & Typed Connection Validation
# ---------------------------------------------------------------------------
class PortKind(str, Enum):
    """Canonical SI physical dimension tags for process-graph ports."""

    FLOW_KG_S = "FLOW_KG_S"
    TEMP_K = "TEMP_K"
    PRESSURE_BAR = "PRESSURE_BAR"
    COMPOSITION_FRAC = "COMPOSITION_FRAC"
    INVENTORY_KG = "INVENTORY_KG"
    DUTY_KW = "DUTY_KW"

    @property
    def si_unit(self) -> str:
        return PORT_KIND_UNITS[self]

    @property
    def physical_bounds(self) -> tuple[float, float]:
        return PORT_KIND_BOUNDS[self]


PORT_KIND_UNITS: dict[PortKind, str] = {
    PortKind.FLOW_KG_S: "kg/s",
    PortKind.TEMP_K: "K",
    PortKind.PRESSURE_BAR: "bar",
    PortKind.COMPOSITION_FRAC: "mol/mol",
    PortKind.INVENTORY_KG: "kg",
    PortKind.DUTY_KW: "kW",
}

PORT_KIND_BOUNDS: dict[PortKind, tuple[float, float]] = {
    PortKind.FLOW_KG_S: (0.0, 1e5),
    PortKind.TEMP_K: (150.0, 1500.0),
    PortKind.PRESSURE_BAR: (0.0, 500.0),
    PortKind.COMPOSITION_FRAC: (0.0, 1.0),
    PortKind.INVENTORY_KG: (0.0, 1e7),
    PortKind.DUTY_KW: (-1e6, 1e6),
}


@dataclass(frozen=True)
class DimensionalPort:
    """Typed SI physical port belonging to a process unit."""

    unit_id: str
    port_name: str
    kind: PortKind
    direction: Literal["in", "out"]
    si_unit: Optional[str] = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    nominal: Optional[float] = None
    stream_group: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.unit_id).strip():
            raise ValueError("DimensionalPort.unit_id must be non-empty")
        if not str(self.port_name).strip():
            raise ValueError("DimensionalPort.port_name must be non-empty")
        if not isinstance(self.kind, PortKind):
            try:
                object.__setattr__(self, "kind", PortKind(str(self.kind)))
            except ValueError as exc:
                raise TypeError(f"Invalid PortKind={self.kind!r}; expected one of {[k.value for k in PortKind]}") from exc
        if self.direction not in ("in", "out"):
            raise ValueError(f"DimensionalPort.direction must be 'in' or 'out', got {self.direction!r}")
        expected_unit = PORT_KIND_UNITS[self.kind]
        if self.si_unit is None:
            object.__setattr__(self, "si_unit", expected_unit)
        elif str(self.si_unit) != expected_unit:
            raise TypeError(
                f"DimensionalPort {self.unit_id}.{self.port_name}: SI unit {self.si_unit!r} "
                f"incompatible with kind {self.kind.value} (expected {expected_unit!r})"
            )
        p_lo, p_hi = PORT_KIND_BOUNDS[self.kind]
        lo_v = p_lo if self.lo is None else float(self.lo)
        hi_v = p_hi if self.hi is None else float(self.hi)
        if not (math.isfinite(lo_v) and math.isfinite(hi_v)) or lo_v > hi_v:
            raise ValueError(f"Invalid bounds [{lo_v}, {hi_v}] for port {self.unit_id}.{self.port_name}")
        if self.kind == PortKind.COMPOSITION_FRAC and (lo_v < 0.0 - 1e-12 or hi_v > 1.0 + 1e-12):
            raise ValueError(
                f"COMPOSITION_FRAC port {self.unit_id}.{self.port_name} bounds [{lo_v}, {hi_v}] must lie in [0, 1]"
            )
        if self.nominal is not None:
            nom_v = float(self.nominal)
            if not math.isfinite(nom_v) or nom_v < lo_v - 1e-9 or nom_v > hi_v + 1e-9:
                raise ValueError(
                    f"Nominal {nom_v} outside bounds [{lo_v}, {hi_v}] for port {self.unit_id}.{self.port_name}"
                )
        object.__setattr__(self, "lo", lo_v)
        object.__setattr__(self, "hi", hi_v)

    @property
    def qualified_name(self) -> str:
        return f"{self.unit_id}.{self.port_name}"


def validate_port_connection(src: DimensionalPort, dst: DimensionalPort) -> None:
    """Strictly validate dimensional, SI-unit, and direction compatibility between two ports."""
    if not isinstance(src, DimensionalPort) or not isinstance(dst, DimensionalPort):
        raise TypeError("validate_port_connection expects DimensionalPort instances")
    if src.kind != dst.kind:
        raise TypeError(
            f"Incompatible port dimensions: {src.qualified_name} ({src.kind.value}, {src.si_unit}) "
            f"-> {dst.qualified_name} ({dst.kind.value}, {dst.si_unit})"
        )
    if src.si_unit != dst.si_unit:
        raise TypeError(
            f"Incompatible SI units: {src.qualified_name} ({src.si_unit}) -> {dst.qualified_name} ({dst.si_unit})"
        )
    if src.direction != "out":
        raise ValueError(f"Source port {src.qualified_name} must have direction='out', got {src.direction!r}")
    if dst.direction != "in":
        raise ValueError(f"Destination port {dst.qualified_name} must have direction='in', got {dst.direction!r}")


@dataclass(frozen=True)
class PortConnection:
    """Directed typed connection between two unit ports."""

    src_unit: str
    src_port: str
    dst_unit: str
    dst_port: str
    kind: PortKind
    split_frac: float = 1.0
    is_recycle: bool = False
    recycle_ratio: float = 0.0
    transport_delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, PortKind):
            object.__setattr__(self, "kind", PortKind(str(self.kind)))
        sf = float(self.split_frac)
        if not math.isfinite(sf) or sf <= 0.0 or sf > 1.0 + 1e-9:
            raise ValueError(f"split_frac must be in (0, 1], got {self.split_frac!r}")
        rr = float(self.recycle_ratio)
        td = float(self.transport_delay_s)
        if not math.isfinite(rr) or not math.isfinite(td) or td < 0.0:
            raise ValueError(f"Invalid recycle_ratio={rr!r} or transport_delay_s={td!r}")
        if self.is_recycle and not (0.1 - 1e-9 <= rr <= 0.5 + 1e-9):
            raise ValueError(f"Recycle connection requires recycle_ratio in [0.1, 0.5], got {rr!r}")


# ---------------------------------------------------------------------------
# 2. Modular Process Unit & Mother-Graph Specifications
# ---------------------------------------------------------------------------
UnitKind = Literal[
    "cstr_vessel",
    "utility_header",
    "recycle_pipe",
    "absorber_stage",
    "stripper_reboiler",
]


@dataclass(frozen=True)
class MotherUnitSpec:
    """Declarative specification of one conservation-enforced process unit."""

    unit_id: str
    unit_kind: UnitKind
    ports: tuple[DimensionalPort, ...]
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.unit_id).strip():
            raise ValueError("MotherUnitSpec.unit_id must be non-empty")
        seen: set[str] = set()
        for p in self.ports:
            if p.unit_id != self.unit_id:
                raise ValueError(f"Port {p.qualified_name} does not belong to unit {self.unit_id!r}")
            if p.port_name in seen:
                raise ValueError(f"Duplicate port {p.port_name!r} on unit {self.unit_id!r}")
            seen.add(p.port_name)

    def port(self, port_name: str) -> DimensionalPort:
        for p in self.ports:
            if p.port_name == port_name:
                return p
        raise KeyError(f"Unit {self.unit_id!r} has no port {port_name!r}")


def _vessel_ports(unit_id: str, *, include_recycle_in: bool = False, include_util: bool = True) -> tuple[DimensionalPort, ...]:
    ports: list[DimensionalPort] = [
        DimensionalPort(unit_id, "in_flow", PortKind.FLOW_KG_S, "in", lo=0.0, hi=50.0, nominal=4.0, stream_group="feed"),
        DimensionalPort(unit_id, "in_temp", PortKind.TEMP_K, "in", lo=270.0, hi=500.0, nominal=330.0, stream_group="feed"),
        DimensionalPort(unit_id, "in_comp", PortKind.COMPOSITION_FRAC, "in", lo=0.0, hi=1.0, nominal=0.60, stream_group="feed"),
        DimensionalPort(unit_id, "out_flow", PortKind.FLOW_KG_S, "out", lo=0.0, hi=50.0, nominal=4.0, stream_group="prod"),
        DimensionalPort(unit_id, "out_temp", PortKind.TEMP_K, "out", lo=270.0, hi=500.0, nominal=350.0, stream_group="prod"),
        DimensionalPort(unit_id, "out_comp", PortKind.COMPOSITION_FRAC, "out", lo=0.0, hi=1.0, nominal=0.45, stream_group="prod"),
        DimensionalPort(unit_id, "inventory", PortKind.INVENTORY_KG, "out", lo=20.0, hi=1200.0, nominal=260.0),
        DimensionalPort(unit_id, "pressure", PortKind.PRESSURE_BAR, "out", lo=0.5, hi=12.0, nominal=4.0),
    ]
    if include_recycle_in:
        ports.extend(
            [
                DimensionalPort(unit_id, "rec_flow", PortKind.FLOW_KG_S, "in", lo=0.0, hi=25.0, nominal=1.2, stream_group="recycle"),
                DimensionalPort(unit_id, "rec_temp", PortKind.TEMP_K, "in", lo=270.0, hi=500.0, nominal=350.0, stream_group="recycle"),
                DimensionalPort(unit_id, "rec_comp", PortKind.COMPOSITION_FRAC, "in", lo=0.0, hi=1.0, nominal=0.40, stream_group="recycle"),
            ]
        )
    if include_util:
        ports.extend(
            [
                DimensionalPort(unit_id, "util_duty", PortKind.DUTY_KW, "in", lo=-2000.0, hi=2000.0, nominal=180.0),
                DimensionalPort(unit_id, "util_pressure", PortKind.PRESSURE_BAR, "in", lo=0.5, hi=15.0, nominal=4.5),
            ]
        )
    return tuple(ports)


def _utility_header_ports(unit_id: str, consumers: Sequence[str]) -> tuple[DimensionalPort, ...]:
    ports: list[DimensionalPort] = [
        DimensionalPort(unit_id, "header_pressure", PortKind.PRESSURE_BAR, "out", lo=0.5, hi=15.0, nominal=4.5),
        DimensionalPort(unit_id, "total_flow", PortKind.FLOW_KG_S, "out", lo=0.0, hi=50.0, nominal=2.0),
    ]
    for cname in consumers:
        ports.append(DimensionalPort(unit_id, f"duty_{cname}", PortKind.DUTY_KW, "out", lo=-2000.0, hi=2000.0, nominal=180.0))
        ports.append(DimensionalPort(unit_id, f"flow_{cname}", PortKind.FLOW_KG_S, "out", lo=0.0, hi=25.0, nominal=1.0))
    return tuple(ports)


def _recycle_pipe_ports(unit_id: str) -> tuple[DimensionalPort, ...]:
    return (
        DimensionalPort(unit_id, "in_flow", PortKind.FLOW_KG_S, "in", lo=0.0, hi=25.0, nominal=1.2, stream_group="in"),
        DimensionalPort(unit_id, "in_temp", PortKind.TEMP_K, "in", lo=270.0, hi=500.0, nominal=355.0, stream_group="in"),
        DimensionalPort(unit_id, "in_comp", PortKind.COMPOSITION_FRAC, "in", lo=0.0, hi=1.0, nominal=0.40, stream_group="in"),
        DimensionalPort(unit_id, "out_flow", PortKind.FLOW_KG_S, "out", lo=0.0, hi=25.0, nominal=1.2, stream_group="out"),
        DimensionalPort(unit_id, "out_temp", PortKind.TEMP_K, "out", lo=270.0, hi=500.0, nominal=355.0, stream_group="out"),
        DimensionalPort(unit_id, "out_comp", PortKind.COMPOSITION_FRAC, "out", lo=0.0, hi=1.0, nominal=0.40, stream_group="out"),
    )


def _stream_connections(
    src_unit: str,
    dst_unit: str,
    *,
    src_prefix: str = "out",
    dst_prefix: str = "in",
    split_frac: float = 1.0,
    is_recycle: bool = False,
    recycle_ratio: float = 0.0,
    transport_delay_s: float = 0.0,
) -> tuple[PortConnection, ...]:
    return (
        PortConnection(
            src_unit, f"{src_prefix}_flow", dst_unit, f"{dst_prefix}_flow", PortKind.FLOW_KG_S,
            split_frac=split_frac, is_recycle=is_recycle, recycle_ratio=recycle_ratio, transport_delay_s=transport_delay_s,
        ),
        PortConnection(
            src_unit, f"{src_prefix}_temp", dst_unit, f"{dst_prefix}_temp", PortKind.TEMP_K,
            split_frac=split_frac, is_recycle=is_recycle, recycle_ratio=recycle_ratio, transport_delay_s=transport_delay_s,
        ),
        PortConnection(
            src_unit, f"{src_prefix}_comp", dst_unit, f"{dst_prefix}_comp", PortKind.COMPOSITION_FRAC,
            split_frac=split_frac, is_recycle=is_recycle, recycle_ratio=recycle_ratio, transport_delay_s=transport_delay_s,
        ),
    )


@dataclass(frozen=True)
class MotherGraphSpec:
    """Validated dimensional-port compositional process graph specification."""

    name: str
    mother_family: str
    topology: str
    split: Literal["train", "unseen_topology", "heldout_mother"]
    units: tuple[MotherUnitSpec, ...]
    connections: tuple[PortConnection, ...]
    dt_s: float = 10.0
    substeps: int = 4
    cp_kj_kg_k: float = CP_DEFAULT_KJ_KG_K
    t_ref_k: float = T_REF_K
    recycle_ratio: float = 0.0
    recycle_delay_s: float = 0.0
    utility_cap_kg_s: float = 3.2
    inner_ti_s: float = 35.0
    description: str = ""

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("MotherGraphSpec.name must be non-empty")
        if self.dt_s <= 0.0 or not math.isfinite(self.dt_s):
            raise ValueError(f"dt_s must be finite > 0, got {self.dt_s!r}")
        if int(self.substeps) < 1:
            raise ValueError(f"substeps must be >= 1, got {self.substeps!r}")
        if self.cp_kj_kg_k <= 0.0 or not math.isfinite(self.cp_kj_kg_k):
            raise ValueError(f"cp_kj_kg_k must be > 0, got {self.cp_kj_kg_k!r}")

        unit_map: dict[str, MotherUnitSpec] = {}
        for u in self.units:
            if u.unit_id in unit_map:
                raise ValueError(f"Duplicate unit_id={u.unit_id!r} in MotherGraphSpec {self.name!r}")
            unit_map[u.unit_id] = u

        # Validate every typed dimensional port connection at graph-construction time!
        for conn in self.connections:
            if conn.src_unit not in unit_map:
                raise ValueError(f"Connection source unit {conn.src_unit!r} not found in graph {self.name!r}")
            if conn.dst_unit not in unit_map:
                raise ValueError(f"Connection destination unit {conn.dst_unit!r} not found in graph {self.name!r}")
            try:
                sp = unit_map[conn.src_unit].port(conn.src_port)
            except KeyError as exc:
                raise ValueError(
                    f"Connection source port {conn.src_unit}.{conn.src_port} not found in graph {self.name!r}"
                ) from exc
            try:
                dp = unit_map[conn.dst_unit].port(conn.dst_port)
            except KeyError as exc:
                raise ValueError(
                    f"Connection destination port {conn.dst_unit}.{conn.dst_port} not found in graph {self.name!r}"
                ) from exc
            validate_port_connection(sp, dp)
            if sp.kind != conn.kind:
                raise TypeError(
                    f"Connection declared kind {conn.kind.value} disagrees with port kind {sp.kind.value}"
                )

        has_rec = self.has_recycle_loop
        if has_rec and not (0.1 - 1e-9 <= float(self.recycle_ratio) <= 0.5 + 1e-9):
            raise ValueError(
                f"Graph {self.name!r} has a recycle loop; recycle_ratio must be in [0.1, 0.5], got {self.recycle_ratio!r}"
            )
        if self.split == "train" and has_rec:
            raise ValueError(
                f"Training topology {self.name!r} must NOT contain a recycle loop (reserved for unseen/heldout splits)"
            )

    @property
    def unit_map(self) -> dict[str, MotherUnitSpec]:
        return {u.unit_id: u for u in self.units}

    @property
    def has_recycle_loop(self) -> bool:
        return any(c.is_recycle for c in self.connections) or any(u.unit_kind == "recycle_pipe" for u in self.units)

    @property
    def has_shared_utility_bottleneck(self) -> bool:
        return any(u.unit_kind == "utility_header" for u in self.units)

    def directed_material_edges(self) -> tuple[tuple[str, str, bool], ...]:
        """Unique directed material-flow edges `(src_unit, dst_unit, is_recycle)`."""
        edges = sorted(
            {
                (c.src_unit, c.dst_unit, bool(c.is_recycle))
                for c in self.connections
                if c.kind == PortKind.FLOW_KG_S
            }
        )
        return tuple(edges)

    def topology_signature(self) -> str:
        """Canonical order-invariant SHA-256 signature of units, typed port edges, and recycle flags.

        Invariant under reordering `connections` or permuting `units` list order; distinct for
        structurally distinct port wirings, unit kinds, or recycle loops.
        """
        payload = {
            "units": sorted((u.unit_id, u.unit_kind) for u in self.units),
            "edges": sorted(
                (c.src_unit, c.src_port, c.dst_unit, c.dst_port, c.kind.value, bool(c.is_recycle))
                for c in self.connections
            ),
            "has_recycle_loop": self.has_recycle_loop,
            "has_shared_utility_bottleneck": self.has_shared_utility_bottleneck,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# 3. Unified Physical-Time Event Clock
# ---------------------------------------------------------------------------
EventKind = Literal[
    "setpoint_step",
    "utility_dip",
    "feed_disturbance",
    "fault",
    "auth_revoke",
    "local_manual",
]


@dataclass(frozen=True)
class MotherEvent:
    """One scheduled physical-time event on the unified mother-graph clock."""

    kind: EventKind
    t_start_s: float
    dur_s: float = 0.0
    target: Union[int, str, Sequence[Union[int, str]], None] = None
    magnitude: float = 0.0
    ramp_s: float = 0.0
    fault_kind: Optional[str] = None
    flagged: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.t_start_s)) or float(self.t_start_s) < 0.0:
            raise ValueError(f"MotherEvent.t_start_s must be >= 0, got {self.t_start_s!r}")
        if not math.isfinite(float(self.dur_s)) or float(self.dur_s) < 0.0:
            raise ValueError(f"MotherEvent.dur_s must be >= 0, got {self.dur_s!r}")
        if not math.isfinite(float(self.magnitude)):
            raise ValueError(f"MotherEvent.magnitude must be finite, got {self.magnitude!r}")
        if not math.isfinite(float(self.ramp_s)) or float(self.ramp_s) < 0.0:
            raise ValueError(f"MotherEvent.ramp_s must be >= 0, got {self.ramp_s!r}")
        if self.kind == "fault":
            if self.fault_kind not in FAULT_KINDS:
                raise ValueError(f"Invalid fault_kind={self.fault_kind!r}; expected one of {FAULT_KINDS}")


@dataclass(frozen=True)
class UnifiedEventClock:
    """Single physical-time event clock coordinating process disturbances, faults, auth, and readback."""

    dt_s: float = 10.0
    events: tuple[MotherEvent, ...] = ()
    readback_modes: Mapping[Union[int, str], ReadbackMode] = field(default_factory=dict)
    readback_delay_s: Mapping[Union[int, str], float] = field(default_factory=dict)
    readback_stale_period_s: Mapping[Union[int, str], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.dt_s)) or float(self.dt_s) <= 0.0:
            raise ValueError(f"UnifiedEventClock.dt_s must be > 0, got {self.dt_s!r}")
        for m in self.readback_modes.values():
            if m not in READBACK_MODE_TO_ID:
                raise ValueError(f"Unsupported readback mode {m!r}")

    def seconds_to_tick(self, t_s: float) -> int:
        return max(0, int(round(float(t_s) / float(self.dt_s))))

    def duration_to_ticks(self, dur_s: float) -> int:
        if float(dur_s) <= 0.0:
            return 0
        return max(1, int(round(float(dur_s) / float(self.dt_s))))

    def compile_timeline(self) -> list[dict[str, Any]]:
        """Compile all scheduled events onto the single integer tick clock."""
        out: list[dict[str, Any]] = []
        for ev in self.events:
            out.append(
                {
                    "kind": ev.kind,
                    "t_start_s": float(ev.t_start_s),
                    "dur_s": float(ev.dur_s),
                    "k0": self.seconds_to_tick(ev.t_start_s),
                    "dur_ticks": self.duration_to_ticks(ev.dur_s),
                    "ramp_ticks": self.duration_to_ticks(ev.ramp_s),
                    "target": ev.target,
                    "magnitude": float(ev.magnitude),
                    "fault_kind": ev.fault_kind,
                    "flagged": bool(ev.flagged),
                }
            )
        out.sort(key=lambda d: (d["k0"], d["kind"]))
        return out


# ---------------------------------------------------------------------------
# 4. Canonical Graph Builders (Train / Unseen Topology / Heldout Mother)
# ---------------------------------------------------------------------------
def build_mother_graph_spec(
    name: str,
    *,
    dt_s: float = 10.0,
    substeps: int = 4,
    recycle_ratio: Optional[float] = None,
    recycle_delay_s: float = 30.0,
    utility_cap_kg_s: float = 3.2,
    inner_ti_s: float = 35.0,
) -> MotherGraphSpec:
    """Build one of the canonical dimensional-port MotherGraphSpec topologies/families."""
    key = str(name).strip().lower()
    if key == "series_train":
        units = (
            MotherUnitSpec("U0", "cstr_vessel", _vessel_ports("U0", include_recycle_in=False, include_util=False),
                           params=dict(M_nom=240.0, k_rxn=0.0008, dH_rxn=-45.0, P_base=1.8, k_head=2.2, Cv=4.44, ua_amb=0.18,
                                       external_feed="primary", out_valve_mv=("u_out_U0", 0.18, 0.92, 0.08, 0.52, 0.08),
                                       x_guess=0.68, T_guess=326.0)),
            MotherUnitSpec("U1", "cstr_vessel", _vessel_ports("U1", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=260.0, k_rxn=0.0012, dH_rxn=-50.0, P_base=1.6, k_head=2.2, Cv=4.60, ua_amb=0.20,
                                       external_feed=False, valve_nom=0.52, x_guess=0.58, T_guess=342.0)),
            MotherUnitSpec("U2", "cstr_vessel", _vessel_ports("U2", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=280.0, k_rxn=0.0015, dH_rxn=-55.0, P_base=1.5, k_head=2.2, Cv=4.68, ua_amb=0.22,
                                       external_feed=False, valve_nom=0.52, x_guess=0.48, T_guess=358.0)),
            MotherUnitSpec("UTIL", "utility_header", _utility_header_ports("UTIL", ("U1", "U2")),
                           params=dict(F_cap_nom=float(utility_cap_kg_s), P_src=6.5, P_ret=1.5, lambda_kj_kg=220.0,
                                       cv_list=(1.05, 1.05), mv_names=("u_util_0", "u_util_1"),
                                       mv_bounds=((0.12, 0.92, 0.08, 0.50), (0.12, 0.92, 0.08, 0.50)))),
        )
        conns = (
            *_stream_connections("U0", "U1"),
            *_stream_connections("U1", "U2"),
            PortConnection("UTIL", "duty_U1", "U1", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U1", "util_pressure", PortKind.PRESSURE_BAR),
            PortConnection("UTIL", "duty_U2", "U2", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U2", "util_pressure", PortKind.PRESSURE_BAR),
        )
        return MotherGraphSpec(
            name="mother_series_train",
            mother_family="modular_rxn_thermal",
            topology="series_train",
            split="train",
            units=units,
            connections=conns,
            dt_s=dt_s,
            substeps=substeps,
            recycle_ratio=0.0,
            recycle_delay_s=0.0,
            utility_cap_kg_s=utility_cap_kg_s,
            inner_ti_s=inner_ti_s,
            description="3-vessel series reaction-thermal train with shared utility supply header (no recycle).",
        )

    if key == "parallel_header":
        units = (
            MotherUnitSpec("U0", "cstr_vessel", _vessel_ports("U0", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=240.0, k_rxn=0.0011, dH_rxn=-45.0, P_base=1.6, k_head=2.2, Cv=1.35, ua_amb=0.18,
                                       external_feed="primary", valve_nom=0.90, x_guess=0.60, T_guess=348.0)),
            MotherUnitSpec("U1", "cstr_vessel", _vessel_ports("U1", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=260.0, k_rxn=0.0014, dH_rxn=-50.0, P_base=1.6, k_head=2.2, Cv=1.35, ua_amb=0.20,
                                       external_feed="primary", valve_nom=0.90, x_guess=0.56, T_guess=350.0)),
            MotherUnitSpec("UTIL", "utility_header", _utility_header_ports("UTIL", ("U0", "U1")),
                           params=dict(F_cap_nom=float(utility_cap_kg_s), P_src=6.5, P_ret=1.5, lambda_kj_kg=220.0,
                                       cv_list=(1.05, 1.05), mv_names=("u_util_0", "u_util_1"),
                                       mv_bounds=((0.12, 0.92, 0.08, 0.50), (0.12, 0.92, 0.08, 0.50)))),
        )
        conns = (
            PortConnection("UTIL", "duty_U0", "U0", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U0", "util_pressure", PortKind.PRESSURE_BAR),
            PortConnection("UTIL", "duty_U1", "U1", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U1", "util_pressure", PortKind.PRESSURE_BAR),
        )
        return MotherGraphSpec(
            name="mother_parallel_header",
            mother_family="modular_rxn_thermal",
            topology="parallel_header",
            split="train",
            units=units,
            connections=conns,
            dt_s=dt_s,
            substeps=substeps,
            recycle_ratio=0.0,
            recycle_delay_s=0.0,
            utility_cap_kg_s=utility_cap_kg_s,
            inner_ti_s=inner_ti_s,
            description="2 parallel vessels fed from split feed header competing on shared utility supply header (no recycle).",
        )

    if key == "split_merge_train":
        units = (
            MotherUnitSpec("U0", "cstr_vessel", _vessel_ports("U0", include_recycle_in=False, include_util=False),
                           params=dict(M_nom=220.0, k_rxn=0.0006, dH_rxn=-35.0, P_base=1.7, k_head=2.2, Cv=2.40, ua_amb=0.16,
                                       external_feed="primary", valve_nom=0.96, split_mv=("u_split", 0.25, 0.75, 0.06, 0.55),
                                       x_guess=0.69, T_guess=326.0)),
            MotherUnitSpec("U1", "cstr_vessel", _vessel_ports("U1", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=240.0, k_rxn=0.0014, dH_rxn=-50.0, P_base=1.6, k_head=2.2, Cv=1.40, ua_amb=0.18,
                                       external_feed=False, valve_nom=0.94, x_guess=0.57, T_guess=348.0)),
            MotherUnitSpec("U2", "cstr_vessel", _vessel_ports("U2", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=210.0, k_rxn=0.0010, dH_rxn=-40.0, P_base=1.6, k_head=2.2, Cv=1.30, ua_amb=0.18,
                                       external_feed=False, valve_nom=0.88, x_guess=0.61, T_guess=350.0)),
            MotherUnitSpec("U3", "cstr_vessel", _vessel_ports("U3", include_recycle_in=False, include_util=False),
                           params=dict(M_nom=260.0, k_rxn=0.0005, dH_rxn=-30.0, P_base=1.5, k_head=2.2, Cv=2.45, ua_amb=0.20,
                                       external_feed=False, valve_nom=0.98, x_guess=0.55, T_guess=349.0)),
            MotherUnitSpec("UTIL", "utility_header", _utility_header_ports("UTIL", ("U1", "U2")),
                           params=dict(F_cap_nom=float(utility_cap_kg_s), P_src=6.5, P_ret=1.5, lambda_kj_kg=220.0,
                                       cv_list=(1.05, 1.05), mv_names=("u_util_0", "u_util_1"),
                                       mv_bounds=((0.12, 0.92, 0.08, 0.50), (0.12, 0.92, 0.08, 0.50)))),
        )
        conns = (
            *_stream_connections("U0", "U1", split_frac=0.55),
            *_stream_connections("U0", "U2", split_frac=0.45),
            *_stream_connections("U1", "U3"),
            *_stream_connections("U2", "U3"),
            PortConnection("UTIL", "duty_U1", "U1", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U1", "util_pressure", PortKind.PRESSURE_BAR),
            PortConnection("UTIL", "duty_U2", "U2", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U2", "util_pressure", PortKind.PRESSURE_BAR),
        )
        return MotherGraphSpec(
            name="mother_split_merge_train",
            mother_family="modular_rxn_thermal",
            topology="split_merge_train",
            split="train",
            units=units,
            connections=conns,
            dt_s=dt_s,
            substeps=substeps,
            recycle_ratio=0.0,
            recycle_delay_s=0.0,
            utility_cap_kg_s=utility_cap_kg_s,
            inner_ti_s=inner_ti_s,
            description="Diamond split-merge reaction-thermal DAG with shared utility supply header (no recycle).",
        )

    if key == "recycle_header_branch":
        r_val = 0.30 if recycle_ratio is None else float(recycle_ratio)
        if not (0.1 - 1e-9 <= r_val <= 0.5 + 1e-9):
            raise ValueError(f"recycle_ratio must be in [0.1, 0.5], got {r_val!r}")
        f0_nom = 4.0 / (1.0 - 0.65 * r_val)
        cv_u0 = f0_nom / (0.92 * math.sqrt(2.9))
        cv_u1 = (0.65 * f0_nom) / (0.55 * math.sqrt(2.8))
        cv_u2 = (0.35 * f0_nom) / (0.85 * math.sqrt(2.8))
        f_rec_nom = r_val * (0.65 * 4.0 / max(1.0 - 0.65 * r_val, 0.4))
        units = (
            MotherUnitSpec("U0", "cstr_vessel", _vessel_ports("U0", include_recycle_in=True, include_util=False),
                           params=dict(M_nom=260.0, k_rxn=0.0007, dH_rxn=-40.0, P_base=1.7, k_head=2.2, Cv=cv_u0, ua_amb=0.18,
                                       external_feed="primary", valve_nom=0.92, x_guess=0.64, T_guess=333.0)),
            MotherUnitSpec("U1", "cstr_vessel", _vessel_ports("U1", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=250.0, k_rxn=0.0014, dH_rxn=-55.0, P_base=1.6, k_head=2.2, Cv=cv_u1, ua_amb=0.20,
                                       external_feed=False, out_valve_mv=("u_u1", 0.20, 0.92, 0.08, 0.55, 0.10),
                                       x_guess=0.54, T_guess=351.0)),
            MotherUnitSpec("U2", "cstr_vessel", _vessel_ports("U2", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=220.0, k_rxn=0.0011, dH_rxn=-45.0, P_base=1.6, k_head=2.2, Cv=cv_u2, ua_amb=0.18,
                                       external_feed=False, valve_nom=0.85, x_guess=0.54, T_guess=358.0)),
            MotherUnitSpec("REC", "recycle_pipe", _recycle_pipe_ports("REC"),
                           params=dict(recycle_ratio=r_val, transport_delay_s=float(recycle_delay_s), n_cells=2,
                                       F_rec_nom=f_rec_nom, x_guess=0.54, T_guess=351.0)),
            MotherUnitSpec("UTIL", "utility_header", _utility_header_ports("UTIL", ("U1", "U2")),
                           params=dict(F_cap_nom=float(utility_cap_kg_s), P_src=6.5, P_ret=1.5, lambda_kj_kg=225.0,
                                       cv_list=(1.10, 1.05), mv_names=("u_util_0", "u_util_1"),
                                       mv_bounds=((0.12, 0.92, 0.08, 0.50), (0.12, 0.92, 0.08, 0.50)))),
        )
        conns = (
            *_stream_connections("U0", "U1", split_frac=0.65),
            *_stream_connections("U0", "U2", split_frac=0.35),
            *_stream_connections("U1", "REC", split_frac=r_val, is_recycle=True, recycle_ratio=r_val, transport_delay_s=float(recycle_delay_s)),
            *_stream_connections("REC", "U0", dst_prefix="rec", split_frac=1.0, is_recycle=True, recycle_ratio=r_val, transport_delay_s=float(recycle_delay_s)),
            PortConnection("UTIL", "duty_U1", "U1", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U1", "util_pressure", PortKind.PRESSURE_BAR),
            PortConnection("UTIL", "duty_U2", "U2", "util_duty", PortKind.DUTY_KW),
            PortConnection("UTIL", "header_pressure", "U2", "util_pressure", PortKind.PRESSURE_BAR),
        )
        return MotherGraphSpec(
            name="mother_recycle_header_branch",
            mother_family="modular_rxn_thermal",
            topology="recycle_header_branch",
            split="unseen_topology",
            units=units,
            connections=conns,
            dt_s=dt_s,
            substeps=substeps,
            recycle_ratio=r_val,
            recycle_delay_s=float(recycle_delay_s),
            utility_cap_kg_s=utility_cap_kg_s,
            inner_ti_s=inner_ti_s,
            description="Unseen process topology combining physical material+thermal recycle loop, shared utility bottleneck header, and asymmetric branch.",
        )

    if key == "extractive_recycle_utility":
        r_val = 0.36 if recycle_ratio is None else float(recycle_ratio)
        if not (0.1 - 1e-9 <= r_val <= 0.5 + 1e-9):
            raise ValueError(f"recycle_ratio must be in [0.1, 0.5], got {r_val!r}")
        f_circ = (3.2 + 0.35) / max(1.0 - r_val, 0.35)
        cv_abs = f_circ / (0.55 * math.sqrt(3.2))
        cv_str = (3.2 / max(1.0 - r_val, 0.35)) / (0.90 * math.sqrt(2.8))
        cv_pre = 1.8 / (0.90 * math.sqrt(2.5))
        f_rec_nom = r_val * 3.2 / max(1.0 - r_val, 0.4)
        units = (
            MotherUnitSpec("ABS", "absorber_stage", _vessel_ports("ABS", include_recycle_in=True, include_util=False),
                           params=dict(M_nom=300.0, k_abs=0.0022, k_side=0.0005, dH_abs=-75.0, dH_side=-95.0,
                                       P_base=1.8, k_head=2.4, Cv=cv_abs, ua_cool=3.2, T_cool=305.0,
                                       external_feed="primary", feed_mv_name="F_mkup_sp", feed_state_name="F_mkup",
                                       feed_bounds=(1.6, 5.4, 0.22, 3.2, 6.8), T_ext_fixed=315.0, x_ext_fixed=0.02,
                                       out_valve_mv=("u_rich", 0.20, 0.92, 0.08, 0.55, 0.10),
                                       x_guess=0.26, T_guess=330.0)),
            MotherUnitSpec("STR", "stripper_reboiler", _vessel_ports("STR", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=280.0, k_strip=0.0032, dH_vap=85.0, P_base=1.6, k_head=2.2, Cv=cv_str, ua_amb=0.25,
                                       external_feed=False, valve_nom=0.90, x_guess=0.14, T_guess=368.0)),
            MotherUnitSpec("PRE", "cstr_vessel", _vessel_ports("PRE", include_recycle_in=False, include_util=True),
                           params=dict(M_nom=210.0, k_rxn=0.0004, dH_rxn=-35.0, P_base=1.5, k_head=2.0, Cv=cv_pre, ua_amb=0.22,
                                       external_feed="fixed", F_ext_fixed=1.8, T_ext_fixed=320.0, x_ext_fixed=0.55,
                                       valve_nom=0.90, x_guess=0.50, T_guess=352.0)),
            MotherUnitSpec("SOLV_REC", "recycle_pipe", _recycle_pipe_ports("SOLV_REC"),
                           params=dict(recycle_ratio=r_val, transport_delay_s=float(recycle_delay_s), n_cells=2,
                                       F_rec_nom=f_rec_nom, x_guess=0.14, T_guess=368.0)),
            MotherUnitSpec("STEAM_HDR", "utility_header", _utility_header_ports("STEAM_HDR", ("STR", "PRE")),
                           params=dict(F_cap_nom=float(utility_cap_kg_s), P_src=7.0, P_ret=1.5, lambda_kj_kg=400.0,
                                       cv_list=(1.25, 1.00), mv_names=("u_steam_reb", "u_steam_pre"),
                                       mv_bounds=((0.14, 0.92, 0.08, 0.52), (0.14, 0.92, 0.08, 0.50)),
                                       dip_load_name="d_steam_dip")),
        )
        conns = (
            *_stream_connections("ABS", "STR", split_frac=1.0),
            *_stream_connections("STR", "SOLV_REC", split_frac=r_val, is_recycle=True, recycle_ratio=r_val, transport_delay_s=float(recycle_delay_s)),
            *_stream_connections("SOLV_REC", "ABS", dst_prefix="rec", split_frac=1.0, is_recycle=True, recycle_ratio=r_val, transport_delay_s=float(recycle_delay_s)),
            PortConnection("STEAM_HDR", "duty_STR", "STR", "util_duty", PortKind.DUTY_KW),
            PortConnection("STEAM_HDR", "header_pressure", "STR", "util_pressure", PortKind.PRESSURE_BAR),
            PortConnection("STEAM_HDR", "duty_PRE", "PRE", "util_duty", PortKind.DUTY_KW),
            PortConnection("STEAM_HDR", "header_pressure", "PRE", "util_pressure", PortKind.PRESSURE_BAR),
        )
        return MotherGraphSpec(
            name="mother_extractive_recycle_utility",
            mother_family="extractive_recycle_utility",
            topology="absorber_stripper_solvent_recycle",
            split="heldout_mother",
            units=units,
            connections=conns,
            dt_s=dt_s,
            substeps=substeps,
            recycle_ratio=r_val,
            recycle_delay_s=float(recycle_delay_s),
            utility_cap_kg_s=utility_cap_kg_s,
            inner_ti_s=inner_ti_s,
            description=(
                "Independent whole-family held-out mother plant: coupled absorber-stripper + "
                "solvent recycle inventory + shared reboiler steam header + exothermic side-reaction."
            ),
        )

    raise ValueError(f"Unknown mother graph {name!r}; expected one of {ALL_MOTHER_GRAPHS}")


# ---------------------------------------------------------------------------
# 5. Symbolic Plant Compiler + Exact Steady-State Initialization
# ---------------------------------------------------------------------------
def _build_utility_header_exprs(
    hdr_unit: MotherUnitSpec,
    consumer_valves: Sequence[Any],
    d_util_dip: Any,
    cap_eff: Any,
) -> tuple[Any, Any, list[Any], list[Any]]:
    """Compile nonlinear shared utility bottleneck header with exact split conservation.

    Equations:
      F_cap(t) = F_cap_nom * cap_eff * clamp(1.0 - d_util_dip, 0.45, 1.35)
      G_c      = cv_c * u_c
      G_tot    = sum_c G_c
      dP_hdr   = dP_avail / (1 + (dP_avail / F_cap^2) * G_tot^2)
      P_hdr    = P_ret + dP_hdr
      F_c      = G_c * sqrt(dP_hdr)      [sum_c F_c == F_tot < F_cap(t) identically!]
      Q_c      = lambda_kj_kg * F_c      [kW]
    """
    pr = hdr_unit.params
    F_cap_nom = float(pr["F_cap_nom"])
    P_src = float(pr["P_src"])
    P_ret = float(pr["P_ret"])
    lam = float(pr["lambda_kj_kg"])
    cvs = tuple(float(c) for c in pr["cv_list"])
    dP_avail = max(P_src - P_ret, 0.5)

    F_cap = F_cap_nom * cap_eff * clamp(1.0 - d_util_dip, 0.45, 1.35)
    Gs = [cvs[i] * clamp(consumer_valves[i], 0.04, 1.0) for i in range(len(consumer_valves))]
    G_tot = Gs[0]
    for g_i in Gs[1:]:
        G_tot = G_tot + g_i
    denom = 1.0 + (dP_avail * G_tot * G_tot) / maximum(F_cap * F_cap, 1e-4)
    dP_hdr = dP_avail / denom
    P_hdr = P_ret + dP_hdr
    rt_dp = sqrt(maximum(dP_hdr, 1e-4))
    flows = [g_i * rt_dp for g_i in Gs]
    F_tot = G_tot * rt_dp
    duties = [lam * f_i for f_i in flows]
    return P_hdr, F_tot, flows, duties


def _build_builtin_flow_pi(
    P: Plant,
    *,
    sp_expr: Any,
    state_name: str,
    F_nom: float,
    F_max: float,
    ti_s: float,
) -> tuple[Any, Any]:
    """Build explicit inner PI flow loop structurally detectable by `hflash.wiring`."""
    F_act = P.state(state_name, F_nom, lo=0.2, hi=F_max * 1.2, scale=max(1.0, 0.25 * F_nom))
    I_f = P.state(f"I_{state_name}", 0.0, lo=-25.0, hi=25.0, scale=2.0)
    bias = float(F_nom / F_max)
    kp_f = 0.22 / max(F_nom / 4.0, 0.5)
    e_f = sp_expr - F_act
    raw_u = bias + kp_f * e_f + (kp_f / float(ti_s)) * I_f
    u_drive = clamp(raw_u, 0.05, 0.98)
    aw_gate = 1.0 - step(raw_u - 0.98) * step(e_f) - step(0.05 - raw_u) * step(-e_f)
    P.der(F_act, (F_max * u_drive - F_act) / 15.0)
    P.der(I_f, e_f * aw_gate)
    return F_act, u_drive


def _add_vessel_states(
    P: Plant,
    uid: str,
    M_nom: float,
    x_guess: float,
    T_guess: float,
    Cp: float,
    T_ref: float,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Create extensive conserved states (M, S, E) and intensive derived (x, T, M_safe)."""
    M = P.state(f"M_{uid}", M_nom, lo=25.0, hi=1200.0, scale=max(30.0, 0.2 * M_nom))
    S = P.state(f"S_{uid}", M_nom * x_guess, lo=0.0, hi=1200.0, scale=max(15.0, 0.15 * M_nom))
    E = P.state(
        f"E_{uid}",
        M_nom * Cp * (T_guess - T_ref),
        lo=-8e4,
        hi=8e5,
        scale=max(5e3, 0.2 * M_nom * Cp * 40.0),
    )
    M_safe = maximum(M, 10.0)
    x = S / M_safe
    T = T_ref + E / (M_safe * Cp)
    return M, S, E, x, T, M_safe


def _add_recycle_pipe_states(
    P: Plant,
    uid: str,
    F_rec_expr: Any,
    x_in_expr: Any,
    T_in_expr: Any,
    *,
    F_rec_nom: float,
    delay_s: float,
    n_cells: int,
    x_guess: float,
    T_guess: float,
    Cp: float,
    T_ref: float,
) -> tuple[list[Any], list[Any], Any, Any, float]:
    """Create conserving K-cell plug-flow recycle transport pipe (exact species & energy flux conservation)."""
    k_cells = max(1, int(n_cells))
    M_cell = max(10.0, float(F_rec_nom) * max(float(delay_s), 5.0) / float(k_cells))
    S_cells: list[Any] = []
    E_cells: list[Any] = []
    x_prev = x_in_expr
    T_prev = T_in_expr
    for c_i in range(k_cells):
        sc = P.state(
            f"S_{uid}_{c_i}",
            M_cell * x_guess,
            lo=0.0,
            hi=M_cell * 1.5,
            scale=max(5.0, 0.2 * M_cell),
        )
        ec = P.state(
            f"E_{uid}_{c_i}",
            M_cell * Cp * (T_guess - T_ref),
            lo=-5e4,
            hi=5e5,
            scale=max(2e3, 0.2 * M_cell * Cp * 40.0),
        )
        x_c = sc / M_cell
        T_c = T_ref + ec / (M_cell * Cp)
        P.der(sc, F_rec_expr * (x_prev - x_c))
        P.der(ec, F_rec_expr * Cp * (T_prev - T_c))
        S_cells.append(sc)
        E_cells.append(ec)
        x_prev = x_c
        T_prev = T_c
    return S_cells, E_cells, x_prev, T_prev, M_cell


def _reaction_terms(
    S_state: Any,
    T_expr: Any,
    *,
    k_rxn: float,
    dH_rxn: float,
    k_eff: Any,
    T_rxn_ref: float = 350.0,
    Ea_R: float = 1800.0,
) -> tuple[Any, Any]:
    """Smooth temperature-dependent first-order reaction A -> B (mass-conserving, species & heat coupled)."""
    if abs(float(k_rxn)) <= 1e-12:
        return 0.0, 0.0
    inv_diff = clamp(-float(Ea_R) * (1.0 / maximum(T_expr, 260.0) - 1.0 / float(T_rxn_ref)), -3.5, 3.5)
    rate_cons = float(k_rxn) * k_eff * maximum(S_state, 0.0) * exp(inv_diff)
    R_species = -rate_cons
    Q_rxn = (-float(dH_rxn)) * rate_cons
    return R_species, Q_rxn


def _settle_plant_operating_point(P: Plant) -> dict[str, Any]:
    """Solve exact steady-state operating point at t=0 via damped Newton (zero initial conservation violation)."""
    M = Mech([P], n=1, dtype=torch.float64)
    x = M.x0.clone()
    w = M.wnom.clone()
    p = M.pnom.clone()
    # Short warm-up + exact Newton polish to <= 1e-12 equilibrium residual
    for _ in range(12):
        x = M.advance(x, w, p, substeps=4, refresh=True)
    xs, _, ok = M.steady(w, p, x0=x, tol=1e-13)
    if bool(ok.all()) and bool(torch.isfinite(xs).all()):
        x = xs
    # Extra high-precision Newton refinement if residual > 1e-12
    rhs_abs = float(M.f(x, w, p).abs().max().item())
    scaled_res = float((M.f(x, w, p) / M.xscale).abs().max().item())
    if max(rhs_abs, scaled_res) > 1e-12:
        xs2, _, ok2 = M.steady(w, p, x0=x, tol=1e-14)
        if bool(ok2.all()) and bool(torch.isfinite(xs2).all()):
            cand_scaled = float((M.f(xs2, w, p) / M.xscale).abs().max().item())
            if cand_scaled <= scaled_res:
                x = xs2
                ok = ok2
    rhs_res = float(M.f(x, w, p).abs().max().item())
    scaled_res = float((M.f(x, w, p) / M.xscale).abs().max().item())
    y0 = M.y(x, w, p)[0].detach().cpu().tolist()
    x0_list = x[0].detach().cpu().tolist()
    for s_dict, v in zip(P.xs, x0_list):
        s_dict["x0"] = float(v)
    return {
        "steady_ok": bool(ok.all()) and (scaled_res <= 1e-12),
        "max_rhs_abs": rhs_res,
        "max_rhs_scaled": scaled_res,
        "x0": {s_dict["name"]: float(v) for s_dict, v in zip(P.xs, x0_list)},
        "y0": {o_dict["name"]: float(v) for o_dict, v in zip(P.ys, y0)},
    }


def _stamp_port_capabilities(P: Plant, mv_specs: Sequence[tuple[str, str, bool]]) -> dict[str, dict[str, Any]]:
    """Attach 3-layer port capability metadata to `P.ws` and return `port_capabilities` dict."""
    pcaps: dict[str, dict[str, Any]] = {}
    mv_i = 0
    for w in P.ws:
        if w.get("kind") != "mv":
            continue
        pname, unit_s, is_builtin = mv_specs[mv_i]
        assert w["name"] == pname, f"MV order mismatch: {w['name']} != {pname}"
        if is_builtin:
            w.update(
                unit=unit_s,
                writable=True,
                has_builtin_regulator=True,
                builtin_regulator_kind="explicit_inner_pi",
                device_capability="native_sp_explicit_pi",
                inner_loop_impl="plant_builtin_explicit_pi",
            )
            pcaps[pname] = {
                "writable": True,
                "unit": unit_s,
                "device_capability": "native_sp_explicit_pi",
                "inner_loop_impl": "plant_builtin_explicit_pi",
            }
        else:
            w.update(
                unit=unit_s,
                writable=True,
                device_capability="direct_drive",
                inner_loop_impl="none",
            )
            pcaps[pname] = {
                "writable": True,
                "unit": unit_s,
                "device_capability": "direct_drive",
                "inner_loop_impl": "none",
            }
        mv_i += 1
    return pcaps


_UNIT_KIND_ORDER: dict[str, int] = {
    "absorber_stage": 0,
    "stripper_reboiler": 1,
    "cstr_vessel": 2,
    "recycle_pipe": 3,
    "utility_header": 4,
}
_VESSEL_KINDS: frozenset[str] = frozenset({"cstr_vessel", "absorber_stage", "stripper_reboiler"})
_STREAM_SUFFIX_KIND: dict[str, PortKind] = {
    "flow": PortKind.FLOW_KG_S,
    "temp": PortKind.TEMP_K,
    "comp": PortKind.COMPOSITION_FRAC,
}


@dataclass(frozen=True)
class _StreamBundle:
    """Validated complete 3-port material stream `(flow, temp, comp)` compiled from `spec.connections`."""

    src_unit: str
    src_prefix: str
    dst_unit: str
    dst_prefix: str
    split_frac: float
    is_recycle: bool
    recycle_ratio: float
    transport_delay_s: float


@dataclass(frozen=True)
class _CompiledGraphTopology:
    """Canonicalized, strictly validated graph wiring extracted solely from `spec.units` and `spec.connections`."""

    ordered_units: tuple[MotherUnitSpec, ...]
    ordered_conns: tuple[PortConnection, ...]
    unit_map: dict[str, MotherUnitSpec]
    vessels: tuple[MotherUnitSpec, ...]
    recycle_pipes: tuple[MotherUnitSpec, ...]
    utility_headers: tuple[MotherUnitSpec, ...]
    stream_bundles: tuple[_StreamBundle, ...]
    vessel_out_streams: dict[str, tuple[_StreamBundle, ...]]
    vessel_in_streams: dict[str, tuple[_StreamBundle, ...]]
    pipe_in_stream: dict[str, _StreamBundle]
    pipe_out_stream: dict[str, _StreamBundle]
    duty_in_map: dict[str, PortConnection]
    press_in_map: dict[str, PortConnection]


def _parse_stream_port(port_name: str, kind: PortKind) -> tuple[str, str]:
    for suffix, expected_kind in _STREAM_SUFFIX_KIND.items():
        token = f"_{suffix}"
        if port_name.endswith(token):
            prefix = port_name[: -len(token)]
            if kind != expected_kind:
                raise ValueError(f"Port {port_name!r} kind {kind.value} mismatches expected {expected_kind.value}")
            return prefix, suffix
    raise ValueError(f"Unsupported material stream port name {port_name!r} for kind {kind.value}")


def validate_mother_graph_spec(spec: MotherGraphSpec) -> _CompiledGraphTopology:
    """Strict compile-time validation of `spec.units`, `spec.ports`, and `spec.connections`.

    Rejects unknown units/ports, mismatched PortKind/SI units, invalid directions,
    unsupported port pairings, partial material stream bundles, conflicting duplicate
    edges onto single-sink ports, split-fraction conservation violations (> 1.0), and
    deleted mandatory edges (including `connections=()`).
    """
    if not isinstance(spec, MotherGraphSpec):
        raise TypeError(f"Expected MotherGraphSpec, got {type(spec).__name__}")
    if not spec.units:
        raise ValueError(f"MotherGraphSpec {spec.name!r} contains no units")

    ordered_units = tuple(sorted(spec.units, key=lambda u: (_UNIT_KIND_ORDER.get(u.unit_kind, 99), u.unit_id)))
    unit_map = {u.unit_id: u for u in ordered_units}
    vessels = tuple(u for u in ordered_units if u.unit_kind in _VESSEL_KINDS)
    recycle_pipes = tuple(u for u in ordered_units if u.unit_kind == "recycle_pipe")
    utility_headers = tuple(u for u in ordered_units if u.unit_kind == "utility_header")
    if not vessels:
        raise ValueError(f"MotherGraphSpec {spec.name!r} must contain at least one vessel unit")

    ordered_conns = tuple(
        sorted(
            spec.connections,
            key=lambda c: (c.src_unit, c.src_port, c.dst_unit, c.dst_port, c.kind.value),
        )
    )
    if len(ordered_conns) == 0 and (len(vessels) > 1 or len(utility_headers) > 0 or len(recycle_pipes) > 0):
        raise ValueError(
            f"MotherGraphSpec {spec.name!r} has empty connections=(); mandatory process/utility edges are missing"
        )

    seen_exact: set[tuple[str, str, str, str]] = set()
    duty_out_map: dict[tuple[str, str], PortConnection] = {}
    duty_in_map: dict[str, PortConnection] = {}
    press_in_map: dict[str, PortConnection] = {}
    raw_streams: dict[tuple[str, str, str, str], dict[str, PortConnection]] = {}

    for c in ordered_conns:
        if c.src_unit not in unit_map:
            raise ValueError(f"Unknown source unit {c.src_unit!r} in connection {c}")
        if c.dst_unit not in unit_map:
            raise ValueError(f"Unknown destination unit {c.dst_unit!r} in connection {c}")
        src_u = unit_map[c.src_unit]
        dst_u = unit_map[c.dst_unit]
        try:
            sp = src_u.port(c.src_port)
        except KeyError as exc:
            raise ValueError(f"Unknown source port {c.src_unit}.{c.src_port} in graph {spec.name!r}") from exc
        try:
            dp = dst_u.port(c.dst_port)
        except KeyError as exc:
            raise ValueError(f"Unknown destination port {c.dst_unit}.{c.dst_port} in graph {spec.name!r}") from exc

        if sp.direction != "out" or dp.direction != "in":
            raise ValueError(
                f"Invalid connection direction: {sp.qualified_name} ({sp.direction}) -> {dp.qualified_name} ({dp.direction})"
            )
        if sp.kind != dp.kind or sp.kind != c.kind or sp.si_unit != dp.si_unit:
            raise ValueError(
                f"Mismatched port kind/SI unit: {sp.qualified_name} ({sp.kind.value},{sp.si_unit}) "
                f"-> {dp.qualified_name} ({dp.kind.value},{dp.si_unit}) declared {c.kind.value}"
            )

        exact_key = (c.src_unit, c.src_port, c.dst_unit, c.dst_port)
        if exact_key in seen_exact:
            raise ValueError(f"Duplicate connection {c.src_unit}.{c.src_port} -> {c.dst_unit}.{c.dst_port}")
        seen_exact.add(exact_key)

        if c.kind == PortKind.INVENTORY_KG:
            raise ValueError(
                f"Unsupported port pairing {sp.qualified_name} -> {dp.qualified_name}: "
                "INVENTORY_KG is a state readout and cannot be connected as a transport edge"
            )
        elif c.kind == PortKind.DUTY_KW:
            if src_u.unit_kind != "utility_header" or not c.src_port.startswith("duty_"):
                raise ValueError(
                    f"Unsupported DUTY_KW source {sp.qualified_name}: expected utility_header.duty_*"
                )
            if dst_u.unit_kind not in _VESSEL_KINDS or c.dst_port != "util_duty":
                raise ValueError(
                    f"Unsupported DUTY_KW destination {dp.qualified_name}: expected vessel.util_duty"
                )
            src_key = (c.src_unit, c.src_port)
            if src_key in duty_out_map:
                raise ValueError(
                    f"Conflicting fan-out on utility duty port {sp.qualified_name}: "
                    f"already connected to {duty_out_map[src_key].dst_unit}.{duty_out_map[src_key].dst_port}"
                )
            if c.dst_unit in duty_in_map:
                raise ValueError(
                    f"Conflicting duplicate DUTY_KW edge onto single-sink port {dp.qualified_name}"
                )
            duty_out_map[src_key] = c
            duty_in_map[c.dst_unit] = c
        elif c.kind == PortKind.PRESSURE_BAR:
            if src_u.unit_kind != "utility_header" or c.src_port != "header_pressure":
                raise ValueError(
                    f"Unsupported PRESSURE_BAR source {sp.qualified_name}: expected utility_header.header_pressure"
                )
            if dst_u.unit_kind not in _VESSEL_KINDS or c.dst_port != "util_pressure":
                raise ValueError(
                    f"Unsupported PRESSURE_BAR destination {dp.qualified_name}: expected vessel.util_pressure"
                )
            if c.dst_unit in press_in_map:
                raise ValueError(
                    f"Conflicting duplicate PRESSURE_BAR edge onto single-sink port {dp.qualified_name}"
                )
            press_in_map[c.dst_unit] = c
        elif c.kind in (PortKind.FLOW_KG_S, PortKind.TEMP_K, PortKind.COMPOSITION_FRAC):
            if src_u.unit_kind == "utility_header" or dst_u.unit_kind == "utility_header":
                raise ValueError(
                    f"Unsupported port pairing {sp.qualified_name} -> {dp.qualified_name}: "
                    "utility_header ports cannot connect directly into process material streams"
                )
            if c.src_unit == c.dst_unit:
                raise ValueError(
                    f"Unsupported self-loop connection {sp.qualified_name} -> {dp.qualified_name}: "
                    "material recycle must route through a recycle_pipe unit"
                )
            src_prefix, src_var = _parse_stream_port(c.src_port, c.kind)
            dst_prefix, dst_var = _parse_stream_port(c.dst_port, c.kind)
            if src_var != dst_var or src_prefix != "out" or dst_prefix not in ("in", "rec"):
                raise ValueError(
                    f"Unsupported material stream port pairing {sp.qualified_name} -> {dp.qualified_name}"
                )
            skey = (c.src_unit, src_prefix, c.dst_unit, dst_prefix)
            bucket = raw_streams.setdefault(skey, {})
            if src_var in bucket:
                raise ValueError(f"Duplicate {src_var} edge on stream {skey}")
            bucket[src_var] = c
        else:
            raise ValueError(f"Unsupported connection PortKind {c.kind!r}")

    # Validate complete 3-port material stream bundles and endpoint unit-kind semantics
    stream_bundles_list: list[_StreamBundle] = []
    vessel_out_list: dict[str, list[_StreamBundle]] = {v.unit_id: [] for v in vessels}
    vessel_in_list: dict[str, list[_StreamBundle]] = {v.unit_id: [] for v in vessels}
    vessel_rec_in: dict[str, list[_StreamBundle]] = {v.unit_id: [] for v in vessels}
    pipe_in_map: dict[str, _StreamBundle] = {}
    pipe_out_map: dict[str, _StreamBundle] = {}

    for skey in sorted(raw_streams.keys()):
        src_uid, src_pre, dst_uid, dst_pre = skey
        bucket = raw_streams[skey]
        missing_vars = sorted({"flow", "temp", "comp"} - set(bucket.keys()))
        if missing_vars:
            raise ValueError(
                f"Incomplete material stream {src_uid}.{src_pre}_* -> {dst_uid}.{dst_pre}_*: "
                f"missing required stream components {missing_vars}"
            )
        cf, ct, cc = bucket["flow"], bucket["temp"], bucket["comp"]
        for other in (ct, cc):
            if (
                abs(other.split_frac - cf.split_frac) > 1e-9
                or bool(other.is_recycle) != bool(cf.is_recycle)
                or abs(other.recycle_ratio - cf.recycle_ratio) > 1e-9
                or abs(other.transport_delay_s - cf.transport_delay_s) > 1e-9
            ):
                raise ValueError(
                    f"Inconsistent stream attributes across flow/temp/comp on {src_uid} -> {dst_uid}"
                )

        src_u = unit_map[src_uid]
        dst_u = unit_map[dst_uid]
        bundle = _StreamBundle(
            src_unit=src_uid,
            src_prefix=src_pre,
            dst_unit=dst_uid,
            dst_prefix=dst_pre,
            split_frac=float(cf.split_frac),
            is_recycle=bool(cf.is_recycle),
            recycle_ratio=float(cf.recycle_ratio),
            transport_delay_s=float(cf.transport_delay_s),
        )
        if dst_u.unit_kind == "recycle_pipe":
            if src_u.unit_kind not in _VESSEL_KINDS or dst_pre != "in" or not bundle.is_recycle:
                raise ValueError(f"Unsupported stream into recycle_pipe {dst_uid}: {bundle}")
            if dst_uid in pipe_in_map:
                raise ValueError(f"Conflicting duplicate incoming stream onto single-sink recycle_pipe {dst_uid}")
            pipe_in_map[dst_uid] = bundle
            vessel_out_list[src_uid].append(bundle)
        elif src_u.unit_kind == "recycle_pipe":
            if dst_u.unit_kind not in _VESSEL_KINDS or dst_pre != "rec" or not bundle.is_recycle:
                raise ValueError(f"Unsupported stream out of recycle_pipe {src_uid}: {bundle}")
            if abs(bundle.split_frac - 1.0) > 1e-9:
                raise ValueError(
                    f"Recycle pipe outlet {src_uid} -> {dst_uid} must conserve 100% flow (split_frac=1.0), got {bundle.split_frac}"
                )
            if src_uid in pipe_out_map:
                raise ValueError(f"Conflicting fan-out on recycle_pipe {src_uid}: max 1 outgoing return stream")
            pipe_out_map[src_uid] = bundle
            vessel_rec_in[dst_uid].append(bundle)
            vessel_in_list[dst_uid].append(bundle)
        else:
            if dst_pre != "in" or bundle.is_recycle:
                raise ValueError(
                    f"Unsupported direct vessel-to-vessel port pairing {src_uid}.{src_pre} -> {dst_uid}.{dst_pre} "
                    f"(is_recycle={bundle.is_recycle})"
                )
            vessel_out_list[src_uid].append(bundle)
            vessel_in_list[dst_uid].append(bundle)
        stream_bundles_list.append(bundle)

    # Mandatory port completeness & conservation checks
    for hdr in utility_headers:
        duty_ports = [p for p in hdr.ports if p.kind == PortKind.DUTY_KW and p.direction == "out"]
        if not duty_ports:
            raise ValueError(f"Utility header {hdr.unit_id!r} declares no DUTY_KW output ports")
        for dp in duty_ports:
            if (hdr.unit_id, dp.port_name) not in duty_out_map:
                raise ValueError(
                    f"Mandatory utility duty output port {hdr.unit_id}.{dp.port_name} is unconnected"
                )
        cvs = tuple(float(x) for x in hdr.params.get("cv_list", ()))
        if len(cvs) < len(duty_ports):
            raise ValueError(
                f"Utility header {hdr.unit_id!r} cv_list length {len(cvs)} < duty port count {len(duty_ports)}"
            )

    for rp in recycle_pipes:
        if rp.unit_id not in pipe_in_map:
            raise ValueError(f"Mandatory recycle_pipe inlet {rp.unit_id}.in_flow is unconnected")
        if rp.unit_id not in pipe_out_map:
            raise ValueError(f"Mandatory recycle_pipe outlet {rp.unit_id}.out_flow is unconnected")

    for v in vessels:
        pnames = {p.port_name for p in v.ports}
        if "util_duty" in pnames and v.unit_id not in duty_in_map:
            raise ValueError(f"Mandatory utility duty input {v.unit_id}.util_duty is unconnected")
        if "util_pressure" in pnames and v.unit_id not in press_in_map:
            raise ValueError(f"Mandatory utility pressure input {v.unit_id}.util_pressure is unconnected")
        if v.unit_id in duty_in_map and v.unit_id in press_in_map:
            if duty_in_map[v.unit_id].src_unit != press_in_map[v.unit_id].src_unit:
                raise ValueError(
                    f"Vessel {v.unit_id!r} receives DUTY_KW from {duty_in_map[v.unit_id].src_unit!r} "
                    f"but PRESSURE_BAR from {press_in_map[v.unit_id].src_unit!r}"
                )
        if "rec_flow" in pnames:
            if len(vessel_rec_in[v.unit_id]) == 0:
                raise ValueError(f"Mandatory recycle return input {v.unit_id}.rec_flow is unconnected")
            if len(vessel_rec_in[v.unit_id]) > 1:
                raise ValueError(f"Conflicting duplicate recycle return edges onto single-sink port {v.unit_id}.rec_flow")

        ext_feed = v.params.get("external_feed", False)
        in_main = [b for b in vessel_in_list[v.unit_id] if b.dst_prefix == "in"]
        if not ext_feed and "in_flow" in pnames and len(in_main) == 0:
            raise ValueError(
                f"Vessel {v.unit_id!r} has no external feed and mandatory inlet {v.unit_id}.in_flow is unconnected"
            )

        out_b = vessel_out_list[v.unit_id]
        if v.params.get("split_mv") is not None:
            non_rec_out = [b for b in out_b if not b.is_recycle]
            if len(non_rec_out) != 2:
                raise ValueError(
                    f"Splitter vessel {v.unit_id!r} requires exactly 2 non-recycle outgoing streams, found {len(non_rec_out)}"
                )
        tot_split = sum(b.split_frac for b in out_b)
        if tot_split > 1.0 + 1e-9:
            raise ValueError(
                f"Mass conservation violation on {v.unit_id!r}: outgoing split_frac sum {tot_split:.6f} > 1.0"
            )

    return _CompiledGraphTopology(
        ordered_units=ordered_units,
        ordered_conns=ordered_conns,
        unit_map=unit_map,
        vessels=vessels,
        recycle_pipes=recycle_pipes,
        utility_headers=utility_headers,
        stream_bundles=tuple(stream_bundles_list),
        vessel_out_streams={uid: tuple(bl) for uid, bl in vessel_out_list.items()},
        vessel_in_streams={uid: tuple(bl) for uid, bl in vessel_in_list.items()},
        pipe_in_stream=pipe_in_map,
        pipe_out_stream=pipe_out_map,
        duty_in_map=duty_in_map,
        press_in_map=press_in_map,
    )


def _sum_exprs(items: Sequence[Any]) -> Any:
    if not items:
        return 0.0
    acc = items[0]
    for it in items[1:]:
        acc = acc + it
    return acc


def _register_mother_graph_outputs(
    P: Plant,
    spec: MotherGraphSpec,
    topo: _CompiledGraphTopology,
    *,
    F_primary_expr: Any,
    primary_state_name: str,
    primary_feed_bounds: tuple[float, float, float, float, float],
    vessel_vars: dict[str, dict[str, Any]],
    hdr_vars: dict[str, dict[str, Any]],
    load_exprs: dict[str, Any],
    Y_clean_expr: Any = None,
) -> None:
    """Attach canonical CV/DV output channels from graph-compiled symbolic expressions."""
    fam = spec.mother_family
    t_name = spec.topology
    first_hdr = topo.utility_headers[0].unit_id if topo.utility_headers else None
    P_hdr = hdr_vars[first_hdr]["P_hdr"] if first_hdr is not None else None

    if fam == "modular_rxn_thermal" and t_name == "series_train" and {"U0", "U1", "U2"} <= set(vessel_vars):
        P.out("F_feed", F_primary_expr, range=(1.8, 6.4), band=0.15, track=True, target=(3.0, 5.0), lo=2.0, hi=6.0, trip=(0.5, 8.0), unit="kg/s")
        P.out("M_U0", vessel_vars["U0"]["M"], range=(120.0, 420.0), band=8.0, track=True, target=(190.0, 310.0), lo=140.0, hi=390.0, trip=(50.0, 600.0), unit="kg")
        P.out("T_U1", vessel_vars["U1"]["T"], range=(315.0, 395.0), band=1.8, track=True, target=(332.0, 362.0), lo=320.0, hi=388.0, trip=(295.0, 425.0), unit="K")
        P.out("T_U2", vessel_vars["U2"]["T"], range=(325.0, 415.0), band=2.0, track=True, target=(345.0, 378.0), lo=330.0, hi=405.0, trip=(300.0, 445.0), unit="K")
        P.out("P_hdr", P_hdr, range=(1.5, 6.8), band=0.15, lo=2.2, hi=6.4, trip=(1.7, INF), unit="bar")
        P.out("x_U2", vessel_vars["U2"]["x"], range=(0.15, 0.85), band=0.02, lo=0.20, hi=0.80, unit="mol/mol")
        P.out("d_util_dip_m", load_exprs["d_util_dip"], range=(-0.20, 0.45), band=0.03, dv=True, unit="frac")
        P.out("T_feed_m", load_exprs["T_feed"], range=(305.0, 345.0), band=1.5, dv=True, unit="K")
        return

    if fam == "modular_rxn_thermal" and t_name == "parallel_header" and {"U0", "U1"} <= set(vessel_vars):
        prod_num = _sum_exprs([vessel_vars[v.unit_id]["F_prod"] * vessel_vars[v.unit_id]["x"] for v in topo.vessels if vessel_vars[v.unit_id]["has_prod"]])
        prod_den = maximum(_sum_exprs([vessel_vars[v.unit_id]["F_prod"] for v in topo.vessels if vessel_vars[v.unit_id]["has_prod"]]), 0.1)
        x_mix = prod_num / prod_den
        P.out("F_feed", F_primary_expr, range=(1.8, 6.4), band=0.15, track=True, target=(3.0, 5.0), lo=2.0, hi=6.0, trip=(0.5, 8.0), unit="kg/s")
        P.out("M_U0", vessel_vars["U0"]["M"], range=(100.0, 440.0), band=9.0, track=True, target=(170.0, 320.0), lo=120.0, hi=400.0, trip=(45.0, 620.0), unit="kg")
        P.out("T_U0", vessel_vars["U0"]["T"], range=(320.0, 415.0), band=2.0, track=True, target=(340.0, 378.0), lo=326.0, hi=405.0, trip=(295.0, 445.0), unit="K")
        P.out("T_U1", vessel_vars["U1"]["T"], range=(320.0, 415.0), band=2.0, track=True, target=(340.0, 378.0), lo=326.0, hi=405.0, trip=(295.0, 445.0), unit="K")
        P.out("P_hdr", P_hdr, range=(1.5, 6.8), band=0.15, lo=2.2, hi=6.4, trip=(1.7, INF), unit="bar")
        P.out("x_mix", x_mix, range=(0.15, 0.88), band=0.02, lo=0.22, hi=0.82, unit="mol/mol")
        P.out("d_util_dip_m", load_exprs["d_util_dip"], range=(-0.20, 0.45), band=0.03, dv=True, unit="frac")
        P.out("T_feed_m", load_exprs["T_feed"], range=(305.0, 345.0), band=1.5, dv=True, unit="K")
        return

    if fam == "modular_rxn_thermal" and t_name == "split_merge_train" and {"U1", "U2", "U3"} <= set(vessel_vars):
        P.out("F_feed", F_primary_expr, range=(1.8, 6.4), band=0.15, track=True, target=(3.0, 5.0), lo=2.0, hi=6.0, trip=(0.5, 8.0), unit="kg/s")
        P.out("M_U1", vessel_vars["U1"]["M"], range=(100.0, 440.0), band=9.0, track=True, target=(170.0, 320.0), lo=120.0, hi=400.0, trip=(45.0, 620.0), unit="kg")
        P.out("T_U1", vessel_vars["U1"]["T"], range=(320.0, 415.0), band=2.0, track=True, target=(338.0, 375.0), lo=325.0, hi=405.0, trip=(295.0, 445.0), unit="K")
        P.out("T_U2", vessel_vars["U2"]["T"], range=(320.0, 415.0), band=2.0, track=True, target=(340.0, 380.0), lo=325.0, hi=405.0, trip=(295.0, 445.0), unit="K")
        P.out("P_hdr", P_hdr, range=(1.5, 6.8), band=0.15, lo=2.2, hi=6.4, trip=(1.7, INF), unit="bar")
        P.out("x_U3", vessel_vars["U3"]["x"], range=(0.15, 0.88), band=0.02, lo=0.20, hi=0.82, unit="mol/mol")
        P.out("d_util_dip_m", load_exprs["d_util_dip"], range=(-0.20, 0.45), band=0.03, dv=True, unit="frac")
        P.out("T_feed_m", load_exprs["T_feed"], range=(305.0, 345.0), band=1.5, dv=True, unit="K")
        return

    if fam == "modular_rxn_thermal" and t_name == "recycle_header_branch" and {"U0", "U1", "U2"} <= set(vessel_vars):
        P.out("F_feed", F_primary_expr, range=(1.8, 6.4), band=0.15, track=True, target=(3.0, 5.0), lo=2.0, hi=6.0, trip=(0.5, 8.0), unit="kg/s")
        P.out("M_U1", vessel_vars["U1"]["M"], range=(110.0, 440.0), band=9.0, track=True, target=(180.0, 320.0), lo=130.0, hi=400.0, trip=(45.0, 620.0), unit="kg")
        P.out("T_U1", vessel_vars["U1"]["T"], range=(320.0, 420.0), band=2.0, track=True, target=(338.0, 378.0), lo=326.0, hi=408.0, trip=(295.0, 450.0), unit="K")
        P.out("T_U2", vessel_vars["U2"]["T"], range=(325.0, 430.0), band=2.2, track=True, target=(345.0, 388.0), lo=330.0, hi=418.0, trip=(295.0, 460.0), unit="K")
        P.out("P_hdr", P_hdr, range=(1.5, 6.8), band=0.15, lo=2.2, hi=6.4, trip=(1.7, INF), unit="bar")
        P.out("T_U0", vessel_vars["U0"]["T"], range=(310.0, 390.0), band=1.8, lo=316.0, hi=380.0, unit="K")
        P.out("x_U1", vessel_vars["U1"]["x"], range=(0.15, 0.85), band=0.02, lo=0.20, hi=0.80, unit="mol/mol")
        P.out("d_util_dip_m", load_exprs["d_util_dip"], range=(-0.20, 0.45), band=0.03, dv=True, unit="frac")
        P.out("T_feed_m", load_exprs["T_feed"], range=(305.0, 345.0), band=1.5, dv=True, unit="K")
        return

    if fam == "extractive_recycle_utility" and {"ABS", "STR", "PRE"} <= set(vessel_vars):
        P.out("F_mkup", F_primary_expr, range=(1.4, 5.6), band=0.14, track=True, target=(2.4, 4.2), lo=1.6, hi=5.2, trip=(0.4, 7.2), unit="kg/s")
        P.out("M_abs", vessel_vars["ABS"]["M"], range=(130.0, 500.0), band=10.0, track=True, target=(210.0, 390.0), lo=150.0, hi=460.0, trip=(55.0, 680.0), unit="kg")
        P.out("T_str", vessel_vars["STR"]["T"], range=(325.0, 425.0), band=2.0, track=True, target=(342.0, 385.0), lo=330.0, hi=415.0, trip=(300.0, 455.0), unit="K")
        P.out("T_pre", vessel_vars["PRE"]["T"], range=(325.0, 425.0), band=2.0, track=True, target=(342.0, 388.0), lo=330.0, hi=415.0, trip=(300.0, 455.0), unit="K")
        P.out("P_stm_hdr", P_hdr, range=(1.5, 7.2), band=0.18, lo=2.3, hi=6.8, trip=(1.7, INF), unit="bar")
        P.out("T_abs", vessel_vars["ABS"]["T"], range=(305.0, 385.0), band=1.8, lo=312.0, hi=372.0, trip=(285.0, 415.0), unit="K")
        if Y_clean_expr is not None:
            P.out("Y_clean", Y_clean_expr, range=(55.0, 102.0), band=1.5, lo=65.0, hi=99.0, unit="%")
        P.out("x_str", vessel_vars["STR"]["x"], range=(0.01, 0.55), band=0.015, lo=0.02, hi=0.45, unit="mol/mol")
        P.out("d_steam_dip_m", load_exprs["d_steam_dip"], range=(-0.20, 0.45), band=0.03, dv=True, unit="frac")
        P.out("F_gas_m", load_exprs["F_gas"], range=(1.0, 3.0), band=0.10, dv=True, unit="kg/s")
        return

    # Generic fallback for arbitrary valid user-composed MotherGraphSpecs
    f_lo, f_hi, _, f_nom, _ = primary_feed_bounds
    P.out(primary_state_name, F_primary_expr, range=(f_lo * 0.9, f_hi * 1.05), band=0.15, track=True,
          target=(f_nom * 0.75, f_nom * 1.25), lo=f_lo, hi=f_hi, trip=(0.4, f_hi * 1.3), unit="kg/s")
    v0 = topo.vessels[0]
    P.out(f"M_{v0.unit_id}", vessel_vars[v0.unit_id]["M"], range=(100.0, 460.0), band=9.0, track=True,
          target=(170.0, 340.0), lo=120.0, hi=420.0, trip=(45.0, 650.0), unit="kg")
    for v in topo.vessels:
        if v.unit_id in topo.duty_in_map or len(topo.vessels) <= 2:
            P.out(f"T_{v.unit_id}", vessel_vars[v.unit_id]["T"], range=(315.0, 425.0), band=2.0, track=True,
                  target=(335.0, 385.0), lo=320.0, hi=415.0, trip=(290.0, 455.0), unit="K")
    if P_hdr is not None:
        P.out("P_hdr", P_hdr, range=(1.5, 7.2), band=0.15, lo=2.2, hi=6.8, trip=(1.7, INF), unit="bar")
    v_last = topo.vessels[-1]
    P.out(f"x_{v_last.unit_id}", vessel_vars[v_last.unit_id]["x"], range=(0.05, 0.90), band=0.02, lo=0.10, hi=0.85, unit="mol/mol")
    for lname, lexpr in load_exprs.items():
        if lname in ("d_util_dip", "d_steam_dip"):
            P.out(f"{lname}_m", lexpr, range=(-0.20, 0.45), band=0.03, dv=True, unit="frac")
        elif lname == "T_feed":
            P.out("T_feed_m", lexpr, range=(305.0, 345.0), band=1.5, dv=True, unit="K")
        elif lname == "F_gas":
            P.out("F_gas_m", lexpr, range=(1.0, 3.0), band=0.10, dv=True, unit="kg/s")


def compile_mother_graph_to_plant(spec: MotherGraphSpec) -> Plant:
    """Compile a validated `MotherGraphSpec` into an exact-conservation symbolic `Plant` settled at t=0.

    All mass, species, enthalpy, recycle-loop, and utility-duty/pressure couplings are compiled
    directly by traversing `spec.units`, `spec.ports`, and `spec.connections` in canonical order
    (zero hardcoded unit-index routing).
    """
    topo = validate_mother_graph_spec(spec)
    Cp = float(spec.cp_kj_kg_k)
    T_ref = float(spec.t_ref_k)
    P = Plant(spec.name, dt=float(spec.dt_s), time_unit=1.0, substeps=int(spec.substeps), refresh=True)

    # Common equipment health parameters
    cap_eff = P.param("cap_eff", 1.0, 0.88, 1.12)
    k_rxn_eff = P.param("k_rxn_eff", 1.0, 0.86, 1.14)
    ua_eff = P.param("ua_eff", 1.0, 0.88, 1.12)

    # 1. Identify primary external-feed vessels & register MVs in canonical deterministic order
    primary_feed_vessels = [v for v in topo.vessels if v.params.get("external_feed") == "primary"]
    if not primary_feed_vessels:
        # Fallback for custom specs without explicit tag: source vessels with zero incoming main streams
        primary_feed_vessels = [
            v for v in topo.vessels if not any(b.dst_prefix == "in" for b in topo.vessel_in_streams[v.unit_id])
        ]
    if not primary_feed_vessels:
        raise ValueError(f"MotherGraphSpec {spec.name!r} has no external-feed vessel")

    pf0_params = primary_feed_vessels[0].params
    feed_mv_name = str(pf0_params.get("feed_mv_name", "F_feed_sp"))
    feed_state_name = str(pf0_params.get("feed_state_name", "F_feed"))
    feed_bounds = tuple(float(x) for x in pf0_params.get("feed_bounds", (2.0, 6.2, 0.25, 4.0, 8.0)))
    f_lo, f_hi, f_slew, f_nom, f_max = feed_bounds

    mv_specs_list: list[tuple[str, str, bool]] = []
    F_primary_sp = P.mv(feed_mv_name, f_lo, f_hi, f_slew, f_nom)
    mv_specs_list.append((feed_mv_name, "kg/s", True))

    feed_split_mv: Any = None
    if len(primary_feed_vessels) == 2:
        feed_split_mv = P.mv("u_split", 0.25, 0.75, 0.06, 0.50)
        mv_specs_list.append(("u_split", "frac", False))
    elif len(primary_feed_vessels) > 2:
        raise ValueError(f"Unsupported primary external_feed vessel count={len(primary_feed_vessels)} (expected 1 or 2)")

    vessel_valve_mvs: dict[str, tuple[Any, float]] = {}
    vessel_split_mvs: dict[str, Any] = {}
    for v in topo.vessels:
        ov = v.params.get("out_valve_mv")
        if ov is not None:
            mv_n, lo_v, hi_v, slew_v, nom_v, clamp_lo = ov
            mv_expr = P.mv(str(mv_n), float(lo_v), float(hi_v), float(slew_v), float(nom_v))
            vessel_valve_mvs[v.unit_id] = (mv_expr, float(clamp_lo))
            mv_specs_list.append((str(mv_n), "frac", False))
        smv = v.params.get("split_mv")
        if smv is not None:
            mv_n, lo_v, hi_v, slew_v, nom_v = smv
            mv_expr = P.mv(str(mv_n), float(lo_v), float(hi_v), float(slew_v), float(nom_v))
            vessel_split_mvs[v.unit_id] = mv_expr
            mv_specs_list.append((str(mv_n), "frac", False))

    hdr_mvs: dict[str, list[Any]] = {}
    for hdr in topo.utility_headers:
        duty_ports = [pt for pt in hdr.ports if pt.kind == PortKind.DUTY_KW and pt.direction == "out"]
        mv_names = hdr.params.get("mv_names", tuple(f"u_util_{i}" for i in range(len(duty_ports))))
        mv_bounds = hdr.params.get("mv_bounds", ((0.12, 0.92, 0.08, 0.50),) * len(duty_ports))
        mvs_h: list[Any] = []
        for i in range(len(duty_ports)):
            lo_v, hi_v, slew_v, nom_v = mv_bounds[i]
            mv_n = str(mv_names[i])
            mvs_h.append(P.mv(mv_n, float(lo_v), float(hi_v), float(slew_v), float(nom_v)))
            mv_specs_list.append((mv_n, "frac", False))
        hdr_mvs[hdr.unit_id] = mvs_h

    # 2. Register exogenous loads
    has_absorber = any(v.unit_kind == "absorber_stage" for v in topo.vessels)
    dip_name = (
        str(topo.utility_headers[0].params.get("dip_load_name", "d_util_dip"))
        if topo.utility_headers
        else "d_util_dip"
    )
    load_exprs: dict[str, Any] = {}
    d_util_dip = P.load(dip_name, 0.0, -0.15, 0.35, measured=True)
    load_exprs[dip_name] = d_util_dip
    if has_absorber:
        F_gas = P.load("F_gas", 2.0, 1.3, 2.7, measured=True)
        y_gas_in = P.load("y_gas_in", 0.42, 0.30, 0.54, measured=False)
        load_exprs["F_gas"] = F_gas
        load_exprs["y_gas_in"] = y_gas_in
        T_feed_expr: Any = float(pf0_params.get("T_ext_fixed", 315.0))
        x_feed_expr: Any = float(pf0_params.get("x_ext_fixed", 0.02))
    else:
        F_gas = None
        y_gas_in = None
        T_feed_expr = P.load("T_feed", 325.0, 310.0, 340.0, measured=True)
        x_feed_expr = P.load("x_feed", 0.72, 0.58, 0.86, measured=False)
        load_exprs["T_feed"] = T_feed_expr
        load_exprs["x_feed"] = x_feed_expr

    # 3. Built-in explicit PI primary flow loop
    F_primary, _ = _build_builtin_flow_pi(
        P, sp_expr=F_primary_sp, state_name=feed_state_name, F_nom=f_nom, F_max=f_max, ti_s=spec.inner_ti_s
    )

    # 4. Compile all utility headers and publish their output ports into `port_exprs`
    port_exprs: dict[tuple[str, str], Any] = {}
    hdr_vars: dict[str, dict[str, Any]] = {}
    util_flows_all: list[Any] = []
    util_tots_all: list[Any] = []
    for hdr in topo.utility_headers:
        duty_ports = [pt for pt in hdr.ports if pt.kind == PortKind.DUTY_KW and pt.direction == "out"]
        P_hdr, F_u_tot, F_u_list, Q_u_list = _build_utility_header_exprs(
            hdr, hdr_mvs[hdr.unit_id], d_util_dip, cap_eff
        )
        port_exprs[(hdr.unit_id, "header_pressure")] = P_hdr
        port_exprs[(hdr.unit_id, "total_flow")] = F_u_tot
        for i, dp in enumerate(duty_ports):
            port_exprs[(hdr.unit_id, dp.port_name)] = Q_u_list[i]
            flow_pname = "flow_" + dp.port_name[len("duty_") :]
            port_exprs[(hdr.unit_id, flow_pname)] = F_u_list[i]
        hdr_vars[hdr.unit_id] = {
            "P_hdr": P_hdr,
            "F_u_tot": F_u_tot,
            "F_u_list": F_u_list,
            "Q_u_list": Q_u_list,
        }
        util_flows_all.extend(F_u_list)
        util_tots_all.append(F_u_tot)

    # 5. Create extensive states (M, S, E) and hydraulic outlets for all vessels; publish vessel out-ports
    vessel_vars: dict[str, dict[str, Any]] = {}
    mass_states: list[str] = []
    species_states: list[str] = []
    energy_states: list[str] = []

    for v in topo.vessels:
        pr = v.params
        M_v, S_v, E_v, x_v, T_v, _ = _add_vessel_states(
            P,
            v.unit_id,
            float(pr["M_nom"]),
            float(pr.get("x_guess", 0.55)),
            float(pr.get("T_guess", 345.0)),
            Cp,
            T_ref,
        )
        P_v = float(pr["P_base"]) + float(pr["k_head"]) * (M_v / float(pr["M_nom"]))
        if v.unit_id in vessel_valve_mvs:
            mv_e, cl_lo = vessel_valve_mvs[v.unit_id]
            valve_open = clamp(mv_e, cl_lo, 1.0)
        else:
            valve_open = float(pr.get("valve_nom", 0.90))
        F_out_v = float(pr["Cv"]) * valve_open * sqrt(maximum(P_v - 1.0, 0.05))
        port_exprs[(v.unit_id, "out_flow")] = F_out_v
        port_exprs[(v.unit_id, "out_temp")] = T_v
        port_exprs[(v.unit_id, "out_comp")] = x_v
        port_exprs[(v.unit_id, "inventory")] = M_v
        port_exprs[(v.unit_id, "pressure")] = P_v
        vessel_vars[v.unit_id] = {
            "M": M_v,
            "S": S_v,
            "E": E_v,
            "x": x_v,
            "T": T_v,
            "P": P_v,
            "F_out": F_out_v,
            "F_prod": 0.0,
            "has_prod": False,
        }
        mass_states.append(f"M_{v.unit_id}")
        species_states.append(f"S_{v.unit_id}")
        energy_states.append(f"E_{v.unit_id}")

    # 6. Resolve every vessel-outgoing material stream bundle strictly from `topo.vessel_out_streams`
    stream_flux: dict[_StreamBundle, tuple[Any, Any, Any]] = {}
    for v in topo.vessels:
        v_out_bundles = topo.vessel_out_streams[v.unit_id]
        F_out_v = port_exprs[(v.unit_id, "out_flow")]
        x_out_v = port_exprs[(v.unit_id, "out_comp")]
        T_out_v = port_exprs[(v.unit_id, "out_temp")]
        if v.unit_id in vessel_split_mvs:
            sf_v = clamp(vessel_split_mvs[v.unit_id], 0.15, 0.85)
            non_rec = [b for b in v_out_bundles if not b.is_recycle]
            rec_out = [b for b in v_out_bundles if b.is_recycle]
            rec_frac_sum = sum(b.split_frac for b in rec_out)
            rem_main = max(0.0, 1.0 - rec_frac_sum)
            stream_flux[non_rec[0]] = (sf_v * rem_main * F_out_v, x_out_v, T_out_v)
            stream_flux[non_rec[1]] = ((1.0 - sf_v) * rem_main * F_out_v, x_out_v, T_out_v)
            for rb in rec_out:
                stream_flux[rb] = (rb.split_frac * F_out_v, x_out_v, T_out_v)
            vessel_vars[v.unit_id]["F_prod"] = 0.0
            vessel_vars[v.unit_id]["has_prod"] = False
        else:
            f_int = 0.0
            for b in v_out_bundles:
                stream_flux[b] = (b.split_frac * F_out_v, x_out_v, T_out_v)
                f_int += b.split_frac
            f_ext = max(0.0, 1.0 - f_int)
            if f_ext > 1e-12:
                vessel_vars[v.unit_id]["F_prod"] = (F_out_v if abs(f_ext - 1.0) <= 1e-12 else f_ext * F_out_v)
                vessel_vars[v.unit_id]["has_prod"] = True
            else:
                vessel_vars[v.unit_id]["F_prod"] = 0.0
                vessel_vars[v.unit_id]["has_prod"] = False

    # 7. Compile every recycle_pipe strictly from its connected incoming/outgoing stream bundles
    rec_diag: dict[str, Any] = {}
    for rp in topo.recycle_pipes:
        in_b = topo.pipe_in_stream[rp.unit_id]
        out_b = topo.pipe_out_stream[rp.unit_id]
        F_rec_in, x_rec_in, T_rec_in = stream_flux[in_b]
        n_cells = int(rp.params.get("n_cells", 2))
        delay_s = in_b.transport_delay_s if in_b.transport_delay_s > 0.0 else float(rp.params.get("transport_delay_s", spec.recycle_delay_s))
        f_rec_nom = float(rp.params.get("F_rec_nom", max(0.4, in_b.split_frac * f_nom)))
        x_g = float(rp.params.get("x_guess", 0.50))
        T_g = float(rp.params.get("T_guess", 350.0))
        _, _, x_rec_out, T_rec_out, _ = _add_recycle_pipe_states(
            P,
            rp.unit_id,
            F_rec_in,
            x_rec_in,
            T_rec_in,
            F_rec_nom=f_rec_nom,
            delay_s=delay_s,
            n_cells=n_cells,
            x_guess=x_g,
            T_guess=T_g,
            Cp=Cp,
            T_ref=T_ref,
        )
        port_exprs[(rp.unit_id, "out_flow")] = F_rec_in
        port_exprs[(rp.unit_id, "out_temp")] = T_rec_out
        port_exprs[(rp.unit_id, "out_comp")] = x_rec_out
        stream_flux[out_b] = (F_rec_in, x_rec_out, T_rec_out)
        species_states.extend(f"S_{rp.unit_id}_{c}" for c in range(n_cells))
        energy_states.extend(f"E_{rp.unit_id}_{c}" for c in range(n_cells))
        rec_diag["F_rec"] = F_rec_in
        rec_diag["T_rec_out"] = T_rec_out

    # 8. Assemble external boundary feed expressions per vessel
    ext_feed_map: dict[str, tuple[Any, Any, Any]] = {}
    if len(primary_feed_vessels) == 2:
        sf_feed = clamp(feed_split_mv, 0.15, 0.85)
        ext_feed_map[primary_feed_vessels[0].unit_id] = (sf_feed * F_primary, x_feed_expr, T_feed_expr)
        ext_feed_map[primary_feed_vessels[1].unit_id] = ((1.0 - sf_feed) * F_primary, x_feed_expr, T_feed_expr)
    else:
        ext_feed_map[primary_feed_vessels[0].unit_id] = (F_primary, x_feed_expr, T_feed_expr)

    for v in topo.vessels:
        if v.params.get("external_feed") == "fixed":
            ext_feed_map[v.unit_id] = (
                float(v.params["F_ext_fixed"]),
                float(v.params["x_ext_fixed"]),
                float(v.params["T_ext_fixed"]),
            )

    # 9. Assemble exact Mass, Species, and Energy ODEs for EVERY vessel strictly from incoming connections!
    F_ext_in_terms: list[Any] = []
    F_ext_out_terms: list[Any] = []
    S_ext_in_terms: list[Any] = []
    S_ext_out_terms: list[Any] = []
    R_tot_terms: list[Any] = []
    E_ext_in_terms: list[Any] = []
    E_ext_out_terms: list[Any] = []
    Q_tot_terms: list[Any] = []
    Y_clean_expr: Any = None

    for v in topo.vessels:
        uid = v.unit_id
        pr = v.params
        vv = vessel_vars[uid]
        M_v, S_v, E_v, x_v, T_v, F_out_v = vv["M"], vv["S"], vv["E"], vv["x"], vv["T"], vv["F_out"]

        m_in_terms: list[Any] = []
        s_in_terms: list[Any] = []
        e_in_terms: list[Any] = []

        # External boundary feed (if any)
        if uid in ext_feed_map:
            F_ef, x_ef, T_ef = ext_feed_map[uid]
            m_in_terms.append(F_ef)
            s_in_terms.append(F_ef * x_ef)
            e_in_terms.append(F_ef * Cp * (T_ef - T_ref))
            F_ext_in_terms.append(F_ef)
            S_ext_in_terms.append(F_ef * x_ef)
            E_ext_in_terms.append(F_ef * Cp * (T_ef - T_ref))

        # Incoming internal & recycle material streams traversed from `spec.connections`
        for b in topo.vessel_in_streams[uid]:
            F_b, x_b, T_b = stream_flux[b]
            m_in_terms.append(F_b)
            s_in_terms.append(F_b * x_b)
            e_in_terms.append(F_b * Cp * (T_b - T_ref))

        # Incoming utility DUTY_KW & PRESSURE_BAR traversed from `spec.connections`
        if uid in topo.duty_in_map:
            c_duty = topo.duty_in_map[uid]
            Q_util_v: Any = port_exprs[(c_duty.src_unit, c_duty.src_port)]
            if uid in topo.press_in_map:
                c_press = topo.press_in_map[uid]
                _ = port_exprs[(c_press.src_unit, c_press.src_port)]
        else:
            Q_util_v = None

        dM_in = _sum_exprs(m_in_terms)
        dS_in = _sum_exprs(s_in_terms)
        dE_in = _sum_exprs(e_in_terms)

        if v.unit_kind == "cstr_vessel":
            R_v, Qr_v = _reaction_terms(S_v, T_v, k_rxn=float(pr["k_rxn"]), dH_rxn=float(pr["dH_rxn"]), k_eff=k_rxn_eff)
            Qa_v = float(pr["ua_amb"]) * ua_eff * (T_v - T_AMB_K)
            P.der(M_v, dM_in - F_out_v)
            P.der(S_v, dS_in - F_out_v * x_v + R_v)
            e_rhs = dE_in - F_out_v * Cp * (T_v - T_ref) + Qr_v - Qa_v
            if Q_util_v is not None:
                e_rhs = e_rhs + Q_util_v
                Q_tot_terms.append(Q_util_v)
            P.der(E_v, e_rhs)
            R_tot_terms.append(R_v)
            Q_tot_terms.append(Qr_v - Qa_v)

        elif v.unit_kind == "absorber_stage":
            assert F_gas is not None and y_gas_in is not None
            x_eq_abs = clamp(0.18 + 0.65 * y_gas_in - 0.0022 * (T_v - 325.0), 0.08, 0.85)
            F_solute_abs = maximum(float(pr["k_abs"]) * F_gas * M_v * (x_eq_abs - x_v), 0.0)
            R_side, Q_side = _reaction_terms(
                S_v, T_v, k_rxn=float(pr["k_side"]), dH_rxn=float(pr["dH_side"]), k_eff=k_rxn_eff, T_rxn_ref=330.0
            )
            Q_abs_exo = (-float(pr["dH_abs"])) * F_solute_abs + Q_side
            Q_abs_cool = float(pr["ua_cool"]) * ua_eff * (T_v - float(pr["T_cool"]))

            P.der(M_v, dM_in + F_solute_abs - F_out_v)
            P.der(S_v, dS_in + F_solute_abs - F_out_v * x_v + R_side)
            e_rhs = (
                dE_in
                + F_solute_abs * Cp * (T_v - T_ref)
                - F_out_v * Cp * (T_v - T_ref)
                + Q_abs_exo
                - Q_abs_cool
            )
            if Q_util_v is not None:
                e_rhs = e_rhs + Q_util_v
                Q_tot_terms.append(Q_util_v)
            P.der(E_v, e_rhs)

            F_ext_in_terms.append(F_solute_abs)
            S_ext_in_terms.append(F_solute_abs)
            E_ext_in_terms.append(F_solute_abs * Cp * (T_v - T_ref))
            R_tot_terms.append(R_side)
            Q_tot_terms.append(Q_abs_exo - Q_abs_cool)

            # Physical non-minimum-phase gas recovery indicator
            u_rich_e = vessel_valve_mvs[uid][0] if uid in vessel_valve_mvs else 0.55
            Y_lag = P.state("Y_recov_lag", 82.0, lo=30.0, hi=105.0, scale=10.0)
            P.der(Y_lag, (82.0 + 30.0 * (x_eq_abs - x_v) - 0.35 * (T_v - 330.0) + 18.0 * (u_rich_e - 0.55) - Y_lag) / 55.0)
            Y_clean_expr = Y_lag - 7.5 * (u_rich_e - 0.55)

        elif v.unit_kind == "stripper_reboiler":
            strip_t = exp(clamp(-2200.0 * (1.0 / maximum(T_v, 280.0) - 1.0 / 365.0), -3.5, 3.5))
            F_solute_strip = float(pr["k_strip"]) * k_rxn_eff * maximum(S_v, 0.0) * strip_t
            Q_strip_lat = float(pr["dH_vap"]) * F_solute_strip
            Qa_str = float(pr["ua_amb"]) * ua_eff * (T_v - T_AMB_K)

            P.der(M_v, dM_in - F_solute_strip - F_out_v)
            P.der(S_v, dS_in - F_solute_strip - F_out_v * x_v)
            e_rhs = (
                dE_in
                - F_solute_strip * Cp * (T_v - T_ref)
                - F_out_v * Cp * (T_v - T_ref)
                - Q_strip_lat
                - Qa_str
            )
            if Q_util_v is not None:
                e_rhs = e_rhs + Q_util_v
                Q_tot_terms.append(Q_util_v)
            P.der(E_v, e_rhs)

            F_ext_out_terms.append(F_solute_strip)
            S_ext_out_terms.append(F_solute_strip)
            E_ext_out_terms.append(F_solute_strip * Cp * (T_v - T_ref))
            Q_tot_terms.append(-Q_strip_lat - Qa_str)
        else:
            raise ValueError(f"Unsupported vessel unit_kind={v.unit_kind!r}")

        # External product stream leaving this vessel (fraction not routed internally)
        if vv["has_prod"]:
            F_p = vv["F_prod"]
            F_ext_out_terms.append(F_p)
            S_ext_out_terms.append(F_p * x_v)
            E_ext_out_terms.append(F_p * Cp * (T_v - T_ref))

    cons_exprs: dict[str, Any] = {
        "F_ext_in": _sum_exprs(F_ext_in_terms),
        "F_ext_out": _sum_exprs(F_ext_out_terms),
        "S_ext_in": _sum_exprs(S_ext_in_terms),
        "S_ext_out": _sum_exprs(S_ext_out_terms),
        "R_tot": _sum_exprs(R_tot_terms),
        "E_ext_in": _sum_exprs(E_ext_in_terms),
        "E_ext_out": _sum_exprs(E_ext_out_terms),
        "Q_tot": _sum_exprs(Q_tot_terms),
        "F_util_sum": _sum_exprs(util_flows_all),
        "F_util_tot": _sum_exprs(util_tots_all),
        **rec_diag,
    }

    _register_mother_graph_outputs(
        P,
        spec,
        topo,
        F_primary_expr=F_primary,
        primary_state_name=feed_state_name,
        primary_feed_bounds=feed_bounds,
        vessel_vars=vessel_vars,
        hdr_vars=hdr_vars,
        load_exprs=load_exprs,
        Y_clean_expr=Y_clean_expr,
    )

    pcaps = _stamp_port_capabilities(P, tuple(mv_specs_list))
    op_report = _settle_plant_operating_point(P)

    # Store conservation probe info on the Plant object (read-only metadata)
    P._mother_conservation = {  # type: ignore[attr-defined]
        "mass_states": tuple(mass_states),
        "species_states": tuple(species_states),
        "energy_states": tuple(energy_states),
        "exprs": cons_exprs,
        "cp_kj_kg_k": Cp,
        "t_ref_k": T_ref,
    }
    P.meta = {
        "mother_graph_schema": "hflash-mother-graph/1.0",
        "mother_family": spec.mother_family,
        "topology": spec.topology,
        "split": spec.split,
        "topology_signature": spec.topology_signature(),
        "has_recycle_loop": spec.has_recycle_loop,
        "recycle_ratio": float(spec.recycle_ratio),
        "recycle_delay_s": float(spec.recycle_delay_s),
        "has_shared_utility_bottleneck": spec.has_shared_utility_bottleneck,
        "utility_cap_kg_s": float(spec.utility_cap_kg_s),
        "dt_s": float(spec.dt_s),
        "units": [u.unit_id for u in topo.ordered_units],
        "unit_kinds": {u.unit_id: u.unit_kind for u in topo.ordered_units},
        "dimensional_ports": [
            {
                "unit_id": pt.unit_id,
                "port_name": pt.port_name,
                "kind": pt.kind.value,
                "direction": pt.direction,
                "si_unit": pt.si_unit,
            }
            for u in topo.ordered_units
            for pt in u.ports
        ],
        "connections": [
            {
                "src": f"{c.src_unit}.{c.src_port}",
                "dst": f"{c.dst_unit}.{c.dst_port}",
                "kind": c.kind.value,
                "is_recycle": bool(c.is_recycle),
                "recycle_ratio": float(c.recycle_ratio),
                "transport_delay_s": float(c.transport_delay_s),
            }
            for c in topo.ordered_conns
        ],
        "operating_point": op_report,
        "port_capabilities": pcaps,
        "conservation_spec": {
            "mass_states": list(mass_states),
            "species_states": list(species_states),
            "energy_states": list(energy_states),
            "exact_internal_conservation": True,
        },
    }
    return P


# ---------------------------------------------------------------------------
# 6. Exact Conservation Verification (Instantaneous + Integrated Rollout)
# ---------------------------------------------------------------------------
def audit_mother_graph_conservation(
    spec_or_name: Union[MotherGraphSpec, str],
    *,
    steps: int = 40,
    substeps: int = 8,
    mv_delta: Optional[Sequence[float]] = None,
    util_dip: float = 0.12,
) -> dict[str, Any]:
    """Audit t=0 equilibrium, instantaneous ODE balances, and integrated rollout mass/species/energy conservation."""
    spec = build_mother_graph_spec(spec_or_name) if isinstance(spec_or_name, str) else spec_or_name
    P = compile_mother_graph_to_plant(spec)
    cinfo = P._mother_conservation  # type: ignore[attr-defined]
    exprs: dict[str, Any] = cinfo["exprs"]

    # Build a temporary probe Plant sharing identical ODEs with conservation flux outputs appended
    P_probe = copy.copy(P)
    probe_keys = list(exprs.keys())
    P_probe.ys = [
        dict(name=k, node=(v.i if hasattr(v, "i") else P.g.const(float(v))))
        for k, v in exprs.items()
    ]
    P_probe._tab = {}

    M = Mech([P], n=1, dtype=torch.float64)
    M_probe = Mech([P_probe], n=1, dtype=torch.float64)

    x_names = [s["name"] for s in P.xs]
    m_idx = [x_names.index(nm) for nm in cinfo["mass_states"]]
    s_idx = [x_names.index(nm) for nm in cinfo["species_states"]]
    e_idx = [x_names.index(nm) for nm in cinfo["energy_states"]]
    pk_idx = {k: i for i, k in enumerate(probe_keys)}

    x = M.x0.clone()
    w = M.wnom.clone()
    p = M.pnom.clone()

    # Check t=0 equilibrium residual before any perturbation
    f0 = M.f(x, w, p)
    init_rhs_max = float(f0.abs().max().item())
    init_rhs_scaled = float((f0 / M.xscale).abs().max().item())

    # Apply realistic step excitation on MVs + utility supply dip for dynamic transient audit
    mv_indices = [i for i, wd in enumerate(P.ws) if wd["kind"] == "mv"]
    load_indices = [i for i, wd in enumerate(P.ws) if wd["kind"] == "load"]
    if mv_delta is None:
        deltas = [0.25, 0.08, 0.10, -0.07]
    else:
        deltas = [float(v) for v in mv_delta]
    w_step = w.clone()
    for pos, wi in enumerate(mv_indices):
        if pos < len(deltas):
            lo_w, hi_w = float(P.ws[wi]["lo"]), float(P.ws[wi]["hi"])
            w_step[0, wi] = max(lo_w, min(hi_w, float(w[0, wi].item()) + deltas[pos]))
    if load_indices:
        # First load is d_util_dip / d_steam_dip
        wi_dip = load_indices[0]
        w_step[0, wi_dip] = max(float(P.ws[wi_dip]["lo"]), min(float(P.ws[wi_dip]["hi"]), float(util_dip)))

    # Integrate with sub-stepped flux quadrature (matching ROS2 substeps) for high-precision integral audit
    dt_full = float(spec.dt_s)
    n_q = max(4, int(substeps))
    h_q = dt_full / float(n_q)

    # Create a fine-step Mech with dt = h_q for exact synchronized quadrature & trajectory recording
    P_fine = copy.copy(P)
    P_fine.dt = h_q
    P_fine.substeps = 2
    P_fine._tab = {}
    M_fine = Mech([P_fine], n=1, dtype=torch.float64)

    max_mass_inst = 0.0
    max_spec_inst = 0.0
    max_ener_inst = 0.0
    max_util_inst = 0.0
    any_nonfinite = False

    M_init = float(x[0, m_idx].sum().item())
    S_init = float(x[0, s_idx].sum().item())
    E_init = float(x[0, e_idx].sum().item())

    int_mass_net = 0.0
    int_spec_net = 0.0
    int_ener_net = 0.0
    int_mass_scale = 0.0
    int_spec_scale = 0.0
    int_ener_scale = 0.0

    def _eval_flux(xv: torch.Tensor, wv: torch.Tensor) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        fv = M.f(xv, wv, p)[0]
        yv = M_probe.y(xv, wv, p)[0]
        dM = float(fv[m_idx].sum().item())
        dS = float(fv[s_idx].sum().item())
        dE = float(fv[e_idx].sum().item())
        f_in = float(yv[pk_idx["F_ext_in"]].item())
        f_out = float(yv[pk_idx["F_ext_out"]].item())
        s_in = float(yv[pk_idx["S_ext_in"]].item())
        s_out = float(yv[pk_idx["S_ext_out"]].item())
        r_tot = float(yv[pk_idx["R_tot"]].item())
        e_in = float(yv[pk_idx["E_ext_in"]].item())
        e_out = float(yv[pk_idx["E_ext_out"]].item())
        q_tot = float(yv[pk_idx["Q_tot"]].item())
        u_sum = float(yv[pk_idx["F_util_sum"]].item())
        u_tot = float(yv[pk_idx["F_util_tot"]].item())
        m_rhs = f_in - f_out
        s_rhs = s_in - s_out + r_tot
        e_rhs = e_in - e_out + q_tot
        m_err = abs(dM - m_rhs) / max(abs(f_in) + abs(f_out), 1.0)
        s_err = abs(dS - s_rhs) / max(abs(s_in) + abs(s_out) + abs(r_tot), 1.0)
        e_err = abs(dE - e_rhs) / max(abs(e_in) + abs(e_out) + abs(q_tot), 1.0)
        u_err = abs(u_sum - u_tot) / max(abs(u_tot), 1.0)
        return m_rhs, s_rhs, e_rhs, abs(f_in), abs(s_in), abs(e_in) + abs(q_tot), m_err, s_err, e_err, u_err

    prev_fl = _eval_flux(x, w_step)
    for _ in range(int(steps)):
        for _q in range(n_q):
            x = M_fine.advance(x, w_step, p, substeps=2, refresh=True)
            if not bool(torch.isfinite(x).all()):
                any_nonfinite = True
                break
            cur_fl = _eval_flux(x, w_step)
            int_mass_net += 0.5 * (prev_fl[0] + cur_fl[0]) * h_q
            int_spec_net += 0.5 * (prev_fl[1] + cur_fl[1]) * h_q
            int_ener_net += 0.5 * (prev_fl[2] + cur_fl[2]) * h_q
            int_mass_scale += 0.5 * (prev_fl[3] + cur_fl[3]) * h_q
            int_spec_scale += 0.5 * (prev_fl[4] + cur_fl[4]) * h_q
            int_ener_scale += 0.5 * (prev_fl[5] + cur_fl[5]) * h_q
            max_mass_inst = max(max_mass_inst, cur_fl[6])
            max_spec_inst = max(max_spec_inst, cur_fl[7])
            max_ener_inst = max(max_ener_inst, cur_fl[8])
            max_util_inst = max(max_util_inst, cur_fl[9])
            prev_fl = cur_fl
        if any_nonfinite:
            break

    M_end = float(x[0, m_idx].sum().item())
    S_end = float(x[0, s_idx].sum().item())
    E_end = float(x[0, e_idx].sum().item())

    mass_int_rel = abs((M_end - M_init) - int_mass_net) / max(M_init, int_mass_scale, 1.0)
    spec_int_rel = abs((S_end - S_init) - int_spec_net) / max(S_init, int_spec_scale, 1.0)
    ener_int_rel = abs((E_end - E_init) - int_ener_net) / max(abs(E_init), int_ener_scale, 1.0)

    return {
        "graph_name": spec.name,
        "topology": spec.topology,
        "split": spec.split,
        "steps": int(steps),
        "init_rhs_max_abs": init_rhs_max,
        "init_rhs_scaled": init_rhs_scaled,
        "mass_inst_rel_err": max_mass_inst,
        "species_inst_rel_err": max_spec_inst,
        "energy_inst_rel_err": max_ener_inst,
        "utility_split_rel_err": max_util_inst,
        "mass_int_rel_err": mass_int_rel,
        "species_int_rel_err": spec_int_rel,
        "energy_int_rel_err": ener_int_rel,
        "zero_nonfinite": not any_nonfinite,
        "passed": (
            (not any_nonfinite)
            and (init_rhs_scaled < 1e-6)
            and (max_mass_inst < 1e-10)
            and (max_spec_inst < 1e-10)
            and (max_ener_inst < 1e-10)
            and (max_util_inst < 1e-10)
            and (mass_int_rel < 1e-4)
            and (spec_int_rel < 1e-4)
            and (ener_int_rel < 1e-4)
        ),
    }


# ---------------------------------------------------------------------------
# 7. ProcessBatch & HflashWorkOrder Compilation with Unified Event Clock
# ---------------------------------------------------------------------------
def _resolve_index(target: Union[int, str], names: Sequence[str], kind_label: str) -> int:
    if isinstance(target, int):
        if 0 <= target < len(names):
            return int(target)
        raise IndexError(f"{kind_label} index {target} out of range 0..{len(names) - 1}")
    t_str = str(target)
    for idx, nm in enumerate(names):
        if nm == t_str:
            return idx
    raise KeyError(f"Unknown {kind_label} target {target!r}; available={list(names)}")


def _apply_unified_event_clock_to_batch(
    batch: ProcessBatch,
    clock: UnifiedEventClock,
    plant: Plant,
) -> tuple[ProcessBatch, Optional[list[list[dict[str, Any]]]], Optional[ReadbackSpec]]:
    """Apply `UnifiedEventClock` process events, `FaultSpec`, `AuthScheduleSpec` spec, and `ReadbackSpec`."""
    timeline = clock.compile_timeline()
    n = batch.n
    dev = batch.device
    dt = batch.dtype
    row_names = list(batch.row_names)
    mv_names = list(batch.mv_names)
    load_names = [w["name"] for w in plant.ws if w["kind"] == "load"]

    out = copy.copy(batch)
    out.meta = dict(batch.meta)

    # 1. Process segment events: setpoint_step, utility_dip, feed_disturbance
    proc_events = [ev for ev in timeline if ev["kind"] in ("setpoint_step", "utility_dip", "feed_disturbance")]
    if proc_events:
        # Build chronological segment boundaries starting at k=0
        change_ticks = sorted({int(ev["k0"]) for ev in proc_events if int(ev["k0"]) > 0})
        # Also handle finite-duration dips/disturbances returning to nominal at k0 + dur_ticks
        for ev in proc_events:
            if ev["kind"] in ("utility_dip", "feed_disturbance") and int(ev["dur_ticks"]) > 0:
                end_k = int(ev["k0"]) + int(ev["dur_ticks"])
                if end_k > 0:
                    change_ticks.append(end_k)
        seg_ticks = [0] + sorted(set(change_ticks))
        nseg_new = len(seg_ticks)

        P0 = view_fields(batch.P[:, 0], batch.lay)
        T0 = view_fields(batch.T[:, 0], batch.tlay)
        P_fields = tuple(batch.lay.keys())
        T_fields = tuple(batch.tlay.keys())
        P_segs: list[torch.Tensor] = []
        T_segs: list[torch.Tensor] = []
        kinds_new = torch.full((n, nseg_new), -1, dtype=torch.long, device=dev)
        ramp_new = torch.zeros((n, nseg_new), dtype=dt, device=dev)

        pm = batch.meta.get("phys_map")
        for s_i, tk in enumerate(seg_ticks):
            p_cur = {k: v.clone() for k, v in P0.items()}
            t_cur = {k: v.clone() for k, v in T0.items()}
            # Apply cumulative setpoint steps with k0 <= tk, and active dips/disturbances covering tk
            for ev in proc_events:
                k0 = int(ev["k0"])
                dur_k = int(ev["dur_ticks"])
                if ev["kind"] == "setpoint_step" and k0 <= tk:
                    r_idx = _resolve_index(ev["target"] if ev["target"] is not None else 0, row_names, "CV")
                    mag = float(ev["magnitude"])
                    # Magnitude interpreted as normalized delta (or physical delta if > 1.5 and phys_map exists)
                    if abs(mag) > 1.5 and pm is not None and "cv_scale" in pm:
                        sc = float(pm["cv_scale"][0, r_idx].item())
                        delta_n = mag / max(sc, 1e-6)
                    else:
                        delta_n = mag
                    t_cur["tgt"][:, r_idx] = (t_cur["tgt"][:, r_idx] + delta_n).clamp(0.05, 0.95)
                    t_cur["rtgt"][:, r_idx] = t_cur["tgt"][:, r_idx].clone()
                    if k0 == tk:
                        kinds_new[:, s_i] = 1
                        ramp_new[:, s_i] = float(ev["ramp_ticks"])
                elif ev["kind"] in ("utility_dip", "feed_disturbance"):
                    is_on = (tk >= k0) and (dur_k <= 0 or tk < k0 + dur_k)
                    if is_on and batch.ndq > 0:
                        if ev["target"] is None:
                            d_idx = 0 if ev["kind"] == "utility_dip" else min(1, batch.ndq - 1)
                        elif isinstance(ev["target"], int):
                            d_idx = max(0, min(batch.ndq - 1, int(ev["target"])))
                        else:
                            d_idx = load_names.index(str(ev["target"])) if str(ev["target"]) in load_names else 0
                            d_idx = max(0, min(batch.ndq - 1, d_idx))
                        p_cur["dlev"][:, d_idx] = (p_cur["dlev"][:, d_idx] + float(ev["magnitude"])).clamp(-1.5, 1.5)
                        if k0 == tk:
                            kinds_new[:, s_i] = 2
            P_segs.append(flatten_fields(p_cur, P_fields))
            T_segs.append(flatten_fields(t_cur, T_fields))

        out.P = torch.stack(P_segs, dim=1)
        out.T = torch.stack(T_segs, dim=1)
        out.seg_k = torch.tensor(seg_ticks, dtype=torch.long, device=dev)[None, :].expand(n, nseg_new).contiguous()
        out.kinds = kinds_new
        out.ramp = ramp_new
        out.hold_k = out.seg_k.clone()
        out.settled_k = out.seg_k.clone()
        out.nseg = nseg_new
        if out.mech_groups:
            new_mgs = []
            for g in out.mech_groups:
                g_copy = copy.copy(g)
                g_copy.P = g.P[:, :1, :].expand(g.P.shape[0], nseg_new, g.P.shape[2]).contiguous().clone()
                new_mgs.append(g_copy)
            out.mech_groups = new_mgs
        if nseg_new > 1:
            out.k_first = torch.zeros(n, dtype=torch.long, device=dev)

    # 2. Declarative FaultSpec events on the exact same tick clock
    fault_evs = [ev for ev in timeline if ev["kind"] == "fault"]
    if fault_evs:
        f_specs: list[FaultSpec] = []
        for ev in fault_evs:
            fkind = str(ev["fault_kind"])
            k0 = int(ev["k0"])
            dur_k = max(1, int(ev["dur_ticks"]))
            if fkind in ("stick", "slew_degrade"):
                mv_i = _resolve_index(ev["target"] if ev["target"] is not None else 0, mv_names, "MV")
                f_specs.append(
                    FaultSpec.from_single(
                        batch_size=n,
                        ncv=batch.ncv,
                        nmv=batch.nmv,
                        kind=fkind,
                        k0=k0,
                        dur=dur_k,
                        mv_idx=mv_i,
                        param=float(ev["magnitude"]),
                        flagged=bool(ev["flagged"]),
                        device=dev,
                        dtype=dt,
                    )
                )
            else:
                r_i = _resolve_index(ev["target"] if ev["target"] is not None else 0, row_names, "CV")
                f_specs.append(
                    FaultSpec.from_single(
                        batch_size=n,
                        ncv=batch.ncv,
                        nmv=batch.nmv,
                        kind=fkind,
                        k0=k0,
                        dur=dur_k,
                        row_idx=r_i,
                        param=float(ev["magnitude"]),
                        flagged=bool(ev["flagged"]),
                        device=dev,
                        dtype=dt,
                    )
                )
        combined = f_specs[0] if len(f_specs) == 1 else FaultSpec.combine(f_specs)
        if out.faults is not None:
            combined = FaultSpec.combine([out.faults, combined])
        out = out.with_faults(combined)

    # 3. AuthScheduleSpec events (`auth_revoke` / `local_manual`) on the exact same tick clock
    auth_evs = [ev for ev in timeline if ev["kind"] in ("auth_revoke", "local_manual")]
    auth_events_per_unit: Optional[list[list[dict[str, Any]]]] = None
    if auth_evs:
        unit_ev_list: list[dict[str, Any]] = []
        for ev in auth_evs:
            raw_t = ev["target"]
            if raw_t is None:
                mvs = list(range(batch.nmv))
            elif isinstance(raw_t, (list, tuple)):
                mvs = [_resolve_index(x, mv_names, "MV") for x in raw_t]
            else:
                mvs = [_resolve_index(raw_t, mv_names, "MV")]
            unit_ev_list.append(
                {
                    "kind": "local_manual" if ev["kind"] == "local_manual" else "revoke",
                    "k0": int(ev["k0"]),
                    "dur": max(1, int(ev["dur_ticks"])),
                    "mv_indices": mvs,
                }
            )
        auth_events_per_unit = [copy.deepcopy(unit_ev_list) for _ in range(n)]

    # 4. ReadbackSpec aligned to the exact same tick clock
    rb_spec: Optional[ReadbackSpec] = None
    if clock.readback_modes or clock.readback_delay_s or clock.readback_stale_period_s:
        modes_row: list[str] = ["normal"] * batch.nmv
        delays_row: list[int] = [0] * batch.nmv
        stales_row: list[int] = [0] * batch.nmv
        for key, mode_v in clock.readback_modes.items():
            j = _resolve_index(key, mv_names, "MV")
            modes_row[j] = str(mode_v)
        for key, del_s in clock.readback_delay_s.items():
            j = _resolve_index(key, mv_names, "MV")
            delays_row[j] = clock.duration_to_ticks(del_s)
            if modes_row[j] == "normal" and delays_row[j] > 0:
                modes_row[j] = "delayed"
        for key, st_s in clock.readback_stale_period_s.items():
            j = _resolve_index(key, mv_names, "MV")
            stales_row[j] = clock.duration_to_ticks(st_s)
            if modes_row[j] == "normal" and stales_row[j] > 0:
                modes_row[j] = "stale"
        rb_spec = ReadbackSpec.from_modes(
            [modes_row for _ in range(n)],
            batch_size=n,
            nmv=batch.nmv,
            delay_ticks=[delays_row for _ in range(n)],
            stale_period_ticks=[stales_row for _ in range(n)],
            device=dev,
        )

    out.meta["unified_event_clock"] = {
        "dt_s": float(clock.dt_s),
        "timeline": timeline,
        "has_auth_events": bool(auth_evs),
        "has_fault_events": bool(fault_evs),
        "has_readback_spec": rb_spec is not None,
    }
    return out, auth_events_per_unit, rb_spec


def compile_mother_graph_batch(
    spec_or_name: Union[MotherGraphSpec, str],
    *,
    n: int = 4,
    seed: int = 584,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    nseg: int = 4,
    dmax: int = DMAX,
    permute_slots: bool = False,
    quiet: bool = False,
    pace_range: tuple[float, float] = (1.0, 1.0),
    event_clock: Optional[UnifiedEventClock] = None,
    fast_train: bool = True,
) -> ProcessBatch:
    """Compile a `MotherGraphSpec` directly into a standard Hflash `ProcessBatch`."""
    spec = build_mother_graph_spec(spec_or_name) if isinstance(spec_or_name, str) else spec_or_name
    plant = compile_mother_graph_to_plant(spec)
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
        pace_range=pace_range,
        fast_train=bool(fast_train),
    )
    batch.meta["mother_graph"] = dict(plant.meta)
    batch.meta["split"] = spec.split
    if event_clock is not None:
        batch, _, _ = _apply_unified_event_clock_to_batch(batch, event_clock, plant)
    return batch


def compile_mother_graph_work_order(
    spec_or_name: Union[MotherGraphSpec, str],
    *,
    n: int = 4,
    seed: int = 584,
    recipe: Optional[WorkOrderRecipe] = None,
    event_clock: Optional[UnifiedEventClock] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    nseg: int = 4,
    permute_slots: bool = False,
    quiet: bool = False,
    calm_reset: bool = False,
) -> HflashWorkOrder:
    """Compile a `MotherGraphSpec` + `UnifiedEventClock` into a verified `HflashWorkOrder`."""
    spec = build_mother_graph_spec(spec_or_name) if isinstance(spec_or_name, str) else spec_or_name
    plant = compile_mother_graph_to_plant(spec)
    batch = build_mech(
        int(n),
        seed=int(seed),
        plants=[plant],
        dims="compact",
        device=device,
        dtype=dtype,
        nseg=int(nseg),
        permute_slots=bool(permute_slots),
        include_contrib=False,
        quiet=bool(quiet),
        pace_range=(1.0, 1.0),
        fast_train=True,
    )
    batch.meta["mother_graph"] = dict(plant.meta)
    batch.meta["split"] = spec.split

    auth_events: Optional[list[list[dict[str, Any]]]] = None
    rb_spec: Optional[ReadbackSpec] = None
    if event_clock is not None:
        batch, auth_events, rb_spec = _apply_unified_event_clock_to_batch(batch, event_clock, plant)

    eff_recipe = (
        recipe
        if recipe is not None
        else WorkOrderRecipe(
            partition_family=spec.mother_family,
            partition_topology=spec.topology,
            split=spec.split,
            wiring_modes=("mixed_direct_sp",),
            readback_modes=("delayed", "normal"),
            readback_delay_ticks_choices=(2,),
            plan_steps=64,
            fixed_nseg=int(batch.nseg),
        )
    )
    wo = compile_work_order(
        batch,
        eff_recipe,
        seed=int(seed),
        unit_mother_families=[spec.mother_family] * int(n),
        unit_topologies=[spec.topology] * int(n),
        auth_events_per_unit=auth_events,
        readback_spec=rb_spec,
        calm_reset=bool(calm_reset),
    )
    return wo


def build_seven_feature_stacked_work_order(
    spec_or_name: Union[MotherGraphSpec, str] = "recycle_header_branch",
    *,
    n: int = 2,
    seed: int = 5840,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> HflashWorkOrder:
    """Build a single compiled `HflashWorkOrder` simultaneously stacking all 7 Pillar 3A mechanisms:

      1. `direct_actuator` MV
      2. `built_in_sp` + `outer_pi_sp` PID SP MVs
      3. `mixed` per-channel wiring on the same plant
      4. `auth_revoked` (write-authority loss window via `AuthScheduleSpec`)
      5. `readback_delay` (`ReadbackSpec` delayed + stale readback)
      6. `shared_utility_bottleneck` (nonlinear competing supply header + dip event)
      7. `recycle_loop` (material+thermal recycle pipe with transport delay)
    """
    spec = build_mother_graph_spec(spec_or_name) if isinstance(spec_or_name, str) else spec_or_name
    if not spec.has_recycle_loop or not spec.has_shared_utility_bottleneck:
        raise ValueError(
            f"7-feature stacking requires both recycle_loop and shared_utility_bottleneck; got {spec.name!r}"
        )
    clock = UnifiedEventClock(
        dt_s=spec.dt_s,
        events=(
            MotherEvent(kind="setpoint_step", t_start_s=40.0, target=2, magnitude=0.08),
            MotherEvent(kind="utility_dip", t_start_s=60.0, dur_s=80.0, target=0, magnitude=0.22),
            MotherEvent(kind="feed_disturbance", t_start_s=80.0, dur_s=60.0, target=1, magnitude=0.20),
            MotherEvent(kind="fault", t_start_s=70.0, dur_s=50.0, target=2, fault_kind="drift", magnitude=0.12),
            MotherEvent(kind="auth_revoke", t_start_s=100.0, dur_s=50.0, target=[1, 2]),
        ),
        readback_modes={0: "normal", 1: "delayed", 2: "delayed", 3: "stale"},
        readback_delay_s={1: 20.0, 2: 30.0},
        readback_stale_period_s={3: 40.0},
    )
    recipe = WorkOrderRecipe(
        partition_family=spec.mother_family,
        partition_topology=spec.topology,
        split=spec.split,
        wiring_modes=("mixed_direct_sp",),
        readback_modes=("delayed",),
        readback_delay_ticks_choices=(2,),
        plan_steps=64,
        fixed_nseg=4,
    )
    return compile_mother_graph_work_order(
        spec,
        n=n,
        seed=seed,
        recipe=recipe,
        event_clock=clock,
        device=device,
        dtype=dtype,
    )


def verify_mother_graph_isolation() -> dict[str, Any]:
    """Verify unseen topologies and held-out mother families are strictly isolated from training & frozen suites."""
    from hflash.bench.suites import (
        MECH_DEV_FAMILIES,
        MECH_HELDOUT_FAMILIES,
        MECH_INDUSTRIAL_FAMILIES,
        SUITES,
    )
    from hflash.plants.registry import REGISTRY, list_plants

    train_specs = {t: build_mother_graph_spec(t) for t in TRAIN_MOTHER_TOPOLOGIES}
    unseen_specs = {t: build_mother_graph_spec(t) for t in UNSEEN_MOTHER_TOPOLOGIES}
    heldout_specs = {f: build_mother_graph_spec(f) for f in HELDOUT_MOTHER_FAMILIES}

    train_sigs = {s.topology_signature() for s in train_specs.values()}
    unseen_sigs = {s.topology_signature() for s in unseen_specs.values()}
    heldout_sigs = {s.topology_signature() for s in heldout_specs.values()}

    suite_families: set[str] = set(MECH_DEV_FAMILIES) | set(MECH_HELDOUT_FAMILIES) | set(MECH_INDUSTRIAL_FAMILIES)
    for sp in SUITES.values():
        suite_families.update(sp.families)
    reg_names = set(REGISTRY.keys())
    train_reg_names = {p.name for p in list_plants(split="train", include_contrib=False)}

    all_new_names = (
        set(TRAIN_MOTHER_TOPOLOGIES)
        | set(UNSEEN_MOTHER_TOPOLOGIES)
        | set(HELDOUT_MOTHER_FAMILIES)
        | {s.name for s in (*train_specs.values(), *unseen_specs.values(), *heldout_specs.values())}
    )

    checks = {
        "train_has_no_recycle": all(not s.has_recycle_loop for s in train_specs.values()),
        "unseen_has_recycle": all(s.has_recycle_loop for s in unseen_specs.values()),
        "heldout_has_recycle_and_utility": all(
            s.has_recycle_loop and s.has_shared_utility_bottleneck for s in heldout_specs.values()
        ),
        "heldout_split_tag_exact": all(s.split == "heldout_mother" for s in heldout_specs.values()),
        "unseen_topology_disjoint_from_train": len(train_sigs & unseen_sigs) == 0,
        "heldout_disjoint_from_train_and_unseen": len((train_sigs | unseen_sigs) & heldout_sigs) == 0,
        "isolated_from_registry": len(all_new_names & reg_names) == 0,
        "isolated_from_frozen_suites": len(all_new_names & suite_families) == 0,
        "train_registry_count_unchanged": len(train_reg_names) == 34,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "train_topologies": list(TRAIN_MOTHER_TOPOLOGIES),
        "unseen_topologies": list(UNSEEN_MOTHER_TOPOLOGIES),
        "heldout_families": list(HELDOUT_MOTHER_FAMILIES),
    }


__all__ = [
    "ALL_MOTHER_GRAPHS",
    "CP_DEFAULT_KJ_KG_K",
    "HELDOUT_MOTHER_FAMILIES",
    "PORT_KIND_BOUNDS",
    "PORT_KIND_UNITS",
    "TRAIN_MOTHER_TOPOLOGIES",
    "T_REF_K",
    "UNSEEN_MOTHER_TOPOLOGIES",
    "DimensionalPort",
    "EventKind",
    "MotherEvent",
    "MotherGraphSpec",
    "MotherUnitSpec",
    "PortConnection",
    "PortKind",
    "UnifiedEventClock",
    "UnitKind",
    "audit_mother_graph_conservation",
    "build_mother_graph_spec",
    "build_seven_feature_stacked_work_order",
    "compile_mother_graph_batch",
    "compile_mother_graph_to_plant",
    "compile_mother_graph_work_order",
    "validate_mother_graph_spec",
    "validate_port_connection",
    "verify_mother_graph_isolation",
]
