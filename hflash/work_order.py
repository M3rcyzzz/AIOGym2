"""Pure Hflash Work-Order Specification, Stateless Wiring Sampling, and Rebucketing Contract (#558).

Strictly pure Hflash (`torch` + stdlib + `hflash.*`, zero `aio` imports, zero plant-name branching).
Provides:
  - `WORK_ORDER_SCHEMA = "hflash-work-order/1.0"`
  - `splitmix64_u64` & stateless `sample_single_wiring_per_instance` (batch-size, order, and bucketing invariant)
  - `WorkOrderRecipe` (declarative JSON-serializable recipe covering partition, wiring modes, transport,
    inner-PI tuning, auth schedule, slow sensors, and horizon)
  - `build_auth_schedule_from_seconds` (physical-second -> single-clock `AuthScheduleSpec`)
  - `enumerate_valid_wiring_templates_for_unit` (partitioned by mother-family + topology, strictly
    capability-valid, deriving sign-matched inner-PI `kp`, physical-second `ti`, and exact
    `write_offset`/`write_scale`/`write_unit`/`sp_lo`/`sp_hi` so `ControlV1` point-table projection succeeds)
  - `HflashWorkOrder` with immutable SHA-256 `work_order_id`, `schedule_fingerprint`, separated 3-layer
    factual metadata (`unit_device_capabilities`, `unit_upper_write_points`, `unit_inner_loop_impls`),
    pre-bucketing locked tensors (`unit_noise_keys`, `unit_action_seeds`, `unit_task_weights`),
    `select_units`, `split_buckets`, `verify_integrity`, and `to_manifest_dict`
  - `compile_work_order` (1 independent wiring draw per instance, ZERO plant-name branching) and
    `clone_paired_work_order` (explicit paired diagnostics only).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields, replace
import hashlib
import json
import math
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.linear_kernel import (
    output_curve_deriv,
    valve_authority_deriv,
    valve_flow,
    valve_flow_deriv,
)
from hflash.core.rng import expand_unit_seeds
from hflash.core.step import observe, reset
from hflash.core.types import ProcessBatch, SimState
from hflash.engine.expr import canonicalize_fingerprint_meta, update_hash_compiled_table
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    DIMENSIONLESS_UNIT,
    IN_FLIGHT_POLICY_TO_ID,
    READBACK_MODE_DELAYED,
    READBACK_MODE_NAMES,
    READBACK_MODE_TO_ID,
    ROLE_NAMES,
    WP_CERTIFICATION_MODES,
    ZERO_DELTA_TO_ID,
    AuthScheduleSpec,
    ChannelWiringSpec,
    CompiledWiring,
    DeviceCapability,
    InFlightPolicy,
    InnerLoopImpl,
    PortCapability,
    ReadbackMode,
    ReadbackSpec,
    WiringRole,
    WritePointCertificationMode,
    ZeroDeltaPolicy,
    certify_channel_write_point_prior,
    compile_wiring_recipe,
    init_wiring_state,
    inspect_plant_port_capabilities,
)

WORK_ORDER_SCHEMA: str = "hflash-work-order/1.0"
FactLayer = Literal["physical", "controller_view", "both"]
_MASK64: int = (1 << 64) - 1


@dataclass(frozen=True)
class WorkOrderFactField:
    """Single declarative entry mapping a compiled work-order fact block to its fingerprint layer."""

    name: str
    layer: FactLayer
    description: str


# Single source of truth for layered work-order fingerprinting (ZERO duplicate field lists).
WORK_ORDER_FACT_FIELDS: tuple[WorkOrderFactField, ...] = (
    WorkOrderFactField(
        "equation_and_solver",
        "physical",
        "Live symbolic plant equations/tables, solver name, guard_mode, substeps, pace, MechGroupRuntime mappings & parameters",
    ),
    WorkOrderFactField(
        "dynamics_P_segments",
        "physical",
        "Compiled per-segment dynamics tensor P (K, poles, dead, nonlinearity, dlev, bias), layout, and start states",
    ),
    WorkOrderFactField(
        "task_T_segments",
        "physical",
        "Compiled per-segment task & constraint tensor T (tgt, rtgt, ulo, uhi, lo, hi, plo, phi, scale, weights, allowances) & layout",
    ),
    WorkOrderFactField(
        "schedule_clocks",
        "physical",
        "Segment transition clocks and ramps (seg_k, kinds, ramp, hold_k, k_first, settled_k, tgt_ramp, s0, dmax, horizon clocks)",
    ),
    WorkOrderFactField(
        "physical_c_tensors",
        "physical",
        "All compiled physical plant/sensor/disturbance constants in batch.c (excluding view-only readback keys)",
    ),
    WorkOrderFactField(
        "faults_and_cap",
        "physical",
        "Declarative FaultSpec and inner-loop CapSpec schedules",
    ),
    WorkOrderFactField(
        "wiring_inner_physics",
        "physical",
        "Inner-loop execution physics (role_id, inner_pv_idx, kp, ti, anti_windup, fallback_id, linked_group_id, initial auth/manual, AuthScheduleSpec, port_capabilities)",
    ),
    WorkOrderFactField(
        "handover_physical_state",
        "physical",
        "Complete handover SimState & WiringSimState physical tensors (mx, u, xv, ua, y, yt, buffers, integrator, effective_sp, in_flight queue)",
    ),
    WorkOrderFactField(
        "actuator_slew_and_ranges",
        "both",
        "Actuator slew rates, dt, active masks, command bounds, and write-point timing/geometry (slew, ulo, uhi, period_ticks, delay_ticks, in_flight_policy, zero_delta_policy, sp_lo, sp_hi, write_offset, write_scale)",
    ),
    WorkOrderFactField(
        "controller_port_interface",
        "controller_view",
        "Publicly visible port descriptors, policy-visible roles, expose_role_to_policy, write_tags/units, permutations, blind/unpaired prior visibility, and phys_map",
    ),
    WorkOrderFactField(
        "readback_capability",
        "controller_view",
        "Independent device readback capability & quality spec (ReadbackSpec mode/delay/stale, readback_source_id, readback buffer state, batch.c rb_* fields)",
    ),
    WorkOrderFactField(
        "handover_public_obs",
        "controller_view",
        "Initial public observe(batch, initial_state, handover_tick) snapshot in normalized (and physical when mapped) coordinates",
    ),
)


# ---------------------------------------------------------------------------
# Stateless SplitMix64 Hashing & Batch-Size/Order-Invariant Sampling
# ---------------------------------------------------------------------------
def splitmix64_u64(x: int) -> int:
    """Stateless unsigned 64-bit SplitMix64 mixing function (exact across platforms)."""
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _key_to_u64(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return int(val) & _MASK64
    digest = hashlib.blake2b(str(val).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & _MASK64


def _mix_u64(*parts: Any) -> int:
    acc = 0x243F6A8885A308D3
    for p in parts:
        acc = splitmix64_u64(acc ^ _key_to_u64(p))
    return acc


def _u64_to_unit_float(u: int) -> float:
    return float((int(u) & _MASK64) >> 11) * (1.0 / float(1 << 53))


def _u64_to_i64(u: int) -> int:
    v = int(u) & _MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def _uniform_range(u: int, lo: float, hi: float) -> float:
    if abs(hi - lo) <= 1e-12:
        return float(lo)
    return float(lo) + _u64_to_unit_float(u) * float(hi - lo)


def sample_single_wiring_per_instance(
    n_units: int,
    valid_wirings: Sequence[Any],
    *,
    seed: int,
    unit_keys: Optional[Sequence[Any]] = None,
    weights: Optional[Sequence[float]] = None,
) -> tuple[Any, ...]:
    """Statelessly sample ONE valid wiring per unit keyed strictly by `(seed, unit_key_i)`.

    Strictly invariant to batch size, ordering, and rebucketing: unit with key `k` ALWAYS receives
    the exact same candidate from `valid_wirings` regardless of peers or batch layout.
    """
    n = int(n_units)
    if n < 1:
        raise ValueError(f"n_units must be >= 1, got {n_units}")
    if not valid_wirings:
        raise ValueError("valid_wirings must be non-empty")
    if unit_keys is None:
        keys: Sequence[Any] = tuple(range(n))
    else:
        if len(unit_keys) != n:
            raise ValueError(f"unit_keys length {len(unit_keys)} != n_units={n}")
        keys = unit_keys

    m = len(valid_wirings)
    cdf: Optional[list[float]] = None
    if weights is not None:
        if len(weights) != m:
            raise ValueError(f"weights length {len(weights)} != len(valid_wirings)={m}")
        w_f = [float(w) for w in weights]
        if any((not math.isfinite(w)) or w < 0.0 for w in w_f) or sum(w_f) <= 0.0:
            raise ValueError(f"weights must be finite, non-negative, and sum > 0, got {weights!r}")
        tot = sum(w_f)
        acc = 0.0
        cdf = []
        for w in w_f:
            acc += w / tot
            cdf.append(acc)
        cdf[-1] = 1.0

    chosen: list[Any] = []
    for u_i in range(n):
        h = _mix_u64(int(seed), keys[u_i], "hflash_single_wiring_draw_v1")
        if cdf is None:
            idx = int(h % m)
        else:
            r = _u64_to_unit_float(h)
            idx = m - 1
            for cand_i, thr in enumerate(cdf):
                if r < thr:
                    idx = cand_i
                    break
        chosen.append(valid_wirings[idx])
    return tuple(chosen)


# ---------------------------------------------------------------------------
# Declarative Work-Order Recipe & Valid Wiring Template
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WorkOrderRecipe:
    """Declarative, JSON-serializable work-order compilation recipe."""

    partition_family: str = "generic"
    partition_topology: str = "default"
    split: str = "train"
    wiring_modes: tuple[str, ...] = ("all_direct", "all_sp", "mixed_direct_sp")
    wiring_mode_weights: Optional[tuple[float, ...]] = None
    period_ticks_choices: tuple[int, ...] = (1,)
    delay_ticks_choices: tuple[int, ...] = (0,)
    in_flight_policies: tuple[InFlightPolicy, ...] = ("ordered_pipelined",)
    zero_delta_policy: ZeroDeltaPolicy = "no_send"
    ti_mult_range: tuple[float, float] = (1.0, 1.0)
    kp_gain_frac_range: tuple[float, float] = (0.35, 0.55)
    auth_event_prob: float = 0.0
    auth_loss_dur_s_range: tuple[float, float] = (30.0, 90.0)
    slow_sensor_prob: float = 0.0
    slow_sensor_period_s_range: tuple[float, float] = (30.0, 120.0)
    plan_steps: int = 32
    handover_tick: int = 0
    fixed_nseg: int = 1
    paired_diagnostic: bool = False
    expose_role_to_policy: bool = True
    readback_modes: tuple[ReadbackMode, ...] = ("normal", "none", "stale", "delayed")
    readback_mode_weights: Optional[tuple[float, ...]] = None
    readback_delay_ticks_choices: tuple[int, ...] = (1, 2, 3)
    readback_stale_period_ticks: int = 0
    wp_prior_certification: WritePointCertificationMode = "uncertified"
    wp_prior_certified_prob: float = 0.5
    outer_pi_cross_pv_cascade_prob: float = 0.0
    inner_pi_mistune_prob: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.partition_family).strip():
            raise ValueError("partition_family must be non-empty")
        if not str(self.partition_topology).strip():
            raise ValueError("partition_topology must be non-empty")
        if not str(self.split).strip():
            raise ValueError("split must be non-empty")
        if not self.wiring_modes:
            raise ValueError("wiring_modes must be non-empty")
        if self.wiring_mode_weights is not None:
            if len(self.wiring_mode_weights) != len(self.wiring_modes):
                raise ValueError("wiring_mode_weights length must match wiring_modes")
            if any((not math.isfinite(float(w))) or float(w) < 0.0 for w in self.wiring_mode_weights) or sum(
                float(w) for w in self.wiring_mode_weights
            ) <= 0.0:
                raise ValueError(f"Invalid wiring_mode_weights={self.wiring_mode_weights!r}")
        if not self.period_ticks_choices or any(int(p) < 1 for p in self.period_ticks_choices):
            raise ValueError(f"period_ticks_choices must contain ints >= 1, got {self.period_ticks_choices!r}")
        if not self.delay_ticks_choices or any(int(d) < 0 for d in self.delay_ticks_choices):
            raise ValueError(f"delay_ticks_choices must contain ints >= 0, got {self.delay_ticks_choices!r}")
        if not self.in_flight_policies or any(p not in IN_FLIGHT_POLICY_TO_ID for p in self.in_flight_policies):
            raise ValueError(f"Invalid in_flight_policies={self.in_flight_policies!r}")
        if self.zero_delta_policy not in ZERO_DELTA_TO_ID:
            raise ValueError(f"Invalid zero_delta_policy={self.zero_delta_policy!r}")
        for rname, rng in (
            ("ti_mult_range", self.ti_mult_range),
            ("kp_gain_frac_range", self.kp_gain_frac_range),
            ("auth_loss_dur_s_range", self.auth_loss_dur_s_range),
            ("slow_sensor_period_s_range", self.slow_sensor_period_s_range),
        ):
            if len(rng) != 2 or not (math.isfinite(float(rng[0])) and math.isfinite(float(rng[1]))):
                raise ValueError(f"{rname} must be a pair of finite floats, got {rng!r}")
            if float(rng[0]) <= 0.0 or float(rng[0]) > float(rng[1]):
                raise ValueError(f"{rname} must satisfy 0 < lo <= hi, got {rng!r}")
        for pname, pval in (("auth_event_prob", self.auth_event_prob), ("slow_sensor_prob", self.slow_sensor_prob)):
            if not math.isfinite(float(pval)) or not (0.0 <= float(pval) <= 1.0):
                raise ValueError(f"{pname} must be in [0, 1], got {pval!r}")
        if int(self.plan_steps) < 1:
            raise ValueError(f"plan_steps must be >= 1, got {self.plan_steps}")
        if int(self.handover_tick) < 0:
            raise ValueError(f"handover_tick must be >= 0, got {self.handover_tick}")
        if int(self.fixed_nseg) < 1:
            raise ValueError(f"fixed_nseg must be >= 1, got {self.fixed_nseg}")
        if not self.readback_modes or any(str(m) not in READBACK_MODE_TO_ID for m in self.readback_modes):
            raise ValueError(
                f"Invalid readback_modes={self.readback_modes!r}; expected non-empty subset of {READBACK_MODE_NAMES}"
            )
        if self.readback_mode_weights is not None:
            if len(self.readback_mode_weights) != len(self.readback_modes):
                raise ValueError("readback_mode_weights length must match readback_modes")
            if any((not math.isfinite(float(w))) or float(w) < 0.0 for w in self.readback_mode_weights) or sum(
                float(w) for w in self.readback_mode_weights
            ) <= 0.0:
                raise ValueError(f"Invalid readback_mode_weights={self.readback_mode_weights!r}")
        if not self.readback_delay_ticks_choices or any(int(d) < 1 for d in self.readback_delay_ticks_choices):
            raise ValueError(
                f"readback_delay_ticks_choices must contain ints >= 1, got {self.readback_delay_ticks_choices!r}"
            )
        if int(self.readback_stale_period_ticks) < 0:
            raise ValueError(f"readback_stale_period_ticks must be >= 0, got {self.readback_stale_period_ticks}")
        if self.wp_prior_certification not in WP_CERTIFICATION_MODES:
            raise ValueError(
                f"Invalid wp_prior_certification={self.wp_prior_certification!r}; "
                f"expected one of {WP_CERTIFICATION_MODES}"
            )
        if not math.isfinite(float(self.wp_prior_certified_prob)) or not (
            0.0 <= float(self.wp_prior_certified_prob) <= 1.0
        ):
            raise ValueError(
                f"wp_prior_certified_prob must be in [0, 1], got {self.wp_prior_certified_prob!r}"
            )
        if not math.isfinite(float(self.outer_pi_cross_pv_cascade_prob)) or not (
            0.0 <= float(self.outer_pi_cross_pv_cascade_prob) <= 1.0
        ):
            raise ValueError(
                f"outer_pi_cross_pv_cascade_prob must be in [0, 1], got {self.outer_pi_cross_pv_cascade_prob!r}"
            )
        if not math.isfinite(float(self.inner_pi_mistune_prob)) or not (
            0.0 <= float(self.inner_pi_mistune_prob) <= 1.0
        ):
            raise ValueError(
                f"inner_pi_mistune_prob must be in [0, 1], got {self.inner_pi_mistune_prob!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "partition_family": str(self.partition_family),
            "partition_topology": str(self.partition_topology),
            "split": str(self.split),
            "wiring_modes": [str(m) for m in self.wiring_modes],
            "wiring_mode_weights": (
                None if self.wiring_mode_weights is None else [float(w) for w in self.wiring_mode_weights]
            ),
            "period_ticks_choices": [int(p) for p in self.period_ticks_choices],
            "delay_ticks_choices": [int(d) for d in self.delay_ticks_choices],
            "in_flight_policies": [str(p) for p in self.in_flight_policies],
            "zero_delta_policy": str(self.zero_delta_policy),
            "ti_mult_range": [float(self.ti_mult_range[0]), float(self.ti_mult_range[1])],
            "kp_gain_frac_range": [float(self.kp_gain_frac_range[0]), float(self.kp_gain_frac_range[1])],
            "auth_event_prob": float(self.auth_event_prob),
            "auth_loss_dur_s_range": [float(self.auth_loss_dur_s_range[0]), float(self.auth_loss_dur_s_range[1])],
            "slow_sensor_prob": float(self.slow_sensor_prob),
            "slow_sensor_period_s_range": [
                float(self.slow_sensor_period_s_range[0]),
                float(self.slow_sensor_period_s_range[1]),
            ],
            "plan_steps": int(self.plan_steps),
            "handover_tick": int(self.handover_tick),
            "fixed_nseg": int(self.fixed_nseg),
            "paired_diagnostic": bool(self.paired_diagnostic),
            "expose_role_to_policy": bool(self.expose_role_to_policy),
            "readback_modes": [str(m) for m in self.readback_modes],
            "readback_mode_weights": (
                None if self.readback_mode_weights is None else [float(w) for w in self.readback_mode_weights]
            ),
            "readback_delay_ticks_choices": [int(d) for d in self.readback_delay_ticks_choices],
            "readback_stale_period_ticks": int(self.readback_stale_period_ticks),
        }
        if self.wp_prior_certification != "uncertified":
            out["wp_prior_certification"] = str(self.wp_prior_certification)
            if self.wp_prior_certification == "certified_partial":
                out["wp_prior_certified_prob"] = float(self.wp_prior_certified_prob)
        if float(self.outer_pi_cross_pv_cascade_prob) > 0.0:
            out["outer_pi_cross_pv_cascade_prob"] = float(self.outer_pi_cross_pv_cascade_prob)
        if float(self.inner_pi_mistune_prob) > 0.0:
            out["inner_pi_mistune_prob"] = float(self.inner_pi_mistune_prob)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WorkOrderRecipe":
        wmw_raw = d.get("wiring_mode_weights")
        rbw_raw = d.get("readback_mode_weights")
        return cls(
            partition_family=str(d.get("partition_family", "generic")),
            partition_topology=str(d.get("partition_topology", "default")),
            split=str(d.get("split", "train")),
            wiring_modes=tuple(str(m) for m in d.get("wiring_modes", ("all_direct", "all_sp", "mixed_direct_sp"))),
            wiring_mode_weights=None if wmw_raw is None else tuple(float(w) for w in wmw_raw),
            period_ticks_choices=tuple(int(p) for p in d.get("period_ticks_choices", (1,))),
            delay_ticks_choices=tuple(int(x) for x in d.get("delay_ticks_choices", (0,))),
            in_flight_policies=tuple(str(p) for p in d.get("in_flight_policies", ("ordered_pipelined",))),  # type: ignore[arg-type]
            zero_delta_policy=str(d.get("zero_delta_policy", "no_send")),  # type: ignore[arg-type]
            ti_mult_range=(float(d.get("ti_mult_range", (1.0, 1.0))[0]), float(d.get("ti_mult_range", (1.0, 1.0))[1])),
            kp_gain_frac_range=(
                float(d.get("kp_gain_frac_range", (0.35, 0.55))[0]),
                float(d.get("kp_gain_frac_range", (0.35, 0.55))[1]),
            ),
            auth_event_prob=float(d.get("auth_event_prob", 0.0)),
            auth_loss_dur_s_range=(
                float(d.get("auth_loss_dur_s_range", (30.0, 90.0))[0]),
                float(d.get("auth_loss_dur_s_range", (30.0, 90.0))[1]),
            ),
            slow_sensor_prob=float(d.get("slow_sensor_prob", 0.0)),
            slow_sensor_period_s_range=(
                float(d.get("slow_sensor_period_s_range", (30.0, 120.0))[0]),
                float(d.get("slow_sensor_period_s_range", (30.0, 120.0))[1]),
            ),
            plan_steps=int(d.get("plan_steps", 32)),
            handover_tick=int(d.get("handover_tick", 0)),
            fixed_nseg=int(d.get("fixed_nseg", 1)),
            paired_diagnostic=bool(d.get("paired_diagnostic", False)),
            expose_role_to_policy=bool(d.get("expose_role_to_policy", True)),
            readback_modes=tuple(str(m) for m in d.get("readback_modes", ("normal", "none", "stale", "delayed"))),  # type: ignore[arg-type]
            readback_mode_weights=None if rbw_raw is None else tuple(float(w) for w in rbw_raw),
            readback_delay_ticks_choices=tuple(int(x) for x in d.get("readback_delay_ticks_choices", (1, 2, 3))),
            readback_stale_period_ticks=int(d.get("readback_stale_period_ticks", 0)),
            wp_prior_certification=str(d.get("wp_prior_certification", "uncertified")),  # type: ignore[arg-type]
            wp_prior_certified_prob=float(d.get("wp_prior_certified_prob", 0.5)),
            outer_pi_cross_pv_cascade_prob=float(d.get("outer_pi_cross_pv_cascade_prob", 0.0)),
            inner_pi_mistune_prob=float(d.get("inner_pi_mistune_prob", 0.0)),
        )


@dataclass(frozen=True)
class WiringTemplate:
    """One capability-valid per-unit wiring template inside a `(partition_family, partition_topology)` partition."""

    template_id: str
    mode: str
    partition_family: str
    partition_topology: str
    roles: tuple[WiringRole, ...]
    channels: tuple[ChannelWiringSpec, ...]
    weight: float = 1.0


# ---------------------------------------------------------------------------
# Physical-Second Auth Schedule Builder
# ---------------------------------------------------------------------------
def build_auth_schedule_from_seconds(
    batch: ProcessBatch,
    *,
    events_per_unit: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
    auth_event_prob: float = 0.0,
    auth_loss_dur_s_range: tuple[float, float] = (30.0, 90.0),
    plan_steps: int = 32,
    handover_tick: int = 0,
    seed: int = 0,
    unit_keys: Optional[Sequence[Any]] = None,
    local_manual_prob: float = 0.5,
    max_events: int = 1,
) -> AuthScheduleSpec:
    """Build a single-clock declarative `AuthScheduleSpec` from physical-second durations/starts.

    Supports either explicit `events_per_unit` (list of event dicts per unit with `start_s`/`k0`,
    `dur_s`/`dur`, `kind`, `mv_idx`/`mv_indices`) or stateless per-unit stochastic generation keyed
    strictly by `(seed, unit_key_u)` (batch-size/order invariant).
    """
    n, nmv = batch.n, batch.nmv
    dev = batch.device
    dt_cpu = batch.c["dt"].detach().cpu().tolist()
    mvm_cpu = (batch.c["mvm"] > 0).detach().cpu()

    if events_per_unit is not None:
        if len(events_per_unit) != n:
            raise ValueError(f"events_per_unit length {len(events_per_unit)} != batch.n={n}")
        k_slots = max(1, max((len(ev_u) for ev_u in events_per_unit), default=0))
        active = torch.zeros((n, k_slots, nmv), dtype=torch.bool, device="cpu")
        kind = torch.zeros((n, k_slots), dtype=torch.long, device="cpu")
        k0 = torch.zeros((n, k_slots), dtype=torch.long, device="cpu")
        dur = torch.zeros((n, k_slots), dtype=torch.long, device="cpu")
        for u in range(n):
            dt_u = max(float(dt_cpu[u]), 1e-6)
            for s_i, ev in enumerate(events_per_unit[u]):
                raw_kind = ev.get("kind", "revoke")
                if raw_kind in ("revoke", AUTH_EV_REVOKE):
                    kind_id = AUTH_EV_REVOKE
                elif raw_kind in ("local_manual", AUTH_EV_LOCAL_MANUAL):
                    kind_id = AUTH_EV_LOCAL_MANUAL
                else:
                    raise ValueError(f"Unsupported auth event kind {raw_kind!r}")
                if "k0" in ev:
                    k0_val = max(0, int(ev["k0"]))
                else:
                    k0_val = max(0, int(round(float(ev.get("start_s", 0.0)) / dt_u)))
                if "dur" in ev:
                    dur_val = max(0, int(ev["dur"]))
                else:
                    dur_s = float(ev.get("dur_s", 0.0))
                    dur_val = 0 if dur_s <= 0.0 else max(1, int(round(dur_s / dt_u)))
                if "mv_indices" in ev:
                    mv_list = [int(j) for j in ev["mv_indices"]]
                elif "mv_idx" in ev:
                    mv_list = [int(ev["mv_idx"])]
                else:
                    mv_list = [j for j in range(nmv) if bool(mvm_cpu[u, j].item())]
                for j in mv_list:
                    if 0 <= j < nmv and bool(mvm_cpu[u, j].item()) and dur_val > 0:
                        active[u, s_i, j] = True
                kind[u, s_i] = kind_id
                k0[u, s_i] = k0_val
                dur[u, s_i] = dur_val
        return AuthScheduleSpec(active=active, kind=kind, k0=k0, dur=dur).to(dev)

    k_slots = max(1, int(max_events))
    active = torch.zeros((n, k_slots, nmv), dtype=torch.bool, device="cpu")
    kind = torch.zeros((n, k_slots), dtype=torch.long, device="cpu")
    k0 = torch.zeros((n, k_slots), dtype=torch.long, device="cpu")
    dur = torch.zeros((n, k_slots), dtype=torch.long, device="cpu")

    if float(auth_event_prob) <= 0.0:
        return AuthScheduleSpec(active=active, kind=kind, k0=k0, dur=dur).to(dev)

    keys = tuple(range(n)) if unit_keys is None else unit_keys
    if len(keys) != n:
        raise ValueError(f"unit_keys length {len(keys)} != batch.n={n}")

    for u in range(n):
        act_mvs = [j for j in range(nmv) if bool(mvm_cpu[u, j].item())]
        if not act_mvs:
            continue
        dt_u = max(float(dt_cpu[u]), 1e-6)
        for s_i in range(k_slots):
            h_tr = _mix_u64(int(seed), keys[u], s_i, "auth_prob")
            if _u64_to_unit_float(h_tr) >= float(auth_event_prob):
                continue
            h_dur = _mix_u64(int(seed), keys[u], s_i, "auth_dur")
            h_k0 = _mix_u64(int(seed), keys[u], s_i, "auth_k0")
            h_kind = _mix_u64(int(seed), keys[u], s_i, "auth_kind")
            h_mv = _mix_u64(int(seed), keys[u], s_i, "auth_mv")

            dur_s = _uniform_range(h_dur, float(auth_loss_dur_s_range[0]), float(auth_loss_dur_s_range[1]))
            dur_t = max(1, int(round(dur_s / dt_u)))
            dur_t = min(dur_t, max(1, int(plan_steps) - 2))
            k_lo = int(handover_tick) + 1
            k_hi = max(k_lo, int(handover_tick) + int(plan_steps) - dur_t - 1)
            k0_t = k_lo + (int(h_k0) % (k_hi - k_lo + 1))
            kind_id = AUTH_EV_LOCAL_MANUAL if _u64_to_unit_float(h_kind) < float(local_manual_prob) else AUTH_EV_REVOKE
            mv_j = act_mvs[int(h_mv) % len(act_mvs)]

            active[u, s_i, mv_j] = True
            kind[u, s_i] = kind_id
            k0[u, s_i] = k0_t
            dur[u, s_i] = dur_t

    return AuthScheduleSpec(active=active, kind=kind, k0=k0, dur=dur).to(dev)


# ---------------------------------------------------------------------------
# Capability-Valid Wiring Template Enumeration (ZERO plant-name branching)
# ---------------------------------------------------------------------------
def resolve_mv_physical_write_point(
    batch: ProcessBatch,
    episode: int,
    mv_idx: int,
    *,
    cap: Optional[PortCapability] = None,
    pm: Optional[Mapping[str, Any]] = None,
) -> tuple[str, float, float]:
    """Single-source resolver returning `(write_unit, write_offset, write_scale)` for canonical MV `mv_idx`.

    Traces engineering units and affine physical bounds strictly to the plant/batch source
    declaration (`PortCapability.unit`, `batch.meta['unit_mv_units']` / `mv_units` backing
    `public_spec(units='physical').mv_units`, attached `MechGroup` `plant.ws[j]['unit']`, and
    `batch.meta['phys_map']`). NEVER fabricates `"%"` or `100.0` when source unit metadata is absent;
    explicitly returns `DIMENSIONLESS_UNIT` (`"dimensionless"`) and `(0.0, 1.0)` for dimensionless
    simulations without a physical map.
    """
    u = int(episode)
    if u < 0:
        u += batch.n
    if u < 0 or u >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")
    j = int(mv_idx)
    if j < 0 or j >= batch.nmv:
        raise IndexError(f"mv_idx={mv_idx} out of range for batch.nmv={batch.nmv}")

    mv_unit = ""
    if cap is not None and cap.unit and str(cap.unit).strip():
        mv_unit = str(cap.unit).strip()
    if not mv_unit:
        u_munits = batch.meta.get("unit_mv_units")
        shared_mu = batch.meta.get("mv_units")
        if isinstance(u_munits, (list, tuple)) and len(u_munits) == batch.n and j < len(u_munits[u]):
            mv_unit = str(u_munits[u][j]).strip()
        elif isinstance(shared_mu, (list, tuple)) and j < len(shared_mu):
            mv_unit = str(shared_mu[j]).strip()
    if not mv_unit:
        for g in batch.mech_groups:
            idx_list = g.idx.detach().cpu().tolist()
            if u in idx_list:
                loc_i = idx_list.index(u)
                pid_i = int(g.m.pid[loc_i].item()) if hasattr(g.m, "pid") else 0
                chan_l = g.chan[loc_i].detach().cpu().tolist()
                p_obj = g.m.plants[pid_i]
                for w_i, ch_slot in enumerate(chan_l):
                    if int(ch_slot) == j and w_i < len(p_obj.ws) and p_obj.ws[w_i].get("kind") == "mv":
                        u_cand = str(p_obj.ws[w_i].get("unit", "")).strip()
                        if u_cand:
                            mv_unit = u_cand
                            break
                break
    if not mv_unit:
        mv_unit = DIMENSIONLESS_UNIT

    pm_eff = pm if pm is not None else batch.meta.get("phys_map")
    if pm_eff is not None and "mv_offset" in pm_eff and "mv_scale" in pm_eff:
        mv_off = float(pm_eff["mv_offset"][u, j].detach().cpu().item())
        mv_sc = float(pm_eff["mv_scale"][u, j].detach().cpu().item())
        if not (math.isfinite(mv_sc) and mv_sc > 1e-9):
            mv_sc = 1.0
        if not math.isfinite(mv_off):
            mv_off = 0.0
    else:
        mv_off = 0.0
        mv_sc = 1.0
    return mv_unit, mv_off, mv_sc


def resolve_pv_physical_write_point(
    batch: ProcessBatch,
    episode: int,
    pv_idx: int,
    *,
    pm: Optional[Mapping[str, Any]] = None,
    t0: Optional[Mapping[str, torch.Tensor]] = None,
    yt0_u: Optional[torch.Tensor] = None,
) -> tuple[str, float, float, float, float]:
    """Single-source resolver returning `(write_unit, write_offset, write_scale, sp_lo, sp_hi)` for inner PV `pv_idx`."""
    u = int(episode)
    if u < 0:
        u += batch.n
    if u < 0 or u >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")
    pv_i = int(pv_idx)
    if pv_i < 0 or pv_i >= batch.ncv:
        raise IndexError(f"pv_idx={pv_idx} out of range for batch.ncv={batch.ncv}")

    pm_eff = pm if pm is not None else batch.meta.get("phys_map")
    t0_eff = t0 if t0 is not None else batch.task(batch.seg_at(0), 0)
    if yt0_u is None:
        st0_base = reset(batch.select_units([u]), calm=True)
        yt0_eff = st0_base.yt[0].detach().cpu()
    else:
        yt0_eff = yt0_u

    u_runits = batch.meta.get("unit_row_units")
    shared_ru = batch.meta.get("row_units") or batch.meta.get("cv_units")
    pv_unit = ""
    if isinstance(u_runits, (list, tuple)) and len(u_runits) == batch.n and pv_i < len(u_runits[u]):
        pv_unit = str(u_runits[u][pv_i]).strip()
    elif isinstance(shared_ru, (list, tuple)) and pv_i < len(shared_ru):
        pv_unit = str(shared_ru[pv_i]).strip()
    if not pv_unit:
        # Check attached MechGroup plant output metadata directly (zero plant-name branching)
        for g in batch.mech_groups:
            idx_list = g.idx.detach().cpu().tolist()
            if u in idx_list:
                loc_i = idx_list.index(u)
                pid_i = int(g.m.pid[loc_i].item()) if hasattr(g.m, "pid") else 0
                orow_l = g.orow[loc_i].detach().cpu().tolist()
                p_obj = g.m.plants[pid_i]
                for y_i, row_slot in enumerate(orow_l):
                    if int(row_slot) == pv_i and y_i < len(p_obj.ys):
                        u_cand = str(p_obj.ys[y_i].get("unit", "")).strip()
                        if u_cand:
                            pv_unit = u_cand
                            break
                break
    if not pv_unit:
        pv_unit = DIMENSIONLESS_UNIT

    if pm_eff is not None and "cv_offset" in pm_eff and "cv_scale" in pm_eff:
        pv_off = float(pm_eff["cv_offset"][u, pv_i].detach().cpu().item())
        pv_sc = float(pm_eff["cv_scale"][u, pv_i].detach().cpu().item())
        if not (math.isfinite(pv_sc) and pv_sc > 1e-9):
            pv_sc = 1.0
        if not math.isfinite(pv_off):
            pv_off = 0.0
    else:
        pv_off = 0.0
        pv_sc = 1.0

    pv0_n = float(yt0_eff[pv_i].item())
    if not math.isfinite(pv0_n):
        pv0_n = 0.5
    plo_n = float(t0_eff["plo"][u, pv_i].detach().cpu().item()) if "plo" in t0_eff else 0.0
    phi_n = float(t0_eff["phi"][u, pv_i].detach().cpu().item()) if "phi" in t0_eff else 1.0
    if math.isfinite(plo_n) and math.isfinite(phi_n) and (phi_n > plo_n + 1e-4) and abs(plo_n) < 1e3 and abs(phi_n) < 1e3:
        lo_n = min(plo_n, pv0_n - 0.15)
        hi_n = max(phi_n, pv0_n + 0.15)
    else:
        lo_n = min(0.0, pv0_n - 0.25)
        hi_n = max(1.0, pv0_n + 0.25)
    if hi_n <= lo_n + 1e-4:
        lo_n, hi_n = pv0_n - 0.5, pv0_n + 0.5
    sp_lo = pv_off + lo_n * pv_sc
    sp_hi = pv_off + hi_n * pv_sc
    return pv_unit, pv_off, pv_sc, sp_lo, sp_hi


def _extract_unit_pv_info(
    batch: ProcessBatch,
    u: int,
    pv_idx: int,
    *,
    pm: Optional[Mapping[str, Any]],
    t0: Mapping[str, torch.Tensor],
    yt0_u: torch.Tensor,
) -> tuple[str, float, float, float, float]:
    """Backwards-compatible alias delegating to `resolve_pv_physical_write_point`."""
    return resolve_pv_physical_write_point(batch, u, pv_idx, pm=pm, t0=t0, yt0_u=yt0_u)


def _derive_inner_pi_params(
    batch: ProcessBatch,
    u: int,
    mv_idx: int,
    cap: PortCapability,
    *,
    P0: Mapping[str, torch.Tensor],
    kp_gain_frac: float = 0.45,
    ti_mult: float = 1.0,
    pv_idx_override: Optional[int] = None,
    period_ticks: int = 1,
    delay_ticks: int = 0,
    st0: Optional[SimState] = None,
    st0_unit_idx: Optional[int] = None,
) -> tuple[int, float, float]:
    """Derive `(inner_pv_idx, sign_matched_kp, physical_second_ti)` using Skogestad SIMC / IMC rules.

    Explicitly accounts for:
      - transport dead time `P0["dead"]` (and mechanistic `mech_groups.din`) scaled by load time-warp `phi`
      - exact RHP inverse-response zero time constant `beta = Re(c1/p1 + c0/p2)` recovered from ZOH residues
      - dominant & secondary poles (`p1r, p1i, p2r, p2i`, including slow tail modes & underdamped resonance)
      - serial row lags (`nlag * tlag`) and actuator positioner lag (`aa`) via Skogestad's Half-Rule
      - integrating rows (`integ > 0`, `tint`) using exact IPDT SIMC (`T_I >= 4 * max(tau_c + theta, 1/(kp*k'))`)
      - local static valve / output nonlinearity slope (`valve_flow`, `valve_authority`, `output_curve`)
      - discrete sampling + wiring command transport delay (`delay_ticks + 0.5 * (period_ticks - 1) + 0.5`)
    """
    K_u = P0["K"][u].detach().cpu()
    dt_u = max(float(batch.c["dt"][u].detach().cpu().item()), 1e-3)

    if pv_idx_override is not None:
        pv_idx = int(pv_idx_override)
        gain_val = float(K_u[pv_idx, mv_idx].item())
    else:
        # Prefer the paired process PV if it has non-negligible steady-state gain; otherwise pick strongest eligible PV
        pv_idx = int(cap.eligible_inner_pvs[0])
        gain_val = float(K_u[pv_idx, mv_idx].item())
        if abs(gain_val) < 1e-4 and len(cap.eligible_inner_pvs) > 1:
            best_pv = max(cap.eligible_inner_pvs, key=lambda r: abs(float(K_u[int(r), mv_idx].item())))
            cand_g = float(K_u[int(best_pv), mv_idx].item())
            if abs(cand_g) > abs(gain_val):
                pv_idx = int(best_pv)
                gain_val = cand_g

    if abs(gain_val) >= 1e-6:
        sign_k = 1.0 if gain_val > 0.0 else -1.0
        mag_k = abs(gain_val)
    else:
        ps = float(batch.c["psign"][u, mv_idx].detach().cpu().item()) if "psign" in batch.c else 1.0
        sign_k = 1.0 if ps >= 0.0 else -1.0
        mag_k = 1.0

    # Local static nonlinearity slope multiplier >= 1.0 (protects steep pH/exp curves without flipping sign_k)
    nl_mult = 1.0
    st_u = int(u if st0_unit_idx is None else st0_unit_idx)
    if st0 is not None and 0 <= st_u < int(st0.v.shape[0]):
        v0 = st0.v[st_u : st_u + 1].detach().cpu()
        xv0 = st0.xv[st_u : st_u + 1].detach().cpu()
        wa_u = P0["wa"][u : u + 1].detach().cpu() if "wa" in P0 else torch.zeros_like(v0)
        ck_u = batch.c["curve_kind"][u : u + 1].detach().cpu() if "curve_kind" in batch.c else None
        wb_u = (
            P0["wb"][u : u + 1].detach().cpu()
            if "wb" in P0
            else (batch.c["wb"][u : u + 1].detach().cpu() if "wb" in batch.c else None)
        )
        wc_u = (
            P0["wc"][u : u + 1].detach().cpu()
            if "wc" in P0
            else (batch.c["wc"][u : u + 1].detach().cpu() if "wc" in batch.c else None)
        )
        dh = abs(float(output_curve_deriv(v0, wa_u, ck_u, wb_u, wc_u)[0, pv_idx].item()))
        if "gam" in P0:
            gam_u = P0["gam"][u : u + 1].detach().cpu()
            dq = abs(float(valve_flow_deriv(xv0, gam_u)[0, mv_idx].item()))
            if "mv_gain" in P0 and "q_anchor" in batch.c:
                mvf_u = (batch.c["mvf"] if "mvf" in batch.c else batch.c["mvm"])[u : u + 1].detach().cpu()
                q_raw = valve_flow(xv0, gam_u, mvf_u)
                dq *= abs(
                    float(
                        valve_authority_deriv(
                            q_raw,
                            batch.c["q_anchor"][u : u + 1].detach().cpu(),
                            P0["mv_gain"][u : u + 1].detach().cpu(),
                        )[0, mv_idx].item()
                    )
                )
        else:
            dq = 1.0
        if math.isfinite(dh) and math.isfinite(dq):
            nl_mult = max(1.0, min(40.0, dh * dq))
    else:
        ck = int(batch.c["curve_kind"][u, pv_idx].detach().cpu().item()) if "curve_kind" in batch.c else 0
        wa = abs(float(P0["wa"][u, pv_idx].detach().cpu().item())) if "wa" in P0 else 0.0
        if ck == 3:  # ph_sigmoid max slope ~ k/4
            nl_mult = max(1.0, min(25.0, 0.35 * wa))
        elif ck == 1:  # asymmetric_exp
            nl_mult = max(1.0, min(20.0, wa + 1.0))
        elif ck == 0:
            nl_mult = max(1.0, 1.0 + wa)

    mag_k_eff = mag_k * nl_mult

    # Effective dead time (ticks), respecting load time-warp phi and mechanistic input transport delays
    dead_raw = float(P0["dead"][u, pv_idx, mv_idx].detach().cpu().item()) if "dead" in P0 else 0.0
    for g in batch.mech_groups:
        idx_list = g.idx.detach().cpu().tolist()
        if u in idx_list:
            loc_i = idx_list.index(u)
            chans = g.chan[loc_i].detach().cpu().tolist()
            dins = g.din[loc_i].detach().cpu().tolist()
            for ch_i, d_i in zip(chans, dins):
                if int(ch_i) == mv_idx:
                    dead_raw = max(dead_raw, float(d_i))
    warp_on = ("warp" in batch.c) and (float(batch.c["warp"][u].detach().cpu().item()) > 0.5)
    phi_st = (
        float(st0.phi[st_u].detach().cpu().item())
        if (st0 is not None and 0 <= st_u < int(st0.phi.shape[0]))
        else 1.0
    )
    if not math.isfinite(phi_st):
        phi_st = 1.0
    phi_eff = min(max(phi_st, 0.33), 0.65) if warp_on else max(phi_st, 0.33)
    dead_t = max(0.0, dead_raw) / phi_eff

    # Poles, exact RHP zero beta, and resonant damping ratio zeta (all in ticks)
    p1r = float(P0["p1r"][u, pv_idx, mv_idx].detach().cpu().item()) if "p1r" in P0 else -0.25
    p1i = float(P0["p1i"][u, pv_idx, mv_idx].detach().cpu().item()) if "p1i" in P0 else 0.0
    p2r = float(P0["p2r"][u, pv_idx, mv_idx].detach().cpu().item()) if "p2r" in P0 else -0.50
    p2i = float(P0["p2i"][u, pv_idx, mv_idx].detach().cpu().item()) if "p2i" in P0 else 0.0
    c0r = float(P0["c0r"][u, pv_idx, mv_idx].detach().cpu().item()) if "c0r" in P0 else 1.0
    c0i = float(P0["c0i"][u, pv_idx, mv_idx].detach().cpu().item()) if "c0i" in P0 else 0.0
    c1r = float(P0["c1r"][u, pv_idx, mv_idx].detach().cpu().item()) if "c1r" in P0 else 0.0
    c1i = float(P0["c1i"][u, pv_idx, mv_idx].detach().cpu().item()) if "c1i" in P0 else 0.0

    is_first = ((c1r * c1r + c1i * c1i) < 1e-12) and (abs(c0r - 1.0) < 1e-6) and (abs(c0i) < 1e-6)
    theta_rhp_t = 0.0
    osc_gain_derate = 1.0
    lags: list[float] = []

    if is_first:
        lags.append(1.0 / max(abs(p1r), 1e-3) / phi_eff)
    else:
        p1 = complex(p1r, p1i)
        p2 = complex(p2r, p2i)
        c0 = complex(c0r, c0i)
        c1 = complex(c1r, c1i)
        if abs(p1) > 1e-9 and abs(p2) > 1e-9:
            beta_t = float((c1 / p1 + c0 / p2).real) / phi_eff
            if math.isfinite(beta_t) and beta_t > 0.0:
                theta_rhp_t = beta_t
        if abs(p1i) > 1e-6:
            mag_p1 = math.hypot(p1r, p1i)
            wn = mag_p1 * phi_eff
            zeta = max(abs(p1r) / max(mag_p1, 1e-9), 0.08)
            tau_osc = 1.0 / max(wn, 1e-3)
            lags.append(tau_osc)
            if zeta < 0.707:
                osc_gain_derate = min(1.0, 1.5 * zeta)
                theta_rhp_t += (1.0 - zeta) * tau_osc
        else:
            lags.append(1.0 / max(abs(p1r), 1e-3) / phi_eff)
            lags.append(1.0 / max(abs(p2r), 1e-3) / phi_eff)

    # Extra serial row lags `nlag * tlag` and actuator positioner lag `aa`
    nlag = int(batch.c["nlag"][u, pv_idx].detach().cpu().item()) if "nlag" in batch.c else 0
    if nlag > 0 and "tlag" in P0:
        tl = float(P0["tlag"][u, pv_idx].detach().cpu().item()) / phi_eff
        if math.isfinite(tl) and tl > 0.0:
            for _ in range(min(nlag, 2)):
                lags.append(tl)

    aa = float(batch.c["aa"][u, mv_idx].detach().cpu().item()) if "aa" in batch.c else 0.0
    if 0.05 < aa < 0.999:
        lags.append(-1.0 / math.log(aa))

    # Discrete causal loop + wiring transport delay (ticks)
    theta_wire_t = max(0.0, float(delay_ticks)) + 0.5 * max(0, int(period_ticks) - 1) + 0.5
    is_integ = ("integ" in batch.c) and (float(batch.c["integ"][u, pv_idx].detach().cpu().item()) > 0.5)
    g_scale = max(float(kp_gain_frac), 1e-3) / 0.45

    if is_integ:
        tint = float(batch.c["tint"][u, pv_idx].detach().cpu().item()) if "tint" in batch.c else 30.0
        k_prime = mag_k_eff / max(tint, 1.0)
        theta_tot = dead_t + theta_rhp_t + sum(lags) + theta_wire_t
        tau_c = max(1.8 * theta_tot, 6.0)
        kp_mag = g_scale * osc_gain_derate / max(k_prime * (tau_c + theta_tot), 1e-6)
        kp_mag = min(kp_mag, 2.0, (1.5 * g_scale) / max(mag_k_eff, 0.25))
        kp_mag = max(0.005, kp_mag)
        tau_cross = 1.0 / max(kp_mag * k_prime, 1e-6)
        ti_ticks = max(4.0 * (tau_c + theta_tot), 4.0 * tau_cross, 8.0)
        ti_ticks = min(ti_ticks, 2000.0)
    else:
        lags.sort(reverse=True)
        tau_1 = lags[0] if lags else 4.0
        tau_2 = lags[1] if len(lags) > 1 else 0.0
        tau_rest = sum(lags[2:]) if len(lags) > 2 else 0.0
        # Skogestad Half-Rule reduction to FOPDT
        tau_eff = tau_1 + 0.5 * tau_2
        theta_lags = 0.5 * tau_2 + tau_rest
        theta_tot = dead_t + theta_rhp_t + theta_lags + theta_wire_t

        tau_c = max(1.6 * theta_tot, 2.5)
        kp_loop_simc = g_scale * osc_gain_derate * (0.55 * tau_eff / max(tau_c + theta_tot, 1.0))
        kp_loop = min(float(kp_gain_frac) * osc_gain_derate, kp_loop_simc)
        kp_mag = max(0.005, min(2.0, kp_loop / max(mag_k_eff, 0.25)))
        kp_loop_eff = kp_mag * mag_k_eff

        # Dual SIMC stability lower bound: lag-damping bound + dead-time integral phase-margin bound
        ti_damp = (2.8 * kp_loop_eff * tau_eff) / ((1.0 + kp_loop_eff) ** 2)
        ti_dead = kp_loop_eff * (tau_c + theta_tot)
        ti_ticks = max(2.5, ti_damp, ti_dead, min(tau_eff, 4.0 * (tau_c + theta_tot)))
        ti_ticks = min(ti_ticks, 600.0)

    kp = sign_k * kp_mag
    ti = max(1.0, ti_ticks * dt_u * float(ti_mult))
    return pv_idx, float(kp), float(ti)


def _apply_mimo_blt_detuning(
    channels: list[ChannelWiringSpec],
    *,
    P0: Mapping[str, torch.Tensor],
    u: int,
    dt_u: float,
    skip_indices: frozenset[int] = frozenset(),
) -> list[ChannelWiringSpec]:
    """Apply per-unit decentralized MIMO BLT detuning when `>= 2` simultaneous `outer_pi_sp` loops couple strongly.

    Strictly per-unit (batch-size, ordering, and rebucketing invariant) and sign-preserving so
    `certify_channel_write_point_prior` signs never change. Channels in `skip_indices` (e.g.
    intentional mistuned inner-PI stress channels) are left untouched.
    """
    outer_pos = [
        idx
        for idx, ch in enumerate(channels)
        if ch.role == "outer_pi_sp" and ch.inner_pv_idx is not None and ch.mv_idx is not None
    ]
    if len(outer_pos) < 2 or "K" not in P0:
        return channels
    K_u = P0["K"][u].detach().cpu()
    pvs = [int(channels[idx].inner_pv_idx) for idx in outer_pos]  # type: ignore[arg-type]
    mvs = [int(channels[idx].mv_idx) for idx in outer_pos]  # type: ignore[arg-type]
    K_sub = K_u[pvs][:, mvs].to(torch.float64)
    if not bool(torch.isfinite(K_sub).all().item()):
        return channels
    D_diag = torch.diag(K_sub)
    if not bool((D_diag.abs() > 1e-6).all().item()):
        return channels
    try:
        E = (K_sub - torch.diag(D_diag)) @ torch.diag(1.0 / D_diag)
        rho_E = float(torch.linalg.eigvals(E).abs().max().item())
        ki_vec = torch.tensor(
            [float(channels[idx].kp) / max(float(channels[idx].ti) / max(dt_u, 1e-3), 1e-6) for idx in outer_pos],
            dtype=torch.float64,
        )
        eigs_m = torch.linalg.eigvals(K_sub * ki_vec[None, :])
        re_e = eigs_m.real
        im_e = eigs_m.imag.abs()
        min_zeta = float((re_e / torch.hypot(re_e, im_e).clamp_min(1e-9)).min().item())
    except RuntimeError:
        return channels

    if (not math.isfinite(rho_E)) or (not math.isfinite(min_zeta)):
        return channels
    if rho_E <= 0.70 and min_zeta >= 0.50:
        return channels

    F_blt = max(1.0, 1.0 + 1.5 * max(0.0, rho_E - 0.50))
    if min_zeta < 0.50:
        F_blt = max(F_blt, 2.0 / max(min_zeta, 0.15))
    F_blt = min(F_blt, 6.0)
    if F_blt <= 1.0 + 1e-6:
        return channels

    out = list(channels)
    for idx in outer_pos:
        if idx in skip_indices:
            continue
        ch = out[idx]
        kp_s = float(ch.kp)
        sgn = 1.0 if kp_s >= 0.0 else -1.0
        new_kp = sgn * max(0.005, abs(kp_s) / F_blt)
        new_ti = max(1.0, min(2000.0 * max(dt_u, 1e-3), float(ch.ti) * F_blt))
        out[idx] = replace(ch, kp=new_kp, ti=new_ti)
    return out


def enumerate_valid_wiring_templates_for_unit(
    batch: ProcessBatch,
    unit_idx: int,
    recipe: WorkOrderRecipe,
    *,
    unit_id: Optional[str] = None,
    builtin_regulators: Optional[Any] = None,
) -> tuple[WiringTemplate, ...]:
    """Enumerate strictly capability-valid wiring templates for episode `unit_idx`.

    Partitioned first by `(recipe.partition_family, recipe.partition_topology)`, enforces all 3
    compile-time capability laws, derives sign-matched inner-PI `kp`, physical-second `ti`, and
    complete `write_offset`/`write_scale`/`write_unit`/`sp_lo`/`sp_hi` so `ControlV1` point-table
    projection succeeds unconditionally. Uses ZERO plant-name branching.
    """
    u = int(unit_idx)
    if u < 0:
        u += batch.n
    if u < 0 or u >= batch.n:
        raise IndexError(f"unit_idx={unit_idx} out of range for batch.n={batch.n}")

    caps_u = inspect_plant_port_capabilities(batch, builtin_regulators=builtin_regulators, episode=u)
    pm = batch.meta.get("phys_map")
    seg0 = batch.seg_at(0)
    P0 = batch.params(seg0, 0)
    t0 = batch.task(seg0, 0)
    st0_base = reset(batch.select_units([u]), calm=True)
    yt0_u = st0_base.yt[0].detach().cpu()

    active_mvs = [j for j in range(batch.nmv) if caps_u[j].active]
    wrap_eligible = [
        j
        for j in active_mvs
        if (not caps_u[j].has_builtin_regulator)
        and caps_u[j].has_write_auth
        and len(caps_u[j].eligible_inner_pvs) > 0
    ]

    mid_kp_frac = 0.5 * (float(recipe.kp_gain_frac_range[0]) + float(recipe.kp_gain_frac_range[1]))
    mid_ti_mult = 0.5 * (float(recipe.ti_mult_range[0]) + float(recipe.ti_mult_range[1]))
    u_tag = str(unit_id) if unit_id is not None else f"{recipe.partition_family}:{recipe.partition_topology}:u{u:04d}"

    # Precompute per-MV direct & outer_pi_sp channel specs
    direct_specs: dict[int, ChannelWiringSpec] = {}
    outer_specs: dict[int, ChannelWiringSpec] = {}
    for j in range(batch.nmv):
        cap = caps_u[j]
        dev_id = f"{u_tag}:mv{j}:{cap.port_name}"
        mv_unit, mv_off, mv_sc = resolve_mv_physical_write_point(batch, u, j, cap=cap, pm=pm)

        if cap.has_builtin_regulator:
            direct_specs[j] = ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=dev_id,
                write_tag=f"{cap.port_name}.SP",
                write_unit=mv_unit,
                role="built_in_sp",
                readback_source="sp_readback",
                fallback_on_remote_loss="inner_auto",
                expose_role_to_policy=recipe.expose_role_to_policy,
                write_offset=mv_off,
                write_scale=mv_sc,
                zero_delta_policy=recipe.zero_delta_policy,
            )
        else:
            direct_specs[j] = ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=dev_id,
                write_tag=f"{cap.port_name}.CMD",
                write_unit=mv_unit,
                role="direct_actuator",
                readback_source="actuator_pos",
                fallback_on_remote_loss="field_local_manual",
                expose_role_to_policy=recipe.expose_role_to_policy,
                write_offset=mv_off,
                write_scale=mv_sc,
                zero_delta_policy=recipe.zero_delta_policy,
            )

        if j in wrap_eligible:
            pv_idx, kp_val, ti_val = _derive_inner_pi_params(
                batch,
                u,
                j,
                cap,
                P0=P0,
                kp_gain_frac=mid_kp_frac,
                ti_mult=mid_ti_mult,
                st0=st0_base,
                st0_unit_idx=0,
            )
            pv_unit, pv_off, pv_sc, sp_lo, sp_hi = _extract_unit_pv_info(
                batch, u, pv_idx, pm=pm, t0=t0, yt0_u=yt0_u
            )
            outer_specs[j] = ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=dev_id,
                write_tag=f"{cap.port_name}.SP",
                write_unit=pv_unit,
                role="outer_pi_sp",
                inner_pv_idx=pv_idx,
                kp=kp_val,
                ti=ti_val,
                anti_windup=True,
                readback_source="sp_readback",
                fallback_on_remote_loss="inner_auto",
                expose_role_to_policy=recipe.expose_role_to_policy,
                sp_lo=sp_lo,
                sp_hi=sp_hi,
                write_offset=pv_off,
                write_scale=pv_sc,
                zero_delta_policy=recipe.zero_delta_policy,
            )

    def _build_mode_patterns(mode: str) -> list[tuple[str, tuple[ChannelWiringSpec, ...]]]:
        m_low = str(mode).strip().lower()
        if m_low in ("all_direct", "direct", "native_only"):
            return [(m_low, tuple(direct_specs[j] for j in range(batch.nmv)))]
        if m_low in ("all_sp", "sp", "all_outer_pi"):
            return [(m_low, tuple(outer_specs.get(j, direct_specs[j]) for j in range(batch.nmv)))]
        if m_low in ("mixed_direct_sp", "mixed", "mixed_hi", "mixed_lo"):
            if len(wrap_eligible) >= 2:
                half = len(wrap_eligible) // 2
                hi_set = set(wrap_eligible[half:])
                lo_set = set(wrap_eligible[:half])
                chs_hi = tuple(outer_specs[j] if j in hi_set else direct_specs[j] for j in range(batch.nmv))
                chs_lo = tuple(outer_specs[j] if j in lo_set else direct_specs[j] for j in range(batch.nmv))
                if m_low == "mixed_hi":
                    return [("mixed_hi", chs_hi)]
                if m_low == "mixed_lo":
                    return [("mixed_lo", chs_lo)]
                return [("mixed_hi", chs_hi), ("mixed_lo", chs_lo)]
            if len(wrap_eligible) == 1:
                # If a native SP exists, direct on the 1 wrap_eligible port is already mixed; otherwise outer_pi_sp
                has_native = any(caps_u[j].has_builtin_regulator for j in active_mvs)
                j0 = wrap_eligible[0]
                chs = tuple(
                    (direct_specs[j] if has_native else outer_specs[j]) if j == j0 else direct_specs[j]
                    for j in range(batch.nmv)
                )
                return [(m_low, chs)]
            return [(m_low, tuple(direct_specs[j] for j in range(batch.nmv)))]
        if m_low == "unknown_role":
            chs = tuple(
                replace(direct_specs[j], role="unknown", expose_role_to_policy=False)
                if (caps_u[j].active and not caps_u[j].has_builtin_regulator)
                else direct_specs[j]
                for j in range(batch.nmv)
            )
            return [("unknown_role", chs)]
        raise ValueError(
            f"Unsupported wiring_mode={mode!r}; expected one of "
            "('all_direct', 'all_sp', 'mixed_direct_sp', 'mixed_hi', 'mixed_lo', 'native_only', 'unknown_role')"
        )

    templates: list[WiringTemplate] = []
    seen_sigs: set[tuple[WiringRole, ...]] = set()
    mode_weights = (
        recipe.wiring_mode_weights
        if recipe.wiring_mode_weights is not None
        else tuple(1.0 for _ in recipe.wiring_modes)
    )
    for mode_name, m_weight in zip(recipe.wiring_modes, mode_weights):
        patterns = _build_mode_patterns(mode_name)
        sub_w = float(m_weight) / float(max(len(patterns), 1))
        for sub_name, chs in patterns:
            roles_sig = tuple(ch.role for ch in chs)
            if roles_sig in seen_sigs:
                continue
            seen_sigs.add(roles_sig)
            role_code = ",".join(roles_sig)
            tid = f"{recipe.partition_family}:{recipe.partition_topology}:{sub_name}:[{role_code}]"
            templates.append(
                WiringTemplate(
                    template_id=tid,
                    mode=sub_name,
                    partition_family=recipe.partition_family,
                    partition_topology=recipe.partition_topology,
                    roles=roles_sig,
                    channels=chs,
                    weight=sub_w,
                )
            )
    return tuple(templates)


# ---------------------------------------------------------------------------
# Single-Registry Layered Fingerprinting & Unit Records (Physical vs View)
# ---------------------------------------------------------------------------
_VIEW_ONLY_C_KEYS: frozenset[str] = frozenset({"rb_mode", "rb_delay", "rb_stale_period"})


def _json_safe_value(val: Any) -> Any:
    """Convert tensors / floats / infs cleanly into RFC-8259 JSON-safe values (`allow_nan=False`)."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, torch.Tensor):
        return _json_safe_value(val.detach().cpu().tolist())
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    return str(val)


def _update_hash_tensor(h: "hashlib._Hash", name: str, t: Optional[torch.Tensor]) -> None:
    h.update(name.encode("utf-8"))
    if t is None:
        h.update(b"<NONE>")
        return
    arr = t.detach().cpu().contiguous().numpy()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())


def _slice_unit_tensor(t: Optional[torch.Tensor], u: int, n: int) -> Optional[torch.Tensor]:
    if t is None:
        return None
    if t.ndim > 0 and int(t.shape[0]) == int(n):
        return t[u]
    return t


def _live_plant_fingerprint(plant: Any) -> str:
    """Compute a live (uncached) cross-platform canonical SHA-1 fingerprint of a symbolic `Plant`."""
    h = hashlib.sha1()
    meta_payload = dict(
        name=str(getattr(plant, "name", "")),
        dt=float(getattr(plant, "dt", 0.0)),
        time_unit=float(getattr(plant, "time_unit", 1.0)),
        substeps=int(getattr(plant, "substeps", 1)),
        refresh=bool(getattr(plant, "refresh", False)),
        nx=int(getattr(plant, "nx", 0)),
        nw=int(getattr(plant, "nw", 0)),
        np=int(getattr(plant, "np", 0)),
        ny=int(getattr(plant, "ny", 0)),
        xs=[
            (str(s["name"]), float(s["lo"]), float(s["hi"]), float(s["scale"]), float(s["mass"]))
            for s in getattr(plant, "xs", ())
        ],
        ws=[
            (
                str(w["name"]),
                str(w["kind"]),
                float(w["lo"]),
                float(w["hi"]),
                float(w["nom"]),
                float(w.get("slew", 0.0)),
                bool(w.get("measured", False)),
            )
            for w in getattr(plant, "ws", ())
        ],
        ps=[
            (str(p["name"]), float(p["nom"]), float(p["lo"]), float(p["hi"]))
            for p in getattr(plant, "ps", ())
        ],
        ys=[
            (
                str(o["name"]),
                None if o.get("range") is None else [None if x is None else float(x) for x in o["range"]],
                None if o.get("band") is None else float(o["band"]),
                None if o.get("lo") is None else float(o["lo"]),
                None if o.get("hi") is None else float(o["hi"]),
                None if o.get("trip") is None else (
                    [None if x is None else float(x) for x in o["trip"]]
                    if isinstance(o["trip"], (list, tuple))
                    else float(o["trip"])
                ),
            )
            for o in getattr(plant, "ys", ())
        ],
    )
    meta_hdr = json.dumps(
        canonicalize_fingerprint_meta(meta_payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    h.update(meta_hdr.encode("utf-8"))
    if hasattr(plant, "table") and callable(plant.table):
        for kind in ("f", "fj", "y"):
            h.update(f"|{kind}:".encode("ascii"))
            update_hash_compiled_table(h, plant.table(kind))
    return h.hexdigest()


def _build_fingerprint_context(
    batch: ProcessBatch,
    initial_state: SimState,
    *,
    plan_steps: int,
    handover_tick: int,
    fixed_nseg: int,
) -> dict[str, Any]:
    n = int(batch.n)
    unit_mech: dict[int, tuple[Any, int, Any, str]] = {}
    plant_fp_cache: dict[int, str] = {}
    for g in batch.mech_groups:
        idx_list = g.idx.detach().cpu().tolist()
        pid_list = g.m.pid.detach().cpu().tolist() if hasattr(g.m, "pid") else [0] * len(idx_list)
        for loc_i, u_i in enumerate(idx_list):
            p_obj = g.m.plants[int(pid_list[loc_i])]
            pk = id(p_obj)
            if pk not in plant_fp_cache:
                plant_fp_cache[pk] = _live_plant_fingerprint(p_obj)
            unit_mech[int(u_i)] = (g, int(loc_i), p_obj, plant_fp_cache[pk])

    is_unpaired = bool(batch.meta.get("unpaired", False))
    obs_norm = observe(batch, initial_state, int(handover_tick), units="normalized", unpaired=is_unpaired)
    obs_phys = (
        observe(batch, initial_state, int(handover_tick), units="physical", unpaired=is_unpaired)
        if batch.meta.get("phys_map") is not None
        else None
    )
    t_handover = batch.task(batch.seg_at(int(handover_tick)), int(handover_tick))
    return {
        "n": n,
        "batch": batch,
        "initial_state": initial_state,
        "plan_steps": int(plan_steps),
        "handover_tick": int(handover_tick),
        "fixed_nseg": int(fixed_nseg),
        "unit_mech": unit_mech,
        "is_unpaired": is_unpaired,
        "obs_norm": obs_norm,
        "obs_phys": obs_phys,
        "t_handover": t_handover,
    }


def _digest_unit_fact_field(field_name: str, u: int, ctx: Mapping[str, Any]) -> bytes:
    """Compute canonical SHA-256 digest bytes for one `(WORK_ORDER_FACT_FIELDS entry, unit u)`."""
    h = hashlib.sha256()
    batch: ProcessBatch = ctx["batch"]
    st: SimState = ctx["initial_state"]
    n: int = ctx["n"]
    w: Optional[CompiledWiring] = batch.wiring_spec
    ws = st.wiring_state
    ht: int = ctx["handover_tick"]

    if field_name == "equation_and_solver":
        um = ctx["unit_mech"].get(u)
        if um is not None:
            g, loc_i, p_obj, p_fp = um
            hdr = json.dumps(
                {
                    "engine": "mech_ros2",
                    "plant_name": str(p_obj.name),
                    "plant_fingerprint": str(p_fp),
                    "guard_mode": str(getattr(g.m, "guard_mode", "adaptive")),
                    "mech_substeps": int(getattr(g.m, "substeps", getattr(p_obj, "substeps", 1))),
                    "plant_substeps": int(getattr(p_obj, "substeps", 1)),
                    "plant_dt": float(getattr(p_obj, "dt", 0.0)),
                    "plant_time_unit": float(getattr(p_obj, "time_unit", 1.0)),
                },
                sort_keys=True,
            )
            h.update(hdr.encode("utf-8"))
            _update_hash_tensor(h, "m.pace", _slice_unit_tensor(g.m.pace, loc_i, int(g.m.n)))
            for gname in ("din", "chan", "wbase", "wscale", "rlo", "rspan", "orow", "P", "x0"):
                _update_hash_tensor(h, f"g.{gname}", getattr(g, gname)[loc_i])
        else:
            fid_u = int(batch.family_id[u].detach().cpu().item()) if batch.family_id is not None else -1
            hdr = json.dumps(
                {
                    "engine": "linear_kernel",
                    "dims": [int(x) for x in batch.dims[:4]],
                    "family_id": fid_u,
                },
                sort_keys=True,
            )
            h.update(hdr.encode("utf-8"))
        return h.digest()

    if field_name == "dynamics_P_segments":
        lay_hdr = json.dumps([[k, int(v[0]), int(v[1]), [int(s) for s in v[2]]] for k, v in sorted(batch.lay.items())])
        h.update(lay_hdr.encode("utf-8"))
        _update_hash_tensor(h, "P", batch.P[u])
        for sk in sorted(batch.start.keys()):
            _update_hash_tensor(h, f"start.{sk}", _slice_unit_tensor(batch.start[sk], u, n))
        return h.digest()

    if field_name == "task_T_segments":
        tlay_hdr = json.dumps([[k, int(v[0]), int(v[1]), [int(s) for s in v[2]]] for k, v in sorted(batch.tlay.items())])
        h.update(tlay_hdr.encode("utf-8"))
        _update_hash_tensor(h, "T", batch.T[u])
        return h.digest()

    if field_name == "schedule_clocks":
        hdr = json.dumps(
            {
                "plan_steps": int(ctx["plan_steps"]),
                "handover_tick": int(ht),
                "fixed_nseg": int(ctx["fixed_nseg"]),
                "s0": int(batch.s0),
                "dmax": int(batch.dmax),
            },
            sort_keys=True,
        )
        h.update(hdr.encode("utf-8"))
        for cname, cval in (
            ("seg_k", batch.seg_k),
            ("kinds", batch.kinds),
            ("ramp", batch.ramp),
            ("hold_k", batch.hold_k),
            ("k_first", batch.k_first),
            ("settled_k", batch.settled_k),
            ("tgt_ramp", batch.tgt_ramp),
        ):
            _update_hash_tensor(h, cname, _slice_unit_tensor(cval, u, n))
        return h.digest()

    if field_name == "physical_c_tensors":
        for ck in sorted(batch.c.keys()):
            if ck in _VIEW_ONLY_C_KEYS:
                continue
            _update_hash_tensor(h, f"c.{ck}", _slice_unit_tensor(batch.c[ck], u, n))
        return h.digest()

    if field_name == "faults_and_cap":
        if batch.faults is not None:
            for fn in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
                _update_hash_tensor(h, f"faults.{fn}", _slice_unit_tensor(getattr(batch.faults, fn), u, n))
        else:
            h.update(b"faults:<NONE>")
        if batch.cap is not None:
            for cn in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
                _update_hash_tensor(h, f"cap.{cn}", _slice_unit_tensor(getattr(batch.cap, cn), u, n))
        else:
            h.update(b"cap:<NONE>")
        return h.digest()

    if field_name == "wiring_inner_physics":
        if w is None:
            h.update(b"wiring:<NONE>")
            return h.digest()
        for wn in (
            "role_id",
            "inner_pv_idx",
            "kp",
            "ti",
            "anti_windup",
            "fallback_id",
            "linked_group_id",
            "has_initial_sp",
            "initial_sp",
            "initial_remote_auth",
            "initial_local_manual",
        ):
            _update_hash_tensor(h, f"w.{wn}", getattr(w, wn)[u])
        if w.auth_schedule is not None:
            for an in ("active", "kind", "k0", "dur"):
                _update_hash_tensor(h, f"auth_sched.{an}", getattr(w.auth_schedule, an)[u])
        else:
            h.update(b"auth_sched:<NONE>")
        caps_json = json.dumps(
            [
                {
                    "port_idx": int(cap.port_idx),
                    "has_builtin_regulator": bool(cap.has_builtin_regulator),
                    "builtin_regulator_kind": str(cap.builtin_regulator_kind),
                    "eligible_inner_pvs": [int(x) for x in cap.eligible_inner_pvs],
                    "active": bool(cap.active),
                    "has_write_auth": bool(cap.has_write_auth),
                    "device_capability": str(cap.device_capability),
                    "inner_loop_impl": str(cap.inner_loop_impl),
                }
                for cap in w.port_capabilities[u]
            ],
            sort_keys=True,
        )
        h.update(caps_json.encode("utf-8"))
        return h.digest()

    if field_name == "handover_physical_state":
        for f in fields(SimState):
            _update_hash_tensor(h, f"st.{f.name}", _slice_unit_tensor(getattr(st, f.name), u, n))
        if ws is not None:
            for wsf in (
                "integrator",
                "effective_sp",
                "prev_effective_sp",
                "drive_cmd",
                "prev_drive_cmd",
                "actual_pos",
                "last_sent_target",
                "auth_epoch",
                "remote_auth",
                "local_manual",
                "clock_tick",
                "clock_s",
                "adopted_cmd",
                "adopted_mask",
                "adopted_request_id",
                "active_write_tag_id",
                "active_point_id",
            ):
                _update_hash_tensor(h, f"ws.{wsf}", _slice_unit_tensor(getattr(ws, wsf), u, n))
            q = ws.in_flight
            for qf in (
                "valid",
                "value",
                "deliver_tick",
                "valid_until_tick",
                "issued_auth_epoch",
                "write_tag_id",
                "linked_group_id",
                "seq_id",
                "request_id",
                "sent_clipped",
                "send_tick",
            ):
                _update_hash_tensor(h, f"ws.in_flight.{qf}", getattr(q, qf)[u])
        return h.digest()

    if field_name == "actuator_slew_and_ranges":
        t_h = ctx["t_handover"]
        for cname in ("slew", "dt", "mvm"):
            _update_hash_tensor(h, f"c.{cname}", _slice_unit_tensor(batch.c.get(cname), u, n))
        for tname in ("ulo", "uhi"):
            _update_hash_tensor(h, f"t0.{tname}", _slice_unit_tensor(t_h.get(tname), u, n))
        if w is not None:
            for wn in (
                "period_ticks",
                "delay_ticks",
                "in_flight_policy_id",
                "zero_delta_policy_id",
                "ack_timeout_ticks",
                "has_sp_lo",
                "sp_lo",
                "has_sp_hi",
                "sp_hi",
                "write_offset",
                "write_scale",
            ):
                _update_hash_tensor(h, f"w.{wn}", getattr(w, wn)[u])
        return h.digest()

    if field_name == "controller_port_interface":
        spec_u = batch.public_spec(episode=u, units="physical", unpaired=bool(ctx["is_unpaired"]))
        iface_payload: dict[str, Any] = {
            "blind": bool(batch.blind),
            "unpaired": bool(ctx["is_unpaired"]),
            "row_names": list(spec_u.row_names),
            "mv_names": list(spec_u.mv_names),
            "cv_units": None if spec_u.cv_units is None else list(spec_u.cv_units),
            "mv_units": None if spec_u.mv_units is None else list(spec_u.mv_units),
            "row_perm": None if spec_u.row_perm is None else list(spec_u.row_perm),
            "mv_perm": None if spec_u.mv_perm is None else list(spec_u.mv_perm),
        }
        if w is not None:
            descs_u = w.public_write_point_descriptors(batch, episode=u, units="physical", k=ht, active_only=False)
            exp_row = w.expose_role_to_policy[u].detach().cpu().tolist()
            desc_dicts: list[dict[str, Any]] = []
            for d in descs_u:
                dd = d.to_dict()
                if not bool(exp_row[int(d.canonical_mv_idx)]):
                    dd["role"] = "unknown"
                    dd["inner_pv_idx"] = None
                    dd["inner_pv_name"] = None
                desc_dicts.append(_json_safe_value(dd))
            iface_payload["write_point_descriptors"] = desc_dicts
            iface_payload["write_tags"] = list(w.write_tags[u])
            iface_payload["write_units"] = list(w.write_units[u])
            iface_payload["physical_device_ids"] = list(w.physical_device_ids[u])
            _update_hash_tensor(h, "w.expose_role_to_policy", w.expose_role_to_policy[u])
            _update_hash_tensor(h, "w.policy_visible_role_id", w.policy_visible_role_id()[u])
        h.update(json.dumps(iface_payload, sort_keys=True, allow_nan=False).encode("utf-8"))
        pm = batch.meta.get("phys_map")
        if isinstance(pm, Mapping):
            for pk in sorted(pm.keys()):
                pv = pm[pk]
                if isinstance(pv, torch.Tensor):
                    _update_hash_tensor(h, f"phys_map.{pk}", _slice_unit_tensor(pv, u, n))
        return h.digest()

    if field_name == "readback_capability":
        if w is not None:
            _update_hash_tensor(h, "w.readback_source_id", w.readback_source_id[u])
            if w.readback_spec is not None:
                h.update(f"rb_ring_depth:{int(w.readback_spec.ring_depth)}".encode("ascii"))
                _update_hash_tensor(h, "w.rb.mode", w.readback_spec.mode[u])
                _update_hash_tensor(h, "w.rb.delay_ticks", w.readback_spec.delay_ticks[u])
                _update_hash_tensor(h, "w.rb.stale_period_ticks", w.readback_spec.stale_period_ticks[u])
            else:
                h.update(b"w.rb:<NONE>")
        if ws is not None:
            for rbf in ("curr_readback_val", "curr_readback_known", "prev_readback_val", "prev_readback_known"):
                _update_hash_tensor(h, f"ws.{rbf}", getattr(ws, rbf)[u])
            if ws.readback_buf is not None:
                for bfn in ("ring_val", "ring_known", "ring_tick", "stale_val", "stale_known", "stale_age", "curr_age", "prev_age"):
                    _update_hash_tensor(h, f"ws.rb_buf.{bfn}", getattr(ws.readback_buf, bfn)[u])
        for rk in sorted(_VIEW_ONLY_C_KEYS):
            if rk in batch.c:
                _update_hash_tensor(h, f"c.{rk}", _slice_unit_tensor(batch.c[rk], u, n))
        return h.digest()

    if field_name == "handover_public_obs":
        obs_norm: Mapping[str, torch.Tensor] = ctx["obs_norm"]
        for ok in sorted(obs_norm.keys()):
            _update_hash_tensor(h, f"obs_norm.{ok}", _slice_unit_tensor(obs_norm[ok], u, n))
        obs_phys: Optional[Mapping[str, torch.Tensor]] = ctx["obs_phys"]
        if obs_phys is not None:
            for ok in sorted(obs_phys.keys()):
                _update_hash_tensor(h, f"obs_phys.{ok}", _slice_unit_tensor(obs_phys[ok], u, n))
        return h.digest()

    raise KeyError(f"Unknown WORK_ORDER_FACT_FIELDS entry {field_name!r}")


def _compute_layered_fingerprints(
    batch: ProcessBatch,
    initial_state: SimState,
    *,
    plan_steps: int,
    handover_tick: int,
    fixed_nseg: int,
) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    """Compute `(physical_task_id, controller_view_id, unit_physical_task_ids, unit_controller_view_ids)`
    from the SINGLE declarative `WORK_ORDER_FACT_FIELDS` registry."""
    ctx = _build_fingerprint_context(
        batch,
        initial_state,
        plan_steps=plan_steps,
        handover_tick=handover_tick,
        fixed_nseg=fixed_nseg,
    )
    n = int(batch.n)
    dims_hdr = json.dumps({"schema": WORK_ORDER_SCHEMA, "dims": [int(x) for x in batch.dims[:4]]}, sort_keys=True).encode("utf-8")
    unit_phys_ids: list[str] = []
    unit_view_ids: list[str] = []

    for u in range(n):
        h_phys = hashlib.sha256()
        h_phys.update(b"unit_physical_task:")
        h_phys.update(dims_hdr)
        h_view = hashlib.sha256()
        h_view.update(b"unit_controller_view:")
        h_view.update(dims_hdr)

        for ff in WORK_ORDER_FACT_FIELDS:
            fb = _digest_unit_fact_field(ff.name, u, ctx)
            tag = f"|{ff.name}:".encode("utf-8")
            if ff.layer in ("physical", "both"):
                h_phys.update(tag)
                h_phys.update(fb)
            if ff.layer in ("controller_view", "both"):
                h_view.update(tag)
                h_view.update(fb)

        unit_phys_ids.append(h_phys.hexdigest())
        unit_view_ids.append(h_view.hexdigest())

    phys_order = hashlib.sha256(
        json.dumps(
            {
                "schema": WORK_ORDER_SCHEMA,
                "layer": "physical_task",
                "dims": [int(x) for x in batch.dims[:4]],
                "unit_physical_task_ids": unit_phys_ids,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    view_order = hashlib.sha256(
        json.dumps(
            {
                "schema": WORK_ORDER_SCHEMA,
                "layer": "controller_view",
                "dims": [int(x) for x in batch.dims[:4]],
                "unit_controller_view_ids": unit_view_ids,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return phys_order, view_order, tuple(unit_phys_ids), tuple(unit_view_ids)


def _compute_schedule_fingerprint(
    batch: ProcessBatch,
    *,
    plan_steps: int,
    handover_tick: int,
    fixed_nseg: int,
) -> str:
    h = hashlib.sha256()
    hdr = json.dumps(
        {
            "schema": WORK_ORDER_SCHEMA,
            "n": int(batch.n),
            "dims": [int(x) for x in batch.dims[:4]],
            "plan_steps": int(plan_steps),
            "handover_tick": int(handover_tick),
            "fixed_nseg": int(fixed_nseg),
        },
        sort_keys=True,
    )
    h.update(hdr.encode("utf-8"))
    for name, t in (
        ("seg_k", batch.seg_k),
        ("kinds", batch.kinds),
        ("ramp", batch.ramp),
        ("hold_k", batch.hold_k),
        ("tgt_ramp", batch.tgt_ramp),
        ("dt", batch.c.get("dt")),
        ("an_T", batch.c.get("an_T")),
    ):
        _update_hash_tensor(h, name, t)
    if batch.faults is not None:
        for fn in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
            _update_hash_tensor(h, f"faults.{fn}", getattr(batch.faults, fn))
    if batch.cap is not None:
        for cn in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
            _update_hash_tensor(h, f"cap.{cn}", getattr(batch.cap, cn))
    w: Optional[CompiledWiring] = batch.wiring_spec
    if w is not None:
        for wn in (
            "role_id",
            "period_ticks",
            "delay_ticks",
            "in_flight_policy_id",
            "zero_delta_policy_id",
            "ack_timeout_ticks",
            "kp",
            "ti",
            "initial_remote_auth",
            "initial_local_manual",
        ):
            _update_hash_tensor(h, f"wiring.{wn}", getattr(w, wn))
        if w.auth_schedule is not None:
            for an in ("active", "kind", "k0", "dur"):
                _update_hash_tensor(h, f"auth_schedule.{an}", getattr(w.auth_schedule, an))
    return h.hexdigest()


def _compute_work_order_id(
    *,
    recipe: WorkOrderRecipe,
    seed: int,
    physical_task_id: str,
    controller_view_id: str,
    schedule_fingerprint: str,
    unit_ids: Sequence[str],
    unit_mother_families: Sequence[str],
    unit_topologies: Sequence[str],
    unit_wiring_ids: Sequence[str],
    unit_noise_keys: torch.Tensor,
    unit_action_seeds: torch.Tensor,
    unit_task_weights: torch.Tensor,
    paired_source_work_order_id: Optional[str],
) -> str:
    h = hashlib.sha256()
    payload = json.dumps(
        {
            "schema": WORK_ORDER_SCHEMA,
            "seed": int(seed),
            "recipe": recipe.to_dict(),
            "physical_task_id": str(physical_task_id),
            "controller_view_id": str(controller_view_id),
            "schedule_fingerprint": str(schedule_fingerprint),
            "paired_source_work_order_id": paired_source_work_order_id,
            "unit_ids": list(unit_ids),
            "unit_mother_families": list(unit_mother_families),
            "unit_topologies": list(unit_topologies),
            "unit_wiring_ids": list(unit_wiring_ids),
        },
        sort_keys=True,
    )
    h.update(payload.encode("utf-8"))
    _update_hash_tensor(h, "unit_noise_keys", unit_noise_keys)
    _update_hash_tensor(h, "unit_action_seeds", unit_action_seeds)
    _update_hash_tensor(h, "unit_task_weights", unit_task_weights)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Immutable HflashWorkOrder
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HflashWorkOrder:
    """Immutable, cryptographically fingerprinted Hflash execution work order.

    Locks per-unit wiring, schedules, separated 3-layer factual metadata, layered
    `physical_task_id` / `controller_view_id` fingerprints, and pre-bucketing
    noise/action/weight tensors BEFORE any slicing or rebucketing.
    """

    work_order_id: str
    schedule_fingerprint: str
    recipe: WorkOrderRecipe
    seed: int
    batch: ProcessBatch
    initial_state: SimState
    plan_steps: int
    handover_tick: int
    fixed_nseg: int
    unit_ids: tuple[str, ...]
    unit_mother_families: tuple[str, ...]
    unit_topologies: tuple[str, ...]
    unit_wiring_ids: tuple[str, ...]
    unit_wiring_roles: tuple[tuple[str, ...], ...]
    unit_execution_endpoints: tuple[tuple[str, ...], ...]
    unit_device_capabilities: tuple[tuple[DeviceCapability, ...], ...]
    unit_upper_write_points: tuple[tuple[WiringRole, ...], ...]
    unit_inner_loop_impls: tuple[tuple[InnerLoopImpl, ...], ...]
    unit_noise_keys: torch.Tensor
    unit_action_seeds: torch.Tensor
    unit_task_weights: torch.Tensor
    physical_task_id: str = ""
    controller_view_id: str = ""
    unit_physical_task_ids: tuple[str, ...] = ()
    unit_controller_view_ids: tuple[str, ...] = ()
    schema: str = WORK_ORDER_SCHEMA
    paired_source_work_order_id: Optional[str] = None

    @property
    def n_units(self) -> int:
        return int(self.batch.n)

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "HflashWorkOrder":
        """Slice a subset of units preserving every pre-bucketing locked seed, weight, and initial state."""
        raw_list = [int(i) for i in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
        if not raw_list:
            raise ValueError("select_units requires at least one index")
        n = self.n_units
        norm_idx = [i + n if i < 0 else i for i in raw_list]
        for i in norm_idx:
            if i < 0 or i >= n:
                raise IndexError(f"select_units index {i} out of range for n_units={n}")
        idx_t = torch.tensor(norm_idx, dtype=torch.long, device=self.batch.device)

        sub_batch = self.batch.select_units(norm_idx)
        sub_state = self.initial_state.select_units(norm_idx)
        sub_uids = tuple(self.unit_ids[i] for i in norm_idx)
        sub_fams = tuple(self.unit_mother_families[i] for i in norm_idx)
        sub_topos = tuple(self.unit_topologies[i] for i in norm_idx)
        sub_wids = tuple(self.unit_wiring_ids[i] for i in norm_idx)
        sub_wroles = tuple(self.unit_wiring_roles[i] for i in norm_idx)
        sub_endpts = tuple(self.unit_execution_endpoints[i] for i in norm_idx)
        sub_dcaps = tuple(self.unit_device_capabilities[i] for i in norm_idx)
        sub_uwps = tuple(self.unit_upper_write_points[i] for i in norm_idx)
        sub_ilimpls = tuple(self.unit_inner_loop_impls[i] for i in norm_idx)
        sub_nkeys = self.unit_noise_keys[idx_t.to(self.unit_noise_keys.device)].clone()
        sub_aseeds = self.unit_action_seeds[idx_t.to(self.unit_action_seeds.device)].clone()
        sub_weights = self.unit_task_weights[idx_t.to(self.unit_task_weights.device)].clone()

        sched_fp = _compute_schedule_fingerprint(
            sub_batch,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            fixed_nseg=self.fixed_nseg,
        )
        phys_id, view_id, u_phys_ids, u_view_ids = _compute_layered_fingerprints(
            sub_batch,
            sub_state,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            fixed_nseg=self.fixed_nseg,
        )
        wo_id = _compute_work_order_id(
            recipe=self.recipe,
            seed=self.seed,
            physical_task_id=phys_id,
            controller_view_id=view_id,
            schedule_fingerprint=sched_fp,
            unit_ids=sub_uids,
            unit_mother_families=sub_fams,
            unit_topologies=sub_topos,
            unit_wiring_ids=sub_wids,
            unit_noise_keys=sub_nkeys,
            unit_action_seeds=sub_aseeds,
            unit_task_weights=sub_weights,
            paired_source_work_order_id=self.paired_source_work_order_id,
        )
        return HflashWorkOrder(
            work_order_id=wo_id,
            schedule_fingerprint=sched_fp,
            recipe=self.recipe,
            seed=self.seed,
            batch=sub_batch,
            initial_state=sub_state,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            fixed_nseg=self.fixed_nseg,
            unit_ids=sub_uids,
            unit_mother_families=sub_fams,
            unit_topologies=sub_topos,
            unit_wiring_ids=sub_wids,
            unit_wiring_roles=sub_wroles,
            unit_execution_endpoints=sub_endpts,
            unit_device_capabilities=sub_dcaps,
            unit_upper_write_points=sub_uwps,
            unit_inner_loop_impls=sub_ilimpls,
            unit_noise_keys=sub_nkeys,
            unit_action_seeds=sub_aseeds,
            unit_task_weights=sub_weights,
            physical_task_id=phys_id,
            controller_view_id=view_id,
            unit_physical_task_ids=u_phys_ids,
            unit_controller_view_ids=u_view_ids,
            schema=self.schema,
            paired_source_work_order_id=self.paired_source_work_order_id,
        )

    def split_buckets(
        self,
        bucket_sizes: Sequence[int],
        order: Optional[Sequence[int]] = None,
    ) -> tuple["HflashWorkOrder", ...]:
        """Partition this work order into disjoint buckets with exact per-unit invariance."""
        sizes = [int(s) for s in bucket_sizes]
        if not sizes or any(s <= 0 for s in sizes):
            raise ValueError(f"bucket_sizes must contain positive integers, got {bucket_sizes!r}")
        if sum(sizes) != self.n_units:
            raise ValueError(f"sum(bucket_sizes)={sum(sizes)} != n_units={self.n_units}")
        if order is None:
            perm = list(range(self.n_units))
        else:
            perm = [int(i) for i in order]
            if sorted(perm) != list(range(self.n_units)):
                raise ValueError(f"order must be a permutation of 0..{self.n_units - 1}, got {order!r}")
        buckets: list[HflashWorkOrder] = []
        cursor = 0
        for sz in sizes:
            buckets.append(self.select_units(perm[cursor : cursor + sz]))
            cursor += sz
        return tuple(buckets)

    def verify_integrity(self) -> bool:
        """Verify structural, 3-layer factual, seed-lock, and live layered SHA-256 fingerprint integrity."""
        if self.schema != WORK_ORDER_SCHEMA:
            raise ValueError(f"Unsupported work order schema {self.schema!r}; expected {WORK_ORDER_SCHEMA!r}")
        if self.batch.wiring_spec is None:
            raise ValueError("HflashWorkOrder.batch.wiring_spec must not be None")
        if self.initial_state.wiring_state is None:
            raise ValueError("HflashWorkOrder.initial_state.wiring_state must not be None")
        n, nmv = self.batch.n, self.batch.nmv
        if int(self.initial_state.u.shape[0]) != n:
            raise ValueError(f"initial_state batch size {self.initial_state.u.shape[0]} != batch.n={n}")
        if self.plan_steps < 1 or self.handover_tick < 0 or self.fixed_nseg < 1:
            raise ValueError(
                f"Invalid horizon fields: plan_steps={self.plan_steps}, "
                f"handover_tick={self.handover_tick}, fixed_nseg={self.fixed_nseg}"
            )
        if self.paired_source_work_order_id is not None and not self.recipe.paired_diagnostic:
            raise ValueError("paired_source_work_order_id is only permitted when recipe.paired_diagnostic=True")

        for name, seq in (
            ("unit_ids", self.unit_ids),
            ("unit_mother_families", self.unit_mother_families),
            ("unit_topologies", self.unit_topologies),
            ("unit_wiring_ids", self.unit_wiring_ids),
            ("unit_wiring_roles", self.unit_wiring_roles),
            ("unit_execution_endpoints", self.unit_execution_endpoints),
            ("unit_device_capabilities", self.unit_device_capabilities),
            ("unit_upper_write_points", self.unit_upper_write_points),
            ("unit_inner_loop_impls", self.unit_inner_loop_impls),
            ("unit_physical_task_ids", self.unit_physical_task_ids),
            ("unit_controller_view_ids", self.unit_controller_view_ids),
        ):
            if len(seq) != n:
                raise ValueError(f"WorkOrder.{name} length {len(seq)} != batch.n={n}")

        for name, seq2d in (
            ("unit_wiring_roles", self.unit_wiring_roles),
            ("unit_execution_endpoints", self.unit_execution_endpoints),
            ("unit_device_capabilities", self.unit_device_capabilities),
            ("unit_upper_write_points", self.unit_upper_write_points),
            ("unit_inner_loop_impls", self.unit_inner_loop_impls),
        ):
            for u in range(n):
                if len(seq2d[u]) != nmv:
                    raise ValueError(f"WorkOrder.{name}[{u}] length {len(seq2d[u])} != nmv={nmv}")

        for tname, tval in (
            ("unit_noise_keys", self.unit_noise_keys),
            ("unit_action_seeds", self.unit_action_seeds),
            ("unit_task_weights", self.unit_task_weights),
        ):
            if tuple(tval.shape) != (n,):
                raise ValueError(f"WorkOrder.{tname} shape {tuple(tval.shape)} != {(n,)}")
        if not bool(torch.isfinite(self.unit_task_weights).all().item()) or bool((self.unit_task_weights <= 0).any().item()):
            raise ValueError("WorkOrder.unit_task_weights must be strictly positive and finite")

        exp_seeds = expand_unit_seeds(self.batch.seed, n, self.unit_noise_keys.device)
        if not torch.equal(exp_seeds, self.unit_noise_keys):
            raise ValueError("WorkOrder.unit_noise_keys diverged from batch.seed")

        # Verify 3-layer factual taxonomy matches CompiledWiring.channel_fact_layers exactly
        w: CompiledWiring = self.batch.wiring_spec
        for u in range(n):
            layers_u = w.channel_fact_layers(u)
            exp_dc = tuple(str(x["device_capability"]) for x in layers_u)
            exp_uwp = tuple(str(x["upper_write_point"]) for x in layers_u)
            exp_ili = tuple(str(x["inner_loop_impl"]) for x in layers_u)
            if self.unit_device_capabilities[u] != exp_dc:
                raise ValueError(f"unit_device_capabilities[{u}] mismatch: {self.unit_device_capabilities[u]} != {exp_dc}")
            if self.unit_upper_write_points[u] != exp_uwp:
                raise ValueError(f"unit_upper_write_points[{u}] mismatch: {self.unit_upper_write_points[u]} != {exp_uwp}")
            if self.unit_inner_loop_impls[u] != exp_ili:
                raise ValueError(f"unit_inner_loop_impls[{u}] mismatch: {self.unit_inner_loop_impls[u]} != {exp_ili}")

        re_sched = _compute_schedule_fingerprint(
            self.batch,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            fixed_nseg=self.fixed_nseg,
        )
        if re_sched != self.schedule_fingerprint:
            raise ValueError(f"schedule_fingerprint mismatch: stored={self.schedule_fingerprint}, actual={re_sched}")

        re_phys, re_view, re_u_phys, re_u_view = _compute_layered_fingerprints(
            self.batch,
            self.initial_state,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            fixed_nseg=self.fixed_nseg,
        )
        if re_u_phys != self.unit_physical_task_ids or re_phys != self.physical_task_id:
            raise ValueError(
                f"physical_task_id mismatch: stored={self.physical_task_id}, actual={re_phys}"
            )
        if re_u_view != self.unit_controller_view_ids or re_view != self.controller_view_id:
            raise ValueError(
                f"controller_view_id mismatch: stored={self.controller_view_id}, actual={re_view}"
            )

        re_id = _compute_work_order_id(
            recipe=self.recipe,
            seed=self.seed,
            physical_task_id=re_phys,
            controller_view_id=re_view,
            schedule_fingerprint=re_sched,
            unit_ids=self.unit_ids,
            unit_mother_families=self.unit_mother_families,
            unit_topologies=self.unit_topologies,
            unit_wiring_ids=self.unit_wiring_ids,
            unit_noise_keys=self.unit_noise_keys,
            unit_action_seeds=self.unit_action_seeds,
            unit_task_weights=self.unit_task_weights,
            paired_source_work_order_id=self.paired_source_work_order_id,
        )
        if re_id != self.work_order_id:
            raise ValueError(f"work_order_id mismatch: stored={self.work_order_id}, actual={re_id}")
        return True

    def to_manifest_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serializable manifest describing this work order."""
        return {
            "schema": str(self.schema),
            "work_order_id": str(self.work_order_id),
            "physical_task_id": str(self.physical_task_id),
            "controller_view_id": str(self.controller_view_id),
            "schedule_fingerprint": str(self.schedule_fingerprint),
            "fact_fields_registry": [{"name": f.name, "layer": f.layer} for f in WORK_ORDER_FACT_FIELDS],
            "seed": int(self.seed),
            "n_units": int(self.n_units),
            "dims": [int(x) for x in self.batch.dims[:4]],
            "plan_steps": int(self.plan_steps),
            "handover_tick": int(self.handover_tick),
            "fixed_nseg": int(self.fixed_nseg),
            "paired_source_work_order_id": self.paired_source_work_order_id,
            "recipe": self.recipe.to_dict(),
            "unit_ids": list(self.unit_ids),
            "unit_physical_task_ids": list(self.unit_physical_task_ids),
            "unit_controller_view_ids": list(self.unit_controller_view_ids),
            "unit_mother_families": list(self.unit_mother_families),
            "unit_topologies": list(self.unit_topologies),
            "unit_wiring_ids": list(self.unit_wiring_ids),
            "unit_wiring_roles": [list(r) for r in self.unit_wiring_roles],
            "unit_execution_endpoints": [list(r) for r in self.unit_execution_endpoints],
            "unit_device_capabilities": [list(r) for r in self.unit_device_capabilities],
            "unit_upper_write_points": [list(r) for r in self.unit_upper_write_points],
            "unit_inner_loop_impls": [list(r) for r in self.unit_inner_loop_impls],
            "unit_noise_keys": [int(x) for x in self.unit_noise_keys.detach().cpu().tolist()],
            "unit_action_seeds": [int(x) for x in self.unit_action_seeds.detach().cpu().tolist()],
            "unit_task_weights": [float(x) for x in self.unit_task_weights.detach().cpu().tolist()],
        }

    def to_unit_records(self) -> tuple[dict[str, Any], ...]:
        """Generate freezable, verifiable, replayable per-unit JSON-safe records from the single compiled object."""
        b = self.batch
        st = self.initial_state
        w = b.wiring_spec
        ws = st.wiring_state
        if w is None or ws is None:
            raise ValueError("HflashWorkOrder.to_unit_records requires compiled wiring_spec and wiring_state")

        unit_mech: dict[int, tuple[Any, int, Any]] = {}
        for g in b.mech_groups:
            idx_list = g.idx.detach().cpu().tolist()
            pid_list = g.m.pid.detach().cpu().tolist() if hasattr(g.m, "pid") else [0] * len(idx_list)
            for loc_i, u_i in enumerate(idx_list):
                unit_mech[int(u_i)] = (g, int(loc_i), g.m.plants[int(pid_list[loc_i])])

        n = self.n_units
        ht = int(self.handover_tick)
        seg_h = b.seg_at(ht)
        t_h = b.task(seg_h, ht)
        # Extract all-segment targets for replayability
        tgt_segs: list[torch.Tensor] = []
        rtgt_segs: list[torch.Tensor] = []
        for s_i in range(b.nseg):
            ts = b.task(torch.full((n,), s_i, dtype=torch.long, device=b.device))
            tgt_segs.append(ts["tgt"].detach().cpu())
            rtgt_segs.append(ts["rtgt"].detach().cpu())

        q = ws.in_flight
        records: list[dict[str, Any]] = []
        for u in range(n):
            dt_u = float(b.c["dt"][u].detach().cpu().item()) if "dt" in b.c else 1.0
            um = unit_mech.get(u)
            if um is not None:
                g, loc_i, p_obj = um
                eq_solver: dict[str, Any] = {
                    "engine": "mech_ros2",
                    "solver": "ROS2",
                    "guard_mode": str(getattr(g.m, "guard_mode", "adaptive")),
                    "substeps": int(getattr(g.m, "substeps", getattr(p_obj, "substeps", 1))),
                    "plant_name": str(p_obj.name),
                    "plant_fingerprint": _live_plant_fingerprint(p_obj),
                    "plant_dt": float(p_obj.dt),
                    "pace": float(g.m.pace[loc_i].detach().cpu().item()),
                    "dims": [int(x) for x in b.dims[:4]],
                }
            else:
                eq_solver = {
                    "engine": "linear_kernel",
                    "solver": "discrete_linear_wiener",
                    "guard_mode": "exact",
                    "substeps": 1,
                    "plant_name": f"prior_family_{int(b.family_id[u].item()) if b.family_id is not None else -1}",
                    "plant_fingerprint": None,
                    "plant_dt": dt_u,
                    "pace": 1.0,
                    "dims": [int(x) for x in b.dims[:4]],
                }

            descs_u = w.public_write_point_descriptors(b, episode=u, units="physical", k=ht, active_only=False)
            exp_row = w.expose_role_to_policy[u].detach().cpu().tolist()
            pub_ports: list[dict[str, Any]] = []
            for d in descs_u:
                dd = d.to_dict()
                if not bool(exp_row[int(d.canonical_mv_idx)]):
                    dd["role"] = "unknown"
                    dd["inner_pv_idx"] = None
                    dd["inner_pv_name"] = None
                pub_ports.append(_json_safe_value(dd))

            rb_info: Optional[dict[str, Any]] = None
            if w.readback_spec is not None:
                m_row = w.readback_spec.mode[u].detach().cpu().tolist()
                rb_info = {
                    "modes": [READBACK_MODE_NAMES[int(x)] for x in m_row],
                    "delay_ticks": [int(x) for x in w.readback_spec.delay_ticks[u].detach().cpu().tolist()],
                    "stale_period_ticks": [int(x) for x in w.readback_spec.stale_period_ticks[u].detach().cpu().tolist()],
                    "ring_depth": int(w.readback_spec.ring_depth),
                }

            auth_evs: list[dict[str, Any]] = []
            if w.auth_schedule is not None:
                a_act = w.auth_schedule.active[u].detach().cpu()
                for s_i in range(w.auth_schedule.n_events):
                    mvs_ev = [j for j in range(b.nmv) if bool(a_act[s_i, j].item())]
                    if mvs_ev:
                        auth_evs.append(
                            {
                                "kind": "local_manual" if int(w.auth_schedule.kind[u, s_i].item()) == AUTH_EV_LOCAL_MANUAL else "revoke",
                                "k0": int(w.auth_schedule.k0[u, s_i].item()),
                                "dur": int(w.auth_schedule.dur[u, s_i].item()),
                                "mv_indices": mvs_ev,
                            }
                        )

            pending_entries: list[dict[str, Any]] = []
            q_val_u = q.valid[u].detach().cpu()
            for slot_i in range(q.depth):
                for j in range(b.nmv):
                    if bool(q_val_u[slot_i, j].item()):
                        pending_entries.append(
                            {
                                "slot": int(slot_i),
                                "mv_idx": int(j),
                                "value": _json_safe_value(float(q.value[u, slot_i, j].detach().cpu().item())),
                                "deliver_tick": int(q.deliver_tick[u, slot_i, j].detach().cpu().item()),
                                "valid_until_tick": int(q.valid_until_tick[u, slot_i, j].detach().cpu().item()),
                                "issued_auth_epoch": int(q.issued_auth_epoch[u, slot_i, j].detach().cpu().item()),
                                "write_tag_id": int(q.write_tag_id[u, slot_i, j].detach().cpu().item()),
                                "request_id": int(q.request_id[u, slot_i, j].detach().cpu().item()),
                                "send_tick": int(q.send_tick[u, slot_i, j].detach().cpu().item()),
                            }
                        )

            rec: dict[str, Any] = {
                "schema": str(self.schema),
                "unit_idx": int(u),
                "unit_id": str(self.unit_ids[u]),
                "work_order_id": str(self.work_order_id),
                "physical_task_id": str(self.physical_task_id),
                "unit_physical_task_id": str(self.unit_physical_task_ids[u]),
                "controller_view_id": str(self.controller_view_id),
                "unit_controller_view_id": str(self.unit_controller_view_ids[u]),
                "schedule_fingerprint": str(self.schedule_fingerprint),
                "mother_family": str(self.unit_mother_families[u]),
                "topology": str(self.unit_topologies[u]),
                "wiring_id": str(self.unit_wiring_ids[u]),
                "seeds": {
                    "work_order_seed": int(self.seed),
                    "noise_key": int(self.unit_noise_keys[u].detach().cpu().item()),
                    "action_seed": int(self.unit_action_seeds[u].detach().cpu().item()),
                    "task_weight": _json_safe_value(float(self.unit_task_weights[u].detach().cpu().item())),
                },
                "equation_and_solver": eq_solver,
                "ranges_and_slew": {
                    "slew": _json_safe_value(b.c["slew"][u]),
                    "ulo": _json_safe_value(t_h["ulo"][u]),
                    "uhi": _json_safe_value(t_h["uhi"][u]),
                    "cv_lo": _json_safe_value(t_h["lo"][u]),
                    "cv_hi": _json_safe_value(t_h["hi"][u]),
                    "cv_band": _json_safe_value(b.c["bandf"][u]),
                    "mvm": _json_safe_value(b.c["mvm"][u]),
                    "rowm": _json_safe_value(b.c["rowm"][u]),
                    "trk": _json_safe_value(b.c["trk"][u]),
                    "zon": _json_safe_value(b.c["zon"][u]),
                    "dvr": _json_safe_value(b.c["dvr"][u]),
                    "public_ports": pub_ports,
                },
                "targets": {
                    "nseg": int(b.nseg),
                    "tgt_by_seg": [_json_safe_value(ts[u]) for ts in tgt_segs],
                    "rtgt_by_seg": [_json_safe_value(rs[u]) for rs in rtgt_segs],
                },
                "regime": {
                    "split": str(self.recipe.split),
                    "paired_diagnostic": bool(self.recipe.paired_diagnostic),
                    "paired_source_work_order_id": self.paired_source_work_order_id,
                    "blind": bool(b.blind),
                    "unpaired": bool(b.meta.get("unpaired", False)),
                    "family_id": int(b.family_id[u].detach().cpu().item()) if b.family_id is not None else None,
                    "device_capabilities": list(self.unit_device_capabilities[u]),
                    "upper_write_points": list(self.unit_upper_write_points[u]),
                    "inner_loop_impls": list(self.unit_inner_loop_impls[u]),
                    "readback_spec": rb_info,
                    "auth_schedule_events": auth_evs,
                    "has_faults": bool(b.faults is not None and bool(b.faults.active[u].any().item())),
                    "has_cap": bool(b.cap is not None and bool(b.cap.active[u].any().item())),
                },
                "clocks": {
                    "dt_s": _json_safe_value(dt_u),
                    "plan_steps": int(self.plan_steps),
                    "handover_tick": int(ht),
                    "fixed_nseg": int(self.fixed_nseg),
                    "s0": int(b.s0),
                    "dmax": int(b.dmax),
                    "seg_k": _json_safe_value(b.seg_k[u]),
                    "kinds": _json_safe_value(b.kinds[u]),
                    "ramp": _json_safe_value(b.ramp[u]),
                    "hold_k": _json_safe_value(b.hold_k[u]),
                    "k_first": _json_safe_value(b.k_first[u]),
                    "settled_k": _json_safe_value(b.settled_k[u]),
                    "tgt_ramp": None if b.tgt_ramp is None else _json_safe_value(b.tgt_ramp[u]),
                    "an_T": _json_safe_value(b.c["an_T"][u]) if "an_T" in b.c else None,
                    "period_ticks": _json_safe_value(w.period_ticks[u]),
                    "delay_ticks": _json_safe_value(w.delay_ticks[u]),
                },
                "handover_state": {
                    "u": _json_safe_value(st.u[u]),
                    "prev_u": _json_safe_value(st.prev_u[u]),
                    "ua": _json_safe_value(st.ua[u]),
                    "xv": _json_safe_value(st.xv[u]),
                    "y": _json_safe_value(st.y[u]),
                    "yt": _json_safe_value(st.yt[u]),
                    "v": _json_safe_value(st.v[u]),
                    "mx": _json_safe_value(st.mx[u]),
                    "target": _json_safe_value(st.target[u]),
                    "age": _json_safe_value(st.age[u]),
                    "fail": bool(st.fail[u].detach().cpu().item()),
                    "tripped": bool(st.tripped[u].detach().cpu().item()),
                    "wiring": {
                        "integrator": _json_safe_value(ws.integrator[u]),
                        "effective_sp": _json_safe_value(ws.effective_sp[u]),
                        "drive_cmd": _json_safe_value(ws.drive_cmd[u]),
                        "actual_pos": _json_safe_value(ws.actual_pos[u]),
                        "remote_auth": _json_safe_value(ws.remote_auth[u]),
                        "local_manual": _json_safe_value(ws.local_manual[u]),
                        "auth_epoch": _json_safe_value(ws.auth_epoch[u]),
                        "clock_tick": int(ws.clock_tick[u].detach().cpu().item()),
                        "clock_s": _json_safe_value(float(ws.clock_s[u].detach().cpu().item())),
                        "adopted_cmd": _json_safe_value(ws.adopted_cmd[u]),
                        "curr_readback_val": _json_safe_value(ws.curr_readback_val[u]),
                        "curr_readback_known": _json_safe_value(ws.curr_readback_known[u]),
                        "curr_readback_age": (
                            _json_safe_value(ws.readback_buf.curr_age[u]) if ws.readback_buf is not None else None
                        ),
                    },
                },
                "in_flight_queue": {
                    "depth": int(q.depth),
                    "pending_count": _json_safe_value(q.in_flight_count()[u]),
                    "pending_entries": pending_entries,
                },
                "fact_fields_registry": [{"name": f.name, "layer": f.layer} for f in WORK_ORDER_FACT_FIELDS],
            }
            records.append(rec)
        return tuple(records)


# ---------------------------------------------------------------------------
# Work-Order Compiler & Paired Diagnostic Cloner
# ---------------------------------------------------------------------------
def _apply_slow_sensors(
    batch: ProcessBatch,
    recipe: WorkOrderRecipe,
    *,
    seed: int,
    unit_ids: Sequence[str],
) -> ProcessBatch:
    if float(recipe.slow_sensor_prob) <= 0.0 or "an_T" not in batch.c:
        return batch
    out = copy.copy(batch)
    out.c = {k: v.clone() for k, v in batch.c.items()}
    out.meta = dict(batch.meta)
    an_T = out.c["an_T"]
    prc = (out.c["prc"] > 0) & (out.c["rowm"] > 0)
    dt_cpu = out.c["dt"].detach().cpu().tolist()
    for u in range(batch.n):
        h_p = _mix_u64(int(seed), unit_ids[u], "slow_sensor_prob")
        if _u64_to_unit_float(h_p) >= float(recipe.slow_sensor_prob):
            continue
        pvs = [r for r in range(batch.ncv) if bool(prc[u, r].item())]
        if not pvs:
            continue
        h_r = _mix_u64(int(seed), unit_ids[u], "slow_sensor_row")
        h_per = _mix_u64(int(seed), unit_ids[u], "slow_sensor_period")
        row_r = pvs[int(h_r) % len(pvs)]
        per_s = _uniform_range(h_per, float(recipe.slow_sensor_period_s_range[0]), float(recipe.slow_sensor_period_s_range[1]))
        per_ticks = max(2, int(round(per_s / max(float(dt_cpu[u]), 1e-6))))
        an_T[u, row_r] = float(per_ticks)
    return out


def _attach_work_order_meta(
    batch: ProcessBatch,
    *,
    unit_ids: tuple[str, ...],
    unit_mother_families: tuple[str, ...],
    unit_topologies: tuple[str, ...],
    unit_wiring_ids: tuple[str, ...],
    unit_wiring_roles: tuple[tuple[str, ...], ...],
    unit_execution_endpoints: tuple[tuple[str, ...], ...],
    unit_device_capabilities: tuple[tuple[DeviceCapability, ...], ...],
    unit_upper_write_points: tuple[tuple[WiringRole, ...], ...],
    unit_inner_loop_impls: tuple[tuple[InnerLoopImpl, ...], ...],
    unit_task_weights: torch.Tensor,
    unit_action_seeds: torch.Tensor,
    unit_noise_keys: torch.Tensor,
) -> ProcessBatch:
    out = copy.copy(batch)
    out.meta = dict(batch.meta)
    out.meta.update(
        {
            "unit_ids": unit_ids,
            "unit_mother_families": unit_mother_families,
            "unit_topologies": unit_topologies,
            "unit_wiring_ids": unit_wiring_ids,
            "unit_wiring_roles": unit_wiring_roles,
            "unit_execution_endpoints": unit_execution_endpoints,
            "unit_device_capabilities": unit_device_capabilities,
            "unit_upper_write_points": unit_upper_write_points,
            "unit_inner_loop_impls": unit_inner_loop_impls,
            "unit_task_weights": unit_task_weights.clone(),
            "unit_action_seeds": unit_action_seeds.clone(),
            "unit_noise_keys": unit_noise_keys.clone(),
        }
    )
    return out


def _finalize_work_order(
    *,
    compiled_batch: ProcessBatch,
    recipe: WorkOrderRecipe,
    seed: int,
    unit_ids: tuple[str, ...],
    unit_mother_families: tuple[str, ...],
    unit_topologies: tuple[str, ...],
    unit_wiring_ids: tuple[str, ...],
    unit_noise_keys: torch.Tensor,
    unit_action_seeds: torch.Tensor,
    unit_task_weights: torch.Tensor,
    calm_reset: bool,
    paired_source_work_order_id: Optional[str] = None,
    base_state_override: Optional[SimState] = None,
) -> HflashWorkOrder:
    w: Optional[CompiledWiring] = compiled_batch.wiring_spec
    if w is None:
        raise ValueError("_finalize_work_order requires compiled_batch.wiring_spec to be set")

    n = compiled_batch.n
    dev_caps: list[tuple[DeviceCapability, ...]] = []
    upper_wps: list[tuple[WiringRole, ...]] = []
    il_impls: list[tuple[InnerLoopImpl, ...]] = []
    w_roles: list[tuple[str, ...]] = []
    endpoints: list[tuple[str, ...]] = []
    for u in range(n):
        layers = w.channel_fact_layers(u)
        dev_caps.append(tuple(x["device_capability"] for x in layers))  # type: ignore[arg-type]
        upper_wps.append(tuple(x["upper_write_point"] for x in layers))  # type: ignore[arg-type]
        il_impls.append(tuple(x["inner_loop_impl"] for x in layers))  # type: ignore[arg-type]
        w_roles.append(tuple(str(x["upper_write_point"]) for x in layers))
        endpoints.append(tuple(f"{x['physical_device_id']}:{x['write_tag']}" for x in layers))

    b_stamped = _attach_work_order_meta(
        compiled_batch,
        unit_ids=unit_ids,
        unit_mother_families=unit_mother_families,
        unit_topologies=unit_topologies,
        unit_wiring_ids=unit_wiring_ids,
        unit_wiring_roles=tuple(w_roles),
        unit_execution_endpoints=tuple(endpoints),
        unit_device_capabilities=tuple(dev_caps),
        unit_upper_write_points=tuple(upper_wps),
        unit_inner_loop_impls=tuple(il_impls),
        unit_task_weights=unit_task_weights,
        unit_action_seeds=unit_action_seeds,
        unit_noise_keys=unit_noise_keys,
    )

    if base_state_override is not None:
        st_init = base_state_override.clone()
        st_init = st_init.replace(wiring_state=init_wiring_state(b_stamped, st_init))
    else:
        st_init = reset(b_stamped, calm=calm_reset)

    sched_fp = _compute_schedule_fingerprint(
        b_stamped,
        plan_steps=recipe.plan_steps,
        handover_tick=recipe.handover_tick,
        fixed_nseg=recipe.fixed_nseg,
    )
    phys_id, view_id, u_phys_ids, u_view_ids = _compute_layered_fingerprints(
        b_stamped,
        st_init,
        plan_steps=recipe.plan_steps,
        handover_tick=recipe.handover_tick,
        fixed_nseg=recipe.fixed_nseg,
    )
    wo_id = _compute_work_order_id(
        recipe=recipe,
        seed=seed,
        physical_task_id=phys_id,
        controller_view_id=view_id,
        schedule_fingerprint=sched_fp,
        unit_ids=unit_ids,
        unit_mother_families=unit_mother_families,
        unit_topologies=unit_topologies,
        unit_wiring_ids=unit_wiring_ids,
        unit_noise_keys=unit_noise_keys,
        unit_action_seeds=unit_action_seeds,
        unit_task_weights=unit_task_weights,
        paired_source_work_order_id=paired_source_work_order_id,
    )
    wo = HflashWorkOrder(
        work_order_id=wo_id,
        schedule_fingerprint=sched_fp,
        recipe=recipe,
        seed=int(seed),
        batch=b_stamped,
        initial_state=st_init,
        plan_steps=int(recipe.plan_steps),
        handover_tick=int(recipe.handover_tick),
        fixed_nseg=int(recipe.fixed_nseg),
        unit_ids=unit_ids,
        unit_mother_families=unit_mother_families,
        unit_topologies=unit_topologies,
        unit_wiring_ids=unit_wiring_ids,
        unit_wiring_roles=tuple(w_roles),
        unit_execution_endpoints=tuple(endpoints),
        unit_device_capabilities=tuple(dev_caps),
        unit_upper_write_points=tuple(upper_wps),
        unit_inner_loop_impls=tuple(il_impls),
        unit_noise_keys=unit_noise_keys,
        unit_action_seeds=unit_action_seeds,
        unit_task_weights=unit_task_weights,
        physical_task_id=phys_id,
        controller_view_id=view_id,
        unit_physical_task_ids=u_phys_ids,
        unit_controller_view_ids=u_view_ids,
        schema=WORK_ORDER_SCHEMA,
        paired_source_work_order_id=paired_source_work_order_id,
    )
    wo.verify_integrity()
    return wo


def _sample_independent_readback_spec(
    n: int,
    nmv: int,
    recipe: WorkOrderRecipe,
    *,
    seed: int,
    unit_keys: Sequence[str],
    device: torch.device,
) -> ReadbackSpec:
    """Statelessly sample per-unit, per-channel `ReadbackSpec` orthogonal to family, CapSpec, and faults."""
    modes = recipe.readback_modes
    weights = recipe.readback_mode_weights
    m_cnt = len(modes)
    cdf: Optional[list[float]] = None
    if weights is not None:
        tot = sum(float(w) for w in weights)
        acc = 0.0
        cdf = []
        for w in weights:
            acc += float(w) / tot
            cdf.append(acc)
        cdf[-1] = 1.0

    mode_grid: list[list[str]] = []
    delay_grid: list[list[int]] = []
    stale_grid: list[list[int]] = []
    del_choices = recipe.readback_delay_ticks_choices
    stale_per = int(recipe.readback_stale_period_ticks)

    for u in range(n):
        m_row: list[str] = []
        d_row: list[int] = []
        s_row: list[int] = []
        for j in range(nmv):
            hm = _mix_u64(int(seed), unit_keys[u], j, "readback_mode_v1")
            if cdf is None:
                m_idx = int(hm % m_cnt)
            else:
                r = _u64_to_unit_float(hm)
                m_idx = m_cnt - 1
                for ci, thr in enumerate(cdf):
                    if r < thr:
                        m_idx = ci
                        break
            chosen_m = str(modes[m_idx])
            m_row.append(chosen_m)
            if chosen_m == "delayed":
                hd = _mix_u64(int(seed), unit_keys[u], j, "readback_delay_v1")
                d_row.append(int(del_choices[int(hd) % len(del_choices)]))
            else:
                d_row.append(0)
            s_row.append(stale_per if chosen_m == "stale" else 0)
        mode_grid.append(m_row)
        delay_grid.append(d_row)
        stale_grid.append(s_row)

    return ReadbackSpec.from_modes(
        mode_grid,
        batch_size=n,
        nmv=nmv,
        delay_ticks=delay_grid,
        stale_period_ticks=stale_grid,
        device=device,
    )


def compile_work_order(
    batch: ProcessBatch,
    recipe: WorkOrderRecipe,
    *,
    seed: int = 0,
    unit_ids: Optional[Sequence[str]] = None,
    unit_mother_families: Optional[Sequence[str]] = None,
    unit_topologies: Optional[Sequence[str]] = None,
    unit_task_weights: Optional[Union[Sequence[float], torch.Tensor]] = None,
    auth_events_per_unit: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
    readback_spec: Optional[ReadbackSpec] = None,
    device_id_keys: Optional[Sequence[str]] = None,
    builtin_regulators: Optional[Any] = None,
    calm_reset: bool = False,
) -> HflashWorkOrder:
    """Compile a pure-Hflash `HflashWorkOrder` with 1 stateless wiring draw per instance (ZERO plant-name branching)."""
    n = batch.n
    dev = batch.device

    fams = (
        tuple(str(x) for x in unit_mother_families)
        if unit_mother_families is not None
        else (recipe.partition_family,) * n
    )
    topos = (
        tuple(str(x) for x in unit_topologies)
        if unit_topologies is not None
        else (recipe.partition_topology,) * n
    )
    if len(fams) != n or len(topos) != n:
        raise ValueError(f"unit_mother_families ({len(fams)}) and unit_topologies ({len(topos)}) must have length {n}")

    uids = (
        tuple(str(x) for x in unit_ids)
        if unit_ids is not None
        else tuple(f"{fams[u]}:{topos[u]}:u{u:04d}:s{int(seed)}" for u in range(n))
    )
    if len(uids) != n:
        raise ValueError(f"unit_ids length {len(uids)} != batch.n={n}")
    dev_keys = tuple(str(x) for x in device_id_keys) if device_id_keys is not None else uids
    if len(dev_keys) != n:
        raise ValueError(f"device_id_keys length {len(dev_keys)} != batch.n={n}")

    # Pre-bucketing locked tensors
    unit_noise_keys = expand_unit_seeds(batch.seed, n, dev).clone()
    unit_action_seeds = torch.tensor(
        [_u64_to_i64(_mix_u64(int(seed), uids[u], "action_seed_v1")) for u in range(n)],
        dtype=torch.int64,
        device=dev,
    )
    if unit_task_weights is None:
        task_w = torch.ones((n,), dtype=batch.dtype, device=dev)
    else:
        task_w = torch.as_tensor(unit_task_weights, dtype=batch.dtype, device=dev).reshape(-1).clone()
        if task_w.numel() != n:
            raise ValueError(f"unit_task_weights length {task_w.numel()} != batch.n={n}")

    # Lock per-unit seeds onto shallow-copied ProcessBatch before compiling wiring
    b_work = copy.copy(batch)
    b_work.seed = unit_noise_keys.clone()
    b_work.meta = dict(batch.meta)
    b_work = _apply_slow_sensors(b_work, recipe, seed=int(seed), unit_ids=uids)

    # Enumerate capability-valid templates per unit & draw ONE wiring per instance via sample_single_wiring_per_instance
    per_unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
    unit_wiring_ids: list[str] = []
    unit_mistuned_flags: list[tuple[bool, ...]] = []
    P0_wo = b_work.params(b_work.seg_at(0), 0)
    t0_wo = b_work.task(b_work.seg_at(0), 0) if float(recipe.outer_pi_cross_pv_cascade_prob) > 0.0 else None
    st0_wo = reset(b_work, calm=True)
    pm_wo = b_work.meta.get("phys_map") if float(recipe.outer_pi_cross_pv_cascade_prob) > 0.0 else None

    for u in range(n):
        caps_u_wo = inspect_plant_port_capabilities(b_work, episode=u, builtin_regulators=builtin_regulators)
        templates_u = enumerate_valid_wiring_templates_for_unit(
            b_work,
            u,
            recipe,
            unit_id=dev_keys[u],
            builtin_regulators=builtin_regulators,
        )
        t_weights = [t.weight for t in templates_u]
        chosen_tpl: WiringTemplate = sample_single_wiring_per_instance(
            1,
            templates_u,
            seed=int(seed),
            unit_keys=[dev_keys[u]],
            weights=t_weights,
        )[0]
        unit_wiring_ids.append(chosen_tpl.template_id)

        # Per-unit, per-channel stateless transport & SIMC inner-PI tuning parameterization
        claimed_inner_pvs: set[int] = {
            int(c0.inner_pv_idx)
            for c0 in chosen_tpl.channels
            if c0.role == "outer_pi_sp" and c0.inner_pv_idx is not None
        }
        mat_channels: list[ChannelWiringSpec] = []
        mistuned_u: list[bool] = []
        mistuned_idx: set[int] = set()
        dt_u = max(float(b_work.c["dt"][u].detach().cpu().item()), 1e-3)
        for j, ch in enumerate(chosen_tpl.channels):
            h_per = _mix_u64(int(seed), dev_keys[u], j, "period_ticks")
            h_del = _mix_u64(int(seed), dev_keys[u], j, "delay_ticks")
            h_ifp = _mix_u64(int(seed), dev_keys[u], j, "in_flight_policy")
            per_t = int(recipe.period_ticks_choices[int(h_per) % len(recipe.period_ticks_choices)])
            del_t = int(recipe.delay_ticks_choices[int(h_del) % len(recipe.delay_ticks_choices)])
            ifp_v: InFlightPolicy = recipe.in_flight_policies[int(h_ifp) % len(recipe.in_flight_policies)]

            kp_j = float(ch.kp)
            ti_j = float(ch.ti)
            pv_idx_j = ch.inner_pv_idx
            write_unit_j = ch.write_unit
            write_off_j = ch.write_offset
            write_sc_j = ch.write_scale
            sp_lo_j = ch.sp_lo
            sp_hi_j = ch.sp_hi
            is_mistuned_j = False
            if ch.role == "outer_pi_sp":
                h_kp = _mix_u64(int(seed), dev_keys[u], j, "kp_gain_frac")
                h_ti = _mix_u64(int(seed), dev_keys[u], j, "ti_mult")
                kp_frac = _uniform_range(h_kp, float(recipe.kp_gain_frac_range[0]), float(recipe.kp_gain_frac_range[1]))
                ti_m = _uniform_range(h_ti, float(recipe.ti_mult_range[0]), float(recipe.ti_mult_range[1]))

                pv_override: Optional[int] = pv_idx_j
                if (
                    float(recipe.outer_pi_cross_pv_cascade_prob) > 0.0
                    and "K" in P0_wo
                    and t0_wo is not None
                ):
                    h_cross = _mix_u64(int(seed), dev_keys[u], j, "outer_pi_cross_pv_v1")
                    if (
                        _u64_to_unit_float(h_cross) < float(recipe.outer_pi_cross_pv_cascade_prob)
                        and len(caps_u_wo[j].eligible_inner_pvs) >= 2
                    ):
                        K_u = P0_wo["K"][u].detach().cpu()
                        dead_u = P0_wo["dead"][u].detach().cpu() if "dead" in P0_wo else None
                        integ_u = b_work.c["integ"][u].detach().cpu() if "integ" in b_work.c else None
                        ck_u = b_work.c["curve_kind"][u].detach().cpu() if "curve_kind" in b_work.c else None
                        prim_pv = int(caps_u_wo[j].eligible_inner_pvs[0])
                        k_prim = float(K_u[prim_pv, j].item())
                        if abs(k_prim) > 1e-5:
                            best_r: Optional[int] = None
                            best_mag = 0.0
                            for r_cand in caps_u_wo[j].eligible_inner_pvs[1:]:
                                rc = int(r_cand)
                                if rc in claimed_inner_pvs:
                                    continue
                                if integ_u is not None and float(integ_u[rc].item()) > 0.5:
                                    continue
                                if ck_u is not None and int(ck_u[rc].item()) == 2:
                                    continue
                                if dead_u is not None and float(dead_u[rc, j].item()) > 8.0:
                                    continue
                                k_rc = float(K_u[rc, j].item())
                                if (k_rc * k_prim) >= 0.0:
                                    continue
                                mag_rc = abs(k_rc)
                                if mag_rc >= max(0.08, 0.20 * abs(k_prim)) and mag_rc > best_mag:
                                    best_mag = mag_rc
                                    best_r = rc
                            if best_r is not None:
                                pv_override = int(best_r)
                                pv_idx_j = int(best_r)
                                (
                                    write_unit_j,
                                    write_off_j,
                                    write_sc_j,
                                    sp_lo_j,
                                    sp_hi_j,
                                ) = resolve_pv_physical_write_point(
                                    b_work, u, best_r, pm=pm_wo, t0=t0_wo, yt0_u=st0_wo.yt[u].detach().cpu()
                                )
                                if ch.inner_pv_idx is not None:
                                    claimed_inner_pvs.discard(int(ch.inner_pv_idx))
                                claimed_inner_pvs.add(int(best_r))

                # Unified SIMC derivation with exact materialized transport timing & operating point
                pv_idx_j, kp_j, ti_j = _derive_inner_pi_params(
                    b_work,
                    u,
                    j,
                    caps_u_wo[j],
                    P0=P0_wo,
                    kp_gain_frac=kp_frac,
                    ti_mult=ti_m,
                    pv_idx_override=pv_override,
                    period_ticks=per_t,
                    delay_ticks=del_t,
                    st0=st0_wo,
                    st0_unit_idx=u,
                )

                # Explicit mistuned inner-PI stress regime (preserves underdamped/oscillatory loops!)
                if float(recipe.inner_pi_mistune_prob) > 0.0:
                    h_mis = _mix_u64(int(seed), dev_keys[u], j, "inner_pi_mistune_v1")
                    if _u64_to_unit_float(h_mis) < float(recipe.inner_pi_mistune_prob):
                        h_mkp = _mix_u64(int(seed), dev_keys[u], j, "inner_pi_mistune_kp_v1")
                        h_mti = _mix_u64(int(seed), dev_keys[u], j, "inner_pi_mistune_ti_v1")
                        mkp = _uniform_range(h_mkp, 2.0, 2.8)
                        mti = _uniform_range(h_mti, 0.25, 0.42)
                        sgn_k = 1.0 if kp_j >= 0.0 else -1.0
                        kp_j = sgn_k * min(3.0, max(0.01, abs(kp_j) * mkp))
                        ti_j = max(1.0, ti_j * mti)
                        is_mistuned_j = True
                        mistuned_idx.add(j)

            mistuned_u.append(is_mistuned_j)
            ch_mat = replace(
                ch,
                inner_pv_idx=pv_idx_j,
                write_unit=write_unit_j,
                write_offset=write_off_j,
                write_scale=write_sc_j,
                sp_lo=sp_lo_j,
                sp_hi=sp_hi_j,
                period_ticks=per_t,
                delay_ticks=del_t,
                in_flight_policy=ifp_v,
                zero_delta_policy=recipe.zero_delta_policy,
                kp=kp_j,
                ti=ti_j,
                expose_role_to_policy=recipe.expose_role_to_policy,
            )
            mat_channels.append(ch_mat)
        mat_channels = _apply_mimo_blt_detuning(
            mat_channels,
            P0=P0_wo,
            u=u,
            dt_u=dt_u,
            skip_indices=frozenset(mistuned_idx),
        )
        unit_mistuned_flags.append(tuple(mistuned_u))
        if recipe.wp_prior_certification != "uncertified":
            full_u_chs = tuple(mat_channels)
            cert_channels: list[ChannelWiringSpec] = []
            for j, ch_mat in enumerate(full_u_chs):
                if ch_mat.role == "outer_pi_sp":
                    if recipe.wp_prior_certification == "certified_all":
                        should_cert = True
                    else:
                        h_cert = _mix_u64(int(seed), dev_keys[u], j, "wp_prior_cert_v1")
                        should_cert = _u64_to_unit_float(h_cert) < float(recipe.wp_prior_certified_prob)
                    if should_cert:
                        ch_mat, _ = certify_channel_write_point_prior(
                            b_work,
                            u,
                            j,
                            ch_mat,
                            disclose=True,
                            P0=P0_wo,
                            unit_channels=full_u_chs,
                        )
                cert_channels.append(ch_mat)
            mat_channels = cert_channels
        per_unit_specs.append(tuple(mat_channels))

    auth_sched: Optional[AuthScheduleSpec] = None
    if auth_events_per_unit is not None or float(recipe.auth_event_prob) > 0.0:
        auth_sched = build_auth_schedule_from_seconds(
            b_work,
            events_per_unit=auth_events_per_unit,
            auth_event_prob=recipe.auth_event_prob,
            auth_loss_dur_s_range=recipe.auth_loss_dur_s_range,
            plan_steps=recipe.plan_steps,
            handover_tick=recipe.handover_tick,
            seed=int(seed),
            unit_keys=dev_keys,
        )

    eff_rb_spec: ReadbackSpec
    if readback_spec is not None:
        eff_rb_spec = readback_spec.to(dev)
    elif "rb_mode" in b_work.c:
        rb_m = b_work.c["rb_mode"].to(device=dev, dtype=torch.long)
        rb_d = (
            b_work.c["rb_delay"].to(device=dev, dtype=torch.long)
            if "rb_delay" in b_work.c
            else torch.zeros_like(rb_m)
        )
        rb_sp = (
            b_work.c["rb_stale_period"].to(device=dev, dtype=torch.long)
            if "rb_stale_period" in b_work.c
            else torch.zeros_like(rb_m)
        )
        max_d = max(int(rb_d.max().item()) if rb_d.numel() > 0 else 0, 2)
        eff_rb_spec = ReadbackSpec(mode=rb_m, delay_ticks=rb_d, stale_period_ticks=rb_sp, ring_depth=max(8, max_d + 2))
    else:
        eff_rb_spec = _sample_independent_readback_spec(
            n,
            b_work.nmv,
            recipe,
            seed=int(seed),
            unit_keys=dev_keys,
            device=dev,
        )

    b_wired = compile_wiring_recipe(
        b_work,
        per_unit_specs,
        builtin_regulators=builtin_regulators,
        auth_schedule=auth_sched,
        readback_spec=eff_rb_spec,
    )
    if any(any(row) for row in unit_mistuned_flags):
        b_wired.meta = dict(b_wired.meta)
        b_wired.meta["unit_inner_pi_mistuned"] = tuple(unit_mistuned_flags)
    return _finalize_work_order(
        compiled_batch=b_wired,
        recipe=recipe,
        seed=int(seed),
        unit_ids=uids,
        unit_mother_families=fams,
        unit_topologies=topos,
        unit_wiring_ids=tuple(unit_wiring_ids),
        unit_noise_keys=unit_noise_keys,
        unit_action_seeds=unit_action_seeds,
        unit_task_weights=task_w,
        calm_reset=calm_reset,
        paired_source_work_order_id=None,
    )


def clone_paired_work_order(
    work_order: HflashWorkOrder,
    *,
    wiring_mode: Optional[str] = None,
    channels: Optional[Union[Sequence[ChannelWiringSpec], Sequence[Sequence[ChannelWiringSpec]]]] = None,
    period_ticks: Optional[int] = None,
    delay_ticks: Optional[int] = None,
    in_flight_policy: Optional[InFlightPolicy] = None,
    wp_prior_certification: Optional[WritePointCertificationMode] = None,
    wp_prior_certified_prob: Optional[float] = None,
    ti_mult: Optional[float] = None,
    kp_scale: Optional[float] = None,
    auth_schedule: Optional[AuthScheduleSpec] = None,
    keep_auth_schedule: bool = True,
    readback_spec: Optional[ReadbackSpec] = None,
    readback_mode: Optional[ReadbackMode] = None,
    readback_delay_ticks: int = 2,
    readback_stale_period_ticks: int = 0,
    builtin_regulators: Optional[Any] = None,
    calm_reset: bool = False,
) -> HflashWorkOrder:
    """Create a paired counterfactual diagnostic clone sharing IDENTICAL plant physics, seeds, and weights.

    Strictly intended for paired diagnostics ONLY: stamps `recipe.paired_diagnostic = True` and
    records `paired_source_work_order_id = work_order.work_order_id`.
    """
    src_batch = work_order.batch
    src_w = src_batch.wiring_spec
    if src_w is None:
        raise ValueError("clone_paired_work_order requires source work_order.batch.wiring_spec")

    eff_cert_mode = (
        wp_prior_certification if wp_prior_certification is not None else work_order.recipe.wp_prior_certification
    )
    eff_cert_prob = (
        float(wp_prior_certified_prob)
        if wp_prior_certified_prob is not None
        else float(work_order.recipe.wp_prior_certified_prob)
    )
    paired_recipe = replace(
        work_order.recipe,
        paired_diagnostic=True,
        wiring_modes=(wiring_mode,) if wiring_mode is not None else work_order.recipe.wiring_modes,
        wiring_mode_weights=None if wiring_mode is not None else work_order.recipe.wiring_mode_weights,
        readback_modes=(readback_mode,) if readback_mode is not None else work_order.recipe.readback_modes,
        readback_mode_weights=None if readback_mode is not None else work_order.recipe.readback_mode_weights,
        wp_prior_certification=eff_cert_mode,
        wp_prior_certified_prob=eff_cert_prob,
    )

    n = src_batch.n
    per_unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
    new_wiring_ids: list[str] = []

    P0_paired = (
        src_batch.params(src_batch.seg_at(0), 0)
        if (channels is None and (wp_prior_certification is not None or eff_cert_mode != "uncertified"))
        else None
    )

    def _apply_paired_cert_unit(u_i: int, u_chs: Sequence[ChannelWiringSpec]) -> tuple[ChannelWiringSpec, ...]:
        if wp_prior_certification is None and wiring_mode is None:
            return tuple(u_chs)
        full_u = tuple(u_chs)
        out_u: list[ChannelWiringSpec] = []
        for j_i, ch_in in enumerate(full_u):
            if ch_in.role != "outer_pi_sp":
                out_u.append(ch_in)
                continue
            if eff_cert_mode == "uncertified":
                out_u.append(replace(ch_in, prior_direction_certified=False, certified_gain_sign=None))
                continue
            if eff_cert_mode == "certified_all":
                ch_c, _ = certify_channel_write_point_prior(
                    src_batch, u_i, j_i, ch_in, disclose=True, P0=P0_paired, unit_channels=full_u
                )
                out_u.append(ch_c)
                continue
            h_c = _mix_u64(int(work_order.seed), work_order.unit_ids[u_i], j_i, "wp_prior_cert_v1")
            if _u64_to_unit_float(h_c) < eff_cert_prob:
                ch_c, _ = certify_channel_write_point_prior(
                    src_batch, u_i, j_i, ch_in, disclose=True, P0=P0_paired, unit_channels=full_u
                )
                out_u.append(ch_c)
            else:
                out_u.append(replace(ch_in, prior_direction_certified=False, certified_gain_sign=None))
        return tuple(out_u)

    if channels is not None:
        is_1d = len(channels) > 0 and isinstance(channels[0], ChannelWiringSpec)
        raw_per_u = [tuple(channels)] * n if is_1d else [tuple(row) for row in channels]  # type: ignore[arg-type]
        if len(raw_per_u) != n:
            raise ValueError(f"channels length {len(raw_per_u)} != n_units={n}")
        for u in range(n):
            per_unit_specs.append(tuple(raw_per_u[u]))
            role_sig = ",".join(ch.role for ch in raw_per_u[u])
            new_wiring_ids.append(f"{paired_recipe.partition_family}:{paired_recipe.partition_topology}:paired_custom:[{role_sig}]")
    elif wiring_mode is not None:
        for u in range(n):
            tpls = enumerate_valid_wiring_templates_for_unit(
                src_batch,
                u,
                paired_recipe,
                unit_id=work_order.unit_ids[u],
                builtin_regulators=builtin_regulators,
            )
            tpl = tpls[0]
            new_wiring_ids.append(tpl.template_id)
            updated: list[ChannelWiringSpec] = []
            for j, ch in enumerate(tpl.channels):
                src_ch = src_w.channel_specs[u][j]
                ch_u = replace(
                    ch,
                    period_ticks=int(period_ticks) if period_ticks is not None else int(src_ch.period_ticks),
                    delay_ticks=int(delay_ticks) if delay_ticks is not None else int(src_ch.delay_ticks),
                    in_flight_policy=in_flight_policy if in_flight_policy is not None else src_ch.in_flight_policy,
                    ti=max(1.0, float(ch.ti) * float(ti_mult)) if (ti_mult is not None and ch.role == "outer_pi_sp") else float(ch.ti),
                    kp=float(ch.kp) * float(kp_scale) if (kp_scale is not None and ch.role == "outer_pi_sp") else float(ch.kp),
                )
                updated.append(ch_u)
            per_unit_specs.append(_apply_paired_cert_unit(u, updated))
    else:
        for u in range(n):
            updated = []
            for j, ch in enumerate(src_w.channel_specs[u]):
                ch_u = replace(
                    ch,
                    period_ticks=int(period_ticks) if period_ticks is not None else int(ch.period_ticks),
                    delay_ticks=int(delay_ticks) if delay_ticks is not None else int(ch.delay_ticks),
                    in_flight_policy=in_flight_policy if in_flight_policy is not None else ch.in_flight_policy,
                    ti=max(1.0, float(ch.ti) * float(ti_mult)) if (ti_mult is not None and ch.role == "outer_pi_sp") else float(ch.ti),
                    kp=float(ch.kp) * float(kp_scale) if (kp_scale is not None and ch.role == "outer_pi_sp") else float(ch.kp),
                )
                updated.append(ch_u)
            per_unit_specs.append(_apply_paired_cert_unit(u, updated))
            new_wiring_ids.append(f"{work_order.unit_wiring_ids[u]}:paired")

    eff_sched: Optional[AuthScheduleSpec]
    if auth_schedule is not None:
        eff_sched = auth_schedule
    elif keep_auth_schedule and src_w.auth_schedule is not None:
        eff_sched = src_w.auth_schedule.clone()
    else:
        eff_sched = None

    eff_rb: Optional[ReadbackSpec]
    if readback_spec is not None:
        eff_rb = readback_spec.to(src_batch.device)
    elif readback_mode is not None:
        eff_rb = ReadbackSpec.from_modes(
            readback_mode,
            batch_size=n,
            nmv=src_batch.nmv,
            delay_ticks=int(readback_delay_ticks) if readback_mode == "delayed" else 0,
            stale_period_ticks=int(readback_stale_period_ticks) if readback_mode == "stale" else 0,
            device=src_batch.device,
        )
    elif src_w.readback_spec is not None:
        eff_rb = src_w.readback_spec.clone()
    else:
        eff_rb = None

    b_recompiled = compile_wiring_recipe(
        src_batch.with_wiring(None),
        per_unit_specs,
        builtin_regulators=builtin_regulators,
        auth_schedule=eff_sched,
        readback_spec=eff_rb,
    )
    return _finalize_work_order(
        compiled_batch=b_recompiled,
        recipe=paired_recipe,
        seed=work_order.seed,
        unit_ids=work_order.unit_ids,
        unit_mother_families=work_order.unit_mother_families,
        unit_topologies=work_order.unit_topologies,
        unit_wiring_ids=tuple(new_wiring_ids),
        unit_noise_keys=work_order.unit_noise_keys.clone(),
        unit_action_seeds=work_order.unit_action_seeds.clone(),
        unit_task_weights=work_order.unit_task_weights.clone(),
        calm_reset=calm_reset,
        paired_source_work_order_id=work_order.work_order_id,
        base_state_override=work_order.initial_state,
    )


__all__ = [
    "DIMENSIONLESS_UNIT",
    "WORK_ORDER_FACT_FIELDS",
    "WORK_ORDER_SCHEMA",
    "FactLayer",
    "HflashWorkOrder",
    "WiringTemplate",
    "WorkOrderFactField",
    "WorkOrderRecipe",
    "build_auth_schedule_from_seconds",
    "clone_paired_work_order",
    "compile_work_order",
    "enumerate_valid_wiring_templates_for_unit",
    "resolve_mv_physical_write_point",
    "resolve_pv_physical_write_point",
    "sample_single_wiring_per_instance",
    "splitmix64_u64",
]
