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
from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from hflash.core.rng import expand_unit_seeds
from hflash.core.step import reset
from hflash.core.types import ProcessBatch, SimState
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    IN_FLIGHT_POLICY_TO_ID,
    ZERO_DELTA_TO_ID,
    AuthScheduleSpec,
    ChannelWiringSpec,
    CompiledWiring,
    DeviceCapability,
    InFlightPolicy,
    InnerLoopImpl,
    PortCapability,
    WiringRole,
    ZeroDeltaPolicy,
    compile_wiring_recipe,
    init_wiring_state,
    inspect_plant_port_capabilities,
)

WORK_ORDER_SCHEMA: str = "hflash-work-order/1.0"
_MASK64: int = (1 << 64) - 1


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

    def to_dict(self) -> dict[str, Any]:
        return {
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
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WorkOrderRecipe":
        wmw_raw = d.get("wiring_mode_weights")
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
def _extract_unit_pv_info(
    batch: ProcessBatch,
    u: int,
    pv_idx: int,
    *,
    pm: Optional[Mapping[str, Any]],
    t0: Mapping[str, torch.Tensor],
    yt0_u: torch.Tensor,
) -> tuple[str, float, float, float, float]:
    """Return `(write_unit, write_offset, write_scale, sp_lo, sp_hi)` for inner PV `pv_idx` of episode `u`."""
    u_runits = batch.meta.get("unit_row_units")
    shared_ru = batch.meta.get("row_units") or batch.meta.get("cv_units")
    pv_unit = ""
    if isinstance(u_runits, (list, tuple)) and len(u_runits) == batch.n and pv_idx < len(u_runits[u]):
        pv_unit = str(u_runits[u][pv_idx]).strip()
    elif isinstance(shared_ru, (list, tuple)) and pv_idx < len(shared_ru):
        pv_unit = str(shared_ru[pv_idx]).strip()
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
                    if int(row_slot) == pv_idx and y_i < len(p_obj.ys):
                        u_cand = str(p_obj.ys[y_i].get("unit", "")).strip()
                        if u_cand:
                            pv_unit = u_cand
                            break
                break
    if not pv_unit:
        pv_unit = "eu"

    if pm is not None and "cv_offset" in pm and "cv_scale" in pm:
        pv_off = float(pm["cv_offset"][u, pv_idx].detach().cpu().item())
        pv_sc = float(pm["cv_scale"][u, pv_idx].detach().cpu().item())
        if not (math.isfinite(pv_sc) and pv_sc > 1e-9):
            pv_sc = 1.0
        if not math.isfinite(pv_off):
            pv_off = 0.0
    else:
        pv_off = 0.0
        pv_sc = 1.0

    pv0_n = float(yt0_u[pv_idx].item())
    if not math.isfinite(pv0_n):
        pv0_n = 0.5
    plo_n = float(t0["plo"][u, pv_idx].detach().cpu().item()) if "plo" in t0 else 0.0
    phi_n = float(t0["phi"][u, pv_idx].detach().cpu().item()) if "phi" in t0 else 1.0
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


def _derive_inner_pi_params(
    batch: ProcessBatch,
    u: int,
    mv_idx: int,
    cap: PortCapability,
    *,
    P0: Mapping[str, torch.Tensor],
    kp_gain_frac: float = 0.45,
    ti_mult: float = 1.0,
) -> tuple[int, float, float]:
    """Derive `(inner_pv_idx, sign_matched_kp, physical_second_ti)` strictly from batch gain/pole matrices."""
    K_u = P0["K"][u].detach().cpu()
    p1r_u = P0["p1r"][u].detach().cpu() if "p1r" in P0 else None
    dt_u = max(float(batch.c["dt"][u].detach().cpu().item()), 1e-3)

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

    kp_mag = float(kp_gain_frac) / max(mag_k, 0.25)
    kp_mag = max(0.05, min(2.0, kp_mag))
    kp = sign_k * kp_mag

    if p1r_u is not None:
        pole_rate = abs(float(p1r_u[pv_idx, mv_idx].item()))
        base_tau_s = dt_u / max(pole_rate, 0.05)
    else:
        base_tau_s = 4.0 * dt_u
    base_ti_s = max(2.5 * dt_u, min(12.0 * dt_u, base_tau_s))
    ti = max(1.0, base_ti_s * float(ti_mult))
    return pv_idx, float(kp), float(ti)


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
        if pm is not None and "mv_offset" in pm and "mv_scale" in pm:
            mv_off = float(pm["mv_offset"][u, j].detach().cpu().item())
            mv_sc = float(pm["mv_scale"][u, j].detach().cpu().item())
            if not (math.isfinite(mv_sc) and mv_sc > 1e-9):
                mv_sc = 1.0
            if not math.isfinite(mv_off):
                mv_off = 0.0
        else:
            mv_off = 0.0
            mv_sc = 100.0
        mv_unit = cap.unit.strip() if cap.unit and cap.unit.strip() else ("eu" if cap.has_builtin_regulator else "%")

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
# Fingerprinting Helpers
# ---------------------------------------------------------------------------
def _update_hash_tensor(h: "hashlib._Hash", name: str, t: Optional[torch.Tensor]) -> None:
    h.update(name.encode("utf-8"))
    if t is None:
        h.update(b"<NONE>")
        return
    arr = t.detach().cpu().contiguous().numpy()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())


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
    schedule_fingerprint: str,
    unit_ids: Sequence[str],
    unit_mother_families: Sequence[str],
    unit_topologies: Sequence[str],
    unit_wiring_ids: Sequence[str],
    unit_device_capabilities: Sequence[Sequence[str]],
    unit_upper_write_points: Sequence[Sequence[str]],
    unit_inner_loop_impls: Sequence[Sequence[str]],
    unit_noise_keys: torch.Tensor,
    unit_action_seeds: torch.Tensor,
    unit_task_weights: torch.Tensor,
    initial_state: SimState,
    paired_source_work_order_id: Optional[str],
) -> str:
    h = hashlib.sha256()
    payload = json.dumps(
        {
            "schema": WORK_ORDER_SCHEMA,
            "seed": int(seed),
            "recipe": recipe.to_dict(),
            "schedule_fingerprint": str(schedule_fingerprint),
            "paired_source_work_order_id": paired_source_work_order_id,
            "unit_ids": list(unit_ids),
            "unit_mother_families": list(unit_mother_families),
            "unit_topologies": list(unit_topologies),
            "unit_wiring_ids": list(unit_wiring_ids),
            "unit_device_capabilities": [list(r) for r in unit_device_capabilities],
            "unit_upper_write_points": [list(r) for r in unit_upper_write_points],
            "unit_inner_loop_impls": [list(r) for r in unit_inner_loop_impls],
        },
        sort_keys=True,
    )
    h.update(payload.encode("utf-8"))
    _update_hash_tensor(h, "unit_noise_keys", unit_noise_keys)
    _update_hash_tensor(h, "unit_action_seeds", unit_action_seeds)
    _update_hash_tensor(h, "unit_task_weights", unit_task_weights)
    _update_hash_tensor(h, "init.u", initial_state.u)
    _update_hash_tensor(h, "init.yt", initial_state.yt)
    if initial_state.wiring_state is not None:
        _update_hash_tensor(h, "init.ws.effective_sp", initial_state.wiring_state.effective_sp)
        _update_hash_tensor(h, "init.ws.remote_auth", initial_state.wiring_state.remote_auth)
        _update_hash_tensor(h, "init.ws.local_manual", initial_state.wiring_state.local_manual)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Immutable HflashWorkOrder
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HflashWorkOrder:
    """Immutable, cryptographically fingerprinted Hflash execution work order.

    Locks per-unit wiring, schedules, separated 3-layer factual metadata, and pre-bucketing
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
        wo_id = _compute_work_order_id(
            recipe=self.recipe,
            seed=self.seed,
            schedule_fingerprint=sched_fp,
            unit_ids=sub_uids,
            unit_mother_families=sub_fams,
            unit_topologies=sub_topos,
            unit_wiring_ids=sub_wids,
            unit_device_capabilities=sub_dcaps,
            unit_upper_write_points=sub_uwps,
            unit_inner_loop_impls=sub_ilimpls,
            unit_noise_keys=sub_nkeys,
            unit_action_seeds=sub_aseeds,
            unit_task_weights=sub_weights,
            initial_state=sub_state,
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
        """Verify structural, 3-layer factual, seed-lock, and SHA-256 fingerprint integrity."""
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

        re_id = _compute_work_order_id(
            recipe=self.recipe,
            seed=self.seed,
            schedule_fingerprint=re_sched,
            unit_ids=self.unit_ids,
            unit_mother_families=self.unit_mother_families,
            unit_topologies=self.unit_topologies,
            unit_wiring_ids=self.unit_wiring_ids,
            unit_device_capabilities=self.unit_device_capabilities,
            unit_upper_write_points=self.unit_upper_write_points,
            unit_inner_loop_impls=self.unit_inner_loop_impls,
            unit_noise_keys=self.unit_noise_keys,
            unit_action_seeds=self.unit_action_seeds,
            unit_task_weights=self.unit_task_weights,
            initial_state=self.initial_state,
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
            "schedule_fingerprint": str(self.schedule_fingerprint),
            "seed": int(self.seed),
            "n_units": int(self.n_units),
            "dims": [int(x) for x in self.batch.dims[:4]],
            "plan_steps": int(self.plan_steps),
            "handover_tick": int(self.handover_tick),
            "fixed_nseg": int(self.fixed_nseg),
            "paired_source_work_order_id": self.paired_source_work_order_id,
            "recipe": self.recipe.to_dict(),
            "unit_ids": list(self.unit_ids),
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
    wo_id = _compute_work_order_id(
        recipe=recipe,
        seed=seed,
        schedule_fingerprint=sched_fp,
        unit_ids=unit_ids,
        unit_mother_families=unit_mother_families,
        unit_topologies=unit_topologies,
        unit_wiring_ids=unit_wiring_ids,
        unit_device_capabilities=dev_caps,
        unit_upper_write_points=upper_wps,
        unit_inner_loop_impls=il_impls,
        unit_noise_keys=unit_noise_keys,
        unit_action_seeds=unit_action_seeds,
        unit_task_weights=unit_task_weights,
        initial_state=st_init,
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
        schema=WORK_ORDER_SCHEMA,
        paired_source_work_order_id=paired_source_work_order_id,
    )
    wo.verify_integrity()
    return wo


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
    mid_kp = 0.5 * (float(recipe.kp_gain_frac_range[0]) + float(recipe.kp_gain_frac_range[1]))
    mid_ti = 0.5 * (float(recipe.ti_mult_range[0]) + float(recipe.ti_mult_range[1]))

    for u in range(n):
        templates_u = enumerate_valid_wiring_templates_for_unit(
            b_work,
            u,
            recipe,
            unit_id=uids[u],
            builtin_regulators=builtin_regulators,
        )
        t_weights = [t.weight for t in templates_u]
        chosen_tpl: WiringTemplate = sample_single_wiring_per_instance(
            1,
            templates_u,
            seed=int(seed),
            unit_keys=[uids[u]],
            weights=t_weights,
        )[0]
        unit_wiring_ids.append(chosen_tpl.template_id)

        # Per-unit, per-channel stateless transport & inner-PI tuning parameterization
        mat_channels: list[ChannelWiringSpec] = []
        for j, ch in enumerate(chosen_tpl.channels):
            h_per = _mix_u64(int(seed), uids[u], j, "period_ticks")
            h_del = _mix_u64(int(seed), uids[u], j, "delay_ticks")
            h_ifp = _mix_u64(int(seed), uids[u], j, "in_flight_policy")
            per_t = int(recipe.period_ticks_choices[int(h_per) % len(recipe.period_ticks_choices)])
            del_t = int(recipe.delay_ticks_choices[int(h_del) % len(recipe.delay_ticks_choices)])
            ifp_v: InFlightPolicy = recipe.in_flight_policies[int(h_ifp) % len(recipe.in_flight_policies)]

            kp_j = float(ch.kp)
            ti_j = float(ch.ti)
            if ch.role == "outer_pi_sp":
                h_kp = _mix_u64(int(seed), uids[u], j, "kp_gain_frac")
                h_ti = _mix_u64(int(seed), uids[u], j, "ti_mult")
                kp_frac = _uniform_range(h_kp, float(recipe.kp_gain_frac_range[0]), float(recipe.kp_gain_frac_range[1]))
                ti_m = _uniform_range(h_ti, float(recipe.ti_mult_range[0]), float(recipe.ti_mult_range[1]))
                kp_j = float(ch.kp) * (kp_frac / max(mid_kp, 1e-9))
                ti_j = max(1.0, float(ch.ti) * (ti_m / max(mid_ti, 1e-9)))

            mat_channels.append(
                replace(
                    ch,
                    period_ticks=per_t,
                    delay_ticks=del_t,
                    in_flight_policy=ifp_v,
                    zero_delta_policy=recipe.zero_delta_policy,
                    kp=kp_j,
                    ti=ti_j,
                    expose_role_to_policy=recipe.expose_role_to_policy,
                )
            )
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
            unit_keys=uids,
        )

    b_wired = compile_wiring_recipe(
        b_work,
        per_unit_specs,
        builtin_regulators=builtin_regulators,
        auth_schedule=auth_sched,
    )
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
    ti_mult: Optional[float] = None,
    kp_scale: Optional[float] = None,
    auth_schedule: Optional[AuthScheduleSpec] = None,
    keep_auth_schedule: bool = True,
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

    paired_recipe = replace(
        work_order.recipe,
        paired_diagnostic=True,
        wiring_modes=(wiring_mode,) if wiring_mode is not None else work_order.recipe.wiring_modes,
        wiring_mode_weights=None if wiring_mode is not None else work_order.recipe.wiring_mode_weights,
    )

    n = src_batch.n
    per_unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
    new_wiring_ids: list[str] = []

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
                updated.append(
                    replace(
                        ch,
                        period_ticks=int(period_ticks) if period_ticks is not None else int(src_ch.period_ticks),
                        delay_ticks=int(delay_ticks) if delay_ticks is not None else int(src_ch.delay_ticks),
                        in_flight_policy=in_flight_policy if in_flight_policy is not None else src_ch.in_flight_policy,
                        ti=max(1.0, float(ch.ti) * float(ti_mult)) if (ti_mult is not None and ch.role == "outer_pi_sp") else float(ch.ti),
                        kp=float(ch.kp) * float(kp_scale) if (kp_scale is not None and ch.role == "outer_pi_sp") else float(ch.kp),
                    )
                )
            per_unit_specs.append(tuple(updated))
    else:
        for u in range(n):
            updated = []
            for ch in src_w.channel_specs[u]:
                updated.append(
                    replace(
                        ch,
                        period_ticks=int(period_ticks) if period_ticks is not None else int(ch.period_ticks),
                        delay_ticks=int(delay_ticks) if delay_ticks is not None else int(ch.delay_ticks),
                        in_flight_policy=in_flight_policy if in_flight_policy is not None else ch.in_flight_policy,
                        ti=max(1.0, float(ch.ti) * float(ti_mult)) if (ti_mult is not None and ch.role == "outer_pi_sp") else float(ch.ti),
                        kp=float(ch.kp) * float(kp_scale) if (kp_scale is not None and ch.role == "outer_pi_sp") else float(ch.kp),
                    )
                )
            per_unit_specs.append(tuple(updated))
            new_wiring_ids.append(f"{work_order.unit_wiring_ids[u]}:paired")

    eff_sched: Optional[AuthScheduleSpec]
    if auth_schedule is not None:
        eff_sched = auth_schedule
    elif keep_auth_schedule and src_w.auth_schedule is not None:
        eff_sched = src_w.auth_schedule.clone()
    else:
        eff_sched = None

    b_recompiled = compile_wiring_recipe(
        src_batch.with_wiring(None),
        per_unit_specs,
        builtin_regulators=builtin_regulators,
        auth_schedule=eff_sched,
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
    "WORK_ORDER_SCHEMA",
    "HflashWorkOrder",
    "WiringTemplate",
    "WorkOrderRecipe",
    "build_auth_schedule_from_seconds",
    "clone_paired_work_order",
    "compile_work_order",
    "enumerate_valid_wiring_templates_for_unit",
    "sample_single_wiring_per_instance",
    "splitmix64_u64",
]
