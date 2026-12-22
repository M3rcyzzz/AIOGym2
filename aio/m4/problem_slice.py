"""Problem-generation vs observation-horizon slicing decoupling for AIO M.4 / Hflash (#558 Pillar C).

Decouples:
  1. **Problem Generation ("出一道题")**:
     `generate_frozen_problem(...) -> FrozenProblem` chooses `fixed_nseg`, places faults/caps/events
     once against `plan_steps`, runs causal prehistory warmup to `handover_tick`, and freezes the
     complete `ProcessBatch` (fixed `nseg`, absolute fault/cap schedules, per-unit-time slew limits
     `slew_per_s = c['slew'] / c['dt'][:, None]`, stateless SplitMix64 `row_key`/seeds, single valid
     wiring per unit instance), exact `SimState` handover snapshot, handover buffers/frame-state,
     and SHA-256 integrity fingerprints (`schedule_fingerprint`, `problem_sha256`).
  2. **Observation Window / Horizon Slicing & Hardware Re-Bucketing ("截取它的一段")**:
     `slice_problem_arena(problem, horizon=..., unit_indices=...)` and
     `bucket_without_resampling(problem, bucket_sizes)` create isolated arenas viewing ANY
     observation horizon `h` (e.g., 96, 192, 384) or subset/permutation of units from the EXACT
     frozen handover state — NEVER re-drawing faults, disturbances, `nseg`, or wiring.
  3. **Separated Replay Recording vs Policy Comparison**:
     `record_adopted_replay` produces an `AdoptedCommandReplay` that explicitly separates raw
     `requested_actions` from plant-realized `adopted_commands` (accepted/clipped normalized move
     deltas), `adopted_u`, and `achieved_xv`, along with per-tick `events`, `loss_breakdown`,
     `in_spec`, and `problem_fingerprint`.
     `compare_policies_on_problem` evaluates multiple policies independently from deep clones of
     `problem`'s frozen handover state with order-independence and immutability verification.
  4. **Three-Axis Coverage Ledger (`WiringCoverageLedger`)**:
     Cleanly separates coverage along three orthogonal axes:
       - `by_execution_endpoint` (`direct_actuator`, `built_in_sp`, `outer_pi_sp`, `mixed`, `unknown`)
       - `writable_time` (ticks and seconds with active remote write authority vs total/live ticks)
       - `effective_updates` (accepted interventions & RL gradient updates per endpoint)

Zero plant-name branching: all dispatch in this module operates strictly via `ProcessBatch`
metadata/specs and arena protocol interfaces.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
import hashlib
import json
import math
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Type, Union

import numpy as np
import torch

from aio.m4.hflash_arena import (
    HflashCompositionalArena,
    HflashLinearArena,
    HflashPretrainArena,
)
from hflash.core.rng import expand_unit_seeds
from hflash.core.types import ProcessBatch, SimState
from hflash.wiring import compute_wired_readback_same_dim, inspect_batch_port_capabilities
from hflash.work_order import (
    sample_single_wiring_per_instance as _hflash_sample_single_wiring_per_instance,
)

PROBLEM_SLICE_SCHEMA: str = "m4-frozen-problem/v1"
ADOPTED_REPLAY_SCHEMA: str = "m4-adopted-command-replay/v1"
WIRING_COVERAGE_SCHEMA: str = "m4-wiring-coverage-ledger/v1"

EXECUTION_ENDPOINTS: tuple[str, ...] = (
    "direct_actuator",
    "built_in_sp",
    "outer_pi_sp",
    "mixed",
    "unknown",
)

_FRAME_STATE_KEYS: tuple[str, ...] = (
    "cv_tol0",
    "cv_tol0_init",
    "cum_tgt_shift",
    "os_val_prev",
    "os_bound_prev",
    "os_init",
    "mv_slew_nom0",
    "mv_pos_f0",
    "mv_norm_init",
)

_ENDPOINT_ALIAS_MAP: dict[str, str] = {
    "direct_actuator": "direct_actuator",
    "direct": "direct_actuator",
    "valve": "direct_actuator",
    "actuator": "direct_actuator",
    "built_in_sp": "built_in_sp",
    "builtin_sp": "built_in_sp",
    "explicit_inner_pi": "built_in_sp",
    "first_order_follower_approx": "built_in_sp",
    "direct_substitution": "built_in_sp",
    "inner_pi": "built_in_sp",
    "inner_sp": "built_in_sp",
    "built_in_cascade": "built_in_sp",
    "outer_pi_sp": "outer_pi_sp",
    "outer_pi": "outer_pi_sp",
    "wrapped_outer_pi": "outer_pi_sp",
    "cascade_outer_pi": "outer_pi_sp",
    "external_pi_sp": "outer_pi_sp",
    "mixed": "mixed",
    "unknown": "unknown",
}

_ARENA_CLASS_REGISTRY: dict[str, Type[HflashPretrainArena]] = {
    "HflashPretrainArena": HflashPretrainArena,
    "HflashLinearArena": HflashLinearArena,
    "HflashCompositionalArena": HflashCompositionalArena,
}

_PER_UNIT_META_KEYS: tuple[str, ...] = (
    "unit_ids",
    "unit_mother_families",
    "unit_topologies",
    "unit_wiring_ids",
    "unit_wiring_roles",
    "unit_execution_endpoints",
    "unit_port_execution_modes",
    "unit_mv_slot_modes",
    "unit_device_capabilities",
    "unit_upper_write_points",
    "unit_inner_loop_impls",
    "unit_task_weights",
    "unit_action_seeds",
    "unit_noise_keys",
)

TERMINATION_REASONS: tuple[str, ...] = (
    "completed_live",
    "process_trip",
    "numeric_fail",
    "pre_dead",
)

_NANO_SCALE: float = 1_000_000_000.0


def _to_nanos(val: float) -> int:
    f = float(val)
    return int(round(f * _NANO_SCALE)) if math.isfinite(f) else 0


def _from_nanos(val_nanos: int) -> float:
    return round(float(int(val_nanos)) / _NANO_SCALE, 6)


# ---------------------------------------------------------------------------
# Pure-metadata execution endpoint & wiring resolution (ZERO plant-name branching)
# ---------------------------------------------------------------------------
def normalize_execution_endpoint(role: Any) -> str:
    """Normalize a port or unit execution role descriptor into the canonical 5-endpoint taxonomy."""
    if role is None:
        return "unknown"
    key = str(role).strip().lower()
    return _ENDPOINT_ALIAS_MAP.get(key, "unknown")


def _aggregate_port_endpoints(port_roles: Sequence[str]) -> str:
    """Reduce a unit's per-port execution roles to its canonical unit-level endpoint."""
    if not port_roles:
        return "unknown"
    norm = [normalize_execution_endpoint(r) for r in port_roles]
    uniq = set(norm)
    if len(uniq) == 1:
        only = next(iter(uniq))
        return only if only in EXECUTION_ENDPOINTS else "unknown"
    known = {r for r in uniq if r != "unknown"}
    if not known:
        return "unknown"
    return "mixed"


def _unit_active_mv_names(batch: ProcessBatch, unit_idx: int) -> tuple[str, ...]:
    """Return active canonical MV port names for `unit_idx` strictly from `ProcessBatch` specs."""
    u_mnames = batch.meta.get("unit_mv_names")
    if (
        isinstance(u_mnames, (list, tuple))
        and len(u_mnames) == batch.n
        and len(u_mnames[unit_idx]) == batch.nmv
    ):
        names_all = tuple(str(x) for x in u_mnames[unit_idx])
    else:
        names_all = tuple(str(x) for x in batch.mv_names)
    mvm = batch.c["mvm"][unit_idx].detach().cpu() > 0.5
    return tuple(names_all[j] for j in range(batch.nmv) if j < len(names_all) and bool(mvm[j].item()))


def resolve_unit_wiring_roles(
    batch: ProcessBatch,
    *,
    wiring_roles: Optional[Any] = None,
    fallback_port_modes: Optional[Mapping[str, str]] = None,
) -> tuple[dict[str, str], ...]:
    """Resolve per-unit `{mv_name: normalized_endpoint}` maps purely from `ProcessBatch` metadata/specs."""
    n = int(batch.n)

    def _from_explicit(raw: Any) -> tuple[dict[str, str], ...]:
        if isinstance(raw, str):
            ep = normalize_execution_endpoint(raw)
            return tuple({nm: ep for nm in _unit_active_mv_names(batch, i)} for i in range(n))
        if isinstance(raw, Mapping):
            base = {str(k): normalize_execution_endpoint(v) for k, v in raw.items()}
            out_m: list[dict[str, str]] = []
            for i in range(n):
                active = _unit_active_mv_names(batch, i)
                out_m.append({nm: base.get(nm, "unknown") for nm in active} if active else dict(base))
            return tuple(out_m)
        if isinstance(raw, (list, tuple)) and len(raw) == n:
            out_s: list[dict[str, str]] = []
            for i, elem in enumerate(raw):
                active = _unit_active_mv_names(batch, i)
                if isinstance(elem, str):
                    ep = normalize_execution_endpoint(elem)
                    out_s.append({nm: ep for nm in active} if active else {"__unit__": ep})
                elif isinstance(elem, Mapping):
                    norm_e = {str(k): normalize_execution_endpoint(v) for k, v in elem.items()}
                    if active and all(nm in norm_e for nm in active):
                        out_s.append({nm: norm_e[nm] for nm in active})
                    else:
                        out_s.append(norm_e)
                elif isinstance(elem, (list, tuple)):
                    names_u = active if len(active) == len(elem) else tuple(f"mv_{j}" for j in range(len(elem)))
                    out_s.append({str(nm): normalize_execution_endpoint(r) for nm, r in zip(names_u, elem)})
                else:
                    out_s.append({nm: "unknown" for nm in active})
            return tuple(out_s)
        raise ValueError(
            f"wiring_roles must be a str, Mapping, or sequence of length n={n}, got {type(raw).__name__}"
        )

    if wiring_roles is not None:
        return _from_explicit(wiring_roles)

    # Native Pillar A `CompiledWiring` attached to `ProcessBatch.wiring_spec` (zero plant-name branching).
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is not None and hasattr(wspec, "roles"):
        out_ws: list[dict[str, str]] = []
        u_mnames = batch.meta.get("unit_mv_names")
        mvm_cpu = batch.c["mvm"].detach().cpu() > 0.5
        for i in range(n):
            roles_i = wspec.roles(episode=i, policy_view=False)
            names_i = (
                tuple(str(x) for x in u_mnames[i])
                if isinstance(u_mnames, (list, tuple)) and len(u_mnames) == n and len(u_mnames[i]) == batch.nmv
                else tuple(str(x) for x in batch.mv_names)
            )
            rm: dict[str, str] = {}
            for j in range(batch.nmv):
                if bool(mvm_cpu[i, j].item()):
                    nm = names_i[j] if j < len(names_i) else f"mv_{j}"
                    rm[nm] = normalize_execution_endpoint(roles_i[j] if j < len(roles_i) else "unknown")
            out_ws.append(rm)
        return tuple(out_ws)

    for key in ("unit_wiring_roles", "wiring_roles", "unit_port_execution_modes"):
        val = batch.meta.get(key)
        if val is not None:
            try:
                return _from_explicit(val)
            except ValueError:
                pass

    # Inspect per-plant symbolic port metadata on `batch.mech_groups` if declared (Pillar A/B hook).
    per_unit_from_mech: list[Optional[dict[str, str]]] = [None] * n
    for g in (batch.mech_groups or ()):
        if int(g.idx.numel()) == 0:
            continue
        idx_list = g.idx.detach().cpu().tolist()
        pid_list = g.m.pid.detach().cpu().tolist()
        for loc_i, u_i in enumerate(idx_list):
            q = g.m.plants[int(pid_list[loc_i])]
            q_meta = getattr(q, "meta", None)
            q_roles = (
                q_meta.get("wiring_roles") or q_meta.get("port_execution_modes")
                if isinstance(q_meta, Mapping)
                else None
            )
            role_map: dict[str, str] = {}
            found_any = False
            for w in getattr(q, "ws", ()):
                if w.get("kind") != "mv":
                    continue
                wname = str(w["name"])
                r_raw = (
                    w.get("execution_endpoint")
                    or w.get("execution_role")
                    or w.get("wiring_role")
                    or w.get("port_execution_mode")
                    or (q_roles.get(wname) if isinstance(q_roles, Mapping) else None)
                )
                if r_raw is not None:
                    found_any = True
                    role_map[wname] = normalize_execution_endpoint(r_raw)
                else:
                    role_map[wname] = "unknown"
            if found_any:
                per_unit_from_mech[int(u_i)] = role_map

    if all(x is not None for x in per_unit_from_mech):
        return tuple(x for x in per_unit_from_mech if x is not None)

    meta_pm = batch.meta.get("port_execution_modes")
    if isinstance(meta_pm, Mapping) and len(meta_pm) > 0:
        return _from_explicit(meta_pm)

    if fallback_port_modes is not None and len(fallback_port_modes) > 0:
        return _from_explicit(fallback_port_modes)

    return tuple({nm: "unknown" for nm in _unit_active_mv_names(batch, i)} for i in range(n))


def resolve_unit_execution_endpoints(
    batch: ProcessBatch,
    *,
    wiring_roles: Optional[Any] = None,
    fallback_port_modes: Optional[Mapping[str, str]] = None,
) -> tuple[str, ...]:
    """Resolve canonical unit-level execution endpoints (`direct_actuator` | `built_in_sp` |
    `outer_pi_sp` | `mixed` | `unknown`) purely from `ProcessBatch` metadata/specs."""
    n = int(batch.n)
    if wiring_roles is None:
        meta_eps = batch.meta.get("unit_execution_endpoints")
        if isinstance(meta_eps, (list, tuple)) and len(meta_eps) == n:
            return tuple(normalize_execution_endpoint(x) for x in meta_eps)
    roles_per_unit = resolve_unit_wiring_roles(
        batch,
        wiring_roles=wiring_roles,
        fallback_port_modes=fallback_port_modes,
    )
    return tuple(_aggregate_port_endpoints(list(rm.values())) for rm in roles_per_unit)


def resolve_unit_wiring_ids(
    batch: ProcessBatch,
    *,
    wiring_id: Optional[Union[str, Sequence[str]]] = None,
    execution_endpoints: Optional[Sequence[str]] = None,
) -> tuple[str, ...]:
    """Resolve exactly one canonical `wiring_id` string per unit instance."""
    n = int(batch.n)
    if wiring_id is not None:
        if isinstance(wiring_id, str):
            return (str(wiring_id),) * n
        if isinstance(wiring_id, (list, tuple)) and len(wiring_id) == n:
            return tuple(str(x) for x in wiring_id)
        raise ValueError(f"wiring_id must be a str or sequence of length n={n}, got {wiring_id!r}")

    meta_uids = batch.meta.get("unit_wiring_ids")
    if isinstance(meta_uids, (list, tuple)) and len(meta_uids) == n:
        return tuple(str(x) for x in meta_uids)

    meta_wid = batch.meta.get("wiring_id")
    if isinstance(meta_wid, str) and meta_wid:
        return (meta_wid,) * n

    wspec = getattr(batch, "wiring_spec", None)
    if wspec is not None and hasattr(wspec, "roles"):
        ids_ws: list[str] = []
        for i in range(n):
            payload = dict(
                roles=list(wspec.roles(episode=i, policy_view=False)),
                period=wspec.period_ticks[i].detach().cpu().tolist(),
                delay=wspec.delay_ticks[i].detach().cpu().tolist(),
                tags=list(wspec.write_tags[i]) if i < len(getattr(wspec, "write_tags", ())) else [],
            )
            sig = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:12]
            ids_ws.append(f"compiled_wiring:{sig}")
        return tuple(ids_ws)

    comp_meta = batch.meta.get("compositional_mech")
    if isinstance(comp_meta, Mapping):
        w_desc = comp_meta.get("wiring")
        if isinstance(w_desc, Mapping) and "canonical_signature" in w_desc:
            sig = hashlib.sha256(
                json.dumps(w_desc["canonical_signature"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:12]
            return (f"comp_wiring:{sig}",) * n

    eps = (
        tuple(str(e) for e in execution_endpoints)
        if execution_endpoints is not None and len(execution_endpoints) == n
        else ("unknown",) * n
    )
    return tuple(f"default:{ep}" for ep in eps)


def _splitmix64_u64(x: int) -> int:
    """Stateless unsigned 64-bit SplitMix64 mixer (platform-independent)."""
    m64 = (1 << 64) - 1
    z = (int(x) + 0x9E3779B97F4A7C15) & m64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
    return (z ^ (z >> 31)) & m64


def sample_single_wiring_per_instance(
    n_units: int,
    valid_wirings: Sequence[Any],
    *,
    seed: int,
    unit_keys: Optional[Sequence[Any]] = None,
    weights: Optional[Sequence[float]] = None,
) -> tuple[Any, ...]:
    """Deterministically assign EXACTLY ONE valid wiring to each training instance `i in 0..n_units-1`.

    Delegates directly to `hflash.work_order.sample_single_wiring_per_instance` so per-instance
    sampling is strictly invariant to batch size, ordering, and hardware bucketing (#558).
    """
    return _hflash_sample_single_wiring_per_instance(
        n_units,
        valid_wirings,
        seed=seed,
        unit_keys=unit_keys,
        weights=weights,
    )


# ---------------------------------------------------------------------------
# Immutable tensor / batch / state cloning, slicing & cryptographic fingerprinting
# ---------------------------------------------------------------------------
def _normalize_indices(n_total: int, indices: Optional[Sequence[int]]) -> tuple[int, ...]:
    if indices is None:
        return tuple(range(int(n_total)))
    raw = [int(i) for i in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
    if len(raw) == 0:
        raise ValueError("unit_indices must be non-empty")
    out: list[int] = []
    for i in raw:
        ii = i + n_total if i < 0 else i
        if ii < 0 or ii >= n_total:
            raise IndexError(f"unit index {i} out of range for n_units={n_total}")
        out.append(ii)
    return tuple(out)


def _select_sim_state(state: SimState, indices: Sequence[int]) -> SimState:
    """Slice and deep-clone every batched tensor field (and optional `wiring_state`) of `SimState` along dim 0."""
    idx_list = [int(i) for i in indices]
    if hasattr(state, "select_units") and callable(state.select_units):
        return state.select_units(idx_list)
    out_fields: dict[str, Any] = {}
    for f in dataclass_fields(state):
        val = getattr(state, f.name)
        if val is None:
            out_fields[f.name] = None
        else:
            idx_t = torch.tensor(idx_list, dtype=torch.long, device=val.device)
            out_fields[f.name] = val.index_select(0, idx_t).clone()
    return SimState(**out_fields)


def _slice_event_schedule_meta(
    sched: Mapping[str, Any],
    orig_n: int,
    idx_list: Sequence[int],
) -> dict[str, Any]:
    """Slice per-unit tensors/sequences inside `batch.meta['event_schedule']` cleanly."""
    out: dict[str, Any] = {}
    idx_cpu = torch.tensor(list(idx_list), dtype=torch.long)
    for k, v in sched.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == orig_n:
            out[k] = v.index_select(0, idx_cpu.to(device=v.device)).clone()
        elif isinstance(v, list) and len(v) == orig_n:
            out[k] = [v[i] for i in idx_list]
        elif isinstance(v, tuple) and len(v) == orig_n:
            out[k] = tuple(v[i] for i in idx_list)
        else:
            out[k] = v
    return out


def _slice_process_batch(
    batch: ProcessBatch,
    indices: Optional[Sequence[int]] = None,
) -> ProcessBatch:
    """Deep-clone and optionally slice/permute `ProcessBatch`, preserving `row_key`, `event_schedule`,
    and per-unit wiring metadata bit-for-bit."""
    orig_n = int(batch.n)
    idx_tup = _normalize_indices(orig_n, indices)
    sub = batch.select_units(idx_tup)

    # `ProcessBatch.select_units` does not slice `meta['event_schedule']` or custom per-unit wiring keys;
    # slice and deep-copy them explicitly so permutations and re-bucketing remain exact.
    sched = batch.meta.get("event_schedule")
    if isinstance(sched, Mapping):
        sub.meta["event_schedule"] = _slice_event_schedule_meta(sched, orig_n, idx_tup)

    for key in _PER_UNIT_META_KEYS:
        val = batch.meta.get(key)
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and int(val.shape[0]) == orig_n:
            idx_t = torch.tensor(idx_tup, dtype=torch.long, device=val.device)
            sub.meta[key] = val.index_select(0, idx_t).clone()
        elif isinstance(val, (list, tuple)) and len(val) == orig_n:
            sliced = [dict(val[i]) if isinstance(val[i], Mapping) else val[i] for i in idx_tup]
            sub.meta[key] = tuple(sliced) if isinstance(val, tuple) else sliced

    return sub


def _compute_slew_per_s(batch: ProcessBatch) -> torch.Tensor:
    """Compute frozen physical per-unit-time slew rate `batch.c['slew'] / batch.c['dt'][:, None]`."""
    slew = batch.c["slew"].detach().to(dtype=torch.float64)
    dt = batch.c["dt"].detach().to(dtype=torch.float64).clamp_min(1e-12)[:, None]
    return (slew / dt).to(dtype=batch.c["slew"].dtype).clone()


def _hash_tensor(h: "hashlib._Hash", tag: str, t: Optional[torch.Tensor]) -> None:
    h.update(tag.encode("utf-8"))
    if t is None:
        h.update(b"<NONE>")
        return
    arr = np.ascontiguousarray(t.detach().cpu().numpy())
    if arr.dtype.byteorder == ">":
        arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
    h.update(f"{arr.dtype.str}:{arr.shape}:".encode("ascii"))
    h.update(arr.tobytes())


def compute_schedule_fingerprint(
    *,
    fixed_nseg: int,
    batch: ProcessBatch,
    slew_per_s: torch.Tensor,
    handover_state: SimState,
) -> str:
    """Compute canonical SHA-256 over frozen `nseg`, segment schedule, fault/cap schedules,
    per-unit-time `slew_per_s`, stateless `row_key`, and `handover_state.{u,y,target}`."""
    h = hashlib.sha256()
    hdr = json.dumps(
        dict(
            schema=PROBLEM_SLICE_SCHEMA,
            fixed_nseg=int(fixed_nseg),
            batch_nseg=int(batch.nseg),
            n_units=int(batch.n),
            ncv=int(batch.ncv),
            nmv=int(batch.nmv),
            has_faults=bool(batch.faults is not None and batch.faults.n_slots > 0),
            has_cap=bool(batch.cap is not None),
        ),
        sort_keys=True,
        separators=(",", ":"),
    )
    h.update(hdr.encode("utf-8"))
    _hash_tensor(h, "seg_k", batch.seg_k)
    _hash_tensor(h, "row_key", batch._rng_row_key)
    _hash_tensor(h, "dt", batch.c["dt"])
    _hash_tensor(h, "slew_per_s", slew_per_s)
    if batch.faults is not None and batch.faults.n_slots > 0:
        _hash_tensor(h, "fault.active", batch.faults.active)
        _hash_tensor(h, "fault.kind", batch.faults.kind)
        _hash_tensor(h, "fault.k0", batch.faults.k0)
        _hash_tensor(h, "fault.dur", batch.faults.dur)
        _hash_tensor(h, "fault.row_mask", batch.faults.row_mask)
        _hash_tensor(h, "fault.mv_mask", batch.faults.mv_mask)
        _hash_tensor(h, "fault.param", batch.faults.param)
        _hash_tensor(h, "fault.flagged", batch.faults.flagged)
    else:
        _hash_tensor(h, "fault.none", None)
    if batch.cap is not None:
        _hash_tensor(h, "cap.active", batch.cap.active)
        _hash_tensor(h, "cap.k0", batch.cap.k0)
        _hash_tensor(h, "cap.dur", batch.cap.dur)
        _hash_tensor(h, "cap.cap_lo", batch.cap.cap_lo)
        _hash_tensor(h, "cap.cap_hi", batch.cap.cap_hi)
        _hash_tensor(h, "cap.expose_obs", batch.cap.expose_obs)
        _hash_tensor(h, "cap.narrow_lim", batch.cap.narrow_lim)
    else:
        _hash_tensor(h, "cap.none", None)
    _hash_tensor(h, "handover.u", handover_state.u)
    _hash_tensor(h, "handover.y", handover_state.y)
    _hash_tensor(h, "handover.target", handover_state.target)
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is not None:
        for wkey in ("role_id", "period_ticks", "delay_ticks", "inner_pv_idx", "kp", "ti"):
            wval = getattr(wspec, wkey, None)
            if isinstance(wval, torch.Tensor):
                _hash_tensor(h, f"wiring_spec.{wkey}", wval)
    wstate = getattr(handover_state, "wiring_state", None)
    if wstate is not None:
        for wskey in ("integrator", "effective_sp", "drive_cmd", "remote_auth", "local_manual", "auth_epoch"):
            wsval = getattr(wstate, wskey, None)
            if isinstance(wsval, torch.Tensor):
                _hash_tensor(h, f"wiring_state.{wskey}", wsval)
    return h.hexdigest()


def compute_problem_sha256(
    *,
    schedule_fingerprint: str,
    plan_steps: int,
    handover_tick: int,
    wiring_id: Sequence[str],
    wiring_roles: Sequence[Mapping[str, str]],
    handover_state: SimState,
) -> str:
    """Compute canonical SHA-256 identifying the full frozen problem (schedule + wiring + handover)."""
    h = hashlib.sha256()
    hdr = json.dumps(
        dict(
            schedule_fingerprint=str(schedule_fingerprint),
            plan_steps=int(plan_steps),
            handover_tick=int(handover_tick),
            wiring_id=[str(x) for x in wiring_id],
            wiring_roles=[{str(k): str(v) for k, v in sorted(rm.items())} for rm in wiring_roles],
        ),
        sort_keys=True,
        separators=(",", ":"),
    )
    h.update(hdr.encode("utf-8"))
    _hash_tensor(h, "handover.xv", handover_state.xv)
    _hash_tensor(h, "handover.yt", handover_state.yt)
    _hash_tensor(h, "handover.mx", handover_state.mx)
    _hash_tensor(h, "handover.dead", handover_state.tripped | handover_state.fail)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# FrozenProblem dataclass & Problem Generation / Slicing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrozenProblem:
    """Immutable-contract frozen control problem decoupled from observation window / batch slicing.

    Generated ONCE for a design horizon `plan_steps` and frozen at takeover `handover_tick`.
    Any observation horizon `h`, chunked rollout, or unit re-bucketing (`slice_problem_arena`,
    `bucket_without_resampling`) clones from this exact frozen handover snapshot without ever
    re-drawing faults, disturbances, `nseg`, or wiring.
    """

    batch: ProcessBatch
    handover_state: SimState
    handover_tick: int
    handover_hist: torch.Tensor
    handover_archive: Optional[torch.Tensor]
    handover_spec: torch.Tensor
    handover_prior: torch.Tensor
    handover_dt: torch.Tensor
    handover_cum_tgt_shift: torch.Tensor
    handover_snap: torch.Tensor
    handover_y: torch.Tensor
    handover_target: torch.Tensor
    handover_q: torch.Tensor
    handover_a: torch.Tensor
    handover_mob: torch.Tensor
    handover_zmask: torch.Tensor
    handover_rate: torch.Tensor
    handover_dead: torch.Tensor
    handover_pre_dead_mask: torch.Tensor
    handover_frame_state: dict[str, torch.Tensor]
    slew_per_s: torch.Tensor
    row_key: torch.Tensor
    unit_seeds: torch.Tensor
    plan_steps: int
    fixed_nseg: int
    wiring_id: tuple[str, ...]
    wiring_roles: tuple[dict[str, str], ...]
    execution_endpoints: tuple[str, ...]
    arena_config: dict[str, Any]
    metadata: dict[str, Any]
    work_order_id: Optional[str] = None
    unit_device_capabilities: tuple[tuple[str, ...], ...] = ()
    unit_upper_write_points: tuple[tuple[str, ...], ...] = ()
    unit_inner_loop_impls: tuple[tuple[str, ...], ...] = ()
    unit_task_weights: Optional[torch.Tensor] = None
    unit_action_seeds: Optional[torch.Tensor] = None
    unit_mother_families: tuple[str, ...] = ()
    unit_topologies: tuple[str, ...] = ()

    @property
    def n_units(self) -> int:
        return int(self.batch.n)

    @property
    def ncv(self) -> int:
        return int(self.batch.ncv)

    @property
    def nmv(self) -> int:
        return int(self.batch.nmv)

    @property
    def problem_sha256(self) -> str:
        return str(self.metadata["problem_sha256"])

    @property
    def schedule_fingerprint(self) -> str:
        return str(self.metadata["schedule_fingerprint"])

    def compute_live_fingerprints(self) -> tuple[str, str]:
        """Recompute `(schedule_fingerprint, problem_sha256)` directly from current tensor contents."""
        sched_fp = compute_schedule_fingerprint(
            fixed_nseg=self.fixed_nseg,
            batch=self.batch,
            slew_per_s=self.slew_per_s,
            handover_state=self.handover_state,
        )
        prob_fp = compute_problem_sha256(
            schedule_fingerprint=sched_fp,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            wiring_id=self.wiring_id,
            wiring_roles=self.wiring_roles,
            handover_state=self.handover_state,
        )
        return sched_fp, prob_fp

    def verify_integrity(self) -> bool:
        """Return True iff live tensors match the frozen `schedule_fingerprint` and `problem_sha256`."""
        sched_fp, prob_fp = self.compute_live_fingerprints()
        return (
            sched_fp == self.schedule_fingerprint
            and prob_fp == self.problem_sha256
        )

    def slice_units(self, unit_indices: Sequence[int]) -> "FrozenProblem":
        """Create a sub-`FrozenProblem` for `unit_indices` strictly by slicing (zero resampling)."""
        idx_tup = _normalize_indices(self.n_units, unit_indices)
        idx_sim = torch.tensor(idx_tup, dtype=torch.long, device=self.handover_cum_tgt_shift.device)
        idx_out = torch.tensor(idx_tup, dtype=torch.long, device=self.handover_hist.device)

        sub_batch = _slice_process_batch(self.batch, idx_tup)
        sub_state = _select_sim_state(self.handover_state, idx_tup)
        sub_frame = {
            k: v.index_select(0, torch.tensor(idx_tup, dtype=torch.long, device=v.device)).clone()
            for k, v in self.handover_frame_state.items()
        }
        sub_slew_per_s = self.slew_per_s.index_select(
            0, torch.tensor(idx_tup, dtype=torch.long, device=self.slew_per_s.device)
        ).clone()
        sub_row_key = sub_batch._rng_row_key.detach().clone()
        sub_unit_seeds = self.unit_seeds.index_select(
            0, torch.tensor(idx_tup, dtype=torch.long, device=self.unit_seeds.device)
        ).clone()
        sub_wid = tuple(self.wiring_id[i] for i in idx_tup)
        sub_wroles = tuple(dict(self.wiring_roles[i]) for i in idx_tup)
        sub_eps = tuple(self.execution_endpoints[i] for i in idx_tup)
        sub_dcaps = (
            tuple(self.unit_device_capabilities[i] for i in idx_tup)
            if len(self.unit_device_capabilities) == self.n_units
            else ()
        )
        sub_uwps = (
            tuple(self.unit_upper_write_points[i] for i in idx_tup)
            if len(self.unit_upper_write_points) == self.n_units
            else ()
        )
        sub_ilimpls = (
            tuple(self.unit_inner_loop_impls[i] for i in idx_tup)
            if len(self.unit_inner_loop_impls) == self.n_units
            else ()
        )
        sub_task_w = (
            self.unit_task_weights.index_select(
                0, torch.tensor(idx_tup, dtype=torch.long, device=self.unit_task_weights.device)
            ).clone()
            if self.unit_task_weights is not None
            else None
        )
        sub_act_seeds = (
            self.unit_action_seeds.index_select(
                0, torch.tensor(idx_tup, dtype=torch.long, device=self.unit_action_seeds.device)
            ).clone()
            if self.unit_action_seeds is not None
            else None
        )
        sub_fams = (
            tuple(self.unit_mother_families[i] for i in idx_tup)
            if len(self.unit_mother_families) == self.n_units
            else ()
        )
        sub_topos = (
            tuple(self.unit_topologies[i] for i in idx_tup)
            if len(self.unit_topologies) == self.n_units
            else ()
        )

        sub_cfg = dict(self.arena_config)
        orig_uids = sub_cfg.get("unit_identities")
        if isinstance(orig_uids, (list, tuple)) and len(orig_uids) == self.n_units:
            sub_cfg["unit_identities"] = tuple(orig_uids[i] for i in idx_tup)

        sched_fp = compute_schedule_fingerprint(
            fixed_nseg=self.fixed_nseg,
            batch=sub_batch,
            slew_per_s=sub_slew_per_s,
            handover_state=sub_state,
        )
        prob_fp = compute_problem_sha256(
            schedule_fingerprint=sched_fp,
            plan_steps=self.plan_steps,
            handover_tick=self.handover_tick,
            wiring_id=sub_wid,
            wiring_roles=sub_wroles,
            handover_state=sub_state,
        )
        sub_meta = dict(self.metadata)
        sub_meta.update(
            n_units=len(idx_tup),
            parent_problem_sha256=self.problem_sha256,
            parent_unit_indices=list(idx_tup),
            work_order_id=self.work_order_id,
            wiring_id=list(sub_wid),
            wiring_roles=[dict(r) for r in sub_wroles],
            execution_endpoints=list(sub_eps),
            unit_device_capabilities=[list(r) for r in sub_dcaps],
            unit_upper_write_points=[list(r) for r in sub_uwps],
            unit_inner_loop_impls=[list(r) for r in sub_ilimpls],
            unit_mother_families=list(sub_fams),
            unit_topologies=list(sub_topos),
            schedule_fingerprint=sched_fp,
            problem_sha256=prob_fp,
        )

        return FrozenProblem(
            batch=sub_batch,
            handover_state=sub_state,
            handover_tick=self.handover_tick,
            handover_hist=self.handover_hist.index_select(0, idx_out).clone(),
            handover_archive=(
                self.handover_archive.index_select(0, idx_out).clone()
                if self.handover_archive is not None
                else None
            ),
            handover_spec=self.handover_spec.index_select(0, idx_out).clone(),
            handover_prior=self.handover_prior.index_select(0, idx_out).clone(),
            handover_dt=self.handover_dt.index_select(0, idx_out).clone(),
            handover_cum_tgt_shift=self.handover_cum_tgt_shift.index_select(0, idx_sim).clone(),
            handover_snap=self.handover_snap.index_select(0, idx_out).clone(),
            handover_y=self.handover_y.index_select(0, idx_out).clone(),
            handover_target=self.handover_target.index_select(0, idx_out).clone(),
            handover_q=self.handover_q.index_select(0, idx_out).clone(),
            handover_a=self.handover_a.index_select(0, idx_out).clone(),
            handover_mob=self.handover_mob.index_select(0, idx_out).clone(),
            handover_zmask=self.handover_zmask.index_select(0, idx_out).clone(),
            handover_rate=self.handover_rate.index_select(0, idx_out).clone(),
            handover_dead=self.handover_dead.index_select(0, idx_out).clone(),
            handover_pre_dead_mask=self.handover_pre_dead_mask.index_select(0, idx_out).clone(),
            handover_frame_state=sub_frame,
            slew_per_s=sub_slew_per_s,
            row_key=sub_row_key,
            unit_seeds=sub_unit_seeds,
            plan_steps=self.plan_steps,
            fixed_nseg=self.fixed_nseg,
            wiring_id=sub_wid,
            wiring_roles=sub_wroles,
            execution_endpoints=sub_eps,
            arena_config=sub_cfg,
            metadata=sub_meta,
            work_order_id=self.work_order_id,
            unit_device_capabilities=sub_dcaps,
            unit_upper_write_points=sub_uwps,
            unit_inner_loop_impls=sub_ilimpls,
            unit_task_weights=sub_task_w,
            unit_action_seeds=sub_act_seeds,
            unit_mother_families=sub_fams,
            unit_topologies=sub_topos,
        )


@torch.no_grad()
def freeze_arena_problem(
    arena: HflashPretrainArena,
    *,
    plan_steps: Optional[int] = None,
    wiring_id: Optional[Union[str, Sequence[str]]] = None,
    wiring_roles: Optional[Any] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> FrozenProblem:
    """Freeze a freshly initialized arena at takeover (`arena.time == 0`) into an immutable `FrozenProblem`."""
    if int(arena.time) != 0:
        raise ValueError(
            f"freeze_arena_problem expects an unstepped handover arena (time=0), got time={arena.time}"
        )
    if int(arena.groups) != 1:
        raise ValueError(
            f"freeze_arena_problem expects an unforked arena (groups=1), got groups={arena.groups}"
        )

    eff_plan = int(getattr(arena, "plan_steps", arena.steps) if plan_steps is None else plan_steps)
    if eff_plan < 1:
        raise ValueError(f"plan_steps must be >= 1, got {eff_plan}")
    fixed_nseg = int(getattr(arena, "fixed_nseg", arena._batch.nseg))

    frozen_batch = _slice_process_batch(arena._batch, None)
    fallback_pm = arena._shadow_port_execution_modes()
    resolved_roles = resolve_unit_wiring_roles(
        frozen_batch,
        wiring_roles=wiring_roles,
        fallback_port_modes=fallback_pm,
    )
    resolved_endpoints = resolve_unit_execution_endpoints(
        frozen_batch,
        wiring_roles=resolved_roles,
        fallback_port_modes=fallback_pm,
    )
    resolved_wid = resolve_unit_wiring_ids(
        frozen_batch,
        wiring_id=wiring_id,
        execution_endpoints=resolved_endpoints,
    )

    # Stamp canonical wiring & work-order descriptors onto the frozen batch metadata so downstream
    # slicing & shadow coverage dispatch strictly through `ProcessBatch.meta` (zero plant-name branching).
    n_u = int(frozen_batch.n)
    wo_id = getattr(arena, "work_order_id", None) or frozen_batch.meta.get("work_order_id")
    if wo_id is not None:
        wo_id = str(wo_id)

    wspec_f = getattr(frozen_batch, "wiring_spec", None)
    if wspec_f is not None and hasattr(wspec_f, "channel_fact_layers"):
        layers_f = [wspec_f.channel_fact_layers(u) for u in range(n_u)]
        u_dcaps = tuple(tuple(str(x["device_capability"]) for x in lu) for lu in layers_f)
        u_uwps = tuple(tuple(str(x["upper_write_point"]) for x in lu) for lu in layers_f)
        u_ilimpls = tuple(tuple(str(x["inner_loop_impl"]) for x in lu) for lu in layers_f)
    else:
        a_dc = getattr(arena, "unit_device_capabilities", ()) or frozen_batch.meta.get("unit_device_capabilities", ())
        a_uwp = getattr(arena, "unit_upper_write_points", ()) or frozen_batch.meta.get("unit_upper_write_points", ())
        a_il = getattr(arena, "unit_inner_loop_impls", ()) or frozen_batch.meta.get("unit_inner_loop_impls", ())
        if len(a_dc) == n_u and len(a_uwp) == n_u and len(a_il) == n_u:
            u_dcaps = tuple(tuple(str(x) for x in r) for r in a_dc)
            u_uwps = tuple(tuple(str(x) for x in r) for r in a_uwp)
            u_ilimpls = tuple(tuple(str(x) for x in r) for r in a_il)
        else:
            caps_f = inspect_batch_port_capabilities(frozen_batch)
            u_dcaps = tuple(tuple(str(c_j.device_capability) for c_j in caps_f[u]) for u in range(n_u))
            u_uwps = tuple(
                tuple("built_in_sp" if c_j.has_builtin_regulator else "direct_actuator" for c_j in caps_f[u])
                for u in range(n_u)
            )
            u_ilimpls = tuple(tuple(str(c_j.inner_loop_impl) for c_j in caps_f[u]) for u in range(n_u))

    raw_tw = getattr(arena, "unit_task_weights", None)
    if raw_tw is None:
        raw_tw = frozen_batch.meta.get("unit_task_weights")
    u_task_w = (
        raw_tw.detach().to(device=arena.hist.device, dtype=torch.float32).reshape(n_u).clone()
        if isinstance(raw_tw, torch.Tensor) and int(raw_tw.numel()) == n_u
        else None
    )
    raw_as = getattr(arena, "unit_action_seeds", None)
    if raw_as is None:
        raw_as = frozen_batch.meta.get("unit_action_seeds")
    u_act_seeds = (
        raw_as.detach().to(device=arena.hist.device, dtype=torch.int64).reshape(n_u).clone()
        if isinstance(raw_as, torch.Tensor) and int(raw_as.numel()) == n_u
        else None
    )

    raw_fams = getattr(arena, "unit_mother_families", ()) or frozen_batch.meta.get("unit_mother_families", ())
    if isinstance(raw_fams, (list, tuple)) and len(raw_fams) == n_u:
        u_fams = tuple(str(x) for x in raw_fams)
    elif isinstance(arena, HflashCompositionalArena):
        u_fams = (f"comp:{arena.comp_family}",) * n_u
    elif isinstance(arena, HflashLinearArena):
        u_fams = tuple(arena.realized_unit_identities())
    else:
        u_fams = (str(arena.plant_name),) * n_u

    raw_topos = getattr(arena, "unit_topologies", ()) or frozen_batch.meta.get("unit_topologies", ())
    if isinstance(raw_topos, (list, tuple)) and len(raw_topos) == n_u:
        u_topos = tuple(str(x) for x in raw_topos)
    elif isinstance(arena, HflashCompositionalArena):
        u_topos = (f"{arena.n_zones}z_{arena.topology}",) * n_u
    else:
        u_topos = (f"{frozen_batch.ncv}x{frozen_batch.nmv}",) * n_u

    frozen_batch.meta["unit_wiring_ids"] = resolved_wid
    frozen_batch.meta["unit_wiring_roles"] = tuple(dict(r) for r in resolved_roles)
    frozen_batch.meta["unit_execution_endpoints"] = resolved_endpoints
    frozen_batch.meta["unit_device_capabilities"] = u_dcaps
    frozen_batch.meta["unit_upper_write_points"] = u_uwps
    frozen_batch.meta["unit_inner_loop_impls"] = u_ilimpls
    frozen_batch.meta["unit_mother_families"] = u_fams
    frozen_batch.meta["unit_topologies"] = u_topos
    if wo_id is not None:
        frozen_batch.meta["work_order_id"] = wo_id
    if u_task_w is not None:
        frozen_batch.meta["unit_task_weights"] = u_task_w.clone()
    if u_act_seeds is not None:
        frozen_batch.meta["unit_action_seeds"] = u_act_seeds.clone()

    handover_state = arena._state.clone()
    slew_per_s = _compute_slew_per_s(frozen_batch)
    row_key = frozen_batch._rng_row_key.detach().clone()
    unit_seeds = expand_unit_seeds(frozen_batch.seed, frozen_batch.n, frozen_batch.device).detach().clone()

    frame_state = {
        k: getattr(arena, f"_{k}").detach().clone()
        for k in _FRAME_STATE_KEYS
    }

    sched_fp = compute_schedule_fingerprint(
        fixed_nseg=fixed_nseg,
        batch=frozen_batch,
        slew_per_s=slew_per_s,
        handover_state=handover_state,
    )
    prob_fp = compute_problem_sha256(
        schedule_fingerprint=sched_fp,
        plan_steps=eff_plan,
        handover_tick=int(arena.w),
        wiring_id=resolved_wid,
        wiring_roles=resolved_roles,
        handover_state=handover_state,
    )

    arena_cfg: dict[str, Any] = dict(
        arena_class=type(arena).__name__,
        plant_name=str(arena.plant_name),
        seed=int(arena.seed),
        window=int(arena.window),
        spec_dim=int(arena._spec_dim),
        bound_active_input=bool(arena._bound_active_input),
        archive_k=int(arena.archive_k),
        prior_mode=str(arena.prior_mode),
        history_kind=str(arena.history_kind),
        mask_history=bool(arena.mask_history),
        guard_mode=str(arena.guard_mode),
        quiet=bool(arena.quiet),
        wrong_archive_prob=float(arena.wrong_archive_prob),
        archive_regime_shift=bool(arena.archive_regime_shift),
        industrial_drift=bool(getattr(arena, "industrial_drift", False)),
        preserve_track_limits=bool(getattr(arena, "preserve_track_limits", False)),
        execution_fidelity=str(arena._shadow_execution_fidelity()),
        solver_fidelity=str(arena._shadow_plant_solver_fidelity()),
        port_execution_modes=dict(fallback_pm),
        unit_identities=tuple(arena.realized_unit_identities()),
        pre_failed_initial=int(getattr(arena, "pre_failed_initial", 0)),
        pre_initial_tripped=int(getattr(arena, "pre_initial_tripped", 0)),
        pre_initial_fail=int(getattr(arena, "pre_initial_fail", 0)),
        pre_dead_count=int(getattr(arena, "pre_dead_count", 0)),
        pre_dead_tripped=int(getattr(arena, "pre_dead_tripped", 0)),
        pre_dead_fail=int(getattr(arena, "pre_dead_fail", 0)),
        pre_recovered_count=int(getattr(arena, "pre_recovered_count", 0)),
    )
    if isinstance(arena, HflashLinearArena):
        arena_cfg["dims_spec"] = arena.dims_spec
        arena_cfg["linear_meta"] = dict(arena.linear_meta)
    elif isinstance(arena, HflashCompositionalArena):
        arena_cfg["comp_family"] = str(arena.comp_family)
        arena_cfg["n_zones"] = int(arena.n_zones)
        arena_cfg["topology"] = str(arena.topology)

    metadata: dict[str, Any] = dict(
        schema=PROBLEM_SLICE_SCHEMA,
        problem_sha256=prob_fp,
        schedule_fingerprint=sched_fp,
        plan_steps=eff_plan,
        fixed_nseg=fixed_nseg,
        handover_tick=int(arena.w),
        n_units=int(frozen_batch.n),
        ncv=int(frozen_batch.ncv),
        nmv=int(frozen_batch.nmv),
        arena_class=type(arena).__name__,
        plant_name=str(arena.plant_name),
        seed=int(arena.seed),
        wiring_id=list(resolved_wid),
        wiring_roles=[dict(r) for r in resolved_roles],
        execution_endpoints=list(resolved_endpoints),
        work_order_id=wo_id,
        unit_device_capabilities=[list(r) for r in u_dcaps],
        unit_upper_write_points=[list(r) for r in u_uwps],
        unit_inner_loop_impls=[list(r) for r in u_ilimpls],
        unit_mother_families=list(u_fams),
        unit_topologies=list(u_topos),
        slew_per_s_shape=list(slew_per_s.shape),
        has_faults=bool(frozen_batch.faults is not None and frozen_batch.faults.n_slots > 0 and bool(frozen_batch.faults.active.any().item())),
        has_cap=bool(frozen_batch.cap is not None and bool(frozen_batch.cap.active.any().item())),
    )
    if extra_metadata:
        for mk, mv in extra_metadata.items():
            if mk not in ("problem_sha256", "schedule_fingerprint", "schema"):
                metadata[str(mk)] = mv

    return FrozenProblem(
        batch=frozen_batch,
        handover_state=handover_state,
        handover_tick=int(arena.w),
        handover_hist=arena.hist.detach().clone(),
        handover_archive=(arena.archive.detach().clone() if arena.archive is not None else None),
        handover_spec=arena.spec.detach().clone(),
        handover_prior=arena.prior.detach().clone(),
        handover_dt=arena.dt.detach().clone(),
        handover_cum_tgt_shift=frame_state["cum_tgt_shift"].clone(),
        handover_snap=arena.snap.detach().clone(),
        handover_y=arena.y.detach().clone(),
        handover_target=arena.target.detach().clone(),
        handover_q=arena.q.detach().clone(),
        handover_a=arena.a.detach().clone(),
        handover_mob=arena.mob.detach().clone(),
        handover_zmask=arena.zmask.detach().clone(),
        handover_rate=arena.rate.detach().clone(),
        handover_dead=arena.dead.detach().clone(),
        handover_pre_dead_mask=arena.pre_dead_mask.detach().clone(),
        handover_frame_state=frame_state,
        slew_per_s=slew_per_s,
        row_key=row_key,
        unit_seeds=unit_seeds,
        plan_steps=eff_plan,
        fixed_nseg=fixed_nseg,
        wiring_id=resolved_wid,
        wiring_roles=resolved_roles,
        execution_endpoints=resolved_endpoints,
        arena_config=arena_cfg,
        metadata=metadata,
        work_order_id=wo_id,
        unit_device_capabilities=u_dcaps,
        unit_upper_write_points=u_uwps,
        unit_inner_loop_impls=u_ilimpls,
        unit_task_weights=u_task_w,
        unit_action_seeds=u_act_seeds,
        unit_mother_families=u_fams,
        unit_topologies=u_topos,
    )


@torch.no_grad()
def generate_frozen_problem(
    cfg: Any,
    b: Optional[int] = None,
    plant_name: Optional[str] = None,
    seed: int = 0,
    device: Any = "cpu",
    *,
    plan_steps: int = 96,
    fixed_nseg: Optional[int] = None,
    prior: str = "full",
    history: str = "mixed",
    mask_history: bool = False,
    archive_k: Optional[int] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    permute_slots: bool = True,
    dv_delay_max: int = 0,
    quiet: bool = False,
    wrong_archive_prob: float = 0.0,
    archive_regime_shift: bool = False,
    industrial_drift: bool = False,
    preserve_track_limits: bool = False,
    wiring_id: Optional[Union[str, Sequence[str]]] = None,
    wiring_roles: Optional[Any] = None,
    batch: Optional[ProcessBatch] = None,
    dims: Optional[Union[str, Sequence[int]]] = None,
    comp_family: Optional[str] = None,
    n_zones: int = 3,
    topology: str = "line",
    arena_kwargs: Optional[Mapping[str, Any]] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> FrozenProblem:
    """Generate ONCE ("出一道题") and freeze a complete `FrozenProblem` for design horizon `plan_steps`.

    Supports all four Hflash problem sources without plant-name branching:
      1. Pre-built `ProcessBatch` (`batch=...`, e.g. wired/compositional batches).
      2. Mechanistic `HflashPretrainArena` (`plant_name=...`).
      3. Compositional conservation networks `HflashCompositionalArena` (`comp_family=...`).
      4. Linear MIMO families `HflashLinearArena` (`dims=...`).
    """
    if int(plan_steps) < 1:
        raise ValueError(f"plan_steps must be >= 1, got {plan_steps}")
    if fixed_nseg is not None and int(fixed_nseg) < 1:
        raise ValueError(f"fixed_nseg must be >= 1, got {fixed_nseg}")

    extra_kw = dict(arena_kwargs) if arena_kwargs is not None else {}

    if batch is not None:
        if b is not None and int(b) != int(batch.n):
            raise ValueError(f"b={b} does not match batch.n={batch.n}")
        arena = HflashPretrainArena.from_batch(
            cfg,
            batch,
            seed=seed,
            device=device,
            steps=int(plan_steps),
            plan_steps=int(plan_steps),
            prior=prior,
            history=history,
            mask_history=mask_history,
            archive_k=archive_k,
            guard_mode=guard_mode,
            quiet=quiet,
            wrong_archive_prob=wrong_archive_prob,
            archive_regime_shift=archive_regime_shift,
            industrial_drift=industrial_drift,
            preserve_track_limits=preserve_track_limits,
            plant_name=plant_name,
        )
    elif comp_family is not None:
        if b is None or int(b) < 1:
            raise ValueError(f"b must be a positive integer for compositional problems, got b={b}")
        arena = HflashCompositionalArena(
            cfg,
            int(b),
            comp_family=comp_family,
            n_zones=int(n_zones),
            topology=topology,
            seed=seed,
            device=device,
            steps=int(plan_steps),
            plan_steps=int(plan_steps),
            fixed_nseg=fixed_nseg,
            prior=prior,
            history=history,
            mask_history=mask_history,
            archive_k=archive_k,
            guard_mode=guard_mode,
            permute_slots=permute_slots,
            dv_delay_max=dv_delay_max if dv_delay_max > 0 else int(extra_kw.pop("dv_delay_max", 8)),
            quiet=quiet,
            wrong_archive_prob=wrong_archive_prob,
            archive_regime_shift=archive_regime_shift,
            industrial_drift=industrial_drift,
            preserve_track_limits=preserve_track_limits,
            **extra_kw,
        )
    elif dims is not None:
        if b is None or int(b) < 1:
            raise ValueError(f"b must be a positive integer for linear problems, got b={b}")
        arena = HflashLinearArena(
            cfg,
            int(b),
            dims=dims,
            seed=seed,
            device=device,
            steps=int(plan_steps),
            plan_steps=int(plan_steps),
            fixed_nseg=fixed_nseg,
            prior=prior,
            history=history,
            mask_history=mask_history,
            archive_k=archive_k,
            guard_mode=guard_mode,
            permute_slots=permute_slots,
            quiet=quiet,
            wrong_archive_prob=wrong_archive_prob,
            archive_regime_shift=archive_regime_shift,
            **extra_kw,
        )
    else:
        if plant_name is None or b is None or int(b) < 1:
            raise ValueError(
                "generate_frozen_problem requires either `batch`, `(b, plant_name)`, `(b, comp_family)`, or `(b, dims)`"
            )
        arena = HflashPretrainArena(
            cfg,
            int(b),
            plant_name,
            seed,
            device,
            steps=int(plan_steps),
            plan_steps=int(plan_steps),
            fixed_nseg=fixed_nseg,
            prior=prior,
            history=history,
            mask_history=mask_history,
            archive_k=archive_k,
            guard_mode=guard_mode,
            permute_slots=permute_slots,
            dv_delay_max=dv_delay_max,
            quiet=quiet,
            wrong_archive_prob=wrong_archive_prob,
            archive_regime_shift=archive_regime_shift,
            industrial_drift=industrial_drift,
            preserve_track_limits=preserve_track_limits,
            **extra_kw,
        )

    return freeze_arena_problem(
        arena,
        plan_steps=int(plan_steps),
        wiring_id=wiring_id,
        wiring_roles=wiring_roles,
        extra_metadata=extra_metadata,
    )


def _populate_arena_from_frozen_problem(
    arena: HflashPretrainArena,
    problem: FrozenProblem,
    *,
    horizon: int,
    unit_indices: Optional[Sequence[int]] = None,
    device: Any = None,
) -> HflashPretrainArena:
    """Populate an arena instance from deep clones of `problem` (zero resampling, zero parent mutation)."""
    if int(horizon) < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    idx_tup = _normalize_indices(problem.n_units, unit_indices)
    n_sub = len(idx_tup)

    out_dev = torch.device(problem.handover_hist.device if device is None else device)
    sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

    ac = problem.arena_config
    arena.b = n_sub
    arena.plant_name = str(ac["plant_name"])
    arena.steps = int(horizon)
    arena.plan_steps = int(problem.plan_steps)
    arena.fixed_nseg = int(problem.fixed_nseg)
    arena.dev = out_dev if device is None else device
    arena._out_dev = out_dev
    arena._sim_dev = sim_dev
    arena.groups = 1
    arena.prior_mode = str(ac["prior_mode"])
    arena.history_kind = str(ac["history_kind"])
    arena.mask_history = bool(ac["mask_history"])
    arena.guard_mode = ac["guard_mode"]
    arena.window = int(ac["window"])
    arena._spec_dim = int(ac["spec_dim"])
    arena._bound_active_input = bool(ac["bound_active_input"])
    arena.archive_k = int(ac["archive_k"])
    arena.w = int(problem.handover_tick)
    arena.seed = int(ac["seed"])
    arena.quiet = bool(ac["quiet"])
    arena.wrong_archive_prob = float(ac["wrong_archive_prob"])
    arena.archive_regime_shift = bool(ac["archive_regime_shift"])
    arena.industrial_drift = bool(ac["industrial_drift"])
    arena.preserve_track_limits = bool(ac["preserve_track_limits"])

    if isinstance(arena, HflashLinearArena):
        arena.dims_spec = ac.get("dims_spec", (problem.ncv, problem.nmv))
        arena.linear_meta = dict(ac.get("linear_meta", {}))
    elif isinstance(arena, HflashCompositionalArena):
        arena.comp_family = str(ac.get("comp_family", "thermal"))
        arena.n_zones = int(ac.get("n_zones", 3))
        arena.topology = str(ac.get("topology", "line"))

    # Deep-clone & slice ProcessBatch and SimState without re-drawing anything.
    sub_batch = _slice_process_batch(problem.batch, idx_tup).to(sim_dev, torch.float32)
    sub_state = _select_sim_state(problem.handover_state, idx_tup).to(sim_dev)

    arena._batch = sub_batch
    arena._state = sub_state
    arena.c = int(sub_batch.ncv)
    arena.m = int(sub_batch.nmv)
    arena._sim_k = int(problem.handover_tick)
    arena.dynamic_spec = True
    arena.time = 0

    for fk in _FRAME_STATE_KEYS:
        src_t = problem.handover_frame_state[fk]
        idx_f = torch.tensor(idx_tup, dtype=torch.long, device=src_t.device)
        setattr(arena, f"_{fk}", src_t.index_select(0, idx_f).to(device=sim_dev).clone())

    idx_out = torch.tensor(idx_tup, dtype=torch.long, device=problem.handover_hist.device)

    def _slice_out(t: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        sl = t.index_select(0, idx_out.to(device=t.device))
        return sl.to(device=out_dev, dtype=(t.dtype if dtype is None else dtype)).clone()

    arena.hist = _slice_out(problem.handover_hist, torch.float32)
    arena.archive = (
        _slice_out(problem.handover_archive, torch.float32)
        if problem.handover_archive is not None
        else None
    )
    arena.spec = _slice_out(problem.handover_spec, torch.float32)
    arena.prior = _slice_out(problem.handover_prior, torch.float32)
    arena.dt = _slice_out(problem.handover_dt, torch.float32)
    arena.snap = _slice_out(problem.handover_snap, torch.float32)
    arena.remote_auth = arena.snap[:, arena.c :, 8].clone()
    arena.y = _slice_out(problem.handover_y, torch.float32)
    arena.target = _slice_out(problem.handover_target, torch.float32)
    arena.q = _slice_out(problem.handover_q, torch.float32)
    arena.a = _slice_out(problem.handover_a, torch.float32)
    arena.mob = _slice_out(problem.handover_mob, torch.float32)
    arena.zmask = _slice_out(problem.handover_zmask, torch.float32)
    arena.rate = _slice_out(problem.handover_rate, torch.float32)
    arena.dead = _slice_out(problem.handover_dead, torch.bool)
    arena.pre_dead_mask = _slice_out(problem.handover_pre_dead_mask, torch.bool)

    if idx_tup == tuple(range(problem.n_units)):
        arena.pre_failed_initial = int(ac.get("pre_failed_initial", 0))
        arena.pre_initial_tripped = int(ac.get("pre_initial_tripped", 0))
        arena.pre_initial_fail = int(ac.get("pre_initial_fail", 0))
        arena.pre_dead_count = int(ac.get("pre_dead_count", int(arena.pre_dead_mask.sum().item())))
        arena.pre_dead_tripped = int(ac.get("pre_dead_tripped", int(sub_state.tripped.sum().item())))
        arena.pre_dead_fail = int(ac.get("pre_dead_fail", int(sub_state.fail.sum().item())))
        arena.pre_recovered_count = int(ac.get("pre_recovered_count", 0))
    else:
        arena.pre_dead_tripped = int(sub_state.tripped.sum().item())
        arena.pre_dead_fail = int(sub_state.fail.sum().item())
        arena.pre_dead_count = int(arena.pre_dead_mask.sum().item())
        arena.pre_failed_initial = arena.pre_dead_count
        arena.pre_initial_tripped = arena.pre_dead_tripped
        arena.pre_initial_fail = arena.pre_dead_fail
        arena.pre_recovered_count = 0

    arena._frozen_problem_sha256 = problem.problem_sha256
    arena._frozen_schedule_fingerprint = problem.schedule_fingerprint
    arena._frozen_unit_indices = idx_tup
    arena._frozen_wiring_ids = tuple(problem.wiring_id[i] for i in idx_tup)
    arena._frozen_execution_endpoints = tuple(problem.execution_endpoints[i] for i in idx_tup)
    arena._frozen_execution_fidelity = str(ac.get("execution_fidelity", ""))
    arena._frozen_solver_fidelity = str(ac.get("solver_fidelity", ""))
    arena._frozen_port_execution_modes = dict(ac.get("port_execution_modes", {}))
    orig_uids = ac.get("unit_identities")
    arena._frozen_unit_identities = (
        tuple(orig_uids[i] for i in idx_tup)
        if isinstance(orig_uids, (list, tuple)) and len(orig_uids) == problem.n_units
        else None
    )

    # Restore locked work-order identity, 3-layer factual metadata, task weights, action seeds,
    # cached same-dim mask, and handover factual baseline without resampling (#558).
    arena.work_order = None
    arena.work_order_id = problem.work_order_id
    arena.unit_device_capabilities = (
        tuple(problem.unit_device_capabilities[i] for i in idx_tup)
        if len(problem.unit_device_capabilities) == problem.n_units
        else ()
    )
    arena.unit_upper_write_points = (
        tuple(problem.unit_upper_write_points[i] for i in idx_tup)
        if len(problem.unit_upper_write_points) == problem.n_units
        else ()
    )
    arena.unit_inner_loop_impls = (
        tuple(problem.unit_inner_loop_impls[i] for i in idx_tup)
        if len(problem.unit_inner_loop_impls) == problem.n_units
        else ()
    )
    arena.unit_mother_families = (
        tuple(problem.unit_mother_families[i] for i in idx_tup)
        if len(problem.unit_mother_families) == problem.n_units
        else ()
    )
    arena.unit_topologies = (
        tuple(problem.unit_topologies[i] for i in idx_tup)
        if len(problem.unit_topologies) == problem.n_units
        else ()
    )
    arena.unit_task_weights = (
        _slice_out(problem.unit_task_weights, torch.float32)
        if problem.unit_task_weights is not None
        else None
    )
    arena.unit_action_seeds = (
        _slice_out(problem.unit_action_seeds, torch.int64)
        if problem.unit_action_seeds is not None
        else None
    )
    arena.lock_per_unit_sampling = bool(
        arena.unit_action_seeds is not None or arena.work_order_id is not None
    )
    arena._cached_same_dim_pub = (
        compute_wired_readback_same_dim(sub_batch, permuted=True).to(device=sim_dev, dtype=torch.bool)
        if sub_batch.wiring_spec is not None
        else None
    )
    ws_sub = getattr(sub_state, "wiring_state", None)
    arena._handover_wiring_factual = (
        {k: v.clone() for k, v in ws_sub.channel_factual_summary(sub_batch).items()}
        if (sub_batch.wiring_spec is not None and ws_sub is not None)
        else None
    )

    # Initialize per-step diagnostic & command/loss breakdown buffers.
    z_b = torch.zeros(n_sub, device=out_dev, dtype=torch.float32)
    z_bm = torch.zeros((n_sub, arena.m), device=out_dev, dtype=torch.float32)
    z_bc = torch.zeros((n_sub, arena.c), device=out_dev, dtype=torch.float32)
    z_bm_b = torch.zeros((n_sub, arena.m), device=out_dev, dtype=torch.bool)
    z_bm_i = torch.zeros((n_sub, arena.m), device=out_dev, dtype=torch.long)
    neg_bm_i = torch.full((n_sub, arena.m), -1, device=out_dev, dtype=torch.long)
    arena.last_max_viol = z_b.clone()
    arena.last_any_viol = torch.zeros(n_sub, device=out_dev, dtype=torch.bool)
    arena.last_econ_cost = z_b.clone()
    arena.last_trk_term = z_b.clone()
    arena.last_zon_term = z_b.clone()
    arena.last_travel_pen = z_b.clone()
    arena.last_cmd_pen = z_b.clone()
    arena.last_raw_op_cost = z_b.clone()
    arena.last_post_event_cost = z_b.clone()
    arena.last_new_process_trip = z_b.clone()
    arena.last_new_numeric_fail = z_b.clone()
    arena.last_new_auth_exit = z_b.clone()
    arena.last_spec_in_band_frac = z_b.clone()
    arena.last_spec_all_in_band = z_b.clone()
    arena.last_reachable_ref_in_band_frac = z_b.clone()
    arena.last_reachable_ref_all_in_band = z_b.clone()
    arena.last_write_authority = z_bm.clone()
    arena.last_remote_authorized = z_bm_b.clone()
    arena.last_write_window_open = z_bm_b.clone()
    arena.last_packet_sent = z_bm_b.clone()
    arena.last_sent_request_id = neg_bm_i.clone()
    arena.last_sent_clipped = z_bm_b.clone()
    arena.last_settled_request_id = neg_bm_i.clone()
    arena.last_settled_status = z_bm_i.clone()
    arena.last_settled_clipped = z_bm_b.clone()
    arena.last_in_flight_count = z_bm_i.clone()
    arena.last_requested_action = z_bm.clone()
    arena.last_sent_action = z_bm.clone()
    arena.last_adopted_command = z_bm.clone()
    arena.last_upper_adopted_command = z_bm.clone()
    arena.last_upper_adopted_mask = z_bm_b.clone()
    arena.last_effective_sp = z_bm.clone()
    arena.last_effective_sp_delta = z_bm.clone()
    arena.last_lower_drive_delta = z_bm.clone()
    arena.last_inner_pv = z_bc.clone()
    arena.last_adopted_u = z_bm.clone()
    arena.last_achieved_xv = z_bm.clone()

    arena._init_shadow_event_tracking()
    return arena


@torch.no_grad()
def slice_problem_arena(
    problem: FrozenProblem,
    *,
    horizon: Optional[int] = None,
    unit_indices: Optional[Sequence[int]] = None,
    device: Any = None,
    arena_cls: Optional[Type[HflashPretrainArena]] = None,
) -> HflashPretrainArena:
    """Create an isolated `HflashPretrainArena` viewing `problem` over `horizon` and `unit_indices`.

    Observation window `horizon` and hardware batch slice `unit_indices` can vary freely (e.g.,
    96 vs 192 vs 384, or 8 units vs 3+5 buckets) without EVER re-drawing faults, disturbances,
    `nseg`, or wiring.
    """
    eff_horizon = int(problem.plan_steps if horizon is None else horizon)
    if eff_horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {eff_horizon}")
    cls_use = (
        arena_cls
        if arena_cls is not None
        else _ARENA_CLASS_REGISTRY.get(str(problem.arena_config.get("arena_class", "")), HflashPretrainArena)
    )
    arena = cls_use.__new__(cls_use)
    return _populate_arena_from_frozen_problem(
        arena,
        problem,
        horizon=eff_horizon,
        unit_indices=unit_indices,
        device=device,
    )


@dataclass(frozen=True)
class ProblemBucket:
    """One execution bucket sliced from a `FrozenProblem` without resampling."""

    bucket_index: int
    unit_indices: tuple[int, ...]
    arena: HflashPretrainArena
    wiring_ids: tuple[str, ...]
    execution_endpoints: tuple[str, ...]
    problem_fingerprint: str
    work_order_id: Optional[str] = None
    unit_device_capabilities: tuple[tuple[str, ...], ...] = ()
    unit_upper_write_points: tuple[tuple[str, ...], ...] = ()
    unit_inner_loop_impls: tuple[tuple[str, ...], ...] = ()
    unit_mother_families: tuple[str, ...] = ()
    unit_topologies: tuple[str, ...] = ()


@torch.no_grad()
def bucket_without_resampling(
    problem: FrozenProblem,
    bucket_sizes: Sequence[int],
    *,
    horizon: Optional[int] = None,
    order: Optional[Sequence[int]] = None,
    device: Any = None,
) -> list[ProblemBucket]:
    """Partition `problem` into hardware execution buckets strictly by permuting/slicing units.

    Guarantees:
      - Every unit in `0..problem.n_units - 1` appears in exactly one bucket (zero drops/duplicates).
      - Each unit keeps its exact single valid wiring, frozen faults/caps, frozen `nseg`, frozen
        `slew_per_s`, and frozen handover state — ZERO resampling.
    """
    n_total = problem.n_units
    sizes = [int(s) for s in bucket_sizes]
    if not sizes or any(s < 1 for s in sizes):
        raise ValueError(f"bucket_sizes must contain positive integers, got {bucket_sizes!r}")
    if sum(sizes) != n_total:
        raise ValueError(
            f"sum(bucket_sizes)={sum(sizes)} must equal problem.n_units={n_total}"
        )

    if order is None:
        perm = tuple(range(n_total))
    else:
        perm = _normalize_indices(n_total, order)
        if len(perm) != n_total or len(set(perm)) != n_total:
            raise ValueError(
                f"order must be a permutation of 0..{n_total - 1}, got {order!r}"
            )

    eff_horizon = int(problem.plan_steps if horizon is None else horizon)
    buckets: list[ProblemBucket] = []
    pos = 0
    for b_idx, sz in enumerate(sizes):
        idxs = perm[pos : pos + sz]
        pos += sz
        arena_b = slice_problem_arena(
            problem,
            horizon=eff_horizon,
            unit_indices=idxs,
            device=device,
        )
        buckets.append(
            ProblemBucket(
                bucket_index=b_idx,
                unit_indices=idxs,
                arena=arena_b,
                wiring_ids=tuple(problem.wiring_id[i] for i in idxs),
                execution_endpoints=tuple(problem.execution_endpoints[i] for i in idxs),
                problem_fingerprint=problem.problem_sha256,
                work_order_id=problem.work_order_id,
                unit_device_capabilities=(
                    tuple(problem.unit_device_capabilities[i] for i in idxs)
                    if len(problem.unit_device_capabilities) == problem.n_units
                    else ()
                ),
                unit_upper_write_points=(
                    tuple(problem.unit_upper_write_points[i] for i in idxs)
                    if len(problem.unit_upper_write_points) == problem.n_units
                    else ()
                ),
                unit_inner_loop_impls=(
                    tuple(problem.unit_inner_loop_impls[i] for i in idxs)
                    if len(problem.unit_inner_loop_impls) == problem.n_units
                    else ()
                ),
                unit_mother_families=(
                    tuple(problem.unit_mother_families[i] for i in idxs)
                    if len(problem.unit_mother_families) == problem.n_units
                    else ()
                ),
                unit_topologies=(
                    tuple(problem.unit_topologies[i] for i in idxs)
                    if len(problem.unit_topologies) == problem.n_units
                    else ()
                ),
            )
        )
    return buckets


# ---------------------------------------------------------------------------
# Separated Replay Recording vs Policy Comparison
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdoptedCommandReplay:
    """Per-tick replay explicitly separating raw policy `requested_actions`, upper-layer
    `adopted_commands` (accepted/clipped upper-layer SP or direct-actuator deltas),
    lower-layer physical `lower_drive_delta`, `adopted_u`, `achieved_xv`, and `inner_pv`,
    alongside exact `events`, `loss_breakdown`, `in_spec`, and `problem_fingerprint`."""

    schema: str
    policy_name: str
    problem_fingerprint: str
    schedule_fingerprint: str
    horizon: int
    handover_tick: int
    unit_indices: tuple[int, ...]
    requested_actions: torch.Tensor       # (B, H, M) float32
    adopted_commands: torch.Tensor        # (B, H, M) float32 (upper-layer adopted commands)
    adopted_u: torch.Tensor               # (B, H, M) float32
    achieved_xv: torch.Tensor             # (B, H, M) float32
    write_authority: torch.Tensor         # (B, H, M) float32
    command_clipped_mask: torch.Tensor    # (B, H, M) bool
    scores: torch.Tensor                  # (B, H, 7) float32: [cost, iae, travel, newtrip, live, in_band, cmd_travel]
    events: dict[str, torch.Tensor]
    loss_breakdown: dict[str, torch.Tensor]
    in_spec: dict[str, torch.Tensor]
    shadow_coverage: dict[str, Any]
    summary: dict[str, Any]
    upper_adopted_mask: torch.Tensor      # (B, H, M) bool
    effective_sp: torch.Tensor            # (B, H, M) float32 (0 when unwired)
    effective_sp_delta: torch.Tensor      # (B, H, M) float32
    lower_drive_delta: torch.Tensor       # (B, H, M) float32 ((u_new - u0) / slew_nom)
    inner_pv: torch.Tensor                # (B, H, C) float32 (realized CV / inner-loop PV)
    authorized_mask: torch.Tensor         # (B, H, M) bool (pre-step live remote auth)
    write_window_mask: torch.Tensor       # (B, H, M) bool (pre-step live remote auth & write window open)
    packet_sent_mask: torch.Tensor        # (B, H, M) bool (actual transmitted packets)
    sent_request_id: torch.Tensor         # (B, H, M) int64 (-1 when no packet sent)
    sent_clipped_mask: torch.Tensor       # (B, H, M) bool
    settled_request_id: torch.Tensor      # (B, H, M) int64 (-1 when no request settled)
    settled_status: torch.Tensor          # (B, H, M) int64 (SETTLE_* enum)
    settled_clipped_mask: torch.Tensor    # (B, H, M) bool
    in_flight_count_final: torch.Tensor   # (B, M) int64 (remaining in-flight packets at horizon end)


@torch.no_grad()
def record_adopted_replay(
    problem: FrozenProblem,
    policy_fn: Callable[[Any, int], torch.Tensor],
    *,
    horizon: Optional[int] = None,
    unit_indices: Optional[Sequence[int]] = None,
    policy_name: str = "policy",
    device: Any = None,
    reset_policy: bool = True,
    clip_tol: float = 1e-5,
) -> AdoptedCommandReplay:
    """Roll `policy_fn` on an isolated slice of `problem` and record requested vs adopted commands,
    per-tick events, loss breakdown, request-ID settlement, and in-spec compliance without mutating `problem`."""
    eff_horizon = int(problem.plan_steps if horizon is None else horizon)
    idx_tup = _normalize_indices(problem.n_units, unit_indices)
    env = slice_problem_arena(
        problem,
        horizon=eff_horizon,
        unit_indices=idx_tup,
        device=device,
    )
    if reset_policy and hasattr(policy_fn, "reset") and callable(policy_fn.reset):
        policy_fn.reset()

    b = int(env.b)
    c = int(env.c)
    m = int(env.m)
    h = eff_horizon
    w0 = int(env.w)
    is_wired = getattr(problem.batch, "wiring_spec", None) is not None

    req_buf = torch.empty((b, h, m), dtype=torch.float32)
    adopt_buf = torch.empty((b, h, m), dtype=torch.float32)
    upper_mask_buf = torch.zeros((b, h, m), dtype=torch.bool)
    eff_sp_buf = torch.zeros((b, h, m), dtype=torch.float32)
    eff_sp_delta_buf = torch.zeros((b, h, m), dtype=torch.float32)
    lower_drive_buf = torch.zeros((b, h, m), dtype=torch.float32)
    inner_pv_buf = torch.zeros((b, h, c), dtype=torch.float32)
    auth_mask_buf = torch.zeros((b, h, m), dtype=torch.bool)
    win_mask_buf = torch.zeros((b, h, m), dtype=torch.bool)
    pkt_sent_buf = torch.zeros((b, h, m), dtype=torch.bool)
    sent_req_id_buf = torch.full((b, h, m), -1, dtype=torch.long)
    sent_clip_buf = torch.zeros((b, h, m), dtype=torch.bool)
    settle_req_id_buf = torch.full((b, h, m), -1, dtype=torch.long)
    settle_stat_buf = torch.zeros((b, h, m), dtype=torch.long)
    settle_clip_buf = torch.zeros((b, h, m), dtype=torch.bool)
    u_buf = torch.empty((b, h, m), dtype=torch.float32)
    xv_buf = torch.empty((b, h, m), dtype=torch.float32)
    auth_buf = torch.empty((b, h, m), dtype=torch.float32)
    scores_buf = torch.empty((b, h, 7), dtype=torch.float32)

    ev_proc_trip = torch.zeros((b, h), dtype=torch.bool)
    ev_num_fail = torch.zeros((b, h), dtype=torch.bool)
    ev_any_viol = torch.zeros((b, h), dtype=torch.bool)
    ev_max_viol = torch.zeros((b, h), dtype=torch.float32)
    ev_dead = torch.zeros((b, h), dtype=torch.bool)
    ev_alive_pre = torch.zeros((b, h), dtype=torch.bool)
    ev_cap_active = torch.zeros((b, h), dtype=torch.bool)
    ev_fault_active = torch.zeros((b, h), dtype=torch.bool)
    ev_authorized = torch.zeros((b, h), dtype=torch.bool)
    ev_writable = torch.zeros((b, h), dtype=torch.bool)

    lb_total = torch.zeros((b, h), dtype=torch.float32)
    lb_raw_op = torch.zeros((b, h), dtype=torch.float32)
    lb_post_ev = torch.zeros((b, h), dtype=torch.float32)
    lb_trk = torch.zeros((b, h), dtype=torch.float32)
    lb_zon = torch.zeros((b, h), dtype=torch.float32)
    lb_travel = torch.zeros((b, h), dtype=torch.float32)
    lb_cmd = torch.zeros((b, h), dtype=torch.float32)

    sp_frac = torch.zeros((b, h), dtype=torch.float32)
    sp_all = torch.zeros((b, h), dtype=torch.bool)
    rr_frac = torch.zeros((b, h), dtype=torch.float32)
    rr_all = torch.zeros((b, h), dtype=torch.bool)

    cap = env._batch.cap
    flt = env._batch.faults

    for tick in range(h):
        k_abs = w0 + tick
        alive_pre = (~env.dead).detach().cpu().bool()
        mob_pre = env.mob.detach().cpu().to(torch.float32)
        rem_auth_pre = getattr(env, "remote_auth", env.mob).detach().cpu().to(torch.float32)
        ev_alive_pre[:, tick] = alive_pre
        auth_buf[:, tick, :] = mob_pre
        ev_authorized[:, tick] = alive_pre & (rem_auth_pre > 0.5).any(dim=1)
        ev_writable[:, tick] = alive_pre & (mob_pre > 0.5).any(dim=1)

        if cap is not None:
            ev_cap_active[:, tick] = cap.active_at(k_abs).any(dim=1).detach().cpu().bool()
        if flt is not None and flt.n_slots > 0:
            flt_on = (flt.active & (k_abs >= flt.k0) & (k_abs < flt.k0 + flt.dur)).any(dim=1)
            ev_fault_active[:, tick] = flt_on.detach().cpu().bool()

        raw_act = policy_fn(env, tick)
        cost, metrics = env.step(raw_act)

        req_cpu = env.last_requested_action.detach().cpu().to(torch.float32)
        adp_cpu = env.last_adopted_command.detach().cpu().to(torch.float32)
        req_buf[:, tick, :] = req_cpu
        adopt_buf[:, tick, :] = adp_cpu
        upper_mask_buf[:, tick, :] = env.last_upper_adopted_mask.detach().cpu().bool()
        eff_sp_buf[:, tick, :] = env.last_effective_sp.detach().cpu().to(torch.float32)
        eff_sp_delta_buf[:, tick, :] = env.last_effective_sp_delta.detach().cpu().to(torch.float32)
        lower_drive_buf[:, tick, :] = env.last_lower_drive_delta.detach().cpu().to(torch.float32)
        inner_pv_buf[:, tick, :] = env.last_inner_pv.detach().cpu().to(torch.float32)
        auth_mask_buf[:, tick, :] = env.last_remote_authorized.detach().cpu().bool()
        win_mask_buf[:, tick, :] = env.last_write_window_open.detach().cpu().bool()
        pkt_sent_buf[:, tick, :] = env.last_packet_sent.detach().cpu().bool()
        sent_req_id_buf[:, tick, :] = env.last_sent_request_id.detach().cpu().long()
        sent_clip_buf[:, tick, :] = env.last_sent_clipped.detach().cpu().bool()
        settle_req_id_buf[:, tick, :] = env.last_settled_request_id.detach().cpu().long()
        settle_stat_buf[:, tick, :] = env.last_settled_status.detach().cpu().long()
        settle_clip_buf[:, tick, :] = env.last_settled_clipped.detach().cpu().bool()
        u_buf[:, tick, :] = env.last_adopted_u.detach().cpu().to(torch.float32)
        xv_buf[:, tick, :] = env.last_achieved_xv.detach().cpu().to(torch.float32)

        scores_buf[:, tick, 0] = cost.detach().cpu().to(torch.float32)
        scores_buf[:, tick, 1:] = metrics.detach().cpu().to(torch.float32)

        ev_proc_trip[:, tick] = (env.last_new_process_trip.detach().cpu() > 0.5)
        ev_num_fail[:, tick] = (env.last_new_numeric_fail.detach().cpu() > 0.5)
        ev_any_viol[:, tick] = env.last_any_viol.detach().cpu().bool()
        ev_max_viol[:, tick] = env.last_max_viol.detach().cpu().to(torch.float32)
        ev_dead[:, tick] = env.dead.detach().cpu().bool()

        lb_total[:, tick] = cost.detach().cpu().to(torch.float32)
        lb_raw_op[:, tick] = env.last_raw_op_cost.detach().cpu().to(torch.float32)
        lb_post_ev[:, tick] = env.last_post_event_cost.detach().cpu().to(torch.float32)
        lb_trk[:, tick] = env.last_trk_term.detach().cpu().to(torch.float32)
        lb_zon[:, tick] = env.last_zon_term.detach().cpu().to(torch.float32)
        lb_travel[:, tick] = env.last_travel_pen.detach().cpu().to(torch.float32)
        lb_cmd[:, tick] = env.last_cmd_pen.detach().cpu().to(torch.float32)

        sp_frac[:, tick] = env.last_spec_in_band_frac.detach().cpu().to(torch.float32)
        sp_all[:, tick] = (env.last_spec_all_in_band.detach().cpu() > 0.5)
        rr_frac[:, tick] = env.last_reachable_ref_in_band_frac.detach().cpu().to(torch.float32)
        rr_all[:, tick] = (env.last_reachable_ref_all_in_band.detach().cpu() > 0.5)

    in_flight_final = env.last_in_flight_count.detach().cpu().long()
    if is_wired:
        from hflash.wiring import (
            SETTLE_ADOPTED,
            SETTLE_EXPIRED,
            SETTLE_REJECTED_AUTH,
            SETTLE_REJECTED_EPOCH,
            SETTLE_REJECTED_GROUP,
            SETTLE_REJECTED_NONFINITE,
        )

        # Strictly attribute command clipping via request-ID settlement (NEVER naive same-tick |req - adopt|
        # which falsely flags delayed packets under delay_ticks > 0, #558).
        clipped_mask = settle_clip_buf & (settle_stat_buf == SETTLE_ADOPTED)
        n_pkts_sent = int(pkt_sent_buf.sum().item())
        n_set_adp = int((settle_stat_buf == SETTLE_ADOPTED).sum().item())
        n_set_auth = int((settle_stat_buf == SETTLE_REJECTED_AUTH).sum().item())
        n_set_ep = int((settle_stat_buf == SETTLE_REJECTED_EPOCH).sum().item())
        n_set_exp = int((settle_stat_buf == SETTLE_EXPIRED).sum().item())
        n_set_grp = int((settle_stat_buf == SETTLE_REJECTED_GROUP).sum().item())
        n_set_nf = int((settle_stat_buf == SETTLE_REJECTED_NONFINITE).sum().item())
        n_set_clip = int(clipped_mask.sum().item())
        n_inflight = int(in_flight_final.sum().item())
    else:
        clipped_mask = (adopt_buf - req_buf).abs() > float(clip_tol)
        n_pkts_sent = 0
        n_set_adp = 0
        n_set_auth = 0
        n_set_ep = 0
        n_set_exp = 0
        n_set_grp = 0
        n_set_nf = 0
        n_set_clip = int(clipped_mask.sum().item())
        n_inflight = 0

    j_per_unit = scores_buf[:, :, 0].to(torch.float64).mean(dim=1)
    dead_final = ev_dead[:, -1] if h > 0 else env.dead.detach().cpu().bool()
    summary: dict[str, Any] = dict(
        policy_name=str(policy_name),
        horizon=h,
        n_units=b,
        mean_J=float(j_per_unit.mean().item()),
        J_per_unit=[float(x) for x in j_per_unit.tolist()],
        trip_count=int(dead_final.sum().item()),
        trip_rate=float(dead_final.to(torch.float64).mean().item()),
        live_ticks=int(ev_alive_pre.sum().item()),
        authorized_ticks=int(ev_authorized.sum().item()),
        write_window_ticks=int(ev_writable.sum().item()),
        writable_ticks=int(ev_writable.sum().item()),
        packets_sent=n_pkts_sent,
        settled_adopted=n_set_adp,
        settled_rejected_auth=n_set_auth,
        settled_rejected_epoch=n_set_ep,
        settled_expired=n_set_exp,
        settled_rejected_group=n_set_grp,
        settled_rejected_nonfinite=n_set_nf,
        settled_clipped=n_set_clip,
        in_flight_pending=n_inflight,
        acceptance_ratio=(round(n_set_adp / float(n_pkts_sent), 6) if n_pkts_sent > 0 else None),
        in_spec_frac_mean=float(sp_frac.to(torch.float64).mean().item()),
        in_spec_all_rate=float(sp_all.to(torch.float64).mean().item()),
        mean_requested_l1=float(req_buf.abs().to(torch.float64).mean().item()),
        mean_adopted_l1=float(adopt_buf.abs().to(torch.float64).mean().item()),
        mean_lower_drive_l1=float(lower_drive_buf.abs().to(torch.float64).mean().item()),
        mean_request_adopt_gap=float((req_buf - adopt_buf).abs().to(torch.float64).mean().item()),
        clip_fraction=float(clipped_mask.to(torch.float64).mean().item()),
        upper_adopted_ticks=int((upper_mask_buf & ev_alive_pre[:, :, None]).any(dim=2).sum().item()),
        effective_sp_change_channels=int(((eff_sp_delta_buf.abs() > 1e-6) & ev_alive_pre[:, :, None]).sum().item()),
        lower_layer_drive_moves=int(((lower_drive_buf.abs() > 1e-6) & ev_alive_pre[:, :, None]).any(dim=2).sum().item()),
    )

    return AdoptedCommandReplay(
        schema=ADOPTED_REPLAY_SCHEMA,
        policy_name=str(policy_name),
        problem_fingerprint=problem.problem_sha256,
        schedule_fingerprint=problem.schedule_fingerprint,
        horizon=h,
        handover_tick=w0,
        unit_indices=idx_tup,
        requested_actions=req_buf,
        adopted_commands=adopt_buf,
        adopted_u=u_buf,
        achieved_xv=xv_buf,
        write_authority=auth_buf,
        command_clipped_mask=clipped_mask,
        scores=scores_buf,
        events=dict(
            process_trip=ev_proc_trip,
            numeric_fail=ev_num_fail,
            any_viol=ev_any_viol,
            max_viol=ev_max_viol,
            dead=ev_dead,
            alive_pre=ev_alive_pre,
            cap_active=ev_cap_active,
            fault_active=ev_fault_active,
            authorized=ev_authorized,
            write_window_open=ev_writable.clone(),
            writable=ev_writable,
            packet_sent=pkt_sent_buf.any(dim=2),
        ),
        loss_breakdown=dict(
            total_cost=lb_total,
            raw_op_cost=lb_raw_op,
            post_event_cost=lb_post_ev,
            track_loss=lb_trk,
            zone_loss=lb_zon,
            travel_penalty=lb_travel,
            cmd_penalty=lb_cmd,
        ),
        in_spec=dict(
            spec_in_band_frac=sp_frac,
            spec_all_in_band=sp_all,
            reachable_ref_in_band_frac=rr_frac,
            reachable_ref_all_in_band=rr_all,
        ),
        shadow_coverage=env.shadow_event_coverage(),
        summary=summary,
        upper_adopted_mask=upper_mask_buf,
        effective_sp=eff_sp_buf,
        effective_sp_delta=eff_sp_delta_buf,
        lower_drive_delta=lower_drive_buf,
        inner_pv=inner_pv_buf,
        authorized_mask=auth_mask_buf,
        write_window_mask=win_mask_buf,
        packet_sent_mask=pkt_sent_buf,
        sent_request_id=sent_req_id_buf,
        sent_clipped_mask=sent_clip_buf,
        settled_request_id=settle_req_id_buf,
        settled_status=settle_stat_buf,
        settled_clipped_mask=settle_clip_buf,
        in_flight_count_final=in_flight_final,
    )


@dataclass(frozen=True)
class PolicyComparison:
    """Result of running multiple policies independently on the same `FrozenProblem`."""

    problem_fingerprint: str
    schedule_fingerprint: str
    horizon: int
    unit_indices: tuple[int, ...]
    replays: dict[str, AdoptedCommandReplay]
    summary: dict[str, dict[str, Any]]
    ranking: tuple[str, ...]
    problem_integrity_verified: bool

    def __getitem__(self, key: str) -> Any:
        if key in self.replays:
            return self.replays[key]
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return (key in self.replays) or (isinstance(key, str) and hasattr(self, key))


@torch.no_grad()
def compare_policies_on_problem(
    problem: FrozenProblem,
    policies: Mapping[str, Callable[[Any, int], torch.Tensor]],
    *,
    horizon: Optional[int] = None,
    unit_indices: Optional[Sequence[int]] = None,
    device: Any = None,
    reset_policies: bool = True,
    verify_problem_immutable: bool = True,
) -> PolicyComparison:
    """Evaluate every policy in `policies` independently on deep clones of `problem`'s handover state.

    Guarantees zero cross-contamination between policies, identical exogenous realizations,
    order-independence, and strict immutability of `problem`.
    """
    if not policies:
        raise ValueError("compare_policies_on_problem requires at least one policy")
    eff_horizon = int(problem.plan_steps if horizon is None else horizon)
    idx_tup = _normalize_indices(problem.n_units, unit_indices)

    sched_before, prob_before = problem.compute_live_fingerprints()
    if verify_problem_immutable and (
        sched_before != problem.schedule_fingerprint or prob_before != problem.problem_sha256
    ):
        raise RuntimeError("FrozenProblem failed integrity check BEFORE policy comparison")

    replays: dict[str, AdoptedCommandReplay] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for pname, pfn in policies.items():
        rep = record_adopted_replay(
            problem,
            pfn,
            horizon=eff_horizon,
            unit_indices=idx_tup,
            policy_name=str(pname),
            device=device,
            reset_policy=reset_policies,
        )
        replays[str(pname)] = rep
        summaries[str(pname)] = dict(rep.summary)
        if verify_problem_immutable and not problem.verify_integrity():
            raise RuntimeError(
                f"FrozenProblem was mutated during policy {pname!r} rollout!"
            )

    sched_after, prob_after = problem.compute_live_fingerprints()
    integrity_ok = (
        sched_after == sched_before == problem.schedule_fingerprint
        and prob_after == prob_before == problem.problem_sha256
    )
    if verify_problem_immutable and not integrity_ok:
        raise RuntimeError("FrozenProblem failed integrity check AFTER policy comparison")

    ranking = tuple(
        sorted(
            summaries.keys(),
            key=lambda k: (float(summaries[k]["mean_J"]), k),
        )
    )
    return PolicyComparison(
        problem_fingerprint=problem.problem_sha256,
        schedule_fingerprint=problem.schedule_fingerprint,
        horizon=eff_horizon,
        unit_indices=idx_tup,
        replays=replays,
        summary=summaries,
        ranking=ranking,
        problem_integrity_verified=integrity_ok,
    )


# ---------------------------------------------------------------------------
# Six-Axis Coverage Ledger (`WiringCoverageLedger`)
# ---------------------------------------------------------------------------
def _blank_term_reasons() -> dict[str, int]:
    return {r: 0 for r in TERMINATION_REASONS}


def _blank_rl_term_bucket() -> dict[str, Any]:
    return dict(
        rl_updated_steps=0,
        rl_gradient_weight_l1_nanos=0,
        task_weight_sum_nanos=0,
        termination_reasons=_blank_term_reasons(),
    )


def _blank_channel_bucket() -> dict[str, int]:
    return dict(
        channel_instances=0,
        valid_window_ticks=0,
        packets_sent=0,
        settled_adopted=0,
        settled_rejected=0,
        settled_rejected_auth=0,
        settled_rejected_epoch=0,
        settled_expired=0,
        settled_rejected_group=0,
        settled_rejected_nonfinite=0,
        in_flight_pending=0,
        actual_actuator_travel_nanos=0,
        drive_cmd_travel_nanos=0,
        sp_travel_nanos=0,
    )


class WiringCoverageLedger:
    """Six-axis factual coverage ledger cleanly separating:
      1. `by_execution_endpoint` (`direct_actuator`, `built_in_sp`, `outer_pi_sp`, `mixed`, `unknown`)
      2. `writable_time` (ticks & seconds with active remote write authorization vs total/live ticks)
      3. `effective_updates` (accepted plant interventions & RL gradient updates per endpoint)
      4. `by_fact_layer` (separated per-channel counts for `device_capability`, `upper_write_point`, `inner_loop_impl`)
      5. `per_channel_totals` (keyed by `(device_capability, upper_write_point, inner_loop_impl)` with exact packet/settlement/travel sums)
      6. `rl_and_termination` (per-instance `rl_updated_steps`, `rl_gradient_weight_l1`, `task_weight_sum`, `termination_reasons`)

    Never conflates plant-presence with writable authorization or with RL gradient updates.
    Uses exact integer fixed-point nano-accumulators for continuous totals so split-batch (`1x64` vs
    `2x32` vs `4x16`), reordered, and split-resumed ledgers are bit-identical.
    """

    def __init__(self) -> None:
        self._endpoint_stats: dict[str, dict[str, Any]] = {
            ep: dict(
                instances=0,
                units_alive_at_handover=0,
                units_completed_live=0,
                units_tripped=0,
                wiring_ids=set(),
            )
            for ep in EXECUTION_ENDPOINTS
        }
        self._writable_stats: dict[str, dict[str, Any]] = {
            ep: dict(
                authorized_ticks=0,
                authorized_channel_ticks=0,
                write_window_ticks=0,
                write_window_channel_ticks=0,
                writable_ticks=0,
                live_ticks=0,
                total_ticks=0,
                writable_channel_ticks=0,
                total_channel_ticks=0,
                writable_seconds=0.0,
                live_seconds=0.0,
                total_seconds=0.0,
            )
            for ep in EXECUTION_ENDPOINTS
        }
        self._update_stats: dict[str, dict[str, Any]] = {
            ep: dict(
                packets_sent=0,
                settled_adopted=0,
                settled_rejected_auth=0,
                settled_rejected_epoch=0,
                settled_expired=0,
                settled_rejected_group=0,
                settled_rejected_nonfinite=0,
                settled_clipped=0,
                in_flight_pending=0,
                accepted_interventions=0,
                accepted_intervention_channels=0,
                requested_interventions=0,
                clipped_intervention_ticks=0,
                lower_layer_drive_moves=0,
                lower_drive_move_ticks=0,
                lower_drive_move_channels=0,
                rl_gradient_updates=0,
                rl_gradient_update_steps=0,
                rl_update_observations=0,
            )
            for ep in EXECUTION_ENDPOINTS
        }
        self._fact_layer_counts: dict[str, dict[str, int]] = {
            "device_capability": {},
            "upper_write_point": {},
            "inner_loop_impl": {},
        }
        self._per_channel_totals: dict[tuple[str, str, str], dict[str, int]] = {}
        self._rl_term_global: dict[str, Any] = _blank_rl_term_bucket()
        self._rl_term_by_ep: dict[str, dict[str, Any]] = {
            ep: _blank_rl_term_bucket() for ep in EXECUTION_ENDPOINTS
        }

    def _accum_channel_fact(
        self,
        *,
        device_capability: str,
        upper_write_point: str,
        inner_loop_impl: str,
        valid_window_ticks: int = 0,
        packets_sent: int = 0,
        settled_adopted: int = 0,
        settled_rejected_auth: int = 0,
        settled_rejected_epoch: int = 0,
        settled_expired: int = 0,
        settled_rejected_group: int = 0,
        settled_rejected_nonfinite: int = 0,
        in_flight_pending: int = 0,
        actual_actuator_travel: float = 0.0,
        drive_cmd_travel: float = 0.0,
        sp_travel: float = 0.0,
    ) -> None:
        dc = str(device_capability or "unknown")
        uwp = str(upper_write_point or "unknown")
        ili = str(inner_loop_impl or "none")
        self._fact_layer_counts["device_capability"][dc] = (
            self._fact_layer_counts["device_capability"].get(dc, 0) + 1
        )
        self._fact_layer_counts["upper_write_point"][uwp] = (
            self._fact_layer_counts["upper_write_point"].get(uwp, 0) + 1
        )
        self._fact_layer_counts["inner_loop_impl"][ili] = (
            self._fact_layer_counts["inner_loop_impl"].get(ili, 0) + 1
        )
        key = (dc, uwp, ili)
        bkt = self._per_channel_totals.get(key)
        if bkt is None:
            bkt = _blank_channel_bucket()
            self._per_channel_totals[key] = bkt
        ra = int(settled_rejected_auth)
        re = int(settled_rejected_epoch)
        rx = int(settled_expired)
        rg = int(settled_rejected_group)
        rn = int(settled_rejected_nonfinite)
        bkt["channel_instances"] += 1
        bkt["valid_window_ticks"] += int(valid_window_ticks)
        bkt["packets_sent"] += int(packets_sent)
        bkt["settled_adopted"] += int(settled_adopted)
        bkt["settled_rejected_auth"] += ra
        bkt["settled_rejected_epoch"] += re
        bkt["settled_expired"] += rx
        bkt["settled_rejected_group"] += rg
        bkt["settled_rejected_nonfinite"] += rn
        bkt["settled_rejected"] += ra + re + rx + rg + rn
        bkt["in_flight_pending"] += int(in_flight_pending)
        bkt["actual_actuator_travel_nanos"] += _to_nanos(actual_actuator_travel)
        bkt["drive_cmd_travel_nanos"] += _to_nanos(drive_cmd_travel)
        bkt["sp_travel_nanos"] += _to_nanos(sp_travel)

    def _accum_rl_and_termination(
        self,
        *,
        endpoint: str,
        rl_updated_steps: int,
        rl_gradient_weight_l1: float,
        task_weight: float,
        termination_reason: str,
    ) -> None:
        ep = normalize_execution_endpoint(endpoint)
        reason = termination_reason if termination_reason in TERMINATION_REASONS else "completed_live"
        us = max(0, int(rl_updated_steps))
        l1_n = _to_nanos(max(0.0, float(rl_gradient_weight_l1)))
        tw_n = _to_nanos(max(0.0, float(task_weight)))
        for dst in (self._rl_term_global, self._rl_term_by_ep[ep]):
            dst["rl_updated_steps"] += us
            dst["rl_gradient_weight_l1_nanos"] += l1_n
            dst["task_weight_sum_nanos"] += tw_n
            dst["termination_reasons"][reason] += 1

    def record_step_batch(
        self,
        *,
        execution_endpoints: Sequence[str],
        writable_ticks: Sequence[int],
        total_ticks: Sequence[int],
        accepted_interventions: Sequence[int],
        authorized_ticks: Optional[Sequence[int]] = None,
        authorized_channel_ticks: Optional[Sequence[int]] = None,
        write_window_ticks: Optional[Sequence[int]] = None,
        write_window_channel_ticks: Optional[Sequence[int]] = None,
        live_ticks: Optional[Sequence[int]] = None,
        writable_channel_ticks: Optional[Sequence[int]] = None,
        total_channel_ticks: Optional[Sequence[int]] = None,
        packets_sent: Optional[Sequence[int]] = None,
        settled_adopted: Optional[Sequence[int]] = None,
        settled_rejected_auth: Optional[Sequence[int]] = None,
        settled_rejected_epoch: Optional[Sequence[int]] = None,
        settled_expired: Optional[Sequence[int]] = None,
        settled_rejected_group: Optional[Sequence[int]] = None,
        settled_rejected_nonfinite: Optional[Sequence[int]] = None,
        settled_clipped: Optional[Sequence[int]] = None,
        in_flight_pending: Optional[Sequence[int]] = None,
        accepted_intervention_channels: Optional[Sequence[int]] = None,
        requested_interventions: Optional[Sequence[int]] = None,
        clipped_intervention_ticks: Optional[Sequence[int]] = None,
        lower_layer_drive_moves: Optional[Sequence[int]] = None,
        lower_drive_move_ticks: Optional[Sequence[int]] = None,
        lower_drive_move_channels: Optional[Sequence[int]] = None,
        rl_updated_mask: Optional[Union[torch.Tensor, Sequence[bool]]] = None,
        rl_gradient_steps: int = 0,
        wiring_ids: Optional[Sequence[str]] = None,
        tripped_mask: Optional[Union[torch.Tensor, Sequence[bool]]] = None,
        alive_at_handover: Optional[Union[torch.Tensor, Sequence[bool]]] = None,
        dt: Optional[Union[torch.Tensor, Sequence[float]]] = None,
    ) -> None:
        """Record a batch of unit-level observations into all three orthogonal ledger axes."""
        n = len(execution_endpoints)
        if len(writable_ticks) != n or len(total_ticks) != n or len(accepted_interventions) != n:
            raise ValueError(
                f"Length mismatch: endpoints={n}, writable_ticks={len(writable_ticks)}, "
                f"total_ticks={len(total_ticks)}, accepted_interventions={len(accepted_interventions)}"
            )
        if live_ticks is not None and len(live_ticks) != n:
            raise ValueError(f"live_ticks length {len(live_ticks)} != {n}")

        def _as_bool_list(x: Optional[Union[torch.Tensor, Sequence[bool]]]) -> Optional[list[bool]]:
            if x is None:
                return None
            vals = x.detach().cpu().reshape(-1).bool().tolist() if isinstance(x, torch.Tensor) else [bool(v) for v in x]
            if len(vals) != n:
                raise ValueError(f"Boolean mask length {len(vals)} != {n}")
            return vals

        upd_list = _as_bool_list(rl_updated_mask)
        trip_list = _as_bool_list(tripped_mask)
        alive0_list = _as_bool_list(alive_at_handover)
        dt_list: Optional[list[float]] = None
        if dt is not None:
            dt_list = (
                [float(v) for v in dt.detach().cpu().reshape(-1).tolist()]
                if isinstance(dt, torch.Tensor)
                else [float(v) for v in dt]
            )
            if len(dt_list) != n:
                raise ValueError(f"dt length {len(dt_list)} != {n}")

        touched_upd_endpoints: set[str] = set()
        for i in range(n):
            ep = normalize_execution_endpoint(execution_endpoints[i])
            wt = int(writable_ticks[i])
            tt = int(total_ticks[i])
            lt = int(live_ticks[i]) if live_ticks is not None else max(wt, 0)
            ai = int(accepted_interventions[i])
            if wt < 0 or tt < 0 or lt < 0 or ai < 0:
                raise ValueError(f"Negative tick/intervention count at unit {i}")
            if wt > tt:
                raise ValueError(f"writable_ticks={wt} cannot exceed total_ticks={tt} at unit {i}")

            es = self._endpoint_stats[ep]
            es["instances"] += 1
            a0 = True if alive0_list is None else bool(alive0_list[i])
            tr = False if trip_list is None else bool(trip_list[i])
            if a0:
                es["units_alive_at_handover"] += 1
            if tr:
                es["units_tripped"] += 1
            else:
                es["units_completed_live"] += 1
            if wiring_ids is not None:
                es["wiring_ids"].add(str(wiring_ids[i]))

            ws = self._writable_stats[ep]
            wwt = int(write_window_ticks[i]) if write_window_ticks is not None else wt
            aut = int(authorized_ticks[i]) if authorized_ticks is not None else max(wt, wwt)
            wch = int(writable_channel_ticks[i]) if writable_channel_ticks is not None else wt
            wwch = int(write_window_channel_ticks[i]) if write_window_channel_ticks is not None else wch
            auch = int(authorized_channel_ticks[i]) if authorized_channel_ticks is not None else max(wch, wwch)
            ws["authorized_ticks"] += aut
            ws["authorized_channel_ticks"] += auch
            ws["write_window_ticks"] += wwt
            ws["write_window_channel_ticks"] += wwch
            ws["writable_ticks"] += wt
            ws["live_ticks"] += lt
            ws["total_ticks"] += tt
            ws["writable_channel_ticks"] += wch
            ws["total_channel_ticks"] += int(total_channel_ticks[i]) if total_channel_ticks is not None else tt
            dt_i = 1.0 if dt_list is None else float(dt_list[i])
            ws["writable_seconds"] += float(wt) * dt_i
            ws["live_seconds"] += float(lt) * dt_i
            ws["total_seconds"] += float(tt) * dt_i

            us = self._update_stats[ep]
            us["packets_sent"] += int(packets_sent[i]) if packets_sent is not None else 0
            us["settled_adopted"] += int(settled_adopted[i]) if settled_adopted is not None else 0
            us["settled_rejected_auth"] += int(settled_rejected_auth[i]) if settled_rejected_auth is not None else 0
            us["settled_rejected_epoch"] += int(settled_rejected_epoch[i]) if settled_rejected_epoch is not None else 0
            us["settled_expired"] += int(settled_expired[i]) if settled_expired is not None else 0
            us["settled_rejected_group"] += int(settled_rejected_group[i]) if settled_rejected_group is not None else 0
            us["settled_rejected_nonfinite"] += (
                int(settled_rejected_nonfinite[i]) if settled_rejected_nonfinite is not None else 0
            )
            us["settled_clipped"] += int(settled_clipped[i]) if settled_clipped is not None else 0
            us["in_flight_pending"] += int(in_flight_pending[i]) if in_flight_pending is not None else 0
            us["accepted_interventions"] += ai
            us["accepted_intervention_channels"] += (
                int(accepted_intervention_channels[i]) if accepted_intervention_channels is not None else ai
            )
            us["requested_interventions"] += (
                int(requested_interventions[i]) if requested_interventions is not None else ai
            )
            us["clipped_intervention_ticks"] += (
                int(clipped_intervention_ticks[i]) if clipped_intervention_ticks is not None else 0
            )
            ldm_i = (
                int(lower_layer_drive_moves[i])
                if lower_layer_drive_moves is not None
                else (int(lower_drive_move_ticks[i]) if lower_drive_move_ticks is not None else 0)
            )
            ldm_ch_i = (
                int(lower_drive_move_channels[i])
                if lower_drive_move_channels is not None
                else ldm_i
            )
            if ldm_i < 0 or ldm_ch_i < 0:
                raise ValueError(f"Negative lower_layer_drive_moves count at unit {i}")
            us["lower_layer_drive_moves"] += ldm_i
            us["lower_drive_move_ticks"] += ldm_i
            us["lower_drive_move_channels"] += ldm_ch_i
            if upd_list is not None:
                us["rl_update_observations"] += 1
                if upd_list[i]:
                    us["rl_gradient_updates"] += 1
                    touched_upd_endpoints.add(ep)

        if int(rl_gradient_steps) > 0:
            for ep in touched_upd_endpoints:
                self._update_stats[ep]["rl_gradient_update_steps"] += int(rl_gradient_steps)

    def record_replay(
        self,
        replay: AdoptedCommandReplay,
        problem: FrozenProblem,
        *,
        rl_updated_mask: Optional[Union[torch.Tensor, Sequence[bool]]] = None,
        rl_gradient_steps: int = 0,
        intervention_tol: float = 1e-6,
    ) -> None:
        """Record an `AdoptedCommandReplay` directly against its source `FrozenProblem`."""
        idxs = replay.unit_indices
        eps = [problem.execution_endpoints[i] for i in idxs]
        wids = [problem.wiring_id[i] for i in idxs]
        dt_vals = [float(problem.handover_dt[i].item()) for i in idxs]
        alive0 = [not bool(problem.handover_pre_dead_mask[i].item()) for i in idxs]

        b, h, m = replay.adopted_commands.shape
        if len(idxs) != b:
            raise ValueError(f"replay batch size {b} != len(unit_indices) {len(idxs)}")

        alive_pre = replay.events["alive_pre"]        # (B, H) bool
        writable_u = replay.events["writable"]        # (B, H) bool (write window open & remote auth)
        authorized_u = replay.events.get("authorized", writable_u)  # (B, H) bool (remote auth)
        dead_final = replay.events["dead"][:, -1] if h > 0 else torch.zeros(b, dtype=torch.bool)
        auth_ch = replay.authorized_mask & alive_pre[:, :, None]  # (B, H, M)
        win_ch = replay.write_window_mask & alive_pre[:, :, None]  # (B, H, M)

        # Count active MV channel ticks using problem's frozen mvm mask per unit.
        mvm_sub = problem.batch.c["mvm"][list(idxs)].detach().cpu() > 0.5  # (B, M)
        tot_ch_per_unit = [int(mvm_sub[i].sum().item()) * h for i in range(b)]

        tol = float(intervention_tol)
        req_nz_ch = (replay.requested_actions.abs() > tol) & alive_pre[:, :, None]  # (B, H, M)
        adp_nz_ch = (
            (replay.adopted_commands.abs() > tol)
            & replay.upper_adopted_mask
            & alive_pre[:, :, None]
        )  # (B, H, M)
        # When a channel has zero cross-tick delivery delay (`delay_ticks == 0`), an accepted
        # upper-layer intervention on tick `t` can only occur on a tick where a nonzero command was
        # requested (`accepted_interventions <= requested_interventions`, `acceptance_ratio <= 1.0`).
        wspec = getattr(problem.batch, "wiring_spec", None)
        if wspec is not None and hasattr(wspec, "delay_ticks"):
            delay_canon = wspec.delay_ticks[list(idxs)].detach().cpu() > 0  # (B, M)
            mv_perm = problem.batch.mv_perm
            if mv_perm is not None:
                mp_cpu = mv_perm.detach().cpu().long()
                if mp_cpu.ndim == 1:
                    has_delay_ch = delay_canon.index_select(-1, mp_cpu)
                else:
                    has_delay_ch = torch.gather(delay_canon, -1, mp_cpu[list(idxs)])
            else:
                has_delay_ch = delay_canon
        else:
            has_delay_ch = torch.zeros((b, m), dtype=torch.bool)
        adp_nz_ch = torch.where(has_delay_ch[:, None, :], adp_nz_ch, adp_nz_ch & req_nz_ch)

        adp_nz_tick = adp_nz_ch.any(dim=2)                                    # (B, H)
        req_nz_tick = req_nz_ch.any(dim=2)                                    # (B, H)
        clip_tick = (replay.command_clipped_mask & alive_pre[:, :, None]).any(dim=2)  # (B, H)
        # Track lower-layer physical actuator/drive moves strictly separately from upper-layer interventions.
        lower_nz_ch = (replay.lower_drive_delta.abs() > tol) & alive_pre[:, :, None]  # (B, H, M)
        lower_nz_tick = lower_nz_ch.any(dim=2)                                        # (B, H)

        if wspec is not None:
            from hflash.wiring import (
                SETTLE_ADOPTED,
                SETTLE_EXPIRED,
                SETTLE_REJECTED_AUTH,
                SETTLE_REJECTED_EPOCH,
                SETTLE_REJECTED_GROUP,
                SETTLE_REJECTED_NONFINITE,
            )

            pkt_ch = replay.packet_sent_mask & alive_pre[:, :, None]
            st_buf = replay.settled_status
            set_adp_ch = (st_buf == SETTLE_ADOPTED) & alive_pre[:, :, None]
            set_auth_ch = (st_buf == SETTLE_REJECTED_AUTH) & alive_pre[:, :, None]
            set_ep_ch = (st_buf == SETTLE_REJECTED_EPOCH) & alive_pre[:, :, None]
            set_exp_ch = (st_buf == SETTLE_EXPIRED) & alive_pre[:, :, None]
            set_grp_ch = (st_buf == SETTLE_REJECTED_GROUP) & alive_pre[:, :, None]
            set_nf_ch = (st_buf == SETTLE_REJECTED_NONFINITE) & alive_pre[:, :, None]
            set_clip_ch = replay.settled_clipped_mask & set_adp_ch
            pkts_per_u = [int(pkt_ch[i].sum().item()) for i in range(b)]
            set_adp_u = [int(set_adp_ch[i].sum().item()) for i in range(b)]
            set_auth_u = [int(set_auth_ch[i].sum().item()) for i in range(b)]
            set_ep_u = [int(set_ep_ch[i].sum().item()) for i in range(b)]
            set_exp_u = [int(set_exp_ch[i].sum().item()) for i in range(b)]
            set_grp_u = [int(set_grp_ch[i].sum().item()) for i in range(b)]
            set_nf_u = [int(set_nf_ch[i].sum().item()) for i in range(b)]
            set_clip_u = [int(set_clip_ch[i].sum().item()) for i in range(b)]
            inflight_u = [int(replay.in_flight_count_final[i].sum().item()) for i in range(b)]
        else:
            pkts_per_u = [0] * b
            set_adp_u = [0] * b
            set_auth_u = [0] * b
            set_ep_u = [0] * b
            set_exp_u = [0] * b
            set_grp_u = [0] * b
            set_nf_u = [0] * b
            set_clip_u = [int((replay.command_clipped_mask[i] & alive_pre[i, :, None]).sum().item()) for i in range(b)]
            inflight_u = [0] * b

        self.record_step_batch(
            execution_endpoints=eps,
            authorized_ticks=[int(authorized_u[i].sum().item()) for i in range(b)],
            authorized_channel_ticks=[int(auth_ch[i].sum().item()) for i in range(b)],
            write_window_ticks=[int(writable_u[i].sum().item()) for i in range(b)],
            write_window_channel_ticks=[int(win_ch[i].sum().item()) for i in range(b)],
            writable_ticks=[int(writable_u[i].sum().item()) for i in range(b)],
            live_ticks=[int(alive_pre[i].sum().item()) for i in range(b)],
            total_ticks=[h] * b,
            writable_channel_ticks=[int(win_ch[i].sum().item()) for i in range(b)],
            total_channel_ticks=tot_ch_per_unit,
            packets_sent=pkts_per_u,
            settled_adopted=set_adp_u,
            settled_rejected_auth=set_auth_u,
            settled_rejected_epoch=set_ep_u,
            settled_expired=set_exp_u,
            settled_rejected_group=set_grp_u,
            settled_rejected_nonfinite=set_nf_u,
            settled_clipped=set_clip_u,
            in_flight_pending=inflight_u,
            accepted_interventions=[int(adp_nz_tick[i].sum().item()) for i in range(b)],
            accepted_intervention_channels=[int(adp_nz_ch[i].sum().item()) for i in range(b)],
            requested_interventions=[int(req_nz_tick[i].sum().item()) for i in range(b)],
            clipped_intervention_ticks=[int(clip_tick[i].sum().item()) for i in range(b)],
            lower_layer_drive_moves=[int(lower_nz_tick[i].sum().item()) for i in range(b)],
            lower_drive_move_ticks=[int(lower_nz_tick[i].sum().item()) for i in range(b)],
            lower_drive_move_channels=[int(lower_nz_ch[i].sum().item()) for i in range(b)],
            rl_updated_mask=rl_updated_mask,
            rl_gradient_steps=rl_gradient_steps,
            wiring_ids=wids,
            tripped_mask=dead_final,
            alive_at_handover=alive0,
            dt=dt_vals,
        )

        # Axes 4, 5, 6 from replay + problem (mapping public permuted MV indices back to canonical slots).
        mv_perm = getattr(problem.batch, "mv_perm", None)
        mp_cpu = mv_perm.detach().cpu().long() if isinstance(mv_perm, torch.Tensor) else None
        has_3l = (
            len(problem.unit_device_capabilities) == problem.n_units
            and len(problem.unit_upper_write_points) == problem.n_units
            and len(problem.unit_inner_loop_impls) == problem.n_units
        )
        ev_pt_r = replay.events.get("process_trip")
        ev_nf_r = replay.events.get("numeric_fail")
        init_xv_all = problem.handover_state.xv.detach().cpu().to(torch.float64)
        init_u_all = problem.handover_state.u.detach().cpu().to(torch.float64)
        for i in range(b):
            u_orig = int(idxs[i])
            if not alive0[i]:
                term_r = "pre_dead"
            elif isinstance(ev_nf_r, torch.Tensor) and bool(ev_nf_r[i].any().item()):
                term_r = "numeric_fail"
            elif (isinstance(ev_pt_r, torch.Tensor) and bool(ev_pt_r[i].any().item())) or bool(dead_final[i].item()):
                term_r = "process_trip"
            else:
                term_r = "completed_live"
            tw_i = (
                float(problem.unit_task_weights[u_orig].detach().cpu().item())
                if problem.unit_task_weights is not None
                else 1.0
            )
            self._accum_rl_and_termination(
                endpoint=eps[i],
                rl_updated_steps=0,
                rl_gradient_weight_l1=0.0,
                task_weight=tw_i,
                termination_reason=term_r,
            )
            if not has_3l:
                continue
            for pub_j in range(m):
                if mp_cpu is not None:
                    canon_j = int(mp_cpu[pub_j].item()) if mp_cpu.ndim == 1 else int(mp_cpu[u_orig, pub_j].item())
                else:
                    canon_j = pub_j
                if canon_j < 0 or canon_j >= problem.nmv or not bool(mvm_sub[i, canon_j].item()):
                    continue
                dc_j = problem.unit_device_capabilities[u_orig][canon_j]
                uwp_j = problem.unit_upper_write_points[u_orig][canon_j]
                ili_j = problem.unit_inner_loop_impls[u_orig][canon_j]
                if h > 0:
                    xv_seq = torch.cat(
                        (init_xv_all[u_orig, canon_j : canon_j + 1], replay.achieved_xv[i, :, pub_j].to(torch.float64))
                    )
                    u_seq = torch.cat(
                        (init_u_all[u_orig, canon_j : canon_j + 1], replay.adopted_u[i, :, pub_j].to(torch.float64))
                    )
                    act_trav_j = float((xv_seq[1:] - xv_seq[:-1]).abs().sum().item())
                    drv_trav_j = float((u_seq[1:] - u_seq[:-1]).abs().sum().item())
                    sp_trav_j = float(replay.effective_sp_delta[i, :, pub_j].to(torch.float64).abs().sum().item())
                else:
                    act_trav_j = drv_trav_j = sp_trav_j = 0.0
                if wspec is not None:
                    pkt_j = int(pkt_ch[i, :, pub_j].sum().item())
                    sa_j = int(set_adp_ch[i, :, pub_j].sum().item())
                    sra_j = int(set_auth_ch[i, :, pub_j].sum().item())
                    sre_j = int(set_ep_ch[i, :, pub_j].sum().item())
                    srexp_j = int(set_exp_ch[i, :, pub_j].sum().item())
                    srg_j = int(set_grp_ch[i, :, pub_j].sum().item())
                    srnf_j = int(set_nf_ch[i, :, pub_j].sum().item())
                    inf_j = int(replay.in_flight_count_final[i, pub_j].item())
                else:
                    pkt_j = sa_j = sra_j = sre_j = srexp_j = srg_j = srnf_j = inf_j = 0
                self._accum_channel_fact(
                    device_capability=dc_j,
                    upper_write_point=uwp_j,
                    inner_loop_impl=ili_j,
                    valid_window_ticks=int(win_ch[i, :, pub_j].sum().item()),
                    packets_sent=pkt_j,
                    settled_adopted=sa_j,
                    settled_rejected_auth=sra_j,
                    settled_rejected_epoch=sre_j,
                    settled_expired=srexp_j,
                    settled_rejected_group=srg_j,
                    settled_rejected_nonfinite=srnf_j,
                    in_flight_pending=inf_j,
                    actual_actuator_travel=act_trav_j,
                    drive_cmd_travel=drv_trav_j,
                    sp_travel=sp_trav_j,
                )

    def record_training_step(
        self,
        env: Any,
        ep: Mapping[str, Any],
        *,
        optimizer_step_applied: bool,
        adv_rms: float = 0.0,
        grad_norm: float = 0.0,
        rl_gradient_steps: Optional[int] = None,
        intervention_tol: float = 1e-6,
    ) -> torch.Tensor:
        """Record one live RL training step into all 6 ledger axes from `env` + `ep` (#558).

        Performs ONE end-of-episode factual extraction on `env` (never per-tick sync), derives RL
        participation strictly from rollout + optimizer facts (`derive_rl_participation_mask`), and
        populates Axes 1-6 additively so split-batch (`1x64` vs `2x32` vs `4x16`) and split-resume
        ledgers match bit-for-bit.
        """
        base_env = getattr(env, "_env", env)
        rl_mask_traj = derive_rl_participation_mask(
            ep,
            optimizer_step_applied=bool(optimizer_step_applied),
            adv_rms=float(adv_rms),
            grad_norm=float(grad_norm),
            per_unit=False,
        )
        ok_cpu = ep["ok"].detach().cpu().to(torch.float32)
        ng = int(ok_cpu.shape[0])
        t_len = int(ok_cpu.shape[1])
        m_dim = int(ok_cpu.shape[2]) if ok_cpu.ndim >= 3 else int(getattr(base_env, "m", 1))
        ok_pos = (
            (torch.isfinite(ok_cpu) & (ok_cpu > 0.5))
            if ok_cpu.ndim >= 3
            else (torch.isfinite(ok_cpu) & (ok_cpu > 0.5)).unsqueeze(-1).expand(ng, t_len, m_dim)
        )

        scores = ep.get("scores")
        if isinstance(scores, torch.Tensor) and scores.ndim == 3 and int(scores.shape[0]) == ng and int(scores.shape[2]) >= 5:
            sc_cpu = scores.detach().cpu()
            live_t = torch.isfinite(sc_cpu[:, :, 4]) & (sc_cpu[:, :, 4] > 0.5)
            tripped_t = (sc_cpu[:, :, 3] > 0.5).any(dim=1)
        else:
            live_t = torch.ones((ng, t_len), dtype=torch.bool)
            tripped_t = torch.zeros((ng,), dtype=torch.bool)

        writable_ch = ok_pos & live_t[:, :, None]
        writable_tick = writable_ch.any(dim=-1)

        tol = float(intervention_tol)
        cmd_t = ep.get("cmd")
        mu_t = ep.get("mu")
        if isinstance(cmd_t, torch.Tensor) and tuple(cmd_t.shape) == (ng, t_len, m_dim):
            adp_nz_ch = (cmd_t.detach().cpu().to(torch.float32).abs() > tol) & writable_ch
        else:
            adp_nz_ch = torch.zeros((ng, t_len, m_dim), dtype=torch.bool)
        if isinstance(mu_t, torch.Tensor) and tuple(mu_t.shape) == (ng, t_len, m_dim):
            req_nz_ch = ((mu_t.detach().cpu().to(torch.float32).abs() > tol) | adp_nz_ch) & live_t[:, :, None]
        else:
            req_nz_ch = adp_nz_ch
        adp_nz_tick = adp_nz_ch.any(dim=-1)
        req_nz_tick = req_nz_ch.any(dim=-1)

        upd_steps_raw = ep.get("_last_updated_steps_per_traj")
        upd_l1_raw = ep.get("_last_update_l1_per_traj")
        if bool(optimizer_step_applied) and isinstance(upd_steps_raw, torch.Tensor) and int(upd_steps_raw.numel()) == ng:
            upd_steps_list = [int(x) for x in upd_steps_raw.detach().cpu().reshape(-1).tolist()]
        else:
            upd_steps_list = [0] * ng
        if bool(optimizer_step_applied) and isinstance(upd_l1_raw, torch.Tensor) and int(upd_l1_raw.numel()) == ng:
            upd_l1_list = [float(x) for x in upd_l1_raw.detach().cpu().reshape(-1).tolist()]
        else:
            upd_l1_list = [0.0] * ng

        if rl_gradient_steps is None:
            eff_rl_steps = 1 if (bool(optimizer_step_applied) and bool(rl_mask_traj.any().item())) else 0
        else:
            eff_rl_steps = int(rl_gradient_steps)

        if hasattr(base_env, "extract_wiring_factual_summary") and callable(base_env.extract_wiring_factual_summary):
            fact = base_env.extract_wiring_factual_summary(ep=ep)
            eps_list = list(fact["unit_execution_endpoints"])
            wids_list = list(fact["unit_wiring_ids"])
            dt_list = list(fact["dt"])
            tw_list = list(fact["unit_task_weights"])
            term_list = list(fact["termination_reasons"])
            per_traj_ch = fact["per_trajectory_channels"]

            alive0_list = [r != "pre_dead" for r in term_list]
            trip_list = [r in ("process_trip", "numeric_fail", "pre_dead") for r in term_list]
            pkts_u = [sum(int(c["packets_sent"]) for c in chs) for chs in per_traj_ch]
            sa_u = [sum(int(c["settled_adopted"]) for c in chs) for chs in per_traj_ch]
            sra_u = [sum(int(c["settled_rejected_auth"]) for c in chs) for chs in per_traj_ch]
            sre_u = [sum(int(c["settled_rejected_epoch"]) for c in chs) for chs in per_traj_ch]
            srexp_u = [sum(int(c["settled_expired"]) for c in chs) for chs in per_traj_ch]
            srg_u = [sum(int(c["settled_rejected_group"]) for c in chs) for chs in per_traj_ch]
            srnf_u = [sum(int(c["settled_rejected_nonfinite"]) for c in chs) for chs in per_traj_ch]
            inf_u = [sum(int(c["in_flight_pending"]) for c in chs) for chs in per_traj_ch]
            tot_ch_u = [len(chs) * t_len for chs in per_traj_ch]
            wch_u = [
                sum(int(c["valid_window_ticks"]) for c in chs) if fact["wired"] else int(writable_ch[i].sum().item())
                for i, chs in enumerate(per_traj_ch)
            ]

            self.record_step_batch(
                execution_endpoints=eps_list,
                writable_ticks=[int(writable_tick[i].sum().item()) for i in range(ng)],
                live_ticks=[int(live_t[i].sum().item()) for i in range(ng)],
                total_ticks=[t_len] * ng,
                writable_channel_ticks=wch_u,
                total_channel_ticks=tot_ch_u,
                packets_sent=pkts_u,
                settled_adopted=sa_u,
                settled_rejected_auth=sra_u,
                settled_rejected_epoch=sre_u,
                settled_expired=srexp_u,
                settled_rejected_group=srg_u,
                settled_rejected_nonfinite=srnf_u,
                in_flight_pending=inf_u,
                accepted_interventions=[int(adp_nz_tick[i].sum().item()) for i in range(ng)],
                accepted_intervention_channels=[int(adp_nz_ch[i].sum().item()) for i in range(ng)],
                requested_interventions=[int(req_nz_tick[i].sum().item()) for i in range(ng)],
                rl_updated_mask=rl_mask_traj,
                rl_gradient_steps=eff_rl_steps,
                wiring_ids=wids_list,
                tripped_mask=trip_list,
                alive_at_handover=alive0_list,
                dt=dt_list,
            )
            for i in range(ng):
                for ch in per_traj_ch[i]:
                    self._accum_channel_fact(
                        device_capability=ch["device_capability"],
                        upper_write_point=ch["upper_write_point"],
                        inner_loop_impl=ch["inner_loop_impl"],
                        valid_window_ticks=int(ch["valid_window_ticks"]),
                        packets_sent=int(ch["packets_sent"]),
                        settled_adopted=int(ch["settled_adopted"]),
                        settled_rejected_auth=int(ch["settled_rejected_auth"]),
                        settled_rejected_epoch=int(ch["settled_rejected_epoch"]),
                        settled_expired=int(ch["settled_expired"]),
                        settled_rejected_group=int(ch["settled_rejected_group"]),
                        settled_rejected_nonfinite=int(ch["settled_rejected_nonfinite"]),
                        in_flight_pending=int(ch["in_flight_pending"]),
                        actual_actuator_travel=float(ch["actual_actuator_travel"]),
                        drive_cmd_travel=float(ch["drive_cmd_travel"]),
                        sp_travel=float(ch["sp_travel"]),
                    )
                self._accum_rl_and_termination(
                    endpoint=eps_list[i],
                    rl_updated_steps=upd_steps_list[i] if bool(rl_mask_traj[i].item()) else 0,
                    rl_gradient_weight_l1=upd_l1_list[i] if bool(rl_mask_traj[i].item()) else 0.0,
                    task_weight=tw_list[i],
                    termination_reason=term_list[i],
                )
            return rl_mask_traj

        # Fallback for non-Hflash legacy arenas (Field / PhysicalField / legacy compositional nets).
        sl_raw = ep.get("started_live")
        alive0_fb = (
            [bool(x) for x in sl_raw.detach().cpu().reshape(-1).tolist()]
            if isinstance(sl_raw, torch.Tensor) and int(sl_raw.numel()) == ng
            else [True] * ng
        )
        ev_t = ep.get("events")
        pt_fb = (
            (ev_t[:, :, 0].detach().cpu() > 0.5).any(dim=1).tolist()
            if isinstance(ev_t, torch.Tensor) and int(ev_t.shape[0]) == ng and ev_t.ndim == 3
            else [False] * ng
        )
        nf_fb = (
            (ev_t[:, :, 1].detach().cpu() > 0.5).any(dim=1).tolist()
            if isinstance(ev_t, torch.Tensor) and int(ev_t.shape[0]) == ng and ev_t.ndim == 3 and int(ev_t.shape[2]) >= 2
            else [False] * ng
        )
        dt_raw = ep.get("dt")
        dt_fb = (
            [float(x) for x in dt_raw.detach().cpu().reshape(-1).tolist()]
            if isinstance(dt_raw, torch.Tensor) and int(dt_raw.numel()) == ng
            else [1.0] * ng
        )
        tw_raw = ep.get("unit_task_weights")
        tw_fb = (
            [float(x) for x in tw_raw.detach().cpu().reshape(-1).tolist()]
            if isinstance(tw_raw, torch.Tensor) and int(tw_raw.numel()) == ng
            else [1.0] * ng
        )
        eps_fb = ["unknown"] * ng
        self.record_step_batch(
            execution_endpoints=eps_fb,
            writable_ticks=[int(writable_tick[i].sum().item()) for i in range(ng)],
            live_ticks=[int(live_t[i].sum().item()) for i in range(ng)],
            total_ticks=[t_len] * ng,
            writable_channel_ticks=[int(writable_ch[i].sum().item()) for i in range(ng)],
            total_channel_ticks=[m_dim * t_len] * ng,
            accepted_interventions=[int(adp_nz_tick[i].sum().item()) for i in range(ng)],
            accepted_intervention_channels=[int(adp_nz_ch[i].sum().item()) for i in range(ng)],
            requested_interventions=[int(req_nz_tick[i].sum().item()) for i in range(ng)],
            rl_updated_mask=rl_mask_traj,
            rl_gradient_steps=eff_rl_steps,
            tripped_mask=tripped_t,
            alive_at_handover=alive0_fb,
            dt=dt_fb,
        )
        for i in range(ng):
            if not alive0_fb[i]:
                tr_s = "pre_dead"
            elif nf_fb[i]:
                tr_s = "numeric_fail"
            elif pt_fb[i] or bool(tripped_t[i].item()):
                tr_s = "process_trip"
            else:
                tr_s = "completed_live"
            self._accum_rl_and_termination(
                endpoint="unknown",
                rl_updated_steps=upd_steps_list[i] if bool(rl_mask_traj[i].item()) else 0,
                rl_gradient_weight_l1=upd_l1_list[i] if bool(rl_mask_traj[i].item()) else 0.0,
                task_weight=tw_fb[i],
                termination_reason=tr_s,
            )
        return rl_mask_traj

    def merge(self, other: "WiringCoverageLedger") -> "WiringCoverageLedger":
        """Combine `other` into a new `WiringCoverageLedger` (additive across all six axes)."""
        out = WiringCoverageLedger()
        for src in (self, other):
            for ep in EXECUTION_ENDPOINTS:
                for k in ("instances", "units_alive_at_handover", "units_completed_live", "units_tripped"):
                    out._endpoint_stats[ep][k] += int(src._endpoint_stats[ep][k])
                out._endpoint_stats[ep]["wiring_ids"].update(src._endpoint_stats[ep]["wiring_ids"])
                for k in (
                    "authorized_ticks",
                    "authorized_channel_ticks",
                    "write_window_ticks",
                    "write_window_channel_ticks",
                    "writable_ticks",
                    "live_ticks",
                    "total_ticks",
                    "writable_channel_ticks",
                    "total_channel_ticks",
                ):
                    out._writable_stats[ep][k] += int(src._writable_stats[ep][k])
                for k in ("writable_seconds", "live_seconds", "total_seconds"):
                    out._writable_stats[ep][k] += float(src._writable_stats[ep][k])
                for k in (
                    "packets_sent",
                    "settled_adopted",
                    "settled_rejected_auth",
                    "settled_rejected_epoch",
                    "settled_expired",
                    "settled_rejected_group",
                    "settled_rejected_nonfinite",
                    "settled_clipped",
                    "in_flight_pending",
                    "accepted_interventions",
                    "accepted_intervention_channels",
                    "requested_interventions",
                    "clipped_intervention_ticks",
                    "lower_layer_drive_moves",
                    "lower_drive_move_ticks",
                    "lower_drive_move_channels",
                    "rl_gradient_updates",
                    "rl_gradient_update_steps",
                    "rl_update_observations",
                ):
                    out._update_stats[ep][k] += int(src._update_stats[ep][k])
                out._rl_term_by_ep[ep]["rl_updated_steps"] += int(src._rl_term_by_ep[ep]["rl_updated_steps"])
                out._rl_term_by_ep[ep]["rl_gradient_weight_l1_nanos"] += int(
                    src._rl_term_by_ep[ep]["rl_gradient_weight_l1_nanos"]
                )
                out._rl_term_by_ep[ep]["task_weight_sum_nanos"] += int(
                    src._rl_term_by_ep[ep]["task_weight_sum_nanos"]
                )
                for r in TERMINATION_REASONS:
                    out._rl_term_by_ep[ep]["termination_reasons"][r] += int(
                        src._rl_term_by_ep[ep]["termination_reasons"][r]
                    )
            for layer_name in ("device_capability", "upper_write_point", "inner_loop_impl"):
                for k_l, v_l in src._fact_layer_counts[layer_name].items():
                    out._fact_layer_counts[layer_name][k_l] = (
                        out._fact_layer_counts[layer_name].get(k_l, 0) + int(v_l)
                    )
            for ch_key, ch_vals in src._per_channel_totals.items():
                dst_ch = out._per_channel_totals.get(ch_key)
                if dst_ch is None:
                    dst_ch = _blank_channel_bucket()
                    out._per_channel_totals[ch_key] = dst_ch
                for ck, cv in ch_vals.items():
                    dst_ch[ck] += int(cv)
            out._rl_term_global["rl_updated_steps"] += int(src._rl_term_global["rl_updated_steps"])
            out._rl_term_global["rl_gradient_weight_l1_nanos"] += int(
                src._rl_term_global["rl_gradient_weight_l1_nanos"]
            )
            out._rl_term_global["task_weight_sum_nanos"] += int(src._rl_term_global["task_weight_sum_nanos"])
            for r in TERMINATION_REASONS:
                out._rl_term_global["termination_reasons"][r] += int(
                    src._rl_term_global["termination_reasons"][r]
                )
        return out

    def state_dict(self) -> dict[str, Any]:
        """Lossless checkpoint-safe (`weights_only=True` & JSON-safe) snapshot of all 6 axes."""
        return dict(
            schema=WIRING_COVERAGE_SCHEMA,
            endpoint_stats={
                ep: {
                    "instances": int(self._endpoint_stats[ep]["instances"]),
                    "units_alive_at_handover": int(self._endpoint_stats[ep]["units_alive_at_handover"]),
                    "units_completed_live": int(self._endpoint_stats[ep]["units_completed_live"]),
                    "units_tripped": int(self._endpoint_stats[ep]["units_tripped"]),
                    "wiring_ids": sorted(str(x) for x in self._endpoint_stats[ep]["wiring_ids"]),
                }
                for ep in EXECUTION_ENDPOINTS
            },
            writable_stats={
                ep: {k: (float(v) if "seconds" in k else int(v)) for k, v in self._writable_stats[ep].items()}
                for ep in EXECUTION_ENDPOINTS
            },
            update_stats={
                ep: {k: int(v) for k, v in self._update_stats[ep].items()}
                for ep in EXECUTION_ENDPOINTS
            },
            fact_layer_counts={
                ln: {str(k): int(v) for k, v in sorted(self._fact_layer_counts[ln].items())}
                for ln in ("device_capability", "upper_write_point", "inner_loop_impl")
            },
            per_channel_totals={
                f"{k[0]}|{k[1]}|{k[2]}": {ck: int(cv) for ck, cv in v.items()}
                for k, v in sorted(self._per_channel_totals.items())
            },
            rl_term_global={
                "rl_updated_steps": int(self._rl_term_global["rl_updated_steps"]),
                "rl_gradient_weight_l1_nanos": int(self._rl_term_global["rl_gradient_weight_l1_nanos"]),
                "task_weight_sum_nanos": int(self._rl_term_global["task_weight_sum_nanos"]),
                "termination_reasons": {
                    r: int(self._rl_term_global["termination_reasons"][r]) for r in TERMINATION_REASONS
                },
            },
            rl_term_by_ep={
                ep: {
                    "rl_updated_steps": int(self._rl_term_by_ep[ep]["rl_updated_steps"]),
                    "rl_gradient_weight_l1_nanos": int(self._rl_term_by_ep[ep]["rl_gradient_weight_l1_nanos"]),
                    "task_weight_sum_nanos": int(self._rl_term_by_ep[ep]["task_weight_sum_nanos"]),
                    "termination_reasons": {
                        r: int(self._rl_term_by_ep[ep]["termination_reasons"][r]) for r in TERMINATION_REASONS
                    },
                }
                for ep in EXECUTION_ENDPOINTS
            },
        )

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "WiringCoverageLedger":
        """Losslessly reconstruct a `WiringCoverageLedger` from `state_dict()`."""
        out = cls()
        if not isinstance(state, Mapping):
            return out
        es_in = state.get("endpoint_stats")
        if isinstance(es_in, Mapping):
            for ep in EXECUTION_ENDPOINTS:
                s = es_in.get(ep)
                if isinstance(s, Mapping):
                    for k in ("instances", "units_alive_at_handover", "units_completed_live", "units_tripped"):
                        out._endpoint_stats[ep][k] = int(s.get(k, 0))
                    out._endpoint_stats[ep]["wiring_ids"] = set(str(x) for x in s.get("wiring_ids", ()))
        ws_in = state.get("writable_stats")
        if isinstance(ws_in, Mapping):
            for ep in EXECUTION_ENDPOINTS:
                w = ws_in.get(ep)
                if isinstance(w, Mapping):
                    for k in out._writable_stats[ep]:
                        out._writable_stats[ep][k] = (
                            float(w.get(k, 0.0)) if "seconds" in k else int(w.get(k, 0))
                        )
        us_in = state.get("update_stats")
        if isinstance(us_in, Mapping):
            for ep in EXECUTION_ENDPOINTS:
                u = us_in.get(ep)
                if isinstance(u, Mapping):
                    for k in out._update_stats[ep]:
                        out._update_stats[ep][k] = int(u.get(k, 0))
        fl_in = state.get("fact_layer_counts")
        if isinstance(fl_in, Mapping):
            for ln in ("device_capability", "upper_write_point", "inner_loop_impl"):
                sub = fl_in.get(ln)
                if isinstance(sub, Mapping):
                    out._fact_layer_counts[ln] = {str(k): int(v) for k, v in sub.items()}
        pc_in = state.get("per_channel_totals")
        if isinstance(pc_in, Mapping):
            for raw_k, vals in pc_in.items():
                if not isinstance(vals, Mapping):
                    continue
                parts = str(raw_k).split("|", 2)
                if len(parts) != 3:
                    continue
                tk = (parts[0], parts[1], parts[2])
                bkt = _blank_channel_bucket()
                for ck in bkt:
                    bkt[ck] = int(vals.get(ck, 0))
                out._per_channel_totals[tk] = bkt
        rtg = state.get("rl_term_global")
        if isinstance(rtg, Mapping):
            out._rl_term_global["rl_updated_steps"] = int(rtg.get("rl_updated_steps", 0))
            out._rl_term_global["rl_gradient_weight_l1_nanos"] = int(rtg.get("rl_gradient_weight_l1_nanos", 0))
            out._rl_term_global["task_weight_sum_nanos"] = int(rtg.get("task_weight_sum_nanos", 0))
            tr_in = rtg.get("termination_reasons")
            if isinstance(tr_in, Mapping):
                for r in TERMINATION_REASONS:
                    out._rl_term_global["termination_reasons"][r] = int(tr_in.get(r, 0))
        rte = state.get("rl_term_by_ep")
        if isinstance(rte, Mapping):
            for ep in EXECUTION_ENDPOINTS:
                sub = rte.get(ep)
                if isinstance(sub, Mapping):
                    out._rl_term_by_ep[ep]["rl_updated_steps"] = int(sub.get("rl_updated_steps", 0))
                    out._rl_term_by_ep[ep]["rl_gradient_weight_l1_nanos"] = int(
                        sub.get("rl_gradient_weight_l1_nanos", 0)
                    )
                    out._rl_term_by_ep[ep]["task_weight_sum_nanos"] = int(sub.get("task_weight_sum_nanos", 0))
                    tr_e = sub.get("termination_reasons")
                    if isinstance(tr_e, Mapping):
                        for r in TERMINATION_REASONS:
                            out._rl_term_by_ep[ep]["termination_reasons"][r] = int(tr_e.get(r, 0))
        return out

    @property
    def by_fact_layer(self) -> dict[str, dict[str, int]]:
        """Axis 4: Separated per-channel counts for `device_capability`, `upper_write_point`, `inner_loop_impl`."""
        return {
            ln: {k: int(v) for k, v in sorted(self._fact_layer_counts[ln].items())}
            for ln in ("device_capability", "upper_write_point", "inner_loop_impl")
        }

    @property
    def per_channel_totals(self) -> dict[str, dict[str, Any]]:
        """Axis 5: Per-channel factual totals keyed by `device_capability|upper_write_point|inner_loop_impl`."""
        out: dict[str, dict[str, Any]] = {}
        for (dc, uwp, ili), v in sorted(self._per_channel_totals.items()):
            key = f"{dc}|{uwp}|{ili}"
            out[key] = dict(
                device_capability=dc,
                upper_write_point=uwp,
                inner_loop_impl=ili,
                channel_instances=int(v["channel_instances"]),
                valid_window_ticks=int(v["valid_window_ticks"]),
                packets_sent=int(v["packets_sent"]),
                settled_adopted=int(v["settled_adopted"]),
                settled_rejected=int(v["settled_rejected"]),
                settled_rejected_breakdown=dict(
                    auth=int(v["settled_rejected_auth"]),
                    epoch=int(v["settled_rejected_epoch"]),
                    expired=int(v["settled_expired"]),
                    group=int(v["settled_rejected_group"]),
                    nonfinite=int(v["settled_rejected_nonfinite"]),
                ),
                in_flight_pending=int(v["in_flight_pending"]),
                actual_actuator_travel=_from_nanos(v["actual_actuator_travel_nanos"]),
                drive_cmd_travel=_from_nanos(v["drive_cmd_travel_nanos"]),
                sp_travel=_from_nanos(v["sp_travel_nanos"]),
            )
        return out

    @property
    def rl_and_termination(self) -> dict[str, Any]:
        """Axis 6: Per-instance RL update mass, task-weight mass, and mutually exclusive termination reasons."""
        return dict(
            rl_updated_steps=int(self._rl_term_global["rl_updated_steps"]),
            rl_gradient_weight_l1=_from_nanos(self._rl_term_global["rl_gradient_weight_l1_nanos"]),
            task_weight_sum=_from_nanos(self._rl_term_global["task_weight_sum_nanos"]),
            termination_reasons={
                r: int(self._rl_term_global["termination_reasons"][r]) for r in TERMINATION_REASONS
            },
            by_execution_endpoint={
                ep: dict(
                    rl_updated_steps=int(self._rl_term_by_ep[ep]["rl_updated_steps"]),
                    rl_gradient_weight_l1=_from_nanos(self._rl_term_by_ep[ep]["rl_gradient_weight_l1_nanos"]),
                    task_weight_sum=_from_nanos(self._rl_term_by_ep[ep]["task_weight_sum_nanos"]),
                    termination_reasons={
                        r: int(self._rl_term_by_ep[ep]["termination_reasons"][r]) for r in TERMINATION_REASONS
                    },
                )
                for ep in EXECUTION_ENDPOINTS
            },
        )

    @property
    def by_execution_endpoint(self) -> dict[str, dict[str, Any]]:
        """Axis 1: Real execution endpoint instance & liveness distribution."""
        out: dict[str, dict[str, Any]] = {}
        for ep in EXECUTION_ENDPOINTS:
            s = self._endpoint_stats[ep]
            wids = sorted(s["wiring_ids"])
            out[ep] = dict(
                instances=int(s["instances"]),
                units_alive_at_handover=int(s["units_alive_at_handover"]),
                units_completed_live=int(s["units_completed_live"]),
                units_tripped=int(s["units_tripped"]),
                unique_wiring_ids=wids,
                n_unique_wirings=len(wids),
            )
        return out

    @property
    def writable_time(self) -> dict[str, dict[str, Any]]:
        """Axis 2: Remote write authorization vs open write-window exposure (ticks & seconds) per endpoint."""
        out: dict[str, dict[str, Any]] = {}
        for ep in EXECUTION_ENDPOINTS:
            w = self._writable_stats[ep]
            aut = int(w["authorized_ticks"])
            wwt = int(w["write_window_ticks"])
            wt = int(w["writable_ticks"])
            lt = int(w["live_ticks"])
            tt = int(w["total_ticks"])
            out[ep] = dict(
                authorized_ticks=aut,
                authorized_channel_ticks=int(w["authorized_channel_ticks"]),
                write_window_ticks=wwt,
                write_window_channel_ticks=int(w["write_window_channel_ticks"]),
                writable_ticks=wt,
                live_ticks=lt,
                total_ticks=tt,
                writable_channel_ticks=int(w["writable_channel_ticks"]),
                total_channel_ticks=int(w["total_channel_ticks"]),
                writable_seconds=round(float(w["writable_seconds"]), 6),
                live_seconds=round(float(w["live_seconds"]), 6),
                total_seconds=round(float(w["total_seconds"]), 6),
                writable_fraction_of_total=(round(wt / float(tt), 6) if tt > 0 else None),
                writable_fraction_of_live=(round(wt / float(lt), 6) if lt > 0 else None),
            )
        return out

    @property
    def effective_updates(self) -> dict[str, dict[str, Any]]:
        """Axis 3: Transmitted packets, request-ID settlements, accepted interventions & RL gradient updates."""
        out: dict[str, dict[str, Any]] = {}
        for ep in EXECUTION_ENDPOINTS:
            u = self._update_stats[ep]
            wt = int(self._writable_stats[ep]["writable_ticks"])
            ai = int(u["accepted_interventions"])
            ri = int(u["requested_interventions"])
            ps = int(u["packets_sent"])
            sa = int(u["settled_adopted"])
            if ps > 0:
                acc_ratio: Optional[float] = round(sa / float(ps), 6)
            elif ri > 0:
                acc_ratio = round(ai / float(ri), 6)
            else:
                acc_ratio = None
            out[ep] = dict(
                packets_sent=ps,
                settled_adopted=sa,
                settled_rejected_auth=int(u["settled_rejected_auth"]),
                settled_rejected_epoch=int(u["settled_rejected_epoch"]),
                settled_expired=int(u["settled_expired"]),
                settled_rejected_group=int(u["settled_rejected_group"]),
                settled_rejected_nonfinite=int(u["settled_rejected_nonfinite"]),
                settled_clipped=int(u["settled_clipped"]),
                in_flight_pending=int(u["in_flight_pending"]),
                accepted_interventions=ai,
                accepted_intervention_channels=int(u["accepted_intervention_channels"]),
                requested_interventions=ri,
                clipped_intervention_ticks=int(u["clipped_intervention_ticks"]),
                lower_layer_drive_moves=int(u["lower_layer_drive_moves"]),
                lower_drive_move_ticks=int(u["lower_drive_move_ticks"]),
                lower_drive_move_channels=int(u["lower_drive_move_channels"]),
                rl_gradient_updates=int(u["rl_gradient_updates"]),
                rl_gradient_update_steps=int(u["rl_gradient_update_steps"]),
                rl_update_observations=int(u["rl_update_observations"]),
                effective_intervention_rate=(round(ai / float(wt), 6) if wt > 0 else None),
                acceptance_ratio=acc_ratio,
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete 6-axis ledger to a JSON-safe dictionary with conserved totals."""
        by_ep = self.by_execution_endpoint
        wt_ep = self.writable_time
        up_ep = self.effective_updates
        fl_ax = self.by_fact_layer
        pc_ax = self.per_channel_totals
        rt_ax = self.rl_and_termination
        tot_aut = sum(wt_ep[ep]["authorized_ticks"] for ep in EXECUTION_ENDPOINTS)
        tot_wwt = sum(wt_ep[ep]["write_window_ticks"] for ep in EXECUTION_ENDPOINTS)
        tot_wt = sum(wt_ep[ep]["writable_ticks"] for ep in EXECUTION_ENDPOINTS)
        tot_lt = sum(wt_ep[ep]["live_ticks"] for ep in EXECUTION_ENDPOINTS)
        tot_tt = sum(wt_ep[ep]["total_ticks"] for ep in EXECUTION_ENDPOINTS)
        tot_ps = sum(up_ep[ep]["packets_sent"] for ep in EXECUTION_ENDPOINTS)
        tot_sa = sum(up_ep[ep]["settled_adopted"] for ep in EXECUTION_ENDPOINTS)
        tot_sra = sum(up_ep[ep]["settled_rejected_auth"] for ep in EXECUTION_ENDPOINTS)
        tot_sre = sum(up_ep[ep]["settled_rejected_epoch"] for ep in EXECUTION_ENDPOINTS)
        tot_sexp = sum(up_ep[ep]["settled_expired"] for ep in EXECUTION_ENDPOINTS)
        tot_srg = sum(up_ep[ep]["settled_rejected_group"] for ep in EXECUTION_ENDPOINTS)
        tot_srnf = sum(up_ep[ep]["settled_rejected_nonfinite"] for ep in EXECUTION_ENDPOINTS)
        tot_sclip = sum(up_ep[ep]["settled_clipped"] for ep in EXECUTION_ENDPOINTS)
        tot_inf = sum(up_ep[ep]["in_flight_pending"] for ep in EXECUTION_ENDPOINTS)
        tot_ai = sum(up_ep[ep]["accepted_interventions"] for ep in EXECUTION_ENDPOINTS)
        tot_ri = sum(up_ep[ep]["requested_interventions"] for ep in EXECUTION_ENDPOINTS)
        tot_ldm = sum(up_ep[ep]["lower_layer_drive_moves"] for ep in EXECUTION_ENDPOINTS)
        tot_ldm_ch = sum(up_ep[ep]["lower_drive_move_channels"] for ep in EXECUTION_ENDPOINTS)
        tot_rl = sum(up_ep[ep]["rl_gradient_updates"] for ep in EXECUTION_ENDPOINTS)
        return dict(
            schema=WIRING_COVERAGE_SCHEMA,
            by_execution_endpoint=by_ep,
            writable_time=wt_ep,
            effective_updates=up_ep,
            by_fact_layer=fl_ax,
            per_channel_totals=pc_ax,
            rl_and_termination=rt_ax,
            totals=dict(
                instances=sum(by_ep[ep]["instances"] for ep in EXECUTION_ENDPOINTS),
                units_alive_at_handover=sum(by_ep[ep]["units_alive_at_handover"] for ep in EXECUTION_ENDPOINTS),
                units_completed_live=sum(by_ep[ep]["units_completed_live"] for ep in EXECUTION_ENDPOINTS),
                units_tripped=sum(by_ep[ep]["units_tripped"] for ep in EXECUTION_ENDPOINTS),
                authorized_ticks=tot_aut,
                write_window_ticks=tot_wwt,
                writable_ticks=tot_wt,
                live_ticks=tot_lt,
                total_ticks=tot_tt,
                writable_fraction_of_total=(round(tot_wt / float(tot_tt), 6) if tot_tt > 0 else None),
                writable_fraction_of_live=(round(tot_wt / float(tot_lt), 6) if tot_lt > 0 else None),
                packets_sent=tot_ps,
                settled_adopted=tot_sa,
                settled_rejected_auth=tot_sra,
                settled_rejected_epoch=tot_sre,
                settled_expired=tot_sexp,
                settled_rejected_group=tot_srg,
                settled_rejected_nonfinite=tot_srnf,
                settled_clipped=tot_sclip,
                in_flight_pending=tot_inf,
                accepted_interventions=tot_ai,
                requested_interventions=tot_ri,
                lower_layer_drive_moves=tot_ldm,
                lower_drive_move_ticks=tot_ldm,
                lower_drive_move_channels=tot_ldm_ch,
                rl_gradient_updates=tot_rl,
                rl_updated_steps=rt_ax["rl_updated_steps"],
                rl_gradient_weight_l1=rt_ax["rl_gradient_weight_l1"],
                task_weight_sum=rt_ax["task_weight_sum"],
                termination_reasons=dict(rt_ax["termination_reasons"]),
            ),
        )


# ---------------------------------------------------------------------------
# Optimizer-Driven RL Update Ledger Accounting (#558)
# ---------------------------------------------------------------------------
def derive_rl_participation_mask(
    ep: Mapping[str, Any],
    *,
    optimizer_step_applied: bool,
    adv_rms: Optional[float] = None,
    grad_norm: Optional[float] = None,
    per_unit: bool = True,
) -> torch.Tensor:
    """Derive per-unit (or per-trajectory) RL gradient participation strictly from rollout & optimizer facts.

    A unit participates in an RL gradient update ONLY IF:
      1. `optimizer_step_applied is True`,
      2. the unit had `> 0` live writable decision ticks (`ep['ok']` on its group rows has `.any()`), AND
      3. there is finite non-zero advantage/gradient signal (`adv_rms > 0` or `grad_norm > 0`, and
         when present from `aio.m4.rl.update`, finite nonzero `_last_update_l1_per_traj`).

    When remote write authority is disabled (`ep['ok'].sum() == 0`), returns all-`False` even if
    `optimizer_step_applied=True`.
    """
    if "ok" not in ep:
        raise KeyError("ep must contain 'ok' tensor from rollout")
    ok_t = ep["ok"]
    if not isinstance(ok_t, torch.Tensor) or ok_t.ndim < 2:
        raise ValueError(f"ep['ok'] must be a tensor with ndim >= 2, got {type(ok_t).__name__}")
    ng = int(ok_t.shape[0])
    g = int(ep.get("groups", 1))
    if g < 1 or (ng % g) != 0:
        raise ValueError(f"Invalid ep['groups']={g} for ep['ok'].shape[0]={ng}")
    n_base = ng // g
    out_n = n_base if per_unit else ng

    if not bool(optimizer_step_applied):
        return torch.zeros((out_n,), dtype=torch.bool)

    if adv_rms is not None or grad_norm is not None:
        adv_f = 0.0 if adv_rms is None else float(adv_rms)
        grad_f = 0.0 if grad_norm is None else float(grad_norm)
        if not (math.isfinite(adv_f) and math.isfinite(grad_f)):
            return torch.zeros((out_n,), dtype=torch.bool)
        if not (adv_f > 0.0 or grad_f > 0.0):
            return torch.zeros((out_n,), dtype=torch.bool)

    ok_cpu = ok_t.detach().cpu().to(torch.float32)
    ok_pos = torch.isfinite(ok_cpu) & (ok_cpu > 0.5)
    tick_writable = ok_pos.any(dim=-1) if ok_pos.ndim >= 3 else ok_pos  # (ng, T)

    scores = ep.get("scores")
    if (
        isinstance(scores, torch.Tensor)
        and scores.ndim == 3
        and tuple(scores.shape[:2]) == tuple(tick_writable.shape)
        and int(scores.shape[2]) >= 5
    ):
        live_raw = scores[:, :, 4].detach().cpu()
        tick_writable = tick_writable & torch.isfinite(live_raw) & (live_raw > 0.5)

    traj_ok = tick_writable.any(dim=1)  # (ng,) bool

    upd_l1 = ep.get("_last_update_l1_per_traj")
    if isinstance(upd_l1, torch.Tensor):
        l1_cpu = upd_l1.detach().cpu().reshape(-1).to(torch.float64)
        if int(l1_cpu.numel()) == ng:
            traj_ok = traj_ok & torch.isfinite(l1_cpu) & (l1_cpu > 0.0)

    if per_unit:
        return traj_ok.view(n_base, g).any(dim=1)
    return traj_ok


def record_rl_training_step(
    ledger: WiringCoverageLedger,
    problem: FrozenProblem,
    ep: Mapping[str, Any],
    *,
    optimizer_step_applied: bool,
    adv_rms: float = 0.0,
    grad_norm: float = 0.0,
    unit_indices: Optional[Sequence[int]] = None,
    replay: Optional[AdoptedCommandReplay] = None,
    intervention_tol: float = 1e-6,
) -> torch.Tensor:
    """Record one real RL training step into `ledger` using optimizer-derived participation.

    Computes `rl_updated_mask` strictly via `derive_rl_participation_mask(...)` from actual rollout
    write-authority (`ep['ok']`), `optimizer_step_applied`, and finite non-zero `adv_rms`/`grad_norm`.
    Returns the per-unit boolean `rl_updated_mask` (`(B,)` on CPU).
    """
    idx_tup = _normalize_indices(problem.n_units, unit_indices)
    b = len(idx_tup)
    rl_mask = derive_rl_participation_mask(
        ep,
        optimizer_step_applied=bool(optimizer_step_applied),
        adv_rms=float(adv_rms),
        grad_norm=float(grad_norm),
        per_unit=True,
    )
    if int(rl_mask.numel()) != b:
        raise ValueError(
            f"Rollout base unit count {int(rl_mask.numel())} != len(unit_indices) {b}"
        )
    rl_steps = 1 if (bool(optimizer_step_applied) and bool(rl_mask.any().item())) else 0

    if replay is not None:
        ledger.record_replay(
            replay,
            problem,
            rl_updated_mask=rl_mask,
            rl_gradient_steps=rl_steps,
            intervention_tol=intervention_tol,
        )
        return rl_mask

    ok_cpu = ep["ok"].detach().cpu().to(torch.float32)
    ng = int(ok_cpu.shape[0])
    g = int(ep.get("groups", 1))
    t = int(ok_cpu.shape[1])
    m = int(ok_cpu.shape[2]) if ok_cpu.ndim >= 3 else int(problem.nmv)
    ok_pos = (
        (torch.isfinite(ok_cpu) & (ok_cpu > 0.5)).view(b, g, t, m)
        if ok_cpu.ndim >= 3
        else (torch.isfinite(ok_cpu) & (ok_cpu > 0.5)).view(b, g, t, 1).expand(b, g, t, m)
    )

    scores = ep.get("scores")
    if isinstance(scores, torch.Tensor) and scores.ndim == 3 and int(scores.shape[0]) == ng and int(scores.shape[2]) >= 5:
        sc_cpu = scores.detach().cpu()
        live_bg = (torch.isfinite(sc_cpu[:, :, 4]) & (sc_cpu[:, :, 4] > 0.5)).view(b, g, t)
        tripped_bg = (sc_cpu[:, :, 3] > 0.5).view(b, g, t).any(dim=2)
    else:
        live_bg = torch.ones((b, g, t), dtype=torch.bool)
        tripped_bg = torch.zeros((b, g), dtype=torch.bool)

    writable_ch_bg = ok_pos & live_bg[:, :, :, None]
    writable_tick_bg = writable_ch_bg.any(dim=-1)

    tol = float(intervention_tol)
    cmd_t = ep.get("cmd")
    mu_t = ep.get("mu")
    if isinstance(cmd_t, torch.Tensor) and tuple(cmd_t.shape) == (ng, t, m):
        cmd_bg = cmd_t.detach().cpu().to(torch.float32).view(b, g, t, m)
        adp_nz_ch = (cmd_bg.abs() > tol) & writable_ch_bg
    else:
        cmd_bg = None
        adp_nz_ch = torch.zeros((b, g, t, m), dtype=torch.bool)
    if isinstance(mu_t, torch.Tensor) and tuple(mu_t.shape) == (ng, t, m):
        mu_bg = mu_t.detach().cpu().to(torch.float32).view(b, g, t, m)
        req_nz_ch = ((mu_bg.abs() > tol) | adp_nz_ch) & live_bg[:, :, :, None]
    else:
        req_nz_ch = adp_nz_ch
    adp_nz_tick = adp_nz_ch.any(dim=-1)
    req_nz_tick = req_nz_ch.any(dim=-1)

    eps = [problem.execution_endpoints[i] for i in idx_tup]
    wids = [problem.wiring_id[i] for i in idx_tup]
    dt_vals = [float(problem.handover_dt[i].item()) for i in idx_tup]
    alive0 = [not bool(problem.handover_pre_dead_mask[i].item()) for i in idx_tup]
    mvm_sub = problem.batch.c["mvm"][list(idx_tup)].detach().cpu() > 0.5
    tot_ch_per_unit = [int(mvm_sub[i].sum().item()) * g * t for i in range(b)]

    ledger.record_step_batch(
        execution_endpoints=eps,
        writable_ticks=[int(writable_tick_bg[i].sum().item()) for i in range(b)],
        live_ticks=[int(live_bg[i].sum().item()) for i in range(b)],
        total_ticks=[g * t] * b,
        writable_channel_ticks=[int(writable_ch_bg[i].sum().item()) for i in range(b)],
        total_channel_ticks=tot_ch_per_unit,
        accepted_interventions=[int(adp_nz_tick[i].sum().item()) for i in range(b)],
        accepted_intervention_channels=[int(adp_nz_ch[i].sum().item()) for i in range(b)],
        requested_interventions=[int(req_nz_tick[i].sum().item()) for i in range(b)],
        rl_updated_mask=rl_mask,
        rl_gradient_steps=rl_steps,
        wiring_ids=wids,
        tripped_mask=tripped_bg.any(dim=1),
        alive_at_handover=alive0,
        dt=dt_vals,
    )
    return rl_mask


__all__ = [
    "ADOPTED_REPLAY_SCHEMA",
    "EXECUTION_ENDPOINTS",
    "PROBLEM_SLICE_SCHEMA",
    "WIRING_COVERAGE_SCHEMA",
    "AdoptedCommandReplay",
    "FrozenProblem",
    "PolicyComparison",
    "ProblemBucket",
    "WiringCoverageLedger",
    "bucket_without_resampling",
    "compare_policies_on_problem",
    "compute_problem_sha256",
    "compute_schedule_fingerprint",
    "derive_rl_participation_mask",
    "freeze_arena_problem",
    "generate_frozen_problem",
    "normalize_execution_endpoint",
    "record_adopted_replay",
    "record_rl_training_step",
    "resolve_unit_execution_endpoints",
    "resolve_unit_wiring_ids",
    "resolve_unit_wiring_roles",
    "sample_single_wiring_per_instance",
    "slice_problem_arena",
]
