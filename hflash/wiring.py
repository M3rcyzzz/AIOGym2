"""Compiled per-channel wiring, inner-loop PI execution, auth epochs, and capability introspection for hflash (#558).

Pure control physics only: zero `aio` imports, zero pricing or work-order concepts.
All physical plant integration delegates directly to `hflash.core.step` / `step_linear`
(zero duplicated ODE or linear stepping code).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.types import BIG, L_FAIL, ProcessBatch, SimState, StepOut

WiringRole = Literal["direct_actuator", "built_in_sp", "outer_pi_sp", "unknown"]
DeviceCapability = Literal[
    "direct_drive",
    "native_sp_explicit_pi",
    "native_sp_follower",
    "native_sp_direct_sub",
    "unknown",
]
InnerLoopImpl = Literal[
    "none",
    "plant_builtin_explicit_pi",
    "plant_builtin_follower",
    "plant_builtin_direct_sub",
    "compiled_outer_pi",
]
ReadbackSource = Literal["actuator_pos", "sp_readback", "pid_output", "none"]
ReadbackMode = Literal["normal", "none", "stale", "delayed"]
RemoteLossFallback = Literal["inner_auto", "field_local_manual"]
BuiltinRegulatorKind = Literal["none", "explicit_inner_pi"]
ZeroDeltaPolicy = Literal["no_send", "hold_last_sent", "resend_effective"]
InFlightPolicy = Literal["single_in_flight", "ordered_pipelined", "unconfirmed"]
WritePointCertificationMode = Literal["uncertified", "certified_all", "certified_partial"]

DEVICE_CAPABILITIES: tuple[str, ...] = (
    "direct_drive",
    "native_sp_explicit_pi",
    "native_sp_follower",
    "native_sp_direct_sub",
    "unknown",
)
INNER_LOOP_IMPLS: tuple[str, ...] = (
    "none",
    "plant_builtin_explicit_pi",
    "plant_builtin_follower",
    "plant_builtin_direct_sub",
    "compiled_outer_pi",
)

AUTH_EV_REVOKE: int = 0
AUTH_EV_LOCAL_MANUAL: int = 1
AUTH_EVENT_KINDS: tuple[str, ...] = ("revoke", "local_manual")

ROLE_DIRECT_ACTUATOR: int = 0
ROLE_BUILT_IN_SP: int = 1
ROLE_OUTER_PI_SP: int = 2
ROLE_UNKNOWN: int = 3

ROLE_NAMES: tuple[str, ...] = ("direct_actuator", "built_in_sp", "outer_pi_sp", "unknown")
ROLE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ROLE_NAMES)}

PriorProvenance = Literal[
    "bare_actuator_source",
    "plant_native_sp_source",
    "outer_pi_unverified_direction",
    "outer_pi_certified_direction",
    "unknown_write_point_direction",
    "certified_direction_role_hidden",
]

PRIOR_PROV_BARE_ACTUATOR: int = 0
PRIOR_PROV_PLANT_NATIVE_SP: int = 1
PRIOR_PROV_OUTER_PI_UNVERIFIED: int = 2
PRIOR_PROV_OUTER_PI_CERTIFIED: int = 3
PRIOR_PROV_UNKNOWN: int = 4
PRIOR_PROV_CERTIFIED_ROLE_HIDDEN: int = 5

PRIOR_PROVENANCE_NAMES: tuple[str, ...] = (
    "bare_actuator_source",
    "plant_native_sp_source",
    "outer_pi_unverified_direction",
    "outer_pi_certified_direction",
    "unknown_write_point_direction",
    "certified_direction_role_hidden",
)
PRIOR_PROVENANCE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(PRIOR_PROVENANCE_NAMES)}

WP_CERTIFICATION_MODES: tuple[str, ...] = ("uncertified", "certified_all", "certified_partial")


def _resolve_channel_prior_provenance(ch: "ChannelWiringSpec") -> tuple[int, bool, float]:
    """Derive `(prior_provenance_id, write_point_prior_known, certified_gain_sign)` for one channel."""
    if ch.prior_direction_disclosed is False:
        if ch.role == "outer_pi_sp":
            return PRIOR_PROV_OUTER_PI_UNVERIFIED, False, 0.0
        return PRIOR_PROV_UNKNOWN, False, 0.0
    if ch.role == "direct_actuator":
        cert_sgn = float(ch.certified_gain_sign) if ch.certified_gain_sign is not None else 0.0
        return PRIOR_PROV_BARE_ACTUATOR, True, cert_sgn
    if ch.role == "built_in_sp":
        cert_sgn = float(ch.certified_gain_sign) if ch.certified_gain_sign is not None else 0.0
        return PRIOR_PROV_PLANT_NATIVE_SP, True, cert_sgn
    if ch.role == "outer_pi_sp":
        if ch.prior_direction_certified:
            assert ch.certified_gain_sign is not None
            return PRIOR_PROV_OUTER_PI_CERTIFIED, True, float(ch.certified_gain_sign)
        return PRIOR_PROV_OUTER_PI_UNVERIFIED, False, 0.0
    return PRIOR_PROV_UNKNOWN, False, 0.0

READBACK_ACTUATOR_POS: int = 0
READBACK_SP_READBACK: int = 1
READBACK_PID_OUTPUT: int = 2
READBACK_NONE: int = 3

READBACK_NAMES: tuple[str, ...] = ("actuator_pos", "sp_readback", "pid_output", "none")
READBACK_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(READBACK_NAMES)}

READBACK_MODE_NORMAL: int = 0
READBACK_MODE_NONE: int = 1
READBACK_MODE_STALE: int = 2
READBACK_MODE_DELAYED: int = 3
READBACK_NORMAL: int = READBACK_MODE_NORMAL
READBACK_STALE: int = READBACK_MODE_STALE
READBACK_DELAYED: int = READBACK_MODE_DELAYED

READBACK_MODE_NAMES: tuple[str, ...] = ("normal", "none", "stale", "delayed")
READBACK_MODE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(READBACK_MODE_NAMES)}

FALLBACK_INNER_AUTO: int = 0
FALLBACK_FIELD_LOCAL_MANUAL: int = 1

FALLBACK_NAMES: tuple[str, ...] = ("inner_auto", "field_local_manual")
FALLBACK_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(FALLBACK_NAMES)}

ZERO_DELTA_NO_SEND: int = 0
ZERO_DELTA_HOLD_LAST_SENT: int = 1
ZERO_DELTA_RESEND_EFFECTIVE: int = 2

ZERO_DELTA_NAMES: tuple[str, ...] = ("no_send", "hold_last_sent", "resend_effective")
ZERO_DELTA_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ZERO_DELTA_NAMES)}

IN_FLIGHT_SINGLE: int = 0
IN_FLIGHT_ORDERED_PIPELINED: int = 1
IN_FLIGHT_UNCONFIRMED: int = 2

IN_FLIGHT_POLICY_NAMES: tuple[str, ...] = ("single_in_flight", "ordered_pipelined", "unconfirmed")
IN_FLIGHT_POLICY_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(IN_FLIGHT_POLICY_NAMES)}

SETTLE_NONE: int = 0
SETTLE_ADOPTED: int = 1
SETTLE_REJECTED_AUTH: int = 2
SETTLE_REJECTED_EPOCH: int = 3
SETTLE_EXPIRED: int = 4
SETTLE_REJECTED_GROUP: int = 5
SETTLE_REJECTED_NONFINITE: int = 6

SETTLE_STATUS_NAMES: tuple[str, ...] = (
    "none",
    "adopted",
    "rejected_auth",
    "rejected_epoch",
    "expired",
    "rejected_group",
    "rejected_nonfinite",
)

BUILTIN_REGULATOR_KINDS: tuple[str, ...] = ("none", "explicit_inner_pi")
POINT_TABLE_SCHEMA_VERSION: str = "hflash-point-table/1.0"
DIMENSIONLESS_UNIT: str = "dimensionless"


_SLOT_AXIS_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_SLOT_AXIS_CACHE_MAX: int = 32


def _get_slot_axis(depth: int, device: torch.device) -> torch.Tensor:
    """Return cached `(1, depth, 1)` int64 slot-index axis on `device` (zero per-tick arange)."""
    d = int(depth)
    if torch.compiler.is_compiling():
        return torch.arange(d, device=device, dtype=torch.long)[None, :, None]
    key = (d, device)
    cached = _SLOT_AXIS_CACHE.get(key)
    if cached is None:
        if len(_SLOT_AXIS_CACHE) >= _SLOT_AXIS_CACHE_MAX:
            _SLOT_AXIS_CACHE.clear()
        cached = torch.arange(d, device=device, dtype=torch.long)[None, :, None]
        _SLOT_AXIS_CACHE[key] = cached
    return cached


def _move_tensor(v: Any, device: Optional[torch.device], dtype: Optional[torch.dtype]) -> Any:
    if not isinstance(v, torch.Tensor):
        return v
    if dtype is not None and v.is_floating_point():
        target_dev = device if device is not None else v.device
        if v.device == target_dev and v.dtype == dtype:
            return v
        return v.to(device=target_dev, dtype=dtype)
    if device is not None and v.device != device:
        return v.to(device=device)
    return v


def _pin_tensor(v: Any) -> Any:
    if isinstance(v, torch.Tensor) and v.device.type == "cpu":
        if torch.cuda.is_available() or (hasattr(torch, "accelerator") and hasattr(torch.accelerator, "is_available") and torch.accelerator.is_available()):
            return v.pin_memory()
    return v


def stable_tag_id(tag: str) -> int:
    """Deterministic 63-bit positive integer fingerprint for a write tag string."""
    digest = hashlib.blake2b(str(tag).encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF
    return val if val != 0 else 1


def stable_group_id(group_name: Optional[str]) -> int:
    """Deterministic 63-bit non-negative integer ID for a linked command group (`-1` when independent)."""
    if group_name is None:
        return -1
    digest = hashlib.blake2b(f"grp:{group_name}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF


# ----------------------------------------------------------------------
# Port Capability Introspection (zero plant-name branching)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PortCapability:
    """Physical capability metadata for one plant actuator port."""

    port_idx: int
    port_name: str
    physical_device_id: str
    unit: str
    has_builtin_regulator: bool = False
    builtin_regulator_kind: BuiltinRegulatorKind = "none"
    eligible_inner_pvs: tuple[int, ...] = ()
    active: bool = True
    unit_idx: int = 0
    has_write_auth: bool = True
    device_capability: DeviceCapability = "direct_drive"
    inner_loop_impl: InnerLoopImpl = "none"


def _device_cap_to_inner_loop_impl(dev_cap: DeviceCapability) -> InnerLoopImpl:
    if dev_cap == "native_sp_explicit_pi":
        return "plant_builtin_explicit_pi"
    if dev_cap == "native_sp_follower":
        return "plant_builtin_follower"
    if dev_cap == "native_sp_direct_sub":
        return "plant_builtin_direct_sub"
    return "none"


def _extract_plant_port_meta(plant: Any) -> dict[int, dict[str, Any]]:
    """Extract optional per-port metadata from `plant.ws[j]` and `plant.meta.get('port_capabilities')`."""
    out: dict[int, dict[str, Any]] = {}
    ws = getattr(plant, "ws", ())
    name_to_w: dict[str, int] = {}
    for w_idx, w in enumerate(ws):
        if w.get("kind") != "mv":
            continue
        name_to_w[str(w["name"])] = w_idx
        info: dict[str, Any] = {}
        if "writable" in w:
            info["writable"] = bool(w["writable"])
        if "has_write_auth" in w:
            info["writable"] = bool(w["has_write_auth"])
        if "device_capability" in w and w["device_capability"] is not None:
            info["device_capability"] = str(w["device_capability"])
        if "inner_loop_impl" in w and w["inner_loop_impl"] is not None:
            info["inner_loop_impl"] = str(w["inner_loop_impl"])
        if "unit" in w and w["unit"] is not None and str(w["unit"]).strip():
            info["unit"] = str(w["unit"]).strip()
        if info:
            out[w_idx] = info

    pmeta = getattr(plant, "meta", None)
    if isinstance(pmeta, Mapping):
        pcaps = pmeta.get("port_capabilities")
        if isinstance(pcaps, Mapping):
            for key, raw_v in pcaps.items():
                if not isinstance(raw_v, Mapping):
                    continue
                if isinstance(key, int) and 0 <= key < len(ws) and ws[key].get("kind") == "mv":
                    w_i = key
                elif isinstance(key, str) and key in name_to_w:
                    w_i = name_to_w[key]
                else:
                    continue
                dst = out.setdefault(w_i, {})
                if "writable" in raw_v:
                    dst["writable"] = bool(raw_v["writable"])
                if "has_write_auth" in raw_v:
                    dst["writable"] = bool(raw_v["has_write_auth"])
                if "device_capability" in raw_v and raw_v["device_capability"] is not None:
                    dst["device_capability"] = str(raw_v["device_capability"])
                if "inner_loop_impl" in raw_v and raw_v["inner_loop_impl"] is not None:
                    dst["inner_loop_impl"] = str(raw_v["inner_loop_impl"])
                if "unit" in raw_v and raw_v["unit"] is not None and str(raw_v["unit"]).strip():
                    dst["unit"] = str(raw_v["unit"]).strip()
        elif isinstance(pcaps, (list, tuple)):
            mv_indices = [idx for idx, w in enumerate(ws) if w.get("kind") == "mv"]
            for pos, raw_v in enumerate(pcaps):
                if not isinstance(raw_v, Mapping) or pos >= len(mv_indices):
                    continue
                w_i = mv_indices[pos]
                dst = out.setdefault(w_i, {})
                if "writable" in raw_v:
                    dst["writable"] = bool(raw_v["writable"])
                if "has_write_auth" in raw_v:
                    dst["writable"] = bool(raw_v["has_write_auth"])
                if "device_capability" in raw_v and raw_v["device_capability"] is not None:
                    dst["device_capability"] = str(raw_v["device_capability"])
                if "inner_loop_impl" in raw_v and raw_v["inner_loop_impl"] is not None:
                    dst["inner_loop_impl"] = str(raw_v["inner_loop_impl"])
                if "unit" in raw_v and raw_v["unit"] is not None and str(raw_v["unit"]).strip():
                    dst["unit"] = str(raw_v["unit"]).strip()
    return out


def _detect_plant_builtin_regulators(plant: Any) -> dict[int, BuiltinRegulatorKind]:
    """Generically inspect a symbolic `Plant` for built-in inner regulators (metadata + ODE graph structure).

    Returns a mapping `{w_idx: 'explicit_inner_pi'}` for every MV input `plant.ws[w_idx]` that drives
    an explicit built-in inner PI regulator inside the plant's equations or port metadata.
    Uses ZERO plant-name branching.
    """
    detected: dict[int, BuiltinRegulatorKind] = {}

    # 1. Explicit per-port metadata on `plant.ws[j]`
    for w_idx, w in enumerate(getattr(plant, "ws", ())):
        if w.get("kind") != "mv":
            continue
        kind_raw = w.get("builtin_regulator_kind")
        has_raw = w.get("has_builtin_regulator")
        if kind_raw in ("explicit_inner_pi",):
            detected[w_idx] = "explicit_inner_pi"
        elif has_raw is True:
            detected[w_idx] = "explicit_inner_pi"

    # 2. Explicit `plant.meta` declarations
    pmeta = getattr(plant, "meta", None)
    if isinstance(pmeta, Mapping):
        br = pmeta.get("builtin_regulators")
        if isinstance(br, Mapping):
            name_to_w = {str(w["name"]): i for i, w in enumerate(getattr(plant, "ws", ())) if w.get("kind") == "mv"}
            for key, val in br.items():
                if not val or val == "none":
                    continue
                kind_v: BuiltinRegulatorKind = "explicit_inner_pi" if val is True else str(val)  # type: ignore[assignment]
                if isinstance(key, int) and 0 <= key < len(plant.ws) and plant.ws[key].get("kind") == "mv":
                    detected[key] = kind_v
                elif isinstance(key, str) and key in name_to_w:
                    detected[name_to_w[key]] = kind_v

    # 3. Structural ODE graph analysis for explicit PI loops (`der(I) = e * aw_gate`, `raw = bias + Kp*e + Ki*I`)
    g = getattr(plant, "g", None)
    rhs_map = getattr(plant, "rhs", None)
    xs = getattr(plant, "xs", ())
    ws = getattr(plant, "ws", ())
    if g is None or not isinstance(rhs_map, Mapping) or not xs or not ws:
        return detected

    nodes = g.nodes
    n_nodes = len(nodes)
    w_deps: list[frozenset[int]] = [frozenset()] * n_nodes
    x_deps: list[frozenset[int]] = [frozenset()] * n_nodes
    has_step_dep: list[bool] = [False] * n_nodes

    for nid, nd in enumerate(nodes):
        op = nd[0]
        if op == "in":
            if nd[1] == "w":
                w_deps[nid] = frozenset((int(nd[2]),))
            elif nd[1] == "x":
                x_deps[nid] = frozenset((int(nd[2]),))
        elif op == "lin":
            wd: set[int] = set()
            xd: set[int] = set()
            hs = False
            for _, child in nd[2]:
                wd.update(w_deps[child])
                xd.update(x_deps[child])
                hs = hs or has_step_dep[child]
            w_deps[nid] = frozenset(wd)
            x_deps[nid] = frozenset(xd)
            has_step_dep[nid] = hs
        elif op in ("mul", "div"):
            a, b = nd[1], nd[2]
            w_deps[nid] = w_deps[a] | w_deps[b]
            x_deps[nid] = x_deps[a] | x_deps[b]
            has_step_dep[nid] = has_step_dep[a] or has_step_dep[b]
        else:
            a = nd[1]
            w_deps[nid] = w_deps[a]
            x_deps[nid] = x_deps[a]
            has_step_dep[nid] = has_step_dep[a] or (op == "step")

    def _linear_coeffs(nid: int) -> dict[tuple[str, int], float]:
        """Extract direct linear leaf coefficients of a `lin` node (one level of linear flattening)."""
        nd = nodes[nid]
        if nd[0] == "in":
            return {(str(nd[1]), int(nd[2])): 1.0}
        if nd[0] != "lin":
            return {}
        out: dict[tuple[str, int], float] = {}
        for coef, ch in nd[2]:
            c_nd = nodes[ch]
            if c_nd[0] == "in":
                key = (str(c_nd[1]), int(c_nd[2]))
                out[key] = out.get(key, 0.0) + float(coef)
            elif c_nd[0] == "lin":
                for c2, ch2 in c_nd[2]:
                    c2_nd = nodes[ch2]
                    if c2_nd[0] == "in":
                        key = (str(c2_nd[1]), int(c2_nd[2]))
                        out[key] = out.get(key, 0.0) + float(coef) * float(c2)
        return out

    def _extract_error_node(nid: int, integ_x_idx: int) -> Optional[tuple[int, float, int]]:
        """Peel scalar linear wrappers & anti-windup step gates from `der(x_I)` to find `(w_mv_idx, c_w, err_nid)`."""
        nd = nodes[nid]
        if nd[0] == "mul":
            a, b = nd[1], nd[2]
            # Prefer non-step-gated factor as error candidate
            if has_step_dep[b] and not has_step_dep[a]:
                return _extract_error_node(a, integ_x_idx)
            if has_step_dep[a] and not has_step_dep[b]:
                return _extract_error_node(b, integ_x_idx)
            r = _extract_error_node(a, integ_x_idx)
            return r if r is not None else _extract_error_node(b, integ_x_idx)
        if nd[0] == "lin":
            if len(nd[2]) == 1 and abs(float(nd[1])) < 1e-12:
                return _extract_error_node(nd[2][0][1], integ_x_idx)
            # An error signal `e = c_w * mv - c_pv * pv` must:
            # - depend on exactly one MV input `w_mv` linearly with non-zero coeff,
            # - depend on at least one process state `x_pv != integ_x_idx`,
            # - NOT depend linearly on `integ_x_idx` (otherwise it's a first-order lag, not an integrator!).
            if integ_x_idx in x_deps[nid]:
                return None
            if not (x_deps[nid] - {integ_x_idx}):
                return None
            coeffs = _linear_coeffs(nid)
            mv_terms = [
                (idx, coef)
                for (kind, idx), coef in coeffs.items()
                if kind == "w" and idx < len(ws) and ws[idx].get("kind") == "mv" and abs(coef) > 1e-12
            ]
            if len(mv_terms) != 1:
                return None
            w_i, cw = mv_terms[0]
            # Check that at least one non-integrator state term has opposite sign OR a non-trivial state expression subtracts from mv
            x_terms = [(idx, coef) for (kind, idx), coef in coeffs.items() if kind == "x" and idx != integ_x_idx]
            if x_terms:
                if any(cw * cx < 0.0 for _, cx in x_terms):
                    return (w_i, cw, nid)
                return None
            # Derived PV expression (e.g., `mv - expr(x)`): check there is a term with state deps and no `w_i` dep
            has_pv_sub = any(
                (x_deps[ch] - {integ_x_idx}) and (w_i not in w_deps[ch])
                for _, ch in nd[2]
            )
            if has_pv_sub:
                return (w_i, cw, nid)
        return None

    # Precompute all `lin` nodes that combine an integrator state `x_I` with an MV (proportional + integral law)
    pi_sum_nodes: list[tuple[int, dict[tuple[str, int], float], frozenset[int], frozenset[int]]] = []
    for nid, nd in enumerate(nodes):
        if nd[0] == "lin" and len(nd[2]) >= 2 and x_deps[nid] and w_deps[nid]:
            pi_sum_nodes.append((nid, _linear_coeffs(nid), x_deps[nid], w_deps[nid]))

    for s_idx in range(len(xs)):
        if s_idx not in rhs_map:
            continue
        err_info = _extract_error_node(int(rhs_map[s_idx]), s_idx)
        if err_info is None:
            continue
        w_i, cw_err, err_nid = err_info
        if w_i in detected:
            continue
        # Verify `x_s` is actually used in a P+I controller sum alongside `w_i` (with consistent sign)
        for sum_nid, coeffs, xd, wd in pi_sum_nodes:
            if s_idx not in xd or w_i not in wd:
                continue
            ci = coeffs.get(("x", s_idx), 0.0)
            cw_sum = coeffs.get(("w", w_i), 0.0)
            if abs(ci) > 1e-12 and abs(cw_sum) > 1e-12:
                # Same control action direction for P and I: sign(cw_sum / cw_err) == sign(ci)
                if (cw_sum * cw_err) * ci > 0.0:
                    detected[w_i] = "explicit_inner_pi"
                    break
            elif abs(ci) > 1e-12:
                # Check if `err_nid` appears directly as a child term in `sum_nid`
                for coef_t, ch_t in nodes[sum_nid][2]:
                    if ch_t == err_nid and (float(coef_t) * ci > 0.0):
                        detected[w_i] = "explicit_inner_pi"
                        break
                if w_i in detected:
                    break
    return detected


def _resolve_override_builtin(
    override: Any,
    *,
    unit_idx: int,
    port_idx: int,
    port_name: str,
) -> Optional[BuiltinRegulatorKind]:
    if override is None:
        return None
    if isinstance(override, Mapping):
        for key in ((unit_idx, port_idx), (unit_idx, port_name), port_idx, port_name):
            if key in override:
                v = override[key]
                if v is False or v is None or v == "none":
                    return "none"
                if v is True or v == "explicit_inner_pi":
                    return "explicit_inner_pi"
                raise ValueError(f"Unsupported builtin_regulator_kind={v!r}; expected one of {BUILTIN_REGULATOR_KINDS}")
        return None
    if isinstance(override, (set, frozenset, list, tuple)):
        if (unit_idx, port_idx) in override or (unit_idx, port_name) in override or port_idx in override or port_name in override:
            return "explicit_inner_pi"
        return None
    raise TypeError(f"Unsupported builtin_regulators specification of type {type(override).__name__}")


def inspect_batch_port_capabilities(
    batch: ProcessBatch,
    *,
    builtin_regulators: Optional[Any] = None,
) -> tuple[tuple[PortCapability, ...], ...]:
    """Inspect actuator port capabilities for EVERY unit `(B, nmv)` in any `ProcessBatch`.

    Works uniformly across linear/prior batches, single-loop plants, dual-loop shared supply,
    mechanistic plants with built-in inner regulators (e.g. `excstr.Tsp`), and large compositional
    networks (e.g. 13-port `header` 6-zone ring) with ZERO plant-name branching.
    """
    n = batch.n
    nmv = batch.nmv
    ncv = batch.ncv

    # Map each `(unit_idx, mv_idx)` to built-in regulator detection & optional port metadata from attached MechGroups
    mech_builtin: dict[tuple[int, int], BuiltinRegulatorKind] = {}
    mech_port_meta: dict[tuple[int, int], dict[str, Any]] = {}
    plant_cache: dict[int, dict[int, BuiltinRegulatorKind]] = {}
    plant_meta_cache: dict[int, dict[int, dict[str, Any]]] = {}
    for g in batch.mech_groups:
        idx_list = g.idx.detach().cpu().tolist()
        chan_list = g.chan.detach().cpu().tolist()
        pid_list = g.m.pid.detach().cpu().tolist() if hasattr(g.m, "pid") else [0] * len(idx_list)
        for loc_i, unit_i in enumerate(idx_list):
            p_obj = g.m.plants[int(pid_list[loc_i])]
            p_key = id(p_obj)
            if p_key not in plant_cache:
                plant_cache[p_key] = _detect_plant_builtin_regulators(p_obj)
                plant_meta_cache[p_key] = _extract_plant_port_meta(p_obj)
            p_det = plant_cache[p_key]
            p_pm = plant_meta_cache[p_key]
            row_chan = chan_list[loc_i]
            for w_idx, kind in p_det.items():
                if w_idx < len(row_chan):
                    ch_slot = int(row_chan[w_idx])
                    if 0 <= ch_slot < nmv:
                        mech_builtin[(int(unit_i), ch_slot)] = kind
            for w_idx, pinfo in p_pm.items():
                if w_idx < len(row_chan):
                    ch_slot = int(row_chan[w_idx])
                    if 0 <= ch_slot < nmv:
                        mech_port_meta[(int(unit_i), ch_slot)] = pinfo

    unit_mv_names = batch.meta.get("unit_mv_names")
    unit_mv_units = batch.meta.get("unit_mv_units")
    unit_plant_names = batch.meta.get("unit_plant_names") or batch.meta.get("plant_names")
    unit_dev_ids = batch.meta.get("unit_mv_device_ids")
    shared_mv_units = batch.meta.get("mv_units")
    meta_builtin = batch.meta.get("builtin_regulators")
    unit_mv_writable = batch.meta.get("unit_mv_writable")

    mvm_cpu = (batch.c["mvm"] > 0).detach().cpu()
    prc_cpu = ((batch.c["prc"] > 0) & (batch.c["rowm"] > 0)).detach().cpu()
    link_cpu = (batch.c["link"] > 0).detach().cpu() if "link" in batch.c else None
    slew_cpu = batch.c["slew"].detach().cpu() if "slew" in batch.c else torch.ones((n, nmv))
    t0 = batch.task(batch.seg_at(0), 0)
    ulo_cpu = t0["ulo"].detach().cpu() if "ulo" in t0 else torch.zeros((n, nmv))
    uhi_cpu = t0["uhi"].detach().cpu() if "uhi" in t0 else torch.ones((n, nmv))

    def _meta_writable(u_i: int, j_i: int) -> bool:
        if unit_mv_writable is None:
            return True
        if isinstance(unit_mv_writable, torch.Tensor):
            if unit_mv_writable.ndim == 2 and tuple(unit_mv_writable.shape) == (n, nmv):
                return bool(unit_mv_writable[u_i, j_i].item())
            if unit_mv_writable.ndim == 1 and int(unit_mv_writable.shape[0]) == nmv:
                return bool(unit_mv_writable[j_i].item())
            return True
        if isinstance(unit_mv_writable, (list, tuple)) and len(unit_mv_writable) == n:
            row_w = unit_mv_writable[u_i]
            if isinstance(row_w, (list, tuple)) and len(row_w) == nmv:
                return bool(row_w[j_i])
        return True

    all_caps: list[tuple[PortCapability, ...]] = []
    for u in range(n):
        if isinstance(unit_mv_names, (list, tuple)) and len(unit_mv_names) == n and len(unit_mv_names[u]) == nmv:
            mnames_u = tuple(str(x) for x in unit_mv_names[u])
        else:
            mnames_u = tuple(str(x) for x in batch.mv_names)

        if isinstance(unit_mv_units, (list, tuple)) and len(unit_mv_units) == n and len(unit_mv_units[u]) == nmv:
            munits_u = tuple(str(x) for x in unit_mv_units[u])
        elif isinstance(shared_mv_units, (list, tuple)) and len(shared_mv_units) == nmv:
            munits_u = tuple(str(x) for x in shared_mv_units)
        else:
            munits_u = ("",) * nmv

        plant_tag = (
            str(unit_plant_names[u])
            if isinstance(unit_plant_names, (list, tuple)) and len(unit_plant_names) == n
            else "plant"
        )
        active_pvs = [r for r in range(ncv) if bool(prc_cpu[u, r].item())]

        u_caps: list[PortCapability] = []
        for j in range(nmv):
            pname = mnames_u[j]
            pinfo = mech_port_meta.get((u, j), {})
            punit = munits_u[j] if munits_u[j] else str(pinfo.get("unit", ""))
            if isinstance(unit_dev_ids, (list, tuple)) and len(unit_dev_ids) == n and len(unit_dev_ids[u]) == nmv:
                dev_id = str(unit_dev_ids[u][j])
            else:
                dev_id = f"{plant_tag}:mv{j}:{pname}"

            # Precedence: caller override > batch.meta['builtin_regulators'] > symbolic Plant introspection / port_capabilities
            reg_kind: BuiltinRegulatorKind = "none"
            ov_call = _resolve_override_builtin(builtin_regulators, unit_idx=u, port_idx=j, port_name=pname)
            explicit_cap_raw = pinfo.get("device_capability")
            explicit_impl_raw = pinfo.get("inner_loop_impl")
            if explicit_cap_raw is not None and explicit_cap_raw not in DEVICE_CAPABILITIES:
                raise ValueError(
                    f"Unsupported device_capability={explicit_cap_raw!r}; expected one of {DEVICE_CAPABILITIES}"
                )
            if explicit_impl_raw is not None and explicit_impl_raw not in INNER_LOOP_IMPLS:
                raise ValueError(
                    f"Unsupported inner_loop_impl={explicit_impl_raw!r}; expected one of {INNER_LOOP_IMPLS}"
                )

            if ov_call is not None:
                reg_kind = ov_call
            else:
                ov_meta = _resolve_override_builtin(meta_builtin, unit_idx=u, port_idx=j, port_name=pname)
                if ov_meta is not None:
                    reg_kind = ov_meta
                elif (u, j) in mech_builtin:
                    reg_kind = mech_builtin[(u, j)]
                elif explicit_cap_raw in ("native_sp_explicit_pi", "native_sp_follower", "native_sp_direct_sub"):
                    reg_kind = "explicit_inner_pi"

            has_builtin = reg_kind != "none"
            is_act = bool(mvm_cpu[u, j].item())

            # Derive separated device_capability & plant-side inner_loop_impl cleanly
            if ov_call == "none":
                dev_cap: DeviceCapability = "direct_drive"
                il_impl: InnerLoopImpl = "none"
            elif has_builtin:
                if explicit_cap_raw in ("native_sp_explicit_pi", "native_sp_follower", "native_sp_direct_sub"):
                    dev_cap = explicit_cap_raw  # type: ignore[assignment]
                else:
                    dev_cap = "native_sp_explicit_pi"
                if explicit_impl_raw in (
                    "plant_builtin_explicit_pi",
                    "plant_builtin_follower",
                    "plant_builtin_direct_sub",
                ):
                    il_impl = explicit_impl_raw  # type: ignore[assignment]
                else:
                    il_impl = _device_cap_to_inner_loop_impl(dev_cap)
            else:
                if explicit_cap_raw in ("direct_drive", "unknown"):
                    dev_cap = explicit_cap_raw  # type: ignore[assignment]
                else:
                    dev_cap = "direct_drive"
                il_impl = "none"

            geom_writable = (
                is_act
                and (float(uhi_cpu[u, j].item()) > float(ulo_cpu[u, j].item()) + 1e-9)
                and (float(slew_cpu[u, j].item()) > 1e-9)
            )
            plant_writable = bool(pinfo.get("writable", True))
            has_wa = bool(geom_writable and plant_writable and _meta_writable(u, j))

            if has_builtin or not is_act:
                elig: tuple[int, ...] = ()
            else:
                # Place paired process CV(s) first, then all remaining active process CVs
                paired = (
                    [r for r in active_pvs if bool(link_cpu[u, r, j].item())]
                    if link_cpu is not None
                    else []
                )
                rest = [r for r in active_pvs if r not in paired]
                elig = tuple(paired + rest)

            u_caps.append(
                PortCapability(
                    port_idx=j,
                    port_name=pname,
                    physical_device_id=dev_id,
                    unit=punit,
                    has_builtin_regulator=has_builtin,
                    builtin_regulator_kind=reg_kind,
                    eligible_inner_pvs=elig,
                    active=is_act,
                    unit_idx=u,
                    has_write_auth=has_wa,
                    device_capability=dev_cap,
                    inner_loop_impl=il_impl,
                )
            )
        all_caps.append(tuple(u_caps))
    return tuple(all_caps)


def inspect_plant_port_capabilities(
    batch: ProcessBatch,
    *,
    builtin_regulators: Optional[Any] = None,
    episode: int = 0,
) -> tuple[PortCapability, ...]:
    """Inspect actuator port capabilities for episode `episode` (default 0) of any `ProcessBatch`."""
    ep = int(episode)
    if ep < 0:
        ep += batch.n
    if ep < 0 or ep >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")
    return inspect_batch_port_capabilities(batch, builtin_regulators=builtin_regulators)[ep]


# ----------------------------------------------------------------------
# Declarative Channel Wiring Spec & Compiled Vectorized Wiring
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ChannelWiringSpec:
    """Per-channel declarative physical wiring configuration."""

    mv_idx: Optional[int] = None
    physical_device_id: str = ""
    write_tag: str = ""
    write_unit: str = ""
    role: WiringRole = "direct_actuator"
    period_ticks: int = 1
    delay_ticks: int = 0
    readback_source: ReadbackSource = "actuator_pos"
    fallback_on_remote_loss: RemoteLossFallback = "inner_auto"
    inner_pv_idx: Optional[int] = None
    kp: float = 0.0
    ti: float = 1e9
    anti_windup: bool = True
    linked_group_id: Optional[str] = None
    expose_role_to_policy: bool = True
    initial_sp: Optional[float] = None
    initial_remote_auth: bool = True
    initial_local_manual: bool = False
    sp_lo: Optional[float] = None
    sp_hi: Optional[float] = None
    write_offset: float = 0.0
    write_scale: float = 1.0
    mv_name: Optional[str] = None
    inner_pv_name: Optional[str] = None
    zero_delta_policy: ZeroDeltaPolicy = "no_send"
    in_flight_policy: InFlightPolicy = "ordered_pipelined"
    ack_timeout_ticks: Optional[int] = None
    prior_direction_certified: bool = False
    certified_gain_sign: Optional[float] = None
    prior_direction_disclosed: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.role not in ROLE_TO_ID:
            raise ValueError(f"Unsupported role={self.role!r}; expected one of {ROLE_NAMES}")
        if self.readback_source not in READBACK_TO_ID:
            raise ValueError(f"Unsupported readback_source={self.readback_source!r}; expected one of {READBACK_NAMES}")
        if self.fallback_on_remote_loss not in FALLBACK_TO_ID:
            raise ValueError(
                f"Unsupported fallback_on_remote_loss={self.fallback_on_remote_loss!r}; expected one of {FALLBACK_NAMES}"
            )
        if self.zero_delta_policy not in ZERO_DELTA_TO_ID:
            raise ValueError(
                f"Unsupported zero_delta_policy={self.zero_delta_policy!r}; expected one of {ZERO_DELTA_NAMES}"
            )
        if self.in_flight_policy not in IN_FLIGHT_POLICY_TO_ID:
            raise ValueError(
                f"Unsupported in_flight_policy={self.in_flight_policy!r}; expected one of {IN_FLIGHT_POLICY_NAMES}"
            )
        if self.prior_direction_disclosed is not None and not isinstance(self.prior_direction_disclosed, bool):
            raise ValueError(
                f"prior_direction_disclosed must be None or bool, got {self.prior_direction_disclosed!r}"
            )
        if self.ack_timeout_ticks is not None and (
            isinstance(self.ack_timeout_ticks, bool) or int(self.ack_timeout_ticks) < 0
        ):
            raise ValueError(
                f"ack_timeout_ticks must be None or a non-negative integer, got {self.ack_timeout_ticks!r}"
            )
        if self.mv_idx is None and (self.mv_name is None or not str(self.mv_name).strip()):
            raise ValueError("ChannelWiringSpec requires either mv_idx or a non-empty mv_name")
        if self.mv_idx is not None and int(self.mv_idx) < 0:
            raise ValueError(f"mv_idx must be >= 0, got {self.mv_idx}")
        if self.mv_name is not None and not str(self.mv_name).strip():
            raise ValueError("mv_name must be None or a non-empty string")
        if not str(self.physical_device_id).strip():
            raise ValueError("physical_device_id must be a non-empty string")
        if not str(self.write_tag).strip():
            raise ValueError("write_tag must be a non-empty string")
        if int(self.period_ticks) < 1:
            raise ValueError(f"period_ticks must be >= 1, got {self.period_ticks}")
        if int(self.delay_ticks) < 0:
            raise ValueError(f"delay_ticks must be >= 0, got {self.delay_ticks}")
        if self.linked_group_id is not None and not str(self.linked_group_id).strip():
            raise ValueError("linked_group_id must be None or a non-empty string")
        if not math.isfinite(float(self.kp)):
            raise ValueError(f"kp must be finite, got {self.kp}")
        if not math.isfinite(float(self.ti)) or float(self.ti) <= 0.0:
            raise ValueError(f"ti must be finite and > 0, got {self.ti}")
        if not math.isfinite(float(self.write_offset)):
            raise ValueError(f"write_offset must be finite, got {self.write_offset}")
        if not math.isfinite(float(self.write_scale)) or float(self.write_scale) <= 0.0:
            raise ValueError(f"write_scale must be finite and > 0, got {self.write_scale}")
        if self.inner_pv_idx is not None and int(self.inner_pv_idx) < 0:
            raise ValueError(f"inner_pv_idx must be >= 0, got {self.inner_pv_idx}")
        if self.inner_pv_name is not None and not str(self.inner_pv_name).strip():
            raise ValueError("inner_pv_name must be None or a non-empty string")
        if self.role == "outer_pi_sp":
            has_pv_idx = self.inner_pv_idx is not None and int(self.inner_pv_idx) >= 0
            has_pv_name = self.inner_pv_name is not None and bool(str(self.inner_pv_name).strip())
            if not (has_pv_idx or has_pv_name):
                raise ValueError(
                    f"outer_pi_sp requires a non-negative integer inner_pv_idx or non-empty inner_pv_name, "
                    f"got inner_pv_idx={self.inner_pv_idx!r}, inner_pv_name={self.inner_pv_name!r}"
                )
        if self.sp_lo is not None and self.sp_hi is not None and float(self.sp_lo) > float(self.sp_hi):
            raise ValueError(f"sp_lo ({self.sp_lo}) must be <= sp_hi ({self.sp_hi})")
        if self.certified_gain_sign is not None:
            cs = float(self.certified_gain_sign)
            if (not math.isfinite(cs)) or (cs not in (-1.0, 0.0, 1.0)):
                raise ValueError(
                    f"certified_gain_sign must be None or one of (-1.0, 0.0, 1.0), got {self.certified_gain_sign!r}"
                )
        if self.prior_direction_certified:
            if self.role == "unknown":
                raise ValueError("Cannot certify write-point prior direction on role='unknown'")
            if self.role == "outer_pi_sp":
                if self.certified_gain_sign is None or float(self.certified_gain_sign) not in (-1.0, 1.0):
                    raise ValueError(
                        "prior_direction_certified=True on role='outer_pi_sp' requires explicit "
                        f"certified_gain_sign in (-1.0, 1.0), got {self.certified_gain_sign!r}"
                    )


@dataclass(frozen=True)
class WritePointPrior:
    """First-class write-point -> primary CV steady-state direction verification receipt.

    Explicitly separates:
      - `bare_actuator_sign`    : open-loop sign(d y_prim / d u_j) in {-1, 0, +1}
      - `inner_pid_action_sign` : inner-loop PI action sign(kp) in {-1, 0, +1} on `outer_pi_sp` (0.0 otherwise)
      - `inner_loop_plant_sign` : open-loop sign(d y_in / d u_j) in {-1, 0, +1} on `outer_pi_sp` (0.0 otherwise)
      - `write_point_sign`      : TRUE closed-loop steady-state sign(d y_prim / d w_j) in {-1, 0, +1}

    Algebraic proof from `step_wired`:
      For `outer_pi_sp` with `write_scale > 0`, raising write-point `w_j` raises `effective_sp` `sp_j`.
      The inner PI runs `err = sp_j - y_in`, `u_pi = I + kp * err`, `dI = (kp/ti)*dt*err`.
      Negative-feedback inner-loop stability holds iff `kp * G_in > 0` where `G_in = d y_in / d u_j`.
      At steady state, raising `sp_j` drives `y_in` up (`dy_in/dsp_j > 0`), driving valve `u_j` in
      direction `sign(G_in) = sign(kp)`, which moves outer primary CV `y_prim` in direction:
          `sign(d y_prim / d w_j) = sign(G_out) * sign(G_in) = bare_actuator_sign * inner_loop_plant_sign`
      (generalized to `sign((K_{:,O} @ inv(K_{I,O}))[r_prim, j])` under coupled multi-loop closure).
      Crucially, `write_point_sign` is STRICTLY distinct from `inner_pid_action_sign`: e.g., feed and
      discharge flow PIDs on a tank can BOTH be direct-acting (`inner_pid_action_sign = +1`), yet
      raising feed SP raises level (`+1`) while raising discharge SP lowers level (`-1`).
    """

    mv_idx: int
    primary_cv_idx: Optional[int]
    inner_pv_idx: Optional[int]
    role: WiringRole
    bare_actuator_sign: float
    inner_pid_action_sign: float
    inner_loop_plant_sign: float
    inner_loop_stabilizing: bool
    write_point_sign: float
    certified: bool
    provenance: PriorProvenance
    provenance_id: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sign_nonzero(val: float, tol: float = 1e-12) -> float:
    if (not math.isfinite(val)) or abs(val) <= tol:
        return 0.0
    return 1.0 if val > 0.0 else -1.0


@torch.no_grad()
def derive_write_point_prior(
    batch: ProcessBatch,
    episode: int,
    mv_idx: int,
    channel_spec: Optional[ChannelWiringSpec] = None,
    *,
    P0: Optional[Mapping[str, torch.Tensor]] = None,
    check_mimo_closed_loop: bool = True,
    unit_channels: Optional[Sequence[ChannelWiringSpec]] = None,
) -> WritePointPrior:
    """Compute the exact algebraic `WritePointPrior` for `(episode, mv_idx)` from plant gains and inner PI law.

    Coupled multi-inner-loop closure (default `check_mimo_closed_loop=True`):
      - Whenever `unit_channels` (or `batch.wiring_spec.channel_specs[episode]`) contains >1 active
        `outer_pi_sp` inner loop, solves the exact coupled steady-state closed-loop linear system
        `K_{I,O} du_O = e_j`, `g_cl = K_{r_prim, O} @ du_O`.
      - Whenever evidence is incomplete (coupled active MVs without full `unit_channels` or with
        `role='unknown'`), the inner matrix `K_{I,O}` is singular/ill-conditioned (e.g. duplicate/
        identical inner rows), coupled integral stability fails (`Re(eig(K_{I,O} diag(kp/ti))) <= 0`),
        `psign == 0.0`, or solved `|g_cl|` is ambiguous/near-zero, STRICTLY returns unknown
        (`write_point_sign=0.0, certified=False`) — NEVER falling back to single-loop product!
    """
    from hflash.core.linear_kernel import CURVE_GAIN_REVERSAL

    u = int(episode)
    if u < 0:
        u += batch.n
    if u < 0 or u >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")
    j = int(mv_idx)
    if j < 0 or j >= batch.nmv:
        raise IndexError(f"mv_idx={mv_idx} out of range for batch.nmv={batch.nmv}")

    c = batch.c
    mvm_u = (c["mvm"][u] > 0.5).detach().cpu()
    mvm_active = bool(mvm_u[j].item())
    link_col = c["link"][u, :, j].detach().cpu()
    primary_cv_idx: Optional[int] = int(link_col.argmax().item()) if bool((link_col > 0.5).any().item()) else None

    P_eff = P0 if P0 is not None else batch.params(batch.seg_at(0), 0)
    K_u = P_eff["K"][u].detach().cpu()
    ck_u = c["curve_kind"][u].detach().cpu() if "curve_kind" in c else None
    integ_u = (c["integ"][u] > 0.5).detach().cpu() if "integ" in c else None

    def _is_non_monotone_row(r_i: int) -> bool:
        return ck_u is not None and int(ck_u[r_i].item()) == CURVE_GAIN_REVERSAL

    def _is_integrating_row(r_i: int) -> bool:
        return integ_u is not None and bool(integ_u[r_i].item())

    # 1. Bare actuator -> primary CV sign (respects non-monotone gain_reversal folds and mech K_op via c["psign"])
    if (not mvm_active) or (primary_cv_idx is None) or _is_non_monotone_row(primary_cv_idx):
        bare_sign = 0.0
    elif "psign" in c:
        bare_sign = _sign_nonzero(float(c["psign"][u, j].detach().cpu().item()))
    else:
        bare_sign = _sign_nonzero(float(K_u[primary_cv_idx, j].item()))

    # 2. Unwired bare actuator case
    if channel_spec is None:
        prov_id = PRIOR_PROV_BARE_ACTUATOR if bare_sign != 0.0 else PRIOR_PROV_UNKNOWN
        return WritePointPrior(
            mv_idx=j,
            primary_cv_idx=primary_cv_idx,
            inner_pv_idx=None,
            role="direct_actuator",
            bare_actuator_sign=bare_sign,
            inner_pid_action_sign=0.0,
            inner_loop_plant_sign=0.0,
            inner_loop_stabilizing=True,
            write_point_sign=bare_sign,
            certified=(bare_sign != 0.0),
            provenance=PRIOR_PROVENANCE_NAMES[prov_id],  # type: ignore[arg-type]
            provenance_id=prov_id,
        )

    role = channel_spec.role
    prov_id, wp_known_cfg, _ = _resolve_channel_prior_provenance(channel_spec)
    w_scale_pos = float(channel_spec.write_scale) > 0.0

    if role in ("direct_actuator", "built_in_sp"):
        wp_sign = bare_sign if w_scale_pos else 0.0
        certified = bool(wp_known_cfg and (wp_sign != 0.0))
        eff_prov = prov_id if certified else (PRIOR_PROV_UNKNOWN if wp_sign == 0.0 else prov_id)
        return WritePointPrior(
            mv_idx=j,
            primary_cv_idx=primary_cv_idx,
            inner_pv_idx=None,
            role=role,
            bare_actuator_sign=bare_sign,
            inner_pid_action_sign=0.0,
            inner_loop_plant_sign=0.0,
            inner_loop_stabilizing=True,
            write_point_sign=wp_sign,
            certified=certified,
            provenance=PRIOR_PROVENANCE_NAMES[eff_prov],  # type: ignore[arg-type]
            provenance_id=eff_prov,
        )

    if role == "unknown":
        return WritePointPrior(
            mv_idx=j,
            primary_cv_idx=primary_cv_idx,
            inner_pv_idx=None,
            role="unknown",
            bare_actuator_sign=bare_sign,
            inner_pid_action_sign=0.0,
            inner_loop_plant_sign=0.0,
            inner_loop_stabilizing=False,
            write_point_sign=0.0,
            certified=False,
            provenance="unknown_write_point_direction",
            provenance_id=PRIOR_PROV_UNKNOWN,
        )

    # 3. role == "outer_pi_sp": derive TRUE closed-loop steady-state sign(d y_prim / d w_j)
    r_in = int(channel_spec.inner_pv_idx) if channel_spec.inner_pv_idx is not None else -1
    pid_action_sign = _sign_nonzero(float(channel_spec.kp))
    if r_in < 0 or r_in >= batch.ncv or _is_non_monotone_row(r_in):
        in_plant_sign = 0.0
    elif primary_cv_idx is not None and r_in == primary_cv_idx and bare_sign != 0.0:
        in_plant_sign = bare_sign
    else:
        in_plant_sign = _sign_nonzero(float(K_u[r_in, j].item()))

    stabilizing = bool((pid_action_sign != 0.0) and (in_plant_sign != 0.0) and (pid_action_sign * in_plant_sign > 0.0))

    # NEVER certify psign == 0.0 / non-monotone / invalid inner loop / negative write_scale
    if (not mvm_active) or (primary_cv_idx is None) or (bare_sign == 0.0) or (not w_scale_pos) or (not stabilizing):
        return WritePointPrior(
            mv_idx=j,
            primary_cv_idx=primary_cv_idx,
            inner_pv_idx=r_in if r_in >= 0 else None,
            role="outer_pi_sp",
            bare_actuator_sign=bare_sign,
            inner_pid_action_sign=pid_action_sign,
            inner_loop_plant_sign=in_plant_sign,
            inner_loop_stabilizing=stabilizing,
            write_point_sign=0.0,
            certified=False,
            provenance=PRIOR_PROVENANCE_NAMES[prov_id],  # type: ignore[arg-type]
            provenance_id=prov_id,
        )

    # Resolve full unit channel specs (explicit argument takes precedence over attached batch.wiring_spec)
    eff_unit_channels: Optional[tuple[ChannelWiringSpec, ...]] = None
    if unit_channels is not None:
        eff_unit_channels = tuple(unit_channels)
    elif batch.wiring_spec is not None:
        eff_unit_channels = batch.wiring_spec.channel_specs[u]

    active_mvs = [m_i for m_i in range(batch.nmv) if bool(mvm_u[m_i].item())]

    if not check_mimo_closed_loop:
        wp_sign = float(bare_sign * in_plant_sign)
    elif eff_unit_channels is None:
        # Incomplete multi-loop evidence check: if any OTHER active MV couples into r_in or primary_cv_idx,
        # we cannot know whether it closes an additional inner PI loop -> strictly return unknown (0.0).
        has_unmodeled_coupling = any(
            m_i != j
            and (
                abs(float(K_u[r_in, m_i].item())) > 1e-12
                or abs(float(K_u[primary_cv_idx, m_i].item())) > 1e-12
            )
            for m_i in active_mvs
        )
        if has_unmodeled_coupling:
            wp_sign = 0.0
        elif _is_integrating_row(r_in) and r_in != primary_cv_idx:
            wp_sign = 0.0
        else:
            wp_sign = float(bare_sign * in_plant_sign)
    else:
        # Map every active MV to its declared ChannelWiringSpec (using `channel_spec` for slot `j`)
        ch_by_mv: dict[int, ChannelWiringSpec] = {}
        for idx_pos, ch_m in enumerate(eff_unit_channels):
            m_slot = int(ch_m.mv_idx) if ch_m.mv_idx is not None else idx_pos
            if 0 <= m_slot < batch.nmv:
                ch_by_mv[m_slot] = ch_m
        ch_by_mv[j] = channel_spec

        # Check completeness: any active MV missing or role='unknown' with nonzero coupling makes closed-loop unknown
        incomplete_coupled = False
        outer_chs: list[tuple[int, ChannelWiringSpec]] = []
        for m_i in active_mvs:
            ch_m = ch_by_mv.get(m_i)
            if ch_m is None or ch_m.role == "unknown":
                if m_i == j or (
                    abs(float(K_u[r_in, m_i].item())) > 1e-12
                    or abs(float(K_u[primary_cv_idx, m_i].item())) > 1e-12
                ):
                    incomplete_coupled = True
                    break
            elif ch_m.role == "outer_pi_sp":
                outer_chs.append((m_i, ch_m))

        if incomplete_coupled:
            wp_sign = 0.0
        elif len(outer_chs) <= 1:
            # Single closed inner PI loop (all other active MVs are open-loop direct_actuator / built_in_sp)
            if _is_integrating_row(r_in) and r_in != primary_cv_idx:
                wp_sign = 0.0
            else:
                wp_sign = float(bare_sign * in_plant_sign)
        else:
            # Coupled multi-inner-loop system (>= 2 active outer_pi_sp loops):
            # Strictly solve K_{I, O} du_O = e_j; NEVER fall back to single-loop product on failure!
            wp_sign = 0.0
            coupled_valid = True
            mv_cols: list[int] = []
            pv_rows: list[int] = []
            ki_vals: list[float] = []
            seen_pvs: set[int] = set()

            for m_i, ch_m in outer_chs:
                m_pv = int(ch_m.inner_pv_idx) if ch_m.inner_pv_idx is not None else -1
                if (
                    m_pv < 0
                    or m_pv >= batch.ncv
                    or _is_non_monotone_row(m_pv)
                    or (m_pv in seen_pvs)
                ):
                    # Missing/invalid/non-monotone or DUPLICATE inner PV (singular!) -> unknown
                    coupled_valid = False
                    break
                kp_m = float(ch_m.kp)
                ti_m = float(ch_m.ti)
                if (not math.isfinite(kp_m)) or (not math.isfinite(ti_m)) or kp_m == 0.0 or ti_m <= 0.0:
                    coupled_valid = False
                    break
                seen_pvs.add(m_pv)
                mv_cols.append(m_i)
                pv_rows.append(m_pv)
                ki_vals.append(kp_m / ti_m)

            if coupled_valid and any(_is_integrating_row(rp) for rp in pv_rows) and (primary_cv_idx not in pv_rows):
                # Mixed integrating inner PV + distinct outer primary CV cannot be closed via static gain matrix
                coupled_valid = False

            if coupled_valid and (j in mv_cols):
                loc_j = mv_cols.index(j)
                K_io = K_u[pv_rows][:, mv_cols].to(torch.float64)
                K_out_o = K_u[primary_cv_idx, mv_cols].to(torch.float64)
                ki_vec = torch.tensor(ki_vals, dtype=torch.float64)
                if bool(torch.isfinite(K_io).all().item()) and bool(torch.isfinite(K_out_o).all().item()):
                    try:
                        sv = torch.linalg.svdvals(K_io)
                        min_sv = float(sv[-1].item())
                        max_sv = float(sv[0].item())
                        if min_sv > 1e-6 and (max_sv / min_sv) < 1e4:
                            # Integral closed-loop stability: d(y_I)/dt = -(K_{I,O} diag(kp/ti)) (y_I - sp_I)
                            J_int = K_io * ki_vec[None, :]
                            eigs = torch.linalg.eigvals(J_int)
                            if float(eigs.real.min().item()) > 1e-9:
                                e_j = torch.zeros(len(mv_cols), dtype=torch.float64)
                                e_j[loc_j] = 1.0
                                u_col = torch.linalg.solve(K_io, e_j)
                                g_cl = float(torch.dot(K_out_o, u_col).item())
                                scale_ref = float(K_out_o.norm().item() * u_col.norm().item())
                                margin = max(1e-6, 1e-3 * scale_ref)
                                if math.isfinite(g_cl) and abs(g_cl) > margin:
                                    wp_sign = 1.0 if g_cl > 0.0 else -1.0
                            else:
                                stabilizing = False
                        else:
                            stabilizing = False
                    except RuntimeError:
                        stabilizing = False
                else:
                    stabilizing = False
            else:
                stabilizing = False

    certified = bool(wp_known_cfg and (wp_sign != 0.0))
    return WritePointPrior(
        mv_idx=j,
        primary_cv_idx=primary_cv_idx,
        inner_pv_idx=r_in if r_in >= 0 else None,
        role="outer_pi_sp",
        bare_actuator_sign=bare_sign,
        inner_pid_action_sign=pid_action_sign,
        inner_loop_plant_sign=in_plant_sign,
        inner_loop_stabilizing=stabilizing,
        write_point_sign=wp_sign,
        certified=certified,
        provenance=PRIOR_PROVENANCE_NAMES[prov_id],  # type: ignore[arg-type]
        provenance_id=prov_id,
    )


@torch.no_grad()
def certify_channel_write_point_prior(
    batch: ProcessBatch,
    episode: int,
    mv_idx: int,
    channel_spec: ChannelWiringSpec,
    *,
    disclose: bool = True,
    P0: Optional[Mapping[str, torch.Tensor]] = None,
    check_mimo_closed_loop: bool = True,
    unit_channels: Optional[Sequence[ChannelWiringSpec]] = None,
) -> tuple[ChannelWiringSpec, WritePointPrior]:
    """Return `(updated_channel_spec, write_point_prior)` applying exact direction certification or withholding."""
    prior = derive_write_point_prior(
        batch,
        episode,
        mv_idx,
        channel_spec,
        P0=P0,
        check_mimo_closed_loop=check_mimo_closed_loop,
        unit_channels=unit_channels,
    )
    if not disclose:
        ch_out = replace(
            channel_spec,
            prior_direction_certified=False,
            certified_gain_sign=None,
            prior_direction_disclosed=False,
        )
        prior_out = derive_write_point_prior(
            batch,
            episode,
            mv_idx,
            ch_out,
            P0=P0,
            check_mimo_closed_loop=check_mimo_closed_loop,
            unit_channels=unit_channels,
        )
        return ch_out, prior_out

    if channel_spec.role == "outer_pi_sp":
        if prior.inner_loop_stabilizing and prior.write_point_sign in (-1.0, 1.0):
            ch_out = replace(
                channel_spec,
                prior_direction_certified=True,
                certified_gain_sign=float(prior.write_point_sign),
                prior_direction_disclosed=None,
            )
            prior_out = replace(
                prior,
                certified=True,
                provenance="outer_pi_certified_direction",
                provenance_id=PRIOR_PROV_OUTER_PI_CERTIFIED,
            )
            return ch_out, prior_out
        ch_out = replace(
            channel_spec,
            prior_direction_certified=False,
            certified_gain_sign=None,
            prior_direction_disclosed=None,
        )
        return ch_out, prior

    ch_out = replace(channel_spec, prior_direction_disclosed=None)
    return ch_out, prior


@torch.no_grad()
def certify_write_point_prior(
    batch: ProcessBatch,
    wiring_or_specs: Union["CompiledWiring", Sequence[Sequence[ChannelWiringSpec]]],
    *,
    disclose_mask: Optional[Any] = True,
    check_mimo_closed_loop: bool = True,
    builtin_regulators: Optional[Any] = None,
) -> tuple[Any, tuple[tuple[WritePointPrior, ...], ...]]:
    """Single canonical Hflash write-point direction certification authority.

    Applies exact algebraic steady-state direction certification (`derive_write_point_prior`)
    across all `(B, M)` channels of a `CompiledWiring` or per-unit `ChannelWiringSpec` grid,
    honoring a caller-provided `disclose_mask` (`True`/`None` = disclose all certifiable channels,
    `False` = withhold all, or `(B, M)` bool tensor/nested sequence).

    Guarantees:
      - NEVER certifies `psign == 0.0` (or non-monotone `gain_reversal` or non-stabilizing inner PI)
        as `+1` or `-1` (always preserves `write_point_prior_known=False, certified_gain_sign=0.0`).
      - Computes TRUE closed-loop `sign(d y_prim / d w_j) = sign(G_out) * sign(G_in)` even when
        `inner_pv_idx != primary_cv_idx` (supporting BOTH `+1.0` and `-1.0` certified `outer_pi_sp`
        write-point signs, strictly distinct from `inner_pid_action_sign`).
      - When `wiring_or_specs` is a `CompiledWiring`, returns `(recompiled_wiring, priors)` preserving
        `auth_schedule`, `readback_spec`, and all channel timing/role settings.
      - When `wiring_or_specs` is `Sequence[Sequence[ChannelWiringSpec]]`, returns
        `(certified_specs, priors)`.
    """
    is_compiled = isinstance(wiring_or_specs, CompiledWiring)
    specs_in: Sequence[Sequence[ChannelWiringSpec]] = (
        wiring_or_specs.channel_specs if is_compiled else wiring_or_specs
    )
    n, nmv = int(batch.n), int(batch.nmv)
    if len(specs_in) != n:
        raise ValueError(f"Expected {n} units in wiring_or_specs, got {len(specs_in)}")

    # Normalize disclose_mask -> (n, nmv) Python bool matrix
    if disclose_mask is None or isinstance(disclose_mask, bool):
        d_val = True if disclose_mask is None else bool(disclose_mask)
        d_grid = [[d_val] * nmv for _ in range(n)]
    elif isinstance(disclose_mask, torch.Tensor):
        dm_t = disclose_mask.detach().cpu()
        dm_b = dm_t if dm_t.dtype == torch.bool else (dm_t > 0.5)
        if dm_b.ndim == 0:
            d_grid = [[bool(dm_b.item())] * nmv for _ in range(n)]
        elif dm_b.ndim == 1 and int(dm_b.shape[0]) == nmv:
            row_b = [bool(x) for x in dm_b.tolist()]
            d_grid = [list(row_b) for _ in range(n)]
        elif dm_b.ndim == 2 and tuple(dm_b.shape) == (n, nmv):
            d_grid = [[bool(x) for x in row] for row in dm_b.tolist()]
        else:
            raise ValueError(f"disclose_mask tensor shape {tuple(dm_b.shape)} incompatible with {(n, nmv)}")
    else:
        raw_seq = list(disclose_mask)
        if len(raw_seq) == n and all(isinstance(r, (list, tuple)) and len(r) == nmv for r in raw_seq):
            d_grid = [[bool(x) for x in r] for r in raw_seq]
        elif len(raw_seq) == nmv and all(not isinstance(r, (list, tuple)) for r in raw_seq):
            row_b = [bool(x) for x in raw_seq]
            d_grid = [list(row_b) for _ in range(n)]
        else:
            raise ValueError(f"disclose_mask sequence must match shape ({n}, {nmv}) or ({nmv},)")

    P0 = batch.params(batch.seg_at(0), 0)
    out_specs: list[tuple[ChannelWiringSpec, ...]] = []
    out_priors: list[tuple[WritePointPrior, ...]] = []
    for u in range(n):
        u_chs = tuple(specs_in[u])
        if len(u_chs) != nmv:
            raise ValueError(f"Unit {u} has {len(u_chs)} channel specs, expected nmv={nmv}")
        new_u_chs: list[ChannelWiringSpec] = []
        new_u_priors: list[WritePointPrior] = []
        for j in range(nmv):
            ch_new, pr_new = certify_channel_write_point_prior(
                batch,
                u,
                j,
                u_chs[j],
                disclose=d_grid[u][j],
                P0=P0,
                check_mimo_closed_loop=check_mimo_closed_loop,
                unit_channels=u_chs,
            )
            new_u_chs.append(ch_new)
            new_u_priors.append(pr_new)
        out_specs.append(tuple(new_u_chs))
        out_priors.append(tuple(new_u_priors))

    specs_tup = tuple(out_specs)
    priors_tup = tuple(out_priors)
    if not is_compiled:
        return specs_tup, priors_tup

    w_in: CompiledWiring = wiring_or_specs
    b_recompiled = compile_wiring_recipe(
        batch,
        specs_tup,
        builtin_regulators=builtin_regulators,
        auth_schedule=w_in.auth_schedule.clone() if w_in.auth_schedule is not None else None,
        readback_spec=w_in.readback_spec.clone() if w_in.readback_spec is not None else None,
    )
    assert b_recompiled.wiring_spec is not None
    return b_recompiled.wiring_spec, priors_tup


@torch.no_grad()
def build_non_self_cascade_wiring(
    batch: ProcessBatch,
    *,
    inner_pv_map: Optional[Mapping[int, int]] = None,
    disclose_mask: Optional[Any] = True,
    kp_mag: float = 0.35,
    ti_s: float = 12.0,
    period_ticks: int = 1,
    delay_ticks: int = 0,
    in_flight_policy: InFlightPolicy = "ordered_pipelined",
    zero_delta_policy: ZeroDeltaPolicy = "no_send",
    readback_source: ReadbackSource = "sp_readback",
    expose_role_to_policy: bool = True,
    check_mimo_closed_loop: bool = True,
    builtin_regulators: Optional[Any] = None,
) -> tuple["CompiledWiring", tuple[tuple[WritePointPrior, ...], ...]]:
    """Build and canonically certify a real non-self (`inner_pv_idx != primary_cv_idx`) `outer_pi_sp` cascade wiring.

    For each active MV `j` without a built-in regulator, pairs an inner-loop PV `r_in != primary_cv_idx`
    (explicitly via `inner_pv_map[j]` or automatically picking the strongest nonzero off-diagonal
    process CV `|K[u, r, j]| > 1e-6`), sets stabilizing inner PI action `kp = sign(K[u, r_in, j]) * kp_mag`,
    and certifies the true closed-loop write-point -> primary CV sign (`+1.0` OR `-1.0`) via
    `certify_write_point_prior` (single certification authority). Channels with `psign == 0.0` or no
    eligible off-diagonal inner PV remain cleanly uncertified (`write_point_prior_known=False`).
    """
    n, nmv, ncv = int(batch.n), int(batch.nmv), int(batch.ncv)
    P0 = batch.params(batch.seg_at(0), 0)
    K_all = P0["K"].detach().cpu()
    mvm_cpu = (batch.c["mvm"] > 0.5).detach().cpu()
    prc_cpu = ((batch.c["prc"] > 0.5) & (batch.c["rowm"] > 0.5)).detach().cpu()
    link_cpu = (batch.c["link"] > 0.5).detach().cpu() if "link" in batch.c else None
    all_caps = inspect_batch_port_capabilities(batch, builtin_regulators=builtin_regulators)

    specs_per_unit: list[tuple[ChannelWiringSpec, ...]] = []
    for u in range(n):
        u_chs: list[ChannelWiringSpec] = []
        active_pvs = [r for r in range(ncv) if bool(prc_cpu[u, r].item())]
        for j in range(nmv):
            cap = all_caps[u][j]
            is_act = bool(mvm_cpu[u, j].item())
            if not is_act:
                u_chs.append(
                    ChannelWiringSpec(
                        mv_idx=j,
                        physical_device_id=cap.physical_device_id,
                        write_tag=f"u{u}.mv{j}.inactive",
                        role="direct_actuator",
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source="actuator_pos",
                        in_flight_policy=in_flight_policy,
                        zero_delta_policy=zero_delta_policy,
                        expose_role_to_policy=expose_role_to_policy,
                    )
                )
                continue
            if cap.has_builtin_regulator:
                u_chs.append(
                    ChannelWiringSpec(
                        mv_idx=j,
                        physical_device_id=cap.physical_device_id,
                        write_tag=f"u{u}.mv{j}.builtin_sp",
                        role="built_in_sp",
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source="sp_readback",
                        in_flight_policy=in_flight_policy,
                        zero_delta_policy=zero_delta_policy,
                        expose_role_to_policy=expose_role_to_policy,
                    )
                )
                continue

            prim_r: Optional[int] = None
            if link_cpu is not None and bool(link_cpu[u, :, j].any().item()):
                prim_r = int(link_cpu[u, :, j].to(torch.long).argmax().item())

            r_in: Optional[int] = None
            if inner_pv_map is not None and j in inner_pv_map:
                cand = int(inner_pv_map[j])
                if 0 <= cand < ncv and bool(prc_cpu[u, cand].item()) and abs(float(K_all[u, cand, j].item())) > 1e-6:
                    r_in = cand
            else:
                cands = [
                    (abs(float(K_all[u, r, j].item())), r)
                    for r in active_pvs
                    if r != prim_r and abs(float(K_all[u, r, j].item())) > 1e-6
                ]
                if cands:
                    cands.sort(key=lambda t: (-t[0], t[1]))
                    r_in = cands[0][1]

            if r_in is None:
                u_chs.append(
                    ChannelWiringSpec(
                        mv_idx=j,
                        physical_device_id=cap.physical_device_id,
                        write_tag=f"u{u}.mv{j}.direct",
                        role="direct_actuator",
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source="actuator_pos",
                        in_flight_policy=in_flight_policy,
                        zero_delta_policy=zero_delta_policy,
                        expose_role_to_policy=expose_role_to_policy,
                    )
                )
            else:
                k_in = float(K_all[u, r_in, j].item())
                kp_val = (1.0 if k_in > 0.0 else -1.0) * abs(float(kp_mag))
                u_chs.append(
                    ChannelWiringSpec(
                        mv_idx=j,
                        physical_device_id=cap.physical_device_id,
                        write_tag=f"u{u}.mv{j}.cascade_pv{r_in}.sp",
                        role="outer_pi_sp",
                        inner_pv_idx=r_in,
                        kp=kp_val,
                        ti=float(ti_s),
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source=readback_source,
                        in_flight_policy=in_flight_policy,
                        zero_delta_policy=zero_delta_policy,
                        expose_role_to_policy=expose_role_to_policy,
                    )
                )
        specs_per_unit.append(tuple(u_chs))

    cert_specs, priors = certify_write_point_prior(
        batch,
        specs_per_unit,
        disclose_mask=disclose_mask,
        check_mimo_closed_loop=check_mimo_closed_loop,
        builtin_regulators=builtin_regulators,
    )
    b_compiled = compile_wiring_recipe(
        batch,
        cert_specs,
        builtin_regulators=builtin_regulators,
    )
    assert b_compiled.wiring_spec is not None
    return b_compiled.wiring_spec, priors


@torch.no_grad()
def inspect_batch_write_point_priors(
    batch: ProcessBatch,
    *,
    episode: Optional[int] = None,
    check_mimo_closed_loop: bool = True,
) -> tuple[tuple[WritePointPrior, ...], ...]:
    """Introspect exact `WritePointPrior` receipts across all units (or one `episode`) of `batch`."""
    P0 = batch.params(batch.seg_at(0), 0)
    w: Optional[CompiledWiring] = batch.wiring_spec
    if episode is not None:
        u = int(episode)
        if u < 0:
            u += batch.n
        if u < 0 or u >= batch.n:
            raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")
        u_range: Sequence[int] = (u,)
    else:
        u_range = range(batch.n)

    out: list[tuple[WritePointPrior, ...]] = []
    for u_i in u_range:
        u_chs = w.channel_specs[u_i] if w is not None else None
        row = tuple(
            derive_write_point_prior(
                batch,
                u_i,
                j,
                u_chs[j] if u_chs is not None else None,
                P0=P0,
                check_mimo_closed_loop=check_mimo_closed_loop,
                unit_channels=u_chs,
            )
            for j in range(batch.nmv)
        )
        out.append(row)
    return tuple(out)


@dataclass(frozen=True)
class PointEntry:
    """Static per-instance point metadata stored in `PointTable` (never duplicated per tick)."""

    point_id: int
    mv_idx: int
    physical_device_id: str
    write_tag: str
    readback_source: ReadbackSource
    write_unit: str
    write_scale: float
    write_offset: float
    role: WiringRole
    schema_version: str = POINT_TABLE_SCHEMA_VERSION
    zero_delta_policy: ZeroDeltaPolicy = "no_send"
    in_flight_policy: InFlightPolicy = "ordered_pipelined"
    ack_timeout_ticks: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": int(self.point_id),
            "mv_idx": int(self.mv_idx),
            "physical_device_id": str(self.physical_device_id),
            "write_tag": str(self.write_tag),
            "readback_source": str(self.readback_source),
            "write_unit": str(self.write_unit),
            "write_scale": float(self.write_scale),
            "write_offset": float(self.write_offset),
            "role": str(self.role),
            "schema_version": str(self.schema_version),
            "zero_delta_policy": str(self.zero_delta_policy),
            "in_flight_policy": str(self.in_flight_policy),
            "ack_timeout_ticks": None if self.ack_timeout_ticks is None else int(self.ack_timeout_ticks),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PointEntry":
        zdp = str(d.get("zero_delta_policy", "no_send"))
        if zdp not in ZERO_DELTA_TO_ID:
            raise ValueError(f"Unsupported zero_delta_policy={zdp!r} in PointEntry; expected one of {ZERO_DELTA_NAMES}")
        ifp = str(d.get("in_flight_policy", "ordered_pipelined"))
        if ifp not in IN_FLIGHT_POLICY_TO_ID:
            raise ValueError(
                f"Unsupported in_flight_policy={ifp!r} in PointEntry; expected one of {IN_FLIGHT_POLICY_NAMES}"
            )
        ato_raw = d.get("ack_timeout_ticks")
        ato_val = None if ato_raw is None else int(ato_raw)
        if ato_val is not None and ato_val < 0:
            ato_val = None
        return cls(
            point_id=int(d["point_id"]),
            mv_idx=int(d["mv_idx"]),
            physical_device_id=str(d["physical_device_id"]),
            write_tag=str(d["write_tag"]),
            readback_source=str(d["readback_source"]),  # type: ignore[arg-type]
            write_unit=str(d["write_unit"]),
            write_scale=float(d["write_scale"]),
            write_offset=float(d["write_offset"]),
            role=str(d["role"]),  # type: ignore[arg-type]
            schema_version=str(d.get("schema_version", POINT_TABLE_SCHEMA_VERSION)),
            zero_delta_policy=zdp,  # type: ignore[arg-type]
            in_flight_policy=ifp,  # type: ignore[arg-type]
            ack_timeout_ticks=ato_val,
        )


@dataclass(frozen=True)
class PointTable:
    """Static per-instance point table (`units[u][point_id] -> PointEntry`).

    Completely decouples per-instance static metadata (device ID, write tag, unit, affine scale,
    readback source, role, schema version) from the dense `(T, B, nmv)` runtime history tensors.
    """

    units: tuple[tuple[PointEntry, ...], ...]
    schema_version: str = POINT_TABLE_SCHEMA_VERSION

    @property
    def batch_size(self) -> int:
        return len(self.units)

    @classmethod
    def from_channel_specs(cls, unit_specs: Sequence[Sequence[ChannelWiringSpec]]) -> "PointTable":
        rows: list[tuple[PointEntry, ...]] = []
        for specs_u in unit_specs:
            entries = tuple(
                PointEntry(
                    point_id=j,
                    mv_idx=j,
                    physical_device_id=str(ch.physical_device_id),
                    write_tag=str(ch.write_tag),
                    readback_source=ch.readback_source,
                    write_unit=str(ch.write_unit),
                    write_scale=float(ch.write_scale),
                    write_offset=float(ch.write_offset),
                    role=ch.role,
                    schema_version=POINT_TABLE_SCHEMA_VERSION,
                    zero_delta_policy=ch.zero_delta_policy,
                    in_flight_policy=ch.in_flight_policy,
                    ack_timeout_ticks=ch.ack_timeout_ticks,
                )
                for j, ch in enumerate(specs_u)
            )
            rows.append(entries)
        return cls(units=tuple(rows), schema_version=POINT_TABLE_SCHEMA_VERSION)

    def entry(self, unit: int, point_id: int) -> PointEntry:
        u = int(unit)
        if u < 0:
            u += self.batch_size
        if u < 0 or u >= self.batch_size:
            raise IndexError(f"unit={unit} out of range for PointTable batch_size={self.batch_size}")
        entries_u = self.units[u]
        pid = int(point_id)
        if pid < 0 or pid >= len(entries_u):
            raise IndexError(f"point_id={point_id} out of range for unit {u} (len={len(entries_u)})")
        return entries_u[pid]

    def find_by_mv_and_tag(self, unit: int, mv_idx: int, write_tag: str) -> tuple[PointEntry, ...]:
        u = int(unit)
        if u < 0:
            u += self.batch_size
        if u < 0 or u >= self.batch_size:
            raise IndexError(f"unit={unit} out of range for PointTable batch_size={self.batch_size}")
        j = int(mv_idx)
        tag = str(write_tag)
        return tuple(e for e in self.units[u] if e.mv_idx == j and e.write_tag == tag)

    def register_point(
        self,
        unit_idx: int,
        spec: ChannelWiringSpec,
        mv_idx: int,
    ) -> tuple["PointTable", int]:
        """Return `(updated_table, point_id)`, reusing an identical entry on `unit_idx` if present."""
        u = int(unit_idx)
        j = int(mv_idx)
        entries_u = self.units[u]
        for e in entries_u:
            if (
                e.mv_idx == j
                and e.physical_device_id == str(spec.physical_device_id)
                and e.write_tag == str(spec.write_tag)
                and e.readback_source == spec.readback_source
                and e.write_unit == str(spec.write_unit)
                and float(e.write_scale) == float(spec.write_scale)
                and float(e.write_offset) == float(spec.write_offset)
                and e.role == spec.role
                and e.zero_delta_policy == spec.zero_delta_policy
                and e.in_flight_policy == spec.in_flight_policy
                and e.ack_timeout_ticks == spec.ack_timeout_ticks
            ):
                return self, e.point_id
        new_pid = len(entries_u)
        new_entry = PointEntry(
            point_id=new_pid,
            mv_idx=j,
            physical_device_id=str(spec.physical_device_id),
            write_tag=str(spec.write_tag),
            readback_source=spec.readback_source,
            write_unit=str(spec.write_unit),
            write_scale=float(spec.write_scale),
            write_offset=float(spec.write_offset),
            role=spec.role,
            schema_version=self.schema_version,
            zero_delta_policy=spec.zero_delta_policy,
            in_flight_policy=spec.in_flight_policy,
            ack_timeout_ticks=spec.ack_timeout_ticks,
        )
        new_units = list(self.units)
        new_units[u] = entries_u + (new_entry,)
        return PointTable(units=tuple(new_units), schema_version=self.schema_version), new_pid

    def select_units(self, norm_idx: Sequence[int]) -> "PointTable":
        return PointTable(
            units=tuple(self.units[int(i)] for i in norm_idx),
            schema_version=self.schema_version,
        )

    @classmethod
    def concat(
        cls,
        tables: Sequence["PointTable"],
        *,
        order: Optional[Sequence[int]] = None,
    ) -> "PointTable":
        if not tables:
            raise ValueError("PointTable.concat requires at least one PointTable")
        merged: list[tuple[PointEntry, ...]] = []
        for t in tables:
            merged.extend(t.units)
        if order is not None:
            merged = [merged[int(i)] for i in order]
        return cls(units=tuple(merged), schema_version=tables[0].schema_version)

    @classmethod
    def where(cls, mask: torch.Tensor, a: "PointTable", b: "PointTable") -> "PointTable":
        m_list = mask.detach().cpu().tolist()
        out_units = tuple(a.units[i] if bool(m_list[i]) else b.units[i] for i in range(len(m_list)))
        return cls(units=out_units, schema_version=a.schema_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": str(self.schema_version),
            "units": [[e.to_dict() for e in row] for row in self.units],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PointTable":
        ver = str(d.get("schema_version", POINT_TABLE_SCHEMA_VERSION))
        raw_units = d.get("units")
        if not isinstance(raw_units, (list, tuple)):
            raise ValueError("Malformed PointTable dict: expected 'units' sequence")
        parsed: list[tuple[PointEntry, ...]] = []
        for row in raw_units:
            if not isinstance(row, (list, tuple)):
                raise ValueError("Malformed PointTable dict: expected per-unit entry sequence")
            parsed.append(tuple(PointEntry.from_dict(item) for item in row))
        return cls(units=tuple(parsed), schema_version=ver)


_REQUEST_ID_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _validate_write_affine_for_dtype(
    write_scale: float,
    write_offset: float,
    dtype: torch.dtype,
    *,
    unit: int,
    mv_idx: int,
) -> None:
    """Validate that `(write_scale, write_offset)` is representable without underflow, overflow,
    or catastrophic offset cancellation in the batch's working floating-point `dtype` (#806)."""
    finfo = torch.finfo(dtype)
    min_scale = finfo.tiny / finfo.eps
    max_val = finfo.max / 16.0
    ws_val = float(write_scale)
    wo_val = float(write_offset)
    if (not math.isfinite(ws_val)) or ws_val < min_scale or ws_val > max_val:
        raise ValueError(
            f"write_scale={write_scale!r} on unit={unit}, mv_idx={mv_idx} is outside the safe "
            f"representable range [{min_scale:.3e}, {max_val:.3e}] for batch dtype {dtype}"
        )
    if (not math.isfinite(wo_val)) or abs(wo_val) > max_val:
        raise ValueError(
            f"write_offset={write_offset!r} on unit={unit}, mv_idx={mv_idx} is outside the safe "
            f"representable range [-{max_val:.3e}, {max_val:.3e}] for batch dtype {dtype}"
        )
    if wo_val != 0.0 and ws_val < abs(wo_val) * finfo.eps * 4.0:
        raise ValueError(
            f"write_scale={write_scale!r} with write_offset={write_offset!r} on unit={unit}, "
            f"mv_idx={mv_idx} loses representable precision in batch dtype {dtype} "
            f"(requires write_scale >= 4 * eps * |write_offset| = {abs(wo_val) * finfo.eps * 4.0:.3e})"
        )


@dataclass(frozen=True)
class PublicWritePointDescriptor:
    """Read-only public write-point descriptor for one MV channel (pure hflash, zero `aio` imports).

    Strictly separates upper-layer write-point coordinates (`write_unit`, `write_scale`, `write_offset`,
    `write_lo`, `write_hi`, `write_slew`) from lower-layer physical drive limits (`drive_lo`, `drive_hi`,
    `drive_slew`, `drive_unit`).

    Contract for `write_slew` (#797, #839, #850):
      `write_slew` is the per-request nominal step cap (`action = +/-1.0`) relative to the channel's
      issue base (`last_sent_base`). Under non-tightening dynamic write-point bounds (i.e., when the
      settling target is not re-clamped by a tighter `[write_lo, write_hi]` interval than at issue
      time), consecutive adopted write-point values under `in_flight_policy='ordered_pipelined'`
      with `delay_ticks >= 1` and `zero_delta_policy='no_send'` differ by at most
      `min(2 * write_slew, write_hi - write_lo)` in one tick (and at most `1 * write_slew` when
      delta requests chain on `last_sent_target`). Under dynamic limit tightening between issue and
      settlement, adoption-time re-clamping onto the current tick's `[write_lo, write_hi]` (marking
      `WiringSimState.last_settled_clipped == True`) can shift the adopted write-point by more than
      `2 * write_slew` onto the newly tightened bound even for a small idle-issued request, while
      the lower-layer commanded drive position (`mv_pos`, distinct from actual valve/actuator
      feedback `mv_achieved` when `mv_ach_known == 1`) obeys effective slew `<= drive_slew`
      (`mv_slew_nom`) on every tick and `<= mv_slew = min(mv_slew_nom, mv_hi - mv_lo)` whenever
      `mv_pos[t]` starts inside `[mv_lo, mv_hi]`.
    """

    mv_idx: int
    canonical_mv_idx: int
    mv_name: str
    write_tag: str
    physical_device_id: str
    role: WiringRole
    write_unit: str
    write_scale: float
    write_offset: float
    write_lo: float
    write_hi: float
    write_slew: float
    drive_lo: float
    drive_hi: float
    drive_slew: float
    drive_unit: str
    zero_delta_policy: ZeroDeltaPolicy
    period_ticks: int
    delay_ticks: int
    readback_source: ReadbackSource
    ach_same_dim: bool
    has_sp_readback: bool
    inner_pv_idx: Optional[int] = None
    inner_pv_name: Optional[str] = None
    active: bool = True
    in_flight_policy: InFlightPolicy = "ordered_pipelined"
    ack_timeout_ticks: int = 1
    prior_provenance: PriorProvenance = "bare_actuator_source"
    write_point_prior_known: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_write_point_geometry(
    batch: ProcessBatch,
    k: int = 0,
    *,
    dtype: Optional[torch.dtype] = None,
    _u_lo_pub: Optional[torch.Tensor] = None,
    _u_hi_pub: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Single-source vectorized write-point & lower-layer drive bounds/slew `(B, nmv)` in canonical MV order.

    Used identically by `CompiledWiring.public_write_point_descriptors(...)`, `compute_wired_public_obs_fields(...)`,
    and downstream callers so upper-layer write-point bounds/slew (`write_lo`, `write_hi`, `write_slew`)
    match `step_wired(...)` exactly while keeping lower-layer drive limits (`drive_lo`, `drive_hi`, `drive_slew`)
    strictly separate. `wp_slew_nom_*` / `wp_slew_*` define the per-request step cap relative to a request's
    issue base (not an inter-settlement clamp across pipelined `ordered_pipelined` arrivals or adoption-time
    re-clamping under dynamic limit tightening; see #797, #839).
    """
    from hflash.core.limits import command_bounds

    w: Optional[CompiledWiring] = batch.wiring_spec
    if w is None:
        raise ValueError("compute_write_point_geometry requires batch.wiring_spec to be set")

    dev = batch.device
    dt = dtype if dtype is not None else torch.float64
    mvm_raw = batch.c["mvm"]
    mvm_b = (mvm_raw if mvm_raw.device == dev else mvm_raw.to(dev)) > 0
    role_d = w.role_id if w.role_id.device == dev else w.role_id.to(dev)
    is_outer = (role_d == ROLE_OUTER_PI_SP) & mvm_b

    if _u_lo_pub is not None and _u_hi_pub is not None:
        u_lo_pub = _u_lo_pub if (_u_lo_pub.device == dev and _u_lo_pub.dtype == dt) else _u_lo_pub.to(device=dev, dtype=dt)
        u_hi_pub = _u_hi_pub if (_u_hi_pub.device == dev and _u_hi_pub.dtype == dt) else _u_hi_pub.to(device=dev, dtype=dt)
    else:
        seg = batch.seg_at(k)
        t_k = batch.task(seg, k, subset=("ulo", "uhi"))
        u_lo_raw, u_hi_raw = t_k["ulo"], t_k["uhi"]
        u_lo_pub = u_lo_raw if (u_lo_raw.device == dev and u_lo_raw.dtype == dt) else u_lo_raw.to(device=dev, dtype=dt)
        u_hi_pub = u_hi_raw if (u_hi_raw.device == dev and u_hi_raw.dtype == dt) else u_hi_raw.to(device=dev, dtype=dt)
        cap = batch.cap
        if cap is not None:
            cap_on = cap.active_at(k)
            nar = cap_on & cap.narrow_lim[:, None]
            u_lo_pub, u_hi_pub, _ = command_bounds(u_lo_pub, u_hi_pub, cap, nar, nar)
    drive_lo_norm = u_lo_pub.clamp(0.0, 1.0)
    drive_hi_norm = u_hi_pub.clamp(0.0, 1.0)
    slew_raw = batch.c["slew"]
    drive_slew_norm = slew_raw if (slew_raw.device == dev and slew_raw.dtype == dt) else slew_raw.to(device=dev, dtype=dt)

    w_off = w.write_offset if (w.write_offset.device == dev and w.write_offset.dtype == dt) else w.write_offset.to(device=dev, dtype=dt)
    w_sc = w.write_scale if (w.write_scale.device == dev and w.write_scale.dtype == dt) else w.write_scale.to(device=dev, dtype=dt)
    w_sc_safe = w_sc.clamp_min(torch.finfo(dt).tiny)
    has_sp_lo = w.has_sp_lo if w.has_sp_lo.device == dev else w.has_sp_lo.to(dev)
    has_sp_hi = w.has_sp_hi if w.has_sp_hi.device == dev else w.has_sp_hi.to(dev)
    sp_lo = w.sp_lo if (w.sp_lo.device == dev and w.sp_lo.dtype == dt) else w.sp_lo.to(device=dev, dtype=dt)
    sp_hi = w.sp_hi if (w.sp_hi.device == dev and w.sp_hi.dtype == dt) else w.sp_hi.to(device=dev, dtype=dt)

    # Upper-layer write-point bounds in write-point engineering coordinates:
    # - outer_pi_sp: declared [sp_lo, sp_hi], defaulting to [write_offset, write_offset + write_scale] (normalized [0, 1])
    # - direct_actuator / built_in_sp / unknown: task [u_lo_pub, u_hi_pub] mapped by (write_offset, write_scale),
    #   intersected with any explicit sp_lo / sp_hi.
    outer_lo_eng = torch.where(has_sp_lo, sp_lo, w_off)
    outer_hi_eng = torch.where(has_sp_hi, sp_hi, w_off + w_sc)

    direct_lo_eng = w_off + drive_lo_norm * w_sc
    direct_hi_eng = w_off + drive_hi_norm * w_sc
    direct_lo_eng = torch.where(has_sp_lo, torch.maximum(direct_lo_eng, sp_lo), direct_lo_eng)
    direct_hi_eng = torch.where(has_sp_hi, torch.minimum(direct_hi_eng, sp_hi), direct_hi_eng)

    wp_lo_eng = torch.where(is_outer, outer_lo_eng, direct_lo_eng)
    wp_hi_eng = torch.where(is_outer, outer_hi_eng, direct_hi_eng)
    wp_slew_nom_eng = drive_slew_norm * w_sc
    wp_width_eng = (wp_hi_eng - wp_lo_eng).clamp_min(0.0)
    wp_slew_eng = torch.minimum(wp_slew_nom_eng, wp_width_eng)

    wp_lo_norm = (wp_lo_eng - w_off) / w_sc_safe
    wp_hi_norm = (wp_hi_eng - w_off) / w_sc_safe
    wp_slew_nom_norm = drive_slew_norm
    wp_width_norm = (wp_hi_norm - wp_lo_norm).clamp_min(0.0)
    wp_slew_norm = torch.minimum(wp_slew_nom_norm, wp_width_norm)

    return {
        "wp_lo_eng": wp_lo_eng,
        "wp_hi_eng": wp_hi_eng,
        "wp_slew_nom_eng": wp_slew_nom_eng,
        "wp_slew_eng": wp_slew_eng,
        "wp_lo_norm": wp_lo_norm,
        "wp_hi_norm": wp_hi_norm,
        "wp_slew_nom_norm": wp_slew_nom_norm,
        "wp_slew_norm": wp_slew_norm,
        "drive_lo_norm": drive_lo_norm,
        "drive_hi_norm": drive_hi_norm,
        "drive_slew_norm": drive_slew_norm,
    }


@dataclass
class AuthScheduleSpec:
    """Single-clock declarative remote-auth & local-manual transition schedule (pure-tensor, zero `.nonzero()` / `.item()`).

    All tensors share leading dimensions `(B, K)` where `K >= 1` is the event slot count:
      - `active`: `(B, K, nmv)` bool — which MV channels are targeted by event slot `e`
      - `kind`:   `(B, K)` int64     — `AUTH_EV_REVOKE = 0` or `AUTH_EV_LOCAL_MANUAL = 1`
      - `k0`:     `(B, K)` int64     — inclusive start decision tick of event slot `e`
      - `dur`:    `(B, K)` int64     — duration in decision ticks (active on `[k0, k0 + dur)`)
    """

    active: torch.Tensor  # (B, K, nmv) bool
    kind: torch.Tensor    # (B, K) int64
    k0: torch.Tensor      # (B, K) int64
    dur: torch.Tensor     # (B, K) int64

    @property
    def batch_size(self) -> int:
        return int(self.active.shape[0])

    @property
    def n_events(self) -> int:
        return int(self.active.shape[1])

    @property
    def nmv(self) -> int:
        return int(self.active.shape[2])

    @property
    def device(self) -> torch.device:
        return self.active.device

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AuthScheduleSpec):
            return NotImplemented
        return (
            torch.equal(self.active, other.active)
            and torch.equal(self.kind, other.kind)
            and torch.equal(self.k0, other.k0)
            and torch.equal(self.dur, other.dur)
        )

    @classmethod
    def empty(
        cls,
        batch_size: int,
        nmv: int,
        *,
        slots: int = 1,
        device: Union[str, torch.device] = "cpu",
    ) -> "AuthScheduleSpec":
        dev = torch.device(device)
        k_slots = max(int(slots), 1)
        return cls(
            active=torch.zeros((int(batch_size), k_slots, int(nmv)), dtype=torch.bool, device=dev),
            kind=torch.zeros((int(batch_size), k_slots), dtype=torch.long, device=dev),
            k0=torch.zeros((int(batch_size), k_slots), dtype=torch.long, device=dev),
            dur=torch.zeros((int(batch_size), k_slots), dtype=torch.long, device=dev),
        )

    def clone(self) -> "AuthScheduleSpec":
        return AuthScheduleSpec(
            active=self.active.clone(),
            kind=self.kind.clone(),
            k0=self.k0.clone(),
            dur=self.dur.clone(),
        )

    def to(
        self,
        device: Union[str, torch.device, None] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "AuthScheduleSpec":
        _ = dtype
        dev = torch.device(device) if device is not None else None
        if dev is None or dev == self.active.device:
            return self
        return AuthScheduleSpec(
            active=_move_tensor(self.active, dev, None),
            kind=_move_tensor(self.kind, dev, None),
            k0=_move_tensor(self.k0, dev, None),
            dur=_move_tensor(self.dur, dev, None),
        )

    def pin_memory(self) -> "AuthScheduleSpec":
        return AuthScheduleSpec(
            active=_pin_tensor(self.active),
            kind=_pin_tensor(self.kind),
            k0=_pin_tensor(self.k0),
            dur=_pin_tensor(self.dur),
        )

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "AuthScheduleSpec":
        if isinstance(indices, torch.Tensor):
            idx = indices.to(device=self.active.device, dtype=torch.long)
        else:
            b = self.batch_size
            idx = torch.tensor(
                [int(i) + b if int(i) < 0 else int(i) for i in indices],
                dtype=torch.long,
                device=self.active.device,
            )
        return AuthScheduleSpec(
            active=self.active[idx].clone(),
            kind=self.kind[idx].clone(),
            k0=self.k0[idx].clone(),
            dur=self.dur[idx].clone(),
        )

    def pad_events(self, new_slots: int) -> "AuthScheduleSpec":
        target = int(new_slots)
        if target <= self.n_events:
            return self.clone()
        extra = target - self.n_events
        pad = AuthScheduleSpec.empty(self.batch_size, self.nmv, slots=extra, device=self.active.device)
        return AuthScheduleSpec(
            active=torch.cat([self.active, pad.active], dim=1),
            kind=torch.cat([self.kind, pad.kind], dim=1),
            k0=torch.cat([self.k0, pad.k0], dim=1),
            dur=torch.cat([self.dur, pad.dur], dim=1),
        )

    @classmethod
    def concat(
        cls,
        specs: Sequence["AuthScheduleSpec"],
        *,
        order: Optional[torch.Tensor] = None,
    ) -> "AuthScheduleSpec":
        if not specs:
            raise ValueError("AuthScheduleSpec.concat requires at least one AuthScheduleSpec")
        dev = specs[0].device
        nmv = specs[0].nmv
        for s in specs[1:]:
            if s.nmv != nmv:
                raise ValueError(f"Cannot concatenate AuthScheduleSpec with mismatched nmv: {s.nmv} != {nmv}")
        max_k = max(s.n_events for s in specs)
        padded = [s.to(dev).pad_events(max_k) for s in specs]
        ord_t = order.to(device=dev, dtype=torch.long) if order is not None else None

        def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
            out = torch.cat(xs, dim=0)
            return out[ord_t].clone() if ord_t is not None else out

        return cls(
            active=_cat([s.active for s in padded]),
            kind=_cat([s.kind for s in padded]),
            k0=_cat([s.k0 for s in padded]),
            dur=_cat([s.dur for s in padded]),
        )

    def state_at(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(revoked_mask, local_manual_mask)` `(B, nmv)` bool active at decision tick `k`."""
        slot_on = (int(k) >= self.k0) & (int(k) < self.k0 + self.dur)
        chan_on = self.active & slot_on[:, :, None]
        revoked = (chan_on & (self.kind == AUTH_EV_REVOKE)[:, :, None]).any(dim=1)
        local_man = (chan_on & (self.kind == AUTH_EV_LOCAL_MANUAL)[:, :, None]).any(dim=1)
        return revoked, local_man

    def freeze_at(self, k: int) -> "AuthScheduleSpec":
        """Causally freeze schedule at decision `k`: drops future/expired slots and holds active slots indefinitely."""
        slot_on = (int(k) >= self.k0) & (int(k) < self.k0 + self.dur)
        return AuthScheduleSpec(
            active=(self.active & slot_on[:, :, None]).clone(),
            kind=self.kind.clone(),
            k0=torch.zeros_like(self.k0),
            dur=torch.full_like(self.dur, BIG),
        )

    def to_pack_dict(self) -> dict[str, np.ndarray]:
        return {
            "active": self.active.detach().cpu().numpy(),
            "kind": self.kind.detach().cpu().numpy(),
            "k0": self.k0.detach().cpu().numpy(),
            "dur": self.dur.detach().cpu().numpy(),
        }

    @classmethod
    def from_pack_dict(
        cls,
        d: Mapping[str, Any],
        *,
        device: Union[str, torch.device, None] = None,
    ) -> "AuthScheduleSpec":
        dev = torch.device(device) if device is not None else torch.device("cpu")
        req = ("active", "kind", "k0", "dur")
        missing = [k for k in req if k not in d]
        if missing:
            raise ValueError(f"Incomplete AuthScheduleSpec pack dict: missing {missing}")

        def _load(k: str, dt: torch.dtype) -> torch.Tensor:
            v = d[k]
            t = v.detach().clone() if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v))
            return t.to(device=dev, dtype=dt)

        active = _load("active", torch.bool)
        kind = _load("kind", torch.long)
        k0 = _load("k0", torch.long)
        dur = _load("dur", torch.long)
        if active.ndim != 3:
            raise ValueError(f"AuthScheduleSpec.active must be 3D (B, K, nmv), got shape {tuple(active.shape)}")
        b, k_slots, _ = active.shape
        for nm, t in (("kind", kind), ("k0", k0), ("dur", dur)):
            if tuple(t.shape) != (b, k_slots):
                raise ValueError(
                    f"AuthScheduleSpec.{nm} shape mismatch: got {tuple(t.shape)}, expected {(b, k_slots)}"
                )
        return cls(active=active, kind=kind, k0=k0, dur=dur)


@dataclass
class ReadbackSpec:
    """Declarative pure-tensor device readback capability & quality spec (zero `.item()` / `.nonzero()`).

    Completely decoupled from `CapSpec` and fault occurrence. All tensors have shape `(B, nmv)`:
      - `mode`: `(B, nmv)` int64 in `{0: normal, 1: none, 2: stale, 3: delayed}`
      - `delay_ticks`: `(B, nmv)` int64 >= 0 (effective lag in decision ticks for `delayed` mode)
      - `stale_period_ticks`: `(B, nmv)` int64 >= 0 (`0` = frozen at handover; `P > 0` = refreshes every `P` ticks)
      - `ring_depth`: Python int ring-buffer capacity (`>= max_delay + 2`, default `8`)
    """

    NORMAL = READBACK_MODE_NORMAL
    NONE = READBACK_MODE_NONE
    STALE = READBACK_MODE_STALE
    DELAYED = READBACK_MODE_DELAYED

    mode: torch.Tensor                  # (B, nmv) int64
    delay_ticks: torch.Tensor           # (B, nmv) int64
    stale_period_ticks: torch.Tensor    # (B, nmv) int64
    ring_depth: int = 8

    @property
    def batch_size(self) -> int:
        return int(self.mode.shape[0])

    @property
    def nmv(self) -> int:
        return int(self.mode.shape[1])

    @property
    def device(self) -> torch.device:
        return self.mode.device

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReadbackSpec):
            return NotImplemented
        return (
            torch.equal(self.mode, other.mode)
            and torch.equal(self.delay_ticks, other.delay_ticks)
            and torch.equal(self.stale_period_ticks, other.stale_period_ticks)
            and int(self.ring_depth) == int(other.ring_depth)
        )

    @classmethod
    def normal(
        cls,
        batch_size: int,
        nmv: int,
        *,
        device: Union[str, torch.device] = "cpu",
        ring_depth: int = 8,
    ) -> "ReadbackSpec":
        dev = torch.device(device)
        b, m = int(batch_size), int(nmv)
        return cls(
            mode=torch.full((b, m), READBACK_MODE_NORMAL, dtype=torch.long, device=dev),
            delay_ticks=torch.zeros((b, m), dtype=torch.long, device=dev),
            stale_period_ticks=torch.zeros((b, m), dtype=torch.long, device=dev),
            ring_depth=max(int(ring_depth), 4),
        )

    @classmethod
    def from_modes(
        cls,
        modes: Union[str, int, Sequence[Union[str, int]], Sequence[Sequence[Union[str, int]]]],
        *,
        batch_size: Optional[int] = None,
        nmv: Optional[int] = None,
        delay_ticks: Union[int, Sequence[int], Sequence[Sequence[int]]] = 2,
        stale_period_ticks: Union[int, Sequence[int], Sequence[Sequence[int]]] = 0,
        device: Union[str, torch.device] = "cpu",
        ring_depth: Optional[int] = None,
    ) -> "ReadbackSpec":
        """Build a `ReadbackSpec` from scalar, 1D `(nmv,)`, or 2D `(B, nmv)` mode/delay specifications."""
        dev = torch.device(device)

        def _parse_mode(v: Union[str, int]) -> int:
            if isinstance(v, str):
                k = v.strip().lower()
                if k not in READBACK_MODE_TO_ID:
                    raise ValueError(f"Unsupported readback mode {v!r}; expected one of {READBACK_MODE_NAMES}")
                return READBACK_MODE_TO_ID[k]
            iv = int(v)
            if iv < 0 or iv >= len(READBACK_MODE_NAMES):
                raise ValueError(f"Unsupported readback mode id {iv}; expected 0..{len(READBACK_MODE_NAMES) - 1}")
            return iv

        if isinstance(modes, (str, int)):
            if batch_size is None or nmv is None:
                raise ValueError("Scalar modes requires explicit batch_size and nmv")
            b, m = int(batch_size), int(nmv)
            mid = _parse_mode(modes)
            mode_grid = [[mid for _ in range(m)] for _ in range(b)]
        else:
            seq = list(modes)
            if not seq:
                raise ValueError("modes sequence must be non-empty")
            if isinstance(seq[0], (str, int)):
                m = len(seq) if nmv is None else int(nmv)
                b = 1 if batch_size is None else int(batch_size)
                row = [_parse_mode(x) for x in seq]  # type: ignore[arg-type]
                if len(row) != m:
                    raise ValueError(f"1D modes length {len(row)} != nmv={m}")
                mode_grid = [list(row) for _ in range(b)]
            else:
                b = len(seq) if batch_size is None else int(batch_size)
                if len(seq) != b:
                    raise ValueError(f"2D modes batch length {len(seq)} != batch_size={b}")
                first_row = list(seq[0])  # type: ignore[arg-type]
                m = len(first_row) if nmv is None else int(nmv)
                mode_grid = []
                for u_i, r_raw in enumerate(seq):
                    r_list = [_parse_mode(x) for x in r_raw]  # type: ignore[union-attr]
                    if len(r_list) != m:
                        raise ValueError(f"modes[{u_i}] length {len(r_list)} != nmv={m}")
                    mode_grid.append(r_list)

        def _expand_int_grid(val: Any, name: str, min_v: int = 0) -> tuple[list[list[int]], int]:
            if isinstance(val, int) and not isinstance(val, bool):
                iv = max(min_v, int(val))
                return [[iv for _ in range(m)] for _ in range(b)], iv
            seq_v = list(val)
            if seq_v and isinstance(seq_v[0], int) and not isinstance(seq_v[0], bool):
                if len(seq_v) == m:
                    row_v = [max(min_v, int(x)) for x in seq_v]
                    return [list(row_v) for _ in range(b)], max(row_v, default=min_v)
                if len(seq_v) == b:
                    grid_v = [[max(min_v, int(seq_v[u_i])) for _ in range(m)] for u_i in range(b)]
                    return grid_v, max((max(r, default=min_v) for r in grid_v), default=min_v)
                raise ValueError(f"{name} 1D length {len(seq_v)} does not match batch_size={b} or nmv={m}")
            if len(seq_v) != b:
                raise ValueError(f"{name} 2D length {len(seq_v)} != batch_size={b}")
            grid_v = []
            max_seen = min_v
            for u_i, r_raw in enumerate(seq_v):
                r_v = [max(min_v, int(x)) for x in r_raw]
                if len(r_v) != m:
                    raise ValueError(f"{name}[{u_i}] length {len(r_v)} != nmv={m}")
                if r_v:
                    max_seen = max(max_seen, max(r_v))
                grid_v.append(r_v)
            return grid_v, max_seen

        del_grid, max_del = _expand_int_grid(delay_ticks, "delay_ticks", min_v=0)
        sp_grid, _ = _expand_int_grid(stale_period_ticks, "stale_period_ticks", min_v=0)
        eff_depth = max(int(ring_depth) if ring_depth is not None else max(8, max_del + 2), max_del + 2, 4)
        return cls(
            mode=torch.tensor(mode_grid, dtype=torch.long, device=dev),
            delay_ticks=torch.tensor(del_grid, dtype=torch.long, device=dev),
            stale_period_ticks=torch.tensor(sp_grid, dtype=torch.long, device=dev),
            ring_depth=eff_depth,
        )

    def clone(self) -> "ReadbackSpec":
        return ReadbackSpec(
            mode=self.mode.clone(),
            delay_ticks=self.delay_ticks.clone(),
            stale_period_ticks=self.stale_period_ticks.clone(),
            ring_depth=int(self.ring_depth),
        )

    def to(
        self,
        device: Union[str, torch.device, None] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "ReadbackSpec":
        _ = dtype
        dev = torch.device(device) if device is not None else None
        if dev is None or dev == self.mode.device:
            return self
        return ReadbackSpec(
            mode=_move_tensor(self.mode, dev, None),
            delay_ticks=_move_tensor(self.delay_ticks, dev, None),
            stale_period_ticks=_move_tensor(self.stale_period_ticks, dev, None),
            ring_depth=int(self.ring_depth),
        )

    def pin_memory(self) -> "ReadbackSpec":
        return ReadbackSpec(
            mode=_pin_tensor(self.mode),
            delay_ticks=_pin_tensor(self.delay_ticks),
            stale_period_ticks=_pin_tensor(self.stale_period_ticks),
            ring_depth=int(self.ring_depth),
        )

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "ReadbackSpec":
        if isinstance(indices, torch.Tensor):
            idx = indices.to(device=self.mode.device, dtype=torch.long)
        else:
            b = self.batch_size
            idx = torch.tensor(
                [int(i) + b if int(i) < 0 else int(i) for i in indices],
                dtype=torch.long,
                device=self.mode.device,
            )
        return ReadbackSpec(
            mode=self.mode[idx].clone(),
            delay_ticks=self.delay_ticks[idx].clone(),
            stale_period_ticks=self.stale_period_ticks[idx].clone(),
            ring_depth=int(self.ring_depth),
        )

    @classmethod
    def concat(
        cls,
        specs: Sequence["ReadbackSpec"],
        *,
        order: Optional[torch.Tensor] = None,
    ) -> "ReadbackSpec":
        if not specs:
            raise ValueError("ReadbackSpec.concat requires at least one ReadbackSpec")
        dev = specs[0].device
        nmv = specs[0].nmv
        for s in specs[1:]:
            if s.nmv != nmv:
                raise ValueError(f"Cannot concatenate ReadbackSpec with mismatched nmv: {s.nmv} != {nmv}")
        ord_t = order.to(device=dev, dtype=torch.long) if order is not None else None
        max_depth = max(int(s.ring_depth) for s in specs)

        def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
            out = torch.cat([x.to(dev) for x in xs], dim=0)
            return out[ord_t].clone() if ord_t is not None else out

        return cls(
            mode=_cat([s.mode for s in specs]),
            delay_ticks=_cat([s.delay_ticks for s in specs]),
            stale_period_ticks=_cat([s.stale_period_ticks for s in specs]),
            ring_depth=max_depth,
        )

    def freeze_at(self, k: int) -> "ReadbackSpec":
        _ = k
        return self.clone()

    def to_pack_dict(self) -> dict[str, np.ndarray]:
        return {
            "mode": self.mode.detach().cpu().numpy(),
            "delay_ticks": self.delay_ticks.detach().cpu().numpy(),
            "stale_period_ticks": self.stale_period_ticks.detach().cpu().numpy(),
        }

    @classmethod
    def from_pack_dict(
        cls,
        d: Mapping[str, Any],
        *,
        device: Union[str, torch.device, None] = None,
        ring_depth: int = 8,
    ) -> "ReadbackSpec":
        dev = torch.device(device) if device is not None else torch.device("cpu")
        req = ("mode", "delay_ticks", "stale_period_ticks")
        missing = [k for k in req if k not in d]
        if missing:
            raise ValueError(f"Incomplete ReadbackSpec pack dict: missing {missing}")

        def _load(k: str) -> torch.Tensor:
            v = d[k]
            t = v.detach().clone() if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v))
            return t.to(device=dev, dtype=torch.long)

        mode = _load("mode")
        delay_ticks = _load("delay_ticks")
        stale_period_ticks = _load("stale_period_ticks")
        if mode.ndim != 2:
            raise ValueError(f"ReadbackSpec.mode must be 2D (B, nmv), got shape {tuple(mode.shape)}")
        if tuple(delay_ticks.shape) != tuple(mode.shape) or tuple(stale_period_ticks.shape) != tuple(mode.shape):
            raise ValueError(
                f"ReadbackSpec tensor shapes mismatch: mode={tuple(mode.shape)}, "
                f"delay_ticks={tuple(delay_ticks.shape)}, stale_period_ticks={tuple(stale_period_ticks.shape)}"
            )
        return cls(
            mode=mode,
            delay_ticks=delay_ticks,
            stale_period_ticks=stale_period_ticks,
            ring_depth=max(int(ring_depth), 4),
        )


@dataclass
class ReadbackBuffer:
    """Pure-tensor fixed ring-buffer & stale-hold runtime state for `ReadbackSpec` (zero `.item()` / `.nonzero()`)."""

    ring_val: torch.Tensor       # (B, R, nmv) float
    ring_known: torch.Tensor     # (B, R, nmv) bool
    ring_tick: torch.Tensor      # (B, R, nmv) int64
    stale_val: torch.Tensor      # (B, nmv) float
    stale_known: torch.Tensor    # (B, nmv) bool
    stale_age: torch.Tensor      # (B, nmv) int64
    curr_age: torch.Tensor       # (B, nmv) int64
    prev_age: torch.Tensor       # (B, nmv) int64

    @property
    def batch_size(self) -> int:
        return int(self.ring_val.shape[0])

    @property
    def depth(self) -> int:
        return int(self.ring_val.shape[1])

    @property
    def nmv(self) -> int:
        return int(self.ring_val.shape[2])

    @classmethod
    def init(
        cls,
        spec: ReadbackSpec,
        *,
        raw_val: torch.Tensor,
        raw_known: torch.Tensor,
        fallback_u: torch.Tensor,
        mvm_b: torch.Tensor,
    ) -> tuple["ReadbackBuffer", torch.Tensor, torch.Tensor]:
        dev = raw_val.device
        b, nmv = int(raw_val.shape[0]), int(raw_val.shape[1])
        depth = max(int(spec.ring_depth), 4)
        mode = spec.mode.to(dev)
        raw_k = raw_known.to(dev, dtype=torch.bool) & mvm_b.to(dev, dtype=torch.bool)
        is_none = mode == READBACK_MODE_NONE
        is_stale = mode == READBACK_MODE_STALE

        ring_val = raw_val[:, None, :].expand(b, depth, nmv).contiguous().clone()
        ring_known = raw_k[:, None, :].expand(b, depth, nmv).contiguous().clone()
        ring_tick = torch.zeros((b, depth, nmv), dtype=torch.long, device=dev)
        stale_val = raw_val.clone()
        stale_known = raw_k.clone()
        zero_age = torch.zeros((b, nmv), dtype=torch.long, device=dev)
        one_age = torch.ones((b, nmv), dtype=torch.long, device=dev)
        stale_age = torch.where(is_stale & raw_k, one_age, zero_age)

        eff_val = torch.where(is_none, fallback_u, raw_val)
        eff_known = torch.where(is_none, torch.zeros_like(raw_k), raw_k)
        eff_age = torch.where(is_stale & eff_known, stale_age, zero_age)
        buf = cls(
            ring_val=ring_val,
            ring_known=ring_known,
            ring_tick=ring_tick,
            stale_val=stale_val,
            stale_known=stale_known,
            stale_age=stale_age,
            curr_age=eff_age,
            prev_age=eff_age.clone(),
        )
        return buf, eff_val, eff_known

    def update(
        self,
        spec: ReadbackSpec,
        *,
        raw_val: torch.Tensor,
        raw_known: torch.Tensor,
        fallback_u: torch.Tensor,
        mvm_b: torch.Tensor,
        tick_now: int,
    ) -> tuple["ReadbackBuffer", torch.Tensor, torch.Tensor]:
        dev = raw_val.device
        depth = self.depth
        mode = spec.mode.to(dev)
        d_eff = spec.delay_ticks.to(dev).clamp(1, max(depth - 1, 1))
        sp_per = spec.stale_period_ticks.to(dev).clamp_min(0)
        mvm_d = mvm_b.to(dev, dtype=torch.bool)
        raw_k = raw_known.to(dev, dtype=torch.bool) & mvm_d

        # Pure-tensor ring-buffer write at `tick_now % depth`
        w_slot = int(tick_now) % depth
        slot_axis = _get_slot_axis(depth, dev)
        w_match = slot_axis == w_slot
        rv_in = self.ring_val if (self.ring_val.device == dev and self.ring_val.dtype == raw_val.dtype) else self.ring_val.to(dev, raw_val.dtype)
        rk_in = self.ring_known if self.ring_known.device == dev else self.ring_known.to(dev)
        rt_in = self.ring_tick if self.ring_tick.device == dev else self.ring_tick.to(dev)
        ring_val = torch.where(w_match, raw_val[:, None, :], rv_in)
        ring_known = torch.where(w_match, raw_k[:, None, :], rk_in)
        ring_tick = torch.where(w_match, int(tick_now), rt_in)

        # Pure-tensor delayed read at `max(0, tick_now - d_eff) % depth`
        t_src = (int(tick_now) - d_eff).clamp_min(0)
        r_slot = (t_src % depth)[:, None, :]
        del_val = torch.gather(ring_val, 1, r_slot)[:, 0, :]
        del_known = torch.gather(ring_known, 1, r_slot)[:, 0, :] & mvm_d
        del_tick = torch.gather(ring_tick, 1, r_slot)[:, 0, :]
        del_age = (int(tick_now) - del_tick).clamp_min(0)

        # Pure-tensor stale update (0 = frozen from handover; P > 0 = periodic refresh every P ticks)
        refresh_stale = (sp_per > 0) & ((int(tick_now) % sp_per.clamp_min(1)) == 0)
        sv_in = self.stale_val if (self.stale_val.device == dev and self.stale_val.dtype == raw_val.dtype) else self.stale_val.to(dev, raw_val.dtype)
        sk_in = self.stale_known if self.stale_known.device == dev else self.stale_known.to(dev)
        sa_in = self.stale_age if self.stale_age.device == dev else self.stale_age.to(dev)
        new_stale_val = torch.where(refresh_stale, raw_val, sv_in)
        new_stale_known = torch.where(refresh_stale, raw_k, sk_in) & mvm_d
        new_stale_age = torch.where(refresh_stale, 0, sa_in + 1)

        is_none = mode == READBACK_MODE_NONE
        is_stale = mode == READBACK_MODE_STALE
        is_delayed = mode == READBACK_MODE_DELAYED

        eff_val = torch.where(
            is_none,
            fallback_u,
            torch.where(is_stale, new_stale_val, torch.where(is_delayed, del_val, raw_val)),
        )
        eff_known = (
            (~is_none)
            & torch.where(is_stale, new_stale_known, torch.where(is_delayed, del_known, raw_k))
            & mvm_d
        )
        eff_age = torch.where(
            is_none,
            0,
            torch.where(is_stale, new_stale_age, torch.where(is_delayed, del_age, 0)),
        )
        eff_age = torch.where(eff_known, eff_age, 0)
        new_buf = ReadbackBuffer(
            ring_val=ring_val,
            ring_known=ring_known,
            ring_tick=ring_tick,
            stale_val=new_stale_val,
            stale_known=new_stale_known,
            stale_age=new_stale_age,
            curr_age=eff_age,
            prev_age=self.curr_age if self.curr_age.device == dev else self.curr_age.to(dev),
        )
        return new_buf, eff_val, eff_known

    def clone(self) -> "ReadbackBuffer":
        return ReadbackBuffer(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "ReadbackBuffer":
        return ReadbackBuffer(**{f.name: _move_tensor(getattr(self, f.name), device, dtype) for f in fields(self)})

    def select_units(self, idx: torch.Tensor) -> "ReadbackBuffer":
        return ReadbackBuffer(**{f.name: getattr(self, f.name)[idx].clone() for f in fields(self)})

    def pad_depth(self, new_depth: int) -> "ReadbackBuffer":
        if int(new_depth) <= self.depth:
            return self.clone()
        extra = int(new_depth) - self.depth
        dev = self.ring_val.device
        b, m = self.batch_size, self.nmv
        return ReadbackBuffer(
            ring_val=torch.cat([self.ring_val, self.ring_val[:, :1, :].expand(b, extra, m).clone()], dim=1),
            ring_known=torch.cat([self.ring_known, self.ring_known[:, :1, :].expand(b, extra, m).clone()], dim=1),
            ring_tick=torch.cat([self.ring_tick, self.ring_tick[:, :1, :].expand(b, extra, m).clone()], dim=1),
            stale_val=self.stale_val.clone(),
            stale_known=self.stale_known.clone(),
            stale_age=self.stale_age.clone(),
            curr_age=self.curr_age.clone(),
            prev_age=self.prev_age.clone(),
        )

    @classmethod
    def where(cls, mask: torch.Tensor, a: "ReadbackBuffer", b: "ReadbackBuffer") -> "ReadbackBuffer":
        d = max(a.depth, b.depth)
        ba = a.pad_depth(d)
        bb = b.pad_depth(d)
        m1 = mask.to(device=ba.ring_val.device, dtype=torch.bool)
        m2 = m1[:, None]
        m3 = m1[:, None, None]
        return cls(
            ring_val=torch.where(m3, ba.ring_val, bb.ring_val),
            ring_known=torch.where(m3, ba.ring_known, bb.ring_known),
            ring_tick=torch.where(m3, ba.ring_tick, bb.ring_tick),
            stale_val=torch.where(m2, ba.stale_val, bb.stale_val),
            stale_known=torch.where(m2, ba.stale_known, bb.stale_known),
            stale_age=torch.where(m2, ba.stale_age, bb.stale_age),
            curr_age=torch.where(m2, ba.curr_age, bb.curr_age),
            prev_age=torch.where(m2, ba.prev_age, bb.prev_age),
        )

    @classmethod
    def concat(
        cls,
        bufs: Sequence["ReadbackBuffer"],
        *,
        order: Optional[torch.Tensor] = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "ReadbackBuffer":
        max_d = max(b.depth for b in bufs)
        padded = [b.pad_depth(max_d).to(device, dtype) for b in bufs]

        def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
            out = torch.cat(xs, dim=0)
            return out[order].clone() if order is not None else out

        return cls(**{f.name: _cat([getattr(b, f.name) for b in padded]) for f in fields(cls)})

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name).clone() for f in fields(self)}

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "ReadbackBuffer":
        return cls(**{f.name: sd[f.name].clone() for f in fields(cls)})


@dataclass
class CompiledWiring:
    """Batched, vectorized compiled wiring attached to `ProcessBatch.wiring_spec`."""

    role_id: torch.Tensor                  # (B, nmv) int64
    period_ticks: torch.Tensor             # (B, nmv) int64
    delay_ticks: torch.Tensor              # (B, nmv) int64
    readback_source_id: torch.Tensor       # (B, nmv) int64
    fallback_id: torch.Tensor              # (B, nmv) int64
    inner_pv_idx: torch.Tensor             # (B, nmv) int64 (-1 when none)
    kp: torch.Tensor                       # (B, nmv) float
    ti: torch.Tensor                       # (B, nmv) float
    anti_windup: torch.Tensor              # (B, nmv) bool
    linked_group_id: torch.Tensor          # (B, nmv) int64 (-1 when independent)
    expose_role_to_policy: torch.Tensor    # (B, nmv) bool
    has_initial_sp: torch.Tensor           # (B, nmv) bool
    initial_sp: torch.Tensor               # (B, nmv) float
    initial_remote_auth: torch.Tensor      # (B, nmv) bool
    initial_local_manual: torch.Tensor     # (B, nmv) bool
    has_sp_lo: torch.Tensor                # (B, nmv) bool
    sp_lo: torch.Tensor                    # (B, nmv) float
    has_sp_hi: torch.Tensor                # (B, nmv) bool
    sp_hi: torch.Tensor                    # (B, nmv) float
    write_offset: torch.Tensor             # (B, nmv) float
    write_scale: torch.Tensor              # (B, nmv) float
    write_tag_id: torch.Tensor             # (B, nmv) int64
    active_point_id: torch.Tensor          # (B, nmv) int64 (index into unit's static PointTable)
    zero_delta_policy_id: torch.Tensor     # (B, nmv) int64 (0=no_send, 1=hold_last_sent, 2=resend_effective)
    in_flight_policy_id: torch.Tensor      # (B, nmv) int64 (0=single_in_flight, 1=ordered_pipelined, 2=unconfirmed)
    ack_timeout_ticks: torch.Tensor        # (B, nmv) int64 (-1 when unset -> derives cleanly as delay_ticks + 1)
    prior_provenance_id: torch.Tensor      # (B, nmv) int64 (index into PRIOR_PROVENANCE_NAMES)
    write_point_prior_known: torch.Tensor  # (B, nmv) bool (False for uncertified outer_pi_sp & unknown)
    certified_gain_sign: torch.Tensor      # (B, nmv) float (explicit certified ±1.0 for outer_pi_sp, else 0.0)
    # Per-unit metadata tuples of shape (B, nmv) + static per-instance PointTable
    physical_device_ids: tuple[tuple[str, ...], ...]
    write_tags: tuple[tuple[str, ...], ...]
    write_units: tuple[tuple[str, ...], ...]
    linked_group_names: tuple[tuple[Optional[str], ...], ...]
    channel_specs: tuple[tuple[ChannelWiringSpec, ...], ...]
    port_capabilities: tuple[tuple[PortCapability, ...], ...]
    point_table: PointTable
    auth_schedule: Optional[AuthScheduleSpec] = None
    readback_spec: Optional[ReadbackSpec] = None

    def __post_init__(self) -> None:
        self._has_linked_groups: bool = any(
            g is not None for row in self.linked_group_names for g in row
        )

    @property
    def batch_size(self) -> int:
        return int(self.role_id.shape[0])

    @property
    def nmv(self) -> int:
        return int(self.role_id.shape[1])

    @property
    def device(self) -> torch.device:
        return self.role_id.device

    @property
    def dtype(self) -> torch.dtype:
        return self.kp.dtype

    def roles(self, episode: int = 0, *, policy_view: bool = False) -> tuple[str, ...]:
        ep = int(episode)
        r_ids = self.policy_visible_role_id()[ep].tolist() if policy_view else self.role_id[ep].tolist()
        return tuple(ROLE_NAMES[int(r)] for r in r_ids)

    def policy_visible_role_id(self) -> torch.Tensor:
        """Role IDs visible to policy (masks `expose_role_to_policy=False` explicitly to `ROLE_UNKNOWN`)."""
        return torch.where(
            self.expose_role_to_policy,
            self.role_id,
            ROLE_UNKNOWN,
        )

    def channel_fact_layers(self, episode: int = 0) -> tuple[dict[str, Any], ...]:
        """Return separated 3-layer factual taxonomy per MV for `episode`:
        `device_capability` (plant port), `upper_write_point` (compiled role), `inner_loop_impl`.
        """
        ep = int(episode)
        if ep < 0:
            ep += self.batch_size
        if ep < 0 or ep >= self.batch_size:
            raise IndexError(f"episode={episode} out of range for batch_size={self.batch_size}")
        r_ids = self.role_id[ep].detach().cpu().tolist()
        out: list[dict[str, Any]] = []
        for j in range(self.nmv):
            cap = self.port_capabilities[ep][j]
            role_str: WiringRole = ROLE_NAMES[int(r_ids[j])]  # type: ignore[assignment]
            il_impl: InnerLoopImpl = "compiled_outer_pi" if role_str == "outer_pi_sp" else cap.inner_loop_impl
            out.append(
                {
                    "mv_idx": int(j),
                    "physical_device_id": str(self.physical_device_ids[ep][j]),
                    "write_tag": str(self.write_tags[ep][j]),
                    "write_unit": str(self.write_units[ep][j]),
                    "device_capability": str(cap.device_capability),
                    "upper_write_point": str(role_str),
                    "inner_loop_impl": str(il_impl),
                }
            )
        return tuple(out)

    def edge_prior_provenance(self, episode: int = 0) -> tuple[dict[str, Any], ...]:
        """Return explicit per-channel write-point edge prior provenance for `episode`.

        Declares origin, endpoint, unit, direction basis, timescale, and whether write-point
        direction is verified (`write_point_prior_known`). Never conflates bare-actuator `psign`
        with an unverified `outer_pi_sp` closed-loop setpoint direction.
        """
        ep = int(episode)
        if ep < 0:
            ep += self.batch_size
        if ep < 0 or ep >= self.batch_size:
            raise IndexError(f"episode={episode} out of range for batch_size={self.batch_size}")
        r_ids = self.role_id[ep].detach().cpu().tolist()
        p_ids = self.prior_provenance_id[ep].detach().cpu().tolist()
        wp_k = self.write_point_prior_known[ep].detach().cpu().tolist()
        c_sgn = self.certified_gain_sign[ep].detach().cpu().tolist()
        pv_ids = self.inner_pv_idx[ep].detach().cpu().tolist()
        out: list[dict[str, Any]] = []
        for j in range(self.nmv):
            role_str: WiringRole = ROLE_NAMES[int(r_ids[j])]  # type: ignore[assignment]
            prov_str = PRIOR_PROVENANCE_NAMES[int(p_ids[j])]
            known_j = bool(wp_k[j])
            pv_j = int(pv_ids[j])
            if role_str == "direct_actuator":
                origin_s, end_s, ts_s = "bare_actuator", "actuator_drive", "open_loop_steady_state"
            elif role_str == "built_in_sp":
                origin_s, end_s, ts_s = "plant_native_sp", "plant_sp_port", "native_regulator_closed_loop"
            elif role_str == "outer_pi_sp":
                origin_s = "compiled_outer_pi"
                end_s = f"inner_pv:{pv_j}" if pv_j >= 0 else "inner_pv:none"
                ts_s = "outer_pi_closed_loop_certified" if known_j else "outer_pi_closed_loop_unverified"
            else:
                origin_s, end_s, ts_s = "unknown", "unknown", "unknown"
            out.append(
                {
                    "mv_idx": int(j),
                    "write_tag": str(self.write_tags[ep][j]),
                    "role": str(role_str),
                    "origin": origin_s,
                    "endpoint": end_s,
                    "unit": str(self.write_units[ep][j]),
                    "direction_basis": str(prov_str),
                    "timescale": ts_s,
                    "write_point_prior_known": known_j,
                    "certified_gain_sign": float(c_sgn[j]) if (known_j and role_str == "outer_pi_sp") else None,
                }
            )
        return tuple(out)

    @torch.no_grad()
    def public_write_point_descriptors(
        self,
        batch: ProcessBatch,
        *,
        episode: int = 0,
        units: Literal["normalized", "physical"] = "physical",
        k: int = 0,
        active_only: bool = True,
    ) -> tuple[PublicWritePointDescriptor, ...]:
        """Return read-only `PublicWritePointDescriptor`s in public (permuted) MV order for `episode`.

        Single source of truth for upper-layer write-point metadata (`write_tag`, `write_unit`,
        `write_scale`, `write_offset`, `write_lo`, `write_hi`, `write_slew`) strictly separated
        from lower-layer drive limits (`drive_lo`, `drive_hi`, `drive_slew`, `drive_unit`).
        """
        if units not in ("normalized", "physical"):
            raise ValueError(f"units must be 'normalized' or 'physical', got {units!r}")
        ep = int(episode)
        if ep < 0:
            ep += self.batch_size
        if ep < 0 or ep >= self.batch_size:
            raise IndexError(f"episode={episode} out of range for batch_size={self.batch_size}")

        spec_u = batch.public_spec(episode=ep, units=units)
        geom = compute_write_point_geometry(batch, k=k, dtype=torch.float64)
        same_dim_c = compute_wired_readback_same_dim(batch, permuted=False)
        mvm_c = batch.c["mvm"] > 0.5
        pm = batch.meta.get("phys_map")

        # Map canonical CV row index -> public CV row index for `inner_pv_name` resolution
        rperm_inv: Optional[dict[int, int]] = None
        if spec_u.row_perm is not None:
            rperm_inv = {int(canon_r): int(pub_r) for pub_r, canon_r in enumerate(spec_u.row_perm)}

        out: list[PublicWritePointDescriptor] = []
        for pub_j in range(batch.nmv):
            canon_j = int(spec_u.mv_perm[pub_j]) if spec_u.mv_perm is not None else pub_j
            is_act = bool(mvm_c[ep, canon_j].item())
            if active_only and not is_act:
                continue

            role_str: WiringRole = ROLE_NAMES[int(self.role_id[ep, canon_j].item())]  # type: ignore[assignment]
            rb_str: ReadbackSource = READBACK_NAMES[int(self.readback_source_id[ep, canon_j].item())]  # type: ignore[assignment]
            zdp_str: ZeroDeltaPolicy = ZERO_DELTA_NAMES[int(self.zero_delta_policy_id[ep, canon_j].item())]  # type: ignore[assignment]
            ifp_str: InFlightPolicy = IN_FLIGHT_POLICY_NAMES[int(self.in_flight_policy_id[ep, canon_j].item())]  # type: ignore[assignment]
            delay_j = int(self.delay_ticks[ep, canon_j].item())
            raw_ato_j = int(self.ack_timeout_ticks[ep, canon_j].item())
            eff_ato_j = raw_ato_j if raw_ato_j >= 0 else (delay_j + 1)
            w_scale = float(self.write_scale[ep, canon_j].item())
            w_offset = float(self.write_offset[ep, canon_j].item())

            if units == "physical":
                wp_lo = float(geom["wp_lo_eng"][ep, canon_j].item())
                wp_hi = float(geom["wp_hi_eng"][ep, canon_j].item())
                wp_slew = float(geom["wp_slew_nom_eng"][ep, canon_j].item())

                d_lo_n = float(geom["drive_lo_norm"][ep, canon_j].item())
                d_hi_n = float(geom["drive_hi_norm"][ep, canon_j].item())
                d_sl_n = float(geom["drive_slew_norm"][ep, canon_j].item())
                if pm is not None and "mv_offset" in pm and "mv_scale" in pm:
                    mv_o = float(pm["mv_offset"][ep, canon_j].item())
                    mv_s = float(pm["mv_scale"][ep, canon_j].item())
                    drv_lo = mv_o + d_lo_n * mv_s
                    drv_hi = mv_o + d_hi_n * mv_s
                    drv_slew = d_sl_n * mv_s
                else:
                    drv_lo, drv_hi, drv_slew = d_lo_n, d_hi_n, d_sl_n
            else:
                wp_lo_n = float(geom["wp_lo_norm"][ep, canon_j].item())
                wp_hi_n = float(geom["wp_hi_norm"][ep, canon_j].item())
                wp_sl_n = float(geom["wp_slew_nom_norm"][ep, canon_j].item())
                wp_w = max(0.0, wp_hi_n - wp_lo_n)
                wp_fl = max(wp_sl_n / 64.0, 1e-9)
                wp_sp = wp_w if wp_w >= wp_fl else wp_fl
                wp_rad = wp_w / wp_sp
                wp_lo = -wp_rad
                wp_hi = wp_rad
                wp_slew = 2.0 * wp_sl_n / wp_sp

                d_lo_n = float(geom["drive_lo_norm"][ep, canon_j].item())
                d_hi_n = float(geom["drive_hi_norm"][ep, canon_j].item())
                d_sl_n = float(geom["drive_slew_norm"][ep, canon_j].item())
                d_w = max(0.0, d_hi_n - d_lo_n)
                d_fl = max(d_sl_n / 64.0, 1e-9)
                d_sp = d_w if d_w >= d_fl else d_fl
                d_rad = d_w / d_sp
                drv_lo = -d_rad
                drv_hi = d_rad
                drv_slew = 2.0 * d_sl_n / d_sp

            cap_u = self.port_capabilities[ep][canon_j]
            raw_drv_unit = (
                str(spec_u.mv_units[pub_j]).strip()
                if (spec_u.mv_units and pub_j < len(spec_u.mv_units) and str(spec_u.mv_units[pub_j]).strip())
                else str(cap_u.unit).strip()
            )
            drv_unit = raw_drv_unit if raw_drv_unit else DIMENSIONLESS_UNIT
            pv_c = int(self.inner_pv_idx[ep, canon_j].item())
            if pv_c >= 0 and pv_c < batch.ncv:
                pv_pub = rperm_inv[pv_c] if rperm_inv is not None else pv_c
                pv_name = str(spec_u.row_names[pv_pub])
            else:
                pv_pub = None
                pv_name = None

            out.append(
                PublicWritePointDescriptor(
                    mv_idx=pub_j,
                    canonical_mv_idx=canon_j,
                    mv_name=str(spec_u.mv_names[pub_j]),
                    write_tag=str(self.write_tags[ep][canon_j]),
                    physical_device_id=str(self.physical_device_ids[ep][canon_j]),
                    role=role_str,
                    write_unit=str(self.write_units[ep][canon_j]),
                    write_scale=w_scale,
                    write_offset=w_offset,
                    write_lo=wp_lo,
                    write_hi=wp_hi,
                    write_slew=wp_slew,
                    drive_lo=drv_lo,
                    drive_hi=drv_hi,
                    drive_slew=drv_slew,
                    drive_unit=drv_unit,
                    zero_delta_policy=zdp_str,
                    period_ticks=int(self.period_ticks[ep, canon_j].item()),
                    delay_ticks=delay_j,
                    readback_source=rb_str,
                    ach_same_dim=bool(same_dim_c[ep, canon_j].item()),
                    has_sp_readback=bool(role_str in ("outer_pi_sp", "built_in_sp") and rb_str == "sp_readback"),
                    inner_pv_idx=pv_pub,
                    inner_pv_name=pv_name,
                    active=is_act,
                    in_flight_policy=ifp_str,
                    ack_timeout_ticks=eff_ato_j,
                    prior_provenance=PRIOR_PROVENANCE_NAMES[int(self.prior_provenance_id[ep, canon_j].item())],  # type: ignore[arg-type]
                    write_point_prior_known=bool(self.write_point_prior_known[ep, canon_j].item()),
                )
            )
        return tuple(out)

    def clone(self) -> "CompiledWiring":
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (torch.Tensor, AuthScheduleSpec, ReadbackSpec)):
                kw[f.name] = v.clone()
            else:
                kw[f.name] = v
        return CompiledWiring(**kw)

    def freeze_at(self, k: int) -> "CompiledWiring":
        """Clone this `CompiledWiring`, causally freezing `auth_schedule` and `readback_spec` at tick `k` if present."""
        out = self.clone()
        if out.auth_schedule is not None:
            out.auth_schedule = out.auth_schedule.freeze_at(k)
        if out.readback_spec is not None:
            out.readback_spec = out.readback_spec.freeze_at(k)
        return out

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "CompiledWiring":
        dev = torch.device(device) if device is not None else None
        if (
            (dev is None or dev == self.role_id.device)
            and (dtype is None or dtype == self.kp.dtype)
            and (self.auth_schedule is None or dev is None or self.auth_schedule.device == dev)
            and (self.readback_spec is None or dev is None or self.readback_spec.device == dev)
        ):
            return self
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                kw[f.name] = _move_tensor(v, dev, dtype)
            elif isinstance(v, (AuthScheduleSpec, ReadbackSpec)):
                kw[f.name] = v.to(dev, dtype)
            else:
                kw[f.name] = v
        return CompiledWiring(**kw)

    def pin_memory(self) -> "CompiledWiring":
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                kw[f.name] = _pin_tensor(v)
            elif isinstance(v, (AuthScheduleSpec, ReadbackSpec)):
                kw[f.name] = v.pin_memory()
            else:
                kw[f.name] = v
        return CompiledWiring(**kw)

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "CompiledWiring":
        raw_list = [int(i) for i in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
        if not raw_list:
            raise ValueError("select_units requires at least one unit index")
        b = self.batch_size
        norm_idx = [i + b if i < 0 else i for i in raw_list]
        for i in norm_idx:
            if i < 0 or i >= b:
                raise IndexError(f"select_units index {i} out of range for batch size {b}")
        idx_t = torch.tensor(norm_idx, dtype=torch.long, device=self.device)
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                kw[f.name] = None
            elif isinstance(v, torch.Tensor):
                kw[f.name] = v[idx_t].clone()
            elif isinstance(v, PointTable):
                kw[f.name] = v.select_units(norm_idx)
            elif isinstance(v, (AuthScheduleSpec, ReadbackSpec)):
                kw[f.name] = v.select_units(idx_t)
            else:
                kw[f.name] = tuple(v[i] for i in norm_idx)
        return CompiledWiring(**kw)

    @classmethod
    def concat_batches(
        cls,
        items: Sequence[Union["CompiledWiring", ProcessBatch]],
        *,
        order: Optional[torch.Tensor] = None,
    ) -> Union["CompiledWiring", ProcessBatch]:
        """Concatenate a sequence of `CompiledWiring` or wired `ProcessBatch` objects along batch axis 0."""
        if not items:
            raise ValueError("concat_batches requires at least one item")
        if isinstance(items[0], ProcessBatch):
            return concat_wired_batches(items, order=order)  # type: ignore[arg-type]
        return concat_compiled_wirings(items, order=order)  # type: ignore[arg-type]

    def to_pack_dict(self) -> dict[str, Any]:
        """Serialize this `CompiledWiring` into a lossless, deterministic dict of NumPy arrays + JSON metadata."""
        tensors: dict[str, np.ndarray] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                tensors[f.name] = v.detach().cpu().numpy()

        def _ch_pack_dict(ch: ChannelWiringSpec) -> dict[str, Any]:
            d = asdict(ch)
            if d.get("prior_direction_disclosed") is None:
                d.pop("prior_direction_disclosed", None)
            return d

        meta_out: dict[str, Any] = {
            "physical_device_ids": [list(row) for row in self.physical_device_ids],
            "write_tags": [list(row) for row in self.write_tags],
            "write_units": [list(row) for row in self.write_units],
            "linked_group_names": [list(row) for row in self.linked_group_names],
            "channel_specs": [[_ch_pack_dict(ch) for ch in row] for row in self.channel_specs],
            "port_capabilities": [
                [
                    {
                        "port_idx": int(cap.port_idx),
                        "port_name": str(cap.port_name),
                        "physical_device_id": str(cap.physical_device_id),
                        "unit": str(cap.unit),
                        "has_builtin_regulator": bool(cap.has_builtin_regulator),
                        "builtin_regulator_kind": str(cap.builtin_regulator_kind),
                        "eligible_inner_pvs": [int(x) for x in cap.eligible_inner_pvs],
                        "active": bool(cap.active),
                        "unit_idx": int(cap.unit_idx),
                        "has_write_auth": bool(cap.has_write_auth),
                        "device_capability": str(cap.device_capability),
                        "inner_loop_impl": str(cap.inner_loop_impl),
                    }
                    for cap in row
                ]
                for row in self.port_capabilities
            ],
            "point_table": self.point_table.to_dict(),
        }
        if self.auth_schedule is not None:
            for ak, aval in self.auth_schedule.to_pack_dict().items():
                tensors[f"auth_schedule__{ak}"] = aval
            meta_out["auth_schedule_events"] = int(self.auth_schedule.n_events)
        if self.readback_spec is not None:
            for rk, rval in self.readback_spec.to_pack_dict().items():
                tensors[f"readback_spec__{rk}"] = rval
            meta_out["readback_spec_ring_depth"] = int(self.readback_spec.ring_depth)
        return {
            "schema": "hflash-compiled-wiring/1.0",
            "batch_size": int(self.batch_size),
            "nmv": int(self.nmv),
            "dtype": str(self.dtype),
            "tensors": tensors,
            "meta": meta_out,
        }

    @classmethod
    def from_pack_dict(
        cls,
        d: Mapping[str, Any],
        *,
        device: Union[str, torch.device, None] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "CompiledWiring":
        """Reconstruct a `CompiledWiring` losslessly from `to_pack_dict()` output."""
        schema = d.get("schema")
        if schema is not None and str(schema) != "hflash-compiled-wiring/1.0":
            raise ValueError(f"Unsupported CompiledWiring pack schema {schema!r}")
        b_sz = int(d["batch_size"])
        nmv = int(d["nmv"])
        dev = torch.device(device) if device is not None else torch.device("cpu")
        if dtype is not None:
            flt_dt = dtype
        else:
            dt_name = str(d.get("dtype", "torch.float32"))
            flt_dt = torch.float64 if "float64" in dt_name else torch.float32

        raw_tensors = d.get("tensors")
        raw_meta = d.get("meta")
        if not isinstance(raw_tensors, Mapping) or not isinstance(raw_meta, Mapping):
            raise ValueError("Malformed CompiledWiring pack dict: expected 'tensors' and 'meta' mappings")

        bool_fields = {
            "anti_windup",
            "expose_role_to_policy",
            "has_initial_sp",
            "initial_remote_auth",
            "initial_local_manual",
            "has_sp_lo",
            "has_sp_hi",
        }
        int_fields = {
            "role_id",
            "period_ticks",
            "delay_ticks",
            "readback_source_id",
            "fallback_id",
            "inner_pv_idx",
            "linked_group_id",
            "write_tag_id",
        }
        optional_int_fields = {
            "active_point_id",
            "zero_delta_policy_id",
            "in_flight_policy_id",
            "ack_timeout_ticks",
            "prior_provenance_id",
        }
        optional_bool_fields = {"write_point_prior_known"}
        optional_float_fields = {"certified_gain_sign"}
        float_fields = {
            "kp",
            "ti",
            "initial_sp",
            "sp_lo",
            "sp_hi",
            "write_offset",
            "write_scale",
        }
        all_t_fields = bool_fields | int_fields | float_fields
        missing_t = sorted(all_t_fields - set(raw_tensors.keys()))
        if missing_t:
            raise ValueError(f"Incomplete CompiledWiring pack dict: missing tensor fields {missing_t}")

        kw: dict[str, Any] = {}
        for fname in sorted(all_t_fields | optional_int_fields | optional_bool_fields | optional_float_fields):
            if fname not in raw_tensors:
                if fname == "active_point_id":
                    kw[fname] = torch.arange(nmv, dtype=torch.long, device=dev)[None, :].expand(b_sz, nmv).clone()
                    continue
                if fname == "zero_delta_policy_id":
                    kw[fname] = torch.full((b_sz, nmv), ZERO_DELTA_NO_SEND, dtype=torch.long, device=dev)
                    continue
                if fname == "in_flight_policy_id":
                    kw[fname] = torch.full((b_sz, nmv), IN_FLIGHT_ORDERED_PIPELINED, dtype=torch.long, device=dev)
                    continue
                if fname == "ack_timeout_ticks":
                    kw[fname] = torch.full((b_sz, nmv), -1, dtype=torch.long, device=dev)
                    continue
                if fname in ("prior_provenance_id", "write_point_prior_known", "certified_gain_sign"):
                    continue
                raise ValueError(f"Incomplete CompiledWiring pack dict: missing tensor field {fname!r}")
            rv = raw_tensors[fname]
            if isinstance(rv, torch.Tensor):
                t_val = rv.detach().clone()
            else:
                t_val = torch.from_numpy(np.ascontiguousarray(rv))
            if tuple(t_val.shape) != (b_sz, nmv):
                raise ValueError(
                    f"CompiledWiring.{fname} shape mismatch: got {tuple(t_val.shape)}, expected {(b_sz, nmv)}"
                )
            if fname in bool_fields or fname in optional_bool_fields:
                kw[fname] = t_val.to(device=dev, dtype=torch.bool)
            elif fname in int_fields or fname in optional_int_fields:
                kw[fname] = t_val.to(device=dev, dtype=torch.long)
            else:
                kw[fname] = t_val.to(device=dev, dtype=flt_dt)

        if "prior_provenance_id" not in kw:
            r_id_t = kw["role_id"]
            kw["prior_provenance_id"] = torch.where(
                r_id_t == ROLE_DIRECT_ACTUATOR,
                torch.full_like(r_id_t, PRIOR_PROV_BARE_ACTUATOR),
                torch.where(
                    r_id_t == ROLE_BUILT_IN_SP,
                    torch.full_like(r_id_t, PRIOR_PROV_PLANT_NATIVE_SP),
                    torch.where(
                        r_id_t == ROLE_OUTER_PI_SP,
                        torch.full_like(r_id_t, PRIOR_PROV_OUTER_PI_UNVERIFIED),
                        torch.full_like(r_id_t, PRIOR_PROV_UNKNOWN),
                    ),
                ),
            )
        if "write_point_prior_known" not in kw:
            r_id_t = kw["role_id"]
            kw["write_point_prior_known"] = (r_id_t == ROLE_DIRECT_ACTUATOR) | (r_id_t == ROLE_BUILT_IN_SP)
        if "certified_gain_sign" not in kw:
            kw["certified_gain_sign"] = torch.zeros((b_sz, nmv), dtype=flt_dt, device=dev)

        def _check_grid(name: str, grid: Any) -> Sequence[Sequence[Any]]:
            if not isinstance(grid, (list, tuple)) or len(grid) != b_sz:
                raise ValueError(f"CompiledWiring.{name} length mismatch: expected {b_sz}")
            for u_i, row in enumerate(grid):
                if not isinstance(row, (list, tuple)) or len(row) != nmv:
                    raise ValueError(f"CompiledWiring.{name}[{u_i}] length mismatch: expected {nmv}")
            return grid

        kw["physical_device_ids"] = tuple(
            tuple(str(x) for x in row) for row in _check_grid("physical_device_ids", raw_meta.get("physical_device_ids"))
        )
        kw["write_tags"] = tuple(
            tuple(str(x) for x in row) for row in _check_grid("write_tags", raw_meta.get("write_tags"))
        )
        kw["write_units"] = tuple(
            tuple(str(x) for x in row) for row in _check_grid("write_units", raw_meta.get("write_units"))
        )
        kw["linked_group_names"] = tuple(
            tuple(None if x is None else str(x) for x in row)
            for row in _check_grid("linked_group_names", raw_meta.get("linked_group_names"))
        )
        kw["channel_specs"] = tuple(
            tuple(ChannelWiringSpec(**item) for item in row)
            for row in _check_grid("channel_specs", raw_meta.get("channel_specs"))
        )
        def _parse_port_cap(cap: Mapping[str, Any], u_i: int) -> PortCapability:
            has_br = bool(cap.get("has_builtin_regulator", False))
            act_v = bool(cap.get("active", True))
            dev_cap = str(cap.get("device_capability", "native_sp_explicit_pi" if has_br else "direct_drive"))
            il_impl = str(cap.get("inner_loop_impl", "plant_builtin_explicit_pi" if has_br else "none"))
            has_wa = bool(cap.get("has_write_auth", act_v))
            return PortCapability(
                port_idx=int(cap["port_idx"]),
                port_name=str(cap["port_name"]),
                physical_device_id=str(cap["physical_device_id"]),
                unit=str(cap["unit"]),
                has_builtin_regulator=has_br,
                builtin_regulator_kind=str(cap.get("builtin_regulator_kind", "none")),  # type: ignore[arg-type]
                eligible_inner_pvs=tuple(int(x) for x in cap.get("eligible_inner_pvs", ())),
                active=act_v,
                unit_idx=int(cap.get("unit_idx", u_i)),
                has_write_auth=has_wa,
                device_capability=dev_cap,  # type: ignore[arg-type]
                inner_loop_impl=il_impl,  # type: ignore[arg-type]
            )

        kw["port_capabilities"] = tuple(
            tuple(_parse_port_cap(cap, u_i) for cap in row)
            for u_i, row in enumerate(_check_grid("port_capabilities", raw_meta.get("port_capabilities")))
        )
        raw_pt = raw_meta.get("point_table")
        if raw_pt is not None:
            pt_obj = PointTable.from_dict(raw_pt)
            if pt_obj.batch_size != b_sz:
                raise ValueError(
                    f"CompiledWiring.point_table batch_size mismatch: got {pt_obj.batch_size}, expected {b_sz}"
                )
            kw["point_table"] = pt_obj
        else:
            kw["point_table"] = PointTable.from_channel_specs(kw["channel_specs"])

        as_prefix = "auth_schedule__"
        as_keys = [k for k in raw_tensors.keys() if str(k).startswith(as_prefix)]
        if as_keys or ("auth_schedule_events" in raw_meta):
            as_dict = {str(k)[len(as_prefix) :]: raw_tensors[k] for k in as_keys}
            as_obj = AuthScheduleSpec.from_pack_dict(as_dict, device=dev)
            if as_obj.batch_size != b_sz or as_obj.nmv != nmv:
                raise ValueError(
                    f"CompiledWiring.auth_schedule shape mismatch: got {(as_obj.batch_size, as_obj.nmv)}, "
                    f"expected {(b_sz, nmv)}"
                )
            kw["auth_schedule"] = as_obj
        else:
            kw["auth_schedule"] = None

        rb_prefix = "readback_spec__"
        rb_keys = [k for k in raw_tensors.keys() if str(k).startswith(rb_prefix)]
        if rb_keys or ("readback_spec_ring_depth" in raw_meta):
            rb_dict = {str(k)[len(rb_prefix) :]: raw_tensors[k] for k in rb_keys}
            rb_depth = int(raw_meta.get("readback_spec_ring_depth", 8))
            rb_obj = ReadbackSpec.from_pack_dict(rb_dict, device=dev, ring_depth=rb_depth)
            if rb_obj.batch_size != b_sz or rb_obj.nmv != nmv:
                raise ValueError(
                    f"CompiledWiring.readback_spec shape mismatch: got {(rb_obj.batch_size, rb_obj.nmv)}, "
                    f"expected {(b_sz, nmv)}"
                )
            kw["readback_spec"] = rb_obj
        else:
            kw["readback_spec"] = None
        return cls(**kw)


def concat_compiled_wirings(
    wirings: Sequence[CompiledWiring],
    *,
    order: Optional[torch.Tensor] = None,
) -> CompiledWiring:
    """Concatenate `CompiledWiring` objects along batch axis 0 (with optional unit permutation `order`)."""
    if not wirings:
        raise ValueError("concat_compiled_wirings requires at least one CompiledWiring")
    if len(wirings) == 1 and order is None:
        return wirings[0].clone()
    w0 = wirings[0]
    dev, dt = w0.device, w0.dtype
    nmv = w0.nmv
    for w in wirings[1:]:
        if w.nmv != nmv:
            raise ValueError(f"Cannot concatenate CompiledWiring with mismatched nmv: {w.nmv} != {nmv}")
    ord_t = order.to(device=dev, dtype=torch.long) if order is not None else None
    ord_list = ord_t.detach().cpu().tolist() if ord_t is not None else None

    kw: dict[str, Any] = {}
    for f in fields(CompiledWiring):
        if f.name == "auth_schedule":
            scheds = [w.auth_schedule for w in wirings]
            if all(s is None for s in scheds):
                kw[f.name] = None
            else:
                max_k = max(s.n_events for s in scheds if s is not None)
                filled = [
                    s.to(dev).pad_events(max_k)
                    if s is not None
                    else AuthScheduleSpec.empty(w.batch_size, nmv, slots=max_k, device=dev)
                    for w, s in zip(wirings, scheds)
                ]
                kw[f.name] = AuthScheduleSpec.concat(filled, order=ord_t)
            continue
        if f.name == "readback_spec":
            rspecs = [w.readback_spec for w in wirings]
            if all(r is None for r in rspecs):
                kw[f.name] = None
            else:
                max_d = max(int(r.ring_depth) for r in rspecs if r is not None)
                filled_rb = [
                    r.to(dev)
                    if r is not None
                    else ReadbackSpec.normal(w.batch_size, nmv, device=dev, ring_depth=max_d)
                    for w, r in zip(wirings, rspecs)
                ]
                kw[f.name] = ReadbackSpec.concat(filled_rb, order=ord_t)
            continue
        v0 = getattr(w0, f.name)
        if isinstance(v0, torch.Tensor):
            cat_t = torch.cat([_move_tensor(getattr(w, f.name), dev, dt if v0.is_floating_point() else None) for w in wirings], dim=0)
            kw[f.name] = cat_t[ord_t].clone() if ord_t is not None else cat_t
        elif isinstance(v0, PointTable):
            kw[f.name] = PointTable.concat([getattr(w, f.name) for w in wirings], order=ord_list)
        else:
            merged: list[Any] = []
            for w in wirings:
                merged.extend(getattr(w, f.name))
            if ord_list is not None:
                merged = [merged[i] for i in ord_list]
            kw[f.name] = tuple(merged)
    return CompiledWiring(**kw)


def concat_wired_batches(
    batches: Sequence[ProcessBatch],
    *,
    order: Optional[torch.Tensor] = None,
) -> ProcessBatch:
    """Concatenate `ProcessBatch` objects while preserving per-unit `CompiledWiring` losslessly."""
    import copy as _copy
    from hflash.plants.prior import concat_batches as _base_concat

    if not batches:
        raise ValueError("concat_wired_batches requires at least one ProcessBatch")
    has_w = [b.wiring_spec is not None for b in batches]
    if any(has_w) and not all(has_w):
        raise ValueError("Cannot concatenate wired and unwired ProcessBatch objects together; compile wiring on all batches first.")
    norm_batches: list[ProcessBatch] = []
    any_missing_mx = any("mx" not in b.start for b in batches)
    if any_missing_mx:
        for b in batches:
            if "mx" in b.start:
                norm_batches.append(b)
            else:
                bc = _copy.copy(b)
                bc.start = dict(b.start)
                bc.start["mx"] = torch.zeros((b.n, 1), dtype=b.dtype, device=b.device)
                norm_batches.append(bc)
    else:
        norm_batches = list(batches)
    out = _base_concat(norm_batches, order=order)
    if all(has_w):
        w_cat = concat_compiled_wirings([b.wiring_spec for b in batches], order=order)  # type: ignore[arg-type]
        out = out.with_wiring(w_cat)
    return out


# ----------------------------------------------------------------------
# Unified Recipe Compiler (strict compile-time validation)
# ----------------------------------------------------------------------
def _validate_unit_channels(
    unit_idx: int,
    specs_by_mv: Mapping[int, ChannelWiringSpec],
    caps_u: tuple[PortCapability, ...],
    *,
    nmv: int,
    ncv: int,
    padded_inactive_mvs: frozenset[int] = frozenset(),
) -> tuple[ChannelWiringSpec, ...]:
    seen_devs: dict[str, int] = {}
    group_delays: dict[str, dict[int, int]] = {}
    for mv_i, ch in specs_by_mv.items():
        if mv_i < 0 or mv_i >= nmv:
            raise IndexError(f"ChannelWiringSpec.mv_idx={mv_i} out of range for nmv={nmv}")
        if ch.inner_pv_idx is not None and (ch.inner_pv_idx < 0 or ch.inner_pv_idx >= ncv):
            raise IndexError(f"ChannelWiringSpec.inner_pv_idx={ch.inner_pv_idx} out of range for ncv={ncv}")
        if ch.physical_device_id in seen_devs:
            prev_mv = seen_devs[ch.physical_device_id]
            raise ValueError(
                f"Multiple active final write sources target the same physical device/drive "
                f"{ch.physical_device_id!r} (mv_idx={prev_mv} and mv_idx={mv_i}, unit={unit_idx})"
            )
        seen_devs[ch.physical_device_id] = mv_i
        cap = caps_u[mv_i]
        if ch.role == "outer_pi_sp":
            # Compile-time Law 1: never wrap native SP (built-in inner regulator) in outer_pi_sp
            if cap.has_builtin_regulator:
                raise ValueError(
                    f"Cannot wrap a port that already has a built-in inner regulator: "
                    f"unit={unit_idx}, mv_idx={mv_i}, port_name={cap.port_name!r}, "
                    f"builtin_regulator_kind={cap.builtin_regulator_kind!r}"
                )
            # In a shared 1D broadcast over a padded multi-unit batch, an inactive padded slot
            # whose mv_idx is active on peer units stays inert (`is_outer = role & mvm_b`).
            if (not cap.active) and (mv_i in padded_inactive_mvs):
                pass
            else:
                # Compile-time Law 3: never add outer_pi_sp when missing write-auth or inactive
                if (not cap.active) or (not cap.has_write_auth):
                    raise ValueError(
                        f"Cannot add outer_pi_sp when port lacks write authorization or is inactive: "
                        f"unit={unit_idx}, mv_idx={mv_i}, port_name={cap.port_name!r}, "
                        f"active={cap.active}, has_write_auth={cap.has_write_auth}"
                    )
                # Compile-time Law 2: never add outer_pi_sp when missing a valid measured process PV
                if (not cap.eligible_inner_pvs) or (ch.inner_pv_idx not in cap.eligible_inner_pvs):
                    raise ValueError(
                        f"Cannot add outer_pi_sp without a valid measured process PV: "
                        f"unit={unit_idx}, mv_idx={mv_i}, port_name={cap.port_name!r}, "
                        f"inner_pv_idx={ch.inner_pv_idx!r}, eligible_inner_pvs={cap.eligible_inner_pvs}"
                    )
        if ch.linked_group_id is not None:
            group_delays.setdefault(str(ch.linked_group_id), {})[mv_i] = int(ch.delay_ticks)

    # Atomic linked groups require uniform delivery delay so a single request commits atomically
    for gid, dmap in group_delays.items():
        if len(set(dmap.values())) > 1:
            raise ValueError(
                f"Heterogeneous delay_ticks inside atomic linked_group_id={gid!r} is rejected "
                f"(unit={unit_idx}, member delays={dmap}): independent writes allow partial success, "
                f"whereas atomic linked groups require uniform delivery delay so a single request commits atomically."
            )

    full: list[ChannelWiringSpec] = []
    for j in range(nmv):
        if j in specs_by_mv:
            full.append(specs_by_mv[j])
        else:
            cap = caps_u[j]
            # Unspecified inactive padded MV slots get a neutral placeholder; active unspecified slots stay truthfully "unknown".
            def_role: WiringRole = "unknown" if cap.active else "direct_actuator"
            dev_id = cap.physical_device_id
            # Guarantee auto-filled device id never collides with a caller-supplied device id
            if dev_id in seen_devs:
                dev_id = f"{dev_id}__mv{j}"
            seen_devs[dev_id] = j
            full.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    mv_name=cap.port_name,
                    physical_device_id=dev_id,
                    write_tag=f"{cap.port_name}.CMD",
                    write_unit=cap.unit,
                    role=def_role,
                )
            )
    return tuple(full)


def _internal_row_names_for_episode(batch: ProcessBatch, episode: int) -> tuple[str, ...]:
    u_rnames = batch.meta.get("unit_row_names")
    if isinstance(u_rnames, (list, tuple)) and len(u_rnames) == batch.n and len(u_rnames[episode]) == batch.ncv:
        return tuple(str(x) for x in u_rnames[episode])
    return tuple(str(x) for x in batch.row_names)


def _resolve_mv_name_to_internal_idx(
    mv_name: str,
    *,
    unit_idx: int,
    spec_u: Any,
    caps_u: tuple[PortCapability, ...],
) -> int:
    matches = [idx for idx, nm in enumerate(spec_u.mv_names) if nm == mv_name]
    if not matches:
        raise ValueError(
            f"ChannelWiringSpec.mv_name={mv_name!r} not found in episode {unit_idx} "
            f"physical mv_names={spec_u.mv_names}"
        )
    internal_slots = [
        int(spec_u.mv_perm[pub_i]) if spec_u.mv_perm is not None else pub_i
        for pub_i in matches
    ]
    if len(internal_slots) > 1:
        active_slots = [s for s in internal_slots if caps_u[s].active]
        if len(active_slots) == 1:
            return active_slots[0]
        raise ValueError(
            f"Ambiguous ChannelWiringSpec.mv_name={mv_name!r} in episode {unit_idx}: "
            f"matches internal MV slots {internal_slots}"
        )
    return internal_slots[0]


def _resolve_pv_name_to_internal_idx(
    pv_name: str,
    *,
    unit_idx: int,
    spec_u: Any,
    rowm_u: torch.Tensor,
) -> int:
    matches = [idx for idx, nm in enumerate(spec_u.row_names) if nm == pv_name]
    if not matches:
        raise ValueError(
            f"ChannelWiringSpec.inner_pv_name={pv_name!r} not found in episode {unit_idx} "
            f"physical row_names={spec_u.row_names}"
        )
    internal_rows = [
        int(spec_u.row_perm[pub_r]) if spec_u.row_perm is not None else pub_r
        for pub_r in matches
    ]
    if len(internal_rows) > 1:
        active_rows = [r for r in internal_rows if bool(rowm_u[r].item() > 0)]
        if len(active_rows) == 1:
            return active_rows[0]
        raise ValueError(
            f"Ambiguous ChannelWiringSpec.inner_pv_name={pv_name!r} in episode {unit_idx}: "
            f"matches internal CV rows {internal_rows}"
        )
    return internal_rows[0]


def compile_wiring_recipe(
    batch: ProcessBatch,
    channels: Union[Sequence[ChannelWiringSpec], Sequence[Sequence[ChannelWiringSpec]]],
    *,
    builtin_regulators: Optional[Any] = None,
    auth_schedule: Optional[AuthScheduleSpec] = None,
    readback_spec: Optional[ReadbackSpec] = None,
) -> ProcessBatch:
    """Compile a declarative per-channel wiring recipe onto any `ProcessBatch` through ONE unified code path.

    Handles `direct_actuator`, `built_in_sp`, `outer_pi_sp`, and `unknown` roles uniformly, with:
      - per-episode physical-port-name binding (`mv_name` / `inner_pv_name`) across heterogeneous-layout batches,
      - per-unit `Sequence[Sequence[ChannelWiringSpec]]` validation against `inspect_plant_port_capabilities(batch, episode=i)`,
      - strict compile-time rejection of:
          * wrapping a port that already has a built-in inner regulator (`role == 'outer_pi_sp'` on
            `has_builtin_regulator=True`),
          * multiple active final write sources targeting the same `physical_device_id` or `mv_idx`,
          * heterogeneous `delay_ticks` inside an atomic `linked_group_id`,
          * 1D index-only `ChannelWiringSpec` broadcast across multi-unit batches whose episodes have
            differing physical slot layouts.
    Explicitly preserves `role == 'unknown'` without silently guessing.
    """
    n = batch.n
    nmv = batch.nmv
    ncv = batch.ncv
    dev = batch.device
    dt = batch.dtype

    # Detect whether `channels` is shared 1D across units or per-unit 2D
    is_shared_1d = len(channels) > 0 and isinstance(channels[0], ChannelWiringSpec)
    per_unit_raw: list[Sequence[ChannelWiringSpec]]
    if is_shared_1d:
        per_unit_raw = [channels] * n  # type: ignore[list-item]
    elif len(channels) == 0:
        per_unit_raw = [()] * n
    else:
        if len(channels) != n:
            raise ValueError(f"Per-unit channels sequence length {len(channels)} != batch.n={n}")
        per_unit_raw = list(channels)  # type: ignore[arg-type]

    batch_caps = inspect_batch_port_capabilities(batch, builtin_regulators=builtin_regulators)
    pub_specs = [batch.public_spec(episode=u, units="physical") for u in range(n)]
    int_mv_names = [tuple(c.port_name for c in batch_caps[u]) for u in range(n)]
    int_row_names = [_internal_row_names_for_episode(batch, u) for u in range(n)]
    rowm_cpu = batch.c["rowm"].detach().cpu()

    # Strict Safety Guard: refuse to silently misbind 1D index-only specs across heterogeneous episode layouts
    if is_shared_1d and n > 1:
        spec0 = pub_specs[0]
        imv0 = int_mv_names[0]
        irow0 = int_row_names[0]
        for ch in channels:  # type: ignore[union-attr]
            if not isinstance(ch, ChannelWiringSpec):
                raise TypeError(f"Expected ChannelWiringSpec, got {type(ch).__name__}")
            if ch.mv_name is None:
                for u in range(1, n):
                    if pub_specs[u].mv_names != spec0.mv_names or int_mv_names[u] != imv0:
                        raise ValueError(
                            f"Episode {u} has a different physical MV slot layout from episode 0 "
                            f"(ep0={spec0.mv_names}, ep{u}={pub_specs[u].mv_names}), so a 1D index-only "
                            f"ChannelWiringSpec (mv_idx={ch.mv_idx}, mv_name=None) would silently misbind "
                            f"physical ports. Provide mv_name (and inner_pv_name for outer_pi_sp) for "
                            f"physical-name binding or pass per-episode specs ch[i]."
                        )
            if ch.inner_pv_name is None and ch.inner_pv_idx is not None:
                pv_i = int(ch.inner_pv_idx)
                if pv_i < 0 or pv_i >= ncv:
                    raise IndexError(f"ChannelWiringSpec.inner_pv_idx={pv_i} out of range for ncv={ncv}")
                for u in range(1, n):
                    if pub_specs[u].row_names[pv_i] != spec0.row_names[pv_i] or int_row_names[u][pv_i] != irow0[pv_i]:
                        raise ValueError(
                            f"Episode {u} has a different physical CV/PV row layout from episode 0 at "
                            f"inner_pv_idx={pv_i} (ep0={irow0[pv_i]!r}, ep{u}={int_row_names[u][pv_i]!r}), "
                            f"so a 1D index-only inner_pv_idx would silently misbind physical loops. "
                            f"Provide inner_pv_name for physical-name binding or pass per-episode specs ch[i]."
                        )

    batch_active_mvs = (
        frozenset(j for j in range(nmv) if any(batch_caps[u_i][j].active for u_i in range(n)))
        if n > 1
        else frozenset()
    )
    unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
    for u in range(n):
        by_mv: dict[int, ChannelWiringSpec] = {}
        spec_u = pub_specs[u]
        caps_u = batch_caps[u]
        for ch in per_unit_raw[u]:
            if not isinstance(ch, ChannelWiringSpec):
                raise TypeError(f"Expected ChannelWiringSpec, got {type(ch).__name__}")
            if ch.mv_name is not None:
                resolved_mv = _resolve_mv_name_to_internal_idx(
                    str(ch.mv_name), unit_idx=u, spec_u=spec_u, caps_u=caps_u
                )
                if not is_shared_1d and ch.mv_idx is not None and int(ch.mv_idx) != resolved_mv:
                    raise ValueError(
                        f"Conflicting mv_idx={ch.mv_idx} and mv_name={ch.mv_name!r} (resolves to {resolved_mv}) "
                        f"on unit={u}"
                    )
            else:
                assert ch.mv_idx is not None
                resolved_mv = int(ch.mv_idx)

            if ch.inner_pv_name is not None:
                resolved_pv: Optional[int] = _resolve_pv_name_to_internal_idx(
                    str(ch.inner_pv_name), unit_idx=u, spec_u=spec_u, rowm_u=rowm_cpu[u]
                )
                if not is_shared_1d and ch.inner_pv_idx is not None and int(ch.inner_pv_idx) != resolved_pv:
                    raise ValueError(
                        f"Conflicting inner_pv_idx={ch.inner_pv_idx} and inner_pv_name={ch.inner_pv_name!r} "
                        f"(resolves to {resolved_pv}) on unit={u}"
                    )
            else:
                resolved_pv = int(ch.inner_pv_idx) if ch.inner_pv_idx is not None else None

            if resolved_mv in by_mv:
                raise ValueError(
                    f"Multiple active final write sources target the same physical device/drive: "
                    f"duplicate mv_idx={resolved_mv} (unit={u})"
                )
            resolved_ch = replace(ch, mv_idx=resolved_mv, inner_pv_idx=resolved_pv)
            by_mv[resolved_mv] = resolved_ch
        unit_specs.append(
            _validate_unit_channels(
                u,
                by_mv,
                caps_u,
                nmv=nmv,
                ncv=ncv,
                padded_inactive_mvs=batch_active_mvs,
            )
        )

    role_id = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    period_ticks = torch.ones((n, nmv), dtype=torch.long, device=dev)
    delay_ticks = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    readback_source_id = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    fallback_id = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    inner_pv_idx = torch.full((n, nmv), -1, dtype=torch.long, device=dev)
    kp = torch.zeros((n, nmv), dtype=dt, device=dev)
    ti = torch.full((n, nmv), 1e9, dtype=dt, device=dev)
    anti_windup = torch.ones((n, nmv), dtype=torch.bool, device=dev)
    linked_group_id = torch.full((n, nmv), -1, dtype=torch.long, device=dev)
    expose_role_to_policy = torch.ones((n, nmv), dtype=torch.bool, device=dev)
    has_initial_sp = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    initial_sp = torch.zeros((n, nmv), dtype=dt, device=dev)
    initial_remote_auth = torch.ones((n, nmv), dtype=torch.bool, device=dev)
    initial_local_manual = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    has_sp_lo = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    sp_lo = torch.zeros((n, nmv), dtype=dt, device=dev)
    has_sp_hi = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    sp_hi = torch.ones((n, nmv), dtype=dt, device=dev)
    write_offset = torch.zeros((n, nmv), dtype=dt, device=dev)
    write_scale = torch.ones((n, nmv), dtype=dt, device=dev)
    write_tag_id = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    zero_delta_policy_id = torch.full((n, nmv), ZERO_DELTA_NO_SEND, dtype=torch.long, device=dev)
    in_flight_policy_id = torch.full((n, nmv), IN_FLIGHT_ORDERED_PIPELINED, dtype=torch.long, device=dev)
    ack_timeout_ticks = torch.full((n, nmv), -1, dtype=torch.long, device=dev)
    prior_provenance_id = torch.full((n, nmv), PRIOR_PROV_BARE_ACTUATOR, dtype=torch.long, device=dev)
    write_point_prior_known = torch.ones((n, nmv), dtype=torch.bool, device=dev)
    certified_gain_sign = torch.zeros((n, nmv), dtype=dt, device=dev)

    phys_ids_all: list[tuple[str, ...]] = []
    tags_all: list[tuple[str, ...]] = []
    units_all: list[tuple[str, ...]] = []
    gnames_all: list[tuple[Optional[str], ...]] = []

    for u in range(n):
        specs_u = unit_specs[u]
        phys_ids_all.append(tuple(ch.physical_device_id for ch in specs_u))
        tags_all.append(tuple(ch.write_tag for ch in specs_u))
        units_all.append(tuple(ch.write_unit for ch in specs_u))
        gnames_all.append(tuple(ch.linked_group_id for ch in specs_u))
        for j, ch in enumerate(specs_u):
            role_id[u, j] = ROLE_TO_ID[ch.role]
            period_ticks[u, j] = int(ch.period_ticks)
            delay_ticks[u, j] = int(ch.delay_ticks)
            readback_source_id[u, j] = READBACK_TO_ID[ch.readback_source]
            fallback_id[u, j] = FALLBACK_TO_ID[ch.fallback_on_remote_loss]
            inner_pv_idx[u, j] = int(ch.inner_pv_idx) if ch.inner_pv_idx is not None else -1
            kp[u, j] = float(ch.kp)
            ti[u, j] = float(ch.ti)
            anti_windup[u, j] = bool(ch.anti_windup)
            linked_group_id[u, j] = stable_group_id(ch.linked_group_id)
            expose_role_to_policy[u, j] = bool(ch.expose_role_to_policy)
            if ch.initial_sp is not None:
                has_initial_sp[u, j] = True
                initial_sp[u, j] = float(ch.initial_sp)
            initial_remote_auth[u, j] = bool(ch.initial_remote_auth)
            initial_local_manual[u, j] = bool(ch.initial_local_manual)
            if ch.sp_lo is not None:
                has_sp_lo[u, j] = True
                sp_lo[u, j] = float(ch.sp_lo)
            if ch.sp_hi is not None:
                has_sp_hi[u, j] = True
                sp_hi[u, j] = float(ch.sp_hi)
            _validate_write_affine_for_dtype(ch.write_scale, ch.write_offset, dt, unit=u, mv_idx=j)
            write_offset[u, j] = float(ch.write_offset)
            write_scale[u, j] = float(ch.write_scale)
            write_tag_id[u, j] = stable_tag_id(ch.write_tag)
            zero_delta_policy_id[u, j] = ZERO_DELTA_TO_ID[ch.zero_delta_policy]
            in_flight_policy_id[u, j] = IN_FLIGHT_POLICY_TO_ID[ch.in_flight_policy]
            ack_timeout_ticks[u, j] = int(ch.ack_timeout_ticks) if ch.ack_timeout_ticks is not None else -1
            prov_id_j, wp_known_j, cert_sgn_j = _resolve_channel_prior_provenance(ch)
            prior_provenance_id[u, j] = prov_id_j
            write_point_prior_known[u, j] = wp_known_j
            certified_gain_sign[u, j] = cert_sgn_j

    active_point_id = torch.arange(nmv, dtype=torch.long, device=dev)[None, :].expand(n, nmv).clone()
    point_table = PointTable.from_channel_specs(unit_specs)
    sched_compiled: Optional[AuthScheduleSpec] = None
    if auth_schedule is not None:
        if auth_schedule.batch_size != n or auth_schedule.nmv != nmv:
            raise ValueError(
                f"auth_schedule shape mismatch: got {(auth_schedule.batch_size, auth_schedule.nmv)}, "
                f"expected {(n, nmv)}"
            )
        sched_compiled = auth_schedule.to(dev)
    rb_compiled: Optional[ReadbackSpec] = None
    if readback_spec is not None:
        if readback_spec.batch_size != n or readback_spec.nmv != nmv:
            raise ValueError(
                f"readback_spec shape mismatch: got {(readback_spec.batch_size, readback_spec.nmv)}, "
                f"expected {(n, nmv)}"
            )
        rb_compiled = readback_spec.to(dev)

    compiled = CompiledWiring(
        role_id=role_id,
        period_ticks=period_ticks,
        delay_ticks=delay_ticks,
        readback_source_id=readback_source_id,
        fallback_id=fallback_id,
        inner_pv_idx=inner_pv_idx,
        kp=kp,
        ti=ti,
        anti_windup=anti_windup,
        linked_group_id=linked_group_id,
        expose_role_to_policy=expose_role_to_policy,
        has_initial_sp=has_initial_sp,
        initial_sp=initial_sp,
        initial_remote_auth=initial_remote_auth,
        initial_local_manual=initial_local_manual,
        has_sp_lo=has_sp_lo,
        sp_lo=sp_lo,
        has_sp_hi=has_sp_hi,
        sp_hi=sp_hi,
        write_offset=write_offset,
        write_scale=write_scale,
        write_tag_id=write_tag_id,
        active_point_id=active_point_id,
        zero_delta_policy_id=zero_delta_policy_id,
        in_flight_policy_id=in_flight_policy_id,
        ack_timeout_ticks=ack_timeout_ticks,
        prior_provenance_id=prior_provenance_id,
        write_point_prior_known=write_point_prior_known,
        certified_gain_sign=certified_gain_sign,
        physical_device_ids=tuple(phys_ids_all),
        write_tags=tuple(tags_all),
        write_units=tuple(units_all),
        linked_group_names=tuple(gnames_all),
        channel_specs=tuple(unit_specs),
        port_capabilities=batch_caps,
        point_table=point_table,
        auth_schedule=sched_compiled,
        readback_spec=rb_compiled,
    )
    return batch.with_wiring(compiled)


# ----------------------------------------------------------------------
# In-Flight Delayed Command Queue, Per-Write-Point History, WiringSimState
# ----------------------------------------------------------------------
@dataclass
class InFlightQueue:
    """Fixed-depth batched delayed-command buffer `(B, Q, nmv)` supporting lossless snapshot/slice/concat."""

    valid: torch.Tensor               # (B, Q, nmv) bool
    value: torch.Tensor               # (B, Q, nmv) float
    deliver_tick: torch.Tensor        # (B, Q, nmv) int64
    valid_until_tick: torch.Tensor    # (B, Q, nmv) int64
    issued_auth_epoch: torch.Tensor   # (B, Q, nmv) int64
    write_tag_id: torch.Tensor        # (B, Q, nmv) int64
    linked_group_id: torch.Tensor     # (B, Q, nmv) int64
    seq_id: torch.Tensor              # (B, Q, nmv) int64
    request_id: torch.Tensor          # (B, Q, nmv) int64 (-1 when empty)
    sent_clipped: torch.Tensor        # (B, Q, nmv) bool (whether sent target was clipped at send time)
    send_tick: torch.Tensor           # (B, Q, nmv) int64 (-1 when empty; decision tick when enqueued)

    @property
    def batch_size(self) -> int:
        return int(self.valid.shape[0])

    @property
    def depth(self) -> int:
        return int(self.valid.shape[1])

    @property
    def nmv(self) -> int:
        return int(self.valid.shape[2])

    @property
    def has_in_flight_mask(self) -> torch.Tensor:
        """`(B, nmv)` bool mask indicating channels with at least one pending in-flight command."""
        return self.valid.any(dim=1)

    def in_flight_count(self: Union["InFlightQueue", "WiringSimState", SimState]) -> torch.Tensor:
        """Return `(B, nmv)` int64 count of pending in-flight commands.

        Works both as `queue.in_flight_count()` and `InFlightQueue.in_flight_count(state)`.
        """
        if isinstance(self, InFlightQueue):
            return self.valid.long().sum(dim=1)
        ws = self.wiring_state if isinstance(self, SimState) else self
        if ws is None:
            raise ValueError("in_flight_count requires a SimState with initialized wiring_state")
        return ws.in_flight.valid.long().sum(dim=1)

    @classmethod
    def empty(
        cls,
        batch_size: int,
        depth: int,
        nmv: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "InFlightQueue":
        q = max(int(depth), 2)
        return cls(
            valid=torch.zeros((batch_size, q, nmv), dtype=torch.bool, device=device),
            value=torch.zeros((batch_size, q, nmv), dtype=dtype, device=device),
            deliver_tick=torch.zeros((batch_size, q, nmv), dtype=torch.long, device=device),
            valid_until_tick=torch.full((batch_size, q, nmv), BIG, dtype=torch.long, device=device),
            issued_auth_epoch=torch.zeros((batch_size, q, nmv), dtype=torch.long, device=device),
            write_tag_id=torch.zeros((batch_size, q, nmv), dtype=torch.long, device=device),
            linked_group_id=torch.full((batch_size, q, nmv), -1, dtype=torch.long, device=device),
            seq_id=torch.zeros((batch_size, q, nmv), dtype=torch.long, device=device),
            request_id=torch.full((batch_size, q, nmv), -1, dtype=torch.long, device=device),
            sent_clipped=torch.zeros((batch_size, q, nmv), dtype=torch.bool, device=device),
            send_tick=torch.full((batch_size, q, nmv), -1, dtype=torch.long, device=device),
        )

    def clone(self) -> "InFlightQueue":
        return InFlightQueue(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "InFlightQueue":
        return InFlightQueue(**{f.name: _move_tensor(getattr(self, f.name), device, dtype) for f in fields(self)})

    def select_units(self, idx: torch.Tensor) -> "InFlightQueue":
        return InFlightQueue(**{f.name: getattr(self, f.name)[idx].clone() for f in fields(self)})

    def pad_depth(self, new_depth: int) -> "InFlightQueue":
        target = int(new_depth)
        if target <= self.depth:
            return self.clone()
        extra = target - self.depth
        # `InFlightQueue.empty()` clamps depth >= 2; slice exact `extra` slots so `depth + 1` works!
        pad_q = InFlightQueue.empty(
            self.batch_size, max(extra, 2), self.nmv, device=self.valid.device, dtype=self.value.dtype
        )
        return InFlightQueue(
            **{
                f.name: torch.cat([getattr(self, f.name), getattr(pad_q, f.name)[:, :extra, :]], dim=1)
                for f in fields(self)
            }
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name).clone() for f in fields(self)}

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "InFlightQueue":
        kw: dict[str, torch.Tensor] = {}
        for f in fields(cls):
            if f.name in sd:
                kw[f.name] = sd[f.name].clone()
            elif f.name == "request_id":
                kw[f.name] = torch.full_like(sd["seq_id"], -1)
            elif f.name == "sent_clipped":
                kw[f.name] = torch.zeros_like(sd["valid"])
            elif f.name == "send_tick":
                kw[f.name] = torch.full_like(sd["seq_id"], -1)
            else:
                raise KeyError(f"Missing InFlightQueue state_dict field {f.name!r}")
        return cls(**kw)


@dataclass
class WritePointHistory:
    """Dense contiguous `(T_cap, B, nmv)` per-tick wiring history block (zero `.nonzero()`, constant memory).

    Static per-instance point metadata (device ID, write tag, write unit, affine scale/offset,
    readback source, role) lives in `PointTable` and is referenced purely by integer `point_ids`.
    Total tensor byte footprint depends ONLY on `(T_cap, B, nmv)` — invariant to tag naming or
    per-unit prefixing.
    """

    ticks: torch.Tensor      # (cap,) int64
    values: torch.Tensor     # (cap, B, nmv) float (in each unit's own `write_unit`)
    point_ids: torch.Tensor  # (cap, B, nmv) int64 (index into unit `i`'s `PointTable`)
    valid: torch.Tensor      # (cap, B, nmv) bool
    adopted: torch.Tensor    # (cap, B, nmv) bool
    length: int = 0

    def __post_init__(self) -> None:
        self._tail: list[int] = [int(self.length)]

    @property
    def capacity(self) -> int:
        return int(self.ticks.shape[0])

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[1])

    @property
    def nmv(self) -> int:
        return int(self.values.shape[2])

    def history_tensor_bytes(self) -> int:
        """Return total allocated byte footprint of all dense history tensors."""
        return sum(
            int(t.numel()) * int(t.element_size())
            for t in (self.ticks, self.values, self.point_ids, self.valid, self.adopted)
        )

    @classmethod
    def empty(
        cls,
        *,
        batch_size: int,
        nmv: int,
        device: torch.device,
        dtype: torch.dtype,
        capacity: int = 16,
    ) -> "WritePointHistory":
        cap = max(int(capacity), 4)
        b = int(batch_size)
        m = int(nmv)
        return cls(
            ticks=torch.zeros((cap,), dtype=torch.long, device=device),
            values=torch.zeros((cap, b, m), dtype=dtype, device=device),
            point_ids=torch.full((cap, b, m), -1, dtype=torch.long, device=device),
            valid=torch.zeros((cap, b, m), dtype=torch.bool, device=device),
            adopted=torch.zeros((cap, b, m), dtype=torch.bool, device=device),
            length=0,
        )

    def clone(self) -> "WritePointHistory":
        out = WritePointHistory(
            ticks=self.ticks.clone(),
            values=self.values.clone(),
            point_ids=self.point_ids.clone(),
            valid=self.valid.clone(),
            adopted=self.adopted.clone(),
            length=int(self.length),
        )
        ln = int(self.length)
        if self._tail[0] > ln:
            out.ticks[ln:].zero_()
            out.values[ln:].zero_()
            out.point_ids[ln:].fill_(-1)
            out.valid[ln:].zero_()
            out.adopted[ln:].zero_()
        return out

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "WritePointHistory":
        return WritePointHistory(
            ticks=_move_tensor(self.ticks, device, None),
            values=_move_tensor(self.values, device, dtype),
            point_ids=_move_tensor(self.point_ids, device, None),
            valid=_move_tensor(self.valid, device, None),
            adopted=_move_tensor(self.adopted, device, None),
            length=int(self.length),
        )

    def select_units(self, idx: torch.Tensor) -> "WritePointHistory":
        out = WritePointHistory(
            ticks=self.ticks.clone(),
            values=self.values[:, idx, :].clone(),
            point_ids=self.point_ids[:, idx, :].clone(),
            valid=self.valid[:, idx, :].clone(),
            adopted=self.adopted[:, idx, :].clone(),
            length=int(self.length),
        )
        ln = int(self.length)
        if self._tail[0] > ln:
            out.ticks[ln:].zero_()
            out.values[ln:].zero_()
            out.point_ids[ln:].fill_(-1)
            out.valid[ln:].zero_()
            out.adopted[ln:].zero_()
        return out

    def pad_capacity(self, new_cap: int) -> "WritePointHistory":
        if new_cap <= self.capacity:
            return self.clone()
        extra = new_cap - self.capacity
        dev = self.ticks.device
        b = self.batch_size
        m = self.nmv
        ln = int(self.length)
        if self._tail[0] > ln:
            extra_full = new_cap - ln
            return WritePointHistory(
                ticks=torch.cat([self.ticks[:ln], torch.zeros((extra_full,), dtype=torch.long, device=dev)], dim=0),
                values=torch.cat([self.values[:ln], torch.zeros((extra_full, b, m), dtype=self.values.dtype, device=dev)], dim=0),
                point_ids=torch.cat([self.point_ids[:ln], torch.full((extra_full, b, m), -1, dtype=torch.long, device=dev)], dim=0),
                valid=torch.cat([self.valid[:ln], torch.zeros((extra_full, b, m), dtype=torch.bool, device=dev)], dim=0),
                adopted=torch.cat([self.adopted[:ln], torch.zeros((extra_full, b, m), dtype=torch.bool, device=dev)], dim=0),
                length=ln,
            )
        return WritePointHistory(
            ticks=torch.cat([self.ticks, torch.zeros((extra,), dtype=torch.long, device=dev)], dim=0),
            values=torch.cat([self.values, torch.zeros((extra, b, m), dtype=self.values.dtype, device=dev)], dim=0),
            point_ids=torch.cat([self.point_ids, torch.full((extra, b, m), -1, dtype=torch.long, device=dev)], dim=0),
            valid=torch.cat([self.valid, torch.zeros((extra, b, m), dtype=torch.bool, device=dev)], dim=0),
            adopted=torch.cat([self.adopted, torch.zeros((extra, b, m), dtype=torch.bool, device=dev)], dim=0),
            length=ln,
        )

    def append_step(
        self,
        *,
        tick: int,
        values: torch.Tensor,
        point_ids: torch.Tensor,
        valid: torch.Tensor,
        adopted: torch.Tensor,
    ) -> "WritePointHistory":
        """Persistent O(1) dense append at step `self.length` (zero `.nonzero()`, zero host sync, COW on branch)."""
        pos = int(self.length)
        if pos >= self.capacity:
            new_cap = self.capacity
            while new_cap <= pos:
                new_cap *= 2
            cur = self.pad_capacity(new_cap)
            cur.length = pos + 1
            cur._tail[0] = pos + 1
        elif self._tail[0] == pos and not torch.compiler.is_compiling():
            cur = WritePointHistory(
                ticks=self.ticks,
                values=self.values,
                point_ids=self.point_ids,
                valid=self.valid,
                adopted=self.adopted,
                length=pos + 1,
            )
            cur._tail = self._tail
            self._tail[0] = pos + 1
        else:
            cur = self.clone()
            cur.length = pos + 1
            cur._tail[0] = pos + 1
        dev = cur.values.device
        cur.ticks[pos].fill_(int(tick))
        cur.values[pos] = values if (values.device == dev and values.dtype == cur.values.dtype) else values.to(device=dev, dtype=cur.values.dtype)
        cur.point_ids[pos] = point_ids if (point_ids.device == dev and point_ids.dtype == torch.long) else point_ids.to(device=dev, dtype=torch.long)
        cur.valid[pos] = valid if (valid.device == dev and valid.dtype == torch.bool) else valid.to(device=dev, dtype=torch.bool)
        cur.adopted[pos] = adopted if (adopted.device == dev and adopted.dtype == torch.bool) else adopted.to(device=dev, dtype=torch.bool)
        return cur

    @classmethod
    def where(cls, mask: torch.Tensor, a: "WritePointHistory", b: "WritePointHistory") -> "WritePointHistory":
        cap = max(a.capacity, b.capacity)
        ha = a.pad_capacity(cap)
        hb = b.pad_capacity(cap)
        m3 = mask.to(device=ha.values.device, dtype=torch.bool)[None, :, None]
        new_len = max(int(ha.length), int(hb.length))
        ticks_out = ha.ticks.clone() if int(ha.length) >= int(hb.length) else hb.ticks.clone()
        return cls(
            ticks=ticks_out,
            values=torch.where(m3, ha.values, hb.values),
            point_ids=torch.where(m3, ha.point_ids, hb.point_ids),
            valid=torch.where(m3, ha.valid, hb.valid),
            adopted=torch.where(m3, ha.adopted, hb.adopted),
            length=new_len,
        )

    @classmethod
    def concat(
        cls,
        histories: Sequence["WritePointHistory"],
        *,
        order: Optional[torch.Tensor] = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "WritePointHistory":
        max_cap = max(h.capacity for h in histories)
        padded = [h.pad_capacity(max_cap).to(device, dtype) for h in histories]
        max_len = max(int(h.length) for h in padded)
        ref = next(h for h in padded if int(h.length) == max_len)

        def _cat_b(xs: list[torch.Tensor]) -> torch.Tensor:
            out = torch.cat(xs, dim=1)
            return out[:, order, :].clone() if order is not None else out

        return cls(
            ticks=ref.ticks.clone(),
            values=_cat_b([h.values for h in padded]),
            point_ids=_cat_b([h.point_ids for h in padded]),
            valid=_cat_b([h.valid for h in padded]),
            adopted=_cat_b([h.adopted for h in padded]),
            length=max_len,
        )

    def state_dict(self) -> dict[str, Any]:
        c = self.clone()
        return {
            "ticks": c.ticks,
            "values": c.values,
            "point_ids": c.point_ids,
            "valid": c.valid,
            "adopted": c.adopted,
            "length": int(c.length),
        }

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "WritePointHistory":
        return cls(
            ticks=sd["ticks"].clone(),
            values=sd["values"].clone(),
            point_ids=sd["point_ids"].clone(),
            valid=sd["valid"].clone(),
            adopted=sd["adopted"].clone(),
            length=int(sd["length"]),
        )


DenseWiringHistory = WritePointHistory


@dataclass
class RequestLedger:
    """Compact dense `(cap, B, nmv)` per-tick request send/settlement ledger (zero `.nonzero()`, constant memory)."""

    ticks: torch.Tensor               # (cap,) int64
    write_window_open: torch.Tensor   # (cap, B, nmv) bool
    packet_sent: torch.Tensor         # (cap, B, nmv) bool
    sent_request_id: torch.Tensor     # (cap, B, nmv) int64 (-1 if not sent)
    sent_clipped: torch.Tensor        # (cap, B, nmv) bool
    settled_request_id: torch.Tensor  # (cap, B, nmv) int64 (-1 if nothing settled)
    settled_status: torch.Tensor      # (cap, B, nmv) int64 (SETTLE_*)
    settled_clipped: torch.Tensor     # (cap, B, nmv) bool
    length: int = 0

    def __post_init__(self) -> None:
        self._tail: list[int] = [int(self.length)]

    @property
    def capacity(self) -> int:
        return int(self.ticks.shape[0])

    @property
    def batch_size(self) -> int:
        return int(self.packet_sent.shape[1])

    @property
    def nmv(self) -> int:
        return int(self.packet_sent.shape[2])

    @classmethod
    def empty(
        cls,
        *,
        batch_size: int,
        nmv: int,
        device: torch.device,
        capacity: int = 16,
    ) -> "RequestLedger":
        cap = max(int(capacity), 4)
        b = int(batch_size)
        m = int(nmv)
        return cls(
            ticks=torch.zeros((cap,), dtype=torch.long, device=device),
            write_window_open=torch.zeros((cap, b, m), dtype=torch.bool, device=device),
            packet_sent=torch.zeros((cap, b, m), dtype=torch.bool, device=device),
            sent_request_id=torch.full((cap, b, m), -1, dtype=torch.long, device=device),
            sent_clipped=torch.zeros((cap, b, m), dtype=torch.bool, device=device),
            settled_request_id=torch.full((cap, b, m), -1, dtype=torch.long, device=device),
            settled_status=torch.zeros((cap, b, m), dtype=torch.long, device=device),
            settled_clipped=torch.zeros((cap, b, m), dtype=torch.bool, device=device),
            length=0,
        )

    def clone(self) -> "RequestLedger":
        out = RequestLedger(
            ticks=self.ticks.clone(),
            write_window_open=self.write_window_open.clone(),
            packet_sent=self.packet_sent.clone(),
            sent_request_id=self.sent_request_id.clone(),
            sent_clipped=self.sent_clipped.clone(),
            settled_request_id=self.settled_request_id.clone(),
            settled_status=self.settled_status.clone(),
            settled_clipped=self.settled_clipped.clone(),
            length=int(self.length),
        )
        ln = int(self.length)
        if self._tail[0] > ln:
            out.ticks[ln:].zero_()
            out.write_window_open[ln:].zero_()
            out.packet_sent[ln:].zero_()
            out.sent_request_id[ln:].fill_(-1)
            out.sent_clipped[ln:].zero_()
            out.settled_request_id[ln:].fill_(-1)
            out.settled_status[ln:].zero_()
            out.settled_clipped[ln:].zero_()
        return out

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "RequestLedger":
        _ = dtype
        return RequestLedger(
            ticks=_move_tensor(self.ticks, device, None),
            write_window_open=_move_tensor(self.write_window_open, device, None),
            packet_sent=_move_tensor(self.packet_sent, device, None),
            sent_request_id=_move_tensor(self.sent_request_id, device, None),
            sent_clipped=_move_tensor(self.sent_clipped, device, None),
            settled_request_id=_move_tensor(self.settled_request_id, device, None),
            settled_status=_move_tensor(self.settled_status, device, None),
            settled_clipped=_move_tensor(self.settled_clipped, device, None),
            length=int(self.length),
        )

    def select_units(self, idx: torch.Tensor) -> "RequestLedger":
        out = RequestLedger(
            ticks=self.ticks.clone(),
            write_window_open=self.write_window_open[:, idx, :].clone(),
            packet_sent=self.packet_sent[:, idx, :].clone(),
            sent_request_id=self.sent_request_id[:, idx, :].clone(),
            sent_clipped=self.sent_clipped[:, idx, :].clone(),
            settled_request_id=self.settled_request_id[:, idx, :].clone(),
            settled_status=self.settled_status[:, idx, :].clone(),
            settled_clipped=self.settled_clipped[:, idx, :].clone(),
            length=int(self.length),
        )
        ln = int(self.length)
        if self._tail[0] > ln:
            out.ticks[ln:].zero_()
            out.write_window_open[ln:].zero_()
            out.packet_sent[ln:].zero_()
            out.sent_request_id[ln:].fill_(-1)
            out.sent_clipped[ln:].zero_()
            out.settled_request_id[ln:].fill_(-1)
            out.settled_status[ln:].zero_()
            out.settled_clipped[ln:].zero_()
        return out

    def pad_capacity(self, new_cap: int) -> "RequestLedger":
        if new_cap <= self.capacity:
            return self.clone()
        extra = new_cap - self.capacity
        dev = self.ticks.device
        b, m = self.batch_size, self.nmv
        ln = int(self.length)
        if self._tail[0] > ln:
            extra_full = new_cap - ln
            return RequestLedger(
                ticks=torch.cat([self.ticks[:ln], torch.zeros((extra_full,), dtype=torch.long, device=dev)], dim=0),
                write_window_open=torch.cat([self.write_window_open[:ln], torch.zeros((extra_full, b, m), dtype=torch.bool, device=dev)], dim=0),
                packet_sent=torch.cat([self.packet_sent[:ln], torch.zeros((extra_full, b, m), dtype=torch.bool, device=dev)], dim=0),
                sent_request_id=torch.cat([self.sent_request_id[:ln], torch.full((extra_full, b, m), -1, dtype=torch.long, device=dev)], dim=0),
                sent_clipped=torch.cat([self.sent_clipped[:ln], torch.zeros((extra_full, b, m), dtype=torch.bool, device=dev)], dim=0),
                settled_request_id=torch.cat([self.settled_request_id[:ln], torch.full((extra_full, b, m), -1, dtype=torch.long, device=dev)], dim=0),
                settled_status=torch.cat([self.settled_status[:ln], torch.zeros((extra_full, b, m), dtype=torch.long, device=dev)], dim=0),
                settled_clipped=torch.cat([self.settled_clipped[:ln], torch.zeros((extra_full, b, m), dtype=torch.bool, device=dev)], dim=0),
                length=ln,
            )
        return RequestLedger(
            ticks=torch.cat([self.ticks, torch.zeros((extra,), dtype=torch.long, device=dev)], dim=0),
            write_window_open=torch.cat([self.write_window_open, torch.zeros((extra, b, m), dtype=torch.bool, device=dev)], dim=0),
            packet_sent=torch.cat([self.packet_sent, torch.zeros((extra, b, m), dtype=torch.bool, device=dev)], dim=0),
            sent_request_id=torch.cat([self.sent_request_id, torch.full((extra, b, m), -1, dtype=torch.long, device=dev)], dim=0),
            sent_clipped=torch.cat([self.sent_clipped, torch.zeros((extra, b, m), dtype=torch.bool, device=dev)], dim=0),
            settled_request_id=torch.cat([self.settled_request_id, torch.full((extra, b, m), -1, dtype=torch.long, device=dev)], dim=0),
            settled_status=torch.cat([self.settled_status, torch.zeros((extra, b, m), dtype=torch.long, device=dev)], dim=0),
            settled_clipped=torch.cat([self.settled_clipped, torch.zeros((extra, b, m), dtype=torch.bool, device=dev)], dim=0),
            length=ln,
        )

    def append_step(
        self,
        *,
        tick: int,
        write_window_open: torch.Tensor,
        packet_sent: torch.Tensor,
        sent_request_id: torch.Tensor,
        sent_clipped: torch.Tensor,
        settled_request_id: torch.Tensor,
        settled_status: torch.Tensor,
        settled_clipped: torch.Tensor,
    ) -> "RequestLedger":
        pos = int(self.length)
        if pos >= self.capacity:
            new_cap = self.capacity
            while new_cap <= pos:
                new_cap *= 2
            cur = self.pad_capacity(new_cap)
            cur.length = pos + 1
            cur._tail[0] = pos + 1
        elif self._tail[0] == pos and not torch.compiler.is_compiling():
            cur = RequestLedger(
                ticks=self.ticks,
                write_window_open=self.write_window_open,
                packet_sent=self.packet_sent,
                sent_request_id=self.sent_request_id,
                sent_clipped=self.sent_clipped,
                settled_request_id=self.settled_request_id,
                settled_status=self.settled_status,
                settled_clipped=self.settled_clipped,
                length=pos + 1,
            )
            cur._tail = self._tail
            self._tail[0] = pos + 1
        else:
            cur = self.clone()
            cur.length = pos + 1
            cur._tail[0] = pos + 1
        dev = cur.ticks.device
        cur.ticks[pos].fill_(int(tick))
        cur.write_window_open[pos] = write_window_open if (write_window_open.device == dev and write_window_open.dtype == torch.bool) else write_window_open.to(device=dev, dtype=torch.bool)
        cur.packet_sent[pos] = packet_sent if (packet_sent.device == dev and packet_sent.dtype == torch.bool) else packet_sent.to(device=dev, dtype=torch.bool)
        cur.sent_request_id[pos] = sent_request_id if (sent_request_id.device == dev and sent_request_id.dtype == torch.long) else sent_request_id.to(device=dev, dtype=torch.long)
        cur.sent_clipped[pos] = sent_clipped if (sent_clipped.device == dev and sent_clipped.dtype == torch.bool) else sent_clipped.to(device=dev, dtype=torch.bool)
        cur.settled_request_id[pos] = settled_request_id if (settled_request_id.device == dev and settled_request_id.dtype == torch.long) else settled_request_id.to(device=dev, dtype=torch.long)
        cur.settled_status[pos] = settled_status if (settled_status.device == dev and settled_status.dtype == torch.long) else settled_status.to(device=dev, dtype=torch.long)
        cur.settled_clipped[pos] = settled_clipped if (settled_clipped.device == dev and settled_clipped.dtype == torch.bool) else settled_clipped.to(device=dev, dtype=torch.bool)
        return cur

    def summary(self) -> dict[str, torch.Tensor]:
        """Return `(B, nmv)` int64 cumulative counts over recorded ticks `0..length-1`."""
        t = int(self.length)
        st = self.settled_status[:t]
        return {
            "write_window_open": self.write_window_open[:t].long().sum(dim=0),
            "packets_sent": self.packet_sent[:t].long().sum(dim=0),
            "sent_clipped": self.sent_clipped[:t].long().sum(dim=0),
            "settled_adopted": (st == SETTLE_ADOPTED).long().sum(dim=0),
            "settled_rejected": ((st != SETTLE_NONE) & (st != SETTLE_ADOPTED)).long().sum(dim=0),
            "settled_clipped": (self.settled_clipped[:t] & (st == SETTLE_ADOPTED)).long().sum(dim=0),
        }

    @classmethod
    def where(cls, mask: torch.Tensor, a: "RequestLedger", b: "RequestLedger") -> "RequestLedger":
        cap = max(a.capacity, b.capacity)
        ha = a.pad_capacity(cap)
        hb = b.pad_capacity(cap)
        m3 = mask.to(device=ha.ticks.device, dtype=torch.bool)[None, :, None]
        new_len = max(int(ha.length), int(hb.length))
        ticks_out = ha.ticks.clone() if int(ha.length) >= int(hb.length) else hb.ticks.clone()
        return cls(
            ticks=ticks_out,
            write_window_open=torch.where(m3, ha.write_window_open, hb.write_window_open),
            packet_sent=torch.where(m3, ha.packet_sent, hb.packet_sent),
            sent_request_id=torch.where(m3, ha.sent_request_id, hb.sent_request_id),
            sent_clipped=torch.where(m3, ha.sent_clipped, hb.sent_clipped),
            settled_request_id=torch.where(m3, ha.settled_request_id, hb.settled_request_id),
            settled_status=torch.where(m3, ha.settled_status, hb.settled_status),
            settled_clipped=torch.where(m3, ha.settled_clipped, hb.settled_clipped),
            length=new_len,
        )

    @classmethod
    def concat(
        cls,
        ledgers: Sequence["RequestLedger"],
        *,
        order: Optional[torch.Tensor] = None,
        device: torch.device,
    ) -> "RequestLedger":
        max_cap = max(l.capacity for l in ledgers)
        padded = [l.pad_capacity(max_cap).to(device) for l in ledgers]
        max_len = max(int(l.length) for l in padded)
        ref = next(l for l in padded if int(l.length) == max_len)

        def _cat_b(xs: list[torch.Tensor]) -> torch.Tensor:
            out = torch.cat(xs, dim=1)
            return out[:, order, :].clone() if order is not None else out

        return cls(
            ticks=ref.ticks.clone(),
            write_window_open=_cat_b([l.write_window_open for l in padded]),
            packet_sent=_cat_b([l.packet_sent for l in padded]),
            sent_request_id=_cat_b([l.sent_request_id for l in padded]),
            sent_clipped=_cat_b([l.sent_clipped for l in padded]),
            settled_request_id=_cat_b([l.settled_request_id for l in padded]),
            settled_status=_cat_b([l.settled_status for l in padded]),
            settled_clipped=_cat_b([l.settled_clipped for l in padded]),
            length=max_len,
        )

    def state_dict(self) -> dict[str, Any]:
        c = self.clone()
        return {
            "ticks": c.ticks,
            "write_window_open": c.write_window_open,
            "packet_sent": c.packet_sent,
            "sent_request_id": c.sent_request_id,
            "sent_clipped": c.sent_clipped,
            "settled_request_id": c.settled_request_id,
            "settled_status": c.settled_status,
            "settled_clipped": c.settled_clipped,
            "length": int(c.length),
        }

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "RequestLedger":
        return cls(
            ticks=sd["ticks"].clone(),
            write_window_open=sd["write_window_open"].clone(),
            packet_sent=sd["packet_sent"].clone(),
            sent_request_id=sd["sent_request_id"].clone(),
            sent_clipped=sd["sent_clipped"].clone(),
            settled_request_id=sd["settled_request_id"].clone(),
            settled_status=sd["settled_status"].clone(),
            settled_clipped=sd["settled_clipped"].clone(),
            length=int(sd["length"]),
        )


class _WiringWhereDescriptor:
    """Allows both `WiringSimState.where(mask, a, b)` and `ws_a.where(mask, ws_b)`."""

    def __get__(self, instance: Optional["WiringSimState"], owner: type["WiringSimState"]) -> Any:
        if instance is None:
            def _cls_where(mask: torch.Tensor, a: "WiringSimState", b: "WiringSimState") -> "WiringSimState":
                return owner._where_impl(mask, a, b)
            return _cls_where

        def _inst_where(mask: torch.Tensor, other: "WiringSimState") -> "WiringSimState":
            return owner._where_impl(mask, instance, other)
        return _inst_where


@dataclass
class WiringSimState:
    """Complete dynamic wiring runtime state stored in `SimState.wiring_state`."""

    integrator: torch.Tensor                  # (B, nmv) float (norm drive units)
    effective_sp: torch.Tensor                # (B, nmv) float (norm PV/drive units)
    prev_effective_sp: torch.Tensor           # (B, nmv) float (previous tick norm PV/drive units)
    drive_cmd: torch.Tensor                   # (B, nmv) float (norm drive units)
    prev_drive_cmd: torch.Tensor              # (B, nmv) float (previous tick norm drive units)
    actual_pos: torch.Tensor                  # (B, nmv) float (norm stem position `xv`)
    last_sent_target: torch.Tensor            # (B, nmv) float (last transmitted target in norm units)
    curr_readback_val: torch.Tensor           # (B, nmv) float (canonical normalized readback at current tick)
    curr_readback_known: torch.Tensor         # (B, nmv) bool
    prev_readback_val: torch.Tensor           # (B, nmv) float (canonical normalized readback at previous tick)
    prev_readback_known: torch.Tensor         # (B, nmv) bool
    auth_epoch: torch.Tensor                  # (B, nmv) int64
    remote_auth: torch.Tensor                 # (B, nmv) bool
    local_manual: torch.Tensor                # (B, nmv) bool
    clock_tick: torch.Tensor                  # (B,) int64
    clock_s: torch.Tensor                     # (B,) float
    adopted_cmd: torch.Tensor                 # (B, nmv) float (active write_unit)
    adopted_mask: torch.Tensor                # (B, nmv) bool
    adopted_request_id: torch.Tensor          # (B, nmv) int64 (-1 until first adoption)
    rejected_stale_epoch_count: torch.Tensor  # (B, nmv) int64
    rejected_count: torch.Tensor              # (B, nmv) int64
    writable_ticks: torch.Tensor              # (B, nmv) int64
    effective_update_ticks: torch.Tensor      # (B, nmv) int64
    active_write_tag_id: torch.Tensor         # (B, nmv) int64
    active_point_id: torch.Tensor             # (B, nmv) int64 (index into unit's static PointTable)
    next_seq_id: torch.Tensor                 # (B, nmv) int64
    next_request_id: torch.Tensor             # (B,) int64
    # Per-step dense send & request-ID settlement tracking (zero .nonzero())
    last_write_window_open: torch.Tensor      # (B, nmv) bool
    last_packet_sent: torch.Tensor            # (B, nmv) bool
    last_sent_request_id: torch.Tensor        # (B, nmv) int64 (-1 if not sent)
    last_sent_base: torch.Tensor              # (B, nmv) float (write_unit)
    last_sent_target_raw: torch.Tensor        # (B, nmv) float (write_unit)
    last_sent_target_clipped: torch.Tensor    # (B, nmv) float (write_unit)
    last_sent_clipped: torch.Tensor           # (B, nmv) bool
    last_settled_request_id: torch.Tensor     # (B, nmv) int64 (-1 if nothing settled)
    last_settled_status: torch.Tensor         # (B, nmv) int64 (SETTLE_*)
    last_settled_clipped: torch.Tensor        # (B, nmv) bool
    last_ack_ok: torch.Tensor                 # (B, nmv) bool (True until rejection/expiry; resets True on adoption/re-grant)
    last_settled_tick: torch.Tensor           # (B, nmv) int64 (-1 until first receipt settles; informational age only)
    last_settled_timed_out: torch.Tensor      # (B, nmv) bool (True when SETTLE_EXPIRED settled; resets on adoption/re-grant)
    pending_count: torch.Tensor               # (B, nmv) int64 (active current-epoch pending in-flight requests)
    pending_oldest_send_tick: torch.Tensor    # (B, nmv) int64 (-1 when no active pending request)
    pending_timed_out: torch.Tensor           # (B, nmv) bool (active pending deadline exceeded OR delivery timeout settled)
    # O(1) pure-tensor (B, nmv) factual accumulators (zero .item() / .nonzero())
    valid_window_ticks: torch.Tensor                  # (B, nmv) int64
    packets_sent_count: torch.Tensor                  # (B, nmv) int64
    settled_adopted_count: torch.Tensor               # (B, nmv) int64
    settled_rejected_auth_count: torch.Tensor         # (B, nmv) int64
    settled_rejected_epoch_count: torch.Tensor        # (B, nmv) int64
    settled_expired_count: torch.Tensor               # (B, nmv) int64
    settled_rejected_group_count: torch.Tensor        # (B, nmv) int64
    settled_rejected_nonfinite_count: torch.Tensor    # (B, nmv) int64
    cum_actuator_travel: torch.Tensor                 # (B, nmv) float
    cum_drive_cmd_travel: torch.Tensor                # (B, nmv) float
    cum_sp_travel: torch.Tensor                       # (B, nmv) float
    in_flight: InFlightQueue
    history: WritePointHistory
    request_ledger: RequestLedger
    point_table: PointTable
    readback_buf: Optional[ReadbackBuffer] = None

    @property
    def batch_size(self) -> int:
        return int(self.drive_cmd.shape[0])

    @property
    def nmv(self) -> int:
        return int(self.drive_cmd.shape[1])

    @property
    def has_in_flight_mask(self) -> torch.Tensor:
        """`(B, nmv)` bool mask indicating channels with pending in-flight packets."""
        return self.in_flight.has_in_flight_mask

    def in_flight_count(self) -> torch.Tensor:
        """`(B, nmv)` int64 count of pending in-flight packets per unit-channel."""
        return self.in_flight.in_flight_count()

    def history_tensor_bytes(self) -> int:
        """Total allocated tensor byte footprint of the dense history block."""
        return self.history.history_tensor_bytes()

    def channel_factual_summary(self, batch: ProcessBatch) -> dict[str, torch.Tensor]:
        """Return O(1) pure-tensor `(B, nmv)` factual summary dictionary (zero `.item()` / `.nonzero()`)."""
        dev = self.drive_cmd.device
        mvm_l = (batch.c["mvm"].to(dev) > 0).long()
        mvm_f = mvm_l.to(self.cum_actuator_travel.dtype)
        return {
            "valid_window_ticks": self.valid_window_ticks * mvm_l,
            "packets_sent_count": self.packets_sent_count * mvm_l,
            "settled_adopted_count": self.settled_adopted_count * mvm_l,
            "settled_rejected_auth_count": self.settled_rejected_auth_count * mvm_l,
            "settled_rejected_epoch_count": self.settled_rejected_epoch_count * mvm_l,
            "settled_expired_count": self.settled_expired_count * mvm_l,
            "settled_rejected_group_count": self.settled_rejected_group_count * mvm_l,
            "settled_rejected_nonfinite_count": self.settled_rejected_nonfinite_count * mvm_l,
            "in_flight_pending": self.in_flight.in_flight_count() * mvm_l,
            "active_pending_count": self.pending_count * mvm_l,
            "cum_actuator_travel": self.cum_actuator_travel * mvm_f,
            "cum_drive_cmd_travel": self.cum_drive_cmd_travel * mvm_f,
            "cum_sp_travel": self.cum_sp_travel * mvm_f,
        }

    def clone(self) -> "WiringSimState":
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (torch.Tensor, InFlightQueue, WritePointHistory, RequestLedger, ReadbackBuffer)):
                kw[f.name] = v.clone()
            else:
                kw[f.name] = v
        return WiringSimState(**kw)

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "WiringSimState":
        dev = torch.device(device) if device is not None else None
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                kw[f.name] = _move_tensor(v, dev, dtype)
            elif isinstance(v, (InFlightQueue, WritePointHistory, RequestLedger, ReadbackBuffer)):
                kw[f.name] = v.to(dev, dtype)
            else:
                kw[f.name] = v
        return WiringSimState(**kw)

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "WiringSimState":
        raw_list = [int(i) for i in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
        b = self.batch_size
        norm_idx = [i + b if i < 0 else i for i in raw_list]
        idx = torch.tensor(norm_idx, dtype=torch.long, device=self.drive_cmd.device)
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                kw[f.name] = None
            elif isinstance(v, torch.Tensor):
                kw[f.name] = v[idx].clone()
            elif isinstance(v, (InFlightQueue, WritePointHistory, RequestLedger, ReadbackBuffer)):
                kw[f.name] = v.select_units(idx)
            elif isinstance(v, PointTable):
                kw[f.name] = v.select_units(norm_idx)
            else:
                kw[f.name] = v
        return WiringSimState(**kw)

    def get_write_point_history(
        self,
        mv_idx: int,
        write_tag: Optional[str] = None,
        *,
        unit: int = 0,
    ) -> dict[str, Any]:
        """Resolve unit `unit`'s static point metadata and filter its dense `(T, B, nmv)` slice on demand."""
        u = int(unit)
        if u < 0:
            u += self.batch_size
        if u < 0 or u >= self.batch_size:
            raise IndexError(f"unit={unit} out of range for batch_size={self.batch_size}")
        j = int(mv_idx)
        if j < 0 or j >= self.nmv:
            raise IndexError(f"mv_idx={mv_idx} out of range for nmv={self.nmv}")

        active_pid = int(self.active_point_id[u, j].item())
        if write_tag is None:
            entry = self.point_table.entry(u, active_pid)
            pid_set: tuple[int, ...] = (entry.point_id,)
        else:
            matches = self.point_table.find_by_mv_and_tag(u, j, str(write_tag))
            if not matches:
                avail = [(e.mv_idx, e.write_tag) for e in self.point_table.units[u]]
                raise KeyError(
                    f"No write-point history entry for unit={u}, mv_idx={j}, write_tag={write_tag!r}; available={avail}"
                )
            if len(matches) == 1:
                entry = matches[0]
                pid_set = (entry.point_id,)
            else:
                entry = next((e for e in matches if e.point_id == active_pid), matches[-1])
                pid_set = tuple(
                    e.point_id
                    for e in matches
                    if e.physical_device_id == entry.physical_device_id
                    and e.write_unit == entry.write_unit
                    and float(e.write_scale) == float(entry.write_scale)
                    and float(e.write_offset) == float(entry.write_offset)
                )

        t_len = int(self.history.length)
        ticks_sl = self.history.ticks[:t_len]
        vals_sl = self.history.values[:t_len, u, j]
        pids_sl = self.history.point_ids[:t_len, u, j]
        valid_sl = self.history.valid[:t_len, u, j]
        adopted_sl = self.history.adopted[:t_len, u, j]
        if len(pid_set) == 1:
            mask = valid_sl & (pids_sl == pid_set[0])
        else:
            pm = torch.zeros_like(valid_sl)
            for pid_v in pid_set:
                pm = pm | (pids_sl == pid_v)
            mask = valid_sl & pm

        return {
            "mv_idx": int(entry.mv_idx),
            "point_id": int(entry.point_id),
            "physical_device_id": entry.physical_device_id,
            "write_tag": entry.write_tag,
            "readback_source": entry.readback_source,
            "write_unit": entry.write_unit,
            "write_scale": float(entry.write_scale),
            "write_offset": float(entry.write_offset),
            "role": entry.role,
            "schema_version": entry.schema_version,
            "zero_delta_policy": entry.zero_delta_policy,
            "in_flight_policy": entry.in_flight_policy,
            "ack_timeout_ticks": entry.ack_timeout_ticks,
            "ticks": ticks_sl[mask].clone(),
            "values": vals_sl[mask].clone(),
            "adopted": adopted_sl[mask].clone(),
        }

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                out[f.name] = v.clone()
            elif isinstance(v, (InFlightQueue, WritePointHistory, RequestLedger, ReadbackBuffer)):
                out[f.name] = v.state_dict()
            elif isinstance(v, PointTable):
                out[f.name] = v.to_dict()
            else:
                out[f.name] = v
        return out

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "WiringSimState":
        kw: dict[str, Any] = {}
        ref_2d = sd["drive_cmd"]
        ref_1d = sd["clock_tick"]
        b_sz, nmv = int(ref_2d.shape[0]), int(ref_2d.shape[1])
        for f in fields(cls):
            if f.name not in sd:
                if f.name == "adopted_request_id":
                    kw[f.name] = torch.full(ref_2d.shape, -1, dtype=torch.long, device=ref_2d.device)
                    continue
                if f.name == "next_request_id":
                    kw[f.name] = torch.ones(ref_1d.shape, dtype=torch.long, device=ref_1d.device)
                    continue
                if f.name == "active_point_id":
                    kw[f.name] = torch.arange(nmv, dtype=torch.long, device=ref_2d.device)[None, :].expand(b_sz, nmv).clone()
                    continue
                if f.name == "prev_effective_sp":
                    kw[f.name] = sd["effective_sp"].clone()
                    continue
                if f.name == "prev_drive_cmd":
                    kw[f.name] = sd["drive_cmd"].clone()
                    continue
                if f.name == "last_sent_target":
                    kw[f.name] = sd["effective_sp"].clone()
                    continue
                if f.name in ("curr_readback_val", "prev_readback_val"):
                    kw[f.name] = sd["actual_pos"].clone()
                    continue
                if f.name in ("curr_readback_known", "prev_readback_known", "last_ack_ok"):
                    kw[f.name] = torch.ones(ref_2d.shape, dtype=torch.bool, device=ref_2d.device)
                    continue
                if f.name in (
                    "last_write_window_open",
                    "last_packet_sent",
                    "last_sent_clipped",
                    "last_settled_clipped",
                    "last_settled_timed_out",
                    "pending_timed_out",
                ):
                    kw[f.name] = torch.zeros(ref_2d.shape, dtype=torch.bool, device=ref_2d.device)
                    continue
                if f.name in (
                    "last_sent_request_id",
                    "last_settled_request_id",
                    "last_settled_tick",
                    "pending_oldest_send_tick",
                ):
                    kw[f.name] = torch.full(ref_2d.shape, -1, dtype=torch.long, device=ref_2d.device)
                    continue
                if f.name in (
                    "last_settled_status",
                    "pending_count",
                    "valid_window_ticks",
                    "packets_sent_count",
                    "settled_adopted_count",
                    "settled_rejected_auth_count",
                    "settled_rejected_epoch_count",
                    "settled_expired_count",
                    "settled_rejected_group_count",
                    "settled_rejected_nonfinite_count",
                ):
                    kw[f.name] = torch.zeros(ref_2d.shape, dtype=torch.long, device=ref_2d.device)
                    continue
                if f.name in ("cum_actuator_travel", "cum_drive_cmd_travel", "cum_sp_travel"):
                    kw[f.name] = torch.zeros(ref_2d.shape, dtype=ref_2d.dtype, device=ref_2d.device)
                    continue
                if f.name in ("last_sent_base", "last_sent_target_raw", "last_sent_target_clipped"):
                    kw[f.name] = sd["adopted_cmd"].clone()
                    continue
                if f.name == "history":
                    kw[f.name] = WritePointHistory.empty(
                        batch_size=b_sz, nmv=nmv, device=ref_2d.device, dtype=ref_2d.dtype
                    )
                    continue
                if f.name == "request_ledger":
                    kw[f.name] = RequestLedger.empty(batch_size=b_sz, nmv=nmv, device=ref_2d.device)
                    continue
                if f.name == "point_table":
                    kw[f.name] = PointTable(units=tuple(() for _ in range(b_sz)))
                    continue
                if f.name == "readback_buf":
                    kw[f.name] = None
                    continue
                raise KeyError(f"Missing WiringSimState state_dict field {f.name!r}")
            val = sd[f.name]
            if f.name == "in_flight":
                kw[f.name] = InFlightQueue.load_state_dict(val)
            elif f.name == "history":
                kw[f.name] = WritePointHistory.load_state_dict(val)
            elif f.name == "request_ledger":
                kw[f.name] = RequestLedger.load_state_dict(val)
            elif f.name == "point_table":
                kw[f.name] = PointTable.from_dict(val)
            elif f.name == "readback_buf":
                kw[f.name] = None if val is None else ReadbackBuffer.load_state_dict(val)
            elif isinstance(val, torch.Tensor):
                kw[f.name] = val.clone()
            else:
                kw[f.name] = val
        return cls(**kw)

    @classmethod
    def _where_impl(cls, mask: torch.Tensor, a: "WiringSimState", b: "WiringSimState") -> "WiringSimState":
        """Per-unit selection `where(mask, a, b)` for `resume()` and calm-fallback merges."""
        m1 = mask.to(device=a.drive_cmd.device, dtype=torch.bool)
        m2 = m1[:, None]
        m3 = m1[:, None, None]
        q_depth = max(a.in_flight.depth, b.in_flight.depth)
        qa = a.in_flight.pad_depth(q_depth)
        qb = b.in_flight.pad_depth(q_depth)
        merged_q = InFlightQueue(
            **{f.name: torch.where(m3, getattr(qa, f.name), getattr(qb, f.name)) for f in fields(InFlightQueue)}
        )
        merged_h = WritePointHistory.where(m1, a.history, b.history)
        merged_rl = RequestLedger.where(m1, a.request_ledger, b.request_ledger)
        merged_pt = PointTable.where(m1, a.point_table, b.point_table)
        if a.readback_buf is not None and b.readback_buf is not None:
            merged_rb: Optional[ReadbackBuffer] = ReadbackBuffer.where(m1, a.readback_buf, b.readback_buf)
        elif a.readback_buf is not None:
            rb_b, _, _ = ReadbackBuffer.init(
                ReadbackSpec.normal(b.batch_size, b.nmv, device=b.drive_cmd.device, ring_depth=a.readback_buf.depth),
                raw_val=b.curr_readback_val,
                raw_known=b.curr_readback_known,
                fallback_u=b.drive_cmd,
                mvm_b=torch.ones_like(b.curr_readback_known),
            )
            merged_rb = ReadbackBuffer.where(m1, a.readback_buf, rb_b)
        elif b.readback_buf is not None:
            rb_a, _, _ = ReadbackBuffer.init(
                ReadbackSpec.normal(a.batch_size, a.nmv, device=a.drive_cmd.device, ring_depth=b.readback_buf.depth),
                raw_val=a.curr_readback_val,
                raw_known=a.curr_readback_known,
                fallback_u=a.drive_cmd,
                mvm_b=torch.ones_like(a.curr_readback_known),
            )
            merged_rb = ReadbackBuffer.where(m1, rb_a, b.readback_buf)
        else:
            merged_rb = None
        kw: dict[str, Any] = {}
        for f in fields(cls):
            if f.name == "in_flight":
                kw[f.name] = merged_q
            elif f.name == "history":
                kw[f.name] = merged_h
            elif f.name == "request_ledger":
                kw[f.name] = merged_rl
            elif f.name == "point_table":
                kw[f.name] = merged_pt
            elif f.name == "readback_buf":
                kw[f.name] = merged_rb
            else:
                va, vb = getattr(a, f.name), getattr(b, f.name)
                m = m1 if va.ndim == 1 else m2
                kw[f.name] = torch.where(m, va, vb)
        return cls(**kw)

    where = _WiringWhereDescriptor()


def concat_wiring_states(
    states: Sequence[WiringSimState],
    *,
    order: Optional[torch.Tensor] = None,
) -> WiringSimState:
    """Concatenate `WiringSimState` objects along batch axis 0 (losslessly padding queue & history dims)."""
    if not states:
        raise ValueError("concat_wiring_states requires at least one WiringSimState")
    if len(states) == 1 and order is None:
        return states[0].clone()
    s0 = states[0]
    dev = s0.drive_cmd.device
    dt = s0.drive_cmd.dtype
    ord_t = order.to(device=dev, dtype=torch.long) if order is not None else None
    ord_list = ord_t.detach().cpu().tolist() if ord_t is not None else None

    def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
        out = torch.cat(xs, dim=0)
        return out[ord_t].clone() if ord_t is not None else out

    max_q = max(s.in_flight.depth for s in states)
    padded_qs = [s.in_flight.pad_depth(max_q).to(dev, dt) for s in states]
    merged_q = InFlightQueue(
        **{f.name: _cat([getattr(q, f.name) for q in padded_qs]) for f in fields(InFlightQueue)}
    )
    merged_h = WritePointHistory.concat([s.history for s in states], order=ord_t, device=dev, dtype=dt)
    merged_rl = RequestLedger.concat([s.request_ledger for s in states], order=ord_t, device=dev)
    merged_pt = PointTable.concat([s.point_table for s in states], order=ord_list)
    rb_bufs = [s.readback_buf for s in states]
    if all(b is None for b in rb_bufs):
        merged_rb: Optional[ReadbackBuffer] = None
    else:
        max_rb_d = max(b.depth for b in rb_bufs if b is not None)
        filled_rb_bufs: list[ReadbackBuffer] = []
        for s in states:
            if s.readback_buf is not None:
                filled_rb_bufs.append(s.readback_buf)
            else:
                rb_tmp, _, _ = ReadbackBuffer.init(
                    ReadbackSpec.normal(s.batch_size, s.nmv, device=dev, ring_depth=max_rb_d),
                    raw_val=s.curr_readback_val.to(dev, dt),
                    raw_known=s.curr_readback_known.to(dev),
                    fallback_u=s.drive_cmd.to(dev, dt),
                    mvm_b=torch.ones_like(s.curr_readback_known.to(dev)),
                )
                filled_rb_bufs.append(rb_tmp)
        merged_rb = ReadbackBuffer.concat(filled_rb_bufs, order=ord_t, device=dev, dtype=dt)

    kw: dict[str, Any] = {}
    for f in fields(WiringSimState):
        if f.name == "in_flight":
            kw[f.name] = merged_q
        elif f.name == "history":
            kw[f.name] = merged_h
        elif f.name == "request_ledger":
            kw[f.name] = merged_rl
        elif f.name == "point_table":
            kw[f.name] = merged_pt
        elif f.name == "readback_buf":
            kw[f.name] = merged_rb
        else:
            v0 = getattr(s0, f.name)
            kw[f.name] = _cat([_move_tensor(getattr(s, f.name), dev, dt if v0.is_floating_point() else None) for s in states])
    return WiringSimState(**kw)


def concat_sim_states(
    states: Sequence[SimState],
    *,
    order: Optional[torch.Tensor] = None,
) -> SimState:
    """Concatenate `SimState` objects (including `wiring_state`) along batch axis 0."""
    if not states:
        raise ValueError("concat_sim_states requires at least one SimState")
    if len(states) == 1 and order is None:
        return states[0].clone()
    dev = states[0].u.device
    ord_t = order.to(device=dev, dtype=torch.long) if order is not None else None
    kw: dict[str, Any] = {}
    for f in fields(SimState):
        vals = [getattr(s, f.name) for s in states]
        if all(v is None for v in vals):
            kw[f.name] = None
        else:
            cat_t = torch.cat([v.to(dev) for v in vals], dim=0)
            kw[f.name] = cat_t[ord_t].clone() if ord_t is not None else cat_t
    xh_vals = [s.xv_hist for s in states]
    if all(v is None for v in xh_vals):
        xh_cat: Optional[torch.Tensor] = None
    else:
        hist_len = max(int(v.shape[1]) for v in xh_vals if v is not None)
        filled_xh = [
            (
                v.to(dev)
                if v is not None
                else s.xv.to(dev)[:, None, :].expand(int(s.xv.shape[0]), hist_len, int(s.xv.shape[1])).contiguous()
            )
            for s, v in zip(states, xh_vals)
        ]
        xh_cat_t = torch.cat(filled_xh, dim=0)
        xh_cat = xh_cat_t[ord_t].clone() if ord_t is not None else xh_cat_t
    has_ws = [s.wiring_state is not None for s in states]
    if any(has_ws) and not all(has_ws):
        raise ValueError("Cannot concatenate wired and unwired SimState objects together.")
    ws_cat = (
        concat_wiring_states([s.wiring_state for s in states], order=order)  # type: ignore[arg-type]
        if all(has_ws)
        else None
    )
    return SimState(**kw, xv_hist=xh_cat, wiring_state=ws_cat)


# ----------------------------------------------------------------------
# Initialization, Auth/Manual Transitions & Bumpless Write-Point Switch
# ----------------------------------------------------------------------
def _compute_raw_wired_readback(
    w: CompiledWiring,
    *,
    actual_pos: torch.Tensor,
    effective_sp: torch.Tensor,
    drive_cmd: torch.Tensor,
    fallback_u: torch.Tensor,
    mvm_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute canonical normalized `(readback_val, readback_known)` `(B, nmv)` from wiring state tensors."""
    dev = fallback_u.device
    dt = fallback_u.dtype
    rb_src = w.readback_source_id.to(dev)
    val = torch.where(
        rb_src == READBACK_ACTUATOR_POS,
        actual_pos.to(dev, dt),
        torch.where(
            rb_src == READBACK_SP_READBACK,
            effective_sp.to(dev, dt),
            torch.where(rb_src == READBACK_PID_OUTPUT, drive_cmd.to(dev, dt), fallback_u),
        ),
    )
    known = (rb_src != READBACK_NONE) & mvm_b.to(dev, dtype=torch.bool)
    return val, known


def _effective_ack_timeout_ticks(w: CompiledWiring, device: torch.device) -> torch.Tensor:
    """Resolve per-channel request timeout in decision ticks (`explicit` if >= 0 else `delay_ticks + 1`)."""
    raw = w.ack_timeout_ticks.to(device=device, dtype=torch.long)
    return torch.where(raw >= 0, raw, w.delay_ticks.to(device=device, dtype=torch.long) + 1)


def _compute_pending_stats(
    q: InFlightQueue,
    *,
    auth_epoch: torch.Tensor,
    active_write_tag_id: torch.Tensor,
    eff_ack_timeout_ticks: torch.Tensor,
    k: int,
    last_settled_timed_out: torch.Tensor,
    need_oldest: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Compute dense `(pending_count, pending_oldest_send_tick, pending_timed_out)` at decision clock `k` (zero `.nonzero()`)."""
    dev = q.valid.device
    ae = auth_epoch if (auth_epoch.device == dev and auth_epoch.dtype == torch.long) else auth_epoch.to(device=dev, dtype=torch.long)
    tid = active_write_tag_id if (active_write_tag_id.device == dev and active_write_tag_id.dtype == torch.long) else active_write_tag_id.to(device=dev, dtype=torch.long)
    eff_to = eff_ack_timeout_ticks if (eff_ack_timeout_ticks.device == dev and eff_ack_timeout_ticks.dtype == torch.long) else eff_ack_timeout_ticks.to(device=dev, dtype=torch.long)
    active_q = q.valid & (q.issued_auth_epoch == ae[:, None, :]) & (q.write_tag_id == tid[:, None, :])
    pending_cnt = active_q.long().sum(dim=1)
    send_t = q.send_tick if (q.send_tick.device == dev and q.send_tick.dtype == torch.long) else q.send_tick.to(device=dev, dtype=torch.long)
    if need_oldest:
        masked_send = torch.where(active_q, send_t, BIG)
        min_send = masked_send.amin(dim=1)
        oldest_send: Optional[torch.Tensor] = torch.where(pending_cnt > 0, min_send, -1)
    else:
        oldest_send = None
    has_send = send_t >= 0
    v_until_q = q.valid_until_tick if (q.valid_until_tick.device == dev and q.valid_until_tick.dtype == torch.long) else q.valid_until_tick.to(device=dev, dtype=torch.long)
    slot_to = active_q & (
        (int(k) > v_until_q)
        | (has_send & ((int(k) - send_t) > eff_to[:, None, :]))
    )
    lsto = last_settled_timed_out if (last_settled_timed_out.device == dev and last_settled_timed_out.dtype == torch.bool) else last_settled_timed_out.to(device=dev, dtype=torch.bool)
    pending_to = slot_to.any(dim=1) | lsto
    return pending_cnt, oldest_send, pending_to


def _apply_scheduled_auth_at_tick(
    w: CompiledWiring,
    *,
    k_next: int,
    k_prev: Optional[int],
    remote_auth: torch.Tensor,
    local_manual: torch.Tensor,
    auth_epoch: torch.Tensor,
    last_ack_ok: torch.Tensor,
    last_settled_timed_out: torch.Tensor,
    last_sent_target: torch.Tensor,
    effective_sp: torch.Tensor,
    drive_cmd: torch.Tensor,
    physical_u: torch.Tensor,
    mvm_b: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Apply declarative `AuthScheduleSpec` transitions vectorially (zero `.nonzero()`, zero `.item()`)."""
    sched = w.auth_schedule
    if sched is None:
        return (
            remote_auth,
            local_manual,
            auth_epoch,
            last_ack_ok,
            last_settled_timed_out,
            last_sent_target,
            drive_cmd,
        )
    dev = remote_auth.device
    sched_d = sched.to(dev)
    rev_next, man_next = sched_d.state_at(k_next)
    if k_prev is None:
        rev_prev = torch.zeros_like(rev_next)
        man_prev = torch.zeros_like(man_next)
    else:
        rev_prev, man_prev = sched_d.state_at(k_prev)

    entering_rev = rev_next & (~rev_prev) & mvm_b
    exiting_rev = (~rev_next) & rev_prev & mvm_b
    entering_man = man_next & (~man_prev) & mvm_b
    exiting_man = (~man_next) & man_prev & mvm_b

    init_rem = w.initial_remote_auth.to(dev)
    init_man = w.initial_local_manual.to(dev)
    new_remote = (~entering_rev) & torch.where(exiting_rev, init_rem, remote_auth)
    new_manual = entering_man | torch.where(exiting_man, init_man, local_manual)

    changed_rev = new_remote != remote_auth
    changed_man = new_manual != local_manual
    new_epoch = auth_epoch + changed_rev.long() + changed_man.long()

    recovering = (changed_rev & new_remote) | (changed_man & (~new_manual))
    new_ack_ok = recovering | last_ack_ok
    new_settled_to = (~recovering) & last_settled_timed_out

    enter_man_eff = changed_man & new_manual
    new_drive_cmd = torch.where(enter_man_eff, physical_u.to(drive_cmd.dtype), drive_cmd)

    loss_mask = (changed_rev & (~new_remote)) | enter_man_eff
    is_outer = (w.role_id.to(dev) == ROLE_OUTER_PI_SP) & mvm_b
    adopted_norm = torch.where(is_outer, effective_sp, new_drive_cmd)
    new_last_sent = torch.where(loss_mask, adopted_norm, last_sent_target)
    return (
        new_remote,
        new_manual,
        new_epoch,
        new_ack_ok,
        new_settled_to,
        new_last_sent,
        new_drive_cmd,
    )


@torch.no_grad()
def init_wiring_state(batch: ProcessBatch, base_state: SimState) -> WiringSimState:
    """Initialize `WiringSimState` bumplessly from `(batch, base_state)` at reset (`k = 0`)."""
    w: Optional[CompiledWiring] = batch.wiring_spec
    if w is None:
        raise ValueError("init_wiring_state requires batch.wiring_spec to be set")
    n, nmv = batch.n, batch.nmv
    dev = base_state.u.device
    dt = base_state.u.dtype
    w_d = w.to(dev, dt)

    u0 = base_state.u.clone()
    xv0 = base_state.xv.clone()
    mvm_b = batch.c["mvm"].to(dev) > 0

    pv_idx_safe = w_d.inner_pv_idx.clamp(0, max(batch.ncv - 1, 0))
    pv0 = torch.gather(base_state.yt, 1, pv_idx_safe)
    is_outer = (w_d.role_id == ROLE_OUTER_PI_SP) & mvm_b

    # Initial setpoint in normalized coordinates
    init_sp_norm = (w_d.initial_sp - w_d.write_offset) / w_d.write_scale.clamp_min(torch.finfo(dt).tiny)
    eff_sp = torch.where(
        is_outer,
        torch.where(w_d.has_initial_sp, init_sp_norm, pv0),
        u0,
    )
    # Bumpless integrator initialization: u_pi(k=0) = kp * (eff_sp - pv0) + integrator == u0
    integrator = torch.where(
        is_outer,
        u0 - w_d.kp * (eff_sp - pv0),
        u0,
    )
    # Initial adopted command in each channel's write-point engineering unit
    adopted_cmd = w_d.write_offset + torch.where(is_outer, eff_sp, u0) * w_d.write_scale

    init_last_sent = torch.where(is_outer, eff_sp, u0).clone()
    init_drive_cmd = u0.clone()
    init_remote_auth = w_d.initial_remote_auth.clone()
    init_local_manual = w_d.initial_local_manual.clone()
    init_auth_epoch = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    init_ack_ok = torch.ones((n, nmv), dtype=torch.bool, device=dev)
    init_settled_to = torch.zeros((n, nmv), dtype=torch.bool, device=dev)

    (
        init_remote_auth,
        init_local_manual,
        init_auth_epoch,
        init_ack_ok,
        init_settled_to,
        init_last_sent,
        init_drive_cmd,
    ) = _apply_scheduled_auth_at_tick(
        w_d,
        k_next=0,
        k_prev=None,
        remote_auth=init_remote_auth,
        local_manual=init_local_manual,
        auth_epoch=init_auth_epoch,
        last_ack_ok=init_ack_ok,
        last_settled_timed_out=init_settled_to,
        last_sent_target=init_last_sent,
        effective_sp=eff_sp,
        drive_cmd=init_drive_cmd,
        physical_u=u0,
        mvm_b=mvm_b,
    )

    # Canonical tick-0 wired readback (`prev` initialized equal to tick-0 `curr`)
    raw_rb_val, raw_rb_known = _compute_raw_wired_readback(
        w_d,
        actual_pos=xv0,
        effective_sp=eff_sp,
        drive_cmd=init_drive_cmd,
        fallback_u=u0,
        mvm_b=mvm_b,
    )
    if w_d.readback_spec is not None:
        rb_buf, curr_rb_val, curr_rb_known = ReadbackBuffer.init(
            w_d.readback_spec,
            raw_val=raw_rb_val,
            raw_known=raw_rb_known,
            fallback_u=u0,
            mvm_b=mvm_b,
        )
    else:
        rb_buf = None
        curr_rb_val, curr_rb_known = raw_rb_val, raw_rb_known

    max_delay = int(w_d.delay_ticks.max().item()) if w_d.delay_ticks.numel() > 0 else 0
    q_depth = max(max_delay + 4, 4)

    return WiringSimState(
        integrator=integrator,
        effective_sp=eff_sp,
        prev_effective_sp=eff_sp.clone(),
        drive_cmd=init_drive_cmd,
        prev_drive_cmd=init_drive_cmd.clone(),
        actual_pos=xv0.clone(),
        last_sent_target=init_last_sent,
        curr_readback_val=curr_rb_val,
        curr_readback_known=curr_rb_known,
        prev_readback_val=curr_rb_val.clone(),
        prev_readback_known=curr_rb_known.clone(),
        auth_epoch=init_auth_epoch,
        remote_auth=init_remote_auth,
        local_manual=init_local_manual,
        clock_tick=torch.zeros((n,), dtype=torch.long, device=dev),
        clock_s=torch.zeros((n,), dtype=dt, device=dev),
        adopted_cmd=adopted_cmd,
        adopted_mask=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        adopted_request_id=torch.full((n, nmv), -1, dtype=torch.long, device=dev),
        rejected_stale_epoch_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        rejected_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        writable_ticks=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        effective_update_ticks=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        active_write_tag_id=w_d.write_tag_id.clone(),
        active_point_id=w_d.active_point_id.clone(),
        next_seq_id=torch.ones((n, nmv), dtype=torch.long, device=dev),
        next_request_id=torch.ones((n,), dtype=torch.long, device=dev),
        last_write_window_open=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        last_packet_sent=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        last_sent_request_id=torch.full((n, nmv), -1, dtype=torch.long, device=dev),
        last_sent_base=adopted_cmd.clone(),
        last_sent_target_raw=adopted_cmd.clone(),
        last_sent_target_clipped=adopted_cmd.clone(),
        last_sent_clipped=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        last_settled_request_id=torch.full((n, nmv), -1, dtype=torch.long, device=dev),
        last_settled_status=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        last_settled_clipped=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        last_ack_ok=init_ack_ok,
        last_settled_tick=torch.full((n, nmv), -1, dtype=torch.long, device=dev),
        last_settled_timed_out=init_settled_to,
        pending_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        pending_oldest_send_tick=torch.full((n, nmv), -1, dtype=torch.long, device=dev),
        pending_timed_out=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        valid_window_ticks=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        packets_sent_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        settled_adopted_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        settled_rejected_auth_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        settled_rejected_epoch_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        settled_expired_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        settled_rejected_group_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        settled_rejected_nonfinite_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        cum_actuator_travel=torch.zeros((n, nmv), dtype=dt, device=dev),
        cum_drive_cmd_travel=torch.zeros((n, nmv), dtype=dt, device=dev),
        cum_sp_travel=torch.zeros((n, nmv), dtype=dt, device=dev),
        in_flight=InFlightQueue.empty(n, q_depth, nmv, device=dev, dtype=dt),
        history=WritePointHistory.empty(batch_size=n, nmv=nmv, device=dev, dtype=dt),
        request_ledger=RequestLedger.empty(batch_size=n, nmv=nmv, device=dev),
        point_table=w_d.point_table,
        readback_buf=rb_buf,
    )


def _resolve_unit_mask(
    batch_size: int,
    unit_idx: Optional[Union[int, Sequence[int], torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    if unit_idx is None:
        return torch.ones((batch_size,), dtype=torch.bool, device=device)
    m = torch.zeros((batch_size,), dtype=torch.bool, device=device)
    if isinstance(unit_idx, int) and not isinstance(unit_idx, bool):
        u = unit_idx + batch_size if unit_idx < 0 else unit_idx
        if u < 0 or u >= batch_size:
            raise IndexError(f"unit_idx={unit_idx} out of range for batch_size={batch_size}")
        m[u] = True
    else:
        idx_t = (
            unit_idx.to(device=device, dtype=torch.long).reshape(-1)
            if isinstance(unit_idx, torch.Tensor)
            else torch.tensor([int(i) for i in unit_idx], dtype=torch.long, device=device)
        )
        m[idx_t] = True
    return m


def _broadcast_unit_bool(val: Union[bool, torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(val, bool):
        return torch.full((batch_size,), val, dtype=torch.bool, device=device)
    t = torch.as_tensor(val, dtype=torch.bool, device=device).reshape(-1)
    if t.numel() == 1:
        return t.expand(batch_size).clone()
    if t.numel() != batch_size:
        raise ValueError(f"Expected scalar or length-{batch_size} bool tensor, got shape {tuple(t.shape)}")
    return t


def _sync_last_sent_for_channel(ws: WiringSimState, j: int, mask: torch.Tensor) -> None:
    """Bumplessly re-sync `last_sent_target[:, j]` to the active adopted value (`effective_sp` for SP, `drive_cmd` for direct)."""
    if not bool(mask.any()):
        return
    dev = ws.last_sent_target.device
    is_outer_u = torch.zeros((ws.batch_size,), dtype=torch.bool, device=dev)
    if ws.point_table.batch_size == ws.batch_size:
        pids_cpu = ws.active_point_id[:, j].detach().cpu().tolist()
        for u_i, pid in enumerate(pids_cpu):
            if 0 <= pid < len(ws.point_table.units[u_i]):
                is_outer_u[u_i] = ws.point_table.units[u_i][pid].role == "outer_pi_sp"
            else:
                is_outer_u[u_i] = True
    else:
        is_outer_u.fill_(True)
    adopted_norm = torch.where(is_outer_u, ws.effective_sp[:, j], ws.drive_cmd[:, j])
    ws.last_sent_target[:, j] = torch.where(mask, adopted_norm, ws.last_sent_target[:, j])


@torch.no_grad()
def set_remote_auth(
    state: Union[SimState, WiringSimState],
    mv_idx: int,
    authorized: Union[bool, torch.Tensor],
    *,
    unit_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
) -> Union[SimState, WiringSimState]:
    """Update per-channel remote write authorization; every transition strictly increments `auth_epoch`."""
    is_sim = isinstance(state, SimState)
    ws_in = state.wiring_state if is_sim else state
    if ws_in is None:
        raise ValueError("set_remote_auth requires a SimState with initialized wiring_state")
    j = int(mv_idx)
    if j < 0 or j >= ws_in.nmv:
        raise IndexError(f"mv_idx={mv_idx} out of range for nmv={ws_in.nmv}")
    ws = ws_in.clone()
    dev = ws.remote_auth.device
    um = _resolve_unit_mask(ws.batch_size, unit_idx, dev)
    target = _broadcast_unit_bool(authorized, ws.batch_size, dev)
    old = ws.remote_auth[:, j]
    new_val = torch.where(um, target, old)
    changed = new_val != old
    revoking = changed & (~new_val)
    granting = changed & new_val
    ws.remote_auth[:, j] = new_val
    ws.auth_epoch[:, j] = ws.auth_epoch[:, j] + changed.long()
    ws.last_ack_ok[:, j] = torch.where(granting, torch.ones_like(granting), ws.last_ack_ok[:, j])
    ws.last_settled_timed_out[:, j] = torch.where(granting, torch.zeros_like(granting), ws.last_settled_timed_out[:, j])
    # Any auth_epoch transition invalidates old-epoch pending slots for channel j
    ws.pending_count[:, j] = torch.where(changed, torch.zeros_like(ws.pending_count[:, j]), ws.pending_count[:, j])
    ws.pending_oldest_send_tick[:, j] = torch.where(
        changed, torch.full_like(ws.pending_oldest_send_tick[:, j], -1), ws.pending_oldest_send_tick[:, j]
    )
    ws.pending_timed_out[:, j] = torch.where(
        changed, ws.last_settled_timed_out[:, j], ws.pending_timed_out[:, j]
    )
    _sync_last_sent_for_channel(ws, j, revoking)
    return state.replace(wiring_state=ws) if is_sim else ws


@torch.no_grad()
def set_local_manual(
    state: Union[SimState, WiringSimState],
    mv_idx: int,
    local_manual: Union[bool, torch.Tensor],
    *,
    unit_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
) -> Union[SimState, WiringSimState]:
    """Toggle field local manual override; every transition strictly increments `auth_epoch`."""
    is_sim = isinstance(state, SimState)
    ws_in = state.wiring_state if is_sim else state
    if ws_in is None:
        raise ValueError("set_local_manual requires a SimState with initialized wiring_state")
    j = int(mv_idx)
    if j < 0 or j >= ws_in.nmv:
        raise IndexError(f"mv_idx={mv_idx} out of range for nmv={ws_in.nmv}")
    ws = ws_in.clone()
    dev = ws.local_manual.device
    um = _resolve_unit_mask(ws.batch_size, unit_idx, dev)
    target = _broadcast_unit_bool(local_manual, ws.batch_size, dev)
    old = ws.local_manual[:, j]
    new_val = torch.where(um, target, old)
    changed = new_val != old
    entering_manual = changed & new_val
    exiting_manual = changed & (~new_val)
    ws.local_manual[:, j] = new_val
    ws.auth_epoch[:, j] = ws.auth_epoch[:, j] + changed.long()
    ws.last_ack_ok[:, j] = torch.where(exiting_manual, torch.ones_like(exiting_manual), ws.last_ack_ok[:, j])
    ws.last_settled_timed_out[:, j] = torch.where(
        exiting_manual, torch.zeros_like(exiting_manual), ws.last_settled_timed_out[:, j]
    )
    ws.pending_count[:, j] = torch.where(changed, torch.zeros_like(ws.pending_count[:, j]), ws.pending_count[:, j])
    ws.pending_oldest_send_tick[:, j] = torch.where(
        changed, torch.full_like(ws.pending_oldest_send_tick[:, j], -1), ws.pending_oldest_send_tick[:, j]
    )
    ws.pending_timed_out[:, j] = torch.where(
        changed, ws.last_settled_timed_out[:, j], ws.pending_timed_out[:, j]
    )
    if is_sim and bool(entering_manual.any()):
        # Freeze drive command at current physical actuator command on transition into field local manual
        ws.drive_cmd[:, j] = torch.where(entering_manual, state.u[:, j].to(ws.drive_cmd.dtype), ws.drive_cmd[:, j])
    _sync_last_sent_for_channel(ws, j, entering_manual)
    return state.replace(wiring_state=ws) if is_sim else ws


@torch.no_grad()
def switch_channel_write_point(
    batch: ProcessBatch,
    state: SimState,
    mv_idx: int,
    new_spec: ChannelWiringSpec,
    *,
    unit_idx: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    builtin_regulators: Optional[Any] = None,
) -> tuple[ProcessBatch, SimState]:
    """Bumplessly switch channel `mv_idx` to `new_spec` (e.g. direct pump `%` <-> inner PI flow SP `t/h`).

    Preserves separate per-write-point history buffers with distinct `write_unit`s, invalidates any
    in-flight commands tagged for the previous write point (incrementing `auth_epoch` and updating
    `active_write_tag_id`), validates against built-in inner regulators and duplicate physical devices,
    and initializes `effective_sp` / `integrator` bumplessly from the currently adopted drive command.
    """
    if batch.wiring_spec is None:
        raise ValueError("switch_channel_write_point requires batch.wiring_spec to be set")
    if state.wiring_state is None:
        raise ValueError("switch_channel_write_point requires state.wiring_state to be initialized")
    j = int(mv_idx)
    if j < 0 or j >= batch.nmv:
        raise IndexError(f"mv_idx={mv_idx} out of range for nmv={batch.nmv}")
    if new_spec.mv_idx is not None and int(new_spec.mv_idx) != j:
        raise ValueError(f"new_spec.mv_idx={new_spec.mv_idx} does not match mv_idx={j}")
    if new_spec.inner_pv_idx is not None and (new_spec.inner_pv_idx < 0 or new_spec.inner_pv_idx >= batch.ncv):
        raise IndexError(f"new_spec.inner_pv_idx={new_spec.inner_pv_idx} out of range for ncv={batch.ncv}")

    w_new: CompiledWiring = batch.wiring_spec.clone()
    ws_new: WiringSimState = state.wiring_state.clone()
    dev = w_new.device
    um = _resolve_unit_mask(batch.n, unit_idx, dev)
    sel_units = [u_i for u_i, flag in enumerate(um.detach().cpu().tolist()) if flag]

    caps_all = (
        inspect_batch_port_capabilities(batch, builtin_regulators=builtin_regulators)
        if builtin_regulators is not None
        else w_new.port_capabilities
    )
    rowm_cpu = batch.c["rowm"].detach().cpu()

    phys_list = [list(row) for row in w_new.physical_device_ids]
    tags_list = [list(row) for row in w_new.write_tags]
    units_list = [list(row) for row in w_new.write_units]
    gnames_list = [list(row) for row in w_new.linked_group_names]
    specs_list = [list(row) for row in w_new.channel_specs]
    resolved_pv_by_u: dict[int, Optional[int]] = {}

    for u in sel_units:
        cap = caps_all[u][j]
        spec_u = batch.public_spec(episode=u, units="physical")
        if new_spec.mv_name is not None:
            res_mv = _resolve_mv_name_to_internal_idx(
                str(new_spec.mv_name), unit_idx=u, spec_u=spec_u, caps_u=caps_all[u]
            )
            if res_mv != j:
                raise ValueError(
                    f"new_spec.mv_name={new_spec.mv_name!r} resolves to mv_idx={res_mv} != mv_idx={j} (unit={u})"
                )
        if new_spec.inner_pv_name is not None:
            res_pv: Optional[int] = _resolve_pv_name_to_internal_idx(
                str(new_spec.inner_pv_name), unit_idx=u, spec_u=spec_u, rowm_u=rowm_cpu[u]
            )
            if new_spec.inner_pv_idx is not None and int(new_spec.inner_pv_idx) != res_pv:
                raise ValueError(
                    f"Conflicting new_spec.inner_pv_idx={new_spec.inner_pv_idx} and "
                    f"inner_pv_name={new_spec.inner_pv_name!r} (resolves to {res_pv}) on unit={u}"
                )
        else:
            res_pv = int(new_spec.inner_pv_idx) if new_spec.inner_pv_idx is not None else None
        resolved_pv_by_u[u] = res_pv

        if new_spec.role == "outer_pi_sp":
            if cap.has_builtin_regulator:
                raise ValueError(
                    f"Cannot wrap a port that already has a built-in inner regulator: "
                    f"unit={u}, mv_idx={j}, port_name={cap.port_name!r}"
                )
            if (not cap.active) or (not cap.has_write_auth):
                raise ValueError(
                    f"Cannot add outer_pi_sp when port lacks write authorization or is inactive: "
                    f"unit={u}, mv_idx={j}, port_name={cap.port_name!r}, "
                    f"active={cap.active}, has_write_auth={cap.has_write_auth}"
                )
            if (not cap.eligible_inner_pvs) or (res_pv not in cap.eligible_inner_pvs):
                raise ValueError(
                    f"Cannot add outer_pi_sp without a valid measured process PV: "
                    f"unit={u}, mv_idx={j}, port_name={cap.port_name!r}, "
                    f"inner_pv_idx={res_pv!r}, eligible_inner_pvs={cap.eligible_inner_pvs}"
                )
        for other_j in range(batch.nmv):
            if other_j != j and phys_list[u][other_j] == new_spec.physical_device_id:
                raise ValueError(
                    f"Multiple active final write sources target the same physical device/drive "
                    f"{new_spec.physical_device_id!r} (mv_idx={other_j} and mv_idx={j}, unit={u})"
                )
            if (
                other_j != j
                and new_spec.linked_group_id is not None
                and gnames_list[u][other_j] == new_spec.linked_group_id
                and int(w_new.delay_ticks[u, other_j].item()) != int(new_spec.delay_ticks)
            ):
                raise ValueError(
                    f"Heterogeneous delay_ticks inside atomic linked_group_id={new_spec.linked_group_id!r} "
                    f"is rejected (unit={u}, mv_idx={j} delay={new_spec.delay_ticks} vs "
                    f"mv_idx={other_j} delay={int(w_new.delay_ticks[u, other_j].item())})"
                )
        _validate_write_affine_for_dtype(
            new_spec.write_scale, new_spec.write_offset, w_new.write_scale.dtype, unit=u, mv_idx=j
        )
        phys_list[u][j] = new_spec.physical_device_id
        tags_list[u][j] = new_spec.write_tag
        units_list[u][j] = new_spec.write_unit
        gnames_list[u][j] = new_spec.linked_group_id
        specs_list[u][j] = replace(new_spec, mv_idx=j, inner_pv_idx=res_pv)

    w_new.physical_device_ids = tuple(tuple(r) for r in phys_list)
    w_new.write_tags = tuple(tuple(r) for r in tags_list)
    w_new.write_units = tuple(tuple(r) for r in units_list)
    w_new.linked_group_names = tuple(tuple(r) for r in gnames_list)
    w_new._has_linked_groups = any(g is not None for row in w_new.linked_group_names for g in row)
    w_new.channel_specs = tuple(tuple(r) for r in specs_list)

    new_tag_id = stable_tag_id(new_spec.write_tag)
    new_gid = stable_group_id(new_spec.linked_group_id)
    sel_t = torch.tensor(sel_units, dtype=torch.long, device=dev)

    w_new.role_id[sel_t, j] = ROLE_TO_ID[new_spec.role]
    w_new.period_ticks[sel_t, j] = int(new_spec.period_ticks)
    w_new.delay_ticks[sel_t, j] = int(new_spec.delay_ticks)
    w_new.readback_source_id[sel_t, j] = READBACK_TO_ID[new_spec.readback_source]
    w_new.fallback_id[sel_t, j] = FALLBACK_TO_ID[new_spec.fallback_on_remote_loss]
    pv_sel_t = torch.tensor(
        [resolved_pv_by_u[u] if resolved_pv_by_u[u] is not None else -1 for u in sel_units],
        dtype=torch.long,
        device=dev,
    )
    w_new.inner_pv_idx[sel_t, j] = pv_sel_t
    w_new.kp[sel_t, j] = float(new_spec.kp)
    w_new.ti[sel_t, j] = float(new_spec.ti)
    w_new.anti_windup[sel_t, j] = bool(new_spec.anti_windup)
    w_new.linked_group_id[sel_t, j] = new_gid
    w_new.expose_role_to_policy[sel_t, j] = bool(new_spec.expose_role_to_policy)
    w_new.has_initial_sp[sel_t, j] = new_spec.initial_sp is not None
    w_new.initial_sp[sel_t, j] = float(new_spec.initial_sp) if new_spec.initial_sp is not None else 0.0
    w_new.has_sp_lo[sel_t, j] = new_spec.sp_lo is not None
    w_new.sp_lo[sel_t, j] = float(new_spec.sp_lo) if new_spec.sp_lo is not None else 0.0
    w_new.has_sp_hi[sel_t, j] = new_spec.sp_hi is not None
    w_new.sp_hi[sel_t, j] = float(new_spec.sp_hi) if new_spec.sp_hi is not None else 1.0
    w_new.write_offset[sel_t, j] = float(new_spec.write_offset)
    w_new.write_scale[sel_t, j] = float(new_spec.write_scale)
    w_new.write_tag_id[sel_t, j] = new_tag_id
    w_new.zero_delta_policy_id[sel_t, j] = ZERO_DELTA_TO_ID[new_spec.zero_delta_policy]
    w_new.in_flight_policy_id[sel_t, j] = IN_FLIGHT_POLICY_TO_ID[new_spec.in_flight_policy]
    w_new.ack_timeout_ticks[sel_t, j] = (
        int(new_spec.ack_timeout_ticks) if new_spec.ack_timeout_ticks is not None else -1
    )
    prov_id_sw, wp_known_sw, cert_sgn_sw = _resolve_channel_prior_provenance(new_spec)
    w_new.prior_provenance_id[sel_t, j] = prov_id_sw
    w_new.write_point_prior_known[sel_t, j] = wp_known_sw
    w_new.certified_gain_sign[sel_t, j] = cert_sgn_sw

    # Expand in-flight buffer depth if needed
    need_q = int(w_new.delay_ticks.max().item()) + 4
    if need_q > ws_new.in_flight.depth:
        ws_new.in_flight = ws_new.in_flight.pad_depth(need_q)

    # Register/reuse static PointEntry per selected unit (zero extra history tensor allocation!)
    pt_w = w_new.point_table
    pt_ws = ws_new.point_table
    new_pids_w: list[int] = []
    new_pids_ws: list[int] = []
    for u in sel_units:
        resolved_u = specs_list[u][j]
        pt_w, pid_w = pt_w.register_point(u, resolved_u, j)
        pt_ws, pid_ws = pt_ws.register_point(u, resolved_u, j)
        new_pids_w.append(pid_w)
        new_pids_ws.append(pid_ws)
    w_new.point_table = pt_w
    ws_new.point_table = pt_ws
    w_new.active_point_id[sel_t, j] = torch.tensor(new_pids_w, dtype=torch.long, device=dev)

    sel_ws = sel_t.to(ws_new.drive_cmd.device)
    # Invalidate in-flight commands issued under the old write point
    ws_new.auth_epoch[sel_ws, j] = ws_new.auth_epoch[sel_ws, j] + 1
    ws_new.last_ack_ok[sel_ws, j] = True
    ws_new.last_settled_timed_out[sel_ws, j] = False
    ws_new.pending_count[sel_ws, j] = 0
    ws_new.pending_oldest_send_tick[sel_ws, j] = -1
    ws_new.pending_timed_out[sel_ws, j] = False
    ws_new.active_write_tag_id[sel_ws, j] = new_tag_id
    ws_new.active_point_id[sel_ws, j] = torch.tensor(new_pids_ws, dtype=torch.long, device=ws_new.drive_cmd.device)

    # Bumpless transfer from currently adopted physical drive command!
    u_adopted = ws_new.drive_cmd[sel_ws, j].clone()
    if new_spec.role == "outer_pi_sp":
        pv_ws_idx = pv_sel_t.to(ws_new.drive_cmd.device)
        pv_cur = state.yt[sel_ws, pv_ws_idx].to(ws_new.drive_cmd.dtype)
        if new_spec.initial_sp is None:
            sp_norm = pv_cur
        else:
            sp_norm = torch.full_like(
                pv_cur, (float(new_spec.initial_sp) - float(new_spec.write_offset)) / float(new_spec.write_scale)
            )
        ws_new.effective_sp[sel_ws, j] = sp_norm
        ws_new.last_sent_target[sel_ws, j] = sp_norm
        ws_new.integrator[sel_ws, j] = u_adopted - float(new_spec.kp) * (sp_norm - pv_cur)
        ws_new.adopted_cmd[sel_ws, j] = float(new_spec.write_offset) + sp_norm * float(new_spec.write_scale)
    else:
        ws_new.drive_cmd[sel_ws, j] = u_adopted
        ws_new.effective_sp[sel_ws, j] = u_adopted
        ws_new.last_sent_target[sel_ws, j] = u_adopted
        ws_new.integrator[sel_ws, j] = u_adopted
        ws_new.adopted_cmd[sel_ws, j] = float(new_spec.write_offset) + u_adopted * float(new_spec.write_scale)

    # Refresh current readback for the switched write point (keeping prev_readback intact!)
    raw_rb_val, raw_rb_known = _compute_raw_wired_readback(
        w_new,
        actual_pos=ws_new.actual_pos,
        effective_sp=ws_new.effective_sp,
        drive_cmd=ws_new.drive_cmd,
        fallback_u=state.u.to(ws_new.drive_cmd.device, ws_new.drive_cmd.dtype),
        mvm_b=batch.c["mvm"].to(ws_new.drive_cmd.device) > 0,
    )
    if w_new.readback_spec is not None and ws_new.readback_buf is not None:
        rb_sw, eff_rb_val, eff_rb_known = ReadbackBuffer.init(
            w_new.readback_spec,
            raw_val=raw_rb_val,
            raw_known=raw_rb_known,
            fallback_u=state.u.to(ws_new.drive_cmd.device, ws_new.drive_cmd.dtype),
            mvm_b=batch.c["mvm"].to(ws_new.drive_cmd.device) > 0,
        )
        ws_new.readback_buf.ring_val[sel_ws, :, j] = rb_sw.ring_val[sel_ws, :, j]
        ws_new.readback_buf.ring_known[sel_ws, :, j] = rb_sw.ring_known[sel_ws, :, j]
        ws_new.readback_buf.stale_val[sel_ws, j] = rb_sw.stale_val[sel_ws, j]
        ws_new.readback_buf.stale_known[sel_ws, j] = rb_sw.stale_known[sel_ws, j]
        ws_new.readback_buf.stale_age[sel_ws, j] = rb_sw.stale_age[sel_ws, j]
        ws_new.readback_buf.curr_age[sel_ws, j] = rb_sw.curr_age[sel_ws, j]
        ws_new.curr_readback_val[sel_ws, j] = eff_rb_val[sel_ws, j]
        ws_new.curr_readback_known[sel_ws, j] = eff_rb_known[sel_ws, j]
    else:
        ws_new.curr_readback_val[sel_ws, j] = raw_rb_val[sel_ws, j]
        ws_new.curr_readback_known[sel_ws, j] = raw_rb_known[sel_ws, j]

    new_batch = batch.with_wiring(w_new)
    new_state = state.replace(wiring_state=ws_new)
    return new_batch, new_state


# ----------------------------------------------------------------------
# Unified Wired Stepping (delegates physics to `hflash.core.step`)
# ----------------------------------------------------------------------
@torch.no_grad()
def step_wired(
    batch: ProcessBatch,
    state: SimState,
    command: Optional[torch.Tensor],
    k: int,
    *,
    command_mode: Literal["delta", "absolute"] = "delta",
    command_mask: Optional[torch.Tensor] = None,
    valid_until_tick: Optional[Union[int, torch.Tensor]] = None,
    request_id: Optional[Union[int, torch.Tensor]] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    calm: bool = False,
    unpermute: bool = True,
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
    record_history: bool = True,
) -> tuple[SimState, StepOut]:
    """Advance a wired `ProcessBatch` one tick `k -> k+1` while delegating ALL plant physics to `hflash.core.step`.

    Request-ID validation contract (#799):
      - `request_id` must be `None`, a non-negative Python `int` (not `bool` / `float`), or an integer
        `torch.Tensor` (`int8`/`int16`/`int32`/`int64`/`uint8`, never `bool`/`float`/`complex`).
      - Non-integer dtypes, `bool`, `float`, and negative Python `int` raise `ValueError` immediately.
      - For integer `Tensor` inputs (zero-sync hot path), unselected / masked-out padding slots
        (`~has_cmd`) may carry negative sentinels (e.g. `-1`), while any selected write slot with
        `request_id < 0` is rejected at enqueue time without occupying `in_flight` (preserving
        `pending_count == 0` and atomic linked-group integrity).

    Write-point bounds & slew contract (#797, #798, #839, #850, #867):
      - Upper-layer write-point clamping at both enqueue and adoption matches `mv_write_point_lo` /
        `mv_write_point_hi` identically (including task + `CapSpec` bounds on `direct_actuator` /
        `built_in_sp` / `unknown` channels intersected with explicit `sp_lo` / `sp_hi`).
      - For `direct_actuator` / `built_in_sp` / `unknown` channels (no independent inner PI loop),
        `ws.drive_cmd` (`mv_write_point_pos`) and `ws.effective_sp` always track `_step_unwired`'s
        post-slew, post-limit commanded drive `next_st_base.u` (#867) whenever `FAULT_SLEW_DEGRADE`,
        dynamic `[u_lo, u_hi]` tightening, or single-tick absolute jumps (`|target - st.u| > sl_eff`)
        prevent reaching `drive_cmd_base` in one tick, eliminating hidden windup / post-hold phantom
        creep and out-of-bounds write-point desync while leaving physical actuator lag (`st.ua` /
        `st.xv`) intact inside `_step_unwired`.
      - `mv_write_point_slew` / `mv_write_point_slew_nom` cap each single delta request relative to
        its issue base (`last_sent_base`). Under non-tightening dynamic write-point bounds,
        consecutive adopted write-point values under `ordered_pipelined` with `delay_ticks >= 1`
        and `no_send` differ by at most `min(2 * mv_write_point_slew, mv_write_point_hi - mv_write_point_lo)`
        (and at most `1 * mv_write_point_slew` for delta requests chained onto `last_sent_target`).
        Under dynamic limit tightening between issue and settlement, adoption-time re-clamping onto
        the current tick's `[mv_write_point_lo, mv_write_point_hi]` marks
        `WiringSimState.last_settled_clipped == True` (on `outer_pi_sp`, `mv_write_point_pos`
        shifts directly onto the tightened SP bound; on `direct_actuator` / `built_in_sp`, both
        `mv_write_point_pos` and lower-layer commanded `mv_pos` return toward the tightened bounds
        at effective slew `<= mv_slew_nom` per tick, while `adopted_cmd` records the clamped packet
        target). Commanded drive position `mv_pos` (distinct from physical valve-stem feedback
        `mv_achieved` when `mv_ach_known == 1`) obeys `|mv_pos[t+1] - mv_pos[t]| <= mv_slew_nom` on
        every tick and `<= mv_slew = min(mv_slew_nom, mv_hi - mv_lo)` whenever `mv_pos[t]` starts
        inside `[mv_lo, mv_hi]`.
    """
    from hflash.core.limits import command_bounds
    from hflash.core.step import _step_unwired
    from hflash.protocol.obs import unpermute_action

    w_raw: Optional[CompiledWiring] = batch.wiring_spec
    if w_raw is None:
        raise ValueError("step_wired requires batch.wiring_spec to be set")
    if command_mode not in ("delta", "absolute"):
        raise ValueError(f"Unsupported command_mode={command_mode!r}; expected 'delta' or 'absolute'")

    ws = state.wiring_state if state.wiring_state is not None else init_wiring_state(batch, state)
    dev = batch.device
    phys_dtype = state.u.dtype if state.u.dtype in (torch.float32, torch.float64) else torch.float32
    n, nmv = batch.n, batch.nmv
    w = w_raw.to(dev, phys_dtype)
    mvm_raw = batch.c["mvm"]
    mvm = mvm_raw if (mvm_raw.device == dev and mvm_raw.dtype == phys_dtype) else mvm_raw.to(device=dev, dtype=phys_dtype)
    mvm_b = mvm > 0
    is_outer = (w.role_id == ROLE_OUTER_PI_SP) & mvm_b
    has_linked = w._has_linked_groups
    w_gid_active = torch.where(mvm_b, w.linked_group_id, -1) if has_linked else w.linked_group_id

    # Resolve current-tick task & CapSpec drive bounds once (shared across enqueue, adoption, inner PI, and _step_unwired)
    seg = batch.seg_at(k)
    t_k = batch.task(seg, k, subset=("ulo", "uhi", "cvw"))
    u_lo_raw = t_k["ulo"]
    u_hi_raw = t_k["uhi"]
    u_lo_task = u_lo_raw if (u_lo_raw.device == dev and u_lo_raw.dtype == phys_dtype) else u_lo_raw.to(dev, phys_dtype)
    u_hi_task = u_hi_raw if (u_hi_raw.device == dev and u_hi_raw.dtype == phys_dtype) else u_hi_raw.to(dev, phys_dtype)
    u_lo = u_lo_task.clamp(0.0, 1.0)
    u_hi = u_hi_task.clamp(0.0, 1.0)
    cap = batch.cap
    if cap is not None:
        cap_on = cap.active_at(k)
        nar = cap_on & cap.narrow_lim[:, None]
        u_lo_pub, u_hi_pub, _ = command_bounds(u_lo_task, u_hi_task, cap, nar, nar)
        drive_lo_norm = u_lo_pub.clamp(0.0, 1.0)
        drive_hi_norm = u_hi_pub.clamp(0.0, 1.0)
    else:
        drive_lo_norm = u_lo
        drive_hi_norm = u_hi
    drv_lo = w.write_offset + drive_lo_norm * w.write_scale
    drv_hi = w.write_offset + drive_hi_norm * w.write_scale

    # 1. Write-period gate, in-flight enqueue policy, zero-delta policy & vectorized enqueue into delayed command buffer
    write_window_open = mvm_b & ((int(k) % w.period_ticks.clamp_min(1)) == 0)
    auth_ok_pre = ws.remote_auth & (~ws.local_manual)
    single_in_flight_blocked = (w.in_flight_policy_id == IN_FLIGHT_SINGLE) & (ws.pending_count > 0)
    is_unconfirmed = w.in_flight_policy_id == IN_FLIGHT_UNCONFIRMED
    enqueue_blocked = single_in_flight_blocked | is_unconfirmed
    writable = write_window_open
    new_writable_ticks = ws.writable_ticks + writable.long()
    valid_window_now = write_window_open & auth_ok_pre & (~enqueue_blocked)
    new_valid_window_ticks = ws.valid_window_ticks + valid_window_now.long()

    q_in = ws.in_flight
    q_depth = q_in.depth
    q_valid = q_in.valid
    q_value = q_in.value
    q_deliver_tick = q_in.deliver_tick
    q_valid_until_tick = q_in.valid_until_tick
    q_issued_auth_epoch = q_in.issued_auth_epoch
    q_write_tag_id = q_in.write_tag_id
    q_linked_group_id = q_in.linked_group_id
    q_seq_id = q_in.seq_id
    q_request_id = q_in.request_id
    q_sent_clipped = q_in.sent_clipped
    q_send_tick = q_in.send_tick

    next_seq = ws.next_seq_id
    next_req = ws.next_request_id
    ws_last_sent = ws.last_sent_target
    new_last_sent_target = ws_last_sent if (ws_last_sent.device == dev and ws_last_sent.dtype == phys_dtype) else ws_last_sent.to(dev, phys_dtype)

    ws_eff_sp = ws.effective_sp if (ws.effective_sp.device == dev and ws.effective_sp.dtype == phys_dtype) else ws.effective_sp.to(dev, phys_dtype)
    ws_drv_cmd = ws.drive_cmd if (ws.drive_cmd.device == dev and ws.drive_cmd.dtype == phys_dtype) else ws.drive_cmd.to(dev, phys_dtype)
    base_eff_norm = torch.where(is_outer, ws_eff_sp, ws_drv_cmd)
    use_last_sent_base = w.zero_delta_policy_id == ZERO_DELTA_HOLD_LAST_SENT
    use_pipelined_last_sent = (
        (w.in_flight_policy_id == IN_FLIGHT_ORDERED_PIPELINED)
        & (ws.pending_count > 0)
        & (w.zero_delta_policy_id != ZERO_DELTA_RESEND_EFFECTIVE)
    )
    base_norm_default = torch.where(use_last_sent_base | use_pipelined_last_sent, new_last_sent_target, base_eff_norm)
    base_eng_default = w.write_offset + base_norm_default * w.write_scale
    outer_lo_eng = torch.where(w.has_sp_lo, w.sp_lo, w.write_offset)
    outer_hi_eng = torch.where(w.has_sp_hi, w.sp_hi, w.write_offset + w.write_scale)

    packet_sent = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    sent_request_id = torch.full((n, nmv), -1, dtype=torch.long, device=dev)
    sent_base = base_eng_default
    sent_target_raw = base_eng_default
    sent_target_clipped = base_eng_default
    sent_clipped = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    bad_action = torch.zeros(n, dtype=torch.bool, device=dev)
    w_scale_safe = w.write_scale.clamp_min(torch.finfo(phys_dtype).tiny)

    if command is not None:
        cmd_t = (
            command
            if (isinstance(command, torch.Tensor) and command.device == dev and command.dtype == phys_dtype)
            else torch.as_tensor(command, device=dev, dtype=phys_dtype)
        )
        if cmd_t.ndim == 1:
            cmd_t = cmd_t[None, :].expand(n, -1)
        if unpermute and batch.mv_perm is not None:
            inv = batch._mv_perm_inv
            if inv is not None and cmd_t.device == inv.device:
                cmd_t = cmd_t.index_select(-1, inv) if inv.ndim == 1 else torch.gather(cmd_t, -1, inv)
            else:
                cmd_t = unpermute_action(cmd_t, batch.mv_perm)

        if command_mask is not None:
            cm_t = (
                command_mask
                if (isinstance(command_mask, torch.Tensor) and command_mask.device == dev and command_mask.dtype == torch.bool)
                else torch.as_tensor(command_mask, device=dev, dtype=torch.bool)
            )
            if cm_t.ndim == 1:
                cm_t = cm_t[None, :].expand(n, -1)
            if unpermute and batch.mv_perm is not None:
                cm_t = unpermute_action(cm_t.long(), batch.mv_perm).bool()
            has_cmd = writable & cm_t & (~enqueue_blocked)
            active_cmd_check = mvm_b & cm_t
        else:
            has_cmd = writable & (~enqueue_blocked)
            active_cmd_check = mvm_b

        # Gate 5 parity with unwired `step_linear`: detect any non-finite entry in active MV
        # channels BEFORE packet rejection (`SETTLE_REJECTED_NONFINITE`), closed write windows,
        # or transport delay queues can swallow it.
        fin_cmd = torch.isfinite(cmd_t)
        bad_action = ((~fin_cmd) & active_cmd_check).any(dim=-1)

        slew_raw = batch.c["slew"]
        slew_t = slew_raw if (slew_raw.device == dev and slew_raw.dtype == phys_dtype) else slew_raw.to(dev, phys_dtype)
        step_eng = slew_t * w.write_scale
        if command_mode == "absolute":
            base_eng = base_eng_default
            raw_val = cmd_t
            clamped_dir = torch.where(w.has_sp_lo, torch.maximum(raw_val, w.sp_lo), raw_val)
            clamped_dir = torch.where(w.has_sp_hi, torch.minimum(clamped_dir, w.sp_hi), clamped_dir)
            clamped_dir = clamped_dir.clamp(drv_lo, drv_hi)
            clamped_outer = torch.minimum(torch.maximum(raw_val, outer_lo_eng), outer_hi_eng)
            clamped_eff = torch.where(is_outer, clamped_outer, clamped_dir)
            cmd_val = torch.where(fin_cmd, clamped_eff, raw_val)
            clipped_cand = fin_cmd & ((clamped_eff - raw_val).abs() > 1e-6 * w_scale_safe)
            if command_mask is not None:
                is_zero_abs = fin_cmd & (
                    (clamped_eff - base_eng).abs() <= 1e-7 * (slew_t.clamp_min(1e-12) * w_scale_safe)
                )
                suppress_self_abs = is_zero_abs & (w.zero_delta_policy_id == ZERO_DELTA_NO_SEND)
                cand_send_abs = has_cmd & (~suppress_self_abs)
                if has_linked:
                    same_active_grp_abs = (w_gid_active[:, :, None] >= 0) & (
                        w_gid_active[:, :, None] == w_gid_active[:, None, :]
                    )
                    grp_member_sending_abs = (same_active_grp_abs & cand_send_abs[:, None, :]).any(dim=-1)
                    has_cmd = torch.where(w_gid_active >= 0, has_cmd & grp_member_sending_abs, cand_send_abs)
                else:
                    has_cmd = cand_send_abs
        else:
            # Explicit zero_delta_policy handling:
            #   - "no_send" (default): zero delta suppresses packet send (unless co-member of an active linked group sends,
            #     in which case the zero-delta co-member holds `last_sent_target`); non-zero delta applies strictly relative
            #     to currently effective write-point base (`effective_sp` / `drive_cmd`), matching `ControlV1Session`
            #     `proposed = applied + delta` sent via `command_mode="absolute"` with zero blind-stacking overshoot!
            #   - "hold_last_sent": sends relative to `last_sent_target` (holds last transmitted target without reverting)
            #   - "resend_effective": explicit legacy opt-in sending relative to current `effective_sp` / `drive_cmd`
            is_zero_delta = fin_cmd & (cmd_t.abs() <= 1e-7)
            is_no_send = w.zero_delta_policy_id == ZERO_DELTA_NO_SEND
            suppress_self = is_zero_delta & is_no_send
            cand_send = has_cmd & (~suppress_self)
            if has_linked:
                same_active_grp = (w_gid_active[:, :, None] >= 0) & (w_gid_active[:, :, None] == w_gid_active[:, None, :])
                grp_member_sending = (same_active_grp & cand_send[:, None, :]).any(dim=-1)
                has_cmd = torch.where(w_gid_active >= 0, has_cmd & grp_member_sending, cand_send)
            else:
                has_cmd = cand_send

            # Clean single ordered_pipelined semantics: whenever a packet is in flight (`pending_count > 0`)
            # under `ordered_pipelined` (and not explicit `resend_effective`), anchor delta moves on
            # `last_sent_target` so consecutive pipelined packets chain cleanly without even/odd lane-split!
            use_last_sent_eff = use_last_sent_base | suppress_self | use_pipelined_last_sent
            base_norm_delta = torch.where(use_last_sent_eff, new_last_sent_target, base_eff_norm)
            base_eng = w.write_offset + base_norm_delta * w.write_scale
            # Gate 4 contract: clamp finite normalized delta commands strictly to [-1.0, 1.0]
            # BEFORE computing raw_val so over-limit actions equal clipped actions bit-for-bit,
            # while preserving non-finite entries for atomic queue validation & Gate 5 fail latch!
            cmd_delta_eff = torch.where(fin_cmd, cmd_t.clamp(-1.0, 1.0), cmd_t)
            raw_val = base_eng + cmd_delta_eff * step_eng
            # Clamp finite delta targets cleanly to declared bounds; preserve non-finite for atomic validation!
            clamped_dir = torch.where(w.has_sp_lo, torch.maximum(raw_val, w.sp_lo), raw_val)
            clamped_dir = torch.where(w.has_sp_hi, torch.minimum(clamped_dir, w.sp_hi), clamped_dir)
            clamped_dir = clamped_dir.clamp(drv_lo, drv_hi)
            clamped_outer = torch.minimum(torch.maximum(raw_val, outer_lo_eng), outer_hi_eng)
            clamped = torch.where(is_outer, clamped_outer, clamped_dir)
            cmd_val = torch.where(fin_cmd, clamped, cmd_t)
            clipped_cand = fin_cmd & ((clamped - raw_val).abs() > 1e-6 * w_scale_safe)

        if valid_until_tick is None:
            v_until = torch.full((n, nmv), BIG, dtype=torch.long, device=dev)
        elif isinstance(valid_until_tick, int) and not isinstance(valid_until_tick, bool):
            v_until = torch.full((n, nmv), int(valid_until_tick), dtype=torch.long, device=dev)
        else:
            vu_t = (
                valid_until_tick
                if (isinstance(valid_until_tick, torch.Tensor) and valid_until_tick.device == dev and valid_until_tick.dtype == torch.long)
                else torch.as_tensor(valid_until_tick, device=dev, dtype=torch.long)
            )
            if vu_t.ndim == 0:
                v_until = vu_t.expand(n, nmv)
            elif vu_t.ndim == 1:
                v_until = vu_t[:, None].expand(n, nmv) if vu_t.shape[0] == n else vu_t[None, :].expand(n, nmv)
            else:
                v_until = vu_t
                if unpermute and batch.mv_perm is not None:
                    v_until = unpermute_action(v_until, batch.mv_perm)
        # When an explicit per-channel `ack_timeout_ticks >= 0` is configured, enforce its transport
        # delivery deadline (`k + ack_timeout_ticks`) so genuinely late packets settle as `SETTLE_EXPIRED`.
        has_explicit_to = w.ack_timeout_ticks >= 0
        v_until = torch.where(has_explicit_to, torch.minimum(v_until, int(k) + w.ack_timeout_ticks), v_until)

        if request_id is None:
            unit_has_enq = has_cmd.any(dim=1)  # (B,)
            req_id = next_req[:, None].expand(n, nmv)
            next_req = next_req + unit_has_enq.long()
        elif isinstance(request_id, bool):
            raise ValueError(
                f"request_id must be a non-negative integer or integer tensor, got bool ({request_id!r})"
            )
        elif isinstance(request_id, int):
            if request_id < 0:
                raise ValueError("request_id must be >= 0 (negative values are reserved for empty queue slots)")
            unit_has_enq = has_cmd.any(dim=1)  # (B,)
            req_id = torch.full((n, nmv), int(request_id), dtype=torch.long, device=dev)
            next_req = torch.where(unit_has_enq, next_req.clamp_min(int(request_id) + 1), next_req)
        elif isinstance(request_id, (float, complex)):
            raise ValueError(
                f"request_id must be a non-negative integer or integer tensor, got {type(request_id).__name__} ({request_id!r})"
            )
        else:
            if isinstance(request_id, torch.Tensor):
                if request_id.dtype not in _REQUEST_ID_INT_DTYPES:
                    raise ValueError(
                        f"request_id tensor must have an integer dtype, got {request_id.dtype}"
                    )
                rid_t = (
                    request_id
                    if (request_id.device == dev and request_id.dtype == torch.long)
                    else request_id.to(device=dev, dtype=torch.long)
                )
            else:
                rid_raw = torch.as_tensor(request_id)
                if rid_raw.dtype not in _REQUEST_ID_INT_DTYPES:
                    raise ValueError(
                        f"request_id must have an integer dtype, got {rid_raw.dtype}"
                    )
                rid_t = rid_raw.to(device=dev, dtype=torch.long)
            if rid_t.ndim == 0:
                req_id = rid_t.expand(n, nmv)
            elif rid_t.ndim == 1:
                if rid_t.shape[0] == n:
                    req_id = rid_t[:, None].expand(n, nmv)
                elif rid_t.shape[0] == nmv:
                    req_id = rid_t[None, :].expand(n, nmv)
                    if unpermute and batch.mv_perm is not None:
                        req_id = unpermute_action(req_id, batch.mv_perm)
                else:
                    raise ValueError(
                        f"1D request_id length {rid_t.shape[0]} must match batch.n={n} or batch.nmv={nmv}"
                    )
            elif rid_t.ndim == 2 and tuple(rid_t.shape) == (n, nmv):
                req_id = rid_t
                if unpermute and batch.mv_perm is not None:
                    req_id = unpermute_action(req_id, batch.mv_perm)
            else:
                raise ValueError(
                    f"request_id shape {tuple(rid_t.shape)} incompatible with (batch.n={n}, batch.nmv={nmv})"
                )
            # Zero-sync enqueue gate (#799): unselected/padding slots (`~has_cmd`) may hold negative
            # sentinels (e.g. -1), whereas selected write slots with negative request_id NEVER enter
            # `in_flight` (preventing negative-ID queue occupation & partial linked-group enqueues).
            req_id_ok = req_id >= 0
            if has_linked:
                same_active_grp_rid = (w_gid_active[:, :, None] >= 0) & (
                    w_gid_active[:, :, None] == w_gid_active[:, None, :]
                )
                grp_rid_bad = (same_active_grp_rid & has_cmd[:, None, :] & (~req_id_ok[:, None, :])).any(dim=-1)
                has_cmd = has_cmd & req_id_ok & (~grp_rid_bad)
            else:
                has_cmd = has_cmd & req_id_ok
            unit_has_enq = has_cmd.any(dim=1)  # (B,)
            max_enq_rid = torch.where(has_cmd, req_id, -1).amax(dim=1)
            next_req = torch.where(unit_has_enq, torch.maximum(next_req, max_enq_rid + 1), next_req)

        deliver_k = int(k) + w.delay_ticks

        # Pick first free slot per (unit, channel); fall back to oldest seq_id if full (100% vectorized, zero .nonzero())
        free_mask = ~q_valid  # (B, Q, nmv)
        any_free = free_mask.any(dim=1)  # (B, nmv)
        first_free = free_mask.to(torch.int8).argmax(dim=1)  # (B, nmv)
        oldest_slot = q_seq_id.argmin(dim=1)  # (B, nmv)
        slot_idx = torch.where(any_free, first_free, oldest_slot)  # (B, nmv)

        slot_axis = _get_slot_axis(q_depth, dev)  # (1, Q, 1)
        slot_match = (slot_axis == slot_idx[:, None, :]) & has_cmd[:, None, :]  # (B, Q, nmv)
        q_valid = slot_match | q_valid
        q_value = torch.where(slot_match, cmd_val[:, None, :], q_value)
        q_deliver_tick = torch.where(slot_match, deliver_k[:, None, :], q_deliver_tick)
        q_valid_until_tick = torch.where(slot_match, v_until[:, None, :], q_valid_until_tick)
        q_issued_auth_epoch = torch.where(slot_match, ws.auth_epoch[:, None, :], q_issued_auth_epoch)
        q_write_tag_id = torch.where(slot_match, ws.active_write_tag_id[:, None, :], q_write_tag_id)
        q_linked_group_id = torch.where(slot_match, w_gid_active[:, None, :], q_linked_group_id)
        q_seq_id = torch.where(slot_match, next_seq[:, None, :], q_seq_id)
        q_request_id = torch.where(slot_match, req_id[:, None, :], q_request_id)
        q_sent_clipped = torch.where(slot_match, clipped_cand[:, None, :], q_sent_clipped)
        q_send_tick = torch.where(slot_match, int(k), q_send_tick)
        next_seq = next_seq + has_cmd.long()

        # Record per-step send telemetry & update last_sent_target for authorized enqueued finite targets
        packet_sent = has_cmd
        sent_request_id = torch.where(has_cmd, req_id, -1)
        sent_base = torch.where(has_cmd, base_eng, base_eng_default)
        sent_target_raw = torch.where(has_cmd, raw_val, base_eng_default)
        sent_target_clipped = torch.where(has_cmd, cmd_val, base_eng_default)
        sent_clipped = has_cmd & clipped_cand

        sent_norm = (cmd_val - w.write_offset) / w_scale_safe
        sent_norm = torch.where(~is_outer, sent_norm.clamp(drive_lo_norm, drive_hi_norm), sent_norm)
        upd_sent = has_cmd & auth_ok_pre & fin_cmd
        new_last_sent_target = torch.where(upd_sent, sent_norm, new_last_sent_target)

    # 2. Deliver due commands (`deliver_tick <= k`) & validate auth / epoch / tag / ttl / finiteness / request_id
    slot_due = q_valid & (q_deliver_tick <= int(k))  # (B, Q, nmv)
    any_due = slot_due.any(dim=1)  # (B, nmv)
    masked_seq = torch.where(slot_due, q_seq_id, -1)
    win_slot = masked_seq.argmax(dim=1)  # (B, nmv)
    ws_idx = win_slot[:, None, :]

    due_val = torch.gather(q_value, 1, ws_idx)[:, 0, :]
    due_vuntil = torch.gather(q_valid_until_tick, 1, ws_idx)[:, 0, :]
    due_epoch = torch.gather(q_issued_auth_epoch, 1, ws_idx)[:, 0, :]
    due_tag = torch.gather(q_write_tag_id, 1, ws_idx)[:, 0, :]
    due_gid = torch.gather(q_linked_group_id, 1, ws_idx)[:, 0, :]
    due_req_id = torch.gather(q_request_id, 1, ws_idx)[:, 0, :]
    due_clipped = torch.gather(q_sent_clipped, 1, ws_idx)[:, 0, :]

    # Consume all due slots regardless of acceptance (canonicalize cleared slots to zero / sentinel)
    keep = q_valid & (~slot_due)
    q = InFlightQueue(
        valid=keep,
        value=torch.where(keep, q_value, 0.0),
        deliver_tick=torch.where(keep, q_deliver_tick, 0),
        valid_until_tick=torch.where(keep, q_valid_until_tick, BIG),
        issued_auth_epoch=torch.where(keep, q_issued_auth_epoch, 0),
        write_tag_id=torch.where(keep, q_write_tag_id, 0),
        linked_group_id=torch.where(keep, q_linked_group_id, -1),
        seq_id=torch.where(keep, q_seq_id, 0),
        request_id=torch.where(keep, q_request_id, -1),
        sent_clipped=keep & q_sent_clipped,
        send_tick=torch.where(keep, q_send_tick, -1),
    )

    is_finite = torch.isfinite(due_val)
    epoch_ok = due_epoch == ws.auth_epoch
    tag_ok = due_tag == ws.active_write_tag_id
    ttl_ok = int(k) <= due_vuntil
    auth_ok = auth_ok_pre
    req_ok = due_req_id >= 0
    gid_ok = due_gid == w_gid_active
    member_ok = any_due & is_finite & epoch_ok & tag_ok & ttl_ok & auth_ok & req_ok & gid_ok

    stale_epoch_rej = any_due & (~epoch_ok)
    new_rejected_stale_epoch_count = ws.rejected_stale_epoch_count + stale_epoch_rej.long()

    # 3. Independent vs atomic linked-group acceptance (requiring exact expected member set AND identical request_id!)
    if has_linked:
        eff_gid = torch.where(mvm_b, torch.where(any_due, due_gid, w_gid_active), -1)  # (B, nmv)
        expected_in_group = (eff_gid[:, :, None] >= 0) & (
            (eff_gid[:, :, None] == eff_gid[:, None, :])
            | (eff_gid[:, :, None] == w_gid_active[:, None, :])
        )  # (B, nmv, nmv)
        group_has_due = (expected_in_group & any_due[:, None, :]).any(dim=-1)  # (B, nmv)
        group_all_ok = ((~expected_in_group) | member_ok[:, None, :]).all(dim=-1)  # (B, nmv)
        same_req_id = (due_req_id[:, :, None] == due_req_id[:, None, :]) & (due_req_id[:, :, None] >= 0)
        group_all_same_req = ((~expected_in_group) | same_req_id).all(dim=-1)  # (B, nmv)
        is_grouped = eff_gid >= 0
        accepted = torch.where(is_grouped, group_has_due & group_all_ok & group_all_same_req, member_ok)
    else:
        accepted = member_ok

    rejected = any_due & (~accepted)
    new_rejected_count = ws.rejected_count + rejected.long()

    # Request-ID settlement status & clipping attribution strictly tied to the settling request_id
    settled_request_id = torch.where(any_due, due_req_id, -1)
    rej_status = torch.where(
        ~is_finite,
        SETTLE_REJECTED_NONFINITE,
        torch.where(
            (~epoch_ok) | (~tag_ok) | (~gid_ok) | (~req_ok),
            SETTLE_REJECTED_EPOCH,
            torch.where(
                ~ttl_ok,
                SETTLE_EXPIRED,
                torch.where(~auth_ok, SETTLE_REJECTED_AUTH, SETTLE_REJECTED_GROUP),
            ),
        ),
    )
    settled_status = torch.where(~any_due, SETTLE_NONE, torch.where(accepted, SETTLE_ADOPTED, rej_status))

    # 4. Adopt accepted commands into write-point units & normalized setpoint/drive targets (#798, #839, #850)
    # Re-clamp settling targets against the CURRENT tick's `[drv_lo, drv_hi]` / `[outer_lo_eng, outer_hi_eng]`.
    # If dynamic limits tightened between issue and settlement, this re-clamp can pull `val_clamped`
    # onto the newly tightened bound by more than `2 * mv_write_point_slew` even for a small idle-issued
    # request; `adoption_clipped` marks `WiringSimState.last_settled_clipped = True` while step 6 still
    # enforces the hard single-tick commanded drive slew `|mv_pos[t+1] - mv_pos[t]| <= mv_slew_nom`
    # (and `<= mv_slew = min(mv_slew_nom, mv_hi - mv_lo)` once `mv_pos[t]` is inside `[mv_lo, mv_hi]`).
    val_safe = torch.where(is_finite, due_val, ws.adopted_cmd)
    val_clamped_dir = torch.where(w.has_sp_lo, torch.maximum(val_safe, w.sp_lo), val_safe)
    val_clamped_dir = torch.where(w.has_sp_hi, torch.minimum(val_clamped_dir, w.sp_hi), val_clamped_dir)
    val_clamped_dir = val_clamped_dir.clamp(drv_lo, drv_hi)
    val_clamped_outer = torch.minimum(torch.maximum(val_safe, outer_lo_eng), outer_hi_eng)
    val_clamped = torch.where(is_outer, val_clamped_outer, val_clamped_dir)
    adoption_clipped = accepted & ((val_clamped - val_safe).abs() > 1e-6 * w_scale_safe)
    settled_clipped = any_due & (due_clipped | adoption_clipped)
    val_norm = (val_clamped - w.write_offset) / w_scale_safe

    new_adopted_cmd = torch.where(accepted, val_clamped, ws.adopted_cmd)
    new_adopted_request_id = torch.where(accepted, due_req_id, ws.adopted_request_id)
    new_effective_update_ticks = ws.effective_update_ticks + accepted.long()

    new_effective_sp = torch.where(accepted & is_outer, val_norm, ws_eff_sp)
    drive_cmd_base = torch.where(
        accepted & (~is_outer), val_norm.clamp(drive_lo_norm, drive_hi_norm), ws_drv_cmd
    )
    new_effective_sp = torch.where(accepted & (~is_outer), drive_cmd_base, new_effective_sp)

    # 5. Distinct remote_loss_inner_auto vs field_local_manual & inner PI control law
    remote_lost_to_manual = (~ws.remote_auth) & (w.fallback_id == FALLBACK_FIELD_LOCAL_MANUAL)
    in_local_manual = ws.local_manual | remote_lost_to_manual
    inner_pi_active = is_outer & (~in_local_manual)

    pv_idx_safe = w.inner_pv_idx.clamp(0, max(batch.ncv - 1, 0))
    st_yt = state.yt if (state.yt.device == dev and state.yt.dtype == phys_dtype) else state.yt.to(dev, phys_dtype)
    pv = torch.gather(st_yt, 1, pv_idx_safe)
    err = new_effective_sp - pv

    dt_raw = batch.c["dt"]
    dt_s = (dt_raw if (dt_raw.device == dev and dt_raw.dtype == phys_dtype) else dt_raw.to(dev, phys_dtype))[:, None]
    ki = w.kp / w.ti.clamp_min(1e-9)
    di = ki * err * dt_s
    u_cand = ws.integrator + di + w.kp * err
    pushing_hi = (u_cand > u_hi) & (di > 0.0)
    pushing_lo = (u_cand < u_lo) & (di < 0.0)
    di_eff = torch.where(w.anti_windup & (pushing_hi | pushing_lo), 0.0, di)
    int_active = ws.integrator + di_eff
    int_active = torch.where(w.anti_windup, int_active.clamp(u_lo, u_hi), int_active)
    u_pi = (int_active + w.kp * err).clamp(u_lo, u_hi)

    # When in local manual, inner PI stops driving and tracks physical drive bumplessly
    new_integrator = torch.where(
        inner_pi_active,
        int_active,
        torch.where(is_outer & in_local_manual, drive_cmd_base - w.kp * err, ws.integrator),
    )
    u_drive_target = torch.where(inner_pi_active, u_pi, drive_cmd_base)

    # 6. Delegate ALL plant physics integration directly to `hflash.core.step._step_unwired` -> `step_linear`
    slew_c = batch.c["slew"]
    sl_nom = (slew_c if (slew_c.device == dev and slew_c.dtype == phys_dtype) else slew_c.to(dev, phys_dtype)).clamp_min(1e-12)
    st_u = state.u if (state.u.device == dev and state.u.dtype == phys_dtype) else state.u.to(dev, phys_dtype)
    a_plant = ((u_drive_target - st_u) / sl_nom).clamp(-1.0, 1.0) * mvm
    next_st_base, step_out = _step_unwired(
        batch,
        state,
        a_plant,
        k,
        guard_mode=guard_mode,
        calm=calm,
        unpermute=False,
        delay_mode=delay_mode,
        trip_check=trip_check,
        _seg=seg,
        _t_cur=t_k,
    )
    if command is not None:
        fail_eff = next_st_base.fail | bad_action
        stopped_eff = fail_eff | next_st_base.tripped
        next_st_base = next_st_base.replace(fail=fail_eff)
        step_out = replace(
            step_out,
            loss=torch.where(stopped_eff, L_FAIL, step_out.loss),
            cost=torch.where(stopped_eff, L_FAIL, step_out.cost),
            fail=fail_eff,
        )

    # 7. Update realized actuator state, factual accumulators, scheduled auth transition, readback, history & ledger
    prev_eff_sp = ws_eff_sp
    prev_drv_cmd = ws_drv_cmd
    prev_act_pos = ws.actual_pos if (ws.actual_pos.device == dev and ws.actual_pos.dtype == phys_dtype) else ws.actual_pos.to(dev, phys_dtype)
    next_u_p = next_st_base.u if next_st_base.u.dtype == phys_dtype else next_st_base.u.to(phys_dtype)
    # Sync lower-layer drive_cmd (and non-outer effective_sp) to `_step_unwired`'s post-slew,
    # post-limit `next_st_base.u` (#867): prevents hidden windup & phantom post-hold creep under
    # `FAULT_SLEW_DEGRADE` and prevents `mv_write_point_pos` from staying outside tightened
    # `[u_lo, u_hi]` bounds on `direct_actuator` / `built_in_sp` channels, while preserving
    # physical actuator lag (`st.ua` / `st.xv`) inside `_step_unwired` and avoiding 1-ULP
    # `(/ sl_nom) * sl_nom` round-trip drift when `drive_cmd_base` is in bounds and reached.
    eps_u = 4.0 * torch.finfo(phys_dtype).eps * torch.maximum(st_u.abs(), drive_cmd_base.abs()).clamp_min(1e-6)
    drive_cmd_in_bounds = (drive_cmd_base >= drive_lo_norm) & (drive_cmd_base <= drive_hi_norm)
    reached_base = drive_cmd_in_bounds & ((next_u_p - drive_cmd_base).abs() <= eps_u)
    new_drive_cmd_step = torch.where(
        (~inner_pi_active) & (~in_local_manual) & reached_base,
        drive_cmd_base,
        next_u_p,
    )
    new_effective_sp = torch.where(is_outer, new_effective_sp, new_drive_cmd_step)
    new_actual_pos = next_st_base.xv if next_st_base.xv.dtype == phys_dtype else next_st_base.xv.to(phys_dtype)

    # O(1) pure-tensor (B, nmv) factual accumulators (zero .item() / .nonzero())
    new_packets_sent_count = ws.packets_sent_count + packet_sent.long()
    new_settled_adopted_count = ws.settled_adopted_count + (settled_status == SETTLE_ADOPTED).long()
    new_settled_rejected_auth_count = ws.settled_rejected_auth_count + (settled_status == SETTLE_REJECTED_AUTH).long()
    new_settled_rejected_epoch_count = ws.settled_rejected_epoch_count + (settled_status == SETTLE_REJECTED_EPOCH).long()
    new_settled_expired_count = ws.settled_expired_count + (settled_status == SETTLE_EXPIRED).long()
    new_settled_rejected_group_count = ws.settled_rejected_group_count + (settled_status == SETTLE_REJECTED_GROUP).long()
    new_settled_rejected_nonfinite_count = (
        ws.settled_rejected_nonfinite_count + (settled_status == SETTLE_REJECTED_NONFINITE).long()
    )
    new_cum_actuator_travel = ws.cum_actuator_travel.to(dev, phys_dtype) + (new_actual_pos - prev_act_pos).abs() * mvm
    new_cum_drive_cmd_travel = ws.cum_drive_cmd_travel.to(dev, phys_dtype) + (new_drive_cmd_step - prev_drv_cmd).abs() * mvm
    new_cum_sp_travel = ws.cum_sp_travel.to(dev, phys_dtype) + (new_effective_sp - prev_eff_sp).abs() * mvm

    # Bumplessly re-sync last_sent_target when remote auth is unavailable or a current-epoch rejection
    # leaves no in-flight commands; stale-epoch / stale-write-tag rejections belong to a superseded
    # generation and MUST NOT poison the current epoch's `last_ack_ok` / `last_settled_timed_out` (#794).
    curr_epoch_rej = rejected & epoch_ok & tag_ok
    cur_adopted_norm = torch.where(is_outer, new_effective_sp, new_drive_cmd_step)
    still_in_flight = q.valid.any(dim=1)
    resync_sent = (~auth_ok) | ((curr_epoch_rej | (~is_outer)) & (~still_in_flight))
    new_last_sent_target = torch.where(resync_sent, cur_adopted_norm, new_last_sent_target)

    new_ack_ok = accepted | (ws.last_ack_ok & (~curr_epoch_rej))
    new_last_settled_tick = torch.where(any_due, int(k), ws.last_settled_tick)
    new_last_settled_timed_out = (~accepted) & (
        ((settled_status == SETTLE_EXPIRED) & epoch_ok & tag_ok) | ws.last_settled_timed_out
    )

    # Apply scheduled auth transitions for k -> k+1 cleanly before readback and pending-stats update
    (
        new_remote_auth,
        new_local_manual,
        new_auth_epoch,
        new_ack_ok,
        new_last_settled_timed_out,
        new_last_sent_target,
        new_drive_cmd,
    ) = _apply_scheduled_auth_at_tick(
        w,
        k_next=int(k) + 1,
        k_prev=int(k),
        remote_auth=ws.remote_auth,
        local_manual=ws.local_manual,
        auth_epoch=ws.auth_epoch,
        last_ack_ok=new_ack_ok,
        last_settled_timed_out=new_last_settled_timed_out,
        last_sent_target=new_last_sent_target,
        effective_sp=new_effective_sp,
        drive_cmd=new_drive_cmd_step,
        physical_u=next_u_p,
        mvm_b=mvm_b,
    )

    # Shift previous tick's readback cleanly before computing post-step readback (`mv_achieved[k] == mv_prev_achieved[k+1]`)
    prev_rb_val = ws.curr_readback_val if (ws.curr_readback_val.device == dev and ws.curr_readback_val.dtype == phys_dtype) else ws.curr_readback_val.to(dev, phys_dtype)
    prev_rb_known = ws.curr_readback_known if (ws.curr_readback_known.device == dev and ws.curr_readback_known.dtype == torch.bool) else ws.curr_readback_known.to(dev, dtype=torch.bool)
    raw_curr_rb_val, raw_curr_rb_known = _compute_raw_wired_readback(
        w,
        actual_pos=new_actual_pos,
        effective_sp=new_effective_sp,
        drive_cmd=new_drive_cmd,
        fallback_u=next_u_p,
        mvm_b=mvm_b,
    )
    if w.readback_spec is not None:
        base_rb_buf = ws.readback_buf
        if base_rb_buf is None:
            base_rb_buf, _, _ = ReadbackBuffer.init(
                w.readback_spec,
                raw_val=prev_rb_val,
                raw_known=prev_rb_known,
                fallback_u=st_u,
                mvm_b=mvm_b,
            )
        new_rb_buf, new_curr_rb_val, new_curr_rb_known = base_rb_buf.update(
            w.readback_spec,
            raw_val=raw_curr_rb_val,
            raw_known=raw_curr_rb_known,
            fallback_u=next_u_p,
            mvm_b=mvm_b,
            tick_now=int(k) + 1,
        )
    else:
        new_rb_buf = None
        new_curr_rb_val, new_curr_rb_known = raw_curr_rb_val, raw_curr_rb_known

    if record_history:
        new_history = ws.history.append_step(
            tick=int(k),
            values=new_adopted_cmd,
            point_ids=ws.active_point_id,
            valid=mvm_b,
            adopted=accepted,
        )
        new_ledger = ws.request_ledger.append_step(
            tick=int(k),
            write_window_open=write_window_open,
            packet_sent=packet_sent,
            sent_request_id=sent_request_id,
            sent_clipped=sent_clipped,
            settled_request_id=settled_request_id,
            settled_status=settled_status,
            settled_clipped=settled_clipped,
        )
    else:
        new_history = ws.history
        new_ledger = ws.request_ledger

    new_pending_cnt, new_pending_oldest, new_pending_to = _compute_pending_stats(
        q,
        auth_epoch=new_auth_epoch,
        active_write_tag_id=ws.active_write_tag_id,
        eff_ack_timeout_ticks=_effective_ack_timeout_ticks(w, dev),
        k=int(k) + 1,
        last_settled_timed_out=new_last_settled_timed_out,
        need_oldest=True,
    )
    assert new_pending_oldest is not None

    new_ws = WiringSimState(
        integrator=new_integrator,
        effective_sp=new_effective_sp,
        prev_effective_sp=prev_eff_sp,
        drive_cmd=new_drive_cmd,
        prev_drive_cmd=prev_drv_cmd,
        actual_pos=new_actual_pos,
        last_sent_target=new_last_sent_target,
        curr_readback_val=new_curr_rb_val,
        curr_readback_known=new_curr_rb_known,
        prev_readback_val=prev_rb_val,
        prev_readback_known=prev_rb_known,
        auth_epoch=new_auth_epoch,
        remote_auth=new_remote_auth,
        local_manual=new_local_manual,
        clock_tick=ws.clock_tick + 1,
        clock_s=ws.clock_s + batch.c["dt"].to(ws.clock_s.device, ws.clock_s.dtype),
        adopted_cmd=new_adopted_cmd,
        adopted_mask=accepted,
        adopted_request_id=new_adopted_request_id,
        rejected_stale_epoch_count=new_rejected_stale_epoch_count,
        rejected_count=new_rejected_count,
        writable_ticks=new_writable_ticks,
        effective_update_ticks=new_effective_update_ticks,
        active_write_tag_id=ws.active_write_tag_id,
        active_point_id=ws.active_point_id,
        next_seq_id=next_seq,
        next_request_id=next_req,
        last_write_window_open=write_window_open,
        last_packet_sent=packet_sent,
        last_sent_request_id=sent_request_id,
        last_sent_base=sent_base,
        last_sent_target_raw=sent_target_raw,
        last_sent_target_clipped=sent_target_clipped,
        last_sent_clipped=sent_clipped,
        last_settled_request_id=settled_request_id,
        last_settled_status=settled_status,
        last_settled_clipped=settled_clipped,
        last_ack_ok=new_ack_ok,
        last_settled_tick=new_last_settled_tick,
        last_settled_timed_out=new_last_settled_timed_out,
        pending_count=new_pending_cnt,
        pending_oldest_send_tick=new_pending_oldest,
        pending_timed_out=new_pending_to,
        valid_window_ticks=new_valid_window_ticks,
        packets_sent_count=new_packets_sent_count,
        settled_adopted_count=new_settled_adopted_count,
        settled_rejected_auth_count=new_settled_rejected_auth_count,
        settled_rejected_epoch_count=new_settled_rejected_epoch_count,
        settled_expired_count=new_settled_expired_count,
        settled_rejected_group_count=new_settled_rejected_group_count,
        settled_rejected_nonfinite_count=new_settled_rejected_nonfinite_count,
        cum_actuator_travel=new_cum_actuator_travel,
        cum_drive_cmd_travel=new_cum_drive_cmd_travel,
        cum_sp_travel=new_cum_sp_travel,
        in_flight=q,
        history=new_history,
        request_ledger=new_ledger,
        point_table=ws.point_table,
        readback_buf=new_rb_buf,
    )
    return next_st_base.replace(wiring_state=new_ws), step_out


# ----------------------------------------------------------------------
# Readback-Aware Pure Observation (zero effect on physical state)
# ----------------------------------------------------------------------
@torch.no_grad()
def compute_wired_readback_same_dim(
    batch: ProcessBatch,
    *,
    permuted: bool = False,
) -> torch.Tensor:
    """Return `(B, nmv)` bool mask indicating channels whose wired readback shares the same physical
    dimension as the actuator/command target (`mv_pos`) for execution-deviation calculation.

    Returns `False` for inactive channels, `readback_source == 'none'`, `role == 'unknown'`, and
    `role == 'outer_pi_sp'` with `readback_source == 'sp_readback'`.
    """
    dev = batch.device
    mvm_b = batch.c["mvm"].to(dev) > 0
    w: Optional[CompiledWiring] = batch.wiring_spec
    if w is None:
        same_dim = mvm_b.clone()
    else:
        role = w.role_id.to(dev)
        rb_src = w.readback_source_id.to(dev)
        is_none = rb_src == READBACK_NONE
        is_unknown = role == ROLE_UNKNOWN
        is_outer_sp_rb = (role == ROLE_OUTER_PI_SP) & (rb_src == READBACK_SP_READBACK)
        same_dim = mvm_b & (~is_none) & (~is_unknown) & (~is_outer_sp_rb)
    if permuted and batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev, dtype=torch.long)
        same_dim = same_dim.index_select(-1, mp) if mp.ndim == 1 else torch.gather(same_dim, -1, mp)
    return same_dim


@torch.no_grad()
def compute_wired_write_point_readback_same_dim(
    batch: ProcessBatch,
    *,
    permuted: bool = False,
) -> torch.Tensor:
    """Return `(B, nmv)` bool mask indicating channels whose wired readback shares the same physical
    dimension as the upper-layer write point (`mv_write_point_pos`) (#789).

    Strictly distinct from `compute_wired_readback_same_dim(...)` (which compares readback against
    lower-layer actuator `mv_pos`):
      - `direct_actuator` / `built_in_sp`: `True` for any active channel with `readback_source != 'none'`.
      - `outer_pi_sp`: `True` ONLY when `readback_source == 'sp_readback'` (lower-layer `actuator_pos`
        and `pid_output` belong to the inner drive loop, NOT the upper-layer SP).
      - `unknown` / `none` / inactive: `False`.
    """
    dev = batch.device
    mvm_b = batch.c["mvm"].to(dev) > 0
    w: Optional[CompiledWiring] = batch.wiring_spec
    if w is None:
        wp_same_dim = mvm_b.clone()
    else:
        role = w.role_id.to(dev)
        rb_src = w.readback_source_id.to(dev)
        is_none = rb_src == READBACK_NONE
        is_unknown = role == ROLE_UNKNOWN
        is_outer = role == ROLE_OUTER_PI_SP
        wp_same_dim = mvm_b & (~is_none) & (~is_unknown) & ((~is_outer) | (rb_src == READBACK_SP_READBACK))
    if permuted and batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev, dtype=torch.long)
        wp_same_dim = wp_same_dim.index_select(-1, mp) if mp.ndim == 1 else torch.gather(wp_same_dim, -1, mp)
    return wp_same_dim


@torch.no_grad()
def compute_wired_readback_pair(
    batch: ProcessBatch,
    state: SimState,
    *,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return canonical `(curr_val, curr_valid, prev_val, prev_valid)` `(B, nmv)` purely from `(batch, state)`.

    Readback masking (`readback_mask` / `mask_readback`) ONLY modifies returned observations and
    NEVER alters `state`. Guarantees `curr_val[k] == prev_val[k+1]` bit-for-bit across ticks.
    """
    dev = state.u.device
    dt = state.u.dtype
    n, nmv = batch.n, batch.nmv
    mvm_b = batch.c["mvm"].to(dev) > 0

    w: Optional[CompiledWiring] = batch.wiring_spec
    ws: Optional[WiringSimState] = state.wiring_state
    if w is None or ws is None:
        curr_val = state.xv.clone()
        prev_val = (state.prev_xv if state.prev_xv is not None else state.xv).clone()
        curr_valid = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
        prev_valid = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    else:
        curr_val = ws.curr_readback_val.to(dev, dt)
        curr_valid = ws.curr_readback_known.to(dev, dtype=torch.bool) & mvm_b
        prev_val = ws.prev_readback_val.to(dev, dt)
        prev_valid = ws.prev_readback_known.to(dev, dtype=torch.bool) & mvm_b

    if mask_readback:
        curr_valid = torch.zeros_like(curr_valid)
        prev_valid = torch.zeros_like(prev_valid)
        curr_val = state.u.clone()
        prev_val = state.prev_u.clone()
    elif readback_mask is not None:
        rm = torch.as_tensor(readback_mask, dtype=torch.bool, device=dev)
        if rm.ndim == 0:
            rm = rm.expand(n, nmv)
        elif rm.ndim == 1:
            rm = rm[None, :].expand(n, nmv) if rm.shape[0] == nmv else rm[:, None].expand(n, nmv)
        curr_valid = curr_valid & (~rm)
        prev_valid = prev_valid & (~rm)
        curr_val = torch.where(rm, state.u, curr_val)
        prev_val = torch.where(rm, state.prev_u, prev_val)

    return curr_val, curr_valid, prev_val, prev_valid


@torch.no_grad()
def compute_wired_readback_age_pair(
    batch: ProcessBatch,
    state: SimState,
    *,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return canonical `(curr_age_ticks, prev_age_ticks)` `(B, nmv)` int64 purely from `(batch, state)`."""
    dev = state.u.device
    n, nmv = batch.n, batch.nmv
    mvm_b = batch.c["mvm"].to(dev) > 0
    ws: Optional[WiringSimState] = state.wiring_state
    if ws is None or ws.readback_buf is None:
        z = torch.zeros((n, nmv), dtype=torch.long, device=dev)
        return z, z
    curr_age = torch.where(ws.curr_readback_known.to(dev) & mvm_b, ws.readback_buf.curr_age.to(dev), 0)
    prev_age = torch.where(ws.prev_readback_known.to(dev) & mvm_b, ws.readback_buf.prev_age.to(dev), 0)
    if mask_readback:
        z = torch.zeros_like(curr_age)
        return z, z
    if readback_mask is not None:
        rm = torch.as_tensor(readback_mask, dtype=torch.bool, device=dev)
        if rm.ndim == 0:
            rm = rm.expand(n, nmv)
        elif rm.ndim == 1:
            rm = rm[None, :].expand(n, nmv) if rm.shape[0] == nmv else rm[:, None].expand(n, nmv)
        curr_age = torch.where(rm, 0, curr_age)
        prev_age = torch.where(rm, 0, prev_age)
    return curr_age, prev_age


@torch.no_grad()
def compute_wired_readback(
    batch: ProcessBatch,
    state: SimState,
    *,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute canonical `(readback_value, readback_valid)` `(B, nmv)` purely from `(batch, state)`.

    Readback masking (`readback_mask` / `mask_readback`) ONLY modifies returned observations and
    NEVER alters `state`.
    """
    curr_val, curr_valid, _, _ = compute_wired_readback_pair(
        batch, state, readback_mask=readback_mask, mask_readback=mask_readback
    )
    return curr_val, curr_valid


@torch.no_grad()
def compute_wired_public_obs_fields(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    units: Literal["normalized", "physical"] = "normalized",
    apply_phys_map: bool = True,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
    dtype: Optional[torch.dtype] = None,
    _u_lo_pub: Optional[torch.Tensor] = None,
    _u_hi_pub: Optional[torch.Tensor] = None,
    _rb_pair: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Compute strictly pre-step causal public write-point fields for wired `observe(...)` (zero future leakage).

    Returns tensors in public permuted MV order (respecting `batch.mv_perm` and `units`):
      - `mv_write_auth`                 : 1.0 where active & remote_auth & ~local_manual
      - `mv_write_window_open`          : 1.0 where active & ((k % period_ticks) == 0)
      - `mv_ach_same_dim`               : 1.0 where lower-layer readback (`mv_achieved`/`mv_actual`) shares physical dimension with lower-layer drive (`mv_pos`); 0.0 for `none`, `unknown`, or `outer_pi_sp` + `sp_readback`
      - `mv_confirmed`                  : 1.0 where latest current-epoch transport ack is healthy (0.0 after current-epoch rejection/expiry until re-grant/adoption; unaffected by stale-epoch `SETTLE_REJECTED_EPOCH` #794)
      - `mv_sp_readback`                : upper-layer SP confirmation readback (phys_map-compatible with `mv_achieved`)
      - `mv_sp_readback_known`          : 1.0 where SP confirmation readback is active & unmasked
      - `mv_prev_sp_readback`           : previous tick's SP confirmation readback (bit-exact continuity)
      - `mv_prev_sp_readback_known`     : 1.0 where previous tick's SP confirmation readback is known (0 at k=0)
      - `mv_write_point_pos`            : current write-point coordinate in exact write-point units (`physical`) or write-point box (`normalized`)
      - `mv_write_point_prev_pos`       : previous tick's write-point coordinate (bit-exact continuity)
      - `mv_write_point_lo`             : upper-layer write-point lower bound (exact match to `step_wired` #798)
      - `mv_write_point_hi`             : upper-layer write-point upper bound (exact match to `step_wired` #798)
      - `mv_write_point_slew`           : per-request reachable write-point step cap `min(wp_slew_nom, wp_hi - wp_lo)` relative to the request's issue base (under non-tightening dynamic bounds with `ordered_pipelined` + `no_send` and `delay_ticks >= 1`, consecutive settlements differ by at most `min(2 * mv_write_point_slew, wp_hi - wp_lo)`; under dynamic limit tightening between issue and settlement, adoption re-clamping onto current `[mv_write_point_lo, mv_write_point_hi]` marks `WiringSimState.last_settled_clipped` and may exceed `2 * mv_write_point_slew` while lower-layer commanded `mv_pos` — distinct from physical feedback `mv_achieved` when `mv_ach_known == 1` — obeys effective slew `<= mv_slew_nom` on every tick and `<= mv_slew = min(mv_slew_nom, mv_hi - mv_lo)` whenever `mv_pos[t]` starts inside `[mv_lo, mv_hi]` #797, #839, #850)
      - `mv_write_point_slew_nom`       : per-request nominal action=1.0 write-point step `slew * write_scale`
      - `mv_write_point_achieved`       : achieved readback in exact write-point coordinates iff the channel's readback shares the write point's own dimension (`direct_actuator`/`built_in_sp` with non-`none` readback, or `outer_pi_sp` with `sp_readback`); otherwise falls back to `mv_write_point_pos` so lower-layer valve/PID feedback is never affinely rescaled as an SP (#789)
      - `mv_write_point_prev_achieved`  : previous tick's achieved readback in exact write-point coordinates (matching write-point same-dim semantics #789; when `~prev_rb_valid_eff & curr_rb_valid & wp_ach_same_dim_b`, e.g. at `k = 0`, falls back to current readback so misaligned cold starts report zero spurious write-point achieved delta #868)
      - `mv_write_point_sp_readback`    : upper-layer SP confirmation readback in exact write-point engineering coordinates
    """
    w: Optional[CompiledWiring] = batch.wiring_spec
    ws: Optional[WiringSimState] = state.wiring_state
    if w is None or ws is None:
        return {}

    dev = state.u.device
    out_dt = dtype if dtype is not None else state.u.dtype
    work_dt = out_dt
    mvm_raw = batch.c["mvm"]
    mvm = mvm_raw if (mvm_raw.device == dev and mvm_raw.dtype == out_dt) else mvm_raw.to(device=dev, dtype=out_dt)
    mvm_b = mvm > 0.5
    role_id = w.role_id if w.role_id.device == dev else w.role_id.to(dev)
    rb_src_id = w.readback_source_id if w.readback_source_id.device == dev else w.readback_source_id.to(dev)
    period_t = (w.period_ticks if w.period_ticks.device == dev else w.period_ticks.to(dev)).clamp_min(1)
    is_outer = (role_id == ROLE_OUTER_PI_SP) & mvm_b
    is_sp_role = ((role_id == ROLE_OUTER_PI_SP) | (role_id == ROLE_BUILT_IN_SP)) & mvm_b

    # 1. Pre-step write authorization, write-period window, same-dim readback mask, and unified
    #    request-state / decision-clock views (View 1: `mv_confirmed`, View 2: `mv_issue_eligible`).
    auth_ok_b = mvm_b & ws.remote_auth.to(dev) & (~ws.local_manual.to(dev))
    win_ok_b = mvm_b & ((int(k) % period_t) == 0)
    write_auth = auth_ok_b.to(out_dt)
    write_window_open = win_ok_b.to(out_dt)
    ach_same_dim_b = mvm_b & (rb_src_id != READBACK_NONE) & (role_id != ROLE_UNKNOWN) & (~(is_outer & (rb_src_id == READBACK_SP_READBACK)))
    ach_same_dim = ach_same_dim_b.to(out_dt)
    wp_ach_same_dim_b = (
        mvm_b
        & (rb_src_id != READBACK_NONE)
        & (role_id != ROLE_UNKNOWN)
        & ((~is_outer) | (rb_src_id == READBACK_SP_READBACK))
    )

    eff_ack_to = _effective_ack_timeout_ticks(w, dev)
    pending_cnt, _, pending_to_b = _compute_pending_stats(
        ws.in_flight,
        auth_epoch=ws.auth_epoch,
        active_write_tag_id=ws.active_write_tag_id,
        eff_ack_timeout_ticks=eff_ack_to,
        k=int(k),
        last_settled_timed_out=ws.last_settled_timed_out,
        need_oldest=False,
    )
    ifp_id = w.in_flight_policy_id if w.in_flight_policy_id.device == dev else w.in_flight_policy_id.to(dev)
    is_unconfirmed = (ifp_id == IN_FLIGHT_UNCONFIRMED) & mvm_b
    is_single_in_flight = (ifp_id == IN_FLIGHT_SINGLE) & mvm_b
    single_in_flight_blocked = is_single_in_flight & (pending_cnt > 0)
    last_ack_ok_b = ws.last_ack_ok if (ws.last_ack_ok.device == dev and ws.last_ack_ok.dtype == torch.bool) else ws.last_ack_ok.to(dev, dtype=torch.bool)

    # View 1 (`mv_confirmed` — network history input):
    #   1.0 iff active & NOT unconfirmed & last_ack_ok & NOT pending_timed_out & auth_ok.
    mv_confirmed_b = mvm_b & (~is_unconfirmed) & last_ack_ok_b & (~pending_to_b) & auth_ok_b
    mv_confirmed = mv_confirmed_b.to(out_dt)

    # View 2 (`mv_issue_eligible` — execution-layer dispatch gate):
    #   1.0 iff active & auth_ok & write_window_open & last_ack_ok & NOT pending_timed_out
    #       & NOT single_in_flight_blocked & NOT unconfirmed.
    mv_issue_eligible_b = (
        mv_confirmed_b
        & win_ok_b
        & (~single_in_flight_blocked)
    )
    mv_issue_eligible = mv_issue_eligible_b.to(out_dt)
    mv_pending_count = pending_cnt.to(out_dt) * mvm
    mv_pending_timed_out = (pending_to_b & mvm_b).to(out_dt)

    # 2. Dedicated cross-tick continuous SP confirmation readback
    if _rb_pair is not None:
        curr_rb_val, curr_rb_valid, prev_rb_val, prev_rb_valid = _rb_pair
    else:
        curr_rb_val, curr_rb_valid, prev_rb_val, prev_rb_valid = compute_wired_readback_pair(
            batch, state, readback_mask=readback_mask, mask_readback=mask_readback
        )
    has_sp_rb_cfg = is_sp_role & (rb_src_id == READBACK_SP_READBACK)
    sp_curr_known_b = has_sp_rb_cfg & curr_rb_valid
    sp_prev_known_b = (has_sp_rb_cfg & prev_rb_valid) if int(k) > 0 else torch.zeros_like(sp_curr_known_b)

    sp_curr_val = curr_rb_val if (curr_rb_val.device == dev and curr_rb_val.dtype == out_dt) else curr_rb_val.to(dev, out_dt)
    sp_prev_val = prev_rb_val if (prev_rb_val.device == dev and prev_rb_val.dtype == out_dt) else prev_rb_val.to(dev, out_dt)
    if units == "physical":
        pm = batch.meta.get("phys_map") if apply_phys_map else None
        if pm is not None:
            mv_off = pm["mv_offset"].to(device=dev, dtype=out_dt)
            mv_sc = pm["mv_scale"].to(device=dev, dtype=out_dt)
            if batch.ncv > 0:
                cv_off = pm["cv_offset"].to(device=dev, dtype=out_dt)
                cv_sc = pm["cv_scale"].to(device=dev, dtype=out_dt)
                pv_idx = w.inner_pv_idx.to(dev)
                pv_valid = is_outer & (pv_idx >= 0)
                pv_safe = pv_idx.clamp(0, batch.ncv - 1)
                pv_off_mv = torch.gather(cv_off, 1, pv_safe)
                pv_sc_mv = torch.gather(cv_sc, 1, pv_safe)
                sp_off = torch.where(pv_valid, pv_off_mv, mv_off)
                sp_sc = torch.where(pv_valid, pv_sc_mv, mv_sc)
            else:
                sp_off, sp_sc = mv_off, mv_sc
            sp_curr_val = sp_off + sp_curr_val * sp_sc
            sp_prev_val = sp_off + sp_prev_val * sp_sc

    # 3. Single-source write-point coordinates, bounds, slew, and achieved/SP readback in write-point units!
    # Run in `work_dt == out_dt` (FP32 on FP32 batches, FP64 on FP64 batches) so GPU rollouts execute
    # ZERO 1:64-rate FP64 kernels per tick while preserving exact physical units & matching `build_obs` precision.
    geom = compute_write_point_geometry(batch, k=k, dtype=work_dt, _u_lo_pub=_u_lo_pub, _u_hi_pub=_u_hi_pub)
    w_off = w.write_offset if (w.write_offset.device == dev and w.write_offset.dtype == work_dt) else w.write_offset.to(device=dev, dtype=work_dt)
    w_sc = w.write_scale if (w.write_scale.device == dev and w.write_scale.dtype == work_dt) else w.write_scale.to(device=dev, dtype=work_dt)

    eff_sp_w = ws.effective_sp if (ws.effective_sp.device == dev and ws.effective_sp.dtype == work_dt) else ws.effective_sp.to(dev, work_dt)
    drv_cmd_w = ws.drive_cmd if (ws.drive_cmd.device == dev and ws.drive_cmd.dtype == work_dt) else ws.drive_cmd.to(dev, work_dt)
    peff_sp_w = ws.prev_effective_sp if (ws.prev_effective_sp.device == dev and ws.prev_effective_sp.dtype == work_dt) else ws.prev_effective_sp.to(dev, work_dt)
    pdrv_cmd_w = ws.prev_drive_cmd if (ws.prev_drive_cmd.device == dev and ws.prev_drive_cmd.dtype == work_dt) else ws.prev_drive_cmd.to(dev, work_dt)
    wp_pos_norm = torch.where(is_outer, eff_sp_w, drv_cmd_w)
    wp_prev_pos_norm = torch.where(is_outer, peff_sp_w, pdrv_cmd_w)
    curr_rb_w = curr_rb_val if (curr_rb_val.device == dev and curr_rb_val.dtype == work_dt) else curr_rb_val.to(dev, work_dt)
    prev_rb_w = prev_rb_val if (prev_rb_val.device == dev and prev_rb_val.dtype == work_dt) else prev_rb_val.to(dev, work_dt)
    prev_rb_valid_eff = prev_rb_valid if int(k) > 0 else torch.zeros_like(prev_rb_valid)
    wp_ach_norm = torch.where(curr_rb_valid & wp_ach_same_dim_b, curr_rb_w, wp_pos_norm)
    wp_prev_ach_norm = torch.where(
        prev_rb_valid_eff & wp_ach_same_dim_b,
        prev_rb_w,
        torch.where(curr_rb_valid & wp_ach_same_dim_b, curr_rb_w, wp_prev_pos_norm),
    )

    if units == "normalized":
        wp_lo_n = geom["wp_lo_norm"]
        wp_hi_n = geom["wp_hi_norm"]
        wp_slew_nom_n = geom["wp_slew_nom_norm"]
        wp_width_n = (wp_hi_n - wp_lo_n).clamp_min(0.0)
        wp_floor_n = (wp_slew_nom_n / 64.0).clamp_min(1e-9)
        wp_span_n = torch.where(wp_width_n >= wp_floor_n, wp_width_n, wp_floor_n)
        wp_radius_n = wp_width_n / wp_span_n
        wp_eff_slew_n = torch.minimum(wp_slew_nom_n, wp_width_n)

        wp5_raw = 2.0 * (torch.stack((wp_pos_norm, wp_prev_pos_norm, wp_ach_norm, wp_prev_ach_norm, curr_rb_w), dim=0) - wp_lo_n) / wp_span_n - wp_radius_n
        wp_pos_out, wp_prev_pos_out, wp_ach_out, wp_prev_ach_out = (wp5_raw[:4] * mvm).unbind(0)
        wp_sp_rb_val = wp5_raw[4]
        wp_hi_out = wp_radius_n * mvm
        wp_lo_out = -wp_hi_out
        wp_slew_out, wp_slew_nom_out = ((2.0 * torch.stack((wp_eff_slew_n, wp_slew_nom_n), dim=0) / wp_span_n) * mvm).unbind(0)
    else:
        wp5_eng = w_off + torch.stack((wp_pos_norm, wp_prev_pos_norm, wp_ach_norm, wp_prev_ach_norm, curr_rb_w), dim=0) * w_sc
        wp_pos_out, wp_prev_pos_out, wp_ach_out, wp_prev_ach_out = (wp5_eng[:4] * mvm).unbind(0)
        wp_sp_rb_val = wp5_eng[4]
        wp_lo_out, wp_hi_out, wp_slew_out, wp_slew_nom_out = (
            torch.stack((geom["wp_lo_eng"], geom["wp_hi_eng"], geom["wp_slew_eng"], geom["wp_slew_nom_eng"]), dim=0) * mvm
        ).unbind(0)

    sp_curr_out = torch.where(sp_curr_known_b, sp_curr_val, 0.0) * mvm
    sp_prev_out = torch.where(sp_prev_known_b, sp_prev_val, 0.0) * mvm
    wp_sp_rb_out = torch.where(sp_curr_known_b, wp_sp_rb_val, 0.0) * mvm
    sp_curr_known = sp_curr_known_b.to(out_dt) * mvm
    sp_prev_known = sp_prev_known_b.to(out_dt) * mvm
    wp_prior_known = w.write_point_prior_known.to(device=dev, dtype=out_dt) * mvm

    vals_tuple = (
        write_auth,
        write_window_open,
        ach_same_dim,
        mv_confirmed,
        mv_issue_eligible,
        mv_pending_count,
        mv_pending_timed_out,
        sp_curr_out,
        sp_curr_known,
        sp_prev_out,
        sp_prev_known,
        wp_pos_out,
        wp_prev_pos_out,
        wp_lo_out,
        wp_hi_out,
        wp_slew_out,
        wp_slew_nom_out,
        wp_ach_out,
        wp_prev_ach_out,
        wp_sp_rb_out,
        wp_prior_known,
    )
    if batch.mv_perm is not None:
        mp = batch.mv_perm if (batch.mv_perm.device == dev and batch.mv_perm.dtype == torch.long) else batch.mv_perm.to(device=dev, dtype=torch.long)
        stacked = torch.stack(vals_tuple, dim=-2)
        if mp.ndim == 1:
            gathered = stacked.index_select(-1, mp)
        else:
            mp_e = mp.unsqueeze(-2).expand(*stacked.shape[:-1], mp.shape[-1])
            gathered = torch.gather(stacked, -1, mp_e)
        vals_tuple = gathered.unbind(dim=-2)

    return dict(zip(_WIRED_OBS_FIELD_NAMES, vals_tuple))


_WIRED_OBS_FIELD_NAMES: tuple[str, ...] = (
    "mv_write_auth",
    "mv_write_window_open",
    "mv_ach_same_dim",
    "mv_confirmed",
    "mv_issue_eligible",
    "mv_pending_count",
    "mv_pending_timed_out",
    "mv_sp_readback",
    "mv_sp_readback_known",
    "mv_prev_sp_readback",
    "mv_prev_sp_readback_known",
    "mv_write_point_pos",
    "mv_write_point_prev_pos",
    "mv_write_point_lo",
    "mv_write_point_hi",
    "mv_write_point_slew",
    "mv_write_point_slew_nom",
    "mv_write_point_achieved",
    "mv_write_point_prev_achieved",
    "mv_write_point_sp_readback",
    "mv_write_point_prior_known",
)


@torch.no_grad()
def policy_visible_wiring_role_id(
    batch: ProcessBatch,
    *,
    device: Union[str, torch.device, None] = None,
) -> torch.Tensor:
    """Return `(B, nmv)` int64 policy-visible wiring role IDs in **public MV slot order**.

    Applies `batch.wiring_spec.policy_visible_role_id()` (masking every channel with
    `expose_role_to_policy == False` to `ROLE_UNKNOWN`) and permutes along the last axis by
    `batch.mv_perm` identically to `observe(...)` / `compute_wired_public_obs_fields(...)`.
    When `batch.wiring_spec is None`, returns a tensor filled with `ROLE_UNKNOWN`.
    Always returns a fresh detached tensor (never exposes raw `wiring_spec` or aliases internal buffers).
    """
    dev = torch.device(device) if device is not None else batch.device
    w: Optional[CompiledWiring] = batch.wiring_spec
    if w is not None:
        role_vis = w.policy_visible_role_id().to(device=dev, dtype=torch.long).clone()
    else:
        role_vis = torch.full((batch.n, batch.nmv), ROLE_UNKNOWN, dtype=torch.long, device=dev)

    if batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev, dtype=torch.long)
        role_vis = role_vis.index_select(-1, mp) if mp.ndim == 1 else torch.gather(role_vis, -1, mp)
    return role_vis


@torch.no_grad()
def policy_visible_wp_dir_disclosure(
    batch: ProcessBatch,
    gain_sign_pub: torch.Tensor,
    *,
    unpaired: bool = False,
    permuted: bool = False,
    device: Union[str, torch.device, None] = None,
    dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly leak-free `(mv_wp_dir_known, mv_wp_dir_provenance)` tensors `(B, nmv)`.

    Pure-tensor (zero host sync). Guarantees:
      - `mv_wp_dir_known` is `1.0` iff active (`mvm > 0.5`), not `unpaired`, write-point prior known,
        and `abs(gain_sign_pub) > 0.5` (0.0 on uncertified `outer_pi_sp`, `unknown`, `gain_reversal`,
        undisclosed channels, inactive slots, or `unpaired=True`).
      - `mv_wp_dir_provenance` uses `PRIOR_PROV_*` (`int64`) and strictly masks hidden roles
        (`expose_role_to_policy == False`) to `PRIOR_PROV_CERTIFIED_ROLE_HIDDEN` (when known) or
        `PRIOR_PROV_UNKNOWN` (when unknown) — NEVER leaking hidden wiring roles!
    """
    dev = torch.device(device) if device is not None else gain_sign_pub.device
    out_dt = dtype if dtype is not None else gain_sign_pub.dtype
    mvm_b = batch.c["mvm"].to(dev) > 0.5
    gs_nz = gain_sign_pub.to(dev).abs() > 0.5
    w: Optional[CompiledWiring] = batch.wiring_spec

    if unpaired:
        known_b = torch.zeros_like(mvm_b)
        prov = torch.full(mvm_b.shape, PRIOR_PROV_UNKNOWN, dtype=torch.long, device=dev)
    elif w is None:
        known_b = mvm_b & gs_nz
        prov = torch.where(known_b, PRIOR_PROV_BARE_ACTUATOR, PRIOR_PROV_UNKNOWN)
    else:
        wp_k_cfg = w.write_point_prior_known.to(dev)
        exp_role = w.expose_role_to_policy.to(dev)
        r_id = w.role_id.to(dev)
        raw_prov = w.prior_provenance_id.to(dev)
        known_b = mvm_b & wp_k_cfg & gs_nz
        prov_when_known = torch.where(exp_role, raw_prov, PRIOR_PROV_CERTIFIED_ROLE_HIDDEN)
        is_opi_unver_vis = mvm_b & (~wp_k_cfg) & (r_id == ROLE_OUTER_PI_SP) & exp_role
        prov_when_unknown = torch.where(is_opi_unver_vis, PRIOR_PROV_OUTER_PI_UNVERIFIED, PRIOR_PROV_UNKNOWN)
        prov = torch.where(known_b, prov_when_known, prov_when_unknown)

    known_f = known_b.to(dtype=out_dt)
    if permuted and batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev, dtype=torch.long)
        known_f = known_f.index_select(-1, mp) if mp.ndim == 1 else torch.gather(known_f, -1, mp)
        prov = prov.index_select(-1, mp) if mp.ndim == 1 else torch.gather(prov, -1, mp)
    return known_f, prov


@torch.no_grad()
def observe_wired(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
    include_cv_limit_semantics: bool = False,
) -> dict[str, Any]:
    """Construct standard `Obs` plus read-only wiring telemetry (respecting `expose_role_to_policy` & readback mask)."""
    from hflash.core.step import observe

    base_obs = observe(
        batch,
        state,
        k,
        units=units,
        unpaired=unpaired,
        readback_mask=readback_mask,
        mask_readback=mask_readback,
        include_cv_limit_semantics=include_cv_limit_semantics,
    )
    out: dict[str, Any] = dict(base_obs)
    w: Optional[CompiledWiring] = batch.wiring_spec
    ws: Optional[WiringSimState] = state.wiring_state
    if w is None or ws is None:
        return out

    rb_val, rb_valid = compute_wired_readback(
        batch, state, readback_mask=readback_mask, mask_readback=mask_readback
    )
    rb_val_masked = torch.where(rb_valid, rb_val, torch.zeros_like(rb_val))

    role_vis = policy_visible_wiring_role_id(batch, device=state.u.device)
    remote_auth = ws.remote_auth.clone()
    local_manual = ws.local_manual.clone()
    auth_epoch = ws.auth_epoch.clone()
    adopted_cmd = ws.adopted_cmd.clone()
    adopted_mask = ws.adopted_mask.clone()

    if batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=state.u.device, dtype=torch.long)

        def _perm(t: torch.Tensor) -> torch.Tensor:
            return t.index_select(-1, mp) if mp.ndim == 1 else torch.gather(t, -1, mp)

        rb_val_masked = _perm(rb_val_masked)
        rb_valid = _perm(rb_valid)
        remote_auth = _perm(remote_auth)
        local_manual = _perm(local_manual)
        auth_epoch = _perm(auth_epoch)
        adopted_cmd = _perm(adopted_cmd)
        adopted_mask = _perm(adopted_mask)

    out["wiring_role_id"] = role_vis
    out["wiring_readback_value"] = rb_val_masked
    out["wiring_readback_valid"] = rb_valid
    out["wiring_remote_auth"] = remote_auth
    out["wiring_local_manual"] = local_manual
    out["wiring_auth_epoch"] = auth_epoch
    out["wiring_adopted_cmd"] = adopted_cmd
    out["wiring_adopted_mask"] = adopted_mask
    out["wiring_clock_tick"] = ws.clock_tick.clone()
    out["wiring_clock_s"] = ws.clock_s.clone()
    return out


__all__ = [
    "AUTH_EVENT_KINDS",
    "AUTH_EV_LOCAL_MANUAL",
    "AUTH_EV_REVOKE",
    "AuthScheduleSpec",
    "BUILTIN_REGULATOR_KINDS",
    "ChannelWiringSpec",
    "CompiledWiring",
    "DEVICE_CAPABILITIES",
    "DIMENSIONLESS_UNIT",
    "DenseWiringHistory",
    "DeviceCapability",
    "FALLBACK_FIELD_LOCAL_MANUAL",
    "FALLBACK_INNER_AUTO",
    "FALLBACK_NAMES",
    "FALLBACK_TO_ID",
    "INNER_LOOP_IMPLS",
    "IN_FLIGHT_ORDERED_PIPELINED",
    "IN_FLIGHT_POLICY_NAMES",
    "IN_FLIGHT_POLICY_TO_ID",
    "IN_FLIGHT_SINGLE",
    "IN_FLIGHT_UNCONFIRMED",
    "InFlightPolicy",
    "InFlightQueue",
    "InnerLoopImpl",
    "POINT_TABLE_SCHEMA_VERSION",
    "PRIOR_PROVENANCE_NAMES",
    "PRIOR_PROVENANCE_TO_ID",
    "PRIOR_PROV_BARE_ACTUATOR",
    "PRIOR_PROV_CERTIFIED_ROLE_HIDDEN",
    "PRIOR_PROV_OUTER_PI_CERTIFIED",
    "PRIOR_PROV_OUTER_PI_UNVERIFIED",
    "PRIOR_PROV_PLANT_NATIVE_SP",
    "PRIOR_PROV_UNKNOWN",
    "PointEntry",
    "PointTable",
    "PortCapability",
    "PriorProvenance",
    "PublicWritePointDescriptor",
    "READBACK_ACTUATOR_POS",
    "READBACK_DELAYED",
    "READBACK_MODE_DELAYED",
    "READBACK_MODE_NAMES",
    "READBACK_MODE_NONE",
    "READBACK_MODE_NORMAL",
    "READBACK_MODE_STALE",
    "READBACK_MODE_TO_ID",
    "READBACK_NAMES",
    "READBACK_NONE",
    "READBACK_NORMAL",
    "READBACK_PID_OUTPUT",
    "READBACK_SP_READBACK",
    "READBACK_STALE",
    "READBACK_TO_ID",
    "ROLE_BUILT_IN_SP",
    "ROLE_DIRECT_ACTUATOR",
    "ROLE_NAMES",
    "ROLE_OUTER_PI_SP",
    "ROLE_TO_ID",
    "ROLE_UNKNOWN",
    "ReadbackBuffer",
    "ReadbackMode",
    "ReadbackSpec",
    "RequestLedger",
    "SETTLE_ADOPTED",
    "SETTLE_EXPIRED",
    "SETTLE_NONE",
    "SETTLE_REJECTED_AUTH",
    "SETTLE_REJECTED_EPOCH",
    "SETTLE_REJECTED_GROUP",
    "SETTLE_REJECTED_NONFINITE",
    "SETTLE_STATUS_NAMES",
    "WP_CERTIFICATION_MODES",
    "WiringSimState",
    "WritePointCertificationMode",
    "WritePointHistory",
    "WritePointPrior",
    "ZERO_DELTA_HOLD_LAST_SENT",
    "ZERO_DELTA_NAMES",
    "ZERO_DELTA_NO_SEND",
    "ZERO_DELTA_RESEND_EFFECTIVE",
    "ZERO_DELTA_TO_ID",
    "ZeroDeltaPolicy",
    "build_non_self_cascade_wiring",
    "certify_channel_write_point_prior",
    "certify_write_point_prior",
    "compile_wiring_recipe",
    "compute_wired_public_obs_fields",
    "compute_wired_readback",
    "compute_wired_readback_age_pair",
    "compute_wired_readback_pair",
    "compute_wired_readback_same_dim",
    "compute_wired_write_point_readback_same_dim",
    "compute_write_point_geometry",
    "concat_compiled_wirings",
    "concat_sim_states",
    "concat_wired_batches",
    "concat_wiring_states",
    "derive_write_point_prior",
    "init_wiring_state",
    "inspect_batch_port_capabilities",
    "inspect_batch_write_point_priors",
    "inspect_plant_port_capabilities",
    "observe_wired",
    "policy_visible_wiring_role_id",
    "policy_visible_wp_dir_disclosure",
    "set_local_manual",
    "set_remote_auth",
    "stable_group_id",
    "stable_tag_id",
    "step_wired",
    "switch_channel_write_point",
]
