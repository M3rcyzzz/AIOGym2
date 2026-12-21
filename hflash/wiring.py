"""Compiled per-channel wiring, inner-loop PI execution, auth epochs, and capability introspection for hflash (#558).

Pure control physics only: zero `aio` imports, zero pricing or work-order concepts.
All physical plant integration delegates directly to `hflash.core.step` / `step_linear`
(zero duplicated ODE or linear stepping code).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, fields
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.types import BIG, ProcessBatch, SimState, StepOut

WiringRole = Literal["direct_actuator", "built_in_sp", "outer_pi_sp", "unknown"]
ReadbackSource = Literal["actuator_pos", "sp_readback", "pid_output", "none"]
RemoteLossFallback = Literal["inner_auto", "field_local_manual"]
BuiltinRegulatorKind = Literal["none", "explicit_inner_pi"]

ROLE_DIRECT_ACTUATOR: int = 0
ROLE_BUILT_IN_SP: int = 1
ROLE_OUTER_PI_SP: int = 2
ROLE_UNKNOWN: int = 3

ROLE_NAMES: tuple[str, ...] = ("direct_actuator", "built_in_sp", "outer_pi_sp", "unknown")
ROLE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ROLE_NAMES)}

READBACK_ACTUATOR_POS: int = 0
READBACK_SP_READBACK: int = 1
READBACK_PID_OUTPUT: int = 2
READBACK_NONE: int = 3

READBACK_NAMES: tuple[str, ...] = ("actuator_pos", "sp_readback", "pid_output", "none")
READBACK_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(READBACK_NAMES)}

FALLBACK_INNER_AUTO: int = 0
FALLBACK_FIELD_LOCAL_MANUAL: int = 1

FALLBACK_NAMES: tuple[str, ...] = ("inner_auto", "field_local_manual")
FALLBACK_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(FALLBACK_NAMES)}

BUILTIN_REGULATOR_KINDS: tuple[str, ...] = ("none", "explicit_inner_pi")


def _move_tensor(v: Any, device: Optional[torch.device], dtype: Optional[torch.dtype]) -> Any:
    if not isinstance(v, torch.Tensor):
        return v
    if dtype is not None and v.is_floating_point():
        return v.to(device=device if device is not None else v.device, dtype=dtype)
    if device is not None:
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

    # Map each `(unit_idx, mv_idx)` to built-in regulator detection from attached MechGroups
    mech_builtin: dict[tuple[int, int], BuiltinRegulatorKind] = {}
    plant_cache: dict[int, dict[int, BuiltinRegulatorKind]] = {}
    for g in batch.mech_groups:
        idx_list = g.idx.detach().cpu().tolist()
        chan_list = g.chan.detach().cpu().tolist()
        pid_list = g.m.pid.detach().cpu().tolist() if hasattr(g.m, "pid") else [0] * len(idx_list)
        for loc_i, unit_i in enumerate(idx_list):
            p_obj = g.m.plants[int(pid_list[loc_i])]
            p_key = id(p_obj)
            if p_key not in plant_cache:
                plant_cache[p_key] = _detect_plant_builtin_regulators(p_obj)
            p_det = plant_cache[p_key]
            if not p_det:
                continue
            row_chan = chan_list[loc_i]
            for w_idx, kind in p_det.items():
                if w_idx < len(row_chan):
                    ch_slot = int(row_chan[w_idx])
                    if 0 <= ch_slot < nmv:
                        mech_builtin[(int(unit_i), ch_slot)] = kind

    unit_mv_names = batch.meta.get("unit_mv_names")
    unit_mv_units = batch.meta.get("unit_mv_units")
    unit_plant_names = batch.meta.get("unit_plant_names") or batch.meta.get("plant_names")
    unit_dev_ids = batch.meta.get("unit_mv_device_ids")
    shared_mv_units = batch.meta.get("mv_units")
    meta_builtin = batch.meta.get("builtin_regulators")

    mvm_cpu = (batch.c["mvm"] > 0).detach().cpu()
    prc_cpu = ((batch.c["prc"] > 0) & (batch.c["rowm"] > 0)).detach().cpu()
    link_cpu = (batch.c["link"] > 0).detach().cpu() if "link" in batch.c else None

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
            punit = munits_u[j]
            if isinstance(unit_dev_ids, (list, tuple)) and len(unit_dev_ids) == n and len(unit_dev_ids[u]) == nmv:
                dev_id = str(unit_dev_ids[u][j])
            else:
                dev_id = f"{plant_tag}:mv{j}:{pname}"

            # Precedence: caller override > batch.meta['builtin_regulators'] > symbolic Plant introspection
            reg_kind: BuiltinRegulatorKind = "none"
            ov_call = _resolve_override_builtin(builtin_regulators, unit_idx=u, port_idx=j, port_name=pname)
            if ov_call is not None:
                reg_kind = ov_call
            else:
                ov_meta = _resolve_override_builtin(meta_builtin, unit_idx=u, port_idx=j, port_name=pname)
                if ov_meta is not None:
                    reg_kind = ov_meta
                elif (u, j) in mech_builtin:
                    reg_kind = mech_builtin[(u, j)]

            has_builtin = reg_kind != "none"
            is_act = bool(mvm_cpu[u, j].item())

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

    mv_idx: int
    physical_device_id: str
    write_tag: str
    write_unit: str
    role: WiringRole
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

    def __post_init__(self) -> None:
        if self.role not in ROLE_TO_ID:
            raise ValueError(f"Unsupported role={self.role!r}; expected one of {ROLE_NAMES}")
        if self.readback_source not in READBACK_TO_ID:
            raise ValueError(f"Unsupported readback_source={self.readback_source!r}; expected one of {READBACK_NAMES}")
        if self.fallback_on_remote_loss not in FALLBACK_TO_ID:
            raise ValueError(
                f"Unsupported fallback_on_remote_loss={self.fallback_on_remote_loss!r}; expected one of {FALLBACK_NAMES}"
            )
        if int(self.mv_idx) < 0:
            raise ValueError(f"mv_idx must be >= 0, got {self.mv_idx}")
        if not str(self.physical_device_id).strip():
            raise ValueError("physical_device_id must be a non-empty string")
        if not str(self.write_tag).strip():
            raise ValueError("write_tag must be a non-empty string")
        if int(self.period_ticks) < 1:
            raise ValueError(f"period_ticks must be >= 1, got {self.period_ticks}")
        if int(self.delay_ticks) < 0:
            raise ValueError(f"delay_ticks must be >= 0, got {self.delay_ticks}")
        if not math.isfinite(float(self.kp)):
            raise ValueError(f"kp must be finite, got {self.kp}")
        if not math.isfinite(float(self.ti)) or float(self.ti) <= 0.0:
            raise ValueError(f"ti must be finite and > 0, got {self.ti}")
        if not math.isfinite(float(self.write_offset)):
            raise ValueError(f"write_offset must be finite, got {self.write_offset}")
        if not math.isfinite(float(self.write_scale)) or float(self.write_scale) <= 0.0:
            raise ValueError(f"write_scale must be finite and > 0, got {self.write_scale}")
        if self.role == "outer_pi_sp":
            if self.inner_pv_idx is None or int(self.inner_pv_idx) < 0:
                raise ValueError(f"outer_pi_sp requires a non-negative integer inner_pv_idx, got {self.inner_pv_idx!r}")
        if self.sp_lo is not None and self.sp_hi is not None and float(self.sp_lo) > float(self.sp_hi):
            raise ValueError(f"sp_lo ({self.sp_lo}) must be <= sp_hi ({self.sp_hi})")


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
    # Per-unit metadata tuples of shape (B, nmv)
    physical_device_ids: tuple[tuple[str, ...], ...]
    write_tags: tuple[tuple[str, ...], ...]
    write_units: tuple[tuple[str, ...], ...]
    linked_group_names: tuple[tuple[Optional[str], ...], ...]
    channel_specs: tuple[tuple[ChannelWiringSpec, ...], ...]
    port_capabilities: tuple[tuple[PortCapability, ...], ...]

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
            torch.full_like(self.role_id, ROLE_UNKNOWN),
        )

    def clone(self) -> "CompiledWiring":
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = v.clone() if isinstance(v, torch.Tensor) else v
        return CompiledWiring(**kw)

    def to(self, device: Union[str, torch.device, None] = None, dtype: Optional[torch.dtype] = None) -> "CompiledWiring":
        dev = torch.device(device) if device is not None else None
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = _move_tensor(v, dev, dtype) if isinstance(v, torch.Tensor) else v
        return CompiledWiring(**kw)

    def pin_memory(self) -> "CompiledWiring":
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = _pin_tensor(v) if isinstance(v, torch.Tensor) else v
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
            if isinstance(v, torch.Tensor):
                kw[f.name] = v[idx_t].clone()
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
        v0 = getattr(w0, f.name)
        if isinstance(v0, torch.Tensor):
            cat_t = torch.cat([_move_tensor(getattr(w, f.name), dev, dt if v0.is_floating_point() else None) for w in wirings], dim=0)
            kw[f.name] = cat_t[ord_t].clone() if ord_t is not None else cat_t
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
) -> tuple[ChannelWiringSpec, ...]:
    seen_devs: dict[str, int] = {}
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
        if ch.role == "outer_pi_sp" and cap.has_builtin_regulator:
            raise ValueError(
                f"Cannot wrap a port that already has a built-in inner regulator: "
                f"unit={unit_idx}, mv_idx={mv_i}, port_name={cap.port_name!r}, "
                f"builtin_regulator_kind={cap.builtin_regulator_kind!r}"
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
                    physical_device_id=dev_id,
                    write_tag=f"{cap.port_name}.CMD",
                    write_unit=cap.unit,
                    role=def_role,
                )
            )
    return tuple(full)


def compile_wiring_recipe(
    batch: ProcessBatch,
    channels: Union[Sequence[ChannelWiringSpec], Sequence[Sequence[ChannelWiringSpec]]],
    *,
    builtin_regulators: Optional[Any] = None,
) -> ProcessBatch:
    """Compile a declarative per-channel wiring recipe onto any `ProcessBatch` through ONE unified code path.

    Handles `direct_actuator`, `built_in_sp`, `outer_pi_sp`, and `unknown` roles uniformly, with
    strict compile-time rejection of:
      - wrapping a port that already has a built-in inner regulator (`role == 'outer_pi_sp'` on
        `has_builtin_regulator=True`),
      - multiple active final write sources targeting the same `physical_device_id` or `mv_idx`.
    Explicitly preserves `role == 'unknown'` without silently guessing.
    """
    n = batch.n
    nmv = batch.nmv
    ncv = batch.ncv
    dev = batch.device
    dt = batch.dtype

    # Detect whether `channels` is shared across units or per-unit
    per_unit_raw: list[Sequence[ChannelWiringSpec]]
    if len(channels) > 0 and isinstance(channels[0], ChannelWiringSpec):
        per_unit_raw = [channels] * n  # type: ignore[list-item]
    elif len(channels) == 0:
        per_unit_raw = [()] * n
    else:
        if len(channels) != n:
            raise ValueError(f"Per-unit channels sequence length {len(channels)} != batch.n={n}")
        per_unit_raw = list(channels)  # type: ignore[arg-type]

    batch_caps = inspect_batch_port_capabilities(batch, builtin_regulators=builtin_regulators)

    unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
    for u in range(n):
        by_mv: dict[int, ChannelWiringSpec] = {}
        for ch in per_unit_raw[u]:
            if not isinstance(ch, ChannelWiringSpec):
                raise TypeError(f"Expected ChannelWiringSpec, got {type(ch).__name__}")
            if ch.mv_idx in by_mv:
                raise ValueError(
                    f"Multiple active final write sources target the same physical device/drive: "
                    f"duplicate mv_idx={ch.mv_idx} (unit={u})"
                )
            by_mv[int(ch.mv_idx)] = ch
        unit_specs.append(_validate_unit_channels(u, by_mv, batch_caps[u], nmv=nmv, ncv=ncv))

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
            write_offset[u, j] = float(ch.write_offset)
            write_scale[u, j] = float(ch.write_scale)
            write_tag_id[u, j] = stable_tag_id(ch.write_tag)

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
        physical_device_ids=tuple(phys_ids_all),
        write_tags=tuple(tags_all),
        write_units=tuple(units_all),
        linked_group_names=tuple(gnames_all),
        channel_specs=tuple(unit_specs),
        port_capabilities=batch_caps,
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

    @property
    def batch_size(self) -> int:
        return int(self.valid.shape[0])

    @property
    def depth(self) -> int:
        return int(self.valid.shape[1])

    @property
    def nmv(self) -> int:
        return int(self.valid.shape[2])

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
        )

    def clone(self) -> "InFlightQueue":
        return InFlightQueue(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "InFlightQueue":
        return InFlightQueue(**{f.name: _move_tensor(getattr(self, f.name), device, dtype) for f in fields(self)})

    def select_units(self, idx: torch.Tensor) -> "InFlightQueue":
        return InFlightQueue(**{f.name: getattr(self, f.name)[idx].clone() for f in fields(self)})

    def pad_depth(self, new_depth: int) -> "InFlightQueue":
        if new_depth <= self.depth:
            return self.clone()
        extra = new_depth - self.depth
        pad_q = InFlightQueue.empty(
            self.batch_size, extra, self.nmv, device=self.valid.device, dtype=self.value.dtype
        )
        return InFlightQueue(
            **{f.name: torch.cat([getattr(self, f.name), getattr(pad_q, f.name)], dim=1) for f in fields(self)}
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name).clone() for f in fields(self)}

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "InFlightQueue":
        return cls(**{f.name: sd[f.name].clone() for f in fields(cls)})


@dataclass
class WritePointHistory:
    """Per-write-point command history buffer keyed by `(mv_idx, write_tag)` with its own `write_unit`."""

    mv_idx: int
    physical_device_id: str
    write_tag: str
    write_unit: str
    ticks: torch.Tensor      # (B, cap) int64
    values: torch.Tensor     # (B, cap) float (in `write_unit`)
    adopted: torch.Tensor    # (B, cap) bool
    length: torch.Tensor     # (B,) int64

    @property
    def batch_size(self) -> int:
        return int(self.length.shape[0])

    @property
    def capacity(self) -> int:
        return int(self.ticks.shape[1])

    @classmethod
    def empty(
        cls,
        *,
        batch_size: int,
        mv_idx: int,
        physical_device_id: str,
        write_tag: str,
        write_unit: str,
        device: torch.device,
        dtype: torch.dtype,
        capacity: int = 16,
    ) -> "WritePointHistory":
        cap = max(int(capacity), 4)
        return cls(
            mv_idx=int(mv_idx),
            physical_device_id=str(physical_device_id),
            write_tag=str(write_tag),
            write_unit=str(write_unit),
            ticks=torch.zeros((batch_size, cap), dtype=torch.long, device=device),
            values=torch.zeros((batch_size, cap), dtype=dtype, device=device),
            adopted=torch.zeros((batch_size, cap), dtype=torch.bool, device=device),
            length=torch.zeros((batch_size,), dtype=torch.long, device=device),
        )

    def clone(self) -> "WritePointHistory":
        return WritePointHistory(
            mv_idx=self.mv_idx,
            physical_device_id=self.physical_device_id,
            write_tag=self.write_tag,
            write_unit=self.write_unit,
            ticks=self.ticks.clone(),
            values=self.values.clone(),
            adopted=self.adopted.clone(),
            length=self.length.clone(),
        )

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "WritePointHistory":
        return WritePointHistory(
            mv_idx=self.mv_idx,
            physical_device_id=self.physical_device_id,
            write_tag=self.write_tag,
            write_unit=self.write_unit,
            ticks=_move_tensor(self.ticks, device, None),
            values=_move_tensor(self.values, device, dtype),
            adopted=_move_tensor(self.adopted, device, None),
            length=_move_tensor(self.length, device, None),
        )

    def select_units(self, idx: torch.Tensor) -> "WritePointHistory":
        return WritePointHistory(
            mv_idx=self.mv_idx,
            physical_device_id=self.physical_device_id,
            write_tag=self.write_tag,
            write_unit=self.write_unit,
            ticks=self.ticks[idx].clone(),
            values=self.values[idx].clone(),
            adopted=self.adopted[idx].clone(),
            length=self.length[idx].clone(),
        )

    def pad_capacity(self, new_cap: int) -> "WritePointHistory":
        if new_cap <= self.capacity:
            return self.clone()
        extra = new_cap - self.capacity
        dev = self.ticks.device
        b = self.batch_size
        return WritePointHistory(
            mv_idx=self.mv_idx,
            physical_device_id=self.physical_device_id,
            write_tag=self.write_tag,
            write_unit=self.write_unit,
            ticks=torch.cat([self.ticks, torch.zeros((b, extra), dtype=torch.long, device=dev)], dim=1),
            values=torch.cat([self.values, torch.zeros((b, extra), dtype=self.values.dtype, device=dev)], dim=1),
            adopted=torch.cat([self.adopted, torch.zeros((b, extra), dtype=torch.bool, device=dev)], dim=1),
            length=self.length.clone(),
        )

    def append_step(
        self,
        *,
        active_mask: torch.Tensor,
        tick: int,
        values: torch.Tensor,
        adopted: torch.Tensor,
    ) -> "WritePointHistory":
        """Pure out-of-place append for units where `active_mask` is True."""
        if not bool(active_mask.any()):
            return self.clone()
        max_next = int((self.length + active_mask.long()).max().item())
        cur = self
        if max_next > cur.capacity:
            new_cap = cur.capacity
            while new_cap < max_next:
                new_cap *= 2
            cur = cur.pad_capacity(new_cap)
        else:
            cur = cur.clone()
        b_idx = active_mask.nonzero(as_tuple=False).flatten()
        pos = cur.length[b_idx]
        cur.ticks[b_idx, pos] = int(tick)
        cur.values[b_idx, pos] = values[b_idx].to(cur.values.dtype)
        cur.adopted[b_idx, pos] = adopted[b_idx].bool()
        cur.length[b_idx] = pos + 1
        return cur

    def unit_records(self, unit: int = 0) -> dict[str, Any]:
        u = int(unit)
        n_rec = int(self.length[u].item())
        return {
            "mv_idx": self.mv_idx,
            "physical_device_id": self.physical_device_id,
            "write_tag": self.write_tag,
            "write_unit": self.write_unit,
            "ticks": self.ticks[u, :n_rec].clone(),
            "values": self.values[u, :n_rec].clone(),
            "adopted": self.adopted[u, :n_rec].clone(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "mv_idx": int(self.mv_idx),
            "physical_device_id": str(self.physical_device_id),
            "write_tag": str(self.write_tag),
            "write_unit": str(self.write_unit),
            "ticks": self.ticks.clone(),
            "values": self.values.clone(),
            "adopted": self.adopted.clone(),
            "length": self.length.clone(),
        }

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "WritePointHistory":
        return cls(
            mv_idx=int(sd["mv_idx"]),
            physical_device_id=str(sd["physical_device_id"]),
            write_tag=str(sd["write_tag"]),
            write_unit=str(sd["write_unit"]),
            ticks=sd["ticks"].clone(),
            values=sd["values"].clone(),
            adopted=sd["adopted"].clone(),
            length=sd["length"].clone(),
        )


@dataclass
class WiringSimState:
    """Complete dynamic wiring runtime state stored in `SimState.wiring_state`."""

    integrator: torch.Tensor                  # (B, nmv) float (norm drive units)
    effective_sp: torch.Tensor                # (B, nmv) float (norm PV/drive units)
    drive_cmd: torch.Tensor                   # (B, nmv) float (norm drive units)
    actual_pos: torch.Tensor                  # (B, nmv) float (norm stem position `xv`)
    auth_epoch: torch.Tensor                  # (B, nmv) int64
    remote_auth: torch.Tensor                 # (B, nmv) bool
    local_manual: torch.Tensor                # (B, nmv) bool
    clock_tick: torch.Tensor                  # (B,) int64
    clock_s: torch.Tensor                     # (B,) float
    adopted_cmd: torch.Tensor                 # (B, nmv) float (active write_unit)
    adopted_mask: torch.Tensor                # (B, nmv) bool
    rejected_stale_epoch_count: torch.Tensor  # (B, nmv) int64
    rejected_count: torch.Tensor              # (B, nmv) int64
    writable_ticks: torch.Tensor              # (B, nmv) int64
    effective_update_ticks: torch.Tensor      # (B, nmv) int64
    active_write_tag_id: torch.Tensor         # (B, nmv) int64
    next_seq_id: torch.Tensor                 # (B, nmv) int64
    in_flight: InFlightQueue
    write_point_histories: dict[tuple[int, str], WritePointHistory]

    @property
    def batch_size(self) -> int:
        return int(self.drive_cmd.shape[0])

    @property
    def nmv(self) -> int:
        return int(self.drive_cmd.shape[1])

    def clone(self) -> "WiringSimState":
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                kw[f.name] = v.clone()
            elif isinstance(v, InFlightQueue):
                kw[f.name] = v.clone()
            elif isinstance(v, dict):
                kw[f.name] = {k: h.clone() for k, h in v.items()}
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
            elif isinstance(v, InFlightQueue):
                kw[f.name] = v.to(dev, dtype)
            elif isinstance(v, dict):
                kw[f.name] = {k: h.to(dev, dtype) for k, h in v.items()}
            else:
                kw[f.name] = v
        return WiringSimState(**kw)

    def select_units(self, indices: Union[Sequence[int], torch.Tensor]) -> "WiringSimState":
        idx = (
            indices.to(device=self.drive_cmd.device, dtype=torch.long)
            if isinstance(indices, torch.Tensor)
            else torch.tensor([int(i) for i in indices], dtype=torch.long, device=self.drive_cmd.device)
        )
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                kw[f.name] = v[idx].clone()
            elif isinstance(v, InFlightQueue):
                kw[f.name] = v.select_units(idx)
            elif isinstance(v, dict):
                kw[f.name] = {k: h.select_units(idx) for k, h in v.items()}
            else:
                kw[f.name] = v
        return WiringSimState(**kw)

    def get_write_point_history(self, mv_idx: int, write_tag: str, *, unit: int = 0) -> dict[str, Any]:
        key = (int(mv_idx), str(write_tag))
        if key not in self.write_point_histories:
            raise KeyError(f"No write-point history recorded for {key!r}; available={sorted(self.write_point_histories)}")
        return self.write_point_histories[key].unit_records(unit)

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                out[f.name] = v.clone()
            elif isinstance(v, InFlightQueue):
                out[f.name] = v.state_dict()
            elif isinstance(v, dict):
                out[f.name] = [h.state_dict() for _, h in sorted(v.items())]
            else:
                out[f.name] = v
        return out

    @classmethod
    def load_state_dict(cls, sd: Mapping[str, Any]) -> "WiringSimState":
        kw: dict[str, Any] = {}
        for f in fields(cls):
            val = sd[f.name]
            if f.name == "in_flight":
                kw[f.name] = InFlightQueue.load_state_dict(val)
            elif f.name == "write_point_histories":
                hdict: dict[tuple[int, str], WritePointHistory] = {}
                for entry in val:
                    h = WritePointHistory.load_state_dict(entry)
                    hdict[(h.mv_idx, h.write_tag)] = h
                kw[f.name] = hdict
            elif isinstance(val, torch.Tensor):
                kw[f.name] = val.clone()
            else:
                kw[f.name] = val
        return cls(**kw)

    @classmethod
    def where(cls, mask: torch.Tensor, a: "WiringSimState", b: "WiringSimState") -> "WiringSimState":
        """Per-unit selection `where(mask, a, b)` for `resume()` resetting failed episodes."""
        m1 = mask.to(device=a.drive_cmd.device, dtype=torch.bool)
        m2 = m1[:, None]
        m3 = m1[:, None, None]
        q_depth = max(a.in_flight.depth, b.in_flight.depth)
        qa = a.in_flight.pad_depth(q_depth)
        qb = b.in_flight.pad_depth(q_depth)
        merged_q = InFlightQueue(
            **{f.name: torch.where(m3, getattr(qa, f.name), getattr(qb, f.name)) for f in fields(InFlightQueue)}
        )
        all_keys = sorted(set(a.write_point_histories.keys()) | set(b.write_point_histories.keys()))
        merged_h: dict[tuple[int, str], WritePointHistory] = {}
        for key in all_keys:
            ha = a.write_point_histories.get(key)
            hb = b.write_point_histories.get(key)
            ref = ha if ha is not None else hb
            assert ref is not None
            cap = max(ha.capacity if ha is not None else 16, hb.capacity if hb is not None else 16)
            ha_p = (
                ha.pad_capacity(cap)
                if ha is not None
                else WritePointHistory.empty(
                    batch_size=a.batch_size,
                    mv_idx=ref.mv_idx,
                    physical_device_id=ref.physical_device_id,
                    write_tag=ref.write_tag,
                    write_unit=ref.write_unit,
                    device=a.drive_cmd.device,
                    dtype=a.drive_cmd.dtype,
                    capacity=cap,
                )
            )
            hb_p = (
                hb.pad_capacity(cap)
                if hb is not None
                else WritePointHistory.empty(
                    batch_size=b.batch_size,
                    mv_idx=ref.mv_idx,
                    physical_device_id=ref.physical_device_id,
                    write_tag=ref.write_tag,
                    write_unit=ref.write_unit,
                    device=a.drive_cmd.device,
                    dtype=a.drive_cmd.dtype,
                    capacity=cap,
                )
            )
            merged_h[key] = WritePointHistory(
                mv_idx=ref.mv_idx,
                physical_device_id=ref.physical_device_id,
                write_tag=ref.write_tag,
                write_unit=ref.write_unit,
                ticks=torch.where(m2, ha_p.ticks, hb_p.ticks),
                values=torch.where(m2, ha_p.values, hb_p.values),
                adopted=torch.where(m2, ha_p.adopted, hb_p.adopted),
                length=torch.where(m1, ha_p.length, hb_p.length),
            )
        kw: dict[str, Any] = {}
        for f in fields(cls):
            if f.name == "in_flight":
                kw[f.name] = merged_q
            elif f.name == "write_point_histories":
                kw[f.name] = merged_h
            else:
                va, vb = getattr(a, f.name), getattr(b, f.name)
                m = m1 if va.ndim == 1 else m2
                kw[f.name] = torch.where(m, va, vb)
        return cls(**kw)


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

    def _cat(xs: list[torch.Tensor]) -> torch.Tensor:
        out = torch.cat(xs, dim=0)
        return out[ord_t].clone() if ord_t is not None else out

    max_q = max(s.in_flight.depth for s in states)
    padded_qs = [s.in_flight.pad_depth(max_q).to(dev, dt) for s in states]
    merged_q = InFlightQueue(
        **{f.name: _cat([getattr(q, f.name) for q in padded_qs]) for f in fields(InFlightQueue)}
    )

    all_keys = sorted({k for s in states for k in s.write_point_histories.keys()})
    merged_h: dict[tuple[int, str], WritePointHistory] = {}
    for key in all_keys:
        ref = next(s.write_point_histories[key] for s in states if key in s.write_point_histories)
        max_cap = max(
            (s.write_point_histories[key].capacity for s in states if key in s.write_point_histories),
            default=16,
        )
        parts: list[WritePointHistory] = []
        for s in states:
            if key in s.write_point_histories:
                parts.append(s.write_point_histories[key].pad_capacity(max_cap).to(dev, dt))
            else:
                parts.append(
                    WritePointHistory.empty(
                        batch_size=s.batch_size,
                        mv_idx=ref.mv_idx,
                        physical_device_id=ref.physical_device_id,
                        write_tag=ref.write_tag,
                        write_unit=ref.write_unit,
                        device=dev,
                        dtype=dt,
                        capacity=max_cap,
                    )
                )
        merged_h[key] = WritePointHistory(
            mv_idx=ref.mv_idx,
            physical_device_id=ref.physical_device_id,
            write_tag=ref.write_tag,
            write_unit=ref.write_unit,
            ticks=_cat([p.ticks for p in parts]),
            values=_cat([p.values for p in parts]),
            adopted=_cat([p.adopted for p in parts]),
            length=_cat([p.length for p in parts]),
        )

    kw: dict[str, Any] = {}
    for f in fields(WiringSimState):
        if f.name == "in_flight":
            kw[f.name] = merged_q
        elif f.name == "write_point_histories":
            kw[f.name] = merged_h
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
    has_ws = [s.wiring_state is not None for s in states]
    if any(has_ws) and not all(has_ws):
        raise ValueError("Cannot concatenate wired and unwired SimState objects together.")
    ws_cat = (
        concat_wiring_states([s.wiring_state for s in states], order=order)  # type: ignore[arg-type]
        if all(has_ws)
        else None
    )
    return SimState(**kw, wiring_state=ws_cat)


# ----------------------------------------------------------------------
# Initialization, Auth/Manual Transitions & Bumpless Write-Point Switch
# ----------------------------------------------------------------------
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

    pv_idx_safe = w_d.inner_pv_idx.clamp(0, max(batch.ncv - 1, 0))
    pv0 = torch.gather(base_state.yt, 1, pv_idx_safe)
    is_outer = (w_d.role_id == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0)

    # Initial setpoint in normalized coordinates
    init_sp_norm = (w_d.initial_sp - w_d.write_offset) / w_d.write_scale.clamp_min(1e-12)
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

    max_delay = int(w_d.delay_ticks.max().item()) if w_d.delay_ticks.numel() > 0 else 0
    q_depth = max(max_delay + 4, 4)

    histories: dict[tuple[int, str], WritePointHistory] = {}
    for u_i in range(n):
        for j in range(nmv):
            key = (j, w_d.write_tags[u_i][j])
            if key not in histories:
                histories[key] = WritePointHistory.empty(
                    batch_size=n,
                    mv_idx=j,
                    physical_device_id=w_d.physical_device_ids[u_i][j],
                    write_tag=w_d.write_tags[u_i][j],
                    write_unit=w_d.write_units[u_i][j],
                    device=dev,
                    dtype=dt,
                )

    return WiringSimState(
        integrator=integrator,
        effective_sp=eff_sp,
        drive_cmd=u0.clone(),
        actual_pos=xv0.clone(),
        auth_epoch=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        remote_auth=w_d.initial_remote_auth.clone(),
        local_manual=w_d.initial_local_manual.clone(),
        clock_tick=torch.zeros((n,), dtype=torch.long, device=dev),
        clock_s=torch.zeros((n,), dtype=dt, device=dev),
        adopted_cmd=adopted_cmd,
        adopted_mask=torch.zeros((n, nmv), dtype=torch.bool, device=dev),
        rejected_stale_epoch_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        rejected_count=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        writable_ticks=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        effective_update_ticks=torch.zeros((n, nmv), dtype=torch.long, device=dev),
        active_write_tag_id=w_d.write_tag_id.clone(),
        next_seq_id=torch.ones((n, nmv), dtype=torch.long, device=dev),
        in_flight=InFlightQueue.empty(n, q_depth, nmv, device=dev, dtype=dt),
        write_point_histories=histories,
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
    ws.remote_auth[:, j] = new_val
    ws.auth_epoch[:, j] = ws.auth_epoch[:, j] + changed.long()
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
    ws.local_manual[:, j] = new_val
    ws.auth_epoch[:, j] = ws.auth_epoch[:, j] + changed.long()
    if is_sim and bool(entering_manual.any()):
        # Freeze drive command at current physical actuator command on transition into field local manual
        ws.drive_cmd[:, j] = torch.where(entering_manual, state.u[:, j].to(ws.drive_cmd.dtype), ws.drive_cmd[:, j])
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
    if int(new_spec.mv_idx) != j:
        raise ValueError(f"new_spec.mv_idx={new_spec.mv_idx} does not match mv_idx={j}")
    if new_spec.inner_pv_idx is not None and (new_spec.inner_pv_idx < 0 or new_spec.inner_pv_idx >= batch.ncv):
        raise IndexError(f"new_spec.inner_pv_idx={new_spec.inner_pv_idx} out of range for ncv={batch.ncv}")

    w_new: CompiledWiring = batch.wiring_spec.clone()
    ws_new: WiringSimState = state.wiring_state.clone()
    dev = w_new.device
    um = _resolve_unit_mask(batch.n, unit_idx, dev)
    sel_units = um.nonzero(as_tuple=False).flatten().detach().cpu().tolist()

    caps_all = (
        inspect_batch_port_capabilities(batch, builtin_regulators=builtin_regulators)
        if builtin_regulators is not None
        else w_new.port_capabilities
    )

    phys_list = [list(row) for row in w_new.physical_device_ids]
    tags_list = [list(row) for row in w_new.write_tags]
    units_list = [list(row) for row in w_new.write_units]
    gnames_list = [list(row) for row in w_new.linked_group_names]
    specs_list = [list(row) for row in w_new.channel_specs]

    for u in sel_units:
        cap = caps_all[u][j]
        if new_spec.role == "outer_pi_sp" and cap.has_builtin_regulator:
            raise ValueError(
                f"Cannot wrap a port that already has a built-in inner regulator: "
                f"unit={u}, mv_idx={j}, port_name={cap.port_name!r}"
            )
        for other_j in range(batch.nmv):
            if other_j != j and phys_list[u][other_j] == new_spec.physical_device_id:
                raise ValueError(
                    f"Multiple active final write sources target the same physical device/drive "
                    f"{new_spec.physical_device_id!r} (mv_idx={other_j} and mv_idx={j}, unit={u})"
                )
        phys_list[u][j] = new_spec.physical_device_id
        tags_list[u][j] = new_spec.write_tag
        units_list[u][j] = new_spec.write_unit
        gnames_list[u][j] = new_spec.linked_group_id
        specs_list[u][j] = new_spec

    w_new.physical_device_ids = tuple(tuple(r) for r in phys_list)
    w_new.write_tags = tuple(tuple(r) for r in tags_list)
    w_new.write_units = tuple(tuple(r) for r in units_list)
    w_new.linked_group_names = tuple(tuple(r) for r in gnames_list)
    w_new.channel_specs = tuple(tuple(r) for r in specs_list)

    new_tag_id = stable_tag_id(new_spec.write_tag)
    new_gid = stable_group_id(new_spec.linked_group_id)
    sel_t = torch.tensor(sel_units, dtype=torch.long, device=dev)

    w_new.role_id[sel_t, j] = ROLE_TO_ID[new_spec.role]
    w_new.period_ticks[sel_t, j] = int(new_spec.period_ticks)
    w_new.delay_ticks[sel_t, j] = int(new_spec.delay_ticks)
    w_new.readback_source_id[sel_t, j] = READBACK_TO_ID[new_spec.readback_source]
    w_new.fallback_id[sel_t, j] = FALLBACK_TO_ID[new_spec.fallback_on_remote_loss]
    w_new.inner_pv_idx[sel_t, j] = int(new_spec.inner_pv_idx) if new_spec.inner_pv_idx is not None else -1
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

    # Expand in-flight buffer depth if needed
    need_q = int(w_new.delay_ticks.max().item()) + 4
    if need_q > ws_new.in_flight.depth:
        ws_new.in_flight = ws_new.in_flight.pad_depth(need_q)

    # Ensure separate per-write-point history buffer exists for the new write tag
    hist_key = (j, new_spec.write_tag)
    if hist_key not in ws_new.write_point_histories:
        ws_new.write_point_histories[hist_key] = WritePointHistory.empty(
            batch_size=batch.n,
            mv_idx=j,
            physical_device_id=new_spec.physical_device_id,
            write_tag=new_spec.write_tag,
            write_unit=new_spec.write_unit,
            device=ws_new.drive_cmd.device,
            dtype=ws_new.drive_cmd.dtype,
        )

    sel_ws = sel_t.to(ws_new.drive_cmd.device)
    # Invalidate in-flight commands issued under the old write point
    ws_new.auth_epoch[sel_ws, j] = ws_new.auth_epoch[sel_ws, j] + 1
    ws_new.active_write_tag_id[sel_ws, j] = new_tag_id

    # Bumpless transfer from currently adopted physical drive command!
    u_adopted = ws_new.drive_cmd[sel_ws, j].clone()
    if new_spec.role == "outer_pi_sp":
        assert new_spec.inner_pv_idx is not None
        pv_cur = state.yt[sel_ws, int(new_spec.inner_pv_idx)].to(ws_new.drive_cmd.dtype)
        if new_spec.initial_sp is None:
            sp_norm = pv_cur
        else:
            sp_norm = torch.full_like(
                pv_cur, (float(new_spec.initial_sp) - float(new_spec.write_offset)) / float(new_spec.write_scale)
            )
        ws_new.effective_sp[sel_ws, j] = sp_norm
        ws_new.integrator[sel_ws, j] = u_adopted - float(new_spec.kp) * (sp_norm - pv_cur)
        ws_new.adopted_cmd[sel_ws, j] = float(new_spec.write_offset) + sp_norm * float(new_spec.write_scale)
    else:
        ws_new.drive_cmd[sel_ws, j] = u_adopted
        ws_new.effective_sp[sel_ws, j] = u_adopted
        ws_new.integrator[sel_ws, j] = u_adopted
        ws_new.adopted_cmd[sel_ws, j] = float(new_spec.write_offset) + u_adopted * float(new_spec.write_scale)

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
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    calm: bool = False,
    unpermute: bool = True,
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
) -> tuple[SimState, StepOut]:
    """Advance a wired `ProcessBatch` one tick `k -> k+1` while delegating ALL plant physics to `hflash.core.step`."""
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
    mvm = batch.c["mvm"].to(device=dev, dtype=phys_dtype)
    mvm_b = mvm > 0
    is_outer = (w.role_id == ROLE_OUTER_PI_SP) & mvm_b

    # 1. Writable tick check & enqueue into delayed command buffer
    writable = mvm_b & ((int(k) % w.period_ticks.clamp_min(1)) == 0)
    new_writable_ticks = ws.writable_ticks + writable.long()

    q = ws.in_flight.clone()
    next_seq = ws.next_seq_id.clone()

    if command is not None:
        cmd_t = torch.as_tensor(command, device=dev, dtype=phys_dtype)
        if cmd_t.ndim == 1:
            cmd_t = cmd_t[None, :].expand(n, -1)
        if unpermute and batch.mv_perm is not None:
            inv = batch._mv_perm_inv
            if inv is not None and cmd_t.device == inv.device:
                cmd_t = cmd_t.index_select(-1, inv) if inv.ndim == 1 else torch.gather(cmd_t, -1, inv)
            else:
                cmd_t = unpermute_action(cmd_t, batch.mv_perm)

        if command_mask is not None:
            cm_t = torch.as_tensor(command_mask, device=dev, dtype=torch.bool)
            if cm_t.ndim == 1:
                cm_t = cm_t[None, :].expand(n, -1)
            if unpermute and batch.mv_perm is not None:
                cm_t = unpermute_action(cm_t.long(), batch.mv_perm).bool()
            has_cmd = writable & cm_t
        else:
            has_cmd = writable

        if command_mode == "absolute":
            cmd_val = cmd_t
        else:
            ref_norm = torch.where(is_outer, ws.effective_sp, ws.drive_cmd)
            ref_eng = w.write_offset + ref_norm * w.write_scale
            step_eng = batch.c["slew"].to(dev, phys_dtype) * w.write_scale
            raw_val = ref_eng + cmd_t * step_eng
            # Clamp finite delta targets cleanly to declared bounds; preserve non-finite for atomic validation!
            fin_cmd = torch.isfinite(cmd_t)
            clamped = torch.where(w.has_sp_lo, torch.maximum(raw_val, w.sp_lo), raw_val)
            clamped = torch.where(w.has_sp_hi, torch.minimum(clamped, w.sp_hi), clamped)
            cmd_val = torch.where(fin_cmd, clamped, cmd_t)

        if valid_until_tick is None:
            v_until = torch.full((n, nmv), BIG, dtype=torch.long, device=dev)
        else:
            vu_t = torch.as_tensor(valid_until_tick, device=dev, dtype=torch.long)
            if vu_t.ndim == 0:
                v_until = vu_t.expand(n, nmv).clone()
            elif vu_t.ndim == 1:
                v_until = vu_t[:, None].expand(n, nmv).clone() if vu_t.shape[0] == n else vu_t[None, :].expand(n, nmv).clone()
            else:
                v_until = vu_t.clone()
                if unpermute and batch.mv_perm is not None:
                    v_until = unpermute_action(v_until, batch.mv_perm)

        deliver_k = int(k) + w.delay_ticks

        # Pick first free slot per (unit, channel); fall back to oldest seq_id if full
        free_mask = ~q.valid  # (B, Q, nmv)
        any_free = free_mask.any(dim=1)  # (B, nmv)
        first_free = free_mask.to(torch.int8).argmax(dim=1)  # (B, nmv)
        oldest_slot = q.seq_id.argmin(dim=1)  # (B, nmv)
        slot_idx = torch.where(any_free, first_free, oldest_slot)  # (B, nmv)

        enq_bm = has_cmd.nonzero(as_tuple=False)
        if enq_bm.numel() > 0:
            eb, em = enq_bm[:, 0], enq_bm[:, 1]
            es = slot_idx[eb, em]
            q.valid[eb, es, em] = True
            q.value[eb, es, em] = cmd_val[eb, em]
            q.deliver_tick[eb, es, em] = deliver_k[eb, em]
            q.valid_until_tick[eb, es, em] = v_until[eb, em]
            q.issued_auth_epoch[eb, es, em] = ws.auth_epoch[eb, em]
            q.write_tag_id[eb, es, em] = ws.active_write_tag_id[eb, em]
            q.linked_group_id[eb, es, em] = w.linked_group_id[eb, em]
            q.seq_id[eb, es, em] = next_seq[eb, em]
            next_seq[eb, em] = next_seq[eb, em] + 1

    # 2. Deliver due commands (`deliver_tick <= k`) & validate auth / epoch / tag / ttl / finiteness
    slot_due = q.valid & (q.deliver_tick <= int(k))  # (B, Q, nmv)
    any_due = slot_due.any(dim=1)  # (B, nmv)
    masked_seq = torch.where(slot_due, q.seq_id, torch.full_like(q.seq_id, -1))
    win_slot = masked_seq.argmax(dim=1)  # (B, nmv)
    ws_idx = win_slot[:, None, :]

    due_val = torch.gather(q.value, 1, ws_idx)[:, 0, :]
    due_vuntil = torch.gather(q.valid_until_tick, 1, ws_idx)[:, 0, :]
    due_epoch = torch.gather(q.issued_auth_epoch, 1, ws_idx)[:, 0, :]
    due_tag = torch.gather(q.write_tag_id, 1, ws_idx)[:, 0, :]
    due_gid = torch.gather(q.linked_group_id, 1, ws_idx)[:, 0, :]

    # Consume all due slots regardless of acceptance (canonicalize cleared slots to zero)
    q.valid = q.valid & (~slot_due)
    keep = q.valid
    q.value = torch.where(keep, q.value, torch.zeros_like(q.value))
    q.deliver_tick = torch.where(keep, q.deliver_tick, torch.zeros_like(q.deliver_tick))
    q.valid_until_tick = torch.where(keep, q.valid_until_tick, torch.full_like(q.valid_until_tick, BIG))
    q.issued_auth_epoch = torch.where(keep, q.issued_auth_epoch, torch.zeros_like(q.issued_auth_epoch))
    q.write_tag_id = torch.where(keep, q.write_tag_id, torch.zeros_like(q.write_tag_id))
    q.linked_group_id = torch.where(keep, q.linked_group_id, torch.full_like(q.linked_group_id, -1))
    q.seq_id = torch.where(keep, q.seq_id, torch.zeros_like(q.seq_id))

    is_finite = torch.isfinite(due_val)
    epoch_ok = due_epoch == ws.auth_epoch
    tag_ok = due_tag == ws.active_write_tag_id
    ttl_ok = int(k) <= due_vuntil
    auth_ok = ws.remote_auth & (~ws.local_manual)
    member_ok = any_due & is_finite & epoch_ok & tag_ok & ttl_ok & auth_ok

    stale_epoch_rej = any_due & (~epoch_ok)
    new_rejected_stale_epoch_count = ws.rejected_stale_epoch_count + stale_epoch_rej.long()

    # 3. Independent vs atomic linked-group acceptance
    eff_gid = torch.where(any_due, due_gid, w.linked_group_id)  # (B, nmv)
    in_same_group = (eff_gid[:, :, None] >= 0) & (eff_gid[:, :, None] == eff_gid[:, None, :])  # (B, nmv, nmv)
    group_has_due = (in_same_group & any_due[:, None, :]).any(dim=-1)  # (B, nmv)
    group_all_ok = ((~in_same_group) | member_ok[:, None, :]).all(dim=-1)  # (B, nmv)
    is_grouped = eff_gid >= 0
    accepted = torch.where(is_grouped, group_has_due & group_all_ok, member_ok)

    rejected = any_due & (~accepted)
    new_rejected_count = ws.rejected_count + rejected.long()

    # 4. Adopt accepted commands into write-point units & normalized setpoint/drive targets
    val_safe = torch.where(is_finite, due_val, ws.adopted_cmd)
    val_clamped = torch.where(w.has_sp_lo, torch.maximum(val_safe, w.sp_lo), val_safe)
    val_clamped = torch.where(w.has_sp_hi, torch.minimum(val_clamped, w.sp_hi), val_clamped)
    val_norm = (val_clamped - w.write_offset) / w.write_scale.clamp_min(1e-12)

    new_adopted_cmd = torch.where(accepted, val_clamped, ws.adopted_cmd)
    new_effective_update_ticks = ws.effective_update_ticks + accepted.long()

    new_effective_sp = torch.where(accepted & is_outer, val_norm, ws.effective_sp)
    drive_cmd_base = torch.where(accepted & (~is_outer), val_norm.clamp(0.0, 1.0), ws.drive_cmd)
    new_effective_sp = torch.where(accepted & (~is_outer), drive_cmd_base, new_effective_sp)

    # 5. Distinct remote_loss_inner_auto vs field_local_manual & inner PI control law
    remote_lost_to_manual = (~ws.remote_auth) & (w.fallback_id == FALLBACK_FIELD_LOCAL_MANUAL)
    in_local_manual = ws.local_manual | remote_lost_to_manual
    inner_pi_active = is_outer & (~in_local_manual)

    seg = batch.seg_at(k)
    t_k = batch.task(seg, k)
    u_lo = t_k["ulo"].to(dev, phys_dtype).clamp(0.0, 1.0)
    u_hi = t_k["uhi"].to(dev, phys_dtype).clamp(0.0, 1.0)

    pv_idx_safe = w.inner_pv_idx.clamp(0, max(batch.ncv - 1, 0))
    pv = torch.gather(state.yt.to(dev, phys_dtype), 1, pv_idx_safe)
    err = new_effective_sp - pv

    dt_s = batch.c["dt"].to(dev, phys_dtype)[:, None]
    ki = w.kp / w.ti.clamp_min(1e-9)
    di = ki * err * dt_s
    u_cand = ws.integrator + di + w.kp * err
    pushing_hi = (u_cand > u_hi) & (di > 0.0)
    pushing_lo = (u_cand < u_lo) & (di < 0.0)
    di_eff = torch.where(w.anti_windup & (pushing_hi | pushing_lo), torch.zeros_like(di), di)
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
    sl_nom = batch.c["slew"].to(dev, phys_dtype).clamp_min(1e-12)
    a_plant = ((u_drive_target - state.u.to(dev, phys_dtype)) / sl_nom).clamp(-1.0, 1.0) * mvm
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
    )

    # 7. Update realized actuator state, per-write-point histories, and clocks
    new_drive_cmd = torch.where(inner_pi_active | in_local_manual, next_st_base.u.to(phys_dtype), drive_cmd_base)
    new_actual_pos = next_st_base.xv.to(phys_dtype).clone()

    new_histories: dict[tuple[int, str], WritePointHistory] = {}
    for hkey, hist in ws.write_point_histories.items():
        h_mv, h_tag = hkey
        h_tid = stable_tag_id(h_tag)
        act_u = ws.active_write_tag_id[:, h_mv] == h_tid
        new_histories[hkey] = hist.append_step(
            active_mask=act_u,
            tick=int(k),
            values=new_adopted_cmd[:, h_mv],
            adopted=accepted[:, h_mv],
        )

    new_ws = WiringSimState(
        integrator=new_integrator,
        effective_sp=new_effective_sp,
        drive_cmd=new_drive_cmd,
        actual_pos=new_actual_pos,
        auth_epoch=ws.auth_epoch.clone(),
        remote_auth=ws.remote_auth.clone(),
        local_manual=ws.local_manual.clone(),
        clock_tick=ws.clock_tick + 1,
        clock_s=ws.clock_s + batch.c["dt"].to(ws.clock_s.device, ws.clock_s.dtype),
        adopted_cmd=new_adopted_cmd,
        adopted_mask=accepted,
        rejected_stale_epoch_count=new_rejected_stale_epoch_count,
        rejected_count=new_rejected_count,
        writable_ticks=new_writable_ticks,
        effective_update_ticks=new_effective_update_ticks,
        active_write_tag_id=ws.active_write_tag_id.clone(),
        next_seq_id=next_seq,
        in_flight=q,
        write_point_histories=new_histories,
    )
    return next_st_base.replace(wiring_state=new_ws), step_out


# ----------------------------------------------------------------------
# Readback-Aware Pure Observation (zero effect on physical state)
# ----------------------------------------------------------------------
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
    dev = state.u.device
    dt = state.u.dtype
    n, nmv = batch.n, batch.nmv
    mvm = batch.c["mvm"].to(dev, dt)

    w: Optional[CompiledWiring] = batch.wiring_spec
    ws: Optional[WiringSimState] = state.wiring_state
    if w is None or ws is None:
        val = state.xv.clone()
        valid = torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    else:
        rb_src = w.readback_source_id.to(dev)
        val = torch.where(
            rb_src == READBACK_ACTUATOR_POS,
            ws.actual_pos.to(dev, dt),
            torch.where(
                rb_src == READBACK_SP_READBACK,
                ws.effective_sp.to(dev, dt),
                torch.where(rb_src == READBACK_PID_OUTPUT, ws.drive_cmd.to(dev, dt), state.u),
            ),
        )
        valid = (rb_src != READBACK_NONE) & (mvm > 0)

    if mask_readback:
        valid = torch.zeros_like(valid)
        val = state.u.clone()
    elif readback_mask is not None:
        rm = torch.as_tensor(readback_mask, dtype=torch.bool, device=dev)
        if rm.ndim == 0:
            rm = rm.expand(n, nmv)
        elif rm.ndim == 1:
            rm = rm[None, :].expand(n, nmv) if rm.shape[0] == nmv else rm[:, None].expand(n, nmv)
        valid = valid & (~rm)
        val = torch.where(rm, state.u, val)

    return val, valid


@torch.no_grad()
def observe_wired(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    obs_version: Literal["v1", "v2", "v3"] = "v3",
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
) -> dict[str, Any]:
    """Construct standard `Obs` plus read-only wiring telemetry (respecting `expose_role_to_policy` & readback mask)."""
    from hflash.core.step import observe

    base_obs = observe(
        batch,
        state,
        k,
        units=units,
        unpaired=unpaired,
        obs_version=obs_version,
        readback_mask=readback_mask,
        mask_readback=mask_readback,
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

    role_vis = w.policy_visible_role_id().to(state.u.device)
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
        role_vis = _perm(role_vis)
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
    "BUILTIN_REGULATOR_KINDS",
    "ChannelWiringSpec",
    "CompiledWiring",
    "FALLBACK_FIELD_LOCAL_MANUAL",
    "FALLBACK_INNER_AUTO",
    "FALLBACK_NAMES",
    "FALLBACK_TO_ID",
    "InFlightQueue",
    "PortCapability",
    "READBACK_ACTUATOR_POS",
    "READBACK_NAMES",
    "READBACK_NONE",
    "READBACK_PID_OUTPUT",
    "READBACK_SP_READBACK",
    "READBACK_TO_ID",
    "ROLE_BUILT_IN_SP",
    "ROLE_DIRECT_ACTUATOR",
    "ROLE_NAMES",
    "ROLE_OUTER_PI_SP",
    "ROLE_TO_ID",
    "ROLE_UNKNOWN",
    "WiringSimState",
    "WritePointHistory",
    "compile_wiring_recipe",
    "compute_wired_readback",
    "concat_compiled_wirings",
    "concat_sim_states",
    "concat_wired_batches",
    "concat_wiring_states",
    "init_wiring_state",
    "inspect_batch_port_capabilities",
    "inspect_plant_port_capabilities",
    "observe_wired",
    "set_local_manual",
    "set_remote_auth",
    "stable_group_id",
    "stable_tag_id",
    "step_wired",
    "switch_channel_write_point",
]
