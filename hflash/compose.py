"""Declarative Plant + Scenario + Task composition and single-source-of-truth catalog for hflash (#522).

Separates five orthogonal responsibilities without introducing new engines, languages, or `aio` dependencies:
  - Plant    : equations / procedural generator, physical ports, capabilities
  - Scenario : exogenous events (disturbances, faults, supply/inner-loop caps)
  - Task     : observation contract (`obs_version`, `require_capabilities`), visibility switches,
               slot permutation, blinding, pairing, horizon, multi-window count
  - Suite    : declarative recipe (`SuiteRecipe`, diagnostic by default: `counts_in_overall=False`)
  - Catalog  : live read-only snapshot (`catalog_snapshot()`) consumed by Bench, Studio, docs, and training
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dataclass_fields
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.types import (
    FAULT_KINDS,
    FAULT_SLEW_DEGRADE,
    HORIZON,
    NSEG,
    CapSpec,
    FaultSpec,
    ProcessBatch,
)
from hflash.engine.solver import Plant
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.protocol.obs import DEFAULT_OBS_VERSION, OBS_PROFILES, get_obs_profile, require_obs_capabilities
from hflash.wiring import (
    ChannelWiringSpec,
    CompiledWiring,
    PortCapability,
    compile_wiring_recipe,
    inspect_plant_port_capabilities,
)


@dataclass(frozen=True)
class SupplyCapEvent:
    """Reusable inner-loop supply-restriction event specification (Plant-agnostic, physics-only)."""

    start_offset: int = 3
    dur: int = 10
    cap_lo: float = 0.0
    cap_hi_ratio: float = 0.7
    mv_selector: Union[Literal["first_active", "all_active"], int] = "first_active"
    allow_overwrite: bool = False


@dataclass(frozen=True)
class SlewDegradeEvent:
    """Reusable actuator slew-rate degradation event specification (Plant-agnostic, backed by `FaultSpec`, #538)."""

    start_offset: int = 3
    dur: int = 12
    scale: float = 0.25
    mv_selector: Union[Literal["first_active", "all_active"], int] = "first_active"
    flagged: bool = True
    on_overlap: Literal["combine", "reject", "overwrite"] = "combine"


@dataclass(frozen=True)
class ScenarioSpec:
    """Exogenous scenario events applied to a Plant (independent of observation/visibility policy)."""

    faults_prob: float = 0.0
    exc_p: float = PR.EXC_P
    quiet: bool = False
    supply_cap: Optional[SupplyCapEvent] = None
    slew_degrade: Optional[SlewDegradeEvent] = None
    require_mechanisms: bool = False
    actuator_fault_prob: float = 0.0
    valve_cfg: Optional[Mapping[str, float]] = None


@dataclass(frozen=True)
class TaskSpec:
    """Controller-facing task & observability contract (must never silently change underlying physics)."""

    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION
    require_capabilities: tuple[str, ...] = ()
    expose_supply_cap: bool = False
    narrow_supply_lim: bool = False
    permute_slots: bool = True
    blind: bool = False
    unpaired: bool = False
    units: Literal["normalized", "physical"] = "normalized"
    horizon: int = HORIZON
    n_windows: int = 1
    nseg: int = NSEG


@dataclass(frozen=True)
class SuiteRecipe:
    """Declarative Plant + Scenario + Task recipe. Diagnostic by default (`counts_in_overall=False`)."""

    name: str
    kind: Literal["prior", "mech"]
    dims: Union[str, Sequence[int]]
    n_units: int
    seed: int = 0
    family: Optional[str] = None
    mixture: Optional[Union[str, Mapping[str, float]]] = None
    plants: Optional[Union[str, Sequence[str]]] = None
    include_contrib: bool = False
    stratified: bool = True
    scenario: ScenarioSpec = field(default_factory=ScenarioSpec)
    task: TaskSpec = field(default_factory=TaskSpec)
    counts_in_overall: bool = False
    description: str = ""
    wiring: Optional[Sequence[ChannelWiringSpec]] = None


def attach_supply_cap(
    batch: ProcessBatch,
    *,
    visible: bool,
    narrow_lim: bool = False,
    start_offset: int = 3,
    dur: int = 10,
    cap_lo: float = 0.0,
    cap_hi_ratio: float = 0.7,
    mv_selector: Union[Literal["first_active", "all_active"], int] = "first_active",
    allow_overwrite: bool = False,
) -> ProcessBatch:
    """Attach a reusable inner-loop supply-restriction `CapSpec` to any linear or mechanistic `ProcessBatch`.

    Separates physical restriction (enabled by attaching `CapSpec`) from observation readback
    (`visible` -> `CapSpec.expose_obs`) and limit-narrowing (`narrow_lim` -> `CapSpec.narrow_lim`).
    Refuses to silently overwrite an existing `batch.cap` unless `allow_overwrite=True`.
    """
    if batch.cap is not None and not allow_overwrite:
        raise ValueError(
            "Refusing to overwrite an existing batch.cap schedule; pass allow_overwrite=True to replace."
        )
    if int(dur) < 1:
        raise ValueError(f"dur must be >= 1, got {dur}")
    if not (0.0 <= float(cap_lo) <= 1.0):
        raise ValueError(f"cap_lo must lie in [0, 1], got {cap_lo}")
    if float(cap_hi_ratio) < 0.0:
        raise ValueError(f"cap_hi_ratio must be >= 0, got {cap_hi_ratio}")

    mv = batch.c["mvm"] > 0
    u = batch.start["un"]
    if isinstance(mv_selector, int) and not isinstance(mv_selector, bool):
        if mv_selector < 0 or mv_selector >= batch.nmv:
            raise IndexError(f"mv_selector={mv_selector} out of range for nmv={batch.nmv}")
        col_mask = torch.zeros_like(mv)
        col_mask[:, mv_selector] = True
        on = mv & col_mask
    elif mv_selector == "first_active":
        on = mv & (mv.long().cumsum(1) == 1)
    elif mv_selector == "all_active":
        on = mv.clone()
    else:
        raise ValueError(f"Unknown mv_selector {mv_selector!r}; expected 'first_active', 'all_active', or int")

    start = (batch.k_first[:, None] + int(start_offset)).expand_as(u).clone()
    dur_t = torch.full_like(start, int(dur))
    cap_lo_t = torch.full_like(u, float(cap_lo))
    cap_hi_t = torch.where(on, (float(cap_hi_ratio) * u).clamp(float(cap_lo), 1.0), torch.ones_like(u))
    expose_t = torch.full((batch.n,), bool(visible), dtype=torch.bool, device=batch.device)
    narrow_t = torch.full((batch.n,), bool(narrow_lim), dtype=torch.bool, device=batch.device)

    cap = CapSpec(
        active=on,
        k0=start,
        dur=dur_t,
        cap_lo=cap_lo_t,
        cap_hi=cap_hi_t,
        expose_obs=expose_t,
        narrow_lim=narrow_t,
    )
    out = batch.with_cap(cap)
    events = list(out.meta.get("attached_events", ()))
    events.append(
        {
            "type": "supply_cap",
            "visible": bool(visible),
            "narrow_lim": bool(narrow_lim),
            "start_offset": int(start_offset),
            "dur": int(dur),
            "cap_lo": float(cap_lo),
            "cap_hi_ratio": float(cap_hi_ratio),
            "mv_selector": mv_selector,
            "active_units": int(on.any(dim=1).sum().item()),
        }
    )
    out.meta["attached_events"] = events
    out.meta["mechanism_summary"] = PR._build_mechanism_summary(out, out.dims[:4])
    return out


def attach_slew_degrade(
    batch: ProcessBatch,
    *,
    start_offset: int = 3,
    dur: int = 12,
    scale: float = 0.25,
    mv_selector: Union[Literal["first_active", "all_active"], int] = "first_active",
    flagged: bool = True,
    on_overlap: Literal["combine", "reject", "overwrite"] = "combine",
) -> ProcessBatch:
    """Attach a reusable `FAULT_SLEW_DEGRADE` `FaultSpec` to any linear or mechanistic `ProcessBatch` (#538).

    Uses the exact same MV port resolution as `attach_supply_cap()` and composes explicitly with
    existing `batch.faults` via `on_overlap` (`'combine'`, `'reject'`, or `'overwrite'`), preserving
    provenance in `batch.meta['attached_events']`.
    """
    if int(dur) < 1:
        raise ValueError(f"dur must be >= 1, got {dur}")
    if not (0.0 < float(scale) <= 1.0):
        raise ValueError(f"scale must lie in (0, 1], got {scale}")
    if on_overlap not in ("combine", "reject", "overwrite"):
        raise ValueError(f"Unsupported on_overlap={on_overlap!r}; expected 'combine', 'reject', or 'overwrite'")

    mv = batch.c["mvm"] > 0
    if isinstance(mv_selector, int) and not isinstance(mv_selector, bool):
        if mv_selector < 0 or mv_selector >= batch.nmv:
            raise IndexError(f"mv_selector={mv_selector} out of range for nmv={batch.nmv}")
        col_mask = torch.zeros_like(mv)
        col_mask[:, mv_selector] = True
        on = mv & col_mask
    elif mv_selector == "first_active":
        on = mv & (mv.long().cumsum(1) == 1)
    elif mv_selector == "all_active":
        on = mv.clone()
    else:
        raise ValueError(f"Unknown mv_selector {mv_selector!r}; expected 'first_active', 'all_active', or int")

    unit_active = on.any(dim=1)
    k0 = (batch.k_first + int(start_offset)).to(dtype=torch.long, device=batch.device)
    new_spec = FaultSpec(
        active=unit_active[:, None],
        kind=torch.full((batch.n, 1), FAULT_SLEW_DEGRADE, dtype=torch.long, device=batch.device),
        row_mask=torch.zeros((batch.n, 1, batch.ncv), dtype=torch.bool, device=batch.device),
        mv_mask=on[:, None, :],
        k0=k0[:, None],
        dur=torch.full((batch.n, 1), int(dur), dtype=torch.long, device=batch.device),
        param=torch.full((batch.n, 1), float(scale), dtype=batch.dtype, device=batch.device),
        flagged=torch.full((batch.n, 1), bool(flagged), dtype=torch.bool, device=batch.device),
    )

    prior_slots = 0
    existing = batch.faults
    if existing is not None and existing.n_slots > 0 and bool(existing.active.any()):
        prior_slots = int(existing.n_slots)
        if on_overlap == "reject":
            raise ValueError(
                f"Refusing to attach slew_degrade on top of existing batch.faults ({prior_slots} slot(s)); "
                "pass on_overlap='combine' or on_overlap='overwrite' explicitly (#538)."
            )
        if on_overlap == "combine":
            merged_faults = FaultSpec.combine([existing.to(batch.device, batch.dtype), new_spec])
        else:
            merged_faults = new_spec
    else:
        merged_faults = new_spec

    out = batch.with_faults(merged_faults)
    events = list(out.meta.get("attached_events", ()))
    events.append(
        {
            "type": "slew_degrade",
            "source": "shared_event:slew_degrade",
            "start_offset": int(start_offset),
            "dur": int(dur),
            "scale": float(scale),
            "mv_selector": mv_selector,
            "flagged": bool(flagged),
            "on_overlap": on_overlap,
            "prior_fault_slots": prior_slots,
            "active_units": int(unit_active.sum().item()),
        }
    )
    out.meta["attached_events"] = events
    out.meta["mechanism_summary"] = PR._build_mechanism_summary(out, out.dims[:4])
    return out


# ----------------------------------------------------------------------
# Exhaustive Declarative Recipe Field Routing & Pre-Branch Validation (#538)
# ----------------------------------------------------------------------
VALID_FIELD_DISPOSITIONS: tuple[str, ...] = (
    "generator",
    "shared_event",
    "task_permission",
    "description_only",
    "rejected",
)

RECIPE_FIELD_ROUTING: dict[str, dict[str, Any]] = {
    "name": {"disposition": "description_only", "supported_kinds": ("prior", "mech"), "has_default": False},
    "kind": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "has_default": False},
    "dims": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "has_default": False},
    "n_units": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "has_default": False},
    "seed": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "default": 0},
    "family": {
        "disposition": "generator",
        "supported_kinds": ("prior",),
        "default": None,
        "hint": "Use `plants` for mechanistic (`kind='mech'`) recipes.",
    },
    "mixture": {
        "disposition": "generator",
        "supported_kinds": ("prior",),
        "default": None,
        "hint": "Use `plants` for mechanistic (`kind='mech'`) recipes.",
    },
    "plants": {
        "disposition": "generator",
        "supported_kinds": ("mech",),
        "default": None,
        "hint": "Use `family` or `mixture` for procedural (`kind='prior'`) recipes.",
    },
    "include_contrib": {
        "disposition": "generator",
        "supported_kinds": ("mech",),
        "default": False,
        "hint": "`include_contrib` applies only to mechanistic (`kind='mech'`) plant registries.",
    },
    "stratified": {
        "disposition": "generator",
        "supported_kinds": ("mech",),
        "default": True,
        "hint": "`stratified` applies only to mechanistic (`kind='mech'`) plant sampling.",
    },
    "scenario": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "has_default": True},
    "task": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "has_default": True},
    "counts_in_overall": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": False},
    "description": {"disposition": "description_only", "supported_kinds": ("prior", "mech"), "default": ""},
    "wiring": {"disposition": "shared_event", "supported_kinds": ("prior", "mech"), "default": None},
}

SCENARIO_FIELD_ROUTING: dict[str, dict[str, Any]] = {
    "faults_prob": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "default": 0.0},
    "exc_p": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "default": PR.EXC_P},
    "quiet": {"disposition": "generator", "supported_kinds": ("prior", "mech"), "default": False},
    "supply_cap": {"disposition": "shared_event", "supported_kinds": ("prior", "mech"), "default": None},
    "slew_degrade": {"disposition": "shared_event", "supported_kinds": ("prior", "mech"), "default": None},
    "require_mechanisms": {
        "disposition": "generator",
        "supported_kinds": ("prior",),
        "default": False,
        "hint": "`require_mechanisms` applies only to procedural (`kind='prior'`) families.",
    },
    "actuator_fault_prob": {
        "disposition": "generator",
        "supported_kinds": ("mech",),
        "default": 0.0,
        "hint": (
            "`scenario.actuator_fault_prob` is a mechanistic-only stochastic actuator fault sampler; "
            "for cross-backend actuator slew degradation use `ScenarioSpec(slew_degrade=SlewDegradeEvent(...))`."
        ),
    },
    "valve_cfg": {
        "disposition": "generator",
        "supported_kinds": ("mech",),
        "default": None,
        "hint": "`scenario.valve_cfg` configures mechanistic valve wear/stick dynamics (`kind='mech'` only).",
    },
}

TASK_FIELD_ROUTING: dict[str, dict[str, Any]] = {
    "obs_version": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": DEFAULT_OBS_VERSION},
    "require_capabilities": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": ()},
    "expose_supply_cap": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": False},
    "narrow_supply_lim": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": False},
    "permute_slots": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": True},
    "blind": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": False},
    "unpaired": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": False},
    "units": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": "normalized"},
    "horizon": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": HORIZON},
    "n_windows": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": 1},
    "nseg": {"disposition": "task_permission", "supported_kinds": ("prior", "mech"), "default": NSEG},
}

RECIPE_FIELD_DECLARATIONS: dict[str, dict[str, dict[str, Any]]] = {
    "SuiteRecipe": RECIPE_FIELD_ROUTING,
    "ScenarioSpec": SCENARIO_FIELD_ROUTING,
    "TaskSpec": TASK_FIELD_ROUTING,
}


def validate_recipe_field_declarations() -> None:
    """Verify via `dataclasses.fields` that every field on SuiteRecipe/ScenarioSpec/TaskSpec has an explicit routing entry (#538)."""
    pairs = (
        ("SuiteRecipe", SuiteRecipe, RECIPE_FIELD_ROUTING),
        ("ScenarioSpec", ScenarioSpec, SCENARIO_FIELD_ROUTING),
        ("TaskSpec", TaskSpec, TASK_FIELD_ROUTING),
    )
    for cls_name, cls_obj, table in pairs:
        actual = {f.name for f in dataclass_fields(cls_obj)}
        declared = set(table.keys())
        missing = sorted(actual - declared)
        extra = sorted(declared - actual)
        if missing or extra:
            raise RuntimeError(
                f"{cls_name} routing table mismatch: missing={missing}, extra={extra}. "
                "Every recipe dataclass field MUST declare a disposition and supported_kinds (#538)."
            )
        for fname, spec in table.items():
            disp = spec.get("disposition")
            if disp not in VALID_FIELD_DISPOSITIONS:
                raise RuntimeError(
                    f"{cls_name}.{fname} has invalid disposition {disp!r}; expected one of {VALID_FIELD_DISPOSITIONS}"
                )
            kinds = tuple(spec.get("supported_kinds", ()))
            if not kinds or any(k not in ("prior", "mech") for k in kinds):
                raise RuntimeError(f"{cls_name}.{fname} has invalid supported_kinds {kinds!r}")


validate_recipe_field_declarations()


def resolve_recipe_fields(recipe: SuiteRecipe) -> dict[str, dict[str, Any]]:
    """Single pre-branch validation pass rejecting any non-default unsupported field for `recipe.kind` (#538)."""
    validate_recipe_field_declarations()
    if recipe.kind not in ("prior", "mech"):
        raise ValueError(f"Unknown SuiteRecipe.kind {recipe.kind!r}; expected 'prior' or 'mech'")

    dispositions: dict[str, dict[str, Any]] = {}

    def _check_group(prefix: str, obj: Any, table: Mapping[str, Mapping[str, Any]], skip: Sequence[str] = ()) -> None:
        for f in dataclass_fields(obj):
            if f.name in skip:
                continue
            spec = table[f.name]
            val = getattr(obj, f.name)
            supported = tuple(spec["supported_kinds"])
            disp = str(spec["disposition"])
            key = f"{prefix}.{f.name}" if prefix else f.name
            is_supported = recipe.kind in supported
            if not is_supported:
                default_val = spec.get("default")
                if val != default_val:
                    hint = spec.get("hint", "")
                    hint_s = f" {hint}" if hint else ""
                    raise ValueError(
                        f"Unsupported field {key!r}={val!r} for backend kind={recipe.kind!r} "
                        f"(supported_kinds={supported}, default={default_val!r}).{hint_s}"
                    )
                dispositions[key] = {
                    "disposition": "not_applicable_default",
                    "declared_disposition": disp,
                    "backend": recipe.kind,
                    "supported_kinds": list(supported),
                    "consumed": False,
                }
            else:
                if disp == "rejected" and val != spec.get("default"):
                    raise ValueError(f"Rejected field {key!r}={val!r} on backend kind={recipe.kind!r}")
                dispositions[key] = {
                    "disposition": disp,
                    "backend": recipe.kind,
                    "supported_kinds": list(supported),
                    "consumed": disp != "description_only",
                }

    _check_group("", recipe, RECIPE_FIELD_ROUTING, skip=("scenario", "task"))
    _check_group("scenario", recipe.scenario, SCENARIO_FIELD_ROUTING)
    _check_group("task", recipe.task, TASK_FIELD_ROUTING)
    return dispositions


def summarize_faults(batch: ProcessBatch, *, horizon: int = HORIZON) -> dict[str, Any]:
    """Summarize materialized `batch.faults` tensor state across kinds, horizon, and sources (#538)."""
    n_units = int(batch.n)
    f = batch.faults
    attached = [ev for ev in batch.meta.get("attached_events", ()) if isinstance(ev, Mapping)]
    shared_slew = [ev for ev in attached if ev.get("type") == "slew_degrade"]
    if f is None or f.n_slots == 0:
        return {
            "has_fault_spec": False,
            "n_slots": 0,
            "total_units": n_units,
            "active_units": 0,
            "in_horizon_units": 0,
            "by_kind": {},
            "slew_degrade_mv_units": 0,
            "slew_degrade_in_horizon_units": 0,
            "shared_events_attached": len(shared_slew),
        }

    act = f.active.bool()  # (B, F)
    k0 = f.k0.long()
    dur = f.dur.long()
    in_hor = act & (k0 < int(horizon)) & ((k0 + dur) > batch.k_first[:, None].to(k0.device))
    by_kind: dict[str, dict[str, int]] = {}
    for kid, kname in enumerate(FAULT_KINDS):
        k_mask = act & (f.kind == kid)
        if bool(k_mask.any()):
            by_kind[kname] = {
                "scheduled_units": int(k_mask.any(dim=1).sum().item()),
                "in_horizon_units": int((in_hor & (f.kind == kid)).any(dim=1).sum().item()),
            }
    slew_mv = act & (f.kind == FAULT_SLEW_DEGRADE) & f.mv_mask.any(dim=-1)
    slew_mv_hor = in_hor & (f.kind == FAULT_SLEW_DEGRADE) & f.mv_mask.any(dim=-1)
    return {
        "has_fault_spec": True,
        "n_slots": int(f.n_slots),
        "total_units": n_units,
        "active_units": int(act.any(dim=1).sum().item()),
        "in_horizon_units": int(in_hor.any(dim=1).sum().item()),
        "by_kind": by_kind,
        "slew_degrade_mv_units": int(slew_mv.any(dim=1).sum().item()),
        "slew_degrade_in_horizon_units": int(slew_mv_hor.any(dim=1).sum().item()),
        "shared_events_attached": len(shared_slew),
    }


def summarize_event_realization(
    batch: ProcessBatch,
    *,
    event_kind: str = "slew_degrade",
    horizon: int = HORIZON,
    triggered_mask: Optional[torch.Tensor] = None,
    outcome_changed_mask: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Separate scheduled, in-horizon, triggered, and physical-outcome-changed counts for an event (#538)."""
    n_units = int(batch.n)
    if event_kind == "supply_cap":
        if batch.cap is None:
            sched_u = torch.zeros(n_units, dtype=torch.bool, device=batch.device)
            hor_u = sched_u.clone()
        else:
            sched_u = batch.cap.active.any(dim=1).bool()
            hor_u = (
                batch.cap.active
                & (batch.cap.k0 < int(horizon))
                & ((batch.cap.k0 + batch.cap.dur) > batch.k_first[:, None].to(batch.cap.k0.device))
            ).any(dim=1).bool()
    elif event_kind in FAULT_KINDS:
        kid = FAULT_KINDS.index(event_kind)
        f = batch.faults
        if f is None or f.n_slots == 0:
            sched_u = torch.zeros(n_units, dtype=torch.bool, device=batch.device)
            hor_u = sched_u.clone()
        else:
            port_mask = f.mv_mask.any(dim=-1) if event_kind in ("stick", "slew_degrade") else f.row_mask.any(dim=-1)
            m = f.active.bool() & (f.kind == kid) & port_mask
            in_hor = m & (f.k0 < int(horizon)) & ((f.k0 + f.dur) > batch.k_first[:, None].to(f.k0.device))
            sched_u = m.any(dim=1)
            hor_u = in_hor.any(dim=1)
    else:
        raise ValueError(f"Unknown event_kind {event_kind!r}; expected 'supply_cap' or one of {FAULT_KINDS}")

    def _norm_mask(mask: Optional[torch.Tensor], label: str) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        t = torch.as_tensor(mask, dtype=torch.bool, device=batch.device)
        if t.ndim != 1 or int(t.shape[0]) != n_units:
            raise ValueError(f"{label} must be a 1D per-unit mask of shape ({n_units},), got {tuple(t.shape)}")
        return t

    trig_u = _norm_mask(triggered_mask, "triggered_mask")
    out_u = _norm_mask(outcome_changed_mask, "outcome_changed_mask")
    sched_n = int(sched_u.sum().item())
    hor_n = int(hor_u.sum().item())
    trig_n = int(trig_u.sum().item()) if trig_u is not None else None
    out_n = int(out_u.sum().item()) if out_u is not None else None

    if sched_n == 0:
        status = "supported_not_scheduled"
    elif out_n is not None and out_n > 0:
        status = "physical_outcome_changed"
    elif trig_n is not None and trig_n > 0:
        status = "triggered_no_outcome_delta" if out_n == 0 else "triggered"
    elif hor_n > 0:
        status = "scheduled_in_horizon_not_triggered"
    else:
        status = "scheduled_outside_horizon"

    return {
        "event_kind": event_kind,
        "status": status,
        "total_units": n_units,
        "scheduled_units": sched_n,
        "in_horizon_units": hor_n,
        "triggered_units": trig_n,
        "outcome_changed_units": out_n,
        "not_scheduled_units": n_units - sched_n,
    }


def _logical_dims_4(dims: Union[str, Sequence[int]], resolved: tuple[int, int, int, int]) -> list[int]:
    if isinstance(dims, str):
        return list(resolved)
    t = tuple(int(x) for x in dims)
    if len(t) == 4:
        return list(t)
    return list(resolved)


def compile_batch(
    recipe: SuiteRecipe,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[list[ProcessBatch], dict[str, Any]]:
    """Resolve once, validate capabilities upfront, and compile a `SuiteRecipe` into `(batches, manifest)`.

    Does NOT mutate global `SUITES`, `MIXTURES`, or `leaderboard_suites()`.
    Manifest explicitly records `requested`, `resolved`, and `realized` views (including logical vs
    storage dims whenever the linear kernel pads unequal `nd != nq`).
    """
    if recipe.n_units < 1:
        raise ValueError(f"SuiteRecipe.n_units must be >= 1, got {recipe.n_units}")
    if recipe.task.horizon < 1:
        raise ValueError(f"TaskSpec.horizon must be >= 1, got {recipe.task.horizon}")
    if recipe.task.n_windows < 1:
        raise ValueError(f"TaskSpec.n_windows must be >= 1, got {recipe.task.n_windows}")
    if recipe.task.n_windows > 1 and recipe.task.horizon != HORIZON:
        raise ValueError(
            f"Multi-window SuiteRecipe (n_windows={recipe.task.n_windows}) requires horizon == {HORIZON} "
            f"because continuation windows advance schedules and periodic/analyzer phases by {HORIZON} steps; "
            f"got horizon={recipe.task.horizon} (#527)."
        )

    profile = get_obs_profile(recipe.task.obs_version)
    req_caps = list(recipe.task.require_capabilities)
    if recipe.task.expose_supply_cap and "mv_feedback" not in req_caps:
        req_caps.append("mv_feedback")
    require_obs_capabilities(profile, req_caps)

    # Single pre-branch declarative routing & validation pass (#538):
    # rejects non-default backend-unsupported fields (e.g. actuator_fault_prob/valve_cfg on 'prior').
    field_dispositions = resolve_recipe_fields(recipe)

    if recipe.kind == "prior":
        if recipe.family is not None and recipe.mixture is not None:
            raise ValueError("Prior SuiteRecipe may specify at most one of `family` or `mixture`")
        logical_dims_t, storage_dims = PR.parse_dims(recipe.dims)
        logical_dims = list(logical_dims_t)
        if recipe.mixture is not None:
            raw_w, norm_w, _ = PR.validate_mixture(recipe.mixture)
            resolved_target: dict[str, Any] = {
                "kind": "prior",
                "mixture": recipe.mixture if isinstance(recipe.mixture, str) else dict(raw_w),
                "normalized_weights": dict(norm_w),
            }
        else:
            fam = "standard_v2" if recipe.family is None else str(recipe.family)
            if fam not in PR.FAMILY_IDS:
                raise ValueError(f"Unknown family {fam!r}; expected one of {PR.FAMILIES}")
            resolved_target = {"kind": "prior", "family": fam, "family_id": int(PR.FAMILY_IDS[fam])}

        b0 = PR.build(
            recipe.n_units,
            seed=recipe.seed,
            dims=logical_dims_t,
            family=recipe.family,
            mixture=recipe.mixture,
            device=device,
            dtype=dtype,
            nseg=recipe.task.nseg,
            permute_slots=recipe.task.permute_slots,
            blind=recipe.task.blind,
            quiet=recipe.scenario.quiet,
            faults=recipe.scenario.faults_prob,
            exc_p=recipe.scenario.exc_p,
            require_mechanisms=recipe.scenario.require_mechanisms,
        )
        batches: list[ProcessBatch] = [b0]
        cur = b0
        for _ in range(1, recipe.task.n_windows):
            cur = PR.next_window(cur)
            batches.append(cur)
    elif recipe.kind == "mech":
        if recipe.plants is None:
            raise ValueError("Mechanistic SuiteRecipe requires `plants`")
        pobjs = MB.pool(recipe.plants, include_contrib=recipe.include_contrib)
        storage_dims = MB._auto_dims(pobjs, recipe.dims)
        logical_dims = _logical_dims_4(recipe.dims, storage_dims)
        resolved_target = {
            "kind": "mech",
            "plants": [p.name for p in pobjs],
            "include_contrib": bool(recipe.include_contrib),
        }
        mech_kw: dict[str, Any] = {}
        if recipe.scenario.valve_cfg is not None:
            mech_kw["valve_cfg"] = dict(recipe.scenario.valve_cfg)
        b0 = MB.build_mech(
            recipe.n_units,
            seed=recipe.seed,
            plants=recipe.plants,
            dims=storage_dims,
            device=device,
            dtype=dtype,
            nseg=recipe.task.nseg,
            permute_slots=recipe.task.permute_slots,
            blind=recipe.task.blind,
            quiet=recipe.scenario.quiet,
            exc_p=recipe.scenario.exc_p,
            include_contrib=recipe.include_contrib,
            stratified=recipe.stratified,
            actuator_fault_prob=recipe.scenario.actuator_fault_prob,
            faults_prob=recipe.scenario.faults_prob,
            **mech_kw,
        )
        batches = [b0]
        cur = b0
        for _ in range(1, recipe.task.n_windows):
            cur = MB.next_mech_window(cur)
            batches.append(cur)
    else:
        raise ValueError(f"Unknown SuiteRecipe.kind {recipe.kind!r}; expected 'prior' or 'mech'")

    if recipe.scenario.supply_cap is not None:
        ev = recipe.scenario.supply_cap
        batches = [
            attach_supply_cap(
                b,
                visible=recipe.task.expose_supply_cap,
                narrow_lim=recipe.task.narrow_supply_lim,
                start_offset=ev.start_offset,
                dur=ev.dur,
                cap_lo=ev.cap_lo,
                cap_hi_ratio=ev.cap_hi_ratio,
                mv_selector=ev.mv_selector,
                allow_overwrite=ev.allow_overwrite,
            )
            for b in batches
        ]

    if recipe.scenario.slew_degrade is not None:
        sd = recipe.scenario.slew_degrade
        batches = [
            attach_slew_degrade(
                b,
                start_offset=sd.start_offset,
                dur=sd.dur,
                scale=sd.scale,
                mv_selector=sd.mv_selector,
                flagged=sd.flagged,
                on_overlap=sd.on_overlap,
            )
            for b in batches
        ]

    batches, per_window_mech, _ = _bind_task_to_batches(
        batches,
        recipe.task,
        override_cap_visibility=(
            recipe.scenario.supply_cap is not None
            or recipe.task.expose_supply_cap
            or recipe.task.narrow_supply_lim
        ),
    )

    if recipe.wiring is not None:
        batches = [compile_wiring_recipe(b, recipe.wiring) for b in batches]

    first_b = batches[0]
    dact_0 = first_b.c["dact"] > 0
    active_dv_ch = int(dact_0[:, : first_b.nd].sum().item()) if first_b.nd > 0 else 0
    active_load_ch = int(dact_0[:, first_b.nd :].sum().item()) if first_b.nq > 0 else 0
    public_dv_rows = int(((first_b.c["dvr"] > 0) & (first_b.c["rowm"] > 0)).sum().item()) if not first_b.blind else 0
    solver_clocks: list[dict[str, Any]] = []
    for g in first_b.mech_groups:
        for pl in g.m.plants:
            sub = max(int(pl.substeps), 1)
            solver_clocks.append(
                {
                    "plant": str(pl.name),
                    "dt_s": float(pl.dt),
                    "substeps": sub,
                    "internal_step_s": float(pl.dt) / float(sub),
                    "guard_mode": str(g.m.guard_mode),
                }
            )
    manifest: dict[str, Any] = {
        "schema": "hflash-compile-manifest/1.0",
        "name": recipe.name,
        "description": recipe.description,
        "counts_in_overall": bool(recipe.counts_in_overall),
        "family_map_version": PR.FAMILY_MAP_VERSION,
        "requested": {
            "kind": recipe.kind,
            "dims": recipe.dims if isinstance(recipe.dims, str) else list(recipe.dims),
            "n_units": int(recipe.n_units),
            "seed": int(recipe.seed),
            "family": recipe.family,
            "mixture": recipe.mixture if not isinstance(recipe.mixture, Mapping) else dict(recipe.mixture),
            "plants": recipe.plants if not isinstance(recipe.plants, (list, tuple)) else list(recipe.plants),
            "scenario": asdict(recipe.scenario),
            "task": asdict(recipe.task),
            **({"wiring": [asdict(ch) for ch in recipe.wiring]} if recipe.wiring is not None else {}),
        },
        "field_dispositions": field_dispositions,
        "resolved": {
            **resolved_target,
            "logical_dims": logical_dims,
            "storage_dims": list(storage_dims),
            "dims_padded": logical_dims != list(storage_dims),
            "obs_version": profile.version,
            "obs_capabilities": dict(profile.capabilities),
            "required_capabilities": list(req_caps),
            "n_windows": len(batches),
        },
        "realized": {
            "n_units": int(first_b.n),
            "dims": list(first_b.dims[:4]),
            "logical_dims": logical_dims,
            "storage_dims": list(storage_dims),
            "active_dv_channels": active_dv_ch,
            "active_load_channels": active_load_ch,
            "public_dv_rows": public_dv_rows,
            "n_windows": len(batches),
            "continuable": [bool(b.continuable) for b in batches],
            "frozen_replay_only": [bool(b.meta.get("frozen_replay_only", False)) for b in batches],
            "attached_events": list(first_b.meta.get("attached_events", ())),
            "fault_summary": summarize_faults(first_b, horizon=recipe.task.horizon),
            "mechanism_summary": per_window_mech[0],
            "window_mechanism_summaries": per_window_mech,
            "solver_clocks": solver_clocks,
            "plant_names": list(first_b.meta.get("plant_names", ())) if "plant_names" in first_b.meta else None,
        },
    }
    return batches, manifest


_TASK_CONTRACT_SCHEMA: str = "hflash-task-contract/1.0"
_TASK_OVERRIDE_FIELDS: frozenset[str] = frozenset(
    {"units", "unpaired", "obs_version", "require_capabilities", "horizon", "steps"}
)
BUILD_ONLY_TASK_FIELDS: tuple[str, ...] = ("permute_slots", "n_windows", "nseg")
EXPERIMENT_MUTABLE_TASK_FIELDS: tuple[str, ...] = (
    "obs_version",
    "require_capabilities",
    "expose_supply_cap",
    "narrow_supply_lim",
    "blind",
    "unpaired",
    "units",
    "horizon",
)


def _bind_task_to_batches(
    batches: Sequence[ProcessBatch],
    task: TaskSpec,
    *,
    prev_task: Optional[TaskSpec] = None,
    override_cap_visibility: bool = True,
) -> tuple[list[ProcessBatch], list[dict[str, Any]], list[str]]:
    """Shared non-mutating task binding used by BOTH `compile_batch()` and `with_experiment_task()` (#534).

    Enforces:
      - Build-only fields (`permute_slots`, `n_windows`, `nseg`) cannot be changed retroactively on
        already-materialized batches (raises `ValueError`).
      - Multi-window horizon guard (`len(batches) > 1 -> task.horizon == HORIZON`).
      - `ObsProfile` capability validation upfront.
      - Non-destructive cloning of every batch updating `blind`, `meta['unpaired']`, and `CapSpec`
        (`expose_obs`, `narrow_lim`) without mutating parent batches or fabricating absent `CapSpec`.
      - Live recomputation of per-window `mechanism_summary` after binding.
    """
    if task.horizon < 1:
        raise ValueError(f"TaskSpec.horizon must be >= 1, got {task.horizon}")
    if len(batches) > 1 and task.horizon != HORIZON:
        raise ValueError(
            f"Multi-window task ({len(batches)} windows) requires horizon == {HORIZON} because "
            f"continuation windows advance schedules and periodic/analyzer phases by {HORIZON} steps; "
            f"got horizon={task.horizon} (#527)."
        )
    if prev_task is not None:
        bad_build: list[str] = []
        for f_name in BUILD_ONLY_TASK_FIELDS:
            if getattr(task, f_name) != getattr(prev_task, f_name):
                bad_build.append(f"{f_name}: {getattr(prev_task, f_name)!r} -> {getattr(task, f_name)!r}")
        if bad_build:
            raise ValueError(
                f"with_experiment_task() cannot retroactively change build-time TaskSpec field(s) "
                f"{bad_build} (supported mutable fields: {EXPERIMENT_MUTABLE_TASK_FIELDS}); "
                "recompile via compile_task(replace(recipe, task=...)) instead (#534)."
            )

    profile = get_obs_profile(task.obs_version)
    req_caps = list(task.require_capabilities)
    if task.expose_supply_cap and "mv_feedback" not in req_caps:
        req_caps.append("mv_feedback")
    require_obs_capabilities(profile, req_caps)

    bound: list[ProcessBatch] = []
    for b in batches:
        new_cap: Optional[CapSpec] = None
        if b.cap is not None:
            if override_cap_visibility:
                exp_t = torch.full((b.n,), bool(task.expose_supply_cap), dtype=torch.bool, device=b.device)
                nar_t = torch.full((b.n,), bool(task.narrow_supply_lim), dtype=torch.bool, device=b.device)
            else:
                exp_t = b.cap.expose_obs.clone()
                nar_t = b.cap.narrow_lim.clone()
            new_cap = CapSpec(
                active=b.cap.active.clone(),
                k0=b.cap.k0.clone(),
                dur=b.cap.dur.clone(),
                cap_lo=b.cap.cap_lo.clone(),
                cap_hi=b.cap.cap_hi.clone(),
                expose_obs=exp_t,
                narrow_lim=nar_t,
            )
        elif task.expose_supply_cap or task.narrow_supply_lim:
            raise ValueError(
                "Cannot enable expose_supply_cap or narrow_supply_lim on a batch without an attached CapSpec; "
                "cannot fabricate actuator curtailment or feedback readback (#534)."
            )
        b_copy = b.with_cap(new_cap)
        b_copy.blind = bool(task.blind)
        b_copy.meta["unpaired"] = bool(task.unpaired)
        if "attached_events" in b_copy.meta and isinstance(b_copy.meta["attached_events"], list):
            updated_events = []
            for ev in b_copy.meta["attached_events"]:
                ev_c = dict(ev)
                if ev_c.get("type") == "supply_cap":
                    ev_c["visible"] = bool(task.expose_supply_cap)
                    ev_c["narrow_lim"] = bool(task.narrow_supply_lim)
                updated_events.append(ev_c)
            b_copy.meta["attached_events"] = updated_events
        bound.append(b_copy)

    per_window_mech = [PR._build_mechanism_summary(b, b.dims[:4], horizon=task.horizon) for b in bound]
    for b, ms in zip(bound, per_window_mech):
        b.meta["mechanism_summary"] = ms
    return bound, per_window_mech, req_caps
_LEGACY_UNKNOWN_TASK_FIELDS: tuple[str, ...] = (
    "obs_version",
    "require_capabilities",
    "expose_supply_cap",
    "narrow_supply_lim",
    "permute_slots",
    "blind",
    "units",
    "horizon",
    "nseg",
)


def _serialize_task_contract(name: str, task: TaskSpec, *, counts_in_overall: bool) -> dict[str, Any]:
    td = asdict(task)
    td["require_capabilities"] = list(task.require_capabilities)
    return {
        "schema": _TASK_CONTRACT_SCHEMA,
        "name": str(name),
        "counts_in_overall": bool(counts_in_overall),
        "task": td,
    }


def _deserialize_task_contract(raw: Mapping[str, Any]) -> tuple[str, TaskSpec, bool]:
    schema = raw.get("schema")
    if schema != _TASK_CONTRACT_SCHEMA:
        raise ValueError(f"Unsupported task_contract schema {schema!r}; expected {_TASK_CONTRACT_SCHEMA!r}")
    td = raw.get("task")
    if not isinstance(td, Mapping):
        raise ValueError("Corrupt task_contract: missing 'task' mapping")
    task = TaskSpec(
        obs_version=str(td["obs_version"]),  # type: ignore[arg-type]
        require_capabilities=tuple(str(c) for c in td.get("require_capabilities", ())),
        expose_supply_cap=bool(td.get("expose_supply_cap", False)),
        narrow_supply_lim=bool(td.get("narrow_supply_lim", False)),
        permute_slots=bool(td.get("permute_slots", True)),
        blind=bool(td.get("blind", False)),
        unpaired=bool(td.get("unpaired", False)),
        units=str(td.get("units", "normalized")),  # type: ignore[arg-type]
        horizon=int(td.get("horizon", HORIZON)),
        n_windows=int(td.get("n_windows", 1)),
        nseg=int(td.get("nseg", NSEG)),
    )
    return str(raw.get("name", "loaded-task")), task, bool(raw.get("counts_in_overall", False))


@dataclass(frozen=True)
class CompiledTask:
    """Immutable compiled Plant + Scenario + Task executable contract (#527).

    Binds one immutable `TaskSpec` across `PublicRunner` (`run`), `VecEnv` (`make_vec`),
    `SinglePlantEnv` (`make`), and self-contained `.npz` persistence (`freeze` / `load_task`),
    rejecting conflicting consumer overrides rather than silently widening permissions or horizon.
    """

    name: str
    task: TaskSpec
    batches: tuple[ProcessBatch, ...]
    manifest: Mapping[str, Any]
    sha256: Optional[str] = None
    source_path: Optional[Path] = None
    legacy_bare_pack: bool = False
    unknown_fields: tuple[str, ...] = ()

    def _validate_overrides(self, overrides: Mapping[str, Any]) -> None:
        unknown_kw = sorted(set(overrides.keys()) - _TASK_OVERRIDE_FIELDS)
        if unknown_kw:
            raise TypeError(f"Unexpected keyword argument(s) {unknown_kw} for CompiledTask consumer")
        conflicts: list[str] = []
        for k, v in overrides.items():
            if v is None:
                continue
            if k in ("horizon", "steps"):
                if int(v) != int(self.task.horizon):
                    conflicts.append(f"{k}={v!r} != bound horizon={self.task.horizon!r}")
            elif k == "require_capabilities":
                req_t = tuple(str(c) for c in v)
                if req_t != tuple(self.task.require_capabilities):
                    conflicts.append(f"require_capabilities={req_t!r} != bound {self.task.require_capabilities!r}")
            elif k == "unpaired":
                if bool(v) != bool(self.task.unpaired):
                    conflicts.append(f"unpaired={bool(v)!r} != bound unpaired={self.task.unpaired!r}")
            elif k == "units":
                if str(v) != str(self.task.units):
                    conflicts.append(f"units={v!r} != bound units={self.task.units!r}")
            elif k == "obs_version":
                if str(v) != str(self.task.obs_version):
                    conflicts.append(f"obs_version={v!r} != bound obs_version={self.task.obs_version!r}")
        if conflicts:
            raise ValueError(
                f"Conflicting task override(s) for CompiledTask {self.name!r}: {'; '.join(conflicts)}. "
                "Do not silently override a compiled task contract; call with_experiment_task(...) to derive "
                "an explicitly unscored diagnostic variant (#527)."
            )

    def run(
        self,
        controller: Any,
        *,
        privileged: bool = False,
        calm: bool = False,
        trace_indices: Optional[Sequence[int]] = None,
        **overrides: Any,
    ):
        """Run `controller` through `PublicRunner` (or `PrivilegedRunner`) using this task's exact bound contract."""
        from hflash.bench.runner import PrivilegedRunner, PublicRunner

        self._validate_overrides(overrides)
        if len(self.batches) > 1 and self.task.horizon != HORIZON:
            raise ValueError(
                f"Multi-window CompiledTask {self.name!r} ({len(self.batches)} windows) requires horizon == {HORIZON}, "
                f"got {self.task.horizon} (#527)."
            )
        runner_cls = PrivilegedRunner if privileged else PublicRunner
        runner = runner_cls(
            units=self.task.units,
            unpaired=self.task.unpaired,
            obs_version=self.task.obs_version,
            require_capabilities=self.task.require_capabilities,
            strict_window_horizon=True,
            calm=calm,
        )
        result = runner.run(self.batches, controller, steps=self.task.horizon, trace_indices=trace_indices)
        if result.task_audit is not None:
            result.task_audit["task_name"] = self.name
            result.task_audit["counts_in_overall"] = bool(self.manifest.get("counts_in_overall", False))
            result.task_audit["frozen_sha256"] = self.sha256
            result.task_audit["legacy_bare_pack"] = bool(self.legacy_bare_pack)
            result.task_audit["unknown_fields"] = list(self.unknown_fields)
        return result

    def make_vec(
        self,
        *,
        window: Optional[int] = None,
        tensors: bool = False,
        obs_mode: Literal["dict", "flat"] = "dict",
        reward_mode: Literal["huber", "cost", "outside"] = "huber",
        guard_mode: Literal["adaptive", "static_guarded", "fixed"] = "adaptive",
        calm: bool = False,
        autoreset: bool = False,
        **overrides: Any,
    ):
        """Construct a `VecEnv` bound strictly to this task's windows, `obs_version`, `units`, `unpaired`, and `horizon`.

        By default (`window=None`), passes the full compiled multi-window sequence `self.batches` so
        `env.resume_next_window()` consumes the exact pre-compiled next window (with scenario attachments
        intact on both native and frozen replay tasks; #534). Passing an explicit `window=i` binds a
        single-window view that rejects advancing past window `i`.
        """
        from hflash.envs.vec_env import VecEnv

        self._validate_overrides(overrides)
        if window is None:
            win_seq = self.batches
            b_ref = self.batches[0]
        else:
            if window < 0 or window >= len(self.batches):
                raise IndexError(f"window={window} out of range for CompiledTask with {len(self.batches)} window(s)")
            win_seq = (self.batches[window],)
            b_ref = self.batches[window]
        return VecEnv(
            win_seq,
            device=b_ref.device,
            dtype=b_ref.dtype,
            tensors=tensors,
            obs_mode=obs_mode,
            obs_version=self.task.obs_version,
            require_capabilities=self.task.require_capabilities,
            reward_mode=reward_mode,
            units=self.task.units,
            horizon=self.task.horizon,
            unpaired=self.task.unpaired,
            guard_mode=guard_mode,
            calm=calm,
            autoreset=autoreset,
        )

    def make(
        self,
        *,
        unit: int = 0,
        window: int = 0,
        obs_mode: Literal["dict", "flat"] = "dict",
        reward_mode: Literal["huber", "cost", "outside"] = "huber",
        guard_mode: Literal["adaptive", "static_guarded", "fixed"] = "adaptive",
        calm: bool = False,
        **overrides: Any,
    ):
        """Construct a `SinglePlantEnv` for `unit` bound strictly to this task's contract."""
        from hflash.envs.single_env import SinglePlantEnv

        self._validate_overrides(overrides)
        if window < 0 or window >= len(self.batches):
            raise IndexError(f"window={window} out of range for CompiledTask with {len(self.batches)} window(s)")
        b_win = self.batches[window].select_units([unit])
        return SinglePlantEnv(
            b_win,
            units=self.task.units,
            obs_mode=obs_mode,
            obs_version=self.task.obs_version,
            require_capabilities=self.task.require_capabilities,
            reward_mode=reward_mode,
            horizon=self.task.horizon,
            device=b_win.device,
            dtype=b_win.dtype,
            unpaired=self.task.unpaired,
            guard_mode=guard_mode,
            calm=calm,
        )

    def with_experiment_task(self, new_task: TaskSpec, *, name: Optional[str] = None) -> "CompiledTask":
        """Derive an explicitly unscored (`counts_in_overall=False`) experimental variant via shared task binding (#534).

        Rebinds runtime/information-rights fields (`obs_version`, `require_capabilities`, `expose_supply_cap`,
        `narrow_supply_lim`, `blind`, `unpaired`, `units`, `horizon`) onto non-mutating clones of `self.batches`
        and updates `requested`/`resolved`/`realized` manifest views coherently. Rejects retroactive changes to
        build-only fields (`permute_slots`, `n_windows`, `nseg`) or fabricating `expose_supply_cap` without a `CapSpec`.
        """
        new_batches, per_window_mech, req_caps = _bind_task_to_batches(
            self.batches,
            new_task,
            prev_task=self.task,
        )
        profile = get_obs_profile(new_task.obs_version)
        first_b = new_batches[0]
        public_dv_rows = (
            int(((first_b.c["dvr"] > 0) & (first_b.c["rowm"] > 0)).sum().item()) if not first_b.blind else 0
        )

        new_name = name or f"{self.name}-experiment"
        new_manifest: dict[str, Any] = {
            k: (dict(v) if isinstance(v, Mapping) else v) for k, v in self.manifest.items()
        }
        new_manifest["name"] = new_name
        new_manifest["counts_in_overall"] = False
        new_manifest["derived_from"] = self.name
        req_m = dict(new_manifest.get("requested") or {})
        req_m["task"] = asdict(new_task)
        new_manifest["requested"] = req_m
        res_m = dict(new_manifest.get("resolved") or {})
        res_m["obs_version"] = profile.version
        res_m["obs_capabilities"] = dict(profile.capabilities)
        res_m["required_capabilities"] = list(req_caps)
        new_manifest["resolved"] = res_m
        real_m = dict(new_manifest.get("realized") or {})
        real_m["public_dv_rows"] = public_dv_rows
        real_m["attached_events"] = list(first_b.meta.get("attached_events", ()))
        real_m["mechanism_summary"] = per_window_mech[0]
        real_m["window_mechanism_summaries"] = per_window_mech
        new_manifest["realized"] = real_m
        return CompiledTask(
            name=new_name,
            task=new_task,
            batches=tuple(new_batches),
            manifest=new_manifest,
            sha256=None,
            source_path=None,
            legacy_bare_pack=False,
            unknown_fields=(),
        )

    def freeze_with_record(
        self,
        path: Union[str, Path],
        *,
        use_mech_builder: bool = True,
    ) -> tuple[Path, dict[str, Any]]:
        """Freeze batches + bound immutable `TaskSpec` contract into a single verified `.npz` archive."""
        from hflash.bench.pack import freeze_pack

        p = Path(path)
        meta_payload = {
            "task_contract": _serialize_task_contract(
                self.name,
                self.task,
                counts_in_overall=bool(self.manifest.get("counts_in_overall", False)),
            ),
            "compile_manifest": dict(self.manifest),
        }
        rec = freeze_pack(
            list(self.batches),
            p,
            suite_name=self.name,
            meta=meta_payload,
            use_mech_builder=use_mech_builder,
        )
        return p, rec

    def freeze(self, path: Union[str, Path], *, use_mech_builder: bool = True) -> Path:
        """Freeze batches + bound `TaskSpec` contract to `path` and return `Path` for direct `load_task(job.freeze(path))`."""
        p, _ = self.freeze_with_record(path, use_mech_builder=use_mech_builder)
        return p


def compile_task(
    recipe: SuiteRecipe,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> CompiledTask:
    """Compile a `SuiteRecipe` into an immutable, self-enforcing `CompiledTask` (#527)."""
    batches, manifest = compile_batch(recipe, device=device, dtype=dtype)
    return CompiledTask(
        name=recipe.name,
        task=recipe.task,
        batches=tuple(batches),
        manifest=manifest,
    )


def load_task(
    path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
    expected_sha256: Optional[str] = None,
    plant_registry: Optional[Mapping[str, Union[Callable[[], Plant], Plant]]] = None,
    include_contrib: bool = True,
    allow_registry_override: bool = False,
) -> CompiledTask:
    """Load a frozen `.npz` archive back into a `CompiledTask`, restoring its bound `TaskSpec` contract (#527).

    Legacy bare packs without an embedded `task_contract` remain readable under legacy defaults
    with `legacy_bare_pack=True` and explicit `unknown_fields` disclosure.
    """
    from hflash.bench.pack import sha256_file, thaw_pack

    p = Path(path)
    batches, header = thaw_pack(
        p,
        device=device,
        expected_sha256=expected_sha256,
        plant_registry=plant_registry,
        include_contrib=include_contrib,
        allow_registry_override=allow_registry_override,
    )
    digest = sha256_file(p)
    hdr_meta = header.get("meta") if isinstance(header.get("meta"), Mapping) else {}
    contract = hdr_meta.get("task_contract") if isinstance(hdr_meta, Mapping) else None

    if isinstance(contract, Mapping):
        name, task, counts_in_overall = _deserialize_task_contract(contract)
        profile = get_obs_profile(task.obs_version)
        req_caps = list(task.require_capabilities)
        if task.expose_supply_cap and "mv_feedback" not in req_caps:
            req_caps.append("mv_feedback")
        require_obs_capabilities(profile, req_caps)
        manifest = dict(hdr_meta.get("compile_manifest") or {})
        manifest["counts_in_overall"] = counts_in_overall
        manifest["loaded_sha256"] = digest
        manifest["legacy_bare_pack"] = False
        manifest["unknown_fields"] = []
        return CompiledTask(
            name=name,
            task=task,
            batches=tuple(batches),
            manifest=manifest,
            sha256=digest,
            source_path=p,
            legacy_bare_pack=False,
            unknown_fields=(),
        )

    # Legacy bare pack without embedded task_contract: preserve legacy defaults and mark unrecoverable fields unknown
    inferred_unpaired = bool(any(b.meta.get("unpaired", False) for b in batches))
    legacy_task = TaskSpec(
        obs_version=DEFAULT_OBS_VERSION,
        unpaired=inferred_unpaired,
        units="normalized",
        horizon=HORIZON,
        n_windows=len(batches),
    )
    legacy_name = str(header.get("suite") or p.stem)
    manifest = {
        "schema": "hflash-compile-manifest/1.0",
        "name": legacy_name,
        "counts_in_overall": False,
        "loaded_sha256": digest,
        "legacy_bare_pack": True,
        "unknown_fields": list(_LEGACY_UNKNOWN_TASK_FIELDS),
        "realized": {
            "n_units": int(batches[0].n),
            "dims": list(batches[0].dims[:4]),
            "n_windows": len(batches),
            "continuable": [bool(b.continuable) for b in batches],
            "frozen_replay_only": [bool(b.meta.get("frozen_replay_only", False)) for b in batches],
        },
    }
    return CompiledTask(
        name=legacy_name,
        task=legacy_task,
        batches=tuple(batches),
        manifest=manifest,
        sha256=digest,
        source_path=p,
        legacy_bare_pack=True,
        unknown_fields=_LEGACY_UNKNOWN_TASK_FIELDS,
    )


SUITE_FIELD_CATEGORIES: dict[str, str] = {
    "name": "identity",
    "description": "display_only",
    "dims": "dims_split",  # dims[:2] -> geometry_ports; dims[2:4] -> logical_dims
    "n_units": "geometry_ports",
    "seed": "geometry_ports",
    "families": "geometry_ports",
    "prior_family": "geometry_ports",
    "mech_regime": "geometry_ports",
    "n_windows": "task_clock",
    "steps_per_window": "task_clock",
    "permuted": "control_permissions",
    "unpaired": "control_permissions",
    "counts_in_overall": "scoring_and_aggregation",
    "ablation_of": "scoring_and_aggregation",
    "version": "scoring_and_aggregation",
    "track": "scoring_and_aggregation",
    "license_tier": "governance_metadata",
}

PLANT_FIELD_CATEGORIES: dict[str, str] = {
    "domain": "display_only",
    "regime_tags": "display_only",
    "description": "display_only",
    "summary": "display_only",
    "summary_zh": "display_only",
    "summary_en": "display_only",
    "summary_ja": "display_only",
    "diagram": "display_only",
    "schematic": "display_only",
    "svg": "display_only",
    "title": "display_only",
    "label": "display_only",
    "license": "governance_metadata",
    "nx": "geometry_ports",
    "nmv": "geometry_ports",
    "ncv": "geometry_ports",
    "ny": "geometry_ports",
    "is_dae": "geometry_ports",
    "has_trip": "geometry_ports",
    "nd": "logical_dims",
    "nq": "logical_dims",
    "dt": "task_clock",
    "substeps": "task_clock",
    "split": "split_membership",
    "heldout": "split_membership",
    "suite": "split_membership",
}

CATEGORY_RETEST_SCOPES: dict[str, tuple[str, ...]] = {
    "display_only": (),
    "identity": ("suite_identity",),
    "governance_metadata": ("license_gating",),
    "geometry_ports": ("geometry_and_ports", "suite_execution"),
    "logical_dims": ("logical_disturbance_dims", "suite_execution"),
    "task_clock": ("task_clock_and_horizon", "suite_execution"),
    "control_permissions": ("control_permissions_and_pairing", "suite_execution"),
    "obs_schema_and_units": ("obs_schema_and_units", "model_input_compatibility"),
    "scoring_and_aggregation": ("scoring_and_aggregation", "leaderboard_aggregation"),
    "split_membership": ("split_integrity", "train_pool_membership"),
    "train_pools": ("train_pool_membership",),
    "unknown": ("manual_review_unknown_field",),
}

CATALOG_FIELD_OWNERSHIP: dict[str, Any] = {
    "suite_fields": dict(SUITE_FIELD_CATEGORIES),
    "plant_fields": dict(PLANT_FIELD_CATEGORIES),
    "retest_scopes": {k: list(v) for k, v in CATEGORY_RETEST_SCOPES.items()},
    "display_only_sections": ["bench_suites.notes"],
}

_SHARED_REF_ALIGN_FIELDS: tuple[str, ...] = (
    "dims",
    "n_units",
    "n_windows",
    "steps_per_window",
    "seed",
    "prior_family",
    "families",
    "mech_regime",
    "permuted",
    "version",
)

_REF_REBUILD_CATEGORIES: frozenset[str] = frozenset(
    {"geometry_ports", "logical_dims", "task_clock"}
)


def catalog_snapshot() -> dict[str, Any]:
    """Return a single-source-of-truth read-only snapshot of live hflash registries (#522, #536)."""
    from hflash.bench.loss import HUBER_DELTA, MOVE_WEIGHT, ZONE_WEIGHT
    from hflash.bench.scale import BENCH_VERSION, NON_CAUSAL_ANCHORS, SCORECARD_SCHEMA
    from hflash.bench.suites import MECH_DEV_FAMILIES, SUITES as BENCH_SUITES, leaderboard_suites
    from hflash.core.types import L_FAIL
    from hflash.envs.single_env import ENV_ALIASES
    from hflash.plants.registry import REGISTRY

    train_plants = sorted(name for name, info in REGISTRY.items() if info.split == "train")
    eval_plants = sorted(name for name, info in REGISTRY.items() if info.split == "eval")
    by_suite: dict[str, list[str]] = {}
    plant_specs: dict[str, dict[str, Any]] = {}
    for name in sorted(REGISTRY):
        info = REGISTRY[name]
        by_suite.setdefault(info.suite, []).append(name)
        plant_specs[name] = {
            "suite": str(info.suite),
            "split": str(info.split),
            "heldout": bool(info.heldout),
            "has_trip": bool(info.has_trip),
            "nx": int(info.nx),
            "nmv": int(info.nmv),
            "ncv": int(info.ncv),
            "nd": int(info.nd),
            "nq": int(info.nq),
            "ny": int(info.ny),
            "dt": float(info.dt),
            "is_dae": bool(info.is_dae),
            "license": str(info.license),
            "domain": str(info.domain),
            "regime_tags": list(info.regime_tags),
        }
    by_suite = {k: sorted(v) for k, v in sorted(by_suite.items())}

    mixtures_info: dict[str, Any] = {}
    all_fam_set = set(PR.FAMILIES)
    for m_name, weights in PR.MIXTURES.items():
        active = sorted(k for k, v in weights.items() if float(v) > 0.0)
        mixtures_info[m_name] = {
            "weights": {str(k): float(v) for k, v in weights.items()},
            "active_families": active,
            "active_count": len(active),
            "unused_families": sorted(all_fam_set - set(active)),
        }

    lb = leaderboard_suites()
    diag_only = [s.name for s in BENCH_SUITES.values() if s.name not in lb]
    dev_suites = [s.name for s in BENCH_SUITES.values() if s.name == "mech-dev"]
    eval_suites = [s.name for s in BENCH_SUITES.values() if s.name != "mech-dev"]
    return {
        "schema": "hflash-catalog-snapshot/2.0",
        "mech_plants": {
            "total": len(REGISTRY),
            "train_count": len(train_plants),
            "eval_count": len(eval_plants),
            "train": train_plants,
            "eval": eval_plants,
            "dev": list(MECH_DEV_FAMILIES),
            "by_suite": by_suite,
            "specs": plant_specs,
        },
        "linear_families": {
            "count": len(PR.FAMILIES),
            "names": list(PR.FAMILIES),
            "family_map_version": PR.FAMILY_MAP_VERSION,
            "family_id_map": dict(PR.LEGACY_FAMILY_ID_MAP),
        },
        "mixtures": mixtures_info,
        "bench_suites": {
            "registered_count": len(BENCH_SUITES),
            "registered": list(BENCH_SUITES.keys()),
            "leaderboard_count": len(lb),
            "leaderboard": lb,
            "diagnostic_only": diag_only,
            "roles": {
                "dev": dev_suites,
                "eval": eval_suites,
                "leaderboard": lb,
                "diagnostic": diag_only,
            },
            "default_counts_in_overall": False,
            "specs": {name: spec.to_dict() for name, spec in BENCH_SUITES.items()},
            "notes": {
                "cascade-2rate": "metadata-only two-rate tag; standard PublicRunner does not schedule cascade tiers",
            },
        },
        "env_aliases": {
            "count": len(ENV_ALIASES),
            "aliases": dict(ENV_ALIASES),
        },
        "obs_profiles": {
            ver: {
                "num_keys": len(prof.keys),
                "keys": list(prof.keys),
                "capabilities": dict(prof.capabilities),
                "units": ["normalized", "physical"],
            }
            for ver, prof in OBS_PROFILES.items()
        },
        "scoring": {
            "bench_version": str(BENCH_VERSION),
            "scorecard_schema": str(SCORECARD_SCHEMA),
            "l_fail": float(L_FAIL),
            "huber_delta": float(HUBER_DELTA),
            "zone_weight": float(ZONE_WEIGHT),
            "move_weight": float(MOVE_WEIGHT),
            "tau_floor_ratio": 0.1,
            "negative_floor": "smooth_tanh_100",
            "default_counts_in_overall": False,
            "non_causal_anchors": sorted(NON_CAUSAL_ANCHORS),
        },
    }


def _diff_ordered_ids(old_seq: Sequence[str], new_seq: Sequence[str]) -> dict[str, Any]:
    old_list = [str(x) for x in old_seq]
    new_list = [str(x) for x in new_seq]
    old_set, new_set = set(old_list), set(new_list)
    added = sorted(new_set - old_set)
    removed = sorted(old_set - new_set)
    common = old_set & new_set
    old_common = [x for x in old_list if x in common]
    new_common = [x for x in new_list if x in common]
    reordered = old_common != new_common
    return {
        "added": added,
        "removed": removed,
        "reordered": reordered,
        "changed": old_list != new_list,
    }


def _classify_runtime_files(changed_files: Sequence[str]) -> dict[str, Any]:
    """Build targeted trajectory-replay advisory for runtime/equation code edits without blanket hashing."""
    runtime_prefixes = (
        "hflash/engine/",
        "hflash/core/",
        "hflash/plants/",
        "hflash/bench/loss.py",
        "hflash/bench/runner.py",
        "hflash/bench/scale.py",
        "hflash/protocol/obs.py",
    )
    touched: list[str] = []
    narrow_hints: set[str] = set()
    for raw in changed_files:
        p = str(raw).strip().replace("\\", "/")
        if not p or not p.endswith(".py"):
            continue
        if any(p == pref or p.startswith(pref) for pref in runtime_prefixes):
            touched.append(p)
            if p.startswith("hflash/engine/") or p.startswith("hflash/core/linear_kernel.py"):
                narrow_hints.add("solver_or_kernel: run hflash.bench check + targeted linear/mech trajectory replay")
            elif p.startswith("hflash/plants/pretrain_suite"):
                narrow_hints.add("pretrain_suite: replay modified pretrain plants (does not invalidate eval leaderboard)")
            elif p.startswith("hflash/plants/core_suite"):
                narrow_hints.add("core_suite: replay modified core plants & check mech-dev / mech-heldout trajectories")
            elif p.startswith("hflash/plants/modern_suite"):
                narrow_hints.add("modern_suite: replay modified modern plants & check mech-dev / mech-heldout trajectories")
            elif p.startswith("hflash/plants/contrib_suite"):
                narrow_hints.add("contrib_suite: replay modified industrial plants & check mech-industrial trajectories")
            elif p.startswith("hflash/plants/prior.py"):
                narrow_hints.add("linear_prior: replay affected procedural families & check synth/shift/fault suites")
            elif p.startswith("hflash/bench/"):
                narrow_hints.add("bench_scoring: verify WindowScoreAccumulator / PublicRunner trajectory parity")
            elif p.startswith("hflash/protocol/obs.py"):
                narrow_hints.add("obs_protocol: verify v1/v2/v3 obs schema & physical/normalized unit parity")
    return {
        "required": bool(touched),
        "changed_runtime_files": sorted(set(touched)),
        "targeted_hints": sorted(narrow_hints),
        "note": (
            "Catalog diff checks declarative metadata, splits, tasks, obs schemas, and scoring contracts only; "
            "solver or equation edits with an unchanged catalog still require real trajectory replay."
        ),
    }


def diff_catalog_snapshots(
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    *,
    consumer_suites: Optional[Mapping[str, Sequence[str]]] = None,
    changed_files: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compare two `catalog_snapshot()` records to audit backward-compatibility & merge impact (#532, #536).

    Design invariants:
      - Compares membership and order separately across train, dev, eval, diagnostic, leaderboard,
        and any externally supplied consumer checklists (`consumer_suites`, keeping `hflash` free of `aio`).
      - Separates `display_only` fields (descriptions, notes, translations, diagrams) from semantic
        fields (`geometry_ports`, `logical_dims`, `task_clock`, `control_permissions`,
        `obs_schema_and_units`, `scoring_and_aggregation`, `split_membership`).
      - Distinguishes `refs_rebuild_needed` (reference-owning suites) from `refs_reverify_needed`
        (shared-reference dependents like `unpaired-12x5 -> synth-12x5` or split-boundary moves).
      - Reports missing/uncomparable fields in legacy snapshots explicitly as `unknown` ("无法判断"),
        never silently as zero impact.
    """
    unknown_assessments: list[dict[str, Any]] = []
    display_only_changes: list[dict[str, Any]] = []
    semantic_changes: list[dict[str, Any]] = []
    retest_scopes: set[str] = set()
    assessment_status: dict[str, str] = {}

    def _mark_unknown(domain: str, field_path: str, reason: str, message: str) -> None:
        unknown_assessments.append(
            {
                "domain": domain,
                "field": field_path,
                "status": "unknown",
                "reason": reason,
                "message": message,
            }
        )
        if assessment_status.get(domain) != "known_changed":
            assessment_status[domain] = "unknown"

    def _record_semantic(
        entity: str,
        field_name: str,
        category: str,
        old_val: Any,
        new_val: Any,
        *,
        domain: str,
    ) -> None:
        semantic_changes.append(
            {
                "entity": entity,
                "field": field_name,
                "category": category,
                "domain": domain,
                "old": old_val,
                "new": new_val,
                "retest_scopes": list(CATEGORY_RETEST_SCOPES.get(category, ("manual_review_unknown_field",))),
            }
        )
        retest_scopes.update(CATEGORY_RETEST_SCOPES.get(category, ("manual_review_unknown_field",)))
        assessment_status[domain] = "known_changed"

    # ------------------------------------------------------------------
    # 1. Mechanistic plants: train / eval / dev / by_suite + per-plant specs
    # ------------------------------------------------------------------
    old_mp = old.get("mech_plants") if isinstance(old.get("mech_plants"), Mapping) else None
    new_mp = new.get("mech_plants") if isinstance(new.get("mech_plants"), Mapping) else None
    mech_comparable = (
        old_mp is not None
        and new_mp is not None
        and isinstance(old_mp.get("train"), Sequence)
        and isinstance(old_mp.get("eval"), Sequence)
        and isinstance(new_mp.get("train"), Sequence)
        and isinstance(new_mp.get("eval"), Sequence)
    )
    added_plants: list[str] = []
    removed_plants: list[str] = []
    moved_plants: list[dict[str, str]] = []
    moved_plant_ids: set[str] = set()
    mech_role_diffs: dict[str, Any] = {}
    plant_semantic_changes: dict[str, list[dict[str, Any]]] = {}
    mech_train_pool_changed = False

    if not mech_comparable:
        _mark_unknown(
            "splits",
            "mech_plants.train/eval",
            "missing_section",
            "Unable to assess mechanistic train/eval split membership (missing in snapshot; 无法判断).",
        )
        _mark_unknown(
            "train_pools",
            "mech_plants.train",
            "missing_section",
            "Unable to assess mechanistic train pool (missing in snapshot; 无法判断).",
        )
    else:
        old_train = [str(x) for x in old_mp["train"]]
        new_train = [str(x) for x in new_mp["train"]]
        old_eval = [str(x) for x in old_mp["eval"]]
        new_eval = [str(x) for x in new_mp["eval"]]
        old_all = set(old_train) | set(old_eval)
        new_all = set(new_train) | set(new_eval)
        added_plants = sorted(new_all - old_all)
        removed_plants = sorted(old_all - new_all)

        train_diff = _diff_ordered_ids(old_train, new_train)
        eval_diff = _diff_ordered_ids(old_eval, new_eval)
        mech_role_diffs["train"] = train_diff
        mech_role_diffs["eval"] = eval_diff

        old_split_map = {p: "train" for p in old_train}
        old_split_map.update({p: "eval" for p in old_eval})
        new_split_map = {p: "train" for p in new_train}
        new_split_map.update({p: "eval" for p in new_eval})
        for p in sorted(old_all & new_all):
            if old_split_map[p] != new_split_map[p]:
                moved_plants.append({"id": p, "from": old_split_map[p], "to": new_split_map[p]})
                moved_plant_ids.add(p)
                _record_semantic(
                    f"mech_plant:{p}",
                    "split",
                    "split_membership",
                    old_split_map[p],
                    new_split_map[p],
                    domain="splits",
                )

        # Dev mechanistic set (prefer mech_plants.dev, fall back to bench_suites.specs['mech-dev'].families)
        def _get_mech_dev(snap_obj: Mapping[str, Any], mp_obj: Mapping[str, Any]) -> Optional[list[str]]:
            if isinstance(mp_obj.get("dev"), Sequence):
                return [str(x) for x in mp_obj["dev"]]
            bs_obj = snap_obj.get("bench_suites")
            if isinstance(bs_obj, Mapping):
                sp = bs_obj.get("specs")
                if isinstance(sp, Mapping) and isinstance(sp.get("mech-dev"), Mapping):
                    fams = sp["mech-dev"].get("families")
                    if isinstance(fams, Sequence):
                        return [str(x) for x in fams]
            return None

        old_dev = _get_mech_dev(old, old_mp)
        new_dev = _get_mech_dev(new, new_mp)
        if old_dev is not None and new_dev is not None:
            dev_diff = _diff_ordered_ids(old_dev, new_dev)
            mech_role_diffs["dev"] = dev_diff
            if dev_diff["changed"]:
                _record_semantic("mech_plants:dev", "members", "split_membership", old_dev, new_dev, domain="splits")
        else:
            _mark_unknown(
                "splits",
                "mech_plants.dev",
                "missing_field",
                "Unable to assess mech-dev plant list (missing in snapshot; 无法判断).",
            )

        # by_suite membership and order
        old_bs_map = old_mp.get("by_suite") if isinstance(old_mp.get("by_suite"), Mapping) else None
        new_bs_map = new_mp.get("by_suite") if isinstance(new_mp.get("by_suite"), Mapping) else None
        if old_bs_map is not None and new_bs_map is not None:
            by_suite_diffs: dict[str, Any] = {}
            for sname in sorted(set(old_bs_map) | set(new_bs_map)):
                d_s = _diff_ordered_ids(old_bs_map.get(sname, ()), new_bs_map.get(sname, ()))
                if d_s["changed"]:
                    by_suite_diffs[sname] = d_s
            mech_role_diffs["by_suite"] = by_suite_diffs
        else:
            _mark_unknown(
                "splits",
                "mech_plants.by_suite",
                "missing_field",
                "Unable to assess mech_plants.by_suite grouping (missing in snapshot; 无法判断).",
            )

        if train_diff["changed"]:
            mech_train_pool_changed = True
            _record_semantic(
                "train_pool:mech_train",
                "members",
                "train_pools",
                {"removed": train_diff["removed"], "reordered": train_diff["reordered"]},
                {"added": train_diff["added"], "reordered": train_diff["reordered"]},
                domain="train_pools",
            )
        if eval_diff["changed"]:
            _record_semantic(
                "eval_pool:mech_eval",
                "members",
                "split_membership",
                {"removed": eval_diff["removed"], "reordered": eval_diff["reordered"]},
                {"added": eval_diff["added"], "reordered": eval_diff["reordered"]},
                domain="splits",
            )
        if assessment_status.get("splits") is None:
            assessment_status["splits"] = "known_unchanged"

        # Per-plant static physics metadata (`mech_plants.specs`, introduced in schema 2.0)
        old_pspecs = old_mp.get("specs") if isinstance(old_mp.get("specs"), Mapping) else None
        new_pspecs = new_mp.get("specs") if isinstance(new_mp.get("specs"), Mapping) else None
        if old_pspecs is None or new_pspecs is None:
            which = (
                "missing_in_both"
                if (old_pspecs is None and new_pspecs is None)
                else ("missing_in_old" if old_pspecs is None else "missing_in_new")
            )
            _mark_unknown(
                "plant_specs",
                "mech_plants.specs",
                which,
                f"Unable to assess per-plant port/clock metadata ({which}; 无法判断).",
            )
        else:
            assessment_status["plant_specs"] = "known_unchanged"
            for pname in sorted(set(old_pspecs) & set(new_pspecs)):
                op = old_pspecs[pname]
                np_ = new_pspecs[pname]
                if not isinstance(op, Mapping) or not isinstance(np_, Mapping):
                    continue
                for fk in sorted(set(op) | set(np_)):
                    if fk not in op or fk not in np_:
                        _mark_unknown(
                            "plant_specs",
                            f"mech_plants.specs.{pname}.{fk}",
                            "missing_in_old" if fk not in op else "missing_in_new",
                            f"Field {fk!r} on plant {pname!r} missing on one side (无法判断).",
                        )
                        continue
                    if op[fk] == np_[fk]:
                        continue
                    cat = PLANT_FIELD_CATEGORIES.get(fk, "unknown")
                    if cat == "display_only":
                        display_only_changes.append(
                            {
                                "entity": f"mech_plant:{pname}",
                                "field": fk,
                                "category": "display_only",
                                "action": "refresh_display_only",
                            }
                        )
                    elif cat == "unknown":
                        _mark_unknown(
                            "plant_specs",
                            f"mech_plants.specs.{pname}.{fk}",
                            "unowned_field",
                            f"Unclassified field {fk!r} changed on plant {pname!r} (无法判断).",
                        )
                    else:
                        if fk == "split" and pname in moved_plant_ids:
                            # Already recorded as split move above
                            continue
                        rec = {
                            "plant": pname,
                            "field": fk,
                            "category": cat,
                            "old": op[fk],
                            "new": np_[fk],
                        }
                        plant_semantic_changes.setdefault(pname, []).append(rec)
                        _record_semantic(
                            f"mech_plant:{pname}",
                            fk,
                            cat,
                            op[fk],
                            np_[fk],
                            domain="plant_specs",
                        )
                        if pname in old_train or pname in new_train:
                            mech_train_pool_changed = True

    # ------------------------------------------------------------------
    # 2. Linear families & observation profiles (`model_inputs`)
    # ------------------------------------------------------------------
    old_lf = old.get("linear_families") if isinstance(old.get("linear_families"), Mapping) else None
    new_lf = new.get("linear_families") if isinstance(new.get("linear_families"), Mapping) else None
    added_families: list[str] = []
    removed_families: list[str] = []
    renumbered_families: list[str] = []
    reordered_families = False
    lf_comparable = (
        old_lf is not None
        and new_lf is not None
        and isinstance(old_lf.get("family_id_map"), Mapping)
        and isinstance(new_lf.get("family_id_map"), Mapping)
    )
    if not lf_comparable:
        _mark_unknown(
            "model_inputs",
            "linear_families",
            "missing_section",
            "Unable to assess linear family ID mapping (missing in snapshot; 无法判断).",
        )
    else:
        old_fmap = dict(old_lf["family_id_map"])
        new_fmap = dict(new_lf["family_id_map"])
        added_families = sorted(set(new_fmap) - set(old_fmap))
        removed_families = sorted(set(old_fmap) - set(new_fmap))
        renumbered_families = sorted(
            k for k in (set(old_fmap) & set(new_fmap)) if int(old_fmap[k]) != int(new_fmap[k])
        )
        for fam in renumbered_families:
            _record_semantic(
                f"linear_family:{fam}",
                "family_id",
                "obs_schema_and_units",
                int(old_fmap[fam]),
                int(new_fmap[fam]),
                domain="model_inputs",
            )
        if isinstance(old_lf.get("names"), Sequence) and isinstance(new_lf.get("names"), Sequence):
            lf_order = _diff_ordered_ids(old_lf["names"], new_lf["names"])
            reordered_families = bool(lf_order["reordered"])
            if reordered_families:
                _record_semantic(
                    "linear_families",
                    "names_order",
                    "obs_schema_and_units",
                    list(old_lf["names"]),
                    list(new_lf["names"]),
                    domain="model_inputs",
                )
        if old_lf.get("family_map_version") != new_lf.get("family_map_version"):
            _record_semantic(
                "linear_families",
                "family_map_version",
                "obs_schema_and_units",
                old_lf.get("family_map_version"),
                new_lf.get("family_map_version"),
                domain="model_inputs",
            )

    old_obs = old.get("obs_profiles") if isinstance(old.get("obs_profiles"), Mapping) else None
    new_obs = new.get("obs_profiles") if isinstance(new.get("obs_profiles"), Mapping) else None
    changed_obs_profiles: list[str] = []
    obs_comparable = old_obs is not None and new_obs is not None
    if not obs_comparable:
        _mark_unknown(
            "model_inputs",
            "obs_profiles",
            "missing_section",
            "Unable to assess observation profile schemas (missing in snapshot; 无法判断).",
        )
    else:
        for v in sorted(old_obs):
            if v not in new_obs:
                changed_obs_profiles.append(v)
                _record_semantic(f"obs_profile:{v}", "removed", "obs_schema_and_units", True, False, domain="model_inputs")
                continue
            ov, nv = old_obs[v], new_obs[v]
            prof_changed = False
            for key_field in ("keys", "capabilities"):
                if key_field not in ov or key_field not in nv:
                    _mark_unknown(
                        "model_inputs",
                        f"obs_profiles.{v}.{key_field}",
                        "missing_field",
                        f"Missing {key_field!r} on obs_profile {v!r} (无法判断).",
                    )
                elif ov.get(key_field) != nv.get(key_field):
                    prof_changed = True
                    _record_semantic(
                        f"obs_profile:{v}",
                        key_field,
                        "obs_schema_and_units",
                        ov.get(key_field),
                        nv.get(key_field),
                        domain="model_inputs",
                    )
            # `units` added in schema 2.0: flag unknown if missing on one side, compare if present on both
            if ("units" in ov) != ("units" in nv):
                _mark_unknown(
                    "obs_units",
                    f"obs_profiles.{v}.units",
                    "missing_in_old" if "units" not in ov else "missing_in_new",
                    f"Unable to assess unit modes for obs_profile {v!r} (missing in one snapshot; 无法判断).",
                )
            elif "units" in ov and ov.get("units") != nv.get("units"):
                prof_changed = True
                _record_semantic(
                    f"obs_profile:{v}",
                    "units",
                    "obs_schema_and_units",
                    ov.get("units"),
                    nv.get("units"),
                    domain="model_inputs",
                )
            if prof_changed:
                changed_obs_profiles.append(v)
        if assessment_status.get("model_inputs") is None:
            assessment_status["model_inputs"] = "known_unchanged"

    # ------------------------------------------------------------------
    # 3. Mixtures & unified train_pools (linear mixtures + mech_plants.train)
    # ------------------------------------------------------------------
    old_mix = old.get("mixtures") if isinstance(old.get("mixtures"), Mapping) else None
    new_mix = new.get("mixtures") if isinstance(new.get("mixtures"), Mapping) else None
    changed_legacy_mixtures: list[str] = []
    added_mixtures: list[str] = []
    mix_comparable = old_mix is not None and new_mix is not None
    if not mix_comparable:
        _mark_unknown(
            "train_pools",
            "mixtures",
            "missing_section",
            "Unable to assess linear mixture training pools (missing in snapshot; 无法判断).",
        )
    else:
        changed_legacy_mixtures = sorted(
            m for m in old_mix if m not in new_mix or old_mix[m].get("weights") != new_mix[m].get("weights")
        )
        added_mixtures = sorted(set(new_mix) - set(old_mix))
        for m in changed_legacy_mixtures:
            _record_semantic(
                f"mixture:{m}",
                "weights",
                "train_pools",
                old_mix[m].get("weights"),
                new_mix[m].get("weights") if m in new_mix else None,
                domain="train_pools",
            )

    changed_train_pools: list[str] = [f"mixture:{m}" for m in changed_legacy_mixtures]
    if mech_train_pool_changed:
        changed_train_pools.append("mech_plants:train")
    if mix_comparable and mech_comparable and assessment_status.get("train_pools") is None:
        assessment_status["train_pools"] = "known_unchanged"

    # ------------------------------------------------------------------
    # 4. Global scoring contract (`scoring`, introduced in schema 2.0)
    # ------------------------------------------------------------------
    old_sc = old.get("scoring") if isinstance(old.get("scoring"), Mapping) else None
    new_sc = new.get("scoring") if isinstance(new.get("scoring"), Mapping) else None
    scoring_changed_fields: list[str] = []
    if old_sc is None or new_sc is None:
        which = (
            "missing_in_both"
            if (old_sc is None and new_sc is None)
            else ("missing_in_old" if old_sc is None else "missing_in_new")
        )
        _mark_unknown(
            "scoring",
            "scoring",
            which,
            f"Unable to assess global scoring constants ({which}; 无法判断).",
        )
    else:
        assessment_status["scoring"] = "known_unchanged"
        for fk in sorted(set(old_sc) | set(new_sc)):
            if fk not in old_sc or fk not in new_sc:
                _mark_unknown(
                    "scoring",
                    f"scoring.{fk}",
                    "missing_in_old" if fk not in old_sc else "missing_in_new",
                    f"Scoring field {fk!r} missing on one side (无法判断).",
                )
            elif old_sc[fk] != new_sc[fk]:
                scoring_changed_fields.append(fk)
                _record_semantic("scoring", fk, "scoring_and_aggregation", old_sc[fk], new_sc[fk], domain="scoring")

    # ------------------------------------------------------------------
    # 5. Bench suites: ALL existing suites semantic diff + role projection
    # ------------------------------------------------------------------
    old_bs = old.get("bench_suites") if isinstance(old.get("bench_suites"), Mapping) else None
    new_bs = new.get("bench_suites") if isinstance(new.get("bench_suites"), Mapping) else None
    suites_comparable = (
        old_bs is not None
        and new_bs is not None
        and isinstance(old_bs.get("registered"), Sequence)
        and isinstance(new_bs.get("registered"), Sequence)
        and isinstance(old_bs.get("leaderboard"), Sequence)
        and isinstance(new_bs.get("leaderboard"), Sequence)
        and isinstance(old_bs.get("specs"), Mapping)
        and isinstance(new_bs.get("specs"), Mapping)
    )

    added_suites: list[str] = []
    removed_suites: list[str] = []
    added_leaderboard_suites: list[str] = []
    removed_leaderboard_suites: list[str] = []
    changed_suites: list[str] = []
    changed_legacy_suites: list[str] = []
    suite_change_details: dict[str, list[dict[str, Any]]] = {}
    suite_role_diffs: dict[str, Any] = {}
    refs_rebuild_needed: list[str] = []
    refs_reverify_needed: list[str] = []
    ref_actions: dict[str, dict[str, Any]] = {}
    consumer_impacts: dict[str, list[str]] = {
        "train": list(changed_train_pools),
        "dev": [],
        "eval": [],
        "diagnostic": [],
        "leaderboard": [],
        "scoring": list(scoring_changed_fields),
        "model_inputs": sorted(set(changed_obs_profiles) | set(renumbered_families)),
    }

    if not suites_comparable:
        _mark_unknown(
            "tasks",
            "bench_suites",
            "missing_section",
            "Unable to assess bench suite definitions (missing in snapshot; 无法判断).",
        )
        _mark_unknown(
            "leaderboard",
            "bench_suites.leaderboard",
            "missing_section",
            "Unable to assess leaderboard membership/order (missing in snapshot; 无法判断).",
        )
        _mark_unknown(
            "refs",
            "bench_suites.specs",
            "missing_section",
            "Unable to assess reference recomputation scope (missing in snapshot; 无法判断).",
        )
    else:
        assessment_status["tasks"] = "known_unchanged"
        assessment_status["leaderboard"] = "known_unchanged"
        assessment_status["refs"] = "known_unchanged"

        old_reg = [str(x) for x in old_bs["registered"]]
        new_reg = [str(x) for x in new_bs["registered"]]
        old_lb = [str(x) for x in old_bs["leaderboard"]]
        new_lb = [str(x) for x in new_bs["leaderboard"]]
        old_diag = [str(x) for x in old_bs.get("diagnostic_only", [s for s in old_reg if s not in old_lb])]
        new_diag = [str(x) for x in new_bs.get("diagnostic_only", [s for s in new_reg if s not in new_lb])]
        old_specs = old_bs["specs"]
        new_specs = new_bs["specs"]

        reg_diff = _diff_ordered_ids(old_reg, new_reg)
        lb_diff = _diff_ordered_ids(old_lb, new_lb)
        diag_diff = _diff_ordered_ids(old_diag, new_diag)
        suite_role_diffs = {
            "registered": reg_diff,
            "leaderboard": lb_diff,
            "diagnostic": diag_diff,
        }
        added_suites = list(reg_diff["added"])
        removed_suites = list(reg_diff["removed"])
        added_leaderboard_suites = list(lb_diff["added"])
        removed_leaderboard_suites = list(lb_diff["removed"])

        # Display-only notes diff
        old_notes = old_bs.get("notes") if isinstance(old_bs.get("notes"), Mapping) else {}
        new_notes = new_bs.get("notes") if isinstance(new_bs.get("notes"), Mapping) else {}
        for nk in sorted(set(old_notes) | set(new_notes)):
            if old_notes.get(nk) != new_notes.get(nk):
                display_only_changes.append(
                    {
                        "entity": f"bench_suite:{nk}",
                        "field": "notes",
                        "category": "display_only",
                        "action": "refresh_display_only",
                    }
                )

        # Evaluate EVERY existing registered suite (not just leaderboard!)
        existing_suite_names = sorted(set(old_reg) | set(old_specs))
        global_loss_changed = any(
            k in {"bench_version", "l_fail", "huber_delta", "zone_weight", "move_weight", "tau_floor_ratio", "negative_floor"}
            for k in scoring_changed_fields
        )
        removed_plant_set = set(removed_plants)
        removed_fam_set = set(removed_families)
        renum_fam_set = set(renumbered_families)

        for s in existing_suite_names:
            changes_s: list[dict[str, Any]] = []
            if s not in new_specs:
                changes_s.append({"field": "removed", "category": "geometry_ports", "old": True, "new": False})
                _record_semantic(f"bench_suite:{s}", "removed", "geometry_ports", True, False, domain="tasks")
            else:
                ospec = old_specs.get(s) if isinstance(old_specs.get(s), Mapping) else {}
                nspec = new_specs[s] if isinstance(new_specs[s], Mapping) else {}
                for fk in sorted(set(ospec) | set(nspec)):
                    if fk not in ospec or fk not in nspec:
                        _mark_unknown(
                            "tasks",
                            f"bench_suites.specs.{s}.{fk}",
                            "missing_in_old" if fk not in ospec else "missing_in_new",
                            f"Suite field {fk!r} on {s!r} missing on one side (无法判断).",
                        )
                        continue
                    ov, nv = ospec[fk], nspec[fk]
                    if ov == nv:
                        continue
                    if fk == "dims":
                        if isinstance(ov, Sequence) and isinstance(nv, Sequence) and len(ov) >= 4 and len(nv) >= 4:
                            if list(ov[:2]) != list(nv[:2]):
                                changes_s.append({"field": "dims.ports", "category": "geometry_ports", "old": list(ov[:2]), "new": list(nv[:2])})
                                _record_semantic(f"bench_suite:{s}", "dims.ports", "geometry_ports", list(ov[:2]), list(nv[:2]), domain="tasks")
                            if list(ov[2:4]) != list(nv[2:4]):
                                changes_s.append({"field": "dims.logical_dq", "category": "logical_dims", "old": list(ov[2:4]), "new": list(nv[2:4])})
                                _record_semantic(f"bench_suite:{s}", "dims.logical_dq", "logical_dims", list(ov[2:4]), list(nv[2:4]), domain="tasks")
                        else:
                            changes_s.append({"field": "dims", "category": "geometry_ports", "old": ov, "new": nv})
                            _record_semantic(f"bench_suite:{s}", "dims", "geometry_ports", ov, nv, domain="tasks")
                        continue
                    cat = SUITE_FIELD_CATEGORIES.get(fk, "unknown")
                    if cat == "display_only":
                        display_only_changes.append(
                            {
                                "entity": f"bench_suite:{s}",
                                "field": fk,
                                "category": "display_only",
                                "action": "refresh_display_only",
                            }
                        )
                    elif cat == "unknown":
                        _mark_unknown(
                            "tasks",
                            f"bench_suites.specs.{s}.{fk}",
                            "unowned_field",
                            f"Unclassified field {fk!r} changed on suite {s!r} (无法判断).",
                        )
                    else:
                        changes_s.append({"field": fk, "category": cat, "old": ov, "new": nv})
                        _record_semantic(f"bench_suite:{s}", fk, cat, ov, nv, domain="tasks")

                # Propagate member plant changes (split moves, removals, physics spec changes)
                s_fams = set(ospec.get("families") or ()) | set(nspec.get("families") or ())
                for p in sorted(s_fams):
                    if p in moved_plant_ids:
                        changes_s.append({"field": f"plant_split:{p}", "category": "split_membership", "old": "split_changed", "new": p})
                        _record_semantic(f"bench_suite:{s}", f"plant_split:{p}", "split_membership", "prior_split", "moved_split", domain="tasks")
                    if p in removed_plant_set:
                        changes_s.append({"field": f"plant_removed:{p}", "category": "geometry_ports", "old": p, "new": None})
                        _record_semantic(f"bench_suite:{s}", f"plant_removed:{p}", "geometry_ports", p, None, domain="tasks")
                    for pchange in plant_semantic_changes.get(p, ()):
                        changes_s.append(
                            {
                                "field": f"plant_spec:{p}.{pchange['field']}",
                                "category": pchange["category"],
                                "old": pchange["old"],
                                "new": pchange["new"],
                            }
                        )
                        _record_semantic(
                            f"bench_suite:{s}",
                            f"plant_spec:{p}.{pchange['field']}",
                            pchange["category"],
                            pchange["old"],
                            pchange["new"],
                            domain="tasks",
                        )

                # Propagate linear prior family removal/renumbering
                pf = ospec.get("prior_family") or nspec.get("prior_family")
                if pf and (pf in removed_fam_set or pf in renum_fam_set):
                    changes_s.append({"field": f"prior_family:{pf}", "category": "geometry_ports", "old": pf, "new": "changed"})
                    _record_semantic(f"bench_suite:{s}", f"prior_family:{pf}", "geometry_ports", pf, "changed", domain="tasks")

                # Propagate global loss constant edits
                if global_loss_changed:
                    changes_s.append(
                        {
                            "field": "scoring_constants",
                            "category": "scoring_and_aggregation",
                            "old": "baseline",
                            "new": list(scoring_changed_fields),
                        }
                    )

            if changes_s:
                suite_change_details[s] = changes_s
                if any(c["category"] != "governance_metadata" for c in changes_s):
                    changed_suites.append(s)

        changed_suites = sorted(set(changed_suites))
        changed_legacy_suites = sorted(s for s in old_lb if s in changed_suites or s not in new_lb)

        # Reference impact analysis: strictly separate rebuild_ref vs reverify_dependency!
        rebuild_set: set[str] = set()
        reverify_set: set[str] = set()

        def _needs_trajectory_rebuild(changes_list: list[dict[str, Any]]) -> bool:
            for c in changes_list:
                cat = c["category"]
                fld = c["field"]
                if cat in _REF_REBUILD_CATEGORIES:
                    return True
                if fld in ("permuted", "version", "scoring_constants"):
                    return True
            return False

        # Pass 1: reference-owning suites (ablation_of is None)
        for s in sorted(set(existing_suite_names) | set(added_leaderboard_suites)):
            spec_new = new_specs.get(s) if isinstance(new_specs.get(s), Mapping) else {}
            spec_old = old_specs.get(s) if isinstance(old_specs.get(s), Mapping) else {}
            parent_new = spec_new.get("ablation_of")
            parent_old = spec_old.get("ablation_of")
            changes_s = suite_change_details.get(s, [])

            if parent_new is None:
                reasons: list[str] = []
                if s in added_leaderboard_suites:
                    reasons.append("new_leaderboard_suite")
                if parent_old is not None:
                    reasons.append(f"detached_from_shared_ref:{parent_old}")
                if _needs_trajectory_rebuild(changes_s) and s in new_specs:
                    reasons.append("task_or_scoring_semantics_changed")
                if reasons:
                    rebuild_set.add(s)
                    ref_actions[s] = {
                        "action": "rebuild_ref",
                        "shared_ref": None,
                        "reasons": reasons,
                    }
                elif any(c["category"] == "split_membership" for c in changes_s):
                    reverify_set.add(s)
                    ref_actions[s] = {
                        "action": "reverify_dependency",
                        "shared_ref": None,
                        "compatible_with_shared_ref": None,
                        "reasons": ["split_boundary_moved"],
                    }

        # Pass 2: shared-reference dependent suites (ablation_of != None, e.g. unpaired-12x5 -> synth-12x5)
        for s in sorted(set(old_specs) | set(new_specs)):
            spec_new = new_specs.get(s) if isinstance(new_specs.get(s), Mapping) else {}
            parent = spec_new.get("ablation_of")
            if not parent:
                continue
            changes_s = suite_change_details.get(s, [])
            parent_spec = new_specs.get(parent) if isinstance(new_specs.get(parent), Mapping) else None
            mismatched_fields: list[str] = []
            if parent_spec is not None:
                for af in _SHARED_REF_ALIGN_FIELDS:
                    if spec_new.get(af) != parent_spec.get(af):
                        mismatched_fields.append(af)
            reasons = []
            if parent in rebuild_set:
                reasons.append(f"shared_ref_parent_rebuilt:{parent}")
            if changes_s:
                reasons.append("ablation_suite_semantics_changed")
            if mismatched_fields:
                reasons.append(f"shared_ref_mismatch_with_parent:{parent}({','.join(mismatched_fields)})")
            if reasons:
                reverify_set.add(s)
                ref_actions[s] = {
                    "action": "reverify_dependency",
                    "shared_ref": str(parent),
                    "compatible_with_shared_ref": len(mismatched_fields) == 0,
                    "mismatched_alignment_fields": mismatched_fields,
                    "reasons": reasons,
                }

        refs_rebuild_needed = sorted(rebuild_set)
        refs_reverify_needed = sorted(reverify_set)
        if refs_rebuild_needed or refs_reverify_needed:
            assessment_status["refs"] = "known_changed"

        # Project suite impacts onto built-in roles & externally supplied consumer manifests
        dev_set = set(old_bs.get("roles", {}).get("dev", ["mech-dev"])) | set(new_bs.get("roles", {}).get("dev", ["mech-dev"]))
        lb_union = set(old_lb) | set(new_lb)
        diag_union = set(old_diag) | set(new_diag)
        all_affected_suites = set(changed_suites) | set(removed_suites) | set(refs_rebuild_needed) | set(refs_reverify_needed)

        consumer_impacts["dev"] = sorted(s for s in all_affected_suites if s in dev_set)
        consumer_impacts["eval"] = sorted(s for s in all_affected_suites if s not in dev_set)
        consumer_impacts["diagnostic"] = sorted(s for s in all_affected_suites if s in diag_union)
        consumer_impacts["leaderboard"] = sorted(
            (set(changed_legacy_suites) | set(added_leaderboard_suites) | set(removed_leaderboard_suites))
            | ({"<order_changed>"} if lb_diff["reordered"] else set())
        )
        if consumer_impacts["leaderboard"]:
            assessment_status["leaderboard"] = "known_changed"
            retest_scopes.add("leaderboard_aggregation")

        if consumer_suites:
            for cname, csuites in sorted(consumer_suites.items()):
                c_list = [str(x) for x in csuites]
                hit_c = sorted(
                    s for s in c_list if s in all_affected_suites or s not in new_specs
                )
                consumer_impacts[str(cname)] = hit_c

    # ------------------------------------------------------------------
    # 6. Summary counters (NEVER fake 0 when a domain is unknown!)
    # ------------------------------------------------------------------
    tasks_unknown = assessment_status.get("tasks") == "unknown"
    inputs_unknown = assessment_status.get("model_inputs") == "unknown"
    pools_unknown = assessment_status.get("train_pools") == "unknown"
    lb_unknown = assessment_status.get("leaderboard") == "unknown"
    refs_unknown = assessment_status.get("refs") == "unknown"

    # Extra split-boundary moves that don't touch a registered suite still affect split-based tasks
    non_suite_split_moves = 0
    if mech_comparable and suites_comparable:
        suite_covered_plants = set()
        for sp in old_bs["specs"].values():
            if isinstance(sp, Mapping):
                suite_covered_plants.update(sp.get("families") or ())
        non_suite_split_moves = sum(1 for mp in moved_plants if mp["id"] not in suite_covered_plants)

    legacy_tasks_affected: Optional[int] = (
        None
        if tasks_unknown
        else (len(changed_suites) + len(removed_plants) + len(removed_families) + non_suite_split_moves)
    )
    legacy_model_inputs_affected: Optional[int] = (
        None
        if inputs_unknown
        else (len(changed_obs_profiles) + len(renumbered_families) + int(reordered_families))
    )
    legacy_train_pools_changed: Optional[int] = (
        None if pools_unknown else len(changed_train_pools)
    )
    legacy_leaderboard_changed: Optional[int] = (
        None
        if lb_unknown
        else (int(old_bs["leaderboard"] != new_bs["leaderboard"]) + len(changed_legacy_suites))
    )
    recompute_refs_needed: Optional[list[str]] = None if refs_unknown else list(refs_rebuild_needed)

    has_semantic_changes = bool(semantic_changes) or bool(refs_rebuild_needed) or bool(refs_reverify_needed)
    has_unknowns = bool(unknown_assessments)
    if has_semantic_changes and has_unknowns:
        overall_verdict = "impact_detected_with_unknowns"
    elif has_semantic_changes:
        overall_verdict = "impact_detected"
    elif has_unknowns:
        overall_verdict = "unknown"
    elif display_only_changes:
        overall_verdict = "display_only"
    else:
        overall_verdict = "zero_impact"

    replay_advisory = _classify_runtime_files(changed_files or ())

    return {
        "schema": "hflash-catalog-diff/2.0",
        "old_schema": old.get("schema", "unknown"),
        "new_schema": new.get("schema", "unknown"),
        "overall_verdict": overall_verdict,
        "has_unknown_assessments": has_unknowns,
        "assessment_status": assessment_status,
        "unknown_assessments": unknown_assessments,
        "display_only_changes": display_only_changes,
        "semantic_changes": semantic_changes,
        "retest_scopes": sorted(retest_scopes),
        "added_plants": added_plants,
        "removed_plants": removed_plants,
        "moved_plants": moved_plants,
        "mech_role_diffs": mech_role_diffs,
        "added_families": added_families,
        "removed_families": removed_families,
        "renumbered_families": renumbered_families,
        "reordered_families": reordered_families,
        "added_mixtures": added_mixtures,
        "changed_legacy_mixtures": changed_legacy_mixtures,
        "changed_train_pools": changed_train_pools,
        "added_suites": added_suites,
        "removed_suites": removed_suites,
        "added_leaderboard_suites": added_leaderboard_suites,
        "removed_leaderboard_suites": removed_leaderboard_suites,
        "changed_suites": changed_suites,
        "changed_legacy_suites": changed_legacy_suites,
        "suite_change_details": suite_change_details,
        "suite_role_diffs": suite_role_diffs,
        "changed_obs_profiles": changed_obs_profiles,
        "scoring_changed_fields": scoring_changed_fields,
        "consumer_impacts": consumer_impacts,
        "refs_rebuild_needed": None if refs_unknown else refs_rebuild_needed,
        "refs_reverify_needed": None if refs_unknown else refs_reverify_needed,
        "ref_actions": ref_actions,
        "legacy_tasks_affected": legacy_tasks_affected,
        "legacy_model_inputs_affected": legacy_model_inputs_affected,
        "legacy_train_pools_changed": legacy_train_pools_changed,
        "legacy_leaderboard_changed": legacy_leaderboard_changed,
        "recompute_refs_needed": recompute_refs_needed,
        "trajectory_replay_advisory": replay_advisory,
    }


def _fmt_count(v: Any) -> str:
    return "unknown (无法判断)" if v is None else str(int(v))


def _fmt_list(v: Any) -> str:
    if v is None:
        return "unknown (无法判断)"
    return ", ".join(str(x) for x in v) if v else "none"


def format_impact_report(
    diff: Mapping[str, Any],
    *,
    markdown: bool = False,
    base_ref: Optional[str] = None,
    head_ref: Optional[str] = None,
) -> str:
    """Format a merge-preview governance report from `diff_catalog_snapshots()` (#532, #536)."""
    added_parts: list[str] = []
    if diff.get("added_plants"):
        added_parts.append(f"{len(diff['added_plants'])} mech plant(s): {', '.join(diff['added_plants'])}")
    if diff.get("added_families"):
        added_parts.append(f"{len(diff['added_families'])} linear family(ies): {', '.join(diff['added_families'])}")
    if diff.get("added_mixtures"):
        added_parts.append(f"{len(diff['added_mixtures'])} mixture(s): {', '.join(diff['added_mixtures'])}")
    if diff.get("added_suites"):
        added_parts.append(f"{len(diff['added_suites'])} suite(s): {', '.join(diff['added_suites'])}")
    added_str = "; ".join(added_parts) if added_parts else "none"

    moved = diff.get("moved_plants") or []
    moved_str = ", ".join(f"{m['id']} ({m['from']}->{m['to']})" for m in moved) if moved else "none"
    display_changes = diff.get("display_only_changes") or []
    display_str = (
        ", ".join(f"{c['entity']}.{c['field']}" for c in display_changes) if display_changes else "none"
    )
    unknowns = diff.get("unknown_assessments") or []
    unknown_str = (
        "; ".join(f"{u['field']} ({u['reason']})" for u in unknowns) if unknowns else "none"
    )
    consumers = diff.get("consumer_impacts") or {}
    affected_consumers = {k: v for k, v in consumers.items() if v}
    consumers_str = (
        "; ".join(f"{k}=[{', '.join(v)}]" for k, v in affected_consumers.items())
        if affected_consumers
        else "none"
    )
    retest_str = _fmt_list(diff.get("retest_scopes") or [])
    rebuild_str = _fmt_list(diff.get("refs_rebuild_needed"))
    reverify_str = _fmt_list(diff.get("refs_reverify_needed"))
    verdict = str(diff.get("overall_verdict", "unknown"))
    verdict_disp = "unknown (无法判断)" if verdict == "unknown" else verdict
    advisory = diff.get("trajectory_replay_advisory") or {}

    if markdown:
        lines = ["## Hflash Catalog Impact Preview"]
        if base_ref or head_ref:
            lines.append(f"- **Baseline**: `{base_ref or 'base'}` (`{diff.get('old_schema', '?')}`) -> **Head**: `{head_ref or 'head'}` (`{diff.get('new_schema', '?')}`)")
        lines.append(f"- **Overall verdict**: `{verdict_disp}`")
        lines.append(f"- **Added**: {added_str}")
        lines.append(f"- **Moved across splits**: {moved_str}")
        lines.append(f"- **Display-only changes (refresh UI/docs only, zero retest)**: {display_str}")
        lines.append(f"- **Unknown / cannot assess**: {unknown_str}")
        lines.append("")
        lines.append("| Domain | Status / Count | Details |")
        lines.append("|---|---|---|")
        lines.append(f"| Legacy tasks affected | `{_fmt_count(diff.get('legacy_tasks_affected'))}` | {_fmt_list(diff.get('changed_suites'))} |")
        lines.append(f"| Legacy model inputs | `{_fmt_count(diff.get('legacy_model_inputs_affected'))}` | obs={_fmt_list(diff.get('changed_obs_profiles'))}; fam={_fmt_list(diff.get('renumbered_families'))} |")
        lines.append(f"| Legacy train pools | `{_fmt_count(diff.get('legacy_train_pools_changed'))}` | {_fmt_list(diff.get('changed_train_pools'))} |")
        lines.append(f"| Legacy leaderboard | `{_fmt_count(diff.get('legacy_leaderboard_changed'))}` | {_fmt_list(consumers.get('leaderboard'))} |")
        lines.append(f"| Refs to rebuild | `{len(diff['refs_rebuild_needed']) if isinstance(diff.get('refs_rebuild_needed'), list) else 'unknown'}` | {rebuild_str} |")
        lines.append(f"| Refs to re-verify (shared/split) | `{len(diff['refs_reverify_needed']) if isinstance(diff.get('refs_reverify_needed'), list) else 'unknown'}` | {reverify_str} |")
        lines.append("")
        lines.append(f"- **Affected consumers**: {consumers_str}")
        lines.append(f"- **Required retest scopes**: {retest_str}")
        if advisory.get("required"):
            lines.append(f"- **Trajectory replay required** (runtime/equation files changed): `{', '.join(advisory.get('changed_runtime_files', ()))[:300]}`")
            for h in advisory.get("targeted_hints", ()):
                lines.append(f"  - {h}")
        else:
            lines.append(f"- **Replay note**: {advisory.get('note', '')}")
        return "\n".join(lines)

    out_lines = [
        f"Overall verdict           : {verdict_disp}",
        f"Added                     : {added_str}",
        f"Moved across splits       : {moved_str}",
        f"Display-only changes      : {display_str}",
        f"Unknown / cannot assess   : {unknown_str}",
        f"Affected consumers        : {consumers_str}",
        f"Retest scopes             : {retest_str}",
        f"Legacy tasks affected     : {_fmt_count(diff.get('legacy_tasks_affected'))}",
        f"Legacy model inputs diff  : {_fmt_count(diff.get('legacy_model_inputs_affected'))}",
        f"Legacy train pools diff   : {_fmt_count(diff.get('legacy_train_pools_changed'))}",
        f"Legacy leaderboard diff   : {_fmt_count(diff.get('legacy_leaderboard_changed'))}",
        f"Recompute refs needed     : {rebuild_str}",
        f"Reverify refs needed      : {reverify_str}",
    ]
    if advisory.get("required"):
        out_lines.append(f"Trajectory replay needed  : {', '.join(advisory.get('changed_runtime_files', ()))}")
    return "\n".join(out_lines)


__all__ = [
    "BUILD_ONLY_TASK_FIELDS",
    "CATALOG_FIELD_OWNERSHIP",
    "CATEGORY_RETEST_SCOPES",
    "ChannelWiringSpec",
    "CompiledTask",
    "CompiledWiring",
    "EXPERIMENT_MUTABLE_TASK_FIELDS",
    "PLANT_FIELD_CATEGORIES",
    "PortCapability",
    "RECIPE_FIELD_DECLARATIONS",
    "RECIPE_FIELD_ROUTING",
    "SCENARIO_FIELD_ROUTING",
    "SUITE_FIELD_CATEGORIES",
    "ScenarioSpec",
    "SlewDegradeEvent",
    "SuiteRecipe",
    "SupplyCapEvent",
    "TASK_FIELD_ROUTING",
    "TaskSpec",
    "VALID_FIELD_DISPOSITIONS",
    "attach_slew_degrade",
    "attach_supply_cap",
    "catalog_snapshot",
    "compile_batch",
    "compile_task",
    "compile_wiring_recipe",
    "diff_catalog_snapshots",
    "format_impact_report",
    "inspect_plant_port_capabilities",
    "load_task",
    "resolve_recipe_fields",
    "summarize_event_realization",
    "summarize_faults",
    "validate_recipe_field_declarations",
]
