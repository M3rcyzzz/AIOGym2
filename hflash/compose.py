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

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.types import HORIZON, NSEG, CapSpec, ProcessBatch
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.protocol.obs import DEFAULT_OBS_VERSION, OBS_PROFILES, get_obs_profile, require_obs_capabilities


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
class ScenarioSpec:
    """Exogenous scenario events applied to a Plant (independent of observation/visibility policy)."""

    faults_prob: float = 0.0
    exc_p: float = PR.EXC_P
    quiet: bool = False
    supply_cap: Optional[SupplyCapEvent] = None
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
    return out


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
    if recipe.task.n_windows < 1:
        raise ValueError(f"TaskSpec.n_windows must be >= 1, got {recipe.task.n_windows}")

    profile = get_obs_profile(recipe.task.obs_version)
    req_caps = list(recipe.task.require_capabilities)
    if recipe.task.expose_supply_cap and "mv_feedback" not in req_caps:
        req_caps.append("mv_feedback")
    require_obs_capabilities(profile, req_caps)

    if recipe.kind == "prior":
        if recipe.family is not None and recipe.mixture is not None:
            raise ValueError("Prior SuiteRecipe may specify at most one of `family` or `mixture`")
        storage_dims = PR.resolve_dims(recipe.dims)
        logical_dims = _logical_dims_4(recipe.dims, storage_dims)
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
            dims=storage_dims,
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

    if recipe.task.unpaired:
        for b in batches:
            b.meta["unpaired"] = True

    first_b = batches[0]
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
        },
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
            "n_windows": len(batches),
            "continuable": [bool(b.continuable) for b in batches],
            "frozen_replay_only": [bool(b.meta.get("frozen_replay_only", False)) for b in batches],
            "attached_events": list(first_b.meta.get("attached_events", ())),
            "mechanism_summary": first_b.meta.get("mechanism_summary"),
            "plant_names": list(first_b.meta.get("plant_names", ())) if "plant_names" in first_b.meta else None,
        },
    }
    return batches, manifest


def catalog_snapshot() -> dict[str, Any]:
    """Return a single-source-of-truth read-only snapshot of live hflash registries (#522)."""
    from hflash.bench.suites import SUITES as BENCH_SUITES, leaderboard_suites
    from hflash.envs.single_env import ENV_ALIASES
    from hflash.plants.registry import REGISTRY

    train_plants = sorted(name for name, info in REGISTRY.items() if info.split == "train")
    eval_plants = sorted(name for name, info in REGISTRY.items() if info.split == "eval")
    by_suite: dict[str, list[str]] = {}
    for name, info in REGISTRY.items():
        by_suite.setdefault(info.suite, []).append(name)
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
    return {
        "schema": "hflash-catalog-snapshot/1.0",
        "mech_plants": {
            "total": len(REGISTRY),
            "train_count": len(train_plants),
            "eval_count": len(eval_plants),
            "train": train_plants,
            "eval": eval_plants,
            "by_suite": by_suite,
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
            "default_counts_in_overall": False,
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
                "capabilities": dict(prof.capabilities),
            }
            for ver, prof in OBS_PROFILES.items()
        },
    }


__all__ = [
    "ScenarioSpec",
    "SuiteRecipe",
    "SupplyCapEvent",
    "TaskSpec",
    "attach_supply_cap",
    "catalog_snapshot",
    "compile_batch",
]
