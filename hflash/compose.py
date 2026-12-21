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
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.types import HORIZON, NSEG, CapSpec, ProcessBatch
from hflash.engine.solver import Plant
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
    out.meta["mechanism_summary"] = PR._build_mechanism_summary(out, out.dims[:4])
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

    batches, per_window_mech, _ = _bind_task_to_batches(
        batches,
        recipe.task,
        override_cap_visibility=(
            recipe.scenario.supply_cap is not None
            or recipe.task.expose_supply_cap
            or recipe.task.narrow_supply_lim
        ),
    )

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
            "logical_dims": logical_dims,
            "storage_dims": list(storage_dims),
            "active_dv_channels": active_dv_ch,
            "active_load_channels": active_load_ch,
            "public_dv_rows": public_dv_rows,
            "n_windows": len(batches),
            "continuable": [bool(b.continuable) for b in batches],
            "frozen_replay_only": [bool(b.meta.get("frozen_replay_only", False)) for b in batches],
            "attached_events": list(first_b.meta.get("attached_events", ())),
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
            }
            for ver, prof in OBS_PROFILES.items()
        },
    }


def diff_catalog_snapshots(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two `catalog_snapshot()` records to audit backward-compatibility & merge impact (#532)."""
    old_plants = set(old["mech_plants"]["train"]) | set(old["mech_plants"]["eval"])
    new_plants = set(new["mech_plants"]["train"]) | set(new["mech_plants"]["eval"])
    added_plants = sorted(new_plants - old_plants)
    removed_plants = sorted(old_plants - new_plants)

    old_fmap = dict(old["linear_families"]["family_id_map"])
    new_fmap = dict(new["linear_families"]["family_id_map"])
    added_families = sorted(set(new_fmap) - set(old_fmap))
    removed_families = sorted(set(old_fmap) - set(new_fmap))
    renumbered_families = sorted(k for k in (set(old_fmap) & set(new_fmap)) if int(old_fmap[k]) != int(new_fmap[k]))

    old_mix = old["mixtures"]
    new_mix = new["mixtures"]
    changed_legacy_mixtures = sorted(
        m for m in old_mix if m not in new_mix or old_mix[m]["weights"] != new_mix[m]["weights"]
    )
    added_mixtures = sorted(set(new_mix) - set(old_mix))

    old_obs = old["obs_profiles"]
    new_obs = new["obs_profiles"]
    changed_obs_profiles = sorted(
        v
        for v in old_obs
        if v not in new_obs
        or old_obs[v].get("keys") != new_obs[v].get("keys")
        or old_obs[v].get("capabilities") != new_obs[v].get("capabilities")
    )

    old_lb = list(old["bench_suites"]["leaderboard"])
    new_lb = list(new["bench_suites"]["leaderboard"])
    old_specs = old["bench_suites"].get("specs", {})
    new_specs = new["bench_suites"].get("specs", {})
    changed_legacy_suites = sorted(
        s for s in old_lb if s not in new_lb or (s in old_specs and old_specs[s] != new_specs.get(s))
    )
    added_suites = sorted(set(new["bench_suites"]["registered"]) - set(old["bench_suites"]["registered"]))
    added_leaderboard_suites = sorted(set(new_lb) - set(old_lb))

    recompute_refs = sorted(set(changed_legacy_suites) | set(added_leaderboard_suites))
    return {
        "schema": "hflash-catalog-diff/1.0",
        "added_plants": added_plants,
        "removed_plants": removed_plants,
        "added_families": added_families,
        "removed_families": removed_families,
        "renumbered_families": renumbered_families,
        "added_mixtures": added_mixtures,
        "changed_legacy_mixtures": changed_legacy_mixtures,
        "added_suites": added_suites,
        "added_leaderboard_suites": added_leaderboard_suites,
        "changed_legacy_suites": changed_legacy_suites,
        "changed_obs_profiles": changed_obs_profiles,
        "legacy_tasks_affected": len(changed_legacy_suites) + len(removed_plants) + len(removed_families),
        "legacy_model_inputs_affected": len(changed_obs_profiles) + len(renumbered_families),
        "legacy_train_pools_changed": len(changed_legacy_mixtures),
        "legacy_leaderboard_changed": int(old_lb != new_lb) + len(changed_legacy_suites),
        "recompute_refs_needed": recompute_refs,
    }


def format_impact_report(diff: Mapping[str, Any]) -> str:
    """Format a concise merge-preview governance report from `diff_catalog_snapshots()` (#532)."""
    added_parts: list[str] = []
    if diff.get("added_plants"):
        added_parts.append(f"{len(diff['added_plants'])} mech plant(s)")
    if diff.get("added_families"):
        added_parts.append(f"{len(diff['added_families'])} linear family(ies)")
    if diff.get("added_suites"):
        added_parts.append(f"{len(diff['added_suites'])} suite(s)")
    added_str = ", ".join(added_parts) if added_parts else "none"
    recompute = ", ".join(diff.get("recompute_refs_needed", ())) or "none"
    return "\n".join(
        [
            f"Added                     : {added_str}",
            f"Legacy tasks affected     : {int(diff.get('legacy_tasks_affected', 0))}",
            f"Legacy model inputs diff  : {int(diff.get('legacy_model_inputs_affected', 0))}",
            f"Legacy train pools diff   : {int(diff.get('legacy_train_pools_changed', 0))}",
            f"Legacy leaderboard diff   : {int(diff.get('legacy_leaderboard_changed', 0))}",
            f"Recompute refs needed     : {recompute}",
        ]
    )


__all__ = [
    "BUILD_ONLY_TASK_FIELDS",
    "CompiledTask",
    "EXPERIMENT_MUTABLE_TASK_FIELDS",
    "ScenarioSpec",
    "SuiteRecipe",
    "SupplyCapEvent",
    "TaskSpec",
    "attach_supply_cap",
    "catalog_snapshot",
    "compile_batch",
    "compile_task",
    "diff_catalog_snapshots",
    "format_impact_report",
    "load_task",
]
