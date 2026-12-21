"""hflash: standalone GPU-batched process control simulator, mechanistic plant registry, and AIOGym Bench.

Top-level symbols are exposed lazily (PEP 562) so importing `hflash` or
`hflash.protocol` works without a hard `torch` dependency (NumPy only).
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

# Protocol types have zero PyTorch dependency and are always available eagerly.
from hflash.protocol import (
    DEFAULT_OBS_VERSION,
    OBS_KEYS,
    OBS_KEYS_V2,
    OBS_KEYS_V3,
    OBS_PROFILES,
    Obs,
    ObsProfile,
    PublicSpec,
    get_obs_profile,
    require_obs_capabilities,
)

if TYPE_CHECKING:
    from hflash.bench import (
        FrozenScale,
        PrivilegedRunner,
        PublicRunner,
        build_suite_batches,
        conform,
        freeze_pack,
        get_suite,
        list_suites,
        thaw_pack,
    )
    from hflash.compose import (
        CompiledTask,
        ScenarioSpec,
        SlewDegradeEvent,
        SuiteRecipe,
        SupplyCapEvent,
        TaskSpec,
        attach_slew_degrade,
        attach_supply_cap,
        catalog_snapshot,
        compile_batch,
        compile_task,
        diff_catalog_snapshots,
        format_impact_report,
        load_task,
        resolve_recipe_fields,
        summarize_event_realization,
        summarize_faults,
    )
    from hflash.control import (
        AdaptiveMPC,
        ExactLinearNow,
        Hold,
        OracleNMPC,
        StaticMPC,
        StepTestMPC,
        TeacherSidecar,
        compute_frozen_oracle_anchor,
    )
    from hflash.core import (
        FaultSpec,
        PhysicsState,
        ProcessBatch,
        SimState,
        StepOut,
        extract_physics_state as physics_state,
        observe,
        reset,
        resume,
        step,
        step_pure,
    )
    from hflash.envs import make, make_vec
    from hflash.plants import (
        FAMILIES,
        FAMILY_MAP_VERSION,
        LEGACY_FAMILY_ID_MAP,
        MIXTURES,
        build,
        build_mech,
        build_val_slices_v2,
        freeze_mech,
        get_plant,
        list_plants,
        next_window,
        thaw_mech,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Envs
    "make": ("hflash.envs", "make"),
    "make_vec": ("hflash.envs", "make_vec"),
    # Core kernel & types
    "FaultSpec": ("hflash.core", "FaultSpec"),
    "PhysicsState": ("hflash.core", "PhysicsState"),
    "ProcessBatch": ("hflash.core", "ProcessBatch"),
    "SimState": ("hflash.core", "SimState"),
    "StepOut": ("hflash.core", "StepOut"),
    "reset": ("hflash.core", "reset"),
    "resume": ("hflash.core", "resume"),
    "observe": ("hflash.core", "observe"),
    "step": ("hflash.core", "step"),
    "step_pure": ("hflash.core", "step_pure"),
    "physics_state": ("hflash.core", "extract_physics_state"),
    # Plants & builders
    "FAMILIES": ("hflash.plants", "FAMILIES"),
    "FAMILY_MAP_VERSION": ("hflash.plants", "FAMILY_MAP_VERSION"),
    "LEGACY_FAMILY_ID_MAP": ("hflash.plants", "LEGACY_FAMILY_ID_MAP"),
    "MIXTURES": ("hflash.plants", "MIXTURES"),
    # Declarative composition & catalog (#522 / #527 / #538)
    "CompiledTask": ("hflash.compose", "CompiledTask"),
    "ScenarioSpec": ("hflash.compose", "ScenarioSpec"),
    "SlewDegradeEvent": ("hflash.compose", "SlewDegradeEvent"),
    "SuiteRecipe": ("hflash.compose", "SuiteRecipe"),
    "SupplyCapEvent": ("hflash.compose", "SupplyCapEvent"),
    "TaskSpec": ("hflash.compose", "TaskSpec"),
    "attach_slew_degrade": ("hflash.compose", "attach_slew_degrade"),
    "attach_supply_cap": ("hflash.compose", "attach_supply_cap"),
    "catalog_snapshot": ("hflash.compose", "catalog_snapshot"),
    "compile_batch": ("hflash.compose", "compile_batch"),
    "compile_task": ("hflash.compose", "compile_task"),
    "diff_catalog_snapshots": ("hflash.compose", "diff_catalog_snapshots"),
    "format_impact_report": ("hflash.compose", "format_impact_report"),
    "load_task": ("hflash.compose", "load_task"),
    "resolve_recipe_fields": ("hflash.compose", "resolve_recipe_fields"),
    "summarize_event_realization": ("hflash.compose", "summarize_event_realization"),
    "summarize_faults": ("hflash.compose", "summarize_faults"),
    "build": ("hflash.plants", "build"),
    "build_mech": ("hflash.plants", "build_mech"),
    "build_val_slices_v2": ("hflash.plants", "build_val_slices_v2"),
    "next_window": ("hflash.plants", "next_window"),
    "freeze_mech": ("hflash.plants", "freeze_mech"),
    "thaw_mech": ("hflash.plants", "thaw_mech"),
    "get_plant": ("hflash.plants", "get_plant"),
    "list_plants": ("hflash.plants", "list_plants"),
    # Reference controllers & Oracle
    "Hold": ("hflash.control", "Hold"),
    "StaticMPC": ("hflash.control", "StaticMPC"),
    "StepTestMPC": ("hflash.control", "StepTestMPC"),
    "AdaptiveMPC": ("hflash.control", "AdaptiveMPC"),
    "OracleNMPC": ("hflash.control", "OracleNMPC"),
    "ExactLinearNow": ("hflash.control", "ExactLinearNow"),
    "TeacherSidecar": ("hflash.control", "TeacherSidecar"),
    "compute_frozen_oracle_anchor": ("hflash.control", "compute_frozen_oracle_anchor"),
    # AIOGym Bench
    "FrozenScale": ("hflash.bench", "FrozenScale"),
    "PublicRunner": ("hflash.bench", "PublicRunner"),
    "PrivilegedRunner": ("hflash.bench", "PrivilegedRunner"),
    "conform": ("hflash.bench", "conform"),
    "list_suites": ("hflash.bench", "list_suites"),
    "get_suite": ("hflash.bench", "get_suite"),
    "build_suite_batches": ("hflash.bench", "build_suite_batches"),
    "freeze_pack": ("hflash.bench", "freeze_pack"),
    "thaw_pack": ("hflash.bench", "thaw_pack"),
}

__all__ = [
    "__version__",
    "AdaptiveMPC",
    "CompiledTask",
    "DEFAULT_OBS_VERSION",
    "ExactLinearNow",
    "FAMILIES",
    "FAMILY_MAP_VERSION",
    "FaultSpec",
    "FrozenScale",
    "Hold",
    "LEGACY_FAMILY_ID_MAP",
    "MIXTURES",
    "OBS_KEYS",
    "OBS_KEYS_V2",
    "OBS_KEYS_V3",
    "OBS_PROFILES",
    "Obs",
    "ObsProfile",
    "OracleNMPC",
    "PhysicsState",
    "PrivilegedRunner",
    "ProcessBatch",
    "PublicRunner",
    "PublicSpec",
    "ScenarioSpec",
    "SimState",
    "SlewDegradeEvent",
    "StaticMPC",
    "StepOut",
    "StepTestMPC",
    "SuiteRecipe",
    "SupplyCapEvent",
    "TaskSpec",
    "TeacherSidecar",
    "attach_slew_degrade",
    "attach_supply_cap",
    "build",
    "build_mech",
    "build_suite_batches",
    "build_val_slices_v2",
    "catalog_snapshot",
    "compile_batch",
    "compile_task",
    "compute_frozen_oracle_anchor",
    "conform",
    "diff_catalog_snapshots",
    "format_impact_report",
    "freeze_mech",
    "freeze_pack",
    "get_obs_profile",
    "get_plant",
    "get_suite",
    "list_plants",
    "list_suites",
    "load_task",
    "make",
    "make_vec",
    "next_window",
    "observe",
    "physics_state",
    "require_obs_capabilities",
    "reset",
    "resolve_recipe_fields",
    "resume",
    "step",
    "step_pure",
    "summarize_event_realization",
    "summarize_faults",
    "thaw_mech",
    "thaw_pack",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'hflash' has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
