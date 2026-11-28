"""hflash: standalone GPU-batched differentiable process control simulator and AIOGym-Bench H5.

Top-level symbols are exposed lazily (PEP 562) so importing `hflash` or
`hflash.protocol` works without a hard `torch` dependency (NumPy only).
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

# Protocol types have zero PyTorch dependency and are always available eagerly.
from hflash.protocol import OBS_KEYS, Obs, PublicSpec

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
    from hflash.control import (
        AdaptiveMPC,
        ExactLinearNow,
        Hold,
        OracleNMPC,
        SIMCPI,
        StaticMPC,
        StepTestMPC,
        TeacherSidecar,
        compute_frozen_oracle_anchor,
    )
    from hflash.core import (
        FaultSpec,
        GradConfig,
        PhysicsState,
        ProcessBatch,
        SimState,
        StepOut,
        detach_state,
        extract_physics_state as physics_state,
        observe,
        reset,
        resume,
        step,
        step_pure,
    )
    from hflash.envs import DiffEnv, make, make_vec
    from hflash.plants import (
        FAMILIES,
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
    "DiffEnv": ("hflash.envs", "DiffEnv"),
    # Core kernel & types
    "FaultSpec": ("hflash.core", "FaultSpec"),
    "GradConfig": ("hflash.core", "GradConfig"),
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
    "detach_state": ("hflash.core", "detach_state"),
    # Plants & builders
    "FAMILIES": ("hflash.plants", "FAMILIES"),
    "MIXTURES": ("hflash.plants", "MIXTURES"),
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
    "SIMCPI": ("hflash.control", "SIMCPI"),
    "StaticMPC": ("hflash.control", "StaticMPC"),
    "StepTestMPC": ("hflash.control", "StepTestMPC"),
    "AdaptiveMPC": ("hflash.control", "AdaptiveMPC"),
    "OracleNMPC": ("hflash.control", "OracleNMPC"),
    "ExactLinearNow": ("hflash.control", "ExactLinearNow"),
    "TeacherSidecar": ("hflash.control", "TeacherSidecar"),
    "compute_frozen_oracle_anchor": ("hflash.control", "compute_frozen_oracle_anchor"),
    # AIOGym-Bench H5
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
    "DiffEnv",
    "ExactLinearNow",
    "FAMILIES",
    "FaultSpec",
    "FrozenScale",
    "GradConfig",
    "Hold",
    "MIXTURES",
    "OBS_KEYS",
    "Obs",
    "OracleNMPC",
    "PhysicsState",
    "PrivilegedRunner",
    "ProcessBatch",
    "PublicRunner",
    "PublicSpec",
    "SIMCPI",
    "SimState",
    "StaticMPC",
    "StepOut",
    "StepTestMPC",
    "TeacherSidecar",
    "build",
    "build_mech",
    "build_suite_batches",
    "build_val_slices_v2",
    "compute_frozen_oracle_anchor",
    "conform",
    "detach_state",
    "freeze_mech",
    "freeze_pack",
    "get_plant",
    "get_suite",
    "list_plants",
    "list_suites",
    "make",
    "make_vec",
    "next_window",
    "observe",
    "physics_state",
    "reset",
    "resume",
    "step",
    "step_pure",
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
