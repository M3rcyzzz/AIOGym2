"""Mechanistic plant suites (38 families), unified registry, differentiable prior, and mech builder."""

from hflash.plants.contrib_suite import CONTRIB_META, CONTRIB_PLANTS, LICENSE_NOTICE
from hflash.plants.core_suite import CORE_META, CORE_PLANTS, HELDOUT_CORE, LARGE_CORE, POOL_CORE
from hflash.plants.mech_builder import build_mech, freeze_mech, next_mech_window, plant_fingerprint, thaw_mech
from hflash.plants.modern_suite import MODERN_META, MODERN_PLANTS
from hflash.plants.prior import (
    DMAX,
    FAMILIES,
    FAMILY_IDS,
    HORIZON,
    MIXTURES,
    NSEG,
    SIZES,
    VAL_SLICES_V2,
    Menu,
    build,
    build_val_slices_v2,
    check_constrained_or_parked,
    check_operating_point,
    check_ramp_path,
    concat_batches,
    next_window,
    operable_interior,
    optimum,
    solve_steady,
)
from hflash.plants.registry import REGISTRY, SUITES, PlantInfo, get_plant, list_plants, pool

ALL_PLANTS = {**CORE_PLANTS, **MODERN_PLANTS, **CONTRIB_PLANTS}

__all__ = [
    "ALL_PLANTS",
    "CONTRIB_META",
    "CONTRIB_PLANTS",
    "CORE_META",
    "CORE_PLANTS",
    "DMAX",
    "FAMILIES",
    "FAMILY_IDS",
    "HELDOUT_CORE",
    "HORIZON",
    "LARGE_CORE",
    "LICENSE_NOTICE",
    "MIXTURES",
    "MODERN_META",
    "MODERN_PLANTS",
    "NSEG",
    "POOL_CORE",
    "PlantInfo",
    "REGISTRY",
    "SIZES",
    "SUITES",
    "VAL_SLICES_V2",
    "Menu",
    "build",
    "build_mech",
    "build_val_slices_v2",
    "check_constrained_or_parked",
    "check_operating_point",
    "check_ramp_path",
    "concat_batches",
    "freeze_mech",
    "get_plant",
    "list_plants",
    "next_mech_window",
    "next_window",
    "operable_interior",
    "optimum",
    "plant_fingerprint",
    "pool",
    "solve_steady",
    "thaw_mech",
]
