"""Mechanistic plant suites for hflash: MIT-clean `core_suite` (24 families) and attributed `contrib_suite` (6 families)."""

from hflash.plants.core_suite import CORE_META, CORE_PLANTS, HELDOUT_CORE, LARGE_CORE, POOL_CORE
from hflash.plants.contrib_suite import CONTRIB_META, CONTRIB_PLANTS, LICENSE_NOTICE

ALL_PLANTS = {**CORE_PLANTS, **CONTRIB_PLANTS}

__all__ = [
    "ALL_PLANTS",
    "CONTRIB_META",
    "CONTRIB_PLANTS",
    "CORE_META",
    "CORE_PLANTS",
    "HELDOUT_CORE",
    "LARGE_CORE",
    "LICENSE_NOTICE",
    "POOL_CORE",
]
