"""MIT-clean core mechanistic plant suite (24 families, zero third-party source code)."""
from __future__ import annotations

from importlib import import_module
from typing import Callable

from hflash.engine.solver import Plant
from hflash.plants.core_suite.plants import (
    bio,
    btcol,
    column,
    debut,
    evap,
    excstr,
    furnace,
    gasnet,
    hexnet,
    meoh,
    ph,
    qtank,
    vdv,
)


def _late(module: str, name: str) -> Callable[[], Plant]:
    def _build() -> Plant:
        return getattr(import_module(module), name)()

    _build.__name__ = name
    return _build


# Default pool (15 MIT families)
POOL_CORE: dict[str, Callable[[], Plant]] = {
    "qtank": qtank,
    "ph": ph,
    "vdv": vdv,
    "excstr": excstr,
    "bio": bio,
    "evap": evap,
    "furnace": furnace,
    "gasnet": gasnet,
    "hex": hexnet,
    "column": column,
    "bldg": _late("hflash.plants.core_suite.bldg", "bldg"),
    "comp": _late("hflash.plants.core_suite.comp", "comp"),
    "rsr": _late("hflash.plants.core_suite.rsr", "rsr"),
    "amm": _late("hflash.plants.core_suite.amm", "amm"),
    "heater": _late("hflash.plants.core_suite.heater", "heater"),
}

# Large-scale held-out subset (4 MIT families; part of the 9-family permanent held-out core set)
LARGE_CORE: dict[str, Callable[[], Plant]] = {
    "bsm1": _late("hflash.plants.core_suite.bsm1", "bsm1"),
    "btcol": btcol,
    "meoh": meoh,
    "debut": debut,
}

# Permanent held-out core pool (9 MIT families: 4 large-scale + 5 classic held-out; exact match to MECH_HELDOUT_CORE_FAMILIES)
HELDOUT_CORE: dict[str, Callable[[], Plant]] = {
    **LARGE_CORE,
    **{q: _late("hflash.plants.core_suite.heldout", q) for q in ("boiler", "wo", "mma", "cryst", "boiler2")},
}

# Complete 24-family MIT-clean registry (15 dev pool + 9 permanent held-out)
CORE_PLANTS: dict[str, Callable[[], Plant]] = {**POOL_CORE, **HELDOUT_CORE}

CORE_META: dict[str, dict[str, object]] = {
    name: {
        "license": "MIT",
        "suite": "core_suite",
        "tier": ("heldout" if name in HELDOUT_CORE else "pool"),
        "heldout": name in HELDOUT_CORE,
        "large": name in LARGE_CORE,
        "has_interlock": name in ("excstr", "comp", "amm", "btcol", "meoh", "debut", "boiler", "boiler2"),
    }
    for name in CORE_PLANTS
}

__all__ = [
    "CORE_META",
    "CORE_PLANTS",
    "HELDOUT_CORE",
    "LARGE_CORE",
    "POOL_CORE",
]
