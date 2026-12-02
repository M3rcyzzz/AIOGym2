"""Attributed evaluation mechanistic plants module (6 entries, isolated from MIT modules for license clarity).

All 6 entries belong to the unified Evaluation split (`split='eval'`) and carry explicit upstream
provenance and `LICENSE_NOTICE` metadata. No original third-party Fortran, C, MATLAB, or compiled
binary files are distributed here.
"""
from __future__ import annotations

from importlib import import_module
from typing import Callable

from hflash.engine.solver import Plant

LICENSE_NOTICE = (
    "hflash.plants.contrib_suite isolates 6 industrial benchmark entries whose upstream numerical "
    "constants, network topology, or model formulations originate from third-party projects or "
    "publications with non-MIT or unspecified licenses (GasLib-24 CC BY 3.0 / morgen BSD-2-Clause / "
    "TRR154 Apache-2.0; TEP, VAM, IFAC PID 2018 Refrigeration, and Badgwell Heater without explicit "
    "upstream OSI license). MIT copyright applies strictly to the original hflash expression wrappers."
)


def _late(module: str, name: str) -> Callable[[], Plant]:
    def _build() -> Plant:
        return getattr(import_module(module), name)()

    _build.__name__ = name
    return _build


CONTRIB_PLANTS: dict[str, Callable[[], Plant]] = {
    "tep": _late("hflash.plants.contrib_suite.tep", "tep"),
    "tep9": _late("hflash.plants.contrib_suite.tep", "tep9"),
    "vam": _late("hflash.plants.contrib_suite.vam", "vam"),
    "gaslib": _late("hflash.plants.contrib_suite.gaslib", "gaslib"),
    "refrig": _late("hflash.plants.contrib_suite.refrig", "refrig"),
    "badgwell": _late("hflash.plants.contrib_suite.badgwell", "badgwell"),
}

CONTRIB_META: dict[str, dict[str, object]] = {
    "tep": {
        "suite": "contrib_suite",
        "upstream_license": "none-stated",
        "citation": "Downs & Vogel (1993), Comput. Chem. Eng. 17(3); Ricker (1996), J. Process Control 6(4)",
        "has_interlock": True,
        "module": "hflash.plants.contrib_suite.tep",
    },
    "tep9": {
        "suite": "contrib_suite",
        "upstream_license": "none-stated",
        "citation": "Downs & Vogel (1993), Comput. Chem. Eng. 17(3); Ricker (1996), J. Process Control 6(4)",
        "has_interlock": True,
        "module": "hflash.plants.contrib_suite.tep",
    },
    "vam": {
        "suite": "contrib_suite",
        "upstream_license": "none-stated",
        "citation": "Luyben & Tyreus (1998), Comput. Chem. Eng. 22; Chen et al. (2003), Ind. Eng. Chem. Res. 42",
        "has_interlock": False,
        "module": "hflash.plants.contrib_suite.vam",
    },
    "gaslib": {
        "suite": "contrib_suite",
        "upstream_license": "CC-BY-3.0 / BSD-2-Clause / Apache-2.0",
        "citation": "Pfetsch et al. (2015) GasLib-24; Himpe et al. (2021) morgen; TRR154",
        "has_interlock": False,
        "module": "hflash.plants.contrib_suite.gaslib",
    },
    "refrig": {
        "suite": "contrib_suite",
        "upstream_license": "none-stated",
        "citation": "Bejarano et al. (2018), IFAC PID 2018 Refrigeration Benchmark (UNED)",
        "has_interlock": False,
        "module": "hflash.plants.contrib_suite.refrig",
    },
    "badgwell": {
        "suite": "contrib_suite",
        "upstream_license": "none-stated",
        "citation": "Badgwell (1998), MPC Workshop Fired Heater Benchmark (Georgia Tech mpcsim)",
        "has_interlock": False,
        "module": "hflash.plants.contrib_suite.badgwell",
    },
}

__all__ = [
    "CONTRIB_META",
    "CONTRIB_PLANTS",
    "LICENSE_NOTICE",
]
