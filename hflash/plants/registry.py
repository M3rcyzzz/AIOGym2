"""Unified registry of all 54 mechanistic process plants in hflash.

Taxonomy (unified across training, evaluation, Studio, and docs):
  - `split="train"` (34 mechanistic training scenes, `scene_kind="mech"`):
      15 from `core_suite` + 3 from `modern_suite` + 16 from `pretrain_suite`
      (paired with 14 generated linear training families in `hflash.plants.prior`, plus
      auxiliary multi-unit compositional networks and physical-time `PhysicalField` arenas
      exported from `hflash.plants`).
  - `split="eval"`  (20 mechanistic evaluation scenes, `scene_kind="mech"`):
      14 MIT-licensed evaluation plants (9 `core_suite` + 5 `modern_suite`) + 6 third-party attributed
      industrial evaluation plants (`contrib_suite`, opt-out via `include_contrib=False`).

Internal implementation modules (`core_suite`, `modern_suite`, `pretrain_suite`, `contrib_suite`) remain available for
backward compatibility and license isolation, while `split` (`"train"` | `"eval"`) is the canonical
user-facing partition.

All metadata (`nx`, `nmv`, `ncv`, `has_trip`, `regime_tags`, `domain`, `license`, `split`, `heldout`)
is stored statically so importing this module requires zero symbolic graph compilation; `Plant`
instances are constructed lazily on demand and cached in `pool()`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Optional, Sequence, Union

from hflash.engine.solver import Plant
from hflash.plants.contrib_suite import CONTRIB_META, CONTRIB_PLANTS
from hflash.plants.core_suite import CORE_PLANTS, HELDOUT_CORE
from hflash.plants.modern_suite import MODERN_META, MODERN_PLANTS
from hflash.plants.pretrain_suite import PRETRAIN_META, PRETRAIN_PLANTS


@dataclass(frozen=True)
class PlantInfo:
    """Static metadata and lazy builder for one registered mechanistic plant family."""

    name: str
    suite: str
    domain: str
    regime_tags: tuple[str, ...]
    license: str
    heldout: bool
    has_trip: bool
    nx: int
    nmv: int
    ncv: int
    builder: Callable[[], Plant]
    nd: int = 0
    nq: int = 0
    ny: int = 0
    dt: float = 1.0
    is_dae: bool = False
    split: Literal["train", "eval"] = "train"
    scene_kind: Literal["mech", "gen"] = "mech"

    def build(self) -> Plant:
        """Construct a fresh symbolic `Plant` instance."""
        return self.builder()


# Static metadata tables verified against every symbolic Plant definition
_CORE_SPECS: dict[str, tuple[str, tuple[str, ...], bool, int, int, int, int, int, int, float, bool]] = {
    # name: (domain, regime_tags, has_trip, nx, nmv, ncv, nd, nq, ny, dt, is_dae)
    "qtank": ("hydraulics", ("mimo_coupling", "rhp_zero", "level_dynamics"), False, 4, 2, 4, 0, 0, 4, 10.0, False),
    "ph": ("chemical_neutralization", ("dae", "ph_titration", "strong_nonlinear", "steep_sigmoid"), False, 4, 2, 2, 0, 3, 2, 10.0, True),
    "vdv": ("chemical_reactor", ("rhp_zero", "gain_reversal", "nonlinear_kinetics"), False, 4, 2, 4, 0, 2, 4, 20.0, False),
    "excstr": ("chemical_reactor", ("exothermic", "thermal_runaway", "gain_reversal", "safety_interlock"), True, 4, 2, 4, 0, 2, 4, 5.0, False),
    "bio": ("bioprocess", ("substrate_inhibition", "nonlinear_kinetics", "slow_dynamics"), False, 3, 2, 3, 0, 0, 3, 900.0, False),
    "evap": ("separation", ("integrating_level", "mimo_coupling", "nonlinear_kinetics"), False, 3, 3, 4, 1, 3, 5, 60.0, False),
    "furnace": ("thermal_fired_heater", ("mimo_coupling", "pass_balance", "fast_dynamics"), False, 10, 3, 5, 1, 2, 6, 5.0, False),
    "gasnet": ("gas_network", ("pressure_dynamics", "compressible_flow"), False, 3, 2, 3, 1, 2, 4, 60.0, False),
    "hex": ("heat_transfer", ("distributed_thermal", "bypass_control", "transport_lag"), False, 18, 2, 3, 1, 4, 4, 10.0, False),
    "column": ("petrochemical", ("distillation", "high_purity_nonlinearity", "high_rga", "mimo_coupling"), False, 82, 2, 4, 1, 2, 5, 300.0, False),
    "bldg": ("hvac_building", ("thermal_zone", "multi_timescale", "slow_dynamics"), False, 13, 3, 5, 1, 2, 6, 900.0, False),
    "comp": ("turbomachinery", ("surge_boundary", "gain_reversal", "fast_dynamics", "safety_interlock"), True, 4, 2, 4, 1, 1, 5, 1.0, False),
    "rsr": ("chemical_plant", ("recycle_loop", "integrating_level", "mimo_coupling"), False, 46, 3, 5, 1, 1, 6, 180.0, False),
    "amm": ("chemical_reactor", ("exothermic", "thermal_recycle", "distributed_thermal", "safety_interlock"), True, 60, 3, 7, 2, 2, 9, 30.0, False),
    "heater": ("thermal_fired_heater", ("distributed_thermal", "mimo_coupling", "pass_balance"), False, 70, 4, 9, 2, 2, 11, 30.0, False),
    "bsm1": ("wastewater", ("bioprocess", "large_scale", "multi_timescale", "recycle_loop"), False, 145, 4, 7, 1, 2, 8, 900.0, False),
    "btcol": ("petrochemical", ("distillation", "large_scale", "high_purity_nonlinearity", "safety_interlock"), True, 67, 3, 16, 1, 4, 17, 60.0, False),
    "meoh": ("petrochemical", ("distillation", "large_scale", "nonideal_nrtl", "safety_interlock"), True, 61, 3, 16, 1, 4, 17, 60.0, False),
    "debut": ("refining", ("distillation", "large_scale", "multicomponent", "safety_interlock"), True, 193, 3, 16, 1, 4, 17, 60.0, False),
    "boiler": ("power_steam", ("rhp_zero", "shrink_and_swell", "integrating_level", "safety_interlock"), True, 3, 3, 4, 0, 2, 4, 10.0, False),
    "wo": ("chemical_reactor", ("recycle_loop", "nonlinear_kinetics", "mimo_coupling"), False, 10, 3, 5, 0, 1, 5, 120.0, False),
    "mma": ("polymerization", ("exothermic", "nonlinear_kinetics", "grade_sensitivity"), False, 5, 2, 4, 1, 2, 5, 60.0, False),
    "cryst": ("separation", ("population_balance", "slow_dynamics", "nonlinear_kinetics"), False, 6, 2, 4, 1, 1, 5, 600.0, False),
    "boiler2": ("power_steam", ("rhp_zero", "shrink_and_swell", "integrating_level", "safety_interlock"), True, 4, 3, 4, 0, 1, 4, 10.0, False),
}

_MODERN_DIMS: dict[str, tuple[int, int, int, int, int, int, float, bool]] = {
    # name: (nx, nmv, ncv, nd, nq, ny, dt, is_dae)
    "fccu": (8, 3, 7, 1, 2, 8, 30.0, False),
    "multidelay_col": (67, 3, 4, 1, 1, 5, 12.0, False),
    "fedbatch_bio": (7, 3, 6, 1, 2, 7, 300.0, False),
    "dc_chiller": (6, 3, 6, 2, 0, 8, 15.0, False),
    "pem_elec": (5, 4, 7, 1, 1, 8, 5.0, False),
    "heat_rxn": (10, 3, 5, 1, 2, 6, 15.0, False),
    "headbox": (10, 3, 5, 1, 2, 6, 2.0, False),
    "interacting_tanks": (5, 4, 6, 1, 1, 7, 30.0, False),
}

_PRETRAIN_DIMS: dict[str, tuple[int, int, int, int, int, int, float, bool]] = {
    # name: (nx, nmv, ncv, nd, nq, ny, dt, is_dae)
    "plantwide_rxn_col": (14, 8, 12, 1, 1, 13, 30.0, False),
    "plantwide_rxn_utility": (16, 12, 16, 2, 1, 18, 30.0, False),
    "plantwide_dual_train": (20, 16, 19, 2, 1, 21, 30.0, False),
    "semicon_rtp": (10, 6, 8, 1, 1, 9, 1.0, False),
    "hrsg_steam_net": (10, 5, 8, 1, 1, 9, 10.0, False),
    "cryo_heatpump": (8, 4, 7, 1, 1, 8, 5.0, False),
    "petlyuk_dwcol": (12, 5, 8, 1, 1, 9, 60.0, False),
    "polymer_extruder": (8, 4, 7, 1, 1, 8, 5.0, False),
    "rotary_kiln": (10, 4, 7, 1, 1, 8, 30.0, False),
    "microgrid_bess_hx": (9, 5, 8, 1, 1, 9, 5.0, False),
    "exothermic_cstr_direct": (5, 4, 5, 1, 1, 6, 20.0, False),
    "mixing_tank_cascade": (6, 4, 5, 1, 1, 6, 20.0, False),
    "district_cooling_2z": (7, 7, 10, 1, 1, 11, 20.0, False),
    "district_cooling_4z": (11, 13, 16, 1, 1, 17, 20.0, False),
    "district_cooling_6z": (15, 19, 22, 1, 1, 23, 20.0, False),
    "transport_inventory_net": (12, 8, 11, 1, 1, 12, 15.0, False),
}

_CONTRIB_SPECS: dict[str, tuple[str, tuple[str, ...], bool, int, int, int, int, int, int, float, bool]] = {
    "tep": ("chemical_plant", ("plantwide", "recycle_loop", "large_scale", "safety_interlock"), True, 60, 4, 17, 0, 8, 17, 1200.0, False),
    "tep9": ("chemical_plant", ("plantwide", "recycle_loop", "large_scale", "many_mv", "safety_interlock"), True, 60, 9, 17, 0, 8, 17, 1200.0, False),
    "vam": ("petrochemical", ("plantwide", "recycle_loop", "large_scale", "many_mv"), False, 312, 6, 22, 0, 4, 22, 600.0, False),
    "gaslib": ("gas_network", ("large_scale", "compressible_flow", "distributed_network"), False, 186, 4, 9, 5, 1, 9, 600.0, False),
    "refrig": ("refrigeration", ("dae", "two_phase", "mimo_coupling", "nonlinear_cop"), False, 4, 2, 5, 4, 3, 5, 5.0, True),
    "badgwell": ("thermal_fired_heater", ("distributed_thermal", "mimo_coupling", "pass_balance"), False, 28, 3, 5, 2, 0, 5, 60.0, False),
}


def _build_registry() -> dict[str, PlantInfo]:
    reg: dict[str, PlantInfo] = {}
    for name, builder in CORE_PLANTS.items():
        domain, tags, has_trip, nx, nmv, ncv, nd, nq, ny, dt, is_dae = _CORE_SPECS[name]
        is_eval = name in HELDOUT_CORE
        reg[name] = PlantInfo(
            name=name,
            suite="core_suite",
            domain=domain,
            regime_tags=tags,
            license="MIT",
            heldout=is_eval,
            has_trip=has_trip,
            nx=nx,
            nmv=nmv,
            ncv=ncv,
            builder=builder,
            nd=nd,
            nq=nq,
            ny=ny,
            dt=dt,
            is_dae=is_dae,
            split=("eval" if is_eval else "train"),
            scene_kind="mech",
        )
    for name, builder in MODERN_PLANTS.items():
        meta = MODERN_META[name]
        nx, nmv, ncv, nd, nq, ny, dt, is_dae = _MODERN_DIMS[name]
        is_eval = bool(meta["heldout_recommended"])
        reg[name] = PlantInfo(
            name=name,
            suite="modern_suite",
            domain=str(meta["domain"]),
            regime_tags=tuple(str(t) for t in meta["regime_tags"]),
            license=str(meta["license"]),
            heldout=is_eval,
            has_trip=True,
            nx=nx,
            nmv=nmv,
            ncv=ncv,
            builder=builder,
            nd=nd,
            nq=nq,
            ny=ny,
            dt=dt,
            is_dae=is_dae,
            split=("eval" if is_eval else "train"),
            scene_kind="mech",
        )
    for name, builder in PRETRAIN_PLANTS.items():
        meta = PRETRAIN_META[name]
        nx, nmv, ncv, nd, nq, ny, dt, is_dae = _PRETRAIN_DIMS[name]
        reg[name] = PlantInfo(
            name=name,
            suite="pretrain_suite",
            domain=str(meta["domain"]),
            regime_tags=tuple(str(t) for t in meta["regime_tags"]),
            license=str(meta["license"]),
            heldout=False,
            has_trip=True,
            nx=nx,
            nmv=nmv,
            ncv=ncv,
            builder=builder,
            nd=nd,
            nq=nq,
            ny=ny,
            dt=dt,
            is_dae=is_dae,
            split="train",
            scene_kind="mech",
        )
    for name, builder in CONTRIB_PLANTS.items():
        meta = CONTRIB_META[name]
        domain, tags, has_trip, nx, nmv, ncv, nd, nq, ny, dt, is_dae = _CONTRIB_SPECS[name]
        reg[name] = PlantInfo(
            name=name,
            suite="contrib_suite",
            domain=domain,
            regime_tags=tags,
            license=str(meta["upstream_license"]),
            heldout=True,
            has_trip=has_trip,
            nx=nx,
            nmv=nmv,
            ncv=ncv,
            builder=builder,
            nd=nd,
            nq=nq,
            ny=ny,
            dt=dt,
            is_dae=is_dae,
            split="eval",
            scene_kind="mech",
        )
    return reg


REGISTRY: dict[str, PlantInfo] = _build_registry()
SUITES: tuple[str, ...] = ("core_suite", "modern_suite", "pretrain_suite", "contrib_suite")
SPLITS: tuple[str, ...] = ("train", "eval")
SCENE_KINDS: tuple[str, ...] = ("mech", "gen")
_PLANT_CACHE: dict[str, Plant] = {}


def get_plant(name: str, *, include_contrib: bool = True) -> PlantInfo:
    """Return `PlantInfo` metadata for registered plant `name`.

    Raises `KeyError` if unknown or if the plant belongs to `contrib_suite` while `include_contrib=False`.
    """
    if name not in REGISTRY:
        raise KeyError(f"Unknown plant {name!r}. Available ({len(REGISTRY)}): {', '.join(REGISTRY)}")
    info = REGISTRY[name]
    if not include_contrib and info.suite == "contrib_suite":
        raise KeyError(f"Plant {name!r} belongs to contrib_suite (pass include_contrib=True to allow it)")
    return info


def list_plants(
    *,
    split: Optional[str] = None,
    suite: Optional[str] = None,
    heldout: Optional[bool] = None,
    tag: Optional[str] = None,
    include_contrib: bool = True,
) -> list[PlantInfo]:
    """Filter registered mechanistic plants by split (`'train'` | `'eval'`), suite, heldout flag, regime tag, and contrib opt-in."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    if suite is not None and suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {SUITES}")
    out: list[PlantInfo] = []
    for info in REGISTRY.values():
        if not include_contrib and info.suite == "contrib_suite":
            continue
        if split is not None and info.split != split:
            continue
        if suite is not None and info.suite != suite:
            continue
        if heldout is not None and info.heldout != bool(heldout):
            continue
        if tag is not None and tag not in info.regime_tags:
            continue
        out.append(info)
    return out


def pool(
    names: Optional[Sequence[str] | str] = None,
    *,
    include_contrib: bool = True,
) -> list[Plant]:
    """Instantiate (with per-process caching) and return `Plant` objects for `names`.

    If `names` is None, returns all mechanistic training plants (`split='train'`).
    If `names` is a split (`'train'`, `'eval'`) or module suite name (`'core_suite'`,
    `'modern_suite'`, `'pretrain_suite'`, `'contrib_suite'`), expands that group.
    """
    if names is None:
        selected = [info.name for info in list_plants(split="train", include_contrib=False)]
    elif isinstance(names, str):
        if names in SPLITS:
            selected = [info.name for info in list_plants(split=names, include_contrib=include_contrib)]
        elif names in SUITES:
            selected = [info.name for info in list_plants(suite=names, include_contrib=include_contrib)]
        else:
            selected = [names]
    else:
        selected = []
        for item in names:
            if isinstance(item, Plant):
                selected.append(item)  # type: ignore[arg-type]
            elif isinstance(item, str) and item in SPLITS:
                selected.extend(info.name for info in list_plants(split=item, include_contrib=include_contrib))
            elif isinstance(item, str) and item in SUITES:
                selected.extend(info.name for info in list_plants(suite=item, include_contrib=include_contrib))
            else:
                selected.append(str(item))

    out: list[Plant] = []
    for item in selected:
        if isinstance(item, Plant):
            out.append(item)
            continue
        info = get_plant(item, include_contrib=include_contrib)
        if info.name not in _PLANT_CACHE:
            _PLANT_CACHE[info.name] = info.builder()
        out.append(_PLANT_CACHE[info.name])
    return out


def resolve_plants(
    names: Sequence[str],
    *,
    plant_registry: Optional[Mapping[str, Union[Callable[[], Plant], Plant]]] = None,
    include_contrib: bool = True,
    allow_override: bool = False,
) -> dict[str, Plant]:
    """Resolve mechanistic plant names against built-in `REGISTRY` and per-call `plant_registry` (#526).

    Invariants:
      - `plant_registry` applies ONLY to this call (NEVER mutates global `REGISTRY` or `_PLANT_CACHE`).
      - Each external factory is invoked at most once per distinct requested plant name.
      - Name collision between `plant_registry` and built-in `REGISTRY` raises `ValueError` unless
        `allow_override=True`, naming the exact ambiguous plant(s).
      - Unknown plant names raise `KeyError` identifying the missing plant name.
      - Built-in `contrib_suite` plants require `include_contrib=True`.
    """
    ext: dict[str, Union[Callable[[], Plant], Plant]] = (
        {str(k): v for k, v in plant_registry.items()} if plant_registry is not None else {}
    )
    if ext and not allow_override:
        collisions = sorted(name for name in ext if name in REGISTRY)
        if collisions:
            raise ValueError(
                f"Ambiguous plant name(s) in plant_registry collide with built-in REGISTRY: {collisions}. "
                "Rename external plants or pass allow_registry_override=True explicitly (#526)."
            )

    resolved: dict[str, Plant] = {}
    for raw_name in names:
        pname = str(raw_name)
        if pname in resolved:
            continue
        if pname in ext:
            entry = ext[pname]
            if isinstance(entry, Plant):
                obj = entry
            elif callable(entry):
                obj = entry()
            else:
                raise TypeError(
                    f"plant_registry[{pname!r}] must be a callable returning a Plant (or a Plant), "
                    f"got {type(entry).__name__}"
                )
            if not isinstance(obj, Plant):
                raise TypeError(
                    f"plant_registry[{pname!r}]() returned {type(obj).__name__}, expected hflash.engine.solver.Plant"
                )
            if obj.name != pname:
                raise ValueError(
                    f"plant_registry[{pname!r}] returned Plant with mismatched name {obj.name!r} (#526)"
                )
            resolved[pname] = obj
            continue
        if pname in REGISTRY:
            info = get_plant(pname, include_contrib=include_contrib)
            if info.name not in _PLANT_CACHE:
                _PLANT_CACHE[info.name] = info.builder()
            resolved[pname] = _PLANT_CACHE[info.name]
            continue
        reg_hint = (
            f" or plant_registry (provided keys: {sorted(ext.keys())})"
            if ext
            else " (pass plant_registry={name: factory} to load external plants)"
        )
        raise KeyError(f"Unknown mechanistic plant {pname!r}: not found in built-in REGISTRY{reg_hint}")
    return resolved


__all__ = [
    "PlantInfo",
    "REGISTRY",
    "SCENE_KINDS",
    "SPLITS",
    "SUITES",
    "get_plant",
    "list_plants",
    "pool",
    "resolve_plants",
]
