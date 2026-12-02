"""AIOGym-Bench H5 suite registry and read-only legacy H4 archive reader.

Defines the 10 canonical H5 tracks:
  - Synthetic MIMO tracks:     `synth-12x5`, `synth-24x10`, `synth-48x20`
  - MIT-clean mechanistic:     `mech-dev` (18 families), `mech-heldout` (9 core + 5 modern = 14 families)
  - Attributed industrial:     `mech-industrial` (6 contrib_suite families)
  - Stress / adaptation:       `shift-12x5`, `fault-12x5`
  - Ablation (excluded from    `unpaired-12x5` (`ablation_of='synth-12x5'`, `counts_in_overall=False`)
    overall leaderboard mean):
  - Multi-rate cascade:        `cascade-2rate`

Uses lazy imports for `hflash.plants.prior` and `hflash.plants.mech_builder` so this module works
standalone or seamlessly alongside the full prior/mechanistic builders.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from hflash.bench.scale import BENCH_VERSION
from hflash.core.types import HORIZON, ProcessBatch

# Exact 14 MIT-clean permanent held-out mechanistic families (9 original MIT + 5 modern_suite)
MECH_HELDOUT_CORE_FAMILIES: tuple[str, ...] = (
    "boiler",
    "boiler2",
    "wo",
    "mma",
    "cryst",
    "btcol",
    "meoh",
    "debut",
    "bsm1",
)
MECH_HELDOUT_MODERN_FAMILIES: tuple[str, ...] = (
    "fccu",
    "fedbatch_bio",
    "dc_chiller",
    "pem_elec",
    "headbox",
)
MECH_HELDOUT_FAMILIES: tuple[str, ...] = MECH_HELDOUT_CORE_FAMILIES + MECH_HELDOUT_MODERN_FAMILIES

# 18 MIT-clean development mechanistic families (15 core pool + 3 non-heldout modern_suite)
MECH_DEV_FAMILIES: tuple[str, ...] = (
    "qtank",
    "ph",
    "vdv",
    "excstr",
    "bio",
    "evap",
    "furnace",
    "gasnet",
    "hex",
    "column",
    "bldg",
    "comp",
    "rsr",
    "amm",
    "heater",
    "multidelay_col",
    "heat_rxn",
    "interacting_tanks",
)

# 6 third-party attributed industrial benchmark families (`contrib_suite`)
MECH_INDUSTRIAL_FAMILIES: tuple[str, ...] = (
    "tep",
    "tep9",
    "vam",
    "gaslib",
    "refrig",
    "badgwell",
)


@dataclass(frozen=True)
class SuiteSpec:
    """Declarative specification for one AIOGym-Bench H5 evaluation suite."""

    name: str
    track: Literal["synth", "mech-core", "mech-industrial", "stress", "ablation", "cascade"]
    description: str
    dims: tuple[int, int, int, int]      # (ncv, nmv, nd, nq)
    n_units: int
    n_windows: int
    steps_per_window: int = HORIZON
    seed: int = 500_001
    permuted: bool = True
    unpaired: bool = False
    license_tier: Literal["MIT", "contrib"] = "MIT"
    families: tuple[str, ...] = ()
    prior_family: Optional[str] = None
    ablation_of: Optional[str] = None
    counts_in_overall: bool = True
    version: str = BENCH_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dims"] = list(self.dims)
        d["families"] = list(self.families)
        return d


SUITES: dict[str, SuiteSpec] = {
    "synth-12x5": SuiteSpec(
        name="synth-12x5",
        track="synth",
        description="Standard 12x5 synthetic MIMO process suite (slot-permuted, multi-window own-stay).",
        dims=(12, 5, 2, 2),
        n_units=64,
        n_windows=8,
        seed=501_001,
        prior_family="standard_v2",
    ),
    "synth-24x10": SuiteSpec(
        name="synth-24x10",
        track="synth",
        description="Industrial-scale 24x10 MIMO suite with zone CVs and economic/resting MVs.",
        dims=(24, 10, 4, 4),
        n_units=64,
        n_windows=8,
        seed=502_001,
        prior_family="standard_v2",
    ),
    "synth-48x20": SuiteSpec(
        name="synth-48x20",
        track="synth",
        description="Plantwide 48x20 MIMO suite with dense constraints and spare MVs.",
        dims=(48, 20, 8, 8),
        n_units=32,
        n_windows=8,
        seed=503_001,
        prior_family="standard_v2",
    ),
    "mech-dev": SuiteSpec(
        name="mech-dev",
        track="mech-core",
        description="18 MIT-clean development first-principles ODE/DAE plant families (15 core + 3 modern).",
        dims=(12, 5, 2, 2),
        n_units=72,
        n_windows=8,
        seed=504_001,
        families=MECH_DEV_FAMILIES,
    ),
    "mech-heldout": SuiteSpec(
        name="mech-heldout",
        track="mech-core",
        description="14 MIT-clean permanent held-out mechanistic plant families (9 original MIT + 5 modern_suite).",
        dims=(12, 5, 2, 2),
        n_units=56,
        n_windows=8,
        seed=505_001,
        families=MECH_HELDOUT_FAMILIES,
    ),
    "mech-industrial": SuiteSpec(
        name="mech-industrial",
        track="mech-industrial",
        description="6 third-party attributed industrial benchmark families (contrib_suite: TEP, VAM, GasLib, Refrig, Badgwell).",
        dims=(48, 20, 8, 8),
        n_units=48,
        n_windows=8,
        seed=506_001,
        license_tier="contrib",
        families=MECH_INDUSTRIAL_FAMILIES,
    ),
    "shift-12x5": SuiteSpec(
        name="shift-12x5",
        track="stress",
        description="Permanent process drift and grade-transition stress suite (tests online adaptation vs static models).",
        dims=(12, 5, 2, 2),
        n_units=64,
        n_windows=8,
        seed=507_001,
        prior_family="grade_transition",
    ),
    "fault-12x5": SuiteSpec(
        name="fault-12x5",
        track="stress",
        description="Concurrent multi-fault stress suite (FaultSpec across bad, freeze, drift, stick, slew_degrade, dropout).",
        dims=(12, 5, 2, 2),
        n_units=64,
        n_windows=8,
        seed=508_001,
        prior_family="multi_fault_stress",
    ),
    "unpaired-12x5": SuiteSpec(
        name="unpaired-12x5",
        track="ablation",
        description="Blind-pairing ablation view of synth-12x5 (pairing=0, gain_sign=0; excluded from overall leaderboard mean).",
        dims=(12, 5, 2, 2),
        n_units=64,
        n_windows=8,
        seed=501_001,
        unpaired=True,
        prior_family="standard_v2",
        ablation_of="synth-12x5",
        counts_in_overall=False,
    ),
    "cascade-2rate": SuiteSpec(
        name="cascade-2rate",
        track="cascade",
        description="Two-rate cascade control suite exercising slow/fast tiers and limit narrowing (`hflash.protocol.cascade`).",
        dims=(12, 5, 2, 2),
        n_units=32,
        n_windows=6,
        seed=509_001,
        prior_family="standard_v2",
    ),
}


def get_suite(name: str) -> SuiteSpec:
    if name not in SUITES:
        raise KeyError(f"Unknown AIOGym-Bench H5 suite {name!r}; available: {', '.join(SUITES)}")
    return SUITES[name]


def list_suites(*, include_ablations: bool = True) -> list[SuiteSpec]:
    return [s for s in SUITES.values() if include_ablations or s.counts_in_overall]


def leaderboard_suites() -> list[str]:
    """Canonical suite names that count toward the overall AIOGym-Bench H5 aggregate score.

    Explicitly excludes ablation suites (`unpaired-12x5`) to prevent double-counting.
    """
    return [s.name for s in SUITES.values() if s.counts_in_overall and s.ablation_of is None]


def build_suite_batches(
    name: str,
    *,
    n_units: Optional[int] = None,
    n_windows: Optional[int] = None,
    seed: Optional[int] = None,
    device: str = "cpu",
    builder: Optional[Callable[..., list[ProcessBatch]]] = None,
) -> list[ProcessBatch]:
    """Build multi-window `ProcessBatch` sequence for suite `name` via lazy-imported builders or injected `builder`."""
    spec = get_suite(name)
    n = int(n_units if n_units is not None else spec.n_units)
    w_count = int(n_windows if n_windows is not None else spec.n_windows)
    sd = int(seed if seed is not None else spec.seed)

    if builder is not None:
        return list(builder(spec, n_units=n, n_windows=w_count, seed=sd, device=device))

    if spec.families:
        try:
            mb = importlib.import_module("hflash.plants.mech_builder")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Suite {name!r} requires `hflash.plants.mech_builder` (not yet installed in this worktree) "
                "or a frozen `.npz` pack via `--pack` / dependency-injected `builder=`."
            ) from exc
        b0 = mb.build_mech(
            n,
            seed=sd,
            plants=spec.families,
            dims=spec.dims,
            device=device,
            permute_slots=spec.permuted,
            include_contrib=(spec.license_tier == "contrib"),
            stratified=True,
        )
        batches = [b0]
        cur = b0
        for _ in range(1, w_count):
            if hasattr(mb, "next_mech_window"):
                cur = mb.next_mech_window(cur)
            elif hasattr(mb, "next_window"):
                cur = mb.next_window(cur)
            else:
                cur = mb.build_mech(
                    n,
                    seed=sd + len(batches),
                    plants=spec.families,
                    dims=spec.dims,
                    device=device,
                    permute_slots=spec.permuted,
                    include_contrib=(spec.license_tier == "contrib"),
                    stratified=True,
                )
            batches.append(cur)
        if spec.unpaired:
            for b in batches:
                b.meta["unpaired"] = True
        return batches

    try:
        pr = importlib.import_module("hflash.plants.prior")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Suite {name!r} requires `hflash.plants.prior` (not yet installed in this worktree) "
            "or a frozen `.npz` pack via `--pack` / dependency-injected `builder=`."
        ) from exc

    dims_tag = f"{spec.dims[0]}x{spec.dims[1]}"
    b0 = pr.build(
        n,
        seed=sd,
        dims=dims_tag,
        family=spec.prior_family,
        device=device,
        permute_slots=spec.permuted,
    )
    batches = [b0]
    cur = b0
    for _ in range(1, w_count):
        cur = pr.next_window(cur)
        batches.append(cur)
    if spec.unpaired:
        for b in batches:
            b.meta["unpaired"] = True
    return batches


# ==============================================================================
# Read-only legacy H4 archival reader (strictly non-comparable to H5)
# ==============================================================================
def read_legacy_h4(path: Path | str) -> dict[str, Any]:
    """Read-only parser for historical H4 `.refs.json` or H4 scorecard files.

    Stamps explicit `compatible_with_h5 = False` metadata so historical H4 numbers are never
    silently mixed with AIOGym-Bench H5 results.
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    bench_tag = str(raw.get("bench", "H4"))
    if not bench_tag.upper().startswith("H4"):
        raise ValueError(f"Expected legacy H4 JSON (bench='H4'), got bench={bench_tag!r} in {p}")

    summary: dict[str, Any] = {
        "legacy_version": bench_tag,
        "compatible_with_h5": False,
        "read_only": True,
        "warning": (
            "Read-only legacy H4 archive (uses outside-count metric & legacy teacher-lead protocol). "
            "NEVER compare directly against AIOGym-Bench H5 Huber-loss own-stay scores."
        ),
        "source_path": str(p),
        "exam": raw.get("exam"),
        "key": raw.get("key"),
        "n_units": raw.get("n") or raw.get("plants"),
        "n_windows": raw.get("windows") or (len(raw["rows"]) if isinstance(raw.get("rows"), list) else None),
    }
    if "score" in raw and isinstance(raw["score"], dict):
        summary["controllers"] = sorted(raw["score"].keys())
        summary["raw_refs"] = raw
    elif "table" in raw and isinstance(raw["table"], dict):
        summary["table"] = raw["table"]
        summary["raw_card"] = raw
    elif "cards" in raw and isinstance(raw["cards"], list):
        summary["cards"] = raw["cards"]
    else:
        summary["raw"] = raw
    return summary
