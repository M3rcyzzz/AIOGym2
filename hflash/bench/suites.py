"""AIOGym Bench suite registry and read-only legacy H4 archive reader.

All scenes follow the unified two-way taxonomy — Training (34 mechanistic scenes + 14 generated linear families)
vs Evaluation (20 mechanistic scenes + frozen evaluation tracks):
  - Training mechanistic check: `mech-dev` (18 classic `core_suite` + `modern_suite` training scenes)
  - Evaluation mechanistic:     `mech-heldout` (14 MIT evaluation scenes), `mech-industrial` (6 attributed evaluation scenes; 20 total)
  - Evaluation generated MIMO:  `synth-12x5`, `synth-24x10`, `synth-48x20`
  - Evaluation stress tracks:   `shift-12x5`, `fault-12x5`
  - Evaluation ablation track:  `unpaired-12x5` (`ablation_of='synth-12x5'`, `counts_in_overall=False`)
  - Evaluation cascade track:   `cascade-2rate`

Uses lazy imports for `hflash.plants.prior` and `hflash.plants.mech_builder` so this module works
standalone or seamlessly alongside the full generated/mechanistic builders.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from hflash.bench.scale import BENCH_VERSION
from hflash.core.types import HORIZON, ProcessBatch

# 14 MIT-licensed evaluation mechanistic families (part of the 20-plant evaluation set)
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

# 18 classic mechanistic training families in mech-dev (15 core_suite + 3 modern_suite; paired with
# 16 pretrain_suite training plants for 34 total `split='train'`, `scene_kind='mech'` plants)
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

# 6 attributed evaluation mechanistic families (`split='eval'`, `contrib_suite`; part of the 20-plant evaluation set)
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
    """Declarative specification for one AIOGym Bench evaluation suite."""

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
    counts_in_overall: bool = False
    mech_regime: Literal["default", "industrial_drift"] = "default"
    version: str = BENCH_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dims"] = list(self.dims)
        d["families"] = list(self.families)
        return d


# Industrial plant-drift & valve-wear regime for unseen mechanistic evaluation suites
MECH_INDUSTRIAL_DRIFT_VALVES: dict[str, float] = dict(curve=0.50, lag=0.50, stick=0.35, wear=0.70)
MECH_INDUSTRIAL_DRIFT_FAULT_PROB: float = 0.45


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
        counts_in_overall=True,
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
        counts_in_overall=True,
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
        counts_in_overall=True,
    ),
    "mech-dev": SuiteSpec(
        name="mech-dev",
        track="mech-core",
        description="18 mechanistic training scenes (first-principles ODE/DAE plants).",
        dims=(12, 5, 2, 2),
        n_units=72,
        n_windows=8,
        seed=504_001,
        families=MECH_DEV_FAMILIES,
        counts_in_overall=True,
    ),
    "mech-heldout": SuiteSpec(
        name="mech-heldout",
        track="mech-core",
        description="14 MIT-licensed mechanistic evaluation scenes with persistent industrial drift, valve wear & actuator degradation.",
        dims=(12, 5, 2, 2),
        n_units=56,
        n_windows=8,
        seed=505_101,
        families=MECH_HELDOUT_FAMILIES,
        mech_regime="industrial_drift",
        counts_in_overall=True,
    ),
    "mech-industrial": SuiteSpec(
        name="mech-industrial",
        track="mech-industrial",
        description="6 attributed mechanistic evaluation scenes (TEP, TEP9, VAM, GasLib, Refrig, Badgwell) with persistent industrial drift, valve wear & actuator degradation.",
        dims=(48, 20, 8, 8),
        n_units=48,
        n_windows=8,
        seed=506_001,
        license_tier="contrib",
        families=MECH_INDUSTRIAL_FAMILIES,
        mech_regime="industrial_drift",
        counts_in_overall=True,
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
        counts_in_overall=True,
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
        counts_in_overall=True,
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
        description="Synthetic MIMO with two-rate metadata (1:4). The standard runner does not schedule cascade tiers.",
        dims=(12, 5, 2, 2),
        n_units=32,
        n_windows=6,
        seed=509_001,
        prior_family="standard_v2",
        counts_in_overall=True,
    ),
}


def get_suite(name: str) -> SuiteSpec:
    if name not in SUITES:
        raise KeyError(f"Unknown AIOGym Bench suite {name!r}; available: {', '.join(SUITES)}")
    return SUITES[name]


def list_suites(*, include_ablations: bool = True) -> list[SuiteSpec]:
    return [s for s in SUITES.values() if include_ablations or s.counts_in_overall]


def leaderboard_suites() -> list[str]:
    """Canonical suite names that count toward the overall AIOGym Bench aggregate score.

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
        mech_kw: dict[str, Any] = {}
        if spec.mech_regime == "industrial_drift":
            pr_mod = importlib.import_module("hflash.plants.prior")
            mech_kw["menu"] = pr_mod.Menu(
                rate=(1.05, 0.60, 1.00, 1.45, 0.50),
                pace=1.00,
                move=1.15,
                step=1.15,
                proc=1.10,
                wander=1.20,
                exc=0.15,
                heavy=1.0,
                shift=1.0,
            )
            mech_kw["valve_cfg"] = dict(MECH_INDUSTRIAL_DRIFT_VALVES)
            mech_kw["actuator_fault_prob"] = MECH_INDUSTRIAL_DRIFT_FAULT_PROB
        b0 = mb.build_mech(
            n,
            seed=sd,
            plants=spec.families,
            dims=spec.dims,
            device=device,
            permute_slots=spec.permuted,
            include_contrib=(spec.license_tier == "contrib"),
            stratified=True,
            **mech_kw,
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
                    **mech_kw,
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

    b0 = pr.build(
        n,
        seed=sd,
        dims=spec.dims,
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
    if spec.track == "cascade":
        for b in batches:
            b.meta["cascade_2rate"] = True
            b.meta["cascade_fast_every"] = 1
            b.meta["cascade_slow_every"] = 4
    return batches


# ==============================================================================
# Read-only legacy H4 archival reader (strictly non-comparable to H5)
# ==============================================================================
def read_legacy_h4(path: Path | str) -> dict[str, Any]:
    """Read-only parser for historical H4 `.refs.json` or H4 scorecard files.

    Stamps explicit `compatible_with_h5 = False` metadata so historical H4 numbers are never
    silently mixed with AIOGym Bench results.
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
            "NEVER compare directly against AIOGym Bench Huber-loss own-stay scores."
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
