"""Fixed-baseline log-ratio progress ruler, origin-weighted cluster CI, contract binding, and sidecar ledgers (#543, #545).

Complements (and never mutates) legacy H5 Hold-to-Oracle recovery scores:
  - Per-unit progress on non-negative full-horizon costs:
        P_i = 100 * ln((J_base,i + eps_i) / (J_cand,i + eps_i))
    where 0 means tied with the fixed equal-information baseline, +1 is ~1% cost reduction,
    +10.54 is an exact 10% reduction in (J + eps), unbounded above, and on paired comparisons
    `P_i(B) - P_i(A) = 100 * ln((J_A,i + eps_i) / (J_B,i + eps_i))` cancels the baseline exactly.
  - Strict 4-level hierarchical reduction (shared across total score, paired delta, worst-10% tail,
    bootstrap CI, and origin std):
        1) Within each `(group, family, origin_id)`: weighted mean across variants using explicit
           pre-declared `variant_weight` (normalized within that origin so duplicating variants for
           a subset of origins NEVER alters point estimates, tails, or CIs).
        2) Within each `(group, family)`: equal-weight mean across distinct physical `origin_id`s.
        3) Within each `group`: equal-weight mean across families.
        4) Overall: weighted mean across groups using pre-published `group_weights`.
  - Origin-clustered stratified/joint bootstrap: stratum-local origins resample within each
    `(group, family)` preserving exact group weights; cross-stratum shared origins resample
    jointly as coupled clusters; single-origin families are explicitly marked unestimable.
  - Frozen contract binding (`contract_sha256`): embeds exact task/horizon/origin/permission/
    cost-version/baseline/epsilon/weight digest into every report and sidecar ledger; missing,
    under-settled (`settled_steps != horizon`), summary-only, or mismatched reports cannot promote.
  - Compact sidecar ledgers (`build_progress_ledger` / `save_progress_ledger` / `load_progress_ledger`
    / `compare_progress_ledgers`): preserve unrounded per-unit costs & contract identity without
    saving per-tick trajectories so any independent offline process reproduces exact paired diffs.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np

from hflash.bench.scale import _assert_all_finite, dumps_strict

PROGRESS_SCHEMA: str = "hflash-progress-ruler/1.1"
LEDGER_SCHEMA: str = "hflash-progress-ledger/1.0"
DEFAULT_MIN_ORIGINS: int = 8
DEFAULT_TAIL_REGRESSION_LIMIT: float = 10.0  # P-points worst-10% regression gate


@dataclass(frozen=True)
class ProgressUnitSpec:
    """Frozen per-unit contract for one evaluation item on the fixed-baseline progress ruler."""

    unit_id: str
    group: str
    family: str
    origin_id: str
    base_cost: float
    epsilon: float
    permissions: Literal["public", "unpaired", "privileged"] = "public"
    is_quiet: bool = False
    has_economic_profit: bool = False
    privileged_ref_cost: Optional[float] = None
    horizon: int = 720
    variant_weight: float = 1.0
    variant_name: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.unit_id or not self.group or not self.family or not self.origin_id:
            raise ValueError("unit_id, group, family, and origin_id must be non-empty strings")
        if not (math.isfinite(self.base_cost) and float(self.base_cost) >= 0.0):
            raise ValueError(f"base_cost must be finite and >= 0, got {self.base_cost!r} on {self.unit_id!r}")
        if not (math.isfinite(self.epsilon) and float(self.epsilon) > 0.0):
            raise ValueError(f"epsilon must be finite and > 0, got {self.epsilon!r} on {self.unit_id!r}")
        if int(self.horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon!r} on {self.unit_id!r}")
        if not (math.isfinite(self.variant_weight) and float(self.variant_weight) > 0.0):
            raise ValueError(
                f"variant_weight must be finite and > 0, got {self.variant_weight!r} on {self.unit_id!r}"
            )
        if self.privileged_ref_cost is not None and not (
            math.isfinite(self.privileged_ref_cost) and float(self.privileged_ref_cost) >= 0.0
        ):
            raise ValueError(
                f"privileged_ref_cost must be finite and >= 0 when supplied, got {self.privileged_ref_cost!r}"
            )


@dataclass(frozen=True)
class ProgressBaselineSpec:
    """Frozen, versioned development/benchmark contract binding baseline, weights, floors, and origins."""

    name: str
    version: str
    baseline_controller: str
    baseline_permissions: Literal["public", "unpaired"]
    units: tuple[ProgressUnitSpec, ...]
    group_weights: Mapping[str, float]
    task_sha256: str = ""
    cost_version: str = "huber_lfail_500/v1"
    epsilon_source: str = "fixed_baseline_precision_and_replay_floor"
    baseline_selection_policy: Literal["single_fixed_controller"] = "single_fixed_controller"
    min_origins: int = DEFAULT_MIN_ORIGINS

    def __post_init__(self) -> None:
        if self.baseline_selection_policy != "single_fixed_controller":
            raise ValueError(
                "Per-unit cherry-picked baselines are forbidden; baseline_selection_policy must be "
                "'single_fixed_controller' (#543)."
            )
        if not self.units:
            raise ValueError("ProgressBaselineSpec.units must be non-empty")
        seen_ids: set[str] = set()
        scored_groups: set[str] = set()
        for u in self.units:
            if u.unit_id in seen_ids:
                raise ValueError(f"Duplicate unit_id {u.unit_id!r} in ProgressBaselineSpec")
            seen_ids.add(u.unit_id)
            if u.permissions == "privileged":
                raise ValueError(
                    f"Unit {u.unit_id!r} uses privileged permissions as primary baseline; "
                    "keep privileged controllers in privileged_ref_cost separately (#543)."
                )
            if not u.is_quiet:
                scored_groups.add(u.group)
        if not self.group_weights:
            raise ValueError("group_weights must be non-empty and pre-published")
        for g, w in self.group_weights.items():
            if not (math.isfinite(w) and float(w) > 0.0):
                raise ValueError(f"group_weights[{g!r}] must be finite and > 0, got {w!r}")
        missing_w = sorted(scored_groups - set(self.group_weights))
        if missing_w:
            raise ValueError(f"Pre-published group_weights missing scored group(s): {missing_w}")

    @property
    def normalized_group_weights(self) -> dict[str, float]:
        active = {g: float(w) for g, w in self.group_weights.items() if float(w) > 0.0}
        total = sum(active.values())
        return {g: w / total for g, w in sorted(active.items())}

    @property
    def unit_map(self) -> dict[str, ProgressUnitSpec]:
        return {u.unit_id: u for u in self.units}

    @property
    def n_independent_origins(self) -> int:
        return len({u.origin_id for u in self.units if not u.is_quiet})

    @property
    def contract_payload(self) -> dict[str, Any]:
        """Canonical semantic contract dict hashed into `contract_sha256` (excludes free-text descriptions)."""
        return {
            "name": self.name,
            "version": self.version,
            "task_sha256": self.task_sha256,
            "cost_version": self.cost_version,
            "baseline_controller": self.baseline_controller,
            "baseline_permissions": self.baseline_permissions,
            "baseline_selection_policy": self.baseline_selection_policy,
            "epsilon_source": self.epsilon_source,
            "min_origins": int(self.min_origins),
            "group_weights": {g: repr(w) for g, w in sorted(self.normalized_group_weights.items())},
            "units": [
                {
                    "unit_id": u.unit_id,
                    "group": u.group,
                    "family": u.family,
                    "origin_id": u.origin_id,
                    "horizon": int(u.horizon),
                    "permissions": u.permissions,
                    "base_cost": repr(float(u.base_cost)),
                    "epsilon": repr(float(u.epsilon)),
                    "variant_weight": repr(float(u.variant_weight)),
                    **({"variant_name": u.variant_name} if u.variant_name else {}),
                    "is_quiet": bool(u.is_quiet),
                    "has_economic_profit": bool(u.has_economic_profit),
                }
                for u in sorted(self.units, key=lambda x: x.unit_id)
            ],
        }

    @property
    def contract_sha256(self) -> str:
        raw = json.dumps(self.contract_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @property
    def contract_summary(self) -> dict[str, Any]:
        horizons = sorted({int(u.horizon) for u in self.units})
        return {
            "contract_sha256": self.contract_sha256,
            "name": self.name,
            "version": self.version,
            "task_sha256": self.task_sha256,
            "cost_version": self.cost_version,
            "baseline_controller": self.baseline_controller,
            "baseline_permissions": self.baseline_permissions,
            "epsilon_source": self.epsilon_source,
            "min_origins": int(self.min_origins),
            "n_units": len(self.units),
            "n_independent_origins": self.n_independent_origins,
            "horizons": horizons,
            "group_weights": self.normalized_group_weights,
        }

    def to_dict(self) -> dict[str, Any]:
        d = {
            "schema": PROGRESS_SCHEMA,
            "contract_sha256": self.contract_sha256,
            "name": self.name,
            "version": self.version,
            "task_sha256": self.task_sha256,
            "cost_version": self.cost_version,
            "baseline_controller": self.baseline_controller,
            "baseline_permissions": self.baseline_permissions,
            "baseline_selection_policy": self.baseline_selection_policy,
            "epsilon_source": self.epsilon_source,
            "min_origins": int(self.min_origins),
            "n_units": len(self.units),
            "n_independent_origins": self.n_independent_origins,
            "group_weights": self.normalized_group_weights,
            "units": [asdict(u) for u in self.units],
        }
        _assert_all_finite(d)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProgressBaselineSpec":
        units = tuple(
            ProgressUnitSpec(
                unit_id=str(u["unit_id"]),
                group=str(u["group"]),
                family=str(u["family"]),
                origin_id=str(u["origin_id"]),
                base_cost=float(u["base_cost"]),
                epsilon=float(u["epsilon"]),
                permissions=u.get("permissions", "public"),
                is_quiet=bool(u.get("is_quiet", False)),
                has_economic_profit=bool(u.get("has_economic_profit", False)),
                privileged_ref_cost=None if u.get("privileged_ref_cost") is None else float(u["privileged_ref_cost"]),
                horizon=int(u.get("horizon", 720)),
                variant_weight=float(u.get("variant_weight", 1.0)),
                variant_name=str(u.get("variant_name", "")),
                description=str(u.get("description", "")),
            )
            for u in data["units"]
        )
        return cls(
            name=str(data["name"]),
            version=str(data["version"]),
            baseline_controller=str(data["baseline_controller"]),
            baseline_permissions=data.get("baseline_permissions", "public"),
            units=units,
            group_weights={str(k): float(v) for k, v in data["group_weights"].items()},
            task_sha256=str(data.get("task_sha256", "")),
            cost_version=str(data.get("cost_version", "huber_lfail_500/v1")),
            epsilon_source=str(data.get("epsilon_source", "fixed_baseline_precision_and_replay_floor")),
            baseline_selection_policy=data.get("baseline_selection_policy", "single_fixed_controller"),
            min_origins=int(data.get("min_origins", DEFAULT_MIN_ORIGINS)),
        )


@dataclass(frozen=True)
class ProgressObservation:
    """Observed full-horizon outcome for one unit from a candidate controller."""

    unit_id: str
    cost: Optional[float]
    travel: float = 0.0
    drift: float = 0.0
    failed: bool = False
    tripped: bool = False
    hard_violation: bool = False
    skipped: bool = False
    refused: bool = False
    fallback: bool = False
    recovered: bool = False
    economic_profit: Optional[float] = None
    executed_steps: Optional[int] = None
    settled_steps: Optional[int] = None


def per_unit_log_progress(
    cand_costs: Sequence[float] | np.ndarray,
    base_costs: Sequence[float] | np.ndarray,
    epsilons: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute exact per-unit log-ratio progress `P_i = 100 * ln((J_base,i + eps_i) / (J_cand,i + eps_i))`."""
    c = np.asarray(cand_costs, dtype=np.float64).reshape(-1)
    b = np.asarray(base_costs, dtype=np.float64).reshape(-1)
    e = np.asarray(epsilons, dtype=np.float64).reshape(-1)
    if not (c.size == b.size == e.size and c.size > 0):
        raise ValueError(f"Mismatched or empty inputs: cand={c.size}, base={b.size}, eps={e.size}")
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(b)) and np.all(np.isfinite(e))):
        raise ValueError("All costs and epsilons must be finite")
    if bool(np.any(c < 0.0)) or bool(np.any(b < 0.0)):
        raise ValueError("Log-ratio progress requires non-negative costs (report signed economic profit separately)")
    if bool(np.any(e <= 0.0)):
        raise ValueError("All per-unit cost floors epsilon must be strictly > 0")
    return 100.0 * np.log((b + e) / (c + e))


def _reduce_within_origins(
    unit_values: Mapping[str, float],
    units: Sequence[ProgressUnitSpec],
) -> dict[tuple[str, str], dict[str, float]]:
    """Level-1 reduction: collapse variant rows inside each `(group, family, origin_id)` via `variant_weight` (#545)."""
    accum: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = {}
    for u in units:
        if u.is_quiet or u.unit_id not in unit_values:
            continue
        accum.setdefault((u.group, u.family), {}).setdefault(u.origin_id, []).append(
            (float(unit_values[u.unit_id]), float(u.variant_weight))
        )
    reduced: dict[tuple[str, str], dict[str, float]] = {}
    for gf, om in sorted(accum.items()):
        reduced[gf] = {}
        for oid, pairs in sorted(om.items()):
            w_sum = sum(w for _, w in pairs)
            reduced[gf][oid] = sum(val * w for val, w in pairs) / w_sum
    return reduced


def _aggregate_hierarchical(
    unit_values: Mapping[str, float],
    units: Sequence[ProgressUnitSpec],
    norm_weights: Mapping[str, float],
) -> tuple[float, dict[str, float], dict[str, dict[str, float]], dict[tuple[str, str], dict[str, float]]]:
    """4-level exact reduction: variant -> origin -> family -> group (with pre-published group weights, #545)."""
    reduced = _reduce_within_origins(unit_values, units)
    family_means: dict[str, dict[str, float]] = {}
    for (g, fam), origin_map in sorted(reduced.items()):
        family_means.setdefault(g, {})[fam] = float(np.mean(list(origin_map.values())))

    group_means: dict[str, float] = {}
    for g, fam_map in sorted(family_means.items()):
        group_means[g] = float(np.mean(list(fam_map.values())))

    present_w = {g: float(norm_weights[g]) for g in group_means if g in norm_weights}
    w_sum = sum(present_w.values())
    if w_sum <= 0.0:
        return 0.0, group_means, family_means, reduced
    overall = sum(group_means[g] * (w / w_sum) for g, w in present_w.items())
    return float(overall), group_means, family_means, reduced


def _origin_weighted_values(
    reduced: Mapping[tuple[str, str], Mapping[str, float]],
    norm_weights: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact hierarchical origin weights `w_oid` and weight-consistent origin values (#545).

    Every origin's effective weight matches the exact 4-level reduction
    `variant_weight -> origin -> family -> group_weight`, so `sum(w_oid * v_oid) == full_score`,
    `worst10_progress`, and `paired_origin_std_p` all share one identical weighting scheme.
    """
    groups = sorted({g for g, _ in reduced})
    group_fams: dict[str, list[tuple[str, str]]] = {g: [] for g in groups}
    for gf in sorted(reduced):
        group_fams[gf[0]].append(gf)
    present_w = {g: float(norm_weights[g]) for g in groups if g in norm_weights}
    w_sum = sum(present_w.values())
    if w_sum <= 0.0:
        return {}, {}

    oid_w: dict[str, float] = {}
    oid_wv: dict[str, float] = {}
    for g in groups:
        if g not in present_w:
            continue
        fams = group_fams[g]
        g_share = (present_w[g] / w_sum) / float(len(fams))
        for gf in fams:
            omap = reduced[gf]
            if not omap:
                continue
            share = g_share / float(len(omap))
            for oid, val in sorted(omap.items()):
                oid_w[oid] = oid_w.get(oid, 0.0) + share
                oid_wv[oid] = oid_wv.get(oid, 0.0) + share * float(val)

    oid_vals = {oid: oid_wv[oid] / oid_w[oid] for oid in sorted(oid_w) if oid_w[oid] > 0.0}
    oid_weights = {oid: oid_w[oid] for oid in sorted(oid_vals)}
    return oid_vals, oid_weights


def _weighted_worst_tail_mean(
    origin_vals: Mapping[str, float],
    origin_weights: Mapping[str, float],
    frac: float = 0.10,
) -> float:
    """Exact weight-consistent lower-tail CVaR matching the 4-level hierarchical weights (#545)."""
    if not origin_vals:
        return 0.0
    pairs = sorted((float(origin_vals[oid]), float(origin_weights[oid])) for oid in origin_vals)
    total_w = sum(w for _, w in pairs)
    if total_w <= 0.0:
        return float(np.mean([v for v, _ in pairs]))
    # If weights are uniform, match discrete `worst_k_mean` (`max(1, ceil(frac*N))`) on integer counts,
    # and handle non-uniform hierarchical weights via continuous weighted lower-tail mass `frac * total_w`.
    target_mass = max(pairs[0][1], float(frac) * total_w)
    acc_w = 0.0
    acc_wv = 0.0
    for val, w in pairs:
        take = min(w, target_mass - acc_w)
        if take <= 0.0:
            break
        acc_wv += val * take
        acc_w += take
    return float(acc_wv / acc_w) if acc_w > 0.0 else float(pairs[0][0])


def _weighted_origin_std(
    origin_vals: Mapping[str, float],
    origin_weights: Mapping[str, float],
) -> float:
    """Bessel-corrected weighted origin std using exact 4-level hierarchical weights (equals `ddof=1` if uniform, #545)."""
    if len(origin_vals) < 2:
        return 0.0
    oids = sorted(origin_vals)
    xs = np.asarray([float(origin_vals[o]) for o in oids], dtype=np.float64)
    ws = np.asarray([float(origin_weights[o]) for o in oids], dtype=np.float64)
    w_sum = float(ws.sum())
    if w_sum <= 0.0:
        return 0.0
    ws = ws / w_sum
    denom = 1.0 - float(np.sum(ws * ws))
    if denom <= 1e-12:
        return 0.0
    mu = float(np.sum(ws * xs))
    var = float(np.sum(ws * (xs - mu) ** 2)) / denom
    return float(math.sqrt(max(0.0, var)))


def cluster_bootstrap_ci(
    unit_values: Mapping[str, float],
    spec: ProgressBaselineSpec,
    *,
    n_resamples: int = 2000,
    seed: int = 202612,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Origin-weighted stratified/joint cluster bootstrap CI (#543, #545).

    1. First reduces variant rows within every `(group, family, origin_id)` using `variant_weight`
       so duplicating variant rows for any subset of origins NEVER changes the point estimate or CI.
    2. Resamples stratum-local origins *stratified within each `(group, family)`* (preserving exact
       family set and exact pre-published `group_weights` on every resample).
    3. Resamples any `origin_id` shared across multiple `(group, family)` strata *jointly* as coupled
       clusters so cross-group physical correlation is preserved.
    4. Flags any `(group, family)` with `< 2` independent origins in `under_sampled_families` and
       sets `ci_estimable=False` rather than borrowing variance from other families.
    """
    scored_units = [u for u in spec.units if not u.is_quiet and u.unit_id in unit_values]
    norm_w = spec.normalized_group_weights
    point, _gm, _fm, reduced = _aggregate_hierarchical(unit_values, scored_units, norm_w)

    all_origins = sorted({oid for omap in reduced.values() for oid in omap})
    n_origins = len(all_origins)
    under_sampled_families = sorted(
        f"{g}:{fam}" for (g, fam), omap in sorted(reduced.items()) if len(omap) < 2
    )
    if n_origins == 0:
        return {
            "point": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_origins": 0,
            "min_origins": int(spec.min_origins),
            "sufficient_sample": False,
            "ci_estimable": False,
            "under_sampled_families": under_sampled_families,
            "n_resamples": 0,
            "alpha": float(alpha),
        }
    if n_origins == 1:
        return {
            "point": round(point, 4),
            "ci_lo": None,
            "ci_hi": None,
            "n_origins": 1,
            "min_origins": int(spec.min_origins),
            "sufficient_sample": False,
            "ci_estimable": False,
            "under_sampled_families": under_sampled_families,
            "n_resamples": 0,
            "alpha": float(alpha),
        }

    # Partition all distinct origins by their exact stratum membership signature `tuple(sorted(gfs))`:
    # - Stratum-local origins (`len(sig) == 1`) resample strictly within their `(group, family)`.
    # - Cross-stratum shared origins (`len(sig) > 1`) resample jointly within their exact shared-stratum
    #   block (e.g. `pair_sign` recent+archive stays coupled inside `pair_sign` without mixing `pair_delay`),
    #   preserving exact per-stratum sample size `len(omap)` and fixed `group_weights` on every resample (#545).
    origin_membership: dict[str, list[tuple[str, str]]] = {}
    for gf, omap in sorted(reduced.items()):
        for oid in omap:
            origin_membership.setdefault(oid, []).append(gf)

    sig_to_oids: dict[tuple[tuple[str, str], ...], list[str]] = {}
    for oid, gfs in sorted(origin_membership.items()):
        sig_to_oids.setdefault(tuple(sorted(gfs)), []).append(oid)

    R = int(n_resamples)
    rng = np.random.default_rng(int(seed))

    # Draw exact block-level multiplicities once per membership signature (row sum == len(oids) always)
    sig_mult: dict[tuple[tuple[str, str], ...], np.ndarray] = {}
    for sig, oids in sorted(sig_to_oids.items()):
        n_b = len(oids)
        if n_b == 1:
            sig_mult[sig] = np.ones((R, 1), dtype=np.float64)
        else:
            draws = rng.integers(0, n_b, size=(R, n_b))
            mult = np.zeros((R, n_b), dtype=np.float64)
            np.add.at(mult, (np.arange(R)[:, None], draws), 1.0)
            sig_mult[sig] = mult

    # For each (group, family), compute exact bootstrapped family mean preserving fixed strata & counts
    groups = sorted({g for g, _ in reduced})
    group_to_fams: dict[str, list[tuple[str, str]]] = {g: [] for g in groups}
    for gf in sorted(reduced):
        group_to_fams[gf[0]].append(gf)

    gf_to_sigs: dict[tuple[str, str], list[tuple[tuple[str, str], ...]]] = {gf: [] for gf in sorted(reduced)}
    for sig in sorted(sig_to_oids):
        for gf in sig:
            gf_to_sigs[gf].append(sig)

    boot_gf_means: dict[tuple[str, str], np.ndarray] = {}
    for gf in sorted(reduced):
        omap = reduced[gf]
        num = np.zeros(R, dtype=np.float64)
        total_n = float(len(omap))
        for sig in gf_to_sigs[gf]:
            oids = sig_to_oids[sig]
            vals = np.asarray([omap[oid] for oid in oids], dtype=np.float64)
            num += sig_mult[sig] @ vals
        boot_gf_means[gf] = num / total_n

    # Exact fixed-weight hierarchical aggregation across families & groups
    boot_scores = np.zeros(R, dtype=np.float64)
    w_present = sum(float(norm_w.get(g, 0.0)) for g in groups)
    for g in groups:
        fams = group_to_fams[g]
        g_boot = np.mean(np.stack([boot_gf_means[gf] for gf in fams], axis=1), axis=1)
        boot_scores += g_boot * (float(norm_w.get(g, 0.0)) / w_present)

    lo_q = 100.0 * (float(alpha) / 2.0)
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    ci_lo, ci_hi = np.percentile(boot_scores, [lo_q, hi_q])
    ci_estimable = len(under_sampled_families) == 0 and n_origins >= 2
    return {
        "point": round(point, 4),
        "ci_lo": round(float(ci_lo), 4),
        "ci_hi": round(float(ci_hi), 4),
        "n_origins": n_origins,
        "min_origins": int(spec.min_origins),
        "sufficient_sample": n_origins >= int(spec.min_origins) and ci_estimable,
        "ci_estimable": ci_estimable,
        "under_sampled_families": under_sampled_families,
        "n_resamples": R,
        "alpha": float(alpha),
    }


def estimate_required_origins(
    target_cost_drop_pct: float,
    paired_origin_std_p: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Estimate independent physical origins needed to resolve a target % cost reduction (#543)."""
    drop = float(target_cost_drop_pct)
    if not (0.0 < drop < 100.0):
        raise ValueError(f"target_cost_drop_pct must lie in (0, 100), got {target_cost_drop_pct!r}")
    sigma = float(paired_origin_std_p)
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(f"paired_origin_std_p must be finite and >= 0, got {paired_origin_std_p!r}")

    delta_p = 100.0 * math.log(1.0 / (1.0 - drop / 100.0))

    def _norm_ppf(p: float) -> float:
        if not (0.0 < p < 1.0):
            raise ValueError(f"probability must lie in (0, 1), got {p}")
        lo, hi = -8.0, 8.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    z_a = _norm_ppf(1.0 - float(alpha) / 2.0)
    z_b = _norm_ppf(float(power))
    n_req = 1 if sigma == 0.0 else max(2, int(math.ceil((((z_a + z_b) * sigma) / delta_p) ** 2)))
    return {
        "target_cost_drop_pct": round(drop, 4),
        "target_delta_p": round(delta_p, 4),
        "paired_origin_std_p": round(sigma, 4),
        "alpha": float(alpha),
        "power": float(power),
        "required_independent_origins": n_req,
    }


def score_progress_run(
    spec: ProgressBaselineSpec,
    observations: Sequence[ProgressObservation] | Mapping[str, ProgressObservation],
    *,
    candidate_name: str = "candidate",
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202612,
    tail_regression_limit: float = DEFAULT_TAIL_REGRESSION_LIMIT,
    require_settled_steps: bool = False,
) -> dict[str, Any]:
    """Evaluate a candidate run against a frozen `ProgressBaselineSpec` with strict completeness & contract binding (#543, #545)."""
    obs_map: dict[str, ProgressObservation] = {}
    if isinstance(observations, Mapping):
        for k, v in observations.items():
            obs_map[str(k)] = v
    else:
        for v in observations:
            if v.unit_id in obs_map:
                raise ValueError(f"Duplicate observation for unit_id {v.unit_id!r}")
            obs_map[v.unit_id] = v

    missing_units: list[str] = []
    skipped_units: list[str] = []
    refused_units: list[str] = []
    fallback_units: list[str] = []
    recovered_units: list[str] = []
    under_settled_units: list[str] = []
    disqualifying_units: list[dict[str, Any]] = []

    scored_p: dict[str, float] = {}
    raw_costs: list[float] = []
    travels: list[float] = []
    quiet_items: list[dict[str, Any]] = []
    econ_items: list[dict[str, Any]] = []
    priv_gaps: dict[str, float] = {}
    per_unit_records: dict[str, dict[str, Any]] = {}
    all_settlements_verified = True

    for u in spec.units:
        ob = obs_map.get(u.unit_id)
        if ob is None:
            missing_units.append(u.unit_id)
            all_settlements_verified = False
            disqualifying_units.append(
                {
                    "unit_id": u.unit_id,
                    "group": u.group,
                    "family": u.family,
                    "origin_id": u.origin_id,
                    "reasons": ["missing_unit"],
                }
            )
            continue

        reasons: list[str] = []
        if ob.skipped:
            skipped_units.append(u.unit_id)
            reasons.append("skipped")
        if ob.refused:
            refused_units.append(u.unit_id)
            reasons.append("refused")
        if ob.fallback:
            fallback_units.append(u.unit_id)
            reasons.append("fallback")
        if ob.recovered:
            recovered_units.append(u.unit_id)
        if ob.failed:
            reasons.append("numeric_fail")
        if ob.tripped:
            reasons.append("trip")
        if ob.hard_violation:
            reasons.append("hard_violation")

        # Separate real executed steps vs rule-settled horizon steps (#545):
        # Under-settled episodes (`settled_steps != u.horizon`) MUST fail completeness!
        if ob.settled_steps is None:
            all_settlements_verified = False
            if require_settled_steps:
                under_settled_units.append(u.unit_id)
                reasons.append(f"missing_settled_steps(expected={u.horizon})")
        elif int(ob.settled_steps) != int(u.horizon):
            all_settlements_verified = False
            under_settled_units.append(u.unit_id)
            reasons.append(f"incomplete_settlement(settled={int(ob.settled_steps)},expected={int(u.horizon)})")

        if ob.executed_steps is not None and int(ob.executed_steps) < 0:
            reasons.append("invalid_executed_steps")
        if (
            ob.executed_steps is not None
            and ob.settled_steps is not None
            and int(ob.executed_steps) > int(ob.settled_steps)
        ):
            reasons.append("executed_exceeds_settled")
        if (
            ob.executed_steps is not None
            and int(ob.executed_steps) < int(u.horizon)
            and ob.settled_steps is not None
            and int(ob.settled_steps) == int(u.horizon)
            and not (ob.tripped or ob.failed or ob.refused or ob.skipped)
        ):
            reasons.append("early_stop_without_termination_event")

        cost_ok = ob.cost is not None and math.isfinite(float(ob.cost)) and float(ob.cost) >= 0.0
        if not cost_ok:
            reasons.append("invalid_or_missing_cost")

        travels.append(float(ob.travel))
        if u.has_economic_profit:
            econ_items.append(
                {
                    "unit_id": u.unit_id,
                    "family": u.family,
                    "economic_profit": None if ob.economic_profit is None else float(ob.economic_profit),
                }
            )

        if u.is_quiet:
            quiet_items.append(
                {
                    "unit_id": u.unit_id,
                    "family": u.family,
                    "travel": float(ob.travel),
                    "drift": float(ob.drift),
                    "cost": None if not cost_ok else float(ob.cost),
                }
            )
            per_unit_records[u.unit_id] = {
                "group": u.group,
                "family": u.family,
                "origin_id": u.origin_id,
                "horizon": int(u.horizon),
                "permissions": u.permissions,
                "variant_weight": float(u.variant_weight),
                "executed_steps": None if ob.executed_steps is None else int(ob.executed_steps),
                "settled_steps": None if ob.settled_steps is None else int(ob.settled_steps),
                "is_quiet": True,
                "cost": None if not cost_ok else float(ob.cost),
                "travel": float(ob.travel),
                "drift": float(ob.drift),
                "progress_p": None,
                "disqualifiers": reasons,
            }
            if reasons:
                disqualifying_units.append(
                    {
                        "unit_id": u.unit_id,
                        "group": u.group,
                        "family": u.family,
                        "origin_id": u.origin_id,
                        "reasons": reasons,
                        "travel": float(ob.travel),
                        "drift": float(ob.drift),
                    }
                )
            continue

        p_val: Optional[float] = None
        if cost_ok and not ob.skipped and not ob.refused and u.unit_id not in under_settled_units:
            p_val = float(per_unit_log_progress([float(ob.cost)], [u.base_cost], [u.epsilon])[0])
            scored_p[u.unit_id] = p_val
            raw_costs.append(float(ob.cost))
            if u.privileged_ref_cost is not None:
                priv_gaps[u.unit_id] = float(
                    per_unit_log_progress([float(ob.cost)], [u.privileged_ref_cost], [u.epsilon])[0]
                )

        # Store UNROUNDED float64 precision in per_unit so offline paired comparisons never accumulate rounding drift (#545)
        per_unit_records[u.unit_id] = {
            "group": u.group,
            "family": u.family,
            "origin_id": u.origin_id,
            "horizon": int(u.horizon),
            "permissions": u.permissions,
            "variant_weight": float(u.variant_weight),
            **({"variant_name": u.variant_name} if u.variant_name else {}),
            "executed_steps": None if ob.executed_steps is None else int(ob.executed_steps),
            "settled_steps": None if ob.settled_steps is None else int(ob.settled_steps),
            "is_quiet": False,
            "cost": None if not cost_ok else float(ob.cost),
            "base_cost": float(u.base_cost),
            "epsilon": float(u.epsilon),
            "travel": float(ob.travel),
            "drift": float(ob.drift),
            "progress_p": p_val,
            "disqualifiers": reasons,
        }
        if reasons:
            disqualifying_units.append(
                {
                    "unit_id": u.unit_id,
                    "group": u.group,
                    "family": u.family,
                    "origin_id": u.origin_id,
                    "reasons": reasons,
                    "cost": None if not cost_ok else float(ob.cost),
                    "base_cost": float(u.base_cost),
                    "progress_p": p_val,
                }
            )

    expected_scored = [u for u in spec.units if not u.is_quiet]
    complete = (
        len(missing_units) == 0
        and len(skipped_units) == 0
        and len(refused_units) == 0
        and len(under_settled_units) == 0
        and len(scored_p) == len(expected_scored)
    )

    norm_w = spec.normalized_group_weights
    if complete and scored_p:
        full_score, group_scores, family_scores, reduced = _aggregate_hierarchical(scored_p, spec.units, norm_w)
        ci_info = cluster_bootstrap_ci(scored_p, spec, n_resamples=n_bootstrap, seed=bootstrap_seed)
        origin_p_map, origin_w_map = _origin_weighted_values(reduced, norm_w)
        worst10_p = round(_weighted_worst_tail_mean(origin_p_map, origin_w_map, 0.10), 4)
        if worst10_p < -float(tail_regression_limit):
            n_tail = max(1, int(round(0.1 * len(origin_p_map))))
            by_oid_disq: dict[str, list[dict[str, Any]]] = {}
            for d_rec in disqualifying_units:
                by_oid_disq.setdefault(str(d_rec.get("origin_id", "")), []).append(d_rec)
            for oid in sorted(origin_p_map, key=lambda o: origin_p_map[o])[:n_tail]:
                if origin_p_map[oid] < -float(tail_regression_limit):
                    existing = by_oid_disq.get(oid)
                    if existing:
                        for d_rec in existing:
                            if "tail_regression_vs_baseline" not in d_rec["reasons"]:
                                d_rec["reasons"].append("tail_regression_vs_baseline")
                            uid_d = d_rec.get("unit_id")
                            if uid_d in per_unit_records and "tail_regression_vs_baseline" not in per_unit_records[uid_d]["disqualifiers"]:
                                per_unit_records[uid_d]["disqualifiers"].append("tail_regression_vs_baseline")
                    else:
                        disqualifying_units.append(
                            {
                                "unit_id": oid,
                                "origin_id": oid,
                                "reasons": ["tail_regression_vs_baseline"],
                                "progress_p": round(origin_p_map[oid], 4),
                            }
                        )
    else:
        full_score = None
        _, group_scores, family_scores, reduced = _aggregate_hierarchical(scored_p, spec.units, norm_w)
        origin_p_map, origin_w_map = _origin_weighted_values(reduced, norm_w)
        ci_info = {
            "point": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_origins": len(origin_p_map),
            "min_origins": int(spec.min_origins),
            "sufficient_sample": False,
            "ci_estimable": False,
            "under_sampled_families": [],
            "n_resamples": 0,
            "alpha": 0.05,
        }
        worst10_p = round(_weighted_worst_tail_mean(origin_p_map, origin_w_map, 0.10), 4) if origin_p_map else None

    priv_gap_val: Optional[float] = None
    if priv_gaps:
        priv_gap_val, _, _, _ = _aggregate_hierarchical(priv_gaps, spec.units, norm_w)

    eligible = complete and (len(disqualifying_units) == 0)

    quiet_summary: Optional[dict[str, Any]] = None
    if quiet_items:
        quiet_summary = {
            "n_units": len(quiet_items),
            "mean_travel": round(float(np.mean([q["travel"] for q in quiet_items])), 6),
            "max_travel": round(float(np.max([q["travel"] for q in quiet_items])), 6),
            "mean_drift": round(float(np.mean([q["drift"] for q in quiet_items])), 6),
            "max_drift": round(float(np.max([q["drift"] for q in quiet_items])), 6),
            "units": quiet_items,
        }

    econ_vals = [e["economic_profit"] for e in econ_items if e["economic_profit"] is not None]
    econ_summary: Optional[dict[str, Any]] = None
    if econ_items:
        econ_summary = {
            "n_units": len(econ_items),
            "mean_economic_profit": round(float(np.mean(econ_vals)), 6) if econ_vals else None,
            "units": econ_items,
        }

    report: dict[str, Any] = {
        "schema": PROGRESS_SCHEMA,
        "contract_sha256": spec.contract_sha256,
        "contract_summary": spec.contract_summary,
        "task_sha256": spec.task_sha256,
        "cost_version": spec.cost_version,
        "spec_name": spec.name,
        "spec_version": spec.version,
        "baseline_controller": spec.baseline_controller,
        "baseline_permissions": spec.baseline_permissions,
        "candidate": candidate_name,
        "complete": complete,
        "settlement_verified": all_settlements_verified,
        "full_score": None if full_score is None else round(full_score, 4),
        "full_score_raw": full_score,
        "ci95": ci_info,
        "worst10_progress": worst10_p,
        "mean_raw_cost": round(float(np.mean(raw_costs)), 6) if raw_costs else None,
        "mean_realized_travel": round(float(np.mean(travels)), 6) if travels else None,
        "group_scores": {g: round(v, 4) for g, v in sorted(group_scores.items())},
        "family_scores": {g: {f: round(v, 4) for f, v in sorted(fm.items())} for g, fm in sorted(family_scores.items())},
        "group_weights": norm_w,
        "eligibility": {
            "eligible": eligible,
            "complete": complete,
            "settlement_verified": all_settlements_verified,
            "n_disqualifying_events": len(disqualifying_units),
            "missing_units": missing_units,
            "skipped_units": skipped_units,
            "refused_units": refused_units,
            "fallback_units": fallback_units,
            "recovered_units": recovered_units,
            "under_settled_units": under_settled_units,
            "disqualifying_units": disqualifying_units,
        },
        "quiet_slice": quiet_summary,
        "economic_slice": econ_summary,
        "privileged_reference_gap_p": None if priv_gap_val is None else round(priv_gap_val, 4),
        "per_unit": per_unit_records,
    }
    _assert_all_finite(report)
    return report


def _check_contract_compatibility(
    spec: ProgressBaselineSpec,
    prev_report: Mapping[str, Any],
    cand_report: Mapping[str, Any],
) -> list[str]:
    """Verify prev_report, cand_report, and spec share exact frozen contract, task key, horizons & permissions (#545)."""
    issues: list[str] = []
    exp_sha = spec.contract_sha256
    for label, rep in (("prev", prev_report), ("cand", cand_report)):
        rep_sha = rep.get("contract_sha256")
        if rep_sha is None:
            issues.append(f"{label}_missing_contract_sha256")
        elif str(rep_sha) != exp_sha:
            issues.append(f"{label}_contract_sha256_mismatch")
        rep_task = rep.get("task_sha256")
        if rep_task is not None and str(rep_task) != str(spec.task_sha256):
            issues.append(f"{label}_task_sha256_mismatch")
        if rep.get("cost_version") is not None and str(rep.get("cost_version")) != str(spec.cost_version):
            issues.append(f"{label}_cost_version_mismatch")
    if (
        "settlement_verified" in prev_report
        and "settlement_verified" in cand_report
        and bool(prev_report["settlement_verified"]) != bool(cand_report["settlement_verified"])
    ):
        issues.append("settlement_verification_mismatch")

    prev_u = prev_report.get("per_unit")
    cand_u = cand_report.get("per_unit")
    if isinstance(prev_u, Mapping) and isinstance(cand_u, Mapping):
        for u in spec.units:
            if u.is_quiet:
                continue
            for label, umap in (("prev", prev_u), ("cand", cand_u)):
                rec = umap.get(u.unit_id)
                if not isinstance(rec, Mapping):
                    continue
                if rec.get("horizon") is not None and int(rec["horizon"]) != int(u.horizon):
                    issues.append(f"{label}_horizon_mismatch:{u.unit_id}({rec['horizon']}!={u.horizon})")
                if rec.get("settled_steps") is not None and int(rec["settled_steps"]) != int(u.horizon):
                    issues.append(
                        f"{label}_incomplete_settlement:{u.unit_id}(settled={rec['settled_steps']},expected={u.horizon})"
                    )
                if rec.get("origin_id") is not None and str(rec["origin_id"]) != u.origin_id:
                    issues.append(f"{label}_origin_mismatch:{u.unit_id}")
                if rec.get("permissions") is not None and str(rec["permissions"]) != u.permissions:
                    issues.append(f"{label}_permissions_mismatch:{u.unit_id}")
                if rec.get("epsilon") is not None and not math.isclose(float(rec["epsilon"]), float(u.epsilon), rel_tol=1e-12, abs_tol=1e-15):
                    issues.append(f"{label}_epsilon_mismatch:{u.unit_id}")
    return issues


def compare_progress_reports(
    spec: ProgressBaselineSpec,
    prev_report: Mapping[str, Any],
    cand_report: Mapping[str, Any],
    *,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202613,
    tail_regression_limit: float = DEFAULT_TAIL_REGRESSION_LIMIT,
    min_practical_delta_p: float = 0.0,
) -> dict[str, Any]:
    """Paired comparison `cand - prev` with strict contract identity, origin weighting & unrounded precision (#543, #545, #547)."""
    min_delta = float(min_practical_delta_p)
    if not (math.isfinite(min_delta) and min_delta >= 0.0):
        raise ValueError(f"min_practical_delta_p must be finite and >= 0, got {min_practical_delta_p!r}")
    prev_u = prev_report.get("per_unit")
    cand_u = cand_report.get("per_unit")

    # Summary-only reports cannot produce paired CIs: explicitly mark paired comparison unavailable (#545 comment)
    if not isinstance(prev_u, Mapping) or not isinstance(cand_u, Mapping) or not prev_u or not cand_u:
        trend = None
        if prev_report.get("full_score") is not None and cand_report.get("full_score") is not None:
            trend = round(float(cand_report["full_score"]) - float(prev_report["full_score"]), 4)
        out_sum = {
            "schema": PROGRESS_SCHEMA,
            "contract_sha256": spec.contract_sha256,
            "prev_candidate": prev_report.get("candidate"),
            "candidate": cand_report.get("candidate"),
            "complete_pair": False,
            "paired_available": False,
            "summary_trend_delta_p": trend,
            "paired_missing_units": [u.unit_id for u in spec.units if not u.is_quiet],
            "delta_p": None,
            "ci95": {
                "point": None,
                "ci_lo": None,
                "ci_hi": None,
                "n_origins": 0,
                "min_origins": int(spec.min_origins),
                "sufficient_sample": False,
                "ci_estimable": False,
                "under_sampled_families": [],
                "n_resamples": 0,
                "alpha": 0.05,
            },
            "paired_origin_std_p": None,
            "tail_worst10_delta_p": None,
            "verdict": "paired_unavailable_summary_only",
            "promote": False,
            "blockers": ["summary_only_missing_per_unit_records"],
        }
        _assert_all_finite(out_sum)
        return out_sum

    contract_issues = _check_contract_compatibility(spec, prev_report, cand_report)
    if contract_issues:
        out_bad = {
            "schema": PROGRESS_SCHEMA,
            "contract_sha256": spec.contract_sha256,
            "prev_candidate": prev_report.get("candidate"),
            "candidate": cand_report.get("candidate"),
            "complete_pair": False,
            "paired_available": False,
            "paired_missing_units": [],
            "delta_p": None,
            "ci95": {
                "point": None,
                "ci_lo": None,
                "ci_hi": None,
                "n_origins": spec.n_independent_origins,
                "min_origins": int(spec.min_origins),
                "sufficient_sample": False,
                "ci_estimable": False,
                "under_sampled_families": [],
                "n_resamples": 0,
                "alpha": 0.05,
            },
            "paired_origin_std_p": None,
            "tail_worst10_delta_p": None,
            "verdict": "incomparable_contract_mismatch",
            "promote": False,
            "blockers": contract_issues,
        }
        _assert_all_finite(out_bad)
        return out_bad

    paired_deltas: dict[str, float] = {}
    paired_missing: list[str] = []
    for u in spec.units:
        if u.is_quiet:
            continue
        pu = prev_u.get(u.unit_id)
        cu = cand_u.get(u.unit_id)
        if not pu or not cu or pu.get("cost") is None or cu.get("cost") is None:
            paired_missing.append(u.unit_id)
            continue
        # Compute exact paired delta in unrounded float64 (`P_cand - P_prev` cancels baseline algebraically)
        delta_i = float(per_unit_log_progress([float(cu["cost"])], [float(pu["cost"])], [float(u.epsilon)])[0])
        paired_deltas[u.unit_id] = delta_i

    complete_pair = (
        bool(prev_report.get("complete"))
        and bool(cand_report.get("complete"))
        and len(paired_missing) == 0
    )
    ci = cluster_bootstrap_ci(paired_deltas, spec, n_resamples=n_bootstrap, seed=bootstrap_seed)

    prev_w10 = prev_report.get("worst10_progress")
    cand_w10 = cand_report.get("worst10_progress")
    tail_delta = None if (prev_w10 is None or cand_w10 is None) else round(float(cand_w10) - float(prev_w10), 4)
    new_tail_regression = tail_delta is not None and tail_delta < -float(tail_regression_limit)

    cand_elig = bool(cand_report.get("eligibility", {}).get("eligible", False))
    prev_disq_reasons: dict[str, set[str]] = {}
    for d in prev_report.get("eligibility", {}).get("disqualifying_units", ()):
        uid = str(d.get("unit_id"))
        prev_disq_reasons.setdefault(uid, set()).update(str(r) for r in d.get("reasons", ()))
    cand_disq = list(cand_report.get("eligibility", {}).get("disqualifying_units", ()))
    new_disqualifying_units = [
        d
        for d in cand_disq
        if set(str(r) for r in d.get("reasons", ())) - prev_disq_reasons.get(str(d.get("unit_id")), set())
    ]

    blockers: list[str] = []
    if not complete_pair:
        blockers.append("incomplete_evaluation")
    if not cand_elig:
        blockers.append("candidate_eligibility_failed")
    if new_tail_regression:
        blockers.append(f"tail_worst10_regression({tail_delta:+.2f}P)")

    if blockers:
        verdict = "blocked"
        promote = False
    elif ci["n_origins"] < ci["min_origins"]:
        verdict = "inconclusive_insufficient_origins"
        promote = False
    elif not ci["ci_estimable"]:
        verdict = "inconclusive_under_sampled_family"
        promote = False
    elif not ci["sufficient_sample"]:
        verdict = "inconclusive_insufficient_origins"
        promote = False
    elif ci["ci_lo"] is not None and float(ci["ci_lo"]) > min_delta:
        verdict = "improved"
        promote = True
    elif min_delta > 0.0 and ci["ci_lo"] is not None and float(ci["ci_lo"]) > 0.0:
        verdict = "below_practical_threshold"
        promote = False
    elif ci["ci_hi"] is not None and float(ci["ci_hi"]) < 0.0:
        verdict = "regressed"
        promote = False
    else:
        verdict = "inconclusive"
        promote = False

    # Origin-level paired standard deviation using the exact same 4-level hierarchical weights (#545)!
    reduced_d = _reduce_within_origins(paired_deltas, spec.units)
    origin_d_vals, origin_d_weights = _origin_weighted_values(reduced_d, spec.normalized_group_weights)
    origin_std = _weighted_origin_std(origin_d_vals, origin_d_weights)

    out = {
        "schema": PROGRESS_SCHEMA,
        "contract_sha256": spec.contract_sha256,
        "prev_candidate": prev_report.get("candidate"),
        "candidate": cand_report.get("candidate"),
        "complete_pair": complete_pair,
        "paired_available": True,
        "paired_missing_units": paired_missing,
        "delta_p": ci["point"] if complete_pair else None,
        "ci95": ci,
        "paired_origin_std_p": round(origin_std, 4),
        "tail_worst10_delta_p": tail_delta,
        "new_disqualifying_count": len(new_disqualifying_units),
        "new_disqualifying_units": new_disqualifying_units,
        "min_practical_delta_p": min_delta,
        "verdict": verdict,
        "promote": promote,
        "blockers": blockers,
    }
    _assert_all_finite(out)
    return out


def build_progress_ledger(
    spec: ProgressBaselineSpec,
    report: Mapping[str, Any],
    *,
    checkpoint_ref: str = "",
    step: Optional[int] = None,
) -> dict[str, Any]:
    """Build a compact, self-contained evaluation sidecar ledger for zero-rerun offline paired comparisons (#545)."""
    ledger = {
        "schema": LEDGER_SCHEMA,
        "contract_sha256": spec.contract_sha256,
        "checkpoint_ref": str(checkpoint_ref),
        "step": None if step is None else int(step),
        "spec": spec.to_dict(),
        "report": dict(report),
    }
    _assert_all_finite(ledger)
    return ledger


def save_progress_ledger(path: str | Path, ledger: Mapping[str, Any]) -> Path:
    """Atomically write a compact strict-JSON progress ledger sidecar to disk (#545)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(dumps_strict(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def load_progress_ledger(path: str | Path) -> dict[str, Any]:
    """Load a saved progress ledger sidecar JSON from disk (#545)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != LEDGER_SCHEMA:
        raise ValueError(f"Expected {LEDGER_SCHEMA!r} ledger at {path}, got schema={data.get('schema')!r}")
    return data


def compare_progress_ledgers(
    prev_ledger: Mapping[str, Any],
    cand_ledger: Mapping[str, Any],
    *,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202613,
    tail_regression_limit: float = DEFAULT_TAIL_REGRESSION_LIMIT,
    min_practical_delta_p: float = 0.0,
) -> dict[str, Any]:
    """Compare two persisted sidecar ledgers directly in a separate offline process without re-running policies (#545, #547)."""
    prev_spec = ProgressBaselineSpec.from_dict(prev_ledger["spec"])
    cand_spec = ProgressBaselineSpec.from_dict(cand_ledger["spec"])
    res = compare_progress_reports(
        prev_spec,
        prev_ledger["report"],
        cand_ledger["report"],
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        tail_regression_limit=tail_regression_limit,
        min_practical_delta_p=min_practical_delta_p,
    )
    if prev_spec.contract_sha256 != cand_spec.contract_sha256 and res["verdict"] != "incomparable_contract_mismatch":
        res["complete_pair"] = False
        res["delta_p"] = None
        res["verdict"] = "incomparable_contract_mismatch"
        res["promote"] = False
        res["blockers"].append("ledger_spec_contract_mismatch")
    res["prev_checkpoint_ref"] = prev_ledger.get("checkpoint_ref", "")
    res["cand_checkpoint_ref"] = cand_ledger.get("checkpoint_ref", "")
    res["prev_step"] = prev_ledger.get("step")
    res["cand_step"] = cand_ledger.get("step")
    _assert_all_finite(res)
    return res


def remap_progress_ledger_origins(
    ledger: Mapping[str, Any],
    origin_map: Mapping[str, str],
    *,
    new_spec_version: str,
    permissions_map: Optional[Mapping[str, Literal["public", "unpaired"]]] = None,
    variant_name_map: Optional[Mapping[str, str]] = None,
    new_task_sha256: Optional[str] = None,
    n_bootstrap: int = 500,
    bootstrap_seed: int = 202612,
) -> dict[str, Any]:
    """Offline zero-rerun recomputation of a persisted ledger under a verified physical-origin remap (#547)."""
    if not isinstance(ledger, Mapping) or ledger.get("schema") != LEDGER_SCHEMA:
        raise ValueError(f"Expected {LEDGER_SCHEMA!r} ledger for origin remap")
    old_spec = ProgressBaselineSpec.from_dict(ledger["spec"])
    old_report = ledger["report"]
    old_per_unit = old_report.get("per_unit")
    if not isinstance(old_per_unit, Mapping) or not old_per_unit:
        raise ValueError("Cannot remap origins on a summary-only ledger missing per_unit records")

    new_units: list[ProgressUnitSpec] = []
    observations: list[ProgressObservation] = []
    for u in old_spec.units:
        new_origin = str(origin_map.get(u.unit_id, u.origin_id))
        new_perm = permissions_map.get(u.unit_id, u.permissions) if permissions_map else u.permissions
        new_vname = str(variant_name_map.get(u.unit_id, u.variant_name)) if variant_name_map else u.variant_name
        new_units.append(
            ProgressUnitSpec(
                unit_id=u.unit_id,
                group=u.group,
                family=u.family,
                origin_id=new_origin,
                base_cost=u.base_cost,
                epsilon=u.epsilon,
                permissions=new_perm,
                is_quiet=u.is_quiet,
                has_economic_profit=u.has_economic_profit,
                privileged_ref_cost=u.privileged_ref_cost,
                horizon=u.horizon,
                variant_weight=u.variant_weight,
                variant_name=new_vname,
                description=u.description,
            )
        )
        rec = old_per_unit.get(u.unit_id)
        if isinstance(rec, Mapping):
            disq = set(str(r) for r in rec.get("disqualifiers", ()))
            observations.append(
                ProgressObservation(
                    unit_id=u.unit_id,
                    cost=rec.get("cost"),
                    travel=float(rec.get("travel", 0.0)),
                    drift=float(rec.get("drift", 0.0)),
                    failed="numeric_fail" in disq,
                    tripped="trip" in disq,
                    hard_violation="hard_violation" in disq,
                    skipped="skipped" in disq,
                    refused="refused" in disq,
                    fallback="fallback" in disq,
                    executed_steps=rec.get("executed_steps"),
                    settled_steps=rec.get("settled_steps"),
                )
            )

    task_sha = (
        str(new_task_sha256)
        if new_task_sha256 is not None
        else hashlib.sha256(
            json.dumps(
                {
                    "remapped_from_task_sha256": old_spec.task_sha256,
                    "new_spec_version": str(new_spec_version),
                    "units": [
                        (u.unit_id, u.origin_id, u.variant_name, int(u.horizon), u.permissions)
                        for u in new_units
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    )
    new_spec = ProgressBaselineSpec(
        name=old_spec.name,
        version=str(new_spec_version),
        baseline_controller=old_spec.baseline_controller,
        baseline_permissions=old_spec.baseline_permissions,
        units=tuple(new_units),
        group_weights=old_spec.group_weights,
        task_sha256=task_sha,
        cost_version=old_spec.cost_version,
        epsilon_source=old_spec.epsilon_source,
        baseline_selection_policy=old_spec.baseline_selection_policy,
        min_origins=old_spec.min_origins,
    )
    new_report = score_progress_run(
        new_spec,
        observations,
        candidate_name=str(old_report.get("candidate", "candidate")),
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        require_settled_steps=bool(old_report.get("settlement_verified", False)),
    )
    new_ledger = build_progress_ledger(
        new_spec,
        new_report,
        checkpoint_ref=str(ledger.get("checkpoint_ref", "")),
        step=ledger.get("step"),
    )
    new_ledger["remapped_from_contract_sha256"] = old_spec.contract_sha256
    new_ledger["remapped_from_version"] = old_spec.version
    _assert_all_finite(new_ledger)
    return new_ledger


def compare_paired_seeds(
    seed_deltas_p: Sequence[float],
    *,
    min_seeds: int = 3,
    n_resamples: int = 2000,
    seed: int = 202614,
) -> dict[str, Any]:
    """Compare two training recipes across paired random seeds (`delta_s = P_B(seed_s) - P_A(seed_s)`)."""
    arr = np.asarray(seed_deltas_p, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("seed_deltas_p must be non-empty and finite")
    mean_d = float(np.mean(arr))
    if n == 1:
        lo = hi = mean_d
    else:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n, size=(int(n_resamples), n))
        means = arr[idx].mean(axis=1)
        lo, hi = [float(x) for x in np.percentile(means, [2.5, 97.5])]
    sufficient = n >= int(min_seeds)
    if not sufficient:
        verdict = "inconclusive_insufficient_seeds"
    elif lo > 0.0:
        verdict = "improved"
    elif hi < 0.0:
        verdict = "regressed"
    else:
        verdict = "inconclusive"
    out = {
        "n_seeds": n,
        "min_seeds": int(min_seeds),
        "sufficient_seeds": sufficient,
        "mean_delta_p": round(mean_d, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "verdict": verdict,
    }
    _assert_all_finite(out)
    return out


def format_progress_headline(
    report: Mapping[str, Any],
    comparison: Optional[Mapping[str, Any]] = None,
) -> str:
    """First line gives ONLY primary P, paired delta + origin-cluster CI, and promotion eligibility (#543)."""
    p_str = "INCOMPLETE" if report.get("full_score") is None else f"{float(report['full_score']):+.2f}P"
    elig = report.get("eligibility", {})
    if comparison is not None:
        ci = comparison.get("ci95", {})
        if comparison.get("delta_p") is None:
            delta_str = f"Δ={str(comparison.get('verdict', 'INCOMPLETE')).upper()}"
        else:
            delta_str = (
                f"Δ={float(comparison['delta_p']):+.2f}P "
                f"[95% CI {float(ci['ci_lo']):+.2f}, {float(ci['ci_hi']):+.2f}; "
                f"origins={int(ci['n_origins'])}]"
            )
        prom = "PROMOTE" if comparison.get("promote") else str(comparison.get("verdict", "blocked")).upper()
        line1 = f"{report.get('candidate', 'candidate')}: {p_str} | {delta_str} | {prom}"
    else:
        ci = report.get("ci95", {})
        ci_str = (
            f"[95% CI {float(ci['ci_lo']):+.2f}, {float(ci['ci_hi']):+.2f}; origins={int(ci['n_origins'])}]"
            if ci.get("ci_lo") is not None
            else "[incomplete]"
        )
        prom = "ELIGIBLE" if elig.get("eligible") else "BLOCKED"
        line1 = f"{report.get('candidate', 'candidate')}: {p_str} {ci_str} | {prom}"

    details = [
        line1,
        (
            f"  worst10={report.get('worst10_progress')}P | raw_J={report.get('mean_raw_cost')} | "
            f"travel={report.get('mean_realized_travel')} | "
            f"disqualifiers={elig.get('n_disqualifying_events', 0)}"
        ),
    ]
    if report.get("privileged_reference_gap_p") is not None:
        details.append(f"  privileged_ref_gap={float(report['privileged_reference_gap_p']):+.2f}P (reported separately)")
    return "\n".join(details)


__all__ = [
    "DEFAULT_MIN_ORIGINS",
    "DEFAULT_TAIL_REGRESSION_LIMIT",
    "LEDGER_SCHEMA",
    "PROGRESS_SCHEMA",
    "ProgressBaselineSpec",
    "ProgressObservation",
    "ProgressUnitSpec",
    "build_progress_ledger",
    "cluster_bootstrap_ci",
    "compare_paired_seeds",
    "compare_progress_ledgers",
    "compare_progress_reports",
    "estimate_required_origins",
    "format_progress_headline",
    "load_progress_ledger",
    "per_unit_log_progress",
    "remap_progress_ledger_origins",
    "save_progress_ledger",
    "score_progress_run",
]
