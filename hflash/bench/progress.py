"""Fixed-baseline log-ratio progress ruler, cluster-bootstrapped paired uncertainty, and eligibility gate (#543).

Complements (and never mutates) legacy H5 Hold-to-Oracle recovery scores:
  - Per-unit progress on non-negative full-horizon costs:
        P_i = 100 * ln((J_base,i + eps_i) / (J_cand,i + eps_i))
    where 0 means tied with the fixed equal-information baseline, +1 is ~1% cost reduction,
    +10.54 is an exact 10% reduction in (J + eps), unbounded above, and on paired comparisons
    `P_i(B) - P_i(A) = 100 * ln((J_A,i + eps_i) / (J_B,i + eps_i))` cancels the baseline exactly.
  - Hierarchical aggregation: unit -> family -> group (with pre-published group weights).
  - Independent physical origin (`origin_id`) cluster bootstrap for paired CIs: history variants,
    slot permutations, copies, and steps sharing one physical plant origin never inflate N_eff.
  - Separate eligibility gate: trips, numeric failures, hard violations, missing/skipped/refused/
    fallback episodes, and severe tail regressions are itemized per unit and never silently dropped.
  - Near-zero quiet units are tracked separately via realized travel & drift; signed economic profit
    is tracked separately in physical units.
  - Incomplete runs (`missing_units`) NEVER produce a full primary score (`full_score = None`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np

from hflash.bench.scale import _assert_all_finite, worst_k_mean

PROGRESS_SCHEMA: str = "hflash-progress-ruler/1.0"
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
    description: str = ""

    def __post_init__(self) -> None:
        if not self.unit_id or not self.group or not self.family or not self.origin_id:
            raise ValueError("unit_id, group, family, and origin_id must be non-empty strings")
        if not (math.isfinite(self.base_cost) and float(self.base_cost) >= 0.0):
            raise ValueError(f"base_cost must be finite and >= 0, got {self.base_cost!r} on {self.unit_id!r}")
        if not (math.isfinite(self.epsilon) and float(self.epsilon) > 0.0):
            raise ValueError(f"epsilon must be finite and > 0, got {self.epsilon!r} on {self.unit_id!r}")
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

    def to_dict(self) -> dict[str, Any]:
        d = {
            "schema": PROGRESS_SCHEMA,
            "name": self.name,
            "version": self.version,
            "baseline_controller": self.baseline_controller,
            "baseline_permissions": self.baseline_permissions,
            "baseline_selection_policy": self.baseline_selection_policy,
            "task_sha256": self.task_sha256,
            "epsilon_source": self.epsilon_source,
            "min_origins": int(self.min_origins),
            "n_units": len(self.units),
            "n_independent_origins": self.n_independent_origins,
            "group_weights": self.normalized_group_weights,
            "units": [asdict(u) for u in self.units],
        }
        _assert_all_finite(d)
        return d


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


def _aggregate_hierarchical(
    unit_scores: Mapping[str, float],
    units: Sequence[ProgressUnitSpec],
    norm_weights: Mapping[str, float],
) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
    """Hierarchical average: unit -> family -> group (with pre-published group weights)."""
    by_gf: dict[str, dict[str, list[float]]] = {}
    for u in units:
        if u.is_quiet or u.unit_id not in unit_scores:
            continue
        by_gf.setdefault(u.group, {}).setdefault(u.family, []).append(float(unit_scores[u.unit_id]))

    family_means: dict[str, dict[str, float]] = {}
    group_means: dict[str, float] = {}
    for g, fam_map in sorted(by_gf.items()):
        family_means[g] = {}
        for fam, vals in sorted(fam_map.items()):
            family_means[g][fam] = float(np.mean(vals))
        group_means[g] = float(np.mean(list(family_means[g].values())))

    present_w = {g: float(norm_weights[g]) for g in group_means if g in norm_weights}
    w_sum = sum(present_w.values())
    if w_sum <= 0.0:
        return 0.0, group_means, family_means
    overall = sum(group_means[g] * (w / w_sum) for g, w in present_w.items())
    return float(overall), group_means, family_means


def cluster_bootstrap_ci(
    unit_values: Mapping[str, float],
    spec: ProgressBaselineSpec,
    *,
    n_resamples: int = 2000,
    seed: int = 202612,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Origin-clustered bootstrap CI resampling independent physical origins (`origin_id`) only (#543).

    History variants, slot permutations, copies, and timestamps sharing the same `origin_id` are
    always resampled together as a single cluster so N_eff never inflates artificially.
    """
    scored_units = [u for u in spec.units if not u.is_quiet and u.unit_id in unit_values]
    origin_to_units: dict[str, list[ProgressUnitSpec]] = {}
    for u in scored_units:
        origin_to_units.setdefault(u.origin_id, []).append(u)
    origins = sorted(origin_to_units.keys())
    n_origins = len(origins)
    norm_w = spec.normalized_group_weights

    point, _, _ = _aggregate_hierarchical(unit_values, scored_units, norm_w)
    if n_origins == 0:
        return {
            "point": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_origins": 0,
            "min_origins": int(spec.min_origins),
            "sufficient_sample": False,
            "n_resamples": 0,
            "alpha": float(alpha),
        }
    if n_origins == 1:
        return {
            "point": round(point, 4),
            "ci_lo": round(point, 4),
            "ci_hi": round(point, 4),
            "n_origins": 1,
            "min_origins": int(spec.min_origins),
            "sufficient_sample": False,
            "n_resamples": 0,
            "alpha": float(alpha),
        }

    # Pre-index per-origin (group, family) sums and counts for fast exact hierarchical resampling
    # Every cluster resample multiplies each origin by its multinomial draw weight `m_c`
    groups = sorted({u.group for u in scored_units})
    gf_pairs = sorted({(u.group, u.family) for u in scored_units})
    gf_idx = {gf: i for i, gf in enumerate(gf_pairs)}
    n_gf = len(gf_pairs)
    g_to_gf_indices: dict[str, list[int]] = {g: [] for g in groups}
    for i, (g, _f) in enumerate(gf_pairs):
        g_to_gf_indices[g].append(i)

    origin_sums = np.zeros((n_origins, n_gf), dtype=np.float64)
    origin_cnts = np.zeros((n_origins, n_gf), dtype=np.float64)
    for o_i, oid in enumerate(origins):
        for u in origin_to_units[oid]:
            j = gf_idx[(u.group, u.family)]
            origin_sums[o_i, j] += float(unit_values[u.unit_id])
            origin_cnts[o_i, j] += 1.0

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_origins, size=(int(n_resamples), n_origins))
    # Compute integer cluster multiplicities (R, n_origins)
    mult = np.zeros((int(n_resamples), n_origins), dtype=np.float64)
    np.add.at(mult, (np.arange(int(n_resamples))[:, None], draws), 1.0)

    boot_sums = mult @ origin_sums  # (R, n_gf)
    boot_cnts = mult @ origin_cnts  # (R, n_gf)
    has_gf = boot_cnts > 0.0
    gf_means = np.where(has_gf, boot_sums / np.where(has_gf, boot_cnts, 1.0), 0.0)

    # Hierarchical group average and weighted overall across groups present in each resample
    overall_num = np.zeros(int(n_resamples), dtype=np.float64)
    overall_den = np.zeros(int(n_resamples), dtype=np.float64)
    for g in groups:
        idxs = g_to_gf_indices[g]
        g_has = has_gf[:, idxs]  # (R, F_g)
        g_f_cnt = g_has.sum(axis=1)  # (R,)
        g_valid = g_f_cnt > 0
        g_mean = np.where(g_valid, (gf_means[:, idxs] * g_has).sum(axis=1) / np.where(g_valid, g_f_cnt, 1.0), 0.0)
        w = float(norm_w.get(g, 0.0))
        overall_num += np.where(g_valid, g_mean * w, 0.0)
        overall_den += np.where(g_valid, w, 0.0)

    valid_r = overall_den > 0.0
    boot_scores = overall_num[valid_r] / overall_den[valid_r]
    lo_q = 100.0 * (float(alpha) / 2.0)
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    ci_lo, ci_hi = np.percentile(boot_scores, [lo_q, hi_q])
    return {
        "point": round(point, 4),
        "ci_lo": round(float(ci_lo), 4),
        "ci_hi": round(float(ci_hi), 4),
        "n_origins": n_origins,
        "min_origins": int(spec.min_origins),
        "sufficient_sample": n_origins >= int(spec.min_origins),
        "n_resamples": int(boot_scores.size),
        "alpha": float(alpha),
    }


def estimate_required_origins(
    target_cost_drop_pct: float,
    paired_origin_std_p: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Estimate independent physical origins needed to resolve a target % cost reduction (#543).

    Converts `target_cost_drop_pct` (e.g. 2.0% -> delta_P = 100 * ln(1 / 0.98) = +2.0203) into
    two-sided normal power sample size `ceil(((z_{1-alpha/2} + z_{power}) * sigma / delta_P)^2)`.
    """
    drop = float(target_cost_drop_pct)
    if not (0.0 < drop < 100.0):
        raise ValueError(f"target_cost_drop_pct must lie in (0, 100), got {target_cost_drop_pct!r}")
    sigma = float(paired_origin_std_p)
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(f"paired_origin_std_p must be finite and >= 0, got {paired_origin_std_p!r}")

    delta_p = 100.0 * math.log(1.0 / (1.0 - drop / 100.0))

    # Inverse standard normal via Acklam / Beasley-Springer rational approximation (stdlib only)
    def _norm_ppf(p: float) -> float:
        if not (0.0 < p < 1.0):
            raise ValueError(f"probability must lie in (0, 1), got {p}")
        # Binary search on math.erf — exact to <1e-12 with zero external dependencies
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
) -> dict[str, Any]:
    """Evaluate a candidate run against a frozen `ProgressBaselineSpec` with strict completeness & eligibility (#543)."""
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
    disqualifying_units: list[dict[str, Any]] = []

    scored_p: dict[str, float] = {}
    raw_costs: list[float] = []
    travels: list[float] = []
    quiet_items: list[dict[str, Any]] = []
    econ_items: list[dict[str, Any]] = []
    priv_gaps: list[float] = []
    per_unit_records: dict[str, dict[str, Any]] = {}

    for u in spec.units:
        ob = obs_map.get(u.unit_id)
        if ob is None:
            missing_units.append(u.unit_id)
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

        cost_ok = ob.cost is not None and math.isfinite(float(ob.cost)) and float(ob.cost) >= 0.0
        if not cost_ok:
            reasons.append("invalid_or_missing_cost")

        travels.append(float(ob.travel))
        if u.has_economic_profit:
            econ_items.append(
                {
                    "unit_id": u.unit_id,
                    "family": u.family,
                    "economic_profit": None if ob.economic_profit is None else round(float(ob.economic_profit), 6),
                }
            )

        if u.is_quiet:
            quiet_items.append(
                {
                    "unit_id": u.unit_id,
                    "family": u.family,
                    "travel": round(float(ob.travel), 6),
                    "drift": round(float(ob.drift), 6),
                    "cost": None if not cost_ok else round(float(ob.cost), 6),
                }
            )
            per_unit_records[u.unit_id] = {
                "group": u.group,
                "family": u.family,
                "origin_id": u.origin_id,
                "is_quiet": True,
                "cost": None if not cost_ok else round(float(ob.cost), 6),
                "travel": round(float(ob.travel), 6),
                "drift": round(float(ob.drift), 6),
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
                        "travel": round(float(ob.travel), 6),
                        "drift": round(float(ob.drift), 6),
                    }
                )
            continue

        p_val: Optional[float] = None
        if cost_ok and not ob.skipped and not ob.refused:
            p_val = float(per_unit_log_progress([float(ob.cost)], [u.base_cost], [u.epsilon])[0])
            scored_p[u.unit_id] = p_val
            raw_costs.append(float(ob.cost))
            if u.privileged_ref_cost is not None:
                priv_gaps.append(
                    float(per_unit_log_progress([float(ob.cost)], [u.privileged_ref_cost], [u.epsilon])[0])
                )

        per_unit_records[u.unit_id] = {
            "group": u.group,
            "family": u.family,
            "origin_id": u.origin_id,
            "is_quiet": False,
            "cost": None if not cost_ok else round(float(ob.cost), 6),
            "base_cost": round(float(u.base_cost), 6),
            "epsilon": round(float(u.epsilon), 6),
            "travel": round(float(ob.travel), 6),
            "progress_p": None if p_val is None else round(p_val, 4),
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
                    "cost": None if not cost_ok else round(float(ob.cost), 6),
                    "base_cost": round(float(u.base_cost), 6),
                    "progress_p": None if p_val is None else round(p_val, 4),
                }
            )

    expected_scored = [u for u in spec.units if not u.is_quiet]
    complete = (
        len(missing_units) == 0
        and len(skipped_units) == 0
        and len(refused_units) == 0
        and len(scored_p) == len(expected_scored)
    )

    norm_w = spec.normalized_group_weights
    if complete and scored_p:
        full_score, group_scores, family_scores = _aggregate_hierarchical(scored_p, spec.units, norm_w)
        ci_info = cluster_bootstrap_ci(scored_p, spec, n_resamples=n_bootstrap, seed=bootstrap_seed)
        p_arr = np.asarray(list(scored_p.values()), dtype=np.float64)
        worst10_p = round(worst_k_mean(p_arr, 0.1), 4)
        # Flag severe worst-10% tail regression relative to fixed baseline
        if worst10_p < -float(tail_regression_limit):
            worst_ids = sorted(scored_p, key=lambda uid: scored_p[uid])[: max(1, int(round(0.1 * len(scored_p))))]
            for uid in worst_ids:
                if scored_p[uid] < -float(tail_regression_limit):
                    u = spec.unit_map[uid]
                    disqualifying_units.append(
                        {
                            "unit_id": uid,
                            "group": u.group,
                            "family": u.family,
                            "origin_id": u.origin_id,
                            "reasons": ["tail_regression_vs_baseline"],
                            "progress_p": round(scored_p[uid], 4),
                        }
                    )
    else:
        full_score = None
        _, group_scores, family_scores = _aggregate_hierarchical(scored_p, spec.units, norm_w)
        ci_info = {
            "point": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_origins": len({spec.unit_map[uid].origin_id for uid in scored_p}),
            "min_origins": int(spec.min_origins),
            "sufficient_sample": False,
            "n_resamples": 0,
            "alpha": 0.05,
        }
        worst10_p = round(worst_k_mean(np.asarray(list(scored_p.values()), dtype=np.float64), 0.1), 4) if scored_p else None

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
        "spec_name": spec.name,
        "spec_version": spec.version,
        "baseline_controller": spec.baseline_controller,
        "baseline_permissions": spec.baseline_permissions,
        "candidate": candidate_name,
        "complete": complete,
        "full_score": None if full_score is None else round(full_score, 4),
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
            "n_disqualifying_events": len(disqualifying_units),
            "missing_units": missing_units,
            "skipped_units": skipped_units,
            "refused_units": refused_units,
            "fallback_units": fallback_units,
            "recovered_units": recovered_units,
            "disqualifying_units": disqualifying_units,
        },
        "quiet_slice": quiet_summary,
        "economic_slice": econ_summary,
        "privileged_reference_gap_p": round(float(np.mean(priv_gaps)), 4) if priv_gaps else None,
        "per_unit": per_unit_records,
    }
    _assert_all_finite(report)
    return report


def compare_progress_reports(
    spec: ProgressBaselineSpec,
    prev_report: Mapping[str, Any],
    cand_report: Mapping[str, Any],
    *,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202613,
    tail_regression_limit: float = DEFAULT_TAIL_REGRESSION_LIMIT,
) -> dict[str, Any]:
    """Paired comparison `cand - prev` where the fixed baseline cancels algebraically on identical tasks (#543).

    Resamples by independent physical origin (`origin_id`). Marks verdict `'inconclusive'` whenever
    `n_origins < spec.min_origins` or the 95% origin-cluster CI spans 0. Separately checks eligibility
    so new hard failures/trips/tail regressions block promotion regardless of mean progress gain.
    """
    prev_u = prev_report.get("per_unit", {})
    cand_u = cand_report.get("per_unit", {})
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
        # Exact paired delta: 100 * ln((J_prev + eps) / (J_cand + eps)) == P_cand - P_prev
        delta_i = float(per_unit_log_progress([float(cu["cost"])], [float(pu["cost"])], [u.epsilon])[0])
        paired_deltas[u.unit_id] = delta_i

    complete_pair = bool(prev_report.get("complete")) and bool(cand_report.get("complete")) and len(paired_missing) == 0
    ci = cluster_bootstrap_ci(paired_deltas, spec, n_resamples=n_bootstrap, seed=bootstrap_seed)

    # Check relative worst-10% regression between candidate and previous
    prev_w10 = prev_report.get("worst10_progress")
    cand_w10 = cand_report.get("worst10_progress")
    tail_delta = None if (prev_w10 is None or cand_w10 is None) else round(float(cand_w10) - float(prev_w10), 4)
    new_tail_regression = tail_delta is not None and tail_delta < -float(tail_regression_limit)

    cand_elig = bool(cand_report.get("eligibility", {}).get("eligible", False))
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
    elif not ci["sufficient_sample"]:
        verdict = "inconclusive_insufficient_origins"
        promote = False
    elif ci["ci_lo"] is not None and float(ci["ci_lo"]) > 0.0:
        verdict = "improved"
        promote = True
    elif ci["ci_hi"] is not None and float(ci["ci_hi"]) < 0.0:
        verdict = "regressed"
        promote = False
    else:
        verdict = "inconclusive"
        promote = False

    # Compute paired origin-level standard deviation for power / sample-size planning
    origin_deltas: dict[str, list[float]] = {}
    for uid, dv in paired_deltas.items():
        origin_deltas.setdefault(spec.unit_map[uid].origin_id, []).append(dv)
    origin_means = [float(np.mean(vs)) for vs in origin_deltas.values()]
    origin_std = float(np.std(origin_means, ddof=1)) if len(origin_means) >= 2 else 0.0

    out = {
        "schema": PROGRESS_SCHEMA,
        "prev_candidate": prev_report.get("candidate"),
        "candidate": cand_report.get("candidate"),
        "complete_pair": complete_pair,
        "paired_missing_units": paired_missing,
        "delta_p": ci["point"] if complete_pair else None,
        "ci95": ci,
        "paired_origin_std_p": round(origin_std, 4),
        "tail_worst10_delta_p": tail_delta,
        "verdict": verdict,
        "promote": promote,
        "blockers": blockers,
    }
    _assert_all_finite(out)
    return out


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
            delta_str = "Δ=INCOMPLETE"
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
    "PROGRESS_SCHEMA",
    "ProgressBaselineSpec",
    "ProgressObservation",
    "ProgressUnitSpec",
    "cluster_bootstrap_ci",
    "compare_paired_seeds",
    "compare_progress_reports",
    "estimate_required_origins",
    "format_progress_headline",
    "per_unit_log_progress",
    "score_progress_run",
]
