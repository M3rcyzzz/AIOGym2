"""Tests for the fixed-baseline log-ratio progress ruler, origin-cluster CI, and eligibility gate (#543)."""
from __future__ import annotations

import math

import numpy as np
import pytest

import hflash
from hflash.bench.progress import (
    ProgressBaselineSpec,
    ProgressObservation,
    ProgressUnitSpec,
    cluster_bootstrap_ci,
    compare_paired_seeds,
    compare_progress_reports,
    estimate_required_origins,
    format_progress_headline,
    per_unit_log_progress,
    score_progress_run,
)
from hflash.bench.scale import FrozenScale, per_unit_recovery


def _make_demo_spec(*, n_origins: int = 12, variants_per_origin: int = 1) -> ProgressBaselineSpec:
    units = []
    for o in range(n_origins):
        grp = "single" if o < n_origins // 2 else "mimo"
        fam = f"fam_{o % 2}"
        for v in range(variants_per_origin):
            units.append(
                ProgressUnitSpec(
                    unit_id=f"{grp}:{fam}:o{o}:v{v}",
                    group=grp,
                    family=fam,
                    origin_id=f"origin_{o}",
                    base_cost=1.0 + 0.1 * o,
                    epsilon=1e-3,
                    privileged_ref_cost=0.5 + 0.05 * o,
                )
            )
    # Add one quiet unit and one signed economic unit
    units.append(
        ProgressUnitSpec(
            unit_id="quiet:steady:q0",
            group="single",
            family="quiet",
            origin_id="origin_quiet_0",
            base_cost=0.0,
            epsilon=1e-3,
            is_quiet=True,
        )
    )
    units.append(
        ProgressUnitSpec(
            unit_id="mimo:econ:e0",
            group="mimo",
            family="econ",
            origin_id="origin_econ_0",
            base_cost=2.0,
            epsilon=1e-3,
            has_economic_profit=True,
        )
    )
    return ProgressBaselineSpec(
        name="demo-dev",
        version="v1",
        baseline_controller="fixed_pi_v1",
        baseline_permissions="public",
        units=tuple(units),
        group_weights={"single": 0.5, "mimo": 0.5},
        min_origins=8,
    )


def test_543_h5_saturation_vs_log_ratio_uniform_10pct_sensitivity():
    """Exact #543 contrast: 10% cost drop moves H5 by +0.22/+0.54/+8.79 yet moves log-ratio P uniformly by +10.54P."""
    cases = (
        ("shift", 285.14102, 6.23475, 0.42786, None, 0.22),
        ("tep", 4.65518, 0.24269, 0.18093, None, 0.54),
        # On level, suite tau_floor (~3.8845) exceeds (hold - ref = 1.9315), capping ref H5 near 49.8
        ("level", 4.57768, 3.41622, 2.64622, 3.88448, 8.79),
    )
    for name, j_hold, j_aio, j_ref, suite_tf, exp_h5_gain in cases:
        _, s_before, tf = per_unit_recovery([j_aio], [j_hold], [j_ref], tau_floor=suite_tf)
        _, s_after, _ = per_unit_recovery([0.9 * j_aio], [j_hold], [j_ref], tau_floor=tf)
        h5_gain = float(s_after[0] - s_before[0])
        assert abs(h5_gain - exp_h5_gain) < 0.05, f"{name}: H5 gain {h5_gain:.3f} != {exp_h5_gain}"

        # With eps << J, a 10% drop in J yields ~+10.536P uniformly on EVERY case regardless of Hold!
        p_before = per_unit_log_progress([j_aio], [j_ref], [1e-6])[0]
        p_after = per_unit_log_progress([0.9 * j_aio], [j_ref], [1e-6])[0]
        p_gain = float(p_after - p_before)
        expected_log_gain = 100.0 * math.log(1.0 / 0.9)  # +10.53605
        assert abs(p_gain - expected_log_gain) < 1e-3, f"{name}: log gain {p_gain:.4f} != {expected_log_gain:.4f}"


def test_543_baseline_cancellation_unbounded_and_guards():
    """Paired delta cancels baseline algebraically; unbounded above; forbids privileged/cherry-picked primary baselines."""
    eps = np.array([1e-3, 5e-3, 1e-2])
    j_a = np.array([2.5, 0.4, 10.0])
    j_b = np.array([2.0, 0.36, 8.0])

    # Arbitrary distinct fixed baselines produce identical paired delta P(B) - P(A) to machine precision
    p_a_1 = per_unit_log_progress(j_a, np.array([1.0, 1.0, 1.0]), eps)
    p_b_1 = per_unit_log_progress(j_b, np.array([1.0, 1.0, 1.0]), eps)
    p_a_2 = per_unit_log_progress(j_a, np.array([50.0, 0.2, 300.0]), eps)
    p_b_2 = per_unit_log_progress(j_b, np.array([50.0, 0.2, 300.0]), eps)
    direct = per_unit_log_progress(j_b, j_a, eps)
    assert np.allclose(p_b_1 - p_a_1, direct, atol=1e-12)
    assert np.allclose(p_b_2 - p_a_2, direct, atol=1e-12)

    # Unbounded above: beating baseline by 10x gives > +200P (no 100 ceiling!)
    p_super = float(per_unit_log_progress([0.1], [1.0], [1e-4])[0])
    assert p_super > 220.0

    # Forbids cherry-picked per-unit baseline policy or privileged primary baseline
    u_ok = ProgressUnitSpec("u0", "g", "f", "o0", base_cost=1.0, epsilon=1e-3)
    with pytest.raises(ValueError, match="single_fixed_controller"):
        ProgressBaselineSpec(
            "bad", "v1", "best_of_k", "public", (u_ok,), {"g": 1.0}, baseline_selection_policy="per_unit_best"  # type: ignore[arg-type]
        )
    u_priv = ProgressUnitSpec("u0", "g", "f", "o0", base_cost=1.0, epsilon=1e-3, permissions="privileged")
    with pytest.raises(ValueError, match="privileged"):
        ProgressBaselineSpec("bad", "v1", "oracle", "public", (u_priv,), {"g": 1.0})


def test_543_origin_cluster_bootstrap_anti_inflation_and_sample_sufficiency():
    """Duplicating history variants / permutations under one origin_id must NOT shrink CI or inflate n_origins."""
    spec_1 = _make_demo_spec(n_origins=10, variants_per_origin=1)
    spec_4 = _make_demo_spec(n_origins=10, variants_per_origin=4)

    # Identical per-origin values replicated across 4 history variants per origin
    vals_1 = {}
    vals_4 = {}
    rng = np.random.default_rng(7)
    origin_vals = {f"origin_{o}": float(rng.normal(5.0, 4.0)) for o in range(10)}
    origin_vals["origin_econ_0"] = 3.0
    for u in spec_1.units:
        if not u.is_quiet:
            vals_1[u.unit_id] = origin_vals[u.origin_id]
    for u in spec_4.units:
        if not u.is_quiet:
            vals_4[u.unit_id] = origin_vals[u.origin_id]

    ci_1 = cluster_bootstrap_ci(vals_1, spec_1, n_resamples=1000, seed=42)
    ci_4 = cluster_bootstrap_ci(vals_4, spec_4, n_resamples=1000, seed=42)
    assert ci_1["n_origins"] == ci_4["n_origins"] == 11
    assert ci_1["point"] == ci_4["point"]
    assert ci_1["ci_lo"] == ci_4["ci_lo"] and ci_1["ci_hi"] == ci_4["ci_hi"]

    # Insufficient origins (< min_origins=8) MUST report inconclusive_insufficient_origins, NEVER promote!
    small_spec = _make_demo_spec(n_origins=4, variants_per_origin=3)
    obs_prev = [ProgressObservation(u.unit_id, cost=u.base_cost) for u in small_spec.units]
    obs_cand = [ProgressObservation(u.unit_id, cost=0.8 * u.base_cost) for u in small_spec.units]
    r_prev = score_progress_run(small_spec, obs_prev, candidate_name="prev", n_bootstrap=500)
    r_cand = score_progress_run(small_spec, obs_cand, candidate_name="cand", n_bootstrap=500)
    cmp_small = compare_progress_reports(small_spec, r_prev, r_cand, n_bootstrap=500)
    assert cmp_small["ci95"]["n_origins"] == 5 < small_spec.min_origins
    assert cmp_small["verdict"] == "inconclusive_insufficient_origins"
    assert cmp_small["promote"] is False


def test_543_eligibility_completeness_quiet_econ_power_and_scorecard():
    """Tests separate eligibility gate, missing-unit null full_score, quiet/econ slices, power calc, and FrozenScale hook."""
    spec = _make_demo_spec(n_origins=10, variants_per_origin=1)

    # 1. Clean 10% uniform improvement -> ~+10.53P, eligible, PROMOTE
    obs_prev = [
        ProgressObservation(u.unit_id, cost=u.base_cost, travel=1.0, drift=0.01, economic_profit=-5.0 if u.has_economic_profit else None)
        for u in spec.units
    ]
    obs_good = [
        ProgressObservation(
            u.unit_id,
            cost=0.9 * u.base_cost,
            travel=0.8 if not u.is_quiet else 0.002,
            drift=0.001,
            economic_profit=-2.5 if u.has_economic_profit else None,
        )
        for u in spec.units
    ]
    r_prev = score_progress_run(spec, obs_prev, candidate_name="v1", n_bootstrap=500)
    r_good = score_progress_run(spec, obs_good, candidate_name="v2", n_bootstrap=500)
    cmp_good = compare_progress_reports(spec, r_prev, r_good, n_bootstrap=500)
    assert r_prev["full_score"] == 0.0
    assert abs(r_good["full_score"] - 10.526) < 0.05
    assert r_good["eligibility"]["eligible"] is True
    assert r_good["quiet_slice"]["mean_travel"] == 0.002
    assert r_good["economic_slice"]["mean_economic_profit"] == -2.5
    assert r_good["privileged_reference_gap_p"] is not None
    assert cmp_good["verdict"] == "improved" and cmp_good["promote"] is True
    headline = format_progress_headline(r_good, cmp_good)
    assert "PROMOTE" in headline.splitlines()[0]

    # 2. Same 10% gain PLUS 1 trip -> blocked by separate eligibility gate with per-unit explanation!
    obs_trip = list(obs_good)
    obs_trip[0] = ProgressObservation(obs_good[0].unit_id, cost=obs_good[0].cost, travel=0.8, tripped=True)
    r_trip = score_progress_run(spec, obs_trip, candidate_name="v2_trip", n_bootstrap=500)
    cmp_trip = compare_progress_reports(spec, r_prev, r_trip, n_bootstrap=500)
    assert r_trip["eligibility"]["eligible"] is False
    assert r_trip["eligibility"]["disqualifying_units"][0]["unit_id"] == obs_good[0].unit_id
    assert "trip" in r_trip["eligibility"]["disqualifying_units"][0]["reasons"]
    assert cmp_trip["verdict"] == "blocked" and cmp_trip["promote"] is False

    # 3. Missing 1 unit -> complete=False, full_score=None (never silently report partial score as full!)
    r_miss = score_progress_run(spec, obs_good[1:], candidate_name="v2_miss", n_bootstrap=500)
    assert r_miss["complete"] is False
    assert r_miss["full_score"] is None
    assert obs_good[0].unit_id in r_miss["eligibility"]["missing_units"]

    # 4. Sample-size planning & paired seed comparison
    pwr = estimate_required_origins(target_cost_drop_pct=2.0, paired_origin_std_p=4.0)
    assert abs(pwr["target_delta_p"] - 2.0203) < 1e-3
    assert pwr["required_independent_origins"] >= 20

    s_cmp = compare_paired_seeds([3.1, 2.8, 3.5], min_seeds=3)
    assert s_cmp["verdict"] == "improved"
    s_few = compare_paired_seeds([3.1, 2.8], min_seeds=3)
    assert s_few["verdict"] == "inconclusive_insufficient_seeds"

    # 5. FrozenScale.scorecard() keeps legacy H5 untouched while attaching optional progress_ruler side-by-side
    sc = FrozenScale.from_anchors([10.0, 20.0], [1.0, 2.0], suite="demo")
    mini_spec = ProgressBaselineSpec(
        "mini",
        "v1",
        "fixed_dmc",
        "public",
        (
            ProgressUnitSpec("u0", "g", "f", "o0", 4.0, 1e-3),
            ProgressUnitSpec("u1", "g", "f", "o1", 8.0, 1e-3),
        ),
        {"g": 1.0},
        min_origins=2,
    )
    card_plain = sc.scorecard([3.0, 6.0], safe_pct=100.0, in_spec_pct=95.0, controller="cand")
    card_with = sc.scorecard([3.0, 6.0], safe_pct=100.0, in_spec_pct=95.0, controller="cand", progress_baseline=mini_spec)
    assert card_plain["aiogym_score"] == card_with["aiogym_score"]
    assert "progress_ruler" not in card_plain
    assert abs(card_with["progress_ruler"]["full_score"] - 100.0 * math.log(4.001 / 3.001)) < 0.05
    assert hflash.score_progress_run is score_progress_run
