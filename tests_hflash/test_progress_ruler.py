"""Tests for the fixed-baseline log-ratio progress ruler, origin-weighted CI, contract binding, and sidecar ledgers (#543, #545)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import hflash
from hflash.bench.progress import (
    ProgressBaselineSpec,
    ProgressObservation,
    ProgressUnitSpec,
    build_progress_ledger,
    cluster_bootstrap_ci,
    compare_paired_seeds,
    compare_progress_ledgers,
    compare_progress_reports,
    estimate_required_origins,
    format_progress_headline,
    load_progress_ledger,
    per_unit_log_progress,
    save_progress_ledger,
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
    # Add two independent economic origins so every family has >= 2 origins (estimable CI)
    for ei in range(2):
        units.append(
            ProgressUnitSpec(
                unit_id=f"mimo:econ:e{ei}",
                group="mimo",
                family="econ",
                origin_id=f"origin_econ_{ei}",
                base_cost=2.0 + 0.1 * ei,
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
    origin_vals["origin_econ_1"] = 3.5
    for u in spec_1.units:
        if not u.is_quiet:
            vals_1[u.unit_id] = origin_vals[u.origin_id]
    for u in spec_4.units:
        if not u.is_quiet:
            vals_4[u.unit_id] = origin_vals[u.origin_id]

    ci_1 = cluster_bootstrap_ci(vals_1, spec_1, n_resamples=1000, seed=42)
    ci_4 = cluster_bootstrap_ci(vals_4, spec_4, n_resamples=1000, seed=42)
    assert ci_1["n_origins"] == ci_4["n_origins"] == 12
    assert ci_1["point"] == ci_4["point"]
    assert ci_1["ci_lo"] == ci_4["ci_lo"] and ci_1["ci_hi"] == ci_4["ci_hi"]

    # Insufficient origins (< min_origins=8) MUST report inconclusive_insufficient_origins, NEVER promote!
    small_spec = _make_demo_spec(n_origins=4, variants_per_origin=3)
    obs_prev = [ProgressObservation(u.unit_id, cost=u.base_cost) for u in small_spec.units]
    obs_cand = [ProgressObservation(u.unit_id, cost=0.8 * u.base_cost) for u in small_spec.units]
    r_prev = score_progress_run(small_spec, obs_prev, candidate_name="prev", n_bootstrap=500)
    r_cand = score_progress_run(small_spec, obs_cand, candidate_name="cand", n_bootstrap=500)
    cmp_small = compare_progress_reports(small_spec, r_prev, r_cand, n_bootstrap=500)
    assert cmp_small["ci95"]["n_origins"] == 6 < small_spec.min_origins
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


def test_545_exact_variant_duplication_and_contract_mismatch_reproducers():
    """Exact 7-case #545 reproducer: variant duplication invariance + settlement/task/horizon rejection."""
    def _build_and_score(*, scale: int = 1, tag: str = "a", horizon: int = 720, settled: int = 720, kind: str = "mixed"):
        units = []
        prev = []
        cand = []
        for i in range(20):
            p = 6.0 if i < 8 else -6.0
            for z in range(scale if i < 8 else 1):
                uid = f"r{i:02d}v{z}"
                units.append(ProgressUnitSpec(uid, "g", "f", f"r{i:02d}", 1.0, 0.01, horizon=horizon))
                prev.append(ProgressObservation(uid, 1.0, settled_steps=horizon))
                cost = 1.01 * math.exp(-p / 100.0) - 0.01 if kind == "mixed" else 0.9
                cand.append(ProgressObservation(uid, cost, settled_steps=settled))
        panel = ProgressBaselineSpec("demo", "v1", "controller", "public", tuple(units), {"g": 1.0}, task_sha256=tag * 64)
        a = score_progress_run(panel, prev, candidate_name="A")
        b = score_progress_run(panel, cand, candidate_name="B")
        return panel, a, b

    # 1-3) Duplicating winning 8 origins x1 / x2 / x8 MUST yield bit-identical -1.2000P, CI, std, and promote=False
    ref_out = None
    for scale in (1, 2, 8):
        panel, a, b = _build_and_score(scale=scale)
        q = compare_progress_reports(panel, a, b)
        assert q["complete_pair"] is True
        assert q["ci95"]["n_origins"] == 20
        assert abs(q["delta_p"] - (-1.2)) < 1e-4
        assert q["ci95"]["ci_lo"] < 0.0 < q["ci95"]["ci_hi"]
        assert q["verdict"] == "inconclusive"
        assert q["promote"] is False
        if ref_out is None:
            ref_out = q
        else:
            assert q["delta_p"] == ref_out["delta_p"]
            assert q["ci95"]["ci_lo"] == ref_out["ci95"]["ci_lo"]
            assert q["ci95"]["ci_hi"] == ref_out["ci95"]["ci_hi"]
            assert q["paired_origin_std_p"] == ref_out["paired_origin_std_p"]
            assert q["tail_worst10_delta_p"] == ref_out["tail_worst10_delta_p"]

    # 4) Positive control: coherent 10% reduction MUST still pass & promote at +10.4261P
    panel_pos, a_pos, b_pos = _build_and_score(kind="coherent")
    q_pos = compare_progress_reports(panel_pos, a_pos, b_pos)
    assert b_pos["complete"] is True and q_pos["complete_pair"] is True
    assert abs(q_pos["delta_p"] - 10.4261) < 1e-3
    assert q_pos["verdict"] == "improved" and q_pos["promote"] is True

    # 5) Settled 1 of 720 -> incomplete & rejected!
    panel_s1, a_s1, b_s1 = _build_and_score(settled=1, kind="coherent")
    q_s1 = compare_progress_reports(panel_s1, a_s1, b_s1)
    assert b_s1["complete"] is False and b_s1["full_score"] is None
    assert len(b_s1["eligibility"]["under_settled_units"]) == 20
    assert q_s1["complete_pair"] is False and q_s1["delta_p"] is None
    assert q_s1["verdict"] == "incomparable_contract_mismatch" and q_s1["promote"] is False

    # 6) Different task_sha256 -> rejected!
    panel_a, rep_a, _ = _build_and_score()
    _, _, rep_b_task = _build_and_score(tag="b", kind="coherent")
    q_task = compare_progress_reports(panel_a, rep_a, rep_b_task)
    assert q_task["complete_pair"] is False and q_task["delta_p"] is None
    assert q_task["verdict"] == "incomparable_contract_mismatch" and q_task["promote"] is False

    # 7) Different horizon (96 vs 720) with same unit_ids -> rejected!
    _, _, rep_b_hor = _build_and_score(horizon=96, settled=96, kind="coherent")
    q_hor = compare_progress_reports(panel_a, rep_a, rep_b_hor)
    assert q_hor["complete_pair"] is False and q_hor["delta_p"] is None
    assert q_hor["verdict"] == "incomparable_contract_mismatch" and q_hor["promote"] is False


def test_545_early_stop_settled_retains_failure_and_single_origin_unestimable():
    """Early stop with settled accounting preserves failure; single-origin family is marked unestimable; coupled origins stay grouped."""
    # 1) Early-stopped unit with full rule-settled horizon (executed=12, settled=720, tripped=True)
    units = tuple(ProgressUnitSpec(f"u{i}", "g", "f", f"o{i}", 1.0, 0.01, horizon=720) for i in range(10))
    panel = ProgressBaselineSpec("early", "v1", "pi", "public", units, {"g": 1.0}, task_sha256="e" * 64)
    obs_prev = [ProgressObservation(f"u{i}", 1.0, executed_steps=720, settled_steps=720) for i in range(10)]
    obs_cand = [
        ProgressObservation(
            f"u{i}",
            0.9 if i > 0 else 5.0,
            executed_steps=12 if i == 0 else 720,
            settled_steps=720,
            tripped=(i == 0),
        )
        for i in range(10)
    ]
    r_prev = score_progress_run(panel, obs_prev, candidate_name="prev", require_settled_steps=True)
    r_cand = score_progress_run(panel, obs_cand, candidate_name="cand", require_settled_steps=True)
    assert r_cand["complete"] is True  # accounting IS settled across full 720 horizon
    assert r_cand["eligibility"]["eligible"] is False  # failure MUST still block!
    assert "trip" in r_cand["per_unit"]["u0"]["disqualifiers"]
    assert r_cand["per_unit"]["u0"]["executed_steps"] == 12
    assert r_cand["per_unit"]["u0"]["settled_steps"] == 720
    cmp_e = compare_progress_reports(panel, r_prev, r_cand)
    assert cmp_e["new_disqualifying_count"] == 1
    assert cmp_e["verdict"] == "blocked" and cmp_e["promote"] is False

    # 2) Single-origin family -> flagged under_sampled_families, ci_estimable=False, cannot promote!
    us_single = tuple(
        [ProgressUnitSpec(f"a{i}", "g1", "f1", f"oa{i}", 1.0, 0.01, horizon=96) for i in range(8)]
        + [ProgressUnitSpec("lone", "g2", "lone_fam", "o_lone", 1.0, 0.01, horizon=96)]
    )
    panel_lone = ProgressBaselineSpec("lone", "v1", "pi", "public", us_single, {"g1": 0.5, "g2": 0.5}, task_sha256="d" * 64)
    rp1 = score_progress_run(panel_lone, [ProgressObservation(u.unit_id, 1.0, settled_steps=96) for u in us_single], candidate_name="A")
    rp2 = score_progress_run(panel_lone, [ProgressObservation(u.unit_id, 0.85, settled_steps=96) for u in us_single], candidate_name="B")
    cmp_lone = compare_progress_reports(panel_lone, rp1, rp2)
    assert "g2:lone_fam" in cmp_lone["ci95"]["under_sampled_families"]
    assert cmp_lone["ci95"]["ci_estimable"] is False
    assert cmp_lone["verdict"] == "inconclusive_under_sampled_family"
    assert cmp_lone["promote"] is False

    # 3) Two disjoint coupled cross-stratum pairs (like pair_sign recent+archive & pair_delay recent+archive)
    us_coupled = []
    for task in ("pair_sign", "pair_delay"):
        for where in ("recent", "archive"):
            for i in range(4):
                us_coupled.append(
                    ProgressUnitSpec(f"{task}:{where}:u{i}", task, where, f"{task}:u{i}", 1.0, 0.01, horizon=40)
                )
    panel_c = ProgressBaselineSpec(
        "coupled", "v1", "hold", "public", tuple(us_coupled), {"pair_sign": 0.5, "pair_delay": 0.5}, task_sha256="f" * 64
    )
    obs_c1 = [ProgressObservation(u.unit_id, 1.0, settled_steps=40) for u in us_coupled]
    obs_c2 = [ProgressObservation(u.unit_id, 0.9, settled_steps=40) for u in us_coupled]
    rc1 = score_progress_run(panel_c, obs_c1, candidate_name="A")
    rc2 = score_progress_run(panel_c, obs_c2, candidate_name="B")
    cmp_c = compare_progress_reports(panel_c, rc1, rc2, n_bootstrap=400)
    assert cmp_c["ci95"]["n_origins"] == 8
    assert cmp_c["ci95"]["ci_estimable"] is True
    assert cmp_c["verdict"] == "improved" and cmp_c["promote"] is True


def test_545_in_order_vs_swapped_summary_only_and_independent_subprocess_ledgers(tmp_path: Path):
    """Exact #545 comment reproducer: identical marginal summaries, opposite paired verdicts, verified in a 2nd subprocess."""
    us = tuple(ProgressUnitSpec(str(i), "g", "f", str(i), 1.0, 0.01, horizon=720) for i in range(16))
    panel = ProgressBaselineSpec("panel", "1", "B", "public", us, {"g": 1.0}, task_sha256="c" * 64)

    def _run(low: float, high: float, name: str, trip_idx: int | None = None):
        pts = [low] * 8 + [high] * 8
        obs = [
            ProgressObservation(
                str(i),
                1.01 * math.exp(-q / 100.0) - 0.01,
                travel=0.25,
                tripped=(trip_idx == i),
                executed_steps=720,
                settled_steps=720,
            )
            for i, q in enumerate(pts)
        ]
        return score_progress_run(panel, obs, candidate_name=name, n_bootstrap=500, require_settled_steps=True)

    rep_a = _run(-5.0, 5.0, "A")
    rep_b_in = _run(-2.0, 8.0, "B_in")
    rep_b_sw = _run(8.0, -2.0, "B_sw")
    rep_b_trip = _run(-2.0, 8.0, "B_trip", trip_idx=3)

    # Identical marginal score, mean cost, worst10, and marginal CI between B_in and B_sw!
    assert rep_b_in["full_score"] == rep_b_sw["full_score"] == 3.0
    assert rep_b_in["mean_raw_cost"] == rep_b_sw["mean_raw_cost"]
    assert rep_b_in["worst10_progress"] == rep_b_sw["worst10_progress"] == -2.0
    assert rep_b_in["ci95"]["ci_lo"] == rep_b_sw["ci95"]["ci_lo"]
    assert rep_b_in["ci95"]["ci_hi"] == rep_b_sw["ci95"]["ci_hi"]

    # Opposite paired verdicts!
    out_in = compare_progress_reports(panel, rep_a, rep_b_in, n_bootstrap=500)
    out_sw = compare_progress_reports(panel, rep_a, rep_b_sw, n_bootstrap=500)
    out_trip = compare_progress_reports(panel, rep_a, rep_b_trip, n_bootstrap=500)
    assert out_in["delta_p"] == 3.0 and out_in["ci95"]["ci_lo"] == 3.0 and out_in["ci95"]["ci_hi"] == 3.0
    assert out_in["verdict"] == "improved" and out_in["promote"] is True
    assert out_sw["delta_p"] == 3.0 and out_sw["ci95"]["ci_lo"] < 0.0 < out_sw["ci95"]["ci_hi"]
    assert out_sw["verdict"] == "inconclusive" and out_sw["promote"] is False
    assert out_trip["new_disqualifying_count"] == 1 and out_trip["promote"] is False

    # Summary-only reports (missing per_unit) MUST show trend only and mark paired verdict unavailable!
    sum_a = {k: v for k, v in rep_a.items() if k != "per_unit"}
    sum_b = {k: v for k, v in rep_b_in.items() if k != "per_unit"}
    out_sum = compare_progress_reports(panel, sum_a, sum_b)
    assert out_sum["paired_available"] is False
    assert out_sum["summary_trend_delta_p"] == 3.0
    assert out_sum["delta_p"] is None
    assert out_sum["verdict"] == "paired_unavailable_summary_only"
    assert out_sum["promote"] is False

    # Persist compact sidecar ledgers and verify BIT-EXACT comparison in an independent 2nd subprocess (no policy rerun!)
    p_a = save_progress_ledger(tmp_path / "a.json", build_progress_ledger(panel, rep_a, checkpoint_ref="ckpt_a", step=100))
    p_in = save_progress_ledger(tmp_path / "b_in.json", build_progress_ledger(panel, rep_b_in, checkpoint_ref="ckpt_in", step=200))
    p_sw = save_progress_ledger(tmp_path / "b_sw.json", build_progress_ledger(panel, rep_b_sw, checkpoint_ref="ckpt_sw", step=200))
    p_tr = save_progress_ledger(tmp_path / "b_tr.json", build_progress_ledger(panel, rep_b_trip, checkpoint_ref="ckpt_tr", step=200))

    # In-process ledger check
    assert compare_progress_ledgers(load_progress_ledger(p_a), load_progress_ledger(p_in), n_bootstrap=500)["verdict"] == "improved"

    # Independent 2nd Python subprocess reading ONLY the persisted JSON ledger files
    code = (
        "import json, sys; "
        "from hflash.bench.progress import load_progress_ledger, compare_progress_ledgers; "
        "la = load_progress_ledger(sys.argv[1]); "
        "out = [compare_progress_ledgers(la, load_progress_ledger(p), n_bootstrap=500) for p in sys.argv[2:]]; "
        "print(json.dumps(out))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(p_a), str(p_in), str(p_sw), str(p_tr)],
        check=True,
        capture_output=True,
        text=True,
    )
    sub_in, sub_sw, sub_tr = json.loads(proc.stdout)
    for sub, ref in ((sub_in, out_in), (sub_sw, out_sw), (sub_tr, out_trip)):
        assert sub["delta_p"] == ref["delta_p"]
        assert sub["ci95"] == ref["ci95"]
        assert sub["new_disqualifying_count"] == ref["new_disqualifying_count"]
        assert sub["verdict"] == ref["verdict"]
        assert sub["promote"] == ref["promote"]
    assert sub_in["prev_checkpoint_ref"] == "ckpt_a" and sub_in["cand_checkpoint_ref"] == "ckpt_in"
    assert sub_in["prev_step"] == 100 and sub_in["cand_step"] == 200


def test_547_practical_threshold_row_permutation_invariance_and_origin_remap():
    """#547: min_practical_delta_p gate, whole-pair row permutation invariance, shared vs independent origins, & ledger remap."""
    from hflash.bench.progress import remap_progress_ledger_origins

    # 1) Whole-pair & within-pair row permutation invariance (both independent and shared-parent regimes)
    def _build_panel(order: list[int], *, shared_across_fams: bool) -> ProgressBaselineSpec:
        raw_units = []
        for fam in ("recent", "archive"):
            for p_i in range(4):
                oid = f"shared_p{p_i}" if shared_across_fams else f"{fam}_p{p_i}"
                for v_i, vname in enumerate(("pos", "neg")):
                    raw_units.append(
                        ProgressUnitSpec(
                            unit_id=f"{fam}:p{p_i}:{vname}",
                            group="pair_sign",
                            family=fam,
                            origin_id=oid,
                            base_cost=1.0,
                            epsilon=0.01,
                            horizon=40,
                            variant_name=vname,
                        )
                    )
        ordered = tuple(raw_units[i] for i in order)
        return ProgressBaselineSpec(
            "perm_test", "v3", "hold", "public", ordered, {"pair_sign": 1.0}, task_sha256="a" * 64, min_origins=4
        )

    def _run_perm(order: list[int], *, shared_across_fams: bool):
        panel = _build_panel(order, shared_across_fams=shared_across_fams)
        obs_a = []
        obs_b = []
        for u in panel.units:
            p_i = int(u.unit_id.split(":p")[1].split(":")[0])
            high = (p_i % 2 == 0)
            if u.family == "archive":
                high = not high
            shift = 2.5 if high else -1.5
            obs_a.append(ProgressObservation(u.unit_id, 1.0, executed_steps=40, settled_steps=40))
            obs_b.append(
                ProgressObservation(
                    u.unit_id,
                    1.01 * math.exp(-shift / 100.0) - 0.01,
                    executed_steps=40,
                    settled_steps=40,
                )
            )
        ra = score_progress_run(panel, obs_a, candidate_name="A", n_bootstrap=500)
        rb = score_progress_run(panel, obs_b, candidate_name="B", n_bootstrap=500)
        return panel, ra, rb, compare_progress_reports(panel, ra, rb, n_bootstrap=500)

    id_order = list(range(16))
    # Permute pairs and flip twins within pairs across both families
    perm_order = [5, 4, 1, 0, 7, 6, 3, 2, 13, 12, 9, 8, 15, 14, 11, 10]
    for shared in (False, True):
        _, _, rb1, c1 = _run_perm(id_order, shared_across_fams=shared)
        _, _, rb2, c2 = _run_perm(perm_order, shared_across_fams=shared)
        assert rb1["full_score"] == rb2["full_score"]
        assert rb1["worst10_progress"] == rb2["worst10_progress"]
        assert c1["delta_p"] == c2["delta_p"]
        assert c1["ci95"] == c2["ci95"]
        assert c1["verdict"] == c2["verdict"] and c1["promote"] == c2["promote"]

    # Independent draws (+2.5/-1.5 in opposite order across recent/archive) MUST be inconclusive,
    # whereas genuinely shared physical parents across families cancel variance by construction.
    _, _, _, c_indep = _run_perm(id_order, shared_across_fams=False)
    _, _, _, c_shared = _run_perm(id_order, shared_across_fams=True)
    assert c_indep["ci95"]["n_origins"] == 8
    assert c_indep["ci95"]["ci_lo"] < 0.0 < c_indep["ci95"]["ci_hi"]
    assert c_indep["verdict"] == "inconclusive" and c_indep["promote"] is False
    assert c_shared["ci95"]["n_origins"] == 4
    assert c_shared["ci95"]["ci_lo"] == c_shared["ci95"]["ci_hi"] == c_shared["delta_p"] == 0.5

    # 2) Minimum practical improvement threshold (`min_practical_delta_p`) prevents promoting tiny positive noise
    panel_sh, ra_sh, rb_sh, _ = _run_perm(id_order, shared_across_fams=True)
    c_zero_thresh = compare_progress_reports(panel_sh, ra_sh, rb_sh, n_bootstrap=500, min_practical_delta_p=0.0)
    c_prac_thresh = compare_progress_reports(panel_sh, ra_sh, rb_sh, n_bootstrap=500, min_practical_delta_p=1.0)
    assert c_zero_thresh["verdict"] == "improved" and c_zero_thresh["promote"] is True
    assert c_prac_thresh["verdict"] == "below_practical_threshold" and c_prac_thresh["promote"] is False
    assert c_prac_thresh["min_practical_delta_p"] == 1.0

    # 3) Offline origin remap recomputes a persisted ledger without re-running any policy & changes contract_sha256
    led_a = build_progress_ledger(panel_sh, ra_sh, checkpoint_ref="a", step=10)
    led_b = build_progress_ledger(panel_sh, rb_sh, checkpoint_ref="b", step=20)
    origin_map = {u.unit_id: f"{u.family}_p{u.unit_id.split(':p')[1].split(':')[0]}" for u in panel_sh.units}
    led_a_rem = remap_progress_ledger_origins(led_a, origin_map, new_spec_version="v3-remapped", n_bootstrap=500)
    led_b_rem = remap_progress_ledger_origins(led_b, origin_map, new_spec_version="v3-remapped", n_bootstrap=500)
    assert led_a_rem["contract_sha256"] != led_a["contract_sha256"]
    assert led_a_rem["remapped_from_contract_sha256"] == led_a["contract_sha256"]
    # Old vs remapped ledger cannot accidentally cross-pair
    cross = compare_progress_ledgers(led_a, led_b_rem, n_bootstrap=500)
    assert cross["verdict"] == "incomparable_contract_mismatch" and cross["promote"] is False
    # Remapped pair reproduces the exact independent-origin inconclusive verdict!
    rem_cmp = compare_progress_ledgers(led_a_rem, led_b_rem, n_bootstrap=500)
    assert rem_cmp["delta_p"] == c_indep["delta_p"]
    assert rem_cmp["ci95"] == c_indep["ci95"]
    assert rem_cmp["verdict"] == "inconclusive" and rem_cmp["promote"] is False
