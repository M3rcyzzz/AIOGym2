"""Unit tests for Issue #731 Bench v2 side-by-side score, raw J, worst-10% recovery & divergence audit.

Verifies:
  1. Exact Issue #731 24x10 synthetic A vs B example (32 units from frozen `hflash-batch-v2-audited/1.0`
     `synth-24x10_n32_w1_s720.refs.json`, SHA256 `6e36b931f62bad55497cf804f37e11373cc49c611272568d3b96b9c38f8c3fa4`):
     - Preserves exact official per-unit scores `87.480137` (A) vs `87.552615` (B) (`delta = +0.072477`).
     - Reports exact raw mean losses `2.918261` (A) vs `2.947948` (B) (`delta = +0.029688`).
     - Reports exact `wins=1, losses=1, ties=30` and flags `score_vs_j_divergent = True` in both directions.
  2. `worst_10pct_raw_recovery` exact `max(1, ceil(0.10 * n))` untruncated raw-recovery semantics
     (before `[-100, +120]` clamping and smooth negative floor).
  3. Additive per-track report fields (`mean_raw_loss`, `worst_10pct_raw_recovery`, `per_unit_raw_score`),
     strict RFC-8259 JSON validity (`dumps_strict`), subset-safe comparison (`None` blind units),
     and CLI summary / side-by-side comparison formatting (`format_bench_v2_summary`,
     `format_bench_v2_comparison`).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from aio.bench_v2 import (
    compare_bench_v2_reports,
    compare_track_controllers,
    evaluate_siso_1x1,
    evaluate_wired_cascade_12x5,
    format_bench_v2_comparison,
    format_bench_v2_summary,
    load_bench_v2_refs,
    score_per_unit_v2,
    summarize_track_report,
    worst_10pct_raw_recovery,
)
from hflash.bench.scale import dumps_strict, per_unit_recovery
from hflash.control.baselines import Hold

# Exact frozen 32-unit 24x10 reference vectors from Issue #731
# (`hflash-batch-v2-audited/1.0`, `refs/synth-24x10_n32_w1_s720.refs.json`,
#  SHA256 `6e36b931f62bad55497cf804f37e11373cc49c611272568d3b96b9c38f8c3fa4`)
_FROZEN_24X10_HOLD: tuple[float, ...] = (
    7.6140313319786195, 2.9376714909358563, 163.30091638108297, 0.8094987953373199,
    109.54206426563181, 44.38065810706656, 42.52127366791448, 23.721375690468633,
    15.280219705367466, 376.16413589545135, 86.32217159382132, 40.68843597852875,
    2.1833985355959133, 6.155144078680027, 49.60731435470389, 76.2221592460466,
    0.3711696540853506, 4.767331945669392, 18.41818749233758, 193.2276914944614,
    43.82581365021729, 7.035391504961473, 3.2217678153082683, 396.00021476826174,
    76.43991023968354, 4.900023010121771, 103.09161350298352, 3.728325688602651,
    2.0760420578975607, 2.5156238302024025, 74.12726202845927, 0.09390936324268453,
)
_FROZEN_24X10_ORACLE: tuple[float, ...] = (
    0.23653212783358726, 0.04308915696574006, 0.647184618066115, 0.07345833810294934,
    0.33467584761167385, 0.018138328656692296, 0.060479528962576384, 0.010201837602185801,
    0.11021915850053518, 0.018250013135628934, 1.710408263601536, 0.06875196529689236,
    0.01017619464546183, 0.07491999919558318, 0.19434766503495549, 4.570703445542081,
    0.0034915151074469374, 0.07842921131677884, 8.851615289292852, 0.09844185639010065,
    0.047453720427826494, 0.9670351203223515, 0.1142557939103723, 0.21869996322076649,
    0.11721816755003286, 0.19606446089541094, 0.13322169879406995, 0.06639713224702677,
    0.26872383960365975, 0.03189115301658576, 8.546240903221234, 0.009046455406220472,
)
_FROZEN_24X10_STATIC_MPC: tuple[float, ...] = (
    0.2638356363603488, 0.3739784092800636, 1.6234115911066445, 0.12351762760713719,
    0.7792703478366606, 0.20853962646612298, 0.36318496435514735, 0.013571530270515544,
    0.1967156212298377, 5.844025731294629, 2.339200303478296, 0.19662764290968038,
    0.05046451471210274, 0.10986894871270865, 5.555653604130131, 51.88627378182991,
    0.009569183627289148, 0.13591494357288578, 8.97890906183158, 0.753616791242652,
    0.5298555621365475, 1.3672037598716178, 0.14376952171640814, 0.47246558568547675,
    0.3760133181058116, 0.19757582463567638, 0.13322169879406995, 0.9401375518002654,
    0.3746066020063977, 0.1100538137889199, 8.715919520091044, 0.21737265790213248,
)


# ==============================================================================
# 1. Exact Issue #731 24x10 Synthetic A vs B Divergence Audit
# ==============================================================================
def test_issue_731_exact_24x10_synthetic_divergence_and_official_scores() -> None:
    """Exact reproduction of Issue #731 24x10 A vs B example (`87.480137` vs `87.552615`)."""
    h = np.asarray(_FROZEN_24X10_HOLD, dtype=np.float64)
    o = np.asarray(_FROZEN_24X10_ORACLE, dtype=np.float64)
    a = np.asarray(_FROZEN_24X10_STATIC_MPC, dtype=np.float64)
    b = a.copy()
    b[3] -= 0.05
    b[23] += 1.0

    # Verify locked `score_per_unit_v2` preserves exact official H5 scores verbatim
    raw_a, sa, tf = per_unit_recovery(a, h, o)
    raw_b, sb, _ = per_unit_recovery(b, h, o, tau_floor=tf)
    sc_v2_a = score_per_unit_v2(a, h, o)
    sc_v2_b = score_per_unit_v2(b, h, o)
    assert sc_v2_a["bench_score_exact"] == pytest.approx(87.480137, abs=1e-6)
    assert sc_v2_b["bench_score_exact"] == pytest.approx(87.552615, abs=1e-6)
    assert sc_v2_a["bench_score"] == pytest.approx(round(float(sa.mean()), 4), abs=1e-9)
    assert sc_v2_b["bench_score"] == pytest.approx(round(float(sb.mean()), 4), abs=1e-9)
    assert sc_v2_a["mean_raw_loss"] == pytest.approx(2.918261, abs=1e-6)
    assert sc_v2_b["mean_raw_loss"] == pytest.approx(2.947948, abs=1e-6)

    # Verify side-by-side comparison flags `score_vs_j_divergent = True`
    safe_all = [True] * 32
    cmp_ab = compare_track_controllers(
        a, b, h, o,
        safe_a=safe_all, safe_b=safe_all,
        track="synth-24x10",
        controller_a="Static-MPC (A)",
        controller_b="Synthetic (B)",
    )
    _ = dumps_strict(cmp_ab)
    assert cmp_ab["comparable"] is True
    assert cmp_ab["n_units"] == 32
    assert cmp_ab["score_a"] == pytest.approx(87.480137, abs=1e-6)
    assert cmp_ab["score_b"] == pytest.approx(87.552615, abs=1e-6)
    assert cmp_ab["delta_score"] == pytest.approx(0.072477, abs=1e-6)
    assert cmp_ab["mean_raw_loss_a"] == pytest.approx(2.918261, abs=1e-6)
    assert cmp_ab["mean_raw_loss_b"] == pytest.approx(2.947948, abs=1e-6)
    assert cmp_ab["delta_mean_raw_loss"] == pytest.approx(0.029688, abs=1e-6)
    assert cmp_ab["safe_pct_a"] == 100.0 and cmp_ab["safe_pct_b"] == 100.0
    assert cmp_ab["n_fail_or_trip_a"] == 0 and cmp_ab["n_fail_or_trip_b"] == 0
    assert (cmp_ab["wins"], cmp_ab["losses"], cmp_ab["ties"]) == (1, 1, 30)
    assert cmp_ab["score_vs_j_divergent"] is True
    assert cmp_ab["divergence_note"] == "SCORE_UP_J_WORSE"

    # Worst-10% raw recovery uses max(1, ceil(0.10 * 32)) = 4 worst untruncated units
    exp_w10_a = float(np.mean(np.sort(raw_a)[:4]))
    exp_w10_b = float(np.mean(np.sort(raw_b)[:4]))
    assert cmp_ab["worst_10pct_raw_recovery_a"] == pytest.approx(exp_w10_a, abs=1e-6)
    assert cmp_ab["worst_10pct_raw_recovery_b"] == pytest.approx(exp_w10_b, abs=1e-6)
    assert cmp_ab["summary_a"]["worst_10pct_k"] == 4

    # Reversed direction (B -> A): score drops while mean J improves -> ALSO divergent!
    cmp_ba = compare_track_controllers(b, a, h, o, track="synth-24x10", controller_a="B", controller_b="A")
    assert cmp_ba["score_vs_j_divergent"] is True
    assert cmp_ba["divergence_note"] == "SCORE_DOWN_J_BETTER"
    assert (cmp_ba["wins"], cmp_ba["losses"], cmp_ba["ties"]) == (1, 1, 30)

    # Consistent improvement (B strictly lower loss on all 32 units) -> NOT divergent
    b_good = np.maximum(o, a * 0.85)
    cmp_good = compare_track_controllers(a, b_good, h, o, track="synth-24x10")
    assert cmp_good["score_vs_j_divergent"] is False
    assert cmp_good["divergence_note"] == ""
    assert cmp_good["delta_score"] > 0.0 and cmp_good["delta_mean_raw_loss"] < 0.0
    assert cmp_good["losses"] == 0 and cmp_good["wins"] > 0

    # Exact tie -> NOT divergent
    cmp_tie = compare_track_controllers(a, a, h, o, track="synth-24x10")
    assert cmp_tie["score_vs_j_divergent"] is False
    assert (cmp_tie["wins"], cmp_tie["losses"], cmp_tie["ties"]) == (0, 0, 32)


# ==============================================================================
# 2. Worst-10% Raw Recovery (`max(1, ceil(0.10 * n))`) Before Clamping
# ==============================================================================
def test_worst_10pct_raw_recovery_ceil_and_untruncated() -> None:
    for n in (1, 5, 10, 11, 12, 16, 20, 32):
        vals = np.arange(n, dtype=np.float64) * 10.0 - 200.0
        k = max(1, int(math.ceil(0.10 * n)))
        assert worst_10pct_raw_recovery(vals) == pytest.approx(float(np.mean(vals[:k])), abs=1e-12)

    # Catastrophic blowup on 1 of 10 units: smooth_negative_floor + [-100, +120] clamps per-unit score
    # to > -100, while `worst_10pct_raw_recovery` preserves the true untruncated raw recovery (-500.0)!
    h = np.full(10, 20.0)
    o = np.full(10, 10.0)  # gap = 10.0 -> tau_floor = 1.0, denom = 10.0
    c = np.full(10, 10.0)
    c[0] = 70.0  # raw_s[0] = 100 * (20 - 70) / 10 = -500.0
    sc = score_per_unit_v2(c, h, o)
    assert sc["per_unit_score"][0] > -100.0  # shaped/clamped floor
    assert sc["per_unit_raw_score"][0] == pytest.approx(-500.0, abs=1e-6)
    assert sc["worst_10pct_raw_recovery"] == pytest.approx(-500.0, abs=1e-4)

    s_rep = summarize_track_report(c, h, o, safe=[False] + [True] * 9, track="catastrophic-test")
    assert s_rep["worst_10pct_raw_recovery"] == pytest.approx(-500.0, abs=1e-6)
    assert s_rep["worst_10pct_k"] == 1
    assert s_rep["safe_pct"] == 90.0
    assert s_rep["n_fail_or_trip"] == 1


# ==============================================================================
# 3. Full Report Comparison, Subset Safety, Live Evaluators & CLI Formatting
# ==============================================================================
def test_compare_bench_v2_reports_subset_and_formatting() -> None:
    h = list(_FROZEN_24X10_HOLD)
    o = list(_FROZEN_24X10_ORACLE)
    a = list(_FROZEN_24X10_STATIC_MPC)
    b = list(a)
    b[3] -= 0.05
    b[23] += 1.0

    # Partial subset track (e.g. Static-MPC has None on blind units 28..31)
    a_sub: list[float | None] = [float(x) for x in a[:28]] + [None, None, None, None]
    b_sub: list[float | None] = [float(x) * 0.90 for x in a]

    rep_a = {
        "controller": {"name": "Baseline-A"},
        "tracks": {
            "synth-24x10": {
                "n_units": 32,
                "hold_losses": h,
                "oracle_losses": o,
                "per_unit_loss": a,
                "per_unit_safe": [True] * 32,
            },
            "siso-1x1": {
                "n_units": 32,
                "hold_losses": h,
                "oracle_losses": o,
                "per_unit_loss": a_sub,
                "per_unit_safe": [True] * 28 + [None] * 4,
            },
        },
    }
    rep_b = {
        "controller": {"name": "Candidate-B"},
        "tracks": {
            "synth-24x10": {
                "n_units": 32,
                "hold_losses": h,
                "oracle_losses": o,
                "per_unit_loss": b,
                "per_unit_safe": [True] * 32,
            },
            "siso-1x1": {
                "n_units": 32,
                "hold_losses": h,
                "oracle_losses": o,
                "per_unit_loss": b_sub,
                "per_unit_safe": [True] * 32,
            },
        },
    }

    cmp_doc = compare_bench_v2_reports(rep_a, rep_b)
    _ = dumps_strict(cmp_doc)
    assert cmp_doc["any_score_vs_j_divergent"] is True
    assert cmp_doc["divergent_tracks"] == ["synth-24x10"]
    assert cmp_doc["tracks"]["siso-1x1"]["is_subset"] is True
    assert cmp_doc["tracks"]["siso-1x1"]["n_units"] == 28
    assert cmp_doc["tracks"]["siso-1x1"]["n_units_total"] == 32
    assert cmp_doc["tracks"]["siso-1x1"]["score_vs_j_divergent"] is False

    tbl_cmp = format_bench_v2_comparison(cmp_doc)
    assert "Side-by-Side Audit (#731)" in tbl_cmp
    assert "SCORE!=J(SCORE_UP_J_WORSE)" in tbl_cmp
    assert "1/1/30" in tbl_cmp
    assert "28/32" in tbl_cmp
    assert "score_vs_j_divergent=True" in tbl_cmp


def test_live_track_reports_and_locked_refs_summary_include_731_fields() -> None:
    """Live track evaluators emit additive #731 fields without altering official scores; summary renders cleanly."""
    r_siso = evaluate_siso_1x1(Hold(), mode="hold", steps=16, n_per_cat=1, device="cpu")
    r_wired = evaluate_wired_cascade_12x5(Hold(), mode="hold", n_units=4, steps=16, device="cpu")
    for rep in (r_siso, r_wired):
        _ = dumps_strict(rep)
        assert rep["bench_score"] == 0.0
        assert rep["mean_raw_loss"] == rep["mean_loss"]
        assert rep["worst_10pct_raw_recovery"] == 0.0
        assert len(rep["per_unit_raw_score"]) == rep["n_units"]

    refs = load_bench_v2_refs()
    tbl = format_bench_v2_summary(refs)
    assert "MeanJ" in tbl and "W10%Rec" in tbl and "Audit" in tbl
    assert "AIOGym Bench v2" in tbl and "v2_overall_11_mean" in tbl
