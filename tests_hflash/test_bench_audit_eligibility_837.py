"""Regression tests for Issue #837: suite anchor audit indices, official eligibility, and raw-J preservation.

Verifies:
  1. `audit_suite_anchors` reports exact failing unit indices (e.g. `below_floor=3 [17,18,59]`,
     capped to first 16 indices with `,...(+N)` for large batches).
  2. Registered `shift-12x5` (`seed=507001`, 64x8x720) carries explicit `official_eligible=False`
     and `eligibility_note` metadata (while preserving `counts_in_overall=True` / `leaderboard_suites()`
     compatibility and catalog field ownership), and its real Hold losses on units 17, 18, 59 match #837.
  3. `python -m hflash.bench eval` ALWAYS runs `_anchor_gate` (never short-circuiting), preserves
     raw `J` (`mean_loss`, `median_loss`, `p90_loss`, `per_unit_loss`), and emits explicit
     `meta.anchor_gate` + `meta.official_failure_reasons` whenever `official=False`.
  4. `python -m hflash.bench list` and `audit` surface suite-level official ineligibility explicitly.

Standalone `hflash` test (zero `aio` imports).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hflash.bench.audit import audit_suite_anchors
from hflash.bench.cli import main as bench_cli_main
from hflash.bench.pack import freeze_pack, sha256_file, write_manifest
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import BENCH_VERSION, SCORECARD_SCHEMA, dumps_strict
from hflash.bench.suites import (
    SUITES,
    build_suite_batches,
    leaderboard_suites,
    official_eligible_suites,
)
from hflash.compose import catalog_snapshot, diff_catalog_snapshots
from hflash.control.baselines import Hold
from hflash.control.oracle import BATCH_DIGEST, compute_batch_sha256


def test_audit_suite_anchors_reports_exact_below_floor_indices_and_caps_at_16() -> None:
    # 1. Exact #837 distribution: 64 units, median_gap = 106.2494 -> tau_floor = 10.62494,
    #    units 17, 18, 59 below tau_floor with zero Hold failures/trips.
    hold = [126.2494] * 64
    oracle = [20.0] * 64
    hold[17], oracle[17] = 6.958359, 0.148911
    hold[18], oracle[18] = 5.203751, 0.050197
    hold[59], oracle[59] = 21.729092, 15.744779

    ag = audit_suite_anchors(
        hold,
        oracle,
        hold_failed=[False] * 64,
        hold_tripped=[False] * 64,
    )
    assert ag.passed is False
    assert "below_floor=3 [17,18,59]" in ag.detail
    assert "tau_floor=10.6249" in ag.detail
    assert "hold_fail=0, hold_trip=0" in ag.detail

    # 2. >16 failing units caps the listed indices at 16 with explicit overflow count
    hold_many = [100.0] * 64
    oracle_many = [10.0] * 64
    for idx in range(20):
        hold_many[idx], oracle_many[idx] = 2.0, 0.5
    ag_many = audit_suite_anchors(hold_many, oracle_many)
    assert ag_many.passed is False
    expected_prefix = "below_floor=20 [" + ",".join(str(i) for i in range(16)) + ",...(+4)]"
    assert expected_prefix in ag_many.detail

    # 3. Clean passing anchors omit bracketed index list
    ag_ok = audit_suite_anchors([100.0, 120.0, 110.0], [20.0, 25.0, 15.0])
    assert ag_ok.passed is True
    assert "below_floor=0," in ag_ok.detail


def test_shift_12x5_real_units_17_18_59_hold_losses_and_suite_eligibility_metadata() -> None:
    torch.set_num_threads(1)

    spec = SUITES["shift-12x5"]
    assert spec.seed == 507_001
    assert spec.n_units == 64
    assert spec.n_windows == 8
    assert spec.steps_per_window == 720
    assert spec.counts_in_overall is True
    assert spec.official_eligible is False
    assert spec.eligibility_note is not None
    for token in ("17", "18", "59", "tau_floor", "#837"):
        assert token in spec.eligibility_note

    assert "shift-12x5" in leaderboard_suites()
    assert "shift-12x5" not in official_eligible_suites()
    assert "synth-12x5" in official_eligible_suites()

    # Catalog snapshot & diff classify official_eligible / eligibility_note with zero unknown fields
    snap = catalog_snapshot()
    assert snap["bench_suites"]["leaderboard_count"] == 9
    assert snap["bench_suites"]["specs"]["shift-12x5"]["official_eligible"] is False
    d_same = diff_catalog_snapshots(snap, copy.deepcopy(snap))
    assert d_same["overall_verdict"] == "zero_impact"
    assert d_same["unknown_assessments"] == []

    snap_note = copy.deepcopy(snap)
    snap_note["bench_suites"]["specs"]["shift-12x5"]["eligibility_note"] += " "
    d_note = diff_catalog_snapshots(snap, snap_note)
    assert d_note["overall_verdict"] == "display_only"
    assert d_note["unknown_assessments"] == []

    snap_elig = copy.deepcopy(snap)
    snap_elig["bench_suites"]["specs"]["shift-12x5"]["official_eligible"] = True
    d_elig = diff_catalog_snapshots(snap, snap_elig)
    assert d_elig["overall_verdict"] == "impact_detected"
    assert "scoring_and_aggregation" in d_elig["retest_scopes"]

    # Real shift-12x5 Hold losses on units 17, 18, 59 match #837 verbatim (units 17 & 18 < tau_floor ~10.625)
    bs = build_suite_batches("shift-12x5", device="cpu")
    sub = [b.select_units([17, 18, 59]) for b in bs]
    res = PublicRunner().run(sub, Hold(), steps=720)
    assert not bool(res.failed.any())
    assert not bool(res.tripped.any())
    j17, j18, j59 = [float(x) for x in res.unit_losses.tolist()]
    assert j17 == pytest.approx(6.958360, abs=1e-4)
    assert j18 == pytest.approx(5.203751, abs=1e-4)
    assert j59 == pytest.approx(21.729092, abs=1e-4)
    assert j17 < 10.625 and j18 < 10.625


def test_cli_eval_preserves_raw_j_and_explicit_failure_reasons_when_anchors_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.set_num_threads(1)

    # Build a 64-unit 1-window synth-12x5 batch (fast 8-step rollout) with anchors failing at [17, 18, 59]
    bs = build_suite_batches("synth-12x5", n_units=64, n_windows=1, device="cpu")
    pack_p = tmp_path / "synth-12x5.npz"
    entry = freeze_pack(bs, pack_p, suite_name="synth-12x5")

    hold = [126.2494] * 64
    oracle = [20.0] * 64
    hold[17], oracle[17] = 6.958359, 0.148911
    hold[18], oracle[18] = 5.203751, 0.050197
    hold[59], oracle[59] = 21.729092, 15.744779
    refs = {
        "version": BENCH_VERSION,
        "suite": "synth-12x5",
        "frozen": True,
        "n_units": 64,
        "n_windows": 1,
        "steps": 8,
        "batch_digest": BATCH_DIGEST,
        "batch_sha256": compute_batch_sha256(bs),
        "hold_losses": hold,
        "oracle_losses": oracle,
        "hold_failed": [False] * 64,
        "hold_tripped": [False] * 64,
    }
    refs_p = tmp_path / "synth-12x5.refs.json"
    refs_p.write_text(dumps_strict(refs, indent=2), encoding="utf-8")

    entry["refs_sha256"] = sha256_file(refs_p)
    mf_p = tmp_path / "manifest.json"
    write_manifest(mf_p, {"version": BENCH_VERSION, "suites": {"synth-12x5": entry}})

    out_p = tmp_path / "card.json"
    rc = bench_cli_main(
        [
            "eval",
            "--suite",
            "synth-12x5",
            "--ctl",
            "hold",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_p),
            "--refs",
            str(refs_p),
            "--steps",
            "8",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    card = json.loads(out_p.read_text(encoding="utf-8"))

    assert card["schema"] == SCORECARD_SCHEMA
    assert card["compliant"] is True
    assert card["official"] is False

    # Raw J statistics are ALWAYS preserved intact even when official=False
    per_u = np.asarray(card["per_unit_loss"], dtype=np.float64)
    assert per_u.size == 64 and bool(np.all(np.isfinite(per_u)))
    assert card["mean_loss"] == pytest.approx(float(np.mean(per_u)), abs=1e-5)
    assert card["median_loss"] == pytest.approx(float(np.median(per_u)), abs=1e-5)
    assert card["p90_loss"] == pytest.approx(float(np.percentile(per_u, 90.0)), abs=1e-5)

    # anchor_gate MUST run without short-circuiting and surface [17,18,59] + official_failure_reasons
    meta = card["meta"]
    assert meta["suite_official_eligible"] is True
    assert meta["anchor_gate"]["passed"] is False
    assert "below_floor=3 [17,18,59]" in meta["anchor_gate"]["detail"]
    reasons = meta["official_failure_reasons"]
    assert any(r.startswith("suite_anchors_failed:") and "below_floor=3 [17,18,59]" in r for r in reasons)
    assert any(r.startswith("steps_mismatch:") for r in reasons)
    assert any(r.startswith("shape_mismatch:") for r in reasons)


def test_cli_list_eval_and_audit_disqualify_official_ineligible_shift_12x5(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.set_num_threads(1)

    # 1. `list --json` and text mode explicitly surface shift-12x5's ineligibility
    assert bench_cli_main(["list", "--json"]) == 0
    list_payload = json.loads(capsys.readouterr().out)
    assert "shift-12x5" not in list_payload["official_eligible_suites"]
    shift_entry = next(s for s in list_payload["suites"] if s["name"] == "shift-12x5")
    assert shift_entry["official_eligible"] is False
    assert "#837" in str(shift_entry["eligibility_note"])

    assert bench_cli_main(["list"]) == 0
    list_txt = capsys.readouterr().out
    assert "shift-12x5" in list_txt and "not official-audit eligible" in list_txt

    # 2. `eval` on shift-12x5 records suite_not_official_eligible even when synthetic anchors pass,
    #    while preserving raw J (`mean_loss`, `median_loss`, `p90_loss`, `per_unit_loss`)
    bs = build_suite_batches("shift-12x5", n_units=4, n_windows=1, device="cpu")
    pack_p = tmp_path / "shift-12x5.npz"
    entry = freeze_pack(bs, pack_p, suite_name="shift-12x5")
    refs_ok = {
        "version": BENCH_VERSION,
        "suite": "shift-12x5",
        "frozen": True,
        "n_units": 4,
        "n_windows": 1,
        "steps": 8,
        "batch_digest": BATCH_DIGEST,
        "batch_sha256": compute_batch_sha256(bs),
        "hold_losses": [100.0, 110.0, 120.0, 130.0],
        "oracle_losses": [10.0, 12.0, 14.0, 16.0],
        "hold_failed": [False] * 4,
        "hold_tripped": [False] * 4,
    }
    refs_ok_p = tmp_path / "shift-ok.refs.json"
    refs_ok_p.write_text(dumps_strict(refs_ok, indent=2), encoding="utf-8")
    entry["refs_sha256"] = sha256_file(refs_ok_p)
    mf_p = tmp_path / "manifest.json"
    write_manifest(mf_p, {"version": BENCH_VERSION, "suites": {"shift-12x5": entry}})

    out_p = tmp_path / "shift_card.json"
    assert (
        bench_cli_main(
            [
                "eval",
                "--suite",
                "shift-12x5",
                "--ctl",
                "hold",
                "--pack",
                str(pack_p),
                "--manifest",
                str(mf_p),
                "--refs",
                str(refs_ok_p),
                "--steps",
                "8",
                "--out",
                str(out_p),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    card = json.loads(out_p.read_text(encoding="utf-8"))
    assert card["official"] is False
    assert len(card["per_unit_loss"]) == 4
    assert all(k in card for k in ("mean_loss", "median_loss", "p90_loss", "per_unit_loss"))
    assert card["meta"]["suite_official_eligible"] is False
    assert "#837" in card["meta"]["suite_eligibility_note"]
    assert card["meta"]["anchor_gate"]["passed"] is True
    assert any(r.startswith("suite_not_official_eligible:") for r in card["meta"]["official_failure_reasons"])

    # 3. `audit` on shift-12x5 fails with explicit suite_official_eligibility + failing anchor indices
    refs_bad = dict(refs_ok)
    refs_bad["hold_losses"] = [100.0, 2.0, 120.0, 130.0]
    refs_bad["oracle_losses"] = [10.0, 0.5, 14.0, 16.0]
    refs_bad_p = tmp_path / "shift-bad.refs.json"
    refs_bad_p.write_text(dumps_strict(refs_bad, indent=2), encoding="utf-8")
    entry_bad = dict(entry, refs_sha256=sha256_file(refs_bad_p))
    mf_bad_p = tmp_path / "manifest-bad.json"
    write_manifest(mf_bad_p, {"version": BENCH_VERSION, "suites": {"shift-12x5": entry_bad}})

    rc_audit = bench_cli_main(
        [
            "audit",
            "--suite",
            "shift-12x5",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_bad_p),
            "--refs",
            str(refs_bad_p),
            "--steps",
            "8",
            "--json",
        ]
    )
    assert rc_audit == 1
    audit_payload = json.loads(capsys.readouterr().out)
    assert audit_payload["passed"] is False
    gates_by_name = {g["name"]: g for g in audit_payload["gates"]}
    assert gates_by_name["suite_official_eligibility"]["passed"] is False
    assert "#837" in gates_by_name["suite_official_eligibility"]["detail"]
    assert gates_by_name["suite_anchors"]["passed"] is False
    assert "below_floor=1 [1]" in gates_by_name["suite_anchors"]["detail"]
