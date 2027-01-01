"""Regression tests for Issues #837 & #848: dynamic pack+refs audit status, exact failing unit indices, and raw-J preservation.

Verifies the first-principles registry/audit separation (#8277725293):
  1. `audit_suite_anchors` reports exact failing unit indices for `below_floor` (e.g. #837 `[17,18,59]`
     and #848 `[4,9,11,15,17]`), `hold_fail`, and `hold_trip`, capped to first 16 indices with `,...(+N)`.
  2. The suite registry (`SUITES` / `SuiteSpec` / `catalog_snapshot`) declares only what each suite tests
     and leaderboard membership (`counts_in_overall`, `leaderboard_suites()`), with zero hardcoded
     per-suite `official_eligible` flags or failing-unit exceptions in source code; real Hold losses
     still reproduce #837 (`shift-12x5` units 17, 18, 59) and #848 (`cascade-2rate` units 4, 9, 11, 15, 17).
  3. `python -m hflash.bench eval` and `audit` derive official qualification (`official=True` /
     `meta.audit_status` in `{"passed", "unaudited", "failed"}`) strictly and dynamically from the
     supplied frozen pack + manifest + refs audit result, ALWAYS preserving raw `J` (`mean_loss`,
     `median_loss`, `p90_loss`, `per_unit_loss`), `meta.anchor_gate`, and `meta.official_failure_reasons`.

Standalone `hflash` test (zero `aio` imports).
"""
from __future__ import annotations

import copy
from dataclasses import fields as dataclass_fields, replace as dataclass_replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash.bench as hbench
from hflash.bench.audit import audit_suite_anchors
from hflash.bench.cli import main as bench_cli_main
from hflash.bench.pack import freeze_pack, sha256_file, write_manifest
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import BENCH_VERSION, SCORECARD_SCHEMA, dumps_strict
from hflash.bench.suites import (
    SUITES,
    SuiteSpec,
    build_suite_batches,
    leaderboard_suites,
)
from hflash.compose import catalog_snapshot, diff_catalog_snapshots
from hflash.control.baselines import Hold
from hflash.control.oracle import BATCH_DIGEST, compute_batch_sha256


def test_audit_suite_anchors_reports_exact_failing_indices_and_caps_at_16() -> None:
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

    # 2. Exact #848 cascade-2rate distribution: 32 units, median_gap = 222.7753 -> tau_floor = 22.2775,
    #    units 4, 9, 11, 15, 17 below tau_floor even with zero Hold failures/trips.
    hold_c = [232.7753] * 32
    oracle_c = [10.0] * 32
    hold_c[4], oracle_c[4] = 8.501688, 0.320571
    hold_c[9], oracle_c[9] = 19.467308, 0.243161
    hold_c[11], oracle_c[11] = 6.267158, 1.863430
    hold_c[15], oracle_c[15] = 17.893766, 2.982594
    hold_c[17], oracle_c[17] = 17.509785, 1.668294

    ag_c = audit_suite_anchors(
        hold_c,
        oracle_c,
        hold_failed=[False] * 32,
        hold_tripped=[False] * 32,
    )
    assert ag_c.passed is False
    assert "below_floor=5 [4,9,11,15,17]" in ag_c.detail
    assert "tau_floor=22.2775" in ag_c.detail
    assert "hold_fail=0, hold_trip=0" in ag_c.detail

    # 3. Hold failure / interlock trip indices are surfaced symmetrically
    ag_ht = audit_suite_anchors(
        [100.0, 120.0, 110.0, 130.0],
        [10.0, 15.0, 12.0, 14.0],
        hold_failed=[False, True, False, True],
        hold_tripped=[False, False, True, False],
    )
    assert ag_ht.passed is False
    assert "below_floor=0" in ag_ht.detail
    assert "hold_fail=2 [1,3]" in ag_ht.detail
    assert "hold_trip=1 [2]" in ag_ht.detail

    # 4. >16 failing units caps the listed indices at 16 with explicit overflow count
    hold_many = [100.0] * 64
    oracle_many = [10.0] * 64
    for idx in range(20):
        hold_many[idx], oracle_many[idx] = 2.0, 0.5
    ag_many = audit_suite_anchors(hold_many, oracle_many)
    assert ag_many.passed is False
    expected_prefix = "below_floor=20 [" + ",".join(str(i) for i in range(16)) + ",...(+4)]"
    assert expected_prefix in ag_many.detail

    # 5. Clean passing anchors omit bracketed index lists
    ag_ok = audit_suite_anchors([100.0, 120.0, 110.0], [20.0, 25.0, 15.0])
    assert ag_ok.passed is True
    assert "below_floor=0, hold_fail=0, hold_trip=0" in ag_ok.detail


def test_registry_has_no_hardcoded_eligibility_and_reproduces_837_848_hold_losses() -> None:
    torch.set_num_threads(1)

    # 1. Registry declares only suite definition & leaderboard membership (zero hardcoded eligibility flags)
    spec_field_names = {f.name for f in dataclass_fields(SuiteSpec)}
    assert "official_eligible" not in spec_field_names
    assert "eligibility_note" not in spec_field_names
    assert not hasattr(hbench, "official_eligible_suites")

    lb = leaderboard_suites()
    assert len(lb) == 9
    assert "shift-12x5" in lb
    assert "cascade-2rate" in lb
    assert "unpaired-12x5" not in lb

    # Catalog snapshot & diff classify all SuiteSpec fields with zero unknown fields
    snap = catalog_snapshot()
    assert snap["bench_suites"]["leaderboard_count"] == 9
    for s_dict in snap["bench_suites"]["specs"].values():
        assert "official_eligible" not in s_dict
        assert "eligibility_note" not in s_dict
    d_same = diff_catalog_snapshots(snap, copy.deepcopy(snap))
    assert d_same["overall_verdict"] == "zero_impact"
    assert d_same["unknown_assessments"] == []

    # 2. Real shift-12x5 Hold losses on units 17, 18, 59 match #837 verbatim
    bs_shift = build_suite_batches("shift-12x5", device="cpu")
    sub_shift = [b.select_units([17, 18, 59]) for b in bs_shift]
    res_shift = PublicRunner().run(sub_shift, Hold(), steps=720)
    assert not bool(res_shift.failed.any())
    assert not bool(res_shift.tripped.any())
    j17, j18, j59 = [float(x) for x in res_shift.unit_losses.tolist()]
    assert j17 == pytest.approx(6.958360, abs=1e-4)
    assert j18 == pytest.approx(5.203751, abs=1e-4)
    assert j59 == pytest.approx(21.729092, abs=1e-4)
    assert j17 < 10.625 and j18 < 10.625

    # 3. Real cascade-2rate Hold losses on units 4, 9, 11, 15, 17 match #848 verbatim
    spec_cas = SUITES["cascade-2rate"]
    assert (spec_cas.seed, spec_cas.n_units, spec_cas.n_windows, spec_cas.steps_per_window) == (509_001, 32, 6, 720)
    bs_cas = build_suite_batches("cascade-2rate", device="cpu")
    sub_cas = [b.select_units([4, 9, 11, 15, 17]) for b in bs_cas]
    res_cas = PublicRunner().run(sub_cas, Hold(), steps=720)
    assert not bool(res_cas.failed.any())
    assert not bool(res_cas.tripped.any())
    j_cas = [float(x) for x in res_cas.unit_losses.tolist()]
    expected_cas = [8.501688, 19.467308, 6.267158, 17.893766, 17.509785]
    for got, exp in zip(j_cas, expected_cas):
        assert got == pytest.approx(exp, abs=1e-4)
        assert got < 22.277533


def test_cli_eval_preserves_raw_j_and_dynamic_audit_status_when_anchors_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.set_num_threads(1)

    # Build a 32-unit 1-window cascade-2rate batch (fast 8-step rollout) with #848 anchors failing at [4,9,11,15,17]
    bs = build_suite_batches("cascade-2rate", n_units=32, n_windows=1, device="cpu")
    pack_p = tmp_path / "cascade-2rate.npz"
    entry = freeze_pack(bs, pack_p, suite_name="cascade-2rate")

    hold = [232.7753] * 32
    oracle = [10.0] * 32
    hold[4], oracle[4] = 8.501688, 0.320571
    hold[9], oracle[9] = 19.467308, 0.243161
    hold[11], oracle[11] = 6.267158, 1.863430
    hold[15], oracle[15] = 17.893766, 2.982594
    hold[17], oracle[17] = 17.509785, 1.668294
    refs = {
        "version": BENCH_VERSION,
        "suite": "cascade-2rate",
        "frozen": True,
        "n_units": 32,
        "n_windows": 1,
        "steps": 8,
        "batch_digest": BATCH_DIGEST,
        "batch_sha256": compute_batch_sha256(bs),
        "hold_losses": hold,
        "oracle_losses": oracle,
        "hold_failed": [False] * 32,
        "hold_tripped": [False] * 32,
    }
    refs_p = tmp_path / "cascade-2rate.refs.json"
    refs_p.write_text(dumps_strict(refs, indent=2), encoding="utf-8")

    entry["refs_sha256"] = sha256_file(refs_p)
    mf_p = tmp_path / "manifest.json"
    write_manifest(mf_p, {"version": BENCH_VERSION, "suites": {"cascade-2rate": entry}})

    out_p = tmp_path / "card.json"
    rc = bench_cli_main(
        [
            "eval",
            "--suite",
            "cascade-2rate",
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
    assert per_u.size == 32 and bool(np.all(np.isfinite(per_u)))
    assert card["mean_loss"] == pytest.approx(float(np.mean(per_u)), abs=1e-5)
    assert card["median_loss"] == pytest.approx(float(np.median(per_u)), abs=1e-5)
    assert card["p90_loss"] == pytest.approx(float(np.percentile(per_u, 90.0)), abs=1e-5)

    # anchor_gate MUST run without short-circuiting and surface [4,9,11,15,17] + audit_status="failed"
    meta = card["meta"]
    assert meta["audit_status"] == "failed"
    assert "suite_official_eligible" not in meta
    assert meta["anchor_gate"]["passed"] is False
    assert "below_floor=5 [4,9,11,15,17]" in meta["anchor_gate"]["detail"]
    reasons = meta["official_failure_reasons"]
    assert any(r.startswith("suite_anchors_failed:") and "below_floor=5 [4,9,11,15,17]" in r for r in reasons)
    assert not any(r.startswith("suite_not_official_eligible") for r in reasons)
    assert any(r.startswith("steps_mismatch:") for r in reasons)
    assert any(r.startswith("shape_mismatch:") for r in reasons)

    # Same pack+refs WITHOUT --manifest -> unaudited (never pretends audited) while still surfacing anchor_gate
    out_un = tmp_path / "card_unaudited.json"
    assert (
        bench_cli_main(
            [
                "eval",
                "--suite",
                "cascade-2rate",
                "--ctl",
                "hold",
                "--pack",
                str(pack_p),
                "--refs",
                str(refs_p),
                "--steps",
                "8",
                "--out",
                str(out_un),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    card_un = json.loads(out_un.read_text(encoding="utf-8"))
    assert card_un["official"] is False
    assert card_un["meta"]["audit_status"] == "unaudited"
    assert "missing_manifest_or_refs_sha" in card_un["meta"]["official_failure_reasons"]
    assert card_un["meta"]["anchor_gate"]["passed"] is False


def test_cli_list_eval_and_audit_dynamic_passed_unaudited_failed_without_suite_name_exceptions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.set_num_threads(1)

    # 1. `list --json` and text mode declare suite registry only (no hardcoded official_eligible list)
    assert bench_cli_main(["list", "--json"]) == 0
    list_payload = json.loads(capsys.readouterr().out)
    assert "official_eligible_suites" not in list_payload
    assert len(list_payload["leaderboard_suites"]) == 9
    assert bench_cli_main(["list"]) == 0
    list_txt = capsys.readouterr().out
    assert "shift-12x5" in list_txt and "cascade-2rate" in list_txt
    assert "not official-audit eligible" not in list_txt

    # 2. A frozen shift-12x5 pack whose own anchors PASS gets official=True / audit_status="passed"
    #    (proving standalone 64-unit vs alternate 32-unit/clean packs of the same suite name never falsely collide!)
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
    entry_ok = dict(entry, refs_sha256=sha256_file(refs_ok_p))
    mf_ok_p = tmp_path / "manifest-ok.json"
    write_manifest(mf_ok_p, {"version": BENCH_VERSION, "suites": {"shift-12x5": entry_ok}})

    # Temporarily align the registered shape/steps for this fast 4x1x8 unit test so all official gates match
    compact_spec = dataclass_replace(SUITES["shift-12x5"], n_units=4, n_windows=1, steps_per_window=8)
    monkeypatch.setitem(SUITES, "shift-12x5", compact_spec)

    out_ok = tmp_path / "shift_ok_card.json"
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
                str(mf_ok_p),
                "--refs",
                str(refs_ok_p),
                "--steps",
                "8",
                "--out",
                str(out_ok),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    card_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert card_ok["official"] is True
    assert card_ok["meta"]["audit_status"] == "passed"
    assert card_ok["meta"]["anchor_gate"]["passed"] is True
    assert "official_failure_reasons" not in card_ok["meta"]

    # `audit` passes with audit_status="passed" when this frozen pack+manifest+refs is healthy
    rc_audit_ok = bench_cli_main(
        [
            "audit",
            "--suite",
            "shift-12x5",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_ok_p),
            "--refs",
            str(refs_ok_p),
            "--steps",
            "8",
            "--json",
        ]
    )
    assert rc_audit_ok == 0
    audit_ok = json.loads(capsys.readouterr().out)
    assert audit_ok["passed"] is True
    assert audit_ok["audit_status"] == "passed"
    assert "suite_official_eligibility" not in {g["name"] for g in audit_ok["gates"]}

    # 3. `eval` WITHOUT frozen refs/manifest -> official=False, audit_status="unaudited", raw J preserved
    out_un = tmp_path / "shift_unaudited.json"
    assert (
        bench_cli_main(
            [
                "eval",
                "--suite",
                "shift-12x5",
                "--ctl",
                "hold",
                "--n",
                "4",
                "--windows",
                "1",
                "--steps",
                "8",
                "--out",
                str(out_un),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    card_un = json.loads(out_un.read_text(encoding="utf-8"))
    assert card_un["official"] is False
    assert card_un["meta"]["audit_status"] == "unaudited"
    assert "missing_frozen_refs" in card_un["meta"]["official_failure_reasons"]
    assert all(k in card_un for k in ("mean_loss", "median_loss", "p90_loss", "per_unit_loss"))

    # 4. Same suite with failing anchor refs -> official=False, audit_status="failed", exact failing unit index
    refs_bad = dict(refs_ok)
    refs_bad["hold_losses"] = [100.0, 2.0, 120.0, 130.0]
    refs_bad["oracle_losses"] = [10.0, 0.5, 14.0, 16.0]
    refs_bad_p = tmp_path / "shift-bad.refs.json"
    refs_bad_p.write_text(dumps_strict(refs_bad, indent=2), encoding="utf-8")
    entry_bad = dict(entry, refs_sha256=sha256_file(refs_bad_p))
    mf_bad_p = tmp_path / "manifest-bad.json"
    write_manifest(mf_bad_p, {"version": BENCH_VERSION, "suites": {"shift-12x5": entry_bad}})

    out_bad = tmp_path / "shift_bad_card.json"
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
                str(mf_bad_p),
                "--refs",
                str(refs_bad_p),
                "--steps",
                "8",
                "--out",
                str(out_bad),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    card_bad = json.loads(out_bad.read_text(encoding="utf-8"))
    assert card_bad["official"] is False
    assert card_bad["meta"]["audit_status"] == "failed"
    assert card_bad["meta"]["anchor_gate"]["passed"] is False
    assert "below_floor=1 [1]" in card_bad["meta"]["anchor_gate"]["detail"]
    assert all(k in card_bad for k in ("mean_loss", "median_loss", "p90_loss", "per_unit_loss"))

    rc_audit_bad = bench_cli_main(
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
    assert rc_audit_bad == 1
    audit_bad = json.loads(capsys.readouterr().out)
    assert audit_bad["passed"] is False
    assert audit_bad["audit_status"] == "failed"
    gates_by_name = {g["name"]: g for g in audit_bad["gates"]}
    assert gates_by_name["suite_anchors"]["passed"] is False
    assert "below_floor=1 [1]" in gates_by_name["suite_anchors"]["detail"]

    # 5. Manifest missing refs_sha256 keeps audit_status="unaudited" (never claims "passed" without refs_sha256)
    mf_nosha_p = tmp_path / "manifest-nosha.json"
    write_manifest(mf_nosha_p, {"version": BENCH_VERSION, "suites": {"shift-12x5": dict(entry)}})
    rc_nosha = bench_cli_main(
        [
            "audit",
            "--suite",
            "shift-12x5",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_nosha_p),
            "--refs",
            str(refs_ok_p),
            "--steps",
            "8",
            "--json",
        ]
    )
    assert rc_nosha == 0
    audit_nosha = json.loads(capsys.readouterr().out)
    assert audit_nosha["passed"] is True
    assert audit_nosha["audit_status"] == "unaudited"
