"""Tests for W6 Unified Reference-Anchor & Completeness-Guard invariants (#8272942340).

Covers:
1. Strict suite/arm/unit-count/digest completeness guard in `monitoring/train_status.py`
   (`_score_unit_losses_payload_stdlib`, `_score_dev_report_per_unit_stdlib`,
   `_extract_dev_eval_metrics`, `_normalize_eval_curve`, `_read_m5_eval_bundle`),
   including exact reproduction of `#8272942340` (`omniplan_losses` full=53.01,
   dropping `dev-fault-12x5` -> None instead of 57.04, only `dev-linear-48x20` -> None instead of 83.29).
2. Matching strict completeness guard in `aio/m4/dev_diag_720.py` (`score_dev_report_0_100`):
   keeps per-suite slices visible in `suite_bench_scores`, sets headline `bench_score=None` on
   missing normalizable suites, missing multi-arm normalizable arms, or `batch_sha256` mismatches,
   and exposes `complete_suite_set` + `missing_normalizable_suites` + `missing_normalizable_arms`.
3. Single canonical refs builder (`scripts/build_dev_bench_refs.py`):
   stamps wiring-complete `compute_batch_sha256(..., version="auto")` + `batch_digest`,
   preserves `StaticMPC.from_batch(..., horizon_mode="per_unit")`, and keeps zero v1/v2 bloat.
4. Per-unit `StaticMPC.from_batch(..., horizon_mode="per_unit")` first-tick action invariance:
   same plant yields identical first-tick action regardless of neighbor plants or batch ordering.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    build_dev_diag_batch,
    load_dev_bench_refs,
    score_dev_report_0_100,
)
from hflash.control.baselines import StaticMPC
from hflash.control.dmc import effective_unit_horizons
from hflash.control.oracle import (
    BATCH_DIGEST,
    compute_batch_sha256,
)
from hflash.core.step import observe, reset
from monitoring import train_status as ts
import scripts.build_dev_bench_refs as ref_builder


def _build_omniplan_unit_payload(refs: dict[str, Any], mode_key: str, *, include_sha: bool = False) -> dict[str, Any]:
    mref = refs["modes"][mode_key]
    suites: dict[str, Any] = {}
    shas: dict[str, str] = {}
    for sname, sref in mref["suites"].items():
        if include_sha and isinstance(sref.get("batch_sha256"), str):
            shas[sname] = str(sref["batch_sha256"])
        if "arms" in sref:
            suites[sname] = {a: list(sref["arms"][a]["omniplan_losses"]) for a in BLIND_PRIMARY_ARMS}
        else:
            suites[sname] = list(sref["omniplan_losses"])
    payload: dict[str, Any] = {
        "steps": int(mref["steps"]),
        "n_scale": float(mref["n_scale"]),
        "suites": suites,
    }
    if include_sha and shas:
        payload["batch_sha256"] = shas
    return payload


def _build_fake_dev_report_from_refs(
    refs: dict[str, Any],
    mode_key: str,
    *,
    loss_key: str = "omniplan_losses",
    safe_key: str = "omniplan_safe_pct",
    include_sha: bool = False,
) -> dict[str, Any]:
    mref = refs["modes"][mode_key]
    steps = int(mref["steps"])
    n_scale = float(mref["n_scale"])
    flbl = f"0-{steps}"
    suites_out: dict[str, Any] = {}
    for sname, sref in mref["suites"].items():
        if "arms" in sref:
            arms_out: dict[str, Any] = {}
            for aname in BLIND_PRIMARY_ARMS:
                aref = sref["arms"][aname]
                ul = aref[loss_key]
                fl = aref[loss_key.replace("_losses", "_full_losses")]
                arms_out[aname] = {
                    "n_units": len(ul),
                    "full_window_label": flbl,
                    "windows": {flbl: {"slot": "full", "mean_loss": float(np.mean(fl)), "safe_pct": float(aref[safe_key])}},
                    "units": [
                        {"unit_idx": i, "windows": {flbl: {"slot": "full", "scored_loss": float(ul[i]), "loss": float(fl[i])}}}
                        for i in range(len(ul))
                    ],
                }
            entry: dict[str, Any] = {
                "kind": "blind_counterfactual",
                "n_units": int(sref["n_units"]),
                "steps": steps,
                "arms": arms_out,
            }
        else:
            ul = sref[loss_key]
            fl = sref[loss_key.replace("_losses", "_full_losses")]
            entry = {
                "kind": "linear_mixed",
                "n_units": len(ul),
                "steps": steps,
                "full_window_label": flbl,
                "windows": {flbl: {"slot": "full", "mean_loss": float(np.mean(fl)), "safe_pct": float(sref[safe_key])}},
                "units": [
                    {"unit_idx": i, "windows": {flbl: {"slot": "full", "scored_loss": float(ul[i]), "loss": float(fl[i])}}}
                    for i in range(len(ul))
                ],
            }
        if include_sha and isinstance(sref.get("batch_sha256"), str):
            entry["batch_sha256"] = str(sref["batch_sha256"])
        suites_out[sname] = entry
    return {
        "schema": "aio-dev-720-diag/1.0",
        "config": {"steps": steps, "n_scale": n_scale},
        "suites": suites_out,
    }


# ==============================================================================
# 1. monitoring/train_status.py: Exact #8272942340 Completeness & Digest Guards
# ==============================================================================
def test_train_status_stdlib_scorer_rejects_partial_suites_arms_counts_and_digests() -> None:
    """Exact #8272942340 reproduction: partial payloads MUST return None (never 57.04 or 83.29)."""
    refs = load_dev_bench_refs()
    full_payload = _build_omniplan_unit_payload(refs, "full_720", include_sha=True)
    expected_full = float(refs["modes"]["full_720"]["summary"]["omniplan_score"])
    assert expected_full == pytest.approx(55.15, abs=1e-6)

    # Full payload (with matching batch_sha256) scores exact 55.15
    assert ts._score_unit_losses_payload_stdlib(full_payload, mode="full_720", refs=refs) == pytest.approx(55.15, abs=1e-6)

    # Dropping raw-only dev-mech-train6 on full_720 still contains every expected normalizable suite -> exact 55.15
    norm_only_payload = copy.deepcopy(full_payload)
    norm_only_payload["suites"].pop("dev-mech-train6")
    norm_only_payload["batch_sha256"].pop("dev-mech-train6")
    assert ts._score_unit_losses_payload_stdlib(norm_only_payload, mode="full_720", refs=refs) == pytest.approx(55.15, abs=1e-6)

    # #8272942340 counterexample 1: dropping normalizable `dev-fault-12x5` previously returned 57.04 -> MUST be None!
    no_fault = copy.deepcopy(full_payload)
    no_fault["suites"].pop("dev-fault-12x5")
    assert ts._score_unit_losses_payload_stdlib(no_fault, mode="full_720", refs=refs) is None

    # #8272942340 counterexample 2: keeping only `dev-linear-48x20` previously returned 83.29 -> MUST be None!
    only_48x20 = {
        "steps": 720,
        "n_scale": 1.0,
        "suites": {"dev-linear-48x20": list(full_payload["suites"]["dev-linear-48x20"])},
    }
    assert ts._score_unit_losses_payload_stdlib(only_48x20, mode="full_720", refs=refs) is None

    # Missing any normalizable arm in multi-arm suite `dev-blind-12x5` -> MUST be None!
    missing_arm = copy.deepcopy(full_payload)
    missing_arm["suites"]["dev-blind-12x5"].pop("allow_probe")
    assert ts._score_unit_losses_payload_stdlib(missing_arm, mode="full_720", refs=refs) is None

    # Unit count mismatch on any normalizable suite -> MUST be None!
    bad_count = copy.deepcopy(full_payload)
    bad_count["suites"]["dev-linear-12x5"] = bad_count["suites"]["dev-linear-12x5"][:-1]
    assert ts._score_unit_losses_payload_stdlib(bad_count, mode="full_720", refs=refs) is None

    # Unit count mismatch on a multi-arm suite arm -> MUST be None!
    bad_arm_count = copy.deepcopy(full_payload)
    bad_arm_count["suites"]["dev-blind-12x5"]["no_probe"] = bad_arm_count["suites"]["dev-blind-12x5"]["no_probe"][:-1]
    assert ts._score_unit_losses_payload_stdlib(bad_arm_count, mode="full_720", refs=refs) is None

    # batch_sha256 mismatch on payload -> MUST be None!
    bad_sha = copy.deepcopy(full_payload)
    bad_sha["batch_sha256"]["dev-wired-normal-12x5"] = "0" * 64
    assert ts._score_unit_losses_payload_stdlib(bad_sha, mode="full_720", refs=refs) is None

    # Full report digest mismatch via _extract_unit_losses_payload + _score_dev_report_per_unit_stdlib -> None!
    full_rep = _build_fake_dev_report_from_refs(refs, "full_720", include_sha=True)
    assert ts._score_dev_report_per_unit_stdlib(full_rep, refs=refs) == pytest.approx(55.15, abs=1e-6)
    bad_rep_sha = copy.deepcopy(full_rep)
    bad_rep_sha["suites"]["dev-linear-12x5"]["batch_sha256"] = "f" * 64
    assert ts._score_dev_report_per_unit_stdlib(bad_rep_sha, refs=refs) is None

    # screen_384 has 7 normalizable suites (including dev-mech-train6): dropping dev-mech-train6 -> MUST be None!
    scr_payload = _build_omniplan_unit_payload(refs, "screen_384", include_sha=True)
    expected_scr = float(refs["modes"]["screen_384"]["summary"]["omniplan_score"])
    assert ts._score_unit_losses_payload_stdlib(scr_payload, mode="screen_384", refs=refs) == pytest.approx(expected_scr, abs=1e-6)
    scr_no_mech = copy.deepcopy(scr_payload)
    scr_no_mech["suites"].pop("dev-mech-train6")
    assert ts._score_unit_losses_payload_stdlib(scr_no_mech, mode="screen_384", refs=refs) is None


def test_train_status_extract_metrics_and_curves_reject_partial_stale_scalars(tmp_path: Path) -> None:
    """Partial/mismatched payloads NEVER fall back to stale scalar `bench_score` in metrics or curves."""
    refs = load_dev_bench_refs()
    full_payload = _build_omniplan_unit_payload(refs, "full_720", include_sha=True)
    no_fault_payload = copy.deepcopy(full_payload)
    no_fault_payload["suites"].pop("dev-fault-12x5")
    only_48x20_rep = _build_fake_dev_report_from_refs(refs, "full_720", include_sha=True)
    only_48x20_rep["suites"] = {"dev-linear-48x20": only_48x20_rep["suites"]["dev-linear-48x20"]}

    # 1. Direct _extract_dev_eval_metrics: partial payload with stale scalar 57.04 MUST NOT emit bench_score
    m_partial_only = ts._extract_dev_eval_metrics(
        [],
        eval_rows=[
            {
                "step": 100,
                "mode": "full_720",
                "steps": 720,
                "n_scale": 1.0,
                "bench_score": 57.04,
                "safe_pct": 97.62,
                "unit_scored_losses": no_fault_payload,
            }
        ],
    )
    assert "bench_score" not in m_partial_only
    assert m_partial_only["safe_pct"] == 97.62

    # 2. If step 50 was complete (53.01) and step 100 is partial (stale 83.29), step 50 stays intact
    m_preserve_prev = ts._extract_dev_eval_metrics(
        [],
        eval_rows=[
            {
                "step": 50,
                "mode": "full_720",
                "steps": 720,
                "n_scale": 1.0,
                "bench_score": 10.0,
                "safe_pct": 97.62,
                "unit_scored_losses": full_payload,
            },
            {
                "step": 100,
                "mode": "full_720",
                "steps": 720,
                "n_scale": 1.0,
                "bench_score": 83.29,
                "safe_pct": 100.0,
                "report": only_48x20_rep,
            },
        ],
    )
    assert m_preserve_prev["bench_score"] == pytest.approx(55.15, abs=1e-2)
    assert m_preserve_prev["dev_eval_step"] == 50

    # 3. Record carrying explicit complete_suite_set=False or non-empty batch_sha256_mismatches is rejected
    m_flag_rejected = ts._extract_dev_eval_metrics(
        [],
        eval_rows=[
            {"step": 80, "mode": "full_720", "bench_score": 83.29, "complete_suite_set": False, "safe_pct": 100.0},
            {
                "step": 90,
                "mode": "full_720",
                "bench_score": 77.77,
                "batch_sha256_mismatches": {"dev-linear-12x5": {"built": "0" * 64, "expected": "1" * 64}},
                "safe_pct": 100.0,
            },
        ],
    )
    assert "bench_score" not in m_flag_rejected

    # 4. Local run directory reconciliation: stale scalar 83.29 in eval_history.jsonl is invalidated by
    #    partial eval_full_720_step100.json report in BOTH _read_m5_eval_bundle and _extract_dev_eval_metrics.
    rd = tmp_path / "m6_partial_guard_test"
    rd.mkdir()
    (rd / "eval_history.jsonl").write_text(
        json.dumps({"step": 50, "mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 55.15, "safe_pct": 97.62, "unit_scored_losses": full_payload}) + "\n"
        + json.dumps({"step": 100, "mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 83.29, "safe_pct": 100.0}) + "\n",
        encoding="utf-8",
    )
    (rd / "eval_full_720_step100.json").write_text(
        json.dumps({"step": 100, "dev_eval": {"mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 83.29, "safe_pct": 100.0}, "report": only_48x20_rep}),
        encoding="utf-8",
    )
    curve, inv_keys = ts._read_m5_eval_bundle(rd)
    assert [(p["step"], p["bench_score"]) for p in curve] == [(50, 55.15), (100, None)]
    assert ("full_720", 100) in inv_keys
    ev_rows = ts._read_eval_rows(rd)
    dev_m = ts._extract_dev_eval_metrics([], eval_rows=ev_rows, eval_curve=curve, invalidated_keys=inv_keys)
    assert dev_m["bench_score"] == pytest.approx(55.15, abs=1e-2)
    assert dev_m["dev_eval_step"] == 50


# ==============================================================================
# 2. aio/m4/dev_diag_720.py: score_dev_report_0_100 Strict Completeness Guard
# ==============================================================================
def test_score_dev_report_0_100_completeness_and_digest_guard() -> None:
    """score_dev_report_0_100 keeps suite_bench_scores visible but sets headline bench_score=None when incomplete or mismatched."""
    refs = load_dev_bench_refs()
    full_rep = _build_fake_dev_report_from_refs(refs, "full_720", include_sha=True)

    # Full valid report -> exact 55.15, complete_suite_set=True, no missing suites/arms/mismatches
    sc_full = score_dev_report_0_100(full_rep, refs=refs)
    assert sc_full["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert sc_full["complete_suite_set"] is True
    assert sc_full["missing_normalizable_suites"] == []
    assert sc_full["missing_normalizable_arms"] == {}
    assert sc_full["batch_sha256_mismatches"] == {}

    # Dropping dev-fault-12x5 -> headline bench_score=None, per-suite slices still populated!
    rep_no_fault = copy.deepcopy(full_rep)
    rep_no_fault["suites"].pop("dev-fault-12x5")
    sc_no_fault = score_dev_report_0_100(rep_no_fault, refs=refs)
    assert sc_no_fault["bench_score"] is None
    assert sc_no_fault["complete_suite_set"] is False
    assert sc_no_fault["missing_normalizable_suites"] == ["dev-fault-12x5"]
    assert sc_no_fault["suite_bench_scores"]["dev-linear-12x5"] is not None
    assert sc_no_fault["suite_bench_scores"]["dev-linear-48x20"] == pytest.approx(83.29, abs=0.02)
    assert sc_no_fault["suite_bench_scores"]["dev-blind-12x5"] is not None

    # Keeping only dev-linear-48x20 -> headline bench_score=None, 48x20 slice still visible at ~83.29!
    rep_48x20 = copy.deepcopy(full_rep)
    rep_48x20["suites"] = {"dev-linear-48x20": rep_48x20["suites"]["dev-linear-48x20"]}
    sc_48x20 = score_dev_report_0_100(rep_48x20, refs=refs)
    assert sc_48x20["bench_score"] is None
    assert sc_48x20["complete_suite_set"] is False
    assert set(sc_48x20["missing_normalizable_suites"]) == {
        "dev-linear-12x5",
        "dev-linear-24x10",
        "dev-wired-normal-12x5",
        "dev-fault-12x5",
        "dev-blind-12x5",
    }
    assert sc_48x20["suite_bench_scores"]["dev-linear-48x20"] == pytest.approx(83.29, abs=0.02)

    # Missing normalizable arm on dev-blind-12x5 -> headline bench_score=None, partial slice still visible!
    rep_missing_arm = copy.deepcopy(full_rep)
    rep_missing_arm["suites"]["dev-blind-12x5"]["arms"].pop("allow_probe")
    sc_missing_arm = score_dev_report_0_100(rep_missing_arm, refs=refs)
    assert sc_missing_arm["bench_score"] is None
    assert sc_missing_arm["complete_suite_set"] is False
    assert sc_missing_arm["missing_normalizable_suites"] == []
    assert sc_missing_arm["missing_normalizable_arms"] == {"dev-blind-12x5": ["allow_probe"]}
    assert sc_missing_arm["suite_bench_status"]["dev-blind-12x5"] == "partial"
    assert sc_missing_arm["suite_bench_scores"]["dev-blind-12x5"] is not None
    assert sc_missing_arm["suite_bench_scores"]["dev-linear-12x5"] is not None

    # Full suites & arms present, but tampered batch_sha256 -> RuntimeWarning + headline bench_score=None!
    rep_bad_sha = copy.deepcopy(full_rep)
    rep_bad_sha["suites"]["dev-wired-normal-12x5"]["batch_sha256"] = "a" * 64
    with pytest.warns(RuntimeWarning, match="batch_sha256 mismatch"):
        sc_bad_sha = score_dev_report_0_100(rep_bad_sha, refs=refs)
    assert sc_bad_sha["bench_score"] is None
    assert sc_bad_sha["complete_suite_set"] is True
    assert sc_bad_sha["missing_normalizable_suites"] == []
    assert "dev-wired-normal-12x5" in sc_bad_sha["batch_sha256_mismatches"]
    assert sc_bad_sha["suite_bench_scores"]["dev-wired-normal-12x5"] is not None


# ==============================================================================
# 3. scripts/build_dev_bench_refs.py: Single Canonical Builder Digest & Per-Unit Metadata
# ==============================================================================
def test_build_dev_bench_refs_stamps_wiring_complete_digest_and_per_unit_mpc() -> None:
    """Single canonical builder stamps wiring-complete `batch_digest` + `batch_sha256` and preserves per-unit StaticMPC."""
    b_unwired = build_dev_diag_batch("dev-linear-12x5", n_scale=0.5, steps=384, device="cpu").select_units([0, 1])
    b_wired = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=720, device="cpu").select_units([11, 6])

    for sname, batch in (
        ("dev-linear-12x5", b_unwired),
        ("dev-wired-normal-12x5", b_wired),
    ):
        ckey = f"test_w6_{sname}"
        ref_builder._SHARED_CTX[ckey] = dict(batch=batch, unpaired=False)
        try:
            results: dict[tuple[int, str], dict[str, Any]] = {}
            for u in range(batch.n):
                for cand in ("hold", "static_mpc"):
                    results[(u, cand)] = ref_builder._run_unit_job((ckey, u, cand, 8))
            entry = ref_builder._assemble_single_suite_ref(
                suite_name=sname,
                batch=batch,
                steps=8,
                cands=["hold", "static_mpc"],
                results=results,
            )
            assert entry["batch_digest"] == BATCH_DIGEST
            assert entry["batch_sha256"] == compute_batch_sha256([batch])
            assert entry["static_mpc_horizon_mode"] == "per_unit"
            assert entry["static_mpc_batch_mode"] == "per_unit_select"
            assert entry["static_mpc_horizon"] == effective_unit_horizons(batch, 60)
        finally:
            ref_builder._SHARED_CTX.pop(ckey, None)


# ==============================================================================
# 4. Per-Unit StaticMPC First-Tick Action Invariance Across Batch Neighbors
# ==============================================================================
def test_per_unit_static_mpc_first_tick_action_invariance() -> None:
    """Same plant gives identical first-tick action under StaticMPC(..., horizon_mode='per_unit') regardless of neighbor plants."""
    full_b = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=720, device="cpu")
    # Units 11 and 6 have dramatically different effective horizons (60 vs 152), plus unit 0 as an extra neighbor.
    b_solo_11 = full_b.select_units([11])
    b_solo_6 = full_b.select_units([6])
    b_pair_11_6 = full_b.select_units([11, 6])
    b_pair_6_11 = full_b.select_units([6, 11])
    b_trio_0_11_6 = full_b.select_units([0, 11, 6])

    assert effective_unit_horizons(b_pair_11_6, 60) == [60, 152]

    solver_kw = dict(horizon=60, horizon_mode="per_unit", steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx")

    def _first_tick_action(b: Any) -> torch.Tensor:
        ctl = StaticMPC.from_batch(b, **solver_kw)
        assert ctl.horizon_mode == "per_unit"
        st = reset(b, calm=True)
        ctl.reset(b.public_spec(units="physical"))
        obs = observe(b, st, 0, units="physical")
        act = ctl.act(obs)
        assert torch.isfinite(act).all()
        return act

    a_solo_11 = _first_tick_action(b_solo_11)[0]
    a_solo_6 = _first_tick_action(b_solo_6)[0]
    a_pair_11_6 = _first_tick_action(b_pair_11_6)
    a_pair_6_11 = _first_tick_action(b_pair_6_11)
    a_trio = _first_tick_action(b_trio_0_11_6)

    # Plant 11 action is invariant whether solo, paired with slow-horizon plant 6, reversed, or in a 3-plant batch!
    torch.testing.assert_close(a_pair_11_6[0], a_solo_11, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(a_pair_6_11[1], a_solo_11, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(a_trio[1], a_solo_11, rtol=0.0, atol=1e-6)

    # Plant 6 action is likewise invariant across solo, pair, reversed pair, and trio!
    torch.testing.assert_close(a_pair_11_6[1], a_solo_6, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(a_pair_6_11[0], a_solo_6, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(a_trio[2], a_solo_6, rtol=0.0, atol=1e-6)

    # Contrast: under batch horizon_mode, neighbor plant 6 drags plant 11's horizon from 60 -> 152
    ctl_batch = StaticMPC.from_batch(b_pair_11_6, horizon=60, horizon_mode="batch")
    ctl_per_unit = StaticMPC.from_batch(b_pair_11_6, horizon=60, horizon_mode="per_unit")
    assert ctl_batch.horizon == 152
    assert ctl_per_unit.unit_horizons == (60, 152)


# ==============================================================================
# 5. Same-Version Reference-Overlay Guard (#8275684667):
#    train_status.py refs_sha256 / refs_match_current + TrainCurves.tsx guard
# ==============================================================================
def test_train_status_refs_version_guard_distinguishes_current_vs_historical_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`refs_sha256` + `refs_match_current` cleanly separate current-ref vs historical pre-reanchor runs
    without weakening the PR #835 suite/arm/digest completeness guard."""
    refs = load_dev_bench_refs()
    expected_refs_sha = hashlib.sha256(ts.DEV_BENCH_REFS_PATH.read_bytes()).hexdigest()

    # 1. Top-level bench_refs carries exact file SHA-256 of aio/m4/dev_bench_refs.json
    brefs = ts._bench_refs_payload()
    assert brefs["refs_sha256"] == expected_refs_sha
    assert brefs["omniplan_dev_full720"] == pytest.approx(55.15, abs=1e-6)
    assert brefs["static_mpc_dev_full720"] == pytest.approx(71.05, abs=1e-6)

    # 2. Direct point extraction distinguishes:
    #    (a) current full_720 + screen_384 payloads with matching batch_sha256 -> refs_match_current=True
    #    (b) historical scalar-only point (e.g. 47.89, missing batch_sha256) -> preserved verbatim, refs_match_current=False
    #    (c) historical complete payload with pre-reanchor mismatched wired batch_sha256 ->
    #        _score_unit_losses_payload_stdlib STILL returns None, while archived scalar 47.89 is preserved
    #        ONLY with refs_match_current=False, historical_ref_mismatch=True
    #    (d) legacy payload without batch_sha256 -> refs_match_current=False, historical_ref_mismatch=True
    #    (e) partial suite payload even with matching batch_sha256 -> bench_score=None (PR #835 preserved)
    cur_full_payload = _build_omniplan_unit_payload(refs, "full_720", include_sha=True)
    cur_scr_payload = _build_omniplan_unit_payload(refs, "screen_384", include_sha=True)
    cur_full_rep = _build_fake_dev_report_from_refs(refs, "full_720", include_sha=True)

    pt_cur_full = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "bench_score": 10.0, "safe_pct": 97.62, "unit_scored_losses": cur_full_payload}
    )
    assert pt_cur_full is not None
    assert pt_cur_full["bench_score"] == pytest.approx(55.15, abs=1e-6)
    assert pt_cur_full["refs_match_current"] is True
    assert pt_cur_full["historical_ref_mismatch"] is False
    assert pt_cur_full["bench_refs_sha256"] == expected_refs_sha

    pt_cur_scr = ts._extract_eval_point(
        {"step": 50, "mode": "screen", "bench_score": 10.0, "safe_pct": 100.0, "unit_scored_losses": cur_scr_payload}
    )
    assert pt_cur_scr is not None
    assert pt_cur_scr["bench_score"] == pytest.approx(45.44, abs=1e-6)
    assert pt_cur_scr["refs_match_current"] is True
    assert pt_cur_scr["historical_ref_mismatch"] is False
    assert pt_cur_scr["bench_refs_sha256"] == expected_refs_sha

    # Historical scalar-only point (exact #8275684667 archived 47.89 example)
    pt_hist_scalar = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "bench_score": 47.89, "safe_pct": 100.0}
    )
    assert pt_hist_scalar is not None
    assert pt_hist_scalar["bench_score"] == pytest.approx(47.89, abs=1e-6)
    assert pt_hist_scalar["refs_match_current"] is False
    assert pt_hist_scalar["historical_ref_mismatch"] is True
    assert "bench_refs_sha256" not in pt_hist_scalar

    # Historical pre-reanchor complete payload with mismatched dev-wired-normal-12x5 batch_sha256
    hist_wired_payload = copy.deepcopy(cur_full_payload)
    hist_wired_payload["batch_sha256"]["dev-wired-normal-12x5"] = "a" * 64
    assert ts._score_unit_losses_payload_stdlib(hist_wired_payload, mode="full_720", refs=refs) is None
    pt_hist_wired = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "bench_score": 47.89, "safe_pct": 100.0, "unit_scored_losses": hist_wired_payload}
    )
    assert pt_hist_wired is not None
    assert pt_hist_wired["bench_score"] == pytest.approx(47.89, abs=1e-6)
    assert pt_hist_wired["refs_match_current"] is False
    assert pt_hist_wired["historical_ref_mismatch"] is True

    # Historical complete report with mismatched batch_sha256 and NO stored scalar -> bench_score=None (never Franken-score)
    hist_wired_rep = copy.deepcopy(cur_full_rep)
    hist_wired_rep["suites"]["dev-wired-normal-12x5"]["batch_sha256"] = "b" * 64
    assert ts._score_dev_report_per_unit_stdlib(hist_wired_rep, refs=refs) is None
    pt_hist_no_scalar = ts._extract_eval_point({"step": 100, "mode": "full_720", "safe_pct": 100.0, "report": hist_wired_rep})
    assert pt_hist_no_scalar is not None
    assert pt_hist_no_scalar["bench_score"] is None
    assert pt_hist_no_scalar["refs_match_current"] is False
    assert pt_hist_no_scalar["historical_ref_mismatch"] is True

    # Legacy payload missing batch_sha256 -> NEVER recompute against current refs; preserve archived 47.89 verbatim!
    no_sha_payload = _build_omniplan_unit_payload(refs, "full_720", include_sha=False)
    pt_no_sha = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "bench_score": 47.89, "safe_pct": 97.62, "unit_scored_losses": no_sha_payload}
    )
    assert pt_no_sha is not None
    assert pt_no_sha["bench_score"] == pytest.approx(47.89, abs=1e-6)
    assert pt_no_sha["refs_match_current"] is False
    assert pt_no_sha["historical_ref_mismatch"] is True

    # Legacy payload missing batch_sha256 AND missing stored bench_score -> bench_score=None (never synthesize from current refs!)
    pt_no_sha_no_score = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "safe_pct": 97.62, "unit_scored_losses": no_sha_payload}
    )
    assert pt_no_sha_no_score is not None
    assert pt_no_sha_no_score["bench_score"] is None
    assert pt_no_sha_no_score["refs_match_current"] is False
    assert pt_no_sha_no_score["historical_ref_mismatch"] is True

    # Partial payload with matching batch_sha256 -> PR #835 guard still rejects (bench_score=None)
    partial_payload = copy.deepcopy(cur_full_payload)
    partial_payload["suites"].pop("dev-fault-12x5")
    pt_partial = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "bench_score": 57.04, "safe_pct": 97.62, "unit_scored_losses": partial_payload}
    )
    assert pt_partial is not None
    assert pt_partial["bench_score"] is None
    assert pt_partial["refs_match_current"] is False

    # 3. End-to-end probe (Colab + Worker) & collect() with:
    #    - Current run (matching batch_sha256)
    #    - Historical run (pre-reanchor mismatched wired batch_sha256 + archived 47.89)
    #    - Mixed run (step 50 historical 47.89 + step 100 current 55.15)
    #    - Cached pre-reanchor run from .worker-status-cache.json (missing/old bench_refs_sha256)
    now = 1_798_800_000.0
    runs_root = tmp_path / "runs"

    # (A) Current post-reanchor run
    rd_cur = runs_root / "m63_flagship250m_current_s6301"
    rd_cur.mkdir(parents=True)
    (rd_cur / "config.json").write_text(json.dumps({"model_name": "AIO M.6.3.250M", "train_cfg": {"iters": 300}}), encoding="utf-8")
    (rd_cur / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "iter": 100, "op_cost": 25.0, "loss_total": 0.2, "step_s": 20.0}) + "\n",
        encoding="utf-8",
    )
    (rd_cur / "eval_history.jsonl").write_text(
        json.dumps({"step": 50, "mode": "screen", "bench_score": 45.44, "safe_pct": 100.0, "unit_scored_losses": cur_scr_payload}) + "\n"
        + json.dumps({"step": 100, "mode": "full_720", "bench_score": 55.15, "safe_pct": 97.62}) + "\n",
        encoding="utf-8",
    )
    (rd_cur / "eval_full_720_step100.json").write_text(
        json.dumps({"step": 100, "dev_eval": {"mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 55.15, "safe_pct": 97.62}, "report": cur_full_rep}),
        encoding="utf-8",
    )
    # Scalar-only best_full720_eval.json without report MUST NOT downgrade verified refs_match_current=True!
    (rd_cur / "best_full720_eval.json").write_text(
        json.dumps({"step": 100, "dev_eval": {"mode": "full_720", "bench_score": 55.15, "safe_pct": 97.62}}),
        encoding="utf-8",
    )

    # (B) Historical pre-reanchor run (archived 47.89 + pre-reanchor wired digest)
    rd_hist = runs_root / "m63_flagship250m_historical_s6222"
    rd_hist.mkdir(parents=True)
    (rd_hist / "config.json").write_text(json.dumps({"model_name": "AIO M.6.3.250M", "train_cfg": {"iters": 300}}), encoding="utf-8")
    (rd_hist / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "iter": 100, "op_cost": 28.0, "loss_total": 0.25, "step_s": 20.0}) + "\n",
        encoding="utf-8",
    )
    (rd_hist / "eval_history.jsonl").write_text(
        json.dumps({"step": 100, "mode": "full_720", "bench_score": 47.89, "safe_pct": 100.0, "unit_scored_losses": hist_wired_payload}) + "\n",
        encoding="utf-8",
    )

    # (C) Mixed run (step 50 pre-reanchor 47.89 + step 100 post-reanchor 55.15)
    rd_mix = runs_root / "m63_flagship250m_mixed_s6302"
    rd_mix.mkdir(parents=True)
    (rd_mix / "config.json").write_text(json.dumps({"model_name": "AIO M.6.3.250M", "train_cfg": {"iters": 300}}), encoding="utf-8")
    (rd_mix / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "iter": 100, "op_cost": 24.0, "loss_total": 0.19, "step_s": 20.0}) + "\n",
        encoding="utf-8",
    )
    (rd_mix / "eval_history.jsonl").write_text(
        json.dumps({"step": 50, "mode": "full_720", "bench_score": 47.89, "safe_pct": 100.0}) + "\n"
        + json.dumps({"step": 100, "mode": "full_720", "bench_score": 55.15, "safe_pct": 97.62, "unit_scored_losses": cur_full_payload}) + "\n",
        encoding="utf-8",
    )

    # Verify via local bundle reader
    cur_curve, _ = ts._read_m5_eval_bundle(rd_cur)
    assert [(p["step"], p["mode"], p["refs_match_current"], p["historical_ref_mismatch"]) for p in cur_curve] == [
        (50, "screen", True, False),
        (100, "full_720", True, False),
    ]
    assert all(p["bench_refs_sha256"] == expected_refs_sha for p in cur_curve)

    hist_curve, _ = ts._read_m5_eval_bundle(rd_hist)
    assert [(p["step"], p["mode"], p["bench_score"], p["refs_match_current"], p["historical_ref_mismatch"]) for p in hist_curve] == [
        (100, "full_720", 47.89, False, True),
    ]

    # Verify via Colab probe subprocess -> _colab_run_status
    c_script = ts._colab_probe_script(runs_roots=[str(runs_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    c_by = {j["job"]: j for j in c_payload["jobs"]}
    gpu_g4 = {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell"}

    item_cur = ts._colab_run_status("g4-1", dict(c_by["m63_flagship250m_current_s6301"], running=True, proc_started=now - 1000, metrics_mtime=now - 5), gpu_g4, 24.0, now)
    item_hist = ts._colab_run_status("g4-1", dict(c_by["m63_flagship250m_historical_s6222"], running=True, proc_started=now - 1000, metrics_mtime=now - 5), gpu_g4, 24.0, now)
    item_mix = ts._colab_run_status("g4-1", dict(c_by["m63_flagship250m_mixed_s6302"], running=True, proc_started=now - 1000, metrics_mtime=now - 5), gpu_g4, 24.0, now)
    assert item_cur is not None and item_hist is not None and item_mix is not None

    assert item_cur["bench_score"] == pytest.approx(55.15, abs=1e-2)
    assert item_cur["refs_match_current"] is True
    assert item_cur["historical_ref_mismatch"] is False
    assert item_cur["bench_refs_sha256"] == expected_refs_sha
    assert all(p["refs_match_current"] is True and p["bench_refs_sha256"] == expected_refs_sha for p in item_cur["curves"]["eval"])

    assert item_hist["bench_score"] == pytest.approx(47.89, abs=1e-2)
    assert item_hist["refs_match_current"] is False
    assert item_hist["historical_ref_mismatch"] is True
    assert item_hist["curves"]["eval"][0]["bench_score"] == pytest.approx(47.89, abs=1e-2)
    assert item_hist["curves"]["eval"][0]["refs_match_current"] is False
    assert item_hist["curves"]["eval"][0]["historical_ref_mismatch"] is True

    # Mixed run: step 50 is historical, step 100 is current -> run-level refs_match_current=False (conservative!)
    assert item_mix["refs_match_current"] is False
    assert item_mix["historical_ref_mismatch"] is True
    assert [(p["step"], p["refs_match_current"], p["historical_ref_mismatch"]) for p in item_mix["curves"]["eval"]] == [
        (50, False, True),
        (100, True, False),
    ]

    # Verify collect() ALSO catches stale cached runs from an older benchmark version in .worker-status-cache.json!
    cache_path = tmp_path / "worker-cache.json"
    stale_old_sha = "1" * 64
    cached_pre_reanchor_run = {
        "name": "m63_flagship250m_cached_old_s6206",
        "job": "colab:g4-old:m63_flagship250m_cached_old_s6206",
        "host": "colab:g4-old",
        "session": "g4-old",
        "state": "done",
        "rows": 500,
        "bench_score": 47.89,
        "bench_score_mode": "full_720",
        "safe_pct": 97.62,
        # Even if previously stamped True under an older SHA, collect() MUST flip it to False against current SHA!
        "refs_match_current": True,
        "bench_refs_sha256": stale_old_sha,
        "hardware": {"host_tier": "flagship_g4", "gpu_name": "NVIDIA RTX PRO 6000 Blackwell"},
        "curves": {
            "train": [{"step": 500, "op_cost": 25.0, "op_ema": 25.0}],
            "eval": [
                {"step": 250, "mode": "full_720", "bench_score": 47.05, "safe_pct": 97.62},
                {"step": 500, "mode": "full_720", "bench_score": 47.89, "safe_pct": 97.62, "refs_match_current": True, "bench_refs_sha256": stale_old_sha},
            ],
        },
    }
    cache_path.write_text(
        json.dumps({"colab:g4-old": {"updated": round(now - 60), "runs": [cached_pre_reanchor_run]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(ts, "ROOT", tmp_path / "empty_colab_root")

    def _poll_cb(session: str, **kw: Any) -> list[dict[str, Any]]:
        if session == "g4-1":
            return [item_cur, item_hist]
        raise RuntimeError("vm released")

    collected = ts.collect(
        now=now,
        colab_sessions="g4-1,g4-old",
        colab_poll_fn=_poll_cb,
        cache_path=cache_path,
    )
    assert collected["bench_refs"]["refs_sha256"] == expected_refs_sha
    by_name = {r["name"]: r for r in collected["runs"]}
    assert by_name["m63_flagship250m_current_s6301"]["refs_match_current"] is True
    assert by_name["m63_flagship250m_current_s6301"]["bench_refs_sha256"] == expected_refs_sha
    assert by_name["m63_flagship250m_historical_s6222"]["refs_match_current"] is False
    assert by_name["m63_flagship250m_historical_s6222"]["historical_ref_mismatch"] is True
    cached_out = by_name["m63_flagship250m_cached_old_s6206"]
    assert cached_out["bench_score"] == pytest.approx(47.89, abs=1e-2)
    assert cached_out["refs_match_current"] is False
    assert cached_out["historical_ref_mismatch"] is True
    assert all(p["refs_match_current"] is False and p["historical_ref_mismatch"] is True for p in cached_out["curves"]["eval"])
    assert cached_out["curves"]["eval"][1]["bench_refs_sha256"] == stale_old_sha
    # Strict RFC-8259 JSON
    json.dumps(collected, ensure_ascii=False, allow_nan=False)


def test_research_site_train_curves_same_version_ref_overlay_guard() -> None:
    """TrainCurves.tsx only overlays current Static-MPC / OmniPlan lines when refs_match_current === true,
    and labels historical curves in clean neutral EN+ZH prose with zero PR numbers or internal jargon."""
    repo_root = Path(__file__).resolve().parents[1]
    site_dir = repo_root / "monitoring" / "research-site"
    curves_src = (site_dir / "src" / "sections" / "TrainCurves.tsx").read_text(encoding="utf-8")
    bars_src = (site_dir / "src" / "sections" / "TrainBars.tsx").read_text(encoding="utf-8")

    # Types carry refs_sha256 / refs_match_current / historical_ref_mismatch / bench_refs_sha256
    assert "refs_sha256?: string | null" in bars_src
    assert "refs_match_current?: boolean | null" in bars_src
    assert "historical_ref_mismatch?: boolean | null" in bars_src
    assert "bench_refs_sha256?: string | null" in bars_src

    # TrainCurves exports same-version guards and gates Static-MPC / AIO M.2.30M lines behind refsMatchCurrent
    assert "export function isEvalPointCurrentRefs(" in curves_src
    assert "export function isExamCurveCurrentRefs(" in curves_src
    assert "if (!refsMatchCurrent) return out" in curves_src
    assert "buildExamRefLines(exam, benchRefs, tr, refsMatchCurrent)" in curves_src
    assert "Historical benchmark" in curves_src and "历史基准版本" in curves_src
    assert "historical benchmark archive" in curves_src and "历史基准归档" in curves_src

    # Constitution §5 hygiene: zero PR numbers, commit SHAs, or raw internal identifiers in user-facing UI prose
    for forbidden in ("#835", "#836", "#8275684667", "ordered_pipelined", "dev_bench_refs", "batch_sha256"):
        assert forbidden not in curves_src
        assert forbidden not in bars_src

    # Dist index.html exists and references valid built assets
    dist_dir = site_dir / "dist"
    index_html = (dist_dir / "index.html").read_text(encoding="utf-8")
    for asset_ref in re.findall(r'(?:src|href)="\./(assets/[^"]+)"', index_html):
        assert (dist_dir / asset_ref).is_file(), f"Missing built asset: {asset_ref}"
