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
import json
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
    BATCH_DIGEST_V2,
    BATCH_DIGEST_V3,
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
    assert expected_full == pytest.approx(53.01, abs=1e-6)

    # Full payload (with matching batch_sha256) scores exact 53.01
    assert ts._score_unit_losses_payload_stdlib(full_payload, mode="full_720", refs=refs) == pytest.approx(53.01, abs=1e-6)

    # Dropping raw-only dev-mech-train6 on full_720 still contains every expected normalizable suite -> exact 53.01
    norm_only_payload = copy.deepcopy(full_payload)
    norm_only_payload["suites"].pop("dev-mech-train6")
    norm_only_payload["batch_sha256"].pop("dev-mech-train6")
    assert ts._score_unit_losses_payload_stdlib(norm_only_payload, mode="full_720", refs=refs) == pytest.approx(53.01, abs=1e-6)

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
    assert ts._score_dev_report_per_unit_stdlib(full_rep, refs=refs) == pytest.approx(53.01, abs=1e-6)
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
    assert m_preserve_prev["bench_score"] == pytest.approx(53.01, abs=1e-2)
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
        json.dumps({"step": 50, "mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": full_payload}) + "\n"
        + json.dumps({"step": 100, "mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 83.29, "safe_pct": 100.0}) + "\n",
        encoding="utf-8",
    )
    (rd / "eval_full_720_step100.json").write_text(
        json.dumps({"step": 100, "dev_eval": {"mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 83.29, "safe_pct": 100.0}, "report": only_48x20_rep}),
        encoding="utf-8",
    )
    curve, inv_keys = ts._read_m5_eval_bundle(rd)
    assert [(p["step"], p["bench_score"]) for p in curve] == [(50, 53.01), (100, None)]
    assert ("full_720", 100) in inv_keys
    ev_rows = ts._read_eval_rows(rd)
    dev_m = ts._extract_dev_eval_metrics([], eval_rows=ev_rows, eval_curve=curve, invalidated_keys=inv_keys)
    assert dev_m["bench_score"] == pytest.approx(53.01, abs=1e-2)
    assert dev_m["dev_eval_step"] == 50


# ==============================================================================
# 2. aio/m4/dev_diag_720.py: score_dev_report_0_100 Strict Completeness Guard
# ==============================================================================
def test_score_dev_report_0_100_completeness_and_digest_guard() -> None:
    """score_dev_report_0_100 keeps suite_bench_scores visible but sets headline bench_score=None when incomplete or mismatched."""
    refs = load_dev_bench_refs()
    full_rep = _build_fake_dev_report_from_refs(refs, "full_720", include_sha=True)

    # Full valid report -> exact 53.01, complete_suite_set=True, no missing suites/arms/mismatches
    sc_full = score_dev_report_0_100(full_rep, refs=refs)
    assert sc_full["bench_score"] == pytest.approx(53.01, abs=0.01)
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

    for sname, batch, exp_digest in (
        ("dev-linear-12x5", b_unwired, BATCH_DIGEST_V2),
        ("dev-wired-normal-12x5", b_wired, BATCH_DIGEST_V3),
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
            assert entry["batch_digest"] == exp_digest
            assert entry["batch_sha256"] == compute_batch_sha256([batch], version="auto")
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
