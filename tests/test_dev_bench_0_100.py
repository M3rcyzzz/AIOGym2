"""Tests for the unified 0-100 Hflash Bench scoring ruler on Pure-DEV suites and live telemetry."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import aio.m4.dev_diag_720 as dev_diag_720
from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEFAULT_SUITE_ORDER,
    DEV_BENCH_SCORE_MAX,
    DEV_BENCH_SCORE_MIN,
    HFLASH_EVAL_MECH_PLANTS,
    _score_per_unit_exact,
    build_dev_diag_batch,
    format_summary_table,
    get_dev_bench_refs_summary,
    load_dev_bench_refs,
    score_dev_report_0_100,
)
from hflash.bench.scale import FrozenScale, dumps_strict, per_unit_recovery, smooth_negative_floor
from hflash.bench.suites import SUITES as HFLASH_BENCH_SUITES
from hflash.control.oracle import compute_batch_sha256
from monitoring import train_status as ts


def _make_fake_dev_report_from_refs(
    mode_ref: dict[str, Any],
    *,
    steps: int,
    n_scale: float,
    loss_key: str,
    safe_key: str,
) -> dict[str, Any]:
    """Build a minimal `dev_diag_720`-schema report populated with per-unit losses from `mode_ref`."""
    flbl = f"0-{steps}"
    suites_out: dict[str, Any] = {}
    for sname, sref in mode_ref["suites"].items():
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
            suites_out[sname] = {
                "kind": "blind_counterfactual",
                "n_units": int(sref["n_units"]),
                "steps": steps,
                "probe_steps": 16,
                "prehistory_steps": 32,
                "arms": arms_out,
                "equal_budget_check": {
                    "arms": {
                        aname: {
                            "full_horizon_mean_loss": float(sref["arms"][aname][loss_key.replace("_losses", "_mean_loss")]),
                            "full_horizon_cumulative_cost": float(sref["arms"][aname][loss_key.replace("_losses", "_mean_loss")]) * steps,
                            "safe_pct": float(sref["arms"][aname][safe_key]),
                            "cmd_tv": 0.0,
                            "actuator_tv": 0.0,
                            "probe_window_mean_loss": 0.0,
                            "post_probe_mean_loss": 0.0,
                            "prehistory_cmd_tv": 0.0,
                        }
                        for aname in BLIND_PRIMARY_ARMS
                    },
                    "diagnostics": {
                        "history_usage_loss_delta": 0.0,
                        "probe_information_value_loss_delta": 0.0,
                        "symmetry_break_loss_delta": 0.0,
                        "probe_window_loss_overhead": 0.0,
                        "probe_window_cmd_tv_overhead": 0.0,
                        "probe_window_actuator_tv_overhead": 0.0,
                    },
                },
            }
        else:
            ul = sref[loss_key]
            fl = sref[loss_key.replace("_losses", "_full_losses")]
            suites_out[sname] = {
                "kind": "linear_mixed",
                "n_units": len(ul),
                "steps": steps,
                "window_labels": [flbl],
                "full_window_label": flbl,
                "worst_window": flbl,
                "wired": False,
                "windows": {
                    flbl: {
                        "slot": "full",
                        "mean_loss": float(np.mean(fl)),
                        "mean_scored_loss": float(np.mean(ul)),
                        "safe_pct": float(sref[safe_key]),
                        "cmd_tv": 0.0,
                        "actuator_tv": 0.0,
                    }
                },
                "units": [
                    {"unit_idx": i, "windows": {flbl: {"slot": "full", "scored_loss": float(ul[i]), "loss": float(fl[i])}}}
                    for i in range(len(ul))
                ],
            }
        if isinstance(sref.get("batch_sha256"), str) and sref["batch_sha256"]:
            suites_out[sname]["batch_sha256"] = str(sref["batch_sha256"])
    return {
        "schema": "aio-dev-720-diag/1.0",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": {"name": loss_key},
        "config": {"suites": list(DEFAULT_SUITE_ORDER), "steps": steps, "n_scale": n_scale, "units": "physical", "calm": False},
        "anti_overfit_audit": {"seed_range": [920720101, 920720704]},
        "suites": suites_out,
    }


def test_dev_bench_refs_strict_json_disjointness_and_batch_identity() -> None:
    refs = load_dev_bench_refs()
    # Strict RFC-8259 JSON round-trip (zero NaN/Infinity)
    encoded = dumps_strict(refs, indent=0)
    assert "NaN" not in encoded and "Infinity" not in encoded

    assert refs["pure_dev_only"] is True
    assert refs["frozen_eval_touched"] is False
    assert refs["units"] == "physical"
    assert refs["calm"] is False

    # Zero overlap with frozen H5 Bench seeds or 20 frozen eval mechanistic plants
    audit = refs["anti_overfit_audit"]
    assert audit["disjoint_from_frozen_h5_suites"] is True
    assert audit["disjoint_from_frozen_eval_mech_20"] is True
    s_lo, s_hi = audit["seed_range"]
    frozen_seeds = {int(s.seed) for s in HFLASH_BENCH_SUITES.values()}
    assert all(not (s_lo <= fs <= s_hi) for fs in frozen_seeds)
    assert set(audit["dev_mech_train6_plants"]).isdisjoint(HFLASH_EVAL_MECH_PLANTS)

    for mode_key, (steps, n_scale) in (("screen_384", (384, 0.5)), ("full_720", (720, 1.0))):
        mref = refs["modes"][mode_key]
        assert mref["steps"] == steps
        assert math.isclose(float(mref["n_scale"]), n_scale, abs_tol=1e-9)
        assert set(mref["suites"].keys()) == set(DEFAULT_SUITE_ORDER)

        # Verify batch_sha256 parity and official Hold-trip RAW_ONLY rules
        for sname in DEFAULT_SUITE_ORDER:
            sref = mref["suites"][sname]
            if sname != "dev-mech-train6":
                b = build_dev_diag_batch(sname, n_scale=n_scale, steps=steps, device="cpu")
                assert sref["batch_sha256"] == compute_batch_sha256([b])
            if "arms" not in sref:
                has_hold_issue = any(sref["hold_failed"]) or any(sref["hold_tripped"])
                if has_hold_issue:
                    assert sref["normalizable"] is False
                    assert sref["status"] == "raw_only"
                    assert sref["scores"]["hold"] is None
                else:
                    assert sref["normalizable"] is True
                    assert sref["status"] == "scored"
                    assert sref["scores"]["hold"] == 0.0

    # Specifically verify full_720 dev-mech-train6 Hold trip is handled identically to official mech-heldout (RAW_ONLY)
    mech720 = refs["modes"]["full_720"]["suites"]["dev-mech-train6"]
    assert mech720["hold_tripped_units"] == [0]
    assert mech720["normalizable"] is False
    assert mech720["status"] == "raw_only"
    assert "dev-mech-train6" in refs["modes"]["full_720"]["raw_only_suites"]
    assert "dev-mech-train6" not in refs["modes"]["full_720"]["scored_suites"]


def test_exact_parity_with_hflash_bench_scoring_and_clamping() -> None:
    refs = load_dev_bench_refs()
    for mode_key, (steps, n_scale) in (("screen_384", (384, 0.5)), ("full_720", (720, 1.0))):
        mref = refs["modes"][mode_key]

        # 1) Hold -> exact 0.0 across every normalizable suite
        hold_rep = _make_fake_dev_report_from_refs(
            mref, steps=steps, n_scale=n_scale, loss_key="hold_losses", safe_key="hold_safe_pct"
        )
        hold_sc = score_dev_report_0_100(hold_rep, refs=refs)
        assert hold_sc["bench_score"] == pytest.approx(0.0, abs=1e-6)
        for sname in mref["scored_suites"]:
            assert hold_sc["suite_bench_scores"][sname] == pytest.approx(0.0, abs=1e-6)
        for sname in mref["raw_only_suites"]:
            assert hold_sc["suite_bench_scores"][sname] is None
            assert hold_sc["suite_bench_status"][sname] == "raw_only"

        # 2) Causal Oracle -> exact FrozenScale parity on every scored suite
        oracle_rep = _make_fake_dev_report_from_refs(
            mref, steps=steps, n_scale=n_scale, loss_key="oracle_losses", safe_key="oracle_safe_pct"
        )
        oracle_sc = score_dev_report_0_100(oracle_rep, refs=refs)
        for sname in mref["scored_suites"]:
            sref = mref["suites"][sname]
            if "arms" not in sref:
                fs = FrozenScale.from_anchors(sref["hold_losses"], sref["oracle_losses"], suite=sname, strict_anchors=False)
                expected = fs.scorecard(sref["oracle_losses"], safe_pct=100.0, in_spec_pct=None, n_bootstrap=10)["aiogym_score"]
                assert oracle_sc["suite_bench_scores"][sname] == pytest.approx(expected, abs=1e-3)
        assert oracle_sc["bench_score"] == pytest.approx(mref["summary"]["oracle_eval_score"], abs=0.05)

        # 3) Static-model MPC & OmniPlan exact FrozenScale parity + clean positive scores above Hold
        static_rep = _make_fake_dev_report_from_refs(
            mref, steps=steps, n_scale=n_scale, loss_key="static_mpc_losses", safe_key="static_mpc_safe_pct"
        )
        static_sc = score_dev_report_0_100(static_rep, refs=refs)
        assert static_sc["bench_score"] == pytest.approx(mref["summary"]["static_mpc_score"], abs=0.05)
        assert 0.0 < static_sc["bench_score"] < 100.0

        omni_rep = _make_fake_dev_report_from_refs(
            mref, steps=steps, n_scale=n_scale, loss_key="omniplan_losses", safe_key="omniplan_safe_pct"
        )
        omni_sc = score_dev_report_0_100(omni_rep, refs=refs)
        assert omni_sc["bench_score"] == pytest.approx(mref["summary"]["omniplan_score"], abs=0.05)
        assert 0.0 < omni_sc["bench_score"] < 100.0

    # 4) Catastrophic worse-than-Hold clamping matches hflash.bench.scale.smooth_negative_floor identically
    #    and preserves meaningful negative scores down to -100 without clamping to 0.
    lin_ref = refs["modes"]["full_720"]["suites"]["dev-linear-12x5"]
    huge_losses = [500.0] * len(lin_ref["hold_losses"])
    fs_lin = FrozenScale.from_anchors(lin_ref["hold_losses"], lin_ref["oracle_losses"], suite="dev-linear-12x5")
    expected_cat = fs_lin.scorecard(huge_losses, safe_pct=0.0, in_spec_pct=None, n_bootstrap=10)["aiogym_score"]
    cat_rep = _make_fake_dev_report_from_refs(
        refs["modes"]["full_720"], steps=720, n_scale=1.0, loss_key="hold_losses", safe_key="hold_safe_pct"
    )
    for u in cat_rep["suites"]["dev-linear-12x5"]["units"]:
        u["windows"]["0-720"]["scored_loss"] = 500.0
    cat_sc = score_dev_report_0_100(cat_rep, refs=refs)
    assert cat_sc["suite_bench_scores"]["dev-linear-12x5"] == pytest.approx(expected_cat, abs=1e-3)
    assert -100.0 <= cat_sc["suite_bench_scores"]["dev-linear-12x5"] < 0.0
    assert -100.0 <= cat_sc["bench_score"] < 0.0

    # Stdlib per-unit scorer and compact unit_scored_losses path preserve negative scores accurately
    stdlib_cat = ts._score_dev_report_per_unit_stdlib(cat_rep, refs=refs)
    assert stdlib_cat == pytest.approx(round(cat_sc["bench_score"], 2), abs=0.01)
    assert -100.0 <= stdlib_cat < 0.0
    usl_cat = ts._extract_unit_losses_payload(cat_rep)
    assert usl_cat is not None
    pt_cat = ts._extract_eval_point({"step": 100, "mode": "full_720", "unit_scored_losses": usl_cat, "safe_pct": 83.33})
    assert pt_cat is not None
    assert pt_cat["bench_score"] == pytest.approx(stdlib_cat, abs=0.01)
    assert pt_cat["bench_score"] < 0.0
    assert "unit_scored_losses" not in pt_cat


def test_issue_603_no_suite_mean_backfill_and_exact_per_unit_recovery(tmp_path: Path) -> None:
    """Issue #603 regression: suite-mean backfill is completely removed; only exact per-unit reports score."""
    # Suite-mean approximate scorers must not exist anywhere in production modules
    assert not hasattr(dev_diag_720, "score_suite_losses_0_100")
    assert "score_suite_losses_0_100" not in dev_diag_720.__all__
    assert not hasattr(ts, "_retro_bench_score_from_suite_losses")

    refs = ts._load_dev_bench_refs()
    assert refs is not None

    # 1) Exact Issue #603 repro: suite_losses for omniplan & static_mpc in BOTH screen_384 & full_720
    #    MUST yield bench_score=None (NEVER 77.23 / 80.03 / 66.05 / 51.19!) while preserving raw mean_loss / safe_pct.
    expected_exact = {
        ("screen_384", "omniplan"): 45.44,
        ("screen_384", "static_mpc"): 76.82,
        ("full_720", "omniplan"): 55.15,
        ("full_720", "static_mpc"): 71.05,
    }
    assert refs["modes"]["full_720"]["suites"]["dev-wired-normal-12x5"]["scores"]["omniplan"] == pytest.approx(
        36.5337, abs=1e-4
    )
    assert refs["modes"]["full_720"]["summary"]["oracle_eval_score"] == pytest.approx(96.00, abs=1e-2)
    assert refs["modes"]["screen_384"]["summary"]["oracle_eval_score"] == pytest.approx(90.91, abs=1e-2)
    for mode, ref in refs["modes"].items():
        steps = int(ref["steps"])
        n_scale = float(ref["n_scale"])
        for model in ("omniplan", "static_mpc"):
            losses = {k: round(s[model + "_mean_loss"], 4) for k, s in ref["suites"].items()}
            safes = {k: round(s[model + "_safe_pct"], 2) for k, s in ref["suites"].items()}

            # (a) Suite-mean-only record (exact Issue #603 snippet) -> bench_score MUST be None!
            pt_suite_only = ts._extract_eval_point(
                dict(step=1, mode=mode, steps=steps, n_scale=n_scale, suite_losses=losses, suite_safe_pct=safes)
            )
            assert pt_suite_only is not None
            assert pt_suite_only["bench_score"] is None
            assert pt_suite_only["mode"] == ("full_720" if mode == "full_720" else "screen")
            assert pt_suite_only["mean_loss"] == pytest.approx(sum(losses.values()) / len(losses), abs=1e-2)
            assert pt_suite_only["safe_pct"] == pytest.approx(sum(safes.values()) / len(safes), abs=1e-2)
            assert "suite_losses" not in pt_suite_only

            # Exact minimal snippet without suite_safe_pct also preserves raw record with bench_score=None
            pt_min = ts._extract_eval_point(dict(step=1, mode=mode, suite_losses=losses))
            assert pt_min is not None
            assert pt_min["bench_score"] is None
            assert pt_min["mean_loss"] is not None

            # (b) Exact per-unit full report AND compact unit_scored_losses recover exact 44.49 / 71.88 / 53.01 / 57.82
            rep = _make_fake_dev_report_from_refs(
                ref, steps=steps, n_scale=n_scale, loss_key=f"{model}_losses", safe_key=f"{model}_safe_pct"
            )
            pt_report = ts._extract_eval_point(dict(step=1, mode=mode, report=rep, safe_pct=ref["summary"][f"{model}_safe_pct"]))
            assert pt_report is not None
            assert pt_report["bench_score"] == pytest.approx(expected_exact[(mode, model)], abs=0.01)

            usl = ts._extract_unit_losses_payload(rep)
            assert usl is not None
            pt_usl = ts._extract_eval_point(
                dict(step=1, mode=mode, unit_scored_losses=usl, safe_pct=ref["summary"][f"{model}_safe_pct"])
            )
            assert pt_usl is not None
            assert pt_usl["bench_score"] == pytest.approx(expected_exact[(mode, model)], abs=0.01)
            assert "unit_scored_losses" not in pt_usl

    # 2) End-to-end remote probe (Colab + Linux worker) with pre-#602 legacy eval_history.jsonl (suite_losses only)
    #    AND eval_full_720_step100.json (per-unit report, NO bench_score) + best_full720_eval.json (NO report, NO bench_score):
    #    - screen @ step 75 (suite_losses only) MUST keep bench_score=None while preserving safe_pct / mean_loss
    #    - full_720 @ step 100 MUST recover exact 53.01 via compact remote unit_scored_losses (not clobbered by best_full720_eval.json!)
    #    - final train-status.json strips unit_scored_losses & suite_losses and stays strictly < 150 KB.
    now = 1_797_950_000.0
    runs_root = tmp_path / "runs"
    rd = runs_root / "m5_search_v2_large60m_s5001"
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(
        json.dumps({"model_name": "AIO M.5.60M", "m5_cfg": {"size": "large"}, "train_cfg": {"iters": 400, "seed": 5001}}),
        encoding="utf-8",
    )
    (rd / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "iter": 100, "mean_raw_op": 60.0, "distill_loss": 0.4, "trip_rate": 0.0, "step_s": 50.0, "elapsed_s": 5000.0}) + "\n",
        encoding="utf-8",
    )
    scr_losses = {k: round(s["omniplan_mean_loss"], 4) for k, s in refs["modes"]["screen_384"]["suites"].items()}
    full_losses = {k: round(s["omniplan_mean_loss"], 4) for k, s in refs["modes"]["full_720"]["suites"].items()}
    g4_screen_75 = {
        "step": 75,
        "mode": "screen",
        "steps": 384,
        "n_scale": 0.5,
        "dev_score": -3.1245,
        "mean_loss": 48.431,
        "mean_in_band_pct": 57.44,
        "mean_safe_pct": 100.0,
        "suite_losses": scr_losses,
        "suite_safe_pct": {s: 100.0 for s in DEFAULT_SUITE_ORDER},
    }
    g4_full_100_legacy = {
        "step": 100,
        "mode": "full_720",
        "steps": 720,
        "n_scale": 1.0,
        "dev_score": -3.8687,
        "mean_loss": 79.033,
        "mean_in_band_pct": 51.17,
        "mean_safe_pct": 97.62,
        "suite_losses": full_losses,
        "suite_safe_pct": {s: (83.33 if s == "dev-mech-train6" else 100.0) for s in DEFAULT_SUITE_ORDER},
    }
    (rd / "eval_history.jsonl").write_text(
        json.dumps(g4_screen_75) + "\n" + json.dumps(g4_full_100_legacy) + "\n",
        encoding="utf-8",
    )
    omni_full_rep = _make_fake_dev_report_from_refs(
        refs["modes"]["full_720"], steps=720, n_scale=1.0, loss_key="omniplan_losses", safe_key="omniplan_safe_pct"
    )
    (rd / "eval_full_720_step100.json").write_text(
        json.dumps({"step": 100, "dev_eval": g4_full_100_legacy, "report": omni_full_rep}),
        encoding="utf-8",
    )
    # best_full720_eval.json lacks report & bench_score; must NOT clobber unit_scored_losses from eval_full_720_step100.json!
    (rd / "best_full720_eval.json").write_text(
        json.dumps({"step": 100, "dev_eval": g4_full_100_legacy}),
        encoding="utf-8",
    )
    (rd / "best_eval.json").write_text(
        json.dumps({"step": 75, "dev_eval": g4_screen_75}),
        encoding="utf-8",
    )

    # Execute actual Colab probe script in subprocess
    c_script = ts._colab_probe_script(runs_roots=[str(runs_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    assert len(c_payload["jobs"]) == 1
    raw_rec = c_payload["jobs"][0]
    # Remote eval_curve carries compact unit_scored_losses for step 100 full_720, NOT heavy report and NOT suite_losses
    raw_ec = raw_rec["eval_curve"]
    assert [(e["step"], e["mode"]) for e in raw_ec] == [(75, "screen"), (100, "full_720")]
    assert "suite_losses" not in raw_ec[0] and raw_ec[0]["bench_score"] is None
    assert "report" not in raw_ec[1] and "suite_losses" not in raw_ec[1]
    assert isinstance(raw_ec[1].get("unit_scored_losses"), dict)
    usl_wire_bytes = len(json.dumps(raw_ec[1]["unit_scored_losses"], separators=(",", ":")).encode("utf-8"))
    assert usl_wire_bytes < 2000

    # Mac aggregator recovers exact 55.15 for full_720 step 100, keeps screen step 75 bench_score=None, strips unit_scored_losses
    rec_running = dict(raw_rec, running=True, proc_started=now - 5000, metrics_mtime=now - 10)
    item = ts._colab_run_status("g4-main", rec_running, {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell"}, keep_h=24.0, now=now)
    assert item is not None
    ev_pts = item["curves"]["eval"]
    assert [(p["step"], p["mode"]) for p in ev_pts] == [(75, "screen"), (100, "full_720")]
    assert ev_pts[0]["bench_score"] is None
    assert ev_pts[0]["safe_pct"] == 100.0 and ev_pts[0]["mean_loss"] == 48.431
    assert ev_pts[1]["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert ev_pts[1]["safe_pct"] == 97.62
    for p in ev_pts:
        assert "suite_losses" not in p
        assert "unit_scored_losses" not in p
        assert "report" not in p

    # Top-level run bench_score recovers exact full_720 score (and never backfills suite_losses)
    assert item["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert item["bench_score_mode"] == "full_720"

    # When ONLY suite_losses exist (no per-unit report / no exact bench_score), _extract_dev_eval_metrics omits bench_score
    legacy_only_dev = ts._extract_dev_eval_metrics([], eval_rows=[g4_screen_75, g4_full_100_legacy])
    assert "bench_score" not in legacy_only_dev
    assert "bench_score_mode" not in legacy_only_dev
    assert legacy_only_dev["safe_pct"] == 97.62

    # When BOTH exact screen and exact full_720 exist, _extract_dev_eval_metrics prefers full_720 without mixing modes
    both_exact = ts._extract_dev_eval_metrics(
        [],
        eval_rows=[
            {"step": 100, "mode": "full_720", "bench_score": 55.15, "safe_pct": 97.62},
            {"step": 150, "mode": "screen", "bench_score": 45.44, "safe_pct": 100.0},
        ],
    )
    assert both_exact["bench_score"] == pytest.approx(55.15, abs=1e-2)
    assert both_exact["bench_score_mode"] == "full_720"
    assert both_exact["safe_pct"] == 97.62

    # Worker probe script (--worker-probe / bash -s) also extracts unit_scored_losses identically
    w_script = ts._worker_probe_script(runs_roots=[str(runs_root)])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    w_rec = dict(w_payload["jobs"][0], running=True, proc_started=now - 5000, metrics_mtime=now - 10)
    w_item = ts._worker_run_status("guomao", w_rec, keep_h=24.0, now=now)
    assert w_item is not None
    assert w_item["curves"]["eval"][0]["bench_score"] is None
    assert w_item["curves"]["eval"][1]["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert w_item["bench_score"] == pytest.approx(55.15, abs=0.01)

    # Local Mac directory reader (_read_m5_eval_curve_from_dir) recovers exact 55.15 and leaves suite-mean screen None
    local_curve = ts._read_m5_eval_curve_from_dir(rd)
    assert [(p["step"], p["mode"]) for p in local_curve] == [(75, "screen"), (100, "full_720")]
    assert local_curve[0]["bench_score"] is None and local_curve[0]["safe_pct"] == 100.0
    assert local_curve[1]["bench_score"] == pytest.approx(55.15, abs=0.01) and local_curve[1]["safe_pct"] == 97.62

    # Windows probe compiles cleanly with _extract_unit_losses_payload
    compile(ts._windows_probe_py([str(runs_root)]), "windows_probe_603.py", "exec")

    # New CLI log regex parses unified 0-100 lines cleanly
    log_txt = (
        "[m5_search dev-screen @ step 50] score=21.4/100 safe=98.2% (loss=42.10)\n"
        "[m5_search dev-full720 @ step 100] score=34.8/100 safe=97.6% (loss=31.05) -> eval_full_720_step100.json\n"
    )
    log_pts = ts._normalize_eval_curve(log_text=log_txt)
    assert [(p["step"], p["mode"], p["bench_score"], p["safe_pct"]) for p in log_pts] == [
        (50, "screen", 21.4, 98.2),
        (100, "full_720", 34.8, 97.6),
    ]

    # Top-level collect() includes bench_refs and stays strictly < 150 KB
    payload = ts.collect(
        now=now,
        colab_sessions="g4-main",
        colab_poll_fn=lambda *a, **kw: [item],
        cache_path=tmp_path / "cache.json",
    )
    assert "bench_refs" in payload
    brefs = payload["bench_refs"]
    assert brefs["hold"] == 0.0 and brefs["oracle"] == 100.0
    assert brefs["omniplan_dev_full720"] == pytest.approx(refs["modes"]["full_720"]["summary"]["omniplan_score"], abs=0.05)
    assert brefs["static_mpc_dev_full720"] == pytest.approx(refs["modes"]["full_720"]["summary"]["static_mpc_score"], abs=0.05)
    assert brefs["omniplan_dev_screen384"] == pytest.approx(refs["modes"]["screen_384"]["summary"]["omniplan_score"], abs=0.05)
    assert brefs["static_mpc_dev_screen384"] == pytest.approx(refs["modes"]["screen_384"]["summary"]["static_mpc_score"], abs=0.05)
    raw_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    assert len(raw_bytes) < 150_000


def test_format_summary_table_primary_surface_no_inband_or_pushout_clutter() -> None:
    refs = load_dev_bench_refs()
    rep = _make_fake_dev_report_from_refs(
        refs["modes"]["full_720"], steps=720, n_scale=1.0, loss_key="omniplan_losses", safe_key="omniplan_safe_pct"
    )
    scored = score_dev_report_0_100(rep, refs=refs)
    rep.update(scored)
    table = format_summary_table(rep)
    assert "Hflash Bench Ruler" in table
    assert "Score=" in table and "Safety=" in table
    assert "Static-model MPC=" in table and "OmniPlan=" in table and "Oracle=100.0" in table
    assert "RAW" in table  # dev-mech-train6 RAW_ONLY indicator
    assert "InBnd%" not in table
    assert "PushOut%" not in table
    assert "ClipEat%" not in table
    assert "dev_score" not in table
    assert get_dev_bench_refs_summary(refs)["oracle"] == 100.0


def test_degenerate_positive_outlier_capped_at_120() -> None:
    """Issue #591 Comment #35: degenerate units (`oracle_loss == hold_loss`) must be clipped to 120.0."""
    assert DEV_BENCH_SCORE_MIN == -100.0
    assert DEV_BENCH_SCORE_MAX == 120.0
    assert ts.DEV_BENCH_SCORE_MIN == -100.0
    assert ts.DEV_BENCH_SCORE_MAX == 120.0

    # Degenerate fault unit: oracle_loss == hold_loss == 66.1, tau_floor = 4.37, unit_loss = 39.6
    # Uncapped per_unit_recovery produces 100 * (66.1 - 39.6) / 4.37 = +606.41.
    _, uncapped_s, _ = per_unit_recovery([39.6], [66.1], [66.1], tau_floor=4.37)
    assert float(uncapped_s[0]) > 600.0

    # _score_per_unit_exact strictly caps the positive outlier at 120.0
    capped_single = _score_per_unit_exact([39.6], [66.1], [66.1], tau_floor=4.37)
    assert capped_single == pytest.approx(120.0, abs=1e-9)

    # Multi-unit mix: only the >120 outlier is clipped; normal positive and smooth negative units stay exact
    neg_raw = 100.0 * (10.0 - 500.0) / 10.0
    neg_shaped = float(smooth_negative_floor(np.array([neg_raw]))[0])
    mixed = _score_per_unit_exact(
        [39.6, 5.0, 500.0],
        [66.1, 10.0, 10.0],
        [66.1, 0.0, 0.0],
        tau_floor=4.37,
    )
    assert mixed == pytest.approx((120.0 + 50.0 + neg_shaped) / 3.0, abs=1e-9)

    # End-to-end parity between score_dev_report_0_100 and stdlib train_status scorer on a degenerate full_720 dev-fault-12x5 unit.
    # After W41/W43 (#870), canonical full_720 dev-fault-12x5 passes anchor_audit with zero degenerate units; synthesize a
    # degenerate copy (oracle_loss == hold_loss on unit 5) so the 120.0 positive-outlier cap remains strictly tested end-to-end.
    import copy

    refs = load_dev_bench_refs()
    assert refs["modes"]["full_720"]["suites"]["dev-fault-12x5"]["anchor_audit"]["passed"] is True
    refs_deg = copy.deepcopy(refs)
    fault_ref_deg = refs_deg["modes"]["full_720"]["suites"]["dev-fault-12x5"]
    deg_idx = 5
    fault_ref_deg["oracle_losses"][deg_idx] = fault_ref_deg["hold_losses"][deg_idx]
    rep = _make_fake_dev_report_from_refs(
        refs_deg["modes"]["full_720"], steps=720, n_scale=1.0, loss_key="hold_losses", safe_key="hold_safe_pct"
    )
    # Unit `deg_idx` has oracle_loss == hold_loss; loss=0.0 yields uncapped recovery > 250%, clipped at 120.0
    rep["suites"]["dev-fault-12x5"]["units"][deg_idx]["windows"]["0-720"]["scored_loss"] = 0.0
    sc = score_dev_report_0_100(rep, refs=refs_deg)
    # 7 units at Hold (0.0) + 1 degenerate outlier unit capped at 120.0 -> 120.0 / 8 = 15.0
    assert sc["suite_bench_scores"]["dev-fault-12x5"] == pytest.approx(15.0, abs=1e-4)
    # Across 6 scored suites (5 at 0.0 + 1 at 15.0) -> 2.50
    assert sc["bench_score"] == pytest.approx(2.5, abs=1e-4)
    stdlib_sc = ts._score_dev_report_per_unit_stdlib(rep, refs=refs_deg)
    assert stdlib_sc == pytest.approx(2.5, abs=1e-2)


def test_train_status_prefers_recomputed_capped_score_over_stale_scalar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-fix runs with stale uncapped `bench_score` (58.01) auto-recompute capped `53.01` when per-unit report exists."""
    refs = load_dev_bench_refs()
    omni_full_rep = _make_fake_dev_report_from_refs(
        refs["modes"]["full_720"], steps=720, n_scale=1.0, loss_key="omniplan_losses", safe_key="omniplan_safe_pct"
    )
    usl = ts._extract_unit_losses_payload(omni_full_rep)
    assert usl is not None

    # Direct _extract_eval_point prefers recomputed 55.15 over stale 58.01 scalar
    pt_direct = ts._extract_eval_point(
        {"step": 100, "mode": "full_720", "bench_score": 58.01, "unit_scored_losses": usl, "safe_pct": 97.62}
    )
    assert pt_direct is not None
    assert pt_direct["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert "unit_scored_losses" not in pt_direct

    now = 1_798_200_000.0
    runs_root = tmp_path / "runs"
    rd = runs_root / "m5_v51_medium21m_s5001"
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(
        json.dumps({"model_name": "AIO M.5.21M.PureNeural", "m5_cfg": {"size": "medium"}, "train_cfg": {"iters": 440, "seed": 5001}}),
        encoding="utf-8",
    )
    (rd / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "iter": 100, "loss_total": 0.35, "step_s": 25.0, "elapsed_s": 2500.0}) + "\n",
        encoding="utf-8",
    )
    stale_full_eval = {
        "step": 100,
        "mode": "full_720",
        "steps": 720,
        "n_scale": 1.0,
        "bench_score": 58.01,  # stale pre-fix uncapped scalar
        "safe_pct": 97.62,
        "mean_loss": 79.033,
    }
    screen_eval = {
        "step": 75,
        "mode": "screen",
        "steps": 384,
        "n_scale": 0.5,
        "bench_score": 45.44,
        "safe_pct": 100.0,
        "mean_loss": 48.431,
    }
    (rd / "eval_history.jsonl").write_text(
        json.dumps(screen_eval) + "\n" + json.dumps(stale_full_eval) + "\n",
        encoding="utf-8",
    )
    # Pre-fix eval_full_720_step100.json carries stale dev_eval.bench_score=58.01 AND the exact per-unit report
    (rd / "eval_full_720_step100.json").write_text(
        json.dumps({"step": 100, "dev_eval": stale_full_eval, "report": omni_full_rep}),
        encoding="utf-8",
    )
    # best_full720_eval.json has stale 58.01 and NO report — must NOT overwrite recomputed 55.15!
    (rd / "best_full720_eval.json").write_text(
        json.dumps({"step": 100, "dev_eval": stale_full_eval}),
        encoding="utf-8",
    )
    (rd / "train.log").write_text(
        "[m5_search dev-full720 @ step 100] score=58.01/100 safe=97.6% (loss=79.03) -> eval_full_720_step100.json\n",
        encoding="utf-8",
    )

    # 1) Local Mac reader + collect()
    local_curve = ts._read_m5_eval_curve_from_dir(rd)
    assert [(p["step"], p["mode"]) for p in local_curve] == [(75, "screen"), (100, "full_720")]
    assert local_curve[0]["bench_score"] == pytest.approx(45.44, abs=0.01)
    assert local_curve[1]["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert "_bench_score_recomputed" not in local_curve[1]

    colab_root = tmp_path / "colab_runs"
    jdir = colab_root / "m5_v51_medium21m_s5001"
    jdir.mkdir(parents=True)
    (jdir / "run").symlink_to(rd)
    (jdir / "job.json").write_text(
        json.dumps({"name": "m5_v51_medium21m_s5001", "gpu": "G4", "cmd": ["python3", "scripts/train_m5_v5.py"], "starts": [{"time": now - 2500, "gpu": "G4"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(ts, "ROOT", colab_root)
    local_payload = ts.collect(now=now)
    assert local_payload["bench_refs"]["omniplan_dev_full720"] == pytest.approx(55.15, abs=0.01)
    assert local_payload["bench_refs"]["static_mpc_dev_full720"] == pytest.approx(71.05, abs=0.01)
    assert local_payload["runs"][0]["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert local_payload["runs"][0]["curves"]["eval"][1]["bench_score"] == pytest.approx(55.15, abs=0.01)

    # 2) Colab probe -> _colab_run_status
    c_script = ts._colab_probe_script(runs_roots=[str(runs_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    c_rec = dict(c_payload["jobs"][0], running=True, proc_started=now - 2500, metrics_mtime=now - 10)
    c_item = ts._colab_run_status("g4-main", c_rec, {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell"}, keep_h=24.0, now=now)
    assert c_item is not None
    assert c_item["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert c_item["curves"]["eval"][1]["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert "unit_scored_losses" not in c_item["curves"]["eval"][1]

    # 3) Worker probe -> _worker_run_status
    w_script = ts._worker_probe_script(runs_roots=[str(runs_root)])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    w_rec = dict(w_payload["jobs"][0], running=True, proc_started=now - 2500, metrics_mtime=now - 10)
    w_item = ts._worker_run_status("guomao", w_rec, keep_h=24.0, now=now)
    assert w_item is not None
    assert w_item["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert w_item["curves"]["eval"][1]["bench_score"] == pytest.approx(55.15, abs=0.01)
    assert "unit_scored_losses" not in w_item["curves"]["eval"][1]
