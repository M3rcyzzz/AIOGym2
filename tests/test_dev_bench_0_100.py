"""Tests for the unified 0-100 Hflash Bench scoring ruler on Pure-DEV suites and live telemetry."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEFAULT_SUITE_ORDER,
    HFLASH_EVAL_MECH_PLANTS,
    build_dev_diag_batch,
    format_summary_table,
    get_dev_bench_refs_summary,
    load_dev_bench_refs,
    score_dev_report_0_100,
    score_suite_losses_0_100,
)
from hflash.bench.scale import FrozenScale, dumps_strict, smooth_negative_floor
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

    # 5) Suite-level retroactive scoring obeys Hold -> 0.0, Oracle -> 100.0, smooth negative clamping, and RAW_ONLY
    m720 = refs["modes"]["full_720"]
    hold_sl = {s: m720["suites"][s]["hold_mean_loss"] for s in DEFAULT_SUITE_ORDER}
    orac_sl = {s: m720["suites"][s]["oracle_mean_loss"] for s in DEFAULT_SUITE_ORDER}
    assert score_suite_losses_0_100(hold_sl, steps=720, n_scale=1.0, refs=refs)["bench_score"] == pytest.approx(0.0, abs=1e-6)
    assert score_suite_losses_0_100(orac_sl, steps=720, n_scale=1.0, refs=refs)["bench_score"] == pytest.approx(100.0, abs=1e-6)
    bad_sl = {"dev-linear-12x5": 500.0, "dev-mech-train6": 500.0}
    bad_res = score_suite_losses_0_100(bad_sl, steps=720, n_scale=1.0, refs=refs)
    assert bad_res["suite_bench_scores"]["dev-mech-train6"] is None
    assert bad_res["suite_bench_status"]["dev-mech-train6"] == "raw_only"
    h_lin = m720["suites"]["dev-linear-12x5"]["hold_mean_loss"]
    o_lin = m720["suites"]["dev-linear-12x5"]["oracle_mean_loss"]
    tf_lin = max(0.1 * (h_lin - o_lin), m720["suites"]["dev-linear-12x5"]["tau_floor"], 1e-9)
    exp_s = float(smooth_negative_floor(np.asarray([100.0 * (h_lin - 500.0) / max(h_lin - o_lin, tf_lin)]))[0])
    assert bad_res["suite_bench_scores"]["dev-linear-12x5"] == pytest.approx(exp_s, abs=1e-3)


def test_retroactive_train_status_conversion_and_payload_budget(tmp_path: Path) -> None:
    refs = load_dev_bench_refs()
    # Real-format legacy eval_history.jsonl records from G4 60M (NO bench_score field, only suite_losses + suite_safe_pct)
    g4_screen_75 = {
        "step": 75,
        "mode": "screen",
        "steps": 384,
        "n_scale": 0.5,
        "dev_score": -3.1245,
        "mean_loss": 48.431,
        "mean_in_band_pct": 57.44,
        "mean_safe_pct": 100.0,
        "suite_losses": {
            "dev-linear-12x5": 41.2434,
            "dev-linear-24x10": 29.6372,
            "dev-linear-48x20": 19.7347,
            "dev-wired-normal-12x5": 65.1363,
            "dev-fault-12x5": 69.4028,
            "dev-mech-train6": 12.7793,
            "dev-blind-12x5": 101.0802,
        },
        "suite_safe_pct": {s: 100.0 for s in DEFAULT_SUITE_ORDER},
    }
    g4_full_100 = {
        "step": 100,
        "mode": "full_720",
        "steps": 720,
        "n_scale": 1.0,
        "dev_score": -3.8687,
        "mean_loss": 79.033,
        "mean_in_band_pct": 51.17,
        "mean_safe_pct": 97.62,
        "suite_losses": {
            "dev-linear-12x5": 63.7164,
            "dev-linear-24x10": 41.2096,
            "dev-linear-48x20": 60.4313,
            "dev-wired-normal-12x5": 94.7047,
            "dev-fault-12x5": 93.9696,
            "dev-mech-train6": 80.2681,
            "dev-blind-12x5": 118.9298,
        },
        "suite_safe_pct": {s: (83.33 if s == "dev-mech-train6" else 100.0) for s in DEFAULT_SUITE_ORDER},
    }

    # Simulate an older remote probe returning eval_curve WITHOUT bench_score alongside raw eval_rows WITH suite_losses
    rec = {
        "job": "m5_search_v2_large60m_s5001",
        "spec": {"cmd": ["python3", "scripts/train_m5_search.py", "--size", "large", "--iters", "400"], "started": 1_797_940_000},
        "running": True,
        "proc_started": 1_797_940_000,
        "metrics_mtime": 1_797_949_990,
        "metrics": [{"step": 100, "iter": 100, "mean_raw_op": 60.0, "distill_loss": 0.4, "trip_rate": 0.0, "step_s": 50.0, "elapsed_s": 5000.0}],
        "train_curve": [{"step": 100, "op_cost": 60.0, "op_ema": 60.0, "loss_total": 0.4, "trip_rate": 0.0, "step_s": 50.0}],
        "eval_curve": [
            {"step": 75, "mode": "screen", "dev_score": -3.1245, "mean_loss": 48.431, "mean_in_band_pct": 57.44, "mean_safe_pct": 100.0},
            {"step": 100, "mode": "full_720", "dev_score": -3.8687, "mean_loss": 79.033, "mean_in_band_pct": 51.17, "mean_safe_pct": 97.62},
        ],
        "eval_rows": [g4_screen_75, g4_full_100],
        "best_eval": {"step": 75, "dev_eval": g4_screen_75},
    }
    item = ts._colab_run_status("g4-main", rec, {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell"}, keep_h=24.0, now=1_797_950_000.0)
    assert item is not None
    ev_pts = item["curves"]["eval"]
    assert [(p["step"], p["mode"]) for p in ev_pts] == [(75, "screen"), (100, "full_720")]
    for p in ev_pts:
        assert p["bench_score"] is not None and math.isfinite(p["bench_score"])
        assert -100.0 <= p["bench_score"] <= 120.0
        assert p["safe_pct"] is not None
        assert "suite_losses" not in p  # stripped to keep payload tiny

    # Parity between train_status stdlib retro scorer and dev_diag_720.score_suite_losses_0_100
    exp_75 = score_suite_losses_0_100(g4_screen_75["suite_losses"], steps=384, n_scale=0.5, refs=refs)["bench_score"]
    exp_100 = score_suite_losses_0_100(g4_full_100["suite_losses"], steps=720, n_scale=1.0, refs=refs)["bench_score"]
    assert ev_pts[0]["bench_score"] == pytest.approx(round(exp_75, 2), abs=1e-2)
    assert ev_pts[1]["bench_score"] == pytest.approx(round(exp_100, 2), abs=1e-2)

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
        now=1_797_950_000.0,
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
