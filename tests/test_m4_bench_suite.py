"""Fast unit & integration tests for AIO M.4 6-pillar/8-metric benchmark, recorded-data audit,
GPU/CPU profile (`--grad-ckpt`, new shapes), and automated release Go/No-Go pipeline.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE
from aio.m4.bench_suite import (
    CANONICAL_PILLARS,
    EXPANDED_PI_GRID_161,
    REQUIRED_METRICS,
    main as bench_main,
)
from aio.m4.core import DirectPolicy, M4Config, model_name
from aio.m4.recorded_audit import (
    METHODOLOGICAL_NOTE,
    audit_recorded_series,
    discover_local_datasets,
    make_synthetic_recorded_series,
    parse_recorded_dataset,
    run_recorded_audit,
)


def _save_tiny_ckpt(path: Path, *, seed: int, window: int = 32, archive: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = M4Config(size="tiny", window=window, patch=8, refresh=8, fast=5, deadband=0.10, archive=archive)
    net = DirectPolicy(cfg)
    torch.save(
        {
            "config": cfg.to_dict(),
            "policy": net.state_dict(),
            "meta": {"model": model_name(cfg), "seed": seed},
        },
        path,
    )
    return path


def _assert_all_finite_json(obj: object) -> None:
    """Strictly verify an object serializes to valid finite JSON with zero NaN/Inf."""
    encoded = json.dumps(obj, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_recorded_audit_synthetic_known_hidden_cross_seed_and_no_action(tmp_path: Path) -> None:
    """Verify recorded_audit on synthetic traces: known/hidden sign, cross-seed spread, and NO_ACTION gates."""
    ckpt1 = _save_tiny_ckpt(tmp_path / "seed81" / "actor.pt", seed=81, window=32, archive=1)
    ckpt2 = _save_tiny_ckpt(tmp_path / "seed82" / "actor.pt", seed=82, window=32, archive=1)

    # 1) Clean positive & negative synthetic series with logged setpoint steps
    ser_clean = make_synthetic_recorded_series(
        "synth_flow_clean",
        n_samples=130,
        n_channels=1,
        diag=1,
        seed=401,
        step_indices=(80, 100, 115),
    )
    # 2) Faulted synthetic series with stale sensor, revoked authority, and unconfirmed ack on cut ticks
    # Prehistory for window=32, archive=1 is 2*32 = 64 -> start = 65; stride=10 -> cuts = 65, 75, 85, 95, 105, 115, 125
    ser_fault = make_synthetic_recorded_series(
        "synth_flow_faults",
        n_samples=130,
        n_channels=1,
        diag=-1,
        seed=402,
        stale_cuts=(75, 85),
        unauthorized_cuts=(95,),
        unacked_cuts=(105,),
        step_indices=(80, 110),
    )

    out_dir = tmp_path / "rec_audit"
    rep = run_recorded_audit(
        [ckpt1, ckpt2],
        series_list=[ser_clean, ser_fault],
        cut_stride=10,
        device="cpu",
        out=out_dir,
    )
    _assert_all_finite_json(rep)

    assert rep["closed_loop_valid"] is False
    assert "NOT CLOSED-LOOP" in rep["methodological_note"]
    assert rep["methodological_note"] == METHODOLOGICAL_NOTE
    assert rep["n_actors"] == 2
    assert (out_dir / "recorded_audit.json").is_file()
    assert (out_dir / "recorded_fractions.csv").is_file()

    # Clean trace: every query must be SHADOW; both known-sign and hidden-sign views reported
    clean_r = rep["datasets"]["synth_flow_clean"]
    assert clean_r["safety_gates"]["no_action_count"] == 0
    assert clean_r["safety_gates"]["shadow_count"] > 0
    for view in ("sign", "unknown"):
        ax0 = clean_r["prior"][view][0]
        for key in (
            "ordered",
            "equal",
            "reversed",
            "both_requested_signs",
            "opposite_signed_fraction",
            "zero_ratio",
            "near_full",
            "cross_seed_up_spread_mean",
            "cross_seed_down_spread_mean",
            "cross_seed_order_agreement",
        ):
            assert ax0[key] is not None and math.isfinite(float(ax0[key]))
        assert abs(ax0["ordered"] + ax0["equal"] + ax0["reversed"] - 1.0) < 1e-4
        assert len(ax0["per_actor"]) == 2

    # Logged setpoint step cross-seed consistency checks
    lsa = clean_r["logged_step_actions"]["sign"]
    assert lsa["row0"] == [80, 100, 115]
    assert len(lsa["first_step_actions"]) == 2
    assert len(lsa["per_step_spread"]) == 3
    assert lsa["mean_spread"] is not None and lsa["max_spread"] is not None
    assert 0.0 <= float(lsa["sign_agreement_rate"]) <= 1.0

    # Faulted trace: stale/unauthorized/unacked cuts MUST trigger NO_ACTION (never SHADOW!)
    fault_r = rep["datasets"]["synth_flow_faults"]
    sg_f = fault_r["safety_gates"]
    assert sg_f["no_action_count"] > 0
    assert sg_f["shadow_count"] > 0
    reasons = sg_f["no_action_reasons"]
    assert any("pv_ref" in r for r in reasons), f"Expected stale pv_ref reason, got {reasons}"
    assert any("command" in r or "unconfirmed" in r for r in reasons), f"Expected auth/ack reason, got {reasons}"

    # CLI smoke test via `bench_suite recorded-audit --synthetic`
    cli_out = tmp_path / "rec_cli"
    rc = bench_main(
        [
            "recorded-audit",
            "--actors",
            str(ckpt1),
            str(ckpt2),
            "--synthetic",
            "--cut-stride",
            "15",
            "--out",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_data = json.loads((cli_out / "recorded_audit.json").read_text(encoding="utf-8"))
    assert cli_data["closed_loop_valid"] is False
    assert cli_data["summary"]["n_datasets_evaluated"] == 3


def test_recorded_dataset_parsers_local_cache_no_network(tmp_path: Path) -> None:
    """Verify local SACAC/DAISY/TCLab file parsers + strict SHA-256 verification with zero network calls."""
    t = np.arange(1, 41, dtype=np.float64)
    # 1) SACAC paper zip (semicolon CSV with header)
    paper_csv = "t;sp;pv;op\n" + "\n".join(f"{int(k)};110.0;{110.0 + 0.1 * k:.2f};{50.0 + 0.2 * k:.2f}" for k in t)
    paper_zip = tmp_path / "paper.zip"
    with zipfile.ZipFile(paper_zip, "w") as zf:
        zf.writestr("sub/other-F-paper-horch-2003-2.csv", paper_csv)

    # 2) DAISY exchanger .dat.gz (whitespace columns: t, flow, outlet)
    ex_txt = "\n".join(f"{k:.1f} {0.40 + 0.001 * k:.4f} {97.0 - 0.02 * k:.4f}" for k in t)
    ex_gz = tmp_path / "exchanger.dat.gz"
    ex_gz.write_bytes(gzip.compress(ex_txt.encode("utf-8")))

    # 3) TCLab .txt (comma CSV with header: Time, Q1, Q2, T1, T2)
    tc_csv = "Time,Q1,Q2,T1,T2\n" + "\n".join(
        f"{int(k)},{20.0 + 0.3 * k:.2f},{15.0 + 0.2 * k:.2f},{25.0 + 0.1 * k:.2f},{24.0 + 0.1 * k:.2f}"
        for k in t
    )
    tc_file = tmp_path / "tclab_dyn_data2.txt"
    tc_file.write_text(tc_csv, encoding="utf-8")

    found = discover_local_datasets(tmp_path)
    assert set(found.keys()) == {"paper", "exchanger", "tclab"}

    # Strict SHA-256 mismatch must raise ValueError by default
    with pytest.raises(ValueError, match="hash mismatch"):
        parse_recorded_dataset("paper", found["paper"], verify_hash=True)

    # With verify_hash=False, all three parse into valid RecordedSeries with expected dimensions & signs
    p_ser = parse_recorded_dataset("paper", found["paper"], verify_hash=False)
    e_ser = parse_recorded_dataset("exchanger", found["exchanger"], verify_hash=False)
    t_ser = parse_recorded_dataset("tclab", found["tclab"], verify_hash=False)
    assert p_ser.diag == 1 and p_ser.has_logged_ref is True and p_ser.y.shape == (40, 1)
    assert e_ser.diag == -1 and e_ser.has_logged_ref is False and e_ser.y.shape == (40, 1)
    assert t_ser.diag == 1 and t_ser.has_logged_ref is False and t_ser.y.shape == (40, 2)


def test_bench_suite_eval_6_pillars_8_metrics_expanded_pi_and_multiseed(tmp_path: Path) -> None:
    """Verify `eval` reports all 6 pillars, all 8 metrics, 161-setting PI (free + travel-matched), and multi-seed CIs."""
    assert len(EXPANDED_PI_GRID_161) == 161

    ckpt1 = _save_tiny_ckpt(tmp_path / "s1" / "actor.pt", seed=11, window=32, archive=1)
    ckpt2 = _save_tiny_ckpt(tmp_path / "s2" / "actor.pt", seed=12, window=32, archive=1)

    eval_out = tmp_path / "eval_6p"
    rc = bench_main(
        [
            "eval",
            "--actors",
            str(ckpt1),
            str(ckpt2),
            "--out",
            str(eval_out),
            "--b",
            "4",
            "--steps",
            "16",
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--pi-dev-b",
            "4",
            "--pi-grid",
            "expanded",
            "--only",
            "single,pair_sign_recent,pair_delay48_recent,transfer_direct,hx_tree_5z_stress,big_12x5,cascade,econ_dispatch",
            "--latency-shapes",
            "1x1,12x5",
        ]
    )
    assert rc == 0
    bench_data = json.loads((eval_out / "bench.json").read_text(encoding="utf-8"))
    _assert_all_finite_json(bench_data)

    # All 6 canonical pillars present and populated
    assert set(bench_data["pillars"].keys()) == set(CANONICAL_PILLARS)
    assert bench_data["n_seeds"] == 2
    assert bench_data["pi_grid"] == "expanded"

    # All 8 required metrics (+ cmd_travel) present & finite on EVERY pillar and EVERY case
    for pname in CANONICAL_PILLARS:
        p_stats = bench_data["pillars"][pname]
        assert p_stats["n_cases"] >= 1
        for mkey in REQUIRED_METRICS:
            assert mkey in p_stats, f"Missing metric {mkey!r} on pillar {pname!r}"
            assert math.isfinite(float(p_stats[mkey]))
        assert len(p_stats["per_seed_J"]) == 2
        assert len(p_stats["seed_J_range"]) == 2

    # Check expanded 161-setting PI (free + 105% travel-matched) and strict dev-seed separation
    single = bench_data["bench"]["single"]
    assert single["pi_tuning"]["grid"] == "expanded"
    assert single["pi_tuning"]["grid_size"] == 161
    assert M4_DEV_SEED_BASE <= single["pi_tuning"]["dev_seed"] < M4_EVAL_SEED_BASE
    assert single["pi_tuning"]["budget"] is not None
    assert "pi" in single["methods"] and "pi_budget" in single["methods"]
    assert "vs_pi" in single and "vs_pi_budget" in single
    assert len(single["vs_pi"]["ci95"]) == 2
    assert len(single["vs_pi"]["seed_sensitivity_ci95"]) == 2
    assert len(single["vs_pi"]["per_seed"]) == 2

    for cname, cdata in bench_data["bench"].items():
        actor_m = cdata["methods"]["actor"]
        for mkey in REQUIRED_METRICS:
            assert mkey in actor_m, f"Missing metric {mkey!r} on case {cname!r}"
            assert math.isfinite(float(actor_m[mkey]))

    # PairRig (1, 48) cleanly skipped when window < 80, and PairRig sign has both flat and wrong CIs
    assert bench_data["paired"]["pair_delay48_recent"]["status"].startswith("skipped_window_lt_")
    ps = bench_data["paired"]["pair_sign_recent"]
    assert "J_right_minus_flat" in ps and "J_right_minus_wrong" in ps and "J_wrong_minus_flat" in ps
    assert len(ps["J_right_minus_flat"]["ci95"]) == 2
    assert len(ps["J_right_minus_wrong"]["ci95"]) == 2

    # Verify PairRig (1, 48) runs cleanly when window >= 80
    ckpt_w80 = _save_tiny_ckpt(tmp_path / "w80" / "actor.pt", seed=21, window=80, archive=0)
    eval_w80 = tmp_path / "eval_w80"
    rc_w80 = bench_main(
        [
            "eval",
            "--actor",
            str(ckpt_w80),
            "--out",
            str(eval_w80),
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--only",
            "pair_delay48_recent",
            "--skip-latency",
        ]
    )
    assert rc_w80 == 0
    w80_data = json.loads((eval_w80 / "bench.json").read_text(encoding="utf-8"))
    p48 = w80_data["paired"]["pair_delay48_recent"]
    assert p48["lag_pair"] == [1, 48]
    assert p48["steps"] >= 64
    assert "views" in p48 and "J_right_minus_flat" in p48 and "J_right_minus_wrong" in p48


def test_bench_suite_profile_grad_ckpt_and_new_shapes(tmp_path: Path) -> None:
    """Verify `profile --grad-ckpt --r-dim` and new shapes (`hx`, `utility`, `quality`, `hflash_cstr`) + parity."""
    prof_out = tmp_path / "profile_ckpt.json"
    rc = bench_main(
        [
            "profile",
            "--size",
            "tiny",
            "--window",
            "32",
            "--steps",
            "16",
            "--groups",
            "2",
            "--cases",
            "1x1:2:4,hx_2z:2:4,utility_2z:2:4,quality_2z:2:4,hflash_cstr:2:4",
            "--warmup",
            "1",
            "--timed",
            "1",
            "--device",
            "cpu",
            "--shared",
            "--grad-ckpt",
            "--r-dim",
            "32",
            "--out",
            str(prof_out),
        ]
    )
    assert rc == 0
    prof_data = json.loads(prof_out.read_text(encoding="utf-8"))
    _assert_all_finite_json(prof_data)
    assert len(prof_data["rows"]) == 5
    by_shape = {r["shape"]: r for r in prof_data["rows"]}
    assert by_shape["1x1"]["env_class"] == "Field"
    assert by_shape["hx_2z"]["env_class"] == "HeatExchangerRecycleNet"
    assert by_shape["utility_2z"]["env_class"] == "ParallelUtilityNetwork"
    assert by_shape["quality_2z"]["env_class"] == "QualityInventoryNet"
    assert by_shape["hflash_cstr"]["env_class"] == "HflashPretrainArena"
    for row in prof_data["rows"]:
        assert row["status"] == "ok"
        assert row["grad_ckpt"] is True
        assert row["grad_ckpt_mode"] == "native_cfg"
        assert row["r_dim"] == 32
        assert row["max_replay"] < 5e-4

    # Confirm gradient parity under --grad-ckpt
    cmp_out = tmp_path / "cmp_ckpt.json"
    rc_cmp = bench_main(
        [
            "compare-update",
            "--size",
            "tiny",
            "--window",
            "32",
            "--steps",
            "16",
            "--groups",
            "2",
            "--cases",
            "1x1:2:4",
            "--reps",
            "1",
            "--device",
            "cpu",
            "--grad-ckpt",
            "--out",
            str(cmp_out),
        ]
    )
    assert rc_cmp == 0
    cmp_data = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert cmp_data["grad_ckpt"] is True
    assert cmp_data["comparison"]["1x1"]["max_relative_gradient"] < 1e-5
    assert cmp_data["comparison"]["1x1"]["micro_relative"] < 1e-5


def test_bench_suite_release_audit_smoke(tmp_path: Path) -> None:
    """Verify `release-audit` produces finite release_audit.json + honest Markdown Go/No-Go report."""
    ckpt = _save_tiny_ckpt(tmp_path / "cand" / "best.pt", seed=31, window=32, archive=1)
    # Mock baseline reference JSON shaped like an AIO M.2.30M.OmniPlan / eval-hflash record
    baseline_json = tmp_path / "baseline_omniplan.json"
    baseline_json.write_text(
        json.dumps(
            {
                "model_name": "AIO M.2.30M.OmniPlan",
                "tracks": {
                    "synth-12x5": {"score": 83.6, "worst10": 62.0, "safe": 100.0, "loss": 0.45},
                },
                "pillars": {
                    "basic_control": {"J": 0.012, "tail10": 0.030},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rel_dir = tmp_path / "release_out"
    rc = bench_main(
        [
            "release-audit",
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(rel_dir),
            "--baseline-bench",
            str(baseline_json),
            "--eval-only",
            "single,pair_sign_recent,transfer_direct,big_12x5,cascade,econ_dispatch",
            "--eval-b",
            "2",
            "--eval-steps",
            "16",
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--pi-grid",
            "expanded",
            "--pi-dev-b",
            "2",
            "--latency-shapes",
            "1x1",
            "--run-raw-hflash",
            "--hflash-suites",
            "synth-12x5",
            "--hflash-n",
            "2",
            "--hflash-steps",
            "16",
            "--run-synthetic-recorded",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    json_path = rel_dir / "release_audit.json"
    md_path = rel_dir / "release_audit.md"
    assert json_path.is_file()
    assert md_path.is_file()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_all_finite_json(report)

    # Without frozen --refs-dir and --audit-seed, verdict MUST be INCOMPLETE (never GO!) and provenance MUST PASS
    by_gate = {g["gate"]: g for g in report["checklist"]}
    assert by_gate["checkpoint_provenance"]["status"] == "PASS"
    assert by_gate["simulator_isolation_fresh"]["status"] == "PASS"
    assert by_gate["blind_external_audit"]["status"] == "SKIPPED"
    assert report["verdict"] == "INCOMPLETE"
    assert len(report["checkpoint"]["sha256"]) == 64
    assert len(report["checkpoint"]["canonical_tensor_sha256"]) == 64
    assert report["baseline_comparison"]["baseline_name"] == "AIO M.2.30M.OmniPlan"
    assert report["recorded_audit"]["closed_loop_valid"] is False
    assert set(report["m4_eval"]["pillars"].keys()) == set(CANONICAL_PILLARS)

    gate_names = set(by_gate.keys())
    assert {
        "checkpoint_provenance",
        "simulator_isolation_fresh",
        "m4_hard_safety",
        "m4_single_loop_vs_pi",
        "m4_history_adaptation",
        "m4_tail_stability",
        "blind_external_audit",
        "recorded_data_diagnostic",
        "baseline_comparison",
    }.issubset(gate_names)

    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. Go/No-Go Gate Checklist" in md_text
    assert "## 2. Failures, Regressions & Tail Risks" in md_text
    assert "## 3. 6-Pillar × 8-Metric M.4 Industrial Benchmark" in md_text
    assert "## 6. Offline Recorded-Data Diagnostic (Non-Blocking)" in md_text
    assert "AIO M.2.30M.OmniPlan" in md_text
