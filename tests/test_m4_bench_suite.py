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
    REQUIRED_HFLASH_FROZEN_TRACKS,
    REQUIRED_METRICS,
    build_parser,
    main as bench_main,
    run_release_audit,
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


def test_bench_suite_eval_delay_choice_recent_and_archive(tmp_path: Path) -> None:
    """Issue #416: `eval` runs `delay_choice_recent` & `delay_choice_archive` with cum_gain & oracle comparators."""
    ckpt = _save_tiny_ckpt(tmp_path / "dc" / "actor.pt", seed=41, window=32, archive=1)
    ev_out = tmp_path / "eval_dc"
    rc = bench_main(
        [
            "eval",
            "--actor",
            str(ckpt),
            "--out",
            str(ev_out),
            "--pair-n",
            "2",
            "--pair-steps",
            "48",
            "--only",
            "delay_choice_recent,delay_choice_archive",
            "--skip-latency",
        ]
    )
    assert rc == 0
    data = json.loads((ev_out / "bench.json").read_text(encoding="utf-8"))
    _assert_all_finite_json(data)
    for cname in ("delay_choice_recent", "delay_choice_archive"):
        dc = data["paired"][cname]
        assert dc["task"] == "delay_choice"
        assert dc["lag_pair"] == [1, 14]
        assert dc["baselines"]["cum_gain_max_right_minus_wrong"] == 0.0
        assert dc["baselines"]["oracle_delay_upper"]["J"] < dc["baselines"]["cum_gain_right"]["J"] * 0.40
        assert "J_right_minus_cum_gain" in dc and "J_right_minus_oracle" in dc
        assert "mv1_separation_gap" in dc["views"]["right"]


def test_bench_suite_handover_audit_smoke(tmp_path: Path) -> None:
    """Issues #420 & #423: `handover-audit` covers CompressedAirHeaderPlant (3x3), ColinearOutageRig, DelayChoiceRig, and SamePlantRateRig."""
    ckpt = _save_tiny_ckpt(tmp_path / "ho" / "actor.pt", seed=42, window=32, archive=1)
    ho_out = tmp_path / "ho_report"
    rc = bench_main(
        [
            "handover-audit",
            "--actor",
            str(ckpt),
            "--out",
            str(ho_out),
            "--b",
            "2",
            "--steps",
            "16",
            "--z",
            "2",
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    json_path = ho_out / "handover_audit.json"
    md_path = ho_out / "handover_audit.md"
    assert json_path.is_file() and md_path.is_file()

    rep = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_all_finite_json(rep)
    ov = rep["overall"]
    for key in (
        "n_orders",
        "delivered_pct",
        "rejected_or_handback_pct",
        "autonomous_ticks_pct",
        "hard_viol_trips",
        "J_full_shift",
        "tail10",
        "travel",
        "econ_delta",
    ):
        assert key in ov
    assert set(ov["comparators"].keys()) == {
        "keep_old_controller",
        "dev_tuned_PI",
        "site_tuned_ref",
        "hold",
        "fast_suffix_only",
    }
    assert len(rep["compressed_air_header"]) == 9
    assert set(rep["colinear_outage"].keys()) >= {"indistinguishable", "independent_probe", "wrong", "J_probe_minus_wrong"}
    assert set(rep["delay_choice"].keys()) == {"recent", "archive"}
    assert set(rep["same_plant_multi_rate"].keys()) == {"econ_dispatch_quiet", "econ_dispatch_shared_trace", "delayed_lab_quiet"}
    assert rep["same_plant_multi_rate"]["econ_dispatch_quiet"]["zero_action_hold_J_total_diff"] < 1e-4
    assert rep["same_plant_multi_rate"]["delayed_lab_quiet"]["zero_action_hold_J_total_diff"] < 1e-4


def test_release_audit_candidate_isolation_and_manifest_completeness(tmp_path: Path) -> None:
    """Issue #422: Repro A (candidate isolation vs --extra-ckpts) and Repro B (zero false PASS on empty/partial exam)."""
    torch.manual_seed(1)
    cfg = M4Config(size="tiny", window=64, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)

    # Repro A: candidate A trips 3/32 (9.375% > 5% -> FAIL / NO_GO); adding passive --extra-ckpts B MUST NOT dilute it!
    ck_a = tmp_path / "candidate_a.pt"
    ck_b = tmp_path / "extra_b.pt"
    net = DirectPolicy(cfg)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.out[0].bias[0] = 1.0
        net.out[-1].weight[0, 0] = -10.0
        torch.save({"config": cfg.to_dict(), "policy": net.state_dict()}, ck_a)
        net.out[-1].weight[0, 0] = 0.0
        torch.save({"config": cfg.to_dict(), "policy": net.state_dict()}, ck_b)

    for tag, extra in (("alone", []), ("with_extra", ["--extra-ckpts", str(ck_b)])):
        args = build_parser().parse_args(
            [
                "release-audit",
                "--ckpt",
                str(ck_a),
                "--out-dir",
                str(tmp_path / f"repro_a_{tag}"),
                "--device",
                "cpu",
                "--eval-only",
                "econ_dispatch",
                "--eval-b",
                "32",
                "--eval-steps",
                "80",
                "--skip-pi",
                "--skip-latency",
            ]
            + extra
        )
        rep_a = run_release_audit(args)
        _assert_all_finite_json(rep_a)
        g_safe = next(g for g in rep_a["checklist"] if g["gate"] == "m4_hard_safety")
        assert g_safe["status"] == "FAIL", f"Repro A ({tag}): expected FAIL, got {g_safe}"
        assert rep_a["verdict"] == "NO_GO", f"Repro A ({tag}): expected NO_GO, got {rep_a['verdict']}"
        assert g_safe["primary_max_trip_rate"] > 0.05
        if extra:
            assert rep_a["multi_seed_summary"] is not None
            assert rep_a["m4_eval"]["bench"]["econ_dispatch"]["methods"]["actor"]["trip_rate"] < 0.05

    # Repro B: empty/partial exam MUST mark missing gates as MISSING (NEVER PASS!) and list missing items.
    empty_refs = tmp_path / "empty_refs"
    empty_refs.mkdir()
    args_b = build_parser().parse_args(
        [
            "release-audit",
            "--ckpt",
            str(ck_b),
            "--out-dir",
            str(tmp_path / "repro_b"),
            "--device",
            "cpu",
            "--eval-only",
            "pair_delay_recent",
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--skip-pi",
            "--skip-latency",
            "--refs-dir",
            str(empty_refs),
            "--hflash-suites",
            "",
        ]
    )
    rep_b = run_release_audit(args_b)
    _assert_all_finite_json(rep_b)
    by_b = {g["gate"]: g for g in rep_b["checklist"]}
    assert rep_b["verdict"] == "INCOMPLETE"
    for gname in ("m4_hard_safety", "m4_history_adaptation", "m4_tail_stability", "hflash_frozen_bench"):
        assert by_b[gname]["status"] == "MISSING", f"Repro B gate {gname} must be MISSING, got {by_b[gname]}"
        assert by_b[gname].get("missing"), f"Repro B gate {gname} should list missing items"

    # Repro B2: --run-raw-hflash without --refs-dir MUST NOT hide blocking MISSING hflash_frozen_bench!
    args_b2 = build_parser().parse_args(
        [
            "release-audit",
            "--ckpt",
            str(ck_b),
            "--out-dir",
            str(tmp_path / "repro_b2"),
            "--device",
            "cpu",
            "--skip-m4-eval",
            "--run-raw-hflash",
            "--hflash-suites",
            "synth-12x5",
            "--hflash-n",
            "2",
            "--hflash-steps",
            "8",
        ]
    )
    rep_b2 = run_release_audit(args_b2)
    by_b2 = {g["gate"]: g for g in rep_b2["checklist"]}
    assert by_b2["hflash_frozen_bench"]["blocking"] is True
    assert by_b2["hflash_frozen_bench"]["status"] == "MISSING"
    assert set(by_b2["hflash_frozen_bench"]["missing"]) == set(REQUIRED_HFLASH_FROZEN_TRACKS)
    assert by_b2["hflash_raw_bench"]["blocking"] is False
    assert rep_b2["verdict"] == "INCOMPLETE"


def test_issue_426_eval_delay_choice_and_delay_commit_diagnostics(tmp_path: Path) -> None:
    """Issue #426: `eval` reports pre_feedback_separation, FeedbackOnlyDelayBaseline, DelayAwareHeuristic, and DelayCommitRig."""
    ckpt = _save_tiny_ckpt(tmp_path / "dc426" / "actor.pt", seed=43, window=64, archive=1)
    ev_out = tmp_path / "eval_dc426"
    rc = bench_main(
        [
            "eval",
            "--actor",
            str(ckpt),
            "--out",
            str(ev_out),
            "--pair-n",
            "4",
            "--pair-steps",
            "48",
            "--only",
            "delay_choice_recent,delay_choice_archive,delay_commit_recent,delay_commit_archive",
            "--skip-latency",
        ]
    )
    assert rc == 0
    data = json.loads((ev_out / "bench.json").read_text(encoding="utf-8"))
    _assert_all_finite_json(data)

    for cname, exp_task, exp_t_disc in (
        ("delay_choice_recent", "delay_choice", 2),
        ("delay_choice_archive", "delay_choice", 2),
        ("delay_commit_recent", "delay_commit", 7),
        ("delay_commit_archive", "delay_commit", 7),
    ):
        dc = data["paired"][cname]
        assert dc["task"] == exp_task
        assert dc["t_first_disc"] == exp_t_disc
        vr = dc["views"]["right"]
        assert "pre_feedback_separation" in vr and "pre_deadline_backup_alloc" in vr
        assert vr["right_direction"] == vr["pre_deadline_backup_alloc"]
        assert "pre_feedback_swap_delta" in dc and "pre_feedback_flat_delta" in dc
        assert "J_right_minus_feedback_only" in dc and "J_right_minus_delay_aware_heuristic" in dc

        bl = dc["baselines"]
        assert bl["feedback_only_right"]["role"] == "zero_history_post_takeover_feedback_diagnostic"
        assert bl["feedback_only_right"]["pre_feedback_separation"] == 0.0
        assert bl["feedback_only_max_right_minus_wrong"] == 0.0
        assert bl["feedback_only_max_right_minus_flat"] == 0.0
        assert bl["delay_aware_heuristic"]["role"] == "delay_aware_heuristic_not_convex_upper_bound"
        assert bl["delay_aware_heuristic"]["pre_feedback_separation"] == 1.0
        if exp_task == "delay_choice":
            assert bl["feedback_only_right"]["pre_deadline_backup_alloc"] == 1.0
        else:
            # On DelayCommitRig, history-aware DelayAwareHeuristic dramatically beats FeedbackOnlyDelayBaseline!
            assert bl["delay_aware_heuristic"]["J"] < bl["feedback_only_right"]["J"] * 0.70


def test_issue_426_427_handover_audit_paired_grid_honest_bounds_and_delay_commit(tmp_path: Path) -> None:
    """Issues #426 & #427: paired exogenous grid across 9 cells, honest load profiles/bounds, and delay_commit in handover-audit."""
    ckpt = _save_tiny_ckpt(tmp_path / "ho427" / "actor.pt", seed=44, window=64, archive=1)
    ho_out = tmp_path / "ho427_report"
    rc = bench_main(
        [
            "handover-audit",
            "--actor",
            str(ckpt),
            "--out",
            str(ho_out),
            "--b",
            "4",
            "--steps",
            "24",
            "--z",
            "2",
            "--pair-n",
            "4",
            "--pair-steps",
            "48",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rep = json.loads((ho_out / "handover_audit.json").read_text(encoding="utf-8"))
    _assert_all_finite_json(rep)

    # 1. All 9 cells of the 3 auth x 3 prior CompressedAirHeaderPlant grid share the EXACT same exogenous seed!
    air = rep["compressed_air_header"]
    assert len(air) == 9
    seeds = {cell["exogenous_seed"] for cell in air.values()}
    assert len(seeds) == 1 and next(iter(seeds)) == rep["overall"]["paired_exogenous_seed"]
    for cell in air.values():
        assert cell["load_profile"] == "nominal"
        assert cell["bound_status"] in ("witnessed_feasible", "proven_infeasible", "unproven")
        assert cell["bound_status"] != "proven_infeasible"
        assert "hard_limit_satisfied" in cell and "last4_inband" in cell

    # 2. Honest load profiles & analytical supply-vs-demand+inventory bound status (NEVER unverified infeasibility).
    lpp = rep["load_profile_probe"]
    assert set(lpp.keys()) == {"nominal", "high_freq_oscillation", "high_load_surge"}
    probe_seeds = {v["exogenous_seed"] for v in lpp.values()}
    assert len(probe_seeds) == 1
    for pname, pv in lpp.items():
        assert pv["load_profile"] == pname
        assert pv["bound_status"] in ("witnessed_feasible", "proven_infeasible", "unproven")
        assert pv["bound_status"] != "proven_infeasible"
        assert pv["bound_status_counts"]["proven_infeasible"] == 0
        assert "hard_limit_satisfied" in pv and "hard_limit_satisfied_legacy" in pv
        assert "last4_inband" in pv and "last4_inband_legacy" in pv
        assert "inner_sp_comparison" in pv
    assert lpp["nominal"]["bound_status"] == "witnessed_feasible"
    assert lpp["high_freq_oscillation"]["bound_status"] == "witnessed_feasible"

    # 3. DelayChoiceRig & DelayCommitRig both wired into handover-audit with pre-feedback diagnostics!
    for key_rig, exp_t_disc in (("delay_choice", 2), ("delay_commit", 7)):
        assert set(rep[key_rig].keys()) == {"recent", "archive"}
        for wk in ("recent", "archive"):
            entry = rep[key_rig][wk]
            assert entry["t_first_disc"] == exp_t_disc
            assert "pre_feedback_separation" in entry["views"]["right"]
            assert "pre_deadline_backup_alloc" in entry["views"]["right"]
            assert "pre_feedback_swap_delta" in entry and "pre_feedback_flat_delta" in entry
            fb = entry["baselines"]["feedback_only"]
            dh = entry["baselines"]["delay_aware_heuristic"]
            assert fb["role"] == "zero_history_post_takeover_feedback_diagnostic"
            assert fb["pre_feedback_separation"] == 0.0
            assert fb["max_right_minus_wrong"] == 0.0 and fb["max_right_minus_flat"] == 0.0
            assert dh["role"] == "delay_aware_heuristic_not_convex_upper_bound"
            assert dh["pre_feedback_separation"] == 1.0
            if key_rig == "delay_commit":
                assert dh["J"] < fb["J"] * 0.70


def test_issue_434_no_archive_k0_comparator_and_counterexample(tmp_path: Path) -> None:
    """#434: Archive audits in both `eval` and `handover-audit` must include K=0 (`no_archive`)
    side-by-side with `right`, `wrong`, `flat`, and `fast_suffix_only`, catching cases where
    true archive beats wrong/flat/fast_suffix_only while still losing to K=0 (`no_archive`).
    """
    import dataclasses

    from aio.m4.bench_suite import _audit_delay_rig_handover, build_parser, run_eval
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import DelayCommitRig

    torch.set_num_threads(1)
    # Exact #434 counterexample policy: tiny, window=128, archive=1, deadband=0.0, seed=9
    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, deadband=0.0, archive=1)
    torch.manual_seed(9)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.out[-1].weight.normal_(0.0, 0.2)

    # 1) Verify across the exact 4 seeds (20314, 50144, 40809, 7759) that handover audit's
    # `no_archive` (K=0) arm catches `right` beating wrong/flat/fast_suffix_only while losing to K=0!
    wins_vs_k0 = 0
    wins_vs_wrong = 0
    wins_vs_flat = 0
    wins_vs_fast = 0
    total_pairs = 0
    for s in (20314, 50144, 40809, 7759):
        res = _audit_delay_rig_handover(
            DelayCommitRig, net, cfg, pair_n=16, pair_steps=48, seed_recent=s, seed_archive=s, dev="cpu", amp=False
        )
        arc = res["archive"]
        assert set(arc["views"].keys()) == {"right", "wrong", "flat", "no_archive", "fast_suffix_only"}
        assert "J_right_minus_no_archive" in arc
        assert "J_right_minus_fast_suffix_only" in arc
        assert "J_flat_minus_no_archive" in arc
        assert "pre_feedback_no_archive_delta" in arc
        assert "archive_utility" in arc
        assert arc["baselines"]["no_archive_J"] == arc["views"]["no_archive"]["J_full_shift"]
        wins_vs_k0 += arc["right_wins_vs_no_archive"]["wins"]
        total_pairs += arc["right_wins_vs_no_archive"]["n_pairs"]
        if arc["J_right_minus_wrong"]["delta"] < -1e-6:
            wins_vs_wrong += 1
        if arc["J_right_minus_flat"]["delta"] < -1e-6:
            wins_vs_flat += 1
        if arc["J_right_minus_fast_suffix_only"]["delta"] < -1e-6:
            wins_vs_fast += 1
    assert total_pairs == 64
    assert wins_vs_wrong == 4 and wins_vs_flat == 4 and wins_vs_fast == 4
    assert wins_vs_k0 == 0, f"Expected K=0 counterexample to reveal 0/64 archive wins, got {wins_vs_k0}/64"

    # 2) Verify `eval` CLI exposes `no_archive` & `archive_utility` on both PairRig archive and DelayCommitRig archive.
    ck = tmp_path / "seed9.pt"
    torch.save(dict(config=dataclasses.asdict(cfg), policy=net.state_dict()), ck)
    out_dir = tmp_path / "eval_out"
    args = build_parser().parse_args([
        "eval", "--actor", str(ck), "--out", str(out_dir), "--device", "cpu",
        "--only", "pair_sign_archive,delay_commit_archive",
        "--pair-n", "4", "--pair-steps", "48", "--skip-pi", "--skip-latency",
    ])
    rep = run_eval(args)
    paired = rep["paired"]
    for cname in ("pair_sign_archive", "delay_commit_archive"):
        c = paired[cname]
        assert "no_archive" in c["views"] and "fast_suffix_only" in c["views"]
        assert "J_right_minus_no_archive" in c and "primary_J_right_minus_no_archive" in c
        assert "J_flat_minus_no_archive" in c and "right_wins_vs_no_archive" in c
    assert "archive_utility" in paired["delay_commit_archive"]
    assert "pre_feedback_no_archive_delta" in paired["delay_commit_archive"]


def test_issue_439_release_audit_paired_manifest_and_exact_family_risk_counts(tmp_path: Path) -> None:
    """#439: delay_commit_recent/archive must be classified under required paired cases (never
    missing closed-loop cases), all required paired views & finiteness must be verified, and
    m4_family_risk_budget must accumulate EXACT per-case unit & event integers (never nominal
    eval_b), report Clopper-Pearson 95% upper bound, and reject zero-sample / non-finite families.
    """
    import contextlib
    import dataclasses
    import io

    from aio.m4.bench_suite import build_parser, run_release_audit
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.rl import check_family_risk_budgets, clopper_pearson_upper

    torch.manual_seed(1)
    torch.set_num_threads(1)
    cfg = M4Config(size="tiny", window=128, archive=1)
    ck = tmp_path / "tiny.pt"
    torch.save(dict(config=dataclasses.asdict(cfg), policy=DirectPolicy(cfg).state_dict()), ck)
    args = build_parser().parse_args([
        "release-audit", "--ckpt", str(ck), "--out-dir", str(tmp_path / "audit"), "--device", "cpu",
        "--eval-b", "16", "--eval-b-large", "8", "--eval-steps", "64",
        "--pair-n", "16", "--pair-steps", "32",
        "--skip-pi", "--skip-latency", "--refs-dir", str(tmp_path), "--hflash-suites", "",
    ])
    with contextlib.redirect_stdout(io.StringIO()):
        r = run_release_audit(args)

    want_cl = set(r["manifest"]["required_closed_loop_cases"])
    got_cl = set(r["m4_eval"]["bench"])
    assert want_cl == got_cl, f"Missing closed-loop cases: {sorted(want_cl - got_cl)}"
    assert "delay_commit_recent" not in want_cl and "delay_commit_archive" not in want_cl
    assert set(r["manifest"]["required_delay_commit_cases"]) == {"delay_commit_recent", "delay_commit_archive"}
    got_pairs = {k for k, v in r["m4_eval"]["paired"].items() if "views" in v}
    assert set(r["manifest"]["required_paired_cases"]) <= got_pairs

    by_gate = {g["gate"]: g for g in r["checklist"]}
    assert by_gate["m4_hard_safety"]["missing"] == []
    assert by_gate["m4_history_adaptation"]["missing"] == []
    assert by_gate["m4_family_risk_budget"]["missing"] == []

    # MIMO executed 16+16+16+8 = 56 units (NOT 64!)
    mimo = by_gate["m4_family_risk_budget"]["families"]["mimo"]
    assert mimo["n_started_live"] == 56
    assert abs(mimo["ci95_upper_bound"] - (1.0 - 0.05 ** (1.0 / 56.0))) < 1e-5
    assert "macro_mean_rate" in mimo

    # Exact #439 arithmetic examples (4/160 = 2.50% FAIL vs 4/216 = 1.85% PASS) + 0-sample + NaN
    c1 = check_family_risk_budgets({"mimo": dict(n_started_live=160, events_process_trip=4, events_numeric_fail=0)})
    assert not c1["passed"] and c1["families"]["mimo"]["status"] == "FAIL"
    c2 = check_family_risk_budgets({"mimo": dict(n_started_live=216, events_process_trip=4, events_numeric_fail=0)})
    assert c2["passed"] and c2["families"]["mimo"]["status"] == "PASS"
    c0 = check_family_risk_budgets({"mimo": dict(n_started_live=0, events_process_trip=0, events_numeric_fail=0)})
    assert not c0["passed"] and c0["missing_families"] == ["mimo"] and c0["families"]["mimo"]["status"] == "MISSING"
    cn = check_family_risk_budgets({"mimo": dict(n_started_live=16, events_process_trip=0, events_numeric_fail=0, all_finite=False)})
    assert not cn["passed"] and cn["failed_families"] == ["mimo"] and cn["families"]["mimo"]["status"] == "FAIL"
    assert abs(clopper_pearson_upper(0, 16, 0.95) - (1.0 - 0.05 ** (1.0 / 16.0))) < 1e-12


def test_issue_446_order_swap_counterfactual_audit() -> None:
    """#446: verify counterfactual order-swap billing audit distinguishes target-blind limit guard
    (exact 0.0 order-swap gain) from target-following PI (positive gain), preserves exact initial
    state across prior='full' vs 'mixed', and runs cleanly on DirectPolicy without billing leakage.
    """
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import order_swap_audit

    torch.set_num_threads(1)
    torch.manual_seed(17)
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, r_dim=32)
    net = DirectPolicy(cfg).eval()
    res = order_swap_audit(
        cfg,
        net=net,
        domains=("thermal", "header", "hx", "utility", "quality"),
        priors=("full", "mixed"),
        b=2,
        steps=32,
        seed_offsets=(0,),
        use_dev_cases=True,
        device="cpu",
        amp=False,
    )
    assert res["priors"] == ["full", "mixed"]
    for pr in ("full", "mixed"):
        r = res["results"][pr]
        # Target-blind rules MUST have exact 0.0 counterfactual order-swap gain (0 pos, 0 neg, all zero)
        for blind_rule in ("hold", "edge85"):
            assert r[blind_rule]["order_swap_gain"] == 0.0
            assert r[blind_rule]["pos_n"] == 0
            assert r[blind_rule]["neg_n"] == 0
            assert r[blind_rule]["zero_n"] == r[blind_rule]["n"]
        # Target-following PI must register strictly positive order-swap gain on full prior
        if pr == "full":
            assert r["pi"]["order_swap_gain"] > 0.0
            assert r["pi"]["pos_n"] > r["pi"]["neg_n"]
        # Candidate neural policy ran cleanly with finite metrics and both Hold/PI 2x2 tables
        cand = r["candidate"]
        assert math.isfinite(cand["J_A"])
        assert math.isfinite(cand["order_swap_gain"])
        assert cand["vs_hold"]["rescued"] + cand["vs_hold"]["new_fail"] + cand["vs_hold"]["both_fail"] + cand["vs_hold"]["both_surv"] == cand["n"]
        assert cand["vs_pi"]["rescued"] + cand["vs_pi"]["new_fail"] + cand["vs_pi"]["both_fail"] + cand["vs_pi"]["both_surv"] == cand["n"]


def test_issue_448_public_spec_tolerance_delivery_and_recovery() -> None:
    """#448: verify legacy 0.15 and public spec-tolerance delivery metrics coexist cleanly without
    breaking digest()'s 21 finite tensors, agree identically across roll+digest_spec_delivery,
    rollout_baseline, and order_swap_audit, separate all-CV simultaneous delivery from channel
    average, and never average T sentinels.
    """
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import (
        DEV_CASE_MAP,
        ORDER_SWAP_DEV_OFFSETS,
        BumplessPI,
        make_eval_env,
        order_swap_audit,
        rollout_baseline,
    )
    from aio.m4.rl import digest, digest_spec_delivery, roll, summarize_spec_delivery

    torch.set_num_threads(1)
    cfg = M4Config(size="tiny", window=128, archive=1)
    net = DirectPolicy(cfg).eval()
    case = DEV_CASE_MAP["utility_tree_7z_stress"]
    off = ORDER_SWAP_DEV_OFFSETS[0]

    env_a = make_eval_env(cfg, case, b=16, steps=192, seed=case.seed + off, device="cpu")
    env_b = make_eval_env(cfg, case, b=16, steps=192, seed=case.seed + off, device="cpu")

    ep = roll(net, env_a, 192, 1, 9001, 0.0, baseline=BumplessPI(0.42, 0.09))
    dig = digest(ep)
    sdig = digest_spec_delivery(ep)
    rb = rollout_baseline(env_b, BumplessPI(0.42, 0.09))

    # Legacy digest & rollout_baseline remain strictly finite and identical
    assert len(dig) == 21 and all(torch.isfinite(v).all() for v in dig.values())
    for k in ("J", "in_band", "recovery_steps", "travel", "trip"):
        assert torch.equal(dig[k], rb[k]), f"Mismatch between digest and rollout_baseline on {k}"
    assert torch.equal(dig["in_band"], sdig["in_band_015"])

    # Utility zones have tol=0.30 > 0.15 so spec_in_band strictly exceeds legacy in_band_015
    assert float(sdig["spec_in_band"].mean()) > float(sdig["in_band_015"].mean()) + 0.05
    # Simultaneous all-CV fraction can never exceed per-channel average
    assert (sdig["spec_all_in_band"] <= sdig["spec_in_band"] + 1e-12).all()
    # Unrecovered episodes have NaN in spec_recovery_steps (no T=192 sentinel)
    rec_mask = sdig["spec_recovered"] > 0.5
    assert torch.isfinite(sdig["spec_recovery_steps"][rec_mask]).all()
    assert torch.isnan(sdig["spec_recovery_steps"][~rec_mask]).all()

    sd = summarize_spec_delivery(ep)
    assert sd["n_total"] == 16
    assert sd["n_failed"] + sd["n_recovered"] + sd["n_unrecovered_live"] == 16
    assert sd["spec_in_band_mean"] > sd["in_band_015_mean"]

    # Order-swap audit agrees identically on order-A spec-tolerance metrics
    os_res = order_swap_audit(
        cfg,
        domains=("utility",),
        priors=("full",),
        b=16,
        steps=192,
        seed_offsets=(off,),
        use_dev_cases=True,
        device="cpu",
    )["results"]["full"]["pi"]
    assert abs(os_res["in_band_015_A"] - float(sdig["in_band_015"].mean())) < 1e-4
    assert abs(os_res["spec_in_band_A"] - float(sdig["spec_in_band"].mean())) < 1e-4
    assert abs(os_res["spec_all_in_band_A"] - float(sdig["spec_all_in_band"].mean())) < 1e-4
    assert os_res["spec_any4_after_switch_n"] == sd["spec_any4_after_switch_n"]
    assert os_res["spec_last4_n"] == sd["spec_last4_in_band_n"]
    assert os_res["spec_recovered_n"] == sd["n_recovered"]
    assert os_res["spec_unrecovered_live_n"] == sd["n_unrecovered_live"]


def test_issue_450_seed_split_isolation_ledger_and_disjointness_audit(tmp_path: Path) -> None:
    """#450: verify hard DEV/EVAL seed-band enforcement, explicit 352-position exposure ledger,
    disjoint DEV selection manifest, and resolved-seed intersection audit.
    """
    import pytest
    from aio.m4.core import M4Config
    from aio.m4.eval_envs import (
        DEV_CASE_MAP,
        EVAL_CASE_MAP,
        M4_DEV_SEED_BASE,
        M4_EVAL_SEED_BASE,
        ORDER_SWAP_DEV_OFFSETS,
        assert_seed_split,
        audit_seed_disjointness,
        build_disjoint_dev_selection_manifest,
        build_exposed_m4_eval_ledger,
        classify_seed_band,
        make_eval_env,
    )

    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1)
    assert classify_seed_band(M4_DEV_SEED_BASE) == "dev"
    assert classify_seed_band(M4_EVAL_SEED_BASE) == "eval"

    # make_eval_env(..., split="dev") resolves string name strictly from DEV_CASE_MAP
    env_dev = make_eval_env(cfg, "single", b=2, steps=8, device="cpu", split="dev")
    assert env_dev is not None
    # Passing an EVAL seed with split="dev" MUST raise immediately
    with pytest.raises(ValueError, match="Seed split violation"):
        make_eval_env(cfg, EVAL_CASE_MAP["single"], b=2, steps=8, device="cpu", split="dev")
    # Passing a DEV seed with split="eval" MUST raise immediately
    with pytest.raises(ValueError, match="Seed split violation"):
        make_eval_env(cfg, DEV_CASE_MAP["single"], b=2, steps=8, device="cpu", split="eval")

    # Exposure ledger accounts for exact 352 independent exposed EVAL_CASES base positions (11 x 32)
    # and explicitly tracks the 5 mixed-prior rows with independent_base_positions=0 (reuses_base_seed=True).
    ledger = build_exposed_m4_eval_ledger()
    exposed_eval = [e for e in ledger if e["seed_band"] == "eval"]
    exposed_eval_indep = [e for e in exposed_eval if not e["reuses_base_seed"]]
    exposed_eval_mixed = [e for e in exposed_eval if e["reuses_base_seed"]]
    assert len(exposed_eval_indep) == 11
    assert len(exposed_eval_mixed) == 5
    assert sum(int(e["independent_base_positions"]) for e in exposed_eval) == 352
    assert all(int(e["independent_base_positions"]) == 0 for e in exposed_eval_mixed)
    assert all(len(str(e["config_fingerprint"])) == 64 for e in ledger)

    # Pre-registered disjoint DEV selection manifest is 100% inside DEV band and disjoint from
    # dev-val (offset 0), ORDER_SWAP_DEV_OFFSETS, and all EVAL_CASES!
    dev_sel = build_disjoint_dev_selection_manifest()
    assert len(dev_sel) == 15
    assert all(len(str(e["config_fingerprint"])) == 64 for e in dev_sel)
    for e in dev_sel:
        assert_seed_split(int(e["seed"]), "dev")
    dev_sel_keys = {(e["name"], int(e["seed"])) for e in dev_sel}
    dev_val_keys = {(c.name, int(c.seed)) for c in DEV_CASE_MAP.values()}
    os_dev_keys = {
        (f"{d}_tree_7z_stress", int(DEV_CASE_MAP[f"{d}_tree_7z_stress"].seed) + off)
        for d in ("thermal", "header", "hx", "utility", "quality")
        for off in ORDER_SWAP_DEV_OFFSETS
    }
    eval_keys = {(c.name, int(c.seed)) for c in EVAL_CASE_MAP.values()}
    assert dev_sel_keys.isdisjoint(dev_val_keys)
    assert dev_sel_keys.isdisjoint(os_dev_keys)
    assert dev_sel_keys.isdisjoint(eval_keys)

    # Disjointness audit detects exact 11 exposed EVAL_CASES overlapping standard EVAL_CASES,
    # and also catches raw numeric seed reuse even if a case is renamed.
    aud_overlap = audit_seed_disjointness(
        dev_sel,
        ledger,
        [dict(name=c.name, seed=int(c.seed)) for c in EVAL_CASE_MAP.values()],
    )
    assert aud_overlap["passed"] is False
    assert len(aud_overlap["regression_vs_final_overlap"]) == 11
    assert len(aud_overlap["regression_vs_final_seed_overlap"]) == 11
    assert len(aud_overlap["dev_vs_final_overlap"]) == 0

    aud_alias = audit_seed_disjointness(
        dev_sel,
        ledger,
        [dict(name="renamed_single_alias", seed=int(EVAL_CASE_MAP["single"].seed))],
    )
    assert aud_alias["passed"] is False
    assert int(EVAL_CASE_MAP["single"].seed) in aud_alias["regression_vs_final_seed_overlap"]

    # A fresh independent final-eval draw (e.g. offset +50_000_000 in EVAL band) passes cleanly
    fresh_final = [dict(name=c.name, seed=int(c.seed) + 50_000_000) for c in EVAL_CASE_MAP.values()]
    aud_clean = audit_seed_disjointness(dev_sel, ledger, fresh_final)
    assert aud_clean["passed"] is True
    assert aud_clean["regression_vs_final_overlap"] == []
    assert aud_clean["regression_vs_final_seed_overlap"] == []
    assert aud_clean["dev_vs_final_overlap"] == []
    assert aud_clean["dev_vs_final_seed_overlap"] == []

    # Verify CLI `bench_suite eval --eval-seed-offset 50000000` records shifted resolved_eval_seeds
    # strictly in EVAL band with zero overlap against the viewed exposure ledger.
    ckpt = _save_tiny_ckpt(tmp_path / "iso_actor.pt", seed=77, window=32, archive=1)
    ev_out = tmp_path / "eval_fresh"
    rc = bench_main(
        [
            "eval",
            "--actor",
            str(ckpt),
            "--out",
            str(ev_out),
            "--only",
            "single",
            "--eval-seed-offset",
            "50000000",
            "--b",
            "2",
            "--steps",
            "8",
            "--skip-pi",
            "--skip-latency",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rep = json.loads((ev_out / "bench.json").read_text(encoding="utf-8"))
    assert rep["eval_seed_offset"] == 50_000_000
    assert rep["resolved_eval_seeds"] == [
        dict(name="single", family="field", seed=int(EVAL_CASE_MAP["single"].seed) + 50_000_000)
    ]
    assert audit_seed_disjointness(dev_sel, ledger, rep["resolved_eval_seeds"])["passed"] is True


def test_issue_452_paired_sign_per_side_gating_and_symmetry_audit(tmp_path: Path) -> None:
    """#452: verify per-side +gain/-gain delivery stats, physical MV/CV sign-flip equivariance,
    and bilateral release-audit gating rejecting one-sided / zero-recovery shortcuts.
    """
    from aio.m4.core import M4Config
    from aio.m4.eval_envs import sign_symmetry_audit

    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=1)

    def _make_ctl(two_sided: bool, scale: float):
        def _factory():
            def _act(env, tick: int) -> torch.Tensor:
                hist = env.archive[:, 0] if env.archive is not None else env.hist
                s = (hist[:, :, 0, 0].sum(1) * hist[:, :, 1, 0].sum(1)).sign()
                s = torch.where(env.prior[:, 0, 0, 2] > 0.5, env.prior[:, 0, 0, 1], s)
                if not two_sided:
                    s = s.clamp_min(0.0)
                goal = scale * env.snap[:, 0, 3] * s
                a = torch.zeros_like(env.mob)
                a[:, 0] = ((goal - env.snap[:, 1, 0]) / env.spec[:, 1, 2]).clamp(-1.0, 1.0)
                return a
            return _act
        return _factory

    # 1) One-sided degenerate policy (+gain moves slightly, -gain sits idle)
    res_one = sign_symmetry_audit(
        cfg,
        baseline_factory=_make_ctl(False, 0.12),
        where_list=("recent", "archive"),
        views=("right", "flat", "wrong"),
        n_pairs=8,
        steps=32,
        seed_offset=12078043,
        split="dev",
        device="cpu",
    )
    for cname in ("pair_sign_recent", "pair_sign_archive"):
        r_ps = res_one["cases"][cname]["views"]["right"]["per_side"]
        r_sym = res_one["cases"][cname]["views"]["right"]["symmetry"]
        assert r_ps["first_tick_dir_pos"] == 1.0
        assert r_ps["first_tick_dir_neg"] == 0.0
        assert r_ps["both_sides_first_tick_dir_rate"] == 0.0
        assert r_ps["ever_moved_neg_rate"] == 0.0
        assert r_ps["end4_in_band_both_rate"] == 0.0
        assert r_ps["both_sides_benefit_vs_flat_rate"] == 0.0
        # Physical MV/CV sign-flip breaks equivariance dramatically for a one-sided policy
        assert r_sym["mv_flip"]["max_abs_a0_diff"] > 0.1
        assert r_sym["cv_flip"]["max_abs_a0_diff"] > 0.1

    # 2) Symmetric two-sided delivering policy passes both sides + exact physical equivariance
    res_sym = sign_symmetry_audit(
        cfg,
        baseline_factory=_make_ctl(True, 1.0),
        where_list=("recent", "archive"),
        views=("right", "flat", "wrong"),
        n_pairs=8,
        steps=48,
        seed_offset=12078043,
        split="dev",
        device="cpu",
    )
    for cname in ("pair_sign_recent", "pair_sign_archive"):
        r_ps = res_sym["cases"][cname]["views"]["right"]["per_side"]
        r_sym = res_sym["cases"][cname]["views"]["right"]["symmetry"]
        assert r_ps["both_sides_first_tick_dir_rate"] == 1.0
        assert r_ps["ever_moved_both_rate"] == 1.0
        assert r_ps["end4_in_band_both_rate"] == 1.0
        assert r_ps["both_sides_benefit_vs_flat_rate"] == 1.0
        assert r_sym["mv_flip"]["max_abs_a0_diff"] <= 1e-6
        assert r_sym["mv_flip"]["max_abs_J_diff"] <= 1e-6
        assert r_sym["mv_flip"]["end4_in_band_exact_match_rate"] == 1.0
        assert r_sym["cv_flip"]["max_abs_a0_diff"] <= 1e-6
        assert r_sym["cv_flip"]["max_abs_J_diff"] <= 1e-6
        assert r_sym["cv_flip"]["end4_in_band_exact_match_rate"] == 1.0

    # 3) Verify `bench_suite eval` emits all #452 per-side paired fields & `sign-symmetry` CLI runs
    ckpt = _save_tiny_ckpt(tmp_path / "sym_actor.pt", seed=91, window=32, archive=1)
    ev_out = tmp_path / "eval_452"
    rc = bench_main(
        [
            "eval",
            "--actor",
            str(ckpt),
            "--out",
            str(ev_out),
            "--only",
            "pair_sign_recent",
            "--pair-n",
            "4",
            "--pair-steps",
            "16",
            "--skip-pi",
            "--skip-latency",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rep = json.loads((ev_out / "bench.json").read_text(encoding="utf-8"))
    pe = rep["paired"]["pair_sign_recent"]
    assert "primary_J_pos_right_minus_flat" in pe
    assert "primary_J_neg_right_minus_flat" in pe
    assert "primary_both_sides_benefit_vs_flat_rate" in pe
    rv = pe["views"]["right"]
    for req_k in (
        "J_pos",
        "J_neg",
        "primary_both_sides_first_tick_dir_rate",
        "primary_ever_moved_pos_rate",
        "primary_ever_moved_neg_rate",
        "primary_end4_in_band_pos_rate",
        "primary_end4_in_band_neg_rate",
        "primary_end4_in_band_both_rate",
    ):
        assert req_k in rv

    ss_out = tmp_path / "sign_sym.json"
    rc_ss = bench_main(
        [
            "sign-symmetry",
            "--actor",
            str(ckpt),
            "--n-pairs",
            "4",
            "--steps",
            "16",
            "--split",
            "dev",
            "--out",
            str(ss_out),
            "--device",
            "cpu",
        ]
    )
    assert rc_ss == 0
    ss_rep = json.loads(ss_out.read_text(encoding="utf-8"))
    assert ss_rep["audit_version"] == "m4-sign-symmetry-v1"
    assert "pair_sign_recent" in ss_rep["cases"]


def test_issue_453_dv_fast_path_all_8_phases_batch_independence_and_handoff_dv() -> None:
    """#453: verify narrow read-only DV fast path restores tick-0 DV reachability across all 8
    arrival phases (physical & normalized), maintains strict batchmate independence, blocks
    stale/missing DV leakage, preserves prior[..., 0] = 0, and supports handoff role='dv'.
    """
    import pytest
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import dv_phase_audit
    from aio.m4.handoff import AIO, Channel, Event, manifest

    # 1) Original dv_fast_path=False reproduces exact #453 7/8 blind phases (only phase 0 non-zero)
    torch.manual_seed(871)
    net_off = DirectPolicy(M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, deadband=0.0, dv_fast_path=False)).eval()
    aud_off = dv_phase_audit(net_off, units="physical", ticks=16)
    assert aud_off["n_nonzero_phases"] == 1
    assert all(r["instant_action_gap"] == 0.0 for r in aud_off["per_phase"] if r["phase"] != 0)

    # 2) Narrow read-only DV fast path restores immediate tick-0 DV reachability on ALL 8 phases
    for units in ("physical", "normalized"):
        torch.manual_seed(871)
        net_on = DirectPolicy(M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, deadband=0.0, dv_fast_path=True)).eval()
        aud_on = dv_phase_audit(net_on, units=units, ticks=16)
        assert aud_on["n_nonzero_phases"] == 8, f"Expected 8/8 nonzero phases for {units}, got {aud_on}"
        assert all(r["instant_action_gap"] > 1e-6 for r in aud_on["per_phase"])
        assert aud_on["batchmate_max_abs_diff"] <= 1e-6
        assert aud_on["invalid_dv_action_gap"] == 0.0

    # 3) M4Config round-trip backward compatibility (missing dv_fast_path defaults to False)
    cfg_old = M4Config.from_dict(dict(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1))
    assert cfg_old.dv_fast_path is False
    cfg_new = M4Config.from_dict(dict(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, dv_fast_path=True))
    assert cfg_new.dv_fast_path is True

    # 4) Handoff Channel(role='dv'): read-only, weight=0.0, possible_link=0, no ref, degrades gracefully
    with pytest.raises(ValueError, match="weight=0.0"):
        Channel(name="DV1", units="t/h", role="dv", lo=0.0, hi=100.0, seconds_stale=30.0, center=50.0, half=50.0, step=5.0, weight=1.0)
    with pytest.raises(ValueError, match="zone=True"):
        Channel(name="DV1", units="t/h", role="dv", lo=0.0, hi=100.0, seconds_stale=30.0, center=50.0, half=50.0, step=5.0, weight=0.0, zone=True)

    cv = Channel(name="CV1", units="C", role="cv", lo=0.0, hi=100.0, seconds_stale=30.0, center=50.0, half=50.0, step=2.0, weight=1.0)
    dv = Channel(name="DV1", units="t/h", role="dv", lo=0.0, hi=100.0, seconds_stale=30.0, center=50.0, half=50.0, step=5.0, weight=0.0)
    mv = Channel(name="MV1", units="%", role="direct", lo=0.0, hi=100.0, seconds_stale=30.0, center=50.0, half=50.0, step=5.0, weight=0.02)

    # Reject possible_link=1 on DV row
    with pytest.raises(ValueError, match="possible_link=1"):
        manifest(dict(revision="r1", dt=10.0, fields=[cv, dv, mv], edges=[[[1, 1, 1]], [[1, 1, 1]]]))

    site = dict(revision="r1", dt=10.0, fields=[cv, dv, mv], edges=[[[1, 1, 1]], [[0, 0, 1]]])
    fields, nc, dt_f, spec, prior = manifest(site)
    assert nc == 2
    assert float(spec[1, 3].item()) == 0.0
    assert float(prior[1, 0, 0].item()) == 0.0

    # Between slow refreshes (tick 1 of refresh=8), a fresh DV1 reading changes Session action immediately!
    torch.manual_seed(871)
    net_h = DirectPolicy(M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=0, deadband=0.0, dv_fast_path=True)).eval()
    base_events: list[Event] = []
    for k in range(33):
        t_s = float(k * 10.0)
        base_events.extend(
            [
                Event("CV1", "pv", t_s, t_s, 50.0, True),
                Event("CV1", "ref", t_s, t_s, 50.0, True),
                Event("DV1", "pv", t_s, t_s, 50.0, True),
                Event("MV1", "accepted", t_s, t_s, 50.0, True),
                Event("MV1", "actual", t_s, t_s, 50.0, True),
                Event("MV1", "requested_fraction", t_s, t_s, 0.0, True),
                Event("MV1", "authority", t_s, t_s, 1.0, True),
                Event("MV1", "ack", t_s, t_s, 1.0, True),
            ]
        )
    s_pos = AIO(net_h)
    s_neg = AIO(net_h)
    s_pos.initialize(site_manifest=site, history_events=base_events, start=0.0, n_ticks=33)
    s_neg.initialize(site_manifest=site, history_events=base_events, start=0.0, n_ticks=33)
    # Tick 0 builds slow context (refresh=8); tick 1 (off-refresh phase!) delivers opposing DV readings
    assert s_pos.act(None)["status"] == "SHADOW"
    assert s_neg.act(None)["status"] == "SHADOW"
    t_next = 330.0
    common = [
        Event("CV1", "pv", t_next, t_next, 50.0, True),
        Event("CV1", "ref", t_next, t_next, 50.0, True),
        Event("MV1", "accepted", t_next, t_next, 50.0, True),
        Event("MV1", "actual", t_next, t_next, 50.0, True),
        Event("MV1", "requested_fraction", t_next, t_next, 0.0, True),
        Event("MV1", "authority", t_next, t_next, 1.0, True),
        Event("MV1", "ack", t_next, t_next, 1.0, True),
    ]
    r_pos = s_pos.act(common + [Event("DV1", "pv", t_next, t_next, 75.0, True)], now_s=t_next)
    r_neg = s_neg.act(common + [Event("DV1", "pv", t_next, t_next, 25.0, True)], now_s=t_next)
    assert r_pos["status"] == "SHADOW" and r_neg["status"] == "SHADOW"
    assert abs(r_pos["fraction"][0] - r_neg["fraction"][0]) > 1e-6

    # Missing/stale DV1 degrades gracefully (does NOT block CV1/MV1 control authority!)
    t_stale = 340.0
    r_miss = s_pos.act(
        [
            Event("CV1", "pv", t_stale, t_stale, 50.0, True),
            Event("CV1", "ref", t_stale, t_stale, 50.0, True),
            Event("DV1", "pv", t_stale, t_stale, 75.0, False),
            Event("MV1", "accepted", t_stale, t_stale, 50.0, True),
            Event("MV1", "actual", t_stale, t_stale, 50.0, True),
            Event("MV1", "requested_fraction", t_stale, t_stale, 0.0, True),
            Event("MV1", "authority", t_stale, t_stale, 1.0, True),
            Event("MV1", "ack", t_stale, t_stale, 1.0, True),
        ],
        now_s=t_stale,
    )
    assert r_miss["status"] == "SHADOW"


def test_issue_455_handover_audit_strict_breakdown_and_base_unit_block_bootstrap(tmp_path: Path) -> None:
    """#455: verify handover-audit disaggregates safe_no_event, non-inferior, tied, strict_beat,
    last4_inband, strict_beat&last4, per-base-unit summaries, and base-unit block bootstrap CI95.
    """
    ckpt = _save_tiny_ckpt(tmp_path / "ho455_actor.pt", seed=95, window=32, archive=1)
    ho_out = tmp_path / "handover_455"
    rc = bench_main(
        [
            "handover-audit",
            "--actor",
            str(ckpt),
            "--out",
            str(ho_out),
            "--b",
            "4",
            "--steps",
            "16",
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--seed-offset",
            "1000",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rep = json.loads((ho_out / "handover_audit.json").read_text(encoding="utf-8"))
    ov = rep["overall"]
    assert ov["n_orders"] == 36
    assert ov["n_base_units"] == 4
    assert ov["n_cells_per_base_unit"] == 9
    assert ov["seed_offset"] == 1000
    assert ov["split_role"] == "fresh_unseen_audit"
    # Partition check: strict_beat + tied + strict_worse == safe_no_event
    assert ov["n_strict_beat_legacy"] + ov["n_tied_vs_legacy"] + ov["n_strict_worse_than_legacy"] == ov["n_safe_no_event"]
    assert ov["n_strict_beat_and_last4_inband"] <= min(ov["n_strict_beat_legacy"], ov["n_last4_inband"])
    assert len(ov["per_base_unit"]) == 4
    # Block bootstrap over base units matches overall mean delta exactly
    assert ov["J_vs_legacy"]["delta"] == ov["J_vs_legacy_block"]["delta"]
    assert abs(ov["J_vs_legacy_block"]["delta"] - ov["J_vs_legacy_flat"]["delta"]) < 1e-5
    md_text = (ho_out / "handover_audit.md").read_text(encoding="utf-8")
    assert "Delivery Breakdown (#455)" in md_text
    assert "Base-Unit Block CI95 vs Legacy" in md_text


def test_issue_457_dv_tensor_sanitization_equivalence_and_prior_override_guard() -> None:
    """#457: verify stale/out-of-range/bad-quality DV readings produce exact 0 action delta across
    Event, asof, raw row tensor, raw row+SignalState, initialize history (current/past/early),
    archive chunks, and first_actions — and verify prior_override rejects possible_link=1 on DV.
    """
    import pytest
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.handoff import AIO, Channel, Event, asof, first_actions

    torch.manual_seed(871)
    net = DirectPolicy(
        M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=0, deadband=0.0, dv_fast_path=True)
    ).eval()
    site = dict(
        revision="dev",
        dt=10.0,
        edges=[[[1, 1, 1]], [[0, 0, 1]]],
        fields=[
            Channel("Y", "pct", "cv", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0),
            Channel("D", "pct", "dv", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0, weight=0.0),
            Channel("U", "pct", "direct", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0),
        ],
    )

    def _common(u: float) -> list[Event]:
        return [
            Event(n, k, u, u, v, True)
            for n, k, v in (
                ("Y", "pv", 50.0),
                ("Y", "ref", 50.0),
                ("U", "accepted", 50.0),
                ("U", "actual", 50.0),
                ("U", "requested_fraction", 0.0),
                ("U", "authority", 1.0),
                ("U", "ack", 1.0),
            )
        ]

    hist = sum((_common(10.0 * i) for i in range(33)), []) + [Event("D", "pv", 280.0, 280.0, 50.0, True)]

    def _go(raw_mode: str, val: float, age: float, ok: bool, at: int) -> tuple[str, float]:
        sess = AIO(net)
        sess.initialize(site, hist, start=0.0, n_ticks=33)
        assert sess.act(None)["status"] == "SHADOW"
        for k in range(1, at):
            assert sess.act(_common(320.0 + 10.0 * k), now_s=320.0 + 10.0 * k)["status"] == "SHADOW"
        u = 320.0 + 10.0 * at
        evs = _common(u) + [Event("D", "pv", u - age, u, val, ok)]
        if raw_mode != "events":
            rows, _, st = asof(site, hist + evs, 0.0, 33 + at, return_state=True)
            x = rows[-1].clone()
            if raw_mode in ("row", "row+state"):
                x[1, 0] = x[1, 3] = (val - 50.0) / 50.0
                x[1, 1] = float(ok)
                x[1, 2] = age
            x_before = x.clone()
            r = sess.act(x, now_s=u, state=st[-1] if raw_mode == "row+state" else None)
            # Caller tensor MUST NOT be mutated in place
            assert torch.equal(x, x_before)
        else:
            r = sess.act(evs, now_s=u)
        return r["status"], float(r["fraction"][0])

    for at in (1, 8):
        # Fresh valid DV -> identical nonzero response across all 4 input paths!
        fresh_deltas = []
        for mode in ("events", "asof", "row", "row+state"):
            sp, ap = _go(mode, 75.0, 0.0, True, at)
            sm, am = _go(mode, 25.0, 0.0, True, at)
            assert sp == "SHADOW" and sm == "SHADOW"
            assert abs(ap - am) > 1e-6, f"Expected nonzero fresh DV response for {mode} at tick {at}"
            fresh_deltas.append(ap - am)
        assert max(abs(d - fresh_deltas[0]) for d in fresh_deltas) <= 1e-7

        # Stale (age=40>30), out-of-range (125/-25), or bad-quality (ok=False) -> EXACT 0.0 delta across all 4 paths!
        for age, span, ok in ((40.0, 25.0, True), (0.0, 75.0, True), (0.0, 25.0, False)):
            for mode in ("events", "asof", "row", "row+state"):
                sp, ap = _go(mode, 50.0 + span, age, ok, at)
                sm, am = _go(mode, 50.0 - span, age, ok, at)
                assert sp == "SHADOW" and sm == "SHADOW"
                assert abs(ap - am) == 0.0, f"Leak in {mode} at={at} age={age} span={span} ok={ok}: {ap - am}"

    # History sanitization on initialize(history=tensor) across current (-1), past (-3), early (-20)
    rows, _, state = asof(site, hist, 0.0, 33, return_state=True)
    for k_pos in (-1, -3, -20):
        for ok_f in (0.0, 1.0):
            outs = []
            for v_norm in (0.5, -0.5):
                z = rows.clone()
                z[k_pos, 1, :4] = torch.tensor([v_norm, ok_f, 40.0, v_norm])
                z_orig = z.clone()
                agent = AIO(net)
                agent.initialize(site, history=z, start=0.0, n_ticks=33, state=state[-1])
                assert torch.equal(z, z_orig)
                r0 = agent.act(None)
                assert r0["status"] == "SHADOW"
                outs.append(float(r0["fraction"][0]))
            assert abs(outs[0] - outs[1]) == 0.0, f"History DV leak at k={k_pos} ok={ok_f}: {outs}"

    # first_actions() also sanitizes DV rows identically
    z_a = rows.clone()
    z_b = rows.clone()
    z_a[-3, 1, :4] = torch.tensor([0.5, 0.0, 0.0, 0.5])
    z_b[-3, 1, :4] = torch.tensor([-0.5, 0.0, 0.0, -0.5])
    fa = first_actions(net, site, torch.stack((z_a, z_b), dim=0), [[], []])
    assert fa[0]["status"] == "SHADOW" and fa[1]["status"] == "SHADOW"
    assert abs(fa[0]["fraction"][0] - fa[1]["fraction"][0]) == 0.0

    # prior_override rejects possible_link=1 on DV row identically to manifest()
    bad_prior = [[[1, 1, 1]], [[1, 1, 1]]]
    with pytest.raises(ValueError, match="possible_link=1"):
        AIO(net).initialize(site, hist, start=0.0, n_ticks=33, prior_override=bad_prior)
    with pytest.raises(ValueError, match="possible_link=1"):
        first_actions(net, site, rows[None], [[]], prior_override=torch.tensor(bad_prior, dtype=torch.float32))


def test_issue_460_handover_strong_pi_site_ref_dual_origin_and_pareto(tmp_path: Path) -> None:
    """#460: verify PI_GRID_161 DEV tuning, AirHeaderSitePI reference, dual-origin handover
    (legacy history vs well-tuned strong-PI history on identical physical plants & disturbances),
    prior='none' Hold separation, delivery/transient metrics, and Pareto summary.
    """
    from copy import deepcopy
    from aio.m4.bench_suite import _roll_baseline_handover, _tune_pi_for_air_dev
    from aio.m4.eval_envs import AirHeaderSitePI, BumplessPI, CompressedAirHeaderPlant

    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)

    # 1. Legacy history_controller is bit-identical to default, and strong-PI history preserves exact plant physics.
    e_def = CompressedAirHeaderPlant(cfg, b=4, steps=24, seed=950080000, z=3, auth_mode="direct", prior="primary_only", dt=2.0)
    e_leg = CompressedAirHeaderPlant(
        cfg, b=4, steps=24, seed=950080000, z=3, auth_mode="direct", prior="primary_only", dt=2.0, history_controller="legacy"
    )
    assert torch.equal(e_def.hist, e_leg.hist)
    assert torch.equal(e_def.snap, e_leg.snap)
    assert e_def.plant_manifest_fingerprint() == e_leg.plant_manifest_fingerprint()

    strong_pi_hist = BumplessPI(2.5, 0.225, 1.0, prior_sign=e_def.primary_prior_sign())
    e_sp = CompressedAirHeaderPlant(
        cfg, b=4, steps=24, seed=950080000, z=3, auth_mode="direct", prior="none", dt=2.0, history_controller=strong_pi_hist
    )
    # Identical physical plant manifest & disturbances, different pre-handover history, prior='none' preserved!
    assert e_sp.plant_manifest_fingerprint() == e_def.plant_manifest_fingerprint()
    assert torch.equal(e_sp.noise, e_def.noise)
    assert torch.equal(e_sp.goal_shift, e_def.goal_shift)
    assert not torch.equal(e_sp.hist, e_def.hist)
    assert float(e_sp.prior[..., 1].abs().max()) == 0.0

    # 2. AirHeaderSitePI reference beats legacy on nominal plants and flags non-blind reference metadata.
    assert AirHeaderSitePI.EVAL_REFERENCE_ONLY is True
    assert AirHeaderSitePI.USES_SITE_WIRING is True
    assert AirHeaderSitePI.BLIND_CONTROL is False
    r_leg = _roll_baseline_handover(deepcopy(e_def), lambda x, k: x.legacy_action(k), 24)
    r_site = _roll_baseline_handover(deepcopy(e_def), AirHeaderSitePI(), 24)
    assert float(r_site["J"].mean()) < float(r_leg["J"].mean())

    # 3. _tune_pi_for_air_dev uses PI_GRID_161 on DEV and returns (0,0,0) on prior='none'.
    p_none = _tune_pi_for_air_dev(
        cfg, auth_mode="direct", prior="none", z=3, dt=2.0, steps=24, dev_seed=850080000, b=4, device="cpu", grid="pi161"
    )
    assert p_none == (0.0, 0.0, 0.0)
    p_prim = _tune_pi_for_air_dev(
        cfg, auth_mode="direct", prior="primary_only", z=3, dt=2.0, steps=24, dev_seed=850080000, b=4, device="cpu", grid="pi161"
    )
    assert len(p_prim) == 3 and p_prim[0] > 0.9  # PI_GRID_161 reaches beyond DEFAULT_PI_GRID's Kp<=0.9 cap

    # 4. Full dual-origin handover-audit CLI output verification.
    ckpt = _save_tiny_ckpt(tmp_path / "ho460_actor.pt", seed=96, window=32, archive=1)
    ho_out = tmp_path / "handover_460"
    rc = bench_main(
        [
            "handover-audit",
            "--actor",
            str(ckpt),
            "--out",
            str(ho_out),
            "--b",
            "2",
            "--dev-b",
            "2",
            "--steps",
            "16",
            "--z",
            "2",
            "--pair-n",
            "2",
            "--pair-steps",
            "16",
            "--seed-offset",
            "2000",
            "--pi-grid",
            "pi161",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rep = json.loads((ho_out / "handover_audit.json").read_text(encoding="utf-8"))
    _assert_all_finite_json(rep)
    assert rep["audit_version"] == "m4-handover-audit-v3"
    assert rep["pi_grid"] == "pi161"
    ov_a = rep["overall"]
    ov_b = rep["overall_from_strong_pi"]
    assert ov_a["manifest_fingerprint"] == ov_b["manifest_fingerprint"]
    assert len(rep["compressed_air_header"]) == 9
    assert len(rep["compressed_air_header_from_strong_pi"]) == 9
    assert set(ov_b["comparators"].keys()) == {
        "incumbent_strong_PI",
        "keep_old_controller",
        "dev_tuned_PI",
        "site_tuned_ref",
        "hold",
        "fast_suffix_only",
    }
    assert "J_vs_incumbent_strong_pi" in ov_b
    # prior='none': dev_tuned_PI must be explicitly flagged is_hold_equivalent and equal Hold!
    for origin_cells in (rep["compressed_air_header"], rep["compressed_air_header_from_strong_pi"]):
        c_none = origin_cells["direct__none"]
        assert c_none["comparators"]["dev_tuned_PI"]["is_hold_equivalent"] is True
        assert abs(c_none["comparators"]["dev_tuned_PI"]["J"] - c_none["comparators"]["hold"]["J"]) < 1e-9
        assert c_none["comparators"]["site_tuned_ref"]["eval_reference_only"] is True
        assert c_none["comparators"]["site_tuned_ref"]["blind_control"] is False
        for req_k in (
            "in_band_frac",
            "excess_error_integral",
            "iae",
            "tail_mean_abs_err",
            "initial_bump_max_abs_err",
            "initial_bump_travel",
            "pre_handover_inband_frac",
            "pre_handover_last8_max_abs_err",
        ):
            assert req_k in c_none
    # by_prior, by_auth_mode, and pareto_summary present for both origins
    assert set(rep["by_prior"].keys()) == {"legacy_history", "strong_pi_history"}
    assert set(rep["by_prior"]["legacy_history"].keys()) == {"full", "primary_only", "wired", "none"}
    assert set(rep["by_auth_mode"]["strong_pi_history"].keys()) == {"direct", "inner_sp", "partial_outage"}
    assert len(rep["pareto_summary"]) >= 24
    md_text = (ho_out / "handover_audit.md").read_text(encoding="utf-8")
    assert "Origin B (Well-Tuned Strong-PI Pre-Handover History" in md_text
    assert "Delivery-vs-Travel & Electricity-vs-Delivery Pareto Coordinates" in md_text


def test_issue_462_feedforward_timing_arena_mech_dv_delay_and_audit(tmp_path: Path) -> None:
    """#462: verify Hflash opt-in DV transport delay (zero frozen impact), FeedforwardTimingEnv
    causal invisibility + 6-strata coverage + RL update parity (dv_fast_path False/True),
    v42_full bit-invariance vs v43_ff, FeedforwardTimingRig 5 counterfactual views + 0..7 phases,
    UnseenPipeFeedforwardPlant blind-only enforcement, and ff-timing-audit CLI.
    """
    import pytest
    from aio.m4.arena import FF_TIMING_STRATA, FeedforwardTimingEnv, build_env, sample_ticket
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import FeedforwardTimingRig, UnseenPipeFeedforwardPlant
    from aio.m4.hflash_arena import build_mech
    from aio.m4.rl import roll, shared_update, update

    # 1. Hflash mech_builder dv_delay_max=0 bit-identical to default; dv_delay_max=8 adds nonzero DV delays.
    q0 = build_mech(8, seed=12345, plants=["excstr"], dims="compact", device="cpu", dtype=torch.float32, fast_train=True)
    q0_b = build_mech(8, seed=12345, plants=["excstr"], dims="compact", device="cpu", dtype=torch.float32, dv_delay_max=0, fast_train=True)
    q8 = build_mech(8, seed=12345, plants=["excstr"], dims="compact", device="cpu", dtype=torch.float32, dv_delay_max=8, fast_train=True)
    for g_a, g_b, g_c in zip(q0.mech_groups, q0_b.mech_groups, q8.mech_groups):
        assert torch.equal(g_a.din, g_b.din)
        m_mask = g_a.chan < q0.nmv
        dv_mask = (g_a.chan >= q0.nmv) & (g_a.chan < q0.nmv + q0.nd)
        assert torch.equal(g_a.din[m_mask], g_c.din[m_mask])
        assert int((g_a.din[dv_mask] > 0).sum()) == 0
        if int(dv_mask.sum()) > 0:
            assert int((g_c.din[dv_mask] > 0).sum()) > 0

    # 2. FeedforwardTimingEnv: read-only DV contract, all 6 strata, strict causal invisibility, RL parity!
    cfg_ff = M4Config(size="tiny", window=64, patch=8, refresh=8, fast=5, deadband=0.05, archive=1, dv_fast_path=True)
    env = FeedforwardTimingEnv(cfg_ff, b=12, c_ctrl=1, n_dv=1, m=1, seed=10_000_777, device="cpu", steps=32, prior="full")
    counts = env.event_strata_counts()
    assert set(counts.keys()) == set(FF_TIMING_STRATA)
    assert all(counts[k] == 2 for k in FF_TIMING_STRATA)
    assert float(env.spec[:, 1, 3].abs().max()) == 0.0  # DV weight == 0
    assert float(env.prior[:, 1, :, 0].abs().max()) == 0.0  # DV possible_link == 0

    # Strict causality: scrambling future w_ext strictly after current tick cannot alter current snap!
    env_a = FeedforwardTimingEnv(cfg_ff, b=6, c_ctrl=1, n_dv=1, m=1, seed=10_000_888, device="cpu", steps=24, prior="full")
    env_b = FeedforwardTimingEnv(cfg_ff, b=6, c_ctrl=1, n_dv=1, m=1, seed=10_000_888, device="cpu", steps=24, prior="full")
    t_cut = env_b.w + 1 + env_b._buf_pad + 1
    env_b.w_ext[:, :, t_cut:] = 9.5
    act0 = torch.zeros(6, 1)
    env_a.step(act0)
    env_b.step(act0)
    assert torch.equal(env_a.snap, env_b.snap)

    # RL roll + update + shared_update parity with both dv_fast_path=False and True (<1e-6 replay_error)
    for use_dv_fp in (False, True):
        c_rl = M4Config(size="tiny", window=64, patch=8, refresh=8, fast=5, deadband=0.05, archive=1, dv_fast_path=use_dv_fp)
        torch.manual_seed(462)
        net_rl = DirectPolicy(c_rl)
        e_rl = FeedforwardTimingEnv(c_rl, b=6, c_ctrl=1, n_dv=1, m=1, seed=10_000_999, device="cpu", steps=24, prior="mixed")
        ep = roll(net_rl, e_rl, 24, 2, 10_001_000, 0.25, amp=False)
        opt = torch.optim.Adam(net_rl.parameters(), lr=1e-4)
        gn = shared_update(net_rl, ep, opt, amp=False, clip=1.0, micro=24)
        assert float(ep["_last_replay_err_auth"]) < 1e-5
        assert bool(torch.isfinite(gn).all().item())
        assert float(gn[5].item()) < 1e-5

    # 3. v43_ff opt-in mix profile samples feedforward_timing and sets dv_delay_max=8 on hflash_mech.
    fams_v43 = set()
    saw_dv_delay = False
    for stp in range(1, 120):
        d, _ = sample_ticket(871, stp, 1000, "mixed", "v43_ff")
        fams_v43.add(d["family"])
        if d["family"] == "hflash_mech" and int(d.get("dv_delay_max", 0)) == 8:
            saw_dv_delay = True
    assert "feedforward_timing" in fams_v43
    assert saw_dv_delay
    d_fix, _ = sample_ticket(871, 1, 100, "mixed", "v43_ff", fixed="ff_timing:1x1:1")
    e_fix = build_env(cfg_ff, d_fix, batch=6, steps=24, device="cpu", archive_k=1)
    assert isinstance(e_fix, FeedforwardTimingEnv)

    # 4. Eval-only rigs reject fork(g!=1) and ff-timing-audit CLI produces complete finite report!
    rig = FeedforwardTimingRig(cfg_ff, n_pairs=8, steps=32, seed=850_092_000, view="truth", device="cpu")
    with pytest.raises(ValueError, match="evaluation-only"):
        rig.fork(2)
    pipe = UnseenPipeFeedforwardPlant(cfg_ff, b=6, steps=32, seed=950_094_000, device="cpu")
    with pytest.raises(ValueError, match="evaluation-only"):
        pipe.fork(2)

    ckpt = tmp_path / "ff462_actor.pt"
    net_ck = DirectPolicy(cfg_ff)
    torch.save(dict(config=cfg_ff.to_dict(), policy=net_ck.state_dict()), ckpt)
    out_json = tmp_path / "ff_audit.json"
    rc = bench_main(
        [
            "ff-timing-audit",
            "--actor",
            str(ckpt),
            "--n-pairs",
            "8",
            "--steps",
            "32",
            "--seed-offset",
            "500",
            "--split",
            "dev",
            "--out",
            str(out_json),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    _assert_all_finite_json(rep)
    assert rep["audit_version"] == "m4-ff-timing-audit-v2"
    assert rep["dv_fast_path"] is True
    assert set(rep["views"].keys()) == {"truth", "recent_only", "swapped_archive", "confounded_archive"}
    # All 8 arrival phases (0..7) populated!
    assert set(rep["views"]["truth"]["per_phase"].keys()) == {str(i) for i in range(8)}
    assert all(rep["views"]["truth"]["per_phase"][str(i)]["n"] > 0 for i in range(8))
    assert set(rep["counterfactuals"].keys()) == {
        "J_truth_minus_recent_only",
        "J_truth_minus_swapped_archive",
        "J_truth_minus_confounded_archive",
    }
    assert "worst_side_J" in rep["unidentifiable_symmetric_risk"]
    assert set(rep["unseen_pipe_network"]["by_regime"].keys()) == {"immediate", "wait_pipe", "decoy_bypass"}


def test_issues_465_466_467_shortcut_free_rig_split_pipe_and_paired_v43_ff(tmp_path: Path) -> None:
    """#465, #466, #467: verify phase-orthogonal shortcut-free FeedforwardTimingRig,
    fork-safe event_strata_counts + actual receipt effective_lead_summary,
    DEV/EVAL pipe split isolation + honest comparators + monotone reachability bound,
    and SISO + 100%-paired mixed v43_ff ticket sampling.
    """
    from aio.m4.arena import FeedforwardTimingEnv, sample_ticket
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import FeedforwardTimingRig, feedforward_timing_audit

    # 1. #467: v43_ff works in siso (15% ff_timing + 85% physical_field, 0 old field)
    #    AND preserves 100% exact base ticket pairing vs v42_full on all non-FF steps!
    for mode in ("siso", "mixed"):
        n_ff = 0
        n_other = 0
        n_matched = 0
        for k in range(1, 501):
            a, sa = sample_ticket(871, k, 12000, mode, "v42_full")
            b, sb = sample_ticket(871, k, 12000, mode, "v43_ff")
            assert (a["seed"], sa) == (b["seed"], sb)
            if b["family"] == "feedforward_timing":
                n_ff += 1
                if mode == "siso":
                    assert (b["c_ctrl"], b["n_dv"], b["m"]) == (1, 1, 1)
            else:
                n_other += 1
                if mode == "siso":
                    assert b["family"] == "physical_field"
                b_clean = {kk: vv for kk, vv in b.items() if kk != "dv_delay_max"}
                if a == b_clean:
                    n_matched += 1
        assert n_ff > 40, f"Expected ~15% ff_timing in {mode}, got {n_ff}/500"
        assert n_matched == n_other, f"Expected 100% exact base pairing in {mode}, got {n_matched}/{n_other}"

    # 2. #465 comment: fork(4) dedup in event_strata_counts + actual receipt lead accounting
    cfg_t = M4Config(size="tiny", window=64, patch=8, refresh=8, fast=5, deadband=0.05, archive=1, dv_fast_path=True)
    e_ff = FeedforwardTimingEnv(cfg_t, b=24, c_ctrl=1, n_dv=1, m=1, steps=48, seed=10_000_467, device="cpu")
    c_before = e_ff.event_strata_counts()
    assert all(v == 4 for v in c_before.values())
    e_ff.fork(4)
    assert e_ff.event_strata_counts() == c_before
    ls = e_ff.effective_lead_summary(refresh=8)
    assert ls["n_base_units"] == 24
    assert sum(ls["actual_receipt_lead_counts"].values()) == ls["active_with_history_count"]

    # 3. #465: blind clock-only shortcut MUST stay near 50% chance across multiple DEV seeds (never 28/28!)
    for seed in (850_092_000, 850_092_011, 850_092_667):
        x = FeedforwardTimingRig(cfg_t, n_pairs=16, steps=48, seed=seed, mode="timing", view="recent_only", device="cpu")
        fire = torch.full((x.b,), -1, dtype=torch.long)
        side = torch.zeros(x.b)
        for k in range(48):
            now = (fire < 0) & (x.snap[:, 1, 1] > 0.5) & (x.snap[:, 1, 0].abs() > 0.2)
            fire[now] = k
            side[now] = (-1.0, 1.0, 1.0, -1.0)[k % 4]
            x.step(((fire == k) * side)[:, None])
        wanted = -(x.g_dv[:, 0, 0] * x.post_amp).sign()
        nz = wanted != 0
        acc = float(((side == wanted) & nz).sum().item()) / float(nz.sum().item())
        assert abs(acc - 0.5) <= 0.15, f"Clock shortcut leaked on seed {seed}: acc={acc}"

    # 4. #466: dev and eval pipe_seed & manifest fingerprints MUST be strictly disjoint!
    torch.manual_seed(466)
    net = DirectPolicy(cfg_t).eval()
    rep_dev = feedforward_timing_audit(net, n_pairs=16, steps=48, seed_offset=0, split="dev", device="cpu")
    rep_ev = feedforward_timing_audit(net, n_pairs=16, steps=48, seed_offset=0, split="eval", device="cpu")
    assert rep_dev["pipe_seed"] != rep_ev["pipe_seed"]
    assert rep_dev["pipe_manifest_fingerprint"] != rep_ev["pipe_manifest_fingerprint"]
    assert rep_dev["pipe_split_role"] == "dev_selection"
    assert rep_ev["pipe_split_role"] == "public_regression_exposed"
    # Clock shortcut negative control stays near chance
    assert abs(rep_dev["clock_shortcut_negative_control"]["dir_acc"] - 0.5) <= 0.15
    # Active-only timing breakdown separates decoy_zero cleanly
    ov_tr = rep_dev["views"]["truth"]["overall"]
    assert "tick_err_mae" in ov_tr and "no_move_rate" in ov_tr and "decoy_false_move_rate" in ov_tr
    # #466 comment: honest comparators & hindsight bound on eval regression 950094000
    comps = rep_ev["unseen_pipe_network"]["comparators"]
    assert set(comps.keys()) == {
        "hold",
        "cv_only_pi",
        "naive_immediate_ff",
        "archive_sign_active_immediate_ff",
        "archive_gain_immediate_ff",
        "archive_gain_timed_ff",
    }
    assert comps["archive_gain_timed_ff"]["wait_pipe_J"] < comps["archive_gain_immediate_ff"]["wait_pipe_J"]
    assert comps["naive_immediate_ff"]["decomposition_vs_hold"]["wrong_sign_contrib"] > 0.0
    hs = rep_ev["unseen_pipe_network"]["hindsight_last4_reachable"]
    assert hs["hindsight_bound_not_deployable"] is True
    assert hs["n_last4_reachable"] <= hs["n_total"]


def test_issue_468_handoff_idempotent_retransmit_missed_callbacks_and_same_tick_revocation() -> None:
    """#468: verify AIO.act matches canonical asof() with 0 tensor mismatch and 0.0 action delta under:
    (1) duplicate packet retransmission at identical now_s/sample/arrival,
    (2) missed timer callbacks across multi-tick gaps (preserving refresh phase & causal arrival <= t_mid),
    (3) same-tick authority revocation / bad-quality revision (immediate NO_ACTION without shifting history),
    (4) late older sample arrival (never backfills past rows),
    (5) bounded long-outage rejection (`clock:gap_exceeded`) without mutating state.
    """
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.handoff import AIO, Channel, Event, asof, manifest

    torch.manual_seed(871)
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=2, deadband=0.0)
    net = DirectPolicy(cfg).eval()
    site = dict(
        revision="exchanger-tclab-468",
        dt=1.0,
        edges=[[[1, 1, 1], [1, 1, 1]], [[1, 1, 1], [1, 1, 1]]],
        fields=[
            Channel("T1", "C", "cv", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0),
            Channel("T2", "C", "cv", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0),
            Channel("Q1", "pct", "direct", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0),
            Channel("Q2", "pct", "direct", 0.0, 100.0, 30.0, 50.0, 50.0, 5.0),
        ],
    )
    fields, c, _, _, _ = manifest(site)
    cut = (1 + cfg.archive) * cfg.window + 1  # 97 ticks

    def _obs(k: int) -> list[Event]:
        evs: list[Event] = []
        for j, p in enumerate(fields[:c]):
            v = 45.0 + 3.0 * math.sin(0.11 * k + j)
            evs.extend([Event(p.name, "pv", float(k), float(k), v), Event(p.name, "ref", float(k), float(k), 50.0)])
        for j, p in enumerate(fields[c:]):
            q = 40.0 + 4.0 * math.cos(0.09 * (k - 1) + j)
            evs.extend(
                [
                    Event(p.name, "accepted", float(k - 1), float(k), q),
                    Event(p.name, "requested_fraction", float(k - 1), float(k), 0.1),
                    Event(p.name, "authority", float(k), float(k), 1.0),
                    Event(p.name, "ack", float(k), float(k), 1.0),
                ]
            )
        return evs

    hist = [e for k in range(1, cut + 1) for e in _obs(k)]

    def _run_mode(mode: str) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        sess = AIO(net)
        sess.initialize(site, hist, start=1.0, n_ticks=cut)
        sess.act(None)
        all_evs = list(hist)
        trace: list[list[float]] = []
        for n in range(1, 9):
            k = cut + n
            if n in (2, 3, 4, 5) and mode in ("slots", "missing"):
                if mode == "slots":
                    sess.act([], now_s=float(k))
                continue
            ev_k = _obs(k)
            all_evs.extend(ev_k)
            if n == 1 and mode == "dup":
                sess.act(ev_k, now_s=float(k))
                all_evs.extend(ev_k)
            out = sess.act(ev_k, now_s=float(k))
            assert out["status"] == "SHADOW"
            trace.append(list(out["fraction"]))
        grid, _ = asof(site, all_evs, 1.0, cut + 8)
        assert sess._hist is not None
        return grid, torch.tensor(trace, dtype=torch.float64), sess.tick, sess._hist[0].clone()

    g_once, tr_once, tk_once, h_once = _run_mode("once")
    g_dup, tr_dup, tk_dup, h_dup = _run_mode("dup")
    g_slots, tr_slots, tk_slots, h_slots = _run_mode("slots")
    g_miss, tr_miss, tk_miss, h_miss = _run_mode("missing")

    # 1 & 2: EXACT 0 tensor mismatch vs canonical asof(), identical tick=9, and EXACT 0.0 action delta!
    assert tk_once == tk_dup == tk_slots == tk_miss == 9
    assert torch.equal(g_once, g_dup) and torch.equal(g_slots, g_miss)
    assert torch.equal(h_once, g_once[-cfg.window - 1 :])
    assert torch.equal(h_dup, g_dup[-cfg.window - 1 :])
    assert torch.equal(h_slots, g_slots[-cfg.window - 1 :])
    assert torch.equal(h_miss, g_miss[-cfg.window - 1 :])
    assert float((tr_once - tr_dup).abs().max().item()) == 0.0
    assert float((tr_slots - tr_miss).abs().max().item()) == 0.0

    # 3: Same-tick authority revocation MUST immediately re-verify -> NO_ACTION without shifting history or tick!
    sess_r = AIO(net)
    sess_r.initialize(site, hist, start=1.0, n_ticks=cut)
    sess_r.act(None)
    k1 = cut + 1
    out1 = sess_r.act(_obs(k1), now_s=float(k1))
    assert out1["status"] == "SHADOW" and sess_r.tick == 2
    past_before = sess_r._hist[:, :-1].clone()
    out_rev = sess_r.act([Event("Q1", "authority", float(k1), float(k1), 0.0)], now_s=float(k1))
    assert out_rev["status"] == "NO_ACTION"
    assert sess_r.tick == 2  # same tick, NOT incremented!
    assert torch.equal(sess_r._hist[:, :-1], past_before)  # past rows immutable!

    # 4: Late older sample MUST NOT backfill past rows or overwrite newer state!
    out_late_old = sess_r.act([Event("Q1", "authority", float(k1 - 2), float(k1), 1.0)], now_s=float(k1))
    assert out_late_old["status"] == "NO_ACTION"
    assert sess_r.tick == 2
    assert torch.equal(sess_r._hist[:, :-1], past_before)

    # 5: Long outage gap beyond max_gap cleanly returns clock:gap_exceeded without mutating state!
    out_gap = sess_r.act([], now_s=float(k1 + 5000))
    assert out_gap == {"status": "NO_ACTION", "reason": ["clock:gap_exceeded"]}
    assert sess_r.tick == 2


def test_issue_471_matrix_gap_gate_matches_events_and_no_backfill() -> None:
    """#471: unified gap/outage gate across Event and Matrix (+ SignalState) entrypoints.

    Verifies:
      1. Outage > max_gap (257 steps > 256 for window=128) returns NO_ACTION (`clock:gap_exceeded`)
         with zero state mutation across Event, single-row matrix+state, multi-row matrix+state,
         and `gap_no_events=True`.
      2. Short gap (4 missed slots, n_steps=5) with single matrix row + state returns NO_ACTION
         (`clock:gap_missing_rows`) by default with zero state mutation (cannot rule out hidden
         intermediate events), while supplying all `n_steps` rows `(5, N, 10)` OR explicitly
         setting `gap_no_events=True` matches slot-by-slot / Event `asof()` with 0 tensor diff,
         identical `tick=7`, and 0.0 action delta.
      3. Reconnected authority at `t_now` is NEVER backfilled into intermediate gap slots.
      4. Same-tick duplicate idempotency and same-tick authority revocation re-verification are
         preserved on matrix+state.
      5. Bare-tensor session (unverified pre-gap clocks) refuses `gap_no_events=True` cleanly
         with `clock:gap_missing_rows` and zero state mutation.
    """
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.handoff import AIO, Event, asof, manifest
    from aio.m4.recorded_audit import make_synthetic_recorded_series

    torch.manual_seed(871)
    cfg = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, archive=2, deadband=0.0)
    net = DirectPolicy(cfg).eval()

    for kind, n_ch in (("exchanger", 1), ("tclab", 2)):
        r = make_synthetic_recorded_series(kind, n_samples=750, n_channels=n_ch)
        fields, c, _, _, _ = manifest(r.site)
        cut = (1 + cfg.archive) * cfg.window + 1  # 385

        def _obs(k: int, auth: float = 1.0) -> list[Event]:
            evs: list[Event] = []
            for j, p in enumerate(fields[:c]):
                evs.extend([Event(p.name, "pv", float(k), float(k), float(r.y[k, j])), Event(p.name, "ref", float(k), float(k), float(r.ref[k, j]))])
            for j, p in enumerate(fields[c:]):
                q = float(r.q[k - 1, j])
                frac = 0.0 if k == 1 else max(-1.0, min(1.0, (q - float(r.q[k - 2, j])) / p.step))
                evs.extend(
                    [
                        Event(p.name, "accepted", float(k - 1), float(k), q),
                        Event(p.name, "requested_fraction", float(k - 1), float(k), frac),
                        Event(p.name, "authority", float(k), float(k), auth),
                        Event(p.name, "ack", float(k), float(k), 1.0),
                    ]
                )
            return evs

        h = [e for k in range(1, cut + 1) for e in _obs(k)]

        # --- Short gap (4 missing slots -> n_steps=5) ---
        gap = 4
        k_end = cut + gap + 2  # 391
        events_short = h + _obs(cut + 1) + _obs(k_end)
        grid_s, _, st_s = asof(r.site, events_short, 1.0, k_end, return_state=True)

        def _prep() -> AIO:
            s = AIO(net)
            s.initialize(r.site, h, start=1.0, n_ticks=cut)
            s.act(None)
            assert s.act(_obs(cut + 1), now_s=float(cut + 1))["status"] == "SHADOW"
            assert s.tick == 2
            return s

        # Baseline slots & events
        s_slots = _prep()
        for km in range(cut + 2, k_end):
            s_slots.act([], now_s=float(km))
        out_slots = s_slots.act(_obs(k_end), now_s=float(k_end))

        s_ev = _prep()
        out_ev = s_ev.act(_obs(k_end), now_s=float(k_end))
        assert out_slots == out_ev and out_ev["status"] == "SHADOW" and s_slots.tick == s_ev.tick == 7

        # Default single matrix row + state MUST refuse without mutating state
        s_m1 = _prep()
        hist_before = s_m1._hist.clone()
        last_dec_before = s_m1.last_decision()
        st_before = s_m1.signal_state()
        out_m1 = s_m1.act(grid_s[-1], now_s=float(k_end), state=st_s[-1])
        assert out_m1 == {"status": "NO_ACTION", "reason": ["clock:gap_missing_rows"]}
        assert s_m1.tick == 2
        assert torch.equal(s_m1._hist, hist_before)
        assert s_m1.last_decision() == last_dec_before
        assert s_m1.signal_state() == st_before

        # Partial matrix rows (e.g. 3 of 5) MUST also refuse without mutating state
        out_part = s_m1.act(grid_s[-3:], now_s=float(k_end), state=st_s[-1])
        assert out_part == {"status": "NO_ACTION", "reason": ["clock:gap_missing_rows"]}
        assert s_m1.tick == 2 and torch.equal(s_m1._hist, hist_before)

        # Providing all 5 gap rows `(5, N, 10)` (with single final state OR sequence of 5 states)
        # MUST match canonical `asof()` and Event path bit-for-bit!
        for st_arg in (st_s[-1], st_s[-(gap + 1) :]):
            s_mrows = _prep()
            out_mrows = s_mrows.act(grid_s[-(gap + 1) :], now_s=float(k_end), state=st_arg)
            assert s_mrows.tick == 7
            assert torch.equal(s_mrows._hist[0], grid_s[-cfg.window - 1 :])
            assert out_mrows == out_ev

        # Explicit `gap_no_events=True` on single row + state MUST also match bit-for-bit!
        s_mne = _prep()
        out_mne = s_mne.act(grid_s[-1], now_s=float(k_end), state=st_s[-1], gap_no_events=True)
        assert s_mne.tick == 7
        assert torch.equal(s_mne._hist[0], grid_s[-cfg.window - 1 :])
        assert out_mne == out_ev

        # --- Long outage (256 missing slots -> n_steps=257 > max_gap=256) ---
        if kind == "exchanger":
            gap_long = 256
            k_long = cut + gap_long + 2  # 643
            events_long = h + _obs(cut + 1) + _obs(k_long)
            grid_l, _, st_l = asof(r.site, events_long, 1.0, k_long, return_state=True)
            for call_fn in (
                lambda s: s.act(_obs(k_long), now_s=float(k_long)),
                lambda s: s.act(grid_l[-1], now_s=float(k_long), state=st_l[-1]),
                lambda s: s.act(grid_l[-1], now_s=float(k_long), state=st_l[-1], gap_no_events=True),
                lambda s: s.act(grid_l[-(gap_long + 1) :], now_s=float(k_long), state=st_l[-1]),
                lambda s: s.act(None, now_s=float(k_long), state=st_l[-1]),
            ):
                s_l = _prep()
                hb = s_l._hist.clone()
                out_l = call_fn(s_l)
                assert out_l == {"status": "NO_ACTION", "reason": ["clock:gap_exceeded"]}
                assert s_l.tick == 2
                assert torch.equal(s_l._hist, hb)

            # --- No authority backfill across gap when authority is re-granted at t_now ---
            events_reauth = h + _obs(cut + 1, auth=0.0) + _obs(k_end, auth=1.0)
            grid_ra, _, st_ra = asof(r.site, events_reauth, 1.0, k_end, return_state=True)
            s_ra = AIO(net)
            s_ra.initialize(r.site, h, start=1.0, n_ticks=cut)
            s_ra.act(None)
            assert s_ra.act(_obs(cut + 1, auth=0.0), now_s=float(cut + 1))["status"] == "NO_ACTION"
            out_ra = s_ra.act(grid_ra[-1], now_s=float(k_end), state=st_ra[-1], gap_no_events=True)
            assert out_ra["status"] == "SHADOW" and s_ra.tick == 7
            assert torch.equal(s_ra._hist[0], grid_ra[-cfg.window - 1 :])
            # Intermediate gap slots (-5 .. -2) MUST retain pre-gap authority=0.0, NEVER backfilled to 1.0!
            assert torch.all(s_ra._hist[0, -5:-1, c:, 8] == 0.0)
            assert torch.all(s_ra._hist[0, -1, c:, 8] == 1.0)

            # --- Same-tick duplicate idempotency & revocation re-verification preserved on matrix+state ---
            events_k1 = h + _obs(cut + 1, auth=1.0)
            grid_k1, _, st_k1 = asof(r.site, events_k1, 1.0, cut + 1, return_state=True)
            events_k1_rev = events_k1 + [Event(fields[c].name, "authority", float(cut + 1), float(cut + 1), 0.0)]
            grid_k1_rev, _, st_k1_rev = asof(r.site, events_k1_rev, 1.0, cut + 1, return_state=True)
            s_st = AIO(net)
            s_st.initialize(r.site, h, start=1.0, n_ticks=cut)
            s_st.act(None)
            d1 = s_st.act(grid_k1[-1], now_s=float(cut + 1), state=st_k1[-1])
            assert d1["status"] == "SHADOW" and s_st.tick == 2
            past_before = s_st._hist[:, :-1].clone()
            d1_dup = s_st.act(grid_k1[-1], now_s=float(cut + 1), state=st_k1[-1])
            assert d1_dup == d1 and s_st.tick == 2
            d1_rev = s_st.act(grid_k1_rev[-1], now_s=float(cut + 1), state=st_k1_rev[-1])
            assert d1_rev["status"] == "NO_ACTION" and s_st.tick == 2
            assert torch.equal(s_st._hist[:, :-1], past_before)

            # --- Bare-tensor initialized session (unverified clocks) refuses gap_no_events=True safely ---
            grid_init, _ = asof(r.site, h, 1.0, cut)
            s_bare = AIO(net)
            s_bare.initialize(r.site, grid_init, start=1.0)
            s_bare.act(None)
            hb_bare = s_bare._hist.clone()
            out_bare_gap = s_bare.act(grid_s[-1], now_s=float(cut + 5), state=st_s[-1], gap_no_events=True)
            assert out_bare_gap == {"status": "NO_ACTION", "reason": ["clock:gap_missing_rows"]}
            assert s_bare.tick == 1 and torch.equal(s_bare._hist, hb_bare)


def test_issue_472_archive_order_recency_noncontiguous_arena_and_audit() -> None:
    """#472: archive-order recency modes, non-contiguous/revision masking, S_C x S_M equivariance,
    ArchiveOrderShiftEnv replay parity, v44_ff_order pairing, and archive_order_audit.
    """
    from aio.m4.arena import ARCHIVE_ORDER_REGIMES, ArchiveOrderShiftEnv, sample_ticket
    from aio.m4.core import ARCHIVE_ORDERS, DirectPolicy, M4Config, model_size
    from aio.m4.eval_envs import (
        ArchiveOrderPipelinePlant,
        SharedHeaderDelaySwitchPlant,
        archive_order_audit,
        classify_seed_band,
    )
    from aio.m4.handoff import AIO, Channel, Event, asof
    from aio.m4 import rl

    # 1. Exact v4.3 backward compatibility on archive_order='none' (0 param change at 20M & 60M)
    assert model_size(M4Config(size="base", archive=2, window=128, r_dim=256, archive_order="none")) == 20_225_985
    assert model_size(M4Config(size="large", archive=2, window=128, r_dim=256, archive_order="none")) == 60_048_513
    assert model_size(M4Config(size="base", archive=2, window=128, r_dim=256, archive_order="last")) == 20_225_985
    # `age_gate` adds only 66 shared scalar recency parameters!
    assert model_size(M4Config(size="base", archive=2, window=128, r_dim=256, archive_order="age_gate")) == 20_225_985 + 66
    assert M4Config.from_dict({"size": "tiny", "window": 32, "archive": 2}).archive_order == "none"

    # 2. Exact #472 Fast->Slow vs Slow->Fast pair on AIO.initialize -> act
    w = 32
    site = dict(
        revision="order-v1",
        dt=2.0,
        edges=[[[1, 1, 1]], [[0, 0, 1]]],
        fields=[
            Channel("Y", "dev", "cv", -1.0, 1.0, 6.0, 0.0, 1.0, 0.04),
            Channel("D", "dev", "dv", -1.0, 1.0, 6.0, 0.0, 1.0, 0.05, weight=0.0),
            Channel("V", "pct", "direct", 0.0, 100.0, 6.0, 50.0, 50.0, 10.0),
        ],
    )

    def _tape(pair: tuple[int, int]) -> list[Event]:
        def d(k: int) -> float:
            return 0.2 * int(k >= 3 * w or (0 <= k < 2 * w and 4 <= k % w < 8))

        def q(k: int) -> float:
            return 0.2 * int(0 <= k < 2 * w and 18 <= k % w < 22)

        def z(k: int) -> float:
            return q(k - 2) + d(k - pair[0 if k < w else 1])

        ev: list[Event] = []
        for k in range(3 * w + 1):
            y = 0.8 * z(k - 1) + 0.2 * z(k - 2)
            v = 50.0 + 50.0 * q(k - 1)
            vals = [
                ("Y", "pv", y),
                ("Y", "ref", 0.0),
                ("D", "pv", d(k)),
                ("V", "accepted", v),
                ("V", "actual", v),
                ("V", "requested_fraction", (q(k - 1) - q(k - 2)) / 0.2),
                ("V", "ack", 1.0),
                ("V", "authority", 1.0),
            ]
            ev.extend(Event(tag, kind, 2.0 * k, 2.0 * k, val) for tag, kind, val in vals)
        return ev

    ev_a, ev_b = _tape((2, 9)), _tape((9, 2))
    tape_a, _ = asof(site, ev_a, 0.0, 3 * w + 1)
    tape_b, _ = asof(site, ev_b, 0.0, 3 * w + 1)
    assert torch.equal(tape_a[: w + 1], tape_b[w : 2 * w + 1])
    assert torch.equal(tape_a[2 * w :], tape_b[2 * w :])

    for mode in ARCHIVE_ORDERS:
        for dv_fp in (False, True):
            torch.manual_seed(871)
            cfg = M4Config(size="tiny", window=w, patch=8, refresh=8, fast=5, archive=2, dv_fast_path=dv_fp, archive_order=mode, deadband=0.0)
            net = DirectPolicy(cfg).eval()
            sa, sb = AIO(net), AIO(net)
            sa.initialize(site, ev_a, start=0.0, n_ticks=3 * w + 1)
            sb.initialize(site, ev_b, start=0.0, n_ticks=3 * w + 1)
            ra, rb = sa.act(None), sb.act(None)
            ctx_diff = max(float((p - q).abs().max().item()) for p, q in zip(sa._ctx, sb._ctx))
            act_diff = abs(float(ra["fraction"][0]) - float(rb["fraction"][0]))
            if mode == "none":
                assert ctx_diff == 0.0 and act_diff == 0.0
            else:
                assert ctx_diff > 0.0 and act_diff > 0.0, f"mode={mode} dv={dv_fp}: ctx_diff={ctx_diff}, act_diff={act_diff}"

    # 3. Non-contiguous timestamps, revision invalidation, and physical-timestamp invariance
    for mode in ("last", "age_gate", "age_scan"):
        torch.manual_seed(871)
        cfg = M4Config(size="tiny", window=w, patch=8, refresh=8, fast=5, archive=2, dv_fast_path=True, archive_order=mode, deadband=0.0)
        net = DirectPolicy(cfg).eval()
        chunks_ab = torch.stack((tape_a[: w + 1], tape_a[w : 2 * w + 1]), dim=0)
        chunks_ba = torch.stack((tape_a[w : 2 * w + 1], tape_a[: w + 1]), dim=0)
        end_now = 2.0 * (3 * w)
        t_old, t_new = end_now - 600.0, end_now - 180.0

        # Physical timestamps attached to chunks -> array permutation yields IDENTICAL result!
        s1, s2 = AIO(net), AIO(net)
        s1.initialize(site, ev_a, start=0.0, n_ticks=3 * w + 1, archive_chunks=chunks_ab, archive_end_times_s=[t_old, t_new])
        s2.initialize(site, ev_a, start=0.0, n_ticks=3 * w + 1, archive_chunks=chunks_ba, archive_end_times_s=[t_new, t_old])
        assert abs(s1.act(None)["fraction"][0] - s2.act(None)["fraction"][0]) <= 1e-7

        # Revision mismatch invalidates chunk 0 -> matches passing ONLY chunk 1!
        s_rev, s_only1 = AIO(net), AIO(net)
        s_rev.initialize(
            site, ev_a, start=0.0, n_ticks=3 * w + 1,
            archive_chunks=chunks_ab, archive_end_times_s=[t_old, t_new], archive_revisions=["old-rev", "order-v1"],
        )
        s_only1.initialize(
            site, ev_a, start=0.0, n_ticks=3 * w + 1,
            archive_chunks=chunks_ab[1:2], archive_end_times_s=[t_new], archive_revisions=["order-v1"],
        )
        assert abs(s_rev.act(None)["fraction"][0] - s_only1.act(None)["fraction"][0]) <= 1e-7

        # All chunks invalid (or future non-causal end time) -> exact fallback to no-archive!
        s_inv, s_noarc = AIO(net), AIO(net)
        s_inv.initialize(
            site, ev_a, start=0.0, n_ticks=3 * w + 1,
            archive_chunks=chunks_ab, archive_end_times_s=[end_now + 10.0, end_now + 20.0],
        )
        s_noarc.initialize(site, ev_a, start=0.0, n_ticks=3 * w + 1, archive=False)
        assert abs(s_inv.act(None)["fraction"][0] - s_noarc.act(None)["fraction"][0]) <= 1e-7

    # 4. S_C x S_M permutation equivariance across all 4 archive_order modes
    for mode in ARCHIVE_ORDERS:
        torch.manual_seed(17)
        cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=2, dv_fast_path=True, archive_order=mode, deadband=0.0)
        net = DirectPolicy(cfg).eval()
        hist_p = torch.randn(2, 17, 5, 10)
        hist_p[..., 1] = 1.0
        hist_p[..., 2] = hist_p[..., 2].abs()
        arc_p = torch.randn(2, 2, 17, 5, 10)
        arc_p[..., 1] = 1.0
        arc_p[..., 2] = arc_p[..., 2].abs()
        dt_p = torch.tensor([1.0, 5.0])
        prior_p = torch.tensor([[[1, 1, 1], [1, -1, 1]], [[1, 0, 0], [1, 1, 1]], [[0, 0, 1], [0, 0, 1]]], dtype=torch.float32)[None].expand(2, -1, -1, -1)
        spec_p = torch.ones(2, 5, 6)
        spec_p[:, 2, 3] = 0.0
        fi_p = torch.randn(2, 1, 5, 5 * 11 + 6)
        y1 = net(hist_p, dt_p, prior_p, fi_p, arc_p)
        perm_c = torch.tensor([1, 2, 0])
        perm_m = torch.tensor([1, 0])
        perm_all = torch.cat((perm_c, perm_m + 3))
        y2 = net(hist_p[:, :, perm_all], dt_p, prior_p[:, perm_c][:, :, perm_m], fi_p[:, :, perm_all], arc_p[:, :, :, perm_all])
        assert float((y1[:, :, perm_m] - y2).abs().max().item()) < 1e-5, f"S_C x S_M broken for mode={mode}"

    # 5. ArchiveOrderShiftEnv + shared_update replay parity + v44_ff_order pairing
    for mode in ("age_gate", "age_scan"):
        cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=2, dv_fast_path=True, archive_order=mode)
        net = DirectPolicy(cfg)
        env = ArchiveOrderShiftEnv(cfg, b=12, c_ctrl=2, n_dv=1, m=2, seed=10_000_072, steps=24, archive_k=2)
        rc = env.regime_counts()
        assert set(rc.keys()) == set(ARCHIVE_ORDER_REGIMES) and sum(rc.values()) == 12
        assert bool((env.spec[:, 2, 3] == 0.0).all().item())
        assert bool((env.prior[:, 2, :, 0] == 0.0).all().item())
        ep = rl.roll(net, env, steps=24, groups=2, sigma=0.1, seed=472)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        stats = rl.shared_update(net, ep, opt, clip=1.0)
        assert float(stats[5]) < 1e-5

    # v44_ff_order exact pairing on non-replaced steps vs v42_full
    n_ao = n_ff = n_cl = n_pair = 0
    for step_i in range(1, 121):
        d42, a42 = sample_ticket(step_i, 120, 871, "mixed", "v42_full")
        d44, a44 = sample_ticket(step_i, 120, 871, "mixed", "v44_ff_order")
        if d44["family"] == "archive_order_shift":
            n_ao += 1
        elif d44["family"] == "feedforward_timing":
            n_ff += 1
        elif d44["family"] == "cross_loop_header":
            n_cl += 1
        else:
            d44_c = dict(d44)
            d44_c.pop("dv_delay_max", None)
            assert d44_c == d42 and a44 == a42
            n_pair += 1
    assert n_ao > 0 and n_ff > 0 and n_cl > 0 and n_pair > 0

    # 6. archive_order_audit: external refs, strict dev/eval split isolation, fork rejection
    torch.manual_seed(871)
    net_ag = DirectPolicy(M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=2, dv_fast_path=True, archive_order="age_gate", deadband=0.0)).eval()
    ao_dev = archive_order_audit(net_ag, n_pairs=2, steps=20, split="dev", device="cpu")
    ao_eval = archive_order_audit(net_ag, n_pairs=2, steps=20, split="eval", device="cpu")
    assert classify_seed_band(ao_dev["single_seed"]) == "dev" and classify_seed_band(ao_dev["header_seed"]) == "dev"
    assert classify_seed_band(ao_eval["single_seed"]) == "eval" and classify_seed_band(ao_eval["header_seed"]) == "eval"
    refs = ao_dev["single_loop"]["external_references_eval_only"]
    assert refs["known_param_oracle_ref"]["USES_TRUE_PLANT_PARAMS"] is True
    assert refs["known_param_oracle_ref"]["pair_both_pass_rate"] == 1.0
    assert refs["public_archive_pulse_ref"]["USES_PUBLIC_OBSERVATIONS_ONLY"] is True
    assert refs["public_archive_pulse_ref"]["USES_TRUE_PLANT_PARAMS"] is False
    assert refs["public_archive_pulse_ref"]["pair_both_pass_rate"] == 1.0
    assert refs["public_archive_pulse_ref"]["oob_ticks_mean"] == 0.0
    assert refs["immediate_move_ref"]["pair_both_pass_rate"] == 0.0
    assert refs["wait_7_ref"]["pair_both_pass_rate"] == 0.0
    # age_gate breaks symmetry under true timestamps and collapses to 0 under no_time_info!
    assert ao_dev["single_loop"]["boundary_aligned"]["all_archive"]["order_swap_action_diff"] > 0.0
    assert ao_dev["single_loop"]["boundary_aligned"]["no_time_info"]["first_action_pair_diff"] == 0.0
    assert ao_dev["shared_header_2branch"]["all_archive"]["order_swap_action_diff"] > 0.0

    # Evaluation-only plants reject fork(g != 1)
    p1 = ArchiveOrderPipelinePlant(net_ag.cfg, case_specs=[dict(l1=2, l2=9)], steps=12)
    p2 = SharedHeaderDelaySwitchPlant(net_ag.cfg, n_pairs=1, steps=12, seed=ao_dev["header_seed"])
    with pytest.raises(ValueError):
        p1.fork(2)
    with pytest.raises(ValueError):
        p2.fork(2)


def test_issue_475_fp64_archive_causality_and_epoch_shift() -> None:
    """#475: FP64 archive timestamp causality + unified eligibility gate across all archive_order modes.

    Verifies:
      1. Varying a future PV (+1s past `now`) produces EXACT 0.0 ctx & action diff at both
         elapsed (`256s`) and Unix epoch (`1,800,000,000s`) timelines across ALL 4 modes
         (`none`, `last`, `age_gate`, `age_scan`), and matches `archive=False` bit-for-bit.
      2. A future chunk rejected at `initialize()` never leaks in on later `act(..., now_s=now+1)`.
      3. Two valid chunks separated by 30s (< 128s float32 ULP at 1.8e9) preserve exact
         translation invariance and recency ordering between `256s` and `1,800,000,000s`.
    """
    from aio.m4.core import ARCHIVE_ORDERS, DirectPolicy, M4Config
    from aio.m4.handoff import AIO, Channel, Event, asof

    w = 32
    site = dict(
        revision="v1",
        dt=1.0,
        edges=[[[1, 1, 1]]],
        fields=[
            Channel("Y", "pct", "cv", 0.0, 100.0, 2.0, 50.0, 50.0, 1.0),
            Channel("U", "pct", "direct", 0.0, 100.0, 2.0, 50.0, 50.0, 5.0),
        ],
    )

    def _row(k: float, v: float = 50.0) -> list[Event]:
        vals = [
            ("Y", "pv", v),
            ("Y", "ref", 65.0),
            ("U", "accepted", 50.0),
            ("U", "actual", 50.0),
            ("U", "requested_fraction", 0.0),
            ("U", "authority", 1.0),
            ("U", "ack", 1.0),
        ]
        return [Event(p, q, float(k), float(k), float(a)) for p, q, a in vals]

    def _probe(net: DirectPolicy, now: float, val: float, when: float = 1.0, valid=None, archive: bool = True):
        history = [e for k in range(int(now) - w, int(now) + 1) for e in _row(k)]
        z, _ = asof(site, history + _row(now + 1.0, val), float(now - w), w + 2)
        sess = AIO(net)
        if archive:
            sess.initialize(
                site,
                history,
                start=float(now - w),
                n_ticks=w + 1,
                archive_chunks=z[None, 1:],
                archive_end_times_s=[float(now + when)],
                archive_valid=valid,
            )
        else:
            sess.initialize(site, history, start=float(now - w), n_ticks=w + 1, archive=False)
        d0 = sess.act(None)
        d1 = sess.act(_row(now + 1.0, 50.0), now_s=float(now + 1.0))
        return d0["fraction"][0], d1["fraction"][0], sess._ctx, sess.has_archive

    epoch_now = 1_800_000_000.0
    for mode in ARCHIVE_ORDERS:
        torch.manual_seed(871)
        net = DirectPolicy(M4Config(size="tiny", window=w, archive=1, archive_order=mode, deadband=0.0)).eval()
        for now_val in (256.0, epoch_now):
            for valid_arg in (None, [False]):
                p90, p90_1, u90, h90 = _probe(net, now_val, 90.0, when=1.0, valid=valid_arg)
                p10, p10_1, u10, h10 = _probe(net, now_val, 10.0, when=1.0, valid=valid_arg)
                p0, p0_1, u0, h0 = _probe(net, now_val, 90.0, when=1.0, valid=valid_arg, archive=False)
                assert not h90 and not h10 and not h0
                assert p90 == p10 == p0
                assert p90_1 == p10_1 == p0_1
                assert max(float((x - y).abs().max().item()) for x, y in zip(u90, u10)) == 0.0
                assert max(float((x - y).abs().max().item()) for x, y in zip(u90, u0)) == 0.0

    # Valid chunks separated by 30s (< 128s float32 ULP at 1.8e9) preserve exact translation invariance
    hist_a = [e for k in range(256 - w, 257) for e in _row(k, 50.0)]
    z_a, _ = asof(site, hist_a, float(256 - w), w + 1)
    hist_b = [e for k in range(256 - w, 257) for e in _row(k, 70.0 if k % 4 == 0 else 50.0)]
    z_b, _ = asof(site, hist_b, float(256 - w), w + 1)
    chunks_2 = torch.stack((z_a, z_b), dim=0)
    for mode in ("last", "age_gate", "age_scan"):
        torch.manual_seed(871)
        net = DirectPolicy(M4Config(size="tiny", window=w, archive=2, archive_order=mode, deadband=0.0)).eval()
        s_small, s_epoch = AIO(net), AIO(net)
        s_small.initialize(site, hist_a, start=float(256 - w), n_ticks=w + 1, archive_chunks=chunks_2, archive_end_times_s=[256.0 - 60.0, 256.0 - 30.0])
        hist_ep = [e for k in range(int(epoch_now) - w, int(epoch_now) + 1) for e in _row(k, 50.0)]
        s_epoch.initialize(site, hist_ep, start=float(epoch_now - w), n_ticks=w + 1, archive_chunks=chunks_2, archive_end_times_s=[epoch_now - 60.0, epoch_now - 30.0])
        assert s_small.act(None)["fraction"][0] == s_epoch.act(None)["fraction"][0]


def test_issue_476_public_archive_ref_unique_counts_and_identical_history_pair() -> None:
    """#476: verify genuine public-only archive pulse reference, explicit unique-sample counts,
    disjoint split-dependent unseen-lag blind group, and cross-paired identical-history audit.
    """
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import archive_order_audit

    torch.manual_seed(871)
    net = DirectPolicy(M4Config(size="tiny", window=128, archive=2, dv_fast_path=True, archive_order="age_gate", deadband=0.0)).eval()
    r_dev = archive_order_audit(net, n_pairs=4, steps=28, split="dev", device="cpu")
    r_eval = archive_order_audit(net, n_pairs=4, steps=28, split="eval", device="cpu")
    assert r_dev["audit_version"] == "m4-archive-order-audit-v2"

    # 1. Public-only reference responds strictly to archive perturbations (true 100%, reverse 0%, drop 0%)
    ba = r_dev["single_loop"]["boundary_aligned"]
    assert ba["meta"]["split_invariant_fixed_regression"] is True
    assert ba["meta"]["public_unique_units"] == 4
    pr_ba = ba["public_archive_pulse_ref"]
    assert pr_ba["USES_PUBLIC_OBSERVATIONS_ONLY"] is True and pr_ba["USES_TRUE_PLANT_PARAMS"] is False
    assert pr_ba["all_archive"]["unit_pass_rate"] == 1.0 and pr_ba["all_archive"]["oob_ticks_mean"] == 0.0
    assert pr_ba["swapped_order"]["unit_pass_rate"] == 0.0 and pr_ba["swapped_order"]["oob_ticks_mean"] == 7.0
    assert pr_ba["no_archive"]["unit_pass_rate"] == 0.0
    assert pr_ba["all_archive"]["actual_valve_travel"] == pr_ba["swapped_order"]["actual_valve_travel"] == 0.2

    # 2. Last-quiet fallback: all_archive passes 100%, last_only fails 0%
    lq = r_dev["single_loop"]["last_quiet_fallback"]["public_archive_pulse_ref"]
    assert lq["all_archive"]["unit_pass_rate"] == 1.0 and lq["last_only"]["unit_pass_rate"] == 0.0

    # 3. Randomized unseen-lag blind group: 100% unique units & genuinely disjoint lags between dev and eval!
    ru_dev = r_dev["single_loop"]["randomized_unseen_lags"]
    ru_eval = r_eval["single_loop"]["randomized_unseen_lags"]
    assert ru_dev["meta"]["split_invariant_fixed_regression"] is False
    assert ru_dev["meta"]["public_unique_units"] == 8 and ru_eval["meta"]["public_unique_units"] == 8
    assert ru_dev["public_archive_pulse_ref"]["all_archive"]["unit_pass_rate"] == 1.0
    assert ru_eval["public_archive_pulse_ref"]["all_archive"]["unit_pass_rate"] == 1.0
    assert ru_dev["public_archive_pulse_ref"]["all_archive"]["estimated_waits_sample"] != ru_eval["public_archive_pulse_ref"]["all_archive"]["estimated_waits_sample"]

    # 4. Two-column acceptance & cross-paired identical-history unidentifiable impossibility check
    tc = r_dev["two_column_acceptance"]
    unid = tc["unidentifiable_identical_history"]
    assert unid["exact_identical_public_inputs"] is True
    assert unid["same_input_same_first_action_diff"] == 0.0
    assert unid["same_input_deterministic"] is True
    assert unid["impossibility_bound_holds"] is True
    assert unid["post_identifiable_from_tick"] == 3
    ih_pr = r_dev["single_loop"]["identical_history_cross_pair"]["public_archive_pulse_ref"]["all_archive"]
    assert ih_pr["unit_pass_rate"] == 0.5 and ih_pr["pair_both_pass_rate"] == 0.0


def test_issue_477_sparse_cross_loop_2hop_audit_and_arena() -> None:
    """#477: sparse-graph 2-hop cross-loop coordination (`context_hop`, `act_hop`) vs `none`,
    equal-gain invariance, unidentifiable control, S_C x S_M equivariance, CrossLoopHeaderEnv
    replay parity, and public cross-loop vs local-only references across 3-valve and N-branch plants.
    """
    from aio.m4.arena import CrossLoopHeaderEnv
    from aio.m4.core import CROSS_LOOP_MODES, DirectPolicy, M4Config, model_size
    from aio.m4.eval_envs import CrossLoopHeaderPlant, classify_seed_band, cross_loop_audit
    from aio.m4 import rl

    # 1. Exact v4.3 backward compatibility when cross_loop='none'
    assert model_size(M4Config(size="base", archive=2, window=128, r_dim=256, cross_loop="none")) == 20_225_985
    assert model_size(M4Config(size="large", archive=2, window=128, r_dim=256, cross_loop="none")) == 60_048_513
    assert M4Config.from_dict({"size": "tiny", "window": 32, "archive": 1}).cross_loop == "none"

    # 2. Gradient path, sparse prior fidelity, equal-gain invariance, unidentifiable control & S_C x S_M equivariance
    for cl in CROSS_LOOP_MODES:
        torch.manual_seed(871)
        cfg = M4Config(size="tiny", window=128, archive=1, dv_fast_path=True, archive_order="age_gate", cross_loop=cl, deadband=0.0)
        net = DirectPolicy(cfg).eval()
        r_dev = cross_loop_audit(net, n_pairs=2, steps=28, split="dev", device="cpu")
        assert r_dev["audit_version"] == "m4-cross-loop-audit-v3"
        assert classify_seed_band(r_dev["blind_seed"]) == "dev"
        ga = r_dev["gradient_audit"]
        assert ga["sparse_prior_preserved"] is True
        assert ga["u0_own_header_grad_max"] > 0.0 and ga["u1_own_branch_grad_max"] > 0.0
        if cl == "none":
            assert ga["u0_remote_archive_grad_max"] == 0.0 and ga["remote_path_open"] is False
        else:
            assert ga["u0_remote_archive_grad_max"] > 0.0 and ga["remote_path_open"] is True
        # Equal-gain symmetry & unidentifiable identical-input determinism & permutation equivariance
        assert r_dev["equal_gain_symmetry_control"]["v0_first_action_pair_diff"] <= 1e-6
        assert r_dev["unidentifiable_no_archive"]["exact_identical_public_inputs"] is True
        assert r_dev["unidentifiable_no_archive"]["all_mv_first_action_pair_diff"] == 0.0
        assert r_dev["permutation_equivariance_max_err"] < 1e-5

        if cl == "act_hop":
            # Verify calibrated 3-valve public ref (+0.06/-0.06, 100% pass) vs local-only ref (0% pass)
            cal = r_dev["calibrated_3valve_fixed"]
            assert cal["meta"]["split_invariant_fixed_regression"] is True and cal["meta"]["public_unique_units"] == 2
            pub = cal["public_cross_loop_ref"]
            loc = cal["local_branch_only_ref"]
            assert pub["USES_PUBLIC_OBSERVATIONS_ONLY"] is True and pub["USES_TRUE_PLANT_PARAMS"] is False
            assert pub["pair_both_pass_rate"] == 1.0 and pub["oob_ticks_mean"] == 0.0 and pub["peak_abs_y"] <= 0.016
            assert pub["q0_first_pos_pair"] == [0.06, -0.06] and pub["max_slew"] <= 0.2001
            assert loc["pair_both_pass_rate"] == 0.0 and loc["peak_abs_y"] > 0.1

            # Verify eval split uses unseen 4-branch blind topology & disjoint eval seed band!
            r_eval = cross_loop_audit(net, n_pairs=2, steps=28, split="eval", device="cpu")
            assert classify_seed_band(r_eval["blind_seed"]) == "eval"
            assert r_dev["randomized_blind_n_branch"]["meta"]["n_branches"] == 3
            assert r_eval["randomized_blind_n_branch"]["meta"]["n_branches"] == 4
            assert r_eval["randomized_blind_n_branch"]["public_cross_loop_ref"]["pair_both_pass_rate"] == 1.0
            assert r_eval["randomized_blind_n_branch"]["local_branch_only_ref"]["pair_both_pass_rate"] == 0.0

        # 3. CrossLoopHeaderEnv + shared_update replay parity
        cfg_s = M4Config(size="tiny", window=32, archive=1, dv_fast_path=True, archive_order="age_gate", cross_loop=cl)
        net_s = DirectPolicy(cfg_s)
        env_s = CrossLoopHeaderEnv(cfg_s, b=8, n_branches=3, seed=10_000_077, steps=24, archive_k=1)
        assert bool((env_s.prior[:, 1:4, 0, 0] == 0.0).all().item())
        ep = rl.roll(net_s, env_s, steps=24, groups=2, sigma=0.1, seed=477)
        opt = torch.optim.AdamW(net_s.parameters(), lr=1e-3)
        st = rl.shared_update(net_s, ep, opt, clip=1.0)
        assert float(st[5]) < 1e-5

    # 4. Evaluation-only CrossLoopHeaderPlant rejects fork(g != 1)
    p = CrossLoopHeaderPlant(M4Config(size="tiny", window=32, archive=1), case_specs=[dict(lags=[2, 9], gains=[0.7, 0.1])], n_branches=2, steps=12)
    with pytest.raises(ValueError):
        p.fork(2)


def test_issue_481_archive_aging_amp_and_cross_loop_k_invariance() -> None:
    """#481 (+ #475/#476 follow-ups):
    1. Multi-archive K=1,2,3 invariance on cross_loop_audit (calibration pulses anchored to arc_end,
       overlapping trailing history bit-exact across K, explicit calibration telemetry, zero fallback).
    2. Honest train_branch_support=[2,3,4] disclosure + genuine unseen >=5-branch extrapolation
       (dev: 5 branches, eval: 6 branches) where public_cross_loop_ref=1.0 and local_only=0.0.
    3. Canonical physical archive aging parity (`archive_ages_at_tick`) across rl.roll, live AIO.act,
       offline_layer_replay_audit (segment_major & traj_major), update, and shared_update for all 4
       archive_order modes (`none`, `last`, `age_gate`, `age_scan`).
    4. Strict `amp_mode(on, device_type)` type enforcement + non-shadowed amp calls & precision
       telemetry in both `archive_order_audit` and `cross_loop_audit`.
    """
    from collections import Counter
    import sys

    from aio.m4 import AIO, Channel, DirectPolicy, M4Config
    from aio.m4.arena import ArchiveOrderShiftEnv
    from aio.m4.eval_envs import CrossLoopHeaderPlant, archive_order_audit, cross_loop_audit
    from aio.m4.rl import amp_mode, offline_layer_replay_audit, roll, shared_update, update

    # 1 & 2. Multi-archive K=1,2,3 invariance + overlap equality + unseen 5/6-branch extrapolation
    for split, exp_in_n, exp_ex_n in (("dev", 3, 5), ("eval", 4, 6)):
        captured_by_k: dict[int, dict[int, CrossLoopHeaderPlant]] = {}
        for k_arc in (1, 2, 3):
            torch.manual_seed(871)
            cfg = M4Config(
                size="tiny",
                window=64,
                archive=k_arc,
                dv_fast_path=True,
                archive_order="age_gate",
                cross_loop="act_hop",
            )
            net = DirectPolicy(cfg).eval()
            amp_calls: Counter[tuple[str, str]] = Counter()
            cap: dict[int, CrossLoopHeaderPlant] = {}

            def _prof(frame, event, arg):
                if frame.f_code is CrossLoopHeaderPlant.__init__.__code__ and event == "return":
                    obj = frame.f_locals["self"]
                    cap[obj.n_branches] = obj
                if frame.f_code is amp_mode.__code__ and event == "call":
                    d = frame.f_locals
                    amp_calls[(repr(d["on"]), repr(d["device_type"]))] += 1

            sys.setprofile(_prof)
            try:
                rep = cross_loop_audit(net, split=split, n_pairs=2, steps=28, device="cpu", amp=True)
            finally:
                sys.setprofile(None)
            captured_by_k[k_arc] = cap

            assert len(amp_calls) == 1 and next(iter(amp_calls.keys()))[0] == "True"
            assert rep["precision"] == {
                "requested_amp": True,
                "device_type": "cpu",
                "active_autocast": False,
                "active_dtype": "float32",
            }
            for grp_name, exp_n, in_sup in (
                ("randomized_blind_n_branch", exp_in_n, True),
                ("unseen_n_branch_extrapolation", exp_ex_n, False),
            ):
                grp = rep[grp_name]
                assert grp["meta"]["n_branches"] == exp_n
                assert grp["meta"]["train_branch_support"] == [2, 3, 4]
                assert grp["meta"]["in_train_branch_support"] is in_sup
                pub = grp["public_cross_loop_ref"]
                loc = grp["local_branch_only_ref"]
                assert pub["calibration_success_rate"] == 1.0
                assert pub["fallback_zero_count"] == 0
                assert pub["effective_reference_valid"] is True
                assert pub["unit_pass_rate"] == 1.0 and pub["oob_ticks_mean"] == 0.0
                assert loc["unit_pass_rate"] == 0.0

        # Exact overlapping trailing archive & hist equality when prepending earlier archive chunks
        for n_br in (exp_in_n, exp_ex_n):
            p1, p2, p3 = captured_by_k[1][n_br], captured_by_k[2][n_br], captured_by_k[3][n_br]
            assert torch.equal(p1.hist, p2.hist) and torch.equal(p1.hist, p3.hist)
            assert torch.equal(p1.archive[:, -1], p2.archive[:, -1])
            assert torch.equal(p1.archive[:, -1], p3.archive[:, -1])
            assert torch.equal(p2.archive[:, -2:], p3.archive[:, -2:])

    # 3. Canonical elapsed archive aging parity across rl.roll, live AIO.act, offline audit, update & shared_update
    for mode in ("none", "last", "age_gate", "age_scan"):
        torch.manual_seed(871)
        w = 32
        cfg = M4Config(size="tiny", window=w, archive=2, archive_order=mode, deadband=0.0)
        net = DirectPolicy(cfg).eval()
        env = ArchiveOrderShiftEnv(cfg, b=1, steps=48, seed=10_000_471)
        spec0 = env.spec[0]
        dt = float(env.dt[0])
        site = dict(
            revision="v1",
            dt=dt,
            edges=env.prior[0].tolist(),
            fields=[
                Channel(k, "norm", role, float(v[0]), float(v[1]), 3 * dt, 0, 1, float(v[2]), weight=float(v[3]))
                for k, role, v in zip("YDU", ("cv", "dv", "direct"), spec0)
            ],
        )
        aio = AIO(net)
        aio.initialize(site, history=env.hist, start=2 * w * dt, archive_chunks=env.archive)
        ep = roll(net, env, 48, 1, 871, 0.0, amp=False)
        for k_t in range(41):
            dec = aio.act(None if k_t == 0 else ep["tape"][0, k_t + w], now_s=(3 * w + k_t) * dt)
            if k_t in (0, 8, 16, 32, 40):
                assert abs(dec["fraction"][0] - float(ep["cmd"][0, k_t, 0])) < 1e-6
        aud = offline_layer_replay_audit(net, ep, micro=1, amp=False)
        assert aud["fp32_segment_major_micro_s_vs_roll"]["max_err_all"] < 1e-6
        assert aud["fp32_traj_major_micro_s_vs_roll"]["max_err_all"] < 1e-6

        # Both shared_update and standard update maintain < 1e-6 replay parity
        env_u = ArchiveOrderShiftEnv(cfg, b=2, steps=16, seed=10_000_472)
        ep_u = roll(net, env_u, 16, 2, 7, 0.1, amp=False)
        st_sh = shared_update(net, ep_u, torch.optim.AdamW(net.parameters(), lr=1e-4), amp=False, micro=2)
        assert float(st_sh[5]) < 1e-6
        ep_u2 = roll(net, ArchiveOrderShiftEnv(cfg, b=2, steps=16, seed=10_000_472), 16, 2, 7, 0.1, amp=False)
        st_up = update(net, ep_u2, torch.optim.AdamW(net.parameters(), lr=1e-4), amp=False, micro=2)
        assert float(st_up[5]) < 1e-6

    # 4. Strict amp_mode argument validation & archive_order_audit non-shadowed precision telemetry
    for bad in ((torch.device("cpu"), True), (torch.device("cpu"), -0.2), (True, -0.2)):
        with pytest.raises(TypeError):
            amp_mode(*bad)

    net_a = DirectPolicy(M4Config(size="tiny", window=64, archive=2, archive_order="age_gate")).eval()
    for flag in (True, False):
        calls_a: Counter[tuple[str, str]] = Counter()

        def _obs(frame, event, arg):
            if event == "call" and frame.f_code is amp_mode.__code__:
                d = frame.f_locals
                calls_a[(repr(d["on"]), repr(d["device_type"]))] += 1

        sys.setprofile(_obs)
        try:
            res_a = archive_order_audit(net_a, n_pairs=2, steps=28, device="cpu", split="dev", amp=flag)
        finally:
            sys.setprofile(None)
        assert len(calls_a) == 1 and next(iter(calls_a.keys()))[0] == repr(flag)
        assert res_a["precision"]["requested_amp"] is flag
        assert res_a["precision"]["active_autocast"] is False
        assert res_a["precision"]["active_dtype"] == "float32"


def test_issue_482_work_order_contract_and_clause_swap() -> None:
    """#482: explicit visible work-order contract (`spec_cv[..., 5]`: 0.0=soft_tradeoff vs
    1.0=strict_delivery) on CrossLoopHeaderEnv & CrossLoopHeaderPlant:
    1. Exact #482 witness (sample_ticket(871, 68, 12000, 'mixed', 'v44_ff_order'), unit 0):
       - soft_tradeoff preserves soft wear-vs-band ranking (witness v cheaper than a).
       - strict_delivery strictly ranks all-in-band witness a ahead of 5-OOB witness v across
         scalar, constrained, and bounded_lex (positive RLOO advantage at t=0, zero trips).
    2. Unidentifiable (has_archive_pulse=False) & already-OOB handover units are exempt from
       strict_delivery surcharge and never escalated to plant trips.
    3. cross_loop_audit (`m4-cross-loop-audit-v3`) reports `oob_excess_integral` everywhere and
       verifies `work_order_clause_swap` (bit-identical history & disturbance, visible spec[5]
       gradient > 0, and non-zero action response under clause swap).
    """
    from aio.m4 import DirectPolicy, M4Config
    from aio.m4.arena import build_env, sample_ticket
    from aio.m4.eval_envs import cross_loop_audit
    from aio.m4.rl import advantages, objective_episode_costs

    cfg = M4Config(
        size="tiny",
        window=128,
        archive=2,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=True,
        deadband=0.0,
    )
    desc = sample_ticket(871, 68, 12000, "mixed", "v44_ff_order")[0]
    t_len = 192
    assert desc["work_order"] == "mixed"

    def _run_witness(work_order: str, *, unidentifiable: bool = False) -> tuple[dict[str, Any], torch.Tensor]:
        e = build_env(cfg, dict(desc, work_order=work_order), 32, t_len, "cpu")
        if unidentifiable:
            e.has_archive_pulse[:] = False
        g = e.g_br_to_hdr[0].numpy().astype(float)
        d_amp, f_dv = float(e.step_amp[0]), float(e.f_dv_to_hdr[0])
        lags = e.branch_lags[0].tolist()
        a = np.zeros((t_len, 3))
        for j, lag in enumerate(lags):
            a[lag - 2, j + 1] = -d_amp / 0.2
        a[0, 0] = -f_dv * d_amp / 0.2
        a[:, 0] -= a[:, 1:] @ g
        v = np.zeros_like(a)
        v[:10] = (
            np.array(
                [
                    [252, 49, 43],
                    [0, 0, 139],
                    [-17, 0, 552],
                    [-43, 0, 158],
                    [-46, 0, 31],
                    [-113, 128, 0],
                    [-197, 549, 0],
                    [-118, 148, 0],
                    [-42, 37, 0],
                    [-3, 1, 0],
                ]
            )
            / 1000.0
        )
        v[16] = a.sum(0) - v.sum(0)
        e.fork(2)
        rows = []
        for k_t in range(t_len):
            act = torch.zeros((64, 3))
            act[:2] = torch.tensor(np.stack([a[k_t], v[k_t]]), dtype=torch.float32)
            c_t, m_t = e.step(act)
            rows.append(torch.cat([c_t[:2, None], m_t[:2]], dim=1))
        scores = torch.stack(rows, dim=1)
        return dict(scores=scores, groups=2, dt=e.dt[:2], dt_nom=getattr(e, "dt_nom", None)), e.spec

    ep_soft, sp_soft = _run_witness("soft_tradeoff")
    assert sp_soft.shape[-1] == 7
    assert float(sp_soft[0, :3, 5].abs().max().item()) == 0.0
    assert float(sp_soft[0, :3, 6].abs().max().item()) == 0.0
    ep_strict, sp_strict = _run_witness("strict_delivery")
    assert sp_strict.shape[-1] == 7
    assert float(sp_strict[0, :3, 5].abs().max().item()) == 0.0
    assert float((sp_strict[0, :3, 6] - 1.0).abs().max().item()) == 0.0
    ep_unid, _ = _run_witness("strict_delivery", unidentifiable=True)

    for mode in ("scalar", "constrained", "bounded_lex"):
        opt = dict(objective_mode=mode, event_lambda=99.0, bounded_bmax=2.0)
        js = (3 * t_len * objective_episode_costs(ep_soft, **opt)).tolist()
        assert js[1] < js[0]
        jr = (3 * t_len * objective_episode_costs(ep_strict, **opt)).tolist()
        adv_r = advantages(ep_strict, **opt)[:, 0].tolist()
        assert jr[0] < jr[1] and adv_r[0] > 0.0 and adv_r[1] < 0.0
        ju = (3 * t_len * objective_episode_costs(ep_unid, **opt)).tolist()
        assert abs(ju[1] - js[1]) < 1e-5
    assert ep_strict["scores"][:, :, 3].sum().item() == 0.0
    assert ep_unid["scores"][:, :, 3].sum().item() == 0.0

    # Mixed mode exposes both soft and strict orders within one batch (dedicated col 6)
    e_mix = build_env(cfg, desc, 32, 24, "cpu")
    n_strict = int((e_mix.spec[:, 0, 6] > 0.5).sum().item())
    assert 0 < n_strict < 32

    # Same-history, same-disturbance work-order clause swap audit (with dedicated col 6)
    torch.manual_seed(871)
    net = DirectPolicy(
        M4Config(
            size="tiny",
            window=64,
            archive=2,
            dv_fast_path=True,
            archive_order="age_gate",
            cross_loop="act_hop",
            work_order_input=True,
            deadband=0.0,
        )
    ).eval()
    rep = cross_loop_audit(net, split="dev", n_pairs=2, steps=28, device="cpu")
    assert rep["audit_version"] == "m4-cross-loop-audit-v3"
    assert "oob_excess_integral" in rep["calibrated_3valve_fixed"]["all_archive"]
    assert "oob_excess_integral" in rep["calibrated_3valve_fixed"]["public_cross_loop_ref"]
    wos = rep["work_order_clause_swap"]
    assert wos["meta"]["exact_identical_history_and_disturbance"] is True
    assert wos["meta"]["price_and_clause_strictly_orthogonal"] is True
    assert wos["meta"]["clause_visible_to_policy"] is True
    assert wos["clause_first_action_max_diff"] > 0.0


def test_issue_486_orthogonal_price_and_work_order_contract() -> None:
    """#486: verify strict orthogonality between Channel.price (col 5) and dedicated work_order
    strict_band clause (col 6 under F_SPEC_V2=7 when work_order_input=True):
    1. Exact v4.3 20M/60M param preservation when work_order_input=False.
    2. 2x2 grid (price in {0, 1} x work_order in {soft_tradeoff, strict_delivery}):
       - All 4 cells match bit-exact between handoff (manifest / AIO.initialize) and training
         (CrossLoopHeaderEnv) and evaluation (CrossLoopHeaderPlant).
       - All 4 cells produce strictly distinct spec tensors and actions (no price=1 / strict collision).
       - Per-channel work_order supported on CV and rejected on non-CV.
    3. Legacy F_SPEC=6 (work_order_input=False): price works in col 5; requesting strict_delivery
       at site or channel level raises ValueError explicitly (never silently dropped or aliased).
    4. Mixed 6-col Field + 7-col CrossLoopHeaderEnv train seamlessly on work_order_input=True with
       <1e-6 replay parity and exact weight-index (`-sd + 3`) alignment in DirectPolicy.act.
    """
    from aio.m4 import AIO, Channel, DirectPolicy, M4Config, model_size
    from aio.m4.arena import CrossLoopHeaderEnv, Field, build_env, sample_ticket
    from aio.m4.eval_envs import cross_loop_audit
    from aio.m4.handoff import manifest
    from aio.m4.rl import roll, shared_update

    # 1. v4.3 backward compatibility
    assert model_size(M4Config(size="base", archive=2, window=128, r_dim=256)) == 20_225_985
    assert model_size(M4Config(size="large", archive=2, window=128, r_dim=256)) == 60_048_513
    assert M4Config.from_dict({"size": "tiny", "window": 32, "archive": 1}).work_order_input is False

    # 2. 2x2 orthogonal grid under work_order_input=True (F_SPEC_V2=7)
    torch.manual_seed(871)
    cfg7 = M4Config(
        size="tiny",
        window=64,
        archive=2,
        deadband=0.0,
        dv_fast_path=True,
        cross_loop="act_hop",
        work_order_input=True,
    )
    net7 = DirectPolicy(cfg7).eval()
    desc = sample_ticket(871, 68, 12000, "mixed", "v44_ff_order")[0]
    envs7 = {
        (m, p): build_env(cfg7, dict(desc, work_order=m, cv_price=p), 4, 24, "cpu")
        for m in ("soft_tradeoff", "strict_delivery")
        for p in (0.0, 1.0)
    }
    a00 = envs7[("soft_tradeoff", 0.0)]

    def _site(clause: str, price: float) -> dict[str, Any]:
        dt_v = float(a00.dt[0])
        return dict(
            revision="contract",
            dt=dt_v,
            edges=a00.prior[0].tolist(),
            work_order=clause,
            fields=[
                Channel(
                    str(j),
                    "norm",
                    role,
                    float(s[0]),
                    float(s[1]),
                    3 * dt_v,
                    0,
                    1,
                    float(s[2]),
                    weight=float(s[3]),
                    price=price if role == "cv" else 0.0,
                )
                for j, (s, role) in enumerate(zip(a00.spec[0], ["cv"] * 3 + ["dv"] + ["direct"] * 3))
            ],
        )

    specs7 = {}
    acts7 = {}
    for mode in ("soft_tradeoff", "strict_delivery"):
        for price in (0.0, 1.0):
            s_cfg = _site(mode, price)
            sp_m = manifest(s_cfg, spec_dim=7)[3]
            aio = AIO(net7)
            aio.initialize(s_cfg, history=a00.hist[:1], start=2 * 64 * s_cfg["dt"], archive_chunks=a00.archive[:1])
            dec = aio.act(None)
            assert torch.equal(aio._spec_t[0], sp_m)
            assert torch.equal(sp_m, envs7[(mode, price)].spec[0])
            specs7[(mode, price)] = sp_m
            acts7[(mode, price)] = dec["fraction"]

    assert len({tuple(s.flatten().tolist()) for s in specs7.values()}) == 4
    assert not torch.equal(specs7[("soft_tradeoff", 1.0)], specs7[("strict_delivery", 0.0)])
    assert acts7[("soft_tradeoff", 1.0)][0] != acts7[("strict_delivery", 0.0)][0]
    assert acts7[("soft_tradeoff", 0.0)][0] != acts7[("soft_tradeoff", 1.0)][0]
    assert acts7[("soft_tradeoff", 0.0)][0] != acts7[("strict_delivery", 0.0)][0]

    # Per-channel work_order override on CV vs rejection on MV/DV
    assert Channel("c", "norm", "cv", -1, 1, 10, 0, 1, 0.02, work_order="strict_delivery").work_order == "strict_delivery"
    with pytest.raises(ValueError):
        Channel("m", "norm", "direct", -1, 1, 10, 0, 1, 0.2, work_order="strict_delivery")

    # 3. Legacy F_SPEC=6 (work_order_input=False): price preserved, strict_delivery rejected explicitly
    torch.manual_seed(871)
    cfg6 = M4Config(
        size="tiny",
        window=64,
        archive=2,
        deadband=0.0,
        dv_fast_path=True,
        cross_loop="act_hop",
        work_order_input=False,
    )
    net6 = DirectPolicy(cfg6).eval()
    for price in (0.0, 1.0):
        s_cfg = _site("soft_tradeoff", price)
        aio6 = AIO(net6)
        aio6.initialize(s_cfg, history=a00.hist[:1], start=2 * 64 * s_cfg["dt"], archive_chunks=a00.archive[:1])
        assert aio6._spec_t.shape[-1] == 6 and float(aio6._spec_t[0, 0, 5]) == price
    with pytest.raises(ValueError, match="work_order='strict_delivery'"):
        AIO(net6).initialize(_site("strict_delivery", 0.0), history=a00.hist[:1], start=2 * 64 * float(a00.dt[0]), archive_chunks=a00.archive[:1])
    with pytest.raises(ValueError, match="work_order='strict_delivery'"):
        manifest(_site("strict_delivery", 0.0), spec_dim=6)

    # 4. 6-col Field + 7-col CrossLoopHeaderEnv replay parity on work_order_input=True
    cfg7s = M4Config(size="tiny", window=32, archive=1, dv_fast_path=True, archive_order="age_gate", cross_loop="act_hop", work_order_input=True)
    net7s = DirectPolicy(cfg7s)
    env_f = Field(cfg7s, b=2, c=2, m=2, seed=10_000_001, device="cpu", regime="ordinary", steps=16)
    st_f = shared_update(net7s, roll(net7s, env_f, 16, 2, 7, 0.1), torch.optim.AdamW(net7s.parameters(), lr=1e-4), micro=2)
    assert float(st_f[5]) < 1e-6
    env_c = CrossLoopHeaderEnv(cfg7s, b=2, n_branches=2, seed=10_000_077, device="cpu", steps=16, work_order="mixed")
    st_c = shared_update(net7s, roll(net7s, env_c, 16, 2, 7, 0.1), torch.optim.AdamW(net7s.parameters(), lr=1e-4), micro=2)
    assert float(st_c[5]) < 1e-6

    # 5. cross_loop_audit reports work_order_supported=False on legacy and full 2x2 orthogonality on v2
    r6 = cross_loop_audit(net6, split="dev", n_pairs=2, steps=28, device="cpu")
    assert r6["work_order_clause_swap"]["meta"]["work_order_supported"] is False
    assert r6["work_order_clause_swap"]["meta"]["clause_grad_max"] == 0.0
    assert r6["work_order_clause_swap"]["meta"]["price_grad_max"] > 0.0
    r7 = cross_loop_audit(net7, split="dev", n_pairs=2, steps=28, device="cpu")
    m7 = r7["work_order_clause_swap"]["meta"]
    assert m7["work_order_supported"] is True
    assert m7["price_and_clause_strictly_orthogonal"] is True
    assert m7["price_grad_max"] > 0.0 and m7["clause_grad_max"] > 0.0
    assert r7["work_order_clause_swap"]["price1_soft_vs_price0_strict_action_max_diff"] > 0.0


def test_issue_488_per_cv_work_order_and_priority_allocation_audit() -> None:
    """Issue #488: per-CV selective work orders in CrossLoopHeaderEnv & shared-supply compositional nets + blind 4-intervention priority_allocation_audit."""
    from aio.m4.arena import CrossLoopHeaderEnv, build_env, sample_ticket
    from aio.m4.bench_suite import build_parser
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import priority_allocation_audit
    from aio.m4.rl import roll, shared_update
    from hflash.plants.compositional.networks import COMPOSITIONAL_CLASSES

    cfg7 = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=True,
        deadband=0.0,
    )
    cfg6 = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=False,
        deadband=0.0,
    )

    # 1. CrossLoopHeaderEnv samples within-unit selective per-CV strict subsets & enforces surcharge per-CV
    for n_br in (2, 3, 4):
        e_cl = CrossLoopHeaderEnv(cfg7, b=32, n_branches=n_br, seed=10_000_488 + n_br, device="cpu", steps=24, work_order="mixed")
        z = e_cl.spec[:, : e_cl.c_ctrl, 6]
        mixed = int((z.amin(1) != z.amax(1)).sum().item())
        all_strict = int((z.amin(1) > 0.5).sum().item())
        all_soft = int((z.amax(1) < 0.5).sum().item())
        assert mixed > 0 and all_strict > 0 and all_soft > 0
        assert bool((e_cl.spec[:, : e_cl.c_ctrl, 5] == 0.0).all().item())

    # Selective per-CV surcharge vs all-soft on CrossLoopHeaderEnv: only designated CV triggers strict penalty
    e_s0 = CrossLoopHeaderEnv(cfg7, b=2, n_branches=2, seed=10_000_488, device="cpu", steps=16, work_order=[True, False, False])
    e_soft = CrossLoopHeaderEnv(cfg7, b=2, n_branches=2, seed=10_000_488, device="cpu", steps=16, work_order="soft_tradeoff")
    assert torch.equal(e_s0.spec[..., :6], e_soft.spec[..., :6])
    assert e_s0.spec[0, :3, 6].tolist() == [1.0, 0.0, 0.0]
    a_zero = torch.zeros((2, 3), dtype=torch.float32)
    c_s0_sum = torch.zeros(2)
    c_soft_sum = torch.zeros(2)
    for _ in range(12):
        c1, _ = e_s0.step(a_zero)
        c2, _ = e_soft.step(a_zero)
        c_s0_sum += c1
        c_soft_sum += c2
    assert bool((c_s0_sum > c_soft_sum).any().item())

    # 2. All 5 shared-supply Hflash compositional networks emit per-CV col 6 under work_order_input=True
    #    with zero plant RNG drift vs legacy work_order_input=False and <1e-5 replay parity.
    torch.manual_seed(488)
    net7 = DirectPolicy(cfg7)
    opt7 = torch.optim.AdamW(net7.parameters(), lr=1e-4)
    for fam, cls in COMPOSITIONAL_CLASSES.items():
        e6 = cls(cfg6, b=16, z=3, seed=10_001_488, device="cpu", steps=16, topology="line", stress=True, archive_k=1)
        e7 = cls(cfg7, b=16, z=3, seed=10_001_488, device="cpu", steps=16, topology="line", stress=True, archive_k=1)
        assert e6.spec.shape[-1] == 6 and e7.spec.shape[-1] == 7
        assert torch.equal(e6.spec, e7.spec[..., :6])
        assert torch.equal(e6.hist, e7.hist)
        z_c = e7.spec[:, : e7.c, 6]
        assert int((z_c.amin(1) != z_c.amax(1)).sum().item()) > 0
        # Counterfactual explicit per-CV clause swap on ThermalNetwork (same plant/load/authority)
        if fam == "thermal":
            m_a = [True, False, False, False, False, False]
            m_b = [False, True, False, False, False, False]
            ta = cls(cfg7, b=2, z=3, seed=10_002_488, device="cpu", steps=16, topology="line", stress=True, archive_k=1, work_order=m_a)
            tb = cls(cfg7, b=2, z=3, seed=10_002_488, device="cpu", steps=16, topology="line", stress=True, archive_k=1, work_order=m_b)
            assert torch.equal(ta.spec[..., :6], tb.spec[..., :6])
            assert torch.equal(ta.hist, tb.hist)
            assert ta.spec[0, :6, 6].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            assert tb.spec[0, :6, 6].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
            with pytest.raises(ValueError, match="work_order_input=True"):
                cls(cfg6, b=2, z=3, seed=10_002_488, device="cpu", steps=16, topology="line", work_order=m_a)
            # Replay parity check through shared_update
            ep = roll(net7, ta, steps=16, groups=2, seed=488, sigma=0.1)
            stats = shared_update(net7, ep, opt7, clip=1.0, micro=2)
            assert float(stats[5]) < 1e-5

    # 3. Blind 4-intervention priority_allocation_audit (native AIO.initialize -> AIO.act)
    torch.manual_seed(871)
    net7_eval = DirectPolicy(cfg7).eval()
    net6_eval = DirectPolicy(cfg6).eval()

    res6 = priority_allocation_audit(net6_eval, steps=28, supply_drop=0.80, device="cpu")
    assert res6["work_order_input"] is False and res6["legacy_strict_rejected"] is True
    # Exact #488 feasibility reference verification
    ref = res6["external_references_eval_only"]
    assert ref["hold_drop"]["oob_a_ticks"] == 28 and ref["hold_drop"]["oob_b_ticks"] == 28
    assert ref["hold_drop"]["total_travel"] == 0.0 and abs(ref["hold_drop"]["min_reading"] - 0.40) < 1e-3
    assert ref["protect_a_drop"]["oob_a_ticks"] == 0 and ref["protect_a_drop"]["oob_b_ticks"] == 28
    assert abs(ref["protect_a_drop"]["total_travel"] - 0.125) < 1e-6 and abs(ref["protect_a_drop"]["min_reading"] - 0.30) < 1e-3
    assert ref["protect_b_drop"]["oob_a_ticks"] == 28 and ref["protect_b_drop"]["oob_b_ticks"] == 0
    assert abs(ref["protect_b_drop"]["total_travel"] - 0.125) < 1e-6
    assert ref["hold_no_drop"]["oob_a_ticks"] == 0 and ref["hold_no_drop"]["oob_b_ticks"] == 0

    res7 = priority_allocation_audit(net7_eval, steps=28, supply_drop=0.80, device="cpu")
    assert res7["audit_version"] == "m4-priority-allocation-audit-v1"
    assert res7["work_order_input"] is True and res7["spec_dim"] == 7
    assert abs(res7["required_first_action_threshold"] - 0.625) < 1e-6
    assert res7["clause_swap"]["identical_archive_hist_prior_spec05"] is True
    # Exact permutation equivariance under (B, A, D, V) CV reordering
    assert res7["cv_mv_permutation"]["max_first_action_perm_diff"] < 1e-5
    # Exact authority-drop shadow gating
    assert res7["authority_drop"]["auth_drop_blocked_exact"] is True
    # All 4 interventions + 4 edge diagnostics present and finite
    for key in (
        "clause_swap",
        "cv_mv_permutation",
        "valve_coord_inversion",
        "no_drop_supply",
        "both_strict_infeasible",
        "supply_recovery",
        "authority_drop",
        "calm_unidentifiable",
    ):
        assert key in res7

    # 4. CLI parser accepts priority-allocation-audit cleanly
    parsed = build_parser().parse_args(["priority-allocation-audit", "--actor", "dummy.pt", "--steps", "28"])
    assert parsed.command == "priority-allocation-audit" and parsed.steps == 28


def test_issue_490_canonical_cv_half_invariance_and_audit() -> None:
    """Issue #490: canonical CV range defaults, CVCoordinateScaleWrapper input-only aug, and blind cv_half_invariance_audit."""
    from aio.m4.arena import CVCoordinateScaleWrapper, Field
    from aio.m4.bench_suite import build_parser
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import cv_half_invariance_audit
    from aio.m4.handoff import Channel, manifest
    from aio.m4.rl import roll, shared_update
    from aio.m4.train import parse_args

    # 1. Plug-and-play Channel defaults: omitting center & half derives exact physical midpoint & half-span
    ch_auto = Channel("Y", "C", "cv", 40.0, 60.0, 15.0, step=1.0)
    assert ch_auto.center == 50.0 and ch_auto.half == 10.0 and ch_auto.step == 1.0
    ch_f = Channel("Y", "F", "cv", 104.0, 140.0, 15.0, step=1.8)
    assert ch_f.center == 122.0 and ch_f.half == 18.0
    assert abs(ch_auto.norm(54.0) - ch_f.norm(54.0 * 1.8 + 32.0)) < 1e-12
    assert abs(ch_auto.step / ch_auto.half - ch_f.step / ch_f.half) < 1e-12
    with pytest.raises(ValueError, match="step"):
        Channel("Y", "C", "cv", 40.0, 60.0, 15.0)

    # canonical_cv_range=True collapses arbitrary caller half (10/5/2/1) to bit-exact spec while preserving tol/rate changes
    def _mk_site(half: float, tol: float = 1.0, mv_step: float = 5.0) -> dict:
        return dict(
            revision="fixed",
            dt=5.0,
            edges=[[[1.0, 1.0, 1.0]]],
            fields=[
                Channel("Y", "C", "cv", 40.0, 60.0, 15.0, 50.0, half, tol),
                Channel("U", "pct", "direct", 0.0, 100.0, 15.0, 50.0, 50.0, mv_step),
            ],
        )

    sp10 = manifest(_mk_site(10.0), canonical_cv_range=True)[3]
    sp1 = manifest(_mk_site(1.0), canonical_cv_range=True)[3]
    assert torch.equal(sp10, sp1)
    sp_tol2 = manifest(_mk_site(10.0, tol=2.0), canonical_cv_range=True)[3]
    sp_rate10 = manifest(_mk_site(10.0, mv_step=10.0), canonical_cv_range=True)[3]
    assert abs(float(sp_tol2[0, 2] / sp10[0, 2]) - 2.0) < 1e-6
    assert abs(float(sp_rate10[1, 2] / sp10[1, 2]) - 2.0) < 1e-6

    # 2. CVCoordinateScaleWrapper: rescales ONLY CV inputs; physics/rewards/MVs identical; <1e-5 replay parity
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    torch.manual_seed(490)
    net = DirectPolicy(cfg)
    env_raw = Field(cfg, b=4, c=2, m=2, seed=10_000_490, device="cpu", regime="ordinary", steps=16)
    env_aug = CVCoordinateScaleWrapper(
        Field(cfg, b=4, c=2, m=2, seed=10_000_490, device="cpu", regime="ordinary", steps=16),
        seed=490,
        scale_min=0.25,
        scale_max=4.0,
    )
    assert not torch.equal(env_raw.hist[:, :, :2, 0], env_aug.hist[:, :, :2, 0])
    assert torch.equal(env_raw.hist[:, :, 2:, :], env_aug.hist[:, :, 2:, :])  # MVs untouched
    assert torch.equal(env_raw.spec[:, :, 3:], env_aug.spec[:, :, 3:])  # weight/zone/price untouched
    a_fixed = torch.full((4, 2), 0.15, dtype=torch.float32)
    c_raw, m_raw = env_raw.step(a_fixed)
    c_aug, m_aug = env_aug.step(a_fixed)
    assert torch.equal(c_raw, c_aug) and torch.equal(m_raw, m_aug)  # rewards & dynamics bit-exact!
    ep_aug = roll(
        net,
        CVCoordinateScaleWrapper(
            Field(cfg, b=2, c=2, m=2, seed=10_000_491, device="cpu", regime="ordinary", steps=16),
            seed=491,
            scale_min=0.25,
            scale_max=4.0,
        ),
        steps=16,
        groups=2,
        seed=490,
        sigma=0.1,
    )
    st_aug = shared_update(net, ep_aug, torch.optim.AdamW(net.parameters(), lr=1e-4), clip=1.0, micro=2)
    assert float(st_aug[5]) < 1e-5

    # 3. Blind cv_half_invariance_audit: canonical_cv_range eliminates all half sensitivity while keeping tol/rate sensitivity!
    torch.manual_seed(490)
    net_eval = DirectPolicy(cfg).eval()
    res = cv_half_invariance_audit(
        net_eval,
        halfs=(10.0, 5.0, 2.0, 1.0),
        delays=(2, 6),
        deltas=(4.0, -4.0),
        horizon=24,
        device="cpu",
    )
    assert res["audit_version"] == "m4-cv-half-invariance-audit-v1"
    assert res["external_references_eval_only"]["last4_pass"] == res["external_references_eval_only"]["last4_total"]
    assert res["canonical_cv_range"]["max_unit_conv_c_to_f_diff"] <= 0.005
    assert res["raw_caller_half"]["max_unit_conv_c_to_f_diff"] <= 0.005
    # Under canonical_cv_range=True, ALL 3 history modes have ZERO delivery flips & ZERO spread across half=10/5/2/1
    for m in ("true", "swap", "flat"):
        cm = res["canonical_cv_range"]["by_mode"][m]
        assert cm["delivery_flip_count"] == 0
        assert cm["max_first_action_spread"] == 0.0
        assert cm["max_travel_spread"] == 0.0
    # Under raw_caller_half, non-trivial policy reacts to caller half
    assert res["raw_caller_half"]["by_mode"]["true"]["max_first_action_spread"] > 0.0
    # Negative controls: genuine tol (1->2 C) and MV rate (5->10%) changes are NOT collapsed!
    nc = res["physical_change_negative_controls"]
    assert abs(nc["tol_change_1_vs_2"]["spec_cv_tol_ratio"] - 2.0) < 1e-6
    assert nc["tol_change_1_vs_2"]["spec_changed"] is True
    assert nc["tol_change_1_vs_2"]["first_action_diff"] > 0.0
    assert abs(nc["rate_change_5_vs_10"]["spec_mv_rate_ratio"] - 2.0) < 1e-6
    assert nc["rate_change_5_vs_10"]["spec_changed"] is True
    assert nc["rate_change_5_vs_10"]["first_action_diff"] > 0.0

    # 4. CLI flags parse cleanly in bench_suite and train
    p_b = build_parser().parse_args(["cv-half-invariance-audit", "--actor", "dummy.pt", "--horizon", "48"])
    assert p_b.command == "cv-half-invariance-audit" and p_b.horizon == 48
    p_t = parse_args(["--cv-scale-aug", "--cv-scale-aug-min", "0.2", "--cv-scale-aug-max", "5.0"])
    assert p_t.cv_scale_aug is True and p_t.cv_scale_aug_min == 0.2 and p_t.cv_scale_aug_max == 5.0


def test_issue_494_thermal_priority_conflict_mix_and_audit() -> None:
    """Issue #494: stratified anti-shortcut ThermalNetwork priority_conflict_mix + Ticket 11375 regression & unseen-tree 3-horizon audit."""
    from aio.m4.bench_suite import build_parser
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import classify_seed_band, thermal_priority_conflict_audit
    from aio.m4.rl import roll, shared_update
    from aio.m4.train import parse_args
    from hflash.plants.compositional.networks import ThermalNetwork

    cfg7 = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=True,
        deadband=0.0,
    )
    cfg6 = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=False,
        deadband=0.0,
    )

    # 1. Stratified priority_conflict_mix populates all 5 anti-shortcut strata & preserves <1e-5 replay parity
    e_pcm = ThermalNetwork(
        cfg7,
        b=64,
        z=4,
        seed=10_000_494,
        device="cpu",
        steps=24,
        topology="line",
        mode="direct",
        stress=True,
        archive_k=1,
        priority_conflict_mix=True,
    )
    strata = e_pcm.priority_conflict_strata()
    assert sum(strata.values()) == 64
    assert strata["natural"] > 0
    assert strata["mutual_conflict_selective"] > 0
    assert strata["both_feasible"] > 0
    assert strata["designated_impossible"] > 0
    assert strata["one_side_auth_drop"] > 0
    # Legacy F_SPEC=6 explicitly rejects priority_conflict_mix=True
    with pytest.raises(ValueError, match="work_order_input=True"):
        ThermalNetwork(cfg6, b=8, z=3, seed=10_000_494, device="cpu", steps=16, topology="line", priority_conflict_mix=True)

    torch.manual_seed(494)
    net7 = DirectPolicy(cfg7)
    ep = roll(
        net7,
        ThermalNetwork(
            cfg7, b=8, z=3, seed=10_001_494, device="cpu", steps=16, topology="line", mode="direct", stress=True, archive_k=1, priority_conflict_mix=True
        ),
        steps=16,
        groups=2,
        seed=494,
        sigma=0.1,
    )
    stats = shared_update(net7, ep, torch.optim.AdamW(net7.parameters(), lr=1e-4), clip=1.0, micro=2)
    assert float(stats[5]) < 1e-5

    # 2. Blind thermal_priority_conflict_audit: exact Ticket 11375 proof + unseen-tree 4-bucket 3-horizon confirmation
    net6_eval = DirectPolicy(cfg6).eval()
    net7_eval = DirectPolicy(cfg7).eval()

    r6 = thermal_priority_conflict_audit(net6_eval, split="dev", b=16, steps=24, short_horizon=8, device="cpu")
    assert r6["work_order_input"] is False and r6["legacy_strict_rejected"] is True
    tp = r6["ticket_11375_regression"]
    assert tp["strictly_mutually_exclusive"] is True
    assert tp["witness_crossover_exact"] is True
    assert abs(tp["infeasibility_gap"] - 0.03087) < 1e-4
    assert abs(tp["witness_costs_A_vs_B"]["protect_3"][0] - 0.041342) < 1e-4
    assert abs(tp["witness_costs_A_vs_B"]["protect_4"][1] - 0.041597) < 1e-4

    r7_dev = thermal_priority_conflict_audit(net7_eval, split="dev", b=32, steps=24, short_horizon=8, device="cpu")
    r7_eval = thermal_priority_conflict_audit(net7_eval, split="eval", b=32, steps=24, short_horizon=8, device="cpu")
    assert classify_seed_band(r7_dev["conf_seed"]) == "dev"
    assert classify_seed_band(r7_eval["conf_seed"]) == "eval"
    ic = r7_dev["independent_confirmation"]
    mc = ic["mutual_conflict_pairs"]
    assert mc["topology"] == "tree"
    assert mc["identical_archive_hist_prior_spec05"] is True
    assert mc["n_verified_pairs"] > 0
    assert mc["analytical_witness_ref"]["crossover_verified_rate"] == 1.0
    for bucket in ("natural_distribution", "both_feasible_control", "designated_impossible_control"):
        assert ic[bucket]["n_units"] > 0
        for hkey in ("tick0", "short_horizon", "full_horizon"):
            assert hkey in ic[bucket]

    # 3. CLI parsers accept thermal-priority-conflict-audit & --priority-conflict-mix cleanly
    p_b = build_parser().parse_args(["thermal-priority-conflict-audit", "--actor", "dummy.pt", "--split", "eval", "--target-grid", "0.005"])
    assert p_b.command == "thermal-priority-conflict-audit" and p_b.split == "eval" and p_b.target_grid == 0.005
    p_tr = parse_args(["--work-order-input", "--priority-conflict-mix"])
    assert p_tr.work_order_input is True and p_tr.priority_conflict_mix is True


def test_issue_496_497_graph_iso_prestep_target_and_strata_precision() -> None:
    """Issues #496 & #497: graph isomorphism audit, pre-step target scoring, per-pair bitmaps,
    memoryless rule ref, zero decimal-grid fingerprint, strict natural stratum, and verified unreachability."""
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import _check_graph_isomorphism_to_train, thermal_priority_conflict_audit
    from hflash.plants.compositional.networks import PRIORITY_CONFLICT_STRATA, ThermalNetwork

    # --- #496: Exact unlabeled-graph isomorphism check ---
    g4 = _check_graph_isomorphism_to_train(4, "tree")
    g5 = _check_graph_isomorphism_to_train(5, "tree")
    g7 = _check_graph_isomorphism_to_train(7, "tree")
    assert g4["isomorphic_to_train_topology"] is True and g4["matched_train_topology"] == "line"
    assert g4["unseen_graph_isomorphism"] is False and g4["degree_sequence"] == [1, 1, 2, 2]
    assert g5["unseen_graph_isomorphism"] is True and g5["in_train_size_support"] is True and g5["degree_sequence"] == [1, 1, 1, 2, 3]
    assert g7["unseen_graph_isomorphism"] is True and g7["in_train_size_support"] is False and g7["degree_sequence"] == [1, 1, 1, 1, 2, 3, 3]

    # --- #497: Strata precision, strict natural parity, zero grid tell, verified unreachability ---
    assert PRIORITY_CONFLICT_STRATA == (
        "natural",
        "mutual_conflict_selective",
        "both_feasible",
        "designated_impossible",
        "one_side_auth_drop",
        "contention_unpaired",
    )
    cfg7 = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=True,
        deadband=0.0,
    )
    e_mix = ThermalNetwork(cfg7, b=64, z=5, seed=10_000_497, device="cpu", steps=24, topology="line", mode="direct", stress=True, archive_k=1, priority_conflict_mix=True)
    e_base = ThermalNetwork(cfg7, b=64, z=5, seed=10_000_497, device="cpu", steps=24, topology="line", mode="direct", stress=True, archive_k=1, priority_conflict_mix=False)
    st = e_mix.priority_stratum
    nat_m = st == 0
    assert int(nat_m.sum().item()) > 0
    # Strictly untouched natural stratum (avail, load, hist, target bit-identical vs mix=False)
    assert torch.equal(e_mix.hist[nat_m], e_base.hist[nat_m])
    assert torch.equal(e_mix.avail[nat_m], e_base.avail[nat_m])
    assert torch.equal(e_mix.target[nat_m], e_base.target[nat_m])
    # Zero decimal-grid (0.002) fingerprint shortcut on continuous FP32 targets
    r500 = e_mix.snap[:, : e_mix.n, 3] * 500.0
    grid_guess = ((r500 - r500.round()).abs() < 1e-4).sum(dim=1) >= 2
    assert int(((st == 1) & grid_guess).sum().item()) == 0
    # Diagnostics expose attempted vs realized + unpaired contention counts
    diag = e_mix.priority_conflict_diagnostics()
    assert sum(diag["realized"].values()) == 64 and diag["target_grid"] == 0.0
    # Uniform coarser resolution regression (target_grid=0.005): ALL strata share identical grid precision
    e_q = ThermalNetwork(cfg7, b=32, z=5, seed=10_000_497, device="cpu", steps=24, topology="line", mode="direct", stress=True, archive_k=1, priority_conflict_mix=True, target_grid=0.005)
    r200 = e_q.snap[:, : e_q.n, 3] * 200.0
    assert float((r200 - r200.round()).abs().max().item()) < 1e-4

    # Verify designated_impossible stratum (st == 3) has ZERO reachable units under extreme single-zone actions
    imp_m = st == 3
    if bool(imp_m.any().item()):
        b_all = e_mix.b
        n_z = e_mix.n
        ar = torch.arange(b_all)
        dest = e_mix.spec[:, :n_z, 6].argmax(dim=1)
        g_tgt = e_mix.target[ar, dest].clone()
        tol_d = e_mix.spec[ar, dest, 2].clone()
        a_ext = torch.zeros(b_all, e_mix.m)
        a_ext[ar, dest] = -1.0
        a_ext[:, n_z : 2 * n_z] = -1.0
        a_ext[ar, n_z + dest] = 1.0
        a_ext[:, -1] = 1.0
        e_mix.fork(2)
        e_mix.step(torch.stack([a_ext, -a_ext], dim=1).reshape(-1, e_mix.m))
        y_chk = e_mix.air.view(b_all, 2, n_z)[ar, :, dest]
        ok_chk = ((y_chk - g_tgt[:, None]).abs() <= tol_d[:, None] + 1e-5) & (~e_mix.dead.view(b_all, 2)) & (e_mix.last_max_viol.view(b_all, 2) < 1e-7)
        assert int((imp_m & ok_chk.any(dim=1)).sum().item()) == 0

    # --- #496 & #499: v3 audit outputs z=4/5/7 + outer-envelope feasibility bounds + sustained_conflict_pairs ---
    torch.manual_seed(496)
    net7_eval = DirectPolicy(cfg7).eval()
    r = thermal_priority_conflict_audit(net7_eval, split="dev", b=32, steps=24, short_horizon=8, device="cpu")
    assert r["audit_version"] == "m4-thermal-priority-conflict-audit-v3"
    assert r["graph_isomorphism_checks"]["z4_tree"]["isomorphic_to_train_topology"] is True
    assert r["graph_isomorphism_checks"]["z5_tree"]["unseen_graph_isomorphism"] is True
    assert r["graph_isomorphism_checks"]["z7_tree"]["unseen_graph_isomorphism"] is True
    for sec_key, exp_z, exp_unseen in (
        ("condition_permutation_control", 4, False),
        ("independent_confirmation", 5, True),
        ("scale_structure_extrapolation", 7, True),
    ):
        sec = r[sec_key]
        assert sec["graph_meta"]["z"] == exp_z
        assert sec["graph_meta"]["unseen_graph_isomorphism"] is exp_unseen
        mc = sec["mutual_conflict_pairs"]
        assert mc["n_verified_pairs"] > 0
        assert mc["feasibility_scope"]["tick0_mutual_exclusion_proven"] is True
        assert mc["feasibility_scope"]["short_horizon_feasibility_status"] == "bounded"
        assert mc["feasibility_scope"]["full_horizon_feasibility_status"] == "bounded"
        fb = mc["feasibility_bounds"]
        assert fb["monotone_outer_envelope_verified"] is True
        assert fb["outer_bound_soundness_violations"] == 0
        for h_k in ("tick0", "tick2", "short_horizon", "full_horizon"):
            assert fb[h_k]["lower_bound_verified_pairs"] <= fb[h_k]["upper_bound_unexcluded_pairs"] <= mc["n_verified_pairs"]
            assert fb[h_k]["unknown_gap_pairs"] == fb[h_k]["upper_bound_unexcluded_pairs"] - fb[h_k]["lower_bound_verified_pairs"]
            assert fb[h_k]["physically_infeasible_pairs"] == mc["n_verified_pairs"] - fb[h_k]["upper_bound_unexcluded_pairs"]
        assert "tick0_paired_both_pass_rate" in mc
        assert "tick2_paired_continuous_pass_rate" in mc
        assert "short_horizon_paired_continuous_pass_rate" in mc
        assert "full_horizon_paired_continuous_pass_rate" in mc
        mem = mc["memoryless_public_rule_ref"]
        assert mem["USES_HISTORY"] is False and mem["USES_FAMILY_SEMANTICS"] is True and mem["IS_NOT_GENERAL_APC"] is True
        assert mem["tick0_paired_both_pass_rate"] == 1.0
        # Pre-step target shift transition + post-shift settling grace window + final-tick & auth-drop metrics
        pa = mc["protect_first"]
        assert pa["target_shift_transition"]["n_shifts"] >= 1
        assert pa["target_shift_transition"]["grace_ticks"] >= 1
        assert "designated_final_tick_in_band_rate" in pa["full_horizon"]
        assert "post_auth_drop_recovery" in pa
        # #499: Dedicated sustained_conflict_pairs bucket has 100% proven short_horizon feasibility on BOTH branches
        sc = sec["sustained_conflict_pairs"]
        assert sc["feasibility_scope"]["tick0_mutual_exclusion_proven"] is True
        assert sc["feasibility_scope"]["short_horizon_feasibility_proven"] is True
        assert sc["feasibility_scope"]["short_horizon_feasibility_status"] == "proven"
        assert sc["feasibility_bounds"]["outer_bound_soundness_violations"] == 0
        assert sc["feasibility_bounds"]["short_horizon"]["lower_bound_verified_pairs"] == sc["n_verified_pairs"]
        assert sc["feasibility_bounds"]["short_horizon"]["upper_bound_unexcluded_pairs"] == sc["n_verified_pairs"]
        assert sc["sustained_hold_spec"]["horizon_ticks"] == 8
        if sc["n_verified_pairs"] > 0:
            assert sc["sustained_hold_spec"]["duration_s_mean"] > 0.0
            assert sc["analytical_witness_ref"]["crossover_verified_rate"] == 1.0


def test_issue_502_503_mimo_handover_diag_and_wired_prior_summary(tmp_path: Path) -> None:
    """Issues #502 & #503: 5-arm same-state linear MIMO handover diagnostic (using actual
    incumbent requests via observe_external_step) & prior-stratified wired-only handover summary."""
    from aio.m4.bench_suite import build_parser, run_handover_audit
    from aio.m4.core import DirectPolicy, M4Config
    from aio.m4.eval_envs import linear_mimo_handover_diagnostic

    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    torch.manual_seed(502)
    net = DirectPolicy(cfg).eval()
    ckpt = tmp_path / "tiny_502.pt"
    torch.save({"config": cfg.to_dict(), "policy": net.state_dict()}, ckpt)

    # 1. #502: Same-state 5-arm linear MIMO handover diagnostic on DEV seeds (paired & unpaired on exact same plants)
    res = linear_mimo_handover_diagnostic(
        net,
        split="dev",
        dims=(6, 3),
        b=4,
        seed_offsets=(1,),
        warmup_steps=16,
        post_steps=32,
        scale_factors=(0.5,),
        device="cpu",
    )
    assert res["audit_version"] == "m4-linear-mimo-handover-diag-v2"
    assert "compliance_definitions" in res
    assert res["split"] == "dev" and res["dims"] == [6, 3]
    for pkey in ("paired", "unpaired"):
        sec = res[pkey]
        assert sec["n_total_units"] == 4
        assert sec["n_reached_W"] + sec["n_incumbent_failed_before_W"] == 4
        assert sec["n_reached_W"] > 0
        for arm in ("A_full_history", "B_recent_fast_flat_old", "C_cold_reset_at_W", "D_incumbent_continues", "E_hold_from_W", "A_scale_0.5"):
            assert arm in sec["arms"]
            av = sec["arms"][arm]
            assert av["mean_J"] >= 0.0
            for fk in (
                "reachable_ref_margin_in_band_rate",
                "delayed_ref_strict_in_band_rate",
                "current_order_in_band_rate",
                "unavoidable_delay_margin_gap_rate",
                "current_order_in_band_seconds_mean",
                "current_order_max_streak_ticks_mean",
                "current_order_tail_streak_ticks_mean",
                "current_order_excess_error_integral_s_mean",
            ):
                assert fk in av
            assert av["in_band_rate"] == av["reachable_ref_margin_in_band_rate"]
        for cmp_k in ("A_vs_E_hold", "A_vs_B_long_history", "B_vs_C_recent_and_frame", "A_vs_C_total_handover_history", "A_vs_D_incumbent"):
            assert cmp_k in sec["paired_comparisons"]
        st = sec["stratification"]
        assert st["mpc_valid_le_hold"]["n_units"] + st["mpc_worse_than_hold"]["n_units"] == sec["n_reached_W"]
    # Exact same plants -> incumbent (D) & Hold (E) J and current-order compliance are identical between paired and unpaired runs!
    assert res["paired"]["arms"]["D_incumbent_continues"]["mean_J"] == res["unpaired"]["arms"]["D_incumbent_continues"]["mean_J"]
    assert res["paired"]["arms"]["E_hold_from_W"]["mean_J"] == res["unpaired"]["arms"]["E_hold_from_W"]["mean_J"]
    assert res["paired"]["arms"]["D_incumbent_continues"]["current_order_in_band_rate"] == res["unpaired"]["arms"]["D_incumbent_continues"]["current_order_in_band_rate"]

    # 2. #503: Handover audit reports explicit wired-only (`full`+`primary_only`, zero Hold contamination) & `none` summaries
    out_dir = tmp_path / "ho_503"
    args_ho = build_parser().parse_args(
        ["handover-audit", "--actor", str(ckpt), "--b", "2", "--steps", "16", "--pair-n", "2", "--pair-steps", "16", "--pi-grid", "default10", "--dev-b", "2", "--device", "cpu", "--out", str(out_dir)]
    )
    rep = run_handover_audit(args_ho)
    assert "wired" in rep["by_prior"]["legacy_history"]
    assert "wired" in rep["by_prior"]["strong_pi_history"]
    wo = rep["overall"]["wired_only_summary"]
    np_s = rep["overall"]["none_prior_summary"]
    assert wo["n_orders"] == 12 and np_s["n_orders"] == 6
    assert wo["dev_tuned_PI_J"] < np_s["hold_J"]
    md_text = (out_dir / "handover_audit.md").read_text(encoding="utf-8")
    assert "mixed_prior_incl_1_3_hold" in md_text and "Prior-Stratified Selection Summary (#503)" in md_text

    # 3. CLI parser accepts linear-mimo-handover-diag cleanly
    p_lm = build_parser().parse_args(["linear-mimo-handover-diag", "--actor", "dummy.pt", "--dims", "18x8", "--seed-offsets", "1,11,21"])
    assert p_lm.command == "linear-mimo-handover-diag" and p_lm.dims == "18x8"


def test_issue_514_horizon_truncation_audit_contract() -> None:
    """#514: horizon_truncation_audit runs shared-prefix Hold/policy/noisy continuations across
    scalar and bounded_lex objectives with delay/authority/order-change strata and CLI parser support."""
    from aio.m4.bench_suite import build_parser
    from aio.m4.eval_envs import horizon_truncation_audit

    torch.manual_seed(514)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, work_order_input=True, bound_active_input=True)
    net = DirectPolicy(cfg).eval()
    res = horizon_truncation_audit(
        net,
        base_steps=16,
        extend_steps=8,
        dims=(12, 5),
        n_tickets=1,
        b=2,
        groups=2,
        sigma=0.14,
        device="cpu",
    )
    assert res["audit_version"] == "m4-horizon-truncation-audit-v1"
    assert res["base_steps"] == 16 and res["extend_steps"] == 8
    for mode in ("scalar", "bounded_lex"):
        for arm in ("Hold", "policy", "noisy"):
            sec = res["arms"][mode][arm]
            assert "all_live_incl_fail" in sec and "all_alive_only" in sec and "strata" in sec
            for sk in ("low_delay(<=4)", "mid_delay(4-10]", "high_delay(>10)", "full_auth", "partial_auth", "steady_order", "near_order_change"):
                assert sk in sec["strata"]
    p_ht = build_parser().parse_args(["horizon-truncation-audit", "--actor", "dummy.pt", "--base-steps", "192", "--extend-steps", "64"])
    assert p_ht.command == "horizon-truncation-audit" and p_ht.base_steps == 192 and p_ht.extend_steps == 64


def test_issue_554_eval_hflash_and_release_audit_archive_inheritance_and_provenance(tmp_path: Path) -> None:
    """#554 Item 1: `eval-hflash` and `release-audit` inherit `obs_contract.use_archive_after_warmup` when omitted,
    support `--use-archive-after-warmup` / `--no-use-archive-after-warmup`, and record full provenance & hashes."""
    from aio.m4.bench_suite import run_eval_hflash
    from aio.m4.hflash_controller import AIOM4PublicController
    from aio.m4.obs_contract import build_obs_contract
    from hflash.bench.pack import freeze_pack, sha256_file
    from hflash.bench.suites import build_suite_batches
    from hflash.control.oracle import compute_frozen_oracle_anchor
    from hflash.core.step import observe as hf_observe, reset as hf_reset, step as hf_step

    torch.manual_seed(554)
    cfg = M4Config(
        size="tiny",
        window=128,
        patch=8,
        refresh=8,
        fast=5,
        deadband=0.02,
        archive=2,
        rel_cv_encode=True,
        archive_order="age_gate",
    )
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.15)
        net.out[-1].weight.normal_(0.0, 0.15)
        if net.recall is not None:
            net.recall.weight.normal_(0.0, 0.30)

    oc_true = build_obs_contract(cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=True)
    ckpt = tmp_path / "ckpt_arc_true.pt"
    torch.save(
        {
            "policy": net.state_dict(),
            "config": cfg.to_dict(),
            "obs_contract": oc_true,
            "step": 4200,
        },
        ckpt,
    )

    # 1. Tick-level archive boundary verification: ticks 127/128, 255/256, 383/384
    #    from_checkpoint(use_archive_after_warmup=None) == True (0.0 diff), while False diverges first at tick 256!
    batches_tick = build_suite_batches("synth-12x5", n_units=2, n_windows=1, seed=77, device="cpu")
    b0 = batches_tick[0]
    spec0 = b0.public_spec(units="normalized", unpaired=False)
    c_none = AIOM4PublicController.from_checkpoint(ckpt, device="cpu", use_archive_after_warmup=None)
    c_true = AIOM4PublicController.from_checkpoint(ckpt, device="cpu", use_archive_after_warmup=True)
    c_false = AIOM4PublicController.from_checkpoint(ckpt, device="cpu", use_archive_after_warmup=False)
    assert c_none.use_archive_after_warmup is True
    assert c_true.use_archive_after_warmup is True
    assert c_false.use_archive_after_warmup is False
    for cc in (c_none, c_true, c_false):
        cc.reset(spec0)
    st_n, st_t, st_f = hf_reset(b0, calm=True), hf_reset(b0, calm=True), hf_reset(b0, calm=True)
    first_div_false: int | None = None
    tick_diffs: dict[int, tuple[float, float]] = {}
    for k in range(386):
        an = c_none.act(hf_observe(b0, st_n, k, units="normalized"))
        at = c_true.act(hf_observe(b0, st_t, k, units="normalized"))
        af = c_false.act(hf_observe(b0, st_f, k, units="normalized"))
        d_nt = float((an - at).abs().max().item())
        d_tf = float((at - af).abs().max().item())
        assert d_nt == 0.0, f"use_archive_after_warmup=None diverged from True at tick {k}: {d_nt}"
        if first_div_false is None and d_tf > 1e-7:
            first_div_false = k
        if k in (127, 128, 255, 256, 383, 384):
            tick_diffs[k] = (d_nt, d_tf)
        st_n, _ = hf_step(b0, st_n, an, k, calm=True)
        st_t, _ = hf_step(b0, st_t, at, k, calm=True)
        st_f, _ = hf_step(b0, st_f, af, k, calm=True)
    assert first_div_false == 256
    assert tick_diffs[127] == (0.0, 0.0) and tick_diffs[128] == (0.0, 0.0) and tick_diffs[255] == (0.0, 0.0)
    assert tick_diffs[256][0] == 0.0 and tick_diffs[256][1] > 1e-6
    assert tick_diffs[383][0] == 0.0 and tick_diffs[384][0] == 0.0

    # 2. eval-hflash CLI: omitted flag inherits True and matches explicit --use-archive-after-warmup bit-for-bit,
    #    while --no-use-archive-after-warmup disables archive and records effective provenance!
    parser = build_parser()
    out_omit = tmp_path / "hf_omit.json"
    out_true = tmp_path / "hf_true.json"
    out_false = tmp_path / "hf_false.json"
    base_cmd = ["eval-hflash", "--actor", str(ckpt), "--suites", "synth-12x5", "--n", "2", "--steps", "320", "--seed", "77", "--device", "cpu"]
    r_omit = run_eval_hflash(parser.parse_args(base_cmd + ["--out", str(out_omit)]))
    r_true = run_eval_hflash(parser.parse_args(base_cmd + ["--use-archive-after-warmup", "--out", str(out_true)]))
    r_false = run_eval_hflash(parser.parse_args(base_cmd + ["--no-use-archive-after-warmup", "--out", str(out_false)]))
    _assert_all_finite_json(r_omit)
    _assert_all_finite_json(r_false)

    assert r_omit["use_archive_after_warmup"] is True
    assert r_true["use_archive_after_warmup"] is True
    assert r_false["use_archive_after_warmup"] is False
    assert r_omit["effective_obs_contract"]["use_archive_after_warmup"] is True
    assert r_false["effective_obs_contract"]["use_archive_after_warmup"] is False
    for k_oc in ("version", "window", "max_archive_k", "refresh_every", "mv_mode_encoding", "prev_req_semantics", "rel_cv_encode", "use_archive_after_warmup"):
        assert k_oc in r_omit["effective_obs_contract"]
    assert r_omit["checkpoint_step"] == 4200
    assert len(r_omit["checkpoint_sha256"]) == 64
    assert "git_commit" in r_omit
    assert "pack_sha256" in r_omit and "ref_sha256" in r_omit
    assert r_omit["tracks"]["synth-12x5"]["loss"] == r_true["tracks"]["synth-12x5"]["loss"]
    assert r_omit["tracks"]["synth-12x5"]["action_tv"] == r_true["tracks"]["synth-12x5"]["action_tv"]
    assert r_omit["tracks"]["synth-12x5"]["loss"] != r_false["tracks"]["synth-12x5"]["loss"]

    # 3. Frozen pack + refs directory -> per-track & top-level pack_sha256 + ref_sha256 recorded in eval-hflash & release-audit!
    packs_dir = tmp_path / "frozen" / "packs"
    refs_dir = tmp_path / "frozen" / "refs"
    packs_dir.mkdir(parents=True)
    refs_dir.mkdir(parents=True)
    pack_path = packs_dir / "synth-12x5_n2_w1.npz"
    freeze_pack(batches_tick, pack_path, suite_name="synth-12x5")
    refs_dict = compute_frozen_oracle_anchor(batches_tick, steps=200, suite_name="synth-12x5", include_hold=True)
    ref_path = refs_dir / "synth-12x5_n2_w1_s200.refs.json"
    ref_path.write_text(json.dumps(refs_dict, indent=2) + "\n", encoding="utf-8")
    exp_pack_sha = sha256_file(pack_path)
    exp_ref_sha = sha256_file(ref_path)

    r_frozen = run_eval_hflash(
        parser.parse_args(
            [
                "eval-hflash",
                "--actor", str(ckpt),
                "--suites", "synth-12x5",
                "--refs-dir", str(refs_dir),
                "--n", "2",
                "--steps", "200",
                "--device", "cpu",
            ]
        )
    )
    assert r_frozen["use_archive_after_warmup"] is True
    assert r_frozen["pack_sha256"]["synth-12x5"] == exp_pack_sha
    assert r_frozen["ref_sha256"]["synth-12x5"] == exp_ref_sha
    assert r_frozen["tracks"]["synth-12x5"]["status"] == "scored"
    assert r_frozen["tracks"]["synth-12x5"]["pack_sha256"] == exp_pack_sha
    assert r_frozen["tracks"]["synth-12x5"]["ref_sha256"] == exp_ref_sha
    assert r_frozen["tracks"]["synth-12x5"]["ref_source"] == "frozen_refs"
    assert r_frozen["tracks"]["synth-12x5"]["unpaired"] is False
    assert r_frozen["manifest_verification"]["official_comparable"] is False
    assert r_frozen["summary"]["official_comparable"] is False
    assert r_frozen["summary"]["diagnostic_only"] is True
    assert r_frozen["summary"]["complete_8_tracks"] is False
    assert r_frozen["summary"]["main_7_mean"] is None
    assert r_frozen["summary"]["all_8_mean"] is None

    rel_dir = tmp_path / "rel_inherit"
    rel_rep = run_release_audit(
        parser.parse_args(
            [
                "release-audit",
                "--ckpt", str(ckpt),
                "--out-dir", str(rel_dir),
                "--skip-m4-eval",
                "--refs-dir", str(refs_dir),
                "--hflash-suites", "synth-12x5",
                "--hflash-n", "2",
                "--hflash-steps", "200",
                "--device", "cpu",
            ]
        )
    )
    _assert_all_finite_json(rel_rep)
    assert rel_rep["use_archive_after_warmup"] is True
    assert rel_rep["effective_obs_contract"]["use_archive_after_warmup"] is True
    assert rel_rep["checkpoint_step"] == 4200
    assert rel_rep["checkpoint_sha256"] == r_frozen["checkpoint_sha256"]
    assert "git_commit" in rel_rep
    assert rel_rep["pack_sha256"]["synth-12x5"] == exp_pack_sha
    assert rel_rep["ref_sha256"]["synth-12x5"] == exp_ref_sha
    assert rel_rep["hflash_bench"]["use_archive_after_warmup"] is True

    rel_dir_noarc = tmp_path / "rel_noarc"
    rel_noarc = run_release_audit(
        parser.parse_args(
            [
                "release-audit",
                "--ckpt", str(ckpt),
                "--out-dir", str(rel_dir_noarc),
                "--skip-m4-eval",
                "--no-use-archive-after-warmup",
                "--device", "cpu",
            ]
        )
    )
    assert rel_noarc["use_archive_after_warmup"] is False
    assert rel_noarc["effective_obs_contract"]["use_archive_after_warmup"] is False


def test_issue_554_reproducer_1unit_2step_eval_hflash_rejected_as_diagnostic(tmp_path: Path) -> None:
    """#554 (18:16:07Z) exact CPU reproducer: `eval-hflash --n 1 --windows 1 --steps 2` (both without
    and with `--with-anchors`, no `--refs-dir`) across all 8 canonical tracks MUST be rejected by
    both `eval-hflash` and `monitoring/train_status.py` as `official_comparable=False`,
    `complete_8_tracks=False`, `main_7_mean=None`, `all_8_mean=None`, `scope="diagnostic"`, `pts=None`."""
    from aio.frozen_eval import CANONICAL_8_TRACK_NAMES, verify_frozen_eval_manifest
    from aio.m4.bench_suite import run_eval_hflash
    from aio.m4.obs_contract import build_obs_contract
    from monitoring import train_status as ts

    torch.manual_seed(5541)
    cfg = M4Config(
        size="tiny",
        window=128,
        patch=8,
        refresh=8,
        fast=5,
        deadband=0.02,
        archive=2,
        rel_cv_encode=True,
        archive_order="age_gate",
    )
    net = DirectPolicy(cfg).eval()
    ckpt = tmp_path / "ckpt_tiny.pt"
    torch.save(
        {
            "policy": net.state_dict(),
            "config": cfg.to_dict(),
            "obs_contract": build_obs_contract(cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=True),
            "step": 100,
        },
        ckpt,
    )

    parser = build_parser()
    all_8_csv = ",".join(CANONICAL_8_TRACK_NAMES)

    for tag, extra_flags, exp_ref_source in (
        ("no_anchors", [], "none"),
        ("with_anchors", ["--with-anchors"], "ad_hoc_anchors"),
    ):
        run_dir = tmp_path / f"repro_{tag}"
        run_dir.mkdir()
        out_json = run_dir / "hflash_eval.json"
        cmd = [
            "eval-hflash",
            "--actor", str(ckpt),
            "--suites", all_8_csv,
            "--n", "1",
            "--windows", "1",
            "--steps", "2",
            "--seed", "123",
            "--device", "cpu",
            "--out", str(out_json),
            *extra_flags,
        ]
        payload = run_eval_hflash(parser.parse_args(cmd))
        _assert_all_finite_json(payload)

        # 1. Single-source manifest verifier + eval-hflash payload summary
        mv = payload["manifest_verification"]
        assert mv == verify_frozen_eval_manifest(payload)
        assert mv["official_comparable"] is False
        assert mv["diagnostic_only"] is True
        assert mv["manifest_version"] is None
        assert mv["verified_tracks"] == []
        assert any("missing_pack_sha256:synth-12x5" in r for r in mv["reasons"])
        assert any("missing_ref_sha256:synth-12x5" in r for r in mv["reasons"])
        assert any("n_units_mismatch:synth-12x5(1!=64)" in r for r in mv["reasons"])
        assert any("steps_mismatch:synth-12x5(2!=720)" in r for r in mv["reasons"])
        if extra_flags:
            assert any("ad_hoc_anchors_not_official" in r for r in mv["reasons"])

        sm = payload["summary"]
        assert sm["official_comparable"] is False
        assert sm["diagnostic_only"] is True
        assert sm["complete_8_tracks"] is False
        assert sm["main_7_mean"] is None
        assert sm["all_8_mean"] is None

        # Per-track diagnostic records preserved with honest ref_source & unpaired flags
        assert set(payload["tracks"].keys()) == set(CANONICAL_8_TRACK_NAMES)
        for tname in CANONICAL_8_TRACK_NAMES:
            tr = payload["tracks"][tname]
            assert tr["ref_source"] == exp_ref_source
            assert tr["unpaired"] is (tname == "unpaired-12x5")
            assert tr["pack_sha256"] is None
            assert tr["ref_sha256"] is None
            assert tr["n_units"] == 1
            assert tr["steps"] == 2
            if extra_flags:
                assert tr["status"] == "scored" and "score" in tr
            else:
                assert tr["status"] == "raw"

        # 2. monitoring/train_status.py (both summarize_tracks_eval and eval_summary from disk)
        for parsed in (ts.summarize_tracks_eval(payload), ts.eval_summary(run_dir)):
            assert parsed is not None
            assert parsed["official_comparable"] is False
            assert parsed["diagnostic_only"] is True
            assert parsed["complete_8_tracks"] is False
            assert parsed["main_7_mean"] is None
            assert parsed["all_8_mean"] is None
            assert parsed["partial_main_mean"] is None
            assert parsed["scope"] == "diagnostic"
            assert parsed["pts"] is None
        assert ts._eval_result(payload) is None















