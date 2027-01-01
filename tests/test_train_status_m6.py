"""Unit tests for AIO M.6 telemetry, auto-discovery, canonical labels, capped [-100, 120] DEV curves, and site recognition."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from experiments.shared_rl_view import site_i18n
from monitoring import train_status as ts


def _capped_suite_score(unit_losses, hold_losses, oracle_losses, tau_floor):
    """Independent reference calculation of bounded [-100, 120] per-unit DEV score."""
    denom_f = max(float(tau_floor or 1e-9), 1e-9)
    vals = []
    for j, h, o in zip(unit_losses, hold_losses, oracle_losses):
        raw = 100.0 * (float(h) - float(j)) / max(float(h) - float(o), denom_f)
        shaped = raw if raw >= 0.0 else -100.0 * math.tanh(-raw / 100.0)
        vals.append(max(-100.0, min(120.0, shaped)))
    return round(sum(vals) / float(len(vals)), 4)


def _build_full720_test_losses_and_expected():
    """Construct realistic complete per-unit full_720 losses testing +120 positive capping and negative floor."""
    refs = ts._load_dev_bench_refs()
    assert refs is not None and "full_720" in refs["modes"]
    full_suites = refs["modes"]["full_720"]["suites"]

    def _make_vec_and_scores(sref_item):
        hold = sref_item["hold_losses"]
        oracle = sref_item["oracle_losses"]
        tau_floor = sref_item["tau_floor"]
        n = len(hold)
        assert n == len(oracle) and n >= 4
        # Unit 0: huge super-oracle outlier -> raw score >> +120, MUST cap at +120.0
        # Unit 1: worse than Hold -> negative score smoothed into [-100, 0)
        # Unit 2..n-1: halfway between Hold and Oracle (~50.0)
        ul = []
        raw_uncapped_vals = []
        for idx in range(n):
            h, o = float(hold[idx]), float(oracle[idx])
            gap = max(h - o, float(tau_floor))
            if idx == 0:
                v = o - 5.0 * gap  # raw score ~ +600 -> capped at +120
            elif idx == 1:
                v = h + 2.0 * gap  # raw score ~ -200 -> smooth_neg_floor(-200)
            else:
                v = 0.5 * (h + o)
            ul.append(v)
            raw = 100.0 * (h - v) / max(h - o, float(tau_floor))
            raw_uncapped_vals.append(raw if raw >= 0.0 else -100.0 * math.tanh(-raw / 100.0))
        capped_sc = _capped_suite_score(ul, hold, oracle, tau_floor)
        uncapped_sc = round(sum(raw_uncapped_vals) / float(n), 4)
        return ul, capped_sc, uncapped_sc

    report_suites = {}
    payload_suites = {}
    payload_shas = {}
    capped_suite_scores = []
    uncapped_suite_scores = []
    for sname, sref in full_suites.items():
        if not sref.get("normalizable", False):
            continue
        sha = sref.get("batch_sha256")
        if isinstance(sha, str) and sha:
            payload_shas[sname] = sha
        if isinstance(sref.get("arms"), dict):
            arm_rep = {}
            arm_pay = {}
            arm_capped = []
            arm_uncapped = []
            for aname in ("real_history", "no_probe", "allow_probe"):
                aref = sref["arms"][aname]
                if not aref.get("normalizable", False):
                    continue
                ul, c_sc, u_sc = _make_vec_and_scores(aref)
                arm_rep[aname] = {
                    "full_window_label": "full_720",
                    "units": [{"windows": {"full_720": {"slot": "full", "scored_loss": v}}} for v in ul],
                }
                arm_pay[aname] = ul
                arm_capped.append(c_sc)
                arm_uncapped.append(u_sc)
            report_suites[sname] = {"kind": "blind_counterfactual", "arms": arm_rep}
            if isinstance(sha, str) and sha:
                report_suites[sname]["batch_sha256"] = sha
            payload_suites[sname] = arm_pay
            capped_suite_scores.append(round(sum(arm_capped) / float(len(arm_capped)), 4))
            uncapped_suite_scores.append(round(sum(arm_uncapped) / float(len(arm_uncapped)), 4))
        else:
            ul, c_sc, u_sc = _make_vec_and_scores(sref)
            report_suites[sname] = {
                "full_window_label": "full_720",
                "units": [{"windows": {"full_720": {"slot": "full", "scored_loss": v}}} for v in ul],
            }
            if isinstance(sha, str) and sha:
                report_suites[sname]["batch_sha256"] = sha
            payload_suites[sname] = ul
            capped_suite_scores.append(c_sc)
            uncapped_suite_scores.append(u_sc)

    expected_capped = round(sum(capped_suite_scores) / float(len(capped_suite_scores)), 2)
    uncapped_mean = round(sum(uncapped_suite_scores) / float(len(uncapped_suite_scores)), 2)
    assert uncapped_mean > expected_capped + 15.0

    report = {"config": {"steps": 720, "n_scale": 1.0}, "suites": report_suites}
    unit_payload = {"steps": 720, "n_scale": 1.0, "suites": payload_suites, "batch_sha256": payload_shas}
    return report, unit_payload, expected_capped, uncapped_mean


def test_m6_command_detection_cfg_get_and_canonical_labels():
    assert "scripts.train_m6" in ts.TRAIN_MODULES
    assert "aio.m6.trainer" in ts.TRAIN_MODULES

    # Process / CLI detection
    for cmd in (
        ["python3", "scripts/train_m6.py", "--out", "/content/runs/m6_large39m_s6001", "--iters", "360"],
        ["python3", "/content/AIOGym2/scripts/train_m6_v2.py", "--size", "xl"],
        r"D:\codebase\AIOGym2\.venv\Scripts\python.exe D:\codebase\AIOGym2\scripts\train_m6.py --out D:\runs\m6",
        ["python3", "-u", "-m", "scripts.train_m6", "--iters", "500"],
        ["python3", "-m", "aio.m6.trainer", "--size", "base"],
        ["python3", "aio/m6/train.py", "--iters", "300"],
        ["python3", "aio/m6/trainer.py", "--iters", "300"],
        ["python3", "run_m6_flagship.py", "--iters", "300"],
    ):
        assert ts._is_train_cmd(cmd) is True
        if "run_m6_" not in " ".join(cmd if isinstance(cmd, list) else [cmd]):
            assert ts._is_m6_cmd(cmd) is True

    # Non-M.6 commands stay cleanly separated
    assert ts._is_m6_cmd(["python3", "scripts/train_m5.py", "--iters", "400"]) is False
    assert ts._is_m6_cmd(["python3", "-m", "scripts.train_m5_v5", "--v5-flagship"]) is False
    assert ts._is_train_cmd(["python3", "-m", "aio.m4.bench_suite", "eval-hflash"]) is False
    assert ts._is_m6_cmd(["python3", "-m", "aio.m4.bench_suite", "eval-hflash"]) is False

    # `_cfg_get` reads nested `m6_cfg` alongside `train_cfg` and `m5_cfg`
    nested_cfg = {"m6_cfg": {"size": "large", "d_model": 512}, "train_cfg": {"seed": 6001, "iters": 400}}
    assert ts._cfg_get(nested_cfg, "size") == "large"
    assert ts._cfg_get(nested_cfg, "d_model") == 512
    assert ts._cfg_get(nested_cfg, "seed") == 6001
    assert ts._cfg_get(nested_cfg, "iters") == 400

    # `_is_m6_run` detection via cmd, config (`m6_cfg`, `trainer`, `model_name`), ledger, and dir name
    assert ts._is_m6_run("m6_large39m_s6001") is True
    assert ts._is_m6_run("m6-small-s6001") is True
    assert ts._is_m6_run("AIO-M.6.39M-s6001") is True
    assert ts._is_m6_run("aio-m6-56m-s6002") is True
    assert ts._is_m6_run("custom_dir", config={"m6_cfg": {"size": "large"}}) is True
    assert ts._is_m6_run("custom_dir", config={"trainer": "m6_v1"}) is True
    assert ts._is_m6_run("custom_dir", config={"model_name": "AIO M.6.39M"}) is True
    assert ts._is_m6_run("custom_dir", ledger={"schema": "aio-m6-v1"}) is True
    assert ts._is_m6_run("custom_dir", cmd=["python3", "-m", "scripts.train_m6"]) is True

    # Existing M.5 runs MUST NOT be misclassified as M.6
    assert ts._is_m6_run("m5_v51_medium21m_s5001") is False
    assert ts._is_m6_run("AIO-M.5.21M.V51-Medium-s5001", config={"trainer": "m5_v5_stage1_dagger"}) is False
    assert ts._is_m5_run("m5_v51_medium21m_s5001") is True

    # Canonical `_parse_m6_label` across dir names, size presets, params, model_name, and CLI flags
    cases = [
        ("m6_flagship250m_s6001", {}, "AIO M.6.250M · seed 6001", "AIO M.6.250M · 种子 6001"),
        ("m6_flagship250m_v6_omni_aux_siso_s6003", {}, "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux · seed 6003", "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督） · 种子 6003"),
        ("m6_flagship250m_omni_aux_siso", {}, "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux", "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督）"),
        (
            "m6_flagship250m_v6_omni_aux_siso_s6003",
            {"config": {"model_name": "AIO M.6.250M", "train_cfg": {"stage": "phase1", "include_siso": True, "phase2_algo": "rloo", "seed": 6003}}},
            "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux · seed 6003",
            "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督） · 种子 6003",
        ),
        ("m6_flagship250m_v5_omni_siso_s6002", {}, "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6002", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6002"),
        ("m6_flagship250m_v5_omni_siso_s6001", {}, "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6001", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6001"),
        ("m6_flagship250m_omni_siso", {}, "AIO M.6.250M · Phase 1 Distillation + SISO", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖）"),
        ("m6_flagship250m_s6002", {"config": {"train_cfg": {"include_siso": True}}}, "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6002", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6002"),
        ("m6_flagship250m_s6002", {"cmd": ["python3", "scripts/train_m6.py", "--include-siso"]}, "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6002", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6002"),
        # Real `train_m6.py --stage phase1` config.json includes dataclass default `phase2_algo="rloo"`:
        # Phase 1 stage MUST NEVER be misclassified as Phase 2 RL.
        (
            "m6_flagship250m_v5_omni_siso_s6002",
            {"config": {"model_name": "AIO M.6.250M", "train_cfg": {"stage": "phase1", "include_siso": True, "phase2_algo": "rloo", "seed": 6002}}},
            "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6002",
            "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6002",
        ),
        (
            "m6_flagship250m_v5_omni_siso_s6002",
            {"config": {"train_cfg": {"stage": "phase1", "include_siso": True, "phase2_algo": "aac", "seed": 6002}}},
            "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6002",
            "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6002",
        ),
        (
            "m6_flagship250m_v5_omni_s6003",
            {"config": {"train_cfg": {"stage": "phase1", "include_siso": False, "phase2_algo": "rloo", "seed": 6003}}},
            "AIO M.6.250M · seed 6003",
            "AIO M.6.250M · 种子 6003",
        ),
        (
            "m6_flagship250m_v5_s6004",
            {"config": {"train_cfg": {"stage": "all", "include_siso": True, "phase2_algo": "rloo", "seed": 6004}}},
            "AIO M.6.250M · seed 6004",
            "AIO M.6.250M · 种子 6004",
        ),
        (
            "m6_flagship250m_s6002",
            {"cmd": ["python3", "scripts/train_m6.py", "--stage", "phase1", "--phase2-algo", "rloo", "--include-siso"]},
            "AIO M.6.250M · Phase 1 Distillation + SISO · seed 6002",
            "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖） · 种子 6002",
        ),
        ("m6_flagship250m_v4_p2_aac_s6001", {}, "AIO M.6.250M · Phase 2 Closed-Loop RL · seed 6001", "AIO M.6.250M · 二阶段闭环强化学习 · 种子 6001"),
        ("m6_flagship250m_p2_aac", {}, "AIO M.6.250M · Phase 2 Closed-Loop RL", "AIO M.6.250M · 二阶段闭环强化学习"),
        ("m6_flagship250m_s6001", {"config": {"train_cfg": {"phase2_algo": "aac"}}}, "AIO M.6.250M · Phase 2 Closed-Loop RL · seed 6001", "AIO M.6.250M · 二阶段闭环强化学习 · 种子 6001"),
        (
            "m6_flagship250m_v5_p2_aac_s6002",
            {"config": {"train_cfg": {"stage": "phase2", "include_siso": True, "phase2_algo": "aac", "seed": 6002}}},
            "AIO M.6.250M · Phase 2 Closed-Loop RL · seed 6002",
            "AIO M.6.250M · 二阶段闭环强化学习 · 种子 6002",
        ),
        (
            "m6_flagship250m_s6002",
            {"config": {"train_cfg": {"stage": "phase2", "include_siso": True, "phase2_algo": "rloo", "seed": 6002}}},
            "AIO M.6.250M · Phase 2 Black-Box RL · seed 6002",
            "AIO M.6.250M · 二阶段纯黑盒强化学习 · 种子 6002",
        ),
        ("m6_flagship250m_v4_p2_rloo_s6001", {}, "AIO M.6.250M · Phase 2 Black-Box RL · seed 6001", "AIO M.6.250M · 二阶段纯黑盒强化学习 · 种子 6001"),
        ("m6_flagship250m_p2_rloo", {}, "AIO M.6.250M · Phase 2 Black-Box RL", "AIO M.6.250M · 二阶段纯黑盒强化学习"),
        ("m6_flagship_s6001", {}, "AIO M.6.250M · seed 6001", "AIO M.6.250M · 种子 6001"),
        ("m6_large39m_s6001", {}, "AIO M.6.39M · seed 6001", "AIO M.6.39M · 种子 6001"),
        ("m6_xl56m_s6002", {}, "AIO M.6.56M · seed 6002", "AIO M.6.56M · 种子 6002"),
        ("m6_base26m_s6003", {}, "AIO M.6.26M · seed 6003", "AIO M.6.26M · 种子 6003"),
        ("m6_small_s6004", {}, "AIO M.6.7M · seed 6004", "AIO M.6.7M · 种子 6004"),
        ("m6_large_s6001", {}, "AIO M.6.39M · seed 6001", "AIO M.6.39M · 种子 6001"),
        ("m6_base_s6001", {}, "AIO M.6.26M · seed 6001", "AIO M.6.26M · 种子 6001"),
        ("m6_xl_s6001", {}, "AIO M.6.56M · seed 6001", "AIO M.6.56M · 种子 6001"),
        ("AIO-M.6.39M-s6001", {}, "AIO M.6.39M · seed 6001", "AIO M.6.39M · 种子 6001"),
        ("m6_large39m", {}, "AIO M.6.39M", "AIO M.6.39M"),
        ("m6_exp", {}, "AIO M.6", "AIO M.6"),
        (
            "m6_custom_run",
            {"config": {"model_name": "AIO M.6.39M", "seed": 6001}},
            "AIO M.6.39M · seed 6001",
            "AIO M.6.39M · 种子 6001",
        ),
        (
            "m6_custom_run",
            {"config": {"model_name": "AIO M.6.56M.PureNeural", "m6_cfg": {"size": "xl"}, "train_cfg": {"seed": 6005}}},
            "AIO M.6.56M · seed 6005",
            "AIO M.6.56M · 种子 6005",
        ),
        (
            "m6_custom_run",
            {"config": {"params": 39_453_227, "m6_cfg": {"size": "large"}, "train_cfg": {"seed": 6001}}},
            "AIO M.6.39M · seed 6001",
            "AIO M.6.39M · 种子 6001",
        ),
        (
            "m6_custom_run",
            {"config": {"params": 7_021_739, "seed": 6009}},
            "AIO M.6.7M · seed 6009",
            "AIO M.6.7M · 种子 6009",
        ),
        (
            "m6_custom_run",
            {"cmd": ["python3", "-m", "scripts.train_m6", "--size", "large", "--seed", "6001"]},
            "AIO M.6.39M · seed 6001",
            "AIO M.6.39M · 种子 6001",
        ),
    ]
    for run_name, kw, exp_en, exp_zh in cases:
        en, zh = ts._parse_m6_label(run_name, **kw)
        assert en == exp_en, f"{run_name} {kw}: {en!r} != {exp_en!r}"
        assert zh == exp_zh, f"{run_name} {kw}: {zh!r} != {exp_zh!r}"


def test_m6_capped_full720_scoring_eval_curve_and_log_fallback(tmp_path):
    report, unit_payload, expected_capped, uncapped_mean = _build_full720_test_losses_and_expected()

    # Direct per-unit scoring helper matches independent [-100, 120] reference calculation
    assert ts._score_dev_report_per_unit_stdlib(report) == expected_capped
    assert ts._score_unit_losses_payload_stdlib(unit_payload, mode="full_720") == expected_capped

    rd = tmp_path / "m6_large39m_s6001"
    rd.mkdir()

    # Step 100 in eval_history.jsonl has a stale uncapped scalar, plus step 200 uses compact unit_scored_losses
    (rd / "eval_history.jsonl").write_text(
        json.dumps({
            "step": 100,
            "eval_mode": "full_720",
            "bench_score": uncapped_mean,
            "safe_pct": 98.5,
            "mean_loss": 12.4,
        }) + "\n"
        + json.dumps({
            "step": 200,
            "eval_mode": "full_720",
            "bench_score": uncapped_mean,
            "safe_pct": 99.2,
            "unit_scored_losses": unit_payload,
        }) + "\n",
        encoding="utf-8",
    )
    # Full-720 checkpoint JSON at step 100 carries full `report` -> MUST override stale uncapped scalar with capped score
    (rd / "eval_full_720_step100.json").write_text(
        json.dumps({
            "step": 100,
            "dev_eval": {
                "eval_mode": "full_720",
                "steps": 720,
                "n_scale": 1.0,
                "bench_score": uncapped_mean,
                "safe_pct": 98.5,
            },
            "report": report,
        }),
        encoding="utf-8",
    )
    # Log fallback parses `[m6 dev-screen @ step ...]` lines cleanly
    (rd / "train.log").write_text(
        "[m6 dev-screen @ step 25] dev_screen_score=-1.4500 (steps=384, n_scale=0.5) loss=8.200 in_band=61.0% safe=97.5%\n"
        "[m6 dev-screen @ step 50] score=24.5/100 safe=99.0% (loss=14.2)\n",
        encoding="utf-8",
    )

    curve = ts._read_m5_eval_curve_from_dir(rd)
    assert [(p["step"], p["mode"]) for p in curve] == [
        (25, "screen"),
        (50, "screen"),
        (100, "full_720"),
        (200, "full_720"),
    ]
    assert curve[0]["dev_score"] == -1.45 and curve[0]["safe_pct"] == 97.5
    assert curve[1]["bench_score"] == 24.5 and curve[1]["safe_pct"] == 99.0 and curve[1]["mean_loss"] == 14.2
    assert curve[2]["bench_score"] == expected_capped and curve[2]["bench_score"] != uncapped_mean
    assert curve[3]["bench_score"] == expected_capped and curve[3]["safe_pct"] == 99.2
    assert ts.eval_summary(rd) is None  # Pure-DEV never masquerades as frozen 8-track Bench
    json.dumps(curve, allow_nan=False)


def test_m6_auto_discovery_across_colab_worker_and_local_collect(tmp_path, monkeypatch):
    now = 1_798_300_000.0
    start_t = now - 2400.0
    seen_t = now - 15.0
    report, unit_payload, expected_capped, uncapped_mean = _build_full720_test_losses_and_expected()

    def _populate_m6_dir(run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps({
                "trainer": "m6",
                "params": 39_453_227,
                "m6_cfg": {"size": "large", "d_ch": 640},
                "train_cfg": {"iters": 360, "seed": 6001},
            }),
            encoding="utf-8",
        )
        # Include M.5-style metric keys (`mean_raw_op`, `aux_sign_acc`, `step_timers`) to ensure M.6 still wins as trainer="m6"
        metric_lines = []
        for st in range(1, 101):
            metric_lines.append(json.dumps({
                "step": st,
                "iter": st,
                "mean_raw_op": round(190.0 - 0.5 * st, 3),
                "loss_total": round(1.5 / (1.0 + 0.02 * st), 4),
                "trip_rate": 0.01,
                "aux_sign_acc": round(0.55 + 0.003 * st, 4),
                "kl_ema": 0.015,
                "grad_norm": 1.1,
                "step_timers": {"t_rollout_s": 12.0, "t_update_s": 8.0, "t_eval_s": 95.0 if st == 100 else 0.0},
                "elapsed_s": st * 20.0,
            }))
        mp = run_dir / "metrics.jsonl"
        mp.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
        os.utime(mp, (seen_t, seen_t))
        (run_dir / "eval_history.jsonl").write_text(
            json.dumps({
                "step": 50,
                "eval_mode": "screen",
                "bench_score": 21.4,
                "safe_pct": 99.5,
                "mean_loss": 16.3,
            }) + "\n"
            + json.dumps({
                "step": 100,
                "eval_mode": "full_720",
                "bench_score": uncapped_mean,
                "safe_pct": 99.0,
            }) + "\n",
            encoding="utf-8",
        )
        (run_dir / "eval_full_720_step100.json").write_text(
            json.dumps({
                "step": 100,
                "dev_eval": {"eval_mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": uncapped_mean, "safe_pct": 99.0},
                "report": report,
            }),
            encoding="utf-8",
        )
        (run_dir / "train.log").write_text(
            "[m6 dev-screen @ step 25] score=11.2/100 safe=98.0% (loss=22.4)\n",
            encoding="utf-8",
        )

    # 1. Colab G4 probe auto-discovers standalone `m6_large39m_s6001` (no job.json, no run.sh)
    remote_root = tmp_path / "remote_runs"
    _populate_m6_dir(remote_root / "m6_large39m_s6001")

    c_script = ts._colab_probe_script(runs_roots=[str(remote_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    assert len(c_payload["jobs"]) == 1
    c_rec = dict(c_payload["jobs"][0], running=True, proc_started=start_t)
    gpu_g4 = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "util_pct": 95.0,
        "mem_used_mb": 40960.0,
        "mem_total_mb": 97887.0,
        "power_w": 380.0,
        "temp_c": 62.0,
    }
    c_item = ts._colab_run_status("aio-m6-g4-main", c_rec, gpu_g4, keep_h=24.0, now=now, hw_hint="G4")
    assert c_item is not None
    assert c_item["trainer"] == "m6"
    assert c_item["state"] == "running"
    assert c_item["rows"] == 100 and c_item["total"] == 360
    assert c_item["t_row"] == 20.0
    assert c_item["label"] == "AIO M.6.39M · seed 6001"
    assert c_item["label_zh"] == "AIO M.6.39M · 种子 6001"
    assert c_item["hardware"]["host_tier"] == "flagship_g4"
    assert c_item["bench_score"] == expected_capped
    assert c_item["bench_score_mode"] == "full_720"
    assert c_item["safe_pct"] == 99.0
    assert len(c_item["curves"]["train"]) == 100
    assert [(e["step"], e["mode"]) for e in c_item["curves"]["eval"]] == [
        (25, "screen"),
        (50, "screen"),
        (100, "full_720"),
    ]
    assert c_item["curves"]["eval"][0]["bench_score"] == 11.2
    assert c_item["curves"]["eval"][1]["bench_score"] == 21.4
    assert c_item["curves"]["eval"][2]["bench_score"] == expected_capped
    assert site_i18n.missing_zh(c_item, "train-status.json") == []
    json.dumps(c_item, allow_nan=False)

    # 2. WSL/Linux worker probe auto-discovers standalone `m6_large39m_s6001` (no run.sh)
    w_script = ts._worker_probe_script(runs_roots=[str(remote_root)])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    assert "scripts.train_m6" in w_payload["train_modules"]
    assert "aio.m6.trainer" in w_payload["train_modules"]
    w_by = {j["job"]: j for j in w_payload["jobs"]}
    assert "m6_large39m_s6001" in w_by
    w_rec = dict(w_by["m6_large39m_s6001"], running=True, proc_started=start_t)
    w_item = ts._worker_run_status("guomao", w_rec, keep_h=24.0, now=now)
    assert w_item is not None
    assert w_item["trainer"] == "m6"
    assert w_item["label"] == "AIO M.6.39M · seed 6001"
    assert w_item["label_zh"] == "AIO M.6.39M · 种子 6001"
    assert w_item["bench_score"] == expected_capped
    assert w_item["bench_score_mode"] == "full_720"
    assert len(w_item["curves"]["train"]) == 100
    assert len(w_item["curves"]["eval"]) == 3
    json.dumps(w_item, allow_nan=False)

    # 3. Local `ts.collect` / `run_status`: M.6 gets `trainer="m6"` while sibling M.5 keeps `trainer="m5"`
    local_root = tmp_path / "colab_runs"
    m6_job = local_root / "m6_large39m_s6001"
    _populate_m6_dir(m6_job / "run")
    (m6_job / "job.json").write_text(
        json.dumps({
            "name": "m6_large39m_s6001",
            "gpu": "G4",
            "cmd": ["python3", "scripts/train_m6.py", "--out", "{run}", "--iters", "360", "--seed", "6001"],
            "starts": [{"time": start_t, "gpu": "G4"}],
        }),
        encoding="utf-8",
    )
    # Also test compact unit_scored_losses path directly in eval_full_720_step200.json
    (m6_job / "run" / "eval_full_720_step200.json").write_text(
        json.dumps({
            "step": 100,
            "eval_mode": "full_720",
            "safe_pct": 99.0,
            "unit_scored_losses": unit_payload,
        }),
        encoding="utf-8",
    )

    m5_job = local_root / "m5_v51_medium21m_s5001"
    (m5_job / "run").mkdir(parents=True)
    (m5_job / "job.json").write_text(
        json.dumps({
            "name": "m5_v51_medium21m_s5001",
            "cmd": ["python3", "scripts/train_m5_v5.py", "--v5-flagship", "--out", "{run}"],
            "starts": [{"time": start_t}],
        }),
        encoding="utf-8",
    )
    (m5_job / "run" / "config.json").write_text(
        json.dumps({"model_name": "AIO M.5.21M.PureNeural", "m5_cfg": {"size": "medium"}, "train_cfg": {"seed": 5001}}),
        encoding="utf-8",
    )
    m5_mp = m5_job / "run" / "metrics.jsonl"
    m5_mp.write_text(json.dumps({"step": 10, "step_s": 15.0, "loss_total": 0.4}) + "\n", encoding="utf-8")
    os.utime(m5_mp, (seen_t, seen_t))

    monkeypatch.setattr(ts, "ROOT", local_root)
    collected = ts.collect(now=now)
    by_name = {r["name"]: r for r in collected["runs"]}
    assert set(by_name) == {"m6_large39m_s6001", "m5_v51_medium21m_s5001"}
    assert by_name["m6_large39m_s6001"]["trainer"] == "m6"
    assert by_name["m6_large39m_s6001"]["label"] == "AIO M.6.39M · seed 6001"
    assert by_name["m6_large39m_s6001"]["label_zh"] == "AIO M.6.39M · 种子 6001"
    assert by_name["m6_large39m_s6001"]["bench_score"] == expected_capped
    assert by_name["m6_large39m_s6001"]["bench_score_mode"] == "full_720"
    assert by_name["m5_v51_medium21m_s5001"]["trainer"] == "m5"
    assert by_name["m5_v51_medium21m_s5001"]["label"] == "AIO M.5.21M · seed 5001"
    json.dumps(collected, allow_nan=False)

    # 4. Windows probe compiles cleanly with M.6 updates
    compile(ts._windows_probe_py([r"D:\aiogym2-runs"]), "windows_probe_m6.py", "exec")


def test_m6_research_site_recognition_and_train_labels():
    repo_root = Path(__file__).resolve().parents[1]
    notes_path = repo_root / "experiments" / "shared_rl_view" / "site_progress_notes.json"
    bars_path = repo_root / "monitoring" / "research-site" / "src" / "sections" / "TrainBars.tsx"
    curves_path = repo_root / "monitoring" / "research-site" / "src" / "sections" / "TrainCurves.tsx"

    notes = json.loads(notes_path.read_text(encoding="utf-8"))
    labels = notes["train_labels"]

    def label_hit(name: str):
        base = re.sub(r"^scr-", "", re.sub(r"[-_]s\d+$", "", name))
        hits = [l for l in labels if base.startswith(re.sub(r"^scr-", "", l["prefix"]))]
        hits.sort(key=lambda l: len(l["prefix"]), reverse=True)
        return hits[0] if hits else None

    for run_name, exp_en, exp_zh in (
        ("m6_flagship250m_m61_selective_wcl_s6101", "AIO M.6.1.250M.Selective · Closed-Loop Oracle", "AIO M.6.1.250M.Selective · 闭环串级教师"),
        ("m6_flagship250m_m61_p2_aac_s6105", "AIO M.6.1.250M.Selective · Phase 2 Closed-Loop RL", "AIO M.6.1.250M.Selective · 二阶段闭环强化学习"),
        ("m6_flagship250m_m61_p2_rloo_s6105", "AIO M.6.1.250M.Selective · Phase 2 Black-Box RL", "AIO M.6.1.250M.Selective · 二阶段纯黑盒强化学习"),
        ("m6_flagship250m_m61_selective_s6102", "AIO M.6.1.250M.Selective (250M, flagship)", "AIO M.6.1.250M.Selective（2.5 亿参数 · 旗舰）"),
        ("m6_flagship250m_m61_s6103", "AIO M.6.1.250M.Selective (250M, flagship)", "AIO M.6.1.250M.Selective（2.5 亿参数 · 旗舰）"),
        ("m61_flagship250m_s6101", "AIO M.6.1.250M.Selective (250M, flagship)", "AIO M.6.1.250M.Selective（2.5 亿参数 · 旗舰）"),
        ("AIO-M.6.1.250M-s6106", "AIO M.6.1.250M.Selective (250M, flagship)", "AIO M.6.1.250M.Selective（2.5 亿参数 · 旗舰）"),
        ("m6_flagship250m_v6_omni_aux_siso_s6003", "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux", "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督）"),
        ("m6_flagship250m_v6_omni_aux_siso_s6001", "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux", "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督）"),
        ("m6_flagship250m_omni_aux_siso_s6003", "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux", "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督）"),
        ("m6_flagship250m_v5_omni_siso_s6002", "AIO M.6.250M · Phase 1 Distillation + SISO", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖）"),
        ("m6_flagship250m_v5_omni_siso_s6001", "AIO M.6.250M · Phase 1 Distillation + SISO", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖）"),
        ("m6_flagship250m_omni_siso_s6002", "AIO M.6.250M · Phase 1 Distillation + SISO", "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖）"),
        ("m6_flagship250m_v4_p2_aac_s6001", "AIO M.6.250M · Phase 2 Closed-Loop RL", "AIO M.6.250M · 二阶段闭环强化学习"),
        ("m6_flagship250m_p2_aac_s6001", "AIO M.6.250M · Phase 2 Closed-Loop RL", "AIO M.6.250M · 二阶段闭环强化学习"),
        ("m6_flagship250m_v4_p2_rloo_s6001", "AIO M.6.250M · Phase 2 Black-Box RL", "AIO M.6.250M · 二阶段纯黑盒强化学习"),
        ("m6_flagship250m_p2_rloo_s6001", "AIO M.6.250M · Phase 2 Black-Box RL", "AIO M.6.250M · 二阶段纯黑盒强化学习"),
        ("m6_flagship250m_s6001", "AIO M.6.250M (250M, flagship)", "AIO M.6.250M（2.5 亿参数 · 旗舰）"),
        ("m6_flagship_s6001", "AIO M.6.250M (250M, flagship)", "AIO M.6.250M（2.5 亿参数 · 旗舰）"),
        ("m6_large39m_s6001", "AIO M.6.39M (39M, flagship)", "AIO M.6.39M（3900 万参数 · 旗舰）"),
        ("m6_large_s6001", "AIO M.6.39M (39M, flagship)", "AIO M.6.39M（3900 万参数 · 旗舰）"),
        ("m6_xl56m_s6001", "AIO M.6.56M (56M, flagship)", "AIO M.6.56M（5600 万参数 · 旗舰）"),
        ("m6_base26m_s6001", "AIO M.6.26M (26M)", "AIO M.6.26M（2600 万参数）"),
        ("m6_small_s6001", "AIO M.6.7M (7M)", "AIO M.6.7M（700 万参数）"),
    ):
        hit = label_hit(run_name)
        assert hit is not None and hit.get("show") is True
        assert hit["en"] == exp_en
        assert hit["zh"] == exp_zh

    assert site_i18n.missing_zh(notes, "site_progress_notes.json") == []
    assert site_i18n.missing_tr(repo_root / "monitoring" / "research-site" / "src") == []

    bars_src = bars_path.read_text(encoding="utf-8")
    curves_src = curves_path.read_text(encoding="utf-8")
    assert 'r.trainer === "m6"' in bars_src
    assert "/^(?:m(?:5|6(?:\\.?\\d+)?)[_-]|aio[-_.]?m\\.?[56])/i" in bars_src
    assert "export function isM5Run(" in bars_src
    assert "export function isM6Run(" in bars_src
    assert "export function displayLabelOf(" in bars_src
    assert "shouldPreferBackendOverHit" in bars_src
    assert 'r.trainer === "m6"' in curves_src
    assert "/^(?:m(?:5|6(?:\\.?\\d+)?)[_-]|aio[-_.]?m\\.?[56])/i" in curves_src


def test_m6_resumed_metrics_rewind_prunes_abandoned_ghost_steps_and_evals(tmp_path):
    """When a run crashes (e.g., OOM at step 98) and resumes from step 75 appending steps 76..80,
    both local `_downsample_train_metrics` and remote `_build_train_curve` / `_colab_run_status` /
    `_worker_run_status` must prune abandoned forward ghost steps (81..98) and any ghost future evals
    while preserving steps 1..75, resumed 76..80, clean sequential op_ema, and valid evals (25, 50, 75)."""
    # Build synthetic chronological metrics: 1..75 (shared), 76..98 (abandoned pre-OOM), 76..80 (resumed)
    shared = [
        {"step": s, "op_cost": 100.0 + float(s), "loss_total": 1.0 - 0.002 * s, "trip_rate": 0.0, "step_s": 90.0}
        for s in range(1, 76)
    ]
    abandoned = [
        {"step": s, "op_cost": 999.0 + float(s), "loss_total": 9.9, "trip_rate": 0.5, "step_s": 120.0}
        for s in range(76, 99)
    ]
    resumed = [
        {"step": s, "op_cost": 10.0 + float(s - 75), "loss_total": 0.55, "trip_rate": 0.0, "step_s": 100.0}
        for s in range(76, 81)
    ]

    # 1. Local `_downsample_train_metrics`: rewound history must match clean uninterrupted lineage bit-for-bit
    clean_pts = ts._downsample_train_metrics(shared + resumed, max_points=120, alpha=0.10)
    rewound_pts = ts._downsample_train_metrics(shared + abandoned + resumed, max_points=120, alpha=0.10)
    assert rewound_pts == clean_pts
    assert len(rewound_pts) == 80
    assert [p["step"] for p in rewound_pts] == list(range(1, 81))
    assert rewound_pts[75]["op_cost"] == 11.0  # step 76 resumed, NOT abandoned 1075.0
    assert rewound_pts[-1]["step"] == 80 and rewound_pts[-1]["op_cost"] == 15.0

    # Multiple consecutive rewinds + same-step retry
    retry_row = {"step": 50, "op_cost": 150.5, "loss_total": 0.85, "trip_rate": 0.0, "step_s": 91.0}
    multi_rewound = shared[:50] + [retry_row] + shared[50:] + abandoned[:10] + abandoned + resumed
    multi_pts = ts._downsample_train_metrics(multi_rewound, max_points=120, alpha=0.10)
    assert [p["step"] for p in multi_pts] == list(range(1, 81))
    assert multi_pts[49]["op_cost"] == 150.5
    assert multi_pts[-1]["op_cost"] == 15.0

    # 2. `build_learning_curves` with raw train_points rewind + max_step guard
    c_direct = ts.build_learning_curves(
        train_points=shared[:5] + [{"step": 6, "op_cost": 999.0}, {"step": 7, "op_cost": 999.0}, {"step": 5, "op_cost": 55.0}, {"step": 6, "op_cost": 66.0}],
        max_step=6,
    )
    assert [p["step"] for p in c_direct["train"]] == [1, 2, 3, 4, 5, 6]
    assert c_direct["train"][4]["op_cost"] == 55.0
    assert c_direct["train"][5]["op_cost"] == 66.0

    # 3. End-to-end Colab & Worker probes on real rewound metrics.jsonl + eval_history.jsonl
    now = 1_798_166_200.0
    start_t = now - 7200.0
    seen_t = now - 30.0
    run_dir = tmp_path / "runs" / "m6_flagship250m_v3_s6001"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"model_name": "AIO M.6.250M.PureNeural", "m6_cfg": {"size": "flagship250m"}, "train_cfg": {"iters": 500, "seed": 6001}}),
        encoding="utf-8",
    )
    mp = run_dir / "metrics.jsonl"
    mp.write_text(
        "\n".join(json.dumps(r) for r in (shared + abandoned + resumed)) + "\n",
        encoding="utf-8",
    )
    os.utime(mp, (seen_t, seen_t))
    (run_dir / "eval_history.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [
            {"step": 25, "eval_mode": "screen", "bench_score": -29.37, "safe_pct": 100.0},
            {"step": 50, "eval_mode": "full_720", "bench_score": -12.99, "safe_pct": 97.62},
            {"step": 75, "eval_mode": "screen", "bench_score": -12.50, "safe_pct": 95.24},
            {"step": 95, "eval_mode": "screen", "bench_score": -88.88, "safe_pct": 50.0},  # ghost pre-OOM eval
        ]) + "\n",
        encoding="utf-8",
    )

    c_script = ts._colab_probe_script(runs_roots=[str(tmp_path / "runs")])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    assert len(c_payload["jobs"]) == 1
    c_rec = dict(c_payload["jobs"][0], running=True, proc_started=start_t)
    c_item = ts._colab_run_status("aio-m5-v5-g4-main", c_rec, None, keep_h=24.0, now=now, hw_hint="G4")
    assert c_item is not None
    assert c_item["state"] == "running"
    assert c_item["rows"] == 80 and c_item["total"] == 500
    assert [p["step"] for p in c_item["curves"]["train"]] == list(range(1, 81))
    assert c_item["curves"]["train"] == clean_pts
    assert [(e["step"], e["mode"], e["bench_score"]) for e in c_item["curves"]["eval"]] == [
        (25, "screen", -29.37),
        (50, "full_720", -12.99),
        (75, "screen", -12.5),
    ]
    assert c_item["bench_score"] == -12.99 and c_item["bench_score_mode"] == "full_720"
    json.dumps(c_item, allow_nan=False)

    w_script = ts._worker_probe_script(runs_roots=[str(tmp_path / "runs")])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    w_by = {j["job"]: j for j in w_payload["jobs"]}
    w_rec = dict(w_by["m6_flagship250m_v3_s6001"], running=True, proc_started=start_t)
    w_item = ts._worker_run_status("guomao", w_rec, keep_h=24.0, now=now)
    assert w_item is not None
    assert w_item["rows"] == 80
    assert [p["step"] for p in w_item["curves"]["train"]] == list(range(1, 81))
    assert w_item["curves"]["train"] == clean_pts
    assert [(e["step"], e["mode"], e["bench_score"]) for e in w_item["curves"]["eval"]] == [
        (25, "screen", -29.37),
        (50, "full_720", -12.99),
        (75, "screen", -12.5),
    ]
    json.dumps(w_item, allow_nan=False)


def test_m6_privileged_teacher_excluded_from_public_train_status(tmp_path):
    """PR #684 guard: training-only privileged teacher runs & eval rows MUST NEVER leak
    into public train-status.json runs, curves, worker run counts, or worker cache."""
    # 1. Command detection rejects train_m6_priv_teacher
    assert ts._is_train_cmd(["python3", "scripts/train_m6_priv_teacher.py", "--out", "/tmp/x"]) is False
    assert ts._is_train_cmd(["python3", "-m", "scripts.train_m6_priv_teacher"]) is False
    assert ts._is_train_cmd(["python3", "scripts/train_m6.py", "--phase2-algo", "aac"]) is True

    # 2. Privileged teacher run & eval record classifiers
    assert ts._is_privileged_teacher_run({"name": "m6_priv_teacher_10m_v1_s6001", "trainer": "m6"}) is True
    assert ts._is_privileged_teacher_run({"name": "custom", "trainer": "m6_priv_teacher"}) is True
    assert ts._is_privileged_teacher_run({"name": "custom", "cmd": "python scripts/train_m6_priv_teacher.py"}) is True
    assert ts._is_privileged_teacher_run({"name": "m6_flagship250m_v4_p2_aac_s6001", "trainer": "m6"}) is False

    # 3. Eval extraction & curve builder drop privileged_teacher_diag_only / deployable_public_score=False rows
    eval_rows = [
        {"step": 25, "eval_mode": "screen", "bench_score": 18.44, "safe_pct": 100.0},
        {"step": 50, "eval_mode": "full_720", "bench_score": 88.88, "safe_pct": 100.0, "privileged_teacher_diag_only": True},
        {"step": 75, "eval_mode": "full_720", "bench_score": 91.23, "safe_pct": 100.0, "deployable_public_score": False},
        {"step": 95, "eval_mode": "full_720", "bench_score": 19.19, "safe_pct": 97.62, "deployable_public_score": True},
    ]
    metrics = ts._extract_dev_eval_metrics([], eval_rows=eval_rows)
    assert metrics["bench_score"] == 19.19
    assert metrics["bench_score_mode"] == "full_720"
    assert metrics["dev_eval_step"] == 95

    run_dir = tmp_path / "m6_mixed_eval"
    run_dir.mkdir()
    (run_dir / "eval_history.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
    (run_dir / "eval_full_720_step60.json").write_text(
        json.dumps({"step": 60, "dev_eval": {"eval_mode": "full_720", "bench_score": 92.5, "safe_pct": 100.0, "privileged_teacher_diag_only": True}}),
        encoding="utf-8",
    )
    curve = ts._read_m5_eval_curve_from_dir(run_dir)
    assert [(p["step"], p["bench_score"]) for p in curve] == [(25, 18.44), (95, 19.19)]
    norm_curve = ts._normalize_eval_curve(eval_rows=eval_rows)
    assert [(p["step"], p["bench_score"]) for p in norm_curve] == [(25, 18.44), (95, 19.19)]

    # 4. collect() filters privileged teacher runs out of runs, worker_meta/colab_meta counts, and cache
    now = 1_798_261_700.0
    cache_path = tmp_path / ".worker-cache.json"

    def fake_worker_poll(host, **kw):
        if host == "guomao":
            return [
                {
                    "name": "m6_priv_teacher_10m_v1_s6001",
                    "job": "guomao:m6_priv_teacher_10m_v1_s6001",
                    "host": "guomao",
                    "state": "running",
                    "rows": 30,
                    "trainer": "m6_priv_teacher",
                }
            ]
        return []

    def fake_colab_poll(sname, **kw):
        return [
            {
                "name": "m6_flagship250m_v4_p2_aac_s6001",
                "job": f"colab:{sname}:m6_flagship250m_v4_p2_aac_s6001",
                "host": f"colab:{sname}",
                "session": sname,
                "state": "running",
                "rows": 150,
                "total": 260,
                "trainer": "m6",
                "bench_score": 19.19,
                "bench_score_mode": "full_720",
                "safe_pct": 97.62,
                "hardware": {"host_tier": "flagship_g4"},
            },
            {
                "name": "m6_privileged_teacher_diag_s6001",
                "job": f"colab:{sname}:m6_privileged_teacher_diag_s6001",
                "host": f"colab:{sname}",
                "session": sname,
                "state": "running",
                "rows": 10,
                "trainer": "m6",
            },
        ]

    payload = ts.collect(
        now=now,
        workers=["guomao", "baolong"],
        cache_path=cache_path,
        poll_fn=fake_worker_poll,
        colab_sessions=["aio-m6-v4-g4-1"],
        colab_poll_fn=fake_colab_poll,
    )
    assert [r["name"] for r in payload["runs"]] == ["m6_flagship250m_v4_p2_aac_s6001"]
    assert payload["workers"]["guomao"]["runs"] == 0
    assert payload["workers"]["baolong"]["runs"] == 0
    assert payload["colab_sessions"]["aio-m6-v4-g4-1"]["runs"] == 1
    raw_out = json.dumps(payload, allow_nan=False)
    assert "priv_teacher" not in raw_out and "privileged_teacher" not in raw_out
    cached_doc = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached_doc["guomao"]["runs"] == []
    assert [r["name"] for r in cached_doc["colab:aio-m6-v4-g4-1"]["runs"]] == ["m6_flagship250m_v4_p2_aac_s6001"]


def test_m61_selective_graph_canonical_labels():
    """M.6.1 runs (`m61` name or `selective_graph=True`) format cleanly in EN/ZH without internal tags."""
    # Exact flagship M.6.1 closed-loop oracle Phase 1 run (realistic config.json + top-level config + name-only)
    full_cfg = {
        "trainer": "m6_train",
        "model_name": "AIO M.6.250M",
        "params": 250_500_000,
        "size": "flagship",
        "seed": 6101,
        "m6_cfg": {"size": "flagship", "selective_graph": True},
        "train_cfg": {
            "size": "flagship",
            "selective_graph": True,
            "stage": "phase1",
            "phase1_teacher": "oracle",
            "wired_closed_loop_oracle": True,
            "include_siso": True,
            "phase2_algo": "rloo",
            "seed": 6101,
        },
    }
    flat_cfg = {
        "selective_graph": True,
        "stage": "phase1",
        "phase1_teacher": "oracle",
        "wired_closed_loop_oracle": True,
    }
    exp_en = "AIO M.6.1.250M · Selective Null-Slot + Closed-Loop Oracle · seed 6101"
    exp_zh = "AIO M.6.1.250M · 选择性空槽跨回路 + 闭环串级教师 · 种子 6101"

    assert ts._is_m6_run("m6_flagship250m_m61_selective_wcl_s6101", config=full_cfg) is True
    assert ts._is_m6_run("m61_flagship250m_s6101") is True

    for run_name, kw, want_en, want_zh in (
        ("m6_flagship250m_m61_selective_wcl_s6101", {"config": full_cfg}, exp_en, exp_zh),
        ("m6_flagship250m_m61_selective_wcl_s6101", {"config": flat_cfg}, exp_en, exp_zh),
        ("m6_flagship250m_m61_selective_wcl_s6101", {}, exp_en, exp_zh),
        (
            "m6_custom_run",
            {
                "cmd": [
                    "python3", "scripts/train_m6.py",
                    "--size", "flagship",
                    "--selective-graph",
                    "--stage", "phase1",
                    "--phase1-teacher", "oracle",
                    "--wired-closed-loop-oracle",
                    "--seed", "6101",
                ],
            },
            exp_en,
            exp_zh,
        ),
        (
            "m6_flagship250m_m61_selective_s6102",
            {
                "config": {
                    "model_name": "AIO M.6.250M",
                    "m6_cfg": {"selective_graph": True},
                    "train_cfg": {
                        "stage": "phase1",
                        "phase1_teacher": "oracle",
                        "wired_closed_loop_oracle": False,
                        "include_siso": True,
                        "seed": 6102,
                    },
                },
            },
            "AIO M.6.1.250M · Selective Null-Slot + SISO · seed 6102",
            "AIO M.6.1.250M · 选择性空槽跨回路 + SISO · 种子 6102",
        ),
        (
            "m6_flagship250m_m61_selective_s6103",
            {
                "config": {
                    "model_name": "AIO M.6.250M",
                    "m6_cfg": {"selective_graph": True},
                    "train_cfg": {
                        "stage": "phase1",
                        "phase1_teacher": "oracle",
                        "wired_closed_loop_oracle": False,
                        "include_siso": False,
                        "seed": 6103,
                    },
                },
            },
            "AIO M.6.1.250M · Selective Null-Slot · Phase 1 · seed 6103",
            "AIO M.6.1.250M · 选择性空槽跨回路 · 一阶段 · 种子 6103",
        ),
        (
            "m6_flagship250m_m61_omni_s6104",
            {
                "config": {
                    "model_name": "AIO M.6.250M",
                    "m6_cfg": {"selective_graph": True},
                    "train_cfg": {
                        "stage": "phase1",
                        "phase1_teacher": "omniplan",
                        "wired_closed_loop_oracle": False,
                        "include_siso": True,
                        "seed": 6104,
                    },
                },
            },
            "AIO M.6.1.250M · Selective Null-Slot · Phase 1 Distillation + SISO · seed 6104",
            "AIO M.6.1.250M · 选择性空槽跨回路 · 一阶段蒸馏（含 SISO 覆盖） · 种子 6104",
        ),
        (
            "m6_flagship250m_m61_p2_aac_s6105",
            {
                "config": {
                    "model_name": "AIO M.6.1.250M",
                    "m6_cfg": {"selective_graph": True},
                    "train_cfg": {"stage": "phase2", "phase2_algo": "aac", "seed": 6105},
                },
            },
            "AIO M.6.1.250M · Selective Null-Slot · Phase 2 Closed-Loop RL · seed 6105",
            "AIO M.6.1.250M · 选择性空槽跨回路 · 二阶段闭环强化学习 · 种子 6105",
        ),
        (
            "AIO-M.6.1.250M-s6106",
            {},
            "AIO M.6.1.250M · Selective Null-Slot · seed 6106",
            "AIO M.6.1.250M · 选择性空槽跨回路 · 种子 6106",
        ),
    ):
        en, zh = ts._parse_m6_label(run_name, **kw)
        assert en == want_en, f"{run_name} {kw}: {en!r} != {want_en!r}"
        assert zh == want_zh, f"{run_name} {kw}: {zh!r} != {want_zh!r}"
        # Public labels must never leak internal codenames/tags
        for bad in ("wcl", "m61", "omni", "priv_teacher", "aac", "rloo"):
            assert bad not in en.lower()
            assert bad not in zh.lower()


def test_train_bars_display_label_never_clobbered_by_generic_catchall(tmp_path):
    """TrainBars.tsx:displayLabelOf must never let a generic catch-all prefix (`m6_flagship250m`)
    override `m6_flagship250m_m61*` or any future specific run prefix that has a richer backend label."""
    import shutil

    repo_root = Path(__file__).resolve().parents[1]
    bars_src = (repo_root / "monitoring" / "research-site" / "src" / "sections" / "TrainBars.tsx").read_text(encoding="utf-8")
    notes = json.loads((repo_root / "experiments" / "shared_rl_view" / "site_progress_notes.json").read_text(encoding="utf-8"))
    labels = notes["train_labels"]

    node = shutil.which("node")
    if not node:
        return

    # Extract pure label-resolution helpers directly from TrainBars.tsx (no JSX / React imports)
    i_start = bars_src.index("function labelHit(")
    i_end = bars_src.index("export function TrainBars(")
    pure_ts = (
        "type TrainLabel = { prefix: string; en: string; zh: string; show?: boolean }\n"
        "type TrainRun = { name: string; trainer?: string; label?: string; label_zh?: string }\n"
        + bars_src[i_start:i_end]
    )
    # Remove unused `span` / `clock` helper dependencies? Neither references React or DOM.
    mod_path = tmp_path / "train_bars_helpers.mts"
    mod_path.write_text(pure_ts, encoding="utf-8")

    # Test harness exercising BOTH full site_progress_notes labels AND a catch-all-only label list
    catchall_only = [l for l in labels if not l["prefix"].startswith(("m6_flagship250m_m61", "m61_", "AIO-M.6.1"))]
    harness = tmp_path / "check.mjs"
    harness.write_text(
        f"""
import assert from "node:assert/strict";
import {{ displayLabelOf, isM6Run, isModernRun }} from {json.dumps(str(mod_path))};

const trEn = (en, _zh) => en;
const trZh = (_en, zh) => zh;
const fullLabels = {json.dumps(labels, ensure_ascii=False)};
const catchAllLabels = {json.dumps(catchall_only, ensure_ascii=False)};

const m61Wcl = {{
  name: "m6_flagship250m_m61_selective_wcl_s6101",
  trainer: "m6",
  label: "AIO M.6.1.250M · Selective Null-Slot + Closed-Loop Oracle · seed 6101",
  label_zh: "AIO M.6.1.250M · 选择性空槽跨回路 + 闭环串级教师 · 种子 6101",
}};
// 1. With full train_labels: exact curated M.6.1.250M.Selective label in EN & ZH
assert.equal(displayLabelOf(m61Wcl, fullLabels, trEn, false), "AIO M.6.1.250M.Selective · Closed-Loop Oracle");
assert.equal(displayLabelOf(m61Wcl, fullLabels, trZh, false), "AIO M.6.1.250M.Selective · 闭环串级教师");
assert.equal(displayLabelOf(m61Wcl, fullLabels, trEn, true), "AIO M.6.1.250M.Selective · Closed-Loop Oracle · seed 6101");
assert.equal(displayLabelOf(m61Wcl, fullLabels, trZh, true), "AIO M.6.1.250M.Selective · 闭环串级教师 · 种子 6101");

// 2. Even WITHOUT m61 entries in train_labels (catch-all `m6_flagship250m` only),
//    m6_flagship250m_m61* is NEVER clobbered by `AIO M.6.250M (250M, flagship)`!
assert.equal(displayLabelOf(m61Wcl, catchAllLabels, trEn, false), "AIO M.6.1.250M · Selective Null-Slot + Closed-Loop Oracle");
assert.equal(displayLabelOf(m61Wcl, catchAllLabels, trZh, false), "AIO M.6.1.250M · 选择性空槽跨回路 + 闭环串级教师");
assert.equal(displayLabelOf(m61Wcl, catchAllLabels, trEn, true), "AIO M.6.1.250M · Selective Null-Slot + Closed-Loop Oracle · seed 6101");
assert.equal(displayLabelOf(m61Wcl, catchAllLabels, trZh, true), "AIO M.6.1.250M · 选择性空槽跨回路 + 闭环串级教师 · 种子 6101");

// 3. Future specific run prefix (`m6_flagship250m_m62_foo_s6201`) & unlisted m61 stage (`m6_flagship250m_m61_omni_s6104`)
const futureM62 = {{
  name: "m6_flagship250m_m62_future_s6201",
  trainer: "m6",
  label: "AIO M.6.2.250M · Future Upgrade · seed 6201",
  label_zh: "AIO M.6.2.250M · 下一代升级 · 种子 6201",
}};
assert.equal(displayLabelOf(futureM62, fullLabels, trEn, false), "AIO M.6.2.250M · Future Upgrade");
assert.equal(displayLabelOf(futureM62, fullLabels, trZh, false), "AIO M.6.2.250M · 下一代升级");

const m61Omni = {{
  name: "m6_flagship250m_m61_omni_s6104",
  trainer: "m6",
  label: "AIO M.6.1.250M · Selective Null-Slot · Phase 1 Distillation + SISO · seed 6104",
  label_zh: "AIO M.6.1.250M · 选择性空槽跨回路 · 一阶段蒸馏（含 SISO 覆盖） · 种子 6104",
}};
assert.equal(displayLabelOf(m61Omni, fullLabels, trEn, false), "AIO M.6.1.250M · Selective Null-Slot · Phase 1 Distillation + SISO");
assert.equal(displayLabelOf(m61Omni, fullLabels, trZh, false), "AIO M.6.1.250M · 选择性空槽跨回路 · 一阶段蒸馏（含 SISO 覆盖）");

// 4. Generic dir name (`m6_flagship250m_s6101`) with M.6.1 backend label via config.json is not clobbered
const m61ViaCfg = {{
  name: "m6_flagship250m_s6101",
  trainer: "m6",
  label: "AIO M.6.1.250M · Selective Null-Slot + Closed-Loop Oracle · seed 6101",
  label_zh: "AIO M.6.1.250M · 选择性空槽跨回路 + 闭环串级教师 · 种子 6101",
}};
assert.equal(displayLabelOf(m61ViaCfg, fullLabels, trEn, false), "AIO M.6.1.250M · Selective Null-Slot + Closed-Loop Oracle");
assert.equal(displayLabelOf(m61ViaCfg, fullLabels, trZh, false), "AIO M.6.1.250M · 选择性空槽跨回路 + 闭环串级教师");

// 5. Existing M.6.0 & M.5 runs keep curated labels intact
const m6Plain = {{
  name: "m6_flagship250m_s6001",
  trainer: "m6",
  label: "AIO M.6.250M · seed 6001",
  label_zh: "AIO M.6.250M · 种子 6001",
}};
assert.equal(displayLabelOf(m6Plain, fullLabels, trEn, false), "AIO M.6.250M (250M, flagship)");
assert.equal(displayLabelOf(m6Plain, fullLabels, trZh, false), "AIO M.6.250M（2.5 亿参数 · 旗舰）");

const m5Retired = {{
  name: "AIO-M.5.61M-Large-s5001",
  trainer: "m5",
  label: "AIO M.5.61M · seed 5001",
  label_zh: "AIO M.5.61M · 种子 5001",
}};
assert.equal(displayLabelOf(m5Retired, fullLabels, trEn, false), "AIO M.5.61M (61M · earlier run)");
assert.equal(displayLabelOf(m5Retired, fullLabels, trZh, false), "AIO M.5.61M（6100 万参数 · 早期实验）");

// 6. m61_* naming recognized by isM6Run and isModernRun
assert.equal(isM6Run({{ name: "m61_flagship250m_s6101" }}), true);
assert.equal(isModernRun({{ name: "m61_flagship250m_s6101" }}), true);

// 7. M.6.2 dual-rollout, paired recovery, and whole-unit supervision labels distinguish s6208 / s6207 / s6206 cleanly without breaking dynamic Phase 1 / Phase 2 backend labels
const m62DualRollout = {{
  name: "m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 1 Dual-Rollout · seed 6208",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 一阶段双轨闭环分歧训练 · 种子 6208",
}};
assert.equal(displayLabelOf(m62DualRollout, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob (250M, dual-rollout)");
assert.equal(displayLabelOf(m62DualRollout, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 双轨闭环分歧训练）");

const m62DualRolloutP2 = {{
  name: "m62_flagship250m_clean_zeroknob_wcl3b_dual_p2_aac_s6209",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL · seed 6209",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习 · 种子 6209",
}};
assert.equal(displayLabelOf(m62DualRolloutP2, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL");
assert.equal(displayLabelOf(m62DualRolloutP2, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习");

const m62PairedRecovery = {{
  name: "m62_flagship250m_clean_zeroknob_wcl3b_pairrec_s6207",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 1 Distillation + SISO · seed 6207",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 一阶段蒸馏（含 SISO 覆盖） · 种子 6207",
}};
assert.equal(displayLabelOf(m62PairedRecovery, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob (250M, paired recovery)");
assert.equal(displayLabelOf(m62PairedRecovery, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 成对恢复训练）");

const m62PairedRecoveryP2 = {{
  name: "m62_flagship250m_clean_zeroknob_wcl3b_pairrec_p2_aac_s6208",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL · seed 6208",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习 · 种子 6208",
}};
assert.equal(displayLabelOf(m62PairedRecoveryP2, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL");
assert.equal(displayLabelOf(m62PairedRecoveryP2, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习");

const m62WholeUnit = {{
  name: "m62_flagship250m_clean_zeroknob_wcl3b_s6206",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 1 Distillation + SISO · seed 6206",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 一阶段蒸馏（含 SISO 覆盖） · 种子 6206",
}};
assert.equal(displayLabelOf(m62WholeUnit, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob (250M, whole-unit supervision)");
assert.equal(displayLabelOf(m62WholeUnit, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 整台统一监督）");

const m62CompletedP1 = {{
  name: "m62_flagship250m_clean_zeroknob_p1cont_s6205",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 1 Distillation + SISO · seed 6205",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 一阶段蒸馏（含 SISO 覆盖） · 种子 6205",
}};
assert.equal(displayLabelOf(m62CompletedP1, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob · Phase 1 Distillation + SISO");
assert.equal(displayLabelOf(m62CompletedP1, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob · 一阶段蒸馏（含 SISO 覆盖）");

const m62WholeUnitP2 = {{
  name: "m62_flagship250m_clean_zeroknob_wcl3b_p2_aac_s6207",
  trainer: "m6",
  label: "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL · seed 6207",
  label_zh: "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习 · 种子 6207",
}};
assert.equal(displayLabelOf(m62WholeUnitP2, fullLabels, trEn, false), "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL");
assert.equal(displayLabelOf(m62WholeUnitP2, fullLabels, trZh, false), "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习");

// 8. M.6.3 Best-of-3 & Handover (s6209) and pure black-box RL fine-tuning (s6210_rloo_v2):
//    crisp bilingual labels with ZERO Chapter V raw jargon leaks (both with backend labels and fallback)
const m63B3Handover = {{
  name: "m63_flagship250m_clean_zeroknob_b3_handover_s6209",
  trainer: "m6",
  label: "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209",
  label_zh: "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209",
}};
assert.equal(isM6Run(m63B3Handover), true);
assert.equal(isModernRun(m63B3Handover), true);
assert.equal(displayLabelOf(m63B3Handover, fullLabels, trEn, false), "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover");
assert.equal(displayLabelOf(m63B3Handover, fullLabels, trZh, false), "AIO M.6.3.250M · 一阶段三选一闭环与通用交接");
assert.equal(displayLabelOf(m63B3Handover, fullLabels, trEn, true), "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209");
assert.equal(displayLabelOf(m63B3Handover, fullLabels, trZh, true), "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209");

const m63B3NoBackend = {{ name: "m63_flagship250m_clean_zeroknob_b3_handover_s6209", trainer: "m6" }};
assert.equal(displayLabelOf(m63B3NoBackend, fullLabels, trEn, false), "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover");
assert.equal(displayLabelOf(m63B3NoBackend, fullLabels, trZh, false), "AIO M.6.3.250M · 一阶段三选一闭环与通用交接");
assert.equal(displayLabelOf(m63B3NoBackend, fullLabels, trEn, true), "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209");
assert.equal(displayLabelOf(m63B3NoBackend, fullLabels, trZh, true), "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209");

const s6210RlooV2 = {{
  name: "s6210_rloo_v2",
  trainer: "m6",
  label: "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210",
  label_zh: "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210",
}};
assert.equal(isM6Run(s6210RlooV2), true);
assert.equal(isModernRun(s6210RlooV2), true);
assert.equal(displayLabelOf(s6210RlooV2, fullLabels, trEn, false), "AIO M.6.3.250M · Phase 2 Black-Box RL");
assert.equal(displayLabelOf(s6210RlooV2, fullLabels, trZh, false), "AIO M.6.3.250M · 二阶段纯黑盒强化学习");
assert.equal(displayLabelOf(s6210RlooV2, fullLabels, trEn, true), "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210");
assert.equal(displayLabelOf(s6210RlooV2, fullLabels, trZh, true), "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210");

// Leading seed extracted when seedless backend label is rendered with includeSeed=true
const s6210Seedless = {{
  name: "s6210_rloo_v2",
  trainer: "m6",
  label: "AIO M.6.3.250M · Phase 2 Black-Box RL",
  label_zh: "AIO M.6.3.250M · 二阶段纯黑盒强化学习",
}};
assert.equal(displayLabelOf(s6210Seedless, fullLabels, trEn, true), "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210");
assert.equal(displayLabelOf(s6210Seedless, fullLabels, trZh, true), "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210");

// Degraded fallback when r.label is absent still emits Chapter V compliant bilingual labels
const s6210NoBackend = {{ name: "s6210_rloo_v2", trainer: "m6" }};
assert.equal(displayLabelOf(s6210NoBackend, fullLabels, trEn, false), "AIO M.6.3 · Phase 2 Black-Box RL");
assert.equal(displayLabelOf(s6210NoBackend, fullLabels, trZh, false), "AIO M.6.3 · 二阶段纯黑盒强化学习");
assert.equal(displayLabelOf(s6210NoBackend, fullLabels, trEn, true), "AIO M.6.3 · Phase 2 Black-Box RL · seed 6210");
assert.equal(displayLabelOf(s6210NoBackend, fullLabels, trZh, true), "AIO M.6.3 · 二阶段纯黑盒强化学习 · 种子 6210");

for (const sample of [m63B3Handover, m63B3NoBackend, s6210RlooV2, s6210Seedless, s6210NoBackend]) {{
  for (const inc of [false, true]) {{
    for (const rendered of [displayLabelOf(sample, fullLabels, trEn, inc), displayLabelOf(sample, fullLabels, trZh, inc)]) {{
      const low = rendered.toLowerCase();
      for (const bad of ["b3", "zeroknob", "wcl3b", "rloo_v2", "rloo", "crn", "m63_", "s6209", "s6210"]) {{
        assert.equal(low.includes(bad), false, `Chapter V leak ${{bad}} in ${{rendered}}`);
      }}
    }}
  }}
}}
console.log("OK");
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node, str(harness)], text=True, capture_output=True)
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "OK"


def test_m6_total_rows_not_hijacked_by_m5_v5_stage_all():
    """`train_m6.py --stage all --phase1-iters 500 --phase2-iters 200` must resolve 700, never legacy M.5 V5 440."""
    cmd_all = [
        "python3", "-u", "/content/AIOGym2/scripts/train_m6.py",
        "--m6-flagship", "--stage", "all",
        "--phase1-iters", "500", "--phase2-iters", "200",
    ]
    assert ts._m5_v5_cmd_total(cmd_all) is None
    assert ts._total_rows(cmd_all, config={"planned_total_steps": 700}) == 700
    assert ts._total_rows(cmd_all, config=None) == 700

    # When only stage is passed on CLI without explicit iters, fall through to config["planned_total_steps"]
    cmd_cfg_only = ["python3", "scripts/train_m6.py", "--m6-flagship", "--stage", "all"]
    assert ts._m5_v5_cmd_total(cmd_cfg_only) is None
    assert ts._total_rows(cmd_cfg_only, config={"planned_total_steps": 700}) == 700

    # Phase 1 / Phase 2 explicit CLI & stop-after
    assert ts._total_rows(["python3", "scripts/train_m6.py", "--stage", "phase1", "--phase1-iters", "500"]) == 500
    assert ts._total_rows(["python3", "scripts/train_m6.py", "--stage", "phase2", "--phase2-iters", "200"]) == 200
    assert ts._total_rows(cmd_all + ["--stop-after", "550"]) == 550

    # M.7 commands also never fall into M.5 V5 440
    cmd_m7 = ["python3", "scripts/train_m7.py", "--stage", "all", "--phase1-iters", "150", "--phase2-iters", "100"]
    assert ts._m5_v5_cmd_total(cmd_m7) is None
    assert ts._total_rows(cmd_m7, config={"planned_total_steps": 250}) == 250

    # Legacy M.5 V5 `--stage all` remains unchanged (440)
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--v5-flagship", "--stage", "all"]) == 440


def test_m6_stage_all_label_switches_to_phase2_from_live_metrics_or_step():
    """`--stage all` runs display Phase 1 during Steps <= phase1_iters and switch cleanly to Phase 2 RL after handoff."""
    cfg = {
        "model_name": "AIO M.6.2.250M.ZeroKnob",
        "params": 249_775_266,
        "m6_cfg": {"obs_version": "clean_v2", "action_space": "box_v2", "edge_gate_mode": "softmax_sink"},
        "train_cfg": {
            "stage": "all",
            "phase1_teacher": "omniplan",
            "phase1_iters": 500,
            "phase2_iters": 200,
            "phase2_algo": "rloo",
            "include_siso": True,
            "seed": 6201,
        },
    }
    en_p1, zh_p1 = ts._parse_m6_label(
        "m62_flagship250m_clean_zeroknob_s6201",
        config=cfg,
        rows=[{"step": 400, "phase": "phase1"}],
        done_rows=400,
    )
    assert "Phase 1 Distillation" in en_p1 and "Phase 2" not in en_p1
    assert "一阶段蒸馏" in zh_p1 and "二阶段" not in zh_p1

    en_p2, zh_p2 = ts._parse_m6_label(
        "m62_flagship250m_clean_zeroknob_s6201",
        config=cfg,
        rows=[{"step": 500, "phase": "phase1"}, {"step": 512, "phase": "phase2"}],
        done_rows=512,
    )
    assert en_p2 == "AIO M.6.2.250M.ZeroKnob · Phase 2 Black-Box RL · seed 6201"
    assert zh_p2 == "AIO M.6.2.250M.ZeroKnob · 二阶段纯黑盒强化学习 · 种子 6201"

    # Also works via `done_rows > phase1_iters` when `rows` omits `phase`
    en_p2_step, zh_p2_step = ts._parse_m6_label(
        "m62_flagship250m_clean_zeroknob_s6201",
        config=cfg,
        rows=[{"step": 542}],
        done_rows=542,
    )
    assert en_p2_step == "AIO M.6.2.250M.ZeroKnob · Phase 2 Black-Box RL · seed 6201"
    assert zh_p2_step == "AIO M.6.2.250M.ZeroKnob · 二阶段纯黑盒强化学习 · 种子 6201"


def test_m62_dual_rollout_label_parsing():
    """Outcome-verified dual-rollout Phase 1 runs emit clean bilingual labels via config, CLI, or name token."""
    cfg_dual = {
        "model_name": "AIO M.6.2.250M.ZeroKnob",
        "params": 249_775_266,
        "m6_cfg": {"obs_version": "clean_v2", "action_space": "box_v2", "edge_gate_mode": "softmax_sink"},
        "train_cfg": {
            "stage": "phase1",
            "phase1_teacher": "omniplan",
            "phase1_dual_rollout": True,
            "include_siso": True,
            "seed": 6208,
        },
    }
    en, zh = ts._parse_m6_label("m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208", config=cfg_dual)
    assert en == "AIO M.6.2.250M.ZeroKnob · Phase 1 Dual-Rollout · seed 6208"
    assert zh == "AIO M.6.2.250M.ZeroKnob · 一阶段双轨闭环分歧训练 · 种子 6208"

    # CLI detection when config is absent
    en_cli, zh_cli = ts._parse_m6_label(
        "m62_flagship250m_clean_zeroknob_wcl3b_s6208",
        cmd=["python3", "scripts/train_m6.py", "--m6-flagship", "--phase1-dual-rollout", "--seed", "6208"],
    )
    assert en_cli == "AIO M.6.2.250M.ZeroKnob · Phase 1 Dual-Rollout · seed 6208"
    assert zh_cli == "AIO M.6.2.250M.ZeroKnob · 一阶段双轨闭环分歧训练 · 种子 6208"

    # Name-only fallback when neither config nor CLI specifies phase1_dual_rollout
    en_name, zh_name = ts._parse_m6_label("m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208")
    assert en_name == "AIO M.6.2.250M.ZeroKnob · Phase 1 Dual-Rollout · seed 6208"
    assert zh_name == "AIO M.6.2.250M.ZeroKnob · 一阶段双轨闭环分歧训练 · 种子 6208"

    # Explicit Phase 2 transition overrides Phase 1 dual-rollout label cleanly
    cfg_all = {
        **cfg_dual,
        "train_cfg": {
            **cfg_dual["train_cfg"],
            "stage": "all",
            "phase1_iters": 500,
            "phase2_iters": 200,
            "phase2_algo": "aac",
        },
    }
    en_p2, zh_p2 = ts._parse_m6_label(
        "m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208",
        config=cfg_all,
        rows=[{"step": 505, "phase": "phase2"}],
        done_rows=505,
    )
    assert en_p2 == "AIO M.6.2.250M.ZeroKnob · Phase 2 Closed-Loop RL · seed 6208"
    assert zh_p2 == "AIO M.6.2.250M.ZeroKnob · 二阶段闭环强化学习 · 种子 6208"


def test_parse_colab_usage_output_and_quota_collection(tmp_path):
    raw_text = (
        "\n[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "Current balance: 591.68 compute units\n"
        "Usage rate: 12.35/hr\n"
        "Active assignments: 1\n"
    )
    parsed = ts.parse_colab_usage_output(raw_text)
    assert parsed == {
        "compute_units_balance": 591.68,
        "usage_rate_cu_per_hr": 12.35,
        "active_assignments": 1,
    }
    assert ts.parse_colab_usage_output("no balance here") is None

    cache_p = tmp_path / "cache.json"
    now = 1_800_000_000.0

    # 1. Live active G4 session computes hours from live rate and caches g4_rate_cu_per_hr
    out_live = ts.collect(
        now=now,
        cache_path=cache_p,
        colab_sessions="aio-m62-g4-1",
        colab_poll_fn=lambda *a, **k: [],
        colab_usage_fn=lambda **k: parsed,
    )
    q = out_live["colab_quota"]
    assert q["ok"] is True
    assert q["stale"] is False
    assert q["compute_units_balance"] == 591.68
    assert q["g4_rate_cu_per_hr"] == 12.35
    assert q["g4_hours_remaining"] == 47.9
    assert q["rate_source"] == "live"

    # 2. Idle between 24h G4 recycles (active_assignments=0, usage_rate=0) reuses cached G4 rate
    out_idle = ts.collect(
        now=now + 60,
        cache_path=cache_p,
        colab_sessions="auto",
        colab_discover_fn=lambda **k: [],
        colab_poll_fn=lambda *a, **k: [],
        colab_usage_fn=lambda **k: {
            "compute_units_balance": 580.0,
            "usage_rate_cu_per_hr": 0.0,
            "active_assignments": 0,
        },
    )
    q_idle = out_idle["colab_quota"]
    assert q_idle["ok"] is True
    assert q_idle["stale"] is False
    assert q_idle["g4_rate_cu_per_hr"] == 12.35
    assert q_idle["rate_source"] == "cached"
    assert q_idle["g4_hours_remaining"] == round(580.0 / 12.35, 1)

    # 3. Transient `colab usage` failure falls back gracefully to stale cached quota
    def _boom(**k):
        raise RuntimeError("network timeout")

    out_stale = ts.collect(
        now=now + 120,
        cache_path=cache_p,
        colab_sessions="aio-m62-g4-1",
        colab_poll_fn=lambda *a, **k: [],
        colab_usage_fn=_boom,
    )
    q_stale = out_stale["colab_quota"]
    assert q_stale["ok"] is False
    assert q_stale["stale"] is True
    assert q_stale["compute_units_balance"] == 580.0
    assert q_stale["g4_hours_remaining"] == round(580.0 / 12.35, 1)
    assert q_stale["error"] == "RuntimeError"


def test_m63_s6209_and_rloo_v2_s6210_labels_telemetry_and_chapter_v(tmp_path):
    """M.6.3 flagship (`m63_flagship250m_clean_zeroknob_b3_handover_s6209`) and `train_m6_rloo_v2.py`
    (`s6210_rloo_v2`) stream end-to-end through Colab/worker probes with exact curves, total steps,
    bench_score/safe_pct, and crisp EN/ZH labels free of Chapter V raw internal jargon."""
    assert "scripts.train_m6_rloo_v2" in ts.TRAIN_MODULES
    assert "aio.m6.rloo_v2_trainer" in ts.TRAIN_MODULES

    # 1. Command & run detection for `train_m6_rloo_v2.py` and `-m scripts.train_m6_rloo_v2`
    for cmd in (
        ["python3", "scripts/train_m6_rloo_v2.py", "--out-dir", "runs/s6210_rloo_v2", "--steps", "500", "--seed", "6210"],
        ["python3", "-m", "scripts.train_m6_rloo_v2", "--steps", "500"],
        ["python3", "-m", "aio.m6.rloo_v2_trainer", "--steps", "300"],
        ["python3", "aio/m6/rloo_v2_trainer.py", "--steps", "300"],
    ):
        assert ts._is_train_cmd(cmd) is True
        assert ts._is_m6_cmd(cmd) is True
        assert ts._is_m6_rloo_v2_cmd(cmd) is True
        assert ts._is_m6_run("s6210_rloo_v2", cmd=cmd) is True

    # CLI `--steps` resolves planned total steps cleanly without affecting other trainers
    assert ts._total_rows(["python3", "scripts/train_m6_rloo_v2.py", "--steps", "500"]) == 500
    assert ts._total_rows(["python3", "-m", "scripts.train_m6_rloo_v2", "--steps=350"]) == 350
    assert ts._total_rows(["python3", "scripts/train_m6_rloo_v2.py"], config={"trainer": "m6_rloo_v2", "planned_total_steps": 500}) == 500
    assert ts._total_rows(["python3", "scripts/train_m6_rloo_v2.py"], config={"trainer": "m6_rloo_v2", "train_cfg": {"steps": 450}}) == 450
    assert ts._is_m6_run("s6210_rloo_v2") is True
    assert ts._is_m6_run("custom_phase2_dir", rows=[{"step": 1, "phase2_algo": "rloo_v2"}]) is True

    # 2. Label parsing across config, CLI, and dir-name-only for s6209 & s6210
    cfg_s6209 = {
        "trainer": "m6_train",
        "model_name": "AIO M.6.2.250M.ZeroKnob",
        "params": 249_775_266,
        "size": "flagship",
        "seed": 6209,
        "planned_total_steps": 350,
        "iters": 350,
        "m6_cfg": {"size": "flagship", "obs_version": "clean_v2", "action_space": "box_v2", "edge_gate_mode": "softmax_sink"},
        "train_cfg": {
            "stage": "phase1",
            "phase1_teacher": "omniplan",
            "phase1_best_of_3": True,
            "handover_curriculum": True,
            "edge_log_n_margin": True,
            "include_siso": True,
            "seed": 6209,
        },
    }
    cfg_s6210 = {
        "trainer": "m6_rloo_v2",
        "stage": "phase2",
        "phase2_algo": "rloo",
        "rl_mode": "rloo",
        "model_name": "AIO M.6.2.250M.ZeroKnob",
        "params": 249_775_266,
        "size": "flagship",
        "seed": 6210,
        "planned_total_steps": 500,
        "iters": 500,
        "m6_cfg": {"size": "flagship", "obs_version": "clean_v2", "action_space": "box_v2", "edge_gate_mode": "softmax_sink"},
        "train_cfg": {
            "init_from": "runs/m63_flagship250m_clean_zeroknob_b3_handover_s6209/best_full720.pt",
            "use_handover_curriculum": True,
            "steps": 500,
            "seed": 6210,
        },
    }

    label_cases = [
        (
            "m63_flagship250m_clean_zeroknob_b3_handover_s6209",
            {"config": cfg_s6209},
            "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209",
            "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209",
        ),
        (
            "m63_flagship250m_clean_zeroknob_b3_handover_s6209",
            {},
            "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209",
            "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209",
        ),
        (
            "m63_custom_run",
            {"cmd": ["python3", "scripts/train_m6.py", "--m6-flagship", "--phase1-best-of-3", "--handover-curriculum", "--seed", "6209"]},
            "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209",
            "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209",
        ),
        (
            "m63_flagship250m_b3_s6209",
            {},
            "AIO M.6.3.250M · Phase 1 Best-of-3 Rollout · seed 6209",
            "AIO M.6.3.250M · 一阶段三选一闭环训练 · 种子 6209",
        ),
        (
            "m63_flagship250m_handover_s6209",
            {},
            "AIO M.6.3.250M · Phase 1 Generalized Handover · seed 6209",
            "AIO M.6.3.250M · 一阶段通用交接课程训练 · 种子 6209",
        ),
        (
            "s6210_rloo_v2",
            {"config": cfg_s6210},
            "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210",
            "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210",
        ),
        (
            "s6210_rloo_v2",
            {
                "cmd": [
                    "python3", "scripts/train_m6_rloo_v2.py",
                    "--init-from", "runs/m63_flagship250m_clean_zeroknob_b3_handover_s6209/best_full720.pt",
                    "--out-dir", "runs/s6210_rloo_v2",
                    "--steps", "500",
                ]
            },
            "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210",
            "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210",
        ),
        (
            "s6210_rloo_v2",
            {},
            "AIO M.6.3 · Phase 2 Black-Box RL · seed 6210",
            "AIO M.6.3 · 二阶段纯黑盒强化学习 · 种子 6210",
        ),
        (
            "m63_flagship250m_clean_zeroknob_b3_handover_s6209",
            {
                "config": {**cfg_s6209, "train_cfg": {**cfg_s6209["train_cfg"], "stage": "all", "phase1_iters": 350, "phase2_algo": "rloo"}},
                "rows": [{"step": 355, "phase": "phase2"}],
                "done_rows": 355,
            },
            "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6209",
            "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6209",
        ),
    ]
    chapter_v_forbidden = ("b3", "zeroknob", "wcl3b", "rloo_v2", "rloo", "crn", "m63_", "s6209", "s6210")
    for run_name, kw, want_en, want_zh in label_cases:
        en, zh = ts._parse_m6_label(run_name, **kw)
        assert en == want_en, f"{run_name} {kw}: {en!r} != {want_en!r}"
        assert zh == want_zh, f"{run_name} {kw}: {zh!r} != {want_zh!r}"
        for bad in chapter_v_forbidden:
            assert bad not in en.lower(), f"Chapter V leak {bad!r} in EN label {en!r}"
            assert bad not in zh.lower(), f"Chapter V leak {bad!r} in ZH label {zh!r}"

    # 3. End-to-end Colab G4 & worker probe streaming for BOTH s6209 and s6210_rloo_v2
    now = 1_798_630_000.0
    start_t = now - 3600.0
    seen_t = now - 15.0
    report, unit_payload, expected_capped, _ = _build_full720_test_losses_and_expected()

    remote_root = tmp_path / "g4_runs"
    d_s6209 = remote_root / "m63_flagship250m_clean_zeroknob_b3_handover_s6209"
    d_s6209.mkdir(parents=True)
    (d_s6209 / "config.json").write_text(json.dumps(cfg_s6209), encoding="utf-8")
    m_s6209 = d_s6209 / "metrics.jsonl"
    m_s6209.write_text(
        "\n".join(
            json.dumps({
                "step": st,
                "iter": st,
                "phase": "phase1",
                "op_cost": round(40.0 - 0.3 * st, 3),
                "loss_total": round(1.9 - 0.01 * st, 4),
                "trip_rate": 0.0,
                "aux_sign_acc": round(0.60 + 0.004 * st, 4),
                "kl_ema": 0.0,
                "grad_norm": 2.1,
                "step_s": 33.0,
                "elapsed_s": st * 33.0,
            })
            for st in range(1, 51)
        ) + "\n",
        encoding="utf-8",
    )
    os.utime(m_s6209, (seen_t, seen_t))
    (d_s6209 / "eval_history.jsonl").write_text(
        json.dumps({"step": 25, "mode": "screen", "eval_mode": "screen", "steps": 384, "n_scale": 0.5, "bench_score": 48.25, "safe_pct": 100.0, "mean_loss": 13.4, "mean_in_band_pct": 76.2}) + "\n",
        encoding="utf-8",
    )
    # Test full720 log-line fallback including `(loss=..., ib=...%)` alongside eval_full_720_step50.json
    (d_s6209 / "train.log").write_text(
        "[m6 dev-full720 @ step 50] score=51.80/100 safe=99.4% (loss=11.234, ib=81.5%)\n",
        encoding="utf-8",
    )
    (d_s6209 / "eval_full_720_step50.json").write_text(
        json.dumps({"step": 50, "dev_eval": {"eval_mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 51.80, "safe_pct": 99.4}, "report": report}),
        encoding="utf-8",
    )

    d_s6210 = remote_root / "s6210_rloo_v2"
    d_s6210.mkdir(parents=True)
    (d_s6210 / "config.json").write_text(json.dumps(cfg_s6210), encoding="utf-8")
    m_s6210 = d_s6210 / "metrics.jsonl"
    m_s6210.write_text(
        "\n".join(
            json.dumps({
                "step": st,
                "iter": st,
                "phase": "phase2",
                "phase2_algo": "rloo_v2",
                "elapsed_s": st * 42.0,
                "ts": start_t + st * 42.0,
                "step_s": 42.0,
                "t_row": 42.0,
                "op_cost": round(28.0 - 0.1 * st, 3),
                "trip_rate": 0.01,
                "loss_total": round(-0.02 + 0.0005 * st, 5),
                "ppo_loss": -0.025,
                "anchor_loss": 0.004,
                "approx_kl": 0.0031,
                "kl_ema": 0.0028,
                "grad_norm": 0.85,
                "step_timers": {"t_env_s": 2.0, "t_rollout_s": 25.0, "t_update_s": 15.0, "t_eval_s": 0.0},
            })
            for st in range(1, 51)
        ) + "\n",
        encoding="utf-8",
    )
    os.utime(m_s6210, (seen_t, seen_t))
    (d_s6210 / "eval_history.jsonl").write_text(
        json.dumps({"step": 25, "mode": "screen", "eval_mode": "screen", "steps": 384, "n_scale": 0.5, "bench_score": 52.4, "safe_pct": 100.0, "mean_loss": 10.9, "mean_in_band_pct": 80.1}) + "\n"
        + json.dumps({"step": 50, "mode": "full_720", "eval_mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 55.1, "safe_pct": 100.0, "mean_loss": 9.8, "mean_in_band_pct": 83.2, "unit_scored_losses": unit_payload}) + "\n",
        encoding="utf-8",
    )
    (d_s6210 / "best_full720_eval.json").write_text(
        json.dumps({"step": 50, "mode": "full_720", "eval_mode": "full_720", "bench_score": 55.1, "safe_pct": 100.0, "unit_scored_losses": unit_payload}),
        encoding="utf-8",
    )

    c_script = ts._colab_probe_script(runs_roots=[str(remote_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    c_by = {j["job"]: j for j in c_payload["jobs"]}
    assert set(c_by) == {"m63_flagship250m_clean_zeroknob_b3_handover_s6209", "s6210_rloo_v2"}

    gpu_g4 = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "util_pct": 88.0,
        "mem_used_mb": 62000.0,
        "mem_total_mb": 97887.0,
        "power_w": 320.0,
        "temp_c": 56.0,
    }
    item_09 = ts._colab_run_status(
        "aio-m62-g4-2",
        dict(c_by["m63_flagship250m_clean_zeroknob_b3_handover_s6209"], running=True, proc_started=start_t),
        gpu_g4, keep_h=24.0, now=now, hw_hint="G4",
    )
    item_10 = ts._colab_run_status(
        "aio-m62-g4-2",
        dict(c_by["s6210_rloo_v2"], running=True, proc_started=start_t),
        gpu_g4, keep_h=24.0, now=now, hw_hint="G4",
    )
    assert item_09 is not None and item_10 is not None
    assert item_09["trainer"] == "m6" and item_09["rows"] == 50 and item_09["total"] == 350
    assert item_09["label"] == "AIO M.6.3.250M · Phase 1 Best-of-3 & Handover · seed 6209"
    assert item_09["label_zh"] == "AIO M.6.3.250M · 一阶段三选一闭环与通用交接 · 种子 6209"
    assert item_09["bench_score"] == expected_capped and item_09["bench_score_mode"] == "full_720" and item_09["safe_pct"] == 99.4
    assert len(item_09["curves"]["train"]) == 50
    assert [(e["step"], e["mode"]) for e in item_09["curves"]["eval"]] == [(25, "screen"), (50, "full_720")]
    assert item_09["curves"]["eval"][1]["mean_loss"] == 11.234
    assert item_09["curves"]["eval"][1]["mean_in_band_pct"] == 81.5

    assert item_10["trainer"] == "m6" and item_10["rows"] == 50 and item_10["total"] == 500
    assert item_10["label"] == "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210"
    assert item_10["label_zh"] == "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210"
    assert item_10["bench_score"] == expected_capped and item_10["bench_score_mode"] == "full_720" and item_10["safe_pct"] == 100.0
    assert len(item_10["curves"]["train"]) == 50
    assert item_10["curves"]["train"][-1]["kl_ema"] == 0.0028
    assert item_10["curves"]["train"][-1]["aux_sign_acc"] is None
    assert [(e["step"], e["mode"]) for e in item_10["curves"]["eval"]] == [(25, "screen"), (50, "full_720")]

    # Worker probe also discovers standalone s6210_rloo_v2 cleanly
    w_script = ts._worker_probe_script(runs_roots=[str(remote_root)])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    assert "scripts.train_m6_rloo_v2" in w_payload["train_modules"]
    w_by = {j["job"]: j for j in w_payload["jobs"]}
    assert "s6210_rloo_v2" in w_by and "m63_flagship250m_clean_zeroknob_b3_handover_s6209" in w_by
    w_10 = ts._worker_run_status("guomao", dict(w_by["s6210_rloo_v2"], running=True, proc_started=start_t), keep_h=24.0, now=now)
    assert w_10 is not None and w_10["trainer"] == "m6" and w_10["total"] == 500
    assert w_10["label"] == "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6210"
    assert w_10["label_zh"] == "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6210"

    for item in (item_09, item_10, w_10):
        assert site_i18n.missing_zh(item, "train-status.json") == []
        json.dumps(item, allow_nan=False)





