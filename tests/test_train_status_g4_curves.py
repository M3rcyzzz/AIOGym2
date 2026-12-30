"""Unit tests for M.5 telemetry, live Colab G4 polling, downsampled learning curves, and site parity."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from experiments.shared_rl_view import site_i18n
from monitoring import train_status as ts


def test_m5_command_detection_and_bilingual_labels():
    assert ts._is_train_cmd(["python3", "scripts/train_m5.py", "--out", "/content/runs/m5_run", "--iters", "2000"]) is True
    assert ts._is_train_cmd(["python3", "/content/AIOGym2/scripts/train_m5.py", "--size", "large"]) is True
    assert ts._is_train_cmd(r"D:\codebase\AIOGym2\.venv\Scripts\python.exe D:\codebase\AIOGym2\scripts\train_m5.py --out D:\runs\m5") is True
    assert ts._is_train_cmd(["python3", "-m", "scripts.train_m5", "--iters", "1200"]) is True
    assert ts._is_train_cmd(["python3", "-m", "aio.m4.bench_suite", "eval-hflash"]) is False

    en, zh = ts._parse_m5_label("m5_arm2_small_glr_lg_s5001")
    assert en == "AIO M.5 Small (7.8M) · seed 5001"
    assert zh == "AIO M.5 Small（7.8M） · 种子 5001"

    en2, zh2 = ts._parse_m5_label(
        "m5_custom_run",
        cmd=["python3", "scripts/train_m5.py", "--size", "large", "--temporal-mode", "gru_ms", "--pair-mem-mode", "fixed_stats", "--seed", "777"],
    )
    assert en2 == "AIO M.5 Large (60.6M) · seed 777"
    assert zh2 == "AIO M.5 Large（60.6M） · 种子 777"

    en3, zh3 = ts._parse_m5_label(
        "m5_arm2_small_glr_lg_s5001",
        config={
            "model_name": "AIO M.5.8M.PureNeural",
            "temporal_mode": "gated_linear",
            "pair_mem_mode": "learned_gated",
            "seed": 5001,
        },
    )
    assert en3 == "AIO M.5.8M · seed 5001"
    assert zh3 == "AIO M.5.8M · 种子 5001"

    # xl100m / 101m / 100m runs follow canonical `AIO M.5.101M` naming across name, CLI, and config
    assert ts._is_m5_run("m5_v51_xl100m_muon_s5001") is True
    for run_name, kw, exp_en, exp_zh in (
        ("m5_v51_xl100m_muon_s5001", {}, "AIO M.5.101M · seed 5001", "AIO M.5.101M · 种子 5001"),
        ("m5_v51_101m_muon_s5001", {}, "AIO M.5.101M · seed 5001", "AIO M.5.101M · 种子 5001"),
        ("m5_v51_100m_s5001", {}, "AIO M.5.101M · seed 5001", "AIO M.5.101M · 种子 5001"),
        ("m5_v51_xl100m_muon", {}, "AIO M.5.101M", "AIO M.5.101M"),
        (
            "m5_custom_run",
            {"cmd": ["python3", "scripts/train_m5_v5.py", "--v5-flagship", "--size", "xl100m", "--seed", "5001"]},
            "AIO M.5.101M · seed 5001",
            "AIO M.5.101M · 种子 5001",
        ),
        (
            "m5_v51_xl100m_muon_s5001",
            {"config": {"model_name": "AIO M.5.101M.PureNeural", "m5_cfg": {"size": "xl100m"}, "train_cfg": {"seed": 5001}}},
            "AIO M.5.101M · seed 5001",
            "AIO M.5.101M · 种子 5001",
        ),
    ):
        en_xl, zh_xl = ts._parse_m5_label(run_name, **kw)
        assert en_xl == exp_en
        assert zh_xl == exp_zh


def test_m5_metrics_downsampling_ema_sparse_aux_and_strict_json():
    raw_rows = []
    for step in range(1, 501):
        is_mech = (step % 3 == 0)
        # Noisy batch-to-batch linear/mech jumps on mean_raw_op
        op = 240.0 - 0.25 * step + (90.0 if is_mech else -30.0)
        aux = None if is_mech else min(0.98, 0.45 + 0.001 * step)
        row = {
            "step": step,
            "iter": step,
            "domain": "hflash_mech" if is_mech else "hflash_linear",
            "family": "semicon_rtp" if is_mech else "standard_v2",
            "shape": "mech" if is_mech else "12x5",
            "mean_raw_op": float("nan") if step == 250 else op,
            "loss_total": float("inf") if step == 251 else (50.0 / (1.0 + 0.01 * step)),
            "trip_rate": max(0.0, 0.20 - 0.0003 * step),
            "aux_sign_acc": aux,
            "kl_ema": 0.02 + 0.001 * math.sin(step),
            "grad_norm": 1.2 + 0.3 * math.cos(step),
            "step_s": 18.5,
            "elapsed_s": step * 18.5,
            "peak_vram_gb": 22.4,
        }
        raw_rows.append(row)

    pts = ts._downsample_train_metrics(raw_rows, max_points=120, alpha=0.10)
    assert len(pts) == 120
    assert pts[0]["step"] == 1
    assert pts[-1]["step"] == 500
    steps = [p["step"] for p in pts]
    assert steps == sorted(set(steps))

    # Every interior bin spans multiple steps including linear steps -> aux_sign_acc is finite and rising!
    aux_vals = [p["aux_sign_acc"] for p in pts if p["aux_sign_acc"] is not None]
    assert len(aux_vals) >= 115
    assert aux_vals[-1] > aux_vals[0] + 0.30

    # op_ema must be strictly smoother than noisy raw op_cost
    raw_ops = [p["op_cost"] for p in pts if p["op_cost"] is not None]
    ema_ops = [p["op_ema"] for p in pts if p["op_ema"] is not None]
    raw_jumps = sum(abs(b - a) for a, b in zip(raw_ops, raw_ops[1:]))
    ema_jumps = sum(abs(b - a) for a, b in zip(ema_ops, ema_ops[1:]))
    assert ema_jumps < raw_jumps
    assert ema_ops[-1] < ema_ops[0]

    # Strict RFC-8259 JSON serialization (zero NaN / Infinity)
    serialized = json.dumps(pts, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized


def test_m5_eval_curve_merging_screen_full720_best_and_log_fallback(tmp_path):
    run_dir = tmp_path / "m5_arm2_small_glr_lg_s5001"
    run_dir.mkdir()

    # eval_history.jsonl with flat screen records
    (run_dir / "eval_history.jsonl").write_text(
        json.dumps({
            "step": 200, "eval_mode": "screen", "dev_score": -1.85,
            "mean_loss": 7.12, "mean_in_band_pct": 58.4, "mean_safe_pct": 97.5,
        }) + "\n"
        + json.dumps({
            "step": 400, "eval_mode": "screen", "dev_score": -1.32,
            "mean_loss": 4.91, "mean_in_band_pct": 71.2, "mean_safe_pct": 99.1,
        }) + "\n",
        encoding="utf-8",
    )
    # Full-720 checkpoint file with heavy report payload (must be stripped, not pollute curve!)
    (run_dir / "eval_full_720_step400.json").write_text(
        json.dumps({
            "step": 400,
            "dev_eval": {
                "eval_mode": "full_720",
                "steps": 720,
                "n_scale": 1.0,
                "dev_score": -1.48,
                "dev_full720_score": -1.48,
                "mean_loss": 5.34,
                "mean_in_band_pct": 68.7,
                "mean_safe_pct": 98.8,
            },
            "report": {"huge_blob": "x" * 50000},
        }),
        encoding="utf-8",
    )
    # best_eval.json at step 400 (duplicate of eval_history step 400 screen -> deduped)
    (run_dir / "best_eval.json").write_text(
        json.dumps({
            "step": 400,
            "dev_eval": {
                "eval_mode": "screen",
                "dev_score": -1.32,
                "mean_loss": 4.91,
                "mean_in_band_pct": 71.2,
                "mean_safe_pct": 99.1,
            },
        }),
        encoding="utf-8",
    )
    # Log fallback adds step 100 screen that wasn't in eval_history.jsonl
    (run_dir / "train.log").write_text(
        "[m5 dev-screen @ step 100] dev_screen_score=-2.4100 (steps=384, n_scale=0.5) loss=11.500 in_band=45.2% safe=95.0%\n",
        encoding="utf-8",
    )

    curve = ts._read_m5_eval_curve_from_dir(run_dir)
    assert [(p["step"], p["mode"]) for p in curve] == [
        (100, "screen"),
        (200, "screen"),
        (400, "screen"),
        (400, "full_720"),
    ]
    assert curve[0]["dev_score"] == -2.41
    assert curve[0]["mean_in_band_pct"] == 45.2
    assert curve[3]["mode"] == "full_720"
    assert curve[3]["dev_score"] == -1.48
    assert curve[3]["mean_safe_pct"] == 98.8
    # Pure-DEV eval must NEVER masquerade as official frozen 8-track benchmark score
    assert ts.eval_summary(run_dir) is None
    json.dumps(curve, allow_nan=False)


def test_colab_probe_script_execution_banner_parsing_and_run_status(tmp_path):
    now = 1_797_930_000.0
    runs_root = tmp_path / "runs"
    rd = runs_root / "m5_arm2_small_glr_lg_s5001"
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(
        json.dumps({
            "model_name": "AIO M.5.8M.PureNeural",
            "size": "small",
            "temporal_mode": "gated_linear",
            "pair_mem_mode": "learned_gated",
            "iters": 1200,
            "seed": 5001,
        }),
        encoding="utf-8",
    )
    lines = []
    for st in range(1, 201):
        lines.append(json.dumps({
            "step": st,
            "iter": st,
            "domain": "hflash_linear" if st % 2 else "hflash_mech",
            "mean_raw_op": 200.0 - 0.4 * st,
            "loss_total": 40.0 - 0.1 * st,
            "trip_rate": 0.05,
            "aux_sign_acc": (0.50 + 0.002 * st) if st % 2 else None,
            "kl_ema": 0.03,
            "grad_norm": 1.5,
            "step_s": 20.0,
            "elapsed_s": st * 20.0,
            "peak_vram_gb": 21.5,
        }))
    mp = rd / "metrics.jsonl"
    mp.write_text("\n".join(lines) + "\n{\"step\": 201, \"broken", encoding="utf-8")
    os.utime(mp, (now - 15, now - 15))
    (rd / "eval_history.jsonl").write_text(
        json.dumps({"step": 100, "eval_mode": "screen", "dev_score": -1.75, "mean_loss": 6.4, "mean_in_band_pct": 61.0, "mean_safe_pct": 98.0}) + "\n"
        + json.dumps({"step": 200, "eval_mode": "screen", "dev_score": -1.25, "mean_loss": 4.2, "mean_in_band_pct": 74.5, "mean_safe_pct": 99.5}) + "\n",
        encoding="utf-8",
    )
    (rd / "eval_full_720_step200.json").write_text(
        json.dumps({
            "step": 200,
            "dev_eval": {"eval_mode": "full_720", "dev_score": -1.35, "mean_loss": 4.6, "mean_in_band_pct": 72.0, "mean_safe_pct": 99.0},
            "report": {"dummy": True},
        }),
        encoding="utf-8",
    )

    script = ts._colab_probe_script(runs_roots=[str(runs_root)])
    proc = subprocess.run([sys.executable, "-"], input=script, text=True, capture_output=True, check=True)

    # Simulate Colab CLI version update banner prepended to stdout
    wrapped_stdout = (
        "\n[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "[colab] Run 'colab update' to update.\n\n"
        + proc.stdout
    )
    payload = ts.parse_colab_probe_output(wrapped_stdout)
    assert len(payload["jobs"]) == 1
    rec = payload["jobs"][0]
    assert rec["job"] == "m5_arm2_small_glr_lg_s5001"
    assert len(rec["train_curve"]) == 120
    assert rec["train_curve"][0]["step"] == 1
    assert rec["train_curve"][-1]["step"] == 200
    assert [(e["step"], e["mode"]) for e in rec["eval_curve"]] == [(100, "screen"), (200, "screen"), (200, "full_720")]

    # Simulate active G4 Blackwell telemetry (and verify _colab_run_status output)
    rec_running = dict(rec, running=True, proc_started=now - 4000)
    gpu_g4 = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "util_pct": 94.0,
        "mem_used_mb": 49152.0,
        "mem_total_mb": 97887.0,
        "power_w": 395.5,
        "temp_c": 63.0,
    }
    item = ts._colab_run_status("aio-m45-60m-full34-g4-main", rec_running, gpu_g4, keep_h=24.0, now=now, hw_hint="G4")
    assert item is not None
    assert item["state"] == "running"
    assert item["trainer"] == "m5"
    assert item["rows"] == 200 and item["total"] == 1200
    assert item["t_row"] == 20.0 and item["eta"] is not None
    assert item["label"] == "AIO M.5.8M · seed 5001"
    assert item["label_zh"] == "AIO M.5.8M · 种子 5001"
    assert item["hardware"]["host_tier"] == "flagship_g4"
    assert item["hardware"]["vram_used_gb"] == 48.0
    assert item["hardware"]["vram_total_gb"] == 95.6
    assert item["hardware"]["gpu_util_pct"] == 94.0
    assert item["curves"]["hardware"] == item["hardware"]
    assert len(item["curves"]["train"]) == 120
    assert len(item["curves"]["eval"]) == 3
    assert item["dev_score"] == -1.25
    assert site_i18n.missing_zh(item, "train-status.json") == []
    json.dumps(item, allow_nan=False)

    # Graceful handling of [N/A] GPU fields (strict RFC-8259 JSON, no crash)
    hw_na = ts._normalize_hardware(
        {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", "util_pct": "[N/A]", "power_w": "[Not Supported]", "mem_total_mb": "97887"},
        running=True,
        session="g4-sess",
    )
    assert hw_na["host_tier"] == "flagship_g4"
    assert hw_na["gpu_util_pct"] is None and hw_na["power_w"] is None and hw_na["vram_total_gb"] == 95.6
    json.dumps(hw_na, allow_nan=False)


def test_collect_colab_sessions_auto_stale_fallback_and_payload_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    cache_path = tmp_path / "cache.json"
    now = 1_797_940_000.0

    # Verify discover_colab_sessions parses CLI output with banner and prioritizes G4
    sample_sessions_out = (
        "\n[colab] A new version of Colab CLI is available: 0.8.1\n\n"
        "[other-l4-sess] gpu-l4-abc | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        "[aio-m45-60m-full34-g4-main] gpu-g4-xyz | Hardware: G4 | Shape: Standard | Variant: GPU\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=sample_sessions_out, stderr=""),
    )
    discovered = ts.discover_colab_sessions()
    assert [s["name"] for s in discovered] == ["aio-m45-60m-full34-g4-main", "other-l4-sess"]
    assert discovered[0]["hardware"] == "G4"

    # Build one active G4 run + one active worker run via mocked pollers
    g4_run = {
        "name": "m5_arm2_small_glr_lg_s5001",
        "job": "colab:aio-m45-60m-full34-g4-main:m5_arm2_small_glr_lg_s5001",
        "host": "colab:aio-m45-60m-full34-g4-main",
        "session": "aio-m45-60m-full34-g4-main",
        "state": "running",
        "rows": 80,
        "total": 1200,
        "started": int(now - 1600),
        "trainer": "m5",
        "label": "AIO M.5 Small (7.8M) · gated_linear + learned_gated · seed 5001",
        "label_zh": "AIO M.5 Small（7.8M）· gated_linear + learned_gated · 种子 5001",
        "hardware": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", "gpu_util_pct": 91.0, "vram_used_gb": 42.0, "vram_total_gb": 95.6, "power_w": 360.0, "temp_c": 60.0, "host_tier": "flagship_g4"},
        "curves": {
            "train": [{"step": i, "op_cost": 150.0, "op_ema": 150.0, "loss_total": 30.0, "trip_rate": 0.0, "aux_sign_acc": 0.72, "kl_ema": 0.02, "grad_norm": 1.1, "step_s": 20.0} for i in range(1, 81)],
            "eval": [],
            "hardware": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", "gpu_util_pct": 91.0, "vram_used_gb": 42.0, "vram_total_gb": 95.6, "power_w": 360.0, "temp_c": 60.0, "host_tier": "flagship_g4"},
        },
    }
    worker_run = {
        "name": "m5_worker_small_s5002",
        "job": "guomao:m5_worker_small_s5002",
        "host": "guomao",
        "state": "running",
        "rows": 50,
        "total": 1200,
        "started": int(now - 900),
        "trainer": "m5",
        "hardware": {"gpu_name": "NVIDIA GeForce RTX 5090", "gpu_util_pct": 88.0, "vram_used_gb": 19.0, "vram_total_gb": 32.0, "power_w": 410.0, "temp_c": 67.0, "host_tier": "worker"},
        "curves": {
            "train": [{"step": i, "op_cost": 160.0, "op_ema": 160.0, "loss_total": 35.0, "trip_rate": 0.02, "aux_sign_acc": 0.65, "kl_ema": 0.03, "grad_norm": 1.3, "step_s": 25.0} for i in range(1, 51)],
            "eval": [],
            "hardware": {"gpu_name": "NVIDIA GeForce RTX 5090", "gpu_util_pct": 88.0, "vram_used_gb": 19.0, "vram_total_gb": 32.0, "power_w": 410.0, "temp_c": 67.0, "host_tier": "worker"},
        },
    }

    res_ok = ts.collect(
        now=now,
        workers="guomao",
        colab_sessions="auto",
        cache_path=cache_path,
        poll_fn=lambda host, **kw: [worker_run],
        colab_discover_fn=lambda **kw: [{"name": "aio-m45-60m-full34-g4-main", "hardware": "G4"}],
        colab_poll_fn=lambda sess, **kw: [g4_run],
    )
    assert res_ok["colab_sessions"]["aio-m45-60m-full34-g4-main"]["ok"] is True
    assert res_ok["colab_sessions"]["aio-m45-60m-full34-g4-main"]["stale"] is False
    # Flagship G4 run is sorted BEFORE worker run even though worker started later!
    assert [r["name"] for r in res_ok["runs"]] == ["m5_arm2_small_glr_lg_s5001", "m5_worker_small_s5002"]

    # Next poll: Colab times out -> graceful stale fallback, never crashes!
    def _boom(sess, **kw):
        raise subprocess.TimeoutExpired(cmd=["colab", "exec"], timeout=20)

    res_stale = ts.collect(
        now=now + 120,
        workers="guomao",
        colab_sessions="aio-m45-60m-full34-g4-main",
        cache_path=cache_path,
        poll_fn=lambda host, **kw: [worker_run],
        colab_poll_fn=_boom,
    )
    cm = res_stale["colab_sessions"]["aio-m45-60m-full34-g4-main"]
    assert cm["ok"] is False and cm["stale"] is True and cm["error"] == "TimeoutExpired" and cm["runs"] == 1
    stale_g4 = next(r for r in res_stale["runs"] if r["name"] == "m5_arm2_small_glr_lg_s5001")
    assert stale_g4["stale"] is True
    assert stale_g4["state"] == "quiet"
    assert len(stale_g4["curves"]["train"]) == 80

    # Payload budget enforcement: 12 concurrent 120-point runs must compact strictly < 150 KB
    big_runs = []
    for k in range(12):
        big_runs.append({
            "name": f"m5_run_{k}",
            "job": f"worker:m5_run_{k}",
            "state": "running" if k < 2 else "done",
            "rows": 1200,
            "curves": {
                "train": [
                    {
                        "step": i * 10,
                        "op_cost": 123.456,
                        "op_ema": 120.123,
                        "loss_total": 45.678,
                        "trip_rate": 0.0123,
                        "aux_sign_acc": 0.8765,
                        "kl_ema": 0.0145,
                        "grad_norm": 1.234,
                        "step_s": 19.45,
                    }
                    for i in range(1, 121)
                ],
                "eval": [],
            },
        })
    budgeted = ts._enforce_payload_budget({"updated": int(now), "source": "fleet", "runs": big_runs})
    encoded = json.dumps(budgeted, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    assert len(encoded) < 150_000
    for r in budgeted["runs"]:
        pts = r["curves"]["train"]
        assert pts[0]["step"] == 10 and pts[-1]["step"] == 1200


def test_worker_probes_support_standalone_m5_and_compile_cleanly(tmp_path):
    now = 1_797_950_000.0
    rd = tmp_path / "m5_worker_small_glr_s5002"
    rd.mkdir()
    mp = rd / "metrics.jsonl"
    mp.write_text(
        json.dumps({"step": 1, "iter": 1, "mean_raw_op": 180.0, "loss_total": 55.0, "trip_rate": 0.0, "aux_sign_acc": 0.48, "kl_ema": 0.1, "grad_norm": 8.0, "step_s": 24.0, "elapsed_s": 24.0}) + "\n"
        + json.dumps({"step": 2, "iter": 2, "mean_raw_op": 170.0, "loss_total": 50.0, "trip_rate": 0.0, "aux_sign_acc": 0.54, "kl_ema": 0.08, "grad_norm": 6.0, "step_s": 22.0, "elapsed_s": 46.0}) + "\n",
        encoding="utf-8",
    )
    os.utime(mp, (now - 30, now - 30))

    # Linux/WSL worker probe discovers M.5 run even without run.sh and produces curves
    probe = ts._worker_probe_script(runs_roots=[str(tmp_path)])
    res = subprocess.run(["bash", "-s"], input=probe, text=True, capture_output=True, check=True)
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert "scripts.train_m5" in payload["train_modules"]
    by_name = {j["job"]: j for j in payload["jobs"]}
    assert "m5_worker_small_glr_s5002" in by_name
    rec = dict(by_name["m5_worker_small_glr_s5002"], running=True, proc_started=now - 60)
    item = ts._worker_run_status("guomao", rec, keep_h=24.0, now=now)
    assert item is not None
    assert item["trainer"] == "m5"
    assert item["rows"] == 2
    assert len(item["curves"]["train"]) == 2
    assert item["label"].startswith("AIO M.5 Small (7.8M)")
    assert site_i18n.missing_zh(item, "train-status.json") == []

    # Windows probe compiles cleanly with zero syntax/escape errors
    compile(ts._windows_probe_py([r"D:\aiogym2-runs"]), "windows_probe.py", "exec")


def test_research_site_live_curves_bilingual_and_dist_integrity():
    repo_root = Path(__file__).resolve().parents[1]
    site_dir = repo_root / "monitoring" / "research-site"
    src_dir = site_dir / "src"

    # Zero empty Chinese strings in tr(en, zh) across the entire research site
    assert site_i18n.missing_tr(src_dir) == []

    curves_src = (src_dir / "sections" / "TrainCurves.tsx").read_text(encoding="utf-8")
    bars_src = (src_dir / "sections" / "TrainBars.tsx").read_text(encoding="utf-8")
    # Neutral development-validation distinction from frozen 11-track bench v2
    assert "frozen 11-track AIOGym Bench v2" in curves_src
    assert "冻结 11 赛道 AIOGym Bench v2" in curves_src
    # Supports both screen and full_720 scopes with default full_720, synchronous baselines, & honest empty state
    assert "full_720" in curves_src and "Awaiting first validation checkpoint" in curves_src
    assert 'React.useState<EvalExamScope>("full_720")' in curves_src
    assert "720-step Full DEV" in curves_src and "720 拍完整卷" in curves_src
    assert "384-step Screen" in curves_src and "384 拍快评" in curves_src
    assert "selectExamEvalPoints" in curves_src and "buildExamRefLines" in curves_src
    # Never mix 720-step and 384-step reference lines via cross-exam fallback
    assert "omniplan_dev_full720 ?? benchRefs?.omniplan_dev_screen384" not in curves_src
    assert "static_mpc_dev_full720 ?? benchRefs?.static_mpc_dev_screen384" not in curves_src
    assert "omniplan_dev_screen384 ?? benchRefs?.omniplan_dev_full720" not in curves_src
    assert "static_mpc_dev_screen384 ?? benchRefs?.static_mpc_dev_full720" not in curves_src
    # Preserve negative scores meaning in plain bilingual prose
    assert "negative = below Hold" in curves_src and "负分表示弱于不动基准" in curves_src
    # Standard unified 0-100 score + Safety % only (never plot opaque -3.xx dev_score, mean_loss, or in-band % clutter)
    assert "dev_score_screen" not in curves_src and "DEV score" not in curves_src
    assert "in_band_screen" not in curves_src and "In-band" not in curves_src
    assert "benchScoreOf" in curves_src and "benchRefs" in curves_src and "mean_safe_pct" in curves_src and "mean_loss" not in curves_src
    # Zero hardcoded run names or internal issue/PR tags in UI prose
    assert "m5_arm2_small_glr_lg" not in curves_src
    assert "m5_arm2_small_glr_lg" not in bars_src
    assert "#602" not in curves_src and "#603" not in curves_src
    assert "TrainCurves" in bars_src

    # Regression guard against React Error #310 in MiniLineChart:
    # ResizeObserver effect depends on [hasPts], and zero React hooks occur after the early return.
    mini_start = curves_src.index("function MiniLineChart(")
    mini_end = curves_src.index("function TogglePills", mini_start)
    mini_src = curves_src[mini_start:mini_end]
    assert "if (!hasPts) return null" in mini_src
    assert "}, [hasPts])" in mini_src
    after_early_return = mini_src.split("if (!hasPts) return null", 1)[1]
    assert not re.search(r"\b(?:React\.)?use[A-Z]\w*\s*\(", after_early_return), (
        "React hook called after early return in MiniLineChart (would trigger React Error #310)"
    )

    main_src = (src_dir / "main.tsx").read_text(encoding="utf-8")
    assert "class ErrorBoundary" in main_src and "<ErrorBoundary>" in main_src

    # Built dist/index.html exists and references existing built bundle files
    dist_dir = site_dir / "dist"
    index_html = (dist_dir / "index.html").read_text(encoding="utf-8")
    for asset_ref in re.findall(r'(?:src|href)="\./(assets/[^"]+)"', index_html):
        assert (dist_dir / asset_ref).is_file(), f"Missing built asset: {asset_ref}"


def test_sanitize_json_and_all_probes_handle_nan_inf_strict_json(tmp_path):
    """All remote probes (worker/WSL2, --worker-probe, Windows, Colab) sanitize NaN/Inf before allow_nan=False."""
    now = 1_797_960_000.0

    # 1. Direct _sanitize_json recursive test (preserves bools, ints, finite floats, strings, None)
    dirty = {
        "ok_int": 7,
        "ok_bool": True,
        "ok_float": 1.25,
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "nested": [{"x": float("nan"), "y": (float("inf"), 3.5, False, None, "abc")}],
    }
    cleaned = ts._sanitize_json(dirty)
    assert cleaned["ok_int"] == 7 and cleaned["ok_bool"] is True and cleaned["ok_float"] == 1.25
    assert cleaned["nan"] is None and cleaned["pos_inf"] is None and cleaned["neg_inf"] is None
    assert cleaned["nested"] == [{"x": None, "y": [None, 3.5, False, None, "abc"]}]
    raw_clean = json.dumps(cleaned, allow_nan=False)
    assert "NaN" not in raw_clean and "Infinity" not in raw_clean

    # 2. Populate a runs root containing BOTH an old run with NaN/Inf fields (like guomao's historical runs)
    #    and a fresh M.5 run with nested m5_cfg/train_cfg config.json + NaN in metrics/eval_history/best_eval
    old_dir = tmp_path / "dense-apc-v31-27m"
    old_dir.mkdir()
    (old_dir / "run.sh").write_text("python -m aio.dense_train --hours 48\n", encoding="utf-8")
    (old_dir / "metrics.jsonl").write_text(
        '{"iter": 1, "unpub_sgn": NaN, "blind_sgn": Infinity, "logk_mae": -Infinity, "elapsed_min": 1.5}\n',
        encoding="utf-8",
    )

    m5_dir = tmp_path / "AIO-M.5.25M.Medium-glr-lg-v2-s5001"
    m5_dir.mkdir()
    (m5_dir / "config.json").write_text(
        '{"model_name": "AIO M.5.25M.PureNeural", "bad_float": NaN, '
        '"m5_cfg": {"size": "medium", "temporal_mode": "gated_linear", "pair_mem_mode": "learned_gated"}, '
        '"train_cfg": {"iters": 1200, "seed": 5001, "lr_inf": Infinity}}',
        encoding="utf-8",
    )
    (m5_dir / "metrics.jsonl").write_text(
        '{"step": 1, "iter": 1, "mean_raw_op": 190.5, "loss_total": 0.45, "aux_loss": NaN, "kl_ema": 0.01, "grad_norm": Infinity, "step_s": 50.0, "elapsed_s": 50.0}\n'
        '{"step": 2, "iter": 2, "mean_raw_op": 175.0, "loss_total": 0.41, "aux_sign_acc": 0.52, "kl_ema": 0.012, "grad_norm": 0.8, "step_s": 48.0, "elapsed_s": 98.0}\n',
        encoding="utf-8",
    )
    (m5_dir / "eval_history.jsonl").write_text(
        '{"step": 2, "eval_mode": "screen", "dev_score": -1.5, "mean_loss": 6.2, "weird_inf": -Infinity}\n',
        encoding="utf-8",
    )
    (m5_dir / "best_eval.json").write_text(
        '{"step": 2, "dev_eval": {"eval_mode": "screen", "dev_score": -1.5, "extra_nan": NaN}}',
        encoding="utf-8",
    )
    (m5_dir / "heartbeat.json").write_text(
        '{"gpu": {"gpu_name": "NVIDIA GeForce RTX 5090 Laptop GPU", "temp_c": NaN, "power_w": 172.5, "util_pct": 99.0, "mem_used_mb": 9500.0, "mem_total_mb": 24463.0}}',
        encoding="utf-8",
    )
    os.utime(m5_dir / "metrics.jsonl", (now - 10, now - 10))

    # (a) Linux/WSL2 worker probe (also executed by `--worker-probe`)
    w_script = ts._worker_probe_script(runs_roots=[str(tmp_path)])
    w_res = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_line = w_res.stdout.strip().splitlines()[-1]
    assert "NaN" not in w_line and "Infinity" not in w_line
    w_payload = json.loads(w_line)
    w_by = {j["job"]: j for j in w_payload["jobs"]}
    assert "dense-apc-v31-27m" in w_by and "AIO-M.5.25M.Medium-glr-lg-v2-s5001" in w_by
    assert w_by["dense-apc-v31-27m"]["metrics"][0]["unpub_sgn"] is None
    assert w_by["dense-apc-v31-27m"]["metrics"][0]["blind_sgn"] is None
    assert w_by["dense-apc-v31-27m"]["metrics"][0]["logk_mae"] is None
    rec_m5 = dict(w_by["AIO-M.5.25M.Medium-glr-lg-v2-s5001"], running=True, proc_started=now - 120)
    item = ts._worker_run_status("guomao", rec_m5, keep_h=24.0, now=now)
    assert item is not None
    assert item["state"] == "running"
    assert item["rows"] == 2 and item["total"] == 1200
    assert item["label"] == "AIO M.5.25M · seed 5001"
    assert item["label_zh"] == "AIO M.5.25M · 种子 5001"
    assert item["hardware"]["host_tier"] == "worker"
    assert item["hardware"]["vram_total_gb"] == 23.9
    assert len(item["curves"]["train"]) == 2
    assert len(item["curves"]["eval"]) == 1
    json.dumps(item, allow_nan=False)

    # (b) Windows probe executed directly via Python stdin (same transport as WORKER_WINDOWS hosts)
    win_script = ts._windows_probe_py([str(tmp_path)])
    win_res = subprocess.run([sys.executable, "-"], input=win_script, text=True, capture_output=True, check=True)
    win_line = win_res.stdout.strip().splitlines()[-1]
    assert "NaN" not in win_line and "Infinity" not in win_line
    win_payload = json.loads(win_line)
    win_by = {j["job"]: j for j in win_payload["jobs"]}
    assert "AIO-M.5.25M.Medium-glr-lg-v2-s5001" in win_by
    assert win_by["AIO-M.5.25M.Medium-glr-lg-v2-s5001"]["metrics"][0]["aux_loss"] is None
    assert win_by["AIO-M.5.25M.Medium-glr-lg-v2-s5001"]["config"]["bad_float"] is None

    # (c) Colab probe executed via Python stdin with NaN/Inf files
    c_script = ts._colab_probe_script(runs_roots=[str(tmp_path)])
    c_res = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    assert "NaN" not in c_res.stdout and "Infinity" not in c_res.stdout
    c_payload = ts.parse_colab_probe_output(c_res.stdout)
    c_by = {j["job"]: j for j in c_payload["jobs"]}
    assert "AIO-M.5.25M.Medium-glr-lg-v2-s5001" in c_by
    assert c_by["AIO-M.5.25M.Medium-glr-lg-v2-s5001"]["metrics"][0]["aux_loss"] is None


def test_windows_worker_probe_uses_stdin_with_tiny_cmdline(monkeypatch):
    """poll_worker for a WORKER_WINDOWS host sends _windows_probe_py over stdin via '<win_py> -' (< 512 chars)."""
    now = 1_797_960_000.0
    captured = []
    monkeypatch.setitem(
        ts.WORKER_WINDOWS,
        "winbox",
        (r"D:\codebase\AIOGym2\.venv\Scripts\python.exe", (r"D:\aiogym2-runs",)),
    )

    fake_payload = {
        "now": now,
        "train_modules": list(ts.TRAIN_MODULES),
        "gpu": {
            "gpu_name": "NVIDIA GeForce RTX 4090 Laptop GPU",
            "temp_c": 52.0,
            "power_w": 125.0,
            "util_pct": 92.0,
            "mem_used_mb": 9900.0,
            "mem_total_mb": 16376.0,
        },
        "jobs": [
            {
                "job": "AIO-M.5.8M.Arm1-gru-fixed-v2-s5001",
                "spec": {"cmd": [], "started": now - 400},
                "standalone": True,
                "running": True,
                "proc_started": now - 400,
                "exit": None,
                "heartbeat": {
                    "gpu": {
                        "gpu_name": "NVIDIA GeForce RTX 4090 Laptop GPU",
                        "temp_c": 52.0,
                        "power_w": 125.0,
                        "util_pct": 92.0,
                        "mem_used_mb": 9900.0,
                        "mem_total_mb": 16376.0,
                    }
                },
                "gpu_info": {
                    "gpu_name": "NVIDIA GeForce RTX 4090 Laptop GPU",
                    "temp_c": 52.0,
                    "power_w": 125.0,
                    "util_pct": 92.0,
                    "mem_used_mb": 9900.0,
                    "mem_total_mb": 16376.0,
                },
                "config": {
                    "model_name": "AIO M.5.8M.PureNeural",
                    "m5_cfg": {"size": "small", "temporal_mode": "gru_ms", "pair_mem_mode": "fixed_stats"},
                    "train_cfg": {"iters": 1200, "seed": 5001},
                },
                "ledger": None,
                "metrics": [
                    {"step": 3, "iter": 3, "mean_raw_op": 183.2, "loss_total": 0.44, "step_s": 98.8, "elapsed_s": 306.4},
                    {"step": 4, "iter": 4, "mean_raw_op": 136.3, "loss_total": 0.40, "step_s": 75.2, "elapsed_s": 381.5},
                ],
                "metrics_mtime": now - 15,
                "train_curve": [
                    {"step": 3, "op_cost": 183.2, "op_ema": 183.2, "loss_total": 0.44, "trip_rate": 0.0, "aux_sign_acc": 0.45, "kl_ema": 0.0002, "grad_norm": 0.63, "step_s": 98.8},
                    {"step": 4, "op_cost": 136.3, "op_ema": 178.5, "loss_total": 0.40, "trip_rate": 0.0, "aux_sign_acc": 0.39, "kl_ema": 0.0006, "grad_norm": 0.60, "step_s": 75.2},
                ],
                "eval_curve": [],
                "eval_rows": [],
                "best_eval": None,
            }
        ],
    }

    def fake_run(cmd, **kwargs):
        captured.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(fake_payload, allow_nan=False) + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runs = ts.poll_worker("winbox", keep_h=24.0, now=now)
    assert len(captured) == 1
    cmd, kwargs = captured[0]

    # Command line stays tiny (< 512 chars), avoiding Windows cmd.exe 8191-char limit
    remote_cmd = cmd[-1]
    full_cmdline = " ".join(cmd)
    assert remote_cmd == r"D:\codebase\AIOGym2\.venv\Scripts\python.exe -"
    assert len(remote_cmd) < 128
    assert len(full_cmdline) < 512
    assert "base64" not in full_cmdline

    # Probe script is sent cleanly over stdin and compiles without syntax errors
    stdin_script = kwargs.get("input")
    assert isinstance(stdin_script, str) and len(stdin_script) > 1000
    assert "_sanitize_json" in stdin_script
    assert "stdin" not in kwargs
    compile(stdin_script, "windows_probe_stdin.py", "exec")

    # Parsed M.5 run and RTX 4090 hardware telemetry are intact
    assert len(runs) == 1
    r = runs[0]
    assert r["name"] == "AIO-M.5.8M.Arm1-gru-fixed-v2-s5001"
    assert r["state"] == "running"
    assert r["rows"] == 4 and r["total"] == 1200
    assert r["label"] == "AIO M.5.8M · seed 5001"
    assert r["hardware"]["gpu_name"] == "NVIDIA GeForce RTX 4090 Laptop GPU"
    assert r["hardware"]["host_tier"] == "worker"
    assert r["hardware"]["gpu_util_pct"] == 92.0
    assert r["hardware"]["vram_total_gb"] == 16.0
    assert len(r["curves"]["train"]) == 2
    json.dumps(runs, allow_nan=False)


def test_poll_worker_baolong_uses_wsl_ubuntu_probe(monkeypatch):
    """baolong uses WSL2 Ubuntu probe (/root/AIOGym2 + /mnt/d/aiogym2-runs) rather than WORKER_WINDOWS."""
    assert ts.WORKER_WSL["baolong"] == ("Ubuntu", "root")
    assert "baolong" not in ts.WORKER_WINDOWS

    now = 1_798_200_000.0
    gpu_4090 = {
        "gpu_name": "NVIDIA GeForce RTX 4090 Laptop GPU",
        "temp_c": 58.0,
        "power_w": 135.0,
        "util_pct": 96.0,
        "mem_used_mb": 10240.0,
        "mem_total_mb": 16376.0,
    }
    wsl_payload = {
        "now": now,
        "train_modules": list(ts.TRAIN_MODULES),
        "gpu": gpu_4090,
        "jobs": [
            {
                "job": "AIO-M.5.6M.V51-Small-s5001",
                "spec": {"cmd": ["python3", "scripts/train_m5_v5.py", "--v5-flagship"], "started": now - 600},
                "standalone": True,
                "running": True,
                "proc_started": now - 600,
                "exit": None,
                "heartbeat": {"gpu": gpu_4090},
                "gpu_info": gpu_4090,
                "config": {
                    "trainer": "m5_v5_stage1_dagger",
                    "model_name": "AIO M.5.6M.PureNeural",
                    "m5_cfg": {"size": "small"},
                    "train_cfg": {"stage1a_iters": 80, "stage1b_iters": 80, "seed": 5001},
                },
                "ledger": None,
                "metrics": [
                    {"step": 10, "step_s": 14.0, "elapsed_s": 140.0, "loss_total": 0.41},
                    {"step": 11, "step_s": 13.8, "elapsed_s": 153.8, "loss_total": 0.39},
                ],
                "metrics_mtime": now - 10,
                "train_curve": [
                    {"step": 10, "loss_total": 0.41, "step_s": 14.0},
                    {"step": 11, "loss_total": 0.39, "step_s": 13.8},
                ],
                "eval_curve": [],
                "eval_rows": [],
                "best_eval": None,
            },
            {
                "job": "AIO-M.5.21M.V51-Medium-s5001",
                "spec": {"cmd": ["python3", "scripts/train_m5_v5.py", "--v5-flagship"], "started": now - 900},
                "standalone": True,
                "running": True,
                "proc_started": now - 900,
                "exit": None,
                "heartbeat": {"gpu": gpu_4090},
                "gpu_info": gpu_4090,
                "config": {
                    "trainer": "m5_v5_stage1_dagger",
                    "model_name": "AIO M.5.21M.PureNeural",
                    "m5_cfg": {"size": "medium"},
                    "train_cfg": {"stage1a_iters": 80, "stage1b_iters": 80, "seed": 5001},
                },
                "ledger": None,
                "metrics": [{"step": 5, "step_s": 25.0, "elapsed_s": 125.0, "loss_total": 0.50}],
                "metrics_mtime": now - 12,
                "train_curve": [{"step": 5, "loss_total": 0.50, "step_s": 25.0}],
                "eval_curve": [],
                "eval_rows": [],
                "best_eval": None,
            },
        ],
    }

    # 1. Fast path: zero-stdin MTU-safe WSL2 Ubuntu --worker-probe
    fast_calls = []

    def fake_fast(cmd, **kwargs):
        fast_calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps(wsl_payload, allow_nan=False) + "\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_fast)
    runs = ts.poll_worker("baolong", keep_h=24.0, now=now)
    assert len(fast_calls) == 1
    cmd0, kw0 = fast_calls[0]
    assert "baolong" in cmd0
    assert cmd0[-1] == "wsl -d Ubuntu -u root -- PYTHONPATH=/root/AIOGym2 python3 -m monitoring.train_status --worker-probe"
    assert kw0.get("stdin") == subprocess.DEVNULL
    assert kw0.get("encoding") == "utf-8" and kw0.get("errors") == "replace"
    assert len(runs) == 2
    by_name = {r["name"]: r for r in runs}
    assert by_name["AIO-M.5.6M.V51-Small-s5001"]["label"] == "AIO M.5.6M · seed 5001"
    assert by_name["AIO-M.5.6M.V51-Small-s5001"]["label_zh"] == "AIO M.5.6M · 种子 5001"
    assert by_name["AIO-M.5.21M.V51-Medium-s5001"]["label"] == "AIO M.5.21M · seed 5001"
    assert by_name["AIO-M.5.21M.V51-Medium-s5001"]["label_zh"] == "AIO M.5.21M · 种子 5001"
    assert by_name["AIO-M.5.6M.V51-Small-s5001"]["hardware"]["gpu_name"] == "NVIDIA GeForce RTX 4090 Laptop GPU"
    json.dumps(runs, allow_nan=False)

    # 2. Fallback path when remote --worker-probe fails: uses WSL2 Ubuntu `bash -s` with `/mnt/d/aiogym2-runs`
    fb_calls = []

    def fake_fallback(cmd, **kwargs):
        fb_calls.append((cmd, kwargs))
        if len(fb_calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="probe error")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps(wsl_payload, allow_nan=False) + "\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_fallback)
    runs_fb = ts.poll_worker("baolong", keep_h=24.0, now=now)
    assert len(fb_calls) == 2
    assert fb_calls[0][0][-1] == "wsl -d Ubuntu -u root -- PYTHONPATH=/root/AIOGym2 python3 -m monitoring.train_status --worker-probe"
    assert fb_calls[1][0][-1] == "wsl -d Ubuntu -u root -- bash -s"
    assert "/mnt/d/aiogym2-runs" in (fb_calls[1][1].get("input") or "")
    assert "/root/aio-runs" in (fb_calls[1][1].get("input") or "")
    assert len(runs_fb) == 2


def test_guomao_stale_worker_probe_fallback_sanitizes_and_preserves_g4_priority(tmp_path, monkeypatch):
    """When guomao's remote --worker-probe fails with NaN or stale train_modules, fallback succeeds and G4 stays first."""
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    now = 1_797_960_000.0
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            # Simulate stale /root/AIOGym2 crashing with NaN error on --worker-probe
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="ValueError: Out of range float values are not JSON compliant: nan"
            )
        # Fallback bash -s receives sanitized _worker_probe_script()
        assert "bash -s" in cmd[-1]
        assert "_sanitize_json" in (kwargs.get("input") or "")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "now": now,
                "train_modules": list(ts.TRAIN_MODULES),
                "gpu": {"gpu_name": "NVIDIA GeForce RTX 5090 Laptop GPU", "util_pct": 99.0, "mem_used_mb": 9501.0, "mem_total_mb": 24463.0, "power_w": 172.8, "temp_c": 74.3},
                "jobs": [{
                    "job": "AIO-M.5.25M.Medium-glr-lg-v2-s5001",
                    "spec": {"cmd": ["python", "scripts/train_m5.py", "--iters", "1200"], "started": now - 300},
                    "running": True,
                    "proc_started": now - 300,
                    "exit": None,
                    "heartbeat": {"gpu": {"gpu_name": "NVIDIA GeForce RTX 5090 Laptop GPU", "util_pct": 99.0, "mem_used_mb": 9501.0, "mem_total_mb": 24463.0, "power_w": 172.8, "temp_c": 74.3}},
                    "gpu_info": {"gpu_name": "NVIDIA GeForce RTX 5090 Laptop GPU", "util_pct": 99.0, "mem_used_mb": 9501.0, "mem_total_mb": 24463.0, "power_w": 172.8, "temp_c": 74.3},
                    "config": {"model_name": "AIO M.5.25M.PureNeural", "m5_cfg": {"size": "medium", "temporal_mode": "gated_linear", "pair_mem_mode": "learned_gated"}, "train_cfg": {"iters": 1200, "seed": 5001}},
                    "metrics": [{"step": 8, "iter": 8, "mean_raw_op": 146.0, "loss_total": 0.42, "step_s": 62.2, "elapsed_s": 490.0}],
                    "metrics_mtime": now - 10,
                    "train_curve": [{"step": 8, "op_cost": 146.0, "op_ema": 146.0, "loss_total": 0.42, "trip_rate": 0.0, "aux_sign_acc": 0.43, "kl_ema": 0.005, "grad_norm": 0.44, "step_s": 62.2}],
                    "eval_curve": [],
                    "eval_rows": [],
                    "best_eval": None,
                }],
            }, allow_nan=False) + "\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    guomao_runs = ts.poll_worker("guomao", keep_h=24.0, now=now)
    assert len(calls) == 2
    assert len(guomao_runs) == 1
    assert guomao_runs[0]["name"] == "AIO-M.5.25M.Medium-glr-lg-v2-s5001"
    assert guomao_runs[0]["hardware"]["host_tier"] == "worker"

    # Verify Blackwell G4 flagship still sorts ahead of both guomao (RTX 5090) and baolong (RTX 4090)
    g4_run = {
        "name": "m5_arm2_small_glr_lg_v2_s5001",
        "job": "colab:g4-main:m5_arm2_small_glr_lg_v2_s5001",
        "host": "colab:g4-main",
        "session": "g4-main",
        "state": "running",
        "rows": 20,
        "total": 1200,
        "started": int(now - 600),
        "trainer": "m5",
        "hardware": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "host_tier": "flagship_g4", "gpu_util_pct": 95.0, "vram_used_gb": 35.8, "vram_total_gb": 95.6},
        "curves": {"train": [{"step": 20, "op_cost": 100.0, "op_ema": 100.0}], "eval": []},
    }
    baolong_run = {
        "name": "AIO-M.5.8M.Arm1-gru-fixed-v2-s5001",
        "job": "baolong:AIO-M.5.8M.Arm1-gru-fixed-v2-s5001",
        "host": "baolong",
        "state": "running",
        "rows": 4,
        "total": 1200,
        "started": int(now - 100),  # started MORE recently than G4
        "trainer": "m5",
        "hardware": {"gpu_name": "NVIDIA GeForce RTX 4090 Laptop GPU", "host_tier": "worker", "gpu_util_pct": 92.0, "vram_used_gb": 9.7, "vram_total_gb": 16.0},
        "curves": {"train": [{"step": 4, "op_cost": 136.3, "op_ema": 136.3}], "eval": []},
    }
    fleet = ts.collect(
        now=now,
        workers="guomao,baolong",
        colab_sessions="g4-main",
        cache_path=tmp_path / "cache.json",
        poll_fn=lambda h, **kw: guomao_runs if h == "guomao" else [baolong_run],
        colab_poll_fn=lambda s, **kw: [g4_run],
    )
    assert [r["name"] for r in fleet["runs"]] == [
        "m5_arm2_small_glr_lg_v2_s5001",
        "AIO-M.5.8M.Arm1-gru-fixed-v2-s5001",
        "AIO-M.5.25M.Medium-glr-lg-v2-s5001",
    ]
    assert fleet["runs"][0]["hardware"]["host_tier"] == "flagship_g4"
    encoded = json.dumps(fleet, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    assert len(encoded) < 150_000


def test_completed_g4_runs_retained_cleanly_across_vm_release_and_fresh_vm_boot(tmp_path, monkeypatch):
    """Completed flagship G4 runs stay non-stale after VM release and through fresh-VM boot until the next run launches."""
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    cache_path = tmp_path / "cache.json"
    now = 1_798_605_000.0

    def _done_g4(name, rows, total, row_at, bench_score):
        return {
            "name": name,
            "job": f"colab:aio-m62-g4-1:{name}",
            "host": "colab:aio-m62-g4-1",
            "session": "aio-m62-g4-1",
            "state": "done",
            "rows": rows,
            "total": total,
            "started": int(row_at),
            "row_at": int(row_at),
            "sync_time": int(row_at),
            "trainer": "m6",
            "hardware": {
                "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "vram_total_gb": 95.6,
                "host_tier": "flagship_g4",
            },
            "curves": {
                "train": [{"step": rows, "op_cost": 30.0, "op_ema": 32.0}],
                "eval": [{"step": rows, "mode": "full_720", "bench_score": bench_score, "safe_pct": 97.62}],
                "hardware": {
                    "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                    "vram_total_gb": 95.6,
                    "host_tier": "flagship_g4",
                },
            },
        }

    done_runs = [
        _done_g4("m62_flagship250m_clean_zeroknob_wcl3b_pairrec_s6207", 350, 350, now - 3000, 41.65),
        _done_g4("m62_flagship250m_clean_zeroknob_wcl3b_s6206", 500, 500, now - 23000, 47.05),
        _done_g4("m62_flagship250m_clean_zeroknob_p1cont_s6205", 500, 500, now - 53000, 36.61),
    ]

    # 1) Initial poll while aio-m62-g4-1 is still reachable populates cache with 3 completed runs.
    ts.collect(
        now=now,
        colab_sessions="auto",
        cache_path=cache_path,
        colab_discover_fn=lambda **kw: [{"name": "aio-m62-g4-1", "hardware": "G4"}],
        colab_poll_fn=lambda sess, **kw: done_runs,
    )

    # 2) aio-m62-g4-1 is cleanly released (discover returns empty, poll raises CalledProcessError):
    #    completed runs are retained with stale=False (not falsely hidden/marked delayed).
    def _released(sess, **kw):
        raise subprocess.CalledProcessError(1, ["colab", "exec", "-s", sess])

    after_release = ts.collect(
        now=now + 600,
        colab_sessions="auto",
        cache_path=cache_path,
        colab_discover_fn=lambda **kw: [],
        colab_poll_fn=_released,
    )
    assert [r["name"] for r in after_release["runs"]] == [r["name"] for r in done_runs]
    assert all(r["state"] == "done" and r.get("stale") is False for r in after_release["runs"])
    assert after_release["colab_sessions"]["aio-m62-g4-1"]["stale"] is True

    # 3) Fresh G4 VM aio-m62-g4-2 boots with 0 runs yet: completed history stays visible (no empty-chart flicker).
    fresh_vm_empty = ts.collect(
        now=now + 900,
        colab_sessions="auto",
        cache_path=cache_path,
        colab_discover_fn=lambda **kw: [{"name": "aio-m62-g4-2", "hardware": "G4"}],
        colab_poll_fn=lambda sess, **kw: [],
    )
    assert [r["name"] for r in fresh_vm_empty["runs"]] == [r["name"] for r in done_runs]
    assert all(r["state"] == "done" and r.get("stale") is False for r in fresh_vm_empty["runs"])

    # 4) Once s6208 launches on aio-m62-g4-2, the active flagship run takes over cleanly.
    live_s6208 = {
        "name": "m62_flagship250m_clean_zeroknob_dual_s6208",
        "job": "colab:aio-m62-g4-2:m62_flagship250m_clean_zeroknob_dual_s6208",
        "host": "colab:aio-m62-g4-2",
        "session": "aio-m62-g4-2",
        "state": "running",
        "rows": 1,
        "total": 400,
        "started": int(now + 1000),
        "row_at": int(now + 1000),
        "trainer": "m6",
        "hardware": {
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_util_pct": 94.0,
            "vram_used_gb": 54.0,
            "vram_total_gb": 95.6,
            "host_tier": "flagship_g4",
        },
        "curves": {"train": [{"step": 1, "op_cost": 40.0, "op_ema": 40.0}], "eval": []},
    }
    after_launch = ts.collect(
        now=now + 1060,
        colab_sessions="auto",
        cache_path=cache_path,
        colab_discover_fn=lambda **kw: [{"name": "aio-m62-g4-2", "hardware": "G4"}],
        colab_poll_fn=lambda sess, **kw: [live_s6208],
    )
    assert [r["name"] for r in after_launch["runs"]] == ["m62_flagship250m_clean_zeroknob_dual_s6208"]
    assert after_launch["runs"][0]["state"] == "running"


def test_train_curves_retains_completed_g4_runs_even_when_stale_flagged():
    """Frontend fallback retains completed flagship G4 runs even when cached with stale=true and suppresses false delay warnings."""
    repo_root = Path(__file__).resolve().parents[1]
    curves_src = (repo_root / "monitoring" / "research-site" / "src" / "sections" / "TrainCurves.tsx").read_text(encoding="utf-8")
    # Completed flagship G4 fallback must not filter out r.stale === true (released Colab VM cache)
    assert 'r.state === "done" && !r.stale' not in curves_src
    assert 'isFlagship(r) && r.state === "done"' in curves_src
    assert "return doneFlagship.slice(0, 4)" in curves_src
    # Do not warn "Live telemetry is temporarily delayed" for completed runs when train-status.json is fresh
    assert '(stale || (activeRun.stale && activeRun.state !== "done"))' in curves_src


