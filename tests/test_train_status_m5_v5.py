"""Unit tests for M.5 V5 progress (`total`), `step_timers` (`t_row` / `step_s`), ETA, and `eval_history.jsonl`."""
import json
import os
import subprocess
import sys

from monitoring import train_status as ts


def test_row_t_row_m5_v5_step_timers_and_train_curve():
    # Clean training step without eval timer
    r_train = {
        "step": 1,
        "loss_total": 0.42,
        "grad_norm": 1.2,
        "step_timers": {
            "t_env_build_s": 1.5,
            "t_teacher_omniplan_s": 8.0,
            "t_teacher_hflash_s": 2.5,
            "t_student_rollout_s": 3.0,
            "t_fork_search_s": 0.0,
            "t_student_update_s": 5.0,
        },
    }
    assert ts._row_t_row(r_train) == 20.0

    # Eval step with large `t_eval_s` spike: `t_eval_s` MUST be excluded from `t_row`
    r_eval_step = {
        "step": 25,
        "loss_total": 0.28,
        "grad_norm": 0.9,
        "step_timers": {
            "t_env_build_s": 1.25,
            "t_teacher_omniplan_s": 7.75,
            "t_student_rollout_s": 4.0,
            "t_student_update_s": 7.0,
            "t_eval_s": 145.8,
        },
    }
    assert ts._row_t_row(r_eval_step) == 20.0

    # Non-finite, negative, and bool values ignored; eval-only or zero-sum returns None
    assert ts._row_t_row({"step": 2, "step_timers": {"t_eval_s": 90.0}}) is None
    assert ts._row_t_row({"step": 3, "step_timers": {"t_env_build_s": 0.0, "t_eval_s": 50.0}}) is None
    assert ts._row_t_row({
        "step": 4,
        "step_timers": {
            "t_env_build_s": -3.0,
            "t_teacher_omniplan_s": float("nan"),
            "t_teacher_hflash_s": float("inf"),
            "t_flag": True,
            "t_student_update_s": 12.5,
            "t_eval_s": 80.0,
        },
    }) == 12.5

    # Explicit `t_row` / `step_s` / `dt_roll + dt_upd` retain precedence over `step_timers`
    assert ts._row_t_row({"step_s": 17.5, "step_timers": {"t_student_update_s": 99.0}}) == 17.5
    assert ts._row_t_row({"t_row": 15.0, "step_timers": {"t_student_update_s": 99.0}}) == 15.0
    assert ts._row_t_row({"dt_roll": 10.0, "dt_upd": 6.0, "step_timers": {"t_student_update_s": 99.0}}) == 16.0

    # `_estimate_t_row` and `_downsample_train_metrics` both use clean timer sum without eval spikes
    assert ts._estimate_t_row([r_train, r_eval_step]) == 20.0
    pts = ts._downsample_train_metrics([r_train, r_eval_step])
    assert len(pts) == 2
    assert [p["step"] for p in pts] == [1, 25]
    assert [p["step_s"] for p in pts] == [20.0, 20.0]


def test_total_rows_m5_v5_cli_and_config_precedence():
    # Unified `train_m5_v5.py`: `--v5-flagship` defaults (80+80+180+100 = 440) and explicit iters
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--v5-flagship"]) == 440
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--stage", "all", "--v5-flagship"]) == 440
    assert ts._total_rows([
        "python3", "scripts/train_m5_v5.py",
        "--stage", "all",
        "--stage1a-iters", "80",
        "--stage1b-iters", "80",
        "--stage3a-iters", "180",
        "--stage3b-iters", "100",
    ]) == 440
    assert ts._total_rows([
        "python3", "scripts/train_m5_v5.py",
        "--stage=all",
        "--stage1a-iters=40",
        "--stage1b-iters=60",
        "--stage3a-iters=120",
        "--stage3b-iters=80",
    ]) == 300
    assert ts._total_rows(["python3", "-m", "scripts.train_m5_v5", "--stage", "1", "--v5-flagship"]) == 160
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--stage", "3a", "--v5-flagship"]) == 180
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--stage", "3b", "--v5-flagship"]) == 100
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--v5-flagship", "--stop-after", "200"]) == 200
    assert ts._total_rows(["python3", "scripts/train_m5_v5.py", "--stage", "1", "--v5-flagship", "--stop-after", "500"]) == 160

    # Standalone `train_m5_v5_stage1.py` defaults (200+100 = 300) and explicit overrides
    assert ts._total_rows(["python3", "scripts/train_m5_v5_stage1.py", "--out", "runs/s1"]) == 300
    assert ts._total_rows([
        "python3", "scripts/train_m5_v5_stage1.py",
        "--stage1a-iters", "80",
        "--stage1b-iters", "80",
    ]) == 160
    assert ts._total_rows([
        "python3", "-m", "scripts.train_m5_v5_stage1",
        "--stage1a-iters", "80",
        "--stage1b-iters", "80",
        "--stop-after", "100",
    ]) == 100

    # Stage 1 `config.json` alone -> 160; overridden by unified `--stage all` / `--v5-flagship` CLI -> 440!
    s1_cfg = {
        "trainer": "m5_v5_stage1_dagger",
        "model_name": "AIO M.5.26M.PureNeural",
        "m5_cfg": {"size": "medium"},
        "train_cfg": {
            "stage1a_iters": 80,
            "stage1b_iters": 80,
            "stop_after": 160,
        },
    }
    assert ts._total_rows([], config=s1_cfg) == 160
    assert ts._total_rows(
        [
            "python3", "scripts/train_m5_v5.py",
            "--stage", "all",
            "--stage1a-iters", "80",
            "--stage1b-iters", "80",
            "--stage3a-iters", "180",
            "--stage3b-iters", "100",
        ],
        config=s1_cfg,
    ) == 440
    assert ts._total_rows(
        ["python3", "scripts/train_m5_v5.py", "--v5-flagship", "--resume"],
        config=s1_cfg,
    ) == 440

    # Config-only fallbacks: `planned_total_steps`, unified 4-stage config, and Stage 3 `step_offset`
    assert ts._total_rows([], config={"train_cfg": {"planned_total_steps": 440}}) == 440
    assert ts._total_rows([], config={"train_cfg": {"planned_total_steps": 440, "stop_after": 300}}) == 300
    assert ts._total_rows([], config={
        "stage": "all",
        "stage1a_iters": 80,
        "stage1b_iters": 80,
        "stage3a_iters": 180,
        "stage3b_iters": 100,
    }) == 440
    assert ts._total_rows([], config={
        "trainer": "m5_v5_stage3",
        "train_cfg": {"step_offset": 160, "stage3a_iters": 180, "stage3b_iters": 100},
    }) == 440


def test_m5_v5_stage1_eval_history_progress_eta_and_curves(tmp_path, monkeypatch):
    now = 1_798_100_000.0
    start_t = now - 600.0
    seen_t = now - 15.0

    stage1_cfg = {
        "trainer": "m5_v5_stage1_dagger",
        "model_name": "AIO M.5.26M.PureNeural",
        "params": 25649796,
        "m5_cfg": {"size": "medium", "temporal_mode": "gated_linear", "pair_mem_mode": "learned_gated"},
        "train_cfg": {
            "stage1a_iters": 80,
            "stage1b_iters": 80,
            "stop_after": 160,
            "seed": 5001,
        },
    }

    def _populate_v5_dir(run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(stage1_cfg), encoding="utf-8")
        metric_lines = []
        for st in range(1, 26):
            timers = {
                "t_env_build_s": 1.5,
                "t_teacher_omniplan_s": 11.0,
                "t_student_rollout_s": 2.5,
                "t_student_update_s": 5.0,
            }
            if st == 25:
                timers["t_eval_s"] = 128.4
            metric_lines.append(json.dumps({
                "step": st,
                "phase": "1a",
                "loss_total": round(1.0 / (1.0 + 0.05 * st), 4),
                "grad_norm": 1.25,
                "step_timers": timers,
                "gpu_hours_train": round(st * 20.0 / 3600.0, 4),
            }))
        mp = run_dir / "metrics.jsonl"
        mp.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
        os.utime(mp, (seen_t, seen_t))
        (run_dir / "eval_history.jsonl").write_text(
            json.dumps({
                "step": 25,
                "eval_mode": "screen",
                "bench_score": -32.29,
                "safe_pct": 100.0,
                "mean_loss": 59.6779,
                "mean_in_band_pct": 14.5,
            }) + "\n",
            encoding="utf-8",
        )

    unified_cmd = [
        "python3", "scripts/train_m5_v5.py",
        "--out", "{run}",
        "--stage", "all",
        "--stage1a-iters", "80",
        "--stage1b-iters", "80",
        "--stage3a-iters", "180",
        "--stage3b-iters", "100",
    ]

    # 1. Local `ts.collect` / `run_status`: unified `--stage all` CLI overrides Stage 1 config (440 vs 160)
    colab_root = tmp_path / "colab_runs"
    job_dir = colab_root / "m5_v5_g4_flagship_s5001"
    run_dir = job_dir / "run"
    _populate_v5_dir(run_dir)
    (job_dir / "job.json").write_text(
        json.dumps({
            "name": "m5_v5_g4_flagship_s5001",
            "gpu": "G4",
            "cmd": unified_cmd,
            "starts": [{"time": start_t, "gpu": "G4"}],
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(ts, "ROOT", colab_root)
    collected = ts.collect(now=now)
    assert len(collected["runs"]) == 1
    r = collected["runs"][0]
    assert r["trainer"] == "m5"
    assert r["state"] == "running"
    assert r["rows"] == 25
    assert r["total"] == 440
    assert r["t_row"] == 20.0
    assert r["eta"] == round(seen_t + (440 - 25) * 20.0)
    assert r["dev_eval_step"] == 25
    assert r["bench_score"] == -32.29
    assert r["bench_score_mode"] == "screen"
    assert r["safe_pct"] == 100.0
    assert "eval" not in r  # Pure-DEV screen must never masquerade as official frozen 8-track eval
    assert len(r["curves"]["train"]) == 25
    assert r["curves"]["train"][0]["step_s"] == 20.0
    assert r["curves"]["train"][-1]["step_s"] == 20.0
    assert len(r["curves"]["eval"]) == 1
    ev_pt = r["curves"]["eval"][0]
    assert ev_pt["step"] == 25
    assert ev_pt["mode"] == "screen"
    assert ev_pt["bench_score"] == -32.29
    assert ev_pt["safe_pct"] == 100.0
    assert ev_pt["mean_loss"] == 59.678
    json.dumps(collected, allow_nan=False)

    # 2. Colab probe + `_colab_run_status`: remote `_build_train_curve` and `_build_eval_curve`
    remote_root = tmp_path / "remote_runs"
    remote_dir = remote_root / "m5_v5_g4_flagship_s5001"
    _populate_v5_dir(remote_dir)
    c_script = ts._colab_probe_script(runs_roots=[str(remote_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    assert len(c_payload["jobs"]) == 1
    c_rec = dict(
        c_payload["jobs"][0],
        running=True,
        proc_started=start_t,
        spec={"cmd": unified_cmd, "started": start_t},
    )
    c_item = ts._colab_run_status("g4-main", c_rec, None, keep_h=24.0, now=now, hw_hint="G4")
    assert c_item is not None
    assert c_item["rows"] == 25
    assert c_item["total"] == 440
    assert c_item["t_row"] == 20.0
    assert c_item["eta"] == round(seen_t + (440 - 25) * 20.0)
    assert c_item["dev_eval_step"] == 25
    assert c_item["bench_score"] == -32.29
    assert c_item["bench_score_mode"] == "screen"
    assert c_item["safe_pct"] == 100.0
    assert len(c_item["curves"]["train"]) == 25
    assert c_item["curves"]["train"][-1]["step_s"] == 20.0
    assert c_item["curves"]["eval"][0]["step"] == 25
    assert c_item["curves"]["eval"][0]["mode"] == "screen"
    assert c_item["curves"]["eval"][0]["bench_score"] == -32.29
    assert c_item["curves"]["eval"][0]["safe_pct"] == 100.0
    json.dumps(c_item, allow_nan=False)

    # 3. Worker probe + `_worker_run_status` with no CLI (falls back cleanly to Stage 1 config = 160)
    w_script = ts._worker_probe_script(runs_roots=[str(remote_root)])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    w_by = {j["job"]: j for j in w_payload["jobs"]}
    w_rec = dict(w_by["m5_v5_g4_flagship_s5001"], running=True, proc_started=start_t)
    w_item = ts._worker_run_status("guomao", w_rec, keep_h=24.0, now=now)
    assert w_item is not None
    assert w_item["rows"] == 25
    assert w_item["total"] == 160
    assert w_item["t_row"] == 20.0
    assert w_item["eta"] == round(seen_t + (160 - 25) * 20.0)
    assert w_item["dev_eval_step"] == 25
    assert w_item["bench_score"] == -32.29
    assert w_item["bench_score_mode"] == "screen"
    assert w_item["safe_pct"] == 100.0
    assert w_item["curves"]["train"][-1]["step_s"] == 20.0
    json.dumps(w_item, allow_nan=False)

    # Ensure Windows probe script still compiles cleanly after remote helper update
    compile(ts._windows_probe_py([r"D:\aiogym2-runs"]), "windows_probe.py", "exec")
