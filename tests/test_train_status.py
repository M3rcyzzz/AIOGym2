"""Unit tests for monitoring.train_status DenseAPC v2 & standalone worker run discovery."""
import json
import os
import subprocess

from monitoring import train_status as ts


def test_worker_probe_discovers_standalone_dense_train_and_eval_history(tmp_path):
    now = 1_796_312_000.0
    d = tmp_path / "dense-apc-v2-gate"
    d.mkdir()
    (d / "run.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd /root/AIOGym2\n"
        "exec /root/AIOGym2/.venv/bin/python -u -m aio.dense_train \\\n"
        "  --out /mnt/d/aiogym2-runs/dense-apc-v2-gate \\\n"
        "  --eval-every 50 --hours 24.0\n",
        encoding="utf-8",
    )
    mp = d / "metrics.jsonl"
    mp.write_text(
        json.dumps({"iter": 35, "elapsed_min": 18.24, "dt_roll": 42.0, "dt_upd": 13.7}) + "\n"
        + json.dumps({"iter": 36, "elapsed_min": 19.22, "dt_roll": 51.5, "dt_upd": 7.3}) + "\n",
        encoding="utf-8",
    )
    (d / "eval_history.jsonl").write_text(
        json.dumps({
            "iter": 20,
            "main_mean": -17.57,
            "suites": {"synth-12x5": {"score": 7.01}, "mech-heldout": {"score": -56.07}},
        }) + "\n"
        + json.dumps({
            "iter": 40,
            "main_mean": 4.25,
            "suites": {"synth-12x5": {"score": 21.3}, "mech-heldout": {"score": -12.4}},
        }) + "\n",
        encoding="utf-8",
    )
    os.utime(mp, (now - 120, now - 120))

    # Also add an expired standalone run (> 24h old) to verify keep_h filtering
    old_d = tmp_path / "dense-apc-poc1"
    old_d.mkdir()
    (old_d / "run.sh").write_text("python -m aio.dense_train --hours 12\n", encoding="utf-8")
    old_mp = old_d / "metrics.jsonl"
    old_mp.write_text(json.dumps({"iter": 10, "elapsed_min": 5.0, "dt_roll": 20.0, "dt_upd": 5.0}) + "\n", encoding="utf-8")
    os.utime(old_mp, (now - 48 * 3600, now - 48 * 3600))

    probe = ts._worker_probe_script(runs_roots=[str(tmp_path)])
    res = subprocess.run(["bash", "-s"], input=probe, text=True, capture_output=True, check=True)
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    by_name = {j["job"]: j for j in payload["jobs"]}
    assert "dense-apc-v2-gate" in by_name
    assert "dense-apc-poc1" in by_name

    # Stale standalone run filtered out by keep_h=24
    assert ts._worker_run_status("baolong", by_name["dense-apc-poc1"], keep_h=24.0, now=now) is None

    # Active resumed run with old metrics_mtime stays 'running' when proc_started is fresh
    rec = dict(by_name["dense-apc-v2-gate"], running=True, metrics_mtime=now - 7200, proc_started=now - 30)
    item = ts._worker_run_status("baolong", rec, keep_h=24.0, now=now)
    assert item is not None
    assert item["state"] == "running"
    assert item["rows"] == 36
    assert item["cap_hours"] == 24.0
    assert abs(item["hours"] - 0.3203) < 1e-4
    assert abs(item["t_row"] - 57.2) < 0.2
    assert item["eval"]["pts"] == 4.25
    assert item["eval"]["best_pts"] == 4.25
    assert item["eval"]["best_iter"] == 40
    assert item["eval"]["sizes"] == {"synth-12x5": 21.3, "mech-heldout": -12.4}
    json.dumps(item, allow_nan=False)

    # Hung resumed run (both metrics_mtime and proc_started old) transitions to 'quiet'
    hung = dict(by_name["dense-apc-v2-gate"], running=True, metrics_mtime=now - 7200, proc_started=now - 4000)
    item_hung = ts._worker_run_status("baolong", hung, keep_h=24.0, now=now)
    assert item_hung["state"] == "quiet"


def test_collect_includes_dense_train_colab_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    now = 1_796_312_000.0
    jd = tmp_path / "dense-colab-1"
    (jd / "run").mkdir(parents=True)
    (jd / "job.json").write_text(
        json.dumps({
            "name": "dense-colab-1",
            "cmd": ["python", "-m", "aio.dense_train", "--out", "{run}", "--hours", "12"],
            "starts": [{"time": now - 600}],
        }),
        encoding="utf-8",
    )
    mp = jd / "run" / "metrics.jsonl"
    mp.write_text(json.dumps({"iter": 5, "elapsed_min": 6.0, "dt_roll": 30.0, "dt_upd": 10.0}) + "\n", encoding="utf-8")
    os.utime(mp, (now - 10, now - 10))

    c = ts.collect(now=now)
    assert len(c["runs"]) == 1
    r = c["runs"][0]
    assert r["name"] == "dense-colab-1"
    assert r["state"] == "running"
    assert r["rows"] == 5
    assert r["t_row"] == 40.0
    assert abs(r["hours"] - 0.1) < 1e-4
    json.dumps(c, allow_nan=False)


def test_poll_worker_uses_compact_ssh_kex_opts_and_fallback(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="unrecognized arguments")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"jobs":[]}\n', stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runs = ts.poll_worker("guomao", now=1_796_312_000.0)
    assert runs == []
    assert len(calls) == 2
    assert "--worker-probe" in calls[0][0][-1]
    assert calls[0][1].get("stdin") == subprocess.DEVNULL
    assert "KexAlgorithms=curve25519-sha256" in calls[0][0]
    assert "HostKeyAlgorithms=ssh-ed25519" in calls[0][0]
    assert "bash -s" in calls[1][0][-1]
    assert calls[0][1].get("timeout") == ts.WORKER_TIMEOUT


def test_collect_and_worker_support_m4_step_elapsed_and_quiet_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    now = 1_797_697_200.0
    jd = tmp_path / "aio-m4-20m-v42"
    (jd / "run").mkdir(parents=True)
    (jd / "job.json").write_text(
        json.dumps({
            "name": "aio-m4-20m-v42",
            "cmd": ["python3", "-u", "-m", "aio.m4.train", "--out", "{run}", "--iters", "12000"],
            "starts": [{"time": now - 600}],
        }),
        encoding="utf-8",
    )
    mp = jd / "run" / "metrics.jsonl"
    mp.write_text(
        json.dumps({"step": 100, "elapsed_s": 500.0}) + "\n"
        + json.dumps({"step": 110, "elapsed_s": 550.0}) + "\n",
        encoding="utf-8",
    )
    os.utime(mp, (now - 10, now - 10))
    c = ts.collect(now=now)
    assert len(c["runs"]) == 1
    r = c["runs"][0]
    assert r["state"] == "running"
    assert r["rows"] == 110
    assert r["total"] == 12000
    assert abs(r["t_row"] - 5.0) < 1e-6
    assert r["eta"] is not None

    rec_quiet = {
        "job": "AIO-M.4.60M.DirectRL-v42-s871",
        "spec": {"cmd": ["python", "-m", "aio.m4.train", "--iters", "12000"], "started": now - 1800},
        "running": True,
        "quiet_hours": True,
        "proc_started": now - 1800,
        "metrics": [{"step": 300, "elapsed_s": 1500.0}, {"step": 310, "elapsed_s": 1550.0}],
        "metrics_mtime": now - 60,
    }
    w = ts._worker_run_status("guomao", rec_quiet, keep_h=24.0, now=now)
    assert w is not None and w["state"] == "quiet" and w["rows"] == 310 and w["total"] == 12000


def test_issue_505_resumed_colab_attempt_confirmation_rollback_guard_and_spent_hours(tmp_path, monkeypatch):
    """#505 bullet 2: pending resumed attempt separates prior-attempt eval/rows, confirmed resumed
    attempt filters stale post-rollback eval records, and cumulative GPU hours remain accounted."""
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    now = 1_797_825_000.0
    jd = tmp_path / "aio-m4-resume"
    rd = jd / "run"
    rd.mkdir(parents=True)
    (jd / "job.json").write_text(
        json.dumps({
            "name": "aio-m4-resume",
            "cmd": ["python3", "-m", "aio.m4.train", "--out", "{run}", "--iters", "12000", "--resume"],
            "starts": [
                {"time": now - 30000, "session": "s-1", "gpu": "L4"},
                {"time": now - 600, "session": "s-2", "gpu": "L4"},
            ],
        }),
        encoding="utf-8",
    )
    # Two contiguous attempts in wall.jsonl: 7.2h from attempt 1 + 0.25h from attempt 2 = 7.45h spent.
    (rd / "wall.jsonl").write_text(
        json.dumps({"first": 1, "last": 2600, "elapsed": 25920.0}) + "\n"
        + json.dumps({"first": 2101, "last": 2150, "elapsed": 900.0}) + "\n",
        encoding="utf-8",
    )
    (rd / "metrics.jsonl").write_text(
        json.dumps({"step": 2140, "elapsed_s": 850.0}) + "\n"
        + json.dumps({"step": 2150, "elapsed_s": 900.0}) + "\n",
        encoding="utf-8",
    )
    os.utime(rd / "metrics.jsonl", (now - 10, now - 10))
    # Eval log still contains a stale post-rollback step 2400 (> current step 2150).
    (rd / "eval_history.jsonl").write_text(
        json.dumps({"iter": 1800, "pts": 61.5}) + "\n"
        + json.dumps({"iter": 2400, "pts": 79.9}) + "\n",
        encoding="utf-8",
    )
    # 1) While attempt 2 logs are still pending confirmation: active eval must NOT show unconfirmed prior eval.
    (jd / "sync_attempt.json").write_text(
        json.dumps({
            "attempt": 2,
            "session": "s-2",
            "pending_logs": ["run/eval_history.jsonl"],
            "confirmed": False,
            "last_confirmed_attempt": 1,
        }),
        encoding="utf-8",
    )
    r_pending = ts.collect(now=now)["runs"][0]
    assert r_pending["attempt"] == 2
    assert r_pending["confirmed_attempt"] == 1
    assert r_pending["sync_pending"] is True
    assert "eval" not in r_pending
    assert r_pending["prior_attempt_eval"]["iter"] == 2400
    assert abs(r_pending["gpu_hours_spent"] - 7.45) < 1e-3

    # 2) Once attempt 2 is confirmed: even if a stale step-2400 eval lingers, max_step=2150 rejects it.
    (jd / "sync_attempt.json").write_text(
        json.dumps({
            "attempt": 2,
            "session": "s-2",
            "pending_logs": [],
            "confirmed": True,
            "last_confirmed_attempt": 2,
        }),
        encoding="utf-8",
    )
    r_conf = ts.collect(now=now)["runs"][0]
    assert r_conf.get("sync_pending") is None
    assert r_conf["confirmed_attempt"] == 2
    assert r_conf["eval"]["iter"] == 1800
    assert r_conf["eval"]["best_pts"] == 61.5
    assert abs(r_conf["gpu_hours_spent"] - 7.45) < 1e-3

