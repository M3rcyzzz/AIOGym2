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


def test_issue_554_live_g4_discovery_progress_vs_sync_time_and_tracks_summary(tmp_path, monkeypatch):
    """#554 Item 2: Live G4 M.4 discovery, distinct progress_time vs sync_time, and `tracks + summary` 8-track schema."""
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    now = 1_797_875_000.0
    start_t = now - 6600.0

    # 1. `_is_train_cmd` recognizes interpreter flags (`-u`, `-O`) before `-m` and string commands, rejecting bench CLIs
    assert ts._is_train_cmd(["python3", "-u", "-m", "aio.m4.train", "--iters", "5000"]) is True
    assert ts._is_train_cmd(["python3", "-u", "-O", "-m", "aio.train", "--hours", "2"]) is True
    assert ts._is_train_cmd("python3 -u -m aio.m4.train --out {run} --iters 5000") is True
    assert ts._is_train_cmd(["python3", "-u", "-m", "aio.m4.bench_suite", "eval-hflash"]) is False

    # 2. Live synced G4 M.4 run: `progress_time` (started + elapsed_s) cleanly separated from `sync_time` (metrics mtime)
    jd = tmp_path / "aio-m461m-hflash100-g4-main"
    rd = jd / "run"
    rd.mkdir(parents=True)
    (jd / "job.json").write_text(
        json.dumps({
            "name": "aio-m461m-hflash100-g4-main",
            "gpu": "G4",
            "cmd": ["python3", "-u", "-m", "aio.m4.train", "--size", "large", "--iters", "5000", "--out", "{run}"],
            "starts": [{"time": start_t, "gpu": "G4"}],
        }),
        encoding="utf-8",
    )
    mp = rd / "metrics.jsonl"
    # Include a large dev_val payload line (>10KB) plus trailing step lines to test large-row tailing
    big_pad = "x" * 12000
    mp.write_text(
        json.dumps({"step": 800, "elapsed_s": 5000.0, "dev_score": 0.484, "dev_hflash_score": 9.858, "pad": big_pad}) + "\n"
        + json.dumps({"step": 919, "elapsed_s": 5600.0}) + "\n"
        + json.dumps({"step": 920, "elapsed_s": 5606.0}) + "\n",
        encoding="utf-8",
    )
    # Sync mtime is 900s AFTER training progress time (simulating delayed Mac sync / stalled VM detection)
    sync_mtime = start_t + 5606.0 + 900.0
    os.utime(mp, (sync_mtime, sync_mtime))

    (rd / "eval_history.jsonl").write_text(
        json.dumps({
            "step": 600, "dev_score": 2.032, "dev_hflash_score": 2.079, "dev_combined_score": 2.0555,
            "best_dev": 2.0256, "best_step": 400, "best_hflash": 2.079, "best_hflash_step": 600,
        }) + "\n"
        + json.dumps({
            "step": 800, "dev_score": 0.484, "dev_hflash_score": 9.858, "dev_combined_score": 5.171,
            "best_dev": 2.0256, "best_step": 400, "best_hflash": 2.079, "best_hflash_step": 600,
        }) + "\n",
        encoding="utf-8",
    )

    # Sidecar `hflash_eval.json` in new `tracks + summary` 8-track schema with locked manifest identity
    # and `mech-heldout` RAW_ONLY
    from aio.frozen_eval import OFFICIAL_FROZEN_EVAL_MANIFESTS, OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION

    manifest = OFFICIAL_FROZEN_EVAL_MANIFESTS[OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION]

    def _mfields(tname: str) -> dict:
        m = manifest[tname]
        return {
            "pack_sha256": m["pack_sha256"],
            "ref_sha256": m["ref_sha256"],
            "batch_sha256": m["batch_sha256"],
            "n_units": m["n_units"],
            "n_windows": m["n_windows"],
            "steps": m["steps"],
            "unpaired": m["unpaired"],
            "ref_source": "frozen_refs",
            "ref_file": m["ref_file"],
        }

    hflash_raw_only_doc = {
        "model_name": "AIO M.4.61M.DirectRL",
        "checkpoint_step": 800,
        "ref_source": "frozen_refs",
        "pack_sha256": {t: manifest[t]["pack_sha256"] for t in manifest},
        "ref_sha256": {t: manifest[t]["ref_sha256"] for t in manifest},
        "summary": {
            "complete": False,
            "complete_8_tracks": False,
            "main_mean": None,
            "main_7_mean": None,
            "unpaired_score": 50.12,
            "all_8_mean": None,
            "partial_main_mean": 69.84,
            "scored_tracks": [
                "synth-12x5", "synth-24x10", "synth-48x20",
                "shift-12x5", "fault-12x5", "mech-industrial", "unpaired-12x5",
            ],
            "raw_only_tracks": ["mech-heldout"],
            "missing_tracks": [],
            "duplicate_tracks": [],
        },
        "tracks": {
            "synth-12x5": {"status": "scored", "score": 83.46, "loss": 12.36, "safe": 100.0, **_mfields("synth-12x5")},
            "synth-24x10": {"status": "scored", "score": 60.35, "loss": 8.92, "safe": 100.0, **_mfields("synth-24x10")},
            "synth-48x20": {"status": "scored", "score": 44.19, "loss": 4.94, "safe": 100.0, **_mfields("synth-48x20")},
            "shift-12x5": {"status": "scored", "score": 77.71, "loss": 14.31, "safe": 100.0, **_mfields("shift-12x5")},
            "fault-12x5": {"status": "scored", "score": 59.55, "loss": 19.72, "safe": 100.0, **_mfields("fault-12x5")},
            "mech-industrial": {"status": "scored", "score": 93.77, "loss": 2.11, "safe": 100.0, **_mfields("mech-industrial")},
            "mech-heldout": {
                "status": "raw_only", "score": None, "loss": 15.0, "safe": 85.71,
                "tripped_units": [0, 5], "failed_units": [],
                "norm_reason": "invalid or unsafe Hold baseline (hold_tripped=[0, 5])",
                **_mfields("mech-heldout"),
            },
            "unpaired-12x5": {"status": "scored", "score": 50.12, "loss": 37.65, "safe": 100.0, **_mfields("unpaired-12x5")},
        },
    }
    (rd / "hflash_eval.json").write_text(json.dumps(hflash_raw_only_doc), encoding="utf-8")

    res = ts.collect(now=now, workers=[])
    assert len(res["runs"]) == 1
    r = res["runs"][0]
    assert r["rows"] == 920
    assert r["total"] == 5000
    assert r["elapsed_s"] == 5606.0
    assert r["progress_time"] == round(start_t + 5606.0)
    assert r["sync_time"] == round(sync_mtime)
    assert r["sync_time"] - r["progress_time"] == 900
    assert r["dev_score"] == 0.484
    assert r["dev_hflash_score"] == 9.858
    assert r["best_dev"] == 2.0256 and r["best_step"] == 400
    assert r["best_hflash"] == 2.079 and r["best_hflash_step"] == 600

    # Verify RAW_ONLY 8-track eval readout on run & via direct helper
    ev = r["eval"]
    assert ev["official_comparable"] is True
    assert ev["diagnostic_only"] is False
    assert ev["manifest_version"] == OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION
    assert ev["scope"] == "tracks_raw_only"
    assert ev["complete_8_tracks"] is False
    assert ev["tracks_completed"] == 8 and ev["tracks_total"] == 8
    assert ev["normalizable_main_tracks"] == 6 and ev["main_tracks_total"] == 7
    assert ev["main_7_mean"] is None and ev["all_8_mean"] is None
    assert "pts" not in ev
    assert ev["partial_main_denom"] == "6/7"
    assert abs(ev["partial_main_mean"] - 69.84) < 0.02
    assert ev["unpaired_score"] == 50.12
    mh = ev["raw_only_tracks"]["mech-heldout"]
    assert mh["raw_loss"] == 15.0
    assert abs(mh["safe_rate"] - 0.8571) < 1e-4
    assert abs(mh["trip_rate"] - round(2 / 14, 4)) < 1e-4
    assert ts._eval_result(hflash_raw_only_doc) is None  # RAW_ONLY never masquerades as complete full_8
    # Serializes cleanly with explicit JSON nulls for main_7_mean & all_8_mean
    s_json = json.dumps(res, allow_nan=False)
    assert '"main_7_mean": null' in s_json and '"all_8_mean": null' in s_json

    # 3. Complete 8/8 normalizable `tracks + summary` doc -> finite main_7_mean (excl unpaired) & all_8_mean
    full_doc = json.loads(json.dumps(hflash_raw_only_doc))
    full_doc["tracks"]["mech-heldout"] = {"status": "scored", "score": 70.0, "loss": 8.0, "safe": 100.0, **_mfields("mech-heldout")}
    full_doc["summary"].update(complete=True, complete_8_tracks=True, raw_only_tracks=[])
    p_full = ts.summarize_tracks_eval(full_doc)
    assert p_full["official_comparable"] is True
    assert p_full["diagnostic_only"] is False
    assert p_full["complete_8_tracks"] is True
    assert p_full["tracks_completed"] == 8 and p_full["normalizable_main_tracks"] == 7
    exp_m7 = round((83.46 + 60.35 + 44.19 + 77.71 + 59.55 + 93.77 + 70.0) / 7.0, 2)
    exp_a8 = round((83.46 + 60.35 + 44.19 + 77.71 + 59.55 + 93.77 + 70.0 + 50.12) / 8.0, 2)
    assert p_full["main_7_mean"] == exp_m7
    assert p_full["all_8_mean"] == exp_a8
    assert p_full["unpaired_score"] == 50.12
    assert p_full["partial_main_mean"] is None
    assert ts._eval_result(full_doc) == ("full_8", exp_m7)
    s_rec = ts.summarize_eval_records([full_doc])
    assert s_rec["scope"] == "full_8" and s_rec["pts"] == exp_m7 and s_rec["all_8_mean"] == exp_a8

    # 4. Partial 5/8 subset (locked manifest) -> explicit 4/7 denominator, null full means, 3 missing tracks
    part_doc = {
        "ref_source": "frozen_refs",
        "summary": {"complete": False, "complete_8_tracks": False, "is_partial_suite_subset": True},
        "tracks": {
            "synth-12x5": {"status": "scored", "score": 80.0, "loss": 10.0, "safe": 100.0, **_mfields("synth-12x5")},
            "shift-12x5": {"status": "scored", "score": 70.0, "loss": 12.0, "safe": 100.0, **_mfields("shift-12x5")},
            "fault-12x5": {"status": "scored", "score": 60.0, "loss": 14.0, "safe": 100.0, **_mfields("fault-12x5")},
            "mech-industrial": {"status": "scored", "score": 90.0, "loss": 4.0, "safe": 100.0, **_mfields("mech-industrial")},
            "unpaired-12x5": {"status": "scored", "score": 40.0, "loss": 20.0, "safe": 100.0, **_mfields("unpaired-12x5")},
        },
    }
    p_part = ts.summarize_tracks_eval(part_doc)
    assert p_part["official_comparable"] is True
    assert p_part["complete_8_tracks"] is False
    assert p_part["tracks_completed"] == 5 and p_part["tracks_total"] == 8
    assert p_part["normalizable_main_tracks"] == 4 and p_part["partial_main_denom"] == "4/7"
    assert p_part["partial_main_mean"] == 75.0
    assert p_part["main_7_mean"] is None and p_part["all_8_mean"] is None
    assert p_part["unpaired_score"] == 40.0
    assert set(p_part["missing_tracks"]) == {"synth-24x10", "synth-48x20", "mech-heldout"}


def test_issue_554_manifest_identity_gate_positive_locked_and_negative_rejections(tmp_path):
    """#554 (18:16:07Z): Single-source versioned frozen-pack manifest gate accepts locked 720-step 8-track
    reports (6/7 normalizable + mech-heldout raw_only) and rejects every unverified/tampered variant."""
    from pathlib import Path
    from aio.frozen_eval import (
        OFFICIAL_FROZEN_EVAL_MANIFESTS,
        OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION,
        verify_frozen_eval_manifest,
    )

    manifest = OFFICIAL_FROZEN_EVAL_MANIFESTS[OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION]

    def _build_locked_doc():
        scores = {
            "synth-12x5": 83.458,
            "synth-24x10": 60.353,
            "synth-48x20": 44.191,
            "shift-12x5": 77.707,
            "fault-12x5": 59.552,
            "mech-industrial": 93.768,
            "unpaired-12x5": 50.115,
        }
        tracks = {}
        for tname, m in manifest.items():
            base = {
                "pack_sha256": m["pack_sha256"],
                "ref_sha256": m["ref_sha256"],
                "batch_sha256": m["batch_sha256"],
                "n_units": m["n_units"],
                "n_windows": m["n_windows"],
                "steps": m["steps"],
                "unpaired": m["unpaired"],
                "ref_source": "frozen_refs",
                "ref_file": m["ref_file"],
            }
            if tname == "mech-heldout":
                tracks[tname] = {
                    "status": "raw_only",
                    "score": None,
                    "loss": 15.0,
                    "safe": 100.0,
                    "tripped_units": [],
                    "failed_units": [],
                    "norm_reason": "invalid or unsafe Hold baseline (hold_tripped=[0, 5])",
                    **base,
                }
            else:
                tracks[tname] = {"status": "scored", "score": scores[tname], "loss": 10.0, "safe": 100.0, **base}
        return {
            "model_name": "AIO M.2.30M.OmniPlan",
            "ref_source": "frozen_refs",
            "pack_sha256": {t: m["pack_sha256"] for t, m in manifest.items()},
            "ref_sha256": {t: m["ref_sha256"] for t, m in manifest.items()},
            "summary": {"complete": False, "complete_8_tracks": False},
            "tracks": tracks,
        }

    locked_doc = _build_locked_doc()
    ver = verify_frozen_eval_manifest(locked_doc)
    assert ver["official_comparable"] is True
    assert ver["diagnostic_only"] is False
    assert ver["manifest_version"] == OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION
    assert ver["reasons"] == []
    assert set(ver["verified_tracks"]) == set(manifest.keys())

    # Positive check via both summarize_tracks_eval and eval_summary(run_dir)
    run_ok = tmp_path / "locked_run"
    run_ok.mkdir()
    (run_ok / "hflash_eval.json").write_text(json.dumps(locked_doc), encoding="utf-8")
    for parsed in (ts.summarize_tracks_eval(locked_doc), ts.eval_summary(run_ok)):
        assert parsed is not None
        assert parsed["official_comparable"] is True
        assert parsed["diagnostic_only"] is False
        assert parsed["tracks_completed"] == 8
        assert parsed["normalizable_main_tracks"] == 6
        assert parsed["partial_main_denom"] == "6/7"
        assert parsed["partial_main_mean"] == 69.84
        assert parsed["unpaired_score"] == 50.12
        assert parsed["main_7_mean"] is None
        assert parsed["all_8_mean"] is None
        assert parsed["complete_8_tracks"] is False
        mh = parsed["raw_only_tracks"]["mech-heldout"]
        assert mh["raw_loss"] == 15.0
        assert mh["safe_rate"] == 1.0
        assert mh["trip_rate"] == 0.0

    # Negative mutations: EVERY ONE must be rejected as diagnostic_only (official_comparable=False, scope="diagnostic", pts=None)
    def _assert_rejected(mut_doc, expected_reason_substr: str):
        mv_bad = verify_frozen_eval_manifest(mut_doc)
        assert mv_bad["official_comparable"] is False
        assert mv_bad["diagnostic_only"] is True
        assert mv_bad["manifest_version"] is None
        assert any(expected_reason_substr in r for r in mv_bad["reasons"]), f"Expected {expected_reason_substr!r} in {mv_bad['reasons']}"
        d_bad = tmp_path / f"bad_{expected_reason_substr.replace(':', '_').replace('(', '_').replace(')', '_')}"
        d_bad.mkdir(exist_ok=True)
        (d_bad / "hflash_eval.json").write_text(json.dumps(mut_doc), encoding="utf-8")
        for s_bad in (ts.summarize_tracks_eval(mut_doc), ts.eval_summary(d_bad)):
            assert s_bad is not None
            assert s_bad["official_comparable"] is False
            assert s_bad["diagnostic_only"] is True
            assert s_bad["complete_8_tracks"] is False
            assert s_bad["main_7_mean"] is None
            assert s_bad["all_8_mean"] is None
            assert s_bad["partial_main_mean"] is None
            assert s_bad["scope"] == "diagnostic"
            assert s_bad["pts"] is None
        assert ts._eval_result(mut_doc) is None

    # 1) Missing pack_sha256
    d1 = _build_locked_doc()
    d1["tracks"]["synth-12x5"]["pack_sha256"] = None
    d1["pack_sha256"]["synth-12x5"] = None
    _assert_rejected(d1, "missing_pack_sha256:synth-12x5")

    # 2) Missing ref_sha256
    d2 = _build_locked_doc()
    d2["tracks"]["synth-12x5"]["ref_sha256"] = None
    d2["ref_sha256"]["synth-12x5"] = None
    _assert_rejected(d2, "missing_ref_sha256:synth-12x5")

    # 3) n_units mismatch (1 != 64)
    d3 = _build_locked_doc()
    d3["tracks"]["synth-12x5"]["n_units"] = 1
    _assert_rejected(d3, "n_units_mismatch:synth-12x5(1!=64)")

    # 4) steps mismatch (2 != 720)
    d4 = _build_locked_doc()
    d4["tracks"]["synth-12x5"]["steps"] = 2
    _assert_rejected(d4, "steps_mismatch:synth-12x5(2!=720)")

    # 5) unpaired flag mismatch on unpaired-12x5 (False != True)
    d5 = _build_locked_doc()
    d5["tracks"]["unpaired-12x5"]["unpaired"] = False
    _assert_rejected(d5, "unpaired_mismatch:unpaired-12x5(False!=True)")

    # 6) ad_hoc_anchors ref_source even if hashes were fabricated/copied
    d6 = _build_locked_doc()
    d6["tracks"]["synth-12x5"]["ref_source"] = "ad_hoc_anchors"
    _assert_rejected(d6, "ad_hoc_anchors_not_official:synth-12x5")

    # 7) Forged complete summary with stripped manifest metadata (trusting summary alone must fail!)
    d7 = {
        "summary": {"complete": True, "complete_8_tracks": True, "main_7_mean": 99.0, "all_8_mean": 99.0},
        "tracks": {t: {"status": "scored", "score": 99.0, "loss": 1.0, "safe": 100.0} for t in manifest},
    }
    _assert_rejected(d7, "missing_pack_sha256:synth-12x5")

    # 8) If local audited public_m2_30m_omniplan_eval.json is present, verify real legacy back-verification too
    real_pub = Path("/Users/mercy/colab-runs/_h5_bench_v2_audited/public_m2_30m_omniplan_eval.json")
    if real_pub.is_file():
        pub_doc = json.loads(real_pub.read_text(encoding="utf-8"))
        pub_mv = verify_frozen_eval_manifest(pub_doc)
        assert pub_mv["official_comparable"] is True
        assert pub_mv["back_verified_from_refs_dir"] is True
        pub_sum = ts.summarize_tracks_eval(pub_doc)
        assert pub_sum["official_comparable"] is True
        assert pub_sum["tracks_completed"] == 8
        assert pub_sum["normalizable_main_tracks"] == 6
        assert pub_sum["partial_main_denom"] == "6/7"
        assert pub_sum["partial_main_mean"] == 69.84
        assert pub_sum["unpaired_score"] == 50.12
        assert pub_sum["main_7_mean"] is None and pub_sum["all_8_mean"] is None
        assert pub_sum["complete_8_tracks"] is False
        assert pub_sum["raw_only_tracks"]["mech-heldout"]["raw_loss"] == 15.0
        assert pub_sum["raw_only_tracks"]["mech-heldout"]["safe_rate"] == 1.0
        assert pub_sum["raw_only_tracks"]["mech-heldout"]["trip_rate"] == 0.0
        # Moving the legacy report away from readable refs_dir fails closed!
        pub_unreadable = dict(pub_doc, refs_dir=str(tmp_path / "missing_refs"))
        _assert_rejected(pub_unreadable, "missing_pack_sha256:synth-12x5")


def test_issue_554_train_bars_prefix_matches_active_g4_flagship():
    """Verify site_progress_notes.json train_labels, active streamlined M.5 labels, demoted earlier runs,
    bilingual EN/ZH completeness, strict RFC-8259 progress.json build, and zero internal leaks."""
    import re
    from pathlib import Path
    from experiments.shared_rl_view import site_i18n, site_progress as sp

    repo_root = Path(__file__).resolve().parents[1]
    notes_path = repo_root / "experiments" / "shared_rl_view" / "site_progress_notes.json"
    tsx_path = repo_root / "monitoring" / "research-site" / "src" / "sections" / "TrainBars.tsx"
    method_path = repo_root / "monitoring" / "research-site" / "src" / "sections" / "Method.tsx"
    diagram_path = repo_root / "monitoring" / "research-site" / "src" / "sections" / "SeqDiagram.tsx"
    notes = json.loads(notes_path.read_text(encoding="utf-8"))
    tsx_src = tsx_path.read_text(encoding="utf-8")

    # Ensure TrainBars.tsx still uses longest-prefix `base.startsWith(l.prefix...)` + `?.show`
    assert "base.startsWith(l.prefix.replace(/^scr-/, \"\"))" in tsx_src
    assert "!labelHit(r.name, labels)?.show" in tsx_src

    def label_hit(name: str, labels: list[dict]):
        base = re.sub(r"^scr-", "", re.sub(r"[-_]s\d+$", "", name))
        hits = [l for l in labels if base.startswith(re.sub(r"^scr-", "", l["prefix"]))]
        hits.sort(key=lambda l: len(l["prefix"]), reverse=True)
        return hits[0] if hits else None

    labels = notes["train_labels"]
    # Most-specific active streamlined M.5 prefixes come first
    assert [l["prefix"] for l in labels[:4]] == [
        "m5_v51_xl100m",
        "m5_v51_medium21m",
        "AIO-M.5.21M.V51",
        "AIO-M.5.6M.V51",
    ]

    # Active streamlined M.5 runs match longest-prefix entries with exact EN/ZH labels (show=True)
    for active_name, expected_en, expected_zh in (
        ("m5_v51_xl100m_s5001", "AIO M.5.101M (101M, flagship)", "AIO M.5.101M（1.01 亿参数 · 旗舰）"),
        ("m5_v51_medium21m_s5001", "AIO M.5.21M (21M, flagship)", "AIO M.5.21M（2100 万参数 · 旗舰）"),
        ("AIO-M.5.21M.V51-Medium-s5001", "AIO M.5.21M (21M)", "AIO M.5.21M（2100 万参数）"),
        ("AIO-M.5.21M.V51-Medium-muon-s5001", "AIO M.5.21M (21M)", "AIO M.5.21M（2100 万参数）"),
        ("AIO-M.5.6M.V51-Small-s5001", "AIO M.5.6M (6M)", "AIO M.5.6M（600 万参数）"),
        ("AIO-M.5.6M.V51-Small-muon-s5001", "AIO M.5.6M (6M)", "AIO M.5.6M（600 万参数）"),
    ):
        hit_active = label_hit(active_name, labels)
        assert hit_active is not None
        assert hit_active.get("show") is True
        assert hit_active["en"] == expected_en
        assert hit_active["zh"] == expected_zh

    # Flagship 21M and parallel 21M worker labels stay distinct in both EN and ZH
    assert label_hit("m5_v51_medium21m_s5001", labels)["en"] != label_hit("AIO-M.5.21M.V51-Medium-s5001", labels)["en"]
    assert label_hit("m5_v51_medium21m_s5001", labels)["zh"] != label_hit("AIO-M.5.21M.V51-Medium-s5001", labels)["zh"]

    # Retired earlier M.5 runs are cleanly marked as earlier run / 早期实验 (never active / 训练中),
    # and 61M prefixes accurately display 61M (fixing earlier 60M typo)
    for retired_m5, expected_en, expected_zh in (
        ("m5_search_v43_large61m_s5001", "AIO M.5.61M (61M · earlier run)", "AIO M.5.61M（6100 万参数 · 早期实验）"),
        ("AIO-M.5.61M-Large-s5001", "AIO M.5.61M (61M · earlier run)", "AIO M.5.61M（6100 万参数 · 早期实验）"),
        ("aio-m5-61m-g4", "AIO M.5.61M (61M · earlier run)", "AIO M.5.61M（6100 万参数 · 早期实验）"),
        ("AIO-M.5.25M.V43-Medium-s5001", "AIO M.5.25M (25M · earlier run)", "AIO M.5.25M（2500 万参数 · 早期实验）"),
        ("AIO-M.5.25M.V42-Medium-s5001", "AIO M.5.25M (25M · earlier run)", "AIO M.5.25M（2500 万参数 · 早期实验）"),
        ("AIO-M.5.8M.V5-Small-s5001", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
        ("AIO-M.5.8M.V43-Small-s5001", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
        ("AIO-M.5.8M.V43-Small-s5001-pre628", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
        ("AIO-M.5.8M.V42-Small-s5001", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
        ("m5_search_v41_large60m_s5001", "AIO M.5.60M (60M · earlier run)", "AIO M.5.60M（6000 万参数 · 早期实验）"),
        ("AIO-M.5.25M.V41-Medium-s5001", "AIO M.5.25M (25M · earlier run)", "AIO M.5.25M（2500 万参数 · 早期实验）"),
        ("AIO-M.5.8M.V41-Small-s5001", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
        ("m5_search_v4_large60m_s5001", "AIO M.5.60M (60M · earlier run)", "AIO M.5.60M（6000 万参数 · 早期实验）"),
        ("AIO-M.5.25M.V4-Medium-s5001", "AIO M.5.25M (25M · earlier run)", "AIO M.5.25M（2500 万参数 · 早期实验）"),
        ("AIO-M.5.8M.V4-Small-s5001", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
        ("m5_search_v3_large60m_s5001", "AIO M.5.60M (60M · earlier run)", "AIO M.5.60M（6000 万参数 · 早期实验）"),
        ("m5_search_v2_large60m_s5001", "AIO M.5.60M (60M · earlier run)", "AIO M.5.60M（6000 万参数 · 早期实验）"),
        ("AIO-M.5.25M.SearchDistill-V2-Medium-s5001", "AIO M.5.25M (25M · earlier run)", "AIO M.5.25M（2500 万参数 · 早期实验）"),
        ("AIO-M.5.8M.SearchDistill-V2-Small-s5001", "AIO M.5.8M (8M · earlier run)", "AIO M.5.8M（800 万参数 · 早期实验）"),
    ):
        hit_ret = label_hit(retired_m5, labels)
        assert hit_ret is not None
        assert hit_ret.get("show") is True
        assert hit_ret["en"] == expected_en
        assert hit_ret["zh"] == expected_zh
        assert "active" not in hit_ret["en"].lower()
        assert "训练中" not in hit_ret["zh"]

    # Retired M.4 runs match their prefixes and stay hidden (show=False)
    for retired_name in ("aio-m461m-hflash100-g4-main", "aio-m45-60m-g4-s871"):
        hit_old = label_hit(retired_name, labels)
        assert hit_old is not None and hit_old.get("show") is False

    # Current public baseline remains AIO M.2.30M.OmniPlan, active flagship is AIO M.6.2.250M.ZeroKnob,
    # official benchmark is 11-track AIOGym Bench v2, and bilingual checks pass
    assert notes["as_of"] == "2026-12-30T14:20+08:00"
    assert len(notes["timeline"]) == 5
    assert "AIO M.2.30M.OmniPlan" in notes["status"]["pill"]
    assert "AIO M.6.2.250M.ZeroKnob" in notes["status"]["pill"]
    assert "58.54" in notes["status"]["pill"]
    assert "AIO M.2.30M.OmniPlan" in notes["sim_rl"]["title"]
    assert "AIO M.6.2.250M.ZeroKnob" in notes["sim_rl"]["title"]
    assert "+50.49" in notes["sim_rl"]["title"]
    assert notes["timeline"][0]["date"] == "2026-12-30 14:20"
    for field in (notes["timeline"][0]["text"], notes["timeline"][0]["text_zh"]):
        for expected in (
            "AIO M.6.2.250M.ZeroKnob", "AIO M.2.30M.OmniPlan",
            "50.49", "52.78", "57.77",
            "73.70", "32.87", "83.57", "87.44", "0.005%", "0.009%", "70.7%",
            "350", "60.92", "100.0%", "+4.69", "24.13", "23.96", "60.86", "70.27",
            "40.37", "41.65", "0.70–0.85×",
            "2.52", "7.33", "53.01", "57.82",
        ):
            assert expected in field
    assert notes["timeline"][1]["date"] == "2026-12-28 13:40"
    for field in (notes["timeline"][1]["text"], notes["timeline"][1]["text_zh"]):
        for expected in (
            "AIOGym Bench v2", "11", "AIO M.2.30M.OmniPlan", "AIO M.6.1.250M.Selective",
            "57.38", "69.84", "77.11", "61.05", "68.56", "42.43",
            "50.12", "56.08", "6.29", "36.59", "63.06", "62.63",
            "−75.30", "21.0%", "81.58", "−28.01", "0.44×", "−42.67",
            "80.0%", "47.53", "96.90", "100.0%",
        ):
            assert expected in field
    hit_m62_dual = label_hit("m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208", labels)
    assert hit_m62_dual is not None and hit_m62_dual.get("show") is True
    assert hit_m62_dual["en"] == "AIO M.6.2.250M.ZeroKnob (250M, dual-rollout)"
    assert hit_m62_dual["zh"] == "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 双轨闭环分歧训练）"
    hit_m62_pr = label_hit("m62_flagship250m_clean_zeroknob_wcl3b_pairrec_s6207", labels)
    assert hit_m62_pr is not None and hit_m62_pr.get("show") is True
    assert hit_m62_pr["en"] == "AIO M.6.2.250M.ZeroKnob (250M, paired recovery)"
    assert hit_m62_pr["zh"] == "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 成对恢复训练）"
    hit_m62_wu = label_hit("m62_flagship250m_clean_zeroknob_wcl3b_s6206", labels)
    assert hit_m62_wu is not None and hit_m62_wu.get("show") is True
    assert hit_m62_wu["en"] == "AIO M.6.2.250M.ZeroKnob (250M, whole-unit supervision)"
    assert hit_m62_wu["zh"] == "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 整台统一监督）"
    for m62_name in (
        "m62_flagship250m_clean_zeroknob_p1cont_s6205",
        "m62_flagship250m_clean_zeroknob_s6201",
        "AIO-M.6.2.250M-s6205",
    ):
        hit_m62 = label_hit(m62_name, labels)
        assert hit_m62 is not None and hit_m62.get("show") is True
        assert hit_m62["en"] == "AIO M.6.2.250M.ZeroKnob (250M, flagship)"
        assert hit_m62["zh"] == "AIO M.6.2.250M.ZeroKnob（2.5 亿参数 · 旗舰）"
    for m61_wcl in (
        "m6_flagship250m_m61_selective_wcl_s6101",
        "m6_flagship250m_m61_selective_wcl",
    ):
        hit_m61_wcl = label_hit(m61_wcl, labels)
        assert hit_m61_wcl is not None and hit_m61_wcl.get("show") is True
        assert hit_m61_wcl["en"] == "AIO M.6.1.250M.Selective · Closed-Loop Oracle"
        assert hit_m61_wcl["zh"] == "AIO M.6.1.250M.Selective · 闭环串级教师"
    for m61_sel in (
        "m6_flagship250m_m61_selective_s6102",
        "m6_flagship250m_m61_s6103",
        "m61_flagship250m_s6101",
        "AIO-M.6.1.250M-s6106",
    ):
        hit_m61 = label_hit(m61_sel, labels)
        assert hit_m61 is not None and hit_m61.get("show") is True
        assert hit_m61["en"] == "AIO M.6.1.250M.Selective (250M, flagship)"
        assert hit_m61["zh"] == "AIO M.6.1.250M.Selective（2.5 亿参数 · 旗舰）"
    for m61_aac in ("m6_flagship250m_m61_p2_aac_s6105",):
        hit_m61_aac = label_hit(m61_aac, labels)
        assert hit_m61_aac is not None and hit_m61_aac.get("show") is True
        assert hit_m61_aac["en"] == "AIO M.6.1.250M.Selective · Phase 2 Closed-Loop RL"
        assert hit_m61_aac["zh"] == "AIO M.6.1.250M.Selective · 二阶段闭环强化学习"
    for m61_rloo in ("m6_flagship250m_m61_p2_rloo_s6105",):
        hit_m61_rloo = label_hit(m61_rloo, labels)
        assert hit_m61_rloo is not None and hit_m61_rloo.get("show") is True
        assert hit_m61_rloo["en"] == "AIO M.6.1.250M.Selective · Phase 2 Black-Box RL"
        assert hit_m61_rloo["zh"] == "AIO M.6.1.250M.Selective · 二阶段纯黑盒强化学习"
    for m6_aux_siso in (
        "m6_flagship250m_v6_omni_aux_siso_s6003",
        "m6_flagship250m_v6_omni_aux_siso_s6001",
        "m6_flagship250m_omni_aux_siso_s6003",
    ):
        hit_aux_siso = label_hit(m6_aux_siso, labels)
        assert hit_aux_siso is not None and hit_aux_siso.get("show") is True
        assert hit_aux_siso["en"] == "AIO M.6.250M · Phase 1 Distillation + SISO + Physics Aux"
        assert hit_aux_siso["zh"] == "AIO M.6.250M · 一阶段蒸馏（SISO + 全量物理辅助监督）"
    for m6_siso in ("m6_flagship250m_v5_omni_siso_s6002", "m6_flagship250m_v5_omni_siso_s6001", "m6_flagship250m_omni_siso_s6002"):
        hit_siso = label_hit(m6_siso, labels)
        assert hit_siso is not None and hit_siso.get("show") is True
        assert hit_siso["en"] == "AIO M.6.250M · Phase 1 Distillation + SISO"
        assert hit_siso["zh"] == "AIO M.6.250M · 一阶段蒸馏（含 SISO 覆盖）"
    for m6_name in ("m6_flagship250m_s6001", "m6_flagship250m_v2_s6001", "m6_flagship250m_v3_s6001", "m6_flagship250m_v4_omni_s6001"):
        hit_m6 = label_hit(m6_name, labels)
        assert hit_m6 is not None and hit_m6.get("show") is True
        assert hit_m6["en"] == "AIO M.6.250M (250M, flagship)"
        assert hit_m6["zh"] == "AIO M.6.250M（2.5 亿参数 · 旗舰）"
    for m6_p2_aac in ("m6_flagship250m_v4_p2_aac_s6001", "m6_flagship250m_p2_aac_s6001"):
        hit_aac = label_hit(m6_p2_aac, labels)
        assert hit_aac is not None and hit_aac.get("show") is True
        assert hit_aac["en"] == "AIO M.6.250M · Phase 2 Closed-Loop RL"
        assert hit_aac["zh"] == "AIO M.6.250M · 二阶段闭环强化学习"
    for m6_p2_name in ("m6_flagship250m_v4_p2_rloo_s6001", "m6_flagship250m_p2_rloo_s6001"):
        hit_p2 = label_hit(m6_p2_name, labels)
        assert hit_p2 is not None and hit_p2.get("show") is True
        assert hit_p2["en"] == "AIO M.6.250M · Phase 2 Black-Box RL"
        assert hit_p2["zh"] == "AIO M.6.250M · 二阶段纯黑盒强化学习"
    assert site_i18n.missing_zh(notes, "site_progress_notes.json") == []
    assert site_i18n.missing_tr(repo_root / "monitoring" / "research-site" / "src") == []

    # Rebuilt progress.json passes strict RFC-8259 JSON, bilingual checks, and freshness with zero errors
    progress = sp.build(remote={"runs": {}})
    assert progress["notes_as_of"] == "2026-12-30T14:20+08:00"
    assert not [p for p in progress["freshness"]["problems"] if p["level"] == "error"]
    assert site_i18n.missing_zh(progress, "progress.json") == []
    json.dumps(progress, ensure_ascii=False, allow_nan=False)

    # Cross-check tables[0] (11-track chart) and tables[4] (official 11-track summary) against locked bench_v2_refs.json
    bench_v2 = json.loads((repo_root / "aio" / "bench_v2_refs.json").read_text(encoding="utf-8"))
    comp11 = bench_v2["composite_11_track"]
    main_chart = notes["tables"][0]
    assert len(main_chart["cols"]) == 11
    assert len(main_chart["col_meta"]) == 11
    track_order = [
        "mech-industrial", "synth-12x5", "shift-12x5", "synth-24x10", "fault-12x5", "synth-48x20",
        "unpaired-12x5", "siso-1x1", "wired-cascade-12x5", "scale-invariance-n48", "invariance-adaptation",
    ]
    net_row = next(r for r in main_chart["rows"] if r["key"] == "net")
    mpc_row = next(r for r in main_chart["rows"] if r["key"] == "dmc")
    for idx, tid in enumerate(track_order):
        tr_ref = comp11["tracks"][tid]
        assert net_row["v"][idx] == f"{tr_ref['score']:.2f}"
        if tr_ref["static_mpc_score"] is None:
            assert mpc_row["v"][idx] == "—"
        else:
            assert mpc_row["v"][idx] == f"{tr_ref['static_mpc_score']:.2f}"
    for note_txt in (main_chart["note"], main_chart["note_zh"]):
        for expected in ("58.54", "62.64", "66.77", "69.84", "77.11"):
            assert expected in note_txt

    # ZH 11-track summary & held-out mechanistic table cells are fully localized via v_zh
    summary_table = next(t for t in notes["tables"] if t.get("group") == "summary")
    assert len(summary_table["rows"]) == 16
    summary_zh_cells = " | ".join(
        cell for row in summary_table["rows"] for cell in (row.get("v_zh") or row["v"])
    )
    for en_only in (
        "loss 15.00", "loss 2.56", "0 trips", "Raw-loss footnote",
        "Leads MPC", "Trails MPC", "Historical continuity", "Outer-PI cascade",
    ):
        assert en_only not in summary_zh_cells
    for zh_expected in (
        "58.54", "62.64", "66.77", "69.84", "77.11", "44.97",
        "损失 15.00", "损失 2.56", "0 跳停", "原始损失附注", "外环 PI 串级",
    ):
        assert zh_expected in summary_zh_cells

    # Summary table must never be misclassified as mech tab even when title mentions held-out plants
    exam_src = (repo_root / "monitoring" / "research-site" / "src" / "sections" / "Exam.tsx").read_text(encoding="utf-8")
    assert 't.group !== "summary" && t.title.toLowerCase().includes("held-out")' in exam_src

    # Section 02 architecture diagram reflects active AIO M.6 (250M) and drops stale M.5 sub-label
    diagram_src = diagram_path.read_text(encoding="utf-8")
    assert "M.2 (30.4M public) · M.6 (250M active)" in diagram_src
    assert "M.2（30.4M 公开版）· M.6（250M 在训）" in diagram_src
    assert "M.5 (6M / 21M)" not in diagram_src

    # Public prose, tables, visible train_labels, and Method/SeqDiagram UI copy keep zero internal hostnames,
    # run tags, jargon, optimizer names, PR numbers, or commit SHAs (Chapter V compliance)
    visible_labels = [{"en": l["en"], "zh": l["zh"]} for l in labels]
    public_prose = json.dumps(
        {
            **{k: notes[k] for k in ("status", "sim_rl", "exam_note", "insights", "insights_zh", "timeline", "tables")},
            "train_labels_visible": visible_labels,
        },
        ensure_ascii=False,
    )
    frontend_prose = method_path.read_text(encoding="utf-8") + "\n" + diagram_src
    for label_scope, text in (("public_prose", public_prose), ("frontend_method_diagram", frontend_prose)):
        for forbidden in (
            "guomao", "baolong", "aio52", "colab", "g4-main",
            "V51", "V5", "V41", "V42", "V43", "V4.1", "V4.2", "V4.3",
            "Branch W", "Branch R", "Branch P",
            "SearchDistill", "HoldSplit", "PR-5", "PR #",
            "s5001", "s6001", "s6002", "s6003", "s6104", "pre628", "flywheel", "dev-screen",
            "RunningStandardize", "ROLE_OUTER_PI_SP", "outer_pi_sp", "amp_brake", "clean_readout",
            "screen384", "full720", "full_720", "m5_search_", "m5_v51_", "m6_flagship",
            "Muon", "AdamW", "OracleM2", "mu_head", "smooth_l1", "tau_floor", "recent_ring",
            "quiet33", "active25", "dev-mech-train6", "dev-linear-48x20", "dev-blind-12x5",
            "dev-wired-normal-12x5", "dev-fault-12x5", "dev-siso-1x1", "real_history", "first_trip_tick", "work_order", "work-order",
            "aio-m6-v4", "v4_omni", "v4_p2_rloo", "p2_rloo", "v4_p2_aac", "p2_aac",
            "v5_omni", "v5_omni_siso", "v6_omni", "v6_omni_aux_siso", "include_siso", "--include-siso",
            "priv_teacher", "privileged_teacher", "M6PrivTeacher", "Route 1", "Route 2",
            "Stage 2A", "Stage 2B", "probe78",
            "m61", "M.6.1b", "wcl", "WCL", "s6101", "CoupledGraphBlock", "msg_c2m", "SDPA", "RMSNorm",
            "independent_stitch", "shared_resource_stitch", "mixing_tank_cascade",
            "wired_linear", "M6AuxPhysicsHeads", "aux_coef", "hp=0", "hp=1",
            "dual-orientation blind slots", "15-bin gapless",
            "The active 21M", "当前在训的 21M", "synth-12x5",
            "s6201", "s6202", "s6203", "s6204", "s6205", "s6206", "s6207", "s6208", "p1cont", "wcl3b", "pairrec",
            "m62_flagship", "omni_wcl", "whole_unit", "tanh_cap", "paired_recovery", "TaSIL",
            "dev-wired-normal", "mean_loss", "in_band", "RLOO", "RECAP",
            "am_denom", "dual_pub_flip", "dual_pub_flip_rate",
        ):
            assert forbidden not in text, f"Internal tag {forbidden!r} leaked into {label_scope}"
        # Allow the official public benchmark name "Bench v2", while forbidding any standalone internal v1..v6 or 2a/3b tags
        assert not re.search(r"(?<!Bench )\bv[123456]\b", text, re.IGNORECASE), f"Internal version tag leaked into {label_scope}"
        assert not re.search(r"\b(?:2a|3b)\b", text, re.IGNORECASE), f"Internal ablation tag leaked into {label_scope}"
    assert "58.01" not in public_prose, "Stale uncapped 58.01 OmniPlan DEV ref leaked into public prose"
    assert "53.01" in public_prose, "Updated capped 53.01 OmniPlan DEV ref missing from public prose"
    assert "57.82" in public_prose, "Static-model MPC 57.82 DEV ref missing from public prose"
    assert "[-100, 120]" in public_prose, "Bounded [-100, 120] DEV scoring scale missing from public prose"
    assert not re.search(r"#\d{2,}", public_prose), "PR/issue number leaked into public prose"
    assert not re.search(r"\b[0-9a-f]{7,40}\b", public_prose), "Commit SHA leaked into public prose"


def test_historical_eval_score_immutability_gate_before_recomputation(tmp_path):
    """Regression for #8278799194: same-version `batch_sha256` gate MUST run BEFORE per-unit recomputation.

    Complete historical records without `batch_sha256` (unknown version) or with mismatched `batch_sha256`
    must NEVER be re-scored against current `dev_bench_refs.json`:
      - Case A (old `batch_sha256`, stored 53.01) -> 53.01, refs_match_current=False, historical_ref_mismatch=True
      - Case B (no `batch_sha256`, stored 53.01) -> 53.01 (never mutated), refs_match_current=False, historical_ref_mismatch=True
      - Case C (no `batch_sha256`, no stored bench_score) -> None (never synthesized), refs_match_current=False, historical_ref_mismatch=True
      - Case D (current `batch_sha256`, current omniplan_losses) -> 55.15, refs_match_current=True, historical_ref_mismatch=False
      - Case E (incomplete suite set or missing blind arm, even with stored 53.01) -> None
    """
    import copy
    import hashlib
    import sys

    cur_refs = ts._load_dev_bench_refs()
    assert cur_refs is not None
    cur_refs_sha = hashlib.sha256(ts.DEV_BENCH_REFS_PATH.read_bytes()).hexdigest()
    assert cur_refs_sha.startswith("887ef57aa37f")

    def _build_payload(refs_doc, mode_key, *, include_sha=True, loss_scale=1.0):
        mref = refs_doc["modes"][mode_key]
        suites = {}
        shas = {}
        for sname, sref in mref["suites"].items():
            if include_sha and isinstance(sref.get("batch_sha256"), str):
                shas[sname] = str(sref["batch_sha256"])
            if "arms" in sref:
                suites[sname] = {
                    a: [float(v) * loss_scale for v in sref["arms"][a]["omniplan_losses"]]
                    for a in ("real_history", "no_probe", "allow_probe")
                }
            else:
                suites[sname] = [float(v) * loss_scale for v in sref["omniplan_losses"]]
        out = {"steps": int(mref["steps"]), "n_scale": float(mref["n_scale"]), "suites": suites}
        if include_sha and shas:
            out["batch_sha256"] = shas
        return out

    # Use exact historical `236b4799` refs when available in git history; fall back to shifted losses in shallow clones
    old_refs = None
    try:
        proc = subprocess.run(
            ["git", "show", "236b4799:aio/m4/dev_bench_refs.json"],
            cwd=str(ts.DEV_BENCH_REFS_PATH.parents[2]),
            text=True,
            capture_output=True,
            check=True,
        )
        old_refs = json.loads(proc.stdout)
    except Exception:
        old_refs = None

    if old_refs is not None:
        old_with_sha = _build_payload(old_refs, "full_720", include_sha=True)
        old_no_sha = _build_payload(old_refs, "full_720", include_sha=False)
        # Sanity check: blindly scoring old_no_sha against current refs would yield the buggy 48.01
        assert ts._score_unit_losses_payload_stdlib(old_no_sha, mode="full_720", refs=cur_refs) == 48.01
    else:
        old_no_sha = _build_payload(cur_refs, "full_720", include_sha=False, loss_scale=1.12)
        old_with_sha = copy.deepcopy(old_no_sha)
        old_with_sha["batch_sha256"] = {s: f"{idx:064x}" for idx, s in enumerate(old_no_sha["suites"], start=1)}
        assert ts._score_unit_losses_payload_stdlib(old_no_sha, mode="full_720", refs=cur_refs) != 53.01

    cur_with_sha = _build_payload(cur_refs, "full_720", include_sha=True)

    # Case A: old batch_sha256 + stored 53.01 -> preserve 53.01
    pt_a = ts._extract_eval_point({
        "step": 100, "mode": "full_720", "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": old_with_sha,
    })
    assert pt_a is not None
    assert pt_a["bench_score"] == 53.01
    assert pt_a["refs_match_current"] is False
    assert pt_a["historical_ref_mismatch"] is True

    # Case B: NO batch_sha256 + stored 53.01 -> MUST preserve 53.01 (NEVER mutate to 49.04!)
    pt_b = ts._extract_eval_point({
        "step": 100, "mode": "full_720", "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": old_no_sha,
    })
    assert pt_b is not None
    assert pt_b["bench_score"] == 53.01
    assert pt_b["refs_match_current"] is False
    assert pt_b["historical_ref_mismatch"] is True

    # Case C: NO batch_sha256 + NO stored bench_score -> MUST stay None (NEVER synthesize 49.04!)
    for rec_c in (
        {"step": 100, "mode": "full_720", "safe_pct": 97.62, "unit_scored_losses": old_no_sha},
        {"step": 100, "mode": "full_720", "unit_scored_losses": old_no_sha},
    ):
        pt_c = ts._extract_eval_point(rec_c)
        assert pt_c is not None
        assert pt_c["bench_score"] is None
        assert pt_c["refs_match_current"] is False
        assert pt_c["historical_ref_mismatch"] is True

    # Case D: current batch_sha256 + current omniplan_losses -> recomputes exact 55.15
    pt_d = ts._extract_eval_point({
        "step": 100, "mode": "full_720", "bench_score": 10.0, "safe_pct": 97.62, "unit_scored_losses": cur_with_sha,
    })
    assert pt_d is not None
    assert pt_d["bench_score"] == 55.15
    assert pt_d["refs_match_current"] is True
    assert pt_d["historical_ref_mismatch"] is False
    assert pt_d["bench_refs_sha256"] == cur_refs_sha

    # Case E: incomplete suite set OR missing blind arm -> MUST stay None regardless of stored 53.01
    incomplete_suite = copy.deepcopy(old_no_sha)
    incomplete_suite["suites"].pop("dev-fault-12x5")
    incomplete_arm = copy.deepcopy(old_with_sha)
    incomplete_arm["suites"]["dev-blind-12x5"].pop("allow_probe")
    for bad_payload in (incomplete_suite, incomplete_arm):
        pt_e = ts._extract_eval_point({
            "step": 100, "mode": "full_720", "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": bad_payload,
        })
        assert pt_e is not None
        assert pt_e["bench_score"] is None
        assert pt_e["refs_match_current"] is False

    # Partial batch_sha256 (missing one required suite digest) -> never recompute; preserve 53.01
    partial_sha = copy.deepcopy(cur_with_sha)
    partial_sha["batch_sha256"].pop("dev-wired-normal-12x5")
    pt_partial_sha = ts._extract_eval_point({
        "step": 100, "mode": "full_720", "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": partial_sha,
    })
    assert pt_partial_sha is not None
    assert pt_partial_sha["bench_score"] == 53.01
    assert pt_partial_sha["refs_match_current"] is False
    assert pt_partial_sha["historical_ref_mismatch"] is True

    # Approximated stored bench_score (`bench_score_approx=True`) MUST NOT be preserved on unknown-version records
    pt_approx = ts._extract_eval_point({
        "step": 100,
        "mode": "full_720",
        "bench_score": 53.01,
        "bench_score_approx": True,
        "safe_pct": 97.62,
        "unit_scored_losses": old_no_sha,
    })
    assert pt_approx is not None
    assert pt_approx["bench_score"] is None
    assert pt_approx["refs_match_current"] is False
    assert pt_approx["historical_ref_mismatch"] is True

    # Screen-384 legacy unknown-version record preserves archived score verbatim (mirrors step-25 44.77 bug)
    scr_no_sha = _build_payload(old_refs or cur_refs, "screen_384", include_sha=False, loss_scale=(1.0 if old_refs else 1.15))
    pt_scr = ts._extract_eval_point({
        "step": 25, "mode": "screen", "bench_score": 44.77, "safe_pct": 100.0, "unit_scored_losses": scr_no_sha,
    })
    assert pt_scr is not None
    assert pt_scr["bench_score"] == 44.77
    assert pt_scr["refs_match_current"] is False
    assert pt_scr["historical_ref_mismatch"] is True

    # Secondary paths: metrics.jsonl, eval_history.jsonl, eval_full_720_step100.json, Colab & Worker probes
    m_from_metrics = ts._extract_dev_eval_metrics(
        [{"step": 100, "mode": "full_720", "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": old_no_sha}],
    )
    assert m_from_metrics["bench_score"] == 53.01
    assert m_from_metrics["refs_match_current"] is False
    assert m_from_metrics["historical_ref_mismatch"] is True

    m_no_stored = ts._extract_dev_eval_metrics(
        [{"step": 100, "mode": "full_720", "safe_pct": 97.62, "unit_scored_losses": old_no_sha}],
    )
    assert "bench_score" not in m_no_stored

    # End-to-end local bundle + Colab probe + Linux worker probe with legacy eval_history.jsonl & eval_full_720_step100.json
    now = 1_798_900_000.0
    runs_root = tmp_path / "runs"
    rd = runs_root / "m63_flagship250m_legacy_noshash_s6206"
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(json.dumps({"model_name": "AIO M.6.3.250M", "train_cfg": {"iters": 300}}), encoding="utf-8")
    (rd / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "iter": 100, "op_cost": 26.0, "loss_total": 0.22, "step_s": 20.0}) + "\n",
        encoding="utf-8",
    )
    (rd / "eval_history.jsonl").write_text(
        json.dumps({"step": 25, "mode": "screen", "bench_score": 44.77, "safe_pct": 100.0, "unit_scored_losses": scr_no_sha}) + "\n"
        + json.dumps({"step": 50, "mode": "full_720", "safe_pct": 97.62, "unit_scored_losses": old_no_sha}) + "\n"
        + json.dumps({"step": 100, "mode": "full_720", "bench_score": 53.01, "safe_pct": 97.62, "unit_scored_losses": old_no_sha}) + "\n",
        encoding="utf-8",
    )
    (rd / "eval_full_720_step100.json").write_text(
        json.dumps({
            "step": 100,
            "dev_eval": {"mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 53.01, "safe_pct": 97.62},
            "unit_scored_losses": old_no_sha,
        }),
        encoding="utf-8",
    )

    curve, inv_keys = ts._read_m5_eval_bundle(rd)
    assert inv_keys == set()
    assert [(p["step"], p["mode"], p["bench_score"], p["refs_match_current"], p["historical_ref_mismatch"]) for p in curve] == [
        (25, "screen", 44.77, False, True),
        (50, "full_720", None, False, True),
        (100, "full_720", 53.01, False, True),
    ]

    c_script = ts._colab_probe_script(runs_roots=[str(runs_root)])
    c_proc = subprocess.run([sys.executable, "-"], input=c_script, text=True, capture_output=True, check=True)
    c_payload = ts.parse_colab_probe_output(c_proc.stdout)
    c_rec = dict(c_payload["jobs"][0], running=True, proc_started=now - 1000, metrics_mtime=now - 5)
    c_item = ts._colab_run_status("g4-1", c_rec, {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell"}, 24.0, now)
    assert c_item is not None
    assert c_item["bench_score"] == 53.01
    assert c_item["refs_match_current"] is False
    assert c_item["historical_ref_mismatch"] is True
    assert [(p["step"], p["bench_score"], p["refs_match_current"], p["historical_ref_mismatch"]) for p in c_item["curves"]["eval"]] == [
        (25, 44.77, False, True),
        (50, None, False, True),
        (100, 53.01, False, True),
    ]

    w_script = ts._worker_probe_script(runs_roots=[str(runs_root)])
    w_proc = subprocess.run(["bash", "-s"], input=w_script, text=True, capture_output=True, check=True)
    w_payload = json.loads(w_proc.stdout.strip().splitlines()[-1])
    w_rec = dict(w_payload["jobs"][0], running=True, proc_started=now - 1000, metrics_mtime=now - 5)
    w_item = ts._worker_run_status("guomao", w_rec, 24.0, now)
    assert w_item is not None
    assert w_item["bench_score"] == 53.01
    assert w_item["refs_match_current"] is False
    assert w_item["historical_ref_mismatch"] is True
    assert [(p["step"], p["bench_score"]) for p in w_item["curves"]["eval"]] == [
        (25, 44.77),
        (50, None),
        (100, 53.01),
    ]





