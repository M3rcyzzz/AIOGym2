"""Unit tests verifying parallel worker/Colab/usage probing and deterministic output in monitoring.train_status."""
import json
import subprocess
import threading
import time

from monitoring import train_status as ts


def _make_run(name, *, host, state="running", started, rows=50, total=500, host_tier="worker", session=None):
    gpu_name = (
        "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        if host_tier == "flagship_g4"
        else "NVIDIA GeForce RTX 5090"
    )
    hw = {
        "gpu_name": gpu_name,
        "vram_total_gb": 95.6 if host_tier == "flagship_g4" else 32.0,
        "host_tier": host_tier,
    }
    if state == "running":
        hw["gpu_util_pct"] = 95.0
        hw["vram_used_gb"] = 52.0 if host_tier == "flagship_g4" else 18.0
    out = {
        "name": name,
        "job": f"{host}:{name}",
        "host": host,
        "state": state,
        "rows": rows,
        "total": total,
        "started": int(started),
        "row_at": int(started + 60),
        "sync_time": int(started + 60),
        "trainer": "m6",
        "hardware": hw,
        "curves": {
            "train": [{"step": rows, "op_cost": 42.0, "op_ema": 44.0}],
            "eval": [],
            "hardware": hw,
        },
    }
    if session is not None:
        out["session"] = session
    return out


def test_collect_parallel_probes_wall_time_concurrency_and_deterministic_ordering(tmp_path, monkeypatch):
    """Workers, Colab sessions, and Colab usage probe concurrently while preserving deterministic output order & schema."""
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    cache_path = tmp_path / "cache.json"
    now = 1_800_100_000.0

    # Intentional reverse completion delays: earlier hosts/sessions finish LAST, later ones finish FIRST.
    # Sequential wall-time would be 0.30 + 0.22 + 0.04 + 0.26 + 0.18 + 0.24 = 1.24s.
    # Parallel wall-time should be ~max(0.30, 0.22, 0.04 + 0.26, 0.04 + 0.18, 0.24) ~= 0.30s.
    worker_delays = {"guomao": 0.30, "baolong": 0.22}
    colab_delays = {"aio-m62-g4-2": 0.26, "aux-l4-1": 0.18}
    discover_delay = 0.04
    usage_delay = 0.24

    lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0
    finish_order = []

    def _enter():
        nonlocal in_flight, peak_in_flight
        with lock:
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)

    def _exit(tag):
        nonlocal in_flight
        with lock:
            in_flight -= 1
            finish_order.append(tag)

    def fake_worker_poll(host, *, keep_h, now, timeout):
        _enter()
        try:
            time.sleep(worker_delays[host])
            if host == "guomao":
                return [_make_run("m6_worker_guomao", host="guomao", started=now - 500)]
            return [_make_run("m6_worker_baolong", host="baolong", started=now - 200)]
        finally:
            _exit(f"worker:{host}")

    def fake_colab_discover(*, timeout):
        _enter()
        try:
            time.sleep(discover_delay)
            return [
                {"name": "aio-m62-g4-2", "hardware": "G4"},
                {"name": "aux-l4-1", "hardware": "L4"},
            ]
        finally:
            _exit("colab:discover")

    def fake_colab_poll(session, *, keep_h, now, timeout, hw_hint=None):
        _enter()
        try:
            time.sleep(colab_delays[session])
            if session == "aio-m62-g4-2":
                return [
                    _make_run(
                        "m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208",
                        host=f"colab:{session}",
                        session=session,
                        started=now - 900,
                        host_tier="flagship_g4",
                    )
                ]
            return [
                _make_run(
                    "m6_aux_l4_probe",
                    host=f"colab:{session}",
                    session=session,
                    started=now - 100,
                    host_tier="worker",
                )
            ]
        finally:
            _exit(f"colab:{session}")

    def fake_colab_usage(*, timeout):
        _enter()
        try:
            time.sleep(usage_delay)
            return {
                "compute_units_balance": 512.40,
                "usage_rate_cu_per_hr": 12.35,
                "active_assignments": 1,
            }
        finally:
            _exit("colab:usage")

    t0 = time.monotonic()
    payload = ts.collect(
        now=now,
        workers="guomao,baolong",
        colab_sessions="auto",
        cache_path=cache_path,
        poll_fn=fake_worker_poll,
        colab_discover_fn=fake_colab_discover,
        colab_poll_fn=fake_colab_poll,
        colab_usage_fn=fake_colab_usage,
    )
    elapsed = time.monotonic() - t0

    # Strict parallelism proof: sequential sum is 1.24s, parallel completes well under 0.75s with >=4 concurrent probes.
    assert elapsed < 0.75, f"Expected parallel probes (<0.75s), took {elapsed:.3f}s"
    assert peak_in_flight >= 4, f"Expected >=4 probes active concurrently, saw peak={peak_in_flight}"

    # Verify out-of-order completion still yields exact deterministic key & run ordering.
    assert finish_order.index("worker:baolong") < finish_order.index("worker:guomao")
    assert finish_order.index("colab:aux-l4-1") < finish_order.index("colab:aio-m62-g4-2")
    assert list(payload["workers"].keys()) == ["guomao", "baolong"]
    assert list(payload["colab_sessions"].keys()) == ["aio-m62-g4-2", "aux-l4-1"]
    assert [r["name"] for r in payload["runs"]] == [
        "m62_flagship250m_clean_zeroknob_wcl3b_dual_s6208",  # flagship_g4 always first
        "m6_aux_l4_probe",                                   # worker started -100
        "m6_worker_baolong",                                 # worker started -200
        "m6_worker_guomao",                                  # worker started -500
    ]

    # Exact schema parity: updated, source, bench_refs, workers, colab_sessions, colab_quota, strict JSON.
    assert payload["updated"] == round(now)
    assert payload["source"] == "fleet"
    assert "bench_refs" in payload
    assert payload["colab_quota"]["ok"] is True
    assert payload["colab_quota"]["stale"] is False
    assert payload["colab_quota"]["compute_units_balance"] == 512.40
    assert payload["colab_quota"]["g4_rate_cu_per_hr"] == 12.35
    assert payload["colab_quota"]["g4_hours_remaining"] == round(512.40 / 12.35, 1)
    assert payload["colab_quota"]["rate_source"] == "live"
    json.dumps(payload, allow_nan=False)


def test_collect_parallel_timeout_isolation_preserves_done_stale_false_and_quota(tmp_path, monkeypatch):
    """Concurrent host/session timeouts stay isolated, run in parallel wall-time, and retain stale=False on done runs."""
    monkeypatch.setattr(ts, "ROOT", tmp_path)
    cache_path = tmp_path / "cache.json"
    now = 1_800_200_000.0

    done_g4 = _make_run(
        "m62_flagship250m_clean_zeroknob_wcl3b_pairrec_s6207",
        host="colab:aio-m62-g4-2",
        session="aio-m62-g4-2",
        state="done",
        rows=350,
        total=350,
        started=now - 3600,
        host_tier="flagship_g4",
    )
    done_worker = _make_run(
        "m6_guomao_done_s1",
        host="guomao",
        state="done",
        rows=500,
        total=500,
        started=now - 1800,
    )
    running_worker = _make_run(
        "m6_baolong_live_s2",
        host="baolong",
        state="running",
        rows=120,
        total=500,
        started=now - 600,
    )

    # 1) Seed cache with one completed flagship G4 run, one completed guomao run, and one running baolong run.
    ts.collect(
        now=now,
        workers="guomao,baolong",
        colab_sessions="aio-m62-g4-2",
        cache_path=cache_path,
        poll_fn=lambda h, **kw: [done_worker] if h == "guomao" else [running_worker],
        colab_poll_fn=lambda s, **kw: [done_g4],
        colab_usage_fn=lambda **kw: {
            "compute_units_balance": 450.0,
            "usage_rate_cu_per_hr": 12.35,
            "active_assignments": 1,
        },
    )

    # 2) All 3 probes + usage stall in parallel: guomao & aio-m62-g4-2 & usage time out; baolong succeeds.
    # Sequential delays would sum to 0.25 + 0.25 + 0.25 + 0.25 = 1.00s; parallel completes in ~0.25s.
    def flaky_worker(host, **kw):
        time.sleep(0.25)
        if host == "guomao":
            raise subprocess.TimeoutExpired(cmd=["ssh", host], timeout=15)
        return [dict(running_worker, rows=125)]

    def timeout_colab(session, **kw):
        time.sleep(0.25)
        raise subprocess.TimeoutExpired(cmd=["colab", "exec", "-s", session], timeout=60)

    def timeout_usage(**kw):
        time.sleep(0.25)
        raise RuntimeError("colab usage timed out")

    t0 = time.monotonic()
    res = ts.collect(
        now=now + 120,
        workers="guomao,baolong",
        colab_sessions="aio-m62-g4-2",
        cache_path=cache_path,
        poll_fn=flaky_worker,
        colab_poll_fn=timeout_colab,
        colab_usage_fn=timeout_usage,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.65, f"Expected concurrent timeout handling (<0.65s), took {elapsed:.3f}s"

    assert list(res["workers"].keys()) == ["guomao", "baolong"]
    assert res["workers"]["guomao"]["ok"] is False
    assert res["workers"]["guomao"]["stale"] is True
    assert res["workers"]["guomao"]["error"] == "TimeoutExpired"
    assert res["workers"]["baolong"]["ok"] is True
    assert res["workers"]["baolong"]["stale"] is False

    assert res["colab_sessions"]["aio-m62-g4-2"]["ok"] is False
    assert res["colab_sessions"]["aio-m62-g4-2"]["stale"] is True
    assert res["colab_sessions"]["aio-m62-g4-2"]["error"] == "TimeoutExpired"

    by_name = {r["name"]: r for r in res["runs"]}
    assert by_name["m6_baolong_live_s2"]["state"] == "running"
    assert by_name["m6_baolong_live_s2"]["rows"] == 125
    assert by_name["m6_guomao_done_s1"]["state"] == "done"
    assert by_name["m6_guomao_done_s1"]["stale"] is False
    assert by_name["m62_flagship250m_clean_zeroknob_wcl3b_pairrec_s6207"]["state"] == "done"
    assert by_name["m62_flagship250m_clean_zeroknob_wcl3b_pairrec_s6207"]["stale"] is False

    # Stale cached colab_quota falls back cleanly with preserved balance & g4_hours_remaining.
    assert res["colab_quota"]["ok"] is False
    assert res["colab_quota"]["stale"] is True
    assert res["colab_quota"]["error"] == "RuntimeError"
    assert res["colab_quota"]["compute_units_balance"] == 450.0
    assert res["colab_quota"]["g4_hours_remaining"] == round(450.0 / 12.35, 1)
    json.dumps(res, allow_nan=False)


def test_worker_probe_script_filters_expired_inactive_runs_and_enables_ssh_compression(tmp_path, monkeypatch):
    """Remote worker probe skips expired inactive run dirs (>keep_h) and SSH enables Compression=yes."""
    import os

    assert "Compression=yes" in ts.WORKER_SSH_OPTS

    now = time.time()
    old_mtime = now - 30 * 3600  # 30 h ago (> 24 h + 5 min grace)
    fresh_mtime = now - 3600     # 1 h ago

    # 1) Expired standalone run (>24h old): must be skipped when keep_h=24.0
    old_standalone = tmp_path / "m6_old_standalone_s1"
    old_standalone.mkdir()
    old_sh = old_standalone / "run.sh"
    old_sh.write_text("python3 scripts/train_m6.py --out /tmp/old\n", encoding="utf-8")
    old_mp = old_standalone / "metrics.jsonl"
    old_mp.write_text(json.dumps({"step": 50, "op_cost": 40.0}) + "\n", encoding="utf-8")
    os.utime(old_sh, (old_mtime, old_mtime))
    os.utime(old_mp, (old_mtime, old_mtime))

    # 2) Expired job.json run (>24h old): must be skipped when keep_h=24.0
    old_job = tmp_path / "m6_old_job_s2"
    (old_job / "run").mkdir(parents=True)
    old_jp = old_job / "job.json"
    old_jp.write_text(json.dumps({"cmd": ["python3", "scripts/train_m6.py"]}), encoding="utf-8")
    old_jmp = old_job / "run" / "metrics.jsonl"
    old_jmp.write_text(json.dumps({"step": 20, "op_cost": 45.0}) + "\n", encoding="utf-8")
    os.utime(old_jp, (old_mtime, old_mtime))
    os.utime(old_jmp, (old_mtime, old_mtime))

    # 3) Fresh standalone run (1h old): must be retained when keep_h=24.0
    fresh_standalone = tmp_path / "m6_fresh_standalone_s3"
    fresh_standalone.mkdir()
    fresh_sh = fresh_standalone / "run.sh"
    fresh_sh.write_text("python3 scripts/train_m6.py --out /tmp/fresh\n", encoding="utf-8")
    fresh_mp = fresh_standalone / "metrics.jsonl"
    fresh_mp.write_text(json.dumps({"step": 80, "op_cost": 35.0}) + "\n", encoding="utf-8")
    os.utime(fresh_sh, (fresh_mtime, fresh_mtime))
    os.utime(fresh_mp, (fresh_mtime, fresh_mtime))

    # 4) Old metrics.jsonl but recent exit file (1h old): must be retained when keep_h=24.0
    recent_exit = tmp_path / "m6_recent_exit_s4"
    recent_exit.mkdir()
    re_sh = recent_exit / "run.sh"
    re_sh.write_text("python3 scripts/train_m6.py --out /tmp/recent_exit\n", encoding="utf-8")
    re_mp = recent_exit / "metrics.jsonl"
    re_mp.write_text(json.dumps({"step": 100, "op_cost": 33.0}) + "\n", encoding="utf-8")
    re_ex = recent_exit / "exit"
    re_ex.write_text(json.dumps({"code": 0, "time": fresh_mtime}), encoding="utf-8")
    os.utime(re_sh, (old_mtime, old_mtime))
    os.utime(re_mp, (old_mtime, old_mtime))
    os.utime(re_ex, (fresh_mtime, fresh_mtime))

    # Filtered probe (keep_h=24.0) keeps only the 2 active/recent runs.
    filtered_script = ts._worker_probe_script(runs_roots=[str(tmp_path)], keep_h=24.0)
    p_filt = subprocess.run(["bash", "-s"], input=filtered_script, text=True, capture_output=True, check=True)
    filt_data = json.loads(p_filt.stdout.strip().splitlines()[-1])
    assert filt_data["probe_keep_h"] == 24.0
    assert sorted(j["job"] for j in filt_data["jobs"]) == ["m6_fresh_standalone_s3", "m6_recent_exit_s4"]
    json.dumps(filt_data, allow_nan=False)

    # Unfiltered probe (keep_h=None and keep_h=0) retains all 4 runs.
    for kh in (None, 0):
        unfilt_script = ts._worker_probe_script(runs_roots=[str(tmp_path)], keep_h=kh)
        p_all = subprocess.run(["bash", "-s"], input=unfilt_script, text=True, capture_output=True, check=True)
        all_data = json.loads(p_all.stdout.strip().splitlines()[-1])
        assert all_data["probe_keep_h"] is None
        assert len(all_data["jobs"]) == 4

    # poll_worker passes Compression=yes, appends --keep for non-default keep_h, and passes keep_h to fallback script.
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="fallback")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"jobs":[]}\n', stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert ts.poll_worker("baolong", keep_h=12.0, now=now) == []
    assert len(calls) == 2
    assert "Compression=yes" in calls[0][0]
    assert "--worker-probe --keep 12" in calls[0][0][-1]
    assert "keep_h = 12.0" in (calls[1][1].get("input") or "")
