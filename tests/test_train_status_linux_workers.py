"""Unit tests for native Linux SSH GPU worker telemetry (`--linux-workers`).

Covers:
1. Strict `ssh_alias:public_host_label:runs_root` parsing & public label sanitization.
2. MIG GPU `nvidia-smi` `[N/A]` / `[Not Supported]` handling with exact VRAM & `flagship_g4` tier.
3. Exact per-unit `full_720` `eval_history.jsonl` extraction, zero `.pt` file access, and skipping heavy
   `eval_full_720_step*.json` when `unit_scored_losses` is already present.
4. Parallel polling, timeout isolation, stale cache fallback, and zero leakage of SSH alias, IP,
   GCP project ID, username, remote paths, PR numbers, or commit SHAs.
"""
import json
import os
import re
import stat
import subprocess
import time

import pytest

from monitoring import train_status as ts


def _make_full720_unit_losses_and_expected():
    """Build deterministic valid `unit_scored_losses` against real `dev_bench_refs.json`."""
    refs = ts._load_dev_bench_refs()
    assert refs is not None, "aio/m4/dev_bench_refs.json must be present"
    full_suites = refs["modes"]["full_720"]["suites"]
    suites_payload = {}
    payload_shas = {}
    for sname, sref in full_suites.items():
        if not sref.get("normalizable", False):
            continue
        sha = sref.get("batch_sha256")
        if isinstance(sha, str) and sha:
            payload_shas[sname] = sha
        if isinstance(sref.get("arms"), dict):
            arm_out = {}
            for aname, aref in sref["arms"].items():
                if not aref.get("normalizable", False):
                    continue
                hl = aref["hold_losses"]
                ol = aref["oracle_losses"]
                # Midpoint loss -> ~50/100 score per unit
                arm_out[aname] = [0.5 * (float(h) + float(o)) for h, o in zip(hl, ol)]
            suites_payload[sname] = arm_out
        else:
            hl = sref["hold_losses"]
            ol = sref["oracle_losses"]
            suites_payload[sname] = [0.52 * float(h) + 0.48 * float(o) for h, o in zip(hl, ol)]
    unit_payload = {"suites": suites_payload, "steps": 720, "n_scale": 1.0, "batch_sha256": payload_shas}
    expected = ts._score_unit_losses_payload_stdlib(unit_payload, mode="full_720", refs=refs)
    assert expected is not None and 40.0 < expected < 60.0
    return unit_payload, expected


def _write_fake_nvidia_smi(bin_dir, *, gpu_line, apps_lines=""):
    script = bin_dir / "nvidia-smi"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"--query-compute-apps\"* ]]; then\n"
        f"  printf '%s\\n' {json.dumps(apps_lines)}\n"
        "else\n"
        f"  printf '%s\\n' {json.dumps(gpu_line)}\n"
        "fi\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_parse_linux_workers_sanitization_and_rejection():
    # Valid specs: single, multi-root, multi-host, omitted runs_root default, tuple, dict
    assert ts.parse_linux_workers("") == []
    assert ts.parse_linux_workers(None) == []
    assert ts.parse_linux_workers("private-ssh-box:blackwell-g4:/home/alice/runs") == [
        ("private-ssh-box", "blackwell-g4", ("/home/alice/runs",)),
    ]
    assert ts.parse_linux_workers(
        "private-ssh-box:blackwell-g4:/home/alice/runs;/mnt/runs, other-box:cloud-g4"
    ) == [
        ("private-ssh-box", "blackwell-g4", ("/home/alice/runs", "/mnt/runs")),
        ("other-box", "cloud-g4", ("~/runs",)),
    ]
    assert ts.parse_linux_workers([("private-ssh-box", "cloud-g4", "/srv/runs")]) == [
        ("private-ssh-box", "cloud-g4", ("/srv/runs",)),
    ]
    assert ts.parse_linux_workers(
        [{"ssh_alias": "private-ssh-box", "public_host": "blackwell-g4", "runs_roots": ["/srv/runs"]}]
    ) == [
        ("private-ssh-box", "blackwell-g4", ("/srv/runs",)),
    ]

    # Fail-closed rejection of unsafe or malformed specs
    bad_specs = [
        "private-ssh-box",                               # missing public label (never fall back to ssh_alias)
        ":blackwell-g4:/home/alice/runs",                # empty ssh_alias
        "private-ssh-box::/home/alice/runs",             # empty public label
        "private-ssh-box:198.51.100.42:/home/alice/runs",  # raw IPv4 as public label
        "private-ssh-box:alice@host:/home/alice/runs",   # user@host as public label
        "private-ssh-box:blackwell/g4:/home/alice/runs",  # path separator in label
        "private-ssh-box:blackwell g4:/home/alice/runs",  # whitespace in label
        "private-ssh-box:blackwell-g4:",                 # empty runs_root after colon
        "a:cloud-g4:/r1,b:cloud-g4:/r2",                 # duplicate public_host_label
    ]
    for spec in bad_specs:
        with pytest.raises(ValueError):
            ts.parse_linux_workers(spec)

    # Reject public_host_label collision with --workers
    with pytest.raises(ValueError):
        ts.collect(workers="guomao", linux_workers="ssh-a:guomao:/runs")


def test_mig_gpu_na_parsing_vram_and_flagship_tier(tmp_path):
    # 1. Exact MIG Blackwell nvidia-smi line with [N/A] util/power/temp and 27052/49152 MiB VRAM
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_fake_nvidia_smi(
        bin_dir,
        gpu_line="NVIDIA RTX Pro 6000 Blackwell DC-2-48Q, [N/A], [N/A], [N/A], 27052, 49152",
    )
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}")

    probe = ts._worker_probe_script(runs_roots=[str(runs_root)], keep_h=24.0)
    res = subprocess.run(["bash", "-s"], input=probe, text=True, capture_output=True, check=True, env=env)
    payload = json.loads(res.stdout.strip().splitlines()[-1])

    gpu_raw = payload["gpu"]
    assert gpu_raw["gpu_name"] == "NVIDIA RTX Pro 6000 Blackwell DC-2-48Q"
    assert gpu_raw["temp_c"] is None
    assert gpu_raw["power_w"] is None
    assert gpu_raw["util_pct"] is None
    assert gpu_raw["mem_used_mb"] == 27052.0
    assert gpu_raw["mem_total_mb"] == 49152.0

    hw = ts._normalize_hardware(gpu_raw, running=True, host="blackwell-g4")
    assert hw == {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
        "gpu_util_pct": None,
        "vram_used_gb": round(27052.0 / 1024.0, 2),
        "vram_total_gb": 48.0,
        "power_w": None,
        "temp_c": None,
        "host_tier": "flagship_g4",
    }

    # 2. Direct string [N/A] / [Not Supported] values inside heartbeat/gpu_info are cleanly stripped
    clean_gpu = ts._clean_gpu_dict({
        "gpu_name": "NVIDIA RTX Pro 6000 Blackwell DC-2-48Q",
        "util_pct": "[N/A]",
        "power_w": "[Not Supported]",
        "temp_c": "N/A",
        "mem_used_mb": "27052",
        "mem_total_mb": "49152",
    })
    assert clean_gpu == {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
        "mem_used_mb": 27052.0,
        "mem_total_mb": 49152.0,
    }

    # 3. Compute-apps fallback when MIG --query-gpu returns [N/A] for memory.used
    _write_fake_nvidia_smi(
        bin_dir,
        gpu_line="NVIDIA RTX Pro 6000 Blackwell DC-2-48Q, [N/A], [N/A], [N/A], [N/A], 49152",
        apps_lines="27048",
    )
    res2 = subprocess.run(["bash", "-s"], input=probe, text=True, capture_output=True, check=True, env=env)
    payload2 = json.loads(res2.stdout.strip().splitlines()[-1])
    assert payload2["gpu"]["mem_used_mb"] == 27048.0
    assert payload2["gpu"]["mem_total_mb"] == 49152.0

    # 4. Host-tier fallback classifies blackwell-g4 / cloud-g4 as flagship_g4 even if gpu_name is absent
    assert ts._classify_host_tier(gpu_name=None, host="blackwell-g4") == "flagship_g4"
    assert ts._classify_host_tier(gpu_name=None, host="cloud-g4") == "flagship_g4"
    assert ts._classify_host_tier(gpu_name=None, host="guomao") == "worker"
    assert ts._classify_host_tier(gpu_name="NVIDIA GeForce RTX 5090", host="blackwell-g4") == "worker"


def test_linux_worker_probe_exact_full720_zero_pt_touch_and_zero_secret_leakage(tmp_path, monkeypatch):
    now = 1_798_741_000.0
    monkeypatch.setattr(ts, "ROOT", tmp_path / "empty_colab_root")
    cache_path = tmp_path / "cache.json"

    # Mock remote filesystem mirroring /home/<user>/runs/m63_flagship250m_mainline_rloo_v2_ga4_s6219
    secret_ip = "198.51.100.42"
    secret_project = "synthetic-cloud-proj-000001"
    secret_alias = "private-cloud-ssh"
    secret_user = "alice"
    remote_runs = tmp_path / "home" / secret_user / "runs"
    run_dir = remote_runs / "m63_flagship250m_mainline_rloo_v2_ga4_s6219"
    run_dir.mkdir(parents=True)

    # Sensitive details placed inside config.json / run.sh to prove ZERO leakage into public JSON

    cfg = {
        "trainer": "m6_rloo_v2",
        "stage": "phase2",
        "phase2_algo": "rloo",
        "rl_mode": "rloo",
        "arch": "m6",
        "model_name": "AIO M.6.2.250M.ZeroKnob",
        "params": 249_775_266,
        "size": "flagship",
        "seed": 6219,
        "planned_total_steps": 100,
        "iters": 100,
        "train_cfg": {
            "out_dir": f"/home/{secret_user}/runs/m63_flagship250m_mainline_rloo_v2_ga4_s6219",
            "init_from": f"/home/{secret_user}/aio-models/soup_s6206_s6213_best.pt",
            "use_handover_curriculum": True,
            "steps": 100,
            "seed": 6219,
        },
        "init_meta": {
            "path": f"/home/{secret_user}/aio-models/soup_s6206_s6213_best.pt",
            "project_note": f"{secret_project} {secret_ip} {secret_alias}",
        },
    }
    (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (run_dir / "run.sh").write_text(
        f"#!/usr/bin/env bash\n"
        f"/home/{secret_user}/AIOGym2/.venv/bin/python -u scripts/train_m6_rloo_v2.py "
        f"--init-from /home/{secret_user}/aio-models/soup_s6206_s6213_best.pt "
        f"--out-dir {run_dir} --steps 100 --seed 6219\n",
        encoding="utf-8",
    )

    # Tiny metrics.jsonl (steps 1..12)
    metric_lines = []
    for st in range(1, 13):
        metric_lines.append(json.dumps({
            "step": st,
            "iter": st,
            "phase": "phase2",
            "phase2_algo": "rloo_v2",
            "elapsed_s": round(st * 130.0, 2),
            "ts": now - (12 - st) * 130.0 - 20.0,
            "step_s": 130.0,
            "t_row": 130.0,
            "op_cost": round(80.0 - 3.5 * st, 3),
            "loss_total": -0.002,
            "trip_rate": 0.0,
            "kl_ema": 0.0015,
            "grad_norm": 1.05,
        }))
    mp = run_dir / "metrics.jsonl"
    mp.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    os.utime(mp, (now - 15.0, now - 15.0))

    # Exact full_720 unit_scored_losses in eval_history.jsonl + best_full720_eval.json
    # Intentionally store an outdated scalar bench_score (12.34) to verify exact per-unit recomputation!
    unit_payload, expected_score = _make_full720_unit_losses_and_expected()
    ev_rec = {
        "step": 10,
        "mode": "full_720",
        "eval_mode": "full_720",
        "steps": 720,
        "n_scale": 1.0,
        "bench_score": 12.34,
        "dev_score": -2.415487,
        "safe_pct": 100.0,
        "mean_loss": 28.8226,
        "mean_in_band_pct": 70.57,
        "unit_scored_losses": unit_payload,
    }
    (run_dir / "eval_history.jsonl").write_text(json.dumps(ev_rec) + "\n", encoding="utf-8")
    (run_dir / "best_full720_eval.json").write_text(json.dumps(ev_rec), encoding="utf-8")
    (run_dir / "train.log").write_text(
        f"[m6 dev-full720 @ step 10] score={expected_score:.2f}/100 safe=100.0% (loss=28.823, ib=70.6%)\n",
        encoding="utf-8",
    )

    # Poison checkpoint files & heavy eval_full_720_step10.json: probe must NEVER read any of them
    pt_file = run_dir / "best_full720.pt"
    pt_file.write_bytes(b"FAKE_PT_BINARY" * 100)
    heavy_eval = run_dir / "eval_full_720_step10.json"
    heavy_eval.write_text("CORRUPT_IF_READ_{{{", encoding="utf-8")
    pt_file.chmod(0o000)
    heavy_eval.chmod(0o000)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_fake_nvidia_smi(
        bin_dir,
        gpu_line="NVIDIA RTX Pro 6000 Blackwell DC-2-48Q, [N/A], [N/A], [N/A], 27052, 49152",
    )
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}")

    ssh_calls = []
    real_run = subprocess.run

    def fake_subprocess_run(cmd, **kwargs):
        if isinstance(cmd, list) and cmd and cmd[0] == "ssh":
            ssh_calls.append((cmd, kwargs))
            # Execute the sent probe script locally against tmp_path (simulating remote Linux bash -s)
            assert cmd[-1] == "bash -s"
            assert "Compression=yes" in cmd
            assert secret_alias in cmd
            assert not any("wsl" in str(t) for t in cmd)
            out = real_run(
                ["bash", "-s"],
                input=kwargs["input"],
                text=True,
                capture_output=True,
                check=True,
                env=env,
            )
            # Mark run as actively running as if matched in /proc on remote Linux host
            data = json.loads(out.stdout.strip().splitlines()[-1])
            for j in data["jobs"]:
                j["running"] = True
                j["proc_started"] = now - 1600.0
                j["heartbeat"] = {"gpu": data["gpu"]}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(data) + "\n", stderr="")
        return real_run(cmd, **kwargs)

    try:
        monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

        def fake_wsl_poll(host, *, keep_h, now, timeout):
            return [{
                "name": "m6_worker_probe_s1",
                "job": f"{host}:m6_worker_probe_s1",
                "host": host,
                "state": "running",
                "rows": 25,
                "total": 200,
                "started": round(now - 500),
                "row_at": round(now - 10),
                "sync_time": round(now - 10),
                "trainer": "m6",
                "hardware": {
                    "gpu_name": "NVIDIA GeForce RTX 5090",
                    "vram_total_gb": 32.0,
                    "vram_used_gb": 18.0,
                    "gpu_util_pct": 94.0,
                    "host_tier": "worker",
                },
                "curves": {"train": [{"step": 25, "op_cost": 41.0, "op_ema": 43.0}], "eval": []},
            }]

        result = ts.collect(
            keep_h=24.0,
            now=now,
            workers="guomao,baolong",
            linux_workers=f"{secret_alias}:blackwell-g4:{remote_runs}",
            cache_path=cache_path,
            poll_fn=fake_wsl_poll,
        )
    finally:
        pt_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
        heavy_eval.chmod(stat.S_IRUSR | stat.S_IWUSR)

    assert len(ssh_calls) == 1
    assert result["source"] == "fleet"
    assert list(result["workers"].keys()) == ["guomao", "baolong", "blackwell-g4"]
    assert result["workers"]["blackwell-g4"]["ok"] is True
    assert result["workers"]["blackwell-g4"]["stale"] is False
    assert result["workers"]["blackwell-g4"]["runs"] == 1

    # Flagship Blackwell G4 run sorts FIRST ahead of worker runs
    assert result["runs"][0]["name"] == "m63_flagship250m_mainline_rloo_v2_ga4_s6219"
    s6219 = result["runs"][0]
    assert s6219["host"] == "blackwell-g4"
    assert s6219["job"] == "blackwell-g4:m63_flagship250m_mainline_rloo_v2_ga4_s6219"
    assert s6219["state"] == "running"
    assert s6219["rows"] == 12
    assert s6219["total"] == 100
    assert s6219["trainer"] == "m6"
    assert s6219["label"] == "AIO M.6.3.250M · Phase 2 Black-Box RL · seed 6219"
    assert s6219["label_zh"] == "AIO M.6.3.250M · 二阶段纯黑盒强化学习 · 种子 6219"
    assert s6219["bench_score"] == expected_score
    assert s6219["bench_score_mode"] == "full_720"
    assert s6219["safe_pct"] == 100.0
    assert s6219["dev_eval_step"] == 10
    assert s6219["hardware"] == {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
        "gpu_util_pct": None,
        "vram_used_gb": round(27052.0 / 1024.0, 2),
        "vram_total_gb": 48.0,
        "power_w": None,
        "temp_c": None,
        "host_tier": "flagship_g4",
    }
    assert s6219["gpu"] == {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
        "mem_used_mb": 27052.0,
        "mem_total_mb": 49152.0,
    }
    assert len(s6219["curves"]["train"]) == 12
    assert len(s6219["curves"]["eval"]) == 1
    assert s6219["curves"]["eval"][0]["mode"] == "full_720"
    assert s6219["curves"]["eval"][0]["bench_score"] == expected_score
    assert s6219["curves"]["eval"][0]["safe_pct"] == 100.0

    # Strict RFC-8259 JSON under budget + ZERO secret / PII / PR / SHA leakage
    compact = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert len(compact.encode("utf-8")) <= ts.PAYLOAD_BUDGET_BYTES
    cache_text = cache_path.read_text(encoding="utf-8")
    for blob_name, blob in (("train-status.json", compact), ("cache.json", cache_text)):
        low = blob.lower()
        for forbidden in (secret_ip, secret_project, secret_alias, secret_user, "/home/", ".pt", "soup_s6206"):
            assert forbidden.lower() not in low, f"Secret {forbidden!r} leaked into {blob_name}"
        assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", blob), f"IPv4 leaked into {blob_name}"
        assert not re.search(r"#\d{2,5}\b", blob), f"PR number leaked into {blob_name}"
        assert not re.search(r"\b[0-9a-f]{40}\b", blob), f"Commit SHA leaked into {blob_name}"


def test_linux_worker_parallel_collect_and_timeout_isolation_zero_leak(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "ROOT", tmp_path / "empty_colab_root")
    cache_path = tmp_path / "cache.json"
    now = 1_800_300_000.0

    cached_run = {
        "name": "m63_flagship250m_mainline_rloo_v2_ga4_s6219",
        "job": "blackwell-g4:m63_flagship250m_mainline_rloo_v2_ga4_s6219",
        "host": "blackwell-g4",
        "state": "running",
        "rows": 14,
        "total": 100,
        "started": round(now - 2000),
        "row_at": round(now - 30),
        "sync_time": round(now - 30),
        "trainer": "m6",
        "bench_score": 47.89,
        "bench_score_mode": "full_720",
        "safe_pct": 100.0,
        "hardware": {
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
            "gpu_util_pct": None,
            "vram_used_gb": 26.42,
            "vram_total_gb": 48.0,
            "power_w": None,
            "temp_c": None,
            "host_tier": "flagship_g4",
        },
        "curves": {
            "train": [{"step": 14, "op_cost": 41.2, "op_ema": 55.1}],
            "eval": [{"step": 10, "mode": "full_720", "bench_score": 47.89, "safe_pct": 100.0}],
        },
    }

    # 1. Seed cache via concurrent worker + linux-worker collection
    def slow_wsl(host, **kw):
        time.sleep(0.20)
        return []

    def slow_linux(ssh_alias, public_host, runs_roots, **kw):
        assert ssh_alias == "private-cloud-ssh"
        assert public_host == "blackwell-g4"
        assert runs_roots == ("/home/alice/runs",)
        time.sleep(0.20)
        return [cached_run]

    t0 = time.monotonic()
    seeded = ts.collect(
        now=now,
        workers="guomao,baolong",
        linux_workers="private-cloud-ssh:blackwell-g4:/home/alice/runs",
        cache_path=cache_path,
        poll_fn=slow_wsl,
        linux_poll_fn=slow_linux,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.50, f"Expected parallel polling (<0.50s), took {elapsed:.3f}s"
    assert seeded["workers"]["blackwell-g4"]["ok"] is True

    # 2. On SSH timeout containing sensitive command/host info, fallback exposes ONLY error class name
    def failing_linux(ssh_alias, public_host, runs_roots, **kw):
        raise subprocess.TimeoutExpired(
            cmd=["ssh", "alice@198.51.100.42", "private-cloud-ssh", "synthetic-cloud-proj-000001"],
            timeout=15,
        )

    res = ts.collect(
        now=now + 120,
        workers="guomao,baolong",
        linux_workers="private-cloud-ssh:blackwell-g4:/home/alice/runs",
        cache_path=cache_path,
        poll_fn=lambda host, **kw: [],
        linux_poll_fn=failing_linux,
    )
    meta = res["workers"]["blackwell-g4"]
    assert meta["ok"] is False
    assert meta["stale"] is True
    assert meta["error"] == "TimeoutExpired"
    assert meta["runs"] == 1
    assert res["runs"][0]["state"] == "quiet"
    assert res["runs"][0]["stale"] is True

    compact = json.dumps(res, ensure_ascii=False, allow_nan=False)
    for forbidden in ("private-cloud-ssh", "198.51.100.42", "synthetic-cloud-proj-000001", "alice", "/home/"):
        assert forbidden not in compact
