"""Comprehensive verification suite for AIO M.5 V5 PR-3b:
  1. End-to-end unified pipeline (`--stage all`: Stage 1a -> Stage 1b -> Stage 3a -> explicit Stage 3b)
     with mid-run `--stop-after` and seamless `--resume`, monotonic `ComputeLedger`, zero Stage 3b
     teacher calls, and pure-neural deploy verification (`load_m5_deploy_checkpoint` + `M5ControlV1Adapter`).
  2. `monitoring.train_status` parser compatibility on generated V5 output directories (strict RFC-8259
     JSON, non-empty train curve, exact per-unit 0-100 `bench_score` on `screen` + `full_720`,
     `safe_pct`, PR #627 `hold_window_split_line`, zero NaN).
  3. `scripts/train_m5_v5.py --v5-flagship` preset verification (`medium` = `25,649,796` params,
     `AIO M.5.26M.PureNeural`, `auto_lock_stage3b == False`, and explicit CLI flag overrides).
  4. Optional handback-consistent `search_at_fork(handback_consistent_eval=True)` aux step,
     already-withdrawn regime zero-teacher-call fast path, standalone `--stage 3b --init-from`,
     and mid-Stage-1 `--stop-after` / `--resume`.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1
from aio.m4.core_v5 import M5_SIZES, M5Config, M5Policy, M5TrainWrapper, m5_model_name, m5_model_size
from aio.m4.m5_controller import (
    M5ControlV1Adapter,
    load_m5_deploy_checkpoint,
)
from aio.m4.wiring_v1_bridge import (
    build_v1_events_from_wiring,
    build_v1_point_table_from_wiring,
)
from aio.m5_search import stage1_dagger as s1_mod
from aio.m5_search import v5_stage3_engine as s3_mod
from aio.m5_search.engine import SearchDistillConfig, SearchTicket, build_batch_for_search_ticket
from aio.m5_search.policy_init import FORBIDDEN_DEPLOY_KEY_SUBSTRINGS
from aio.m5_search.regime_withdrawal import make_regime_key
from aio.m5_search.stage1_dagger import Stage1DaggerConfig
from aio.m5_search.teacher_bank import (
    CausalTeacherBank,
    FrozenOmniPlanTeacher,
)
from aio.m5_search.v5_stage3_engine import (
    V5Stage3Config,
    V5Stage3Engine,
    run_v5_stage3,
    run_v5_unified_pipeline,
)
from hflash.core.step import observe as hflash_observe
from monitoring import train_status as ts

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cli_module():
    script_path = REPO_ROOT / "scripts" / "train_m5_v5.py"
    spec = importlib.util.spec_from_file_location("train_m5_v5_cli_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_omniplan_bank(seed: int = 5401) -> CausalTeacherBank:
    """Build a fast CPU CausalTeacherBank backed by an injected tiny AIOM2Net (zero network I/O)."""
    torch.manual_seed(seed)
    net = AIOM2Net(
        d=32,
        n_layers=2,
        n_heads=4,
        d_pair=8,
        n_plan_iters=2,
        window=32,
        lags=(1, 2, 4, 8),
        lag_bins=((1, 1), (2, 2), (3, 4), (5, 8)),
        max_lag=8,
        slew_coord_version=SLEW_COORD_CAPPED_V1,
    )
    net.eval()
    omni = FrozenOmniPlanTeacher.from_net(net, device="cpu", use_bf16=False)
    return CausalTeacherBank(
        omniplan=omni,
        device="cpu",
        use_bf16=False,
        seed=seed,
        oracle_prob=0.50,
        allow_partial_oracle=False,
        allow_download=False,
    )


def _assert_pure_neural_deploy_checkpoint(ckpt_path: Path) -> None:
    """Verify deploy checkpoint has zero forbidden keys and runs cleanly via M5ControlV1Adapter."""
    assert ckpt_path.is_file(), f"Missing deploy checkpoint: {ckpt_path}"
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for sd_key in ("policy_state_dict", "state_dict"):
        assert sd_key in raw
        sd = raw[sd_key]
        assert len(sd) > 0
        for k in sd.keys():
            lk = str(k).lower()
            for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
                assert frag not in lk, f"Forbidden key {k!r} (matched {frag!r}) in {ckpt_path.name}"

    pol, _meta = load_m5_deploy_checkpoint(ckpt_path, device="cpu")
    assert isinstance(pol, M5Policy)
    assert isinstance(pol.cfg, M5Config)

    # Verify live execution through M5ControlV1Adapter on a real wired Hflash plant
    wired_tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=True,
        batch_size=1,
        env_seed=10_556_010,
        wo_seed=20_556_010,
        search_seed=30_556_010,
    )
    w_batch, w_st, _ = build_batch_for_search_ticket(wired_tkt, steps=8, device="cpu")
    obs0_p = hflash_observe(w_batch, w_st, 0, units="physical", unpaired=False)
    pt = build_v1_point_table_from_wiring("v5_pr3b_deploy_test", w_batch, obs0_p, episode=0, units="physical")
    adapter = M5ControlV1Adapter.from_checkpoint(pt, ckpt_path, device="cpu", decision_mode="shadow")
    assert adapter.PRIVILEGED is False
    t0 = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)
    dt0_s = float(obs0_p["dt"].reshape(-1)[0].item())
    evs0 = build_v1_events_from_wiring(w_batch, obs0_p, w_st, episode=0, ts=t0, dt_s=dt0_s)
    adapter.ingest(evs0)
    dec0 = adapter.suggest(t0)
    assert isinstance(dec0, dict)
    assert dec0.get("interface_version") == "aio.control/v1"
    assert isinstance(dec0.get("moves"), dict) and len(dec0["moves"]) > 0
    for mv_v in dec0["moves"].values():
        val = mv_v["target"] if isinstance(mv_v, dict) and "target" in mv_v else mv_v
        if isinstance(val, (int, float)):
            assert math.isfinite(float(val))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert path.is_file(), f"Missing JSONL file: {path}"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


# ==============================================================================
# 1. End-to-End Unified Pipeline: Stage 1 -> Stage 3a -> Explicit Stage 3b + Resume
# ==============================================================================
def test_v5_end_to_end_stage1_to_stage3a_to_explicit_stage3b_resume(tmp_path: Path) -> None:
    """CPU `tiny` end-to-end test running `--stage all` (stage1a=2, stage1b=2, stage3a=2, stage3b=2),
    stopping mid-run (`--stop-after 5`) and resuming seamlessly (`--resume`)."""
    cli = _load_cli_module()
    out_dir = tmp_path / "m5_v5_e2e_run"

    common_args = [
        "--stage", "all",
        "--out", str(out_dir),
        "--size", "tiny",
        "--use-intent-memory",
        "--window", "32",
        "--patch", "8",
        "--refresh", "4",
        "--stage1a-iters", "2",
        "--stage1b-iters", "2",
        "--stage3a-iters", "2",
        "--stage3b-iters", "2",
        "--stage1-updates-per-iter", "1",
        "--ppo-epochs", "1",
        "--batch-size", "2",
        "--max-batch-24", "2",
        "--max-batch-48", "2",
        "--max-batch-mech", "2",
        "--max-batch-mech-heavy", "2",
        "--max-batch-comp", "2",
        "--max-batch-mother", "2",
        "--micro-batch", "4",
        "--micro-batch-48", "4",
        "--time-chunk", "16",
        "--time-chunk-48", "16",
        "--episode-steps", "16",
        "--max-prehistory", "4",
        "--groups", "2",
        "--probe-every", "1",
        "--probe-max-units", "2",
        "--probe-max-steps", "16",
        "--eval-every", "0",
        "--full-eval-every", "0",
        "--eval-suites", "dev-linear-12x5",
        "--eval-steps", "384",
        "--eval-n-scale", "0.5",
        "--save-every", "1",
        "--no-use-mother-graph",
        "--device", "cpu",
        "--seed", "5501",
    ]

    # --- Phase A: Run steps 1..5 (4 Stage 1 steps + 1 Stage 3a step) and stop cleanly ---
    bank_run1 = _make_tiny_omniplan_bank(seed=5501)
    res1 = cli.run_cli(common_args + ["--stop-after", "5"], teacher_bank=bank_run1)
    assert res1["completed_step"] == 5
    assert res1["stage"] == "3a"
    assert res1["force_teacher_free"] is False
    assert res1["stage3b_entered"] is False
    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "actor.pt").is_file()
    assert not (out_dir / "actor_stage3b_start.pt").exists()
    assert not (out_dir / "stage3b_entry_eval.json").exists()

    rows_part1 = _read_jsonl(out_dir / "metrics.jsonl")
    assert [int(r["step"]) for r in rows_part1] == [1, 2, 3, 4, 5]
    assert rows_part1[4]["stage"] == "3a"
    assert rows_part1[4]["force_teacher_free"] is False
    assert rows_part1[4]["teacher_calls_step"] >= 1
    step5_tea_h = float(rows_part1[4]["gpu_hours_teacher"])
    step5_tr_h = float(rows_part1[4]["gpu_hours_train"])
    assert step5_tea_h > 0.0
    assert step5_tr_h >= step5_tea_h

    # --- Phase B: Seamless `--resume` through step 6 (Stage 3a) -> Explicit Stage 3b (steps 7..8) ---
    bank_run2 = _make_tiny_omniplan_bank(seed=5501)
    res2 = cli.run_cli(common_args + ["--resume"], teacher_bank=bank_run2)
    assert res2["completed_step"] == 8
    assert res2["stage"] == "3b"
    assert res2["force_teacher_free"] is True
    assert res2["stage3b_entered"] is True
    assert (out_dir / "actor_stage3b_start.pt").is_file()
    assert (out_dir / "stage3b_entry_eval.json").is_file()

    # Check Stage 3b entry evaluation file is strict JSON with exact per-unit bench_score & safe_pct
    entry_eval_text = (out_dir / "stage3b_entry_eval.json").read_text(encoding="utf-8")
    assert "NaN" not in entry_eval_text and "Infinity" not in entry_eval_text
    entry_eval = json.loads(entry_eval_text)
    assert entry_eval["step"] == 6
    assert entry_eval["force_teacher_free"] is True
    assert entry_eval["dev_eval"]["bench_score"] is not None
    assert math.isfinite(float(entry_eval["dev_eval"]["bench_score"]))
    assert math.isfinite(float(entry_eval["dev_eval"]["safe_pct"]))

    # Verify full 8-step metrics.jsonl
    rows_all = _read_jsonl(out_dir / "metrics.jsonl")
    assert [int(r["step"]) for r in rows_all] == [1, 2, 3, 4, 5, 6, 7, 8]
    # Strict RFC-8259 check across all rows
    serialized = json.dumps(rows_all, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized

    # Stage 3a rows (steps 5 & 6) keep force_teacher_free == False
    s3a_rows = [r for r in rows_all if r.get("stage") == "3a"]
    assert [int(r["step"]) for r in s3a_rows] == [5, 6]
    for r in s3a_rows:
        assert r["force_teacher_free"] is False
        assert float(r["kickstart_alpha"]) > 0.0
        assert int(r["teacher_calls_step"]) >= 1

    # Stage 3b rows (steps 7 & 8) execute STRICTLY ZERO teacher calls & alpha == 0.0
    s3b_rows = [r for r in rows_all if r.get("stage") == "3b"]
    assert [int(r["step"]) for r in s3b_rows] == [7, 8]
    for r in s3b_rows:
        assert r["force_teacher_free"] is True
        assert int(r["teacher_calls_step"]) == 0
        assert float(r["kickstart_alpha"]) == 0.0
        assert float(r["kickstart_loss"]) == 0.0

    # ComputeLedger monotonicity across Stage 1 -> Stage 3a -> resume -> Stage 3b!
    prev_tea = 0.0
    prev_tr = 0.0
    for r in rows_all:
        gh_tea = float(r["gpu_hours_teacher"])
        gh_tr = float(r["gpu_hours_train"])
        assert gh_tea >= prev_tea - 1e-12, f"gpu_hours_teacher regressed at step {r['step']}: {gh_tea} < {prev_tea}"
        assert gh_tr >= prev_tr - 1e-12, f"gpu_hours_train regressed at step {r['step']}: {gh_tr} < {prev_tr}"
        assert gh_tr >= gh_tea - 1e-12, f"Teacher time dropped off-books at step {r['step']}"
        prev_tea = gh_tea
        prev_tr = gh_tr

    # Teacher hours strictly non-zero across resume AND strictly unchanged during Stage 3b!
    assert float(rows_all[5]["gpu_hours_teacher"]) >= step5_tea_h
    assert float(rows_all[6]["gpu_hours_teacher"]) == pytest.approx(float(rows_all[5]["gpu_hours_teacher"]), abs=1e-12)
    assert float(rows_all[7]["gpu_hours_teacher"]) == pytest.approx(float(rows_all[5]["gpu_hours_teacher"]), abs=1e-12)
    assert float(rows_all[7]["gpu_hours_train"]) > float(rows_all[5]["gpu_hours_train"])

    # Verify all exported deploy checkpoints are 100% pure-neural and load into M5ControlV1Adapter
    for ck_name in ("actor.pt", "best_actor.pt", "actor_stage3b_start.pt"):
        _assert_pure_neural_deploy_checkpoint(out_dir / ck_name)


# ==============================================================================
# 2. `monitoring.train_status` Parser Compatibility
# ==============================================================================
def test_v5_train_status_parser_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `monitoring.train_status` parses a generated V5 output directory cleanly with
    strict RFC-8259 JSON, non-empty train curve, exact per-unit `bench_score` (`screen` +
    `full_720`), `safe_pct`, PR #627 `hold_window_split`, and zero NaN."""
    assert ts._is_train_cmd(["python3", "scripts/train_m5_v5.py", "--v5-flagship", "--out", "runs/m5_v5"]) is True
    assert ts._is_m5_cmd(["python3", "scripts/train_m5_v5.py", "--v5-flagship"]) is True
    assert ts._is_m5_cmd(["python3", "-m", "scripts.train_m5_v5", "--stage", "all"]) is True

    # Build a Colab-style job directory whose `run/` is populated by V5Stage3Engine directly
    colab_root = tmp_path / "colab_runs"
    job_dir = colab_root / "m5_v5_tiny_s5502"
    run_dir = job_dir / "run"
    run_dir.mkdir(parents=True)

    cfg = V5Stage3Config(
        out_dir=str(run_dir),
        size="tiny",
        use_intent_memory=True,
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=1,
        stage3b_iters=1,
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        micro_batch=4,
        micro_batch_48=4,
        time_chunk=16,
        time_chunk_48=16,
        episode_steps=16,
        max_prehistory=0,
        groups=2,
        ppo_epochs=1,
        probe_every=1,
        probe_max_units=2,
        probe_max_steps=16,
        eval_every=1,
        eval_steps=384,
        eval_n_scale=0.5,
        eval_suites=("dev-linear-12x5",),
        full_eval_every=2,
        full_eval_steps=720,
        full_eval_n_scale=1.0,
        save_every=1,
        use_mother_graph=False,
        device="cpu",
        seed=5502,
    )
    res = run_v5_stage3(cfg, teacher_bank=_make_tiny_omniplan_bank(seed=5502))
    assert res["completed_step"] == 2
    assert (run_dir / "eval_full_720_step2.json").is_file()
    assert (run_dir / "best_full720.pt").is_file()
    _assert_pure_neural_deploy_checkpoint(run_dir / "best_full720.pt")

    # Verify eval_full_720_step2.json has exact per-unit bench_score, safe_pct, bench_refs & PR #627 split
    full_doc_txt = (run_dir / "eval_full_720_step2.json").read_text(encoding="utf-8")
    assert "NaN" not in full_doc_txt and "Infinity" not in full_doc_txt
    full_doc = json.loads(full_doc_txt)
    assert full_doc["dev_eval"]["bench_score"] is not None
    assert math.isfinite(float(full_doc["dev_eval"]["bench_score"]))
    assert math.isfinite(float(full_doc["dev_eval"]["safe_pct"]))
    assert isinstance(full_doc["dev_eval"].get("bench_refs"), dict)
    assert full_doc.get("hold_window_split_line") is not None
    assert "HoldSplit" in str(full_doc["hold_window_split_line"])

    # 1. Direct train_status curve parsers
    all_rows = ts._read_all_metrics(run_dir / "metrics.jsonl")
    train_pts = ts._downsample_train_metrics(all_rows)
    assert len(train_pts) == 2
    assert [p["step"] for p in train_pts] == [1, 2]
    assert all(p["op_cost"] is not None and math.isfinite(p["op_cost"]) for p in train_pts)

    eval_curve = ts._read_m5_eval_curve_from_dir(run_dir)
    modes_seen = {(p["step"], p["mode"]) for p in eval_curve}
    assert (1, "screen") in modes_seen
    assert (2, "screen") in modes_seen
    assert (2, "full_720") in modes_seen
    for pt in eval_curve:
        assert pt["bench_score"] is not None and math.isfinite(float(pt["bench_score"]))
        assert pt["safe_pct"] is not None and math.isfinite(float(pt["safe_pct"]))

    curves = ts.build_learning_curves(raw_metrics=all_rows, eval_points=eval_curve)
    assert curves is not None
    assert len(curves["train"]) == 2
    assert len(curves["eval"]) >= 3
    assert "NaN" not in json.dumps(curves, allow_nan=False)

    # 2. Full `ts.collect` pipeline on the V5 directory
    now = float(os.path.getmtime(run_dir / "metrics.jsonl")) + 10.0
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "name": "m5_v5_tiny_s5502",
                "cmd": ["python3", "scripts/train_m5_v5.py", "--out", "{run}", "--size", "tiny"],
                "starts": [{"time": now - 60.0, "gpu": "G4"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ts, "ROOT", colab_root)
    collected = ts.collect(now=now)
    payload_str = json.dumps(collected, allow_nan=False)
    assert "NaN" not in payload_str and "Infinity" not in payload_str
    assert len(collected["runs"]) == 1
    run_item = collected["runs"][0]
    assert run_item["trainer"] == "m5"
    assert run_item["rows"] == 2
    assert run_item["bench_score_mode"] == "full_720"
    assert run_item["bench_score"] == pytest.approx(round(float(full_doc["dev_eval"]["bench_score"]), 2), abs=1e-2)
    assert run_item["safe_pct"] is not None and math.isfinite(float(run_item["safe_pct"]))
    assert len(run_item["curves"]["train"]) == 2
    assert len(run_item["curves"]["eval"]) >= 3

    # 3. Standalone worker probe script parsing on the V5 directory
    worker_root = tmp_path / "worker_runs"
    worker_root.mkdir(parents=True, exist_ok=True)
    worker_run = worker_root / "m5_v5_standalone"
    worker_run.symlink_to(run_dir)
    probe_script = ts._worker_probe_script(runs_roots=[str(worker_root)])
    proc = subprocess.run(["bash", "-s"], input=probe_script, text=True, capture_output=True, check=True)
    worker_payload = json.loads(proc.stdout.strip().splitlines()[-1])
    by_job = {j["job"]: j for j in worker_payload["jobs"]}
    assert "m5_v5_standalone" in by_job
    w_item = ts._worker_run_status("guomao", by_job["m5_v5_standalone"], keep_h=24.0, now=now)
    assert w_item is not None
    assert w_item["trainer"] == "m5"
    assert w_item["bench_score"] == pytest.approx(round(float(full_doc["dev_eval"]["bench_score"]), 2), abs=1e-2)
    assert "NaN" not in json.dumps(w_item, allow_nan=False)


# ==============================================================================
# 3. `scripts/train_m5_v5.py --v5-flagship` Preset Verification
# ==============================================================================
def test_v5_cli_flagship_preset() -> None:
    """Verify `scripts/train_m5_v5.py --v5-flagship` builds V5.1 clean `medium` (`21,419,164` params,
    `AIO M.5.21M.PureNeural`, `clean_readout=True`, `use_intent_memory=False`, `n_refine_steps=0`,
    high-throughput Stage 1 batches=96, `filter_teacher_vs_hold=True`, `smooth_alpha_ceiling=True`,
    `auto_lock_stage3b=False`), while preserving exact legacy `25,649,796` params via overrides."""
    cli = _load_cli_module()
    ap = cli.build_arg_parser()

    args_flag = ap.parse_args(["--v5-flagship"])
    stage, s1_cfg, s3_cfg = cli.build_v5_configs_from_args(args_flag)
    assert stage == "all"
    assert s1_cfg is not None
    assert s3_cfg is not None

    m5_cfg_s1 = s1_cfg.to_m5_config()
    m5_cfg_s3 = s3_cfg.to_m5_config()
    assert m5_cfg_s1 == m5_cfg_s3
    assert m5_cfg_s3.size == "medium"
    assert m5_cfg_s3.temporal_mode == "gated_linear"
    assert m5_cfg_s3.pair_mem_mode == "learned_gated"
    assert m5_cfg_s3.clean_readout is True
    assert m5_cfg_s3.use_intent_memory is False
    assert m5_cfg_s3.dims[-1] == 0
    assert m5_model_size(m5_cfg_s3) == 21_419_164
    assert m5_model_name(m5_cfg_s3) == "AIO M.5.21M.PureNeural"

    assert s1_cfg.bf16 is True and s3_cfg.bf16 is True
    assert s1_cfg.grad_ckpt is False and s3_cfg.grad_ckpt is False
    assert s1_cfg.stage1a_iters == 80
    assert s1_cfg.stage1b_iters == 80
    assert s1_cfg.batch_size == 96 and s3_cfg.batch_size == 32
    assert s1_cfg.filter_teacher_vs_hold is True
    assert s3_cfg.smooth_alpha_ceiling is True
    assert s3_cfg.late_warmup_choices == (0, 96, 224, 352)
    assert s3_cfg.stage3a_iters == 180
    assert s3_cfg.stage3b_iters == 100
    assert s3_cfg.effective_stage3b_start_iter == 180
    assert s3_cfg.total_planned_steps == 440
    assert s1_cfg.eval_every == 25 and s3_cfg.eval_every == 25
    # Issue #591 Comment #19: --v5-flagship places exact 4 full_720 evals at stage handoffs (80, 160, 340, 440)
    assert s1_cfg.full_eval_every == 0 and s3_cfg.full_eval_every == 0
    assert s1_cfg.full_eval_milestones == (80, 160, 340, 440)
    assert s3_cfg.full_eval_milestones == (80, 160, 340, 440)
    assert s1_cfg.compile_omniplan_step is True and s3_cfg.compile_omniplan_step is True
    assert s1_cfg.fast_fp32_clip is True and s3_cfg.fast_fp32_clip is True
    assert s1_cfg.env_prefetch is True and s3_cfg.env_prefetch is True
    # Strict Comment #18 default: NEVER auto-lock global Stage 3b prematurely!
    assert s3_cfg.auto_lock_stage3b is False
    assert s3_cfg.to_withdrawal_config().auto_lock_stage3b is False

    # Verify legacy path remains 100% preserved via --no-clean-readout --use-intent-memory!
    args_leg = ap.parse_args(["--v5-flagship", "--no-clean-readout", "--use-intent-memory"])
    _, _, s3_leg = cli.build_v5_configs_from_args(args_leg)
    assert s3_leg is not None
    assert m5_model_size(s3_leg.to_m5_config()) == 25_649_796
    assert m5_model_name(s3_leg.to_m5_config()) == "AIO M.5.26M.PureNeural"

    # Verify explicit CLI flags override --v5-flagship cleanly
    args_over = ap.parse_args(
        [
            "--v5-flagship",
            "--size", "small",
            "--stage3b-iters", "50",
            "--no-bf16",
            "--grad-ckpt",
            "--beta-search", "0.0",
            "--no-full-eval-at-handoffs",
            "--no-compile-omniplan-step",
            "--no-fast-fp32-clip",
            "--no-env-prefetch",
            "--no-filter-teacher-vs-hold",
            "--no-smooth-alpha-ceiling",
            "--stage1-batch-size", "48",
            "--late-warmup-choices", "0,64",
            "--min-stage1-full720-score", "55.0",
        ]
    )
    _st2, s1_over, s3_over = cli.build_v5_configs_from_args(args_over)
    assert s1_over is not None and s3_over is not None
    assert s1_over.size == "small" and s3_over.size == "small"
    assert s1_over.batch_size == 48 and s3_over.batch_size == 32
    assert s1_over.filter_teacher_vs_hold is False
    assert s3_over.smooth_alpha_ceiling is False
    assert s3_over.late_warmup_choices == (0, 64)
    assert s3_over.min_stage1_full720_score == pytest.approx(55.0)
    assert s3_over.stage3a_iters == 180
    assert s3_over.stage3b_iters == 50
    assert s3_over.bf16 is False
    assert s3_over.grad_ckpt is True
    assert s3_over.beta_search == 0.0
    assert s3_over.auto_lock_stage3b is False
    assert s1_over.full_eval_every == 100 and s3_over.full_eval_every == 100
    assert s1_over.full_eval_milestones == () and s3_over.full_eval_milestones == ()
    assert s1_over.compile_omniplan_step is False and s3_over.compile_omniplan_step is False
    assert s1_over.fast_fp32_clip is False and s3_over.fast_fp32_clip is False
    assert s1_over.env_prefetch is False and s3_over.env_prefetch is False


def test_v5_xl100m_preset_meta_params_and_flagship_cli() -> None:
    """Verify Issue #591 Comment #34 `xl100m` scaling preset: exact `M5_SIZES` entry (leaving
    `tiny/small/medium/large` untouched), meta-device Actor (~100.61M) & Critic (~2.11M) counts,
    and `--v5-flagship --size xl100m` CLI resolution."""
    assert M5_SIZES["tiny"] == (104, 48, 1, 1, 2, 4, 16, 2)
    assert M5_SIZES["small"] == (272, 128, 2, 2, 2, 8, 32, 2)
    assert M5_SIZES["medium"] == (448, 192, 3, 3, 2, 7, 32, 2)
    assert M5_SIZES["large"] == (640, 256, 4, 4, 2, 10, 48, 2)
    assert M5_SIZES["xl100m"] == (1024, 192, 3, 3, 2, 16, 32, 2)

    cfg_xl = M5Config(
        size="xl100m",
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=False,
        clean_readout=True,
        n_refine_steps=0,
    )
    with torch.device("meta"):
        wrap = M5TrainWrapper(cfg_xl, priv_dim=16, use_critic=True)
    n_actor = sum(p.numel() for p in wrap.policy.parameters())
    assert wrap.critic is not None
    n_critic = sum(p.numel() for p in wrap.critic.parameters())

    assert n_actor == m5_model_size(cfg_xl) == 100_610_812
    assert 100_000_000 <= n_actor <= 101_500_000
    assert n_critic == 2_113_537
    assert 2_050_000 <= n_critic <= 2_180_000
    assert m5_model_name(cfg_xl) == "AIO M.5.101M.PureNeural"

    cli = _load_cli_module()
    ap = cli.build_arg_parser()
    stage, s1_xl, s3_xl = cli.build_v5_configs_from_args(ap.parse_args(["--v5-flagship", "--size", "xl100m"]))
    assert stage == "all"
    assert s1_xl is not None and s3_xl is not None
    assert s1_xl.to_m5_config() == s3_xl.to_m5_config()
    m5_xl = s3_xl.to_m5_config()
    assert m5_xl.size == "xl100m"
    assert m5_xl.dims == (1024, 192, 3, 3, 2, 16, 32, 0)
    assert m5_xl.clean_readout is True
    assert m5_xl.use_intent_memory is False
    assert m5_xl.temporal_mode == "gated_linear"
    assert m5_xl.pair_mem_mode == "learned_gated"
    assert m5_model_size(m5_xl) == 100_610_812
    assert m5_model_name(m5_xl) == "AIO M.5.101M.PureNeural"


def test_v5_cli_stage1_interleave_and_dynamic_handoff_milestones() -> None:
    """Verify `--stage1-interleave-1a-every` CLI wiring & validation, plus dynamic
    `--full-eval-at-handoffs` milestones for non-default `stage1a/1b` schedules."""
    cli = _load_cli_module()
    ap = cli.build_arg_parser()

    # Default & --v5-flagship keep interleave_1a_every == 0 (backward-compatible)
    _, s1_def, _ = cli.build_v5_configs_from_args(ap.parse_args([]))
    assert s1_def is not None and s1_def.interleave_1a_every == 0

    _, s1_flag, _ = cli.build_v5_configs_from_args(ap.parse_args(["--v5-flagship"]))
    assert s1_flag is not None and s1_flag.interleave_1a_every == 0

    # Explicit --stage1-interleave-1a-every + non-default Stage 1a/1b lengths with --v5-flagship
    _, s1_dyn, s3_dyn = cli.build_v5_configs_from_args(
        ap.parse_args(
            [
                "--v5-flagship",
                "--stage1a-iters", "24",
                "--stage1b-iters", "216",
                "--stage3a-iters", "140",
                "--stage3b-iters", "100",
                "--stage1-interleave-1a-every", "3",
            ]
        )
    )
    assert s1_dyn is not None and s3_dyn is not None
    assert s1_dyn.interleave_1a_every == 3
    assert s1_dyn.full_eval_every == 0 and s3_dyn.full_eval_every == 0
    assert s1_dyn.full_eval_milestones == (24, 240, 380, 480)
    assert s3_dyn.full_eval_milestones == (24, 240, 380, 480)
    assert s3_dyn.total_planned_steps == 480

    # Non-flagship explicit --full-eval-at-handoffs on both --stage all and --stage 1
    _, s1_all, s3_all = cli.build_v5_configs_from_args(
        ap.parse_args(
            [
                "--stage", "all",
                "--stage1a-iters", "24",
                "--stage1b-iters", "216",
                "--stage3a-iters", "140",
                "--stage3b-iters", "100",
                "--full-eval-at-handoffs",
                "--stage1-interleave-1a-every", "4",
            ]
        )
    )
    assert s1_all is not None and s3_all is not None
    assert s1_all.interleave_1a_every == 4
    assert s1_all.full_eval_milestones == (24, 240, 380, 480)
    assert s3_all.full_eval_milestones == (24, 240, 380, 480)

    _, s1_only, s3_only = cli.build_v5_configs_from_args(
        ap.parse_args(
            [
                "--stage", "1",
                "--stage1a-iters", "24",
                "--stage1b-iters", "216",
                "--full-eval-at-handoffs",
                "--stage1-interleave-1a-every", "3",
            ]
        )
    )
    assert s1_only is not None and s3_only is None
    assert s1_only.interleave_1a_every == 3
    assert s1_only.full_eval_milestones == (24, 240)

    # Reject negative --stage1-interleave-1a-every
    with pytest.raises(ValueError, match="interleave_1a_every"):
        cli.build_v5_configs_from_args(ap.parse_args(["--stage1-interleave-1a-every", "-1"]))


# ==============================================================================
# 4. Handback Search Aux Step, Withdrawn Zero-Teacher Fast Path & Stage 3b Standalone
# ==============================================================================
def test_v5_stage3_handback_search_withdrawn_regime_and_stage3b_standalone(tmp_path: Path) -> None:
    """Verify:
      (a) Optional `beta_search > 0` runs `search_at_fork(handback_consistent_eval=True)` during
          both Stage 3a (with teacher candidates when alpha > 0) and Stage 3b (zero teacher calls!).
      (b) Already-withdrawn regime during Stage 3a (`alpha_r == 0.0`, non-audit iter) runs with
          ZERO teacher calls (`teacher_calls_step == 0`).
      (c) Standalone `--stage 3b --init-from <actor.pt>` NEVER loads teachers and runs strictly
          teacher-free (`teacher_calls_step == 0`, `force_teacher_free == True`).
    """
    # Fixed deterministic 12x5 ticket sampler so we can test an already-withdrawn regime cleanly
    def _fixed_12x5_sampler(iter_idx: int, tcfg: SearchDistillConfig) -> SearchTicket:
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_linear",
            domain_draw_idx=int(iter_idx),
            family="standard_v2",
            shape="12x5",
            dims=(12, 5, 2, 2),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=0,
            prehistory_mode="cold_start",
            quiet=False,
            use_work_order=False,
            batch_size=2,
            env_seed=10_555_000 + int(iter_idx) * 13,
            wo_seed=20_555_000 + int(iter_idx) * 17,
            search_seed=30_555_000 + int(iter_idx) * 19,
        )

    # (a) Handback-consistent search in Stage 3a -> Stage 3b
    out_hb = tmp_path / "m5_v5_hb"
    cfg_hb = V5Stage3Config(
        out_dir=str(out_hb),
        size="tiny",
        use_intent_memory=True,
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=1,
        stage3b_iters=1,
        batch_size=2,
        micro_batch=4,
        time_chunk=16,
        episode_steps=16,
        max_prehistory=0,
        groups=2,
        ppo_epochs=1,
        probe_every=0,
        beta_search=0.10,
        handback_search_every=1,
        handback_search_units=2,
        handback_search_candidates=8,
        handback_search_horizon=12,
        eval_every=0,
        full_eval_every=0,
        eval_suites=("dev-linear-12x5",),
        eval_steps=384,
        eval_n_scale=0.5,
        save_every=1,
        device="cpu",
        seed=5503,
    )
    eng_hb = V5Stage3Engine(
        cfg_hb,
        teacher_bank=_make_tiny_omniplan_bank(seed=5503),
        ticket_sampler=_fixed_12x5_sampler,
        batch_builder=build_batch_for_search_ticket,
    )
    res_hb = eng_hb.train()
    assert res_hb["completed_step"] == 2
    assert eng_hb.teacher_bank is None
    assert eng_hb.ledger.t_fork_search_s > 0.0
    hb_rows = _read_jsonl(out_hb / "metrics.jsonl")
    assert hb_rows[0]["stage"] == "3a" and int(hb_rows[0]["teacher_calls_step"]) == 1
    assert hb_rows[1]["stage"] == "3b" and int(hb_rows[1]["teacher_calls_step"]) == 0
    assert hb_rows[1]["force_teacher_free"] is True

    # (b) Already-withdrawn regime in Stage 3a executes ZERO teacher calls (non-audit step)
    out_wd = tmp_path / "m5_v5_withdrawn"
    cfg_wd = V5Stage3Config(
        out_dir=str(out_wd),
        size="tiny",
        use_intent_memory=True,
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=1,
        stage3b_iters=0,
        batch_size=2,
        micro_batch=4,
        time_chunk=16,
        episode_steps=16,
        max_prehistory=0,
        groups=2,
        ppo_epochs=1,
        probe_every=1,
        probe_withdrawn_audit_every=16,
        beta_search=0.0,
        eval_every=0,
        full_eval_every=0,
        save_every=1,
        device="cpu",
        seed=5504,
    )
    eng_wd = V5Stage3Engine(
        cfg_wd,
        teacher_bank=_make_tiny_omniplan_bank(seed=5504),
        ticket_sampler=_fixed_12x5_sampler,
        batch_builder=build_batch_for_search_ticket,
    )
    # Pre-withdraw the 12x5 unwired full-prior regime via synthetic winning CRN probes
    reg_12x5 = make_regime_key("hflash_linear", "12x5", False, prior_mode="full")
    for _ in range(10):
        eng_wd.tracker.record_probe(
            reg_12x5,
            stu_loss=[0.1, 0.1],
            tea_loss=[1.0, 1.0],
            stu_safe=[True, True],
            tea_safe=[True, True],
        )
    assert eng_wd.tracker.get_alpha(reg_12x5) == 0.0
    assert eng_wd.tracker.force_teacher_free is False  # Comment #18: auto_lock_stage3b == False!

    res_wd = eng_wd.train()
    assert res_wd["completed_step"] == 1
    wd_rows = _read_jsonl(out_wd / "metrics.jsonl")
    assert wd_rows[0]["stage"] == "3a"
    assert wd_rows[0]["force_teacher_free"] is False
    assert float(wd_rows[0]["kickstart_alpha"]) == 0.0
    assert int(wd_rows[0]["teacher_calls_step"]) == 0
    assert eng_wd.ledger.t_teacher_s == 0.0

    # (c) Standalone `--stage 3b --init-from <actor.pt>` NEVER touches teachers
    cli = _load_cli_module()
    out_3b = tmp_path / "m5_v5_stage3b_only"
    res_3b = cli.run_cli(
        [
            "--stage", "3b",
            "--out", str(out_3b),
            "--init-from", str(out_hb / "actor.pt"),
            "--size", "tiny",
            "--use-intent-memory",
            "--window", "32",
            "--patch", "8",
            "--refresh", "4",
            "--stage3b-iters", "2",
            "--batch-size", "2",
            "--max-batch-24", "2",
            "--max-batch-48", "2",
            "--max-batch-mech", "2",
            "--max-batch-mech-heavy", "2",
            "--max-batch-comp", "2",
            "--max-batch-mother", "2",
            "--micro-batch", "4",
            "--micro-batch-48", "4",
            "--time-chunk", "16",
            "--time-chunk-48", "16",
            "--episode-steps", "16",
            "--max-prehistory", "0",
            "--groups", "2",
            "--ppo-epochs", "1",
            "--eval-every", "0",
            "--full-eval-every", "0",
            "--eval-suites", "dev-linear-12x5",
            "--eval-steps", "384",
            "--eval-n-scale", "0.5",
            "--save-every", "1",
            "--no-use-mother-graph",
            "--device", "cpu",
            "--seed", "5505",
        ]
    )
    assert res_3b["completed_step"] == 2
    assert res_3b["force_teacher_free"] is True
    rows_3b = _read_jsonl(out_3b / "metrics.jsonl")
    assert len(rows_3b) == 2
    assert all(r["stage"] == "3b" and int(r["teacher_calls_step"]) == 0 and r["force_teacher_free"] is True for r in rows_3b)
    assert float(res_3b["compute_ledger"]["gpu_hours_teacher"]) == 0.0
    _assert_pure_neural_deploy_checkpoint(out_3b / "actor.pt")
    _assert_pure_neural_deploy_checkpoint(out_3b / "actor_stage3b_start.pt")

    # (d) Mid-Stage-1 `--stop-after 1` -> `--resume` completes Stage 1 -> Stage 3a -> Stage 3b
    out_mid1 = tmp_path / "m5_v5_mid_stage1"
    mid1_args = [
        "--stage", "all",
        "--out", str(out_mid1),
        "--size", "tiny",
        "--use-intent-memory",
        "--window", "32",
        "--patch", "8",
        "--refresh", "4",
        "--stage1a-iters", "1",
        "--stage1b-iters", "1",
        "--stage3a-iters", "1",
        "--stage3b-iters", "1",
        "--stage1-updates-per-iter", "1",
        "--ppo-epochs", "1",
        "--batch-size", "2",
        "--max-batch-24", "2",
        "--max-batch-48", "2",
        "--max-batch-mech", "2",
        "--max-batch-mech-heavy", "2",
        "--max-batch-comp", "2",
        "--max-batch-mother", "2",
        "--micro-batch", "4",
        "--micro-batch-48", "4",
        "--time-chunk", "16",
        "--time-chunk-48", "16",
        "--episode-steps", "16",
        "--max-prehistory", "0",
        "--groups", "2",
        "--probe-every", "0",
        "--eval-every", "0",
        "--full-eval-every", "0",
        "--eval-suites", "dev-linear-12x5",
        "--eval-steps", "384",
        "--eval-n-scale", "0.5",
        "--save-every", "1",
        "--no-use-mother-graph",
        "--device", "cpu",
        "--seed", "5506",
    ]
    r_m1 = cli.run_cli(mid1_args + ["--stop-after", "1"], teacher_bank=_make_tiny_omniplan_bank(seed=5506))
    assert r_m1["completed_step"] == 1
    assert r_m1["stage"] == "1"
    r_m2 = cli.run_cli(mid1_args + ["--resume"], teacher_bank=_make_tiny_omniplan_bank(seed=5506))
    assert r_m2["completed_step"] == 4
    assert r_m2["stage"] == "3b"
    assert r_m2["force_teacher_free"] is True
    m_rows = _read_jsonl(out_mid1 / "metrics.jsonl")
    assert [int(r["step"]) for r in m_rows] == [1, 2, 3, 4]
    assert int(m_rows[3]["teacher_calls_step"]) == 0
    _assert_pure_neural_deploy_checkpoint(out_mid1 / "actor.pt")


# ==============================================================================
# 5. Stage 1 -> Stage 3 `init_best` Metric Handoff Preservation (Issue #591 #29)
# ==============================================================================
def test_v5_stage1_to_stage3_init_best_metric_preserves_best_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both Stage 1 -> Stage 3 handoff paths (in-memory & boundary `--resume`) pass
    `best_score_metric == "bench_0_100"` and `best_full720_metric == "bench_0_100"` into
    `V5Stage3Engine` so a worse first Stage 3 eval (e.g. +10.0 vs Stage 1's +45.0) NEVER resets
    `best_dev_score` / `best_full720_score` and NEVER overwrites `best_actor.pt` or
    `best_full720.pt`, while a genuinely better later Stage 3 eval (+60.0) DOES update them.
    """
    score_box: dict[str, float] = {"stage1": 45.0, "stage3": 10.0}

    def _make_mock_eval(key: str):
        def _mock_eval(*_a, **kw) -> dict[str, Any]:
            sc = float(score_box[key])
            return {
                "bench_score": sc,
                "dev_score": sc,
                "safe_pct": 100.0,
                "mean_safe_pct": 100.0,
                "mean_loss": 0.5,
                "mean_in_band_pct": 90.0,
                "steps": int(kw.get("steps", 384)),
                "n_scale": float(kw.get("n_scale", 1.0)),
                "full_report": None,
            }

        return _mock_eval

    monkeypatch.setattr(s1_mod, "run_m5_dev_eval", _make_mock_eval("stage1"))
    monkeypatch.setattr(s3_mod, "run_m5_dev_eval", _make_mock_eval("stage3"))

    def _make_cfgs(out_dir: Path, *, seed: int, stage3a_iters: int = 2) -> tuple[Stage1DaggerConfig, V5Stage3Config]:
        s1_cfg = Stage1DaggerConfig(
            out_dir=str(out_dir),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage1a_iters=1,
            stage1b_iters=0,
            batch_size=2,
            max_batch_24=2,
            max_batch_48=2,
            max_batch_mech=2,
            max_batch_mech_heavy=2,
            max_batch_comp=2,
            max_batch_mother=2,
            episode_steps=10,
            max_prehistory=0,
            updates_per_iter=1,
            use_mother_graph=False,
            eval_every=1,
            full_eval_every=0,
            full_eval_milestones=(1,),
            save_every=1,
            device="cpu",
            seed=seed,
        )
        s3_cfg = V5Stage3Config(
            out_dir=str(out_dir),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage3a_iters=stage3a_iters,
            stage3b_iters=0,
            late_warmup_choices=(0,),
            batch_size=2,
            max_batch_24=2,
            max_batch_48=2,
            max_batch_mech=2,
            max_batch_mech_heavy=2,
            max_batch_comp=2,
            max_batch_mother=2,
            micro_batch=4,
            micro_batch_48=4,
            time_chunk=10,
            time_chunk_48=10,
            episode_steps=10,
            max_prehistory=0,
            groups=2,
            ppo_epochs=1,
            probe_every=0,
            use_mother_graph=False,
            eval_every=1,
            full_eval_every=0,
            full_eval_milestones=(2, 3),
            save_every=1,
            device="cpu",
            seed=seed,
        )
        return s1_cfg, s3_cfg

    # --- (a) In-memory Stage 1 -> Stage 3 handoff ---
    out_mem = tmp_path / "handoff_in_memory"
    s1_mem, s3_mem = _make_cfgs(out_mem, seed=5911, stage3a_iters=2)
    s3_mem.stop_after = 2
    res_mem = run_v5_unified_pipeline(
        stage="all",
        stage1_cfg=s1_mem,
        stage3_cfg=s3_mem,
        teacher_bank=_make_tiny_omniplan_bank(seed=5911),
    )
    assert res_mem["completed_step"] == 2
    assert res_mem["best_step"] == 1
    assert res_mem["best_dev_score"] == pytest.approx(45.0)
    assert res_mem["best_full720_step"] == 1
    assert res_mem["best_full720_score"] == pytest.approx(45.0)

    best_actor_mem = torch.load(out_mem / "best_actor.pt", map_location="cpu", weights_only=True)
    best_full_mem = torch.load(out_mem / "best_full720.pt", map_location="cpu", weights_only=True)
    assert best_actor_mem["meta"]["stage"] == "m5_v5_stage1_dagger"
    assert int(best_actor_mem["meta"]["step"]) == 1
    assert best_full_mem["meta"]["stage"] == "m5_v5_stage1_dagger"
    assert int(best_full_mem["meta"]["step"]) == 1

    last_mem = torch.load(out_mem / "last.pt", map_location="cpu", weights_only=False)
    assert last_mem["best_score_metric"] == "bench_0_100"
    assert last_mem["best_full720_metric"] == "bench_0_100"
    assert float(last_mem["best_dev_score"]) == pytest.approx(45.0)
    assert float(last_mem["best_full720_score"]) == pytest.approx(45.0)

    # Confirm a genuinely better later Stage 3 eval (+60.0) DOES update best_actor.pt & best_full720.pt
    score_box["stage3"] = 60.0
    s1_mem_res, s3_mem_res = _make_cfgs(out_mem, seed=5911, stage3a_iters=2)
    s3_mem_res.resume = "AUTO"
    res_mem_better = run_v5_unified_pipeline(
        stage="all",
        stage1_cfg=s1_mem_res,
        stage3_cfg=s3_mem_res,
        teacher_bank=_make_tiny_omniplan_bank(seed=5911),
    )
    assert res_mem_better["completed_step"] == 3
    assert res_mem_better["best_step"] == 3
    assert res_mem_better["best_dev_score"] == pytest.approx(60.0)
    assert res_mem_better["best_full720_step"] == 3
    assert res_mem_better["best_full720_score"] == pytest.approx(60.0)
    best_actor_better = torch.load(out_mem / "best_actor.pt", map_location="cpu", weights_only=True)
    best_full_better = torch.load(out_mem / "best_full720.pt", map_location="cpu", weights_only=True)
    assert best_actor_better["meta"]["stage"] == "3a" and int(best_actor_better["meta"]["step"]) == 3
    assert best_full_better["meta"]["stage"] == "3a" and int(best_full_better["meta"]["step"]) == 3

    # --- (b) Boundary checkpoint `--resume` Stage 1 -> Stage 3 handoff ---
    score_box["stage1"] = 45.0
    score_box["stage3"] = 10.0
    out_ckpt = tmp_path / "handoff_boundary_resume"
    s1_b1, s3_b1 = _make_cfgs(out_ckpt, seed=5912, stage3a_iters=1)
    s3_b1.stop_after = 1
    res_s1 = run_v5_unified_pipeline(
        stage="all",
        stage1_cfg=s1_b1,
        stage3_cfg=s3_b1,
        teacher_bank=_make_tiny_omniplan_bank(seed=5912),
    )
    assert res_s1["stage"] == "1"
    assert res_s1["completed_step"] == 1
    s1_best_actor_bytes = (out_ckpt / "best_actor.pt").read_bytes()
    s1_best_full720_bytes = (out_ckpt / "best_full720.pt").read_bytes()

    s1_b2, s3_b2 = _make_cfgs(out_ckpt, seed=5912, stage3a_iters=1)
    s3_b2.resume = "AUTO"
    res_s3 = run_v5_unified_pipeline(
        stage="all",
        stage1_cfg=s1_b2,
        stage3_cfg=s3_b2,
        teacher_bank=_make_tiny_omniplan_bank(seed=5912),
    )
    assert res_s3["completed_step"] == 2
    assert res_s3["best_step"] == 1
    assert res_s3["best_dev_score"] == pytest.approx(45.0)
    assert res_s3["best_full720_step"] == 1
    assert res_s3["best_full720_score"] == pytest.approx(45.0)
    assert (out_ckpt / "best_actor.pt").read_bytes() == s1_best_actor_bytes
    assert (out_ckpt / "best_full720.pt").read_bytes() == s1_best_full720_bytes

    last_ckpt = torch.load(out_ckpt / "last.pt", map_location="cpu", weights_only=False)
    assert last_ckpt["best_score_metric"] == "bench_0_100"
    assert last_ckpt["best_full720_metric"] == "bench_0_100"
    assert float(last_ckpt["best_dev_score"]) == pytest.approx(45.0)
    assert float(last_ckpt["best_full720_score"]) == pytest.approx(45.0)
