"""Regression & acceptance tests for #280: bit-exact resume vs explicit fork semantics."""
from __future__ import annotations

import json
import shutil
from collections import deque
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.dev_val import _state_dict_sha256
from aio.m2_env import OmniPathologyEnvFactory
from aio.m2_train import (
    _append_replay_dedup,
    _reconcile_jsonl_high_water,
    main as m2_train_main,
)


def _tiny_m3_args(
    out_dir: Path,
    *,
    max_iters: int,
    save_every: int = 1,
    prefetch_workers: int = 0,
    extra: list[str] | None = None,
) -> list[str]:
    argv = [
        "--arch", "m3",
        "--name", "AIO M.3.0M.Test280",
        "--out", str(out_dir),
        "--d", "24",
        "--layers", "1",
        "--heads", "2",
        "--d-pair", "8",
        "--plan-iters", "1",
        "--sizes", "12x5:0.60,4x2:0.40",
        "--batch-4", "2",
        "--batch-12", "2",
        "--batch-24", "2",
        "--batch-48", "2",
        "--mb-4", "2",
        "--mb-12", "2",
        "--mb-24", "2",
        "--mb-48", "2",
        "--tb-4", "2",
        "--tb-12", "2",
        "--tb-24", "2",
        "--tb-48", "2",
        "--mech-prob", "0.0",
        "--steps", "24",
        "--long-steps", "24",
        "--long-rollout-prob", "0.0",
        "--chunk-len", "24",
        "--n-forks", "1",
        "--fork-batch-4", "2",
        "--fork-batch-12", "2",
        "--fork-k", "3",
        "--fork-horizon", "12",
        "--fork-horizon-48", "12",
        "--tail-mask-steps", "2",
        "--warmup-iters", "1",
        "--tree-start-iter", "3",
        "--tree-every", "1",
        "--phase1-base-steps", "2",
        "--phase1-oracle-prob", "0.35",
        "--phase1-prbs-prob", "0.25",
        "--phase2-min-iter", "3",
        "--phase2-max-iter", "4",
        "--phase2-score-thresh", "999.0",
        "--base-steps", "2",
        "--rl-epochs", "1",
        "--replay-cap", "6",
        "--eval-every", "0",
        "--dev-val-every", "0",
        "--save-every", str(save_every),
        "--prefetch-workers", str(prefetch_workers),
        "--sim-device", "cpu",
        "--no-amp",
        "--opt", "adamw",
        "--seed", "20260317",
        "--cpu-threads", "1",
        "--max-iters", str(max_iters),
    ]
    if extra:
        argv.extend(extra)
    return argv


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_280_exact_resume_matches_continuous_across_phase_switch_and_prefetch(tmp_path: Path) -> None:
    """N+K continuous vs N exit + `--resume-mode exact` K with non-empty prefetch queue & P1->P2 switch."""
    torch.set_num_threads(1)

    cont_dir = tmp_path / "cont"
    split_dir = tmp_path / "split"

    # Continuous N+K = 6 iterations (P1 iters 1..3, P2 + Tree-RL iters 4..6)
    rc_c = m2_train_main(_tiny_m3_args(cont_dir, max_iters=6, save_every=1, prefetch_workers=2))
    assert rc_c == 0

    # Split: run N=3 with non-empty prefetch queue (maxsize=6 > remaining 0), exit, then exact-resume K=3
    rc_s1 = m2_train_main(_tiny_m3_args(split_dir, max_iters=3, save_every=1, prefetch_workers=2))
    assert rc_s1 == 0
    rc_s2 = m2_train_main(
        _tiny_m3_args(
            split_dir,
            max_iters=3,
            save_every=1,
            prefetch_workers=2,
            extra=["--resume", str(split_dir / "last.pt"), "--resume-mode", "exact"],
        )
    )
    assert rc_s2 == 0

    rows_c = _read_jsonl(cont_dir / "metrics.jsonl")
    rows_s = _read_jsonl(split_dir / "metrics.jsonl")
    assert len(rows_c) == 6 and len(rows_s) == 6
    assert any(r["phase"] == "P1" for r in rows_c) and any(r["phase"] == "P2" for r in rows_c)

    for rc, rs in zip(rows_c, rows_s):
        for k in (
            "iter", "ticket", "batch_sha256", "phase", "mode", "dims", "mech",
            "env_steps", "grad_steps", "lr", "ep_loss", "l_orc", "l_world",
            "win_rate", "bucket_ema", "branch_id",
        ):
            assert rs[k] == rc[k], f"Mismatch at iter={rc['iter']} key={k}: split={rs[k]} != cont={rc[k]}"

    ck_c = torch.load(str(cont_dir / "last.pt"), map_location="cpu", weights_only=False)
    ck_s = torch.load(str(split_dir / "last.pt"), map_location="cpu", weights_only=False)
    assert _state_dict_sha256(ck_s["policy"]) == _state_dict_sha256(ck_c["policy"])
    assert _state_dict_sha256(ck_s["policy_ema"]) == _state_dict_sha256(ck_c["policy_ema"])
    assert ck_s["resume_state"]["consumed_ticket"] == ck_c["resume_state"]["consumed_ticket"] == 20260317 + 6


def test_280_interrupted_save_fallback_and_log_high_water(tmp_path: Path) -> None:
    """Corrupted `last.pt` + metrics ahead of commit -> falls back to `last.prev.pt` and reconciles log."""
    torch.set_num_threads(1)

    cont_dir = tmp_path / "cont_fb"
    crash_dir = tmp_path / "crash_fb"

    assert m2_train_main(_tiny_m3_args(cont_dir, max_iters=4, save_every=1, prefetch_workers=0)) == 0
    assert m2_train_main(_tiny_m3_args(crash_dir, max_iters=3, save_every=1, prefetch_workers=0)) == 0

    # Simulate power loss mid-write of iter 3 `last.pt` (iter 2 intact in `last.prev.pt` + `replay_state.prev.pt`)
    # AND metrics.jsonl already containing iter 3 + stray iter 4 ahead of last.prev.pt (iter 2).
    assert (crash_dir / "last.prev.pt").exists()
    assert (crash_dir / "replay_state.prev.pt").exists()
    (crash_dir / "last.pt").write_bytes(b"TRUNCATED_CORRUPT_CHECKPOINT")
    with (crash_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"iter": 4, "phase": "P2", "note": "uncommitted"}) + "\n")

    # Resume K=2 from last.prev.pt (iter 2 -> iter 4)
    assert (
        m2_train_main(
            _tiny_m3_args(
                crash_dir,
                max_iters=2,
                save_every=1,
                prefetch_workers=0,
                extra=["--resume", str(crash_dir / "last.pt"), "--resume-mode", "exact"],
            )
        )
        == 0
    )

    assert (crash_dir / "metrics.jsonl.pre_resume.bak").exists()
    rows_c = _read_jsonl(cont_dir / "metrics.jsonl")
    rows_fb = _read_jsonl(crash_dir / "metrics.jsonl")
    assert [r["iter"] for r in rows_fb] == [1, 2, 3, 4]
    for rc, rfb in zip(rows_c, rows_fb):
        assert rfb["ticket"] == rc["ticket"]
        assert rfb["batch_sha256"] == rc["batch_sha256"]
        assert rfb["grad_steps"] == rc["grad_steps"]
        assert rfb["ep_loss"] == rc["ep_loss"]

    ck_c = torch.load(str(cont_dir / "last.pt"), map_location="cpu", weights_only=False)
    ck_fb = torch.load(str(crash_dir / "last.pt"), map_location="cpu", weights_only=False)
    assert _state_dict_sha256(ck_fb["policy"]) == _state_dict_sha256(ck_c["policy"])
    assert _state_dict_sha256(ck_fb["policy_ema"]) == _state_dict_sha256(ck_c["policy_ema"])


def test_280_exact_refuses_incompatible_and_fork_tracks_lineage_and_ema_opt_safety(tmp_path: Path) -> None:
    """`exact` refuses silent fork; `fork` creates distinct branch_id, separates inherited vs session counts,
    and never attaches raw policy optimizer moments onto EMA weights."""
    torch.set_num_threads(1)

    base_dir = tmp_path / "base"
    assert m2_train_main(_tiny_m3_args(base_dir, max_iters=2, save_every=1, prefetch_workers=0)) == 0
    ckpt = base_dir / "last.pt"

    # 1. Exact refuses factory config mismatch
    with pytest.raises(ValueError, match="factory_cfg_sha256_mismatch"):
        m2_train_main(
            _tiny_m3_args(
                tmp_path / "bad_cfg",
                max_iters=1,
                extra=["--resume", str(ckpt), "--resume-mode", "exact", "--unpaired", "0.55"],
            )
        )

    # 2. Exact refuses --resume-from-ema
    with pytest.raises(ValueError, match="--resume-from-ema"):
        m2_train_main(
            _tiny_m3_args(
                tmp_path / "bad_ema",
                max_iters=1,
                extra=["--resume", str(ckpt), "--resume-mode", "exact", "--resume-from-ema"],
            )
        )

    # 3. Exact refuses legacy ckpt missing resume_state
    legacy_ckpt = tmp_path / "legacy.pt"
    ck_raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    ck_raw.pop("resume_state", None)
    torch.save(ck_raw, str(legacy_ckpt))
    with pytest.raises(ValueError, match="missing_or_legacy_resume_state"):
        m2_train_main(
            _tiny_m3_args(
                tmp_path / "bad_legacy",
                max_iters=1,
                extra=["--resume", str(legacy_ckpt), "--resume-mode", "exact"],
            )
        )

    # 4. Exact refuses corrupted replay sidecar
    tamper_dir = tmp_path / "tamper"
    shutil.copytree(base_dir, tamper_dir)
    (tamper_dir / "replay_state.pt").write_bytes(b"TAMPERED")
    if (tamper_dir / "replay_state.prev.pt").exists():
        (tamper_dir / "replay_state.prev.pt").unlink()
    with pytest.raises(ValueError, match="replay sidecar"):
        m2_train_main(
            _tiny_m3_args(
                tamper_dir,
                max_iters=1,
                extra=["--resume", str(tamper_dir / "last.pt"), "--resume-mode", "exact"],
            )
        )

    # 5. Explicit fork from EMA creates new branch_id, resets optimizer, separates inherited vs session steps
    fork_dir = tmp_path / "fork_ema"
    assert (
        m2_train_main(
            _tiny_m3_args(
                fork_dir,
                max_iters=1,
                save_every=1,
                prefetch_workers=0,
                extra=["--resume", str(ckpt), "--resume-mode", "fork", "--resume-from-ema"],
            )
        )
        == 0
    )
    rows_base = _read_jsonl(base_dir / "metrics.jsonl")
    rows_fork = _read_jsonl(fork_dir / "metrics.jsonl")
    ck_fork = torch.load(str(fork_dir / "last.pt"), map_location="cpu", weights_only=False)
    lin = ck_fork["meta"]["lineage"]
    assert lin["mode"] == "fork"
    assert lin["branch_id"] != rows_base[-1]["branch_id"]
    assert lin["parent_weight_source"] == "policy_ema"
    assert lin["opt_restored"] is False
    assert lin["inherited_env_steps"] == rows_base[-1]["env_steps"]
    assert lin["inherited_grad_steps"] == rows_base[-1]["grad_steps"]
    assert rows_fork[0]["inherited_env_steps"] == rows_base[-1]["env_steps"]
    assert rows_fork[0]["session_env_steps"] > 0
    assert rows_fork[0]["env_steps"] == rows_fork[0]["inherited_env_steps"] + rows_fork[0]["session_env_steps"]
    assert rows_fork[0]["grad_steps"] == rows_fork[0]["inherited_grad_steps"] + rows_fork[0]["session_grad_steps"]
    assert rows_fork[0]["ticket"] != rows_base[-1]["ticket"] + 1

    # 6. Duplicate delivery idempotency & factory start_ticket check
    dq: deque[dict[str, Any]] = deque(maxlen=4)
    assert _append_replay_dedup(dq, {"ticket": 100, "batch_sha256": "abc"}) is True
    assert _append_replay_dedup(dq, {"ticket": 100, "batch_sha256": "abc"}) is False
    assert len(dq) == 1

    f_cont = OmniPathologyEnvFactory(base_seed=20260317)
    for _ in range(60):
        t_last = f_cont._next_ticket()
    t61_cont = f_cont._next_ticket()
    f_res = OmniPathologyEnvFactory(base_seed=20260317, start_ticket=t_last)
    t61_res = f_res._next_ticket()
    assert t61_cont == t61_res == 20260378
