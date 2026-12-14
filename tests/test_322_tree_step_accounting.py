"""Regression tests for #322: accurate tree/base optimizer step accounting, skip breakdown,
JSON-safe non-finite grad_norms, and exact resume with real Tree-RL updates."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from aio import m2_train as M
from aio.dev_val import _state_dict_sha256
from tests.test_280_exact_resume_vs_fork import _read_jsonl, _tiny_m3_args


def _tree_enabled_extra(seed: int = 20260318) -> list[str]:
    return (
        "--sizes 4x2:1 --batch-4 1 --tb-4 1 --fork-batch-4 1 "
        "--fork-horizon 16 --steps 64 --long-steps 64 --chunk-len 32 "
        "--warmup-iters 0 --phase2-min-iter 1 --phase2-max-iter 1 "
        "--tree-start-iter 1 --base-steps 1 --skip-easy-tree-thresh 0"
    ).split() + ["--seed", str(seed)]


@pytest.mark.parametrize("inject", ["tree", "base", "none"])
def test_322_verbatim_skipped_tree_and_base_step_accounting(tmp_path: Path, inject: str) -> None:
    """Verbatim #322 reproducer: injected NaN grad on either tree or base skips `opt.step()`,
    preserves weights, records exact applied count across `metrics.jsonl` (`grad_steps`,
    `session_grad_steps`) and `last.pt` (`resume_state.total_grad_steps`), logs attempt/skip
    breakdown and ordered statuses, and serializes non-finite grad norms as JSON `null`."""
    torch.set_num_threads(1)
    raw_tree = M.train_tree_rl_step_m2
    raw_base = M.train_base_step_m2
    raw_step = torch.optim.AdamW.step

    receipt = {"applied": 0, "base": 0, "tree": 0, "bad": 0}
    fault_info: dict[str, Any] = {}

    def count_step(self: Any, *a: Any, **k: Any) -> Any:
        ans = raw_step(self, *a, **k)
        receipt["applied"] += 1
        return ans

    def monitor(label: str, real: Any) -> Any:
        def call(net: Any, *a: Any, **k: Any) -> Any:
            receipt[label] += 1
            handles = []
            pre = ""
            prior = 0
            if inject == label and receipt[label] == 1:
                handles = [
                    p.register_hook(lambda g: torch.full_like(g, float("nan")))
                    for p in net.parameters()
                    if p.requires_grad
                ]
                pre = _state_dict_sha256(net.state_dict())
                prior = receipt["applied"]
            try:
                q = real(net, *a, **k)
            finally:
                for h in handles:
                    h.remove()
            if handles:
                fault_info["skipped"] = q.get("skipped_step")
                fault_info["nonfinite"] = q.get("nonfinite_grad")
                fault_info["unchanged"] = pre == _state_dict_sha256(net.state_dict())
                fault_info["calls"] = receipt["applied"] - prior
            receipt["bad"] += int(q.get("nonfinite_grad", 0))
            return q
        return call

    torch.optim.AdamW.step = count_step  # type: ignore[method-assign]
    M.train_tree_rl_step_m2 = monitor("tree", raw_tree)
    M.train_base_step_m2 = monitor("base", raw_base)
    try:
        out_dir = tmp_path / f"run_{inject}"
        spec = _tiny_m3_args(
            out_dir, max_iters=1, save_every=1, prefetch_workers=0,
            extra=_tree_enabled_extra(20260318),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            rc = M.main(spec)
        assert rc == 0
    finally:
        torch.optim.AdamW.step = raw_step  # type: ignore[method-assign]
        M.train_tree_rl_step_m2 = raw_tree
        M.train_base_step_m2 = raw_base

    assert receipt["tree"] == 1 and receipt["base"] == 1
    rows_raw = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    # Strict JSON check for grad_norms / statuses (no bare NaN!)
    row = json.loads(rows_raw[-1])
    last = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    rs = last["resume_state"]

    expected_applied = 2 if inject == "none" else 1
    assert receipt["applied"] == expected_applied
    assert row["grad_steps"] == expected_applied
    assert row["session_grad_steps"] == expected_applied
    assert rs["total_grad_steps"] == expected_applied
    assert row["grad_attempts"] == 2
    assert row["session_grad_attempts"] == 2
    assert rs["total_grad_attempts"] == 2
    assert row["grad_step_kinds"] == ["tree", "base"]

    if inject == "tree":
        assert fault_info == {"skipped": 1.0, "nonfinite": 1.0, "unchanged": True, "calls": 0}
        assert row["grad_skipped_nonfinite"] == 1
        assert row["grad_skipped_empty"] == 0
        assert row["grad_norms"][0] is None and isinstance(row["grad_norms"][1], float)
        assert row["grad_step_statuses"] == ["skipped_nonfinite", "applied"]
        assert row["grad_step_counts"]["tree"] == {"attempts": 1, "applied": 0, "skipped_empty": 0, "skipped_nonfinite": 1}
        assert row["grad_step_counts"]["base"] == {"attempts": 1, "applied": 1, "skipped_empty": 0, "skipped_nonfinite": 0}
        assert rs["total_tree_attempts"] == 1 and rs["total_tree_applied"] == 0
        assert rs["total_base_attempts"] == 1 and rs["total_base_applied"] == 1
    elif inject == "base":
        assert fault_info == {"skipped": 1.0, "nonfinite": 1.0, "unchanged": True, "calls": 0}
        assert row["grad_skipped_nonfinite"] == 1
        assert row["grad_skipped_empty"] == 0
        assert isinstance(row["grad_norms"][0], float) and row["grad_norms"][1] is None
        assert row["grad_step_statuses"] == ["applied", "skipped_nonfinite"]
        assert row["grad_step_counts"]["tree"] == {"attempts": 1, "applied": 1, "skipped_empty": 0, "skipped_nonfinite": 0}
        assert row["grad_step_counts"]["base"] == {"attempts": 1, "applied": 0, "skipped_empty": 0, "skipped_nonfinite": 1}
        assert rs["total_tree_attempts"] == 1 and rs["total_tree_applied"] == 1
        assert rs["total_base_attempts"] == 1 and rs["total_base_applied"] == 0
    else:
        assert row["grad_skipped_nonfinite"] == 0
        assert row["grad_skipped_empty"] == 0
        assert all(isinstance(v, float) for v in row["grad_norms"])
        assert row["grad_step_statuses"] == ["applied", "applied"]
        assert rs["total_tree_applied"] == 1 and rs["total_base_applied"] == 1
        assert row["gs_per_min"] == row["grad_attempts_per_min"]


def test_322_exact_resume_with_active_tree_rl_updates(tmp_path: Path) -> None:
    """Exercises real Tree-RL updates (`steps=64`, `fork_horizon=16`, `total_tree_applied >= 1`)
    and verifies continuous 2-iter run matches stop-at-1 + `--resume-mode exact` bit-for-bit
    across applied steps, attempt counts, next ticket, weights, optimizer state, and EMA."""
    torch.set_num_threads(1)
    extra = _tree_enabled_extra(20260319)

    cont_dir = tmp_path / "cont"
    split_dir = tmp_path / "split"
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.main(_tiny_m3_args(cont_dir, max_iters=2, save_every=1, prefetch_workers=0, extra=extra)) == 0
        assert M.main(_tiny_m3_args(split_dir, max_iters=1, save_every=1, prefetch_workers=0, extra=extra)) == 0
        assert M.main(
            _tiny_m3_args(
                split_dir, max_iters=1, save_every=1, prefetch_workers=0,
                extra=extra + ["--resume", str(split_dir / "last.pt"), "--resume-mode", "exact"],
            )
        ) == 0

    def _digest(d: Path) -> dict[str, Any]:
        rows = _read_jsonl(d / "metrics.jsonl")
        ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
        rs = ck["resume_state"]
        opt_state = {
            str(k): {sk: sv for sk, sv in v.items() if isinstance(sv, torch.Tensor)}
            for k, v in ck["opt"]["state"].items()
        }
        opt_flat = {f"{k}.{sk}": sv.reshape(-1) for k, d_s in opt_state.items() for sk, sv in d_s.items()}
        return {
            "n_rows": len(rows),
            "last_iter": rows[-1]["iter"],
            "ticket": rs["consumed_ticket"],
            "grad_steps": rs["total_grad_steps"],
            "grad_attempts": rs["total_grad_attempts"],
            "tree_applied": rs["total_tree_applied"],
            "base_applied": rs["total_base_applied"],
            "grad_digest": rows[-1]["grad_digest"],
            "grad_norms": rows[-1]["grad_norms"],
            "policy": _state_dict_sha256(ck["policy"]),
            "ema": _state_dict_sha256(ck["policy_ema"]),
            "aux": _state_dict_sha256(ck["aux"]),
            "opt": _state_dict_sha256(opt_flat),
        }

    ref = _digest(cont_dir)
    res = _digest(split_dir)
    assert ref["tree_applied"] >= 1, f"Expected real Tree-RL updates, got {ref}"
    assert ref["base_applied"] >= 2
    assert res == ref
