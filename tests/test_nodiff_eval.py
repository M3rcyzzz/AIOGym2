"""Fast unit test for `monitoring.nodiff_eval` (macOS guard + strict JSON + paired eval smoke)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from aio import seqnet as SQ
from aio.train import atomic_save
from monitoring.nodiff_eval import run_eval


def test_nodiff_eval_blocks_macos_without_explicit_smoke_flag(tmp_path: Path):
    if sys.platform != "darwin":
        pytest.skip("macOS zero-compute guard test")
    with pytest.raises(RuntimeError, match="Zero-Mac-compute policy"):
        run_eval(["--ckpt", str(tmp_path / "dummy.pt"), "--out", str(tmp_path / "out.json")])


def test_nodiff_eval_paired_mech_heldout_and_strict_json_smoke(tmp_path: Path):
    net = SQ.SeqAIO("d32,l1,h2,m4,g1,q,u,f1,r2", w=8)
    ckpt = tmp_path / "tiny.pt"
    atomic_save(
        dict(
            model=dict(actor=net.actor.state_dict(), pairs=net.pairs.state_dict()),
            config=dict(trainer="nodiff", mode="dagger", canonical=True),
            iter=1,
        ),
        ckpt,
    )
    out_json = tmp_path / "scorecard.json"
    rep = run_eval(
        [
            "--ckpt", str(ckpt),
            "--out", str(out_json),
            "--device", "cpu",
            "--skip-slices",
            "--skip-mech-industrial",
            "--mech-heldout-n", "2",
            "--mech-windows", "1",
            "--mech-steps", "8",
            "--allow-cpu-smoke",
        ]
    )
    assert out_json.exists()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["schema"] == "aiogym-nodiff-eval-v1"
    ho = parsed["arenas"]["mech_heldout"]
    assert ho["n_units"] == 2
    assert ho["mean_loss"] is not None and ho["static_mpc_mean_loss"] is not None
    assert "by_family" in ho and len(ho["by_family"]) >= 1
    assert rep["elapsed_s"] >= 0.0
