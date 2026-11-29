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

    # Verify --baselines-from reuses frozen PID/StaticMPC numbers identically while adding vs_ref_model
    out_cached = tmp_path / "scorecard_cached.json"
    rep2 = run_eval(
        [
            "--ckpt", str(ckpt),
            "--out", str(out_cached),
            "--device", "cpu",
            "--skip-slices",
            "--skip-mech-industrial",
            "--mech-heldout-n", "2",
            "--mech-windows", "1",
            "--mech-steps", "8",
            "--baselines-from", str(out_json),
            "--allow-cpu-smoke",
        ]
    )
    ho2 = rep2["arenas"]["mech_heldout"]
    assert ho2["pid_mean_loss"] == ho["pid_mean_loss"]
    assert ho2["static_mpc_mean_loss"] == ho["static_mpc_mean_loss"]
    assert ho2["ref_model_mean_loss"] == ho["mean_loss"]
    assert ho2["vs_pid"] == ho["vs_pid"]
    assert ho2["vs_static_mpc"] == ho["vs_static_mpc"]
    for fam, fv in ho["by_family"].items():
        assert ho2["by_family"][fam]["static_mpc_mean_loss"] == fv["static_mpc_mean_loss"]
        assert ho2["by_family"][fam]["ref_model_mean_loss"] == fv["mean_loss"]


def test_merge_cached_baselines_ratios_and_guard():
    from monitoring.nodiff_eval import _merge_cached_baselines

    cur = dict(mean_loss=4.0, n_units=28, by_family=dict(tep=dict(mean_loss=2.0, n=2)))
    ref = dict(
        mean_loss=8.0,
        n_units=28,
        pid_mean_loss=5.0,
        static_mpc_mean_loss=3.2,
        by_family=dict(tep=dict(mean_loss=4.0, pid_mean_loss=2.5, static_mpc_mean_loss=1.6, n=2)),
    )
    merged = _merge_cached_baselines(cur, ref, label="mech_heldout")
    assert merged["vs_ref_model"] == pytest.approx(0.5, abs=1e-4)
    assert merged["vs_pid"] == pytest.approx(0.8, abs=1e-4)
    assert merged["vs_static_mpc"] == pytest.approx(1.25, abs=1e-4)
    assert merged["by_family"]["tep"]["vs_ref_model"] == pytest.approx(0.5, abs=1e-4)

    with pytest.raises(ValueError, match="n_units mismatch"):
        _merge_cached_baselines(dict(mean_loss=4.0, n_units=14), ref, label="mech_heldout")
