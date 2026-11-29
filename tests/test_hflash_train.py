"""End-to-end tests for `--sim hflash` differentiable training in `aio.train`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

import hflash
from aio import net as N, train as TR
from aio.hflash_adapter import hflash_next_cpu, hflash_public_masks, hflash_rel_labels


def test_hflash_rel_labels_and_public_masks_permuted():
    b = hflash.build(6, seed=123, dims="12x5", mixture="full_curriculum", device="cpu", permute_slots=True)
    st = hflash.reset(b)
    obs0 = hflash.observe(b, st, 0, units="normalized")
    rows, link = hflash_public_masks(obs0, b.ncv, b.nmv)
    assert rows.shape == (6, 12)
    assert link.shape == (6, 12, 5)
    assert (rows >= 0).all() and (rows <= 1).all()
    assert (link >= 0).all() and (link <= 1).all()

    s = torch.ones(6, 5)
    lab = hflash_rel_labels(b, st, 0, s)
    assert lab.shape == (6, 1, 12, 5, 1)
    assert torch.isfinite(lab).all()
    assert lab.abs().max() > 0.0

    # Flipping direct-acting sign flips label sign exactly
    lab_neg = hflash_rel_labels(b, st, 0, -s)
    assert torch.allclose(lab, -lab_neg, atol=1e-6)


def test_hflash_next_cpu_stay_continuation():
    b = hflash.build(4, seed=99, dims="12x5", mixture="full_curriculum", device="cpu", permute_slots=True)
    b2 = hflash_next_cpu(b.meta, b.n, b.dtype, seed=100)
    assert b2.n == b.n and b2.ncv == b.ncv and b2.nmv == b.nmv
    st = hflash.reset(b)
    st2 = hflash.resume(b2, st)
    assert st2.u.shape == st.u.shape


def test_train_cli_hflash_full_curriculum_and_resume(tmp_path: Path):
    out = tmp_path / "hf_run"
    cmd = [
        sys.executable, "-m", "aio.train",
        "--out", str(out),
        "--sim", "hflash",
        "--hflash-mixture", "full_curriculum",
        "--hflash-loss-scale", "0.05",
        "--seq", "d64,l2,h4,m16,g2,q1,u1,f1,r2",
        "--seq-window", "16", "--replay", "8",
        "--priv-critic", "--fixed", "8", "--heads", "2", "--critic-iters", "1",
        "--rel-id-coef", "0.08", "--unpaired", "0.25",
        "--bc-iters", "0", "--value-warm", "1",
        "--window", "8", "--sim-window", "8", "--row", "6", "--rows", "1",
        "--envs", "4", "--lanes", "2", "--stay", "2", "--builders", "0",
        "--eval-every", "0", "--eval-snap-every", "1",
        "--ema", "0.9", "--ema-device", "cpu", "--opt", "muon", "--lr", "1e-4",
        "--no-stats", "--device", "cpu", "--cpu-qos", "off",
        "--sizes", "2:12x5@4", "1:24x10@2",
    ]
    repo_root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": repo_root}
    r1 = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True, timeout=180)
    assert r1.returncode == 0, f"run1 failed:\n{r1.stdout}\n{r1.stderr}"
    assert (out / "last.pt").exists()
    assert (out / "eval" / "row1.pt").exists()

    lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    row = lines[0]
    assert row["sim"] is not None and row["cost"] > 0 and row["bad"] == 0.0
    assert row["ev"] is not None
    assert "rel_id" in row

    # Bare --resume must restore --sim hflash and all hflash settings cleanly!
    cmd_resume = [
        sys.executable, "-m", "aio.train",
        "--out", str(out), "--resume",
        "--rows", "2", "--eval-every", "0", "--device", "cpu", "--cpu-qos", "off",
    ]
    r2 = subprocess.run(cmd_resume, cwd=repo_root, env=env, capture_output=True, text=True, timeout=180)
    assert r2.returncode == 0, f"resume failed:\n{r2.stdout}\n{r2.stderr}"
    lines2 = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(lines2) == 2
    cfg = json.loads((out / "run.json").read_text())
    assert cfg["sim"] == "hflash"
    assert cfg["hflash_mixture"] == "full_curriculum"
    assert cfg["hflash_loss_scale"] == 0.05
