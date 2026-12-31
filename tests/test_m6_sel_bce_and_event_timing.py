"""Tests for CLI --sel-bce-coef and #591 decoupled early/late event-timing augmentation."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aio.m6.trainer import M6TrainConfig, apply_event_timing_augmentation
from hflash.core.step import reset as hflash_reset, step as hflash_step
from hflash.plants import prior
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def test_cli_sel_bce_and_event_timing_flags(tmp_path: Path) -> None:
    args_def = build_arg_parser().parse_args(["--stage", "phase1", "--size", "small", "--out", str(tmp_path / "def")])
    cfg_def = build_m6_train_config_from_args(args_def)
    assert cfg_def.sel_bce_coef == pytest.approx(0.25)
    assert cfg_def.phase1_event_timing_aug_prob == pytest.approx(0.0)

    args_custom = build_arg_parser().parse_args([
        "--stage", "phase1", "--size", "small", "--out", str(tmp_path / "custom"),
        "--sel-bce-coef", "0.015",
        "--phase1-event-timing-aug-prob", "0.45",
    ])
    cfg_custom = build_m6_train_config_from_args(args_custom)
    assert cfg_custom.sel_bce_coef == pytest.approx(0.015)
    assert cfg_custom.phase1_event_timing_aug_prob == pytest.approx(0.45)

    with pytest.raises(ValueError, match="phase1_event_timing_aug_prob"):
        M6TrainConfig(out_dir=str(tmp_path / "bad"), phase1_event_timing_aug_prob=1.5)


def test_apply_event_timing_augmentation_preserves_invariants_and_populates_all_buckets() -> None:
    batch = prior.build(24, seed=9091, dims=(4, 2), family="standard_v2", permute_slots=False)
    orig_seg = batch.seg_k.clone()
    orig_hold = batch.hold_k.clone()
    orig_settled = batch.settled_k.clone()
    orig_kf = batch.k_first.clone()

    # 1. Zero-prob no-op parity
    st0 = apply_event_timing_augmentation(batch, pre_steps=64, t_ctrl=224, prob=0.0, seed=123, quiet=False)
    assert st0 == {"n_early": 0, "n_late": 0, "n_calm": 0}
    assert torch.equal(batch.seg_k, orig_seg)
    assert torch.equal(batch.hold_k, orig_hold)
    assert torch.equal(batch.settled_k, orig_settled)
    assert torch.equal(batch.k_first, orig_kf)

    # 2. Quiet-episode no-op parity
    st_q = apply_event_timing_augmentation(batch, pre_steps=64, t_ctrl=224, prob=1.0, seed=123, quiet=True)
    assert st_q == {"n_early": 0, "n_late": 0, "n_calm": 0}
    assert torch.equal(batch.seg_k, orig_seg)

    # 3. Active augmentation populates early, late, and calm buckets while preserving allowances & monotonicity
    st1 = apply_event_timing_augmentation(batch, pre_steps=64, t_ctrl=224, prob=1.0, seed=42, quiet=False)
    assert st1["n_early"] >= 2 and st1["n_late"] >= 2 and st1["n_calm"] >= 2

    # Segment 0 untouched; finite segments strictly monotonic; hold_k - seg_k & settled_k - seg_k preserved
    assert torch.equal(batch.seg_k[:, 0], orig_seg[:, 0])
    big = 10**8
    for u in range(batch.n):
        prev = 0
        for j in range(1, batch.nseg):
            osj = int(orig_seg[u, j].item())
            nsj = int(batch.seg_k[u, j].item())
            if osj >= big:
                assert nsj == osj
            else:
                assert nsj > prev
                prev = nsj
                ohj = int(orig_hold[u, j].item())
                if ohj < big:
                    assert int(batch.hold_k[u, j].item()) - nsj == ohj - osj
                ostj = int(orig_settled[u, j].item())
                if ostj < big:
                    assert int(batch.settled_k[u, j].item()) - nsj == ostj - osj

    # 4. Physical rollout stays finite and seg_at(0) == 0 bit-exact
    state = hflash_reset(batch)
    assert torch.equal(batch.seg_at(0), torch.zeros(batch.n, dtype=torch.long))
    z_act = torch.zeros((batch.n, batch.nmv), dtype=batch.dtype)
    for k in range(8):
        state, out = hflash_step(batch, state, z_act, k)
        assert bool(torch.isfinite(out.loss).all().item())
