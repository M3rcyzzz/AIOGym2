"""Tests for `aio/hflash_adapter.py` training utilities used by the zero-diff `aio.nodiff_train` mainline."""
from __future__ import annotations

import torch

import hflash
from aio.hflash_adapter import hflash_next_cpu, hflash_public_masks, hflash_rel_labels


def test_hflash_rel_labels_and_public_masks_permuted():
    b = hflash.build(6, seed=123, dims="12x5", mixture="nodiff_curriculum", device="cpu", permute_slots=True)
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
    b = hflash.build(4, seed=99, dims="12x5", mixture="nodiff_curriculum", device="cpu", permute_slots=True)
    b2 = hflash_next_cpu(b.meta, b.n, b.dtype, seed=100)
    assert b2.n == b.n and b2.ncv == b.ncv and b2.nmv == b.nmv
    st = hflash.reset(b)
    st2 = hflash.resume(b2, st)
    assert st2.u.shape == st.u.shape
