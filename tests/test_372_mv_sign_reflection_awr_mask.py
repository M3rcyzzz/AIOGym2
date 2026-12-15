"""Regression tests for Issue #372: per-[unit, time, MV] sign-reflection unlearnable AWR masking."""
from __future__ import annotations

import pytest
import torch

import hflash
from aio.m2_net import AIOM2Net, CF_M2, MF_M2, flip_mv_feat_m2
from aio.m2_train import (
    _mv_reflection_unlearnable_awr_mask,
    _mv_step_sign_reflection_broken,
    collect_base_and_tree_m2,
    train_tree_rl_step_m2,
)
from aio.m3_net import AIOM3Net, MF_M3
from aio.nodiff_env import ReadyBatch


def _make_centered_mv_feat(B: int, T: int, nmv: int, d_mv: int = MF_M2) -> torch.Tensor:
    """Build strictly reflection-invariant MV features (`flip_mv_feat_m2(mv) == mv`) with distinct slews."""
    mv = torch.zeros((B, T, nmv, d_mv), dtype=torch.float32)
    # Distinct slew_norm across MVs so zero permutation tie exists!
    slews = torch.linspace(0.10, 0.50, nmv)
    mv[..., 3] = slews[None, None, :]
    mv[..., 4] = 1.0  # head_lo == head_hi
    mv[..., 5] = 1.0
    mv[..., 7] = 1.0  # mv_mask
    mv[..., 10] = 2.0  # log_head_lo_slew == log_head_hi_slew
    mv[..., 11] = 2.0
    if d_mv == MF_M3:
        mv[..., 15] = 1.0  # mv_confirmed
    assert torch.equal(flip_mv_feat_m2(mv), mv)
    return mv


def test_372_five_acceptance_regimes_unit_time_mv_reflection_mask():
    """Verify all 5 acceptance regimes from #372 on `_mv_reflection_unlearnable_awr_mask`:
    1) single-column reflection (distinct slews, all centered),
    2) mixed centered vs off-center MVs on the same step (per-MV selectivity),
    3) identical columns (permutation + reflection),
    4) partial known direction via gain_sign or 2-D pair_sign,
    5) directional prefix returning to exact center (never falsely masked)."""
    B, T, ncv, nmv = 1, 4, 3, 5
    mm = torch.ones((B, T, nmv), dtype=torch.float32)
    dual = torch.ones((B, T, nmv), dtype=torch.bool)
    pair = torch.zeros((B, T, ncv, nmv), dtype=torch.float32)
    a_tgt = torch.zeros((B, T, nmv), dtype=torch.float32)
    a_tgt[0, 0, 2] = 0.25  # step 0 probe on MV 2
    a_tgt[0, 1, 2] = 0.25  # step 1 post-probe target

    # Regime 1: 5 distinct-slew centered MVs; step 0 moves MV 2 -> step 1 has pa_can/u_can != 0 on MV 2
    mv1 = _make_centered_mv_feat(B, T, nmv, MF_M2)
    mv1[0, 1:, 2, 0] = 0.125  # u_can != 0 after step 0 move
    mv1[0, 1:, 2, 2] = 0.25   # pa_can != 0
    m1 = _mv_reflection_unlearnable_awr_mask(mv1, pair, mm, dual, a_tgt, pair_is_signed=True)
    assert bool(m1[0, 0, 2].item()) is True   # step 0 MV 2 unlearnable!
    assert bool(m1[0, 1, 2].item()) is False  # step 1 MV 2 learnable after movement breaks R_2!
    assert int(m1.sum().item()) == 1

    # Regime 2: Same step 0, MV 2 centered (unlearnable) while MV 4 is off-center (learnable!)
    mv2 = _make_centered_mv_feat(B, T, nmv, MF_M2)
    mv2[0, :, 4, 0] = 0.30
    mv2[0, :, 4, 4] = 1.30
    mv2[0, :, 4, 5] = 0.70
    a_tgt2 = torch.zeros((B, T, nmv), dtype=torch.float32)
    a_tgt2[0, 0, 2] = 0.25
    a_tgt2[0, 0, 4] = -0.20
    m2 = _mv_reflection_unlearnable_awr_mask(mv2, pair, mm, dual, a_tgt2, pair_is_signed=True)
    assert bool(m2[0, 0, 2].item()) is True   # centered MV 2 masked
    assert bool(m2[0, 0, 4].item()) is False  # off-center MV 4 kept learnable on the exact same step!

    # Regime 3: Identical columns (slew identical across all MVs) still flags reflection per MV
    mv3 = _make_centered_mv_feat(B, T, nmv, MF_M2)
    mv3[..., 3] = 0.25
    m3 = _mv_reflection_unlearnable_awr_mask(mv3, pair, mm, dual, a_tgt, pair_is_signed=True)
    assert bool(m3[0, 0, 2].item()) is True

    # Regime 4a: Partial known direction via 1-D gain_sign (`dual[0, :, 2] = False`) -> NOT masked!
    dual4 = dual.clone()
    dual4[0, :, 2] = False
    m4a = _mv_reflection_unlearnable_awr_mask(mv2, pair, mm, dual4, a_tgt, pair_is_signed=True)
    assert bool(m4a[0, 0, 2].item()) is False

    # Regime 4b: Partial known direction via 2-D signed `pair_sign` on MV 2 (`pair_is_signed=True`) -> NOT masked!
    pair4 = pair.clone()
    pair4[0, :, 0, 2] = -1.0
    m4b = _mv_reflection_unlearnable_awr_mask(mv2, pair4, mm, dual, a_tgt, pair_is_signed=True)
    assert bool(m4b[0, 0, 2].item()) is False
    # Whereas unsigned `pairing` (`pair_is_signed=False`) does NOT break MV sign reflection!
    m4c = _mv_reflection_unlearnable_awr_mask(mv2, pair4.abs(), mm, dual, a_tgt, pair_is_signed=False)
    assert bool(m4c[0, 0, 2].item()) is True

    # Regime 4c: M.3 realized readback `mv_du_real != 0` with `mv_du_real_valid=True` breaks reflection!
    mv_m3 = _make_centered_mv_feat(B, T, nmv, MF_M3)
    dur = torch.zeros((B, T, nmv), dtype=torch.float32)
    duv = torch.zeros((B, T, nmv), dtype=torch.bool)
    dur[0, 0, 2] = 0.05
    duv[0, 0, 2] = True
    m4d = _mv_reflection_unlearnable_awr_mask(
        mv_m3, pair, mm, dual, a_tgt, pair_is_signed=True, mv_dur_win=dur, mv_duv_win=duv
    )
    assert bool(m4d[0, 0, 2].item()) is False

    # Regime 5: Directional prefix returning to exact center -> prefix_broken[0, 2] == True -> NOT falsely masked!
    pref_mv = _make_centered_mv_feat(B, 3, nmv, MF_M2)
    pref_mv[0, 1, 2, 0] = 0.15  # moved off-center at prefix step 1, returned to 0 at step 2
    pref_broken = _mv_step_sign_reflection_broken(
        pref_mv, torch.zeros((B, 3, ncv, nmv)), torch.ones((B, 3, nmv)), torch.ones((B, 3, nmv), dtype=torch.bool),
        pair_is_signed=True,
    ).any(dim=1)
    assert bool(pref_broken[0, 2].item()) is True
    assert bool(pref_broken[0, 0].item()) is False
    mv5 = _make_centered_mv_feat(B, T, nmv, MF_M2)  # exact center again at fork start!
    a_tgt5 = torch.zeros((B, T, nmv), dtype=torch.float32)
    a_tgt5[0, 0, 2] = 0.25  # MV 2 had directional prefix -> learnable!
    a_tgt5[0, 0, 0] = 0.25  # MV 0 never broke reflection -> unlearnable!
    m5 = _mv_reflection_unlearnable_awr_mask(
        mv5, pair, mm, dual, a_tgt5, pair_is_signed=True, prefix_broken=pref_broken
    )
    assert bool(m5[0, 0, 2].item()) is False
    assert bool(m5[0, 0, 0].item()) is True


@pytest.mark.parametrize("arch", ("m2", "m3"))
def test_372_end_to_end_centered_distinct_slew_awr_masks_unlearnable_step0_and_keeps_learnable(arch: str):
    """End-to-end #372 verification on BOTH M.2 and M.3:
    1) On a strictly centered unpaired plant with distinct MV slews, collect_episode_and_trees_m2
       flags the unlearnable step-0 reflection target via `awr_mv_mask` (even when `hyb_tied_mask=False`),
       records `refl_awr_stats`, and keeps other MVs / post-probe steps supervised.
    2) `_train_step_from_tree_m2` excludes the masked [unit, time, MV] entry from BOTH AWR numerator
       and denominator while preserving exact gradient on learnable MVs."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(372)
        dev = torch.device("cpu")
        if arch == "m2":
            pol = AIOM2Net(d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4)
        else:
            pol = AIOM3Net(
                d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4,
                use_belief=True,
            )
        pol.eval()

        # Construct a centered settled 12x5 unit where all 5 MVs have distinct slews, u == un == ue,
        # and symmetric bounds u0 ± 0.0625 (zero permutation tie, strict single-MV sign reflection!)
        batch = hflash.build(1, seed=20_269_372, dims=(12, 5), device=dev, dtype=torch.float32, permute_slots=False)
        u0 = batch.start["u"].clone()
        batch.start["un"].copy_(u0)
        batch.start["ue"].copy_(u0)
        batch.c["mvm"].fill_(1.0)
        lo_a, lo_b, _ = batch.tlay["ulo"]
        hi_a, hi_b, _ = batch.tlay["uhi"]
        lo_orig = batch.T[:, 0, lo_a:lo_b].clone()
        hi_orig = batch.T[:, 0, hi_a:hi_b].clone()
        half_w = torch.minimum((u0 - lo_orig).clamp_min(1e-3), (hi_orig - u0).clamp_min(1e-3)).clamp_max(0.0625)
        batch.T[:, :, lo_a:lo_b] = (u0 - half_w)[:, None, :]
        batch.T[:, :, hi_a:hi_b] = (u0 + half_w)[:, None, :]
        # Ensure all 5 MVs have strictly distinct slew rates (no permutation tie!)
        batch.c["slew"].copy_(half_w * torch.tensor([[0.18, 0.28, 0.48, 0.36, 0.22]]))

        ready = ReadyBatch(
            batch=batch,
            teacher=None,
            dims=(12, 5),
            is_mech=False,
            seed=20_269_372,
            stay_windows=1,
            unpaired=torch.ones(1, dtype=torch.bool),
        )
        ep = collect_base_and_tree_m2(
            ready,
            pol,
            steps=64,
            device=dev,
            amp=False,
            mode="policy",
            pair_sign_prob=0.0,
            do_tree=True,
            n_forks=1,
            fork_batch=1,
            fork_k=8,
            fork_horizon=32,
            tail_mask_steps=4,
            sim_device="cpu",
            skip_easy_tree_thresh=0.0,
            rng=torch.Generator(device="cpu").manual_seed(372),
        )
        assert len(ep["tree_records"]) >= 1
        rec = ep["tree_records"][0]
        assert rec["k0"] == 0
        assert "awr_mv_mask" in rec and "refl_unlearn_mask" in rec and "refl_awr_stats" in rec
        bg = int(rec["best_g"][0].item())
        a0 = rec["a_exec"][0, bg, 0]
        # Distinct slews => no permutation tie on step 0 (`hyb_tied_mask[0, 0] == False`)
        assert bool(rec["hyb_tied_mask"][0, 0].item()) is False
        # Every nonzero step-0 target on the winning branch (whether g6 or stochastic PPO branch!)
        # MUST be excluded by `awr_mv_mask[0, 0, j] == 0.0`, while zero-target MVs stay 1.0!
        nz0 = (a0.abs() > 1e-6) & (rec["mm"][0, bg, 0] > 0.5)
        if bool(nz0.any().item()):
            assert torch.all(rec["refl_unlearn_mask"][0, 0, nz0])
            assert torch.all(rec["awr_mv_mask"][0, 0, nz0] == 0.0)
            if float(rec["awr_w"][0].item()) > 0.0:
                assert rec["refl_awr_stats"]["masked_step0_elems"] == int(nz0.sum().item())
                assert bg in rec["refl_awr_stats"]["by_branch_elems"]

        # Verify `train_tree_rl_step_m2` strictly zeros AWR loss when ONLY unlearnable elements are present,
        # and produces nonzero AWR loss + gradient on learnable off-center elements!
        pol.train()
        opt = torch.optim.SGD(pol.parameters(), lr=1e-3)
        rec_only_unlearn = dict(rec)
        H_r = int(rec["H"])
        rec_only_unlearn["best_g"] = torch.tensor([0], dtype=torch.long)
        rec_only_unlearn["awr_w"] = torch.tensor([1.0], dtype=torch.float32)
        rec_only_unlearn["gap_w"] = torch.tensor([1.0], dtype=torch.float32)
        rec_only_unlearn["awr_t_mask"] = torch.ones((1, H_r), dtype=torch.float32)
        rec_only_unlearn["awr_mv_mask"] = torch.zeros((1, H_r, 5), dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        out_masked = train_tree_rl_step_m2(
            pol, pol, opt, ep, [rec_only_unlearn], device=dev, amp=False,
            ppo_coef=0.0, awr_coef=1.0, kl_coef=0.0, std_anchor_coef=0.0,
        )
        assert out_masked["l_awr"] == 0.0
        assert all(p.grad is None for p in pol.parameters())

        # Now unmask a learnable off-center step (t=1, after step 0 broke symmetry) -> nonzero AWR loss & grad!
        rec_learn = dict(rec_only_unlearn)
        mv_mod = rec["mv_obs"].clone()
        mv_mod[0, 0, 1, 2, 0] = 0.25  # off-center at t=1
        mv_mod[0, 0, 1, 2, 4] = 1.25
        mv_mod[0, 0, 1, 2, 5] = 0.75
        rec_learn["mv_obs"] = mv_mod
        a_mod = torch.zeros_like(rec["a_exec"])
        a_mod[0, 0, 1, 2] = 0.30
        rec_learn["a_exec"] = a_mod
        m_learn = torch.zeros((1, H_r, 5), dtype=torch.float32)
        m_learn[0, 1, 2] = 1.0
        rec_learn["awr_mv_mask"] = m_learn
        opt.zero_grad(set_to_none=True)
        out_learn = train_tree_rl_step_m2(
            pol, pol, opt, ep, [rec_learn], device=dev, amp=False,
            ppo_coef=0.0, awr_coef=1.0, kl_coef=0.0, std_anchor_coef=0.0,
        )
        assert out_learn["l_awr"] > 0.0
    finally:
        torch.set_num_threads(prev_threads)
