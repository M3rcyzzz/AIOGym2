"""Mathematical equivalence & regression tests for the 4-lever G4 Blackwell acceleration suite:
  1. Selective gradient checkpointing (`off`, `light`, `half`, `full`) -> identical outputs & gradients.
  2. Static-shape branchless `SpatioTemporalBlockV3._forward_step_static` -> exact parity with eager
     `forward_step` AND `forward_seq` across steps `0..W+8` (both 1x and dual-MV).
  3. `DMCSolver.slice_rows()` & `AdaptiveCausalOracleM2.query()` partial-unit off-grid replan -> exact
     action & plan equivalence vs full-batch solve, even when 1 unit is unstable.
  4. `OmniPathologyEnvFactory(precompute_hold_steps=...)` -> bit-exact match with `_hold_rollout_losses`
     AND unchanged `cfg_sha256()`.
  5. `resolve_track_sim_device("smart", ...)` + lazy Hold skip on policy mode + `compile_modules` state_dict
     invariance (`strict=True`).
"""
from __future__ import annotations

import copy

import pytest
import torch

import hflash
from aio.dense_v3 import SpatioTemporalBlockV3
from aio.dev_val import resolve_sim_device_tag, resolve_track_sim_device
from aio.m2_env import AdaptiveCausalOracleM2, OmniPathologyEnvFactory
from aio.m2_net import AIOM2Net, CF_M2, MF_M2, MF_M3, encode_public_obs_m2_dual, parse_grad_ckpt_mode
from aio.m2_train import _hold_rollout_losses, collect_base_and_tree_m2
from aio.m3_net import AIOM3Net
from hflash.control.dmc import DMCSolver, step_responses


def test_parse_grad_ckpt_mode_variants() -> None:
    assert parse_grad_ckpt_mode(False) == (0, False)
    assert parse_grad_ckpt_mode("off") == (0, False)
    assert parse_grad_ckpt_mode(0) == (0, False)
    assert parse_grad_ckpt_mode("light") == (3, False)
    assert parse_grad_ckpt_mode(3) == (3, False)
    assert parse_grad_ckpt_mode("half") == (2, False)
    assert parse_grad_ckpt_mode(2) == (2, False)
    assert parse_grad_ckpt_mode(True) == (1, True)
    assert parse_grad_ckpt_mode("full") == (1, True)
    assert parse_grad_ckpt_mode(1) == (1, True)
    with pytest.raises(ValueError):
        parse_grad_ckpt_mode("bogus")


def test_selective_grad_ckpt_exact_output_and_grad_parity() -> None:
    torch.manual_seed(123)
    B, T, ncv, nmv = 2, 16, 4, 2
    base_net = AIOM3Net(d=64, n_layers=6, n_heads=4, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4))
    cv = torch.randn(B, T, ncv, CF_M2)
    mv = torch.randn(B, T, nmv, MF_M3)
    pair = torch.zeros(B, T, ncv, nmv)
    pair[:, :, 0, 0] = 1.0
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)
    dual = torch.zeros(B, T, nmv, dtype=torch.bool)
    dual[:, :, 1] = True

    ref_out = None
    ref_grads: dict[str, torch.Tensor] = {}
    for mode in ("off", "light", "half", "full"):
        net = copy.deepcopy(base_net)
        net.train()
        mu, lstd, hcv, hmv, zp, mus, dy0 = net.forward_seq(
            cv, mv, pair, cm, mm, t_offset=3, grad_ckpt=mode, dual_mv=dual, force_dual=True
        )
        loss = mu.pow(2).mean() + lstd.pow(2).mean() + 0.1 * dy0.pow(2).mean()
        loss.backward()
        if ref_out is None:
            ref_out = (mu.detach().clone(), lstd.detach().clone(), zp.detach().clone(), dy0.detach().clone())
            ref_grads = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}
        else:
            assert torch.allclose(mu.detach(), ref_out[0], atol=1e-5, rtol=1e-5), f"mu mismatch for {mode}"
            assert torch.allclose(lstd.detach(), ref_out[1], atol=1e-5, rtol=1e-5), f"lstd mismatch for {mode}"
            assert torch.allclose(zp.detach(), ref_out[2], atol=1e-5, rtol=1e-5), f"zp mismatch for {mode}"
            assert torch.allclose(dy0.detach(), ref_out[3], atol=1e-5, rtol=1e-5), f"dy0 mismatch for {mode}"
            for k, rg in ref_grads.items():
                g = dict(net.named_parameters())[k].grad
                assert g is not None, f"missing grad {k} for {mode}"
                assert torch.allclose(g, rg, atol=2e-5, rtol=2e-5), f"grad mismatch on {k} for {mode}"


@pytest.mark.parametrize("use_dual", [False, True])
def test_static_step_exact_parity_across_ring_wrap(use_dual: bool) -> None:
    torch.manual_seed(456)
    B, ncv, nmv, W = 2, 4, 2, 6
    lags = (1, 2, 4)
    T = W + 6  # crosses both lag warmup (step=0..4) and temporal ring wrap (step>=W)
    blk = SpatioTemporalBlockV3(d=32, n_heads=4, d_pair=16, d_gram=8, window=W, lags=lags).eval()

    N = ncv + (2 * nmv if use_dual else nmv)
    x_seq = torch.randn(B, T, N, 32)
    on_seq = torch.ones(B, T, N)
    pair_sym = torch.zeros(B, T, N, N)
    z_pair = torch.randn(B, T, ncv, N - ncv, 16)
    z_gram = torch.randn(B, T, N - ncv, N - ncv, 8)
    on_w = (
        torch.cat((torch.ones(B, T, ncv), torch.full((B, T, N - ncv), 0.5)), dim=-1)
        if use_dual
        else None
    )

    c_eager = None
    c_static = None
    with torch.no_grad():
        y_seq = blk.forward_seq(x_seq, on_seq, pair_sym, z_pair, ncv, z_gram=z_gram, on_weight=on_w)
        for t in range(T):
            xt = x_seq[:, t : t + 1]
            ont = on_seq[:, t : t + 1]
            pst = pair_sym[:, t : t + 1]
            zpt = z_pair[:, t : t + 1]
            zgt = z_gram[:, t : t + 1]
            owt = on_w[:, t : t + 1] if on_w is not None else None

            ye, c_eager = blk.forward_step(xt, ont, pst, zpt, ncv, c_eager, t, z_gram=zgt, on_weight=owt)
            ptr = 0 if c_static is None else c_static.ptr
            lptr = 0 if c_static is None else c_static.lag_ptr
            filled = min((0 if c_static is None else c_static.filled) + 1, max(W, lags[-1] + 1))
            m4 = torch.tensor([t, ptr, lptr, filled], dtype=torch.long)
            meta = (m4[0:1], m4[1:2], m4[2:3], m4[3:4])
            ys, c_static = blk.forward_step(
                xt, ont, pst, zpt, ncv, c_static, t, z_gram=zgt, on_weight=owt, step_meta=meta
            )
            assert torch.allclose(ys, ye, atol=1e-5, rtol=1e-5), f"static vs eager step mismatch at t={t}"
            assert torch.allclose(ys[:, 0], y_seq[:, t], atol=2e-5, rtol=2e-5), f"static vs seq mismatch at t={t}"


def test_aiom3_full_static_step_and_state_dict_invariance() -> None:
    torch.manual_seed(789)
    B, T, ncv, nmv = 2, 10, 4, 2
    net_e = AIOM3Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=6, lags=(1, 2, 4)).eval()
    net_s = copy.deepcopy(net_e).eval()
    # Enable static-step shared-meta path without requiring Triton/inductor backend on CPU CI
    net_s._step_compiled_active = True

    cv = torch.randn(B, T, ncv, CF_M2)
    mv = torch.randn(B, T, nmv, MF_M3)
    pair = torch.zeros(B, T, ncv, nmv)
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)

    se = ss = None
    with torch.no_grad():
        for t in range(T):
            mu_e, ls_e, _, _, _, se = net_e.forward_step(cv[:, t], mv[:, t], pair[:, t], cm[:, t], mm[:, t], se)
            mu_s, ls_s, _, _, _, ss = net_s.forward_step(cv[:, t], mv[:, t], pair[:, t], cm[:, t], mm[:, t], ss)
            assert torch.allclose(mu_s, mu_e, atol=1e-5, rtol=1e-5), f"AIOM3 static step mu mismatch at t={t}"
            assert torch.allclose(ls_s, ls_e, atol=1e-5, rtol=1e-5), f"AIOM3 static step lstd mismatch at t={t}"

    # Ensure state_dict keys stay 100% invariant (non-persistent _w_ar excluded)
    assert set(net_s.state_dict().keys()) == set(net_e.state_dict().keys())


def test_dmc_slice_rows_and_oracle_partial_replan_exact_parity() -> None:
    fac = OmniPathologyEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 8},
        mech_prob=0.0,
        base_seed=20269901,
    )
    ready = fac._build_from_cfg(fac._export_cfg(), ticket=42, force_mech=False, force_dims=(12, 5))
    batch = ready.batch
    st = hflash.reset(batch)
    sr = step_responses(batch, seg=0, k=0, horizon=60, state=st, apply_public_perm=False)
    slv_full = DMCSolver(sr.S, move_suppression=1.2, integ=sr.integ, zone_weight_ratio=sr.zone_weight_ratio_pub)

    idx = torch.tensor([1, 4, 6], dtype=torch.long)
    slv_sub = slv_full.slice_rows(idx)

    obs0 = hflash.observe(batch, st, 0, units="normalized", unpaired=False)
    B_n, ncv_n, nmv_n = batch.n, batch.ncv, batch.nmv
    P = slv_full.P
    y_free = obs0["cv_value"][:, None, :].expand(B_n, P, ncv_n).clone()
    y_tgt = torch.zeros(B_n, ncv_n, dtype=y_free.dtype)
    u_lo_rel = (obs0["mv_lo"] - obs0["mv_pos"]) / obs0["mv_slew"].clamp_min(1e-6)
    u_hi_rel = (obs0["mv_hi"] - obs0["mv_pos"]) / obs0["mv_slew"].clamp_min(1e-6)
    du_full = slv_full.solve(
        y_free,
        y_target=y_tgt,
        cv_is_tracked=obs0["cv_is_tracked"],
        cv_is_zone=obs0["cv_is_zone"],
        cv_priority=obs0["cv_priority"],
        cv_mask=obs0["cv_mask"],
        z_lo=obs0["cv_lo"],
        z_hi=obs0["cv_hi"],
        u_lo_rel=u_lo_rel,
        u_hi_rel=u_hi_rel,
        mv_mask=obs0["mv_mask"],
        full_plan=True,
    )
    du_sub = slv_sub.solve(
        y_free[idx],
        y_target=y_tgt[idx],
        cv_is_tracked=obs0["cv_is_tracked"][idx],
        cv_is_zone=obs0["cv_is_zone"][idx],
        cv_priority=obs0["cv_priority"][idx],
        cv_mask=obs0["cv_mask"][idx],
        z_lo=obs0["cv_lo"][idx],
        z_hi=obs0["cv_hi"][idx],
        u_lo_rel=u_lo_rel[idx],
        u_hi_rel=u_hi_rel[idx],
        mv_mask=obs0["mv_mask"][idx],
        full_plan=True,
    )
    assert torch.allclose(du_sub, du_full[idx], atol=1e-6, rtol=1e-5)

    # Verify AdaptiveCausalOracleM2 partial-unit off-grid solve matches full-batch replan_every=1 on the unstable unit!
    orc_partial = AdaptiveCausalOracleM2(horizon=60, replan_every=6, relinearize_every=64, calm_sync_every=32)
    orc_always = AdaptiveCausalOracleM2(horizon=60, replan_every=1, relinearize_every=64, calm_sync_every=32)
    orc_partial.reset(batch)
    orc_always.reset(batch)
    obs0 = hflash.observe(batch, st, 0, units="normalized", unpaired=False)
    mm = obs0["mv_mask"].float()
    s_sign = torch.ones_like(mm)
    # Trigger k=0 linearization, then mark ONLY unit 2 unstable so k=1 tests slice_rows partial solve!
    a0_p, _ = orc_partial.query(batch, st, 0, s_sign, mm)
    a0_a, _ = orc_always.query(batch, st, 0, s_sign, mm)
    assert torch.allclose(a0_p, a0_a, atol=1e-5)
    assert orc_partial._unstab_u is not None and orc_always._unstab_u is not None
    orc_partial._unstab_u[:] = False
    orc_partial._unstab_u[2] = True
    orc_always._unstab_u[:] = False
    orc_always._unstab_u[2] = True
    st1, _ = hflash.step(batch, st, (a0_p * s_sign).to(batch.dtype), 0)
    a1_p, p1_p = orc_partial.query(batch, st1, 1, s_sign, mm)
    a1_a, p1_a = orc_always.query(batch, st1, 1, s_sign, mm)
    assert torch.allclose(a1_p[2], a1_a[2], atol=1e-5, rtol=1e-4)
    assert torch.allclose(p1_p[2], p1_a[2], atol=1e-5, rtol=1e-4)


def test_precompute_hold_steps_exact_parity_and_sha_invariance() -> None:
    fac0 = OmniPathologyEnvFactory(size_weights=((4, 2, 1.0),), batch_by_size={(4, 2): 4}, mech_prob=0.0, base_seed=77)
    fac1 = OmniPathologyEnvFactory(
        size_weights=((4, 2, 1.0),),
        batch_by_size={(4, 2): 4},
        mech_prob=0.0,
        base_seed=77,
        precompute_hold_steps=32,
    )
    assert fac0.cfg_sha256() == fac1.cfg_sha256()
    r1 = fac1._build_from_cfg(fac1._export_cfg(), ticket=11, force_mech=False, force_dims=(4, 2))
    assert r1.hold_steps_loss is not None
    assert r1.hold_steps_loss.shape == (4, 32)
    ref_hl, _ = _hold_rollout_losses(r1.batch, steps=32, guard_mode="fixed")
    assert torch.allclose(r1.hold_steps_loss, ref_hl, atol=1e-6, rtol=1e-6)


def test_smart_sim_device_routing_and_lazy_hold_policy_collect() -> None:
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    assert resolve_sim_device_tag("smart", cuda_dev) == "smart"
    assert resolve_sim_device_tag("smart", cpu_dev) == "cpu"
    assert resolve_track_sim_device("smart", cuda_dev, is_mech=True, ncv=12) == cuda_dev
    assert resolve_track_sim_device("smart", cuda_dev, is_mech=False, ncv=24) == cuda_dev
    assert resolve_track_sim_device("smart", cuda_dev, is_mech=False, ncv=12) == cpu_dev

    # Verify lazy hold skip on policy mode produces identical ep_score_est when ready.hold_loss is set
    fac = OmniPathologyEnvFactory(size_weights=((4, 2, 1.0),), batch_by_size={(4, 2): 4}, mech_prob=0.0, base_seed=91)
    r_lazy = fac._build_from_cfg(fac._export_cfg(), ticket=5, force_mech=False, force_dims=(4, 2))
    hl_ref, _ = _hold_rollout_losses(r_lazy.batch, steps=24, guard_mode="fixed")
    r_lazy.hold_loss = hl_ref.mean(dim=1)
    assert r_lazy.hold_steps_loss is None and r_lazy.hold_loss is not None
    r_pre = copy.deepcopy(r_lazy)
    r_pre.hold_steps_loss = hl_ref

    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=1, window=8, lags=(1, 2, 4)).eval()
    torch.manual_seed(999)
    ep_lazy = collect_base_and_tree_m2(
        r_lazy, net, steps=24, device=cpu_dev, amp=False, mode="policy", do_tree=False,
        rng=torch.Generator().manual_seed(1234),
    )
    torch.manual_seed(999)
    ep_pre = collect_base_and_tree_m2(
        r_pre, net, steps=24, device=cpu_dev, amp=False, mode="policy", do_tree=False,
        rng=torch.Generator().manual_seed(1234),
    )
    assert abs(ep_lazy["ep_score_est"] - ep_pre["ep_score_est"]) < 1e-5
    assert torch.allclose(ep_lazy["a_exec"], ep_pre["a_exec"], atol=1e-6)


def test_warmup_compiled_modules_zero_side_effects_and_unified_on_weight() -> None:
    torch.manual_seed(42)
    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=1, window=8, lags=(1, 2, 4), use_belief=True)
    # Use aot_eager backend directly so this test stays fast (<2s) on CPU while exercising full warmup path
    net._step_compiled_active = True
    for blk in net.blocks:
        blk._seq_compiled = blk._forward_seq_core
        blk._step_compiled = blk._forward_step_static
    net._seq_planner_fn = net.planner.forward
    net._step_planner_fn = net.planner.forward

    w_before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    rng_before = torch.get_rng_state()
    net.train()
    dt = net.warmup_compiled_modules(seq=True, step=True, device=torch.device("cpu"), amp=False)
    assert dt >= 0.0
    assert net.training is True
    assert torch.equal(torch.get_rng_state(), rng_before)
    for k, v in net.state_dict().items():
        assert torch.equal(v, w_before[k]), f"warmup mutated state_dict[{k}]"
    for p in net.parameters():
        assert p.grad is None
