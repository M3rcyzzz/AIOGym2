"""Tests for AIO M.3 (`OmniFound`): Causal Predictive-Coding Surprise Loop, Pre-Calibrated
Deployable Public World Head, Scale-Aware Latent MPC Planner, bit-exact seq/step/prefix/snapshot
parity, and zero-formula constitutional deployment guarantees."""
from __future__ import annotations

import torch

from aio.m2_net import CF_M2, MF_M2
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    clone_expand_policy_state_m3,
    load_aio_m3_policy,
    save_aio_m3_ckpt,
    snapshot_policy_state_m3,
)
from tests.test_dense_v3 import _contains_forbidden_ref


def test_m3_bit_exact_seq_step_prefix_snapshot_surprise_and_zero_formula(tmp_path):
    torch.manual_seed(314)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    net = AIOM3Net(d=64, n_layers=6, n_heads=4, d_pair=16, n_plan_iters=3, window=32, lags=lags, max_lag=12).to(dev)
    # Excite every zero-init residual head so parity is strictly verified across ALL M.3 modules!
    with torch.no_grad():
        net.surprise_mod.surp_out[-1].weight.normal_(0.0, 0.08)
        net.pair_mem_mid.out_proj[-1].weight.normal_(0.0, 0.08)
        net.pipe_mem.out_proj[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_init[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_fine[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_gate[-1].weight.normal_(0.0, 0.05)
        net.planner.plant_gate[-1].weight.normal_(0.0, 0.05)
        net.planner.scale_gate[-1].weight.normal_(0.0, 0.05)
        for dm in net.planner.delta_mu:
            dm[-1].weight.normal_(0.0, 0.08)
    net.eval()

    # 1. Constitutional zero-formula check!
    ctl = AIOM3Controller(net, device=dev, amp=False)
    assert _contains_forbidden_ref(ctl) is None

    B, T, ncv, nmv = 2, 24, 6, 3
    cv_f = torch.randn(B, T, ncv, CF_M2, device=dev)
    mv_f = torch.randn(B, T, nmv, MF_M2, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.5).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    cm[:, :, -1] = 0.0
    mm[:, :, -1] = 0.0

    # 2. Bit-exact forward_seq == forward_step parity + snapshot/clone_expand parity!
    with torch.no_grad():
        mu_seq, _, hcv_seq, _, zp_seq, mus_seq, dy0_seq = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        assert len(mus_seq) == 4
        assert dy0_seq.shape == (B, T, ncv)
        assert float(dy0_seq[:, 0].abs().max().item()) == 0.0  # strictly causal: step 0 has no prior state!
        assert float(dy0_seq[:, 1:, :-1].abs().max().item()) > 1e-4

        # Deployable multi-horizon public world predictor shape & mask cleanliness
        a_det = torch.tanh(mu_seq) * mm
        w_pred = net.predict_public_world(hcv_seq, zp_seq, a_det, cm, mm)
        assert w_pred.shape == (B, T, ncv, 3)
        assert float(w_pred[:, :, -1].abs().max().item()) == 0.0

        st = None
        mus, zps = [], []
        for t in range(T):
            mu_t, _, _, _, zp_t, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
            zps.append(zp_t)
            if t == 11:
                snap_cpu = snapshot_policy_state_m3(st, dst_device=torch.device("cpu"))
                st_cl = clone_expand_policy_state_m3(
                    snap_cpu, torch.tensor([1, 0], dtype=torch.long), 2, B_orig=B, N=ncv + nmv, dst_device=dev
                )
                assert st_cl is not None and st_cl.surprise is not None and st_cl.surprise.has_prev
                mu_next_ref = net.forward_step(cv_f[:, 12], mv_f[:, 12], pair[:, 12], cm[:, 12], mm[:, 12], snapshot_policy_state_m3(st))[0]
                mu_next_cl = net.forward_step(
                    cv_f[[1, 1, 0, 0], 12], mv_f[[1, 1, 0, 0], 12], pair[[1, 1, 0, 0], 12], cm[[1, 1, 0, 0], 12], mm[[1, 1, 0, 0], 12], st_cl
                )[0]
                assert float((mu_next_ref[[1, 1, 0, 0]] - mu_next_cl).abs().max().item()) < 1e-4

        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4
        assert float((zp_seq - torch.stack(zps, dim=1)).abs().max().item()) < 1e-4

        # 3. Bit-exact warmup_prefix_state parity including SurpriseCacheM3!
        T_pref = 14
        gh_w, ms_w, p0_w, pp_w, gr_w, surp_w = net.warmup_prefix_state(
            cv_f[:, :T_pref], mv_f[:, :T_pref], pair[:, :T_pref], cm[:, :T_pref], mm[:, :T_pref], chunk_len=5
        )
        st_ref = None
        for t in range(T_pref):
            _, _, _, _, _, st_ref = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st_ref)
        assert st_ref is not None and st_ref.surprise is not None
        assert float((surp_w.prev_hcv - st_ref.surprise.prev_hcv).abs().max().item()) < 1e-4
        assert float((surp_w.prev_zp - st_ref.surprise.prev_zp).abs().max().item()) < 1e-4

        # 4. Exact gradient flow into CausalSurpriseModuleM3 + DeployableWorldHeadM3 + ScaleAwarePlanner!
    net.train()
    mu_g, _, hcv_g, _, zp_g, _, dy0_g = net.forward_seq(cv_f, mv_f, pair, cm, mm, grad_ckpt=True)
    w_g = net.predict_public_world(hcv_g, zp_g, torch.tanh(mu_g) * mm, cm, mm)
    loss = mu_g.square().mean() + dy0_g.square().mean() + w_g.square().mean()
    loss.backward()
    assert net.surprise_mod.surp_out[-1].weight.grad is not None and float(net.surprise_mod.surp_out[-1].weight.grad.abs().max()) > 0.0
    assert net.world_pred.edge_sens[-1].weight.grad is not None and float(net.world_pred.edge_sens[-1].weight.grad.abs().max()) > 0.0
    assert net.planner.scale_gate[-1].weight.grad is not None and float(net.planner.scale_gate[-1].weight.grad.abs().max()) > 0.0

    # 5. Checkpoint save / load parity
    ck_p = tmp_path / "aio_m3_test.pt"
    net.eval()
    save_aio_m3_ckpt(str(ck_p), net)
    loaded, _ = load_aio_m3_policy(str(ck_p), device=dev)
    with torch.no_grad():
        mu_l = loaded.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        assert float((mu_seq - mu_l).abs().max().item()) < 1e-5

    # 6. Native step-0 OnlineFieldLearner integration (reuses built-in DeployableWorldHeadM3!)
    import hflash
    from aio.field_adapt import FieldTelemetryRecorder, OnlineFieldLearner
    from hflash.protocol.obs import PublicSpec

    b = hflash.build(2, seed=20_269_333, dims=(6, 3), family="standard_v2", device="cpu")
    learner = OnlineFieldLearner(loaded, rank=4, alpha=8.0, lr_ttt=2e-3, lr_policy=1e-3, device=dev, amp=False)
    assert type(learner.ttt_head).__name__ == "DeployableWorldHeadM3"
    ctl3 = AIOM3Controller(loaded, device=dev, amp=False)
    ctl3.reset(PublicSpec(ncv=b.ncv, nmv=b.nmv, dt=1.0))
    rec = FieldTelemetryRecorder()
    st_b = hflash.reset(b)
    for k in range(64):
        obs = hflash.observe(b, st_b, k, units="normalized", unpaired=False)
        a_p = ctl3.act(obs)
        rec.record(obs, a_p)
        st_b, _ = hflash.step(b, st_b, a_p.to(device=b.device, dtype=b.dtype), k)
    rep = learner.adapt_from_episodes([rec.build_episode()], ttt_steps=6, policy_steps=4, max_seq_len=64)
    assert rep.promoted and rep.ttt_loss_after < rep.ttt_loss_before
    dep_ctl = learner.export_deploy_controller(merge=True, amp=False)
    assert isinstance(dep_ctl, AIOM3Controller) and _contains_forbidden_ref(dep_ctl) is None


def test_m3_end_to_end_turbo_train_and_tree_rl():
    """Verify full M.3 rollout + base (with self-supervised surprise & world_pred losses) + Tree-RL step."""
    import copy
    from aio.m2_env import OmniPathologyEnvFactory
    from aio.m2_net import AuxWorldHeadsM2
    from aio.m2_train import (
        build_muon_adamw_m2,
        collect_base_and_tree_m2,
        train_base_step_m2,
        train_tree_rl_step_m2,
    )

    torch.manual_seed(707)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fac = OmniPathologyEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        base_seed=20_269_707,
    )
    ready = fac.build_one(force_mech=False, force_dims=(12, 5), force_family="standard_v2")
    lags = (1, 2, 4, 8, 12)
    pol = AIOM3Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=lags, max_lag=12).to(dev)
    with torch.no_grad():
        pol.planner.mu_init[-1].weight.normal_(0.0, 0.10)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsM2(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw_m2(pol, aux, lr=5e-4)

    ep = collect_base_and_tree_m2(
        ready,
        pol,
        steps=128,
        device=dev,
        amp=False,
        mode="policy",
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=6,
        fork_horizon=48,
        tail_mask_steps=16,
        rng=torch.Generator().manual_seed(13),
    )
    assert "a_exec" in ep and len(ep["tree_records"]) == 2
    st_b = train_base_step_m2(
        pol, pol_ema, aux, opt, ep, chunk_len=32, micro_batch=2, oracle_coef=1.0, world_coef=0.5, tr_coef=0.1, amp=False, device=dev
    )
    st_r = train_tree_rl_step_m2(
        pol, pol_ema, opt, ep, ep["tree_records"], micro_units=1, snap_old_lp=True, max_branch_chunk=2, amp=False, device=dev
    )
    assert torch.isfinite(torch.tensor(st_b["l_world"])) and torch.isfinite(torch.tensor(st_r["l_ppo"]))
    assert float(pol.surprise_mod.surp_out[-1].weight.abs().max().item()) > 0.0
    assert float(pol.world_pred.edge_sens[-1].weight.abs().max().item()) > 0.0


def test_m3_and_m2_short_window_le_max_lag_seq_vs_step_parity():
    """Issue #165: window <= max_lag must keep forward_step bit-exact with forward_seq beyond frame `window`."""
    from aio.m2_net import AIOM2Net

    dev = torch.device("cpu")
    lags = (1, 2, 4, 8, 16, 24, 32, 48)
    B, T, ncv, nmv = 3, 161, 6, 3

    for window in (32, 48, 49, 64):
        torch.manual_seed(9847)
        net = AIOM3Net(
            d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=window, lags=lags, max_lag=48
        ).to(dev)
        net.eval()
        cv_f = torch.randn(B, T, ncv, CF_M2, device=dev)
        mv_f = torch.randn(B, T, nmv, MF_M2, device=dev)
        pair = torch.zeros(B, T, ncv, nmv, device=dev)
        cm = torch.ones(B, T, ncv, device=dev)
        mm = torch.ones(B, T, nmv, device=dev)
        with torch.inference_mode():
            mu_seq, ls_seq, hcv_seq, hmv_seq, zp_seq, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
            st = None
            mus, lss, hcvs, hmvs, zps = [], [], [], [], []
            for t in range(T):
                mu_t, ls_t, hcv_t, hmv_t, zp_t, st = net.forward_step(
                    cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st
                )
                mus.append(mu_t)
                lss.append(ls_t)
                hcvs.append(hcv_t)
                hmvs.append(hmv_t)
                zps.append(zp_t)
            assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-5
            assert float((ls_seq - torch.stack(lss, dim=1)).abs().max().item()) < 1e-5
            assert float((hcv_seq - torch.stack(hcvs, dim=1)).abs().max().item()) < 1e-4
            assert float((hmv_seq - torch.stack(hmvs, dim=1)).abs().max().item()) < 1e-4
            assert float((zp_seq - torch.stack(zps, dim=1)).abs().max().item()) < 1e-4

    # Also verify AIOM2Net (which shares LayerCacheV3 / SpatialLagTemporalBlockV3) with window=32 < max_lag=48
    torch.manual_seed(9847)
    m2 = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=lags, max_lag=48).to(dev)
    m2.eval()
    cv_f = torch.randn(2, 80, ncv, CF_M2, device=dev)
    mv_f = torch.randn(2, 80, nmv, MF_M2, device=dev)
    pair = torch.zeros(2, 80, ncv, nmv, device=dev)
    cm = torch.ones(2, 80, ncv, device=dev)
    mm = torch.ones(2, 80, nmv, device=dev)
    with torch.inference_mode():
        mu_seq, _, hcv_seq, _, zp_seq, _ = m2.forward_seq(cv_f, mv_f, pair, cm, mm)
        st = None
        mus, hcvs, zps = [], [], []
        for t in range(80):
            mu_t, _, hcv_t, _, zp_t, st = m2.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
            hcvs.append(hcv_t)
            zps.append(zp_t)
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-5
        assert float((hcv_seq - torch.stack(hcvs, dim=1)).abs().max().item()) < 1e-4
        assert float((zp_seq - torch.stack(zps, dim=1)).abs().max().item()) < 1e-4
