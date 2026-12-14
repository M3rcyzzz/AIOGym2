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
    for k in range(128):
        obs = hflash.observe(b, st_b, k, units="normalized", unpaired=False)
        a_p = ctl3.act(obs)
        rec.record(obs, a_p)
        st_b, _ = hflash.step(b, st_b, a_p.to(device=b.device, dtype=b.dtype), k)
    rep = learner.adapt_from_episodes([rec.build_episode()], ttt_steps=6, policy_steps=4, max_seq_len=128)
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


def test_explicit_obs_units_isolation_and_controller_inplace_safety():
    """Issues #175 & #173 (controller side): explicit PublicSpec.units removes cross-plant age/is_flat leakage,
    and in-place caller mutation of returned actions must never corrupt controller `_prev_act` memory."""
    import hflash
    from aio.dense_apc import DenseAPCController, DenseAPCNet, encode_public_obs
    from aio.dense_v3 import DenseAPCControllerV3, DenseAPCNetV3
    from aio.m2_net import AIOM2Controller, AIOM2Net, encode_public_obs_m2
    from hflash.protocol.obs import PublicSpec, build_obs

    def _packet(span: float, dt_val: float, units: str):
        one = torch.ones(2, 2)
        y = torch.tensor([[0.875, -0.625], [0.25, 0.75]])
        k = one.clone()
        k[1] = float(span)
        return build_obs(
            y=y,
            prev_y=y,
            target=0.0 * one,
            prev_target=0.0 * one,
            lo=-2.0 * one,
            hi=2.0 * one,
            scale=one,
            cv_mask=one,
            cv_is_tracked=one,
            cv_is_zone=0.0 * one,
            cv_is_dv=0.0 * one,
            cv_known=one,
            cv_age=torch.tensor([[2.0, 0.0], [2.0, 0.0]]),
            cv_priority=one,
            u=0.0 * one,
            prev_u=0.0 * one,
            u_lo=-k,
            u_hi=k,
            slew=0.125 * k,
            mv_mask=one,
            pairing=torch.eye(2)[None].repeat(2, 1, 1),
            gain_sign=one,
            dt=torch.full((2,), float(dt_val)),
            units=units,
        )

    # 1. Neighbor MV span must NEVER alter plant 0 age_steps or is_flat under physical units (dt=0.125, 1.0, 10.0)
    for dt_val in (0.125, 1.0, 10.0):
        obs_a = _packet(1.0, dt_val, "physical")
        obs_b = _packet(2.0, dt_val, "physical")
        obs_single = {k: v[:1] for k, v in obs_a.items()}
        for enc_fn, is_m2 in ((encode_public_obs_m2, True), (encode_public_obs, False)):
            fa = enc_fn(obs_a, units="physical")[0][0, 0]
            fb = enc_fn(obs_b, units="physical")[0][0, 0]
            fs = enc_fn(obs_single, units="physical")[0][0, 0]
            assert torch.allclose(fa, fb, atol=0.0, rtol=0.0)
            assert torch.allclose(fa, fs, atol=0.0, rtol=0.0)
            assert abs(float(fa[17].expm1().item()) - 2.0) < 1e-5
            if is_m2:
                assert float(fa[20].item()) == 0.0  # age_steps=2.0 >= 0.5 -> NOT flat!

    # 2. Same physical process wrapped in normalized vs physical produces identical encoded features
    obs_phys = _packet(2.0, 0.125, "physical")
    obs_norm = _packet(1.0, 0.125, "normalized")
    # For plant 0 (span=1, scale=1, target=0), normalized and physical tensors are identical EXCEPT cv_age (2 steps vs 0.25s)
    f_phys = encode_public_obs_m2(obs_phys, units="physical")[0][0, 0]
    f_norm = encode_public_obs_m2(obs_norm, units="normalized")[0][0, 0]
    assert torch.allclose(f_phys, f_norm, atol=1e-6)

    # 3. Byte-identical tensors with different PublicSpec.units MUST be distinguished (0.25 steps vs 2.0 steps)
    obs_ident = _packet(1.0, 0.125, "physical")  # cv_age[0,0]=0.25, u_lo=-1, u_hi=1, band=1
    f_as_phys = encode_public_obs_m2(obs_ident, units="physical")[0][0, 0]
    f_as_norm = encode_public_obs_m2(obs_ident, units="normalized")[0][0, 0]
    assert abs(float(f_as_phys[17].expm1().item()) - 2.0) < 1e-5 and float(f_as_phys[20].item()) == 0.0
    assert abs(float(f_as_norm[17].expm1().item()) - 0.25) < 1e-5 and float(f_as_norm[20].item()) == 1.0

    # 4. Controller-level check: all 4 controllers isolate neighbor span under reset(PublicSpec(..., units="physical"))
    #    AND isolate caller in-place action mutation (`z.zero_()`) across 16 closed-loop steps (#173)
    dev = torch.device("cpu")
    torch.manual_seed(917264)
    lags = (1, 2, 4, 8, 16)
    m2 = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=lags, max_lag=16).eval()
    m3 = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=lags, max_lag=16).eval()
    v3 = DenseAPCNetV3(d=32, n_layers=2, n_heads=4, d_pair=16, window=32, lags=lags, pair_lags=lags).eval()
    v1 = DenseAPCNet(d=32, n_layers=2, n_heads=4, d_pair=16, window=32, lags=lags, pair_lags=lags).eval()
    with torch.no_grad():
        m2.planner.mu_init[-1].weight.normal_(0.0, 0.25)
        m3.planner.mu_init[-1].weight.normal_(0.0, 0.25)
        v3.mu_coarse[-1].weight.normal_(0.0, 0.25)
        v1.mu_head[-1].weight.normal_(0.0, 0.25)

    for net, ctl_cls in (
        (m2, AIOM2Controller),
        (m3, AIOM3Controller),
        (v3, DenseAPCControllerV3),
        (v1, DenseAPCController),
    ):
        # 4a. Neighbor MV span invariance under physical units
        for dt_val in (0.125, 1.0, 10.0):
            c_a = ctl_cls(net, device=dev, amp=False)
            c_b = ctl_cls(net, device=dev, amp=False)
            spec_p = PublicSpec(ncv=2, nmv=2, dt=dt_val, units="physical")
            c_a.reset(spec_p)
            c_b.reset(spec_p)
            act_a = c_a.act(_packet(1.0, dt_val, "physical"))
            act_b = c_b.act(_packet(2.0, dt_val, "physical"))
            assert float((act_a[0] - act_b[0]).abs().max().item()) == 0.0

        # 4b. In-place mutation of returned action must NOT alter controller memory (#173)
        b = hflash.build(2, seed=20_269_333, dims=(6, 3), family="standard_v2", device="cpu")
        c_ref = ctl_cls(net, device=dev, amp=False)
        c_mut = ctl_cls(net, device=dev, amp=False)
        c_ref.reset(PublicSpec(ncv=b.ncv, nmv=b.nmv, dt=1.0, units="normalized"))
        c_mut.reset(PublicSpec(ncv=b.ncv, nmv=b.nmv, dt=1.0, units="normalized"))
        st = hflash.reset(b)
        for k in range(16):
            obs = hflash.observe(b, st, k, units="normalized", unpaired=False)
            a_ref = c_ref.act(obs)
            a_mut = c_mut.act(obs)
            assert float((a_ref - a_mut).abs().max().item()) == 0.0
            sent = a_ref.clone()
            if k == 5:
                sent.zero_()
                a_mut.zero_()  # mutate returned tensor in-place!
            st, _ = hflash.step(b, st, sent.to(b.dtype), k)


def test_265_m3_world_pred_band_alignment_legacy_conversion_and_no_double_scale(tmp_path):
    """#265: Align M.3 DeployableWorldHeadM3 to observation-bandwidth `dy/band` units, convert legacy
    `dy/tol` checkpoints via unclipped `raw_band_over_tol`, keep M.2 PublicWorldTTTHead untouched,
    and avoid double-scaling legacy already-adapted resumable bundles."""
    import copy
    import sys
    import torch.nn.functional as F
    import hflash
    from hflash.bench.suites import build_suite_batches
    from hflash.protocol.obs import build_obs
    from aio import m2_train as tr
    from aio.field_adapt import FieldTelemetryRecorder, OnlineFieldLearner, _resumable_bundle_digest
    from aio.m2_net import AIOM2Net, AuxWorldHeadsM2
    from aio.nodiff_env import ReadyBatch

    torch.set_num_threads(1)
    cpu = torch.device("cpu")

    def _run_handover(units: str, band: float, *, mode: str, head_units: str):
        net = AIOM3Net(
            d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2,
            window=96, lags=(1, 2, 4, 8, 16), max_lag=16, world_pred_units=head_units,
        ).eval()
        delta_phys = 2.0 if mode == "tracked" else 4.0
        delta_head = delta_phys if head_units == "tol" else (delta_phys / band)
        with torch.no_grad():
            for p in net.world_pred.parameters():
                p.zero_()
            net.world_pred.edge_sens[-1].bias.fill_(8.0 * torch.atanh(torch.tensor(delta_head / 8.0)))
        learner = OnlineFieldLearner(net, device=cpu)
        e = torch.ones(1, 1)
        z = e * 0.0

        def _rec(request: float):
            rec = FieldTelemetryRecorder(units=units, action_source="confirmed_command")
            for k in range(17):
                a = request if k == 0 else 0.0
                if mode == "tracked":
                    val = lambda j: -2.0 * e + 2.0 * request * (j > 0) * e
                    lo, hi, is_t, is_z = -20.0 * e, 20.0 * e, e, z
                else:
                    val = lambda j: -5.0 * e + 4.0 * request * (j > 0) * e
                    lo, hi, is_t, is_z = -band * e, band * e, z, e
                pos = lambda j: 0.5 * e + 0.1 * request * (j > 0) * e
                obs = build_obs(
                    y=val(k), prev_y=val(k - 1), target=z, prev_target=z, lo=lo, hi=hi,
                    scale=band * e, tol=e, cv_mask=e, cv_is_tracked=is_t, cv_is_zone=is_z,
                    cv_is_dv=z, cv_known=e, cv_age=z, cv_priority=e,
                    u=pos(k), prev_u=pos(k - 1), u_lo=z, u_hi=e, slew=0.1 * e,
                    mv_mask=e, pairing=e[:, None], gain_sign=e, dt=e[0], units=units,
                )
                rec.record(obs, a * e, step_index=k)
            return rec.build_episode()

        h = torch.zeros(1, 17, 1, 48)
        p = torch.zeros(1, 17, 1, 1, 16)
        with torch.no_grad():
            ep0, ep1 = _rec(0.0), _rec(1.0)
            c0 = float(learner._compute_imagined_cost(ep0, h[:, :1], p[:, :1], ep0.a_can[:, :1], 0, 1))
            c1 = float(learner._compute_imagined_cost(ep1, h[:, :1], p[:, :1], ep1.a_can[:, :1], 0, 1))
            aud = learner._compute_ttt_loss_audit(ep1, h, p, ep1.a_can, 0, 17, require_fresh_response=True)
        assert c1 < c0 and abs(c1 - 0.040) < 1e-4
        assert max(aud["horizon_loss_sum"]) < 1e-5

    # 1. Tracked + zone handover across normalized/physical, new 'band' & legacy 'tol', and unclipped ratios (0.25, 500)
    for u in ("normalized", "physical"):
        for b in (1.0, 4.0):
            _run_handover(u, b, mode="tracked", head_units="band")
            _run_handover(u, b, mode="tracked", head_units="tol")
            _run_handover(u, b, mode="zone", head_units="band")
            _run_handover(u, b, mode="zone", head_units="tol")
        _run_handover(u, 0.25, mode="tracked", head_units="tol")
        _run_handover(u, 500.0, mode="tracked", head_units="tol")

    # 2. Legacy checkpoint (missing `world_pred_units` in policy_cfg) loads as 'tol'; new checkpoint loads as 'band'
    net_new = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    ck_new = tmp_path / "m3_new.pt"
    save_aio_m3_ckpt(str(ck_new), net_new)
    ld_new, _ = load_aio_m3_policy(str(ck_new), device=cpu)
    assert ld_new.world_pred_units == "band" and ld_new.world_pred.output_units == "band"

    ck_old = tmp_path / "m3_legacy.pt"
    raw_ck = torch.load(str(ck_new), map_location="cpu", weights_only=False)
    raw_ck["policy_cfg"].pop("world_pred_units", None)
    torch.save(raw_ck, str(ck_old))
    ld_old, _ = load_aio_m3_policy(str(ck_old), device=cpu)
    assert ld_old.world_pred_units == "tol" and ld_old.world_pred.output_units == "tol"

    # 3. M.2 from-scratch PublicWorldTTTHead stays 'band' and is NEVER rescaled
    m2 = AIOM2Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    l_m2 = OnlineFieldLearner(m2, device=cpu)
    assert getattr(l_m2.ttt_head, "output_units", None) == "band"
    with torch.no_grad():
        for p in l_m2.ttt_head.parameters():
            p.zero_()
        l_m2.ttt_head.edge_sens[-1].bias.fill_(8.0 * torch.atanh(torch.tensor(0.5 / 8.0)))  # dy/band = +0.5 for band=4
    e, z = torch.ones(1, 1), torch.zeros(1, 1)
    rec_m2 = FieldTelemetryRecorder(units="physical", action_source="confirmed_command")
    for k in range(17):
        a = 1.0 if k == 0 else 0.0
        y_k = -2.0 * e + 2.0 * (k > 0) * e
        y_p = -2.0 * e + 2.0 * (k - 1 > 0) * e
        u_k = 0.5 * e + 0.1 * (k > 0) * e
        u_p = 0.5 * e + 0.1 * (k - 1 > 0) * e
        obs = build_obs(
            y=y_k, prev_y=y_p, target=z, prev_target=z, lo=-20.0 * e, hi=20.0 * e,
            scale=4.0 * e, tol=e, cv_mask=e, cv_is_tracked=e, cv_is_zone=z,
            cv_is_dv=z, cv_known=e, cv_age=z, cv_priority=e,
            u=u_k, prev_u=u_p, u_lo=z, u_hi=e, slew=0.1 * e,
            mv_mask=e, pairing=e[:, None], gain_sign=e, dt=e[0], units="physical",
        )
        rec_m2.record(obs, a * e, step_index=k)
    ep_m2 = rec_m2.build_episode()
    with torch.no_grad():
        c_m2 = float(l_m2._compute_imagined_cost(ep_m2, torch.zeros(1, 1, 1, 48), torch.zeros(1, 1, 1, 1, 16), ep_m2.a_can[:, :1], 0, 1))
    assert abs(c_m2 - 0.040) < 1e-4

    # 4. Legacy pre-#265 resumable bundle (missing `ttt_head_units`) already fine-tuned on-site avoids double-scaling!
    l_tol_src = OnlineFieldLearner(copy.deepcopy(ld_old), device=cpu)
    st_bundle = l_tol_src.export_resumable_state()
    assert st_bundle["ttt_head_units"] == "tol"
    # Simulate a legacy bundle saved after on-site band-coordinate fine-tuning (no `ttt_head_units` key)
    st_legacy = copy.deepcopy(st_bundle)
    st_legacy.pop("ttt_head_units", None)
    st_legacy["version"] = 1
    st_legacy["bundle_digest"] = _resumable_bundle_digest(st_legacy)
    l_tol_dst = OnlineFieldLearner(copy.deepcopy(ld_old), device=cpu)
    l_tol_dst.load_resumable_state(st_legacy)
    assert l_tol_dst.ttt_head.output_units == "band"

    # 5. Real collect_base_and_tree_m2 -> train_base_step_m2 vs FieldTelemetryRecorder target parity on synth-12x5!
    seed, T, B = 509419, 48, 8
    torch.manual_seed(seed + 8001)
    net_a = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=96, lags=(1, 2, 4, 8, 16), max_lag=16).eval()
    aux = AuxWorldHeadsM2(d=48, d_pair_in=16)
    q, = build_suite_batches("synth-12x5", n_units=B, n_windows=1, seed=seed, device="cpu")
    batch = ReadyBatch(batch=q, teacher=None, dims=(q.ncv, q.nmv), is_mech=False, seed=seed, stay_windows=1, unpaired=torch.zeros(B, dtype=torch.bool))
    ref = tr.extract_privileged_snapshot
    clean = []

    def _obs_hook(b, s, prev, k, **kw):
        out = ref(b, s, prev, k, **kw)
        d = s.clone()
        d.y.copy_(d.yt)
        d.prev_y.copy_(prev)
        d.bad.zero_()
        d.dropped.zero_()
        d.age.zero_()
        clean.append(hflash.observe(b, d, k, units="physical", apply_phys_map=False))
        return out

    tr.extract_privileged_snapshot = _obs_hook
    try:
        ep = tr.collect_base_and_tree_m2(
            batch, net_a, steps=T, device=cpu, amp=False, mode="prbs", pair_drop_prob=0.0,
            do_tree=False, rng=torch.Generator().manual_seed(seed + 83), sim_device="cpu",
        )
    finally:
        tr.extract_privileged_snapshot = ref

    pre, fields = {}, {}
    orig_sl1 = F.smooth_l1_loss

    def _sl1_hook(x, y, *args, **kw):
        caller = sys._getframe(1)
        fn = caller.f_code.co_name
        loc = caller.f_locals
        if fn == "train_base_step_m2" and "dy_t_w" in loc and loc["dy_t_w"] is y:
            pre[int(loc["h_off_w"])] = (y.detach().clone(), loc["valid_w"].detach().clone())
        if fn == "_compute_ttt_loss_audit" and loc.get("dy_true") is y:
            fields[int(loc["h_off"])] = (y.detach().clone(), loc["valid"].detach().clone() > 0.0)
        return orig_sl1(x, y, *args, **kw)

    F.smooth_l1_loss = _sl1_hook
    try:
        opt = torch.optim.SGD([*net_a.parameters(), *aux.parameters()], lr=0.0)
        tr.train_base_step_m2(
            net_a, copy.deepcopy(net_a), aux, opt, ep, chunk_len=T, micro_batch=B,
            oracle_coef=1.0, world_coef=0.55, plan_coef=0.85, tr_coef=0.0, amp=False, device=cpu,
        )
        learner_a = OnlineFieldLearner(net_a, device=cpu)
        rec_a = FieldTelemetryRecorder(units="physical")
        for k, o in enumerate(clean):
            sg = torch.where(o["gain_sign"] < -0.5, -1.0, 1.0)
            rec_a.record(o, sg * ep["a_exec"][:, k].float(), step_index=k)
        tape = rec_a.build_episode()
        with torch.no_grad():
            learner_a._compute_ttt_loss_audit(
                tape, torch.zeros(B, T, q.ncv, 48), torch.zeros(B, T, q.ncv, q.nmv, 16),
                tape.a_can, 0, T, require_fresh_response=True, controlled_only=True,
            )
    finally:
        F.smooth_l1_loss = orig_sl1

    for h_off in (1, 4, 16):
        a, on = pre[h_off]
        b_t, valid = fields[h_off]
        active = on & valid & (a.abs() < 19.99) & (b_t.abs() < 19.99)
        assert int(active.sum().item()) > 0
        assert float((a - b_t).abs()[active].max().item()) < 1e-4

