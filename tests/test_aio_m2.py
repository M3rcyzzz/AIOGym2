"""Comprehensive tests for AIO M.2 (`OmniPlan`) architecture, pathology curriculum,
adaptive causal oracle, and long-horizon tail-masked counterfactual RL trainer."""
from __future__ import annotations

import copy

import torch

import hflash
from aio.m2_env import (
    AdaptiveCausalOracleM2,
    AsyncPathologyPrefetcher,
    OmniPathologyEnvFactory,
    evaluate_classical_pathologies_m2,
    extract_fault_targets_m2,
    fast_calm_free_response_linear,
    fast_step_responses_linear,
)
from aio.m2_net import (
    AIOM2Controller,
    AIOM2Net,
    AuxWorldHeadsM2,
    CF_M2,
    MF_M2,
    clone_expand_policy_state_m2,
    encode_public_obs_m2,
    load_aio_m2_policy,
    save_aio_m2_ckpt,
    snapshot_policy_state_m2,
)
from hflash.control.dmc import effective_horizon, step_responses
from hflash.control.oracle import ExactLinearNow
from aio.m2_train import (
    build_muon_adamw_m2,
    collect_base_and_tree_m2,
    train_base_step_m2,
    train_tree_rl_step_m2,
)
from tests.test_dense_v3 import _contains_forbidden_ref


def test_m2_obs_invariance_sign_mirror_and_fault_cues():
    torch.manual_seed(11)
    B, ncv, nmv = 2, 6, 3
    y = torch.tensor([[1.0, 2.0, 0.5, 0.0, 3.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    py = torch.tensor([[1.0, 1.8, 0.5, 0.0, 2.5, 0.0], [0.9, 1.0, 1.0, 0.0, 0.0, 0.0]])
    obs = {
        "cv_value": y,
        "cv_prev": py,
        "cv_target": torch.zeros(B, ncv),
        "cv_prev_target": torch.zeros(B, ncv),
        "cv_lo": torch.full((B, ncv), -1.0),
        "cv_hi": torch.full((B, ncv), 1.0),
        "cv_band": torch.ones(B, ncv),
        "cv_tol": torch.tensor([[1.0, 0.05, 1.0, 1.0, 0.1, 1.0]] * B),
        "cv_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 0.0]] * B),
        "cv_is_tracked": torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * B),
        "cv_is_zone": torch.tensor([[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]] * B),
        "cv_is_dv": torch.zeros(B, ncv),
        "cv_known": torch.ones(B, ncv),
        "cv_age": torch.zeros(B, ncv),
        "cv_priority": torch.ones(B, ncv),
        "mv_pos": torch.tensor([[0.2, -0.5, 0.0], [0.5, 0.0, 0.0]]),
        "mv_prev_pos": torch.tensor([[0.1, -0.5, 0.0], [0.5, 0.0, 0.0]]),
        "mv_lo": torch.full((B, nmv), -1.0),
        "mv_hi": torch.full((B, nmv), 1.0),
        "mv_slew": torch.full((B, nmv), 0.2),
        "mv_mask": torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        "pairing": torch.zeros(B, ncv, nmv),
        "gain_sign": torch.tensor([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0]]),
        "dt": torch.tensor([1.0, 1.0]),
    }
    obs["pairing"][:, 0, 0] = 1.0
    prev_act = torch.tensor([[1.0, -0.8, 0.0], [0.5, 0.0, 0.0]])
    cv_f, mv_f, pair, cm, mm, s_sgn = encode_public_obs_m2(obs, prev_act)
    assert cv_f.shape == (B, ncv, CF_M2) and mv_f.shape == (B, nmv, MF_M2)
    # CV 0 in unit 0 is flat (y == py == 1.0, age == 0, known == 1) -> is_flat (idx 20) == 1.0!
    assert float(cv_f[0, 0, 20].item()) == 1.0
    assert float(cv_f[0, 1, 20].item()) == 0.0
    # CV 0 has pub pair -> has_pub_pair (idx 21) == 1.0; CV 1 has none -> 0.0
    assert float(cv_f[0, 0, 21].item()) == 1.0 and float(cv_f[0, 1, 21].item()) == 0.0
    # MV 0 commanded +1.0 but moved (0.2-0.1)/0.2 = +0.5 -> du_slew_can=0.5, act_slip=0.5!
    assert abs(float(mv_f[0, 0, 8].item()) - 0.5) < 1e-5
    assert abs(float(mv_f[0, 0, 9].item()) - 0.5) < 1e-5
    # MV 1 had gain_sign=-1, prev_act=-0.8 -> pa_can=+0.8, du_slew_can=0 -> act_slip=+0.8!
    assert abs(float(mv_f[0, 1, 9].item()) - 0.8) < 1e-5

    # Exact engineering-unit & offset invariance
    obs_phys = dict(obs)
    obs_phys["cv_value"] = 250.0 + 37.5 * obs["cv_value"]
    obs_phys["cv_prev"] = 250.0 + 37.5 * obs["cv_prev"]
    obs_phys["cv_target"] = 250.0 + 37.5 * obs["cv_target"]
    obs_phys["cv_prev_target"] = 250.0 + 37.5 * obs["cv_prev_target"]
    obs_phys["cv_lo"] = 250.0 + 37.5 * obs["cv_lo"]
    obs_phys["cv_hi"] = 250.0 + 37.5 * obs["cv_hi"]
    obs_phys["cv_band"] = 37.5 * obs["cv_band"]
    obs_phys["cv_tol"] = 37.5 * obs["cv_tol"]
    obs_phys["mv_pos"] = 10.0 + 50.0 * obs["mv_pos"]
    obs_phys["mv_prev_pos"] = 10.0 + 50.0 * obs["mv_prev_pos"]
    obs_phys["mv_lo"] = 10.0 + 50.0 * obs["mv_lo"]
    obs_phys["mv_hi"] = 10.0 + 50.0 * obs["mv_hi"]
    obs_phys["mv_slew"] = 50.0 * obs["mv_slew"]
    cv_p, mv_p, _, _, _, _ = encode_public_obs_m2(obs_phys, prev_act)
    assert float((cv_f - cv_p).abs().max().item()) < 1e-4
    assert float((mv_f - mv_p).abs().max().item()) < 1e-4


def test_m2_bit_exact_seq_vs_step_prefix_warmup_and_clone_expand(tmp_path):
    torch.manual_seed(29)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    net = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=3, window=32, lags=lags, max_lag=12).to(dev)
    # Give non-zero weights to every zero-init residual head to verify exact parity across ALL modules!
    with torch.no_grad():
        net.pair_mem_mid.out_proj[-1].weight.normal_(0.0, 0.08)
        net.pipe_mem.out_proj[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_init[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_fine[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_gate[-1].weight.normal_(0.0, 0.05)
        net.planner.plant_gate[-1].weight.normal_(0.0, 0.05)
        for dm in net.planner.delta_mu:
            dm[-1].weight.normal_(0.0, 0.08)
    net.eval()

    # Constitutional zero-formula / zero-privileged check!
    ctl = AIOM2Controller(net, device=dev, amp=False)
    assert _contains_forbidden_ref(ctl) is None

    B, T, ncv, nmv = 2, 24, 6, 3
    cv_f = torch.randn(B, T, ncv, CF_M2, device=dev)
    mv_f = torch.randn(B, T, nmv, MF_M2, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.6).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    cm[:, :, -1] = 0.0
    mm[:, :, -1] = 0.0

    with torch.no_grad():
        mu_seq, ls_seq, hcv_seq, hmv_seq, zp_seq, mus_seq = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        assert len(mus_seq) == 4  # init + 3 refinement iterations
        st = None
        mus, zps = [], []
        for t in range(T):
            mu_t, _, _, _, zp_t, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
            zps.append(zp_t)
            if t == 11:
                st_cl = clone_expand_policy_state_m2(
                    st, torch.tensor([1, 0], dtype=torch.long), 2, B_orig=B, N=ncv + nmv, dst_device=dev
                )
                assert st_cl is not None and st_cl.pair0 is not None and st_cl.pair_mid is not None and st_cl.pipe is not None
                assert st_cl.pipe.mv_ring.shape[0] == 4
                assert float((st_cl.pipe.mv_ring[0] - st.pipe.mv_ring[1]).abs().max().item()) == 0.0
                assert float((st_cl.ms_ema.e2[2] - st.ms_ema.e2[0]).abs().max().item()) == 0.0
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4
        assert float((zp_seq - torch.stack(zps, dim=1)).abs().max().item()) < 1e-4

        # Verify warmup_prefix_state bit-exact parity with full step state at t=14!
        T_pref = 14
        gh_w, ms_w, p0_w, pp_w, gr_w = net.warmup_prefix_state(
            cv_f[:, :T_pref], mv_f[:, :T_pref], pair[:, :T_pref], cm[:, :T_pref], mm[:, :T_pref], chunk_len=5
        )
        st_ref = None
        for t in range(T_pref):
            _, _, _, _, _, st_ref = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st_ref)
        assert st_ref is not None and st_ref.pair0 is not None and st_ref.pipe is not None and st_ref.gram_ema is not None
        assert float((gh_w - st_ref.gru_h).abs().max().item()) < 1e-4
        assert float((ms_w.e1 - st_ref.ms_ema.e1).abs().max().item()) < 1e-4
        assert float((ms_w.e2 - st_ref.ms_ema.e2).abs().max().item()) < 1e-4
        assert float((p0_w.ema - st_ref.pair0.ema).abs().max().item()) < 1e-4
        assert float((net.pair_mem0._extract_km_prefix(p0_w) - net.pair_mem0._extract_km_prefix(st_ref.pair0)).abs().max().item()) < 1e-4
        assert float((net.pipe_mem._extract_prefix(pp_w) - net.pipe_mem._extract_prefix(st_ref.pipe)).abs().max().item()) < 1e-4
        assert float((gr_w - st_ref.gram_ema).abs().max().item()) < 1e-4

    # Checkpoint save/load exact parity
    ck_p = tmp_path / "aio_m2_test.pt"
    save_aio_m2_ckpt(str(ck_p), net)
    loaded, _ = load_aio_m2_policy(str(ck_p), device=dev)
    with torch.no_grad():
        mu_l = loaded.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        assert float((mu_seq - mu_l).abs().max().item()) < 1e-5


def test_m2_end_to_end_pathology_oracle_tree_rl_and_classical_eval():
    torch.manual_seed(73)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fac = OmniPathologyEnvFactory(
        size_weights=((4, 2, 0.5), (12, 5, 0.5)),
        batch_by_size={(4, 2): 4, (12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.50,
        base_seed=20_261_999,
    )
    ready_small = fac.build_one(force_mech=False, force_dims=(4, 2), force_family="long_delay_rhp")
    assert ready_small.batch.ncv == 4 and ready_small.batch.nmv == 2

    pf = AsyncPathologyPrefetcher(fac, workers=1, maxsize=2).start()
    try:
        ready_pf = pf.get(timeout=60.0)
        assert ready_pf.batch.n == 4
    finally:
        pf.stop()

    ready = fac.build_one(force_mech=False, force_dims=(12, 5), force_family="long_delay_rhp")
    lags = (1, 2, 4, 8, 12)
    pol = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=3, window=64, lags=lags, max_lag=12).to(dev)
    with torch.no_grad():
        pol.planner.mu_init[-1].weight.normal_(0.0, 0.12)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsM2(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw_m2(pol, aux, lr=5e-4, routing_lr_mult=8.0)

    ep = collect_base_and_tree_m2(
        ready,
        pol,
        steps=144,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=2,
        relinearize_every=48,
        calm_sync_every=32,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=8,
        fork_horizon=48,
        tail_mask_steps=16,
        rng=torch.Generator().manual_seed(91),
    )
    assert ep["sprof"].shape == (4, 144, 12, 5, 4)
    assert ep["is_rhp"].shape == (4, 144, 12, 5)
    assert ep["is_frozen"].shape == (4, 144, 12)
    assert ep["is_stuck"].shape == (4, 144, 5)
    assert len(ep["tree_records"]) == 2
    rec0, rec1 = ep["tree_records"][0], ep["tree_records"][1]
    assert rec0["k0"] == 0 and rec1["k0"] > 0
    assert rec0["K_pol"] == 7 and rec0["n_ppo_br"] == 4
    # Safe-Hold branch g=5 is 0.0 for t>=4 on k0=0 and ALL t>=0 on k0>0
    assert float(rec0["a_exec"][:, 5, 4:].abs().max().item()) == 0.0
    assert float(rec1["a_exec"][:, 5, :].abs().max().item()) == 0.0

    # Take 2 base steps + 1 tree RL step so BOTH zero-init output layers AND upstream weights get grads!
    st_b1 = train_base_step_m2(
        pol, pol_ema, aux, opt, ep, chunk_len=32, micro_batch=2, oracle_coef=0.8, world_coef=0.5, tr_coef=0.1, amp=False, device=dev
    )
    st_r = train_tree_rl_step_m2(
        pol, pol_ema, opt, ep, ep["tree_records"], micro_units=1, ppo_coef=0.45, awr_coef=0.65, kl_coef=0.22, snap_old_lp=True, max_branch_chunk=2, amp=False, device=dev
    )
    assert torch.isfinite(torch.tensor(st_b1["l_world"])) and torch.isfinite(torch.tensor(st_r["l_ppo"]))
    assert float(pol.pair_mem_mid.out_proj[-1].weight.abs().max().item()) > 0.0
    assert float(pol.pipe_mem.out_proj[-1].weight.abs().max().item()) > 0.0
    assert float(pol.planner.delta_mu[0][-1].weight.abs().max().item()) > 0.0

    # Verify classical 10-case integrating/deadtime/RHP evaluator runs cleanly in seconds!
    ctl = AIOM2Controller(pol, device=dev, amp=False)
    cls_res = evaluate_classical_pathologies_m2(ctl, dev)
    assert "mean" in cls_res and "boiler_shrink_swell" in cls_res and "fopdt_d80_t10" in cls_res


def test_m2_mech_dev_rollout_and_deep_6layer_parity():
    """Verify deep 6-layer stage1+stage2 parity AND CPU mech-dev rollout + train step."""
    torch.manual_seed(101)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    net = AIOM2Net(d=64, n_layers=6, n_heads=4, d_pair=16, n_plan_iters=3, window=32, lags=lags, max_lag=12).to(dev)
    with torch.no_grad():
        net.pair_mem_mid.out_proj[-1].weight.normal_(0.0, 0.08)
        net.pipe_mem.out_proj[-1].weight.normal_(0.0, 0.08)
        net.planner.mu_init[-1].weight.normal_(0.0, 0.08)
        for dm in net.planner.delta_mu:
            dm[-1].weight.normal_(0.0, 0.08)
    net.eval()
    assert net.pair_refiner1 is not None and net.pair_axial2 is not None

    B, T, ncv, nmv = 2, 20, 5, 3
    cv_f = torch.randn(B, T, ncv, CF_M2, device=dev)
    mv_f = torch.randn(B, T, nmv, MF_M2, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.5).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    with torch.no_grad():
        mu_seq, _, _, _, zp_seq, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        st = None
        mus = []
        for t in range(T):
            mu_t, _, _, _, _, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4

    # Mech-dev CPU rollout + base + tree RL step
    fac = OmniPathologyEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mech_prob=1.0,
        mech_batch=2,
        base_seed=20_263_333,
    )
    ready_m = fac.build_one(force_mech=True)
    assert ready_m.is_mech
    pol_ema = copy.deepcopy(net).to(dev)
    aux = AuxWorldHeadsM2(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw_m2(net, aux, lr=5e-4, opt_kind="adamw")
    ep_m = collect_base_and_tree_m2(
        ready_m,
        net,
        steps=48,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=2,
        relinearize_every=48,
        calm_sync_every=32,
        do_tree=True,
        n_forks=1,
        fork_batch=1,
        fork_k=4,
        fork_horizon=24,
        tail_mask_steps=8,
        rng=torch.Generator().manual_seed(7),
    )
    st_b = train_base_step_m2(
        net, pol_ema, aux, opt, ep_m, chunk_len=24, micro_batch=1, oracle_coef=0.8, world_coef=0.5, tr_coef=0.1, amp=False, device=dev
    )
    st_r = train_tree_rl_step_m2(net, pol_ema, opt, ep_m, ep_m["tree_records"], micro_units=1, snap_old_lp=True, amp=False, device=dev)
    assert torch.isfinite(torch.tensor(st_b["l_world"])) and torch.isfinite(torch.tensor(st_r["l_ppo"]))


def test_m2_turbo_cufft_parity_snapshot_and_active_rl():
    """Verify bit-exact parity of cuFFT calm/step_responses, cached targets, state snapshotting,
    zero-policy oracle rollouts, train_batch sub-sampling, and active-branch EMA-cached Tree-RL."""
    torch.manual_seed(2026)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Bit-exact parity of fast_step_responses_linear & fast_calm_free_response_linear
    fac = OmniPathologyEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.50,
        base_seed=20_265_555,
    )
    for fam in ("standard_v2", "long_delay_rhp", "strong_nonlinear"):
        b = fac.build_one(force_mech=False, force_dims=(12, 5), force_family=fam).batch.to(dev)
        b.c["warp"].zero_()
        st = hflash.reset(b)
        for k in range(16):
            st, _ = hflash.step(b, st, (torch.randn(4, 5, device=dev) * 0.3).clamp(-1.0, 1.0), k)
        fz = b.freeze_at(16)
        P = effective_horizon(fz, 60, seg=0, margin=24, max_horizon=120)
        sr_ref = step_responses(fz, seg=0, k=0, horizon=P, state=st, apply_public_perm=False)
        sr_fast = fast_step_responses_linear(fz, seg=0, k=0, horizon=P, state=st, apply_public_perm=False)
        assert float((sr_ref.S - sr_fast.S).abs().max().item()) < 5e-4
        assert float((sr_ref.S_pub - sr_fast.S_pub).abs().max().item()) < 5e-4
        assert float((sr_ref.Sd - sr_fast.Sd).abs().max().item()) < 5e-4
        assert float((sr_ref.Sq - sr_fast.Sq).abs().max().item()) < 5e-4

        ex = ExactLinearNow(horizon=60)
        ex.reset(b)
        yf_ref = ex._calm_free_response(fz, st, 16, P)
        yf_fast = fast_calm_free_response_linear(fz, st, 16, P, ex)
        assert float((yf_ref - yf_fast).abs().max().item()) < 5e-4

    # 2. Snapshot parity + zero-policy oracle_noisy + train_batch + active-branch EMA-cached Tree-RL
    ready = fac.build_one(force_mech=False, force_dims=(12, 5), force_family="long_delay_rhp")
    lags = (1, 2, 4, 8, 12)
    pol = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=3, window=64, lags=lags, max_lag=12).to(dev)
    with torch.no_grad():
        pol.planner.mu_init[-1].weight.normal_(0.0, 0.12)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsM2(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw_m2(pol, aux, lr=5e-4)

    pol.eval()
    cv_t = torch.randn(4, 10, 12, CF_M2, device=dev)
    mv_t = torch.randn(4, 10, 5, MF_M2, device=dev)
    pr_t = (torch.rand(4, 10, 12, 5, device=dev) > 0.5).float()
    cm_t = torch.ones(4, 10, 12, device=dev)
    mm_t = torch.ones(4, 10, 5, device=dev)
    with torch.no_grad():
        st_a = None
        for t in range(6):
            _, _, _, _, _, st_a = pol.forward_step(cv_t[:, t], mv_t[:, t], pr_t[:, t], cm_t[:, t], mm_t[:, t], st_a)
        snap_cpu = snapshot_policy_state_m2(st_a, dst_device=torch.device("cpu"))
        st_b = clone_expand_policy_state_m2(snap_cpu, torch.tensor([1, 3]), 2, B_orig=4, N=17, dst_device=dev)
        mu_a = pol.forward_step(cv_t[:, 6], mv_t[:, 6], pr_t[:, 6], cm_t[:, 6], mm_t[:, 6], st_a)[0]
        mu_b = pol.forward_step(
            cv_t[[1, 1, 3, 3], 6], mv_t[[1, 1, 3, 3], 6], pr_t[[1, 1, 3, 3], 6], cm_t[[1, 1, 3, 3], 6], mm_t[[1, 1, 3, 3], 6], st_b
        )[0]
        assert float((mu_a[[1, 1, 3, 3]] - mu_b).abs().max().item()) < 1e-4

    ep_o = collect_base_and_tree_m2(
        ready, pol, steps=64, device=dev, amp=False, mode="oracle_noisy", turbo_oracle_skip_pol=True, do_tree=False,
        rng=torch.Generator().manual_seed(7),
    )
    st_sub = train_base_step_m2(
        pol, pol_ema, aux, opt, ep_o, chunk_len=32, micro_batch=2, train_batch=2, oracle_coef=1.0, world_coef=0.5, tr_coef=0.0, amp=False, device=dev
    )
    assert torch.isfinite(torch.tensor(st_sub["l_world"])) and torch.isfinite(torch.tensor(st_sub["l_orc"]))

    ep_p = collect_base_and_tree_m2(
        ready, pol, steps=128, device=dev, amp=False, mode="policy", do_tree=True, n_forks=2, fork_batch=2, fork_k=8,
        fork_horizon=48, tail_mask_steps=16, skip_easy_tree_thresh=0.0, rng=torch.Generator().manual_seed(13),
    )
    assert len(ep_p["tree_records"]) == 2
    r0 = train_tree_rl_step_m2(
        pol, pol_ema, opt, ep_p, ep_p["tree_records"], micro_units=1, snap_old_lp=True,
        active_branches_only=True, cache_ema=True, max_branch_chunk=4, amp=False, device=dev,
    )
    assert "_ema_cache" in ep_p["tree_records"][0] and len(ep_p["tree_records"][0]["_ema_cache"]) > 0
    r1 = train_tree_rl_step_m2(
        pol, pol_ema, opt, ep_p, ep_p["tree_records"], micro_units=1, snap_old_lp=False,
        active_branches_only=True, cache_ema=True, max_branch_chunk=4, amp=False, device=dev,
    )
    assert torch.isfinite(torch.tensor(r0["l_ppo"])) and torch.isfinite(torch.tensor(r1["l_ppo"]))
    ctl = AIOM2Controller(pol, device=dev, amp=False)
    assert _contains_forbidden_ref(ctl) is None


def test_classical_siso_equilibrium_initial_state_single_vs_batched_and_legacy_comparison():
    """Issue #209: default `v2_equilibrium` must keep Hold() at exact y==0.5 (0.0 drift) before the
    first exogenous change across all 10 cases, match single-case vs batched bit-for-bit, preserve
    explicit opt-in `v1_legacy_offset` comparison, and report phase cost decompositions."""
    from aio.m2_env import (
        CLASSICAL_DEVIATION_STATE_KINDS,
        CLASSICAL_PATHOLOGY_CASES,
        CLASSICAL_SUITE_VERSION_EQUILIBRIUM,
        CLASSICAL_SUITE_VERSION_LEGACY,
        _run_classical_batched,
        _run_classical_case,
    )
    from hflash.control.baselines import Hold

    dev = torch.device("cpu")

    class _SimpleProp:
        def reset(self, spec):
            return None

        def act(self, obs):
            return (-0.02 * obs["cv_value"]).clamp(-1.0, 1.0)

    # 1. Under default v2_equilibrium, Hold() over first 20 steps (no setpoint/load change) has EXACT 0.0 error on ALL 10 cases!
    hold_b20 = _run_classical_batched(Hold(), steps=20, dev=dev)
    for kind in CLASSICAL_PATHOLOGY_CASES:
        hold_s20 = _run_classical_case(Hold(), kind, steps=20, dev=dev)
        assert hold_b20[kind]["max_err"] == 0.0, f"{kind}: batched Hold drifted {hold_b20[kind]}"
        assert hold_s20["max_err"] == 0.0, f"{kind}: single Hold drifted {hold_s20}"
        assert hold_b20[kind]["init_recovery_mae"] == 0.0

    # 2. Under opt-in v1_legacy_offset, reproduce the 5 drifting cases and exact single vs batched parity
    leg_b20 = _run_classical_batched(Hold(), steps=20, dev=dev, init_mode=CLASSICAL_SUITE_VERSION_LEGACY)
    expected_leg_max = {
        "integ_lag10": 16.443,
        "rhp_z10_t10": 13.333,
        "rhp_z25_t10": 20.384,
        "rhp_z25_d16": 20.384,
        "boiler_shrink_swell": 7.078,
    }
    for kind in CLASSICAL_PATHOLOGY_CASES:
        leg_s20 = _run_classical_case(Hold(), kind, steps=20, dev=dev, init_mode=CLASSICAL_SUITE_VERSION_LEGACY)
        assert abs(leg_b20[kind]["max_err"] - leg_s20["max_err"]) < 1e-12
        if kind in CLASSICAL_DEVIATION_STATE_KINDS:
            assert abs(leg_b20[kind]["max_err"] - expected_leg_max[kind]) < 0.01
        else:
            assert leg_b20[kind]["max_err"] == 0.0

    # 3. Single vs batched exact parity & #209 simple-feedback score table under both suite versions
    for mode in (CLASSICAL_SUITE_VERSION_EQUILIBRIUM, CLASSICAL_SUITE_VERSION_LEGACY):
        rb = _run_classical_batched(_SimpleProp(), steps=400, dev=dev, init_mode=mode)
        for kind in CLASSICAL_PATHOLOGY_CASES:
            rs = _run_classical_case(_SimpleProp(), kind, steps=400, dev=dev, init_mode=mode)
            for k_metric in ("mae", "tail", "max_err", "init_recovery_mae", "tracking_mae", "load_mae"):
                assert abs(rb[kind][k_metric] - rs[k_metric]) < 1e-10, f"{mode} {kind} {k_metric}"

    det_eq = evaluate_classical_pathologies_m2(_SimpleProp(), dev, return_details=True)
    det_leg = evaluate_classical_pathologies_m2(
        _SimpleProp(), dev, init_mode=CLASSICAL_SUITE_VERSION_LEGACY, return_details=True
    )
    assert det_eq["suite_version"] == CLASSICAL_SUITE_VERSION_EQUILIBRIUM
    assert det_leg["suite_version"] == CLASSICAL_SUITE_VERSION_LEGACY

    # Verify exact #209 table numbers for simple proportional feedback
    for kind, exp_leg, exp_eq in (
        ("integ_lag10", -2.5, 31.9),
        ("rhp_z10_t10", 64.1, 82.9),
        ("rhp_z25_t10", 25.5, 70.4),
        ("rhp_z25_d16", -0.9, 46.1),
        ("boiler_shrink_swell", -5.1, 11.6),
    ):
        assert abs(det_leg["scores"][kind] - exp_leg) <= 0.15, f"{kind} leg={det_leg['scores'][kind]}"
        assert abs(det_eq["scores"][kind] - exp_eq) <= 0.15, f"{kind} eq={det_eq['scores'][kind]}"
        assert det_eq["per_case"][kind]["hold_init_recovery_mae"] == 0.0
        assert det_eq["per_case"][kind]["tracking_mae"] >= 0.0
        assert det_eq["per_case"][kind]["load_mae"] >= 0.0


def test_240_scale_stratified_large_mv_mechanistic_sampling() -> None:
    """#240: 48x20 mechanistic batches must draw 12-MV/16-MV coupled plantwide complexes heavily with zero eval leakage."""
    from aio.m2_env import ALLOWED_MECH_TRAIN, HF_PLANT_REGISTRY, OmniPathologyEnvFactory
    from hflash.bench.suites import MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES

    assert "plantwide_rxn_utility" in ALLOWED_MECH_TRAIN and HF_PLANT_REGISTRY["plantwide_rxn_utility"].nmv == 12
    assert "plantwide_dual_train" in ALLOWED_MECH_TRAIN and HF_PLANT_REGISTRY["plantwide_dual_train"].nmv == 16
    assert set(ALLOWED_MECH_TRAIN).isdisjoint(set(MECH_HELDOUT_FAMILIES) | set(MECH_INDUSTRIAL_FAMILIES))

    fac = OmniPathologyEnvFactory(
        batch_by_size={(12, 5): 8, (24, 10): 8, (48, 20): 4},
        mech_batch=8,
        mech_prob=1.0,
        mech_drift_prob=0.0,
        base_seed=20_265_001,
    )
    active_mvs: list[int] = []
    for _ in range(12):
        rb = fac.build_one(force_mech=True, force_dims=(48, 20))
        assert rb.is_mech and rb.batch.ncv == 48 and rb.batch.nmv == 20
        m_cnts = rb.batch.c["mvm"].sum(dim=-1).round().long().tolist()
        active_mvs.extend(m_cnts)
    frac_ge_6 = sum(1 for m in active_mvs if m >= 6) / len(active_mvs)
    frac_ge_12 = sum(1 for m in active_mvs if m >= 12) / len(active_mvs)
    assert frac_ge_6 >= 0.60, f"Expected >=60% units with >=6 active MVs on 48x20 mech, got {frac_ge_6:.2f}"
    assert frac_ge_12 >= 0.35, f"Expected >=35% units with >=12 active MVs on 48x20 mech, got {frac_ge_12:.2f}"

