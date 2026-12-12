"""Unit tests for DenseAPC v3 (`DenseAPCNetV3`, `LearnedMultiScaleMemory`, `NeuralPairMemoryV3`,
`PairRefinerV3`, Log-N scaling, `clone_expand_policy_state`, `FastCausalOracle`, parallel
cloned-tree CRN RL + Best-of-K AWR, `MuonAdamW` param partitioning, and zero-leakage deployment)."""
from __future__ import annotations

import copy

import torch

import hflash
from aio.dense_v3 import (
    AuxWorldHeadsV3,
    DenseAPCControllerV3,
    DenseAPCNetV3,
    clone_expand_policy_state,
    encode_public_obs,
    extract_privileged_snapshot,
    load_dense_v3_policy,
    save_dense_v3_ckpt,
)
from aio.dense_v3_train import (
    FastCausalOracle,
    _fast_hold_loss,
    build_muon_adamw,
    collect_base_and_tree,
    slice_sim_state,
    train_base_step,
    train_tree_rl_step,
)
from aio.nodiff_env import NoDiffEnvFactory
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.runner import PublicRunner
from monitoring import train_status


def test_v3_forward_seq_vs_step_and_chunk_prefix_parity():
    torch.manual_seed(0)
    lags = (1, 2, 4, 8, 12, 16)
    net = DenseAPCNetV3(d=64, n_layers=4, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags)
    net.eval()
    B, T, ncv, nmv = 2, 40, 6, 3
    cv_f = torch.randn(B, T, ncv, 20)
    mv_f = torch.randn(B, T, nmv, 8)
    pair = torch.zeros(B, T, ncv, nmv)
    pair[:, :, 0, 0] = 1.0
    pair[:, :, 1, 1] = 1.0
    cm = torch.ones(B, T, ncv)
    cm[:, :, -1] = 0.0
    mm = torch.ones(B, T, nmv)

    with torch.no_grad():
        mu_seq, ls_seq, _, _, zp_seq, _, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        state = None
        mus, lss, zps = [], [], []
        for t in range(T):
            mu_t, ls_t, _, _, zp_t, state = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], state)
            mus.append(mu_t)
            lss.append(ls_t)
            zps.append(zp_t)
        mu_step = torch.stack(mus, dim=1)
        ls_step = torch.stack(lss, dim=1)
        zp_step = torch.stack(zps, dim=1)

        # Verify exact chunked prefix carry of GRU + LearnedMultiScaleMemory + NeuralPairMemoryV3 (< 1e-4)
        x_full, on_full = net._embed(cv_f, mv_f, cm, mm)
        xg_full = net.gru_norm(x_full).transpose(1, 2).reshape(B * (ncv + nmv), T, net.d)
        g_full, _ = net.gru(xg_full.float())
        g_full = g_full.reshape(B, ncv + nmv, T, net.d).transpose(1, 2)
        ms_full, _ = net.ms_mem.forward_seq(x_full, on_full)
        x1_full = x_full + (net.gru_out(g_full) + ms_full) * on_full[..., None]
        zp_raw_full, _, _, _ = net.pair_mem.forward_seq(
            x1_full[:, :, :ncv], x1_full[:, :, ncv:], pair, cm, mm
        )

        for s_start in (10, 20):
            _, _, _, _, _, gh0, ms0, ps0 = net.forward_seq(
                cv_f[:, :s_start], mv_f[:, :s_start], pair[:, :s_start], cm[:, :s_start], mm[:, :s_start]
            )
            # Direct prefix carry on GRU + LearnedMultiScaleMemory + NeuralPairMemoryV3 must be bit-exact
            x_c, on_c = net._embed(cv_f[:, s_start:], mv_f[:, s_start:], cm[:, s_start:], mm[:, s_start:])
            xg_c = net.gru_norm(x_c).transpose(1, 2).reshape(B * (ncv + nmv), T - s_start, net.d)
            g_c, _ = net.gru(xg_c.float(), gh0.float())
            g_c = g_c.reshape(B, ncv + nmv, T - s_start, net.d).transpose(1, 2)
            ms_c, _ = net.ms_mem.forward_seq(x_c, on_c, state0=ms0)
            x1_c = x_c + (net.gru_out(g_c) + ms_c) * on_c[..., None]
            zp_raw_c, _, _, _ = net.pair_mem.forward_seq(
                x1_c[:, :, :ncv], x1_c[:, :, ncv:], pair[:, s_start:], cm[:, s_start:], mm[:, s_start:], pair_state0=ps0
            )
            assert float((x1_full[:, s_start:] - x1_c).abs().max().item()) < 1e-4
            assert float((zp_raw_full[:, s_start:] - zp_raw_c).abs().max().item()) < 1e-4

            # Full forward_seq chunk continuation must stay finite and closely track full forward
            mu_ck, ls_ck, _, _, zp_ck, _, _, _ = net.forward_seq(
                cv_f[:, s_start:],
                mv_f[:, s_start:],
                pair[:, s_start:],
                cm[:, s_start:],
                mm[:, s_start:],
                gru_h0=gh0,
                ms_ema0=ms0,
                pair_state0=ps0,
                t_offset=s_start,
            )
            assert torch.isfinite(mu_ck).all() and torch.isfinite(ls_ck).all() and torch.isfinite(zp_ck).all()

    assert float((zp_seq - zp_step).abs().max().item()) < 1e-4
    assert float((mu_seq - mu_step).abs().max().item()) < 1e-4
    assert float((ls_seq - ls_step).abs().max().item()) < 1e-4


def test_v3_clone_expand_policy_state_and_exact_crn():
    torch.manual_seed(7)
    batch = hflash.build(4, seed=20_000_001, dims="12x5", family="standard_v2", device="cpu")
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8))
    net.eval()

    st = hflash.reset(batch)
    prev_a = torch.zeros(4, 5)
    pol_st = None
    with torch.no_grad():
        for k in range(15):
            obs = hflash.observe(batch, st, k, units="normalized")
            cv_f, mv_f, pair, cm, mm, s_sgn = encode_public_obs(obs, prev_a)
            mu, _, _, _, _, pol_st = net.forward_step(cv_f, mv_f, pair, cm, mm, pol_st)
            a_pub = torch.tanh(mu) * mm * s_sgn
            st, _ = hflash.step(batch, st, a_pub, k)
            prev_a = a_pub

        # Fork units [1, 3] into K=3 clones each -> 6 units
        idx = torch.tensor([1, 3], dtype=torch.long)
        K = 3
        rep = idx.repeat_interleave(K)
        sub_b = batch.select_units(rep)
        sub_st = slice_sim_state(st, rep)
        sub_pst = clone_expand_policy_state(pol_st, idx, K, B_orig=4, N=17)
        sub_prev = prev_a[idx].repeat_interleave(K, dim=0).clone()

        # Step 10 steps: clones 0 & 1 get identical actions, clone 2 gets a perturbation
        for t in range(10):
            kt = 15 + t
            obs = hflash.observe(sub_b, sub_st, kt, units="normalized")
            cv_f, mv_f, pair, cm, mm, s_sgn = encode_public_obs(obs, sub_prev)
            mu, lstd, _, _, _, sub_pst = net.forward_step(cv_f, mv_f, pair, cm, mm, sub_pst)
            if t == 0:
                # Immediately after cloning, all K copies of each unit must be bit-identical
                for u in range(2):
                    assert torch.allclose(mu[u * K], mu[u * K + 1], atol=1e-6)
                    assert torch.allclose(mu[u * K], mu[u * K + 2], atol=1e-6)
                    assert torch.allclose(lstd[u * K], lstd[u * K + 1], atol=1e-6)
            a_can = torch.tanh(mu) * mm
            if t < 3:
                a_can = a_can.clone()
                a_can[2::K] = (a_can[2::K] + 0.5).clamp(-1.0, 1.0)
            a_pub = a_can * s_sgn
            sub_st, out = hflash.step(sub_b, sub_st, a_pub, kt)
            sub_prev = a_pub

        # Clones 0 & 1 followed identical actions under CRN -> must remain bit-identical!
        for u in range(2):
            assert torch.allclose(sub_st.yt[u * K], sub_st.yt[u * K + 1], atol=1e-6)
            assert torch.allclose(out.loss[u * K], out.loss[u * K + 1], atol=1e-6)
            # Clone 2 diverged cleanly!
            assert not torch.allclose(sub_st.yt[u * K], sub_st.yt[u * K + 2], atol=1e-5)


def test_v3_zero_leakage_multi_size_unpaired_and_ckpt(tmp_path):
    torch.manual_seed(11)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8, 16))
    net.eval()
    ctl = DenseAPCControllerV3(net, device=torch.device("cpu"), amp=False)
    assert _contains_forbidden_ref(ctl) is None

    for dims in ("12x5", "24x10", "48x20"):
        b = hflash.build(2, seed=20_000_010, dims=dims, family="standard_v2", device="cpu")
        for unp in (False, True):
            res = PublicRunner(unpaired=unp).run([b], ctl, steps=20)
            assert torch.isfinite(res.unit_losses).all(), f"Non-finite loss on {dims} unpaired={unp}"

    # Unbatched single-unit call + checkpoint save/load parity
    b1 = hflash.build(1, seed=20_000_011, dims="12x5", family="standard_v2", device="cpu")
    st = hflash.reset(b1)
    obs = hflash.observe(b1, st, 0, units="normalized")
    obs_single = {k: (v[0] if isinstance(v, torch.Tensor) and v.ndim > 0 else v) for k, v in obs.items()}
    ctl.reset(None)  # type: ignore[arg-type]
    a_single = ctl.act(obs_single)
    assert a_single.shape == (5,) and torch.isfinite(a_single).all()

    ckpt = tmp_path / "v3_test.pt"
    save_dense_v3_ckpt(str(ckpt), net, meta={"iter": 5, "main_mean": 42.0})
    net2, payload = load_dense_v3_policy(str(ckpt), device="cpu")
    assert payload["arch"] == "dense_apc_v3"
    ctl2 = DenseAPCControllerV3(net2, device=torch.device("cpu"), amp=False)
    ctl2.reset(None)  # type: ignore[arg-type]
    a_single2 = ctl2.act(obs_single)
    assert torch.allclose(a_single, a_single2, atol=1e-6)


def test_v3_fast_causal_oracle_linear_and_mech():
    # 1. Linear with faults & setpoint steps: FastCausalOracle must beat Hold cleanly
    b_lin = hflash.build(4, seed=20_000_020, dims="12x5", family="standard_v2", faults=True, device="cpu")
    hold_l = _fast_hold_loss(b_lin, steps=80)
    orc = FastCausalOracle(horizon=48, replan_every=4, calm_sync_every=16)
    orc.reset(b_lin)
    st = hflash.reset(b_lin)
    prev_a = torch.zeros(4, 5)
    lsum = torch.zeros(4)
    for k in range(80):
        obs = hflash.observe(b_lin, st, k, units="normalized")
        _, _, _, _, mm, s_sgn = encode_public_obs(obs, prev_a)
        a_can, a_plan = orc.query(b_lin, st, k, s_sgn, mm)
        assert a_can.shape == (4, 5) and a_plan.shape == (4, 5, 4)
        assert torch.isfinite(a_can).all() and torch.isfinite(a_plan).all()
        a_pub = a_can * s_sgn
        st, out = hflash.step(b_lin, st, a_pub, k)
        prev_a = a_pub
        lsum += out.loss.float()
    orc_l = lsum / 80.0
    assert float(orc_l.mean().item()) < float(hold_l.mean().item()), (
        f"Expected FastCausalOracle ({orc_l.mean():.2f}) < Hold ({hold_l.mean():.2f})"
    )

    # 2. Mechanistic ODE (CPU): finite actions and plans
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 2},
        mech_prob=1.0,
        mech_batch=2,
        mech_fams_per_batch=1,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_021,
    )
    rb = factory.build_one(force_mech=True)
    assert rb.is_mech
    orc_m = FastCausalOracle(horizon=40, replan_every=4, relinearize_every=12, calm_sync_every=24)
    orc_m.reset(rb.batch)
    st_m = hflash.reset(rb.batch)
    prev_am = torch.zeros(rb.batch.n, rb.batch.nmv)
    for k in range(20):
        obs_m = hflash.observe(rb.batch, st_m, k, units="normalized")
        _, _, _, _, mm_m, s_m = encode_public_obs(obs_m, prev_am)
        a_c, a_p = orc_m.query(rb.batch, st_m, k, s_m, mm_m)
        assert torch.isfinite(a_c).all() and torch.isfinite(a_p).all()
        st_m, _ = hflash.step(rb.batch, st_m, a_c * s_m, k)
        prev_am = a_c * s_m


def test_v3_end_to_end_base_and_cloned_tree_rl_linear():
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.5,
        faults_prob=0.5,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_030,
    )
    ready = factory.build_one(force_mech=False)

    policy = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=64, lags=(1, 2, 4, 8, 16)).to(dev)
    policy_ema = copy.deepcopy(policy).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(policy, aux, lr=5e-4)

    ep = collect_base_and_tree(
        ready,
        policy,
        steps=100,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=4,
        calm_sync_every=16,
        do_tree=True,
        n_forks=1,
        fork_batch=2,
        fork_k=5,
        fork_horizon=32,
    )
    assert len(ep["tree_records"]) == 1
    assert ep["tree_env_steps"] == 2 * 5 * 32

    # Base micro-batched update
    st_b = train_base_step(
        policy,
        policy_ema,
        aux,
        opt,
        ep,
        chunk_len=48,
        micro_batch=2,
        oracle_coef=1.0,
        world_coef=0.65,
        tr_coef=0.2,
        blind_dag_start=24,
        blind_dag_mult=0.5,
        tail_weight_max=3.5,
        amp=False,
        device=dev,
    )
    assert all(torch.isfinite(torch.tensor(st_b[k])) for k in ("l_orc", "l_world", "l_plan", "gn"))
    assert st_b["gn"] > 0.0

    # Also test cloned-tree RL with k0 > 0 prefix reconstruction (including s_start > 0 when k0 > 128!)
    ep2 = collect_base_and_tree(
        ready,
        policy,
        steps=190,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=4,
        calm_sync_every=24,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=5,
        fork_horizon=24,
    )
    assert len(ep2["tree_records"]) == 2
    assert ep2["tree_records"][0]["k0"] == 0 and ep2["tree_records"][1]["k0"] == 95
    for rec in ep2["tree_records"]:
        st_r = train_tree_rl_step(
            policy,
            policy_ema,
            opt,
            ep2,
            rec,
            micro_units=1,
            ppo_coef=0.35,
            awr_coef=0.50,
            kl_coef=0.08,
            ent_coef=0.004,
            amp=False,
            device=dev,
        )
        assert all(torch.isfinite(torch.tensor(v)) for v in st_r.values())
        assert st_r["rl_gn"] > 0.0


def test_v3_end_to_end_mech_cpu_rollout_and_tree_rl():
    torch.manual_seed(99)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 2},
        mech_prob=1.0,
        mech_batch=2,
        mech_fams_per_batch=1,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_040,
    )
    ready = factory.build_one(force_mech=True)
    assert ready.is_mech

    policy = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=64, lags=(1, 2, 4, 8)).to(dev)
    policy_ema = copy.deepcopy(policy).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(policy, aux, lr=5e-4)

    ep = collect_base_and_tree(
        ready,
        policy,
        steps=64,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=4,
        do_tree=True,
        n_forks=1,
        fork_batch=2,
        fork_k=4,
        fork_horizon=20,
    )
    assert ep["is_mech"] is True and len(ep["tree_records"]) == 1
    st_b = train_base_step(
        policy,
        policy_ema,
        aux,
        opt,
        ep,
        chunk_len=32,
        micro_batch=2,
        oracle_coef=1.0,
        world_coef=0.65,
        tr_coef=0.2,
        blind_dag_start=24,
        blind_dag_mult=0.5,
        tail_weight_max=3.5,
        amp=False,
        device=dev,
    )
    st_r = train_tree_rl_step(
        policy,
        policy_ema,
        opt,
        ep,
        ep["tree_records"][0],
        micro_units=1,
        ppo_coef=0.35,
        awr_coef=0.50,
        kl_coef=0.08,
        ent_coef=0.004,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_b["l_orc"])) and torch.isfinite(torch.tensor(st_r["l_ppo"]))


def test_v3_muon_adamw_param_partition_and_train_status():
    policy = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8))
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32)
    opt = build_muon_adamw(policy, aux, lr=4e-4, routing_lr_mult=1.5)

    all_ids = {id(p) for p in list(policy.parameters()) + list(aux.parameters()) if p.requires_grad}
    seen_ids: list[int] = []
    kinds = set()
    for pg in opt.param_groups:
        kinds.add(pg["kind"])
        for p in pg["params"]:
            seen_ids.append(id(p))
    assert len(seen_ids) == len(set(seen_ids)), "Duplicate parameter in MuonAdamW groups"
    assert set(seen_ids) == all_ids, "Missing trainable parameters in MuonAdamW groups"
    assert kinds == {"muon", "adamw"}
    opt_aw = build_muon_adamw(policy, aux, lr=4e-4, routing_lr_mult=1.5, opt_kind="adamw")
    assert isinstance(opt_aw, torch.optim.AdamW)
    assert {id(p) for pg in opt_aw.param_groups for p in pg["params"]} == all_ids
    assert train_status._is_train_cmd(["python", "-m", "aio.dense_v3_train", "--out", "/tmp/x"])


def test_v31_edge_attention_warmstart_parity_and_gradients(tmp_path):
    torch.manual_seed(17)
    lags = (1, 2, 4, 8)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags)
    # Verify non-zero edge-attention weights keep exact forward_seq == forward_step parity (<1e-4)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if any(t in name for t in ("att_c2m", "att_m2c", "pv_att_")):
                p.normal_(0.0, 0.35)
    net.eval()
    B, T, ncv, nmv = 2, 24, 10, 4
    cv_f = torch.randn(B, T, ncv, 20)
    mv_f = torch.randn(B, T, nmv, 8)
    pair = (torch.rand(B, T, ncv, nmv) > 0.7).float()
    cm = torch.ones(B, T, ncv)
    cm[:, :, -2:] = 0.0
    mm = torch.ones(B, T, nmv)
    with torch.no_grad():
        mu_seq, ls_seq, _, _, zp_seq, _, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        st = None
        mus, lss = [], []
        for t in range(T):
            mt, lst, _, _, _, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mt)
            lss.append(lst)
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4
        assert float((ls_seq - torch.stack(lss, dim=1)).abs().max().item()) < 1e-4

    # Verify v3.0 legacy checkpoint (missing att_* / pv_att_*) loads cleanly via load_dense_v3_policy
    net_v30 = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags)
    sd_v30 = {k: v for k, v in net_v30.state_dict().items() if not any(t in k for t in ("att_c2m", "att_m2c", "pv_att_"))}
    ck_path = tmp_path / "legacy_v30.pt"
    torch.save({"arch": "dense_apc_v3", "policy_cfg": net_v30.config(), "policy": sd_v30, "meta": {}}, ck_path)
    loaded, _ = load_dense_v3_policy(str(ck_path), device="cpu")
    with torch.no_grad():
        m0, *_ = net_v30.forward_seq(cv_f, mv_f, pair, cm, mm)
        m1, *_ = loaded.forward_seq(cv_f, mv_f, pair, cm, mm)
    assert torch.allclose(m0, m1, atol=1e-6)


def test_v31_dual_clip_joint_forks_and_target_std_anchor():
    torch.manual_seed(23)
    dev = torch.device("cpu")
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.3,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_055,
    )
    ready = factory.build_one(force_mech=False)
    policy = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=48, lags=(1, 2, 4, 8)).to(dev)
    # Push log_std bias high to verify target-std anchor pulls it down cleanly
    with torch.no_grad():
        policy.log_std_head[-1].bias.fill_(-1.25)
    policy_ema = copy.deepcopy(policy).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(policy, aux, lr=5e-4, muon_lr_mult=4.0, routing_lr_mult=6.0)

    ep = collect_base_and_tree(
        ready,
        policy,
        steps=180,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=4,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=6,
        fork_horizon=24,
        rng=torch.Generator().manual_seed(7),
    )
    assert "zon_viol" in ep and len(ep["tree_records"]) == 2
    st0 = train_tree_rl_step(
        policy,
        policy_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.35,
        awr_coef=0.50,
        kl_coef=0.25,
        ent_coef=0.0,
        target_std=0.16,
        std_anchor_coef=0.06,
        snap_old_lp=True,
        amp=False,
        device=dev,
    )
    assert st0["approx_kl"] == 0.0
    assert abs(st0["l_ppo"]) < 1e-4
    st1 = train_tree_rl_step(
        policy,
        policy_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.35,
        awr_coef=0.50,
        kl_coef=0.25,
        ent_coef=0.0,
        target_std=0.16,
        std_anchor_coef=0.06,
        snap_old_lp=False,
        amp=False,
        device=dev,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in st1.values())
    assert float(policy.log_std_head[-1].bias.item()) < -1.25


def test_v31_warmup_prefix_state_exact_parity_and_branch_chunk():
    torch.manual_seed(31)
    lags = (1, 2, 4, 8, 12)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags)
    net.eval()
    B, T_pref, T_tail, ncv, nmv = 2, 37, 20, 10, 4
    T = T_pref + T_tail
    cv_f = torch.randn(B, T, ncv, 20)
    mv_f = torch.randn(B, T, nmv, 8)
    pair = (torch.rand(B, T, ncv, nmv) > 0.65).float()
    cm = torch.ones(B, T, ncv)
    cm[:, :, -1] = 0.0
    mm = torch.ones(B, T, nmv)

    with torch.no_grad():
        _, _, _, _, _, gh_ref, ms_ref, ps_ref = net.forward_seq(
            cv_f[:, :T_pref], mv_f[:, :T_pref], pair[:, :T_pref], cm[:, :T_pref], mm[:, :T_pref]
        )
        gh_fast, ms_fast, ps_fast = net.warmup_prefix_state(
            cv_f[:, :T_pref], mv_f[:, :T_pref], pair[:, :T_pref], cm[:, :T_pref], mm[:, :T_pref], chunk_len=13
        )
        assert float((gh_ref - gh_fast).abs().max().item()) < 1e-5
        assert float((ms_ref - ms_fast).abs().max().item()) < 1e-5
        assert float((ps_ref.ema - ps_fast.ema).abs().max().item()) < 1e-5
        assert float((ps_ref.km_ring - ps_fast.km_ring).abs().max().item()) < 1e-5
        assert ps_ref.ptr == ps_fast.ptr and ps_ref.filled == ps_fast.filled

        mu_ref, lstd_ref, *_ = net.forward_seq(
            cv_f[:, T_pref:],
            mv_f[:, T_pref:],
            pair[:, T_pref:],
            cm[:, T_pref:],
            mm[:, T_pref:],
            gru_h0=gh_ref,
            ms_ema0=ms_ref,
            pair_state0=ps_ref,
            t_offset=T_pref,
        )
        mu_fast, lstd_fast, *_ = net.forward_seq(
            cv_f[:, T_pref:],
            mv_f[:, T_pref:],
            pair[:, T_pref:],
            cm[:, T_pref:],
            mm[:, T_pref:],
            gru_h0=gh_fast,
            ms_ema0=ms_fast,
            pair_state0=ps_fast,
            t_offset=T_pref,
        )
        assert float((mu_ref - mu_fast).abs().max().item()) < 1e-5
        assert float((lstd_ref - lstd_fast).abs().max().item()) < 1e-5


def test_v31_sim_device_cpu_and_sync_layers():
    torch.manual_seed(41)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 2},
        mech_prob=0.0,
        unpaired_prob=0.0,
        faults_prob=0.2,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_077,
    )
    ready = factory.build_one(force_mech=False)
    policy = DenseAPCNetV3(d=64, n_layers=4, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8)).to(dev)
    policy_ema = copy.deepcopy(policy).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(policy, aux, lr=3e-4)

    ep = collect_base_and_tree(
        ready,
        policy,
        steps=64,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=4,
        do_tree=True,
        n_forks=1,
        fork_batch=2,
        fork_k=4,
        fork_horizon=20,
        sim_device="cpu",
        rng=torch.Generator().manual_seed(9),
    )
    assert len(ep["tree_records"]) == 1
    st_b = train_base_step(
        policy,
        policy_ema,
        aux,
        opt,
        ep,
        chunk_len=32,
        micro_batch=2,
        oracle_coef=1.0,
        world_coef=0.35,
        tr_coef=0.2,
        blind_dag_start=24,
        blind_dag_mult=0.5,
        tail_weight_max=4.0,
        amp=False,
        device=dev,
        sync_layers=True,
    )
    st_r = train_tree_rl_step(
        policy,
        policy_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.35,
        awr_coef=0.50,
        kl_coef=0.25,
        snap_old_lp=True,
        max_branch_chunk=1,
        sync_layers=True,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_b["l_orc"])) and torch.isfinite(torch.tensor(st_r["l_ppo"]))


def test_v32_zlag_bias_mu_gate_and_damped_tree_rl():
    torch.manual_seed(53)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    # Give non-zero weights to z_lag_bias & mu_gate to verify exact forward_seq == forward_step parity!
    with torch.no_grad():
        for blk in net.blocks:
            blk.z_lag_bias.weight.normal_(std=0.05)
        net.mu_gate[-1].weight.normal_(std=0.05)
        net.mu_gate[-1].bias.fill_(-0.3)
    net.eval()
    assert _contains_forbidden_ref(DenseAPCControllerV3(net, device=dev, amp=False)) is None

    B, T, ncv, nmv = 2, 24, 6, 3
    cv_f = torch.randn(B, T, ncv, 20, device=dev)
    mv_f = torch.randn(B, T, nmv, 8, device=dev)
    pair = torch.zeros(B, T, ncv, nmv, device=dev)
    pair[:, :, 0, 0] = 1.0
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    with torch.no_grad():
        mu_seq, ls_seq, _, _, _, _, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        st = None
        mus = []
        for t in range(T):
            mu_t, _, _, _, _, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
        mu_step = torch.stack(mus, dim=1)
        assert float((mu_seq - mu_step).abs().max().item()) < 1e-4

    # Verify v3.1 -> v3.2 zero-init warm-start compatibility (missing z_lag_bias & mu_gate)
    sd_v31 = {k: v.clone() for k, v in net.state_dict().items() if "z_lag_bias" not in k and "mu_gate" not in k}
    net_ws = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    miss, unexp = net_ws.load_state_dict(sd_v31, strict=False)
    assert not unexp and all(("z_lag_bias" in k or "mu_gate" in k) for k in miss)

    # Verify 3-fork K=8 cloned tree with damped self-policy branch (g=5), oracle_verified gating, and clean grads
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.25,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_088,
    )
    ready = factory.build_one(force_mech=False)
    pol = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=48, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        pol.mu_coarse[-1].weight.normal_(std=0.05)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(pol, aux, lr=3e-4)

    ep = collect_base_and_tree(
        ready,
        pol,
        steps=180,
        device=dev,
        amp=False,
        mode="policy",
        replan_every=2,
        relinearize_every=16,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=8,
        fork_horizon=24,
        rng=torch.Generator().manual_seed(17),
    )
    assert "oracle_verified" in ep and ep["oracle_verified"].shape == (4,)
    assert len(ep["tree_records"]) == 2
    assert ep["tree_records"][0]["K_pol"] == 7 and ep["tree_records"][0]["n_ppo_br"] == 5

    st_r = train_tree_rl_step(
        pol,
        pol_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.55,
        awr_coef=0.75,
        kl_coef=0.25,
        snap_old_lp=True,
        max_branch_chunk=2,
        amp=False,
        device=dev,
    )
    st_b = train_base_step(
        pol,
        pol_ema,
        aux,
        opt,
        ep,
        chunk_len=32,
        micro_batch=2,
        oracle_coef=0.45,
        world_coef=0.35,
        tr_coef=0.20,
        blind_dag_start=24,
        blind_dag_mult=0.5,
        tail_weight_max=4.0,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_r["l_ppo"])) and torch.isfinite(torch.tensor(st_b["l_orc"]))
    # Confirm zero-init routing heads actually received parameter updates!
    assert float(pol.blocks[0].z_lag_bias.weight.abs().max().item()) > 0.0
    assert float(pol.mu_gate[-1].weight.abs().max().item()) > 0.0


def test_v33_pairformer_axial_2hop_mech_jacobian_and_pair_drop(tmp_path):
    torch.manual_seed(71)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    # Populate non-zero weights on Pairformer axial mixers & 2-hop MV<->MV / CV<->CV projections
    with torch.no_grad():
        for name, p in net.named_parameters():
            if any(t in name for t in ("pair_axial", "z_mv_", "z_cv_")):
                p.normal_(0.0, 0.12)
    net.eval()
    assert _contains_forbidden_ref(DenseAPCControllerV3(net, device=dev, amp=False)) is None

    B, T, ncv, nmv = 2, 24, 8, 4
    cv_f = torch.randn(B, T, ncv, 20, device=dev)
    mv_f = torch.randn(B, T, nmv, 8, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.65).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    cm[:, :, -1] = 0.0
    mm[:, :, -1] = 0.0
    with torch.no_grad():
        mu_seq, _, _, _, zp_seq, _, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        st = None
        mus, zps = [], []
        for t in range(T):
            mu_t, _, _, _, zp_t, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
            zps.append(zp_t)
        mu_step = torch.stack(mus, dim=1)
        zp_step = torch.stack(zps, dim=1)
        assert float((mu_seq - mu_step).abs().max().item()) < 1e-4
        assert float((zp_seq - zp_step).abs().max().item()) < 1e-4

    # Verify exact zero-init warm-start identity from a v3.1/v3.2 checkpoint (missing pair_axial / z_mv_ / z_cv_)
    base_net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        base_net.mu_coarse[-1].weight.normal_(0.0, 0.05)
    base_net.eval()
    sd_old = {
        k: v.clone()
        for k, v in base_net.state_dict().items()
        if not any(t in k for t in ("pair_axial", "z_mv_", "z_cv_", "z_lag_bias", "mu_gate"))
    }
    ckpt_p = tmp_path / "v31_compat.pt"
    torch.save({"arch": "dense_apc_v3", "policy_cfg": base_net.config(), "policy": sd_old, "meta": {}}, ckpt_p)
    loaded_net, _ = load_dense_v3_policy(str(ckpt_p), device=dev)
    with torch.no_grad():
        mu0 = base_net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        mu1 = loaded_net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        assert float((mu0 - mu1).abs().max().item()) < 1e-5

    # Verify exact sign parity between FastCausalOracle.current_keff_public and priv["k_eff_raw"] on linear plants
    lin_fac = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.0,
        faults_prob=0.0,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_091,
    )
    lin_ready = lin_fac.build_one(force_mech=False)
    lb = lin_ready.batch.to(dev)
    lst = hflash.reset(lb)
    obs0 = hflash.observe(lb, lst, 0, units="normalized", unpaired=False)
    _, _, _, _, mm0, sgn0 = encode_public_obs(obs0, None, device=dev, dtype=torch.float32)
    priv0 = extract_privileged_snapshot(lb, lst, lst.yt, 0, told_mask=torch.ones(4, dtype=torch.bool, device=dev), s_sign=sgn0, device=dev)
    orc = FastCausalOracle(horizon=60, replan_every=2, relinearize_every=16)
    orc.reset(lb)
    orc.ensure_linearized(lb, lst, 0)
    k_sr = orc.current_keff_public(lb, sgn0, mm0).to(dev)
    strong = (priv0["k_eff_raw"].abs() > 0.3) & (k_sr.abs() > 0.3)
    assert bool(strong.any())
    assert float(((priv0["k_eff_raw"][strong] * k_sr[strong]) > 0).float().mean().item()) > 0.95

    # Verify mechanistic Jacobian supervision (both policy & PRBS!), partial pairing-dropout, and step-1 grads!
    mech_fac = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 2},
        mech_prob=1.0,
        mech_batch=2,
        mech_fams_per_batch=1,
        unpaired_prob=0.0,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_095,
    )
    m_ready = mech_fac.build_one(force_mech=True)
    pol = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=48, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        pol.mu_coarse[-1].weight.normal_(std=0.05)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(pol, aux, lr=5e-4)

    ep_m = collect_base_and_tree(
        m_ready,
        pol,
        steps=48,
        device=dev,
        amp=False,
        mode="policy",
        pair_drop_prob=1.0,
        replan_every=2,
        relinearize_every=16,
        do_tree=True,
        n_forks=1,
        fork_batch=2,
        fork_k=6,
        fork_horizon=20,
        rng=torch.Generator().manual_seed(23),
    )
    assert bool(ep_m["has_keff"].all()) and float(ep_m["keff"].abs().max().item()) > 0.1
    assert "log_stiff" in ep_m and ep_m["log_stiff"].shape == (2, 48, m_ready.batch.ncv)
    # Check PRBS mechanistic episode ALSO collects non-zero exact Jacobians!
    ep_prbs = collect_base_and_tree(
        m_ready,
        pol,
        steps=24,
        device=dev,
        amp=False,
        mode="prbs",
        pair_drop_prob=0.5,
        relinearize_every=12,
        do_tree=False,
        rng=torch.Generator().manual_seed(29),
    )
    assert bool(ep_prbs["has_keff"].all()) and float(ep_prbs["keff"].abs().max().item()) > 0.1

    # Verify partial pairing dropout reduced published link count on told episodes
    raw_links = float(hflash.observe(m_ready.batch, hflash.reset(m_ready.batch), 0, units="normalized", unpaired=False)["pairing"].sum().item())
    kept_links = float(ep_m["pair"][:, 0].float().sum().item())
    assert kept_links < raw_links

    st_b = train_base_step(
        pol,
        pol_ema,
        aux,
        opt,
        ep_m,
        chunk_len=24,
        micro_batch=2,
        oracle_coef=0.5,
        world_coef=0.4,
        tr_coef=0.2,
        blind_dag_start=16,
        blind_dag_mult=0.5,
        tail_weight_max=3.5,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_b["l_world"]))
    assert torch.isfinite(torch.tensor(st_b["logk_mae"]))
    # Verify non-zero step-1 gradient updates into zero-init Pairformer axial mixers & 2-hop MV/CV bias!
    assert float(pol.pair_axial0.mlp_out.weight.abs().max().item()) > 0.0
    assert float(pol.pair_axial1.mlp_out.weight.abs().max().item()) > 0.0
    assert float(pol.blocks[0].z_mv_k.weight.abs().max().item()) > 0.0
    assert float(pol.blocks[0].z_cv_k.weight.abs().max().item()) > 0.0


def test_v4_mv_gram_pure_rl_crisis_fork_and_sign_corrupt(tmp_path):
    torch.manual_seed(89)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if any(t in name for t in ("mv_gram", "gram_", "z_gram_bias")):
                p.normal_(0.0, 0.12)
    net.eval()
    assert _contains_forbidden_ref(DenseAPCControllerV3(net, device=dev, amp=False)) is None

    # 1. Exact forward_seq == forward_step & warmup_prefix_state(return_gram=True) parity with active MV-Gram
    B, T, ncv, nmv = 2, 28, 8, 5
    cv_f = torch.randn(B, T, ncv, 20, device=dev)
    mv_f = torch.randn(B, T, nmv, 8, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.65).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    cm[:, :, -1] = 0.0
    mm[:, :, -1] = 0.0
    with torch.no_grad():
        mu_seq, _, _, _, zp_seq, _, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        st = None
        mus, zps = [], []
        for t in range(T):
            mu_t, _, _, _, zp_t, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
            zps.append(zp_t)
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4
        assert float((zp_seq - torch.stack(zps, dim=1)).abs().max().item()) < 1e-4

        # Verify warmup_prefix_state(return_gram=True) matches exact forward_step gram_ema at T_pref=15
        T_p = 15
        gh, ms, ps, gr = net.warmup_prefix_state(
            cv_f[:, :T_p], mv_f[:, :T_p], pair[:, :T_p], cm[:, :T_p], mm[:, :T_p], chunk_len=7, return_gram=True
        )
        st_p = None
        for t in range(T_p):
            _, _, _, _, _, st_p = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st_p)
        assert st_p is not None and st_p.gram_ema is not None
        assert float((gr - st_p.gram_ema).abs().max().item()) < 1e-5
        assert float((gh - st_p.gru_h).abs().max().item()) < 1e-5

    # 2. Exact zero-init warm-start compatibility from a v3.3 checkpoint (missing mv_gram / gram_ / z_gram_bias)
    base_net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        base_net.mu_coarse[-1].weight.normal_(0.0, 0.05)
    base_net.eval()
    sd_v33 = {
        k: v.clone()
        for k, v in base_net.state_dict().items()
        if not any(t in k for t in ("mv_gram", "gram_", "z_gram_bias"))
    }
    ckpt_p = tmp_path / "v33_compat.pt"
    torch.save({"arch": "dense_apc_v3", "policy_cfg": base_net.config(), "policy": sd_v33, "meta": {}}, ckpt_p)
    loaded_net, _ = load_dense_v3_policy(str(ckpt_p), device=dev)
    with torch.no_grad():
        mu0 = base_net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        mu1 = loaded_net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        assert float((mu0 - mu1).abs().max().item()) < 1e-5

    # 3. End-to-end Stage-2 Pure RL (zero Oracle in base + tree, adaptive crisis_fork, sign_corrupt, mech Jacobian ID)
    mech_fac = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 2},
        mech_prob=1.0,
        mech_batch=2,
        mech_fams_per_batch=1,
        unpaired_prob=0.0,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_105,
    )
    m_ready = mech_fac.build_one(force_mech=True)
    pol = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=48, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        pol.mu_coarse[-1].weight.normal_(std=0.05)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(pol, aux, lr=5e-4)

    ep = collect_base_and_tree(
        m_ready,
        pol,
        steps=144,
        device=dev,
        amp=False,
        mode="policy",
        base_noise_scale=0.0,
        pair_drop_prob=0.5,
        sign_corrupt_prob=1.0,
        no_oracle_tree=True,
        crisis_fork=True,
        relinearize_every=24,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=6,
        fork_horizon=24,
        rng=torch.Generator().manual_seed(37),
    )
    assert not bool(ep["has_oracle"].any())
    assert bool(ep["has_keff"].all()) and float(ep["keff"].abs().max().item()) > 0.1
    assert len(ep["tree_records"]) == 2
    assert ep["tree_records"][0]["k0"] == 0 and ep["tree_records"][1]["k0"] > 0
    assert ep["tree_records"][0]["K_pol"] == 6 and ep["tree_records"][0]["n_ppo_br"] == 4

    st_r = train_tree_rl_step(
        pol,
        pol_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.50,
        awr_coef=0.60,
        kl_coef=0.08,
        snap_old_lp=True,
        max_branch_chunk=2,
        amp=False,
        device=dev,
    )
    st_b = train_base_step(
        pol,
        pol_ema,
        aux,
        opt,
        ep,
        chunk_len=32,
        micro_batch=2,
        oracle_coef=0.0,
        world_coef=0.15,
        tr_coef=0.05,
        plan_coef=0.0,
        blind_dag_start=24,
        blind_dag_mult=0.5,
        tail_weight_max=4.0,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_r["l_ppo"])) and st_b["l_orc"] == 0.0 and st_b["l_plan"] == 0.0
    assert float(pol.pair_axial0.gram_out.weight.abs().max().item()) > 0.0
    assert float(pol.pair_axial1.gram_out.weight.abs().max().item()) > 0.0
    assert float(pol.blocks[0].z_gram_bias.weight.abs().max().item()) > 0.0


def test_v41_plant_gate_safe_hold_and_sign_reverse_rl(tmp_path):
    torch.manual_seed(103)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8)
    net = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        net.mu_coarse[-1].weight.normal_(0.0, 0.08)
        net.plant_gate[-1].weight.normal_(0.0, 0.10)
        net.plant_gate[-1].bias.fill_(-0.4)
    net.eval()
    assert _contains_forbidden_ref(DenseAPCControllerV3(net, device=dev, amp=False)) is None

    # 1. Exact forward_seq == forward_step parity with non-zero plant_gate & masked CVs
    B, T, ncv, nmv = 2, 20, 8, 4
    cv_f = torch.randn(B, T, ncv, 20, device=dev)
    mv_f = torch.randn(B, T, nmv, 8, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.65).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    cm[:, :, -2:] = 0.0
    mm[:, :, -1] = 0.0
    with torch.no_grad():
        mu_seq = net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
        st, mus = None, []
        for t in range(T):
            mu_t, _, _, _, _, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4

    # 2. Zero-init warm-start identity from v4 checkpoint (missing plant_gate)
    base = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        base.mu_coarse[-1].weight.normal_(0.0, 0.08)
    base.eval()
    sd_v4 = {k: v.clone() for k, v in base.state_dict().items() if "plant_gate" not in k}
    ckpt_p = tmp_path / "v4_compat.pt"
    torch.save({"arch": "dense_apc_v3", "policy_cfg": base.config(), "policy": sd_v4, "meta": {}}, ckpt_p)
    loaded, _ = load_dense_v3_policy(str(ckpt_p), device=dev)
    with torch.no_grad():
        assert float((base.forward_seq(cv_f, mv_f, pair, cm, mm)[0] - loaded.forward_seq(cv_f, mv_f, pair, cm, mm)[0]).abs().max().item()) < 1e-5

    # 3. Verify Safe-Hold (g=K-1 -> 0.0 after t>=4 on k0=0 and t>=0 on k0>0) & Sign-Reverse (g=K-2) + plant_gate grads
    fac = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.0,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_119,
    )
    ready = fac.build_one(force_mech=False)
    pol = DenseAPCNetV3(d=64, n_layers=2, n_heads=4, d_pair=16, window=48, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        pol.mu_coarse[-1].weight.normal_(0.0, 0.15)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(pol, aux, lr=5e-4)

    ep = collect_base_and_tree(
        ready,
        pol,
        steps=144,
        device=dev,
        amp=False,
        mode="policy",
        base_noise_scale=0.0,
        no_oracle_tree=True,
        crisis_fork=True,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=8,
        fork_horizon=24,
        rng=torch.Generator().manual_seed(41),
    )
    rec0, rec1 = ep["tree_records"][0], ep["tree_records"][1]
    assert rec0["k0"] == 0 and rec1["k0"] > 0
    # On k0=0, Safe-Hold branch (g=7) is exactly 0.0 for t >= 4; on k0>0, exactly 0.0 for ALL t >= 0!
    assert float(rec0["a_exec"][:, 7, 4:].abs().max().item()) == 0.0
    assert float(rec1["a_exec"][:, 7, :].abs().max().item()) == 0.0

    st_r = train_tree_rl_step(
        pol,
        pol_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.55,
        awr_coef=0.65,
        kl_coef=0.10,
        snap_old_lp=True,
        max_branch_chunk=2,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_r["l_ppo"]))
    assert float(pol.plant_gate[-1].weight.abs().max().item()) > 0.0


def test_v5_residual_pair_mem_innovation_diff_and_hybrid_safe_hold(tmp_path):
    torch.manual_seed(127)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8)
    net = DenseAPCNetV3(d=64, n_layers=4, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        net.mu_coarse[-1].weight.normal_(0.0, 0.08)
        net.pair_mem_mid.out_proj[-1].weight.normal_(0.0, 0.12)
        net.pair_mem_mid.out_proj[-1].bias.normal_(0.0, 0.05)
        net.pair_mem_mid.q_dif.weight.normal_(0.0, 0.15)
        net.pair_mem_mid.k_dif.weight.normal_(0.0, 0.15)
    net.eval()
    assert _contains_forbidden_ref(DenseAPCControllerV3(net, device=dev, amp=False)) is None

    # 1. Exact forward_seq == forward_step parity with non-zero pair_mem_mid + clone_expand_policy_state parity
    B, T, ncv, nmv = 2, 20, 8, 4
    cv_f = torch.randn(B, T, ncv, 20, device=dev)
    mv_f = torch.randn(B, T, nmv, 8, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.65).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)
    cm[:, :, -1] = 0.0
    mm[:, :, -1] = 0.0
    with torch.no_grad():
        mu_seq, _, _, _, zp_seq, _, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        st, mus, zps = None, [], []
        for t in range(T):
            mu_t, _, _, _, zp_t, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
            mus.append(mu_t)
            zps.append(zp_t)
            if t == 9:
                st_cl = clone_expand_policy_state(
                    st, torch.tensor([1, 0], dtype=torch.long), 2, B_orig=B, N=ncv + nmv, dst_device=dev
                )
                assert st_cl is not None and st_cl.pair_mid is not None
                assert st_cl.pair_mid.prev_cv.shape == (4, ncv, 64)
                assert float((st_cl.pair_mid.prev_cv[0] - st.pair_mid.prev_cv[1]).abs().max().item()) == 0.0
                assert float((st_cl.pair_mid.ema[2] - st.pair_mid.ema[0]).abs().max().item()) == 0.0
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max().item()) < 1e-4
        assert float((zp_seq - torch.stack(zps, dim=1)).abs().max().item()) < 1e-4

    # 2. Zero-init warm-start identity from v4.1 checkpoint (missing pair_mem_mid)
    base = DenseAPCNetV3(d=64, n_layers=4, n_heads=4, d_pair=16, window=24, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        base.mu_coarse[-1].weight.normal_(0.0, 0.08)
    base.eval()
    sd_v41 = {k: v.clone() for k, v in base.state_dict().items() if "pair_mem_mid" not in k}
    ckpt_p = tmp_path / "v41_compat.pt"
    torch.save({"arch": "dense_apc_v3", "policy_cfg": base.config(), "policy": sd_v41, "meta": {}}, ckpt_p)
    loaded, _ = load_dense_v3_policy(str(ckpt_p), device=dev)
    with torch.no_grad():
        assert float((base.forward_seq(cv_f, mv_f, pair, cm, mm)[0] - loaded.forward_seq(cv_f, mv_f, pair, cm, mm)[0]).abs().max().item()) < 1e-5

    # 3. Verify Hybrid K=8 tree with calm_sync_every=16, move_suppression=1.0, Safe-Hold (g=5), and pair_mem_mid grads
    fac = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=[(12, 5, 1.0)],
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=0.25,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=20_000_137,
    )
    ready = fac.build_one(force_mech=False)
    pol = DenseAPCNetV3(d=64, n_layers=4, n_heads=4, d_pair=16, window=48, lags=lags, pair_lags=lags).to(dev)
    with torch.no_grad():
        pol.mu_coarse[-1].weight.normal_(0.0, 0.12)
    pol_ema = copy.deepcopy(pol).to(dev)
    aux = AuxWorldHeadsV3(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = build_muon_adamw(pol, aux, lr=5e-4, routing_lr_mult=8.0)

    ep = collect_base_and_tree(
        ready,
        pol,
        steps=144,
        device=dev,
        amp=False,
        mode="policy",
        base_noise_scale=0.0,
        no_oracle_tree=False,
        crisis_fork=True,
        replan_every=2,
        relinearize_every=16,
        calm_sync_every=16,
        move_suppression=1.0,
        do_tree=True,
        n_forks=2,
        fork_batch=2,
        fork_k=8,
        fork_horizon=24,
        rng=torch.Generator().manual_seed(59),
    )
    rec0, rec1 = ep["tree_records"][0], ep["tree_records"][1]
    assert rec0["k0"] == 0 and rec1["k0"] > 0
    assert rec0["K_pol"] == 7 and rec0["n_ppo_br"] == 5
    # In Hybrid mode (K=8, K_pol=7), Safe-Hold is branch g=5: 0.0 for t>=4 on k0=0, 0.0 for ALL t>=0 on k0>0!
    assert float(rec0["a_exec"][:, 5, 4:].abs().max().item()) == 0.0
    assert float(rec1["a_exec"][:, 5, :].abs().max().item()) == 0.0

    st_b = train_base_step(
        pol,
        pol_ema,
        aux,
        opt,
        ep,
        chunk_len=32,
        micro_batch=2,
        oracle_coef=0.55,
        world_coef=0.45,
        tr_coef=0.16,
        plan_coef=0.80,
        blind_dag_start=24,
        blind_dag_mult=0.5,
        tail_weight_max=4.0,
        amp=False,
        device=dev,
    )
    st_r = train_tree_rl_step(
        pol,
        pol_ema,
        opt,
        ep,
        ep["tree_records"],
        micro_units=1,
        ppo_coef=0.45,
        awr_coef=0.65,
        kl_coef=0.22,
        snap_old_lp=True,
        max_branch_chunk=2,
        amp=False,
        device=dev,
    )
    assert torch.isfinite(torch.tensor(st_b["l_world"])) and torch.isfinite(torch.tensor(st_r["l_ppo"]))
    assert float(pol.pair_mem_mid.out_proj[-1].weight.abs().max().item()) > 0.0








