"""Unit tests for `DenseAPCNet`, `cv_tol` invariance, `forward_seq` vs `forward_step` parity,
Per-CV Privileged Critic + CRN-CF black-box training step, and zero-leakage `PublicRunner` deployment."""
from __future__ import annotations

import copy

import torch

import hflash
from aio.dense_apc import (
    DenseAPCController,
    DenseAPCNet,
    PrivilegedCVCritic,
    SysIDHeads,
    encode_public_obs,
    extract_per_cv_cost,
)
from aio.dense_train import (
    _episode_forward_belief,
    collect_blackbox_rollout,
    compute_per_cv_td_lambda,
    evaluate_h5_canary,
    train_actor_and_sysid_step,
    train_critic_step,
)
from aio.nodiff_env import NoDiffEnvFactory
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.runner import PublicRunner


def test_cv_tol_unit_invariance_and_zone_stiffness():
    batch = hflash.build(4, seed=10_000_042, dims="12x5", family="standard_v2", device="cpu", iz_p=0.8, stock_p=0.5)
    st = hflash.reset(batch)
    obs_n = hflash.observe(batch, st, 0, units="normalized")
    obs_p = hflash.observe(batch, st, 0, units="physical")
    assert "cv_tol" in obs_n and "cv_tol" in obs_p

    # Normalized and physical encoding must match exactly
    cv_n, mv_n, p_n, cm_n, mm_n, s_n = encode_public_obs(obs_n)
    cv_p, mv_p, p_p, cm_p, mm_p, s_p = encode_public_obs(obs_p)
    assert torch.allclose(cv_n, cv_p, atol=1e-4, rtol=1e-4)
    assert torch.allclose(mv_n, mv_p, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_n, s_p)

    # Zone CVs must expose non-trivial stiffness log(band/tol) > 0.5
    zon_m = obs_n["cv_is_zone"] > 0.5
    if bool(zon_m.any()):
        log_stiff = cv_n[..., 11][zon_m]
        assert float(log_stiff.max().item()) > 0.5, f"Expected stiff zone CV, got max log_stiff={log_stiff.max().item()}"


def test_unpaired_sign_zero_parity():
    batch = hflash.build(4, seed=10_000_043, dims="12x5", family="standard_v2", device="cpu")
    st = hflash.reset(batch)
    obs_u = hflash.observe(batch, st, 0, units="normalized", unpaired=True)
    _, mv_u, p_u, _, _, s_u = encode_public_obs(obs_u)
    assert float(p_u.abs().max().item()) == 0.0
    assert float(mv_u[..., 6].abs().max().item()) == 0.0  # sign_can == 0.0 when blind!
    assert torch.all(s_u == 1.0)


def test_forward_seq_vs_forward_step_parity_including_wraparound():
    torch.manual_seed(0)
    # Use small window=24 and lags=(1,2,4,8,16) over T=36 to test BOTH lag gathering AND ring wraparound!
    net = DenseAPCNet(d=64, n_layers=2, n_heads=4, window=24, lags=(1, 2, 4, 8, 16))
    net.eval()
    B, T, ncv, nmv = 2, 36, 6, 3
    cv_f = torch.randn(B, T, ncv, 20)
    mv_f = torch.randn(B, T, nmv, 8)
    pair = torch.zeros(B, T, ncv, nmv)
    pair[:, :, 0, 0] = 1.0
    pair[:, :, 1, 1] = 1.0
    cm = torch.ones(B, T, ncv)
    cm[:, :, -1] = 0.0
    mm = torch.ones(B, T, nmv)

    with torch.no_grad():
        mu_seq, ls_seq, hcv_seq, hmv_seq, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        state = None
        mus, lss = [], []
        for t in range(T):
            mu_t, ls_t, _, _, state = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], state)
            mus.append(mu_t)
            lss.append(ls_t)
        mu_step = torch.stack(mus, dim=1)
        ls_step = torch.stack(lss, dim=1)

    max_diff_mu = float((mu_seq - mu_step).abs().max().item())
    max_diff_ls = float((ls_seq - ls_step).abs().max().item())
    assert max_diff_mu < 1e-4, f"mu seq vs step mismatch: {max_diff_mu}"
    assert max_diff_ls < 1e-4, f"log_std seq vs step mismatch: {max_diff_ls}"


def test_per_cv_cost_matches_step_loss_and_end_to_end_blackbox_step():
    torch.manual_seed(1)
    dev = torch.device("cpu")
    policy = DenseAPCNet(d=64, n_layers=2, n_heads=4, window=32, lags=(1, 2, 4, 8, 16)).to(dev)
    sysid = SysIDHeads(d=64, d_pair=16).to(dev)
    critic = PrivilegedCVCritic(d_pol=64, d_q=64, n_heads=4, n_layers=2).to(dev)
    critic_targ = copy.deepcopy(critic)

    # Check exact per-CV cost identity on a synthetic batch with row_perm
    b = hflash.build(4, seed=10_000_099, dims="12x5", family="standard_v2", device="cpu", permute_slots=True, iz_p=0.5)
    st = hflash.reset(b)
    a = torch.zeros(4, 5)
    _, out = hflash.step(b, st, a, 0)
    cv_c, mv_c = extract_per_cv_cost(b, out, 0)
    n_row = (b.c["trk"] + b.c["zon"]).sum(dim=-1).clamp_min(1.0)
    rebuilt = (cv_c.sum(dim=-1) + mv_c) / n_row
    alive = ~(out.fail | out.trip)
    assert torch.allclose(rebuilt[alive], out.loss.float()[alive], atol=1e-4, rtol=1e-4)

    # Run full black-box rollout + CRN-CF critic step + dense dQ/da actor step on BOTH synth AND mech-dev!
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        mech_batch=2,
        unpaired_prob=0.5,
        faults_prob=0.25,
        stock_p=0.4,
        iz_p=0.5,
        teacher_mode="public_mpc",
        precompute_baselines=True,
        precompute_teacher_baseline=False,
        baseline_steps=24,
        base_seed=12345,
    )
    opt_q = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    opt_pi = torch.optim.AdamW(list(policy.parameters()) + list(sysid.parameters()), lr=1e-3)
    log_alpha = torch.tensor(-3.0, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=1e-3)

    for force_mech in (False, True):
        ready = factory.build_one(force_mech=force_mech)
        ep = collect_blackbox_rollout(
            ready,
            policy,
            steps=32,
            device=dev,
            amp=False,
            mode="teacher_noisy" if not force_mech else "policy",
            n_cf_steps=3,
            k_cf=4,
        )
        mu_a, ls_a, hcv_a, hmv_a = _episode_forward_belief(policy, ep, dev, amp=False)
        y_cv, y_mv, v_cv, _ = compute_per_cv_td_lambda(
            critic_targ, ep, mu_a, ls_a, hcv_a, hmv_a, gamma=0.99, lam=0.85, device=dev
        )
        qst = train_critic_step(
            critic, critic_targ, opt_q, ep, hcv_a, hmv_a, mu_a, y_cv, y_mv, v_cv,
            gamma=0.99, k_cf=4, cf_weight=1.5, batch_states=32, device=dev,
        )
        pst = train_actor_and_sysid_step(
            policy, sysid, critic, opt_pi, log_alpha, opt_alpha, ep,
            chunk_len=16, sysid_coef=0.5, bc_coef=0.1, use_q_grad=True,
            target_entropy=-0.5, amp=False, device=dev,
        )
        assert qst["q_gn"] > 0.0 and torch.isfinite(torch.tensor(qst["l_q_td"]))
        assert pst["pi_gn"] > 0.0 and torch.isfinite(torch.tensor(pst["l_q_pi"]))


def test_public_runner_deployment_zero_leakage():
    net = DenseAPCNet(d=64, n_layers=2, n_heads=4, window=32, lags=(1, 2, 4, 8))
    net.eval()
    ctl = DenseAPCController(net, device=torch.device("cpu"), amp=False)
    assert _contains_forbidden_ref(ctl) is None

    b = hflash.build(2, seed=10_000_123, dims="12x5", family="standard_v2", device="cpu")
    res_p = PublicRunner(unpaired=False).run([b], ctl, steps=20)
    res_u = PublicRunner(unpaired=True).run([b], ctl, steps=20)
    assert torch.isfinite(res_p.unit_losses).all()
    assert torch.isfinite(res_u.unit_losses).all()
    assert _contains_forbidden_ref(ctl) is None


def test_evaluate_h5_canary_scalar_unpack_and_prbs_fast_path(tmp_path):
    import json

    dev = torch.device("cpu")
    policy = DenseAPCNet(d=64, n_layers=2, n_heads=4, window=32, lags=(1, 2, 4, 8)).to(dev)
    b = hflash.build(4, seed=10_000_201, dims="12x5", family="standard_v2", device="cpu")
    refs = {
        "schema": "aiogym-bench-refs/1.0",
        "version": "H5",
        "suite": "synth-12x5",
        "n_units": 4,
        "n_windows": 1,
        "steps": 360,
        "hold_losses": [10.0, 12.0, 8.0, 15.0],
        "oracle_losses": [1.0, 1.5, 1.0, 2.0],
    }
    (tmp_path / "tiny.refs.json").write_text(json.dumps(refs))
    out = evaluate_h5_canary(
        policy,
        tmp_path,
        dev,
        suites=(("synth-12x5", 4, "tiny.refs.json"),),
        cached_batches={"synth-12x5": [b]},
    )
    assert "synth-12x5" in out and isinstance(out["synth-12x5"]["h5"], float) and "q0" in out["synth-12x5"]

    # PRBS fast path skips policy forward_step cleanly and produces valid CRN-CF records
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mech_prob=0.0,
        unpaired_prob=0.5,
        precompute_baselines=False,
        base_seed=99,
    )
    ready = factory.build_one(force_mech=False)
    ep = collect_blackbox_rollout(ready, policy, steps=36, device=dev, amp=False, mode="prbs", n_cf_steps=2, k_cf=8)
    assert len(ep["cf_records"]) == 2 and ep["act_can"].abs().max().item() > 0.05
