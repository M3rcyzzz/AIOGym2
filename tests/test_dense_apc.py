"""Unit tests for `DenseAPCNet` v2 (`NeuralPairMemory`), `cv_tol` invariance, `forward_seq` vs
`forward_step` parity (including wraparound and chunked prefix continuation), Per-CV Privileged
Critic + sustained CRN-CF + Online DAgger + TD3+BC black-box training step, and zero-leakage deployment."""
from __future__ import annotations

import copy
import json

import torch

import hflash
from hflash.bench.scale import BENCH_VERSION
from hflash.control.oracle import compute_batch_sha256
from aio.dense_apc import (
    DenseAPCController,
    DenseAPCNet,
    PrivilegedCVCritic,
    SysIDHeads,
    encode_public_obs,
    extract_per_cv_cost,
    load_dense_policy,
    save_dense_ckpt,
)
from aio.dense_train import (
    _compute_unit_tail_weights,
    _cosine_lr,
    _episode_forward_belief,
    _maybe_trim_cuda_cache,
    _pess_target,
    _quiet_margin_sleep_seconds,
    _sample_replay_episode,
    collect_blackbox_rollout,
    compute_per_cv_targets,
    evaluate_aiogym_bench,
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

    cv_n, mv_n, p_n, cm_n, mm_n, s_n = encode_public_obs(obs_n)
    cv_p, mv_p, p_p, cm_p, mm_p, s_p = encode_public_obs(obs_p)
    assert torch.allclose(cv_n, cv_p, atol=1e-4, rtol=1e-4)
    assert torch.allclose(mv_n, mv_p, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_n, s_p)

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
    assert float(mv_u[..., 6].abs().max().item()) == 0.0
    assert torch.all(s_u == 1.0)


def test_forward_seq_vs_forward_step_and_chunk_prefix_parity():
    torch.manual_seed(0)
    # Small window=24 and lags=(1,2,4,8,16) over T=40 tests NeuralPairMemory + lag gather + ring wraparound!
    net = DenseAPCNet(d=64, n_layers=2, n_heads=4, d_pair=16, window=24, lags=(1, 2, 4, 8, 16))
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
        mu_seq, _, _, zp_seq, _, _ = net.forward_seq(cv_f, mv_f, pair, cm, mm)
        state = None
        mus, zps = [], []
        for t in range(T):
            mu_t, _, _, zp_t, state = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], state)
            mus.append(mu_t)
            zps.append(zp_t)
        mu_step = torch.stack(mus, dim=1)
        zp_step = torch.stack(zps, dim=1)

        # Also test exact chunked NeuralPairMemory + GRU prefix carry for s_start = 10 (< max_lag) and s_start = 20 (> max_lag)
        for s_start in (10, 20):
            _, _, _, _, gh0, ps0 = net.forward_seq(
                cv_f[:, :s_start], mv_f[:, :s_start], pair[:, :s_start], cm[:, :s_start], mm[:, :s_start]
            )
            _, _, _, zp_chunk, _, _ = net.forward_seq(
                cv_f[:, s_start:],
                mv_f[:, s_start:],
                pair[:, s_start:],
                cm[:, s_start:],
                mm[:, s_start:],
                gru_h0=gh0,
                pair_state0=ps0,
                t_offset=s_start,
            )
            zp_chunk_diff = float((zp_seq[:, s_start:] - zp_chunk).abs().max().item())
            assert zp_chunk_diff < 1e-4, f"NeuralPairMemory chunk prefix mismatch at s_start={s_start}: {zp_chunk_diff}"

    max_diff_mu = float((mu_seq - mu_step).abs().max().item())
    max_diff_zp = float((zp_seq - zp_step).abs().max().item())
    assert max_diff_zp < 1e-4, f"z_pair seq vs step mismatch: {max_diff_zp}"
    assert max_diff_mu < 1e-4, f"mu seq vs step mismatch: {max_diff_mu}"


def test_per_cv_cost_and_end_to_end_dense_v2_blackbox_step(tmp_path):
    torch.manual_seed(1)
    dev = torch.device("cpu")
    policy = DenseAPCNet(d=64, n_layers=2, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8, 16)).to(dev)
    policy_ema = copy.deepcopy(policy)
    sysid = SysIDHeads(d=64, d_pair_in=16, d_pair=16).to(dev)
    critic = PrivilegedCVCritic(d_pol=64, d_q=64, n_heads=4, n_layers=2).to(dev)
    critic_targ = copy.deepcopy(critic)

    b = hflash.build(4, seed=10_000_099, dims="12x5", family="standard_v2", device="cpu", permute_slots=True, iz_p=0.5)
    st = hflash.reset(b)
    a = torch.zeros(4, 5)
    _, out = hflash.step(b, st, a, 0)
    cv_c, mv_c = extract_per_cv_cost(b, out, 0)
    n_row = (b.c["trk"] + b.c["zon"]).sum(dim=-1).clamp_min(1.0)
    rebuilt = (cv_c.sum(dim=-1) + mv_c) / n_row
    alive = ~(out.fail | out.trip)
    assert torch.allclose(rebuilt[alive], out.loss.float()[alive], atol=1e-4, rtol=1e-4)

    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        mech_batch=2,
        mech_drift_prob=1.0,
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

    for force_mech in (False, True):
        ready = factory.build_one(force_mech=force_mech)
        ep = collect_blackbox_rollout(
            ready,
            policy,
            steps=32,
            device=dev,
            amp=False,
            mode="policy",
            n_cf_steps=3,
            k_cf=6,
            m_pert=2,
            query_teacher=True,
        )
        assert bool(ep["has_teacher"].all()), "Online DAgger should record teacher labels on both synth and mech-dev!"
        mu_a, hcv_a, hmv_a = _episode_forward_belief(policy, ep, dev, amp=False)
        y_cv, y_mv, v_cv, _ = compute_per_cv_targets(
            critic_targ, ep, mu_a, hcv_a, hmv_a, gamma=0.99, lam=0.80, is_fresh_onpolicy=True, device=dev
        )
        qst = train_critic_step(
            critic,
            critic_targ,
            opt_q,
            ep,
            hcv_a,
            hmv_a,
            mu_a,
            y_cv,
            y_mv,
            v_cv,
            gamma=0.99,
            cf_weight=1.5,
            batch_states=32,
            device=dev,
        )
        pst = train_actor_and_sysid_step(
            policy,
            policy_ema,
            sysid,
            critic,
            opt_pi,
            ep,
            chunk_len=16,
            sysid_coef=0.6,
            bc_coef=0.5,
            blind_dag_start=12,
            blind_dag_mult=0.5,
            q_weight=0.2,
            tr_coef=0.3,
            amp=False,
            device=dev,
        )
        assert qst["q_gn"] > 0.0 and torch.isfinite(torch.tensor(qst["l_q_td"]))
        assert pst["pi_gn"] > 0.0 and torch.isfinite(torch.tensor(pst["l_q_pi"]))

    # Save & reload checkpoint parity
    ckpt_p = str(tmp_path / "dense_v2.pt")
    save_dense_ckpt(ckpt_p, policy, sysid, critic, policy_ema=policy_ema, critic_targ=critic_targ)
    loaded, meta_ck = load_dense_policy(ckpt_p, device=dev)
    assert meta_ck["arch"] == "dense_apc_v2"
    for p1, p2 in zip(policy.parameters(), loaded.parameters()):
        assert torch.allclose(p1, p2)


def test_public_runner_deployment_zero_leakage_multi_size():
    net = DenseAPCNet(d=64, n_layers=2, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8))
    net.eval()
    ctl = DenseAPCController(net, device=torch.device("cpu"), amp=False)
    assert _contains_forbidden_ref(ctl) is None

    for dims in ("12x5", "24x10"):
        b = hflash.build(2, seed=10_000_123, dims=dims, family="standard_v2", device="cpu")
        res_p = PublicRunner(unpaired=False).run([b], ctl, steps=16)
        res_u = PublicRunner(unpaired=True).run([b], ctl, steps=16)
        assert torch.isfinite(res_p.unit_losses).all()
        assert torch.isfinite(res_u.unit_losses).all()
    assert _contains_forbidden_ref(ctl) is None


def test_evaluate_aiogym_bench_and_prbs_fast_path(tmp_path):
    dev = torch.device("cpu")
    policy = DenseAPCNet(d=64, n_layers=2, n_heads=4, d_pair=16, window=32, lags=(1, 2, 4, 8)).to(dev)
    b = hflash.build(4, seed=10_000_201, dims="12x5", family="standard_v2", device="cpu")
    refs = {
        "schema": "aiogym-bench-refs/1.0",
        "version": BENCH_VERSION,
        "frozen": True,
        "batch_sha256": compute_batch_sha256([b]),
        "hold_failed": [False] * b.n,
        "hold_tripped": [False] * b.n,
        "suite": "synth-12x5",
        "n_units": 4,
        "n_windows": 1,
        "steps": 24,
        "hold_losses": [10.0, 12.0, 8.0, 15.0],
        "oracle_losses": [1.0, 1.5, 1.0, 2.0],
    }
    (tmp_path / "tiny.refs.json").write_text(json.dumps(refs))
    out = evaluate_aiogym_bench(
        policy,
        tmp_path,
        dev,
        suites=(("synth-12x5", 4, "tiny.refs.json"),),
        steps=24,
        cached_batches={"synth-12x5": [b]},
    )
    assert "synth-12x5" in out and isinstance(out["synth-12x5"]["score"], float) and "q0" in out["synth-12x5"]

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
    assert len(ep["cf_records"]) == 2 and ep["act_can"].abs().max().item() > 0.05 and ep["mode"] == "prbs"


def test_v21_soft_pessimism_cosine_lr_and_pregate_tr():
    q1 = torch.tensor([2.0, 5.0])
    q2 = torch.tensor([4.0, 3.0])
    assert torch.allclose(_pess_target(q1, q2, 0.0), torch.tensor([3.0, 4.0]))
    assert torch.allclose(_pess_target(q1, q2, 0.5), torch.maximum(q1, q2))
    soft = _pess_target(q1, q2, 0.15)
    assert torch.all((soft > 0.5 * (q1 + q2)) & (soft < torch.maximum(q1, q2)))

    assert _cosine_lr(3e-4, 10, 40, 2000, 0.15) == 3e-4
    mid = _cosine_lr(3e-4, 1040, 40, 2000, 0.15)
    assert abs(mid - 3e-4 * 0.575) < 1e-8
    assert abs(_cosine_lr(3e-4, 5000, 40, 2000, 0.15) - 3e-4 * 0.15) < 1e-10

    # Pre-gate TR anchor must work even when q_weight == 0.0 (e.g., PRBS batches before Critic calibration)
    torch.manual_seed(7)
    dev = torch.device("cpu")
    policy = DenseAPCNet(d=32, n_layers=1, n_heads=2, d_pair=8, window=16, lags=(1, 2, 4)).to(dev)
    policy_ema = copy.deepcopy(policy)
    for p in policy_ema.parameters():
        p.data.add_(0.05)
    sysid = SysIDHeads(d=32, d_pair_in=8, d_pair=8).to(dev)
    critic = PrivilegedCVCritic(d_pol=32, d_q=32, n_heads=2, n_layers=1).to(dev)
    opt_pi = torch.optim.AdamW(list(policy.parameters()) + list(sysid.parameters()), lr=1e-3)
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mech_prob=0.0,
        precompute_baselines=False,
        base_seed=77,
    )
    ep = collect_blackbox_rollout(
        factory.build_one(force_mech=False), policy, steps=20, device=dev, amp=False, mode="prbs", n_cf_steps=1, k_cf=4, m_pert=1
    )
    pst = train_actor_and_sysid_step(
        policy, policy_ema, sysid, critic, opt_pi, ep,
        chunk_len=16, sysid_coef=0.6, bc_coef=0.0, blind_dag_start=8, blind_dag_mult=0.5,
        q_weight=0.0, tr_coef=0.5, amp=False, device=dev,
    )
    assert pst["l_tr"] > 0.0 and torch.isfinite(torch.tensor(pst["l_tr"]))


def test_v21_cuda_cache_guard_and_adaptive_chunking(monkeypatch):
    # CPU / None should be safe no-ops
    assert _maybe_trim_cuda_cache(None) is False
    assert _maybe_trim_cuda_cache(torch.device("cpu")) is False

    # Mocked CUDA device crossing 72% reserved triggers empty_cache once
    calls = []

    class _Props:
        total_memory = 16 * 1024**3

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: _Props())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("trim"))

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: int(0.50 * _Props.total_memory))
    assert _maybe_trim_cuda_cache(torch.device("cuda"), frac=0.72) is False
    assert calls == []

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: int(0.80 * _Props.total_memory))
    assert _maybe_trim_cuda_cache(torch.device("cuda"), frac=0.72) is True
    assert calls == ["trim"]

    assert _maybe_trim_cuda_cache(torch.device("cuda"), force=True) is True
    assert calls == ["trim", "trim"]


def test_controller_microbatch_parity_and_actor_soft_pess():
    torch.manual_seed(11)
    dev = torch.device("cpu")
    net = DenseAPCNet(d=48, n_layers=2, n_heads=4, d_pair=12, window=16, lags=(1, 2, 4)).to(dev)
    net.eval()
    b = hflash.build(6, seed=10_000_333, dims="12x5", family="standard_v2", device="cpu")
    ctl_full = DenseAPCController(net, device=dev, amp=False, max_batch=None)
    ctl_chunk = DenseAPCController(net, device=dev, amp=False, max_batch=2)
    res_full = PublicRunner(unpaired=False).run([b], ctl_full, steps=16)
    res_chunk = PublicRunner(unpaired=False).run([b], ctl_chunk, steps=16)
    assert torch.allclose(res_full.unit_losses, res_chunk.unit_losses, atol=1e-4, rtol=1e-4)
    assert _contains_forbidden_ref(ctl_chunk) is None


def test_v22_tail_weights_prioritized_replay_and_quiet_margin():
    from datetime import datetime, timedelta, timezone

    dev = torch.device("cpu")
    ep_pol = {
        "B": 4,
        "mode": "policy",
        "unit_score": torch.tensor([80.0, 15.0, -60.0, -100.0]),
        "unit_trip": torch.tensor([0.0, 0.0, 0.0, 1.0]),
    }
    tw = _compute_unit_tail_weights(ep_pol, max_w=3.5, device=dev)
    assert torch.allclose(tw, torch.tensor([1.0, 1.5, 3.0, 3.5]), atol=1e-5)
    # PRBS episodes must stay unweighted so random excitation trips don't skew gradients
    assert torch.allclose(_compute_unit_tail_weights({**ep_pol, "mode": "prbs"}, max_w=3.5, device=dev), torch.ones(4))
    assert torch.allclose(_compute_unit_tail_weights(ep_pol, max_w=1.0, device=dev), torch.ones(4))

    # Prioritized replay must oversample failing/tripped policy batches over easy or PRBS batches
    replay = [
        {"id": "easy", "mode": "policy", "ep_score_est": 65.0, "trip_rate": 0.0},
        {"id": "hard", "mode": "policy", "ep_score_est": -60.0, "trip_rate": 0.5},
        {"id": "prbs", "mode": "prbs", "ep_score_est": -90.0, "trip_rate": 0.8},
    ]
    g = torch.Generator().manual_seed(42)
    counts = {"easy": 0, "hard": 0, "prbs": 0}
    for _ in range(600):
        counts[_sample_replay_episode(replay, priority=1.5, rng=g)["id"]] += 1
    assert counts["hard"] > 2.2 * counts["easy"], f"Expected prioritized replay to favor hard episode: {counts}"
    assert abs(counts["easy"] - counts["prbs"]) < 60, f"Expected PRBS at neutral weight: {counts}"

    # Pre-eval quiet-hours margin prevents an eval starting at 23:45 CST from spilling past 00:00 CST
    cst = timezone(timedelta(hours=8))
    t_2330 = datetime(2026, 12, 10, 23, 30, 0, tzinfo=cst).timestamp()
    t_2345 = datetime(2026, 12, 10, 23, 45, 0, tzinfo=cst).timestamp()
    t_0300 = datetime(2026, 12, 10, 3, 0, 0, tzinfo=cst).timestamp()
    t_1031 = datetime(2026, 12, 10, 10, 31, 0, tzinfo=cst).timestamp()
    assert _quiet_margin_sleep_seconds("00:00-10:30", margin_sec=1200.0, now=t_2330) == 0.0
    assert abs(_quiet_margin_sleep_seconds("00:00-10:30", margin_sec=1200.0, now=t_2345) - 38700.0) < 1.0
    assert abs(_quiet_margin_sleep_seconds("00:00-10:30", margin_sec=1200.0, now=t_0300) - 27000.0) < 1.0
    assert _quiet_margin_sleep_seconds("00:00-10:30", margin_sec=1200.0, now=t_1031) == 0.0

    # End-to-end check that rollout records unit_score/unit_trip and actor step accepts tail_weight_max=3.5
    torch.manual_seed(19)
    policy = DenseAPCNet(d=32, n_layers=1, n_heads=2, d_pair=8, window=16, lags=(1, 2, 4)).to(dev)
    policy_ema = copy.deepcopy(policy)
    sysid = SysIDHeads(d=32, d_pair_in=8, d_pair=8).to(dev)
    critic = PrivilegedCVCritic(d_pol=32, d_q=32, n_heads=2, n_layers=1).to(dev)
    opt_pi = torch.optim.AdamW(list(policy.parameters()) + list(sysid.parameters()), lr=1e-3)
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 3},
        mech_prob=0.0,
        precompute_baselines=True,
        baseline_steps=16,
        base_seed=2026,
    )
    ep = collect_blackbox_rollout(
        factory.build_one(force_mech=False), policy, steps=20, device=dev, amp=False, mode="policy", n_cf_steps=1, k_cf=4, m_pert=1
    )
    assert ep["unit_score"].shape == (3,) and ep["unit_trip"].shape == (3,)
    pst = train_actor_and_sysid_step(
        policy, policy_ema, sysid, critic, opt_pi, ep,
        chunk_len=16, sysid_coef=0.6, bc_coef=0.55, blind_dag_start=8, blind_dag_mult=0.5,
        q_weight=0.06, tr_coef=0.5, tail_weight_max=3.5, amp=False, device=dev,
    )
    assert pst["pi_gn"] > 0.0 and torch.isfinite(torch.tensor(pst["l_bc"])) and torch.isfinite(torch.tensor(pst["l_q_pi"]))
