"""Unit tests for the AIO M.4 5-category training arena and held-out evaluation envs."""
from __future__ import annotations

import types

import pytest
import torch

from aio.m4.arena import (
    ALL_NET_TOPOLOGIES,
    F_PRIOR,
    F_REC,
    F_SPEC,
    HISTORIES,
    M4_DEV_SEED_BASE,
    M4_EVAL_SEED_BASE,
    M4_TRAIN_SEED_MAX,
    M4_TRAIN_SEED_MIN,
    NET_MODES,
    PRIORS,
    REGIMES,
    TRAIN_NET_TOPOLOGIES,
    TRAIN_NET_Z,
    Field,
    HeaderBufferNetwork,
    ThermalNetwork,
    build_env,
    sample_ticket,
)
from aio.m4.eval_envs import (
    DEV_CASES,
    EVAL_CASES,
    BumplessPI,
    IndependentTanks,
    PairRig,
    hold_policy,
    make_eval_env,
    pairs,
    rollout_baseline,
    tune_pi,
)


def _cfg(window: int = 64, archive: int = 1, fast: int = 5) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        window=window,
        patch=8,
        refresh=8,
        fast=fast,
        deadband=0.1,
        archive=archive,
    )


def _assert_env_contract(env, cfg, b: int, c: int, m: int) -> None:
    assert env.b == b
    assert env.c == c
    assert env.m == m
    assert env.hist.shape == (b, cfg.window + 1, c + m, F_REC)
    assert env.snap.shape == (b, c + m, F_REC)
    assert env.spec.shape == (b, c + m, F_SPEC)
    assert env.prior.shape == (b, c, m, F_PRIOR)
    assert env.dt.shape == (b,)
    assert env.hist.dtype == torch.float32
    assert env.spec.dtype == torch.float32
    assert env.prior.dtype == torch.float32
    assert torch.isfinite(env.hist).all()
    assert torch.isfinite(env.snap).all()
    assert torch.isfinite(env.spec).all()
    assert torch.isfinite(env.prior).all()
    if cfg.archive:
        assert env.archive is not None
        assert env.archive.shape == (b, 1, cfg.window + 1, c + m, F_REC)
        assert torch.isfinite(env.archive).all()
    else:
        assert env.archive is None


# ---------------------------------------------------------------------------
# 1. Field: all 16 regimes, 5 histories, 3 priors, archive=0/1, FP32 step
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("regime", REGIMES)
def test_field_all_regimes_shapes_and_finite(regime: str) -> None:
    cfg = _cfg(window=64, archive=1)
    b, c, m, steps = 4, 2, 2, 16
    env = Field(cfg, b=b, c=c, m=m, seed=M4_TRAIN_SEED_MIN + 17, device="cpu", regime=regime, steps=steps)
    _assert_env_contract(env, cfg, b, c, m)

    gen = torch.Generator().manual_seed(123)
    for _ in range(steps):
        act = torch.randn(b, m, generator=gen).clamp(-1.0, 1.0)
        cost, metrics = env.step(act)
        assert cost.shape == (b,)
        assert metrics.shape == (b, 6)
        assert cost.dtype == torch.float32
        assert metrics.dtype == torch.float32
        assert torch.isfinite(cost).all()
        assert torch.isfinite(metrics).all()
        assert torch.isfinite(env.snap).all()


@pytest.mark.parametrize("history", HISTORIES)
@pytest.mark.parametrize("prior", PRIORS)
def test_field_histories_and_priors(history: str, prior: str) -> None:
    cfg = _cfg(window=32, archive=1)
    env = Field(
        cfg,
        b=3,
        c=2,
        m=2,
        seed=M4_TRAIN_SEED_MIN + 42,
        device="cpu",
        regime="ordinary",
        steps=12,
        prior=prior,
        history=history,
    )
    _assert_env_contract(env, cfg, 3, 2, 2)
    if prior == "none":
        assert (env.prior[..., 0] == 1.0).all()
        assert (env.prior[..., 1] == 0.0).all()
        assert (env.prior[..., 2] == 0.0).all()
    cost, metrics = env.step(torch.zeros(3, 2, dtype=torch.bfloat16))
    assert cost.dtype == torch.float32
    assert metrics.dtype == torch.float32
    assert torch.isfinite(cost).all()


def test_field_no_archive() -> None:
    cfg = _cfg(window=32, archive=0)
    env = Field(cfg, b=2, c=1, m=1, seed=M4_TRAIN_SEED_MIN + 5, device="cpu", regime="ordinary", steps=10)
    _assert_env_contract(env, cfg, 2, 1, 1)


def test_field_long_deadtime_dynamic_buffer_and_causality() -> None:
    cfg = _cfg(window=64, archive=1)
    steps = 128
    env = Field(cfg, b=16, c=1, m=1, seed=M4_TRAIN_SEED_MIN + 101, device="cpu", regime="long_deadtime", steps=steps)
    expected_max_delay = min(32, max(16, steps // 4))
    assert env.length >= max(36, expected_max_delay + 4)
    assert env.buf.shape == (16, env.length, 1)
    assert int(env.delay.min().item()) >= 8
    assert int(env.delay.max().item()) <= expected_max_delay

    # Verify causal delay via fork: two sibling forks diverging at t=0 must have identical
    # phys for at least min_delay ticks before the delayed pulse arrives.
    env.fork(2)
    min_delay = int(env.delay.min().item())
    act = torch.zeros(32, 1)
    act[1::2] = 1.0  # pulse only on odd fork at t=0
    env.step(act)
    assert torch.allclose(env.phys[0::2], env.phys[1::2], atol=1e-6)
    zero = torch.zeros(32, 1)
    for _ in range(min_delay - 2):
        env.step(zero)
        assert torch.allclose(env.phys[0::2], env.phys[1::2], atol=1e-6)


def test_field_boundary_quiet_equilibrium_and_center_pull_penalty() -> None:
    cfg = _cfg(window=32, archive=1)
    env = Field(cfg, b=12, c=2, m=2, seed=M4_TRAIN_SEED_MIN + 202, device="cpu", regime="boundary_quiet", steps=20)
    assert (env.q.abs() >= 0.90 - 1e-6).all()
    assert (env.q.abs() <= 0.97 + 1e-6).all()
    # Not clipped at ±1 yet -> saturation indicator is 0.
    assert (env.snap[:, env.c :, 6] == 0.0).all()

    env.fork(2)
    total_hold = torch.zeros(12)
    total_pull = torch.zeros(12)
    for _ in range(16):
        act = torch.zeros(24, 2)
        # Fork 0 holds steady; fork 1 pulls valve back toward 0.
        act[1::2] = -0.35 * env.q[1::2].sign()
        cost, _ = env.step(act)
        total_hold += cost[0::2]
        total_pull += cost[1::2]

    assert torch.allclose(total_hold, torch.zeros_like(total_hold), atol=1e-6)
    assert (total_pull > 0.05).all()


def test_field_zoh_quant_untimestamped_hold_and_quantization() -> None:
    cfg = _cfg(window=32, archive=1)
    env = Field(cfg, b=8, c=2, m=2, seed=M4_TRAIN_SEED_MIN + 303, device="cpu", regime="zoh_quant", steps=24)
    assert (env.zoh_period >= 4).all() and (env.zoh_period <= 8).all()

    ys = []
    for _ in range(24):
        env.step(torch.full((8, 2), 0.6))
        # Un-timestamped ZOH: valid==1 and age==0 on every tick.
        assert (env.snap[:, :2, 1] == 1.0).all()
        assert (env.snap[:, :2, 2] == 0.0).all()
        # Quantized to integer multiples of quant_step.
        rem = (env.y / env.quant_step - torch.round(env.y / env.quant_step)).abs()
        assert float(rem.max().item()) < 1e-4
        ys.append(env.y.clone())

    y_seq = torch.stack(ys, dim=1)  # (8, 24, 2)
    # Most ticks between ZOH refreshes must have exact zero diff even while actuator moves.
    zero_diff_frac = (y_seq.diff(dim=1) == 0.0).float().mean().item()
    assert zero_diff_frac > 0.55


def test_field_stiction_deadband_and_slip_feature() -> None:
    cfg = _cfg(window=32, archive=1)
    env = Field(cfg, b=16, c=1, m=1, seed=M4_TRAIN_SEED_MIN + 404, device="cpu", regime="stiction", steps=16)
    # Force clean initial point with readback enabled to verify deadband and slip feature 4 directly.
    env.q.zero_()
    env.a.zero_()
    env.read.fill_(1.0)
    env.snap[:, 1:, 5] = 1.0

    # Small step strictly below stick threshold -> q moves, a remains stuck, feature 4 shows q - a.
    small_frac = (0.4 * env.stick / env.rate).clamp(max=1.0)
    a_before = env.a.clone()
    env.step(small_frac)
    assert torch.equal(env.a, a_before)
    assert (env.q > 0.0).all()
    assert torch.allclose(env.snap[:, 1:, 4], env.q - env.a, atol=1e-6)
    assert (env.snap[:, 1:, 4].abs() > 0.01).all()

    # Large step well above stick threshold -> valve breaks free and a moves.
    env.step(torch.ones(16, 1))
    assert (env.a > a_before).all()


def test_field_confounded_pi_creates_causal_inversion_correlation() -> None:
    cfg = _cfg(window=64, archive=0)
    env = Field(
        cfg,
        b=32,
        c=1,
        m=1,
        seed=M4_TRAIN_SEED_MIN + 505,
        device="cpu",
        regime="ordinary",
        steps=16,
        prior="full",
        history="confounded_pi",
    )
    # During prehistory, load disturbances rejected by closed-loop PI induce negative
    # static covariance between (gain_sign * q) and y on average.
    y_h = env.hist[:, 1:, 0, 0]
    q_h = env.hist[:, 1:, 1, 0]
    y_c = y_h - y_h.mean(dim=1, keepdim=True)
    q_c = q_h - q_h.mean(dim=1, keepdim=True)
    signed_cov = (y_c * q_c).mean(dim=1) * env.gain[:, 0, 0].sign()
    assert float(signed_cov.mean().item()) < 0.0


# ---------------------------------------------------------------------------
# 2. ThermalNetwork & HeaderBufferNetwork
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("topology", ALL_NET_TOPOLOGIES)
@pytest.mark.parametrize("stress", [False, True])
def test_thermal_network_topologies_and_stress(topology: str, stress: bool) -> None:
    cfg = _cfg(window=32, archive=1)
    b, z, steps = 3, 4, 16
    env = ThermalNetwork(
        cfg, b=b, z=z, seed=M4_TRAIN_SEED_MIN + 601, device="cpu", steps=steps,
        topology=topology, mode="mixed", prior="mixed", stress=stress,
    )
    _assert_env_contract(env, cfg, b, 2 * z, 3 * z + 1)
    for _ in range(steps):
        cost, metrics = env.step(torch.zeros(b, env.m))
        assert cost.shape == (b,) and metrics.shape == (b, 6)
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()


@pytest.mark.parametrize("topology", ALL_NET_TOPOLOGIES)
@pytest.mark.parametrize("mode", NET_MODES)
@pytest.mark.parametrize("stress", [False, True])
def test_header_buffer_network_physics_and_conservation(topology: str, mode: str, stress: bool) -> None:
    cfg = _cfg(window=32, archive=1)
    b, z, steps = 3, 4, 16
    env = HeaderBufferNetwork(
        cfg, b=b, z=z, seed=M4_TRAIN_SEED_MIN + 701, device="cpu", steps=steps,
        topology=topology, mode=mode, prior="full", stress=stress,
    )
    _assert_env_contract(env, cfg, b, 2 * z, 2 * z + 1)

    # Mass & enthalpy conservation of inter-unit Laplacians: column sums == 0.
    assert float(env.L_h.sum(dim=1).abs().max().item()) < 1e-5
    assert float(env.L_x.sum(dim=1).abs().max().item()) < 1e-5
    if mode == "direct":
        assert (env.snap[:, env.c :, 9] == 1.0).all()
    elif mode == "inner":
        assert (env.snap[:, env.c :, 9] == 0.5).all()

    gen = torch.Generator().manual_seed(77)
    for _ in range(steps):
        act = torch.randn(b, env.m, generator=gen).clamp(-1.0, 1.0)
        cost, metrics = env.step(act)
        assert cost.shape == (b,) and metrics.shape == (b, 6)
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()
        assert (env.h > 0.0).all()
        assert (env.limit > 0.0).all() and (env.limit <= 1.0 + 1e-6).all()


# ---------------------------------------------------------------------------
# 3. fork(G=3): exact exogenous sharing & divergent trajectories
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["field", "thermal", "header"])
def test_fork_exact_exogenous_sharing_and_divergence(family: str) -> None:
    cfg = _cfg(window=32, archive=1)
    b, g, steps = 2, 3, 12
    if family == "field":
        env = Field(cfg, b=b, c=2, m=2, seed=M4_TRAIN_SEED_MIN + 801, device="cpu", regime="ordinary", steps=steps)
    elif family == "thermal":
        env = ThermalNetwork(cfg, b=b, z=3, seed=M4_TRAIN_SEED_MIN + 802, device="cpu", steps=steps, topology="ring")
    else:
        env = HeaderBufferNetwork(cfg, b=b, z=3, seed=M4_TRAIN_SEED_MIN + 803, device="cpu", steps=steps, topology="star")

    env.fork(g)
    assert env.b == b
    assert env.groups == g
    assert env.hist.shape[0] == b * g
    assert env.archive is not None and env.archive.shape[0] == b * g

    # Sibling forks share bitwise-identical exogenous tensors & prehistory.
    for attr in ("noise", "target", "hist", "archive", "dt", "prior", "spec"):
        t = getattr(env, attr)
        for k in range(1, g):
            assert torch.equal(t[0::g], t[k::g]), f"{family}.{attr} mismatch across forks"
    load_attr = "demand_load" if family == "header" else "load"
    lt = getattr(env, load_attr)
    for k in range(1, g):
        assert torch.equal(lt[0::g], lt[k::g])

    # Double fork must be rejected.
    with pytest.raises(ValueError):
        env.fork(2)

    # Divergent actions across sibling forks yield divergent costs & states.
    costs = []
    for _ in range(steps):
        act = torch.zeros(b * g, env.m)
        act[0::g] = 0.8
        act[1::g] = 0.0
        act[2::g] = -0.8
        c_step, m_step = env.step(act)
        assert torch.isfinite(c_step).all() and torch.isfinite(m_step).all()
        costs.append(c_step)
    total = torch.stack(costs, dim=1).sum(dim=1)
    assert not torch.allclose(total[0::g], total[2::g])


# ---------------------------------------------------------------------------
# 4. Strict train/OOD split & seed-band isolation (500+ sampled tickets)
# ---------------------------------------------------------------------------
def test_strict_train_ood_and_seed_isolation() -> None:
    cfg = _cfg(window=32, archive=1)
    categories: set[str] = set()
    families: set[str] = set()
    seen_topos: set[str] = set()
    seen_zs: set[int] = set()

    for step in range(1, 551):
        desc, action_seed = sample_ticket(seed=81, step=step, iters=1000, shapes_mode="mixed", mix_profile="v4_balanced")
        env_seed = desc["seed"]
        assert M4_TRAIN_SEED_MIN <= env_seed <= M4_TRAIN_SEED_MAX
        assert M4_TRAIN_SEED_MIN <= action_seed <= M4_TRAIN_SEED_MAX
        assert env_seed < M4_DEV_SEED_BASE < M4_EVAL_SEED_BASE
        assert action_seed < M4_DEV_SEED_BASE < M4_EVAL_SEED_BASE

        fam = desc["family"]
        assert fam in ("field", "thermal", "header")
        assert fam not in ("tank", "pair")
        families.add(fam)
        categories.add(desc["category"])

        if fam in ("thermal", "header"):
            assert desc["topology"] in TRAIN_NET_TOPOLOGIES
            assert desc["topology"] != "tree"
            assert desc["z"] in TRAIN_NET_Z
            assert desc["z"] < 6
            seen_topos.add(desc["topology"])
            seen_zs.add(desc["z"])

    # Confirm all 5 categories and all 3 training families are sampled from scratch.
    assert categories == {"single_loop", "complex_anomaly", "mimo", "compositional", "calm_confound"}
    assert families == {"field", "thermal", "header"}
    assert seen_topos == set(TRAIN_NET_TOPOLOGIES)
    assert seen_zs == set(TRAIN_NET_Z)

    # Confirm build_env works across every family and rejects eval-only families.
    for fam_step in range(1, 40):
        desc, _ = sample_ticket(seed=82, step=fam_step, iters=100, shapes_mode="micro", mix_profile="v4_balanced")
        env = build_env(cfg, desc, batch=2, steps=8, device="cpu")
        cost, metrics = env.step(torch.zeros(2, env.m))
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()

    with pytest.raises(ValueError):
        build_env(cfg, {"family": "tank", "c": 2, "m": 2, "seed": M4_TRAIN_SEED_MIN}, batch=2, steps=8, device="cpu")

    # Confirm DEV_CASES and EVAL_CASES seeds are strictly disjoint from train and from each other.
    dev_seeds = {c.seed for c in DEV_CASES}
    eval_seeds = {c.seed for c in EVAL_CASES}
    assert all(M4_TRAIN_SEED_MAX < s < M4_EVAL_SEED_BASE and s >= M4_DEV_SEED_BASE for s in dev_seeds)
    assert all(s >= M4_EVAL_SEED_BASE for s in eval_seeds)
    assert dev_seeds.isdisjoint(eval_seeds)


def test_sample_ticket_modes_and_fixed() -> None:
    for mode in ("micro", "mixed", "siso"):
        for profile in ("v4_balanced", "synth_only", "field_only"):
            desc, aseed = sample_ticket(seed=99, step=10, iters=100, shapes_mode=mode, mix_profile=profile)
            assert M4_TRAIN_SEED_MIN <= desc["seed"] <= M4_TRAIN_SEED_MAX
            assert M4_TRAIN_SEED_MIN <= aseed <= M4_TRAIN_SEED_MAX
            if profile in ("synth_only", "field_only") or mode == "siso":
                assert desc["family"] == "field"
            if mode == "siso":
                assert (desc["c"], desc["m"]) == (1, 1)

    desc_fix, _ = sample_ticket(seed=99, step=1, iters=100, fixed="12x5")
    assert desc_fix["family"] == "field" and (desc_fix["c"], desc_fix["m"]) == (12, 5)
    desc_th, _ = sample_ticket(seed=99, step=1, iters=100, fixed="thermal:4")
    assert desc_th["family"] == "thermal" and desc_th["z"] == 4
    with pytest.raises(ValueError):
        sample_ticket(seed=99, step=1, iters=100, fixed="thermal:6")


# ---------------------------------------------------------------------------
# 5. Held-out IndependentTanks & PairRig
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("archive", [0, 1])
def test_independent_tanks_contract(inner: bool, archive: int) -> None:
    cfg = _cfg(window=32, archive=archive)
    b, steps = 4, 16
    env = IndependentTanks(cfg, b=b, seed=M4_EVAL_SEED_BASE + 1, steps=steps, inner=inner, device="cpu")
    _assert_env_contract(env, cfg, b, 2, 2)
    with pytest.raises(ValueError):
        env.fork(2)
    for _ in range(steps):
        cost, metrics = env.step(torch.zeros(b, 2))
        assert cost.shape == (b,) and metrics.shape == (b, 6)
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()


@pytest.mark.parametrize(
    ("task", "lag_pair"),
    [("sign", (1, 9)), ("delay", (1, 9)), ("delay", (1, 20))],
)
@pytest.mark.parametrize("where", ["recent", "archive"])
@pytest.mark.parametrize("view", ["right", "wrong", "flat", "told"])
def test_pair_rig_exact_current_and_fast_suffix_equality(
    task: str,
    where: str,
    view: str,
    lag_pair: tuple[int, int],
) -> None:
    cfg = _cfg(window=64, archive=1, fast=5)
    n, steps = 4, 24
    env = PairRig(cfg, n=n, steps=steps, seed=M4_EVAL_SEED_BASE + 7, task=task, where=where, view=view, lag_pair=lag_pair)
    assert env.b == 2 * n
    assert env.hist.shape == (2 * n, cfg.window + 1, 2, F_REC)
    assert env.spec.shape == (2 * n, 2, F_SPEC)
    assert env.prior.shape == (2 * n, 1, 1, F_PRIOR)
    assert (env.archive is not None) == (where == "archive")

    # Core paired diagnostic invariants: exact current & fast-suffix equality between paired units.
    assert torch.equal(env.snap, pairs(env.snap))
    assert torch.equal(env.hist[:, -cfg.fast - 1 :], pairs(env.hist[:, -cfg.fast - 1 :]))

    with pytest.raises(ValueError):
        env.fork(2)
    for _ in range(steps):
        cost, metrics = env.step(torch.full((2 * n, 1), 0.25))
        assert cost.shape == (2 * n,) and metrics.shape == (2 * n, 6)
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()


# ---------------------------------------------------------------------------
# 6. Eval suites, BumplessPI, hold_policy & tune_pi
# ---------------------------------------------------------------------------
def test_all_eval_and_dev_cases_with_hold_and_bumpless_pi() -> None:
    cfg = _cfg(window=64, archive=1, fast=5)
    required_names = {
        "single", "quiet", "boundary_quiet", "slow", "long_deadtime", "inverse", "inventory",
        "single_blind", "pair_sign_recent", "pair_sign_archive", "pair_delay_recent", "pair_delay_archive",
        "thermal_tree_5z_stress", "header_tree_5z_stress", "transfer_direct", "transfer_inner",
        "mix_8x5", "big_12x5", "mimo_24x10", "mimo_48x20", "thermal_tree_7z_stress",
        "cascade", "outage", "zoh_quant", "stiction", "coupled_confounded",
    }
    eval_names = {c.name for c in EVAL_CASES}
    dev_names = {c.name for c in DEV_CASES}
    assert required_names.issubset(eval_names)
    assert required_names.issubset(dev_names)

    for case in EVAL_CASES:
        b = 2
        steps = 8
        env_h = make_eval_env(cfg, case, b=b, steps=steps, seed=case.seed, device="cpu")
        res_h = rollout_baseline(env_h, hold_policy, steps=steps)
        assert all(torch.isfinite(v).all() for v in res_h.values()), f"hold non-finite on {case.name}"

        env_pi = make_eval_env(cfg, case, b=b, steps=steps, seed=case.seed, device="cpu")
        pi = BumplessPI(0.35, 0.08)
        res_pi = rollout_baseline(env_pi, pi, steps=steps)
        assert all(torch.isfinite(v).all() for v in res_pi.values()), f"PI non-finite on {case.name}"


def test_tune_pi_on_dev_seeds() -> None:
    cfg = _cfg(window=32, archive=1, fast=5)
    kp_q, ki_q = tune_pi(cfg, "quiet", steps=12, dev_seed=M4_DEV_SEED_BASE + 1, b=4)
    assert (kp_q, ki_q) == (0.0, 0.0)

    kp_bq, ki_bq = tune_pi(cfg, "boundary_quiet", steps=12, dev_seed=M4_DEV_SEED_BASE + 2, b=4)
    assert (kp_bq, ki_bq) == (0.0, 0.0)

    kp_s, ki_s = tune_pi(cfg, "single", steps=16, dev_seed=M4_DEV_SEED_BASE + 3, b=4)
    assert kp_s >= 0.0 and ki_s >= 0.0
    # On ordinary single-loop, tuned PI should beat hold.
    env_pi = make_eval_env(cfg, "single", b=4, steps=16, seed=M4_EVAL_SEED_BASE + 3)
    env_h = make_eval_env(cfg, "single", b=4, steps=16, seed=M4_EVAL_SEED_BASE + 3)
    j_pi = float(rollout_baseline(env_pi, BumplessPI(kp_s, ki_s))["J"].mean())
    j_h = float(rollout_baseline(env_h, hold_policy)["J"].mean())
    assert j_pi < j_h


def test_header_buffer_stress_controllable_with_shared_header() -> None:
    cfg = _cfg(window=32, archive=1, fast=5)
    env_h = make_eval_env(cfg, "header_tree_5z_stress", b=4, steps=64, seed=M4_EVAL_SEED_BASE + 99)
    res_h = rollout_baseline(env_h, hold_policy)

    env_c = make_eval_env(cfg, "header_tree_5z_stress", b=4, steps=64, seed=M4_EVAL_SEED_BASE + 99)
    pi = BumplessPI(0.9, 0.09)

    def coord_pi(e, t):
        a = pi(e, t)
        a[:, -1] = (-e.y[:, e.n :].mean(dim=1)).clamp(-1.0, 1.0)
        return a

    res_c = rollout_baseline(env_c, coord_pi)
    assert float(res_c["trip"].mean()) == 0.0
    assert float(res_c["J"].mean()) < float(res_h["J"].mean())

