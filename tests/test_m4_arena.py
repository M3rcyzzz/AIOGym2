"""Unit tests for the AIO M.4 / M.4.2 training arena, Hflash pretrain bridge, and eval suites."""
from __future__ import annotations

from collections import Counter
import types

import pytest
import torch

from aio.m4.arena import (
    ALL_NET_TOPOLOGIES,
    COMPOSITIONAL_FAMILIES,
    F_PRIOR,
    F_REC,
    F_SPEC,
    FROZEN_EVAL_PLANTS,
    HFLASH_PRETRAIN_PLANTS,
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
    HflashPretrainArena,
    PhysicalField,
    ThermalNetwork,
    build_env,
    compositional_dims,
    sample_ticket,
)
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.eval_envs import (
    DEV_CASES,
    EVAL_CASES,
    PI_GRID_161,
    BumplessPI,
    IndependentTanks,
    PairRig,
    hold_policy,
    make_eval_env,
    pairs,
    rollout_baseline,
    tune_pi,
    tune_pi_expanded,
)
from aio.m4.rl import digest, roll, shared_update
from hflash.plants.registry import get_plant


def _cfg(window: int = 64, archive: int = 1, fast: int = 5) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        window=window,
        patch=8,
        refresh=8,
        fast=fast,
        deadband=0.1,
        archive=archive,
    )


def _assert_env_contract(env, cfg, b: int, c: int, m: int, archive_k: int | None = None) -> None:
    k_arc = int(cfg.archive) if archive_k is None else int(archive_k)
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
    assert hasattr(env, "last_max_viol") and env.last_max_viol.shape == (b,)
    assert hasattr(env, "last_any_viol") and env.last_any_viol.shape == (b,)
    assert hasattr(env, "last_econ_cost") and env.last_econ_cost.shape == (b,)
    if k_arc > 0:
        assert env.archive is not None
        assert env.archive.shape == (b, k_arc, cfg.window + 1, c + m, F_REC)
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

    env.fork(2)
    min_delay = int(env.delay.min().item())
    act = torch.zeros(32, 1)
    act[1::2] = 1.0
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
    assert (env.snap[:, env.c :, 6] == 0.0).all()

    env.fork(2)
    total_hold = torch.zeros(12)
    total_pull = torch.zeros(12)
    for _ in range(16):
        act = torch.zeros(24, 2)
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
        assert (env.snap[:, :2, 1] == 1.0).all()
        assert (env.snap[:, :2, 2] == 0.0).all()
        rem = (env.y / env.quant_step - torch.round(env.y / env.quant_step)).abs()
        assert float(rem.max().item()) < 1e-4
        ys.append(env.y.clone())

    y_seq = torch.stack(ys, dim=1)
    zero_diff_frac = (y_seq.diff(dim=1) == 0.0).float().mean().item()
    assert zero_diff_frac > 0.55


def test_field_stiction_deadband_and_slip_feature() -> None:
    cfg = _cfg(window=32, archive=1)
    env = Field(cfg, b=16, c=1, m=1, seed=M4_TRAIN_SEED_MIN + 404, device="cpu", regime="stiction", steps=16)
    env.q.zero_()
    env.a.zero_()
    env.read.fill_(1.0)
    env.snap[:, 1:, 5] = 1.0

    small_frac = (0.4 * env.stick / env.rate).clamp(max=1.0)
    a_before = env.a.clone()
    env.step(small_frac)
    assert torch.equal(env.a, a_before)
    assert (env.q > 0.0).all()
    assert torch.allclose(env.snap[:, 1:, 4], env.q - env.a, atol=1e-6)
    assert (env.snap[:, 1:, 4].abs() > 0.01).all()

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
    y_h = env.hist[:, 1:, 0, 0]
    q_h = env.hist[:, 1:, 1, 0]
    y_c = y_h - y_h.mean(dim=1, keepdim=True)
    q_c = q_h - q_h.mean(dim=1, keepdim=True)
    signed_cov = (y_c * q_c).mean(dim=1) * env.gain[:, 0, 0].sign()
    assert float(signed_cov.mean().item()) < 0.0


# ---------------------------------------------------------------------------
# 2. All 5 Compositional Families & PhysicalField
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


@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
def test_all_five_compositional_families_via_build_env_and_fork(family: str) -> None:
    cfg = _cfg(window=32, archive=2)
    b, z, g, steps = 2, 3, 2, 10
    exp_c, exp_m = compositional_dims(family, z)
    desc = dict(
        family=family,
        c=exp_c,
        m=exp_m,
        z=z,
        topology="ring",
        mode="mixed",
        prior="mixed",
        stress=True,
        seed=M4_TRAIN_SEED_MIN + 750,
    )
    env = build_env(cfg, desc, batch=b, steps=steps, device="cpu", archive_k=2)
    _assert_env_contract(env, cfg, b, exp_c, exp_m, archive_k=2)

    env.fork(g)
    assert env.b == b and env.groups == g
    assert env.archive is not None and env.archive.shape == (b * g, 2, cfg.window + 1, exp_c + exp_m, F_REC)
    for k in range(1, g):
        assert torch.equal(env.hist[0::g], env.hist[k::g])
        assert torch.equal(env.archive[0::g], env.archive[k::g])

    costs = []
    for _ in range(steps):
        act = torch.zeros(b * g, env.m)
        act[0::g] = 0.7
        act[1::g] = -0.7
        c_s, m_s = env.step(act)
        assert torch.isfinite(c_s).all() and torch.isfinite(m_s).all()
        assert torch.isfinite(env.last_max_viol).all()
        assert torch.isfinite(env.last_econ_cost).all()
        costs.append(c_s)
    total = torch.stack(costs, dim=1).sum(dim=1)
    assert not torch.allclose(total[0::g], total[1::g])


def test_physical_field_randomized_u_eq_and_build_env() -> None:
    cfg = _cfg(window=32, archive=2)
    desc_rand = dict(
        family="physical_field",
        c=2,
        m=2,
        regime="econ_dispatch",
        prior="full",
        history="random",
        randomize_u_eq=True,
        wrong_archive_prob=0.5,
        seed=M4_TRAIN_SEED_MIN + 777,
    )
    env_rand = build_env(cfg, desc_rand, batch=16, steps=12, device="cpu", archive_k=2)
    assert isinstance(env_rand, PhysicalField)
    _assert_env_contract(env_rand, cfg, 16, 2, 2, archive_k=2)
    # Randomized steady-state operating points must span non-zero valve equilibria.
    assert float(env_rand.u_eq.abs().max().item()) > 0.25
    assert float(env_rand.u_eq.std().item()) > 0.10
    assert float(env_rand.price.min().item()) > 0.0

    desc_zero = dict(desc_rand, randomize_u_eq=False, regime="multi_rate", wrong_archive_prob=0.0)
    env_zero = build_env(cfg, desc_zero, batch=8, steps=12, device="cpu", archive_k=1)
    _assert_env_contract(env_zero, cfg, 8, 2, 2, archive_k=1)
    assert float(env_zero.u_eq.abs().max().item()) == 0.0

    for _ in range(12):
        cost, metrics = env_rand.step(torch.full((16, 2), 0.2))
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()
        assert (env_rand.last_econ_cost >= 0.0).all()


# ---------------------------------------------------------------------------
# 3. HflashPretrainArena: zero leakage, fork exactness, finite costs & grads
# ---------------------------------------------------------------------------
def test_hflash_pretrain_arena_zero_leakage_and_contract() -> None:
    assert len(HFLASH_PRETRAIN_PLANTS) >= 16
    assert len(FROZEN_EVAL_PLANTS) >= 20
    assert set(HFLASH_PRETRAIN_PLANTS).isdisjoint(FROZEN_EVAL_PLANTS)
    for pname in HFLASH_PRETRAIN_PLANTS:
        info = get_plant(pname, include_contrib=False)
        assert info.suite == "pretrain_suite"
        assert info.split == "train"
        assert not info.heldout

    cfg = _cfg(window=32, archive=1)
    # Reject frozen eval plants and non-pretrain plants explicitly.
    for forbidden in ("boiler", "boiler2", "fccu", "dc_chiller", "tep", "tep9", "vam", "gaslib", "refrig", "badgwell", "qtank", "multidelay_col"):
        with pytest.raises(ValueError):
            HflashPretrainArena(cfg, b=2, plant_name=forbidden, seed=M4_TRAIN_SEED_MIN + 1, device="cpu", steps=8)

    for prior, ak in (("full", 1), ("mixed", 2), ("none", 0)):
        desc = dict(
            family="hflash_mech",
            plant_name="exothermic_cstr_direct",
            prior=prior,
            history="mixed",
            seed=M4_TRAIN_SEED_MIN + 888,
        )
        env = build_env(cfg, desc, batch=2, steps=8, device="cpu", archive_k=ak)
        assert isinstance(env, HflashPretrainArena)
        _assert_env_contract(env, cfg, 2, env.c, env.m, archive_k=ak)
        if prior == "none":
            assert (env.prior[..., 1] == 0.0).all()
            assert (env.prior[..., 2] == 0.0).all() or (env.prior[..., 0] == 0.0).any()


def test_hflash_pretrain_arena_fork_exact_exogenous_and_rloo_grad() -> None:
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.1, archive=1)
    env = HflashPretrainArena(
        cfg,
        b=2,
        plant_name="mixing_tank_cascade",
        seed=M4_TRAIN_SEED_MIN + 901,
        device="cpu",
        steps=16,
        prior="mixed",
    )
    _assert_env_contract(env, cfg, 2, env.c, env.m, archive_k=1)

    env.fork(2)
    assert env.b == 2 and env.groups == 2
    assert env.hist.shape[0] == 4
    assert env.archive is not None and env.archive.shape[0] == 4
    with pytest.raises(ValueError):
        env.fork(2)

    # Identical actions across sibling forks -> bitwise-identical costs, metrics & snaps.
    for _ in range(4):
        a_same = torch.tensor([[0.15] * env.m, [0.15] * env.m, [-0.10] * env.m, [-0.10] * env.m])
        c_s, m_s = env.step(a_same)
        assert torch.equal(c_s[0::2], c_s[1::2])
        assert torch.equal(m_s[0::2], m_s[1::2])
        assert torch.equal(env.snap[0::2], env.snap[1::2])

    # Divergent actions across sibling forks -> divergent trajectories & costs.
    tot = torch.zeros(4)
    for _ in range(6):
        a_diff = torch.tensor([[0.65] * env.m, [-0.65] * env.m, [0.65] * env.m, [-0.65] * env.m])
        c_d, m_d = env.step(a_diff)
        assert torch.isfinite(c_d).all() and torch.isfinite(m_d).all()
        tot += c_d
    assert not torch.allclose(tot[0::2], tot[1::2])

    # End-to-end RLOO roll + shared_update: finite costs, finite gradients, exact replay parity.
    net = DirectPolicy(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    env_rl = HflashPretrainArena(
        cfg,
        b=2,
        plant_name="cryo_heatpump",
        seed=M4_TRAIN_SEED_MIN + 902,
        device="cpu",
        steps=16,
        prior="full",
    )
    ep = roll(net, env_rl, steps=16, groups=2, seed=M4_TRAIN_SEED_MIN + 903, sigma=0.25)
    vals = shared_update(net, ep, opt, micro=8)
    assert torch.isfinite(vals).all()
    assert float(vals[5].item()) < 5e-4  # replay error
    d = digest(ep)
    assert all(torch.isfinite(v).all() for v in d.values())


# ---------------------------------------------------------------------------
# 4. fork(G=3): exact exogenous sharing & divergent trajectories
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

    for attr in ("noise", "target", "hist", "archive", "dt", "prior", "spec"):
        t = getattr(env, attr)
        for k in range(1, g):
            assert torch.equal(t[0::g], t[k::g]), f"{family}.{attr} mismatch across forks"
    load_attr = "demand_load" if family == "header" else "load"
    lt = getattr(env, load_attr)
    for k in range(1, g):
        assert torch.equal(lt[0::g], lt[k::g])

    with pytest.raises(ValueError):
        env.fork(2)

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
# 5. Strict train/OOD split & seed-band isolation (v4_balanced + v42_full)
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

    assert categories == {"single_loop", "complex_anomaly", "mimo", "compositional", "calm_confound"}
    assert families == {"field", "thermal", "header"}
    assert seen_topos == set(TRAIN_NET_TOPOLOGIES)
    assert seen_zs == set(TRAIN_NET_Z)

    for fam_step in range(1, 40):
        desc, _ = sample_ticket(seed=82, step=fam_step, iters=100, shapes_mode="micro", mix_profile="v4_balanced")
        env = build_env(cfg, desc, batch=2, steps=8, device="cpu")
        cost, metrics = env.step(torch.zeros(2, env.m))
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()

    with pytest.raises(ValueError):
        build_env(cfg, {"family": "tank", "c": 2, "m": 2, "seed": M4_TRAIN_SEED_MIN}, batch=2, steps=8, device="cpu")

    dev_seeds = {c.seed for c in DEV_CASES}
    eval_seeds = {c.seed for c in EVAL_CASES}
    assert all(M4_TRAIN_SEED_MAX < s < M4_EVAL_SEED_BASE and s >= M4_DEV_SEED_BASE for s in dev_seeds)
    assert all(s >= M4_EVAL_SEED_BASE for s in eval_seeds)
    assert dev_seeds.isdisjoint(eval_seeds)


def test_v42_full_six_slice_distribution_and_strict_isolation() -> None:
    n_tickets = 1000
    cat_counts: Counter[str] = Counter()
    fam_counts: Counter[str] = Counter()
    comp_topos: set[str] = set()
    comp_zs: set[int] = set()
    hflash_plants: set[str] = set()
    calm_wrong_probs: set[float] = set()

    for step in range(1, n_tickets + 1):
        desc, action_seed = sample_ticket(seed=420, step=step, iters=2000, shapes_mode="mixed", mix_profile="v42_full")
        env_seed = desc["seed"]
        assert M4_TRAIN_SEED_MIN <= env_seed <= M4_TRAIN_SEED_MAX
        assert M4_TRAIN_SEED_MIN <= action_seed <= M4_TRAIN_SEED_MAX

        fam = desc["family"]
        cat = desc["category"]
        assert fam not in ("tank", "pair")
        cat_counts[cat] += 1
        fam_counts[fam] += 1

        if fam in COMPOSITIONAL_FAMILIES:
            assert desc["topology"] in TRAIN_NET_TOPOLOGIES
            assert desc["topology"] != "tree"
            assert desc["z"] in TRAIN_NET_Z
            assert desc["z"] < 6
            assert (desc["c"], desc["m"]) == compositional_dims(fam, desc["z"])
            comp_topos.add(desc["topology"])
            comp_zs.add(desc["z"])
        elif fam == "hflash_mech":
            pname = desc["plant_name"]
            assert pname in HFLASH_PRETRAIN_PLANTS
            assert pname not in FROZEN_EVAL_PLANTS
            hflash_plants.add(pname)
        elif fam == "physical_field":
            assert desc["randomize_u_eq"] is True
            if cat == "calm_confound":
                calm_wrong_probs.add(float(desc["wrong_archive_prob"]))
        else:
            raise AssertionError(f"Unexpected family in v42_full: {fam!r}")

    # Verify all 6 slices match target industrial proportions within Monte Carlo tolerance.
    assert 0.15 <= cat_counts["single_loop"] / n_tickets <= 0.25          # target 20%
    assert 0.15 <= cat_counts["mimo"] / n_tickets <= 0.25                 # target 20%
    slice3 = (cat_counts["compositional"] + cat_counts["hflash_mech"]) / n_tickets
    assert 0.20 <= slice3 <= 0.30                                         # target 25% (16% + 9%)
    assert 0.12 <= cat_counts["compositional"] / n_tickets <= 0.21        # target 16%
    assert 0.06 <= cat_counts["hflash_mech"] / n_tickets <= 0.13          # target 9%
    assert 0.11 <= cat_counts["direct_sp_anomaly"] / n_tickets <= 0.20    # target 15%
    assert 0.07 <= cat_counts["econ_quality"] / n_tickets <= 0.14         # target 10%
    assert 0.07 <= cat_counts["calm_confound"] / n_tickets <= 0.14        # target 10%

    # All 5 compositional families, all train topologies, all train z, and multiple pretrain plants seen.
    assert set(COMPOSITIONAL_FAMILIES).issubset(fam_counts.keys())
    assert comp_topos == set(TRAIN_NET_TOPOLOGIES)
    assert comp_zs == set(TRAIN_NET_Z)
    assert len(hflash_plants) >= 10
    assert calm_wrong_probs == {0.25}


def test_sample_ticket_modes_and_fixed() -> None:
    for mode in ("micro", "mixed", "siso"):
        for profile in ("v4_balanced", "v42_full", "synth_only", "field_only"):
            desc, aseed = sample_ticket(seed=99, step=10, iters=100, shapes_mode=mode, mix_profile=profile)
            assert M4_TRAIN_SEED_MIN <= desc["seed"] <= M4_TRAIN_SEED_MAX
            assert M4_TRAIN_SEED_MIN <= aseed <= M4_TRAIN_SEED_MAX
            if profile in ("synth_only", "field_only"):
                assert desc["family"] == "field"
            if mode == "siso":
                assert (desc["c"], desc["m"]) == (1, 1)

    desc_fix, _ = sample_ticket(seed=99, step=1, iters=100, fixed="12x5")
    assert desc_fix["family"] == "field" and (desc_fix["c"], desc_fix["m"]) == (12, 5)
    desc_pfix, _ = sample_ticket(seed=99, step=1, iters=100, mix_profile="v42_full", fixed="12x5")
    assert desc_pfix["family"] == "physical_field" and (desc_pfix["c"], desc_pfix["m"]) == (12, 5)

    for fam in COMPOSITIONAL_FAMILIES:
        d_c, _ = sample_ticket(seed=99, step=1, iters=100, fixed=f"{fam}:4")
        assert d_c["family"] == fam and d_c["z"] == 4
        assert (d_c["c"], d_c["m"]) == compositional_dims(fam, 4)
        with pytest.raises(ValueError):
            sample_ticket(seed=99, step=1, iters=100, fixed=f"{fam}:6")

    d_hf, _ = sample_ticket(seed=99, step=1, iters=100, fixed="hflash:cryo_heatpump")
    assert d_hf["family"] == "hflash_mech" and d_hf["plant_name"] == "cryo_heatpump"
    for bad_hf in ("hflash:tep", "hflash:boiler", "hflash:fccu", "hflash:qtank"):
        with pytest.raises(ValueError):
            sample_ticket(seed=99, step=1, iters=100, fixed=bad_hf)


# ---------------------------------------------------------------------------
# 6. Held-out IndependentTanks & PairRig (including lag_pair=(1, 48))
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
        assert env.last_max_viol.shape == (b,) and torch.isfinite(env.last_max_viol).all()
        assert env.last_any_viol.shape == (b,)
        assert env.last_econ_cost.shape == (b,) and torch.isfinite(env.last_econ_cost).all()


@pytest.mark.parametrize(
    ("task", "lag_pair", "window"),
    [
        ("sign", (1, 9), 64),
        ("delay", (1, 9), 64),
        ("delay", (1, 20), 64),
        ("delay", (1, 48), 64),
        ("delay", (1, 48), 128),
    ],
)
@pytest.mark.parametrize("where", ["recent", "archive"])
@pytest.mark.parametrize("view", ["right", "wrong", "flat", "told"])
def test_pair_rig_exact_current_and_fast_suffix_equality(
    task: str,
    where: str,
    view: str,
    lag_pair: tuple[int, int],
    window: int,
) -> None:
    cfg = _cfg(window=window, archive=1, fast=5)
    n, steps = 4, 20
    env = PairRig(cfg, n=n, steps=steps, seed=M4_EVAL_SEED_BASE + 7, task=task, where=where, view=view, lag_pair=lag_pair)
    assert env.b == 2 * n
    assert env.hist.shape == (2 * n, cfg.window + 1, 2, F_REC)
    assert env.spec.shape == (2 * n, 2, F_SPEC)
    assert env.prior.shape == (2 * n, 1, 1, F_PRIOR)
    assert (env.archive is not None) == (where == "archive")
    assert hasattr(env, "last_max_viol") and hasattr(env, "last_any_viol") and hasattr(env, "last_econ_cost")

    assert torch.equal(env.snap, pairs(env.snap))
    assert torch.equal(env.hist[:, -cfg.fast - 1 :], pairs(env.hist[:, -cfg.fast - 1 :]))

    with pytest.raises(ValueError):
        env.fork(2)
    for _ in range(steps):
        cost, metrics = env.step(torch.full((2 * n, 1), 0.25))
        assert cost.shape == (2 * n,) and metrics.shape == (2 * n, 6)
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()
        assert torch.isfinite(env.last_max_viol).all() and torch.isfinite(env.last_econ_cost).all()


# ---------------------------------------------------------------------------
# 7. Expanded Eval & Dev Suites, BumplessPI, hold_policy & tune_pi_expanded
# ---------------------------------------------------------------------------
def test_all_eval_and_dev_cases_with_hold_and_bumpless_pi() -> None:
    cfg = _cfg(window=64, archive=1, fast=5)
    required_names = {
        # Original 29 cases (100% preserved)
        "single", "quiet", "boundary_quiet", "slow", "long_deadtime", "inverse", "inventory",
        "single_blind", "pair_sign_recent", "pair_sign_archive", "pair_delay_recent", "pair_delay_archive",
        "pair_delay20_recent", "pair_delay20_archive",
        "thermal_tree_5z_stress", "header_tree_5z_stress", "transfer_direct", "transfer_inner",
        "mix_8x5", "big_12x5", "mimo_24x10", "mimo_48x20", "thermal_tree_7z_stress", "header_tree_7z_stress",
        "cascade", "outage", "zoh_quant", "stiction", "coupled_confounded",
        # New M.4.2 expanded cases
        "hx_tree_5z_stress", "utility_tree_5z_stress", "quality_tree_5z_stress",
        "hx_tree_7z_stress", "utility_tree_7z_stress", "quality_tree_7z_stress",
        "multi_rate", "long_deadtime_64", "delayed_lab", "econ_dispatch", "wrong_archive",
        "pair_delay48_recent", "pair_delay48_archive",
    }
    eval_names = {c.name for c in EVAL_CASES}
    dev_names = {c.name for c in DEV_CASES}
    assert required_names.issubset(eval_names)
    assert required_names.issubset(dev_names)

    for case in EVAL_CASES:
        b = 2
        steps = 8
        env_h = make_eval_env(cfg, case, b=b, steps=steps, seed=case.seed, device="cpu")
        assert env_h.c == case.c and env_h.m == case.m, f"Dim mismatch on {case.name}"
        res_h = rollout_baseline(env_h, hold_policy, steps=steps)
        assert all(torch.isfinite(v).all() for v in res_h.values()), f"hold non-finite on {case.name}"
        for k in ("max_viol", "max_viol_dur", "recovery_steps", "econ_cost"):
            assert k in res_h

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
    env_pi = make_eval_env(cfg, "single", b=4, steps=16, seed=M4_EVAL_SEED_BASE + 3)
    env_h = make_eval_env(cfg, "single", b=4, steps=16, seed=M4_EVAL_SEED_BASE + 3)
    j_pi = float(rollout_baseline(env_pi, BumplessPI(kp_s, ki_s))["J"].mean())
    j_h = float(rollout_baseline(env_h, hold_policy)["J"].mean())
    assert j_pi < j_h


def test_tune_pi_expanded_161_grid_and_travel_matching() -> None:
    assert len(PI_GRID_161) == 161
    assert len(set(PI_GRID_161)) == 161
    assert (0.0, 0.0, 0.0) in PI_GRID_161
    assert any(kp == 0.0 and ki > 0.0 and kick == 0.0 for kp, ki, kick in PI_GRID_161)
    assert any(kp > 0.0 and ki > 0.0 and kick == 1.0 for kp, ki, kick in PI_GRID_161)

    cfg = _cfg(window=32, archive=1, fast=5)
    # Full 161-setting search on lightweight SISO case (fast on CPU: ~0.3s).
    stats_unc = tune_pi_expanded(
        cfg,
        "single",
        steps=12,
        dev_seed=M4_DEV_SEED_BASE + 11,
        b=4,
        return_stats=True,
    )
    assert isinstance(stats_unc, dict)
    assert stats_unc["n_candidates"] == 161
    assert stats_unc["kick"] in (0.0, 1.0)
    assert not stats_unc["travel_matched"]
    assert stats_unc["travel"] > 0.0

    # Travel-matched selection caps valve travel strictly within budget * travel_tol.
    cap = 0.5 * float(stats_unc["travel"])
    stats_mat = tune_pi_expanded(
        cfg,
        "single",
        steps=12,
        dev_seed=M4_DEV_SEED_BASE + 11,
        b=4,
        max_travel=cap,
        travel_tol=1.05,
        return_stats=True,
    )
    assert isinstance(stats_mat, dict)
    assert stats_mat["travel_matched"] is True
    assert stats_mat["travel"] <= cap * 1.05 + 1e-9
    assert stats_mat["n_feasible"] >= 1

    # Also verify tuple return & 2-tuple custom grid compatibility.
    kp2, ki2, kick2 = tune_pi_expanded(
        cfg,
        "quiet",
        steps=8,
        dev_seed=M4_DEV_SEED_BASE + 12,
        b=2,
        grid=((0.0, 0.0), (0.4, 0.1)),
    )
    assert (kp2, ki2, kick2) == (0.0, 0.0, 1.0)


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
