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
    profile_catalog_spec,
    sample_ticket,
)
from aio.m4.hflash_arena import (
    FROZEN_EVAL_ALIASES,
    HFLASH_LINEAR_FAMILIES,
    HFLASH_PRETRAIN_ONLY_PLANTS,
    HFLASH_TRAIN_MECH_PLANTS,
    build_hflash_catalog_manifest,
    verify_training_catalog_coverage,
)
from hflash.bench.suites import MECH_DEV_FAMILIES, MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES
from hflash.plants.registry import get_plant, list_plants
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.eval_envs import (
    AIR_LOAD_PROFILES,
    DEV_CASES,
    EVAL_CASES,
    PI_GRID_161,
    BumplessPI,
    ColinearOutageRig,
    CompressedAirHeaderPlant,
    DelayAwareHeuristic,
    DelayChoiceRig,
    DelayCommitRig,
    FeedbackOnlyDelayBaseline,
    IndependentTanks,
    OracleDelayUpper,
    PairRig,
    SamePlantRateRig,
    cum_gain_baseline,
    delay_aware_heuristic,
    feedback_only_delay_baseline,
    hold_policy,
    make_eval_env,
    oracle_delay_upper,
    pairs,
    rollout_baseline,
    summarize_physical_time_metrics,
    tune_pi,
    tune_pi_expanded,
)
from aio.m4.rl import digest, roll, shared_update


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
    eligible_registry = sorted(
        info.name for info in list_plants(split="train", heldout=False, include_contrib=False)
    )
    assert len(eligible_registry) == 34
    assert sorted(HFLASH_PRETRAIN_PLANTS) == eligible_registry
    assert sorted(HFLASH_TRAIN_MECH_PLANTS) == eligible_registry
    assert len(MECH_HELDOUT_FAMILIES) == 14 and len(MECH_INDUSTRIAL_FAMILIES) == 6
    assert len(FROZEN_EVAL_PLANTS) >= 20
    assert set(HFLASH_PRETRAIN_PLANTS).isdisjoint(FROZEN_EVAL_PLANTS)
    for pname in HFLASH_PRETRAIN_PLANTS:
        info = get_plant(pname, include_contrib=False)
        assert info.suite in ("core_suite", "modern_suite", "pretrain_suite")
        assert info.split == "train"
        assert not info.heldout

    cfg = _cfg(window=32, archive=1)
    # Restored classic core/modern training plants (qtank, multidelay_col) MUST be accepted (#552).
    for restored_ok in ("qtank", "multidelay_col"):
        env_ok = HflashPretrainArena(cfg, b=2, plant_name=restored_ok, seed=M4_TRAIN_SEED_MIN + 1, device="cpu", steps=8)
        _assert_env_contract(env_ok, cfg, 2, env_ok.c, env_ok.m, archive_k=1)

    # Reject ALL 20 frozen eval plants, their versioned/hflash aliases, and frozen suites explicitly.
    forbidden_tokens = (
        *sorted(FROZEN_EVAL_PLANTS),
        "FCCU-v1",
        "hflash/FCCU-v1",
        "fccu-v1",
        "Boiler-v1",
        "DrumBoiler-v1",
        "DCChiller-v1",
        "TEP-v1",
        "contrib_suite",
        "mech-heldout",
        "mech-industrial",
    )
    for forbidden in forbidden_tokens:
        with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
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

    for ok_hf in ("hflash:cryo_heatpump", "hflash:qtank", "hflash:multidelay_col"):
        d_hf, _ = sample_ticket(seed=99, step=1, iters=100, fixed=ok_hf)
        assert d_hf["family"] == "hflash_mech" and d_hf["plant_name"] == ok_hf.split(":", 1)[1]
    for bad_hf in ("hflash:tep", "hflash:boiler", "hflash:fccu", "hflash:FCCU-v1", "hflash:TEP-v1", "hflash:hflash/Boiler-v1"):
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


# ---------------------------------------------------------------------------
# 8. Regression tests for Issues #416, #418, #420, and #423
# ---------------------------------------------------------------------------
def test_primary_only_prior_distribution_and_build_env_support() -> None:
    """Issue #418: 4th prior tier `primary_only` (~35% in v42_full) works across all arena families."""
    assert set(PRIORS) == {"full", "primary_only", "mixed", "none"}

    n_tickets = 1500
    pri_counts = Counter(
        sample_ticket(seed=418, step=i, iters=2000, shapes_mode="mixed", mix_profile="v42_full")[0]["prior"]
        for i in range(1, n_tickets + 1)
    )
    prim_share = pri_counts["primary_only"] / n_tickets
    assert 0.28 <= prim_share <= 0.42, f"Expected ~35% primary_only in v42_full, got {prim_share:.3f}"
    for tier in PRIORS:
        assert pri_counts[tier] > 100, f"Prior tier {tier!r} under-sampled: {pri_counts}"

    cfg = _cfg(window=32, archive=0)
    # Field & PhysicalField
    for fam in ("field", "physical_field"):
        env = build_env(
            cfg,
            dict(family=fam, c=4, m=3, regime="coupled", prior="primary_only", history="quiet", seed=M4_TRAIN_SEED_MIN + 418),
            batch=4,
            steps=8,
            device="cpu",
        )
        j_ix = torch.arange(env.m)
        pm = env.mix == j_ix[None, None, :]
        assert (env.prior[..., 0] == 1.0).all()
        assert (env.prior[..., 2][pm] == 1.0).all()
        assert (env.prior[..., 1][~pm] == 0.0).all()
        assert (env.prior[..., 2][~pm] == 0.0).all()

    # All 5 compositional families via build_env
    for fam in COMPOSITIONAL_FAMILIES:
        c_dim, m_dim = compositional_dims(fam, 3)
        env = build_env(
            cfg,
            dict(family=fam, c=c_dim, m=m_dim, z=3, topology="ring", mode="mixed", prior="primary_only", stress=False, seed=M4_TRAIN_SEED_MIN + 419),
            batch=2,
            steps=8,
            device="cpu",
        )
        assert (env.prior[..., 0] == 1.0).all()
        diag_mask = torch.zeros(2, c_dim, m_dim, dtype=torch.bool)
        idx = torch.arange(min(c_dim, m_dim))
        diag_mask[:, idx, idx] = True
        assert (env.prior[..., 2][diag_mask] == 1.0).all()
        assert (env.prior[..., 1][~diag_mask] == 0.0).all()
        assert (env.prior[..., 2][~diag_mask] == 0.0).all()

    # HflashPretrainArena via build_env
    env_hf = build_env(
        cfg,
        dict(family="hflash_mech", plant_name="exothermic_cstr_direct", prior="primary_only", history="mixed", seed=M4_TRAIN_SEED_MIN + 420),
        batch=2,
        steps=8,
        device="cpu",
    )
    row_act = env_hf.prior[..., 0].amax(dim=-1, keepdim=True) > 0.5
    col_act = env_hf.prior[..., 0].amax(dim=-2, keepdim=True) > 0.5
    active = row_act & col_act
    # No active CV-MV pair is falsely encoded as confirmed-zero [0, 0, 1]!
    assert ((env_hf.prior[..., 0] == 1.0)[active]).all()


def test_field_confounded_pi_breaks_linear_shortcut() -> None:
    """Issue #420: Field `confounded_pi` breaks the exact (req, err) linear shortcut (< 80% instead of 128/128)."""
    cfg = M4Config()
    for regime in ("ordinary", "slow", "long_deadtime", "inverse", "stiction"):
        env = Field(
            cfg, b=128, c=1, m=1, seed=4917, device="cpu", regime=regime, steps=64, prior="none", history="confounded_pi"
        )
        h = env.hist
        err = h[:, 1:, 0, 3] - h[:, :-1, 0, 0]
        sign = (h[:, 2:, 1, 3] * (0.52 * err[:, 1:] - 0.30 * err[:, :-1])).sum(1).sign()
        acc = float((sign == env.gain[:, 0, 0].sign()).float().mean().item())
        assert acc < 0.80, f"Field confounded_pi ({regime}) shortcut accuracy still too high: {acc:.3f}"


@pytest.mark.parametrize("where", ["recent", "archive"])
def test_delay_choice_rig_decision_separation(where: str) -> None:
    """Issue #416: DelayChoiceRig strictly separates fast vs slow decisions (`oracle > cum_gain` & `cum_gain right == wrong`)."""
    cfg = _cfg(window=64, archive=1, fast=5)
    n_pairs, steps = 8, 48
    env_r = DelayChoiceRig(cfg, n=n_pairs, steps=steps, seed=M4_EVAL_SEED_BASE + 416, where=where, view="right")
    env_w = DelayChoiceRig(cfg, n=n_pairs, steps=steps, seed=M4_EVAL_SEED_BASE + 416, where=where, view="wrong")
    env_f = DelayChoiceRig(cfg, n=n_pairs, steps=steps, seed=M4_EVAL_SEED_BASE + 416, where=where, view="flat")
    env_o = DelayChoiceRig(cfg, n=n_pairs, steps=steps, seed=M4_EVAL_SEED_BASE + 416, where=where, view="right")

    # Exact matched current state, fast suffix, visible MV1 price, and identical cumulative gain == +1.0.
    assert torch.equal(env_r.snap, pairs(env_r.snap))
    assert torch.equal(env_r.hist[:, -cfg.fast - 1 :], pairs(env_r.hist[:, -cfg.fast - 1 :]))
    assert torch.allclose(env_r.spec[:, 1:, 5], torch.tensor([0.0, 0.20]).expand(2 * n_pairs, 2))
    h_src = env_r.hist if env_r.archive is None else env_r.archive[:, 0]
    g_cum = h_src[:, :, 0, 0].double().sum(1) / h_src[:, :, 1, 0].double().sum(1)
    assert torch.allclose(g_cum, torch.ones_like(g_cum), atol=1e-5)

    res_r = rollout_baseline(env_r, cum_gain_baseline(), steps=steps)
    res_w = rollout_baseline(env_w, cum_gain_baseline(), steps=steps)
    res_f = rollout_baseline(env_f, cum_gain_baseline(), steps=steps)
    res_o = rollout_baseline(env_o, oracle_delay_upper(), steps=steps)

    # Order-invariant cum_gain_baseline gets J_right == J_wrong (cannot exploit timing).
    assert float((res_r["J"] - res_w["J"]).abs().max().item()) == 0.0
    # Oracle delay upper bound strictly beats cum_gain and flat by a large margin!
    assert float(res_o["J"].mean().item()) < float(res_r["J"].mean().item()) * 0.40
    assert float(res_o["J"].mean().item()) < float(res_f["J"].mean().item()) * 0.40
    with pytest.raises(ValueError):
        env_r.fork(2)


def test_compressed_air_header_plant_blind_only_and_controllable() -> None:
    """Issue #420: CompressedAirHeaderPlant is strictly blind-only (never in train/dev) and supports 3 auth x 3 prior x dt."""
    # Confirm NEVER sampled in v42_full or v4_balanced and NEVER in DEV_CASES.
    dev_families = {c.family for c in DEV_CASES}
    assert "compressed_air" not in dev_families and "air_header" not in dev_families
    for profile in ("v42_full", "v4_balanced"):
        for step in range(1, 200):
            desc, _ = sample_ticket(seed=777, step=step, iters=500, mix_profile=profile)
            assert "air" not in str(desc.get("family", "")).lower()

    cfg = _cfg(window=32, archive=1, fast=5)
    for auth in ("direct", "inner_sp", "partial_outage"):
        for pri in ("full", "primary_only", "none"):
            e_h = CompressedAirHeaderPlant(cfg, b=2, steps=32, seed=M4_EVAL_SEED_BASE + 80_100, z=3, auth_mode=auth, prior=pri, dt=2.0)
            e_l = CompressedAirHeaderPlant(cfg, b=2, steps=32, seed=M4_EVAL_SEED_BASE + 80_100, z=3, auth_mode=auth, prior=pri, dt=2.0)
            assert (e_h.c, e_h.m) == (4, 5)
            with pytest.raises(ValueError):
                e_h.fork(2)
            if pri == "primary_only":
                assert (e_h.prior[..., 0] == 1.0).all()
                assert int((e_h.prior[..., 2] == 1.0).sum().item()) == 2 * e_h.c
            rh = rollout_baseline(e_h, hold_policy, steps=32)
            rl = rollout_baseline(e_l, lambda env, tick: env.legacy_action(tick), steps=32)
            assert int(rl["trip"].sum().item()) == 0
            assert float(rl["J"].mean().item()) < float(rh["J"].mean().item())
            assert float(rl["econ_cost"].mean().item()) > 0.0

    # Multi-rate dt support
    e_fast = CompressedAirHeaderPlant(cfg, b=2, steps=32, seed=M4_EVAL_SEED_BASE + 80_200, z=2, dt=1.0)
    e_slow = CompressedAirHeaderPlant(cfg, b=2, steps=16, seed=M4_EVAL_SEED_BASE + 80_200, z=2, dt=2.0)
    assert torch.equal(e_fast.v_hdr, e_slow.v_hdr)
    assert torch.equal(e_fast.episode_phys_s, e_slow.episode_phys_s)


def test_colinear_outage_rig_and_same_plant_rate_rig() -> None:
    """Issues #420 & #423: ColinearOutageRig views and SamePlantRateRig physical-time invariance."""
    cfg = _cfg(window=64, archive=1, fast=5)
    e_ind = ColinearOutageRig(cfg, n=4, steps=24, seed=M4_EVAL_SEED_BASE + 85_000, view="indistinguishable")
    e_prb = ColinearOutageRig(cfg, n=4, steps=24, seed=M4_EVAL_SEED_BASE + 85_000, view="independent_probe")
    e_wrg = ColinearOutageRig(cfg, n=4, steps=24, seed=M4_EVAL_SEED_BASE + 85_000, view="wrong")
    assert torch.equal(e_ind.hist, pairs(e_ind.hist))
    assert (e_ind.mob[:, 1] == 0.0).all() and (e_ind.snap[:, 2, 8] == 0.0).all()
    assert torch.equal(e_prb.snap, pairs(e_prb.snap))
    assert torch.equal(e_prb.hist[:, -cfg.fast - 1 :], pairs(e_prb.hist[:, -cfg.fast - 1 :]))
    assert not torch.equal(e_prb.hist, pairs(e_prb.hist))
    assert torch.equal(e_wrg.hist[:, :-1], pairs(e_prb.hist[:, :-1]))
    with pytest.raises(ValueError):
        e_ind.fork(2)

    # SamePlantRateRig quiet & shared_trace (steps_1x=48 so 1/4, 1/3, 1/2, 3/4 events align on 1x & 2x grids)
    cfg_sm = _cfg(window=32, archive=0, fast=5)
    for pmode in ("quiet", "shared_trace"):
        rig = SamePlantRateRig(cfg_sm, b=2, c=2, m=2, seed=M4_EVAL_SEED_BASE + 90_100, regime="econ_dispatch", steps_1x=48, prefix_mode=pmode)
        e1, e2 = rig.build_pair()
        assert torch.equal(e1.gain, e2.gain)
        assert torch.equal(e1.episode_phys_s, e2.episode_phys_s)
        assert torch.allclose(e1.phys, e2.phys, atol=1e-6)
        sc1, ex1, sc2, ex2 = [], [], [], []
        for _ in range(e1.steps):
            j, m = e1.step(torch.zeros_like(e1.q))
            sc1.append(torch.cat([j[:, None], m], 1))
            ex1.append(torch.stack([e1.last_max_viol, e1.last_any_viol.float(), e1.last_econ_cost], 1))
        for _ in range(e2.steps):
            j, m = e2.step(torch.zeros_like(e2.q))
            sc2.append(torch.cat([j[:, None], m], 1))
            ex2.append(torch.stack([e2.last_max_viol, e2.last_any_viol.float(), e2.last_econ_cost], 1))
        s1 = summarize_physical_time_metrics(torch.stack(sc1, 1), torch.stack(ex1, 1), e1)
        s2 = summarize_physical_time_metrics(torch.stack(sc2, 1), torch.stack(ex2, 1), e2)
        if pmode == "quiet":
            for k in ("J_total", "J_per_phys_s", "J_per_nom_tick", "econ_total", "econ_per_phys_s"):
                assert torch.allclose(s1[k], s2[k], rtol=1e-5, atol=1e-5), f"Mismatch on {k}"


def test_issue_427_compressed_air_causal_authority_gate_and_bound() -> None:
    """Issue #427 regression: causal authority gate on re-grant, honest load profiles, and supply-demand bound."""
    cfg = _cfg(window=32, archive=1, fast=5)
    assert AIR_LOAD_PROFILES == ("nominal", "high_freq_oscillation", "high_load_surge")

    # 1. Exact #427 causal authority gate check on partial_outage (32 units, 48 ticks, seed=7654).
    e = CompressedAirHeaderPlant(
        cfg, 32, steps=48, z=3, seed=7654, auth_mode="partial_outage", prior="primary_only", dt=2.0, device="cpu"
    )
    e.legacy_reset()
    transitions: dict[int, tuple[int, int, int, int, float]] = {}
    tick40_moved = 0
    for k in range(48):
        given = e.snap[:, e.c + 1, 8].clone()
        q_before = e.q[:, 1].clone()
        was_live = ~e.dead.clone()
        a = e.legacy_action(k)
        if k in (12, 39):
            # Explicitly inject a non-zero trim command at revocation (12) and re-grant (39)
            a[:, 1] = torch.where(q_before <= 0.0, 1.0, -1.0)
        elif k == 40:
            a[:, 1] = torch.where(q_before <= 0.0, 1.0, -1.0)
        e.step(a)
        used = e.snap[:, e.c + 1, 3]
        dq = (e.q[:, 1] - q_before).abs()
        if not torch.equal(given, e.mob[:, 1]):
            transitions[k] = (
                int(given.sum().item()),
                int(e.mob[:, 1].sum().item()),
                int((used != 0.0).sum().item()),
                int(((dq > 1e-6) & was_live).sum().item()),
                float(dq.max().item()),
            )
        if k == 40:
            assert int(given.sum().item()) == 32
            tick40_moved = int(((dq > 1e-6) & was_live).sum().item())

    # Tick 12 (revocation 1->0): rejected cleanly.
    assert transitions[12] == (32, 0, 0, 0, 0.0)
    # Tick 39 (re-grant 0->1): unauthorized command sent while public authority==0 MUST NOT execute!
    assert transitions[39] == (0, 32, 0, 0, 0.0)
    # Tick 40: snap after tick 39 announced authority==1 -> command takes effect cleanly now!
    assert tick40_moved == 32

    # 2. Honest load profile names & bit-exact backward-compatible legacy aliases.
    for canon, alias in (
        ("nominal", "feasible"),
        ("high_freq_oscillation", "inner_fast_only"),
        ("high_load_surge", "physically_infeasible"),
    ):
        e_c = CompressedAirHeaderPlant(
            cfg, 16, steps=24, seed=7654, z=3, auth_mode="direct", prior="primary_only", dt=2.0, load_profile=canon
        )
        e_a = CompressedAirHeaderPlant(
            cfg, 16, steps=24, seed=7654, z=3, auth_mode="direct", prior="primary_only", dt=2.0, feasibility=alias
        )
        assert e_c.load_profile == e_a.load_profile == canon
        assert torch.equal(e_c.d_surge, e_a.d_surge) and torch.equal(e_c.hist, e_a.hist)
        bnd = e_c.analyze_hard_limit_bound(24)
        # None of the 3 standard profiles exceed max supply + usable inventory -> NEVER proven_infeasible!
        assert int(bnd["proven_infeasible"].sum().item()) == 0
        # Legacy direct control witnesses hard-limit satisfaction on nominal & high_freq_oscillation.
        e_c.legacy_reset()
        viol = []
        for k in range(24):
            e_c.step(e_c.legacy_action(k))
            viol.append(e_c.last_max_viol.clone())
        ok = (torch.stack(viol).amax(0) <= 1e-6) & (~e_c.dead) & (~e_c.hard_viol_trip)
        if canon in ("nominal", "high_freq_oscillation"):
            assert int(ok.sum().item()) == 16

    # 3. Genuinely supply-exceeding demand surge IS proven_infeasible (and even full throttle violates hard limits!).
    e_inf = CompressedAirHeaderPlant(
        cfg, 4, steps=48, seed=7654, z=3, auth_mode="direct", prior="primary_only", dt=2.0, load_profile="high_load_surge"
    )
    e_inf.d_surge = e_inf.d_base * 3.0
    bnd_inf = e_inf.analyze_hard_limit_bound(48)
    assert bool(bnd_inf["proven_infeasible"].all())
    assert float(bnd_inf["supply_margin"].max().item()) < 0.0
    viols_ft = []
    for _ in range(48):
        e_inf.step(torch.ones_like(e_inf.q))
        viols_ft.append(e_inf.last_max_viol.clone())
    assert (torch.stack(viols_ft).amax(0) > 1e-6).all()


@pytest.mark.parametrize("where", ["recent", "archive"])
def test_issue_426_feedback_only_delay_baseline_and_delay_commit_rig(where: str) -> None:
    """Issue #426 regression: pre-feedback vs pre-deadline separation, FeedbackOnlyDelayBaseline, and DelayCommitRig."""
    assert OracleDelayUpper is DelayAwareHeuristic
    assert DelayAwareHeuristic.ROLE == "delay_aware_heuristic_not_convex_upper_bound"
    assert FeedbackOnlyDelayBaseline.ROLE == "zero_history_post_takeover_feedback_diagnostic"

    cfg = _cfg(window=64, archive=1, fast=5)
    n_pairs, steps = 16, 48

    def _run(rig_cls: type[DelayChoiceRig], view: str, pol: object) -> tuple[torch.Tensor, float, float]:
        env = rig_cls(cfg, n=n_pairs, steps=steps, seed=7654, where=where, view=view)
        u1s = []
        js = torch.zeros(2 * n_pairs, dtype=torch.float64)
        for k in range(steps):
            a = pol(env, k)  # type: ignore[operator]
            c_t, _ = env.step(a)
            js += c_t.double()
            u1s.append(env.snap[:, 2, 0].abs().clone())
        u1_stack = torch.stack(u1s)
        m_fb = u1_stack[: env.t_first_disc].mean(0)
        m_dl = u1_stack[: env.deadline].mean(0)
        sep_fb = float((m_fb[1::2] > m_fb[::2] + 1e-6).float().mean().item())
        sep_dl = float((m_dl[1::2] > m_dl[::2] + 1e-6).float().mean().item())
        return js / steps, sep_fb, sep_dl

    # 1. DelayChoiceRig (lag=(1, 14), deadline=10, t_first_disc=2):
    # FeedbackOnlyDelayBaseline gets 0.0 pre-feedback separation, 1.0 pre-deadline alloc,
    # 0.0 history sensitivity, AND beats DelayAwareHeuristic!
    j_fb_r, fb_sep, fb_dl = _run(DelayChoiceRig, "right", feedback_only_delay_baseline())
    j_fb_w, _, _ = _run(DelayChoiceRig, "wrong", feedback_only_delay_baseline())
    j_fb_f, _, _ = _run(DelayChoiceRig, "flat", feedback_only_delay_baseline())
    j_da_dc, da_sep, da_dl = _run(DelayChoiceRig, "right", delay_aware_heuristic())
    assert fb_sep == 0.0 and fb_dl == 1.0
    assert float((j_fb_r - j_fb_w).abs().max().item()) == 0.0
    assert float((j_fb_r - j_fb_f).abs().max().item()) == 0.0
    assert da_sep == 1.0 and da_dl == 1.0
    assert float(j_fb_r.mean().item()) < float(j_da_dc.mean().item())

    # 2. DelayCommitRig (lag=(6, 18), deadline=8, t_first_disc=7):
    # Matched static gain +1.0, bit-exact identical first 6 post-takeover PV readings before t=7!
    e_chk = DelayCommitRig(cfg, n=n_pairs, steps=steps, seed=7654, where=where, view="right")
    assert e_chk.lag_pair == (6, 18) and e_chk.deadline == 8 and e_chk.t_first_disc == 7
    assert torch.equal(e_chk.snap, pairs(e_chk.snap))
    assert torch.equal(e_chk.hist[:, -cfg.fast - 1 :], pairs(e_chk.hist[:, -cfg.fast - 1 :]))
    h_src = e_chk.hist if e_chk.archive is None else e_chk.archive[:, 0]
    g_cum = h_src[:, :, 0, 0].double().sum(1) / h_src[:, :, 1, 0].double().sum(1)
    assert torch.allclose(g_cum, torch.ones_like(g_cum), atol=1e-5)
    with pytest.raises(ValueError):
        e_chk.fork(2)
    for k in range(6):
        e_chk.step(torch.ones_like(e_chk.q))
        assert torch.equal(e_chk.y, pairs(e_chk.y)), f"PV diverged before t=7 at k={k}"
    e_chk.step(torch.ones_like(e_chk.q))  # k=6 -> time=7 -> PV first diverges!
    assert not torch.equal(e_chk.y, pairs(e_chk.y))

    # History-aware DelayAwareHeuristic dramatically beats zero-history FeedbackOnlyDelayBaseline on DelayCommitRig!
    jc_fb_r, c_fb_sep, _ = _run(DelayCommitRig, "right", feedback_only_delay_baseline())
    jc_fb_w, _, _ = _run(DelayCommitRig, "wrong", feedback_only_delay_baseline())
    jc_fb_f, _, _ = _run(DelayCommitRig, "flat", feedback_only_delay_baseline())
    jc_da, c_da_sep, c_da_dl = _run(DelayCommitRig, "right", delay_aware_heuristic())
    jc_cg, _, _ = _run(DelayCommitRig, "right", cum_gain_baseline())
    assert c_fb_sep == 0.0
    assert float((jc_fb_r - jc_fb_w).abs().max().item()) == 0.0
    assert float((jc_fb_r - jc_fb_f).abs().max().item()) == 0.0
    assert c_da_sep == 1.0 and c_da_dl == 1.0
    assert float(jc_da.mean().item()) < float(jc_fb_r.mean().item()) * 0.70
    assert float(jc_da.mean().item()) < float(jc_cg.mean().item()) * 0.20


def test_issue_552_catalog_manifest_and_four_fault_injections() -> None:
    """Issue #552: verify single-source Hflash catalog guard catches all 4 regression fault modes."""
    spec = profile_catalog_spec("v45_control")
    manifest = build_hflash_catalog_manifest(
        mix_profile=spec["mix_profile"],
        profile_version=spec["profile_version"],
        excluded_mech=spec["excluded_mech"],
        excluded_linear=spec["excluded_linear"],
        exclusion_reason=spec["exclusion_reason"],
    )
    assert len(manifest["active_mech"]) == 34
    assert len(manifest["active_linear_families"]) == 14
    assert len(manifest["frozen_eval_heldout_14"]) == 14
    assert len(manifest["frozen_eval_industrial_6"]) == 6
    assert "FCCU-v1" in FROZEN_EVAL_ALIASES

    # Healthy production sampler MUST pass over 2,000 steps covering all 34 mech plants & 14 linear families.
    rep = verify_training_catalog_coverage(
        manifest,
        candidate_mech=HFLASH_TRAIN_MECH_PLANTS,
        candidate_linear=HFLASH_LINEAR_FAMILIES,
        ticket_fn=lambda step: sample_ticket(42, step, 2000, shapes_mode="mixed", mix_profile="v45_control")[0],
        probe_steps=2000,
    )
    assert rep["ok"] is True
    assert rep["n_expected_mech"] == 34 and rep["n_expected_linear"] == 14
    assert all(cnt > 0 for cnt in rep["observed_mech_counts"].values())

    # Fault injection 1: deliberately drop 1 training plant (33/34).
    dropped_one = list(HFLASH_TRAIN_MECH_PLANTS)[:-1]
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_training_catalog_coverage(manifest, candidate_mech=dropped_one)

    # Fault injection 2: keep count == 34 by swapping 1 plant for an unauthorized/unknown plant.
    swapped_same_count = list(HFLASH_TRAIN_MECH_PLANTS)[:-1] + ["nonexistent_fake_plant"]
    assert len(swapped_same_count) == 34
    with pytest.raises(ValueError, match="Unauthorized or unknown"):
        verify_training_catalog_coverage(manifest, candidate_mech=swapped_same_count)

    # Fault injection 3: zero out 1 plant's sampling probability in production ticket_fn.
    def _zero_prob_ticket(step: int) -> dict[str, object]:
        d = dict(sample_ticket(42, step, 2000, shapes_mode="mixed", mix_profile="v45_control")[0])
        if d.get("family") == "hflash_mech" and d.get("plant_name") == "qtank":
            d["plant_name"] = "vdv"
        return d

    with pytest.raises(ValueError, match="zero-probability|unreachable"):
        verify_training_catalog_coverage(
            manifest,
            candidate_mech=HFLASH_TRAIN_MECH_PLANTS,
            ticket_fn=_zero_prob_ticket,
            probe_steps=2000,
        )

    # Fault injection 4a: inject frozen eval plant OR alias into candidate_mech.
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        verify_training_catalog_coverage(
            manifest,
            candidate_mech=list(HFLASH_TRAIN_MECH_PLANTS)[:-1] + ["fccu"],
        )
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        verify_training_catalog_coverage(
            manifest,
            candidate_mech=list(HFLASH_TRAIN_MECH_PLANTS)[:-1] + ["hflash/FCCU-v1"],
        )

    # Fault injection 4b: inject frozen eval alias or eval seed into ticket_fn.
    def _leaky_alias_ticket(step: int) -> dict[str, object]:
        d = dict(sample_ticket(42, step, 2000, shapes_mode="mixed", mix_profile="v45_control")[0])
        if step == 17:
            d["family"] = "hflash_mech"
            d["plant_name"] = "FCCU-v1"
        return d

    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        verify_training_catalog_coverage(
            manifest,
            candidate_mech=HFLASH_TRAIN_MECH_PLANTS,
            ticket_fn=_leaky_alias_ticket,
            probe_steps=50,
        )

    def _leaky_seed_ticket(step: int) -> dict[str, object]:
        d = dict(sample_ticket(42, step, 2000, shapes_mode="mixed", mix_profile="v45_control")[0])
        if step == 11:
            d["seed"] = M4_EVAL_SEED_BASE + 5
        return d

    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        verify_training_catalog_coverage(
            manifest,
            candidate_mech=HFLASH_TRAIN_MECH_PLANTS,
            ticket_fn=_leaky_seed_ticket,
            probe_steps=50,
        )


def test_issue_552_paired_attribution_profiles_and_no_econ_drift() -> None:
    """Issue #552: 2x2 paired attribution profiles have exact pairing, explicit exclusions, and zero econ drift."""
    n_steps = 4000
    rows = {
        prof: [sample_ticket(42, i, n_steps, shapes_mode="mixed", mix_profile=prof)[0] for i in range(1, n_steps + 1)]
        for prof in ("v45_control_base16", "v45_control_34only", "v45_control_high16", "v45_control")
    }

    # Exact 1-to-1 pairing on non-mech tickets for (base16 vs 34only) and (high16 vs full34).
    for p16, p34 in (("v45_control_base16", "v45_control_34only"), ("v45_control_high16", "v45_control")):
        for r16, r34 in zip(rows[p16], rows[p34]):
            assert r16["family"] == r34["family"]
            assert r16.get("regime") != "econ_dispatch" and r34.get("regime") != "econ_dispatch"
            assert not r16.get("econ_pricing") and not r34.get("econ_pricing")
            if r16["family"] != "hflash_mech":
                assert r16 == r34
        u16 = {r["plant_name"] for r in rows[p16] if r["family"] == "hflash_mech"}
        u34 = {r["plant_name"] for r in rows[p34] if r["family"] == "hflash_mech"}
        assert u16 == set(HFLASH_PRETRAIN_ONLY_PLANTS) and len(u16) == 16
        assert u34 == set(HFLASH_TRAIN_MECH_PLANTS) and len(u34) == 34

    # Verify legacy-share profiles do NOT suffer #552 econ_dispatch -> hflash_linear drift (~15.6%, not ~17.5%).
    c_base = Counter(r["family"] for r in rows["v45_control_base16"])
    assert 0.140 <= c_base["hflash_linear"] / n_steps <= 0.172
    assert 0.055 <= c_base["hflash_mech"] / n_steps <= 0.088

    # Verify high-share flagship v45_control puts ~74% in Hflash native (38% linear + 36% mech).
    c_full = Counter(r["family"] for r in rows["v45_control"])
    assert 0.355 <= c_full["hflash_linear"] / n_steps <= 0.405
    assert 0.335 <= c_full["hflash_mech"] / n_steps <= 0.385

    # Explicit exclusion metadata required on 16-plant cells; zero exclusions on 34-plant profiles.
    for p16 in ("v45_control_base16", "v45_control_high16"):
        sp = profile_catalog_spec(p16)
        assert set(sp["excluded_mech"]) == set(MECH_DEV_FAMILIES)
        assert sp["exclusion_reason"].strip()
    for p34 in ("v45_control_34only", "v45_control"):
        sp = profile_catalog_spec(p34)
        assert len(sp["excluded_mech"]) == 0


def test_issue_552_coverage_ledger_resume_and_bytesio_prefetch(tmp_path) -> None:
    """Issue #552: trainer writes recipe manifest, resume_state digest, and realized coverage_ledger.json."""
    import json
    from aio.m4.train import parse_args, train

    out_dir = tmp_path / "run_552"
    base_argv = [
        "--out",
        str(out_dir),
        "--size",
        "tiny",
        "--window",
        "16",
        "--patch",
        "8",
        "--refresh",
        "8",
        "--fast",
        "5",
        "--archive",
        "0",
        "--steps",
        "8",
        "--groups",
        "2",
        "--batch",
        "4",
        "--micro",
        "8",
        "--iters",
        "6",
        "--save",
        "3",
        "--log",
        "3",
        "--eval-every",
        "0",
        "--mix-profile",
        "v45_control",
        "--shapes",
        "micro",
        "--device",
        "cpu",
        "--seed",
        "101",
        "--env-workers",
        "1",
        "--env-prefetch",
        "2",
    ]
    train(parse_args(base_argv + ["--stop-after", "3"]))
    recipe = json.loads((out_dir / "recipe.json").read_text(encoding="utf-8"))
    assert len(recipe["catalog_manifest_sha256"]) == 64
    assert recipe["mix_profile_version"] == "v45_control/v2-hflash74-mech34"
    assert recipe["plan_audit"]["planned_mech_expected"] == 34

    ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert ck["resume_state"]["catalog_manifest_sha256"] == recipe["catalog_manifest_sha256"]
    assert ck["resume_state"]["mix_profile_version"] == recipe["mix_profile_version"]

    # Resume through step 6 and verify cumulative realized-identity reconciliation ledger.
    train(parse_args(base_argv + ["--resume"]))
    ledger = json.loads((out_dir / "coverage_ledger.json").read_text(encoding="utf-8"))
    assert ledger["schema"] == "m4-coverage-ledger/v1"
    assert ledger["step"] == 6
    assert ledger["catalog_manifest_sha256"] == recipe["catalog_manifest_sha256"]
    totals = ledger["totals_by_identity"]
    assert len(totals) > 0
    assert sum(v["units_total"] for v in totals.values()) == 6 * 4
    assert all(v["build_failed"] == 0.0 for v in totals.values())
    assert sum(v["updated_steps"] for v in totals.values()) > 0.0
    assert sum(v["effective_grad_weight_l1"] for v in totals.values()) > 0.0
    # Any linear entries MUST be keyed by actual HFLASH_LINEAR_FAMILIES (never generic "hflash_linear").
    for k in totals:
        if k.startswith("linear:"):
            assert k.split(":", 1)[1] in HFLASH_LINEAR_FAMILIES
