"""Comprehensive tests for Hflash compositional industrial networks and PhysicalField."""
from __future__ import annotations

import ast
import pathlib
import re
from dataclasses import dataclass

import pytest
import torch

from hflash.plants.compositional import (
    ALL_NET_TOPOLOGIES,
    COMPOSITIONAL_CLASSES,
    COMPOSITIONAL_FAMILIES,
    F_PRIOR,
    F_REC,
    F_SPEC,
    NET_MODES,
    OOD_NET_TOPOLOGIES,
    TRAIN_NET_TOPOLOGIES,
    TRAIN_NET_Z,
    HeaderBufferNetwork,
    HeatExchangerRecycleNet,
    ParallelUtilityNetwork,
    QualityInventoryNet,
    ThermalNetwork,
)
from hflash.plants.physical_field import (
    PHYSICAL_REGIMES,
    PRIORS,
    PhysicalField,
)


@dataclass(frozen=True)
class _Cfg:
    window: int = 32
    archive: int = 1


def _public_coordinated_pi(env, prev_err: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure public-observation PI controller using ONLY `snap`, `spec`, and `prior`.

    Zero access to private plant states, gains, topologies, or simulator internals.
    """
    c, m = env.c, env.m
    y = env.snap[:, :c, 0]
    age = env.snap[:, :c, 2]
    tgt = env.snap[:, :c, 3]
    err = tgt - y
    zmask = env.spec[:, :c, 4]
    tol = env.spec[:, :c, 2]
    # Apply deadzone on zone-controlled CVs and standard anti-windup detuning on stale lab channels.
    eff_err = torch.where(
        zmask > 0.5,
        err.sign() * (err.abs() - tol).relu(),
        err,
    )
    weight = env.spec[:, :c, 3]
    fresh_scale = 1.0 / (1.0 + 0.25 * age / env.dt[:, None].clamp_min(1.0))
    weighted_err = eff_err * weight * fresh_scale
    if prev_err is None:
        d_err = torch.zeros_like(weighted_err)
    else:
        d_err = weighted_err - prev_err

    # Use ONLY disclosed qualitative sign matrix from public prior (B, C, M, 3).
    signed_dir = env.prior[..., 1] * env.prior[..., 2]  # (B, C, M)
    denom = signed_dir.abs().sum(dim=1, keepdim=True).clamp_min(1.0)
    proj = (signed_dir / denom).transpose(1, 2)  # (B, M, C)
    sig = torch.bmm(proj, weighted_err.unsqueeze(-1)).squeeze(-1)
    d_sig = torch.bmm(proj, d_err.unsqueeze(-1)).squeeze(-1)

    # For shared header/trim MV with no disclosed prior links, gently raise supply when
    # average primary CV error indicates cooling/supply shortage or push based on saturation.
    has_prior = signed_dir.abs().sum(dim=1) > 0.5  # (B, M)
    sat = env.snap[:, c:, 6]  # directional saturation readback
    hdr_boost = sat.clamp_min(0.0).mean(dim=1, keepdim=True) + 0.35 * (weighted_err.abs().mean(dim=1, keepdim=True))
    act_local = (0.28 * sig + 0.35 * d_sig).clamp(-1.0, 1.0)
    act = torch.where(has_prior, act_local, hdr_boost.expand_as(act_local).clamp(-1.0, 1.0))
    return act, weighted_err


# ===========================================================================
# 1. Compositional multi-unit networks: shapes, topologies, modes, archive_k
# ===========================================================================
@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
@pytest.mark.parametrize("topology", ALL_NET_TOPOLOGIES)
def test_compositional_families_topologies_and_shapes(family: str, topology: str) -> None:
    cfg = _Cfg(window=24, archive=1)
    cls = COMPOSITIONAL_CLASSES[family]
    z = 2 if topology != "tree" else 5
    b = 3
    steps = 20
    env = cls(cfg, b=b, z=z, seed=101, device="cpu", steps=steps, topology=topology, mode="mixed", stress=False)

    expected_c = (z + 2) if family == "parallel_utility" else (2 * z)
    expected_m = (3 * z + 1) if family == "thermal" else (2 * z + 1)
    assert env.c == expected_c
    assert env.m == expected_m
    assert env.hist.shape == (b, cfg.window + 1, env.c + env.m, F_REC)
    assert env.archive is not None and env.archive.shape == (b, 1, cfg.window + 1, env.c + env.m, F_REC)
    assert env.spec.shape == (b, env.c + env.m, F_SPEC)
    assert env.prior.shape == (b, env.c, env.m, F_PRIOR)
    assert torch.isfinite(env.hist).all()
    assert torch.isfinite(env.archive).all()
    assert torch.isfinite(env.spec).all()
    assert torch.isfinite(env.prior).all()

    act = torch.zeros(b, env.m)
    for _ in range(steps):
        cost, metrics = env.step(act)
        assert cost.shape == (b,)
        assert metrics.shape == (b, 6)
        assert env.last_max_viol.shape == (b,)
        assert env.last_any_viol.shape == (b,) and env.last_any_viol.dtype == torch.bool
        assert env.last_econ_cost.shape == (b,)
        assert torch.isfinite(cost).all()
        assert torch.isfinite(metrics).all()
        assert torch.isfinite(env.last_max_viol).all()
        assert torch.isfinite(env.last_econ_cost).all()
        assert (env.last_max_viol >= 0.0).all()
        assert torch.isfinite(env.snap).all()


@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
@pytest.mark.parametrize("mode", NET_MODES)
@pytest.mark.parametrize("z", (2, 5))
def test_compositional_modes_scale_and_stress(family: str, mode: str, z: int) -> None:
    cfg = _Cfg(window=20, archive=1)
    cls = COMPOSITIONAL_CLASSES[family]
    env = cls(cfg, b=2, z=z, seed=202, device="cpu", steps=16, topology="ring", mode=mode, prior="mixed", stress=True)
    for t in range(16):
        act = torch.full((2, env.m), 0.15 if (t % 2 == 0) else -0.10)
        cost, metrics = env.step(act)
        assert torch.isfinite(cost).all()
        assert torch.isfinite(metrics).all()


@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
@pytest.mark.parametrize("archive_k", (0, 1, 2, 4))
def test_compositional_archive_k_segments(family: str, archive_k: int) -> None:
    cfg = _Cfg(window=24, archive=1)
    cls = COMPOSITIONAL_CLASSES[family]
    env = cls(cfg, b=4, z=3, seed=303, device="cpu", steps=12, topology="star", archive_k=archive_k)
    assert env.hist.shape == (4, cfg.window + 1, env.c + env.m, F_REC)
    if archive_k == 0:
        assert env.archive is None
    else:
        assert env.archive is not None
        assert env.archive.shape == (4, archive_k, cfg.window + 1, env.c + env.m, F_REC)
        assert torch.isfinite(env.archive).all()
        if archive_k == 4:
            # Segment 2 (saturation excursion) and segment 0 (excitation) should have
            # strictly higher MV movement / excursion than segment 3 (calm baseline).
            mv_req = env.archive[:, :, 1:, env.c :, 3].abs().mean(dim=(0, 2, 3))
            assert mv_req[0] > mv_req[3]
            assert mv_req[2] > mv_req[3]


# ===========================================================================
# 2. Conservation invariants & family-specific physics guarantees
# ===========================================================================
@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
def test_compositional_conservation_and_physics_invariants(family: str) -> None:
    cfg = _Cfg(window=20, archive=1)
    cls = COMPOSITIONAL_CLASSES[family]
    env = cls(cfg, b=4, z=4, seed=404, device="cpu", steps=40, topology="tree", mode="direct", stress=True)

    # Check every graph Laplacian is symmetric and column-sum zero (1^T L = 0).
    lap_names = [k for k in vars(env) if k == "L" or k.startswith("L_")]
    assert lap_names, f"{family} missing conserving Laplacian"
    for name in lap_names:
        mat = getattr(env, name)
        assert mat.shape == (4, 4, 4)
        assert torch.allclose(mat, mat.transpose(-1, -2), atol=1e-6), f"{family}.{name} not symmetric"
        assert mat.sum(dim=-2).abs().max().item() < 1e-5, f"{family}.{name} violates 1^T L = 0"

    if family == "header":
        for _ in range(30):
            env.step(torch.randn(4, env.m).clamp(-1.0, 1.0))
            assert (env.h > 0.0).all()
            assert (env.limit <= 1.0 + 1e-6).all() and (env.limit > 0.0).all()

    if family == "hx_recycle":
        foul_start = env.foul.mean().item()
        for _ in range(30):
            env.step(torch.zeros(4, env.m))
        assert env.foul.mean().item() > foul_start, "Tube fouling should drift upward during operation"
        assert (env.limit <= 1.0 + 1e-6).all()

        # Verify genuine mild inverse response on u_byp -> T_c on a clean unit step.
        hx_clean = HeatExchangerRecycleNet(
            _Cfg(window=16, archive=0), b=2, z=2, seed=405, device="cpu", steps=40, topology="islands", mode="direct"
        )
        hx_clean.t_h.zero_()
        hx_clean.t_c.zero_()
        hx_clean.t_loop.zero_()
        hx_clean.w_byp.zero_()
        hx_clean.s_byp.zero_()
        hx_clean.q.zero_()
        hx_clean.a.zero_()
        hx_clean.hot_load.zero_()
        hx_clean.foul.zero_()
        hx_clean.foul_target.zero_()
        hx_clean.rate.fill_(1.0)
        act_step = torch.zeros(2, hx_clean.m)
        act_step[:, 2:4] = 1.0
        hx_clean._flow(act_step)
        tc_early = hx_clean.t_c.mean().item()
        for _ in range(25):
            hx_clean._flow(torch.zeros(2, hx_clean.m))
        tc_late = hx_clean.t_c.mean().item()
        assert tc_early < 0.0 < tc_late, f"Expected mild inverse response (early={tc_early}, late={tc_late})"

    if family == "parallel_utility":
        # Visible electricity price in spec[:, C:, 5] and positive econ cost.
        prices = env.spec[:, env.c :, 5]
        assert (prices[:, : env.n] > 0.0).all()
        # Surge lower bound visible in spec[:, :z, 0].
        assert (env.spec[:, : env.n, 0] < 0.0).all()
        assert (env.spec[:, : env.n, 0] > -1.0).all()

        # Higher speed must strictly increase nonlinear quadratic power cost.
        pu_lo = ParallelUtilityNetwork(_Cfg(window=16, archive=0), b=2, z=3, seed=406, device="cpu", steps=20)
        pu_hi = ParallelUtilityNetwork(_Cfg(window=16, archive=0), b=2, z=3, seed=406, device="cpu", steps=20)
        for _ in range(6):
            pu_lo.step(torch.full((2, pu_lo.m), -0.5))
            pu_hi.step(torch.full((2, pu_hi.m), +0.8))
        assert (pu_hi.last_econ_cost > pu_lo.last_econ_cost).all()
        assert (pu_hi.last_econ_cost > 0.0).all()

    if family == "quality_inv":
        # Level CVs have age == 0, quality CVs have strictly positive causal age_s > 0.
        assert (env.spec[:, env.c :, 5][:, : 2 * env.n] > 0.0).all()
        ages_lvl = env.snap[:, : env.n, 2]
        ages_qual = env.snap[:, env.n : env.c, 2]
        assert (ages_lvl == 0.0).all()
        assert (ages_qual > 0.0).all()

        # Verify stale hold between lab arrivals and age growth by +dt when stale.
        stale_hits = 0
        arrival_hits = 0
        prev_lab_y = env.snap[:, env.n : env.c, 0].clone()
        prev_age = env.snap[:, env.n : env.c, 2].clone()
        tgt_before = env.target[:, env.n :].clone()
        for _ in range(30):
            env.step(torch.randn(4, env.m).clamp(-0.5, 0.5))
            assert (env.h > 0.0).all()
            assert (env.last_econ_cost >= 0.0).all()
            cur_y = env.snap[:, env.n : env.c, 0]
            cur_age = env.snap[:, env.n : env.c, 2]
            assert (cur_age > 0.0).all()
            grew = (cur_age > prev_age + 1e-4)
            reset = (cur_age <= prev_age)
            if grew.any():
                stale_hits += int(grew.sum().item())
                assert torch.allclose(cur_y[grew], prev_lab_y[grew], atol=1e-6)
                assert torch.allclose(cur_age[grew] - prev_age[grew], env.dt[:, None].expand_as(cur_age)[grew], atol=1e-4)
            if reset.any():
                arrival_hits += int(reset.sum().item())
            prev_lab_y = cur_y.clone()
            prev_age = cur_age.clone()
        assert stale_hits > 0 and arrival_hits > 0
        # Grade changeover at steps // 2 changed quality targets.
        assert not torch.allclose(env.target[:, env.n :], tgt_before)


# ===========================================================================
# 3. Controllability on stress=True (Public PI cleanly beats Hold) & fork(G=3)
# ===========================================================================
@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
def test_compositional_stress_controllability_beats_hold(family: str) -> None:
    cfg = _Cfg(window=24, archive=1)
    cls = COMPOSITIONAL_CLASSES[family]
    b = 8
    steps = 64

    env_hold = cls(cfg, b=b, z=3, seed=505, device="cpu", steps=steps, topology="line", mode="direct", stress=True)
    env_ctrl = cls(cfg, b=b, z=3, seed=505, device="cpu", steps=steps, topology="line", mode="direct", stress=True)

    hold_total = torch.zeros(b)
    ctrl_total = torch.zeros(b)
    prev_err = None
    for _ in range(steps):
        c_h, _ = env_hold.step(torch.zeros(b, env_hold.m))
        act, prev_err = _public_coordinated_pi(env_ctrl, prev_err)
        c_c, _ = env_ctrl.step(act)
        hold_total += c_h
        ctrl_total += c_c

    assert int(env_ctrl.dead.sum().item()) == 0, f"{family} stress public PI unexpectedly tripped"
    assert ctrl_total.mean().item() < hold_total.mean().item() * 0.80, (
        f"{family} stress not clearly controllable by public PI: "
        f"ctrl={ctrl_total.mean().item():.3f} vs hold={hold_total.mean().item():.3f}"
    )


@pytest.mark.parametrize("family", COMPOSITIONAL_FAMILIES)
def test_compositional_fork_exogenous_sharing(family: str) -> None:
    cfg = _Cfg(window=20, archive=2)
    cls = COMPOSITIONAL_CLASSES[family]
    b, g = 3, 3
    env = cls(cfg, b=b, z=2, seed=606, device="cpu", steps=16, topology="ring", stress=False, archive_k=2)
    env.fork(g)
    assert env.b == b
    assert env.groups == g
    assert env.hist.shape[0] == b * g
    assert env.archive is not None and env.archive.shape[0] == b * g

    # Identical actions across sibling forks produce bit-for-bit identical outcomes.
    base_act = torch.tensor([[0.25] * env.m, [-0.20] * env.m, [0.10] * env.m], dtype=torch.float32)
    act_same = base_act.repeat_interleave(g, dim=0)
    for _ in range(6):
        cost, metrics = env.step(act_same)
        c_g = cost.view(b, g)
        m_g = metrics.view(b, g, 6)
        assert torch.allclose(c_g[:, 0:1], c_g, atol=0.0)
        assert torch.allclose(m_g[:, 0:1], m_g, atol=0.0)
        v_g = env.last_max_viol.view(b, g)
        assert torch.allclose(v_g[:, 0:1], v_g, atol=0.0)

    # Different actions across sibling forks diverge cleanly.
    diff_act = torch.zeros(b, g, env.m)
    diff_act[:, 0] = 0.8
    diff_act[:, 1] = 0.0
    diff_act[:, 2] = -0.8
    for _ in range(4):
        env.step(diff_act.reshape(b * g, env.m))
    phys_g = env.phys.view(b, g, env.c)
    assert (phys_g[:, 0] - phys_g[:, 2]).abs().max().item() > 1e-3


# ===========================================================================
# 4. PhysicalField: all 20 regimes, steady-state equilibrium, multi-rate, etc.
# ===========================================================================
@pytest.mark.parametrize("regime", PHYSICAL_REGIMES)
def test_physical_field_all_20_regimes_smoke_and_equilibrium(regime: str) -> None:
    assert len(PHYSICAL_REGIMES) == 20
    cfg = _Cfg(window=24, archive=1)
    b, c, m = 4, 2, 2

    # 1. Exact steady-state equilibrium under randomize_u_eq=True & zero action when undisturbed.
    env_eq = PhysicalField(
        cfg,
        b=b,
        c=c,
        m=m,
        seed=707,
        device="cpu",
        regime=regime,
        steps=16,
        prior="full",
        history="quiet",
        randomize_u_eq=True,
    )
    assert env_eq.u_eq.abs().mean().item() > 0.20, f"{regime}: u_eq should be randomized across [-0.92, 0.92]"
    # Keep undisturbed at equilibrium target to verify exact zero-drift steady state across ALL 20 regimes.
    env_eq.target = env_eq.y_eq.clone()
    env_eq.goal2 = env_eq.y_eq.clone()
    env_eq.load1 = env_eq.load0.clone()
    zero_act = torch.zeros(b, m)
    for _ in range(12):
        cost, metrics = env_eq.step(zero_act)
        err = (env_eq.phys - env_eq.y_eq).abs().max().item()
        assert err < 1e-4, f"{regime}: non-zero drift {err} at equilibrium under zero action"
        assert torch.isfinite(cost).all()
        assert torch.isfinite(metrics).all()
        assert env_eq.last_max_viol.shape == (b,)
        assert env_eq.last_any_viol.shape == (b,) and env_eq.last_any_viol.dtype == torch.bool
        assert env_eq.last_econ_cost.shape == (b,)

    # 2. Normal active run with fork(G=3).
    env = PhysicalField(cfg, b=2, c=c, m=m, seed=708, device="cpu", regime=regime, steps=12, history="random")
    env.fork(3)
    assert env.b == 2 and env.groups == 3
    act = torch.zeros(6, m)
    cost, metrics = env.step(act)
    assert cost.shape == (6,) and metrics.shape == (6, 6)
    assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()
    assert torch.allclose(cost.view(2, 3)[:, 0:1], cost.view(2, 3), atol=0.0)


def test_physical_field_randomize_u_eq_false_legacy_parity() -> None:
    cfg = _Cfg(window=16, archive=0)
    env = PhysicalField(
        cfg, b=4, c=2, m=2, seed=808, device="cpu", regime="ordinary", steps=10, history="quiet", randomize_u_eq=False
    )
    assert torch.allclose(env.u_eq, torch.zeros_like(env.u_eq))
    assert torch.allclose(env.y_eq, torch.zeros_like(env.y_eq))
    assert torch.allclose(env.q, torch.zeros_like(env.q))


def test_physical_field_dt_override_same_plant_multirate_parity() -> None:
    cfg = _Cfg(window=20, archive=0)
    b, c, m = 4, 2, 2
    env_coarse = PhysicalField(
        cfg,
        b=b,
        c=c,
        m=m,
        seed=909,
        device="cpu",
        regime="ordinary",
        steps=40,
        history="quiet",
        dt_override=2.0,
        randomize_u_eq=True,
    )
    env_fine = PhysicalField(
        cfg,
        b=b,
        c=c,
        m=m,
        seed=909,
        device="cpu",
        regime="ordinary",
        steps=80,
        history="quiet",
        dt_override=1.0,
        randomize_u_eq=True,
    )

    # Intrinsic continuous-time plant parameters must be bit-for-bit identical.
    assert torch.equal(env_coarse.gain, env_fine.gain)
    assert torch.equal(env_coarse.tau_phys, env_fine.tau_phys)
    assert torch.equal(env_coarse.L_phys, env_fine.L_phys)
    assert torch.equal(env_coarse.rate_per_sec, env_fine.rate_per_sec)
    assert torch.equal(env_coarse.u_eq, env_fine.u_eq)
    assert torch.equal(env_coarse.y_eq, env_fine.y_eq)
    assert torch.equal(env_coarse.goal1, env_fine.goal1)
    assert torch.equal(env_coarse.load1, env_fine.load1)

    # Apply identical constant physical slew rate for first 10s, then hold for 70s (total 80s).
    # Disable noise to isolate exact physical trajectory parity.
    env_coarse.noise.zero_()
    env_fine.noise.zero_()
    cost_c = torch.zeros(b)
    cost_f = torch.zeros(b)
    for k in range(40):
        f_c = torch.full((b, m), 0.25 if k < 5 else 0.0)
        c_val, _ = env_coarse.step(f_c)
        cost_c += c_val
    for k in range(80):
        f_f = torch.full((b, m), 0.25 if k < 10 else 0.0)
        f_val, _ = env_fine.step(f_f)
        cost_f += f_val

    assert torch.allclose(env_coarse.q, env_fine.q, atol=1e-4)
    assert torch.allclose(env_coarse.phys, env_fine.phys, atol=0.06)
    # Integrated physical-time cost scales by dt / dt_nom so totals match closely.
    rel_cost_diff = ((cost_c - cost_f).abs() / cost_c.clamp_min(1e-3)).max().item()
    assert rel_cost_diff < 0.12, f"Multi-rate integrated cost mismatch: {cost_c} vs {cost_f}"


def test_physical_field_multi_rate_ratio_coverage() -> None:
    cfg = _Cfg(window=16, archive=0)
    env = PhysicalField(cfg, b=64, c=1, m=2, seed=1010, device="cpu", regime="multi_rate", steps=16, history="quiet")
    ratio = env.tau_phys / env.dt[:, None]
    assert ratio.min().item() >= 0.29
    assert ratio.max().item() <= 301.0
    # Log-uniform over [0.3, 300] should cover both fast (< 2) and very slow (> 80).
    assert (ratio < 2.0).any()
    assert (ratio > 80.0).any()


def test_physical_field_long_deadtime_64_causality() -> None:
    cfg = _Cfg(window=20, archive=0)
    b = 8
    env_pos = PhysicalField(
        cfg, b=b, c=1, m=1, seed=1111, device="cpu", regime="long_deadtime_64", steps=80, history="quiet"
    )
    env_neg = PhysicalField(
        cfg, b=b, c=1, m=1, seed=1111, device="cpu", regime="long_deadtime_64", steps=80, history="quiet"
    )
    delays = env_pos.delay[:, 0]
    assert delays.min().item() >= 17
    assert delays.max().item() >= 53 and delays.max().item() <= 64

    env_pos.noise.zero_()
    env_neg.noise.zero_()
    # Keep load undisturbed so only action impulse separates trajectories.
    env_pos.load1 = env_pos.load0.clone()
    env_neg.load1 = env_neg.load0.clone()

    diverged_at = torch.full((b,), -1, dtype=torch.long)
    for t in range(72):
        a_p = torch.ones(b, 1) if t == 0 else torch.zeros(b, 1)
        a_n = -torch.ones(b, 1) if t == 0 else torch.zeros(b, 1)
        env_pos.step(a_p)
        env_neg.step(a_n)
        diff = (env_pos.phys[:, 0] - env_neg.phys[:, 0]).abs()
        for bi in range(b):
            if t < int(delays[bi].item()):
                assert diff[bi].item() == 0.0, f"Causality leak at t={t} < delay={delays[bi].item()}"
            elif diverged_at[bi].item() < 0 and diff[bi].item() > 1e-5:
                diverged_at[bi] = t

    assert (diverged_at == delays).all(), f"Expected exact arrival at delays={delays}, got {diverged_at}"


def test_physical_field_delayed_lab_causal_age_and_stale_hold() -> None:
    cfg = _Cfg(window=20, archive=0)
    b, c, m = 4, 2, 2
    env = PhysicalField(cfg, b=b, c=c, m=m, seed=1212, device="cpu", regime="delayed_lab", steps=30, history="random")

    # Channel 0 is always lab-delayed with strictly positive age_s > 0.
    assert env.lab_mask[:, 0].all()
    assert (env.snap[:, 0, 2] > 0.0).all()

    prev_y = env.snap[:, 0, 0].clone()
    prev_age = env.snap[:, 0, 2].clone()
    stale_count = 0
    refresh_count = 0
    for _ in range(25):
        env.step(torch.randn(b, m).clamp(-0.6, 0.6))
        cur_y = env.snap[:, 0, 0]
        cur_age = env.snap[:, 0, 2]
        assert (cur_age > 0.0).all()
        grew = cur_age > prev_age + 1e-4
        refreshed = cur_age <= prev_age
        if grew.any():
            stale_count += int(grew.sum().item())
            assert torch.allclose(cur_y[grew], prev_y[grew], atol=1e-6)
            assert torch.allclose(cur_age[grew] - prev_age[grew], env.dt[grew], atol=1e-4)
        if refreshed.any():
            refresh_count += int(refreshed.sum().item())
        prev_y = cur_y.clone()
        prev_age = cur_age.clone()

    assert stale_count > 0 and refresh_count > 0


def test_physical_field_econ_dispatch_cost_and_price() -> None:
    cfg = _Cfg(window=16, archive=0)
    b, c, m = 4, 2, 2
    env_hi = PhysicalField(
        cfg, b=b, c=c, m=m, seed=1313, device="cpu", regime="econ_dispatch", steps=16, history="quiet"
    )
    env_lo = PhysicalField(
        cfg, b=b, c=c, m=m, seed=1313, device="cpu", regime="econ_dispatch", steps=16, history="quiet"
    )
    assert (env_hi.spec[:, c:, 5] > 0.0).all()
    for _ in range(5):
        env_hi.step(torch.ones(b, m))
        env_lo.step(-torch.ones(b, m))
    assert (env_hi.last_econ_cost > 0.0).all()
    assert (env_hi.last_econ_cost > env_lo.last_econ_cost).all()


def test_physical_field_archive_k_4_and_wrong_archive_prob() -> None:
    cfg = _Cfg(window=24, archive=1)
    b, c, m = 16, 2, 2
    env_clean = PhysicalField(
        cfg,
        b=b,
        c=c,
        m=m,
        seed=1414,
        device="cpu",
        regime="ordinary",
        steps=12,
        history="random",
        archive_k=4,
        wrong_archive_prob=0.0,
    )
    env_corrupt = PhysicalField(
        cfg,
        b=b,
        c=c,
        m=m,
        seed=1414,
        device="cpu",
        regime="ordinary",
        steps=12,
        history="random",
        archive_k=4,
        wrong_archive_prob=0.5,
    )
    assert env_clean.archive is not None and env_clean.archive.shape == (b, 4, cfg.window + 1, c + m, F_REC)
    assert env_corrupt.archive is not None and env_corrupt.archive.shape == (b, 4, cfg.window + 1, c + m, F_REC)
    # Segment 2 (saturation) & 0 (setpoint) should be more active than segment 3 (calm).
    seg_energy = env_clean.archive[:, :, 1:, c:, 3].abs().mean(dim=(0, 2, 3))
    assert seg_energy[0] > seg_energy[3]
    assert seg_energy[2] > seg_energy[3]

    # Corruption mask should affect a non-trivial subset (~50%) while leaving uncorrupted plants exact.
    mask = env_corrupt.archive_corrupted
    assert 2 <= int(mask.sum().item()) <= b - 2
    assert torch.equal(env_corrupt.archive[~mask], env_clean.archive[~mask])
    assert not torch.equal(env_corrupt.archive[mask], env_clean.archive[mask])


def test_physical_field_intersample_substep_trip_detection() -> None:
    """Fast inverse-response spike crossing trip_limit at substep 1..2 is caught by substeps=4."""
    cfg = _Cfg(window=16, archive=0)
    env_sub4 = PhysicalField(
        cfg,
        b=1,
        c=1,
        m=1,
        seed=1515,
        device="cpu",
        regime="inverse",
        steps=8,
        history="quiet",
        dt_override=2.0,
        substeps=4,
        randomize_u_eq=False,
    )
    env_sub1 = PhysicalField(
        cfg,
        b=1,
        c=1,
        m=1,
        seed=1515,
        device="cpu",
        regime="inverse",
        steps=8,
        history="quiet",
        dt_override=2.0,
        substeps=1,
        randomize_u_eq=False,
    )
    # Configure deterministic zero-delay fast inverse response whose peak overshoot occurs
    # mid-tick (at t = 0.25*dt) > 2.6 while settling back < 2.6 by tick end (t = dt).
    for env in (env_sub4, env_sub1):
        env.delay_sub.zero_()
        env.delay.zero_()
        env.tau_phys.fill_(1.0)
        env.inv.fill_(7.0)
        env.gain.fill_(1.0)
        env.rate.fill_(1.0)
        env.inner.fill_(1.0)
        env.load.zero_()
        sub_dt = env.dt[:, None] / float(env.substeps)
        env.sub_alpha = -torch.expm1(-sub_dt / env.tau_phys)
        env.sub_fast_a = -torch.expm1(-4.0 * sub_dt / env.tau_phys)

    env_sub4.step(torch.ones(1, 1))
    env_sub1.step(torch.ones(1, 1))

    # At tick end, phys is below 2.6, yet at substep 1 (0.5s) z = pole + 6*(pole - fast_pole)
    # spikes past -2.6, so substeps=4 catches the inter-sample trip whereas substeps=1 misses it.
    assert env_sub4.phys.abs().max().item() < 2.6
    assert env_sub4.dead.item() is True
    assert env_sub4.last_any_viol.item() is True
    assert env_sub4.last_max_viol.item() > 0.4
    assert env_sub1.dead.item() is False


# ===========================================================================
# 5. Standalone Hflash export hygiene (zero monorepo imports / forbidden tokens)
# ===========================================================================
def test_new_hflash_modules_zero_monorepo_imports_and_clean_hygiene() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    targets = [
        repo_root / "hflash" / "plants" / "compositional" / "__init__.py",
        repo_root / "hflash" / "plants" / "compositional" / "networks.py",
        repo_root / "hflash" / "plants" / "physical_field.py",
    ]
    bad_word = "a" + "p" + "c"
    bad_rx = re.compile(bad_word, re.IGNORECASE)
    mono_prefix = "a" + "i" + "o"

    for path in targets:
        assert path.exists(), f"Missing module: {path}"
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (alias.name == mono_prefix or alias.name.startswith(mono_prefix + ".")), (
                        f"Disallowed import {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (mod == mono_prefix or mod.startswith(mono_prefix + ".")), (
                    f"Disallowed from-import {mod} in {path}"
                )
        assert bad_rx.search(src) is None, f"Forbidden acronym found in {path}"
        assert TRAIN_NET_Z == (2, 3, 4, 5)
        assert TRAIN_NET_TOPOLOGIES == ("line", "ring", "star", "islands")
        assert OOD_NET_TOPOLOGIES == ("tree",)


# ===========================================================================
# 6. Regression tests for Issues #418, #420, and #423 on PhysicalField
# ===========================================================================
def test_physical_field_primary_only_prior_tier() -> None:
    """Issue #418: `primary_only` marks primary pairs [1, sign, 1] and all active off-diagonals [1, 0, 0]."""
    assert "primary_only" in PRIORS
    cfg = _Cfg(window=24, archive=0)
    b, c, m = 8, 4, 3
    env_full = PhysicalField(cfg, b=b, c=c, m=m, seed=2101, device="cpu", regime="coupled", steps=12, prior="full", history="quiet")
    env_prim = PhysicalField(cfg, b=b, c=c, m=m, seed=2101, device="cpu", regime="coupled", steps=12, prior="primary_only", history="quiet")

    # Identical physical plant parameters regardless of prior tier.
    assert torch.equal(env_full.gain, env_prim.gain)
    assert torch.equal(env_full.tau_phys, env_prim.tau_phys)
    assert torch.equal(env_full.L_phys, env_prim.L_phys)
    assert torch.equal(env_full.u_eq, env_prim.u_eq)

    j_ix = torch.arange(m)
    prim_mask = env_prim.mix == j_ix[None, None, :]
    # Primary edges: [1, sign, 1]
    assert (env_prim.prior[..., 0][prim_mask] == 1.0).all()
    assert torch.equal(env_prim.prior[..., 1][prim_mask], env_prim.gain.sign()[prim_mask])
    assert (env_prim.prior[..., 2][prim_mask] == 1.0).all()
    # ALL off-diagonal active CV-MV edges: [1, 0, 0] (unknown possible link, NEVER [0, 0, 1])
    assert (env_prim.prior[..., 0][~prim_mask] == 1.0).all()
    assert (env_prim.prior[..., 1][~prim_mask] == 0.0).all()
    assert (env_prim.prior[..., 2][~prim_mask] == 0.0).all()


def test_physical_field_confounded_pi_breaks_linear_shortcut() -> None:
    """Issue #420: `confounded_pi` breaks the (req, err) linear shortcut (< 80% instead of 128/128)."""
    cfg = _Cfg(window=128, archive=0)
    for regime in ("ordinary", "slow", "long_deadtime", "inverse", "stiction"):
        env = PhysicalField(
            cfg, b=128, c=1, m=1, seed=4917, device="cpu", regime=regime, steps=64, prior="none", history="confounded_pi"
        )
        h = env.hist
        err = h[:, 1:, 0, 3] - h[:, :-1, 0, 0]
        sign = (h[:, 2:, 1, 3] * (0.52 * err[:, 1:] - 0.30 * err[:, :-1])).sum(1).sign()
        acc = float((sign == env.gain[:, 0, 0].sign()).float().mean().item())
        assert acc < 0.80, f"PhysicalField confounded_pi ({regime}) shortcut still too high: {acc:.3f}"
        # All 3 anti-shortcut modes (true PI, reversed PI, open-loop manual) should be represented.
        assert set(env.confound_mode.tolist()) == {0, 1, 2}


def test_physical_field_delayed_lab_physical_clock_dt_override_invariance() -> None:
    """Issue #423: Physical-time lab clock & zero-action integrated cost are invariant across 1x vs 2x dt."""
    cfg = _Cfg(window=64, archive=0)

    def _run_hold(env: PhysicalField):
        phys_l, y_l, age_l, c_l, e_l = [], [], [], [], []
        for _ in range(env.steps):
            c_step, _ = env.step(torch.zeros_like(env.q))
            phys_l.append(env.phys.clone())
            y_l.append(env.snap[:, : env.c, 0].clone())
            age_l.append(env.snap[:, : env.c, 2].clone())
            c_l.append(c_step.double())
            e_l.append(env.last_econ_cost.double())
        return (
            torch.stack(phys_l, 1),
            torch.stack(y_l, 1),
            torch.stack(age_l, 1),
            torch.stack(c_l, 1).sum(1),
            torch.stack(e_l, 1).sum(1),
        )

    # 1. econ_dispatch zero-action parity (96 x 1dt vs 48 x 2dt)
    e1 = PhysicalField(cfg, b=2, c=2, m=2, seed=909, device="cpu", regime="econ_dispatch", steps=96, history="quiet")
    e2 = PhysicalField(
        cfg, b=2, c=2, m=2, seed=909, device="cpu", regime="econ_dispatch", steps=48, history="quiet", dt_override=2.0 * e1.dt_nom
    )
    for k in ("gain", "L_phys", "tau_phys", "episode_phys_s", "goal1", "goal2", "load0", "load1", "u_eq", "price"):
        assert torch.equal(getattr(e1, k), getattr(e2, k)), f"Mismatch on {k}"
    p1, _, _, jtot1, etot1 = _run_hold(e1)
    p2, _, _, jtot2, etot2 = _run_hold(e2)
    assert torch.equal(p1[:, 1::2], p2)
    assert torch.allclose(jtot1, jtot2, rtol=1e-5, atol=1e-5)
    assert torch.allclose(etot1, etot2, rtol=1e-5, atol=1e-5)

    # 2. delayed_lab physical clock parity (lab_period_phys_s & lab_lag_phys_s invariant, delivered samples match)
    u1 = PhysicalField(cfg, b=2, c=2, m=2, seed=909, device="cpu", regime="delayed_lab", steps=96, history="quiet")
    u2 = PhysicalField(
        cfg, b=2, c=2, m=2, seed=909, device="cpu", regime="delayed_lab", steps=48, history="quiet", dt_override=2.0 * u1.dt_nom
    )
    assert torch.equal(u1.lab_period_phys_s, u2.lab_period_phys_s)
    assert torch.equal(u1.lab_lag_phys_s, u2.lab_lag_phys_s)
    assert torch.allclose(u1.lab_period * u1.dt_scale[:, None], u2.lab_period * u2.dt_scale[:, None], atol=1e-5)
    assert torch.allclose(u1.lab_lag * u1.dt_scale[:, None], u2.lab_lag * u2.dt_scale[:, None], atol=1e-5)
    pu1, yu1, au1, ju1, _ = _run_hold(u1)
    pu2, yu2, au2, ju2, _ = _run_hold(u2)
    assert torch.equal(pu1[:, 1::2], pu2)
    assert torch.allclose(ju1, ju2, rtol=1e-5, atol=1e-5)
    mask3 = u1.lab_mask[:, None, :].expand_as(yu2)
    assert torch.allclose(yu1[:, 1::2][mask3], yu2[mask3], atol=1e-5)
    assert torch.allclose(au1[:, 1::2][mask3], au2[mask3], atol=1e-4)


def test_hflash_plants_exports_and_auxiliary_conformance_gate() -> None:
    """PhysicalField and all 5 compositional conservation networks are exported from `hflash.plants`
    and pass `hflash.bench.conform_auxiliary_arenas()` with zero external dependencies."""
    import hflash.plants as hp
    from hflash.bench import conform_auxiliary_arenas

    assert hp.PhysicalField is PhysicalField
    assert len(hp.COMPOSITIONAL_CLASSES) == 5
    assert "physical_field" in hp.AUXILIARY_ARENA_FAMILIES
    gate = conform_auxiliary_arenas(steps=6)
    assert gate.passed, f"Auxiliary arena conformance failed: {gate.detail}"

