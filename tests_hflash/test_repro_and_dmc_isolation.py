"""Regression tests for mechanistic pace-cache isolation and DMCSolver per-unit KKT optimality."""
from __future__ import annotations

import inspect

import torch

from hflash.bench.runner import PublicRunner
from hflash.bench.suites import build_suite_batches
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.dmc import DMCSolver
from hflash.control.oracle import compute_batch_sha256
from hflash.plants import mech_builder as mb
from hflash.plants.mech_builder import _levels, build_mech
from hflash.plants.registry import REGISTRY, pool


def test_pace_cache_isolated_across_distinct_plants_sharing_name():
    """Distinct Plant instances sharing `.name` must not poison `_PACE_CACHE` across builds."""
    std_evap = pool(["evap"])[0]
    builder_fn = REGISTRY["evap"].builder
    src = inspect.getsource(builder_fn)
    ns: dict = {}
    exec(
        src.replace("dt=60.0", "dt=30.0").replace("dt=60.", "dt=30.").replace("dt=60", "dt=30"),
        builder_fn.__globals__,
        ns,
    )
    evap30 = ns[builder_fn.__name__]()
    assert evap30.name == std_evap.name == "evap"
    assert evap30.dt != std_evap.dt

    mb._PACE_CACHE.clear()
    lvl_std = _levels(std_evap)
    lvl_30 = _levels(evap30)
    assert lvl_std != lvl_30

    b_std_fresh = build_mech(4, plants=[std_evap], seed=42)
    sha_std_fresh = compute_batch_sha256([b_std_fresh])
    res_std_fresh = PublicRunner().run(b_std_fresh, Hold())

    b_30 = build_mech(4, plants=[evap30], seed=42)
    sha_30 = compute_batch_sha256([b_30])
    assert sha_std_fresh != sha_30

    # Rebuild standard evap after custom 30s variant
    b_std_after = build_mech(4, plants=[std_evap], seed=42)
    assert compute_batch_sha256([b_std_after]) == sha_std_fresh
    res_std_after = PublicRunner().run(b_std_after, Hold())
    assert torch.equal(res_std_fresh.unit_losses, res_std_after.unit_losses)

    # Reverse call order: clear cache, build 30s variant first, then standard 60s evap
    mb._PACE_CACHE.clear()
    b_30_first = build_mech(4, plants=[evap30], seed=42)
    assert compute_batch_sha256([b_30_first]) == sha_30
    b_std_second = build_mech(4, plants=[std_evap], seed=42)
    assert compute_batch_sha256([b_std_second]) == sha_std_fresh
    res_std_second = PublicRunner().run(b_std_second, Hold())
    assert torch.equal(res_std_fresh.unit_losses, res_std_second.unit_losses)


def test_dmc_steady_layer_kkt_and_batch_isolation():
    """Steady-state layer must reach per-unit KKT optimum independently of batch neighbors."""
    G = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    for H in (1, 4, 60):
        S1 = torch.zeros(1, H + 1, 2, 2, dtype=torch.float64)
        S1[:, 1:] = G
        S2 = S1.expand(2, -1, -1, -1).clone()

        def run_case(y_batch: torch.Tensor) -> tuple[torch.Tensor, DMCSolver]:
            B = y_batch.shape[0]
            sol = DMCSolver(S1 if B == 1 else S2, horizon=H, use_steady_layer=True)
            yf = y_batch[:, None, :].expand(B, H, 2).clone()
            u = sol.solve(
                yf,
                y_target=torch.zeros(B, 2, dtype=torch.float64),
                cv_is_tracked=torch.ones(B, 2, dtype=torch.float64),
                cv_is_zone=torch.zeros(B, 2, dtype=torch.float64),
                cv_priority=torch.ones(B, 2, dtype=torch.float64),
                cv_mask=torch.ones(B, 2, dtype=torch.float64),
                z_lo=torch.full((B, 2), -100.0, dtype=torch.float64),
                z_hi=torch.full((B, 2), 100.0, dtype=torch.float64),
                u_lo_rel=torch.full((B, 2), -1.0, dtype=torch.float64),
                u_hi_rel=torch.full((B, 2), 1.0, dtype=torch.float64),
                mv_mask=torch.ones(B, 2, dtype=torch.float64),
            )
            return u, sol

        u_solo, s_solo = run_case(torch.tensor([[3.0, 5.0]], dtype=torch.float64))
        u_zero, s_zero = run_case(torch.tensor([[3.0, 5.0], [0.0, 0.0]], dtype=torch.float64))
        u_viol, s_viol = run_case(torch.tensor([[3.0, 5.0], [-2.0, 0.0]], dtype=torch.float64))

        assert float((u_solo[0] - u_zero[0]).abs().max()) < 1e-12
        assert float((u_solo[0] - u_viol[0]).abs().max()) < 1e-12
        assert bool(s_solo.last_steady_converged.all()) and bool(s_solo.last_qp_converged.all())
        assert bool(s_zero.last_steady_converged.all()) and bool(s_viol.last_steady_converged.all())
        assert float(s_solo.last_steady_kkt_residual.max()) < 1e-9
        assert float(s_solo.last_qp_kkt_residual.max()) < 1e-9
        assert u_solo[0, 0].item() < -0.5 and u_solo[0, 1].item() < -0.5
        if H == 1:
            assert abs(u_solo[0, 0].item() - (-0.979484086)) < 1e-6


def test_dmc_dynamic_layer_huber_irls_and_batch_isolation():
    """Dynamic QP layer must converge under updated Huber weights independently of batch neighbors."""
    for H in (1, 4, 60):
        for huber in (3.0, 0.0):
            def run_case(y_batch: torch.Tensor) -> tuple[torch.Tensor, DMCSolver]:
                B = y_batch.shape[0]
                S = torch.zeros(B, H + 1, 2, 1, dtype=torch.float64)
                S[:, 1:] = 10.0
                o = torch.ones(B, 2, dtype=torch.float64)
                t = torch.tensor([[1.0, 0.0]] * B, dtype=torch.float64)
                sol = DMCSolver(S, horizon=H, use_steady_layer=False, zone_backoff=0.0, huber_delta=huber)
                u = sol.solve(
                    y_batch[:, None, :].expand(B, H, 2).clone(),
                    y_target=torch.zeros(B, 2, dtype=torch.float64),
                    cv_is_tracked=t,
                    cv_is_zone=1.0 - t,
                    cv_priority=o,
                    cv_mask=o,
                    z_lo=-100.0 * o,
                    z_hi=0.0 * o,
                    u_lo_rel=-o[:, :1],
                    u_hi_rel=o[:, :1],
                    mv_mask=o[:, :1],
                )
                return u, sol

            u_solo, s_solo = run_case(torch.tensor([[-1.0, 6.0]], dtype=torch.float64))
            u_b0, s_b0 = run_case(torch.tensor([[-1.0, 6.0], [0.0, 0.0]], dtype=torch.float64))
            u_b40, s_b40 = run_case(torch.tensor([[-1.0, 6.0], [0.0, 40.0]], dtype=torch.float64))

            assert abs(u_solo[0, 0].item() - u_b0[0, 0].item()) < 1e-12
            assert abs(u_solo[0, 0].item() - u_b40[0, 0].item()) < 1e-12
            assert bool(s_solo.last_qp_converged[0]) and bool(s_b0.last_qp_converged[0]) and bool(s_b40.last_qp_converged[0])
            assert float(s_solo.last_qp_kkt_residual[0]) < 1e-9
            if H == 1:
                exact = -590.0 / 1104.021
                assert abs(u_solo[0, 0].item() - exact) < 1e-11


def test_dmc_steady_layer_no_active_set_cycling():
    """Monotone 1D line search must break active-set 2-cycles on piecewise-quadratic steady targets."""
    exact_x2 = 1.0 / 41.000002
    for n_iters in (2, 3, 6, 7, 99, 100):
        s = torch.zeros(1, 2, 3, 2, dtype=torch.float64)
        s[:, 1] = s.new_tensor([[1.0, 0.0], [1.0, -1.0], [-1.0, -2.0]])
        m = DMCSolver(s, zone_backoff=0.0, steady_iters=n_iters)
        y = s.new_tensor([[[-3.0, 0.0, 0.0]]])
        o = torch.ones_like(y[:, 0])
        u = o[:, :2]
        t = s.new_tensor([[1.0, 1.0, 0.0]])
        v, _, _ = m._steady_targets(y, 0.0 * o, t, 1.0 - t, o, o, -o, o, -u, u, u)
        x1 = v[0, 0].item() + 3.0
        x2 = x1 - v[0, 1].item()
        assert abs(x1 - 1.0) < 1e-12
        assert abs(x2 - exact_x2) < 1e-12
        assert bool(m.last_steady_converged[0])
        assert float(m.last_steady_kkt_residual[0]) < 1e-9


def test_dmc_random_hard_multizone_batch_invariance_and_convergence():
    """Batched, reversed, and solo solves must match on hard multi-zone QPs and converge cleanly."""
    gen = torch.Generator().manual_seed(20261213)
    B, ncv, nmv, H = 24, 8, 5, 10
    S = torch.zeros(B, H + 1, ncv, nmv, dtype=torch.float64)
    G = torch.randn(B, ncv, nmv, generator=gen, dtype=torch.float64) * 2.5
    for t in range(1, H + 1):
        S[:, t] = G * (1.0 - 0.6 ** t)

    yf = (torch.randn(B, ncv, generator=gen, dtype=torch.float64) * 4.0)[:, None, :].expand(B, H, ncv).clone()
    trk = torch.zeros(B, ncv, dtype=torch.float64)
    trk[:, :4] = 1.0
    zon = torch.zeros(B, ncv, dtype=torch.float64)
    zon[:, 4:] = 1.0
    pri = torch.ones(B, ncv, dtype=torch.float64)
    cvm = torch.ones(B, ncv, dtype=torch.float64)
    zlo = torch.full((B, ncv), -0.5, dtype=torch.float64)
    zhi = torch.full((B, ncv), 0.5, dtype=torch.float64)
    ulo = torch.full((B, nmv), -1.0, dtype=torch.float64)
    uhi = torch.full((B, nmv), 1.0, dtype=torch.float64)
    mvm = torch.ones(B, nmv, dtype=torch.float64)

    for s_it, q_it, require_full_conv in ((6, 8, False), (16, 16, True)):
        sol_b = DMCSolver(S, horizon=H, steady_iters=s_it, qp_iters=q_it, zone_backoff=0.0, huber_delta=3.0)
        u_b = sol_b.solve(
            yf,
            y_target=torch.zeros(B, ncv, dtype=torch.float64),
            cv_is_tracked=trk,
            cv_is_zone=zon,
            cv_priority=pri,
            cv_mask=cvm,
            z_lo=zlo,
            z_hi=zhi,
            u_lo_rel=ulo,
            u_hi_rel=uhi,
            mv_mask=mvm,
        )
        rev = torch.arange(B - 1, -1, -1)
        sol_r = DMCSolver(S[rev], horizon=H, steady_iters=s_it, qp_iters=q_it, zone_backoff=0.0, huber_delta=3.0)
        u_r = sol_r.solve(
            yf[rev],
            y_target=torch.zeros(B, ncv, dtype=torch.float64),
            cv_is_tracked=trk[rev],
            cv_is_zone=zon[rev],
            cv_priority=pri[rev],
            cv_mask=cvm[rev],
            z_lo=zlo[rev],
            z_hi=zhi[rev],
            u_lo_rel=ulo[rev],
            u_hi_rel=uhi[rev],
            mv_mask=mvm[rev],
        )[rev]
        assert float((u_b - u_r).abs().max()) < 1e-11

        for i in range(0, B, 4):
            sol_i = DMCSolver(S[i : i + 1], horizon=H, steady_iters=s_it, qp_iters=q_it, zone_backoff=0.0, huber_delta=3.0)
            u_i = sol_i.solve(
                yf[i : i + 1],
                y_target=torch.zeros(1, ncv, dtype=torch.float64),
                cv_is_tracked=trk[i : i + 1],
                cv_is_zone=zon[i : i + 1],
                cv_priority=pri[i : i + 1],
                cv_mask=cvm[i : i + 1],
                z_lo=zlo[i : i + 1],
                z_hi=zhi[i : i + 1],
                u_lo_rel=ulo[i : i + 1],
                u_hi_rel=uhi[i : i + 1],
                mv_mask=mvm[i : i + 1],
            )
            assert float((u_b[i] - u_i[0]).abs().max()) < 1e-11

        if require_full_conv:
            assert bool(sol_b.last_steady_converged.all())
            assert bool(sol_b.last_qp_converged.all())

    # End-to-end closed-loop StaticMPC (fixed horizon) matches solo units
    batch = build_suite_batches("synth-12x5", n_units=6, n_windows=1, seed=12345)[0]
    res_b = PublicRunner().run(batch, StaticMPC.from_batch(batch, horizon=60, auto_horizon=False), steps=40)
    for i in range(3):
        bi = batch.select_units([i])
        res_i = PublicRunner().run(bi, StaticMPC.from_batch(bi, horizon=60, auto_horizon=False), steps=40)
        assert abs(float(res_b.unit_losses[i].item()) - float(res_i.unit_losses[0].item())) < 1e-4
