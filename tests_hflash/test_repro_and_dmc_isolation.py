"""Regression tests for mechanistic pace-cache isolation and DMCSolver per-unit KKT optimality."""
from __future__ import annotations

import inspect
import pytest

import torch

from hflash.bench.runner import PublicRunner
from hflash.bench.scale import dumps_strict
from hflash.bench.suites import build_suite_batches
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.dmc import DMCSolver
from hflash.control.oracle import compute_batch_sha256, compute_frozen_oracle_anchor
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


def test_dmc_retry_escalation_and_unconverged_policies():
    """Verify per-row retry escalation, action_source tagging, feasibility separation, and fallback/raise policies."""
    # Row 0: hard 3x2 cycling steady problem (needs >= 2 steady iters); Row 1: unconstrained (converges in 0 iters).
    S = torch.zeros(2, 2, 3, 2, dtype=torch.float64)
    S[:, 1] = S.new_tensor([[1.0, 0.0], [1.0, -1.0], [-1.0, -2.0]])
    yf = S.new_tensor([[[-3.0, 0.0, 0.0]], [[-0.2, 0.0, 0.0]]])
    o = torch.ones(2, 3, dtype=torch.float64)
    u = torch.ones(2, 2, dtype=torch.float64)
    t = S.new_tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    common = dict(
        y_target=0.0 * o,
        cv_is_tracked=t,
        cv_is_zone=1.0 - t,
        cv_priority=o,
        cv_mask=o,
        z_lo=-o,
        z_hi=o,
        u_lo_rel=-u,
        u_hi_rel=u,
        mv_mask=u,
    )

    # 1. Exact reference with retry enabled (primary=1, retry=10 -> row 0 retries and converges; row 1 never retries)
    sol_retry = DMCSolver(S, zone_backoff=0.0, steady_iters=1, qp_iters=8, steady_retry_iters=10, qp_retry_iters=8)
    u_retry = sol_retry.solve(yf, **common)
    assert not bool(sol_retry.last_steady_primary_converged[0]) and bool(sol_retry.last_steady_primary_converged[1])
    assert bool(sol_retry.last_steady_retried[0]) and not bool(sol_retry.last_steady_retried[1])
    assert bool(sol_retry.last_steady_converged.all()) and bool(sol_retry.last_qp_converged.all())
    assert sol_retry.last_action_source.tolist() == [0, 0]
    assert bool(sol_retry.last_feasible.all())
    audit_r = sol_retry.last_step_audit()
    assert audit_r["exact_converged"] is True and audit_r["steady_retried"] == 1

    # 2. Fixed timed budget (primary=1, retry=0) with on_unconverged="approx": row 0 flagged approx, still feasible
    sol_approx = DMCSolver(
        S, zone_backoff=0.0, steady_iters=1, qp_iters=8, steady_retry_iters=0, qp_retry_iters=0, on_unconverged="approx"
    )
    u_approx = sol_approx.solve(yf, **common)
    assert not bool(sol_approx.last_steady_converged[0]) and bool(sol_approx.last_steady_converged[1])
    assert sol_approx.last_action_source.tolist() == [1, 0]
    assert bool(sol_approx.last_feasible.all())
    assert float((u_approx[1] - u_retry[1]).abs().max()) < 1e-12

    # 3. Fixed timed budget with on_unconverged="hold": ONLY row 0 falls back to zero move; row 1 untouched!
    sol_hold = DMCSolver(
        S, zone_backoff=0.0, steady_iters=1, qp_iters=8, steady_retry_iters=0, qp_retry_iters=0, on_unconverged="hold"
    )
    u_hold = sol_hold.solve(yf, **common)
    assert sol_hold.last_action_source.tolist() == [2, 0]
    assert bool(sol_hold.last_feasible.all())
    assert float(u_hold[0].abs().max()) == 0.0
    assert float((u_hold[1] - u_retry[1]).abs().max()) < 1e-12

    # 4. Fixed timed budget with on_unconverged="raise": fails loud!
    sol_raise = DMCSolver(
        S, zone_backoff=0.0, steady_iters=1, qp_iters=8, steady_retry_iters=0, qp_retry_iters=0, on_unconverged="raise"
    )
    with pytest.raises(RuntimeError, match="failed to reach KKT optimality"):
        sol_raise.solve(yf, **common)


def test_static_mpc_shift_12x5_zero_unconverged_and_audit_propagation():
    """Default StaticMPC retry escalation eliminates all unconverged steps on shift-12x5 and reports full audit."""
    bs = build_suite_batches("shift-12x5", n_units=32, n_windows=1, device="cpu")
    ctl = StaticMPC.from_batch(bs[0])
    res = PublicRunner().run(bs, ctl, steps=720)
    assert res.solver_audit is not None
    au = res.solver_audit
    assert au["unit_steps"] == 32 * 720
    assert au["exact_converged"] is True
    assert au["steady_unconverged"] == 0 and au["qp_unconverged"] == 0 and au["any_unconverged"] == 0
    assert au["approx_actions"] == 0 and au["fallback_actions"] == 0 and au["infeasible_actions"] == 0
    assert au["steady_primary_unconverged"] > 0 and au["steady_retried"] > 0
    assert au["max_steady_kkt_residual"] < 1e-9

    # Timed fixed-budget StaticMPC (retry=0) exposes unconverged approx/fallback counts transparently
    ctl_approx = StaticMPC.from_batch(bs[0], steady_retry_iters=0, qp_retry_iters=0, on_unconverged="approx")
    res_a = PublicRunner().run(bs, ctl_approx, steps=450)
    assert res_a.solver_audit is not None
    assert res_a.solver_audit["exact_converged"] is False
    assert res_a.solver_audit["approx_actions"] > 0
    assert res_a.solver_audit["infeasible_actions"] == 0

    ctl_hold = StaticMPC.from_batch(bs[0], steady_retry_iters=0, qp_retry_iters=0, on_unconverged="hold")
    res_h = PublicRunner().run(bs, ctl_hold, steps=450)
    assert res_h.solver_audit is not None
    assert res_h.solver_audit["exact_converged"] is False
    assert res_h.solver_audit["fallback_actions"] > 0
    assert res_h.solver_audit["infeasible_actions"] == 0


def test_compute_frozen_oracle_anchor_solver_audit_and_strict_mode(tmp_path):
    """Offline frozen anchor records per-candidate solver audits and fails loud under strict_solver=True when unconverged."""
    bs = build_suite_batches("synth-12x5", n_units=4, n_windows=1, seed=2026215)
    refs = compute_frozen_oracle_anchor(bs, steps=20, suite_name="audit-215", strict_solver=True)
    assert refs["solver_version"] == "dmc-kkt-v2"
    assert refs["solver_exact"] is True and refs["solver_approx"] is False
    assert "exact_linear_now" in refs["solver_audit"] and "static_mpc" in refs["solver_audit"]
    assert all(a["exact_converged"] for a in refs["solver_audit"].values())
    assert dumps_strict(refs)

    # Deliberately impossible 0-iter budget with strict_solver=True must fail loud instead of silently freezing approx refs
    sentinel = '{"sentinel": true}\n'
    refs_path = tmp_path / "refs.json"
    refs_path.write_text(sentinel, encoding="utf-8")
    with pytest.raises(RuntimeError, match="failed to reach KKT optimality"):
        compute_frozen_oracle_anchor(
            bs,
            steps=20,
            suite_name="audit-215-fail",
            save_path=refs_path,
            strict_solver=True,
            steady_retry_iters=0,
            qp_retry_iters=0,
            exact_cfg={"steady_iters": 0, "qp_iters": 0},
        )
    assert refs_path.read_text(encoding="utf-8") == sentinel

    # Conflicting sub-config on_unconverged under strict_solver=True must be rejected upfront without touching disk
    with pytest.raises(ValueError, match="exact_cfg\\['on_unconverged'\\]"):
        compute_frozen_oracle_anchor(
            bs,
            steps=20,
            suite_name="audit-218-exact-conflict",
            save_path=refs_path,
            strict_solver=True,
            steady_retry_iters=0,
            qp_retry_iters=0,
            exact_cfg={"steady_iters": 1, "qp_iters": 1, "on_unconverged": "approx"},
        )
    assert refs_path.read_text(encoding="utf-8") == sentinel

    with pytest.raises(ValueError, match="oracle_cfg\\['on_unconverged'\\]"):
        compute_frozen_oracle_anchor(
            bs,
            steps=20,
            suite_name="audit-218-oracle-conflict",
            save_path=refs_path,
            strict_solver=True,
            oracle_cfg={"on_unconverged": "hold"},
        )
    assert refs_path.read_text(encoding="utf-8") == sentinel

    # Pre-write strict gate must still refuse writing if a candidate omits solver_audit or reports approx
    from unittest.mock import patch
    from hflash.control.oracle import ExactLinearNow

    with patch.object(ExactLinearNow, "solver_audit", return_value=None):
        with pytest.raises(RuntimeError, match="missing solver_audit"):
            compute_frozen_oracle_anchor(
                bs,
                steps=8,
                suite_name="audit-218-missing-audit",
                save_path=refs_path,
                strict_solver=True,
            )
    assert refs_path.read_text(encoding="utf-8") == sentinel

    fake_bad = {
        "exact_converged": False,
        "any_unconverged": 1,
        "approx_actions": 1,
        "fallback_actions": 0,
        "infeasible_actions": 0,
    }
    with patch.object(ExactLinearNow, "solver_audit", return_value=fake_bad):
        with pytest.raises(RuntimeError, match="non-exact candidates"):
            compute_frozen_oracle_anchor(
                bs,
                steps=8,
                suite_name="audit-218-approx-audit",
                save_path=refs_path,
                strict_solver=True,
            )
    assert refs_path.read_text(encoding="utf-8") == sentinel

    # Non-strict mode still allows approximate refs and stamps solver_exact=False / solver_approx=True
    refs_approx_p = tmp_path / "refs_approx.json"
    refs_approx = compute_frozen_oracle_anchor(
        bs,
        steps=20,
        suite_name="audit-218-non-strict",
        save_path=refs_approx_p,
        strict_solver=False,
        steady_retry_iters=0,
        qp_retry_iters=0,
        exact_cfg={"steady_iters": 1, "qp_iters": 1, "on_unconverged": "approx"},
    )
    assert refs_approx["solver_exact"] is False and refs_approx["solver_approx"] is True
    assert refs_approx_p.exists()


def test_dmc_rate_constraint_semantics_exact_slew_qp_and_sparse_timing():
    """Issue #220: separate box-QP KKT, post-clamped knots, and plan timing executability;
    verify exact inter-knot rate-constrained QP (`slew_exact`) matches analytic optimum on the
    2-step sign-reversal counterexample and matches response matrices under ZOH and ramp blocking."""
    from hflash.control.oracle import ExactLinearNow
    from hflash.core.step import reset

    def v(*x):
        return torch.tensor(x, dtype=torch.float64).view(1, -1, 1)

    o = torch.ones(1, 1, dtype=torch.float64)
    z = 0.0 * o
    S2 = v(0.0, 1.0, 1.0).unsqueeze(-1)
    kw = dict(
        y_free=v(0.4, -2.8),
        y_target=z,
        cv_is_tracked=o,
        cv_is_zone=z,
        cv_priority=o,
        cv_mask=o,
        z_lo=-8.0 * o,
        z_hi=8.0 * o,
        u_lo_rel=-8.0 * o,
        u_hi_rel=8.0 * o,
        mv_mask=o,
    )

    def obj_fn(x0: float, x1: float) -> float:
        return 0.5 * ((x0 + 0.4) ** 2 + (x1 - 2.8) ** 2 + 0.052 * (x0 ** 2 + (x1 - x0) ** 2))

    # 1. Default box_approx preserves fast baseline but explicitly reports inter-knot violation & post-clamping
    s_box = DMCSolver(S2, on_unconverged="raise", rate_constraint_mode="box_approx", block_execution="zoh")
    plan_box = s_box.solve(**kw, full_plan=True).flatten().tolist()
    u0_box = s_box.solve(**kw).item()
    assert abs(u0_box - (-0.26811594202898553)) < 1e-9
    assert abs(plan_box[0] - u0_box) < 1e-12 and abs(plan_box[1] - (u0_box + 1.0)) < 1e-12
    assert abs(obj_fn(*plan_box) - 2.1751175173) < 1e-6
    assert bool(s_box.last_qp_converged.all())
    assert bool(s_box.last_inter_knot_slew_violated.all())
    assert s_box.last_post_clamped_knots.tolist() == [[False, True]]
    assert bool(s_box.last_plan_timing_executable.all())
    au_box = s_box.last_step_audit()
    assert au_box["rate_constraint_mode"] == "box_approx"
    assert au_box["exact_converged"] is True
    assert au_box["inter_knot_slew_violated"] == 1
    assert au_box["post_clamped_knots"] == 1
    assert au_box["rate_constrained_exact"] is False

    # 2. slew_exact solves the rate-constrained QP directly: reverses first move to +0.682261, lower objective 1.248417!
    x0_exact = (2.8 - 1.0 - 0.4) / 2.052
    x1_exact = x0_exact + 1.0
    s_ex = DMCSolver(S2, on_unconverged="raise", rate_constraint_mode="slew_exact", block_execution="zoh")
    plan_ex = s_ex.solve(**kw, full_plan=True).flatten().tolist()
    u0_ex = s_ex.solve(**kw).item()
    assert abs(u0_ex - x0_exact) < 1e-9
    assert abs(plan_ex[0] - x0_exact) < 1e-9 and abs(plan_ex[1] - x1_exact) < 1e-9
    assert abs(obj_fn(*plan_ex) - 1.2484171539) < 1e-7
    assert obj_fn(*plan_ex) < obj_fn(*plan_box) - 0.9
    assert bool(s_ex.last_qp_converged.all())
    assert float(s_ex.last_qp_kkt_residual.max()) < 1e-9
    assert not bool(s_ex.last_inter_knot_slew_violated.any())
    assert s_ex.last_post_clamped_knots.tolist() == [[False, False]]
    assert bool(s_ex.last_plan_timing_executable.all())
    au_ex = s_ex.last_step_audit()
    assert au_ex["rate_constraint_mode"] == "slew_exact"
    assert au_ex["rate_constrained_exact"] is True

    # 3. Batch isolation on slew_exact (solo vs paired with neutral neighbor vs reversed)
    S2_b = S2.expand(2, -1, -1, -1).clone()
    yf_b = torch.cat((v(0.4, -2.8), v(0.0, 0.0)), dim=0)
    o2 = torch.ones(2, 1, dtype=torch.float64)
    z2 = 0.0 * o2
    kw_b = dict(
        y_target=z2,
        cv_is_tracked=o2,
        cv_is_zone=z2,
        cv_priority=o2,
        cv_mask=o2,
        z_lo=-8.0 * o2,
        z_hi=8.0 * o2,
        u_lo_rel=-8.0 * o2,
        u_hi_rel=8.0 * o2,
        mv_mask=o2,
    )
    sb_ex = DMCSolver(S2_b, on_unconverged="raise", rate_constraint_mode="slew_exact")
    ub = sb_ex.solve(yf_b, **kw_b)
    ub_rev = sb_ex.solve(yf_b[[1, 0]], **kw_b)[[1, 0]]
    assert abs(ub[0, 0].item() - x0_exact) < 1e-9
    assert abs(ub[1, 0].item()) < 1e-12
    assert float((ub - ub_rev).abs().max()) < 1e-11

    # 4. Sparse-knot ZOH vs ramp response-matrix == expanded step-by-step rollout parity + timing executability
    S_sp = torch.zeros(2, 11, 2, 2, dtype=torch.float64)
    G_sp = torch.tensor([[[1.2, -0.5], [0.4, 0.9]], [[-0.8, 0.7], [1.1, -0.3]]], dtype=torch.float64)
    for t in range(1, 11):
        S_sp[:, t] = G_sp * (1.0 - 0.7 ** t)
    X_probe = torch.tensor(
        [[[0.5, -0.4], [1.2, 0.3], [0.8, 1.1]], [[-0.6, 0.2], [0.4, -0.9], [1.4, -0.1]]],
        dtype=torch.float64,
    )
    for mode in ("zoh", "ramp"):
        sol_sp = DMCSolver(S_sp, horizon=10, move_times=(0, 2, 6), block_execution=mode, rate_constraint_mode="slew_exact")
        y_mat = torch.einsum("bpik,bk->bpi", sol_sp._A_X, X_probe.reshape(2, -1))
        X_step = sol_sp.expand_plan(X_probe, 10)
        du_step = X_step.clone()
        du_step[:, 1:] = X_step[:, 1:] - X_step[:, :-1]
        y_sim = torch.zeros(2, 10, 2, dtype=torch.float64)
        for k in range(10):
            for s_idx in range(k + 1):
                y_sim[:, k] += (S_sp[:, k - s_idx + 1] @ du_step[:, s_idx].unsqueeze(-1)).squeeze(-1)
        assert float((y_mat - y_sim).abs().max()) < 1e-13

    # Sparse-knot ZOH vs box_approx: box_approx allows jump > 1*slew at sparse knot t=2 -> flagged plan_timing_inexecutable!
    S_sp1 = torch.zeros(1, 5, 1, 1, dtype=torch.float64)
    S_sp1[:, 1:] = 1.0
    kw_sp = dict(
        y_free=torch.tensor([[[0.0], [0.0], [-4.0], [-4.0]]], dtype=torch.float64),
        y_target=z,
        cv_is_tracked=o,
        cv_is_zone=z,
        cv_priority=o,
        cv_mask=o,
        z_lo=-8.0 * o,
        z_hi=8.0 * o,
        u_lo_rel=-8.0 * o,
        u_hi_rel=8.0 * o,
        mv_mask=o,
    )
    sol_sp_box = DMCSolver(S_sp1, horizon=4, move_times=(0, 2), rate_constraint_mode="box_approx", block_execution="zoh")
    p_sp_box = sol_sp_box.solve(**kw_sp, full_plan=True)
    assert float((p_sp_box[0, 1] - p_sp_box[0, 0]).abs().item()) > 1.0 + 1e-3
    assert not bool(sol_sp_box.last_plan_timing_executable.all())
    assert sol_sp_box.last_step_audit()["plan_timing_inexecutable"] == 1

    for mode in ("zoh", "ramp"):
        sol_sp_ex = DMCSolver(
            S_sp1, horizon=4, move_times=(0, 2), rate_constraint_mode="slew_exact", block_execution=mode, on_unconverged="raise"
        )
        p_sp_ex = sol_sp_ex.solve(**kw_sp, full_plan=True)
        X_st = sol_sp_ex.expand_plan(p_sp_ex, 4)
        du_st = X_st.clone()
        du_st[:, 1:] = X_st[:, 1:] - X_st[:, :-1]
        assert float(du_st.abs().max().item()) <= 1.0 + 1e-7
        assert bool(sol_sp_ex.last_plan_timing_executable.all())
        assert sol_sp_ex.last_step_audit()["rate_constrained_exact"] is True

    # 5. ExactLinearNow.plan_positions respects per-step slew under both ZOH and ramp slew_exact modes
    bs_ex = build_suite_batches("synth-12x5", n_units=4, n_windows=1, seed=2026220)
    b0 = bs_ex[0]
    st0 = reset(b0)
    slew0 = b0.c["slew"].double()
    mvm0 = (b0.c["mvm"] > 0.5)[None, :, :]
    for mode in ("zoh", "ramp"):
        ctl_ex = ExactLinearNow(horizon=30, auto_horizon=False, rate_constraint_mode="slew_exact", block_execution=mode)
        ctl_ex.reset(b0)
        U_plan = ctl_ex.plan_positions(b0, st0, 0, plan_horizon=20)  # (20, B, nmv)
        U_full = torch.cat((st0.u.double()[None, :, :], U_plan.double()), dim=0)
        dU_excess = torch.where(mvm0, (U_full[1:] - U_full[:-1]).abs() - slew0[None, :, :], torch.zeros_like(U_plan.double()))
        dU_max = dU_excess.max().item()
        assert dU_max <= 1e-4, f"{mode}: ExactLinearNow plan exceeded per-step slew by {dU_max}"
        assert ctl_ex.solver_audit()["rate_constrained_exact"] is True

    # 6. Closed-loop StaticMPC slew_exact (ZOH & ramp) reaches 100% safe with 0 violations and rate_constrained_exact=True
    for mode in ("zoh", "ramp"):
        ctl_sm = StaticMPC.from_batch(b0, rate_constraint_mode="slew_exact", block_execution=mode)
        res_sm = PublicRunner().run(bs_ex, ctl_sm, steps=40)
        assert res_sm.safe_pct == 100.0
        au_sm = res_sm.solver_audit
        assert au_sm is not None
        assert au_sm["rate_constraint_mode"] == "slew_exact" and au_sm["block_execution"] == mode
        assert au_sm["inter_knot_slew_violated"] == 0 and au_sm["post_clamped_knots"] == 0
        assert au_sm["plan_timing_inexecutable"] == 0 and au_sm["rate_constrained_exact"] is True


def test_select_units_chained_single_unit_replication_rng_invariance(tmp_path):
    """Chained `select_units` (including through a 1-unit intermediate batch) preserves exact RNG streams (#248)."""
    import copy
    import hflash
    from hflash.bench.pack import freeze_pack, thaw_pack
    from hflash.control.oracle import _repeat_sim_state
    from hflash.core.rng import compute_row_key, expand_unit_seeds
    from hflash.core.step import reset, step

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 1. Exact #248 reproducer: direct [4, 4] vs chained [4] -> [0, 0] (noisy & calm)
        (b,) = build_suite_batches("synth-12x5", n_units=8, n_windows=1, seed=501001, device="cpu")
        u = b.select_units([4])
        z_direct = b.select_units([4, 4])
        z_chained = u.select_units([0, 0])
        assert torch.equal(z_direct._rng_row_key, z_chained._rng_row_key)
        assert torch.equal(z_direct._rng_row_key, u._rng_row_key.expand(2))

        s0 = _repeat_sim_state(reset(u), 2)
        act0 = -0.65 * torch.eye(5)[2:4]
        for calm in (False, True):
            traces = []
            for z in (z_direct, z_chained):
                st = s0.clone()
                losses = []
                obs_vals = []
                for k in range(64):
                    obs_vals.append(hflash.observe(z, st, k)["cv_value"].clone())
                    st, out = step(z, st, act0 if k == 0 else torch.zeros_like(act0), k, calm=calm)
                    assert not bool((out.fail | out.trip).any())
                    losses.append(out.loss.double().clone())
                traces.append((torch.stack(losses), torch.stack(obs_vals)))
            assert torch.equal(traces[0][0], traces[1][0])
            assert torch.equal(traces[0][1], traces[1][1])
            if not calm:
                mean_j = traces[0][0].mean(dim=0)
                assert float(mean_j[0]) < float(mean_j[1])

        # 2. Seed forms: int (n=8 and n=1), 1-elem tensor (n=1 and n=8), vector tensor (n=8), negative index
        b_int1 = build_suite_batches("synth-12x5", n_units=1, n_windows=1, seed=501002, device="cpu")[0]
        assert torch.equal(b_int1.select_units([0, 0])._rng_row_key, b_int1._rng_row_key.expand(2))
        assert torch.equal(
            b_int1.select_units([0]).select_units([0, 0])._rng_row_key,
            b_int1.select_units([0, 0])._rng_row_key,
        )

        # Single-unit 1-elem tensor seed must preserve row key verbatim on self-slice and replication
        b_t1 = copy.copy(b_int1)
        b_t1.seed = torch.tensor([123456789], dtype=torch.int64)
        b_t1._rng_row_key = compute_row_key(b_t1.seed, b_t1.n, b_t1.device)
        assert torch.equal(b_t1.select_units([0])._rng_row_key, b_t1._rng_row_key)
        assert torch.equal(b_t1.select_units([0, 0])._rng_row_key, b_t1._rng_row_key.expand(2))
        assert torch.equal(
            b_t1.select_units([0]).select_units([0, 0])._rng_row_key,
            b_t1.select_units([0, 0])._rng_row_key,
        )

        # Multi-unit 1-elem tensor seed & multi-unit vector tensor seed: b[I][J] == b[I[J]]
        b_t8_one = copy.copy(b)
        b_t8_one.seed = torch.tensor([987654321], dtype=torch.int64)
        b_t8_one._rng_row_key = compute_row_key(b_t8_one.seed, b_t8_one.n, b_t8_one.device)
        b_t8_vec = copy.copy(b)
        b_t8_vec.seed = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int64)
        b_t8_vec._rng_row_key = compute_row_key(b_t8_vec.seed, b_t8_vec.n, b_t8_vec.device)

        for src in (b, b_t8_one, b_t8_vec):
            for I, J in (([4], [0, 0]), ([4], [0]), ([5, 2], [1, 0, 1]), ([-1], [0, 0])):
                ij = [I[j] for j in J]
                lhs = src.select_units(I).select_units(J)
                rhs = src.select_units(ij)
                assert torch.equal(lhs._rng_row_key, rhs._rng_row_key)
                assert torch.equal(
                    expand_unit_seeds(lhs.seed, lhs.n, lhs.device),
                    expand_unit_seeds(rhs.seed, rhs.n, rhs.device),
                )

        # 3. Frozen pack round-trip preserves exact chained select_units RNG streams (linear & mechanistic)
        p_lin = tmp_path / "lin_single.npz"
        freeze_pack([u], p_lin, suite_name="unit-248")
        (u_thawed,), _ = thaw_pack(p_lin, device="cpu")
        z_thaw_rep = u_thawed.select_units([0, 0])
        assert torch.equal(z_thaw_rep._rng_row_key, z_direct._rng_row_key)
        st_a, st_b = s0.clone(), s0.clone()
        for k in range(16):
            st_a, oa = step(z_direct, st_a, act0 if k == 0 else torch.zeros_like(act0), k, calm=False)
            st_b, ob = step(z_thaw_rep, st_b, act0 if k == 0 else torch.zeros_like(act0), k, calm=False)
            assert torch.equal(oa.loss, ob.loss)

        (bm,) = build_suite_batches("mech-heldout", n_units=4, n_windows=1, seed=501003, device="cpu")
        um = bm.select_units([2])
        p_mech = tmp_path / "mech_single.npz"
        freeze_pack([um], p_mech, suite_name="mech-248")
        (um_thawed,), _ = thaw_pack(p_mech, device="cpu")
        assert torch.equal(um_thawed.select_units([0, 0])._rng_row_key, bm.select_units([2, 2])._rng_row_key)
    finally:
        torch.set_num_threads(prev_threads)


def test_245_mpc_scale_consistency_on_zone_width_changes() -> None:
    """#245: Dynamic zone half-width changes must not inject spurious bias innovations or scale drift."""
    import hflash
    from hflash.control.baselines import AdaptiveMPC, StaticMPC, StepTestMPC, _extract_public_signals
    from hflash.control.oracle import ExactLinearNow

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 1. Exact #245 k=45/46 innovation test on synth-12x5 unit 22, CV 3
        (b,) = build_suite_batches("synth-12x5", n_units=32, n_windows=1, device="cpu")
        q = b.select_units([22])
        st = hflash.reset(q)
        z_n = StaticMPC.from_batch(q, use_dv_ff=False)
        z_p = StaticMPC.from_batch(q, use_dv_ff=False)
        z_n.reset(q.public_spec(units="normalized"))
        z_p.reset(q.public_spec(units="physical"))
        s0 = 1.0
        old_y = 0.0
        for k in range(47):
            obs_n = hflash.observe(q, st, k, units="normalized")
            obs_p = hflash.observe(q, st, k, units="physical")
            if k == 0:
                s0 = float(obs_p["cv_band"][0, 3].item())
            if k == 45:
                old_y = float(obs_p["cv_value"][0, 3].item())
                assert abs(float(obs_p["cv_band"][0, 3].item()) - s0) < 1e-6
                a_n = z_n.act(obs_n)
                a_p = z_p.act(obs_p)
                torch.testing.assert_close(a_n, a_p, atol=1e-5, rtol=1e-5)
            elif k == 46:
                cur_y = float(obs_p["cv_value"][0, 3].item())
                cur_s = float(obs_p["cv_band"][0, 3].item())
                assert abs(cur_s - s0) > 0.5
                sig_n = _extract_public_signals(obs_n, ref_zwr=z_n._zwr)
                pred = z_n._y_free[0, 1, 3] - sig_n["d_tgt"][0, 3]
                innov = sig_n["y_rel"][0, 3] - pred
                expected_innov = (cur_y - old_y) / s0
                assert expected_innov > 0.0
                assert abs(float(innov.item()) - expected_innov) < 1e-5
                a_n = z_n.act(obs_n)
                a_p = z_p.act(obs_p)
                torch.testing.assert_close(z_n._y_free[0, 0, 3], pred + z_n.bias_gain * innov, atol=1e-6, rtol=0.0)
                torch.testing.assert_close(z_n._y_free, z_p._y_free, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(a_n, a_p, atol=1e-5, rtol=1e-5)
            st, out = hflash.step(q, st, torch.zeros(1, q.nmv, dtype=q.dtype), k)
            assert not bool((out.trip | out.fail).any())

        # 2. Exact float64 normalized vs physical parity across 90 steps (including zone-width switches)
        b64 = hflash.build(8, seed=501245, dims="12x5", family="standard_v2", device="cpu", dtype=torch.float64)
        for cls in (StaticMPC, AdaptiveMPC):
            st_n = hflash.reset(b64)
            st_p = hflash.reset(b64)
            c_n = cls.from_batch(b64)
            c_p = cls.from_batch(b64)
            c_n.reset(b64.public_spec(units="normalized"))
            c_p.reset(b64.public_spec(units="physical"))
            for k in range(90):
                if k == 45:
                    # Also verify resume() retains commissioning scale0 cleanly across window boundaries
                    c_n.resume(b64.public_spec(units="normalized"))
                    c_p.resume(b64.public_spec(units="physical"))
                a_n = c_n.act(hflash.observe(b64, st_n, k, units="normalized"))
                a_p = c_p.act(hflash.observe(b64, st_p, k, units="physical"))
                torch.testing.assert_close(a_n, a_p, atol=1e-10, rtol=1e-10)
                st_n, _ = hflash.step(b64, st_n, a_n, k)
                st_p, _ = hflash.step(b64, st_p, a_p, k)

        # 3. StepTestMPC preserves consistent commissioning scale0 across GBN & StaticMPC handoff
        st_s = hflash.reset(b64)
        stm = StepTestMPC(test_steps=20, horizon=24, fir_lags=12, seed=7)
        stm.reset(b64.public_spec(units="normalized"))
        for k in range(25):
            a_s = stm.act(hflash.observe(b64, st_s, k, units="normalized"))
            assert torch.isfinite(a_s).all()
            st_s, _ = hflash.step(b64, st_s, a_s, k)
        assert stm.identified_model is not None

        # 4. ExactLinearNow uses sr.scale0 consistently when zone scale changes between relinearizations
        b_u = hflash.build(4, seed=54088700, dims="12x5", family="safety_trip_unstable", device="cpu", dtype=torch.float64)
        st_e = hflash.reset(b_u)
        ex = ExactLinearNow(horizon=40, relinearize_every=32)
        ex.reset(b_u)
        for k in range(40):
            obs_e = hflash.observe(b_u, st_e, k, units="normalized")
            a_e = ex.act(b_u, st_e, k, obs_e)
            assert torch.isfinite(a_e).all()
            st_e, _ = hflash.step(b_u, st_e, a_e, k)
    finally:
        torch.set_num_threads(prev_threads)


def test_238_plug_flow_monotone_delay_and_241_intra_step_trip() -> None:
    """#238 & #241: Opt-in plug-flow transport delay eliminates reference retreats; opt-in intra-step
    mechanistic interlock detection catches fast intra-decision surge trips without changing v1 defaults."""
    import hflash
    from hflash.core.linear_kernel import plug_flow_lag
    from hflash.core.step import observe, reset, step
    from hflash.engine.solver import Mech
    from hflash.plants.core_suite.comp import comp
    from hflash.plants.prior import build

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 1. #238: Constant-flow identity and strict non-retreating departure time on turndown reproducer
        phi_const = torch.full((4, 129), 0.73, dtype=torch.float64)
        dead_t = torch.tensor([[0.0, 5.5, 22.0, 80.0]] * 4, dtype=torch.float64)
        torch.testing.assert_close(
            plug_flow_lag(dead_t, phi_const, 128),
            (dead_t / 0.73).clamp(0.0, 128.0),
            atol=1e-12,
            rtol=1e-12,
        )

        b = build(64, seed=53816000, dims="12x5", family="turndown")
        s_pf = reset(b)
        s_inst = reset(b)
        i_u, j_cv = 26, 1
        prev_src_pf = -10**9
        prev_src_inst = -10**9
        retreats_pf = 0
        retreats_inst = 0
        for k in range(411):
            z = observe(b, s_pf, k)
            e = (z["cv_target"] - z["cv_value"]) * z["cv_is_tracked"] * z["cv_known"] / z["cv_tol"].clamp_min(1e-8)
            a = (0.015 * (z["pairing"] * e[:, :, None]).sum(1) * z["gain_sign"]).clamp(-1.0, 1.0)
            u_pf, _ = step(b, s_pf, a, k, delay_mode="plug_flow")
            p_k, t_k = b.params(b.seg_at(k), k), b.task(b.seg_at(k), k)
            g = p_k["K"][i_u, j_cv, : b.nmv].abs()
            use = (b.c["mvm"][i_u] > 0) & ((t_k["uhi"] - t_k["ulo"])[i_u] > 0.05) & (g > 0) & (g >= 0.05 * g.max())
            D = p_k["dead"][i_u, j_cv, : b.nmv][use].min().reshape(1)
            d_pf = int(plug_flow_lag(D, u_pf.phi_hist[i_u : i_u + 1], b.dmax).round().item())
            if k >= 391:
                if (k - d_pf) < prev_src_pf:
                    retreats_pf += 1
                prev_src_pf = k - d_pf
            s_pf = u_pf

            z2 = observe(b, s_inst, k)
            e2 = (z2["cv_target"] - z2["cv_value"]) * z2["cv_is_tracked"] * z2["cv_known"] / z2["cv_tol"].clamp_min(1e-8)
            a2 = (0.015 * (z2["pairing"] * e2[:, :, None]).sum(1) * z2["gain_sign"]).clamp(-1.0, 1.0)
            u_i, _ = step(b, s_inst, a2, k)
            d_i = int(round(D.item() / float(u_i.phi[i_u].item())))
            if k >= 391:
                if (k - d_i) < prev_src_inst:
                    retreats_inst += 1
                prev_src_inst = k - d_i
            s_inst = u_i

        assert retreats_inst > 0
        assert retreats_pf == 0

        # 2. #241: Fast intra-step surge trip on comp caught by trip_check='intra_step' with zero false positives
        plant = comp()
        model = Mech([plant], n=1, dtype=torch.float64)
        x, w, p = plant.nominal()
        for j_s in range(5):
            w[0, 1] = 1.9 - 0.08 * j_s
            x, _, aud = model.advance(x, w, p, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True)
            assert not bool(aud.hit.item()) and bool(aud.resolved.item())

        # Unshocked control: zero false positives
        _, _, aud_ctrl = model.advance(x.clone(), w.clone(), p, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True)
        assert not bool(aud_ctrl.hit.item()) and float(aud_ctrl.min_margin.item()) > 0.15 and bool(aud_ctrl.resolved.item())

        # Shocked trajectory (p01=0.99): endpoint v1 misses; intra_step detects crossing near ~7 ms
        w_shock = w.clone()
        w_shock[0, 3] = 0.99
        x_ep, y_ep, aud_ep = model.advance(x.clone(), w_shock, p, guard_mode="adaptive", return_y=True, trip_check="endpoint", return_trip_info=True)
        x_is, y_is, aud_is = model.advance(x.clone(), w_shock, p, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True)
        assert not bool(aud_ep.hit.item())
        assert bool(aud_is.hit.item()) and bool(aud_is.resolved.item())
        assert int(aud_is.trip_var.item()) == 2
        assert 0.004 <= float(aud_is.first_hit_t.item()) <= 0.012
        assert float(aud_is.min_margin.item()) < 0.0
        assert torch.equal(x_ep, x_is) and torch.equal(y_ep, y_is)

        # #254: narrow-trough scan (0.9915..0.9919 hit vs 0.9920 safe), low-budget unresolved, & batch isolation
        for p_hit in (0.9915, 0.9916, 0.9919):
            w_h = w.clone()
            w_h[0, 3] = p_hit
            _, _, ah = model.advance(
                x.clone(), w_h, p, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True
            )
            assert bool(ah.hit.item()) and bool(ah.resolved.item()), f"p01={p_hit} must detect hit"
            assert 0.006 <= float(ah.first_hit_t.item()) <= 0.012
        w_safe = w.clone()
        w_safe[0, 3] = 0.9920
        _, _, a_safe = model.advance(
            x.clone(), w_safe, p, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True
        )
        assert (not bool(a_safe.hit.item())) and bool(a_safe.resolved.item()) and float(a_safe.min_margin.item()) > 0.0

        # Tight substep budget must report resolved=False and record unresolved time window instead of false safe!
        _, _, a_low = model.advance(
            x.clone(), w_safe, p, guard_mode="adaptive", return_y=True,
            trip_check="intra_step", return_trip_info=True, trip_max_substeps=3,
        )
        assert (not bool(a_low.hit.item())) and (not bool(a_low.resolved.item()))
        assert a_low.unresolved_t0 is not None and a_low.unresolved_t1 is not None
        assert 0.0 <= float(a_low.unresolved_t0.item()) < float(a_low.unresolved_t1.item()) <= 1.0

        # Per-unit batch isolation: 0.9916 batched with safe 0.9920 yields bit-identical crossing time & verdict
        m2 = Mech([plant], n=2, dtype=torch.float64, pace=[1.0])
        x2, w2, p2 = x.repeat(2, 1), w.repeat(2, 1), p.repeat(2, 1)
        w2[0, 3] = 0.9916
        w2[1, 3] = 0.9920
        _, _, a_b2 = m2.advance(
            x2, w2, p2, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True
        )
        w_16 = w.clone()
        w_16[0, 3] = 0.9916
        _, _, a_16 = model.advance(
            x.clone(), w_16, p, guard_mode="adaptive", return_y=True, trip_check="intra_step", return_trip_info=True
        )
        assert bool(a_b2.hit[0].item()) is True and bool(a_b2.hit[1].item()) is False and bool(a_b2.resolved.all().item())
        assert float(a_b2.first_hit_t[0].item()) == float(a_16.first_hit_t[0].item())

        # End-to-end step(..., trip_check='intra_step') wiring on a mechanistic comp batch
        bm = hflash.build_mech(2, seed=501241, plants=("comp",), dims="12x5", device="cpu")
        st_m = reset(bm)
        z_a = torch.zeros(2, bm.nmv, dtype=bm.dtype)
        st_m1, out_m1 = step(bm, st_m, z_a, 0, guard_mode="adaptive", trip_check="intra_step")
        assert torch.isfinite(out_m1.loss).all() and st_m1.phi_hist is not None
        assert out_m1.trip_unresolved is not None and out_m1.trip_unresolved.shape == (2,)
        _, out_ep = step(bm, st_m, z_a, 0, guard_mode="adaptive", trip_check="endpoint")
        assert out_ep.trip_unresolved is None
    finally:
        torch.set_num_threads(prev_threads)


def test_266_dmc_solver_per_unit_horizon_and_move_suppression_parity():
    """#266: Batched DMCSolver with per-unit `horizon_vec` and `move_suppression` sharing the same MT grid
    must match solo single-unit DMCSolvers across actions, plans, convergence, feasibility, and retry flags."""
    from hflash.bench.suites import build_suite_batches
    from hflash.control.dmc import DMCSolver, step_responses
    from hflash.core.step import reset

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b, = build_suite_batches("synth-12x5", n_units=8, n_windows=1, seed=509266, device="cpu")
        st = reset(b)
        sr = step_responses(b, seg=0, k=0, horizon=160, state=st, apply_public_perm=False)
        B = 4
        q = b.select_units([0, 1, 2, 3])
        c = q.c
        t_task = q.task(torch.zeros(B, dtype=torch.long))
        S_sub = sr.S_pub[:B]
        integ_sub = sr.integ[:B].clone()
        integ_sub[1, 0] = True  # exercise mixed integrating + self-regulating + zone constraints
        zwr_sub = sr.zone_weight_ratio_pub[:B]

        rng = torch.Generator().manual_seed(266)
        yf_full = torch.randn(B, 160, q.ncv, generator=rng, dtype=torch.float32) * 0.4
        z_lo = (t_task["lo"] - st.target[:B]) / sr.scale0[:B].clamp_min(1e-12)
        z_hi = (t_task["hi"] - st.target[:B]) / sr.scale0[:B].clamp_min(1e-12)
        u_lo = (t_task["ulo"] - st.u[:B]) / c["slew"].clamp_min(1e-12)
        u_hi = (t_task["uhi"] - st.u[:B]) / c["slew"].clamp_min(1e-12)
        mvm = c["mvm"].clone()
        mvm[2, 0] = 0.0  # exercise stuck/disabled MV alongside active MVs

        for block_exec in ("zoh", "ramp"):
            for horizons, ms_vals in (
                ([80, 86, 93, 99], [0.9, 1.8, 2.8, 0.9]),
                ([100, 118, 137, 160], [2.8, 0.9, 1.8, 2.8]),
            ):
                P_max = max(horizons)
                slv_merged = DMCSolver(
                    S_sub[:, : P_max + 1],
                    horizon=P_max,
                    horizon_vec=torch.tensor(horizons, dtype=torch.long),
                    move_suppression=torch.tensor(ms_vals, dtype=torch.float64),
                    zone_backoff=0.2,
                    use_steady_layer=True,
                    block_execution=block_exec,
                    integ=integ_sub,
                    zone_weight_ratio=zwr_sub,
                )
                X_m = slv_merged.solve(
                    yf_full[:, :P_max],
                    y_target=torch.zeros(B, q.ncv),
                    cv_is_tracked=c["trk"],
                    cv_is_zone=c["zon"],
                    cv_priority=t_task["cvw"],
                    cv_mask=c["rowm"],
                    z_lo=z_lo,
                    z_hi=z_hi,
                    u_lo_rel=u_lo,
                    u_hi_rel=u_hi,
                    mv_mask=mvm,
                    full_plan=True,
                )
                for ui, (h_u, ms_u) in enumerate(zip(horizons, ms_vals)):
                    slv_1 = DMCSolver(
                        S_sub[ui : ui + 1, : h_u + 1],
                        horizon=h_u,
                        move_suppression=ms_u,
                        zone_backoff=0.2,
                        use_steady_layer=True,
                        block_execution=block_exec,
                        integ=integ_sub[ui : ui + 1],
                        zone_weight_ratio=zwr_sub[ui : ui + 1],
                    )
                    X_1 = slv_1.solve(
                        yf_full[ui : ui + 1, :h_u],
                        y_target=torch.zeros(1, q.ncv),
                        cv_is_tracked=c["trk"][ui : ui + 1],
                        cv_is_zone=c["zon"][ui : ui + 1],
                        cv_priority=t_task["cvw"][ui : ui + 1],
                        cv_mask=c["rowm"][ui : ui + 1],
                        z_lo=z_lo[ui : ui + 1],
                        z_hi=z_hi[ui : ui + 1],
                        u_lo_rel=u_lo[ui : ui + 1],
                        u_hi_rel=u_hi[ui : ui + 1],
                        mv_mask=mvm[ui : ui + 1],
                        full_plan=True,
                    )
                    assert float((X_m[ui] - X_1[0]).abs().max().item()) < 1e-5
                    assert bool(slv_merged.last_steady_converged[ui]) == bool(slv_1.last_steady_converged[0])
                    assert bool(slv_merged.last_qp_converged[ui]) == bool(slv_1.last_qp_converged[0])
                    assert bool(slv_merged.last_feasible[ui]) == bool(slv_1.last_feasible[0])
                    assert int(slv_merged.last_action_source[ui]) == int(slv_1.last_action_source[0])

                # Batch permutation invariance inside merged solver
                perm = [2, 0, 3, 1]
                slv_p = DMCSolver(
                    S_sub[perm, : P_max + 1],
                    horizon=P_max,
                    horizon_vec=torch.tensor([horizons[i] for i in perm], dtype=torch.long),
                    move_suppression=torch.tensor([ms_vals[i] for i in perm], dtype=torch.float64),
                    zone_backoff=0.2,
                    use_steady_layer=True,
                    block_execution=block_exec,
                    integ=integ_sub[perm],
                    zone_weight_ratio=zwr_sub[perm],
                )
                X_p = slv_p.solve(
                    yf_full[perm, :P_max],
                    y_target=torch.zeros(B, q.ncv),
                    cv_is_tracked=c["trk"][perm],
                    cv_is_zone=c["zon"][perm],
                    cv_priority=t_task["cvw"][perm],
                    cv_mask=c["rowm"][perm],
                    z_lo=z_lo[perm],
                    z_hi=z_hi[perm],
                    u_lo_rel=u_lo[perm],
                    u_hi_rel=u_hi[perm],
                    mv_mask=mvm[perm],
                    full_plan=True,
                )
                assert float((X_m[perm] - X_p).abs().max().item()) < 1e-5

        # Guard: mixing distinct MT grids (e.g., 80 < 100 and 120 >= 100) MUST raise ValueError!
        with pytest.raises(ValueError, match="move grid"):
            DMCSolver(
                S_sub[:2, :121],
                horizon=120,
                horizon_vec=torch.tensor([80, 120], dtype=torch.long),
            )
    finally:
        torch.set_num_threads(prev_threads)


def test_dmc_blocking_bound_no_zeno_stall_and_huber_semismooth_newton_convergence():
    """Regression for Hflash CI Linux Py3.12 failure:
    1) Ill-conditioned steady-layer faces must hit the first blocking box bound directly via
       `alpha_box` without geometric-halving Zeno stalls (stable across ±1e-7 perturbations).
    2) Dynamic QP Huber zone tails must converge via exact semismooth Newton curvature rather
       than slow linear IRLS iterations, preserving exact KKT optimality and batch isolation.
    """
    # 1. Near-rank-1 ill-conditioned steady problem matching shift-12x5 unit 20 geometry (cond ~ 7e5)
    G_base = torch.tensor(
        [
            [8.1085, 1.3944, 1.4202, 16.4310, 5.4477],
            [5.4960, 0.9460, 0.9132, 11.7760, 3.6512],
            [2.3382, 0.4254, 0.4390, 5.2957, 1.6419],
            [15.8790, 2.7332, 2.7818, 34.0220, 10.0950],
            [5.4707, 0.8911, 0.9589, 11.7280, 3.6784],
            [-0.079558, -0.024391, 0.0, 0.0, 0.17021],
            [0.025797, 0.029785, -0.0068467, 0.0, 0.11264],
        ],
        dtype=torch.float64,
    )
    yf_base = torch.tensor([14.5, 9.8, 4.3, 28.6, 9.9, 0.35, -0.45], dtype=torch.float64)
    trk = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    zon = 1.0 - trk
    o_cv = torch.ones(1, 7, dtype=torch.float64)
    o_mv = torch.ones(1, 5, dtype=torch.float64)
    lo_u = torch.tensor([[-2.50815, -29.7733, -22.96101, -4.64849, -10.76915]], dtype=torch.float64)
    hi_u = torch.tensor([[5.54518, 8.00292, 18.94067, 1.53406, 7.74767]], dtype=torch.float64)
    z_lo = torch.full((1, 7), -0.25, dtype=torch.float64)
    z_hi = torch.full((1, 7), 0.25, dtype=torch.float64)

    for eps in (0.0, 1e-7, -1e-7, 1e-6, -1e-6):
        S = torch.zeros(1, 3, 7, 5, dtype=torch.float64)
        S[:, 1:] = G_base * (1.0 + eps)
        sol = DMCSolver(S, horizon=2, zone_backoff=0.0, steady_iters=6, steady_retry_iters=18, on_unconverged="raise")
        yf = yf_base.view(1, 1, 7).expand(1, 2, 7).clone()
        sol._steady_targets(yf, 0.0 * o_cv, trk, zon, o_cv, o_cv, z_lo, z_hi, lo_u, hi_u, o_mv)
        assert bool(sol.last_steady_converged.all())
        assert int(sol.last_steady_iters.max().item()) <= 8
        assert float(sol.last_steady_kkt_residual.max().item()) < 1e-9

    # 2. Dynamic QP deep in Huber linear tail: exact semismooth Newton converges rapidly (< 8 iters) & batch-isolated
    H = 12
    S_hub = torch.zeros(2, H + 1, 3, 2, dtype=torch.float64)
    G_hub = torch.tensor([[1.8, -0.9], [0.6, 1.4], [-2.5, 1.9]], dtype=torch.float64)
    for t in range(1, H + 1):
        S_hub[:, t] = G_hub * (1.0 - 0.55 ** t)
    yf_hub = torch.stack(
        [
            torch.tensor([[2.0, -1.5, 45.0]], dtype=torch.float64).expand(H, 3),
            torch.tensor([[0.1, -0.2, 0.0]], dtype=torch.float64).expand(H, 3),
        ],
        dim=0,
    )
    trk_h = torch.tensor([[1.0, 1.0, 0.0]] * 2, dtype=torch.float64)
    zon_h = 1.0 - trk_h
    o3 = torch.ones(2, 3, dtype=torch.float64)
    o2 = torch.ones(2, 2, dtype=torch.float64)
    sol_b = DMCSolver(
        S_hub, horizon=H, use_steady_layer=False, zone_backoff=0.0, huber_delta=3.0, qp_iters=8, qp_retry_iters=16, on_unconverged="raise"
    )
    u_b = sol_b.solve(
        yf_hub,
        y_target=0.0 * o3,
        cv_is_tracked=trk_h,
        cv_is_zone=zon_h,
        cv_priority=o3,
        cv_mask=o3,
        z_lo=-1.0 * o3,
        z_hi=1.0 * o3,
        u_lo_rel=-6.0 * o2,
        u_hi_rel=6.0 * o2,
        mv_mask=o2,
    )
    assert bool(sol_b.last_qp_converged.all())
    assert int(sol_b.last_qp_iters.max().item()) <= 8
    assert float(sol_b.last_qp_kkt_residual.max().item()) < 1e-9

    sol_0 = DMCSolver(
        S_hub[:1], horizon=H, use_steady_layer=False, zone_backoff=0.0, huber_delta=3.0, qp_iters=8, qp_retry_iters=16, on_unconverged="raise"
    )
    u_0 = sol_0.solve(
        yf_hub[:1],
        y_target=0.0 * o3[:1],
        cv_is_tracked=trk_h[:1],
        cv_is_zone=zon_h[:1],
        cv_priority=o3[:1],
        cv_mask=o3[:1],
        z_lo=-1.0 * o3[:1],
        z_hi=1.0 * o3[:1],
        u_lo_rel=-6.0 * o2[:1],
        u_hi_rel=6.0 * o2[:1],
        mv_mask=o2[:1],
    )
    assert float((u_b[0] - u_0[0]).abs().max().item()) < 1e-12
