"""Regression tests for Issue #352 (freeze/scale/dt moment boundaries) and Issue #349 Comment 2 (D_xy + dual-witness interval)."""
from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
import torch

from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    evaluate_directional_certificate,
    evaluate_scalar_directional_interval,
    init_phys_second_moment_cache,
    transform_phys_second_moments,
    update_phys_second_moment_step,
)
from hflash.protocol.obs import build_obs


def _make_small_net(seed: int = 349) -> AIOM3Net:
    torch.manual_seed(seed)
    return AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True,
    ).eval()


def test_352_verbatim_four_boundary_cases():
    """Verify all 4 verbatim #352 scenarios (plain, freeze gap, MV scale change, CV scale change)."""
    torch.set_num_threads(1)
    net = _make_small_net(349)
    one = torch.ones(1, 1)
    zero = one * 0.0

    def run(case: str, clear: bool = False):
        mode = "physical" if case in ("gap", "plain") else "normalized"
        ctl = AIOM3Controller(
            net, device=torch.device("cpu"), amp=False,
            track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1,
        )
        ctl.reset(SimpleNamespace(units=mode))
        tape = [0.0, 0.25, 0.125] if case in ("gap", "plain") else [0.0, 0.25, 0.25, 0.0]
        rows = []
        xscale = 1.0
        yscale = 1.0
        for t, y in enumerate(tape):
            p = tape[max(0, t - 1)]
            xscale = 0.5 if (case == "input" and t >= 2) else 1.0
            yscale = 0.5 if (case == "output" and t >= 2) else 1.0
            o = build_obs(
                y=y * one, prev_y=p * one, target=zero, prev_target=zero,
                lo=-one, hi=one, scale=yscale * one, tol=one,
                cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
                cv_known=one, cv_age=zero, cv_priority=one,
                u=y * one, prev_u=p * one, u_lo=-one * xscale, u_hi=one * xscale, slew=one / 2,
                mv_mask=one, pairing=one[:, :, None], gain_sign=one, dt=one[:, 0], units=mode,
                mv_achieved=y * one, mv_prev_achieved=p * one, mv_sat=zero, mv_confirmed=one,
                mv_ach_known=one, mv_prev_ach_known=one if t else zero,
            )
            ctl.freeze_belief(case == "gap" and t == 1)
            if clear and t == 2:
                ctl.clear_phys_moments()
            ctl.act(o)
            m = ctl.get_phys_moments()
            assert m is not None
            rows.append((
                int(m.prev_frame.item()),
                float(m.n_xy_rows.item()),
                float(m.C_xy.item()),
                float(m.B_xy.item()),
                float(m.D_xy.item()),
            ))
        m = ctl.get_phys_moments()
        assert m is not None
        z = one.double() / m.C_xy[:, 0, :].clamp_min(1e-12)
        e = evaluate_directional_certificate(m.C_xy, m.B_xy, m.B_xy * 0.0, one, z, rho=2.0, sigma=0.0)
        return {
            "rows": rows,
            "true": xscale / yscale,
            "est": float(e["Hv_hat"].item()),
            "rad": float(e["err_bound"].item()),
            "contracts": bool(e["can_contract"].item()),
            "ctl": ctl,
            "m": m,
        }

    # 1. Plain continuous physical stream: exact 5/64, 5/64 -> gain +1, radius 0
    r_plain = run("plain")
    assert abs(r_plain["rows"][-1][2] - 5.0 / 64.0) < 1e-12
    assert abs(r_plain["rows"][-1][3] - 5.0 / 64.0) < 1e-12
    assert abs(r_plain["rows"][-1][4] - 5.0 / 64.0) < 1e-12
    assert abs(r_plain["est"] - 1.0) < 1e-12
    assert r_plain["rad"] < 1e-12
    assert r_plain["contracts"] is True

    # 2. Freeze gap at t=1: MUST NOT pair dx(t=2) with y(t=2)-y(t=0) (no false -1 gain / 0 radius!).
    # Reports no paired evidence at t=2 (radius returns to prior 2.0), then recovers +1.0 on t=3.
    for clear_flag in (False, True):
        r_gap = run("gap", clear=clear_flag)
        assert r_gap["rows"][-1][1] == 0.0
        assert r_gap["rows"][-1][2] == 0.0
        assert r_gap["rows"][-1][3] == 0.0
        assert abs(r_gap["rad"] - 2.0) < 1e-12
        assert r_gap["contracts"] is False
        # One continuous unfrozen step after re-anchor cleanly recovers true gain +1.0 with radius 0
        o3 = build_obs(
            y=0.375 * one, prev_y=0.125 * one, target=zero, prev_target=zero,
            lo=-one, hi=one, scale=one, tol=one,
            cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
            cv_known=one, cv_age=zero, cv_priority=one,
            u=0.375 * one, prev_u=0.125 * one, u_lo=-one, u_hi=one, slew=one / 2,
            mv_mask=one, pairing=one[:, :, None], gain_sign=one, dt=one[:, 0], units="physical",
            mv_achieved=0.375 * one, mv_prev_achieved=0.125 * one, mv_sat=zero, mv_confirmed=one,
            mv_ach_known=one, mv_prev_ach_known=one,
        )
        r_gap["ctl"].act(o3)
        m3 = r_gap["ctl"].get_phys_moments()
        assert m3 is not None and float(m3.n_xy_rows.item()) == 1.0
        z3 = one.double() / m3.C_xy[:, 0, :].clamp_min(1e-12)
        e3 = evaluate_directional_certificate(m3.C_xy, m3.B_xy, m3.B_xy * 0.0, one, z3, rho=2.0, sigma=0.0)
        assert abs(float(e3["Hv_hat"].item()) - 1.0) < 1e-12
        assert float(e3["err_bound"].item()) < 1e-12
        assert bool(e3["can_contract"].item()) is True

    # 3. Normalized MV range halved at t=2: auto-clears stale frame-0 moments, recovers exact 0.5
    r_in_auto = run("input", clear=False)
    r_in_clr = run("input", clear=True)
    for r in (r_in_auto, r_in_clr):
        assert r["rows"][2][1] == 0.0 and r["rows"][2][2] == 0.0
        assert r["rows"][3][1] == 1.0
        assert abs(r["rows"][3][2] - 0.25) < 1e-12
        assert abs(r["rows"][3][3] - 0.125) < 1e-12
        assert abs(r["est"] - 0.5) < 1e-12
        assert r["rad"] < 1e-12
        assert r["contracts"] is True

    # 4. Normalized CV scale halved at t=2: auto-clears stale frame-0 paired moments, recovers exact 2.0
    r_out_auto = run("output", clear=False)
    r_out_clr = run("output", clear=True)
    for r in (r_out_auto, r_out_clr):
        assert r["rows"][2][0] == 1 and r["rows"][2][1] == 0.0 and r["rows"][2][2] == 0.0
        assert r["rows"][3][1] == 1.0
        assert abs(r["rows"][3][2] - 0.0625) < 1e-12
        assert abs(r["rows"][3][3] - 0.125) < 1e-12
        assert abs(r["rows"][3][4] - 0.25) < 1e-12
        assert abs(r["est"] - 2.0) < 1e-12
        assert r["rad"] < 1e-12
        assert r["contracts"] is True


def test_352_multilag_fir_freeze_and_snapshot_vs_clear_semantics():
    """Multi-lag FIR (L=3) must never splice lags across freeze, while snapshot/restore preserves continuity."""
    torch.set_num_threads(1)
    B, ncv, nmv, L = 1, 2, 2, 3
    rng = torch.Generator().manual_seed(3521)
    H = torch.randn((ncv, nmv * L), generator=rng, dtype=torch.float64) * 0.4
    cm = torch.ones((B, ncv))
    mm = torch.ones((B, nmv))
    zero_age = torch.zeros((B, ncv))

    # Generate 10-step true FIR trajectory y_t = y_{t-1} + sum_{l=0}^{L-1} H_l dx_{t-l}
    dx_seq = [torch.zeros((B, nmv), dtype=torch.float64)] + [
        torch.randn((B, nmv), generator=rng, dtype=torch.float64) * 0.3 for _ in range(10)
    ]
    y_seq = [torch.zeros((B, ncv), dtype=torch.float64)]
    for t in range(1, 11):
        phi_t = torch.cat([dx_seq[max(0, t - lag)] for lag in range(L)], dim=-1)
        y_seq.append(y_seq[-1] + phi_t @ H.T)

    # Run with freeze at t=4 (after t=3 already logged 1 valid L=3 row from t=1,2,3)
    cache = init_phys_second_moment_cache(B, ncv, nmv, fir_lags=L, decay=1.0)
    snap_t3 = None
    for t in range(11):
        cache = update_phys_second_moment_step(
            cache,
            dx_real=dx_seq[t],
            dx_valid=torch.ones((B, nmv)) if t >= 1 else torch.zeros((B, nmv)),
            mv_mask=mm,
            y_meas=y_seq[t],
            cv_known=cm,
            cv_age_steps=zero_age,
            cv_mask=cm,
            freeze=(t == 4),
        )
        if t == 3:
            assert float(cache.n_xy_rows.item()) == 1.0
            snap_t3 = cache.clone()
        elif t == 4:
            # Freeze preserves pre-freeze moments but breaks endpoints & FIR validity
            assert torch.equal(cache.C_xy, snap_t3.C_xy)
            assert torch.equal(cache.B_xy, snap_t3.B_xy)
            assert torch.equal(cache.D_xy, snap_t3.D_xy)
            assert not bool(cache.prev_y_valid.any().item())
            assert not bool(cache.fir_valid.any().item())
            assert bool(cache.gap_open.all().item())
        elif t in (5, 6, 7):
            # t=5 re-anchors (dx_5 crosses frozen t=4); t=6 fills lag 0; t=7 fills lags 0,1 -> still < L=3!
            assert float(cache.n_xy_rows.item()) == 1.0
        elif t == 8:
            # t=6,7,8 are 3 continuous post-freeze steps -> clean second row!
            assert float(cache.n_xy_rows.item()) == 2.0

    # Exact algebraic identities B_xy == H @ C_xy and D_xy == H @ C_xy @ H^T prove ZERO spliced lags!
    assert float(cache.n_xy_rows.item()) == 4.0  # t=3, 8, 9, 10
    assert torch.allclose(cache.B_xy[0], H @ cache.C_xy[0], atol=1e-11)
    assert torch.allclose(cache.D_xy[0], H @ cache.C_xy[0] @ H.T, atol=1e-11)

    # Snapshot/restore distinction vs freeze/clear on controller
    net = _make_small_net(3522)
    ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=True, phys_fir_lags=1)
    ctl.reset(SimpleNamespace(units="physical"))
    one = torch.ones(1, 1)
    zero = one * 0.0
    for t, (y, p) in enumerate([(0.0, 0.0), (0.25, 0.0)]):
        o = build_obs(
            y=y * one, prev_y=p * one, target=zero, prev_target=zero,
            lo=-one, hi=one, scale=one, tol=one,
            cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
            cv_known=one, cv_age=zero, cv_priority=one,
            u=y * one, prev_u=p * one, u_lo=-one, u_hi=one, slew=one / 2,
            mv_mask=one, pairing=one[:, :, None], gain_sign=one, dt=one[:, 0], units="physical",
            mv_achieved=y * one, mv_prev_achieved=p * one, mv_sat=zero, mv_confirmed=one,
            mv_ach_known=one, mv_prev_ach_known=one if t else zero,
        )
        ctl.act(o)
    snap = ctl.snapshot_state()
    m_before = ctl.get_phys_moments()
    assert m_before is not None and float(m_before.n_xy_rows.item()) == 1.0

    # Clear wipes moments and increments coord_epoch
    ctl.clear_phys_moments()
    m_clr = ctl.get_phys_moments()
    assert m_clr is not None and float(m_clr.n_xy_rows.item()) == 0.0
    assert int(m_clr.coord_epoch.item()) == int(m_before.coord_epoch.item()) + 1

    # Restore recovers exact pre-clear moments and continuous endpoints
    ctl.restore_state(snap)
    m_rest = ctl.get_phys_moments()
    assert m_rest is not None
    assert torch.equal(m_rest.C_xy, m_before.C_xy)
    assert torch.equal(m_rest.prev_y, m_before.prev_y)
    assert torch.equal(m_rest.coord_epoch, m_before.coord_epoch)


def test_352_batched_per_unit_isolation_mv_cv_scale_and_dt():
    """Changing MV scale, CV scale, or dt on unit 0 ONLY must cause strictly 0.0 drift on untouched unit 1."""
    torch.set_num_threads(1)
    net = _make_small_net(3523)

    def run_batch(mutate_unit0: str):
        mode = "physical" if mutate_unit0 == "dt" else "normalized"
        ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=True, phys_decay=1.0)
        ctl.reset(SimpleNamespace(units=mode))
        one = torch.ones((2, 1))
        zero = torch.zeros((2, 1))
        tape = [0.0, 0.25, 0.25, 0.0]
        for t, y in enumerate(tape):
            p = tape[max(0, t - 1)]
            xscale = torch.tensor([[0.5 if (mutate_unit0 == "mv" and t >= 2) else 1.0], [1.0]])
            yscale = torch.tensor([[0.5 if (mutate_unit0 == "cv" and t >= 2) else 1.0], [1.0]])
            dt_v = torch.tensor([2.0 if (mutate_unit0 == "dt" and t >= 2) else 1.0, 1.0])
            o = build_obs(
                y=y * one, prev_y=p * one, target=zero, prev_target=zero,
                lo=-one, hi=one, scale=yscale, tol=one,
                cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
                cv_known=one, cv_age=zero, cv_priority=one,
                u=y * one, prev_u=p * one, u_lo=-xscale, u_hi=xscale, slew=0.5 * one,
                mv_mask=one, pairing=one[:, :, None], gain_sign=one, dt=dt_v, units=mode,
                mv_achieved=y * one, mv_prev_achieved=p * one, mv_sat=zero, mv_confirmed=one,
                mv_ach_known=one, mv_prev_ach_known=one if t else zero,
            )
            ctl.act(o)
        m = ctl.get_phys_moments()
        assert m is not None
        return m

    m_ctrl_norm = run_batch("none")
    m_mv = run_batch("mv")
    m_cv = run_batch("cv")
    m_dt = run_batch("dt")
    m_ctrl_phys = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=True, phys_decay=1.0)
    m_ctrl_phys.reset(SimpleNamespace(units="physical"))
    one = torch.ones((2, 1))
    zero = torch.zeros((2, 1))
    tape = [0.0, 0.25, 0.25, 0.0]
    for t, y in enumerate(tape):
        p = tape[max(0, t - 1)]
        o = build_obs(
            y=y * one, prev_y=p * one, target=zero, prev_target=zero,
            lo=-one, hi=one, scale=one, tol=one,
            cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
            cv_known=one, cv_age=zero, cv_priority=one,
            u=y * one, prev_u=p * one, u_lo=-one, u_hi=one, slew=0.5 * one,
            mv_mask=one, pairing=one[:, :, None], gain_sign=one, dt=torch.ones(2), units="physical",
            mv_achieved=y * one, mv_prev_achieved=p * one, mv_sat=zero, mv_confirmed=one,
            mv_ach_known=one, mv_prev_ach_known=one if t else zero,
        )
        m_ctrl_phys.act(o)
    m_p = m_ctrl_phys.get_phys_moments()
    assert m_p is not None

    # Unit 1 must be BIT-EXACT identical to untouched control in all three mutations!
    for mutated, ref in ((m_mv, m_ctrl_norm), (m_cv, m_ctrl_norm), (m_dt, m_p)):
        assert torch.equal(mutated.C_x[1], ref.C_x[1])
        assert torch.equal(mutated.C_xy[1], ref.C_xy[1])
        assert torch.equal(mutated.B_xy[1], ref.B_xy[1])
        assert torch.equal(mutated.D_xy[1], ref.D_xy[1])
        assert torch.equal(mutated.n_x_rows[1], ref.n_x_rows[1])
        assert torch.equal(mutated.n_xy_rows[1], ref.n_xy_rows[1])
        assert int(mutated.coord_epoch[1].item()) == 0
        assert int(mutated.coord_epoch[0].item()) == 1
        assert float(mutated.n_xy_rows[0].item()) == 1.0
        assert float(mutated.n_xy_rows[1].item()) == 3.0

    # Unit 0 recovers exact slopes in its new coordinate frame
    assert abs(float((m_mv.B_xy[0, 0, 0] / m_mv.C_xy[0, 0, 0]).item()) - 0.5) < 1e-12
    assert abs(float((m_cv.B_xy[0, 0, 0] / m_cv.C_xy[0, 0, 0]).item()) - 2.0) < 1e-12
    assert abs(float((m_dt.B_xy[0, 0, 0] / m_dt.C_xy[0, 0, 0]).item()) - 1.0) < 1e-12


def test_352_verified_basis_transform_preserves_fir_and_moments():
    """Verified exact basis change (D_in, E_out) transforms C, B, D_xy, fir_ring, prev_y seamlessly."""
    torch.set_num_threads(1)
    B, ncv, nmv, L = 2, 3, 2, 2
    rng = torch.Generator().manual_seed(3524)
    H_old = torch.randn((ncv, nmv * L), generator=rng, dtype=torch.float64) * 0.3
    D_in = torch.tensor([[2.0, 0.3], [-0.2, 0.5]], dtype=torch.float64)
    E_out = torch.tensor([[1.5, -0.1, 0.2], [0.0, 0.7, 0.1], [0.3, -0.2, 2.0]], dtype=torch.float64)
    D_blk = torch.block_diag(D_in, D_in)
    H_new = E_out @ H_old @ torch.linalg.inv(D_blk)

    cache = init_phys_second_moment_cache(B, ncv, nmv, fir_lags=L, decay=0.95)
    cm = torch.ones((B, ncv))
    mm = torch.ones((B, nmv))
    zero_age = torch.zeros((B, ncv))
    dx_old_hist = [torch.zeros((B, nmv), dtype=torch.float64)]
    y_old = torch.zeros((B, ncv), dtype=torch.float64)

    # First 5 steps in old basis (frame 0)
    for t in range(5):
        if t >= 1:
            dx_t = torch.randn((B, nmv), generator=rng, dtype=torch.float64) * 0.25
            dx_old_hist.append(dx_t)
            phi_t = torch.cat([dx_old_hist[max(0, t - lag)] for lag in range(L)], dim=-1)
            y_old = y_old + phi_t @ H_old.T
        cache = update_phys_second_moment_step(
            cache,
            dx_real=dx_old_hist[-1],
            dx_valid=torch.ones((B, nmv)) if t >= 1 else torch.zeros((B, nmv)),
            mv_mask=mm,
            y_meas=y_old,
            cv_known=cm,
            cv_age_steps=zero_age,
            cv_mask=cm,
            cv_frame_id=torch.zeros((B, ncv), dtype=torch.long),
            mv_frame_id=torch.zeros((B, nmv), dtype=torch.long),
        )

    # Apply exact verified coordinate transform into frame 1
    cache_t = transform_phys_second_moments(
        cache,
        D_in=D_in,
        E_out=E_out,
        new_mv_frame_id=torch.ones((B, nmv), dtype=torch.long),
        new_cv_frame_id=torch.ones((B, ncv), dtype=torch.long),
    )
    assert torch.allclose(cache_t.B_xy, torch.matmul(H_new[None], cache_t.C_xy), atol=1e-11)
    assert torch.allclose(cache_t.D_xy, torch.matmul(torch.matmul(H_new[None], cache_t.C_xy), H_new.T[None]), atol=1e-11)

    # Continue stepping in new basis (frame 1): old FIR lags and prev_y carry forward seamlessly!
    y_new = y_old @ E_out.T
    for t in range(5, 8):
        dx_old_t = torch.randn((B, nmv), generator=rng, dtype=torch.float64) * 0.25
        dx_old_hist.append(dx_old_t)
        dx_new_t = dx_old_t @ D_in.T
        phi_old_t = torch.cat([dx_old_hist[t - lag] for lag in range(L)], dim=-1)
        y_new = y_new + (phi_old_t @ H_old.T) @ E_out.T
        cache_t = update_phys_second_moment_step(
            cache_t,
            dx_real=dx_new_t,
            dx_valid=torch.ones((B, nmv)),
            mv_mask=mm,
            y_meas=y_new,
            cv_known=cm,
            cv_age_steps=zero_age,
            cv_mask=cm,
            cv_frame_id=torch.ones((B, ncv), dtype=torch.long),
            mv_frame_id=torch.ones((B, nmv), dtype=torch.long),
        )
    assert float(cache_t.n_xy_rows[0].item()) > float(cache.n_xy_rows[0].item())
    assert torch.allclose(cache_t.B_xy, torch.matmul(H_new[None], cache_t.C_xy), atol=1e-11)
    assert torch.allclose(cache_t.D_xy, torch.matmul(torch.matmul(H_new[None], cache_t.C_xy), H_new.T[None]), atol=1e-11)


def test_349_comment2_dxy_distinguishes_quiet_vs_oscillating_and_tight_interval():
    """Verbatim #349 comment 2: D_xy separates quiet vs oscillating records and certifies [1/8, 7/8] & profit 17/200."""
    torch.set_num_threads(1)
    one = torch.ones(2, 1, dtype=torch.float64)
    zero = one * 0.0
    s = init_phys_second_moment_cache(2, 1, 1, decay=1.0, fir_lags=1)
    for k, delta in enumerate((0.0, 0.0, 0.25, 0.0, 0.25, 0.0, 0.0)):
        y = zero if k == 0 else torch.tensor([[0.5], [0.5 + delta]], dtype=torch.float64)
        s = update_phys_second_moment_step(
            s,
            dx_real=one if k == 1 else zero,
            dx_valid=one if k else zero,
            mv_mask=one,
            y_meas=y,
            cv_known=one,
            cv_age_steps=zero,
            cv_mask=one,
            cv_frame_id=zero.long(),
        )

    # C_xy, B_xy, n_xy_rows are identical across quiet (row 0) and oscillating (row 1),
    # while D_xy strictly separates them (1/4 vs 1/2)!
    assert torch.equal(s.C_xy[0], s.C_xy[1]) and abs(float(s.C_xy[0, 0, 0].item()) - 1.0) < 1e-15
    assert torch.equal(s.B_xy[0], s.B_xy[1]) and abs(float(s.B_xy[0, 0, 0].item()) - 0.5) < 1e-15
    assert torch.equal(s.n_xy_rows[0], s.n_xy_rows[1]) and float(s.n_xy_rows[0].item()) == 6.0
    assert abs(float(s.D_xy[0, 0, 0].item()) - 0.25) < 1e-15
    assert abs(float(s.D_xy[1, 0, 0].item()) - 0.50) < 1e-15

    # Baseline b=0 reproduces [-1/8, 1] on BOTH records (cannot certify positive profit at cost 1/25)
    b0 = evaluate_scalar_directional_interval(
        s.C_xy, s.B_xy, s.D_xy, zero[:, :, None], one, one,
        a_hi=one, b_hi=0.0, rho=1.0, sigma=0.625,
    )
    assert bool(b0["valid"].all().item()) is True
    assert torch.allclose(b0["lo"], torch.full((2,), -0.125, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(b0["hi"], torch.full((2,), 1.0, dtype=torch.float64), atol=1e-12)

    # Dual witness (a, b) with a_hi = 1 + 4/3 = 7/3, a_lo = -1 + 4/3 = 1/3, b = -8/3 on oscillating record (row 1)
    # recovers exact [1/8, 7/8] and worst-case net profit 1/8 - 1/25 = 17/200!
    a_hi = torch.tensor([[7.0 / 3.0]], dtype=torch.float64)
    a_lo = torch.tensor([[1.0 / 3.0]], dtype=torch.float64)
    b_val = -8.0 / 3.0
    tight = evaluate_scalar_directional_interval(
        s.C_xy[1:2], s.B_xy[1:2], s.D_xy[1:2], zero[1:2, :, None], one[1:2], one[1:2],
        a_hi=a_hi, b_hi=b_val, a_lo=a_lo, b_lo=b_val,
        rho=1.0, sigma=0.625,
        expected_epoch=s.coord_epoch[1:2], actual_epoch=s.coord_epoch[1:2],
    )
    assert bool(tight["valid"].item()) is True
    assert bool(tight["can_contract"].item()) is True
    assert abs(float(tight["lo"].item()) - float(Fraction(1, 8))) < 1e-11
    assert abs(float(tight["hi"].item()) - float(Fraction(7, 8))) < 1e-11
    worst_net_profit = float(tight["lo"].item()) - float(Fraction(1, 25))
    assert abs(worst_net_profit - float(Fraction(17, 200))) < 1e-11


def test_349_comment2_mimo_interval_soundness_and_safety_fallbacks():
    """Verify MIMO bounded-noise soundness of evaluate_scalar_directional_interval plus empty/epoch/numerical fallbacks."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(3499)
    ncv, p, N_obs = 4, 5, 20
    A = torch.randn((ncv, p), generator=rng, dtype=torch.float64) * 0.3
    dH = torch.randn((ncv, p), generator=rng, dtype=torch.float64)
    rho = 0.6
    dH = dH * (rho * 0.85 / float(torch.linalg.matrix_norm(dH, ord=2).item()))
    H = A + dH

    X = torch.randn((N_obs, p), generator=rng, dtype=torch.float64) * 0.4
    W = torch.linspace(0.5, 1.5, N_obs, dtype=torch.float64)
    N_raw = torch.randn((N_obs, ncv), generator=rng, dtype=torch.float64)
    sigma = 0.25
    N = N_raw * (sigma * 0.90 / float(torch.linalg.matrix_norm(torch.sqrt(W)[:, None] * N_raw, ord=2).item()))
    Y = X @ H.T + N

    C = X.T @ (W[:, None] * X)
    B = Y.T @ (W[:, None] * X)
    D = Y.T @ (W[:, None] * Y)

    for _ in range(12):
        q = torch.randn(ncv, generator=rng, dtype=torch.float64)
        v = torch.randn(p, generator=rng, dtype=torch.float64)
        true_val = float((q @ H @ v).item())
        a_hi = torch.randn(p, generator=rng, dtype=torch.float64) * 0.5
        a_lo = torch.randn(p, generator=rng, dtype=torch.float64) * 0.5
        b_hi = float(torch.randn((), generator=rng, dtype=torch.float64).item()) * 0.5
        b_lo = float(torch.randn((), generator=rng, dtype=torch.float64).item()) * 0.5
        res = evaluate_scalar_directional_interval(
            C, B, D, A, q, v, a_hi=a_hi, b_hi=b_hi, a_lo=a_lo, b_lo=b_lo, rho=rho, sigma=sigma,
        )
        assert bool(res["valid"].item()) is True
        assert float(res["lo"].item()) <= true_val + 1e-11
        assert true_val <= float(res["hi"].item()) + 1e-11

    # Fallback 1: Epoch mismatch forces valid=False and safe prior interval
    q = torch.ones(ncv, dtype=torch.float64) / (ncv ** 0.5)
    v = torch.ones(p, dtype=torch.float64)
    res_ep = evaluate_scalar_directional_interval(
        C, B, D, A, q, v, a_hi=torch.zeros(p, dtype=torch.float64), b_hi=0.0,
        rho=rho, sigma=sigma, expected_epoch=0, actual_epoch=1,
    )
    assert bool(res_ep["valid"].item()) is False
    assert bool(res_ep["epoch_mismatch"].item()) is True
    assert torch.equal(res_ep["lo"], res_ep["prior_lo"])
    assert torch.equal(res_ep["hi"], res_ep["prior_hi"])

    # Fallback 2: Violated noise assumption causing empty interval -> valid=False, wide prior fallback
    C1 = torch.ones((1, 1), dtype=torch.float64)
    B1 = torch.tensor([[0.5]], dtype=torch.float64)
    D1 = torch.tensor([[0.5]], dtype=torch.float64)
    A1 = torch.zeros((1, 1), dtype=torch.float64)
    q1 = torch.ones(1, dtype=torch.float64)
    v1 = torch.ones(1, dtype=torch.float64)
    # With true residual energy >= 1/4, claiming sigma = 0.01 yields impossible empty interval
    res_empty = evaluate_scalar_directional_interval(
        C1, B1, D1, A1, q1, v1,
        a_hi=torch.tensor([7.0 / 3.0], dtype=torch.float64), b_hi=-8.0 / 3.0,
        a_lo=torch.tensor([1.0 / 3.0], dtype=torch.float64), b_lo=-8.0 / 3.0,
        rho=1.0, sigma=0.01,
    )
    assert bool(res_empty["valid"].item()) is False
    assert bool(res_empty["empty_interval"].item()) is True
    assert torch.equal(res_empty["lo"], res_empty["prior_lo"])
    assert torch.equal(res_empty["hi"], res_empty["prior_hi"])

    # Fallback 3: Corrupted non-PSD D_xy (f < 0) triggers numerical_fallback -> valid=False, wide prior fallback
    res_neg = evaluate_scalar_directional_interval(
        C1, B1, -torch.ones((1, 1), dtype=torch.float64), A1, q1, v1,
        a_hi=torch.ones(1, dtype=torch.float64), b_hi=-1.0, rho=1.0, sigma=0.5,
    )
    assert bool(res_neg["valid"].item()) is False
    assert bool(res_neg["numerical_fallback"].item()) is True
    assert torch.equal(res_neg["lo"], res_neg["prior_lo"])
    assert torch.equal(res_neg["hi"], res_neg["prior_hi"])


def test_352_default_controller_zero_overhead_and_bitwise_identical():
    """Default track_phys_moments=False keeps actions bit-identical and allocates zero phys-moment state."""
    torch.set_num_threads(1)
    net = _make_small_net(3525)
    c0 = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=False)
    c1 = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=True)
    c0.reset(SimpleNamespace(units="normalized"))
    c1.reset(SimpleNamespace(units="normalized"))
    one = torch.ones((1, 2))
    zero = torch.zeros((1, 2))
    for t in range(4):
        xscale = 0.5 if t >= 2 else 1.0
        o = build_obs(
            y=0.1 * t * one, prev_y=0.1 * max(0, t - 1) * one, target=zero, prev_target=zero,
            lo=-one, hi=one, scale=one, tol=one,
            cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
            cv_known=one, cv_age=zero, cv_priority=one,
            u=0.1 * t * one, prev_u=0.1 * max(0, t - 1) * one, u_lo=-xscale * one, u_hi=xscale * one, slew=0.5 * one,
            mv_mask=one, pairing=torch.eye(2)[None], gain_sign=one, dt=torch.ones(1), units="normalized",
            mv_achieved=0.1 * t * one, mv_prev_achieved=0.1 * max(0, t - 1) * one, mv_sat=zero, mv_confirmed=one,
            mv_ach_known=one, mv_prev_ach_known=one if t else zero,
        )
        a0 = c0.act(o)
        a1 = c1.act(o)
        assert torch.equal(a0, a1)
    assert c0.get_phys_moments() is None
    assert c0._mv_mono_epoch is None
    assert c0._mv_prev_ext_frame is None
    assert c1.get_phys_moments() is not None
