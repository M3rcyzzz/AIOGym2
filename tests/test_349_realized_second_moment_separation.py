"""Regression tests for Issue #349: separating whole-row realized physical second moments from saturation-masked authority."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from aio.belief_falsify import (
    build_sat_mask_rank_inflation_counterfactual,
    run_sat_mask_rank_falsification,
)
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    evaluate_directional_certificate,
    init_phys_second_moment_cache,
    update_phys_second_moment_step,
)
from hflash.plants.prior import best_pairing


def test_349_four_world_rank_separation_single_and_dual_slots():
    """Verify exact rank-1 (synchronous) vs rank-8 (single-channel) separation in both single-slot and dual-slot modes."""
    torch.set_num_threads(1)
    cf = build_sat_mask_rank_inflation_counterfactual(m=8, mv_slew_limit=0.5)
    G_pair = cf["G_pair"]
    assert float(G_pair.min().item()) > 0.0
    assert torch.equal(G_pair[0] @ G_pair[0].T, G_pair[1] @ G_pair[1].T)
    assert torch.equal(best_pairing(G_pair.float(), torch.ones(2, 8)), torch.arange(8)[None].expand(2, -1))
    assert abs(cf["reference_bounds"]["J_blind_opt"] - 0.5) < 1e-12
    assert abs(cf["reference_bounds"]["J_known_opt"] - 0.3125) < 1e-12

    for dual in (False, True):
        rep = run_sat_mask_rank_falsification(m=8, mv_slew_limit=0.5, physical_slots=dual)
        assert rep["ranks_C_x"] == [1, 1, 8, 8], f"dual={dual} bad C_x ranks: {rep['ranks_C_x']}"
        assert rep["ranks_C_xy"] == [1, 1, 8, 8], f"dual={dual} bad C_xy ranks: {rep['ranks_C_xy']}"
        assert rep["cb_norms"][0] < 1e-12 and rep["cb_norms"][1] < 1e-12
        assert rep["cb_norms"][2] > 1e-3 and rep["cb_norms"][3] > 1e-3
        assert rep["gates"]["physical_rank_separated"] is True
        assert rep["gates"]["sync_cannot_contract"] is True
        assert rep["gates"]["indep_contracts_exact"] is True
        assert rep["gates"]["permission_isolated_from_phys"] is True
        assert rep["gates"]["stale_isolated_from_phys"] is True


def test_349_missing_mv_whole_row_rejection_and_fir_lag_stacking():
    """Missing MV readback must reject the entire row (never zero-fill and mark complete), and FIR lags stack causally."""
    torch.set_num_threads(1)
    B, ncv, nmv, L = 2, 4, 4, 3
    cache = init_phys_second_moment_cache(B, ncv, nmv, fir_lags=L, decay=1.0)
    cm = torch.ones((B, ncv))
    mm = torch.ones((B, nmv))
    zero_age = torch.zeros((B, ncv))

    # Feed 4 complete steps for unit 0, but drop MV 2 on step t=2 for unit 1
    rng = torch.Generator().manual_seed(3491)
    H_true = torch.randn((ncv, nmv * L), generator=rng, dtype=torch.float64) * 0.25
    y = torch.zeros((B, ncv), dtype=torch.float64)
    dx_hist = []
    for t in range(6):
        dx = torch.randn((B, nmv), generator=rng, dtype=torch.float64) * 0.2
        dx_hist.append(dx)
        if t >= L - 1:
            phi = torch.cat([dx_hist[t - lag] for lag in range(L)], dim=-1)
            y = y + phi @ H_true.T
        dx_valid = torch.ones((B, nmv))
        if t == 2:
            dx_valid[1, 2] = 0.0  # missing MV 2 on unit 1 at step 2 -> invalidates L=3 FIR windows (t=2,3,4)!
        cache = update_phys_second_moment_step(
            cache,
            dx_real=dx,
            dx_valid=dx_valid,
            mv_mask=mm,
            y_meas=y,
            cv_known=cm,
            cv_age_steps=zero_age,
            cv_mask=cm,
        )
    # Unit 0 had complete L=3 FIR windows at t=2,3,4,5 (4 rows); Unit 1 only at t=5 (1 row) because t=2 was incomplete!
    assert float(cache.n_x_rows[0].item()) == 4.0
    assert float(cache.n_x_rows[1].item()) == 1.0
    assert float(cache.n_xy_rows[0].item()) == 4.0
    assert float(cache.n_xy_rows[1].item()) == 1.0
    # Verify exact FIR identity B_xy == H_true @ C_xy on both units!
    for i in (0, 1):
        assert torch.allclose(cache.B_xy[i], H_true @ cache.C_xy[i], atol=1e-11)


def test_349_directional_certificate_soundness_under_bounded_noise():
    """Verify exact theorem ||Hv - (Av + B_res z)||_2 <= rho ||v - Cz||_2 + sigma sqrt(z^T C z) with noise & prior mismatch."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(3492)
    m, N_obs = 8, 24
    A = torch.eye(m, dtype=torch.float64) * 0.7
    dH = torch.randn((m, m), generator=rng, dtype=torch.float64)
    rho = 0.5
    dH = dH * (rho * 0.85 / float(torch.linalg.matrix_norm(dH, ord=2).item()))
    H = A + dH
    assert float(torch.linalg.matrix_norm(H - A, ord=2).item()) <= rho

    X = torch.randn((N_obs, m), generator=rng, dtype=torch.float64) * 0.3
    W = torch.linspace(0.5, 1.5, N_obs, dtype=torch.float64)
    N_raw = torch.randn((N_obs, m), generator=rng, dtype=torch.float64)
    sigma = 0.15
    WN_norm = float(torch.linalg.matrix_norm(torch.sqrt(W)[:, None] * N_raw, ord=2).item())
    N = N_raw * (sigma * 0.90 / WN_norm)
    Y = X @ H.T + N

    C = X.T @ (W[:, None] * X)
    B = Y.T @ (W[:, None] * X)

    for _ in range(10):
        v = torch.randn(m, generator=rng, dtype=torch.float64)
        # Test arbitrary random z AND regularized ridge witness z = (C + (sigma/rho)^2 I)^{-1} v
        z_rand = torch.randn(m, generator=rng, dtype=torch.float64) * 0.5
        z_opt = torch.linalg.solve(C + (sigma / rho) ** 2 * torch.eye(m, dtype=torch.float64), v)
        for z in (z_rand, z_opt):
            cert = evaluate_directional_certificate(C, B, A, v, z, rho=rho, sigma=sigma)
            true_err = float(torch.linalg.vector_norm(H @ v - cert["Hv_hat"]).item())
            bound = float(cert["err_bound"].item())
            assert true_err <= bound + 1e-12, f"Theorem violated: true_err={true_err} > bound={bound}"
        # Optimal witness must strictly contract below prior bound!
        cert_opt = evaluate_directional_certificate(C, B, A, v, z_opt, rho=rho, sigma=sigma)
        assert bool(cert_opt["can_contract"].item()) is True
        assert float(cert_opt["contraction_ratio"].item()) < 0.8


def test_349_default_controller_zero_checkpoint_or_action_drift():
    """Default `track_phys_moments=False` must preserve bit-exact AIOM3Net params, keys, and controller actions."""
    torch.set_num_threads(1)
    torch.manual_seed(3493)
    net = AIOM3Net(d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=4, use_belief=True).eval()
    c0 = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=False)
    c1 = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=True)
    c0.reset(SimpleNamespace(units="normalized"))
    c1.reset(SimpleNamespace(units="normalized"))
    assert c0.get_phys_moments() is None

    one = torch.ones((2, 4), dtype=torch.float32)
    zero = torch.zeros_like(one)
    obs = dict(
        cv_value=zero, cv_prev=zero, cv_target=zero, cv_prev_target=zero,
        cv_lo=-10.0 * one, cv_hi=10.0 * one, cv_band=one, cv_tol=one,
        cv_mask=one, cv_is_tracked=one, cv_is_zone=zero, cv_is_dv=zero,
        cv_known=one, cv_age=zero, cv_priority=one, dt=torch.ones(2),
        mv_pos=zero, mv_prev_pos=zero, mv_lo=-one, mv_hi=one,
        mv_slew=0.5 * one, mv_slew_nom=0.5 * one, mv_achieved=zero, mv_prev_achieved=zero,
        mv_ach_known=one, mv_confirmed=one, mv_sat=zero, mv_mask=one,
        pairing=torch.eye(4)[None].expand(2, -1, -1), gain_sign=one,
    )
    a0 = c0.act(obs)
    a1 = c1.act(obs)
    assert torch.equal(a0, a1)
    assert c0.get_phys_moments() is None
    assert c1.get_phys_moments() is not None
