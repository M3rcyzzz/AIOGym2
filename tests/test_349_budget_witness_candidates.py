"""Tests for zero-inversion doubling-filter budget witness proposer & audited evaluator (#349 c6)."""
from __future__ import annotations

from fractions import Fraction
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    evaluate_budget_cache_interval,
    evaluate_cache_directional_interval,
    evaluate_rescaled_cache_interval,
    init_phys_second_moment_cache,
    propose_budget_witness_candidates,
    transform_phys_second_moments,
    update_phys_second_moment_step,
)
from hflash.protocol import build_obs


def _push_rows(X: torch.Tensor, Y: torch.Tensor, *, decay: float = 1.0):
    """Build a PhysSecondMomentCache from exact step deltas X (B, T, p) and Y (B, T, ncv)."""
    B, T, p = X.shape
    ncv = Y.shape[-1]
    cache = init_phys_second_moment_cache(B, ncv, p, fir_lags=1, decay=decay)
    mv = torch.ones((B, p), dtype=torch.float64)
    cv = torch.ones((B, ncv), dtype=torch.float64)
    z0 = torch.zeros((B, p), dtype=torch.float64)
    y_acc = torch.zeros((B, ncv), dtype=torch.float64)
    # Initial reference reading y_0 = 0
    cache = update_phys_second_moment_step(
        cache, dx_real=z0, dx_valid=mv, mv_mask=mv, y_meas=y_acc, cv_known=cv, cv_age_steps=0.0 * cv, cv_mask=cv
    )
    for t in range(T):
        y_acc = y_acc + Y[:, t]
        cache = update_phys_second_moment_step(
            cache,
            dx_real=X[:, t],
            dx_valid=mv,
            mv_mask=mv,
            y_meas=y_acc,
            cv_known=cv,
            cv_age_steps=0.0 * cv,
            cv_mask=cv,
        )
    return cache


def test_349_c6_minimal_3mv_orthogonal_readout_and_prior_stress():
    """Exact 3-MV, 2-row counterexample from #349 Comment 6:
      X = [e_1, e_2], r = (1/2, 3/4), ||h||_2 <= 1, ||X h - r||_2 <= 1/64,
      v = (3/4, 0, 1/2), action cost = 0.1.
    - Query-only (-Xv) and output-only (-r) even after 1D rescaling stay below 0.0 (< 0.1).
    - Doubling-filter budget witness automatically recovers lo > 0.134 (> 0.1) AND tightens hi near 3/8 + sqrt(3)/8.
    - Setting r_2 = 0 (b=0) or querying unmeasured e_3 alone cannot certify > 0.1.
    - Prior stress at 1.10x (rho=1.1) drops lo <= 0.075 < 0.1, covering adversary h=(1/2, 3/4, -3/5).
    """
    q = torch.tensor([[1.0]], dtype=torch.float64)
    A = torch.zeros((1, 1, 3), dtype=torch.float64)
    v = torch.tensor([[0.75, 0.0, 0.5]], dtype=torch.float64)
    e3 = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    cost = 0.1
    rho = 1.0
    sigma = 1.0 / 64.0

    X = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float64)
    Y_pos = torch.tensor([[[0.5], [0.75]]], dtype=torch.float64)
    Y_zero = torch.tensor([[[0.5], [0.0]]], dtype=torch.float64)
    c_pos = _push_rows(X, Y_pos)
    c_zero = _push_rows(X, Y_zero)

    # Confirm 1D rescaled query-only and output-only cannot clear cost=0.1
    w_q = evaluate_rescaled_cache_interval(
        c_pos, A, q, v, torch.zeros_like(v), a_lo=-v, b_lo=0.0, rho=rho, sigma=sigma, expected_epoch=c_pos.coord_epoch
    )
    w_r = evaluate_rescaled_cache_interval(
        c_pos, A, q, v, torch.zeros_like(v), a_lo=torch.zeros_like(v), b_lo=-1.0, rho=rho, sigma=sigma, expected_epoch=c_pos.coord_epoch
    )
    assert bool(w_q["valid"].item()) and float(w_q["lo"].item()) < 0.0
    assert bool(w_r["valid"].item()) and float(w_r["lo"].item()) < 0.0

    # Budget proposer clears cost=0.1 cleanly (and tightens hi significantly below 0.9014)
    rep_b = evaluate_budget_cache_interval(
        c_pos,
        A,
        q,
        v,
        rho=rho,
        sigma=sigma,
        mode="budget",
        expected_epoch=c_pos.coord_epoch,
        prior_source="unit_ball_synthetic_contract",
        prior_stress_factors=(1.0, 1.05, 1.10, 1.25),
    )
    assert bool(rep_b["valid"].item())
    assert rep_b["n_candidates_per_side"] == 45
    assert rep_b["prior_source"] == "unit_ball_synthetic_contract"
    assert bool(rep_b["coord_contract_certified"].item())
    # Exact noiseless lower bound is 3/8 - sqrt(3)/8 = 0.15849...; with sigma=1/64, lo > 0.134 > 0.1
    assert float(rep_b["lo"].item()) > 0.134
    assert float(rep_b["lo"].item()) > cost
    # Exact noiseless upper bound is 3/8 + sqrt(3)/8 = 0.59150...; with sigma=1/64, hi < 0.65 (vs 0.901 without budget!)
    assert float(rep_b["hi"].item()) < 0.65
    # Verify exact adversary containment under rho=1.0: h = (1/2, 3/4, +/- sqrt(3)/4)
    h_lo_true = 0.75 * 0.5 - 0.5 * (math.sqrt(3.0) / 4.0)
    h_hi_true = 0.75 * 0.5 + 0.5 * (math.sqrt(3.0) / 4.0)
    assert float(rep_b["lo"].item()) <= h_lo_true + 1e-12
    assert float(rep_b["hi"].item()) >= h_hi_true - 1e-12

    # Stress check: at rho=1.10, h=(1/2, 3/4, -3/5) has ||h||^2=1.1725<1.21, exact match to r, v^T h = 0.075 < 0.1
    s110 = rep_b["stress_intervals"][1.10]
    assert bool(s110["valid"].item())
    assert float(s110["lo"].item()) <= 0.075 + 1e-12
    assert float(s110["lo"].item()) < cost

    # Zero second readout (b=0) -> cannot certify > 0.1
    rep_z = evaluate_budget_cache_interval(c_zero, A, q, v, rho=rho, sigma=sigma, expected_epoch=c_zero.coord_epoch)
    assert bool(rep_z["valid"].item())
    assert float(rep_z["lo"].item()) < cost

    # Unmeasured third direction alone (v=e_3) -> symmetric around 0, cannot certify > 0.1
    rep_e3 = evaluate_budget_cache_interval(c_pos, A, q, e3, rho=rho, sigma=sigma, expected_epoch=c_pos.coord_epoch)
    assert bool(rep_e3["valid"].item())
    assert float(rep_e3["lo"].item()) <= -math.sqrt(3.0) / 4.0 + 1e-12
    assert float(rep_e3["hi"].item()) >= math.sqrt(3.0) / 4.0 - 1e-12
    assert float(rep_e3["lo"].item()) < cost

    # Exact rational verification from #349 c6
    p_cost = Fraction(1, 10)
    a_frac = Fraction(19, 16) - p_cost
    d1, d2 = Fraction(17, 16), Fraction(34, 256**2)
    assert a_frac > 0 and a_frac * a_frac > d1 + d2 and (a_frac * a_frac - d1 - d2) ** 2 > 4 * d1 * d2


def test_349_c6_multirank_partial_identifiability_benchmark_on_cache():
    """480-order partial-identifiability benchmark across (8,2), (16,6), (20,12) x 5 spectra
    directly through PhysSecondMomentCache + evaluate_budget_cache_interval:
      - Zero unsound bounds (lo <= truth <= hi on all 480 orders, both budget & union & residual)
      - Budget & union massively outperform residual-only baseline on recoverable certified net value
      - Exact zero false positives under true rho=1.0
    """
    dims = ((8, 2), (16, 6), (20, 12))
    kinds = ("equal", "tilted", "graded", "noisy", "buried")
    cost = 0.1
    n_pairs = 16
    origin = 3948284

    def _unit(z: np.ndarray) -> np.ndarray:
        return z / np.maximum(1e-20, np.linalg.norm(z, axis=-1, keepdims=True))

    tot_res_earn = 0.0
    tot_bud_earn = 0.0
    tot_uni_earn = 0.0
    tot_bud_taken = 0
    tot_res_taken = 0
    tot_orders = 0

    for i_d, (m, r) in enumerate(dims):
        for j_k, kind in enumerate(kinds):
            rng = np.random.default_rng(origin + 1009 * i_d + 12345 * j_k)
            t_rows = r + 4
            Q = np.linalg.qr(rng.standard_normal((n_pairs, m, r + 1)))[0]
            U = np.linalg.qr(rng.standard_normal((n_pairs, t_rows, r)))[0]
            scale = np.exp2(rng.integers(-8, 9, n_pairs))
            rho = np.exp2(rng.integers(-4, 5, n_pairs))
            floor = (1.0, 1.0, 0.12, 0.35, 0.008)[j_k]
            d_spec = np.geomspace(1.0, floor, r)
            X_np = scale[:, None, None] * ((U * d_spec) @ Q[:, :, :r].transpose(0, 2, 1))

            angle = rng.uniform(0.48, 0.91, n_pairs)
            a = np.eye(r)[0][None] * np.ones((n_pairs, 1))
            if r > 2 and kind != "equal":
                a = _unit(rng.standard_normal((n_pairs, r)))
            q_vec = angle[:, None] * a
            v_np = (Q[:, :, :r] @ q_vec[:, :, None])[:, :, 0] + np.sqrt(1.0 - angle**2)[:, None] * Q[:, :, r]
            v_np *= rho[:, None] ** -1

            y_orth = rng.standard_normal((n_pairs, r))
            y_orth = y_orth - (y_orth * a).sum(-1)[:, None] * a
            b_vec = a * d_spec**2
            b_vec = b_vec - (a * b_vec).sum(-1)[:, None] * a
            if r > 2 and floor < 1.0:
                b_vec = _unit(b_vec)
                y_orth = y_orth - (b_vec * y_orth).sum(-1)[:, None] * b_vec
            y_orth = _unit(y_orth)

            amp = rng.uniform(0.4, 0.69, n_pairs)
            s_lo, s_hi = [(-4.0, -1.9), (-5.0, -1.4), (-4.0, -1.5), (-1.6, -0.75), (-5.0, -2.1)][j_k]
            sigma = (10.0 ** rng.uniform(s_lo, s_hi, n_pairs)) * rho * scale
            lim = rng.uniform(0.80, 0.985, n_pairs)
            extra = np.sqrt(lim**2 - amp**2)
            eps_noise = _unit(rng.standard_normal((n_pairs, t_rows))) * rng.uniform(0.22, 0.80, n_pairs)[:, None] * sigma[:, None]

            for world in (0, 1):
                u_h = amp[:, None] * a + world * extra[:, None] * y_orth
                h_np = rho[:, None] * (Q[:, :, :r] @ u_h[:, :, None])[:, :, 0]
                r0_np = (X_np @ h_np[:, :, None])[:, :, 0] + eps_noise
                truth = (h_np * v_np).sum(axis=-1)

                X_t = torch.from_numpy(X_np)
                Y_t = torch.from_numpy(r0_np[:, :, None])
                v_t = torch.from_numpy(v_np)
                A_t = torch.zeros((n_pairs, 1, m), dtype=torch.float64)
                q_t = torch.ones((n_pairs, 1), dtype=torch.float64)

                # Evaluate per-unit because each pair has its own (rho, sigma)
                for idx in range(n_pairs):
                    cache_i = _push_rows(X_t[idx : idx + 1], Y_t[idx : idx + 1])
                    for mode_name in ("residual", "budget", "union"):
                        rep = evaluate_budget_cache_interval(
                            cache_i,
                            A_t[idx : idx + 1],
                            q_t[idx : idx + 1],
                            v_t[idx : idx + 1],
                            rho=float(rho[idx]),
                            sigma=float(sigma[idx]),
                            mode=mode_name,
                            use_jeannerod_rump=True,
                            expected_epoch=cache_i.coord_epoch,
                        )
                        lo_v = float(rep["lo"].item())
                        hi_v = float(rep["hi"].item())
                        tr_v = float(truth[idx])
                        assert lo_v <= tr_v + 1e-12, f"UNSOUND lo>{tr_v}: {mode_name} {kind} ({m},{r}) lo={lo_v}"
                        assert hi_v >= tr_v - 1e-12, f"UNSOUND hi<{tr_v}: {mode_name} {kind} ({m},{r}) hi={hi_v}"
                        earn = max(0.0, lo_v - cost)
                        if mode_name == "residual":
                            tot_res_earn += earn
                            tot_res_taken += int(lo_v > cost)
                        elif mode_name == "budget":
                            tot_bud_earn += earn
                            tot_bud_taken += int(lo_v > cost)
                        else:
                            tot_uni_earn += earn
                    tot_orders += 1

    assert tot_orders == 480
    # Budget mode should strongly dominate residual-only mode on recoverable certified net value
    assert tot_bud_taken > tot_res_taken + 25
    assert tot_bud_earn > tot_res_earn * 1.55
    assert tot_uni_earn >= tot_bud_earn - 1e-9


def test_349_c6_nonzero_prior_mimo_q_and_batch_independence():
    """Verify general A_prior != 0, multi-CV q (||q|| != 1), caller extra witness injection, and batch isolation."""
    torch.manual_seed(7)
    B, ncv, nmv, T = 3, 2, 4, 6
    A_prior = torch.randn((B, ncv, nmv), dtype=torch.float64) * 0.4
    dH = torch.randn((B, ncv, nmv), dtype=torch.float64)
    # Normalize ||dH||_op <= 0.8 * rho
    rho = 1.5
    smax = torch.linalg.matrix_norm(dH, ord=2).clamp_min(1e-6)
    dH = dH * (0.75 * rho / smax)[:, None, None]
    H_true = A_prior + dH

    X = torch.randn((B, T, nmv), dtype=torch.float64)
    # Zero out 4th MV column so H is only partially observed!
    X[:, :, 3] = 0.0
    E = torch.randn((B, T, ncv), dtype=torch.float64)
    sigma = 0.05
    emax = torch.linalg.matrix_norm(E, ord=2).clamp_min(1e-6)
    E = E * (0.6 * sigma / emax)[:, None, None]
    Y = torch.einsum("btj,bij->bti", X, H_true) + E

    cache = _push_rows(X, Y)
    q = torch.tensor([[1.3, -0.7], [0.4, 1.9], [-1.1, 0.8]], dtype=torch.float64)
    v = torch.tensor(
        [[0.8, -0.2, 0.3, 0.4], [-0.5, 0.7, 0.1, -0.3], [0.2, 0.6, -0.4, 0.5]],
        dtype=torch.float64,
    )
    truth = torch.einsum("bi,bij,bj->b", q, H_true, v)

    rep_batch = evaluate_budget_cache_interval(
        cache,
        A_prior,
        q,
        v,
        rho=rho,
        sigma=sigma,
        mode="budget",
        expected_epoch=cache.coord_epoch,
        extra_a_hi=0.5 * v,
        extra_b_hi=0.0,
    )
    assert bool(rep_batch["valid"].all().item())
    assert bool((rep_batch["lo"] <= truth + 1e-12).all().item())
    assert bool((rep_batch["hi"] >= truth - 1e-12).all().item())
    assert bool(rep_batch["can_contract"].all().item())

    # Batch independence: evaluating unit 1 alone matches batched unit 1
    c1 = _push_rows(X[1:2], Y[1:2])
    rep_1 = evaluate_budget_cache_interval(
        c1,
        A_prior[1:2],
        q[1:2],
        v[1:2],
        rho=rho,
        sigma=sigma,
        mode="budget",
        expected_epoch=c1.coord_epoch,
        extra_a_hi=0.5 * v[1:2],
        extra_b_hi=0.0,
    )
    assert torch.allclose(rep_batch["lo"][1:2], rep_1["lo"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(rep_batch["hi"][1:2], rep_1["hi"], atol=1e-12, rtol=1e-12)

    # mode='none' with extra witness only works cleanly
    rep_ext = evaluate_budget_cache_interval(
        cache, A_prior, q, v, rho=rho, sigma=sigma, mode="none", extra_a_hi=0.5 * v, expected_epoch=cache.coord_epoch
    )
    assert bool(rep_ext["valid"].all().item())
    assert bool((rep_ext["lo"] <= truth + 1e-12).all().item())
    assert bool((rep_ext["hi"] >= truth - 1e-12).all().item())


def test_349_c6_preserves_354_356_358_soundness_and_edge_cases():
    """Confirm #354 (k=26 ill-conditioning), #356 (uncertified coords), #358 (non-perm transform + JR),
    and degenerate edge cases (empty cache, v=0, rho=0) remain 100% sound under evaluate_budget_cache_interval.
    """
    # 1. #354 k=26 ill-conditioning: true gain along v=(1, -1) is -1/16, must NEVER certify > -1/16!
    eps = 2.0 ** -26
    X26 = torch.tensor([[[1.0, 1.0], [1.0, 1.0 + eps]]], dtype=torch.float64)
    # Choose h = (-1/32, 1/32) so h^T v = -1/16, X h = (0, eps/32)
    h_true = torch.tensor([-1.0 / 32.0, 1.0 / 32.0], dtype=torch.float64)
    Y26 = torch.einsum("btj,j->bt", X26, h_true)[..., None]
    c26 = _push_rows(X26, Y26)
    A0 = torch.zeros((1, 1, 2), dtype=torch.float64)
    q1 = torch.ones((1, 1), dtype=torch.float64)
    v_diff = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    for use_jr in (False, True):
        rep26 = evaluate_budget_cache_interval(
            c26, A0, q1, v_diff, rho=1.0, sigma=0.0, use_jeannerod_rump=use_jr, expected_epoch=c26.coord_epoch
        )
        assert float(rep26["lo"].item()) <= -1.0 / 16.0 + 1e-12
        assert float(rep26["hi"].item()) >= -1.0 / 16.0 - 1e-12
        assert not bool(rep26["can_contract"].item())

    # 2. #358 A exact non-permutation basis transform + use_jeannerod_rump=True:
    #    X_old = [[1, 1], [1, 1+2^-26]], Y = [0, 3/8], D_in = [[1, 0], [-2^26, 2^26]] -> X_new = [[1,0],[1,1]],
    #    true h_new = [0, 3/8] (along v=(0,1): truth=3/8, must NEVER falsely certify 1/2!).
    Y358 = torch.tensor([[[0.0], [3.0 / 8.0]]], dtype=torch.float64)
    c358 = _push_rows(X26, Y358)
    D_358 = torch.tensor([[[1.0, 0.0], [-(2.0**26), 2.0**26]]], dtype=torch.float64)
    c_tr = transform_phys_second_moments(c358, D_in=D_358)
    v_e2 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    rep_tr = evaluate_budget_cache_interval(
        c_tr, A0, q1, v_e2, rho=2.0, sigma=0.0, use_jeannerod_rump=True, expected_epoch=c_tr.coord_epoch
    )
    assert not bool(rep_tr["diagonal_bound_used"].item())
    assert float(rep_tr["lo"].item()) <= 3.0 / 8.0 + 1e-12
    assert float(rep_tr["hi"].item()) >= 3.0 / 8.0 - 1e-12

    # 3. #356 uncertified normalized stream refuses certification (MV stamped, CV unstamped)
    net = AIOM3Net(d=32, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1)
    ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False, track_phys_moments=True)
    ctl.reset(SimpleNamespace(units="normalized"))
    u1 = torch.ones((1, 1), dtype=torch.float32)
    z1 = torch.zeros((1, 1), dtype=torch.float32)
    u2 = torch.ones((1, 2), dtype=torch.float32)
    z2 = torch.zeros((1, 2), dtype=torch.float32)
    obs = build_obs(
        y=z1, prev_y=z1, target=z1, prev_target=z1,
        lo=-u1, hi=u1, scale=u1, tol=u1, cv_mask=u1, cv_is_tracked=u1,
        cv_is_zone=z1, cv_is_dv=z1, cv_known=u1, cv_age=z1, cv_priority=u1,
        u=z2, prev_u=z2, u_lo=-u2, u_hi=u2, slew=0.5 * u2,
        mv_mask=u2, pairing=torch.ones((1, 1, 2), dtype=torch.float32), gain_sign=u2,
        dt=torch.ones((1,), dtype=torch.float32), units="normalized",
        mv_achieved=z2, mv_prev_achieved=z2, mv_sat=z2, mv_confirmed=u2,
        mv_ach_known=u2, mv_prev_ach_known=u2,
    )
    obs["mv_frame_id"] = torch.tensor([[7, 7]], dtype=torch.long)  # MV stamped, CV unstamped!
    ctl.act(obs)
    pm = ctl.get_phys_moments()
    assert pm is not None
    rep_unv = evaluate_budget_cache_interval(
        pm, A0, q1, v_diff, rho=1.0, sigma=0.0, expected_epoch=pm.coord_epoch
    )
    assert not bool(rep_unv["valid"].item())
    assert bool(rep_unv["coord_unverified"].item())
    assert not bool(rep_unv["coord_contract_certified"].item())

    # 4. Edge cases: empty cache, zero v, zero rho
    c_empty = init_phys_second_moment_cache(1, 1, 2)
    rep_emp = evaluate_budget_cache_interval(c_empty, A0, q1, v_diff, rho=1.0, sigma=0.0)
    assert torch.isfinite(rep_emp["lo"]).all() and torch.isfinite(rep_emp["hi"]).all()
    assert not bool(rep_emp["can_contract"].item())

    rep_zv = evaluate_budget_cache_interval(c26, A0, q1, torch.zeros_like(v_diff), rho=1.0, sigma=0.0)
    assert torch.isfinite(rep_zv["lo"]).all() and torch.isfinite(rep_zv["hi"]).all()

    prop_r0 = propose_budget_witness_candidates(
        c26.C_xy, c26.B_xy, c26.D_xy, A0, q1, v_diff, rho=0.0, sigma=0.0
    )
    assert torch.equal(prop_r0["a_hi"], torch.zeros_like(prop_r0["a_hi"]))
    assert torch.equal(prop_r0["b_hi"], torch.zeros_like(prop_r0["b_hi"]))

    with pytest.raises(ValueError, match="mode='none' requires extra_a_hi"):
        evaluate_budget_cache_interval(c26, A0, q1, v_diff, rho=1.0, mode="none")
