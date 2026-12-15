"""Regression tests for Issue #354 (Higham running error envelopes, numerically_unresolved, QR baseline)
and Issue #352 Comment 2 (co-scaled normalized span/slew contract & apply_permutation mv_frame_id).
"""
from __future__ import annotations

from fractions import Fraction
import time
from types import SimpleNamespace
import numpy as np
import torch

from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    evaluate_cache_directional_interval,
    evaluate_exact_rows_directional_interval,
    evaluate_rescaled_cache_interval,
    evaluate_scalar_directional_interval,
    init_phys_second_moment_cache,
    propose_optimal_witness_scale,
    transform_phys_second_moments,
    update_phys_second_moment_step,
)
from hflash.protocol.obs import apply_permutation, build_obs, stamp_coord_frame_ids


def _make_small_net(seed: int = 349) -> AIOM3Net:
    torch.manual_seed(seed)
    return AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True,
    ).eval()


def test_354_verbatim_ill_conditioned_k24_k26_moments_and_qr():
    """Verify #354 verbatim reproducer: k=26 must NEVER certify profit > 7/16; QR recovers exact 3/8 +/- sigma/delta."""
    torch.set_num_threads(1)

    def f(x):
        return torch.tensor([x], dtype=torch.float64)

    one = f([1.0])
    both = f([1.0, 1.0])
    h_true = 3.0 / 8.0
    tariff = 7.0 / 16.0

    for k in (24, 26):
        z = 2.0 ** (-k)
        s = init_phys_second_moment_cache(1, 1, 2)
        for dx, y in [([0.0, 0.0], 0.0), ([1.0, 1.0], 7.0 / 8.0), ([0.0, z], 7.0 / 8.0 + 3.0 * z / 8.0)]:
            s = update_phys_second_moment_step(
                s,
                dx_real=f(dx),
                dx_valid=both,
                mv_mask=both,
                y_meas=one * y,
                cv_known=one,
                cv_age_steps=one * 0.0,
                cv_mask=one,
            )
        a = f([-1.0, 1.0]) / (z * z)
        A0 = f([[0.0, 0.0]])
        v = f([0.0, 1.0])
        sigma = 2.0 ** (-34)

        b_raw = evaluate_scalar_directional_interval(
            s.C_xy, s.B_xy, s.D_xy, A0, one, v, a, a_lo=-a, rho=1.0, sigma=sigma,
        )
        b_aud = evaluate_cache_directional_interval(
            s, A0, one, v, a, a_lo=-a, rho=1.0, sigma=sigma, expected_epoch=s.coord_epoch,
        )
        X_r = torch.tensor([[[1.0, 1.0], [0.0, z]]], dtype=torch.float64)
        Y_r = torch.tensor([[[7.0 / 8.0], [3.0 * z / 8.0]]], dtype=torch.float64)
        b_qr = evaluate_exact_rows_directional_interval(
            X_r, Y_r, A0, one, v, use_qr_witness=True, rho=1.0, sigma=sigma,
        )

        # Exact rational interval on the two actual rows
        x_rat = Fraction(1, 2**k)
        rad_rat = Fraction(1, 2**34) / x_rat
        exact_lo = float(Fraction(3, 8) - rad_rat)
        exact_hi = float(Fraction(3, 8) + rad_rat)

        # ALL three verifiers MUST cover true 3/8 and NEVER put lower bound above tariff 7/16!
        for rep in (b_raw, b_aud, b_qr):
            lo_v = float(rep["lo"].item())
            hi_v = float(rep["hi"].item())
            assert lo_v <= h_true <= hi_v, f"k={k} interval [{lo_v}, {hi_v}] missed true 3/8"
            assert lo_v <= tariff, f"k={k} falsely certified profit: lo={lo_v} > tariff={tariff}"

        # QR baseline recovers exact rational interval to < 1e-10 on BOTH k=24 and k=26!
        assert bool(b_qr["valid"].item()) is True
        assert bool(b_qr["can_contract"].item()) is True
        assert abs(float(b_qr["lo"].item()) - exact_lo) < 1e-10
        assert abs(float(b_qr["hi"].item()) - exact_hi) < 1e-10

        # On k=26, normal-equation path MUST reject numerical resolution and return wide prior [-1, 1]
        if k == 26:
            for rep in (b_raw, b_aud):
                assert bool(rep["numerically_unresolved"].item()) is True
                assert bool(rep["valid"].item()) is False
                assert bool(rep["can_contract"].item()) is False
                assert float(rep["lo"].item()) <= -1.0 and float(rep["hi"].item()) >= 1.0
        else:
            # On k=24, audited normal-equation path still contracts while strictly covering 3/8
            assert bool(b_aud["valid"].item()) is True
            assert bool(b_aud["can_contract"].item()) is True
            assert bool(b_aud["numerically_unresolved"].item()) is False


def test_354_duplicate_rows_long_decay_basis_transform_and_mimo_nonzero_A():
    """Verify running error envelopes across duplicate rows, 400-step decay, non-zero A, MIMO q, and basis transform."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(3541)

    # 1. Duplicate rows at k=24 amplify accumulation rounding -> audited envelope stays sound!
    z = 2.0 ** (-24)
    one = torch.ones((1, 1), dtype=torch.float64)
    both = torch.ones((1, 2), dtype=torch.float64)
    s_dup = init_phys_second_moment_cache(1, 1, 2, decay=1.0)
    y_acc = 0.0
    s_dup = update_phys_second_moment_step(
        s_dup, dx_real=torch.zeros((1, 2), dtype=torch.float64), dx_valid=both, mv_mask=both,
        y_meas=one * y_acc, cv_known=one, cv_age_steps=one * 0.0, cv_mask=one,
    )
    for _ in range(80):
        y_acc += 7.0 / 8.0
        s_dup = update_phys_second_moment_step(
            s_dup, dx_real=torch.tensor([[1.0, 1.0]], dtype=torch.float64), dx_valid=both, mv_mask=both,
            y_meas=one * y_acc, cv_known=one, cv_age_steps=one * 0.0, cv_mask=one,
        )
    y_acc += 3.0 * z / 8.0
    s_dup = update_phys_second_moment_step(
        s_dup, dx_real=torch.tensor([[0.0, z]], dtype=torch.float64), dx_valid=both, mv_mask=both,
        y_meas=one * y_acc, cv_known=one, cv_age_steps=one * 0.0, cv_mask=one,
    )
    a_dup = torch.tensor([[-1.0, 1.0]], dtype=torch.float64) / (z * z)
    r_dup = evaluate_cache_directional_interval(
        s_dup, torch.zeros((1, 1, 2), dtype=torch.float64), one,
        torch.tensor([[0.0, 1.0]], dtype=torch.float64), a_dup, a_lo=-a_dup, rho=1.0, sigma=2.0 ** (-34),
    )
    assert float(r_dup["lo"].item()) <= 3.0 / 8.0 <= float(r_dup["hi"].item())
    assert float(r_dup["lo"].item()) <= 7.0 / 16.0

    # 2. Long history (400 steps) with decay=0.98 + non-zero A + MIMO q + linear basis transform (D_in, E_out)
    B, ncv, nmv = 1, 3, 3
    A = torch.randn((ncv, nmv), generator=rng, dtype=torch.float64) * 0.4
    dH = torch.randn((ncv, nmv), generator=rng, dtype=torch.float64)
    rho = 0.5
    dH = dH * (rho * 0.8 / float(torch.linalg.matrix_norm(dH, ord=2).item()))
    H = A + dH

    s = init_phys_second_moment_cache(B, ncv, nmv, fir_lags=1, decay=0.98)
    cm = torch.ones((B, ncv))
    mm = torch.ones((B, nmv))
    zero_age = torch.zeros((B, ncv))
    y = torch.zeros((B, ncv), dtype=torch.float64)
    for t_step in range(400):
        dx = torch.randn((B, nmv), generator=rng, dtype=torch.float64) * 0.25 if t_step >= 1 else torch.zeros((B, nmv), dtype=torch.float64)
        y = y + dx @ H.T
        s = update_phys_second_moment_step(
            s, dx_real=dx, dx_valid=mm if t_step >= 1 else torch.zeros_like(mm),
            mv_mask=mm, y_meas=y, cv_known=cm, cv_age_steps=zero_age, cv_mask=cm,
        )

    # Running error envelope must stay tiny on well-conditioned 400-step decayed history (< 1e-11 relative)
    assert float(s.R_C_xy.max().item()) < 1e-11
    assert float(s.R_B_xy.max().item()) < 1e-11
    assert float(s.R_D_xy.max().item()) < 1e-11

    # Transform to new basis (D_in, E_out) and verify transformed audited interval covers true q^T H_new v
    D_in = torch.tensor([[1.8, -0.2, 0.1], [0.0, 0.6, 0.3], [-0.1, 0.2, 1.4]], dtype=torch.float64)
    E_out = torch.tensor([[0.9, 0.2, -0.1], [0.1, 1.3, 0.0], [-0.2, 0.1, 0.7]], dtype=torch.float64)
    s_tr = transform_phys_second_moments(s, D_in=D_in, E_out=E_out)
    H_new = E_out @ H @ torch.linalg.inv(D_in)
    A_new = E_out @ A @ torch.linalg.inv(D_in)
    rho_new = rho * float(torch.linalg.matrix_norm(E_out, ord=2).item()) * float(torch.linalg.matrix_norm(torch.linalg.inv(D_in), ord=2).item())

    q = torch.tensor([[0.5, -0.7, 0.4]], dtype=torch.float64)
    v = torch.tensor([[0.3, -0.5, 0.8]], dtype=torch.float64)
    a_opt = torch.linalg.solve(s_tr.C_xy[0], v[0])[None]
    res_tr = evaluate_cache_directional_interval(
        s_tr, A_new[None], q, v, a_opt, a_lo=-a_opt, rho=rho_new, sigma=0.0, expected_epoch=s_tr.coord_epoch,
    )
    true_val = float((q[0] @ H_new @ v[0]).item())
    assert bool(res_tr["valid"].item()) is True
    assert bool(res_tr["can_contract"].item()) is True
    assert float(res_tr["lo"].item()) <= true_val <= float(res_tr["hi"].item())
    assert float(res_tr["half_width"].item()) < 1e-9


def test_354_normal_excited_usability_rate_and_step_cost():
    """Well-conditioned excited samples must keep 100% usability (0% loss) with tiny numerical margin."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(3542)
    ncv, nmv = 4, 4
    n_trials = 25
    usable = 0
    t0 = time.perf_counter()
    for _ in range(n_trials):
        H = torch.randn((ncv, nmv), generator=rng, dtype=torch.float64) * 0.4
        s = init_phys_second_moment_cache(1, ncv, nmv, decay=0.99)
        cm = torch.ones((1, ncv))
        mm = torch.ones((1, nmv))
        z_age = torch.zeros((1, ncv))
        y = torch.zeros((1, ncv), dtype=torch.float64)
        for step in range(20):
            dx = torch.randn((1, nmv), generator=rng, dtype=torch.float64) * 0.3 if step >= 1 else torch.zeros((1, nmv), dtype=torch.float64)
            y = y + dx @ H.T
            s = update_phys_second_moment_step(
                s, dx_real=dx, dx_valid=mm if step >= 1 else torch.zeros_like(mm),
                mv_mask=mm, y_meas=y, cv_known=cm, cv_age_steps=z_age, cv_mask=cm,
            )
        q = torch.randn((1, ncv), generator=rng, dtype=torch.float64)
        v = torch.randn((1, nmv), generator=rng, dtype=torch.float64)
        a_opt = torch.linalg.solve(s.C_xy[0], v[0])[None]
        rep = evaluate_cache_directional_interval(
            s, torch.zeros((1, ncv, nmv), dtype=torch.float64), q, v, a_opt, a_lo=-a_opt, rho=2.0, sigma=0.0,
        )
        true_v = float((q[0] @ H @ v[0]).item())
        assert float(rep["lo"].item()) <= true_v <= float(rep["hi"].item())
        assert float(rep["num_err_margin"].item()) < 1e-10
        if bool(rep["valid"].item()) and bool(rep["can_contract"].item()):
            usable += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert usable == n_trials, f"Lost usability on normal excited trials: {usable}/{n_trials}"
    assert elapsed_ms < 5000.0


def test_352_comment2_coscaled_span_slew_contract_and_permutation():
    """Verify #352 c2: unstamped co-scaled normalized streams refuse certification; stamped/auto-stamped/physical work & permute."""
    torch.set_num_threads(1)
    net = _make_small_net(349)
    u = torch.ones(2, 1)
    z0 = 0.0 * u

    def run_game(mode: str, stamp: bool, auto_stamp: bool = False, fixed_pledge: bool = False):
        ctl = AIOM3Controller(
            net, device=torch.device("cpu"), amp=False,
            track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1,
            norm_scale_fixed=fixed_pledge,
        )
        ctl.reset(SimpleNamespace(units=mode))
        p = 0.0
        same_slices = 0
        for k, y in enumerate((0.0, 0.25, 0.0, 0.0)):
            span = u.clone()
            if k == 3:
                span[1] = 0.5
            obs = build_obs(
                y=y * u, prev_y=p * u, target=z0, prev_target=z0,
                lo=-u, hi=u, scale=u, tol=u, cv_mask=u, cv_is_tracked=u,
                cv_is_zone=z0, cv_is_dv=z0, cv_known=u, cv_age=z0, cv_priority=u,
                u=y * u, prev_u=p * u, u_lo=-span, u_hi=span, slew=0.5 * span,
                mv_mask=u, pairing=u[:, :, None], gain_sign=u, dt=u[:, 0], units=mode,
                mv_achieved=y * u, mv_prev_achieved=p * u, mv_sat=z0, mv_confirmed=u,
                mv_ach_known=u, mv_prev_ach_known=u if k else z0,
                stamp_frame_ids=auto_stamp,
            )
            if stamp:
                obs["mv_frame_id"] = (span < 1.0).long()
            if mode == "normalized" and not stamp and not auto_stamp:
                for key, arr in obs.items():
                    assert torch.is_tensor(arr) and torch.equal(arr[0], arr[1]), key
                    same_slices += 1
            ctl.act(obs)
            p = y
        s = ctl.get_phys_moments()
        assert s is not None
        v = 0.5 * u if mode == "normalized" else 0.5 * span
        a = v.double() * 8.0
        d = evaluate_cache_directional_interval(
            s, z0[:, :, None], u, v, a, a_lo=-a, rho=2.0, sigma=0.0, expected_epoch=s.coord_epoch,
        )
        return s, d, same_slices

    # 1. Unstamped variable-scale normalized: 128 identical slices -> refuses cross-segment certification!
    s1, d1, eq1 = run_game("normalized", stamp=False, auto_stamp=False)
    assert eq1 == 128
    assert s1.coord_contract_certified.tolist() == [False, False]
    assert d1["valid"].tolist() == [False, False]
    assert d1["coord_unverified"].tolist() == [True, True]
    assert torch.equal(d1["lo"], d1["prior_lo"]) and torch.equal(d1["hi"], d1["prior_hi"])
    assert all(x <= -1.0 for x in d1["lo"].tolist()) and all(x >= 1.0 for x in d1["hi"].tolist())

    # 2. Explicit mv_frame_id + cv_frame_id OR build_obs(stamp_frame_ids=True) OR mv_frame_id + norm_cv_scale_fixed:
    # unit 0 certified ~0.5, unit 1 reset to [-1, 1]!
    for stamp, auto, cv_fix in ((True, False, True), (False, True, False)):
        s2, d2, _ = run_game("normalized", stamp=stamp, auto_stamp=auto, fixed_pledge=False)
        if cv_fix:
            # With mv_frame_id ONLY (no cv_frame_id, no norm_cv_scale_fixed), MV is certified & unit 1 resets,
            # while joint I/O certification refuses until CV is also certified (#356)!
            assert s2.n_xy_rows.tolist() == [3.0, 0.0]
            assert s2.coord_epoch.tolist() == [0, 1]
            assert s2.mv_coord_certified.tolist() == [True, True]
            assert s2.cv_coord_certified.tolist() == [False, False]
            assert d2["valid"].tolist() == [False, False]
        else:
            assert s2.n_xy_rows.tolist() == [3.0, 0.0]
            assert s2.coord_epoch.tolist() == [0, 1]
            assert s2.coord_contract_certified.tolist() == [True, True]
            assert d2["valid"].tolist() == [True, True]
            assert abs(float(d2["lo"][0].item()) - 0.5) < 1e-12
            assert abs(float(d2["hi"][0].item()) - 0.5) < 1e-12
            assert float(d2["lo"][1].item()) <= -1.0 and float(d2["hi"][1].item()) >= 1.0

    # 3. Physical units: both units certified with exact 0.5 and 0.25!
    s3, d3, _ = run_game("physical", stamp=False)
    assert s3.n_xy_rows.tolist() == [3.0, 3.0]
    assert s3.coord_contract_certified.tolist() == [True, True]
    assert d3["valid"].tolist() == [True, True]
    assert abs(float(d3["lo"][0].item()) - 0.5) < 1e-12 and abs(float(d3["lo"][1].item()) - 0.25) < 1e-12

    # 4. apply_permutation MUST permute mv_frame_id & cv_frame_id identically in both Torch and NumPy!
    for use_torch in (True, False):
        B, ncv, nmv = 2, 3, 4
        if use_torch:
            y = torch.zeros(B, ncv)
            u_arr = torch.zeros(B, nmv)
            one_c = torch.ones(B, ncv)
            one_m = torch.ones(B, nmv)
            u_lo = -torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
            u_hi = -u_lo
            scale = torch.tensor([[1.0, 2.0, 5.0], [5.0, 2.0, 1.0]])
            pair = torch.zeros(B, ncv, nmv)
            dt = torch.ones(B)
            rperm = torch.tensor([2, 0, 1])
            mperm = torch.tensor([3, 1, 0, 2])
            mv_fid = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=torch.long)
            cv_fid = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        else:
            y = np.zeros((B, ncv), dtype=np.float32)
            u_arr = np.zeros((B, nmv), dtype=np.float32)
            one_c = np.ones((B, ncv), dtype=np.float32)
            one_m = np.ones((B, nmv), dtype=np.float32)
            u_lo = -np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]], dtype=np.float32)
            u_hi = -u_lo
            scale = np.array([[1.0, 2.0, 5.0], [5.0, 2.0, 1.0]], dtype=np.float32)
            pair = np.zeros((B, ncv, nmv), dtype=np.float32)
            dt = np.ones((B,), dtype=np.float32)
            rperm = np.array([2, 0, 1])
            mperm = np.array([3, 1, 0, 2])
            mv_fid = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.int64)
            cv_fid = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)

        obs_raw = build_obs(
            y=y, prev_y=y, target=y, prev_target=y, lo=-one_c, hi=one_c, scale=scale, tol=one_c,
            cv_mask=one_c, cv_is_tracked=one_c, cv_is_zone=y, cv_is_dv=y, cv_known=one_c, cv_age=y, cv_priority=one_c,
            u=u_arr, prev_u=u_arr, u_lo=u_lo, u_hi=u_hi, slew=0.5 * one_m, mv_mask=one_m,
            pairing=pair, gain_sign=one_m, dt=dt, units="normalized",
            cv_frame_id=cv_fid, mv_frame_id=mv_fid,
        )
        obs_p = apply_permutation(obs_raw, row_perm=rperm, mv_perm=mperm)
        if use_torch:
            assert torch.equal(obs_p["mv_frame_id"], mv_fid[:, mperm])
            assert torch.equal(obs_p["cv_frame_id"], cv_fid[:, rperm])
        else:
            assert np.array_equal(obs_p["mv_frame_id"], mv_fid[:, mperm])
            assert np.array_equal(obs_p["cv_frame_id"], cv_fid[:, rperm])

        # Also verify stamp_coord_frame_ids stability & permutation equivariance
        obs_st = build_obs(
            y=y, prev_y=y, target=y, prev_target=y, lo=-one_c, hi=one_c, scale=scale, tol=one_c,
            cv_mask=one_c, cv_is_tracked=one_c, cv_is_zone=y, cv_is_dv=y, cv_known=one_c, cv_age=y, cv_priority=one_c,
            u=u_arr, prev_u=u_arr, u_lo=u_lo, u_hi=u_hi, slew=0.5 * one_m, mv_mask=one_m,
            pairing=pair, gain_sign=one_m, dt=dt, units="normalized",
            stamp_frame_ids=True, row_perm=rperm, mv_perm=mperm,
        )
        expected_mv_st = stamp_coord_frame_ids(u_hi - u_lo, u_lo, unit_version=1)
        if use_torch:
            assert torch.equal(obs_st["mv_frame_id"], expected_mv_st[:, mperm])
        else:
            assert np.array_equal(obs_st["mv_frame_id"], expected_mv_st[:, mperm])


def test_349_comment4_rank1_partial_identifiability_and_optimal_witness_scale():
    """Verify #349 c4: rank-1 mixed row X=(3/4,1), y=1 certifies h2 >= 3/5 - 3*sqrt(7)/20 ~ 0.2031373 via alpha*."""
    torch.set_num_threads(1)
    f = lambda x: torch.tensor([x], dtype=torch.float64)
    q = f([1.0])
    mv = f([1.0, 1.0])
    v = f([0.0, 1.0])
    A0 = f([[0.0, 0.0]])
    s = init_phys_second_moment_cache(1, 1, 2)
    for x, y in [([0.0, 0.0], 0.0), ([0.75, 1.0], 1.0)]:
        s = update_phys_second_moment_step(
            s, dx_real=f(x), dx_valid=mv, mv_mask=mv, y_meas=q * y,
            cv_known=q, cv_age_steps=q * 0.0, cv_mask=q,
        )
    assert int(torch.linalg.matrix_rank(s.C_xy[0]).item()) == 1
    assert float(s.n_xy_rows[0].item()) == 1.0

    # Min-residual projection alpha=16/25 yields lo <= 0 (misses tariff=0.04)
    r_proj = evaluate_cache_directional_interval(
        s, A0, q, v, v * 0.0, a_lo=-(16.0 / 25.0) * v, rho=1.0, sigma=1.0 / 16.0,
    )
    assert float(r_proj["lo"].item()) <= 1e-12

    # Closed-form optimal scale alpha* from ANY positive multiple of -v recovers exact global support 3/5 - 3*sqrt(7)/20!
    exact_lo = 0.6 - 3.0 * (7.0 ** 0.5) / 20.0
    r_rescaled = evaluate_rescaled_cache_interval(
        s, A0, q, v, a_hi=v, a_lo=-v, rho=1.0, sigma=1.0 / 16.0, expected_epoch=s.coord_epoch,
    )
    assert bool(r_rescaled["valid"].item()) is True
    assert bool(r_rescaled["can_contract"].item()) is True
    assert abs(float(r_rescaled["lo"].item()) - exact_lo) < 1e-11
    assert float(r_rescaled["lo"].item()) <= exact_lo  # outward-rounded strictly conservative!
    assert abs(float(r_rescaled["hi"].item()) - 1.0) < 1e-11
    assert float(r_rescaled["lo"].item()) > 0.04  # certifies profitable at tariff 0.04
    assert float(r_rescaled["lo"].item()) < 0.25  # refuses certification at tariff 0.25 (h=(63/65, 16/65) loses)

    # Also works identically with Jeannerod-Rump diagonal bound mode (no R matrix storage needed)
    r_jr = evaluate_rescaled_cache_interval(
        s, A0, q, v, a_hi=v, a_lo=-v, rho=1.0, sigma=1.0 / 16.0,
        use_jeannerod_rump=True, expected_epoch=s.coord_epoch,
    )
    assert bool(r_jr["valid"].item()) is True
    assert abs(float(r_jr["lo"].item()) - exact_lo) < 1e-11
    assert float(r_jr["lo"].item()) <= exact_lo


def test_354_comment1_update_counter_zero_weight_decay_and_jeannerod_rump_mode():
    """Verify #354 c1: n_xy_updates counts zero-weight decay steps; Jeannerod-Rump diagonal bound resolves k=18 & rejects k=24,26."""
    torch.set_num_threads(1)
    # 1. Zero-weight decay steps MUST still increment n_xy_updates (unlike decayed n_xy_rows!)
    s_dec = init_phys_second_moment_cache(1, 1, 1, decay=0.9)
    one = torch.ones((1, 1), dtype=torch.float64)
    zero = torch.zeros((1, 1), dtype=torch.float64)
    s_dec = update_phys_second_moment_step(
        s_dec, dx_real=zero, dx_valid=zero, mv_mask=one, y_meas=zero, cv_known=one, cv_age_steps=zero, cv_mask=one,
    )
    s_dec = update_phys_second_moment_step(
        s_dec, dx_real=one, dx_valid=one, mv_mask=one, y_meas=one, cv_known=one, cv_age_steps=zero, cv_mask=one,
    )
    assert int(s_dec.n_xy_updates.item()) == 1 and float(s_dec.n_xy_rows.item()) == 1.0
    # 5 subsequent zero-weight decay ticks shrink n_xy_rows but MUST increment n_xy_updates to 6!
    for step in range(5):
        s_dec = update_phys_second_moment_step(
            s_dec, dx_real=zero, dx_valid=one, mv_mask=one, y_meas=one, cv_known=one, cv_age_steps=zero, cv_mask=one,
            row_weight=torch.zeros((1,), dtype=torch.float64),
        )
    assert int(s_dec.n_xy_updates.item()) == 6
    assert float(s_dec.n_xy_rows.item()) < 0.65

    # 2. Jeannerod-Rump diagonal bound on k=18 (contracts tightly around 3/8), k=24 & k=26 (rejects safely to [-1, 1])
    both = torch.ones((1, 2), dtype=torch.float64)
    A0 = torch.zeros((1, 1, 2), dtype=torch.float64)
    v = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    for k in (18, 24, 26):
        z = 2.0 ** (-k)
        s = init_phys_second_moment_cache(1, 1, 2)
        for dx, y in [([0.0, 0.0], 0.0), ([1.0, 1.0], 7.0 / 8.0), ([0.0, z], 7.0 / 8.0 + 3.0 * z / 8.0)]:
            s = update_phys_second_moment_step(
                s, dx_real=torch.tensor([dx], dtype=torch.float64), dx_valid=both, mv_mask=both,
                y_meas=one * y, cv_known=one, cv_age_steps=zero, cv_mask=one,
            )
        a = torch.tensor([[-1.0, 1.0]], dtype=torch.float64) / (z * z)
        r_jr = evaluate_cache_directional_interval(
            s, A0, one, v, a, a_lo=-a, rho=1.0, sigma=2.0 ** (-34), use_jeannerod_rump=True,
        )
        assert float(r_jr["lo"].item()) <= 3.0 / 8.0 <= float(r_jr["hi"].item())
        assert float(r_jr["lo"].item()) <= 7.0 / 16.0
        if k == 18:
            assert bool(r_jr["valid"].item()) is True and bool(r_jr["can_contract"].item()) is True
            assert float(r_jr["lo"].item()) > 0.37 and float(r_jr["hi"].item()) < 0.38
        else:
            assert bool(r_jr["valid"].item()) is False and bool(r_jr["numerically_unresolved"].item()) is True


def test_356_joint_cv_mv_cert_high_int64_swapped_order_and_snapshot_epoch():
    """Verify #356: mv_only refuses joint I/O cert on co-scaled CV; full 64-bit signed int64 frames; snapshot/restore epochs."""
    torch.set_num_threads(1)
    net = _make_small_net(349)
    u = torch.ones(2, 1)
    z = 0.0 * u

    def run_356(tag: str, *, swap: bool = False, mode: str = "normalized", fixed: bool = False):
        ctl = AIOM3Controller(
            net, device=torch.device("cpu"), amp=False,
            track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1,
            norm_scale_fixed=fixed,
        )
        ctl.reset(SimpleNamespace(units=mode))
        p = 0.0
        same = 0
        snap_k2 = None
        for k, y in enumerate((0.0, 0.25, 0.0, 0.0)):
            scale = u.clone()
            if k == 3:
                scale[0 if swap else 1] = 2.0
            opt: dict = {}
            if tag == "both":
                opt["stamp_frame_ids"] = True
            if tag in ("mv_only", "ids", "high_word", "neg64"):
                opt["mv_frame_id"] = torch.full_like(u, -1 if tag == "neg64" else 0, dtype=torch.long)
            if tag == "ids":
                opt["cv_frame_id"] = (scale == 2.0).long()
            elif tag == "high_word":
                opt["cv_frame_id"] = (scale == 2.0).long() * (1 << 32)
            elif tag == "neg64":
                opt["cv_frame_id"] = torch.where(
                    scale == 2.0,
                    torch.full_like(u, -(1 << 62), dtype=torch.long),
                    torch.full_like(u, -1, dtype=torch.long),
                )
            obs = build_obs(
                y=y * u, prev_y=p * u, target=z, prev_target=z,
                lo=-scale, hi=scale, scale=scale, tol=scale, cv_mask=u, cv_is_tracked=u,
                cv_is_zone=z, cv_is_dv=z, cv_known=u, cv_age=z, cv_priority=u,
                u=y * u, prev_u=p * u, u_lo=-u, u_hi=u, slew=0.5 * u,
                mv_mask=u, pairing=u[:, :, None], gain_sign=u, dt=u[:, 0], units=mode,
                mv_achieved=y * u, mv_prev_achieved=p * u, mv_sat=z, mv_confirmed=u,
                mv_ach_known=u, mv_prev_ach_known=u if k else z, **opt,
            )
            if tag in ("mv_only", "none") and mode == "normalized":
                for key, arr in obs.items():
                    assert torch.equal(arr[0], arr[1]), key
                    same += 1
            ctl.act(obs)
            if k == 2:
                snap_k2 = ctl.snapshot_state()
            p = y
        s = ctl.get_phys_moments()
        assert s is not None
        v = 0.5 * u
        a = v.double() * 8.0
        d = evaluate_cache_directional_interval(
            s, z[:, :, None], u, v, a, a_lo=-a, rho=2.0, sigma=0.0, expected_epoch=s.coord_epoch,
        )
        return ctl, s, d, same, snap_k2, obs

    for swap in (False, True):
        clean_i = 1 if swap else 0
        mut_i = 0 if swap else 1

        # 1. mv_only & none: refuse joint I/O certification (never certify 0.50 when true is 0.25!)
        for tag, exp_eq, exp_mv_c in (("mv_only", 132, True), ("none", 128, False)):
            _, s, d, eq, _, _ = run_356(tag, swap=swap)
            assert eq == exp_eq
            assert s.mv_coord_certified.tolist() == [exp_mv_c, exp_mv_c]
            assert s.cv_coord_certified.tolist() == [False, False]
            assert s.coord_contract_certified.tolist() == [False, False]
            assert d["valid"].tolist() == [False, False]
            assert d["can_contract"].tolist() == [False, False]
            assert all(x <= -1.0 for x in d["lo"].tolist()) and all(x >= 1.0 for x in d["hi"].tolist())

        # 2. ids, both (stamp_frame_ids=True), high_word (2^32), neg64 (-1 -> -2^62):
        # ALL isolate mutated unit cleanly (rows=0, epoch=1, valid=True, can_contract=False) and keep clean unit ~0.5!
        for tag in ("ids", "both", "high_word", "neg64"):
            ctl, s, d, _, snap_k2, last_obs = run_356(tag, swap=swap)
            assert float(s.n_xy_rows[clean_i].item()) == 3.0
            assert float(s.n_xy_rows[mut_i].item()) == 0.0
            assert int(s.coord_epoch[clean_i].item()) == 0
            assert int(s.coord_epoch[mut_i].item()) == 1
            assert d["valid"].tolist() == [True, True]
            assert bool(d["can_contract"][clean_i].item()) is True
            assert bool(d["can_contract"][mut_i].item()) is False
            assert abs(float(d["lo"][clean_i].item()) - 0.5) < 1e-12
            assert abs(float(d["hi"][clean_i].item()) - 0.5) < 1e-12
            assert float(d["lo"][mut_i].item()) <= -1.0 and float(d["hi"][mut_i].item()) >= 1.0

            # Verify per-unit epoch & external 64-bit frame state survive snapshot/restore identically!
            ctl.restore_state(snap_k2)
            s_k2 = ctl.get_phys_moments()
            assert s_k2 is not None and s_k2.coord_epoch.tolist() == [0, 0]
            ctl.act(last_obs)
            s_re = ctl.get_phys_moments()
            assert s_re is not None
            assert torch.equal(s_re.coord_epoch, s.coord_epoch)
            assert torch.equal(s_re.n_xy_rows, s.n_xy_rows)

    # 3. Positive controls: physical units and explicit norm_scale_fixed=True certify when coordinates are fixed
    _, s_p, d_p, _, _, _ = run_356("none", swap=False, mode="physical")
    assert s_p.coord_contract_certified.tolist() == [True, True]
    assert d_p["valid"].tolist() == [True, True] and d_p["can_contract"].tolist() == [True, True]
    assert abs(float(d_p["lo"][0].item()) - 0.5) < 1e-12 and abs(float(d_p["lo"][1].item()) - 0.5) < 1e-12


def test_358_basis_transform_diag_invalidation_endpoint_radii_and_unit_isolation():
    """Verify #358 A (JR invalidation after general basis change) & B (retained endpoint/FIR conversion radii)."""
    torch.set_num_threads(1)

    # Part A: Verbatim #358 A (k=24, 26; transform vs fresh; quote & rescaled; jr=False & jr=True)
    T = lambda x: torch.tensor(x, dtype=torch.float64)
    D = T([[1.0, 0.0], [-1.0, 1.0]])
    v = T([[0.0, 1.0]])
    q = T([[1.0]])
    A0 = T([[[0.0, 0.0]]])
    m = T([[1.0, 1.0]])
    for k in (24, 26):
        z = 2.0 ** (-k)
        X = T([[0.0, 0.0], [1.0, 1.0], [0.0, z]])
        Y = T([[0.0], [7.0 / 8.0], [7.0 / 8.0 + (3.0 / 8.0) * z]])
        U = X @ D.T
        a = v / (z * z)
        opt = dict(a_lo=-a, rho=2.0, sigma=2.0 ** (-34))

        for route in ("transform", "fresh"):
            s = init_phys_second_moment_cache(1, 1, 2)
            for x, y in zip(X if route == "transform" else U, Y):
                s = update_phys_second_moment_step(
                    s, dx_real=x[None], dx_valid=m, mv_mask=m, y_meas=y[None],
                    cv_known=q, cv_age_steps=0.0 * q, cv_mask=q,
                )
            if route == "transform":
                s = transform_phys_second_moments(s, D_in=D)
                assert bool(s.diagonal_bound_applicable.item()) is False
            else:
                assert bool(s.diagonal_bound_applicable.item()) is True

            for jr in (False, True):
                for fn in (evaluate_cache_directional_interval, evaluate_rescaled_cache_interval):
                    w = fn(s, A0, q, v, a, expected_epoch=s.coord_epoch, use_jeannerod_rump=jr, **opt)
                    lo_v, hi_v = float(w["lo"].item()), float(w["hi"].item())
                    assert lo_v <= 3.0 / 8.0 <= hi_v
                    assert lo_v <= 7.0 / 16.0
                    if route == "transform" and k == 26:
                        assert bool(w["valid"].item()) is False
                        assert lo_v <= -2.0 and hi_v >= 2.0
                    if route == "fresh":
                        assert bool(w["valid"].item()) is True and bool(w["can_contract"].item()) is True

    # Part B: Verbatim #358 B (k=27 -> 3/8, k=28 -> 15/32 endpoint conversion rounding)
    u1 = torch.ones((1, 1), dtype=torch.float64)
    for k in (27, 28):
        e = 1 + Fraction(1, 2**k)
        old = e
        y_val = 1 + Fraction(1, 2 ** (k - 1)) + Fraction(1, 2**52)
        x_val = Fraction(1, 2**51)
        truth = float((y_val - e * old) / x_val)

        s = init_phys_second_moment_cache(1, 1, 1)
        s = update_phys_second_moment_step(
            s, dx_real=u1 * 0.0, dx_valid=u1, mv_mask=u1, y_meas=u1 * float(old),
            cv_known=u1, cv_age_steps=u1 * 0.0, cv_mask=u1,
        )
        s = transform_phys_second_moments(s, E_out=u1 * float(e))
        assert float(s.r_prev_y.item()) > 0.0
        assert bool(s.diagonal_bound_applicable.item()) is False
        # Verify snapshot/clone preserves conversion radius & applicability flag
        s_cl = s.clone()
        assert torch.equal(s_cl.r_prev_y, s.r_prev_y)
        assert torch.equal(s_cl.diagonal_bound_applicable, s.diagonal_bound_applicable)

        s = update_phys_second_moment_step(
            s, dx_real=u1 * float(x_val), dx_valid=u1, mv_mask=u1, y_meas=u1 * float(y_val),
            cv_known=u1, cv_age_steps=u1 * 0.0, cv_mask=u1,
        )
        a_b = u1 / float(x_val * x_val)
        for jr in (False, True):
            w = evaluate_cache_directional_interval(
                s, (u1 * 0.0)[:, :, None], u1, u1, a_b, a_lo=-a_b,
                expected_epoch=s.coord_epoch, rho=2.0, sigma=0.0, use_jeannerod_rump=jr,
            )
            assert float(w["lo"].item()) <= truth <= float(w["hi"].item())
            assert float(w["lo"].item()) <= 7.0 / 16.0

        # Clean boundary reset restores diagonal_bound_applicable=True!
        s_rst = update_phys_second_moment_step(
            s, dx_real=u1 * 0.0, dx_valid=u1, mv_mask=u1, y_meas=u1 * 0.0,
            cv_known=u1, cv_age_steps=u1 * 0.0, cv_mask=u1,
            boundary_reset=torch.tensor([True]),
        )
        assert bool(s_rst.diagonal_bound_applicable.item()) is True
        assert float(s_rst.r_prev_y.item()) == 0.0

    # Part C: Per-unit isolation in batched transform (unit 0 shear vs unit 1 signed permutation!)
    s2 = init_phys_second_moment_cache(2, 1, 2)
    z = 2.0 ** (-26)
    X_u = T([[0.0, 0.0], [1.0, 1.0], [0.0, z]])
    Y_u = T([[0.0], [7.0 / 8.0], [7.0 / 8.0 + (3.0 / 8.0) * z]])
    D_batch = torch.stack([D, T([[0.0, -1.0], [1.0, 0.0]])], dim=0)  # unit 0 shear, unit 1 exact signed perm!
    for x, y in zip(X_u, Y_u):
        s2 = update_phys_second_moment_step(
            s2, dx_real=x[None].expand(2, -1), dx_valid=m.expand(2, -1), mv_mask=m.expand(2, -1),
            y_meas=y[None].expand(2, -1), cv_known=q.expand(2, -1), cv_age_steps=0.0 * q.expand(2, -1),
            cv_mask=q.expand(2, -1),
        )
    s2_tr = transform_phys_second_moments(s2, D_in=D_batch)
    assert s2_tr.diagonal_bound_applicable.tolist() == [False, True]
    rep_mix = evaluate_cache_directional_interval(
        s2_tr, A0.expand(2, -1, -1), q.expand(2, -1), v.expand(2, -1),
        (v / (z * z)).expand(2, -1), a_lo=-(v / (z * z)).expand(2, -1),
        rho=2.0, sigma=2.0 ** (-34), use_jeannerod_rump=True,
    )
    assert rep_mix["diagonal_bound_used"].tolist() == [False, True]
    assert rep_mix["valid"].tolist() == [False, False]  # both safely reject k=26 without false certification!


def test_362_fp64_evidence_local_target_diff_and_upstream_rounding():
    """#362: Decouple FP64 evidence from FP32 network input, use local compensated 3-sum on normalized
    target-relative streams (zero FP32 origin rounding), propagate TwoSum residual error into R & JR
    fallback, handle arrival gaps / extreme target drift / tiny motions under noise & underflow, and
    keep default AIOM3Controller actions bit-exact.
    """
    net = _make_small_net(349)

    # 1. Verbatim #362 6-instance reproducer across all 3 input paths (normalized, explicit, physical) & JR=False/True
    dx = torch.tensor([2.0 ** -23, 2.0 ** -23, 2.0 ** -18, 2.0 ** -12, 0.125, 0.125])[:, None]
    h = torch.tensor([0.375, 0.375, 0.375 + 2.0 ** -8, 0.375 + 2.0 ** -14, 0.375 + 2.0 ** -24, 0.375])[:, None]
    one = torch.ones_like(dx)
    z = 0.0 * one
    old = -0.75 * one
    old[1] = 0.0
    a = dx.double() ** -2

    bc_by_mode = {}
    for name in ("normalized", "explicit", "physical"):
        ctl = AIOM3Controller(
            net, device=torch.device("cpu"), amp=False,
            track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1,
        )
        unit = "physical" if name == "physical" else "normalized"
        ctl.reset(SimpleNamespace(units=unit))
        for k in range(2):
            x = k * dx
            y = h * x
            o = build_obs(
                y=y, prev_y=z, target=(z if k else old), prev_target=old, lo=-one, hi=one,
                scale=one, tol=one, cv_mask=one, cv_is_tracked=one, cv_is_zone=z, cv_is_dv=z,
                cv_known=one, cv_age=z, cv_priority=one,
                u=x, prev_u=z, u_lo=-one, u_hi=one, slew=0.5 * one,
                mv_mask=one, pairing=one[:, :, None], gain_sign=one, dt=one[:, 0], units=unit,
                mv_achieved=x, mv_prev_achieved=z, mv_sat=z, mv_confirmed=one,
                mv_ach_known=one, mv_prev_ach_known=(one if k else z), stamp_frame_ids=True,
            )
            if name == "explicit":
                o.update(cv_meas=y, cv_meas_band=one)
            ctl.act(o)
        s = ctl.get_phys_moments()
        assert s is not None
        bc_by_mode[name] = (s.B_xy / s.C_xy).flatten()
        assert torch.allclose(bc_by_mode[name], h[:, 0].double(), atol=1e-12, rtol=1e-12)
        for variant in (False, True):
            r = evaluate_cache_directional_interval(
                s, z[:, :, None], one, one, a, a_lo=-a, rho=1.0, sigma=0.0,
                use_jeannerod_rump=variant, expected_epoch=s.coord_epoch,
            )
            assert int(r["valid"].sum().item()) == 6
            miss = (h[:, 0].double() < r["lo"]) | (h[:, 0].double() > r["hi"])
            assert int((miss & r["valid"]).sum().item()) == 0
            assert float(r["lo"][0].item()) <= 0.375 <= float(r["hi"][0].item())
        # Tiny motion dx=2^-23 under realistic noise sigma=1e-4 must NEVER falsely contract as trade signal!
        r_noisy = evaluate_cache_directional_interval(
            s, z[:, :, None], one, one, a, a_lo=-a, rho=1.0, sigma=1e-4, expected_epoch=s.coord_epoch,
        )
        assert not bool(r_noisy["can_contract"][0].item())
    assert torch.equal(bc_by_mode["normalized"], bc_by_mode["physical"])
    assert torch.equal(bc_by_mode["normalized"], bc_by_mode["explicit"])

    # 2. Long-horizon extreme target drift (+/-1e6 over 10 steps) + arrival gap during target move (normalized)
    ctl_gap = AIOM3Controller(
        net, device=torch.device("cpu"), amp=False,
        track_phys_moments=True, phys_decay=1.0, phys_fir_lags=1,
    )
    ctl_gap.reset(SimpleNamespace(units="normalized"))
    u1 = torch.ones((1, 1), dtype=torch.float64)
    z1 = torch.zeros((1, 1), dtype=torch.float64)
    h_gap = 0.375
    prev_tgt = torch.tensor([[-1e6]], dtype=torch.float64)
    prev_x = z1.clone()
    prev_y_val = z1.clone()
    # Step 0..3: huge target jump with known readings; Step 4: arrival gap (cv_known=0) + target move; Step 5..6: resume
    targets = [-1e6, 0.0, 1e6, -5e5, 2.5e5, 0.0, 1e4]
    dxs = [0.0, 2.0 ** -23, 0.0, 2.0 ** -23, 1.0, 0.0, 2.0 ** -23]
    knowns = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    for step_i, (tgt_v, dx_v, kn_v) in enumerate(zip(targets, dxs, knowns)):
        cur_tgt = torch.tensor([[tgt_v]], dtype=torch.float64)
        cur_x = prev_x + dx_v
        cur_y = h_gap * cur_x
        o = build_obs(
            y=cur_y, prev_y=prev_y_val, target=cur_tgt, prev_target=prev_tgt, lo=-u1, hi=u1,
            scale=u1, tol=u1, cv_mask=u1, cv_is_tracked=u1, cv_is_zone=z1, cv_is_dv=z1,
            cv_known=u1 * kn_v, cv_age=z1, cv_priority=u1,
            u=cur_x, prev_u=prev_x, u_lo=-u1 * 1e3, u_hi=u1 * 1e3, slew=u1 * 10.0,
            mv_mask=u1, pairing=u1[:, :, None], gain_sign=u1, dt=u1[:, 0], units="normalized",
            mv_achieved=cur_x, mv_prev_achieved=prev_x, mv_sat=z1, mv_confirmed=u1,
            mv_ach_known=u1, mv_prev_ach_known=(u1 if step_i else z1), stamp_frame_ids=True,
        )
        ctl_gap.act(o)
        prev_tgt, prev_x, prev_y_val = cur_tgt, cur_x, cur_y
    sg = ctl_gap.get_phys_moments()
    assert sg is not None
    # Step 4 gap + Step 5 re-anchor must not splice; 4 paired rows (steps 1,2,3,6) with true gain 0.375!
    assert float(sg.n_xy_rows.item()) == 4.0
    a_g = (1.0 / sg.C_xy[0, 0, 0]).reshape(1, 1)
    for variant in (False, True):
        rg = evaluate_cache_directional_interval(
            sg, z1[:, :, None], u1, u1, a_g, a_lo=-a_g, rho=1.0, sigma=0.0,
            use_jeannerod_rump=variant, expected_epoch=sg.coord_epoch,
        )
        assert float(rg["lo"].item()) <= h_gap <= float(rg["hi"].item())

    # 3. Non-exact FP64 3-sum rounding (`1.0 - 0.25 + 2^-60` cannot fit in binary64): TwoSum detects residual
    #    error, propagates into R_B/R_D, disables diagonal_bound_applicable, and BOTH JR=False & JR=True cover truth!
    s_ne = init_phys_second_moment_cache(1, 1, 1)
    s_ne = update_phys_second_moment_step(
        s_ne, dx_real=z1, dx_valid=u1, mv_mask=u1, y_meas=torch.tensor([[0.25]], dtype=torch.float64),
        cv_known=u1, cv_age_steps=z1, cv_mask=u1,
    )
    # Exact real dy = 1.0 - 0.25 + 2^-60 = 0.75 + 2^-60, dx = 1.0 -> true gain = 0.75 + 2^-60
    s_ne = update_phys_second_moment_step(
        s_ne, dx_real=u1, dx_valid=u1, mv_mask=u1,
        y_meas=torch.tensor([[1.0]], dtype=torch.float64),
        y_target_step=torch.tensor([[2.0 ** -60]], dtype=torch.float64),
        cv_known=u1, cv_age_steps=z1, cv_mask=u1,
    )
    assert bool(s_ne.diagonal_bound_applicable.item()) is False
    assert float(s_ne.R_B_xy.item()) > 2.0 ** -60
    for variant in (False, True):
        r_ne = evaluate_cache_directional_interval(
            s_ne, z1[:, :, None], u1, u1, u1, a_lo=-u1, rho=2.0, sigma=0.0,
            use_jeannerod_rump=variant, expected_epoch=s_ne.coord_epoch,
        )
        assert bool(r_ne["diagonal_bound_used"].item()) is False
        assert float(r_ne["lo"].item()) <= 0.75
        assert float(r_ne["hi"].item()) >= 0.75 + 2.0 ** -60

    # 4. FP64 underflow tiny motion (`dx = 1e-200`, `dx^2 = 0` in FP64) never falsely contracts
    s_uf = init_phys_second_moment_cache(1, 1, 1)
    s_uf = update_phys_second_moment_step(
        s_uf, dx_real=z1, dx_valid=u1, mv_mask=u1, y_meas=z1, cv_known=u1, cv_age_steps=z1, cv_mask=u1,
    )
    s_uf = update_phys_second_moment_step(
        s_uf, dx_real=u1 * 1e-200, dx_valid=u1, mv_mask=u1, y_meas=u1 * (0.375e-200),
        cv_known=u1, cv_age_steps=z1, cv_mask=u1,
    )
    r_uf = evaluate_cache_directional_interval(
        s_uf, z1[:, :, None], u1, u1, u1, a_lo=-u1, rho=1.0, sigma=0.0, expected_epoch=s_uf.coord_epoch,
    )
    assert not bool(r_uf["can_contract"].item())




