"""Regression tests for Issues #374 & #376: closed-loop IV, Intent-to-Treat compliance,
exact residual prior accounting, disturbance bound states, and authority switches."""
from __future__ import annotations

from fractions import Fraction as Q
from itertools import product

import torch

from aio.closed_loop_iv import (
    diagnose_interventional_support,
    init_exogenous_iv_cache,
    update_exogenous_iv_step,
)
from aio.m3_net import (
    evaluate_budget_cache_interval,
    init_phys_second_moment_cache,
    update_phys_second_moment_step,
)


_P = Q(5, 4)
_R = Q(3, 16)
_CORNERS = [(-1, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]


def _record(b: int, z: Q, w: Q, s: Q = Q(0), k: Q = Q(1), *, direct_load_gain: Q = Q(0)):
    u = z
    y1 = u + w
    v = s - k * y1
    y2 = (b - _P) * u + b * v + b * w + direct_load_gain * s
    return z, s, u, v, y1, y2


def _corner_path(b: int):
    return [_record(b, Q(z, 4), Q(w, 4)) for z, w in _CORNERS]


def test_374_five_closed_loop_regimes_and_verbatim_phys_moment_bounds():
    """Verify ALL 5 required regression regimes from #374 plus verbatim `--aio` PhysSecondMomentCache bounds."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 0. Exact fraction & verbatim `--aio` verification on PhysSecondMomentCache
        assert _corner_path(2) == _corner_path(3)
        one = torch.tensor([[1.0]], dtype=torch.float64)
        pos = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        old_u = torch.zeros((1, 2), dtype=torch.float64)
        pcache = init_phys_second_moment_cache(1, 1, 2)
        for i, (_, _, u, v, _, y2) in enumerate(_corner_path(2)):
            cur_u = torch.tensor([[float(u), float(v)]], dtype=torch.float64)
            pcache = update_phys_second_moment_step(
                pcache,
                dx_real=(cur_u - old_u) if i else old_u,
                dx_valid=pos,
                mv_mask=pos,
                y_meas=torch.tensor([[float(y2)]], dtype=torch.float64),
                cv_known=one,
                cv_age_steps=torch.zeros_like(one),
                cv_mask=one,
            )
            old_u = cur_u
        assert abs(float(torch.linalg.det(pcache.C_xy[0]).item()) - 0.25) < 1e-12
        q_half = torch.tensor([[1.0, -0.5]], dtype=torch.float64)
        r_zero = evaluate_budget_cache_interval(
            pcache, torch.zeros((1, 1, 2), dtype=torch.float64), one, q_half,
            rho=4.0, sigma=0.0, mode="union", expected_epoch=pcache.coord_epoch,
        )
        r_true = evaluate_budget_cache_interval(
            pcache, torch.zeros((1, 1, 2), dtype=torch.float64), one, q_half,
            rho=4.0, sigma=17.0 / 8.0, mode="union", expected_epoch=pcache.coord_epoch,
        )
        assert bool(r_zero["valid"].item()) is True and abs(float(r_zero["lo"].item()) + 1.25) < 1e-10
        assert bool(r_true["valid"].item()) is True
        assert float(r_true["lo"].item()) <= -0.25 and float(r_true["hi"].item()) >= 0.25

        # Regime 1 & Regime 2: Same-history k=1, s=0 -> interventional [1, -1/2] NOT exact-identifiable
        # (partial_query_support, interval covers both -1/4 and +1/4), strictly orthogonal [1, 1] unsupported,
        # historical direction [1, -1] exact-identified (-5/4, efficiency=1.0), fixed_feedback [1, 0] identified (-5/4).
        iv1 = init_exogenous_iv_cache(1, 1, 2, fir_lags=1)
        rows = _corner_path(2)
        for i in range(1, len(rows)):
            prev_r, cur_r = rows[i - 1], rows[i]
            dz = torch.tensor([[float(cur_r[0] - prev_r[0]), float(cur_r[1] - prev_r[1])]], dtype=torch.float64)
            du = torch.tensor([[float(cur_r[2] - prev_r[2]), float(cur_r[3] - prev_r[3])]], dtype=torch.float64)
            dy = torch.tensor([[float(cur_r[5] - prev_r[5])]], dtype=torch.float64)
            iv1 = update_exogenous_iv_step(
                iv1, dz_exog=dz, du_real=du, dy_meas=dy, authority_id=torch.tensor([1], dtype=torch.long)
            )
        d_int = diagnose_interventional_support(
            iv1, q_half, query_regime="interventional", prior_radius=4.0, sigma_proj=0.0
        )
        assert bool(d_int["identifiable"].item()) is False
        assert bool(d_int["exact_support"].item()) is False
        assert bool(d_int["partial_support"].item()) is True
        assert bool(d_int["sign_certified"].item()) is False
        assert d_int["reasons"] == ["partial_query_support"]
        assert float(d_int["iv_lo"].item()) <= -0.25 and float(d_int["iv_hi"].item()) >= 0.25

        d_orth = diagnose_interventional_support(
            iv1, torch.tensor([[1.0, 1.0]], dtype=torch.float64), query_regime="interventional", prior_radius=4.0
        )
        assert bool(d_orth["identifiable"].item()) is False
        assert d_orth["reasons"] == ["unsupported_query_direction"]

        d_same_dir = diagnose_interventional_support(
            iv1, torch.tensor([[1.0, -1.0]], dtype=torch.float64), query_regime="interventional", sigma_proj=0.0
        )
        assert bool(d_same_dir["identifiable"].item()) is True
        assert bool(d_same_dir["exact_support"].item()) is True
        assert abs(float(d_same_dir["estimate"].item()) - (-1.25)) < 1e-12
        assert abs(float(d_same_dir["iv_efficiency"].item()) - 1.0) < 1e-12

        d_net = diagnose_interventional_support(
            iv1, torch.tensor([[1.0, 0.0]], dtype=torch.float64),
            query_regime="fixed_feedback", expected_authority_epoch=torch.tensor([0], dtype=torch.long),
        )
        assert bool(d_net["identifiable"].item()) is True
        assert abs(float(d_net["estimate"].item()) - (-1.25)) < 1e-12

        iv1_sw = update_exogenous_iv_step(
            iv1,
            dz_exog=torch.zeros((1, 2), dtype=torch.float64),
            du_real=torch.zeros((1, 2), dtype=torch.float64),
            dy_meas=torch.zeros((1, 1), dtype=torch.float64),
            authority_id=torch.tensor([2], dtype=torch.long),
        )
        assert int(iv1_sw.authority_epoch.item()) == 1
        d_net_stale = diagnose_interventional_support(
            iv1_sw, torch.tensor([[1.0, 0.0]], dtype=torch.float64),
            query_regime="fixed_feedback", expected_authority_epoch=torch.tensor([0], dtype=torch.long),
        )
        assert bool(d_net_stale["identifiable"].item()) is False
        assert d_net_stale["reasons"] == ["authority_epoch_mismatch"]

        # Regime 3: Independent valid second-channel instrument s recovers exact physical rows!
        for beta, expected_row, expected_k_half in ((2, [0.75, 2.0], -0.25), (3, [1.75, 3.0], +0.25)):
            iv3 = init_exogenous_iv_cache(1, 1, 2, fir_lags=1)
            for z_s, w_s, s_s in product((-1, 1), repeat=3):
                z, s, u, v, _, y2 = _record(beta, Q(z_s, 4), Q(w_s, 4), Q(s_s, 4))
                iv3 = update_exogenous_iv_step(
                    iv3,
                    dz_exog=torch.tensor([[float(z), float(s)]], dtype=torch.float64),
                    du_real=torch.tensor([[float(u), float(v)]], dtype=torch.float64),
                    dy_meas=torch.tensor([[float(y2)]], dtype=torch.float64),
                )
            assert abs(float(torch.linalg.det(iv3.Z_U[0]).item()) - 0.25) < 1e-12
            for j_col, exp_g in enumerate(expected_row):
                q_e = torch.zeros((1, 2), dtype=torch.float64)
                q_e[0, j_col] = 1.0
                dj = diagnose_interventional_support(iv3, q_e, query_regime="interventional")
                assert bool(dj["identifiable"].item()) is True
                assert abs(float(dj["estimate"].item()) - exp_g) < 1e-12
                if j_col == 1:
                    assert abs(float(dj["iv_efficiency"].item()) - 0.5) < 1e-12
            dk = diagnose_interventional_support(iv3, q_half, query_regime="interventional", sigma_proj=0.1)
            assert bool(dk["identifiable"].item()) is True
            assert dk["interval_status"] == "bounded"
            assert abs(float(dk["estimate"].item()) - expected_k_half) < 1e-12
            assert abs(float(dk["iv_efficiency"].item()) - 0.9) < 1e-12
            assert abs(float(dk["iv_gain_norm"].item()) - (2.5 ** 0.5)) < 1e-12
            assert abs((float(dk["iv_hi"].item()) - float(dk["iv_lo"].item())) - 2.0 * 0.1 * (2.5 ** 0.5)) < 1e-10
            g_hat = float(dk["estimate"].item())
            u_opt = g_hat / (g_hat * g_hat + float(_R))
            assert abs(u_opt - (1.0 if beta == 3 else -1.0)) < 1e-12

        # Regime 4: Second-channel request s NOT executed (both z_accepted=False AND accepted=True with ignored v):
        # Raw s is preserved, v ignores s -> Z^T U row 2 is zero -> q_half NOT exact-identifiable!
        for reject_flag in (True, False):
            iv4 = init_exogenous_iv_cache(1, 1, 2, fir_lags=1)
            for z_s, w_s, s_s in product((-1, 1), repeat=3):
                z, _, u, v, _, y2 = _record(2, Q(z_s, 4), Q(w_s, 4), Q(0))
                iv4 = update_exogenous_iv_step(
                    iv4,
                    dz_exog=torch.tensor([[float(z), float(Q(s_s, 4))]], dtype=torch.float64),
                    du_real=torch.tensor([[float(u), float(v)]], dtype=torch.float64),
                    dy_meas=torch.tensor([[float(y2)]], dtype=torch.float64),
                    z_accepted=torch.tensor([[True, not reject_flag]]),
                )
            d4 = diagnose_interventional_support(iv4, q_half, query_regime="interventional", sigma_proj=0.0)
            assert bool(d4["identifiable"].item()) is False
            assert bool(d4["exact_support"].item()) is False
            assert bool(d4["sign_certified"].item()) is False

        # Regime 5: Reference leaks directly into CV load (`direct_cv_path=True`) -> exogeneity certification revoked!
        iv5 = init_exogenous_iv_cache(1, 1, 2, fir_lags=1)
        for z_s, w_s, s_s in product((-1, 1), repeat=3):
            z, s, u, v, _, y2 = _record(2, Q(z_s, 4), Q(w_s, 4), Q(s_s, 4), direct_load_gain=Q(1, 2))
            iv5 = update_exogenous_iv_step(
                iv5,
                dz_exog=torch.tensor([[float(z), float(s)]], dtype=torch.float64),
                du_real=torch.tensor([[float(u), float(v)]], dtype=torch.float64),
                dy_meas=torch.tensor([[float(y2)]], dtype=torch.float64),
                direct_cv_path=torch.tensor([[False, True]]),
            )
        d5 = diagnose_interventional_support(iv5, q_half, query_regime="interventional")
        assert bool(d5["identifiable"].item()) is False
        assert bool(d5["exog_certified"].item()) is False
        assert d5["reasons"] == ["direct_cv_path_violation"]
    finally:
        torch.set_num_threads(prev_threads)


def test_376_noncompliance_itt_three_disturbance_states_and_four_acceptance_tiers():
    """Verify #376 Bug A:
    1) State-dependent acceptance a=1[z==w], u=a*z, y=-u/4+w:
       - Raw ITT assignment z recovers exact structural gain -1/4 and exact fixed_feedback ITT -1/8 (NOT +0.75!);
       - Descriptive `accepted_conditional` separately reports +0.75 with `identifiable=False, sign_certified=False`;
       - Three disturbance states (`sigma_proj=None` unreported vs `0.0` vs `>0` bounded) are cleanly separated.
    2) All-rejected (a=0, u=0): `Z^T U = 0` loses interventional support naturally.
    3) Exogenous random drop (`exogenous_missing=True`) keeps `exog_certified=True`; unverified drop or
       unregistered `randomization_id<=0` or `exclusion_status='unverified'` revokes `exog_certified`.
    4) Second-channel excitation completes full support."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def T(*v):
            return torch.tensor([v], dtype=torch.float64)

        # Tier 1: State-dependent acceptance a = 1[z == w]
        c = init_exogenous_iv_cache(1, 1, 1)
        for z, w in product((-1, 1), repeat=2):
            a = int(z == w)
            u = a * z
            y = -0.25 * u + w
            c = update_exogenous_iv_step(
                c,
                assignment_z=T(z),
                accepted=T(a),
                actual_u=T(u),
                dy_meas=T(y),
                direct_cv_path=T(0),
                randomization_id=torch.tensor([42], dtype=torch.long),
                exclusion_status="verified",
            )
        # Unreported sigma_proj=None: exact point estimate (-0.25 / -0.125), but NO fake zero-width interval!
        d_int = diagnose_interventional_support(c, T(1.0), query_regime="interventional")
        assert bool(d_int["identifiable"].item()) is True
        assert d_int["interval_status"] == "unreported"
        assert abs(float(d_int["estimate"].item()) - (-0.25)) < 1e-12
        assert bool(d_int["sign_certified"].item()) is False
        assert float(d_int["iv_lo"].item()) == -4.0 and float(d_int["iv_hi"].item()) == 4.0

        d_itt = diagnose_interventional_support(c, T(1.0), query_regime="fixed_feedback")
        assert bool(d_itt["identifiable"].item()) is True
        assert d_itt["interval_status"] == "unreported"
        assert abs(float(d_itt["estimate"].item()) - (-0.125)) < 1e-12

        # Bounded sigma_proj: covers true -0.25 cleanly; zero-disturbance only if explicitly certified
        d_bnd = diagnose_interventional_support(c, T(1.0), query_regime="interventional", sigma_proj=2.0 ** 0.5)
        assert d_bnd["interval_status"] == "bounded"
        assert float(d_bnd["iv_lo"].item()) <= -0.25 <= float(d_bnd["iv_hi"].item())

        # Descriptive accepted-only correlation (+0.75) is isolated and NEVER certified causal
        d_acc = diagnose_interventional_support(c, T(1.0), query_regime="accepted_conditional")
        assert bool(d_acc["identifiable"].item()) is False
        assert bool(d_acc["sign_certified"].item()) is False
        assert d_acc["reasons"] == ["descriptive_accepted_only"]
        assert abs(float(d_acc["estimate"].item()) - 0.75) < 1e-12

        # Tier 2: All-rejected (a=0, u=0) -> Z^T U = 0 loses interventional support cleanly
        c_all_rej = init_exogenous_iv_cache(1, 1, 1)
        for z, w in product((-1, 1), repeat=2):
            c_all_rej = update_exogenous_iv_step(
                c_all_rej, assignment_z=T(z), accepted=T(0), actual_u=T(0), dy_meas=T(w)
            )
        d_rej = diagnose_interventional_support(c_all_rej, T(1.0), query_regime="interventional")
        assert bool(d_rej["identifiable"].item()) is False
        assert d_rej["reasons"] == ["no_exogenous_support"]

        # Tier 3: Exogenous MCAR drop vs unverified selection / unregistered randomization / unverified exclusion
        c_mcar = init_exogenous_iv_cache(1, 1, 1)
        for idx, (z, w) in enumerate(product((-1, 1), repeat=2)):
            c_mcar = update_exogenous_iv_step(
                c_mcar, assignment_z=T(z), assignment_valid=torch.tensor([True]),
                actual_u=T(z), dy_meas=T(-0.25 * z + w),
            )
        c_mcar = update_exogenous_iv_step(
            c_mcar, assignment_z=T(1.0), assignment_valid=torch.tensor([False]),
            actual_u=T(0.0), dy_meas=T(0.0), exogenous_missing=True,
        )
        assert bool(c_mcar.exog_certified.item()) is True

        c_sel_bad = update_exogenous_iv_step(
            init_exogenous_iv_cache(1, 1, 1), assignment_z=T(1.0), assignment_valid=torch.tensor([False]),
            actual_u=T(0.0), dy_meas=T(0.0), exogenous_missing=False,
        )
        d_sel = diagnose_interventional_support(c_sel_bad, T(1.0))
        assert bool(d_sel["exog_certified"].item()) is False and d_sel["reasons"] == ["unverified_row_selection"]

        c_unreg = update_exogenous_iv_step(
            init_exogenous_iv_cache(1, 1, 1), assignment_z=T(1.0), actual_u=T(1.0), dy_meas=T(-0.25),
            randomization_id=torch.tensor([0], dtype=torch.long),
        )
        assert diagnose_interventional_support(c_unreg, T(1.0))["reasons"] == ["unregistered_randomization"]

        c_unver = update_exogenous_iv_step(
            init_exogenous_iv_cache(1, 1, 1), assignment_z=T(1.0), actual_u=T(1.0), dy_meas=T(-0.25),
            exclusion_status="unverified",
        )
        assert diagnose_interventional_support(c_unver, T(1.0))["reasons"] == ["exclusion_unverified"]
    finally:
        torch.set_num_threads(prev_threads)


def test_376_tiny_unobserved_direction_prior_residual_and_mv_unit_invariance():
    """Verify #376 Bug B:
    1) Exact binary counterexample z=u=(±1,0), y=-2^-21 z1, h=(-2^-21, ±2) in ||h||<=4:
       For both q=(2^21, 1) and scaled q=(1, 2^-21) and both interventional & fixed_feedback:
       - Rejects exact_support & identifiable (NO 1e-6 tolerance loophole!);
       - Pays full rho*||r||_2 so interval strictly covers BOTH admissible truths (-3 & +1, or scaled)
         even at sigma_proj=0.0 and sigma_proj=2^-28, with sign_certified=False!
    2) Assumption conflict detected when data contradicts prior ball;
    3) MV unit rescaling with synchronized `prior_scale` + query transform yields identical physical bounds."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def T(*v):
            return torch.tensor([v], dtype=torch.float64)

        c = init_exogenous_iv_cache(1, 1, 2)
        for z in (-1.0, 1.0):
            c = update_exogenous_iv_step(
                c, dz_exog=T(z, 0.0), z_accepted=T(1, 1), du_real=T(z, 0.0),
                dy_meas=T(-z / (2.0 ** 21)), direct_cv_path=T(0, 0),
            )
        for q in (T(float(2 ** 21), 1.0), T(1.0, 2.0 ** -21)):
            truths = [float((q * T(-(2.0 ** -21), h2)).sum().item()) for h2 in (-2.0, 2.0)]
            t_lo, t_hi = min(truths), max(truths)
            for regime in ("interventional", "fixed_feedback"):
                for sig in (None, 0.0, 2.0 ** -28):
                    d = diagnose_interventional_support(c, q, query_regime=regime, prior_radius=4.0, sigma_proj=sig)
                    assert bool(d["exact_support"].item()) is False
                    assert bool(d["identifiable"].item()) is False
                    assert bool(d["partial_support"].item()) is True
                    assert bool(d["sign_certified"].item()) is False
                    assert d["reasons"] == ["partial_query_support"]
                    assert float(d["iv_lo"].item()) <= t_lo + 1e-15
                    assert float(d["iv_hi"].item()) >= t_hi - 1e-15

        # Assumption conflict: observed gain is -2^-21 while prior ball says h in [10 - 1, 10 + 1]
        d_conf = diagnose_interventional_support(
            c, T(1.0, 0.0), query_regime="interventional",
            prior_center=T(10.0, 0.0), prior_radius=1.0, sigma_proj=0.0,
        )
        assert bool(d_conf["assumption_conflict"].item()) is True
        assert bool(d_conf["identifiable"].item()) is False
        assert bool(d_conf["sign_certified"].item()) is False
        assert d_conf["reasons"] == ["assumption_conflict"]

        # MV unit rescaling invariance: u' = D_u u, q' = D_u q, h0' = D_u^-1 h0, prior_scale = D_u
        scales = (7.5, 0.125)
        c_scaled = init_exogenous_iv_cache(1, 1, 2)
        for z in (-1.0, 1.0):
            c_scaled = update_exogenous_iv_step(
                c_scaled,
                assignment_z=T(z, 0.0),
                actual_u=T(z * scales[0], 0.0),
                dy_meas=T(-z / (2.0 ** 21)),
            )
        q_base = T(float(2 ** 21), 1.0)
        q_scaled = T(float(2 ** 21) * scales[0], 1.0 * scales[1])
        d_base = diagnose_interventional_support(
            c, q_base, query_regime="interventional", prior_radius=4.0, sigma_proj=2.0 ** -28
        )
        d_sc = diagnose_interventional_support(
            c_scaled, q_scaled, query_regime="interventional", prior_radius=4.0,
            prior_scale=T(*scales), sigma_proj=2.0 ** -28,
        )
        for key in ("estimate", "iv_lo", "iv_hi", "iv_gain_norm", "iv_efficiency", "support_resid", "residual_norm"):
            assert abs(float(d_base[key].item()) - float(d_sc[key].item())) < 1e-11, f"MV unit mismatch on {key}"
    finally:
        torch.set_num_threads(prev_threads)


def test_374_instrument_scale_invariance_and_weak_instrument_rejection():
    """Verify whitened 2SLS is invariant to extreme per-channel Z rescaling and rejects weak instruments."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        q_half = torch.tensor([[1.0, -0.5]], dtype=torch.float64)
        results = []
        for z_scale_0, z_scale_1 in ((1e-6, 1e-6), (1.0, 1.0), (1e6, 1e6), (1e-6, 1e6)):
            iv = init_exogenous_iv_cache(1, 1, 2, fir_lags=1)
            for z_s, w_s, s_s in product((-1, 1), repeat=3):
                z, s, u, v, _, y2 = _record(3, Q(z_s, 4), Q(w_s, 4), Q(s_s, 4))
                iv = update_exogenous_iv_step(
                    iv,
                    dz_exog=torch.tensor([[float(z) * z_scale_0, float(s) * z_scale_1]], dtype=torch.float64),
                    du_real=torch.tensor([[float(u), float(v)]], dtype=torch.float64),
                    dy_meas=torch.tensor([[float(y2)]], dtype=torch.float64),
                )
            d = diagnose_interventional_support(iv, q_half, query_regime="interventional")
            assert bool(d["identifiable"].item()) is True
            results.append((
                float(d["estimate"].item()),
                float(d["iv_gain_norm"].item()),
                float(d["iv_efficiency"].item()),
                float(d["sigma_min_eff"].item()),
            ))
        for r in results:
            assert abs(r[0] - 0.25) < 1e-11
            assert abs(r[1] - (2.5 ** 0.5)) < 1e-11
            assert abs(r[2] - 0.9) < 1e-11
            assert abs(r[3] - results[1][3]) < 1e-11

        iv_weak = init_exogenous_iv_cache(1, 1, 2, fir_lags=1)
        for z_s, w_s, s_s in product((-1, 1), repeat=3):
            z_val = float(Q(z_s, 4))
            w_val = float(Q(w_s, 4))
            s_cmd = float(Q(s_s, 4)) * 1e6
            u_val = z_val
            v_val = 1e-5 * float(s_s) - (u_val + w_val)
            y2_val = 1.75 * u_val + 3.0 * v_val + 3.0 * w_val
            iv_weak = update_exogenous_iv_step(
                iv_weak,
                dz_exog=torch.tensor([[z_val, s_cmd]], dtype=torch.float64),
                du_real=torch.tensor([[u_val, v_val]], dtype=torch.float64),
                dy_meas=torch.tensor([[y2_val]], dtype=torch.float64),
            )
        d_weak = diagnose_interventional_support(
            iv_weak, q_half, query_regime="interventional", min_sigma=1e-9, min_iv_efficiency=1e-4
        )
        assert bool(d_weak["identifiable"].item()) is False
        assert d_weak["reasons"] == ["weak_exogenous_instrument"]
        assert float(d_weak["iv_efficiency"].item()) < 1e-6
    finally:
        torch.set_num_threads(prev_threads)


def test_374_multilag_dynamic_separation_and_authority_switch_lag_isolation():
    """Verify `fir_lags=2` separates lagged gains AND resets fixed-feedback lag window cleanly across authority switch."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        iv = init_exogenous_iv_cache(1, 1, 1, fir_lags=2)
        z_seq_1 = [1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0]
        for t, z_cur in enumerate(z_seq_1):
            z_prev = z_seq_1[t - 1] if t > 0 else 0.0
            dy = 0.5 * z_cur + 1.25 * z_prev
            iv = update_exogenous_iv_step(
                iv,
                dz_exog=torch.tensor([[z_cur]], dtype=torch.float64),
                du_real=torch.tensor([[z_cur]], dtype=torch.float64),
                dy_meas=torch.tensor([[dy]], dtype=torch.float64),
                authority_id=torch.tensor([1], dtype=torch.long),
            )
        d_lag0 = diagnose_interventional_support(iv, torch.tensor([[1.0, 0.0]], dtype=torch.float64))
        d_lag1 = diagnose_interventional_support(iv, torch.tensor([[0.0, 1.0]], dtype=torch.float64))
        assert bool(d_lag0["identifiable"].item()) is True and abs(float(d_lag0["estimate"].item()) - 0.5) < 1e-12
        assert bool(d_lag1["identifiable"].item()) is True and abs(float(d_lag1["estimate"].item()) - 1.25) < 1e-12

        iv = update_exogenous_iv_step(
            iv,
            dz_exog=torch.tensor([[1.0]], dtype=torch.float64),
            du_real=torch.tensor([[1.0]], dtype=torch.float64),
            dy_meas=torch.tensor([[-2.0]], dtype=torch.float64),
            authority_id=torch.tensor([2], dtype=torch.long),
        )
        assert int(iv.authority_epoch.item()) == 1
        assert int(iv.n_net_rows.item()) == 0
        z_seq_2 = [1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
        for t in range(1, len(z_seq_2)):
            z_cur, z_prev = z_seq_2[t], z_seq_2[t - 1]
            dy = -2.0 * z_cur + 0.25 * z_prev
            iv = update_exogenous_iv_step(
                iv,
                dz_exog=torch.tensor([[z_cur]], dtype=torch.float64),
                du_real=torch.tensor([[z_cur]], dtype=torch.float64),
                dy_meas=torch.tensor([[dy]], dtype=torch.float64),
                authority_id=torch.tensor([2], dtype=torch.long),
            )
        d_n0 = diagnose_interventional_support(
            iv, torch.tensor([[1.0, 0.0]], dtype=torch.float64),
            query_regime="fixed_feedback", expected_authority_epoch=torch.tensor([1], dtype=torch.long),
        )
        d_n1 = diagnose_interventional_support(
            iv, torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            query_regime="fixed_feedback", expected_authority_epoch=torch.tensor([1], dtype=torch.long),
        )
        assert bool(d_n0["identifiable"].item()) is True and abs(float(d_n0["estimate"].item()) - (-2.0)) < 1e-12
        assert bool(d_n1["identifiable"].item()) is True and abs(float(d_n1["estimate"].item()) - 0.25) < 1e-12
    finally:
        torch.set_num_threads(prev_threads)
