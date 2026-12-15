"""Regression tests for Issues #379, #381, #382, #383, #384: shadow-mode handoff audit,
in-band & out-of-band clipped PI handback envelope, monotone counterfactual exclusion,
scale/unit sensitivity preview, and timestamped supervisory SP flow-loop comparison."""
from __future__ import annotations

import numpy as np
import pytest

from aio.shadow_handoff import (
    HandbackContract,
    SupervisoryTickContext,
    audit_shadow_handoff_windows,
    check_monotone_counterfactual_exclusion,
    check_pi_handback_necessary_envelope,
    check_velocity_pi_clipped_multistep_envelope,
    compare_flow_loop_three_way,
    preview_missing_target_history_sensitivity,
    preview_scale_and_unit_sensitivity,
)


def test_379_sec171_handback_necessary_envelope_exact_reproduction() -> None:
    """Reproduce exact #379 Comment 1 model-free velocity-PI handback bounds at paper mill sec 171."""
    contract_track = HandbackContract(
        receiver="velocity_pi_track_external",
        kp=0.05,
        ki=0.01,
        recovery_horizon_steps=30,
        pv_band_halfwidth=2.0,
        op_return_target=51.84,
        op_return_halfwidth=0.5,
        kp_rel_unc=0.10,
        ki_rel_unc=0.10,
        v0_abs_tol=0.01,
        drift_per_step=0.01,
        op_lo=0.0,
        op_hi=100.0,
        slew_per_step=2.0,
    )
    e0 = 70.0 - 71.13

    res_orig = check_pi_handback_necessary_envelope(contract=contract_track, v0_proposed=51.68, e0=e0)
    assert res_orig["necessary_condition_violated"] is False
    assert res_orig["is_sufficient_pass_certificate"] is False
    assert res_orig["limits_guaranteed_inactive"] is True

    res_aio = check_pi_handback_necessary_envelope(contract=contract_track, v0_proposed=49.996, e0=e0)
    assert res_aio["necessary_condition_violated"] is True
    assert res_aio["robust_violated"] is True
    assert res_aio["robust_drift_violated"] is True
    assert res_aio["is_sufficient_pass_certificate"] is False
    assert abs(res_aio["reachable_op_interval"][1] - 50.7525) < 1e-3
    assert res_aio["reachable_op_interval"][1] < 51.34
    assert abs(res_aio["min_pv_peak_for_return"] - 3.67857) < 0.02
    assert res_aio["earliest_possible_return_step"] == 60

    contract_60 = HandbackContract(
        receiver="velocity_pi_track_external",
        kp=0.05,
        ki=0.01,
        recovery_horizon_steps=60,
        pv_band_halfwidth=2.0,
        op_return_target=51.84,
        op_return_halfwidth=0.5,
    )
    res_60 = check_pi_handback_necessary_envelope(contract=contract_60, v0_proposed=49.996, e0=e0)
    assert res_60["necessary_condition_violated"] is False
    assert res_60["is_sufficient_pass_certificate"] is False

    # Keep-integrator receiver separates desired jump (~1.5075) from actuator-clipped jump (#382)
    contract_keep = HandbackContract(
        receiver="velocity_pi_keep_integrator",
        kp=0.05,
        ki=0.01,
        recovery_horizon_steps=30,
        pv_band_halfwidth=2.0,
        op_return_target=51.84,
        op_return_halfwidth=0.5,
        slew_per_step=0.5,
    )
    res_keep = check_pi_handback_necessary_envelope(
        contract=contract_keep, v0_proposed=49.996, e0=e0, old_op=51.68
    )
    assert res_keep["is_sufficient_pass_certificate"] is False
    assert abs(res_keep["desired_reverse_jump_lb"] - 1.5075) < 1e-3
    assert abs(res_keep["actuated_reverse_jump_lb"] - 0.5) < 1e-9


def test_382_out_of_band_slew_clipped_recovery_sec1164_not_falsely_excluded() -> None:
    """Reproduce #382 exact paper mill sec 1164 counterexample (|e0|=2.31 > a=0.25, slew=0.05):
    - limits_guaranteed_inactive MUST be False (B = max(|e0|, a) + a = 2.56 -> kp*B = 0.128 > slew 0.05);
    - n=1 exact clipped interval [81.95, 81.95] intersects [81.93, 81.97] -> NOT excluded;
    - Truly unreachable clipped n=1 command (81.80 -> max 81.85 < 81.93) IS excluded;
    - Multi-step n=5 when limits may activate returns indeterminate (NEVER falsely rejects via linear formula)."""
    c1 = HandbackContract(
        receiver="velocity_pi_track_external",
        kp=0.05,
        ki=0.01,
        recovery_horizon_steps=1,
        pv_band_halfwidth=0.25,
        op_return_target=81.95,
        op_return_halfwidth=0.02,
        slew_per_step=0.05,
    )
    # Sec 1164 feasible clipped recovery (both exact 81.9042217 and rounded 81.90)
    for v0 in (81.9042217, 81.90):
        r = check_pi_handback_necessary_envelope(contract=c1, v0_proposed=v0, e0=-2.31)
        assert r["out_of_band_at_handoff"] is True
        assert r["limits_guaranteed_inactive"] is False
        assert r["necessary_condition_violated"] is False
        assert r["verdict"] == "not_excluded_exact_n1_clipped"
        assert r["is_sufficient_pass_certificate"] is False
        assert abs(r["reachable_op_interval"][0] - (v0 + 0.05)) < 1e-9
        assert abs(r["reachable_op_interval"][1] - (v0 + 0.05)) < 1e-9

    # Symmetric positive out-of-band e0=+2.31 with v0=82.00 -> clipped step -0.05 -> 81.95 (feasible!)
    r_pos = check_pi_handback_necessary_envelope(contract=c1, v0_proposed=82.00, e0=+2.31)
    assert r_pos["limits_guaranteed_inactive"] is False
    assert r_pos["necessary_condition_violated"] is False
    assert abs(r_pos["reachable_op_interval"][0] - 81.95) < 1e-9

    # Truly unreachable even WITH slew clipping (81.80 + 0.05 = 81.85 < 81.93)
    r_bad = check_pi_handback_necessary_envelope(contract=c1, v0_proposed=81.80, e0=-2.31)
    assert r_bad["limits_guaranteed_inactive"] is False
    assert r_bad["necessary_condition_violated"] is True
    assert r_bad["verdict"] == "excluded_impossible_exact_n1_clipped"

    # Multi-step n=5 with potentially active slew clip -> indeterminate (never false-reject!)
    c5 = HandbackContract(
        receiver="velocity_pi_track_external",
        kp=0.05,
        ki=0.01,
        recovery_horizon_steps=5,
        pv_band_halfwidth=0.25,
        op_return_target=81.95,
        op_return_halfwidth=0.02,
        slew_per_step=0.05,
    )
    r5 = check_pi_handback_necessary_envelope(contract=c5, v0_proposed=81.90, e0=-2.31)
    assert r5["limits_guaranteed_inactive"] is False
    assert r5["necessary_condition_violated"] is False
    assert r5["verdict"] == "indeterminate_limits_may_activate"
    assert r5["linear_unclipped_reachable_interval"] is not None


def test_381_monotone_counterfactual_exclusion_and_missing_target_sensitivity() -> None:
    """Reproduce #381 exact TCLab rows 11956 (cold exclusion) & 13755 (hot exclusion) + missing-target audit."""
    # Row 11956: T0=36.69, goal=60, logged u=48%, AIO proposed 44.9174%, end temps [50.29, 50.35, 50.39]
    ex_cold = check_monotone_counterfactual_exclusion(
        logged_u_window=[48.0, 48.0, 48.0],
        logged_y_end_window=[50.29, 50.35, 50.39],
        proposed_u=44.9174,
        goal=60.0,
        tol=2.0,
        delta_u=1.0,
        delta_y=1.0,
        delivery_horizon_s=150.0,
    )
    assert ex_cold["excluded"] is True
    assert ex_cold["excluded_too_low"] is True
    assert ex_cold["excluded_too_high"] is False
    assert abs(ex_cold["monotone_cv_bound"] - 51.39) < 1e-9
    assert ex_cold["is_sufficient_pass_certificate"] is False

    # Row 13755: T0=66.34, goal=40, logged u=32%, AIO proposed 35.8348%, end temps [56.15, 56.32, 56.40]
    ex_hot = check_monotone_counterfactual_exclusion(
        logged_u_window=[32.0, 32.0, 32.0],
        logged_y_end_window=[56.15, 56.32, 56.40],
        proposed_u=35.8348,
        goal=40.0,
        tol=2.0,
        delta_u=1.0,
        delta_y=1.0,
        delivery_horizon_s=150.0,
    )
    assert ex_hot["excluded"] is True
    assert ex_hot["excluded_too_high"] is True
    assert abs(ex_hot["monotone_cv_bound"] - 55.15) < 1e-9

    # Missing target history sensitivity on row 13755 (measured=35.835 > 32 vs empty=18.773 < 32 flips direction!)
    sens = preview_missing_target_history_sensitivity(
        proposals_by_proxy={"measured": 35.835, "empty": 18.773, "same": 28.247},
        current_u=32.0,
        logged_u_window=[32.0, 32.0],
        logged_y_end_window=[56.15, 56.32],
        goal=40.0,
        tol=2.0,
    )
    assert sens["historical_target_status"] == "missing_unrecorded"
    assert sens["sign_sensitive_to_missing_target_proxy"] is True
    assert sens["per_proxy"]["measured"]["monotone_check"]["excluded"] is True
    assert sens["per_proxy"]["empty"]["monotone_check"]["excluded"] is False


def test_383_scale_and_unit_sensitivity_preview() -> None:
    """Verify #383 scale preview catches full-span scale=100 without silently mutating user config."""
    def mock_policy(delta_sp: float, sc: float, mult: float) -> float:
        # Scale-invariant normalized policy: outputs move proportional to (delta_sp*mult)/(sc*mult) in eng units
        norm_err = (delta_sp * mult) / (sc * mult)
        return float(np.clip(0.8 * norm_err, -5.0, 5.0))

    p_band = preview_scale_and_unit_sensitivity(
        policy_first_move_fn=mock_policy,
        step_delta=5.0,
        scale=2.0,
        tol=2.0,
        range_lo=0.0,
        range_hi=100.0,
        tracking=True,
        actuator_resolution=0.25,
    )
    assert abs(p_band["step_in_scales"] - 2.5) < 1e-12
    assert p_band["warning"] == ""
    assert p_band["up_exceeds_resolution"] is True
    assert p_band["unit_rescale_max_diff"] < 1e-12
    assert p_band["config_mutated"] is False

    p_span = preview_scale_and_unit_sensitivity(
        policy_first_move_fn=mock_policy,
        step_delta=5.0,
        scale=100.0,
        tol=2.0,
        range_lo=0.0,
        range_hi=100.0,
        tracking=True,
        actuator_resolution=0.25,
    )
    assert abs(p_span["step_in_scales"] - 0.05) < 1e-12
    assert "0.05x scale" in p_span["warning"]
    assert p_span["up_exceeds_resolution"] is False
    assert p_span["config_mutated"] is False


def test_379_shadow_handoff_audit_and_fake_closed_loop_guard() -> None:
    """Verify shadow audit flags calm-SP over-actuation & reverse travel and refuses fake closed-loop horizons."""
    T = 120
    sp = np.full(T, 70.0)
    sp[80:] = 80.0
    pv = np.full(T, 70.5)
    op = np.full(T, 51.68)
    starts = [40, 50, 80]
    prop_6 = np.array([
        [51.68, 50.00, 49.00, 48.31, 48.80, 49.40, 49.90],
        [51.68, 51.60, 51.65, 51.68, 51.68, 51.68, 51.68],
        [51.68, 53.68, 55.68, 57.68, 58.68, 59.68, 60.68],
    ])
    with pytest.raises(ValueError, match="fake closed-loop"):
        audit_shadow_handoff_windows(
            sp=sp, pv=pv, op=op, starts=starts, proposed_op_windows=prop_6,
            horizon_steps=6, verified_min_dead_time_steps=5,
        )
    rep = audit_shadow_handoff_windows(
        sp=sp, pv=pv, op=op, starts=starts, proposed_op_windows=prop_6,
        horizon_steps=6, verified_min_dead_time_steps=6, large_move_thresh=1.0,
    )
    assert rep["is_closed_loop_verified"] is False
    assert rep["assumes_strict_transport_delay"] is True
    assert len(rep["flagged_calm_large_moves"]) == 1
    assert abs(rep["flagged_calm_large_moves"][0]["cand_reverse_travel"] - 1.59) < 1e-9


def test_384_supervisory_context_timestamps_authority_bounds_and_four_way_harness() -> None:
    """Verify #384: SupervisoryTickContext separates previous_measurement_1s (t-1) from
    previous_decision_measurement (t-dt), enforces sp_inner_max_offset authority, reports full
    inner-SP telemetry, and supports same-authority sp_lead_feedforward baseline."""
    seen_ctxs: list[SupervisoryTickContext] = []

    def dir_pol(pv: float, pv_prev: float, sp: float, u_cmd: float, k: int) -> float:
        return 0.25 * (sp - pv)

    def sup_ctx_pol(ctx: SupervisoryTickContext) -> float:
        seen_ctxs.append(ctx)
        if ctx.step >= 3:
            assert ctx.previous_measurement_1s_time_s == float(ctx.step - 1)
            assert ctx.previous_decision_time_s == float(ctx.step - 3)
        return 0.5 * (ctx.external_sp - ctx.inner_sp_current) + 0.15 * (ctx.external_sp - ctx.pv)

    traces: dict = {}
    res = compare_flow_loop_three_way(
        direct_op_policy=dir_pol,
        supervisory_sp_policy_ctx=sup_ctx_pol,
        supervisory_dt=3,
        slew_sp=4.0,
        sp_inner_max_offset=10.0,
        include_sp_lead_baseline=True,
        traces_out=traces,
    )
    assert len(seen_ctxs) > 10
    for scen in ("sp_change", "load_disturbance"):
        assert set(res[scen].keys()) == {"original_pi", "direct_op", "supervisory_sp", "sp_lead_feedforward"}
        for mode in ("supervisory_sp", "sp_lead_feedforward"):
            m = res[scen][mode]
            assert m["inner_sp_max_slew_step"] <= 4.0 + 1e-9
            assert m["inner_sp_max_offset"] <= 10.0 + 1e-9
            if scen == "load_disturbance":
                assert m["inner_sp_min_offset"] >= -10.0 - 1e-9
            else:
                # On sp_change (+15 step > offset 10), inner_sp slews up cleanly without violating
                # slew_sp and once inside [75, 95] stays strictly within [-10, +10].
                tr = traces[scen][mode]
                offsets = [a - b for a, b in zip(tr["inner_sp"][40:], tr["external_sp"][40:])]
                entered = [i for i, o in enumerate(offsets) if o >= -10.0 - 1e-9]
                assert entered, "inner_sp never entered authority window"
                assert all(-10.0 - 1e-9 <= o <= 10.0 + 1e-9 for o in offsets[entered[0]:])
            for k in (
                "inner_sp_peak",
                "inner_sp_travel",
                "inner_sp_max_slew_step",
                "inner_sp_over_tol_steps",
                "inner_sp_final_offset",
            ):
                assert k in m and np.isfinite(m[k])
            tr = traces[scen][mode]
            assert set(tr.keys()) == {"time_s", "external_sp", "inner_sp", "u_cmd", "valve_pos", "pv", "pv_clean"}
            assert len(tr["inner_sp"]) == 240


def test_381_382_383_followup_exact_clipped_dp_constant_hold_scope_and_unit_sheet() -> None:
    """Verify follow-ups on #381, #382, and #383:
      - #382: exact rational piecewise-affine DP matches all 6 paper-mill sec-161/171 rows + sec-1164 + ratcheting;
      - #381: constant_hold_excluded scope & recoverable_by_later_commands='indeterminate...' when max_commands_allowed > 1;
      - #383: callback always receives original-unit (delta_sp, scale_val, mult) and returns dual unit_example_orders.
    """
    # #382 exact clipped multi-step rational DP
    cases = [
        (50.289003043174745, -0.88, 51.875, 2.0, 51.0330, 48, True),
        (50.289003043174745, -0.88, 51.875, 0.10, 51.4190, 29, False),
        (50.289003043174745, -0.88, 51.875, 0.05, 51.2743, 33, True),
        (49.9958460855484, -1.13, 51.84, 2.0, 50.7523, 60, True),
        (49.9958460855484, -1.13, 51.84, 0.10, 51.1363, 37, True),
        (49.9958460855484, -1.13, 51.84, 0.05, 50.9884, 41, True),
    ]
    for u0, e0, tgt, r, exp_hi, exp_earliest, exp_viol in cases:
        c = HandbackContract(
            receiver="velocity_pi_track_external",
            kp=0.05,
            ki=0.01,
            recovery_horizon_steps=30,
            pv_band_halfwidth=2.0,
            op_return_target=tgt,
            op_return_halfwidth=0.50,
            slew_per_step=r,
        )
        res = check_velocity_pi_clipped_multistep_envelope(
            contract=c, v0_proposed=u0, e0=e0, max_horizon_steps=60
        )
        assert res["is_sufficient_pass_certificate"] is False
        assert res["exact_rational_dp"] is True
        assert abs(res["reachable_op_interval"][1] - exp_hi) < 1e-4
        assert res["earliest_possible_return_step"] == exp_earliest
        assert res["necessary_condition_violated"] is exp_viol

    # #381 multi-command constant-hold scope clarity
    r_single = check_monotone_counterfactual_exclusion(
        logged_u_window=[48.0, 48.0],
        logged_y_end_window=[50.29, 50.35, 50.39],
        proposed_u=44.9174,
        goal=60.0,
        tol=2.0,
        max_commands_allowed=1,
    )
    assert r_single["constant_hold_excluded"] is True
    assert r_single["exclusion_scope"] == "constant_hold_only"
    assert r_single["recoverable_by_later_commands"] == "not_applicable_single_command"

    r_two = check_monotone_counterfactual_exclusion(
        logged_u_window=[48.0, 48.0],
        logged_y_end_window=[50.29, 50.35, 50.39],
        proposed_u=44.9174,
        goal=60.0,
        tol=2.0,
        max_commands_allowed=2,
        sustained_compliance_window_s=30.0,
    )
    assert r_two["constant_hold_excluded"] is True
    assert r_two["recoverable_by_later_commands"] == "indeterminate_requires_future_schedule_and_authority"
    assert len(r_two["warnings"]) == 2

    # #383 original-unit callback contract + side-by-side unit_example_orders
    seen_args: list[tuple[float, float, float]] = []

    def cb(d_sp: float, sc: float, mult: float) -> float:
        seen_args.append((d_sp, sc, mult))
        return ((d_sp * mult) / (sc * mult)) * 0.5  # exact unit-invariant move in original units

    p = preview_scale_and_unit_sensitivity(
        policy_first_move_fn=cb,
        step_delta=5.0,
        scale=2.0,
        tol=2.0,
        range_lo=0.0,
        range_hi=100.0,
        unit_check_mult=0.01,
    )
    assert (5.0, 2.0, 0.01) in seen_args  # ALWAYS passed in original units alongside mult
    assert p["unit_example_orders"]["original_units"]["step_delta"] == 5.0
    assert abs(p["unit_example_orders"]["rescaled_units"]["step_delta"] - 0.05) < 1e-12
    assert abs(p["unit_example_orders"]["rescaled_units"]["scale"] - 0.02) < 1e-12
    assert p["unit_rescale_max_diff"] == 0.0
