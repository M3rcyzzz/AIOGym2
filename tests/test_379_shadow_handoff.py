"""Regression tests for Issue #379: shadow-mode handoff audit, model-free PI handback envelope,
and 3-way (Original PI vs Direct-OP vs Supervisory SP) dead-time flow-loop comparison."""
from __future__ import annotations

import numpy as np
import pytest

from aio.shadow_handoff import (
    HandbackContract,
    audit_shadow_handoff_windows,
    check_pi_handback_necessary_envelope,
    compare_flow_loop_three_way,
)


def test_379_sec171_handback_necessary_envelope_exact_reproduction() -> None:
    """Reproduce exact #379 Comment 1 model-free velocity-PI handback bounds at paper mill sec 171:
    SP=70, PV=71.13 (e0=-1.13), prev OP=51.68, prior-30s median=51.84 (return band [51.34, 52.34]),
    kp=0.05, ki=0.01, a=2, c=0.5, N=30, public AIO1 v0=49.996 vs original PI v0=51.68."""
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
    e0 = 70.0 - 71.13  # -1.13

    # Original PI command (51.68) is NOT excluded (yet never marked as sufficient pass certificate!)
    res_orig = check_pi_handback_necessary_envelope(contract=contract_track, v0_proposed=51.68, e0=e0)
    assert res_orig["necessary_condition_violated"] is False
    assert res_orig["is_sufficient_pass_certificate"] is False
    assert res_orig["limits_guaranteed_inactive"] is True

    # Public AIO1 one-shot write (49.996): max reachable OP in 30s is ~50.7525 < 51.34!
    res_aio = check_pi_handback_necessary_envelope(contract=contract_track, v0_proposed=49.996, e0=e0)
    assert res_aio["necessary_condition_violated"] is True
    assert res_aio["robust_violated"] is True
    assert res_aio["robust_drift_violated"] is True
    assert res_aio["is_sufficient_pass_certificate"] is False
    assert abs(res_aio["reachable_op_interval"][1] - 50.7525) < 1e-3
    assert res_aio["reachable_op_interval"][1] < 51.34
    assert abs(res_aio["min_pv_peak_for_return"] - 3.67857) < 0.02
    assert res_aio["earliest_possible_return_step"] == 60

    # Allowing N=60 makes 49.996 no longer excluded by the necessary condition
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

    # Keep-integrator receiver: next-step reverse jump lower bound ~ 1.5075 at sec 171
    contract_keep = HandbackContract(
        receiver="velocity_pi_keep_integrator",
        kp=0.05,
        ki=0.01,
        recovery_horizon_steps=30,
        pv_band_halfwidth=2.0,
        op_return_target=51.84,
        op_return_halfwidth=0.5,
    )
    res_keep = check_pi_handback_necessary_envelope(
        contract=contract_keep, v0_proposed=49.996, e0=e0, old_op=51.68
    )
    assert res_keep["is_sufficient_pass_certificate"] is False
    assert abs(res_keep["next_step_reverse_jump_lb"] - 1.5075) < 1e-3


def test_379_shadow_handoff_audit_and_fake_closed_loop_guard() -> None:
    """Verify shadow audit flags calm-SP over-actuation & reverse travel and refuses fake closed-loop horizons."""
    T = 120
    sp = np.full(T, 70.0)
    sp[80:] = 80.0
    pv = np.full(T, 70.5)
    op = np.full(T, 51.68)
    starts = [40, 50, 80]

    # Candidate reverses inside 6-step dead-time window on calm start 40 (51.68 -> 48.31 -> 49.90)
    prop_6 = np.array([
        [51.68, 50.00, 49.00, 48.31, 48.80, 49.40, 49.90],
        [51.68, 51.60, 51.65, 51.68, 51.68, 51.68, 51.68],
        [51.68, 53.68, 55.68, 57.68, 58.68, 59.68, 60.68],
    ])

    # Must refuse horizon > verified_min_dead_time_steps (no fake closed-loop replay!)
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
    assert rep["calm_prior"]["count"] == 2
    assert rep["sp_changed"]["count"] == 1
    assert len(rep["flagged_calm_large_moves"]) == 1
    assert rep["flagged_calm_large_moves"][0]["index"] == 40
    # Reverse travel on window 0: total=(51.68-48.31)+(49.90-48.31)=4.96, net=1.78 -> rev=(4.96-1.78)/2=1.59
    assert abs(rep["flagged_calm_large_moves"][0]["cand_reverse_travel"] - 1.59) < 1e-9


def test_379_independent_three_way_flow_loop_comparison_harness() -> None:
    """Verify independent FOPDT dead-time 3-way harness runs Original PI, Direct-OP, and Supervisory SP."""
    def agg_direct_op(pv: float, pv_prev: float, sp: float, u_cmd: float, k: int) -> float:
        return 0.25 * (sp - pv)

    def gentle_sup_sp(pv: float, pv_prev: float, sp: float, sp_inner: float, k: int) -> float:
        return 0.5 * (sp - sp_inner) + 0.15 * (sp - pv)

    res = compare_flow_loop_three_way(
        direct_op_policy=agg_direct_op,
        supervisory_sp_policy=gentle_sup_sp,
    )
    for scen in ("sp_change", "load_disturbance"):
        assert set(res[scen].keys()) == {"original_pi", "direct_op", "supervisory_sp"}
        for mode, m in res[scen].items():
            for key in ("iae", "rmse", "overshoot", "settle_and_hold_step", "move_count", "cmd_travel", "realized_valve_travel"):
                assert key in m and np.isfinite(m[key]) and m[key] >= 0.0
    # On dead-time flow loop, aggressive 1s direct-OP travels dramatically more than supervisory SP over PI
    assert res["sp_change"]["direct_op"]["cmd_travel"] > res["sp_change"]["supervisory_sp"]["cmd_travel"]
