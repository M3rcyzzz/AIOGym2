"""Regression & contract tests for #392: timed-delivery contract & opposite-side monotone conflict."""
from __future__ import annotations

import pytest

from aio.shadow_handoff import (
    TimedDeliveryOrder,
    check_timed_delivery_opposite_side_conflict,
    validate_timed_delivery_contract,
)


def test_392_timed_delivery_contract_blocks_unverified_proposals_and_dt_substitution() -> None:
    # Continuous regulation passes normally when dt matches write cadence
    cont = TimedDeliveryOrder(obs_period_s=150.0, next_write_time_s=150.0, delivery_mode="continuous")
    res_c = validate_timed_delivery_contract(cont, policy_supports_delivery_clause=False, encoded_dt_s=150.0)
    assert res_c["accepted"] is True
    assert res_c["mode"] == "continuous_regulation"
    assert res_c["can_certify_timed_delivery"] is False

    # Timed point-sample order at 60s under 150s single-write period MUST be refused by policies
    # lacking a dedicated sampling-window input!
    early = TimedDeliveryOrder(
        obs_period_s=150.0,
        next_write_time_s=150.0,
        sample_window_start_s=60.0,
        sample_window_end_s=60.0,
        delivery_mode="point_sample",
        remaining_writes=1,
        total_travel_budget=70.0,
    )
    res_e = validate_timed_delivery_contract(early, policy_supports_delivery_clause=False, encoded_dt_s=150.0)
    assert res_e["accepted"] is False
    assert res_e["reason"] == "timed_delivery_clause_unsupported_by_public_obs"
    assert res_e["dt_write_period_mismatch"] is False
    assert res_e["is_sufficient_pass_certificate"] is False

    # Faking dt=60 instead of 150 is explicitly rejected even if a future policy supports delivery clauses!
    res_fake = validate_timed_delivery_contract(early, policy_supports_delivery_clause=True, encoded_dt_s=60.0)
    assert res_fake["accepted"] is False
    assert res_fake["dt_write_period_mismatch"] is True
    assert any("do NOT substitute" in w for w in res_fake["warnings"])

    # Future policy with dedicated clause + honest dt=150 is accepted (still not a feasibility certificate)
    res_ok = validate_timed_delivery_contract(early, policy_supports_delivery_clause=True, encoded_dt_s=150.0)
    assert res_ok["accepted"] is True
    assert res_ok["dt_write_period_mismatch"] is False
    assert res_ok["is_sufficient_pass_certificate"] is False

    with pytest.raises(ValueError):
        TimedDeliveryOrder(obs_period_s=150.0, next_write_time_s=150.0, delivery_mode="point_sample")
    with pytest.raises(ValueError):
        TimedDeliveryOrder(
            obs_period_s=150.0,
            next_write_time_s=150.0,
            sample_window_start_s=150.0,
            sample_window_end_s=60.0,
            delivery_mode="window_sustained",
        )


def test_392_tclab_row9109_row4990_and_cbe30338_opposite_side_conflicts() -> None:
    # 1. APMonitor tclab_dyn_data3.txt row 9109: Q1=60% held, goal=50±2°C, t_early≈59.03s (46.36..46.74°C), t_late≈149.20s (55.06..55.32°C)
    #    Published AIO1 outputs 31.15441% twice (point tracking) or 30.37853% twice (zone)
    r9109_exact = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[60.0, 60.0, 60.0],
        logged_y_early_window=[46.36, 46.55, 46.74],
        logged_y_late_window=[55.06, 55.20, 55.32],
        goal=50.0,
        tol=2.0,
        t_early_s=59.032,
        t_late_s=149.196,
        delta_u=0.0,
        delta_y=1.0,
        proposed_u_early=31.15441,
        proposed_u_late=31.15441,
    )
    assert r9109_exact["early_required_side"] == "above_ref"
    assert r9109_exact["late_required_side"] == "below_ref"
    assert abs(r9109_exact["early_monotone_bound"] - 47.74) < 1e-6
    assert abs(r9109_exact["late_monotone_bound"] - 54.06) < 1e-6
    assert r9109_exact["strict_opposite_side_conflict"] is True
    assert r9109_exact["robust_opposite_side_conflict"] is True
    assert r9109_exact["same_proposal_within_tol"] is True
    assert r9109_exact["cannot_jointly_satisfy_both"] is True
    assert r9109_exact["controller_blind_to_sample_time"] is True  # deprecated compat alias
    assert r9109_exact["early_proposal_check"]["excluded_too_low"] is True
    assert r9109_exact["proves_individual_feasibility"] is False

    # Follow-up (#392): saturated equal outputs (e.g., 60±2°C both hitting 70% rail) do NOT prove
    # sample-time blindness — record `same_proposal_within_tol`, saturation, and conflict separately!
    r9109_60_sat = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[60.0],
        logged_y_early_window=[46.36, 46.74],
        logged_y_late_window=[55.06, 55.32],
        goal=60.0,
        tol=2.0,
        t_early_s=60.0,
        t_late_s=150.0,
        delta_u=0.0,
        delta_y=1.0,
        proposed_u_early=70.0,
        proposed_u_late=70.0,
        u_bounds=(0.0, 70.0),
    )
    assert r9109_60_sat["early_required_side"] == "above_ref"
    assert r9109_60_sat["late_required_side"] == "above_ref"
    assert r9109_60_sat["opposite_required_sides"] is False
    assert r9109_60_sat["strict_opposite_side_conflict"] is False
    assert r9109_60_sat["same_proposal_within_tol"] is True
    assert r9109_60_sat["cannot_jointly_satisfy_both"] is False
    assert r9109_60_sat["proposals_saturated"] == {
        "u_bounds": (0.0, 70.0),
        "early": "upper",
        "late": "upper",
        "both_same_bound": True,
    }

    r9109_50_aware = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[60.0],
        logged_y_early_window=[46.36, 46.74],
        logged_y_late_window=[55.06, 55.32],
        goal=50.0,
        tol=2.0,
        t_early_s=60.0,
        t_late_s=150.0,
        delta_u=0.0,
        delta_y=1.0,
        proposed_u_early=70.0,
        proposed_u_late=45.16,
        u_bounds=(0.0, 70.0),
    )
    assert r9109_50_aware["strict_opposite_side_conflict"] is True
    assert r9109_50_aware["same_proposal_within_tol"] is False
    assert r9109_50_aware["cannot_jointly_satisfy_both"] is False
    assert r9109_50_aware["proposals_saturated"]["early"] == "upper"
    assert r9109_50_aware["proposals_saturated"]["late"] is None
    assert r9109_50_aware["proposals_saturated"]["both_same_bound"] is False

    # With ±1 power-point execution uncertainty (delta_u=1.0): 59-61 band cannot prove strict conflict,
    # YET published AIO1's 31.15441% (and zone 30.37853%) is STILL excluded on the early order!
    r9109_du1 = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[60.0],
        logged_y_early_window=[46.36, 46.74],
        logged_y_late_window=[55.06, 55.32],
        goal=50.0,
        tol=2.0,
        t_early_s=59.032,
        t_late_s=149.196,
        delta_u=1.0,
        delta_y=1.0,
        proposed_u_early=30.37853,
        proposed_u_late=30.37853,
    )
    assert r9109_du1["strict_opposite_side_conflict"] is True
    assert r9109_du1["robust_opposite_side_conflict"] is False
    assert r9109_du1["indeterminate_u_band_with_delta_u"] == (59.0, 61.0)
    assert r9109_du1["early_proposal_check"]["excluded_too_low"] is True

    # 2. Row 4990: Q1=43%, goal=40±2°C, upper=36.08 (<38), lower=48.32 (>42), AIO1=24.80198%
    r4990 = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[43.0],
        logged_y_early_window=[35.08],  # +1 margin -> 36.08
        logged_y_late_window=[49.32],   # -1 margin -> 48.32
        goal=40.0,
        tol=2.0,
        t_early_s=60.0,
        t_late_s=300.0,
        delta_u=0.0,
        delta_y=1.0,
        proposed_u_early=24.80198,
        proposed_u_late=24.80198,
    )
    assert r4990["strict_opposite_side_conflict"] is True
    assert r4990["early_proposal_check"]["excluded_too_low"] is True

    # 3. CBE 30338 row 0: Q1=50%, goal=40±2°C, upper=31.25 (<38), lower=47.95 (>42)
    rcbe = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[50.0],
        logged_y_early_window=[30.25],  # +1 margin -> 31.25
        logged_y_late_window=[48.95],   # -1 margin -> 47.95
        goal=40.0,
        tol=2.0,
        t_early_s=60.0,
        t_late_s=300.0,
        delta_u=0.0,
        delta_y=1.0,
    )
    assert rcbe["strict_opposite_side_conflict"] is True
    assert rcbe["proves_individual_feasibility"] is False
