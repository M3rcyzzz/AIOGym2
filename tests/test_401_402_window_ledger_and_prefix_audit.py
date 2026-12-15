"""Regression & contract tests for #401 (windowed command-travel ledger) and #402 (prefix-matched historical audit)."""
from __future__ import annotations

import pytest

from aio.shadow_handoff import (
    ActuatorWriteEvent,
    WindowTravelPolicy,
    audit_historical_prefix_order,
    quote_windowed_actuator_write,
    summarize_historical_prefix_acceptance_table,
)


# ---------------------------------------------------------------------------
# #401: Windowed shared-actuator command-travel ledger & handoff quote
# ---------------------------------------------------------------------------


def test_401_chemical_flow_row6780_single_writer_vs_same_window_second_write() -> None:
    """Exact #401 row 6780 (21.95 -> 22.05 -> 21.95 on 0.01 grid, 0.10 = 10-tick 1s budget)."""
    policy = WindowTravelPolicy(
        travel_budget_codes=10,
        code_low=0,
        code_high=10000,
        window_mode="fixed_window",
        window_duration=1,
        execution_path_mode="cumulative_writes",
    )

    # 1. Single effective writer: incumbent only PROPOSED 22.05 (not confirmed) -> AIO1 still writes 21.86!
    proposal_only = [
        ActuatorWriteEvent(
            token="inc-prop-6780",
            owner="original",
            epoch=0,
            seq=1,
            effective_time=6780,
            code=2205,
            state="proposal",
        )
    ]
    r_single = quote_windowed_actuator_write(
        start_code=2195,
        events=proposal_only,
        writer="successor",
        epoch=1,
        expected_current_code=2195,
        desired_code=2186,  # 21.95 - 0.093385 -> 21.86
        policy=policy,
        window_start=6780,
        candidate_effective_time=6780,
    )
    assert r_single["status"] == "quote_ok"
    assert r_single["can_quote"] is True
    assert r_single["current_code"] == 2195
    assert r_single["quoted_code"] == 2186
    assert r_single["travel_used_before"] == 0
    assert r_single["travel_remaining_codes"] == 10
    assert r_single["travel_used_after"] == 9
    assert r_single["net_change_after"] == 9
    assert len(r_single["incumbent_proposals_ignored"]) == 1

    # 2. Same-window second write: incumbent CONFIRMED 22.05 -> 10/10 travel used, 0 remaining!
    inc_confirmed = [
        ActuatorWriteEvent(
            token="inc-cmd-6780",
            owner="original",
            epoch=0,
            seq=1,
            effective_time=6780,
            code=2205,
            state="confirmed",
        )
    ]
    # 2a. Pre-proposal budget query (desired_code=None) sees zero remaining budget BEFORE proposing
    r_query = quote_windowed_actuator_write(
        start_code=2195,
        events=inc_confirmed,
        writer="successor",
        epoch=1,
        expected_current_code=2205,
        desired_code=None,
        policy=policy,
        window_start=6780,
        candidate_effective_time=6780,
    )
    assert r_query["status"] == "no_budget_remaining"
    assert r_query["can_quote"] is False
    assert r_query["travel_used_before"] == 10
    assert r_query["travel_remaining_codes"] == 0
    assert r_query["legal_code_bounds"] == (2205, 2205)
    assert r_query["owner_travel_breakdown"] == {"original": 10}
    assert r_query["next_writable_time"] == 6781

    # 2b. Attempting 22.05 -> 21.95 (net=0, total travel=20) is cancelled & flags hidden overflow!
    r_second = quote_windowed_actuator_write(
        start_code=2195,
        events=inc_confirmed,
        writer="successor",
        epoch=1,
        expected_current_code=2205,
        desired_code=2195,
        policy=policy,
        window_start=6780,
        candidate_effective_time=6780,
    )
    assert r_second["status"] == "no_budget_remaining"
    assert r_second["can_quote"] is False
    assert r_second["quoted_code"] is None
    assert r_second["effective_code_after"] == 2205
    assert r_second["was_cancelled_zero_budget"] is True
    assert r_second["unconstrained_total_travel"] == 20
    assert r_second["unconstrained_net_change"] == 0
    assert r_second["unconstrained_exceeds_travel_budget"] is True
    assert r_second["unconstrained_hidden_by_net_change"] is True
    assert r_second["next_writable_time"] == 6781

    # 3. Partial remaining budget (incumbent used 6 -> 2201, successor asks -10 -> 2191): trims to 2197 (-4)!
    inc_partial = [
        ActuatorWriteEvent("inc-6", "original", 0, 1, 6780, 2201, "confirmed"),
    ]
    r_trim = quote_windowed_actuator_write(
        start_code=2195,
        events=inc_partial,
        writer="successor",
        epoch=1,
        expected_current_code=2201,
        desired_code=2191,
        policy=policy,
        window_start=6780,
        candidate_effective_time=6780,
    )
    assert r_trim["status"] == "quote_trimmed_by_remaining_budget"
    assert r_trim["can_quote"] is True
    assert r_trim["legal_code_bounds"] == (2197, 2205)
    assert r_trim["quoted_code"] == 2197
    assert r_trim["travel_used_after"] == 10
    assert r_trim["net_change_after"] == 2
    assert r_trim["was_trimmed_by_remaining_budget"] is True
    assert r_trim["owner_travel_breakdown"] == {"original": 6, "successor": 4}


def test_401_receipt_dedup_pending_order_rejected_overbudget_handoff_and_windows() -> None:
    """All #401 edge cases: dedup, conflict, pending, late/out-of-order, rejected, cross-window, handoff."""
    policy = WindowTravelPolicy(
        travel_budget_codes=10,
        code_low=0,
        code_high=10000,
        window_mode="fixed_window",
        window_duration=1,
    )

    # 1. Duplicate receipt retransmission (identical payload) -> NOT double-charged!
    ev_dup = ActuatorWriteEvent("tok-1", "original", 0, 1, 6780, 2200, "confirmed")
    r_dup = quote_windowed_actuator_write(
        start_code=2195,
        events=[ev_dup, ev_dup],
        writer="successor",
        epoch=1,
        expected_current_code=2200,
        desired_code=2195,
        policy=policy,
        window_start=6780,
    )
    assert r_dup["status"] == "quote_ok"
    assert r_dup["duplicate_tokens_ignored"] == 1
    assert r_dup["travel_used_before"] == 5
    assert r_dup["quoted_code"] == 2195
    assert r_dup["travel_used_after"] == 10

    # 2. Same token with conflicting payload -> fails closed!
    ev_bad = ActuatorWriteEvent("tok-1", "original", 0, 1, 6780, 2201, "confirmed")
    r_conf = quote_windowed_actuator_write(
        start_code=2195,
        events=[ev_dup, ev_bad],
        writer="successor",
        epoch=1,
        expected_current_code=2200,
        desired_code=2195,
        policy=policy,
        window_start=6780,
    )
    assert r_conf["status"] == "receipt_conflict"
    assert r_conf["can_quote"] is False

    # 3. Rejected/cancelled write does NOT charge budget or move anchor
    r_rej = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("tok-r", "original", 0, 1, 6780, 2205, "rejected")],
        writer="successor",
        epoch=1,
        expected_current_code=2195,
        desired_code=2186,
        policy=policy,
        window_start=6780,
    )
    assert r_rej["status"] == "quote_ok"
    assert r_rej["rejected_events_ignored"] == 1
    assert r_rej["quoted_code"] == 2186

    # 4. Pending/unconfirmed write blocks new permission
    r_pend = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("tok-p", "original", 0, 1, 6780, 2205, "pending")],
        writer="successor",
        epoch=1,
        expected_current_code=2195,
        desired_code=2186,
        policy=policy,
        window_start=6780,
    )
    assert r_pend["status"] == "pending_confirmation"
    assert r_pend["can_quote"] is False

    # 5. Late / out-of-order confirmed arrival fails closed
    r_late = quote_windowed_actuator_write(
        start_code=2195,
        events=[
            ActuatorWriteEvent("t2", "original", 0, 2, 6780, 2200, "confirmed"),
            ActuatorWriteEvent("t1", "original", 0, 1, 6780, 2201, "confirmed"),
        ],
        writer="successor",
        epoch=1,
        expected_current_code=2201,
        desired_code=2200,
        policy=policy,
        window_start=6780,
    )
    assert r_late["status"] == "order_violation"

    # 6. Owner/epoch authority conflict and stale anchor
    r_own = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("t0", "original", 1, 1, 6780, 2200, "confirmed")],
        writer="successor",
        epoch=1,
        expected_current_code=2200,
        desired_code=2198,
        policy=policy,
        window_start=6780,
    )
    assert r_own["status"] == "owner_conflict"

    r_stale = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("t0", "original", 0, 1, 6780, 2205, "confirmed")],
        writer="successor",
        epoch=1,
        expected_current_code=2195,  # stale!
        desired_code=2186,
        policy=policy,
        window_start=6780,
    )
    assert r_stale["status"] == "stale_anchor"
    assert r_stale["current_code"] == 2205

    # 7. Already-over-budget incumbent write is preserved (not silently dropped!)
    r_over = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("t-over", "original", 0, 1, 6780, 2210, "confirmed")],
        writer="successor",
        epoch=1,
        expected_current_code=2210,
        desired_code=2205,
        policy=policy,
        window_start=6780,
    )
    assert r_over["status"] == "budget_already_exceeded"
    assert r_over["travel_budget_exceeded_before"] is True
    assert r_over["travel_used_before"] == 15

    # 8. Strict single-writer mode blocks second writer even when budget remains
    pol_sw = WindowTravelPolicy(
        travel_budget_codes=10,
        code_low=0,
        code_high=10000,
        allow_same_window_second_writer=False,
    )
    r_sw = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("t0", "original", 0, 1, 6780, 2198, "confirmed")],
        writer="successor",
        epoch=1,
        expected_current_code=2198,
        desired_code=2195,
        policy=pol_sw,
        window_start=6780,
    )
    assert r_sw["status"] == "single_writer_window_occupied"
    assert r_sw["next_writable_time"] == 6781

    # 9. Cross-window recovery: fixed_window advances to 6781 -> prior event updates anchor, 0 used in 6781!
    r_next = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("t0", "original", 0, 1, 6780, 2205, "confirmed")],
        writer="successor",
        epoch=1,
        expected_current_code=2205,
        desired_code=2195,
        policy=policy,
        window_start=6781,
        candidate_effective_time=6781,
    )
    assert r_next["status"] == "quote_ok"
    assert r_next["window_anchor_code"] == 2205
    assert r_next["travel_used_before"] == 0
    assert r_next["quoted_code"] == 2195

    # 10. Rolling window (duration=1000 ms): blocked at t=6780_500, recovers at t=6781_000!
    pol_roll = WindowTravelPolicy(
        travel_budget_codes=10,
        code_low=0,
        code_high=10000,
        window_mode="rolling_window",
        window_duration=1000,
    )
    ev_ms = [ActuatorWriteEvent("t0", "original", 0, 1, 6780_000, 2205, "confirmed")]
    r_roll_blk = quote_windowed_actuator_write(
        start_code=2195,
        events=ev_ms,
        writer="successor",
        epoch=1,
        expected_current_code=2205,
        desired_code=2195,
        policy=pol_roll,
        candidate_effective_time=6780_500,
    )
    assert r_roll_blk["status"] == "no_budget_remaining"
    assert r_roll_blk["next_writable_time"] == 6781_000

    r_roll_ok = quote_windowed_actuator_write(
        start_code=2195,
        events=ev_ms,
        writer="successor",
        epoch=1,
        expected_current_code=2205,
        desired_code=2195,
        policy=pol_roll,
        candidate_effective_time=6781_000,
    )
    assert r_roll_ok["status"] == "quote_ok"
    assert r_roll_ok["travel_used_before"] == 0
    assert r_roll_ok["quoted_code"] == 2195

    # 11. Final-write-only execution path mode: 2195 -> 2205 -> 2195 has net 0 <= 10!
    pol_final = WindowTravelPolicy(
        travel_budget_codes=10,
        code_low=0,
        code_high=10000,
        execution_path_mode="final_write_only",
    )
    r_fin = quote_windowed_actuator_write(
        start_code=2195,
        events=[ActuatorWriteEvent("t0", "original", 0, 1, 6780, 2205, "confirmed")],
        writer="successor",
        epoch=1,
        expected_current_code=2205,
        desired_code=2195,
        policy=pol_final,
        window_start=6780,
    )
    assert r_fin["status"] == "quote_ok"
    assert r_fin["quoted_code"] == 2195
    assert r_fin["travel_used_after"] == 0


# ---------------------------------------------------------------------------
# #402: Honest prefix-matched historical order audit & acceptance summary table
# ---------------------------------------------------------------------------


def test_402_two_tank_full_pump_partial_prefix_diverged_and_dropout_separation() -> None:
    """Separates exact full-match failure, partial-prefix failure, diverged-unknown, and dropout-unknown."""
    h = 120
    cmd_times = [float(28800 + t) for t in range(h)]
    sns_times = [float(28801 + t) for t in range(h)]

    # 1. PassiveOutflow_0pct Time_s=28800: full pump 255 for all 120s, 0 dropouts, level ~77.255 vs goal 90+-2 (margin 1)
    aud_full = audit_historical_prefix_order(
        order_id="PassiveOutflow_0pct@28800",
        prev_code=255,
        logged_codes=[255] * h,
        candidate_codes=[255] * h,
        logged_y=[76.0] * 90 + [77.255] * 30,
        logged_valid_mask=[True] * h,
        eval_window=(90, 120),
        goal=90.0,
        tol=2.0,
        margin=1.0,
        command_effective_times_s=cmd_times,
        sensor_times_s=sns_times,
        code_low=0,
        code_high=255,
        slew_codes=12,
        direct_acting=True,
    )
    assert aud_full["matched_prefix_length"] == 120
    assert aud_full["exact_full_horizon_match"] is True
    assert aud_full["first_divergence_step"] is None
    assert aud_full["command_clock_last_matched_s"] == 28919.0
    assert aud_full["sensor_clock_last_reusable_s"] == 28920.0
    assert aud_full["full_horizon_no_dropout"] is True
    assert aud_full["eval_window_valid_points"] == 30
    assert aud_full["incumbent_satisfies_customer_permit"] is True
    assert aud_full["outcome_status"] == "excluded_delivery_failure"
    assert aud_full["excluded_by_matched_prefix"] is True
    assert aud_full["first_failure_step"] == 90
    assert aud_full["is_sufficient_pass_certificate"] is False
    lad = aud_full["monotone_dominance_ladder"]
    assert lad is not None
    assert lad["rung1_full_actuator_range"]["excluded"] is True
    assert lad["rung1_full_actuator_range"]["requires_upstream_or_target_change_discussion"] is True
    assert lad["rung1_full_actuator_range"]["do_not_treat_as_imitation_success_sample"] is True
    assert lad["rung2_customer_slew_limit"]["incremental_exclusion_over_rung1"] is False
    assert lad["rung3_after_candidate_first_move"]["incremental_exclusion_over_rung2"] is False

    # 2. Partial matched prefix failure: matches through step 98 (length 99), diverges at step 99, fails at step 90!
    cand_partial = [255] * 99 + [243] * 21
    aud_part = audit_historical_prefix_order(
        order_id="partial_fail",
        prev_code=255,
        logged_codes=[255] * h,
        candidate_codes=cand_partial,
        logged_y=[76.0] * 90 + [77.5] * 30,
        eval_window=(90, 120),
        goal=90.0,
        tol=2.0,
        margin=1.0,
        code_low=0,
        code_high=255,
        slew_codes=12,
    )
    assert aud_part["matched_prefix_length"] == 99
    assert aud_part["first_divergence_step"] == 99
    assert aud_part["first_divergence_logged_code"] == 255
    assert aud_part["first_divergence_candidate_code"] == 243
    assert aud_part["exact_full_horizon_match"] is False
    assert aud_part["excluded_by_matched_prefix"] is True
    assert aud_part["outcome_status"] == "excluded_delivery_failure"
    assert aud_part["first_failure_step"] == 90

    # 3. Diverged order: diverges at step 2 -> counterfactual outcome MUST be unknown (never scored as pass/fail!)
    aud_div = audit_historical_prefix_order(
        order_id="diverged_unknown",
        prev_code=100,
        logged_codes=[110] * h,
        candidate_codes=[110, 110, 108] + [108] * (h - 3),
        logged_y=[45.0] * h,
        eval_window=(90, 120),
        goal=45.0,
        tol=2.0,
        margin=1.0,
        code_low=0,
        code_high=255,
        slew_codes=12,
    )
    assert aud_div["matched_prefix_length"] == 2
    assert aud_div["first_divergence_step"] == 2
    assert aud_div["outcome_status"] == "unknown_diverged_from_logged_inputs"
    assert aud_div["determinable_without_monotone"] is False
    assert aud_div["incumbent_verified_delivery"] is True

    # 4. Exact match with sensor dropout in eval window: stays unknown (never imputed!)
    valid_drop = [True] * h
    valid_drop[105] = False
    aud_drop = audit_historical_prefix_order(
        order_id="exact_with_dropout",
        prev_code=120,
        logged_codes=[125] * h,
        candidate_codes=[125] * h,
        logged_y=[45.0] * h,
        logged_valid_mask=valid_drop,
        eval_window=(90, 120),
        goal=45.0,
        tol=2.0,
        margin=1.0,
        code_low=0,
        code_high=255,
        slew_codes=12,
    )
    assert aud_drop["exact_full_horizon_match"] is True
    assert aud_drop["eval_window_missing_points"] == 1
    assert aud_drop["full_horizon_no_dropout"] is False
    assert aud_drop["incumbent_verified_delivery"] is False
    assert aud_drop["outcome_status"] == "unknown_sensor_dropout_or_margin"


def test_402_passive_outflow_50pct_t12600_three_rung_incremental_ladder() -> None:
    """Exact #402 PassiveOutflow_50pct Time_s=12600: rung 1=False, rung 2=False, rung 3=True (incremental)."""
    h = 120
    logged = [253] + [255] * (h - 1)
    cand = [245] + [255] * (h - 1)  # AIO1 first move = 245 (prev=245); strongest legal continuation = 245, 255, ...
    y = [40.0] * 90 + [40.784] + [41.5] * 29

    # Without monotone assumption: purely unknown after divergence at step 0!
    aud_no_mono = audit_historical_prefix_order(
        prev_code=245,
        logged_codes=logged,
        candidate_codes=cand,
        logged_y=y,
        eval_window=(90, 120),
        goal=45.0,
        tol=2.0,
        margin=1.0,
        code_low=0,
        code_high=255,
        slew_codes=12,
        direct_acting=None,
    )
    assert aud_no_mono["matched_prefix_length"] == 0
    assert aud_no_mono["outcome_status"] == "unknown_diverged_from_logged_inputs"
    assert aud_no_mono["monotone_dominance_ladder"] is None

    # With opt-in monotone assumption: rung 1 & rung 2 do NOT exclude; rung 3 excludes incrementally!
    aud_mono = audit_historical_prefix_order(
        prev_code=245,
        logged_codes=logged,
        candidate_codes=cand,
        logged_y=y,
        eval_window=(90, 120),
        goal=45.0,
        tol=2.0,
        margin=1.0,
        code_low=0,
        code_high=255,
        slew_codes=12,
        direct_acting=True,
    )
    lad = aud_mono["monotone_dominance_ladder"]
    assert lad is not None
    assert lad["rung1_full_actuator_range"]["excluded"] is False
    assert lad["rung2_customer_slew_limit"]["excluded"] is False
    assert lad["rung2_customer_slew_limit"]["incremental_exclusion_over_rung1"] is False
    assert lad["rung3_after_candidate_first_move"]["excluded"] is True
    assert lad["rung3_after_candidate_first_move"]["incremental_exclusion_over_rung2"] is True
    assert lad["rung3_after_candidate_first_move"]["candidate_first_code"] == 245
    assert lad["rung3_after_candidate_first_move"]["alternative_first_move_outcome"] == "unknown"
    assert lad["incremental_exclusion_over_matched_prefix"] is True


def test_402_acceptance_summary_table_reproduces_paired_234_cohort_outer_bounds() -> None:
    """Reproduces #402's 234-order legal cohort outer bounds: +10 without monotone, +9 with monotone."""
    h = 120
    audits = []

    # 69 exact full-pump failures (incumbent failed, candidate matched all 120s and failed)
    for idx in range(69):
        audits.append(
            audit_historical_prefix_order(
                order_id=f"full_fail_{idx}",
                prev_code=255,
                logged_codes=[255] * h,
                candidate_codes=[255] * h,
                logged_y=[76.0] * 90 + [77.0] * 30,
                eval_window=(90, 120),
                goal=90.0,
                tol=2.0,
                margin=1.0,
                code_low=0,
                code_high=255,
                slew_codes=12,
                direct_acting=True,
            )
        )

    # 2 partial matched-prefix failures (incumbent failed at step 90, candidate diverged at step 95)
    for idx in range(2):
        audits.append(
            audit_historical_prefix_order(
                order_id=f"partial_fail_{idx}",
                prev_code=255,
                logged_codes=[255] * h,
                candidate_codes=[255] * 95 + [243] * 25,
                logged_y=[76.0] * 90 + [77.0] * 30,
                eval_window=(90, 120),
                goal=90.0,
                tol=2.0,
                margin=1.0,
                code_low=0,
                code_high=255,
                slew_codes=12,
                direct_acting=True,
            )
        )

    # 1 rung-3 incremental monotone failure (PassiveOutflow_50pct@12600: incumbent failed, candidate diverged at 0)
    audits.append(
        audit_historical_prefix_order(
            order_id="rung3_fail",
            prev_code=245,
            logged_codes=[253] + [255] * (h - 1),
            candidate_codes=[245] + [255] * (h - 1),
            logged_y=[40.0] * 90 + [40.784] + [41.5] * 29,
            eval_window=(90, 120),
            goal=45.0,
            tol=2.0,
            margin=1.0,
            code_low=0,
            code_high=255,
            slew_codes=12,
            direct_acting=True,
        )
    )

    # 9 diverged orders where incumbent did NOT verify delivery (5 failed + 4 uncertain -> potential +9 wins; +1 from rung3 = +10)
    for idx in range(5):
        audits.append(
            audit_historical_prefix_order(
                order_id=f"div_inc_fail_{idx}",
                prev_code=100,
                logged_codes=[110] * h,
                candidate_codes=[112] * h,
                logged_y=[35.0] * h,
                eval_window=(90, 120),
                goal=45.0,
                tol=2.0,
                margin=1.0,
                code_low=0,
                code_high=255,
                slew_codes=12,
                direct_acting=True,
            )
        )
    for idx in range(4):
        audits.append(
            audit_historical_prefix_order(
                order_id=f"div_inc_unc_{idx}",
                prev_code=100,
                logged_codes=[110] * h,
                candidate_codes=[112] * h,
                logged_y=[43.5] * h,  # within +-2 raw, but +-1 margin puts it uncertain (neither clear nor out!)
                eval_window=(90, 120),
                goal=45.0,
                tol=2.0,
                margin=1.0,
                code_low=0,
                code_high=255,
                slew_codes=12,
                direct_acting=True,
            )
        )

    # 153 diverged orders where incumbent verified delivery (clear within goal +- (tol - margin))
    for idx in range(153):
        audits.append(
            audit_historical_prefix_order(
                order_id=f"div_inc_clear_{idx}",
                prev_code=100,
                logged_codes=[110] * h,
                candidate_codes=[112] * h,
                logged_y=[45.0] * h,
                eval_window=(90, 120),
                goal=45.0,
                tol=2.0,
                margin=1.0,
                code_low=0,
                code_high=255,
                slew_codes=12,
                direct_acting=True,
            )
        )

    assert len(audits) == 234

    # Without monotone assumption: 71 excluded, 163 unknown, delta in [-157, +10] (+4.2735%)
    tbl_exact = summarize_historical_prefix_acceptance_table(
        audits, include_monotone_exclusions=False, cohort_name="old_ok_234"
    )
    assert tbl_exact["total_orders"] == 234
    assert tbl_exact["incumbent_permit_compliant_orders"] == 234
    assert tbl_exact["incumbent_delivered_lower"] == 153
    assert tbl_exact["incumbent_delivered_upper"] == 157  # 153 clear + 4 uncertain
    assert tbl_exact["excluded_delivery_failure_orders"] == 71  # 69 exact + 2 partial
    assert tbl_exact["unknown_orders"] == 163
    assert tbl_exact["candidate_delivered_lower"] == 0
    assert tbl_exact["candidate_delivered_upper"] == 163
    assert tbl_exact["delta_delivered_min"] == -157
    assert tbl_exact["delta_delivered_max"] == 10
    assert tbl_exact["delta_rate_pct_max"] == pytest.approx(10.0 / 234.0 * 100.0, abs=1e-4)
    assert tbl_exact["gain_identified"] is False
    assert tbl_exact["matched_prefix_distribution"]["match_ge_120"] == 69
    assert tbl_exact["next_step_guidance"] == "isolated_reversible_testbench_required_for_causal_gain"
    assert tbl_exact["is_sufficient_pass_certificate"] is False

    # With monotone assumption enabled: rung-3 adds 1 exclusion -> 72 excluded, 162 unknown, delta_max drops to +9!
    tbl_mono = summarize_historical_prefix_acceptance_table(
        audits, include_monotone_exclusions=True, cohort_name="old_ok_234_monotone"
    )
    assert tbl_mono["excluded_delivery_failure_orders"] == 72
    assert tbl_mono["unknown_orders"] == 162
    assert tbl_mono["monotone_rung3_incremental_first_move_failures"] == 1
    assert tbl_mono["delta_delivered_min"] == -157
    assert tbl_mono["delta_delivered_max"] == 9
    assert tbl_mono["gain_identified"] is False
