"""Regression & contract tests for #396 (display tolerance decoupling) and #397 (discrete write panel audit)."""
from __future__ import annotations

import pytest

from aio.shadow_handoff import (
    DiscreteWritePanelSpec,
    audit_discrete_write_panel_order,
    check_timed_delivery_opposite_side_conflict,
    quantize_panel_command,
)


def test_396_proposal_tol_never_flips_cannot_jointly_satisfy_both() -> None:
    # APMonitor tclab_dyn_data3.txt row 1994: Q1=20% held 300s, goal=38.8±0.75°C, dy=0.03°C
    # Early (60s): 39.62 -> requires Q1 < 20%; Late (300s): 37.98 -> requires Q1 > 20%.
    # Two distinct proposals (19.25% and 20.25%) satisfy their respective monotone sides!
    for eps in (1e-6, 1.0, 5.0):
        res = check_timed_delivery_opposite_side_conflict(
            logged_u_window=[20.0, 20.0, 20.0],
            logged_y_early_window=[39.62, 39.62, 39.62],
            logged_y_late_window=[37.98, 37.98, 37.98],
            goal=38.8,
            tol=0.75,
            t_early_s=60.0,
            t_late_s=300.0,
            delta_u=0.0,
            delta_y=0.03,
            proposed_u_early=19.25,
            proposed_u_late=20.25,
            u_bounds=(0.0, 70.0),
            proposal_tol=eps,
        )
        assert res["strict_opposite_side_conflict"] is True
        assert res["single_constant_action_cannot_satisfy_both"] is True
        assert res["same_proposal_within_tol"] is (eps >= 1.0)
        assert res["proposals_collapse_to_same_executed_value"] is False
        assert res["early_proposal_check"]["excluded"] is False
        assert res["late_proposal_check"]["excluded"] is False
        assert res["at_least_one_proposal_excluded"] is False
        # Must remain False regardless of display/similarity tolerance!
        assert res["cannot_jointly_satisfy_both"] is False
        assert res["audit_verdict"] == "not_excluded_insufficient_evidence"
        assert res["is_sufficient_pass_certificate"] is False

    # Same proposal (20.0, 20.0) IS excluded under any proposal_tol
    for eps in (1e-6, 1.0):
        res20 = check_timed_delivery_opposite_side_conflict(
            logged_u_window=[20.0],
            logged_y_early_window=[39.62],
            logged_y_late_window=[37.98],
            goal=38.8,
            tol=0.75,
            t_early_s=60.0,
            t_late_s=300.0,
            delta_u=0.0,
            delta_y=0.03,
            proposed_u_early=20.0,
            proposed_u_late=20.0,
            u_bounds=(0.0, 70.0),
            proposal_tol=eps,
        )
        assert res20["proposals_collapse_to_same_executed_value"] is True
        assert res20["at_least_one_proposal_excluded"] is True
        assert res20["cannot_jointly_satisfy_both"] is True

    # When two distinct continuous proposals explicitly quantize to the SAME executed grid value (20.0),
    # passing executed_u_early/late triggers shared-value conflict cleanly regardless of proposal_tol!
    res_q = check_timed_delivery_opposite_side_conflict(
        logged_u_window=[20.0],
        logged_y_early_window=[39.62],
        logged_y_late_window=[37.98],
        goal=38.8,
        tol=0.75,
        t_early_s=60.0,
        t_late_s=300.0,
        delta_u=0.0,
        delta_y=0.03,
        proposed_u_early=19.6,
        proposed_u_late=20.4,
        executed_u_early=20.0,
        executed_u_late=20.0,
        proposal_tol=1e-6,
    )
    assert res_q["same_proposal_within_tol"] is False
    assert res_q["proposals_collapse_to_same_executed_value"] is True
    assert res_q["cannot_jointly_satisfy_both"] is True


def test_397_intaset_row2400_integer_vs_tenth_panel_and_edge_cases() -> None:
    # 1. InTaSet 4T-M1_Testing.xlsx row 2400: Pump 1=100 (held), Pump 2=100 -> AIO1 proposes 99.811115
    #    Tank 1 goal=4.78125 ± 0.15 (upper=4.93125); logged y_end neighborhood [5.29689, 5.32922] ± 0.10 -> [5.19689, 5.42922]
    spec_int = DiscreteWritePanelSpec(
        u_low=0.0,
        u_high=100.0,
        grid_step=1.0,
        grid_origin=0.0,
        rounding="half_up",
        slew_limit=20.0,
        deadband=0.0,
        effective_time_s=0.0,
        writable_mask=[False, True],
    )
    res_int = audit_discrete_write_panel_order(
        u_prev=[100.0, 100.0],
        u_proposed=[100.0, 99.811115],
        spec=spec_int,
        logged_u_window=[[100.0, 100.0], [100.0, 100.0]],
        logged_y_end_window=[5.29689, 5.31000, 5.32922],
        goal=4.78125,
        tol=0.15,
        delta_y=0.10,
        direct_acting=True,
    )
    # 4-column separation: continuous wanted decrease, written stayed at 100, receipt stays unknown!
    assert res_int["u_continuous_proposed"] == pytest.approx([100.0, 99.811115])
    assert res_int["u_written_legal"] == [100.0, 100.0]
    assert res_int["u_confirmed_command"] == [100.0, 100.0]
    assert res_int["u_actual_receipt"] == [None, None]
    assert res_int["receipt_status"] == "unknown"
    assert res_int["panel_quantization"]["channels"][1]["continuous_direction"] == "decrease"
    assert res_int["panel_quantization"]["channels"][1]["move_vanished_on_grid"] is True
    assert res_int["panel_quantization"]["all_channels_unchanged_after_quantization"] is True
    assert res_int["identical_logged_path"] is True
    assert res_int["written_path_excluded_by_logged_record"] is True
    assert res_int["written_path_status"] == "excluded_identical_logged_path_out_of_band"
    assert res_int["cv_envelopes"][0]["exclusion_margin"] == pytest.approx(0.26564, abs=1e-5)
    assert res_int["continuous_monotone_preview"] is not None
    assert res_int["continuous_monotone_preview"]["excluded"] is False
    assert res_int["is_sufficient_pass_certificate"] is False

    # 2. Dual-pump authorization (Pump 1=100, Pump 2=99.825937 -> rounds to 100, 100; excluded on Tank 1)
    spec_dual = DiscreteWritePanelSpec(
        u_low=0.0, u_high=100.0, grid_step=1.0, grid_origin=0.0, rounding="half_up", slew_limit=20.0
    )
    res_dual = audit_discrete_write_panel_order(
        u_prev=[100.0, 100.0],
        u_proposed=[100.0, 99.825937],
        spec=spec_dual,
        logged_u_window=[[100.0, 100.0]],
        logged_y_end_window=[[5.29689, 4.50], [5.32922, 4.55]],
        goal=[4.78125, 4.50],
        tol=[0.15, 0.15],
        delta_y=[0.10, 0.10],
    )
    assert res_dual["u_written_legal"] == [100.0, 100.0]
    assert res_dual["identical_logged_path"] is True
    assert res_dual["written_path_excluded_by_logged_record"] is True

    # 3. Same row 2400 on a 0.1-tick panel -> writes 99.8 (no auto-nudge!), effect becomes unknown!
    spec_tenth = DiscreteWritePanelSpec(
        u_low=0.0,
        u_high=100.0,
        grid_step=0.1,
        grid_origin=0.0,
        rounding="half_up",
        slew_limit=20.0,
        writable_mask=[False, True],
    )
    res_tenth = audit_discrete_write_panel_order(
        u_prev=[100.0, 100.0],
        u_proposed=[100.0, 99.811115],
        spec=spec_tenth,
        logged_u_window=[[100.0, 100.0]],
        logged_y_end_window=[5.29689, 5.32922],
        goal=4.78125,
        tol=0.15,
        delta_y=0.10,
        direct_acting=True,
    )
    assert res_tenth["u_written_legal"] == [100.0, 99.8]
    assert res_tenth["panel_quantization"]["channels"][1]["move_vanished_on_grid"] is False
    assert res_tenth["panel_quantization"]["travel_written_total"] == pytest.approx(0.2)
    assert res_tenth["identical_logged_path"] is False
    assert res_tenth["written_path_excluded_by_logged_record"] is False
    assert res_tenth["written_path_status"] == "effect_unknown_differs_from_logged_path"
    assert res_tenth["is_sufficient_pass_certificate"] is False

    # 4. A 0.6-point move on a 1.0-tick panel MUST cross the tick boundary (never blindly dropped as < 1!)
    q_subtick = quantize_panel_command(
        u_prev=10.0,
        u_proposed=10.6,
        spec=DiscreteWritePanelSpec(u_low=0.0, u_high=100.0, grid_step=1.0, grid_origin=0.0, rounding="half_up"),
    )
    assert q_subtick["u_written_legal"] == [11.0]
    assert q_subtick["all_channels_unchanged_after_quantization"] is False
    assert q_subtick["travel_written_total"] == pytest.approx(1.0)

    # 5. No legal grid point inside authorized range -> must refuse cleanly without fabricating a command
    res_nolegal = audit_discrete_write_panel_order(
        u_prev=0.5,
        u_proposed=0.6,
        spec=DiscreteWritePanelSpec(u_low=0.2, u_high=0.8, grid_step=1.0, grid_origin=0.0),
        logged_u_window=[0.5],
        logged_y_end_window=[5.0],
        goal=5.0,
        tol=0.1,
    )
    assert res_nolegal["panel_quantization"]["can_issue_command"] is False
    assert res_nolegal["u_written_legal"] == [None]
    assert res_nolegal["u_confirmed_command"] == [None]
    assert res_nolegal["written_path_status"] == "cannot_issue_no_legal_grid_point"
