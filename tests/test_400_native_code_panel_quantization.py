"""Regression & contract tests for #400 (native-code panel quantization & float64 ULP boundary drift)."""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from aio.shadow_handoff import (
    DiscreteWritePanelSpec,
    audit_discrete_write_panel_order,
    quantize_panel_command,
)


def test_400_two_tank_reproducer_byte_and_percent_agree() -> None:
    """Exact 10-line reproducer from #400: Two-Tank Baseline_100pct Time_s=3600."""
    a = 36.7395458817482
    for top in (255, 100):
        r = quantize_panel_command(
            u_prev=36 * top / 255,
            u_proposed=a * top / 255,
            spec=DiscreteWritePanelSpec(
                u_low=0,
                u_high=top,
                grid_step=top / 255,
                slew_limit=top / 255,
                rounding="half_up",
            ),
        )
        w = r["u_written_legal"][0]
        assert w is not None
        assert round(w * 255 / top) == 37
        assert r["grid_index_prev"] == [36]
        assert r["grid_index_written"] == [37]
        assert r["all_channels_unchanged_after_quantization"] is False
        assert r["channels"][0]["status"] == "quantized_move_ok"
        assert r["channels"][0]["change_reason"] == "moved_on_grid"
        assert r["u_actual_receipt"] == [None]
        assert r["receipt_status"] == "unknown"


def test_400_native_code_panel_spec_first_class_api() -> None:
    """First-class native-code declaration with exact integer endpoints and rational eng conversion."""
    spec = DiscreteWritePanelSpec(
        native_code_low=0,
        native_code_high=255,
        eng_low=0.0,
        eng_high=100.0,
        slew_codes=1,
        rounding="half_up",
    )
    a_pct = 36.7395458817482 * 100.0 / 255.0

    # Works with prev_native_code alone (no u_prev needed) OR alongside logged raw pct u_prev
    for u_prev_arg in (None, 14.09728031, 36 * 100.0 / 255.0):
        r = quantize_panel_command(
            u_prev=u_prev_arg,
            prev_native_code=36,
            u_proposed=a_pct,
            spec=spec,
        )
        assert r["can_issue_command"] is True
        assert r["native_code_prev"] == [36]
        assert r["native_code_written"] == [37]
        assert r["native_code_confirmed"] == [37]
        assert r["native_code_actual_receipt"] == [None]
        assert r["u_actual_receipt"] == [None]
        assert r["receipt_status"] == "unknown"
        assert r["u_raw_proposed"] == pytest.approx([a_pct])
        assert r["u_written_legal"] == pytest.approx([37 * 100.0 / 255.0])
        assert r["u_confirmed_command"] == pytest.approx([37 * 100.0 / 255.0])
        assert r["all_channels_unchanged_after_quantization"] is False
        assert r["channels"][0]["native_code_legal_bounds"] == (35, 37)
        assert r["channels"][0]["status"] == "quantized_move_ok"
        assert r["channels"][0]["change_reason"] == "moved_on_grid"

    # Actual field readback supplied via native code populates eng equivalent cleanly
    r_rcpt = quantize_panel_command(
        prev_native_code=36,
        u_proposed=a_pct,
        spec=spec,
        actual_receipt_native_code=37,
    )
    assert r_rcpt["receipt_status"] == "received"
    assert r_rcpt["native_code_actual_receipt"] == [37]
    assert r_rcpt["u_actual_receipt"] == pytest.approx([37 * 100.0 / 255.0])


def test_400_exhaustive_256_codes_hold_neighbors_saturation_and_slew_caps() -> None:
    """Exhaustive 256-code sweep for both native-code spec and float 0-100 (step=100/255) spec."""
    native_spec = DiscreteWritePanelSpec(
        native_code_low=0,
        native_code_high=255,
        eng_low=0.0,
        eng_high=100.0,
        slew_codes=1,
        rounding="half_up",
    )
    float_pct_spec = DiscreteWritePanelSpec(
        u_low=0.0,
        u_high=100.0,
        grid_step=100.0 / 255.0,
        slew_limit=100.0 / 255.0,
        rounding="half_up",
    )

    for k in range(256):
        u_prev_pct = k * 100.0 / 255.0
        for d in (-1, 0, 1):
            target_code = min(255, max(0, k + d))
            u_prop_pct = (k + d) * 100.0 / 255.0  # includes out-of-range -1 and 256 for saturation!
            expected_unchanged = target_code == k

            rn = quantize_panel_command(prev_native_code=k, u_proposed=u_prop_pct, spec=native_spec)
            assert rn["native_code_written"] == [target_code], f"native k={k}, d={d}"
            assert rn["all_channels_unchanged_after_quantization"] is expected_unchanged
            if expected_unchanged:
                assert rn["travel_written_total"] == 0.0
                assert rn["channels"][0]["status"] == "held_no_change"
            else:
                assert rn["channels"][0]["status"] == "quantized_move_ok"

            rf = quantize_panel_command(u_prev=u_prev_pct, u_proposed=u_prop_pct, spec=float_pct_spec)
            w_f = rf["u_written_legal"][0]
            assert w_f is not None
            assert round(w_f * 255.0 / 100.0) == target_code, f"float k={k}, d={d}"
            assert rf["grid_index_written"] == [target_code]
            assert rf["all_channels_unchanged_after_quantization"] is expected_unchanged
            if expected_unchanged:
                assert rf["travel_written_total"] == 0.0
                assert rf["channels"][0]["status"] == "held_no_change"
            else:
                assert rf["channels"][0]["status"] == "quantized_move_ok"

    # Multi-tick slew caps matching #400 compare.py: exact 12 ticks vs 5% (=12.75 ticks -> strictly 12!)
    for cap_ticks, expected_max_step in ((12, 12), (12.75, 12)):
        spec_cap = DiscreteWritePanelSpec(
            u_low=0.0,
            u_high=100.0,
            grid_step=100.0 / 255.0,
            slew_limit=cap_ticks * 100.0 / 255.0,
            rounding="half_up",
        )
        for k in range(256):
            for sign in (-1, 1):
                want = min(255, max(0, k + sign * 20))
                exp_code = min(255, max(0, k + sign * expected_max_step))
                r = quantize_panel_command(
                    u_prev=k * 100.0 / 255.0,
                    u_proposed=want * 100.0 / 255.0,
                    spec=spec_cap,
                )
                assert r["grid_index_written"] == [exp_code], f"cap={cap_ticks}, k={k}, sign={sign}"
                assert r["all_channels_unchanged_after_quantization"] is (exp_code == k)


def test_400_exact_half_tick_and_both_sides_all_256_codes() -> None:
    """Exact half-tick (k+0.5) and both sides (k+0.5 +/- delta) across all 255 intervals."""
    for rounding in ("half_up", "half_even"):
        native_spec = DiscreteWritePanelSpec(
            native_code_low=0,
            native_code_high=255,
            eng_low=0.0,
            eng_high=100.0,
            slew_codes=1,
            rounding=rounding,
        )
        float_spec = DiscreteWritePanelSpec(
            u_low=0.0,
            u_high=100.0,
            grid_step=100.0 / 255.0,
            slew_limit=100.0 / 255.0,
            rounding=rounding,
        )
        for k in range(255):
            # Exact half-tick
            u_half = (k + 0.5) * 100.0 / 255.0
            exp_half = (k + 1) if rounding == "half_up" else (k if (k % 2 == 0) else (k + 1))
            rn = quantize_panel_command(prev_native_code=k, u_proposed=u_half, spec=native_spec)
            rf = quantize_panel_command(u_prev=k * 100.0 / 255.0, u_proposed=u_half, spec=float_spec)
            assert rn["native_code_written"] == [exp_half], f"native half {rounding} k={k}"
            assert rf["grid_index_written"] == [exp_half], f"float half {rounding} k={k}"

            # Both sides of half-tick (never snapped to 0.5!)
            for delta in (1e-4, 1e-6, 1e-9):
                u_below = (k + 0.5 - delta) * 100.0 / 255.0
                u_above = (k + 0.5 + delta) * 100.0 / 255.0
                for is_native, res_b, res_a in (
                    (
                        True,
                        quantize_panel_command(prev_native_code=k, u_proposed=u_below, spec=native_spec),
                        quantize_panel_command(prev_native_code=k, u_proposed=u_above, spec=native_spec),
                    ),
                    (
                        False,
                        quantize_panel_command(u_prev=k * 100.0 / 255.0, u_proposed=u_below, spec=float_spec),
                        quantize_panel_command(u_prev=k * 100.0 / 255.0, u_proposed=u_above, spec=float_spec),
                    ),
                ):
                    key = "native_code_written" if is_native else "grid_index_written"
                    assert res_b[key] == [k], f"below delta={delta} k={k} native={is_native}"
                    assert res_b["all_channels_unchanged_after_quantization"] is True
                    assert res_b["channels"][0]["move_vanished_on_grid"] is True
                    assert res_a[key] == [k + 1], f"above delta={delta} k={k} native={is_native}"
                    assert res_a["all_channels_unchanged_after_quantization"] is False


def test_400_nonzero_origins_4_to_20ma_and_offset_native_codes() -> None:
    """Nonzero engineering origin (4-20 mA -> 0-255) and nonzero code origin (1000-1255 -> -10..90)."""
    # 1. 4-20 mA -> 0-255 DAC (both native-code and float grid_origin=4.0)
    spec_ma_native = DiscreteWritePanelSpec(
        native_code_low=0,
        native_code_high=255,
        eng_low=4.0,
        eng_high=20.0,
        slew_codes=1,
        rounding="half_up",
    )
    spec_ma_float = DiscreteWritePanelSpec(
        u_low=4.0,
        u_high=20.0,
        grid_origin=4.0,
        grid_step=16.0 / 255.0,
        slew_limit=16.0 / 255.0,
        rounding="half_up",
    )
    for k in range(256):
        u_prev = 4.0 + k * 16.0 / 255.0
        for d in (-1, 0, 1):
            exp = min(255, max(0, k + d))
            u_prop = 4.0 + (k + d) * 16.0 / 255.0
            rn = quantize_panel_command(prev_native_code=k, u_proposed=u_prop, spec=spec_ma_native)
            rf = quantize_panel_command(u_prev=u_prev, u_proposed=u_prop, spec=spec_ma_float)
            assert rn["native_code_written"] == [exp]
            assert rf["grid_index_written"] == [exp]
            assert rn["all_channels_unchanged_after_quantization"] is (exp == k)
            assert rf["all_channels_unchanged_after_quantization"] is (exp == k)
            assert 4.0 <= float(rf["u_written_legal"][0]) <= 20.0

    # 2. Nonzero code origin (1000..1255 mapped to -10..90)
    spec_offset = DiscreteWritePanelSpec(
        native_code_low=1000,
        native_code_high=1255,
        eng_low=-10.0,
        eng_high=90.0,
        slew_codes=1,
        rounding="half_up",
    )
    for k in (1000, 1036, 1127, 1255):
        for d in (-1, 0, 1):
            exp = min(1255, max(1000, k + d))
            u_prop = -10.0 + (k - 1000 + d) * 100.0 / 255.0
            r = quantize_panel_command(prev_native_code=k, u_proposed=u_prop, spec=spec_offset)
            assert r["native_code_written"] == [exp]
            assert r["all_channels_unchanged_after_quantization"] is (exp == k)


def test_400_genuine_sub_tick_hard_limits_remain_strictly_inward() -> None:
    """Hard caps genuinely smaller than 1 tick MUST NOT be widened to allow crossing a tick."""
    step = 100.0 / 255.0

    # 1. Sub-tick slew_limit (0.39 < 0.392157, 0.999*step, 0.999999*step, 0.999999999*step)
    for cap in (0.39, 0.999 * step, 0.999999 * step, (1.0 - 1e-9) * step):
        for spec in (
            DiscreteWritePanelSpec(
                u_low=0.0, u_high=100.0, grid_step=step, slew_limit=cap, rounding="half_up"
            ),
            DiscreteWritePanelSpec(
                native_code_low=0,
                native_code_high=255,
                eng_low=0.0,
                eng_high=100.0,
                slew_limit=cap,
                rounding="half_up",
            ),
        ):
            r_up = quantize_panel_command(
                u_prev=36 * step, u_proposed=36.8 * step, spec=spec
            )
            r_dn = quantize_panel_command(
                u_prev=36 * step, u_proposed=35.2 * step, spec=spec
            )
            assert r_up["grid_index_written"] == [36], f"cap={cap} must stay inward on +move"
            assert r_up["all_channels_unchanged_after_quantization"] is True
            assert r_up["channels"][0]["move_vanished_on_grid"] is True
            assert r_up["channels"][0]["change_reason"] == "held_clamped_by_authority"
            assert r_dn["grid_index_written"] == [36], f"cap={cap} must stay inward on -move"
            assert r_dn["all_channels_unchanged_after_quantization"] is True
            assert r_dn["channels"][0]["change_reason"] == "held_clamped_by_authority"

    # 2. Sub-tick hard u_high / u_low boundaries
    for margin in (1e-3, 1e-6, 1e-9):
        spec_hi = DiscreteWritePanelSpec(
            native_code_low=0,
            native_code_high=255,
            eng_low=0.0,
            eng_high=100.0,
            u_low=0.0,
            u_high=(37.0 - margin) * step,
            slew_codes=2,
            rounding="half_up",
        )
        r_hi = quantize_panel_command(prev_native_code=36, u_proposed=37.0 * step, spec=spec_hi)
        assert r_hi["native_code_written"] == [36]
        assert r_hi["channels"][0]["native_code_legal_bounds"] == (34, 36)

        spec_lo = DiscreteWritePanelSpec(
            native_code_low=0,
            native_code_high=255,
            eng_low=0.0,
            eng_high=100.0,
            u_low=(35.0 + margin) * step,
            u_high=100.0,
            slew_codes=2,
            rounding="half_up",
        )
        r_lo = quantize_panel_command(prev_native_code=36, u_proposed=35.0 * step, spec=spec_lo)
        assert r_lo["native_code_written"] == [36]
        assert r_lo["channels"][0]["native_code_legal_bounds"] == (36, 38)

    # 3. Exact Decimal / Fraction inputs have ZERO ULP tolerance even at 1e-15 below tick
    spec_exact = DiscreteWritePanelSpec(
        u_low=Decimal("0"),
        u_high=Decimal("0.999999999999999"),
        grid_step=Decimal("1"),
        slew_limit=Decimal("1"),
        rounding="half_up",
    )
    r_ex = quantize_panel_command(u_prev=Decimal("0"), u_proposed=Decimal("0.99"), spec=spec_exact)
    assert r_ex["grid_index_written"] == [0]
    assert r_ex["all_channels_unchanged_after_quantization"] is True

    spec_frac = DiscreteWritePanelSpec(
        u_low=Fraction(0),
        u_high=Fraction(100),
        grid_step=Fraction(100, 255),
        slew_limit=Fraction(100, 255) - Fraction(1, 10**18),
        rounding="half_up",
    )
    r_fr = quantize_panel_command(
        u_prev=Fraction(36 * 100, 255),
        u_proposed=Fraction(37 * 100, 255),
        spec=spec_frac,
    )
    assert r_fr["grid_index_written"] == [36]
    assert r_fr["all_channels_unchanged_after_quantization"] is True


def test_400_audit_identical_path_compares_issued_native_codes() -> None:
    """#397 identical-input exclusion compares the true issued native code on native-code panels."""
    spec = DiscreteWritePanelSpec(
        native_code_low=0,
        native_code_high=255,
        eng_low=0.0,
        eng_high=100.0,
        slew_codes=1,
        rounding="half_up",
    )

    # Case 1: Proposal rounds to code 37 != logged code 36 -> differs from logged path (not excluded)
    res_move = audit_discrete_write_panel_order(
        prev_native_code=36,
        u_proposed=36.7395458817482 * 100.0 / 255.0,
        spec=spec,
        logged_native_code_window=[36, 36, 36],
        logged_y_end_window=[14.8, 14.9, 15.0],
        goal=20.0,
        tol=2.0,
        delta_y=0.1,
        direct_acting=True,
    )
    assert res_move["comparison_basis"] == "native_code"
    assert res_move["native_code_written"] == [37]
    assert res_move["identical_logged_path"] is False
    assert res_move["written_path_excluded_by_logged_record"] is False
    assert res_move["written_path_status"] == "effect_unknown_differs_from_logged_path"
    assert res_move["is_sufficient_pass_certificate"] is False

    # Case 2: Proposal rounds back to code 36 == logged code 36 (even when raw logged CSV pct was 14.09728031)
    res_stay = audit_discrete_write_panel_order(
        prev_native_code=36,
        u_proposed=36.3 * 100.0 / 255.0,
        spec=spec,
        logged_u_window=[14.09728031, 14.09728031, 14.09728031],
        logged_native_code_window=[36, 36, 36],
        logged_y_end_window=[14.8, 14.9, 15.0],
        goal=20.0,
        tol=2.0,
        delta_y=0.1,
        direct_acting=True,
    )
    assert res_stay["comparison_basis"] == "native_code"
    assert res_stay["native_code_written"] == [36]
    assert res_stay["identical_logged_path"] is True
    assert res_stay["written_path_excluded_by_logged_record"] is True
    assert res_stay["written_path_status"] == "excluded_identical_logged_path_out_of_band"
    assert res_stay["is_sufficient_pass_certificate"] is False

    # Case 3: Native-code spec with logged_u_window on exact code floats -> still compares via native_code
    res_inferred = audit_discrete_write_panel_order(
        prev_native_code=36,
        u_proposed=36.3 * 100.0 / 255.0,
        spec=spec,
        logged_u_window=[36 * 100.0 / 255.0, 36 * 100.0 / 255.0],
        logged_y_end_window=[14.8, 15.0],
        goal=20.0,
        tol=2.0,
        delta_y=0.1,
    )
    assert res_inferred["comparison_basis"] == "native_code"
    assert res_inferred["identical_logged_path"] is True
    assert res_inferred["written_path_excluded_by_logged_record"] is True

    # Case 4: Off-grid logged_u_window WITHOUT logged_native_code_window does NOT fabricate rounded code
    res_offgrid = audit_discrete_write_panel_order(
        prev_native_code=36,
        u_proposed=36.3 * 100.0 / 255.0,
        spec=spec,
        logged_u_window=[14.09728031, 14.09728031],
        logged_y_end_window=[14.8, 15.0],
        goal=20.0,
        tol=2.0,
        delta_y=0.1,
    )
    assert res_offgrid["comparison_basis"] == "engineering_value"
    assert res_offgrid["identical_logged_path"] is False


def test_400_validation_errors_on_ambiguous_or_invalid_specs() -> None:
    with pytest.raises(ValueError, match="native_code_low and native_code_high"):
        quantize_panel_command(
            u_prev=0.0,
            u_proposed=1.0,
            spec=DiscreteWritePanelSpec(u_low=0.0, u_high=100.0, native_code_low=0),
        )

    with pytest.raises(ValueError, match="slew_codes requires"):
        quantize_panel_command(
            u_prev=0.0,
            u_proposed=1.0,
            spec=DiscreteWritePanelSpec(u_low=0.0, u_high=100.0, grid_step=1.0, slew_codes=1),
        )

    with pytest.raises(ValueError, match="prev_native_code must contain exact integers"):
        quantize_panel_command(
            prev_native_code=36.5,  # type: ignore[arg-type]
            u_proposed=14.5,
            spec=DiscreteWritePanelSpec(native_code_low=0, native_code_high=255, eng_low=0.0, eng_high=100.0),
        )

    with pytest.raises(ValueError, match="conflicts with native calibration step"):
        quantize_panel_command(
            prev_native_code=36,
            u_proposed=14.5,
            spec=DiscreteWritePanelSpec(
                native_code_low=0,
                native_code_high=255,
                eng_low=0.0,
                eng_high=100.0,
                grid_step=1.0,
            ),
        )
