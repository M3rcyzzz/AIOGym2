"""Regression tests for Issue #386: pre-forward finite guard, state preservation, and sensor recovery."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aio.m2_net import AIOM2Controller, AIOM2Net, NonFiniteObservationError
from aio.m3_net import AIOM3Controller, AIOM3Net
from aio.sensor_recovery import (
    SafeControllerSession,
    SensorRecoveryTracker,
    audit_placeholder_recovery_invariance,
    validate_public_obs_packet,
)


def _make_obs(
    y: np.ndarray,
    y_prev: np.ndarray,
    u: np.ndarray,
    u_prev: np.ndarray,
    known: np.ndarray,
    age_s: np.ndarray,
    *,
    dt: float = 0.1,
    band: float = 0.25,
) -> dict[str, np.ndarray | float | str]:
    ncv, nmv = len(y), len(u)
    pair = np.zeros((ncv, nmv), dtype=np.float32)
    pair[1, 0] = 1.0  # pump 1 -> tank 3
    pair[0, 1] = 1.0  # pump 2 -> tank 1
    return {
        "cv_value": np.asarray(y, dtype=np.float32),
        "cv_prev": np.asarray(y_prev, dtype=np.float32),
        "cv_target": np.asarray([5.0, 3.0], dtype=np.float32),
        "cv_prev_target": np.asarray([5.0, 3.0], dtype=np.float32),
        "cv_lo": np.asarray([0.0, 0.0], dtype=np.float32),
        "cv_hi": np.asarray([10.0, 10.0], dtype=np.float32),
        "cv_band": np.asarray([band, band], dtype=np.float32),
        "cv_tol": np.asarray([band, band], dtype=np.float32),
        "cv_mask": np.ones((ncv,), dtype=np.float32),
        "cv_is_tracked": np.ones((ncv,), dtype=np.float32),
        "cv_is_zone": np.zeros((ncv,), dtype=np.float32),
        "cv_is_dv": np.zeros((ncv,), dtype=np.float32),
        "cv_known": np.asarray(known, dtype=np.float32),
        "cv_age": np.asarray(age_s, dtype=np.float32),
        "cv_priority": np.ones((ncv,), dtype=np.float32),
        "mv_pos": np.asarray(u, dtype=np.float32),
        "mv_prev_pos": np.asarray(u_prev, dtype=np.float32),
        "mv_lo": np.asarray([0.0, 0.0], dtype=np.float32),
        "mv_hi": np.asarray([100.0, 100.0], dtype=np.float32),
        "mv_slew": np.asarray([5.0, 5.0], dtype=np.float32),
        "mv_mask": np.ones((nmv,), dtype=np.float32),
        "pairing": pair,
        "gain_sign": np.ones((nmv,), dtype=np.float32),
        "dt": np.float32(dt),
        "units": "physical",
    }


def _tiny_m2_controller() -> AIOM2Controller:
    torch.manual_seed(0)
    net = AIOM2Net(d=32, n_layers=1, n_heads=2, d_pair=16, n_plan_iters=1)
    net.eval()
    ctl = AIOM2Controller(net, device=torch.device("cpu"), amp=False)
    ctl.reset(SimpleNamespace(units="physical"))
    return ctl


def _tiny_m3_controller() -> AIOM3Controller:
    torch.manual_seed(0)
    net = AIOM3Net(d=32, n_layers=1, n_heads=2, d_pair=16, n_plan_iters=1)
    net.eval()
    ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl.reset(SimpleNamespace(units="physical"))
    return ctl


@pytest.mark.parametrize("make_ctl", [_tiny_m2_controller, _tiny_m3_controller])
def test_386_nan_prev_on_recovery_rejected_pre_forward_and_state_preserved(make_ctl) -> None:
    """Issue #386 core safety test: a NaN in `cv_prev` on recovery tick MUST be rejected BEFORE
    mutating recurrent state so all 16 subsequent finite frames remain 100% valid (16/16, NOT 0/17)."""
    ctl = make_ctl()
    u = np.array([94.549, 51.4162], dtype=np.float32)

    # Warm up 5 normal steps
    for k in range(5):
        obs = _make_obs(
            np.array([5.01, 3.00552]), np.array([5.00, 3.00552]),
            u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]),
        )
        out = ctl.act(obs)
        assert bool(torch.isfinite(out).all())

    # Step 5: dropout on tank 3 (channel 1) with NaN stored in cv_value, known=0 -> still finite!
    obs_drop = _make_obs(
        np.array([5.01, np.nan]), np.array([5.01, 3.00552]),
        u, u, np.array([1.0, 0.0]), np.array([0.0, 0.1]),
    )
    out_drop = ctl.act(obs_drop)
    assert bool(torch.isfinite(out_drop).all())
    step_cnt_before_bad = ctl._step_cnt

    # Step 6 (recovery tick): known=1 with NaN copied into cv_prev[1] -> MUST raise BEFORE state mutation!
    obs_bad_rec = _make_obs(
        np.array([5.01, 2.99105]), np.array([5.01, np.nan]),
        u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]),
    )
    with pytest.raises(NonFiniteObservationError) as exc_info:
        ctl.act(obs_bad_rec)
    assert any("cv_prev[1]" in f for f in exc_info.value.offending_fields)
    assert ctl._step_cnt == step_cnt_before_bad

    # Steps 7..22 (16 subsequent finite frames): session MUST remain 100% healthy & produce 16/16 finite actions!
    valid_after = 0
    for _ in range(16):
        obs_ok = _make_obs(
            np.array([5.00, 2.99105]), np.array([5.01, 2.99105]),
            u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]),
        )
        out = ctl.act(obs_ok)
        assert bool(torch.isfinite(out).all())
        valid_after += 1
    assert valid_after == 16


def test_386_batched_nan_isolation_preserves_batch_state() -> None:
    """In a batch of 2 plants where plant 0 has NaN cv_prev, strict_finite rejects BEFORE mutating
    either plant's state and reports bad_batch_indices == (0,)."""
    ctl = _tiny_m2_controller()
    u = np.array([94.549, 51.4162], dtype=np.float32)
    o0 = _make_obs(np.array([5.0, 3.0]), np.array([5.0, 3.0]), u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]))
    o1 = _make_obs(np.array([5.1, 2.9]), np.array([5.1, 2.9]), u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]))
    batched_ok = {k: (v if k == "units" else np.stack([o0[k], o1[k]], axis=0)) for k, v in o0.items()}
    out_ok = ctl.act(batched_ok)
    assert out_ok.shape == (2, 2) and bool(torch.isfinite(out_ok).all())

    o0_bad = _make_obs(np.array([5.0, 2.99]), np.array([5.0, np.nan]), u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]))
    batched_bad = {k: (v if k == "units" else np.stack([o0_bad[k], o1[k]], axis=0)) for k, v in o0_bad.items()}
    with pytest.raises(NonFiniteObservationError) as exc_info:
        ctl.act(batched_bad)
    assert exc_info.value.bad_batch_indices == (0,)

    # Next healthy batch continues seamlessly without poisoning plant 0 or plant 1
    out_next = ctl.act(batched_ok)
    assert out_next.shape == (2, 2) and bool(torch.isfinite(out_next).all())


def test_386_sensor_recovery_tracker_lifecycle_and_policies() -> None:
    """Verify full dropout -> recovery -> manual -> auto sequence and all 4 recovery policies."""
    # 1. Default require_explicit refuses undeclared gap recovery
    tr_req = SensorRecoveryTracker(2, dt_s=0.1, valid_lo=[0.0, 0.0], valid_hi=[10.0, 10.0])
    r0 = tr_req.prepare_step([5.0, 3.01662])
    assert r0.accepted and r0.channel_relations == ("no_prior_valid", "no_prior_valid")
    r1 = tr_req.prepare_step([5.0, 13.1191])  # out of range -> treated as missing!
    assert r1.accepted and r1.channel_relations == ("adjacent_valid", "missing")
    assert r1.known.tolist() == [1.0, 0.0]
    assert np.isclose(r1.values[1], 3.01662)  # never leaks 13.1191!
    r2 = tr_req.prepare_step([5.0, 2.98838])  # recovery after 2-step gap
    assert not r2.accepted and "undeclared_recovery_policy" in r2.reason
    assert r2.channel_relations == ("adjacent_valid", "recovered_after_gap")
    assert r2.previous_gap_steps == (1, 2)
    assert r2.hold_last_command_verified_feasible is False

    # 2. fresh_zero_delta sets previous=current on recovery (zero fabricated single-step velocity)
    tr_fresh = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="fresh_zero_delta", valid_lo=[0, 0], valid_hi=[10, 10])
    tr_fresh.prepare_step([5.0, 3.01662])
    for oob in (13.1191, 19.9200, 17.7687, 12.1343):
        rm = tr_fresh.prepare_step([5.0, oob])
        assert rm.known.tolist() == [1.0, 0.0]
    r_rec = tr_fresh.prepare_step([5.0, 2.98838])
    assert r_rec.accepted
    assert np.isclose(r_rec.previous[1], 2.98838)
    assert r_rec.multi_step_delta_warning is False

    # 3. hold_last_valid uses last verified valid reading & flags multi_step_delta_warning for gap >= 2
    tr_hold = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="hold_last_valid", valid_lo=[0, 0], valid_hi=[10, 10])
    tr_hold.prepare_step([5.0, 3.01662])
    tr_hold.prepare_step([5.0, np.nan], known_flags=[1, 0])
    r_hold = tr_hold.prepare_step([5.0, 2.98838])
    assert r_hold.accepted
    assert np.isclose(r_hold.previous[1], 3.01662)
    assert r_hold.multi_step_delta_warning is True

    # 4. manual -> auto transition marks manual_return and avoids stale delta
    tr_hold.enter_manual("operator_trim")
    r_man = tr_hold.prepare_step([5.1, 3.05])
    assert not r_man.accepted and r_man.loop_mode == "manual"
    tr_hold.return_to_auto()
    r_ret = tr_hold.prepare_step([5.2, 3.10])
    assert r_ret.accepted and r_ret.channel_relations == ("manual_return", "manual_return")


def test_386_safe_session_reset_warmup_and_placeholder_invariance_audit() -> None:
    """Verify SafeControllerSession pre-forward rejection + reset_and_warmup + full all-MV invariance audit."""
    ctl = _tiny_m2_controller()
    sess = SafeControllerSession(ctl, fallback_authority="existing_regulatory_pi")
    u = np.array([100.0, 52.7017], dtype=np.float32)

    ok_obs = _make_obs(np.array([5.0, 3.01662]), np.array([5.0, 3.01662]), u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]))
    d0 = sess.safe_step(ok_obs)
    assert d0.accepted and d0.action is not None and bool(np.isfinite(d0.action).all())

    bad_obs = _make_obs(np.array([5.0, 2.98838]), np.array([5.0, np.nan]), u, u, np.array([1.0, 1.0]), np.array([0.0, 0.0]))
    d_bad = sess.safe_step(bad_obs)
    assert not d_bad.accepted and d_bad.action is None and d_bad.session_preserved is True
    assert d_bad.fallback_authority == "existing_regulatory_pi"
    assert d_bad.hold_last_command_verified_feasible is False

    # Reset and replay confirmed history succeeds cleanly
    replayed = sess.reset_and_warmup(spec=SimpleNamespace(units="physical"))
    assert replayed["replayed_steps"] == 1 and replayed["session_polluted"] is False

    # End-to-end placeholder invariance audit across ALL actuators (pump 1 AND pump 2) and 16 follow-up steps
    T = 40
    y_traj = np.column_stack([
        5.0 + 0.02 * np.sin(np.arange(T) * 0.2),
        3.0 + 0.015 * np.cos(np.arange(T) * 0.2),
    ])
    y_traj[15, 1] = 3.01662
    y_traj[20, 1] = 2.98838
    valid_ok, errs = validate_public_obs_packet(ok_obs)
    assert valid_ok and errs == []

    def build_obs(k: int, val: np.ndarray, prev: np.ndarray, kn: np.ndarray, age: np.ndarray) -> dict:
        return _make_obs(val, prev, u, u, kn, age, dt=0.1, band=0.25)

    # Compare raw_column_copy (strict_finite=False to observe NaN poisoning & cross-channel drift) vs tracker_safe_session
    def make_unguarded_ctl() -> AIOM2Controller:
        torch.manual_seed(0)
        net = AIOM2Net(d=32, n_layers=1, n_heads=2, d_pair=16, n_plan_iters=1)
        net.eval()
        c = AIOM2Controller(net, device=torch.device("cpu"), amp=False, strict_finite=False)
        c.reset(SimpleNamespace(units="physical"))
        return c

    rep = audit_placeholder_recovery_invariance(
        make_controller=make_unguarded_ctl,
        build_obs=build_obs,
        y_true=y_traj,
        dropout_channel=1,
        dropout_start_idx=16,
        dropout_len=4,
        dt_s=0.1,
        placeholders={"zero": 0.0, "top": 10.0, "raw_oob": 12.1343, "hold": 3.01662, "nan": float("nan")},
        recovery_policy="hold_last_valid",
        followup_steps=16,
        valid_lo=[0.0, 0.0],
        valid_hi=[10.0, 10.0],
    )
    assert rep["raw_valid_post_steps_by_placeholder"]["nan"] == 0  # reproduces 0/17 permanent poisoning
    assert rep["raw_finite_recovery_max_all_mv_diff"] is not None and rep["raw_finite_recovery_max_all_mv_diff"] > 0.0
    assert rep["safe_all_placeholders_identical"] is True
    assert rep["safe_valid_post_steps_by_placeholder"] == {k: 17 for k in rep["placeholders"]}
    assert rep["safe_recovery_max_all_mv_diff"] == 0.0
    assert rep["safe_followup_max_all_mv_diff"] == 0.0


def test_388_missing_callbacks_clock_monotonicity_jitter_and_post_reject_recovery() -> None:
    """Issue #388: disappeared callbacks MUST be caught identically to explicit known=0 gaps under
    fixed_period_snapshot; non-finite/duplicate/backwards clocks reject & preserve state; FP rounding
    & allowed jitter pass cleanly; post-gap next tick stays paused until authorized recovery; RBE mode
    does not falsely declare communication loss solely from unchanged values."""
    # 1. Exact #388 minimal repro: explicit=False (4 vanished callbacks) vs explicit=True (4 known=0)
    results = {}
    for explicit in (False, True):
        r = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap")
        r0 = r.prepare_step([5.13815, 3.00442], time_s=140.3)
        assert r0.accepted
        if explicit:
            for i in range(4):
                rm = r.prepare_step([0.0, 0.0], known_flags=[0, 0], time_s=140.4 + i / 10.0)
                assert rm.accepted
        w = r.prepare_step([5.13862, 3.02243], time_s=140.8)
        results[explicit] = w
        assert w.accepted is False
        assert w.channel_relations == ("recovered_after_gap", "recovered_after_gap")
        assert w.previous_gap_steps == (5, 5)
        assert all(abs(e - 0.5) < 1e-9 for e in w.physical_elapsed_s)
        assert w.awaiting_recovery_authorization is True
        # First tick AFTER gap rejection stays paused until authorized recovery!
        w_next = r.prepare_step([5.140, 3.020], time_s=140.9)
        assert w_next.accepted is False
        assert "awaiting_authorized_recovery_after_gap" in w_next.reason
        assert w_next.awaiting_recovery_authorization is True
        # Authorized recovery explicitly resumes cleanly
        r.acknowledge_recovery(mode="fresh_zero_delta")
        w_res = r.prepare_step([5.141, 3.019], time_s=141.0)
        assert w_res.accepted is True
        assert w_res.nominal_cycle_gap_warning is True
        assert np.allclose(w_res.previous, w_res.values)

    assert results[False].missed_callbacks == 4
    assert results[True].missed_callbacks == 0
    assert abs((results[False].last_controller_run_time_s or 0.0) - 140.3) < 1e-9
    assert abs((results[True].last_controller_run_time_s or 0.0) - 140.7) < 1e-9

    # 2. Normal FP rounding (0.1 increments) & allowed clock jitter pass as adjacent_valid
    r_jit = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap", clock_jitter_tol_frac=0.25)
    t_seq = [140.3, 140.4, 140.5, 140.6, 140.72, 140.8]  # 0.12s jitter <= 0.125s allowed
    for idx, ts in enumerate(t_seq):
        res = r_jit.prepare_step([5.0 + 0.01 * idx, 3.0], time_s=ts)
        assert res.accepted is True
        if idx > 0:
            assert res.channel_relations == ("adjacent_valid", "adjacent_valid")
            assert res.previous_gap_steps == (1, 1)
            assert res.missed_callbacks == 0

    # 3. Non-finite, duplicate, and backwards time_s rejected while preserving trusted state
    r_clk = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap")
    assert r_clk.prepare_step([5.1, 3.0], time_s=140.3).accepted is True
    for bad_t in (float("nan"), float("inf"), 140.3, 140.2):
        rb = r_clk.prepare_step([9.9, 9.9], time_s=bad_t)
        assert rb.accepted is False
    # Next valid in-order tick sees 140.3 preserved (not corrupted by 9.9 or bad_t!)
    r_ok = r_clk.prepare_step([5.2, 3.1], time_s=140.4)
    assert r_ok.accepted is True
    assert r_ok.channel_relations == ("adjacent_valid", "adjacent_valid")
    assert np.allclose(r_ok.previous, [5.1, 3.0], atol=1e-6)

    # 4. Monotonic cycle_seq catches skipped / duplicate / backwards sequence numbers
    r_seq = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap")
    assert r_seq.prepare_step([5.0, 3.0], time_s=10.0, cycle_seq=100).accepted is True
    assert r_seq.prepare_step([5.0, 3.0], time_s=10.1, cycle_seq=100).accepted is False  # duplicate seq
    assert r_seq.prepare_step([5.0, 3.0], time_s=10.1, cycle_seq=99).accepted is False   # backwards seq
    r_skip = r_seq.prepare_step([5.1, 3.1], time_s=10.5, cycle_seq=105)
    assert r_skip.accepted is False
    assert r_skip.previous_gap_steps == (5, 5)
    assert r_skip.missed_callbacks == 4

    # 5. report_by_exception mode: unchanged/irregular update > dt_s is NOT falsely treated as outage
    r_rbe = SensorRecoveryTracker(
        2, dt_s=0.1, recovery_policy="reject_multi_step_gap",
        delivery_mode="report_by_exception", heartbeat_timeout_s=2.0,
    )
    assert r_rbe.prepare_step([5.13815, 3.00442], time_s=140.3).accepted is True
    r_rbe_ok = r_rbe.prepare_step([5.13862, 3.02243], time_s=140.8)  # 0.5s <= 2.0s heartbeat
    assert r_rbe_ok.accepted is True
    assert r_rbe_ok.channel_relations == ("report_by_exception_valid", "report_by_exception_valid")
    assert r_rbe_ok.multi_step_delta_warning is True
    # Duplicate/backwards timestamps are STILL rejected in RBE mode
    assert r_rbe.prepare_step([5.13862, 3.02243], time_s=140.8).accepted is False
    # Exceeding heartbeat_timeout_s DOES trigger gap rejection
    r_rbe_hb = r_rbe.prepare_step([5.14, 3.02], time_s=143.5)
    assert r_rbe_hb.accepted is False
    assert r_rbe_hb.channel_relations == ("recovered_after_gap", "recovered_after_gap")

    # 6. #388 Comment 2: Epoch-shift invariance (Unix epoch +1.8e9 s) for BOTH fixed-period & RBE heartbeat,
    #    exact integer time_ns timebase, and explicit rejection when float64 ULP is too coarse for dt_s!
    for origin in (0.0, 1_800_000_000.0):
        for use_seq in (False, True):
            r_ep = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap")
            assert r_ep.prepare_step(
                [5.13815, 3.00442], time_s=origin + 140.3, cycle_seq=1403 if use_seq else None
            ).accepted is True
            w_ep = r_ep.prepare_step(
                [5.13862, 3.02243], time_s=origin + 140.8, cycle_seq=1408 if use_seq else None
            )
            assert w_ep.accepted is False
            assert w_ep.previous_gap_steps == (5, 5)
            assert w_ep.missed_callbacks == 4
            assert abs((w_ep.physical_elapsed_s[0] or 0.0) - 0.5) < 1e-6

        # RBE heartbeat timeout MUST ALSO be invariant to Unix-epoch origin shift!
        r_rbe_ep = SensorRecoveryTracker(
            2, dt_s=0.1, recovery_policy="reject_multi_step_gap",
            delivery_mode="report_by_exception", heartbeat_timeout_s=0.4,
        )
        assert r_rbe_ep.prepare_step([5.1, 3.0], time_s=origin + 140.3).accepted is True
        w_hb = r_rbe_ep.prepare_step([5.1, 3.0], time_s=origin + 140.8)  # 0.5s > 0.4s heartbeat!
        assert w_hb.accepted is False

    # Integer time_ns exact nanosecond timebase at Unix epoch
    base_ns = 1_800_000_140_300_000_000
    r_ns = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap")
    assert r_ns.prepare_step([5.13815, 3.00442], time_ns=base_ns).accepted is True
    w_ns = r_ns.prepare_step([5.13862, 3.02243], time_ns=base_ns + 500_000_000)
    assert w_ns.accepted is False and w_ns.previous_gap_steps == (5, 5) and w_ns.missed_callbacks == 4

    # Precision-exhaustion guard: float64 at 1e15 has ulp=0.125s >= 0.25*0.1s -> MUST reject cleanly!
    r_coarse = SensorRecoveryTracker(2, dt_s=0.1, recovery_policy="reject_multi_step_gap")
    w_coarse = r_coarse.prepare_step([5.0, 3.0], time_s=1e15)
    assert w_coarse.accepted is False and "insufficient_timestamp_precision" in w_coarse.reason
