"""Stateful sensor-dropout recovery, pre-forward finiteness guard, and placeholder-invariance audit (#386).

Pure deployment-side safety hygiene & offline commissioning diagnostics (zero formulas inside any neural
policy, zero changes to model training or weights):
  1. `SensorRecoveryTracker`: explicit per-channel state machine distinguishing `adjacent_valid`,
     `recovered_after_gap`, `no_prior_valid`, `missing`, and `manual_return`. Never copies untrusted
     historian placeholder cells (`NaN`, `0`, `top`, out-of-range raw readings) into dropout or recovery
     frames; enforces an explicit `recovery_policy` (`"require_explicit"`, `"fresh_zero_delta"`,
     `"hold_last_valid"`, `"reject_multi_step_gap"`) and explicitly tracks `fallback_authority`
     without assuming holding the last command is automatically feasible.
  2. `SafeControllerSession`: validates all active observation fields BEFORE calling any stateful
     controller (`AIOM2Controller`, `AIOM3Controller`, `modeling_aio.Controller`), returning a structured
     `StepDecision` with reason on invalid input while preserving the last verified recurrent state,
     blocking non-finite actions from reaching actuators, and supporting `reset_and_warmup()` from
     confirmed finite history.
  3. `audit_placeholder_recovery_invariance`: offline commissioning check verifying that different
     historian placeholders produce identical recommendations across ALL actuators (including un-paired
     cross-coupled channels) on the recovery tick AND across subsequent valid ticks.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

import numpy as np

RecoveryPolicy = Literal[
    "require_explicit",
    "fresh_zero_delta",
    "hold_last_valid",
    "reject_multi_step_gap",
]
DeliveryMode = Literal[
    "fixed_period_snapshot",
    "report_by_exception",
]
ChannelRelation = Literal[
    "missing",
    "adjacent_valid",
    "recovered_after_gap",
    "no_prior_valid",
    "manual_return",
    "report_by_exception_valid",
]


def _clock_fp_eps(t_a: float, t_b: float) -> float:
    """Floating-point endpoint representation bound for `t_a - t_b` (NEVER scales with `1e-9 * |t|`, #388)."""
    return 4.0 * (math.ulp(float(t_a)) + math.ulp(float(t_b)))


def _to_1d_float(x: Any, n: int, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((n,), float(arr), dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(f"{name} expected length {n}, got {arr.shape[0]}")
    return arr


@dataclass
class RecoveryFrameResult:
    """Output of `SensorRecoveryTracker.prepare_step()` for one control tick."""

    accepted: bool
    reason: str
    values: np.ndarray
    previous: np.ndarray
    known: np.ndarray
    age_seconds: np.ndarray
    channel_relations: tuple[ChannelRelation, ...]
    previous_gap_steps: tuple[Optional[int], ...]
    multi_step_delta_warning: bool
    nominal_cycle_gap_warning: bool
    loop_mode: str
    fallback_authority: str
    hold_last_command_verified_feasible: bool = False
    warnings: tuple[str, ...] = ()
    delivery_mode: DeliveryMode = "fixed_period_snapshot"
    physical_elapsed_s: tuple[Optional[float], ...] = ()
    missed_callbacks: int = 0
    last_controller_run_time_s: Optional[float] = None
    elapsed_since_controller_run_s: Optional[float] = None
    awaiting_recovery_authorization: bool = False


class SensorRecoveryTracker:
    """Per-channel sensor dropout, missing-callback clock-gap, manual-takeover, and auto-return tracker (#386, #388).

    Maintains each CV's last verified valid reading, monotonic control clock / cycle sequence, and last
    actual controller run timestamp independently of raw historian placeholders.
      - `delivery_mode="fixed_period_snapshot"` (default): detects multi-step gaps from BOTH explicit
        `known=0` ticks AND disappeared callbacks (elapsed `time_s` exceeding `dt_s + jitter_tol` or
        skipped `cycle_seq`), rejecting non-finite / duplicate / backwards clocks while preserving
        the last trusted state intact.
      - `delivery_mode="report_by_exception"`: for change-notification protocols (e.g. OPC UA
        subscriptions) where unchanged values are not republished every `dt_s`; validates clock
        monotonicity and explicit `known_flags` / optional `heartbeat_timeout_s` without falsely
        declaring communication loss solely from value invariance.
    """

    def __init__(
        self,
        ncv: int,
        *,
        dt_s: float,
        recovery_policy: RecoveryPolicy = "require_explicit",
        delivery_mode: DeliveryMode = "fixed_period_snapshot",
        clock_jitter_tol_frac: float = 0.25,
        clock_jitter_tol_s: Optional[float] = None,
        heartbeat_timeout_s: Optional[float] = None,
        auto_resume_after_gap_reject: bool = False,
        valid_lo: Optional[Sequence[float]] = None,
        valid_hi: Optional[Sequence[float]] = None,
        fallback_authority: str = "operator_specified_fallback_required",
    ) -> None:
        if int(ncv) < 1:
            raise ValueError(f"ncv must be >= 1, got {ncv}")
        if float(dt_s) <= 0.0 or not np.isfinite(float(dt_s)):
            raise ValueError(f"dt_s must be finite and > 0, got {dt_s}")
        if recovery_policy not in (
            "require_explicit",
            "fresh_zero_delta",
            "hold_last_valid",
            "reject_multi_step_gap",
        ):
            raise ValueError(f"Unsupported recovery_policy={recovery_policy!r}")
        if delivery_mode not in ("fixed_period_snapshot", "report_by_exception"):
            raise ValueError(f"Unsupported delivery_mode={delivery_mode!r}")
        if clock_jitter_tol_s is not None and (not np.isfinite(float(clock_jitter_tol_s)) or float(clock_jitter_tol_s) < 0.0):
            raise ValueError(f"clock_jitter_tol_s must be finite and >= 0, got {clock_jitter_tol_s}")
        if not np.isfinite(float(clock_jitter_tol_frac)) or float(clock_jitter_tol_frac) < 0.0 or float(clock_jitter_tol_frac) >= 0.5:
            raise ValueError(f"clock_jitter_tol_frac must be in [0, 0.5), got {clock_jitter_tol_frac}")
        if heartbeat_timeout_s is not None and (not np.isfinite(float(heartbeat_timeout_s)) or float(heartbeat_timeout_s) <= 0.0):
            raise ValueError(f"heartbeat_timeout_s must be finite and > 0, got {heartbeat_timeout_s}")
        self.ncv = int(ncv)
        self.dt_s = float(dt_s)
        self.recovery_policy: RecoveryPolicy = recovery_policy
        self.delivery_mode: DeliveryMode = delivery_mode
        self.clock_jitter_tol_frac = float(clock_jitter_tol_frac)
        self.clock_jitter_tol_s = float(clock_jitter_tol_s) if clock_jitter_tol_s is not None else None
        self.heartbeat_timeout_s = float(heartbeat_timeout_s) if heartbeat_timeout_s is not None else None
        self.auto_resume_after_gap_reject = bool(auto_resume_after_gap_reject)
        self.valid_lo = _to_1d_float(valid_lo, self.ncv, "valid_lo") if valid_lo is not None else None
        self.valid_hi = _to_1d_float(valid_hi, self.ncv, "valid_hi") if valid_hi is not None else None
        self.fallback_authority = str(fallback_authority)
        self.reset()

    def _effective_jitter_tol_s(self) -> float:
        return self.clock_jitter_tol_s if self.clock_jitter_tol_s is not None else self.clock_jitter_tol_frac * self.dt_s

    def reset(self) -> None:
        self._last_valid_val = np.full((self.ncv,), np.nan, dtype=np.float64)
        self._last_valid_t = np.full((self.ncv,), np.nan, dtype=np.float64)
        self._last_valid_ns: list[Optional[int]] = [None] * self.ncv
        self._last_valid_step = np.full((self.ncv,), -1, dtype=np.int64)
        self._last_valid_seq = np.full((self.ncv,), -1, dtype=np.int64)
        self._prev_tick_valid = np.zeros((self.ncv,), dtype=bool)
        self._step_idx = 0
        self._last_seen_time_s: Optional[float] = None
        self._last_seen_ns: Optional[int] = None
        self._last_seen_seq: Optional[int] = None
        self._last_controller_run_time_s: Optional[float] = None
        self._mode: Literal["auto", "manual"] = "auto"
        self._just_returned_from_manual = False
        self._manual_reason = ""
        self._awaiting_recovery_auth = False
        self._pending_recovery_mode: Optional[Literal["continue", "fresh_zero_delta"]] = None

    def acknowledge_recovery(
        self,
        *,
        mode: Literal["reset", "continue", "fresh_zero_delta"] = "fresh_zero_delta",
        new_recovery_policy: Optional[RecoveryPolicy] = None,
    ) -> None:
        """Explicitly authorize resuming after a gap rejection (`reset`, `fresh_zero_delta`, or `continue`)."""
        if new_recovery_policy is not None:
            if new_recovery_policy not in (
                "require_explicit",
                "fresh_zero_delta",
                "hold_last_valid",
                "reject_multi_step_gap",
            ):
                raise ValueError(f"Unsupported recovery_policy={new_recovery_policy!r}")
            self.recovery_policy = new_recovery_policy
        if mode == "reset":
            self.reset()
        elif mode in ("continue", "fresh_zero_delta"):
            self._awaiting_recovery_auth = False
            self._pending_recovery_mode = mode
        else:
            raise ValueError(f"Unsupported acknowledge_recovery mode={mode!r}")

    def enter_manual(self, reason: str = "operator_manual_takeover") -> None:
        """Transition loop to manual authority (records reason; pauses automatic continuity assumptions)."""
        self._mode = "manual"
        self._manual_reason = str(reason)
        self._just_returned_from_manual = False

    def return_to_auto(self) -> None:
        """Return from manual to automatic authority; marks next tick as `manual_return`."""
        self._mode = "auto"
        self._just_returned_from_manual = True
        self._awaiting_recovery_auth = False

    def _validate_clock(
        self,
        time_s: Optional[float],
        cycle_seq: Optional[int],
        time_ns: Optional[int] = None,
    ) -> tuple[bool, str, float, Optional[int], Optional[int]]:
        """Validate clock, integer nanosecond timebase & sequence monotonicity BEFORE mutating any state (#388)."""
        if cycle_seq is not None:
            if isinstance(cycle_seq, bool):
                return False, "invalid_cycle_seq_bool", 0.0, None, None
            try:
                seq_f = float(cycle_seq)
            except (TypeError, ValueError):
                return False, "invalid_cycle_seq_non_numeric", 0.0, None, None
            if not np.isfinite(seq_f) or int(seq_f) != seq_f:
                return False, f"invalid_cycle_seq ({cycle_seq!r})", 0.0, None, None
            seq_i = int(seq_f)
            if self._last_seen_seq is not None and seq_i <= self._last_seen_seq:
                return (
                    False,
                    f"non_monotonic_cycle_seq: got {seq_i} <= last_seen {self._last_seen_seq} (last trusted state preserved)",
                    0.0,
                    None,
                    None,
                )
        else:
            seq_i = None

        ns_i: Optional[int] = None
        if time_ns is not None:
            if isinstance(time_ns, bool) or not isinstance(time_ns, (int, np.integer)):
                return False, f"invalid_time_ns ({time_ns!r}; expected exact integer nanoseconds)", 0.0, None, None
            ns_i = int(time_ns)
            if self._last_seen_ns is not None and ns_i <= self._last_seen_ns:
                kind = "duplicate_time_ns" if ns_i == self._last_seen_ns else "backwards_time_ns"
                return (
                    False,
                    f"{kind}: got {ns_i} <= last_seen {self._last_seen_ns} (last trusted state preserved)",
                    0.0,
                    None,
                    None,
                )
            t_val = float(ns_i) * 1e-9
            return True, "ok", t_val, seq_i, ns_i

        if time_s is not None:
            try:
                t_val = float(time_s)
            except (TypeError, ValueError):
                return False, f"invalid_time_s_non_numeric ({time_s!r})", 0.0, None, None
            if not np.isfinite(t_val):
                return False, f"invalid_non_finite_time_s ({time_s!r}; last trusted state preserved)", 0.0, None, None
            # Precision-exhaustion guard (#388): reject when float64 ULP can no longer separate dt_s cleanly
            if seq_i is None and 4.0 * math.ulp(t_val) >= 0.25 * self.dt_s:
                return (
                    False,
                    f"insufficient_timestamp_precision: math.ulp({t_val:g})={math.ulp(t_val):.3e}s is too coarse "
                    f"for dt_s={self.dt_s:g}s; pass cycle_seq, integer time_ns, or relative seconds (last trusted state preserved)",
                    0.0,
                    None,
                    None,
                )
            if self._last_seen_time_s is not None and t_val <= self._last_seen_time_s:
                kind = "duplicate_time_s" if t_val == self._last_seen_time_s else "backwards_time_s"
                return (
                    False,
                    f"{kind}: got {t_val:g} <= last_seen {self._last_seen_time_s:g} (last trusted state preserved)",
                    0.0,
                    None,
                    None,
                )
        else:
            if self._last_seen_time_s is not None:
                t_val = float(self._last_seen_time_s + self.dt_s)
            else:
                t_val = float(self._step_idx * self.dt_s)
        return True, "ok", t_val, seq_i, None

    def observe_manual_sample(
        self,
        raw_values: Sequence[float] | np.ndarray,
        *,
        time_s: Optional[float] = None,
        cycle_seq: Optional[int] = None,
        time_ns: Optional[int] = None,
        known_flags: Optional[Sequence[float | bool] | np.ndarray] = None,
    ) -> bool:
        """Update last-valid sensor memory while in manual mode; returns False if clock/seq is invalid."""
        y_raw = _to_1d_float(raw_values, self.ncv, "raw_values")
        ok_clk, _, t_cur, seq_i, ns_i = self._validate_clock(time_s, cycle_seq, time_ns)
        if not ok_clk:
            return False
        k_in = (
            np.ones((self.ncv,), dtype=bool)
            if known_flags is None
            else (_to_1d_float(known_flags, self.ncv, "known_flags") > 0.5)
        )
        for i in range(self.ncv):
            val = float(y_raw[i])
            ok = bool(k_in[i]) and np.isfinite(val)
            if ok and self.valid_lo is not None and val < float(self.valid_lo[i]):
                ok = False
            if ok and self.valid_hi is not None and val > float(self.valid_hi[i]):
                ok = False
            if ok:
                self._last_valid_val[i] = val
                self._last_valid_t[i] = t_cur
                self._last_valid_ns[i] = ns_i
                self._last_valid_step[i] = self._step_idx
                if seq_i is not None:
                    self._last_valid_seq[i] = seq_i
            self._prev_tick_valid[i] = ok
        self._last_seen_time_s = t_cur
        if ns_i is not None:
            self._last_seen_ns = ns_i
        if seq_i is not None:
            self._last_seen_seq = seq_i
        self._step_idx += 1
        return True

    def prepare_step(
        self,
        raw_values: Sequence[float] | np.ndarray,
        *,
        time_s: Optional[float] = None,
        cycle_seq: Optional[int] = None,
        time_ns: Optional[int] = None,
        known_flags: Optional[Sequence[float | bool] | np.ndarray] = None,
    ) -> RecoveryFrameResult:
        """Classify each CV and synthesize safe finite `(values, previous, known, age_seconds)`.

        Never writes untrusted historian placeholder cells (`NaN`, `0`, `10`, out-of-range raw readings)
        into the output arrays. Validates clock/sequence monotonicity BEFORE mutating any trusted state
        and detects multi-step gaps from BOTH explicit `known=0` ticks and disappeared callbacks (#388).
        Prioritizes exact integer `cycle_seq`, then exact integer `time_ns`, then ULP-bounded float `time_s`
        (strictly separating business jitter tolerance from floating-point endpoint subtraction error).
        """
        y_raw = _to_1d_float(raw_values, self.ncv, "raw_values")
        ok_clk, clk_reason, t_cur, seq_i, ns_i = self._validate_clock(time_s, cycle_seq, time_ns)
        if not ok_clk:
            vals_safe = np.where(np.isfinite(self._last_valid_val), self._last_valid_val, 0.0)
            return RecoveryFrameResult(
                accepted=False,
                reason=clk_reason,
                values=vals_safe.astype(np.float32),
                previous=vals_safe.astype(np.float32),
                known=np.zeros((self.ncv,), dtype=np.float32),
                age_seconds=np.zeros((self.ncv,), dtype=np.float32),
                channel_relations=tuple("missing" for _ in range(self.ncv)),
                previous_gap_steps=tuple(None for _ in range(self.ncv)),
                multi_step_delta_warning=False,
                nominal_cycle_gap_warning=False,
                loop_mode=self._mode,
                fallback_authority=self.fallback_authority,
                hold_last_command_verified_feasible=False,
                warnings=(clk_reason,),
                delivery_mode=self.delivery_mode,
                physical_elapsed_s=tuple(None for _ in range(self.ncv)),
                missed_callbacks=0,
                last_controller_run_time_s=self._last_controller_run_time_s,
                elapsed_since_controller_run_s=None,
                awaiting_recovery_authorization=self._awaiting_recovery_auth,
            )

        k_in = (
            np.ones((self.ncv,), dtype=bool)
            if known_flags is None
            else (_to_1d_float(known_flags, self.ncv, "known_flags") > 0.5)
        )

        elapsed_ctrl_s = (
            float(t_cur - self._last_controller_run_time_s)
            if self._last_controller_run_time_s is not None
            else None
        )

        if self._mode == "manual":
            self.observe_manual_sample(raw_values, time_s=t_cur if ns_i is None else None, cycle_seq=seq_i, time_ns=ns_i, known_flags=known_flags)
            vals_safe = np.where(np.isfinite(self._last_valid_val), self._last_valid_val, 0.0)
            return RecoveryFrameResult(
                accepted=False,
                reason=f"loop_in_manual_mode ({self._manual_reason})",
                values=vals_safe.astype(np.float32),
                previous=vals_safe.astype(np.float32),
                known=self._prev_tick_valid.astype(np.float32),
                age_seconds=np.zeros((self.ncv,), dtype=np.float32),
                channel_relations=tuple("manual_return" if ok else "missing" for ok in self._prev_tick_valid),
                previous_gap_steps=tuple(None for _ in range(self.ncv)),
                multi_step_delta_warning=False,
                nominal_cycle_gap_warning=False,
                loop_mode="manual",
                fallback_authority=self.fallback_authority,
                hold_last_command_verified_feasible=False,
                warnings=("Loop is in manual mode; no automatic suggestion emitted.",),
                delivery_mode=self.delivery_mode,
                physical_elapsed_s=tuple(None for _ in range(self.ncv)),
                missed_callbacks=0,
                last_controller_run_time_s=self._last_controller_run_time_s,
                elapsed_since_controller_run_s=elapsed_ctrl_s,
                awaiting_recovery_authorization=self._awaiting_recovery_auth,
            )

        tol_s = self._effective_jitter_tol_s()

        # Detect disappeared callbacks in fixed_period_snapshot mode (or heartbeat timeout in RBE mode)
        # Strictly separate business jitter `tol_s` from endpoint FP subtraction error (`4 * (ulp(t_cur) + ulp(t_prev))`),
        # so epoch shifts (e.g. +1.8e9 Unix seconds) NEVER inflate gap or heartbeat tolerances (#388).
        missed_callbacks = 0
        heartbeat_expired = False
        if self._last_seen_time_s is not None:
            if ns_i is not None and self._last_seen_ns is not None:
                cb_dt = float(ns_i - self._last_seen_ns) * 1e-9
                cb_fp_eps = 1e-12 * max(1.0, self.dt_s)
            else:
                cb_dt = float(t_cur - self._last_seen_time_s)
                cb_fp_eps = _clock_fp_eps(t_cur, self._last_seen_time_s)
            if self.delivery_mode == "fixed_period_snapshot":
                if seq_i is not None and self._last_seen_seq is not None:
                    cb_steps = int(seq_i - self._last_seen_seq)
                else:
                    cb_steps = 1 if cb_dt <= self.dt_s + tol_s + cb_fp_eps else max(2, int(round(cb_dt / self.dt_s)))
                missed_callbacks = max(0, cb_steps - 1)
            elif self.heartbeat_timeout_s is not None and cb_dt > self.heartbeat_timeout_s + cb_fp_eps:
                heartbeat_expired = True
                missed_callbacks = max(1, int(round(cb_dt / self.dt_s)) - 1)

        out_val = np.zeros((self.ncv,), dtype=np.float64)
        out_prev = np.zeros((self.ncv,), dtype=np.float64)
        out_known = np.zeros((self.ncv,), dtype=np.float64)
        out_age = np.zeros((self.ncv,), dtype=np.float64)
        relations: list[ChannelRelation] = []
        gaps: list[Optional[int]] = []
        phys_elapsed: list[Optional[float]] = []
        warnings: list[str] = []

        accepted = True
        reject_reason = "ok"
        multi_step_warn = False
        cycle_gap_warn = False
        gap_triggered_reject = False

        if self._pending_recovery_mode is not None:
            cycle_gap_warn = True
            warnings.append(
                f"Resuming after authorized recovery ({self._pending_recovery_mode}); "
                f"elapsed since last controller run: {elapsed_ctrl_s if elapsed_ctrl_s is not None else 0.0:g}s."
            )

        cur_valid = np.zeros((self.ncv,), dtype=bool)
        for i in range(self.ncv):
            val = float(y_raw[i])
            ok = bool(k_in[i]) and np.isfinite(val)
            if ok and self.valid_lo is not None and val < float(self.valid_lo[i]):
                ok = False
                warnings.append(f"cv[{i}] raw reading {val:g} below valid_lo {self.valid_lo[i]:g}; treated as missing.")
            if ok and self.valid_hi is not None and val > float(self.valid_hi[i]):
                ok = False
                warnings.append(f"cv[{i}] raw reading {val:g} above valid_hi {self.valid_hi[i]:g}; treated as missing.")
            cur_valid[i] = ok

            has_prior = bool(self._last_valid_step[i] >= 0 and np.isfinite(self._last_valid_val[i]))
            if has_prior:
                if ns_i is not None and self._last_valid_ns[i] is not None:
                    el_i: Optional[float] = float(ns_i - self._last_valid_ns[i]) * 1e-9
                    ch_fp_eps = 1e-12 * max(1.0, self.dt_s)
                else:
                    el_i = float(t_cur - float(self._last_valid_t[i]))
                    ch_fp_eps = _clock_fp_eps(t_cur, float(self._last_valid_t[i]))
            else:
                el_i = None
                ch_fp_eps = 0.0
            phys_elapsed.append(el_i)

            if not ok:
                relations.append("missing")
                gaps.append(None)
                out_known[i] = 0.0
                safe_fill = float(self._last_valid_val[i]) if has_prior else 0.0
                out_val[i] = safe_fill
                out_prev[i] = safe_fill
                if has_prior and el_i is not None:
                    out_age[i] = max(0.0, el_i)
                else:
                    out_age[i] = float((self._step_idx + 1) * self.dt_s)
                continue

            # Current reading is valid & finite
            out_val[i] = val
            out_known[i] = 1.0
            out_age[i] = 0.0

            if has_prior:
                assert el_i is not None
                if seq_i is not None and self._last_valid_seq[i] >= 0:
                    gap_steps = int(seq_i - int(self._last_valid_seq[i]))
                else:
                    gap_steps = 1 if el_i <= self.dt_s + tol_s + ch_fp_eps else max(2, int(round(el_i / self.dt_s)))
            else:
                gap_steps = None

            if self._just_returned_from_manual:
                relations.append("manual_return")
                gaps.append(gap_steps)
                if has_prior and gap_steps == 1:
                    out_prev[i] = float(self._last_valid_val[i])
                else:
                    out_prev[i] = val
                    warnings.append(
                        f"cv[{i}] first tick after manual return; set previous=current to avoid fabricating a step delta."
                    )
            elif not has_prior:
                relations.append("no_prior_valid")
                gaps.append(None)
                out_prev[i] = val
            elif self._pending_recovery_mode == "fresh_zero_delta":
                relations.append("recovered_after_gap" if (gap_steps is not None and gap_steps >= 2) else "adjacent_valid")
                gaps.append(gap_steps)
                out_prev[i] = val
            elif self._pending_recovery_mode == "continue":
                relations.append("recovered_after_gap" if (gap_steps is not None and gap_steps >= 2) else "adjacent_valid")
                gaps.append(gap_steps)
                out_prev[i] = float(self._last_valid_val[i])
                if gap_steps is not None and gap_steps >= 2:
                    multi_step_warn = True
            elif self.delivery_mode == "report_by_exception" and bool(self._prev_tick_valid[i]) and not heartbeat_expired:
                # In RBE mode, unchanged values may legitimately arrive > dt_s apart without communication failure
                relations.append("adjacent_valid" if gap_steps == 1 else "report_by_exception_valid")
                gaps.append(gap_steps)
                out_prev[i] = float(self._last_valid_val[i])
                if gap_steps is not None and gap_steps >= 2:
                    multi_step_warn = True
                    warnings.append(
                        f"cv[{i}] report-by-exception update arrived after {el_i:g}s ({gap_steps} nominal periods); "
                        "do not interpret (y - previous) as a 1*dt velocity without normalizing by elapsed time."
                    )
            elif bool(self._prev_tick_valid[i]) and gap_steps == 1 and missed_callbacks == 0:
                relations.append("adjacent_valid")
                gaps.append(1)
                out_prev[i] = float(self._last_valid_val[i])
            else:
                # Recovered after >=1 missing ticks OR disappeared callbacks (`gap_steps >= 2`)
                eff_gap = max(2, int(gap_steps)) if gap_steps is not None else max(2, missed_callbacks + 1)
                relations.append("recovered_after_gap")
                gaps.append(eff_gap)
                span_msg = f"{el_i:g}s" if el_i is not None else f"{eff_gap * self.dt_s:g}s"
                if self.recovery_policy == "require_explicit":
                    accepted = False
                    gap_triggered_reject = True
                    reject_reason = (
                        f"undeclared_recovery_policy: cv[{i}] recovered after {eff_gap}-step gap ({span_msg}, "
                        f"missed_callbacks={missed_callbacks}); refusing to guess. Choose 'fresh_zero_delta', "
                        "'hold_last_valid', or 'reject_multi_step_gap' explicitly."
                    )
                    out_prev[i] = val
                elif self.recovery_policy == "fresh_zero_delta":
                    out_prev[i] = val
                    if missed_callbacks > 0:
                        cycle_gap_warn = True
                    warnings.append(
                        f"cv[{i}] recovered after {eff_gap}-step gap ({span_msg}, missed_callbacks={missed_callbacks}) "
                        "using 'fresh_zero_delta' (previous=current; zero synthetic single-step velocity)."
                    )
                elif self.recovery_policy == "hold_last_valid":
                    out_prev[i] = float(self._last_valid_val[i])
                    multi_step_warn = True
                    if missed_callbacks > 0:
                        cycle_gap_warn = True
                    warnings.append(
                        f"cv[{i}] recovered after {eff_gap}-step gap ({span_msg}, missed_callbacks={missed_callbacks}) "
                        "using 'hold_last_valid': (y - previous) spans multiple steps, NOT a single dt."
                    )
                elif self.recovery_policy == "reject_multi_step_gap":
                    accepted = False
                    gap_triggered_reject = True
                    cycle_gap_warn = True
                    reject_reason = (
                        f"multi_step_gap_rejected: cv[{i}] recovered after {eff_gap}-step gap ({span_msg}, "
                        f"missed_callbacks={missed_callbacks}, last_controller_run_time_s={self._last_controller_run_time_s}); "
                        "suggestions paused until authorized recovery."
                    )
                    out_prev[i] = val

        # Also catch callback-level disappearance in fixed_period_snapshot when all arriving channels are still missing
        if (
            accepted
            and self.delivery_mode == "fixed_period_snapshot"
            and missed_callbacks > 0
            and self.recovery_policy in ("reject_multi_step_gap", "require_explicit")
        ):
            accepted = False
            gap_triggered_reject = True
            cycle_gap_warn = True
            reject_reason = (
                f"callback_gap_rejected: missed_callbacks={missed_callbacks} "
                f"(last_controller_run_time_s={self._last_controller_run_time_s}); suggestions paused until authorized recovery."
            )

        # If a previous gap rejection paused automatic suggestions, stay paused until authorized recovery (#388)
        if self._awaiting_recovery_auth and not self.auto_resume_after_gap_reject:
            accepted = False
            cycle_gap_warn = True
            reject_reason = (
                f"awaiting_authorized_recovery_after_gap: controller last ran at {self._last_controller_run_time_s} "
                f"(elapsed={elapsed_ctrl_s:g}s); call acknowledge_recovery() or reset() to resume."
                if elapsed_ctrl_s is not None
                else "awaiting_authorized_recovery_after_gap: call acknowledge_recovery() or reset() to resume."
            )
            warnings.append(reject_reason)

        if gap_triggered_reject and not self.auto_resume_after_gap_reject:
            self._awaiting_recovery_auth = True

        # Update observed sensor memory & monotonic clock
        for i in range(self.ncv):
            if cur_valid[i]:
                self._last_valid_val[i] = float(y_raw[i])
                self._last_valid_t[i] = t_cur
                self._last_valid_ns[i] = ns_i
                self._last_valid_step[i] = self._step_idx
                if seq_i is not None:
                    self._last_valid_seq[i] = seq_i
            self._prev_tick_valid[i] = bool(cur_valid[i])
        self._last_seen_time_s = t_cur
        if ns_i is not None:
            self._last_seen_ns = ns_i
        if seq_i is not None:
            self._last_seen_seq = seq_i
        self._step_idx += 1
        self._just_returned_from_manual = False
        self._pending_recovery_mode = None

        last_run_before = self._last_controller_run_time_s
        if accepted:
            self._last_controller_run_time_s = t_cur

        return RecoveryFrameResult(
            accepted=accepted,
            reason=reject_reason,
            values=out_val.astype(np.float32),
            previous=out_prev.astype(np.float32),
            known=out_known.astype(np.float32),
            age_seconds=out_age.astype(np.float32),
            channel_relations=tuple(relations),
            previous_gap_steps=tuple(gaps),
            multi_step_delta_warning=multi_step_warn,
            nominal_cycle_gap_warning=cycle_gap_warn,
            loop_mode="auto",
            fallback_authority=self.fallback_authority,
            hold_last_command_verified_feasible=False,
            warnings=tuple(warnings),
            delivery_mode=self.delivery_mode,
            physical_elapsed_s=tuple(phys_elapsed),
            missed_callbacks=int(missed_callbacks),
            last_controller_run_time_s=last_run_before,
            elapsed_since_controller_run_s=elapsed_ctrl_s,
            awaiting_recovery_authorization=self._awaiting_recovery_auth,
        )


def validate_public_obs_packet(obs: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate active fields of a public `Obs` dict BEFORE passing it to any stateful controller (#386)."""
    offending: list[str] = []
    if "cv_value" not in obs or "mv_pos" not in obs:
        return False, ["missing_required_keys(cv_value/mv_pos)"]

    cv_val = np.asarray(obs["cv_value"], dtype=np.float64)
    mv_pos = np.asarray(obs["mv_pos"], dtype=np.float64)
    cv_mask = (
        np.asarray(obs["cv_mask"], dtype=np.float64) > 0.5
        if "cv_mask" in obs
        else np.ones_like(cv_val, dtype=bool)
    )
    mv_mask = (
        np.asarray(obs["mv_mask"], dtype=np.float64) > 0.5
        if "mv_mask" in obs
        else np.ones_like(mv_pos, dtype=bool)
    )
    if "cv_known" in obs:
        kn_raw = np.asarray(obs["cv_known"], dtype=np.float64)
        bad_kn = (~np.isfinite(kn_raw)) & cv_mask
        if bool(np.any(bad_kn)):
            offending.append("cv_known")
        cv_known = (kn_raw > 0.5) & np.isfinite(kn_raw)
    else:
        cv_known = np.ones_like(cv_val, dtype=bool)

    active_known_cv = cv_mask & cv_known
    for key in ("cv_value", "cv_prev"):
        if key not in obs:
            offending.append(f"missing:{key}")
            continue
        arr = np.asarray(obs[key], dtype=np.float64)
        bad = (~np.isfinite(arr)) & active_known_cv
        if bool(np.any(bad)):
            idxs = np.argwhere(bad).tolist()
            for idx in idxs:
                idx_s = str(idx[0]) if len(idx) == 1 else ",".join(str(x) for x in idx)
                offending.append(f"{key}[{idx_s}] (cv_known=1)")

    for key in ("cv_target", "cv_prev_target", "cv_lo", "cv_hi", "cv_band", "cv_tol", "cv_age", "cv_priority"):
        if key not in obs:
            continue
        arr = np.asarray(obs[key], dtype=np.float64)
        bad = (~np.isfinite(arr)) & cv_mask
        if key in ("cv_band", "cv_tol"):
            bad = bad | ((arr <= 0.0) & cv_mask)
        if bool(np.any(bad)):
            offending.append(key)

    for key in ("mv_pos", "mv_prev_pos", "mv_lo", "mv_hi", "mv_slew", "gain_sign"):
        if key not in obs:
            continue
        arr = np.asarray(obs[key], dtype=np.float64)
        bad = (~np.isfinite(arr)) & mv_mask
        if key == "mv_slew":
            bad = bad | ((arr < 0.0) & mv_mask)
        if bool(np.any(bad)):
            offending.append(key)

    if "mv_lo" in obs and "mv_hi" in obs:
        lo = np.asarray(obs["mv_lo"], dtype=np.float64)
        hi = np.asarray(obs["mv_hi"], dtype=np.float64)
        if bool(np.any((lo > hi) & mv_mask)):
            offending.append("mv_lo>mv_hi")

    if "pairing" in obs:
        pair = np.asarray(obs["pairing"], dtype=np.float64)
        pm = cv_mask[..., :, None] & mv_mask[..., None, :]
        if pair.shape == pm.shape and bool(np.any((~np.isfinite(pair)) & pm)):
            offending.append("pairing")

    if "dt" in obs:
        dt_a = np.asarray(obs["dt"], dtype=np.float64)
        if bool(np.any((~np.isfinite(dt_a)) | (dt_a <= 0.0))):
            offending.append("dt")

    return len(offending) == 0, offending


@dataclass
class StepDecision:
    """Structured decision from `SafeControllerSession.safe_step()`."""

    accepted: bool
    action: Optional[np.ndarray]
    reason: str
    offending_fields: tuple[str, ...] = ()
    session_preserved: bool = True
    session_polluted: bool = False
    fallback_authority: str = "operator_specified_fallback_required"
    hold_last_command_verified_feasible: bool = False


class SafeControllerSession:
    """Pre-forward validating, state-preserving wrapper around ANY stateful AIO controller (#386).

    Works identically with `AIOM2Controller`, `AIOM3Controller`, and released `modeling_aio.Controller`.
    Guarantees:
      - Rejects invalid / non-finite active frames BEFORE invoking stateful forward pass (preserving
        the last verified session state with zero NaN contamination).
      - Blocks any non-finite controller output from reaching actuators.
      - Keeps a bounded buffer of confirmed valid frames and supports `reset_and_warmup()` to cleanly
        re-initialize a session after manual takeover or suspected corruption.
    """

    def __init__(
        self,
        controller: Any,
        *,
        fallback_authority: str = "operator_specified_fallback_required",
        max_confirmed_history: int = 256,
    ) -> None:
        self.controller = controller
        self.fallback_authority = str(fallback_authority)
        self._confirmed_frames: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_confirmed_history)))
        self._polluted = False
        self._accepted_steps = 0
        self._rejected_steps = 0

    @property
    def confirmed_history_len(self) -> int:
        return len(self._confirmed_frames)

    @property
    def is_polluted(self) -> bool:
        return self._polluted

    @staticmethod
    def _copy_obs(obs: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                out[k] = v.copy()
            elif hasattr(v, "detach") and hasattr(v, "clone"):
                out[k] = v.detach().clone()
            else:
                out[k] = v
        return out

    def _invoke_controller(self, obs: Mapping[str, Any]) -> np.ndarray:
        if hasattr(self.controller, "step") and callable(self.controller.step):
            raw = self.controller.step(obs)
        elif hasattr(self.controller, "act") and callable(self.controller.act):
            raw = self.controller.act(obs)
        else:
            raise TypeError("Wrapped controller must expose `.step(obs)` or `.act(obs)`")
        if hasattr(raw, "detach") and hasattr(raw, "cpu"):
            return raw.detach().cpu().numpy().astype(np.float32)
        return np.asarray(raw, dtype=np.float32)

    def _reset_controller(self, spec: Any = None) -> None:
        if not hasattr(self.controller, "reset"):
            return
        try:
            if spec is None:
                self.controller.reset()
            else:
                self.controller.reset(spec)
        except TypeError:
            self.controller.reset(spec)

    def safe_step(self, obs: Mapping[str, Any], *, record_history: bool = True) -> StepDecision:
        """Validate `obs` BEFORE stepping; reject without mutating session state if invalid."""
        if self._polluted:
            self._rejected_steps += 1
            return StepDecision(
                accepted=False,
                action=None,
                reason="session_marked_polluted: call reset_and_warmup() before resuming suggestions",
                offending_fields=(),
                session_preserved=False,
                session_polluted=True,
                fallback_authority=self.fallback_authority,
            )

        ok, offending = validate_public_obs_packet(obs)
        if not ok:
            self._rejected_steps += 1
            return StepDecision(
                accepted=False,
                action=None,
                reason=f"invalid_observation_rejected_pre_forward: {', '.join(offending)}",
                offending_fields=tuple(offending),
                session_preserved=True,
                session_polluted=False,
                fallback_authority=self.fallback_authority,
            )

        try:
            act = self._invoke_controller(obs)
        except Exception as exc:  # noqa: BLE001
            self._rejected_steps += 1
            off = tuple(getattr(exc, "offending_fields", ()))
            return StepDecision(
                accepted=False,
                action=None,
                reason=f"controller_rejected_step ({type(exc).__name__}: {exc})",
                offending_fields=off,
                session_preserved=True,
                session_polluted=False,
                fallback_authority=self.fallback_authority,
            )

        if not bool(np.isfinite(act).all()):
            self._polluted = True
            self._rejected_steps += 1
            return StepDecision(
                accepted=False,
                action=None,
                reason="non_finite_controller_output_blocked: session marked polluted; call reset_and_warmup()",
                offending_fields=("controller_output",),
                session_preserved=False,
                session_polluted=True,
                fallback_authority=self.fallback_authority,
            )

        self._accepted_steps += 1
        if record_history:
            self._confirmed_frames.append(self._copy_obs(obs))
        return StepDecision(
            accepted=True,
            action=act,
            reason="ok",
            offending_fields=(),
            session_preserved=True,
            session_polluted=False,
            fallback_authority=self.fallback_authority,
        )

    def reset_and_warmup(
        self,
        *,
        spec: Any = None,
        confirmed_frames: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Reset stateful controller and replay verified finite frames (`confirmed_frames` or buffered history)."""
        frames = list(self._confirmed_frames) if confirmed_frames is None else [self._copy_obs(f) for f in confirmed_frames]
        for idx, fr in enumerate(frames):
            ok, offending = validate_public_obs_packet(fr)
            if not ok:
                raise ValueError(
                    f"Refusing warmup replay: confirmed_frames[{idx}] is invalid ({', '.join(offending)})"
                )
        self._reset_controller(spec)
        self._polluted = False
        self._confirmed_frames.clear()
        last_action: Optional[np.ndarray] = None
        for idx, fr in enumerate(frames):
            dec = self.safe_step(fr, record_history=True)
            if not dec.accepted:
                raise RuntimeError(f"Warmup replay failed at frame {idx}: {dec.reason}")
            last_action = dec.action
        return {
            "replayed_steps": len(frames),
            "session_polluted": self._polluted,
            "last_action": last_action,
        }


def audit_placeholder_recovery_invariance(
    *,
    make_controller: Callable[[], Any],
    build_obs: Callable[[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]],
    y_true: np.ndarray,
    dropout_channel: int,
    dropout_start_idx: int,
    dropout_len: int,
    dt_s: float,
    placeholders: Mapping[str, float] | None = None,
    recovery_policy: RecoveryPolicy = "hold_last_valid",
    followup_steps: int = 16,
    valid_lo: Optional[Sequence[float]] = None,
    valid_hi: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Offline audit comparing historian placeholders across ALL actuators on recovery & follow-up (#386).

    Compares:
      1. `raw_column_copy`: blindly copying the previous historian row (`y_store[k-1]`) on recovery;
      2. `tracker_safe_session`: using `SensorRecoveryTracker` + `SafeControllerSession`.

    Verifies exact invariance across ALL actuators (not just the paired actuator!) during warmup, on the
    recovery tick (`h = 0`), and across `followup_steps` valid post-recovery frames (`h = 1..followup_steps`).
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    if y_arr.ndim != 2:
        raise ValueError(f"y_true must have shape (T, ncv), got {y_arr.shape}")
    T, ncv = y_arr.shape
    rec_idx = int(dropout_start_idx) + int(dropout_len)
    if dropout_start_idx < 2 or rec_idx + int(followup_steps) >= T:
        raise ValueError(
            f"Trajectory length {T} insufficient for dropout_start={dropout_start_idx}, "
            f"dropout_len={dropout_len}, followup_steps={followup_steps}"
        )

    ph_map: dict[str, float] = (
        {"zero": 0.0, "top": 10.0, "hold": float(y_arr[dropout_start_idx - 1, dropout_channel]), "nan": float("nan")}
        if placeholders is None
        else {str(k): float(v) for k, v in placeholders.items()}
    )

    def _run_mode(use_tracker: bool, ph_val: float) -> dict[str, Any]:
        ctl = make_controller()
        sess = SafeControllerSession(ctl)
        tracker = SensorRecoveryTracker(
            ncv, dt_s=dt_s, recovery_policy=recovery_policy, valid_lo=valid_lo, valid_hi=valid_hi
        )
        y_hist = y_arr.copy()
        y_hist[dropout_start_idx:rec_idx, dropout_channel] = ph_val

        warmup_acts: list[np.ndarray] = []
        rec_act: Optional[np.ndarray] = None
        follow_acts: list[Optional[np.ndarray]] = []
        valid_post_count = 0
        total_post_steps = 1 + int(followup_steps)

        for k in range(1, rec_idx + int(followup_steps) + 1):
            in_drop = dropout_start_idx <= k < rec_idx
            k_flags = np.ones((ncv,), dtype=np.float64)
            if in_drop:
                k_flags[dropout_channel] = 0.0

            if use_tracker:
                prep = tracker.prepare_step(y_hist[k], time_s=k * dt_s, known_flags=k_flags)
                if not prep.accepted:
                    if k == rec_idx:
                        rec_act = None
                    elif k > rec_idx:
                        follow_acts.append(None)
                    continue
                obs = build_obs(k, prep.values, prep.previous, prep.known, prep.age_seconds)
                dec = sess.safe_step(obs)
                act = dec.action if dec.accepted else None
            else:
                age_s = np.zeros((ncv,), dtype=np.float64)
                if in_drop:
                    age_s[dropout_channel] = float((k - dropout_start_idx + 1) * dt_s)
                obs = build_obs(
                    k,
                    y_hist[k].astype(np.float32),
                    y_hist[k - 1].astype(np.float32),
                    k_flags.astype(np.float32),
                    age_s.astype(np.float32),
                )
                # Raw direct call without SafeControllerSession (reproducing historian-copy risk)
                try:
                    raw = ctl.step(obs) if hasattr(ctl, "step") else ctl.act(obs)
                    act_np = raw.detach().cpu().numpy().astype(np.float32) if hasattr(raw, "detach") else np.asarray(raw, dtype=np.float32)
                    act = act_np if bool(np.isfinite(act_np).all()) else None
                except Exception:  # noqa: BLE001
                    act = None

            if k < rec_idx:
                if act is not None:
                    warmup_acts.append(act)
            elif k == rec_idx:
                rec_act = act
                if act is not None:
                    valid_post_count += 1
            else:
                follow_acts.append(act)
                if act is not None:
                    valid_post_count += 1

        return {
            "warmup_acts": warmup_acts,
            "recovery_act": rec_act,
            "followup_acts": follow_acts,
            "valid_post_steps": valid_post_count,
            "total_post_steps": total_post_steps,
        }

    raw_runs = {name: _run_mode(False, val) for name, val in ph_map.items()}
    safe_runs = {name: _run_mode(True, val) for name, val in ph_map.items()}

    def _max_all_actuator_diff(runs: dict[str, dict[str, Any]], key: str) -> Optional[float]:
        valid = [r[key] for r in runs.values() if r[key] is not None]
        if len(valid) < 2:
            return None
        if key == "followup_acts":
            arrs = [np.stack([a for a in seq if a is not None], axis=0) for seq in valid if all(a is not None for a in seq)]
            if len(arrs) < 2:
                return None
            ref = arrs[0]
            return float(max(np.max(np.abs(a - ref)) for a in arrs[1:]))
        ref = valid[0]
        return float(max(np.max(np.abs(a - ref)) for a in valid[1:]))

    safe_rec_diff = _max_all_actuator_diff(safe_runs, "recovery_act")
    safe_fol_diff = _max_all_actuator_diff(safe_runs, "followup_acts")
    raw_rec_diff = _max_all_actuator_diff(raw_runs, "recovery_act")

    return {
        "placeholders": list(ph_map.keys()),
        "recovery_policy": recovery_policy,
        "raw_valid_post_steps_by_placeholder": {k: v["valid_post_steps"] for k, v in raw_runs.items()},
        "safe_valid_post_steps_by_placeholder": {k: v["valid_post_steps"] for k, v in safe_runs.items()},
        "total_post_steps": 1 + int(followup_steps),
        "raw_finite_recovery_max_all_mv_diff": raw_rec_diff,
        "safe_recovery_max_all_mv_diff": safe_rec_diff,
        "safe_followup_max_all_mv_diff": safe_fol_diff,
        "safe_all_placeholders_identical": bool(
            all(v["valid_post_steps"] == 1 + int(followup_steps) for v in safe_runs.values())
            and (safe_rec_diff is not None and safe_rec_diff == 0.0)
            and (safe_fol_diff is not None and safe_fol_diff == 0.0)
        ),
    }


__all__ = [
    "ChannelRelation",
    "DeliveryMode",
    "RecoveryFrameResult",
    "RecoveryPolicy",
    "SafeControllerSession",
    "SensorRecoveryTracker",
    "StepDecision",
    "audit_placeholder_recovery_invariance",
    "validate_public_obs_packet",
]
