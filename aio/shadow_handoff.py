"""Opt-in offline shadow-mode handoff audit, model-free PI handback necessary-condition envelope,
and 3-way (Original PI vs Direct-OP vs Supervisory SP) dead-time flow-loop comparison (#379).

STRICT SCOPE & DEPLOYMENT BOUNDARY:
  - Offline pre-commissioning / shadow-mode advisory and evaluation utility ONLY.
  - NEVER imported or called by pure-neural deploy controllers (`AIOM2Controller` / `AIOM3Controller`).
  - Explicitly distinguishes NECESSARY exclusion conditions from SUFFICIENT pass certificates
    (`is_sufficient_pass_certificate` is ALWAYS `False` for open-loop / model-free checks).
  - Never chains unexecuted shadow commands against historical PV beyond a caller-certified minimum
    transport delay (preventing fake closed-loop extrapolation).
  - Imposes NO hidden universal handback thresholds (all site contract tolerances `a`, `c`, `n`,
    receiver type, and integrator init MUST be declared explicitly by the caller).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class HandbackContract:
    """Explicit site handback contract for one-shot external write -> receiving PI handback (#379).

    No universal site defaults are assumed for `recovery_horizon_steps`, `pv_band_halfwidth`, or
    `op_return_halfwidth`: every site must state its own acceptance criteria explicitly.
    """

    receiver: Literal["velocity_pi_track_external", "velocity_pi_keep_integrator"]
    kp: float
    ki: float
    recovery_horizon_steps: int
    pv_band_halfwidth: float
    op_return_target: float
    op_return_halfwidth: float
    recovery_target: Literal["pv_and_op", "pv_only"] = "pv_and_op"
    kp_rel_unc: float = 0.0
    ki_rel_unc: float = 0.0
    v0_abs_tol: float = 0.0
    drift_per_step: float = 0.0
    op_lo: float = 0.0
    op_hi: float = 100.0
    slew_per_step: Optional[float] = None


def check_pi_handback_necessary_envelope(
    *,
    contract: HandbackContract,
    v0_proposed: float,
    e0: float,
    old_op: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate model-free necessary handback condition for a single external command `v0_proposed` (#379).

    For a velocity-form PI receiver `dv[k] = kp*(e[k] - e[k-1]) + ki*e[k]` starting at `v[0] = v0`
    (`receiver="velocity_pi_track_external"`), telescoping sums yield the exact model-free identity:
        `v[n] = v0 - kp*e0 + kp*e[n] + ki * sum_{k=1..n} e[k]`
    Hence if `|e[k]| <= a` for all `k = 1..n`, every reachable `v[n]` MUST satisfy:
        `|v[n] - (v0 - kp*e0)| <= (kp + n*ki) * a`
    without relying on any process model, future PV prediction, or dead-time estimate.

    IMPORTANT:
      - Violating this envelope proves the joint `(PV in ±a, OP returns to b ± c within n steps)` goal is
        mathematically IMPOSSIBLE under the declared receiver (valid pre-issuance exclusion filter).
      - Passing this envelope is ONLY a necessary condition (`is_sufficient_pass_certificate = False`);
        it does NOT guarantee the real plant will achieve the goal.
    """
    n = int(contract.recovery_horizon_steps)
    a = float(contract.pv_band_halfwidth)
    b = float(contract.op_return_target)
    c = float(contract.op_return_halfwidth)
    kp = float(contract.kp)
    ki = float(contract.ki)
    v0 = float(v0_proposed)
    e0_f = float(e0)

    if n < 1:
        raise ValueError(f"recovery_horizon_steps must be >= 1, got {n}")
    if a <= 0.0:
        raise ValueError(f"pv_band_halfwidth must be > 0, got {a}")
    if c < 0.0:
        raise ValueError(f"op_return_halfwidth must be >= 0, got {c}")
    if kp < 0.0 or ki < 0.0:
        raise ValueError(f"PI gains must be non-negative, got kp={kp}, ki={ki}")

    kp_lo = kp * max(0.0, 1.0 - float(contract.kp_rel_unc))
    kp_hi = kp * (1.0 + max(0.0, float(contract.kp_rel_unc)))
    ki_hi = ki * (1.0 + max(0.0, float(contract.ki_rel_unc)))
    v_tol = max(0.0, float(contract.v0_abs_tol))
    drift_step = max(0.0, float(contract.drift_per_step))

    if contract.receiver == "velocity_pi_keep_integrator":
        if old_op is None:
            raise ValueError("old_op is required when receiver='velocity_pi_keep_integrator'")
        jump_lb = max(0.0, abs(v0 - float(old_op)) - kp * (abs(e0_f) + a) - ki * a)
        jump_lb_robust = max(
            0.0,
            abs(v0 - float(old_op)) - v_tol - kp_hi * (abs(e0_f) + a) - ki_hi * a - drift_step,
        )
        return {
            "receiver": contract.receiver,
            "recovery_target": contract.recovery_target,
            "necessary_condition_violated": False,
            "robust_violated": False,
            "robust_drift_violated": False,
            "is_sufficient_pass_certificate": False,
            "next_step_reverse_jump_lb": float(jump_lb),
            "next_step_reverse_jump_lb_robust": float(jump_lb_robust),
            "admissible_v0_interval": (float(contract.op_lo), float(contract.op_hi)),
        }

    if contract.receiver != "velocity_pi_track_external":
        raise ValueError(f"Unsupported receiver={contract.receiver!r}")

    if contract.recovery_target == "pv_only":
        return {
            "receiver": contract.receiver,
            "recovery_target": "pv_only",
            "necessary_condition_violated": False,
            "robust_violated": False,
            "robust_drift_violated": False,
            "is_sufficient_pass_certificate": False,
            "admissible_v0_interval": (float(contract.op_lo), float(contract.op_hi)),
        }

    center = b + kp * e0_f
    allowance = c + (kp + n * ki) * a
    dist = abs(v0 - center)
    gap = dist - allowance
    violated = bool(gap > 1e-10)

    # Worst-case (most favorable to passing) over kp in [kp_lo, kp_hi] and ki_hi
    # Minimize |v0 - b - kp_u * e0| - (kp_u + n * ki_hi) * a over kp_u in [kp_lo, kp_hi] (piecewise linear -> check endpoints + kink)
    cand_kps = [kp_lo, kp_hi]
    if abs(e0_f) > 1e-15:
        kp_zero = (v0 - b) / e0_f
        if kp_lo <= kp_zero <= kp_hi:
            cand_kps.append(kp_zero)
    robust_gap = min(
        abs(v0 - b - k_u * e0_f) - c - (k_u + n * ki_hi) * a - v_tol
        for k_u in cand_kps
    )
    robust_drift_gap = robust_gap - drift_step * n

    if ki > 0.0:
        earliest = max(1, int(math.ceil((dist - c - kp * a - 1e-10) / (ki * a)))) if dist > c + kp * a + 1e-10 else 1
        min_iae = max(0.0, (dist - c - kp * a) / ki)
    else:
        earliest = 1 if not violated else (n + 1)
        min_iae = float("inf") if violated else 0.0
    denom_peak = kp + n * ki
    min_pv_peak = (max(0.0, dist - c) / denom_peak) if denom_peak > 0.0 else (float("inf") if dist > c else 0.0)

    # Check whether OP box and rate limits are strictly inactive along any in-band trajectory
    headroom = min(v0 - float(contract.op_lo), float(contract.op_hi) - v0) - v_tol - (2.0 * kp_hi + n * ki_hi) * a - drift_step * n
    rate_ok = True
    if contract.slew_per_step is not None:
        rate_ok = (float(contract.slew_per_step) - (2.0 * kp_hi + ki_hi) * a - drift_step) > 0.0
    limits_inactive = bool(headroom > 0.0 and rate_ok)

    # Closest reachable OP to target b within n steps under |e| <= a (nominal)
    op_center_after_e0 = v0 - kp * e0_f
    reach = (kp + n * ki) * a
    reachable_op_interval = (op_center_after_e0 - reach, op_center_after_e0 + reach)

    return {
        "receiver": contract.receiver,
        "recovery_target": contract.recovery_target,
        "necessary_condition_violated": violated,
        "robust_violated": bool(robust_gap > 1e-10),
        "robust_drift_violated": bool(robust_drift_gap > 1e-10),
        "is_sufficient_pass_certificate": False,
        "limits_guaranteed_inactive": limits_inactive,
        "center": float(center),
        "allowance": float(allowance),
        "gap": float(gap),
        "robust_gap": float(robust_gap),
        "robust_drift_gap": float(robust_drift_gap),
        "admissible_v0_interval": (float(center - allowance), float(center + allowance)),
        "reachable_op_interval": (float(reachable_op_interval[0]), float(reachable_op_interval[1])),
        "earliest_possible_return_step": int(earliest),
        "min_pv_peak_for_return": float(min_pv_peak),
        "min_cumulative_iae": float(min_iae),
    }


def audit_shadow_handoff_windows(
    *,
    sp: Sequence[float] | np.ndarray,
    pv: Sequence[float] | np.ndarray,
    op: Sequence[float] | np.ndarray,
    starts: Sequence[int],
    proposed_op_windows: np.ndarray,
    horizon_steps: int = 1,
    verified_min_dead_time_steps: int = 1,
    large_move_thresh: float = 1.0,
    calm_lookback: int = 30,
    calm_pv_tol: float = 2.0,
) -> dict[str, Any]:
    """Audit shadow-mode proposals against real logged OP without fabricating a fake closed loop (#379).

    Args:
      sp, pv, op: 1-D logged arrays of equal length `T`.
      starts: candidate 0-based handoff indices `t` (with `t >= 1` and `t + horizon_steps <= T`).
      proposed_op_windows: array of shape `(M, 1 + horizon_steps)` where column 0 is `op[t - 1]` and
        columns `1..horizon_steps` are shadow-proposed OPs `[op_cand[t], ..., op_cand[t + horizon_steps - 1]]`.
      horizon_steps: number of shadow steps to compare (`1` = model-free first-move comparison; `> 1` requires
        `horizon_steps <= verified_min_dead_time_steps` so historical PV is never extrapolated past dead time).
      verified_min_dead_time_steps: caller-certified minimum transport delay in steps (>= 1).
    """
    sp_a = np.asarray(sp, dtype=np.float64).reshape(-1)
    pv_a = np.asarray(pv, dtype=np.float64).reshape(-1)
    op_a = np.asarray(op, dtype=np.float64).reshape(-1)
    st_idx = np.asarray(starts, dtype=np.int64).reshape(-1)
    prop = np.asarray(proposed_op_windows, dtype=np.float64)

    H = int(horizon_steps)
    d_min = int(verified_min_dead_time_steps)
    if H < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {H}")
    if H > d_min:
        raise ValueError(
            f"Refusing fake closed-loop extrapolation: horizon_steps={H} exceeds "
            f"verified_min_dead_time_steps={d_min}. Restrict shadow comparison to <= dead time "
            f"(or step-0 first move H=1)."
        )
    if prop.shape != (len(st_idx), H + 1):
        raise ValueError(f"proposed_op_windows must have shape ({len(st_idx)}, {H + 1}), got {prop.shape}")

    def _tv(arr: np.ndarray) -> np.ndarray:
        return np.abs(np.diff(arr, axis=1)).sum(axis=1)

    actual = np.stack([op_a[t - 1 : t + H] for t in st_idx], axis=0)
    orig_tv = _tv(actual)
    cand_tv = _tv(prop)
    cand_net = np.abs(prop[:, -1] - prop[:, 0])
    cand_rev = 0.5 * (cand_tv - cand_net)
    orig_first = np.abs(actual[:, 1] - actual[:, 0])
    cand_first = np.abs(prop[:, 1] - prop[:, 0])

    # Classify unchanged-SP & calm windows
    sp_unchanged = np.array([
        np.ptp(sp_a[max(0, t - calm_lookback) : min(len(sp_a), t + H)]) == 0.0 for t in st_idx
    ], dtype=bool)
    calm_prior = np.array([
        sp_unchanged[i] and (np.max(np.abs(pv_a[max(0, t - calm_lookback + 1) : t + 1] - sp_a[t])) <= float(calm_pv_tol))
        for i, t in enumerate(st_idx)
    ], dtype=bool)

    flagged_calm_large = [
        {
            "index": int(st_idx[i]),
            "orig_first_move": float(orig_first[i]),
            "cand_first_move": float(cand_first[i]),
            "cand_cum_travel": float(cand_tv[i]),
            "cand_reverse_travel": float(cand_rev[i]),
        }
        for i in range(len(st_idx))
        if calm_prior[i] and (cand_first[i] > float(large_move_thresh) or cand_tv[i] > float(large_move_thresh))
    ]

    def _agg(mask: np.ndarray) -> dict[str, Any]:
        if not bool(mask.any()):
            return {"count": 0, "orig_travel": 0.0, "cand_travel": 0.0, "ratio": None}
        o_sum = float(orig_tv[mask].sum())
        c_sum = float(cand_tv[mask].sum())
        return {
            "count": int(mask.sum()),
            "orig_first_move_sum": float(orig_first[mask].sum()),
            "cand_first_move_sum": float(cand_first[mask].sum()),
            "orig_travel": o_sum,
            "cand_travel": c_sum,
            "ratio": (c_sum / o_sum) if o_sum > 1e-12 else float("inf"),
            "cand_reverse_travel": float(cand_rev[mask].sum()),
            "orig_over_thresh": int((orig_tv[mask] > float(large_move_thresh)).sum()),
            "cand_over_thresh": int((cand_tv[mask] > float(large_move_thresh)).sum()),
        }

    return {
        "horizon_steps": H,
        "verified_min_dead_time_steps": d_min,
        "assumes_strict_transport_delay": bool(H > 1),
        "is_closed_loop_verified": False,
        "all": _agg(np.ones(len(st_idx), dtype=bool)),
        "sp_unchanged": _agg(sp_unchanged),
        "calm_prior": _agg(calm_prior),
        "sp_changed": _agg(~sp_unchanged),
        "flagged_calm_large_moves": flagged_calm_large,
    }


def compare_flow_loop_three_way(
    *,
    direct_op_policy: Callable[[float, float, float, float, int], float],
    supervisory_sp_policy: Callable[[float, float, float, float, int], float],
    kp: float = 0.05,
    ki: float = 0.01,
    plant_gain: float = 1.6,
    tau: float = 4.0,
    dead_time: int = 7,
    valve_lag: float = 0.35,
    slew_op: float = 2.0,
    slew_sp: float = 4.0,
    supervisory_dt: int = 3,
    tol_band: float = 2.0,
    steps: int = 240,
    noise_std: float = 0.18,
    seed: int = 379,
) -> dict[str, dict[str, dict[str, float]]]:
    """Independent closed-loop 3-way FOPDT dead-time flow-loop comparison (#379 item 3).

    Compares under identical plant dynamics, noise, and slew limits:
      1. `original_pi`: existing velocity-form regulatory PI (`kp`, `ki`);
      2. `direct_op`: external controller writing OP directly every 1s (same `slew_op`);
      3. `supervisory_sp`: external controller writing supervisory SP every `supervisory_dt` steps
         while retaining the existing inner velocity PI loop.
    Separately evaluates `sp_change` and `load_disturbance` scenarios on fixed pre-committed metrics:
    `iae`, `rmse`, `overshoot`, `settle_and_hold_step`, `move_count`, `cmd_travel`, `realized_valve_travel`.
    """
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(noise_std), size=steps)

    def _run_scenario(scenario: Literal["sp_change", "load_disturbance"], mode: str) -> dict[str, float]:
        sp_ext = np.full(steps, 70.0, dtype=np.float64)
        load = np.zeros(steps, dtype=np.float64)
        event_k = 40
        if scenario == "sp_change":
            sp_ext[event_k:] = 85.0
        else:
            load[event_k:] = -12.0

        op_eq = 50.0
        pv_eq = 70.0
        alpha_p = 1.0 - math.exp(-1.0 / max(0.5, float(tau)))
        u_cmd = op_eq
        xv = op_eq
        xv_hist = [op_eq] * (dead_time + 1)
        pv_clean = pv_eq
        pv_prev = pv_eq
        sp_inner = 70.0
        e_prev_inner = 0.0

        errs: list[float] = []
        cmd_moves: list[float] = []
        val_moves: list[float] = []

        for k in range(steps):
            pv_meas = pv_clean + noise[k]
            sp_k = float(sp_ext[k])

            if mode == "original_pi":
                e_k = sp_k - pv_meas
                du = kp * (e_k - e_prev_inner) + ki * e_k
                du = float(np.clip(du, -slew_op, slew_op))
                u_next = float(np.clip(u_cmd + du, 0.0, 100.0))
                e_prev_inner = e_k
            elif mode == "direct_op":
                du = float(direct_op_policy(pv_meas, pv_prev, sp_k, u_cmd, k))
                du = float(np.clip(du, -slew_op, slew_op))
                u_next = float(np.clip(u_cmd + du, 0.0, 100.0))
            elif mode == "supervisory_sp":
                if k % max(1, int(supervisory_dt)) == 0:
                    dsp = float(supervisory_sp_policy(pv_meas, pv_prev, sp_k, sp_inner, k))
                    dsp = float(np.clip(dsp, -slew_sp, slew_sp))
                    sp_inner = float(np.clip(sp_inner + dsp, 0.0, 200.0))
                e_k = sp_inner - pv_meas
                du = kp * (e_k - e_prev_inner) + ki * e_k
                du = float(np.clip(du, -slew_op, slew_op))
                u_next = float(np.clip(u_cmd + du, 0.0, 100.0))
                e_prev_inner = e_k
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            xv_next = xv + (1.0 - float(valve_lag)) * (u_next - xv)
            cmd_moves.append(abs(u_next - u_cmd))
            val_moves.append(abs(xv_next - xv))
            u_cmd = u_next
            xv = xv_next
            xv_hist.append(xv)
            u_delayed = xv_hist.pop(0)
            y_ss = pv_eq + plant_gain * (u_delayed - op_eq) + load[k]
            pv_clean = pv_clean + alpha_p * (y_ss - pv_clean)
            errs.append(sp_k - pv_clean)
            pv_prev = pv_meas

        e_post = np.asarray(errs[event_k:], dtype=np.float64)
        # First step after event_k from which |error| stays <= tol_band until end of episode
        settle = len(e_post)
        for j in range(len(e_post)):
            if bool(np.all(np.abs(e_post[j:]) <= float(tol_band))):
                settle = j
                break
        if scenario == "sp_change":
            overshoot = float(max(0.0, np.max(-e_post)))  # PV above new SP=85
        else:
            overshoot = float(max(0.0, np.max(np.abs(e_post))))

        cm = np.asarray(cmd_moves[event_k:], dtype=np.float64)
        vm = np.asarray(val_moves[event_k:], dtype=np.float64)
        return {
            "iae": float(np.sum(np.abs(e_post))),
            "rmse": float(np.sqrt(np.mean(e_post ** 2))),
            "overshoot": overshoot,
            "settle_and_hold_step": float(settle),
            "move_count": float(np.sum(cm > 0.05)),
            "cmd_travel": float(np.sum(cm)),
            "realized_valve_travel": float(np.sum(vm)),
        }

    out: dict[str, dict[str, dict[str, float]]] = {}
    for scen in ("sp_change", "load_disturbance"):
        out[scen] = {
            mode: _run_scenario(scen, mode)
            for mode in ("original_pi", "direct_op", "supervisory_sp")
        }
    return out


__all__ = [
    "HandbackContract",
    "audit_shadow_handoff_windows",
    "check_pi_handback_necessary_envelope",
    "compare_flow_loop_three_way",
]
