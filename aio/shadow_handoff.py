"""Opt-in offline shadow-mode handoff audit, model-free PI handback necessary-condition envelope,
monotone counterfactual exclusion, scale/unit sensitivity preview, and 4-way dead-time flow-loop
comparison (#379, #381, #382, #383, #384).

STRICT SCOPE & DEPLOYMENT BOUNDARY:
  - Offline pre-commissioning / shadow-mode advisory and evaluation utility ONLY.
  - NEVER imported or called by pure-neural deploy controllers (`AIOM2Controller` / `AIOM3Controller`).
  - Explicitly distinguishes NECESSARY exclusion conditions from SUFFICIENT pass certificates
    (`is_sufficient_pass_certificate` is ALWAYS `False` for open-loop / model-free checks).
  - Never silently rewrites user scale/tol/tracking/rate configs or fabricates closed-loop replay
    past a caller-certified minimum transport delay.
  - Imposes NO hidden universal handback thresholds (all site contract tolerances `a`, `c`, `n`,
    receiver type, and integrator init MUST be declared explicitly by the caller).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_EVEN, ROUND_HALF_UP
from fractions import Fraction
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class HandbackContract:
    """Explicit site handback contract for one-shot external write -> receiving PI handback (#379, #382).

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


@dataclass(frozen=True)
class SupervisoryTickContext:
    """Explicit timestamped context passed to supervisory SP policies (#384).

    Eliminates ambiguity between the fast 1s measurement (`previous_measurement_1s`, `t - 1`) and
    the previous supervisory decision measurement (`previous_decision_measurement`, `t - dt`).
    For AIO models (`dt = supervisory_dt_s`), `previous` MUST be wired to `previous_decision_measurement`
    so `(pv - previous) / dt` reflects the true decision-interval rate of change.
    """

    step: int
    time_s: float
    supervisory_dt_s: float
    pv: float
    previous_measurement_1s: float
    previous_measurement_1s_time_s: float
    previous_decision_measurement: float
    previous_decision_time_s: float
    external_sp: float
    previous_decision_external_sp: float
    inner_sp_current: float
    previous_decision_inner_sp: float
    inner_sp_lo: float
    inner_sp_hi: float
    inner_sp_physical_lo: float
    inner_sp_physical_hi: float
    slew_sp: float


def _clip_val(x: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, x)))


def check_pi_handback_necessary_envelope(
    *,
    contract: HandbackContract,
    v0_proposed: float,
    e0: float,
    old_op: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate model-free necessary handback condition for a single external command `v0_proposed` (#379, #382).

    Handles BOTH in-band (`|e0| <= a`) AND out-of-band (`|e0| > a`) handback cleanly (#382):
      - Conservative limit-inactivity certification uses `B = max(|e0|, a) + a` (never assuming `|e0| <= a`!):
        rate headroom `slew - (kp_hi * B + ki_hi * a + drift) > 0` and box headroom
        `min(v0 - op_lo, op_hi - v0) - v_tol - (kp_hi * B + n * ki_hi * a + n * drift) > 0`.
      - When `limits_guaranteed_inactive` is True, the exact unclipped telescoping PI envelope applies.
      - When `limits_guaranteed_inactive` is False:
          * For `n == 1`: computes the EXACT clipped reachable interval `[v1(-a), v1(+a)]` under
            step-increment clipping (`±slew`) followed by output box clipping (`[op_lo, op_hi]`),
            plus exact worst-case robust clipped interval over `(kp, ki, v0_tol, drift)` corners!
          * For `n >= 2`: refuses to reject via the unclipped linear formula (`verdict =
            "indeterminate_limits_may_activate"`, `necessary_condition_violated = False`) while
            exposing `linear_unclipped_reachable_interval` strictly as an informational reference.
      - For `receiver == "velocity_pi_keep_integrator"`, separates unclipped PI desired reverse jump
        (`desired_reverse_jump_lb`) from actuator-feasible jump (`actuated_reverse_jump_lb`).
      - ALWAYS sets `is_sufficient_pass_certificate = False`.
    """
    n = int(contract.recovery_horizon_steps)
    a = float(contract.pv_band_halfwidth)
    b = float(contract.op_return_target)
    c = float(contract.op_return_halfwidth)
    kp = float(contract.kp)
    ki = float(contract.ki)
    v0 = float(v0_proposed)
    e0_f = float(e0)
    op_lo = float(contract.op_lo)
    op_hi = float(contract.op_hi)
    slew = float(contract.slew_per_step) if contract.slew_per_step is not None else None

    if n < 1:
        raise ValueError(f"recovery_horizon_steps must be >= 1, got {n}")
    if a <= 0.0:
        raise ValueError(f"pv_band_halfwidth must be > 0, got {a}")
    if c < 0.0:
        raise ValueError(f"op_return_halfwidth must be >= 0, got {c}")
    if kp < 0.0 or ki < 0.0:
        raise ValueError(f"PI gains must be non-negative, got kp={kp}, ki={ki}")
    if slew is not None and slew < 0.0:
        raise ValueError(f"slew_per_step must be >= 0, got {slew}")

    kp_lo = kp * max(0.0, 1.0 - float(contract.kp_rel_unc))
    kp_hi = kp * (1.0 + max(0.0, float(contract.kp_rel_unc)))
    ki_lo = ki * max(0.0, 1.0 - float(contract.ki_rel_unc))
    ki_hi = ki * (1.0 + max(0.0, float(contract.ki_rel_unc)))
    v_tol = max(0.0, float(contract.v0_abs_tol))
    drift_step = max(0.0, float(contract.drift_per_step))
    out_of_band_at_handoff = bool(abs(e0_f) > a + 1e-12)

    if contract.receiver == "velocity_pi_keep_integrator":
        if old_op is None:
            raise ValueError("old_op is required when receiver='velocity_pi_keep_integrator'")
        old_f = float(old_op)
        jump_des = max(0.0, abs(v0 - old_f) - kp * (abs(e0_f) + a) - ki * a)
        jump_des_rob = max(
            0.0,
            abs(v0 - old_f) - v_tol - kp_hi * (abs(e0_f) + a) - ki_hi * a - drift_step,
        )
        max_act_step = max(0.0, op_hi - op_lo)
        if slew is not None:
            max_act_step = min(max_act_step, slew)
        jump_act = min(jump_des, max_act_step)
        jump_act_rob = min(jump_des_rob, max_act_step)
        return {
            "receiver": contract.receiver,
            "recovery_target": contract.recovery_target,
            "verdict": "keep_integrator_jump_diagnostic",
            "out_of_band_at_handoff": out_of_band_at_handoff,
            "necessary_condition_violated": False,
            "robust_violated": False,
            "robust_drift_violated": False,
            "is_sufficient_pass_certificate": False,
            "next_step_reverse_jump_lb": float(jump_des),
            "next_step_reverse_jump_lb_robust": float(jump_des_rob),
            "desired_reverse_jump_lb": float(jump_des),
            "desired_reverse_jump_lb_robust": float(jump_des_rob),
            "actuated_reverse_jump_lb": float(jump_act),
            "actuated_reverse_jump_lb_robust": float(jump_act_rob),
            "admissible_v0_interval": (op_lo, op_hi),
        }

    if contract.receiver != "velocity_pi_track_external":
        raise ValueError(f"Unsupported receiver={contract.receiver!r}")

    if contract.recovery_target == "pv_only":
        return {
            "receiver": contract.receiver,
            "recovery_target": "pv_only",
            "verdict": "pv_only_no_op_return_constraint",
            "out_of_band_at_handoff": out_of_band_at_handoff,
            "necessary_condition_violated": False,
            "robust_violated": False,
            "robust_drift_violated": False,
            "is_sufficient_pass_certificate": False,
            "admissible_v0_interval": (op_lo, op_hi),
        }

    # Exact linear unclipped reference envelope
    center = b + kp * e0_f
    allowance = c + (kp + n * ki) * a
    dist = abs(v0 - center)
    linear_gap = dist - allowance
    op_center_after_e0 = v0 - kp * e0_f
    reach = (kp + n * ki) * a
    linear_reachable = (float(op_center_after_e0 - reach), float(op_center_after_e0 + reach))

    # Conservative limit-inactivity check valid for BOTH |e0| <= a AND |e0| > a (#382)!
    B_err = max(abs(e0_f), a) + a
    headroom = min(v0 - op_lo, op_hi - v0) - v_tol - (kp_hi * B_err + n * ki_hi * a + drift_step * n)
    rate_ok = True
    if slew is not None:
        rate_ok = (slew - (kp_hi * B_err + ki_hi * a + drift_step)) > 0.0
    limits_inactive = bool(headroom > 0.0 and rate_ok)

    if ki > 0.0:
        earliest = max(1, int(math.ceil((dist - c - kp * a - 1e-10) / (ki * a)))) if dist > c + kp * a + 1e-10 else 1
        min_iae = max(0.0, (dist - c - kp * a) / ki)
    else:
        earliest = 1 if linear_gap <= 1e-10 else (n + 1)
        min_iae = float("inf") if linear_gap > 1e-10 else 0.0
    denom_peak = kp + n * ki
    min_pv_peak = (max(0.0, dist - c) / denom_peak) if denom_peak > 0.0 else (float("inf") if dist > c else 0.0)

    if limits_inactive:
        violated = bool(linear_gap > 1e-10)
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
        return {
            "receiver": contract.receiver,
            "recovery_target": contract.recovery_target,
            "verdict": "excluded_impossible" if violated else "not_excluded_necessary_only",
            "out_of_band_at_handoff": out_of_band_at_handoff,
            "necessary_condition_violated": violated,
            "robust_violated": bool(robust_gap > 1e-10),
            "robust_drift_violated": bool(robust_drift_gap > 1e-10),
            "is_sufficient_pass_certificate": False,
            "limits_guaranteed_inactive": True,
            "center": float(center),
            "allowance": float(allowance),
            "gap": float(linear_gap),
            "robust_gap": float(robust_gap),
            "robust_drift_gap": float(robust_drift_gap),
            "admissible_v0_interval": (float(center - allowance), float(center + allowance)),
            "reachable_op_interval": linear_reachable,
            "linear_unclipped_reachable_interval": linear_reachable,
            "earliest_possible_return_step": int(earliest),
            "min_pv_peak_for_return": float(min_pv_peak),
            "min_cumulative_iae": float(min_iae),
        }

    # Limits MAY activate: exact clipped evaluation for n == 1, indeterminate for n >= 2 (#382)!
    if n == 1:
        def _v1_clipped(v0_c: float, kp_c: float, ki_c: float, e1_c: float, dr_c: float) -> float:
            du_raw = kp_c * (e1_c - e0_f) + ki_c * e1_c + dr_c
            du_eff = _clip_val(du_raw, -slew, slew) if slew is not None else du_raw
            return _clip_val(v0_c + du_eff, op_lo, op_hi)

        v1_lo = _v1_clipped(v0, kp, ki, -a, 0.0)
        v1_hi = _v1_clipped(v0, kp, ki, +a, 0.0)
        if v1_lo > v1_hi:
            v1_lo, v1_hi = v1_hi, v1_lo
        gap_n1 = max((b - c) - v1_hi, v1_lo - (b + c))
        viol_n1 = bool(gap_n1 > 1e-10)

        rob_vals = [
            _v1_clipped(v0 + sv, k_c, i_c, se, 0.0)
            for sv in (-v_tol, v_tol)
            for k_c in (kp_lo, kp_hi)
            for i_c in (ki_lo, ki_hi)
            for se in (-a, a)
        ]
        rob_lo, rob_hi = min(rob_vals), max(rob_vals)
        rob_gap_n1 = max((b - c) - rob_hi, rob_lo - (b + c))

        rd_vals = [
            _v1_clipped(v0 + sv, k_c, i_c, se, sd)
            for sv in (-v_tol, v_tol)
            for k_c in (kp_lo, kp_hi)
            for i_c in (ki_lo, ki_hi)
            for se in (-a, a)
            for sd in (-drift_step, drift_step)
        ]
        rd_lo, rd_hi = min(rd_vals), max(rd_vals)
        rd_gap_n1 = max((b - c) - rd_hi, rd_lo - (b + c))

        return {
            "receiver": contract.receiver,
            "recovery_target": contract.recovery_target,
            "verdict": "excluded_impossible_exact_n1_clipped" if viol_n1 else "not_excluded_exact_n1_clipped",
            "out_of_band_at_handoff": out_of_band_at_handoff,
            "necessary_condition_violated": viol_n1,
            "robust_violated": bool(rob_gap_n1 > 1e-10),
            "robust_drift_violated": bool(rd_gap_n1 > 1e-10),
            "is_sufficient_pass_certificate": False,
            "limits_guaranteed_inactive": False,
            "center": float(center),
            "allowance": float(allowance),
            "gap": float(gap_n1),
            "robust_gap": float(rob_gap_n1),
            "robust_drift_gap": float(rd_gap_n1),
            "admissible_v0_interval": None,
            "reachable_op_interval": (float(v1_lo), float(v1_hi)),
            "robust_reachable_op_interval": (float(rob_lo), float(rob_hi)),
            "linear_unclipped_reachable_interval": linear_reachable,
            "earliest_possible_return_step": 1 if not viol_n1 else 2,
            "min_pv_peak_for_return": None,
            "min_cumulative_iae": None,
        }

    # n >= 2 with potentially active saturation: DO NOT falsely reject using the unclipped linear bound!
    return {
        "receiver": contract.receiver,
        "recovery_target": contract.recovery_target,
        "verdict": "indeterminate_limits_may_activate",
        "out_of_band_at_handoff": out_of_band_at_handoff,
        "necessary_condition_violated": False,
        "robust_violated": False,
        "robust_drift_violated": False,
        "is_sufficient_pass_certificate": False,
        "limits_guaranteed_inactive": False,
        "center": float(center),
        "allowance": float(allowance),
        "gap": None,
        "robust_gap": None,
        "robust_drift_gap": None,
        "admissible_v0_interval": None,
        "reachable_op_interval": None,
        "linear_unclipped_reachable_interval": linear_reachable,
        "earliest_possible_return_step": None,
        "min_pv_peak_for_return": None,
        "min_cumulative_iae": None,
    }


def _to_frac(x: float) -> Fraction:
    """Convert decimal float to exact rational (`Fraction(str(x))` avoids binary-float artifacts like 0.05 -> 36028797.../2^59)."""
    return Fraction(str(float(x)))


def _pwa_eval_seg(x0: Fraction, x1: Fraction, y0: Fraction, y1: Fraction, x: Fraction) -> Fraction:
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _pwa_clip_box(
    segs: list[tuple[Fraction, Fraction, Fraction, Fraction]],
    lo: Fraction,
    hi: Fraction,
) -> list[tuple[Fraction, Fraction, Fraction, Fraction]]:
    """Clip a continuous piecewise-affine function to `[lo, hi]` and merge collinear adjacent pieces."""
    out: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for x0, x1, y0, y1 in segs:
        if x1 <= x0:
            continue
        cuts = [x0, x1]
        if y1 != y0:
            for b in (lo, hi):
                if (y0 < b < y1) or (y1 < b < y0):
                    xc = x0 + (b - y0) * (x1 - x0) / (y1 - y0)
                    if x0 < xc < x1:
                        cuts.append(xc)
        cuts = sorted(set(cuts))
        for a_x, b_x in zip(cuts[:-1], cuts[1:]):
            ya = _pwa_eval_seg(x0, x1, y0, y1, a_x)
            yb = _pwa_eval_seg(x0, x1, y0, y1, b_x)
            ya_c = lo if ya < lo else (hi if ya > hi else ya)
            yb_c = lo if yb < lo else (hi if yb > hi else yb)
            out.append((a_x, b_x, ya_c, yb_c))
    return _pwa_merge(out)


def _pwa_merge(
    segs: list[tuple[Fraction, Fraction, Fraction, Fraction]],
) -> list[tuple[Fraction, Fraction, Fraction, Fraction]]:
    if not segs:
        return []
    merged: list[tuple[Fraction, Fraction, Fraction, Fraction]] = [segs[0]]
    for x0, x1, y0, y1 in segs[1:]:
        if x1 <= x0:
            continue
        px0, px1, py0, py1 = merged[-1]
        if px1 == x0 and py1 == y0:
            s_prev = (py1 - py0) / (px1 - px0)
            s_cur = (y1 - y0) / (x1 - x0)
            if s_prev == s_cur:
                merged[-1] = (px0, x1, py0, y1)
                continue
        merged.append((x0, x1, y0, y1))
    return merged


def _pwa_envelope(
    candidates: list[list[tuple[Fraction, Fraction, Fraction, Fraction]]],
    *,
    dom_lo: Fraction,
    dom_hi: Fraction,
    mode: Literal["max", "min"],
) -> list[tuple[Fraction, Fraction, Fraction, Fraction]]:
    """Exact pointwise upper (`mode='max'`) or lower (`mode='min'`) envelope of piecewise-affine pieces on `[dom_lo, dom_hi]`."""
    xs_set: set[Fraction] = {dom_lo, dom_hi}
    all_segs: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for pwa in candidates:
        for x0, x1, y0, y1 in pwa:
            c0 = max(dom_lo, x0)
            c1 = min(dom_hi, x1)
            if c1 > c0:
                cy0 = _pwa_eval_seg(x0, x1, y0, y1, c0)
                cy1 = _pwa_eval_seg(x0, x1, y0, y1, c1)
                all_segs.append((c0, c1, cy0, cy1))
                xs_set.add(c0)
                xs_set.add(c1)
    xs = sorted(xs_set)
    out: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    take_max = mode == "max"

    for xa, xb in zip(xs[:-1], xs[1:]):
        active: list[tuple[Fraction, Fraction]] = []
        for x0, x1, y0, y1 in all_segs:
            if x0 <= xa and x1 >= xb:
                ya = _pwa_eval_seg(x0, x1, y0, y1, xa)
                yb = _pwa_eval_seg(x0, x1, y0, y1, xb)
                active.append((ya, yb))
        # Deduplicate identical affine lines on [xa, xb]
        uniq = list(dict.fromkeys(active))
        sub_xs: set[Fraction] = {xa, xb}
        dx = xb - xa
        for i in range(len(uniq)):
            ya_i, yb_i = uniq[i]
            da_i = yb_i - ya_i
            for j in range(i + 1, len(uniq)):
                ya_j, yb_j = uniq[j]
                da_j = yb_j - ya_j
                denom = da_i - da_j
                if denom != 0:
                    t = (ya_j - ya_i) / denom
                    if Fraction(0) < t < Fraction(1):
                        sub_xs.add(xa + t * dx)
        sxs = sorted(sub_xs)
        for sx0, sx1 in zip(sxs[:-1], sxs[1:]):
            xm = (sx0 + sx1) / 2
            best_idx = 0
            best_vm: Optional[Fraction] = None
            for idx, (ya, yb) in enumerate(uniq):
                vm = ya + (yb - ya) * (xm - xa) / dx
                if best_vm is None or (vm > best_vm if take_max else vm < best_vm):
                    best_vm = vm
                    best_idx = idx
            ya_b, yb_b = uniq[best_idx]
            y_s0 = ya_b + (yb_b - ya_b) * (sx0 - xa) / dx
            y_s1 = ya_b + (yb_b - ya_b) * (sx1 - xa) / dx
            out.append((sx0, sx1, y_s0, y_s1))
    return _pwa_merge(out)


def _pwa_step_velocity_pi(
    prev_pwa: list[tuple[Fraction, Fraction, Fraction, Fraction]],
    *,
    a: Fraction,
    kp: Fraction,
    ki: Fraction,
    r: Fraction,
    op_lo: Fraction,
    op_hi: Fraction,
    mode: Literal["max", "min"],
) -> list[tuple[Fraction, Fraction, Fraction, Fraction]]:
    """Exact 1-step DP transition for slew- & box-clipped velocity PI:
    F_k(x) = clip_[op_lo, op_hi] opt_{z in [-a, a]} [ F_{k-1}(z) + clip_[-r, r]((kp + ki)*x - kp*z) ].
    """
    pi_sum = kp + ki
    cands: list[list[tuple[Fraction, Fraction, Fraction, Fraction]]] = []

    # 1. Fixed knots z = z_j of prev_pwa (always includes z = -a and z = +a)
    knots: dict[Fraction, Fraction] = {}
    for x0, x1, y0, y1 in prev_pwa:
        knots[x0] = y0
        knots[x1] = y1
    for zj, yj in knots.items():
        # h_j(x) = yj + clip_[-r, r]((kp + ki)*x - kp*zj) on [-a, a]
        y_lo_x = pi_sum * (-a) - kp * zj
        y_hi_x = pi_sum * a - kp * zj
        clipped_du = _pwa_clip_box([(-a, a, y_lo_x, y_hi_x)], -r, r)
        cands.append([(sx0, sx1, yj + sy0, yj + sy1) for sx0, sx1, sy0, sy1 in clipped_du])

    # 2. Moving slew-clip kinks z_hi(x) = ((kp + ki)*x - r)/kp (du=+r) and z_lo(x) = ((kp + ki)*x + r)/kp (du=-r)
    if kp != 0 and pi_sum != 0:
        for shift_r in (r, -r):
            # (kp + ki)*x - kp*z = shift_r  ==>  x(z) = (kp*z + shift_r) / (kp + ki)
            moved: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
            for z0, z1, y0, y1 in prev_pwa:
                x_of_z0 = (kp * z0 + shift_r) / pi_sum
                x_of_z1 = (kp * z1 + shift_r) / pi_sum
                if x_of_z0 < x_of_z1:
                    moved.append((x_of_z0, x_of_z1, y0 + shift_r, y1 + shift_r))
                elif x_of_z1 < x_of_z0:
                    moved.append((x_of_z1, x_of_z0, y1 + shift_r, y0 + shift_r))
            if moved:
                cands.append(moved)

    env = _pwa_envelope(cands, dom_lo=-a, dom_hi=a, mode=mode)
    return _pwa_clip_box(env, op_lo, op_hi)


def check_velocity_pi_clipped_multistep_envelope(
    *,
    contract: HandbackContract,
    v0_proposed: float,
    e0: float,
    max_horizon_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Opt-in exact rational piecewise-affine DP for slew- & box-clipped velocity PI handback (#382).

    STRICT SCOPE:
      - Applies ONLY when the site explicitly asserts the receiving controller is an exact known-gain
        `velocity_pi_track_external` (`kp`, `ki`, `slew_per_step`, `[op_lo, op_hi]`, increment-clip
        followed by output-box-clip, zero unknown parameter uncertainty or drift).
      - Computes the exact reachable OP interval `[L_k, U_k]` over ALL adversarial in-band error
        sequences `e_1..e_k in [-a, +a]` (including out-of-band `|e0| > a` and repeated slew clipping!)
        via exact `fractions.Fraction` piecewise-affine envelopes:
            F_k(x) = clip_OP opt_{z in [-a, a]} [ F_{k-1}(z) + clip_+-r((kp + ki)*x - kp*z) ].
      - If `[L_n, U_n]` misses `[c - b, c + b]`, the handback is mathematically impossible under the
        declared receiver. If it intersects, that proves ONLY existence of a mathematical error path —
        NOT that the real plant can follow it (`is_sufficient_pass_certificate` is ALWAYS `False`).
    """
    if contract.receiver != "velocity_pi_track_external":
        raise ValueError(
            "check_velocity_pi_clipped_multistep_envelope applies only to receiver='velocity_pi_track_external'"
        )
    if contract.slew_per_step is None:
        raise ValueError("slew_per_step must be specified for clipped multi-step DP; use check_pi_handback_necessary_envelope for unclipped linear bounds.")
    n = int(contract.recovery_horizon_steps)
    n_max = n if max_horizon_steps is None else max(n, int(max_horizon_steps))
    if n < 1:
        raise ValueError(f"recovery_horizon_steps must be >= 1, got {n}")

    a = _to_frac(max(0.0, contract.pv_band_halfwidth))
    kp = _to_frac(contract.kp)
    ki = _to_frac(contract.ki)
    r = _to_frac(max(0.0, contract.slew_per_step))
    op_lo = _to_frac(contract.op_lo)
    op_hi = _to_frac(contract.op_hi)
    v0 = _to_frac(v0_proposed)
    e0_f = _to_frac(e0)
    c = _to_frac(contract.op_return_target)
    b = _to_frac(max(0.0, contract.op_return_halfwidth))
    tgt_lo, tgt_hi = c - b, c + b

    # Step 1 exact clipped profile (identical for upper and lower since e0, v0 are fixed)
    if a == 0:
        du1 = (kp + ki) * Fraction(0) - kp * e0_f
        du1_c = -r if du1 < -r else (r if du1 > r else du1)
        v1 = v0 + du1_c
        v1_c = op_lo if v1 < op_lo else (op_hi if v1 > op_hi else v1)
        per_step: list[tuple[float, float]] = [(float(v1_c), float(v1_c))]
        cur_v = v1_c
        for _ in range(2, n_max + 1):
            per_step.append((float(cur_v), float(cur_v)))
        lo_n, hi_n = per_step[n - 1]
        earliest = 1 if (tgt_lo <= v1_c <= tgt_hi) else None
    else:
        pi_sum = kp + ki
        du1_segs = _pwa_clip_box([(-a, a, pi_sum * (-a) - kp * e0_f, pi_sum * a - kp * e0_f)], -r, r)
        u_pwa = _pwa_clip_box([(x0, x1, v0 + y0, v0 + y1) for x0, x1, y0, y1 in du1_segs], op_lo, op_hi)
        l_pwa = list(u_pwa)

        def _range(pwa: list[tuple[Fraction, Fraction, Fraction, Fraction]]) -> tuple[Fraction, Fraction]:
            ys = [y for _, _, y0, y1 in pwa for y in (y0, y1)]
            return min(ys), max(ys)

        per_step_frac: list[tuple[Fraction, Fraction]] = [(_range(l_pwa)[0], _range(u_pwa)[1])]
        for _ in range(2, n_max + 1):
            u_pwa = _pwa_step_velocity_pi(u_pwa, a=a, kp=kp, ki=ki, r=r, op_lo=op_lo, op_hi=op_hi, mode="max")
            l_pwa = _pwa_step_velocity_pi(l_pwa, a=a, kp=kp, ki=ki, r=r, op_lo=op_lo, op_hi=op_hi, mode="min")
            per_step_frac.append((_range(l_pwa)[0], _range(u_pwa)[1]))

        per_step = [(float(lo_k), float(hi_k)) for lo_k, hi_k in per_step_frac]
        lo_nf, hi_nf = per_step_frac[n - 1]
        lo_n, hi_n = float(lo_nf), float(hi_nf)
        earliest = None
        for idx, (lk, hk) in enumerate(per_step_frac, start=1):
            if hk >= tgt_lo and lk <= tgt_hi:
                earliest = idx
                break

    violated = bool((hi_n < float(tgt_lo) - 1e-12) or (lo_n > float(tgt_hi) + 1e-12))
    gap = max(0.0, float(tgt_lo) - hi_n, lo_n - float(tgt_hi))
    return {
        "receiver": contract.receiver,
        "exact_rational_dp": True,
        "requires_known_exact_pi_gains_and_clipping_order": True,
        "is_sufficient_pass_certificate": False,
        "necessary_condition_violated": violated,
        "verdict": "excluded_exact_clipped_dp" if violated else "not_excluded_exact_clipped_dp",
        "reachable_op_interval": (lo_n, hi_n),
        "recovery_target": (float(tgt_lo), float(tgt_hi)),
        "gap": float(gap),
        "earliest_possible_return_step": earliest,
        "per_step_intervals": per_step,
    }


@dataclass(frozen=True)
class TimedDeliveryOrder:
    """Explicit task & timed-delivery contract separating write cadence from sampling window (#392).

    Default `delivery_mode="continuous"` (with `sample_window_start_s=None`) preserves standard
    continuous regulation. Any timed-delivery clause MUST be carried explicitly rather than
    faking `dt` from the write period to the sampling time (which would fabricate extra write authority).
    """

    obs_period_s: float
    next_write_time_s: float
    sample_window_start_s: Optional[float] = None
    sample_window_end_s: Optional[float] = None
    delivery_mode: Literal["continuous", "point_sample", "window_sustained"] = "continuous"
    remaining_writes: Optional[int] = None
    total_travel_budget: Optional[float] = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.obs_period_s)) or float(self.obs_period_s) <= 0.0:
            raise ValueError(f"obs_period_s must be finite and > 0, got {self.obs_period_s!r}")
        if not math.isfinite(float(self.next_write_time_s)) or float(self.next_write_time_s) < 0.0:
            raise ValueError(f"next_write_time_s must be finite and >= 0, got {self.next_write_time_s!r}")
        if self.delivery_mode not in ("continuous", "point_sample", "window_sustained"):
            raise ValueError(
                f"delivery_mode must be 'continuous', 'point_sample', or 'window_sustained', got {self.delivery_mode!r}"
            )
        if self.remaining_writes is not None and int(self.remaining_writes) < 0:
            raise ValueError(f"remaining_writes must be >= 0, got {self.remaining_writes!r}")
        if self.total_travel_budget is not None and (
            not math.isfinite(float(self.total_travel_budget)) or float(self.total_travel_budget) < 0.0
        ):
            raise ValueError(f"total_travel_budget must be finite and >= 0, got {self.total_travel_budget!r}")
        if self.sample_window_start_s is not None:
            s0 = float(self.sample_window_start_s)
            if not math.isfinite(s0) or s0 < 0.0:
                raise ValueError(f"sample_window_start_s must be finite and >= 0, got {self.sample_window_start_s!r}")
            s1 = s0 if self.sample_window_end_s is None else float(self.sample_window_end_s)
            if not math.isfinite(s1) or s1 < s0:
                raise ValueError(
                    f"sample_window_end_s ({self.sample_window_end_s!r}) must be finite and >= sample_window_start_s ({s0!r})"
                )
        elif self.sample_window_end_s is not None:
            raise ValueError("sample_window_end_s requires sample_window_start_s")
        elif self.delivery_mode != "continuous":
            raise ValueError(f"delivery_mode={self.delivery_mode!r} requires sample_window_start_s")

    def is_timed_delivery(self) -> bool:
        return self.delivery_mode != "continuous" or self.sample_window_start_s is not None


def validate_timed_delivery_contract(
    order: TimedDeliveryOrder,
    *,
    policy_supports_delivery_clause: bool = False,
    encoded_dt_s: Optional[float] = None,
) -> dict[str, Any]:
    """Gate whether a controller's public observation contract can accept a `TimedDeliveryOrder` (#392).

    - Without a timed-delivery clause (`continuous`), standard regulation proceeds normally.
    - With a timed-delivery clause (`point_sample` or `window_sustained`), a policy lacking a
      dedicated sampling-window input MUST NOT pass off its continuous-regulation output as a
      verified timed-delivery proposal (`accepted=False`), and callers MUST NOT substitute
      `sample_window_start_s` into `dt` (`dt_write_period_mismatch=True`).
    """
    warns: list[str] = []
    dt_mismatch = False
    if encoded_dt_s is not None:
        edt = float(encoded_dt_s)
        if not math.isfinite(edt) or edt <= 0.0:
            raise ValueError(f"encoded_dt_s must be finite and > 0, got {encoded_dt_s!r}")
        if float(order.next_write_time_s) > 0.0 and abs(edt - float(order.next_write_time_s)) > 1e-9:
            dt_mismatch = True
            warns.append(
                f"encoded_dt_s={edt:g}s != next_write_time_s={float(order.next_write_time_s):g}s: "
                "do NOT substitute the sampling time into `dt`, as that fabricates nonexistent write authority."
            )

    if not order.is_timed_delivery():
        return {
            "accepted": not dt_mismatch,
            "mode": "continuous_regulation",
            "reason": ("dt_write_period_mismatch" if dt_mismatch else "ok"),
            "can_certify_timed_delivery": False,
            "dt_write_period_mismatch": dt_mismatch,
            "is_sufficient_pass_certificate": False,
            "warnings": tuple(warns),
        }

    if not bool(policy_supports_delivery_clause):
        warns.append(
            "Current public observation schema has no dedicated sampling-window input; refusing to treat "
            "a continuous-regulation output as a verified timed-delivery recommendation (#392)."
        )
        return {
            "accepted": False,
            "mode": str(order.delivery_mode),
            "reason": (
                "dt_write_period_mismatch_and_unsupported_delivery_clause"
                if dt_mismatch
                else "timed_delivery_clause_unsupported_by_public_obs"
            ),
            "can_certify_timed_delivery": False,
            "dt_write_period_mismatch": dt_mismatch,
            "sample_window_s": (
                float(order.sample_window_start_s),
                float(order.sample_window_start_s if order.sample_window_end_s is None else order.sample_window_end_s),
            ),
            "remaining_writes": order.remaining_writes,
            "total_travel_budget": order.total_travel_budget,
            "is_sufficient_pass_certificate": False,
            "warnings": tuple(warns),
        }

    if dt_mismatch:
        return {
            "accepted": False,
            "mode": str(order.delivery_mode),
            "reason": "dt_write_period_mismatch",
            "can_certify_timed_delivery": False,
            "dt_write_period_mismatch": True,
            "sample_window_s": (
                float(order.sample_window_start_s),
                float(order.sample_window_start_s if order.sample_window_end_s is None else order.sample_window_end_s),
            ),
            "remaining_writes": order.remaining_writes,
            "total_travel_budget": order.total_travel_budget,
            "is_sufficient_pass_certificate": False,
            "warnings": tuple(warns),
        }

    return {
        "accepted": True,
        "mode": str(order.delivery_mode),
        "reason": "ok",
        "can_certify_timed_delivery": False,
        "dt_write_period_mismatch": False,
        "sample_window_s": (
            float(order.sample_window_start_s),
            float(order.sample_window_start_s if order.sample_window_end_s is None else order.sample_window_end_s),
        ),
        "remaining_writes": order.remaining_writes,
        "total_travel_budget": order.total_travel_budget,
        "is_sufficient_pass_certificate": False,
        "warnings": tuple(warns),
    }


def check_timed_delivery_opposite_side_conflict(
    *,
    logged_u_window: Sequence[float] | np.ndarray,
    logged_y_early_window: Sequence[float] | np.ndarray,
    logged_y_late_window: Sequence[float] | np.ndarray,
    goal: float,
    tol: float,
    t_early_s: float,
    t_late_s: float,
    delta_u: float = 0.0,
    delta_y: float = 1.0,
    direct_acting: bool = True,
    proposed_u_early: Optional[float] = None,
    proposed_u_late: Optional[float] = None,
    executed_u_early: Optional[float] = None,
    executed_u_late: Optional[float] = None,
    u_bounds: Optional[tuple[float, float]] = None,
    proposal_tol: float = 1e-6,
) -> dict[str, Any]:
    """Model-free monotone opposite-side conflict audit for two sampling horizons sharing one write (#392, #396).

    Given one logged constant-hold step (`logged_u_window`) and measured response neighborhoods around
    an early (`t_early_s`) and late (`t_late_s`) sampling time for the same target band `goal ± tol`:
      - Checks whether exact monotonicity forces `u_early` and `u_late` onto strictly opposite sides
        of the logged reference command (`single_constant_action_cannot_satisfy_both` /
        `strict_opposite_side_conflict`).
      - Separately evaluates each order's proposal (or actual executed command `executed_u_early` /
        `executed_u_late` when panel quantization is known) via `check_monotone_counterfactual_exclusion`,
        yielding `at_least_one_proposal_excluded`.
      - Strictly decouples the display/similarity hint `same_proposal_within_tol` (`proposal_tol`) from
        feasibility/rejection (#396): `cannot_jointly_satisfy_both` is `True` ONLY when at least one
        order's actual executed command is individually excluded OR both orders execute the EXACT same
        physical value (`proposals_collapse_to_same_executed_value=True`) under a strict opposite-side
        conflict. Changing `proposal_tol` NEVER flips `cannot_jointly_satisfy_both`!
    Individual order feasibility is NOT proven by monotonicity alone (`proves_individual_feasibility=False`).
    """
    u_arr = np.asarray(logged_u_window, dtype=np.float64).reshape(-1)
    ye_arr = np.asarray(logged_y_early_window, dtype=np.float64).reshape(-1)
    yl_arr = np.asarray(logged_y_late_window, dtype=np.float64).reshape(-1)
    if u_arr.size == 0 or ye_arr.size == 0 or yl_arr.size == 0:
        raise ValueError("logged_u_window, logged_y_early_window, and logged_y_late_window must be non-empty")
    u_min, u_max = float(np.min(u_arr)), float(np.max(u_arr))
    ye_min, ye_max = float(np.min(ye_arr)), float(np.max(ye_arr))
    yl_min, yl_max = float(np.min(yl_arr)), float(np.max(yl_arr))
    du = max(0.0, float(delta_u))
    dy = max(0.0, float(delta_y))
    g = float(goal)
    t = max(0.0, float(tol))

    def _req_side(y_lo: float, y_hi: float) -> tuple[str, Optional[float]]:
        # Under direct-acting monotone constant hold:
        #   if y_hi + dy < g - t, any u <= u_min - du is excluded -> must lie strictly above u_min - du.
        #   if y_lo - dy > g + t, any u >= u_max + du is excluded -> must lie strictly below u_max + du.
        too_cool = (y_hi + dy) < (g - t - 1e-9)
        too_warm = (y_lo - dy) > (g + t + 1e-9)
        if direct_acting:
            if too_cool:
                return "above_ref", float(y_hi + dy)
            if too_warm:
                return "below_ref", float(y_lo - dy)
        else:
            if too_cool:
                return "below_ref", float(y_hi + dy)
            if too_warm:
                return "above_ref", float(y_lo - dy)
        return "unconstrained", None

    side_early, bound_early = _req_side(ye_min, ye_max)
    side_late, bound_late = _req_side(yl_min, yl_max)
    opposite_sides = (
        (side_early == "above_ref" and side_late == "below_ref")
        or (side_early == "below_ref" and side_late == "above_ref")
    )
    # Exact conflict (delta_u == 0) requires u_min == u_max (or overlapping exclusion rays: u_min >= u_max -> impossible unless equal)
    # Specifically, u > u_min AND u < u_max has NO solution iff u_min >= u_max (constant hold u_min == u_max).
    strict_conflict = bool(opposite_sides and (u_min >= u_max - 1e-12))
    # With relative execution uncertainty +/- du, allowed intervals are (u_min - du, +inf) and (-inf, u_max + du),
    # which overlap on (u_min - du, u_max + du) whenever du > 0!
    robust_conflict = bool(opposite_sides and (u_min - du >= u_max + du - 1e-12))

    u_eval_early = executed_u_early if executed_u_early is not None else proposed_u_early
    u_eval_late = executed_u_late if executed_u_late is not None else proposed_u_late

    early_excl = (
        check_monotone_counterfactual_exclusion(
            logged_u_window=u_arr,
            logged_y_end_window=ye_arr,
            proposed_u=float(u_eval_early),
            goal=g,
            tol=t,
            delta_u=du,
            delta_y=dy,
            delivery_horizon_s=float(t_early_s),
            max_commands_allowed=1,
            direct_acting=direct_acting,
        )
        if u_eval_early is not None
        else None
    )
    late_excl = (
        check_monotone_counterfactual_exclusion(
            logged_u_window=u_arr,
            logged_y_end_window=yl_arr,
            proposed_u=float(u_eval_late),
            goal=g,
            tol=t,
            delta_u=du,
            delta_y=dy,
            delivery_horizon_s=float(t_late_s),
            max_commands_allowed=1,
            direct_acting=direct_acting,
        )
        if u_eval_late is not None
        else None
    )
    tol_u = max(0.0, float(proposal_tol))
    same_proposal = (
        bool(abs(float(proposed_u_early) - float(proposed_u_late)) <= tol_u)
        if (proposed_u_early is not None and proposed_u_late is not None)
        else None
    )
    exact_same_executed = (
        bool(float(u_eval_early) == float(u_eval_late))
        if (u_eval_early is not None and u_eval_late is not None)
        else None
    )
    at_least_one_excluded = (
        bool(
            (early_excl is not None and bool(early_excl["excluded"]))
            or (late_excl is not None and bool(late_excl["excluded"]))
        )
        if (early_excl is not None or late_excl is not None)
        else None
    )
    proposals_saturated: Optional[dict[str, Any]] = None
    if u_bounds is not None:
        u_lo, u_hi = float(u_bounds[0]), float(u_bounds[1])
        if not (math.isfinite(u_lo) and math.isfinite(u_hi)) or u_lo > u_hi:
            raise ValueError(f"u_bounds must be finite (u_low <= u_high), got {u_bounds!r}")

        def _sat_side(val: Optional[float]) -> Optional[str]:
            if val is None:
                return None
            v = float(val)
            if v <= u_lo + 1e-12:
                return "lower"
            if v >= u_hi - 1e-12:
                return "upper"
            return None

        e_sat = _sat_side(u_eval_early)
        l_sat = _sat_side(u_eval_late)
        proposals_saturated = {
            "u_bounds": (u_lo, u_hi),
            "early": e_sat,
            "late": l_sat,
            "both_same_bound": bool(e_sat is not None and e_sat == l_sat),
        }
    # #396: Display similarity (`proposal_tol`) MUST NEVER drive rejection/feasibility!
    # Two distinct proposals can only be ruled unable to jointly satisfy both orders when:
    #   (a) at least one order's actual executed command is individually excluded, OR
    #   (b) both orders actually collapse to the exact same physical executed value under a
    #       strict opposite-side conflict (no single constant action can satisfy both).
    if u_eval_early is not None and u_eval_late is not None:
        cannot_jointly_satisfy_both: Optional[bool] = bool(
            bool(at_least_one_excluded) or (bool(exact_same_executed) and strict_conflict)
        )
    elif at_least_one_excluded is not None:
        cannot_jointly_satisfy_both = bool(at_least_one_excluded)
    else:
        cannot_jointly_satisfy_both = None
    return {
        "t_early_s": float(t_early_s),
        "t_late_s": float(t_late_s),
        "logged_u_envelope": (u_min, u_max),
        "early_required_side": side_early,
        "late_required_side": side_late,
        "early_monotone_bound": bound_early,
        "late_monotone_bound": bound_late,
        "opposite_required_sides": bool(opposite_sides),
        "strict_opposite_side_conflict": strict_conflict,
        "single_constant_action_cannot_satisfy_both": strict_conflict,
        "robust_opposite_side_conflict": robust_conflict,
        "indeterminate_u_band_with_delta_u": (
            (float(u_min - du), float(u_max + du)) if (opposite_sides and not robust_conflict) else None
        ),
        "same_proposal_within_tol": same_proposal,
        "proposals_collapse_to_same_executed_value": exact_same_executed,
        "at_least_one_proposal_excluded": at_least_one_excluded,
        "proposals_saturated": proposals_saturated,
        "cannot_jointly_satisfy_both": cannot_jointly_satisfy_both,
        "audit_verdict": (
            "excluded_cannot_jointly_satisfy"
            if cannot_jointly_satisfy_both is True
            else ("not_excluded_insufficient_evidence" if cannot_jointly_satisfy_both is False else "orders_only")
        ),
        # Deprecated compatibility alias of `same_proposal_within_tol`; display similarity does NOT
        # prove sample-time blindness or shared execution.
        "controller_blind_to_sample_time": same_proposal,
        "early_proposal_check": early_excl,
        "late_proposal_check": late_excl,
        "proves_individual_feasibility": False,
        "is_sufficient_pass_certificate": False,
    }


_DECIMAL_ROUNDING_MAP: dict[str, str] = {
    "half_up": ROUND_HALF_UP,
    "half_even": ROUND_HALF_EVEN,
    "floor": ROUND_FLOOR,
    "ceil": ROUND_CEILING,
    "trunc": ROUND_DOWN,
}


@dataclass(frozen=True)
class DiscreteWritePanelSpec:
    """Explicit offline shadow-wiring declaration for discrete/quantized panel writes (#397).

    Separates absolute grid origin, tick size, rounding mode, authorized range, per-write slew,
    optional deadband, write authority mask, and effective time — NEVER assuming `|du| < grid_step`
    is automatically a no-op (e.g. a 0.6 move on a 1.0-tick panel can cross a tick boundary) and
    NEVER substituting quantized setpoints for actual field readback.
    """

    u_low: float | Sequence[float]
    u_high: float | Sequence[float]
    grid_step: Optional[float | Sequence[Optional[float]]] = None
    grid_origin: float | Sequence[float] = 0.0
    rounding: Literal["half_up", "half_even", "floor", "ceil", "trunc"] = "half_up"
    slew_limit: Optional[float | Sequence[Optional[float]]] = None
    deadband: float | Sequence[float] = 0.0
    effective_time_s: float = 0.0
    writable_mask: Optional[Sequence[bool]] = None

    def __post_init__(self) -> None:
        if self.rounding not in _DECIMAL_ROUNDING_MAP:
            raise ValueError(
                f"rounding must be one of {sorted(_DECIMAL_ROUNDING_MAP)}, got {self.rounding!r}"
            )
        if not math.isfinite(float(self.effective_time_s)) or float(self.effective_time_s) < 0.0:
            raise ValueError(f"effective_time_s must be finite and >= 0, got {self.effective_time_s!r}")


def _broadcast_panel_seq(val: Any, n: int, name: str, *, allow_none: bool = False) -> list[Any]:
    if val is None:
        if allow_none:
            return [None] * n
        raise ValueError(f"{name} cannot be None")
    if isinstance(val, (int, float, bool, np.number, Decimal)):
        return [val] * n
    arr = list(val)
    if len(arr) == 1 and n > 1:
        return arr * n
    if len(arr) != n:
        raise ValueError(f"{name} length {len(arr)} != channel count {n}")
    return arr


def _quantize_scalar_decimal(
    u_prev: float,
    u_proposed: float,
    *,
    u_low: float,
    u_high: float,
    grid_step: Optional[float],
    grid_origin: float,
    rounding: str,
    slew_limit: Optional[float],
    deadband: float,
    writable: bool,
) -> dict[str, Any]:
    if not (math.isfinite(u_prev) and math.isfinite(u_proposed)):
        raise ValueError(f"u_prev ({u_prev!r}) and u_proposed ({u_proposed!r}) must be finite")
    if not (math.isfinite(u_low) and math.isfinite(u_high)) or u_low > u_high:
        raise ValueError(f"u_low ({u_low!r}) must be <= u_high ({u_high!r}) and finite")
    if deadband < 0.0 or not math.isfinite(deadband):
        raise ValueError(f"deadband must be finite and >= 0, got {deadband!r}")
    if slew_limit is not None and (not math.isfinite(slew_limit) or slew_limit < 0.0):
        raise ValueError(f"slew_limit must be finite and >= 0, got {slew_limit!r}")

    d_prev = Decimal(str(float(u_prev)))
    d_prop_raw = Decimal(str(float(u_proposed)))
    d_lo = Decimal(str(float(u_low)))
    d_hi = Decimal(str(float(u_high)))
    d_db = Decimal(str(float(deadband)))

    if not writable:
        return {
            "writable": False,
            "has_legal_grid_point": True,
            "u_continuous_proposed": float(d_prev),
            "u_written_legal": float(d_prev),
            "u_confirmed_command": float(d_prev),
            "continuous_wanted_move": False,
            "continuous_direction": "hold",
            "unchanged_after_quantization": True,
            "move_vanished_on_grid": False,
            "travel_continuous": 0.0,
            "travel_written": 0.0,
            "status": "held_not_writable",
        }

    # Authorized continuous interval: intersection of box [u_low, u_high] and slew [u_prev - slew, u_prev + slew]
    if slew_limit is not None:
        d_slew = Decimal(str(float(slew_limit)))
        d_auth_lo = max(d_lo, d_prev - d_slew)
        d_auth_hi = min(d_hi, d_prev + d_slew)
    else:
        d_auth_lo = d_lo
        d_auth_hi = d_hi

    if d_auth_lo > d_auth_hi:
        return {
            "writable": True,
            "has_legal_grid_point": False,
            "u_continuous_proposed": float(d_prop_raw),
            "u_written_legal": None,
            "u_confirmed_command": None,
            "continuous_wanted_move": bool(d_prop_raw != d_prev),
            "continuous_direction": ("increase" if d_prop_raw > d_prev else ("decrease" if d_prop_raw < d_prev else "hold")),
            "unchanged_after_quantization": None,
            "move_vanished_on_grid": False,
            "travel_continuous": float(abs(d_prop_raw - d_prev)),
            "travel_written": None,
            "status": "no_legal_continuous_interval",
        }

    d_cont = min(d_auth_hi, max(d_auth_lo, d_prop_raw))
    wanted_move = bool(d_cont != d_prev)
    cont_dir = "increase" if d_cont > d_prev else ("decrease" if d_cont < d_prev else "hold")
    travel_cont = float(abs(d_cont - d_prev))

    # Apply explicit deadband only when configured (> 0); never drop sub-tick moves blindly
    d_target = d_prev if (d_db > 0 and abs(d_cont - d_prev) <= d_db) else d_cont

    if grid_step is None or float(grid_step) <= 0.0:
        d_written = d_target
        unchanged = bool(d_written == d_prev)
        return {
            "writable": True,
            "has_legal_grid_point": True,
            "u_continuous_proposed": float(d_cont),
            "u_written_legal": float(d_written),
            "u_confirmed_command": float(d_written),
            "continuous_wanted_move": wanted_move,
            "continuous_direction": cont_dir,
            "unchanged_after_quantization": unchanged,
            "move_vanished_on_grid": bool(wanted_move and unchanged),
            "travel_continuous": travel_cont,
            "travel_written": float(abs(d_written - d_prev)),
            "status": ("deadband_held" if (wanted_move and unchanged) else "continuous_ok"),
        }

    if not math.isfinite(float(grid_step)) or not math.isfinite(float(grid_origin)):
        raise ValueError(f"grid_step ({grid_step!r}) and grid_origin ({grid_origin!r}) must be finite")
    d_step = Decimal(str(float(grid_step)))
    d_orig = Decimal(str(float(grid_origin)))
    k_min = int(((d_auth_lo - d_orig) / d_step).to_integral_value(rounding=ROUND_CEILING))
    k_max = int(((d_auth_hi - d_orig) / d_step).to_integral_value(rounding=ROUND_FLOOR))
    if k_min > k_max:
        return {
            "writable": True,
            "has_legal_grid_point": False,
            "u_continuous_proposed": float(d_cont),
            "u_written_legal": None,
            "u_confirmed_command": None,
            "continuous_wanted_move": wanted_move,
            "continuous_direction": cont_dir,
            "unchanged_after_quantization": None,
            "move_vanished_on_grid": False,
            "travel_continuous": travel_cont,
            "travel_written": None,
            "status": "no_legal_grid_point_within_authority",
        }

    d_ratio = (d_target - d_orig) / d_step
    k_raw = int(d_ratio.to_integral_value(rounding=_DECIMAL_ROUNDING_MAP[rounding]))
    # Clamp strictly inward to legal authorized grid interval; NEVER auto-nudge outward past proposal
    k_leg = min(k_max, max(k_min, k_raw))
    d_written = d_orig + Decimal(k_leg) * d_step
    unchanged = bool(d_written == d_prev)
    vanished = bool(wanted_move and unchanged)
    return {
        "writable": True,
        "has_legal_grid_point": True,
        "u_continuous_proposed": float(d_cont),
        "u_written_legal": float(d_written),
        "u_confirmed_command": float(d_written),
        "continuous_wanted_move": wanted_move,
        "continuous_direction": cont_dir,
        "unchanged_after_quantization": unchanged,
        "move_vanished_on_grid": vanished,
        "travel_continuous": travel_cont,
        "travel_written": float(abs(d_written - d_prev)),
        "status": (
            "quantized_to_previous_value"
            if vanished
            else ("held_no_change" if unchanged else "quantized_move_ok")
        ),
    }


def quantize_panel_command(
    *,
    u_prev: float | Sequence[float] | np.ndarray,
    u_proposed: float | Sequence[float] | np.ndarray,
    spec: DiscreteWritePanelSpec,
    u_actual_receipt: Optional[float | Sequence[Optional[float]] | np.ndarray] = None,
) -> dict[str, Any]:
    """Offline shadow panel write conversion with strict 4-column separation (#397).

    Returns separate columns for:
      1. `u_continuous_proposed` (authorized continuous recommendation before quantization)
      2. `u_written_legal` (legal quantized panel write; `None` if no legal grid point exists)
      3. `u_confirmed_command` (confirmed panel setpoint; `None` if command cannot be legally issued)
      4. `u_actual_receipt` (actual field readback; `None` / `"unknown"` when not yet received —
         NEVER populated by copying `u_written_legal`!)
    Works identically for single-actuator and multi-actuator command vectors.
    """
    prev_arr = np.asarray(u_prev, dtype=np.float64).reshape(-1)
    prop_arr = np.asarray(u_proposed, dtype=np.float64).reshape(-1)
    if prev_arr.size == 0 or prev_arr.size != prop_arr.size:
        raise ValueError(f"u_prev (len={prev_arr.size}) and u_proposed (len={prop_arr.size}) must be non-empty and match")
    n = int(prev_arr.size)

    lo_s = _broadcast_panel_seq(spec.u_low, n, "u_low")
    hi_s = _broadcast_panel_seq(spec.u_high, n, "u_high")
    step_s = _broadcast_panel_seq(spec.grid_step, n, "grid_step", allow_none=True)
    orig_s = _broadcast_panel_seq(spec.grid_origin, n, "grid_origin")
    slew_s = _broadcast_panel_seq(spec.slew_limit, n, "slew_limit", allow_none=True)
    db_s = _broadcast_panel_seq(spec.deadband, n, "deadband")
    wr_s = (
        [True] * n
        if spec.writable_mask is None
        else [bool(x) for x in _broadcast_panel_seq(spec.writable_mask, n, "writable_mask")]
    )
    if u_actual_receipt is None:
        rcpt_s: list[Optional[float]] = [None] * n
    else:
        raw_r = _broadcast_panel_seq(u_actual_receipt, n, "u_actual_receipt", allow_none=True)
        rcpt_s = [None if x is None else float(x) for x in raw_r]

    channels: list[dict[str, Any]] = []
    for j in range(n):
        ch = _quantize_scalar_decimal(
            float(prev_arr[j]),
            float(prop_arr[j]),
            u_low=float(lo_s[j]),
            u_high=float(hi_s[j]),
            grid_step=(None if step_s[j] is None else float(step_s[j])),
            grid_origin=float(orig_s[j]),
            rounding=str(spec.rounding),
            slew_limit=(None if slew_s[j] is None else float(slew_s[j])),
            deadband=float(db_s[j]),
            writable=bool(wr_s[j]),
        )
        ch["u_actual_receipt"] = rcpt_s[j]
        ch["receipt_known"] = rcpt_s[j] is not None
        channels.append(ch)

    all_legal = all(bool(c["has_legal_grid_point"]) for c in channels)
    u_cont_vec = [float(c["u_continuous_proposed"]) for c in channels]
    u_writ_vec = [c["u_written_legal"] for c in channels]
    u_conf_vec = [c["u_confirmed_command"] for c in channels] if all_legal else [None] * n
    unchanged_all = all(bool(c["unchanged_after_quantization"]) for c in channels) if all_legal else None
    any_wanted = any(bool(c["continuous_wanted_move"]) for c in channels)
    any_vanished = any(bool(c["move_vanished_on_grid"]) for c in channels)
    travel_cont_total = float(sum(float(c["travel_continuous"]) for c in channels))
    travel_writ_total = (
        float(sum(float(c["travel_written"]) for c in channels)) if all_legal else None
    )
    receipt_known_all = all(bool(c["receipt_known"]) for c in channels)
    return {
        "n_channels": n,
        "effective_time_s": float(spec.effective_time_s),
        "all_channels_have_legal_grid_point": all_legal,
        "can_issue_command": all_legal,
        "u_continuous_proposed": u_cont_vec,
        "u_written_legal": u_writ_vec,
        "u_confirmed_command": u_conf_vec,
        "u_actual_receipt": rcpt_s,
        "receipt_status": ("received" if receipt_known_all else "unknown"),
        "any_continuous_wanted_move": any_wanted,
        "any_move_vanished_on_grid": any_vanished,
        "all_channels_unchanged_after_quantization": unchanged_all,
        "travel_continuous_total": travel_cont_total,
        "travel_written_total": travel_writ_total,
        "channels": channels,
    }


def audit_discrete_write_panel_order(
    *,
    u_prev: float | Sequence[float] | np.ndarray,
    u_proposed: float | Sequence[float] | np.ndarray,
    spec: DiscreteWritePanelSpec,
    logged_u_window: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    logged_y_end_window: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    goal: float | Sequence[float] | np.ndarray,
    tol: float | Sequence[float] | np.ndarray,
    delta_y: float | Sequence[float] | np.ndarray = 0.0,
    u_actual_receipt: Optional[float | Sequence[Optional[float]] | np.ndarray] = None,
    direct_acting: Optional[bool | Sequence[bool]] = None,
) -> dict[str, Any]:
    """Offline shadow-mode discrete-panel order audit without touching live actuators (#397).

    Evaluates:
      1. Exact 4-column discrete write conversion (`quantize_panel_command`) — never auto-nudges
         outward by an extra tick and never fabricates actual field readback.
      2. Model-free identical-input-path check on the REAL written vector (`u_written_legal`):
         when the quantized vector matches the logged constant-hold path across ALL channels and
         any CV's measured neighborhood envelope (inflated by `±delta_y`) lies strictly outside
         `[goal - tol, goal + tol]`, the written command is excluded with ZERO plant-gain model
         (`written_path_excluded_by_logged_record=True`).
      3. When the written command differs from the logged hold (e.g., `grid_step=0.1` writes `99.8`
         instead of `100.0`), reports `written_path_status="effect_unknown_differs_from_logged_path"`
         and `is_sufficient_pass_certificate=False`.
    """
    q = quantize_panel_command(
        u_prev=u_prev,
        u_proposed=u_proposed,
        spec=spec,
        u_actual_receipt=u_actual_receipt,
    )
    n_mv = int(q["n_channels"])

    u_log = np.asarray(logged_u_window, dtype=np.float64)
    if u_log.ndim == 1:
        u_log = u_log[:, None] if n_mv == 1 else u_log[None, :]
    if u_log.ndim != 2 or u_log.shape[0] == 0 or u_log.shape[1] != n_mv:
        raise ValueError(
            f"logged_u_window must have shape (T_log, {n_mv}), got {tuple(u_log.shape)}"
        )

    goal_arr = np.asarray(goal, dtype=np.float64).reshape(-1)
    n_cv = int(goal_arr.size)
    tol_arr = np.asarray(_broadcast_panel_seq(tol, n_cv, "tol"), dtype=np.float64)
    dy_arr = np.asarray(_broadcast_panel_seq(delta_y, n_cv, "delta_y"), dtype=np.float64)
    y_log = np.asarray(logged_y_end_window, dtype=np.float64)
    if y_log.ndim == 1:
        y_log = y_log[:, None] if n_cv == 1 else y_log[None, :]
    if y_log.ndim != 2 or y_log.shape[0] == 0 or y_log.shape[1] != n_cv:
        raise ValueError(
            f"logged_y_end_window must have shape (T_y, {n_cv}), got {tuple(y_log.shape)}"
        )

    u_log_min = np.min(u_log, axis=0)
    u_log_max = np.max(u_log, axis=0)
    logged_constant = bool(np.all((u_log_max - u_log_min) <= 1e-12))

    identical_logged_path = False
    if bool(q["all_channels_have_legal_grid_point"]) and logged_constant:
        u_w_arr = np.asarray([float(v) for v in q["u_written_legal"]], dtype=np.float64)
        identical_logged_path = bool(
            np.all(u_w_arr >= u_log_min - 1e-12) and np.all(u_w_arr <= u_log_max + 1e-12)
        )

    cv_envelopes: list[dict[str, Any]] = []
    any_cv_out_of_band = False
    for i in range(n_cv):
        y_lo = float(np.min(y_log[:, i])) - max(0.0, float(dy_arr[i]))
        y_hi = float(np.max(y_log[:, i])) + max(0.0, float(dy_arr[i]))
        g_lo = float(goal_arr[i]) - max(0.0, float(tol_arr[i]))
        g_hi = float(goal_arr[i]) + max(0.0, float(tol_arr[i]))
        too_high = bool(y_lo > g_hi + 1e-12)
        too_low = bool(y_hi < g_lo - 1e-12)
        oob = bool(too_high or too_low)
        if oob:
            any_cv_out_of_band = True
        margin = (y_lo - g_hi) if too_high else ((g_lo - y_hi) if too_low else 0.0)
        cv_envelopes.append(
            {
                "cv_index": i,
                "goal": float(goal_arr[i]),
                "tol": float(tol_arr[i]),
                "target_band": (g_lo, g_hi),
                "logged_y_envelope": (y_lo, y_hi),
                "out_of_band": oob,
                "direction": ("too_high" if too_high else ("too_low" if too_low else "intersects_band")),
                "exclusion_margin": float(max(0.0, margin)),
            }
        )

    written_excluded = bool(identical_logged_path and any_cv_out_of_band)
    if not bool(q["all_channels_have_legal_grid_point"]):
        written_status = "cannot_issue_no_legal_grid_point"
    elif written_excluded:
        written_status = "excluded_identical_logged_path_out_of_band"
    elif identical_logged_path:
        written_status = "identical_logged_path_not_excluded"
    else:
        written_status = "effect_unknown_differs_from_logged_path"

    # Optional componentwise monotone preview on continuous proposal (for 1-to-1 single-writable channel)
    continuous_monotone_preview: Optional[dict[str, Any]] = None
    writable_indices = [j for j, c in enumerate(q["channels"]) if bool(c["writable"])]
    if direct_acting is not None and n_cv == 1 and len(writable_indices) == 1:
        j_act = writable_indices[0]
        # Only comparable if all non-writable channels match the logged constant hold
        other_match = all(
            abs(float(q["u_continuous_proposed"][k]) - float(u_log_min[k])) <= 1e-12
            and abs(float(u_log_max[k]) - float(u_log_min[k])) <= 1e-12
            for k in range(n_mv)
            if k != j_act
        )
        if other_match:
            da_flag = bool(direct_acting if isinstance(direct_acting, bool) else list(direct_acting)[0])
            continuous_monotone_preview = check_monotone_counterfactual_exclusion(
                logged_u_window=u_log[:, j_act],
                logged_y_end_window=y_log[:, 0],
                proposed_u=float(q["u_continuous_proposed"][j_act]),
                goal=float(goal_arr[0]),
                tol=float(tol_arr[0]),
                delta_u=0.0,
                delta_y=float(dy_arr[0]),
                direct_acting=da_flag,
            )

    return {
        "panel_quantization": q,
        "u_continuous_proposed": q["u_continuous_proposed"],
        "u_written_legal": q["u_written_legal"],
        "u_confirmed_command": q["u_confirmed_command"],
        "u_actual_receipt": q["u_actual_receipt"],
        "receipt_status": q["receipt_status"],
        "logged_u_is_constant": logged_constant,
        "identical_logged_path": identical_logged_path,
        "cv_envelopes": cv_envelopes,
        "written_path_excluded_by_logged_record": written_excluded,
        "written_path_status": written_status,
        "continuous_monotone_preview": continuous_monotone_preview,
        "is_sufficient_pass_certificate": False,
    }


def check_monotone_counterfactual_exclusion(
    *,
    logged_u_window: Sequence[float] | np.ndarray,
    logged_y_end_window: Sequence[float] | np.ndarray,
    proposed_u: float,
    goal: float,
    tol: float,
    delta_u: float = 1.0,
    delta_y: float = 1.0,
    delivery_horizon_s: float = 150.0,
    sustained_compliance_window_s: float = 0.0,
    max_commands_allowed: int = 1,
    direct_acting: bool = True,
) -> dict[str, Any]:
    """Model-free monotone counterfactual exclusion on real logged open-loop step history (#381).

    Under monotone input->output response (same initial state, prior history, and disturbances):
      - Direct-acting (`direct_acting=True`): if `proposed_u + delta_u <= min(logged_u_window)`
        and `max(logged_y_end_window) + delta_y < goal - tol`, the proposed command is too low to
        reach `[goal - tol, goal + tol]` at `delivery_horizon_s` (`excluded_too_low=True`).
        Symmetrically, if `proposed_u - delta_u >= max(logged_u_window)` and
        `min(logged_y_end_window) - delta_y > goal + tol`, it is too high (`excluded_too_high=True`).
      - Reverse-acting (`direct_acting=False`) flips input inequality signs cleanly.
    Survival (`excluded=False`) is NEVER a pass certificate (`is_sufficient_pass_certificate=False`).
    """
    u_arr = np.asarray(logged_u_window, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(logged_y_end_window, dtype=np.float64).reshape(-1)
    if u_arr.size == 0 or y_arr.size == 0:
        raise ValueError("logged_u_window and logged_y_end_window must be non-empty")
    u_min, u_max = float(np.min(u_arr)), float(np.max(u_arr))
    y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
    du = max(0.0, float(delta_u))
    dy = max(0.0, float(delta_y))
    g = float(goal)
    t = max(0.0, float(tol))
    u_new = float(proposed_u)

    if direct_acting:
        u_strictly_below = (u_new + du) <= u_min + 1e-12
        u_strictly_above = (u_new - du) >= u_max - 1e-12
        ex_low = bool(u_strictly_below and (y_max + dy < g - t - 1e-9))
        ex_high = bool(u_strictly_above and (y_min - dy > g + t + 1e-9))
        bound_val = (y_max + dy) if u_strictly_below else ((y_min - dy) if u_strictly_above else None)
        bound_kind = "upper" if u_strictly_below else ("lower" if u_strictly_above else "uncomparable")
    else:
        u_strictly_below = (u_new + du) <= u_min + 1e-12
        u_strictly_above = (u_new - du) >= u_max - 1e-12
        ex_high = bool(u_strictly_below and (y_min - dy > g + t + 1e-9))
        ex_low = bool(u_strictly_above and (y_max + dy < g - t - 1e-9))
        bound_val = (y_min - dy) if u_strictly_below else ((y_max + dy) if u_strictly_above else None)
        bound_kind = "lower" if u_strictly_below else ("upper" if u_strictly_above else "uncomparable")

    err_lb = (
        max(0.0, (g - t) - (y_max + dy)) if ex_low
        else (max(0.0, (y_min - dy) - (g + t)) if ex_high else 0.0)
    )
    const_hold_excl = bool(ex_low or ex_high)
    max_cmds = max(1, int(max_commands_allowed))
    warns: list[str] = []
    if max_cmds > 1:
        warns.append(
            f"max_commands_allowed={max_cmds} > 1: `constant_hold_excluded` ONLY excludes holding "
            "proposed_u constant until delivery_horizon_s; it does NOT prove later corrective commands "
            "cannot recover the order without specifying future write times, budget, travel, bounds, and dead time."
        )
    if float(sustained_compliance_window_s) > 0.0:
        warns.append(
            f"sustained_compliance_window_s={float(sustained_compliance_window_s):g}s > 0: "
            "terminal-point monotone check does not verify sustained compliance over the full hold window."
        )
    return {
        "excluded": const_hold_excl,
        "constant_hold_excluded": const_hold_excl,
        "exclusion_scope": "constant_hold_only",
        "recoverable_by_later_commands": (
            "not_applicable_single_command"
            if max_cmds == 1
            else "indeterminate_requires_future_schedule_and_authority"
        ),
        "excluded_too_low": ex_low,
        "excluded_too_high": ex_high,
        "is_sufficient_pass_certificate": False,
        "bound_kind": bound_kind,
        "monotone_cv_bound": bound_val,
        "band_miss_lower_bound": float(err_lb),
        "logged_u_envelope": (u_min, u_max),
        "logged_y_end_envelope": (y_min, y_max),
        "delivery_horizon_s": float(delivery_horizon_s),
        "sustained_compliance_window_s": float(sustained_compliance_window_s),
        "max_commands_allowed": max_cmds,
        "warnings": tuple(warns),
    }


def preview_missing_target_history_sensitivity(
    *,
    proposals_by_proxy: Mapping[str, float],
    current_u: float,
    logged_u_window: Optional[Sequence[float] | np.ndarray] = None,
    logged_y_end_window: Optional[Sequence[float] | np.ndarray] = None,
    goal: Optional[float] = None,
    tol: Optional[float] = None,
    delta_u: float = 1.0,
    delta_y: float = 1.0,
) -> dict[str, Any]:
    """Audit sensitivity to missing historical setpoints without fabricating a fake past order (#381)."""
    if not proposals_by_proxy:
        raise ValueError("proposals_by_proxy must be non-empty")
    u0 = float(current_u)
    per_proxy: dict[str, dict[str, Any]] = {}
    signs: set[int] = set()
    for name, val in proposals_by_proxy.items():
        v = float(val)
        du = v - u0
        sgn = 1 if du > 1e-9 else (-1 if du < -1e-9 else 0)
        if sgn != 0:
            signs.add(sgn)
        entry: dict[str, Any] = {"proposed_u": v, "delta_u": du, "direction": sgn}
        if logged_u_window is not None and logged_y_end_window is not None and goal is not None and tol is not None:
            entry["monotone_check"] = check_monotone_counterfactual_exclusion(
                logged_u_window=logged_u_window,
                logged_y_end_window=logged_y_end_window,
                proposed_u=v,
                goal=goal,
                tol=tol,
                delta_u=delta_u,
                delta_y=delta_y,
            )
        per_proxy[str(name)] = entry
    vals = [float(v) for v in proposals_by_proxy.values()]
    return {
        "historical_target_status": "missing_unrecorded",
        "sign_sensitive_to_missing_target_proxy": bool(len(signs) > 1),
        "proposal_spread": float(max(vals) - min(vals)),
        "per_proxy": per_proxy,
        "is_sufficient_pass_certificate": False,
    }


def preview_scale_and_unit_sensitivity(
    *,
    policy_first_move_fn: Callable[[float, float, float], float],
    step_delta: float,
    scale: float,
    tol: float,
    range_lo: float,
    range_hi: float,
    tracking: bool = True,
    zone: bool = False,
    actuator_resolution: float = 0.05,
    unit_check_mult: Optional[float] = 0.01,
) -> dict[str, Any]:
    """Pre-commissioning preview of `scale` vs `tol` vs instrument span and unit invariance (#383).

    Callback contract (IMPORTANT — do not double-scale):
      - `policy_first_move_fn(delta_sp, scale_val, mult)` ALWAYS receives `delta_sp` and `scale_val`
        in ORIGINAL engineering units, together with the unit-rescaling factor `mult` (`1.0` for the
        original unit sheet, `unit_check_mult` e.g. `0.01` for the rescaled unit sheet).
      - Inside the callback, multiply ALL physical quantities (values, previous, target, last_target,
        `delta_sp`, `scale_val`, tol, lower, upper, command, last_command, u_low, u_high, slew) by
        `mult` once, invoke the policy, and divide the returned actuator increment by `mult` to
        convert back to ORIGINAL engineering units!
      - NEVER modifies user settings silently; surfaces `step_in_scales`, `up/idle/down` moves
        (absolute and relative to `idle`), side-by-side original vs rescaled input sheets
        (`unit_example_orders`), and unit-rescaling consistency.
    """
    sc = float(scale)
    t_val = float(tol)
    span = float(range_hi) - float(range_lo)
    d_sp = float(step_delta)
    if sc <= 0.0:
        raise ValueError(f"scale must be > 0, got {sc}")
    if span <= 0.0:
        raise ValueError(f"range_hi must exceed range_lo, got [{range_lo}, {range_hi}]")

    step_in_scales = abs(d_sp) / sc
    scale_to_span = sc / span
    up_mv = float(policy_first_move_fn(+d_sp, sc, 1.0))
    idle_mv = float(policy_first_move_fn(0.0, sc, 1.0))
    down_mv = float(policy_first_move_fn(-d_sp, sc, 1.0))

    unit_max_diff: Optional[float] = None
    if unit_check_mult is not None and float(unit_check_mult) > 0.0:
        m = float(unit_check_mult)
        up_m = float(policy_first_move_fn(+d_sp, sc, m))
        idle_m = float(policy_first_move_fn(0.0, sc, m))
        down_m = float(policy_first_move_fn(-d_sp, sc, m))
        unit_max_diff = float(max(abs(up_mv - up_m), abs(idle_mv - idle_m), abs(down_mv - down_m)))

    warning = ""
    if tracking and step_in_scales < 0.25:
        warning = (
            f"step_delta ({d_sp:g}) is only {step_in_scales:.4g}x scale ({sc:g}); "
            "verify that `scale` is the tracking/error band rather than full instrument span."
        )

    unit_example_orders: dict[str, dict[str, float | bool | str]] = {
        "original_units": {
            "mult": 1.0,
            "step_delta": d_sp,
            "scale": sc,
            "tol": t_val,
            "range_lo": float(range_lo),
            "range_hi": float(range_hi),
            "tracking": bool(tracking),
            "zone": bool(zone),
        }
    }
    if unit_check_mult is not None and float(unit_check_mult) > 0.0:
        m = float(unit_check_mult)
        unit_example_orders["rescaled_units"] = {
            "mult": m,
            "step_delta": d_sp * m,
            "scale": sc * m,
            "tol": t_val * m,
            "range_lo": float(range_lo) * m,
            "range_hi": float(range_hi) * m,
            "tracking": bool(tracking),
            "zone": bool(zone),
        }

    role_label = "tracking_and_zone" if (tracking and zone) else ("tracking" if tracking else ("zone_only" if zone else "idle"))
    return {
        "role": role_label,
        "scale": sc,
        "tol": t_val,
        "instrument_span": span,
        "step_delta": d_sp,
        "step_in_scales": float(step_in_scales),
        "scale_to_span_ratio": float(scale_to_span),
        "warning": warning,
        "up_move": up_mv,
        "idle_move": idle_mv,
        "down_move": down_mv,
        "up_relative_to_idle": float(up_mv - idle_mv),
        "down_relative_to_idle": float(down_mv - idle_mv),
        "actuator_resolution": float(actuator_resolution),
        "up_exceeds_resolution": bool(abs(up_mv) > float(actuator_resolution)),
        "down_exceeds_resolution": bool(abs(down_mv) > float(actuator_resolution)),
        "unit_rescale_max_diff": unit_max_diff,
        "unit_example_orders": unit_example_orders,
        "config_mutated": False,
        "is_sufficient_pass_certificate": False,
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
    """Audit shadow-mode proposals against real logged OP without fabricating a fake closed loop (#379)."""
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
    supervisory_sp_policy: Optional[Callable[[float, float, float, float, int], float]] = None,
    supervisory_sp_policy_ctx: Optional[Callable[[SupervisoryTickContext], float]] = None,
    kp: float = 0.05,
    ki: float = 0.01,
    plant_gain: float = 1.6,
    tau: float = 4.0,
    dead_time: int = 7,
    valve_lag: float = 0.35,
    slew_op: float = 2.0,
    slew_sp: float = 4.0,
    supervisory_dt: int = 3,
    sp_inner_lo: float = 0.0,
    sp_inner_hi: float = 200.0,
    sp_inner_max_offset: Optional[float] = None,
    include_sp_lead_baseline: bool = False,
    sp_lead_gain: float = 1.0,
    tol_band: float = 2.0,
    steps: int = 240,
    noise_std: float = 0.18,
    seed: int = 379,
    traces_out: Optional[dict[str, dict[str, dict[str, list[float]]]]] = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Independent closed-loop FOPDT dead-time flow-loop comparison (#379, #384).

    Compares under identical plant dynamics, noise, and slew/authority limits:
      1. `original_pi`: existing velocity-form regulatory PI (`kp`, `ki`);
      2. `direct_op`: external controller writing OP directly every 1s (same `slew_op`);
      3. `supervisory_sp`: external controller writing supervisory SP every `supervisory_dt` steps
         while retaining the existing inner velocity PI loop;
      4. `sp_lead_feedforward` (optional when `include_sp_lead_baseline=True`): simple same-authority
         proportional SP lead `sp_target = sp_ext + sp_lead_gain * (sp_ext - pv)` over existing PI.

    Callback timestamp semantics (#384):
      - Prefer `supervisory_sp_policy_ctx(ctx: SupervisoryTickContext)` which explicitly distinguishes
        `ctx.previous_measurement_1s` (`y[t - 1]`) from `ctx.previous_decision_measurement` (`y[t - dt]`).
      - Legacy 5-arg `supervisory_sp_policy(pv, pv_prev_1s, sp, sp_inner, k)` is preserved without
        silent semantic change: its 2nd argument remains `y[t - 1]` so existing callers must retain
        their own previous decision measurement when wiring AIO `previous` at `dt = supervisory_dt`.
      - When `traces_out` is supplied as a mutable dict, populates `traces_out[scenario][mode]`
        with per-second lists (`time_s`, `external_sp`, `inner_sp`, `u_cmd`, `valve_pos`, `pv`,
        `pv_clean`) so external orders, accepted inner SPs, valve positions, and measurements can be
        audited side-by-side.
    """
    if supervisory_sp_policy is None and supervisory_sp_policy_ctx is None:
        raise ValueError("Provide either supervisory_sp_policy_ctx or supervisory_sp_policy")
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(noise_std), size=steps)
    sup_dt = max(1, int(supervisory_dt))
    modes = ["original_pi", "direct_op", "supervisory_sp"]
    if include_sp_lead_baseline:
        modes.append("sp_lead_feedforward")

    def _clamp_inner_sp_slew_safe(sp_current: float, dsp: float, sp_ext_k: float) -> float:
        lo_eff = float(sp_inner_lo)
        hi_eff = float(sp_inner_hi)
        if sp_inner_max_offset is not None:
            off = max(0.0, float(sp_inner_max_offset))
            lo_eff = max(lo_eff, sp_ext_k - off)
            hi_eff = min(hi_eff, sp_ext_k + off)
        # Never teleport across slew_sp when an external SP step places sp_current outside
        # [lo_eff, hi_eff], and never allow moving further outside [lo_eff, hi_eff].
        lo_allowed = min(lo_eff, sp_current)
        hi_allowed = max(hi_eff, sp_current)
        cand = sp_current + float(np.clip(dsp, -slew_sp, slew_sp))
        return float(np.clip(cand, lo_allowed, hi_allowed))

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
        pv_prev_1s = pv_eq
        prev_dec_pv = pv_eq
        prev_dec_t = 0.0
        prev_dec_sp = 70.0
        prev_dec_inner = 70.0
        sp_inner = 70.0
        e_prev_inner = 0.0

        errs: list[float] = []
        cmd_moves: list[float] = []
        val_moves: list[float] = []
        inner_sp_trace: list[float] = []
        inner_sp_moves: list[float] = []
        u_cmd_trace: list[float] = []
        valve_trace: list[float] = []
        pv_meas_trace: list[float] = []
        pv_clean_trace: list[float] = []

        for k in range(steps):
            pv_meas = pv_clean + noise[k]
            sp_k = float(sp_ext[k])
            sp_inner_prev_tick = sp_inner

            if mode == "original_pi":
                sp_inner = sp_k
                e_k = sp_k - pv_meas
                du = kp * (e_k - e_prev_inner) + ki * e_k
                du = float(np.clip(du, -slew_op, slew_op))
                u_next = float(np.clip(u_cmd + du, 0.0, 100.0))
                e_prev_inner = e_k
            elif mode == "direct_op":
                sp_inner = sp_k
                du = float(direct_op_policy(pv_meas, pv_prev_1s, sp_k, u_cmd, k))
                du = float(np.clip(du, -slew_op, slew_op))
                u_next = float(np.clip(u_cmd + du, 0.0, 100.0))
            elif mode in ("supervisory_sp", "sp_lead_feedforward"):
                if k % sup_dt == 0:
                    lo_eff = float(sp_inner_lo)
                    hi_eff = float(sp_inner_hi)
                    if sp_inner_max_offset is not None:
                        off = max(0.0, float(sp_inner_max_offset))
                        lo_eff = max(lo_eff, sp_k - off)
                        hi_eff = min(hi_eff, sp_k + off)
                    if mode == "sp_lead_feedforward":
                        target_inner = sp_k + float(sp_lead_gain) * (sp_k - pv_meas)
                        dsp = target_inner - sp_inner
                    elif supervisory_sp_policy_ctx is not None:
                        ctx = SupervisoryTickContext(
                            step=int(k),
                            time_s=float(k),
                            supervisory_dt_s=float(sup_dt),
                            pv=float(pv_meas),
                            previous_measurement_1s=float(pv_prev_1s),
                            previous_measurement_1s_time_s=float(max(0, k - 1)),
                            previous_decision_measurement=float(prev_dec_pv),
                            previous_decision_time_s=float(prev_dec_t),
                            external_sp=float(sp_k),
                            previous_decision_external_sp=float(prev_dec_sp),
                            inner_sp_current=float(sp_inner),
                            previous_decision_inner_sp=float(prev_dec_inner),
                            inner_sp_lo=lo_eff,
                            inner_sp_hi=hi_eff,
                            inner_sp_physical_lo=float(sp_inner_lo),
                            inner_sp_physical_hi=float(sp_inner_hi),
                            slew_sp=float(slew_sp),
                        )
                        dsp = float(supervisory_sp_policy_ctx(ctx))
                    else:
                        assert supervisory_sp_policy is not None
                        dsp = float(supervisory_sp_policy(pv_meas, pv_prev_1s, sp_k, sp_inner, k))
                    sp_next = _clamp_inner_sp_slew_safe(sp_inner, dsp, sp_k)
                    prev_dec_pv = float(pv_meas)
                    prev_dec_t = float(k)
                    prev_dec_sp = float(sp_k)
                    prev_dec_inner = float(sp_inner)
                    sp_inner = sp_next
                e_k = sp_inner - pv_meas
                du = kp * (e_k - e_prev_inner) + ki * e_k
                du = float(np.clip(du, -slew_op, slew_op))
                u_next = float(np.clip(u_cmd + du, 0.0, 100.0))
                e_prev_inner = e_k
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            inner_sp_trace.append(sp_inner)
            inner_sp_moves.append(abs(sp_inner - sp_inner_prev_tick))
            xv_next = xv + (1.0 - float(valve_lag)) * (u_next - xv)
            cmd_moves.append(abs(u_next - u_cmd))
            val_moves.append(abs(xv_next - xv))
            u_cmd = u_next
            xv = xv_next
            u_cmd_trace.append(float(u_cmd))
            valve_trace.append(float(xv))
            pv_meas_trace.append(float(pv_meas))
            pv_clean_trace.append(float(pv_clean))
            xv_hist.append(xv)
            u_delayed = xv_hist.pop(0)
            y_ss = pv_eq + plant_gain * (u_delayed - op_eq) + load[k]
            pv_clean = pv_clean + alpha_p * (y_ss - pv_clean)
            errs.append(sp_k - pv_clean)
            pv_prev_1s = pv_meas

        if traces_out is not None:
            traces_out.setdefault(scenario, {})[mode] = {
                "time_s": [float(i) for i in range(steps)],
                "external_sp": [float(x) for x in sp_ext.tolist()],
                "inner_sp": inner_sp_trace,
                "u_cmd": u_cmd_trace,
                "valve_pos": valve_trace,
                "pv": pv_meas_trace,
                "pv_clean": pv_clean_trace,
            }

        e_post = np.asarray(errs[event_k:], dtype=np.float64)
        settle = len(e_post)
        for j in range(len(e_post)):
            if bool(np.all(np.abs(e_post[j:]) <= float(tol_band))):
                settle = j
                break
        if scenario == "sp_change":
            overshoot = float(max(0.0, np.max(-e_post)))
        else:
            overshoot = float(max(0.0, np.max(np.abs(e_post))))

        cm = np.asarray(cmd_moves[event_k:], dtype=np.float64)
        vm = np.asarray(val_moves[event_k:], dtype=np.float64)
        isp_post = np.asarray(inner_sp_trace[event_k:], dtype=np.float64)
        sp_post = sp_ext[event_k:]
        isp_off = isp_post - sp_post
        isp_mv = np.asarray(inner_sp_moves[event_k:], dtype=np.float64)
        return {
            "iae": float(np.sum(np.abs(e_post))),
            "rmse": float(np.sqrt(np.mean(e_post ** 2))),
            "overshoot": overshoot,
            "settle_and_hold_step": float(settle),
            "move_count": float(np.sum(cm > 0.05)),
            "cmd_travel": float(np.sum(cm)),
            "realized_valve_travel": float(np.sum(vm)),
            "inner_sp_peak": float(np.max(isp_post)),
            "inner_sp_min_offset": float(np.min(isp_off)),
            "inner_sp_max_offset": float(np.max(isp_off)),
            "inner_sp_travel": float(np.sum(isp_mv)),
            "inner_sp_max_slew_step": float(np.max(isp_mv)),
            "inner_sp_over_tol_steps": float(np.sum(np.abs(isp_off) > float(tol_band))),
            "inner_sp_final_offset": float(isp_off[-1]),
        }

    out: dict[str, dict[str, dict[str, float]]] = {}
    for scen in ("sp_change", "load_disturbance"):
        out[scen] = {mode: _run_scenario(scen, mode) for mode in modes}
    return out


__all__ = [
    "DiscreteWritePanelSpec",
    "HandbackContract",
    "SupervisoryTickContext",
    "TimedDeliveryOrder",
    "audit_discrete_write_panel_order",
    "audit_shadow_handoff_windows",
    "check_monotone_counterfactual_exclusion",
    "check_pi_handback_necessary_envelope",
    "check_timed_delivery_opposite_side_conflict",
    "check_velocity_pi_clipped_multistep_envelope",
    "compare_flow_loop_three_way",
    "preview_missing_target_history_sensitivity",
    "preview_scale_and_unit_sensitivity",
    "quantize_panel_command",
    "validate_timed_delivery_contract",
]
