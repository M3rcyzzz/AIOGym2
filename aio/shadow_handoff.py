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
    """Explicit offline shadow-wiring declaration for discrete/quantized panel writes (#397, #400).

    Supports both:
      1. Native-code panel declaration (`native_code_low`, `native_code_high`, `eng_low`,
         `eng_high`, optional `slew_codes`): computes legal code endpoints and
         `unchanged_after_quantization` strictly in exact native integers while converting
         engineering values via exact rational scaling (`Fraction`).
      2. Engineering-unit grid declaration (`u_low`, `u_high`, `grid_step`, `grid_origin`,
         `slew_limit`): computes grid bounds in exact rational arithmetic with strict IEEE-754
         float64 ULP-only guards so repeating-decimal tick sizes (e.g. `100/255`) neither drop
         authorized integer ticks nor misreport holds as moved, while keeping genuine sub-tick
         hard limits strictly inward.

    NEVER assumes `|du| < grid_step` is automatically a no-op and NEVER substitutes quantized
    setpoints for actual field readback.
    """

    u_low: Optional[float | Decimal | Fraction | Sequence[Optional[float | Decimal | Fraction]]] = None
    u_high: Optional[float | Decimal | Fraction | Sequence[Optional[float | Decimal | Fraction]]] = None
    grid_step: Optional[float | Decimal | Fraction | Sequence[Optional[float | Decimal | Fraction]]] = None
    grid_origin: float | Decimal | Fraction | Sequence[float | Decimal | Fraction] = 0
    rounding: Literal["half_up", "half_even", "floor", "ceil", "trunc"] = "half_up"
    slew_limit: Optional[float | Decimal | Fraction | Sequence[Optional[float | Decimal | Fraction]]] = None
    deadband: float | Decimal | Fraction | Sequence[float | Decimal | Fraction] = 0
    effective_time_s: float = 0.0
    writable_mask: Optional[Sequence[bool]] = None
    native_code_low: Optional[int | Sequence[Optional[int]]] = None
    native_code_high: Optional[int | Sequence[Optional[int]]] = None
    eng_low: Optional[float | Decimal | Fraction | Sequence[Optional[float | Decimal | Fraction]]] = None
    eng_high: Optional[float | Decimal | Fraction | Sequence[Optional[float | Decimal | Fraction]]] = None
    slew_codes: Optional[int | Sequence[Optional[int]]] = None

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
    if isinstance(val, (int, float, bool, np.number, Decimal, Fraction)):
        return [val] * n
    arr = list(val)
    if len(arr) == 1 and n > 1:
        return arr * n
    if len(arr) != n:
        raise ValueError(f"{name} length {len(arr)} != channel count {n}")
    return arr


def _extract_panel_values(val: Any, name: str) -> list[Any]:
    if isinstance(val, bool):
        raise ValueError(f"{name} cannot be bool")
    if isinstance(val, (int, float, np.number, Decimal, Fraction)):
        return [val]
    if isinstance(val, np.ndarray):
        out = val.reshape(-1).tolist()
    else:
        out = list(val)
    if len(out) == 0:
        raise ValueError(f"{name} must be non-empty")
    for item in out:
        if isinstance(item, bool):
            raise ValueError(f"{name} cannot contain bool")
    return out


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _extract_optional_int_seq(val: Any, n: int, name: str) -> list[Optional[int]]:
    if val is None:
        return [None] * n
    if _is_exact_int(val):
        if n != 1:
            raise ValueError(f"{name} scalar provided for {n} channels; pass a sequence of length {n}")
        return [int(val)]
    if isinstance(val, (bool, float, np.floating, Decimal, Fraction)):
        raise ValueError(f"{name} must contain exact integers or None, got {val!r}")
    if isinstance(val, np.ndarray):
        raw = val.reshape(-1).tolist()
    else:
        raw = list(val)
    if len(raw) != n:
        raise ValueError(f"{name} length {len(raw)} != channel count {n}")
    out: list[Optional[int]] = []
    for item in raw:
        if item is None:
            out.append(None)
        elif _is_exact_int(item):
            out.append(int(item))
        else:
            raise ValueError(f"{name} must contain exact integers or None, got {item!r}")
    return out


def _to_exact_fraction(val: Any, name: str) -> tuple[Fraction, bool]:
    """Convert scalar to `(exact_fraction, came_from_float)`.

    Preserves exactness of `int`, `Decimal`, and `Fraction` (`came_from_float=False`) while
    converting binary `float` via its shortest exact decimal representation (`str(float(val))`)
    and flagging `came_from_float=True` so IEEE-754 float64 ULP guards apply only where needed.
    """
    if isinstance(val, bool):
        raise ValueError(f"{name} cannot be bool, got {val!r}")
    if isinstance(val, Fraction):
        return val, False
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val)), False
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{name} must be finite, got {val!r}")
        return Fraction(val), False
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be finite, got {val!r}")
        return Fraction(str(fv)), True
    raise ValueError(f"{name} must be a finite numeric scalar, got {val!r}")


def _round_fraction(r: Fraction, rounding: str) -> int:
    if rounding == "floor":
        return math.floor(r)
    if rounding == "ceil":
        return math.ceil(r)
    if rounding == "trunc":
        return math.trunc(r)
    if rounding == "half_even":
        return round(r)
    if rounding == "half_up":
        if r >= 0:
            return math.floor(r + Fraction(1, 2))
        return -math.floor((-r) + Fraction(1, 2))
    raise ValueError(f"unsupported rounding mode: {rounding!r}")


_MAX_FLOAT_ULP_TICKS_CAP = Fraction(1, 10_000_000)


def _float_ulp_ticks_frac(
    val_f: Fraction,
    *,
    orig_f: Fraction,
    step_f: Fraction,
    extra_mags: Sequence[Fraction] = (),
    ulp_mult: float = 4.0,
) -> Fraction:
    """Strict IEEE-754 float64 representation-noise bound in grid ticks (~1e-14..1e-12 for 8-12b).

    Guards ONLY O(1) float64 ULP rounding noise (e.g. `36 * 100/255 + 100/255` falling 8e-17
    below tick 37) and NEVER widens genuine sub-tick engineering limits (even `1e-9` ticks
    below an integer stays strictly inward).
    """
    step_abs = abs(float(step_f))
    if step_abs <= 0.0:
        return Fraction(0)
    k_mag = abs(float(val_f - orig_f)) / step_abs
    val_mag = max(
        abs(float(val_f)),
        abs(float(orig_f)),
        *(abs(float(m)) for m in extra_mags),
        step_abs,
    )
    err_eng = ulp_mult * (math.ulp(val_mag) + max(1.0, k_mag) * math.ulp(step_abs))
    eps_ticks = Fraction(str(err_eng / step_abs))
    return min(eps_ticks, _MAX_FLOAT_ULP_TICKS_CAP)


def _snap_float_ulp_grid(r: Fraction, eps: Fraction, *, snap_half: bool = True) -> Fraction:
    """Snap a float-derived grid coordinate to exact `n` or `n + 1/2` ONLY within float64 ULP."""
    if eps <= 0:
        return r
    k_near = round(r)
    if abs(r - k_near) <= eps:
        return Fraction(k_near)
    if snap_half:
        h_near = Fraction(math.floor(r) * 2 + 1, 2)
        if abs(r - h_near) <= eps:
            return h_near
    return r


def _quantize_scalar_decimal(
    u_prev: Optional[Any],
    u_proposed: Any,
    *,
    u_low: Optional[Any],
    u_high: Optional[Any],
    grid_step: Optional[Any],
    grid_origin: Any,
    rounding: str,
    slew_limit: Optional[Any],
    deadband: Any,
    writable: bool,
    native_code_low: Optional[int] = None,
    native_code_high: Optional[int] = None,
    eng_low: Optional[Any] = None,
    eng_high: Optional[Any] = None,
    slew_codes: Optional[int] = None,
    prev_native_code: Optional[int] = None,
) -> dict[str, Any]:
    if (native_code_low is None) != (native_code_high is None):
        raise ValueError("native_code_low and native_code_high must both be set or both be None")
    if (eng_low is None) != (eng_high is None):
        raise ValueError("eng_low and eng_high must both be set or both be None")
    native_mode = native_code_low is not None

    if not native_mode:
        if slew_codes is not None:
            raise ValueError("slew_codes requires native_code_low and native_code_high")
        if prev_native_code is not None:
            raise ValueError("prev_native_code requires native_code_low and native_code_high")
        if eng_low is not None:
            raise ValueError("eng_low/eng_high require native_code_low and native_code_high")
        if u_low is None or u_high is None:
            raise ValueError("u_low and u_high are required when native_code_low/native_code_high are not set")
        if u_prev is None:
            raise ValueError("u_prev is required when prev_native_code is not provided")

    if slew_codes is not None:
        if not _is_exact_int(slew_codes) or int(slew_codes) < 0:
            raise ValueError(f"slew_codes must be a non-negative integer, got {slew_codes!r}")
        slew_codes = int(slew_codes)
    if prev_native_code is not None:
        if not _is_exact_int(prev_native_code):
            raise ValueError(f"prev_native_code must be an exact integer, got {prev_native_code!r}")
        prev_native_code = int(prev_native_code)

    db_f, _ = _to_exact_fraction(deadband, "deadband")
    if db_f < 0:
        raise ValueError(f"deadband must be finite and >= 0, got {deadband!r}")

    slew_f: Optional[Fraction] = None
    slew_is_float = False
    if slew_limit is not None:
        slew_f, slew_is_float = _to_exact_fraction(slew_limit, "slew_limit")
        if slew_f < 0:
            raise ValueError(f"slew_limit must be finite and >= 0, got {slew_limit!r}")

    u_prop_raw_f, prop_is_float = _to_exact_fraction(u_proposed, "u_proposed")

    # Resolve calibration & grid coordinates
    c_lo: Optional[int] = None
    c_hi: Optional[int] = None
    eng_lo_f: Optional[Fraction] = None
    eng_hi_f: Optional[Fraction] = None
    step_f: Optional[Fraction] = None
    step_is_float = False
    orig_f = Fraction(0)
    orig_is_float = False

    if native_mode:
        if not (_is_exact_int(native_code_low) and _is_exact_int(native_code_high)):
            raise ValueError(
                f"native_code_low ({native_code_low!r}) and native_code_high ({native_code_high!r}) must be exact ints"
            )
        c_lo = int(native_code_low)
        c_hi = int(native_code_high)
        if c_lo >= c_hi:
            raise ValueError(f"native_code_low ({c_lo}) must be < native_code_high ({c_hi})")
        if eng_low is None:
            if u_low is not None and u_high is not None:
                eng_low_eff, eng_high_eff = u_low, u_high
            else:
                eng_low_eff, eng_high_eff = c_lo, c_hi
        else:
            eng_low_eff, eng_high_eff = eng_low, eng_high
        eng_lo_f, _ = _to_exact_fraction(eng_low_eff, "eng_low")
        eng_hi_f, _ = _to_exact_fraction(eng_high_eff, "eng_high")
        if eng_lo_f >= eng_hi_f:
            raise ValueError(f"eng_low ({eng_low_eff!r}) must be < eng_high ({eng_high_eff!r})")
        step_f = (eng_hi_f - eng_lo_f) / (c_hi - c_lo)
        orig_f = eng_lo_f - c_lo * step_f
        step_is_float = False
        orig_is_float = False
        if grid_step is not None:
            gs_f, gs_is_float = _to_exact_fraction(grid_step, "grid_step")
            if gs_f <= 0:
                raise ValueError(f"grid_step must be > 0 when combined with native codes, got {grid_step!r}")
            tol_gs = (
                Fraction(str(4.0 * math.ulp(abs(float(step_f)))))
                if gs_is_float
                else Fraction(0)
            )
            if abs(gs_f - step_f) > tol_gs:
                raise ValueError(
                    f"grid_step ({grid_step!r}) conflicts with native calibration step {float(step_f)!r}"
                )
        u_low_eff = eng_low_eff if u_low is None else u_low
        u_high_eff = eng_high_eff if u_high is None else u_high
        u_lo_f, u_lo_is_float = _to_exact_fraction(u_low_eff, "u_low")
        u_hi_f, u_hi_is_float = _to_exact_fraction(u_high_eff, "u_high")
        if u_lo_f > u_hi_f:
            raise ValueError(f"u_low ({u_low_eff!r}) must be <= u_high ({u_high_eff!r})")
    else:
        u_lo_f, u_lo_is_float = _to_exact_fraction(u_low, "u_low")
        u_hi_f, u_hi_is_float = _to_exact_fraction(u_high, "u_high")
        if u_lo_f > u_hi_f:
            raise ValueError(f"u_low ({u_low!r}) must be <= u_high ({u_high!r})")
        if grid_step is not None:
            gs_f, gs_is_float = _to_exact_fraction(grid_step, "grid_step")
            if gs_f > 0:
                step_f = gs_f
                step_is_float = gs_is_float
                orig_f, orig_is_float = _to_exact_fraction(grid_origin, "grid_origin")

    # Resolve previous state (exact native code or grid index if on-grid)
    code_prev: Optional[int] = None
    k_prev: Optional[int] = None
    if native_mode:
        assert c_lo is not None and eng_lo_f is not None and eng_hi_f is not None and step_f is not None
        if prev_native_code is not None:
            code_prev = prev_native_code
            k_prev = code_prev
            r_prev = Fraction(code_prev)
            u_prev_f = eng_lo_f + (code_prev - c_lo) * step_f
            prev_is_float = False
        else:
            if u_prev is None:
                raise ValueError("either u_prev or prev_native_code must be provided")
            u_prev_f, prev_is_float = _to_exact_fraction(u_prev, "u_prev")
            r_prev_raw = Fraction(c_lo) + (u_prev_f - eng_lo_f) / step_f
            if prev_is_float:
                eps_p = _float_ulp_ticks_frac(u_prev_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(eng_hi_f,))
                k_near = round(r_prev_raw)
                if abs(r_prev_raw - k_near) <= eps_p:
                    code_prev = int(k_near)
                    k_prev = code_prev
                    r_prev = Fraction(code_prev)
                    u_prev_f = eng_lo_f + (code_prev - c_lo) * step_f
                    prev_is_float = False
                else:
                    r_prev = r_prev_raw
            else:
                if r_prev_raw.denominator == 1:
                    code_prev = int(r_prev_raw.numerator)
                    k_prev = code_prev
                    r_prev = Fraction(code_prev)
                else:
                    r_prev = r_prev_raw
    else:
        u_prev_f, prev_is_float = _to_exact_fraction(u_prev, "u_prev")
        if step_f is not None:
            r_prev_raw = (u_prev_f - orig_f) / step_f
            if prev_is_float or step_is_float or orig_is_float:
                eps_p = _float_ulp_ticks_frac(u_prev_f, orig_f=orig_f, step_f=step_f)
                k_near = round(r_prev_raw)
                if abs(r_prev_raw - k_near) <= eps_p:
                    k_prev = int(k_near)
                    r_prev = Fraction(k_prev)
                else:
                    r_prev = r_prev_raw
            else:
                if r_prev_raw.denominator == 1:
                    k_prev = int(r_prev_raw.numerator)
                    r_prev = Fraction(k_prev)
                else:
                    r_prev = r_prev_raw
        else:
            r_prev = Fraction(0)

    if not writable:
        return {
            "writable": False,
            "has_legal_grid_point": True,
            "u_raw_proposed": float(u_prop_raw_f),
            "u_continuous_proposed": float(u_prev_f),
            "u_written_legal": float(u_prev_f),
            "u_confirmed_command": float(u_prev_f),
            "native_code_mode": native_mode,
            "native_code_prev": code_prev,
            "native_code_written": code_prev,
            "native_code_confirmed": code_prev,
            "native_code_legal_bounds": (code_prev, code_prev) if (native_mode and code_prev is not None) else None,
            "grid_index_prev": k_prev,
            "grid_index_written": k_prev,
            "continuous_wanted_move": False,
            "continuous_direction": "hold",
            "unchanged_after_quantization": True,
            "move_vanished_on_grid": False,
            "travel_continuous": 0.0,
            "travel_written": 0.0,
            "status": "held_not_writable",
            "change_reason": "not_writable",
        }

    # Authorized continuous interval: intersection of box bounds and slew bounds
    auth_lo_f = u_lo_f
    auth_hi_f = u_hi_f
    if native_mode:
        assert eng_lo_f is not None and eng_hi_f is not None and step_f is not None
        auth_lo_f = max(auth_lo_f, eng_lo_f)
        auth_hi_f = min(auth_hi_f, eng_hi_f)
        if slew_codes is not None:
            slew_eng_c = slew_codes * step_f
            auth_lo_f = max(auth_lo_f, u_prev_f - slew_eng_c)
            auth_hi_f = min(auth_hi_f, u_prev_f + slew_eng_c)
    if slew_f is not None:
        auth_lo_f = max(auth_lo_f, u_prev_f - slew_f)
        auth_hi_f = min(auth_hi_f, u_prev_f + slew_f)

    if auth_lo_f > auth_hi_f:
        # Collapse ONLY if the inversion is <= float64 ULP noise from float endpoints
        any_bound_float = u_lo_is_float or u_hi_is_float or prev_is_float or slew_is_float
        collapsed = False
        if any_bound_float:
            mag_b = max(abs(float(auth_lo_f)), abs(float(auth_hi_f)), 1e-300)
            if float(auth_lo_f - auth_hi_f) <= 4.0 * math.ulp(mag_b):
                mid = (auth_lo_f + auth_hi_f) / 2
                auth_lo_f = mid
                auth_hi_f = mid
                collapsed = True
        if not collapsed:
            return {
                "writable": True,
                "has_legal_grid_point": False,
                "u_raw_proposed": float(u_prop_raw_f),
                "u_continuous_proposed": float(u_prop_raw_f),
                "u_written_legal": None,
                "u_confirmed_command": None,
                "native_code_mode": native_mode,
                "native_code_prev": code_prev,
                "native_code_written": None,
                "native_code_confirmed": None,
                "native_code_legal_bounds": None,
                "grid_index_prev": k_prev,
                "grid_index_written": None,
                "continuous_wanted_move": bool(u_prop_raw_f != u_prev_f),
                "continuous_direction": (
                    "increase" if u_prop_raw_f > u_prev_f else ("decrease" if u_prop_raw_f < u_prev_f else "hold")
                ),
                "unchanged_after_quantization": None,
                "move_vanished_on_grid": False,
                "travel_continuous": float(abs(u_prop_raw_f - u_prev_f)),
                "travel_written": None,
                "status": "no_legal_continuous_interval",
                "change_reason": "no_legal_continuous_interval",
            }

    u_cont_f = min(auth_hi_f, max(auth_lo_f, u_prop_raw_f))
    cont_was_clamped = bool(u_prop_raw_f < auth_lo_f or u_prop_raw_f > auth_hi_f)

    # Continuous panel (no grid_step and not native_mode)
    if step_f is None:
        wanted_move = bool(u_cont_f != u_prev_f)
        cont_dir = "increase" if u_cont_f > u_prev_f else ("decrease" if u_cont_f < u_prev_f else "hold")
        travel_cont = 0.0 if not wanted_move else float(abs(u_cont_f - u_prev_f))
        in_deadband = bool(db_f > 0 and wanted_move and abs(u_cont_f - u_prev_f) <= db_f)
        u_written_f = u_prev_f if in_deadband else u_cont_f
        unchanged = bool(u_written_f == u_prev_f)
        return {
            "writable": True,
            "has_legal_grid_point": True,
            "u_raw_proposed": float(u_prop_raw_f),
            "u_continuous_proposed": float(u_cont_f),
            "u_written_legal": float(u_written_f),
            "u_confirmed_command": float(u_written_f),
            "native_code_mode": False,
            "native_code_prev": None,
            "native_code_written": None,
            "native_code_confirmed": None,
            "native_code_legal_bounds": None,
            "grid_index_prev": None,
            "grid_index_written": None,
            "continuous_wanted_move": wanted_move,
            "continuous_direction": cont_dir,
            "unchanged_after_quantization": unchanged,
            "move_vanished_on_grid": bool(wanted_move and unchanged),
            "travel_continuous": travel_cont,
            "travel_written": 0.0 if unchanged else float(abs(u_written_f - u_prev_f)),
            "status": ("deadband_held" if (wanted_move and unchanged) else "continuous_ok"),
            "change_reason": (
                "held_within_deadband"
                if in_deadband
                else ("held_no_change" if unchanged else "moved_continuous")
            ),
        }

    # Discrete grid / native-code path
    if native_mode:
        assert c_lo is not None and c_hi is not None and eng_lo_f is not None and eng_hi_f is not None
        r_cont = Fraction(c_lo) + (u_cont_f - eng_lo_f) / step_f
        extra_mags_ctx: tuple[Fraction, ...] = (u_prev_f, eng_hi_f)
        ref_orig_f = eng_lo_f
    else:
        r_cont = (u_cont_f - orig_f) / step_f
        extra_mags_ctx = (u_prev_f,)
        ref_orig_f = orig_f

    prop_or_ctx_float = prop_is_float or prev_is_float or step_is_float or orig_is_float or u_lo_is_float or u_hi_is_float or slew_is_float
    if prop_or_ctx_float:
        eps_prop = _float_ulp_ticks_frac(u_cont_f, orig_f=ref_orig_f, step_f=step_f, extra_mags=extra_mags_ctx)
        if abs(r_cont - r_prev) <= eps_prop:
            r_cont = r_prev
            u_cont_f = u_prev_f

    wanted_move = bool(r_cont != r_prev)
    cont_dir = "increase" if r_cont > r_prev else ("decrease" if r_cont < r_prev else "hold")
    travel_cont = 0.0 if not wanted_move else float(abs(u_cont_f - u_prev_f))

    # Legal integer tick bounds [k_min, k_max], strictly inward (ULP guard ONLY for float inputs)
    if native_mode:
        assert c_lo is not None and c_hi is not None and eng_lo_f is not None and eng_hi_f is not None
        k_min = c_lo
        k_max = c_hi
        r_ulo = Fraction(c_lo) + (u_lo_f - eng_lo_f) / step_f
        eps_ulo = (
            _float_ulp_ticks_frac(u_lo_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(eng_hi_f,))
            if u_lo_is_float
            else Fraction(0)
        )
        k_min = max(k_min, math.ceil(r_ulo - eps_ulo))

        r_uhi = Fraction(c_lo) + (u_hi_f - eng_lo_f) / step_f
        eps_uhi = (
            _float_ulp_ticks_frac(u_hi_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(eng_hi_f,))
            if u_hi_is_float
            else Fraction(0)
        )
        k_max = min(k_max, math.floor(r_uhi + eps_uhi))

        if slew_codes is not None:
            if code_prev is not None:
                k_min = max(k_min, code_prev - slew_codes)
                k_max = min(k_max, code_prev + slew_codes)
            else:
                eps_sc = (
                    _float_ulp_ticks_frac(u_prev_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(eng_hi_f,))
                    if prev_is_float
                    else Fraction(0)
                )
                k_min = max(k_min, math.ceil(r_prev - slew_codes - eps_sc))
                k_max = min(k_max, math.floor(r_prev + slew_codes + eps_sc))

        if slew_f is not None:
            slew_ticks = slew_f / step_f
            slew_any_float = slew_is_float or prev_is_float
            eps_sl_lo = (
                _float_ulp_ticks_frac(
                    u_prev_f - slew_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(u_prev_f, slew_f, eng_hi_f)
                )
                if slew_any_float
                else Fraction(0)
            )
            eps_sl_hi = (
                _float_ulp_ticks_frac(
                    u_prev_f + slew_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(u_prev_f, slew_f, eng_hi_f)
                )
                if slew_any_float
                else Fraction(0)
            )
            k_min = max(k_min, math.ceil(r_prev - slew_ticks - eps_sl_lo))
            k_max = min(k_max, math.floor(r_prev + slew_ticks + eps_sl_hi))
    else:
        r_lo = (auth_lo_f - orig_f) / step_f
        r_hi = (auth_hi_f - orig_f) / step_f
        lo_any_float = u_lo_is_float or orig_is_float or step_is_float or (
            slew_f is not None and (prev_is_float or slew_is_float)
        )
        hi_any_float = u_hi_is_float or orig_is_float or step_is_float or (
            slew_f is not None and (prev_is_float or slew_is_float)
        )
        eps_lo = (
            _float_ulp_ticks_frac(
                auth_lo_f,
                orig_f=orig_f,
                step_f=step_f,
                extra_mags=(u_prev_f, slew_f if slew_f is not None else Fraction(0), u_lo_f),
            )
            if lo_any_float
            else Fraction(0)
        )
        eps_hi = (
            _float_ulp_ticks_frac(
                auth_hi_f,
                orig_f=orig_f,
                step_f=step_f,
                extra_mags=(u_prev_f, slew_f if slew_f is not None else Fraction(0), u_hi_f),
            )
            if hi_any_float
            else Fraction(0)
        )
        k_min = math.ceil(r_lo - eps_lo)
        k_max = math.floor(r_hi + eps_hi)

    if k_min > k_max:
        return {
            "writable": True,
            "has_legal_grid_point": False,
            "u_raw_proposed": float(u_prop_raw_f),
            "u_continuous_proposed": float(u_cont_f),
            "u_written_legal": None,
            "u_confirmed_command": None,
            "native_code_mode": native_mode,
            "native_code_prev": code_prev,
            "native_code_written": None,
            "native_code_confirmed": None,
            "native_code_legal_bounds": None,
            "grid_index_prev": k_prev,
            "grid_index_written": None,
            "continuous_wanted_move": wanted_move,
            "continuous_direction": cont_dir,
            "unchanged_after_quantization": None,
            "move_vanished_on_grid": False,
            "travel_continuous": travel_cont,
            "travel_written": None,
            "status": "no_legal_grid_point_within_authority",
            "change_reason": "no_legal_grid_point_within_authority",
        }

    # Apply explicit deadband only when configured (> 0); never drop sub-tick moves blindly
    in_deadband = bool(db_f > 0 and wanted_move and abs(u_cont_f - u_prev_f) <= db_f)
    r_target = r_prev if in_deadband else r_cont
    target_is_float = False if in_deadband else prop_or_ctx_float
    if target_is_float:
        if native_mode:
            assert c_lo is not None and eng_lo_f is not None and eng_hi_f is not None
            u_t_f = eng_lo_f + (r_target - c_lo) * step_f
            eps_t = _float_ulp_ticks_frac(u_t_f, orig_f=eng_lo_f, step_f=step_f, extra_mags=(eng_hi_f,))
        else:
            u_t_f = orig_f + r_target * step_f
            eps_t = _float_ulp_ticks_frac(u_t_f, orig_f=orig_f, step_f=step_f)
        r_target_eff = _snap_float_ulp_grid(r_target, eps_t, snap_half=True)
    else:
        r_target_eff = r_target

    k_raw = _round_fraction(r_target_eff, rounding)
    # Clamp strictly inward to legal authorized grid interval; NEVER auto-nudge outward past proposal
    k_leg = min(k_max, max(k_min, k_raw))

    if native_mode:
        assert c_lo is not None and eng_lo_f is not None
        u_written_f = eng_lo_f + (k_leg - c_lo) * step_f
        u_written_float = float(u_written_f)
    else:
        u_written_f = orig_f + k_leg * step_f
        # Prevent 1-ULP display overshoot past box bounds from float grid_step representation
        u_written_float = min(float(u_hi_f), max(float(u_lo_f), float(u_written_f)))

    # Judge "unchanged" in exact native/grid integer coordinates whenever u_prev lies on the grid!
    if native_mode and code_prev is not None:
        unchanged = bool(k_leg == code_prev)
    elif k_prev is not None:
        unchanged = bool(k_leg == k_prev)
    else:
        unchanged = bool(u_written_f == u_prev_f)

    vanished = bool(wanted_move and unchanged)
    travel_written = 0.0 if unchanged else float(abs(u_written_f - u_prev_f))

    if unchanged:
        if not wanted_move:
            reason = "held_no_change"
        elif in_deadband:
            reason = "held_within_deadband"
        elif k_raw != k_leg:
            reason = "held_clamped_by_authority"
        else:
            reason = "held_quantized_to_previous"
    else:
        raw_clamped = bool(k_raw != k_leg)
        if cont_was_clamped and not raw_clamped:
            eps_cl = (
                _float_ulp_ticks_frac(u_prop_raw_f, orig_f=ref_orig_f, step_f=step_f, extra_mags=extra_mags_ctx)
                if prop_or_ctx_float
                else Fraction(0)
            )
            if abs(u_prop_raw_f - u_cont_f) > eps_cl * step_f:
                raw_clamped = True
        reason = "moved_on_grid_clamped_by_authority" if raw_clamped else "moved_on_grid"

    return {
        "writable": True,
        "has_legal_grid_point": True,
        "u_raw_proposed": float(u_prop_raw_f),
        "u_continuous_proposed": float(u_cont_f),
        "u_written_legal": u_written_float,
        "u_confirmed_command": u_written_float,
        "native_code_mode": native_mode,
        "native_code_prev": code_prev,
        "native_code_written": (int(k_leg) if native_mode else None),
        "native_code_confirmed": (int(k_leg) if native_mode else None),
        "native_code_legal_bounds": ((int(k_min), int(k_max)) if native_mode else None),
        "grid_index_prev": k_prev,
        "grid_index_written": int(k_leg),
        "continuous_wanted_move": wanted_move,
        "continuous_direction": cont_dir,
        "unchanged_after_quantization": unchanged,
        "move_vanished_on_grid": vanished,
        "travel_continuous": travel_cont,
        "travel_written": travel_written,
        "status": (
            "quantized_to_previous_value"
            if vanished
            else ("held_no_change" if unchanged else "quantized_move_ok")
        ),
        "change_reason": reason,
    }


def quantize_panel_command(
    *,
    u_prev: Optional[float | Decimal | Fraction | Sequence[float | Decimal | Fraction] | np.ndarray] = None,
    u_proposed: float | Decimal | Fraction | Sequence[float | Decimal | Fraction] | np.ndarray,
    spec: DiscreteWritePanelSpec,
    u_actual_receipt: Optional[float | Sequence[Optional[float]] | np.ndarray] = None,
    prev_native_code: Optional[int | Sequence[Optional[int]]] = None,
    actual_receipt_native_code: Optional[int | Sequence[Optional[int]]] = None,
) -> dict[str, Any]:
    """Offline shadow panel write conversion with strict 4-column separation (#397, #400).

    Returns separate columns for:
      1. `u_raw_proposed` / `u_continuous_proposed` (raw & authorized continuous proposal)
      2. `u_written_legal` & `native_code_written` (legal quantized panel write; `None` if illegal)
      3. `u_confirmed_command` & `native_code_confirmed` (confirmed panel setpoint; `None` if refused)
      4. `u_actual_receipt` & `native_code_actual_receipt` (actual field readback; `None` /
         `"unknown"` when not yet received — NEVER populated by copying `u_written_legal`!)
    Works identically for single-actuator and multi-actuator command vectors.
    """
    prop_list = _extract_panel_values(u_proposed, "u_proposed")
    n = len(prop_list)
    if u_prev is None:
        prev_list: list[Optional[Any]] = [None] * n
    else:
        prev_list = _extract_panel_values(u_prev, "u_prev")
        if len(prev_list) != n:
            raise ValueError(f"u_prev (len={len(prev_list)}) and u_proposed (len={n}) must match")

    prev_code_s = _extract_optional_int_seq(prev_native_code, n, "prev_native_code")
    rcpt_code_s = _extract_optional_int_seq(actual_receipt_native_code, n, "actual_receipt_native_code")

    lo_s = _broadcast_panel_seq(spec.u_low, n, "u_low", allow_none=True)
    hi_s = _broadcast_panel_seq(spec.u_high, n, "u_high", allow_none=True)
    step_s = _broadcast_panel_seq(spec.grid_step, n, "grid_step", allow_none=True)
    orig_s = _broadcast_panel_seq(spec.grid_origin, n, "grid_origin")
    slew_s = _broadcast_panel_seq(spec.slew_limit, n, "slew_limit", allow_none=True)
    db_s = _broadcast_panel_seq(spec.deadband, n, "deadband")
    nc_lo_s = _broadcast_panel_seq(spec.native_code_low, n, "native_code_low", allow_none=True)
    nc_hi_s = _broadcast_panel_seq(spec.native_code_high, n, "native_code_high", allow_none=True)
    eng_lo_s = _broadcast_panel_seq(spec.eng_low, n, "eng_low", allow_none=True)
    eng_hi_s = _broadcast_panel_seq(spec.eng_high, n, "eng_high", allow_none=True)
    slew_c_s = _broadcast_panel_seq(spec.slew_codes, n, "slew_codes", allow_none=True)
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
    out_rcpt_eng: list[Optional[float]] = []
    out_rcpt_code: list[Optional[int]] = []
    for j in range(n):
        if rcpt_code_s[j] is not None and nc_lo_s[j] is None:
            raise ValueError("actual_receipt_native_code requires native_code_low and native_code_high")
        ch = _quantize_scalar_decimal(
            prev_list[j],
            prop_list[j],
            u_low=lo_s[j],
            u_high=hi_s[j],
            grid_step=step_s[j],
            grid_origin=orig_s[j],
            rounding=str(spec.rounding),
            slew_limit=slew_s[j],
            deadband=db_s[j],
            writable=bool(wr_s[j]),
            native_code_low=nc_lo_s[j],
            native_code_high=nc_hi_s[j],
            eng_low=eng_lo_s[j],
            eng_high=eng_hi_s[j],
            slew_codes=slew_c_s[j],
            prev_native_code=prev_code_s[j],
        )
        # Reconcile actual field readback without ever fabricating it from written/confirmed command
        r_eng = rcpt_s[j]
        r_code = rcpt_code_s[j]
        if ch["native_code_mode"]:
            c_lo_j = int(nc_lo_s[j])
            c_hi_j = int(nc_hi_s[j])
            e_lo_raw = eng_lo_s[j] if eng_lo_s[j] is not None else (lo_s[j] if lo_s[j] is not None else c_lo_j)
            e_hi_raw = eng_hi_s[j] if eng_hi_s[j] is not None else (hi_s[j] if hi_s[j] is not None else c_hi_j)
            e_lo_f, _ = _to_exact_fraction(e_lo_raw, "eng_low")
            e_hi_f, _ = _to_exact_fraction(e_hi_raw, "eng_high")
            st_f = (e_hi_f - e_lo_f) / (c_hi_j - c_lo_j)
            if r_code is not None and r_eng is None:
                r_eng = float(e_lo_f + (r_code - c_lo_j) * st_f)
            elif r_eng is not None and r_code is None:
                re_f, re_is_float = _to_exact_fraction(r_eng, "u_actual_receipt")
                rr = Fraction(c_lo_j) + (re_f - e_lo_f) / st_f
                eps_r = (
                    _float_ulp_ticks_frac(re_f, orig_f=e_lo_f, step_f=st_f, extra_mags=(e_hi_f,))
                    if re_is_float
                    else Fraction(0)
                )
                k_near = round(rr)
                if abs(rr - k_near) <= eps_r:
                    r_code = int(k_near)
        ch["u_actual_receipt"] = r_eng
        ch["native_code_actual_receipt"] = r_code
        ch["receipt_known"] = (r_eng is not None) or (r_code is not None)
        out_rcpt_eng.append(r_eng)
        out_rcpt_code.append(r_code)
        channels.append(ch)

    all_legal = all(bool(c["has_legal_grid_point"]) for c in channels)
    u_raw_vec = [float(c["u_raw_proposed"]) for c in channels]
    u_cont_vec = [float(c["u_continuous_proposed"]) for c in channels]
    u_writ_vec = [c["u_written_legal"] for c in channels]
    u_conf_vec = [c["u_confirmed_command"] for c in channels] if all_legal else [None] * n
    nc_prev_vec = [c["native_code_prev"] for c in channels]
    nc_writ_vec = [c["native_code_written"] for c in channels]
    nc_conf_vec = [c["native_code_confirmed"] for c in channels] if all_legal else [None] * n
    gi_prev_vec = [c["grid_index_prev"] for c in channels]
    gi_writ_vec = [c["grid_index_written"] for c in channels]
    reasons_vec = [str(c["change_reason"]) for c in channels]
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
        "u_raw_proposed": u_raw_vec,
        "u_continuous_proposed": u_cont_vec,
        "u_written_legal": u_writ_vec,
        "u_confirmed_command": u_conf_vec,
        "u_actual_receipt": out_rcpt_eng,
        "native_code_prev": nc_prev_vec,
        "native_code_written": nc_writ_vec,
        "native_code_confirmed": nc_conf_vec,
        "native_code_actual_receipt": out_rcpt_code,
        "grid_index_prev": gi_prev_vec,
        "grid_index_written": gi_writ_vec,
        "change_reasons": reasons_vec,
        "receipt_status": ("received" if receipt_known_all else "unknown"),
        "any_continuous_wanted_move": any_wanted,
        "any_move_vanished_on_grid": any_vanished,
        "all_channels_unchanged_after_quantization": unchanged_all,
        "travel_continuous_total": travel_cont_total,
        "travel_written_total": travel_writ_total,
        "channels": channels,
    }


def _parse_logged_native_code_matrix(
    logged_native_code_window: Sequence[int] | Sequence[Sequence[int]] | np.ndarray,
    n_mv: int,
) -> list[list[int]]:
    if isinstance(logged_native_code_window, np.ndarray):
        arr = logged_native_code_window
        if arr.ndim == 1:
            rows_raw = [[x] for x in arr.tolist()] if n_mv == 1 else [arr.tolist()]
        elif arr.ndim == 2:
            rows_raw = arr.tolist()
        else:
            raise ValueError(
                f"logged_native_code_window must be 1D or 2D, got shape {tuple(arr.shape)}"
            )
    else:
        raw_seq = list(logged_native_code_window)
        if len(raw_seq) == 0:
            raise ValueError("logged_native_code_window must be non-empty")
        first = raw_seq[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            rows_raw = [list(r) for r in raw_seq]
        else:
            rows_raw = [[x] for x in raw_seq] if n_mv == 1 else [raw_seq]
    if len(rows_raw) == 0 or any(len(r) != n_mv for r in rows_raw):
        raise ValueError(f"logged_native_code_window must have shape (T_log, {n_mv})")
    out: list[list[int]] = []
    for r in rows_raw:
        row_i: list[int] = []
        for x in r:
            if not _is_exact_int(x):
                raise ValueError(f"logged_native_code_window entries must be exact integers, got {x!r}")
            row_i.append(int(x))
        out.append(row_i)
    return out


def audit_discrete_write_panel_order(
    *,
    u_prev: Optional[float | Decimal | Fraction | Sequence[float | Decimal | Fraction] | np.ndarray] = None,
    u_proposed: float | Decimal | Fraction | Sequence[float | Decimal | Fraction] | np.ndarray,
    spec: DiscreteWritePanelSpec,
    logged_u_window: Optional[Sequence[float] | Sequence[Sequence[float]] | np.ndarray] = None,
    logged_y_end_window: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    goal: float | Sequence[float] | np.ndarray,
    tol: float | Sequence[float] | np.ndarray,
    delta_y: float | Sequence[float] | np.ndarray = 0.0,
    u_actual_receipt: Optional[float | Sequence[Optional[float]] | np.ndarray] = None,
    direct_acting: Optional[bool | Sequence[bool]] = None,
    prev_native_code: Optional[int | Sequence[Optional[int]]] = None,
    actual_receipt_native_code: Optional[int | Sequence[Optional[int]]] = None,
    logged_native_code_window: Optional[Sequence[int] | Sequence[Sequence[int]] | np.ndarray] = None,
) -> dict[str, Any]:
    """Offline shadow-mode discrete-panel order audit without touching live actuators (#397, #400).

    Evaluates:
      1. Exact 4-column discrete write conversion (`quantize_panel_command`) — never auto-nudges
         outward by an extra tick and never fabricates actual field readback.
      2. Model-free identical-input-path check on the REAL written command (`native_code_written`
         when comparing native codes, or `u_written_legal` in engineering units):
         when the written vector matches the logged constant-hold path across ALL channels and
         any CV's measured neighborhood envelope (inflated by `±delta_y`) lies strictly outside
         `[goal - tol, goal + tol]`, the written command is excluded with ZERO plant-gain model
         (`written_path_excluded_by_logged_record=True`).
      3. When the written command differs from the logged hold (e.g., `grid_step=0.1` writes `99.8`
         instead of `100.0`, or native byte `37` vs logged `36`), reports
         `written_path_status="effect_unknown_differs_from_logged_path"` and
         `is_sufficient_pass_certificate=False`.
    """
    if logged_u_window is None and logged_native_code_window is None:
        raise ValueError("either logged_u_window or logged_native_code_window must be provided")

    q = quantize_panel_command(
        u_prev=u_prev,
        u_proposed=u_proposed,
        spec=spec,
        u_actual_receipt=u_actual_receipt,
        prev_native_code=prev_native_code,
        actual_receipt_native_code=actual_receipt_native_code,
    )
    n_mv = int(q["n_channels"])

    code_mat: Optional[list[list[int]]] = None
    if logged_native_code_window is not None:
        code_mat = _parse_logged_native_code_matrix(logged_native_code_window, n_mv)

    u_log: Optional[np.ndarray] = None
    if logged_u_window is not None:
        u_log = np.asarray(logged_u_window, dtype=np.float64)
        if u_log.ndim == 1:
            u_log = u_log[:, None] if n_mv == 1 else u_log[None, :]
        if u_log.ndim != 2 or u_log.shape[0] == 0 or u_log.shape[1] != n_mv:
            raise ValueError(
                f"logged_u_window must have shape (T_log, {n_mv}), got {tuple(u_log.shape)}"
            )
    elif code_mat is not None:
        # Derive exact engineering equivalents from logged native codes for optional monotone preview
        nc_lo_s = _broadcast_panel_seq(spec.native_code_low, n_mv, "native_code_low", allow_none=True)
        nc_hi_s = _broadcast_panel_seq(spec.native_code_high, n_mv, "native_code_high", allow_none=True)
        eng_lo_s = _broadcast_panel_seq(spec.eng_low, n_mv, "eng_low", allow_none=True)
        eng_hi_s = _broadcast_panel_seq(spec.eng_high, n_mv, "eng_high", allow_none=True)
        lo_s = _broadcast_panel_seq(spec.u_low, n_mv, "u_low", allow_none=True)
        hi_s = _broadcast_panel_seq(spec.u_high, n_mv, "u_high", allow_none=True)
        step_s = _broadcast_panel_seq(spec.grid_step, n_mv, "grid_step", allow_none=True)
        orig_s = _broadcast_panel_seq(spec.grid_origin, n_mv, "grid_origin")
        eng_rows: list[list[float]] = []
        for row in code_mat:
            erow: list[float] = []
            for j, code_val in enumerate(row):
                if nc_lo_s[j] is not None:
                    c_lo_j = int(nc_lo_s[j])
                    c_hi_j = int(nc_hi_s[j])
                    e_lo_raw = eng_lo_s[j] if eng_lo_s[j] is not None else (lo_s[j] if lo_s[j] is not None else c_lo_j)
                    e_hi_raw = eng_hi_s[j] if eng_hi_s[j] is not None else (hi_s[j] if hi_s[j] is not None else c_hi_j)
                    e_lo_f, _ = _to_exact_fraction(e_lo_raw, "eng_low")
                    e_hi_f, _ = _to_exact_fraction(e_hi_raw, "eng_high")
                    st_f = (e_hi_f - e_lo_f) / (c_hi_j - c_lo_j)
                    erow.append(float(e_lo_f + (code_val - c_lo_j) * st_f))
                elif step_s[j] is not None and float(step_s[j]) > 0.0:
                    o_f, _ = _to_exact_fraction(orig_s[j], "grid_origin")
                    s_f, _ = _to_exact_fraction(step_s[j], "grid_step")
                    erow.append(float(o_f + code_val * s_f))
                else:
                    erow.append(float(code_val))
            eng_rows.append(erow)
        u_log = np.asarray(eng_rows, dtype=np.float64)

    assert u_log is not None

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

    # Compare per channel: prefer exact issued native code when declared/supplied
    nc_lo_s = _broadcast_panel_seq(spec.native_code_low, n_mv, "native_code_low", allow_none=True)
    nc_hi_s = _broadcast_panel_seq(spec.native_code_high, n_mv, "native_code_high", allow_none=True)
    eng_lo_s = _broadcast_panel_seq(spec.eng_low, n_mv, "eng_low", allow_none=True)
    eng_hi_s = _broadcast_panel_seq(spec.eng_high, n_mv, "eng_high", allow_none=True)
    lo_s = _broadcast_panel_seq(spec.u_low, n_mv, "u_low", allow_none=True)
    hi_s = _broadcast_panel_seq(spec.u_high, n_mv, "u_high", allow_none=True)

    ch_constant_flags: list[bool] = []
    ch_match_flags: list[bool] = []
    ch_bases: list[str] = []
    all_legal = bool(q["all_channels_have_legal_grid_point"])

    for j in range(n_mv):
        ch_j = q["channels"][j]
        w_code = ch_j["native_code_written"] if ch_j["native_code_mode"] else ch_j["grid_index_written"]
        if code_mat is not None:
            col_codes = [row[j] for row in code_mat]
            c_min_j, c_max_j = min(col_codes), max(col_codes)
            const_j = bool(c_min_j == c_max_j)
            if not all_legal or w_code is None:
                match_j = False
            else:
                match_j = bool(const_j and int(w_code) == c_min_j)
            ch_constant_flags.append(const_j)
            ch_match_flags.append(match_j)
            ch_bases.append("native_code")
            continue

        # No explicit logged_native_code_window; if channel is in native_code_mode and every logged
        # engineering sample sits within float64 ULP of a native code, compare exact integer codes!
        matched_via_native = False
        if ch_j["native_code_mode"] and nc_lo_s[j] is not None:
            c_lo_j = int(nc_lo_s[j])
            c_hi_j = int(nc_hi_s[j])
            e_lo_raw = eng_lo_s[j] if eng_lo_s[j] is not None else (lo_s[j] if lo_s[j] is not None else c_lo_j)
            e_hi_raw = eng_hi_s[j] if eng_hi_s[j] is not None else (hi_s[j] if hi_s[j] is not None else c_hi_j)
            e_lo_f, _ = _to_exact_fraction(e_lo_raw, "eng_low")
            e_hi_f, _ = _to_exact_fraction(e_hi_raw, "eng_high")
            st_f = (e_hi_f - e_lo_f) / (c_hi_j - c_lo_j)
            inferred_codes: list[int] = []
            all_on_code = True
            for raw_val in u_log[:, j]:
                vf, _ = _to_exact_fraction(float(raw_val), "logged_u_window")
                rr = Fraction(c_lo_j) + (vf - e_lo_f) / st_f
                eps_l = _float_ulp_ticks_frac(vf, orig_f=e_lo_f, step_f=st_f, extra_mags=(e_hi_f,))
                kn = round(rr)
                if abs(rr - kn) <= eps_l:
                    inferred_codes.append(int(kn))
                else:
                    all_on_code = False
                    break
            if all_on_code and len(inferred_codes) > 0:
                c_min_j, c_max_j = min(inferred_codes), max(inferred_codes)
                const_j = bool(c_min_j == c_max_j)
                match_j = bool(all_legal and const_j and w_code is not None and int(w_code) == c_min_j)
                ch_constant_flags.append(const_j)
                ch_match_flags.append(match_j)
                ch_bases.append("native_code")
                matched_via_native = True

        if not matched_via_native:
            const_j = bool((u_log_max[j] - u_log_min[j]) <= 1e-12)
            if not all_legal or q["u_written_legal"][j] is None:
                match_j = False
            else:
                uw = float(q["u_written_legal"][j])
                match_j = bool(const_j and uw >= float(u_log_min[j]) - 1e-12 and uw <= float(u_log_max[j]) + 1e-12)
            ch_constant_flags.append(const_j)
            ch_match_flags.append(match_j)
            ch_bases.append("engineering_value")

    logged_constant = bool(all(ch_constant_flags))
    identical_logged_path = bool(all_legal and logged_constant and all(ch_match_flags))
    unique_bases = set(ch_bases)
    comparison_basis = next(iter(unique_bases)) if len(unique_bases) == 1 else "mixed"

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
    if not all_legal:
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
            ch_match_flags[k] and ch_constant_flags[k]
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
        "u_raw_proposed": q["u_raw_proposed"],
        "u_continuous_proposed": q["u_continuous_proposed"],
        "u_written_legal": q["u_written_legal"],
        "u_confirmed_command": q["u_confirmed_command"],
        "u_actual_receipt": q["u_actual_receipt"],
        "native_code_prev": q["native_code_prev"],
        "native_code_written": q["native_code_written"],
        "native_code_confirmed": q["native_code_confirmed"],
        "native_code_actual_receipt": q["native_code_actual_receipt"],
        "change_reasons": q["change_reasons"],
        "comparison_basis": comparison_basis,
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


# ---------------------------------------------------------------------------
# #401: Windowed shared-actuator command-travel ledger & handoff quote
# ---------------------------------------------------------------------------

_VALID_WRITE_EVENT_STATES = frozenset({"confirmed", "rejected", "pending", "proposal"})
_VALID_WINDOW_MODES = frozenset({"per_update", "fixed_window", "rolling_window"})
_VALID_EXECUTION_PATH_MODES = frozenset({"cumulative_writes", "final_write_only"})


@dataclass(frozen=True)
class ActuatorWriteEvent:
    """Single write/proposal/receipt record on one physical actuator channel (#401).

    Uses canonical integer native codes and integer clocks so multi-writer accounting
    cannot drift from float rounding. Separates unissued `proposal` from `pending`,
    `confirmed`, and `rejected` writes so an unconfirmed incumbent proposal never shifts
    the starting anchor or deducts command-travel budget.
    """

    token: str
    owner: str
    epoch: int
    seq: int
    effective_time: int
    code: int
    state: Literal["confirmed", "rejected", "pending", "proposal"]


@dataclass(frozen=True)
class WindowTravelPolicy:
    """Shared-actuator command-travel budget & authority policy over a time window (#401).

    Accounting attaches to the physical actuator and window — switching controllers across
    a handoff does NOT reset used command travel.
    """

    travel_budget_codes: int
    code_low: int
    code_high: int
    window_mode: Literal["per_update", "fixed_window", "rolling_window"] = "fixed_window"
    window_duration: int = 1
    execution_path_mode: Literal["cumulative_writes", "final_write_only"] = "cumulative_writes"
    allow_same_window_second_writer: bool = True

    def __post_init__(self) -> None:
        if not (
            _is_exact_int(self.travel_budget_codes)
            and _is_exact_int(self.code_low)
            and _is_exact_int(self.code_high)
            and _is_exact_int(self.window_duration)
        ):
            raise ValueError("travel_budget_codes, code_low, code_high, and window_duration must be exact ints")
        if int(self.travel_budget_codes) < 0:
            raise ValueError(f"travel_budget_codes must be >= 0, got {self.travel_budget_codes!r}")
        if int(self.code_low) > int(self.code_high):
            raise ValueError(f"code_low ({self.code_low}) must be <= code_high ({self.code_high})")
        if int(self.window_duration) <= 0:
            raise ValueError(f"window_duration must be > 0, got {self.window_duration!r}")
        if self.window_mode not in _VALID_WINDOW_MODES:
            raise ValueError(f"window_mode must be one of {sorted(_VALID_WINDOW_MODES)}, got {self.window_mode!r}")
        if self.execution_path_mode not in _VALID_EXECUTION_PATH_MODES:
            raise ValueError(
                f"execution_path_mode must be one of {sorted(_VALID_EXECUTION_PATH_MODES)}, "
                f"got {self.execution_path_mode!r}"
            )


def quote_windowed_actuator_write(
    *,
    start_code: int,
    events: Sequence[ActuatorWriteEvent],
    writer: str,
    epoch: int,
    expected_current_code: int,
    policy: WindowTravelPolicy,
    desired_code: Optional[int] = None,
    window_start: int = 0,
    candidate_effective_time: Optional[int] = None,
) -> dict[str, Any]:
    """Audit same-actuator command travel across writers and quote the next legal write (#401).

    Key guarantees:
      - Unconfirmed `proposal` and `rejected` events NEVER alter the committed anchor or
        deduct travel budget.
      - Identical duplicate receipt tokens are idempotent; conflicting payloads with the
        same token fail closed (`status="receipt_conflict"`).
      - Any `pending` write or out-of-order / out-of-window timestamp fails closed without
        issuing a new quote (`pending_confirmation` / `order_violation`).
      - Separately reports `total_command_travel` vs `net_command_change`, per-owner travel
        breakdown (`owner_travel_breakdown`), remaining budget, legal integer code interval
        `legal_code_bounds` (callable with `desired_code=None` BEFORE proposing a move),
        and `next_writable_time` when budget/authority recovers.
      - Preserves already-over-budget incidents (`travel_budget_exceeded_before=True`)
        rather than hiding them.
    """
    if not (
        _is_exact_int(start_code)
        and _is_exact_int(epoch)
        and _is_exact_int(expected_current_code)
        and _is_exact_int(window_start)
    ):
        raise ValueError("start_code, epoch, expected_current_code, and window_start must be exact ints")
    if desired_code is not None and not _is_exact_int(desired_code):
        raise ValueError(f"desired_code must be an exact int or None, got {desired_code!r}")
    if not isinstance(writer, str) or not writer:
        raise ValueError("writer must be a non-empty string")
    if int(epoch) < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch!r}")

    lo = int(policy.code_low)
    hi = int(policy.code_high)
    budget = int(policy.travel_budget_codes)
    w_start = int(window_start)
    w_dur = int(policy.window_duration)
    w_end = w_start + w_dur
    cand_t = w_start if candidate_effective_time is None else candidate_effective_time
    if not _is_exact_int(cand_t):
        raise ValueError(f"candidate_effective_time must be an exact int, got {cand_t!r}")
    cand_t = int(cand_t)

    start_c = int(start_code)
    exp_c = int(expected_current_code)
    ep = int(epoch)
    if not (lo <= start_c <= hi and lo <= exp_c <= hi):
        raise ValueError(f"start_code ({start_c}) and expected_current_code ({exp_c}) must be within [{lo}, {hi}]")
    if policy.window_mode == "fixed_window" and not (w_start <= cand_t < w_end):
        raise ValueError(
            f"candidate_effective_time ({cand_t}) must lie in fixed window [{w_start}, {w_end})"
        )

    def _in_active_window(t_eff: int) -> bool:
        if policy.window_mode == "per_update":
            return False
        if policy.window_mode == "fixed_window":
            return w_start <= t_eff < w_end
        # rolling_window: (cand_t - w_dur, cand_t]
        return (cand_t - w_dur) < t_eff <= cand_t

    def _fail(
        status: str,
        *,
        current_c: Optional[int],
        anchor_c: Optional[int],
        used_before: Optional[int],
        owner_used: dict[str, int],
        proposals_seen: list[dict[str, Any]],
        rejected_count: int,
        dup_count: int,
        next_t: Optional[int],
        reason: str,
        exceeded_before: bool = False,
        legal_bounds: Optional[tuple[int, int]] = None,
    ) -> dict[str, Any]:
        net_before = (
            abs(current_c - anchor_c) if (current_c is not None and anchor_c is not None) else None
        )
        rem = (
            max(0, budget - used_before) if used_before is not None else None
        )
        return {
            "status": status,
            "can_quote": False,
            "writer": writer,
            "epoch": ep,
            "window_mode": policy.window_mode,
            "execution_path_mode": policy.execution_path_mode,
            "window_bounds": (
                (w_start, w_end)
                if policy.window_mode == "fixed_window"
                else ((cand_t - w_dur, cand_t) if policy.window_mode == "rolling_window" else (cand_t, cand_t))
            ),
            "candidate_effective_time": cand_t,
            "window_anchor_code": anchor_c,
            "current_code": current_c,
            "expected_current_code": exp_c,
            "desired_code": (None if desired_code is None else int(desired_code)),
            "quoted_code": None,
            "effective_code_after": current_c,
            "legal_code_bounds": legal_bounds,
            "travel_budget_codes": budget,
            "travel_used_before": used_before,
            "travel_remaining_codes": rem,
            "travel_used_after": used_before,
            "net_change_before": net_before,
            "net_change_after": net_before,
            "travel_budget_exceeded_before": exceeded_before,
            "was_trimmed_by_remaining_budget": False,
            "was_cancelled_zero_budget": False,
            "unconstrained_total_travel": None,
            "unconstrained_net_change": None,
            "unconstrained_exceeds_travel_budget": None,
            "unconstrained_hidden_by_net_change": None,
            "owner_travel_breakdown": dict(owner_used),
            "incumbent_proposals_ignored": list(proposals_seen),
            "rejected_events_ignored": rejected_count,
            "duplicate_tokens_ignored": dup_count,
            "next_writable_time": next_t,
            "audit_reason": reason,
            "is_sufficient_pass_certificate": False,
        }

    seen_tokens: dict[str, ActuatorWriteEvent] = {}
    proposals_seen: list[dict[str, Any]] = []
    rejected_count = 0
    dup_count = 0
    current_c = start_c
    window_anchor_c = start_c
    entered_window = False
    used_before = 0
    owner_used: dict[str, int] = {}
    in_window_owners: set[str] = set()
    earliest_in_window_time: Optional[int] = None
    last_order_key: Optional[tuple[int, int]] = None

    for ev in events:
        if ev.state not in _VALID_WRITE_EVENT_STATES:
            return _fail(
                "unknown_event_state",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"unrecognized write state {ev.state!r}",
            )
        if ev.state == "proposal":
            proposals_seen.append(
                {
                    "token": ev.token,
                    "owner": ev.owner,
                    "epoch": ev.epoch,
                    "effective_time": ev.effective_time,
                    "code": ev.code,
                }
            )
            continue

        if not isinstance(ev.token, str) or not ev.token or not isinstance(ev.owner, str) or not ev.owner:
            return _fail(
                "invalid_event_metadata",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason="confirmed/pending/rejected event missing token or owner",
            )

        if ev.token in seen_tokens:
            if seen_tokens[ev.token] != ev:
                return _fail(
                    "receipt_conflict",
                    current_c=None,
                    anchor_c=None,
                    used_before=None,
                    owner_used=owner_used,
                    proposals_seen=proposals_seen,
                    rejected_count=rejected_count,
                    dup_count=dup_count,
                    next_t=None,
                    reason=f"conflicting payloads received for duplicate token {ev.token!r}",
                )
            dup_count += 1
            continue
        seen_tokens[ev.token] = ev

        if ev.state == "rejected":
            rejected_count += 1
            continue

        if ev.state == "pending":
            return _fail(
                "pending_confirmation",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"unconfirmed pending write token {ev.token!r} blocks new write authority",
            )

        # Confirmed write validation
        if not (
            _is_exact_int(ev.effective_time)
            and _is_exact_int(ev.seq)
            and _is_exact_int(ev.epoch)
            and _is_exact_int(ev.code)
        ):
            return _fail(
                "invalid_event_metadata",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason="confirmed event requires exact integer effective_time, seq, epoch, and code",
            )

        t_ev = int(ev.effective_time)
        s_ev = int(ev.seq)
        ep_ev = int(ev.epoch)
        c_ev = int(ev.code)
        order_key = (t_ev, s_ev)

        if last_order_key is not None and order_key <= last_order_key:
            return _fail(
                "order_violation",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"late or out-of-order confirmed event {(t_ev, s_ev)} after {last_order_key}",
            )
        if t_ev > cand_t:
            return _fail(
                "order_violation",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"confirmed event effective_time {t_ev} exceeds candidate_effective_time {cand_t}",
            )
        if policy.window_mode == "fixed_window" and t_ev >= w_end:
            return _fail(
                "order_violation",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"confirmed event effective_time {t_ev} lies past fixed window end {w_end}",
            )
        if not (lo <= c_ev <= hi):
            return _fail(
                "range_violation",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"confirmed code {c_ev} outside [{lo}, {hi}]",
            )
        if ep_ev > ep or (ep_ev == ep and ev.owner != writer):
            return _fail(
                "owner_conflict",
                current_c=None,
                anchor_c=None,
                used_before=None,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=None,
                reason=f"authority conflict: event owner={ev.owner!r} epoch={ep_ev} vs writer={writer!r} epoch={ep}",
            )

        if _in_active_window(t_ev):
            if not entered_window:
                window_anchor_c = current_c
                entered_window = True
            if earliest_in_window_time is None or t_ev < earliest_in_window_time:
                earliest_in_window_time = t_ev
            in_window_owners.add(ev.owner)
            if policy.execution_path_mode == "cumulative_writes":
                step_tr = abs(c_ev - current_c)
                used_before += step_tr
                owner_used[ev.owner] = owner_used.get(ev.owner, 0) + step_tr
            else:
                used_before = abs(c_ev - window_anchor_c)
                owner_used = {ev.owner: used_before}
        else:
            # Event precedes the active window: advances anchor cleanly without charging active window!
            window_anchor_c = c_ev

        current_c = c_ev
        last_order_key = order_key

    if not entered_window:
        window_anchor_c = current_c

    def _recovery_time(has_budget_now: bool) -> int:
        if has_budget_now:
            return cand_t
        if policy.window_mode == "fixed_window":
            return w_end
        if policy.window_mode == "rolling_window":
            if earliest_in_window_time is not None:
                return earliest_in_window_time + w_dur
            return cand_t + w_dur
        return cand_t

    if current_c != exp_c:
        return _fail(
            "stale_anchor",
            current_c=current_c,
            anchor_c=window_anchor_c,
            used_before=used_before,
            owner_used=owner_used,
            proposals_seen=proposals_seen,
            rejected_count=rejected_count,
            dup_count=dup_count,
            next_t=_recovery_time(used_before < budget),
            reason=f"expected_current_code ({exp_c}) != committed current_code ({current_c})",
            exceeded_before=(used_before > budget),
        )

    if not policy.allow_same_window_second_writer:
        other_owners = sorted(o for o in in_window_owners if o != writer)
        if other_owners:
            return _fail(
                "single_writer_window_occupied",
                current_c=current_c,
                anchor_c=window_anchor_c,
                used_before=used_before,
                owner_used=owner_used,
                proposals_seen=proposals_seen,
                rejected_count=rejected_count,
                dup_count=dup_count,
                next_t=_recovery_time(False),
                reason=f"active window already written by {other_owners}; single effective writer enforced",
                exceeded_before=(used_before > budget),
                legal_bounds=(current_c, current_c),
            )

    if used_before > budget:
        return _fail(
            "budget_already_exceeded",
            current_c=current_c,
            anchor_c=window_anchor_c,
            used_before=used_before,
            owner_used=owner_used,
            proposals_seen=proposals_seen,
            rejected_count=rejected_count,
            dup_count=dup_count,
            next_t=_recovery_time(False),
            reason=f"window command travel already used {used_before} > budget {budget}",
            exceeded_before=True,
            legal_bounds=(current_c, current_c),
        )

    rem = budget - used_before
    if policy.execution_path_mode == "cumulative_writes":
        legal_lo = max(lo, current_c - rem)
        legal_hi = min(hi, current_c + rem)
    else:
        legal_lo = max(lo, window_anchor_c - budget)
        legal_hi = min(hi, window_anchor_c + budget)

    net_before = abs(current_c - window_anchor_c)

    if desired_code is None:
        can_move = legal_lo < current_c or legal_hi > current_c
        return {
            "status": ("budget_query_ok" if can_move else "no_budget_remaining"),
            "can_quote": can_move,
            "writer": writer,
            "epoch": ep,
            "window_mode": policy.window_mode,
            "execution_path_mode": policy.execution_path_mode,
            "window_bounds": (
                (w_start, w_end)
                if policy.window_mode == "fixed_window"
                else ((cand_t - w_dur, cand_t) if policy.window_mode == "rolling_window" else (cand_t, cand_t))
            ),
            "candidate_effective_time": cand_t,
            "window_anchor_code": window_anchor_c,
            "current_code": current_c,
            "expected_current_code": exp_c,
            "desired_code": None,
            "quoted_code": None,
            "effective_code_after": current_c,
            "legal_code_bounds": (legal_lo, legal_hi),
            "travel_budget_codes": budget,
            "travel_used_before": used_before,
            "travel_remaining_codes": rem,
            "travel_used_after": used_before,
            "net_change_before": net_before,
            "net_change_after": net_before,
            "travel_budget_exceeded_before": False,
            "was_trimmed_by_remaining_budget": False,
            "was_cancelled_zero_budget": False,
            "unconstrained_total_travel": None,
            "unconstrained_net_change": None,
            "unconstrained_exceeds_travel_budget": None,
            "unconstrained_hidden_by_net_change": None,
            "owner_travel_breakdown": dict(owner_used),
            "incumbent_proposals_ignored": list(proposals_seen),
            "rejected_events_ignored": rejected_count,
            "duplicate_tokens_ignored": dup_count,
            "next_writable_time": _recovery_time(can_move),
            "audit_reason": (
                f"remaining travel budget {rem} codes allows [{legal_lo}, {legal_hi}]"
                if can_move
                else f"no remaining travel budget ({used_before}/{budget} used)"
            ),
            "is_sufficient_pass_certificate": False,
        }

    des_c = int(desired_code)
    if policy.execution_path_mode == "cumulative_writes":
        uncon_total = used_before + abs(des_c - current_c)
    else:
        uncon_total = abs(des_c - window_anchor_c)
    uncon_net = abs(des_c - window_anchor_c)
    uncon_exceeds = bool(uncon_total > budget)
    uncon_hidden = bool(uncon_net <= budget < uncon_total)

    quoted_c = min(legal_hi, max(legal_lo, des_c))
    was_trimmed = bool(quoted_c != des_c)
    was_cancelled_zero = bool(des_c != current_c and quoted_c == current_c and rem == 0 and policy.execution_path_mode == "cumulative_writes")

    if quoted_c == current_c:
        status = "no_budget_remaining" if was_cancelled_zero else "no_write_unchanged"
        reason = (
            f"remaining travel budget exhausted ({used_before}/{budget} used); candidate move {current_c}->{des_c} cancelled"
            if was_cancelled_zero
            else "desired command leaves committed code unchanged"
        )
        return {
            "status": status,
            "can_quote": False,
            "writer": writer,
            "epoch": ep,
            "window_mode": policy.window_mode,
            "execution_path_mode": policy.execution_path_mode,
            "window_bounds": (
                (w_start, w_end)
                if policy.window_mode == "fixed_window"
                else ((cand_t - w_dur, cand_t) if policy.window_mode == "rolling_window" else (cand_t, cand_t))
            ),
            "candidate_effective_time": cand_t,
            "window_anchor_code": window_anchor_c,
            "current_code": current_c,
            "expected_current_code": exp_c,
            "desired_code": des_c,
            "quoted_code": None,
            "effective_code_after": current_c,
            "legal_code_bounds": (legal_lo, legal_hi),
            "travel_budget_codes": budget,
            "travel_used_before": used_before,
            "travel_remaining_codes": rem,
            "travel_used_after": used_before,
            "net_change_before": net_before,
            "net_change_after": net_before,
            "travel_budget_exceeded_before": False,
            "was_trimmed_by_remaining_budget": was_trimmed,
            "was_cancelled_zero_budget": was_cancelled_zero,
            "unconstrained_total_travel": uncon_total,
            "unconstrained_net_change": uncon_net,
            "unconstrained_exceeds_travel_budget": uncon_exceeds,
            "unconstrained_hidden_by_net_change": uncon_hidden,
            "owner_travel_breakdown": dict(owner_used),
            "incumbent_proposals_ignored": list(proposals_seen),
            "rejected_events_ignored": rejected_count,
            "duplicate_tokens_ignored": dup_count,
            "next_writable_time": _recovery_time(not was_cancelled_zero and rem > 0),
            "audit_reason": reason,
            "is_sufficient_pass_certificate": False,
        }

    if policy.execution_path_mode == "cumulative_writes":
        used_after = used_before + abs(quoted_c - current_c)
        owner_after = dict(owner_used)
        owner_after[writer] = owner_after.get(writer, 0) + abs(quoted_c - current_c)
    else:
        used_after = abs(quoted_c - window_anchor_c)
        owner_after = {writer: used_after}
    net_after = abs(quoted_c - window_anchor_c)
    rem_after = max(0, budget - used_after)
    status = "quote_trimmed_by_remaining_budget" if was_trimmed else "quote_ok"
    reason = (
        f"candidate {current_c}->{des_c} trimmed to {quoted_c} within remaining window travel {rem}"
        if was_trimmed
        else f"quoted {current_c}->{quoted_c} (window travel {used_after}/{budget}, net {net_after})"
    )
    return {
        "status": status,
        "can_quote": True,
        "writer": writer,
        "epoch": ep,
        "window_mode": policy.window_mode,
        "execution_path_mode": policy.execution_path_mode,
        "window_bounds": (
            (w_start, w_end)
            if policy.window_mode == "fixed_window"
            else ((cand_t - w_dur, cand_t) if policy.window_mode == "rolling_window" else (cand_t, cand_t))
        ),
        "candidate_effective_time": cand_t,
        "window_anchor_code": window_anchor_c,
        "current_code": current_c,
        "expected_current_code": exp_c,
        "desired_code": des_c,
        "quoted_code": quoted_c,
        "effective_code_after": quoted_c,
        "legal_code_bounds": (legal_lo, legal_hi),
        "travel_budget_codes": budget,
        "travel_used_before": used_before,
        "travel_remaining_codes": rem,
        "travel_used_after": used_after,
        "net_change_before": net_before,
        "net_change_after": net_after,
        "travel_budget_exceeded_before": False,
        "was_trimmed_by_remaining_budget": was_trimmed,
        "was_cancelled_zero_budget": False,
        "unconstrained_total_travel": uncon_total,
        "unconstrained_net_change": uncon_net,
        "unconstrained_exceeds_travel_budget": uncon_exceeds,
        "unconstrained_hidden_by_net_change": uncon_hidden,
        "owner_travel_breakdown": owner_after,
        "incumbent_proposals_ignored": list(proposals_seen),
        "rejected_events_ignored": rejected_count,
        "duplicate_tokens_ignored": dup_count,
        "next_writable_time": _recovery_time(rem_after > 0),
        "audit_reason": reason,
        "is_sufficient_pass_certificate": False,
    }


# ---------------------------------------------------------------------------
# #402: Honest prefix-matched historical order audit & acceptance summary table
# ---------------------------------------------------------------------------

def _extract_exact_int_vector(vals: Sequence[int] | np.ndarray, name: str) -> list[int]:
    if isinstance(vals, np.ndarray):
        raw = vals.reshape(-1).tolist()
    else:
        raw = list(vals)
    if len(raw) == 0:
        raise ValueError(f"{name} must be non-empty")
    out: list[int] = []
    for item in raw:
        if not _is_exact_int(item):
            raise ValueError(f"{name} must contain exact native integer codes, got {item!r}")
        out.append(int(item))
    return out


def _eval_monotone_dominance_rung(
    *,
    logged_codes: list[int],
    logged_y: list[float],
    valid: list[bool],
    ew_lo: int,
    ew_hi: int,
    goal: float,
    tol: float,
    margin: float,
    bound_for_low_miss: list[int],
    bound_for_high_miss: list[int],
    direct_acting: bool,
) -> dict[str, Any]:
    """Evaluate one monotone-dominance rung against the logged command trajectory (#402).

    Direct-acting (`direct_acting=True`):
      - Low-side miss (`y + margin < goal - tol`): excluded if candidate upper bound `<= logged`
        at every step `0..t` (candidate can never drive output higher than logged record).
      - High-side miss (`y - margin > goal + tol`): excluded if candidate lower bound `>= logged`
        at every step `0..t` (candidate can never drive output lower than logged record).
    Reverse-acting (`direct_acting=False`) flips input inequality directions cleanly.
    """
    h = len(logged_codes)
    # Longest prefix where bound satisfies dominance ordering
    low_prefix = h
    high_prefix = h
    for t in range(h):
        if direct_acting:
            if low_prefix == h and bound_for_low_miss[t] > logged_codes[t]:
                low_prefix = t
            if high_prefix == h and bound_for_high_miss[t] < logged_codes[t]:
                high_prefix = t
        else:
            if low_prefix == h and bound_for_low_miss[t] < logged_codes[t]:
                low_prefix = t
            if high_prefix == h and bound_for_high_miss[t] > logged_codes[t]:
                high_prefix = t

    low_deficits: list[tuple[int, float]] = []
    high_deficits: list[tuple[int, float]] = []
    for t in range(ew_lo, ew_hi):
        if not valid[t]:
            continue
        gap_lo = (goal - tol - margin) - logged_y[t]
        if gap_lo > 1e-9 and t < low_prefix:
            low_deficits.append((t, float(gap_lo)))
        gap_hi = logged_y[t] - (goal + tol + margin)
        if gap_hi > 1e-9 and t < high_prefix:
            high_deficits.append((t, float(gap_hi)))

    all_hits = sorted(low_deficits + high_deficits, key=lambda x: x[0])
    excluded = bool(len(all_hits) > 0)
    return {
        "excluded": excluded,
        "excluded_low_side": bool(len(low_deficits) > 0),
        "excluded_high_side": bool(len(high_deficits) > 0),
        "low_dominance_prefix_length": int(low_prefix),
        "high_dominance_prefix_length": int(high_prefix),
        "n_excluded_eval_points": int(len(all_hits)),
        "first_excluded_eval_step": (int(all_hits[0][0]) if excluded else None),
        "max_deficit": float(max((d for _, d in all_hits), default=0.0)),
        "sum_deficit": float(sum(d for _, d in all_hits)),
    }


def audit_historical_prefix_order(
    *,
    logged_codes: Sequence[int] | np.ndarray,
    candidate_codes: Sequence[int] | np.ndarray,
    logged_y: Sequence[float] | np.ndarray,
    eval_window: tuple[int, int],
    goal: float,
    tol: float,
    margin: float = 0.0,
    prev_code: Optional[int] = None,
    logged_valid_mask: Optional[Sequence[bool] | np.ndarray] = None,
    command_effective_times_s: Optional[Sequence[float]] = None,
    sensor_times_s: Optional[Sequence[float]] = None,
    code_low: Optional[int] = None,
    code_high: Optional[int] = None,
    slew_codes: Optional[int] = None,
    direct_acting: Optional[bool] = None,
    order_id: Optional[str] = None,
) -> dict[str, Any]:
    """Per-order honest historical prefix-replay audit separating unknown vs failure (#402).

    Strict evidence rules:
      1. Compares exact issued native integer codes (`candidate_codes` vs `logged_codes`) —
         NEVER treats close continuous proposals as matched physical commands.
      2. Stops reusing logged CV measurements at the exact first command divergence; missing
         sensor readings (`logged_valid_mask[t] == False`) stay unknown and are NEVER imputed.
      3. Keeps command-effective clocks and sensor-measurement clocks strictly separate.
      4. Optionally runs a 3-rung incremental monotone-dominance ladder ONLY when caller
         explicitly declares `direct_acting` (`True`/`False`) together with actuator bounds:
           - Rung 1: full physical actuator range (`[code_low, code_high]`)
           - Rung 2: customer per-step slew permit (`slew_codes`) — reports incremental exclusions
           - Rung 3: strongest legal continuation after `candidate_codes[0]` — reports incremental
             exclusions while explicitly keeping alternative first moves as `"unknown"`.
         Disabling `direct_acting=None` cleanly retracts all monotone inference while retaining
         exact matched-prefix replay.
    """
    log_c = _extract_exact_int_vector(logged_codes, "logged_codes")
    cand_c = _extract_exact_int_vector(candidate_codes, "candidate_codes")
    h = len(log_c)
    if len(cand_c) > h:
        raise ValueError(f"candidate_codes length ({len(cand_c)}) exceeds logged_codes length ({h})")

    y_arr = np.asarray(logged_y, dtype=np.float64).reshape(-1)
    if int(y_arr.size) != h:
        raise ValueError(f"logged_y length ({y_arr.size}) != logged_codes length ({h})")
    if not bool(np.all(np.isfinite(y_arr))):
        # Allow NaN only where explicitly masked invalid
        if logged_valid_mask is None:
            raise ValueError("logged_y contains non-finite values without logged_valid_mask")

    if logged_valid_mask is None:
        valid = [True] * h
    else:
        vm = np.asarray(logged_valid_mask, dtype=bool).reshape(-1)
        if int(vm.size) != h:
            raise ValueError(f"logged_valid_mask length ({vm.size}) != logged_codes length ({h})")
        valid = [bool(x) for x in vm.tolist()]

    y_list = [float(v) for v in y_arr.tolist()]
    for t in range(h):
        if valid[t] and not math.isfinite(y_list[t]):
            raise ValueError(f"logged_y[{t}] is non-finite while logged_valid_mask[{t}] is True")

    ew_lo, ew_hi = int(eval_window[0]), int(eval_window[1])
    if not (0 <= ew_lo < ew_hi <= h):
        raise ValueError(f"eval_window ({ew_lo}, {ew_hi}) must satisfy 0 <= start < end <= {h}")

    g = float(goal)
    t_band = float(tol)
    m_val = float(margin)
    if not (math.isfinite(g) and math.isfinite(t_band) and math.isfinite(m_val)) or t_band < 0.0 or m_val < 0.0:
        raise ValueError("goal, tol (>=0), and margin (>=0) must be finite")

    if command_effective_times_s is not None and len(command_effective_times_s) != h:
        raise ValueError(f"command_effective_times_s length != {h}")
    if sensor_times_s is not None and len(sensor_times_s) != h:
        raise ValueError(f"sensor_times_s length != {h}")

    if prev_code is not None and not _is_exact_int(prev_code):
        raise ValueError(f"prev_code must be an exact integer, got {prev_code!r}")
    if code_low is not None and not _is_exact_int(code_low):
        raise ValueError(f"code_low must be an exact integer, got {code_low!r}")
    if code_high is not None and not _is_exact_int(code_high):
        raise ValueError(f"code_high must be an exact integer, got {code_high!r}")
    if slew_codes is not None and (not _is_exact_int(slew_codes) or int(slew_codes) < 0):
        raise ValueError(f"slew_codes must be a non-negative integer, got {slew_codes!r}")
    if (code_low is None) != (code_high is None):
        raise ValueError("code_low and code_high must both be provided or both be None")
    if code_low is not None and int(code_low) > int(code_high):
        raise ValueError(f"code_low ({code_low}) must be <= code_high ({code_high})")

    # 1. Exact command-prefix match length (native integer equality only)
    matched_len = 0
    for t in range(len(cand_c)):
        if cand_c[t] == log_c[t]:
            matched_len += 1
        else:
            break

    exact_full_match = bool(matched_len == h)
    last_matched_step = (matched_len - 1) if matched_len > 0 else None
    first_div_step = None if exact_full_match else matched_len
    first_div_log = None if (first_div_step is None or first_div_step >= h) else log_c[first_div_step]
    first_div_cand = None if (first_div_step is None or first_div_step >= len(cand_c)) else cand_c[first_div_step]

    cmd_clock_last = (
        float(command_effective_times_s[last_matched_step])
        if (command_effective_times_s is not None and last_matched_step is not None)
        else None
    )
    sensor_clock_last = (
        float(sensor_times_s[last_matched_step])
        if (sensor_times_s is not None and last_matched_step is not None)
        else None
    )

    # 2. Incumbent permit compliance
    incumbent_max_slew: Optional[int] = None
    if prev_code is not None:
        seq_prev = [int(prev_code)] + log_c[:-1]
        incumbent_max_slew = max(abs(a - b) for a, b in zip(log_c, seq_prev))
    incumbent_permit_ok: Optional[bool] = None
    if code_low is not None or slew_codes is not None:
        ok = True
        if code_low is not None:
            assert code_high is not None
            ok = ok and all(int(code_low) <= c <= int(code_high) for c in log_c)
        if slew_codes is not None:
            if prev_code is None:
                raise ValueError("prev_code is required to verify slew_codes compliance")
            assert incumbent_max_slew is not None
            ok = ok and (incumbent_max_slew <= int(slew_codes))
        incumbent_permit_ok = bool(ok)

    # 3. Eval-window sensor validity & incumbent outcomes
    ew_total = ew_hi - ew_lo
    ew_valid_steps = [t for t in range(ew_lo, ew_hi) if valid[t]]
    ew_valid_cnt = len(ew_valid_steps)
    ew_missing_cnt = ew_total - ew_valid_cnt
    full_no_dropout = bool(all(valid))

    inc_all_clear = True
    inc_any_out = False
    for t in ew_valid_steps:
        err = abs(y_list[t] - g)
        if err + m_val > t_band + 1e-9:
            inc_all_clear = False
        if err - m_val > t_band + 1e-9:
            inc_any_out = True
    inc_verified_delivery = bool(ew_missing_cnt == 0 and inc_all_clear)
    inc_verified_failure = bool(inc_any_out)
    inc_uncertain = bool(not inc_verified_delivery and not inc_verified_failure)

    # 4. Exact prefix-replay candidate evidence (zero dynamics / monotone assumption)
    prefix_bad: list[tuple[int, float]] = []
    for t in ew_valid_steps:
        if t < matched_len:
            err = abs(y_list[t] - g)
            deficit = err - (t_band + m_val)
            if deficit > 1e-9:
                prefix_bad.append((t, float(deficit)))

    excl_prefix = bool(len(prefix_bad) > 0)
    verified_deliv_exact = bool(exact_full_match and inc_verified_delivery)
    if excl_prefix:
        outcome_status = "excluded_delivery_failure"
        reason = (
            f"matched logged native codes through step {last_matched_step}; "
            f"{len(prefix_bad)} valid eval point(s) violate goal±(tol+margin) "
            f"(earliest step {prefix_bad[0][0]}, max deficit {max(d for _, d in prefix_bad):.4g})"
        )
    elif verified_deliv_exact:
        outcome_status = "verified_delivery_on_exact_match"
        reason = "matched logged native codes across entire horizon and all eval readings clear goal±(tol-margin)"
    elif exact_full_match:
        outcome_status = "unknown_sensor_dropout_or_margin"
        reason = (
            f"matched entire horizon ({h} steps) but outcome remains indeterminate due to "
            f"{ew_missing_cnt} missing eval point(s) or ±{m_val:g} measurement margin"
        )
    else:
        outcome_status = "unknown_diverged_from_logged_inputs"
        reason = (
            f"candidate diverged from logged command at step {first_div_step} "
            f"(logged={first_div_log}, candidate={first_div_cand}) before any matched-prefix failure; "
            f"counterfactual trajectory is unknown"
        )

    # 5. Optional 3-rung incremental monotone-dominance ladder
    monotone_ladder: Optional[dict[str, Any]] = None
    if direct_acting is not None:
        if code_low is None or code_high is None:
            raise ValueError("code_low and code_high are required when direct_acting is specified")
        c_lo_i = int(code_low)
        c_hi_i = int(code_high)
        da = bool(direct_acting)

        # Rung 1: full physical actuator range
        r1 = _eval_monotone_dominance_rung(
            logged_codes=log_c,
            logged_y=y_list,
            valid=valid,
            ew_lo=ew_lo,
            ew_hi=ew_hi,
            goal=g,
            tol=t_band,
            margin=m_val,
            bound_for_low_miss=[c_hi_i if da else c_lo_i] * h,
            bound_for_high_miss=[c_lo_i if da else c_hi_i] * h,
            direct_acting=da,
        )
        r1["requires_upstream_or_target_change_discussion"] = bool(r1["excluded"])
        r1["do_not_treat_as_imitation_success_sample"] = bool(r1["excluded"])

        # Rung 2: customer per-step slew permit (incremental over Rung 1)
        r2: Optional[dict[str, Any]] = None
        if slew_codes is not None and prev_code is not None:
            sc_i = int(slew_codes)
            p_i = int(prev_code)
            up_r2 = [min(c_hi_i, p_i + sc_i * (t + 1)) for t in range(h)]
            dn_r2 = [max(c_lo_i, p_i - sc_i * (t + 1)) for t in range(h)]
            r2 = _eval_monotone_dominance_rung(
                logged_codes=log_c,
                logged_y=y_list,
                valid=valid,
                ew_lo=ew_lo,
                ew_hi=ew_hi,
                goal=g,
                tol=t_band,
                margin=m_val,
                bound_for_low_miss=(up_r2 if da else dn_r2),
                bound_for_high_miss=(dn_r2 if da else up_r2),
                direct_acting=da,
            )
            r2["incremental_exclusion_over_rung1"] = bool(r2["excluded"] and not r1["excluded"])

        # Rung 3: strongest legal continuation after candidate's actual first move (incremental over Rung 2)
        r3: Optional[dict[str, Any]] = None
        if slew_codes is not None and len(cand_c) >= 1:
            sc_i = int(slew_codes)
            u0_i = cand_c[0]
            up_r3 = [min(c_hi_i, u0_i + sc_i * t) for t in range(h)]
            dn_r3 = [max(c_lo_i, u0_i - sc_i * t) for t in range(h)]
            r3 = _eval_monotone_dominance_rung(
                logged_codes=log_c,
                logged_y=y_list,
                valid=valid,
                ew_lo=ew_lo,
                ew_hi=ew_hi,
                goal=g,
                tol=t_band,
                margin=m_val,
                bound_for_low_miss=(up_r3 if da else dn_r3),
                bound_for_high_miss=(dn_r3 if da else up_r3),
                direct_acting=da,
            )
            prev_excl = bool(r1["excluded"] or (r2 is not None and r2["excluded"]))
            r3["candidate_first_code"] = u0_i
            r3["incremental_exclusion_over_rung2"] = bool(r3["excluded"] and not prev_excl)
            r3["alternative_first_move_outcome"] = "unknown"

        any_mono = bool(
            r1["excluded"]
            or (r2 is not None and r2["excluded"])
            or (r3 is not None and r3["excluded"])
        )
        monotone_ladder = {
            "direct_acting": da,
            "assumption_status": "opt_in_retractable_physical_order_assumption",
            "rung1_full_actuator_range": r1,
            "rung2_customer_slew_limit": r2,
            "rung3_after_candidate_first_move": r3,
            "any_rung_excluded": any_mono,
            "incremental_exclusion_over_matched_prefix": bool(any_mono and not excl_prefix),
        }

    return {
        "order_id": order_id,
        "horizon_steps": h,
        "eval_window": (ew_lo, ew_hi),
        "matched_prefix_length": matched_len,
        "last_matched_command_step": last_matched_step,
        "last_reusable_sensor_step": last_matched_step,
        "command_clock_last_matched_s": cmd_clock_last,
        "sensor_clock_last_reusable_s": sensor_clock_last,
        "first_divergence_step": first_div_step,
        "first_divergence_logged_code": first_div_log,
        "first_divergence_candidate_code": first_div_cand,
        "exact_full_horizon_match": exact_full_match,
        "incumbent_satisfies_customer_permit": incumbent_permit_ok,
        "incumbent_max_step_slew": incumbent_max_slew,
        "eval_window_total_points": ew_total,
        "eval_window_valid_points": ew_valid_cnt,
        "eval_window_missing_points": ew_missing_cnt,
        "full_horizon_no_dropout": full_no_dropout,
        "incumbent_verified_delivery": inc_verified_delivery,
        "incumbent_verified_failure": inc_verified_failure,
        "incumbent_uncertain": inc_uncertain,
        "excluded_by_matched_prefix": excl_prefix,
        "verified_delivery_on_exact_match": verified_deliv_exact,
        "determinable_without_monotone": bool(excl_prefix or verified_deliv_exact),
        "outcome_status": outcome_status,
        "first_failure_step": (int(prefix_bad[0][0]) if excl_prefix else None),
        "max_deficit": float(max((d for _, d in prefix_bad), default=0.0)),
        "sum_deficit": float(sum(d for _, d in prefix_bad)),
        "reason": reason,
        "monotone_dominance_ladder": monotone_ladder,
        "is_sufficient_pass_certificate": False,
    }


def summarize_historical_prefix_acceptance_table(
    order_audits: Sequence[Mapping[str, Any]],
    *,
    include_monotone_exclusions: bool = False,
    milestones: Sequence[int] = (1, 5, 30, 90, 120),
    cohort_name: str = "all",
) -> dict[str, Any]:
    """Aggregate per-order historical audits into an honest acceptance & outer-bound table (#402).

    Strictly separates `unknown_orders` (missing counterfactual evidence or sensor dropouts)
    from `excluded_delivery_failure_orders`, reports prefix-match survival distribution,
    permit compliance, sensor dropouts, and paired same-origin delivery delta bounds
    (`[delta_delivered_min, delta_delivered_max]`) without extrapolating across cohorts.
    """
    audits = list(order_audits)
    n = len(audits)
    if n == 0:
        raise ValueError("order_audits must be non-empty")

    match_dist = {
        f"match_ge_{int(m)}": sum(int(int(r["matched_prefix_length"]) >= int(m)) for r in audits)
        for m in milestones
    }

    inc_lo = inc_hi = cand_lo = cand_hi = win = lose = 0
    exact_cnt = 0
    exact_fail_cnt = 0
    partial_fail_cnt = 0
    mono_r1_cnt = 0
    mono_r2_inc_cnt = 0
    mono_r3_inc_cnt = 0
    verified_deliv_cnt = 0
    excluded_total_cnt = 0
    unknown_diverged_cnt = 0
    unknown_dropout_cnt = 0
    permit_ok_cnt = 0
    permit_viol_cnt = 0
    eval_dropout_orders = 0
    full_no_dropout_orders = 0

    for r in audits:
        lo = int(bool(r["incumbent_verified_delivery"]))
        hi = 1 - int(bool(r["incumbent_verified_failure"]))
        eq = bool(r["exact_full_horizon_match"])
        prefix_excl = bool(r["excluded_by_matched_prefix"])
        ladder = r.get("monotone_dominance_ladder")

        mono_excl = False
        if ladder is not None:
            r1 = ladder.get("rung1_full_actuator_range")
            r2 = ladder.get("rung2_customer_slew_limit")
            r3 = ladder.get("rung3_after_candidate_first_move")
            if r1 is not None and bool(r1.get("excluded")):
                mono_r1_cnt += 1
            if r2 is not None and bool(r2.get("incremental_exclusion_over_rung1")):
                mono_r2_inc_cnt += 1
            if r3 is not None and bool(r3.get("incremental_exclusion_over_rung2")):
                mono_r3_inc_cnt += 1
            if include_monotone_exclusions and bool(ladder.get("any_rung_excluded")):
                mono_excl = True

        blocked = bool(prefix_excl or mono_excl)
        if blocked:
            excluded_total_cnt += 1
            if eq:
                exact_fail_cnt += 1
            elif prefix_excl:
                partial_fail_cnt += 1
        elif bool(r["verified_delivery_on_exact_match"]):
            verified_deliv_cnt += 1
        elif eq:
            unknown_dropout_cnt += 1
        else:
            unknown_diverged_cnt += 1

        if eq:
            exact_cnt += 1

        p_ok = r.get("incumbent_satisfies_customer_permit")
        if p_ok is True:
            permit_ok_cnt += 1
        elif p_ok is False:
            permit_viol_cnt += 1

        if int(r["eval_window_missing_points"]) > 0:
            eval_dropout_orders += 1
        if bool(r["full_horizon_no_dropout"]):
            full_no_dropout_orders += 1

        # Paired same-origin outer bounds (preserving exact-match correlation!)
        inc_lo += lo
        inc_hi += hi
        if eq:
            cand_lo += lo
            cand_hi += hi
        elif not blocked:
            cand_hi += 1
            win += 1 - lo
            lose += hi
        else:
            # Blocked candidate cannot deliver; incumbent's upper bound hi is 0 whenever blocked
            # comes from incumbent's own failing logged readings (kept general via `lose += hi`).
            lose += hi

    determinable = excluded_total_cnt + verified_deliv_cnt
    unknown_total = unknown_diverged_cnt + unknown_dropout_cnt
    delta_min = -lose
    delta_max = win
    return {
        "cohort_name": str(cohort_name),
        "include_monotone_exclusions": bool(include_monotone_exclusions),
        "total_orders": n,
        "determinable_orders": determinable,
        "unknown_orders": unknown_total,
        "unknown_diverged_orders": unknown_diverged_cnt,
        "unknown_dropout_or_margin_orders": unknown_dropout_cnt,
        "verified_delivery_orders": verified_deliv_cnt,
        "excluded_delivery_failure_orders": excluded_total_cnt,
        "exact_full_match_orders": exact_cnt,
        "exact_full_match_failures": exact_fail_cnt,
        "matched_prefix_partial_failures": partial_fail_cnt,
        "monotone_rung1_full_range_failures": mono_r1_cnt,
        "monotone_rung2_incremental_slew_failures": mono_r2_inc_cnt,
        "monotone_rung3_incremental_first_move_failures": mono_r3_inc_cnt,
        "matched_prefix_distribution": match_dist,
        "incumbent_permit_compliant_orders": permit_ok_cnt,
        "incumbent_permit_violated_orders": permit_viol_cnt,
        "orders_with_eval_sensor_dropout": eval_dropout_orders,
        "orders_full_horizon_no_dropout": full_no_dropout_orders,
        "incumbent_delivered_lower": inc_lo,
        "incumbent_delivered_upper": inc_hi,
        "candidate_delivered_lower": cand_lo,
        "candidate_delivered_upper": cand_hi,
        "delta_delivered_min": delta_min,
        "delta_delivered_max": delta_max,
        "delta_rate_pct_min": float(100.0 * delta_min / n),
        "delta_rate_pct_max": float(100.0 * delta_max / n),
        "gain_identified": bool(delta_min > 0),
        "next_step_guidance": (
            "isolated_reversible_testbench_required_for_causal_gain"
            if unknown_total > 0
            else "cohort_fully_determined_on_identical_inputs"
        ),
        "is_sufficient_pass_certificate": False,
    }


__all__ = [
    "ActuatorWriteEvent",
    "DiscreteWritePanelSpec",
    "HandbackContract",
    "SupervisoryTickContext",
    "TimedDeliveryOrder",
    "WindowTravelPolicy",
    "audit_discrete_write_panel_order",
    "audit_historical_prefix_order",
    "audit_shadow_handoff_windows",
    "check_monotone_counterfactual_exclusion",
    "check_pi_handback_necessary_envelope",
    "check_timed_delivery_opposite_side_conflict",
    "check_velocity_pi_clipped_multistep_envelope",
    "compare_flow_loop_three_way",
    "preview_missing_target_history_sensitivity",
    "preview_scale_and_unit_sensitivity",
    "quantize_panel_command",
    "quote_windowed_actuator_write",
    "summarize_historical_prefix_acceptance_table",
    "validate_timed_delivery_contract",
]
