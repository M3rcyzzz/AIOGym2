"""§3.8 Standardized Action-Mode & Valve-Pathology Diagnostic Engine (`aio.valve_audit`).

Implements AIO Constitution §3.8 (Control-Output Pattern & Physical-Behavior Review Law) and §4
(Unified 0-100 Benchmark Scoring Mandate) in a single self-contained, zero-bloat module:

  - **Mode A (`audit_eval_json`, `compare_eval_audits`)**:
    Parses saved evaluation JSON artifacts (`eval_full_720_*.json` wrappers, direct
    `aio-dev-720-diag/1.0` reports, `aio-pure-dev-v2/1.0` 9-track reports, §3.8 wired/quiet
    audits, and generic per-unit telemetry JSONs). Always leads with exact per-unit `0-100`
    score (`0 = Hold`, `100 = Causal Oracle`) + `Safety %` + raw `J` alongside valve-effort and
    pathology breakdowns (never raw `J` alone), summarizes per-suite and worst-offender
    pathologies, and supports structured candidate-vs-baseline diffing with Issue #731
    score-vs-J divergence detection.

  - **Mode B (`classify_valve_pathologies`)**:
    Accepts raw closed-loop rollout tensors (PyTorch including BF16/CUDA or NumPy; shapes
    `(B, T, M)` / `(B, T, N)`, with `(T, M)` and `(T,)` convenience expansion) and quantifies
    exact dimensionless rates for 8 industrial APC valve pathologies:
      1. `quiet_chatter`            — MV movement during quiet / deadband windows
      2. `boundary_park`            — actuator stuck at `mv_lo`/`mv_hi` while CV error persists/opposes
      3. `bang_bang_reversal`       — rapid opposite-sign `du` reversals above threshold
      4. `wrong_sign_burst`         — moves pushing OOB CVs outward when `gain_sign` is supplied
      5. `deadband_drift`           — persistent unidirectional DC drift while CVs are cleanly in-band
      6. `saturated_windup`         — `u_cmd` rail overrun or monotonic divergence from stuck/railed `u_act`
      7. `wired_sp_valve_fighting`  — `u_cmd` vs `u_act` anti-phase / phase-lag opposition
      8. `slew_rate_clipping`       — ticks pinned at `|du_cmd| >= 0.95 * slew_max`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

# ==============================================================================
# Schemas, Canonical Pathology Registry, & Thresholds
# ==============================================================================
VALVE_AUDIT_JSON_SCHEMA: str = "aio-valve-audit-json/1.0"
VALVE_AUDIT_TRACE_SCHEMA: str = "aio-valve-audit-trace/1.0"
VALVE_AUDIT_COMPARE_SCHEMA: str = "aio-valve-audit-compare/1.0"

PATHOLOGY_NAMES: tuple[str, ...] = (
    "quiet_chatter",
    "boundary_park",
    "bang_bang_reversal",
    "wrong_sign_burst",
    "deadband_drift",
    "saturated_windup",
    "wired_sp_valve_fighting",
    "slew_rate_clipping",
)

ArrayLike = Any  # torch.Tensor | np.ndarray | Sequence | float


@dataclass(frozen=True)
class PathologyThresholds:
    """Dimensionless, scale-invariant thresholds for Mode B trace & Mode A JSON audits."""

    # Mode B (trace tensor classifier)
    in_band_eps: float = 1e-6
    quiet_move_eps: float = 0.02           # |du_cmd| / slew_max to count as moving while quiet
    rail_tol: float = 0.01                 # fraction of (mv_hi - mv_lo) counted as pinned at rail
    reversal_move_eps: float = 0.05        # |du_cmd| / slew_max on both sides of a sign flip
    wrong_sign_move_eps: float = 0.02      # |du_cmd| / slew_max for significant wrong-sign push
    wrong_sign_early_ticks: int = 32       # transient OOB window for early wrong-sign readout
    drift_move_eps: float = 0.01           # |du_cmd| / slew_max to count as drifting in deadband
    windup_rail_eps: float = 1e-3          # fraction of mv_span overrun outside [mv_lo, mv_hi]
    windup_gap_slew: float = 1.0           # |u_cmd - u_act| / slew_max at rail -> windup
    windup_stuck_act_eps: float = 0.02     # |du_act| / slew_max below which actuator is stuck
    windup_stuck_gap_slew: float = 1.5     # |u_cmd - u_act| / slew_max while stuck & diverging
    windup_stuck_gap_span: float = 0.05    # |u_cmd - u_act| / mv_span floor while stuck & diverging
    fight_cmd_eps: float = 0.05            # |du_cmd| / slew_max for wired SP/valve combat
    fight_act_eps: float = 0.02            # |du_act| / slew_max for wired SP/valve combat
    slew_clip_frac: float = 0.95           # |du_cmd| >= 0.95 * slew_max -> slew clipping
    trace_flag_rate: float = 0.05          # rate >= 5% raises a pathology warning flag

    # Mode A (JSON eval artifact unit tagging)
    json_quiet_ib_ko_thresh: float = 99.9999
    json_quiet_tv_warn: float = 0.015
    json_quiet_chatter_warn: float = 0.05
    json_boundary_park_pct_warn: float = 2.0
    json_mv_sat_pct_warn: float = 5.0
    json_high_tv_warn: float = 0.10
    json_wired_combat_pct_warn: float = 2.0
    json_wired_tv_gap_ratio_warn: float = 0.25
    json_wired_tv_min_motion: float = 0.02


DEFAULT_THRESHOLDS: PathologyThresholds = PathologyThresholds()


# ==============================================================================
# Strict RFC-8259 Sanitization & Small Numeric Utilities
# ==============================================================================
def _clean_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return 0.0 if f == 0.0 else f


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    c = _clean_float(val)
    if c is None:
        return None
    r = round(c, digits)
    return 0.0 if r == 0.0 else r


def _mean_finite(vals: Sequence[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if not math.isfinite(f) else (0.0 if f == 0.0 else f)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return str(obj)


def dumps_strict_json(obj: Any, *, indent: Optional[int] = 2) -> str:
    """Serialize any audit dict to strict RFC-8259 JSON (`allow_nan=False`)."""
    clean = _sanitize_json(obj)
    return json.dumps(clean, indent=indent, allow_nan=False)


def _to_numpy_f64(x: ArrayLike) -> np.ndarray:
    """Convert PyTorch tensor (incl. BF16/CUDA/MPS), NumPy array, or sequence to float64 ndarray."""
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        # Handle torch.Tensor without requiring top-level torch import
        t = x.detach().cpu()
        if hasattr(t, "double"):
            t = t.double()
        return np.asarray(t.numpy(), dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


def _to_numpy_bool(x: ArrayLike) -> np.ndarray:
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        t = x.detach().cpu()
        if hasattr(t, "bool"):
            t = t.bool()
        return np.asarray(t.numpy(), dtype=bool)
    return np.asarray(x, dtype=bool)


def _as_3d_trace(arr: np.ndarray, name: str) -> np.ndarray:
    """Normalize trace array to canonical 3D `(B, T, C)` shape."""
    if arr.ndim == 1:
        return arr[None, :, None]
    if arr.ndim == 2:
        return arr[None, :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"{name} must have 1, 2, or 3 dimensions (T,), (T, C), or (B, T, C); got shape {arr.shape}")


def _broadcast_param(arr: np.ndarray, target_shape: tuple[int, int, int], name: str) -> np.ndarray:
    """Broadcast scalar / `(C,)` / `(B, C)` / `(T, C)` / `(B, T, C)` parameter to `(B, T, C)`."""
    B, T, C = target_shape
    if arr.ndim == 0:
        return np.broadcast_to(arr.reshape(1, 1, 1), target_shape).copy()
    if arr.ndim == 1:
        if arr.shape[0] == C:
            return np.broadcast_to(arr.reshape(1, 1, C), target_shape).copy()
        if arr.shape[0] == 1:
            return np.broadcast_to(arr.reshape(1, 1, 1), target_shape).copy()
    if arr.ndim == 2:
        if arr.shape == (B, C):
            return np.broadcast_to(arr[:, None, :], target_shape).copy()
        if arr.shape == (T, C):
            return np.broadcast_to(arr[None, :, :], target_shape).copy()
        if arr.shape == (B, 1):
            return np.broadcast_to(arr[:, None, :], target_shape).copy()
        if arr.shape == (1, C):
            return np.broadcast_to(arr[:, None, :], target_shape).copy()
    if arr.ndim == 3:
        return np.broadcast_to(arr, target_shape).copy()
    raise ValueError(f"Cannot broadcast {name} with shape {arr.shape} to {target_shape}")


def _broadcast_quiet_mask(arr: np.ndarray, B: int, T: int) -> np.ndarray:
    if arr.ndim == 0:
        return np.broadcast_to(arr.reshape(1, 1), (B, T)).copy()
    if arr.ndim == 1:
        if arr.shape[0] == T:
            return np.broadcast_to(arr.reshape(1, T), (B, T)).copy()
        if arr.shape[0] == B:
            return np.broadcast_to(arr.reshape(B, 1), (B, T)).copy()
    if arr.ndim == 2:
        return np.broadcast_to(arr, (B, T)).copy()
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.broadcast_to(arr[:, :, 0], (B, T)).copy()
    raise ValueError(f"Cannot broadcast quiet_mask with shape {arr.shape} to ({B}, {T})")


def _broadcast_gain_sign(raw: ArrayLike, B: int, N: int, M: int) -> np.ndarray:
    """Normalize optional `gain_sign` to `(B, N, M)` in `{-1.0, 0.0, +1.0}`."""
    g = np.sign(np.nan_to_num(_to_numpy_f64(raw), nan=0.0, posinf=1.0, neginf=-1.0))
    if g.ndim == 0:
        if N == M:
            eye = np.eye(N, M, dtype=np.float64)[None, :, :]
            return np.broadcast_to(eye * float(g), (B, N, M)).copy()
        return np.full((B, N, M), float(g), dtype=np.float64)
    if g.ndim == 1:
        if g.shape[0] == M and N == 1:
            return np.broadcast_to(g.reshape(1, 1, M), (B, 1, M)).copy()
        if g.shape[0] == M and N == M:
            diag = np.diag(g)[None, :, :]
            return np.broadcast_to(diag, (B, N, M)).copy()
        if g.shape[0] == N and M == 1:
            return np.broadcast_to(g.reshape(1, N, 1), (B, N, 1)).copy()
    if g.ndim == 2:
        if g.shape == (N, M):
            return np.broadcast_to(g[None, :, :], (B, N, M)).copy()
        if g.shape == (B, M) and N == 1:
            return g[:, None, :].copy()
        if g.shape == (B, M) and N == M:
            out = np.zeros((B, N, M), dtype=np.float64)
            idx = np.arange(M)
            out[:, idx, idx] = g
            return out
    if g.ndim == 3:
        return np.broadcast_to(g, (B, N, M)).copy()
    raise ValueError(f"Cannot broadcast gain_sign with shape {g.shape} to ({B}, {N}, {M})")


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0.0 else 0.0


# ==============================================================================
# Mode B: Raw Rollout Trace Tensor Pathology Classifier (8 APC Pathologies)
# ==============================================================================
def _compute_deadband_drift_per_unit(
    du_cmd_norm: np.ndarray,
    ib_step_mask: np.ndarray,
    drift_move_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-unit `(drift_rate, dc_coherence, net_drift_slew)` over contiguous in-band segments.

    For each `(b, m)` and each contiguous in-band segment of length `>= 2`:
      - `seg_travel = sum(|du_norm|)`
      - `seg_net    = |sum(du_norm)|`
      - `seg_moving = count(|du_norm| > drift_move_eps)`
      - `drift_contribution = (seg_net / seg_travel) * seg_moving`
    This cleanly separates persistent unidirectional DC drift (`~1.0`) from zero-mean
    symmetric chatter (`~0.0`) and steady hold (`0.0`), without opposite-sign segments
    cancelling each other across separated quiet windows.
    """
    B, Tm1, M = du_cmd_norm.shape
    drift_unit = np.zeros(B, dtype=np.float64)
    coherence_unit = np.zeros(B, dtype=np.float64)
    net_slew_unit = np.zeros(B, dtype=np.float64)

    if Tm1 < 2:
        return drift_unit, coherence_unit, net_slew_unit

    for b in range(B):
        num_b = 0.0
        den_b = 0.0
        coh_num_b = 0.0
        coh_den_b = 0.0
        net_sum_b = 0.0
        n_mv_active_b = 0

        for m in range(M):
            mask_m = ib_step_mask[b, :, m]
            if not np.any(mask_m):
                continue
            n_mv_active_b += 1
            du_m = du_cmd_norm[b, :, m]
            # Locate contiguous True runs [start, end)
            padded = np.concatenate(([False], mask_m, [False]))
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            starts = edges[0::2]
            ends = edges[1::2]
            for s, e in zip(starts, ends):
                seg_len = int(e - s)
                if seg_len < 2:
                    continue
                seg = du_m[s:e]
                seg_abs = np.abs(seg)
                seg_travel = float(seg_abs.sum())
                seg_net = float(abs(seg.sum()))
                seg_moving = float((seg_abs > drift_move_eps).sum())
                if seg_travel > 1e-12:
                    coh = seg_net / seg_travel
                    num_b += coh * seg_moving
                    coh_num_b += seg_net
                    coh_den_b += seg_travel
                net_sum_b += seg_net
                den_b += float(seg_len)

        drift_unit[b] = _safe_ratio(num_b, den_b)
        coherence_unit[b] = _safe_ratio(coh_num_b, coh_den_b)
        net_slew_unit[b] = _safe_ratio(net_sum_b, float(max(n_mv_active_b, 1)))

    return drift_unit, coherence_unit, net_slew_unit


def classify_valve_pathologies(
    u_cmd: ArrayLike,
    u_act: ArrayLike,
    y: ArrayLike,
    sp: ArrayLike,
    cv_lo: ArrayLike,
    cv_hi: ArrayLike,
    mv_lo: ArrayLike,
    mv_hi: ArrayLike,
    slew_max: ArrayLike,
    quiet_mask: Optional[ArrayLike] = None,
    *,
    gain_sign: Optional[ArrayLike] = None,
    cv_mask: Optional[ArrayLike] = None,
    mv_mask: Optional[ArrayLike] = None,
    thresholds: Optional[PathologyThresholds] = None,
) -> dict[str, Any]:
    """Classify quantitative rates of 8 industrial APC valve pathologies from rollout traces.

    Args:
        u_cmd: Commanded MV positions/setpoints, shape `(B, T, M)` (or `(T, M)` / `(T,)`).
        u_act: Actual/achieved MV positions, shape `(B, T, M)` (or `(T, M)` / `(T,)`).
        y: Controlled variable (CV) measurements, shape `(B, T, N)` (or `(T, N)` / `(T,)`).
        sp: CV setpoints/targets, shape `(B, T, N)` (or `(T, N)` / `(T,)`).
        cv_lo, cv_hi: CV lower/upper operating band bounds, broadcastable to `(B, T, N)`.
        mv_lo, mv_hi: MV lower/upper operating limits, broadcastable to `(B, T, M)`.
        slew_max: MV per-tick slew-rate limits, broadcastable to `(B, T, M)`.
        quiet_mask: Optional boolean mask broadcastable to `(B, T)` marking quiet windows.
            When `None`, defaults to ticks where all active CVs lie inside `[cv_lo, cv_hi]`.
        gain_sign: Optional steady-state gain sign matrix/vector (`(B, N, M)`, `(N, M)`,
            `(B, M)`, `(M,)`, or scalar). Enables exact `wrong_sign_burst` detection and
            distinguishes opposing vs. helpful rail saturation in `boundary_park`. When `None`,
            `wrong_sign_burst` is reported honestly as `None`.
        cv_mask: Optional active CV mask broadcastable to `(B, T, N)`.
        mv_mask: Optional active MV mask broadcastable to `(B, T, M)`.
        thresholds: Optional `PathologyThresholds` override.

    Returns:
        Strict RFC-8259-serializable dict (`schema = "aio-valve-audit-trace/1.0"`) containing:
        `shape`, `rates` (the 8 canonical pathologies), `summary_stats`, `flags`, and `per_unit`.
    """
    cfg = thresholds or DEFAULT_THRESHOLDS

    u_cmd_a = _as_3d_trace(_to_numpy_f64(u_cmd), "u_cmd")
    u_act_a = _as_3d_trace(_to_numpy_f64(u_act), "u_act")
    y_a = _as_3d_trace(_to_numpy_f64(y), "y")
    sp_a = _as_3d_trace(_to_numpy_f64(sp), "sp")

    if u_cmd_a.shape != u_act_a.shape:
        raise ValueError(f"u_cmd shape {u_cmd_a.shape} != u_act shape {u_act_a.shape}")
    if y_a.shape != sp_a.shape:
        raise ValueError(f"y shape {y_a.shape} != sp shape {sp_a.shape}")
    if u_cmd_a.shape[:2] != y_a.shape[:2]:
        raise ValueError(f"Batch/time mismatch: u_cmd {u_cmd_a.shape[:2]} vs y {y_a.shape[:2]}")

    B, T, M = u_cmd_a.shape
    N = y_a.shape[2]
    if B <= 0 or T <= 0 or M <= 0 or N <= 0:
        raise ValueError(f"All trace dimensions must be positive; got B={B}, T={T}, N={N}, M={M}")

    cv_lo_a = _broadcast_param(_to_numpy_f64(cv_lo), (B, T, N), "cv_lo")
    cv_hi_a = _broadcast_param(_to_numpy_f64(cv_hi), (B, T, N), "cv_hi")
    mv_lo_a = _broadcast_param(_to_numpy_f64(mv_lo), (B, T, M), "mv_lo")
    mv_hi_a = _broadcast_param(_to_numpy_f64(mv_hi), (B, T, M), "mv_hi")
    slew_a = _broadcast_param(_to_numpy_f64(slew_max), (B, T, M), "slew_max")

    cv_m = (
        _broadcast_param(_to_numpy_bool(cv_mask), (B, T, N), "cv_mask")
        if cv_mask is not None
        else np.ones((B, T, N), dtype=bool)
    )
    mv_m = (
        _broadcast_param(_to_numpy_bool(mv_mask), (B, T, M), "mv_mask")
        if mv_mask is not None
        else np.ones((B, T, M), dtype=bool)
    )

    # Guard non-finite trace entries without crashing
    u_cmd_a = np.nan_to_num(u_cmd_a, nan=0.0, posinf=0.0, neginf=0.0)
    u_act_a = np.nan_to_num(u_act_a, nan=0.0, posinf=0.0, neginf=0.0)
    y_a = np.nan_to_num(y_a, nan=0.0, posinf=0.0, neginf=0.0)
    sp_a = np.nan_to_num(sp_a, nan=0.0, posinf=0.0, neginf=0.0)

    slew_safe = np.maximum(np.abs(slew_a), 1e-9)
    mv_span = np.maximum(mv_hi_a - mv_lo_a, 1e-9)
    cv_width = np.maximum(cv_hi_a - cv_lo_a, 0.0)
    cv_scale = np.where(cv_width > 1e-9, 0.5 * cv_width, np.maximum(np.abs(sp_a), 1.0))

    viol_hi = np.maximum(y_a - cv_hi_a, 0.0) * cv_m
    viol_lo = np.maximum(cv_lo_a - y_a, 0.0) * cv_m
    cv_err_signed = viol_hi - viol_lo  # >0 above hi, <0 below lo, 0 in-band
    cv_viol = viol_hi + viol_lo
    cv_viol_norm = (cv_viol / cv_scale) * cv_m
    e_norm = (cv_err_signed / cv_scale) * cv_m

    cv_in_band = (~cv_m) | (cv_viol <= cfg.in_band_eps * cv_scale)
    all_cv_in_band = np.all(cv_in_band, axis=-1)  # (B, T)
    any_cv_oob = ~all_cv_in_band                  # (B, T)

    q_mask = (
        _broadcast_quiet_mask(_to_numpy_bool(quiet_mask), B, T)
        if quiet_mask is not None
        else all_cv_in_band
    )

    g_sign: Optional[np.ndarray] = (
        _broadcast_gain_sign(gain_sign, B, N, M) if gain_sign is not None else None
    )

    # First-order step increments (B, T-1, M)
    if T >= 2:
        du_cmd = u_cmd_a[:, 1:, :] - u_cmd_a[:, :-1, :]
        du_act = u_act_a[:, 1:, :] - u_act_a[:, :-1, :]
        slew_step = slew_safe[:, 1:, :]
        du_cmd_norm = du_cmd / slew_step
        du_act_norm = du_act / slew_step
        mv_step_m = mv_m[:, 1:, :] & mv_m[:, :-1, :]
    else:
        du_cmd = np.zeros((B, 0, M), dtype=np.float64)
        du_act = np.zeros((B, 0, M), dtype=np.float64)
        du_cmd_norm = np.zeros((B, 0, M), dtype=np.float64)
        du_act_norm = np.zeros((B, 0, M), dtype=np.float64)
        mv_step_m = np.zeros((B, 0, M), dtype=bool)

    # 1. quiet_chatter: unnecessary MV movement during quiet windows
    if T >= 2:
        q_step_m = mv_step_m & q_mask[:, 1:, None]
        q_hit = q_step_m & (np.abs(du_cmd_norm) > cfg.quiet_move_eps)
        quiet_chatter_u = np.array(
            [_safe_ratio(float(q_hit[b].sum()), float(q_step_m[b].sum())) for b in range(B)],
            dtype=np.float64,
        )
        quiet_chatter_tv_u = np.array(
            [
                _safe_ratio(float(np.abs(du_cmd_norm[b])[q_step_m[b]].sum()), float(q_step_m[b].sum()))
                for b in range(B)
            ],
            dtype=np.float64,
        )
        quiet_chatter_rate = _safe_ratio(float(q_hit.sum()), float(q_step_m.sum()))
        quiet_chatter_tv = _safe_ratio(
            float(np.abs(du_cmd_norm)[q_step_m].sum()), float(q_step_m.sum())
        )
    else:
        quiet_chatter_u = np.zeros(B, dtype=np.float64)
        quiet_chatter_tv_u = np.zeros(B, dtype=np.float64)
        quiet_chatter_rate = 0.0
        quiet_chatter_tv = 0.0

    # 2. boundary_park: actuator stuck at mv_lo or mv_hi while CV error persists (or opposes if gain_sign given)
    at_lo = u_act_a <= mv_lo_a + cfg.rail_tol * mv_span
    at_hi = u_act_a >= mv_hi_a - cfg.rail_tol * mv_span
    at_rail = at_lo | at_hi
    park_any_err = mv_m & at_rail & any_cv_oob[:, :, None]

    if g_sign is not None:
        rail_dir = np.where(at_hi, 1.0, np.where(at_lo, -1.0, 0.0))
        opp_score = np.einsum("btn,bnm->btm", e_norm, g_sign) * rail_dir
        has_coupled = np.any(np.abs(g_sign) > 0.0, axis=1)[:, None, :]  # (B, 1, M)
        park_hit = mv_m & at_rail & np.where(has_coupled, opp_score > 0.0, any_cv_oob[:, :, None])
    else:
        park_hit = park_any_err

    boundary_park_u = np.array(
        [_safe_ratio(float(park_hit[b].sum()), float(mv_m[b].sum())) for b in range(B)],
        dtype=np.float64,
    )
    boundary_park_rate = _safe_ratio(float(park_hit.sum()), float(mv_m.sum()))
    boundary_park_any_err_rate = _safe_ratio(float(park_any_err.sum()), float(mv_m.sum()))
    rail_occupancy_rate = _safe_ratio(float((mv_m & at_rail).sum()), float(mv_m.sum()))

    # 3. bang_bang_reversal: rapid consecutive opposite-sign du_cmd flips above threshold
    if T >= 3:
        du_prev = du_cmd_norm[:, :-1, :]
        du_curr = du_cmd_norm[:, 1:, :]
        pair_m = mv_step_m[:, 1:, :] & mv_step_m[:, :-1, :]
        sig_prev = np.abs(du_prev) >= cfg.reversal_move_eps
        sig_curr = np.abs(du_curr) >= cfg.reversal_move_eps
        flip_hit = pair_m & (du_prev * du_curr < 0.0) & sig_prev & sig_curr
        moving_pair = pair_m & sig_curr
        bang_bang_u = np.array(
            [_safe_ratio(float(flip_hit[b].sum()), float(pair_m[b].sum())) for b in range(B)],
            dtype=np.float64,
        )
        bang_bang_rate = _safe_ratio(float(flip_hit.sum()), float(pair_m.sum()))
        reversal_among_moves_rate = _safe_ratio(float(flip_hit.sum()), float(moving_pair.sum()))
    else:
        bang_bang_u = np.zeros(B, dtype=np.float64)
        bang_bang_rate = 0.0
        reversal_among_moves_rate = 0.0

    # 4. wrong_sign_burst: moves pushing out-of-band CVs further from band (when gain_sign provided)
    wrong_sign_u: Optional[np.ndarray]
    wrong_sign_rate: Optional[float]
    wrong_sign_early_rate: Optional[float]
    if g_sign is not None:
        if T >= 2:
            e_step = e_norm[:, 1:, :]  # (B, T-1, N) aligned causally with du_cmd[t] = u_cmd[t] - u_cmd[t-1]
            coupled_oob = np.einsum(
                "btn,bnm->btm", (np.abs(e_step) > 0.0).astype(np.float64), np.abs(g_sign)
            ) > 0.0
            push = np.einsum("btn,bnm->btm", e_step, g_sign) * du_cmd_norm
            ws_denom = mv_step_m & coupled_oob
            ws_hit = ws_denom & (np.abs(du_cmd_norm) > cfg.wrong_sign_move_eps) & (push > 0.0)

            wrong_sign_u = np.array(
                [_safe_ratio(float(ws_hit[b].sum()), float(ws_denom[b].sum())) for b in range(B)],
                dtype=np.float64,
            )
            wrong_sign_rate = _safe_ratio(float(ws_hit.sum()), float(ws_denom.sum()))

            # Transient / early OOB burst metric (first `wrong_sign_early_ticks` OOB ticks per unit)
            early_num = 0.0
            early_den = 0.0
            for b in range(B):
                oob_t = np.flatnonzero(np.any(ws_denom[b], axis=-1))
                if oob_t.size == 0:
                    continue
                sel = oob_t[: cfg.wrong_sign_early_ticks]
                early_num += float(ws_hit[b, sel, :].sum())
                early_den += float(ws_denom[b, sel, :].sum())
            wrong_sign_early_rate = _safe_ratio(early_num, early_den)
        else:
            wrong_sign_u = np.zeros(B, dtype=np.float64)
            wrong_sign_rate = 0.0
            wrong_sign_early_rate = 0.0
    else:
        wrong_sign_u = None
        wrong_sign_rate = None
        wrong_sign_early_rate = None

    # 5. deadband_drift: persistent unidirectional DC drift while CVs are cleanly in-band
    if T >= 2:
        ib_step_m = mv_step_m & all_cv_in_band[:, 1:, None] & all_cv_in_band[:, :-1, None]
        deadband_drift_u, dc_coh_u, net_drift_slew_u = _compute_deadband_drift_per_unit(
            du_cmd_norm, ib_step_m, cfg.drift_move_eps
        )
        deadband_drift_rate = float(np.mean(deadband_drift_u))
        deadband_dc_coherence = float(np.mean(dc_coh_u))
        deadband_net_drift_slew = float(np.mean(net_drift_slew_u))
    else:
        deadband_drift_u = np.zeros(B, dtype=np.float64)
        deadband_drift_rate = 0.0
        deadband_dc_coherence = 0.0
        deadband_net_drift_slew = 0.0

    # 6. saturated_windup: u_cmd rail overrun, railed divergence, or monotonic divergence while u_act stuck
    cmd_act_diff = u_cmd_a - u_act_a
    abs_cmd_act = np.abs(cmd_act_diff)
    over_rail = (u_cmd_a > mv_hi_a + cfg.windup_rail_eps * mv_span) | (
        u_cmd_a < mv_lo_a - cfg.windup_rail_eps * mv_span
    )
    rail_gap = at_rail & (abs_cmd_act > cfg.windup_gap_slew * slew_safe)
    stuck_div = np.zeros((B, T, M), dtype=bool)
    if T >= 2:
        act_immobile = np.abs(du_act_norm) < cfg.windup_stuck_act_eps
        cmd_moving_away = (cmd_act_diff[:, 1:, :] * du_cmd > 0.0) & (
            np.abs(du_cmd_norm) > cfg.quiet_move_eps
        )
        large_gap = abs_cmd_act[:, 1:, :] > np.maximum(
            cfg.windup_stuck_gap_slew * slew_safe[:, 1:, :],
            cfg.windup_stuck_gap_span * mv_span[:, 1:, :],
        )
        push_out_at_rail = (at_hi[:, 1:, :] & (du_cmd_norm > cfg.quiet_move_eps)) | (
            at_lo[:, 1:, :] & (du_cmd_norm < -cfg.quiet_move_eps)
        )
        stuck_div[:, 1:, :] = (act_immobile & cmd_moving_away & large_gap) | push_out_at_rail
    windup_hit = mv_m & (over_rail | rail_gap | stuck_div)
    saturated_windup_u = np.array(
        [_safe_ratio(float(windup_hit[b].sum()), float(mv_m[b].sum())) for b in range(B)],
        dtype=np.float64,
    )
    saturated_windup_rate = _safe_ratio(float(windup_hit.sum()), float(mv_m.sum()))

    # 7. wired_sp_valve_fighting: u_cmd vs u_act anti-phase / phase-lag opposite-sign motion
    if T >= 2:
        both_moving = (
            mv_step_m
            & (np.abs(du_cmd_norm) >= cfg.fight_cmd_eps)
            & (np.abs(du_act_norm) >= cfg.fight_act_eps)
        )
        fight_hit = both_moving & (du_cmd_norm * du_act_norm < 0.0)
        wired_fight_u = np.array(
            [_safe_ratio(float(fight_hit[b].sum()), float(mv_step_m[b].sum())) for b in range(B)],
            dtype=np.float64,
        )
        wired_fight_rate = _safe_ratio(float(fight_hit.sum()), float(mv_step_m.sum()))
        fight_among_active_rate = _safe_ratio(float(fight_hit.sum()), float(both_moving.sum()))

        # Pearson correlation of du_cmd_norm vs du_act_norm on active transitions
        xc = du_cmd_norm[mv_step_m]
        xa = du_act_norm[mv_step_m]
        if xc.size >= 2 and float(np.std(xc)) > 1e-12 and float(np.std(xa)) > 1e-12:
            cmd_act_corr: Optional[float] = float(np.corrcoef(xc, xa)[0, 1])
        else:
            cmd_act_corr = None
    else:
        wired_fight_u = np.zeros(B, dtype=np.float64)
        wired_fight_rate = 0.0
        fight_among_active_rate = 0.0
        cmd_act_corr = None

    # 8. slew_rate_clipping: fraction of ticks pinned at |du_cmd| >= 0.95 * slew_max
    if T >= 2:
        slew_hit = mv_step_m & (np.abs(du_cmd_norm) >= cfg.slew_clip_frac)
        act_slew_hit = mv_step_m & (np.abs(du_act_norm) >= cfg.slew_clip_frac)
        slew_clip_u = np.array(
            [_safe_ratio(float(slew_hit[b].sum()), float(mv_step_m[b].sum())) for b in range(B)],
            dtype=np.float64,
        )
        slew_clip_rate = _safe_ratio(float(slew_hit.sum()), float(mv_step_m.sum()))
        act_slew_clip_rate = _safe_ratio(float(act_slew_hit.sum()), float(mv_step_m.sum()))
    else:
        slew_clip_u = np.zeros(B, dtype=np.float64)
        slew_clip_rate = 0.0
        act_slew_clip_rate = 0.0

    # Summary physical telemetry
    tv_cmd = _safe_ratio(float(np.abs(du_cmd_norm)[mv_step_m].sum()), float(mv_step_m.sum())) if T >= 2 else 0.0
    tv_act = _safe_ratio(float(np.abs(du_act_norm)[mv_step_m].sum()), float(mv_step_m.sum())) if T >= 2 else 0.0
    in_band_pct = 100.0 * _safe_ratio(float((cv_m & cv_in_band).sum()), float(cv_m.sum()))
    max_cv_viol_norm = float(cv_viol_norm.max()) if cv_viol_norm.size else 0.0
    cmd_act_rms_gap_slew = (
        float(np.sqrt(np.mean(np.square((abs_cmd_act / slew_safe)[mv_m]))))
        if bool(mv_m.any())
        else 0.0
    )

    rates: dict[str, Optional[float]] = {
        "quiet_chatter": _round_opt(quiet_chatter_rate, 6),
        "boundary_park": _round_opt(boundary_park_rate, 6),
        "bang_bang_reversal": _round_opt(bang_bang_rate, 6),
        "wrong_sign_burst": _round_opt(wrong_sign_rate, 6),
        "deadband_drift": _round_opt(deadband_drift_rate, 6),
        "saturated_windup": _round_opt(saturated_windup_rate, 6),
        "wired_sp_valve_fighting": _round_opt(wired_fight_rate, 6),
        "slew_rate_clipping": _round_opt(slew_clip_rate, 6),
    }

    flags = [
        name
        for name in PATHOLOGY_NAMES
        if rates[name] is not None and float(rates[name]) >= cfg.trace_flag_rate
    ]

    per_unit: list[dict[str, Any]] = []
    for b in range(B):
        u_rates: dict[str, Optional[float]] = {
            "quiet_chatter": _round_opt(float(quiet_chatter_u[b]), 6),
            "boundary_park": _round_opt(float(boundary_park_u[b]), 6),
            "bang_bang_reversal": _round_opt(float(bang_bang_u[b]), 6),
            "wrong_sign_burst": (
                _round_opt(float(wrong_sign_u[b]), 6) if wrong_sign_u is not None else None
            ),
            "deadband_drift": _round_opt(float(deadband_drift_u[b]), 6),
            "saturated_windup": _round_opt(float(saturated_windup_u[b]), 6),
            "wired_sp_valve_fighting": _round_opt(float(wired_fight_u[b]), 6),
            "slew_rate_clipping": _round_opt(float(slew_clip_u[b]), 6),
        }
        u_flags = [
            name
            for name in PATHOLOGY_NAMES
            if u_rates[name] is not None and float(u_rates[name]) >= cfg.trace_flag_rate
        ]
        avail_vals = [float(v) for v in u_rates.values() if v is not None]
        severity = float(sum(avail_vals) / len(avail_vals)) if avail_vals else 0.0
        primary = (
            max(u_flags, key=lambda k: float(u_rates[k] or 0.0))
            if u_flags
            else "clean"
        )
        u_ib = 100.0 * _safe_ratio(float((cv_m[b] & cv_in_band[b]).sum()), float(cv_m[b].sum()))
        u_tv = (
            _safe_ratio(float(np.abs(du_cmd_norm[b])[mv_step_m[b]].sum()), float(mv_step_m[b].sum()))
            if T >= 2
            else 0.0
        )
        per_unit.append(
            {
                "unit_idx": int(b),
                "rates": u_rates,
                "severity_score": _round_opt(severity, 6),
                "primary_pathology": primary,
                "flags": u_flags,
                "in_band_pct": _round_opt(u_ib, 2),
                "tv_cmd": _round_opt(u_tv, 5),
                "quiet_chatter_tv": _round_opt(float(quiet_chatter_tv_u[b]), 5),
                "max_cv_viol_norm": _round_opt(float(cv_viol_norm[b].max()), 4),
            }
        )

    return {
        "schema": VALVE_AUDIT_TRACE_SCHEMA,
        "shape": {"batch": int(B), "steps": int(T), "n_cv": int(N), "n_mv": int(M)},
        "gain_sign_provided": bool(g_sign is not None),
        "quiet_mask_explicit": bool(quiet_mask is not None),
        "rates": rates,
        "flags": flags,
        "summary_stats": {
            "tv_cmd": _round_opt(tv_cmd, 5),
            "tv_act": _round_opt(tv_act, 5),
            "quiet_chatter_tv": _round_opt(quiet_chatter_tv, 5),
            "quiet_tick_frac": _round_opt(float(np.mean(q_mask)), 4),
            "in_band_pct": _round_opt(in_band_pct, 2),
            "max_cv_viol_norm": _round_opt(max_cv_viol_norm, 4),
            "rail_occupancy_rate": _round_opt(rail_occupancy_rate, 6),
            "boundary_park_any_err": _round_opt(boundary_park_any_err_rate, 6),
            "reversal_among_moves_rate": _round_opt(reversal_among_moves_rate, 6),
            "wrong_sign_early_rate": _round_opt(wrong_sign_early_rate, 6),
            "deadband_dc_coherence": _round_opt(deadband_dc_coherence, 6),
            "deadband_net_drift_slew": _round_opt(deadband_net_drift_slew, 5),
            "cmd_act_rms_gap_slew": _round_opt(cmd_act_rms_gap_slew, 5),
            "cmd_act_corr": _round_opt(cmd_act_corr, 4),
            "fighting_among_active_moves_rate": _round_opt(fight_among_active_rate, 6),
            "act_slew_clipping": _round_opt(act_slew_clip_rate, 6),
        },
        "thresholds": asdict(cfg),
        "per_unit": per_unit,
    }


# ==============================================================================
# Mode A: Eval JSON Artifact Audit (dev_720, dev_v2, §3.8, & flat telemetry)
# ==============================================================================
def _load_json_source(
    source: Union[str, Path, Mapping[str, Any]],
    label: Optional[str] = None,
) -> tuple[dict[str, Any], str]:
    if isinstance(source, (str, Path)):
        p = Path(source).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Eval JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {p}, got {type(data).__name__}")
        return data, (label or p.stem)
    if isinstance(source, Mapping):
        return dict(source), (label or "eval_report")
    raise TypeError(f"Expected path or mapping, got {type(source).__name__}")


def _extract_pct(d: Mapping[str, Any], pct_keys: Sequence[str], frac_keys: Sequence[str]) -> Optional[float]:
    for k in pct_keys:
        if k in d and d[k] is not None:
            v = _clean_float(d[k])
            if v is not None:
                return v
    for k in frac_keys:
        if k in d and d[k] is not None:
            v = _clean_float(d[k])
            if v is not None:
                return v * 100.0 if 0.0 <= v <= 1.0 else v
    return None


def _extract_first_float(d: Mapping[str, Any], keys: Sequence[str]) -> Optional[float]:
    for k in keys:
        if k in d and d[k] is not None:
            v = _clean_float(d[k])
            if v is not None:
                return v
    return None


def _tag_unit_pathologies(unit: Mapping[str, Any], cfg: PathologyThresholds) -> list[str]:
    tags: list[str] = []
    if not bool(unit.get("safe", True)):
        tags.append("UNSAFE_TRIP")
    if bool(unit.get("quiet_ko", False)):
        tags.append("QUIET_KO")

    qc = _clean_float(unit.get("quiet_chatter"))
    pre32_tv = _clean_float(unit.get("pre32_tv"))
    if (qc is not None and qc >= cfg.json_quiet_chatter_warn) or (
        bool(unit.get("is_quiet_unit", False))
        and pre32_tv is not None
        and pre32_tv >= cfg.json_quiet_tv_warn
    ):
        tags.append("QUIET_CHATTER")

    bp = _clean_float(unit.get("boundary_park_pct"))
    if bp is not None and bp >= cfg.json_boundary_park_pct_warn:
        tags.append("BOUNDARY_PARK")

    ms = _clean_float(unit.get("mv_sat_pct"))
    if ms is not None and ms >= cfg.json_mv_sat_pct_warn:
        tags.append("MV_SAT_CLIP")

    tv = _clean_float(unit.get("tv_mv"))
    if tv is not None and tv >= cfg.json_high_tv_warn:
        tags.append("HIGH_VALVE_TV")

    combat = _clean_float(unit.get("outer_pi_combat_pct"))
    act_tv = _clean_float(unit.get("actuator_tv"))
    wired_gap = False
    if bool(unit.get("wired", False)) and tv is not None and act_tv is not None:
        denom = max(tv, act_tv)
        if denom >= cfg.json_wired_tv_min_motion and abs(tv - act_tv) / denom >= cfg.json_wired_tv_gap_ratio_warn:
            wired_gap = True
    if (combat is not None and combat >= cfg.json_wired_combat_pct_warn) or wired_gap:
        tags.append("WIRED_FIGHT")

    sc = _clean_float(unit.get("score_0_100"))
    if sc is not None and sc < 0.0:
        tags.append("BELOW_HOLD")

    return tags


def _unit_severity_key(u: Mapping[str, Any]) -> tuple[int, float, float, int]:
    """Deterministic worst-offender sort key: unsafe first, then lowest 0-100 score, highest raw J."""
    unsafe_rank = 0 if not bool(u.get("safe", True)) else 1
    sc = _clean_float(u.get("score_0_100"))
    score_key = float(sc) if sc is not None else 1e9
    cost = _clean_float(u.get("op_cost"))
    cost_key = -float(cost) if cost is not None else 0.0
    path_key = -len(u.get("pathologies") or ())
    return (unsafe_rank, score_key, cost_key, path_key)


def _compute_dev720_per_unit_scores(
    losses: Sequence[float],
    sref: Optional[Mapping[str, Any]],
) -> Optional[list[float]]:
    if not isinstance(sref, Mapping):
        return None
    h_losses = sref.get("hold_losses")
    o_losses = sref.get("oracle_losses")
    if (
        not isinstance(h_losses, list)
        or not isinstance(o_losses, list)
        or len(losses) != len(h_losses)
        or len(losses) != len(o_losses)
    ):
        return None
    from aio.m4.dev_diag_720 import DEV_BENCH_SCORE_MAX, DEV_BENCH_SCORE_MIN
    from hflash.bench.scale import compute_tau_floor, per_unit_recovery

    tf = _clean_float(sref.get("tau_floor"))
    if tf is None:
        tf = float(compute_tau_floor(h_losses, o_losses))
    _, shaped, _ = per_unit_recovery(losses, h_losses, o_losses, tau_floor=tf)
    clipped = np.clip(shaped, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)
    return [round(float(v), 4) for v in clipped]


def _extract_dev720_unit_records(
    rep: Mapping[str, Any],
    *,
    refs: Optional[Mapping[str, Any]],
    hold_mask: Optional[Mapping[str, Sequence[bool]]],
    cfg: PathologyThresholds,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract per-suite summaries and normalized per-unit records from an `aio-dev-720-diag/1.0` report."""
    from aio.m4.dev_diag_720 import (
        BLIND_PRIMARY_ARMS,
        _extract_full_window_dict,
        _extract_unit_scored_losses,
        resolve_dev_bench_mode,
        score_dev_report_0_100,
    )

    scored = score_dev_report_0_100(rep, refs=refs)
    cfg_rep = rep.get("config") or {}
    mode_key = resolve_dev_bench_mode(
        steps=int(cfg_rep["steps"]) if cfg_rep.get("steps") is not None else None,
        n_scale=float(cfg_rep["n_scale"]) if cfg_rep.get("n_scale") is not None else None,
    )
    mode_ref = ((refs or {}).get("modes") or {}).get(mode_key) if mode_key else None
    ref_suites = (mode_ref.get("suites") or {}) if isinstance(mode_ref, Mapping) else {}

    suites_map = rep.get("suites") or {}
    sb_scores = scored.get("suite_bench_scores") or {}
    sb_status = scored.get("suite_bench_status") or {}
    sb_safe = scored.get("suite_safe_pct") or {}

    suite_rows: list[dict[str, Any]] = []
    all_units: list[dict[str, Any]] = []

    for sname, sres in suites_map.items():
        if not isinstance(sres, Mapping):
            continue
        s_str = str(sname)
        is_blind = bool(sres.get("kind") == "blind_counterfactual" or "arms" in sres)
        sref = ref_suites.get(s_str) if isinstance(ref_suites, Mapping) else None
        h_mask_s = hold_mask.get(s_str) if isinstance(hold_mask, Mapping) else None
        suite_units: list[dict[str, Any]] = []

        if is_blind:
            arms = sres.get("arms") or {}
            ref_arms = sref.get("arms") if isinstance(sref, Mapping) else {}
            for aname in BLIND_PRIMARY_ARMS:
                ares = arms.get(aname)
                if not isinstance(ares, Mapping):
                    continue
                aref = ref_arms.get(aname) if isinstance(ref_arms, Mapping) else None
                u_losses = _extract_unit_scored_losses(ares)
                u_scores = _compute_dev720_per_unit_scores(u_losses, aref) if u_losses is not None else None
                flbl = ares.get("full_window_label")
                for idx, u in enumerate(ares.get("units") or []):
                    if not isinstance(u, Mapping):
                        continue
                    rec = _normalize_dev720_unit(
                        u,
                        suite=s_str,
                        unit_id=f"{aname}[{u.get('unit_idx', idx)}]",
                        full_label=flbl,
                        wired=bool(ares.get("wired", False)),
                        score_0_100=u_scores[idx] if (u_scores is not None and idx < len(u_scores)) else None,
                        is_quiet_unit=None,
                        cfg=cfg,
                    )
                    suite_units.append(rec)
        else:
            u_losses = _extract_unit_scored_losses(sres)
            u_scores = _compute_dev720_per_unit_scores(u_losses, sref) if u_losses is not None else None
            flbl = sres.get("full_window_label")
            for idx, u in enumerate(sres.get("units") or []):
                if not isinstance(u, Mapping):
                    continue
                is_q = bool(h_mask_s[idx]) if (h_mask_s is not None and idx < len(h_mask_s)) else None
                rec = _normalize_dev720_unit(
                    u,
                    suite=s_str,
                    unit_id=f"u{u.get('unit_idx', idx)}",
                    full_label=flbl,
                    wired=bool(sres.get("wired", False)),
                    score_0_100=u_scores[idx] if (u_scores is not None and idx < len(u_scores)) else None,
                    is_quiet_unit=is_q,
                    cfg=cfg,
                )
                suite_units.append(rec)

        all_units.extend(suite_units)

        # Build suite-level summary row (respecting authoritative score_dev_report_0_100 scores!)
        if is_blind:
            arms = sres.get("arms") or {}
            arm_fws = [_extract_full_window_dict(arms[a]) for a in BLIND_PRIMARY_ARMS if isinstance(arms.get(a), Mapping)]
            mean_loss = _mean_finite([_clean_float(w.get("mean_loss")) for w in arm_fws])
            in_band = _mean_finite([_clean_float(w.get("in_band_pct")) for w in arm_fws])
            cmd_tv = _mean_finite([_clean_float(w.get("cmd_tv")) for w in arm_fws])
            act_tv = _mean_finite([_clean_float(w.get("actuator_tv")) for w in arm_fws])
            bnd_pct = _mean_finite([_clean_float(w.get("boundary_push_out_rate_pct")) for w in arm_fws])
            clip_pct = _mean_finite([_clean_float(w.get("clip_eat_frac_pct")) for w in arm_fws])
            n_u = int(sres.get("n_units", len(suite_units)))
        else:
            fw = _extract_full_window_dict(sres)
            mean_loss = _clean_float(fw.get("mean_loss")) or _mean_finite([u.get("op_cost") for u in suite_units])
            in_band = _clean_float(fw.get("in_band_pct")) or _mean_finite([u.get("in_band_pct") for u in suite_units])
            cmd_tv = _clean_float(fw.get("cmd_tv")) or _mean_finite([u.get("tv_mv") for u in suite_units])
            act_tv = _clean_float(fw.get("actuator_tv")) or _mean_finite([u.get("actuator_tv") for u in suite_units])
            bnd_pct = _clean_float(fw.get("boundary_push_out_rate_pct"))
            clip_pct = _clean_float(fw.get("clip_eat_frac_pct"))
            n_u = int(sres.get("n_units", len(suite_units)))

        quiet_units = [u for u in suite_units if u.get("is_quiet_unit") is True]
        quiet_ko = sum(1 for u in quiet_units if u.get("quiet_ko"))
        suite_row = _build_suite_summary_row(
            suite=s_str,
            group="raw_diag" if sb_status.get(s_str) == "raw_only" else "legacy_v1",
            status=str(sb_status.get(s_str, "unreferenced")),
            n_units=n_u,
            score_0_100=_clean_float(sb_scores.get(s_str)),
            safe_pct=_clean_float(sb_safe.get(s_str)),
            mean_op_cost=mean_loss,
            mean_in_band_pct=in_band,
            mean_tv_mv=cmd_tv,
            mean_actuator_tv=act_tv,
            mean_boundary_park_pct=bnd_pct,
            mean_mv_sat_pct=clip_pct,
            units=suite_units,
            quiet_ko=quiet_ko if quiet_units else None,
            quiet_n=len(quiet_units) if quiet_units else None,
            cfg=cfg,
        )
        suite_rows.append(suite_row)

    return suite_rows, all_units


def _normalize_dev720_unit(
    u: Mapping[str, Any],
    *,
    suite: str,
    unit_id: str,
    full_label: Optional[str],
    wired: bool,
    score_0_100: Optional[float],
    is_quiet_unit: Optional[bool],
    cfg: PathologyThresholds,
) -> dict[str, Any]:
    wins = u.get("windows") or {}
    fw: Mapping[str, Any] = {}
    if isinstance(wins, Mapping):
        if isinstance(full_label, str) and isinstance(wins.get(full_label), Mapping):
            fw = wins[full_label]
        else:
            fw = next((w for w in wins.values() if isinstance(w, Mapping) and w.get("slot") == "full"), {})

    ev_fd = ((u.get("events") or {}).get("first_disturbance") or {}) if isinstance(u.get("events"), Mapping) else {}
    pre32 = ev_fd.get("pre_32") if isinstance(ev_fd.get("pre_32"), Mapping) else {}
    pre32_ib = _clean_float(pre32.get("in_band_pct"))
    pre32_tv = _clean_float(pre32.get("cmd_tv"))
    quiet_ko = bool(
        is_quiet_unit is True and pre32_ib is not None and pre32_ib < cfg.json_quiet_ib_ko_thresh
    )

    terminated = bool(fw.get("terminated", False))
    op_cost = _clean_float(fw.get("scored_loss"))
    if op_cost is None:
        op_cost = _clean_float(fw.get("loss"))

    rec: dict[str, Any] = {
        "suite": suite,
        "unit_id": unit_id,
        "regime": str(u.get("plant_name") or u.get("family") or ""),
        "wired": bool(wired),
        "score_0_100": _round_opt(score_0_100, 4),
        "op_cost": _round_opt(op_cost, 4),
        "safe": not terminated,
        "first_stop_tick": fw.get("first_stop_tick"),
        "in_band_pct": _round_opt(_clean_float(fw.get("in_band_pct")), 2),
        "tv_mv": _round_opt(_clean_float(fw.get("cmd_tv")), 5),
        "actuator_tv": _round_opt(_clean_float(fw.get("actuator_tv")), 5),
        "sp_tv": _round_opt(_clean_float(fw.get("sp_tv")), 5),
        "drive_cmd_tv": _round_opt(_clean_float(fw.get("drive_cmd_tv")), 5),
        "pre32_ib_pct": _round_opt(pre32_ib, 2),
        "pre32_tv": _round_opt(pre32_tv, 5),
        "is_quiet_unit": is_quiet_unit,
        "quiet_ko": quiet_ko,
        "quiet_chatter": None,
        "boundary_park_pct": _round_opt(_clean_float(fw.get("boundary_push_out_rate_pct")), 3),
        "mv_sat_pct": _round_opt(_clean_float(fw.get("clip_eat_frac_pct")), 3),
        "outer_pi_combat_pct": None,
        "max_viol": None,
    }
    rec["pathologies"] = _tag_unit_pathologies(rec, cfg)
    return rec


def _normalize_generic_unit(
    raw: Mapping[str, Any],
    *,
    suite: str,
    idx: int,
    wired: bool,
    cfg: PathologyThresholds,
) -> dict[str, Any]:
    uid = raw.get("unit_id")
    if uid is None:
        uid = f"u{raw['u']}" if "u" in raw else (f"u{raw['unit_idx']}" if "unit_idx" in raw else f"u{idx}")
    regime = str(raw.get("regime") or raw.get("category") or raw.get("stratum") or raw.get("plant_name") or raw.get("label") or raw.get("family") or "")

    score = _extract_first_float(raw, ("score_0_100", "score", "bench_score", "score_n48"))
    op_cost = _extract_first_float(raw, ("op_cost", "scored_loss", "loss", "raw_loss", "loss_n48", "mean_loss"))
    if "safe" in raw and raw["safe"] is not None:
        safe = bool(raw["safe"])
    elif "terminated" in raw and raw["terminated"] is not None:
        safe = not bool(raw["terminated"])
    elif "fail_tick" in raw and raw["fail_tick"] is not None:
        safe = int(raw["fail_tick"]) < 0
    else:
        safe = True

    in_band_pct = _extract_pct(raw, ("in_band_pct", "scored_in_band_pct"), ("in_band",))
    tv_mv = _extract_first_float(raw, ("tv_mv", "cmd_tv", "mean_cmd_tv", "mean_abs_a_pub"))
    act_tv = _extract_first_float(raw, ("actuator_tv", "actual_actuator_tv", "mean_drv_tv"))
    pre32_ib = _extract_pct(raw, ("pre32_ib_pct", "pre32_in_band_pct"), ("pre32_ib",))
    pre32_tv = _extract_first_float(raw, ("pre32_tv", "pre32_cmd_tv"))
    quiet_chatter = _extract_first_float(raw, ("quiet_chatter",))
    boundary_park_pct = _extract_pct(
        raw, ("boundary_park_pct", "boundary_push_out_rate_pct"), ("boundary_park",)
    )
    mv_sat_pct = _extract_pct(
        raw, ("mv_sat_pct", "slew_sat_pct", "clip_eat_frac_pct"), ("mv_sat", "slew_rate_clipping")
    )
    combat_pct = _extract_pct(raw, ("outer_pi_combat_pct",), ("wired_sp_valve_fighting",))
    max_viol = _extract_first_float(raw, ("max_viol", "max_cv_viol", "max_loss_val"))

    is_quiet = raw.get("is_quiet_unit")
    if is_quiet is None and "ko" in raw:
        is_quiet = True
    quiet_ko = bool(raw.get("ko", False)) or bool(
        is_quiet is True and pre32_ib is not None and pre32_ib < cfg.json_quiet_ib_ko_thresh
    )

    rec: dict[str, Any] = {
        "suite": suite,
        "unit_id": str(uid),
        "regime": regime,
        "wired": bool(raw.get("wired", wired)),
        "score_0_100": _round_opt(score, 4),
        "op_cost": _round_opt(op_cost, 4),
        "safe": safe,
        "first_stop_tick": raw.get("first_stop_tick") if raw.get("first_stop_tick") is not None else (
            raw.get("fail_tick") if (raw.get("fail_tick") is not None and int(raw["fail_tick"]) >= 0) else None
        ),
        "in_band_pct": _round_opt(in_band_pct, 2),
        "tv_mv": _round_opt(tv_mv, 5),
        "actuator_tv": _round_opt(act_tv, 5),
        "sp_tv": _round_opt(_extract_first_float(raw, ("sp_tv",)), 5),
        "drive_cmd_tv": _round_opt(_extract_first_float(raw, ("drive_cmd_tv", "mean_drv_tv")), 5),
        "pre32_ib_pct": _round_opt(pre32_ib, 2),
        "pre32_tv": _round_opt(pre32_tv, 5),
        "is_quiet_unit": bool(is_quiet) if is_quiet is not None else None,
        "quiet_ko": quiet_ko,
        "quiet_chatter": _round_opt(quiet_chatter, 5),
        "boundary_park_pct": _round_opt(boundary_park_pct, 3),
        "mv_sat_pct": _round_opt(mv_sat_pct, 3),
        "outer_pi_combat_pct": _round_opt(combat_pct, 2),
        "max_viol": _round_opt(max_viol, 4),
    }
    rec["pathologies"] = _tag_unit_pathologies(rec, cfg)
    return rec


def _build_suite_summary_row(
    *,
    suite: str,
    group: str,
    status: str,
    n_units: int,
    score_0_100: Optional[float],
    safe_pct: Optional[float],
    mean_op_cost: Optional[float],
    mean_in_band_pct: Optional[float],
    mean_tv_mv: Optional[float],
    mean_actuator_tv: Optional[float],
    mean_boundary_park_pct: Optional[float],
    mean_mv_sat_pct: Optional[float],
    units: Sequence[Mapping[str, Any]],
    quiet_ko: Optional[int],
    quiet_n: Optional[int],
    cfg: PathologyThresholds,
    outer_pi_combat_pct: Optional[float] = None,
) -> dict[str, Any]:
    if safe_pct is None and units:
        safe_pct = 100.0 * sum(1.0 for u in units if u.get("safe", True)) / len(units)
    if mean_op_cost is None:
        mean_op_cost = _mean_finite([_clean_float(u.get("op_cost")) for u in units])
    if mean_in_band_pct is None:
        mean_in_band_pct = _mean_finite([_clean_float(u.get("in_band_pct")) for u in units])
    if mean_tv_mv is None:
        mean_tv_mv = _mean_finite([_clean_float(u.get("tv_mv")) for u in units])
    if mean_actuator_tv is None:
        mean_actuator_tv = _mean_finite([_clean_float(u.get("actuator_tv")) for u in units])
    if mean_boundary_park_pct is None:
        mean_boundary_park_pct = _mean_finite([_clean_float(u.get("boundary_park_pct")) for u in units])
    if mean_mv_sat_pct is None:
        mean_mv_sat_pct = _mean_finite([_clean_float(u.get("mv_sat_pct")) for u in units])
    if outer_pi_combat_pct is None:
        outer_pi_combat_pct = _mean_finite([_clean_float(u.get("outer_pi_combat_pct")) for u in units])

    mean_pre32_tv = _mean_finite([_clean_float(u.get("pre32_tv")) for u in units])
    mean_pre32_ib = _mean_finite([_clean_float(u.get("pre32_ib_pct")) for u in units])
    mean_max_viol = _mean_finite([_clean_float(u.get("max_viol")) for u in units])
    mean_qc = _mean_finite([_clean_float(u.get("quiet_chatter")) for u in units])

    unsafe_cnt = sum(1 for u in units if not bool(u.get("safe", True)))
    below_hold_cnt = sum(
        1 for u in units if u.get("score_0_100") is not None and float(u["score_0_100"]) < 0.0
    )
    wired_fight_cnt = sum(1 for u in units if "WIRED_FIGHT" in (u.get("pathologies") or ()))

    flags: list[str] = []
    if unsafe_cnt > 0 or (safe_pct is not None and safe_pct < 100.0):
        flags.append("UNSAFE")
    if quiet_ko is not None and quiet_ko > 0:
        flags.append(f"QUIET_KO({quiet_ko}/{quiet_n})")
    if mean_boundary_park_pct is not None and mean_boundary_park_pct >= cfg.json_boundary_park_pct_warn:
        flags.append("BND_PARK")
    if mean_mv_sat_pct is not None and mean_mv_sat_pct >= cfg.json_mv_sat_pct_warn:
        flags.append("SAT_CLIP")
    if mean_tv_mv is not None and mean_tv_mv >= cfg.json_high_tv_warn:
        flags.append("HIGH_TV")
    if outer_pi_combat_pct is not None and outer_pi_combat_pct >= cfg.json_wired_combat_pct_warn:
        flags.append("WIRED_COMBAT")
    elif wired_fight_cnt > 0:
        flags.append(f"WIRED_FIGHT({wired_fight_cnt})")
    if score_0_100 is not None and score_0_100 < 0.0:
        flags.append("BELOW_HOLD")

    return {
        "suite": suite,
        "group": group,
        "status": status,
        "n_units": int(n_units),
        "score_0_100": _round_opt(score_0_100, 4),
        "safe_pct": _round_opt(safe_pct, 2),
        "mean_op_cost": _round_opt(mean_op_cost, 4),
        "mean_in_band_pct": _round_opt(mean_in_band_pct, 2),
        "mean_tv_mv": _round_opt(mean_tv_mv, 5),
        "mean_actuator_tv": _round_opt(mean_actuator_tv, 5),
        "mean_pre32_tv": _round_opt(mean_pre32_tv, 5),
        "mean_pre32_ib_pct": _round_opt(mean_pre32_ib, 2),
        "mean_quiet_chatter": _round_opt(mean_qc, 5),
        "mean_boundary_park_pct": _round_opt(mean_boundary_park_pct, 3),
        "mean_mv_sat_pct": _round_opt(mean_mv_sat_pct, 3),
        "outer_pi_combat_pct": _round_opt(outer_pi_combat_pct, 2),
        "mean_max_viol": _round_opt(mean_max_viol, 4),
        "quiet_ko": quiet_ko,
        "quiet_n": quiet_n,
        "unsafe_units": int(unsafe_cnt),
        "below_hold_units": int(below_hold_cnt),
        "flags": flags,
    }


def _audit_dev_v2_report(
    data: Mapping[str, Any],
    *,
    label: str,
    refs: Optional[Mapping[str, Any]],
    hold_mask: Optional[Mapping[str, Sequence[bool]]],
    cfg: PathologyThresholds,
) -> dict[str, Any]:
    details = data.get("details") or {}
    tracks = data.get("tracks") or {}
    raw_diag = data.get("raw_diag_tracks") or {}

    suite_rows: list[dict[str, Any]] = []
    all_units: list[dict[str, Any]] = []
    hold_window_split: Optional[dict[str, Any]] = None

    # 1. Legacy 720 details if present
    legacy = details.get("legacy_720") if isinstance(details, Mapping) else None
    if isinstance(legacy, Mapping) and isinstance(legacy.get("suites"), Mapping):
        l_rows, l_units = _extract_dev720_unit_records(legacy, refs=refs, hold_mask=hold_mask, cfg=cfg)
        suite_rows.extend(l_rows)
        all_units.extend(l_units)
        try:
            from aio.m4.dev_diag_720 import summarize_hold_window_split
            hold_window_split = summarize_hold_window_split(legacy, hold_mask=hold_mask)
        except (KeyError, ValueError, OSError):
            hold_window_split = None
    else:
        # Fallback if legacy suites appear only in tracks / raw_diag_tracks without details
        for tname, tinfo in tracks.items():
            if tname in ("dev-siso-1x1", "dev-stitch-n48", "dev-invariance-adaptation"):
                continue
            if isinstance(tinfo, Mapping):
                suite_rows.append(
                    _build_suite_summary_row(
                        suite=str(tname),
                        group=str(tinfo.get("group", "legacy_v1")),
                        status=str(tinfo.get("status", "scored")),
                        n_units=int(tinfo.get("n_units", 0)),
                        score_0_100=_clean_float(tinfo.get("bench_score")),
                        safe_pct=_clean_float(tinfo.get("safe_pct")),
                        mean_op_cost=_clean_float(tinfo.get("mean_loss")),
                        mean_in_band_pct=None,
                        mean_tv_mv=None,
                        mean_actuator_tv=None,
                        mean_boundary_park_pct=None,
                        mean_mv_sat_pct=None,
                        units=[],
                        quiet_ko=None,
                        quiet_n=None,
                        cfg=cfg,
                    )
                )
        for rname, rinfo in raw_diag.items():
            if isinstance(rinfo, Mapping):
                suite_rows.append(
                    _build_suite_summary_row(
                        suite=str(rname),
                        group="raw_diag",
                        status=str(rinfo.get("status", "raw_only")),
                        n_units=int(rinfo.get("n_units", 0)),
                        score_0_100=_clean_float(rinfo.get("bench_score")),
                        safe_pct=_clean_float(rinfo.get("safe_pct")),
                        mean_op_cost=_clean_float(rinfo.get("mean_loss")),
                        mean_in_band_pct=None,
                        mean_tv_mv=None,
                        mean_actuator_tv=None,
                        mean_boundary_park_pct=None,
                        mean_mv_sat_pct=None,
                        units=[],
                        quiet_ko=None,
                        quiet_n=None,
                        cfg=cfg,
                    )
                )

    # 2. dev-siso-1x1
    if "dev-siso-1x1" in tracks:
        tr = tracks["dev-siso-1x1"]
        siso_det = details.get("dev_siso_1x1") if isinstance(details, Mapping) else None
        siso_units: list[dict[str, Any]] = []
        if isinstance(siso_det, Mapping) and isinstance(siso_det.get("units"), Sequence):
            for idx, u in enumerate(siso_det["units"]):
                if isinstance(u, Mapping):
                    cat = u.get("category", "siso")
                    uid = f"{cat}[{u.get('unit_idx', idx)}]"
                    rec = _normalize_generic_unit(
                        {**u, "unit_id": uid}, suite="dev-siso-1x1", idx=idx, wired=bool(u.get("wired", False)), cfg=cfg
                    )
                    siso_units.append(rec)
        all_units.extend(siso_units)
        suite_rows.append(
            _build_suite_summary_row(
                suite="dev-siso-1x1",
                group="new3_v2",
                status=str(tr.get("status", "scored")),
                n_units=int(tr.get("n_units", len(siso_units))),
                score_0_100=_clean_float(tr.get("bench_score")),
                safe_pct=_clean_float(tr.get("safe_pct")),
                mean_op_cost=_clean_float(tr.get("mean_loss")),
                mean_in_band_pct=None,
                mean_tv_mv=None,
                mean_actuator_tv=None,
                mean_boundary_park_pct=None,
                mean_mv_sat_pct=None,
                units=siso_units,
                quiet_ko=None,
                quiet_n=None,
                cfg=cfg,
            )
        )

    # 3. dev-stitch-n48
    if "dev-stitch-n48" in tracks:
        tr = tracks["dev-stitch-n48"]
        st_det = details.get("dev_stitch_n48") if isinstance(details, Mapping) else None
        st_units: list[dict[str, Any]] = []
        if isinstance(st_det, Mapping) and isinstance(st_det.get("modes"), Mapping):
            for mname, mdict in st_det["modes"].items():
                if not isinstance(mdict, Mapping):
                    continue
                for idx, u in enumerate(mdict.get("units") or []):
                    if not isinstance(u, Mapping):
                        continue
                    uid = f"{mname}:{u.get('label', idx)}"
                    rec = _normalize_generic_unit(
                        {
                            **u,
                            "unit_id": uid,
                            "regime": f"{mname}/{u.get('label', '')}",
                            "score_0_100": u.get("score_n48", u.get("score")),
                            "op_cost": u.get("loss_n48", u.get("loss")),
                            "safe": u.get("safe_n48", u.get("safe", True)),
                        },
                        suite="dev-stitch-n48",
                        idx=idx,
                        wired=False,
                        cfg=cfg,
                    )
                    st_units.append(rec)
        all_units.extend(st_units)
        suite_rows.append(
            _build_suite_summary_row(
                suite="dev-stitch-n48",
                group="new3_v2",
                status=str(tr.get("status", "scored")),
                n_units=int(tr.get("n_units", len(st_units))),
                score_0_100=_clean_float(tr.get("bench_score")),
                safe_pct=_clean_float(tr.get("safe_pct")),
                mean_op_cost=_mean_finite([u.get("op_cost") for u in st_units]),
                mean_in_band_pct=None,
                mean_tv_mv=None,
                mean_actuator_tv=None,
                mean_boundary_park_pct=None,
                mean_mv_sat_pct=None,
                units=st_units,
                quiet_ko=None,
                quiet_n=None,
                cfg=cfg,
            )
        )

    # 4. dev-invariance-adaptation
    if "dev-invariance-adaptation" in tracks:
        tr = tracks["dev-invariance-adaptation"]
        iv_det = details.get("dev_invariance_adaptation") if isinstance(details, Mapping) else {}
        pa_det_vars = (
            (iv_det.get("probe_a_invariance") or {}).get("variants") or {}
            if isinstance(iv_det, Mapping)
            else {}
        )
        pb_det_probes = (
            (iv_det.get("probe_b_adaptation") or {}).get("probes") or {}
            if isinstance(iv_det, Mapping)
            else {}
        )
        iv_units: list[dict[str, Any]] = []
        for vname, vr in (tr.get("probe_a_variants") or {}).items():
            if isinstance(vr, Mapping):
                det_v = pa_det_vars.get(vname) if isinstance(pa_det_vars, Mapping) else {}
                ml = vr.get("mean_loss")
                if ml is None and isinstance(det_v, Mapping):
                    ml = det_v.get("mean_loss")
                iv_units.append(
                    _normalize_generic_unit(
                        {
                            "unit_id": f"ProbeA/{vname}",
                            "regime": "invariance",
                            "score_0_100": vr.get("bench_score"),
                            "op_cost": ml,
                            "safe": (vr.get("safe_pct") is None or float(vr["safe_pct"]) >= 99.99),
                        },
                        suite="dev-invariance-adaptation",
                        idx=len(iv_units),
                        wired=False,
                        cfg=cfg,
                    )
                )
        for pname, pr in (tr.get("probe_b_probes") or {}).items():
            if isinstance(pr, Mapping):
                det_p = pb_det_probes.get(pname) if isinstance(pb_det_probes, Mapping) else {}
                ml = pr.get("mean_loss")
                if ml is None and isinstance(det_p, Mapping):
                    ml = det_p.get("mean_loss") or (
                        (det_p.get("perturbed") or {}).get("mean_loss")
                        if isinstance(det_p.get("perturbed"), Mapping)
                        else None
                    )
                iv_units.append(
                    _normalize_generic_unit(
                        {
                            "unit_id": f"ProbeB/{pname}",
                            "regime": "adaptation",
                            "score_0_100": pr.get("bench_score"),
                            "op_cost": ml,
                            "safe": (pr.get("safe_pct") is None or float(pr["safe_pct"]) >= 99.99),
                        },
                        suite="dev-invariance-adaptation",
                        idx=len(iv_units),
                        wired=False,
                        cfg=cfg,
                    )
                )
        all_units.extend(iv_units)
        suite_rows.append(
            _build_suite_summary_row(
                suite="dev-invariance-adaptation",
                group="new3_v2",
                status=str(tr.get("status", "scored")),
                n_units=int(tr.get("n_units", len(iv_units))),
                score_0_100=_clean_float(tr.get("bench_score")),
                safe_pct=_clean_float(tr.get("safe_pct")),
                mean_op_cost=_mean_finite([u.get("op_cost") for u in iv_units]),
                mean_in_band_pct=None,
                mean_tv_mv=None,
                mean_actuator_tv=None,
                mean_boundary_park_pct=None,
                mean_mv_sat_pct=None,
                units=iv_units,
                quiet_ko=None,
                quiet_n=None,
                cfg=cfg,
            )
        )

    ctl = data.get("controller") or {}
    cfg_d = data.get("config") or {}
    headline_score = _clean_float(data.get("dev_v2_score"))
    if headline_score is None:
        headline_score = _clean_float(data.get("dev_v2_new3_score"))
    if headline_score is None:
        headline_score = _clean_float(data.get("dev_v1_score"))

    return {
        "source_schema": str(data.get("schema", "aio-pure-dev-v2/1.0")),
        "label": label,
        "controller": str(ctl.get("name") or ctl.get("class") or label),
        "step": None,
        "mode": str(cfg_d.get("mode") or "dev_v2"),
        "headline_score": headline_score,
        "headline_safe_pct": _clean_float(data.get("safe_pct")),
        "headline_mean_op_cost": _mean_finite([s.get("mean_op_cost") for s in suite_rows]),
        "headline_mean_in_band_pct": _mean_finite([s.get("mean_in_band_pct") for s in suite_rows]),
        "extra_headline": {
            "dev_v1_score": _round_opt(_clean_float(data.get("dev_v1_score")), 4),
            "dev_v2_new3_score": _round_opt(_clean_float(data.get("dev_v2_new3_score")), 4),
            "dev_v2_score": _round_opt(_clean_float(data.get("dev_v2_score")), 4),
            "reported_n_safe_units": (
                int(data["n_safe_units"]) if data.get("n_safe_units") is not None else None
            ),
            "reported_n_total_units": (
                int(data["n_total_units"]) if data.get("n_total_units") is not None else None
            ),
        },
        "refs": data.get("legacy_refs") or {"hold": 0.0, "oracle": 100.0},
        "hold_window_split": hold_window_split,
        "suite_rows": suite_rows,
        "all_units": all_units,
        "sat_summary": (legacy.get("saturation_summary") if isinstance(legacy, Mapping) else None),
    }


def _audit_s38_or_generic_report(
    data: Mapping[str, Any],
    *,
    label: str,
    cfg: PathologyThresholds,
) -> dict[str, Any]:
    suite_rows: list[dict[str, Any]] = []
    all_units: list[dict[str, Any]] = []
    hold_window_split: Optional[dict[str, Any]] = None

    # Pattern A: §3.8 wired/fault/quiet33 bundle (e.g. s6207_s350_s38.json)
    s38_suite_keys = [
        k for k, v in data.items()
        if isinstance(v, Mapping) and isinstance(v.get("per_unit"), list) and k != "quiet33"
    ]
    if s38_suite_keys or isinstance(data.get("quiet33"), Mapping):
        for sk in s38_suite_keys:
            sd = data[sk]
            ov = sd.get("overall") if isinstance(sd.get("overall"), Mapping) else {}
            is_wired = "wired" in sk or "fault" in sk
            u_list = [
                _normalize_generic_unit(u, suite=str(sk), idx=i, wired=is_wired, cfg=cfg)
                for i, u in enumerate(sd.get("per_unit") or [])
                if isinstance(u, Mapping)
            ]
            all_units.extend(u_list)
            suite_rows.append(
                _build_suite_summary_row(
                    suite=str(sk),
                    group="s38_audit",
                    status="scored" if ov.get("bench_score") is not None else "unreferenced",
                    n_units=int(ov.get("n_units", len(u_list))),
                    score_0_100=_clean_float(ov.get("bench_score")),
                    safe_pct=_clean_float(ov.get("safe_pct")),
                    mean_op_cost=_clean_float(ov.get("raw_loss")),
                    mean_in_band_pct=None,
                    mean_tv_mv=_clean_float(ov.get("mean_cmd_tv")) or _clean_float(ov.get("mean_abs_a_pub")),
                    mean_actuator_tv=_clean_float(ov.get("mean_drv_tv")),
                    mean_boundary_park_pct=None,
                    mean_mv_sat_pct=_clean_float(ov.get("slew_sat_pct")),
                    outer_pi_combat_pct=_clean_float(ov.get("outer_pi_combat_pct")),
                    units=u_list,
                    quiet_ko=None,
                    quiet_n=None,
                    cfg=cfg,
                )
            )
        if isinstance(data.get("quiet33"), Mapping):
            q33 = data["quiet33"]
            hold_window_split = {
                "n_total": int(q33.get("n_units", 33)),
                "quiet33": {
                    "n": int(q33.get("n_units", 33)),
                    "knocked_out": int(q33.get("ko", 0)),
                    "pre32_in_band_pct": _clean_float(q33.get("pre32_ib_pct")),
                    "pre32_cmd_tv": _clean_float(q33.get("pre32_tv")),
                    "dc_bias_frac": _clean_float(q33.get("dc_bias_frac_per_channel_mean")),
                    "sign_persistence_active_pct": _clean_float(q33.get("sign_persistence_active_pct")),
                },
                "active25": {},
            }
            if isinstance(q33.get("per_unit"), list):
                q_units = [
                    _normalize_generic_unit(
                        {**u, "is_quiet_unit": True, "unit_id": f"{u.get('suite', 'q')}:u{u.get('u', i)}"},
                        suite="quiet33",
                        idx=i,
                        wired=False,
                        cfg=cfg,
                    )
                    for i, u in enumerate(q33["per_unit"])
                    if isinstance(u, Mapping)
                ]
                all_units.extend(q_units)

        ctl_name = str(data.get("ckpt") or label)
        return {
            "source_schema": "aio-s38-bundle/1.0",
            "label": label,
            "controller": ctl_name,
            "step": None,
            "mode": "s38_audit",
            "headline_score": _mean_finite([s.get("score_0_100") for s in suite_rows]),
            "headline_safe_pct": _mean_finite([s.get("safe_pct") for s in suite_rows]),
            "headline_mean_op_cost": _mean_finite([s.get("mean_op_cost") for s in suite_rows]),
            "headline_mean_in_band_pct": _mean_finite([s.get("mean_in_band_pct") for s in suite_rows]),
            "extra_headline": {},
            "refs": {"hold": 0.0, "oracle": 100.0},
            "hold_window_split": hold_window_split,
            "suite_rows": suite_rows,
            "all_units": all_units,
            "sat_summary": None,
        }

    # Pattern B: Generic `suites` dict of unit lists or flat `units` list
    if isinstance(data.get("suites"), Mapping):
        for sname, sbody in data["suites"].items():
            raw_units = sbody if isinstance(sbody, list) else (
                sbody.get("units", []) if isinstance(sbody, Mapping) else []
            )
            u_list = [
                _normalize_generic_unit(u, suite=str(sname), idx=i, wired=("wired" in str(sname)), cfg=cfg)
                for i, u in enumerate(raw_units)
                if isinstance(u, Mapping)
            ]
            all_units.extend(u_list)
            s_score = (
                _clean_float(sbody.get("score_0_100"))
                or _clean_float(sbody.get("bench_score"))
                if isinstance(sbody, Mapping)
                else None
            )
            if s_score is None:
                s_score = _mean_finite([u.get("score_0_100") for u in u_list])
            suite_rows.append(
                _build_suite_summary_row(
                    suite=str(sname),
                    group="custom",
                    status="scored" if s_score is not None else "unreferenced",
                    n_units=len(u_list),
                    score_0_100=s_score,
                    safe_pct=(_clean_float(sbody.get("safe_pct")) if isinstance(sbody, Mapping) else None),
                    mean_op_cost=None,
                    mean_in_band_pct=None,
                    mean_tv_mv=None,
                    mean_actuator_tv=None,
                    mean_boundary_park_pct=None,
                    mean_mv_sat_pct=None,
                    units=u_list,
                    quiet_ko=sum(1 for u in u_list if u.get("quiet_ko")) or None,
                    quiet_n=sum(1 for u in u_list if u.get("is_quiet_unit")) or None,
                    cfg=cfg,
                )
            )
    elif isinstance(data.get("units"), Sequence):
        # Group flat units by their `suite` field if present, else `"default"`
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for u in data["units"]:
            if isinstance(u, Mapping):
                grouped.setdefault(str(u.get("suite") or "default"), []).append(u)
        for sname, r_units in grouped.items():
            u_list = [
                _normalize_generic_unit(u, suite=sname, idx=i, wired=bool(u.get("wired", False)), cfg=cfg)
                for i, u in enumerate(r_units)
            ]
            all_units.extend(u_list)
            s_score = _mean_finite([u.get("score_0_100") for u in u_list])
            suite_rows.append(
                _build_suite_summary_row(
                    suite=sname,
                    group="flat",
                    status="scored" if s_score is not None else "unreferenced",
                    n_units=len(u_list),
                    score_0_100=s_score,
                    safe_pct=None,
                    mean_op_cost=None,
                    mean_in_band_pct=None,
                    mean_tv_mv=None,
                    mean_actuator_tv=None,
                    mean_boundary_park_pct=None,
                    mean_mv_sat_pct=None,
                    units=u_list,
                    quiet_ko=sum(1 for u in u_list if u.get("quiet_ko")) or None,
                    quiet_n=sum(1 for u in u_list if u.get("is_quiet_unit")) or None,
                    cfg=cfg,
                )
            )
    else:
        raise ValueError(
            f"Unrecognized eval JSON schema in {label!r}; expected 'report'/'suites', "
            "'tracks'/'details', §3.8 per_unit suites, or flat 'units' list."
        )

    ctl_raw = data.get("controller")
    ctl_name = (
        str(ctl_raw.get("name") or ctl_raw.get("class") or label)
        if isinstance(ctl_raw, Mapping)
        else str(ctl_raw or label)
    )
    h_score = _extract_first_float(data, ("score_0_100", "bench_score", "dev_v2_score"))
    if h_score is None:
        h_score = _mean_finite([s.get("score_0_100") for s in suite_rows])
    h_safe = _clean_float(data.get("safe_pct"))
    if h_safe is None and all_units:
        h_safe = 100.0 * sum(1.0 for u in all_units if u.get("safe", True)) / len(all_units)

    return {
        "source_schema": str(data.get("schema") or "generic-eval-json/1.0"),
        "label": label,
        "controller": ctl_name,
        "step": int(data["step"]) if data.get("step") is not None else None,
        "mode": str(data.get("mode") or "generic"),
        "headline_score": h_score,
        "headline_safe_pct": h_safe,
        "headline_mean_op_cost": _mean_finite([u.get("op_cost") for u in all_units]),
        "headline_mean_in_band_pct": _mean_finite([u.get("in_band_pct") for u in all_units]),
        "extra_headline": {},
        "refs": {"hold": 0.0, "oracle": 100.0},
        "hold_window_split": hold_window_split,
        "suite_rows": suite_rows,
        "all_units": all_units,
        "sat_summary": None,
    }


def audit_eval_json(
    source: Union[str, Path, Mapping[str, Any]],
    *,
    top_k: int = 10,
    refs_path: Optional[Union[str, Path]] = None,
    thresholds: Optional[PathologyThresholds] = None,
    label: Optional[str] = None,
) -> dict[str, Any]:
    """Audit a saved eval JSON artifact and produce per-suite & worst-offender valve diagnostics.

    Supports:
      - `eval_full_720_*.json` wrappers (`{"step", "dev_eval", "hold_window_split", "report"}`)
      - Direct `aio-dev-720-diag/1.0` reports
      - `aio-pure-dev-v2/1.0` 9-track reports
      - §3.8 wired/quiet bundles and generic per-unit telemetry JSONs
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    cfg = thresholds or DEFAULT_THRESHOLDS
    data, resolved_label = _load_json_source(source, label=label)

    # Optionally load DEV refs + Hold pre-32 quiet mask (zero crash if unavailable in minimal envs)
    refs_data: Optional[dict[str, Any]] = None
    hold_mask: Optional[dict[str, list[bool]]] = None
    try:
        from aio.m4.dev_diag_720 import load_dev_bench_refs, load_hold_pre32_mask
        refs_data = load_dev_bench_refs(refs_path)
        hold_mask = load_hold_pre32_mask(refs_path)
    except (ImportError, OSError, KeyError, ValueError):
        refs_data = None
        hold_mask = None

    schema_str = str(data.get("schema") or "")
    is_dev_v2 = schema_str.startswith("aio-pure-dev-v2") or (
        isinstance(data.get("tracks"), Mapping) and isinstance(data.get("details"), Mapping)
    )
    has_dev720_rep = (
        (isinstance(data.get("report"), Mapping) and isinstance(data["report"].get("suites"), Mapping))
        or (
            isinstance(data.get("suites"), Mapping)
            and any(
                isinstance(v, Mapping) and ("windows" in v or "arms" in v)
                for v in data["suites"].values()
            )
        )
    )

    if is_dev_v2:
        parsed = _audit_dev_v2_report(
            data, label=resolved_label, refs=refs_data, hold_mask=hold_mask, cfg=cfg
        )
    elif has_dev720_rep:
        from aio.m4.dev_diag_720 import (
            _unwrap_dev_720_report,
            score_dev_report_0_100,
            summarize_hold_window_split,
        )

        rep, wrapper = _unwrap_dev_720_report(data)
        scored = score_dev_report_0_100(rep, refs=refs_data)
        suite_rows, all_units = _extract_dev720_unit_records(
            rep, refs=refs_data, hold_mask=hold_mask, cfg=cfg
        )

        hws: Optional[dict[str, Any]] = None
        if wrapper is not None and isinstance(wrapper.get("hold_window_split"), Mapping):
            hws = dict(wrapper["hold_window_split"])
        else:
            try:
                hws = summarize_hold_window_split(rep, hold_mask=hold_mask)
            except (KeyError, ValueError, OSError):
                hws = None

        dev_eval = (wrapper.get("dev_eval") or {}) if isinstance(wrapper, Mapping) else {}
        ctl = rep.get("controller") or {}
        cfg_rep = rep.get("config") or {}
        step_raw = (wrapper.get("step") if isinstance(wrapper, Mapping) else None) or rep.get("step")
        step_i = int(step_raw) if step_raw is not None else None

        h_score = _clean_float(scored.get("bench_score"))
        if h_score is None:
            h_score = _clean_float(dev_eval.get("bench_score"))
        h_safe = _clean_float(scored.get("mean_safe_pct"))
        if h_safe is None:
            h_safe = _clean_float(dev_eval.get("safe_pct"))
        h_loss = _clean_float(dev_eval.get("mean_loss"))
        if h_loss is None:
            h_loss = _mean_finite([s.get("mean_op_cost") for s in suite_rows])
        h_ib = _clean_float(dev_eval.get("mean_in_band_pct"))
        if h_ib is None:
            h_ib = _mean_finite([s.get("mean_in_band_pct") for s in suite_rows])

        parsed = {
            "source_schema": str(rep.get("schema", "aio-dev-720-diag/1.0")),
            "label": resolved_label,
            "controller": str(ctl.get("name") or ctl.get("class") or resolved_label),
            "step": step_i,
            "mode": str(dev_eval.get("eval_mode") or scored.get("mode") or f"steps_{cfg_rep.get('steps')}"),
            "headline_score": h_score,
            "headline_safe_pct": h_safe,
            "headline_mean_op_cost": h_loss,
            "headline_mean_in_band_pct": h_ib,
            "extra_headline": {},
            "refs": scored.get("bench_refs") or {"hold": 0.0, "oracle": 100.0},
            "hold_window_split": hws,
            "suite_rows": suite_rows,
            "all_units": all_units,
            "sat_summary": rep.get("saturation_summary") if isinstance(rep.get("saturation_summary"), Mapping) else None,
        }
    else:
        parsed = _audit_s38_or_generic_report(data, label=resolved_label, cfg=cfg)

    all_units: list[dict[str, Any]] = parsed["all_units"]
    suite_rows: list[dict[str, Any]] = parsed["suite_rows"]
    sat_sum = parsed["sat_summary"] or {}

    # Aggregate pathology counts across audited units
    pathology_counts: dict[str, int] = {}
    for u in all_units:
        for tag in u.get("pathologies") or ():
            pathology_counts[tag] = pathology_counts.get(tag, 0) + 1
    top_pathologies = sorted(pathology_counts.items(), key=lambda kv: (-kv[1], kv[0]))

    n_units = len(all_units)
    n_safe = sum(1 for u in all_units if bool(u.get("safe", True)))
    n_unsafe = n_units - n_safe
    n_below_hold = sum(
        1 for u in all_units if u.get("score_0_100") is not None and float(u["score_0_100"]) < 0.0
    )

    hws = parsed["hold_window_split"]
    q33 = (hws.get("quiet33") or {}) if isinstance(hws, Mapping) else {}
    mean_bnd_pct = _clean_float(sat_sum.get("mean_boundary_push_out_rate_pct"))
    if mean_bnd_pct is None:
        mean_bnd_pct = _mean_finite([u.get("boundary_park_pct") for u in all_units])
    mean_late_bnd_pct = _clean_float(sat_sum.get("mean_late_boundary_push_out_rate_pct"))
    mean_sat_pct = _clean_float(sat_sum.get("mean_clip_eat_frac_pct"))
    if mean_sat_pct is None:
        mean_sat_pct = _mean_finite([u.get("mv_sat_pct") for u in all_units])

    ranked_units = sorted(all_units, key=_unit_severity_key)
    worst_offenders = ranked_units[: int(top_k)]

    extra_h = parsed["extra_headline"]
    rep_tot = extra_h.get("reported_n_total_units")
    rep_safe = extra_h.get("reported_n_safe_units")
    headline: dict[str, Any] = {
        "score_0_100": _round_opt(parsed["headline_score"], 4),
        "safe_pct": _round_opt(parsed["headline_safe_pct"], 2),
        "mean_op_cost": _round_opt(parsed["headline_mean_op_cost"], 4),
        "mean_in_band_pct": _round_opt(parsed["headline_mean_in_band_pct"], 2),
        "n_units": int(rep_tot) if rep_tot is not None else int(n_units),
        "n_safe_units": int(rep_safe) if rep_safe is not None else int(n_safe),
        "n_unsafe_units": (
            int(rep_tot) - int(rep_safe)
            if (rep_tot is not None and rep_safe is not None)
            else int(n_unsafe)
        ),
        "n_audited_records": int(n_units),
        "n_below_hold_units": int(n_below_hold),
        "refs": parsed["refs"],
        **{k: v for k, v in extra_h.items() if k not in ("reported_n_total_units", "reported_n_safe_units")},
    }

    pathology_summary: dict[str, Any] = {
        "mean_tv_mv": _round_opt(_mean_finite([u.get("tv_mv") for u in all_units]), 5),
        "mean_actuator_tv": _round_opt(_mean_finite([u.get("actuator_tv") for u in all_units]), 5),
        "mean_quiet_pre32_tv": _round_opt(_clean_float(q33.get("pre32_cmd_tv")), 5),
        "quiet_ko": (int(q33["knocked_out"]) if q33.get("knocked_out") is not None else None),
        "quiet_n": (int(q33["n"]) if q33.get("n") is not None else None),
        "mean_boundary_park_pct": _round_opt(mean_bnd_pct, 3),
        "mean_late_boundary_park_pct": _round_opt(mean_late_bnd_pct, 3),
        "mean_mv_sat_pct": _round_opt(mean_sat_pct, 3),
        "mean_outer_pi_combat_pct": _round_opt(
            _mean_finite([u.get("outer_pi_combat_pct") for u in all_units]), 2
        ),
        "pathology_counts": pathology_counts,
        "top_pathologies": [{"tag": k, "units": int(v)} for k, v in top_pathologies],
    }

    return {
        "schema": VALVE_AUDIT_JSON_SCHEMA,
        "source_schema": parsed["source_schema"],
        "label": parsed["label"],
        "controller": parsed["controller"],
        "step": parsed["step"],
        "mode": parsed["mode"],
        "headline": headline,
        "hold_window_split": hws,
        "pathology_summary": pathology_summary,
        "suites": suite_rows,
        "worst_offenders": worst_offenders,
        "units": all_units,
    }


# ==============================================================================
# Candidate vs. Baseline Diff & Score-vs-J Divergence Audit
# ==============================================================================
def _delta_opt(cand: Optional[float], base: Optional[float], digits: int = 4) -> Optional[float]:
    c = _clean_float(cand)
    b = _clean_float(base)
    if c is None or b is None:
        return None
    return _round_opt(c - b, digits)


def _score_vs_j_note(
    d_score: Optional[float],
    d_cost: Optional[float],
    *,
    score_eps: float = 1e-4,
    cost_eps: float = 1e-4,
) -> tuple[bool, str]:
    """Flag Issue #731 score-vs-raw-J divergence when 0-100 score and raw J move in opposing directions."""
    if d_score is None or d_cost is None:
        return False, "N/A"
    if d_score > score_eps and d_cost > cost_eps:
        return True, "SCORE_UP_J_WORSE"
    if d_score < -score_eps and d_cost < -cost_eps:
        return True, "SCORE_DOWN_J_BETTER"
    return False, "ALIGNED"


def _ensure_audit(
    obj: Union[str, Path, Mapping[str, Any]],
    *,
    top_k: int,
    refs_path: Optional[Union[str, Path]],
    thresholds: Optional[PathologyThresholds],
    label: Optional[str] = None,
) -> dict[str, Any]:
    if isinstance(obj, Mapping) and obj.get("schema") == VALVE_AUDIT_JSON_SCHEMA:
        out = dict(obj)
        if label:
            out["label"] = label
        return out
    return audit_eval_json(
        obj, top_k=top_k, refs_path=refs_path, thresholds=thresholds, label=label
    )


def compare_eval_audits(
    candidate: Union[str, Path, Mapping[str, Any]],
    baseline: Union[str, Path, Mapping[str, Any]],
    *,
    top_k: int = 10,
    refs_path: Optional[Union[str, Path]] = None,
    thresholds: Optional[PathologyThresholds] = None,
    candidate_label: Optional[str] = None,
    baseline_label: Optional[str] = None,
) -> dict[str, Any]:
    """Compare candidate vs. baseline eval audits on 0-100 score, Safety %, raw J, and valve pathologies."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    cand = _ensure_audit(
        candidate, top_k=top_k, refs_path=refs_path, thresholds=thresholds, label=candidate_label
    )
    base = _ensure_audit(
        baseline, top_k=top_k, refs_path=refs_path, thresholds=thresholds, label=baseline_label
    )

    ch, bh = cand["headline"], base["headline"]
    cp, bp = cand["pathology_summary"], base["pathology_summary"]

    d_score = _delta_opt(ch.get("score_0_100"), bh.get("score_0_100"), 4)
    d_safe = _delta_opt(ch.get("safe_pct"), bh.get("safe_pct"), 2)
    d_cost = _delta_opt(ch.get("mean_op_cost"), bh.get("mean_op_cost"), 4)
    div_flag, div_note = _score_vs_j_note(d_score, d_cost)

    headline_cmp: dict[str, Any] = {
        "score_0_100_base": bh.get("score_0_100"),
        "score_0_100_cand": ch.get("score_0_100"),
        "delta_score_0_100": d_score,
        "safe_pct_base": bh.get("safe_pct"),
        "safe_pct_cand": ch.get("safe_pct"),
        "delta_safe_pct": d_safe,
        "mean_op_cost_base": bh.get("mean_op_cost"),
        "mean_op_cost_cand": ch.get("mean_op_cost"),
        "delta_mean_op_cost": d_cost,
        "score_vs_j_divergent": div_flag,
        "score_vs_j_note": div_note,
        "mean_in_band_pct_base": bh.get("mean_in_band_pct"),
        "mean_in_band_pct_cand": ch.get("mean_in_band_pct"),
        "delta_in_band_pct": _delta_opt(ch.get("mean_in_band_pct"), bh.get("mean_in_band_pct"), 2),
        "quiet_ko_base": bp.get("quiet_ko"),
        "quiet_ko_cand": cp.get("quiet_ko"),
        "delta_quiet_ko": (
            int(cp["quiet_ko"]) - int(bp["quiet_ko"])
            if (cp.get("quiet_ko") is not None and bp.get("quiet_ko") is not None)
            else None
        ),
        "quiet_pre32_tv_base": bp.get("mean_quiet_pre32_tv"),
        "quiet_pre32_tv_cand": cp.get("mean_quiet_pre32_tv"),
        "delta_quiet_pre32_tv": _delta_opt(cp.get("mean_quiet_pre32_tv"), bp.get("mean_quiet_pre32_tv"), 5),
        "mean_tv_mv_base": bp.get("mean_tv_mv"),
        "mean_tv_mv_cand": cp.get("mean_tv_mv"),
        "delta_tv_mv": _delta_opt(cp.get("mean_tv_mv"), bp.get("mean_tv_mv"), 5),
        "mean_boundary_park_pct_base": bp.get("mean_boundary_park_pct"),
        "mean_boundary_park_pct_cand": cp.get("mean_boundary_park_pct"),
        "delta_boundary_park_pct": _delta_opt(
            cp.get("mean_boundary_park_pct"), bp.get("mean_boundary_park_pct"), 3
        ),
        "mean_mv_sat_pct_base": bp.get("mean_mv_sat_pct"),
        "mean_mv_sat_pct_cand": cp.get("mean_mv_sat_pct"),
        "delta_mv_sat_pct": _delta_opt(cp.get("mean_mv_sat_pct"), bp.get("mean_mv_sat_pct"), 3),
    }

    # Per-suite side-by-side comparison preserving candidate suite ordering + baseline-only suites
    cand_smap = {s["suite"]: s for s in cand["suites"]}
    base_smap = {s["suite"]: s for s in base["suites"]}
    suite_names = list(cand_smap.keys()) + [k for k in base_smap if k not in cand_smap]

    suite_diffs: list[dict[str, Any]] = []
    for sname in suite_names:
        cs = cand_smap.get(sname) or {}
        bs = base_smap.get(sname) or {}
        ds = _delta_opt(cs.get("score_0_100"), bs.get("score_0_100"), 4)
        dj = _delta_opt(cs.get("mean_op_cost"), bs.get("mean_op_cost"), 4)
        s_div, s_note = _score_vs_j_note(ds, dj)
        suite_diffs.append(
            {
                "suite": sname,
                "status": cs.get("status") or bs.get("status") or "unreferenced",
                "score_base": bs.get("score_0_100"),
                "score_cand": cs.get("score_0_100"),
                "delta_score": ds,
                "safe_pct_base": bs.get("safe_pct"),
                "safe_pct_cand": cs.get("safe_pct"),
                "delta_safe_pct": _delta_opt(cs.get("safe_pct"), bs.get("safe_pct"), 2),
                "op_cost_base": bs.get("mean_op_cost"),
                "op_cost_cand": cs.get("mean_op_cost"),
                "delta_op_cost": dj,
                "score_vs_j_divergent": s_div,
                "score_vs_j_note": s_note,
                "tv_mv_base": bs.get("mean_tv_mv"),
                "tv_mv_cand": cs.get("mean_tv_mv"),
                "delta_tv_mv": _delta_opt(cs.get("mean_tv_mv"), bs.get("mean_tv_mv"), 5),
                "pre32_tv_base": bs.get("mean_pre32_tv"),
                "pre32_tv_cand": cs.get("mean_pre32_tv"),
                "delta_pre32_tv": _delta_opt(cs.get("mean_pre32_tv"), bs.get("mean_pre32_tv"), 5),
                "boundary_park_pct_base": bs.get("mean_boundary_park_pct"),
                "boundary_park_pct_cand": cs.get("mean_boundary_park_pct"),
                "delta_boundary_park_pct": _delta_opt(
                    cs.get("mean_boundary_park_pct"), bs.get("mean_boundary_park_pct"), 3
                ),
            }
        )

    # Pairwise unit-level diff
    cand_umap = {(u["suite"], u["unit_id"]): u for u in cand["units"]}
    base_umap = {(u["suite"], u["unit_id"]): u for u in base["units"]}
    shared_keys = [k for k in cand_umap if k in base_umap]

    wins = losses = ties = 0
    safety_transitions: list[dict[str, Any]] = []
    unit_deltas: list[dict[str, Any]] = []
    for k in shared_keys:
        cu, bu = cand_umap[k], base_umap[k]
        ds = _delta_opt(cu.get("score_0_100"), bu.get("score_0_100"), 4)
        dj = _delta_opt(cu.get("op_cost"), bu.get("op_cost"), 4)
        # Win/loss prefers exact 0-100 score when present, else lower op_cost
        if ds is not None:
            if ds > 1e-4:
                wins += 1
            elif ds < -1e-4:
                losses += 1
            else:
                ties += 1
        elif dj is not None:
            if dj < -1e-4:
                wins += 1
            elif dj > 1e-4:
                losses += 1
            else:
                ties += 1

        c_safe = bool(cu.get("safe", True))
        b_safe = bool(bu.get("safe", True))
        if c_safe != b_safe:
            safety_transitions.append(
                {
                    "suite": k[0],
                    "unit_id": k[1],
                    "regime": cu.get("regime") or bu.get("regime") or "",
                    "transition": "RECOVERED_SAFE" if c_safe else "NEW_UNSAFE_TRIP",
                    "score_base": bu.get("score_0_100"),
                    "score_cand": cu.get("score_0_100"),
                    "op_cost_base": bu.get("op_cost"),
                    "op_cost_cand": cu.get("op_cost"),
                }
            )

        unit_deltas.append(
            {
                "suite": k[0],
                "unit_id": k[1],
                "regime": cu.get("regime") or bu.get("regime") or "",
                "safe_base": b_safe,
                "safe_cand": c_safe,
                "score_base": bu.get("score_0_100"),
                "score_cand": cu.get("score_0_100"),
                "delta_score": ds,
                "op_cost_base": bu.get("op_cost"),
                "op_cost_cand": cu.get("op_cost"),
                "delta_op_cost": dj,
                "delta_tv_mv": _delta_opt(cu.get("tv_mv"), bu.get("tv_mv"), 5),
                "delta_boundary_park_pct": _delta_opt(
                    cu.get("boundary_park_pct"), bu.get("boundary_park_pct"), 3
                ),
                "pathologies_cand": cu.get("pathologies") or [],
            }
        )

    def _reg_key(d: Mapping[str, Any]) -> tuple[int, float, float]:
        # New unsafe trips first, then most negative delta_score, then largest delta_op_cost
        new_unsafe = 0 if (d["safe_base"] and not d["safe_cand"]) else 1
        ds = _clean_float(d.get("delta_score"))
        dj = _clean_float(d.get("delta_op_cost"))
        return (new_unsafe, float(ds) if ds is not None else 1e9, -(float(dj) if dj is not None else 0.0))

    def _imp_key(d: Mapping[str, Any]) -> tuple[int, float, float]:
        rec_safe = 0 if (not d["safe_base"] and d["safe_cand"]) else 1
        ds = _clean_float(d.get("delta_score"))
        dj = _clean_float(d.get("delta_op_cost"))
        return (rec_safe, -(float(ds) if ds is not None else -1e9), float(dj) if dj is not None else 0.0)

    top_regressions = [
        d for d in sorted(unit_deltas, key=_reg_key)
        if (d["safe_base"] and not d["safe_cand"])
        or (d["delta_score"] is not None and d["delta_score"] < -1e-4)
        or (d["delta_score"] is None and d["delta_op_cost"] is not None and d["delta_op_cost"] > 1e-4)
    ][: int(top_k)]

    top_improvements = [
        d for d in sorted(unit_deltas, key=_imp_key)
        if (not d["safe_base"] and d["safe_cand"])
        or (d["delta_score"] is not None and d["delta_score"] > 1e-4)
        or (d["delta_score"] is None and d["delta_op_cost"] is not None and d["delta_op_cost"] < -1e-4)
    ][: int(top_k)]

    return {
        "schema": VALVE_AUDIT_COMPARE_SCHEMA,
        "candidate": {
            "label": cand["label"],
            "controller": cand["controller"],
            "step": cand["step"],
            "mode": cand["mode"],
        },
        "baseline": {
            "label": base["label"],
            "controller": base["controller"],
            "step": base["step"],
            "mode": base["mode"],
        },
        "headline": headline_cmp,
        "suite_diffs": suite_diffs,
        "unit_summary": {
            "matched_units": len(shared_keys),
            "wins": int(wins),
            "losses": int(losses),
            "ties": int(ties),
            "safety_transitions": safety_transitions,
        },
        "top_regressions": top_regressions,
        "top_improvements": top_improvements,
        "candidate_worst_offenders": cand["worst_offenders"][: int(top_k)],
    }


# ==============================================================================
# Markdown Formatters (Constitution §3.8 & §4 Compliant)
# ==============================================================================
def _fmt_num(val: Optional[float], prec: int = 2, suffix: str = "", signed: bool = False) -> str:
    c = _clean_float(val)
    if c is None:
        return "—"
    sign = "+" if signed else ""
    return f"{c:{sign}.{prec}f}{suffix}"


def _fmt_score_cell(score: Optional[float], status: str = "scored") -> str:
    if status == "raw_only" and score is None:
        return "RAW"
    return _fmt_num(score, 2)


def format_eval_audit_markdown(audit: Mapping[str, Any], *, top_k: int = 10) -> str:
    """Format a Mode-A eval audit into crisp GFM Markdown leading with 0-100 Score + Safety % + Raw J."""
    h = audit["headline"]
    p = audit["pathology_summary"]
    hws = audit.get("hold_window_split")

    step_str = f" | step={audit['step']}" if audit.get("step") is not None else ""
    lines = [
        f"## §3.8 Valve-Mode & Action-Pathology Audit — `{audit.get('label')}`",
        "",
        f"- **Controller**: `{audit.get('controller')}` | **Mode**: `{audit.get('mode')}`{step_str} | **Source**: `{audit.get('source_schema')}`",
        (
            f"- **Headline (Unified 0–100 Ruler)**: "
            f"**Score = {_fmt_num(h.get('score_0_100'), 2)} / 100** | "
            f"**Safety = {_fmt_num(h.get('safe_pct'), 2, '%')}** ({h.get('n_safe_units', 0)}/{h.get('n_units', 0)} units) | "
            f"Raw `J` = {_fmt_num(h.get('mean_op_cost'), 3)} | "
            f"In-Band = {_fmt_num(h.get('mean_in_band_pct'), 2, '%')}"
        ),
    ]

    refs = h.get("refs") or {}
    ref_parts = [f"Hold={_fmt_num(refs.get('hold', 0.0), 1)}"]
    op_ref = refs.get("omniplan") or refs.get("omniplan_dev_full720")
    sm_ref = refs.get("static_mpc") or refs.get("static_mpc_dev_full720")
    if sm_ref is not None:
        ref_parts.append(f"Static-MPC={_fmt_num(sm_ref, 2)}")
    if op_ref is not None:
        ref_parts.append(f"OmniPlan={_fmt_num(op_ref, 2)}")
    ref_parts.append(f"Oracle={_fmt_num(refs.get('oracle', 100.0), 1)}")
    lines.append(f"- **Reference Anchors**: {', '.join(ref_parts)}")

    if h.get("dev_v1_score") is not None or h.get("dev_v2_new3_score") is not None:
        lines.append(
            f"- **Pure-DEV v2 Breakdown**: `dev_v2_score`={_fmt_num(h.get('dev_v2_score'), 2)} | "
            f"`dev_v1_score`={_fmt_num(h.get('dev_v1_score'), 2)} | "
            f"`dev_v2_new3_score`={_fmt_num(h.get('dev_v2_new3_score'), 2)}"
        )

    if isinstance(hws, Mapping) and isinstance(hws.get("quiet33"), Mapping):
        q = hws["quiet33"]
        a = hws.get("active25") if isinstance(hws.get("active25"), Mapping) else {}
        q_part = (
            f"Quiet-{q.get('n', '?')} KO={q.get('knocked_out', '?')}/{q.get('n', '?')} "
            f"(pre32 IB={_fmt_num(q.get('pre32_in_band_pct'), 2, '%')}, pre32 TV={_fmt_num(q.get('pre32_cmd_tv'), 4)})"
        )
        if a and a.get("n"):
            a_part = (
                f" | Active-{a.get('n')} pre32 IB={_fmt_num(a.get('pre32_in_band_pct'), 2, '%')}, "
                f"post96 IB={_fmt_num(a.get('post96_in_band_pct'), 2, '%')}, "
                f"rec={_fmt_num(a.get('recovery_rate_pct'), 1, '%')} ({_fmt_num(a.get('median_recovery_ticks'), 1, 't')})"
            )
        else:
            a_part = ""
        lines.append(f"- **Hold-Window Quiet/Active Split**: {q_part}{a_part}")

    top_p_str = (
        ", ".join(f"`{it['tag']}`={it['units']}" for it in (p.get("top_pathologies") or [])[:6])
        or "none"
    )
    lines.append(
        f"- **Valve-Effort & Pathology Summary**: "
        f"`cmd_tv`={_fmt_num(p.get('mean_tv_mv'), 4)} | "
        f"`act_tv`={_fmt_num(p.get('mean_actuator_tv'), 4)} | "
        f"`BndPark`={_fmt_num(p.get('mean_boundary_park_pct'), 2, '%')} | "
        f"`Clip/Sat`={_fmt_num(p.get('mean_mv_sat_pct'), 2, '%')} | "
        f"Unsafe={h.get('n_unsafe_units', 0)} | Below-Hold={h.get('n_below_hold_units', 0)} | "
        f"Flags: {top_p_str}"
    )

    # Table 1: Per-Suite Score vs. Safety vs. Valve Effort
    lines.extend(
        [
            "",
            "### Per-Suite Score vs. Safety vs. Valve Effort & Pathologies",
            "",
            "| Suite | N | Score (0–100) | Safe % | Raw J | In-Band % | cmd_tv | act_tv | pre32_tv | BndPark % | Clip/Sat % | Flags |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for s in audit.get("suites") or []:
        flags_s = ", ".join(s.get("flags") or ()) or "clean"
        lines.append(
            f"| `{s['suite']}` | {s['n_units']} | {_fmt_score_cell(s.get('score_0_100'), s.get('status', 'scored'))} | "
            f"{_fmt_num(s.get('safe_pct'), 1, '%')} | {_fmt_num(s.get('mean_op_cost'), 3)} | "
            f"{_fmt_num(s.get('mean_in_band_pct'), 1, '%')} | {_fmt_num(s.get('mean_tv_mv'), 4)} | "
            f"{_fmt_num(s.get('mean_actuator_tv'), 4)} | {_fmt_num(s.get('mean_pre32_tv'), 4)} | "
            f"{_fmt_num(s.get('mean_boundary_park_pct'), 2, '%')} | {_fmt_num(s.get('mean_mv_sat_pct'), 2, '%')} | {flags_s} |"
        )

    # Table 2: Top-K Worst-Offender Units
    worst = list(audit.get("worst_offenders") or [])[: int(top_k)]
    if worst:
        lines.extend(
            [
                "",
                f"### Worst-Offender Units (Top {len(worst)})",
                "",
                "| # | Suite | Unit | Regime / Plant | Score (0–100) | Safe | Raw J | In-Band % | cmd_tv | pre32_tv | BndPark % | Pathologies |",
                "| ---: | --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for rank, u in enumerate(worst, start=1):
            safe_s = "OK" if u.get("safe", True) else f"TRIP@{u.get('first_stop_tick')}"
            p_s = ", ".join(u.get("pathologies") or ()) or "clean"
            reg = u.get("regime") or "—"
            lines.append(
                f"| {rank} | `{u['suite']}` | `{u['unit_id']}` | {reg} | {_fmt_num(u.get('score_0_100'), 2)} | "
                f"{safe_s} | {_fmt_num(u.get('op_cost'), 3)} | {_fmt_num(u.get('in_band_pct'), 1, '%')} | "
                f"{_fmt_num(u.get('tv_mv'), 4)} | {_fmt_num(u.get('pre32_tv'), 4)} | "
                f"{_fmt_num(u.get('boundary_park_pct'), 2, '%')} | {p_s} |"
            )

    return "\n".join(lines) + "\n"


def format_comparison_markdown(cmp_doc: Mapping[str, Any], *, top_k: int = 10) -> str:
    """Format a candidate-vs-baseline comparison audit in GFM Markdown (Score + Safety % + Raw J + Valve Diffs)."""
    cand = cmp_doc["candidate"]
    base = cmp_doc["baseline"]
    h = cmp_doc["headline"]
    us = cmp_doc["unit_summary"]

    q_ko_base_s = str(h["quiet_ko_base"]) if h.get("quiet_ko_base") is not None else "—"
    q_ko_cand_s = str(h["quiet_ko_cand"]) if h.get("quiet_ko_cand") is not None else "—"
    q_ko_delta_s = f"{int(h['delta_quiet_ko']):+d}" if h.get("delta_quiet_ko") is not None else "—"

    lines = [
        f"## §3.8 Valve-Mode Comparison: `{cand['label']}` vs. Baseline `{base['label']}`",
        "",
        f"- **Candidate**: `{cand['controller']}` (mode=`{cand['mode']}`, step=`{cand.get('step')}`)",
        f"- **Baseline**: `{base['controller']}` (mode=`{base['mode']}`, step=`{base.get('step')}`)",
        f"- **Score-vs-J Alignment**: `{h['score_vs_j_note']}` (divergent=`{h['score_vs_j_divergent']}`) | "
        f"**Matched Units**: {us['matched_units']} (wins={us['wins']}, losses={us['losses']}, ties={us['ties']})",
        "",
        "### Headline Summary (0–100 Score + Safety % + Raw J + Valve Effort)",
        "",
        f"| Metric | Baseline (`{base['label']}`) | Candidate (`{cand['label']}`) | Delta (Cand − Base) |",
        "| --- | ---: | ---: | ---: |",
        f"| **Score (0–100) ↑** | {_fmt_num(h.get('score_0_100_base'), 2)} | {_fmt_num(h.get('score_0_100_cand'), 2)} | {_fmt_num(h.get('delta_score_0_100'), 2, signed=True)} |",
        f"| **Safety % ↑** | {_fmt_num(h.get('safe_pct_base'), 2, '%')} | {_fmt_num(h.get('safe_pct_cand'), 2, '%')} | {_fmt_num(h.get('delta_safe_pct'), 2, '%', signed=True)} |",
        f"| Raw `J` (Mean Op Cost) ↓ | {_fmt_num(h.get('mean_op_cost_base'), 3)} | {_fmt_num(h.get('mean_op_cost_cand'), 3)} | {_fmt_num(h.get('delta_mean_op_cost'), 3, signed=True)} |",
        f"| In-Band % ↑ | {_fmt_num(h.get('mean_in_band_pct_base'), 2, '%')} | {_fmt_num(h.get('mean_in_band_pct_cand'), 2, '%')} | {_fmt_num(h.get('delta_in_band_pct'), 2, '%', signed=True)} |",
        f"| Quiet KO Units ↓ | {q_ko_base_s} | {q_ko_cand_s} | {q_ko_delta_s} |",
        f"| Quiet `pre32_tv` ↓ | {_fmt_num(h.get('quiet_pre32_tv_base'), 4)} | {_fmt_num(h.get('quiet_pre32_tv_cand'), 4)} | {_fmt_num(h.get('delta_quiet_pre32_tv'), 4, signed=True)} |",
        f"| Mean `cmd_tv` ↓ | {_fmt_num(h.get('mean_tv_mv_base'), 4)} | {_fmt_num(h.get('mean_tv_mv_cand'), 4)} | {_fmt_num(h.get('delta_tv_mv'), 4, signed=True)} |",
        f"| Boundary Park % ↓ | {_fmt_num(h.get('mean_boundary_park_pct_base'), 2, '%')} | {_fmt_num(h.get('mean_boundary_park_pct_cand'), 2, '%')} | {_fmt_num(h.get('delta_boundary_park_pct'), 2, '%', signed=True)} |",
        f"| Clip / MV Sat % ↓ | {_fmt_num(h.get('mean_mv_sat_pct_base'), 2, '%')} | {_fmt_num(h.get('mean_mv_sat_pct_cand'), 2, '%')} | {_fmt_num(h.get('delta_mv_sat_pct'), 2, '%', signed=True)} |",
        "",
        "### Per-Suite Delta Breakdown",
        "",
        "| Suite | Score Base | Score Cand | Δ Score | Safe Base | Safe Cand | Δ Safe | Raw J Base | Raw J Cand | Δ Raw J | Δ cmd_tv | Δ BndPark % | Score-vs-J |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in cmp_doc.get("suite_diffs") or []:
        st = s.get("status", "scored")
        lines.append(
            f"| `{s['suite']}` | {_fmt_score_cell(s.get('score_base'), st)} | {_fmt_score_cell(s.get('score_cand'), st)} | "
            f"{_fmt_num(s.get('delta_score'), 2, signed=True)} | {_fmt_num(s.get('safe_pct_base'), 1, '%')} | "
            f"{_fmt_num(s.get('safe_pct_cand'), 1, '%')} | {_fmt_num(s.get('delta_safe_pct'), 1, '%', signed=True)} | "
            f"{_fmt_num(s.get('op_cost_base'), 3)} | {_fmt_num(s.get('op_cost_cand'), 3)} | "
            f"{_fmt_num(s.get('delta_op_cost'), 3, signed=True)} | {_fmt_num(s.get('delta_tv_mv'), 4, signed=True)} | "
            f"{_fmt_num(s.get('delta_boundary_park_pct'), 2, '%', signed=True)} | {s.get('score_vs_j_note', 'N/A')} |"
        )

    regs = list(cmp_doc.get("top_regressions") or [])[: int(top_k)]
    if regs:
        lines.extend(
            [
                "",
                f"### Top Unit Regressions (Top {len(regs)})",
                "",
                "| Suite | Unit | Regime | Score Base → Cand (Δ) | Raw J Base → Cand (Δ) | Δ cmd_tv | Safe | Cand Pathologies |",
                "| --- | --- | --- | ---: | ---: | ---: | :---: | --- |",
            ]
        )
        for r in regs:
            safe_s = f"{'OK' if r['safe_base'] else 'TRIP'}→{'OK' if r['safe_cand'] else 'TRIP'}"
            p_s = ", ".join(r.get("pathologies_cand") or ()) or "clean"
            lines.append(
                f"| `{r['suite']}` | `{r['unit_id']}` | {r.get('regime') or '—'} | "
                f"{_fmt_num(r.get('score_base'), 2)} → {_fmt_num(r.get('score_cand'), 2)} ({_fmt_num(r.get('delta_score'), 2, signed=True)}) | "
                f"{_fmt_num(r.get('op_cost_base'), 3)} → {_fmt_num(r.get('op_cost_cand'), 3)} ({_fmt_num(r.get('delta_op_cost'), 3, signed=True)}) | "
                f"{_fmt_num(r.get('delta_tv_mv'), 4, signed=True)} | {safe_s} | {p_s} |"
            )

    imps = list(cmp_doc.get("top_improvements") or [])[: int(top_k)]
    if imps:
        lines.extend(
            [
                "",
                f"### Top Unit Improvements (Top {len(imps)})",
                "",
                "| Suite | Unit | Regime | Score Base → Cand (Δ) | Raw J Base → Cand (Δ) | Δ cmd_tv | Safe |",
                "| --- | --- | --- | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in imps:
            safe_s = f"{'OK' if r['safe_base'] else 'TRIP'}→{'OK' if r['safe_cand'] else 'TRIP'}"
            lines.append(
                f"| `{r['suite']}` | `{r['unit_id']}` | {r.get('regime') or '—'} | "
                f"{_fmt_num(r.get('score_base'), 2)} → {_fmt_num(r.get('score_cand'), 2)} ({_fmt_num(r.get('delta_score'), 2, signed=True)}) | "
                f"{_fmt_num(r.get('op_cost_base'), 3)} → {_fmt_num(r.get('op_cost_cand'), 3)} ({_fmt_num(r.get('delta_op_cost'), 3, signed=True)}) | "
                f"{_fmt_num(r.get('delta_tv_mv'), 4, signed=True)} | {safe_s} |"
            )

    return "\n".join(lines) + "\n"


def format_trace_audit_markdown(trace_report: Mapping[str, Any], *, top_k: int = 10) -> str:
    """Format a Mode-B trace pathology report into crisp GFM Markdown."""
    sh = trace_report["shape"]
    rates = trace_report["rates"]
    st = trace_report["summary_stats"]
    flags = trace_report.get("flags") or []

    lines = [
        f"## §3.8 Trace Valve-Pathology Report (`B={sh['batch']}, T={sh['steps']}, N_cv={sh['n_cv']}, M_mv={sh['n_mv']}`)",
        "",
        f"- **Triggered Pathologies**: {', '.join(f'`{f}`' for f in flags) if flags else 'none (clean)'}",
        (
            f"- **Motion & Band Summary**: `tv_cmd`={_fmt_num(st.get('tv_cmd'), 4)} | "
            f"`tv_act`={_fmt_num(st.get('tv_act'), 4)} | "
            f"In-Band={_fmt_num(st.get('in_band_pct'), 2, '%')} | "
            f"Max CV Viol={_fmt_num(st.get('max_cv_viol_norm'), 3)} | "
            f"Quiet TV={_fmt_num(st.get('quiet_chatter_tv'), 4)}"
        ),
        "",
        "| Pathology | Rate | Pct | Status |",
        "| --- | ---: | ---: | :---: |",
    ]
    flag_set = set(flags)
    for name in PATHOLOGY_NAMES:
        val = rates.get(name)
        if val is None:
            lines.append(f"| `{name}` | — | — | n/a |")
        else:
            status = "FLAG" if name in flag_set else "ok"
            lines.append(f"| `{name}` | {float(val):.4f} | {100.0 * float(val):.2f}% | {status} |")

    units = sorted(
        trace_report.get("per_unit") or [],
        key=lambda u: (-float(u.get("severity_score") or 0.0), int(u.get("unit_idx", 0))),
    )[: int(top_k)]
    if units:
        lines.extend(
            [
                "",
                f"### Worst-Offender Trace Units (Top {len(units)})",
                "",
                "| Unit | Primary | Severity | In-Band % | tv_cmd | Flags |",
                "| ---: | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for u in units:
            uf = ", ".join(u.get("flags") or ()) or "clean"
            lines.append(
                f"| {u['unit_idx']} | `{u['primary_pathology']}` | {_fmt_num(u.get('severity_score'), 4)} | "
                f"{_fmt_num(u.get('in_band_pct'), 1, '%')} | {_fmt_num(u.get('tv_cmd'), 4)} | {uf} |"
            )

    return "\n".join(lines) + "\n"


__all__ = [
    "VALVE_AUDIT_JSON_SCHEMA",
    "VALVE_AUDIT_TRACE_SCHEMA",
    "VALVE_AUDIT_COMPARE_SCHEMA",
    "PATHOLOGY_NAMES",
    "PathologyThresholds",
    "DEFAULT_THRESHOLDS",
    "dumps_strict_json",
    "classify_valve_pathologies",
    "audit_eval_json",
    "compare_eval_audits",
    "format_eval_audit_markdown",
    "format_comparison_markdown",
    "format_trace_audit_markdown",
]
