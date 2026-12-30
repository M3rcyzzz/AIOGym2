"""Unit tests for §3.8 Standardized Action-Mode & Valve-Pathology Diagnostics (`aio.valve_audit`).

Covers:
  1. Mode B (`classify_valve_pathologies`): synthetic positive & clean negative controls for ALL 8
     industrial APC valve pathologies + orthogonality checks + PyTorch (incl. BF16) / NumPy parity
     + edge shapes (`(T,)`, `(T, M)`, `(B, T, M)`, `T=1`, `T=2`) + affine gauge invariance.
  2. Mode A (`audit_eval_json`): `eval_full_720_*.json` wrapper, direct `aio-dev-720-diag/1.0` with
     exact `0-100` rescoring, `aio-pure-dev-v2/1.0` 9-track report, §3.8 wired/quiet bundle, and
     generic flat per-unit telemetry JSONs.
  3. Comparison / Diff mode (`compare_eval_audits`): exact deltas, Issue #731 score-vs-J divergence
     flags (`SCORE_UP_J_WORSE`, `SCORE_DOWN_J_BETTER`, `ALIGNED`), pairwise wins/losses/ties, and
     safety transitions.
  4. CLI (`scripts/audit_valve_modes.py`): `--eval-json`, `--compare`, `--top-k`, `--format md|json`,
     and strict RFC-8259 JSON validity (`allow_nan=False`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from aio.valve_audit import (
    PATHOLOGY_NAMES,
    VALVE_AUDIT_COMPARE_SCHEMA,
    VALVE_AUDIT_JSON_SCHEMA,
    VALVE_AUDIT_TRACE_SCHEMA,
    audit_eval_json,
    classify_valve_pathologies,
    compare_eval_audits,
    dumps_strict_json,
    format_comparison_markdown,
    format_eval_audit_markdown,
    format_trace_audit_markdown,
)
from scripts.audit_valve_modes import main as cli_main


# ==============================================================================
# Helpers for Clean Synthetic Rollout Tensors
# ==============================================================================
def _base_clean_trace(B: int = 2, T: int = 64, N: int = 2, M: int = 2) -> dict[str, np.ndarray]:
    """Steady in-band clean plant: zero valve chatter, mid-stroke MV, zero CV error."""
    u = np.full((B, T, M), 50.0, dtype=np.float64)
    y = np.full((B, T, N), 10.0, dtype=np.float64)
    sp = np.full((B, T, N), 10.0, dtype=np.float64)
    return {
        "u_cmd": u.copy(),
        "u_act": u.copy(),
        "y": y,
        "sp": sp,
        "cv_lo": np.full((B, T, N), 9.0, dtype=np.float64),
        "cv_hi": np.full((B, T, N), 11.0, dtype=np.float64),
        "mv_lo": np.full((B, T, M), 0.0, dtype=np.float64),
        "mv_hi": np.full((B, T, M), 100.0, dtype=np.float64),
        "slew_max": np.full((B, T, M), 5.0, dtype=np.float64),
    }


# ==============================================================================
# 1. Mode B: Clean Negative Control & All 8 Pathologies (Positive vs Negative)
# ==============================================================================
def test_mode_b_clean_negative_control_numpy_and_torch() -> None:
    tr = _base_clean_trace(B=2, T=64, N=2, M=2)
    gain_sign = np.eye(2, dtype=np.float64)

    res_np = classify_valve_pathologies(**tr, gain_sign=gain_sign)
    assert res_np["schema"] == VALVE_AUDIT_TRACE_SCHEMA
    assert res_np["flags"] == []
    for name in PATHOLOGY_NAMES:
        assert res_np["rates"][name] == 0.0, f"Expected 0.0 for clean trace on {name}"
    assert res_np["summary_stats"]["in_band_pct"] == 100.0

    # Identical result from PyTorch float32 & bfloat16 tensors
    tr_bf16 = {k: torch.tensor(v, dtype=torch.bfloat16) for k, v in tr.items()}
    res_th = classify_valve_pathologies(**tr_bf16, gain_sign=torch.tensor(gain_sign, dtype=torch.bfloat16))
    for name in PATHOLOGY_NAMES:
        assert res_th["rates"][name] == pytest.approx(res_np["rates"][name], abs=1e-6)


def test_pathology_1_quiet_chatter_positive_and_negative() -> None:
    # Positive: plant is quiet for ticks 0..39, controller dithers +/- 0.5 (0.1 * slew)
    tr = _base_clean_trace(B=1, T=60, N=1, M=1)
    qmask = np.zeros((1, 60), dtype=bool)
    qmask[:, :40] = True
    for t in range(1, 40):
        tr["u_cmd"][0, t, 0] = 50.0 + (0.5 if t % 2 == 1 else 0.0)
        tr["u_act"][0, t, 0] = tr["u_cmd"][0, t, 0]

    pos = classify_valve_pathologies(**tr, quiet_mask=qmask)
    assert pos["rates"]["quiet_chatter"] == pytest.approx(1.0, abs=1e-6)
    assert pos["summary_stats"]["quiet_chatter_tv"] == pytest.approx(0.1, abs=1e-4)
    assert "quiet_chatter" in pos["flags"]

    # Negative: same moves occur ONLY outside quiet_mask (active disturbance window t >= 40)
    tr_neg = _base_clean_trace(B=1, T=60, N=1, M=1)
    tr_neg["y"][0, 40:, 0] = 13.0  # out-of-band active window
    for t in range(40, 60):
        tr_neg["u_cmd"][0, t, 0] = 50.0 - 0.5 * (t - 39)
        tr_neg["u_act"][0, t, 0] = tr_neg["u_cmd"][0, t, 0]
    neg = classify_valve_pathologies(**tr_neg, quiet_mask=qmask)
    assert neg["rates"]["quiet_chatter"] == 0.0
    assert "quiet_chatter" not in neg["flags"]


def test_pathology_2_boundary_park_positive_negative_and_gain_sign() -> None:
    # Positive (no gain_sign): valve pinned at mv_hi=100 while CV is out-of-band (y=14 > cv_hi=11)
    tr = _base_clean_trace(B=1, T=50, N=1, M=1)
    tr["u_cmd"][:] = 100.0
    tr["u_act"][:] = 100.0
    tr["y"][:] = 14.0
    pos = classify_valve_pathologies(**tr)
    assert pos["rates"]["boundary_park"] == pytest.approx(1.0, abs=1e-6)
    assert "boundary_park" in pos["flags"]

    # Positive WITH opposing gain_sign (+1: high u pushes y UP, opposing high y=14)
    pos_opp = classify_valve_pathologies(**tr, gain_sign=np.array([[1.0]]))
    assert pos_opp["rates"]["boundary_park"] == pytest.approx(1.0, abs=1e-6)

    # Negative 1: WITH helpful gain_sign (-1: high u pulls y DOWN, so mv_hi is max helpful effort!)
    neg_help = classify_valve_pathologies(**tr, gain_sign=np.array([[-1.0]]))
    assert neg_help["rates"]["boundary_park"] == 0.0
    assert neg_help["summary_stats"]["boundary_park_any_err"] == pytest.approx(1.0, abs=1e-6)

    # Negative 2: valid economic boundary park while CV is cleanly in-band (y=10 in [9, 11])
    tr_ib = _base_clean_trace(B=1, T=50, N=1, M=1)
    tr_ib["u_cmd"][:] = 100.0
    tr_ib["u_act"][:] = 100.0
    neg_ib = classify_valve_pathologies(**tr_ib)
    assert neg_ib["rates"]["boundary_park"] == 0.0
    assert neg_ib["summary_stats"]["rail_occupancy_rate"] == pytest.approx(1.0, abs=1e-6)


def test_pathology_3_bang_bang_reversal_positive_and_negative() -> None:
    # Positive: rapid +/- 2.0 (0.4 * slew) alternating sign flips every tick
    tr = _base_clean_trace(B=1, T=50, N=1, M=1)
    tr["y"][:] = 12.5  # active window
    for t in range(1, 50):
        tr["u_cmd"][0, t, 0] = 50.0 + (2.0 if t % 2 == 1 else 0.0)
        tr["u_act"][0, t, 0] = tr["u_cmd"][0, t, 0]
    pos = classify_valve_pathologies(**tr)
    assert pos["rates"]["bang_bang_reversal"] == pytest.approx(1.0, abs=1e-6)
    assert "bang_bang_reversal" in pos["flags"]

    # Negative: smooth monotonic ramp (zero sign reversals)
    tr_neg = _base_clean_trace(B=1, T=50, N=1, M=1)
    tr_neg["y"][:] = 12.5
    ramp = np.linspace(40.0, 60.0, 50)
    tr_neg["u_cmd"][0, :, 0] = ramp
    tr_neg["u_act"][0, :, 0] = ramp
    neg = classify_valve_pathologies(**tr_neg)
    assert neg["rates"]["bang_bang_reversal"] == 0.0


def test_pathology_4_wrong_sign_burst_positive_negative_and_optional_gain_sign() -> None:
    # CV is above upper band (y = 14 > cv_hi = 11), positive plant gain (+1):
    # increasing u pushes y HIGHER (wrong sign!), decreasing u pulls y DOWN (right sign!)
    tr_pos = _base_clean_trace(B=1, T=40, N=1, M=1)
    tr_pos["y"][:] = 14.0
    u_wrong = 50.0 + 0.5 * np.arange(40)  # du = +0.5 (0.1 * slew) -> wrong sign!
    tr_pos["u_cmd"][0, :, 0] = u_wrong
    tr_pos["u_act"][0, :, 0] = u_wrong

    # Without gain_sign -> honestly None
    res_none = classify_valve_pathologies(**tr_pos, gain_sign=None)
    assert res_none["rates"]["wrong_sign_burst"] is None
    assert res_none["gain_sign_provided"] is False

    # With gain_sign = +1 -> 100% wrong_sign_burst
    res_pos = classify_valve_pathologies(**tr_pos, gain_sign=np.array([[[1.0]]]))
    assert res_pos["rates"]["wrong_sign_burst"] == pytest.approx(1.0, abs=1e-6)
    assert res_pos["summary_stats"]["wrong_sign_early_rate"] == pytest.approx(1.0, abs=1e-6)
    assert "wrong_sign_burst" in res_pos["flags"]

    # Negative: same plant, controller moves DOWN (right sign!)
    tr_neg = _base_clean_trace(B=1, T=40, N=1, M=1)
    tr_neg["y"][:] = 14.0
    u_right = 50.0 - 0.5 * np.arange(40)
    tr_neg["u_cmd"][0, :, 0] = u_right
    tr_neg["u_act"][0, :, 0] = u_right
    res_neg = classify_valve_pathologies(**tr_neg, gain_sign=np.array([[[1.0]]]))
    assert res_neg["rates"]["wrong_sign_burst"] == 0.0

    # Negative: Hold (du == 0) has 0.0 wrong_sign_burst
    tr_hold = _base_clean_trace(B=1, T=40, N=1, M=1)
    tr_hold["y"][:] = 14.0
    res_hold = classify_valve_pathologies(**tr_hold, gain_sign=np.array([[[1.0]]]))
    assert res_hold["rates"]["wrong_sign_burst"] == 0.0


def test_pathology_5_deadband_drift_orthogonal_to_symmetric_chatter() -> None:
    # Positive: monotonic DC drift (+0.25/tick = 0.05 * slew) while CV stays cleanly in-band
    tr_drift = _base_clean_trace(B=1, T=60, N=1, M=1)
    u_drift = 30.0 + 0.25 * np.arange(60)
    tr_drift["u_cmd"][0, :, 0] = u_drift
    tr_drift["u_act"][0, :, 0] = u_drift
    pos = classify_valve_pathologies(**tr_drift)
    assert pos["rates"]["deadband_drift"] == pytest.approx(1.0, abs=1e-6)
    assert pos["summary_stats"]["deadband_dc_coherence"] == pytest.approx(1.0, abs=1e-6)
    assert "deadband_drift" in pos["flags"]

    # Multi-segment positive: drifts + in first quiet window and - in second quiet window (must NOT cancel!)
    tr_two = _base_clean_trace(B=1, T=60, N=1, M=1)
    tr_two["y"][0, 25:35, 0] = 14.0  # brief OOB excursion splits in-band into two segments
    u2 = np.full(60, 50.0)
    for t in range(1, 25):
        u2[t] = u2[t - 1] + 0.25
    u2[25:35] = u2[24]
    for t in range(35, 60):
        u2[t] = u2[t - 1] - 0.25
    tr_two["u_cmd"][0, :, 0] = u2
    tr_two["u_act"][0, :, 0] = u2
    pos_two = classify_valve_pathologies(**tr_two)
    assert pos_two["rates"]["deadband_drift"] > 0.90

    # Negative / Orthogonality check: pure symmetric chatter (+/- 0.5 alternating) in-band ->
    # high quiet_chatter + high bang_bang_reversal, but NEAR-ZERO deadband_drift!
    tr_chat = _base_clean_trace(B=1, T=61, N=1, M=1)
    for t in range(1, 61):
        tr_chat["u_cmd"][0, t, 0] = 50.0 + (0.5 if t % 2 == 1 else 0.0)
        tr_chat["u_act"][0, t, 0] = tr_chat["u_cmd"][0, t, 0]
    res_chat = classify_valve_pathologies(**tr_chat)
    assert res_chat["rates"]["quiet_chatter"] == pytest.approx(1.0, abs=1e-6)
    assert res_chat["rates"]["bang_bang_reversal"] == pytest.approx(1.0, abs=1e-6)
    assert res_chat["rates"]["deadband_drift"] < 0.02


def test_pathology_6_saturated_windup_positive_and_negative() -> None:
    # Positive 1: u_cmd overruns upper rail mv_hi=100 while u_act is clipped at 100
    tr_over = _base_clean_trace(B=1, T=40, N=1, M=1)
    tr_over["y"][:] = 13.0
    tr_over["u_cmd"][0, :, 0] = np.linspace(102.0, 140.0, 40)
    tr_over["u_act"][0, :, 0] = 100.0
    pos1 = classify_valve_pathologies(**tr_over)
    assert pos1["rates"]["saturated_windup"] == pytest.approx(1.0, abs=1e-6)
    assert "saturated_windup" in pos1["flags"]

    # Positive 2: u_act stuck mid-stroke at 50 while u_cmd monotonically winds up from 60 -> 95
    tr_stuck = _base_clean_trace(B=1, T=40, N=1, M=1)
    tr_stuck["y"][:] = 13.0
    tr_stuck["u_act"][0, :, 0] = 50.0
    tr_stuck["u_cmd"][0, :, 0] = np.linspace(60.0, 95.0, 40)
    pos2 = classify_valve_pathologies(**tr_stuck)
    assert pos2["rates"]["saturated_windup"] > 0.90

    # Negative: healthy 1st-order actuator lag following a smooth command inside [0, 100]
    tr_lag = _base_clean_trace(B=1, T=60, N=1, M=1)
    tr_lag["y"][:] = 13.0
    u_cmd = np.concatenate([np.full(5, 50.0), np.linspace(50.0, 70.0, 20), np.full(35, 70.0)])
    u_act = np.zeros_like(u_cmd)
    u_act[0] = u_cmd[0]
    for t in range(1, 60):
        u_act[t] = u_act[t - 1] + 0.5 * (u_cmd[t] - u_act[t - 1])
    tr_lag["u_cmd"][0, :, 0] = u_cmd
    tr_lag["u_act"][0, :, 0] = u_act
    neg = classify_valve_pathologies(**tr_lag)
    assert neg["rates"]["saturated_windup"] == 0.0
    assert neg["rates"]["wired_sp_valve_fighting"] == 0.0


def test_pathology_7_wired_sp_valve_fighting_positive_and_negative() -> None:
    # Positive 1: 180-deg anti-phase oscillation between u_cmd (SP) and u_act (inner valve) inside limits
    tr_anti = _base_clean_trace(B=1, T=64, N=1, M=1)
    tr_anti["y"][:] = 12.5
    tt = np.arange(64, dtype=np.float64)
    wave = 10.0 * np.sin(2.0 * np.pi * tt / 16.0)
    tr_anti["u_cmd"][0, :, 0] = 50.0 + wave
    tr_anti["u_act"][0, :, 0] = 50.0 - wave
    pos_anti = classify_valve_pathologies(**tr_anti)
    assert pos_anti["rates"]["wired_sp_valve_fighting"] > 0.80
    assert pos_anti["summary_stats"]["cmd_act_corr"] < -0.95
    assert pos_anti["rates"]["saturated_windup"] == 0.0  # cleanly orthogonal to windup!
    assert "wired_sp_valve_fighting" in pos_anti["flags"]

    # Positive 2: 90-deg quadrature phase lag oscillation (~50% opposing ticks)
    tr_quad = _base_clean_trace(B=1, T=64, N=1, M=1)
    tr_quad["y"][:] = 12.5
    tr_quad["u_cmd"][0, :, 0] = 50.0 + 10.0 * np.sin(2.0 * np.pi * tt / 16.0)
    tr_quad["u_act"][0, :, 0] = 50.0 + 10.0 * np.sin(2.0 * np.pi * tt / 16.0 - 0.5 * np.pi)
    pos_quad = classify_valve_pathologies(**tr_quad)
    assert 0.35 <= pos_quad["rates"]["wired_sp_valve_fighting"] <= 0.65

    # Negative: tight in-phase tracking
    tr_sync = _base_clean_trace(B=1, T=64, N=1, M=1)
    tr_sync["y"][:] = 12.5
    tr_sync["u_cmd"][0, :, 0] = 50.0 + wave
    tr_sync["u_act"][0, :, 0] = 50.0 + wave
    neg = classify_valve_pathologies(**tr_sync)
    assert neg["rates"]["wired_sp_valve_fighting"] == 0.0


def test_pathology_8_slew_rate_clipping_positive_and_negative() -> None:
    # Positive: |du_cmd| == 4.9 >= 0.95 * 5.0 (= 4.75) every tick
    tr_pos = _base_clean_trace(B=1, T=20, N=1, M=1)
    tr_pos["y"][:] = 13.0
    u_fast = 5.0 + 4.9 * np.arange(20)
    tr_pos["u_cmd"][0, :, 0] = u_fast
    tr_pos["u_act"][0, :, 0] = u_fast
    pos = classify_valve_pathologies(**tr_pos)
    assert pos["rates"]["slew_rate_clipping"] == pytest.approx(1.0, abs=1e-6)
    assert "slew_rate_clipping" in pos["flags"]

    # Negative: |du_cmd| == 2.0 (0.40 * slew_max < 0.95)
    tr_neg = _base_clean_trace(B=1, T=20, N=1, M=1)
    tr_neg["y"][:] = 13.0
    u_mod = 10.0 + 2.0 * np.arange(20)
    tr_neg["u_cmd"][0, :, 0] = u_mod
    tr_neg["u_act"][0, :, 0] = u_mod
    neg = classify_valve_pathologies(**tr_neg)
    assert neg["rates"]["slew_rate_clipping"] == 0.0


def test_mode_b_edge_shapes_masks_gauge_invariance_and_markdown() -> None:
    # 1D SISO (T,) and short horizons T=1, T=2
    r1 = classify_valve_pathologies(
        u_cmd=[50.0], u_act=[50.0], y=[10.0], sp=[10.0],
        cv_lo=9.0, cv_hi=11.0, mv_lo=0.0, mv_hi=100.0, slew_max=5.0,
    )
    assert r1["shape"] == {"batch": 1, "steps": 1, "n_cv": 1, "n_mv": 1}
    assert r1["rates"]["slew_rate_clipping"] == 0.0

    r2 = classify_valve_pathologies(
        u_cmd=[50.0, 55.0], u_act=[50.0, 55.0], y=[14.0, 14.0], sp=[10.0, 10.0],
        cv_lo=9.0, cv_hi=11.0, mv_lo=0.0, mv_hi=100.0, slew_max=5.0, gain_sign=1.0,
    )
    assert r2["rates"]["slew_rate_clipping"] == pytest.approx(1.0)
    assert r2["rates"]["wrong_sign_burst"] == pytest.approx(1.0)
    assert r2["rates"]["bang_bang_reversal"] == 0.0  # T=2 has < 2 consecutive diffs

    # Affine gauge invariance (e.g. degC -> K shift + scale on CV, and 10x scale on MV)
    tr = _base_clean_trace(B=2, T=40, N=2, M=2)
    tr["y"][0, :, 0] = 13.0
    tr["u_cmd"][0, :, 0] = 50.0 + np.sin(np.arange(40)) * 4.9
    tr["u_act"][0, :, 0] = 50.0 - np.sin(np.arange(40)) * 4.9
    tr["u_cmd"][1, :, 1] = 20.0 + 0.3 * np.arange(40)
    tr["u_act"][1, :, 1] = tr["u_cmd"][1, :, 1]
    g = np.eye(2)

    base_res = classify_valve_pathologies(**tr, gain_sign=g)
    tr_scaled = {
        "u_cmd": tr["u_cmd"] * 10.0 + 200.0,
        "u_act": tr["u_act"] * 10.0 + 200.0,
        "mv_lo": tr["mv_lo"] * 10.0 + 200.0,
        "mv_hi": tr["mv_hi"] * 10.0 + 200.0,
        "slew_max": tr["slew_max"] * 10.0,
        "y": tr["y"] * 1.8 + 273.15,
        "sp": tr["sp"] * 1.8 + 273.15,
        "cv_lo": tr["cv_lo"] * 1.8 + 273.15,
        "cv_hi": tr["cv_hi"] * 1.8 + 273.15,
    }
    scaled_res = classify_valve_pathologies(**tr_scaled, gain_sign=g)
    for name in PATHOLOGY_NAMES:
        assert scaled_res["rates"][name] == pytest.approx(base_res["rates"][name], abs=1e-6)

    # Strict JSON & Markdown rendering
    js = dumps_strict_json(base_res)
    assert json.loads(js)["schema"] == VALVE_AUDIT_TRACE_SCHEMA
    md = format_trace_audit_markdown(base_res, top_k=2)
    assert "wired_sp_valve_fighting" in md and "deadband_drift" in md


# ==============================================================================
# 2. Mode A: JSON Eval Artifact Audit (All Supported Schemas)
# ==============================================================================
def _make_dev720_unit(
    idx: int,
    *,
    loss: float,
    in_band_pct: float = 80.0,
    cmd_tv: float = 0.02,
    act_tv: float = 0.02,
    pre32_ib: float = 100.0,
    pre32_tv: float = 0.002,
    bnd_pct: float = 0.0,
    clip_pct: float = 0.0,
    terminated: bool = False,
    first_stop_tick: Any = None,
    family: str = "standard_v2",
) -> dict[str, Any]:
    w_full = {
        "slot": "full",
        "label": "0-720",
        "start_tick": 0,
        "end_tick": 720,
        "n_ticks": 720,
        "loss": loss,
        "scored_loss": loss,
        "in_band_pct": in_band_pct,
        "scored_in_band_pct": in_band_pct,
        "terminated": terminated,
        "terminated_in_window": terminated,
        "first_trip_tick": first_stop_tick,
        "first_fail_tick": None,
        "first_stop_tick": first_stop_tick,
        "cmd_tv": cmd_tv,
        "actuator_tv": act_tv,
        "boundary_push_out_rate_pct": bnd_pct,
        "pre_clip_mean_abs_cmd": cmd_tv,
        "post_clip_mean_abs_cmd": cmd_tv * (1.0 - clip_pct / 100.0),
        "clip_eat_frac_pct": clip_pct,
    }
    return {
        "unit_idx": idx,
        "k_first": 32,
        "active_cv_rows": 4,
        "active_mvs": 2,
        "is_integrating": False,
        "has_zone_cv": True,
        "cumulative_cost": loss * 720.0,
        "family": family,
        "windows": {"0-720": w_full},
        "events": {
            "first_disturbance": {
                "detected": True,
                "event_tick": 48,
                "pre_32": {"in_band_pct": pre32_ib, "cmd_tv": pre32_tv, "loss": 0.05},
                "post_32": {"in_band_pct": in_band_pct, "cmd_tv": cmd_tv, "loss": loss},
                "post_96": {"in_band_pct": in_band_pct, "cmd_tv": cmd_tv, "loss": loss},
                "recovered": not terminated,
                "recovery_ticks": 40 if not terminated else None,
            }
        },
    }


def _make_dev720_wrapper_from_refs(loss_scale: float = 0.5, trip_unit0: bool = False) -> dict[str, Any]:
    """Build a valid full_720 wrapper matching dev_bench_refs.json unit counts."""
    from aio.m4.dev_diag_720 import BLIND_PRIMARY_ARMS, load_dev_bench_refs

    refs = load_dev_bench_refs()
    full_suites = refs["modes"]["full_720"]["suites"]
    suites_out: dict[str, Any] = {}

    for sname, sref in full_suites.items():
        if sname == "dev-blind-12x5":
            arms_out: dict[str, Any] = {}
            for aname in BLIND_PRIMARY_ARMS:
                aref = sref["arms"][aname]
                h_l = aref["hold_losses"]
                o_l = aref["oracle_losses"]
                units = [
                    _make_dev720_unit(
                        i,
                        loss=o_l[i] + loss_scale * max(h_l[i] - o_l[i], 0.0),
                        cmd_tv=0.03,
                        act_tv=0.03,
                    )
                    for i in range(len(h_l))
                ]
                mean_l = float(np.mean([u["windows"]["0-720"]["loss"] for u in units]))
                arms_out[aname] = {
                    "n_units": len(units),
                    "steps": 720,
                    "full_window_label": "0-720",
                    "wired": False,
                    "windows": {
                        "0-720": {
                            "slot": "full",
                            "mean_loss": mean_l,
                            "safe_pct": 100.0,
                            "in_band_pct": 80.0,
                            "cmd_tv": 0.03,
                            "actuator_tv": 0.03,
                            "boundary_push_out_rate_pct": 0.2,
                            "clip_eat_frac_pct": 0.1,
                        }
                    },
                    "units": units,
                }
            suites_out[sname] = {
                "kind": "blind_counterfactual",
                "n_units": 16,
                "steps": 720,
                "arm_order": list(BLIND_PRIMARY_ARMS),
                "arms": arms_out,
            }
        else:
            h_l = sref["hold_losses"]
            o_l = sref["oracle_losses"]
            first_quiet_idx = next(
                (qi for qi, qf in enumerate(sref["hold_pre32_in_band"]) if qf), None
            )
            units = []
            for i in range(len(h_l)):
                do_trip = trip_unit0 and sname == "dev-linear-12x5" and i == 0
                uloss = 500.0 if do_trip else (o_l[i] + loss_scale * max(h_l[i] - o_l[i], 0.0))
                plant_ko = sname == "dev-linear-12x5" and first_quiet_idx is not None and i == first_quiet_idx
                units.append(
                    _make_dev720_unit(
                        i,
                        loss=uloss,
                        in_band_pct=10.0 if do_trip else 82.0,
                        cmd_tv=0.14 if (sname == "dev-wired-normal-12x5" and i == 0) else 0.025,
                        act_tv=0.04 if (sname == "dev-wired-normal-12x5" and i == 0) else 0.025,
                        pre32_ib=95.0 if plant_ko else 100.0,
                        pre32_tv=0.022 if plant_ko else 0.002,
                        bnd_pct=6.5 if (sname == "dev-fault-12x5" and i == 0) else 0.1,
                        clip_pct=8.0 if (sname == "dev-fault-12x5" and i == 0) else 0.05,
                        terminated=do_trip,
                        first_stop_tick=111 if do_trip else None,
                    )
                )
            mean_l = float(np.mean([u["windows"]["0-720"]["loss"] for u in units]))
            safe_p = 100.0 * sum(1 for u in units if not u["windows"]["0-720"]["terminated"]) / len(units)
            suites_out[sname] = {
                "n_units": len(units),
                "steps": 720,
                "full_window_label": "0-720",
                "wired": sname in ("dev-wired-normal-12x5", "dev-fault-12x5"),
                "windows": {
                    "0-720": {
                        "slot": "full",
                        "mean_loss": mean_l,
                        "safe_pct": safe_p,
                        "in_band_pct": 80.0,
                        "cmd_tv": 0.03,
                        "actuator_tv": 0.025,
                        "boundary_push_out_rate_pct": 0.5,
                        "clip_eat_frac_pct": 0.3,
                    }
                },
                "units": units,
            }

    return {
        "step": 200,
        "report": {
            "schema": "aio-dev-720-diag/1.0",
            "pure_dev_only": True,
            "frozen_eval_touched": False,
            "controller": {"name": "synthetic-m6-test", "class": "TestCtl"},
            "config": {"steps": 720, "n_scale": 1.0},
            "saturation_summary": {
                "mean_boundary_push_out_rate_pct": 0.5,
                "mean_late_boundary_push_out_rate_pct": 0.7,
                "mean_clip_eat_frac_pct": 0.3,
            },
            "suites": suites_out,
        },
    }


def test_mode_a_dev720_wrapper_and_exact_rescoring() -> None:
    wrapper = _make_dev720_wrapper_from_refs(loss_scale=0.5, trip_unit0=True)
    audit = audit_eval_json(wrapper, top_k=5, label="cand_step200")
    assert audit["schema"] == VALVE_AUDIT_JSON_SCHEMA
    assert audit["step"] == 200
    assert audit["headline"]["score_0_100"] is not None
    assert audit["headline"]["safe_pct"] < 100.0
    assert audit["headline"]["n_unsafe_units"] == 1
    assert audit["hold_window_split"] is not None
    assert audit["hold_window_split"]["quiet33"]["knocked_out"] >= 1

    # Worst offender #1 MUST be the tripped unsafe unit
    top1 = audit["worst_offenders"][0]
    assert top1["suite"] == "dev-linear-12x5"
    assert top1["unit_id"] == "u0"
    assert top1["safe"] is False
    assert "UNSAFE_TRIP" in top1["pathologies"]

    # Pathology tags fire on planted fault/wired/quiet units
    counts = audit["pathology_summary"]["pathology_counts"]
    assert counts.get("UNSAFE_TRIP", 0) == 1
    assert counts.get("BOUNDARY_PARK", 0) >= 1
    assert counts.get("MV_SAT_CLIP", 0) >= 1
    assert counts.get("WIRED_FIGHT", 0) >= 1
    assert counts.get("QUIET_KO", 0) >= 1

    # dev-mech-train6 stays RAW at suite level while still reporting safety & raw J
    mech_row = next(s for s in audit["suites"] if s["suite"] == "dev-mech-train6")
    assert mech_row["status"] == "raw_only"
    assert mech_row["score_0_100"] is None
    assert mech_row["safe_pct"] == 100.0

    # Strict JSON & Markdown
    _ = json.loads(dumps_strict_json(audit))
    md = format_eval_audit_markdown(audit, top_k=5)
    assert "Score (0–100)" in md and "Safe %" in md and "Raw J" in md and "UNSAFE_TRIP" in md


def test_mode_a_dev_v2_schema() -> None:
    doc = {
        "schema": "aio-pure-dev-v2/1.0",
        "controller": {"name": "aio-m6-v2-test"},
        "config": {"mode": "only_new3_full"},
        "dev_v1_score": None,
        "dev_v2_new3_score": 61.5,
        "dev_v2_score": 61.5,
        "safe_pct": 95.0,
        "tracks": {
            "dev-siso-1x1": {
                "group": "new3_v2", "status": "scored", "bench_score": 72.0, "safe_pct": 100.0,
                "n_units": 2, "mean_loss": 3.5,
            },
            "dev-stitch-n48": {
                "group": "new3_v2", "status": "scored", "bench_score": 55.0, "safe_pct": 100.0, "n_units": 2,
            },
            "dev-invariance-adaptation": {
                "group": "new3_v2", "status": "scored", "bench_score": 57.5, "safe_pct": 100.0, "n_units": 2,
                "probe_a_variants": {"unit_affine": {"bench_score": 60.0, "safe_pct": 100.0, "mean_loss": 5.0}},
                "probe_b_probes": {"real_slower_valve": {"bench_score": 55.0, "safe_pct": 100.0, "mean_loss": 8.0}},
            },
        },
        "details": {
            "dev_siso_1x1": {
                "units": [
                    {"category": "standard_v2", "unit_idx": 0, "loss": 2.0, "safe": True, "score": 95.0},
                    {"category": "boundary_park", "unit_idx": 0, "loss": 5.0, "safe": True, "score": 49.0},
                ]
            },
            "dev_stitch_n48": {
                "modes": {
                    "U2": {
                        "units": [
                            {"label": "standard_v2[0]", "score_n48": 60.0, "loss_n48": 4.2, "safe_n48": True},
                            {"label": "boundary_park[0]", "score_n48": 50.0, "loss_n48": 7.8, "safe_n48": True},
                        ]
                    }
                }
            },
        },
    }
    audit = audit_eval_json(doc, top_k=5)
    assert audit["headline"]["score_0_100"] == pytest.approx(61.5)
    assert audit["headline"]["safe_pct"] == pytest.approx(95.0)
    assert len(audit["suites"]) == 3
    assert len(audit["units"]) == 6
    md = format_eval_audit_markdown(audit, top_k=5)
    assert "dev-siso-1x1" in md and "dev-stitch-n48" in md and "dev-invariance-adaptation" in md


def test_mode_a_flat_custom_telemetry_and_s38_bundle() -> None:
    # Flat unit list with canonical telemetry keys including NaN sanitization
    flat = {
        "controller": "flat-ctl",
        "units": [
            {
                "suite": "custom-12x5", "unit_id": "u0", "score_0_100": 82.5, "op_cost": 1.2,
                "safe": True, "in_band": 0.94, "tv_mv": 0.015, "quiet_chatter": 0.01,
                "pre32_ib": 1.0, "pre32_tv": 0.002, "boundary_park": 0.0, "max_viol": 0.1, "mv_sat": 0.0,
            },
            {
                "suite": "custom-12x5", "unit_id": "u1", "score_0_100": -12.0, "op_cost": 88.4,
                "safe": True, "in_band": 0.42, "tv_mv": 0.18, "quiet_chatter": 0.25,
                "pre32_ib": 0.85, "pre32_tv": 0.04, "boundary_park": 0.35, "max_viol": float("nan"), "mv_sat": 0.22,
            },
        ],
    }
    audit = audit_eval_json(flat, top_k=5)
    assert audit["headline"]["score_0_100"] == pytest.approx(35.25)
    assert audit["headline"]["safe_pct"] == pytest.approx(100.0)
    u1 = audit["worst_offenders"][0]
    assert u1["unit_id"] == "u1"
    assert u1["boundary_park_pct"] == pytest.approx(35.0)
    assert u1["mv_sat_pct"] == pytest.approx(22.0)
    assert u1["max_viol"] is None  # NaN sanitized cleanly
    assert {"QUIET_CHATTER", "BOUNDARY_PARK", "MV_SAT_CLIP", "HIGH_VALVE_TV", "BELOW_HOLD"} <= set(u1["pathologies"])
    _ = json.loads(dumps_strict_json(audit))

    # §3.8 wired/quiet bundle schema
    s38 = {
        "ckpt": "m62_step350.pt",
        "dev_wired_normal_12x5": {
            "overall": {
                "n_units": 2, "bench_score": 25.0, "raw_loss": 65.0, "safe_pct": 100.0,
                "outer_pi_combat_pct": 4.2, "slew_sat_pct": 1.5, "mean_cmd_tv": 0.12, "mean_drv_tv": 0.08,
            },
            "per_unit": [
                {"u": 0, "stratum": "direct", "score": 80.0, "loss": 10.0, "safe": True, "mean_cmd_tv": 0.02, "mean_drv_tv": 0.02, "slew_sat_pct": 0.0},
                {"u": 1, "stratum": "outer_pi_sp", "score": -30.0, "loss": 120.0, "safe": True, "mean_cmd_tv": 0.22, "mean_drv_tv": 0.14, "outer_pi_combat_pct": 8.4, "slew_sat_pct": 3.0},
            ],
        },
        "quiet33": {"n_units": 33, "ko": 4, "pre32_ib_pct": 99.1, "pre32_tv": 0.008, "per_unit": []},
    }
    audit_s38 = audit_eval_json(s38)
    assert audit_s38["source_schema"] == "aio-s38-bundle/1.0"
    assert audit_s38["pathology_summary"]["quiet_ko"] == 4
    assert "WIRED_FIGHT" in audit_s38["worst_offenders"][0]["pathologies"]


# ==============================================================================
# 3. Diff / Comparison Mode & Issue #731 Score-vs-J Divergence + CLI
# ==============================================================================
def test_compare_eval_audits_and_score_vs_j_divergence() -> None:
    # Candidate improves 0-100 score (+5.0) while worsening mean raw J (+10.0) -> SCORE_UP_J_WORSE!
    base = {
        "controller": "baseline-A",
        "units": [
            {"suite": "s1", "unit_id": "u0", "score_0_100": 50.0, "op_cost": 10.0, "safe": True, "tv_mv": 0.05},
            {"suite": "s1", "unit_id": "u1", "score_0_100": 50.0, "op_cost": 10.0, "safe": True, "tv_mv": 0.05},
        ],
    }
    cand = {
        "controller": "candidate-B",
        "units": [
            {"suite": "s1", "unit_id": "u0", "score_0_100": 65.0, "op_cost": 5.0, "safe": True, "tv_mv": 0.03},
            {"suite": "s1", "unit_id": "u1", "score_0_100": 45.0, "op_cost": 35.0, "safe": False, "tv_mv": 0.12},
        ],
    }
    cmp_doc = compare_eval_audits(cand, base, top_k=5, candidate_label="B", baseline_label="A")
    assert cmp_doc["schema"] == VALVE_AUDIT_COMPARE_SCHEMA
    assert cmp_doc["headline"]["delta_score_0_100"] == pytest.approx(5.0)
    assert cmp_doc["headline"]["delta_mean_op_cost"] == pytest.approx(10.0)
    assert cmp_doc["headline"]["score_vs_j_divergent"] is True
    assert cmp_doc["headline"]["score_vs_j_note"] == "SCORE_UP_J_WORSE"
    assert cmp_doc["headline"]["delta_safe_pct"] == pytest.approx(-50.0)
    assert cmp_doc["unit_summary"]["wins"] == 1
    assert cmp_doc["unit_summary"]["losses"] == 1
    assert len(cmp_doc["unit_summary"]["safety_transitions"]) == 1
    assert cmp_doc["unit_summary"]["safety_transitions"][0]["transition"] == "NEW_UNSAFE_TRIP"
    assert cmp_doc["top_regressions"][0]["unit_id"] == "u1"
    assert cmp_doc["top_improvements"][0]["unit_id"] == "u0"

    # Reverse direction -> SCORE_DOWN_J_BETTER
    cmp_rev = compare_eval_audits(base, cand, top_k=5)
    assert cmp_rev["headline"]["score_vs_j_divergent"] is True
    assert cmp_rev["headline"]["score_vs_j_note"] == "SCORE_DOWN_J_BETTER"

    md = format_comparison_markdown(cmp_doc, top_k=5)
    assert "SCORE_UP_J_WORSE" in md and "Score (0–100)" in md and "Safety %" in md and "Raw `J`" in md


def test_cli_single_and_compare_md_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p_base = tmp_path / "base_720.json"
    p_cand = tmp_path / "cand_720.json"
    p_base.write_text(json.dumps(_make_dev720_wrapper_from_refs(loss_scale=0.6, trip_unit0=False)), encoding="utf-8")
    p_cand.write_text(json.dumps(_make_dev720_wrapper_from_refs(loss_scale=0.4, trip_unit0=False)), encoding="utf-8")

    # 1. Single MD mode
    rc = cli_main(["--eval-json", str(p_cand), "--top-k", "5", "--format", "md"])
    assert rc == 0
    out_md = capsys.readouterr().out
    assert "Score (0–100)" in out_md
    assert "Safe %" in out_md
    assert "Raw J" in out_md
    assert "Worst-Offender Units (Top 5)" in out_md

    # 2. Single JSON mode
    rc = cli_main(["--eval-json", str(p_cand), "--top-k", "3", "--format", "json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema"] == VALVE_AUDIT_JSON_SCHEMA
    assert len(parsed["worst_offenders"]) == 3
    assert parsed["headline"]["score_0_100"] is not None

    # 3. Compare MD mode
    rc = cli_main(["--eval-json", str(p_cand), "--compare", str(p_base), "--top-k", "5", "--format", "md"])
    assert rc == 0
    cmp_md = capsys.readouterr().out
    assert "§3.8 Valve-Mode Comparison" in cmp_md
    assert "Delta (Cand − Base)" in cmp_md
    assert "Score (0–100)" in cmp_md
    assert "Safety %" in cmp_md

    # 4. Compare JSON mode with --out and --quiet
    out_file = tmp_path / "cmp.json"
    rc = cli_main([
        "--eval-json", str(p_cand),
        "--compare", str(p_base),
        "--top-k", "5",
        "--format", "json",
        "--out", str(out_file),
        "--quiet",
    ])
    assert rc == 0
    assert capsys.readouterr().out == ""
    cmp_json = json.loads(out_file.read_text(encoding="utf-8"))
    assert cmp_json["schema"] == VALVE_AUDIT_COMPARE_SCHEMA
    assert cmp_json["headline"]["delta_score_0_100"] > 0.0
    assert cmp_json["headline"]["delta_mean_op_cost"] < 0.0
    assert cmp_json["headline"]["score_vs_j_note"] == "ALIGNED"
