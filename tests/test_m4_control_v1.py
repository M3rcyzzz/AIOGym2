"""Unit & mixed-loop replay tests for `aio.control/v1` and 8-track frozen bench completeness (#554)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from aio.frozen_eval import CANONICAL_8_TRACK_NAMES, summarize_bench_eval
from aio.m4.control_v1 import (
    ADAPTER_VERSION,
    FOUR_WAY_FIELD_MAPPING,
    INTERFACE_VERSION,
    ControlV1Capabilities,
    ControlV1Session,
    apply_v1_move,
    compute_v1_available_travel,
    legacy_m4_action_to_v1_move,
)
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.handoff import Channel


def _heater_01_point_table() -> dict:
    """Exact Issue #554 mixed `pid_sp` + `direct` point table (`heater_01`)."""
    return {
        "version": "aio.control/v1",
        "id": "heater_01",
        "revision": "7",
        "period_s": 10,
        "max_age_s": 20,
        "ttl_s": 5,
        "cv": {
            "temperature": {
                "pv": "TI101.PV",
                "unit": "°C",
                "range": [0, 150],
                "target": 80,
                "tolerance": 0.5,
                "limits": {"low": 65, "high": 92},
                "priority": 1,
            }
        },
        "mv": {
            "steam": {
                "kind": "pid_sp",
                "command": "FIC201.REMOTE_SP",
                "applied": "FIC201.SP",
                "actual": "FIC201.PV",
                "pid_output": "FIC201.OUT_PCT",
                "mode": "FIC201.MODE",
                "write_allowed": "FIC201.APC_OK",
                "unit": "t/h",
                "range": [0, 100],
                "limits": {"low": 20, "high": 80},
                "max_step": 2,
                "max_rate": 0.2,
                "resolution": 0.1,
            },
            "cooling": {
                "kind": "direct",
                "command": "FV301.CMD",
                "applied": "FV301.ACTIVE_CMD",
                "actual": "FV301.POS",
                "mode": "FV301.MODE",
                "write_allowed": "FV301.APC_OK",
                "unit": "%",
                "range": [0, 100],
                "limits": {"low": 5, "high": 95},
                "max_step": {"down": 4, "up": 3},
                "resolution": 0.5,
            },
        },
        "dv": {
            "feed_temp": {
                "pv": "TI001.PV",
                "unit": "°C",
                "range": [0, 100],
                "max_age_s": 45,
            }
        },
        "links": [
            {
                "from": "steam",
                "to": "temperature",
                "direction": "positive",
                "delay_s": 15,
                "response": {
                    "input_change": 2,
                    "points": [
                        {"after_s": 30, "output_change": 0.3},
                        {"after_s": 60, "output_change": 0.8},
                    ],
                },
                "source": "test",
                "measured_at": "2026-08-10T09:00:00Z",
                "known_at": "2026-08-12T10:00:00Z",
            },
            {
                "from": "cooling",
                "to": "temperature",
                "direction": "negative",
                "source": "engineering",
            },
        ],
    }


def test_issue_554_legacy_near_limit_migration_and_zero_travel() -> None:
    """Exact Issue #554 migration case: applied=79.6, hi=80, max_step=2, old a=+0.5 -> proposed=80, v1 move=+1.0."""
    ch = Channel(name="steam", role="sp", units="t/h", lo=20.0, hi=80.0, step=2.0, quantum=0.1, seconds_stale=20.0)
    res = legacy_m4_action_to_v1_move(ch, applied_base=79.6, raw_action=0.5, elapsed_s=10.0)
    assert res["status"] == "suggest"
    assert res["base"] == pytest.approx(79.6)
    assert res["proposed"] == pytest.approx(80.0)
    assert res["delta"] == pytest.approx(0.4)
    # Critical #554 check: v1 move MUST be +1.0 (0.4 / 0.4), NOT naive +0.5 (which would yield 79.8!).
    assert res["move"] == pytest.approx(1.0)

    # Zero available travel (pinned at upper limit, downward blocked) must NEVER divide by zero.
    res_zero = legacy_m4_action_to_v1_move(ch, applied_base=80.0, raw_action=0.8, elapsed_s=10.0, allow_down=False)
    assert res_zero["status"] == "hold"
    assert res_zero["move"] == 0.0 and res_zero["delta"] == 0.0
    assert res_zero["reason"] == "zero_available_travel"

    # Directional travel & resolution quantization (never overshoots delta_raw).
    dn, up = compute_v1_available_travel(
        30.0, low=5.0, high=95.0, max_step={"down": 4.0, "up": 3.0}, max_rate=None, elapsed_s=10.0
    )
    assert dn == pytest.approx(4.0) and up == pytest.approx(3.0)
    prop, delta, reason = apply_v1_move(30.0, -0.5, down_avail=dn, up_avail=up, low=5.0, high=95.0, resolution=0.5)
    assert prop == pytest.approx(28.0) and delta == pytest.approx(-2.0) and reason is None

    # Quantized-to-zero must explicitly distinguish from active_hold.
    prop_q, delta_q, reason_q = apply_v1_move(30.0, 0.05, down_avail=dn, up_avail=up, low=5.0, high=95.0, resolution=0.5)
    assert prop_q == pytest.approx(30.0) and delta_q == 0.0 and reason_q == "quantized_to_zero"


def test_issue_554_mixed_loop_heater_01_replay_edge_cases_and_direct_policy() -> None:
    """Mixed `pid_sp` + `direct` replay verifying base, travel, ack, authority, late lab, partial readback & neural inference."""
    pt = _heater_01_point_table()
    # Verify schema file parses cleanly and matches contract version.
    schema_path = Path(__file__).resolve().parents[1] / "docs" / "aio-control-v1.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["properties"]["version"]["const"] == INTERFACE_VERSION
    assert len(FOUR_WAY_FIELD_MAPPING) >= 12
    caps = ControlV1Capabilities().to_dict()
    assert caps["interface_version"] == INTERFACE_VERSION
    assert "economic_price" in caps["unsupported_critical"]

    # 1. Deterministic policy verifying exact Issue #554 heater_01 nominal example:
    # steam applied=51, move=+0.5 -> proposed=52 (+1); cooling applied=30, move=-0.5 -> proposed=28 (-2).
    sess = ControlV1Session(pt, policy=lambda h, s, t: [0.5, -0.5], model_name_str="example-actor", decision_mode="shadow")
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.2, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1840},
            {"signal": "feed_temp.pv", "value": 42.0, "sampled_at": "2026-12-21T09:59:50Z", "available_at": "2026-12-21T09:59:51Z", "quality": "good", "sequence": 1841},
            {"signal": "steam.sent", "value": 52.0, "sampled_at": "2026-12-21T09:59:55Z", "available_at": "2026-12-21T09:59:56Z", "quality": "good", "sequence": 1841},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1842},
            {"signal": "steam.actual", "value": 46.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1843},
            {"signal": "steam.pid_output", "value": 61.5, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1844},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1845},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1846},
            {"signal": "cooling.actual", "value": 27.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1847},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good", "sequence": 1848},
            # Late-arriving future-available measurement MUST NOT leak into 10:00:00Z!
            {"signal": "temperature.pv", "value": 99.0, "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T10:00:05Z", "quality": "good", "sequence": 1849},
        ]
    )
    dec1 = sess.suggest("2026-12-21T10:00:00Z", decision_id="d-1843")
    assert dec1["id"] == "heater_01" and dec1["revision"] == "7" and dec1["decision_mode"] == "shadow"
    assert dec1["valid_until"] == "2026-12-21T10:00:05Z"
    assert dec1["moves"]["steam"] == {"status": "suggest", "base": 51.0, "move": 0.5, "delta": 1.0, "proposed": 52.0, "unit": "t/h"}
    assert dec1["moves"]["cooling"] == {"status": "suggest", "base": 30.0, "move": -0.5, "delta": -2.0, "proposed": 28.0, "unit": "%"}

    # Same-tick idempotency: retrying 10:00:00Z returns exact same decision without advancing history.
    n_hist_before = len(sess._history_rows)
    dec1_retry = sess.suggest("2026-12-21T10:00:00Z", decision_id="d-1843-retry")
    assert dec1_retry == dec1
    assert len(sess._history_rows) == n_hist_before

    # 2. Next tick (10:00:10Z): near-limit steam (79.6), cooling loses write_allowed, partial readback (no steam.actual),
    # and late lab sample with older sampled_at=09:59:50Z arrives at 10:00:09Z (must NOT overwrite newer 10:00:08Z pv!).
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 79.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good", "sequence": 1850},
            {"signal": "temperature.pv", "value": 55.0, "sampled_at": "2026-12-21T09:59:50Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good", "sequence": 1851},
            {"signal": "steam.applied", "value": 79.6, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good", "sequence": 1852},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good", "sequence": 1853},
            {"signal": "cooling.applied", "value": 28.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good", "sequence": 1854},
            {"signal": "cooling.write_allowed", "value": False, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good", "sequence": 1855},
        ]
    )
    dec2 = sess.suggest("2026-12-21T10:00:10Z")
    # Steam near upper limit (79.6 -> up_avail=0.4, move=+0.5 -> +0.2 -> proposed=79.8)
    assert dec2["moves"]["steam"]["status"] == "suggest"
    assert dec2["moves"]["steam"]["base"] == pytest.approx(79.6)
    assert dec2["moves"]["steam"]["proposed"] == pytest.approx(79.8)
    # Cooling revoked write_allowed -> status='unavailable', proposed=None, explicit reason!
    assert dec2["moves"]["cooling"]["status"] == "unavailable"
    assert dec2["moves"]["cooling"]["proposed"] is None
    assert dec2["moves"]["cooling"]["reason"] == "write_not_allowed"
    # Verify late older sampled_at=55.0 did NOT overwrite newer 79.0 PV in encoded row!
    assert sess._history_rows[-1][0][0] == pytest.approx((79.0 - 75.0) / 75.0, abs=1e-5)

    # 3. Real pure-neural DirectPolicy end-to-end forward pass on mixed heater_01 point table.
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    torch.manual_seed(554)
    net = DirectPolicy(cfg)
    sess_nn = ControlV1Session(pt, policy=net, model_name_str="AIO-M.4.tiny", decision_mode="shadow")
    sess_nn.ingest(
        [
            {"signal": "temperature.pv", "value": 78.2, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ]
    )
    dec_nn = sess_nn.suggest("2026-12-21T10:00:00Z")
    assert dec_nn["adapter_version"] == ADAPTER_VERSION
    for mid in ("steam", "cooling"):
        assert dec_nn["moves"][mid]["status"] in ("suggest", "hold")
        assert dec_nn["moves"][mid]["proposed"] is not None

    # 4. Unsupported critical fields (price / work_order) MUST be explicitly rejected.
    bad_pt = _heater_01_point_table()
    bad_pt["economic_price"] = {"steam": 12.0}
    with pytest.raises(ValueError, match="Unsupported critical"):
        ControlV1Session(bad_pt)


def test_issue_554_frozen_8_track_completeness_guard() -> None:
    """Issue #554: 2-track subset or duplicate suite MUST NEVER report complete=True."""
    partial_suites = [
        ("synth-12x5", 64, "synth-12x5_n64_w1_s720.refs.json"),
        ("mech-heldout", 14, "mech-heldout_n14_w1_s720.refs.json"),
    ]
    partial_ev = {
        "synth-12x5": {"score": 80.0},
        "mech-heldout": {"score": 70.0},
    }
    s_part = summarize_bench_eval(
        partial_ev,
        partial_suites,
        is_partial_suite_subset=True,
        required_suites=CANONICAL_8_TRACK_NAMES,
    )
    assert s_part["complete"] is False
    assert s_part["complete_8_tracks"] is False
    assert s_part["main_mean"] is None
    assert len(s_part["missing_tracks"]) == 6

    # Duplicate suite must also fail completeness.
    dup_suites = [(nm, 16, f"{nm}.refs.json") for nm in (*CANONICAL_8_TRACK_NAMES, "synth-12x5")]
    full_ev = {nm: {"score": 75.0 if nm != "unpaired-12x5" else 55.0} for nm in CANONICAL_8_TRACK_NAMES}
    s_dup = summarize_bench_eval(full_ev, dup_suites, required_suites=CANONICAL_8_TRACK_NAMES)
    assert s_dup["complete"] is False and s_dup["duplicate_tracks"] == ["synth-12x5"]

    # Exact canonical 8 tracks -> complete=True, complete_8_tracks=True, separate 7/unpaired/8 means!
    full_suites = [(nm, 16, f"{nm}.refs.json") for nm in CANONICAL_8_TRACK_NAMES]
    s_full = summarize_bench_eval(full_ev, full_suites, required_suites=CANONICAL_8_TRACK_NAMES)
    assert s_full["complete"] is True and s_full["complete_8_tracks"] is True
    assert s_full["main_7_mean"] == pytest.approx(75.0)
    assert s_full["unpaired_score"] == pytest.approx(55.0)
    assert s_full["all_8_mean"] == pytest.approx((7 * 75.0 + 55.0) / 8.0, abs=0.02)
