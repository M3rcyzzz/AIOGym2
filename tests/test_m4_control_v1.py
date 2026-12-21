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
    # Verify late older sampled_at=55.0 did NOT overwrite newer 79.0 PV in encoded row (`obs_contract/v1`: origin=80, scale=0.5)!
    assert sess._history_rows[-1][0][0] == pytest.approx((79.0 - 80.0) / 0.5, abs=1e-5)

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


def test_issue_554_decode_parity_deadband_near_limit_reject_and_quantization() -> None:
    """Issue #554 review #1: exact parity between Bench decode(), legacy bounded(), and ControlV1Session."""
    from aio.m4.core import decode as m4_decode
    from aio.m4.handoff import bounded as legacy_bounded

    pt = _heater_01_point_table()
    # Exact example from #554 review: deadband=0.1, latent=+0.05, up_avail=2, res=0.1 -> MUST hold (delta=0)!
    sess_db = ControlV1Session(
        pt,
        policy=lambda h, s, t: [0.05, -0.05],
        policy_output_kind="m4_latent",
        deadband=0.10,
        decision_mode="shadow",
    )
    base_evs = [
        {"signal": "temperature.pv", "value": 78.2, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
    ]
    sess_db.ingest(base_evs)
    dec_db = sess_db.suggest("2026-12-21T10:00:00Z")
    assert dec_db["moves"]["steam"]["status"] == "hold" and dec_db["moves"]["steam"]["delta"] == 0.0
    assert dec_db["moves"]["steam"]["proposed"] == pytest.approx(51.0)
    assert dec_db["moves"]["cooling"]["status"] == "hold" and dec_db["moves"]["cooling"]["delta"] == 0.0

    # Real DirectPolicy tick-by-tick parity across hold, near-limit (79.6 / 80), rejected ack -> next tick, and quantization!
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    torch.manual_seed(55401)
    net = DirectPolicy(cfg)
    sess_nn = ControlV1Session(pt, policy=net, model_name_str="AIO-M.4.tiny", decision_mode="advisory")
    sess_nn.ingest(base_evs)

    # Tick 1: nominal
    d1 = sess_nn.suggest("2026-12-21T10:00:00Z")
    # Recompute exact latent -> decode -> legacy_bounded on the exact same `obs_contract/v1` tensor inputs
    assert sess_nn._last_spec_enc is not None
    raw_mu1 = sess_nn._infer_raw_actions(sess_nn._prev_as_of, sess_nn._last_spec_enc)
    for j, (mid, base_q) in enumerate((("steam", 51.0), ("cooling", 30.0))):
        dec_ref = float(m4_decode(torch.tensor(raw_mu1[j]), cfg.deadband).item())
        exp_prop = legacy_bounded(sess_nn._mv_channels[mid], base_q, dec_ref)
        assert d1["moves"][mid]["proposed"] == pytest.approx(exp_prop, abs=1e-6)

    # Tick 2: steam near upper limit (79.6 / 80.0), cooling ack='rejected'
    sess_nn.ingest(
        [
            {"signal": "temperature.pv", "value": 76.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 79.6, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.ack", "value": "rejected", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
        ]
    )
    d2 = sess_nn.suggest("2026-12-21T10:00:10Z")
    assert d2["moves"]["cooling"]["status"] == "unavailable" and d2["moves"]["cooling"]["reason"] == "ack_rejected"
    assert d2["moves"]["steam"]["proposed"] is not None and d2["moves"]["steam"]["proposed"] <= 80.0

    # Tick 3: cooling ack returns to accepted on unchanged applied=30.0 -> cleanly resumes from base 30.0!
    sess_nn.ingest(
        [
            {"signal": "temperature.pv", "value": 77.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.applied", "value": 79.6, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
        ]
    )
    d3 = sess_nn.suggest("2026-12-21T10:00:20Z")
    assert d3["moves"]["cooling"]["status"] in ("suggest", "hold")
    assert d3["moves"]["cooling"]["base"] == pytest.approx(30.0)


def test_issue_554_advisory_permission_unknown_manual_and_direction_inhibit() -> None:
    """Issue #554 review #2: advisory MUST block missing/'unknown'/bad/manual permissions & inhibited direction."""
    pt = _heater_01_point_table()
    # 1. Missing write_allowed & string "unknown" MUST block advisory (never treat "unknown" as truthy!).
    sess = ControlV1Session(pt, policy=lambda h, s, t: [0.8, 0.8], decision_mode="advisory")
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            # steam.write_allowed intentionally omitted!
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": "unknown", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ]
    )
    dec = sess.suggest("2026-12-21T10:00:00Z")
    assert dec["moves"]["steam"]["status"] == "unavailable" and dec["moves"]["steam"]["proposed"] is None
    assert dec["moves"]["steam"]["reason"] == "write_allowed_missing"
    assert dec["moves"]["cooling"]["status"] == "unavailable" and dec["moves"]["cooling"]["proposed"] is None
    assert dec["moves"]["cooling"]["reason"] == "write_allowed_unknown"

    # 2. Manual mode on steam + upward inhibit on cooling -> manual returns unavailable, inhibit_up holds (0 delta)!
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.mode", "value": "manual", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.inhibit_up", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
        ]
    )
    dec2 = sess.suggest("2026-12-21T10:00:10Z")
    assert dec2["moves"]["steam"]["status"] == "unavailable" and dec2["moves"]["steam"]["reason"] == "mode_manual"
    assert dec2["moves"]["cooling"]["status"] == "hold" and dec2["moves"]["cooling"]["delta"] == 0.0
    assert dec2["moves"]["cooling"]["reason"] == "blocked_by_direction_inhibit"

    # 3. Unknown critical constraint in point table MUST be rejected (not silently ignored).
    bad_pt = _heater_01_point_table()
    bad_pt["mv"]["steam"]["ramp_deadline_s"] = 30
    with pytest.raises(ValueError, match="Unsupported critical field"):
        ControlV1Session(bad_pt)


def test_issue_554_colab_job_argv_guard_and_calibrate_no_go_exit() -> None:
    """Issue #554 review: colab_job rejects single-string shell cmd; calibrate rejects failing/infeasible runs."""
    from datetime import datetime, timedelta, timezone
    from monitoring.colab_job import _validate_cmd_argv
    from scripts.calibrate_m45_g4 import select_calibration_winner

    # colab_job argv guard
    with pytest.raises(SystemExit):
        _validate_cmd_argv(["python3 -u -m aio.m4.train --out {run}"], context="test")
    assert _validate_cmd_argv(["python3", "-u", "-m", "aio.m4.train"], context="test") == [
        "python3", "-u", "-m", "aio.m4.train"
    ]
    # Valid path with spaces (not shell flags) is preserved without splitting.
    assert _validate_cmd_argv(["/opt/My Tools/python_runner", "--flag"], context="test") == [
        "/opt/My Tools/python_runner", "--flag"
    ]

    # calibrate_m45_g4 must disqualify failing/replay-divergent candidates & refuse clamping infeasible deadlines!
    cst = timezone(timedelta(hours=8))
    now = datetime(2026, 12, 22, 10, 0, 0, tzinfo=cst)
    deadline = datetime(2026, 12, 22, 13, 0, 0, tzinfo=cst)  # only 3h available
    ok_stress = [{"label": "linear_48x20_cold", "all_finite": True, "replay_err": 1e-6}]
    bad_cand = {"failures": 0, "max_replay_err": 0.09, "amortized_s_per_update": 1.0}  # faster but replay FAILED!
    slow_ok = {"failures": 0, "max_replay_err": 1e-6, "amortized_s_per_update": 5.0}   # passes, but only ~1944 iters in 3h!
    res = select_calibration_winner(ok_stress, {"fast_bad": bad_cand, "slow_ok": slow_ok}, amp=True, now_cst=now, deadline_dt=deadline, min_full_iters=4000)
    assert res["calibration_passed"] is True
    assert res["winner"] == "slow_ok" and "fast_bad" in res["disqualified"]
    assert res["deadline_feasible"] is False
    assert res["recommended_iters"] is None and res["gap_iters"] > 0 and res["gap_hours"] > 0.0

    # If stress pack fails, calibration MUST fail!
    bad_stress = [{"label": "linear_48x20_cold", "all_finite": False, "replay_err": 0.0}]
    res_bad = select_calibration_winner(bad_stress, {"slow_ok": slow_ok}, amp=True, now_cst=now, deadline_dt=deadline)
    assert res_bad["calibration_passed"] is False and res_bad["winner"] is None


def test_issue_554_bulk_ingest_vs_stepwise_shadow_invariance_and_cv_limits_conflict() -> None:
    """Issue #554 latest review: bulk ingest == stepwise history, shadow suggestions never pollute req_eff, CV limits enforced."""
    from datetime import datetime, timedelta, timezone
    from scripts.calibrate_m45_g4 import build_flagship_train_argv
    from aio.m4.core import model_size

    # 0. Verify flagship r_dim=256 pins exact 60,575,427 params and shares noise_hold_choices=1,2,4.
    argv_flag = build_flagship_train_argv(r_dim=256)
    assert "--r-dim" in argv_flag and "256" in argv_flag
    assert "--noise-hold-choices" in argv_flag and "1,2,4" in argv_flag
    cfg_61 = M4Config(
        size="large", window=128, patch=8, refresh=8, fast=5, deadband=0.10, archive=2,
        r_dim=256, dv_fast_path=True, archive_order="age_gate", cross_loop="act_hop",
    )
    assert model_size(cfg_61) == 60_575_427

    # 1. Six ticks every 10s: rising (+0.7/+1) vs falling (-0.7/-1) ending at exact same (78.2, 51.0)!
    pt = _heater_01_point_table()
    t0 = datetime(2026, 12, 21, 9, 59, 10, tzinfo=timezone.utc)

    def _make_6tick_events(sign: float) -> list[dict]:
        evs: list[dict] = []
        for k in range(6):
            tk = t0 + timedelta(seconds=10 * k)
            t_s = (tk - timedelta(seconds=2)).isoformat().replace("+00:00", "Z")
            t_a = (tk - timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
            pv = round(78.2 - sign * 0.7 * (5 - k), 4)
            sp = round(51.0 - sign * 1.0 * (5 - k), 4)
            evs.extend([
                {"signal": "temperature.pv", "value": pv, "sampled_at": t_s, "available_at": t_a, "quality": "good", "sequence": k * 10 + 1},
                {"signal": "steam.applied", "value": sp, "sampled_at": t_s, "available_at": t_a, "quality": "good", "sequence": k * 10 + 2},
                {"signal": "cooling.applied", "value": 30.0, "sampled_at": t_s, "available_at": t_a, "quality": "good", "sequence": k * 10 + 3},
            ])
        return evs

    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    torch.manual_seed(55402)
    net = DirectPolicy(cfg)
    t_last = (t0 + timedelta(seconds=50)).isoformat().replace("+00:00", "Z")

    # Bulk ingest all 6 ticks then call first suggest -> rising vs falling MUST differ AND match stepwise!
    s_bulk_up = ControlV1Session(pt, policy=net, decision_mode="shadow")
    s_bulk_up.ingest(_make_6tick_events(+1.0))
    s_bulk_up.suggest(t_last)

    s_bulk_dn = ControlV1Session(pt, policy=net, decision_mode="shadow")
    s_bulk_dn.ingest(_make_6tick_events(-1.0))
    s_bulk_dn.suggest(t_last)

    assert len(s_bulk_up._history_rows) == 6 and len(s_bulk_dn._history_rows) == 6
    assert s_bulk_up._history_rows[0] != s_bulk_dn._history_rows[0]
    assert s_bulk_up._history_rows[-1][2][3] > 0.0 and s_bulk_dn._history_rows[-1][2][3] < 0.0

    # Compare bulk ingest vs tick-by-tick suggest on the EXACT same events -> BIT-EXACT identical 6 history rows!
    s_step = ControlV1Session(pt, policy=net, decision_mode="shadow")
    evs_up = _make_6tick_events(+1.0)
    for k in range(6):
        s_step.ingest(evs_up[k * 3 : (k + 1) * 3])
        tk_str = (t0 + timedelta(seconds=10 * k)).isoformat().replace("+00:00", "Z")
        s_step.suggest(tk_str)
    assert s_step._history_rows == s_bulk_up._history_rows

    # 2. Shadow suggestion invariance: shadow suggests 51->52 (+0.5) vs 51->50 (-0.5) while incumbent sends 49 & applied=49!
    def _run_shadow_case(shadow_mv: float) -> list[list[float]]:
        s = ControlV1Session(pt, policy=lambda h, sp, t: [shadow_mv, 0.0], decision_mode="shadow")
        s.ingest([
            {"signal": "temperature.pv", "value": 78.2, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ])
        s.suggest("2026-12-21T10:00:00Z")
        # Incumbent actually sent 49, accepted, applied=49!
        s.ingest([
            {"signal": "temperature.pv", "value": 78.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.sent", "value": 49.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 49.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
        ])
        s.suggest("2026-12-21T10:00:10Z")
        return s._history_rows[-1]

    row_pos_shadow = _run_shadow_case(+0.5)
    row_neg_shadow = _run_shadow_case(-0.5)
    # Changing unexecuted shadow suggestion MUST NOT change encoded history, and req_eff MUST reflect real 51->49 (-1.0)!
    assert row_pos_shadow == row_neg_shadow
    assert row_pos_shadow[2][3] == pytest.approx(-1.0)

    # 3. CV limits conflict: target=80 with limits.high=77 or zone exceeding limits MUST be rejected at config init!
    pt_conflict = _heater_01_point_table()
    pt_conflict["cv"]["temperature"]["limits"]["high"] = 77
    with pytest.raises(ValueError, match="conflicts with cv.temperature.limits"):
        ControlV1Session(pt_conflict)

    pt_zone_conflict = _heater_01_point_table()
    pt_zone_conflict["cv"]["temperature"].pop("target", None)
    pt_zone_conflict["cv"]["temperature"]["zone"] = {"low": 70, "high": 95}
    with pytest.raises(ValueError, match="conflicts with cv.temperature.limits"):
        ControlV1Session(pt_zone_conflict)

    # Dynamic target outside limits at runtime MUST also block (unavailable)!
    s_dyn = ControlV1Session(pt, policy=lambda h, sp, t: [0.5, 0.0], decision_mode="shadow")
    s_dyn.ingest([
        {"signal": "temperature.pv", "value": 78.2, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "temperature.target", "value": 95.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
    ])
    dec_dyn = s_dyn.suggest("2026-12-21T10:00:00Z")
    assert dec_dyn["moves"]["steam"]["status"] == "unavailable"
    assert "target_outside_limits" in dec_dyn["moves"]["steam"]["reason"]


def test_finding_2_prev_req_clipped_sent_semantics_parity_at_saturation() -> None:
    """#558 Finding 2: col 3 `prev_req` freezes `sent_clipped_norm_delta` identically across ControlV1Session & AIOM4PublicController."""
    from aio.m4.hflash_controller import AIOM4PublicController
    from aio.m4.obs_contract import PREV_REQ_SEMANTICS, build_obs_contract, parse_obs_contract
    from hflash.protocol.obs import PublicSpec

    # 1. Contract & capabilities explicitly freeze `prev_req_semantics="sent_clipped_norm_delta"` and `req_sources`.
    cfg_small = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.05, archive=0)
    c_dict = build_obs_contract(cfg_small)
    assert c_dict["prev_req_semantics"] == PREV_REQ_SEMANTICS == "sent_clipped_norm_delta"
    assert parse_obs_contract(c_dict, cfg_small).prev_req_semantics == "sent_clipped_norm_delta"
    with pytest.raises(ValueError, match="prev_req_semantics"):
        parse_obs_contract(dict(c_dict, prev_req_semantics="raw_unclipped"), cfg_small)

    caps = ControlV1Capabilities().to_dict()
    assert caps["prev_req_semantics"] == "sent_clipped_norm_delta"
    assert caps["obs_contract"]["prev_req_semantics"] == "sent_clipped_norm_delta"
    assert caps["req_sources"] == ["sent", "advisory_confirmed_clipped", "applied_delta_proxy", "unknown"]

    # 2. Exact #558 heater_01 reproducer: steam moves 79.5 -> 80.0 (max_step=2, hi=80 -> delta=+0.5, clipped=0.25).
    pt = _heater_01_point_table()

    def _run_boundary_case(*, with_sent: bool, output_kind: str) -> tuple[float, str, dict, float, str]:
        raw_cmd = [5.0, 0.0] if output_kind == "m4_latent" else [1.0, 0.0]
        sess = ControlV1Session(
            pt,
            policy=lambda h, sp, t: list(raw_cmd),
            policy_output_kind=output_kind,
            deadband=0.05,
            decision_mode="advisory",
        )
        sess.ingest(
            [
                {"signal": "temperature.pv", "value": 76.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
                {"signal": "steam.applied", "value": 79.5, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
                {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
                {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
                {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
                {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
                {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            ]
        )
        d0 = sess.suggest("2026-12-21T10:00:00Z")
        assert d0["req_sources"]["steam"] == "unknown"
        assert d0["moves"]["steam"]["status"] == "suggest"
        assert d0["moves"]["steam"]["proposed"] == pytest.approx(80.0)
        assert d0["moves"]["steam"]["delta"] == pytest.approx(0.5)
        assert d0["moves"]["steam"]["move"] == pytest.approx(1.0)

        ev1 = [
            {"signal": "temperature.pv", "value": 76.2, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 80.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
        ]
        if with_sent:
            ev1.append({"signal": "steam.sent", "value": 80.0, "sampled_at": "2026-12-21T10:00:01Z", "available_at": "2026-12-21T10:00:01Z", "quality": "good"})
        sess.ingest(ev1)
        d1 = sess.suggest("2026-12-21T10:00:10Z")
        col3_t1 = sess._history_rows[-1][2][3]
        src_t1 = d1["req_sources"]["steam"]
        assert d1["moves"]["steam"]["status"] == "hold" and d1["moves"]["steam"]["delta"] == 0.0

        # Tick 2: already pinned at upper limit 80.0 (requested full-scale up -> delta=0 -> clipped prev_req MUST be 0.0!)
        ev2 = [
            {"signal": "temperature.pv", "value": 76.4, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.applied", "value": 80.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
        ]
        if with_sent:
            ev2.append({"signal": "steam.sent", "value": 80.0, "sampled_at": "2026-12-21T10:00:11Z", "available_at": "2026-12-21T10:00:11Z", "quality": "good"})
        sess.ingest(ev2)
        d2 = sess.suggest("2026-12-21T10:00:20Z")
        return col3_t1, src_t1, d1, sess._history_rows[-1][2][3], d2["req_sources"]["steam"]

    for out_kind in ("v1_move", "m4_latent"):
        c3_sent, src_sent, _, c3_hold_sent, src_hold_sent = _run_boundary_case(with_sent=True, output_kind=out_kind)
        c3_adv, src_adv, _, c3_hold_adv, src_hold_adv = _run_boundary_case(with_sent=False, output_kind=out_kind)
        assert src_sent == "sent" and src_hold_sent == "sent"
        assert src_adv == "advisory_confirmed_clipped" and src_hold_adv == "advisory_confirmed_clipped"
        assert c3_sent == pytest.approx(0.25, abs=1e-6)
        assert c3_adv == pytest.approx(0.25, abs=1e-6)
        assert abs(c3_sent - c3_adv) < 1e-6
        assert c3_hold_sent == pytest.approx(0.0, abs=1e-6)
        assert c3_hold_adv == pytest.approx(0.0, abs=1e-6)

    # 3. Shadow mode MUST NEVER feed unexecuted shadow suggestion into col 3 (uses applied_delta_proxy when no sent).
    sess_sh = ControlV1Session(pt, policy=lambda h, sp, t: [1.0, 0.0], decision_mode="shadow")
    sess_sh.ingest(
        [
            {"signal": "temperature.pv", "value": 76.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 79.5, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ]
    )
    sess_sh.suggest("2026-12-21T10:00:00Z")
    sess_sh.ingest(
        [
            {"signal": "temperature.pv", "value": 76.5, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 79.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
        ]
    )
    d_sh = sess_sh.suggest("2026-12-21T10:00:10Z")
    assert d_sh["req_sources"]["steam"] == "applied_delta_proxy"
    assert sess_sh._history_rows[-1][2][3] == pytest.approx(-0.25, abs=1e-6)

    # 4. Exact <1e-6 parity between AIOM4PublicController (physical & normalized) and ControlV1Session at 79.5 -> 80.0!
    torch.manual_seed(55802)
    net = DirectPolicy(cfg_small).eval()
    with torch.no_grad():
        net.read.weight.zero_()
        net.out[0].weight.zero_()
        net.out[0].bias.fill_(5.0)
        net.out[-1].weight.fill_(1.0)  # SiLU(5.0) * r >> 15.0 -> decode(mu, 0.05) == +1.0 full-scale upward!

    pt_1x1 = {
        "version": "aio.control/v1",
        "id": "sat_1x1",
        "revision": "1",
        "period_s": 10.0,
        "max_age_s": 20.0,
        "ttl_s": 5.0,
        "cv": {"temperature": {"pv": "TI.PV", "unit": "°C", "range": [0, 150], "target": 80.0, "tolerance": 0.5, "limits": {"low": 65.0, "high": 92.0}, "priority": 1.0}},
        "mv": {"steam": {"kind": "pid_sp", "command": "FIC.RSP", "applied": "FIC.SP", "mode": "FIC.MODE", "write_allowed": "FIC.OK", "unit": "t/h", "range": [0, 100], "limits": {"low": 20.0, "high": 80.0}, "max_step": 2.0, "resolution": None}},
        "links": [{"from": "steam", "to": "temperature", "direction": "positive"}],
    }
    sess_nn_sent = ControlV1Session(pt_1x1, policy=net, decision_mode="advisory")
    sess_nn_nosent = ControlV1Session(pt_1x1, policy=net, decision_mode="advisory")
    ctl_phys = AIOM4PublicController(net, obs_contract=c_dict)
    ctl_norm = AIOM4PublicController(net, obs_contract=c_dict)
    ctl_phys.reset(PublicSpec(ncv=1, nmv=1, units="physical", paired=True))
    ctl_norm.reset(PublicSpec(ncv=1, nmv=1, units="normalized", paired=True))

    def _make_obs(units: str, mv_pos_phys: float, mv_prev_phys: float, cv_pv: float) -> dict:
        mid, half = 50.0, 30.0
        if units == "physical":
            return {
                "cv_value": torch.tensor([[cv_pv]]),
                "cv_target": torch.tensor([[80.0]]),
                "cv_prev_target": torch.tensor([[0.0]]),
                "cv_lo": torch.tensor([[65.0]]),
                "cv_hi": torch.tensor([[92.0]]),
                "cv_band": torch.tensor([[0.5]]),
                "cv_tol": torch.tensor([[0.5]]),
                "cv_mask": torch.tensor([[1.0]]),
                "cv_is_zone": torch.tensor([[0.0]]),
                "cv_is_dv": torch.tensor([[0.0]]),
                "cv_known": torch.tensor([[1.0]]),
                "cv_age": torch.tensor([[0.0]]),
                "cv_priority": torch.tensor([[1.0]]),
                "mv_pos": torch.tensor([[mv_pos_phys]]),
                "mv_prev_pos": torch.tensor([[mv_prev_phys]]),
                "mv_lo": torch.tensor([[20.0]]),
                "mv_hi": torch.tensor([[80.0]]),
                "mv_slew": torch.tensor([[2.0]]),
                "mv_slew_nom": torch.tensor([[2.0]]),
                "mv_mask": torch.tensor([[1.0]]),
                "pairing": torch.tensor([[[1.0]]]),
                "gain_sign": torch.tensor([[1.0]]),
                "dt": torch.tensor([10.0]),
            }
        return {
            "cv_value": torch.tensor([[(cv_pv - 80.0) / 0.5]]),
            "cv_target": torch.tensor([[0.0]]),
            "cv_prev_target": torch.tensor([[0.0]]),
            "cv_lo": torch.tensor([[(65.0 - 80.0) / 0.5]]),
            "cv_hi": torch.tensor([[(92.0 - 80.0) / 0.5]]),
            "cv_band": torch.tensor([[1.0]]),
            "cv_tol": torch.tensor([[1.0]]),
            "cv_mask": torch.tensor([[1.0]]),
            "cv_is_zone": torch.tensor([[0.0]]),
            "cv_is_dv": torch.tensor([[0.0]]),
            "cv_known": torch.tensor([[1.0]]),
            "cv_age": torch.tensor([[0.0]]),
            "cv_priority": torch.tensor([[1.0]]),
            "mv_pos": torch.tensor([[(mv_pos_phys - mid) / half]]),
            "mv_prev_pos": torch.tensor([[(mv_prev_phys - mid) / half]]),
            "mv_lo": torch.tensor([[-1.0]]),
            "mv_hi": torch.tensor([[1.0]]),
            "mv_slew": torch.tensor([[2.0 / half]]),
            "mv_slew_nom": torch.tensor([[2.0 / half]]),
            "mv_mask": torch.tensor([[1.0]]),
            "pairing": torch.tensor([[[1.0]]]),
            "gain_sign": torch.tensor([[1.0]]),
            "dt": torch.tensor([10.0]),
        }

    # Tick 0 at steam=79.5 -> all entries command +1.0 -> clipped move +0.5 -> proposed 80.0 -> stored prev_req=0.25!
    ev_t0 = [
        {"signal": "temperature.pv", "value": 76.0, "sampled_at": "2026-12-21T10:00:00Z", "available_at": "2026-12-21T10:00:00Z", "quality": "good"},
        {"signal": "steam.applied", "value": 79.5, "sampled_at": "2026-12-21T10:00:00Z", "available_at": "2026-12-21T10:00:00Z", "quality": "good"},
        {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:00Z", "available_at": "2026-12-21T10:00:00Z", "quality": "good"},
        {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:00Z", "available_at": "2026-12-21T10:00:00Z", "quality": "good"},
    ]
    sess_nn_sent.ingest(ev_t0)
    sess_nn_nosent.ingest(ev_t0)
    sess_nn_sent.suggest("2026-12-21T10:00:00Z")
    sess_nn_nosent.suggest("2026-12-21T10:00:00Z")
    a_p0 = ctl_phys.act(_make_obs("physical", 79.5, 79.5, 76.0))
    a_n0 = ctl_norm.act(_make_obs("normalized", 79.5, 79.5, 76.0))
    # Policy outputs strong upward move (> 0.9, so a * 2.0 > 1.8 >> 0.5 available headroom -> clamps to 80.0 -> prev_req = 0.25!).
    assert float(a_p0[0, 0].item()) > 0.9
    assert float(a_n0[0, 0].item()) == pytest.approx(float(a_p0[0, 0].item()), abs=1e-6)
    assert ctl_phys._prev_action is not None and float(ctl_phys._prev_action[0, 0].item()) == pytest.approx(0.25, abs=1e-6)
    assert ctl_norm._prev_action is not None and float(ctl_norm._prev_action[0, 0].item()) == pytest.approx(0.25, abs=1e-6)

    # Tick 1 at steam=80.0 -> col 3 agrees to <1e-6 across all 4 paths!
    ev_t1_base = [
        {"signal": "temperature.pv", "value": 76.5, "sampled_at": "2026-12-21T10:00:10Z", "available_at": "2026-12-21T10:00:10Z", "quality": "good"},
        {"signal": "steam.applied", "value": 80.0, "sampled_at": "2026-12-21T10:00:10Z", "available_at": "2026-12-21T10:00:10Z", "quality": "good"},
        {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:10Z", "available_at": "2026-12-21T10:00:10Z", "quality": "good"},
        {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:10Z", "available_at": "2026-12-21T10:00:10Z", "quality": "good"},
        {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:10Z", "available_at": "2026-12-21T10:00:10Z", "quality": "good"},
    ]
    sess_nn_sent.ingest(
        ev_t1_base
        + [{"signal": "steam.sent", "value": 80.0, "sampled_at": "2026-12-21T10:00:05Z", "available_at": "2026-12-21T10:00:05Z", "quality": "good"}]
    )
    sess_nn_nosent.ingest(ev_t1_base)
    d_sent = sess_nn_sent.suggest("2026-12-21T10:00:10Z")
    d_nosent = sess_nn_nosent.suggest("2026-12-21T10:00:10Z")
    ctl_phys.act(_make_obs("physical", 80.0, 79.5, 76.5))
    ctl_norm.act(_make_obs("normalized", 80.0, 79.5, 76.5))
    assert d_sent["req_sources"]["steam"] == "sent"
    assert d_nosent["req_sources"]["steam"] == "advisory_confirmed_clipped"
    assert ctl_phys._last_encoded is not None and ctl_norm._last_encoded is not None
    col3_vals = [
        float(ctl_phys._last_encoded["row"][0, 1, 3].item()),
        float(ctl_norm._last_encoded["row"][0, 1, 3].item()),
        float(sess_nn_sent._history_rows[-1][1][3]),
        float(sess_nn_nosent._history_rows[-1][1][3]),
    ]
    for v in col3_vals:
        assert abs(v - 0.25) < 1e-6, f"Expected clipped prev_req=0.25 across all 4 paths, got {col3_vals}"
    assert max(col3_vals) - min(col3_vals) < 1e-6


def test_finding_3_fractional_period_10_over_3_backfill_zero_drift_and_strict_causality() -> None:
    """#558 Finding 3: 10/3s fractional-period backfill matches all 9 ticks to 0 us without relaxing available_at <= as_of."""
    from datetime import datetime, timedelta, timezone
    from aio.m4.control_v1 import BACKFILL_GRID_RULE, format_iso8601

    pt = _heater_01_point_table()
    pt["period_s"] = 10.0 / 3.0
    base = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    ticks = [base + timedelta(seconds=(i - 8) * 10.0 / 3.0) for i in range(9)]

    evs: list[dict] = []
    for i, ti in enumerate(ticks):
        ts = format_iso8601(ti)
        evs.extend(
            [
                {"signal": "temperature.pv", "value": 75.0 + float(i), "sampled_at": ts, "available_at": ts, "quality": "good", "sequence": i * 10 + 1},
                {"signal": "steam.applied", "value": 50.0 + 0.5 * float(i), "sampled_at": ts, "available_at": ts, "quality": "good", "sequence": i * 10 + 2},
                {"signal": "cooling.applied", "value": 30.0, "sampled_at": ts, "available_at": ts, "quality": "good", "sequence": i * 10 + 3},
            ]
        )

    # 1. Synthesized t_now-anchored periodic backfill (NO explicit decision_timestamps):
    s_bulk = ControlV1Session(pt, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    assert s_bulk.capabilities.backfill_grid_rule == BACKFILL_GRID_RULE == "explicit_timestamps_or_t_now_anchored_period"
    assert s_bulk.capabilities()["backfill_grid_rule"] == "explicit_timestamps_or_t_now_anchored_period"
    s_bulk.ingest(evs)
    s_bulk.suggest(ticks[-1])

    assert len(s_bulk._history_timestamps) == 9
    assert len(s_bulk._history_rows) == 9
    for i in range(9):
        assert s_bulk._history_timestamps[i] == ticks[i], (
            f"Tick {i} drifted by {(s_bulk._history_timestamps[i] - ticks[i]).total_seconds() * 1e6:+.1f} us"
        )
        # Encoded temperature PV (origin=80.0, scale=0.5) must see exact sample `75.0 + i` at every single tick!
        assert s_bulk._history_rows[i][0][0] == pytest.approx(((75.0 + float(i)) - 80.0) / 0.5, abs=1e-6)

    # Exact bit-for-bit parity vs stepwise execution across all 9 ticks!
    s_step = ControlV1Session(pt, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    for i, ti in enumerate(ticks):
        s_step.ingest(evs[i * 3 : (i + 1) * 3])
        s_step.suggest(ti)
    assert s_step._history_timestamps == ticks
    assert s_bulk._history_rows == s_step._history_rows

    # 2. Strict causality MUST NOT be relaxed: an event at `ticks[4] + 1 microsecond` MUST NOT be visible at `ticks[4]`!
    s_strict = ControlV1Session(pt, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    t4_plus_1us = format_iso8601(ticks[4] + timedelta(microseconds=1))
    evs_strict = list(evs) + [
        {"signal": "temperature.pv", "value": 91.0, "sampled_at": format_iso8601(ticks[4]), "available_at": t4_plus_1us, "quality": "good", "sequence": 999}
    ]
    s_strict.ingest(evs_strict)
    s_strict.suggest(ticks[-1])
    # At tick 4 (`as_of == ticks[4]`), `available_at == ticks[4] + 1us > ticks[4]` -> MUST remain 79.0, NOT 91.0!
    assert s_strict._history_rows[4][0][0] == pytest.approx((79.0 - 80.0) / 0.5, abs=1e-6)
    # At tick 5 (`as_of == ticks[5]`), newer sampled_at=ticks[5] (80.0) wins over older sampled_at=ticks[4] (91.0).
    assert s_strict._history_rows[5][0][0] == pytest.approx((80.0 - 80.0) / 0.5, abs=1e-6)

    # Also verify a +1us event with newer sampled_at than tick 4 (e.g. ticks[4] + 1us) is excluded at tick 4 and seen at tick 5 if tick 5 PV absent!
    evs_no_t5_pv = [e for e in evs if not (e["signal"] == "temperature.pv" and e["available_at"] == format_iso8601(ticks[5]))]
    evs_no_t5_pv.append(
        {"signal": "temperature.pv", "value": 88.5, "sampled_at": t4_plus_1us, "available_at": t4_plus_1us, "quality": "good", "sequence": 999}
    )
    s_strict2 = ControlV1Session(pt, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    s_strict2.ingest(evs_no_t5_pv)
    s_strict2.suggest(ticks[-1])
    assert s_strict2._history_rows[4][0][0] == pytest.approx((79.0 - 80.0) / 0.5, abs=1e-6)
    assert s_strict2._history_rows[5][0][0] == pytest.approx((88.5 - 80.0) / 0.5, abs=1e-6)

    # 3. Explicit `decision_timestamps` on `suggest()` AND `register_decision_timestamps()` freeze arbitrary forward/irregular grids!
    pt_irr = _heater_01_point_table()
    dt_irr = 8.254825654322929
    pt_irr["period_s"] = dt_irr
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    fwd_ticks = [t0 + timedelta(seconds=i * dt_irr) for i in range(9)]
    evs_fwd: list[dict] = []
    for i, ti in enumerate(fwd_ticks):
        ts = format_iso8601(ti)
        evs_fwd.extend(
            [
                {"signal": "temperature.pv", "value": 76.0 + 0.5 * i, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.applied", "value": 50.0 + 0.4 * i, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.applied", "value": 30.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
    s_fwd_step = ControlV1Session(pt_irr, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    for i, ti in enumerate(fwd_ticks):
        s_fwd_step.ingest(evs_fwd[i * 3 : (i + 1) * 3])
        s_fwd_step.suggest(ti)

    s_fwd_param = ControlV1Session(pt_irr, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    s_fwd_param.ingest(evs_fwd)
    s_fwd_param.suggest(fwd_ticks[-1], decision_timestamps=fwd_ticks)
    assert s_fwd_param._history_timestamps == fwd_ticks
    assert s_fwd_param._history_rows == s_fwd_step._history_rows

    s_fwd_reg = ControlV1Session(pt_irr, policy=lambda h, sp, t: [0.0, 0.0], decision_mode="shadow")
    s_fwd_reg.register_decision_timestamps(fwd_ticks[:-1])
    s_fwd_reg.ingest(evs_fwd)
    s_fwd_reg.suggest(fwd_ticks[-1])
    assert s_fwd_reg._history_timestamps == fwd_ticks
    assert s_fwd_reg._history_rows == s_fwd_step._history_rows
