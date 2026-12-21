"""Delivery replay parity & Issue #554 edge-case verification suite.

Covers:
  1. Versioned `obs_contract/v1` lock, checkpoint roundtrip, and `ControlV1Session.capabilities()`.
  2. All 3 `heater_01` edge cases from Issue #554 review (`2026-12-21T13:17:49Z`):
       - Edge case 1: `resolution=None` bidirectional handling (`Channel.quantum=0.0` <-> `apply_v1_move(resolution=None)`).
       - Edge case 2: `valid_until` tightening on ALL dependencies (including `write_allowed` age 19s -> `valid_until <= +1s`),
         strict `ack` freshness/quality/`sent`-order/`request_id` validation, and explicit `unconfigured_degraded` vs `verified` mode.
       - Edge case 3: Dynamic CV operating limit tightening (`target=80, PV=84, hi: 92 -> 81`) propagating into `spec_enc`
         without rejecting compliant recovery, plus dynamic MV limit tightening corrective recovery & `limit_conflict` refusal.
  3. Archive chunk sensitivity (`W=128, K=2`: modifying ticks `-255..-145` changes `archive_edges` & raw action,
     and bulk-ingest matches stepwise execution bit-for-bit).
  4. 3-plant delivery replay parity (`qtank` ["tank4"], `mixing_tank_cascade`, `excstr` ["pid_cascade"]) across:
       - `AIOM4PublicController(..., units="normalized")`
       - `AIOM4PublicController(..., units="physical")`
       - `ControlV1Session(...)` (`aio.control/v1`)
       - Hold baseline
     over both 8+32 tick takeover and extended 8+128 tick lag/recovery/archive horizon, plus 4 root-cause ablations
     (legacy range-scale CV, MV mode 0.5 vs 1.0, archive OFF vs ON, refresh=1 vs refresh=8).
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
import torch

from aio.m4.control_v1 import (
    ControlV1Capabilities,
    ControlV1Session,
    apply_v1_move,
    compute_v1_available_travel,
    format_iso8601,
    legacy_m4_action_to_v1_move,
)
from aio.m4.core import DirectPolicy, M4Config, decode as m4_decode
from aio.m4.handoff import Channel
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.obs_contract import (
    ACTUAL_SOURCES,
    CV_COORD_RULE,
    LEGACY_CV_COORD_RULE,
    OBS_CONTRACT_VERSION,
    ObsContract,
    build_obs_contract,
    parse_obs_contract,
)
from hflash.compose import attach_supply_cap
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.plants.mech_builder import build_mech
from hflash.protocol.obs import PublicSpec


def _heater_01_point_table() -> dict[str, Any]:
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
            {"from": "steam", "to": "temperature", "direction": "positive"},
            {"from": "cooling", "to": "temperature", "direction": "negative"},
        ],
    }


def _make_active_policy(
    *,
    size: str = "tiny",
    window: int = 32,
    archive: int = 2,
    refresh: int = 8,
    deadband: float = 0.05,
    rel_cv_encode: bool = True,
    archive_order: str = "age_gate",
    seed: int = 5542026,
    head_std: float = 0.12,
) -> DirectPolicy:
    """Build a deterministic `DirectPolicy` with non-zero readout weights for active closed-loop parity tests."""
    torch.manual_seed(seed)
    cfg = M4Config(
        size=size,
        window=window,
        patch=8,
        refresh=refresh,
        fast=5,
        deadband=deadband,
        archive=archive,
        rel_cv_encode=rel_cv_encode,
        archive_order=archive_order,
    )
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, head_std)
        net.out[-1].weight.normal_(0.0, head_std)
        if net.recall is not None:
            net.recall.weight.normal_(0.0, 0.25)
    return net


# ---------------------------------------------------------------------------
# 1. Versioned ObsContract & checkpoint/capabilities locking
# ---------------------------------------------------------------------------
def test_obs_contract_v1_checkpoint_lock_and_capabilities(tmp_path: Path) -> None:
    net = _make_active_policy(window=32, archive=2, refresh=8, rel_cv_encode=True)
    c_dict = build_obs_contract(net.cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=True)
    assert c_dict["version"] == OBS_CONTRACT_VERSION
    assert c_dict["cv_coord_rule"] == CV_COORD_RULE
    assert c_dict["mv_mode_encoding"] == "unified_active_1.0"
    assert c_dict["window"] == 32
    assert c_dict["max_archive_k"] == 2
    assert c_dict["refresh_every"] == 8
    assert c_dict["rel_cv_encode"] is True
    assert c_dict["prev_req_semantics"] == "sent_clipped_norm_delta"
    assert c_dict["supports_dynamic_cv_limits"] is True

    # Structural mismatch vs policy cfg MUST fail loudly (never silently accept mismatched contract).
    bad_dict = dict(c_dict, window=64)
    with pytest.raises(ValueError, match="obs_contract.window"):
        parse_obs_contract(bad_dict, net.cfg)

    ckpt_path = tmp_path / "m4_contract_v1.pt"
    torch.save(
        {"config": net.cfg.to_dict(), "policy": net.state_dict(), "obs_contract": c_dict},
        ckpt_path,
    )
    ctl = AIOM4PublicController.from_checkpoint(ckpt_path, device="cpu")
    assert ctl.obs_contract.version == OBS_CONTRACT_VERSION
    assert ctl.use_archive_after_warmup is True
    assert ctl.refresh_every == 8

    pt = _heater_01_point_table()
    sess = ControlV1Session.from_checkpoint(pt, ckpt_path, device="cpu", decision_mode="shadow")
    caps = sess.capabilities()
    assert caps["input_transform_version"] == OBS_CONTRACT_VERSION
    assert caps["mv_mode_encoding"] == "unified_active_1.0"
    assert caps["window"] == 32
    assert caps["max_archive_k"] == 2
    assert caps["refresh_every"] == 8
    assert caps["supports_dynamic_cv_limits"] is True
    assert caps["prev_req_semantics"] == "sent_clipped_norm_delta"
    assert caps["backfill_grid_rule"] == "explicit_timestamps_or_t_now_anchored_period"
    assert set(caps["req_sources"]) == {"sent", "advisory_confirmed_clipped", "applied_delta_proxy", "unknown"}
    assert set(caps["ack_verification_modes"]) == {"verified", "unconfigured_degraded"}
    assert caps["obs_contract"] == c_dict
    assert isinstance(sess.capabilities, ControlV1Capabilities)


# ---------------------------------------------------------------------------
# 2. All 3 Issue #554 heater_01 edge cases
# ---------------------------------------------------------------------------
def test_edge_case_1_resolution_none_bidirectional_roundtrip() -> None:
    """#554 edge case 1: `resolution=None` never crashes Channel or apply_v1_move and stays continuous."""
    # Direct Channel(quantum=None) normalizes safely to 0.0.
    ch_none = Channel(
        name="steam", role="sp", units="t/h", lo=20.0, hi=80.0, step=2.0, quantum=None, seconds_stale=20.0  # type: ignore[arg-type]
    )
    assert ch_none.quantum == 0.0

    # Bidirectional legacy_m4_action_to_v1_move maps quantum=0.0 back to resolution=None cleanly.
    res = legacy_m4_action_to_v1_move(ch_none, applied_base=51.0, raw_action=0.37, elapsed_s=10.0)
    assert res["status"] == "suggest"
    assert res["delta"] == pytest.approx(0.74, abs=1e-9)
    assert res["proposed"] == pytest.approx(51.74, abs=1e-9)
    assert res["move"] == pytest.approx(0.37, abs=1e-7)

    # Full ControlV1Session with resolution=None AND omitted resolution + DirectPolicy (m4_latent).
    pt = _heater_01_point_table()
    pt["mv"]["steam"]["resolution"] = None
    pt["mv"]["cooling"].pop("resolution", None)
    net = _make_active_policy(window=16, archive=0, deadband=0.01, seed=55411, head_std=0.25)
    sess = ControlV1Session(pt, policy=net, decision_mode="advisory")
    assert sess._mv_channels["steam"].quantum == 0.0
    assert sess._mv_channels["cooling"].quantum == 0.0
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 76.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ]
    )
    dec = sess.suggest("2026-12-21T10:00:00Z")
    for mid in ("steam", "cooling"):
        assert dec["moves"][mid]["status"] in ("suggest", "hold")
        assert dec["moves"][mid]["proposed"] is not None


def test_edge_case_2_valid_until_tightening_and_strict_ack_verification() -> None:
    """#554 edge case 2: permit age 19s tightens valid_until <= +1s; bad/stale/older/mismatched ack rejected."""
    pt = _heater_01_point_table()
    # max_age_s=20, ttl_s=5; write_allowed sampled at 09:59:41Z (age 19s at 10:00:00Z -> expires 10:00:01Z!).
    sess = ControlV1Session(pt, policy=lambda h, s, t: [0.5, -0.5], decision_mode="advisory")
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.2, "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:41Z", "available_at": "2026-12-21T09:59:42Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:59Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ]
    )
    dec1 = sess.suggest("2026-12-21T10:00:00Z", decision_id="req-100")
    assert dec1["valid_until"] == "2026-12-21T10:00:01Z"
    assert dec1["moves"]["steam"]["status"] == "suggest"
    # No ack configured/present -> explicitly marked unconfigured_degraded.
    assert dec1["ack_modes"]["steam"] == "unconfigured_degraded"
    assert sess._last_mv_states["steam"]["ack_mode"] == "unconfigured_degraded"

    # Bad quality "accepted" ack MUST NOT pass!
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.5, "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 52.0, "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "bad"},
            {"signal": "cooling.applied", "value": 28.0, "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:09Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            # Stale "accepted" ack on cooling (sampled 25s ago > max_age_s=20)
            {"signal": "cooling.ack", "value": "accepted", "sampled_at": "2026-12-21T09:59:45Z", "available_at": "2026-12-21T09:59:46Z", "quality": "good"},
        ]
    )
    dec2 = sess.suggest("2026-12-21T10:00:10Z")
    assert dec2["moves"]["steam"]["status"] == "unavailable"
    assert dec2["moves"]["steam"]["reason"] == "ack_quality_bad"
    assert dec2["ack_modes"]["steam"] == "verified"
    assert dec2["moves"]["cooling"]["status"] == "unavailable"
    assert dec2["moves"]["cooling"]["reason"] == "ack_stale"
    assert dec2["ack_modes"]["cooling"] == "verified"

    # Ack older than latest `sent` AND mismatched `request_id` MUST both reject!
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.6, "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.applied", "value": 52.0, "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.sent", "value": 53.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:18Z", "quality": "good", "request_id": "req-201"},
            {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:15Z", "available_at": "2026-12-21T10:00:16Z", "quality": "good", "request_id": "req-201"},
            {"signal": "cooling.applied", "value": 28.0, "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:19Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.sent", "value": 27.0, "sampled_at": "2026-12-21T10:00:17Z", "available_at": "2026-12-21T10:00:17Z", "quality": "good", "request_id": "req-202"},
            {"signal": "cooling.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:18Z", "quality": "good", "request_id": "req-OLD"},
        ]
    )
    dec3 = sess.suggest("2026-12-21T10:00:20Z")
    assert dec3["moves"]["steam"]["status"] == "unavailable"
    assert dec3["moves"]["steam"]["reason"] == "ack_older_than_sent"
    assert dec3["moves"]["cooling"]["status"] == "unavailable"
    assert dec3["moves"]["cooling"]["reason"] == "ack_request_id_mismatch"

    # Matching fresh good ack >= sent.sampled_at with matching request_id passes with ack_mode="verified"!
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 78.7, "sampled_at": "2026-12-21T10:00:29Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "steam.applied", "value": 53.0, "sampled_at": "2026-12-21T10:00:29Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "steam.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:25Z", "available_at": "2026-12-21T10:00:25Z", "quality": "good", "request_id": "req-201"},
            {"signal": "cooling.applied", "value": 27.0, "sampled_at": "2026-12-21T10:00:29Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "cooling.ack", "value": "accepted", "sampled_at": "2026-12-21T10:00:25Z", "available_at": "2026-12-21T10:00:25Z", "quality": "good", "request_id": "req-202"},
        ]
    )
    dec4 = sess.suggest("2026-12-21T10:00:30Z")
    assert dec4["moves"]["steam"]["status"] == "suggest"
    assert dec4["moves"]["cooling"]["status"] == "suggest"
    assert dec4["ack_modes"]["steam"] == "verified"
    assert dec4["ack_modes"]["cooling"] == "verified"


def test_edge_case_3_dynamic_cv_and_mv_limit_tightening_oob_recovery() -> None:
    """#554 edge case 3: `target=80, PV=84, hi: 92 -> 81` updates spec_enc & allows recovery; MV OOB moves strictly inward."""
    pt = _heater_01_point_table()
    # Policy requests corrective cooling (steam down -0.5, cooling up +0.5).
    sess = ControlV1Session(pt, policy=lambda h, s, t: [-0.5, 0.5], decision_mode="advisory")
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 84.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T09:59:58Z", "available_at": "2026-12-21T09:59:59Z", "quality": "good"},
        ]
    )
    dec1 = sess.suggest("2026-12-21T10:00:00Z")
    row0_before = list(sess._history_rows[0][0])
    assert sess._last_spec_enc is not None
    # Initial hi=92 -> (92 - 80) / 0.5 = 24 -> clamped to +16.0; lo=65 -> (65 - 80) / 0.5 = -30 -> -16.0
    assert sess._last_spec_enc[0][0] == pytest.approx(-16.0)
    assert sess._last_spec_enc[0][1] == pytest.approx(16.0)
    assert dec1["moves"]["steam"]["status"] == "suggest"

    # Tighten CV upper operating limit dynamically 92 -> 81 while PV=84 > 81 and target=80 <= 81!
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 84.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "temperature.limit_high", "value": 81.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.applied", "value": 50.0, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 31.5, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:08Z", "available_at": "2026-12-21T10:00:09Z", "quality": "good"},
        ]
    )
    dec2 = sess.suggest("2026-12-21T10:00:10Z")
    # spec_enc immediately reflects tightened hi_cv_norm = (81 - 80) / 0.5 = +2.0!
    assert sess._last_spec_enc[0][1] == pytest.approx(2.0)
    # Historical row 0 NEVER rewritten!
    assert sess._history_rows[0][0] == row0_before
    # PV=84 > 81 MUST NOT reject — corrective moves remain permitted!
    assert dec2["moves"]["steam"]["status"] == "suggest" and dec2["moves"]["steam"]["delta"] < 0.0
    assert dec2["moves"]["cooling"]["status"] == "suggest" and dec2["moves"]["cooling"]["delta"] > 0.0

    # MV tightened upper limit past current base (`base=84, hi=81, low=20, max_step=2`):
    # moving DOWN toward 81 is allowed (84 -> 82), moving UP is blocked (0.0)!
    dn, up = compute_v1_available_travel(84.0, low=20.0, high=81.0, max_step=2.0, elapsed_s=10.0)
    assert dn == pytest.approx(2.0) and up == 0.0
    prop_dn, delta_dn, r_dn = apply_v1_move(84.0, -1.0, down_avail=dn, up_avail=up, low=20.0, high=81.0, resolution=0.5)
    assert prop_dn == pytest.approx(82.0) and delta_dn == pytest.approx(-2.0) and r_dn is None
    prop_up, delta_up, r_up = apply_v1_move(84.0, +1.0, down_avail=dn, up_avail=up, low=20.0, high=81.0, resolution=0.5)
    assert prop_up == pytest.approx(84.0) and delta_up == 0.0 and r_up == "blocked_by_limit_or_travel"

    # Also test live MV dynamic limit tightening in ControlV1Session (`steam.applied=84, steam.limit_high=81`):
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 82.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.applied", "value": 84.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.limit_high", "value": 81.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "steam.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 33.0, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.write_allowed", "value": True, "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
            {"signal": "cooling.mode", "value": "auto", "sampled_at": "2026-12-21T10:00:18Z", "available_at": "2026-12-21T10:00:19Z", "quality": "good"},
        ]
    )
    dec3 = sess.suggest("2026-12-21T10:00:20Z")
    # Policy requested -0.5 on steam -> moves downward from 84.0 to 83.0 toward 81.0!
    assert dec3["moves"]["steam"]["status"] == "suggest"
    assert dec3["moves"]["steam"]["proposed"] == pytest.approx(83.0)
    assert dec3["moves"]["steam"]["delta"] == pytest.approx(-1.0)

    # Limit conflict (`low > high`) MUST still refuse with `limit_conflict`!
    sess.ingest(
        [
            {"signal": "temperature.pv", "value": 81.0, "sampled_at": "2026-12-21T10:00:28Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "temperature.limit_high", "value": 81.0, "sampled_at": "2026-12-21T10:00:28Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "steam.limit_low", "value": 85.0, "sampled_at": "2026-12-21T10:00:28Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "steam.applied", "value": 83.0, "sampled_at": "2026-12-21T10:00:28Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
            {"signal": "cooling.applied", "value": 34.0, "sampled_at": "2026-12-21T10:00:28Z", "available_at": "2026-12-21T10:00:29Z", "quality": "good"},
        ]
    )
    dec4 = sess.suggest("2026-12-21T10:00:30Z")
    assert dec4["moves"]["steam"]["status"] == "unavailable"
    assert dec4["moves"]["steam"]["reason"] == "limit_conflict"


# ---------------------------------------------------------------------------
# 3. Archive chunk sensitivity (`W=128, K=2`: ticks `-255..-145`)
# ---------------------------------------------------------------------------
def test_archive_chunk_sensitivity_w128_k2_and_bulk_stepwise_parity() -> None:
    """#554 archive contract: with W=128, K=2 (385 ticks), perturbing ticks `-255..-145` changes archive_edges & raw action."""
    pt = _heater_01_point_table()
    net = _make_active_policy(size="tiny", window=128, archive=2, refresh=8, deadband=0.02, rel_cv_encode=True, seed=55499, head_std=0.25)
    n_ticks = 128 * (1 + 2) + 1  # 385 ticks: indices 0..384
    t0 = datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc)

    def _build_events(perturb_archive_band: bool) -> list[dict[str, Any]]:
        evs: list[dict[str, Any]] = []
        for idx in range(n_ticks):
            tk = t0 + timedelta(seconds=10 * idx)
            ts = format_iso8601(tk)
            rel = idx - (n_ticks - 1)  # -384 .. 0
            pv = 80.0 + 0.4 * ((idx % 11) - 5) / 5.0
            steam_q = 50.0 + 1.5 * ((idx % 7) - 3) / 3.0
            cool_q = 30.0
            if perturb_archive_band and (-255 <= rel <= -145):
                # Strongly perturb ONLY ticks -255..-145 (strictly inside archive chunk 1, outside recent W=128!)
                pv += 4.5 if (idx % 2 == 0) else -4.5
                steam_q += 8.0 if (idx % 4 < 2) else -8.0
                cool_q += 6.0 if (idx % 4 < 2) else -6.0
            evs.extend(
                [
                    {"signal": "temperature.pv", "value": round(pv, 5), "sampled_at": ts, "available_at": ts, "quality": "good"},
                    {"signal": "steam.applied", "value": round(steam_q, 5), "sampled_at": ts, "available_at": ts, "quality": "good"},
                    {"signal": "cooling.applied", "value": round(cool_q, 5), "sampled_at": ts, "available_at": ts, "quality": "good"},
                ]
            )
        return evs

    t_last = format_iso8601(t0 + timedelta(seconds=10 * (n_ticks - 1)))
    evs_a = _build_events(False)
    evs_b = _build_events(True)

    s_a = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=True)
    s_a.ingest(evs_a)
    s_a.suggest(t_last)

    s_b = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=True)
    s_b.ingest(evs_b)
    s_b.suggest(t_last)

    assert len(s_a._history_rows) == n_ticks and len(s_b._history_rows) == n_ticks
    assert s_a._last_infer_meta is not None and s_b._last_infer_meta is not None
    assert s_a._last_infer_meta["archive_k"] == 2
    assert s_a._last_infer_meta["archive_end_ticks"] == (128, 256)
    assert s_a._last_infer_meta["archive_age_s"] == pytest.approx([2560.0, 1280.0])

    # Recent window (last 129 rows) MUST be identical between A and B!
    assert s_a._history_rows[-129:] == s_b._history_rows[-129:]
    # Archive edges and raw policy mu MUST differ when ticks -255..-145 change!
    arc_diff = float((s_a._last_infer_meta["archive_edges"] - s_b._last_infer_meta["archive_edges"]).abs().max().item())
    mu_diff = float((s_a._last_infer_meta["mu_tensor"] - s_b._last_infer_meta["mu_tensor"]).abs().max().item())
    assert arc_diff > 1e-3, f"Expected archive_edges sensitivity > 1e-3, got {arc_diff}"
    assert mu_diff > 1e-4, f"Expected raw action sensitivity > 1e-4, got {mu_diff}"

    # Control check: with use_archive=False, modifying ticks -255..-145 causes EXACT 0.0 difference!
    s_noarc_a = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=False)
    s_noarc_a.ingest(evs_a)
    s_noarc_a.suggest(t_last)
    s_noarc_b = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=False)
    s_noarc_b.ingest(evs_b)
    s_noarc_b.suggest(t_last)
    assert s_noarc_a._last_infer_meta is not None and s_noarc_b._last_infer_meta is not None
    noarc_diff = float((s_noarc_a._last_infer_meta["mu_tensor"] - s_noarc_b._last_infer_meta["mu_tensor"]).abs().max().item())
    assert noarc_diff == 0.0

    # Bulk-ingest vs stepwise parity at full 385-tick archive horizon (exact same rows, archive_edges, and mu!).
    s_step = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=True)
    for idx in range(n_ticks):
        tk_s = format_iso8601(t0 + timedelta(seconds=10 * idx))
        s_step.ingest(evs_b[idx * 3 : (idx + 1) * 3])
        s_step.suggest(tk_s)
    assert s_step._history_rows == s_b._history_rows
    assert s_step._last_infer_meta is not None
    assert float((s_step._last_infer_meta["archive_edges"] - s_b._last_infer_meta["archive_edges"]).abs().max().item()) < 1e-6
    assert float((s_step._last_infer_meta["mu_tensor"] - s_b._last_infer_meta["mu_tensor"]).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 4. 3-Plant Delivery Replay Parity (`qtank`, `mixing_tank_cascade`, `excstr`)
# ---------------------------------------------------------------------------
_PLANT_MV_KINDS: dict[str, dict[str, str]] = {
    "qtank": {"v1": "direct", "v2": "direct"},
    "mixing_tank_cascade": {
        "F_hot_sp": "pid_sp",
        "F_cold_sp": "pid_sp",
        "F_out_sp": "pid_sp",
        "Q_coil": "direct",
    },
    "excstr": {"Tsp": "pid_sp", "q": "direct"},
}


def _hflash_phys_to_v1_point_table(
    plant_name: str,
    spec_phys: Any,
    obs0: Mapping[str, torch.Tensor],
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    """Convert an Hflash physical `PublicSpec` + tick-0 `Obs` into a canonical `aio.control/v1` point table."""
    dt_s = float(obs0["dt"][0].item())
    row_names = list(spec_phys.row_names)
    mv_names = list(spec_phys.mv_names)

    cv_tbl: dict[str, dict[str, Any]] = {}
    dv_tbl: dict[str, dict[str, Any]] = {}
    cv_order: list[str] = []
    dv_order: list[str] = []

    for i, rname in enumerate(row_names):
        if float(obs0["cv_mask"][0, i].item()) <= 0.5:
            continue
        is_dv = float(obs0["cv_is_dv"][0, i].item()) > 0.5
        is_zone = float(obs0["cv_is_zone"][0, i].item()) > 0.5
        lo_i = float(obs0["cv_lo"][0, i].item())
        hi_i = float(obs0["cv_hi"][0, i].item())
        if is_dv:
            dv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": "eu",
                "range": [lo_i, hi_i],
            }
            dv_order.append(rname)
        elif is_zone:
            zw = float(obs0["cv_zone_weight"][0, i].item())
            pr = zw if zw > 0.0 else float(obs0["cv_priority"][0, i].item())
            cv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": "eu",
                "range": [lo_i, hi_i],
                "zone": {"low": lo_i, "high": hi_i},
                "priority": pr,
            }
            cv_order.append(rname)
        else:
            cv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": "eu",
                "range": [lo_i, hi_i],
                "limits": {"low": lo_i, "high": hi_i},
                "target": float(obs0["cv_target"][0, i].item()),
                "tolerance": float(obs0["cv_tol"][0, i].item()),
                "priority": float(obs0["cv_priority"][0, i].item()),
            }
            cv_order.append(rname)

    mv_kind_map = _PLANT_MV_KINDS.get(plant_name, {})
    mv_tbl: dict[str, dict[str, Any]] = {}
    mv_order: list[str] = []
    for j, mname in enumerate(mv_names):
        if float(obs0["mv_mask"][0, j].item()) <= 0.5:
            continue
        lo_j = float(obs0["mv_lo"][0, j].item())
        hi_j = float(obs0["mv_hi"][0, j].item())
        slew_j = float(obs0["mv_slew_nom"][0, j].item())
        mv_tbl[mname] = {
            "kind": mv_kind_map.get(mname, "direct"),
            "command": f"{mname}.CMD",
            "applied": f"{mname}.APPLIED",
            "mode": f"{mname}.MODE",
            "write_allowed": f"{mname}.APC_OK",
            "unit": "eu",
            "range": [lo_j, hi_j],
            "limits": {"low": lo_j, "high": hi_j},
            "max_step": slew_j,
            "resolution": None,  # Exercises Edge Case 1 live across all 3 plants!
        }
        mv_order.append(mname)

    # Build qualitative CV-MV links matching Hflash `pairing` & `gain_sign` (same as `_build_prior`).
    links: list[dict[str, Any]] = []
    pairing = obs0["pairing"][0]
    gain_sign = obs0["gain_sign"][0]
    for i, rname in enumerate(row_names):
        if rname not in cv_tbl:
            continue
        for j, mname in enumerate(mv_names):
            if mname not in mv_tbl:
                continue
            if float(pairing[i, j].item()) > 0.5:
                gs = float(gain_sign[j].item())
                direction = "positive" if gs > 0.5 else ("negative" if gs < -0.5 else "unknown")
                links.append({"from": mname, "to": rname, "direction": direction})

    pt = {
        "version": "aio.control/v1",
        "id": f"replay_{plant_name}",
        "revision": "1",
        "period_s": dt_s,
        "max_age_s": max(2.0 * dt_s, 30.0),
        "ttl_s": dt_s,
        "cv": cv_tbl,
        "mv": mv_tbl,
        "links": links,
    }
    if dv_tbl:
        pt["dv"] = dv_tbl
    return pt, cv_order, dv_order, mv_order


def _obs_phys_to_v1_events(
    obs_p: Mapping[str, torch.Tensor],
    spec_phys: Any,
    t_now: datetime,
    *,
    include_ack: bool = True,
) -> list[dict[str, Any]]:
    """Translate one Hflash physical `Obs` into causal `aio.control/v1` events at `t_now`."""
    ts = format_iso8601(t_now)
    evs: list[dict[str, Any]] = []
    for i, rname in enumerate(spec_phys.row_names):
        if float(obs_p["cv_mask"][0, i].item()) <= 0.5:
            continue
        age_s = max(0.0, float(obs_p["cv_age"][0, i].item()))
        t_samp = format_iso8601(t_now - timedelta(seconds=age_s))
        known = float(obs_p["cv_known"][0, i].item()) > 0.5
        evs.append(
            {
                "signal": f"{rname}.pv",
                "value": float(obs_p["cv_value"][0, i].item()),
                "sampled_at": t_samp,
                "available_at": ts,
                "quality": "good" if known else "bad",
            }
        )
        is_dv = float(obs_p["cv_is_dv"][0, i].item()) > 0.5
        is_zone = float(obs_p["cv_is_zone"][0, i].item()) > 0.5
        if not is_dv:
            lo_i = float(obs_p["cv_lo"][0, i].item())
            hi_i = float(obs_p["cv_hi"][0, i].item())
            if is_zone:
                evs.append({"signal": f"{rname}.zone_low", "value": lo_i, "sampled_at": ts, "available_at": ts, "quality": "good"})
                evs.append({"signal": f"{rname}.zone_high", "value": hi_i, "sampled_at": ts, "available_at": ts, "quality": "good"})
            else:
                evs.append({"signal": f"{rname}.target", "value": float(obs_p["cv_target"][0, i].item()), "sampled_at": ts, "available_at": ts, "quality": "good"})
                evs.append({"signal": f"{rname}.limit_low", "value": lo_i, "sampled_at": ts, "available_at": ts, "quality": "good"})
                evs.append({"signal": f"{rname}.limit_high", "value": hi_i, "sampled_at": ts, "available_at": ts, "quality": "good"})

    ach_known_t = obs_p.get("mv_ach_known")
    ach_t = obs_p.get("mv_achieved")
    for j, mname in enumerate(spec_phys.mv_names):
        if float(obs_p["mv_mask"][0, j].item()) <= 0.5:
            continue
        evs.extend(
            [
                {"signal": f"{mname}.applied", "value": float(obs_p["mv_pos"][0, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.limit_low", "value": float(obs_p["mv_lo"][0, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.limit_high", "value": float(obs_p["mv_hi"][0, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
        if ach_t is not None and ach_known_t is not None and float(ach_known_t[0, j].item()) > 0.5:
            evs.append({"signal": f"{mname}.actual", "value": float(ach_t[0, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"})
        if include_ack:
            evs.append({"signal": f"{mname}.ack", "value": "accepted", "sampled_at": ts, "available_at": ts, "quality": "good"})
    return evs


def _summarize_rollout_metrics(
    losses: list[float],
    in_specs: list[float],
    travels: list[float],
    trips: int,
) -> dict[str, float]:
    n = max(1, len(losses))
    j_mean = sum(losses) / n
    top_k = max(1, (n + 9) // 10)
    worst10 = sum(sorted(losses, reverse=True)[:top_k]) / top_k
    return dict(
        J=round(j_mean, 8),
        worst10=round(worst10, 8),
        in_spec=round(sum(in_specs) / n, 8),
        travel=round(sum(travels), 8),
        trips=int(trips),
    )


def run_plant_delivery_parity(
    plant_name: str,
    net: DirectPolicy,
    *,
    prefix_steps: int = 8,
    takeover_steps: int = 32,
    seed: int = 55400,
    use_archive: bool = True,
    sim_dtype: torch.dtype = torch.float64,
    v1_contract_override: Optional[ObsContract] = None,
    v1_refresh_override: Optional[int] = None,
    v1_use_archive_override: Optional[bool] = None,
) -> dict[str, Any]:
    """Run identical causal 3-entry + Hold replay on one Hflash mechanistic plant and measure exact parity."""
    batch = build_mech(
        1,
        seed=seed,
        plants=[plant_name],
        dims="compact",
        device=torch.device("cpu"),
        dtype=sim_dtype,
        nseg=2,
        permute_slots=False,
        include_contrib=False,
        quiet=True,
        fast_train=True,
    )
    spec_n = batch.public_spec(units="normalized", unpaired=False)
    spec_p = batch.public_spec(units="physical", unpaired=False)
    st0 = hflash_reset(batch, calm=True)
    obs0_p = hflash_observe(batch, st0, 0, units="physical", unpaired=False)
    pt, cv_order, dv_order, mv_order = _hflash_phys_to_v1_point_table(plant_name, spec_p, obs0_p)

    # Confirm row ordering matches between Hflash spec_p and ControlV1Session (CVs then DVs).
    assert cv_order + dv_order == list(spec_p.row_names), (
        f"Row ordering mismatch on {plant_name}: {cv_order + dv_order} vs {list(spec_p.row_names)}"
    )
    assert mv_order == list(spec_p.mv_names)

    contract = parse_obs_contract(
        build_obs_contract(net.cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=use_archive),
        net.cfg,
    )
    ctl_norm = AIOM4PublicController(net, obs_contract=contract, use_archive_after_warmup=use_archive)
    ctl_phys = AIOM4PublicController(net, obs_contract=contract, use_archive_after_warmup=use_archive)
    ctl_norm.reset(spec_n)
    ctl_phys.reset(spec_p)

    v1_contract = contract if v1_contract_override is None else v1_contract_override
    sess_v1 = ControlV1Session(
        pt,
        policy=net,
        decision_mode="advisory",
        obs_contract=v1_contract,
        use_archive=use_archive if v1_use_archive_override is None else v1_use_archive_override,
        refresh_every=v1_refresh_override,
    )

    dt_s = float(obs0_p["dt"][0].item())
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    st_n = st0.clone()
    st_p = st0.clone()
    st_v1 = st0.clone()
    st_hold = st0.clone()
    zero_a = torch.zeros((1, batch.nmv), dtype=sim_dtype)

    # 1. Exact zero-delta causal prefix (`prefix_steps` ticks), freezing exact replay timestamps.
    prefix_timestamps: list[datetime] = []
    for k in range(prefix_steps):
        on = hflash_observe(batch, st_n, k, units="normalized", unpaired=False)
        op = hflash_observe(batch, st_p, k, units="physical", unpaired=False)
        op_v1 = hflash_observe(batch, st_v1, k, units="physical", unpaired=False)
        ctl_norm.observe_external_step(on, zero_a)
        ctl_phys.observe_external_step(op, zero_a)
        tk = t0 + timedelta(seconds=k * dt_s)
        prefix_timestamps.append(tk)
        sess_v1.ingest(_obs_phys_to_v1_events(op_v1, spec_p, tk))
        st_n, _ = hflash_step(batch, st_n, zero_a, k, calm=True)
        st_p, _ = hflash_step(batch, st_p, zero_a, k, calm=True)
        st_v1, _ = hflash_step(batch, st_v1, zero_a, k, calm=True)
        st_hold, _ = hflash_step(batch, st_hold, zero_a, k, calm=True)
    sess_v1.register_decision_timestamps(prefix_timestamps)

    # 2. Takeover horizon (`takeover_steps` ticks).
    max_feat_diff_np = 0.0
    max_feat_diff_nv1 = 0.0
    max_feat_diff_pv1 = 0.0
    max_spec_diff_nv1 = 0.0
    max_act_diff_np = 0.0
    max_act_diff_nv1 = 0.0
    max_act_diff_pv1 = 0.0
    max_delta_diff_nv1 = 0.0
    max_action_mag = 0.0

    rec_n: dict[str, list[float]] = dict(losses=[], in_specs=[], travels=[])
    rec_p: dict[str, list[float]] = dict(losses=[], in_specs=[], travels=[])
    rec_v1: dict[str, list[float]] = dict(losses=[], in_specs=[], travels=[])
    rec_h: dict[str, list[float]] = dict(losses=[], in_specs=[], travels=[])
    trips = dict(norm=0, phys=0, v1=0, hold=0)

    for step_i in range(takeover_steps):
        k = prefix_steps + step_i
        tk = t0 + timedelta(seconds=k * dt_s)

        on = hflash_observe(batch, st_n, k, units="normalized", unpaired=False)
        op = hflash_observe(batch, st_p, k, units="physical", unpaired=False)
        op_v1 = hflash_observe(batch, st_v1, k, units="physical", unpaired=False)

        a_n = ctl_norm.act(on)
        a_p = ctl_phys.act(op)

        sess_v1.ingest(_obs_phys_to_v1_events(op_v1, spec_p, tk))
        dec_v1 = sess_v1.suggest(tk)

        # Convert v1 executable delta back to Hflash normalized action `delta / mv_slew_nom`.
        a_v1_vals: list[float] = []
        delta_v1_vals: list[float] = []
        for j, mname in enumerate(mv_order):
            mv_d = dec_v1["moves"][mname]
            assert mv_d["status"] in ("suggest", "hold"), f"{plant_name} k={k} mv={mname}: {mv_d}"
            slew_j = float(op_v1["mv_slew_nom"][0, j].item())
            d_j = float(mv_d["delta"])
            delta_v1_vals.append(d_j)
            a_v1_vals.append(max(-1.0, min(1.0, d_j / slew_j)) if slew_j > 1e-12 else 0.0)
        a_v1 = torch.tensor([a_v1_vals], dtype=sim_dtype)

        # Compare internal encoded features & raw actions!
        enc_n = ctl_norm._last_encoded
        enc_p = ctl_phys._last_encoded
        meta_v1 = sess_v1._last_infer_meta
        assert enc_n is not None and enc_p is not None and meta_v1 is not None

        f_np = max(
            float((enc_n["row"] - enc_p["row"]).abs().max().item()),
            float((enc_n["spec"] - enc_p["spec"]).abs().max().item()),
            float((enc_n["fast"] - enc_p["fast"]).abs().max().item()),
        )
        f_nv1 = max(
            float((enc_n["row"] - meta_v1["row_tensor"]).abs().max().item()),
            float((enc_n["fast"] - meta_v1["fast_tensor"]).abs().max().item()),
        )
        f_pv1 = max(
            float((enc_p["row"] - meta_v1["row_tensor"]).abs().max().item()),
            float((enc_p["spec"] - meta_v1["spec_tensor"]).abs().max().item()),
            float((enc_p["fast"] - meta_v1["fast_tensor"]).abs().max().item()),
        )
        sp_nv1 = float((enc_n["spec"] - meta_v1["spec_tensor"]).abs().max().item())
        max_feat_diff_np = max(max_feat_diff_np, f_np)
        max_feat_diff_nv1 = max(max_feat_diff_nv1, f_nv1, sp_nv1)
        max_feat_diff_pv1 = max(max_feat_diff_pv1, f_pv1)
        max_spec_diff_nv1 = max(max_spec_diff_nv1, sp_nv1)

        mu_v1 = meta_v1["mu_tensor"]
        dec_v1_raw = m4_decode(mu_v1, net.cfg.deadband).clamp(-1.0, 1.0).to(dtype=sim_dtype)
        act_np = float((a_n - a_p).abs().max().item())
        act_nv1 = float((a_n - dec_v1_raw).abs().max().item())
        act_pv1 = float((a_p - dec_v1_raw).abs().max().item())
        max_act_diff_np = max(max_act_diff_np, act_np)
        max_act_diff_nv1 = max(max_act_diff_nv1, act_nv1)
        max_act_diff_pv1 = max(max_act_diff_pv1, act_pv1)
        max_action_mag = max(max_action_mag, float(a_n.abs().max().item()))

        # Compare executable physical MV deltas between Hflash physical and ControlV1Session.
        u_p_before = op["mv_pos"][0]
        slew_p = op["mv_slew_nom"][0]
        lo_p = op["mv_lo"][0]
        hi_p = op["mv_hi"][0]
        u_p_expected = torch.clamp(u_p_before + a_p[0] * slew_p, lo_p, hi_p)
        delta_p_expected = (u_p_expected - u_p_before).tolist()
        for dp, dv1 in zip(delta_p_expected, delta_v1_vals):
            max_delta_diff_nv1 = max(max_delta_diff_nv1, abs(dp - dv1))

        # Step all 4 plants forward identically!
        st_n_next, out_n = hflash_step(batch, st_n, a_n, k, calm=True)
        st_p_next, out_p = hflash_step(batch, st_p, a_p, k, calm=True)
        st_v1_next, out_v1 = hflash_step(batch, st_v1, a_v1, k, calm=True)
        st_h_next, out_h = hflash_step(batch, st_hold, zero_a, k, calm=True)

        for rec, st_cur, st_nxt, out_k, key in (
            (rec_n, st_n, st_n_next, out_n, "norm"),
            (rec_p, st_p, st_p_next, out_p, "phys"),
            (rec_v1, st_v1, st_v1_next, out_v1, "v1"),
            (rec_h, st_hold, st_h_next, out_h, "hold"),
        ):
            rec["losses"].append(float(out_k.loss[0].item()))
            out_any = bool(out_k.outside[0].any().item())
            rec["in_specs"].append(0.0 if out_any else 1.0)
            rec["travels"].append(float((st_nxt.u[0] - st_cur.u[0]).abs().sum().item()))
            if bool(out_k.trip[0].item()) or bool(out_k.fail[0].item()):
                trips[key] += 1

        st_n, st_p, st_v1, st_hold = st_n_next, st_p_next, st_v1_next, st_h_next

    return dict(
        plant=plant_name,
        prefix_steps=prefix_steps,
        takeover_steps=takeover_steps,
        max_action_mag=round(max_action_mag, 6),
        max_abs_feature_diff_norm_vs_phys=max_feat_diff_np,
        max_abs_feature_diff_norm_vs_v1=max_feat_diff_nv1,
        max_abs_feature_diff_phys_vs_v1=max_feat_diff_pv1,
        max_abs_spec_diff_norm_vs_v1=max_spec_diff_nv1,
        max_abs_action_diff_norm_vs_phys=max_act_diff_np,
        max_abs_action_diff_norm_vs_v1=max_act_diff_nv1,
        max_abs_action_diff_phys_vs_v1=max_act_diff_pv1,
        max_abs_exec_delta_diff_phys_vs_v1=max_delta_diff_nv1,
        metrics=dict(
            hflash_normalized=_summarize_rollout_metrics(rec_n["losses"], rec_n["in_specs"], rec_n["travels"], trips["norm"]),
            hflash_physical=_summarize_rollout_metrics(rec_p["losses"], rec_p["in_specs"], rec_p["travels"], trips["phys"]),
            control_v1=_summarize_rollout_metrics(rec_v1["losses"], rec_v1["in_specs"], rec_v1["travels"], trips["v1"]),
            hold=_summarize_rollout_metrics(rec_h["losses"], rec_h["in_specs"], rec_h["travels"], trips["hold"]),
        ),
    )


@pytest.mark.parametrize("plant_name", ["qtank", "mixing_tank_cascade", "excstr"])
def test_three_plant_delivery_replay_parity_short_and_extended(plant_name: str) -> None:
    """Exact cross-entry parity across Hflash normalized, Hflash physical, and `aio.control/v1` on all 3 plants."""
    net = _make_active_policy(
        size="tiny",
        window=32,
        archive=2,
        refresh=8,
        deadband=0.05,
        rel_cv_encode=True,
        archive_order="age_gate",
        seed=5542026,
        head_std=0.10,
    )
    # 1. Standard 8-tick prefix + 32-tick takeover
    rep32 = run_plant_delivery_parity(plant_name, net, prefix_steps=8, takeover_steps=32, seed=55400, use_archive=True)
    assert rep32["max_action_mag"] > 0.01, f"{plant_name} (32t): policy produced near-zero actions!"
    assert rep32["max_abs_feature_diff_norm_vs_phys"] < 1e-4, rep32
    assert rep32["max_abs_feature_diff_norm_vs_v1"] < 1e-4, rep32
    assert rep32["max_abs_action_diff_norm_vs_phys"] < 1e-4, rep32
    assert rep32["max_abs_action_diff_norm_vs_v1"] < 1e-4, rep32
    assert rep32["max_abs_exec_delta_diff_phys_vs_v1"] < 1e-4, rep32
    for key in ("hflash_normalized", "hflash_physical", "control_v1"):
        assert rep32["metrics"][key]["trips"] == 0, f"{plant_name} (32t) {key} tripped!"
    assert rep32["metrics"]["control_v1"]["J"] == pytest.approx(rep32["metrics"]["hflash_normalized"]["J"], abs=1e-4)
    assert rep32["metrics"]["control_v1"]["worst10"] == pytest.approx(rep32["metrics"]["hflash_normalized"]["worst10"], abs=1e-4)
    assert rep32["metrics"]["control_v1"]["in_spec"] == pytest.approx(rep32["metrics"]["hflash_normalized"]["in_spec"], abs=1e-4)
    assert rep32["metrics"]["control_v1"]["travel"] == pytest.approx(rep32["metrics"]["hflash_normalized"]["travel"], abs=1e-4)

    # 2. Extended 8-tick prefix + 128-tick takeover (activates multi-chunk archive K=1 -> K=2 live!).
    rep128 = run_plant_delivery_parity(plant_name, net, prefix_steps=8, takeover_steps=128, seed=55400, use_archive=True)
    assert rep128["max_action_mag"] > 0.01
    assert rep128["max_abs_feature_diff_norm_vs_phys"] < 1e-4, rep128
    assert rep128["max_abs_feature_diff_norm_vs_v1"] < 1e-4, rep128
    assert rep128["max_abs_action_diff_norm_vs_phys"] < 1e-4, rep128
    assert rep128["max_abs_action_diff_norm_vs_v1"] < 1e-4, rep128
    assert rep128["max_abs_exec_delta_diff_phys_vs_v1"] < 1e-4, rep128
    for key in ("hflash_normalized", "hflash_physical", "control_v1"):
        assert rep128["metrics"][key]["trips"] == 0, f"{plant_name} (128t) {key} tripped!"
    assert rep128["metrics"]["control_v1"]["J"] == pytest.approx(rep128["metrics"]["hflash_normalized"]["J"], abs=1e-4)
    assert rep128["metrics"]["control_v1"]["travel"] == pytest.approx(rep128["metrics"]["hflash_normalized"]["travel"], abs=1e-4)


def test_delivery_parity_root_cause_ablations() -> None:
    """Verify all 4 drift root causes (legacy range CV, MV mode 0.5, archive OFF, refresh=1) cause measurable drift when toggled."""
    net = _make_active_policy(
        size="tiny",
        window=32,
        archive=2,
        refresh=8,
        deadband=0.05,
        rel_cv_encode=True,
        archive_order="age_gate",
        seed=5542026,
        head_std=0.10,
    )
    base_contract = parse_obs_contract(
        build_obs_contract(net.cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=True),
        net.cfg,
    )

    # Canonical zero-drift baseline on mixing_tank_cascade (has tracked + zone + DV + 3 pid_sp + 1 direct!)
    rep_clean = run_plant_delivery_parity("mixing_tank_cascade", net, prefix_steps=8, takeover_steps=128, seed=55400, use_archive=True)
    assert rep_clean["max_abs_feature_diff_norm_vs_v1"] < 1e-4
    assert rep_clean["max_abs_action_diff_norm_vs_v1"] < 1e-4
    assert rep_clean["metrics"]["control_v1"]["trips"] == 0

    # Ablation 1: legacy range-scale CV -> large feature & action drift!
    c_legacy_cv = replace(base_contract, cv_coord_rule=LEGACY_CV_COORD_RULE)
    rep_legacy = run_plant_delivery_parity(
        "mixing_tank_cascade", net, prefix_steps=8, takeover_steps=32, seed=55400, use_archive=True, v1_contract_override=c_legacy_cv
    )
    assert rep_legacy["max_abs_feature_diff_norm_vs_v1"] > 0.5
    assert rep_legacy["max_abs_action_diff_norm_vs_v1"] > 1e-3

    # Ablation 2: MV mode 0.5 for pid_sp -> measurable feature (=0.5) & action drift!
    c_mv_half = replace(base_contract, mv_mode_encoding="per_channel_kind")
    rep_mv_half = run_plant_delivery_parity(
        "mixing_tank_cascade", net, prefix_steps=8, takeover_steps=32, seed=55400, use_archive=True, v1_contract_override=c_mv_half
    )
    assert rep_mv_half["max_abs_feature_diff_norm_vs_v1"] >= 0.49
    assert rep_mv_half["max_abs_action_diff_norm_vs_v1"] > 1e-4

    # Ablation 3: archive OFF vs ON after 2*W=64 ticks -> measurable action drift!
    rep_no_arc = run_plant_delivery_parity(
        "mixing_tank_cascade", net, prefix_steps=8, takeover_steps=128, seed=55400, use_archive=True, v1_use_archive_override=False
    )
    assert rep_no_arc["max_abs_action_diff_norm_vs_v1"] > 1e-4

    # Ablation 4: refresh=1 vs refresh=8 -> measurable action drift!
    rep_ref1 = run_plant_delivery_parity(
        "mixing_tank_cascade", net, prefix_steps=8, takeover_steps=32, seed=55400, use_archive=True, v1_refresh_override=1
    )
    assert rep_ref1["max_abs_action_diff_norm_vs_v1"] > 1e-4


def generate_delivery_parity_report(out_path: Optional[Path] = None) -> dict[str, Any]:
    """Generate full JSON delivery parity report across all 3 plants (32t & 128t) + 4 root-cause ablations."""
    net = _make_active_policy(
        size="tiny",
        window=32,
        archive=2,
        refresh=8,
        deadband=0.05,
        rel_cv_encode=True,
        archive_order="age_gate",
        seed=5542026,
        head_std=0.10,
    )
    base_contract = parse_obs_contract(
        build_obs_contract(net.cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=True),
        net.cfg,
    )
    plants = ["qtank", "mixing_tank_cascade", "excstr"]
    report: dict[str, Any] = {
        "obs_contract": base_contract.to_dict(),
        "horizons": {"short_8_plus_32": {}, "extended_8_plus_128": {}},
        "ablations_mixing_tank_cascade": {},
    }
    for pname in plants:
        report["horizons"]["short_8_plus_32"][pname] = run_plant_delivery_parity(
            pname, net, prefix_steps=8, takeover_steps=32, seed=55400, use_archive=True
        )
        report["horizons"]["extended_8_plus_128"][pname] = run_plant_delivery_parity(
            pname, net, prefix_steps=8, takeover_steps=128, seed=55400, use_archive=True
        )

    report["ablations_mixing_tank_cascade"] = {
        "unified_obs_contract_v1": report["horizons"]["extended_8_plus_128"]["mixing_tank_cascade"],
        "legacy_range_cv": run_plant_delivery_parity(
            "mixing_tank_cascade",
            net,
            prefix_steps=8,
            takeover_steps=32,
            seed=55400,
            use_archive=True,
            v1_contract_override=replace(base_contract, cv_coord_rule=LEGACY_CV_COORD_RULE),
        ),
        "mv_mode_0_5": run_plant_delivery_parity(
            "mixing_tank_cascade",
            net,
            prefix_steps=8,
            takeover_steps=32,
            seed=55400,
            use_archive=True,
            v1_contract_override=replace(base_contract, mv_mode_encoding="per_channel_kind"),
        ),
        "archive_off": run_plant_delivery_parity(
            "mixing_tank_cascade",
            net,
            prefix_steps=8,
            takeover_steps=128,
            seed=55400,
            use_archive=True,
            v1_use_archive_override=False,
        ),
        "refresh_1": run_plant_delivery_parity(
            "mixing_tank_cascade",
            net,
            prefix_steps=8,
            takeover_steps=32,
            seed=55400,
            use_archive=True,
            v1_refresh_override=1,
        ),
    }
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# 5. Finding 5 — Dual-Loop Shared-Supply 4-Wiring Physical Replay Parity
# ---------------------------------------------------------------------------
DUAL_LOOP_WIRINGS: tuple[tuple[str, str], ...] = (
    ("direct", "direct"),
    ("pid_sp", "pid_sp"),
    ("direct", "pid_sp"),
    ("pid_sp", "direct"),
)
EXECUTION_FIDELITIES: tuple[str, ...] = ("real_inner_loop", "approx_first_order", "role_label_only")


def _wiring_label(wiring: tuple[str, str]) -> str:
    return f"{wiring[0]}/{wiring[1]}"


def _dual_loop_disturbance_schedule(tick: int) -> dict[str, Any]:
    """Deterministic physical timeline shared identically across all 4 wirings."""
    t_amb = 25.0 + (4.0 if 6 <= tick < 18 else (-3.0 if 18 <= tick < 30 else 1.0))
    d_a = -0.18 if 8 <= tick < 22 else (0.12 if 26 <= tick < 34 else 0.0)
    d_b = 0.14 if 10 <= tick < 24 else (-0.16 if 24 <= tick < 36 else 0.0)
    # Shared supply header curtailment during ticks 12..19 exposes hydraulic interaction & anti-windup!
    supply_cap = 42.0 if 12 <= tick < 20 else 65.0
    # Loop B authority revoked during ticks 20..25 and restored cleanly at tick 26..39!
    auth_a = True
    auth_b = not (20 <= tick < 26)
    return dict(
        t_amb=t_amb,
        d_a=d_a,
        d_b=d_b,
        supply_cap=supply_cap,
        auth_a=auth_a,
        auth_b=auth_b,
    )


class DualLoopSharedSupplyPlant:
    """Self-contained physical 2-zone shared-supply header plant supporting all 4 (`direct`/`pid_sp`) wirings.

    Physics (identical core across all 4 wirings):
      - 2 coupled thermal zones (`zone_a`, `zone_b`, targets 75.0°C & 70.0°C) fed from one shared
        hot-utility supply header with hard flow capacity `supply_cap(t)` (t/h).
      - Exact supply header mass balance at every sub-step:
          `F_dem_i = K_v_i * v_i`,  `F_header = min(F_dem_a + F_dem_b, supply_cap)`,
          `F_actual_i = F_dem_i * (F_header / max(F_dem_a + F_dem_b, 1e-12))`.
      - When wired `"direct"`: supervisory MV writes valve command (`%`) to first-order valve positioner.
      - When wired `"pid_sp"` with `fidelity="real_inner_loop"`: real sub-stepped inner PI flow controller
        with back-calculation anti-windup drives the physical valve positioner (`pid_output` in `[0, 100]%`)
        so `actual = F_actual_i` tracks flow setpoint `applied = SP_i` when unconstrained and exhibits
        genuine windup-protected saturation gap (`applied - actual > 0`) under supply-header curtailment.
      - Explicit fidelity tags distinguish `"real_inner_loop"`, `"approx_first_order"`, and `"role_label_only"`.
    """

    PERIOD_S: float = 10.0
    SUB_STEPS: int = 10
    TARGET_A: float = 75.0
    TARGET_B: float = 70.0
    TOL: float = 0.5
    TAU_A: float = 40.0
    TAU_B: float = 45.0
    G_A: float = 0.05
    G_B: float = 0.045
    C_AB: float = 0.004
    KV_A: float = 0.60  # t/h per % valve opening
    KV_B: float = 0.55  # t/h per % valve opening
    TAU_VALVE: float = 3.0
    TAU_APPROX_INNER: float = 4.0

    # Inner PI tuning with back-calculation anti-windup
    PI_KP: float = 2.2
    PI_KI: float = 0.45
    PI_KAW: float = 0.8

    def __init__(self, wiring: tuple[str, str], *, execution_fidelity: str = "real_inner_loop") -> None:
        if wiring not in DUAL_LOOP_WIRINGS:
            raise ValueError(f"Unsupported wiring={wiring!r}")
        if execution_fidelity not in EXECUTION_FIDELITIES:
            raise ValueError(f"Unsupported execution_fidelity={execution_fidelity!r}")
        self.wiring = wiring
        self.execution_fidelity = execution_fidelity
        self.reset()

    def reset(self) -> None:
        self.t_a: float = self.TARGET_A
        self.t_b: float = self.TARGET_B
        # Exact steady-state flows & valve openings at T_a=75, T_b=70, T_amb=25, d=0:
        f_a0 = ((75.0 - 25.0) / self.TAU_A + self.C_AB * (75.0 - 70.0)) / self.G_A  # 25.4 t/h
        f_b0 = ((70.0 - 25.0) / self.TAU_B + self.C_AB * (70.0 - 75.0)) / self.G_B  # ~21.7778 t/h
        self.v_a: float = f_a0 / self.KV_A  # ~42.3333 %
        self.v_b: float = f_b0 / self.KV_B  # ~39.5960 %
        self.f_a: float = f_a0
        self.f_b: float = f_b0
        self.pi_int: dict[str, float] = {"loop_a": self.v_a, "loop_b": self.v_b}
        self.pid_out: dict[str, Optional[float]] = {
            "loop_a": self.v_a if self.wiring[0] == "pid_sp" else None,
            "loop_b": self.v_b if self.wiring[1] == "pid_sp" else None,
        }
        # Applied supervisory bases initialized on each loop's legal engineering grid (`0.1` t/h or `0.5` %):
        v_a_grid = round(self.v_a * 2.0) / 2.0
        v_b_grid = round(self.v_b * 2.0) / 2.0
        f_a_grid = round(f_a0, 1)
        f_b_grid = round(f_b0, 1)
        self.applied: dict[str, float] = {
            "loop_a": f_a_grid if (self.wiring[0] == "pid_sp" and self.execution_fidelity != "role_label_only") else v_a_grid,
            "loop_b": f_b_grid if (self.wiring[1] == "pid_sp" and self.execution_fidelity != "role_label_only") else v_b_grid,
        }
        self.max_balance_err: float = 0.0
        self.cap_bound_substeps: int = 0
        self.pi_sat_substeps: int = 0

    def point_table(self) -> dict[str, Any]:
        mv_tbl: dict[str, dict[str, Any]] = {}
        for idx, (mid, kind) in enumerate((("loop_a", self.wiring[0]), ("loop_b", self.wiring[1])), start=1):
            if kind == "pid_sp":
                if self.execution_fidelity == "role_label_only":
                    mv_tbl[mid] = {
                        "kind": "pid_sp",
                        "command": f"FIC{idx}01.REMOTE_SP",
                        "applied": f"FIC{idx}01.SP",
                        "actual": f"FIC{idx}01.PV",
                        "pid_output": f"FIC{idx}01.OUT_PCT",
                        "mode": f"FIC{idx}01.MODE",
                        "write_allowed": f"FIC{idx}01.APC_OK",
                        "unit": "%",
                        "range": [0.0, 100.0],
                        "limits": {"low": 5.0, "high": 95.0},
                        "max_step": 6.0,
                        "resolution": 0.5,
                    }
                else:
                    mv_tbl[mid] = {
                        "kind": "pid_sp",
                        "command": f"FIC{idx}01.REMOTE_SP",
                        "applied": f"FIC{idx}01.SP",
                        "actual": f"FIC{idx}01.PV",
                        "pid_output": f"FIC{idx}01.OUT_PCT",
                        "mode": f"FIC{idx}01.MODE",
                        "write_allowed": f"FIC{idx}01.APC_OK",
                        "unit": "t/h",
                        "range": [0.0, 60.0],
                        "limits": {"low": 5.0, "high": 55.0},
                        "max_step": 4.0,
                        "resolution": 0.1,
                    }
            else:
                mv_tbl[mid] = {
                    "kind": "direct",
                    "command": f"FV{idx}01.CMD",
                    "applied": f"FV{idx}01.ACTIVE_CMD",
                    "actual": f"FV{idx}01.POS",
                    "mode": f"FV{idx}01.MODE",
                    "write_allowed": f"FV{idx}01.APC_OK",
                    "unit": "%",
                    "range": [0.0, 100.0],
                    "limits": {"low": 5.0, "high": 95.0},
                    "max_step": 6.0,
                    "resolution": 0.5,
                }
        return {
            "version": "aio.control/v1",
            "id": f"shared_supply_{self.wiring[0]}_{self.wiring[1]}_{self.execution_fidelity}",
            "revision": "1",
            "period_s": self.PERIOD_S,
            "max_age_s": 25.0,
            "ttl_s": 5.0,
            "cv": {
                "zone_a": {
                    "pv": "TI101.PV",
                    "unit": "°C",
                    "range": [40.0, 110.0],
                    "target": self.TARGET_A,
                    "tolerance": self.TOL,
                    "limits": {"low": 50.0, "high": 100.0},
                    "priority": 1.0,
                },
                "zone_b": {
                    "pv": "TI201.PV",
                    "unit": "°C",
                    "range": [40.0, 110.0],
                    "target": self.TARGET_B,
                    "tolerance": self.TOL,
                    "limits": {"low": 50.0, "high": 100.0},
                    "priority": 1.0,
                },
            },
            "dv": {
                "ambient_temp": {
                    "pv": "TI001.PV",
                    "unit": "°C",
                    "range": [0.0, 50.0],
                    "max_age_s": 40.0,
                }
            },
            "mv": mv_tbl,
            "links": [
                {"from": "loop_a", "to": "zone_a", "direction": "positive"},
                {"from": "loop_b", "to": "zone_b", "direction": "positive"},
            ],
        }

    def actual_readback(self, mid: str) -> float:
        idx = 0 if mid == "loop_a" else 1
        kind = self.wiring[idx]
        if kind == "pid_sp" and self.execution_fidelity != "role_label_only":
            return self.f_a if mid == "loop_a" else self.f_b
        return self.v_a if mid == "loop_a" else self.v_b

    def step(
        self,
        tick: int,
        sent_cmds: Mapping[str, Optional[float]],
    ) -> dict[str, Any]:
        """Advance physical plant one supervisory period (`PERIOD_S`) with exact shared-header mass balance."""
        sched = _dual_loop_disturbance_schedule(tick)
        auth_map = {"loop_a": sched["auth_a"], "loop_b": sched["auth_b"]}
        for idx, mid in enumerate(("loop_a", "loop_b")):
            if auth_map[mid] and sent_cmds.get(mid) is not None:
                lo_u, hi_u = (5.0, 55.0) if (self.wiring[idx] == "pid_sp" and self.execution_fidelity != "role_label_only") else (5.0, 95.0)
                self.applied[mid] = max(lo_u, min(hi_u, float(sent_cmds[mid])))  # type: ignore[arg-type]

        dt_sub = self.PERIOD_S / self.SUB_STEPS
        supply_cap = float(sched["supply_cap"])
        for _ in range(self.SUB_STEPS):
            # 1. Compute valve commands according to wiring & execution fidelity.
            v_cmds: list[float] = []
            for idx, (mid, v_cur, f_cur, kv) in enumerate(
                (("loop_a", self.v_a, self.f_a, self.KV_A), ("loop_b", self.v_b, self.f_b, self.KV_B))
            ):
                kind = self.wiring[idx]
                if kind == "pid_sp" and self.execution_fidelity == "real_inner_loop":
                    err = self.applied[mid] - f_cur
                    u_unsat = self.PI_KP * err + self.pi_int[mid]
                    u_sat = max(0.0, min(100.0, u_unsat))
                    # Back-calculation anti-windup keeps integral bounded during supply curtailment!
                    self.pi_int[mid] = max(
                        0.0,
                        min(100.0, self.pi_int[mid] + (self.PI_KI * err + self.PI_KAW * (u_sat - u_unsat)) * dt_sub),
                    )
                    if u_sat >= 99.9 or u_sat <= 0.1:
                        self.pi_sat_substeps += 1
                    self.pid_out[mid] = u_sat
                    v_cmds.append(u_sat)
                elif kind == "pid_sp" and self.execution_fidelity == "approx_first_order":
                    # First-order surrogate without real PI anti-windup valve action:
                    f_target = f_cur + (self.applied[mid] - f_cur) * (dt_sub / self.TAU_APPROX_INNER)
                    u_eq = max(0.0, min(100.0, f_target / kv))
                    self.pid_out[mid] = u_eq
                    v_cmds.append(u_eq)
                else:
                    # Direct valve actuator (or `role_label_only` negative control)
                    u_dir = max(0.0, min(100.0, self.applied[mid]))
                    if kind == "pid_sp":
                        self.pid_out[mid] = u_dir
                    v_cmds.append(u_dir)

            # 2. First-order physical valve positioners.
            self.v_a = max(0.0, min(100.0, self.v_a + (v_cmds[0] - self.v_a) * (dt_sub / self.TAU_VALVE)))
            self.v_b = max(0.0, min(100.0, self.v_b + (v_cmds[1] - self.v_b) * (dt_sub / self.TAU_VALVE)))

            # 3. Exact shared supply-header conservation law!
            f_dem_a = self.KV_A * self.v_a
            f_dem_b = self.KV_B * self.v_b
            f_dem_tot = f_dem_a + f_dem_b
            if f_dem_tot > supply_cap:
                scale = supply_cap / f_dem_tot
                self.f_a = f_dem_a * scale
                self.f_b = f_dem_b * scale
                self.cap_bound_substeps += 1
            else:
                self.f_a = f_dem_a
                self.f_b = f_dem_b
            expected_header = min(f_dem_tot, supply_cap)
            self.max_balance_err = max(self.max_balance_err, abs((self.f_a + self.f_b) - expected_header))

            # 4. Coupled 2-zone thermal dynamics.
            t_amb = float(sched["t_amb"])
            dt_a = -(self.t_a - t_amb) / self.TAU_A + self.G_A * self.f_a + self.C_AB * (self.t_b - self.t_a) + float(sched["d_a"])
            dt_b = -(self.t_b - t_amb) / self.TAU_B + self.G_B * self.f_b + self.C_AB * (self.t_a - self.t_b) + float(sched["d_b"])
            self.t_a += dt_a * dt_sub
            self.t_b += dt_b * dt_sub

        err_a = abs(self.t_a - self.TARGET_A) / self.TOL
        err_b = abs(self.t_b - self.TARGET_B) / self.TOL
        return dict(
            t_a=self.t_a,
            t_b=self.t_b,
            f_a=self.f_a,
            f_b=self.f_b,
            v_a=self.v_a,
            v_b=self.v_b,
            header_flow=self.f_a + self.f_b,
            supply_cap=supply_cap,
            loss=0.5 * (err_a * err_a + err_b * err_b),
        )


def run_dual_loop_wiring_replay(
    wiring: tuple[str, str],
    policy: Any,
    *,
    n_ticks: int = 40,
    execution_fidelity: str = "real_inner_loop",
    policy_output_kind: Optional[str] = None,
    obs_contract: Optional[ObsContract] = None,
) -> dict[str, Any]:
    """Execute one full causal 4-wiring replay through `ControlV1Session` with complete per-loop telemetry."""
    plant = DualLoopSharedSupplyPlant(wiring, execution_fidelity=execution_fidelity)
    pt = plant.point_table()
    sess = ControlV1Session(
        pt,
        policy=policy,
        decision_mode="advisory",
        policy_output_kind=policy_output_kind,
        obs_contract=obs_contract,
    )
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    logs: list[dict[str, Any]] = []
    losses: list[float] = []
    action_traces: list[tuple[float, float]] = []
    mv_role_codes_seen: set[float] = set()
    last_sent: dict[str, Optional[float]] = {"loop_a": None, "loop_b": None}

    for k in range(n_ticks):
        tk = t0 + timedelta(seconds=k * plant.PERIOD_S)
        ts = format_iso8601(tk)
        sched = _dual_loop_disturbance_schedule(k)
        auth_map = {"loop_a": bool(sched["auth_a"]), "loop_b": bool(sched["auth_b"])}
        evs: list[dict[str, Any]] = [
            {"signal": "zone_a.pv", "value": plant.t_a, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "zone_b.pv", "value": plant.t_b, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "ambient_temp.pv", "value": sched["t_amb"], "sampled_at": ts, "available_at": ts, "quality": "good"},
        ]
        for mid in ("loop_a", "loop_b"):
            evs.extend(
                [
                    {"signal": f"{mid}.applied", "value": plant.applied[mid], "sampled_at": ts, "available_at": ts, "quality": "good"},
                    {"signal": f"{mid}.actual", "value": plant.actual_readback(mid), "sampled_at": ts, "available_at": ts, "quality": "good"},
                    {"signal": f"{mid}.write_allowed", "value": auth_map[mid], "sampled_at": ts, "available_at": ts, "quality": "good"},
                    {"signal": f"{mid}.mode", "value": "auto" if auth_map[mid] else "manual", "sampled_at": ts, "available_at": ts, "quality": "good"},
                ]
            )
            if plant.pid_out[mid] is not None:
                evs.append({"signal": f"{mid}.pid_output", "value": float(plant.pid_out[mid]), "sampled_at": ts, "available_at": ts, "quality": "good"})
            if k > 0 and last_sent[mid] is not None:
                evs.append({"signal": f"{mid}.sent", "value": float(last_sent[mid]), "sampled_at": ts, "available_at": ts, "quality": "good"})
            if k > 0:
                evs.append({"signal": f"{mid}.ack", "value": "accepted", "sampled_at": ts, "available_at": ts, "quality": "good"})

        sess.ingest(evs)
        dec = sess.suggest(tk)
        # Record encoded MV role code (col 9) for loop_a (row 3) and loop_b (row 4).
        mv_role_codes_seen.add(float(sess._history_rows[-1][3][9]))
        mv_role_codes_seen.add(float(sess._history_rows[-1][4][9]))

        sent_this_tick: dict[str, Optional[float]] = {}
        loop_log: dict[str, dict[str, Any]] = {}
        for mid, f_cur, v_cur in (("loop_a", plant.f_a, plant.v_a), ("loop_b", plant.f_b, plant.v_b)):
            mv_d = dec["moves"][mid]
            prop = mv_d["proposed"]
            sent_val = float(prop) if (auth_map[mid] and mv_d["status"] in ("suggest", "hold") and prop is not None) else None
            sent_this_tick[mid] = sent_val
            loop_log[mid] = dict(
                proposed=prop,
                sent=sent_val,
                applied=plant.applied[mid],
                actual=plant.actual_readback(mid),
                inner_pv=f_cur,
                valve_pos=v_cur,
                pid_output=plant.pid_out[mid],
                auth=auth_map[mid],
                status=mv_d["status"],
                reason=mv_d.get("reason"),
                req_source=dec["req_sources"][mid],
                timestamp=ts,
            )

        mv_a = dec["moves"]["loop_a"]["move"]
        mv_b = dec["moves"]["loop_b"]["move"]
        action_traces.append((0.0 if mv_a is None else float(mv_a), 0.0 if mv_b is None else float(mv_b)))

        header_flow_pre = plant.f_a + plant.f_b
        step_info = plant.step(k, sent_this_tick)
        losses.append(float(step_info["loss"]))
        logs.append(
            dict(
                tick=k,
                timestamp=ts,
                zone_a=plant.t_a,
                zone_b=plant.t_b,
                header_flow=header_flow_pre,
                header_flow_post=step_info["header_flow"],
                supply_cap=step_info["supply_cap"],
                loops=loop_log,
            )
        )
        last_sent = sent_this_tick

    return dict(
        wiring=_wiring_label(wiring),
        wiring_tuple=wiring,
        execution_fidelity=execution_fidelity,
        mv_kinds={mid: sess.mv_specs[mid]["kind"] for mid in ("loop_a", "loop_b")},
        mv_commands={mid: sess.mv_specs[mid]["command"] for mid in ("loop_a", "loop_b")},
        mv_units={mid: sess.mv_specs[mid]["unit"] for mid in ("loop_a", "loop_b")},
        mv_role_codes_seen=sorted(mv_role_codes_seen),
        max_header_balance_err=plant.max_balance_err,
        cap_bound_substeps=plant.cap_bound_substeps,
        pi_sat_substeps=plant.pi_sat_substeps,
        J=sum(losses) / max(1, len(losses)),
        final_temps=(plant.t_a, plant.t_b),
        action_traces=action_traces,
        logs=logs,
    )


def test_dual_loop_shared_supply_4_wiring_fixed_action_physics_and_fidelity() -> None:
    """#558 Finding 5(a): Fixed-action 4-wiring replay proves real inner PI anti-windup vs direct actuator & exact header balance."""
    step_idx = {"k": 0}

    def _fixed_policy(_h: Any, _s: Any, _t: Any) -> list[float]:
        k = step_idx["k"]
        step_idx["k"] += 1
        if k < 16:
            return [0.6, 0.35]
        if k < 28:
            return [-0.3, 0.4]
        return [0.0, 0.0]

    reps: dict[str, dict[str, Any]] = {}
    for w in DUAL_LOOP_WIRINGS:
        step_idx["k"] = 0
        rep = run_dual_loop_wiring_replay(
            w,
            _fixed_policy,
            n_ticks=40,
            execution_fidelity="real_inner_loop",
            policy_output_kind="v1_move",
        )
        reps[_wiring_label(w)] = rep
        # Exact supply header conservation across every single sub-step!
        assert rep["max_header_balance_err"] < 1e-9
        assert rep["cap_bound_substeps"] > 0, f"Supply cap never engaged on {w}"
        for entry in rep["logs"]:
            assert entry["header_flow_post"] <= entry["supply_cap"] + 1e-9
            assert entry["loops"]["loop_a"]["inner_pv"] + entry["loops"]["loop_b"]["inner_pv"] == pytest.approx(
                entry["header_flow"], abs=1e-9
            )

    # Inner PI anti-windup MUST engage on pid_sp/pid_sp under supply-header curtailment & open real applied-actual gap!
    pid_rep = reps["pid_sp/pid_sp"]
    assert pid_rep["pi_sat_substeps"] > 0
    max_gap_pid = max(
        abs(e["loops"]["loop_a"]["applied"] - e["loops"]["loop_a"]["actual"])
        for e in pid_rep["logs"][12:22]
    )
    assert max_gap_pid > 1.0, f"Expected real inner-loop flow tracking gap during supply cap, got {max_gap_pid}"

    # All 4 wirings MUST exhibit physically distinct trajectories (CVs, valves, inner flows)!
    labels = [_wiring_label(w) for w in DUAL_LOOP_WIRINGS]
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            r1, r2 = reps[labels[i]], reps[labels[j]]
            cv_diff = max(
                max(abs(a["zone_a"] - b["zone_a"]), abs(a["zone_b"] - b["zone_b"]))
                for a, b in zip(r1["logs"], r2["logs"])
            )
            valve_diff = max(
                max(
                    abs(a["loops"]["loop_a"]["valve_pos"] - b["loops"]["loop_a"]["valve_pos"]),
                    abs(a["loops"]["loop_b"]["valve_pos"] - b["loops"]["loop_b"]["valve_pos"]),
                )
                for a, b in zip(r1["logs"], r2["logs"])
            )
            assert cv_diff > 0.25 or valve_diff > 2.0, (
                f"Expected distinct physics between {labels[i]} and {labels[j]}: cv_diff={cv_diff}, valve_diff={valve_diff}"
            )

    # Explicit fidelity tags (`real_inner_loop` vs `approx_first_order` vs `role_label_only`) MUST be distinct!
    fid_reps: dict[str, dict[str, Any]] = {}
    for fid in EXECUTION_FIDELITIES:
        step_idx["k"] = 0
        fid_reps[fid] = run_dual_loop_wiring_replay(
            ("pid_sp", "pid_sp"),
            _fixed_policy,
            n_ticks=40,
            execution_fidelity=fid,
            policy_output_kind="v1_move",
        )
        assert fid_reps[fid]["execution_fidelity"] == fid
        assert fid_reps[fid]["max_header_balance_err"] < 1e-9

    diff_real_vs_approx = max(
        abs(a["loops"]["loop_a"]["valve_pos"] - b["loops"]["loop_a"]["valve_pos"])
        for a, b in zip(fid_reps["real_inner_loop"]["logs"], fid_reps["approx_first_order"]["logs"])
    )
    diff_real_vs_role = max(
        abs(a["zone_a"] - b["zone_a"])
        for a, b in zip(fid_reps["real_inner_loop"]["logs"], fid_reps["role_label_only"]["logs"])
    )
    assert diff_real_vs_approx > 1.0, f"real_inner_loop vs approx_first_order valve diff too small: {diff_real_vs_approx}"
    assert diff_real_vs_role > 0.25, f"real_inner_loop vs role_label_only CV diff too small: {diff_real_vs_role}"


def evaluate_dual_loop_4_wiring_swap_report(
    candidates: Mapping[str, Any],
    *,
    primary_name: str,
    contract: ObsContract,
    n_ticks: int = 40,
    execution_fidelity: str = "real_inner_loop",
) -> dict[str, Any]:
    """Evaluate a candidate policy bank across all 4 wirings and report rankings, Kendall tau, and wiring-swap mis-selection loss."""
    w_labels = [_wiring_label(w) for w in DUAL_LOOP_WIRINGS]
    c_names = list(candidates.keys())
    primary_reps: dict[str, dict[str, Any]] = {}
    loss_table: dict[str, dict[str, float]] = {}
    rankings: dict[str, list[str]] = {}

    for w in DUAL_LOOP_WIRINGS:
        wlbl = _wiring_label(w)
        loss_table[wlbl] = {}
        for cname, pol in candidates.items():
            c_use = contract if isinstance(pol, DirectPolicy) else None
            rep = run_dual_loop_wiring_replay(
                w,
                pol,
                n_ticks=n_ticks,
                execution_fidelity=execution_fidelity,
                obs_contract=c_use,
            )
            if cname == primary_name:
                primary_reps[wlbl] = rep
            loss_table[wlbl][cname] = round(float(rep["J"]), 6)
        rankings[wlbl] = sorted(c_names, key=lambda c: (loss_table[wlbl][c], c))

    top1_swap_regret: dict[str, dict[str, float]] = {}
    pairwise_mis_selection_loss: dict[str, dict[str, float]] = {}
    kendall_tau: dict[str, dict[str, float]] = {}
    action_concordance: dict[str, dict[str, float]] = {}

    n_pairs = max(1, len(c_names) * (len(c_names) - 1) // 2)
    for w_src in w_labels:
        best_src = rankings[w_src][0]
        rank_src = {c: idx for idx, c in enumerate(rankings[w_src])}
        tr_src = primary_reps[w_src]["action_traces"]
        top1_swap_regret[w_src] = {}
        pairwise_mis_selection_loss[w_src] = {}
        kendall_tau[w_src] = {}
        action_concordance[w_src] = {}
        for w_tgt in w_labels:
            best_tgt = rankings[w_tgt][0]
            rank_tgt = {c: idx for idx, c in enumerate(rankings[w_tgt])}
            top1_swap_regret[w_src][w_tgt] = round(
                max(0.0, loss_table[w_tgt][best_src] - loss_table[w_tgt][best_tgt]), 6
            )
            concordant = 0
            discordant = 0
            pair_regret_sum = 0.0
            for i in range(len(c_names)):
                for j in range(i + 1, len(c_names)):
                    ci, cj = c_names[i], c_names[j]
                    pick_src = ci if rank_src[ci] < rank_src[cj] else cj
                    pick_tgt = ci if rank_tgt[ci] < rank_tgt[cj] else cj
                    if pick_src == pick_tgt:
                        concordant += 1
                    else:
                        discordant += 1
                        pair_regret_sum += max(0.0, loss_table[w_tgt][pick_src] - loss_table[w_tgt][pick_tgt])
            kendall_tau[w_src][w_tgt] = round((concordant - discordant) / n_pairs, 6)
            pairwise_mis_selection_loss[w_src][w_tgt] = round(pair_regret_sum / n_pairs, 6)

            tr_tgt = primary_reps[w_tgt]["action_traces"]
            same_dir = sum(
                1
                for (a1, b1), (a2, b2) in zip(tr_src, tr_tgt)
                for x1, x2 in ((a1, a2), (b1, b2))
                if (x1 == 0.0 and x2 == 0.0) or (x1 * x2 > 0.0)
            )
            action_concordance[w_src][w_tgt] = round(same_dir / max(1, 2 * len(tr_src)), 6)

    return dict(
        execution_fidelity=execution_fidelity,
        primary_reps=primary_reps,
        loss_table=loss_table,
        rankings=rankings,
        kendall_tau=kendall_tau,
        top1_swap_regret=top1_swap_regret,
        pairwise_mis_selection_loss=pairwise_mis_selection_loss,
        action_concordance=action_concordance,
    )


def test_dual_loop_shared_supply_4_wiring_direct_policy_replay_and_swap_ranking() -> None:
    """#558 Finding 5(b): Same DirectPolicy (`obs_contract/v1`) runs all 4 wirings with unified MV code, distinct metadata, auth revocation/restoration, and swap mis-selection report."""
    # Candidate policy bank: 3 deterministic DirectPolicy actors + hold baseline (all obs_contract/v1 unified_active_1.0).
    candidates: dict[str, Any] = {
        "policy_a": _make_active_policy(size="tiny", window=16, archive=1, refresh=4, deadband=0.02, seed=55811, head_std=0.18),
        "policy_b": _make_active_policy(size="tiny", window=16, archive=1, refresh=4, deadband=0.02, seed=55822, head_std=0.22),
        "policy_c": _make_active_policy(size="tiny", window=16, archive=1, refresh=4, deadband=0.02, seed=55833, head_std=0.15),
        "hold": None,
    }

    primary_net = candidates["policy_a"]
    contract = parse_obs_contract(
        build_obs_contract(primary_net.cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=True),
        primary_net.cfg,
    )
    assert contract.mv_mode_encoding == "unified_active_1.0"
    assert contract.prev_req_semantics == "sent_clipped_norm_delta"

    swap_report = evaluate_dual_loop_4_wiring_swap_report(
        candidates,
        primary_name="policy_a",
        contract=contract,
        n_ticks=40,
        execution_fidelity="real_inner_loop",
    )
    primary_reps = swap_report["primary_reps"]

    # 1. Verify unified encoding, distinct metadata, full telemetry, exact header balance, auth revocation & restoration across all 4 wirings.
    for w in DUAL_LOOP_WIRINGS:
        wlbl = _wiring_label(w)
        rep = primary_reps[wlbl]
        assert rep["execution_fidelity"] == "real_inner_loop"
        # Shared MV encoding (`unified_active_1.0`): col 9 MUST be 1.0 for BOTH pid_sp and direct!
        assert rep["mv_role_codes_seen"] == [1.0]
        # Engineering metadata MUST keep pid_sp vs direct strictly distinct!
        assert rep["mv_kinds"] == {"loop_a": w[0], "loop_b": w[1]}
        for idx, mid in enumerate(("loop_a", "loop_b"), start=1):
            if w[idx - 1] == "pid_sp":
                assert rep["mv_commands"][mid] == f"FIC{idx}01.REMOTE_SP"
                assert rep["mv_units"][mid] == "t/h"
            else:
                assert rep["mv_commands"][mid] == f"FV{idx}01.CMD"
                assert rep["mv_units"][mid] == "%"
        assert rep["max_header_balance_err"] < 1e-9

        # Verify complete required telemetry fields & authority revocation (ticks 20..25) + restoration (ticks 26..39)!
        revoked_applied_b = rep["logs"][20]["loops"]["loop_b"]["applied"]
        for entry in rep["logs"]:
            k = entry["tick"]
            for mid in ("loop_a", "loop_b"):
                lp = entry["loops"][mid]
                for req_field in ("proposed", "sent", "applied", "actual", "inner_pv", "valve_pos", "auth", "timestamp"):
                    assert req_field in lp
                assert lp["applied"] is not None and lp["actual"] is not None
                assert lp["inner_pv"] >= 0.0 and 0.0 <= lp["valve_pos"] <= 100.0
                if mid == "loop_b" and 20 <= k < 26:
                    assert lp["auth"] is False
                    assert lp["status"] == "unavailable"
                    assert lp["reason"] == "write_not_allowed"
                    assert lp["proposed"] is None and lp["sent"] is None
                    assert lp["applied"] == pytest.approx(revoked_applied_b, abs=1e-9)
                else:
                    assert lp["auth"] is True
                    assert lp["status"] in ("suggest", "hold")
                    assert lp["proposed"] is not None and lp["sent"] is not None

    # 2. Verify action ranking, Kendall tau, action concordance, and wiring-swap mis-selection loss matrix!
    w_labels = [_wiring_label(w) for w in DUAL_LOOP_WIRINGS]
    for wlbl in w_labels:
        assert swap_report["top1_swap_regret"][wlbl][wlbl] == 0.0
        assert swap_report["pairwise_mis_selection_loss"][wlbl][wlbl] == 0.0
        assert swap_report["kendall_tau"][wlbl][wlbl] == pytest.approx(1.0)
        assert swap_report["action_concordance"][wlbl][wlbl] == pytest.approx(1.0)
        for w_other in w_labels:
            assert swap_report["top1_swap_regret"][wlbl][w_other] >= 0.0
            assert swap_report["pairwise_mis_selection_loss"][wlbl][w_other] >= 0.0
            assert -1.0 <= swap_report["kendall_tau"][wlbl][w_other] <= 1.0
            assert 0.0 <= swap_report["action_concordance"][wlbl][w_other] <= 1.0
    # Confirm non-trivial wiring-dependent ranking shift & nonzero pairwise mis-selection loss across wiring swaps!
    max_pair_mis = max(
        swap_report["pairwise_mis_selection_loss"][ws][wt] for ws in w_labels for wt in w_labels
    )
    assert max_pair_mis > 0.0, f"Expected non-zero wiring-swap pairwise mis-selection loss, got {swap_report['pairwise_mis_selection_loss']}"


# ---------------------------------------------------------------------------
# 6. Issue #554 (2026-12-21T14:49:49Z): Per-Port `actual_source` Provenance,
#    `excstr` (`seed=28739`) Counterexample & Mixed 3-Port Acceptance Parity
# ---------------------------------------------------------------------------
def test_issue_554_excstr_seed_28739_sp_readback_vs_inner_loop_pv_provenance() -> None:
    """Exact #554 (14:49:49Z) `excstr` (`seed=28739`) reproducer:
    With `attach_supply_cap(..., visible=True)`, `mv_achieved` (~355.25 K, gap +10.90 K) is a
    post-cap setpoint-channel readback, whereas real inner-loop PV `T` (~369.97 K, gap -3.82 K)
    has the OPPOSITE sign. `ControlV1Session` MUST keep them strictly separated by `actual_source`
    and NEVER masquerade capped SP readback as inner-loop PV!
    """
    b = build_mech(
        1,
        seed=28739,
        plants=["excstr"],
        dims="compact",
        device=torch.device("cpu"),
        dtype=torch.float32,
        permute_slots=False,
        include_contrib=False,
    )
    spec_p = b.public_spec(units="physical", unpaired=False)
    tsp_idx = spec_p.mv_names.index("Tsp")
    q_idx = spec_p.mv_names.index("q")
    t_idx = spec_p.row_names.index("T")
    tc_idx = spec_p.row_names.index("Tc")

    # Attach visible supply cap on `Tsp` active at tick k=4 (`k_first=65 -> start_offset=-61`, `cap_hi_ratio=0.85`).
    b_cap = attach_supply_cap(
        b,
        visible=True,
        mv_selector=tsp_idx,
        start_offset=-61,
        dur=10,
        cap_hi_ratio=0.85,
    )
    st = hflash_reset(b_cap)
    zero_a = torch.zeros((1, b_cap.nmv), dtype=torch.float32)
    for k in range(5):  # ticks 0..4
        st, _ = hflash_step(b_cap, st, zero_a, k)
    obs4 = hflash_observe(b_cap, st, 5, units="physical", unpaired=False)

    tsp_val = float(obs4["mv_pos"][0, tsp_idx].item())
    mv_ach_val = float(obs4["mv_achieved"][0, tsp_idx].item())
    t_pv_val = float(obs4["cv_value"][0, t_idx].item())
    tc_val = float(obs4["cv_value"][0, tc_idx].item())
    q_val = float(obs4["mv_pos"][0, q_idx].item())

    # Exact #554 (14:49:49Z) counterexample numbers verified against live Hflash ODE state!
    assert tsp_val == pytest.approx(366.15, abs=0.05)
    assert mv_ach_val == pytest.approx(355.25, abs=0.05)
    assert (tsp_val - mv_ach_val) == pytest.approx(10.90, abs=0.05)
    assert t_pv_val == pytest.approx(369.97, abs=0.05)
    assert (tsp_val - t_pv_val) == pytest.approx(-3.82, abs=0.05)
    assert (tsp_val - mv_ach_val) * (tsp_val - t_pv_val) < 0.0  # Opposite signs!

    ts = "2026-12-21T14:49:49Z"
    base_pt, _, _, _ = _hflash_phys_to_v1_point_table("excstr", spec_p, obs4)

    # Case A: `Tsp` only has setpoint-channel readback (NO inner-loop PV bound).
    pt_sp_only = json.loads(json.dumps(base_pt))
    pt_sp_only["mv"]["Tsp"]["actual_source"] = "setpoint_channel_readback"
    pt_sp_only["mv"]["Tsp"]["sp_readback"] = "TIC101.SP_RB"
    pt_sp_only["mv"]["q"]["actual_source"] = "none_unobserved"

    sess_sp = ControlV1Session(pt_sp_only, policy=lambda h, s, t: [0.0, 0.0], decision_mode="shadow")
    caps_sp = sess_sp.capabilities()
    assert tuple(caps_sp["actual_sources_supported"]) == ACTUAL_SOURCES
    assert caps_sp["port_capabilities"]["Tsp"]["kind"] == "pid_sp"
    assert caps_sp["port_capabilities"]["Tsp"]["actual_source"] == "setpoint_channel_readback"
    assert caps_sp["port_capabilities"]["Tsp"]["has_inner_pv"] is False
    assert caps_sp["port_capabilities"]["Tsp"]["has_pid_output"] is False
    assert caps_sp["port_capabilities"]["Tsp"]["has_valve_readback"] is False
    assert caps_sp["port_capabilities"]["Tsp"]["has_sp_readback"] is True
    assert caps_sp["port_capabilities"]["q"]["actual_source"] == "none_unobserved"
    assert caps_sp["port_capabilities"]["q"]["has_valve_readback"] is False

    evs_base = _obs_phys_to_v1_events(obs4, spec_p, datetime(2026, 12, 21, 14, 49, 49, tzinfo=timezone.utc))
    # Replace generic `Tsp.actual` / `q.actual` with explicit `Tsp.sp_readback` from `mv_achieved`.
    evs_sp_only = [e for e in evs_base if e["signal"] not in ("Tsp.actual", "q.actual")]
    evs_sp_only.append(
        {"signal": "Tsp.sp_readback", "value": mv_ach_val, "sampled_at": ts, "available_at": ts, "quality": "good"}
    )
    sess_sp.ingest(evs_sp_only)
    dec_sp = sess_sp.suggest(ts)
    fb_sp = dec_sp["port_feedback"]["Tsp"]
    assert fb_sp["actual_source"] == "setpoint_channel_readback"
    assert fb_sp["sp_readback"] == pytest.approx(mv_ach_val, abs=1e-4)
    assert fb_sp["sp_readback_status"] == "ok"
    assert fb_sp["sp_readback_gap"] == pytest.approx(tsp_val - mv_ach_val, abs=1e-4)
    assert fb_sp["actual"] == pytest.approx(mv_ach_val, abs=1e-4)
    assert fb_sp["actual_gap"] == pytest.approx(10.90, abs=0.05)
    # CRITICAL: NEVER masquerade capped SP readback as inner-loop PV!
    assert fb_sp["inner_pv"] is None
    assert fb_sp["inner_pv_status"] == "unknown"
    assert fb_sp["inner_pv_gap"] is None
    assert fb_sp["quality"] == "good"
    assert fb_sp["sampled_at"] == ts
    # Direct bypass `q` declared `none_unobserved` stays unobserved!
    fb_q = dec_sp["port_feedback"]["q"]
    assert fb_q["actual_source"] == "none_unobserved"
    assert fb_q["actual"] is None and fb_q["observed"] is False
    assert fb_q["inner_pv"] is None and fb_q["inner_pv_status"] == "not_applicable"

    # Case B: `Tsp` HAS real inner-loop PV (`T.pv`) AND `pid_output` (`Tc.pv`) AND `sp_readback` simultaneously!
    pt_inner = json.loads(json.dumps(base_pt))
    pt_inner["mv"]["Tsp"]["actual_source"] = "inner_loop_pv"
    pt_inner["mv"]["Tsp"]["inner_pv_signal"] = "T.pv"
    pt_inner["mv"]["Tsp"]["pid_output_signal"] = "Tc.pv"
    pt_inner["mv"]["Tsp"]["sp_readback"] = "TIC101.SP_RB"
    pt_inner["mv"]["q"]["actual_source"] = "none_unobserved"

    sess_in = ControlV1Session(pt_inner, policy=lambda h, s, t: [0.0, 0.0], decision_mode="shadow")
    caps_in = sess_in.capabilities()
    assert caps_in["port_capabilities"]["Tsp"]["actual_source"] == "inner_loop_pv"
    assert caps_in["port_capabilities"]["Tsp"]["has_inner_pv"] is True
    assert caps_in["port_capabilities"]["Tsp"]["has_pid_output"] is True
    assert caps_in["port_capabilities"]["Tsp"]["has_valve_readback"] is False
    assert caps_in["port_capabilities"]["Tsp"]["has_sp_readback"] is True

    sess_in.ingest(evs_sp_only)
    dec_in = sess_in.suggest(ts)
    fb_in = dec_in["port_feedback"]["Tsp"]
    assert fb_in["actual_source"] == "inner_loop_pv"
    assert fb_in["inner_pv"] == pytest.approx(t_pv_val, abs=1e-4)
    assert fb_in["inner_pv_status"] == "ok"
    assert fb_in["inner_pv_gap"] == pytest.approx(-3.82, abs=0.05)
    assert fb_in["actual"] == pytest.approx(t_pv_val, abs=1e-4)
    assert fb_in["actual_gap"] == pytest.approx(-3.82, abs=0.05)
    # Post-cap SP readback & inner PI output remain independently preserved with exact provenance!
    assert fb_in["sp_readback"] == pytest.approx(mv_ach_val, abs=1e-4)
    assert fb_in["sp_readback_status"] == "ok"
    assert fb_in["sp_readback_gap"] == pytest.approx(10.90, abs=0.05)
    assert fb_in["pid_output"] == pytest.approx(tc_val, abs=1e-4)
    assert fb_in["pid_output_status"] == "ok"
    assert fb_in["inner_pv_sampled_at"] == ts and fb_in["sp_readback_sampled_at"] == ts and fb_in["pid_output_sampled_at"] == ts

    # Neural MV row gap (col 4) reflects opposite signs between inner-loop PV vs capped SP readback,
    # while sharing exact `obs_contract/v1` MV role code 1.0 (col 9)!
    nc_all = len(sess_in._cv_ids) + len(sess_in._dv_ids)
    tsp_row_idx = nc_all + list(sess_in._mv_ids).index("Tsp")
    q_row_idx = nc_all + list(sess_in._mv_ids).index("q")
    gap_sp_enc = sess_sp._history_rows[-1][tsp_row_idx][4]
    gap_in_enc = sess_in._history_rows[-1][tsp_row_idx][4]
    assert gap_sp_enc > 0.0 and gap_in_enc < 0.0
    assert sess_sp._history_rows[-1][tsp_row_idx][9] == pytest.approx(1.0)
    assert sess_in._history_rows[-1][tsp_row_idx][9] == pytest.approx(1.0)
    assert sess_in._history_rows[-1][q_row_idx][5] == 0.0  # q unobserved -> seen_f = 0.0
    assert sess_in._history_rows[-1][q_row_idx][4] == 0.0  # q unobserved -> gap = 0.0

    # Validation & non-conflation safety guards:
    # 1. Invalid actual_source rejected loudly.
    bad_src_pt = json.loads(json.dumps(base_pt))
    bad_src_pt["mv"]["Tsp"]["actual_source"] = "invalid_source"
    with pytest.raises(ValueError, match="actual_source"):
        ControlV1Session(bad_src_pt)
    # 2. Direct port cannot declare inner_loop_pv.
    bad_dir_pt = json.loads(json.dumps(base_pt))
    bad_dir_pt["mv"]["q"]["actual_source"] = "inner_loop_pv"
    with pytest.raises(ValueError, match="kind='direct'"):
        ControlV1Session(bad_dir_pt)
    # 3. Even when `Tsp` has no explicit `actual_source`, sending ONLY `Tsp.sp_readback` reports
    #    `actual_source="setpoint_channel_readback"` and `inner_pv=None / inner_pv_status="unknown"`.
    pt_implicit = json.loads(json.dumps(base_pt))
    sess_imp = ControlV1Session(pt_implicit, policy=lambda h, s, t: [0.0, 0.0], decision_mode="shadow")
    sess_imp.ingest(evs_sp_only)
    dec_imp = sess_imp.suggest(ts)
    assert dec_imp["port_feedback"]["Tsp"]["actual_source"] == "setpoint_channel_readback"
    assert dec_imp["port_feedback"]["Tsp"]["inner_pv"] is None
    assert dec_imp["port_feedback"]["Tsp"]["inner_pv_status"] == "unknown"


def test_issue_554_mixed_3port_sp_lagging_inner_pv_and_unobserved_bypass_parity() -> None:
    """Exact #554 mixed 3-port acceptance test verified simultaneously across Hflash Obs,
    `AIOM4PublicController` (physical & normalized), and `ControlV1Session`:
      - Port 0 (`Tsp`): `pid_sp` with SP applied, real inner-loop PV lagging (`T`), and independent `pid_output` (`Tc`)
      - Port 1 (`F_sp`): `pid_sp` with SP applied and post-cap `sp_readback` ONLY (`inner_pv=None`, `inner_pv_status='unknown'`)
      - Port 2 (`q`): bypass `direct` valve with NO readback (`actual_source='none_unobserved'`, `mv_ach_known=0`)
    """
    net = _make_active_policy(size="tiny", window=16, archive=0, refresh=4, deadband=0.02, seed=55488, head_std=0.22)
    contract = parse_obs_contract(
        build_obs_contract(net.cfg, mv_mode_encoding="unified_active_1.0", use_archive_after_warmup=False),
        net.cfg,
    )

    # 3 CVs (`CA`, `T`, `Tc`) + 3 MVs (`Tsp`, `F_sp`, `q`) matching exact #554 mixed 3-port topology.
    pt = {
        "version": "aio.control/v1",
        "id": "mixed_3port_acceptance",
        "revision": "1",
        "period_s": 5.0,
        "max_age_s": 25.0,
        "ttl_s": 5.0,
        "cv": {
            "CA": {"pv": "AI101.PV", "unit": "mol/L", "range": [0.0, 1.0], "limits": {"low": 0.0, "high": 1.0}, "target": 0.50, "tolerance": 0.02, "priority": 1.0},
            "T": {"pv": "TI101.PV", "unit": "K", "range": [320.0, 380.0], "limits": {"low": 320.0, "high": 380.0}, "target": 365.0, "tolerance": 1.0, "priority": 1.0},
            "Tc": {"pv": "TI102.PV", "unit": "K", "range": [260.0, 340.0], "limits": {"low": 260.0, "high": 340.0}, "target": 300.0, "tolerance": 2.0, "priority": 0.5},
        },
        "mv": {
            "Tsp": {
                "kind": "pid_sp",
                "command": "TIC101.REMOTE_SP",
                "applied": "TIC101.SP",
                "actual_source": "inner_loop_pv",
                "inner_pv_signal": "T.pv",
                "pid_output_signal": "Tc.pv",
                "sp_readback": "TIC101.SP_RB",
                "mode": "TIC101.MODE",
                "write_allowed": "TIC101.APC_OK",
                "unit": "K",
                "range": [330.0, 375.0],
                "limits": {"low": 330.0, "high": 375.0},
                "max_step": 1.0,
                "resolution": None,
            },
            "F_sp": {
                "kind": "pid_sp",
                "command": "FIC201.REMOTE_SP",
                "applied": "FIC201.SP",
                "actual_source": "setpoint_channel_readback",
                "sp_readback": "FIC201.SP_RB",
                "mode": "FIC201.MODE",
                "write_allowed": "FIC201.APC_OK",
                "unit": "m3/h",
                "range": [5.0, 35.0],
                "limits": {"low": 5.0, "high": 35.0},
                "max_step": 1.5,
                "resolution": None,
            },
            "q": {
                "kind": "direct",
                "command": "FV301.CMD",
                "applied": "FV301.ACTIVE_CMD",
                "actual_source": "none_unobserved",
                "mode": "FV301.MODE",
                "write_allowed": "FV301.APC_OK",
                "unit": "L/min",
                "range": [60.0, 140.0],
                "limits": {"low": 60.0, "high": 140.0},
                "max_step": 4.0,
                "resolution": None,
            },
        },
        "links": [
            {"from": "Tsp", "to": "T", "direction": "positive"},
            {"from": "F_sp", "to": "CA", "direction": "positive"},
            {"from": "q", "to": "CA", "direction": "negative"},
        ],
    }

    sess = ControlV1Session(pt, policy=net, decision_mode="advisory", obs_contract=contract, use_archive=False)
    caps = sess.capabilities()
    pc = caps["port_capabilities"]
    assert pc["Tsp"]["kind"] == "pid_sp" and pc["Tsp"]["actual_source"] == "inner_loop_pv"
    assert pc["Tsp"]["has_inner_pv"] is True and pc["Tsp"]["has_pid_output"] is True and pc["Tsp"]["has_valve_readback"] is False
    assert pc["F_sp"]["kind"] == "pid_sp" and pc["F_sp"]["actual_source"] == "setpoint_channel_readback"
    assert pc["F_sp"]["has_inner_pv"] is False and pc["F_sp"]["has_pid_output"] is False and pc["F_sp"]["has_sp_readback"] is True
    assert pc["q"]["kind"] == "direct" and pc["q"]["actual_source"] == "none_unobserved"
    assert pc["q"]["has_inner_pv"] is False and pc["q"]["has_pid_output"] is False and pc["q"]["has_valve_readback"] is False

    # Construct matching Hflash physical & normalized `Obs` at tick 0 with simultaneous:
    #   - Tsp applied=366.15 K, inner PV T=369.97 K (lagging, gap=-3.82 K), pid_output Tc=276.27 K, sp_readback=355.25 K
    #   - F_sp applied=22.0, post-cap sp_readback=18.5 (gap=+3.5), inner_pv unknown
    #   - q applied=100.0, bypass direct valve with NO readback (`mv_ach_known=0.0`)
    cv_vals = torch.tensor([[0.48, 369.97, 276.27]], dtype=torch.float32)
    cv_tgts = torch.tensor([[0.50, 365.0, 300.0]], dtype=torch.float32)
    cv_los = torch.tensor([[0.0, 320.0, 260.0]], dtype=torch.float32)
    cv_his = torch.tensor([[1.0, 380.0, 340.0]], dtype=torch.float32)
    cv_tols = torch.tensor([[0.02, 1.0, 2.0]], dtype=torch.float32)
    cv_prio = torch.tensor([[1.0, 1.0, 0.5]], dtype=torch.float32)

    mv_pos = torch.tensor([[366.15, 22.0, 100.0]], dtype=torch.float32)
    mv_los = torch.tensor([[330.0, 5.0, 60.0]], dtype=torch.float32)
    mv_his = torch.tensor([[375.0, 35.0, 140.0]], dtype=torch.float32)
    mv_slews = torch.tensor([[1.0, 1.5, 4.0]], dtype=torch.float32)
    # Per-port achieved feedback: Tsp -> real inner PV T (369.97), F_sp -> sp_readback (18.5), q -> unobserved (known=0!)
    mv_ach = torch.tensor([[369.97, 18.5, 100.0]], dtype=torch.float32)
    mv_ach_known = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)

    pairing = torch.tensor([[[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    gain_sign = torch.tensor([[1.0, 1.0, -1.0]], dtype=torch.float32)

    obs_phys: dict[str, torch.Tensor] = {
        "cv_value": cv_vals,
        "cv_prev": cv_vals,
        "cv_target": cv_tgts,
        "cv_prev_target": cv_tgts,
        "cv_lo": cv_los,
        "cv_hi": cv_his,
        "cv_band": cv_tols,
        "cv_tol": cv_tols,
        "cv_mask": torch.ones((1, 3)),
        "cv_is_tracked": torch.ones((1, 3)),
        "cv_is_zone": torch.zeros((1, 3)),
        "cv_is_dv": torch.zeros((1, 3)),
        "cv_known": torch.ones((1, 3)),
        "cv_age": torch.zeros((1, 3)),
        "cv_priority": cv_prio,
        "cv_zone_weight": torch.zeros((1, 3)),
        "mv_pos": mv_pos,
        "mv_prev_pos": mv_pos,
        "mv_lo": mv_los,
        "mv_hi": mv_his,
        "mv_slew": mv_slews,
        "mv_slew_nom": mv_slews,
        "mv_mask": torch.ones((1, 3)),
        "mv_achieved": mv_ach,
        "mv_prev_achieved": mv_ach,
        "mv_ach_known": mv_ach_known,
        "mv_prev_ach_known": torch.zeros((1, 3)),
        "mv_confirmed": torch.ones((1, 3)),
        "mv_lim_conflict": torch.zeros((1, 3)),
        "pairing": pairing,
        "gain_sign": gain_sign,
        "dt": torch.tensor([5.0]),
    }

    mv_mid = 0.5 * (mv_los + mv_his)
    mv_half = 0.5 * (mv_his - mv_los)
    obs_norm = dict(obs_phys)
    obs_norm.update(
        {
            "cv_value": (cv_vals - cv_tgts) / cv_tols,
            "cv_prev": (cv_vals - cv_tgts) / cv_tols,
            "cv_target": torch.zeros((1, 3)),
            "cv_prev_target": torch.zeros((1, 3)),
            "cv_lo": (cv_los - cv_tgts) / cv_tols,
            "cv_hi": (cv_his - cv_tgts) / cv_tols,
            "cv_band": torch.ones((1, 3)),
            "cv_tol": torch.ones((1, 3)),
            "mv_pos": (mv_pos - mv_mid) / mv_half,
            "mv_prev_pos": (mv_pos - mv_mid) / mv_half,
            "mv_lo": -torch.ones((1, 3)),
            "mv_hi": torch.ones((1, 3)),
            "mv_slew": mv_slews / mv_half,
            "mv_slew_nom": mv_slews / mv_half,
            "mv_achieved": (mv_ach - mv_mid) / mv_half,
            "mv_prev_achieved": (mv_ach - mv_mid) / mv_half,
        }
    )

    spec_phys = PublicSpec(ncv=3, nmv=3, units="physical", paired=True, row_names=("CA", "T", "Tc"), mv_names=("Tsp", "F_sp", "q"))
    spec_norm = PublicSpec(ncv=3, nmv=3, units="normalized", paired=True, row_names=("CA", "T", "Tc"), mv_names=("Tsp", "F_sp", "q"))
    ctl_p = AIOM4PublicController(net, obs_contract=contract, use_archive_after_warmup=False)
    ctl_n = AIOM4PublicController(net, obs_contract=contract, use_archive_after_warmup=False)
    ctl_p.reset(spec_phys)
    ctl_n.reset(spec_norm)
    a_p = ctl_p.act(obs_phys)
    a_n = ctl_n.act(obs_norm)

    ts = "2026-12-21T15:00:00Z"
    sess.ingest(
        [
            {"signal": "CA.pv", "value": 0.48, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "T.pv", "value": 369.97, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "Tc.pv", "value": 276.27, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "Tsp.applied", "value": 366.15, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "Tsp.sp_readback", "value": 355.25, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "Tsp.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "Tsp.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "F_sp.applied", "value": 22.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "F_sp.sp_readback", "value": 18.5, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "F_sp.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "F_sp.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "q.applied", "value": 100.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
            # Even if a spurious `q.actual` event were present, explicit `actual_source='none_unobserved'` MUST NOT fabricate readback!
            {"signal": "q.actual", "value": 92.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "q.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "q.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
        ]
    )
    dec = sess.suggest(ts)

    # 1. Verify exact per-port feedback diagnostics across all 3 ports simultaneously!
    fb_t = dec["port_feedback"]["Tsp"]
    fb_f = dec["port_feedback"]["F_sp"]
    fb_q = dec["port_feedback"]["q"]
    assert fb_t["actual_source"] == "inner_loop_pv" and fb_t["inner_pv"] == pytest.approx(369.97)
    assert fb_t["inner_pv_gap"] == pytest.approx(-3.82, abs=1e-4)
    assert fb_t["sp_readback"] == pytest.approx(355.25) and fb_t["sp_readback_gap"] == pytest.approx(10.90, abs=1e-4)
    assert fb_t["pid_output"] == pytest.approx(276.27) and fb_t["pid_output_status"] == "ok"
    assert fb_f["actual_source"] == "setpoint_channel_readback" and fb_f["sp_readback"] == pytest.approx(18.5)
    assert fb_f["inner_pv"] is None and fb_f["inner_pv_status"] == "unknown"
    assert fb_q["actual_source"] == "none_unobserved" and fb_q["actual"] is None and fb_q["observed"] is False

    # 2. Verify <1e-6 tensor & neural action parity across Hflash Obs (phys & norm), AIOM4PublicController, and ControlV1Session!
    assert ctl_p._last_encoded is not None and ctl_n._last_encoded is not None and sess._last_infer_meta is not None
    row_p = ctl_p._last_encoded["row"]
    row_n = ctl_n._last_encoded["row"]
    row_v1 = sess._last_infer_meta["row_tensor"]
    assert row_p is not None and row_n is not None
    assert float((row_p - row_n).abs().max().item()) < 1e-5
    assert float((row_p - row_v1).abs().max().item()) < 1e-5
    assert float((ctl_p._last_encoded["mu"] - ctl_n._last_encoded["mu"]).abs().max().item()) < 1e-5  # type: ignore[operator]
    assert float((ctl_p._last_encoded["mu"] - sess._last_infer_meta["mu_tensor"]).abs().max().item()) < 1e-5  # type: ignore[operator]
    assert float((a_p - a_n).abs().max().item()) < 1e-5

    # 3. Verify exact MV columns: Tsp gap < 0 & seen=1, F_sp gap > 0 & seen=1, q gap == 0 & seen=0, all role_code == 1.0!
    assert row_v1[0, 3, 4].item() < 0.0 and row_v1[0, 3, 5].item() == pytest.approx(1.0)
    assert row_v1[0, 4, 4].item() > 0.0 and row_v1[0, 4, 5].item() == pytest.approx(1.0)
    assert row_v1[0, 5, 4].item() == 0.0 and row_v1[0, 5, 5].item() == 0.0
    assert row_v1[0, 3:, 9].tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_issue_558_item3_unit_compatibility_guard_t_h_vs_kg_h_invariance() -> None:
    """#558 (16:26:16Z Item 3): Physical unit-compatibility guard on `actual_source` subtraction.

    Exact `51 t/h` vs `51,000 kg/h` unit-rescaling invariance test:
      1. `pid_sp` + `actual_source="valve_position"` (`actual=65%`, `actual_unit="%"`, `actual_range=[0, 100]`):
         - MUST NOT subtract `%` from flow (`t/h` or `kg/h`)!
         - `gap_defined=False`, `gap_reason="incompatible_units_or_secondary_actuator"`, `actual_gap=None`.
         - `gap=0.0`, `seen_f=0.0`, `sat=0.0`, `row_mv`, `mu`, and quantized suggested move are BIT-IDENTICAL
           across `51 t/h` and `51,000 kg/h` (and valve saturation at `100%`/`0%` evaluates strictly against
           `actual_range=[0, 100]`, never command `[lo, hi]`)!
      2. `pid_sp` + `actual_source="inner_loop_pv"` (same flow units: `54 t/h` vs `54,000 kg/h`):
         - `gap_defined=True`, `gap=-0.1`, `seen_f=1.0`, `sat=0.0`, and neural action + scaled move are BIT-IDENTICAL!
      3. Explicit unit mismatch (`unit="t/h"` vs `actual_unit="kg/h"`, or `direct` `m3/h` vs `%`) blocked cleanly!
    """
    # 0. Verify schema declares optional `actual_unit` and `actual_range` on MV specs.
    schema_path = Path(__file__).resolve().parents[1] / "docs" / "aio-control-v1.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    mv_props = schema["properties"]["mv"]["additionalProperties"]["properties"]
    assert mv_props["actual_unit"]["type"] == "string"
    assert mv_props["actual_range"]["type"] == "array"
    assert mv_props["actual_range"]["minItems"] == 2 and mv_props["actual_range"]["maxItems"] == 2

    net = _make_active_policy(size="tiny", window=16, archive=0, refresh=4, deadband=0.01, seed=55830, head_std=0.30)
    ts = "2026-12-21T16:30:00Z"

    def _build_scaled_pt(
        scale: float,
        unit: str,
        *,
        actual_source: str,
        actual_unit: Optional[str],
        actual_range: Optional[list[float]],
    ) -> dict[str, Any]:
        pt = _heater_01_point_table()
        st = pt["mv"]["steam"]
        st["unit"] = unit
        st["range"] = [0.0 * scale, 100.0 * scale]
        st["limits"] = {"low": 20.0 * scale, "high": 80.0 * scale}
        st["max_step"] = 2.0 * scale
        st["max_rate"] = 0.2 * scale
        st["resolution"] = 0.1 * scale
        st["actual_source"] = actual_source
        if actual_unit is not None:
            st["actual_unit"] = actual_unit
        if actual_range is not None:
            st["actual_range"] = list(actual_range)
        return pt

    def _run_case(
        scale: float,
        unit: str,
        *,
        actual_source: str,
        actual_val: float,
        actual_unit: Optional[str],
        actual_range: Optional[list[float]],
    ) -> tuple[dict[str, Any], list[float], torch.Tensor, dict[str, Any]]:
        pt = _build_scaled_pt(
            scale,
            unit,
            actual_source=actual_source,
            actual_unit=actual_unit,
            actual_range=actual_range,
        )
        sess = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=False)
        sess.ingest(
            [
                {"signal": "temperature.pv", "value": 78.2, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "feed_temp.pv", "value": 42.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.applied", "value": 51.0 * scale, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.actual", "value": actual_val, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.applied", "value": 30.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.actual", "value": 28.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
        dec = sess.suggest(ts)
        # Row index 2 is `steam` (CV temperature=0, DV feed_temp=1, MV steam=2, MV cooling=3).
        row_steam = list(sess._history_rows[-1][2])
        assert sess._last_infer_meta is not None
        mu_t = sess._last_infer_meta["mu_tensor"].clone()
        return dec, row_steam, mu_t, sess.capabilities()

    # 1. `pid_sp` + `actual_source="valve_position"` (`actual=65%`, `actual_unit="%"`, `actual_range=[0, 100]`):
    dec_t, row_t, mu_t, caps_t = _run_case(
        1.0, "t/h", actual_source="valve_position", actual_val=65.0, actual_unit="%", actual_range=[0.0, 100.0]
    )
    dec_kg, row_kg, mu_kg, caps_kg = _run_case(
        1000.0, "kg/h", actual_source="valve_position", actual_val=65.0, actual_unit="%", actual_range=[0.0, 100.0]
    )
    assert caps_t["port_capabilities"]["steam"]["gap_subtractable"] is False
    assert caps_kg["port_capabilities"]["steam"]["gap_subtractable"] is False
    for dec in (dec_t, dec_kg):
        fb = dec["port_feedback"]["steam"]
        assert fb["actual_source"] == "valve_position"
        assert fb["actual_unit"] == "%"
        assert fb["actual_range"] == [0.0, 100.0]
        assert fb["gap_subtractable"] is False
        assert fb["gap_defined"] is False
        assert fb["gap_reason"] == "incompatible_units_or_secondary_actuator"
        assert fb["actual_gap"] is None
        assert fb["valve_position"] == pytest.approx(65.0)
        assert fb["observed"] is True
    # Exact bit-identical MV encoding (`gap=0.0`, `seen_f=0.0`, `sat=0.0`), `mu`, `move`, and scaled step!
    assert row_t[4] == 0.0 and row_kg[4] == 0.0  # gap
    assert row_t[5] == 0.0 and row_kg[5] == 0.0  # seen_f
    assert row_t[6] == 0.0 and row_kg[6] == 0.0  # sat
    assert row_t == row_kg
    assert torch.equal(mu_t, mu_kg)
    assert dec_t["moves"]["steam"]["status"] == dec_kg["moves"]["steam"]["status"]
    assert dec_t["moves"]["steam"]["move"] == dec_kg["moves"]["steam"]["move"]
    assert dec_kg["moves"]["steam"]["delta"] == pytest.approx(1000.0 * dec_t["moves"]["steam"]["delta"], abs=1e-9)
    assert dec_kg["moves"]["steam"]["proposed"] == pytest.approx(1000.0 * dec_t["moves"]["steam"]["proposed"], abs=1e-9)
    assert dec_t["moves"]["cooling"] == dec_kg["moves"]["cooling"]

    # Secondary valve saturation (`100%` -> `+1.0`, `0%` -> `-1.0`) evaluated ONLY against `actual_range=[0, 100]`!
    for v_pos, exp_sat in ((100.0, 1.0), (0.0, -1.0)):
        _, r_t_sat, m_t_sat, _ = _run_case(
            1.0, "t/h", actual_source="valve_position", actual_val=v_pos, actual_unit="%", actual_range=[0.0, 100.0]
        )
        _, r_k_sat, m_k_sat, _ = _run_case(
            1000.0, "kg/h", actual_source="valve_position", actual_val=v_pos, actual_unit="%", actual_range=[0.0, 100.0]
        )
        assert r_t_sat[4] == 0.0 and r_k_sat[4] == 0.0
        assert r_t_sat[5] == 0.0 and r_k_sat[5] == 0.0
        assert r_t_sat[6] == exp_sat and r_k_sat[6] == exp_sat
        assert r_t_sat == r_k_sat and torch.equal(m_t_sat, m_k_sat)

    # Without explicit `actual_range`, secondary `valve_position` NEVER evaluates sat against flow `[lo, hi]`!
    _, r_t_norng, m_t_norng, _ = _run_case(
        1.0, "t/h", actual_source="valve_position", actual_val=65.0, actual_unit="%", actual_range=None
    )
    _, r_k_norng, m_k_norng, _ = _run_case(
        1000.0, "kg/h", actual_source="valve_position", actual_val=65.0, actual_unit="%", actual_range=None
    )
    assert r_t_norng[4] == 0.0 and r_t_norng[6] == 0.0
    assert r_t_norng == r_k_norng and torch.equal(m_t_norng, m_k_norng)

    # 2. `pid_sp` + `actual_source="inner_loop_pv"` (same flow units: `54 t/h` vs `54,000 kg/h`):
    dec_in_t, row_in_t, mu_in_t, caps_in_t = _run_case(
        1.0, "t/h", actual_source="inner_loop_pv", actual_val=54.0, actual_unit="t/h", actual_range=None
    )
    dec_in_kg, row_in_kg, mu_in_kg, caps_in_kg = _run_case(
        1000.0, "kg/h", actual_source="inner_loop_pv", actual_val=54000.0, actual_unit="kg/h", actual_range=None
    )
    assert caps_in_t["port_capabilities"]["steam"]["gap_subtractable"] is True
    assert caps_in_kg["port_capabilities"]["steam"]["gap_subtractable"] is True
    assert dec_in_t["port_feedback"]["steam"]["gap_defined"] is True
    assert dec_in_t["port_feedback"]["steam"]["gap_reason"] is None
    assert dec_in_t["port_feedback"]["steam"]["actual_gap"] == pytest.approx(-3.0)
    assert dec_in_kg["port_feedback"]["steam"]["gap_defined"] is True
    assert dec_in_kg["port_feedback"]["steam"]["actual_gap"] == pytest.approx(-3000.0)
    assert row_in_t[4] == pytest.approx(-0.1, abs=1e-12) and row_in_kg[4] == pytest.approx(-0.1, abs=1e-12)
    assert row_in_t[5] == 1.0 and row_in_kg[5] == 1.0
    assert row_in_t[6] == 0.0 and row_in_kg[6] == 0.0
    assert row_in_t == row_in_kg
    assert torch.equal(mu_in_t, mu_in_kg)
    assert dec_in_t["moves"]["steam"]["move"] == dec_in_kg["moves"]["steam"]["move"]
    assert dec_in_kg["moves"]["steam"]["delta"] == pytest.approx(1000.0 * dec_in_t["moves"]["steam"]["delta"], abs=1e-9)

    # 3. Verified exact-case SI linear conversion (`t/h` vs `kg/h`) converts cleanly to match `t/h` bit-for-bit,
    #    while cross-dimension / incompatible units (`t/h` vs `m3/h`, `direct` `m3/h` vs `%`) remain strictly blocked!
    dec_conv, row_conv, mu_conv, caps_conv = _run_case(
        1.0, "t/h", actual_source="inner_loop_pv", actual_val=54000.0, actual_unit="kg/h", actual_range=None
    )
    assert caps_conv["port_capabilities"]["steam"]["gap_subtractable"] is True
    assert caps_conv["port_capabilities"]["steam"]["actual_to_cmd_scale"] == pytest.approx(1e-3)
    assert dec_conv["port_feedback"]["steam"]["gap_defined"] is True
    assert dec_conv["port_feedback"]["steam"]["actual_in_cmd_unit"] == pytest.approx(54.0)
    assert dec_conv["port_feedback"]["steam"]["actual_gap"] == pytest.approx(-3.0)
    assert dec_conv["port_feedback"]["steam"]["inner_pv_gap"] == pytest.approx(-3.0)
    assert row_conv == row_in_t
    assert torch.equal(mu_conv, mu_in_t)

    dec_mis, row_mis, _, _ = _run_case(
        1.0, "t/h", actual_source="inner_loop_pv", actual_val=54.0, actual_unit="m3/h", actual_range=None
    )
    assert dec_mis["port_feedback"]["steam"]["gap_subtractable"] is False
    assert dec_mis["port_feedback"]["steam"]["gap_defined"] is False
    assert dec_mis["port_feedback"]["steam"]["gap_reason"] == "incompatible_units_or_secondary_actuator"
    assert dec_mis["port_feedback"]["steam"]["actual_gap"] is None
    assert dec_mis["port_feedback"]["steam"]["inner_pv_gap"] is None
    assert row_mis[4] == 0.0 and row_mis[5] == 0.0 and row_mis[6] == 0.0

    pt_dir_mis = _heater_01_point_table()
    pt_dir_mis["mv"]["cooling"]["unit"] = "m3/h"
    pt_dir_mis["mv"]["cooling"]["actual_unit"] = "%"
    pt_dir_mis["mv"]["cooling"]["actual_range"] = [0.0, 100.0]
    sess_dm = ControlV1Session(pt_dir_mis, policy=lambda h, s, t: [0.0, 0.0], decision_mode="shadow")
    sess_dm.ingest(
        [
            {"signal": "temperature.pv", "value": 78.2, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "steam.applied", "value": 51.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "cooling.applied", "value": 30.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
            {"signal": "cooling.actual", "value": 65.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
        ]
    )
    dec_dm = sess_dm.suggest(ts)
    assert dec_dm["port_feedback"]["cooling"]["gap_defined"] is False
    assert dec_dm["port_feedback"]["cooling"]["gap_reason"] == "incompatible_units_or_secondary_actuator"
    assert dec_dm["port_feedback"]["cooling"]["actual_gap"] is None
    assert sess_dm._history_rows[-1][3][4] == 0.0 and sess_dm._history_rows[-1][3][5] == 0.0

    # 4. Invalid `actual_range` rejected cleanly
    pt_bad_rng = _heater_01_point_table()
    pt_bad_rng["mv"]["steam"]["actual_range"] = [100.0, 0.0]
    with pytest.raises(ValueError, match="actual_range"):
        ControlV1Session(pt_bad_rng)


def test_issue_554_case_sensitive_si_unit_conversion_mw_mw_kw() -> None:
    """#554 Item 4: Exact BIPM SI case preservation & linear conversion (`MW` vs `mW` vs `kW`),
    plus strict rejection of wrong-case `'mw'`, cross-dimension `'%'`/`'mbar'`, and affine `'°C'` vs `'K'`."""
    from aio.m4.control_v1 import _normalize_unit, _resolve_actual_gap_compatibility

    # 1. Exact case preserved (NEVER `.lower()` conflating MW and mW!)
    assert _normalize_unit(" MW ") == "MW"
    assert _normalize_unit(" mW ") == "mW"
    assert _normalize_unit("MW") != _normalize_unit("mW")
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "MW", "MW") == (True, None, 1.0)
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "MW", "mW") == (True, None, 1e-9)
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "MW", "kW") == (True, None, 1e-3)
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "MW", "mw")[0] is False
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "MW", "%")[0] is False
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "MW", "mbar")[0] is False
    assert _resolve_actual_gap_compatibility("pid_sp", "inner_loop_pv", "°C", "K")[0] is False

    # 2. Exact 3-unit reproducer: applied=51.0 MW, actual = 54.0 MW | 54e9 mW | 54000.0 kW
    #    ALL THREE produce IDENTICAL actual_gap = -3.0 MW, row_tensor[4:7], mu_tensor, and proposed!
    net = _make_active_policy(size="tiny", window=16, archive=0, refresh=4, deadband=0.01, seed=55440, head_std=0.30)
    ts = "2026-12-21T17:16:01Z"

    def _run_power(actual_unit: str, actual_val: float) -> tuple[dict[str, Any], list[float], torch.Tensor]:
        pt = _heater_01_point_table()
        st = pt["mv"]["steam"]
        st["unit"] = "MW"
        st["actual_source"] = "inner_loop_pv"
        st["actual_unit"] = actual_unit
        sess = ControlV1Session(pt, policy=net, decision_mode="shadow", use_archive=False)
        sess.ingest(
            [
                {"signal": "temperature.pv", "value": 78.2, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "feed_temp.pv", "value": 42.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.applied", "value": 51.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.actual", "value": actual_val, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "steam.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.applied", "value": 30.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.actual", "value": 28.0, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": "cooling.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
        dec = sess.suggest(ts)
        row_steam = list(sess._history_rows[-1][2])
        assert sess._last_infer_meta is not None
        return dec, row_steam, sess._last_infer_meta["mu_tensor"].clone()

    dec_MW, row_MW, mu_MW = _run_power("MW", 54.0)
    dec_mW, row_mW, mu_mW = _run_power("mW", 54e9)
    dec_kW, row_kW, mu_kW = _run_power("kW", 54000.0)

    for dec_u, row_u, mu_u in ((dec_MW, row_MW, mu_MW), (dec_mW, row_mW, mu_mW), (dec_kW, row_kW, mu_kW)):
        fb = dec_u["port_feedback"]["steam"]
        assert fb["gap_subtractable"] is True
        assert fb["gap_defined"] is True
        assert fb["actual_in_cmd_unit"] == pytest.approx(54.0, abs=1e-9)
        assert fb["actual_gap"] == pytest.approx(-3.0, abs=1e-9)
        assert fb["inner_pv_gap"] == pytest.approx(-3.0, abs=1e-9)
        assert row_u[4:7] == pytest.approx(row_MW[4:7], abs=1e-12)
        assert row_u[4] == pytest.approx(-0.1, abs=1e-12)
        assert row_u[5] == 1.0 and row_u[6] == 0.0
        assert torch.allclose(mu_u, mu_MW, atol=1e-7, rtol=0.0)
        assert dec_u["moves"]["steam"]["proposed"] == dec_MW["moves"]["steam"]["proposed"]

    # 3. Unknown / wrong-case `"mw"` and incompatible units (`"%"`, `"mbar"`) strictly rejected (never subtracted!)
    for bad_unit in ("mw", "%", "mbar", "K"):
        dec_bad, row_bad, _ = _run_power(bad_unit, 54e9)
        fb_bad = dec_bad["port_feedback"]["steam"]
        assert fb_bad["gap_subtractable"] is False
        assert fb_bad["gap_defined"] is False
        assert fb_bad["gap_reason"] == "incompatible_units_or_secondary_actuator"
        assert fb_bad["actual_gap"] is None
        assert fb_bad["inner_pv_gap"] is None
        assert row_bad[4:7] == [0.0, 0.0, 0.0]



if __name__ == "__main__":
    rep = generate_delivery_parity_report(Path(__file__).resolve().parents[1] / "results_delivery_parity_554.json")
    print(json.dumps(rep, indent=2))
