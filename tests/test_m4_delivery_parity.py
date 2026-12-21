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
    CV_COORD_RULE,
    LEGACY_CV_COORD_RULE,
    OBS_CONTRACT_VERSION,
    ObsContract,
    build_obs_contract,
    parse_obs_contract,
)
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.plants.mech_builder import build_mech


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

    # 1. Exact zero-delta causal prefix (`prefix_steps` ticks).
    for k in range(prefix_steps):
        on = hflash_observe(batch, st_n, k, units="normalized", unpaired=False)
        op = hflash_observe(batch, st_p, k, units="physical", unpaired=False)
        op_v1 = hflash_observe(batch, st_v1, k, units="physical", unpaired=False)
        ctl_norm.observe_external_step(on, zero_a)
        ctl_phys.observe_external_step(op, zero_a)
        tk = t0 + timedelta(seconds=k * dt_s)
        sess_v1.ingest(_obs_phys_to_v1_events(op_v1, spec_p, tk))
        st_n, _ = hflash_step(batch, st_n, zero_a, k, calm=True)
        st_p, _ = hflash_step(batch, st_p, zero_a, k, calm=True)
        st_v1, _ = hflash_step(batch, st_v1, zero_a, k, calm=True)
        st_hold, _ = hflash_step(batch, st_hold, zero_a, k, calm=True)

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


if __name__ == "__main__":
    rep = generate_delivery_parity_report(Path(__file__).resolve().parents[1] / "results_delivery_parity_554.json")
    print(json.dumps(rep, indent=2))
