"""Single-source projection from Hflash compiled wiring into `aio.control/v1` point tables & causal events (#558).

Strictly keeps `AIOM4PublicController` and `ControlV1Session` 100% free of any `hflash.wiring`,
`wiring_spec`, or `wiring_state` knowledge by projecting validated public write-point descriptors
and causal already-arrived public facts at the site/simulator boundary:
  - `build_v1_point_table_from_wiring(...)`: compiles a validated `aio.control/v1` point table from
    `batch.wiring_spec.public_write_point_descriptors(...)` + `batch.public_spec(...)` + tick-0 `obs`.
    Explicitly rejects incomplete or unknown write-point definitions with `ValueError` naming all
    missing fields (NEVER guessing setpoint coordinates from lower-layer drive!).
  - `extract_step_transport_receipt(...)`: extracts real post-step packet-send and request-ID
    settlement telemetry per active MV channel in public MV order.
  - `build_v1_events_from_wiring(...)`: builds strictly causal `aio.control/v1` events from
    already-arrived public facts ONLY (exact write-point `applied`, real `sent` ONLY when
    `packet_sent == True`, real `ack` ONLY when a request actually settled, same-dimension `actual`
    ONLY when `mv_ach_same_dim > 0.5`, write-point `sp_readback` confirmation for SP channels,
    and pre-step known `write_allowed` & `write_window_open`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from typing import Any, Literal, Mapping, Optional

import torch

from aio.m4.control_v1 import format_iso8601, parse_iso8601
from aio.m4.obs_contract import default_max_age_s
from hflash.core.types import ProcessBatch, SimState
from hflash.wiring import (
    DIMENSIONLESS_UNIT,
    IN_FLIGHT_POLICY_NAMES,
    READBACK_MODE_NONE,
    SETTLE_ADOPTED,
    SETTLE_EXPIRED,
    SETTLE_NONE,
    PublicWritePointDescriptor,
)

# Physical units that explicitly represent valve / mechanical actuator position or opening.
# Non-position direct MVs (e.g. kW thermal duty, m3/h flow, A current, dimensionless) MUST NOT
# be falsely labeled `actual_source="valve_position"` just because `kind == "direct"`.
_POSITION_ACTUATOR_UNITS: frozenset[str] = frozenset({"%", "frac", "deg", "mm"})


def _age_to_seconds(raw_age: float, dt_s: float, units: Literal["physical", "normalized"]) -> float:
    """Convert a public observation age tensor element to physical seconds without double-scaling."""
    val = float(raw_age)
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    if units == "physical":
        return val
    return val * max(0.0, float(dt_s))

REQUIRED_WIRED_OBS_KEYS: tuple[str, ...] = (
    "mv_write_auth",
    "mv_write_window_open",
    "mv_confirmed",
    "mv_issue_eligible",
    "mv_ach_same_dim",
    "mv_write_point_pos",
    "mv_write_point_lo",
    "mv_write_point_hi",
    "mv_write_point_slew_nom",
)


@dataclass(frozen=True)
class StepTransportReceipt:
    """Real post-step transport send & request-ID settlement receipt for one MV channel."""

    mv_name: str
    packet_sent: bool
    sent_request_id: int
    sent_target: float
    settled_status: int
    settled_request_id: int
    settled_clipped: bool
    adopted_cmd: float


def _validate_write_point_descriptor(
    desc: PublicWritePointDescriptor,
    *,
    episode: int,
    allow_unknown_role: bool = False,
) -> None:
    """Validate that a wired channel has a complete, unambiguous write-point definition."""
    missing: list[str] = []
    if not str(desc.write_tag).strip():
        missing.append("write_tag")
    if not str(desc.write_unit).strip():
        missing.append("write_unit")
    if not (math.isfinite(float(desc.write_scale)) and float(desc.write_scale) > 0.0):
        missing.append("write_scale")
    if not math.isfinite(float(desc.write_offset)):
        missing.append("write_offset")
    w_lo = float(desc.write_lo)
    w_hi = float(desc.write_hi)
    if not math.isfinite(w_lo):
        missing.append("write_lo")
    if not math.isfinite(w_hi):
        missing.append("write_hi")
    if math.isfinite(w_lo) and math.isfinite(w_hi) and w_lo >= w_hi:
        missing.append("write_lo<write_hi")
    if not (math.isfinite(float(desc.write_slew)) and float(desc.write_slew) > 0.0):
        missing.append("write_slew")
    if desc.role == "unknown" and not allow_unknown_role:
        missing.append("role(unknown)")
    elif desc.role not in ("direct_actuator", "built_in_sp", "outer_pi_sp", "unknown"):
        missing.append(f"role({desc.role!r})")
    if desc.in_flight_policy not in IN_FLIGHT_POLICY_NAMES:
        missing.append(f"in_flight_policy({desc.in_flight_policy!r})")
    if isinstance(desc.ack_timeout_ticks, bool) or int(desc.ack_timeout_ticks) < 0:
        missing.append("ack_timeout_ticks")

    if missing:
        raise ValueError(
            f"Incomplete write-point configuration for mv {desc.mv_name!r} (episode={episode}): "
            f"missing/invalid field(s) {missing}; refusing to guess write-point from lower-layer drive"
        )


def _validate_wired_obs_for_projection(obs: Mapping[str, Any]) -> None:
    missing = [k for k in REQUIRED_WIRED_OBS_KEYS if k not in obs or obs[k] is None]
    if missing:
        raise ValueError(
            f"Incomplete wired public observation for aio.control/v1 projection: missing key(s) {missing}"
        )


def build_v1_point_table_from_wiring(
    plant_id: str,
    batch: ProcessBatch,
    obs: Mapping[str, torch.Tensor],
    episode: int = 0,
    *,
    units: Literal["normalized", "physical"] = "physical",
    allow_unknown_role: bool = False,
    descriptor_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Single-source compiler projecting compiled Hflash wiring + public obs into an `aio.control/v1` point table.

    Strictly separates upper-layer write-point coordinates (`kind`, `unit`, `range`, `limits`,
    `max_step`, `command`/`write_address`, `zero_delta_policy`, `period_ticks`, `delay_ticks`)
    from lower-layer drive limits (`drive_limits`), and raises `ValueError` listing missing/invalid
    fields whenever a wired channel lacks a complete write-point specification.
    """
    if batch.wiring_spec is None:
        raise ValueError(
            "Cannot build wired aio.control/v1 point table: batch.wiring_spec is missing (None)"
        )
    _validate_wired_obs_for_projection(obs)

    ep = int(episode)
    if ep < 0:
        ep += batch.n
    if ep < 0 or ep >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")

    spec = batch.public_spec(episode=ep, units=units, unpaired=False)
    descriptors = batch.wiring_spec.public_write_point_descriptors(
        batch,
        episode=ep,
        units=units,
        k=0,
        active_only=True,
    )
    if not descriptors:
        raise ValueError(f"No active wired MV channels found for episode={ep}")

    dt_s = float(obs["dt"][ep].item())
    row_names = list(spec.row_names)
    mv_names = list(spec.mv_names)

    cv_tbl: dict[str, dict[str, Any]] = {}
    dv_tbl: dict[str, dict[str, Any]] = {}
    cv_units = spec.cv_units
    for i, rname in enumerate(row_names):
        if float(obs["cv_mask"][ep, i].item()) <= 0.5:
            continue
        is_dv = float(obs["cv_is_dv"][ep, i].item()) > 0.5
        is_zone = float(obs["cv_is_zone"][ep, i].item()) > 0.5
        lo_i = float(obs["cv_lo"][ep, i].item())
        hi_i = float(obs["cv_hi"][ep, i].item())
        unit_i = (
            str(cv_units[i]).strip()
            if (cv_units and i < len(cv_units) and str(cv_units[i]).strip())
            else DIMENSIONLESS_UNIT
        )
        if is_dv:
            if hi_i <= lo_i + 1e-9:
                lo_i, hi_i = lo_i - 1.0, hi_i + 1.0
            dv_tbl[rname] = {"pv": f"{rname}.PV", "unit": unit_i, "range": [lo_i, hi_i]}
        elif is_zone:
            zw = float(obs["cv_zone_weight"][ep, i].item()) if "cv_zone_weight" in obs else 0.0
            pr = zw if zw > 0.0 else float(obs["cv_priority"][ep, i].item())
            cv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": unit_i,
                "range": [lo_i, hi_i],
                "zone": {"low": lo_i, "high": hi_i},
                "priority": pr,
            }
        else:
            cv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": unit_i,
                "range": [lo_i, hi_i],
                "limits": {"low": lo_i, "high": hi_i},
                "target": float(obs["cv_target"][ep, i].item()),
                "tolerance": float(obs["cv_tol"][ep, i].item()),
                "priority": float(obs["cv_priority"][ep, i].item()),
            }

    mv_tbl: dict[str, dict[str, Any]] = {}
    rb_spec = getattr(batch.wiring_spec, "readback_spec", None)
    for desc in descriptors:
        if descriptor_overrides and desc.mv_name in descriptor_overrides:
            ov = descriptor_overrides[desc.mv_name]
            desc = PublicWritePointDescriptor(**{**desc.to_dict(), **ov})
        _validate_write_point_descriptor(desc, episode=ep, allow_unknown_role=allow_unknown_role)

        mname = desc.mv_name
        v1_kind = "pid_sp" if desc.role in ("outer_pi_sp", "built_in_sp") else "direct"
        rb_mode_none = bool(
            rb_spec is not None
            and int(rb_spec.mode[ep, desc.canonical_mv_idx].item()) == READBACK_MODE_NONE
        )
        has_actual_rb = bool(desc.ach_same_dim and desc.readback_source != "none" and (not rb_mode_none))
        if not has_actual_rb:
            actual_source = "none_unobserved"
        elif desc.readback_source == "sp_readback" or v1_kind == "pid_sp":
            actual_source = "setpoint_channel_readback"
        elif str(desc.write_unit).strip() in _POSITION_ACTUATOR_UNITS:
            actual_source = "valve_position"
        else:
            actual_source = "setpoint_channel_readback"

        mv_entry: dict[str, Any] = {
            "kind": v1_kind,
            "command": desc.write_tag,
            "write_address": desc.write_tag,
            "applied": f"{mname}.APPLIED",
            "mode": f"{mname}.MODE",
            "write_allowed": f"{mname}.APC_OK",
            "actual_source": actual_source,
            "unit": desc.write_unit,
            "range": [float(desc.write_lo), float(desc.write_hi)],
            "limits": {"low": float(desc.write_lo), "high": float(desc.write_hi)},
            "max_step": float(desc.write_slew),
            "resolution": None,
            "zero_delta_policy": desc.zero_delta_policy,
            "period_ticks": int(desc.period_ticks),
            "delay_ticks": int(desc.delay_ticks),
            "in_flight_policy": str(desc.in_flight_policy),
            "ack_timeout_s": float(desc.ack_timeout_ticks) * dt_s,
            "drive_limits": {
                "lo": float(desc.drive_lo),
                "hi": float(desc.drive_hi),
                "max_delta": float(desc.drive_slew),
                "unit": str(desc.drive_unit).strip() or DIMENSIONLESS_UNIT,
            },
        }
        if has_actual_rb:
            mv_entry["actual"] = f"{mname}.ACTUAL"
            mv_entry["actual_unit"] = desc.write_unit
            mv_entry["actual_range"] = [float(desc.write_lo), float(desc.write_hi)]
        if desc.has_sp_readback and not rb_mode_none:
            mv_entry["sp_readback"] = f"{mname}.SP_RB"
        mv_tbl[mname] = mv_entry

    links: list[dict[str, Any]] = []
    pairing = obs["pairing"][ep]
    gain_sign = obs["gain_sign"][ep]
    pair_sign = obs["pair_sign"][ep] if obs.get("pair_sign") is not None else None
    for i, rname in enumerate(row_names):
        if rname not in cv_tbl:
            continue
        for j, mname in enumerate(mv_names):
            if mname not in mv_tbl:
                continue
            ps_val = float(pair_sign[i, j].item()) if pair_sign is not None else 0.0
            p_link = float(pairing[i, j].item()) > 0.5
            if abs(ps_val) > 0.5:
                direction = "positive" if ps_val > 0.0 else "negative"
                links.append({"from": mname, "to": rname, "direction": direction})
            elif p_link:
                gs = float(gain_sign[j].item())
                direction = "positive" if gs > 0.5 else ("negative" if gs < -0.5 else "unknown")
                links.append({"from": mname, "to": rname, "direction": direction})

    pt: dict[str, Any] = {
        "version": "aio.control/v1",
        "id": f"{plant_id}_u{ep}",
        "revision": "1",
        "period_s": dt_s,
        "max_age_s": default_max_age_s(dt_s),
        "ttl_s": dt_s,
        "cv": cv_tbl,
        "mv": mv_tbl,
        "links": links,
    }
    if dv_tbl:
        pt["dv"] = dv_tbl
    return pt


def extract_step_transport_receipt(
    batch: ProcessBatch,
    state: SimState,
    episode: int = 0,
) -> dict[str, StepTransportReceipt]:
    """Extract real post-step send & request-ID settlement receipts per active MV in public MV order."""
    if batch.wiring_spec is None or state.wiring_state is None:
        raise ValueError("extract_step_transport_receipt requires wired batch and initialized wiring_state")
    ep = int(episode)
    if ep < 0:
        ep += batch.n
    if ep < 0 or ep >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")

    spec = batch.public_spec(episode=ep, units="physical", unpaired=False)
    ws = state.wiring_state
    mvm_c = batch.c["mvm"] > 0.5
    receipts: dict[str, StepTransportReceipt] = {}
    for pub_j, mname in enumerate(spec.mv_names):
        canon_j = int(spec.mv_perm[pub_j]) if spec.mv_perm is not None else pub_j
        if not bool(mvm_c[ep, canon_j].item()):
            continue
        receipts[mname] = StepTransportReceipt(
            mv_name=mname,
            packet_sent=bool(ws.last_packet_sent[ep, canon_j].item()),
            sent_request_id=int(ws.last_sent_request_id[ep, canon_j].item()),
            sent_target=float(ws.last_sent_target_clipped[ep, canon_j].item()),
            settled_status=int(ws.last_settled_status[ep, canon_j].item()),
            settled_request_id=int(ws.last_settled_request_id[ep, canon_j].item()),
            settled_clipped=bool(ws.last_settled_clipped[ep, canon_j].item()),
            adopted_cmd=float(ws.adopted_cmd[ep, canon_j].item()),
        )
    return receipts


def build_v1_events_from_wiring(
    batch: ProcessBatch,
    obs: Mapping[str, torch.Tensor],
    state: Optional[SimState],
    episode: int,
    ts: str | datetime,
    *,
    dt_s: float,
    prev_step_transport: Optional[Mapping[str, StepTransportReceipt | Mapping[str, Any]]] = None,
    units: Literal["physical", "normalized"] = "physical",
) -> list[dict[str, Any]]:
    """Build strictly causal `aio.control/v1` events from already-arrived public facts ONLY.

    Guarantees:
      - `applied`: exact write-point adopted engineering value (`obs["mv_write_point_pos"]` —
        `effective_sp` in `write_unit` for `outer_pi_sp`, `drive_cmd` in `write_unit` for direct).
      - `limit_low` / `limit_high`: exact upper-layer write-point bounds (`mv_write_point_lo/hi`).
      - `write_allowed` / `write_window_open`: exact pre-step known authority and period gate.
      - `actual` / `sat`: emitted ONLY when same-dimension execution readback exists
        (`mv_ach_same_dim > 0.5` and `mv_ach_known > 0.5`), strictly in write-point engineering units.
      - `sp_readback`: emitted for `outer_pi_sp + sp_readback` as write-point confirmation in `write_unit`
        while leaving lower-layer execution `actual` omitted (no cross-dimensional subtraction!).
      - `sent`: emitted ONLY when `prev_step_transport` reports `packet_sent == True`, carrying real
        `sent_target` and real `request_id` (ZERO fake `sent` on revoked / closed-window / `no_send` ticks!).
      - `ack`: emitted ONLY when `prev_step_transport` reports real settlement (`settled_status != SETTLE_NONE`),
        with `"accepted"` iff `settled_status == SETTLE_ADOPTED` else `"rejected"`, carrying real `request_id`!
    """
    _ = state  # Accepted for signature parity; all values come strictly from causal public `obs` & `prev_step_transport`.
    _validate_wired_obs_for_projection(obs)
    ep = int(episode)
    if ep < 0:
        ep += batch.n
    if ep < 0 or ep >= batch.n:
        raise IndexError(f"episode={episode} out of range for batch.n={batch.n}")

    t_now = parse_iso8601(ts)
    ts_iso = format_iso8601(t_now)
    t_prev_iso = format_iso8601(t_now - timedelta(seconds=float(dt_s)))
    spec = batch.public_spec(episode=ep, units="physical", unpaired=False)
    evs: list[dict[str, Any]] = []

    for i, rname in enumerate(spec.row_names):
        if float(obs["cv_mask"][ep, i].item()) <= 0.5:
            continue
        age_s = _age_to_seconds(float(obs["cv_age"][ep, i].item()), float(dt_s), units)
        t_samp = format_iso8601(t_now - timedelta(seconds=age_s))
        known = float(obs["cv_known"][ep, i].item()) > 0.5
        evs.append(
            {
                "signal": f"{rname}.pv",
                "value": float(obs["cv_value"][ep, i].item()),
                "sampled_at": t_samp,
                "available_at": ts_iso,
                "quality": "good" if known else "bad",
            }
        )
        is_dv = float(obs["cv_is_dv"][ep, i].item()) > 0.5
        is_zone = float(obs["cv_is_zone"][ep, i].item()) > 0.5
        if not is_dv:
            lo_i = float(obs["cv_lo"][ep, i].item())
            hi_i = float(obs["cv_hi"][ep, i].item())
            if is_zone:
                evs.append({"signal": f"{rname}.zone_low", "value": lo_i, "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"})
                evs.append({"signal": f"{rname}.zone_high", "value": hi_i, "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"})
            else:
                evs.append({"signal": f"{rname}.target", "value": float(obs["cv_target"][ep, i].item()), "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"})
                evs.append({"signal": f"{rname}.limit_low", "value": lo_i, "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"})
                evs.append({"signal": f"{rname}.limit_high", "value": hi_i, "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"})

    wp_pos_t = obs["mv_write_point_pos"]
    wp_lo_t = obs["mv_write_point_lo"]
    wp_hi_t = obs["mv_write_point_hi"]
    wp_ach_t = obs.get("mv_write_point_achieved")
    ach_known_t = obs.get("mv_ach_known")
    rb_age_t = obs.get("mv_actual_age")
    sat_t = obs.get("mv_sat")
    same_dim_t = obs["mv_ach_same_dim"]
    w_auth_t = obs["mv_write_auth"]
    w_win_t = obs["mv_write_window_open"]
    wp_sp_rb_t = obs.get("mv_write_point_sp_readback")
    sp_rb_t = wp_sp_rb_t if wp_sp_rb_t is not None else obs.get("mv_sp_readback")
    sp_rb_known_t = obs.get("mv_sp_readback_known")

    for j, mname in enumerate(spec.mv_names):
        if float(obs["mv_mask"][ep, j].item()) <= 0.5:
            continue
        w_auth_j = float(w_auth_t[ep, j].item()) > 0.5
        w_win_j = float(w_win_t[ep, j].item()) > 0.5
        same_dim_j = float(same_dim_t[ep, j].item()) > 0.5
        rb_age_s = (
            _age_to_seconds(float(rb_age_t[ep, j].item()), float(dt_s), units)
            if rb_age_t is not None
            else 0.0
        )
        t_rb_samp = format_iso8601(t_now - timedelta(seconds=rb_age_s))

        evs.extend(
            [
                {"signal": f"{mname}.applied", "value": float(wp_pos_t[ep, j].item()), "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"},
                {"signal": f"{mname}.limit_low", "value": float(wp_lo_t[ep, j].item()), "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"},
                {"signal": f"{mname}.limit_high", "value": float(wp_hi_t[ep, j].item()), "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"},
                {"signal": f"{mname}.write_allowed", "value": w_auth_j, "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"},
                {"signal": f"{mname}.write_window_open", "value": w_win_j, "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"},
                {"signal": f"{mname}.mode", "value": "auto", "sampled_at": ts_iso, "available_at": ts_iso, "quality": "good"},
            ]
        )

        # Same-dimension execution readback ONLY (never cross-dimensional valve position on an SP channel!)
        # Preserve the true physical observation age (`sampled_at = t_now - rb_age_s`, `available_at = ts_iso`)
        # so held/stale/delayed readbacks are NEVER refreshed with the suggestion timestamp.
        if (
            same_dim_j
            and wp_ach_t is not None
            and ach_known_t is not None
            and float(ach_known_t[ep, j].item()) > 0.5
        ):
            evs.append(
                {
                    "signal": f"{mname}.actual",
                    "value": float(wp_ach_t[ep, j].item()),
                    "sampled_at": t_rb_samp,
                    "available_at": ts_iso,
                    "quality": "good",
                }
            )
            if sat_t is not None:
                evs.append(
                    {
                        "signal": f"{mname}.sat",
                        "value": float(sat_t[ep, j].item()),
                        "sampled_at": t_rb_samp,
                        "available_at": ts_iso,
                        "quality": "good",
                    }
                )

        # Upper-layer SP confirmation readback in write-point engineering coordinates (same true sample age)
        if (
            sp_rb_t is not None
            and sp_rb_known_t is not None
            and float(sp_rb_known_t[ep, j].item()) > 0.5
        ):
            evs.append(
                {
                    "signal": f"{mname}.sp_readback",
                    "value": float(sp_rb_t[ep, j].item()),
                    "sampled_at": t_rb_samp,
                    "available_at": ts_iso,
                    "quality": "good",
                }
            )

        # Strictly real transport receipts from the preceding step (ZERO fake sent / ZERO fake ack!)
        if prev_step_transport is not None and mname in prev_step_transport:
            rcpt = prev_step_transport[mname]
            if isinstance(rcpt, StepTransportReceipt):
                pkt_sent = rcpt.packet_sent
                s_rid = rcpt.sent_request_id
                s_tgt = rcpt.sent_target
                st_status = rcpt.settled_status
                st_rid = rcpt.settled_request_id
            else:
                pkt_sent = bool(rcpt.get("packet_sent", False))
                s_rid = int(rcpt.get("sent_request_id", -1))
                s_tgt = float(rcpt.get("sent_target", 0.0))
                st_status = int(rcpt.get("settled_status", SETTLE_NONE))
                st_rid = int(rcpt.get("settled_request_id", -1))

            if pkt_sent:
                sent_ev: dict[str, Any] = {
                    "signal": f"{mname}.sent",
                    "value": float(s_tgt),
                    "sampled_at": t_prev_iso,
                    "available_at": ts_iso,
                    "quality": "good",
                }
                if s_rid >= 0:
                    sent_ev["request_id"] = str(s_rid)
                evs.append(sent_ev)

            if st_status != SETTLE_NONE:
                if st_status == SETTLE_ADOPTED:
                    ack_val = "accepted"
                elif st_status == SETTLE_EXPIRED:
                    ack_val = "expired"
                else:
                    ack_val = "rejected"
                ack_ev: dict[str, Any] = {
                    "signal": f"{mname}.ack",
                    "value": ack_val,
                    "sampled_at": ts_iso,
                    "available_at": ts_iso,
                    "quality": "good",
                }
                if st_rid >= 0:
                    ack_ev["request_id"] = str(st_rid)
                evs.append(ack_ev)

    return evs


__all__ = [
    "REQUIRED_WIRED_OBS_KEYS",
    "StepTransportReceipt",
    "build_v1_events_from_wiring",
    "build_v1_point_table_from_wiring",
    "extract_step_transport_receipt",
]
