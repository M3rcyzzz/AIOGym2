"""`aio.control/v1` stable engineering interface adapter, action semantics, and migration helpers (#554).

Implements the Issue #554 constitution contract:
  1. Stable external interface (`aio.control/v1`): site engineers provide ONLY a point table,
     causal append-only events (`sampled_at <= available_at <= as_of`), and optional prior
     engineering links — never network tensors or model-specific features.
  2. Model architectural freedom: networks may merge `pid_sp` and `direct` MVs freely without
     role embeddings; this package strictly separates `command` (write address), `applied`
     (effective base), `actual` (realized inner PV / position), `pid_output`, `sent`, `ack`,
     directional `max_step` / `max_rate`, `resolution`, limits, staleness, and write authority.
  3. Full-package acceptance: causal-only inputs, pure neural decision core, exact feasible
     travel & quantization math, explicit capability declaration, and strict rejection of
     unsupported critical constraints (never silently ignored).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core import DirectPolicy, F_SPEC, F_SPEC_V2, F_SPEC_V3, decode as m4_decode, load_m4_actor
from aio.m4.handoff import Channel, bounded as legacy_bounded
from aio.m4.obs_contract import (
    ACK_VERIFICATION_MODES,
    ACTUAL_SOURCES,
    CV_COORD_RULE,
    LEGACY_CV_COORD_RULE,
    M4CausalContextEngine,
    MV_COORD_RULE,
    OBS_CONTRACT_VERSION,
    PREV_REQ_SEMANTICS,
    ObsContract,
    parse_obs_contract,
    validate_actual_source,
)

INTERFACE_VERSION: str = "aio.control/v1"
ADAPTER_VERSION: str = "m4-control-v1-adapter/1.4.0"
REQ_SOURCES: tuple[str, ...] = ("sent", "advisory_confirmed_clipped", "applied_delta_proxy", "unknown")
BACKFILL_GRID_RULE: str = "explicit_timestamps_or_t_now_anchored_period"

_ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {"version", "id", "revision", "period_s", "max_age_s", "ttl_s", "cv", "dv", "mv", "links"}
)
_ALLOWED_CV_KEYS: frozenset[str] = frozenset(
    {"pv", "unit", "enabled", "range", "target", "tolerance", "zone", "limits", "priority", "max_age_s"}
)
_ALLOWED_DV_KEYS: frozenset[str] = frozenset({"pv", "unit", "enabled", "range", "max_age_s"})
_ALLOWED_MV_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "command",
        "write_address",
        "applied",
        "actual",
        "actual_source",
        "actual_unit",
        "actual_range",
        "inner_pv_signal",
        "pid_output",
        "pid_output_signal",
        "sp_readback",
        "sp_readback_signal",
        "mode",
        "write_allowed",
        "ack",
        "ack_required",
        "unit",
        "enabled",
        "range",
        "limits",
        "max_step",
        "max_rate",
        "resolution",
        "max_age_s",
        "zero_delta_policy",
        "period_ticks",
        "delay_ticks",
        "in_flight_policy",
        "ack_timeout_s",
        "drive_limits",
    }
)
_IN_FLIGHT_POLICIES: frozenset[str] = frozenset({"single_in_flight", "ordered_pipelined", "unconfirmed"})
_TRANSPORT_PHASE_ORDER: dict[str, int] = {"sent": 0, "ack": 1, "write_allowed": 2, "mode": 3}
_AUTO_MODES: frozenset[str] = frozenset({"auto", "remote", "cascade", "apc", "computer", "remote_sp", "cas"})
_NON_AUTO_MODES: frozenset[str] = frozenset({"manual", "man", "local", "hand", "off", "disabled", "out_of_service"})


def _parse_strict_bool(val: Any) -> Optional[bool]:
    """Strictly parse explicit boolean permissions: NEVER treat `'unknown'` or arbitrary strings as True (#554)."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isfinite(float(val)):
            if val == 1 or val == 1.0:
                return True
            if val == 0 or val == 0.0:
                return False
        return None
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on", "allow", "allowed", "enabled"):
            return True
        if low in ("false", "0", "no", "off", "deny", "denied", "disabled"):
            return False
    return None


def _parse_mode_allowed(val: Any) -> Optional[bool]:
    """Return True only for known remote/auto/APC modes, False for manual/local/off, None for unknown."""
    if not isinstance(val, str):
        return None
    low = val.strip().lower()
    if low in _AUTO_MODES:
        return True
    if low in _NON_AUTO_MODES:
        return False
    return None

# Canonical 4-way semantic mapping table (`Site aio.control/v1 <-> M.4 Training <-> HFlash Bench <-> Release Package`).
FOUR_WAY_FIELD_MAPPING: tuple[dict[str, str], ...] = (
    {
        "concept": "CV measured PV",
        "site_v1": "cv.<id>.pv + event(signal='<id>.pv')",
        "m4_training": "hist/snap[:, :C, 0] = norm(pv)",
        "hflash_bench": "Obs['cv_value']",
        "release_pkg": "encode(values=y) / ControlV1Adapter",
        "handling": "used_by_policy",
    },
    {
        "concept": "CV point target / zone bounds",
        "site_v1": "cv.<id>.target, cv.<id>.tolerance, cv.<id>.zone={low,high}",
        "m4_training": "hist/snap[:, :C, 3] = norm(ref), spec[:, :C, 0..2, 4]",
        "hflash_bench": "Obs['cv_prev_target', 'cv_lo', 'cv_hi', 'cv_tol', 'cv_is_zone']",
        "release_pkg": "encode(target, lower, upper, zone, tol)",
        "handling": "used_by_policy",
    },
    {
        "concept": "CV priority / weight",
        "site_v1": "cv.<id>.priority",
        "m4_training": "spec[:, :C, 3] = weight",
        "hflash_bench": "Obs['cv_priority', 'cv_zone_weight']",
        "release_pkg": "encode(priority=...)",
        "handling": "used_by_policy",
    },
    {
        "concept": "CV operating limits / safety envelope",
        "site_v1": "cv.<id>.limits={low,high}",
        "m4_training": "Channel(lo, hi) physical validity gate + zone/range norm",
        "hflash_bench": "ProcessBatch trip/operating bounds (external interlock independent)",
        "release_pkg": "ControlV1Adapter range & validity gate (interlocks stay external)",
        "handling": "handled_by_adapter",
    },
    {
        "concept": "DV read-only measured disturbance",
        "site_v1": "dv.<id>.pv + event(signal='<id>.pv')",
        "m4_training": "hist/snap[:, cv_dv, 0]=norm(pv), weight=0, prior possible_link=0",
        "hflash_bench": "Obs['cv_is_dv'] == 1, Obs['cv_value']",
        "release_pkg": "encode(dv=...) / ControlV1Adapter",
        "handling": "used_by_policy",
    },
    {
        "concept": "MV type (`pid_sp` vs `direct`)",
        "site_v1": "mv.<id>.kind in {'pid_sp', 'direct'}",
        "m4_training": "hist/snap[:, C:, 9] (0.5=sp, 1.0=direct; optional for model)",
        "hflash_bench": "Unified MV channel (inner-loop lag modeled in plant physics)",
        "release_pkg": "Adapter routes command address & base independently of network",
        "handling": "handled_by_adapter",
    },
    {
        "concept": "MV write address (`command`) vs effective base (`applied`)",
        "site_v1": "mv.<id>.command (address) vs event('<id>.applied') (effective base q)",
        "m4_training": "hist/snap[:, C:, 0] = norm(accepted/applied); base q for next move",
        "hflash_bench": "Obs['mv_pos'] (applied setpoint / active command)",
        "release_pkg": "Legacy numeric `command`/`accepted` maps to `applied` ONLY when confirmed effective",
        "handling": "used_by_policy",
    },
    {
        "concept": "MV actual readback (`actual`) & inner PID output (`pid_output`)",
        "site_v1": "event('<id>.actual') & optional event('<id>.pid_output')",
        "m4_training": "hist/snap[:, C:, 4..6] = (applied - actual)/half, seen, sat*seen",
        "hflash_bench": "Obs['mv_pos'] vs actuator achieved position / sat",
        "release_pkg": "`actual` feeds gap/sat when present; `pid_output` kept separate (never aliased to `applied`)",
        "handling": "used_by_policy",
    },
    {
        "concept": "MV sent command & execution ack (`sent`, `ack`)",
        "site_v1": "event('<id>.sent'), event('<id>.ack') in {pending,accepted,partial,rejected,unknown}",
        "m4_training": "hist/snap[:, C:, 7] = ack_ok, col 3 = self-derived prev action or delta(applied)/step",
        "hflash_bench": "Closed-loop confirmed step",
        "release_pkg": "Never fabricates `sent` from `applied`; `rejected`/`pending` blocks blind stacking",
        "handling": "handled_by_adapter",
    },
    {
        "concept": "MV write permission (`mode`, `write_allowed`)",
        "site_v1": "event('<id>.mode'), event('<id>.write_allowed')",
        "m4_training": "hist/snap[:, C:, 8] = auth; unauthorized MV masked from move & loss",
        "hflash_bench": "Obs['mv_mask']",
        "release_pkg": "Revoked write_allowed -> status='unavailable' or 'hold' with explicit reason",
        "handling": "handled_by_adapter",
    },
    {
        "concept": "MV feasible directional travel & grid (`limits`, `max_step`, `max_rate`, `resolution`)",
        "site_v1": "limits={low,high}, max_step (sym or {down,up}), max_rate, resolution",
        "m4_training": "spec[:, C:, 0..2] + nominal step clamp",
        "hflash_bench": "Obs['mv_lo','mv_hi','mv_slew','mv_slew_nom'] + physical step clip",
        "release_pkg": "ControlV1Adapter computes directional up/down travel & furthest legal grid point",
        "handling": "handled_by_adapter",
    },
    {
        "concept": "Causal timestamps & staleness (`sampled_at`, `available_at`, `as_of`, `max_age_s`)",
        "site_v1": "ISO 8601 tz-aware timestamps; sampled_at <= available_at <= as_of; sequence tie-break",
        "m4_training": "hist/snap[:, :, 2] = age_s = as_of - sampled_at; late lab never backfilled",
        "hflash_bench": "Obs['cv_age'] * dt, Obs['cv_known']",
        "release_pkg": "ControlV1Adapter enforces causal visibility & computes valid_until",
        "handling": "handled_by_adapter",
    },
    {
        "concept": "Optional qualitative CV-MV links (`links[]`)",
        "site_v1": "links[{from, to, direction, connected, delay_s, response, known_at}]",
        "m4_training": "prior (C, M, 3) = [possible_link, sign, sign_known] (causal known_at <= as_of)",
        "hflash_bench": "Obs['cv_mv_link', 'cv_mv_sign'] (0 when unpaired)",
        "release_pkg": "M.4 uses direction/connected; `delay_s`/`response` declared telemetry_only/ignored",
        "handling": "used_by_policy",
    },
)


def parse_iso8601(ts: str | datetime) -> datetime:
    """Parse timezone-aware ISO 8601 timestamp (rejecting naive timestamps)."""
    if isinstance(ts, datetime):
        dt = ts
    else:
        raw = str(ts).strip()
        if raw.endswith("Z") or raw.endswith("z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must include timezone offset (ISO 8601): {ts!r}")
    return dt.astimezone(timezone.utc)


def format_iso8601(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _period_step_timedelta(period_s: float, steps: int) -> timedelta:
    """Compute FMI 3.0.2 integer-step duration `steps * period_s` in exact rounded microseconds."""
    us = round(int(steps) * Fraction(float(period_s)) * 1_000_000)
    return timedelta(microseconds=us)


def _parse_dir_limit(raw: Any) -> tuple[Optional[float], Optional[float]]:
    """Parse symmetric positive float or `{'down': ..., 'up': ...}` directional limit."""
    if raw is None:
        return None, None
    if isinstance(raw, Mapping):
        dn = None if raw.get("down") is None else float(raw["down"])
        up = None if raw.get("up") is None else float(raw["up"])
        if dn is not None and (not math.isfinite(dn) or dn < 0.0):
            raise ValueError(f"Directional down limit must be finite >= 0, got {dn!r}")
        if up is not None and (not math.isfinite(up) or up < 0.0):
            raise ValueError(f"Directional up limit must be finite >= 0, got {up!r}")
        return dn, up
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Symmetric limit must be finite >= 0, got {val!r}")
    return val, val


def _source_max_age_s(entry: Mapping[str, Any], key: str, default_max_age_s: float) -> float:
    """Resolve optional per-signal `max_age_s` from a `readSource` dict, falling back to channel default."""
    raw = entry.get(key)
    if isinstance(raw, Mapping) and raw.get("max_age_s") is not None:
        return float(raw["max_age_s"])
    return float(default_max_age_s)


def _extract_signal_ref(
    raw: Any,
    default_max_age_s: float,
    *,
    field_label: str,
) -> tuple[Optional[str], float]:
    """Parse optional string tag or `readSource` mapping into `(signal_name, max_age_s)`."""
    if raw is None:
        return None, float(default_max_age_s)
    if isinstance(raw, Mapping):
        sig_raw = raw.get("signal") if raw.get("signal") is not None else raw.get("tag")
        sig = None if sig_raw is None else str(sig_raw).strip() or None
        ma = float(raw["max_age_s"]) if raw.get("max_age_s") is not None else float(default_max_age_s)
        return sig, ma
    if isinstance(raw, str):
        s = raw.strip()
        return (s if s else None), float(default_max_age_s)
    raise ValueError(f"{field_label} must be a signal string, readSource mapping, or None; got {raw!r}")


# Strictly case-sensitive linear SI unit conversion table (#554).
# Maps exact BIPM SI symbol -> (dimension, factor_to_dimension_base).
# NEVER fold case: `MW` (1e6 W) and `mW` (1e-3 W) differ by 10^9x, and non-standard
# `"mw"` is intentionally absent so unknown/ambiguous units are strictly rejected.
_SI_LINEAR_UNITS: dict[str, tuple[str, float]] = {
    # Power (base: W)
    "W": ("power", 1.0),
    "mW": ("power", 1e-3),
    "kW": ("power", 1e3),
    "MW": ("power", 1e6),
    "GW": ("power", 1e9),
    # Mass flow (base: kg/h)
    "kg/h": ("mass_flow", 1.0),
    "t/h": ("mass_flow", 1e3),
    "g/s": ("mass_flow", 3.6),
    "kg/s": ("mass_flow", 3600.0),
    # Pressure (base: Pa)
    "Pa": ("pressure", 1.0),
    "kPa": ("pressure", 1e3),
    "MPa": ("pressure", 1e6),
    "bar": ("pressure", 1e5),
}


def _normalize_unit(unit: Optional[str]) -> str:
    """Normalize whitespace in an engineering unit symbol while strictly preserving SI case (#554)."""
    if unit is None:
        return ""
    return " ".join(str(unit).strip().split())


def _parse_actual_range(raw: Any, *, field_label: str) -> Optional[tuple[float, float]]:
    """Parse optional `[low, high]` physical range for `actual` readback (e.g. `[0, 100]` %)."""
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
        raise ValueError(f"{field_label} must be a 2-element [low, high] sequence, got {raw!r}")
    lo_raw, hi_raw = raw[0], raw[1]
    if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
        raise ValueError(f"{field_label} bounds must be numeric, got {raw!r}")
    lo_f, hi_f = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f < hi_f):
        raise ValueError(f"{field_label} requires finite low < high, got {raw!r}")
    return (lo_f, hi_f)


def _resolve_actual_gap_compatibility(
    mv_kind: str,
    actual_source: str,
    mv_unit: Optional[str],
    actual_unit: Optional[str],
) -> tuple[bool, Optional[str], Optional[float]]:
    """Check whether `applied - actual` is physically commensurable and return linear conversion scale (#554/#558).

    Returns `(gap_subtractable, gap_reason, actual_to_cmd_scale)`:
      1. `none_unobserved` has no primary readback (`False, 'actual_unobserved', None`).
      2. `actual_source == 'valve_position'` on `kind == 'pid_sp'` is a secondary final-element position
         (e.g. `%`) while the command is an inner-loop setpoint -> NEVER subtractable!
      3. Preserves EXACT SI symbol case (whitespace-normalized ONLY, NEVER `.lower()`):
         - Exact match (`u_act == u_cmd`) or unspecified unit -> `(True, None, 1.0)`.
         - Distinct exact-case symbols in `_SI_LINEAR_UNITS` sharing the same physical dimension
           (e.g. `mW` -> `MW` scale `1e-9`, `kW` -> `MW` scale `1e-3`, `kg/h` -> `t/h` scale `1e-3`)
           -> `(True, None, a_factor / c_factor)`.
         - Any other pair (cross-dimension, affine temperature mismatch, or non-standard/wrong-case
           symbol like `"mw"`) -> `(False, 'incompatible_units_or_secondary_actuator', None)`.
    """
    if actual_source == "none_unobserved":
        return False, "actual_unobserved", None
    if mv_kind == "pid_sp" and actual_source == "valve_position":
        return False, "incompatible_units_or_secondary_actuator", None
    u_cmd = _normalize_unit(mv_unit)
    u_act = _normalize_unit(actual_unit)
    if not u_act or not u_cmd or u_act == u_cmd:
        return True, None, 1.0
    c_info = _SI_LINEAR_UNITS.get(u_cmd)
    a_info = _SI_LINEAR_UNITS.get(u_act)
    if c_info is not None and a_info is not None and c_info[0] == a_info[0]:
        return True, None, float(a_info[1] / c_info[1])
    return False, "incompatible_units_or_secondary_actuator", None


def _check_actual_gap_compatibility(
    mv_kind: str,
    actual_source: str,
    mv_unit: Optional[str],
    actual_unit: Optional[str],
) -> tuple[bool, Optional[str]]:
    """Boolean compatibility wrapper around `_resolve_actual_gap_compatibility`."""
    ok, reason, _ = _resolve_actual_gap_compatibility(mv_kind, actual_source, mv_unit, actual_unit)
    return ok, reason


def _resolve_mv_port_capability(mv_id: str, ms: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve canonical per-MV feedback source & independent capability declaration (#554)."""
    kind = str(ms["kind"])
    has_actual_cfg = bool(ms.get("actual"))
    actual_unit_raw = ms.get("actual_unit")
    if actual_unit_raw is None:
        actual_unit: Optional[str] = None
    elif isinstance(actual_unit_raw, str):
        actual_unit = actual_unit_raw.strip() or None
    else:
        raise ValueError(f"mv.{mv_id}.actual_unit must be a string or None, got {actual_unit_raw!r}")
    actual_range = _parse_actual_range(ms.get("actual_range"), field_label=f"mv.{mv_id}.actual_range")
    inner_pv_sig, _ = _extract_signal_ref(
        ms.get("inner_pv_signal"), 1.0, field_label=f"mv.{mv_id}.inner_pv_signal"
    )
    pid_out_sig, _ = _extract_signal_ref(
        ms.get("pid_output_signal"), 1.0, field_label=f"mv.{mv_id}.pid_output_signal"
    )
    sp_rb_sig, _ = _extract_signal_ref(
        ms.get("sp_readback_signal"), 1.0, field_label=f"mv.{mv_id}.sp_readback_signal"
    )
    has_sp_rb_cfg = bool(ms.get("sp_readback") or sp_rb_sig)
    has_pid_out_cfg = bool(ms.get("pid_output") or pid_out_sig)

    explicit_raw = ms.get("actual_source")
    explicit_actual_source: Optional[str] = None
    if explicit_raw is not None:
        explicit_actual_source = validate_actual_source(
            str(explicit_raw), context=f"mv.{mv_id}.actual_source"
        )
        if kind == "direct" and explicit_actual_source == "inner_loop_pv":
            raise ValueError(
                f"mv.{mv_id}: kind='direct' cannot declare actual_source='inner_loop_pv'"
            )
        declared_actual_source = explicit_actual_source
    elif kind == "direct":
        if has_actual_cfg:
            declared_actual_source = "valve_position"
        elif has_sp_rb_cfg:
            declared_actual_source = "setpoint_channel_readback"
        else:
            declared_actual_source = "none_unobserved"
    else:  # kind == "pid_sp"
        if inner_pv_sig or has_actual_cfg:
            declared_actual_source = "inner_loop_pv"
        elif has_sp_rb_cfg:
            declared_actual_source = "setpoint_channel_readback"
        else:
            declared_actual_source = "none_unobserved"

    has_inner_pv = bool(
        kind == "pid_sp" and (declared_actual_source == "inner_loop_pv" or inner_pv_sig is not None)
    )
    has_valve_readback = bool(declared_actual_source == "valve_position")
    has_sp_readback = bool(declared_actual_source == "setpoint_channel_readback" or has_sp_rb_cfg)
    gap_subtractable, gap_compat_reason, act_scale = _resolve_actual_gap_compatibility(
        kind, declared_actual_source, ms.get("unit"), actual_unit
    )
    return dict(
        kind=kind,
        actual_source=declared_actual_source,
        explicit_actual_source=explicit_actual_source,
        actual_unit=actual_unit,
        actual_range=actual_range,
        gap_subtractable=gap_subtractable,
        gap_reason=gap_compat_reason,
        actual_to_cmd_scale=act_scale,
        has_inner_pv=has_inner_pv,
        has_pid_output=has_pid_out_cfg,
        has_valve_readback=has_valve_readback,
        has_sp_readback=has_sp_readback,
        inner_pv_signal=inner_pv_sig,
        pid_output_signal=pid_out_sig,
        sp_readback_signal=sp_rb_sig,
    )


def compute_v1_available_travel(
    base: float,
    *,
    low: Optional[float],
    high: Optional[float],
    max_step: Any = None,
    max_rate: Any = None,
    elapsed_s: float,
    allow_down: bool = True,
    allow_up: bool = True,
) -> tuple[float, float]:
    """Compute exact `aio.control/v1` directional available travel `(down_avail, up_avail)`.

    For each direction, takes the minimum of:
      - distance to configured operating limit (`low` / `high`),
      - directional `max_step`,
      - directional `max_rate * elapsed_s` (where `elapsed_s = min(dt_real, period_s)`),
    omitting any unconfigured limit and setting blocked directions to exact `0.0`.

    Dynamic limit tightening compliance (#554):
      - If `low > high` (limit conflict), returns `(0.0, 0.0)`.
      - If `base > high` (e.g. upper limit tightened below current base), moving UP is blocked
        (`up_avail = 0.0`) while moving DOWN strictly toward `[low, high]` remains permitted
        up to `min(base - low, max_step.down, max_rate.down * elapsed_s)`.
      - Symmetrically, if `base < low`, moving DOWN is blocked (`down_avail = 0.0`) while
        moving UP strictly toward `[low, high]` remains permitted.
    """
    if not (math.isfinite(base) and math.isfinite(elapsed_s) and elapsed_s >= 0.0):
        return 0.0, 0.0
    if low is not None and high is not None and low > high + 1e-9:
        return 0.0, 0.0

    eff_allow_down = bool(allow_down)
    eff_allow_up = bool(allow_up)
    if high is not None and base > high + 1e-9:
        eff_allow_up = False
    if low is not None and base < low - 1e-9:
        eff_allow_down = False

    step_dn, step_up = _parse_dir_limit(max_step)
    rate_dn, rate_up = _parse_dir_limit(max_rate)

    dn_terms: list[float] = []
    if low is not None:
        dn_terms.append(max(0.0, base - low))
    if step_dn is not None:
        dn_terms.append(step_dn)
    if rate_dn is not None:
        dn_terms.append(rate_dn * elapsed_s)

    up_terms: list[float] = []
    if high is not None:
        up_terms.append(max(0.0, high - base))
    if step_up is not None:
        up_terms.append(step_up)
    if rate_up is not None:
        up_terms.append(rate_up * elapsed_s)

    down_avail = (min(dn_terms) if dn_terms else 0.0) if eff_allow_down else 0.0
    up_avail = (min(up_terms) if up_terms else 0.0) if eff_allow_up else 0.0
    return max(0.0, down_avail), max(0.0, up_avail)


def apply_v1_move(
    base: float,
    move: float,
    *,
    down_avail: float,
    up_avail: float,
    low: Optional[float] = None,
    high: Optional[float] = None,
    resolution: Optional[float] = None,
) -> tuple[float, float, Optional[str]]:
    """Apply `move in [-1, 1]` under exact `aio.control/v1` quantization & directional travel rules.

    Returns `(proposed, delta, reason)` where `proposed` is the furthest legal grid point in the
    requested direction not exceeding `delta_raw = max(move, 0)*up_avail - max(-move, 0)*down_avail`.
    """
    if not (math.isfinite(base) and math.isfinite(move) and -1.0 - 1e-12 <= move <= 1.0 + 1e-12):
        raise ValueError(f"Invalid base={base!r} or move={move!r}")
    mv = max(-1.0, min(1.0, float(move)))
    delta_raw = max(mv, 0.0) * float(up_avail) - max(-mv, 0.0) * float(down_avail)
    target_val = base + delta_raw

    # Effective envelope allowing strictly corrective recovery toward `[low, high]` when `base`
    # starts outside newly tightened limits while preventing any move further out of bounds.
    eff_low_chk = min(float(low), base) if low is not None else None
    eff_high_chk = max(float(high), base) if high is not None else None

    if resolution is not None:
        res = float(resolution)
        if not math.isfinite(res) or res <= 0.0:
            raise ValueError(f"resolution must be finite > 0, got {resolution!r}")
        origin = float(low) if low is not None else 0.0
        # Furthest legal grid point in target direction NOT exceeding |delta_raw| from base.
        eps = 1e-10 * max(1.0, abs(base), res)
        if delta_raw > 0.0:
            hi_bound = base + delta_raw
            if high is not None and base <= float(high) + eps:
                hi_bound = min(hi_bound, float(high))
            idx = math.floor((hi_bound - origin + eps) / res)
            cand = origin + idx * res
            if cand < base - eps:
                cand = base
        elif delta_raw < 0.0:
            lo_bound = base + delta_raw
            if low is not None and base >= float(low) - eps:
                lo_bound = max(lo_bound, float(low))
            idx = math.ceil((lo_bound - origin - eps) / res)
            cand = origin + idx * res
            if cand > base + eps:
                cand = base
        else:
            cand = base
        # Check operating limits (preserving strictly corrective recovery moves toward `[low, high]`).
        if eff_low_chk is not None and cand < eff_low_chk - eps:
            cand = base
        if eff_high_chk is not None and cand > eff_high_chk + eps:
            cand = base
        proposed = round(cand, 10)
    else:
        proposed = round(target_val, 10)

    delta = round(proposed - base, 10)
    reason: Optional[str] = None
    if abs(delta) <= 1e-12 and abs(mv) > 1e-12:
        if (mv > 0.0 and up_avail <= 1e-12) or (mv < 0.0 and down_avail <= 1e-12):
            reason = "blocked_by_limit_or_travel"
        elif resolution is not None:
            reason = "quantized_to_zero"
    return proposed, delta, reason


def legacy_m4_action_to_v1_move(
    channel: Channel,
    applied_base: float,
    raw_action: float,
    *,
    elapsed_s: float,
    low: Optional[float] = None,
    high: Optional[float] = None,
    max_rate: Any = None,
    max_step: Any = None,
    allow_down: bool = True,
    allow_up: bool = True,
) -> dict[str, Any]:
    """Exact migration adapter from legacy M.4 `bounded()` action to `aio.control/v1` move (#554).

    Example verified against Issue #554:
      applied=79.6, hi=80.0, max_step=2.0, raw_action=+0.5:
      legacy bounded() yields proposed=80.0 (delta=+0.4), available up_travel=min(0.4, 2.0)=0.4,
      so v1 exported `move = +0.4 / 0.4 = +1.0` (NOT naive +0.5 which would yield 79.8!).
    Zero travel never divides by zero, `quantum <= 0` maps cleanly to `resolution=None`, and
    out-of-limits bases under tightened limits allow strictly corrective recovery toward `[low, high]`.
    """
    if not (math.isfinite(applied_base) and math.isfinite(raw_action)):
        return dict(status="unavailable", base=None, move=None, delta=None, proposed=None, reason="non_finite_input")

    eff_lo = float(channel.lo) if low is None else float(low)
    eff_hi = float(channel.hi) if high is None else float(high)
    if eff_lo > eff_hi + 1e-9:
        return dict(status="unavailable", base=None, move=None, delta=None, proposed=None, reason="limit_conflict")

    step_spec = channel.step if max_step is None else max_step
    down_avail, up_avail = compute_v1_available_travel(
        applied_base,
        low=eff_lo,
        high=eff_hi,
        max_step=step_spec,
        max_rate=max_rate,
        elapsed_s=elapsed_s,
        allow_down=allow_down,
        allow_up=allow_up,
    )
    out_of_limits = applied_base < eff_lo - 1e-9 or applied_base > eff_hi + 1e-9
    if out_of_limits and down_avail <= 1e-12 and up_avail <= 1e-12:
        return dict(status="unavailable", base=None, move=None, delta=None, proposed=None, reason="base_out_of_limits")
    if down_avail <= 1e-12 and up_avail <= 1e-12:
        return dict(
            status="hold",
            base=round(applied_base, 10),
            move=0.0,
            delta=0.0,
            proposed=round(applied_base, 10),
            reason="zero_available_travel",
        )

    res_eff: Optional[float] = (
        None if (channel.quantum is None or float(channel.quantum) <= 0.0) else float(channel.quantum)
    )
    if out_of_limits:
        # Strictly corrective recovery move toward `[eff_lo, eff_hi]`; any request pushing further
        # out of bounds is clamped to 0.0 by `down_avail`/`up_avail`.
        a_clip = max(-1.0, min(1.0, float(raw_action)))
        raw_delta = a_clip * float(channel.step)
    else:
        # Reconstruct the legacy model's feasible engineering proposal via `legacy_bounded`.
        ch_use = (
            channel
            if (math.isclose(eff_lo, channel.lo, abs_tol=1e-12) and math.isclose(eff_hi, channel.hi, abs_tol=1e-12))
            else Channel(
                name=channel.name,
                role=channel.role,
                units=channel.units or "eu",
                lo=eff_lo,
                hi=eff_hi,
                step=channel.step,
                quantum=0.0 if res_eff is None else res_eff,
                seconds_stale=channel.seconds_stale,
            )
        )
        legacy_prop = legacy_bounded(ch_use, applied_base, raw_action)
        if legacy_prop is None:
            return dict(
                status="unavailable",
                base=round(applied_base, 10),
                move=None,
                delta=None,
                proposed=None,
                reason="unsupported_quantization_or_off_grid",
            )
        raw_delta = legacy_prop - applied_base

    # Clamp reconstructed delta within directional v1 available travel (respecting max_rate & dir step).
    eff_delta = max(-down_avail, min(up_avail, raw_delta))
    if eff_delta > 1e-12:
        v1_move = max(-1.0, min(1.0, eff_delta / up_avail)) if up_avail > 1e-12 else 0.0
    elif eff_delta < -1e-12:
        v1_move = -max(0.0, min(1.0, (-eff_delta) / down_avail)) if down_avail > 1e-12 else 0.0
    else:
        v1_move = 0.0

    proposed, delta, q_reason = apply_v1_move(
        applied_base,
        v1_move,
        down_avail=down_avail,
        up_avail=up_avail,
        low=eff_lo,
        high=eff_hi,
        resolution=res_eff,
    )
    if abs(delta) <= 1e-12:
        if q_reason is None and abs(raw_action) > 1e-12:
            if (raw_action > 0.0 and up_avail <= 1e-12) or (raw_action < 0.0 and down_avail <= 1e-12):
                q_reason = "blocked_by_limit_or_travel"
        return dict(
            status="hold",
            base=round(applied_base, 10),
            move=0.0,
            delta=0.0,
            proposed=round(applied_base, 10),
            reason=q_reason or "active_hold",
        )
    # Recompute exact v1 move matching quantized delta / directional travel.
    exact_move = (delta / up_avail) if delta > 0.0 else (delta / down_avail)
    exact_move = round(max(-1.0, min(1.0, exact_move)), 8)
    return dict(
        status="suggest",
        base=round(applied_base, 10),
        move=exact_move,
        delta=delta,
        proposed=proposed,
        reason=None,
    )


@dataclass(frozen=True)
class ControlV1Capabilities:
    """Explicit model-package capability & input-contract declaration required by Issue #554."""

    interface_version: str = INTERFACE_VERSION
    adapter_version: str = ADAPTER_VERSION
    input_transform_version: str = OBS_CONTRACT_VERSION
    cv_coord_rule: str = CV_COORD_RULE
    mv_coord_rule: str = MV_COORD_RULE
    mv_mode_encoding: str = "unified_active_1.0"
    window: int = 128
    max_archive_k: int = 1
    refresh_every: int = 8
    fast: int = 5
    rel_cv_encode: bool = False
    spec_dim: int = F_SPEC
    prev_req_semantics: str = PREV_REQ_SEMANTICS
    req_sources: tuple[str, ...] = REQ_SOURCES
    backfill_grid_rule: str = BACKFILL_GRID_RULE
    supports_dynamic_cv_limits: bool = True
    use_archive_after_warmup: bool = True
    ack_verification_modes: tuple[str, ...] = ACK_VERIFICATION_MODES
    actual_sources_supported: tuple[str, ...] = ACTUAL_SOURCES
    port_capabilities: dict[str, dict[str, Any]] = field(default_factory=dict, hash=False)
    modes_supported: tuple[str, ...] = ("replay", "shadow", "advisory")
    read_only_modes: tuple[str, ...] = ("replay", "shadow")
    advisory_modes: tuple[str, ...] = ("advisory",)
    used_by_policy: tuple[str, ...] = (
        "cv.pv",
        "cv.target",
        "cv.zone",
        "cv.limits",
        "cv.tolerance",
        "cv.priority",
        "dv.pv",
        "mv.applied",
        "mv.actual",
        "mv.limits",
        "mv.max_step",
        "links.direction",
        "links.connected",
    )
    handled_by_adapter: tuple[str, ...] = (
        "mv.kind",
        "mv.command",
        "mv.write_address",
        "mv.actual_source",
        "mv.actual_unit",
        "mv.actual_range",
        "mv.inner_pv_signal",
        "mv.sp_readback",
        "mv.sp_readback_signal",
        "mv.sent",
        "mv.ack",
        "mv.mode",
        "mv.write_allowed",
        "mv.max_rate",
        "mv.resolution",
        "mv.zero_delta_policy",
        "mv.period_ticks",
        "mv.delay_ticks",
        "mv.in_flight_policy",
        "mv.ack_timeout_s",
        "cv.limits",
        "cv.max_age_s",
        "dv.max_age_s",
        "period_s",
        "ttl_s",
        "causal_timestamps",
        "same_tick_idempotency",
    )
    telemetry_only: tuple[str, ...] = (
        "mv.pid_output",
        "mv.pid_output_signal",
        "mv.drive_limits",
        "links.source",
        "links.measured_at",
        "links.known_at",
    )
    ignored_optional: tuple[str, ...] = (
        "links.delay_s",
        "links.gain",
        "links.response",
    )
    unsupported_critical: tuple[str, ...] = (
        "economic_price",
        "commercial_work_order",
        "nonlinear_cross_mv_equality_constraint",
    )

    @classmethod
    def from_contract(
        cls,
        contract: ObsContract,
        *,
        port_capabilities: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> ControlV1Capabilities:
        pcaps = (
            {str(k): dict(v) for k, v in port_capabilities.items()}
            if port_capabilities is not None
            else {}
        )
        return cls(
            input_transform_version=contract.version,
            cv_coord_rule=contract.cv_coord_rule,
            mv_coord_rule=contract.mv_coord_rule,
            mv_mode_encoding=contract.mv_mode_encoding,
            window=contract.window,
            max_archive_k=contract.max_archive_k,
            refresh_every=contract.refresh_every,
            fast=contract.fast,
            rel_cv_encode=contract.rel_cv_encode,
            spec_dim=contract.spec_dim,
            prev_req_semantics=contract.prev_req_semantics,
            supports_dynamic_cv_limits=contract.supports_dynamic_cv_limits,
            use_archive_after_warmup=contract.use_archive_after_warmup,
            port_capabilities=pcaps,
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(
            interface_version=self.interface_version,
            adapter_version=self.adapter_version,
            input_transform_version=self.input_transform_version,
            cv_coord_rule=self.cv_coord_rule,
            mv_coord_rule=self.mv_coord_rule,
            mv_mode_encoding=self.mv_mode_encoding,
            window=self.window,
            max_archive_k=self.max_archive_k,
            refresh_every=self.refresh_every,
            fast=self.fast,
            rel_cv_encode=self.rel_cv_encode,
            spec_dim=self.spec_dim,
            prev_req_semantics=self.prev_req_semantics,
            req_sources=list(self.req_sources),
            backfill_grid_rule=self.backfill_grid_rule,
            supports_dynamic_cv_limits=self.supports_dynamic_cv_limits,
            use_archive_after_warmup=self.use_archive_after_warmup,
            ack_verification_modes=list(self.ack_verification_modes),
            actual_sources_supported=list(self.actual_sources_supported),
            port_capabilities={k: dict(v) for k, v in self.port_capabilities.items()},
            obs_contract=ObsContract(
                version=self.input_transform_version,
                cv_coord_rule=self.cv_coord_rule,
                mv_coord_rule=self.mv_coord_rule,
                mv_mode_encoding=self.mv_mode_encoding,
                window=self.window,
                max_archive_k=self.max_archive_k,
                refresh_every=self.refresh_every,
                fast=self.fast,
                rel_cv_encode=self.rel_cv_encode,
                spec_dim=self.spec_dim,
                prev_req_semantics=self.prev_req_semantics,
                supports_dynamic_cv_limits=self.supports_dynamic_cv_limits,
                use_archive_after_warmup=self.use_archive_after_warmup,
            ).to_dict(),
            modes_supported=list(self.modes_supported),
            read_only_modes=list(self.read_only_modes),
            advisory_modes=list(self.advisory_modes),
            used_by_policy=list(self.used_by_policy),
            handled_by_adapter=list(self.handled_by_adapter),
            telemetry_only=list(self.telemetry_only),
            ignored_optional=list(self.ignored_optional),
            unsupported_critical=list(self.unsupported_critical),
        )

    def __call__(self) -> dict[str, Any]:
        """Allow calling `session.capabilities()` directly as a method while keeping attribute access."""
        return self.to_dict()


@dataclass
class _LatestSignal:
    value: Any
    sampled_at: datetime
    available_at: datetime
    quality: str
    sequence: int
    order_idx: int
    request_id: Optional[str] = None


class ControlV1Session:
    """Stateful, site-isolated `aio.control/v1` session wrapping any M.4 `DirectPolicy` / callable.

    Enforces:
      - strict point-table validation & rejection of unsupported critical constraints,
      - append-only causal event ingestion (`sampled_at <= available_at <= as_of`, `sequence` tie-break),
      - unified mixed-loop (`pid_sp` + `direct`) handling with separate `command`/`applied`/`actual`/`pid_output`,
      - same-tick idempotency (retrying the same `as_of` never advances state or re-spends travel),
      - exact `aio.control/v1` move/delta/proposed/reason/valid_until output contract.
    """

    def __init__(
        self,
        point_table: Mapping[str, Any],
        *,
        policy: Any = None,
        model_name_str: str = "aio-m4-direct",
        decision_mode: str = "shadow",
        allow_independent_mv: bool = True,
        policy_output_kind: Optional[str] = None,
        deadband: Optional[float] = None,
        obs_contract: Optional[Union[ObsContract, Mapping[str, Any]]] = None,
        use_archive: Optional[bool] = None,
        refresh_every: Optional[int] = None,
        request_state_unify_history: bool = True,
        request_state_unify_dispatch: bool = True,
    ) -> None:
        if str(point_table.get("version", "")) != INTERFACE_VERSION:
            raise ValueError(
                f"Unsupported point_table version={point_table.get('version')!r}; expected {INTERFACE_VERSION!r}"
            )
        if decision_mode not in ("replay", "shadow", "advisory"):
            raise ValueError(f"Unsupported decision_mode={decision_mode!r}")

        # Reject unsupported or unknown critical point_table keys explicitly (never silently ignore, #554).
        unknown_top = sorted(set(point_table.keys()) - _ALLOWED_TOP_KEYS)
        if unknown_top:
            raise ValueError(
                f"Unsupported critical point_table field(s) {unknown_top!r} rejected by {ADAPTER_VERSION}"
            )
        for sec_name, allowed_keys in (("cv", _ALLOWED_CV_KEYS), ("dv", _ALLOWED_DV_KEYS), ("mv", _ALLOWED_MV_KEYS)):
            sec = point_table.get(sec_name) or {}
            if not isinstance(sec, Mapping):
                raise ValueError(f"point_table[{sec_name!r}] must be a mapping")
            for ch_id, ch_spec in sec.items():
                if not isinstance(ch_spec, Mapping):
                    raise ValueError(f"point_table[{sec_name!r}][{ch_id!r}] must be a mapping")
                unknown_ch = sorted(set(ch_spec.keys()) - allowed_keys)
                if unknown_ch:
                    raise ValueError(
                        f"Unsupported critical field(s) {sec_name}.{ch_id}.{unknown_ch!r} rejected by {ADAPTER_VERSION}"
                    )

        self.site_id = str(point_table["id"])
        self.revision = str(point_table["revision"])
        self.period_s = float(point_table["period_s"])
        self.default_max_age_s = float(point_table["max_age_s"])
        self.ttl_s = float(point_table.get("ttl_s", self.period_s))
        if self.period_s <= 0.0 or self.default_max_age_s <= 0.0 or self.ttl_s <= 0.0:
            raise ValueError("period_s, max_age_s, and ttl_s must be > 0")

        self.point_table = dict(point_table)
        self.cv_specs: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (point_table.get("cv") or {}).items() if v.get("enabled", True)
        }
        self.dv_specs: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (point_table.get("dv") or {}).items() if v.get("enabled", True)
        }
        self.mv_specs: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (point_table.get("mv") or {}).items() if v.get("enabled", True)
        }
        if not self.cv_specs or not self.mv_specs:
            raise ValueError("point_table must define at least one enabled CV and one enabled MV")
        # Validate CV limits vs static target/zone upfront — never silently ignore conflicting limits (#554).
        for cv_id, cv_s in self.cv_specs.items():
            lims = cv_s.get("limits")
            if lims is not None:
                c_lo = None if lims.get("low") is None else float(lims["low"])
                c_hi = None if lims.get("high") is None else float(lims["high"])
                if c_lo is not None and c_hi is not None and c_lo >= c_hi:
                    raise ValueError(f"cv.{cv_id}.limits invalid: low ({c_lo}) >= high ({c_hi})")
                st_tgt = cv_s.get("target")
                if isinstance(st_tgt, (int, float)) and not isinstance(st_tgt, bool):
                    tf = float(st_tgt)
                    if (c_lo is not None and tf < c_lo - 1e-9) or (c_hi is not None and tf > c_hi + 1e-9):
                        raise ValueError(
                            f"cv.{cv_id}.target ({tf}) conflicts with cv.{cv_id}.limits ({lims})"
                        )
                st_zone = cv_s.get("zone")
                if isinstance(st_zone, Mapping):
                    z_lo = None if st_zone.get("low") is None else float(st_zone["low"])
                    z_hi = None if st_zone.get("high") is None else float(st_zone["high"])
                    if z_lo is not None and z_hi is not None and z_lo > z_hi:
                        raise ValueError(f"cv.{cv_id}.zone invalid: low ({z_lo}) > high ({z_hi})")
                    if (
                        (c_lo is not None and z_lo is not None and z_lo < c_lo - 1e-9)
                        or (c_hi is not None and z_hi is not None and z_hi > c_hi + 1e-9)
                        or (c_hi is not None and z_lo is not None and z_lo > c_hi + 1e-9)
                        or (c_lo is not None and z_hi is not None and z_hi < c_lo - 1e-9)
                    ):
                        raise ValueError(
                            f"cv.{cv_id}.zone ({st_zone}) conflicts with cv.{cv_id}.limits ({lims})"
                        )
        self._mv_port_caps: dict[str, dict[str, Any]] = {}
        for mv_id, mv_s in self.mv_specs.items():
            if mv_s.get("kind") not in ("pid_sp", "direct"):
                raise ValueError(f"mv.{mv_id}.kind must be 'pid_sp' or 'direct', got {mv_s.get('kind')!r}")
            cmd_addr = mv_s.get("command")
            w_addr = mv_s.get("write_address")
            if cmd_addr and w_addr and str(cmd_addr) != str(w_addr):
                raise ValueError(
                    f"mv.{mv_id}: conflicting command={cmd_addr!r} and write_address={w_addr!r}"
                )
            eff_write_addr = cmd_addr if cmd_addr else w_addr
            if decision_mode == "advisory" and not eff_write_addr:
                raise ValueError(f"mv.{mv_id}.command write address is required in advisory mode")
            zdp_raw = mv_s.get("zero_delta_policy")
            if zdp_raw is not None and str(zdp_raw) not in ("no_send", "hold_last_sent", "resend_effective"):
                raise ValueError(f"mv.{mv_id}.zero_delta_policy invalid: {zdp_raw!r}")
            per_raw = mv_s.get("period_ticks")
            if per_raw is not None and (isinstance(per_raw, bool) or int(per_raw) < 1):
                raise ValueError(f"mv.{mv_id}.period_ticks must be an integer >= 1, got {per_raw!r}")
            del_raw = mv_s.get("delay_ticks")
            if del_raw is not None and (isinstance(del_raw, bool) or int(del_raw) < 0):
                raise ValueError(f"mv.{mv_id}.delay_ticks must be an integer >= 0, got {del_raw!r}")
            ifp_raw = mv_s.get("in_flight_policy")
            if ifp_raw is not None and str(ifp_raw) not in _IN_FLIGHT_POLICIES:
                raise ValueError(
                    f"mv.{mv_id}.in_flight_policy must be one of {sorted(_IN_FLIGHT_POLICIES)}, got {ifp_raw!r}"
                )
            ato_raw = mv_s.get("ack_timeout_s")
            if ato_raw is not None:
                if isinstance(ato_raw, bool):
                    raise ValueError(f"mv.{mv_id}.ack_timeout_s must be finite >= 0, got {ato_raw!r}")
                ato_f = float(ato_raw)
                if not (math.isfinite(ato_f) and ato_f >= 0.0):
                    raise ValueError(f"mv.{mv_id}.ack_timeout_s must be finite >= 0, got {ato_raw!r}")
            dl_raw = mv_s.get("drive_limits")
            if dl_raw is not None:
                if not isinstance(dl_raw, Mapping):
                    raise ValueError(f"mv.{mv_id}.drive_limits must be a mapping, got {dl_raw!r}")
                for req_dl in ("lo", "hi", "max_delta", "unit"):
                    if req_dl not in dl_raw:
                        raise ValueError(f"mv.{mv_id}.drive_limits missing required key {req_dl!r}")
                d_lo_v = float(dl_raw["lo"])
                d_hi_v = float(dl_raw["hi"])
                d_md_v = float(dl_raw["max_delta"])
                if not (math.isfinite(d_lo_v) and math.isfinite(d_hi_v) and d_lo_v <= d_hi_v and math.isfinite(d_md_v) and d_md_v > 0.0):
                    raise ValueError(f"mv.{mv_id}.drive_limits contains invalid numeric bounds: {dl_raw!r}")
            self._mv_port_caps[mv_id] = _resolve_mv_port_capability(mv_id, mv_s)

        self.links_raw: list[dict[str, Any]] = [dict(x) for x in (point_table.get("links") or ())]
        self.policy = policy
        self.model_name = str(model_name_str)
        self.decision_mode = str(decision_mode)
        self.allow_independent_mv = bool(allow_independent_mv)
        self.request_state_unify_history = bool(request_state_unify_history)
        self.request_state_unify_dispatch = bool(request_state_unify_dispatch)
        if policy_output_kind is None:
            self.policy_output_kind = "m4_latent" if isinstance(policy, torch.nn.Module) else "v1_move"
        elif policy_output_kind in ("m4_latent", "v1_move"):
            self.policy_output_kind = str(policy_output_kind)
        else:
            raise ValueError(f"Unsupported policy_output_kind={policy_output_kind!r}")
        if deadband is not None:
            self.deadband = float(deadband)
        elif hasattr(policy, "cfg") and hasattr(policy.cfg, "deadband"):
            self.deadband = float(policy.cfg.deadband)
        else:
            self.deadband = 0.10

        policy_cfg = policy.cfg if (policy is not None and hasattr(policy, "cfg")) else None
        contract = parse_obs_contract(obs_contract, policy_cfg)
        if use_archive is not None:
            contract = replace(contract, use_archive_after_warmup=bool(use_archive))
        if refresh_every is not None:
            contract = replace(contract, refresh_every=int(refresh_every))
        self.obs_contract: ObsContract = contract
        public_port_caps = {
            mid: {
                "kind": cap["kind"],
                "actual_source": cap["actual_source"],
                "actual_unit": cap["actual_unit"],
                "actual_range": list(cap["actual_range"]) if cap["actual_range"] is not None else None,
                "gap_subtractable": cap["gap_subtractable"],
                "gap_reason": cap["gap_reason"],
                "actual_to_cmd_scale": cap["actual_to_cmd_scale"],
                "has_inner_pv": cap["has_inner_pv"],
                "has_pid_output": cap["has_pid_output"],
                "has_valve_readback": cap["has_valve_readback"],
                "has_sp_readback": cap["has_sp_readback"],
                "inner_pv_signal": cap["inner_pv_signal"],
                "pid_output_signal": cap["pid_output_signal"],
                "sp_readback_signal": cap["sp_readback_signal"],
            }
            for mid, cap in self._mv_port_caps.items()
        }
        self.capabilities = ControlV1Capabilities.from_contract(
            self.obs_contract, port_capabilities=public_port_caps
        )

        self._ctx_engine: Optional[M4CausalContextEngine] = (
            M4CausalContextEngine(policy, self.obs_contract)
            if isinstance(policy, DirectPolicy)
            or (
                isinstance(policy, torch.nn.Module)
                and hasattr(policy, "context")
                and hasattr(policy, "act")
                and hasattr(policy, "archive_edges")
            )
            else None
        )

        self._cv_ids: tuple[str, ...] = tuple(self.cv_specs.keys())
        self._dv_ids: tuple[str, ...] = tuple(self.dv_specs.keys())
        self._mv_ids: tuple[str, ...] = tuple(self.mv_specs.keys())

        # Internal site-isolated causal event log & fixed-initial-frame coordinate state
        self._events: list[tuple[str, _LatestSignal]] = []
        self._mv_transport_events: dict[str, list[tuple[str, _LatestSignal]]] = {}
        self._mv_id_set: frozenset[str] = frozenset(self._mv_ids)
        self._event_counter: int = 0
        self._history_rows: list[list[list[float]]] = []
        self._history_timestamps: list[datetime] = []
        self._registered_decision_timestamps: list[datetime] = []
        self._cv_frames: dict[str, tuple[float, float]] = {}
        self._mv_frames: dict[str, tuple[float, float]] = {}
        self._prev_as_of: Optional[datetime] = None
        self._prev_applied: dict[str, float] = {}
        self._last_advisory_move: dict[str, float] = {}
        self._last_advisory_model_action: dict[str, float] = {}
        self._last_advisory_proposed: dict[str, float] = {}
        self._last_advisory_decision_id: dict[str, str] = {}
        self._last_advisory_status: dict[str, str] = {}
        self._sent_req_timestamps: dict[str, dict[str, datetime]] = {}
        self._last_write_allowed: dict[str, bool] = {}
        self._last_write_regrant_at: dict[str, datetime] = {}
        self._last_infer_meta: Optional[dict[str, Any]] = None
        self._last_spec_enc: Optional[list[list[float]]] = None
        self._last_mv_states: dict[str, dict[str, Any]] = {}
        self._cached_decisions: dict[datetime, dict[str, Any]] = {}
        self._decision_seq: int = 0

        # Build canonical M.4 Channels for normalized tensor encoding and legacy migration parity.
        self._mv_channels: dict[str, Channel] = {}
        for mv_id, mv_s in self.mv_specs.items():
            lims = mv_s.get("limits") or {}
            rng = mv_s.get("range", [0.0, 100.0])
            lo = float(lims["low"]) if lims.get("low") is not None else float(rng[0])
            hi = float(lims["high"]) if lims.get("high") is not None else float(rng[1])
            step_dn, step_up = _parse_dir_limit(mv_s.get("max_step"))
            nom_step = max(step_dn or 0.0, step_up or 0.0)
            if nom_step <= 0.0:
                rate_dn, rate_up = _parse_dir_limit(mv_s.get("max_rate"))
                nom_rate = max(rate_dn or 0.0, rate_up or 0.0)
                nom_step = nom_rate * self.period_s if nom_rate > 0.0 else 0.1 * max(1e-6, hi - lo)
            res_raw = mv_s.get("resolution")
            if res_raw is not None:
                res_val = float(res_raw)
                if not math.isfinite(res_val) or res_val <= 0.0:
                    raise ValueError(f"mv.{mv_id}.resolution must be None or finite > 0, got {res_raw!r}")
                quantum_val = res_val
            else:
                quantum_val = 0.0
            self._mv_channels[mv_id] = Channel(
                name=mv_id,
                role="direct" if mv_s["kind"] == "direct" else "sp",
                units=str(mv_s.get("unit", "")) or "eu",
                lo=lo,
                hi=hi,
                step=nom_step,
                quantum=quantum_val,
                seconds_stale=float(mv_s.get("max_age_s", self.default_max_age_s)),
            )

    @classmethod
    def from_checkpoint(
        cls,
        point_table: Mapping[str, Any],
        path: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        model_name_str: Optional[str] = None,
        decision_mode: str = "shadow",
        allow_independent_mv: bool = True,
        obs_contract: Optional[Union[ObsContract, Mapping[str, Any]]] = None,
        use_archive: Optional[bool] = None,
        refresh_every: Optional[int] = None,
    ) -> ControlV1Session:
        """Load an M.4 checkpoint directly into `ControlV1Session`, honoring locked `obs_contract`."""
        p = Path(path)
        net = load_m4_actor(p, device=device)
        ck_contract = obs_contract
        if ck_contract is None:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(ck, Mapping) and ck.get("obs_contract") is not None:
                ck_contract = ck["obs_contract"]
        return cls(
            point_table,
            policy=net,
            model_name_str=model_name_str or f"aio-m4-{net.cfg.size}",
            decision_mode=decision_mode,
            allow_independent_mv=allow_independent_mv,
            obs_contract=ck_contract,
            use_archive=use_archive,
            refresh_every=refresh_every,
        )

    def clear_context(self) -> None:
        """Clear runtime history, latched coordinate frames, & cached decisions while keeping site binding."""
        self._events.clear()
        self._mv_transport_events.clear()
        self._event_counter = 0
        self._history_rows.clear()
        self._history_timestamps.clear()
        self._registered_decision_timestamps.clear()
        self._cv_frames.clear()
        self._mv_frames.clear()
        self._prev_as_of = None
        self._prev_applied.clear()
        self._last_advisory_move.clear()
        self._last_advisory_model_action.clear()
        self._last_advisory_proposed.clear()
        self._last_advisory_decision_id.clear()
        self._last_advisory_status.clear()
        self._sent_req_timestamps.clear()
        self._last_write_allowed.clear()
        self._last_write_regrant_at.clear()
        self._last_infer_meta = None
        self._last_spec_enc = None
        self._last_mv_states.clear()
        self._cached_decisions.clear()
        self._decision_seq = 0
        if self._ctx_engine is not None:
            self._ctx_engine.reset()

    def register_decision_timestamps(
        self,
        timestamps: Sequence[str | datetime],
        *,
        replace: bool = False,
    ) -> None:
        """Freeze explicit historical/replay decision timestamps (`ISO 8601` / `datetime`) for exact causal backfill."""
        parsed = [parse_iso8601(ts) for ts in timestamps]
        if replace:
            self._registered_decision_timestamps = sorted(set(parsed))
        else:
            self._registered_decision_timestamps = sorted(
                set(self._registered_decision_timestamps).union(parsed)
            )

    def ingest(self, events: Sequence[Mapping[str, Any]]) -> None:
        """Append raw site events (causal filtering occurs strictly at `suggest(as_of)`)."""
        for ev in events:
            sig = str(ev["signal"])
            sampled = parse_iso8601(ev["sampled_at"])
            avail = parse_iso8601(ev["available_at"])
            if sampled > avail:
                raise ValueError(
                    f"Causal violation on signal {sig!r}: sampled_at ({ev['sampled_at']}) > available_at ({ev['available_at']})"
                )
            req_raw = ev.get("request_id") if ev.get("request_id") is not None else ev.get("decision_id")
            rec = _LatestSignal(
                value=ev["value"],
                sampled_at=sampled,
                available_at=avail,
                quality=str(ev.get("quality", "good")).lower(),
                sequence=int(ev.get("sequence", 0)),
                order_idx=self._event_counter,
                request_id=None if req_raw is None else str(req_raw),
            )
            self._event_counter += 1
            self._events.append((sig, rec))
            dot_idx = sig.rfind(".")
            if dot_idx > 0:
                mv_cand = sig[:dot_idx]
                sig_kind = sig[dot_idx + 1 :]
                if mv_cand in self._mv_id_set and sig_kind in _TRANSPORT_PHASE_ORDER:
                    self._mv_transport_events.setdefault(mv_cand, []).append((sig_kind, rec))

    def _evaluate_mv_request_state(
        self,
        mid: str,
        t_now: datetime,
        *,
        in_flight_policy: str,
        ack_timeout_s: float,
    ) -> dict[str, Any]:
        """Pure causal fold over arrived transport/authority events (`available_at <= t_now`) for MV `mid`.

        Strictly separates three orthogonal runtime facts (matching Hflash `WiringSimState` OPC UA semantics):
          1. `last_settled_age_s`: age of the most recent settled receipt (informational only; NEVER a timeout!).
          2. Active pending requests (`pending_requests`, `pending_count`, `pending_timed_out`): an active
             in-flight request times out ONLY when `(t_now - send_ts) > ack_timeout_s` or an explicit
             `"expired"` / `"timeout"` receipt settled — completely independent of sensor `cv_age`!
          3. Concurrency / confirmation policy (`ordered_pipelined`, `single_in_flight`, `unconfirmed`).
        """
        raw_evs = self._mv_transport_events.get(mid)
        pending: dict[str, datetime] = {}
        pending_targets: dict[str, Optional[float]] = {}
        latest_sent_rec: Optional[_LatestSignal] = None
        latest_sent_was_pipelined_pending = False
        latest_sent_prev_pending_target: Optional[float] = None
        last_settled_ok = True
        last_settled_timed_out = False
        last_settled_status = "none"
        last_settled_ts: Optional[datetime] = None
        cur_wa = True
        cur_mode = True
        prev_auth: Optional[bool] = None

        if raw_evs:
            vis = [
                (kind, rec)
                for kind, rec in raw_evs
                if rec.available_at <= t_now and rec.sampled_at <= t_now
            ]
            vis.sort(
                key=lambda item: (
                    item[1].available_at,
                    _TRANSPORT_PHASE_ORDER[item[0]],
                    item[1].sampled_at,
                    item[1].sequence,
                    item[1].order_idx,
                )
            )
            for kind, rec in vis:
                if kind == "sent":
                    if rec.quality == "good":
                        latest_sent_rec = rec
                        latest_sent_was_pipelined_pending = len(pending) > 0
                        latest_sent_prev_pending_target = (
                            next(reversed(pending_targets.values())) if pending_targets else None
                        )
                        sv_sent: Optional[float] = None
                        try:
                            sv_f = float(rec.value)
                            if math.isfinite(sv_f):
                                sv_sent = sv_f
                        except (TypeError, ValueError):
                            sv_sent = None
                        rkey = rec.request_id if rec.request_id is not None else f"__anon_{rec.order_idx}"
                        pending[rkey] = rec.sampled_at
                        pending_targets[rkey] = sv_sent
                elif kind == "ack":
                    if rec.request_id is not None:
                        pending.pop(rec.request_id, None)
                        pending_targets.pop(rec.request_id, None)
                    elif pending:
                        oldest_k = next(iter(pending))
                        pending.pop(oldest_k, None)
                        pending_targets.pop(oldest_k, None)
                    last_settled_ts = rec.sampled_at
                    ack_s = str(rec.value).strip().lower()
                    if rec.quality != "good":
                        last_settled_ok = False
                        last_settled_timed_out = False
                        last_settled_status = f"quality_{rec.quality}"
                    elif ack_s in ("accepted", "partial", "1", "true"):
                        last_settled_ok = True
                        last_settled_timed_out = False
                        last_settled_status = ack_s
                    elif ack_s in ("expired", "timeout", "timed_out"):
                        last_settled_ok = False
                        last_settled_timed_out = True
                        last_settled_status = ack_s
                    else:
                        last_settled_ok = False
                        last_settled_timed_out = False
                        last_settled_status = ack_s
                elif kind == "write_allowed":
                    parsed_wa = _parse_strict_bool(rec.value) if rec.quality == "good" else None
                    cur_wa = bool(parsed_wa is True)
                    cur_auth = cur_wa and cur_mode
                    if prev_auth is True and (not cur_auth):
                        pending.clear()
                        pending_targets.clear()
                    elif prev_auth is False and cur_auth:
                        pending.clear()
                        pending_targets.clear()
                        last_settled_ok = True
                        last_settled_timed_out = False
                        last_settled_status = "regranted"
                    prev_auth = cur_auth
                elif kind == "mode":
                    parsed_m = _parse_mode_allowed(rec.value) if rec.quality == "good" else None
                    cur_mode = bool(parsed_m is True)
                    cur_auth = cur_wa and cur_mode
                    if prev_auth is True and (not cur_auth):
                        pending.clear()
                        pending_targets.clear()
                    elif prev_auth is False and cur_auth:
                        pending.clear()
                        pending_targets.clear()
                        last_settled_ok = True
                        last_settled_timed_out = False
                        last_settled_status = "regranted"
                    prev_auth = cur_auth

        pending_count = len(pending)
        last_pending_target = next(reversed(pending_targets.values())) if pending_targets else None
        oldest_pending_ts = min(pending.values()) if pending else None
        active_to = any((t_now - s_ts).total_seconds() > float(ack_timeout_s) + 1e-9 for s_ts in pending.values())
        pending_timed_out = bool(active_to or last_settled_timed_out)
        last_settled_age_s = (
            None if last_settled_ts is None else max(0.0, (t_now - last_settled_ts).total_seconds())
        )
        is_unconfirmed = in_flight_policy == "unconfirmed"
        single_in_flight_blocked = bool(in_flight_policy == "single_in_flight" and pending_count > 0)
        return dict(
            in_flight_policy=in_flight_policy,
            ack_timeout_s=float(ack_timeout_s),
            pending_count=pending_count,
            last_pending_target=last_pending_target,
            latest_sent_rec=latest_sent_rec,
            latest_sent_was_pipelined_pending=latest_sent_was_pipelined_pending,
            latest_sent_prev_pending_target=latest_sent_prev_pending_target,
            oldest_pending_send_ts=oldest_pending_ts,
            active_pending_timed_out=active_to,
            last_settled_timed_out=last_settled_timed_out,
            pending_timed_out=pending_timed_out,
            last_settled_ok=last_settled_ok,
            last_settled_status=last_settled_status,
            last_settled_ts=last_settled_ts,
            last_settled_age_s=last_settled_age_s,
            is_unconfirmed=is_unconfirmed,
            single_in_flight_blocked=single_in_flight_blocked,
        )

    def _causal_snapshot(self, as_of: datetime) -> dict[str, _LatestSignal]:
        """Resolve latest causally visible event per signal with `available_at <= as_of` and `sampled_at <= as_of`.

        A late laboratory point (`sampled_at` older than an already-received sample, or `available_at > as_of`)
        NEVER leaks into past decisions and NEVER overwrites a newer `sampled_at` sample.
        """
        best: dict[str, _LatestSignal] = {}
        for sig, rec in self._events:
            if rec.available_at > as_of or rec.sampled_at > as_of:
                continue
            prev = best.get(sig)
            if prev is None:
                best[sig] = rec
            else:
                key_new = (rec.sampled_at, rec.available_at, rec.sequence, rec.order_idx)
                key_old = (prev.sampled_at, prev.available_at, prev.sequence, prev.order_idx)
                if key_new >= key_old:
                    best[sig] = rec
        return best

    def _causal_prior(self, as_of: datetime) -> torch.Tensor:
        """Build `(C+D, M, 3)` prior tensor using ONLY links with `known_at <= as_of` (when given).

        Uses canonical M.4 triples matching `AIOM4PublicController._build_prior`:
          - Active CV-MV unknown edge: `[1,  0, 0]`
          - Known positive / negative: `[1, ±1, 1]`
          - DV-MV or `connected=False`: `[0,  0, 1]` (confirmed no direct link)
        """
        nc_cv = len(self._cv_ids)
        nc_all = nc_cv + len(self._dv_ids)
        nm = len(self._mv_ids)
        prior = torch.zeros((nc_all, nm, 3), dtype=torch.float32)
        prior[:nc_cv, :, 0] = 1.0
        if nc_all > nc_cv:
            prior[nc_cv:, :, 2] = 1.0
        cv_idx = {cid: i for i, cid in enumerate(self._cv_ids)}
        mv_idx = {mid: j for j, mid in enumerate(self._mv_ids)}
        for lk in self.links_raw:
            known_raw = lk.get("known_at")
            if known_raw is not None and parse_iso8601(known_raw) > as_of:
                continue
            f_id = str(lk.get("from", ""))
            t_id = str(lk.get("to", ""))
            if f_id not in mv_idx or t_id not in cv_idx:
                continue
            ci, mj = cv_idx[t_id], mv_idx[f_id]
            connected = lk.get("connected", True)
            if connected is False:
                prior[ci, mj] = torch.tensor([0.0, 0.0, 1.0])
                continue
            d_str = str(lk.get("direction", "unknown")).lower()
            if d_str in ("positive", "+", "pos"):
                prior[ci, mj] = torch.tensor([1.0, 1.0, 1.0])
            elif d_str in ("negative", "-", "neg"):
                prior[ci, mj] = torch.tensor([1.0, -1.0, 1.0])
            else:
                prior[ci, mj] = torch.tensor([1.0, 0.0, 0.0])
        return prior

    def _is_good_fresh(self, rec: Optional[_LatestSignal], as_of: datetime, max_age_s: float) -> tuple[bool, float, str]:
        if rec is None:
            return False, max_age_s + self.period_s, "missing"
        age_s = (as_of - rec.sampled_at).total_seconds()
        if rec.quality != "good":
            return False, age_s, f"quality_{rec.quality}"
        if age_s > max_age_s + 1e-9:
            return False, age_s, "stale"
        return True, age_s, "ok"

    def _build_tick_state(
        self,
        t_now: datetime,
        elapsed_s: float,
        *,
        allow_advisory_memory: bool,
        snap_override: Optional[Mapping[str, _LatestSignal]] = None,
    ) -> tuple[
        list[list[float]],
        list[list[float]],
        dict[str, dict[str, Any]],
        datetime,
        dict[str, float],
    ]:
        """Causally materialize ONE tick's encoded row, spec, MV states, expiry, and applied values at `t_now`.

        Implements `obs_contract/v1` (fixed-initial-frame CV & MV coordinates, dynamic CV/MV limit
        propagation, unified active MV mode encoding, full dependency `valid_until` tightening, and
        strict `ack` verification). Shared identically by bulk historical backfill and live tick-by-tick
        `suggest()` so bulk `ingest` and stepwise observation produce BIT-EXACT identical tensors (#554).
        In shadow/replay mode, unexecuted shadow suggestions NEVER enter `req_eff`.
        """
        snap = snap_override if snap_override is not None else self._causal_snapshot(t_now)
        earliest_expiry = t_now + timedelta(seconds=self.ttl_s)

        def _tighten_expiry(rec: Optional[_LatestSignal], max_age_s: float) -> None:
            nonlocal earliest_expiry
            if rec is None:
                return
            exp_t = rec.sampled_at + timedelta(seconds=max_age_s)
            if exp_t < earliest_expiry:
                earliest_expiry = exp_t

        cv_issues: list[str] = []
        row_enc: list[list[float]] = []
        spec_enc: list[list[float]] = []
        use_legacy_cv = self.obs_contract.cv_coord_rule == LEGACY_CV_COORD_RULE
        spec_d = int(self.obs_contract.spec_dim)

        def _pad_spec(base6: list[float], *, lo_act: float = 0.0, hi_act: float = 0.0) -> list[float]:
            if spec_d <= F_SPEC:
                return base6
            if spec_d == F_SPEC_V2:
                return base6 + [0.0]
            if spec_d == F_SPEC_V3:
                return base6 + [0.0, lo_act, hi_act]
            return base6 + [0.0] * (spec_d - F_SPEC)

        # 1. Inspect critical CV signals & dynamic limits/target/zone updates.
        for cid in self._cv_ids:
            cs = self.cv_specs[cid]
            max_age = float(cs.get("max_age_s", self.default_max_age_s))
            pv_max_age = _source_max_age_s(cs, "pv", max_age)
            tgt_max_age = _source_max_age_s(cs, "target", max_age)
            rng = cs.get("range", [0.0, 100.0])
            r_lo, r_hi = float(rng[0]), float(rng[1])
            r_half = max(1e-6, 0.5 * (r_hi - r_lo))
            r_mid = 0.5 * (r_lo + r_hi)

            c_lims = cs.get("limits") or {}
            c_lim_lo = None if c_lims.get("low") is None else float(c_lims["low"])
            c_lim_hi = None if c_lims.get("high") is None else float(c_lims["high"])

            # Live dynamic CV operating limits `{cid}.limit_low` / `{cid}.limit_high`.
            for side_key in ("low", "high"):
                l_rec = snap.get(f"{cid}.limit_{side_key}")
                if l_rec is not None:
                    l_ok, _, l_reason = self._is_good_fresh(l_rec, t_now, max_age)
                    l_val: Optional[float] = None
                    if l_ok:
                        try:
                            l_val = float(l_rec.value)
                            if not math.isfinite(l_val):
                                l_ok, l_reason = False, "non_finite"
                        except (TypeError, ValueError):
                            l_ok, l_reason = False, "invalid"
                    if l_ok and l_val is not None:
                        _tighten_expiry(l_rec, max_age)
                        if side_key == "low":
                            c_lim_lo = l_val
                        else:
                            c_lim_hi = l_val
                    else:
                        cv_issues.append(f"{cid}:limit_{side_key}_{l_reason}")

            if c_lim_lo is not None and c_lim_hi is not None and c_lim_lo >= c_lim_hi - 1e-12:
                cv_issues.append(f"{cid}:limit_conflict")

            pv_rec = snap.get(f"{cid}.pv")
            pv_ok, pv_age, pv_reason = self._is_good_fresh(pv_rec, t_now, pv_max_age)
            if pv_ok and pv_rec is not None:
                pv_val = float(pv_rec.value)
                if not math.isfinite(pv_val):
                    pv_ok, pv_reason = False, "non_finite_pv"
                else:
                    _tighten_expiry(pv_rec, pv_max_age)
            else:
                pv_val = r_mid

            zone = cs.get("zone")
            z_lo_rec = snap.get(f"{cid}.zone_low")
            z_hi_rec = snap.get(f"{cid}.zone_high")
            is_zone_cv = (zone is not None) or (z_lo_rec is not None) or (z_hi_rec is not None)
            if is_zone_cv:
                z_lo_raw = None if (zone is None or zone.get("low") is None) else float(zone["low"])
                z_hi_raw = None if (zone is None or zone.get("high") is None) else float(zone["high"])
                for z_side, z_rec in (("low", z_lo_rec), ("high", z_hi_rec)):
                    if z_rec is not None:
                        z_ok, _, z_reason = self._is_good_fresh(z_rec, t_now, max_age)
                        z_val: Optional[float] = None
                        if z_ok:
                            try:
                                z_val = float(z_rec.value)
                                if not math.isfinite(z_val):
                                    z_ok, z_reason = False, "non_finite"
                            except (TypeError, ValueError):
                                z_ok, z_reason = False, "invalid"
                        if z_ok and z_val is not None:
                            _tighten_expiry(z_rec, max_age)
                            if z_side == "low":
                                z_lo_raw = z_val
                            else:
                                z_hi_raw = z_val
                        else:
                            cv_issues.append(f"{cid}:zone_{z_side}_{z_reason}")
                z_lo = z_lo_raw if z_lo_raw is not None else (c_lim_lo if c_lim_lo is not None else r_lo)
                z_hi = z_hi_raw if z_hi_raw is not None else (c_lim_hi if c_lim_hi is not None else r_hi)
                if z_lo > z_hi + 1e-9:
                    cv_issues.append(f"{cid}:zone_conflict")
                if (
                    (c_lim_lo is not None and z_lo < c_lim_lo - 1e-9)
                    or (c_lim_hi is not None and z_hi > c_lim_hi + 1e-9)
                ):
                    cv_issues.append(f"{cid}:zone_outside_limits")
                ref_val = 0.5 * (z_lo + z_hi)
                tol_val = max(1e-6, 0.5 * (z_hi - z_lo))
                phys_lo, phys_hi = z_lo, z_hi
                is_zone = 1.0
                frame_valid = z_hi > z_lo + 1e-12
                lo_act_c = 1.0 if (z_lo_raw is not None or c_lim_lo is not None) else -1.0
                hi_act_c = 1.0 if (z_hi_raw is not None or c_lim_hi is not None) else -1.0
            else:
                tgt_rec = snap.get(f"{cid}.target")
                frame_valid = True
                if tgt_rec is not None:
                    t_ok, _, t_reason = self._is_good_fresh(tgt_rec, t_now, tgt_max_age)
                    cand_ref: Optional[float] = None
                    if t_ok:
                        try:
                            cand_ref = float(tgt_rec.value)
                            if not math.isfinite(cand_ref):
                                t_ok, t_reason = False, "non_finite"
                        except (TypeError, ValueError):
                            t_ok, t_reason = False, "invalid"
                    if t_ok and cand_ref is not None:
                        _tighten_expiry(tgt_rec, tgt_max_age)
                        ref_val = cand_ref
                    else:
                        st_tgt = cs.get("target")
                        ref_val = (
                            float(st_tgt)
                            if isinstance(st_tgt, (int, float)) and not isinstance(st_tgt, bool)
                            else r_mid
                        )
                        frame_valid = isinstance(st_tgt, (int, float)) and not isinstance(st_tgt, bool)
                        cv_issues.append(f"{cid}:target_{t_reason}")
                elif (
                    "target" in cs
                    and cs["target"] is not None
                    and isinstance(cs["target"], (int, float))
                    and not isinstance(cs["target"], bool)
                ):
                    ref_val = float(cs["target"])
                else:
                    ref_val = r_mid
                    frame_valid = False
                    cv_issues.append(f"{cid}:missing_target")
                if (c_lim_lo is not None and ref_val < c_lim_lo - 1e-9) or (
                    c_lim_hi is not None and ref_val > c_lim_hi + 1e-9
                ):
                    cv_issues.append(f"{cid}:target_outside_limits")
                raw_tol = cs.get("tolerance")
                tol_val = max(1e-6, float(raw_tol) if raw_tol is not None else 0.05 * r_half)
                phys_lo = c_lim_lo if c_lim_lo is not None else r_lo
                phys_hi = c_lim_hi if c_lim_hi is not None else r_hi
                is_zone = 0.0
                lo_act_c = 1.0
                hi_act_c = 1.0

            if not pv_ok:
                cv_issues.append(f"{cid}:{pv_reason}")

            if use_legacy_cv:
                origin_cv, scale_cv = r_mid, r_half
                ref_norm = (ref_val - origin_cv) / scale_cv
                val_norm = ((pv_val - origin_cv) / scale_cv) if pv_ok else ref_norm
                lo_cv_n = -1.0
                hi_cv_n = 1.0
                tol_cv_n = tol_val / scale_cv
            else:
                if cid not in self._cv_frames and frame_valid:
                    self._cv_frames[cid] = (ref_val, max(1e-12, tol_val))
                origin_cv, scale_cv = self._cv_frames.get(cid, (ref_val, max(1e-12, tol_val)))
                lo_raw = (phys_lo - origin_cv) / scale_cv
                hi_raw = (phys_hi - origin_cv) / scale_cv
                if is_zone > 0.5:
                    ref_norm = 0.5 * (lo_raw + hi_raw)
                    tol_cv_n = max(1e-6, 0.5 * (hi_raw - lo_raw))
                else:
                    ref_norm = (ref_val - origin_cv) / scale_cv
                    tol_cv_n = max(1e-6, tol_val / scale_cv)
                val_norm = ((pv_val - origin_cv) / scale_cv) if pv_ok else ref_norm
                lo_cv_n = max(-16.0, min(16.0, lo_raw))
                hi_cv_n = max(-16.0, min(16.0, hi_raw))
                tol_cv_n = max(0.0, min(16.0, tol_cv_n))

            weight_cv = max(0.0, min(16.0, float(cs.get("priority", 1.0))))
            row_enc.append(
                [val_norm, float(pv_ok), max(0.0, pv_age), ref_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            )
            spec_enc.append(
                _pad_spec(
                    [lo_cv_n, hi_cv_n, tol_cv_n, weight_cv, is_zone, 0.0],
                    lo_act=lo_act_c,
                    hi_act=hi_act_c,
                )
            )

        # 2. Inspect read-only DV signals.
        for did in self._dv_ids:
            ds = self.dv_specs[did]
            max_age = float(ds.get("max_age_s", self.default_max_age_s))
            dv_max_age = _source_max_age_s(ds, "pv", max_age)
            rng = ds.get("range", [0.0, 100.0])
            r_lo, r_hi = float(rng[0]), float(rng[1])
            half = max(1e-6, 0.5 * (r_hi - r_lo))
            mid = 0.5 * (r_lo + r_hi)
            dv_rec = snap.get(f"{did}.pv")
            dv_ok, dv_age, _ = self._is_good_fresh(dv_rec, t_now, dv_max_age)
            if dv_ok and dv_rec is not None:
                try:
                    dv_val = float(dv_rec.value)
                    if not math.isfinite(dv_val):
                        dv_ok = False
                        dv_val = mid
                    else:
                        _tighten_expiry(dv_rec, dv_max_age)
                except (TypeError, ValueError):
                    dv_ok = False
                    dv_val = mid
            else:
                dv_val = mid
            val_n = (dv_val - mid) / half if dv_ok else 0.0
            row_enc.append([val_n, float(dv_ok), max(0.0, dv_age), val_n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            dv_tol_n = 1.0 if use_legacy_cv else 0.02
            spec_enc.append(_pad_spec([-1.0, 1.0, dv_tol_n, 0.0, 0.0, 0.0]))

        # 3. Inspect every MV (`sent`, `applied`, `actual`, `ack`, `mode`, `write_allowed`, directional inhibit, dynamic limits).
        mv_states: dict[str, dict[str, Any]] = {}
        new_applied: dict[str, float] = {}
        for mid in self._mv_ids:
            ms = self.mv_specs[mid]
            ch = self._mv_channels[mid]
            max_age = float(ms.get("max_age_s", self.default_max_age_s))
            app_max_age = _source_max_age_s(ms, "applied", max_age)
            act_max_age = _source_max_age_s(ms, "actual", max_age)
            wa_max_age = _source_max_age_s(ms, "write_allowed", max_age)
            mode_max_age = _source_max_age_s(ms, "mode", max_age)
            ack_max_age = _source_max_age_s(ms, "ack", max_age)

            lims = ms.get("limits") or {}
            rng = ms.get("range", [0.0, 100.0])
            low_lim = None if lims.get("low") is None else float(lims["low"])
            high_lim = None if lims.get("high") is None else float(lims["high"])
            mv_lim_reason: Optional[str] = None
            for side_key in ("low", "high"):
                ml_rec = snap.get(f"{mid}.limit_{side_key}")
                if ml_rec is not None:
                    ml_ok, _, ml_r = self._is_good_fresh(ml_rec, t_now, max_age)
                    ml_val: Optional[float] = None
                    if ml_ok:
                        try:
                            ml_val = float(ml_rec.value)
                            if not math.isfinite(ml_val):
                                ml_ok, ml_r = False, "non_finite"
                        except (TypeError, ValueError):
                            ml_ok, ml_r = False, "invalid"
                    if ml_ok and ml_val is not None:
                        _tighten_expiry(ml_rec, max_age)
                        if side_key == "low":
                            low_lim = ml_val
                        else:
                            high_lim = ml_val
                    else:
                        mv_lim_reason = f"mv_limit_{side_key}_{ml_r}"

            limit_conflict = (
                low_lim is not None and high_lim is not None and low_lim > high_lim + 1e-9
            )

            app_rec = snap.get(f"{mid}.applied")
            app_ok, app_age, app_reason = self._is_good_fresh(app_rec, t_now, app_max_age)
            base_val = float(app_rec.value) if (app_ok and app_rec is not None) else None
            if base_val is not None and not math.isfinite(base_val):
                app_ok, base_val, app_reason = False, None, "non_finite_applied"
            if app_ok and app_rec is not None:
                _tighten_expiry(app_rec, app_max_age)
                if base_val is not None:
                    new_applied[mid] = base_val

            use_request_state_clock = bool(
                ms.get("in_flight_policy") is not None or ms.get("ack_timeout_s") is not None
            )
            sent_rec = snap.get(f"{mid}.sent")
            sent_max_age_eff = max(max_age, self.period_s + 1e-6) if use_request_state_clock else max_age
            sent_ok, _, _ = self._is_good_fresh(sent_rec, t_now, sent_max_age_eff)
            sent_val: Optional[float] = None
            if sent_ok and sent_rec is not None:
                try:
                    sv = float(sent_rec.value)
                    if math.isfinite(sv):
                        sent_val = sv
                        if sent_rec.request_id is not None:
                            self._sent_req_timestamps.setdefault(mid, {})[sent_rec.request_id] = sent_rec.sampled_at
                except (TypeError, ValueError):
                    sent_val = None
            sent_is_step_fresh = bool(
                sent_val is not None
                and sent_rec is not None
                and (
                    self._prev_as_of is None
                    or sent_rec.available_at > self._prev_as_of
                    or sent_rec.sampled_at > self._prev_as_of
                )
            )

            # Per-port feedback provenance & independent channel resolution (#554):
            # Strictly separates `inner_loop_pv`, `setpoint_channel_readback`, `valve_position`,
            # `none_unobserved`, and independent `pid_output` so post-cap SP readback NEVER
            # masquerades as inner-loop PV!
            pcap = self._mv_port_caps[mid]
            mv_kind = str(pcap["kind"])
            declared_source = str(pcap["actual_source"])
            explicit_source = pcap["explicit_actual_source"]
            inner_pv_sig, inner_pv_max_age = _extract_signal_ref(
                ms.get("inner_pv_signal"), act_max_age, field_label=f"mv.{mid}.inner_pv_signal"
            )
            pid_out_sig, pid_out_max_age = _extract_signal_ref(
                ms.get("pid_output_signal"),
                _source_max_age_s(ms, "pid_output", max_age),
                field_label=f"mv.{mid}.pid_output_signal",
            )
            sp_rb_sig, sp_rb_max_age = _extract_signal_ref(
                ms.get("sp_readback_signal"),
                _source_max_age_s(ms, "sp_readback", act_max_age),
                field_label=f"mv.{mid}.sp_readback_signal",
            )

            def _lookup_sig(primary_sig: str, bound_sig: Optional[str]) -> Optional[_LatestSignal]:
                r0 = snap.get(primary_sig)
                if r0 is not None:
                    return r0
                if bound_sig:
                    r1 = snap.get(bound_sig)
                    if r1 is not None:
                        return r1
                    if "." not in bound_sig:
                        return snap.get(f"{bound_sig}.pv")
                return None

            def _parse_numeric_sig(
                rec: Optional[_LatestSignal], sig_max_age: float
            ) -> tuple[Optional[float], str, Optional[str], Optional[str], Optional[float]]:
                if rec is None:
                    return None, "unknown", None, None, None
                ok_s, age_v, reason_s = self._is_good_fresh(rec, t_now, sig_max_age)
                samp_iso = format_iso8601(rec.sampled_at)
                if not ok_s:
                    return None, reason_s, rec.quality, samp_iso, round(max(0.0, age_v), 6)
                try:
                    fv = float(rec.value)
                    if not math.isfinite(fv):
                        return None, "non_finite", rec.quality, samp_iso, round(max(0.0, age_v), 6)
                    return fv, "ok", rec.quality, samp_iso, round(max(0.0, age_v), 6)
                except (TypeError, ValueError):
                    return None, "invalid", rec.quality, samp_iso, round(max(0.0, age_v), 6)

            raw_act_rec = snap.get(f"{mid}.actual")
            raw_sp_rb_rec = _lookup_sig(f"{mid}.sp_readback", sp_rb_sig)
            raw_inner_pv_rec = _lookup_sig(f"{mid}.inner_pv", inner_pv_sig)
            raw_valve_rec = snap.get(f"{mid}.valve_position")
            raw_pid_out_rec = _lookup_sig(f"{mid}.pid_output", pid_out_sig)

            # Independent `pid_output` telemetry tracking (never aliased to `applied` or `actual`).
            if mv_kind == "pid_sp" or raw_pid_out_rec is not None or pcap["has_pid_output"]:
                pid_out_val, pid_out_status, pid_out_qual, pid_out_samp, _ = _parse_numeric_sig(
                    raw_pid_out_rec, pid_out_max_age
                )
            else:
                pid_out_val, pid_out_status, pid_out_qual, pid_out_samp = None, "not_applicable", None, None

            # Resolve `sp_readback`, `inner_pv`, `valve_position`, and effective `(act_val, eff_actual_source)`.
            sp_rb_rec: Optional[_LatestSignal] = raw_sp_rb_rec
            inner_pv_rec: Optional[_LatestSignal] = raw_inner_pv_rec
            valve_rec: Optional[_LatestSignal] = raw_valve_rec

            if explicit_source == "none_unobserved":
                # Explicitly declared unobserved port: NEVER fabricate actual feedback from `{mid}.actual`.
                sp_rb_val, sp_rb_status, sp_rb_qual, sp_rb_samp, _ = _parse_numeric_sig(
                    sp_rb_rec, sp_rb_max_age
                )
                if mv_kind == "pid_sp":
                    inner_pv_val, inner_pv_status, inner_pv_qual, inner_pv_samp, _ = (
                        _parse_numeric_sig(inner_pv_rec, inner_pv_max_age)
                        if inner_pv_rec is not None
                        else (None, "unknown", None, None, None)
                    )
                    valve_val, valve_status, valve_qual, valve_samp = None, "not_applicable", None, None
                else:
                    inner_pv_val, inner_pv_status, inner_pv_qual, inner_pv_samp = None, "not_applicable", None, None
                    valve_val, valve_status, valve_qual, valve_samp = None, "unobserved", None, None
                act_rec_eff: Optional[_LatestSignal] = None
                act_val: Optional[float] = None
                act_max_age_eff = act_max_age
                eff_actual_source = "none_unobserved"
                eff_actual_status = "unobserved"
                eff_actual_qual: Optional[str] = None
                eff_actual_samp: Optional[str] = None
                eff_actual_age: Optional[float] = None
            elif mv_kind == "pid_sp":
                valve_val, valve_status, valve_qual, valve_samp = None, "not_applicable", None, None
                if declared_source == "setpoint_channel_readback":
                    if sp_rb_rec is None and raw_act_rec is not None:
                        sp_rb_rec = raw_act_rec
                elif declared_source == "inner_loop_pv":
                    if inner_pv_rec is None and raw_act_rec is not None:
                        inner_pv_rec = raw_act_rec
                elif declared_source == "valve_position":
                    if valve_rec is None and raw_act_rec is not None:
                        valve_rec = raw_act_rec
                else:
                    # Implicit `none_unobserved` pid_sp: never misclassify raw `{mid}.actual` as `inner_loop_pv`!
                    if sp_rb_rec is None and inner_pv_rec is None and raw_act_rec is not None:
                        sp_rb_rec = raw_act_rec

                inner_pv_val, inner_pv_status, inner_pv_qual, inner_pv_samp, inner_pv_age = _parse_numeric_sig(
                    inner_pv_rec, inner_pv_max_age
                )
                sp_rb_val, sp_rb_status, sp_rb_qual, sp_rb_samp, sp_rb_age = _parse_numeric_sig(
                    sp_rb_rec, sp_rb_max_age
                )
                if valve_rec is not None:
                    valve_val, valve_status, valve_qual, valve_samp, valve_age = _parse_numeric_sig(
                        valve_rec, act_max_age
                    )
                else:
                    valve_age = None

                if declared_source == "setpoint_channel_readback":
                    act_rec_eff = sp_rb_rec
                    act_val = sp_rb_val
                    act_max_age_eff = sp_rb_max_age
                    eff_actual_source = "setpoint_channel_readback"
                    eff_actual_status = sp_rb_status
                    eff_actual_qual = sp_rb_qual
                    eff_actual_samp = sp_rb_samp
                    eff_actual_age = sp_rb_age
                elif declared_source == "valve_position":
                    act_rec_eff = valve_rec
                    act_val = valve_val
                    act_max_age_eff = act_max_age
                    eff_actual_source = "valve_position"
                    eff_actual_status = valve_status
                    eff_actual_qual = valve_qual
                    eff_actual_samp = valve_samp
                    eff_actual_age = valve_age
                elif inner_pv_rec is not None:
                    act_rec_eff = inner_pv_rec
                    act_val = inner_pv_val
                    act_max_age_eff = inner_pv_max_age
                    eff_actual_source = "inner_loop_pv"
                    eff_actual_status = inner_pv_status
                    eff_actual_qual = inner_pv_qual
                    eff_actual_samp = inner_pv_samp
                    eff_actual_age = inner_pv_age
                elif sp_rb_rec is not None:
                    # Only setpoint-channel readback arrived without inner PV: keep exact provenance
                    # AND leave `inner_pv=None` / `inner_pv_status="unknown"`!
                    act_rec_eff = sp_rb_rec
                    act_val = sp_rb_val
                    act_max_age_eff = sp_rb_max_age
                    eff_actual_source = "setpoint_channel_readback"
                    eff_actual_status = sp_rb_status
                    eff_actual_qual = sp_rb_qual
                    eff_actual_samp = sp_rb_samp
                    eff_actual_age = sp_rb_age
                else:
                    act_rec_eff = None
                    act_val = None
                    act_max_age_eff = act_max_age
                    eff_actual_source = declared_source
                    eff_actual_status = "unobserved" if declared_source == "none_unobserved" else "unknown"
                    eff_actual_qual = None
                    eff_actual_samp = None
                    eff_actual_age = None
            else:
                # `kind == "direct"`
                inner_pv_val, inner_pv_status, inner_pv_qual, inner_pv_samp = None, "not_applicable", None, None
                if declared_source == "setpoint_channel_readback":
                    if sp_rb_rec is None and raw_act_rec is not None:
                        sp_rb_rec = raw_act_rec
                else:
                    if valve_rec is None and raw_act_rec is not None:
                        valve_rec = raw_act_rec

                valve_val, valve_status, valve_qual, valve_samp, valve_age = _parse_numeric_sig(
                    valve_rec, act_max_age
                )
                sp_rb_val, sp_rb_status, sp_rb_qual, sp_rb_samp, sp_rb_age = _parse_numeric_sig(
                    sp_rb_rec, sp_rb_max_age
                )
                if declared_source == "setpoint_channel_readback":
                    act_rec_eff = sp_rb_rec
                    act_val = sp_rb_val
                    act_max_age_eff = sp_rb_max_age
                    eff_actual_source = "setpoint_channel_readback"
                    eff_actual_status = sp_rb_status
                    eff_actual_qual = sp_rb_qual
                    eff_actual_samp = sp_rb_samp
                    eff_actual_age = sp_rb_age
                elif valve_rec is not None:
                    act_rec_eff = valve_rec
                    act_val = valve_val
                    act_max_age_eff = act_max_age
                    eff_actual_source = "valve_position"
                    eff_actual_status = valve_status
                    eff_actual_qual = valve_qual
                    eff_actual_samp = valve_samp
                    eff_actual_age = valve_age
                elif sp_rb_rec is not None:
                    act_rec_eff = sp_rb_rec
                    act_val = sp_rb_val
                    act_max_age_eff = sp_rb_max_age
                    eff_actual_source = "setpoint_channel_readback"
                    eff_actual_status = sp_rb_status
                    eff_actual_qual = sp_rb_qual
                    eff_actual_samp = sp_rb_samp
                    eff_actual_age = sp_rb_age
                else:
                    act_rec_eff = None
                    act_val = None
                    act_max_age_eff = act_max_age
                    eff_actual_source = declared_source
                    eff_actual_status = "unobserved" if declared_source == "none_unobserved" else "unknown"
                    eff_actual_qual = None
                    eff_actual_samp = None
                    eff_actual_age = None

            if act_val is not None and act_rec_eff is not None:
                _tighten_expiry(act_rec_eff, act_max_age_eff)

            gap_subtractable, gap_compat_reason, act_scale = _resolve_actual_gap_compatibility(
                mv_kind, eff_actual_source, ms.get("unit"), pcap["actual_unit"]
            )
            act_val_cmd: Optional[float] = (
                float(act_val) * float(act_scale)
                if (gap_subtractable and act_scale is not None and act_val is not None)
                else None
            )
            inner_pv_cmd: Optional[float] = (
                float(inner_pv_val) * float(act_scale)
                if (
                    inner_pv_val is not None
                    and eff_actual_source == "inner_loop_pv"
                    and gap_subtractable
                    and act_scale is not None
                )
                else inner_pv_val
            )
            sp_rb_cmd: Optional[float] = (
                float(sp_rb_val) * float(act_scale)
                if (
                    sp_rb_val is not None
                    and eff_actual_source == "setpoint_channel_readback"
                    and gap_subtractable
                    and act_scale is not None
                )
                else sp_rb_val
            )
            if not gap_subtractable:
                gap_defined = False
                gap_reason: Optional[str] = gap_compat_reason
            elif base_val is None:
                gap_defined = False
                gap_reason = "applied_missing"
            elif act_val is None or act_val_cmd is None:
                gap_defined = False
                gap_reason = f"actual_{eff_actual_status}"
            else:
                gap_defined = True
                gap_reason = None

            port_fb: dict[str, Any] = dict(
                kind=mv_kind,
                unit=str(ms.get("unit", "")),
                declared_actual_source=declared_source,
                actual_source=eff_actual_source,
                actual_unit=pcap["actual_unit"],
                actual_range=(list(pcap["actual_range"]) if pcap["actual_range"] is not None else None),
                gap_subtractable=gap_subtractable,
                gap_defined=gap_defined,
                gap_reason=gap_reason,
                actual_to_cmd_scale=act_scale,
                applied=None if base_val is None else round(base_val, 10),
                actual=None if act_val is None else round(act_val, 10),
                actual_in_cmd_unit=None if act_val_cmd is None else round(act_val_cmd, 10),
                actual_status=eff_actual_status,
                actual_gap=(
                    round(base_val - act_val_cmd, 10)
                    if (gap_defined and base_val is not None and act_val_cmd is not None)
                    else None
                ),
                quality=eff_actual_qual,
                sampled_at=eff_actual_samp,
                age_s=eff_actual_age,
                observed=bool(act_val is not None),
                inner_pv=None if inner_pv_val is None else round(inner_pv_val, 10),
                inner_pv_status=inner_pv_status,
                inner_pv_gap=(
                    round(base_val - inner_pv_cmd, 10)
                    if (
                        base_val is not None
                        and inner_pv_cmd is not None
                        and (eff_actual_source != "inner_loop_pv" or gap_subtractable)
                    )
                    else None
                ),
                inner_pv_quality=inner_pv_qual,
                inner_pv_sampled_at=inner_pv_samp,
                sp_readback=None if sp_rb_val is None else round(sp_rb_val, 10),
                sp_readback_status=sp_rb_status,
                sp_readback_gap=(
                    round(base_val - sp_rb_cmd, 10)
                    if (
                        base_val is not None
                        and sp_rb_cmd is not None
                        and (eff_actual_source != "setpoint_channel_readback" or gap_subtractable)
                    )
                    else None
                ),
                sp_readback_quality=sp_rb_qual,
                sp_readback_sampled_at=sp_rb_samp,
                valve_position=None if valve_val is None else round(valve_val, 10),
                valve_position_status=valve_status,
                valve_position_quality=valve_qual,
                valve_position_sampled_at=valve_samp,
                pid_output=None if pid_out_val is None else round(pid_out_val, 10),
                pid_output_status=pid_out_status,
                pid_output_quality=pid_out_qual,
                pid_output_sampled_at=pid_out_samp,
            )

            wa_rec = snap.get(f"{mid}.write_allowed")
            perm_status = "verified_allowed"
            if wa_rec is not None:
                wa_ok, _, wa_reason = self._is_good_fresh(wa_rec, t_now, wa_max_age)
                if not wa_ok:
                    write_ok = False
                    perm_status = f"unknown_{wa_reason}"
                    auth_reason = f"write_allowed_{wa_reason}"
                else:
                    _tighten_expiry(wa_rec, wa_max_age)
                    parsed_wa = _parse_strict_bool(wa_rec.value)
                    if parsed_wa is True:
                        if self._last_write_allowed.get(mid) is False:
                            self._last_write_regrant_at[mid] = wa_rec.sampled_at
                        self._last_write_allowed[mid] = True
                        write_ok = True
                        auth_reason = None
                    elif parsed_wa is False:
                        self._last_write_allowed[mid] = False
                        write_ok = False
                        perm_status = "revoked"
                        auth_reason = "write_not_allowed"
                    else:
                        write_ok = False
                        perm_status = "unknown_value"
                        auth_reason = "write_allowed_unknown"
            else:
                if self.decision_mode == "advisory":
                    write_ok = False
                    perm_status = "unknown_missing"
                    auth_reason = "write_allowed_missing"
                else:
                    write_ok = True
                    perm_status = "unknown_read_only"
                    auth_reason = None

            mode_rec = snap.get(f"{mid}.mode")
            mode_ok = True
            mode_reason: Optional[str] = None
            if mode_rec is not None:
                m_fresh, _, m_f_reason = self._is_good_fresh(mode_rec, t_now, mode_max_age)
                if not m_fresh:
                    mode_ok = False
                    mode_reason = f"mode_{m_f_reason}"
                else:
                    _tighten_expiry(mode_rec, mode_max_age)
                    parsed_mode = _parse_mode_allowed(mode_rec.value)
                    if parsed_mode is False:
                        mode_ok = False
                        mode_reason = f"mode_{str(mode_rec.value).strip().lower()}"
                    elif parsed_mode is None:
                        mode_ok = False
                        mode_reason = "mode_unknown"
            elif self.decision_mode == "advisory" and ms.get("mode"):
                mode_ok = False
                mode_reason = "mode_missing"

            if self.decision_mode != "advisory":
                if auth_reason and auth_reason != "write_not_allowed":
                    write_ok = True
                    perm_status = "unknown_read_only"
                    auth_reason = None
                if mode_reason and mode_reason in ("mode_missing", "mode_unknown", "mode_stale", "mode_quality_bad"):
                    mode_ok = True
                    perm_status = "unknown_read_only"
                    mode_reason = None

            # Optional causal write-window schedule signal (`{mid}.write_window_open`, #558):
            # defaults to `True` when absent so existing point tables stay 100% unchanged.
            # Keeps `write_auth_f` (obs col 8) reflecting loop authority (`write_ok & mode_ok`)
            # while holding output delta=0.0 on closed-window ticks without marking peer MVs unavailable.
            ww_rec = snap.get(f"{mid}.write_window_open")
            write_window_open = True
            if ww_rec is not None:
                ww_ok, _, _ = self._is_good_fresh(ww_rec, t_now, wa_max_age)
                if ww_ok:
                    _tighten_expiry(ww_rec, wa_max_age)
                    parsed_ww = _parse_strict_bool(ww_rec.value)
                    if parsed_ww is False:
                        write_window_open = False
                    elif parsed_ww is None and self.decision_mode == "advisory":
                        write_window_open = False
                elif self.decision_mode == "advisory":
                    write_window_open = False

            allow_up = True
            allow_down = True
            for dir_name in ("up", "down"):
                inh_rec = snap.get(f"{mid}.inhibit_{dir_name}")
                if inh_rec is not None:
                    i_ok, _, _ = self._is_good_fresh(inh_rec, t_now, max_age)
                    if i_ok:
                        _tighten_expiry(inh_rec, max_age)
                    i_val = _parse_strict_bool(inh_rec.value) if i_ok else None
                    if i_val is True or (i_val is None and self.decision_mode == "advisory"):
                        if dir_name == "up":
                            allow_up = False
                        else:
                            allow_down = False
                al_rec = snap.get(f"{mid}.allow_{dir_name}")
                if al_rec is not None:
                    a_ok, _, _ = self._is_good_fresh(al_rec, t_now, max_age)
                    if a_ok:
                        _tighten_expiry(al_rec, max_age)
                    a_val = _parse_strict_bool(al_rec.value) if a_ok else None
                    if a_val is False or (a_val is None and self.decision_mode == "advisory"):
                        if dir_name == "up":
                            allow_up = False
                        else:
                            allow_down = False

            # Strict ack verification (#554 legacy path) vs unified request-state & decision-clock record (#558 PR #570).
            ack_configured = bool(ms.get("ack") or ms.get("ack_required"))
            delay_ticks_m = int(ms.get("delay_ticks", 0) or 0)
            ack_rec = snap.get(f"{mid}.ack")
            regrant_at = self._last_write_regrant_at.get(mid)
            ack_superseded_by_regrant = bool(
                (not ack_configured)
                and ack_rec is not None
                and regrant_at is not None
                and ack_rec.sampled_at < regrant_at
            )

            # Evaluate legacy #554 ack check (used for unwired/legacy point tables and 2x2 cross-ablation baselines).
            legacy_ack_mode: str = "unconfigured_degraded"
            if ack_rec is not None and not ack_superseded_by_regrant:
                legacy_ack_mode = "verified"
                ack_fresh, _, ack_f_reason = self._is_good_fresh(ack_rec, t_now, ack_max_age)
                ack_str = str(ack_rec.value).strip().lower()
                if not ack_fresh:
                    event_driven_legacy = bool(
                        (not use_request_state_clock)
                        and (not ack_configured)
                        and (
                            str(ms.get("zero_delta_policy", "")) == "no_send"
                            or int(ms.get("period_ticks", 1) or 1) > 1
                        )
                    )
                    if (
                        event_driven_legacy
                        and ack_f_reason == "stale"
                        and ack_rec.quality == "good"
                        and ack_str in ("accepted", "partial", "1", "true")
                        and ack_rec.request_id is not None
                        and ack_rec.request_id in self._sent_req_timestamps.get(mid, {})
                        and (sent_rec is None or sent_rec.sampled_at <= ack_rec.sampled_at)
                    ):
                        legacy_ack_ok = True
                        legacy_ack_reason: Optional[str] = None
                    else:
                        legacy_ack_ok = False
                        legacy_ack_reason = f"ack_{ack_f_reason}"
                else:
                    if not (use_request_state_clock and self.request_state_unify_dispatch):
                        _tighten_expiry(ack_rec, ack_max_age)
                    if ack_str not in ("accepted", "partial", "1", "true"):
                        legacy_ack_ok = False
                        legacy_ack_reason = f"ack_{ack_str}"
                    elif (
                        delay_ticks_m > 0
                        and ack_rec.request_id is not None
                        and ack_rec.request_id in self._sent_req_timestamps.get(mid, {})
                    ):
                        sent_ts_match = self._sent_req_timestamps[mid][ack_rec.request_id]
                        if ack_rec.sampled_at < sent_ts_match:
                            legacy_ack_ok = False
                            legacy_ack_reason = "ack_older_than_sent"
                        else:
                            legacy_ack_ok = True
                            legacy_ack_reason = None
                    elif sent_rec is not None and ack_rec.sampled_at < sent_rec.sampled_at:
                        legacy_ack_ok = False
                        legacy_ack_reason = "ack_older_than_sent"
                    else:
                        expected_req_id: Optional[str] = None
                        if sent_rec is not None and sent_rec.request_id is not None:
                            expected_req_id = sent_rec.request_id
                        elif self.decision_mode == "advisory" and mid in self._last_advisory_decision_id:
                            expected_req_id = self._last_advisory_decision_id[mid]
                        if (
                            expected_req_id is not None
                            and ack_rec.request_id is not None
                            and ack_rec.request_id != expected_req_id
                        ):
                            legacy_ack_ok = False
                            legacy_ack_reason = "ack_request_id_mismatch"
                        else:
                            legacy_ack_ok = True
                            legacy_ack_reason = None
            elif ack_configured and self.decision_mode == "advisory":
                if bool(ms.get("ack_required")) or (sent_rec is not None):
                    legacy_ack_mode = "verified"
                    legacy_ack_ok = False
                    legacy_ack_reason = "ack_missing"
                else:
                    legacy_ack_mode = "unconfigured_degraded"
                    legacy_ack_ok = True
                    legacy_ack_reason = None
            else:
                legacy_ack_mode = "unconfigured_degraded"
                legacy_ack_ok = True
                legacy_ack_reason = None

            in_flight_busy = False
            if use_request_state_clock:
                ifp_m = str(ms.get("in_flight_policy") or "ordered_pipelined")
                ack_to_s = (
                    float(ms["ack_timeout_s"])
                    if ms.get("ack_timeout_s") is not None
                    else float(delay_ticks_m + 1) * self.period_s
                )
                rs = self._evaluate_mv_request_state(
                    mid, t_now, in_flight_policy=ifp_m, ack_timeout_s=ack_to_s
                )
                # View 1 (`mv_confirmed` — network history input):
                rs_confirmed = bool(
                    (not rs["is_unconfirmed"])
                    and rs["last_settled_ok"]
                    and (not rs["pending_timed_out"])
                    and write_ok
                    and mode_ok
                )
                # View 2 (`mv_issue_eligible` — execution-layer dispatch gate):
                if rs["is_unconfirmed"]:
                    rs_dispatch_ok = False
                    rs_dispatch_reason: Optional[str] = "unconfirmed_channel"
                elif rs["pending_timed_out"]:
                    rs_dispatch_ok = False
                    rs_dispatch_reason = "request_timeout"
                elif not rs["last_settled_ok"]:
                    rs_dispatch_ok = False
                    rs_dispatch_reason = f"ack_{rs['last_settled_status']}"
                else:
                    rs_dispatch_ok = True
                    rs_dispatch_reason = None

                if self.request_state_unify_dispatch:
                    ack_ok = rs_dispatch_ok
                    ack_reason = rs_dispatch_reason
                    in_flight_busy = bool(rs["single_in_flight_blocked"])
                    ack_mode = (
                        "verified"
                        if (
                            rs["last_settled_ts"] is not None
                            or rs["pending_count"] > 0
                            or rs["is_unconfirmed"]
                            or ack_configured
                        )
                        else "unconfigured_degraded"
                    )
                    if rs["oldest_pending_send_ts"] is not None:
                        pend_exp = rs["oldest_pending_send_ts"] + timedelta(seconds=ack_to_s)
                        if pend_exp < earliest_expiry:
                            earliest_expiry = pend_exp
                else:
                    ack_ok = legacy_ack_ok
                    ack_reason = legacy_ack_reason
                    in_flight_busy = False
                    ack_mode = legacy_ack_mode

                history_confirmed_ok = rs_confirmed if self.request_state_unify_history else legacy_ack_ok
                issue_eligible_diag = bool(
                    write_ok and mode_ok and write_window_open and ack_ok and (not in_flight_busy)
                )
                req_state_diag: dict[str, Any] = dict(
                    mode="request_state_clock",
                    in_flight_policy=ifp_m,
                    ack_timeout_s=ack_to_s,
                    pending_count=int(rs["pending_count"]),
                    pending_timed_out=bool(rs["pending_timed_out"]),
                    last_settled_ok=bool(rs["last_settled_ok"]),
                    last_settled_status=str(rs["last_settled_status"]),
                    last_settled_age_s=rs["last_settled_age_s"],
                    confirmed=bool(history_confirmed_ok),
                    issue_eligible=issue_eligible_diag,
                    single_in_flight_blocked=bool(in_flight_busy),
                    legacy_ack_reason=legacy_ack_reason,
                )
            else:
                ack_ok = legacy_ack_ok
                ack_reason = legacy_ack_reason
                ack_mode = legacy_ack_mode
                history_confirmed_ok = legacy_ack_ok
                req_state_diag = dict(
                    mode="legacy_ack",
                    in_flight_policy="ordered_pipelined",
                    ack_timeout_s=None,
                    pending_count=0,
                    pending_timed_out=False,
                    last_settled_ok=bool(ack_ok),
                    last_settled_status=("ok" if ack_ok else str(ack_reason or "rejected")),
                    last_settled_age_s=None,
                    confirmed=bool(history_confirmed_ok),
                    issue_eligible=bool(write_ok and mode_ok and write_window_open and ack_ok),
                    single_in_flight_blocked=False,
                    legacy_ack_reason=legacy_ack_reason,
                )

            # Unified ordered_pipelined delta-base & slew/travel anchoring:
            # When `in_flight_policy == "ordered_pipelined"` (and not explicit `resend_effective`)
            # and there is a verified real site/DCS `"sent"` in-flight command in the current
            # write-authority epoch, anchor delta-to-absolute-target conversion & available travel
            # on that verified in-flight target (NEVER on an unconfirmed prior network proposal!).
            # Policy observation encoding (`q_enc` / `gap` / `sat`) stays on `applied` (`base_val`).
            zdp_m = str(ms.get("zero_delta_policy") or "no_send")
            use_pipelined_inflight_base = bool(
                use_request_state_clock
                and ifp_m == "ordered_pipelined"
                and zdp_m != "resend_effective"
                and app_ok
                and base_val is not None
                and write_ok
                and mode_ok
                and ack_ok
                and (not in_flight_busy)
                and rs["pending_count"] > 0
                and rs["last_pending_target"] is not None
            )
            move_base: Optional[float] = (
                float(rs["last_pending_target"]) if use_pipelined_inflight_base else base_val
            )

            in_limits = (
                move_base is not None
                and (not limit_conflict)
                and (low_lim is None or move_base >= low_lim - 1e-9)
                and (high_lim is None or move_base <= high_lim + 1e-9)
            )
            if move_base is not None and (not limit_conflict) and (mv_lim_reason is None) and write_ok and mode_ok and ack_ok:
                dn_av, up_av = compute_v1_available_travel(
                    move_base,
                    low=low_lim,
                    high=high_lim,
                    max_step=ms.get("max_step"),
                    max_rate=ms.get("max_rate"),
                    elapsed_s=elapsed_s,
                    allow_down=allow_down,
                    allow_up=allow_up,
                )
            else:
                dn_av, up_av = 0.0, 0.0

            can_recover_oob = (not in_limits) and (not limit_conflict) and (dn_av > 1e-12 or up_av > 1e-12)

            reason: Optional[str] = None
            if cv_issues:
                reason = "cv_invalid:" + ",".join(cv_issues)
            elif mv_lim_reason is not None:
                reason = mv_lim_reason
            elif limit_conflict:
                reason = "limit_conflict"
            elif not app_ok or base_val is None:
                reason = f"applied_{app_reason}"
            elif not write_ok:
                reason = auth_reason
            elif not mode_ok:
                reason = mode_reason
            elif not ack_ok:
                reason = ack_reason
            elif (not in_limits) and (not can_recover_oob):
                reason = "base_out_of_limits"

            # Strict causal `req_eff` provenance (`obs_contract/v1` `sent_clipped_norm_delta`, #554/#558):
            # 1) Actual external `sent` event relative to its verified issue base (prior pending sent
            #    target under `ordered_pipelined` when a real command was already in flight, else prior
            #    `applied`): clamp((sent - sent_issue_base) / step, -1, 1)
            # 2) Confirmed clipped advisory delta ONLY in `advisory` mode when `applied` matches issued proposal:
            #    identical to `clamp(delta / step, -1, 1)` (NEVER raw unclipped travel fraction `1.0` at saturation)
            # 3) Proxy delta `(applied[t] - applied[t-1]) / step` (explicitly distinguished from `sent`)
            # 4) Unknown (`0.0`) — NEVER feeds unexecuted shadow/replay suggestions!
            prev_q = self._prev_applied.get(mid)
            sent_issue_base = prev_q
            if (
                use_request_state_clock
                and ifp_m == "ordered_pipelined"
                and zdp_m != "resend_effective"
                and sent_rec is not None
                and rs["latest_sent_rec"] is sent_rec
                and rs["latest_sent_was_pipelined_pending"]
                and rs["latest_sent_prev_pending_target"] is not None
            ):
                sent_issue_base = float(rs["latest_sent_prev_pending_target"])
            if sent_is_step_fresh and sent_val is not None and sent_issue_base is not None and ch.step > 0.0:
                req_eff = max(-1.0, min(1.0, (sent_val - sent_issue_base) / ch.step))
                req_source = "sent"
            elif (
                allow_advisory_memory
                and self.decision_mode == "advisory"
                and ack_ok
                and mid in self._last_advisory_move
                and mid in self._last_advisory_proposed
                and base_val is not None
                and abs(base_val - self._last_advisory_proposed[mid]) <= max(1e-5, 0.05 * ch.step)
            ):
                req_eff = self._last_advisory_move[mid]
                req_source = "advisory_confirmed_clipped"
            elif (
                allow_advisory_memory
                and self.decision_mode == "advisory"
                and delay_ticks_m > 0
                and self._last_advisory_status.get(mid) in ("hold", "unavailable")
            ):
                req_eff = 0.0
                req_source = "advisory_confirmed_clipped"
            elif prev_q is not None and base_val is not None and ch.step > 0.0:
                req_eff = max(-1.0, min(1.0, (base_val - prev_q) / ch.step))
                req_source = "applied_delta_proxy"
            else:
                req_eff = 0.0
                req_source = "unknown"

            # Fixed-initial-limits MV coordinate framing (`obs_contract/v1`), matching `AIOM4PublicController`.
            eff_lo_t = low_lim if low_lim is not None else float(rng[0])
            eff_hi_t = high_lim if high_lim is not None else float(rng[1])
            mv_width_t = max(0.0, eff_hi_t - eff_lo_t)
            cur_mid_mv = 0.5 * (eff_lo_t + eff_hi_t)
            cur_half_mv = 0.5 * max(mv_width_t, max(ch.step / 64.0, 1e-12))
            if mid not in self._mv_frames and (not limit_conflict):
                self._mv_frames[mid] = (cur_mid_mv, max(1e-12, cur_half_mv))
            mv_mid0, mv_half0 = self._mv_frames.get(mid, (cur_mid_mv, max(1e-12, cur_half_mv)))

            pinned_mv = mv_width_t <= 1e-9 * max(ch.step, 1e-12)
            write_auth_f = float(write_ok and mode_ok and (not limit_conflict) and (not pinned_mv))

            mv_states[mid] = dict(
                base=move_base,
                applied_base=base_val,
                actual=act_val,
                actual_source=eff_actual_source,
                port_feedback=port_fb,
                low=low_lim,
                high=high_lim,
                resolution=None if ms.get("resolution") is None else float(ms["resolution"]),
                max_step=ms.get("max_step"),
                max_rate=ms.get("max_rate"),
                allow_down=allow_down,
                allow_up=allow_up,
                unit=str(ms.get("unit", "")),
                down_avail=dn_av,
                up_avail=up_av,
                reason=reason,
                write_ok=write_ok and mode_ok,
                write_window_open=write_window_open,
                in_flight_busy=in_flight_busy,
                permission_status=perm_status,
                req_source=req_source,
                ack_ok=ack_ok,
                ack_reason=ack_reason,
                ack_mode=ack_mode,
                confirmed=history_confirmed_ok,
                request_state=req_state_diag,
                app_ok=app_ok,
                out_of_limits_recovery=can_recover_oob,
            )

            q_enc = base_val if base_val is not None else mv_mid0
            q_norm = (q_enc - mv_mid0) / mv_half0
            lo_mv_n = (eff_lo_t - mv_mid0) / mv_half0
            hi_mv_n = (eff_hi_t - mv_mid0) / mv_half0
            rate_n = ch.step / mv_half0
            sat_rec = snap.get(f"{mid}.sat")
            sat_sig_val: Optional[float] = None
            if sat_rec is not None:
                sat_ok_f, _, _ = self._is_good_fresh(sat_rec, t_now, act_max_age)
                if sat_ok_f:
                    try:
                        sv_f = float(sat_rec.value)
                        if math.isfinite(sv_f):
                            _tighten_expiry(sat_rec, act_max_age)
                            sat_sig_val = max(-1.0, min(1.0, sv_f))
                    except (TypeError, ValueError):
                        sat_sig_val = None

            if gap_subtractable:
                act_enc = act_val_cmd if act_val_cmd is not None else q_enc
                ach_norm = (act_enc - mv_mid0) / mv_half0
                seen_f = 1.0 if act_val_cmd is not None else 0.0
                if sat_sig_val is not None:
                    sat = sat_sig_val * seen_f
                else:
                    sat = ((1.0 if ach_norm >= hi_mv_n - 1e-3 else 0.0) - (1.0 if ach_norm <= lo_mv_n + 1e-3 else 0.0)) * seen_f
                gap = (q_norm - ach_norm) * seen_f
            else:
                # Incompatible units or secondary final-element (`valve_position` on `pid_sp`):
                # NEVER subtract in command coordinates and NEVER compare against command `[lo, hi]` (#558).
                gap = 0.0
                seen_f = 0.0
                act_rng = pcap["actual_range"]
                if act_val is not None and act_rng is not None:
                    a_lo, a_hi = act_rng
                    a_mid = 0.5 * (a_lo + a_hi)
                    a_half = max(1e-12, 0.5 * (a_hi - a_lo))
                    act_rel = (act_val - a_mid) / a_half
                    sat = (1.0 if act_rel >= 1.0 - 1e-3 else 0.0) - (1.0 if act_rel <= -1.0 + 1e-3 else 0.0)
                else:
                    sat = 0.0
            role_code = self.obs_contract.mv_role_code(str(ms["kind"]))

            row_enc.append(
                [
                    q_norm,
                    float(app_ok),
                    max(0.0, app_age),
                    req_eff,
                    gap,
                    seen_f,
                    sat,
                    float(history_confirmed_ok),
                    write_auth_f,
                    role_code,
                ]
            )
            mv_spec_w = 0.0 if use_legacy_cv else 0.03
            spec_enc.append(
                _pad_spec(
                    [
                        max(-16.0, min(16.0, lo_mv_n)),
                        max(-16.0, min(16.0, hi_mv_n)),
                        max(0.0, min(16.0, rate_n)),
                        mv_spec_w,
                        0.0,
                        0.0,
                    ]
                )
            )

        return row_enc, spec_enc, mv_states, earliest_expiry, new_applied

    def _backfill_causal_history_before(
        self,
        t_now: datetime,
        *,
        decision_timestamps: Optional[Sequence[str | datetime]] = None,
    ) -> None:
        """Materialize unrecorded prior causal ticks before `t_now` (`explicit_timestamps_or_t_now_anchored_period`).

        Rules (#554/#558, FMI 3.0.2 integer-step anchor counting):
          - When explicit `decision_timestamps` are passed or registered, evaluate those exact timestamps
            strictly within `(prev_as_of, t_now)`.
          - Otherwise, anchor every periodic step `k` directly at the authoritative decision timestamp `t_now`
            using exact integer-step rational arithmetic `t_k = t_now - round(k * Fraction(period_s) * 1e6) us`
            (NEVER forward-stepping from `t_first_vis`, avoiding 1-microsecond fractional-period drift).
          - Strictly enforces `available_at <= tk` with zero tolerance relaxation.
        """
        vis_events = [
            (sig, rec)
            for sig, rec in self._events
            if rec.available_at <= t_now and rec.sampled_at <= t_now
        ]

        explicit_ts: Optional[list[datetime]] = None
        if decision_timestamps is not None:
            explicit_ts = sorted({parse_iso8601(ts) for ts in decision_timestamps})
        elif self._registered_decision_timestamps and (
            self._prev_as_of is None or self._registered_decision_timestamps[-1] > self._prev_as_of
        ):
            explicit_ts = self._registered_decision_timestamps

        grid: list[datetime] = []
        if explicit_ts is not None:
            grid = [
                tk
                for tk in explicit_ts
                if tk < t_now and (self._prev_as_of is None or tk > self._prev_as_of)
            ]
        else:
            if not vis_events:
                return
            t_min = min(rec.sampled_at for _, rec in vis_events)
            t_first_vis = min(rec.available_at for _, rec in vis_events)
            max_hist_ticks = max(
                256,
                int(self.obs_contract.window) * (1 + int(self.obs_contract.max_archive_k)) + 8,
            )
            one_period_td = _period_step_timedelta(self.period_s, 1)
            min_cutoff = t_min - one_period_td + timedelta(microseconds=1)
            k = 1
            while k <= max_hist_ticks:
                tk = t_now - _period_step_timedelta(self.period_s, k)
                if self._prev_as_of is not None and tk <= self._prev_as_of + timedelta(microseconds=1):
                    break
                if tk < min_cutoff:
                    break
                if tk >= t_first_vis:
                    grid.append(tk)
                k += 1
            grid.reverse()
        if not grid:
            return

        # O(E log E + T) incremental causal sweep: identical snapshot semantics to `_causal_snapshot(tk)`
        # because `ingest()` enforces `sampled_at <= available_at` on every event.
        ordered = sorted(vis_events, key=lambda item: (item[1].available_at, item[1].order_idx))
        running_snap: dict[str, _LatestSignal] = {}
        cursor = 0
        n_ord = len(ordered)
        for tk in grid:
            while cursor < n_ord and ordered[cursor][1].available_at <= tk:
                sig, rec = ordered[cursor]
                cursor += 1
                prev = running_snap.get(sig)
                if prev is None:
                    running_snap[sig] = rec
                else:
                    key_new = (rec.sampled_at, rec.available_at, rec.sequence, rec.order_idx)
                    key_old = (prev.sampled_at, prev.available_at, prev.sequence, prev.order_idx)
                    if key_new >= key_old:
                        running_snap[sig] = rec
            row_k, _, _, _, app_k = self._build_tick_state(
                tk, self.period_s, allow_advisory_memory=False, snap_override=running_snap
            )
            self._history_rows.append(row_k)
            self._history_timestamps.append(tk)
            for mid, val in app_k.items():
                self._prev_applied[mid] = val
            self._prev_as_of = tk

    def suggest(
        self,
        as_of: str | datetime,
        *,
        decision_id: Optional[str] = None,
        decision_timestamps: Optional[Sequence[str | datetime]] = None,
    ) -> dict[str, Any]:
        """Produce one `aio.control/v1` decision at `as_of` (idempotent on same `as_of`)."""
        t_now = parse_iso8601(as_of)
        if t_now in self._cached_decisions:
            return dict(self._cached_decisions[t_now])
        if self._prev_as_of is not None and t_now < self._prev_as_of:
            raise ValueError(
                f"Non-monotonic decision time: as_of={format_iso8601(t_now)} < prev={format_iso8601(self._prev_as_of)}"
            )

        # Materialize any bulk-ingested historical ticks chronologically BEFORE encoding `t_now` (#554/#558).
        self._backfill_causal_history_before(t_now, decision_timestamps=decision_timestamps)

        elapsed_s = (
            self.period_s
            if self._prev_as_of is None
            else min(self.period_s, max(0.0, (t_now - self._prev_as_of).total_seconds()))
        )
        row_enc, spec_enc, mv_states, earliest_expiry, new_applied = self._build_tick_state(
            t_now, elapsed_s, allow_advisory_memory=True
        )
        self._history_rows.append(row_enc)
        self._history_timestamps.append(t_now)
        self._last_spec_enc = [list(r) for r in spec_enc]
        self._last_mv_states = mv_states

        # 4. Run neural policy (pure forward pass, zero formulas!) or caller-supplied test policy.
        raw_actions = self._infer_raw_actions(t_now, spec_enc)

        # 5. Assemble per-MV `aio.control/v1` output using exact directional travel & quantization.
        dec_id = decision_id or f"d-{self._decision_seq + 1}"
        any_mv_invalid = any(st["reason"] is not None for st in mv_states.values())
        moves_out: dict[str, dict[str, Any]] = {}
        for j, mid in enumerate(self._mv_ids):
            st = mv_states[mid]
            r_block = st["reason"]
            if r_block is None and (not self.allow_independent_mv) and any_mv_invalid:
                r_block = "peer_mv_unavailable"
            if r_block is not None:
                moves_out[mid] = dict(
                    status="unavailable",
                    base=None if st["base"] is None else round(st["base"], 10),
                    move=None,
                    delta=None,
                    proposed=None,
                    unit=st["unit"],
                    reason=r_block,
                )
                self._last_advisory_move.pop(mid, None)
                self._last_advisory_model_action.pop(mid, None)
                self._last_advisory_proposed.pop(mid, None)
                self._last_advisory_decision_id.pop(mid, None)
                continue

            if not bool(st.get("write_window_open", True)):
                mv_entry = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason="write_window_closed",
                )
                if st["permission_status"] == "unknown_read_only":
                    mv_entry["permission_status"] = "unknown_read_only"
                moves_out[mid] = mv_entry
                if self.decision_mode == "advisory":
                    self._last_advisory_move[mid] = 0.0
                    self._last_advisory_model_action[mid] = 0.0
                    self._last_advisory_proposed[mid] = float(st["base"])
                    self._last_advisory_decision_id[mid] = dec_id
                continue

            if bool(st.get("in_flight_busy", False)):
                mv_entry = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason="in_flight_busy",
                )
                if st["permission_status"] == "unknown_read_only":
                    mv_entry["permission_status"] = "unknown_read_only"
                moves_out[mid] = mv_entry
                if self.decision_mode == "advisory":
                    self._last_advisory_move[mid] = 0.0
                    self._last_advisory_model_action[mid] = 0.0
                    self._last_advisory_proposed[mid] = float(st["base"])
                    self._last_advisory_decision_id[mid] = dec_id
                continue

            a_j = float(raw_actions[j])
            if not math.isfinite(a_j):
                moves_out[mid] = dict(
                    status="unavailable",
                    base=round(st["base"], 10),
                    move=None,
                    delta=None,
                    proposed=None,
                    unit=st["unit"],
                    reason="non_finite_policy_output",
                )
                self._last_advisory_move.pop(mid, None)
                self._last_advisory_model_action.pop(mid, None)
                self._last_advisory_proposed.pop(mid, None)
                self._last_advisory_decision_id.pop(mid, None)
                continue

            if self.policy_output_kind == "m4_latent":
                dec_a = float(m4_decode(torch.tensor(a_j, dtype=torch.float32), self.deadband).item())
                mig = legacy_m4_action_to_v1_move(
                    self._mv_channels[mid],
                    applied_base=st["base"],
                    raw_action=dec_a,
                    elapsed_s=elapsed_s,
                    low=st["low"],
                    high=st["high"],
                    max_rate=st["max_rate"],
                    max_step=st["max_step"],
                    allow_down=st["allow_down"],
                    allow_up=st["allow_up"],
                )
                if mig["status"] == "unavailable":
                    moves_out[mid] = dict(
                        status="unavailable",
                        base=mig["base"],
                        move=None,
                        delta=None,
                        proposed=None,
                        unit=st["unit"],
                        reason=mig["reason"],
                    )
                    self._last_advisory_move.pop(mid, None)
                    self._last_advisory_model_action.pop(mid, None)
                    self._last_advisory_proposed.pop(mid, None)
                    self._last_advisory_decision_id.pop(mid, None)
                elif mig["status"] == "hold":
                    h_reason = mig["reason"]
                    if dec_a > 0.0 and not st["allow_up"]:
                        h_reason = "blocked_by_direction_inhibit"
                    elif dec_a < 0.0 and not st["allow_down"]:
                        h_reason = "blocked_by_direction_inhibit"
                    mv_entry: dict[str, Any] = dict(
                        status="hold",
                        base=mig["base"],
                        move=0.0,
                        delta=0.0,
                        proposed=mig["proposed"],
                        unit=st["unit"],
                        reason=h_reason,
                    )
                    if st["permission_status"] == "unknown_read_only":
                        mv_entry["permission_status"] = "unknown_read_only"
                    moves_out[mid] = mv_entry
                    if self.decision_mode == "advisory":
                        self._last_advisory_move[mid] = 0.0
                        self._last_advisory_model_action[mid] = 0.0
                        self._last_advisory_proposed[mid] = float(mig["proposed"])
                        self._last_advisory_decision_id[mid] = dec_id
                else:
                    mv_entry = dict(
                        status="suggest",
                        base=mig["base"],
                        move=mig["move"],
                        delta=mig["delta"],
                        proposed=mig["proposed"],
                        unit=st["unit"],
                    )
                    if st["permission_status"] == "unknown_read_only":
                        mv_entry["permission_status"] = "unknown_read_only"
                    moves_out[mid] = mv_entry
                    if self.decision_mode == "advisory":
                        ch_step = float(self._mv_channels[mid].step)
                        clipped_norm_delta = (
                            max(-1.0, min(1.0, float(mig["delta"]) / ch_step)) if ch_step > 0.0 else 0.0
                        )
                        self._last_advisory_move[mid] = clipped_norm_delta
                        self._last_advisory_model_action[mid] = clipped_norm_delta
                        self._last_advisory_proposed[mid] = float(mig["proposed"])
                        self._last_advisory_decision_id[mid] = dec_id
                continue

            a_j = max(-1.0, min(1.0, a_j))

            if st["down_avail"] <= 1e-12 and st["up_avail"] <= 1e-12:
                mv_entry = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason="zero_available_travel",
                )
                if st["permission_status"] == "unknown_read_only":
                    mv_entry["permission_status"] = "unknown_read_only"
                moves_out[mid] = mv_entry
                if self.decision_mode == "advisory":
                    self._last_advisory_move[mid] = 0.0
                    self._last_advisory_model_action[mid] = 0.0
                    self._last_advisory_proposed[mid] = float(st["base"])
                    self._last_advisory_decision_id[mid] = dec_id
                continue

            proposed, delta, q_reason = apply_v1_move(
                st["base"],
                a_j,
                down_avail=st["down_avail"],
                up_avail=st["up_avail"],
                low=st["low"],
                high=st["high"],
                resolution=st["resolution"],
            )
            if abs(delta) <= 1e-12:
                if a_j > 0.0 and not st["allow_up"]:
                    q_reason = "blocked_by_direction_inhibit"
                elif a_j < 0.0 and not st["allow_down"]:
                    q_reason = "blocked_by_direction_inhibit"
                mv_entry = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason=q_reason or "active_hold",
                )
                if st["permission_status"] == "unknown_read_only":
                    mv_entry["permission_status"] = "unknown_read_only"
                moves_out[mid] = mv_entry
                if self.decision_mode == "advisory":
                    self._last_advisory_move[mid] = 0.0
                    self._last_advisory_model_action[mid] = 0.0
                    self._last_advisory_proposed[mid] = float(st["base"])
                    self._last_advisory_decision_id[mid] = dec_id
            else:
                eff_move = (delta / st["up_avail"]) if delta > 0.0 else (delta / st["down_avail"])
                eff_move = round(max(-1.0, min(1.0, eff_move)), 8)
                mv_entry = dict(
                    status="suggest",
                    base=round(st["base"], 10),
                    move=eff_move,
                    delta=delta,
                    proposed=proposed,
                    unit=st["unit"],
                )
                if st["permission_status"] == "unknown_read_only":
                    mv_entry["permission_status"] = "unknown_read_only"
                moves_out[mid] = mv_entry
                if self.decision_mode == "advisory":
                    ch_step = float(self._mv_channels[mid].step)
                    clipped_norm_delta = (
                        max(-1.0, min(1.0, float(delta) / ch_step)) if ch_step > 0.0 else 0.0
                    )
                    self._last_advisory_move[mid] = clipped_norm_delta
                    self._last_advisory_model_action[mid] = clipped_norm_delta
                    self._last_advisory_proposed[mid] = float(proposed)
                    self._last_advisory_decision_id[mid] = dec_id

        for mid, val in new_applied.items():
            self._prev_applied[mid] = val
        if self.decision_mode == "advisory":
            for mid, mv_out in moves_out.items():
                self._last_advisory_status[mid] = str(mv_out["status"])

        self._prev_as_of = t_now
        self._decision_seq += 1
        out = dict(
            id=self.site_id,
            revision=self.revision,
            model=self.model_name,
            interface_version=INTERFACE_VERSION,
            adapter_version=ADAPTER_VERSION,
            input_transform_version=self.obs_contract.version,
            decision_id=dec_id,
            as_of=format_iso8601(t_now),
            valid_until=format_iso8601(max(t_now, earliest_expiry)),
            decision_mode=self.decision_mode,
            ack_modes={mid: st["ack_mode"] for mid, st in mv_states.items()},
            req_sources={mid: st["req_source"] for mid, st in mv_states.items()},
            request_states={mid: dict(st["request_state"]) for mid, st in mv_states.items()},
            port_feedback={mid: dict(st["port_feedback"]) for mid, st in mv_states.items()},
            moves=moves_out,
        )
        self._cached_decisions[t_now] = out
        return dict(out)

    @torch.no_grad()
    def _infer_raw_actions(self, as_of: datetime, spec_enc: list[list[float]]) -> list[float]:
        nm = len(self._mv_ids)
        if self.policy is None:
            return [0.0] * nm
        if callable(self.policy) and not isinstance(self.policy, torch.nn.Module):
            return [float(x) for x in self.policy(self._history_rows, spec_enc, as_of)]

        nc = len(self._cv_ids) + len(self._dv_ids)
        prior_t = self._causal_prior(as_of)
        if self._ctx_engine is not None:
            mu_list, meta = self._ctx_engine.infer(
                self._history_rows,
                spec_enc,
                prior_t,
                self.period_s,
                nc=nc,
            )
            self._last_infer_meta = meta
            return mu_list

        # Generic torch.nn.Module fallback (non-DirectPolicy custom module).
        cfg = self.policy.cfg
        dev = next(self.policy.parameters()).device
        w = int(cfg.window)
        fast_n = int(cfg.fast)
        hist_len = w + 1
        rows = self._history_rows
        if len(rows) >= hist_len:
            h_list = rows[-hist_len:]
        else:
            pad = [rows[0]] * (hist_len - len(rows))
            h_list = pad + rows
        h_t = torch.tensor(h_list, dtype=torch.float32, device=dev).unsqueeze(0)
        fast_rows = h_list[-(fast_n + 1) :]
        fast_seq = torch.tensor(fast_rows, dtype=torch.float32, device=dev).unsqueeze(0)
        spec_t = torch.tensor(spec_enc, dtype=torch.float32, device=dev).unsqueeze(0)
        from aio.m4.core import fast_inputs

        fast_feat = fast_inputs(fast_seq, spec_t, nc, spec_dim=cfg.spec_dim).unsqueeze(1)
        dt_t = torch.tensor([self.period_s], dtype=torch.float32, device=dev)
        mu = self.policy(h_t, dt_t, prior_t.to(device=dev).unsqueeze(0), fast_feat, None)
        return [float(x) for x in mu[0, 0].detach().cpu().tolist()]


__all__ = [
    "INTERFACE_VERSION",
    "ADAPTER_VERSION",
    "ACTUAL_SOURCES",
    "REQ_SOURCES",
    "BACKFILL_GRID_RULE",
    "FOUR_WAY_FIELD_MAPPING",
    "ControlV1Capabilities",
    "ControlV1Session",
    "parse_iso8601",
    "format_iso8601",
    "compute_v1_available_travel",
    "apply_v1_move",
    "legacy_m4_action_to_v1_move",
]
