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

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Mapping, Optional, Sequence

import torch

from aio.m4.core import decode as m4_decode
from aio.m4.handoff import Channel, bounded as legacy_bounded

INTERFACE_VERSION: str = "aio.control/v1"
ADAPTER_VERSION: str = "m4-control-v1-adapter/1.2.0"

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
        "applied",
        "actual",
        "pid_output",
        "mode",
        "write_allowed",
        "unit",
        "enabled",
        "range",
        "limits",
        "max_step",
        "max_rate",
        "resolution",
        "max_age_s",
    }
)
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
    """
    if not (math.isfinite(base) and math.isfinite(elapsed_s) and elapsed_s >= 0.0):
        return 0.0, 0.0
    if low is not None and base < low - 1e-9:
        return 0.0, 0.0
    if high is not None and base > high + 1e-9:
        return 0.0, 0.0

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

    down_avail = (min(dn_terms) if dn_terms else 0.0) if allow_down else 0.0
    up_avail = (min(up_terms) if up_terms else 0.0) if allow_up else 0.0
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

    if resolution is not None:
        res = float(resolution)
        if not math.isfinite(res) or res <= 0.0:
            raise ValueError(f"resolution must be finite > 0, got {resolution!r}")
        origin = float(low) if low is not None else 0.0
        # Furthest legal grid point in target direction NOT exceeding |delta_raw| from base.
        eps = 1e-10 * max(1.0, abs(base), res)
        if delta_raw > 0.0:
            hi_bound = base + delta_raw
            if high is not None:
                hi_bound = min(hi_bound, float(high))
            idx = math.floor((hi_bound - origin + eps) / res)
            cand = origin + idx * res
            if cand < base - eps:
                cand = base
        elif delta_raw < 0.0:
            lo_bound = base + delta_raw
            if low is not None:
                lo_bound = max(lo_bound, float(low))
            idx = math.ceil((lo_bound - origin - eps) / res)
            cand = origin + idx * res
            if cand > base + eps:
                cand = base
        else:
            cand = base
        # Check operating limits cleanly
        if low is not None and cand < float(low) - eps:
            cand = base
        if high is not None and cand > float(high) + eps:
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
    Zero travel never divides by zero.
    """
    if not (math.isfinite(applied_base) and math.isfinite(raw_action)):
        return dict(status="unavailable", base=None, move=None, delta=None, proposed=None, reason="non_finite_input")
    if applied_base < channel.lo - 1e-9 or applied_base > channel.hi + 1e-9:
        return dict(status="unavailable", base=None, move=None, delta=None, proposed=None, reason="base_out_of_limits")

    step_spec = channel.step if max_step is None else max_step
    down_avail, up_avail = compute_v1_available_travel(
        applied_base,
        low=channel.lo,
        high=channel.hi,
        max_step=step_spec,
        max_rate=max_rate,
        elapsed_s=elapsed_s,
        allow_down=allow_down,
        allow_up=allow_up,
    )
    if down_avail <= 1e-12 and up_avail <= 1e-12:
        return dict(
            status="hold",
            base=round(applied_base, 10),
            move=0.0,
            delta=0.0,
            proposed=round(applied_base, 10),
            reason="zero_available_travel",
        )

    # First reconstruct the legacy model's feasible engineering proposal via `legacy_bounded`.
    legacy_prop = legacy_bounded(channel, applied_base, raw_action)
    if legacy_prop is None:
        return dict(
            status="unavailable",
            base=round(applied_base, 10),
            move=None,
            delta=None,
            proposed=None,
            reason="unsupported_quantization_or_off_grid",
        )
    # Clamp reconstructed delta within directional v1 available travel (respecting max_rate & dir step).
    raw_delta = legacy_prop - applied_base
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
        low=channel.lo,
        high=channel.hi,
        resolution=channel.quantum,
    )
    if abs(delta) <= 1e-12:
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
    """Explicit model-package capability declaration required by Issue #554."""

    interface_version: str = INTERFACE_VERSION
    adapter_version: str = ADAPTER_VERSION
    modes_supported: tuple[str, ...] = ("replay", "shadow", "advisory")
    read_only_modes: tuple[str, ...] = ("replay", "shadow")
    advisory_modes: tuple[str, ...] = ("advisory",)
    used_by_policy: tuple[str, ...] = (
        "cv.pv",
        "cv.target",
        "cv.zone",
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
        "mv.sent",
        "mv.ack",
        "mv.mode",
        "mv.write_allowed",
        "mv.max_rate",
        "mv.resolution",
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

    def to_dict(self) -> dict[str, Any]:
        return dict(
            interface_version=self.interface_version,
            adapter_version=self.adapter_version,
            modes_supported=list(self.modes_supported),
            read_only_modes=list(self.read_only_modes),
            advisory_modes=list(self.advisory_modes),
            used_by_policy=list(self.used_by_policy),
            handled_by_adapter=list(self.handled_by_adapter),
            telemetry_only=list(self.telemetry_only),
            ignored_optional=list(self.ignored_optional),
            unsupported_critical=list(self.unsupported_critical),
        )


@dataclass
class _LatestSignal:
    value: Any
    sampled_at: datetime
    available_at: datetime
    quality: str
    sequence: int
    order_idx: int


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
        for mv_id, mv_s in self.mv_specs.items():
            if mv_s.get("kind") not in ("pid_sp", "direct"):
                raise ValueError(f"mv.{mv_id}.kind must be 'pid_sp' or 'direct', got {mv_s.get('kind')!r}")
            if decision_mode == "advisory" and not mv_s.get("command"):
                raise ValueError(f"mv.{mv_id}.command write address is required in advisory mode")

        self.links_raw: list[dict[str, Any]] = [dict(x) for x in (point_table.get("links") or ())]
        self.policy = policy
        self.model_name = str(model_name_str)
        self.decision_mode = str(decision_mode)
        self.allow_independent_mv = bool(allow_independent_mv)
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
        self.capabilities = ControlV1Capabilities()

        self._cv_ids: tuple[str, ...] = tuple(self.cv_specs.keys())
        self._dv_ids: tuple[str, ...] = tuple(self.dv_specs.keys())
        self._mv_ids: tuple[str, ...] = tuple(self.mv_specs.keys())

        # Internal site-isolated causal event log & state
        self._events: list[tuple[str, _LatestSignal]] = []
        self._event_counter: int = 0
        self._history_rows: list[list[list[float]]] = []
        self._prev_as_of: Optional[datetime] = None
        self._prev_applied: dict[str, float] = {}
        self._last_advisory_move: dict[str, float] = {}
        self._last_advisory_proposed: dict[str, float] = {}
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
                nom_step = 0.1 * (hi - lo)
            res = None if mv_s.get("resolution") is None else float(mv_s["resolution"])
            self._mv_channels[mv_id] = Channel(
                name=mv_id,
                role="direct" if mv_s["kind"] == "direct" else "sp",
                units=str(mv_s.get("unit", "")),
                lo=lo,
                hi=hi,
                step=nom_step,
                quantum=res,
                seconds_stale=float(mv_s.get("max_age_s", self.default_max_age_s)),
            )

    def clear_context(self) -> None:
        """Clear runtime history & cached decisions while keeping site binding intact."""
        self._events.clear()
        self._event_counter = 0
        self._history_rows.clear()
        self._prev_as_of = None
        self._prev_applied.clear()
        self._last_advisory_move.clear()
        self._last_advisory_proposed.clear()
        self._cached_decisions.clear()
        self._decision_seq = 0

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
            rec = _LatestSignal(
                value=ev["value"],
                sampled_at=sampled,
                available_at=avail,
                quality=str(ev.get("quality", "good")).lower(),
                sequence=int(ev.get("sequence", 0)),
                order_idx=self._event_counter,
            )
            self._event_counter += 1
            self._events.append((sig, rec))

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
        """Build `(C+D, M, 3)` prior tensor using ONLY links with `known_at <= as_of` (when given)."""
        nc_all = len(self._cv_ids) + len(self._dv_ids)
        nm = len(self._mv_ids)
        prior = torch.zeros((nc_all, nm, 3), dtype=torch.float32)
        # Default: CV-MV edges unknown direction with possible_link=1; DV-MV strictly possible_link=0.
        prior[: len(self._cv_ids), :, 0] = 1.0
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
                prior[ci, mj] = torch.tensor([0.0, 0.0, 0.0])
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
    ) -> tuple[
        list[list[float]],
        list[list[float]],
        dict[str, dict[str, Any]],
        datetime,
        dict[str, float],
    ]:
        """Causally materialize ONE tick's encoded row, spec, MV states, expiry, and applied values at `t_now`.

        Shared identically by bulk historical backfill and live tick-by-tick `suggest()` so bulk `ingest`
        and step-by-step observation of an external controller produce BIT-EXACT identical tensors (#554).
        In shadow/replay mode, unexecuted shadow suggestions NEVER enter `req_eff`.
        """
        snap = self._causal_snapshot(t_now)
        earliest_expiry = t_now + timedelta(seconds=self.ttl_s)
        cv_issues: list[str] = []
        row_enc: list[list[float]] = []
        spec_enc: list[list[float]] = []

        # 1. Inspect critical CV signals & dynamic limits/target conflicts.
        for cid in self._cv_ids:
            cs = self.cv_specs[cid]
            max_age = float(cs.get("max_age_s", self.default_max_age_s))
            rng = cs.get("range", [0.0, 100.0])
            r_lo, r_hi = float(rng[0]), float(rng[1])
            half = max(1e-6, 0.5 * (r_hi - r_lo))
            mid = 0.5 * (r_lo + r_hi)
            c_lims = cs.get("limits") or {}
            c_lim_lo = None if c_lims.get("low") is None else float(c_lims["low"])
            c_lim_hi = None if c_lims.get("high") is None else float(c_lims["high"])

            pv_rec = snap.get(f"{cid}.pv")
            pv_ok, pv_age, pv_reason = self._is_good_fresh(pv_rec, t_now, max_age)
            if pv_ok and pv_rec is not None:
                pv_val = float(pv_rec.value)
                if not math.isfinite(pv_val):
                    pv_ok, pv_reason = False, "non_finite_pv"
                else:
                    exp_t = pv_rec.sampled_at + timedelta(seconds=max_age)
                    if exp_t < earliest_expiry:
                        earliest_expiry = exp_t
            else:
                pv_val = mid

            zone = cs.get("zone")
            if zone is not None:
                z_lo = float(zone["low"]) if zone.get("low") is not None else (c_lim_lo if c_lim_lo is not None else r_lo)
                z_hi = float(zone["high"]) if zone.get("high") is not None else (c_lim_hi if c_lim_hi is not None else r_hi)
                ref_val = 0.5 * (z_lo + z_hi)
                tol_val = max(1e-6, 0.5 * (z_hi - z_lo))
                is_zone = 1.0
            else:
                tgt_rec = snap.get(f"{cid}.target")
                if tgt_rec is not None:
                    t_ok, _, t_reason = self._is_good_fresh(tgt_rec, t_now, max_age)
                    if t_ok:
                        cand_ref = float(tgt_rec.value)
                        if not math.isfinite(cand_ref):
                            t_ok, t_reason = False, "non_finite"
                    ref_val = float(tgt_rec.value) if t_ok else float(cs.get("target", mid))
                    if not t_ok:
                        cv_issues.append(f"{cid}:target_{t_reason}")
                elif "target" in cs and cs["target"] is not None:
                    ref_val = float(cs["target"])
                else:
                    ref_val = mid
                    cv_issues.append(f"{cid}:missing_target")
                if (c_lim_lo is not None and ref_val < c_lim_lo - 1e-9) or (
                    c_lim_hi is not None and ref_val > c_lim_hi + 1e-9
                ):
                    cv_issues.append(f"{cid}:target_outside_limits")
                tol_val = float(cs.get("tolerance", 0.05 * half))
                is_zone = 0.0

            if not pv_ok:
                cv_issues.append(f"{cid}:{pv_reason}")

            row_enc.append([(pv_val - mid) / half, float(pv_ok), pv_age, (ref_val - mid) / half, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            spec_enc.append([-1.0, 1.0, tol_val / half, float(cs.get("priority", 1.0)), is_zone, 0.0])

        # 2. Inspect read-only DV signals.
        for did in self._dv_ids:
            ds = self.dv_specs[did]
            max_age = float(ds.get("max_age_s", self.default_max_age_s))
            rng = ds.get("range", [0.0, 100.0])
            r_lo, r_hi = float(rng[0]), float(rng[1])
            half = max(1e-6, 0.5 * (r_hi - r_lo))
            mid = 0.5 * (r_lo + r_hi)
            dv_rec = snap.get(f"{did}.pv")
            dv_ok, dv_age, _ = self._is_good_fresh(dv_rec, t_now, max_age)
            dv_val = float(dv_rec.value) if (dv_ok and dv_rec is not None and math.isfinite(float(dv_rec.value))) else mid
            val_n = (dv_val - mid) / half if dv_ok else 0.0
            row_enc.append([val_n, float(dv_ok), dv_age, val_n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            spec_enc.append([-1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        # 3. Inspect every MV (`sent`, `applied`, `actual`, `ack`, `mode`, `write_allowed`, directional inhibit).
        mv_states: dict[str, dict[str, Any]] = {}
        new_applied: dict[str, float] = {}
        for mid in self._mv_ids:
            ms = self.mv_specs[mid]
            ch = self._mv_channels[mid]
            max_age = float(ms.get("max_age_s", self.default_max_age_s))
            lims = ms.get("limits") or {}
            low_lim = None if lims.get("low") is None else float(lims["low"])
            high_lim = None if lims.get("high") is None else float(lims["high"])

            app_rec = snap.get(f"{mid}.applied")
            app_ok, app_age, app_reason = self._is_good_fresh(app_rec, t_now, max_age)
            base_val = float(app_rec.value) if (app_ok and app_rec is not None) else None
            if base_val is not None and not math.isfinite(base_val):
                app_ok, base_val, app_reason = False, None, "non_finite_applied"
            if app_ok and app_rec is not None:
                exp_t = app_rec.sampled_at + timedelta(seconds=max_age)
                if exp_t < earliest_expiry:
                    earliest_expiry = exp_t
                if base_val is not None:
                    new_applied[mid] = base_val

            sent_rec = snap.get(f"{mid}.sent")
            sent_ok, _, _ = self._is_good_fresh(sent_rec, t_now, max_age)
            sent_val = float(sent_rec.value) if (sent_ok and sent_rec is not None and math.isfinite(float(sent_rec.value))) else None

            act_rec = snap.get(f"{mid}.actual")
            act_ok, _, _ = self._is_good_fresh(act_rec, t_now, max_age)
            act_val = float(act_rec.value) if (act_ok and act_rec is not None and math.isfinite(float(act_rec.value))) else None

            wa_rec = snap.get(f"{mid}.write_allowed")
            perm_status = "verified_allowed"
            if wa_rec is not None:
                wa_ok, _, wa_reason = self._is_good_fresh(wa_rec, t_now, max_age)
                if not wa_ok:
                    write_ok = False
                    perm_status = f"unknown_{wa_reason}"
                    auth_reason = f"write_allowed_{wa_reason}"
                else:
                    parsed_wa = _parse_strict_bool(wa_rec.value)
                    if parsed_wa is True:
                        write_ok = True
                        auth_reason = None
                    elif parsed_wa is False:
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
                m_fresh, _, m_f_reason = self._is_good_fresh(mode_rec, t_now, max_age)
                if not m_fresh:
                    mode_ok = False
                    mode_reason = f"mode_{m_f_reason}"
                else:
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

            allow_up = True
            allow_down = True
            for dir_name in ("up", "down"):
                inh_rec = snap.get(f"{mid}.inhibit_{dir_name}")
                if inh_rec is not None:
                    i_ok, _, _ = self._is_good_fresh(inh_rec, t_now, max_age)
                    i_val = _parse_strict_bool(inh_rec.value) if i_ok else None
                    if i_val is True or (i_val is None and self.decision_mode == "advisory"):
                        if dir_name == "up":
                            allow_up = False
                        else:
                            allow_down = False
                al_rec = snap.get(f"{mid}.allow_{dir_name}")
                if al_rec is not None:
                    a_ok, _, _ = self._is_good_fresh(al_rec, t_now, max_age)
                    a_val = _parse_strict_bool(al_rec.value) if a_ok else None
                    if a_val is False or (a_val is None and self.decision_mode == "advisory"):
                        if dir_name == "up":
                            allow_up = False
                        else:
                            allow_down = False

            ack_rec = snap.get(f"{mid}.ack")
            if ack_rec is not None:
                ack_str = str(ack_rec.value).strip().lower()
                ack_ok = ack_str in ("accepted", "partial", "1", "true")
                ack_reason = None if ack_ok else f"ack_{ack_str}"
            else:
                ack_ok = True
                ack_reason = None

            in_limits = (
                base_val is not None
                and (low_lim is None or base_val >= low_lim - 1e-9)
                and (high_lim is None or base_val <= high_lim + 1e-9)
            )
            reason: Optional[str] = None
            if cv_issues:
                reason = "cv_invalid:" + ",".join(cv_issues)
            elif not app_ok or base_val is None:
                reason = f"applied_{app_reason}"
            elif not in_limits:
                reason = "base_out_of_limits"
            elif not write_ok:
                reason = auth_reason
            elif not mode_ok:
                reason = mode_reason
            elif not ack_ok:
                reason = ack_reason

            if base_val is not None and in_limits and write_ok and mode_ok and ack_ok:
                dn_av, up_av = compute_v1_available_travel(
                    base_val,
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

            # Strict causal `req_eff` provenance (#554):
            # 1) Actual external `sent` event relative to prior `applied` (highest priority)
            # 2) Confirmed advisory move ONLY when in `advisory` mode and `applied` matches issued proposal
            # 3) Proxy delta `(applied[t] - applied[t-1]) / step` (explicitly distinguished from `sent`)
            # 4) Unknown (`0.0`) — NEVER reads unexecuted shadow suggestions!
            prev_q = self._prev_applied.get(mid)
            if sent_val is not None and prev_q is not None and ch.step > 0.0:
                req_eff = max(-1.0, min(1.0, (sent_val - prev_q) / ch.step))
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
                req_source = "advisory_confirmed"
            elif prev_q is not None and base_val is not None and ch.step > 0.0:
                req_eff = max(-1.0, min(1.0, (base_val - prev_q) / ch.step))
                req_source = "applied_delta_proxy"
            else:
                req_eff = 0.0
                req_source = "unknown"

            mv_states[mid] = dict(
                base=base_val,
                actual=act_val,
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
                permission_status=perm_status,
                req_source=req_source,
                ack_ok=ack_ok,
                app_ok=app_ok,
            )

            q_enc = base_val if base_val is not None else ch.center
            act_enc = act_val if act_val is not None else q_enc
            seen_f = 1.0 if act_val is not None else 0.0
            sat = (1.0 if act_enc >= ch.hi else 0.0) - (1.0 if act_enc <= ch.lo else 0.0)
            row_enc.append(
                [
                    ch.norm(q_enc),
                    float(app_ok),
                    app_age,
                    req_eff,
                    (q_enc - act_enc) / ch.half,
                    seen_f,
                    sat * seen_f,
                    float(ack_ok),
                    float(write_ok and mode_ok),
                    1.0 if ms["kind"] == "direct" else 0.5,
                ]
            )
            spec_enc.append([-1.0, 1.0, ch.step / ch.half, 0.0, 0.0, 0.0])

        return row_enc, spec_enc, mv_states, earliest_expiry, new_applied

    def _backfill_causal_history_before(self, t_now: datetime) -> None:
        """Materialize any unrecorded prior periodic ticks from bulk-ingested events strictly causally (#554)."""
        vis_times = [
            rec.sampled_at
            for _, rec in self._events
            if rec.available_at <= t_now and rec.sampled_at <= t_now
        ]
        if not vis_times:
            return
        t_min = min(vis_times)
        max_hist_ticks = 256
        if self.policy is not None and hasattr(self.policy, "cfg") and hasattr(self.policy.cfg, "window"):
            max_hist_ticks = max(max_hist_ticks, int(self.policy.cfg.window) + 8)

        # Build aligned periodic timestamps `t_now - k * period_s` covering earliest ingested data up to `t_now`.
        grid: list[datetime] = []
        k = 1
        while k <= max_hist_ticks:
            tk = t_now - timedelta(seconds=k * self.period_s)
            if self._prev_as_of is not None and tk <= self._prev_as_of + timedelta(microseconds=1):
                break
            # Stop once the grid tick precedes all available history by >= 1 full period.
            if tk < t_min - timedelta(seconds=self.period_s - 1e-6):
                break
            # Only include ticks where at least one signal is already causally visible at `tk`.
            if any(rec.available_at <= tk and rec.sampled_at <= tk for _, rec in self._events):
                grid.append(tk)
            k += 1
        grid.reverse()
        for tk in grid:
            row_k, _, _, _, app_k = self._build_tick_state(tk, self.period_s, allow_advisory_memory=False)
            self._history_rows.append(row_k)
            for mid, val in app_k.items():
                self._prev_applied[mid] = val
            self._prev_as_of = tk

    def suggest(
        self,
        as_of: str | datetime,
        *,
        decision_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Produce one `aio.control/v1` decision at `as_of` (idempotent on same `as_of`)."""
        t_now = parse_iso8601(as_of)
        if t_now in self._cached_decisions:
            return dict(self._cached_decisions[t_now])
        if self._prev_as_of is not None and t_now < self._prev_as_of:
            raise ValueError(
                f"Non-monotonic decision time: as_of={format_iso8601(t_now)} < prev={format_iso8601(self._prev_as_of)}"
            )

        # Materialize any bulk-ingested historical ticks chronologically BEFORE encoding `t_now` (#554).
        self._backfill_causal_history_before(t_now)

        elapsed_s = (
            self.period_s
            if self._prev_as_of is None
            else min(self.period_s, max(0.0, (t_now - self._prev_as_of).total_seconds()))
        )
        row_enc, spec_enc, mv_states, earliest_expiry, new_applied = self._build_tick_state(
            t_now, elapsed_s, allow_advisory_memory=True
        )
        self._history_rows.append(row_enc)

        # 4. Run neural policy (pure forward pass, zero formulas!) or caller-supplied test policy.
        raw_actions = self._infer_raw_actions(t_now, spec_enc)

        # 5. Assemble per-MV `aio.control/v1` output using exact directional travel & quantization.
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
                self._last_advisory_proposed.pop(mid, None)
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
                self._last_advisory_proposed.pop(mid, None)
                continue

            if self.policy_output_kind == "m4_latent":
                dec_a = float(m4_decode(torch.tensor(a_j, dtype=torch.float32), self.deadband).item())
                mig = legacy_m4_action_to_v1_move(
                    self._mv_channels[mid],
                    applied_base=st["base"],
                    raw_action=dec_a,
                    elapsed_s=elapsed_s,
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
                    self._last_advisory_proposed.pop(mid, None)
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
                        self._last_advisory_proposed[mid] = float(mig["proposed"])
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
                        self._last_advisory_move[mid] = float(mig["move"])
                        self._last_advisory_proposed[mid] = float(mig["proposed"])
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
                    self._last_advisory_proposed[mid] = float(st["base"])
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
                    self._last_advisory_proposed[mid] = float(st["base"])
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
                    self._last_advisory_move[mid] = eff_move
                    self._last_advisory_proposed[mid] = float(proposed)

        for mid, val in new_applied.items():
            self._prev_applied[mid] = val

        self._prev_as_of = t_now
        self._decision_seq += 1
        out = dict(
            id=self.site_id,
            revision=self.revision,
            model=self.model_name,
            interface_version=INTERFACE_VERSION,
            adapter_version=ADAPTER_VERSION,
            decision_id=decision_id or f"d-{self._decision_seq}",
            as_of=format_iso8601(t_now),
            valid_until=format_iso8601(max(t_now, earliest_expiry)),
            decision_mode=self.decision_mode,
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

        # Pure neural DirectPolicy forward pass (zero formulas).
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

        nc = len(self._cv_ids) + len(self._dv_ids)
        fast_feat = fast_inputs(fast_seq, spec_t, nc, spec_dim=cfg.spec_dim).unsqueeze(1)
        prior_t = self._causal_prior(as_of).to(device=dev).unsqueeze(0)
        dt_t = torch.tensor([self.period_s], dtype=torch.float32, device=dev)
        mu = self.policy(h_t, dt_t, prior_t, fast_feat, None)
        return [float(x) for x in mu[0, 0].detach().cpu().tolist()]


__all__ = [
    "INTERFACE_VERSION",
    "ADAPTER_VERSION",
    "FOUR_WAY_FIELD_MAPPING",
    "ControlV1Capabilities",
    "ControlV1Session",
    "parse_iso8601",
    "format_iso8601",
    "compute_v1_available_travel",
    "apply_v1_move",
    "legacy_m4_action_to_v1_move",
]
