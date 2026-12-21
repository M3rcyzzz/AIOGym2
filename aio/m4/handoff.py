"""Offline site handoff adapter and high-level shadow deployment facade (`AIO`) for AIO M.4.

Hard operational guarantees:
  - Strictly read-only / shadow mode: NO transport client, NO equipment I/O, NO approval or
    write entry point. Every decision returns strictly `SHADOW` or `NO_ACTION`.
  - Strictly causal as-of replay: timestamps are seconds on a single monotonic clock. Late
    arrivals never backfill earlier ticks and never overwrite newer samples.
  - Strict manifest & safety gating: stale sensors, missing/revoked authority, unconfirmed
    command readbacks, out-of-bounds states, off-grid commands, or empty quantized command
    grids are unconditionally rejected with `NO_ACTION`.
  - Task-specification scope (`F_SPEC = 6` default, #442; opt-in `F_SPEC_V2 = 7` when
    `M4Config.work_order_input=True`, #486): `Channel` & `manifest()` propagate point vs zone
    mode (`zone: bool`) into `spec[..., 4]` and linear economic price (`price: float`) strictly
    into `spec[..., 5]`. When `work_order_input=True`, the optional work-order clause
    (`work_order in {'soft_tradeoff', 'strict_delivery'}`) is written to its own dedicated
    column `spec[..., 6]` (`0.0` vs `1.0` on CVs, never colliding with `price`); under legacy
    `F_SPEC = 6` (`work_order_input=False`), requesting `work_order='strict_delivery'` is
    explicitly rejected with `ValueError`. Note that `strict_delivery` denotes immediate
    from-tick-0 in-band compliance on identifiable, in-band-handover orders—forward
    time-varying deadlines / due-date timestamps remain unsupported.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping as AbcMapping, Sequence as AbcSequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional, Sequence, Union, overload

import torch

from aio.m4.core import DirectPolicy, F_REC, F_SPEC, F_SPEC_V2, F_SPEC_V3, decode, fast_inputs, load_m4_actor

_VALID_PRIOR_TRIPLES = frozenset({(0, 0, 1), (1, 0, 0), (1, -1, 1), (1, 1, 1)})
_SITE_WORK_ORDERS = frozenset({"soft_tradeoff", "strict_delivery"})
_CV_KINDS = frozenset({"ref", "pv"})
_DV_KINDS = frozenset({"pv"})
_MV_KINDS = frozenset({"accepted", "actual", "requested_fraction", "authority", "ack"})


@dataclass(frozen=True)
class Channel:
    """Fixed engineering channel specification (no whole-trace statistics)."""

    name: str
    units: str
    role: str                     # "cv", "dv" (read-only measured disturbance), "direct", "sp"
    lo: float
    hi: float
    seconds_stale: float
    center: Optional[float] = None    # fixed engineering origin; defaults to canonical 0.5*(lo+hi) (#490)
    half: Optional[float] = None      # scale half-span; defaults to canonical 0.5*(hi-lo) (#490)
    step: Optional[float] = None      # CV/DV tolerance/scale or max MV increment per nominal decision
    weight: float = 1.0
    quantum: float = 0.0          # command grid {lo + k * quantum}; 0 disables quantization
    zone: bool = False            # CV only: True for zone/range control, False for point tracking (#442)
    price: float = 0.0            # marginal economic cost/price coefficient mapped strictly into spec[..., 5] (#442)
    work_order: Optional[str] = None  # CV only: None (inherit site), 'soft_tradeoff', or 'strict_delivery' (#486)
    lo_active: Optional[bool] = None  # CV only: optional explicit lower-bound active flag (None=unknown/legacy; #508)
    hi_active: Optional[bool] = None  # CV only: optional explicit upper-bound active flag (None=unknown/legacy; #508)
    order_lo: Optional[float] = None  # CV only: optional work-order lower limit inside instrument [lo, hi] (#513)
    order_hi: Optional[float] = None  # CV only: optional work-order upper limit inside instrument [lo, hi] (#513)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.lo < self.hi):
            raise ValueError(f"Invalid channel bounds: {self!r}")
        if self.step is None:
            raise ValueError(f"Channel requires explicit positive finite `step`: {self!r}")
        eff_center = 0.5 * (float(self.lo) + float(self.hi)) if self.center is None else float(self.center)
        eff_half = 0.5 * (float(self.hi) - float(self.lo)) if self.half is None else float(self.half)
        eff_quantum = 0.0 if self.quantum is None else float(self.quantum)
        object.__setattr__(self, "center", eff_center)
        object.__setattr__(self, "half", eff_half)
        object.__setattr__(self, "step", float(self.step))
        object.__setattr__(self, "quantum", eff_quantum)
        xs = (
            self.lo,
            self.hi,
            self.seconds_stale,
            self.center,
            self.half,
            self.step,
            self.weight,
            self.quantum,
            self.price,
        )
        if (
            not self.name
            or not self.units
            or self.role not in ("cv", "dv", "direct", "sp")
            or not isinstance(self.zone, bool)
            or not all(map(math.isfinite, xs))
        ):
            raise ValueError(f"Invalid channel specification: {self!r}")
        if self.work_order is not None:
            if not isinstance(self.work_order, str) or self.work_order not in _SITE_WORK_ORDERS:
                raise ValueError(
                    f"Channel.work_order must be None or one of {sorted(_SITE_WORK_ORDERS)}, got {self.work_order!r}"
                )
            if self.role != "cv" and self.work_order == "strict_delivery":
                raise ValueError(f"Non-CV channel cannot set work_order='strict_delivery': {self!r}")
        if self.lo_active is not None and not isinstance(self.lo_active, bool):
            raise ValueError(f"Channel.lo_active must be None or bool, got {self.lo_active!r}")
        if self.hi_active is not None and not isinstance(self.hi_active, bool):
            raise ValueError(f"Channel.hi_active must be None or bool, got {self.hi_active!r}")
        if self.role != "cv" and (self.lo_active is not None or self.hi_active is not None):
            raise ValueError(f"Non-CV channel cannot set lo_active/hi_active: {self!r}")
        if self.role != "cv" and (self.order_lo is not None or self.order_hi is not None):
            raise ValueError(f"Non-CV channel cannot set order_lo/order_hi: {self!r}")
        if self.order_lo is not None:
            olo = float(self.order_lo)
            if not (math.isfinite(olo) and self.lo <= olo <= self.hi):
                raise ValueError(f"Channel.order_lo must be finite inside instrument [lo, hi]: {self!r}")
            object.__setattr__(self, "order_lo", olo)
        if self.order_hi is not None:
            ohi = float(self.order_hi)
            if not (math.isfinite(ohi) and self.lo <= ohi <= self.hi):
                raise ValueError(f"Channel.order_hi must be finite inside instrument [lo, hi]: {self!r}")
            object.__setattr__(self, "order_hi", ohi)
        if self.role == "cv" and self.lo_active is not False and self.hi_active is not False:
            if self.eff_order_lo >= self.eff_order_hi:
                raise ValueError(f"Channel work-order bounds require eff_order_lo < eff_order_hi: {self!r}")
        if self.role == "dv" and self.zone:
            raise ValueError(f"DV channel cannot set zone=True: {self!r}")
        if self.role in ("direct", "sp") and self.zone:
            raise ValueError(f"MV channel cannot set zone=True: {self!r}")
        if self.role == "dv":
            if self.weight != 0.0:
                raise ValueError(f"Read-only DV channel must set weight=0.0: {self!r}")
            if not (self.lo < self.hi and min(self.step, self.half, self.seconds_stale) > 0.0 and self.quantum >= 0.0):
                raise ValueError(f"Invalid DV channel ranges: {self!r}")
        else:
            if not (
                self.lo < self.hi
                and min(self.step, self.half, self.weight, self.seconds_stale) > 0.0
                and self.quantum >= 0.0
            ):
                raise ValueError(f"Invalid channel ranges: {self!r}")
        if self.role in ("direct", "sp") and (
            not math.isclose(self.lo, self.center - self.half, abs_tol=1e-8)
            or not math.isclose(self.hi, self.center + self.half, abs_tol=1e-8)
        ):
            raise ValueError("MV normalization must agree with engineering limits")

    @property
    def eff_order_lo(self) -> float:
        """Effective work-order lower bound (defaults to instrument `lo` when `order_lo` is unset; #513)."""
        return self.lo if self.order_lo is None else float(self.order_lo)

    @property
    def eff_order_hi(self) -> float:
        """Effective work-order upper bound (defaults to instrument `hi` when `order_hi` is unset; #513)."""
        return self.hi if self.order_hi is None else float(self.order_hi)

    def norm(self, x: float) -> float:
        return (x - self.center) / self.half


@dataclass(frozen=True)
class Event:
    """Single timestamped process/instrument event on a shared monotonic clock (seconds)."""

    tag: str
    kind: str        # CV: pv, ref; MV: accepted, actual, requested_fraction, authority, ack
    sample: float
    arrival: float
    v: float
    good: bool = True


@dataclass(frozen=True)
class SignalRecord:
    """Latest causal observation for a single `(tag, kind)` signal on the shared monotonic clock."""

    sample: float
    arrival: float
    value: float
    valid: bool = True

    def __post_init__(self) -> None:
        sample_f = float(self.sample)
        arrival_f = float(self.arrival)
        value_f = float(self.value)
        valid_b = bool(self.valid)
        if not (math.isfinite(sample_f) and math.isfinite(arrival_f) and sample_f <= arrival_f):
            raise ValueError(f"bad clocks for signal record {self!r}")
        object.__setattr__(self, "sample", sample_f)
        object.__setattr__(self, "arrival", arrival_f)
        object.__setattr__(self, "value", value_f)
        object.__setattr__(self, "valid", valid_b)

    @property
    def v(self) -> float:
        return self.value

    @property
    def good(self) -> bool:
        return self.valid

    def to_event(self, tag: str, kind: str) -> Event:
        return Event(tag, kind, self.sample, self.arrival, self.value, self.valid)

    @classmethod
    def from_event(cls, ev: Event) -> SignalRecord:
        return cls(ev.sample, ev.arrival, ev.v, ev.good)


def _coerce_signal_record(
    raw: Any,
    *,
    expected_key: Optional[tuple[str, str]] = None,
) -> SignalRecord:
    if isinstance(raw, SignalRecord):
        return raw
    if isinstance(raw, Event):
        if expected_key is not None:
            exp_tag, exp_kind = expected_key
            kind_ok = raw.kind == exp_kind or (exp_kind == "achieved" and raw.kind == "actual")
            if raw.tag != exp_tag or not kind_ok:
                raise ValueError(
                    f"Event {(raw.tag, raw.kind)!r} does not match signal state key {expected_key!r}"
                )
        return SignalRecord.from_event(raw)
    if isinstance(raw, AbcMapping):
        allowed_keys = frozenset({"sample", "arrival", "value", "v", "valid", "good"})
        unknown = set(raw.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"unexpected keys in signal record mapping: {sorted(unknown)!r}")
        if "sample" not in raw or "arrival" not in raw:
            raise ValueError("signal record mapping requires 'sample' and 'arrival'")
        has_value = "value" in raw
        has_v = "v" in raw
        if not (has_value or has_v):
            raise ValueError("signal record mapping requires 'value' (or 'v')")
        if has_value and has_v and float(raw["value"]) != float(raw["v"]):
            if not (math.isnan(float(raw["value"])) and math.isnan(float(raw["v"]))):
                raise ValueError("conflicting 'value' and 'v' in signal record mapping")
        val = float(raw["value"] if has_value else raw["v"])
        has_valid = "valid" in raw
        has_good = "good" in raw
        if has_valid and has_good and bool(raw["valid"]) != bool(raw["good"]):
            raise ValueError("conflicting 'valid' and 'good' in signal record mapping")
        valid = bool(raw["valid"] if has_valid else raw.get("good", True))
        return SignalRecord(float(raw["sample"]), float(raw["arrival"]), val, valid)
    if isinstance(raw, tuple) and len(raw) == 4:
        return SignalRecord(float(raw[0]), float(raw[1]), float(raw[2]), bool(raw[3]))
    raise TypeError(f"Expected SignalRecord, Event, mapping, or 4-tuple, got {type(raw).__name__}")


@dataclass(frozen=True)
class SignalState(AbcMapping[tuple[str, str], SignalRecord]):
    """Immutable per-`(tag, kind)` signal-clock sidecar accompanying materialized handoff tensors.

    Preserves independent `(sample, arrival, value, valid)` state for `pv`, `ref`, `accepted`,
    `actual`, `requested_fraction`, `authority`, and `ack` without altering the compact `(N, 10)`
    neural tensor.
    """

    signals: Mapping[tuple[str, str], SignalRecord]
    now_s: Optional[float] = None
    unverified: frozenset[tuple[str, str]] = frozenset()

    def __post_init__(self) -> None:
        normalized: dict[tuple[str, str], SignalRecord] = {}
        for key, rec in self.signals.items():
            if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(x, str) for x in key)):
                raise ValueError(f"SignalState key must be (tag, kind) strings, got {key!r}")
            normalized[key] = _coerce_signal_record(rec, expected_key=key)
        if self.now_s is not None:
            now_f = float(self.now_s)
            if not math.isfinite(now_f):
                raise ValueError(f"nonfinite SignalState.now_s: {self.now_s!r}")
            object.__setattr__(self, "now_s", now_f)
        unv = frozenset(self.unverified)
        for key in unv:
            if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(x, str) for x in key)):
                raise ValueError(f"SignalState.unverified key must be (tag, kind) strings, got {key!r}")
        object.__setattr__(self, "signals", MappingProxyType(normalized))
        object.__setattr__(self, "unverified", unv)

    def __getitem__(self, key: tuple[str, str]) -> SignalRecord:
        return self.signals[key]

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(self.signals)

    def __len__(self) -> int:
        return len(self.signals)

    def to_dict(self) -> dict[tuple[str, str], SignalRecord]:
        return dict(self.signals)

    def to_events(self) -> list[Event]:
        return [rec.to_event(tag, kind) for (tag, kind), rec in self.signals.items()]

    @classmethod
    def from_latest(
        cls,
        latest: Mapping[tuple[str, str], Event],
        *,
        now_s: Optional[float] = None,
        unverified: Iterable[tuple[str, str]] = (),
    ) -> SignalState:
        return cls(
            signals={k: SignalRecord.from_event(ev) for k, ev in latest.items()},
            now_s=now_s,
            unverified=frozenset(unverified),
        )


SignalStateInput = Union[
    SignalState,
    Mapping[tuple[str, str], Union[SignalRecord, Event, Mapping[str, Any], tuple[float, float, float, bool]]],
]


def _is_array_like(obj: Any) -> bool:
    return isinstance(obj, torch.Tensor) or (hasattr(obj, "shape") and hasattr(obj, "dtype"))


def _coerce_event(ev: Union[Event, Mapping[str, Any]]) -> Event:
    if isinstance(ev, Event):
        return ev
    if isinstance(ev, Mapping):
        d = dict(ev)
        if "arrival" not in d and "sample" in d:
            d["arrival"] = d["sample"]
        return Event(**d)
    raise TypeError(f"Expected Event or mapping, got {type(ev).__name__}")


def _validate_event(e: Event, role: Mapping[str, str]) -> None:
    if e.tag not in role:
        raise ValueError(f"unknown signal: {e.tag!r}")
    r = role[e.tag]
    allowed = _CV_KINDS if r == "cv" else (_DV_KINDS if r == "dv" else _MV_KINDS)
    if e.kind not in allowed:
        raise ValueError(f"unknown signal kind {e.kind!r} for {e.tag!r} (role={r!r})")
    if not (math.isfinite(e.sample) and math.isfinite(e.arrival) and e.sample <= e.arrival):
        raise ValueError(f"bad clocks for event {e!r}")


def _canonical_state_key(key: Any, role: Mapping[str, str]) -> tuple[str, str]:
    if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(x, str) for x in key)):
        raise ValueError(f"signal state key must be (tag, kind) strings, got {key!r}")
    tag, kind = key
    if tag not in role:
        raise ValueError(f"unknown signal: {tag!r}")
    r = role[tag]
    canon_kind = "actual" if (r in ("direct", "sp") and kind == "achieved") else kind
    allowed = _CV_KINDS if r == "cv" else (_DV_KINDS if r == "dv" else _MV_KINDS)
    if canon_kind not in allowed:
        raise ValueError(f"unknown signal kind {kind!r} for {tag!r} (role={r!r})")
    return (tag, canon_kind)


def _coerce_signal_state(
    state: SignalStateInput,
    role: Mapping[str, str],
    now_s: float,
) -> tuple[dict[tuple[str, str], Event], frozenset[tuple[str, str]], bool]:
    """Validate and coerce an explicit per-`(tag, kind)` signal-state sidecar as of `now_s`."""
    if not math.isfinite(now_s):
        raise ValueError(f"nonfinite now_s: {now_s!r}")
    clock_tol = 1e-12 * max(1.0, abs(now_s))
    is_complete = isinstance(state, SignalState)
    if is_complete:
        if state.now_s is not None and state.now_s > now_s + clock_tol:
            raise ValueError(f"signal state timestamp {state.now_s} exceeds now_s {now_s}")
        raw_map: Mapping[Any, Any] = state.signals
        raw_unv: Iterable[Any] = state.unverified
    elif isinstance(state, AbcMapping):
        raw_map = state
        raw_unv = ()
    else:
        raise TypeError(
            f"Expected SignalState or mapping keyed by (tag, kind), got {type(state).__name__}"
        )

    events_by_key: dict[tuple[str, str], Event] = {}
    for raw_key, raw_rec in raw_map.items():
        canon_key = _canonical_state_key(raw_key, role)
        if canon_key in events_by_key:
            raise ValueError(f"duplicate signal state key for {canon_key!r}")
        rec = _coerce_signal_record(raw_rec, expected_key=raw_key)
        if rec.arrival > now_s + clock_tol:
            raise ValueError(
                f"future arrival in signal state for {canon_key!r}: arrival={rec.arrival} > now_s={now_s}"
            )
        ev = rec.to_event(canon_key[0], canon_key[1])
        _validate_event(ev, role)
        events_by_key[canon_key] = ev

    canon_unv = frozenset(_canonical_state_key(k, role) for k in raw_unv)
    return events_by_key, canon_unv, is_complete


def _merge_event(
    latest: dict[tuple[str, str], Event],
    unverified: set[tuple[str, str]],
    ev: Event,
) -> None:
    """Causally merge one verified `Event` into `latest`, clearing unverified state when valid."""
    key = (ev.tag, ev.kind)
    prev = latest.get(key)
    if key in unverified:
        if prev is None or prev.sample < ev.sample:
            latest[key] = ev
            unverified.discard(key)
    else:
        if prev is None or prev.sample <= ev.sample:
            latest[key] = ev


def _unverified_issues(unverified: Iterable[tuple[str, str]]) -> list[str]:
    """Emit fail-safe gate tags for any required signal whose freshness clock is unverified."""
    issues: list[str] = []
    for tag, kind in sorted(set(unverified)):
        issues.append(f"{tag}:{kind}_unverified")
        if kind in _CV_KINDS:
            issues.append(f"{tag}:pv_ref")
        elif kind in ("accepted", "authority", "ack"):
            issues.append(f"{tag}:command")
            issues.append(f"{tag}:unconfirmed")
    return issues


def _materialize_row(
    fields: Sequence[Channel],
    latest: Mapping[tuple[str, str], Event],
    now: float,
    dt: float,
    *,
    prev_accepted: Optional[Mapping[str, float]] = None,
    prev_requested: Optional[Mapping[str, float]] = None,
) -> tuple[list[list[float]], list[str]]:
    """Materialize one causal `(N, 10)` record row and its list of gate issues at `now`.

    Minimal self-derived site interface: when the site omits `requested_fraction`, automatically
    uses AIO's own remembered last closed-loop action (`prev_requested`) or derives
    `clip((accepted[t] - accepted[t-1]) / step, -1, 1)` from consecutive accepted MV values.
    """
    rows: list[list[float]] = []
    issues: list[str] = []
    for p in fields:
        def read(kind: str, default: float = 0.0) -> tuple[float, float, float]:
            e = latest.get((p.name, kind))
            age = now - e.sample if e is not None else p.seconds_stale + dt
            ok = bool(e is not None and e.good and math.isfinite(e.v) and age <= p.seconds_stale)
            return (e.v if ok else default), float(ok), age

        if p.role == "cv":
            pv, ok, age = read("pv", p.center)
            ref, r, _ = read("ref", p.center)
            if not (ok and r and p.lo <= pv <= p.hi and p.lo <= ref <= p.hi):
                issues.append(p.name + ":pv_ref")
            rows.append([p.norm(pv), ok * r, age, p.norm(ref), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        elif p.role == "dv":
            # Read-only measured disturbance (#453): no setpoint/target, zero controlled error,
            # and degrades cleanly to ok=0 if missing/stale/out-of-range without revoking MV authority.
            pv, ok, age = read("pv", p.center)
            ok_eff = float(bool(ok and p.lo <= pv <= p.hi))
            val_n = p.norm(pv) if ok_eff > 0.5 else 0.0
            rows.append([val_n, ok_eff, age, val_n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            q, ok, age = read("accepted", p.center)
            act, seen, _ = read("actual", q)
            request, valid, _ = read("requested_fraction")
            if valid:
                req_eff = request
            elif prev_requested is not None and p.name in prev_requested:
                req_eff = max(-1.0, min(1.0, float(prev_requested[p.name])))
            elif prev_accepted is not None and p.name in prev_accepted and ok and p.step > 0.0:
                req_eff = max(-1.0, min(1.0, (q - float(prev_accepted[p.name])) / float(p.step)))
            else:
                req_eff = 0.0
            auth, yes, _ = read("authority")
            ack, confirmed, _ = read("ack")
            auth_f = float(auth == 1 and yes == 1)
            ack_f = float(ack == 1 and confirmed == 1)
            if not (ok and ack_f and auth_f and p.lo <= q <= p.hi):
                issues.append(p.name + ":command")
            if seen and not (p.lo <= act <= p.hi):
                issues.append(p.name + ":achieved")
            sat = float(act >= p.hi) - float(act <= p.lo)
            rows.append(
                [
                    p.norm(q),
                    ok,
                    age,
                    req_eff,
                    (q - act) / p.half,
                    seen,
                    sat * seen,
                    ack_f,
                    auth_f,
                    1.0 if p.role == "direct" else 0.5,
                ]
            )
    return rows, issues


def _validate_prior(prior: torch.Tensor, fields: Sequence[Channel], nc: int, *, context: str = "edge") -> None:
    """Validate `(C, M, 3)` prior triples and enforce `possible_link == 0` on read-only DV rows (#457)."""
    if prior.shape != (nc, len(fields) - nc, 3):
        raise ValueError(f"{context} shape mismatch" if context != "edge" else "edge shape")
    for v in prior.reshape(-1, 3).tolist():
        if tuple(v) not in _VALID_PRIOR_TRIPLES:
            raise ValueError("edge values")
    for i, p in enumerate(fields[:nc]):
        if p.role == "dv" and bool((prior[i, :, 0] > 0.5).any().item()):
            raise ValueError(f"Read-only DV channel {p.name!r} cannot have possible_link=1")


def _sanitize_dv_tensor(fields: Sequence[Channel], nc: int, x: torch.Tensor) -> torch.Tensor:
    """Return a copy of `x` with event-equivalent DV quality/age/range masking (#457).

    Never mutates caller tensors and never backfills past rows from future state.
    For every `role == "dv"` channel `i < nc`, any entry with `ok != 1.0`, stale/out-of-bounds
    `age`, or out-of-range `pv` has `val`, `ok`, and `ref` zeroed while keeping `age` intact;
    valid entries align `ref = val` so stale placeholders cannot leak into slow or fast paths.
    """
    dv_indices = [i for i, p in enumerate(fields[:nc]) if p.role == "dv"]
    if not dv_indices:
        return x
    out = x.clone()
    for i in dv_indices:
        p = fields[i]
        tol = 1e-6 * max(abs(p.lo), abs(p.hi), p.half)
        age_tol = 1e-6 * max(1.0, p.seconds_stale)
        val_n = out[..., i, 0]
        ok_f = out[..., i, 1]
        age = out[..., i, 2]
        pv = p.center + val_n * p.half
        age_ok = torch.isfinite(age) & (age >= -age_tol) & (age <= p.seconds_stale + age_tol)
        pv_ok = torch.isfinite(pv) & (pv >= p.lo - tol) & (pv <= p.hi + tol)
        valid = (ok_f == 1.0) & age_ok & pv_ok
        clean_val = torch.where(valid, val_n, torch.zeros_like(val_n))
        out[..., i, 0] = clean_val
        out[..., i, 1] = valid.to(out.dtype)
        out[..., i, 3] = clean_val
    return out


def _canonicalize_cv_channel(p: Channel) -> Channel:
    """Return a channel whose CV/DV normalization is canonically bound to physical `[lo, hi]` (#490, #513).

    Replaces ONLY `(center, half)` while preserving every other metadata field (`lo_active`,
    `hi_active`, `order_lo`, `order_hi`, `work_order`, `zone`, `price`, `step`, `weight`,
    `quantum`) so caller-chosen `half`/`center` cannot act as a hidden damping knob and
    new/legacy contract validation never depends on `canonical_cv_range`.
    """
    if p.role not in ("cv", "dv"):
        return p
    return replace(
        p,
        center=0.5 * (p.lo + p.hi),
        half=0.5 * (p.hi - p.lo),
    )


def manifest(
    raw: Mapping[str, Any],
    *,
    spec_dim: int = F_SPEC,
    canonical_cv_range: bool = False,
) -> tuple[list[Channel], int, float, torch.Tensor, torch.Tensor]:
    """Validate a site manifest dictionary and build `(fields, nc, dt, spec, prior)`.

    Column 5 (`spec[..., 5]`) is ALWAYS `Channel.price`. Optional `work_order`
    (`'soft_tradeoff'` | `'strict_delivery'`) is mapped strictly to dedicated column 6
    (`spec_dim == F_SPEC_V2 == 7`, `M4Config.work_order_input=True`). Under legacy
    `spec_dim == F_SPEC == 6`, requesting `'strict_delivery'` at site or channel level
    raises `ValueError` rather than silently ignoring or aliasing onto `price` (#486).

    When `canonical_cv_range=True` (#490), CV/DV normalization `(center, half)` is
    canonically derived from physical `(lo, hi)` (`0.5*(lo+hi)`, `0.5*(hi-lo)`), making
    manifest/event encoding invariant to arbitrary caller-specified `half`/`center` while
    preserving genuine tolerance (`step`) and MV slew sensitivity.
    """
    sd = int(spec_dim)
    if sd not in (F_SPEC, F_SPEC_V2, F_SPEC_V3):
        raise ValueError(f"spec_dim must be {F_SPEC}, {F_SPEC_V2}, or {F_SPEC_V3}, got {spec_dim!r}")
    raw_fields = raw["fields"]
    fields = [x if isinstance(x, Channel) else Channel(**x) for x in raw_fields]
    if canonical_cv_range:
        fields = [_canonicalize_cv_channel(p) for p in fields]
    c = sum(p.role in ("cv", "dv") for p in fields)
    n_cv = sum(p.role == "cv" for p in fields)
    if not (0 < n_cv and c < len(fields)) or any(p.role not in ("cv", "dv") for p in fields[:c]):
        raise ValueError("CV/DV then MV")
    if len(set(p.name for p in fields)) != len(fields):
        raise ValueError("duplicate tag")
    dt_val = raw.get("dt")
    if not raw.get("revision") or dt_val is None or not math.isfinite(dt_val) or dt_val <= 0:
        raise ValueError("revision or dt")
    site_wo_raw = raw.get("work_order", "soft_tradeoff")
    if site_wo_raw is None:
        site_wo = "soft_tradeoff"
    elif isinstance(site_wo_raw, str) and site_wo_raw in _SITE_WORK_ORDERS:
        site_wo = site_wo_raw
    else:
        raise ValueError(
            f"site manifest work_order must be one of {sorted(_SITE_WORK_ORDERS)}, got {site_wo_raw!r}"
        )

    strict_flags: list[float] = []
    for p in fields:
        if p.role == "cv":
            eff_wo = site_wo if p.work_order is None else p.work_order
            strict_flags.append(1.0 if eff_wo == "strict_delivery" else 0.0)
        else:
            strict_flags.append(0.0)
    if sd == F_SPEC and any(v > 0.5 for v in strict_flags):
        raise ValueError(
            "work_order='strict_delivery' is unsupported under legacy F_SPEC=6 contract; "
            "use a policy built with work_order_input=True (F_SPEC_V2=7) or set work_order='soft_tradeoff' (#486)"
        )
    has_onesided = any(
        p.role == "cv" and (p.lo_active is False or p.hi_active is False)
        for p in fields
    )
    if sd < F_SPEC_V3 and has_onesided:
        raise ValueError(
            "Explicit one-sided zone bounds (lo_active=False / hi_active=False) require bound_active_input=True "
            "(F_SPEC_V3=9); legacy contracts cannot distinguish one-sided bounds from display limits (#508)"
        )

    def _ba_code(flag: Optional[bool], role_s: str) -> float:
        if role_s != "cv" or flag is None:
            return 0.0
        return 1.0 if flag else -1.0

    prior = torch.as_tensor(raw["edges"], dtype=torch.float32).clone()
    _validate_prior(prior, fields, c, context="edge")
    rows_spec = []
    for p, s_flag in zip(fields, strict_flags):
        o_lo = p.eff_order_lo if p.role == "cv" else p.lo
        o_hi = p.eff_order_hi if p.role == "cv" else p.hi
        lo_n = -16.0 if (sd == F_SPEC_V3 and p.zone and p.lo_active is False) else p.norm(o_lo)
        hi_n = 16.0 if (sd == F_SPEC_V3 and p.zone and p.hi_active is False) else p.norm(o_hi)
        base_row = [
            lo_n,
            hi_n,
            p.step / p.half,
            p.weight,
            1.0 if p.zone else 0.0,
            float(p.price),
        ]
        if sd >= F_SPEC_V2:
            base_row.append(s_flag)
        if sd == F_SPEC_V3:
            base_row.append(_ba_code(p.lo_active, p.role))
            base_row.append(_ba_code(p.hi_active, p.role))
        rows_spec.append(base_row)
    spec = torch.tensor(rows_spec, dtype=torch.float32)
    return fields, c, float(dt_val), spec, prior


def _asof_with_state(
    site: Mapping[str, Any],
    events: Sequence[Union[Event, Mapping[str, Any]]],
    start: float,
    n: int,
    *,
    collect_states: bool = False,
    canonical_cv_range: bool = False,
    spec_dim: int = F_SPEC_V3,
    parsed_manifest: Optional[tuple[list[Channel], float, torch.Tensor]] = None,
) -> tuple[torch.Tensor, list[list[str]], dict[tuple[str, str], Event], list[SignalState]]:
    if parsed_manifest is not None:
        fields, dt, spec = parsed_manifest
    else:
        fields, _, dt, spec, _ = manifest(site, spec_dim=spec_dim, canonical_cv_range=canonical_cv_range)
    if n < 1 or not math.isfinite(start):
        raise ValueError("grid")
    role = {p.name: p.role for p in fields}
    coerced = [_coerce_event(e) for e in events]
    for e in coerced:
        _validate_event(e, role)
    # Timsort is stable: simultaneous arrivals preserve source order.
    ordered = sorted(coerced, key=lambda o: o.arrival)
    tape: list[list[list[float]]] = []
    gates: list[list[str]] = []
    states: list[SignalState] = []
    cursor = 0
    latest: dict[tuple[str, str], Event] = {}
    prev_accepted: dict[str, float] = {}
    for k in range(n):
        now = start + k * dt
        while cursor < len(ordered) and ordered[cursor].arrival <= now:
            e = ordered[cursor]
            cursor += 1
            key = (e.tag, e.kind)
            if key not in latest or latest[key].sample <= e.sample:
                latest[key] = e
        rows, issues = _materialize_row(fields, latest, now, dt, prev_accepted=prev_accepted)
        for p in fields:
            if p.role not in ("cv", "dv"):
                ev_acc = latest.get((p.name, "accepted"))
                if (
                    ev_acc is not None
                    and ev_acc.good
                    and math.isfinite(ev_acc.v)
                    and (now - ev_acc.sample) <= p.seconds_stale
                ):
                    prev_accepted[p.name] = float(ev_acc.v)
        tape.append(rows)
        gates.append(issues)
        if collect_states:
            states.append(SignalState.from_latest(latest, now_s=now))
    z = torch.tensor(tape, dtype=torch.float32)
    if not (torch.isfinite(z).all() and torch.isfinite(spec).all()):
        raise ValueError("nonfinite")
    return z, gates, latest, states


@overload
def asof(
    site: Mapping[str, Any],
    events: Sequence[Union[Event, Mapping[str, Any]]],
    start: float,
    n: int,
    *,
    return_state: Literal[False] = False,
    canonical_cv_range: bool = False,
    spec_dim: int = F_SPEC_V3,
) -> tuple[torch.Tensor, list[list[str]]]: ...


@overload
def asof(
    site: Mapping[str, Any],
    events: Sequence[Union[Event, Mapping[str, Any]]],
    start: float,
    n: int,
    *,
    return_state: Literal[True],
    canonical_cv_range: bool = False,
    spec_dim: int = F_SPEC_V3,
) -> tuple[torch.Tensor, list[list[str]], list[SignalState]]: ...


def asof(
    site: Mapping[str, Any],
    events: Sequence[Union[Event, Mapping[str, Any]]],
    start: float,
    n: int,
    *,
    return_state: bool = False,
    canonical_cv_range: bool = False,
    spec_dim: int = F_SPEC_V3,
) -> Union[
    tuple[torch.Tensor, list[list[str]]],
    tuple[torch.Tensor, list[list[str]], list[SignalState]],
]:
    """Materialize a strictly causal tape `(n, C+M, 10)` and per-tick issue lists.

    Simultaneous records resolve by source order. A late laboratory point never rewrites
    earlier records and never replaces a newer sample. When `return_state=True`, also returns
    per-tick immutable `SignalState` snapshots carrying exact per-`(tag, kind)` clocks.
    """
    z, gates, _, states = _asof_with_state(
        site,
        events,
        start,
        n,
        collect_states=bool(return_state),
        canonical_cv_range=canonical_cv_range,
        spec_dim=spec_dim,
    )
    if return_state:
        return z, gates, states
    return z, gates


def bounded(p: Channel, q: float, a: float) -> Optional[float]:
    """Conservative physical command diagnostic at a scheduled tick.

    Returns the bounded (and optionally quantized) candidate command or `None` if `q`/`a`
    is non-finite, out of bounds, off-grid, or the feasible quantized command grid is empty.
    """
    if not (
        math.isfinite(q)
        and math.isfinite(a)
        and p.lo - 1e-5 * p.half <= q <= p.hi + 1e-5 * p.half
        and -1.0 <= a <= 1.0
    ):
        return None
    q = max(p.lo, min(p.hi, q))
    lo = max(p.lo, q - p.step)
    hi = min(p.hi, q + p.step)
    v = max(lo, min(hi, q + p.step * a))
    if p.quantum:
        dx = p.quantum
        ix0 = round((q - p.lo) / dx)
        if abs(p.lo + ix0 * dx - q) > min(dx * 0.001, 1e-6 * p.half):
            return None
        q = p.lo + ix0 * dx
        lo = max(p.lo, q - p.step)
        hi = min(p.hi, q + p.step)
        first = math.ceil((lo - p.lo) / dx - 1e-10)
        last = math.floor((hi - p.lo) / dx + 1e-10)
        if first > last:
            return None
        ix = max(first, min(last, round((v - p.lo) / dx)))
        v = p.lo + ix * dx
    if abs(v - q) > p.step + 1e-7 * p.half or v < p.lo - 1e-8 or v > p.hi + 1e-8:
        return None
    return v


def _copy_decision(decision: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow-copied decision dictionary whose list values cannot alias cached state."""
    return {k: list(v) if isinstance(v, list) else v for k, v in decision.items()}


def _inspect_row_issues(
    fields: Sequence[Channel],
    nc: int,
    row: torch.Tensor,
) -> list[str]:
    """Derive unified physical-range, finiteness, validity, staleness, ack, and authority issues.

    Ensures event inputs, `first_actions` probes, and pre-materialized tensor rows share the
    exact same causal eligibility checks and reason tags.
    """
    issues: list[str] = []
    vals = row.detach().cpu().tolist()
    for i, p in enumerate(fields):
        r = vals[i]
        tol = 1e-6 * max(abs(p.lo), abs(p.hi), p.half)
        age_tol = 1e-6 * max(1.0, p.seconds_stale)
        age = r[2]
        age_ok = math.isfinite(age) and (-age_tol <= age <= p.seconds_stale + age_tol)
        if i < nc and p.role == "dv":
            # Read-only DV (#453): optional feedforward signal; stale/missing DV sets ok=0
            # without triggering a controlled-CV pv_ref shutdown.
            continue
        if i < nc:
            pv_n, ok_f, ref_n = r[0], r[1], r[3]
            pv = p.center + pv_n * p.half
            ref = p.center + ref_n * p.half
            pv_in = math.isfinite(pv) and (p.lo - tol <= pv <= p.hi + tol)
            ref_in = math.isfinite(ref) and (p.lo - tol <= ref <= p.hi + tol)
            if not (ok_f == 1.0 and age_ok and pv_in and ref_in):
                issues.append(p.name + ":pv_ref")
            if ok_f != 1.0:
                issues.append("invalid CV")
        else:
            q_n, ok_f, gap_n, seen_f, ack_f, auth_f = r[0], r[1], r[4], r[5], r[7], r[8]
            q = p.center + q_n * p.half
            q_in = math.isfinite(q) and (p.lo - tol <= q <= p.hi + tol)
            if not (ok_f == 1.0 and ack_f == 1.0 and auth_f == 1.0 and age_ok and q_in):
                issues.append(p.name + ":command")
            if ok_f != 1.0 or ack_f != 1.0 or auth_f != 1.0:
                issues.append(p.name + ":unconfirmed")
            if seen_f > 0.0:
                act = q - gap_n * p.half
                if not (math.isfinite(act) and (p.lo - tol <= act <= p.hi + tol)):
                    issues.append(p.name + ":achieved")
    return issues


def _is_signal_fresh_and_valid(
    ev: Optional[Event],
    now_s: float,
    seconds_stale: float,
) -> bool:
    return bool(
        ev is not None
        and ev.good
        and math.isfinite(ev.v)
        and (now_s - ev.sample) <= seconds_stale
    )


def _apply_bare_row_to_state(
    fields: Sequence[Channel],
    nc: int,
    row: torch.Tensor,
    now_s: float,
    latest: dict[tuple[str, str], Event],
    unverified: set[tuple[str, str]],
    *,
    verified_keys: frozenset[tuple[str, str]] = frozenset(),
    complete_state: bool = False,
) -> list[str]:
    """Fail-safely reconcile a materialized `(N, 10)` tensor row with per-signal `latest` clocks.

    Hard invariants:
      - NEVER uses `accepted` or `pv` age to synthetically renew/overwrite permissive flags
        (`authority == 1`, `ack == 1`) or existing per-signal clocks (`ref`, `actual`,
        `requested_fraction`, `authority`, `ack`).
      - ALWAYS records explicit restrictions/revocations/faults (`authority != 1`, `ack != 1`,
        invalid CV, stale/invalid `accepted`, or out-of-range `pv`/`ref`/`accepted`/`actual`)
        authoritatively at `now_s` unless already explained by an explicit `SignalState` sidecar,
        so earlier cached permissions can NEVER resurrect on `act(None)`/`act([])` (Issue #427).
      - Marks permissive signals with NO prior per-signal clock as unverified so subsequent
        clock-advancing `act(None, now_s > t)` / `act([], now_s > t)` fail safe (`NO_ACTION`)
        until explicit fresh events or `SignalState` arrive (Issue #431).
    """
    extra_issues: list[str] = []
    vals = row.detach().cpu().tolist()
    t_now = float(now_s)

    for i, p in enumerate(fields):
        r = vals[i]
        tol = 1e-6 * max(abs(p.lo), abs(p.hi), p.half)
        age_tol = 1e-6 * max(1.0, p.seconds_stale)
        sample_tol = 1e-6 * max(1.0, p.seconds_stale) + 1e-15 * max(1.0, abs(t_now))
        age = float(r[2])
        age_ok = math.isfinite(age) and (-age_tol <= age <= p.seconds_stale + age_tol)
        t_sample = min(t_now, t_now - max(0.0, age)) if math.isfinite(age) else t_now

        if i < nc and p.role == "dv":
            pv_n, ok_f = float(r[0]), float(r[1])
            pv = p.center + pv_n * p.half
            pv_in = math.isfinite(pv) and (p.lo - tol <= pv <= p.hi + tol)
            pv_key = (p.name, "pv")
            pv_trusted = complete_state or (pv_key in verified_keys)
            prev_pv = latest.get(pv_key)
            if ok_f != 1.0 or not age_ok or not pv_in:
                if not pv_trusted:
                    latest[pv_key] = Event(p.name, "pv", t_now, t_now, pv, False)
                    unverified.discard(pv_key)
            elif pv_key not in verified_keys:
                if prev_pv is None or t_sample > prev_pv.sample + sample_tol:
                    latest[pv_key] = Event(p.name, "pv", t_sample, t_now, pv, True)
                    unverified.discard(pv_key)
            continue
        if i < nc:
            pv_n, ok_f, ref_n = float(r[0]), float(r[1]), float(r[3])
            pv = p.center + pv_n * p.half
            ref = p.center + ref_n * p.half
            pv_in = math.isfinite(pv) and (p.lo - tol <= pv <= p.hi + tol)
            ref_in = math.isfinite(ref) and (p.lo - tol <= ref <= p.hi + tol)

            pv_key = (p.name, "pv")
            ref_key = (p.name, "ref")
            pv_trusted = complete_state or (pv_key in verified_keys)
            ref_trusted = complete_state or (ref_key in verified_keys)

            prev_pv = latest.get(pv_key)
            prev_ref = latest.get(ref_key)
            prev_pv_ok = _is_signal_fresh_and_valid(prev_pv, t_now, p.seconds_stale) and (
                prev_pv is not None and p.lo - tol <= prev_pv.v <= p.hi + tol
            )
            prev_ref_ok = _is_signal_fresh_and_valid(prev_ref, t_now, p.seconds_stale) and (
                prev_ref is not None and p.lo - tol <= prev_ref.v <= p.hi + tol
            )

            if ok_f != 1.0 or not age_ok:
                # If a trusted sidecar already explains the CV fault, preserve exact per-signal clocks.
                if not (pv_trusted and ref_trusted and (not prev_pv_ok or not prev_ref_ok)):
                    if not (pv_trusted and not prev_pv_ok):
                        latest[pv_key] = Event(p.name, "pv", t_now, t_now, pv, False)
                        unverified.discard(pv_key)
                    if ok_f != 1.0 and not (ref_trusted and not prev_ref_ok):
                        latest[ref_key] = Event(p.name, "ref", t_now, t_now, ref, False)
                        unverified.discard(ref_key)
            else:
                if not pv_in:
                    if not (pv_trusted and not prev_pv_ok):
                        latest[pv_key] = Event(p.name, "pv", t_now, t_now, pv, True)
                        unverified.discard(pv_key)
                elif pv_key not in verified_keys:
                    # `pv` carries its own exact age in `r[2]`.
                    if prev_pv is None or t_sample > prev_pv.sample + sample_tol:
                        latest[pv_key] = Event(p.name, "pv", t_sample, t_now, pv, True)
                        unverified.discard(pv_key)
                    elif prev_pv.good and abs(t_sample - prev_pv.sample) <= sample_tol:
                        if not math.isclose(prev_pv.v, pv, rel_tol=0.0, abs_tol=1e-5 * p.half):
                            latest[pv_key] = Event(p.name, "pv", prev_pv.sample, t_now, pv, True)
                    elif not prev_pv_ok:
                        extra_issues.append(p.name + ":pv_ref")

                if not ref_in:
                    if not (ref_trusted and not prev_ref_ok):
                        latest[ref_key] = Event(p.name, "ref", t_now, t_now, ref, True)
                        unverified.discard(ref_key)
                elif ref_key not in verified_keys:
                    # `ref` has NO sample clock in a bare tensor -> NEVER renew its clock!
                    if prev_ref is None:
                        unverified.add(ref_key)
                    elif not prev_ref_ok:
                        extra_issues.append(p.name + ":pv_ref")
                    elif not math.isclose(prev_ref.v, ref, rel_tol=0.0, abs_tol=1e-5 * p.half):
                        unverified.add(ref_key)
        else:
            q_n, ok_f, gap_n, seen_f, ack_f, auth_f = (
                float(r[0]),
                float(r[1]),
                float(r[4]),
                float(r[5]),
                float(r[7]),
                float(r[8]),
            )
            q = p.center + q_n * p.half
            q_in = math.isfinite(q) and (p.lo - tol <= q <= p.hi + tol)

            acc_key = (p.name, "accepted")
            act_key = (p.name, "actual")
            ack_key = (p.name, "ack")
            auth_key = (p.name, "authority")

            acc_trusted = complete_state or (acc_key in verified_keys)
            act_trusted = complete_state or (act_key in verified_keys)
            ack_trusted = complete_state or (ack_key in verified_keys)
            auth_trusted = complete_state or (auth_key in verified_keys)

            prev_acc = latest.get(acc_key)
            prev_acc_ok = _is_signal_fresh_and_valid(prev_acc, t_now, p.seconds_stale) and (
                prev_acc is not None and p.lo - tol <= prev_acc.v <= p.hi + tol
            )

            # 1. `accepted`: carries its own exact age in `r[2]`.
            if ok_f != 1.0 or not age_ok:
                if not (acc_trusted and not prev_acc_ok):
                    latest[acc_key] = Event(p.name, "accepted", t_now, t_now, q, False)
                    unverified.discard(acc_key)
            elif not q_in:
                if not (acc_trusted and not prev_acc_ok):
                    latest[acc_key] = Event(p.name, "accepted", t_now, t_now, q, True)
                    unverified.discard(acc_key)
            elif acc_key not in verified_keys:
                if prev_acc is None or t_sample > prev_acc.sample + sample_tol:
                    latest[acc_key] = Event(p.name, "accepted", t_sample, t_now, q, True)
                    unverified.discard(acc_key)
                elif prev_acc.good and abs(t_sample - prev_acc.sample) <= sample_tol:
                    if not math.isclose(prev_acc.v, q, rel_tol=0.0, abs_tol=1e-5 * p.half):
                        latest[acc_key] = Event(p.name, "accepted", prev_acc.sample, t_now, q, True)
                elif not prev_acc_ok:
                    extra_issues.extend((p.name + ":command", p.name + ":unconfirmed"))

            # 2. `actual` (achieved readback): NO sample clock in a bare tensor.
            prev_act = latest.get(act_key)
            prev_act_seen = _is_signal_fresh_and_valid(prev_act, t_now, p.seconds_stale)
            prev_act_in = prev_act is not None and (p.lo - tol <= prev_act.v <= p.hi + tol)
            if seen_f > 0.0:
                act = q - gap_n * p.half
                act_in = math.isfinite(act) and (p.lo - tol <= act <= p.hi + tol)
                if not act_in:
                    if not (act_trusted and prev_act_seen and not prev_act_in):
                        latest[act_key] = Event(p.name, "actual", t_now, t_now, act, True)
                        unverified.discard(act_key)
                elif act_key not in verified_keys and prev_act_seen and not prev_act_in:
                    extra_issues.append(p.name + ":achieved")
            elif not act_trusted and prev_act_seen:
                latest[act_key] = Event(p.name, "actual", t_now, t_now, q, False)

            # 3. `ack`: NO sample clock in a bare tensor -> record restrictions, NEVER renew grants!
            prev_ack = latest.get(ack_key)
            prev_ack_ok = _is_signal_fresh_and_valid(prev_ack, t_now, p.seconds_stale) and (
                prev_ack is not None and prev_ack.v == 1.0
            )
            if ack_f != 1.0:
                if not (ack_trusted and not prev_ack_ok):
                    latest[ack_key] = Event(p.name, "ack", t_now, t_now, 0.0, True)
                    unverified.discard(ack_key)
            elif ack_key not in verified_keys:
                if prev_ack is None:
                    unverified.add(ack_key)
                elif not prev_ack_ok:
                    extra_issues.extend((p.name + ":command", p.name + ":unconfirmed"))

            # 4. `authority`: NO sample clock in a bare tensor -> record restrictions, NEVER renew grants!
            prev_auth = latest.get(auth_key)
            prev_auth_ok = _is_signal_fresh_and_valid(prev_auth, t_now, p.seconds_stale) and (
                prev_auth is not None and prev_auth.v == 1.0
            )
            if auth_f != 1.0:
                if not (auth_trusted and not prev_auth_ok):
                    latest[auth_key] = Event(p.name, "authority", t_now, t_now, 0.0, True)
                    unverified.discard(auth_key)
            elif auth_key not in verified_keys:
                if prev_auth is None:
                    unverified.add(auth_key)
                elif not prev_auth_ok:
                    extra_issues.extend((p.name + ":command", p.name + ":unconfirmed"))

    return extra_issues


def _evaluate_shadow_gate(
    fields: Sequence[Channel],
    nc: int,
    last_row: torch.Tensor,
    action_row: Sequence[float],
    base_issues: Sequence[str],
) -> dict[str, Any]:
    """Evaluate strict shadow/no-action gates for one plant at one decision tick."""
    issues = list(base_issues)
    issues.extend(_inspect_row_issues(fields, nc, last_row))
    q_norm = last_row[nc:, 0].detach().cpu().tolist()
    v: list[Optional[float]] = []
    for j, p in enumerate(fields[nc:]):
        x = bounded(p, p.center + q_norm[j] * p.half, action_row[j])
        if x is None:
            issues.append(p.name + ":bounds")
        v.append(x)
    if not all(math.isfinite(x) for x in action_row):
        issues.append("nonfinite")
    if not issues:
        return {"status": "SHADOW", "fraction": list(action_row), "candidate": v}
    return {"status": "NO_ACTION", "reason": sorted(set(issues))}


def _extract_archive_chunks(hist: torch.Tensor, window: int, k_chunks: int) -> torch.Tensor:
    """Slice `k_chunks` causal `(W+1)` prehistory chunks immediately preceding the current window."""
    chunks = [
        hist[:, -(k_chunks + 1 - j) * window - 1 : -(k_chunks - j) * window]
        for j in range(k_chunks)
    ]
    return torch.stack(chunks, dim=1)


@torch.no_grad()
def first_actions(
    net: DirectPolicy,
    site: Mapping[str, Any],
    hist: torch.Tensor,
    blocked: Sequence[Sequence[str]],
    archive: bool = True,
    prior_override: Optional[torch.Tensor] = None,
    *,
    archive_age_s: Optional[torch.Tensor] = None,
    archive_valid: Optional[torch.Tensor] = None,
    archive_order_override: Optional[str] = None,
    canonical_cv_range: bool = False,
) -> list[dict[str, Any]]:
    """Independent handover probes with zero accumulated interventions on passive recordings."""
    fields, c, dt, spec, prior = manifest(site, spec_dim=net.cfg.spec_dim, canonical_cv_range=canonical_cv_range)
    w = net.cfg.window
    if hist.ndim != 4 or hist.shape[2:] != (len(fields), F_REC) or len(blocked) != hist.shape[0]:
        raise ValueError("tape shape")
    k_arc = int(net.cfg.archive) if (archive and net.cfg.archive) else 0
    if hist.shape[1] < (1 + k_arc) * w + 1:
        raise ValueError("short prehistory")
    if not torch.isfinite(hist).all() or bool((hist[..., 2] < 0).any().item()):
        raise ValueError("invalid tape")

    dev = next(net.parameters()).device
    b = hist.shape[0]
    hist_d = _sanitize_dv_tensor(fields, c, hist.to(device=dev, dtype=torch.float32))
    s = spec.to(device=dev, dtype=torch.float32)[None].expand(b, -1, -1)
    if prior_override is not None:
        p_ov = torch.as_tensor(prior_override, dtype=torch.float32).clone()
        _validate_prior(p_ov, fields, c, context="prior_override")
        p_use = p_ov.to(device=dev, dtype=torch.float32)
    else:
        p_use = prior.to(device=dev, dtype=torch.float32)
    d = torch.full((b,), dt, device=dev, dtype=torch.float32)
    cur = hist_d[:, -w - 1 :]
    arc = _extract_archive_chunks(hist_d, w, k_arc) if k_arc > 0 else None
    fast = fast_inputs(cur[:, -net.cfg.fast - 1 :], s, c, spec_dim=net.cfg.spec_dim)
    z = net(
        cur,
        d,
        p_use[None].expand(b, -1, -1, -1),
        fast[:, None],
        arc,
        archive_age_s=archive_age_s,
        archive_valid=archive_valid,
        archive_order_override=archive_order_override,
    )[:, 0]
    a = decode(z, net.cfg.deadband).detach().cpu()

    out: list[dict[str, Any]] = []
    for i, row in enumerate(a.tolist()):
        out.append(_evaluate_shadow_gate(fields, c, cur[i, -1], row, blocked[i]))
    return out


class AIO:
    """High-level read-only shadow deployment facade for AIO M.4 (`load` -> `initialize` -> `act`).

    NEVER performs equipment I/O or writes. Clears all cached context on every `initialize()`
    call so state can never leak across units, revisions, or re-authorizations.
    """

    def __init__(
        self,
        net: DirectPolicy,
        device: Optional[Union[str, torch.device]] = None,
        *,
        canonical_cv_range: bool = False,
        closed_loop: bool = False,
    ) -> None:
        self.net = net.eval()
        if device is not None:
            self.device = torch.device(device)
            self.net.to(self.device)
        else:
            self.device = next(self.net.parameters()).device
        self.cfg = self.net.cfg
        self.canonical_cv_range: bool = bool(canonical_cv_range)
        self.closed_loop: bool = bool(closed_loop)
        self._initialized: bool = False
        self._fields: list[Channel] = []
        self._role: dict[str, str] = {}
        self._nc: int = 0
        self._dt: float = 1.0
        self._dt_t: Optional[torch.Tensor] = None
        self._spec_t: Optional[torch.Tensor] = None
        self._prior_t: Optional[torch.Tensor] = None
        self._latest: dict[tuple[str, str], Event] = {}
        self._unverified: set[tuple[str, str]] = set()
        self._last_now_s: float = 0.0
        self._last_issues: list[str] = []
        self._last_decision: Optional[dict[str, Any]] = None
        self._prev_accepted: dict[str, float] = {}
        self._cur_accepted: dict[str, float] = {}
        self._prev_requested: dict[str, float] = {}
        self._cur_requested: dict[str, float] = {}
        self._hist: Optional[torch.Tensor] = None
        self._archive_edges: Optional[torch.Tensor] = None
        self._archive_end_times_s: Optional[torch.Tensor] = None
        self._archive_valid: Optional[torch.Tensor] = None
        self._ctx: Optional[tuple[torch.Tensor, ...]] = None
        self._tick: int = 0

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> AIO:
        """Load a serialized AIO M.4 checkpoint (`actor.pt`/`best.pt`/`last.pt`) into shadow mode."""
        net = load_m4_actor(path, device=device)
        return cls(net, device=device)

    @property
    def has_archive(self) -> bool:
        """True if at least one valid causal prehistory archive chunk is encoded for the active takeover."""
        if self._archive_edges is None or self._archive_edges.shape[1] == 0:
            return False
        if self._archive_valid is not None and not bool((self._archive_valid > 0.5).any().item()):
            return False
        return True

    @property
    def tick(self) -> int:
        """Number of decision ticks executed since the last `initialize()`."""
        return self._tick

    def last_decision(self) -> Optional[dict[str, Any]]:
        """Read-only idempotent inspection of the most recent decision.

        Never advances the decision clock or `tick` and never mutates internal history or context.
        Returns `None` after `initialize()` until the first `act()` evaluation has executed.
        """
        if not self._initialized or self._hist is None:
            raise RuntimeError("AIO.initialize() must be called before AIO.last_decision()")
        if self._last_decision is None:
            return None
        return _copy_decision(self._last_decision)

    def signal_state(self) -> SignalState:
        """Read-only immutable snapshot of the current per-`(tag, kind)` signal clocks."""
        if not self._initialized or self._hist is None:
            raise RuntimeError("AIO.initialize() must be called before AIO.signal_state()")
        return SignalState.from_latest(
            self._latest,
            now_s=self._last_now_s,
            unverified=self._unverified,
        )

    def clear_context(self) -> None:
        """Clear all cached context, archive embeddings, and rolling history."""
        self._initialized = False
        self._fields = []
        self._role = {}
        self._nc = 0
        self._dt = 1.0
        self._dt_t = None
        self._spec_t = None
        self._prior_t = None
        self._latest = {}
        self._unverified = set()
        self._last_now_s = 0.0
        self._last_issues = []
        self._last_decision = None
        self._prev_accepted = {}
        self._cur_accepted = {}
        self._prev_requested = {}
        self._cur_requested = {}
        self._hist = None
        self._archive_edges = None
        self._archive_end_times_s = None
        self._archive_valid = None
        self._ctx = None
        self._tick = 0

    def _context_at(
        self,
        hist_t: torch.Tensor,
        now_s_val: float,
        *,
        archive_order_override: Optional[str] = None,
    ) -> tuple[torch.Tensor, ...]:
        assert self._dt_t is not None and self._prior_t is not None
        if self._archive_edges is None:
            return self.net.context(hist_t, self._dt_t, self._prior_t, None)
        mode = self.cfg.archive_order if archive_order_override is None else str(archive_order_override)

        # Evaluate time-layer causality and chunk eligibility in FP64 BEFORE routing to any
        # aggregation mode (including legacy `mode == "none"`), preventing float32 rounding
        # at large Unix epoch timestamps (~1.8e9 s, 128s float32 ULP) (#475).
        age_s: Optional[torch.Tensor] = None
        valid_t: Optional[torch.Tensor] = self._archive_valid
        if self._archive_end_times_s is not None:
            raw_age_f64 = float(now_s_val) - self._archive_end_times_s.to(dtype=torch.float64)
            causal_ok = (raw_age_f64 >= -1e-9).to(dtype=torch.float32)
            age_s = raw_age_f64.clamp_min(0.0).to(dtype=torch.float32)
            if valid_t is None:
                if not bool((causal_ok > 0.5).all().item()):
                    valid_t = causal_ok
            else:
                valid_t = valid_t * causal_ok

        if valid_t is not None and not bool((valid_t > 0.5).any().item()):
            # Zero eligible archive chunks -> strictly identical to `archive=False` across all modes.
            return self.net.context(hist_t, self._dt_t, self._prior_t, None)

        if mode == "none" and (valid_t is None or bool((valid_t > 0.5).all().item())):
            return self.net.context(hist_t, self._dt_t, self._prior_t, self._archive_edges)

        return self.net.context(
            hist_t,
            self._dt_t,
            self._prior_t,
            self._archive_edges,
            archive_age_s=age_s,
            archive_valid=valid_t,
            archive_order_override=archive_order_override,
        )

    @torch.no_grad()
    def initialize(
        self,
        site_manifest: Optional[Mapping[str, Any]] = None,
        history_events: Optional[Union[Sequence[Union[Event, Mapping[str, Any]]], torch.Tensor]] = None,
        start: Optional[float] = None,
        n_ticks: Optional[int] = None,
        *,
        channels: Optional[Sequence[Union[Channel, Mapping[str, Any]]]] = None,
        edges: Any = None,
        dt: Optional[float] = None,
        history: Optional[Union[Sequence[Union[Event, Mapping[str, Any]]], torch.Tensor]] = None,
        revision: str = "v1",
        archive: bool = True,
        prior_override: Optional[torch.Tensor] = None,
        state: Optional[Union[SignalStateInput, Sequence[SignalStateInput]]] = None,
        archive_chunks: Optional[torch.Tensor] = None,
        archive_end_times_s: Optional[Sequence[float]] = None,
        archive_valid: Optional[Sequence[bool]] = None,
        archive_revisions: Optional[Sequence[Optional[str]]] = None,
        work_order: Optional[str] = None,
        canonical_cv_range: Optional[bool] = None,
    ) -> None:
        """Initialize a new takeover session, clearing any prior context and encoding archive once.

        Accepts either:
          - `initialize(site_manifest, history_events, start, n_ticks)`
          - `initialize(channels=..., edges=..., dt=..., history=..., state=...)`
        where `history_events` / `history` may be either raw causal `Event` records or a
        pre-materialized `(T, C+M, 10)` tape tensor. When initializing from a tensor, pass
        `state` (from `asof(..., return_state=True)`) to preserve exact per-`(tag, kind)` clocks;
        bare-tensor initialization without `state` marks hidden signal clocks unverified so
        subsequent clock-advancing `act(None)`/`act([])` fail safe (`NO_ACTION`).
        """
        # Always wipe prior context first so failed initialization never leaks stale state.
        self.clear_context()

        if site_manifest is None:
            if channels is None or edges is None or dt is None:
                raise ValueError("Provide either `site_manifest` or (`channels`, `edges`, `dt`)")
            site_dict: dict[str, Any] = {
                "revision": revision,
                "dt": float(dt),
                "fields": list(channels),
                "edges": edges,
            }
            if work_order is not None:
                site_dict["work_order"] = work_order
            site: Mapping[str, Any] = site_dict
        else:
            if work_order is not None:
                site = dict(site_manifest, work_order=work_order)
            else:
                site = site_manifest

        hist_in = history_events if history_events is not None else history
        if hist_in is None:
            raise ValueError("initialize() requires `history_events` or `history`")

        use_canon = self.canonical_cv_range if canonical_cv_range is None else bool(canonical_cv_range)
        fields, nc, dt_f, spec, prior = manifest(site, spec_dim=self.cfg.spec_dim, canonical_cv_range=use_canon)
        if prior_override is not None:
            prior = torch.as_tensor(prior_override, dtype=torch.float32).clone()
            _validate_prior(prior, fields, nc, context="prior_override")

        role = {p.name: p.role for p in fields}
        n_ch = len(fields)
        w = self.cfg.window
        unverified: set[tuple[str, str]] = set()

        if _is_array_like(hist_in):
            tape = torch.as_tensor(hist_in, dtype=torch.float32).detach()
            if tape.ndim == 4 and tape.shape[0] == 1:
                tape = tape[0]
            if tape.ndim != 3 or tape.shape[1:] != (n_ch, F_REC):
                raise ValueError(f"Expected history tensor shape (T, {n_ch}, {F_REC}), got {tuple(tape.shape)}")
            if not torch.isfinite(tape).all() or bool((tape[..., 2] < 0).any().item()):
                raise ValueError("invalid tape")
            t_len = tape.shape[0]
            if state is not None:
                if isinstance(state, AbcSequence) and not isinstance(state, (str, bytes, AbcMapping, SignalState)):
                    if len(state) != t_len:
                        raise ValueError(f"state sequence length {len(state)} != tape length {t_len}")
                    state_obj: SignalStateInput = state[-1]
                else:
                    state_obj = state
                if start is None and isinstance(state_obj, SignalState) and state_obj.now_s is not None:
                    end_now = float(state_obj.now_s)
                else:
                    start_f = 0.0 if start is None else float(start)
                    if not math.isfinite(start_f):
                        raise ValueError("grid")
                    end_now = start_f + (t_len - 1) * dt_f
                state_events, state_unv, is_complete = _coerce_signal_state(state_obj, role, end_now)
                latest: dict[tuple[str, str], Event] = dict(state_events)
                unverified.update(k for k in state_unv if k not in latest)
                extra_issues = _apply_bare_row_to_state(
                    fields,
                    nc,
                    tape[-1],
                    end_now,
                    latest,
                    unverified,
                    verified_keys=frozenset(state_events.keys()),
                    complete_state=is_complete,
                )
                _, state_issues = _materialize_row(fields, latest, end_now, dt_f)
                row_issues = _inspect_row_issues(fields, nc, tape[-1])
                last_issues = sorted(
                    set(row_issues) | set(state_issues) | set(extra_issues) | set(_unverified_issues(unverified))
                )
            else:
                start_f = 0.0 if start is None else float(start)
                if not math.isfinite(start_f):
                    raise ValueError("grid")
                end_now = start_f + (t_len - 1) * dt_f
                latest = {}
                _apply_bare_row_to_state(
                    fields, nc, tape[-1], end_now, latest, unverified, complete_state=False
                )
                last_issues = _inspect_row_issues(fields, nc, tape[-1])
        else:
            if n_ticks is None:
                raise ValueError("`n_ticks` is required when initializing from raw Event history")
            start_f = 0.0 if start is None else float(start)
            tape, gates, latest, _ = _asof_with_state(
                site,
                hist_in,
                start_f,
                int(n_ticks),
                canonical_cv_range=use_canon,
                spec_dim=self.cfg.spec_dim,
                parsed_manifest=(fields, dt_f, spec),
            )
            t_len = tape.shape[0]
            end_now = start_f + (t_len - 1) * dt_f
            last_issues = list(gates[-1])
            if state is not None:
                if isinstance(state, AbcSequence) and not isinstance(state, (str, bytes, AbcMapping, SignalState)):
                    if len(state) != t_len:
                        raise ValueError(f"state sequence length {len(state)} != tape length {t_len}")
                    state_obj = state[-1]
                else:
                    state_obj = state
                state_events, state_unv, _ = _coerce_signal_state(state_obj, role, end_now)
                for ev in state_events.values():
                    _merge_event(latest, unverified, ev)
                for k in state_unv:
                    if k not in latest:
                        unverified.add(k)
                _, state_issues = _materialize_row(fields, latest, end_now, dt_f)
                last_issues = sorted(set(last_issues) | set(state_issues) | set(_unverified_issues(unverified)))

        if t_len < w + 1:
            raise ValueError(f"short prehistory: need at least {w + 1} ticks, got {t_len}")

        tape_d = _sanitize_dv_tensor(fields, nc, tape.to(device=self.device, dtype=torch.float32)[None])  # (1, T, N, 10)
        dt_t = torch.tensor([dt_f], device=self.device, dtype=torch.float32)
        spec_t = spec.to(device=self.device, dtype=torch.float32)[None]
        prior_t = prior.to(device=self.device, dtype=torch.float32)[None]

        cur = tape_d[:, -w - 1 :].clone()
        arc_edges: Optional[torch.Tensor] = None
        arc_end_times_t: Optional[torch.Tensor] = None
        arc_valid_t: Optional[torch.Tensor] = None
        site_rev = str(site["revision"])

        if archive and archive_chunks is not None:
            ac = torch.as_tensor(archive_chunks, dtype=torch.float32).detach()
            if ac.ndim == 5 and ac.shape[0] == 1:
                ac = ac[0]
            if ac.ndim != 4 or ac.shape[1:] != (w + 1, n_ch, F_REC):
                raise ValueError(
                    f"Expected archive_chunks shape (K, {w + 1}, {n_ch}, {F_REC}), got {tuple(ac.shape)}"
                )
            if not torch.isfinite(ac).all() or bool((ac[..., 2] < 0).any().item()):
                raise ValueError("invalid archive_chunks")
            k_use = int(ac.shape[0])
            if k_use >= 1:
                ac_d = _sanitize_dv_tensor(fields, nc, ac.to(device=self.device, dtype=torch.float32)[None])
                arc_edges = self.net.archive_edges(ac_d, dt_t, prior_t)
                if archive_end_times_s is not None:
                    if len(archive_end_times_s) != k_use:
                        raise ValueError(f"archive_end_times_s length {len(archive_end_times_s)} != {k_use}")
                    end_vals = [float(x) for x in archive_end_times_s]
                    if not all(math.isfinite(x) for x in end_vals):
                        raise ValueError("archive_end_times_s must be finite")
                    arc_end_times_t = torch.tensor([end_vals], device=self.device, dtype=torch.float64)
                else:
                    steps_ago = torch.arange(k_use, 0, -1, device=self.device, dtype=torch.float64)
                    arc_end_times_t = (float(end_now) - steps_ago * float(w) * float(dt_f))[None, :]
        elif archive and self.cfg.archive > 0:
            avail_chunks = (t_len - 1) // w - 1
            k_use = min(int(self.cfg.archive), avail_chunks)
            if k_use >= 1:
                arc_t = _extract_archive_chunks(tape_d, w, k_use)
                arc_edges = self.net.archive_edges(arc_t, dt_t, prior_t)
                if archive_end_times_s is not None:
                    if len(archive_end_times_s) != k_use:
                        raise ValueError(f"archive_end_times_s length {len(archive_end_times_s)} != {k_use}")
                    end_vals = [float(x) for x in archive_end_times_s]
                    if not all(math.isfinite(x) for x in end_vals):
                        raise ValueError("archive_end_times_s must be finite")
                    arc_end_times_t = torch.tensor([end_vals], device=self.device, dtype=torch.float64)
                else:
                    steps_ago = torch.arange(k_use, 0, -1, device=self.device, dtype=torch.float64)
                    arc_end_times_t = (float(end_now) - steps_ago * float(w) * float(dt_f))[None, :]

        if arc_edges is not None:
            k_final = int(arc_edges.shape[1])
            valid_flags = [True] * k_final
            has_explicit_valid = False
            if archive_valid is not None:
                if len(archive_valid) != k_final:
                    raise ValueError(f"archive_valid length {len(archive_valid)} != {k_final}")
                valid_flags = [bool(v) for v in archive_valid]
                has_explicit_valid = True
            if archive_revisions is not None:
                if len(archive_revisions) != k_final:
                    raise ValueError(f"archive_revisions length {len(archive_revisions)} != {k_final}")
                for idx_r, rev_r in enumerate(archive_revisions):
                    if rev_r is None or str(rev_r) != site_rev:
                        valid_flags[idx_r] = False
                has_explicit_valid = True
            # Strict FP64 pre-takeover causality gate: any archive chunk ending strictly after
            # `end_now` is future data relative to initialization and permanently disqualified (#475).
            if arc_end_times_t is not None:
                end_list = arc_end_times_t[0].detach().cpu().tolist()
                for idx_t, t_end in enumerate(end_list):
                    if float(t_end) > float(end_now) + 1e-9:
                        valid_flags[idx_t] = False
                        has_explicit_valid = True
            if has_explicit_valid or not all(valid_flags):
                arc_valid_t = torch.tensor([[1.0 if v else 0.0 for v in valid_flags]], device=self.device, dtype=torch.float32)

        self._fields = fields
        self._role = role
        self._nc = nc
        self._dt = dt_f
        self._dt_t = dt_t
        self._spec_t = spec_t
        self._prior_t = prior_t
        self._latest = latest
        self._unverified = unverified
        self._last_now_s = end_now
        self._last_issues = last_issues
        self._last_decision = None
        self._prev_accepted: dict[str, float] = {}
        self._cur_accepted: dict[str, float] = {}
        for p in fields[nc:]:
            ev_acc = latest.get((p.name, "accepted"))
            if ev_acc is not None and ev_acc.good and math.isfinite(ev_acc.v):
                self._cur_accepted[p.name] = float(ev_acc.v)
        self._prev_requested: dict[str, float] = {}
        self._cur_requested: dict[str, float] = {}
        self._hist = cur
        self._archive_edges = arc_edges
        self._archive_end_times_s = arc_end_times_t
        self._archive_valid = arc_valid_t
        self._ctx = None
        self._tick = 0
        self._initialized = True

    @torch.no_grad()
    def act(
        self,
        observation: Optional[Union[Sequence[Union[Event, Mapping[str, Any]]], torch.Tensor]] = None,
        *,
        now_s: Optional[float] = None,
        state: Optional[Union[SignalStateInput, Sequence[SignalStateInput]]] = None,
        gap_no_events: bool = False,
    ) -> dict[str, Any]:
        """Compute one read-only shadow action (or `NO_ACTION`) at the current decision tick.

        Unified clock, idempotency, and fixed-grid contract across ALL entrypoints (#419, #457, #468, #471):
          - Backward clocks (`now_s < last_now_s`) return `NO_ACTION` (`clock:backward`) and
            non-finite clocks return `NO_ACTION` (`clock:nonfinite`) WITHOUT advancing `tick`
            or mutating history, latest events, context, or cached decision.
          - `act(None)` or `act(None, now_s=last_now_s)` (with `state=None`): evaluates and caches
            the initialized frame on the very first call after `initialize()`, and thereafter
            idempotently returns the cached decision WITHOUT advancing `tick` or altering reasons.
          - Same-tick Event/row calls (`now_s == last_now_s`): exact duplicate packets (e.g.
            OPC UA retransmission) are strictly idempotent (zero history shift, zero `tick`
            increment, identical cached decision). New same-tick revisions (e.g. authority
            revocation, bad quality, ack revision, or split-channel packets) update ONLY the
            current row in place and re-verify safety/proposals without shifting past history
            or incrementing `tick`. Late older samples (`sample < latest.sample`) never
            backfill past rows.
          - Common step-count & outage bound across ALL entrypoints (raw `Event`, `None`/`[]`,
            bare matrix, and matrix + `SignalState`): `gap_s = t_now - last_now_s`,
            `n_steps = 1 if gap_s < 1.5 * dt else max(2, int(round(gap_s / dt)))`,
            `max_gap = max(2 * window, 256)`. Any gap with `n_steps > max_gap` immediately
            returns `NO_ACTION` (`clock:gap_exceeded`) WITHOUT mutating state (re-call
            `initialize()` from full history to resume).
          - Short missed-callback gaps (`2 <= n_steps <= max_gap`):
              * Raw `Event` / `None` / `[]`: causally advances intermediate missing grid slots
                along `last_now_s + k*dt` using ONLY events with `arrival <= t_mid` (matching
                `asof()` bit-for-bit, preserving refresh phase, never backfilling `t_now` state).
              * Matrix/tensor inputs: because a final single row cannot rule out intermediate
                visible events during `(last_now_s, t_now)`, passing only a single row across a
                multi-tick gap returns `NO_ACTION` (`clock:gap_missing_rows`) WITHOUT mutating
                state unless the caller either (a) supplies all `n_steps` rows shaped
                `(n_steps, n_ch, 10)`, (b) explicitly sets `gap_no_events=True` (when pre-gap
                per-signal clocks are verified and no intermediate visible events occurred,
                synthesizing intermediate slots strictly from pre-gap state without backfilling
                reconnected `t_now` authority/data), or (c) re-calls `initialize()`.
          - Direct tensor/array rows enforce the same physical-range, finiteness, validity,
            staleness, ack, and authority checks as raw `Event` inputs. Supply `state` (from
            `asof(..., return_state=True)`) alongside a tensor row to preserve exact per-signal
            clocks; bare tensor rows (`state=None`) NEVER renew cached permissive flags
            (`authority`, `ack`, `ref`) from `accepted`/`pv` age and ALWAYS record restrictions
            authoritatively at `now_s`.
        """
        if not self._initialized or self._hist is None:
            raise RuntimeError("AIO.initialize() must be called before AIO.act()")
        assert self._dt_t is not None and self._spec_t is not None and self._prior_t is not None

        state_seq: Optional[Sequence[SignalStateInput]] = None
        state_single: Optional[SignalStateInput] = None
        if state is not None:
            if isinstance(state, AbcSequence) and not isinstance(state, (str, bytes, AbcMapping, SignalState)):
                if len(state) == 0:
                    raise ValueError("empty state sequence")
                state_seq = state
                state_single = state[-1]
            else:
                state_single = state

        eff_now_s = now_s
        if eff_now_s is None and isinstance(state_single, SignalState) and state_single.now_s is not None:
            eff_now_s = state_single.now_s

        now_val: Optional[float] = None
        clock_same = False
        if eff_now_s is not None:
            now_val = float(eff_now_s)
            if not math.isfinite(now_val):
                return {"status": "NO_ACTION", "reason": ["clock:nonfinite"]}
            clock_tol = 1e-12 * max(1.0, abs(self._last_now_s))
            if math.isclose(now_val, self._last_now_s, rel_tol=0.0, abs_tol=clock_tol):
                now_val = self._last_now_s
                clock_same = True
            elif now_val < self._last_now_s:
                return {"status": "NO_ACTION", "reason": ["clock:backward"]}

        n_ch = len(self._fields)
        same_tick_inplace = False
        if observation is None and state is None and (now_val is None or clock_same):
            if self._last_decision is not None:
                return _copy_decision(self._last_decision)
            issues = list(self._last_issues)
        else:
            is_array = observation is not None and _is_array_like(observation)
            rows_in: Optional[torch.Tensor] = None
            n_rows_in = 0
            if is_array:
                raw = torch.as_tensor(observation, dtype=torch.float32).detach().to(device=self.device)
                if raw.ndim == 2:
                    rows_in = raw.unsqueeze(0)
                elif raw.ndim == 3 and raw.shape[0] >= 1:
                    rows_in = raw
                else:
                    raise ValueError(
                        f"Expected row shape ({n_ch}, {F_REC}) or (n_steps, {n_ch}, {F_REC}), got {tuple(raw.shape)}"
                    )
                if rows_in.shape[1:] != (n_ch, F_REC):
                    raise ValueError(
                        f"Expected row shape ({n_ch}, {F_REC}) or (n_steps, {n_ch}, {F_REC}), got {tuple(raw.shape)}"
                    )
                if not torch.isfinite(rows_in).all() or bool((rows_in[..., 2] < 0).any().item()):
                    raise ValueError("invalid observation row")
                n_rows_in = int(rows_in.shape[0])

            # Unified step-count and outage-limit gate across ALL entrypoints (#468, #471).
            if clock_same:
                t_now = self._last_now_s
                n_steps = 0
            elif now_val is not None:
                t_now = now_val
                gap_s = t_now - self._last_now_s
                n_steps = 1 if gap_s < 1.5 * self._dt else max(2, int(round(gap_s / self._dt)))
            else:
                n_steps = n_rows_in if is_array else 1
                t_now = self._last_now_s + float(n_steps) * self._dt

            max_gap = max(2 * int(self.cfg.window), 256)
            if not clock_same and n_steps > max_gap:
                return {"status": "NO_ACTION", "reason": ["clock:gap_exceeded"]}

            if is_array:
                assert rows_in is not None

                def _mask_dv_row(row_in: torch.Tensor, latest_map: Mapping[tuple[str, str], Event], t_eval: float, has_state: bool) -> torch.Tensor:
                    out_row = _sanitize_dv_tensor(self._fields, self._nc, row_in)
                    if not has_state:
                        return out_row
                    for i_dv, p_dv in enumerate(self._fields[: self._nc]):
                        if p_dv.role != "dv":
                            continue
                        ev_dv = latest_map.get((p_dv.name, "pv"))
                        tol_dv = 1e-6 * max(abs(p_dv.lo), abs(p_dv.hi), p_dv.half)
                        ev_ok = (
                            ev_dv is not None
                            and _is_signal_fresh_and_valid(ev_dv, t_eval, p_dv.seconds_stale)
                            and (p_dv.lo - tol_dv <= ev_dv.v <= p_dv.hi + tol_dv)
                        )
                        if not ev_ok:
                            if out_row is row_in:
                                out_row = row_in.clone()
                            out_row[i_dv, 0] = 0.0
                            out_row[i_dv, 1] = 0.0
                            out_row[i_dv, 3] = 0.0
                    return out_row

                if clock_same:
                    if n_rows_in != 1:
                        raise ValueError(f"Expected 1 row for same-tick update, got {n_rows_in}")
                    if state_seq is not None and len(state_seq) != 1:
                        raise ValueError(f"state sequence length {len(state_seq)} != row count 1")
                    row = rows_in[0]
                    new_latest = dict(self._latest)
                    new_unverified = set(self._unverified)
                    verified_keys: frozenset[tuple[str, str]] = frozenset()
                    is_complete = False
                    if state_single is not None:
                        state_events, state_unv, is_complete = _coerce_signal_state(state_single, self._role, t_now)
                        for ev in state_events.values():
                            _merge_event(new_latest, new_unverified, ev)
                        for k in state_unv:
                            if k not in new_latest:
                                new_unverified.add(k)
                        verified_keys = frozenset(state_events.keys())

                    extra_issues = _apply_bare_row_to_state(
                        self._fields,
                        self._nc,
                        row,
                        t_now,
                        new_latest,
                        new_unverified,
                        verified_keys=verified_keys,
                        complete_state=is_complete,
                    )
                    issues = _inspect_row_issues(self._fields, self._nc, row)
                    issues.extend(extra_issues)
                    if state_single is not None:
                        _, state_issues = _materialize_row(self._fields, new_latest, t_now, self._dt)
                        issues.extend(state_issues)
                        issues.extend(_unverified_issues(new_unverified))
                    issues = sorted(set(issues))

                    row_clean = _mask_dv_row(row, new_latest, t_now, state_single is not None)
                    if (
                        self._tick > 0
                        and torch.equal(self._hist[0, -1], row_clean)
                        and issues == self._last_issues
                        and self._last_decision is not None
                    ):
                        self._latest = new_latest
                        self._unverified = new_unverified
                        return _copy_decision(self._last_decision)
                    hist_upd = self._hist.clone()
                    hist_upd[0, -1] = row_clean
                    self._hist = hist_upd
                    same_tick_inplace = self._tick > 0
                    self._latest = new_latest
                    self._unverified = new_unverified
                    self._last_now_s = t_now
                    self._last_issues = list(issues)
                else:
                    if n_rows_in > n_steps:
                        raise ValueError(f"Received {n_rows_in} observation rows for {n_steps}-tick advance")
                    if state_seq is not None and len(state_seq) != n_rows_in:
                        raise ValueError(f"state sequence length {len(state_seq)} != row count {n_rows_in}")

                    # Short multi-tick gap (2 <= n_steps <= max_gap) on matrix inputs (#471):
                    # refuse single/partial rows by default without mutating state unless caller
                    # supplies all `n_steps` rows OR explicitly declares `gap_no_events=True`
                    # with verified pre-gap per-signal clocks.
                    synthesize_empty_gap = False
                    if n_steps >= 2:
                        if n_rows_in == n_steps:
                            synthesize_empty_gap = False
                        elif n_rows_in == 1 and gap_no_events:
                            if self._unverified:
                                return {"status": "NO_ACTION", "reason": ["clock:gap_missing_rows"]}
                            synthesize_empty_gap = True
                        else:
                            return {"status": "NO_ACTION", "reason": ["clock:gap_missing_rows"]}

                    # Validate explicit `state` upfront before advancing any intermediate slots.
                    parsed_mid_states: list[tuple[dict[tuple[str, str], Event], set[tuple[str, str]], bool]] = []
                    if state_seq is not None:
                        for step_i in range(1, n_steps):
                            t_mid = self._last_now_s + float(step_i) * self._dt
                            parsed_mid_states.append(_coerce_signal_state(state_seq[step_i - 1], self._role, t_mid))
                    state_events_final: dict[tuple[str, str], Event] = {}
                    state_unv_final: set[tuple[str, str]] = set()
                    is_complete_final = False
                    if state_single is not None:
                        state_events_final, state_unv_final, is_complete_final = _coerce_signal_state(
                            state_single, self._role, t_now
                        )

                    new_latest = dict(self._latest)
                    new_unverified = set(self._unverified)
                    hist_cur = self._hist
                    ctx_cur = self._ctx
                    tick_cur = self._tick

                    if n_steps >= 2:
                        if synthesize_empty_gap:
                            # Strictly causal empty-slot advance from pre-gap `self._latest` ONLY:
                            # NEVER backfill reconnected `t_now` row or `state` into earlier slots!
                            for step_i in range(1, n_steps):
                                t_mid = self._last_now_s + float(step_i) * self._dt
                                mid_rows, _ = _materialize_row(self._fields, new_latest, t_mid, self._dt)
                                mid_t = torch.tensor(mid_rows, device=self.device, dtype=torch.float32)
                                if not torch.isfinite(mid_t).all():
                                    raise ValueError("nonfinite")
                                hist_cur = torch.cat((hist_cur[:, 1:], mid_t[None, None]), dim=1)
                                if ctx_cur is None or (tick_cur % self.cfg.refresh == 0):
                                    ctx_cur = self._context_at(hist_cur, t_mid)
                                tick_cur += 1
                        else:
                            # All `n_steps` rows supplied: advance rows `0 .. n_steps-2` in causal order.
                            for step_i in range(1, n_steps):
                                t_mid = self._last_now_s + float(step_i) * self._dt
                                mid_row = rows_in[step_i - 1]
                                if parsed_mid_states:
                                    mid_ev, mid_unv, mid_complete = parsed_mid_states[step_i - 1]
                                    for ev in mid_ev.values():
                                        _merge_event(new_latest, new_unverified, ev)
                                    for k in mid_unv:
                                        if k not in new_latest:
                                            new_unverified.add(k)
                                    _apply_bare_row_to_state(
                                        self._fields,
                                        self._nc,
                                        mid_row,
                                        t_mid,
                                        new_latest,
                                        new_unverified,
                                        verified_keys=frozenset(mid_ev.keys()),
                                        complete_state=mid_complete,
                                    )
                                    mid_clean = _mask_dv_row(mid_row, new_latest, t_mid, True)
                                else:
                                    if not is_complete_final:
                                        _apply_bare_row_to_state(
                                            self._fields,
                                            self._nc,
                                            mid_row,
                                            t_mid,
                                            new_latest,
                                            new_unverified,
                                            verified_keys=frozenset(),
                                            complete_state=False,
                                        )
                                    mid_clean = _mask_dv_row(mid_row, new_latest, t_mid, False)
                                hist_cur = torch.cat((hist_cur[:, 1:], mid_clean[None, None]), dim=1)
                                if ctx_cur is None or (tick_cur % self.cfg.refresh == 0):
                                    ctx_cur = self._context_at(hist_cur, t_mid)
                                tick_cur += 1

                    # Final row at `t_now`: apply explicit `state_single` only at `t_now`.
                    row = rows_in[-1]
                    verified_keys_final: frozenset[tuple[str, str]] = frozenset()
                    if state_single is not None:
                        for ev in state_events_final.values():
                            _merge_event(new_latest, new_unverified, ev)
                        for k in state_unv_final:
                            if k not in new_latest:
                                new_unverified.add(k)
                        verified_keys_final = frozenset(state_events_final.keys())

                    extra_issues = _apply_bare_row_to_state(
                        self._fields,
                        self._nc,
                        row,
                        t_now,
                        new_latest,
                        new_unverified,
                        verified_keys=verified_keys_final,
                        complete_state=is_complete_final,
                    )
                    issues = _inspect_row_issues(self._fields, self._nc, row)
                    issues.extend(extra_issues)
                    if state_single is not None:
                        _, state_issues = _materialize_row(self._fields, new_latest, t_now, self._dt)
                        issues.extend(state_issues)
                        issues.extend(_unverified_issues(new_unverified))
                    issues = sorted(set(issues))

                    row_clean = _mask_dv_row(row, new_latest, t_now, state_single is not None)
                    self._hist = torch.cat((hist_cur[:, 1:], row_clean[None, None]), dim=1)
                    self._ctx = ctx_cur
                    self._tick = tick_cur
                    self._latest = new_latest
                    self._unverified = new_unverified
                    self._last_now_s = t_now
                    self._last_issues = list(issues)
            else:
                if state_seq is not None and len(state_seq) != 1:
                    raise ValueError("Event/None act() expects a single SignalState, not a multi-row sequence")
                events_in = () if observation is None else observation
                coerced = [_coerce_event(e) for e in events_in]
                for e in coerced:
                    _validate_event(e, self._role)
                ordered = sorted(coerced, key=lambda o: o.arrival)
                new_latest = dict(self._latest)
                new_unverified = set(self._unverified)

                if clock_same:
                    if state_single is not None:
                        state_events, state_unv, _ = _coerce_signal_state(state_single, self._role, t_now)
                        for ev in state_events.values():
                            _merge_event(new_latest, new_unverified, ev)
                        for k in state_unv:
                            if k not in new_latest:
                                new_unverified.add(k)
                    for e in ordered:
                        if e.arrival <= t_now:
                            _merge_event(new_latest, new_unverified, e)
                    rows, issues_raw = _materialize_row(
                        self._fields,
                        new_latest,
                        t_now,
                        self._dt,
                        prev_accepted=self._prev_accepted,
                        prev_requested=self._prev_requested,
                    )
                    if new_unverified:
                        issues_raw.extend(_unverified_issues(new_unverified))
                    issues = sorted(set(issues_raw))
                    row_t = torch.tensor(rows, device=self.device, dtype=torch.float32)
                    if not torch.isfinite(row_t).all():
                        raise ValueError("nonfinite")
                    if self._tick > 0:
                        if (
                            torch.equal(self._hist[0, -1], row_t)
                            and issues == self._last_issues
                            and self._last_decision is not None
                        ):
                            self._latest = new_latest
                            self._unverified = new_unverified
                            return _copy_decision(self._last_decision)
                        same_tick_inplace = True
                    hist_upd = self._hist.clone()
                    hist_upd[0, -1] = row_t
                    self._hist = hist_upd
                    self._latest = new_latest
                    self._unverified = new_unverified
                    self._last_now_s = t_now
                    self._last_issues = list(issues)
                else:
                    # Validate explicit `state` upfront before advancing any intermediate grid slots.
                    state_events_final = {}
                    state_unv_final = set()
                    if state_single is not None:
                        state_events_final, state_unv_final, _ = _coerce_signal_state(state_single, self._role, t_now)

                    hist_cur = self._hist
                    ctx_cur = self._ctx
                    tick_cur = self._tick
                    cursor = 0
                    prev_acc_cur = dict(self._cur_accepted)
                    prev_req_cur = dict(self._cur_requested) if n_steps == 1 else {}
                    # Advance missed intermediate grid slots strictly causally (arrival <= t_mid),
                    # matching `asof()` and preserving context refresh phase without emitting past actions (#468).
                    for step_i in range(1, n_steps):
                        t_mid = self._last_now_s + float(step_i) * self._dt
                        while cursor < len(ordered) and ordered[cursor].arrival <= t_mid:
                            _merge_event(new_latest, new_unverified, ordered[cursor])
                            cursor += 1
                        mid_rows, _ = _materialize_row(
                            self._fields,
                            new_latest,
                            t_mid,
                            self._dt,
                            prev_accepted=prev_acc_cur,
                        )
                        for p in self._fields[self._nc :]:
                            ev_acc = new_latest.get((p.name, "accepted"))
                            if (
                                ev_acc is not None
                                and ev_acc.good
                                and math.isfinite(ev_acc.v)
                                and (t_mid - ev_acc.sample) <= p.seconds_stale
                            ):
                                prev_acc_cur[p.name] = float(ev_acc.v)
                        mid_t = torch.tensor(mid_rows, device=self.device, dtype=torch.float32)
                        if not torch.isfinite(mid_t).all():
                            raise ValueError("nonfinite")
                        hist_cur = torch.cat((hist_cur[:, 1:], mid_t[None, None]), dim=1)
                        if ctx_cur is None or (tick_cur % self.cfg.refresh == 0):
                            ctx_cur = self._context_at(hist_cur, t_mid)
                        tick_cur += 1

                    for ev in state_events_final.values():
                        _merge_event(new_latest, new_unverified, ev)
                    for k in state_unv_final:
                        if k not in new_latest:
                            new_unverified.add(k)
                    while cursor < len(ordered) and ordered[cursor].arrival <= t_now:
                        _merge_event(new_latest, new_unverified, ordered[cursor])
                        cursor += 1

                    rows, issues_raw = _materialize_row(
                        self._fields,
                        new_latest,
                        t_now,
                        self._dt,
                        prev_accepted=prev_acc_cur,
                        prev_requested=prev_req_cur,
                    )
                    if new_unverified:
                        issues_raw.extend(_unverified_issues(new_unverified))
                    issues = sorted(set(issues_raw))
                    row_t = torch.tensor(rows, device=self.device, dtype=torch.float32)
                    if not torch.isfinite(row_t).all():
                        raise ValueError("nonfinite")
                    self._hist = torch.cat((hist_cur[:, 1:], row_t[None, None]), dim=1)
                    self._ctx = ctx_cur
                    self._tick = tick_cur
                    self._latest = new_latest
                    self._unverified = new_unverified
                    self._last_now_s = t_now
                    self._last_issues = list(issues)
                    self._prev_accepted = prev_acc_cur
                    self._prev_requested = prev_req_cur
                    cur_acc_now = dict(prev_acc_cur)
                    for p in self._fields[self._nc :]:
                        ev_acc = new_latest.get((p.name, "accepted"))
                        if (
                            ev_acc is not None
                            and ev_acc.good
                            and math.isfinite(ev_acc.v)
                            and (t_now - ev_acc.sample) <= p.seconds_stale
                        ):
                            cur_acc_now[p.name] = float(ev_acc.v)
                    self._cur_accepted = cur_acc_now

        eff_tick = (self._tick - 1) if same_tick_inplace else self._tick
        if self._ctx is None or (eff_tick % self.cfg.refresh == 0):
            self._ctx = self._context_at(self._hist, self._last_now_s)
        fast = fast_inputs(self._hist[:, -self.cfg.fast - 1 :], self._spec_t, self._nc, spec_dim=self.cfg.spec_dim)
        mu = self.net.act(self._ctx, fast[:, None])[:, 0]
        action_row = decode(mu, self.cfg.deadband)[0].detach().cpu().tolist()
        if not same_tick_inplace:
            self._tick += 1

        decision = _evaluate_shadow_gate(self._fields, self._nc, self._hist[0, -1], action_row, issues)
        if self.closed_loop and decision.get("status") in ("SHADOW", "ACT"):
            self._cur_requested = {
                p.name: max(-1.0, min(1.0, float(a_val)))
                for p, a_val in zip(self._fields[self._nc :], action_row)
            }
        else:
            self._cur_requested = {}
        self._last_decision = _copy_decision(decision)
        return decision


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Offline read-only shadow handoff probe for AIO M.4.")
    ap.add_argument("actor")
    ap.add_argument("json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    obj = json.loads(Path(a.json).read_text())
    net = load_m4_actor(a.actor)
    site = obj["site"]
    z, g = asof(site, [Event(**v) for v in obj["events"]], obj["start"], obj["n"])
    if len(z) < 1 + net.cfg.window * (1 + net.cfg.archive):
        print(json.dumps({"status": "NO_ACTION", "reason": ["short_history"]}))
        return
    print(json.dumps(first_actions(net, site, z[None], [g[-1]])[0]))


__all__ = [
    "Channel",
    "Event",
    "SignalRecord",
    "SignalState",
    "manifest",
    "asof",
    "bounded",
    "first_actions",
    "AIO",
]

if __name__ == "__main__":
    main()
