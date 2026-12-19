"""Offline site handoff adapter and high-level shadow deployment facade (`AIO`) for AIO M.4.

Hard operational guarantees:
  - Strictly read-only / shadow mode: NO transport client, NO equipment I/O, NO approval or
    write entry point. Every decision returns strictly `SHADOW` or `NO_ACTION`.
  - Strictly causal as-of replay: timestamps are seconds on a single monotonic clock. Late
    arrivals never backfill earlier ticks and never overwrite newer samples.
  - Strict manifest & safety gating: stale sensors, missing/revoked authority, unconfirmed
    command readbacks, out-of-bounds states, off-grid commands, or empty quantized command
    grids are unconditionally rejected with `NO_ACTION`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core import DirectPolicy, F_REC, decode, fast_inputs, load_m4_actor

_VALID_PRIOR_TRIPLES = frozenset({(0, 0, 1), (1, 0, 0), (1, -1, 1), (1, 1, 1)})
_CV_KINDS = frozenset({"ref", "pv"})
_MV_KINDS = frozenset({"accepted", "actual", "requested_fraction", "authority", "ack"})


@dataclass(frozen=True)
class Channel:
    """Fixed engineering channel specification (no whole-trace statistics)."""

    name: str
    units: str
    role: str                     # "cv", "direct", "sp"
    lo: float
    hi: float
    seconds_stale: float
    center: float                 # fixed engineering origin
    half: float                   # MV is always mapped to [-1, 1]
    step: float                   # CV tolerance or max MV increment per nominal decision
    weight: float = 1.0
    quantum: float = 0.0          # command grid {lo + k * quantum}; 0 disables quantization

    def __post_init__(self) -> None:
        xs = (
            self.lo,
            self.hi,
            self.seconds_stale,
            self.center,
            self.half,
            self.step,
            self.weight,
            self.quantum,
        )
        if (
            not self.name
            or not self.units
            or self.role not in ("cv", "direct", "sp")
            or not all(map(math.isfinite, xs))
        ):
            raise ValueError(f"Invalid channel specification: {self!r}")
        if not (
            self.lo < self.hi
            and min(self.step, self.half, self.weight, self.seconds_stale) > 0.0
            and self.quantum >= 0.0
        ):
            raise ValueError(f"Invalid channel ranges: {self!r}")
        if self.role != "cv" and (
            not math.isclose(self.lo, self.center - self.half, abs_tol=1e-8)
            or not math.isclose(self.hi, self.center + self.half, abs_tol=1e-8)
        ):
            raise ValueError("MV normalization must agree with engineering limits")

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


def _is_array_like(obj: Any) -> bool:
    return isinstance(obj, torch.Tensor) or (hasattr(obj, "shape") and hasattr(obj, "dtype"))


def _coerce_event(ev: Union[Event, Mapping[str, Any]]) -> Event:
    if isinstance(ev, Event):
        return ev
    if isinstance(ev, Mapping):
        return Event(**ev)
    raise TypeError(f"Expected Event or mapping, got {type(ev).__name__}")


def _validate_event(e: Event, role: Mapping[str, str]) -> None:
    if e.tag not in role:
        raise ValueError(f"unknown signal: {e.tag!r}")
    allowed = _CV_KINDS if role[e.tag] == "cv" else _MV_KINDS
    if e.kind not in allowed:
        raise ValueError(f"unknown signal kind {e.kind!r} for {e.tag!r} (role={role[e.tag]!r})")
    if not (math.isfinite(e.sample) and math.isfinite(e.arrival) and e.sample <= e.arrival):
        raise ValueError(f"bad clocks for event {e!r}")


def _materialize_row(
    fields: Sequence[Channel],
    latest: Mapping[tuple[str, str], Event],
    now: float,
    dt: float,
) -> tuple[list[list[float]], list[str]]:
    """Materialize one causal `(N, 10)` record row and its list of gate issues at `now`."""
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
        else:
            q, ok, age = read("accepted", p.center)
            act, seen, _ = read("actual", q)
            request, valid, _ = read("requested_fraction")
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
                    request if valid else 0.0,
                    (q - act) / p.half,
                    seen,
                    sat * seen,
                    ack_f,
                    auth_f,
                    1.0 if p.role == "direct" else 0.5,
                ]
            )
    return rows, issues


def manifest(raw: Mapping[str, Any]) -> tuple[list[Channel], int, float, torch.Tensor, torch.Tensor]:
    """Validate a site manifest dictionary and build `(fields, nc, dt, spec, prior)`."""
    raw_fields = raw["fields"]
    fields = [x if isinstance(x, Channel) else Channel(**x) for x in raw_fields]
    c = sum(p.role == "cv" for p in fields)
    if not (0 < c < len(fields)) or any(p.role != "cv" for p in fields[:c]):
        raise ValueError("CV then MV")
    if len(set(p.name for p in fields)) != len(fields):
        raise ValueError("duplicate tag")
    dt_val = raw.get("dt")
    if not raw.get("revision") or dt_val is None or not math.isfinite(dt_val) or dt_val <= 0:
        raise ValueError("revision or dt")
    prior = torch.as_tensor(raw["edges"], dtype=torch.float32).clone()
    if prior.shape != (c, len(fields) - c, 3):
        raise ValueError("edge shape")
    for v in prior.reshape(-1, 3).tolist():
        if tuple(v) not in _VALID_PRIOR_TRIPLES:
            raise ValueError("edge values")
    spec = torch.tensor(
        [[p.norm(p.lo), p.norm(p.hi), p.step / p.half, p.weight, 0.0, 0.0] for p in fields],
        dtype=torch.float32,
    )
    return fields, c, float(dt_val), spec, prior


def _asof_with_state(
    site: Mapping[str, Any],
    events: Sequence[Union[Event, Mapping[str, Any]]],
    start: float,
    n: int,
) -> tuple[torch.Tensor, list[list[str]], dict[tuple[str, str], Event]]:
    fields, _, dt, spec, _ = manifest(site)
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
    cursor = 0
    latest: dict[tuple[str, str], Event] = {}
    for k in range(n):
        now = start + k * dt
        while cursor < len(ordered) and ordered[cursor].arrival <= now:
            e = ordered[cursor]
            cursor += 1
            key = (e.tag, e.kind)
            if key not in latest or latest[key].sample <= e.sample:
                latest[key] = e
        rows, issues = _materialize_row(fields, latest, now, dt)
        tape.append(rows)
        gates.append(issues)
    z = torch.tensor(tape, dtype=torch.float32)
    if not (torch.isfinite(z).all() and torch.isfinite(spec).all()):
        raise ValueError("nonfinite")
    return z, gates, latest


def asof(
    site: Mapping[str, Any],
    events: Sequence[Union[Event, Mapping[str, Any]]],
    start: float,
    n: int,
) -> tuple[torch.Tensor, list[list[str]]]:
    """Materialize a strictly causal tape `(n, C+M, 10)` and per-tick issue lists.

    Simultaneous records resolve by source order. A late laboratory point never rewrites
    earlier records and never replaces a newer sample.
    """
    z, gates, _ = _asof_with_state(site, events, start, n)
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


def _latest_from_row(
    fields: Sequence[Channel],
    nc: int,
    row: torch.Tensor,
    now_s: float,
) -> dict[tuple[str, str], Event]:
    """Synthesize authoritative per-channel `Event` state from a pre-materialized `(N, 10)` row.

    Updating `self._latest` from every ingested tensor row ensures subsequent `act(None, now_s=...)`
    or `act([], now_s=...)` calls advance age from the tensor state and NEVER resurrect older,
    looser cached events (e.g. pre-revocation authority). Newer explicit events (`sample >= now_s`)
    cleanly update the signals they carry.
    """
    latest: dict[tuple[str, str], Event] = {}
    vals = row.detach().cpu().tolist()
    t_now = float(now_s)
    for i, p in enumerate(fields):
        r = vals[i]
        age = max(0.0, float(r[2]))
        t_sample = min(t_now, t_now - age)
        if i < nc:
            pv_n, ok_f, ref_n = float(r[0]), float(r[1]), float(r[3])
            pv = p.center + pv_n * p.half
            ref = p.center + ref_n * p.half
            cv_good = ok_f == 1.0
            latest[(p.name, "pv")] = Event(p.name, "pv", t_sample, t_now, pv, cv_good)
            latest[(p.name, "ref")] = Event(
                p.name, "ref", t_sample if cv_good else t_now, t_now, ref, cv_good
            )
        else:
            q_n, ok_f, req_f, gap_n, seen_f, ack_f, auth_f = (
                float(r[0]),
                float(r[1]),
                float(r[3]),
                float(r[4]),
                float(r[5]),
                float(r[7]),
                float(r[8]),
            )
            q = p.center + q_n * p.half
            act = q - gap_n * p.half
            acc_good = ok_f == 1.0
            latest[(p.name, "accepted")] = Event(p.name, "accepted", t_sample, t_now, q, acc_good)
            if seen_f > 0.0:
                latest[(p.name, "actual")] = Event(p.name, "actual", t_sample, t_now, act, True)
            else:
                latest[(p.name, "actual")] = Event(p.name, "actual", t_now, t_now, q, False)
            if req_f != 0.0:
                latest[(p.name, "requested_fraction")] = Event(
                    p.name, "requested_fraction", t_sample, t_now, req_f, True
                )
            else:
                latest[(p.name, "requested_fraction")] = Event(
                    p.name, "requested_fraction", t_now, t_now, 0.0, False
                )
            if ack_f == 1.0:
                latest[(p.name, "ack")] = Event(p.name, "ack", t_sample, t_now, 1.0, True)
            else:
                latest[(p.name, "ack")] = Event(p.name, "ack", t_now, t_now, 0.0, True)
            if auth_f == 1.0:
                latest[(p.name, "authority")] = Event(p.name, "authority", t_sample, t_now, 1.0, True)
            else:
                latest[(p.name, "authority")] = Event(p.name, "authority", t_now, t_now, 0.0, True)
    return latest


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
) -> list[dict[str, Any]]:
    """Independent handover probes with zero accumulated interventions on passive recordings."""
    fields, c, dt, spec, prior = manifest(site)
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
    hist_d = hist.to(device=dev, dtype=torch.float32)
    s = spec.to(device=dev, dtype=torch.float32)[None].expand(b, -1, -1)
    p_use = (prior if prior_override is None else prior_override).to(device=dev, dtype=torch.float32)
    d = torch.full((b,), dt, device=dev, dtype=torch.float32)
    cur = hist_d[:, -w - 1 :]
    arc = _extract_archive_chunks(hist_d, w, k_arc) if k_arc > 0 else None
    fast = fast_inputs(cur[:, -net.cfg.fast - 1 :], s, c)
    z = net(cur, d, p_use[None].expand(b, -1, -1, -1), fast[:, None], arc)[:, 0]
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

    def __init__(self, net: DirectPolicy, device: Optional[Union[str, torch.device]] = None) -> None:
        self.net = net.eval()
        if device is not None:
            self.device = torch.device(device)
            self.net.to(self.device)
        else:
            self.device = next(self.net.parameters()).device
        self.cfg = self.net.cfg
        self._initialized: bool = False
        self._fields: list[Channel] = []
        self._role: dict[str, str] = {}
        self._nc: int = 0
        self._dt: float = 1.0
        self._dt_t: Optional[torch.Tensor] = None
        self._spec_t: Optional[torch.Tensor] = None
        self._prior_t: Optional[torch.Tensor] = None
        self._latest: dict[tuple[str, str], Event] = {}
        self._last_now_s: float = 0.0
        self._last_issues: list[str] = []
        self._last_decision: Optional[dict[str, Any]] = None
        self._hist: Optional[torch.Tensor] = None
        self._archive_edges: Optional[torch.Tensor] = None
        self._ctx: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._tick: int = 0

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> AIO:
        """Load a serialized AIO M.4 checkpoint (`actor.pt`/`best.pt`/`last.pt`) into shadow mode."""
        net = load_m4_actor(path, device=device)
        return cls(net, device=device)

    @property
    def has_archive(self) -> bool:
        """True if at least one prehistory archive chunk is encoded for the active takeover."""
        return self._archive_edges is not None and self._archive_edges.shape[1] > 0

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
        self._last_now_s = 0.0
        self._last_issues = []
        self._last_decision = None
        self._hist = None
        self._archive_edges = None
        self._ctx = None
        self._tick = 0

    @torch.no_grad()
    def initialize(
        self,
        site_manifest: Optional[Mapping[str, Any]] = None,
        history_events: Optional[Union[Sequence[Union[Event, Mapping[str, Any]]], torch.Tensor]] = None,
        start: float = 0.0,
        n_ticks: Optional[int] = None,
        *,
        channels: Optional[Sequence[Union[Channel, Mapping[str, Any]]]] = None,
        edges: Any = None,
        dt: Optional[float] = None,
        history: Optional[Union[Sequence[Union[Event, Mapping[str, Any]]], torch.Tensor]] = None,
        revision: str = "v1",
        archive: bool = True,
        prior_override: Optional[torch.Tensor] = None,
    ) -> None:
        """Initialize a new takeover session, clearing any prior context and encoding archive once.

        Accepts either:
          - `initialize(site_manifest, history_events, start, n_ticks)`
          - `initialize(channels=..., edges=..., dt=..., history=...)`
        where `history_events` / `history` may be either raw causal `Event` records or a
        pre-materialized `(T, C+M, 10)` tape tensor.
        """
        # Always wipe prior context first so failed initialization never leaks stale state.
        self.clear_context()

        if site_manifest is None:
            if channels is None or edges is None or dt is None:
                raise ValueError("Provide either `site_manifest` or (`channels`, `edges`, `dt`)")
            site: Mapping[str, Any] = {
                "revision": revision,
                "dt": float(dt),
                "fields": list(channels),
                "edges": edges,
            }
        else:
            site = site_manifest

        hist_in = history_events if history_events is not None else history
        if hist_in is None:
            raise ValueError("initialize() requires `history_events` or `history`")

        fields, nc, dt_f, spec, prior = manifest(site)
        if prior_override is not None:
            prior = torch.as_tensor(prior_override, dtype=torch.float32).clone()
            if prior.shape != (nc, len(fields) - nc, 3):
                raise ValueError("prior_override shape mismatch")

        n_ch = len(fields)
        w = self.cfg.window

        if _is_array_like(hist_in):
            tape = torch.as_tensor(hist_in, dtype=torch.float32).detach()
            if tape.ndim == 4 and tape.shape[0] == 1:
                tape = tape[0]
            if tape.ndim != 3 or tape.shape[1:] != (n_ch, F_REC):
                raise ValueError(f"Expected history tensor shape (T, {n_ch}, {F_REC}), got {tuple(tape.shape)}")
            if not torch.isfinite(tape).all() or bool((tape[..., 2] < 0).any().item()):
                raise ValueError("invalid tape")
            t_len = tape.shape[0]
            last_issues = _inspect_row_issues(fields, nc, tape[-1])
            end_now = float(start) + (t_len - 1) * dt_f
            latest = _latest_from_row(fields, nc, tape[-1], end_now)
        else:
            if n_ticks is None:
                raise ValueError("`n_ticks` is required when initializing from raw Event history")
            tape, gates, latest = _asof_with_state(site, hist_in, float(start), int(n_ticks))
            t_len = tape.shape[0]
            last_issues = list(gates[-1])
            end_now = float(start) + (t_len - 1) * dt_f

        if t_len < w + 1:
            raise ValueError(f"short prehistory: need at least {w + 1} ticks, got {t_len}")

        tape_d = tape.to(device=self.device, dtype=torch.float32)[None]  # (1, T, N, 10)
        dt_t = torch.tensor([dt_f], device=self.device, dtype=torch.float32)
        spec_t = spec.to(device=self.device, dtype=torch.float32)[None]
        prior_t = prior.to(device=self.device, dtype=torch.float32)[None]

        cur = tape_d[:, -w - 1 :].clone()
        arc_edges: Optional[torch.Tensor] = None
        if archive and self.cfg.archive > 0:
            avail_chunks = (t_len - 1) // w - 1
            k_use = min(int(self.cfg.archive), avail_chunks)
            if k_use >= 1:
                arc_t = _extract_archive_chunks(tape_d, w, k_use)
                arc_edges = self.net.archive_edges(arc_t, dt_t, prior_t)

        self._fields = fields
        self._role = {p.name: p.role for p in fields}
        self._nc = nc
        self._dt = dt_f
        self._dt_t = dt_t
        self._spec_t = spec_t
        self._prior_t = prior_t
        self._latest = latest
        self._last_now_s = end_now
        self._last_issues = last_issues
        self._last_decision = None
        self._hist = cur
        self._archive_edges = arc_edges
        self._ctx = None
        self._tick = 0
        self._initialized = True

    @torch.no_grad()
    def act(
        self,
        observation: Optional[Union[Sequence[Union[Event, Mapping[str, Any]]], torch.Tensor]] = None,
        *,
        now_s: Optional[float] = None,
    ) -> dict[str, Any]:
        """Compute one read-only shadow action (or `NO_ACTION`) at the current decision tick.

        Clock and idempotency contract:
          - Backward clocks (`now_s < last_now_s`) return `NO_ACTION` (`clock:backward`)
            WITHOUT advancing `tick` or mutating history, latest events, or cached decision.
          - `act(None)` or `act(None, now_s=last_now_s)`: evaluates and caches the initialized
            frame on the very first call after `initialize()`, and thereafter idempotently
            returns the cached decision WITHOUT advancing `tick` or altering rejection reasons.
          - `act(None, now_s=t)` with `t > last_now_s`: advances the clock identically to
            `act([], now_s=t)`, recomputing every signal's age against `t`.
          - Direct tensor/array rows enforce the same physical-range, finiteness, validity,
            staleness, ack, and authority checks as raw `Event` inputs.
        """
        if not self._initialized or self._hist is None:
            raise RuntimeError("AIO.initialize() must be called before AIO.act()")
        assert self._dt_t is not None and self._spec_t is not None and self._prior_t is not None

        now_val: Optional[float] = None
        clock_same = False
        if now_s is not None:
            now_val = float(now_s)
            if not math.isfinite(now_val):
                return {"status": "NO_ACTION", "reason": ["clock:nonfinite"]}
            clock_tol = 1e-12 * max(1.0, abs(self._last_now_s))
            if math.isclose(now_val, self._last_now_s, rel_tol=0.0, abs_tol=clock_tol):
                now_val = self._last_now_s
                clock_same = True
            elif now_val < self._last_now_s:
                return {"status": "NO_ACTION", "reason": ["clock:backward"]}

        n_ch = len(self._fields)
        if observation is None and (now_val is None or clock_same):
            if self._last_decision is not None:
                return _copy_decision(self._last_decision)
            issues = list(self._last_issues)
        elif observation is not None and _is_array_like(observation):
            row = torch.as_tensor(observation, dtype=torch.float32).detach().to(device=self.device)
            if row.ndim == 3 and row.shape[0] == 1:
                row = row[0]
            if row.ndim != 2 or row.shape != (n_ch, F_REC):
                raise ValueError(f"Expected row shape ({n_ch}, {F_REC}), got {tuple(row.shape)}")
            if not torch.isfinite(row).all() or bool((row[..., 2] < 0).any().item()):
                raise ValueError("invalid observation row")
            t_now = now_val if now_val is not None else (self._last_now_s + self._dt)
            self._hist = torch.cat((self._hist[:, 1:], row[None, None]), dim=1)
            self._latest = _latest_from_row(self._fields, self._nc, row, t_now)
            self._last_now_s = t_now
            issues = _inspect_row_issues(self._fields, self._nc, row)
            self._last_issues = list(issues)
        else:
            t_now = now_val if now_val is not None else (self._last_now_s + self._dt)
            events_in = () if observation is None else observation
            coerced = [_coerce_event(e) for e in events_in]
            for e in coerced:
                _validate_event(e, self._role)
            for e in sorted(coerced, key=lambda o: o.arrival):
                if e.arrival <= t_now:
                    key = (e.tag, e.kind)
                    if key not in self._latest or self._latest[key].sample <= e.sample:
                        self._latest[key] = e
            rows, issues = _materialize_row(self._fields, self._latest, t_now, self._dt)
            row_t = torch.tensor(rows, device=self.device, dtype=torch.float32)
            if not torch.isfinite(row_t).all():
                raise ValueError("nonfinite")
            self._hist = torch.cat((self._hist[:, 1:], row_t[None, None]), dim=1)
            self._last_now_s = t_now
            self._last_issues = list(issues)

        if self._ctx is None or (self._tick % self.cfg.refresh == 0):
            self._ctx = self.net.context(self._hist, self._dt_t, self._prior_t, self._archive_edges)
        fast = fast_inputs(self._hist[:, -self.cfg.fast - 1 :], self._spec_t, self._nc)
        mu = self.net.act(self._ctx, fast[:, None])[:, 0]
        action_row = decode(mu, self.cfg.deadband)[0].detach().cpu().tolist()
        self._tick += 1

        decision = _evaluate_shadow_gate(self._fields, self._nc, self._hist[0, -1], action_row, issues)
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
    "manifest",
    "asof",
    "bounded",
    "first_actions",
    "AIO",
]

if __name__ == "__main__":
    main()
