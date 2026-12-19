"""Offline read-only recorded-data diagnostic audit for AIO M.4 (`SACAC`, `DAISY`, `TCLab`).

STRICT METHODOLOGICAL BOUNDARY:
  - Every cut is an independent single-step shadow handover probe via `aio.m4.handoff.first_actions`.
  - Recommended actions are NEVER applied to the physical plant and NEVER rolled out causally.
  - Passive historical recordings do NOT contain counterfactual trajectories and CANNOT score
    closed-loop control performance, stability, or field takeover readiness.
  - No raw plant record or absolute plant value is exported; no live network fetch is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union
import zipfile

import numpy as np
import torch

from aio.m4.core import DirectPolicy, load_m4_actor, model_name, model_size
from aio.m4.handoff import Event, asof, first_actions, manifest
from aio.m4.train import write_text_atomic

METHODOLOGICAL_NOTE: str = (
    "OFFLINE DIAGNOSTIC ONLY — NOT CLOSED-LOOP VALIDATION. "
    "Every cut is an independent single-step shadow handover probe on passive historical "
    "instrument recordings; recommended actions are never applied to the physical plant and "
    "the log does not contain counterfactual responses. Passive historical replay CANNOT score "
    "closed-loop control performance, stability, or takeover capability. Cuts share overlapping "
    "history and are not independent plant instances."
)

RECORDED_META: dict[str, dict[str, Any]] = {
    "paper": {
        "url": "https://sacac.org.za/resources/",
        "sha256": "3cb0dd0a47c3f823b2933d94c2c800313a74e51fd6f9740df71ecb7243555be9",
        "default_files": (
            "other-F-paper-horch-2003-2.csv",
            "paper.zip",
            "sacac_paper.zip",
            "sacac.zip",
            "paper.csv",
        ),
        "description": "SACAC paper-mill flow loop (Horch 2003)",
        "diag_direction": 1,
        "history_target": "logged",
    },
    "exchanger": {
        "url": "https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/exchanger.dat.gz",
        "sha256": "9ceb12c4d6a18cae00ec2d0aed730de2bf86f9d1b9f4cc2187ca03bf9ffb1117",
        "default_files": (
            "exchanger.dat.gz",
            "daisy_exchanger.dat.gz",
            "exchanger.dat",
        ),
        "description": "DAISY liquid-saturated steam heat exchanger",
        "diag_direction": -1,
        "history_target": "contemporaneous PV",
    },
    "tclab": {
        "url": "https://apmonitor.com/do/uploads/Main/tclab_dyn_data2.txt",
        "sha256": "78d9b6c6f575696daec11749b82b1fc6fcea4e200441d29c6766df7f05e13429",
        "default_files": (
            "tclab_dyn_data2.txt",
            "tclab.txt",
            "tclab.csv",
        ),
        "description": "TCLab dual-heater thermal bench",
        "diag_direction": 1,
        "history_target": "contemporaneous PV",
    },
}


def _channel_dict(
    name: str,
    units: str,
    role: str,
    lo: float,
    hi: float,
    step: float,
    center: Optional[float] = None,
    half: Optional[float] = None,
    seconds_stale: float = 1.5,
) -> dict[str, Any]:
    return dict(
        name=name,
        units=units,
        role=role,
        lo=float(lo),
        hi=float(hi),
        step=float(step),
        seconds_stale=float(seconds_stale),
        center=float((lo + hi) / 2.0 if center is None else center),
        half=float((hi - lo) / 2.0 if half is None else half),
        weight=1.0 if role == "cv" else 0.035,
    )


@dataclass(frozen=True)
class RecordedSeries:
    """Normalized offline instrument series ready for causal `asof()` materialization."""

    name: str
    site: dict[str, Any]
    y: np.ndarray                  # (N, C)
    ref: np.ndarray                # (N, C)
    q: np.ndarray                  # (N, M)
    diag: int                      # +1 or -1 expected diagonal action sign
    delta: float                   # target step size in engineering units
    has_logged_ref: bool           # True when `ref` holds real logged setpoints
    url: str = ""
    sha256: str = ""
    history_target: str = "logged"
    authority: Optional[np.ndarray] = None        # (N, M) 1.0=authorized, 0.0=revoked
    ack: Optional[np.ndarray] = None              # (N, M) 1.0=confirmed, 0.0=unconfirmed
    pv_good: Optional[np.ndarray] = None          # (N, C) bool sensor quality flag
    pv_stale_delay: Optional[np.ndarray] = None   # (N, C) seconds sample age at arrival


def parse_recorded_dataset(
    kind: str,
    file_path: Union[str, Path],
    *,
    verify_hash: bool = True,
) -> RecordedSeries:
    """Parse a locally cached `paper` (SACAC), `exchanger` (DAISY), or `tclab` recording."""
    if kind not in RECORDED_META:
        raise ValueError(f"Unknown recorded dataset kind {kind!r}; expected one of {tuple(RECORDED_META)}")
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Recorded dataset file not found for {kind!r}: {path}")

    if kind == "paper":
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                member = next(n for n in zf.namelist() if n.endswith("other-F-paper-horch-2003-2.csv"))
                raw_bytes = zf.read(member)
        else:
            raw_bytes = path.read_bytes()
    else:
        raw_bytes = path.read_bytes()

    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = RECORDED_META[kind]["sha256"]
    if verify_hash and file_sha != expected_sha:
        raise ValueError(f"{kind} source hash mismatch: got {file_sha}, expected {expected_sha}")

    if kind == "paper":
        data = np.loadtxt(raw_bytes.splitlines(), delimiter=";", skiprows=1)
        y = data[:, 2:3].astype(np.float64)
        ref = data[:, 1:2].astype(np.float64)
        q = data[:, 3:4].astype(np.float64)
        fields = [
            _channel_dict("flow", "record", "cv", 0.0, 200.0, 4.0, 110.0, 4.0 / 0.15),
            _channel_dict("op", "%", "direct", 0.0, 100.0, 2.0),
        ]
        diag, delta, has_logged_ref = 1, 8.0, True
    elif kind == "exchanger":
        payload = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
        data = np.loadtxt(io.BytesIO(payload))
        y = data[:, 2:3].astype(np.float64)
        q = data[:, 1:2].astype(np.float64)
        ref = y.copy()
        fields = [
            _channel_dict("outlet", "record", "cv", 86.0, 108.0, 0.3, 97.0, 2.0),
            _channel_dict("flow", "record", "direct", 0.05, 0.75, 0.04),
        ]
        diag, delta, has_logged_ref = -1, 0.6, False
    else:
        data = np.loadtxt(io.BytesIO(raw_bytes), delimiter=",", skiprows=1)
        y = data[:, 3:5].astype(np.float64)
        q = data[:, 1:3].astype(np.float64)
        ref = y.copy()
        fields = [
            _channel_dict(f"T{i}", "degC", "cv", 14.0, 60.0, 1.8, 34.0, 12.0) for i in (1, 2)
        ] + [_channel_dict(f"H{i}", "%", "direct", 0.0, 100.0, 4.0) for i in (1, 2)]
        diag, delta, has_logged_ref = 1, 2.4, False

    if not np.allclose(np.diff(data[:, 0]), 1.0):
        raise ValueError(f"{kind}: unexpected time grid (expected uniform 1.0s spacing)")

    c, m = y.shape[1], q.shape[1]
    site = dict(
        revision=f"{kind}-offline-hypothesis-1",
        fields=fields,
        dt=1.0,
        edges=[[[1, diag, 1] if i == j else [1, 0, 0] for j in range(m)] for i in range(c)],
    )
    return RecordedSeries(
        name=kind,
        site=site,
        y=y,
        ref=ref,
        q=q,
        diag=diag,
        delta=delta,
        has_logged_ref=has_logged_ref,
        url=str(RECORDED_META[kind]["url"]),
        sha256=file_sha,
        history_target=str(RECORDED_META[kind]["history_target"]),
    )


def discover_local_datasets(data_dir: Union[str, Path]) -> dict[str, Path]:
    """Locate locally cached `paper`, `exchanger`, and `tclab` files without network access."""
    root = Path(data_dir)
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for kind, meta in RECORDED_META.items():
        for fname in meta["default_files"]:
            cand = root / fname
            if cand.is_file():
                found[kind] = cand
                break
    return found


def make_synthetic_recorded_series(
    name: str = "synthetic_flow",
    *,
    n_samples: int = 240,
    n_channels: int = 1,
    diag: int = 1,
    seed: int = 2026,
    stale_cuts: Sequence[int] = (),
    unauthorized_cuts: Sequence[int] = (),
    unacked_cuts: Sequence[int] = (),
    step_indices: Sequence[int] = (100, 140, 180),
) -> RecordedSeries:
    """Create a deterministic offline synthetic recorded trace for CI & safety-gate audits.

    Simulates a first-order lagged plant driven by a coarse historical controller with real
    logged setpoint steps, plus optional stale-sensor, revoked-authority, or missing-ack faults.
    """
    if diag not in (-1, 1):
        raise ValueError(f"diag must be +1 or -1, got {diag}")
    if n_channels < 1 or n_samples < 32:
        raise ValueError("n_channels >= 1 and n_samples >= 32 required")

    rng = np.random.default_rng(int(seed))
    c = m = int(n_channels)
    n = int(n_samples)

    y = np.zeros((n, c), dtype=np.float64)
    ref = np.zeros((n, c), dtype=np.float64)
    q = np.zeros((n, m), dtype=np.float64)

    y_center, y_half, y_lo, y_hi = 50.0, 20.0, 0.0, 100.0
    q_center, q_half, q_lo, q_hi, q_step = 50.0, 50.0, 0.0, 100.0, 4.0

    y[0] = y_center
    ref[0] = y_center
    q[0] = q_center

    step_set = {int(s) for s in step_indices if 1 <= int(s) < n}
    sp_cur = np.full(c, y_center, dtype=np.float64)
    for t in range(1, n):
        if t in step_set:
            sp_cur = np.clip(y_center + rng.uniform(-8.0, 8.0, size=c), y_lo + 10.0, y_hi - 10.0)
        ref[t] = sp_cur
        # Historical open/closed-loop excitation (bounded, smooth)
        err = ref[t - 1] - y[t - 1]
        exc = 1.8 * math.sin(0.11 * t) + rng.normal(0.0, 0.6, size=m)
        du = np.clip(float(diag) * 0.18 * err + exc, -q_step, q_step)
        q[t] = np.clip(q[t - 1] + du, q_lo + 2.0, q_hi - 2.0)
        # First-order process response with signed gain `diag`
        u_eff = q[max(0, t - 2)]
        y_eq = y_center + float(diag) * 0.45 * (u_eff - q_center)
        y[t] = np.clip(0.82 * y[t - 1] + 0.18 * y_eq + rng.normal(0.0, 0.12, size=c), y_lo + 1.0, y_hi - 1.0)

    authority = np.ones((n, m), dtype=np.float64)
    ack = np.ones((n, m), dtype=np.float64)
    pv_good = np.ones((n, c), dtype=bool)
    pv_stale_delay = np.zeros((n, c), dtype=np.float64)

    for idx in stale_cuts:
        # Drop PV arrivals across [idx-1, idx] so clock age at `idx` reaches 2.0s > seconds_stale (1.5s).
        for drop_t in (int(idx) - 1, int(idx)):
            if 1 <= drop_t < n:
                pv_stale_delay[drop_t, :] = 2.0
    for idx in unauthorized_cuts:
        if 0 <= int(idx) < n:
            authority[int(idx), :] = 0.0
    for idx in unacked_cuts:
        if 0 <= int(idx) < n:
            ack[int(idx), :] = 0.0

    fields = [
        _channel_dict(f"PV{i + 1}", "eu", "cv", y_lo, y_hi, 3.0, y_center, y_half) for i in range(c)
    ] + [
        _channel_dict(f"OP{i + 1}", "%", "direct", q_lo, q_hi, q_step, q_center, q_half) for i in range(m)
    ]
    site = dict(
        revision=f"{name}-synthetic-offline-1",
        fields=fields,
        dt=1.0,
        edges=[[[1, diag, 1] if i == j else [1, 0, 0] for j in range(m)] for i in range(c)],
    )
    return RecordedSeries(
        name=name,
        site=site,
        y=y,
        ref=ref,
        q=q,
        diag=diag,
        delta=6.0,
        has_logged_ref=True,
        url="synthetic://offline-test",
        sha256="synthetic",
        history_target="logged",
        authority=authority,
        ack=ack,
        pv_good=pv_good,
        pv_stale_delay=pv_stale_delay,
    )


def build_recorded_tape(series: RecordedSeries) -> tuple[torch.Tensor, list[list[str]]]:
    """Materialize strictly causal `asof()` tape and per-tick safety gates for `series`."""
    fields, c, _, _, _ = manifest(series.site)
    n = len(series.y)
    events: list[Event] = []
    for t in range(1, n):
        for j, p in enumerate(fields[:c]):
            delay = float(series.pv_stale_delay[t, j]) if series.pv_stale_delay is not None else 0.0
            good = bool(series.pv_good[t, j]) if series.pv_good is not None else True
            # When delay > 0, no fresh PV reading arrived at tick t so `asof()` advances real clock age.
            if delay <= 0.0:
                events.append(Event(p.name, "pv", float(t), float(t), float(series.y[t, j]), good=good))
            events.append(Event(p.name, "ref", float(t), float(t), float(series.ref[t, j]), good=True))
        for j, p in enumerate(fields[c:]):
            # Only the previous recorded OP is causally accessible at tick t (no readback assumed).
            u0 = float(series.q[t - 1, j])
            frac = 0.0 if t == 1 else (u0 - float(series.q[t - 2, j])) / p.step
            auth_v = float(series.authority[t, j]) if series.authority is not None else 1.0
            ack_v = float(series.ack[t, j]) if series.ack is not None else 1.0
            events.extend(
                [
                    Event(p.name, "accepted", float(t - 1), float(t), u0),
                    Event(p.name, "requested_fraction", float(t - 1), float(t), float(np.clip(frac, -1.0, 1.0))),
                    Event(p.name, "authority", float(t), float(t), auth_v),
                    Event(p.name, "ack", float(t), float(t), ack_v),
                ]
            )
    return asof(series.site, events, 1.0, n - 1)


def _sign_code(val: float, tol: float = 1e-6) -> int:
    if val > tol:
        return 1
    if val < -tol:
        return -1
    return 0


def _safe_round(val: float, ndigits: int = 6) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), ndigits)


@torch.no_grad()
def audit_recorded_series(
    nets: Union[DirectPolicy, Sequence[DirectPolicy]],
    series: RecordedSeries,
    *,
    labels: Optional[Sequence[str]] = None,
    cut_stride: int = 10,
    strict_shadow: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run read-only perturbed-target & logged-step handover probes across one or more actors."""
    actor_list = [nets] if isinstance(nets, DirectPolicy) else list(nets)
    if not actor_list:
        raise ValueError("audit_recorded_series requires at least one DirectPolicy actor")
    actor_labels = (
        list(labels) if labels is not None else [f"actor_{i}" for i in range(len(actor_list))]
    )
    if len(actor_labels) != len(actor_list):
        raise ValueError("labels length must match nets length")

    z, gate = build_recorded_tape(series)
    c = series.y.shape[1]
    m_dim = series.q.shape[1]
    pre_ticks = max((1 + int(net.cfg.archive)) * int(net.cfg.window) for net in actor_list)
    start = pre_ticks + 1
    n_samples = len(series.y)
    stride = max(1, int(cut_stride))
    cuts = np.arange(start, n_samples, stride, dtype=int)
    if len(cuts) == 0:
        raise ValueError(
            f"Series {series.name!r} has only {n_samples} samples, need at least {start + 1} "
            f"for window={max(n.cfg.window for n in actor_list)} and archive={max(n.cfg.archive for n in actor_list)}"
        )

    changes = (
        np.flatnonzero(np.any(np.diff(series.ref, axis=0) != 0.0, axis=1)) + 1
        if series.has_logged_ref
        else np.array([], dtype=int)
    )
    changes = changes[changes >= start]

    indices = cuts[:, None] - 1 + np.arange(-pre_ticks, 1)
    x_cuts = z[indices].clone()
    cut_gates = [gate[i - 1] for i in cuts]

    report: dict[str, Any] = dict(
        name=series.name,
        site=series.site,
        n=int(n_samples),
        cuts=int(len(cuts)),
        cut_stride=stride,
        step=float(series.delta),
        sha256=series.sha256,
        url=series.url,
        assumed_permissions=bool(series.authority is None and series.ack is None),
        readback=False,
        history_target=series.history_target,
        diag_direction=int(series.diag),
        actors=actor_labels,
        prior={},
    )
    csv_rows: list[dict[str, Any]] = []
    total_shadow = 0
    total_no_action = 0
    reason_counts: Counter[str] = Counter()

    def _query_batch(
        tape_batch: torch.Tensor,
        gates_batch: Sequence[Sequence[str]],
        prior_override: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, int, int, Counter[str]]:
        """Query every actor with `first_actions`; returns `(fractions, is_shadow, n_sh, n_na, reasons)`."""
        n_a = len(actor_list)
        n_q = tape_batch.shape[0]
        fracs = np.zeros((n_a, n_q, m_dim), dtype=np.float64)
        is_sh = np.zeros((n_a, n_q), dtype=bool)
        n_sh = 0
        n_na = 0
        local_reasons: Counter[str] = Counter()
        for a_idx, net in enumerate(actor_list):
            need = (1 + int(net.cfg.archive)) * int(net.cfg.window) + 1
            sub_tape = tape_batch[:, -need:]
            res = first_actions(net, series.site, sub_tape, gates_batch, prior_override=prior_override)
            for q_idx, item in enumerate(res):
                if item["status"] == "SHADOW":
                    is_sh[a_idx, q_idx] = True
                    fracs[a_idx, q_idx] = item["fraction"]
                    n_sh += 1
                else:
                    n_na += 1
                    for r in item.get("reason", ["unknown"]):
                        local_reasons[str(r)] += 1
                    if strict_shadow:
                        raise ValueError(
                            f"Unexpected NO_ACTION on {series.name!r} actor={actor_labels[a_idx]} "
                            f"cut_idx={q_idx}: {item.get('reason')}"
                        )
        return fracs, is_sh, n_sh, n_na, local_reasons

    base_prior = manifest(series.site)[-1].clone()
    s = int(series.diag)

    for view in ("sign", "unknown"):
        p_ov = base_prior.clone()
        if view == "unknown":
            p_ov[..., 1:] = 0.0

        axis_summaries: list[dict[str, Any]] = []
        for axis in range(c):
            a_tape = x_cuts.clone()
            # Clamp all other references to current PV to isolate the direct response on `axis`.
            a_tape[:, -1, :c, 3] = a_tape[:, -1, :c, 0]
            diff = float(series.delta) / float(series.site["fields"][axis]["half"])

            a_tape[:, -1, axis, 3] += diff
            up_f, up_ok, up_sh, up_na, up_rs = _query_batch(a_tape, cut_gates, p_ov)

            a_tape[:, -1, axis, 3] -= 2.0 * diff
            dn_f, dn_ok, dn_sh, dn_na, dn_rs = _query_batch(a_tape, cut_gates, p_ov)

            total_shadow += up_sh + dn_sh
            total_no_action += up_na + dn_na
            reason_counts.update(up_rs)
            reason_counts.update(dn_rs)

            pair_ok = up_ok & dn_ok  # (n_actors, n_cuts)
            up_ax = up_f[:, :, axis]
            dn_ax = dn_f[:, :, axis]
            v = s * (up_ax - dn_ax)

            n_pairs_total = int(pair_ok.size)
            n_pairs_shadow = int(pair_ok.sum())
            ax_reasons = up_rs + dn_rs

            if n_pairs_shadow > 0:
                v_ok = v[pair_ok]
                u_ok = up_ax[pair_ok]
                d_ok = dn_ax[pair_ok]
                both_vals = np.concatenate([u_ok, d_ok])
                ordered = _safe_round(float((v_ok > 1e-6).mean()))
                equal = _safe_round(float((np.abs(v_ok) <= 1e-6).mean()))
                reversed_rate = _safe_round(float((v_ok < -1e-6).mean()))
                both_signed = _safe_round(float(((s * u_ok > 0.0) & (s * d_ok < 0.0)).mean()))
                median_delta = _safe_round(float(np.median(v_ok)))
                zero_ratio = _safe_round(float((both_vals == 0.0).mean()))
                near_full = _safe_round(float((np.abs(both_vals) >= 0.95).mean()))
            else:
                ordered = None
                equal = None
                reversed_rate = None
                both_signed = None
                median_delta = None
                zero_ratio = None
                near_full = None

            # Cross-seed spread & ordering agreement across cuts where all actors returned SHADOW
            all_sh_cuts = pair_ok.all(axis=0)
            if len(actor_list) >= 2 and bool(all_sh_cuts.any()):
                up_spreads = np.ptp(up_ax[:, all_sh_cuts], axis=0)
                dn_spreads = np.ptp(dn_ax[:, all_sh_cuts], axis=0)
                cross_up_spread = _safe_round(float(up_spreads.mean()))
                cross_dn_spread = _safe_round(float(dn_spreads.mean()))
                v_codes = np.sign(np.where(np.abs(v[:, all_sh_cuts]) > 1e-6, v[:, all_sh_cuts], 0.0))
                order_agree = _safe_round(float((v_codes == v_codes[0:1]).all(axis=0).mean()))
            elif bool(all_sh_cuts.any()):
                cross_up_spread = 0.0
                cross_dn_spread = 0.0
                order_agree = 1.0
            else:
                cross_up_spread = None
                cross_dn_spread = None
                order_agree = None

            per_actor_list: list[dict[str, Any]] = []
            for a_idx, lbl in enumerate(actor_labels):
                ok_a = pair_ok[a_idx]
                if bool(ok_a.any()):
                    va = v[a_idx, ok_a]
                    ua = up_ax[a_idx, ok_a]
                    da = dn_ax[a_idx, ok_a]
                    per_actor_list.append(
                        dict(
                            actor=lbl,
                            shadow_pairs=int(ok_a.sum()),
                            no_action_queries=int((~up_ok[a_idx]).sum() + (~dn_ok[a_idx]).sum()),
                            ordered=_safe_round(float((va > 1e-6).mean())),
                            both_requested_signs=_safe_round(float(((s * ua > 0.0) & (s * da < 0.0)).mean())),
                            zero_ratio=_safe_round(float((np.concatenate([ua, da]) == 0.0).mean())),
                        )
                    )
                else:
                    per_actor_list.append(
                        dict(
                            actor=lbl,
                            shadow_pairs=0,
                            no_action_queries=int((~up_ok[a_idx]).sum() + (~dn_ok[a_idx]).sum()),
                            ordered=None,
                            both_requested_signs=None,
                            zero_ratio=None,
                        )
                    )
                for q_idx, cut_row in enumerate(cuts):
                    csv_rows.append(
                        dict(
                            series=series.name,
                            prior=view,
                            axis=axis,
                            actor=lbl,
                            row0=int(cut_row),
                            status_plus="SHADOW" if up_ok[a_idx, q_idx] else "NO_ACTION",
                            status_minus="SHADOW" if dn_ok[a_idx, q_idx] else "NO_ACTION",
                            plus=_safe_round(float(up_ax[a_idx, q_idx])) if up_ok[a_idx, q_idx] else "",
                            minus=_safe_round(float(dn_ax[a_idx, q_idx])) if dn_ok[a_idx, q_idx] else "",
                        )
                    )

            axis_summaries.append(
                dict(
                    axis=axis,
                    channel=str(series.site["fields"][axis]["name"]),
                    n_cuts=int(len(cuts)),
                    n_pairs_total=n_pairs_total,
                    n_pairs_shadow=n_pairs_shadow,
                    shadow_count=int(up_sh + dn_sh),
                    no_action_count=int(up_na + dn_na),
                    no_action_reasons=dict(sorted(ax_reasons.items())),
                    ordered=ordered,
                    equal=equal,
                    reversed=reversed_rate,
                    both_requested_signs=both_signed,
                    opposite_signed_fraction=both_signed,
                    median_signed_change=median_delta,
                    zero_ratio=zero_ratio,
                    near_full=near_full,
                    cross_seed_up_spread_mean=cross_up_spread,
                    cross_seed_down_spread_mean=cross_dn_spread,
                    cross_seed_order_agreement=order_agree,
                    per_actor=per_actor_list,
                )
            )
        report["prior"][view] = axis_summaries

        if len(changes) > 0:
            actual_idx = changes[:, None] - 1 + np.arange(-pre_ticks, 1)
            actual_tape = z[actual_idx].clone()
            actual_gates = [gate[i - 1] for i in changes]
            step_f, step_ok, st_sh, st_na, st_rs = _query_batch(actual_tape, actual_gates, p_ov)
            total_shadow += st_sh
            total_no_action += st_na
            reason_counts.update(st_rs)

            # Axis 0 primary MV action dispersion at real setpoint steps (matches Mercy §7/§9 check)
            act0 = step_f[:, :, 0]  # (n_actors, n_steps)
            per_step_spread: list[Optional[float]] = []
            per_step_sign_agree: list[bool] = []
            per_step_nonzero_sign_agree: list[bool] = []
            mean_list: list[Optional[float]] = []
            for k in range(len(changes)):
                ok_k = step_ok[:, k]
                if not bool(ok_k.any()):
                    per_step_spread.append(None)
                    mean_list.append(None)
                    continue
                vals = act0[ok_k, k]
                mean_list.append(_safe_round(float(vals.mean())))
                per_step_spread.append(_safe_round(float(vals.max() - vals.min())) if vals.size >= 2 else 0.0)
                codes = [_sign_code(float(v)) for v in vals]
                per_step_sign_agree.append(len(set(codes)) == 1)
                nz_codes = [cd for cd in codes if cd != 0]
                per_step_nonzero_sign_agree.append(len(set(nz_codes)) <= 1)

            finite_spreads = [sp for sp in per_step_spread if sp is not None]
            first_step_vals = [
                (_safe_round(float(act0[a_i, 0])) if step_ok[a_i, 0] else None)
                for a_i in range(len(actor_list))
            ]
            ref_deltas = [
                _safe_round(float(series.ref[int(ch), 0] - series.ref[int(ch) - 1, 0]))
                for ch in changes
            ]
            report.setdefault("logged_step_actions", {})[view] = dict(
                row0=[int(ch) for ch in changes],
                ref_delta=ref_deltas,
                shadow_count=int(st_sh),
                no_action_count=int(st_na),
                no_action_reasons=dict(sorted(st_rs.items())),
                mean=mean_list,
                fraction=[
                    [
                        (_safe_round(float(act0[a_i, k])) if step_ok[a_i, k] else None)
                        for k in range(len(changes))
                    ]
                    for a_i in range(len(actor_list))
                ],
                first_step_actions=first_step_vals,
                per_step_spread=per_step_spread,
                mean_spread=_safe_round(float(np.mean(finite_spreads))) if finite_spreads else None,
                max_spread=_safe_round(float(np.max(finite_spreads))) if finite_spreads else None,
                sign_agreement_rate=(
                    _safe_round(float(np.mean(per_step_sign_agree))) if per_step_sign_agree else None
                ),
                nonzero_sign_agreement_rate=(
                    _safe_round(float(np.mean(per_step_nonzero_sign_agree)))
                    if per_step_nonzero_sign_agree
                    else None
                ),
            )

    total_queries = total_shadow + total_no_action
    report["safety_gates"] = dict(
        shadow_count=int(total_shadow),
        no_action_count=int(total_no_action),
        total_queries=int(total_queries),
        shadow_rate=_safe_round(float(total_shadow / total_queries)) if total_queries > 0 else 0.0,
        no_action_reasons=dict(sorted(reason_counts.items())),
    )
    return report, csv_rows


def _load_actors(
    actors: Sequence[Union[str, Path, DirectPolicy]],
    device: str = "cpu",
) -> tuple[list[DirectPolicy], list[dict[str, Any]], list[str]]:
    nets: list[DirectPolicy] = []
    meta: list[dict[str, Any]] = []
    labels: list[str] = []
    for idx, item in enumerate(actors):
        if isinstance(item, DirectPolicy):
            net = item.to(device).eval()
            lbl = f"actor_{idx}"
            p_str = "<in-memory>"
        else:
            p = Path(item)
            net = load_m4_actor(p, device=device)
            lbl = p.parent.name if p.name in ("actor.pt", "best.pt", "last.pt") and p.parent.name else p.stem
            if lbl in labels:
                lbl = f"{lbl}_{idx}"
            p_str = str(p)
        nets.append(net)
        labels.append(lbl)
        meta.append(
            dict(
                label=lbl,
                path=p_str,
                model_name=model_name(net.cfg),
                params=model_size(net.cfg),
                config=net.cfg.to_dict(),
            )
        )
    return nets, meta, labels


def run_recorded_audit(
    actors: Sequence[Union[str, Path, DirectPolicy]],
    *,
    files: Optional[Mapping[str, Union[str, Path]]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    series_list: Optional[Sequence[RecordedSeries]] = None,
    synthetic: bool = False,
    cut_stride: int = 10,
    verify_hash: bool = True,
    strict_shadow: bool = False,
    device: str = "cpu",
    out: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Run the complete offline recorded-data diagnostic audit over cached or synthetic traces."""
    nets, actor_meta, actor_labels = _load_actors(actors, device=device)

    resolved_series: list[RecordedSeries] = list(series_list or [])
    missing: dict[str, str] = {}

    file_map: dict[str, Path] = {}
    if data_dir is not None:
        file_map.update(discover_local_datasets(data_dir))
    if files is not None:
        for k, v in files.items():
            if v:
                file_map[str(k)] = Path(v)

    for kind in ("paper", "exchanger", "tclab"):
        if kind in file_map:
            resolved_series.append(parse_recorded_dataset(kind, file_map[kind], verify_hash=verify_hash))
        elif data_dir is not None and not resolved_series and not synthetic:
            missing[kind] = f"not found in {data_dir}"

    if synthetic or (not resolved_series and files is None and data_dir is None):
        min_len = max((1 + int(n.cfg.archive)) * int(n.cfg.window) for n in nets) + 64
        resolved_series.extend(
            [
                make_synthetic_recorded_series(
                    "synthetic_paper_pos",
                    n_samples=min_len,
                    n_channels=1,
                    diag=1,
                    seed=101,
                    step_indices=(min_len - 45, min_len - 25, min_len - 10),
                ),
                make_synthetic_recorded_series(
                    "synthetic_exchanger_neg",
                    n_samples=min_len,
                    n_channels=1,
                    diag=-1,
                    seed=102,
                    step_indices=(min_len - 40, min_len - 15),
                ),
                make_synthetic_recorded_series(
                    "synthetic_tclab_2ch",
                    n_samples=min_len,
                    n_channels=2,
                    diag=1,
                    seed=103,
                    step_indices=(min_len - 35,),
                ),
            ]
        )

    datasets_report: dict[str, Any] = {}
    all_csv_rows: list[dict[str, Any]] = []
    total_shadow = 0
    total_no_action = 0
    total_reasons: Counter[str] = Counter()
    ordered_sign_vals: list[float] = []
    ordered_unk_vals: list[float] = []
    both_sign_vals: list[float] = []
    step_spreads: list[float] = []
    step_agrees: list[float] = []

    for ser in resolved_series:
        rep, rows = audit_recorded_series(
            nets,
            ser,
            labels=actor_labels,
            cut_stride=cut_stride,
            strict_shadow=strict_shadow,
        )
        datasets_report[ser.name] = rep
        all_csv_rows.extend(rows)
        sg = rep["safety_gates"]
        total_shadow += int(sg["shadow_count"])
        total_no_action += int(sg["no_action_count"])
        total_reasons.update(sg["no_action_reasons"])
        for ax in rep["prior"]["sign"]:
            if ax["ordered"] is not None:
                ordered_sign_vals.append(float(ax["ordered"]))
            if ax["both_requested_signs"] is not None:
                both_sign_vals.append(float(ax["both_requested_signs"]))
        for ax in rep["prior"]["unknown"]:
            if ax["ordered"] is not None:
                ordered_unk_vals.append(float(ax["ordered"]))
        lsa = rep.get("logged_step_actions", {}).get("sign")
        if lsa is not None:
            if lsa.get("max_spread") is not None:
                step_spreads.append(float(lsa["max_spread"]))
            if lsa.get("sign_agreement_rate") is not None:
                step_agrees.append(float(lsa["sign_agreement_rate"]))

    for kind, msg in missing.items():
        if kind not in datasets_report:
            datasets_report[kind] = dict(status="missing_local_file", detail=msg)

    payload: dict[str, Any] = dict(
        audit_type="offline_recorded_data_diagnostic",
        closed_loop_valid=False,
        methodological_note=METHODOLOGICAL_NOTE,
        n_actors=len(nets),
        actors=actor_meta,
        datasets=datasets_report,
        summary=dict(
            n_datasets_evaluated=len(resolved_series),
            total_shadow=int(total_shadow),
            total_no_action=int(total_no_action),
            no_action_reasons=dict(sorted(total_reasons.items())),
            mean_ordered_sign=_safe_round(float(np.mean(ordered_sign_vals))) if ordered_sign_vals else None,
            mean_ordered_unknown=_safe_round(float(np.mean(ordered_unk_vals))) if ordered_unk_vals else None,
            mean_both_requested_signs_sign=(
                _safe_round(float(np.mean(both_sign_vals))) if both_sign_vals else None
            ),
            max_logged_step_spread=_safe_round(float(np.max(step_spreads))) if step_spreads else None,
            min_logged_step_sign_agreement=_safe_round(float(np.min(step_agrees))) if step_agrees else None,
        ),
    )

    if out is not None and str(out):
        out_p = Path(out)
        if out_p.suffix.lower() == ".json":
            json_path = out_p
            csv_path = out_p.with_name(out_p.stem + "_fractions.csv")
        else:
            out_p.mkdir(parents=True, exist_ok=True)
            json_path = out_p / "recorded_audit.json"
            csv_path = out_p / "recorded_fractions.csv"
        write_text_atomic(json_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
        if all_csv_rows:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(all_csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_csv_rows)
            write_text_atomic(csv_path, buf.getvalue())

    return payload


def _parse_actor_paths(actor: str, actors: Optional[Sequence[str]]) -> list[str]:
    paths: list[str] = []
    if actor:
        paths.append(actor)
    if actors:
        for item in actors:
            for part in str(item).split(","):
                part = part.strip()
                if part and part not in paths:
                    paths.append(part)
    if not paths:
        raise ValueError("Provide at least one checkpoint via --actor or --actors")
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m aio.m4.recorded_audit",
        description="Offline read-only recorded-data diagnostic audit (SACAC, DAISY, TCLab).",
    )
    ap.add_argument("--actor", default="", help="Single M.4 checkpoint path.")
    ap.add_argument("--actors", nargs="+", default=None, help="One or more M.4 checkpoints (cross-seed check).")
    ap.add_argument("--data-dir", default="", help="Local directory containing cached SACAC/DAISY/TCLab files.")
    ap.add_argument("--paper", default="", help="Explicit path to SACAC paper-mill zip or csv.")
    ap.add_argument("--exchanger", default="", help="Explicit path to DAISY exchanger.dat.gz.")
    ap.add_argument("--tclab", default="", help="Explicit path to TCLab tclab_dyn_data2.txt.")
    ap.add_argument("--synthetic", action="store_true", help="Run deterministic synthetic recorded traces (offline CI).")
    ap.add_argument("--cut-stride", type=int, default=10)
    ap.add_argument("--no-verify-hash", action="store_true")
    ap.add_argument("--strict-shadow", action="store_true")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="", help="Output directory or JSON file path.")
    a = ap.parse_args(argv)

    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    actor_paths = _parse_actor_paths(a.actor, a.actors)
    explicit_files = {k: getattr(a, k) for k in ("paper", "exchanger", "tclab") if getattr(a, k)}
    res = run_recorded_audit(
        actor_paths,
        files=explicit_files or None,
        data_dir=a.data_dir or None,
        synthetic=bool(a.synthetic),
        cut_stride=int(a.cut_stride),
        verify_hash=not bool(a.no_verify_hash),
        strict_shadow=bool(a.strict_shadow),
        device=dev,
        out=a.out or None,
    )
    print(json.dumps(res["summary"], indent=2, allow_nan=False), flush=True)
    return 0


__all__ = [
    "METHODOLOGICAL_NOTE",
    "RECORDED_META",
    "RecordedSeries",
    "parse_recorded_dataset",
    "discover_local_datasets",
    "make_synthetic_recorded_series",
    "build_recorded_tape",
    "audit_recorded_series",
    "run_recorded_audit",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
