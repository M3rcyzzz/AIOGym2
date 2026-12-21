"""Read and preflight the exact H5 inputs used for checkpoint evaluation and selection.

Explicitly separates three independent properties for every frozen track (Issue #161):
  1. `identity_ok`: frozen pack + refs parse cleanly and pass `audit_ref_identity` (exact SHA-256).
  2. `runnable`: verified batches can be executed as-is for raw closed-loop candidate metrics
     (preserving every unit, including units where the Hold baseline tripped).
  3. `normalizable`: Hold/Oracle reference vectors are valid, safe (`hold_failed`/`hold_tripped` all
     False), and have a positive gap so 0-100 recovery normalization and `best.pt` selection are valid.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence
from zipfile import BadZipFile

import numpy as np

from hflash.bench.audit import audit_ref_identity
from hflash.bench.pack import sha256_bytes, sha256_file, thaw_pack
from hflash.bench.scale import BENCH_VERSION, FrozenScale
from hflash.bench.suites import build_suite_batches


@dataclass
class EvalTrackLoad:
    """Three-layer status and loaded artifacts for one frozen benchmark track."""

    name: str
    suite: str
    ref_file: str
    identity_ok: bool = False
    runnable: bool = False
    normalizable: bool = False
    reason: str = ""
    key: Optional[tuple[str, Optional[str]]] = None
    batches: Optional[list[Any]] = None
    refs: Optional[dict[str, Any]] = None
    scale: Optional[FrozenScale] = None
    batch_sha256: Optional[str] = None
    hold_failed_indices: list[int] = field(default_factory=list)
    hold_tripped_indices: list[int] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "suite": self.suite,
            "ref_file": self.ref_file,
            "identity_ok": bool(self.identity_ok),
            "runnable": bool(self.runnable),
            "normalizable": bool(self.normalizable),
            "reason": self.reason,
            "batch_sha256": self.batch_sha256,
            "hold_failed_indices": list(self.hold_failed_indices),
            "hold_tripped_indices": list(self.hold_tripped_indices),
        }


def _track_inputs(refs_dir: Path, name: str, n_units: int, ref_file: str):
    suite = "synth-12x5" if name == "unpaired-12x5" else name
    pack = refs_dir.parent / "packs" / f"{suite}_n{n_units}_w1.npz"
    raw = (refs_dir / ref_file).read_bytes()
    key = (sha256_bytes(raw), sha256_file(pack) if pack.exists() else None)
    return suite, pack, raw, key


def eval_id(protocol: str, steps: int, *inputs: Any) -> str:
    """Bump the protocol when scoring changes independently of the inputs."""
    return sha256_bytes(json.dumps([protocol, BENCH_VERSION, steps, *inputs], sort_keys=True).encode())


def bench_eval_id(
    refs_dir: Path, suites: tuple[tuple[str, int, str], ...], *,
    cached_batches: dict[str, Any] | None = None, steps: int = 720,
) -> str | None:
    """Use the files currently present on resume, and the actual scored inputs after a full run."""
    try:
        keys = [
            cached_batches[name][0] if cached_batches is not None and name in cached_batches else _track_inputs(refs_dir, name, n, file)[3]
            for name, n, file in suites
        ]
    except OSError:
        return None
    return eval_id("bench-main-v1", steps, suites, keys)


def resume_best(meta: dict[str, Any], field: str, current_id: str | None) -> float:
    """Legacy or partial means without a verified best are not checkpoint selection thresholds."""
    score = meta.get(field)
    if (current_id and meta.get(f"{field}_id") == current_id
            and isinstance(score, (int, float)) and math.isfinite(score)):
        return float(score)
    if score is not None:
        print(f"[eval] Ignoring {field}: missing or incompatible evaluation metadata.", flush=True)
    return -1e9


def load_eval_track_detailed(
    refs_dir: Path,
    name: str,
    n_units: int,
    ref_file: str,
    steps: int,
    cached_batches: dict[str, Any] | None,
) -> EvalTrackLoad:
    """Verify track identity, raw runnability, and normalization eligibility as separate layers."""
    suite = "synth-12x5" if name == "unpaired-12x5" else name
    out = EvalTrackLoad(name=name, suite=suite, ref_file=ref_file)
    try:
        suite, pack, raw, key = _track_inputs(refs_dir, name, n_units, ref_file)
        out.suite = suite
        out.key = key
        refs = json.loads(raw)
        if not isinstance(refs, dict):
            raise ValueError("expected a reference object")
        out.refs = refs
        if isinstance(refs.get("batch_sha256"), str):
            out.batch_sha256 = refs["batch_sha256"]

        cached = cached_batches.get(name) if cached_batches is not None else None
        if cached is None and cached_batches is not None:
            cached = cached_batches.get(suite)
        if isinstance(cached, list) and key[1] is None:
            # Callers may seed the cache with in-memory batches. Validate them as usual.
            batches = cached
        elif isinstance(cached, tuple) and cached[0] == key:
            batches = cached[1]
        elif key[1] is not None:
            batches, header = thaw_pack(pack, device="cpu", expected_sha256=key[1])
            if header.get("suite") not in (None, suite):
                raise ValueError(f"wrong suite in {pack.name}")
        else:
            # A local reconstruction is usable only if its digest matches the frozen refs.
            batches = build_suite_batches(suite, n_units=n_units, n_windows=1, device="cpu")
        if len(batches) != 1 or batches[0].n != n_units:
            raise ValueError(f"expected one window with {n_units} units")
        identity = audit_ref_identity(refs, batches, suite, steps=steps, unpaired=name == "unpaired-12x5")
        if not identity.passed:
            raise ValueError(identity.detail)
    except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError, OverflowError) as exc:
        out.reason = str(exc)
        return out

    # Layer 1 & 2 passed: exact pack identity verified and runnable for raw closed-loop metrics.
    out.identity_ok = True
    out.runnable = True
    out.batches = batches
    if cached_batches is not None:
        cached_batches[name] = (key, batches)

    # Layer 3: check whether Hold/Oracle anchors support 0-100 recovery normalization and selection.
    try:
        for field_name in ("hold_losses", "oracle_losses"):
            vals = refs[field_name]
            if not isinstance(vals, list) or len(vals) != n_units:
                raise ValueError(f"invalid {field_name}")
            if not all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in vals):
                raise ValueError(f"invalid {field_name}")
        hf = refs["hold_failed"]
        ht = refs["hold_tripped"]
        if not isinstance(hf, list) or len(hf) != n_units or not isinstance(ht, list) or len(ht) != n_units:
            raise ValueError("invalid hold_failed/hold_tripped")
        if not all(type(x) is bool for x in hf) or not all(type(x) is bool for x in ht):
            raise ValueError("invalid or unsafe Hold baseline")
        out.hold_failed_indices = [i for i, x in enumerate(hf) if x is True]
        out.hold_tripped_indices = [i for i, x in enumerate(ht) if x is True]
        if out.hold_failed_indices or out.hold_tripped_indices:
            parts = []
            if out.hold_failed_indices:
                parts.append(f"hold_failed={out.hold_failed_indices}")
            if out.hold_tripped_indices:
                parts.append(f"hold_tripped={out.hold_tripped_indices}")
            raise ValueError(f"invalid or unsafe Hold baseline ({', '.join(parts)})")
        scale = FrozenScale.from_refs_dict(refs)
        if not (scale.hold_losses > scale.oracle_losses).any():
            raise ValueError("no unit has a positive reference gap for checkpoint selection")
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        out.reason = str(exc)
        return out

    out.normalizable = True
    out.scale = scale
    return out


def load_eval_track(
    refs_dir: Path, name: str, n_units: int, ref_file: str, steps: int,
    cached_batches: dict[str, Any] | None,
):
    """Return `(batches, scale)` only when identity AND normalization checks pass; else log and return None."""
    tr = load_eval_track_detailed(refs_dir, name, n_units, ref_file, steps, cached_batches)
    if tr.normalizable and tr.batches is not None and tr.scale is not None:
        return tr.batches, tr.scale
    print(f"[eval] Skipping {name} ({ref_file}): {tr.reason}. Check the frozen pack and refs.", flush=True)
    return None


def preflight_bench_suites(
    refs_dir: Path,
    suites: Sequence[tuple[str, int, str]],
    *,
    steps: int = 720,
    cached_batches: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Read-only startup preflight reporting identity, raw runnability, and normalization eligibility per suite."""
    tracks: dict[str, dict[str, Any]] = {}
    blocking: list[str] = []
    raw_only: list[str] = []
    unreadable: list[str] = []
    n_id = 0
    n_run = 0
    n_norm = 0

    for name, n_units, ref_file in suites:
        tr = load_eval_track_detailed(refs_dir, name, n_units, ref_file, steps, cached_batches)
        tracks[name] = tr.summary_dict()
        if tr.identity_ok:
            n_id += 1
        if tr.runnable:
            n_run += 1
        if tr.normalizable:
            n_norm += 1
        else:
            blocking.append(name)
            if tr.runnable:
                raw_only.append(name)
            else:
                unreadable.append(name)
        if verbose:
            state = "OK(norm)" if tr.normalizable else ("RAW_ONLY(no-norm)" if tr.runnable else "UNREADABLE")
            tail = f" | {tr.reason}" if tr.reason else ""
            print(f"  [preflight] {name:16s} {state:17s} id={tr.identity_ok} run={tr.runnable} norm={tr.normalizable}{tail}", flush=True)

    report = {
        "steps": int(steps),
        "selection_ready": len(blocking) == 0 and len(suites) > 0,
        "n_total": len(suites),
        "n_identity_ok": n_id,
        "n_runnable": n_run,
        "n_normalizable": n_norm,
        "blocking_tracks": blocking,
        "raw_only_tracks": raw_only,
        "unreadable_tracks": unreadable,
        "tracks": tracks,
    }
    if verbose:
        print(
            f"[preflight] Frozen bench summary ({steps} steps): identity={n_id}/{len(suites)}, "
            f"runnable={n_run}/{len(suites)}, normalizable={n_norm}/{len(suites)}, "
            f"selection_ready={report['selection_ready']}",
            flush=True,
        )
    return report


def require_selectable_bench_preflight(
    preflight: dict[str, Any],
    *,
    select_by: str,
    run_name: str,
    allow_unselectable: bool = False,
    dev_hint: str = "--select-by dev --dev-val-every 60",
) -> None:
    """Fail fast before long training if bench is responsible for `best.pt` selection yet cannot complete."""
    if select_by != "bench" or preflight.get("selection_ready", False) or allow_unselectable:
        return
    reasons = [
        f"  - {name}: identity_ok={info['identity_ok']} runnable={info['runnable']} "
        f"normalizable={info['normalizable']} ({info['reason']})"
        for name, info in preflight.get("tracks", {}).items()
        if not info.get("normalizable", False)
    ]
    msg = (
        f"[{run_name}] Aborting before training: bench checkpoint selection (--select-by bench) "
        f"cannot save a complete best.pt with the configured frozen packs/refs "
        f"(normalizable {preflight['n_normalizable']}/{preflight['n_total']}).\n"
        + "\n".join(reasons)
        + f"\nProvide verified normalizable bench inputs, switch to {dev_hint}, "
        "or pass --eval-every 0 / --allow-unselectable-bench for monitoring-only runs."
    )
    raise SystemExit(msg)


def summarize_raw_track_result(res: Any, track: EvalTrackLoad) -> dict[str, Any]:
    """Summarize an identity-verified track whose Hold baseline failed without fabricating a 0-100 score.

    Preserves every unit in the track and reports raw loss, safety, in-spec rate, valve travel,
    tripped/failed units, and first-event steps alongside the reference Hold/Oracle raw losses.
    """
    ul = res.unit_losses.detach().cpu().numpy()
    failed = res.failed.any(dim=0).detach().cpu().numpy()
    tripped = res.tripped.any(dim=0).detach().cpu().numpy()
    first_ev_t = getattr(res, "first_event_step", None)
    if first_ev_t is not None:
        first_steps = [None if int(s) < 0 else int(s) for s in first_ev_t.detach().cpu().tolist()]
    else:
        first_steps = [None] * len(ul)
    refs = track.refs or {}
    return {
        "status": "raw_only",
        "score": None,
        "med": None,
        "norm_reason": track.reason,
        "loss": round(float(np.mean(ul)), 2),
        "safe": round(float(res.safe_pct), 1),
        "in_spec_pct": round(float(res.in_spec_pct), 1),
        "action_tv": round(float(res.mean_tv), 4),
        "n_units": int(len(ul)),
        "unit_losses": [round(float(x), 4) for x in ul.tolist()],
        "tripped_units": [i for i, t in enumerate(tripped.tolist()) if t],
        "failed_units": [i for i, f in enumerate(failed.tolist()) if f],
        "first_event_steps": first_steps,
        "hold_losses": refs.get("hold_losses"),
        "hold_tripped_units": list(track.hold_tripped_indices),
        "hold_failed_units": list(track.hold_failed_indices),
        "oracle_losses": refs.get("oracle_losses"),
        "batch_sha256": track.batch_sha256,
    }


CANONICAL_8_TRACK_NAMES: tuple[str, ...] = (
    "synth-12x5",
    "synth-24x10",
    "synth-48x20",
    "shift-12x5",
    "fault-12x5",
    "mech-heldout",
    "mech-industrial",
    "unpaired-12x5",
)


def summarize_bench_eval(
    ev: dict[str, dict[str, Any]],
    eval_suites: Sequence[tuple[str, int, str]],
    *,
    is_partial_suite_subset: bool = False,
    required_suites: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute honest bench completeness & scores: never disguise a partial subset or duplicate suite as full completion (#554)."""
    raw_expected = [s[0] for s in eval_suites]
    seen_exp: set[str] = set()
    duplicate_tracks: list[str] = []
    expected_names: list[str] = []
    for nm in raw_expected:
        if nm in seen_exp:
            duplicate_tracks.append(nm)
        else:
            seen_exp.add(nm)
            expected_names.append(nm)

    req_names = list(required_suites) if required_suites is not None else expected_names
    scored_tracks = [
        nm for nm in expected_names
        if nm in ev and isinstance(ev[nm].get("score"), (int, float)) and math.isfinite(ev[nm]["score"])
    ]
    raw_only_tracks = [nm for nm in expected_names if nm in ev and ev[nm].get("status") == "raw_only"]
    missing_tracks = [nm for nm in req_names if nm not in scored_tracks and nm not in raw_only_tracks]

    scored_main = [float(ev[nm]["score"]) for nm in scored_tracks if nm != "unpaired-12x5"]
    scored_all = [float(ev[nm]["score"]) for nm in scored_tracks]
    unpaired_val = (
        float(ev["unpaired-12x5"]["score"])
        if ("unpaired-12x5" in scored_tracks)
        else None
    )
    has_all_required = (len(duplicate_tracks) == 0) and (set(req_names).issubset(set(scored_tracks)))
    ran_full = (
        (not is_partial_suite_subset)
        and has_all_required
        and (len(scored_tracks) == len(expected_names))
        and len(scored_main) > 0
    )
    complete_8 = (
        ran_full
        and (set(scored_tracks) == set(CANONICAL_8_TRACK_NAMES))
        and (len(duplicate_tracks) == 0)
    )
    full_mean: Optional[float] = float(np.mean(scored_main)) if ran_full else None
    all_8_mean: Optional[float] = float(np.mean(scored_all)) if complete_8 else None
    partial_mean: Optional[float] = float(np.mean(scored_main)) if (not ran_full and scored_main) else None
    return {
        "complete": bool(ran_full),
        "complete_8_tracks": bool(complete_8),
        "main_mean": round(full_mean, 2) if full_mean is not None else None,
        "main_7_mean": round(full_mean, 2) if complete_8 and full_mean is not None else None,
        "unpaired_score": round(unpaired_val, 2) if unpaired_val is not None else None,
        "all_8_mean": round(all_8_mean, 2) if all_8_mean is not None else None,
        "partial_main_mean": round(partial_mean, 2) if partial_mean is not None else None,
        "scored_tracks": scored_tracks,
        "raw_only_tracks": raw_only_tracks,
        "missing_tracks": missing_tracks,
        "duplicate_tracks": duplicate_tracks,
    }


def format_bench_summary_line(ev: dict[str, dict[str, Any]]) -> str:
    """Format both normalized and raw-only tracks cleanly without crashing on `score=None`."""
    parts: list[str] = []
    for k, v in ev.items():
        if v.get("score") is not None and v.get("med") is not None:
            parts.append(f"{k}={v['score']:+.1f}(m{v['med']:+.0f},s{v['safe']:.0f}%)")
        else:
            parts.append(
                f"{k}=RAW(loss={v.get('loss', float('nan')):.2f},s{v.get('safe', 0.0):.0f}%,"
                f"in={v.get('in_spec_pct', 0.0):.0f}%,tv={v.get('action_tv', 0.0):.3f})"
            )
    return " | ".join(parts)
