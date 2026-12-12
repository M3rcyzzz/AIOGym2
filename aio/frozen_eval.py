"""Read the exact H5 inputs used for checkpoint comparisons in the Dense and M-series trainers."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from hflash.bench.audit import audit_ref_identity
from hflash.bench.pack import sha256_bytes, sha256_file, thaw_pack
from hflash.bench.scale import BENCH_VERSION, FrozenScale
from hflash.bench.suites import build_suite_batches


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
            cached_batches[name][0] if cached_batches is not None else _track_inputs(refs_dir, name, n, file)[3]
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


def load_eval_track(
    refs_dir: Path, name: str, n_units: int, ref_file: str, steps: int,
    cached_batches: dict[str, Any] | None,
):
    """Skip an unverifiable track without aborting training or scoring a substituted batch."""
    try:
        suite, pack, raw, key = _track_inputs(refs_dir, name, n_units, ref_file)
        refs = json.loads(raw)
        if not isinstance(refs, dict):
            raise ValueError("expected a reference object")
        cached = cached_batches.get(suite) if cached_batches is not None else None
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
        # Diagnostic H5 tracks can have small gaps (handled by tau_floor), but a
        # failed Hold or malformed loss vector cannot define a usable scale.
        for field in ("hold_losses", "oracle_losses"):
            if not all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in refs[field]):
                raise ValueError(f"invalid {field}")
        if any(x is not False for field in ("hold_failed", "hold_tripped") for x in refs[field]):
            raise ValueError("invalid or unsafe Hold baseline")
        scale = FrozenScale.from_refs_dict(refs)
        if not (scale.hold_losses > scale.oracle_losses).any():
            raise ValueError("no unit has a positive reference gap for checkpoint selection")
    except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(f"[eval] Skipping {name} ({ref_file}): {exc}. Check the frozen pack and refs.", flush=True)
        return None
    if cached_batches is not None:
        cached_batches[name] = (key, batches)
    return batches, scale
