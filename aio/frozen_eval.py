"""Read and preflight the exact H5 inputs used for checkpoint evaluation and selection.

Explicitly separates three independent properties for every frozen track (Issue #161):
  1. `identity_ok`: frozen pack + refs parse cleanly and pass `audit_ref_identity` (exact SHA-256).
  2. `runnable`: verified batches can be executed as-is for raw closed-loop candidate metrics
     (preserving every unit, including units where the Hold baseline tripped).
  3. `normalizable`: Hold/Oracle reference vectors are valid, safe (`hold_failed`/`hold_tripped` all
     False), and have a positive gap so 0-100 recovery normalization and `best.pt` selection are valid.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from zipfile import BadZipFile


def _sha256_bytes_stdlib(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file_stdlib(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Single-source versioned frozen-pack manifest for official 8-track AIOGym Bench comparability (#554).
# Reused identically by `aio/m4/bench_suite.py` and `monitoring/train_status.py` (pure stdlib).
OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION: str = "hflash-batch-v2-audited/1.0"

OFFICIAL_FROZEN_EVAL_MANIFESTS: dict[str, dict[str, dict[str, Any]]] = {
    OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION: {
        "synth-12x5": {
            "suite": "synth-12x5",
            "n_units": 64,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "synth-12x5_n64_w1.npz",
            "pack_sha256": "dff5befd063129e455bdb0166f7b339bfedcd7165524a8968b8fff4f324d4983",
            "ref_file": "synth-12x5_n64_w1_s720.refs.json",
            "ref_sha256": "f91f54275e58a19569654d482aa057b8aff544de9294f14186ea96a71042b6de",
            "batch_sha256": "657dddf1f37b53b41b0511623c6f19427dc6db42133ff46d5db57aafc20dfffc",
        },
        "synth-24x10": {
            "suite": "synth-24x10",
            "n_units": 32,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "synth-24x10_n32_w1.npz",
            "pack_sha256": "c86d2a49abef1a61b3a0f58e80dfa3665107c060d075f63bb78d0c31546b0141",
            "ref_file": "synth-24x10_n32_w1_s720.refs.json",
            "ref_sha256": "6e36b931f62bad55497cf804f37e11373cc49c611272568d3b96b9c38f8c3fa4",
            "batch_sha256": "1721e068e6f69395289588f74ffba71100188439377c7e10435ed49e93810724",
        },
        "synth-48x20": {
            "suite": "synth-48x20",
            "n_units": 16,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "synth-48x20_n16_w1.npz",
            "pack_sha256": "cbffeb8eba876b83f1be76ed4e354cd86ab34455f1ede4c5e83669f73499611d",
            "ref_file": "synth-48x20_n16_w1_s720.refs.json",
            "ref_sha256": "decd6c1c4ac3740119d690821790765f45c5221c993ce128064f901a33a4e13a",
            "batch_sha256": "f5ece01b41afa8f8135ae8c66cd620db40735ee998961a267d3978df654670d9",
        },
        "shift-12x5": {
            "suite": "shift-12x5",
            "n_units": 32,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "shift-12x5_n32_w1.npz",
            "pack_sha256": "f3b1a55652d1b5653ffb7ca4020ecab383d0bd2e1752375660629b8bacc48da7",
            "ref_file": "shift-12x5_n32_w1_s720.refs.json",
            "ref_sha256": "f6a738b43febc94158172a3169b0f9b57e4f2967a4edeab686ce430cb5f5ed50",
            "batch_sha256": "d33b59437cfd70122f64c31676447a411616498197b9ce1578b6e2a8629de0c1",
        },
        "fault-12x5": {
            "suite": "fault-12x5",
            "n_units": 32,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "fault-12x5_n32_w1.npz",
            "pack_sha256": "be29e7ff09f04b277d2146a027d2085c3ef83a19eeb636c5d88a61a9530c029d",
            "ref_file": "fault-12x5_n32_w1_s720.refs.json",
            "ref_sha256": "7f8d3c58f08cccc26a65fe396dcd74630c23443b4017ad4ba7680952014bfb5a",
            "batch_sha256": "bf4bc9684f5d80f821c000fa87e507824182820f7da01a1b7efd094ef738db25",
        },
        "mech-industrial": {
            "suite": "mech-industrial",
            "n_units": 6,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "mech-industrial_n6_w1.npz",
            "pack_sha256": "8353404283baa22a0dd327a9549092a662e52f99d985a43ceba60b0322e95045",
            "ref_file": "mech-industrial_n6_w1_s720.refs.json",
            "ref_sha256": "3821031af2cbaaa1b5298c56fe98d9819102ebce080afa84550f0f49a0e01dac",
            "batch_sha256": "1b0cc5f8cef2a52232e075e1bce6d8ee72f8b4c9e681d55a40ea4adc4f233bca",
        },
        "mech-heldout": {
            "suite": "mech-heldout",
            "n_units": 14,
            "n_windows": 1,
            "steps": 720,
            "unpaired": False,
            "pack_file": "mech-heldout_n14_w1.npz",
            "pack_sha256": "95466fae840ff9c33be9b474f86514f6d7572566a0e4f1cb35d271775009f6cb",
            "ref_file": "mech-heldout_n14_w1_s720.refs.json",
            "ref_sha256": "60b207202e9bf8eb986fb34def3ac1fe9e5bc9a4a4023d70024c086af13ea31f",
            "batch_sha256": "1be0373dc9d40e4eb937f509b097128122e4423c0ed056425dd7e1e4f336f3b3",
        },
        "unpaired-12x5": {
            "suite": "synth-12x5",
            "n_units": 64,
            "n_windows": 1,
            "steps": 720,
            "unpaired": True,
            "pack_file": "synth-12x5_n64_w1.npz",
            "pack_sha256": "dff5befd063129e455bdb0166f7b339bfedcd7165524a8968b8fff4f324d4983",
            "ref_file": "synth-12x5_n64_w1_s720.refs.json",
            "ref_sha256": "f91f54275e58a19569654d482aa057b8aff544de9294f14186ea96a71042b6de",
            "batch_sha256": "657dddf1f37b53b41b0511623c6f19427dc6db42133ff46d5db57aafc20dfffc",
        },
    },
}


def _norm_sha(val: Any) -> Optional[str]:
    if isinstance(val, str):
        s = val.strip().lower()
        return s or None
    return None


def _strict_int(val: Any) -> Optional[int]:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return None


def _verify_against_single_manifest(
    doc: Mapping[str, Any],
    version: str,
    manifest: Mapping[str, Mapping[str, Any]],
    *,
    refs_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    verified_tracks: list[str] = []
    any_back_verified = False

    if not isinstance(doc, Mapping):
        return {
            "official_comparable": False,
            "diagnostic_only": True,
            "manifest_version": None,
            "verified_tracks": [],
            "reasons": ["invalid_eval_document"],
            "back_verified_from_refs_dir": False,
        }

    tracks = doc.get("tracks")
    if not isinstance(tracks, Mapping) or not tracks:
        return {
            "official_comparable": False,
            "diagnostic_only": True,
            "manifest_version": None,
            "verified_tracks": [],
            "reasons": ["missing_tracks"],
            "back_verified_from_refs_dir": False,
        }

    if doc.get("with_anchors") is True or doc.get("ref_source") == "ad_hoc_anchors":
        reasons.append("ad_hoc_anchors_not_official")
    elif doc.get("ref_source") is not None and doc.get("ref_source") != "frozen_refs":
        reasons.append(f"non_frozen_ref_source:{doc.get('ref_source')}")

    top_pack_map = doc.get("pack_sha256") if isinstance(doc.get("pack_sha256"), Mapping) else None
    top_ref_map = doc.get("ref_sha256") if isinstance(doc.get("ref_sha256"), Mapping) else None
    top_steps = _strict_int(doc.get("steps"))

    raw_refs_dir = refs_dir if refs_dir is not None else doc.get("refs_dir")
    back_refs_dir: Optional[Path] = None
    if isinstance(raw_refs_dir, (str, Path)) and str(raw_refs_dir).strip():
        try:
            cand_dir = Path(raw_refs_dir)
            if cand_dir.is_dir():
                back_refs_dir = cand_dir
        except OSError:
            back_refs_dir = None

    for tname_raw, tval in tracks.items():
        tname = str(tname_raw)
        t_reasons: list[str] = []

        if not isinstance(tval, Mapping):
            reasons.append(f"invalid_track_entry:{tname}")
            continue
        if tname not in manifest:
            reasons.append(f"unknown_track:{tname}")
            continue

        exp = manifest[tname]
        status_str = str(tval.get("status") or "").lower()
        if status_str == "unreadable":
            t_reasons.append(f"unreadable_track:{tname}")

        ref_source = tval.get("ref_source")
        if ref_source == "ad_hoc_anchors":
            t_reasons.append(f"ad_hoc_anchors_not_official:{tname}")
        elif ref_source is not None and ref_source != "frozen_refs":
            t_reasons.append(f"non_frozen_ref_source:{tname}({ref_source})")

        # Gather pack_sha256 (track-level and top-level map)
        has_pack_key = ("pack_sha256" in tval) or (top_pack_map is not None and tname in top_pack_map)
        pack_vals: list[Optional[str]] = []
        if "pack_sha256" in tval:
            pack_vals.append(_norm_sha(tval.get("pack_sha256")))
        if top_pack_map is not None and tname in top_pack_map:
            pack_vals.append(_norm_sha(top_pack_map.get(tname)))
        non_empty_packs = {v for v in pack_vals if v is not None}
        if len(non_empty_packs) > 1 or (non_empty_packs and any(v is None for v in pack_vals)):
            t_reasons.append(f"pack_sha256_inconsistent:{tname}")
        pack_sha = next(iter(non_empty_packs)) if len(non_empty_packs) == 1 else None

        # Gather ref_sha256 (track ref_sha256 / ref_file_sha256 and top-level map)
        ref_vals: list[Optional[str]] = []
        if "ref_sha256" in tval:
            ref_vals.append(_norm_sha(tval.get("ref_sha256")))
        if "ref_file_sha256" in tval:
            ref_vals.append(_norm_sha(tval.get("ref_file_sha256")))
        if top_ref_map is not None and tname in top_ref_map:
            ref_vals.append(_norm_sha(top_ref_map.get(tname)))
        non_empty_refs = {v for v in ref_vals if v is not None}
        if len(non_empty_refs) > 1 or (non_empty_refs and any(v is None for v in ref_vals)):
            t_reasons.append(f"ref_sha256_inconsistent:{tname}")
        ref_sha = next(iter(non_empty_refs)) if len(non_empty_refs) == 1 else None

        # Gather batch_sha256 (optional, but must match manifest when present)
        scorecard = tval.get("scorecard") if isinstance(tval.get("scorecard"), Mapping) else None
        batch_vals: list[str] = []
        tb_sha = _norm_sha(tval.get("batch_sha256"))
        if tb_sha is not None:
            batch_vals.append(tb_sha)
        sc_bsha = _norm_sha(scorecard.get("batch_sha256")) if scorecard is not None else None
        if sc_bsha is not None:
            batch_vals.append(sc_bsha)
        if len(set(batch_vals)) > 1:
            t_reasons.append(f"batch_sha256_inconsistent:{tname}")
        batch_sha = batch_vals[0] if batch_vals else None

        # Gather n_units, n_windows, steps, unpaired
        n_units_vals: list[int] = []
        tn_u = _strict_int(tval.get("n_units"))
        if tn_u is not None:
            n_units_vals.append(tn_u)
        sc_nu = _strict_int(scorecard.get("n_units")) if scorecard is not None else None
        if sc_nu is not None:
            n_units_vals.append(sc_nu)
        if len(set(n_units_vals)) > 1:
            t_reasons.append(f"n_units_inconsistent:{tname}")
        n_units = n_units_vals[0] if n_units_vals else None

        n_windows = _strict_int(tval.get("n_windows"))
        if n_windows is not None and n_windows != exp["n_windows"]:
            t_reasons.append(f"n_windows_mismatch:{tname}({n_windows}!={exp['n_windows']})")

        steps = _strict_int(tval.get("steps"))
        if steps is None:
            steps = top_steps

        has_unpaired_key = "unpaired" in tval
        unpaired = tval.get("unpaired") if has_unpaired_key else None

        # Generic back-verification for legacy frozen-refs reports that predate explicit pack_sha256/steps
        # fields, ONLY when the original pack/ref directory is readable and batch_sha256 + ref_file match.
        # Never overrides an explicit null pack_sha256 or non-frozen ref_source, and never special-cases filenames/scores.
        track_back_verified = False
        if (
            back_refs_dir is not None
            and not has_pack_key
            and ref_source is None
            and batch_sha is not None
        ):
            ref_file = tval.get("ref_file")
            if isinstance(ref_file, str) and ref_file.strip() and Path(ref_file).name == ref_file:
                rf_path = back_refs_dir / ref_file
                try:
                    if rf_path.is_file():
                        disk_ref_sha = _sha256_file_stdlib(rf_path)
                        rf_doc = json.loads(rf_path.read_text(encoding="utf-8"))
                        if (
                            isinstance(rf_doc, Mapping)
                            and rf_doc.get("frozen") is True
                            and rf_doc.get("batch_digest", "hflash-batch-v2") == "hflash-batch-v2"
                            and rf_doc.get("suite") == exp["suite"]
                            and _norm_sha(rf_doc.get("batch_sha256")) == batch_sha
                        ):
                            if ref_sha is not None and ref_sha != disk_ref_sha:
                                t_reasons.append(f"ref_sha256_disk_mismatch:{tname}")
                            else:
                                ref_sha = disk_ref_sha
                            disk_n = _strict_int(rf_doc.get("n_units"))
                            disk_w = _strict_int(rf_doc.get("n_windows")) or 1
                            disk_steps = _strict_int(rf_doc.get("steps"))
                            if disk_n is not None:
                                pk_path = back_refs_dir.parent / "packs" / f"{exp['suite']}_n{disk_n}_w{disk_w}.npz"
                                if pk_path.is_file():
                                    pack_sha = _sha256_file_stdlib(pk_path)
                                    if n_units is None:
                                        n_units = disk_n
                                    elif n_units != disk_n:
                                        t_reasons.append(f"n_units_disk_mismatch:{tname}({n_units}!={disk_n})")
                                    if steps is None and disk_steps is not None:
                                        steps = disk_steps
                                    track_back_verified = True
                except (OSError, ValueError, TypeError):
                    pass

        # Strict uniform manifest checks
        if not pack_sha:
            t_reasons.append(f"missing_pack_sha256:{tname}")
        elif pack_sha != exp["pack_sha256"]:
            t_reasons.append(f"pack_sha256_mismatch:{tname}")

        if not ref_sha:
            t_reasons.append(f"missing_ref_sha256:{tname}")
        elif ref_sha != exp["ref_sha256"]:
            t_reasons.append(f"ref_sha256_mismatch:{tname}")

        if batch_sha is not None and batch_sha != exp["batch_sha256"]:
            t_reasons.append(f"batch_sha256_mismatch:{tname}")

        if n_units is None:
            t_reasons.append(f"missing_n_units:{tname}")
        elif n_units != exp["n_units"]:
            t_reasons.append(f"n_units_mismatch:{tname}({n_units}!={exp['n_units']})")

        if steps is None:
            t_reasons.append(f"missing_steps:{tname}")
        elif steps != exp["steps"]:
            t_reasons.append(f"steps_mismatch:{tname}({steps}!={exp['steps']})")

        if has_unpaired_key:
            if type(unpaired) is not bool or unpaired != exp["unpaired"]:
                t_reasons.append(f"unpaired_mismatch:{tname}({unpaired}!={exp['unpaired']})")
        elif not track_back_verified:
            t_reasons.append(f"missing_unpaired:{tname}")

        if not t_reasons:
            verified_tracks.append(tname)
            if track_back_verified:
                any_back_verified = True
        else:
            reasons.extend(t_reasons)

    official_comparable = (len(tracks) > 0) and (len(reasons) == 0)
    return {
        "official_comparable": bool(official_comparable),
        "diagnostic_only": bool(not official_comparable),
        "manifest_version": version if official_comparable else None,
        "verified_tracks": verified_tracks,
        "reasons": reasons,
        "back_verified_from_refs_dir": bool(any_back_verified and official_comparable),
    }


def verify_frozen_eval_manifest(
    doc: Mapping[str, Any],
    *,
    manifest_version: Optional[str] = None,
    refs_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Verify an 8-track eval document against the locked versioned frozen-pack manifest (#554).

    Returns a structured verdict dict (`official_comparable`, `diagnostic_only`, `manifest_version`,
    `verified_tracks`, `reasons`, `back_verified_from_refs_dir`). `official_comparable` is True
    ONLY when every present track matches the locked manifest's `pack_sha256`, `ref_sha256`,
    `n_units`, `steps`, and `unpaired` without ad-hoc anchors.
    """
    if manifest_version is not None:
        if manifest_version not in OFFICIAL_FROZEN_EVAL_MANIFESTS:
            return {
                "official_comparable": False,
                "diagnostic_only": True,
                "manifest_version": None,
                "verified_tracks": [],
                "reasons": [f"unknown_manifest_version:{manifest_version}"],
                "back_verified_from_refs_dir": False,
            }
        return _verify_against_single_manifest(
            doc, manifest_version, OFFICIAL_FROZEN_EVAL_MANIFESTS[manifest_version], refs_dir=refs_dir
        )

    best_verdict: Optional[dict[str, Any]] = None
    for ver, manifest in OFFICIAL_FROZEN_EVAL_MANIFESTS.items():
        verdict = _verify_against_single_manifest(doc, ver, manifest, refs_dir=refs_dir)
        if verdict["official_comparable"]:
            return verdict
        if best_verdict is None or (
            len(verdict["verified_tracks"]), -len(verdict["reasons"])
        ) > (
            len(best_verdict["verified_tracks"]), -len(best_verdict["reasons"])
        ):
            best_verdict = verdict
    return best_verdict or {
        "official_comparable": False,
        "diagnostic_only": True,
        "manifest_version": None,
        "verified_tracks": [],
        "reasons": ["no_manifests_configured"],
        "back_verified_from_refs_dir": False,
    }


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
    key = (_sha256_bytes_stdlib(raw), _sha256_file_stdlib(pack) if pack.exists() else None)
    return suite, pack, raw, key


def eval_id(protocol: str, steps: int, *inputs: Any) -> str:
    """Bump the protocol when scoring changes independently of the inputs."""
    from hflash.bench.scale import BENCH_VERSION

    return _sha256_bytes_stdlib(json.dumps([protocol, BENCH_VERSION, steps, *inputs], sort_keys=True).encode())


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
    from hflash.bench.audit import audit_ref_identity
    from hflash.bench.pack import thaw_pack
    from hflash.bench.scale import FrozenScale
    from hflash.bench.suites import build_suite_batches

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
    import numpy as np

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
        "in_spec_pct": None if res.in_spec_pct is None else round(float(res.in_spec_pct), 1),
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
    audit_failed_tracks = [
        nm
        for nm in expected_names
        if nm in ev and (ev[nm].get("official") is False or ev[nm].get("status") == "anchor_audit_failed")
    ]
    scored_tracks = [
        nm
        for nm in expected_names
        if nm in ev
        and nm not in audit_failed_tracks
        and isinstance(ev[nm].get("score"), (int, float))
        and math.isfinite(ev[nm]["score"])
    ]
    raw_only_tracks = [nm for nm in expected_names if nm in ev and ev[nm].get("status") == "raw_only"]
    missing_tracks = [
        nm
        for nm in req_names
        if nm not in scored_tracks and nm not in raw_only_tracks and nm not in audit_failed_tracks
    ]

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
    full_mean: Optional[float] = (sum(scored_main) / float(len(scored_main))) if ran_full else None
    all_8_mean: Optional[float] = (sum(scored_all) / float(len(scored_all))) if complete_8 else None
    partial_mean: Optional[float] = (
        (sum(scored_main) / float(len(scored_main))) if (not ran_full and scored_main) else None
    )
    return {
        "complete": bool(ran_full),
        "complete_8_tracks": bool(complete_8),
        "main_mean": round(full_mean, 2) if full_mean is not None else None,
        "main_7_mean": round(full_mean, 2) if complete_8 and full_mean is not None else None,
        "unpaired_score": round(unpaired_val, 2) if unpaired_val is not None else None,
        "all_8_mean": round(all_8_mean, 2) if all_8_mean is not None else None,
        "partial_main_mean": round(partial_mean, 2) if partial_mean is not None else None,
        "scored_tracks": scored_tracks,
        "audit_failed_tracks": audit_failed_tracks,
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
            in_spec = v.get("in_spec_pct")
            in_spec_str = "n/a" if in_spec is None else f"{in_spec:.0f}%"
            parts.append(
                f"{k}=RAW(loss={v.get('loss', float('nan')):.2f},s{v.get('safe', 0.0):.0f}%,"
                f"in={in_spec_str},tv={v.get('action_tv', 0.0):.3f})"
            )
    return " | ".join(parts)
