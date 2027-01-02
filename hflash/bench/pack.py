"""Unified frozen benchmark pack format, SHA-256 verification, manifest I/O, and lazy cache.

Supports:
  - Linear sparse-delta `.npz` packs (stores base segment 0 + sparse changed entries for segments
    `1..nseg-1`, thawing bit-for-bit identically across platforms)
  - Lightweight mechanistic packs (delegating to `hflash.plants.mech_builder.freeze_mech/thaw_mech`
    when available, with built-in native table-fingerprint serialization fallback)
  - SHA-256 integrity verification and `manifest.json` management
  - Zero-extra-dependency lazy download caching to `~/.cache/hflash/` via stdlib `urllib.request`
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.bench.scale import BENCH_VERSION, dumps_strict
from hflash.core.types import CapSpec, FaultSpec, MechGroupRuntime, ProcessBatch
from hflash.engine.expr import canonical_float_str, update_hash_compiled_table
from hflash.engine.solver import Mech, Plant

PACK_SCHEMA: str = "aiogym-bench-pack/1.0"
MANIFEST_SCHEMA: str = "aiogym-bench-manifest/1.0"
_CAP_SPEC_FIELDS: tuple[str, ...] = ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim")


def default_cache_dir() -> Path:
    env = os.environ.get("HFLASH_CACHE_DIR")
    return Path(env).expanduser() if env else (Path.home() / ".cache" / "hflash")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path | str, expected_sha256: str) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    return sha256_file(p).lower() == str(expected_sha256).strip().lower()


def read_manifest(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_manifest(path: Path | str, manifest: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(manifest)
    payload.setdefault("schema", MANIFEST_SCHEMA)
    payload.setdefault("version", BENCH_VERSION)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(dumps_strict(payload, indent=2), encoding="utf-8")
    tmp.replace(p)


def verify_pack_against_manifest(
    pack_path: Path | str,
    manifest: dict[str, Any],
    suite_name: str,
) -> tuple[bool, str]:
    """Verify `pack_path` SHA-256 against `manifest['suites'][suite_name]['sha256']`."""
    suites = manifest.get("suites", {})
    entry = suites.get(suite_name)
    if not isinstance(entry, dict) or "sha256" not in entry:
        return False, f"suite {suite_name!r} missing from manifest"
    expected = str(entry["sha256"])
    p = Path(pack_path)
    if not p.exists():
        return False, f"pack file not found: {p}"
    actual = sha256_file(p)
    if actual.lower() != expected.lower():
        return False, f"SHA-256 mismatch for {suite_name!r}: expected {expected[:16]}..., got {actual[:16]}..."
    return True, f"SHA-256 verified ({actual[:16]}...)"


def fetch_pack(
    url: str,
    expected_sha256: str,
    *,
    cache_dir: Optional[Path | str] = None,
    filename: Optional[str] = None,
    timeout: int = 60,
) -> Path:
    """Lazily download a frozen pack into `~/.cache/hflash/` using stdlib `urllib` and verify SHA-256."""
    cdir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    fname = filename or Path(urllib.parse.urlparse(url).path).name or f"{expected_sha256[:16]}.npz"
    dest = cdir / fname
    if dest.exists() and verify_sha256(dest, expected_sha256):
        return dest

    tmp = dest.with_suffix(dest.suffix + ".download")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        actual = sha256_bytes(data)
        if actual.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"Downloaded pack {url!r} failed SHA-256 verification: "
                f"expected {expected_sha256[:16]}..., got {actual[:16]}..."
            )
        tmp.write_bytes(data)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dest


# ---- sparse-delta tensor encoding (bit-for-bit lossless for multi-segment P and T)
def _pack_sparse_delta(arr: dict[str, np.ndarray], prefix: str, tensor: torch.Tensor) -> dict[str, Any]:
    """Encode `(B, nseg, F)` tensor as base segment 0 + sparse delta triplets for segments `1..nseg-1`."""
    np_t = tensor.detach().cpu().numpy()
    b, nseg, fdim = np_t.shape
    arr[f"{prefix}_base"] = np_t[:, 0, :]
    if nseg <= 1:
        return {"mode": "base_only", "shape": [b, nseg, fdim], "dtype": str(np_t.dtype)}

    # Preserve signed zero transitions in the byte-for-byte batch digest.
    bits = np_t.view(f"u{np_t.itemsize}")
    diff_mask = bits[:, 1:, :] != bits[:, :-1, :]
    nnz = int(diff_mask.sum())
    total_tail = b * (nseg - 1) * fdim
    # Use sparse COO triplets when < 35% of tail entries change; else store dense tail directly
    if nnz <= int(0.35 * total_tail):
        bi, si, fi = np.nonzero(diff_mask)
        arr[f"{prefix}_sp_b"] = bi.astype(np.int32)
        arr[f"{prefix}_sp_s"] = (si + 1).astype(np.int16)
        arr[f"{prefix}_sp_f"] = fi.astype(np.int32)
        arr[f"{prefix}_sp_v"] = np_t[bi, si + 1, fi]
        return {"mode": "sparse_delta", "shape": [b, nseg, fdim], "dtype": str(np_t.dtype), "nnz": nnz}

    arr[f"{prefix}_tail"] = np_t[:, 1:, :]
    return {"mode": "dense_tail", "shape": [b, nseg, fdim], "dtype": str(np_t.dtype)}


def _unpack_sparse_delta(z: Any, prefix: str, desc: dict[str, Any], device: torch.device) -> torch.Tensor:
    b, nseg, fdim = (int(x) for x in desc["shape"])
    base = z[f"{prefix}_base"]
    if desc["mode"] == "base_only":
        out = base[:, None, :].copy()
    elif desc["mode"] == "dense_tail":
        out = np.concatenate([base[:, None, :], z[f"{prefix}_tail"]], axis=1)
    else:
        out = np.empty((b, nseg, fdim), dtype=base.dtype)
        out[:, 0, :] = base
        bi = z[f"{prefix}_sp_b"]
        si = z[f"{prefix}_sp_s"]
        fi = z[f"{prefix}_sp_f"]
        vals = z[f"{prefix}_sp_v"]
        # Apply segment-by-segment carry-forward so delta semantics reconstruct bit-for-bit identically
        order = np.argsort(si, kind="stable")
        bi, si, fi, vals = bi[order], si[order], fi[order], vals[order]
        cursor = 0
        m = int(si.size)
        for s in range(1, nseg):
            out[:, s, :] = out[:, s - 1, :]
            while cursor < m and int(si[cursor]) == s:
                end = cursor
                while end < m and int(si[end]) == s:
                    end += 1
                out[bi[cursor:end], s, fi[cursor:end]] = vals[cursor:end]
                cursor = end
    return torch.from_numpy(out).to(device)


def _table_fingerprint(plants: Sequence[Plant]) -> str:
    """Compute a cross-platform canonical SHA-1 fingerprint of compiled symbolic ODE/DAE plant tables."""
    h = hashlib.sha1()
    for p in plants:
        dt_tag = canonical_float_str(float(p.dt))
        tu_tag = canonical_float_str(float(p.time_unit))
        h.update(f"{p.name}:{int(p.nx)}:{int(p.nw)}:{int(p.np)}:{int(p.ny)}:{dt_tag}:{tu_tag}:{int(p.substeps)}".encode("utf-8"))
        for kind in ("f", "y"):
            h.update(f"|{kind}:".encode("ascii"))
            update_hash_compiled_table(h, p.table(kind), include_idx=False)
    return h.hexdigest()


def _default_plant_registry() -> dict[str, Callable[[], Plant]]:
    reg: dict[str, Callable[[], Plant]] = {}
    from hflash.plants.core_suite import CORE_PLANTS
    from hflash.plants.contrib_suite import CONTRIB_PLANTS
    from hflash.plants.modern_suite import MODERN_PLANTS
    from hflash.plants.pretrain_suite import PRETRAIN_PLANTS

    reg.update(CORE_PLANTS)
    reg.update(MODERN_PLANTS)
    reg.update(PRETRAIN_PLANTS)
    reg.update(CONTRIB_PLANTS)
    return reg


def _try_mech_builder() -> Any:
    try:
        return importlib.import_module("hflash.plants.mech_builder")
    except ModuleNotFoundError:
        return None


def _torch_dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "torch.float32": torch.float32,
        "torch.float64": torch.float64,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    return mapping.get(name, torch.float32)


def _sanitize_json_meta(obj: Any) -> Any:
    """Keep strictly JSON-serializable metadata (drops runtime tensors, MechGroups, Menus, tails)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_, np.integer)):
        return obj.item()
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (list, tuple)):
        out_l = []
        for v in obj:
            sv = _sanitize_json_meta(v)
            if sv is not None or v is None:
                out_l.append(sv)
        return out_l
    if isinstance(obj, dict):
        out_d: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                continue
            if k in (
                "tail",
                "mech_tail",
                "sub_tails",
                "sub_counts",
                "segs_cpu",
                "tgts_cpu",
                "phys_map",
                "start_parked",
                "order",
                "_continuation_root",
                "_continuation_idx",
                "_concat_sources",
                "_concat_order",
            ):
                continue
            if isinstance(v, (torch.Tensor, np.ndarray)):
                continue
            sv = _sanitize_json_meta(v)
            if sv is not None or v is None:
                out_d[k] = sv
        return out_d
    return None


def _collect_compositional_generators(batch_list: Sequence[ProcessBatch]) -> dict[str, dict[str, Any]]:
    """Collect self-describing compositional generator descriptors across all MechGroups in `batch_list`."""
    from hflash.plants.compositional_mech import compositional_plant_descriptor

    plant_generators: dict[str, dict[str, Any]] = {}
    for b in batch_list:
        for g in b.mech_groups:
            for pl in g.m.plants:
                desc = compositional_plant_descriptor(pl, batch_meta=b.meta)
                if desc is None:
                    continue
                prev = plant_generators.get(pl.name)
                if prev is not None and prev["plant_fingerprint"] != desc["plant_fingerprint"]:
                    raise ValueError(f"Conflicting compositional descriptors for plant {pl.name!r}")
                plant_generators[pl.name] = desc
    return plant_generators


def freeze_pack(
    batches: ProcessBatch | Sequence[ProcessBatch],
    path: Path | str,
    *,
    suite_name: str = "",
    meta: Optional[dict[str, Any]] = None,
    use_mech_builder: bool = True,
) -> dict[str, Any]:
    """Freeze linear or mechanistic `ProcessBatch` windows into a single verified `.npz` pack.

    Returns a manifest entry dict containing `filename`, `sha256`, `size_bytes`, `kind`, `windows`,
    `n`, and `dims`.
    """
    batch_list = [batches] if isinstance(batches, ProcessBatch) else list(batches)
    if not batch_list:
        raise ValueError("freeze_pack requires at least one ProcessBatch")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    has_mech = any(len(b.mech_groups) > 0 for b in batch_list)
    has_wiring = any(b.wiring_spec is not None for b in batch_list)
    if has_wiring:
        for w_idx, b in enumerate(batch_list):
            if b.wiring_spec is not None and not callable(getattr(b.wiring_spec, "to_pack_dict", None)):
                raise ValueError(
                    f"Refusing to silently drop unsupported wiring_spec of type "
                    f"{type(b.wiring_spec).__name__!r} in freeze_pack window {w_idx}: "
                    f"expected an object providing to_pack_dict()"
                )
    plant_generators = _collect_compositional_generators(batch_list) if has_mech else {}

    # Delegate to mech_builder.freeze_mech when requested for unwired mechanistic packs (never silently switch format on error; #526).
    # Wired mechanistic packs use pack_v1 so CompiledWiring tensors + metadata are losslessly preserved and SHA-256 covered.
    mb = _try_mech_builder() if (has_mech and use_mech_builder and not has_wiring) else None
    if mb is not None and hasattr(mb, "freeze_mech") and hasattr(mb, "thaw_mech"):
        sanitized_meta = _sanitize_json_meta(dict(meta)) if meta is not None else None
        if sanitized_meta is not None:
            mb.freeze_mech(batch_list, p, meta=sanitized_meta)
        else:
            mb.freeze_mech(batch_list, p)
        digest = sha256_file(p)
        entry: dict[str, Any] = {
            "filename": p.name,
            "sha256": digest,
            "size_bytes": int(p.stat().st_size),
            "kind": "mechanistic_builder",
            "backend": "mech_builder",
            "suite": suite_name,
            "windows": len(batch_list),
            "n": int(batch_list[0].n),
            "dims": list(batch_list[0].dims[:4]),
        }
        if plant_generators:
            entry["plant_generators"] = plant_generators
        return entry

    family_map_ver = "v1"
    family_id_map: dict[str, int] = {}
    try:
        pr_mod = importlib.import_module("hflash.plants.prior")
        family_map_ver = str(getattr(pr_mod, "FAMILY_MAP_VERSION", "v1"))
        family_id_map = {str(k): int(v) for k, v in getattr(pr_mod, "LEGACY_FAMILY_ID_MAP", {}).items()}
    except Exception:
        pass

    arr: dict[str, np.ndarray] = {}
    head: dict[str, Any] = {
        "schema": PACK_SCHEMA,
        "backend": "pack_v1",
        "version": BENCH_VERSION,
        "suite": suite_name,
        "kind": "mechanistic" if has_mech else "linear",
        "windows": len(batch_list),
        "family_map_version": family_map_ver,
        "family_id_map": family_id_map,
        "meta": dict(meta or {}),
        "w": [],
    }
    if plant_generators:
        head["plant_generators"] = plant_generators

    for w_idx, b in enumerate(batch_list):
        pre = f"w{w_idx}"
        p_desc = _pack_sparse_delta(arr, f"{pre}/P", b.P)
        t_desc = _pack_sparse_delta(arr, f"{pre}/T", b.T)

        for q in ("seg_k", "kinds", "ramp", "hold_k", "k_first", "settled_k"):
            arr[f"{pre}/{q}"] = getattr(b, q).detach().cpu().numpy()
        if b.tgt_ramp is not None:
            arr[f"{pre}/tgt_ramp"] = b.tgt_ramp.detach().cpu().numpy()
        if isinstance(b.seed, torch.Tensor):
            arr[f"{pre}/seed_tensor"] = b.seed.detach().cpu().numpy()
        if b.row_perm is not None:
            arr[f"{pre}/row_perm"] = b.row_perm.detach().cpu().numpy()
        if b.mv_perm is not None:
            arr[f"{pre}/mv_perm"] = b.mv_perm.detach().cpu().numpy()
        if b.family_id is not None:
            arr[f"{pre}/family_id"] = b.family_id.detach().cpu().numpy()

        c_keys = sorted(b.c.keys())
        for ck in c_keys:
            arr[f"{pre}/c/{ck}"] = b.c[ck].detach().cpu().numpy()
        s_keys = sorted(b.start.keys())
        for sk in s_keys:
            arr[f"{pre}/start/{sk}"] = b.start[sk].detach().cpu().numpy()

        has_faults = b.faults is not None
        if b.faults is not None:
            for fk in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
                arr[f"{pre}/faults/{fk}"] = getattr(b.faults, fk).detach().cpu().numpy()

        has_cap = b.cap is not None
        if b.cap is not None:
            for ck in _CAP_SPEC_FIELDS:
                arr[f"{pre}/cap/{ck}"] = getattr(b.cap, ck).detach().cpu().numpy()

        phys_map = b.meta.get("phys_map")
        has_phys_map = isinstance(phys_map, dict) and all(
            pk in phys_map and isinstance(phys_map[pk], torch.Tensor)
            for pk in ("cv_offset", "cv_scale", "mv_offset", "mv_scale")
        )
        if has_phys_map:
            for pk in ("cv_offset", "cv_scale", "mv_offset", "mv_scale"):
                arr[f"{pre}/phys_map/{pk}"] = phys_map[pk].detach().cpu().numpy()

        has_wiring_w = b.wiring_spec is not None
        if has_wiring_w:
            w_pack = b.wiring_spec.to_pack_dict()  # type: ignore[union-attr]
            w_tensors = w_pack.get("tensors")
            if not isinstance(w_tensors, Mapping):
                raise ValueError(
                    f"CompiledWiring.to_pack_dict() returned malformed 'tensors' in freeze_pack window {w_idx}"
                )
            w_tkeys = sorted(str(tk) for tk in w_tensors.keys())
            for tk in w_tkeys:
                arr[f"{pre}/wiring__{tk}"] = np.asarray(w_tensors[tk])
            w_meta_payload = {
                "schema": w_pack.get("schema", "hflash-compiled-wiring/1.0"),
                "batch_size": int(w_pack["batch_size"]),
                "nmv": int(w_pack["nmv"]),
                "dtype": str(w_pack["dtype"]),
                "tensor_keys": w_tkeys,
                "meta": w_pack["meta"],
            }
            if isinstance(w_pack.get("meta"), Mapping) and isinstance(w_pack["meta"].get("point_table"), Mapping):
                w_meta_payload["point_table_schema"] = str(
                    w_pack["meta"]["point_table"].get("schema_version", "hflash-point-table/1.0")
                )
            arr[f"{pre}/wiring_meta_json"] = np.frombuffer(
                dumps_strict(w_meta_payload).encode("utf-8"), dtype=np.uint8
            )

        mech_descs: list[dict[str, Any]] = []
        for g_idx, g in enumerate(b.mech_groups):
            gp = f"{pre}/mg{g_idx}"
            plant_names = [pl.name for pl in g.m.plants]
            mech_descs.append(
                {
                    "plant_names": plant_names,
                    "table_sha1": _table_fingerprint(g.m.plants),
                    "more": int(g.m.more),
                    "guard_mode": str(g.m.guard_mode),
                }
            )
            arr[f"{gp}/pid"] = g.m.pid.detach().cpu().numpy()
            arr[f"{gp}/pace"] = g.m.pace.detach().cpu().numpy()
            for attr in ("idx", "din", "chan", "wbase", "wscale", "rlo", "rspan", "orow", "P", "x0"):
                arr[f"{gp}/{attr}"] = getattr(g, attr).detach().cpu().numpy()

        w_entry: dict[str, Any] = {
            "n": int(b.n),
            "dims": [int(b.ncv), int(b.nmv), int(b.nd), int(b.nq)],
            "dtype": str(b.dtype),
            "s0": int(b.s0),
            "dmax": int(b.dmax),
            "seed_int": None if isinstance(b.seed, torch.Tensor) else int(b.seed),
            "blind": bool(b.blind),
            "row_names": list(b.row_names),
            "mv_names": list(b.mv_names),
            "lay": {q: [a, e, list(s)] for q, (a, e, s) in b.lay.items()},
            "tlay": {q: [a, e, list(s)] for q, (a, e, s) in b.tlay.items()},
            "P_desc": p_desc,
            "T_desc": t_desc,
            "c_keys": c_keys,
            "start_keys": s_keys,
            "has_tgt_ramp": b.tgt_ramp is not None,
            "has_row_perm": b.row_perm is not None,
            "has_mv_perm": b.mv_perm is not None,
            "has_family_id": b.family_id is not None,
            "has_faults": has_faults,
            "has_cap": has_cap,
            "cap_fields": (list(_CAP_SPEC_FIELDS) if has_cap else []),
            "has_phys_map": has_phys_map,
            "mech_groups": mech_descs,
            "meta": _sanitize_json_meta(b.meta) or {},
        }
        # Only stamp has_wiring when wiring_spec is present so unwired packs stay 100% bit-identical (zero hash drift).
        if has_wiring_w:
            w_entry["has_wiring"] = True
        head["w"].append(w_entry)

    arr["__head__"] = np.frombuffer(dumps_strict(head).encode("utf-8"), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arr)
    raw_bytes = buf.getvalue()
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(raw_bytes)
    tmp.replace(p)

    out_entry: dict[str, Any] = {
        "filename": p.name,
        "sha256": sha256_bytes(raw_bytes),
        "size_bytes": len(raw_bytes),
        "kind": head["kind"],
        "backend": "pack_v1",
        "suite": suite_name,
        "windows": len(batch_list),
        "n": int(batch_list[0].n),
        "dims": list(batch_list[0].dims[:4]),
    }
    if plant_generators:
        out_entry["plant_generators"] = plant_generators
    return out_entry


def thaw_pack(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    expected_sha256: Optional[str] = None,
    plant_registry: Optional[Mapping[str, Union[Callable[[], Plant], Plant]]] = None,
    include_contrib: bool = True,
    allow_registry_override: bool = False,
    verify_fingerprint: bool = True,
) -> tuple[list[ProcessBatch], dict[str, Any]]:
    """Load and verify a frozen `.npz` pack back into exact `ProcessBatch` windows."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pack not found: {p}")
    if expected_sha256 is not None and not verify_sha256(p, expected_sha256):
        raise ValueError(f"Pack {p} failed SHA-256 verification against {expected_sha256}")

    dev = torch.device(device)
    with np.load(p, allow_pickle=False) as z:
        if "__head__" not in z.files:
            # Delegate to mech_builder.thaw_mech forwarding external plant_registry & options (#526)
            mb = _try_mech_builder()
            if mb is not None and hasattr(mb, "thaw_mech"):
                mech_meta: dict[str, Any] = {}
                mech_generators: dict[str, Any] = {}
                if "__header__" in z.files:
                    mech_hdr = json.loads(z["__header__"].tobytes().decode("utf-8"))
                    if isinstance(mech_hdr.get("meta"), dict):
                        mech_meta = dict(mech_hdr["meta"])
                    if isinstance(mech_hdr.get("plant_generators"), dict):
                        mech_generators = dict(mech_hdr["plant_generators"])
                thawed = mb.thaw_mech(
                    p,
                    device=str(dev),
                    include_contrib=include_contrib,
                    verify_fingerprint=verify_fingerprint,
                    plant_registry=plant_registry,
                    allow_registry_override=allow_registry_override,
                )
                blist = [thawed] if isinstance(thawed, ProcessBatch) else list(thawed)
                for b_item in blist:
                    b_item.meta["frozen_replay_only"] = True
                    b_item.meta["continuable"] = False
                hdr_out: dict[str, Any] = {
                    "schema": "mech_builder",
                    "backend": "mech_builder",
                    "kind": "mechanistic_builder",
                    "windows": len(blist),
                    "meta": mech_meta,
                }
                if mech_generators:
                    hdr_out["plant_generators"] = mech_generators
                return blist, hdr_out
            raise ValueError(f"Unrecognized pack format (missing __head__): {p}")

        head = json.loads(bytes(z["__head__"]).decode("utf-8"))
        pack_schema = head.get("schema")
        if pack_schema is not None and str(pack_schema) != PACK_SCHEMA:
            raise ValueError(f"Unsupported pack schema {pack_schema!r}; reader supports {PACK_SCHEMA!r}")
        supported_map_ver = "v1"
        known_family_ids: Optional[set[int]] = None
        try:
            pr_mod = importlib.import_module("hflash.plants.prior")
            supported_map_ver = str(getattr(pr_mod, "FAMILY_MAP_VERSION", "v1"))
            known_family_ids = set(int(v) for v in getattr(pr_mod, "LEGACY_FAMILY_ID_MAP", {}).values())
        except Exception:
            pass
        pack_map_ver = head.get("family_map_version")
        if pack_map_ver is not None and str(pack_map_ver) != supported_map_ver:
            raise ValueError(
                f"Unsupported pack family_map_version {pack_map_ver!r}; reader supports {supported_map_ver!r}"
            )
        batches: list[ProcessBatch] = []
        all_mech_names: list[str] = []
        for wh in head["w"]:
            for md in wh["mech_groups"]:
                for pname in md["plant_names"]:
                    if pname not in all_mech_names:
                        all_mech_names.append(pname)
        plant_generators: dict[str, Any] = head.get("plant_generators") or {}
        resolved_plants: dict[str, Plant] = {}
        if all_mech_names:
            from hflash.plants.registry import REGISTRY as _BUILTIN_REGISTRY, resolve_plants

            ext_keys = set(str(k) for k in plant_registry.keys()) if plant_registry is not None else set()
            reg_or_unknown = [
                pn for pn in all_mech_names if (pn in ext_keys) or (pn in _BUILTIN_REGISTRY) or (pn not in plant_generators)
            ]
            if reg_or_unknown or ext_keys:
                resolved_plants.update(
                    resolve_plants(
                        reg_or_unknown,
                        plant_registry=plant_registry,
                        include_contrib=include_contrib,
                        allow_override=allow_registry_override,
                    )
                )
            gen_needed = [pn for pn in all_mech_names if pn not in resolved_plants and pn in plant_generators]
            if gen_needed or (verify_fingerprint and plant_generators):
                from hflash.plants.compositional_mech import (
                    compositional_plant_fingerprint,
                    resolve_compositional_plant_from_descriptor,
                )

                for pname in gen_needed:
                    resolved_plants[pname] = resolve_compositional_plant_from_descriptor(
                        pname,
                        plant_generators[pname],
                        verify_fingerprint=verify_fingerprint,
                    )
                if verify_fingerprint:
                    for pname in all_mech_names:
                        if pname in plant_generators and pname not in gen_needed:
                            desc = plant_generators[pname]
                            exp_sha256 = desc.get("plant_fingerprint") if isinstance(desc, Mapping) else None
                            if not isinstance(exp_sha256, str) or len(exp_sha256.strip()) != 64:
                                raise ValueError(f"Malformed generator descriptor plant_fingerprint for {pname!r}")
                            got_sha256 = compositional_plant_fingerprint(resolved_plants[pname])
                            if got_sha256.lower() != exp_sha256.strip().lower():
                                raise ValueError(
                                    f"Compositional plant_fingerprint SHA-256 mismatch for {pname!r}: "
                                    f"pack has {exp_sha256}, resolved plant has {got_sha256}"
                                )

        for w_idx, wh in enumerate(head["w"]):
            pre = f"w{w_idx}"
            dt = _torch_dtype_from_name(wh["dtype"])
            P = _unpack_sparse_delta(z, f"{pre}/P", wh["P_desc"], dev)
            T = _unpack_sparse_delta(z, f"{pre}/T", wh["T_desc"], dev)
            lay = {q: (int(a), int(e), tuple(int(x) for x in s)) for q, (a, e, s) in wh["lay"].items()}
            tlay = {q: (int(a), int(e), tuple(int(x) for x in s)) for q, (a, e, s) in wh["tlay"].items()}

            seg_k = torch.from_numpy(z[f"{pre}/seg_k"]).to(dev)
            kinds = torch.from_numpy(z[f"{pre}/kinds"]).to(dev)
            ramp = torch.from_numpy(z[f"{pre}/ramp"]).to(dev)
            hold_k = torch.from_numpy(z[f"{pre}/hold_k"]).to(dev)
            k_first = torch.from_numpy(z[f"{pre}/k_first"]).to(dev)
            settled_k = torch.from_numpy(z[f"{pre}/settled_k"]).to(dev)
            tgt_ramp = torch.from_numpy(z[f"{pre}/tgt_ramp"]).to(dev) if wh["has_tgt_ramp"] else None
            row_perm = torch.from_numpy(z[f"{pre}/row_perm"]).to(dev) if wh["has_row_perm"] else None
            mv_perm = torch.from_numpy(z[f"{pre}/mv_perm"]).to(dev) if wh["has_mv_perm"] else None
            family_id = torch.from_numpy(z[f"{pre}/family_id"]).to(dev) if wh["has_family_id"] else None
            if family_id is not None and known_family_ids is not None:
                fid_vals = {int(x) for x in family_id.detach().cpu().tolist()}
                unknown_fids = sorted(fid_vals - known_family_ids)
                if unknown_fids:
                    raise ValueError(
                        f"Pack window {w_idx} contains unknown family_id(s) {unknown_fids} "
                        f"for family_map_version={supported_map_ver!r}"
                    )
            seed = (
                torch.from_numpy(z[f"{pre}/seed_tensor"]).to(dev)
                if wh["seed_int"] is None
                else int(wh["seed_int"])
            )
            c = {ck: torch.from_numpy(z[f"{pre}/c/{ck}"]).to(dev) for ck in wh["c_keys"]}
            start = {sk: torch.from_numpy(z[f"{pre}/start/{sk}"]).to(dev) for sk in wh["start_keys"]}

            faults: Optional[FaultSpec] = None
            if wh["has_faults"]:
                faults = FaultSpec(
                    **{
                        fk: torch.from_numpy(z[f"{pre}/faults/{fk}"]).to(dev)
                        for fk in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged")
                    }
                )

            cap: Optional[CapSpec] = None
            has_cap_w = bool(wh.get("has_cap", False))
            cap_keys_in_z = [f"{pre}/cap/{ck}" for ck in _CAP_SPEC_FIELDS if f"{pre}/cap/{ck}" in z.files]
            if has_cap_w or cap_keys_in_z:
                missing_cap = [ck for ck in _CAP_SPEC_FIELDS if f"{pre}/cap/{ck}" not in z.files]
                if missing_cap:
                    raise ValueError(f"Corrupt/incomplete CapSpec in pack window {w_idx}: missing {missing_cap}")
                n_w = int(wh["n"])
                nmv_w = int(wh["dims"][1])
                cap_tensors = {ck: torch.from_numpy(z[f"{pre}/cap/{ck}"]).to(dev) for ck in _CAP_SPEC_FIELDS}
                for ck in ("active", "expose_obs", "narrow_lim"):
                    if cap_tensors[ck].dtype != torch.bool:
                        raise ValueError(
                            f"CapSpec.{ck} dtype mismatch in pack window {w_idx}: "
                            f"got {cap_tensors[ck].dtype}, expected torch.bool"
                        )
                for ck in ("k0", "dur"):
                    if cap_tensors[ck].dtype not in (torch.int32, torch.int64):
                        raise ValueError(
                            f"CapSpec.{ck} dtype mismatch in pack window {w_idx}: "
                            f"got {cap_tensors[ck].dtype}, expected int32/int64"
                        )
                for ck in ("cap_lo", "cap_hi"):
                    if not cap_tensors[ck].is_floating_point():
                        raise ValueError(
                            f"CapSpec.{ck} dtype mismatch in pack window {w_idx}: "
                            f"got {cap_tensors[ck].dtype}, expected floating point"
                        )
                for ck in ("active", "k0", "dur", "cap_lo", "cap_hi"):
                    if tuple(cap_tensors[ck].shape) != (n_w, nmv_w):
                        raise ValueError(
                            f"CapSpec.{ck} shape mismatch in pack window {w_idx}: "
                            f"got {tuple(cap_tensors[ck].shape)}, expected {(n_w, nmv_w)}"
                        )
                for ck in ("expose_obs", "narrow_lim"):
                    if tuple(cap_tensors[ck].shape) != (n_w,):
                        raise ValueError(
                            f"CapSpec.{ck} shape mismatch in pack window {w_idx}: "
                            f"got {tuple(cap_tensors[ck].shape)}, expected {(n_w,)}"
                        )
                cap = CapSpec(**cap_tensors)

            mech_groups: list[MechGroupRuntime] = []
            for g_idx, md in enumerate(wh["mech_groups"]):
                gp = f"{pre}/mg{g_idx}"
                plants: list[Plant] = [resolved_plants[pname] for pname in md["plant_names"]]
                if verify_fingerprint:
                    fp = _table_fingerprint(plants)
                    if fp != md["table_sha1"]:
                        raise ValueError(
                            f"Compiled mechanistic table SHA-1 mismatch for {md['plant_names']}: "
                            f"expected {md['table_sha1']}, got {fp}"
                        )
                pid = torch.from_numpy(z[f"{gp}/pid"])
                pace = torch.from_numpy(z[f"{gp}/pace"])
                m = Mech(
                    plants,
                    pid=pid,
                    device=dev,
                    dtype=dt,
                    pace=pace,
                    more=int(md["more"]),
                    guard_mode=str(md["guard_mode"]),
                )
                idx_t = torch.from_numpy(z[f"{gp}/idx"]).to(dev)
                mech_groups.append(
                    MechGroupRuntime(
                        idx=idx_t,
                        ar=torch.arange(idx_t.numel(), dtype=torch.long, device=dev),
                        m=m,
                        din=torch.from_numpy(z[f"{gp}/din"]).to(dev),
                        chan=torch.from_numpy(z[f"{gp}/chan"]).to(dev),
                        wbase=torch.from_numpy(z[f"{gp}/wbase"]).to(dev),
                        wscale=torch.from_numpy(z[f"{gp}/wscale"]).to(dev),
                        rlo=torch.from_numpy(z[f"{gp}/rlo"]).to(dev),
                        rspan=torch.from_numpy(z[f"{gp}/rspan"]).to(dev),
                        orow=torch.from_numpy(z[f"{gp}/orow"]).to(dev),
                        P=torch.from_numpy(z[f"{gp}/P"]).to(dev),
                        x0=torch.from_numpy(z[f"{gp}/x0"]).to(dev),
                    )
                )

            w_meta = dict(wh["meta"])
            w_meta["frozen_replay_only"] = True
            w_meta["continuable"] = False
            if isinstance(w_meta.get("unit_plant_names"), list):
                w_meta["unit_plant_names"] = tuple(str(x) for x in w_meta["unit_plant_names"])
            for ukey in ("unit_row_names", "unit_mv_names", "unit_row_units", "unit_mv_units"):
                if isinstance(w_meta.get(ukey), list):
                    w_meta[ukey] = tuple(tuple(str(x) for x in row) for row in w_meta[ukey])
            if mech_groups:
                mb_dec = _try_mech_builder()
                if mb_dec is not None and hasattr(mb_dec, "_declared_cv_limits_from_mech_groups"):
                    dlo_w, dhi_w = mb_dec._declared_cv_limits_from_mech_groups(
                        int(wh["n"]), int(wh["dims"][0]), mech_groups, c, dev, dt
                    )
                    w_meta["declared_cv_lo"] = dlo_w
                    w_meta["declared_cv_hi"] = dhi_w
            if wh.get("has_phys_map"):
                w_meta["phys_map"] = {
                    pk: torch.from_numpy(z[f"{pre}/phys_map/{pk}"]).to(dev)
                    for pk in ("cv_offset", "cv_scale", "mv_offset", "mv_scale")
                }

            batch_obj = ProcessBatch(
                n=int(wh["n"]),
                dims=tuple(int(x) for x in wh["dims"]),  # type: ignore[arg-type]
                P=P,
                lay=lay,
                T=T,
                tlay=tlay,
                c=c,
                start=start,
                seg_k=seg_k,
                kinds=kinds,
                ramp=ramp,
                hold_k=hold_k,
                k_first=k_first,
                settled_k=settled_k,
                tgt_ramp=tgt_ramp,
                s0=int(wh["s0"]),
                dmax=int(wh["dmax"]),
                seed=seed,
                mech_groups=mech_groups,
                faults=faults,
                cap=cap,
                row_perm=row_perm,
                mv_perm=mv_perm,
                blind=bool(wh["blind"]),
                row_names=wh["row_names"],
                mv_names=wh["mv_names"],
                family_id=family_id,
                meta=w_meta,
            )

            has_wiring_w = bool(wh.get("has_wiring", False))
            wiring_meta_key = f"{pre}/wiring_meta_json"
            wiring_t_prefix = f"{pre}/wiring__"
            wiring_t_files = [k for k in z.files if k.startswith(wiring_t_prefix)]
            if has_wiring_w or (wiring_meta_key in z.files) or wiring_t_files:
                if wiring_meta_key not in z.files:
                    raise ValueError(
                        f"Corrupt/incomplete CompiledWiring in pack window {w_idx}: missing {wiring_meta_key}"
                    )
                w_meta_raw = json.loads(bytes(z[wiring_meta_key]).decode("utf-8"))
                req_tkeys = list(w_meta_raw.get("tensor_keys") or [])
                if not req_tkeys:
                    req_tkeys = [k[len(wiring_t_prefix) :] for k in sorted(wiring_t_files)]
                missing_wt = [tk for tk in req_tkeys if f"{wiring_t_prefix}{tk}" not in z.files]
                if missing_wt:
                    raise ValueError(
                        f"Corrupt/incomplete CompiledWiring in pack window {w_idx}: missing tensors {missing_wt}"
                    )
                from hflash.wiring import CompiledWiring

                w_pack_in = {
                    "schema": w_meta_raw.get("schema"),
                    "batch_size": w_meta_raw["batch_size"],
                    "nmv": w_meta_raw["nmv"],
                    "dtype": w_meta_raw.get("dtype", wh["dtype"]),
                    "tensors": {tk: z[f"{wiring_t_prefix}{tk}"] for tk in req_tkeys},
                    "meta": w_meta_raw["meta"],
                }
                compiled_w = CompiledWiring.from_pack_dict(w_pack_in, device=dev, dtype=dt)
                batch_obj = batch_obj.with_wiring(compiled_w)

            batches.append(batch_obj)
        return batches, head
