"""Regression & cross-platform canonicalization tests for Issue #872 (W40).

Verifies:
  1. `hflash.engine.expr` canonical float/array/table hashing helpers:
     - `-0.0` vs `+0.0`, `NaN`, `+inf`, `-inf` normalization,
     - Power-of-two carry boundaries (`0.5` vs `0.5 - 5.55e-16`, `1.0 ± 1e-15`, `100.0 ± 1.14e-13`),
     - Exact macOS ARM64 vs Linux x86_64 drift magnitudes observed in `vam` (`3.75e-16`),
       `btcol` (`2.49e-15` on `1.87e5` and `1.17e7`), and `bsm1` (`2.20e-14` Newton steady state),
     - Tiny constant preservation (`1e-30` / `1e-12` distinct from `0.0`),
     - Endianness, int-width (`int32`/`int64`/`>i8`/`<i8`), shape, and kind framing.
  2. Perturbation invariance (`1e-15` / `1e-14` drift -> IDENTICAL fingerprint) vs strict
     tamper detection (`1e-6` / `1e-8` parameter, table constant, or equation change -> DIFFERENT
     fingerprint) across `plant_fingerprint`, `_live_plant_fingerprint`, `_table_fingerprint`,
     and `compositional_plant_fingerprint`.
  3. `thaw_pack(..., verify_fingerprint=True|False)` fail-closed default and opt-out audit path
     across BOTH `mech_builder` (`use_mech_builder=True`) and `pack_v1` (`use_mech_builder=False`)
     backends (including compositional generator descriptors).
  4. Roundtrip freeze/thaw & consistency on `bsm1`, `btcol`, `vam`, and tracked `dev-mech-train6`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from aio.m4.dev_diag_720 import build_dev_diag_batch, load_dev_bench_refs
from hflash.bench.pack import _table_fingerprint, freeze_pack, thaw_pack
from hflash.control.oracle import compute_batch_sha256
from hflash.core.step import reset, step
from hflash.engine.expr import (
    FINGERPRINT_MANTISSA_BITS,
    canonical_float_pair,
    canonical_float_str,
    canonicalize_fingerprint_meta,
    exp,
    log,
    sqrt,
    update_hash_canonical_array,
)
from hflash.engine.solver import Plant
from hflash.plants.compositional_mech import (
    build_compositional_plant,
    compositional_plant_fingerprint,
)
from hflash.plants.mech_builder import (
    _compute_plant_fingerprint,
    build_mech,
    plant_fingerprint,
)
from hflash.plants.registry import REGISTRY
from hflash.work_order import _live_plant_fingerprint


def _hash_array(arr: np.ndarray) -> str:
    h = hashlib.sha1()
    update_hash_canonical_array(h, arr)
    return h.hexdigest()


def _make_toy_plant(
    *,
    k_gain: float = 1.234567890123456,
    c_bias: float = 0.5,
    nom_w: float = 6399.324876479363,
    scale_x: float = 187053.05744753362,
    band_y: float = 0.5,
    dt: float = 60.0,
    extra_term: float = 0.0,
) -> Plant:
    p = Plant("toy_w40", dt=dt, time_unit=60.0, substeps=2)
    u = p.mv("u", 0.0, 10000.0, 100.0, nom_w)
    d = p.load("d", 1.0, 0.5, 1.5, measured=True)
    k = p.param("k", k_gain, 0.5 * k_gain, 1.5 * k_gain)
    x = p.state("x", 10.0, lo=0.0, hi=1e6, scale=scale_x)
    rhs = -k * x + c_bias * u + 0.026303662440294244 * exp(-0.01850479871341867 * d) + log(x + 1.0) + sqrt(x + 1.0)
    if extra_term != 0.0:
        rhs = rhs + extra_term * x * x
    p.der(x, rhs)
    p.out("y", x, range=(0.0, 100.0), band=band_y, track=True, target=(5.0, 15.0))
    return p


def test_canonical_float_and_array_primitives() -> None:
    assert FINGERPRINT_MANTISSA_BITS == 34

    # Signed zero normalization
    assert canonical_float_pair(0.0) == (0, 0)
    assert canonical_float_pair(-0.0) == (0, 0)
    assert canonical_float_str(0.0) == canonical_float_str(-0.0) == "f:0p0"
    assert _hash_array(np.array([0.0], dtype=np.float64)) == _hash_array(np.array([-0.0], dtype=np.float64))

    # Non-finite sentinels are distinct and JSON-safe (allow_nan=False)
    tags = {
        canonical_float_str(float("nan")),
        canonical_float_str(float("inf")),
        canonical_float_str(float("-inf")),
        canonical_float_str(0.0),
    }
    assert tags == {"f:nan", "f:+inf", "f:-inf", "f:0p0"}
    encoded = json.dumps(
        canonicalize_fingerprint_meta({"a": float("nan"), "b": float("inf"), "c": float("-inf"), "z": -0.0}),
        sort_keys=True,
        allow_nan=False,
    )
    assert "f:nan" in encoded and "f:+inf" in encoded and "f:-inf" in encoded and "f:0p0" in encoded

    # Exact cross-platform macOS ARM64 vs Linux x86_64 pairs observed in bsm1, btcol, vam
    cross_arch_pairs = [
        (0.5, 0.49999999999999944),                      # btcol ys.band (power-of-two carry!)
        (0.5, 0.5000000000000006),                       # btcol ys.band
        (100.0, 99.99999999999989),                      # btcol ys.range
        (100.0, 100.00000000000011),                     # btcol ys.range
        (1.0, 1.0 - 1e-15),                              # power-of-two carry at 1.0
        (1.0, 1.0 + 1e-15),                              # 1-ULP above 1.0
        (-1.0, -1.0 + 1e-15),                            # negative power-of-two carry
        (-1.0, -1.0 - 1e-15),
        (264.1123893341777, 264.1123893341806),          # bsm1 ws[0].nom (rel 1.1e-14)
        (6399.324876479363, 6399.324876479504),          # bsm1 xs[144].scale (rel 2.2e-14)
        (187053.05744753362, 187053.05744753315),        # btcol tab.ops (rel 2.5e-15)
        (11690816.09047085, 11690816.090470849),         # btcol ys.range (abs 1.9e-9, rel 1.6e-16)
        (0.026303662440294244, 0.026303662440294237),    # vam tab.ops f (rel 2.6e-16)
        (-0.01850479871341867, -0.018504798713418664),   # vam tab.ops fj (rel 3.75e-16)
    ]
    for a, b in cross_arch_pairs:
        assert canonical_float_pair(a) == canonical_float_pair(b), f"Scalar mismatch: {a!r} vs {b!r}"
        assert _hash_array(np.array([a], dtype=np.float64)) == _hash_array(np.array([b], dtype=np.float64)), (
            f"Array mismatch: {a!r} vs {b!r}"
        )

    # Tiny physics constants (e.g. TINY=1e-30, sqrt eps=1e-12) remain strictly distinct from 0.0
    assert canonical_float_pair(1e-30) != canonical_float_pair(0.0)
    assert canonical_float_pair(1e-12) != canonical_float_pair(0.0)
    assert _hash_array(np.array([1e-30])) != _hash_array(np.array([0.0]))

    # Genuine perturbations (>= 1e-8, 1e-6) strictly diverge
    for base in (0.5, 1.0, 100.0, 6399.324876479363, 187053.05744753362, -0.01850479871341867):
        for rel_eps in (1e-8, 1e-6):
            pert = base * (1.0 + rel_eps)
            assert canonical_float_pair(base) != canonical_float_pair(pert)
            assert _hash_array(np.array([base])) != _hash_array(np.array([pert]))

    # Endianness and int-width invariance + shape & kind framing
    assert _hash_array(np.array([1, -2, 3], dtype=np.int32)) == _hash_array(np.array([1, -2, 3], dtype=">i8"))
    assert _hash_array(np.array([1, -2, 3], dtype="<i8")) == _hash_array(np.array([1, -2, 3], dtype=">i4"))
    assert _hash_array(np.array([1.5, -2.25], dtype=np.float32)) == _hash_array(np.array([1.5, -2.25], dtype=">f8"))
    assert _hash_array(np.zeros((2, 3), dtype=np.float64)) != _hash_array(np.zeros((3, 2), dtype=np.float64))
    assert _hash_array(np.array([1, 0], dtype=np.int64)) != _hash_array(np.array([1, 0], dtype=np.bool_))
    assert _hash_array(np.array([1, 0], dtype=np.int64)) != _hash_array(np.array([1.0, 0.0], dtype=np.float64))


def test_plant_fingerprint_ulp_invariance_and_tamper_detection() -> None:
    p_base = _make_toy_plant()
    fp_base = plant_fingerprint(p_base)
    assert fp_base == _live_plant_fingerprint(p_base)
    tfp_base = _table_fingerprint([p_base])

    # 1. 1-ULP..1e-14 perturbations in BOTH metadata and compiled table constants -> IDENTICAL fingerprint!
    p_drift = _make_toy_plant(
        k_gain=1.234567890123456 * (1.0 + 1e-15),
        c_bias=0.5 - 5.551115123125783e-16,
        nom_w=6399.324876479504,       # +2.2e-14 rel (exact bsm1 drift)
        scale_x=187053.05744753315,    # -2.5e-15 rel (exact btcol drift)
        band_y=0.49999999999999944,    # -1.1e-15 rel (exact btcol carry drift)
        dt=60.0 * (1.0 + 1e-15),
    )
    assert plant_fingerprint(p_drift) == fp_base
    assert _live_plant_fingerprint(p_drift) == fp_base
    assert _table_fingerprint([p_drift]) == tfp_base

    # Also test direct 1e-15 in-place perturbation on compiled tab.ops float64 arrays
    p_tab_ulp = _make_toy_plant()
    for kind in ("f", "fj", "y"):
        tab = p_tab_ulp.table(kind)
        for op_key, arrs in tab.ops.items():
            for arr in arrs:
                if np.issubdtype(arr.dtype, np.floating):
                    nz = arr != 0.0
                    arr[nz] = arr[nz] * (1.0 + 1e-15)
    assert _compute_plant_fingerprint(p_tab_ulp) == fp_base
    assert _live_plant_fingerprint(p_tab_ulp) == fp_base
    assert _table_fingerprint([p_tab_ulp]) == tfp_base

    # 2. Genuine parameter / constant / equation / index changes (1e-6) -> STRICTLY DIFFERENT!
    tampered_variants = [
        ("k_gain_1e-6", _make_toy_plant(k_gain=1.234567890123456 * (1.0 + 1e-6))),
        ("c_bias_1e-6", _make_toy_plant(c_bias=0.5 + 1e-6)),
        ("nom_w_1e-6", _make_toy_plant(nom_w=6399.324876479363 * (1.0 + 1e-6))),
        ("scale_x_1e-6", _make_toy_plant(scale_x=187053.05744753362 * (1.0 + 1e-6))),
        ("band_y_1e-6", _make_toy_plant(band_y=0.5 + 1e-6)),
        ("dt_1e-6", _make_toy_plant(dt=60.0 * (1.0 + 1e-6))),
        ("equation_change", _make_toy_plant(extra_term=1e-4)),
    ]
    for label, p_bad in tampered_variants:
        assert plant_fingerprint(p_bad) != fp_base, f"Tamper missed by plant_fingerprint: {label}"
        assert _live_plant_fingerprint(p_bad) != fp_base, f"Tamper missed by _live_plant_fingerprint: {label}"

    # Direct 1e-6 mutation in compiled tab.ops float64 array -> caught by BOTH plant_fingerprint & _table_fingerprint
    p_tab_bad = _make_toy_plant()
    tab_f = p_tab_bad.table("f")
    mutated = False
    for arrs in tab_f.ops.values():
        for arr in arrs:
            if np.issubdtype(arr.dtype, np.floating) and (arr != 0.0).any():
                idx = tuple(int(x[0]) for x in np.nonzero(arr != 0.0))
                arr[idx] = arr[idx] * (1.0 + 1e-6)
                mutated = True
                break
        if mutated:
            break
    assert mutated
    assert _compute_plant_fingerprint(p_tab_bad) != fp_base
    assert _table_fingerprint([p_tab_bad]) != tfp_base

    # Compositional plant SHA-256 fingerprint: 1e-15 table drift invariant, 1e-6 table change caught!
    cp = build_compositional_plant("thermal", n_zones=3, topology="line")
    cfp0 = compositional_plant_fingerprint(cp)
    cp_ulp = copy.deepcopy(cp)
    for kind in ("f", "fj", "y"):
        t = cp_ulp.table(kind)
        for arrs in t.ops.values():
            for arr in arrs:
                if np.issubdtype(arr.dtype, np.floating):
                    nz = arr != 0.0
                    arr[nz] = arr[nz] * (1.0 + 1e-15)
    assert compositional_plant_fingerprint(cp_ulp) == cfp0

    cp_bad = copy.deepcopy(cp)
    t_f = cp_bad.table("f")
    for arrs in t_f.ops.values():
        for arr in arrs:
            if np.issubdtype(arr.dtype, np.floating) and (arr != 0.0).any():
                nz_idx = tuple(int(x[0]) for x in np.nonzero(arr != 0.0))
                arr[nz_idx] = arr[nz_idx] * (1.0 + 1e-6)
                break
        else:
            continue
        break
    assert compositional_plant_fingerprint(cp_bad) != cfp0


@pytest.mark.parametrize("use_mech_builder", [True, False])
def test_thaw_pack_verify_fingerprint_default_fail_closed_and_opt_out(
    tmp_path: Path, use_mech_builder: bool
) -> None:
    b = build_mech(2, seed=4040, plants=("qtank", "vdv"), dims="12x5", nseg=2, device="cpu")
    pack_p = tmp_path / f"mech_{'mb' if use_mech_builder else 'pv1'}.npz"
    freeze_pack([b], pack_p, suite_name="w40-test", use_mech_builder=use_mech_builder)

    # Clean thaw succeeds with default verify_fingerprint=True
    thawed_ok, _ = thaw_pack(pack_p, device="cpu")
    assert compute_batch_sha256(thawed_ok) == compute_batch_sha256([b])

    # Tamper stored fingerprint inside archive
    bad_p = tmp_path / f"mech_bad_{'mb' if use_mech_builder else 'pv1'}.npz"
    with np.load(pack_p, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if use_mech_builder:
        hdr = json.loads(data["__header__"].tobytes().decode("utf-8"))
        first_p = next(iter(hdr["plant_fingerprints"]))
        hdr["plant_fingerprints"][first_p] = "0" * 40
        data["__header__"] = np.frombuffer(json.dumps(hdr, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    else:
        head = json.loads(bytes(data["__head__"]).decode("utf-8"))
        head["w"][0]["mech_groups"][0]["table_sha1"] = "0" * 40
        data["__head__"] = np.frombuffer(json.dumps(head, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(bad_p, **data)

    # Default verify_fingerprint=True MUST reject tampered fingerprint loudly
    with pytest.raises(ValueError, match="SHA-1 mismatch"):
        thaw_pack(bad_p, device="cpu")

    # Explicit verify_fingerprint=False allows loading & reproduces identical rollout
    thawed_opt, _ = thaw_pack(bad_p, device="cpu", verify_fingerprint=False)
    st0, st1 = reset(b), reset(thawed_opt[0])
    act = torch.zeros(b.n, b.nmv, dtype=b.dtype)
    for k in range(4):
        st0, out0 = step(b, st0, act, k)
        st1, out1 = step(thawed_opt[0], st1, act, k)
        assert torch.equal(st0.y, st1.y) and torch.equal(out0.loss, out1.loss)


def test_bsm1_btcol_vam_roundtrip_and_tracked_dev_mech_packs(tmp_path: Path) -> None:
    # Verify the 3 plants that previously failed cross-platform parity round-trip cleanly
    for pname in ("bsm1", "btcol", "vam"):
        p_obj = REGISTRY[pname].builder()
        fp = plant_fingerprint(p_obj)
        assert len(fp) == 40
        assert fp == _live_plant_fingerprint(p_obj)
        assert len(_table_fingerprint([p_obj])) == 40

    # Roundtrip freeze/thaw containing bsm1 + btcol under both backends
    b = build_mech(2, seed=8720, plants=("bsm1", "btcol"), dims="12x5", nseg=2, device="cpu")
    for use_mb in (True, False):
        pk = tmp_path / f"bsm1_btcol_{'mb' if use_mb else 'pv1'}.npz"
        freeze_pack([b], pk, suite_name="w40-bsm1-btcol", use_mech_builder=use_mb)
        th, _ = thaw_pack(pk, device="cpu", verify_fingerprint=True)
        assert compute_batch_sha256(th) == compute_batch_sha256([b])

    # Tracked dev-mech-train6.npz packs match dev_bench_refs.json bit-for-bit
    refs = load_dev_bench_refs()
    for mode_key, steps, n_scale in (("screen_384", 384, 0.5), ("full_720", 720, 1.0)):
        b_dev = build_dev_diag_batch("dev-mech-train6", steps=steps, n_scale=n_scale, device="cpu", use_frozen_pack=True)
        exp_sha = refs["modes"][mode_key]["suites"]["dev-mech-train6"]["batch_sha256"]
        assert compute_batch_sha256([b_dev]) == exp_sha
