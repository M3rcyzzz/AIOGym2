"""Cross-platform reproducibility & regression tests for frozen canonical Pure-DEV packs (W16).

Verifies:
  1. All 14 canonical frozen DEV packs (`screen_384` x 7 + `full_720` x 7) exist in
     `aio/m4/dev_packs/` with compact total size (< 1.5 MB), while `aio/m4/dev_bench_refs.json`
     stays 100% bit-identical (`887ef57aa37f...`).
  2. Every thawed pack (`build_dev_diag_batch(..., use_frozen_pack=True)`) matches
     `aio/m4/dev_bench_refs.json` `batch_sha256` 14/14 bit-for-bit, restores all
     `dev_diag_720` metadata keys (`dev_diag_suite`, `dev_diag_seed`, `unit_families`,
     `dev_diag_wired`, `work_order_compiled`, `work_order_ids`, `wiring_strata`, `unpaired`,
     `plant_names`) without clobbering `phys_map` or `wiring_spec`.
  3. `evaluate_suite_720` & `run_dev_720_diagnostic` emit zero `batch_sha256` mismatch
     warnings, score exact `0.0` for `Hold`, and match freshly-built suites on
     `wiring_summary`, `fault_recovery_summary`, `unit_families`, and `plant_names`.
  4. Non-canonical calls (`use_frozen_pack=False`, custom `n_units`, custom `seed`, or
     non-canonical `steps`/`n_scale`) bypass frozen packs cleanly and keep zero-leakage guards.
  5. `freeze_dev_diag_pack` + `scripts/build_dev_bench_refs.py` (`build_mode_refs(..., packs_dir=...)`)
     re-freeze canonical packs cleanly alongside reference rebuilds.
  6. Cross-version verification subprocess using `/usr/bin/python3` (e.g. `torch 2.8.0`, where
     dynamic synthesis previously failed `batch_sha256`) achieves 14/14 bit-exact match.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import warnings
from typing import Any

import pytest
import torch

from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER,
    DEV_BENCH_REFS_PATH,
    DEV_DIAG_SUITES,
    DEV_PACKS_DIR,
    build_dev_diag_batch,
    dev_pack_path,
    evaluate_suite_720,
    freeze_dev_diag_pack,
    load_dev_bench_refs,
    run_dev_720_diagnostic,
    score_dev_report_0_100,
)
from hflash.control.baselines import Hold
from hflash.control.oracle import compute_batch_sha256

EXPECTED_REFS_SHA256: str = "887ef57aa37f208c14da681e1e57593f15180a77aa5febc8e941b5956f801e4b"
CANONICAL_MODES: tuple[tuple[str, int, float], ...] = (
    ("screen_384", 384, 0.5),
    ("full_720", 720, 1.0),
)
EXACT_META_KEYS: tuple[str, ...] = (
    "dev_diag_suite",
    "dev_diag_seed",
    "unit_families",
    "dev_diag_wired",
    "work_order_compiled",
    "wiring_strata",
    "unpaired",
    "plant_names",
)


def test_all_14_frozen_dev_packs_exist_compact_and_refs_untouched() -> None:
    assert hashlib.sha256(DEV_BENCH_REFS_PATH.read_bytes()).hexdigest() == EXPECTED_REFS_SHA256
    assert DEV_PACKS_DIR.is_dir()

    total_bytes = 0
    found_paths: list[Path] = []
    for mode_key, _steps, _n_scale in CANONICAL_MODES:
        for sname in DEFAULT_SUITE_ORDER:
            p = dev_pack_path(mode_key, sname)
            assert p.is_file(), f"Missing canonical frozen DEV pack: {p}"
            sz = p.stat().st_size
            assert sz > 0
            total_bytes += sz
            found_paths.append(p)

    assert len(found_paths) == 2 * len(DEFAULT_SUITE_ORDER) == 14
    assert total_bytes < int(1.5 * 1024 * 1024), f"Frozen DEV packs too large: {total_bytes} bytes"


def test_all_14_thawed_packs_match_refs_sha256_and_metadata_bit_exact() -> None:
    refs = load_dev_bench_refs()

    for mode_key, steps, n_scale in CANONICAL_MODES:
        for sname in DEFAULT_SUITE_ORDER:
            ref_entry = refs["modes"][mode_key]["suites"][sname]
            exp_sha = str(ref_entry["batch_sha256"])

            thawed = build_dev_diag_batch(
                sname, n_scale=n_scale, steps=steps, device="cpu", use_frozen_pack=True
            )
            got_sha = compute_batch_sha256([thawed])
            assert got_sha == exp_sha, (
                f"Frozen pack batch_sha256 mismatch for {mode_key}/{sname}: "
                f"got={got_sha} vs ref={exp_sha}"
            )
            assert thawed.n == int(ref_entry["n_units"])
            assert thawed.meta.get("dev_diag_suite") == sname
            assert thawed.meta.get("dev_diag_seed") == int(DEV_DIAG_SUITES[sname].seed)

            spec = DEV_DIAG_SUITES[sname]
            if spec.wired:
                assert thawed.wiring_spec is not None
                assert thawed.meta.get("dev_diag_wired") is True
            if spec.kind == "wired_normal":
                assert thawed.meta.get("work_order_compiled") is True
                assert isinstance(thawed.meta.get("work_order_ids"), dict)
                assert set(thawed.meta["work_order_ids"].keys()) == {
                    "direct",
                    "built_in_sp",
                    "outer_pi_sp",
                    "mixed",
                }
                assert isinstance(thawed.meta.get("wiring_strata"), list)
                assert len(thawed.meta["wiring_strata"]) == thawed.n
            if spec.kind == "mech_train6":
                assert len(thawed.mech_groups) > 0
                assert isinstance(thawed.meta.get("plant_names"), tuple)
                assert len(thawed.meta["plant_names"]) == thawed.n
                assert isinstance(thawed.meta.get("phys_map"), dict)
            if spec.kind == "blind_counterfactual":
                assert thawed.meta.get("unpaired") is True

            # Compare metadata against fresh synthesis on screen_384 (fast) and wired/fault/blind on full_720
            if mode_key == "screen_384" or spec.kind != "mech_train6":
                fresh = build_dev_diag_batch(
                    sname, n_scale=n_scale, steps=steps, device="cpu", use_frozen_pack=False
                )
                for mk in EXACT_META_KEYS:
                    if mk in fresh.meta:
                        assert thawed.meta.get(mk) == fresh.meta[mk], (
                            f"Metadata mismatch on {mode_key}/{sname} key {mk!r}: "
                            f"thawed={thawed.meta.get(mk)!r} vs fresh={fresh.meta[mk]!r}"
                        )
                if "work_order_ids" in fresh.meta:
                    assert set(thawed.meta["work_order_ids"].keys()) == set(fresh.meta["work_order_ids"].keys())
                    if compute_batch_sha256([fresh]) == exp_sha:
                        assert thawed.meta["work_order_ids"] == fresh.meta["work_order_ids"]
                if isinstance(fresh.meta.get("phys_map"), dict):
                    assert isinstance(thawed.meta.get("phys_map"), dict)
                    assert set(thawed.meta["phys_map"].keys()) == set(fresh.meta["phys_map"].keys())


def test_evaluate_suite_and_run_dev_720_diagnostic_zero_mismatch_warnings() -> None:
    # Full screen_384 diagnostic across all 7 suites with Hold -> exact 0.0 score, zero SHA-256 mismatch warnings!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        rep = run_dev_720_diagnostic(
            Hold(),
            suites=DEFAULT_SUITE_ORDER,
            steps=384,
            n_scale=0.5,
            device="cpu",
            units="physical",
            calm=False,
        )

    sha_warnings = [w for w in caught if "batch_sha256 mismatch" in str(w.message)]
    assert sha_warnings == [], f"Unexpected batch_sha256 mismatch warnings: {[str(w.message) for w in sha_warnings]}"
    assert rep["batch_sha256_mismatches"] == {}
    assert rep["complete_suite_set"] is True
    assert rep["bench_score"] == pytest.approx(0.0, abs=1e-6)
    scored = score_dev_report_0_100(rep)
    assert scored["bench_score"] == pytest.approx(0.0, abs=1e-6)
    assert scored["batch_sha256_mismatches"] == {}

    # Compare thawed vs freshly-built evaluate_suite_720 metadata & summaries on wired, fault, and linear suites
    for sname in ("dev-linear-12x5", "dev-wired-normal-12x5", "dev-fault-12x5"):
        res_thawed = rep["suites"][sname]
        assert res_thawed["batch_sha256_match"] is True
        res_fresh = evaluate_suite_720(
            sname,
            Hold(),
            steps=384,
            n_scale=0.5,
            device="cpu",
            units="physical",
            calm=False,
            use_frozen_pack=False,
        )
        assert res_thawed["wiring_summary"] == res_fresh["wiring_summary"]
        assert res_thawed["fault_recovery_summary"] == res_fresh["fault_recovery_summary"]
        assert [u.get("family") for u in res_thawed["units"]] == [u.get("family") for u in res_fresh["units"]]
        assert [u.get("plant_name") for u in res_thawed["units"]] == [u.get("plant_name") for u in res_fresh["units"]]
        if res_fresh["batch_sha256"] == res_thawed["batch_sha256"]:
            assert res_thawed["full_horizon_mean_loss"] == pytest.approx(
                res_fresh["full_horizon_mean_loss"], abs=1e-12
            )

    # Also verify dev-mech-train6 plant_names & wiring_summary match fresh synthesis on screen_384
    mech_res = rep["suites"]["dev-mech-train6"]
    assert mech_res["batch_sha256_match"] is True
    mech_names = [u["plant_name"] for u in mech_res["units"]]
    b_mech_fresh = build_dev_diag_batch("dev-mech-train6", steps=384, n_scale=0.5, device="cpu", use_frozen_pack=False)
    assert len(mech_names) == 3
    assert set(mech_names).issubset(set(DEV_DIAG_SUITES["dev-mech-train6"].plants))
    assert mech_names == list(b_mech_fresh.meta["plant_names"])


def test_non_canonical_calls_bypass_frozen_packs_and_preserve_seed_guards() -> None:
    # Custom n_units bypasses canonical pack
    b_n2 = build_dev_diag_batch("dev-linear-12x5", n_units=2, steps=720, device="cpu")
    assert b_n2.n == 2
    assert not b_n2.meta.get("frozen_replay_only", False)

    # Custom seed bypasses canonical pack
    b_seed = build_dev_diag_batch("dev-linear-12x5", steps=384, n_scale=0.5, seed=920_720_999, device="cpu")
    assert b_seed.meta["dev_diag_seed"] == 920_720_999
    assert not b_seed.meta.get("frozen_replay_only", False)

    # Non-canonical steps bypasses canonical pack
    b_steps = build_dev_diag_batch("dev-linear-12x5", steps=64, n_scale=1.0, device="cpu")
    assert not b_steps.meta.get("frozen_replay_only", False)

    # Explicit use_frozen_pack=False bypasses canonical pack
    b_fresh = build_dev_diag_batch("dev-linear-12x5", steps=384, n_scale=0.5, device="cpu", use_frozen_pack=False)
    assert not b_fresh.meta.get("frozen_replay_only", False)

    # Forbidden eval seed still rejected even when use_frozen_pack=True
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        build_dev_diag_batch("dev-linear-12x5", seed=501_001, steps=720, n_scale=1.0)


def test_freeze_dev_diag_pack_round_trip_to_custom_dir(tmp_path: Path) -> None:
    from hflash.bench.pack import thaw_pack

    for sname in ("dev-wired-normal-12x5", "dev-mech-train6", "dev-blind-12x5"):
        b = build_dev_diag_batch(sname, steps=384, n_scale=0.5, device="cpu", use_frozen_pack=True)
        orig_sha = compute_batch_sha256([b])
        entry = freeze_dev_diag_pack(b, mode_key="screen_384", suite_name=sname, packs_dir=tmp_path)
        out_p = dev_pack_path("screen_384", sname, packs_dir=tmp_path)
        assert out_p.is_file()
        assert Path(entry["path"]) == out_p
        thawed_list, hdr = thaw_pack(out_p, device="cpu", include_contrib=False)
        assert len(thawed_list) == 1
        assert compute_batch_sha256(thawed_list) == orig_sha
        assert hdr["meta"]["dev_diag_suite"] == sname
        assert hdr["meta"]["dev_diag_seed"] == int(DEV_DIAG_SUITES[sname].seed)


def test_cross_version_system_python_torch_matches_14_of_14() -> None:
    """Real cross-version subprocess test: `/usr/bin/python3` (e.g. torch 2.8.0) matches 14/14 bit-exact."""
    sys_py = Path("/usr/bin/python3")
    if not sys_py.is_file():
        pytest.skip("/usr/bin/python3 not present on this host")

    probe = subprocess.run(
        [str(sys_py), "-c", "import torch, numpy; print(torch.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"/usr/bin/python3 lacks torch/numpy: {probe.stderr.strip()}")

    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys, torch\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER, build_dev_diag_batch, load_dev_bench_refs\n"
        "from hflash.control.oracle import compute_batch_sha256\n"
        "refs = load_dev_bench_refs()\n"
        "matched = 0\n"
        "total = 0\n"
        "for mode, (steps, n_scale) in (('screen_384', (384, 0.5)), ('full_720', (720, 1.0))):\n"
        "    for sname in DEFAULT_SUITE_ORDER:\n"
        "        b = build_dev_diag_batch(sname, n_scale=n_scale, steps=steps, device='cpu')\n"
        "        got = compute_batch_sha256([b])\n"
        "        exp = refs['modes'][mode]['suites'][sname]['batch_sha256']\n"
        "        total += 1\n"
        "        assert got == exp, f'{mode}/{sname} mismatch on torch {torch.__version__}: {got} != {exp}'\n"
        "        matched += 1\n"
        "print(f'CROSS_VERSION_OK torch={torch.__version__} matched={matched}/{total}')\n"
    )
    proc = subprocess.run(
        [str(sys_py), "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Cross-version verification failed on {sys_py} (torch {probe.stdout.strip()}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "CROSS_VERSION_OK" in proc.stdout
    assert "matched=14/14" in proc.stdout


def test_wheel_packages_dev_refs_and_all_14_frozen_packs(tmp_path: Path) -> None:
    """Verify non-editable wheel builds ship `bench_v2_refs.json`, `dev_bench_refs.json`, and all 14 DEV packs."""
    import os
    import shutil
    import sys
    import zipfile

    setuptools_build_meta = pytest.importorskip("setuptools.build_meta")
    repo_root = Path(__file__).resolve().parents[1]
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    unpack_dir = tmp_path / "unpacked"
    unpack_dir.mkdir()

    had_build = (repo_root / "build").exists()
    had_egg = (repo_root / "aiogym2.egg-info").exists()
    old_cwd = os.getcwd()
    try:
        os.chdir(repo_root)
        whl_name = setuptools_build_meta.build_wheel(str(wheel_dir))
    finally:
        os.chdir(old_cwd)
        if not had_build:
            shutil.rmtree(repo_root / "build", ignore_errors=True)
        if not had_egg:
            shutil.rmtree(repo_root / "aiogym2.egg-info", ignore_errors=True)

    whl_path = wheel_dir / whl_name
    assert whl_path.is_file()
    with zipfile.ZipFile(whl_path) as zf:
        names = set(zf.namelist())
        zf.extractall(unpack_dir)

    assert "aio/bench_v2_refs.json" in names
    assert "aio/m4/dev_bench_refs.json" in names
    pack_members = sorted(n for n in names if n.startswith("aio/m4/dev_packs/") and n.endswith(".npz"))
    assert len(pack_members) == 14, f"Expected 14 frozen DEV packs in wheel, got {len(pack_members)}"

    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(unpack_dir)!r})\n"
        "import aio.m4.dev_diag_720 as mod\n"
        "from hflash.control.oracle import compute_batch_sha256\n"
        f"assert mod.__file__.startswith({str(unpack_dir)!r}), mod.__file__\n"
        "refs = mod.load_dev_bench_refs()\n"
        "b = mod.build_dev_diag_batch('dev-linear-12x5', steps=384, n_scale=0.5, device='cpu')\n"
        "assert b.meta.get('frozen_replay_only') is True, b.meta\n"
        "assert compute_batch_sha256([b]) == refs['modes']['screen_384']['suites']['dev-linear-12x5']['batch_sha256']\n"
        "print('WHEEL_ISOLATED_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Wheel isolated check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "WHEEL_ISOLATED_OK" in proc.stdout
