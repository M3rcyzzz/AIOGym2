"""Standalone packaging, M3rcyzzz/Hflash export, isolated wheel execution, examples, and citation hygiene tests."""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import zipfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_hflash.py"


def _assert_ci_workflow_hardened(ci_text: str) -> None:
    """Guard against OpenMP spin-wait CPU starvation, GNU nproc clamping, and unsharded CI runs."""
    for needle in (
        'OMP_NUM_THREADS: "1"',
        'MKL_NUM_THREADS: "1"',
        'OPENBLAS_NUM_THREADS: "1"',
        'NUMEXPR_NUM_THREADS: "1"',
        'VECLIB_MAXIMUM_THREADS: "1"',
        'TORCH_NUM_THREADS: "1"',
        'OMP_WAIT_POLICY: "PASSIVE"',
        "timeout-minutes: 25",
        "shard: [1, 2, 3]",
        "HFLASH_TEST_SHARD:",
        "os.sched_getaffinity(0)",
        "pytest-xdist",
        "--dist worksteal",
        "--durations=25",
    ):
        assert needle in ci_text, f"Exported Hflash CI workflow missing required setting: {needle!r}"
    # GNU `nproc` without `--all` clamps to OMP_NUM_THREADS=1 and silently serializes xdist to -n 1.
    assert "$(nproc" not in ci_text, "Hflash CI must not rely on GNU nproc (clamped by OMP_NUM_THREADS=1)"
    bad_word = "a" + "p" + "c"
    assert re.search(bad_word, ci_text, re.IGNORECASE) is None, "Forbidden acronym leaked into Hflash CI workflow"


def test_hflash_conftest_sharding_exact_partition_and_thread_pinning(tmp_path: pathlib.Path):
    """Verify tests_hflash/conftest.py partitions tests disjointly/exhaustively and pins torch threads."""
    import importlib.util

    conftest_path = REPO_ROOT / "tests_hflash" / "conftest.py"
    assert conftest_path.exists(), f"Missing {conftest_path}"
    spec = importlib.util.spec_from_file_location("_hflash_conftest_check", conftest_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Exact disjoint & exhaustive partition across N in {1, 2, 3, 4} + path separator invariance
    sample_ids = [f"tests_hflash/test_mod_{i // 7}.py::test_case_{i}" for i in range(60)]
    for total in (1, 2, 3, 4):
        seen: list[str] = []
        for idx in range(1, total + 1):
            sel, desel = mod._partition_items_for_shard(sample_ids, idx, total)
            assert len(sel) + len(desel) == len(sample_ids)
            assert set(sel).isdisjoint(desel)
            seen.extend(sel)
        assert sorted(seen) == sorted(sample_ids), f"Shard partition mismatch for total={total}"

    for nid in sample_ids[:10]:
        assert mod._shard_for_nodeid(nid, 3) == mod._shard_for_nodeid(nid.replace("/", "\\"), 3)

    for bad in ("0/3", "4/3", "1/0", "bad", "1/2/3"):
        with pytest.raises(pytest.UsageError):
            mod._parse_shard_spec(bad)

    # 2. Subprocess check: conftest pins both intra-op and inter-op PyTorch threads to 1 under OMP_NUM_THREADS=1
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["OMP_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env.pop("HFLASH_TEST_SHARD", None)
    probe = (
        "import importlib.util, torch; "
        f"spec = importlib.util.spec_from_file_location('_cf', {str(conftest_path)!r}); "
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
        "res = m._configure_single_thread_torch(); "
        "assert res == (1, 1), f'Expected (1, 1), got {res}'; "
        "assert torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1; "
        "print('TORCH_THREADS_OK', res)"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(tmp_path), env=env, capture_output=True, text=True, check=True)
    assert "TORCH_THREADS_OK (1, 1)" in proc.stdout

    # 3. End-to-end pytest collection check across all 3 shards of test_modern_suite.py == exact unsharded set
    def _collect(shard_val: str | None) -> list[str]:
        e = dict(env)
        if shard_val is None:
            e.pop("HFLASH_TEST_SHARD", None)
        else:
            e["HFLASH_TEST_SHARD"] = shard_val
        p = subprocess.run(
            [sys.executable, "-m", "pytest", str(REPO_ROOT / "tests_hflash" / "test_modern_suite.py"), "--collect-only", "-q"],
            cwd=str(REPO_ROOT),
            env=e,
            capture_output=True,
            text=True,
            check=True,
        )
        return [line.strip() for line in p.stdout.splitlines() if "::" in line]

    full = _collect(None)
    assert len(full) >= 30
    sharded: list[str] = []
    for k in (1, 2, 3):
        part = _collect(f"{k}/3")
        assert len(part) > 0, f"Expected non-empty shard {k}/3"
        sharded.extend(part)
    assert len(sharded) == len(set(sharded))
    assert sorted(sharded) == sorted(full)

    # 4. Atomic nominal.json store leaves zero stray .tmp files
    from hflash.engine import flow

    orig_nom = flow.NOMINAL
    try:
        flow.NOMINAL = tmp_path / "nominal.json"
        flow._store("demo", {"sig": "abc", "x": [1.0]})
        assert flow._stored() == {"demo": {"sig": "abc", "x": [1.0]}}
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        flow.NOMINAL = orig_nom


def test_hflash_ci_workflow_prevents_omp_starvation():
    """Verify standalone Hflash CI pins single-threaded BLAS/OpenMP and bounded xdist parallelism."""
    if EXPORT_SCRIPT.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("_export_hflash_check", EXPORT_SCRIPT)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ci_text = str(mod.STANDALONE_CI)
    else:
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci_path.exists(), f"Missing standalone CI workflow: {ci_path}"
        ci_text = ci_path.read_text(encoding="utf-8")
    _assert_ci_workflow_hardened(ci_text)


def test_standalone_export_wheel_and_isolated_conform(tmp_path: pathlib.Path):
    if not EXPORT_SCRIPT.exists():
        pytest.skip("Running inside already-exported standalone Hflash repository")

    # 1. Export clean standalone repository via CLI
    export_dir = tmp_path / "Hflash"
    subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), "--out", str(export_dir), "--overwrite", "--build-wheel"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    # Verify required standalone repository structure
    for rel in (
        "hflash/__init__.py",
        "hflash/engine/props.json",
        "hflash/engine/nominal.json",
        "hflash/studio/server.py",
        "hflash/studio/static/index.html",
        "studio/package.json",
        "tests_hflash/conftest.py",
        "tests_hflash/test_end_to_end_suites.py",
        "tests_hflash/test_studio.py",
        "examples/hflash/01_single_plant.py",
        "examples/hflash/02_blackbox_rl_rollout.py",
        "examples/hflash/03_vec_env_curriculum.py",
        "examples/hflash/04_aiogym_bench_eval.py",
        "docs/hflash.md",
        "docs/hflash.zh-CN.md",
        "docs/hflash.ja.md",
        "docs/aiogym-bench.md",
        "docs/aiogym-bench.zh-CN.md",
        "docs/aiogym-bench.ja.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "CITATIONS.bib",
        "README.md",
        "README.zh-CN.md",
        "README.ja.md",
        "pyproject.toml",
        ".github/workflows/ci.yml",
    ):
        assert (export_dir / rel).exists(), f"Missing exported file: {rel}"

    # Verify exported notices, citations & tri-lingual docs have zero dead monorepo paths and zero forbidden acronym
    bad_word = "a" + "p" + "c"
    for rel in (
        "THIRD_PARTY_NOTICES.md",
        "CITATIONS.bib",
        "docs/hflash.md",
        "docs/hflash.zh-CN.md",
        "docs/hflash.ja.md",
        "docs/aiogym-bench.md",
        "docs/aiogym-bench.zh-CN.md",
        "docs/aiogym-bench.ja.md",
        "README.md",
        "README.zh-CN.md",
        "README.ja.md",
    ):
        txt = (export_dir / rel).read_text(encoding="utf-8")
        assert re.search(bad_word, txt, re.IGNORECASE) is None, f"Forbidden acronym leaked into exported {rel}"
        assert re.search(r"(?:^|[^A-Za-z0-9_])aio(?:/|\.)", txt, re.IGNORECASE) is None, (
            f"Monorepo path/module leaked into exported {rel}"
        )
    _assert_ci_workflow_hardened((export_dir / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "hflash/plants/contrib_suite/gaslib.py" in (export_dir / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert not (export_dir / "hflash" / "plants" / "modern_suite" / "CITATIONS_MODERN.bib").exists()

    # 2. Verify built wheel hygiene: zero `aio` files, includes engine JSONs, size < 1024 KB (1 MB; raised from 750 KB after #566 added hflash/wiring.py & hflash/wiring_acceptance.py)
    wheels = sorted((export_dir / "dist").glob("hflash-*.whl"))
    assert len(wheels) == 1, f"Expected 1 hflash wheel, found {wheels}"
    whl_path = wheels[0]
    whl_size = whl_path.stat().st_size
    assert whl_size < 1024 * 1024, f"Standalone hflash wheel too large: {whl_size / 1024:.1f} KB (>= 1024 KB)"

    with zipfile.ZipFile(whl_path) as zf:
        names = zf.namelist()
    assert "hflash/__init__.py" in names
    assert "hflash/engine/props.json" in names
    assert "hflash/engine/nominal.json" in names
    assert "hflash/studio/static/index.html" in names
    assert any(n.startswith("hflash/studio/static/assets/") and n.endswith(".js") for n in names)
    assert any(n.startswith("hflash/studio/static/assets/") and n.endswith(".css") for n in names)
    aio_hits = [n for n in names if any(part == "aio" or part.startswith("aio_") for part in n.split("/"))]
    assert not aio_hits, f"Found unexpected aio files inside standalone wheel: {aio_hits}"

    # 3. Extract wheel to an isolated site dir and run hflash.conform() with AIOGym2 & aio completely shielded
    iso_site = tmp_path / "isolated_site"
    iso_site.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(whl_path) as zf:
        zf.extractall(iso_site)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(iso_site)
    # Remove any accidental repo path env vars
    env.pop("PYTHONSTARTUP", None)

    probe_code = (
        "import pathlib, sys\n"
        f"repo = pathlib.Path({str(REPO_ROOT.resolve())!r}).resolve()\n"
        "def _is_repo(p):\n"
        "    try:\n"
        "        return pathlib.Path(p or '.').resolve() == repo\n"
        "    except Exception:\n"
        "        return False\n"
        "sys.path[:] = [p for p in sys.path if not _is_repo(p)]\n"
        "sys.meta_path[:] = [\n"
        "    f for f in sys.meta_path\n"
        "    if 'aiogym2' not in (getattr(f, '__module__', '') or '').lower()\n"
        "    and 'aiogym2' not in repr(f).lower()\n"
        "]\n"
        "for k in [m for m in list(sys.modules) if m in ('aio', 'hflash') or m.startswith(('aio.', 'hflash.'))]:\n"
        "    sys.modules.pop(k, None)\n"
        "try:\n"
        "    import aio\n"
        "    raise AssertionError(f'aio should NOT be importable in isolated env, got {aio.__file__}')\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "import hflash\n"
        f"iso = pathlib.Path({str(iso_site)!r}).resolve()\n"
        "hf_path = pathlib.Path(hflash.__file__).resolve()\n"
        "assert iso in hf_path.parents, f'hflash imported from wrong location: {hf_path}'\n"
        "gates = hflash.conform(steps=16)\n"
        "assert len(gates) == 7, f'expected 7 gates, got {len(gates)}'\n"
        "failed = [(g.name, g.detail) for g in gates if not g.passed]\n"
        "assert not failed, f'Conformance gates failed in isolated wheel env: {failed}'\n"
        "print('ISOLATED_CONFORM_OK', len(gates))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ISOLATED_CONFORM_OK 7" in proc.stdout


@pytest.mark.parametrize(
    "script_name",
    [
        "01_single_plant.py",
        "02_blackbox_rl_rollout.py",
        "03_vec_env_curriculum.py",
        "04_aiogym_bench_eval.py",
    ],
)
def test_hflash_examples_run_cleanly(script_name: str):
    script = REPO_ROOT / "examples" / "hflash" / script_name
    assert script.exists(), f"Missing example script: {script}"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip(), f"Example {script_name} produced empty stdout"
    if script_name == "04_aiogym_bench_eval.py":
        scores = {}
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) == 6 and parts[0] in ("Hold", "Static-MPC", "Adaptive-MPC", "Oracle-Anchor"):
                scores[parts[0]] = float(parts[1])
        assert set(scores) == {"Hold", "Static-MPC", "Adaptive-MPC", "Oracle-Anchor"}, proc.stdout
        assert abs(scores["Hold"] - 0.0) < 1e-6, scores
        assert abs(scores["Oracle-Anchor"] - 100.0) < 1e-6, scores
        assert scores["Static-MPC"] > 50.0, scores


def test_citations_merged_without_duplicates_and_docs_clean():
    bib_text = (REPO_ROOT / "CITATIONS.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\{([^,\s]+)", bib_text)
    assert len(keys) == len(set(keys)), f"Duplicate BibTeX keys in CITATIONS.bib: {[k for k in keys if keys.count(k) > 1]}"

    # Redundant package-local CITATIONS_MODERN.bib must stay removed (all keys live in root CITATIONS.bib)
    modern_bib = REPO_ROOT / "hflash" / "plants" / "modern_suite" / "CITATIONS_MODERN.bib"
    assert not modern_bib.exists(), "Redundant hflash/plants/modern_suite/CITATIONS_MODERN.bib should be removed"

    # Every modern_suite citation key must resolve in root CITATIONS.bib
    from hflash.plants.modern_suite import MODERN_META

    key_set = set(keys)
    for name, meta in MODERN_META.items():
        for ck in meta["citations"]:
            assert ck in key_set, f"Modern suite citation {name}:{ck!r} missing from root CITATIONS.bib"

    # Strictly forbid legacy 3-letter acronym in hflash docs, THIRD_PARTY_NOTICES, and standalone pyproject
    bad_word = "a" + "p" + "c"
    pyproj_rel = "pyproject.hflash.toml" if EXPORT_SCRIPT.exists() else "pyproject.toml"
    for rel in (
        "docs/aiogym-bench.md",
        "docs/aiogym-bench.zh-CN.md",
        "docs/aiogym-bench.ja.md",
        "docs/hflash.md",
        "docs/hflash.zh-CN.md",
        "docs/hflash.ja.md",
        "THIRD_PARTY_NOTICES.md",
        pyproj_rel,
    ):
        p = REPO_ROOT / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            m = re.search(bad_word, txt, re.IGNORECASE)
            assert m is None, f"Forbidden term in {rel}: {txt[max(0, m.start() - 20) : m.end() + 20]!r}"
