"""One-click exporter for the standalone `M3rcyzzz/Hflash` repository.

Usage:
    python scripts/export_hflash.py --out /tmp/Hflash --overwrite
    python scripts/export_hflash.py --out /tmp/Hflash --overwrite --build-wheel
"""
from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

_IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    "*.egg-info",
    ".pytest_cache",
    "node_modules",
    "*.tsbuildinfo",
)

STANDALONE_README = """# Hflash

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Hflash is a batched industrial process simulator and evaluation suite for multivariable control.

It compiles mechanistic differential-algebraic plants alongside procedural multivariable dynamics into a vectorized PyTorch runtime, paired with `AIOGym Bench` and a local studio.

## Install

```bash
python -m pip install torch
python -m pip install -e ".[test]"
```

## Usage

```python
import numpy as np
import hflash

env = hflash.make("FCCU-v1", units="physical", seed=42)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))
```

```bash
python -m hflash.studio
python -m hflash.bench check
```

## Documentation

- [Guide & Plant Registry](docs/hflash.md) ([中文](docs/hflash.zh-CN.md) · [日本語](docs/hflash.ja.md))
- [AIOGym Bench](docs/aiogym-bench.md) ([中文](docs/aiogym-bench.zh-CN.md) · [日本語](docs/aiogym-bench.ja.md))
- [Third-Party Notices](THIRD_PARTY_NOTICES.md) · [Citations](CITATIONS.bib)

Mirrored from [M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2). [MIT License](LICENSE).
"""

STANDALONE_README_ZH = """# Hflash

[English](README.md) | **简体中文** | [日本語](README.ja.md)

Hflash 是面向多变量工业过程控制的批量仿真与评测套件。

它将机理微分代数装置与程序化多变量过程统一编译为向量化 PyTorch 运行时，内置 `AIOGym Bench` 与本地工作台。

## 安装

```bash
python -m pip install torch
python -m pip install -e ".[test]"
```

## 使用

```python
import numpy as np
import hflash

env = hflash.make("FCCU-v1", units="physical", seed=42)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))
```

```bash
python -m hflash.studio
python -m hflash.bench check
```

## 文档

- [指南与装置目录](docs/hflash.zh-CN.md) ([English](docs/hflash.md) · [日本語](docs/hflash.ja.md))
- [AIOGym Bench](docs/aiogym-bench.zh-CN.md) ([English](docs/aiogym-bench.md) · [日本語](docs/aiogym-bench.ja.md))
- [第三方声明](THIRD_PARTY_NOTICES.md) · [引用](CITATIONS.bib)

同步自 [M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2)。[MIT License](LICENSE)。
"""

STANDALONE_README_JA = """# Hflash

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

Hflash は、多変数産業プロセス制御向けのバッチ並列シミュレータおよび評価スイートです。

第一原理に基づく微分代数プラント群と手続き型の多変数ダイナミクスを PyTorch ランタイムとして統合し、`AIOGym Bench` とローカルスタジオを備えています。

## インストール

```bash
python -m pip install torch
python -m pip install -e ".[test]"
```

## 使用例

```python
import numpy as np
import hflash

env = hflash.make("FCCU-v1", units="physical", seed=42)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))
```

```bash
python -m hflash.studio
python -m hflash.bench check
```

## ドキュメント

- [ガイド・プラント一覧](docs/hflash.ja.md) ([English](docs/hflash.md) · [中文](docs/hflash.zh-CN.md))
- [AIOGym Bench](docs/aiogym-bench.ja.md) ([English](docs/aiogym-bench.md) · [中文](docs/aiogym-bench.zh-CN.md))
- [サードパーティ表記](THIRD_PARTY_NOTICES.md) · [参考文献](CITATIONS.bib)

[M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2) より自動同期。[MIT License](LICENSE)。
"""

STANDALONE_GITIGNORE = """__pycache__/
*.py[cod]
*$py.class
build/
dist/
*.egg-info/
.pytest_cache/
.venv/
node_modules/
*.tsbuildinfo
.DS_Store
"""

STANDALONE_CI = """name: Hflash CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch:
    inputs:
      full_suite:
        description: "Run multi-minute slow stress tests in addition to fast CI suite"
        required: false
        default: false
        type: boolean

permissions:
  contents: read

concurrency:
  group: hflash-ci-${{ github.ref }}
  cancel-in-progress: true

env:
  OMP_NUM_THREADS: "1"
  MKL_NUM_THREADS: "1"
  OPENBLAS_NUM_THREADS: "1"
  NUMEXPR_NUM_THREADS: "1"
  VECLIB_MAXIMUM_THREADS: "1"
  TORCH_NUM_THREADS: "1"
  OMP_WAIT_POLICY: "PASSIVE"

jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 25
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.12"]
        shard: [1, 2, 3]

    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
      - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0  # v7.1.0
        with:
          python-version: ${{ matrix.python-version }}
          cache: "pip"
          cache-dependency-path: "pyproject.toml"
      - name: Install PyTorch CPU and hflash
        run: |
          python -m pip install --upgrade pip wheel setuptools
          python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
          python -m pip install -e ".[test]" pytest-xdist
      - name: Run 7-gate conformance check
        if: matrix.shard == 1
        run: python -m hflash.bench check
      - name: Run unit, integration, and example tests (shard ${{ matrix.shard }}/3)
        env:
          HFLASH_TEST_SHARD: "${{ matrix.shard }}/3"
        run: |
          # Query kernel CPU affinity directly instead of GNU `nproc`, which clamps to OMP_NUM_THREADS=1.
          NCPU=$(python -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 2))")
          WORKERS=$(( NCPU > 4 ? 4 : (NCPU < 1 ? 1 : NCPU) ))
          echo "Running shard ${HFLASH_TEST_SHARD} with OMP_NUM_THREADS=${OMP_NUM_THREADS} TORCH_NUM_THREADS=${TORCH_NUM_THREADS} across ${WORKERS} worker(s) (online_cpus=${NCPU})"
          if [ "${{ inputs.full_suite }}" = "true" ]; then
            pytest tests_hflash/ -n "${WORKERS}" --dist worksteal --durations=25 -q
          else
            pytest tests_hflash/ -m "not slow" -n "${WORKERS}" --dist worksteal --durations=25 -q
          fi
      - name: Build standalone wheel and verify hygiene
        if: matrix.shard == 1
        run: |
          python -c "from setuptools import build_meta; w = build_meta.build_wheel('dist'); print('Built:', w)"
          python -c "import glob, zipfile; w = glob.glob('dist/*.whl')[0]; names = zipfile.ZipFile(w).namelist(); assert not any(p == 'aio' or p.startswith('aio_') for n in names for p in n.split('/')); print('Wheel OK:', w, len(names), 'files')"
"""


_STANDALONE_PATH_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    # Core & contrib plant module mappings (both raw Markdown and BibTeX-escaped underscores)
    ("aio.sim.plants.PLANTS", "hflash.plants.core_suite.POOL_CORE"),
    ("aio.sim.plants.LARGE", "hflash.plants.core_suite.LARGE_CORE"),
    ("aio.sim.plants.HELDOUT", "hflash.plants.core_suite.HELDOUT_CORE"),
    ("aio/sim/plants_bldg.py", "hflash/plants/core_suite/bldg.py"),
    ("aio/sim/plants\\_bldg.py", "hflash/plants/core\\_suite/bldg.py"),
    ("aio/sim/plants_comp.py", "hflash/plants/core_suite/comp.py"),
    ("aio/sim/plants\\_comp.py", "hflash/plants/core\\_suite/comp.py"),
    ("aio/sim/plants_rsr.py", "hflash/plants/core_suite/rsr.py"),
    ("aio/sim/plants\\_rsr.py", "hflash/plants/core\\_suite/rsr.py"),
    ("aio/sim/plants_amm.py", "hflash/plants/core_suite/amm.py"),
    ("aio/sim/plants\\_amm.py", "hflash/plants/core\\_suite/amm.py"),
    ("aio/sim/plants_htr.py", "hflash/plants/core_suite/heater.py"),
    ("aio/sim/plants\\_htr.py", "hflash/plants/core\\_suite/heater.py"),
    ("aio/sim/plants_bsm.py", "hflash/plants/core_suite/bsm1.py"),
    ("aio/sim/plants\\_bsm.py", "hflash/plants/core\\_suite/bsm1.py"),
    ("aio/sim/plants_heldout.py", "hflash/plants/core_suite/heldout.py"),
    ("aio/sim/plants\\_heldout.py", "hflash/plants/core\\_suite/heldout.py"),
    ("aio/sim/plants_tep.py", "hflash/plants/contrib_suite/tep.py"),
    ("aio/sim/plants\\_tep.py", "hflash/plants/contrib\\_suite/tep.py"),
    ("aio/sim/plants_vam.py", "hflash/plants/contrib_suite/vam.py"),
    ("aio/sim/plants\\_vam.py", "hflash/plants/contrib\\_suite/vam.py"),
    ("aio/sim/plants_gaslib.py", "hflash/plants/contrib_suite/gaslib.py"),
    ("aio/sim/plants\\_gaslib.py", "hflash/plants/contrib\\_suite/gaslib.py"),
    ("aio/sim/plants_refrig.py", "hflash/plants/contrib_suite/refrig.py"),
    ("aio/sim/plants\\_refrig.py", "hflash/plants/contrib\\_suite/refrig.py"),
    ("aio/sim/plants_badgwell.py", "hflash/plants/contrib_suite/badgwell.py"),
    ("aio/sim/plants\\_badgwell.py", "hflash/plants/contrib\\_suite/badgwell.py"),
    ("aio/sim/plants.py", "hflash/plants/core_suite/plants.py"),
    ("aio/sim/plants*.py", "hflash/plants/"),
    ("aio/sim/flow.py", "hflash/engine/flow.py"),
    ("aio/sim/props.json", "hflash/engine/props.json"),
    ("`aio/sim/plants_gaslib.py` (and `hflash/plants/contrib_suite/gaslib.py`)", "`hflash/plants/contrib_suite/gaslib.py`"),
)


def _render_standalone_text(src_text: str) -> str:
    """Rewrite monorepo `aio/sim/` paths into standalone `hflash/` paths and strip dead offline validation paths."""
    txt = src_text
    # Deduplicate paired notice path before generic rewrite
    txt = txt.replace(
        "`aio/sim/plants_gaslib.py` (and `hflash/plants/contrib_suite/gaslib.py`)",
        "`hflash/plants/contrib_suite/gaslib.py`",
    )
    txt = txt.replace(
        "All provenance, version, and license statements below are verified directly against the repository sources (`aio/sim/plants*.py`, `aio/sim/props_fit.py`, `aio/sim/validate/`, `data/`).",
        "All provenance, version, and license statements below are verified directly against the standalone `hflash` package sources (`hflash/plants/core_suite/`, `hflash/plants/modern_suite/`, `hflash/plants/contrib_suite/`, `hflash/engine/props.json`, and [CITATIONS.bib](CITATIONS.bib)).",
    )
    for old, new in _STANDALONE_PATH_REPLACEMENTS:
        txt = txt.replace(old, new)
    # Rewrite remaining offline-only monorepo validation/fitting paths so zero dead `aio/sim/` paths remain
    txt = re.sub(r"python\s+-m\s+aio\.sim\.validate\.[A-Za-z0-9_.\s]+", "the upstream offline validation suite", txt)
    txt = re.sub(r"aio/sim/validate/data/[A-Za-z0-9_\\.\-]+", "offline validation archive (not bundled in hflash)", txt)
    txt = re.sub(r"aio/sim/validate/[A-Za-z0-9_\\.\-/]*", "offline validation scripts (not bundled in hflash)", txt)
    txt = re.sub(r"aio/sim/props(?:\\)?_fit\.py", "offline property-fitting scripts (not bundled in hflash)", txt)
    txt = re.sub(r"aio/sim/(?:lit|stats)\.py", "upstream diagnostic scripts (not bundled in hflash)", txt)
    txt = re.sub(r"aio/sim/[A-Za-z0-9_\\.\-*/]*", "hflash/plants/", txt)
    txt = re.sub(r"aio\.sim\.[A-Za-z0-9_.]+", "hflash.plants", txt)
    return txt


def _verify_export_hygiene(export_dir: Path) -> None:
    """Verify exported standalone `Hflash` repo has zero `aio` imports/paths and zero forbidden acronyms."""
    bad_word = "a" + "p" + "c"
    bad_rx = re.compile(bad_word, re.IGNORECASE)
    aio_path_rx = re.compile(r"(?:^|[^A-Za-z0-9_])aio(?:/sim|/hflash_adapter|\.sim|\.hflash_adapter)", re.IGNORECASE)

    # 1. All Python files across hflash/, examples/hflash/, tests_hflash/
    py_roots = (export_dir / "hflash", export_dir / "examples" / "hflash", export_dir / "tests_hflash")
    for root in py_roots:
        if not root.exists():
            continue
        for py_path in sorted(root.rglob("*.py")):
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "aio" or alias.name.startswith("aio."):
                            raise RuntimeError(f"Disallowed aio import in {py_path}: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "aio" or mod.startswith("aio."):
                        raise RuntimeError(f"Disallowed aio from-import in {py_path}: {mod}")
            if aio_path_rx.search(src):
                raise RuntimeError(f"Disallowed monorepo aio path reference in {py_path}")
            if bad_rx.search(src):
                raise RuntimeError(f"Disallowed legacy benchmark acronym in {py_path}")

    # 2. All standalone docs, notices, citations, tri-lingual READMEs, and pyproject.toml
    text_files = [
        export_dir / "README.md",
        export_dir / "README.zh-CN.md",
        export_dir / "README.ja.md",
        export_dir / "pyproject.toml",
        export_dir / "THIRD_PARTY_NOTICES.md",
        export_dir / "CITATIONS.bib",
    ]
    docs_dir = export_dir / "docs"
    if docs_dir.exists():
        text_files.extend(sorted(docs_dir.rglob("*.md")))
    doc_aio_rx = re.compile(r"(?:^|[^A-Za-z0-9_])aio(?:/|\.)", re.IGNORECASE)
    for dp in text_files:
        if not dp.exists():
            continue
        txt = dp.read_text(encoding="utf-8")
        if bad_rx.search(txt):
            raise RuntimeError(f"Disallowed legacy benchmark acronym in {dp}")
        if doc_aio_rx.search(txt):
            raise RuntimeError(f"Disallowed monorepo aio path/module reference in {dp}")


    # 3. Studio frontend source & pre-built static bundle hygiene
    static_index = export_dir / "hflash" / "studio" / "static" / "index.html"
    if not static_index.exists():
        raise RuntimeError(f"Missing pre-built Studio bundle: {static_index}")
    studio_src = export_dir / "studio" / "src"
    if studio_src.exists():
        for sp in sorted(studio_src.rglob("*")):
            if sp.is_file() and sp.suffix in (".ts", ".tsx", ".css", ".html"):
                stxt = sp.read_text(encoding="utf-8")
                if bad_rx.search(stxt):
                    raise RuntimeError(f"Disallowed legacy benchmark acronym in {sp}")
                if doc_aio_rx.search(stxt):
                    raise RuntimeError(f"Disallowed monorepo aio path/module reference in {sp}")


def export_hflash(
    out_dir: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
    overwrite: bool = False,
) -> Path:
    """Export a clean, self-contained `M3rcyzzz/Hflash` repository tree to `out_dir`."""
    dest = Path(out_dir).resolve()
    if dest == repo_root.resolve() or dest in repo_root.resolve().parents:
        raise ValueError(f"Destination must not contain the source repository: {dest}")
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Destination {dest} already exists (pass overwrite=True / --overwrite)")
        if (dest / ".git").exists() or Path(out_dir).is_symlink():
            raise ValueError(f"Refusing to replace a Git checkout or symlink: {out_dir}")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Core package, Studio frontend source, tests, examples
    shutil.copytree(repo_root / "hflash", dest / "hflash", ignore=_IGNORE_PATTERNS)
    if (repo_root / "studio").exists():
        shutil.copytree(repo_root / "studio", dest / "studio", ignore=_IGNORE_PATTERNS)
    shutil.copytree(repo_root / "tests_hflash", dest / "tests_hflash", ignore=_IGNORE_PATTERNS)
    if (repo_root / "examples" / "hflash").exists():
        shutil.copytree(repo_root / "examples" / "hflash", dest / "examples" / "hflash", ignore=_IGNORE_PATTERNS)

    # 2. Tri-lingual Documentation (EN / ZH / JA for hflash & AIOGym-Bench)
    docs_dest = dest / "docs"
    docs_dest.mkdir(parents=True, exist_ok=True)
    for doc_name in (
        "hflash.md",
        "hflash.zh-CN.md",
        "hflash.ja.md",
        "aiogym-bench.md",
        "aiogym-bench.zh-CN.md",
        "aiogym-bench.ja.md",
    ):
        src_doc = repo_root / "docs" / doc_name
        if src_doc.exists():
            shutil.copy2(src_doc, docs_dest / doc_name)

    # 3. Legal, notices, citations, standalone pyproject.toml
    shutil.copy2(repo_root / "LICENSE", dest / "LICENSE")
    for fname in ("THIRD_PARTY_NOTICES.md", "CITATIONS.bib"):
        src_txt = (repo_root / fname).read_text(encoding="utf-8")
        (dest / fname).write_text(_render_standalone_text(src_txt), encoding="utf-8")
    shutil.copy2(repo_root / "pyproject.hflash.toml", dest / "pyproject.toml")

    # 4. Standalone tri-lingual READMEs (EN default, ZH, JA), .gitignore, and GitHub Actions CI
    (dest / "README.md").write_text(STANDALONE_README.strip() + "\n", encoding="utf-8")
    (dest / "README.zh-CN.md").write_text(STANDALONE_README_ZH.strip() + "\n", encoding="utf-8")
    (dest / "README.ja.md").write_text(STANDALONE_README_JA.strip() + "\n", encoding="utf-8")
    (dest / ".gitignore").write_text(STANDALONE_GITIGNORE, encoding="utf-8")
    wf_dir = dest / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "ci.yml").write_text(STANDALONE_CI, encoding="utf-8")

    _verify_export_hygiene(dest)
    return dest


def build_standalone_wheel(export_dir: Path, wheel_dir: Optional[Path] = None) -> Path:
    """Build a PEP-517 wheel for the exported `hflash` repo using `setuptools.build_meta`."""
    wdir = (wheel_dir or (export_dir / "dist")).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    code = (
        "import sys; from setuptools import build_meta; "
        f"print(build_meta.build_wheel({str(wdir)!r}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(export_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    whl_name = proc.stdout.strip().splitlines()[-1].strip()
    return wdir / whl_name


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export standalone M3rcyzzz/Hflash repository.")
    ap.add_argument("--out", required=True, help="Target directory for standalone Hflash repository.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite target directory if it already exists.")
    ap.add_argument("--build-wheel", action="store_true", help="Also build a standalone wheel into <out>/dist/.")
    args = ap.parse_args(argv)

    dest = export_hflash(args.out, overwrite=args.overwrite)
    print(f"Exported standalone Hflash repository to: {dest}")
    if args.build_wheel:
        whl = build_standalone_wheel(dest)
        print(f"Built standalone wheel: {whl} ({whl.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
