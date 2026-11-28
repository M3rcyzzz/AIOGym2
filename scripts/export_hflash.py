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
)

STANDALONE_README = """# Hflash (`hflash`)

> **GPU-batched, end-to-end differentiable process control simulator, 38-plant mechanistic suite, and AIOGym-Bench H5 evaluation toolkit.**

`hflash` 为过程控制算法、强化学习、在线辨识与基于梯度的端到端控制研究提供高速、可微、零作弊的统一仿真与评测平台，完全独立运行，不绑定任何模型结构或训练框架。

## 核心特性

- **三层即插即用接口**：单装置标准接口 `hflash.make("FCCU-v1")`（物理工程单位）、GPU 批量可微向量环境 `hflash.make_vec("full_curriculum", num_envs=32, grad=True)`（支持截断反向传播 `detach_graph`）、零开销纯函数可微环境 `hflash.DiffEnv`。
- **8 大反温室随机训练场景 + 4 套课程配比**：覆盖守恒液位链、硬边界驻停、强非线性与增益反转、大纯滞后与反向响应、跨工况牌号切换、低负荷变滞后、多谐波周期扰动、多发并发故障。
- **38 族工业机理装置**：24 族 MIT 洁净经典装置（`core_suite`）+ 8 族 MIT 洁净现代工业装置（`modern_suite`）+ 6 族第三方署名工业基准（`contrib_suite`，可用 `include_contrib=False` 一键剔除）。
- **AIOGym-Bench H5 客观冻结基准**：4 档零泄漏工业参照 + 4 个核心数字 + 1 个防虚高兜底 + 7 项 10 秒自动防作弊门禁（`hflash.conform()` / `python -m hflash.bench check`）。

## 快速安装

```bash
# 先按本机 CUDA / MPS / CPU 环境安装 PyTorch，再安装 hflash：
pip install -e ".[test]"
```

## 10 行上手

```python
import numpy as np
import hflash

# 1. 单装置交互（默认物理工程单位）
env = hflash.make("FCCU-v1", units="physical", seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))

# 2. 端到端可微训练（直接穿过物理方程反向传播）
denv = hflash.DiffEnv.from_prior(16, seed=0, dims="12x5", mixture="full_curriculum")
res = denv.rollout_window(lambda o: o["cv_value"][:, :denv.nmv] * 0.0, window=16)

# 3. 7 项防作弊自检（< 10 秒）
gates = hflash.conform()
assert all(g.passed for g in gates)
```

## 命令行基准评测

```bash
python -m hflash.bench list
python -m hflash.bench check
python -m hflash.bench eval --suite synth-12x5 --ctl static_mpc --n 8 --windows 1 --steps 120
```

## 文档与示例

- 完整使用手册与 38 族装置清单：[docs/hflash.md](docs/hflash.md)
- AIOGym-Bench H5 评测标准说明：[docs/aiogym-bench.md](docs/aiogym-bench.md)
- 可运行示例脚本：`examples/hflash/`（01 单装置、02 PyTorch 可微训练、03 多场景课程向量环境、04 基准评测）
- 文献引用与第三方许可说明：[CITATIONS.bib](CITATIONS.bib)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 许可证

核心代码、24 族 `core_suite` 与 8 族 `modern_suite` 均采用 [MIT 许可证](LICENSE)。6 族第三方工业基准物理隔离在 `hflash/plants/contrib_suite/`，具体署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
"""

STANDALONE_GITIGNORE = """__pycache__/
*.py[cod]
*$py.class
build/
dist/
*.egg-info/
.pytest_cache/
.venv/
.DS_Store
"""

STANDALONE_CI = """name: Hflash CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.10", "3.12"]

    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - name: Install PyTorch CPU and hflash
        run: |
          python -m pip install --upgrade pip wheel setuptools
          python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
          python -m pip install -e ".[test]"
      - name: Run 7-gate conformance check
        run: python -m hflash.bench check
      - name: Run unit & integration tests
        run: pytest tests_hflash/ -q
      - name: Run quickstart examples
        run: |
          python examples/hflash/01_single_plant.py
          python examples/hflash/02_diff_pytorch_train.py
          python examples/hflash/03_vec_env_curriculum.py
          python examples/hflash/04_aiogym_bench_eval.py
      - name: Build standalone wheel and verify hygiene
        run: |
          python -c "from setuptools import build_meta; w = build_meta.build_wheel('dist'); print('Built:', w)"
          python -c "import glob, zipfile; w = glob.glob('dist/*.whl')[0]; names = zipfile.ZipFile(w).namelist(); assert not any(p == 'aio' or p.startswith('aio_') for n in names for p in n.split('/')); print('Wheel OK:', w, len(names), 'files')"
"""


def _verify_export_hygiene(export_dir: Path) -> None:
    """Verify exported `hflash/` has zero `aio` imports and zero forbidden acronyms."""
    bad_word = "a" + "p" + "c"
    for py_path in sorted((export_dir / "hflash").rglob("*.py")):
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
        if re.search(bad_word, src, re.IGNORECASE):
            raise RuntimeError(f"Disallowed legacy benchmark acronym in {py_path}")

    for doc_rel in ("docs/aiogym-bench.md", "docs/hflash.md", "README.md", "pyproject.toml"):
        dp = export_dir / doc_rel
        if dp.exists() and re.search(bad_word, dp.read_text(encoding="utf-8"), re.IGNORECASE):
            raise RuntimeError(f"Disallowed legacy benchmark acronym in {dp}")


def export_hflash(
    out_dir: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
    overwrite: bool = False,
) -> Path:
    """Export a clean, self-contained `M3rcyzzz/Hflash` repository tree to `out_dir`."""
    dest = Path(out_dir).resolve()
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Destination {dest} already exists (pass overwrite=True / --overwrite)")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Core package, tests, examples
    shutil.copytree(repo_root / "hflash", dest / "hflash", ignore=_IGNORE_PATTERNS)
    shutil.copytree(repo_root / "tests_hflash", dest / "tests_hflash", ignore=_IGNORE_PATTERNS)
    if (repo_root / "examples" / "hflash").exists():
        shutil.copytree(repo_root / "examples" / "hflash", dest / "examples" / "hflash", ignore=_IGNORE_PATTERNS)

    # 2. Documentation (hflash & AIOGym-Bench docs only)
    docs_dest = dest / "docs"
    docs_dest.mkdir(parents=True, exist_ok=True)
    for doc_name in ("hflash.md", "aiogym-bench.md"):
        src_doc = repo_root / "docs" / doc_name
        if src_doc.exists():
            shutil.copy2(src_doc, docs_dest / doc_name)

    # 3. Legal, notices, citations, standalone pyproject.toml
    for fname in ("LICENSE", "THIRD_PARTY_NOTICES.md", "CITATIONS.bib"):
        shutil.copy2(repo_root / fname, dest / fname)
    shutil.copy2(repo_root / "pyproject.hflash.toml", dest / "pyproject.toml")

    # 4. Standalone README, .gitignore, and GitHub Actions CI
    (dest / "README.md").write_text(STANDALONE_README.strip() + "\n", encoding="utf-8")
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
