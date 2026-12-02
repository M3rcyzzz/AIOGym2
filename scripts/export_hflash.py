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

STANDALONE_README = """# Hflash (`hflash`)

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

> **GPU-batched process control simulator, 38-plant mechanistic suite, cross-platform Web Studio, and AIOGym-Bench H5 evaluation toolkit.**

`hflash` provides a fast, deterministic, zero-leakage simulation and evaluation platform for multivariable process control, reinforcement learning (RL), online DAgger, system identification, and model predictive control (MPC). All physics stepping runs strictly under pure `torch.no_grad()` (zero autograd graph overhead) with zero coupling to any model architecture or training framework.

## Key Features

- **Two-Layer Gym API + Pure Functional Kernel**: Single-scene `hflash.make("QTank-v1")` (defaults to true physical engineering units), GPU-batched `hflash.make_vec("nodiff_curriculum", num_envs=32, tensors=True)` (zero-copy PyTorch tensors + multi-window `resume_next_window()`), and zero-overhead functional kernel `hflash.reset` / `observe` / `step` / `physics_state`.
- **Unified Two-Way Taxonomy — Training (18 Mechanistic + 9 Generated Scenes) & Evaluation (20 Mechanistic Scenes + Frozen Tracks)**:
  - **Training · Mechanistic scenes (18)**: First-principles ODE/DAE industrial units (`hflash.list_plants(split="train")`, MIT).
  - **Training · Generated scenes (9 + 6 mixtures)**: Conserving vessel chains (`STOCK`), hard 0%/100% boundary parking, strong nonlinearity & gain reversal, stratified 28–64 step dead times & RHP inverse response, reachable grade transitions with 3–5× drift, low-load turndown stiction, multi-harmonic periodic loads, concurrent 3-slot `FaultSpec`, and pure unmeasured `step_load_shock`.
  - **Evaluation (20 unseen mechanistic scenes + frozen tracks)**: 14 MIT-licensed + 6 isolated attributed mechanistic benchmarks (opt out via `include_contrib=False`) plus frozen MIMO, drift, fault, blind-pairing, and cascade tracks (`AIOGym-Bench H5`), all compiled with analytical symbolic Jacobians and L-stable ROS2 implicit solvers.
- **AIOGym-Bench H5**: 4 zero-leakage reference tiers (including pure `no_grad` RTI-SQP `OracleNMPC`), 4 core metrics + 1 raw-loss anchor, and 7 sub-second anti-cheat conformance gates (`hflash.conform()` / `python -m hflash.bench check`).
- **Hflash Studio (macOS / Windows / Linux Web UI)**: Built on the Tier0 Design System & ISA-101 HMI standards; served by Python's stdlib with zero Node.js runtime or extra Python deps—featuring unified Training / Evaluation browsing, live P&IDs & universal signal-flow topology, Coupling Matrix `K`, privileged `PhysicsState` X-Ray, manual valve sliders, live fault injection, paired multi-controller Arena, and 1-click 7-gate audit.

## Quick Install

```bash
# Install PyTorch first for your CUDA / MPS / CPU environment, then:
pip install -e ".[test]"
```

## Launch Hflash Studio (Web UI)

```bash
python -m hflash.studio
# Or via the installed console entrypoint (auto-opens browser on macOS / Windows / Linux):
hflash-studio --port 7860
# Headless Linux / SSH server mode:
python -m hflash.studio --host 0.0.0.0 --port 7860 --no-browser
```

## 10-Line Quickstart

```python
import numpy as np
import torch
import hflash

# 1. Single plant (true physical engineering units by default)
env = hflash.make("FCCU-v1", units="physical", seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))

# 2. GPU-batched black-box rollouts (pure torch.no_grad(), zero-copy tensors + privileged state)
venv = hflash.make_vec("nodiff_curriculum", num_envs=32, seed=0, tensors=True)
obs_b, _ = venv.reset()
obs_b, rew_b, term_b, trunc_b, info_b = venv.step(torch.zeros(32, venv.nmv))
priv = venv.physics_state()  # Training-time asymmetric critics only

# 3. 7-gate zero-leakage conformance audit (< 1 s)
gates = hflash.conform()
assert all(g.passed for g in gates)
```

## CLI Benchmark Evaluation

```bash
python -m hflash.bench list
python -m hflash.bench check
python -m hflash.bench eval --suite synth-12x5 --ctl static_mpc --n 8 --windows 1 --steps 120
```

## Documentation & Examples

- **Official Guide & 38-Plant Registry**: [English](docs/hflash.md) | [简体中文](docs/hflash.zh-CN.md) | [日本語](docs/hflash.ja.md)
- **AIOGym-Bench H5 Specification**: [English](docs/aiogym-bench.md) | [简体中文](docs/aiogym-bench.zh-CN.md) | [日本語](docs/aiogym-bench.ja.md)
- Runnable examples: `examples/hflash/` (`01_single_plant.py`, `02_blackbox_rl_rollout.py`, `03_vec_env_curriculum.py`, `04_aiogym_bench_eval.py`)
- Citations & third-party notices: [CITATIONS.bib](CITATIONS.bib), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## License

Core engine, Studio UI, and all 32 MIT mechanistic scenes (18 training + 14 evaluation) are released under the [MIT License](LICENSE). The remaining 6 attributed evaluation mechanistic scenes are physically isolated in `hflash/plants/contrib_suite/` with full attribution in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Upstream Sync

This repository (`M3rcyzzz/Hflash`) is the automated standalone public mirror of `hflash` from [M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2). Every update to `hflash` on `AIOGym2` `main` is verified in GitHub Actions and mirrored here with `Synced-From` provenance in the commit message.
"""

STANDALONE_README_ZH = """# Hflash (`hflash`)

[English](README.md) | **简体中文** | [日本語](README.ja.md)

> **GPU 批量并行过程控制仿真器、38 族工业机理装置库、跨平台 Web 工作台与 AIOGym-Bench H5 评测工具包。**

`hflash` 为多变量工业过程控制、强化学习（RL）、在线跟师纠偏（DAgger）、在线辨识与预测控制（MPC）研究提供高速、确定、零作弊的统一仿真与评测平台。底层物理步进全程在纯 `torch.no_grad()` 下高速前向推进（零仿真器计算图开销），完全独立运行，不绑定任何模型结构或训练框架。

## 核心特性

- **两层即插即用接口 + 底层函数内核**：单场景标准接口 `hflash.make("QTank-v1")`（默认真实物理工程单位）、GPU 批量高速向量环境 `hflash.make_vec("nodiff_curriculum", num_envs=32, tensors=True)`（支持零拷贝 PyTorch 张量与跨窗口连续续跑 `resume_next_window()`），以及零封装开销的纯函数步进内核 `hflash.reset` / `hflash.observe` / `hflash.step` / `hflash.physics_state`。
- **统一两分法——训练（18 族机理场景 + 9 类生成场景）与评测（20 族机理场景 + 冻结赛道）**：
  - **训练 · 机理场景（18 族）**：真实一阶原理 ODE/DAE 工业装置（`hflash.list_plants(split="train")`，MIT 许可）；
  - **训练 · 生成场景（9 类 + 6 套配比）**：覆盖守恒液位链、硬边界驻停、强非线性与增益反转、大纯滞后与反向响应、跨工况牌号切换、低负荷变滞后、多谐波周期扰动、多发并发故障、纯大幅不可测阶跃负荷冲击（`step_load_shock`）；
  - **评测（20 族未见机理场景 + 冻结综合赛道）**：含 14 族 MIT 许可与 6 族第三方署名机理装置（可用 `include_contrib=False` 仅保留 MIT 许可）以及多规模多变量、漂移、故障、盲控与串级冻结赛道，统一由编译期符号雅可比 + L-稳定 ROS2 隐式求解器驱动。
- **AIOGym-Bench H5 客观冻结基准**：4 档零泄漏工业参照（含纯 `no_grad` RTI-SQP `OracleNMPC`）+ 4 个核心数字 + 1 个防虚高兜底 + 7 项 1 秒级自动防作弊门禁（`hflash.conform()` / `python -m hflash.bench check`）。
- **Hflash Studio 跨平台 Web 工作台（macOS / Windows / Linux）**：零额外 Python 依赖、免安装 Node.js，一条命令启动浏览器交互式控制室（按「训练（机理/生成）· 评测」分类浏览、ISA-101 流程画面与通用拓扑流、耦合矩阵、`PhysicsState` X-Ray 透视、手操阀门与实时故障注入、同工况控制器对比竞技场、7 项门禁实时体检）。

## 快速安装

```bash
# 先按本机 CUDA / MPS / CPU 环境安装 PyTorch，再安装 hflash：
pip install -e ".[test]"
```

## 启动 Hflash Studio（Web 交互界面）

```bash
python -m hflash.studio
# 或安装后直接运行控制台命令（自动打开浏览器，支持 macOS / Windows / Linux）：
hflash-studio --port 7860
# 无桌面 Linux / SSH 服务器模式：
python -m hflash.studio --host 0.0.0.0 --port 7860 --no-browser
```

## 10 行上手

```python
import numpy as np
import torch
import hflash

# 1. 单装置交互（默认真实物理工程单位）
env = hflash.make("FCCU-v1", units="physical", seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))

# 2. GPU 批量高速前向采样（纯 torch.no_grad()，零拷贝张量 + 特权状态快照）
venv = hflash.make_vec("nodiff_curriculum", num_envs=32, seed=0, tensors=True)
obs_b, _ = venv.reset()
obs_b, rew_b, term_b, trunc_b, info_b = venv.step(torch.zeros(32, venv.nmv))
priv = venv.physics_state()  # 仅限训练期非对称价值网络使用

# 3. 7 项防作弊自检（< 1 秒）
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

- **完整使用手册与 38 族装置清单**：[English](docs/hflash.md) | [简体中文](docs/hflash.zh-CN.md) | [日本語](docs/hflash.ja.md)
- **AIOGym-Bench H5 评测标准说明**：[English](docs/aiogym-bench.md) | [简体中文](docs/aiogym-bench.zh-CN.md) | [日本語](docs/aiogym-bench.ja.md)
- 可运行示例脚本：`examples/hflash/`（01 单装置、02 黑盒 RL 采样与非对称 Critic、03 多场景课程向量环境、04 基准评测）
- 文献引用与第三方许可说明：[CITATIONS.bib](CITATIONS.bib)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 许可证

核心代码、Studio 前端以及 32 族 MIT 机理场景（训练 18 族 + 评测 14 族）均采用 [MIT 许可证](LICENSE)。其余 6 族第三方署名评测场景物理隔离在 `hflash/plants/contrib_suite/`，具体署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 上游同步说明

本仓库（`M3rcyzzz/Hflash`）为 [M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2) 中 `hflash` 独立仿真与评测包的自动镜像发行仓：每次 `AIOGym2` 主线更新 `hflash` 相关代码后，通过 GitHub Actions 自动校验并同步推送至本仓库 `main` 分支（每次提交信息附带 `Synced-From` 上游提交号）。
"""

STANDALONE_README_JA = """# Hflash (`hflash`)

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

> **GPU バッチ並列プロセス制御シミュレータ、38 族の第一原理プラント群、クロスプラットフォーム Web Studio、および AIOGym-Bench H5 評価ツールキット。**

`hflash` は多変数産業プロセス制御、強化学習（RL）、オンライン DAgger、システム同定、モデル予測制御（MPC）研究のための高速・決定論的・ゼロリークな統合シミュレーション＆評価基盤です。すべての物理ステップは純粋な `torch.no_grad()`（計算グラフ構築ゼロ）で高速実行され、特定のモデル構造や学習フレームワークから完全に独立しています。

## 主な特徴

- **2 階層 Gym API ＋ 純関数カーネル**：単一シナリオ `hflash.make("QTank-v1")`（既定で物理工学単位）、GPU バッチ並列 `hflash.make_vec("nodiff_curriculum", num_envs=32, tensors=True)`（ゼロコピー PyTorch テンソル＋ウィンドウ間連続引き継ぎ `resume_next_window()`）、ゼロオーバーヘッド関数カーネル `hflash.reset` / `observe` / `step` / `physics_state`。
- **統一 2 区分——学習（メカニスティック 18 族＋生成 9 種）と評価（メカニスティック 20 族＋凍結トラック）**：
  - **学習 · メカニスティック（18 族）**：第一原理 ODE/DAE プラント（`hflash.list_plants(split="train")`、MIT）；
  - **学習 · 生成シナリオ（9 種＋6 配合）**：質量保存タンク連鎖（`STOCK`）、0%/100% バルブ境界パーキング、強非線形＆ゲイン反転、28–64 ステップ長大無駄時間＆逆応答、3–5 倍ドリフト付き銘柄切替、低負荷スティクション、多高調波周期外乱、3 スロット同時 `FaultSpec` 故障、大型不可測ステップ負荷外乱（`step_load_shock`）；
  - **評価（未見メカニスティック 20 族＋凍結トラック）**：MIT 14 族＋物理分離された帰属明記 6 族（`include_contrib=False` で MIT のみに限定可能）および多規模 MIMO・ドリフト・故障・無ペア・カスケード凍結トラック。解析ヤコビアン＋L-安定 ROS2 陰解法ソルバで統一駆動。
- **AIOGym-Bench H5 客観・凍結ベンチマーク**：4 段階ゼロリーク参照（純 `no_grad` RTI-SQP `OracleNMPC` を含む）、4 つの主要指標＋1 つの生損失アンカー、1 秒未満で完了する 7 項目自動不正防止関門（`hflash.conform()` / `python -m hflash.bench check`）。
- **Hflash Studio（macOS / Windows / Linux 対応 Web UI）**：Tier0 Design System と ISA-101 HMI 準拠。Python 標準ライブラリで配信されるため Node.js・追加依存ゼロで起動でき、学習／評価の統一ナビゲーション、動的 P&ID＆汎用信号フロー図、結合行列 `K`、特権 `PhysicsState` X-Ray、手動スライダ、リアルタイム故障注入、同条件比較アリーナ、ワンクリック 7 関門監査を完備。

## インストール

```bash
# お使いの CUDA / MPS / CPU 環境に合わせて PyTorch を先に導入したうえで実行：
pip install -e ".[test]"
```

## Hflash Studio（Web UI）の起動

```bash
python -m hflash.studio
# またはインストール後のコマンド（macOS / Windows / Linux でブラウザを自動起動）：
hflash-studio --port 7860
# ヘッドレス Linux / SSH サーバ向け：
python -m hflash.studio --host 0.0.0.0 --port 7860 --no-browser
```

## 10 行クイックスタート

```python
import numpy as np
import torch
import hflash

# 1. 単一プラント（既定で物理工学単位）
env = hflash.make("FCCU-v1", units="physical", seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.zeros(env.nmv, dtype=np.float32))

# 2. GPU バッチ高速ロールアウト（純 torch.no_grad()・ゼロコピー・特権真値取得）
venv = hflash.make_vec("nodiff_curriculum", num_envs=32, seed=0, tensors=True)
obs_b, _ = venv.reset()
obs_b, rew_b, term_b, trunc_b, info_b = venv.step(torch.zeros(32, venv.nmv))
priv = venv.physics_state()  # 学習時非対称クリティック専用

# 3. 7 項目ゼロリーク自動監査（< 1 秒）
gates = hflash.conform()
assert all(g.passed for g in gates)
```

## CLI ベンチマーク評価

```bash
python -m hflash.bench list
python -m hflash.bench check
python -m hflash.bench eval --suite synth-12x5 --ctl static_mpc --n 8 --windows 1 --steps 120
```

## 公式ドキュメント・サンプル

- **公式ガイド＆38 プラント一覧**：[English](docs/hflash.md) | [简体中文](docs/hflash.zh-CN.md) | [日本語](docs/hflash.ja.md)
- **AIOGym-Bench H5 評価仕様**：[English](docs/aiogym-bench.md) | [简体中文](docs/aiogym-bench.zh-CN.md) | [日本語](docs/aiogym-bench.ja.md)
- 実行可能サンプル：`examples/hflash/`（`01_single_plant.py`、`02_blackbox_rl_rollout.py`、`03_vec_env_curriculum.py`、`04_aiogym_bench_eval.py`）
- 参考文献・第三方ライセンス：[CITATIONS.bib](CITATIONS.bib)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## ライセンス

コア実装、Studio UI および MIT メカニスティック 32 族（学習 18 族＋評価 14 族）は [MIT ライセンス](LICENSE) で公開されています。帰属明記の評価シナリオ 6 族は `hflash/plants/contrib_suite/` に物理分離されており、詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## 上流自動同期について

本リポジトリ（`M3rcyzzz/Hflash`）は [M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2) における `hflash` パッケージの自動同期公開ミラーです。`AIOGym2` `main` への変更は GitHub Actions で監査されたのち、`Synced-From` コミット情報付きで本リポジトリへ自動反映されます。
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

concurrency:
  group: hflash-ci-${{ github.ref }}
  cancel-in-progress: true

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
      - name: Run unit, integration, and example tests
        run: |
          if [ "${{ inputs.full_suite }}" = "true" ]; then
            pytest tests_hflash/ -q
          else
            pytest tests_hflash/ -m "not slow" -q
          fi
      - name: Build standalone wheel and verify hygiene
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
        "All provenance, version, and license statements below are verified directly against the repository sources (`aio/sim/plants*.py`, `aio/sim/props_fit.py`, `aio/sim/validate/`, `data/`, `docs/validation.md`, and `docs/validation-data.md`).",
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
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Destination {dest} already exists (pass overwrite=True / --overwrite)")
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
