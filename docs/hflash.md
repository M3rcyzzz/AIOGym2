# Hflash：独立高速工业过程控制仿真与评测平台

`hflash` 是一个面向多变量工业过程控制、强化学习（RL）、在线跟师纠偏（DAgger）、在线辨识与预测控制（MPC）研究的 **GPU 批量并行、纯黑盒前向高速** 仿真与评测平台（独立开源仓库：`M3rcyzzz/Hflash`）。

它和任何具体的神经网络结构或训练脚本彻底解耦，底层物理步进全程在 `torch.no_grad()` 下运行（零仿真器反向传播计算图开销）：你可以用它高速采样训练通用神经网络控制器、测试强化学习算法、对比预测控制（MPC）与比例积分（PID）策略，也可以直接把它当作一套即插即用的工业过程基准环境来使用。

---

## 一、两层标准接口 + 底层函数内核（10 行上手）

`hflash` 为不同使用习惯准备了两层环境封装与一套零开销纯函数步进内核，底层共用同一套物理引擎和数学定义：

### 1. 单装置标准接口：`hflash.make(...)`

适合快速体验、单装置调试或接入常规强化学习代码。默认输出**真实物理工程单位**（摄氏度、千帕、厘米、摩尔/秒等），也可以切到无量纲归一化单位 `units="normalized"`。

```python
import numpy as np
import hflash

env = hflash.make("FCCU-v1", units="physical", seed=42)
obs, info = env.reset()
for _ in range(20):
    action = np.zeros(env.nmv, dtype=np.float32)  # 每路阀门动作增量，范围 [-1, 1]（占单步速率限比例）
    obs, reward, terminated, truncated, step_info = env.step(action)
    if terminated or truncated:
        break
```

### 2. GPU 批量向量环境：`hflash.make_vec(...)`

适合大规模并行黑盒采样与强化学习训练。打开 `tensors=True` 后直接返回零拷贝 GPU/CPU PyTorch 张量，并支持通过 `env.physics_state()` 读取底层物理真值快照（仅限训练期非对称价值网络使用）和 `env.resume_next_window()` 无缝跨窗口续跑。

```python
import torch
import hflash

env = hflash.make_vec("nodiff_curriculum", num_envs=32, seed=0, device="cpu", tensors=True)
obs, _ = env.reset()
for _ in range(16):
    action = torch.zeros(32, env.nmv)
    obs, reward, terminated, truncated, info = env.step(action)
priv = env.physics_state()              # 特权真值（含 delay_buffer 与真实状态）
obs_w1, win_info = env.resume_next_window()
```

### 3. 零开销纯函数内核：`hflash.build` / `reset` / `observe` / `step`

适合需要最高吞吐的多进程并行采样、反事实推演（`step_pure`）与自定义训练管线：

```python
import torch
import hflash

batch = hflash.build(32, seed=0, dims="12x5", mixture="nodiff_curriculum")
st = hflash.reset(batch)
for k in range(32):
    obs = hflash.observe(batch, st, k, units="normalized")
    st, out = hflash.step(batch, st, torch.zeros(32, batch.nmv), k)
```

---

## 二、9 大反温室随机训练场景与课程预设

传统的随机多变量仿真器往往是个“温室”：阀门永远停在中间区间、对象近似线性、滞后短、没有真正守恒的串联液位，也没有突发复合故障。在温室里练得再高，上了真实工业装置还是会翻车。

`hflash` 在 `hflash.plants.prior` 中提供了 **9 类针对真实工业痛点设计的训练场景**（全部内置生成期物理可行性检查 `check_operating_point` / `check_ramp_path`，绝不事后剔除坏样本）：

| 场景名 | 解决的真实工业痛点 |
|---|---|
| `standard_v2` | 通用多变量基础场景：含质量严格守恒的串联液位链、带区间约束的积分液位、测量带宽与仪表量程解耦、公开通道槽位全随机置换 |
| `boundary_park` | 阀门真硬边界驻停（0% / 100%）：单侧区间约束、经济性推边界，每回合至少触发两次“顶死边界 ↔ 回到中间区”切换 |
| `strong_nonlinear` | 三类强非线性输出曲线：高纯度精馏的非对称指数曲线、非单调增益反转（越过极值点后作用方向反转，且公开方向标为 0）、酸碱中和的陡峭 S 型曲线 |
| `long_delay_rhp` | 大纯滞后（28–64 步延迟分层覆盖）+ 高增益积分对象 + 强反向响应（先朝反方向动再回正）+ 随负荷拉伸的变滞后 |
| `grade_transition` | 大幅度牌号/负荷切换：15–45 倍带宽的可达斜坡目标，伴随 3–5 倍对象增益与时间常数同步漂移，全程经路径可行性校验 |
| `turndown` | 低负荷降量工况：阀门长期压在 6%–25% 低开度区，延迟和惯性拉伸 2–2.8 倍，低开度阀座静摩擦显著放大 |
| `periodic_disturbance` | 三次谐波昼夜/工艺振荡 + 光滑周期脉冲 + 慢随机游走复合扰动，跨窗口无缝延续相位 |
| `multi_fault_stress` | 声明式多发并发故障（同时最多 3 路）：坏值、仪表冻结、缓慢漂移、阀门卡死、速率退化、间歇丢包 |
| `step_load_shock` | 纯大幅不可测阶跃负荷冲击（4–12 倍带宽突变、零设定值变化、45% 概率在 5–15 步后叠加同向二次冲击，并保持 70–240 步长驻稳态），专治稳态欠积分与扰动因果混淆 |

### 5 套即用课程配比（`hflash.MIXTURES`）与 7 维诊断验证切片

- `core_anchor`：稳扎稳打的起步配比，以常规多变量和大纯滞后为主，暂不加并发故障；
- `full_curriculum`：均衡覆盖前 8 类反温室场景的默认混合课程；
- `hard_frontier`：提高强非线性、硬边界和大纯滞后占比，专门打磨高难工况；
- `stress_ftc`：强化低负荷、周期扰动与多发并发故障，专门训练容错控制能力；
- `nodiff_curriculum`：在全部 9 类反温室场景上强化 `step_load_shock`（20%）并均衡覆盖高难工况，面向黑盒跟师纠偏（Online DAgger）与非对称强化学习训练。

调用 `hflash.build_val_slices_v2(seed=2_000_000)` 可一键构建 7 维专项验证切片（大纯滞后、硬边界驻停、增益反转、守恒液位链、周期扰动、牌号切换与降量、无配对盲控），用于训练中精准定位短板。

---

## 三、38 族工业机理装置清单

所有机理装置都通过统一的符号方程引擎编译并支持 GPU 批量推进与隐式求解；用 `hflash.list_plants()` 可按套件、领域、物理难点或是否留作盲测进行筛选，支持 `include_contrib=False` 一键仅保留 32 族 MIT 洁净装置。

### 1. 经典核心套件 `core_suite`（24 族，MIT 许可）

| 装置键 | 别名 | 领域 | 状态数 / 阀门 / 被控量 | 主要难点与特征 |
|---|---|---|---:|---|
| `qtank` | `QTank-v1` | 液位水力 | 4 / 2 / 4 | 四容水箱，多变量耦合、反向响应 |
| `ph` | `PH-v1` | 酸碱中和 | 4 / 2 / 2 | 微分代数方程（DAE）、陡峭 S 型滴定非线性 |
| `vdv` | `VDV-v1` | 化学反应器 | 4 / 2 / 4 | Van de Vusse 反应，反向响应、增益反转 |
| `excstr` | `ExCSTR-v1` | 化学反应器 | 4 / 2 / 4 | 放热搅拌釜，热失控风险、安全联锁跳停 |
| `bio` | `Bioreactor-v1` | 生物发酵 | 3 / 2 / 3 | 底物抑制非线性动力学、慢时间常数 |
| `evap` | `Evaporator-v1` | 分离装置 | 3 / 3 / 4 | 强制循环蒸发器，积分液位、多变量耦合 |
| `furnace` | `Furnace-v1` | 加热炉 | 10 / 3 / 5 | 双路加热炉支路平衡、快动态 |
| `gasnet` | `GasNet-v1` | 天然气管网 | 3 / 2 / 3 | 可压缩气体压力与流量耦合 |
| `hex` | `HEXNet-v1` | 换热网络 | 18 / 2 / 3 | 逆流换热器串与旁路调节、输运滞后 |
| `column` | `ColumnA-v1` | 石油化工 | 82 / 2 / 4 | 精馏塔 A，高纯度强非线性、强耦合 |
| `bldg` | `Building-v1` | 建筑供暖 | 13 / 3 / 5 | 双区散热器供暖、多时间尺度 |
| `comp` | `Compressor-v1` | 压缩机 | 4 / 2 / 4 | 离心压缩机喘振边界、增益反转、联锁跳停 |
| `rsr` | `RSR-v1` | 化工全流程 | 46 / 3 / 5 | 反应–分离–循环回路、积分液位 |
| `amm` | `Ammonia-v1` | 合成氨反应 | 60 / 3 / 7 | 三段冷激放热反应器、热回馈、安全联锁 |
| `heater` | `FiredHeater-v1` | 炼油加热炉 | 70 / 4 / 9 | 两路原油加热炉，分布热容、支路平衡 |
| `bsm1` | `BSM1-v1` | 污水处理 | 145 / 4 / 7 | IWA 污水处理基准，大状态空间、多时间尺度循环（永久盲测） |
| `btcol` | `BTColumn-v1` | 石油化工 | 67 / 3 / 16 | 苯–甲苯 20 块板精馏塔，高纯度、安全联锁（永久盲测） |
| `meoh` | `MethanolCol-v1` | 石油化工 | 61 / 3 / 16 | 甲醇–水 18 块板非理想精馏塔，安全联锁（永久盲测） |
| `debut` | `Debutanizer-v1` | 炼油分馏 | 193 / 3 / 16 | 30 块板脱丁烷塔，多组分大状态空间、安全联锁（永久盲测） |
| `boiler` | `Boiler-v1` | 电力锅炉 | 3 / 3 / 4 | 160 MW 汽包锅炉，虚假水位反向响应、安全联锁（永久盲测） |
| `wo` | `WilliamsOtto-v1` | 化学反应器 | 10 / 3 / 5 | Williams–Otto 反应循环过程（永久盲测） |
| `mma` | `MMAReactor-v1` | 聚合反应 | 5 / 2 / 4 | 甲基丙烯酸甲酯聚合釜，放热、牌号敏感（永久盲测） |
| `cryst` | `Crystallizer-v1` | 结晶分离 | 6 / 2 / 4 | 冷却结晶器粒数衡算、慢动态（永久盲测） |
| `boiler2` | `DrumBoiler-v1` | 电力锅炉 | 4 / 3 / 4 | 四状态汽包锅炉、虚假水位与积分液位（永久盲测） |

### 2. 现代工业套件 `modern_suite`（8 族，全新洁净 MIT 许可）

| 装置键 | 别名 | 领域 | 状态数 / 阀门 / 被控量 | 主要难点与特征 |
|---|---|---|---:|---|
| `fccu` | `FCCU-v1` | 炼油催化裂化 | 8 / 3 / 7 | 反应–再生热循环、高条件数、后燃/压差联锁（永久盲测） |
| `multidelay_col` | `MultiDelayCol-v1` | 石油化工 | 67 / 3 / 4 | 3×3 精馏塔，5–47 步不等长变滞后、高纯度非对称 |
| `fedbatch_bio` | `FedBatchBio-v1` | 生物发酵 | 7 / 3 / 6 | 补料分批发酵，液量与增益时变、溶氧耦合（永久盲测） |
| `dc_chiller` | `DCChiller-v1` | 数据中心液冷 | 6 / 3 / 6 | 芯片直冷与冷水机组，非线性制冷效率、自然冷源驻停（永久盲测） |
| `pem_elec` | `PEMElectrolyzer-v1` | 绿氢电解槽 | 5 / 4 / 7 | 质子交换膜电解槽，快气压/慢热惯性、膜压差联锁（永久盲测） |
| `heat_rxn` | `HeatRxn-v1` | 化学反应器 | 10 / 3 / 5 | 进出料换热热集成反应器，正热反馈、多稳态与增益反转 |
| `headbox` | `Headbox-v1` | 造纸工业 | 10 / 3 / 5 | 气垫流浆箱，极快气压与慢液位耦合、21 步网部传输延迟（永久盲测） |
| `interacting_tanks` | `InteractingTanks-v1` | 液位水力 | 5 / 4 / 6 | 串并联四槽网络，水泵特性曲线、供水压降、严格质量守恒 |

### 3. 第三方署名工业基准 `contrib_suite`（6 族，独立物理隔离）

含 `tep` / `tep9`（田纳西–伊斯曼过程）、`vam`（醋酸乙烯全流程）、`gaslib`（GasLib-24 天然气管网）、`refrig`（IFAC 2018 制冷装置）、`badgwell`（Badgwell 加热炉）。上游数值常量与原始出处署名见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)；若项目只需纯 MIT 许可范围，传 `include_contrib=False` 即可完全隔离。

---

## 四、数值求解与严格隔离契约

`hflash` 对物理求解精度、无状态确定性、失效计价与信息隔离边界全部透明公开：

1. **全程纯前向 `torch.no_grad()` + 禁用低精度混精（`autocast`）**：物理积分与动力学内核不构建任何 PyTorch 反向传播计算图，并在进入时强制以 FP32 或 FP64 运行，避免 BF16/FP16 导致积分器漂移或隐式求解失稳。
2. **高精度刚性 ODE/DAE 求解与精确符号线性化**：线性/非线性核支持正则化阀门流量曲线、四类输出非线性、分数阶纯滞后线性插值与在途延迟管道 `delay_buffer`；机理方程引擎通过编译期符号表达式图解析生成精确雅可比 $(A, B, C, D)$，采用 **L-稳定两级 Rosenbrock（ROS2）+ 代数牛顿投影** 与三档精度守卫（`adaptive` / `static_guarded` / `fixed`）推进，并为 MPC 参照提供精确局部阶跃响应 `step_responses`。
3. **无状态确定性随机数与反事实步进**：采用 SplitMix64 无状态噪声生成，相同 `(batch, state, k)` 重复调用 `step_pure` 产生逐比特一致的噪声与状态转移，不修改输入张量。
4. **硬限幅、联锁与失效封顶**：阀门位置、单步速率限、仪表量化与故障均按真实物理硬规则执行；安全联锁跳停 `trip`、数值发散或非有限动作 `NaN/Inf` 立即锁存 `fail` 并按统一上限 `L_FAIL = 500.0` 计价，不污染同批其他正常样本。
5. **严格信息隔离**：公开观测 `Obs` 只包含仪表可读信号；内部真值仅通过 `hflash.physics_state(batch, state, k)` 暴露给训练期非对称价值网络，绝不泄漏到 `PublicRunner` 评测路径。

---

## 五、基准评测、独立导出与主仓自动同步

## 7. Hflash Studio（跨平台 Web 交互工作台）

`hflash.studio` 提供基于 Tier0 Design System 与 ISA-101 高性能 HMI 规范的跨平台 Web 工作台，内置于 Python 包中（纯标准库 `ThreadingHTTPServer` 托管预构建静态前端，**macOS / Windows / Linux 免安装 Node.js、零额外 Python 依赖**）：

```bash
# 启动本地 Web 工作台并自动打开浏览器
python -m hflash.studio
# 或使用安装的控制台命令
hflash-studio --port 7860
# 远程 Linux / SSH 无浏览器环境
python -m hflash.studio --host 0.0.0.0 --port 7860 --no-browser
```

三大工作区：
1. **Control Room（控制室）**：左中右闭环布局——左侧 38 族装置与 9 大反温室先验筛选；中部实时 ISA-101 流程画面（含 `FCCU`/`QTank`/`PH`/`DCChiller`/`PEMElectrolyzer`/`ExCSTR`/`Column` 专属动态 P&ID 与全装置通用的信号拓扑流）、耦合增益矩阵 `K`、`PhysicsState` 特权 X-Ray 透视（24 拍纯滞后传输管道热力图与真值残差）及联动趋势图；右侧实时切换控制器、拖动阀门滑块手操、在线注入 6 类 `FaultSpec` 故障或微调设定值；底部统一播放、单步、`Next Win` 跨窗延续与时间轴事件定位（支持 `Space`/`→`/`←`/`R`/`⌘K` 快捷键与中英双语切换）。
2. **Arena（同工况对比竞技场）**：在同一装置、同一随机种子、同一噪声与事件序列下并行对比多控制器，展示 AIOGym-Bench H5 配对成绩单、实时联动流程回放、主/灰对比及多曲线叠加，支持导出严格 RFC-8259 JSON。
3. **Catalog & Audit（装置库与 7 项门禁）**：一键实时运行 `hflash.conform()` 7 项防作弊零泄漏自检，按 MIT 洁净度/留出考题/联锁跳车检索全部 38 族装置、9 大先验与 5 套课程权重配比。

二次开发前端源码位于仓库根目录 `studio/`（Vite + React + TypeScript + Tailwind v4），修改后运行 `cd studio && npm ci && npm run build` 即可重新生成 `hflash/studio/static/`。

---

## 8. 基准与独立发布仓同步

- 完整的 4 档参照、4 个核心数字、1 个防虚高兜底与 7 项防作弊门禁说明，请阅读 [docs/aiogym-bench.md](aiogym-bench.md)。
- **主仓与独立仓双向治理规则**：`M3rcyzzz/AIOGym2` 是唯一开发源码主仓，`M3rcyzzz/Hflash` 是面向社区发布的独立发行仓（零训练侧依赖）。
  - **自动同步**：每次 `AIOGym2` 的 `main` 分支合并涉及 `hflash/`、`studio/`、`tests_hflash/`、`examples/hflash/`、`docs/{hflash,aiogym-bench}.md`、`pyproject.hflash.toml`、`THIRD_PARTY_NOTICES.md`、`CITATIONS.bib` 或导出脚本的改动时，GitHub Actions（`.github/workflows/sync-hflash.yml`）会自动跑完合规检查与 7 项 `conform()` 门禁，并通过仅限 `Hflash` 仓库的专用 Deploy Key 将干净镜像推送到 `M3rcyzzz/Hflash` `main`。
  - **本地手动核验与同步（在 `AIOGym2` 主仓中运行）**：

```bash
# 检查 M3rcyzzz/Hflash 是否与当前主仓逐字节一致
python scripts/sync_hflash.py --check

# 手动校验并推送增量同步提交
python scripts/sync_hflash.py --push

# 仅在本地导出独立仓库目录（并可选构建 wheel）
python scripts/export_hflash.py --out /tmp/Hflash --overwrite --build-wheel
```

导出的仓库仅依赖 `numpy>=1.24`（运行需用户按硬件环境自行安装 PyTorch），不含任何下游训练代码或私有依赖，体积轻量且开箱即过全部 7 项防作弊自检。
