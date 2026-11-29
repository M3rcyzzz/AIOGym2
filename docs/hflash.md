# Hflash：独立可微工业过程控制仿真平台

`hflash` 是一个面向多变量工业过程控制、强化学习、在线辨识与基于梯度端到端控制的**GPU 批量并行、端到端可微**仿真与评测平台（独立开源仓库：`M3rcyzzz/Hflash`）。

它和任何具体的神经网络结构或训练脚本彻底解耦：你可以用它来训练端到端神经网络控制器、测试强化学习算法、对比预测控制（MPC）与比例积分（PID）策略，也可以直接把它当作一套即插即用的工业过程基准环境来使用。

---

## 一、三层使用接口（10 行上手）

`hflash` 为不同使用习惯准备了三层接口，底层共用同一套物理引擎和数学定义：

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

适合大规模并行训练。打开 `grad=True` 后，观测和奖励均为带梯度的 PyTorch 张量，并内置 `detach_graph(mask=...)` 用于按步或按样本截断反向传播计算图（Truncated BPTT）。

```python
import torch
import hflash

env = hflash.make_vec("full_curriculum", num_envs=32, seed=0, device="cpu", grad=True)
obs, _ = env.reset()
W = torch.zeros(env.ncv, env.nmv, requires_grad=True)
loss = 0.0
for t in range(16):
    if t == 8:
        env.detach_graph()  # 截断计算图，避免长步反传梯度爆炸或显存溢出
    obs, reward, _, _, _ = env.step(torch.tanh(-obs["cv_value"] @ W))
    loss = loss - reward.mean()
loss.backward()
```

### 3. 原生纯函数可微环境：`hflash.DiffEnv`

零封装开销，直接按纯函数方式推进状态，并暴露底层物理真值快照 `physics_state()`（仅限训练期特权价值网络使用）与多窗口连续续跑 `next_window()`。

```python
import torch
import hflash

env = hflash.DiffEnv.from_prior(16, seed=0, dims="12x5", mixture="full_curriculum")
W = torch.zeros(env.ncv, env.nmv, requires_grad=True)
res = env.rollout_window(lambda obs: torch.tanh(-obs["cv_value"] @ W), window=32)
res.mean_loss.backward()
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
- `nodiff_curriculum`：在全部 9 类反温室场景上强化 `step_load_shock`（20%）并均衡覆盖高难工况，面向零可微黑盒跟师纠偏与非对称强化学习主线。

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

## 四、诚实可微契约

`hflash` 对“哪里是精确数学梯度、哪里用了工程近似、哪里刻意断开梯度”全部透明公开：

1. **全程禁用低精度自动混精（`autocast`）**：物理积分与动力学内核在进入时强制以 FP32 或 FP64 运行，避免 BF16/FP16 导致积分器漂移或隐式求解失稳。
2. **精确可微的物理链路**：阀门正则化流量曲线（零开度斜率有限不奇异）、四类平滑输出非线性、分数阶纯滞后线性插值、在途延迟管道 `delay_buffer`、状态空间模式，以及基于 **L-稳定两级 Rosenbrock（ROS2）+ 代数牛顿投影**的机理 ODE/DAE 求解器均支持端到端反向传播。其中机理求解器默认 `exact_jac_grad=False`（采用一阶冻结雅可比伴随，兼顾训练吞吐）；开启 `exact_jac_grad=True` 后可对雅可比项精确求导，全链路通过双精度有限差分 `torch.autograd.gradcheck` 校验。
3. **单向防积分饱和直通估计（`mv_ste="anti_windup"`）**：阀门顶到限幅时，阻止“继续往限幅外硬顶”的无用梯度，但立即放行“拉回可行域”的恢复梯度，避免策略被饱和卡死。
4. **明确不反传或使用直通估计的离散环节**：仪表量化采用标准直通估计；故障标志位、安全联锁跳停标志 `trip` 与物理失效截断 `fail` 为离散布尔状态，不参与反传；若某路样本触发失效，当步损失按固定上限 `L_FAIL = 500.0` 计价，不污染同批其他正常样本的梯度。
5. **严格信息隔离**：公开观测 `Obs` 只包含仪表可读信号；内部真值仅通过 `hflash.physics_state(batch, state, k)` 暴露给训练期价值网络，并保留 `delay_buffer` 等连续状态的梯度反传。

---

## 五、基准评测、独立导出与主仓自动同步

- 完整的 4 档参照、4 个核心数字、1 个防虚高兜底与 7 项防作弊门禁说明，请阅读 [docs/aiogym-bench.md](aiogym-bench.md)。
- **主仓与独立仓双向治理规则**：`M3rcyzzz/AIOGym2` 是唯一开发源码主仓，`M3rcyzzz/Hflash` 是面向社区发布的独立发行仓（零训练侧依赖）。
  - **自动同步**：每次 `AIOGym2` 的 `main` 分支合并涉及 `hflash/`、`tests_hflash/`、`examples/hflash/`、`docs/{hflash,aiogym-bench}.md`、`pyproject.hflash.toml`、`THIRD_PARTY_NOTICES.md`、`CITATIONS.bib` 或导出脚本的改动时，GitHub Actions（`.github/workflows/sync-hflash.yml`）会自动跑完合规检查与 7 项 `conform()` 门禁，并通过仅限 `Hflash` 仓库的专用 Deploy Key 将干净镜像推送到 `M3rcyzzz/Hflash` `main`。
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
