# AIOGym2：预训练通用先进过程控制器（APC）

> **One pretrained end-to-end neural network as a general Advanced Process Control (APC) controller.**
> 在线研究进展与回放：https://m3rcyzzz.club/aio/ · 模型权重：[Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · 独立开源仿真与基准引擎：[Hflash](https://github.com/M3rcyzzz/Hflash)

AIOGym2 研究如何用**单一预训练端到端神经网络**直接承担多变量工业过程的先进过程控制（APC）。接入新装置时只需提供公开位号配置（被控变量 CV 的设定值、允许带宽、约束限位与优先级；阀门 MV 的开度范围与速率限制；可选的常规回路配对与正反作用方向；控制周期）：

- **不做投运阶跃测试**：接入陌生装置即可直接闭环运行；
- **部署端无任何公式、在线辨识或优化求解器**：底层不串接 PID，没有递推最小二乘，也没有在线 DMC/MPC 求解器；
- **不依赖装置身份与机理方程**：模型仅凭历史含噪无量纲仪表读数，自行识别对象动态、纯滞后与工况漂移，直接输出每个阀门的下一步动作增量。

---

## 最新基准成绩（2026-12-02，第十五阶段 B 第 50 轮公开权重）

统一基准刻度（`AIOGym-Bench H5`，见 [Hflash](https://github.com/M3rcyzzz/Hflash)）：**所有阀门不动 = 0 分**，**oracle MPC（严格因果特权控制器）= 100 分**（超越 100 不截断，负分做平滑下界）；自整定PID、静态模型MPC 与模型在完全相同的未见装置、扰动与噪声种子上配对考核。本版权重是项目历史上**首次在 7 条主赛道均分突破 45 分（45.0，较上一版第十二阶段 B 第 82 轮 37.8 提升 +7.2）**，并在超大规模 48×20 上**历史首次反超静态模型MPC**。

### 1. AIOGym-Bench H5 官方各赛道成绩（0–100 标准分，训练全程严格隔离）

| 基准赛道（360 步，同批冻结锚点） | 回合数 | 模型（第十五阶段 B 第 50 轮） | 自整定PID（参照） | 静态模型MPC（上参照） |
|---|---:|---:|---:|---:|
| **`mech-heldout`（评测 · 14 族 MIT 机理场景）** | 14 | **64.6**（安全率 92.9%；较旧版 +16.7，全部 13 族翻正） | 78.4 | 88.7 |
| **`shift-12x5`（评测 · 永久漂移 / 牌号切换）** | 32 | **59.7**（零跳停；**胜静态模型MPC +16.6**） | 61.8 | 43.1 |
| **`mech-industrial`（评测 · 6 族署名机理场景）** | 6 | **59.5**（零跳停；**胜静态模型MPC +26.9**） | 65.8 | 32.6 |
| **`synth-48x20`（超大规模 48×20 耦合）** | 16 | **37.9**（零跳停；**首胜静态模型MPC 37.7，胜 PID +39.5**） | −1.6 | 37.7 |
| **`synth-24x10`（大规模 24×10 耦合）** | 32 | **35.6**（零跳停；**胜自整定PID +23.1**） | 12.5 | 85.6 |
| **`synth-12x5`（标准 12×5 综合）** | 64 | **35.5**（零跳停；较旧版 31.0 提升 +4.5） | 56.9 | 75.1 |
| **`fault-12x5`（并发多故障压力）** | 32 | **22.4**（零跳停；较旧版 15.8 提升 +6.6） | 57.3 | 56.8 |
| **`unpaired-12x5`（隐藏配对盲控）** | 64 | **−4.0**（零跳停；较旧版 −6.0 提升 +2.0） | — | 75.1 |

- **7 条主赛道均分达 45.0（含盲控 8 赛道 38.9）**：较上一公开版（37.8 / 32.3）在 8 条赛道中 7 条全面跃升，其中超大规模 48×20（**37.9** vs 静态模型MPC 37.7、PID −1.6）、永久漂移（**59.7** vs 静态模型MPC 43.1）与大型工业机理（**59.5** vs 静态模型MPC 32.6）形成清晰优势，大规模 24×10（**35.6** vs PID 12.5）领先自整定PID 达 +23.1 分。
- **清晰保留待攻关短板**：标准 12×5（35.5 vs PID 56.9）、并发故障（22.4 vs PID 57.3）与隐藏配对盲控（−4.0）仍被约 10% 慢积分液位坏例拖累，是下一阶段专项优化的重点。

### 2. 未见工业与化工机理装置零样本分族成绩（0–100 标准分，训练全程零接触）

| 零样本机理装置 | 模型（第十五阶段 B 第 50 轮） | 自整定PID | 静态模型MPC |
|---|---:|---:|---:|
| 结晶器（Crystallizer） | **111.7** | 113.8 | 114.8 |
| 脱丁烷塔（Debutanizer） | **107.6** | 96.4 | 118.2 |
| 燃气管网（GasLib-24） | **101.7** | 93.9 | −99.9 |
| Williams–Otto 反应器 | **98.6** | 96.7 | 100.0 |
| BSM1 污水处理 | **94.9** | 96.9 | 99.4 |
| 醋酸乙烯装置（VAM） | **81.8** | 90.9 | 96.6 |
| 苯–甲苯精馏塔 | **78.7** | 82.7 | 97.6 |
| 催化裂化（FCCU） | **49.2** | 43.9 | 49.1 |
| 田纳西–伊斯曼（TEP） | **41.7** | 52.2 | 43.6 |
| 甲醇精馏塔 | **22.7** | 7.0 | 97.1 |
| 造纸流浆箱（Headbox） | **21.7** | 49.6 | 49.9 |
| 补料分批生物反应器 | **20.8** | 103.0 | 101.4 |
| TEP（9 阀门大版） | **8.2** | 14.7 | 15.4 |

### 3. 外部独立商业动态仿真零样本验证（0 = 阀门不动，100 = 静态模型MPC）

> 外部商业仿真软件不含特权方程真值，因此 100 分锚定为静态模型MPC（阶段 A 第 7 轮基线实测，均 100% 零跳停；第十五阶段 B 独立复测待补）：

| 外部商业动态仿真 | 模型（零跳停） | 自整定PID | 静态模型MPC |
|---|---:|---:|---:|
| **NeqSim 3.30（5×5 两级油气分离）** | **93.8** | 87.6 | 100.0 |
| **DWSIM 10.3（5×3 催化加压反应釜）** | **90.8** | 75.2 | 100.0 |

---

## Hflash 引擎定位、模型结构与训练方法

> 完整中英双语架构与训练流程示意图见在线页面第 02 节：https://m3rcyzzz.club/aio/#method

### 1. Hflash 的定位（[M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)）

**Hflash** 是本项目同步维护并独立开源的高速工业过程仿真引擎与基准套件（`AIOGym-Bench H5`），全部场景统一只分为**训练**与**评测**两大类：

- **训练（纯前向黑盒调用，`torch.no_grad()`）**：分为两类子场景——**生成场景（9 类，占训练 75%）**覆盖 12×5、24×10、48×20 与长纯滞后、反向响应、强非线性、大幅不可测负荷冲击、硬约束边界及并发故障；**机理场景（18 族，占训练 25%）**涵盖四水箱、pH 中和、放热 CSTR、蒸发器、精馏塔、压缩机等真实微分方程装置；
- **评测（训练全程硬隔离）**：包含 **20 族未见机理场景**（14 族 MIT 许可 + 6 族第三方署名，含精馏塔、催化裂化、汽包锅炉、TEP、VAM、GasLib 等）以及多规模多变量、漂移、故障、盲控冻结赛道；在 Hflash 之外另配独立商业动态仿真 NeqSim 3.30 与 DWSIM 10.3 作外部零样本评测。

### 2. 部署端：单一独立神经网络（`aio/seqnet.py`，约 1.31 亿参数）

1. **无量纲共享编码**：每个被控变量/可测扰动（12 维）与阀门（6 维）经共享编码器映射为 768 维向量，一套权重原生适配任意回路规模；常规配对仅作可选注意力偏置。
2. **12 层时空交替 Transformer 主干**（宽 768、12 头、RoPE、QK-Norm、KV Cache）：每层串联 128 步因果时间注意力、跨越 1–64 步 8 档延迟的多滞后跨通道注意力（对齐大纯滞后）、同刻全通道交互注意力（多变量解耦与约束让步），以及前馈网络（宽 3,072）。
3. **两条长时递推记忆**：
   - **每通道多尺度指数移动平均（EMA，4–2,048 步）**：捕捉慢积分液位趋势与装置老化并回馈至输入层；
   - **在线线性注意力耦合记忆（DeltaNet）**：仅凭公开仪表逐拍 $O(1)$ 追踪各阀对各读数的因果增益与延迟管道内的在途动作，配备 **Cauchy 抗离群滤波**抵御突发不可测负荷冲击，并在已知正反作用时启用**稳态方向护栏**（同时保留快通道以兼容反向响应）。
4. **直接动作输出头**：经自适应步幅缩放与 `tanh` 速率限幅直接输出各阀门下一步增量，部署态不含 PID、辨识或 MPC 求解器。

### 3. 训练端：零可微黑盒训练主线（`aio/nodiff_train.py`，`aio/nodiff_env.py`）

项目已彻底放弃“穿过可微仿真器做截断反传”，全面采用**零可微黑盒采样 + 整段并行序列学习**：

- **采样与学习解耦**：Hflash 全程纯前向运行（`torch.no_grad()`）并记录各步仪表报文与记忆快照，GPU 侧经 `steps_parallel` 将整段 `(B, T)` 序列一次性送入 Transformer（FlashAttention / SDPA）高效更新。
- **阶段 A · 在线 DAgger 打底**：85% 由模型自己闭环运行 + 15% 由老师带跑；仅在告知配对回合（75%）模仿**只看公开仪表**的训练期 MPC 老师（绝不偷看隐藏负荷真值），快速建立零静差与零跳停底子；盲控回合（25%）绝不模仿老师。
- **阶段 B · 384 步长视野纯黑盒强化学习（PPO → 同批多试 GRPO）**：彻底脱离老师与价值网络（Critic），在**完全相同的装置、事件与噪声种子**下并行试跑 4 次（GRPO 组内相对对比），消除不同装置难易度差异带来的方差；采用 **1/4/8 步多尺度分块持续探索**穿透工业对象的低通纯滞后，配合按阀门数缩放探索幅度、滑动参考策略 KL 信任域与 1D/2D 优化器步幅对齐防漂移，在 384 步视野（$\gamma = 0.995$）上直接优化未扭曲的真实控制代价与吸收态跳停悬崖惩罚。
- **多卡协同**：云端与本地显卡采用 Muon（2D 矩阵）+ AdamW（1D 偏置/归一化）与 DiLoCo 周期权重合并并行推进。

---

## 代码结构

| 目录 / 文件 | 说明 |
|---|---|
| `aio/seqnet.py` | 端到端时空 Transformer 控制网络（多滞后注意力、EMA 长记忆、抗离群 DeltaNet 耦合记忆与 `steps_parallel` 并行通道） |
| `aio/nodiff_train.py`、`aio/nodiff_env.py` | 零可微黑盒两阶段训练器（Online DAgger、384 步非对称 PPO、公开仪表 MPC 老师、非对称 Critic 与零泄漏隔离守卫） |
| `aio/net.py`、`aio/interface.py`、`aio/frame.py` | 公开无量纲接口编码、正反作用镜像、模型加载与部署 `Controller` |
| `hflash/` | 独立开源工业过程仿真引擎与 `AIOGym-Bench H5` 基准套件（同步镜像至 [M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)） |
| `aio/sim/` | 经典仿真核与动态回放生成工具 |
| `release/` | Hugging Face 与 ModelScope 独立推理包导出（`safetensors`）、加载器与双语模型卡 |
| `monitoring/` | 在线研究网站前端（`research-site/`）、多机 DiLoCo 合并中枢（`diloco_hub.py`）、Colab/WSL2 运维与实时进度推送 |
| `tests/`、`tests_hflash/` | 覆盖零泄漏隔离、网络推理/并行等价、黑盒 PPO 与 Hflash 同步校验的自动化测试 |

---

## 快速上手

### 1. 直接使用公开发布权重（无需克隆训练代码）

```python
# pip install torch numpy safetensors huggingface_hub  （国内可用 modelscope）
from huggingface_hub import snapshot_download
import sys
import numpy as np

path = snapshot_download("M3rcyzzz/AIO1")
sys.path.insert(0, path)
import modeling_aio as M

net = M.load(device="cpu")           # 也支持 "cuda" 或 "mps"
ctl = M.Controller(net)              # 每台装置一个实例；换装置时调用 ctl.reset()

packet = M.encode(
    values=y, previous=y_prev, target=sp, last_target=sp_prev,
    scale=cv_scale, lower=cv_low, upper=cv_high, tracking=is_tracked,
    command=u, last_command=u_prev, u_low=u_min, u_high=u_max,
    slew=du_max, pairing=pairing, dt=dt, sign=paired_gain_sign,
)
move = ctl.step(packet)              # 每路阀门动作增量，范围 [-1, 1]（占单步速率限比例）
u = np.clip(u + move[:len(u)] * du_max, u_min, u_max)
```

### 2. 本地安装、运行官方 H5 基准与黑盒训练

```bash
pip install -e ".[test]"
python -m hflash.bench check
python -m hflash.bench eval --suite synth-12x5 --ctl aio.hflash_adapter:policy --arg CKPT.pt --windows 1 --steps 360

# 阶段 B：384 步长视野黑盒非对称 PPO 训练示例（纯前向黑盒调用 Hflash）
AIO_SEQ_AMP=1 AIO_SEQ_ROOMS=2 python -u -m aio.nodiff_train \
  --mode ppo --out RUN --init CKPT.pt --amp --grad-ckpt \
  --mixture nodiff_curriculum --sizes 12x5:0.50,24x10:0.30,48x20:0.20 \
  --mech-prob 0.25 --unpaired 0.25 --faults 0.10 \
  --teacher public_mpc --rollout-steps 384 --ahead 64 --win-len 64 \
  --gamma 0.995 --dual-clip-c 3.0 --kl-coef 0.02 --dagger-aux 0.08 \
  --opt muon --lr 1.5e-5 --ema 0.995
```

---

## 局限与免责声明

- 本项目全部结果为**仿真研究进展**，尚未在任何真实工业现场验证，不具备工业安全认证，切勿直接接入生产装置。
- 开源许可证：[MIT](LICENSE)（Copyright (c) 2026 Mercy Zhang）。Tennessee Eastman 原始 Fortran 源码不随本仓库分发。
