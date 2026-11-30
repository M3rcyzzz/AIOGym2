# AIOGym2：预训练通用先进过程控制器（APC）

> **One pretrained end-to-end neural network as a general Advanced Process Control (APC) controller.**
> 在线研究进展与回放：https://m3rcyzzz.club/aio/ · 模型权重：[Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · 独立开源仿真与基准引擎：[Hflash](https://github.com/M3rcyzzz/Hflash)

AIOGym2 研究如何用**单一预训练端到端神经网络**直接承担多变量工业过程的先进过程控制（APC）。接入新装置时只需提供公开位号配置（被控变量 CV 的设定值、允许带宽、约束限位与优先级；阀门 MV 的开度范围与速率限制；可选的常规回路配对与正反作用方向；控制周期）：

- **不做投运阶跃测试**：接入陌生装置即可直接闭环运行；
- **部署端无任何公式、在线辨识或优化求解器**：底层不串接 PID，没有递推最小二乘，也没有在线 DMC/MPC 求解器；
- **不依赖装置身份与机理方程**：模型仅凭历史含噪无量纲仪表读数，自行识别对象动态、纯滞后与工况漂移，直接输出每个阀门的下一步动作增量。

---

## 最新验证成绩（2026-11-30，第十二阶段 B v3 第 82 轮公开权重）

当前公开发布权重为**第十二阶段 B v3 第 82 轮**（`stage12b-v3-r82`，累计 456 万步 384 步长视野强化学习）。所有考题均由运行时代码守卫**严格隔离于训练之外**，各控制器面对完全相同的装置、扰动与噪声种子。

### 1. Hflash 零样本工业与留出机理考场 + 外部商业仿真（原始控制代价，越低越好）

| 零样本考场（训练全程零接触） | 模型（本版发布权重） | 零跳停安全率 | 达标率 | 自整定PID（参照） | 静态模型MPC（上参照） |
|---|---:|---:|---:|---:|---:|
| **Hflash 6 类大型工业机理**（TEP / TEP9 / VAM / GasLib / Badgwell 等） | **4.12**（中位 **0.75**） | **100.0%** | **93.3%** | 4.55 | 13.21 |
| **Hflash 14 类留出化工机理**（锅炉 / BSM1 / 脱丁烷塔 / 苯-甲苯 / 甲醇 / FCCU / MMA 等） | **8.64**（中位 **3.00**） | **100.0%** | **81.9%** | 5.05 | 2.99 |
| **NeqSim 3.30 商业仿真**（5×5 两级油气分离，阶段 A 第 7 轮实测\*） | **2.58** | **100.0%** | **79.4%** | 3.73 | 1.42 |
| **DWSIM 10.3 商业仿真**（5×3 催化加压反应釜，阶段 A 第 7 轮实测\*） | **2.14** | **100.0%** | **82.2%** | 4.05 | 1.02 |

> \*外部 NeqSim / DWSIM 考场在阶段 A 第 7 轮已验证 100% 零跳停并大幅超越自整定PID（分别降损 31% 与 47%）；阶段 B 完整退火收官后将复测更新。

- **6 类大型工业机理全线超越第十阶段且双胜 PID 与静态模型MPC**：平均代价 **4.12**（胜自整定PID **9.6%**、胜静态模型MPC **68.8%**），达标率由第十阶段 84.1% 跃升至 **93.3%** 全历史新高——TEP 压至 **0.32**（胜静态模型MPC 9.6 倍），GasLib 历史首次跌破 1.0 达 **0.97**（较静态模型MPC 121.8 低 125 倍），VAM 降至 **1.73**（胜静态模型MPC 2.1 倍），Badgwell 降至 **36.42**（胜 PID 45.72）。
- **14 类留出化工机理实现 100% 零跳停（第十阶段为 96.4%）并创 81.9% 达标率与 3.00 中位代价纪录**：12 类可配对留出机理中 **7 类击败自整定PID**——脱丁烷塔 **1.68**（胜 PID 4.0 倍、胜静态模型MPC 5.3 倍），甲醇精馏 **2.08**（双胜 PID 3.03 与静态模型MPC 2.91），苯-甲苯 **1.29**（胜 PID 1.40），工业锅炉 **3.31**（胜 PID 2.1 倍），MMA 聚合 **3.00**（胜 PID 3.5 倍），PEM 电解槽 **2.13**（胜 PID 2.62），Williams–Otto **6.37**（胜 PID 6.55），BSM1 **0.09**（在 0–100 分制机理考试中达 **95.6 分** vs PID 78.0）。

### 2. 未见随机多变量装置（0–100 统一分制：阀门不动 = 0，oracle MPC = 100）

第十二阶段全程只在 Hflash 强冲击随机族与 18 类开发机理上训练，未再使用旧版随机生成器；在原有三档固定未见批（256 台 12×5、64 台 24×10、32 台 48×20）上零样本迁移复测如下：

| 装置规模（被控量 × 阀门） | 回合数 | 模型（第十二阶段 B v3 第 82 轮） | 自整定PID（参照） | 静态模型MPC（上参照） |
|---|---:|---:|---:|---:|
| **12×5 标准未见批** | 256 | **45.0**（不带液位 **48.6** / 带液位 **38.6** / **盲控 21.6**） | 48.6 | 91.2 |
| **24×10 大规模串联装置** | 64 | **56.3**（领先自整定PID **+3.3**） | 53.0 | 97.9 |
| **48×20 超大规模串联装置** | 32 | **60.1**（领先自整定PID **+3.9**） | 56.2 | 98.3 |

- 同一套权重不改任何结构直接通控 12×5、24×10、48×20 三档规模，大尺寸持续稳胜自整定PID，且不告知常规配对的**盲控成绩达 21.6 分**（高于第十阶段公开权重 20.6）。

---

## Hflash 引擎定位、模型结构与训练方法

> 完整中英双语架构与训练流程示意图见在线页面第 02 节：https://m3rcyzzz.club/aio/#method

### 1. Hflash 的定位（[M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)）

**Hflash** 是本项目同步维护并独立开源的高速工业过程仿真引擎与基准套件，承担“训练场 + 隔离考场”双重角色：

- **训练池（纯前向黑盒调用，`torch.no_grad()`）**：75% 为跨 12×5、24×10、48×20 的 9 类高难随机过程族（长纯滞后、反向响应、强非线性、4–12 倍带宽突发不可测负荷冲击、硬约束边界与 10% 传感器/执行器故障），25% 为 18 类微分方程开发机理装置（四水箱、pH 中和、放热 CSTR、蒸发器、精馏塔、压缩机等）；
- **隔离考场**：内置 14 类永久留出机理装置与 6 类大型工业考题，由运行时守卫硬隔离、永不进入训练；在 Hflash 之外另配独立商业级动态仿真 NeqSim 3.30 与 DWSIM 10.3 作最终零样本验收。

### 2. 部署端：单一独立神经网络（`aio/seqnet.py`，约 1.31 亿参数）

1. **无量纲共享编码**：每个被控变量/可测扰动（12 维）与阀门（6 维）经共享编码器映射为 768 维向量，一套权重原生适配任意回路规模；常规配对仅作可选注意力偏置。
2. **12 层时空交替 Transformer 主干**（宽 768、12 头、RoPE、QK-Norm、KV Cache）：每层串联 128 步因果时间注意力、跨越 1–64 步 8 档延迟的多滞后跨通道注意力（对齐大纯滞后）、同刻全通道交互注意力（多变量解耦与约束让步），以及前馈网络（宽 3,072）。
3. **两条长时递推记忆**：
   - **每通道多尺度指数移动平均（EMA，4–2,048 步）**：捕捉慢积分液位趋势与装置老化并回馈至输入层；
   - **在线线性注意力耦合记忆（DeltaNet）**：仅凭公开仪表逐拍 $O(1)$ 追踪各阀对各读数的因果增益与延迟管道内的在途动作，配备 **Cauchy 抗离群滤波**抵御突发不可测负荷冲击，并在已知正反作用时启用**稳态方向护栏**（同时保留快通道以兼容反向响应）。
4. **直接动作输出头**：经自适应步幅缩放与 `tanh` 速率限幅直接输出各阀门下一步增量，部署态不含 PID、辨识或 MPC 求解器。

### 3. 训练端：零可微黑盒两阶段主线（`aio/nodiff_train.py`，`aio/nodiff_env.py`）

项目已彻底放弃“穿过可微仿真器做截断反传”，全面采用**零可微黑盒采样 + 并行序列学习**：

- **采样与学习解耦**：Hflash 全程纯前向运行并记录各步仪表报文与记忆快照，GPU 侧经 `steps_parallel` 将整段 `(B, T)` 序列一次性送入 Transformer（FlashAttention / SDPA）高效更新。
- **阶段 A · 在线 DAgger 纠偏**：85% 由模型自己闭环运行 + 15% 由老师带跑；仅在告知配对回合（75%）模仿**只看公开仪表**的训练期 MPC 老师（绝不偷看隐藏负荷真值），对大冲击与持续余差加权；盲控回合（25%）绝不模仿老师。
- **阶段 B · 384 步长视野非对称 PPO**：从阶段 A 的 100% 零跳停权重热启动，在 384 步视野（$\gamma = 0.995$）上直接优化未扭曲的真实控制代价与吸收态跳停悬崖惩罚，采用零截断偏置双裁剪 PPO、对阶段 A 的轻量 KL 锚点，以及**仅训练期使用的非对称价值网络（Critic）**（同时读取物理真值与阀门试探状态，让盲控下的安全试阀获得正向优势，部署时彻底移除）。
- **多卡协同**：云端 96 GB GPU 与本地 RTX 5090 / RTX 4090 采用 Muon + AdamW 与 DiLoCo 周期权重合并并行推进。

---

## 代码结构

| 目录 / 文件 | 说明 |
|---|---|
| `aio/seqnet.py` | 端到端时空 Transformer 控制网络（多滞后注意力、EMA 长记忆、抗离群 DeltaNet 耦合记忆与 `steps_parallel` 并行通道） |
| `aio/nodiff_train.py`、`aio/nodiff_env.py` | 零可微黑盒两阶段训练器（Online DAgger、384 步非对称 PPO、公开仪表 MPC 老师、非对称 Critic 与零泄漏隔离守卫） |
| `aio/net.py`、`aio/interface.py`、`aio/frame.py` | 公开无量纲接口编码、正反作用镜像、模型加载与部署 `Controller` |
| `hflash/` | 独立开源工业过程仿真引擎与基准套件（同步镜像至 [M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)） |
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

### 2. 本地安装、校验与黑盒训练

```bash
pip install -e ".[test]"
python -m hflash.bench check
pytest tests/test_nodiff_train.py tests_hflash/test_core_and_engine.py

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
