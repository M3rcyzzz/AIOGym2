# AIOGym2

[English](README.md) | **简体中文**

AIOGym2 用闭环仪表历史训练多变量过程控制策略。模型输出操纵量增量，具体含义由仿真装置决定。例如，TEP 和 VAM 保留底层调节回路，模型可以调整这些回路的设定值。项目结果来自仿真。

[研究进展](https://m3rcyzzz.club/aio/) · [Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · [Hflash](https://github.com/M3rcyzzz/Hflash)

## 公开版 AIO1 推理

当前公开版本为 `AIO M.2.30M.OmniPlan`（约 3,040 万参数）。公开的 `encode` 接口支持任意数量的受控变量与操纵量，默认采用工程量单位（`units="physical"`，化验延时可显式传 `age_seconds` 或 `age_steps`）。以下示例计算第一步，后续各步沿用同一个控制器并传入上一步的实测值、设定值和实际指令。

```bash
python -m pip install torch numpy safetensors huggingface_hub
```

```python
from huggingface_hub import snapshot_download
import sys
import numpy as np

path = snapshot_download("M3rcyzzz/AIO1")
sys.path.insert(0, path)
import modeling_aio as M

net = M.load(device="cpu")
ctl = M.Controller(net)

y = np.array([0.48, 0.53])
sp = np.array([0.5, 0.5])
u = np.array([0.5])
du_max = np.array([0.05])
packet = M.encode(
    values=y, previous=y, target=sp, last_target=sp,
    scale=np.ones(2), lower=sp-0.2, upper=sp+0.2, tracking=np.ones(2),
    command=u, last_command=u, u_low=np.zeros(1), u_high=np.ones(1),
    slew=du_max, pairing=[0], dt=60.0, sign=[1],
)
move = ctl.step(packet)
u_next = np.clip(u + move[:len(u)] * du_max, 0.0, 1.0)
print(u_next)
```

## 输入输出结构规范

AIO 以纯**工程量单位**（`°C`、`MPa`、`t/h`、`m³/h`、`%`、`rpm`）与工厂 DCS/SCADA 对接，**无需装置机理模型**（不要求传递函数、增益、时间常数或纯滞后）；现有安全联锁（SIS/ESD）、DCS 限幅与操作员权限始终保持独立。

| 方向 | 接口分组 | 工厂 / DCS 工程信号 |
|---|---|---|
| **输入** | **CV**（受控变量） | 位号、工程单位、实测值（`PV`）、单点设定值或允许区间 `[lo, hi]`、容差/死区、优先级、时间戳与化验延时、数据有效性/质量 |
| **输入** | **MV**（操作变量） | 位号、单位、执行方式（PID 设定值、直控阀门/执行机构、变频器，支持同装置混用）、操作上下限 `[u_lo, u_hi]`、单周期最大步长 `Δu_max`、控制权/手自动、饱和状态，以及**严格分离的三类信号**：请求值 `requested`、DCS 实际接受值 `accepted`、实到反馈值 `actual` |
| **输入** | **DV**（可测扰动，可选） | 只读可测扰动：位号、单位、`PV`、时间戳/延时、有效性 |
| **输入** | **工厂历史数据** | 交接时按位号拉取的因果闭环历史（含有效性、时间戳、权限、限幅命中与指令接受记录），无需现场阶跃测试 |
| **输入** | **极简 CV–MV 关系表**（可选） | 每对仅 3 个字段：`may_couple`（是否可能关联）、`direction`（`+`/`−`/`unknown`——严格表示从**实际写点到主 CV 的闭环有效作用方向**，区别于裸执行机构方向或内环 PID 正反作用）、`direction_known`（方向是否已知）；未认证或耦合不明确的通道保持 `unknown` |
| **输出** | **联合 MV 调整建议** | 受限步长 `Δu_j ∈ [-Δu_{j,max}, +Δu_{j,max}]` 与目标建议值，严格锚定在上一次 **DCS 实际接受值**上：$u_{j,t}^{\text{suggest}} = \operatorname{clip}(u_{j,t-1}^{\text{accepted}} + \Delta u_j,\; u_{j,\text{lo}},\; u_{j,\text{hi}})$ |
| **输出** | **失效安全拒绝 / 保持（`Δu = 0`）** | 前次指令未获 DCS 确认（`in-flight unconfirmed`）、控制权撤销或就地/手动、关键 CV 过期或坏点、写窗关闭或执行机构硬阻塞、输入非有限或畸形时强制归零拒绝写入；串级 PID 设定值（`pid_sp`）保持设定值时内环继续调节，直控阀门/执行机构（`direct`）严格为**保持写点不变（`Δu = 0`）**（非在位 PID 调节） |

默认与可选（opt-in）字段约定：仿真公开观测默认保持锁定 `v1`/`v2`/`v3` 字段不变（`include_wp_dir_prior=False`），流水线增量默认锚定在当前生效值（`pipelined_delta_base="effective"`，`env_version="hflash-wiring-v1"`）；可选写点方向披露（`mv_wp_dir_known`、`mv_wp_dir_provenance`）、单通道委托覆盖率（`takeover_mv_coverage_pct`、`issuable_opportunity_coverage_pct`、`whole_plant_cost`）及可选 `pipelined_delta_base="last_sent_when_pending"`（`env_version="hflash-wiring-v2-pipelined-last-sent"`）详见下方完整规范（`aio.control/v1` 现场点表未新增 schema 字段）。

完整规范文档：
- 工业工程输入输出规范：[docs/io-spec.zh-CN.md](docs/io-spec.zh-CN.md) · [English](docs/io-spec.md)
- 现场通信协议与 JSON Schema（`aio.control/v1`）：[docs/aio-control-v1.md](docs/aio-control-v1.md) · [docs/aio-control-v1.schema.json](docs/aio-control-v1.schema.json)

## 本地运行

按设备安装 [PyTorch](https://pytorch.org/get-started/locally/)，在仓库根目录执行 `python -m pip install -e ".[test]"`，再用 `python -m hflash.bench check` 检查仿真器。

M.2/M.3 训练可用 `--select-by dev --dev-val-every 40 --eval-every 0` 在开发集上选取 `best.pt`，同时关闭基准评测。默认配置使用基准分选模型，参与选模的成绩不能当作独立测试结果。题包说明见[评测指南](docs/aiogym-bench.zh-CN.md)。代码中的历史文档引用可用 `git show 5e4ec9eb:docs/sim.md` 这类命令查看。

训练只在选定赛道全部通过输入校验后更新基准最佳分。旧参考表缺少当前摘要时，请保留旧目录，在新目录运行 `python scripts/build_h5_v2_refs.py --out PATH`，训练时指定 `--refs-dir PATH/refs`。续训仍可加载旧权重，评测条件不一致时会重新记录最佳分。

## 结构

`aio/` 包含控制策略网络与强化学习训练入口，`hflash/` 包含批量过程仿真与 `AIOGym Bench`，`release/` 用于导出独立推理包。

[MIT License](LICENSE)
