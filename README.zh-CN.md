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

控制器仅消费严格因果的公开装置仪表与操作约束信号，支持任意规模（`N_cv × N_mv × N_dv`，从 `1×1` 单回路到 `48×20+` 全厂装置）及混合执行层级（`direct_actuator`、`built_in_sp`、`outer_pi_sp` / `pid_sp` 与 `direct`）。严禁输入装置机理方程、传递函数、真实增益/纯滞后、隐藏干扰、仿真器内部对象及商业价格/工单字段。

### 公开输入

| 通道 / 分组 | 必需 / 可选公开字段 | 说明 |
|---|---|---|
| **CV**（受控变量） | 实测值 `pv`、目标值 `target` 或区间 `[lo, hi]`、容差/带宽 `tol` / `band`、优先级/权重 `priority` / `zone_weight`、有效标志 `cv_known`、延时 `cv_age`、上下限启用标志 `lo_active` / `hi_active` | 支持工程量（`units="physical"`，`cv_age` 为秒）与 `units="normalized"`；无效量测置 `0` 屏蔽 |
| **MV**（严格区分三信号） | **请求指令**（`command` / `sent` / `mv_req`）、**DCS 接受/生效值**（`applied` / `mv_pos`）、**实际执行反馈**（`actual` / `mv_achieved`，可选）；以及上下限 `[u_lo, u_hi]`、单步限幅 `Δu_max`、饱和标志 `mv_sat` | 下一步动作始终锚定在 **DCS 接受值** `u_accepted`；仅当与写入点同量纲（`mv_ach_same_dim`）时计算 `actual` 差值，`pid_output` 独立存放 |
| **DV**（可测干扰） | 实测值 `pv`、有效标志 `cv_known`、延时 `cv_age`（可选） | 只读输入（`is_dv = 1`、控制权重为 `0`、关系先验 `[0, 0, 1]`） |
| **CV–MV 关系先验** | 可选 `(C, M, 3)` 三元组 `[possible_link, signed_dir, dir_known]`（`[1, ±1, 1]` 已知方向，`[1, 0, 0]` 方向未知，`[0, 0, 1]` 无耦合 / DV） | 仅需粗粒度定性方向，无需传递函数、增益幅值或纯滞后；未知方向由闭环历史在线推断 |
| **写权与时序元数据** | 周期 `dt`（`period_s`）、写权 `mv_write_auth`（`write_allowed`, `mode`）、写窗 `mv_write_window_open`（`period_ticks`）、确认状态 `mv_confirmed` / `ack`、发文资格 `mv_issue_eligible`、`in_flight_policy` | 统一编码为单位不变的 `ObsV2` 张量（`25` 维 CV、`16` 维 MV、`3` 维通道对先验） |

### 控制输出与安全门控

- **策略输出**：对每个 MV 输出联合归一化增量 `a_j ∈ [-1, 1]`，由单个纯神经权重文件（`actor.pt` / `best.pt`，`weights_only=True`，不含 critic/aux/search 键、无部署公式）直接前向推理产生。
- **目标执行公式**（始终锚定在 DCS 接受值 `u_{j,t-1}^{accepted}`，绝不在未确认请求上盲目叠加）：

$$u_{j,t} = \operatorname{clip}\!\left(u_{j,t-1}^{\text{accepted}} + a_j \cdot \Delta u_{j,\max},\; u_{j,\text{lo}},\; u_{j,\text{hi}}\right)$$

- **确定性失效安全门控**：写权撤销、就地/手动模式、在途指令未确认或阻塞、写窗关闭、上下限冲突、非有限输入/输出，或关键量测缺失/超龄时，强制归零（`a_j = 0`）或拒绝写入（`status="unavailable"` / `"hold"`）。独立装置安全联锁（SIS/ESD）与 DCS 底层回退机制保持强制独立。

完整规范文档：
- 端到端输入输出与 `ObsV2` 张量规范：[docs/io-spec.zh-CN.md](docs/io-spec.zh-CN.md) · [English](docs/io-spec.md)
- 现场接入协议与 JSON Schema：[docs/aio-control-v1.md](docs/aio-control-v1.md) · [docs/aio-control-v1.schema.json](docs/aio-control-v1.schema.json)

## 本地运行

按设备安装 [PyTorch](https://pytorch.org/get-started/locally/)，在仓库根目录执行 `python -m pip install -e ".[test]"`，再用 `python -m hflash.bench check` 检查仿真器。

M.2/M.3 训练可用 `--select-by dev --dev-val-every 40 --eval-every 0` 在开发集上选取 `best.pt`，同时关闭基准评测。默认配置使用基准分选模型，参与选模的成绩不能当作独立测试结果。题包说明见[评测指南](docs/aiogym-bench.zh-CN.md)。代码中的历史文档引用可用 `git show 5e4ec9eb:docs/sim.md` 这类命令查看。

训练只在选定赛道全部通过输入校验后更新基准最佳分。旧参考表缺少当前摘要时，请保留旧目录，在新目录运行 `python scripts/build_h5_v2_refs.py --out PATH`，训练时指定 `--refs-dir PATH/refs`。续训仍可加载旧权重，评测条件不一致时会重新记录最佳分。

## 结构

`aio/` 包含控制策略网络与强化学习训练入口，`hflash/` 包含批量过程仿真与 `AIOGym Bench`，`release/` 用于导出独立推理包。

[MIT License](LICENSE)
