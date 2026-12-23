# AIO 输入输出结构规范

[English](io-spec.md) | **简体中文**

本文档定义 AIO 多变量控制策略、`hflash` 仿真环境与现场适配器共同遵循的输入、输出、执行门控与部署权重规范。文中所有字段名、张量形状、单位约定、门控规则与权重校验约束均与当前代码实现严格一致。

相关文档：
- 现场接口契约（JSON/YAML 点表、因果事件流、方向限步与网格量化）：[docs/aio-control-v1.md](aio-control-v1.md) · [docs/aio-control-v1.schema.json](aio-control-v1.schema.json)
- 仿真器与基准评测接口：[docs/hflash.zh-CN.md](hflash.zh-CN.md) · [docs/aiogym-bench.zh-CN.md](aiogym-bench.zh-CN.md)

---

## 1. 设计原则与零泄漏信息边界

控制器定位为**纯粹的因果过程控制优化器**，仅消费公开可见的装置仪表与操作约束历史，不依赖装置机理方程、阶跃辨识模型或部署期手写控制律。

### 1.1 允许输入与严格禁止项

| 类别 | 允许的公开输入 | 严格禁止项 |
|---|---|---|
| **过程量测** | 因果受控量测值（`pv`）、量测有效标志（`cv_known` / `quality`）、量测延时 / 化验滞后（`cv_age`）、只读可测干扰（`dv`） | 隐藏内部状态、不可测干扰真值、未来时刻量测、延迟化验点回填历史 |
| **控制目标** | 设定值目标（`cv_target`）、区间上下限（`[cv_lo, cv_hi]` 及启用标志 `cv_lo_active` / `cv_hi_active`）、容差带宽（`cv_tol`）、优先级/权重（`cv_priority`, `cv_zone_weight`）、可选因果预告目标（`ScheduleLedger`） | 商业单价（`price` / 能耗价格）、商业工单语义（`work_order`）、商业调度 SLA |
| **执行与约束** | MV 请求指令、DCS 生效接受值、可选实际执行/内环反馈、运行限幅 `[mv_lo, mv_hi]`、单步速率限幅（`mv_slew`, `mv_slew_nom`）、控制写权、采样写窗、确认/在途状态、饱和标志 | 真实阀特性曲线、粘滞/摩擦参数、未公开的上游限供上限、仿真器内部对象（`ProcessBatch`, `SimState`, `ExternalPlantSpec`） |
| **过程拓扑** | 可选粗粒度定性 CV–MV 关系先验 `(possible_link, signed_dir, dir_known)`（仅限决策时刻已因果已知） | 装置 ODE/DAE 方程、传递函数、增益幅值、时间常数、纯滞后参数、RGA 矩阵 |

### 1.2 凡能自算绝不外传原则

凡可由原始 DCS 信号、点表量程或控制器自身记忆推算的特征，均在编码器或适配器内部计算，不要求现场手工维护：
- 上一步归一化请求 `mv_req` 由控制器内部记忆（或在回放/影子模式下按 `sent` / 已确认建议 / `(u_acc[t] - u_acc[t-1]) / slew` 因果推导）。
- 通道中心与半宽、一阶/二阶差分（`dy`, `d2y`, `dref`, `du`）、卡死传感器指示（`is_flat`）、执行滑移（`act_slip`）以及由上下限是否有限/为空推断的启用标志，均由内部自动计算。

---

## 2. 通道抽象与可变规模拓扑（`N_cv × N_mv × N_dv`）

接口采用**可变规模集合抽象**，同一模型与协议可覆盖从 `1×1` 单回路到 `48×20+` 全厂级多变量装置，不包含任何固定通道索引嵌入：

- **通道轴组织**：
  - 在现场接口（`aio.control/v1`）中，点表显式区分 `cv`（受控变量）、`mv`（操纵变量）与可选 `dv`（只读可测干扰）三段。
  - 在公开步张量（`Obs` 与 `ObsV2`）中，受控 CV 与只读 DV 共用 CV 轴（`C = N_cv_ctrl + N_dv`，`M = N_mv`）。DV 行通过 `cv_is_dv = 1`（`is_dv = 1`）、`is_zone = 0`、`cv_weight = 0` 以及先验 `[0, 0, 1]` 明确标识。
- **槽位置换等变性（`S_C × S_M`）**：
  - 任意重排 CV 行（`row_perm`）或 MV 列（`mv_perm`）时，`hflash.protocol.obs.apply_permutation` 会同步置换所有一维通道数组与 `(C, M)` 配对/先验矩阵；策略输出动作具备严格置换等变性，经 `unpermute_action` 还原至装置规范 MV 顺序。
- **混合执行层级支持**：
  - 同一装置的不同 MV 通道可自由混合直控执行器与串级调节回路设定值写入点：
  - 仿真器接线角色（`hflash.wiring.WiringRole`）：
    - `direct_actuator`：直接写入终控执行机构（阀位/驱动）。
    - `built_in_sp`：写入装置内置底层调节回路的设定值端口。
    - `outer_pi_sp`：写入外挂内环 PI 的设定值端口（拥有独立的写入点坐标系与上下限）。
    - `unknown`：未声明或未认证的写入点角色。
  - 现场接口（`aio.control/v1`）：`mv.<id>.kind ∈ {"pid_sp", "direct"}`。
  - 神经网络可统一编码所有 MV 角色，而仿真器与现场适配器严格区分每个通道的写入地址、工程单位、生效基准、回读同量纲性、限幅、写窗与控制权。

---

## 3. 公开步输入规范（`Obs` / `ObsV2`）

### 3.1 MV 三信号严格分离

每个 MV 通道 `j` 必须严格区分以下三个物理量，严禁混用：

| 物理量 | 含义 | `aio.control/v1` | `hflash` `Obs` | `ObsV2` 输入 | 控制语义 |
|---|---|---|---|---|---|
| **1. 请求指令**（`u_cmd`） | 上层控制器发出或请求写入的目标 | 写地址 `command` + 事件 `<id>.sent` | 上一步请求动作 / `mv_req` | `mv_req ∈ [-1, 1]` | 仅记录上层历史请求；**绝不**用于未确认动作的盲目叠加 |
| **2. DCS 接受/生效值**（`u_acc`） | DCS/PLC 实际采纳并当前生效的给定或指令 | 事件 `<id>.applied` | `mv_pos`（接线模式下为 `mv_write_point_pos`） | `mv_acc`（及 `mv_prev_acc`） | 计算下一步 `u_{j,t}` 的**唯一基准** `u_{j,t-1}^{accepted}` |
| **3. 实际执行反馈**（`u_act`） | 实际阀位回读或底层内环 PV 实测 | 事件 `<id>.actual`（含 `actual_source`） | `mv_achieved` / `mv_actual`（接线模式下为 `mv_write_point_achieved`） | `mv_ach`, `mv_ach_ok` | 仅在与 `u_acc` 同量纲时用于观测滞后、卡涩与执行滑移（`act_slip`） |

附加回读约束：
- **内环 PID 输出（`pid_output`）** 与 `applied` 严格分离，绝不能冒充写入基准。
- **同量纲校验**：仅当 `u_acc` 与 `u_act` 物理量纲一致时（接线 `Obs` 中 `mv_ach_same_dim = 1`，`aio.control/v1` 中 `gap_subtractable = True`），才允许计算 `u_acc - u_act`。例如 `pid_sp`（单位 `t/h`）通道上的 `valve_position`（单位 `%`）回读绝不做差值，此时 `mv_ach_ok = 0`。`aio.control/v1` 适配器支持严格区分大小写的 SI 线性单位换算（如 `kg/h` ↔ `t/h`、`kW` ↔ `MW`）。

### 3.2 公开观测字典（`hflash.protocol.obs.Obs` 与 `PublicSpec`）

`hflash.observe(batch, state, k, units=..., obs_version=...)` 输出语义字典 `Obs`，配合静态通道描述 `PublicSpec`（`ncv`, `nmv`, `dt`, `row_names`, `mv_names`, `units`, `paired`, `permuted`, `row_perm`, `mv_perm`, `cv_units`, `mv_units`）。支持无批维 `(C,)` / `(M,)` 与批维 `(B, C)` / `(B, M)` 的 NumPy 数组或 PyTorch 张量。

#### 版本化 `Obs` 字段档位

| 档位 | 键数 | 声明能力 | 新增键 |
|---|---:|---|---|
| `v1` | 26 | 基础 CV/MV/配对/周期 | 16 个 CV 键 + 8 个 MV 键 + `pairing` + `dt` |
| `v2` | 28 | `bound_active` | + `cv_lo_active`, `cv_hi_active` |
| `v3`（默认） | 34 | `bound_active`, `mv_feedback`, `mv_lim_conflict` | + `mv_achieved`, `mv_prev_achieved`, `mv_sat`, `mv_ach_known`, `mv_prev_ach_known`, `mv_lim_conflict` |

#### 核心 `Obs` 字段表（`obs_version="v3"`）

| 分组 | 字段名 | 形状 | 语义与取值 |
|---|---|---|---|
| **CV 量测与目标** | `cv_value`, `cv_prev` | `(..., C)` | 当前与上一步 CV 量测值（`cv_known == 0` 时置 `0` 防止泄露） |
| | `cv_target`, `cv_prev_target` | `(..., C)` | 当前与上一步设定值/参考中心（归一化模式下当前目标为 `0`） |
| | `cv_lo`, `cv_hi` | `(..., C)` | 运行/区间下限与上限 |
| | `cv_band`, `cv_tol` | `(..., C)` | 宏观 CV 尺度（`cv_band`）与真实容差带宽（`cv_tol`） |
| **CV 掩码与元数据** | `cv_mask` | `(..., C)` | 有效通道掩码 `{0, 1}` |
| | `cv_is_tracked`, `cv_is_zone`, `cv_is_dv` | `(..., C)` | 通道类型标志 `{0, 1}`（设定值跟踪、区间约束、只读 DV） |
| | `cv_known` | `(..., C)` | 量测有效标志 `{0, 1}`（坏点或带标丢包时为 `0`） |
| | `cv_age` | `(..., C)` | 量测/化验延时（`units="normalized"` 时为步数，`units="physical"` 时为秒 `age * dt`） |
| | `cv_priority`, `cv_zone_weight` | `(..., C)` | 非负跟踪优先级与区间权重（DV 为 `0`） |
| | `cv_lo_active`, `cv_hi_active` | `(..., C)` | 显式下/上限启用标志 `{0, 1}`（`v2`+） |
| **MV 状态与限幅** | `mv_pos`, `mv_prev_pos` | `(..., M)` | 当前与上一步 DCS 接受/生效位置 |
| | `mv_lo`, `mv_hi` | `(..., M)` | 当前 MV 运行下限与上限 |
| | `mv_slew`, `mv_slew_nom` | `(..., M)` | 单步可达步长 `min(slew, mv_hi - mv_lo)` 与动作 `1.0` 名义步长 `slew` |
| | `mv_mask` | `(..., M)` | 有效 MV 掩码 `{0, 1}`（钉死通道 `mv_lo == mv_hi` 仍保持 `1`） |
| **MV 反馈（`v3`）** | `mv_achieved`, `mv_prev_achieved` | `(..., M)` | 实际执行器/内环回读（未暴露时回退为 `mv_pos`/`mv_prev_pos` 且 `known=0`） |
| | `mv_ach_known`, `mv_prev_ach_known` | `(..., M)` | 回读有效标志 `{0, 1}` |
| | `mv_sat` | `(..., M)` | 方向饱和标志 `{-1, 0, +1}` |
| | `mv_lim_conflict` | `(..., M)` | 限幅冲突标志 `{0, 1}` |
| **结构与时钟** | `pairing` | `(..., C, M)` | 定性 CV–MV 连接矩阵 `{0, 1}`（`unpaired=True` 时清零） |
| | `gain_sign` | `(..., M)` | 粗粒度 MV 方向符号 `{-1, 0, +1}`（`unpaired=True` 或未认证 `outer_pi_sp` 时清零） |
| | `dt` | `()` 或 `(B,)` | 决策周期（秒，`> 0`） |

#### 坐标模式：`units="physical"` 与 `units="normalized"`

- **`units="physical"`**：CV 与 MV 保持工程量单位（`°C`、`kPa`、`t/h`、`%` 等），`cv_age`（及 `mv_actual_age`）单位为**秒**（`age_steps * dt`）；无效量测（`cv_known == 0`）仍屏蔽为 `0`。
- **`units="normalized"`**：
  - CV 以 `target` 为中心、`scale`（跟踪 CV 为 `band`，区间/DV 为半宽）归一化：`cv_value = (y - target) / scale`、`cv_target = 0`、`cv_band = 1`、`cv_tol = tol / scale`、`cv_age = age_steps`。
  - MV 将区间宽度与数值分母解耦，保证钉死通道（`u_lo == u_hi`）数值稳定：
    ```text
    width  = max(0, u_hi - u_lo)
    span   = max(width, max(slew / 64, 1e-9))
    radius = width / span                  # 正常区间为 1，钉死区间为 0
    mv_pos = 2 * (u - u_lo) / span - radius
    mv_lo  = -radius,   mv_hi = +radius
    mv_slew = 2 * min(slew, width) / span,   mv_slew_nom = 2 * slew / span
    ```
- `ObsV2` 编码器与 `AIOM5PublicController` 在 `"physical"` 与 `"normalized"` 之间满足严格的**仿射尺度与平移不变性**（动作差异 `< 1e-5`）。

#### 可选与接线公开字段

当启用编译接线（`batch.wiring_spec`）、独立回读配置、因果预告计划或坐标帧指纹时，`Obs` 附带以下公开键：

- **接线权限与写窗**（带 `*` 的 9 个键属于 `WIRED_PUBLIC_OBS_REQUIRED_KEYS`）：
  - `mv_write_auth`*（`{0, 1}`：通道有效、具远控写权且非就地手动）
  - `mv_write_window_open`*（`{0, 1}`：`(k % period_ticks) == 0`）
  - `mv_confirmed`*（`{0, 1}`：最近确认健康、未超时、非 `unconfirmed` 策略且有写权）
  - `mv_issue_eligible`*（`{0, 1}`：`mv_write_auth & mv_write_window_open & last_ack_ok & ~pending_timed_out & ~single_in_flight_blocked & ~is_unconfirmed`）
  - `mv_pending_count`（在途指令数）、`mv_pending_timed_out`（`{0, 1}`）
- **接线写入点坐标与回读**：
  - `mv_ach_same_dim`*（`{0, 1}`：回读与写入点同物理量纲）
  - `mv_write_point_pos`*、`mv_write_point_prev_pos`、`mv_write_point_lo`*、`mv_write_point_hi`*、`mv_write_point_slew`、`mv_write_point_slew_nom`*
  - `mv_write_point_achieved`、`mv_write_point_prev_achieved`、`mv_write_point_sp_readback`、`mv_write_point_prior_known`
  - `mv_sp_readback`、`mv_sp_readback_known`、`mv_prev_sp_readback`、`mv_prev_sp_readback_known`
- **解耦回读**：`mv_actual`、`mv_actual_known`、`mv_actual_age`（对应 `ReadbackSource ∈ {"actuator_pos", "sp_readback", "pid_output", "none"}` 与 `ReadbackMode ∈ {"normal", "none", "stale", "delayed"}`）。
- **逐对方向覆盖**：`pair_sign` `(..., C, M)` ∈ `{-1, 0, +1}`（存在时优先于 `pairing * gain_sign`）。
- **因果预告计划**：`cv_sched_delta`、`cv_sched_tau_s`、`cv_sched_valid` `(..., C, K)`（默认 `K = 2`，来自 `ScheduleLedger`，`status ∈ {"confirmed", "forecast", "revoked", "unknown"}`，严格满足 `available_time_s <= now_s`）。
- **坐标帧指纹**：`cv_frame_id`、`mv_frame_id`（`int64` 63 位确定性 SplitMix64 指纹）。

### 3.3 可选 3 字段 CV–MV 关系先验（`(B, C, M, 3)`）

`build_prior_v2_from_public_obs`（`aio/m4/m5_controller.py`）与 `ControlV1Session._causal_prior`（`aio/m4/control_v1.py`）将可选工程拓扑编码为形状 `(B, C, M, 3)` 的 `float32` 张量 `prior`（`F_PRIOR_V2 = 3`）。每对 `(CV, MV)` 的 3 个字段为 `[possible_link, signed_dir, dir_known]`（语义即 `[may_couple, sign, sign_known]`）：

| 先验三元组 `[possible_link, signed_dir, dir_known]` | 含义 | 来源 |
|---|---|---|
| `[1, +1, 1]` | 有效 CV–MV 对，已知正向稳态作用（`+1`） | 显式声明 `direction: "positive"` 或正向 `pair_sign` / `gain_sign` |
| `[1, -1, 1]` | 有效 CV–MV 对，已知负向稳态作用（`-1`） | 显式声明 `direction: "negative"` 或负向 `pair_sign` / `gain_sign` |
| `[1,  0, 0]` | 有效 CV–MV 对，作用方向未知（由闭环激励历史在线推断） | 盲配对模式、未声明交叉项、`direction: "unknown"` 或未认证 `outer_pi_sp` |
| `[0,  0, 1]` | 确认无直接操纵耦合 | DV 行（`is_dv = 1`）、未启用通道或显式 `connected: false` |

规则：
- 不需要也不消费任何增益幅值、传递函数、时间常数或纯滞后参数。
- 在 `aio.control/v1` 中，带有 `known_at > as_of` 的链接在 `as_of` 到达前严格不可见。
- 对于接线 `outer_pi_sp` 或 `unknown` 写入点，除非显式认证（`prior_direction_certified=True` 且 `certified_gain_sign ∈ {-1, +1}`），绝不直接暴露底层执行器符号。

### 3.4 神经网络观测张量规范（`aio.m5.obs_contract/v2` / `ObsV2`）

`aio/m4/obs_v2.py`（`OBS_CONTRACT_V2_VERSION = "aio.m5.obs_contract/v2"`）将公开信号编码为单位不变、纯设备端 `float32` 张量（`ObsV2Step`），并维护因果通道状态（`ObsV2State`）。输入为 `float64` 时内部几何采用 `float64` 计算以保证工程量与归一化坐标的精确不变性。

大偏离采用平滑奇对称压缩 `symlog(x) = sign(x) * log(1 + |x|)`（无硬截断饱和）。

#### `ObsV2Step` 张量包（均为 `float32`）

| 张量名 | 单步形状 | 序列形状 | 语义 |
|---|---|---|---|
| `cv_feat` | `(B, C, 25)` | `(B, T, C, 25)` | CV/DV 通道特征向量（`F_CV_V2 = 25`） |
| `mv_feat` | `(B, M, 16)` | `(B, T, M, 16)` | MV 通道特征向量（`F_MV_V2 = 16`） |
| `dy_innov` | `(B, C)` | `(B, T, C)` | 卡死门控一阶新息 `dy_tol * (1 - is_flat)` |
| `d2y_innov` | `(B, C)` | `(B, T, C)` | 卡死门控二阶新息 `d2y_tol * (1 - is_flat)` |
| `du_innov` | `(B, M)` | `(B, T, M)` | 名义步长单位下的已接受 MV 增量，限幅 `[-10, 10]` |
| `cv_mask`, `mv_mask` | `(B, C)`, `(B, M)` | `(B, T, C)`, `(B, T, M)` | 有效通道掩码 `{0, 1}` |
| `is_dv`, `is_flat`, `log_stiff`, `cv_weight`, `err_eff`, `viol_lo`, `viol_hi` | `(B, C)` | `(B, T, C)` | 供路由与记忆头直接读取的 CV 关键标量 |
| `mv_auth` | `(B, M)` | `(B, T, M)` | 写权限 / 发文资格 `{0, 1}` |

在时序历史缓存（`M5Policy.hist_ring`）中，`mv_feat`（16 维）右侧补零至 `_HIST_TOKEN_DIM = max(F_CV_V2, F_MV_V2) = 25`，形成统一的 `(B, C + M, W, 25)` 通道 Token 张量。

#### CV 通道特征表（`CV_V2_FIELDS`，25 维）

| 索引 | 字段名 | 计算公式 / 语义 | 范围 / 说明 |
|---:|---|---|---|
| 0 | `err_eff` | 设定值 CV：`symlog((ref - val) / tol_safe)`；区间 CV：`viol_lo - viol_hi`（区间内严格为 `0`） | `cv_ok=0` 或 DV/未启用时为 `0` |
| 1 | `err_scale` | `symlog((ref_center - val) / scale_use)`（受 `ok_ctrl` 门控） | 宏观偏差（`scale_use` 单位） |
| 2 | `viol_lo` | 下限启用且 `ok_ctrl` 时为 `symlog(relu(lo_eff - val) / tol_safe)` | `>= 0` |
| 3 | `viol_hi` | 上限启用且 `ok_ctrl` 时为 `symlog(relu(val - hi_eff) / tol_safe)` | `>= 0` |
| 4 | `marg_lo` | 下限启用且 `ok_ctrl` 时为 `symlog(relu(val - lo_eff) / tol_safe)` | `>= 0`（距下限裕度） |
| 5 | `marg_hi` | 上限启用且 `ok_ctrl` 时为 `symlog(relu(hi_eff - val) / tol_safe)` | `>= 0`（距上限裕度） |
| 6 | `dy_tol` | 前后均有效时 `symlog((val - prev_val) / tol_safe)` | 因果一阶差分 |
| 7 | `dy_scale` | 前后均有效时 `symlog((val - prev_val) / scale_use)` | 宏观因果一阶差分 |
| 8 | `d2y_tol` | 连续两步有效时 `symlog(dy_tol_raw - prev_dy_tol)` | 因果二阶差分（积分过程线索） |
| 9 | `dref_tol` | 设定值 CV 上 `symlog((ref - prev_ref) / tol_safe)` | 因果目标阶跃/斜坡变化 |
| 10 | `lo_rel` | 下限启用时 `symlog((lo_eff - ref_center) / scale_use)` | 下限未启用时为 `0` |
| 11 | `hi_rel` | 上限启用时 `symlog((hi_eff - ref_center) / scale_use)` | 上限未启用时为 `0` |
| 12 | `tol_norm` | `clamp(tol_safe / scale_use, 1e-4, 10.0) * cv_mask` | 保留真实区间刚度（`tol / zone_half`） |
| 13 | `log_stiff` | 双侧区间上 `log(clamp(zone_half / tol_safe, 1, 300)) / log(300)`，其余为 `0` | `[0, 1]` |
| 14 | `y_in_zone` | 区间 CV、`cv_ok=1` 且位于已启用 `[lo_eff, hi_eff]` 内时为 `1` | `{0, 1}` |
| 15 | `is_flat` | 连续卡死平滑检测，跨 `flat_run_horizon = 8` 步（`\|dy\|/scale <= 1e-4` 满权重，`>= 4e-3` 归零） | `[0, 1]`，冷启动为 `0` |
| 16 | `cv_age_norm` | `log1p(age_steps) / 5.0 * cv_mask`（`units="physical"` 时 `age_steps = cv_age / dt`） | `>= 0` |
| 17 | `cv_ok` | 量测有效掩码（`cv_known & cv_mask`） | `{0, 1}` |
| 18 | `is_zone` | 区间 CV 标志（DV 恒为 `0`） | `{0, 1}` |
| 19 | `is_dv` | 只读干扰变量标志 | `{0, 1}` |
| 20 | `cv_weight` | 受控 CV 为 `symlog(max(0, weight))`（DV/未启用为 `0`） | `>= 0` |
| 21 | `log_dt` | `log1p(max(dt, 1e-6)) / 5.0 * cv_mask` | `>= 0` |
| 22 | `lo_active` | 三态下限启用编码：`+1` 启用（`>0.5`），`-1` 关闭（`[0,0.5]`），`0` 未知（`None`/`NaN`/`<0`） | `{-1, 0, +1}`（受 `is_ctrl` 门控） |
| 23 | `hi_active` | 三态上限启用编码（`+1` 启用，`-1` 关闭，`0` 未知） | `{-1, 0, +1}`（受 `is_ctrl` 门控） |
| 24 | `cv_mask` | 有效通道掩码 | `{0, 1}` |

`ObsV2` 区间几何规则：
- 显式关闭的上下限（`lo_active` / `hi_active` 在 `[0, 0.5]`）在所有算术之前即清零屏蔽，避免占位显示限幅污染越限、裕度、中点或刚度特征。
- 受控区间 CV 划分为 4 种互斥几何：双侧区间（`scale_use = max(0.5*(hi - lo), tol_safe)`，`ref_center = 0.5*(lo + hi)`）、仅下限（`scale_use = tol_safe`，`ref_center = lo`）、仅上限（`scale_use = tol_safe`，`ref_center = hi`）与无约束（`scale_use = tol_safe`，`ref_center = val`）。

#### MV 通道特征表（`MV_V2_FIELDS`，16 维）

| 索引 | 字段名 | 计算公式 / 语义 | 范围 / 说明 |
|---:|---|---|---|
| 0 | `u_norm` | `clamp(2*(u_acc - u_lo)/span - radius, -4, 4) * mv_mask` | 限幅内位于 `[-1, +1]`（钉死时为 `0`） |
| 1 | `du_acc_sym` | `symlog((u_acc - prev_u_acc) / slew_nom)` | 名义步长单位下的已接受增量 |
| 2 | `mv_req` | 上一步归一化请求动作，限幅 `[-2, 2]`（缺省为 `0`） | 正常运行时在 `[-1, 1]` |
| 3 | `slew_frac` | `clamp(2 * min(slew, width) / span, 0, 2) * mv_mask` | 单步可达行程占限幅宽度比例 |
| 4 | `mv_headroom_lo` | `log1p(max(0, (u_acc - u_lo) / slew_nom)) * mv_mask` | `>= 0`（距下限剩余步数） |
| 5 | `mv_headroom_hi` | `log1p(max(0, (u_hi - u_acc) / slew_nom)) * mv_mask` | `>= 0`（距上限剩余步数） |
| 6 | `mv_near_rail` | `max(exp(-hl_steps), exp(-hh_steps)) * mv_mask` | `(0, 1]`（触限时为 `1`） |
| 7 | `head_lo_frac` | `clamp((u_acc - u_lo) / span, 0, 2) * mv_mask` | 相对下限裕度比例 |
| 8 | `head_hi_frac` | `clamp((u_hi - u_acc) / span, 0, 2) * mv_mask` | 相对上限裕度比例 |
| 9 | `act_slip_inst` | `symlog(clamp((u_acc - u_ach) / slew_nom, -50, 50))`（受 `mv_ach_ok` 门控） | 瞬时接受值与实际值滑移 |
| 10 | `act_slip` | `symlog(act_slip_ema)`（EMA 保留系数 `gamma = 0.75`） | 因果执行滞后/粘滞线索 |
| 11 | `mv_ach_ok` | 同量纲实际回读有效标志（接线模式下为 `mv_ach_known & mv_ach_same_dim`） | `{0, 1}` |
| 12 | `mv_sat` | 方向饱和标志，限幅 `[-1, 1]` | `{-1, 0, +1}` |
| 13 | `mv_auth` | 写权限 / 发文资格（优先 `mv_issue_eligible`，其次 `mv_write_auth`，默认 `mv_mask`） | `{0, 1}` |
| 14 | `mv_ack_pending` | 未确认 / 在途等待标志（存在 `mv_confirmed` 时为 `1 - mv_confirmed`，否则 `0`） | `{0, 1}` |
| 15 | `mv_mask` | 有效 MV 掩码 | `{0, 1}` |

#### 因果观测状态（`ObsV2State`）

每个装置跨步维护（无 CPU–GPU 同步）：
- CV 状态 `(B, C)`：`prev_cv`, `prev_cv_valid`, `prev_ref`, `prev_dy_tol`, `prev_dy_valid`, `flat_run`。
- MV 状态 `(B, M)`：`prev_mv_acc`, `prev_mv_valid`, `act_slip_ema`。

---

## 4. 控制输出与执行门控规范

### 4.1 联合归一化增量与目标值计算

每个决策时刻 `t`，策略为全部 MV 输出联合归一化增量向量 `a ∈ [-1, 1]^{N_mv}`（部署期取确定性均值 `mu`）。

通道 `j` 的实际执行目标始终锚定在 **DCS 接受/生效值** `u_{j,t-1}^{accepted}`（严禁在未确认请求上盲目叠加）：

$$u_{j,t} = \operatorname{clip}\!\left(u_{j,t-1}^{\text{accepted}} + a_j \cdot \Delta u_{j,\max},\; u_{j,\text{lo}},\; u_{j,\text{hi}}\right)$$

各层执行细节：
- **非接线 `hflash` 步进**（`hflash/core/linear_kernel.py`）：以 `mv_pos` 为 `u_{j,t-1}^{accepted}`、`mv_slew` 为 `Δu_{j,max}`（并受实际速率退化故障约束），限幅在 `[mv_lo, mv_hi]` 与 `±slew` 内。
- **接线 `hflash` 写入点步进**（`hflash/wiring.py`、`compute_public_write_auth_and_clip`）：使用各通道写入点坐标（`mv_write_point_pos`, `[mv_write_point_lo, mv_write_point_hi]`, `mv_write_point_slew`, `mv_write_point_slew_nom`）。在 `command_mode="delta"` 下，零增量发包行为由 `zero_delta_policy` 控制（默认 `"no_send"`，可选 `"hold_last_sent"`、`"resend_effective"`）。
- **现场接口（`aio.control/v1`）**（`aio/m4/control_v1.py`）：支持非对称方向行程与离散分辨率网格量化：
  - `elapsed = min(dt_real, period_s)`（漏拍绝不累积行程额度）。
  - `down_avail = min(q - low, max_step.down, max_rate.down * elapsed)`，`up_avail = min(high - q, max_step.up, max_rate.up * elapsed)`（`q = applied`，未配置项省略，被方向禁止时为 `0`）。
  - `delta_raw = max(move, 0) * up_avail - max(-move, 0) * down_avail`。
  - 配置 `resolution` 时，`proposed` 对齐到目标方向上不超过 `|delta_raw|` 且位于 `[low, high]` 内的最远合法网格点，`delta = proposed - q`。

### 4.2 确定性安全、权限与发文资格门控

任何执行前置条件不满足时，门控逻辑强制归零或拒绝写入：

| 触发条件 | 张量 / 控制器路径（`compute_public_write_auth_and_clip`） | 现场适配器（`ControlV1Session.suggest`） |
|---|---|---|
| MV 未启用或钉死（`u_hi - u_lo <= 1e-9 * slew_nom` 或 `slew <= 1e-12`） | `a_j = 0.0` | `status="hold"`, `delta=0.0`, `reason="zero_available_travel"` |
| 上下限冲突（`mv_lim_conflict > 0` 或 `low > high`） | `a_j = 0.0` | `status="unavailable"`, `proposed=null`, `reason="limit_conflict"` |
| 写权撤销或就地/手动模式（`mv_write_auth == 0` / `write_allowed=false` / `mode=manual`） | `a_j = 0.0` | `status="unavailable"`, `proposed=null`（`write_allowed_*` / `mode_*`） |
| 采样写窗关闭（`(k % period_ticks) != 0`，`mv_write_window_open == 0`） | `a_j = 0.0` | `status="hold"`, `delta=0.0`, `reason="write_window_closed"` |
| 未确认指令、拒绝/超时或在途队列阻塞（`in_flight_policy ∈ {"single_in_flight", "ordered_pipelined", "unconfirmed"}`） | `mv_issue_eligible == 0` -> `a_j = 0.0` | `status="hold"`（`in_flight_busy`）或 `status="unavailable"`（`ack_*`） |
| 策略输出非有限值（`NaN` / `±Inf`） | 经 `nan_to_num` 清洗/归零；在 `hflash` 仿真器中原始非有限动作会立即锁存 `fail`（`L_FAIL = 500.0`）且不污染同批其他装置 | `status="unavailable"`, `proposed=null`, `reason="non_finite_policy_output"` |
| 关键 CV 量测/目标/限幅缺失、超龄（`age > max_age_s`）、坏质或非有限，或 `applied` 基准缺失/超龄 | 策略接收 `cv_ok = 0` 与 `cv_age_norm`；适配器严格拒写 | `status="unavailable"`, `proposed=null`（`cv_invalid:...`, `applied_missing` / `applied_stale`） |
| 主动保持或量化归零 | `a_j = 0.0` | `status="hold"`, `delta=0.0`, `reason ∈ {"active_hold", "quantized_to_zero", "blocked_by_limit_or_travel", "blocked_by_direction_inhibit"}` |

**强制独立安全层**：独立安全仪表系统（SIS/ESD）联锁、执行机构机械限位以及 DCS 失联回退（`inner_auto` 或 `field_local_manual`）必须独立部署于神经控制器之外，不可由策略门控替代。

---

## 5. 部署权重契约、有状态生命周期与分层关系

### 5.1 纯神经单权重部署契约

可部署权重文件（`actor.pt` / `best.pt`）仅包含纯神经策略参数（`M5Policy`）与元数据，严禁夹带训练 Critic、辅助辨识头、优化器状态、搜索器或部署公式：

- **导出与校验**：
  - `export_deploy_actor_checkpoint`（`aio/m5_search/policy_init.py`）与 `export_deploy_state_dict`（`aio/m4/core_v5.py`）移除 `_orig_mod.` 编译前缀，并核对权重键集合与纯净 `M5Policy(cfg)` 严格一致。
  - `validate_deploy_state_dict` 对所有键执行大小写不敏感黑名单拦截，禁止出现 `critic`, `value_head`, `priv`, `aux`, `ema`, `search`, `oracle`, `teacher`, `price`, `sysid`。
  - `load_m5_deploy_checkpoint`（`aio/m4/m5_controller.py`）强制以 `torch.load(..., weights_only=True)` 加载，拒绝包含 `aux_heads`, `critic`, `privileged`, `sysid`, `optimizer`, `wrapper_state_dict`, `ema_state_dict` 等训练段的检查点，并校验 `obs_contract == "aio.m5.obs_contract/v2"`。
- **导出载荷键**：`state_dict` / `policy_state_dict`, `config` / `cfg`, `obs_contract`, `model_name`, `params`, `meta`。

### 5.2 单装置有状态控制器生命周期

每套受控装置持有独立的控制器实例（`AIOM5PublicController`，实现 `hflash.bench.runner.PublicController` 且 `PRIVILEGED = False`；或封装 `ControlV1Session` 的 `M5ControlV1Adapter`）：

| 方法 | 作用 |
|---|---|
| `reset(spec)` | 清空 `ObsV2State`、循环记忆（`M5State`）与历史请求缓存，用于全新装置或回合 |
| `act(obs) -> Tensor` | 编码单步因果公开观测、更新内部记忆、执行确定性神经前向与权限限幅门控，返回 `a ∈ [-1, 1]^{N_mv}` |
| `observe_external_step(obs, issued_action)` | 在影子运行、手动或原控制器投运期间，按真实下发指令因果预热 `ObsV2State` 与 `M5State` |
| `resume(spec)` | 当 `(ncv, nmv, units, paired)` 一致且 `stay=True` 时跨窗口无缝延续循环记忆，否则自动重置 |
| `clear_context(keep_plant_memory=True)` | 跨离线归档断点清除短期轨迹缓存，默认保留已学习的过程通道对与 MV-Gram 记忆 |
| `restart(failed_mask)` | 仅重置批次中失败/联锁跳车装置的状态，不影响同批健康装置 |

### 5.3 `aio.control/v1`、`Obs` 与 `ObsV2` 的分层关系

系统将外部工程协议、公开步协议与神经网络特征解耦为三层，使现场接入长期稳定而模型架构可独立演进：

```text
现场 DCS / PLC（JSON/YAML 点表 + 仅追加因果事件流）
        │  docs/aio-control-v1.md + docs/aio-control-v1.schema.json
        ▼
ControlV1Session / M5ControlV1Adapter          （或 hflash.observe() -> Obs + PublicSpec）
  - 因果时间戳过滤与超龄判定
  - MV 三信号分离（command / applied / actual）
  - 写权、确认/在途、方向限步与网格量化
        │
        ▼
ObsV2 编码器（`aio.m5.obs_contract/v2`）
  - 单位不变张量：(B, C, 25) CV + (B, M, 16) MV + (B, C, M, 3) 先验
        │
        ▼
纯神经策略（`M5Policy`, `actor.pt`） ──►  a ∈ [-1, 1]^M  ──►  以 u_{j,t-1}^{accepted} 为基准计算 u_{j,t}
```

- **[docs/aio-control-v1.md](aio-control-v1.md) 与 [docs/aio-control-v1.schema.json](aio-control-v1.schema.json)** 定义**稳定的现场集成契约**（点表结构、因果事件、建议报文与拒绝原因码）。
- **[docs/io-spec.zh-CN.md](io-spec.zh-CN.md)**（本文档）定义贯穿现场接口、`hflash` 公开步协议（`Obs` / `PublicSpec`）、`ObsV2` 张量特征、执行门控公式与纯神经部署权重的**端到端输入输出总规范**。
- **`release/huggingface/modeling_aio.py`** 为公开发布权重提供轻量独立推理封装（`M.encode`, `M.Controller`），沿用同一套工程量公开观测语义。
