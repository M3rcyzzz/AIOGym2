# AIO 工业工程输入输出规范

[English](io-spec.md) | **简体中文**

本文档定义工业装置（DCS / SCADA / 历史数据库）与 AIO 多变量控制器之间的**工程侧输入输出接口规范**。它明确说明现场工程师或系统集成商需要向 AIO 提供哪些工程信号、AIO 在每个控制周期返回什么操作建议；所有输入输出均以工程量表示，与控制器内部实现完全解耦。

相关参考：
- 机器可读现场通信协议（`aio.control/v1`）：[docs/aio-control-v1.md](aio-control-v1.md) · [docs/aio-control-v1.schema.json](aio-control-v1.schema.json)

---

## 1. 适用范围与工程边界

### 1.1 工程量接口与零机理建模

- **固定权重、按装置隔离上下文的工业 APC**：AIO 使用统一控制器权重面向不同装置运行，并为每套装置维护独立的在线运行上下文。所有输入输出均直接采用现场**工程量单位**（`°C`、`MPa`、`kPa`、`t/h`、`m³/h`、`%`、`rpm` 等），支持从 `1×1` 单回路到大规模多变量装置的任意规模。
- **零装置机理模型**：现场工程师**无需**提供传递函数、过程增益、时间常数、纯滞后、机理方程或阶跃测试辨识模型；只需提供实时与历史 DCS 仪表数据、控制目标、操作边界以及可选的粗粒度方向提示。
- **极简自推导接口**：现场只需接入原始 DCS 位号、操作边界及权限/质量信号；差分变化量、上下限是否启用、饱和状态等派生量均由系统内部处理，无需工程师手工构造或维护。

### 1.2 允许接入与明确排除的信息

| 类别 | 工厂 / DCS 提供的输入 | 无需提供 / 明确排除 |
|---|---|---|
| **过程量测** | 因果受控变量实测值（`PV`）、采样时间戳 / 化验延时、数据质量/有效性、可选只读可测扰动（`DV`） | 不可测内部状态、未来量测、将迟到化验数据回填改写历史决策 |
| **控制目标** | 单点设定值（`target`）或允许运行区间（`[lo, hi]`）、容差/死区、相对优先级 | 商业单价、水电气价格表、业务工单、经济调度 SLA |
| **执行与约束** | MV 执行方式、操作上下限 `[u_lo, u_hi]`、单周期最大步长 `Δu_max`（及可选变化率/分辨率）、控制权 / 手自动状态、饱和状态，以及分离的 `requested` / `accepted` / `actual` 三类信号 | 阀门流量特性曲线、静摩擦/死区物理系数、未公开机械参数 |
| **过程结构** | 可选极简三字段 CV–MV 关系表（`may_couple`、`direction`、`direction_known`） | 传递函数、增益数值、时间常数、纯滞后、机理微分/代数方程 |

### 1.3 独立安全边界

- 装置原有**安全仪表系统（SIS / ESD）**、硬件联锁、DCS 高低限幅、速率限制、操作员最高权限及紧急回退机制，始终**严格独立于 AIO 之外**。
- AIO 仅在操作员授权的边界内给出受限调节建议；一旦出现通信中断、数据异常或控制权收回，AIO 拒绝发出动作（归零），DCS 保持上次已接受值并维持完整安全保护。

---

## 2. 工厂 / DCS 提供的输入

### 2.1 受控变量（CV）

受控变量表示需要跟踪目标值或维持在允许运行区间内的工艺质量、安全裕度或运行指标。

| 字段 | 要求 | 工程含义 |
|---|---|---|
| **位号（Tag ID）** | 必需 | DCS/SCADA 唯一位号或通道标识（如 `TIC101.PV`、`PIC102.PV`） |
| **工程单位** | 必需 | 物理量纲单位（`°C`、`MPa`、`m³/h`、`%`、`ppm` 等） |
| **实测值（`PV`）** | 必需 | 工程量实时量测值 |
| **控制目标** | 必需 | **单点设定值（`target`）**或**允许运行区间（`[lo, hi]`）**二选一 |
| **容差 / 死区** | 可选 | 设定值或区间边界附近的可接受控制容差 |
| **优先级** | 可选 | 约束冲突时各 CV 之间的非负相对重要程度 |
| **时间戳与化验延时** | 必需 | 采样时间戳及量测年龄（秒），原生支持慢速化验、在线色谱与多速率传感器，严格遵守因果性不回填过去决策 |
| **数据有效性 / 质量** | 必需 | 点位质量状态（`good`、`bad`、`uncertain` 或超龄/失效） |
| **量程与运行限** | 可选 | 仪表量程（`range`）及报警/运行包络（`limits: {low, high}`） |

### 2.2 操作变量（MV）与三信号严格分离

AIO 支持在**同一套装置上同时混合使用多种执行层级**：
- **PID 设定值（`pid_sp`）**：写入现有底层常规 PID 回路的远程设定值（如流量、压力、温度串级回路）。
- **直控阀门 / 执行机构（`direct`）**：直接写入控制阀或终端执行机构指令。
- **变频器（VFD）**：写入泵、风机或压缩机的转速给定（可按串级转速回路设定值或直控给定接入）。

#### 单个 MV 的配置与实时信号

| 字段 | 要求 | 工程含义 |
|---|---|---|
| **位号与工程单位** | 必需 | MV 标识与写入物理单位（`t/h`、`m³/h`、`%`、`rpm`、`kW` 等） |
| **执行模式** | 必需 | 标明写入底层 PID 设定值（`pid_sp`）、直控阀门/执行机构（`direct`）或变频器 |
| **操作上下限 `[u_lo, u_hi]`** | 必需 | 允许 AIO 调节的工程量高低限 |
| **单周期最大步长 `Δu_max`** | 必需 | 单个控制周期允许的最大变化量（对称标量或非对称 `{down, up}`）；可选速率限制 `max_rate`（每秒）与写入分辨率 `resolution` |
| **控制权 / 手自动状态** | 必需 | 显式写权允许信号（`write_allowed`）及回路模式（`Auto` / `Remote` / `Cascade` / `APC` 对比 `Manual` / `Local` / `Out-of-Service`） |
| **饱和 / 限幅状态** | 建议 | 执行机构或底层 PID 回路是否顶到高低限位或输出饱和 |
| **指令确认状态（`ack`）** | 建议 | DCS 写入回执状态（`accepted`、`pending`、`partial`、`rejected`、`unknown`） |
| **三类 MV 信号** | `accepted` 必需；`requested` / `actual` 建议 | 下表严格区分的请求值、DCS 实际接受值、实到反馈值 |

#### 严格区分三类 MV 信号

每个 MV 通道必须严格区分以下三个物理量，**严禁混用为同一个位号**：

| 信号 | 工程名称 | 物理含义 | 在控制中的职责 |
|---|---|---|---|
| **1. `requested`** | 请求值 | AIO（或上一级控制器）向 DCS 请求写入的目标值 | 记录发文意图与在途状态；**严禁**作为未确认指令连续叠加的基准 |
| **2. `accepted`** | DCS 实际接受值 | DCS/PLC 实际接受、限幅并当前生效的设定值或控制指令 | 计算下一步建议值的**唯一强制锚点**（$u_{j,t-1}^{\text{accepted}}$） |
| **3. `actual`** | 实到反馈值 | 阀门/执行机构或底层 PID 回路实际达到的物理反馈（如阀位回讯或内回路 `PV`；内回路 PID 输出 `pid_output` 需独立存放，不得冒充 `accepted`） | 识别阀门卡滞、执行饱和或底层回路响应滞后 |

**为什么这三个信号在工业现场经常不同——以及为什么必须严格分离：**
- **DCS 限幅与速率保护**：DCS 在接收 `requested` 时可能对其进行限幅或速率裁剪，导致 `accepted != requested`。
- **操作员干预与部分接受**：指令在途期间，操作员可能切手动、直接改写设定值或拒绝本次写入。
- **阀门卡滞、饱和与底层回路滞后**：即使 DCS 已接受新设定值（`accepted`），由于阀门静摩擦/死区、驱动器饱和或底层 PID 调节滞后，实到反馈 `actual` 往往滞后或偏离 `accepted`。
- **杜绝盲目叠加与超步长越限**：若在未确认的 `requested` 上继续叠加，写入被拒时会引发指令飞车；若在滞后的 `actual` 上直接加步长，则会突破相对 DCS 当前生效设定值的 `Δu_max` 步长保护。
- **同量纲校验原则**：仅当 `actual` 与 `accepted` 属于兼容物理量纲时才直接比较差值（例如，在 `t/h` 流量 PID 设定值回路上，绝不能拿 `%` 阀位直接减流量设定值；底层 `pid_output` 亦须单独存放，绝不替代 `accepted`）。

### 2.3 可测扰动变量（DV，可选）

可测扰动是会影响 CV、但不能由 AIO 操纵的上游或环境量测信号（如进料流量、进料温度/组分、燃料热值、环境气温）。

| 字段 | 要求 | 工程含义 |
|---|---|---|
| **位号与工程单位** | 必需 | DCS/SCADA 位号与物理单位 |
| **实测值（`PV`）** | 必需 | 工程量实时扰动读数 |
| **时间戳与延时** | 必需 | 因果采样时间戳及量测年龄（秒） |
| **数据有效性 / 质量** | 必需 | 质量状态；DV 超龄或坏点时安全降级，不中断主控 |

### 2.4 工厂历史数据（Historian）

在交接上线前（进入影子模式或闭环接管时），AIO 从工厂历史数据库拉取一段因果时序历史数据：
- **包含内容**：按位号对齐的工程量 CV 实测值与目标、DV 实测值，以及 MV 的 `requested` / `accepted` / `actual` 历史曲线。
- **运行元数据**：点级数据有效性/质量标志、时间戳与化验延时、控制权与手自动状态、限幅/饱和标志以及指令接受回执记录。
- **工程价值**：使 AIO 在接管瞬间即可从闭环历史理解装置动态特性、耦合关系与工况边界，**无需在装置上做侵入式阶跃测试**。

### 2.5 极简 CV–MV 关系表（可选）

工程师可选择填写一张极简定性 CV–MV 关系表，每组 CV–MV 对**仅包含三个字段**：

| 字段 | 可选值 | 含义 |
|---|---|---|
| `may_couple`（是否可能关联） | `yes` / `no` | 该 MV 在工艺上是否可能影响该 CV |
| `direction`（作用方向） | `+` / `−` / `unknown` | 定性稳态方向（增大 MV 使 CV 上升填 `+`，下降填 `−`） |
| `direction_known`（方向是否已知） | `yes` / `no` | 工程上是否确知作用方向；不确定时填 `no`，`direction` 留空或填 `unknown` |

无需填写增益大小、时间常数或纯滞后。所有留空或标记为 `unknown`（`direction_known = no`）的方向，均由系统结合闭环历史在线推断。

#### 现场示例表（典型化工反应器与分离器单元）

| CV \ MV | 加热蒸汽流量（`FIC201.SP`） | 冷却水阀（`FV301.CMD`） | 进料流量（`FIC101.SP`） |
|---|---|---|---|
| **反应器温度（`TIC101.PV`）** | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: −`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: unknown`<br>`direction_known: no` |
| **反应器压力（`PIC102.PV`）** | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: −`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` |
| **分离器液位（`LIC103.PV`）** | `may_couple: no`<br>`direction: —`<br>`direction_known: yes` | `may_couple: no`<br>`direction: —`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` |

---

## 3. AIO 返回的输出

### 3.1 联合 MV 调整建议

在每个控制周期 $t$，AIO 综合全部 CV、DV、MV 及有效约束，对每个可写 MV $j$ 联合返回：
- **受限步长增量**：工程量步长 $\Delta u_j \in [-\Delta u_{j,\max}, +\Delta u_{j,\max}]$（等价于可用方向行程内的归一化动作 $a_j \in [-1, 1]$，同时满足可选的非对称 `{down, up}` 限步、变化率 `max_rate` 与写入分辨率 `resolution`）。
- **目标建议值**：严格锚定在**上一次 DCS 实际接受值** $u_{j,t-1}^{\text{accepted}}$ 之上：

$$u_{j,t}^{\text{suggest}} = \operatorname{clip}\!\left(u_{j,t-1}^{\text{accepted}} + \Delta u_j,\; u_{j,\text{lo}},\; u_{j,\text{hi}}\right)$$

- **状态与有效期**：每个 MV 输出携带明确的执行状态（`suggest` 建议执行、`active_hold` 主动保持、或 `unavailable` 拒绝写入及原因）与过期时间戳（`valid_until` / `ttl_s`），防止 DCS 误执行过期建议。

### 3.2 工程量交接数值示例

以某流量回路向 AIO 交接并提量为例：

| 工程量 | 数值 | 说明 |
|---|---|---|
| **流量 CV 实测值（`PV`）** | `54.28 m³/h` | 当前实时测量流量 |
| **流量 CV 目标值** | `60.0 m³/h` | 工艺目标值（当前偏低 `+5.72 m³/h`） |
| **MV 操作上下限 `[u_lo, u_hi]`** | `[20.0, 80.0] m³/h` | 允许调节的设定值包络 |
| **单周期最大步长 `Δu_max`** | `5.0 m³/h` | 单步最大允许调整量 |
| **上一次 DCS 实际接受值（`accepted`）** | `46.0 m³/h` | DCS 当前生效的设定值（**强制锚点**） |
| **实到反馈值（`actual`）** | `49.44 m³/h` | 底层回路实际流量回讯（与 `accepted` 不同） |
| **AIO 建议步长 `Δu`** | **`+4.69 m³/h`** | 严格处于 `[-5.0, +5.0] m³/h` 之内（归一化 `a = +0.938`） |
| **AIO 新设定值建议 `u_suggest`** | **`50.7 m³/h`**（`50.69 m³/h`） | `clip(46.0 + 4.69, 20.0, 80.0) = 50.69 m³/h`（按 `0.1 m³/h` 显示为 `50.7 m³/h`） |

**为什么必须锚定在 `accepted = 46.0 m³/h`**：若错误地把 `+4.69 m³/h` 加在实到反馈 `49.44 m³/h` 上，则会给出 `54.13 m³/h`——相对 DCS 生效设定值 `46.0 m³/h` 跳变了 `+8.13 m³/h`，直接突破 `5.0 m³/h` 的单步限幅保护。

### 3.3 拒绝动作与失效安全归零条件

满足以下任一条件时，工程接口**必须拒绝发出调节动作**（返回步长 `Δu = 0` 及明确拒绝/保持状态）：

| 触发条件 | 现场工程场景 | 强制接口行为 |
|---|---|---|
| **前次指令未获 DCS 确认（`in-flight unconfirmed`）** | 上一次写入仍处于 `pending`、`rejected`、`partial` 或 `unknown` 状态 | 返回 `Δu = 0` / 拒绝写入，严禁在未确认指令上盲目叠加 |
| **控制权撤销或切换为就地/手动** | `write_allowed = false`、回路处于 `Manual` / `Local` / `Out-of-Service` 或操作员接管 | 返回 `status = "unavailable"`、`Δu = 0`、`proposed = null` |
| **关键 CV 量测过期或质量无效** | 传感器坏点、通信掉线或量测年龄超过 `max_age_s` | 拒绝动作（`Δu = 0` / 安全保持），直至新鲜有效数据恢复 |
| **采样/写窗关闭或执行机构硬阻塞** | 未到允许写入周期、上下限冲突（`u_lo > u_hi`）、可用行程为零或联锁封锁 | 返回 `Δu = 0` 并附带保持/拒绝原因 |
| **非有限数值或畸形数据包** | 出现 `NaN` / `Inf`、缺少必需字段、时间戳异常或报文不符合 Schema | 拒绝该数据包并返回 `Δu = 0`，DCS 保持上次已接受值 |

在任何拒绝、超时或断链情况下，DCS 均保持上一次已接受值，原有 SIS/ESD 与底层常规调节回路保持完整控制权。

---

## 4. 工程接入流程与通信报文格式

### 4.1 五步现场接入流程

1. **选定 CV / MV / DV 位号**：明确受控变量、操作变量（区分 PID 设定值、直控阀门/执行机构、变频器）以及可选的可测扰动位号。
2. **配置工程参数与控制权限**：设置工程单位、单点目标或运行区间 `[lo, hi]`、容差、优先级、MV 上下限 `[u_lo, u_hi]`、单步限幅 `Δu_max`（及可选变化率/分辨率）、控制周期 `period_s`、超龄阈值 `max_age_s` 以及 DCS 写权/回执位号。
3. **填写可选 CV–MV 关系表**：录入明确已知的作用方向（`+` / `−`）与已知无耦合项（`may_couple = no`）；不确定的方向直接留空或填 `unknown`（`direction_known = no`）。
4. **导入工厂历史数据切片**：从历史数据库导出因果按位号对齐的闭环历史（含有效性、时间戳、权限、限幅命中及 `requested` / `accepted` / `actual` 信号），实现零阶跃测试冷启动。
5. **影子模式验证 → 逐步授权投用**：先在只读影子模式下核验建议方向、步长约束与拒绝逻辑；确认符合工艺预期后，在保持 DCS 限幅与 SIS 联锁独立的前提下分回路或整装置授权闭环接管。

### 4.2 通信报文与 JSON 示例（`aio.control/v1`）

DCS/SCADA 侧通过静态装置点表和每周期实时报文/建议报文与 AIO 交互，完整 wire 协议及校验规则见 [docs/aio-control-v1.md](aio-control-v1.md) 与 [docs/aio-control-v1.schema.json](aio-control-v1.schema.json)。

#### 装置点表示例（`aio.control/v1`）

```json
{
  "version": "aio.control/v1",
  "id": "reactor_01",
  "revision": "1",
  "period_s": 10,
  "max_age_s": 20,
  "ttl_s": 5,
  "cv": {
    "reactor_temp": {
      "pv": "TIC101.PV",
      "unit": "°C",
      "target": 80.0,
      "tolerance": 0.5,
      "limits": { "low": 65.0, "high": 92.0 },
      "priority": 1
    },
    "separator_level": {
      "pv": "LIC103.PV",
      "unit": "%",
      "zone": { "low": 40.0, "high": 65.0 },
      "priority": 1
    }
  },
  "mv": {
    "steam_flow": {
      "kind": "pid_sp",
      "command": "FIC201.REMOTE_SP",
      "applied": "FIC201.SP",
      "actual": "FIC201.PV",
      "pid_output": "FIC201.OUT_PCT",
      "mode": "FIC201.MODE",
      "write_allowed": "FIC201.APC_OK",
      "unit": "t/h",
      "limits": { "low": 20.0, "high": 80.0 },
      "max_step": 2.0,
      "resolution": 0.1
    },
    "cooling_valve": {
      "kind": "direct",
      "command": "FV301.CMD",
      "applied": "FV301.ACTIVE_CMD",
      "actual": "FV301.POS",
      "mode": "FV301.MODE",
      "write_allowed": "FV301.APC_OK",
      "unit": "%",
      "limits": { "low": 5.0, "high": 95.0 },
      "max_step": { "down": 4.0, "up": 3.0 },
      "resolution": 0.5
    }
  },
  "dv": {
    "feed_temp": {
      "pv": "TI001.PV",
      "unit": "°C",
      "max_age_s": 45
    }
  },
  "links": [
    { "from": "steam_flow", "to": "reactor_temp", "connected": true, "direction": "positive" },
    { "from": "cooling_valve", "to": "reactor_temp", "connected": true, "direction": "negative" },
    { "from": "steam_flow", "to": "separator_level", "connected": false, "direction": "unknown" }
  ]
}
```

#### 单周期输出建议示例（`aio.control/v1`）

```json
{
  "version": "aio.control/v1",
  "id": "reactor_01",
  "revision": "1",
  "decision_mode": "shadow",
  "as_of": "2026-08-12T10:05:00Z",
  "valid_until": "2026-08-12T10:05:05Z",
  "moves": {
    "steam_flow": {
      "status": "suggest",
      "base": 51.0,
      "move": 0.4,
      "delta": 0.8,
      "proposed": 51.8,
      "unit": "t/h"
    },
    "cooling_valve": {
      "status": "unavailable",
      "base": 30.0,
      "move": 0.0,
      "delta": 0.0,
      "proposed": null,
      "unit": "%",
      "reason": "write_not_allowed"
    }
  }
}
```
