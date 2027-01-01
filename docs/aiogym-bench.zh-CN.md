# AIOGym Bench H5 过程控制评测

[English](aiogym-bench.md) | **简体中文** | [日本語](aiogym-bench.ja.md)

`AIOGym Bench` 是 `hflash` 内置的过程控制评测标准，用于在相同考题、事件序列与噪声下对比经典 PID、工业 MPC、强化学习与预训练神经网络控制器。

---

## 一、评分定义

每台装置在相同的事件和噪声序列下连续运行。只有失败或联锁跳停的装置会在下个窗口重启。

单步损失由跟踪偏差、约束越限和动作增量三项组成，按有效被控量条数 $N_{\text{row}} = \sum_r (\text{trk}_r + \text{zon}_r)$ 归一化。
- 跟踪偏差的 Huber 阈值在 `rst` 行上取 3 倍带宽，其余行取 `3 + max(-alo, ahi)` 倍带宽。
- 区间约束越限权重为 10 倍；
- 阀门动作增量权重为 0.001（避免无谓抖动）；
- 以上三项求和后除以有效被控量条数 $N_{\text{row}}$；
- **一旦触发数值发散、安全联锁跳停，或控制器输出 `NaN`/`Inf`，当场锁死失效，该窗口剩余所有步按统一上限惩罚 `L_FAIL = 500.0` 计分**。

把每台装置 `i` 在全程所有窗口上的平均损失记为 $J_i(\pi)$，对照两个永久冻结的锚点：
- **0 分锚点 $J_i^{(0)}$**：阀门全程一动不动（`Hold`）时的损失；
- **100 分锚点 $J_i^{(100)}$**：按装置选出的特权参照（`Oracle-Anchor`）的损失。

每台装置的原始追回率得分：

$$s_i(\pi) = 100 \times \frac{J_i^{(0)} - J_i(\pi)}{\max\big(J_i^{(0)} - J_i^{(100)},\; \tau_{\text{floor}}\big)}$$

其中 $\tau_{\text{floor}} = \max(10^{-9}, 0.1 \times \operatorname{median}_j(J_j^{(0)} - J_j^{(100)}))$ 是分母安全下限，防止极少数几乎没扰动的简单题把比值放大到失真。

计算总分时，只有负分进行平滑处理。
- 负分按 $\tilde{s}_i = -100 \tanh(-s_i / 100)$ 计算。正分保留原值，可超过 100。
- 最差 10% 均分（`worst10`）使用未截断的原始分数 $s_i$。

---

## 二、参照控制器

运行时，`PublicRunner` 只向公开控制器传入 `PublicSpec` 和 `Obs`。投运阶段可使用初始过程模型。

| 档位 | 控制器名 | 扮演的角色 | 信息边界 |
|---|---|---|---|
| **0 分底线** | `Hold` | 阀门全程不动 | 零信息，纯公开接口 |
| 工业基线 | `StaticMPC`、`AdaptiveMPC`、`StepTestMPC` | 固定模型、在线自适应、阶跃辨识 | 前两者用投运模型初始化，第三者从观测辨识模型。 |
| 特权参照 | `Oracle-Anchor` | 按装置取 `anchor_sources` 内候选的最低损失，候选包括使用当前真值的 MPC 变体，可含 `StaticMPC` 和 `Hold` | 每个候选按因果方式控制，跑完后才逐台选择最优结果。 |

---

## 三、核心评测指标

每次评测输出严格 JSON 格式的成绩单（拒绝 `NaN` 或 `Infinity`），报告以下 5 项核心指标：

1. **`aiogym_score`** 为平滑后分数的均值。`Hold` 得 0 分。只有装置的 Hold 与 Oracle 损失差达到分母下限时，该装置的 Oracle 才得 100 分。分数可以超过 100。
2. **`worst10`（最差 10% 均分）**：最差 10% 装置的**未截断原始得分**均值。
3. **`safe_pct`** 为未发生数值失效或联锁跳停的装置窗口占比。`compliant` 只在原始占比等于 100% 时为真。
4. **`in_spec_pct`（达标率）**：全部有效被控量真实值落在允许带宽或区间限制内的时间占比。
5. **`mean_loss`** 为各装置平均损失的均值。只有定义了联锁的模型才能报告跳停，`safe_pct` 只反映这些仿真模型覆盖的失效条件。

成绩单同时附带四分位均值（`iqm`）、95% 配对自助法置信区间（`ci95`）、不如 `Hold` 的比例（`worse_pct`），以及按“自衡 vs 积分不稳定”、“事件前 vs 事件后”拆分的切片汇总（`slices`）。

---

## 四、7 项一致性门禁（`hflash.conform()`）

运行 `python -m hflash.bench check` 或 `hflash.conform()` 可执行以下七项检查。

1. **`pack_sha256_integrity`** 检查冻结包 SHA-256 和非正式评分标记。未提供外部包时，用内置样本测试单字节篡改。
2. **线性与机理双解冻逐比特复现（`frozen_rollout_determinism`）**：把线性和机理考题包各冻结再解冻两次，相同动作回放结果必须逐比特完全一致。
3. **`no_hidden_state_in_obs`** 随机扰动非公开状态，核对两种单位下公开观测是否保持逐位一致。
4. **超速率动作无额外收益（`overlimit_action_equals_clipped`）**：输出 7 倍超限动作与标准 1 倍截断动作，得到的阀门位置和损失必须完全一致，防止靠非法大动作钻空子。
5. **`nan_inf_action_fail_and_lfail`** 核对非有限动作是否触发失效惩罚，并确认同批其余装置不受影响。
6. **串联液位质量守恒（`stock_mass_conservation`）**：在串联储槽链上动阀门，必须只有相邻两个液位反向变化，且总存量变化误差小于 $10^{-5}$。
7. **`static_mpc_zero_leakage`** 检查静态控制器未持有仿真批次或内部状态引用，并验证改变隐藏参数后，相同观测产生相同动作。

---

## 五、已注册的评测场景

| 考题名 | 类别 | 规模 | 装置数 × 窗口数 | 说明 |
|---|---|---|---:|---|
| `synth-12x5` | 综合多变量 | 12×5 | 64 × 8 | 标准规模综合多变量（通道随机置换） |
| `synth-24x10` | 综合多变量 | 24×10 | 64 × 8 | 工业中大型耦合多变量与冗余阀门 |
| `synth-48x20` | 综合多变量 | 48×20 | 32 × 8 | 全厂级超大规模约束多变量 |
| `mech-dev` | 训练 · 机理场景 | 12×5 | 72 × 8 | 18 族训练期机理场景（ODE/DAE，MIT 许可） |
| `mech-heldout` | 评测 · 机理场景 | 12×5 | 56 × 8 | 14 族 MIT 许可评测机理场景 |
| `mech-industrial` | 评测 · 机理场景 | 48×20 | 48 × 8 | 6 族第三方署名评测机理场景（TEP/TEP9、VAM、GasLib、Refrig、Badgwell） |
| `shift-12x5` | 压力测试 | 12×5 | 64 × 8 | 永久性工况漂移与牌号切换 |
| `fault-12x5` | 压力测试 | 12×5 | 64 × 8 | 并发仪表与执行器故障（`FaultSpec`） |
| `unpaired-12x5` | 消融视图 | 12×5 | 64 × 8 | `synth-12x5` 的无配对盲控视图（**不计入总榜均值**，防重复计分） |
| `cascade-2rate` | 多速率配置 | 12×5 | 32 × 6 | 只带有 1∶4 周期元数据，默认运行器未执行双速率调度。 |

`mech-dev` 按该版清单固定为 34 个注册训练机理场景中的 18 个（不含 `pretrain_suite` 的 16 个预训练新增场景，避免历史赛道成员漂移）。评测分组仅表明注册用途，是否参加训练或选模要看每次实验记录。TEP 和 TEP9 共用同一个过程模型。

---

## 六、命令行快速用法

场景注册表只声明各考题的测试内容与总榜成员约定（`counts_in_overall`），不在源码中按考题名硬编码正式资格例外。命令行仅依据当前提供的冻结题包、清单与参照表的实际审计结果判定 `official=true`（`meta.audit_status="passed"`），要求为注册规模与步数下的公开控制器、H5 元数据匹配、清单中 `sha256` 与 `refs_sha256` 校验通过、批次一致且 `suite_anchors` 检查通过；未提供冻结参照表与清单的运行记为 `meta.audit_status="unaudited"`，已审计但任一门禁（如 `suite_anchors_failed`）不通过则记为 `meta.audit_status="failed"`。只要 `official=false`，成绩单仍完整保留原始物理损失（`mean_loss`、`median_loss`、`p90_loss`、`per_unit_loss`）以及 `meta.anchor_gate`（含具体不合格装置序号）与 `meta.official_failure_reasons`；多卷汇总遇到缺卷或未过审卷时保留分项，绝不缩减正式总分分母。该标记只表示与所提供清单一致，清单来源仍需另行核对。缩小规模的运行仅用于诊断。

`hflash-batch` 摘要覆盖计分窗口、保持时段、目标斜坡、信号路由、编译接线和装置方程。请在新目录生成配套参考表。旧版冻结 v1 的 8 轨 `.npz` 考题归档（`hflash-batch-v2`）仅作历史归档参考，现已由以 `Hold`、逐单元 `Static-MPC`、`Causal Oracle` 与 `OmniPlan` 为锚点的单一规范 `hflash-batch` 基准取代。

```bash
# 查看全部 10 套考题
python -m hflash.bench list

# 运行 7 项一致性检查
python -m hflash.bench check

# 评测内置参照控制器
python -m hflash.bench eval --suite synth-12x5 --ctl static_mpc --n 8 --windows 1 --steps 120

# 通过插件协议评测任意自定义控制器（例如下游训练框架导出的权重适配器）
python -m hflash.bench eval --suite synth-12x5 --ctl my_pkg.my_adapter:policy --arg /path/to/best.pt

# 审计冻结考题包与参照锚点表
python -m hflash.bench audit --suite synth-12x5 --pack synth.npz --manifest manifest.json --refs refs.json
```

自定义控制器只需实现极简公开协议：
- `reset(spec: PublicSpec) -> None`
- `act(obs: Obs) -> Tensor`（返回范围 `[-1, 1]` 的动作张量，可选实现 `resume(spec)` 与 `restart(failed_mask)`）

然后通过 `--ctl my_pkg.my_mod:make_controller --arg <可选参数>` 即可直接接入官方流水线。
