import { ExternalLink } from "lucide-react"
import { Section } from "@/components/site"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useLang } from "@/lib/i18n"
import { NetworkDiagram, TrainingDiagram } from "@/sections/SeqDiagram"

/* 02 · How the controller works, interface boundary, Hflash split, and black-box RL pipeline.
   Unified naming: AIO M.<ver>.<params>.<feature>.
   - Current public release: AIO M.2.30M.OmniPlan (aio/m2_net.py, ~30.4M, 8-layer d=384, NeuralPairMemory 1..128, 3-iter LatentMPCPlanner).
   - Simulator & benchmark: Hflash (https://github.com/M3rcyzzz/Hflash), strictly forward-only. */

type Item = [string, string]
type Block = { h: Item; items: Item[] }

const HFLASH_URL = "https://github.com/M3rcyzzz/Hflash"

const SCENARIO: { step: string; h: Item; t: Item }[] = [
  {
    step: "01",
    h: ["Connect without step tests", "免阶跃接入装置"],
    t: [
      "Provide only public tag specs: targets, allowed bands, limits, valve ranges, and rate limits (pairing optional).",
      "只填公开位号配置：目标值、允许带宽、限位、阀门范围与速率限制（回路配对可选）。",
    ],
  },
  {
    step: "02",
    h: ["Read dimensionless history", "只看历史无量纲仪表"],
    t: [
      "Each step, the model sees past sensor (CV), disturbance (DV), and manipulated variable (MV) readings—never equations or unit names.",
      "每拍只读被控量（CV）、可测扰动（DV）与操纵量（MV）历史，不接触方程或设备身份。",
    ],
  },
  {
    step: "03",
    h: ["Adjust manipulated variables", "调整操纵量"],
    t: [
      "The network outputs rate-limited increments for valves or setpoints. The network itself runs without an online MPC solver.",
      "网络输出受速率限制的阀位或设定值增量，网络内部无需在线求解 MPC。",
    ],
  },
  {
    step: "04",
    h: ["Compare simulated runs", "对比仿真结果"],
    t: [
      "The reported evaluations cover 8 frozen AIOGym Bench tracks (including 20 Hflash mechanistic cases) plus an independent closed blind audit on unseen SciPy ODE plants and unseen extreme MIMO sizes.",
      "评测覆盖 8 条冻结 AIOGym Bench 赛道（含 20 个 Hflash 机理案例），以及未见外部 SciPy ODE 装置与未见极端规模 MIMO 的独立封闭盲审。",
    ],
  },
]

const SPEC_BLOCKS: Block[] = [
  {
    h: ["1 · Training pool in Hflash (black-box forward-only)", "1 · Hflash 训练池（纯黑盒闭环采样）"],
    items: [
      [
        "Generated scenes across 4×2 to 48×20 (14 generated families + 60 compositional specs: wide time constants, dead times up to 128 steps, inverse response, integrating levels, nonlinearity, load shocks, and faults) with randomized wear and drift envelopes.",
        "跨 4×2 至 48×20 的 14 类生成场景与 60 项组合规格（宽跨度惯性、最高 128 步纯滞后、反向响应、积分液位、非线性、突发负荷冲击与故障），配合宽区间随机磨损与漂移分布。",
      ],
      [
        "34 mechanistic ODE/DAE training units in Hflash; ~22%–25% of training episodes hide loop pairing and valve direction completely (blind pairing), and delayed analyzer readings carry explicit sample ages.",
        "34 族 Hflash 一阶原理微分方程训练装置；约 22%–25% 回合完全隐藏配对与作用方向（盲控），延迟分析仪带显式采样滞后时间。",
      ],
    ],
  },
  {
    h: ["2 · Separated selection, benchmark, and blind audit", "2 · 选模隔离、冻结基准与独立盲审"],
    items: [
      [
        "Checkpoint selection uses a separate 6-track dev-val suite; the 8 frozen AIOGym Bench tracks (including 20 held-out mechanistic cases) are reserved for post-selection evaluation.",
        "训练选模使用独立的 6 赛道 dev-val 验证集；冻结的 8 条 AIOGym Bench 赛道（含 20 族留出机理案例）仅作选模后检验。",
      ],
      [
        "Before public release, candidates pass an independent blind audit (blind-release-audit-v3) covering 3 external SciPy ODE plants (StaticLinearMPC calibrated via matched-time central differences) and 4 unseen extreme MIMO topologies (up to 36×15, 900 steps), plus a multi-stage simulator-object isolation check (no direct ProcessBatch/SimState/ExternalPlantSpec references at init, reset, or step; control-law provenance is audited separately).",
        "公开发布前须通过独立封闭盲审（blind-release-audit-v3）：覆盖 3 套未见外部 SciPy ODE 装置（静态模型 MPC 采用同拍名义中心差分校准）与 4 组未见极端 MIMO 拓扑（最大 36×15、900 步），并在初始化、重置与执行后检查控制器未直接持有仿真内部对象（ProcessBatch / SimState / ExternalPlantSpec；控制律纯神经来源需另行独立审阅）。",
      ],
    ],
  },
  {
    h: ["3 · Network architecture (AIO M.2.30M.OmniPlan)", "3 · 网络结构（AIO M.2.30M.OmniPlan）"],
    items: [
      [
        "AIO M.2.30M.OmniPlan (30.4M): shared channel encoders (d=384, 8 layers, 8 heads, d_pair=48), pure-neural multi-lag NeuralPairMemory (lags 1–128), and a 3-iteration LatentMPCPlanner outputting rate-limited increments directly.",
        "AIO M.2.30M.OmniPlan（3040 万参数）：共享通道编码器（d=384、8 层、8 头、d_pair=48）、纯神经多滞后 NeuralPairMemory（1–128 步）与 3 步迭代 LatentMPCPlanner，直接输出限幅增量。",
      ],
      [
        "Shared channel weights and KV caching run a single O(1) pure-neural forward pass per control step across variable plant dimensions (4×2 to 48×20), with zero online MPC solvers or hand-coded formulas at deployment.",
        "共享通道权重配合 KV 缓存，在任意装置规模（4×2 至 48×20）下每拍仅做单次 O(1) 纯神经前向推理，部署态不含在线 MPC 求解器或手工控制公式。",
      ],
    ],
  },
  {
    h: ["4 · Training pipeline (published M.2 & active M.5 Search-Distill)", "4 · 训练路线（公开版 M.2 与在研 M.5 搜索自蒸馏）"],
    items: [
      [
        "Published AIO M.2.30M.OmniPlan warm-up mixes noisy causal-oracle rollouts, policy rollouts, and PRBS excitation, followed by cloned-state multi-branch tree RL (PPO + AWR + KL trust region) directly on black-box Hflash rollouts.",
        "公开版 AIO M.2.30M.OmniPlan 先混合含噪因果 oracle 示范、策略闭环采样与 PRBS 激励热启，再在黑盒 Hflash 闭环轨迹上用克隆状态多分叉树强化学习（PPO + AWR + KL 信任域）优化长程控制代价与零跳停安全。",
      ],
      [
        "Active AIO M.5 research retired pure-PPO and passed the Pure-DEV Phase-1 Flywheel gate with Hflash Real-Fork Search + Self-Distillation (Small 7.8M V1 monotonic 4-round improvement on full 720-step dev-linear-12x5, 88.56 → 54.62 vs. Hold 63.45, 100% safe, 1.76% push-out; still behind public M.2.30M 26.50). Training has now promoted to Search-Distill V2 across 8M / 25M / 60M (flagship 60.43M on Blackwell G4), adding scale-invariant calm/delicate confidence and replay priority plus training-only POMDP belief-averaged short-horizon differentiable Hflash candidate proposals (Art. 3, zero blind or future leakage, 100% stripped at deploy) while preserving pure-neural zero-search deployment.",
        "在研 AIO M.5 已退役纯 PPO，并以 Hflash 真分叉搜索 + 自蒸馏通过 Pure-DEV 阶段 1 飞轮门槛（Small 7.8M V1 在完整 720 步 dev-linear-12x5 跨 4 轮单调降损 88.56 → 54.62，优于 Hold 63.45，100% 安全、1.76% 推出率，但仍落后公开版 M.2.30M 的 26.50）。当前训练已升级至搜索自蒸馏 V2 并在 8M / 25M / 60M（Blackwell G4 主力 60.43M）三档并行放量，引入尺度不变平稳/精细置信度与回放优先级、仅训练期使用的 POMDP 信念平均短视距可微 Hflash 候选提议（第 3 条款，零盲控/未来泄漏，部署态 100% 移除），部署态仍保持纯神经、零搜索单次前向推理。",
      ],
    ],
  },
]

const MECH_LIST: [Item, Item, string][] = [
  [
    ["Training · Mechanistic scenes", "训练 · 机理场景"],
    [
      "34 ODE/DAE training units inside Hflash (quadruple tank, pH neutralizer, exothermic CSTR, Van de Vusse reactor, evaporator, distillation columns, compressor, heat-exchanger train, plantwide dual-train & utility islands, Petlyuk dividing-wall column, microgrid BESS/HX, etc.), combined with 14 generated families and 60 compositional specs.",
      "34 族 Hflash 微分方程训练装置（四容水箱、pH 中和、放热 CSTR、Van de Vusse 反应器、蒸发器、多类精馏塔、压缩机、换热网络、全厂双列与公用工程岛、Petlyuk 隔壁塔、微网储能换热等），与 14 类生成场景及 60 项组合规格共同组成训练池。",
    ],
    "34",
  ],
  [
    ["Evaluation · Mechanistic & blind external cases", "评测 · 机理与独立外部盲审案例"],
    [
      "20 frozen Hflash eval cases (14 MIT: boilers, BSM1 wastewater, debutanizer, methanol & benzene–toluene columns, FCCU, fed-batch bioreactor, crystallizer, Williams–Otto, MMA, chiller, PEM, headbox; + 6 industrial: TEP 4-MV/9-MV, VAM, GasLib-24, refrigeration, Badgwell) + 3 unseen SciPy ODE blind-audit plants.",
      "20 族冻结 Hflash 评测案例（14 族 MIT：双/三回路汽包锅炉、BSM1、脱丁烷塔、甲醇/苯-甲苯塔、FCCU、补料生物反应、结晶器、Williams–Otto、MMA、冷机、PEM、流浆箱；+ 6 族工业：TEP 两档、VAM、GasLib-24、制冷、Badgwell）+ 3 套未见 SciPy ODE 盲审装置。",
    ],
    "20 + 3",
  ],
]

export function Method() {
  const { tr } = useLang()
  const L = (t: Item) => tr(t[0], t[1])

  return (
    <Section id="method" index="02" title={tr("How it works", "做法与结构")}>
      <p className="mb-4 max-w-[860px] text-sm leading-relaxed text-foreground/85">
        {tr(
          "The public AIO M.2.30M.OmniPlan model accepts engineering-unit or normalized instrument histories and outputs rate-limited manipulated-variable increments. TEP and VAM retain their regulatory loops; GasLib exposes compressor pressure setpoints.",
          "公开版 AIO M.2.30M.OmniPlan 接收工程单位或归一化仪表历史，输出限幅操纵量增量。TEP 与 VAM 保留底层调节回路，GasLib 的操纵量包含压缩机出口压力设定值。",
        )}
      </p>

      <div className="flex flex-col gap-4">
        {/* 1. Concrete 4-step scenario */}
        <ol className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          {SCENARIO.map((s) => (
            <li key={s.step} className="rounded-[10px] border bg-card p-3.5">
              <span className="num text-[13px] font-semibold text-[var(--chart-1)]">{s.step}</span>
              <p className="mt-1 text-sm font-semibold">{L(s.h)}</p>
              <p className="mt-1 text-[13px] leading-relaxed text-muted-foreground">{L(s.t)}</p>
            </li>
          ))}
        </ol>

        {/* 2. System boundary + Hflash two-way split */}
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="rounded-[10px] border bg-card p-4">
            <h3 className="text-base font-semibold">{tr("Interface boundary per control step", "控制接口边界（每步输入与禁区）")}</h3>
            <dl className="mt-3 space-y-2.5 text-sm">
              <div className="rounded-[8px] border bg-surface p-3">
                <dt className="font-semibold text-foreground">{tr("Reads (public instruments only)", "输入（仅公开仪表数据）")}</dt>
                <dd className="mt-1 text-[13px] leading-relaxed text-foreground/80">
                  {tr(
                    "Controlled variables (CV) & disturbances (DV): deviation in allowed bands, step change, limits, mode/priority, sample age. MVs: normalized value, last move, rate limit, optional pairing & direction (hidden in 25% of training).",
                    "被控量（CV）与可测扰动（DV）：按带宽归一化的偏差、变化量、约束限位、模式与权重、样本延迟；操纵量（MV）：归一化数值、上步动作、速率限制，以及可选配对和方向（25% 训练回合完全隐藏）。",
                  )}
                </dd>
              </div>
              <div className="rounded-[8px] border border-[var(--fx-black)] bg-card p-3">
                <dt className="font-semibold text-foreground">{tr("Outputs directly", "直接输出")}</dt>
                <dd className="mt-1 text-[13px] leading-relaxed text-foreground/80">
                  {tr(
                    "One rate-limited increment Δu_t per exposed manipulated variable.",
                    "每个开放的操纵量对应一个单步限幅增量 Δu_t。",
                  )}
                </dd>
              </div>
              <div className="rounded-[8px] border border-dashed p-3">
                <dt className="font-semibold text-foreground">{tr("Explicitly never given", "明确不给的信息")}</dt>
                <dd className="mt-1 text-[13px] leading-relaxed text-muted-foreground">
                  {tr(
                    "Plant equations, step-test curves, equipment names/units, or any future setpoints, disturbances, or faults.",
                    "装置数学方程、阶跃响应曲线、设备名称与物理量纲，以及任何未来设定值、扰动或故障。",
                  )}
                </dd>
              </div>
            </dl>
          </div>

          <div className="flex flex-col justify-between rounded-[10px] border border-[var(--chart-1)]/40 bg-card p-4">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-base font-semibold">{tr("Hflash · simulation & evaluation split", "Hflash · 训练与评测隔离架构")}</h3>
                <a
                  href={HFLASH_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--chart-1)]/40 bg-surface px-2.5 py-0.5 text-[13px] font-medium text-[var(--chart-1)] hover:bg-accent"
                >
                  <span>M3rcyzzz/Hflash</span>
                  <ExternalLink className="size-3.5" />
                </a>
              </div>
              <div className="mt-3 space-y-2.5">
                <div className="rounded-[8px] border bg-surface p-3">
                  <span className="text-[13px] font-semibold text-[var(--ok)]">{tr("Training pool · forward-only black-box RL", "训练池 · 纯前向黑盒强化学习")}</span>
                  <p className="mt-1 text-sm font-semibold">{tr("14 generated families + 60 compositional specs + 34 mechanistic units", "14 类生成场景与 60 项组合规格 + 34 族机理场景")}</p>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">
                    {tr("Covers 4×2 to 48×20 scales, dead times up to 128 steps, nonlinearity, unmeasured load shocks, hard limits, and faults.", "覆盖 4×2 至 48×20 规模、最高 128 步纯滞后、非线性、突发负荷冲击、硬约束与并发故障。")}
                  </p>
                </div>
                <div className="rounded-[8px] border bg-surface p-3">
                  <span className="text-[13px] font-semibold text-[var(--chart-1)]">{tr("Validation & frozen evaluation", "选模验证与冻结评测")}</span>
                  <p className="mt-1 text-sm font-semibold">{tr("dev-val selection · 20 frozen mech cases · closed blind audit", "dev-val 选模 · 20 族冻结机理 · 独立封闭盲审")}</p>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">
                    {tr("Includes 14 MIT + 6 industrial ODE/DAE cases (TEP, VAM, GasLib, Badgwell, Refrig), 3 unseen SciPy ODE blind plants, and unseen extreme MIMO topologies up to 36×15.", "含 14 族 MIT 与 6 族工业机理（TEP、VAM、GasLib、Badgwell、制冷）、3 套未见 SciPy ODE 盲审装置，以及最大 36×15 的未见极端 MIMO 拓扑。")}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 3. Tabbed architecture & training diagrams */}
        <Tabs defaultValue="network" className="w-full">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold">{tr("Architecture & training diagrams", "网络结构与训练流程")}</h3>
            <TabsList className="no-scrollbar max-w-full overflow-x-auto">
              <TabsTrigger value="network">{tr("Model architecture", "控制网络结构")}</TabsTrigger>
              <TabsTrigger value="training">{tr("Black-box RL training", "黑盒 RL 训练流程")}</TabsTrigger>
            </TabsList>
          </div>
          <TabsContent value="network" className="mt-2">
            <NetworkDiagram />
          </TabsContent>
          <TabsContent value="training" className="mt-2">
            <TrainingDiagram />
          </TabsContent>
        </Tabs>
      </div>

      {/* 4. Collapsible technical specification */}
      <details className="group mt-4 rounded-[10px] border px-4 py-3">
        <summary className="cursor-pointer text-sm font-semibold">
          {tr("Technical details and examples of simulation cases", "展开技术细则与仿真案例示例")}
        </summary>
        <p className="mt-3 mb-3 max-w-[900px] text-[13px] leading-relaxed text-muted-foreground">
          {tr(
            "Glossary: CV = controlled reading (temperature, level, pressure, composition); MV = manipulated variable; DV = measured upstream load; Dead time = transport delay before a valve move reaches a sensor; Online DAgger = teacher correction on the model's own closed-loop rollouts; GRPO = group comparison across 4 rollouts on the same seed without a value network.",
            "术语速览：CV = 被控读数（温度、液位、压力、成分等）；MV = 操纵量；DV = 可测上游扰动；纯滞后 = 阀门动作后读数尚未反应的传输延迟；在线 DAgger = 在模型自己跑出的闭环轨迹上按老师建议纠偏；同批多试 GRPO = 同一装置与噪声种子并行试跑 4 次做组内对比。",
          )}
        </p>
        <div className="grid gap-3 lg:grid-cols-2">
          {SPEC_BLOCKS.map((b, i) => (
            <article key={i} className="rounded-[10px] border bg-card p-4">
              <h4 className="mb-2 text-sm font-semibold">{L(b.h)}</h4>
              <ul className="list-disc space-y-1.5 pl-4">
                {b.items.map((t, j) => <li key={j} className="text-[13px] leading-relaxed text-foreground/80">{L(t)}</li>)}
              </ul>
            </article>
          ))}
        </div>
        <article className="mt-3 rounded-[10px] border bg-card p-4">
          <h4 className="mb-2 text-sm font-semibold">{tr("Mechanistic plants (34 Training · 20 Frozen Eval + 3 Blind SciPy ODE)", "机理场景清单（训练 34 族 · 冻结评测 20 族 + 外部盲审 3 套）")}</h4>
          <ul className="space-y-2">
            {MECH_LIST.map(([h, t, c], i) => (
              <li key={i} className="border-t pt-2 text-sm first:border-t-0 first:pt-0">
                <span className="font-medium">{L(h)} <span className="num text-muted-foreground">· {c}</span></span>
                <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">{L(t)}</p>
              </li>
            ))}
          </ul>
        </article>
      </details>
    </Section>
  )
}
