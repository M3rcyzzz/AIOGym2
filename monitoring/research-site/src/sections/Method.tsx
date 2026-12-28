import { ExternalLink } from "lucide-react"
import { Section } from "@/components/site"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useLang } from "@/lib/i18n"
import { NetworkDiagram, TrainingDiagram } from "@/sections/SeqDiagram"

/* 02 · Research direction, pure-neural architecture, interface boundary, and Hflash training method. */

type Item = [string, string]
type Block = { h: Item; items: Item[] }

const HFLASH_URL = "https://github.com/M3rcyzzz/Hflash"

const SCENARIO: { step: string; h: Item; t: Item }[] = [
  {
    step: "01",
    h: ["Connect without step tests", "免阶跃测试接入"],
    t: [
      "Provide only public tag specs: targets, allowed bands, limits, valve ranges, and rate limits (loop pairing optional).",
      "只需提供公开位号配置：目标值、允许带宽、限位、阀门范围与速率限制（回路配对可选）。",
    ],
  },
  {
    step: "02",
    h: ["Read operating history", "读取运行历史"],
    t: [
      "At each control step, the network reads rolling sensor (CV), measured disturbance (DV), and manipulated variable (MV) history—never plant equations or unit identities.",
      "每拍只读被控量（CV）、可测扰动（DV）与操纵量（MV）的历史读数，不接触装置方程或设备名称。",
    ],
  },
  {
    step: "03",
    h: ["Output bounded ΔMV directly", "直接输出限幅控制增量"],
    t: [
      "One forward pass outputs rate-limited joint increments for valves or loop setpoints. No PID, Smith predictor, QP/MPC solver, critic, or search runs at deployment.",
      "单次前向推理直接输出各阀门或底层回路设定值的联合限幅增量（ΔMV）；部署态不含 PID、史密斯预估器、QP/MPC 求解器、价值网络或在线搜索。",
    ],
  },
  {
    step: "04",
    h: ["Evaluate on frozen benchmarks", "冻结基准与盲测评测"],
    t: [
      "Models are evaluated on 11 frozen AIOGym Bench v2 tracks (covering SISO 1×1, wired cascade write-points, blind control, N=48 scale invariance, representation invariance vs. physical adaptation, and 20 held-out Hflash mechanistic plants) plus independent 900-step blind tests on unseen topologies and external SciPy ODE plants.",
      "模型在 11 条冻结 AIOGym Bench v2 赛道（涵盖单回路 SISO 1×1、串级写入点、盲控、N=48 尺度不变性、表征不变性与物理适应及 20 套留出机理装置）和未见极端拓扑、外部 SciPy ODE 装置的独立 900 步盲测上接受评测。",
    ],
  },
]

const SPEC_BLOCKS: Block[] = [
  {
    h: ["1 · Simulation training pool (Hflash)", "1 · Hflash 仿真训练池"],
    items: [
      [
        "Vectorized generated plants from 1×1 to 48×20 (14 plant families and 60 compositional regimes covering single-loop SISO, wide time constants, dead times up to 128 steps, inverse response, integrating levels, nonlinearity, load shocks, and faults) with randomized wear and drift.",
        "覆盖 1×1 至 48×20 规模的 14 类生成装置与 60 种组合工况（含单回路 SISO、宽跨度惯性、最高 128 步纯滞后、反向响应、积分液位、非线性、突发负荷冲击与故障），并叠加随机磨损与漂移。",
      ],
      [
        "34 first-principles ODE/DAE training plants in Hflash; roughly 25% of training episodes hide loop pairing and valve gain signs completely (blind control), and delayed analyzers carry explicit sample ages.",
        "包含 34 套一阶原理微分方程训练装置；约 25% 训练回合完全隐藏回路配对与作用方向（盲控），延迟分析仪附带显式采样延迟时间。",
      ],
    ],
  },
  {
    h: ["2 · Separated validation, frozen benchmark, and blind testing", "2 · 开发验证、冻结基准与独立盲测隔离"],
    items: [
      [
        "In-training checkpoint checks use strictly separate development suites; the 11 frozen AIOGym Bench v2 tracks (plus 14 held-out mechanistic plants) are reserved strictly for post-training evaluation.",
        "训练期间的日常验证只使用独立开发集；11 条冻结 AIOGym Bench v2 赛道（及 14 套留出机理装置）严格保留给训练结束后的正式评测。",
      ],
      [
        "Before public release, checkpoints also pass a 900-step independent blind test covering 3 unseen external SciPy ODE plants (compared against static-model MPC calibrated on each plant) and 4 unseen extreme MIMO sizes up to 36×15, verifying that the controller reads only public measurements.",
        "公开发布前，模型还需通过 900 步独立盲测：涵盖 3 套未见外部 SciPy ODE 装置（对照同装置标定的静态模型 MPC）及最大 36×15 的 4 组未见极端 MIMO 拓扑，并核验控制器仅读取公开仪表数据。",
      ],
    ],
  },
  {
    h: ["3 · Pure-neural network architecture", "3 · 纯神经网络架构"],
    items: [
      [
        "A single shared policy network encodes rolling CV, DV, and MV history with shared per-channel encoders, temporal memory, cross-channel interaction, and variable-size CV–MV pair reasoning, then directly outputs bounded joint increments ΔMV for any plant dimension (1×1 to 48×20).",
        "单一共享策略网络通过共享通道编码器读取滚动的 CV、DV 与 MV 历史，经由时间记忆、跨通道交互与可变规模 CV–MV 配对推理，直接输出适配任意维度（1×1 至 48×20）的联合限幅控制增量 ΔMV。",
      ],
      [
        "The published AIO M.2.30M.OmniPlan (30.4M) uses an 8-layer spatio-temporal backbone (d=384) with multi-lag pair memory (1–128 steps) and 3-step latent planning; active mainline training scales to the 250M-parameter AIO M.6.250M pure-neural architecture with spatiotemporal attention (combining causal temporal attention and scale-invariant bidirectional graph attention) and dense multi-lag cross-channel memory, keeping zero PID, Smith predictor, QP/MPC, critic, or search at deployment.",
        "公开版 AIO M.2.30M.OmniPlan（3040 万参数）采用 8 层时空主干（宽 384）、多滞后配对记忆（1–128 步）与 3 步隐空间协同；当前主力训练已升级至 2.5 亿参数纯神经架构 AIO M.6.250M，采用时空注意力（交替融合因果时间注意力与尺度不变全耦合双向图注意力）及细粒度多滞后跨通道记忆，部署态同样保持零 PID、零史密斯预估器、零 QP/MPC、零价值网络、零搜索。",
      ],
    ],
  },
  {
    h: ["4 · Training method (multi-stage warm-start, closed-loop adaptation & on-policy RL)", "4 · 训练方法（多阶段热启、闭环适应与在策略强化学习）"],
    items: [
      [
        "Published AIO M.2.30M.OmniPlan started with noisy causal-oracle demonstrations, closed-loop policy rollouts, and excitation data, then trained with closed-loop reinforcement learning over cloned simulation branches to lower control loss while keeping zero trips.",
        "公开版 AIO M.2.30M.OmniPlan 先通过含噪因果示范、策略闭环采样与激励数据热启，再在克隆分叉的闭环仿真轨迹上做强化学习，持续降低控制损失并保持零跳停。",
      ],
      [
        "Active AIO M.6.250M training runs inside fast vectorized Hflash plant simulations through a two-phase curriculum: unified causal-reference supervision with train-only physical dynamics heads, followed by teacher-free closed-loop reinforcement learning to directly optimize multi-step control loss and safety. All training-time teachers and auxiliary heads are removed at deployment.",
        "当前 AIO M.6.250M 在高速向量化 Hflash 仿真中采用两阶段课程训练：第一阶段结合统一因果参考监督与仅训练期使用的物理动力学辅助头，第二阶段转入完全去教师的闭环强化学习，直接优化多步控制损失与安全性。全部训练期教师模型与辅助头在部署时彻底移除。",
      ],
    ],
  },
]

const MECH_LIST: [Item, Item, string][] = [
  [
    ["Training · Mechanistic plants", "训练 · 机理装置"],
    [
      "34 ODE/DAE training plants in Hflash (quadruple tank, pH neutralizer, exothermic CSTR, Van de Vusse reactor, evaporator, distillation columns, compressor, heat-exchanger train, plantwide dual-train & utility islands, dividing-wall column, microgrid storage/cooling, etc.), combined with 14 generated plant families and 60 compositional regimes.",
      "34 套 Hflash 微分方程训练装置（四容水箱、pH 中和、放热反应釜、Van de Vusse 反应器、蒸发器、多类精馏塔、压缩机、换热网络、全厂双列与公用工程岛、隔壁塔、微网储能换热等），与 14 类生成装置及 60 种组合工况共同构成训练池。",
    ],
    "34",
  ],
  [
    ["Evaluation · Held-out mechanistic & external blind plants", "评测 · 留出机理与外部盲测装置"],
    [
      "20 frozen Hflash evaluation plants (14 held-out cases: 2/3-loop drum boilers, BSM1 wastewater, debutanizer, methanol & benzene–toluene columns, FCCU, fed-batch bioreactor, crystallizer, Williams–Otto, MMA, chiller, PEM electrolyzer, paper headbox; plus 6 industrial cases: TEP 4-MV/9-MV, VAM, GasLib-24, refrigeration, Badgwell) and 3 unseen external SciPy ODE plants.",
      "20 套冻结 Hflash 评测装置（14 套留出机理：双/三回路汽包锅炉、BSM1 污水处理、脱丁烷塔、甲醇与苯–甲苯精馏塔、FCCU、补料生物反应器、结晶器、Williams–Otto、MMA、数据中心冷机、PEM 电解槽、流浆箱；以及 6 套工业装置：TEP 两档、VAM、GasLib-24、工业制冷、Badgwell）与 3 套未见外部 SciPy ODE 装置。",
    ],
    "20 + 3",
  ],
]

export function Method() {
  const { tr } = useLang()
  const L = (t: Item) => tr(t[0], t[1])

  return (
    <Section id="method" index="02" title={tr("Method & architecture", "架构与训练方法")}>
      <p className="mb-4 max-w-[860px] text-sm leading-relaxed text-foreground/85">
        {tr(
          "Our goal is universal pure-neural industrial APC: one shared model that controls unfamiliar multivariable plants directly from operating history and real-time readings, without step testing, system identification, or online MPC solvers. In multi-layer plants such as TEP and VAM, the model adjusts setpoints on top of regulatory loops; in GasLib, it commands compressor pressure setpoints directly.",
          "我们的研究方向是通用纯神经先进过程控制（APC）：用一个共享神经网络直接根据运行历史与实时仪表读数控制陌生多变量装置，无需阶跃测试、系统辨识或在线 MPC 求解器。在 TEP 与 VAM 等装置上，模型调节底层基础回路的设定值；在 GasLib 管网中，模型直接给出压缩机出口压力设定值。",
        )}
      </p>

      <div className="flex flex-col gap-4">
        {/* 1. Concrete 4-step workflow */}
        <ol className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          {SCENARIO.map((s) => (
            <li key={s.step} className="rounded-[10px] border bg-card p-3.5">
              <span className="num text-[13px] font-semibold text-[var(--chart-1)]">{s.step}</span>
              <p className="mt-1 text-sm font-semibold">{L(s.h)}</p>
              <p className="mt-1 text-[13px] leading-relaxed text-muted-foreground">{L(s.t)}</p>
            </li>
          ))}
        </ol>

        {/* 2. Interface boundary + Hflash split */}
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="rounded-[10px] border bg-card p-4">
            <h3 className="text-base font-semibold">{tr("Interface boundary per control step", "每拍控制接口边界")}</h3>
            <dl className="mt-3 space-y-2.5 text-sm">
              <div className="rounded-[8px] border bg-surface p-3">
                <dt className="font-semibold text-foreground">{tr("Inputs (public instruments only)", "输入（仅公开仪表读数）")}</dt>
                <dd className="mt-1 text-[13px] leading-relaxed text-foreground/80">
                  {tr(
                    "Controlled variables (CV) & measured disturbances (DV): deviation relative to allowed band, step change, limits, mode/priority, and analyzer age. Manipulated variables (MV): current value, last move, rate limit, plus optional pairing & gain direction (hidden in ~25% of training episodes).",
                    "被控量（CV）与可测扰动（DV）：按允许带宽归一化的偏差、变化量、限位、模式与优先级以及分析仪延迟；操纵量（MV）：当前位置、上步动作、速率限制，以及可选配对和作用方向（约 25% 训练回合完全隐藏）。",
                  )}
                </dd>
              </div>
              <div className="rounded-[8px] border border-[var(--fx-black)] bg-card p-3">
                <dt className="font-semibold text-foreground">{tr("Outputs directly", "直接输出")}</dt>
                <dd className="mt-1 text-[13px] leading-relaxed text-foreground/80">
                  {tr(
                    "One bounded joint increment ΔMV per manipulated variable, ready for direct actuation or supervisory setpoint updates.",
                    "每个操纵量对应一个限幅后的联合控制增量 ΔMV，可直接驱动阀门或更新底层回路设定值。",
                  )}
                </dd>
              </div>
              <div className="rounded-[8px] border border-dashed p-3">
                <dt className="font-semibold text-foreground">{tr("Never provided", "绝不提供")}</dt>
                <dd className="mt-1 text-[13px] leading-relaxed text-muted-foreground">
                  {tr(
                    "Plant differential equations, step-test response curves, equipment names or physical units, or any future setpoints, disturbances, or faults.",
                    "装置微分方程、阶跃响应曲线、设备名称或物理量纲，以及任何未来设定值、扰动或故障信息。",
                  )}
                </dd>
              </div>
            </dl>
          </div>

          <div className="flex flex-col justify-between rounded-[10px] border border-[var(--chart-1)]/40 bg-card p-4">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-base font-semibold">{tr("Hflash · training & evaluation split", "Hflash · 训练与评测隔离")}</h3>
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
                  <span className="text-[13px] font-semibold text-[var(--ok)]">{tr("Training pool · vectorized plant simulation", "训练池 · 向量化闭环仿真")}</span>
                  <p className="mt-1 text-sm font-semibold">{tr("14 generated plant families + 60 compositional regimes + 34 mechanistic units", "14 类生成装置 + 60 种组合工况 + 34 套机理装置")}</p>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">
                    {tr("Covers 1×1 to 48×20 plant sizes, dead times up to 128 steps, nonlinearity, unmeasured load shocks, hard limits, and faults.", "覆盖 1×1 至 48×20 规模、最高 128 步纯滞后、非线性、未测负荷冲击、硬约束与并发故障。")}
                  </p>
                </div>
                <div className="rounded-[8px] border bg-surface p-3">
                  <span className="text-[13px] font-semibold text-[var(--chart-1)]">{tr("Separated validation & frozen benchmarks", "独立验证与冻结基准")}</span>
                  <p className="mt-1 text-sm font-semibold">{tr("Internal dev suites · 20 frozen mechanistic plants · 900-step blind test", "内部开发集 · 20 套冻结机理装置 · 900 步独立盲测")}</p>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">
                    {tr("Includes 14 held-out and 6 industrial ODE/DAE plants (TEP, VAM, GasLib, Badgwell, refrigeration), 3 unseen external SciPy ODE plants, and unseen MIMO sizes up to 36×15.", "含 14 套留出与 6 套工业机理装置（TEP、VAM、GasLib、Badgwell、制冷）、3 套未见外部 SciPy ODE 装置，以及最大 36×15 的未见极端 MIMO 拓扑。")}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 3. Tabbed architecture & training diagrams */}
        <Tabs defaultValue="network" className="w-full">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold">{tr("Architecture & training diagrams", "网络架构与训练流程")}</h3>
            <TabsList className="no-scrollbar max-w-full overflow-x-auto">
              <TabsTrigger value="network">{tr("Network architecture", "网络架构")}</TabsTrigger>
              <TabsTrigger value="training">{tr("Training method", "训练方法")}</TabsTrigger>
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
          {tr("Technical details and plant list", "展开技术细节与装置清单")}
        </summary>
        <p className="mt-3 mb-3 max-w-[900px] text-[13px] leading-relaxed text-muted-foreground">
          {tr(
            "Glossary: CV = controlled variable (temperature, level, pressure, composition); MV = manipulated variable; DV = measured disturbance; Dead time = delay before a valve move reaches a sensor; Hold = zero-move baseline (0 points on AIOGym Bench); Causal Oracle = ideal model-based reference using past data only (100 points); Multi-stage training = causal teacher warm-start followed by closed-loop adaptation and teacher-free on-policy RL inside Hflash, with all training-only modules removed at deployment.",
            "术语说明：CV = 被控量（温度、液位、压力、成分等）；MV = 操纵量；DV = 可测上游扰动；纯滞后 = 阀门动作后传感器开始反应的延迟时间；Hold = 阀门不动的基线（AIOGym Bench 0 分）；因果 Oracle = 仅用历史信息的理想参考控制器（100 分）；多阶段训练 = 在 Hflash 中依次进行因果教师热启、闭环交互适应与去教师在策略强化学习，部署时移除全部仅训练模块。",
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
          <h4 className="mb-2 text-sm font-semibold">{tr("Mechanistic plants (34 Training · 20 Frozen Eval + 3 External SciPy ODE)", "机理装置清单（训练 34 套 · 冻结评测 20 套 + 外部 SciPy ODE 3 套）")}</h4>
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
