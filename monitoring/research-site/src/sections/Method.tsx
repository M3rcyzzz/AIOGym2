import { ExternalLink } from "lucide-react"
import { Section } from "@/components/site"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useLang } from "@/lib/i18n"
import { NetworkDiagram, TrainingDiagram } from "@/sections/SeqDiagram"

/* 02 · How the controller works, interface boundary, Hflash split, and black-box RL pipeline.
   Architecture of the historical experiments:
   - Public release (Stage 15B r50): aio/seqnet.py (SeqAIO, ~131M) + aio/nodiff_train.py (Online DAgger -> Counterfactual GRPO).
   - Earlier experiment (DenseAPC v2): aio/dense_apc.py (NeuralPairMemory lags 1..128) + aio/dense_train.py (Online DAgger + per-CV Critic).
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
      "The reported experiments include 20 Hflash mechanistic cases, synthetic tracks, NeqSim and DWSIM.",
      "存档评测涵盖 Hflash 的 20 个机理案例、合成赛道和外部仿真器 NeqSim 与 DWSIM。",
    ],
  },
]

const SPEC_BLOCKS: Block[] = [
  {
    h: ["1 · Training pool in Hflash (black-box forward-only)", "1 · Hflash 训练池（纯黑盒闭环采样）"],
    items: [
      [
        "75% generated scenes across 12×5, 24×10, and 48×20 (9 families: 2.5–90 step time constants, dead times up to 4× τ, inverse response, integrating levels, nonlinearity, 4–12× band load shocks, and 10%–20% faults).",
        "75% 生成场景（跨 12×5、24×10、48×20 的 9 类装置，涵盖 2.5–90 步惯性、最高 4 倍纯滞后、反向响应、积分液位、非线性、4–12 倍突发负荷冲击与 10%–20% 故障）。",
      ],
      [
        "25% mechanistic scenes (18 first-principles ODE/DAE industrial units); 25% of training episodes hide loop pairing and valve direction completely (blind pairing).",
        "25% 机理场景（18 族一阶原理微分方程装置）；25% 回合完全隐藏配对与正反方向，训练在线盲控辨识。",
      ],
    ],
  },
  {
    h: ["2 · Evaluation and scoring", "2 · 评测与计分"],
    items: [
      [
        "The 20 mechanistic cases were outside the training pool for this release. The team saw benchmark results during development.",
        "这版模型的训练池不含这 20 个机理案例。研发期间可查看基准成绩。",
      ],
      [
        "Scores compare loss against frozen Hold and oracle references. Negative scores approach −100 smoothly. Failure and trip flags are recorded separately.",
        "评分以冻结的不动与 oracle 代价为参照。负分平滑趋近 −100，失效和跳停由独立标记记录。",
      ],
    ],
  },
  {
    h: ["3 · Network architecture (SeqAIO and DenseAPC v2)", "3 · 网络结构（公开版 SeqAIO 与早期实验 DenseAPC v2）"],
    items: [
      [
        "Shared channel encoders map CVs/DVs (12 features) and MVs (6 features) into 768-dim tokens for the different plant sizes tested.",
        "共享编码器把每路被控量/扰动与阀门映射为 768 维向量，在多种规模的仿真装置上使用相同权重。",
      ],
      [
        "12 Transformer layers combine causal time attention, multi-lag cross-channel attention, simultaneous coordination, multi-timescale EMA (4–2,048 steps), and shock-resistant online coupling memory (DeltaNet in 15B r50; pure-neural NeuralPairMemory in DenseAPC v2).",
        "12 层 Transformer 串联因果时间注意力、多滞后跨通道注意力、全变量协同、多尺度 EMA（4–2,048 步）与抗扰动在线耦合记忆（公开版 15B 为 DeltaNet；早期 DenseAPC v2 升级为纯神经 NeuralPairMemory）。",
      ],
    ],
  },
  {
    h: ["4 · Training recipes (15B r50 vs. DenseAPC v2)", "4 · 训练路线（15B r50 与 DenseAPC v2）"],
    items: [
      [
        "Public Stage 15B r50: Online DAgger warm-up (public-instrument MPC teacher on told episodes only) → 384-step Counterfactual GRPO (4 parallel rollouts per seed, 1/4/8-step block exploration, EMA KL trust region).",
        "公开版 15B r50：先用只看公开仪表的 MPC 老师做在线 DAgger 打底（盲控回合不抄老师），再转 384 步同批多试 GRPO 强化学习（1/4/8 步分块探索穿透滞后 + 滑动 KL 信任域）。",
      ],
      [
        "Earlier DenseAPC v2 experiment: fault/drift Online DAgger across all 18 training mechanistic units + post-ID blind distillation, paired with a training-only calibrated per-CV TD3+BC Critic.",
        "早期 DenseAPC v2：使用覆盖全 18 族漂移训练机理的在线 DAgger 与盲控辨识后蒸馏，配合仅在训练期使用的校准逐 CV TD3+BC Critic，验证大尺寸多变量、并发故障与跳停控制表现。",
      ],
    ],
  },
]

const MECH_LIST: [Item, Item, string][] = [
  [
    ["Training · Mechanistic scenes", "训练 · 机理场景"],
    [
      "18 ODE/DAE units inside Hflash (quadruple tank, pH neutralizer, exothermic CSTR, Van de Vusse reactor, evaporator, distillation column, compressor, heat-exchanger train, building heating, ammonia converter, etc.).",
      "18 族微分方程装置（四容水箱、pH 中和、放热 CSTR、Van de Vusse 反应器、蒸发器、精馏塔、压缩机、换热网络、建筑供暖、合成氨转化炉等），与 9 类生成场景共同组成训练池。",
    ],
    "18",
  ],
  [
    ["Evaluation · Mechanistic cases", "评测 · 机理场景"],
    [
      "20 Hflash cases (14 MIT: boilers, BSM1 wastewater, debutanizer, methanol & benzene–toluene columns, FCCU, fed-batch bioreactor, crystallizer, Williams–Otto, MMA, chiller, PEM, headbox; + 6 attributed: TEP 4-MV/9-MV, VAM, GasLib-24, refrigeration, Badgwell) + NeqSim 3.30 (5×5) & DWSIM 10.3 (5×3).",
      "20 个 Hflash 机理案例（14 族 MIT：汽包锅炉、BSM1、脱丁烷塔、甲醇/苯-甲苯塔、FCCU、补料生物反应、结晶器、Williams–Otto、MMA、冷机、PEM、流浆箱；+ 6 族署名：TEP 两档、VAM、GasLib-24、制冷、Badgwell）+ 外部 NeqSim 3.30（5×5）与 DWSIM 10.3（5×3）。",
    ],
    "20 + 2",
  ],
]

export function Method() {
  const { tr } = useLang()
  const L = (t: Item) => tr(t[0], t[1])

  return (
    <Section id="method" index="02" title={tr("How it works", "做法与结构")}>
      <p className="mb-4 max-w-[860px] text-sm leading-relaxed text-foreground/85">
        {tr(
          "The public Stage 15B r50 model reads normalized instrument data and outputs changes to manipulated variables. TEP and VAM retain their regulatory loops. GasLib includes compressor pressure setpoints.",
          "公开版 15B r50 读取归一化的仪表数据，输出操纵量增量。TEP 和 VAM 仿真保留了底层调节回路，GasLib 的操纵量包含压缩机出口压力设定值。",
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
                <h3 className="text-base font-semibold">{tr("Hflash · Stage 15B simulation setup", "Hflash · 15B 仿真配置")}</h3>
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
                  <p className="mt-1 text-sm font-semibold">{tr("9 generated families (75%) + 18 mechanistic units (25%)", "9 类生成场景（75%）+ 18 族机理场景（25%）")}</p>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">
                    {tr("Covers 12×5 to 48×20 scales, long dead times, nonlinearity, unmeasured load shocks, hard limits, and faults.", "覆盖 12×5 至 48×20 规模、长纯滞后、非线性、突发负荷冲击、硬约束与并发故障。")}
                  </p>
                </div>
                <div className="rounded-[8px] border bg-surface p-3">
                  <span className="text-[13px] font-semibold text-[var(--chart-1)]">{tr("Evaluation pool", "评测池")}</span>
                  <p className="mt-1 text-sm font-semibold">{tr("20 mechanistic cases + frozen tracks + NeqSim & DWSIM", "20 个机理案例、冻结赛道及外部仿真")}</p>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-foreground/80">
                    {tr("Includes 14 MIT + 6 attributed ODE/DAE scenes (TEP, VAM, GasLib, Badgwell, Refrig) plus external NeqSim 3.30 & DWSIM 10.3.", "含 14 族 MIT 与 6 族署名机理（TEP、VAM、GasLib、Badgwell、制冷），以及外部 NeqSim 3.30 与 DWSIM 10.3 零样本评测。")}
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
          <h4 className="mb-2 text-sm font-semibold">{tr("Mechanistic plants (18 Training · 20+2 Evaluation)", "机理场景清单（训练 18 族 · 评测 20+2 族）")}</h4>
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
