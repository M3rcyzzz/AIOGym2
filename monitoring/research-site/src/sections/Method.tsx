import { ExternalLink } from "lucide-react"
import { Section } from "@/components/site"
import { useLang } from "@/lib/i18n"
import { NetworkDiagram, TrainingDiagram } from "@/sections/SeqDiagram"

/* Network design, Hflash simulator placement, and Stage 12 black-box two-stage training method.
   Written directly from live code on main:
   - Model: aio/seqnet.py (SeqAIO, ~131M params, 12 Transformer layers, width 768, 12 heads, QK-Norm, RoPE,
     8-lag cross-channel attention, EMA long memory, online DeltaNet coupling & delay memory with Cauchy
     outlier filtering and known-sign steady-state guardrail, parallel sequence training channel).
   - Simulator & Benchmark: Hflash (https://github.com/M3rcyzzz/Hflash), called strictly forward-only (no_grad).
   - Trainer: aio/nodiff_train.py + aio/nodiff_env.py (Stage A Online DAgger against public-instrument MPC ->
     Stage B 384-step Asymmetric PPO on real hard cost + trip penalty + training-only Critic + DiLoCo multi-GPU sync). */

type Item = [string, string]
type Block = { h: Item; items: Item[] }

const HFLASH_URL = "https://github.com/M3rcyzzz/Hflash"

const HFLASH_ROLES: { tag: Item; h: Item; t: Item }[] = [
  {
    tag: ["Training · forward-only", "训练 · 纯前向黑盒"],
    h: ["18 mechanistic scenes + 9 generated scenes", "18 族机理场景 + 9 类生成场景"],
    t: [
      "Training splits cleanly into two parts: 75% generated scenes across 12×5, 24×10, and 48×20 (9 families covering long dead time, nonlinearity, sudden unmeasured load shocks, hard limits, and faults) + 25% mechanistic scenes (18 ODE/DAE industrial units). Strictly forward-only simulation—no gradients flow through physics.",
      "训练场景清晰分为两部分：75% 为生成场景（跨 12×5、24×10、48×20 的 9 类程序化多变量场景，覆盖长纯滞后、强非线性、突发不可测负荷冲击、硬约束与故障），25% 为机理场景（18 族真实微分方程装置）；全程纯黑盒前向运行，不穿过仿真求导。",
    ],
  },
  {
    tag: ["Evaluation · inside Hflash", "评测 · Hflash 内置隔离"],
    h: ["20 unseen mechanistic scenes + frozen tracks", "20 族未见机理场景 + 冻结综合赛道"],
    t: [
      "Hard-blocked by automated runtime isolation guards from ever entering training: includes 20 unseen mechanistic scenes (14 MIT-licensed chemical/process units such as boilers, debutanizer, methanol, FCCU, BSM1 + 6 attributed industrial units including TEP, VAM, GasLib, Badgwell) plus frozen multi-scale, drift, fault, and blind-pairing tracks.",
      "由运行时代码守卫硬隔离、永不进入训练：包含 20 族未见机理场景（14 族 MIT 许可装置［锅炉、脱丁烷塔、甲醇、FCCU、BSM1 等］+ 6 族第三方署名工业装置［TEP、醋酸乙烯、GasLib 燃气管网、Badgwell 加热炉等］）以及固定未见多规模、漂移、故障与盲控赛道。",
    ],
  },
  {
    tag: ["Evaluation · outside Hflash", "评测 · 外部商业仿真"],
    h: ["NeqSim 3.30 & DWSIM 10.3 dynamic simulators", "NeqSim 3.30 与 DWSIM 10.3 商业级动态仿真"],
    t: [
      "Independent open-source commercial-grade process simulators run strictly zero-shot as final verification: a 5×5 two-stage oil-gas separator (NeqSim) and a 5×3 pressurized catalytic reactor (DWSIM), using completely different thermodynamic and ODE engines.",
      "独立于 Hflash 之外的外部商业级动态流程仿真软件，仅作最终零样本评测：5×5 两级油气分离系统（NeqSim）与 5×3 加压催化反应釜（DWSIM），热力学与数值求解内核完全不同。",
    ],
  },
]

const BLOCKS: Block[] = [
  { h: ["1 · Training: mechanistic scenes + generated scenes", "1 · 训练：机理场景与生成场景"], items: [
    ["Training scenes in Hflash are split strictly into two groups: 75% generated scenes (9 procedural families across 12×5, 24×10, and 48×20 scales) and 25% mechanistic scenes (18 first-principles ODE/DAE industrial units).", "训练场景严格分为两大块：75% 为生成场景（跨 12×5、24×10、48×20 三档规模的 9 类程序化场景），25% 为机理场景（18 族一阶原理微分/代数方程工业装置）。"],
    ["Plant dynamics cover time constants from 2.5 to 90 steps, pure dead times up to 4× the time constant, multi-variable interactions (decoupled, cascade, strong RGA coupling, separation, recycle), inverse response (non-minimum phase), integrating tank levels, nonlinear gain curves, and throughput-dependent delays.", "装置动态涵盖 2.5–90 步时间常数、最高达时间常数 4 倍的纯滞后、强交互与大循环耦合、反向响应（非最小相位）、积分型液位、弯曲非线性增益，以及随负荷变化的时变延迟。"],
    ["Harsh industrial disturbances and imperfections: large unmeasured step load shocks (4–12× allowed band), gradual setpoint and grade ramps, operating-limit shifts, valve rate limits, stiction, sensor noise, slow analyzers, and 10%–20% actuator/sensor faults.", "涵盖真实工厂的典型冲击与非理想因素：4–12 倍带宽的突发不可测负荷冲击、设定值与牌号渐变、约束限位收紧、阀门速率限制与粘滑、测量噪声、慢分析仪，以及 10%–20% 阀门/传感器故障。"],
    ["75% of training episodes publish the standard loop pairing and valve direction; 25% hide both completely so the model learns to identify loop behavior online from live instrument history.", "75% 的训练回合提供常规回路配对与正反作用方向；25% 完全隐藏，逼迫模型只凭实时仪表变化自主摸清装置规律。"],
  ]},
  { h: ["2 · Deployed model: one pure neural network", "2 · 上线模型：单一独立神经网络"], items: [
    ["~131M active parameters (12 Transformer layers, hidden width 768, 12 attention heads, RoPE, QK-Norm). Every CV, DV, and valve shares the same encoder, so one set of weights handles any plant size without architectural changes.", "约 1.31 亿活跃参数（12 层 Transformer、宽 768、12 注意力头、RoPE 与 QK-Norm）。所有被控量、可测扰动和阀门共享编码器，一套权重直接通控任意规模装置。"],
    ["Each layer combines temporal attention over the past 128 steps, multi-lag cross-channel attention across 8 fixed delays (1 to 64 steps) to span long dead times, simultaneous cross-channel attention for multivariable coordination, and a feed-forward network.", "每层串联四步：自身过去 128 步的时间注意力、跨越 1–64 步 8 档延迟的多滞后跨通道注意力（直接对齐长纯滞后）、同刻全通道交互注意力（协调多变量耦合与让步），以及前馈网络。"],
    ["Two persistent recurrent memories extend memory far beyond 128 steps: a multi-timescale EMA per channel (4–2,048 steps) for slow drift and levels, and an online linear-attention coupling memory (DeltaNet) that tracks live valve-to-sensor gains and in-flight moves in the delay pipe, protected by Cauchy outlier filtering against sudden load shocks and a steady-state sign guardrail when direction is known.", "两条递推记忆将感知范围延展到 128 步之外：一是每通道多尺度指数移动平均（4–2,048 步）捕捉慢漂移与液位；二是在线线性注意力耦合记忆（DeltaNet），实时估计各阀对各读数的因果增益并汇总延迟管道里的在途动作，配备抗离群滤波防突发冲击干扰，并在已知正反作用时保护稳态方向。"],
    ["Each valve outputs its next move increment directly through an adaptive step-size scale and tanh rate-limit clipping. There is no underlying PID, no online system-identification solver, and no MPC optimizer at runtime.", "每个阀门直接经自适应步幅缩放和 tanh 速率限幅输出下一步增量；部署运行态下底层不套 PID，没有任何在线辨识或优化求解器。"],
  ]},
  { h: ["3 · Black-box training: Online DAgger → Counterfactual GRPO", "3 · 纯黑盒强化学习主线（在线 DAgger 打底 → 同批多试 GRPO）"], items: [
    ["Decoupled sampling and learning: Hflash runs purely forward (no autograd graph), recording instrument packets and recurrent states into trajectory chunks; GPU training then runs fast parallel (B, T) Transformer forward/backward passes via FlashAttention / SDPA.", "采样与学习彻底解耦：Hflash 纯前向采集轨迹并记录各步记忆快照，GPU 侧再把整段序列以 (B, T) 维度一次性并行送入 Transformer（FlashAttention / SDPA）做高速更新。"],
    ["Stage A — Online DAgger warm-up: 85% student closed-loop rollouts + 15% teacher rollouts. On paired episodes only, the model learns from a training-only MPC teacher that uses ONLY public instruments (never peeking at unmeasured loads), rapidly building steady-state accuracy and zero-trip safety. Blind episodes never copy the teacher.", "阶段 A（在线 DAgger 打底）：85% 回合由模型自己闭环跑、15% 由老师带跑；仅在告知配对回合模仿只看公开仪表的 MPC 老师（绝不偷看隐藏负荷），快速立住零静差、零跳停底子；盲控回合绝不抄老师。"],
    ["Stage B — Long-Horizon Black-Box RL (PPO → Counterfactual GRPO): drops both teacher imitation and Critic value networks, running 4 parallel rollouts on the exact same plant, event, and noise seed (Group Relative Policy Optimization) over 384-step horizons (γ = 0.995). Comparing the 4 trials directly cancels plant-difficulty variance and optimizes the true undistorted control cost and trip cliff directly.", "阶段 B（长视野纯黑盒强化学习：PPO → 同批多试 GRPO）：彻底脱离老师与价值网络，在完全相同的装置、事件与噪声种子下并行试跑 4 次做组内相对对比（GRPO），消除不同装置难易度带来的方差，在 384 步长视野（γ = 0.995）上直接优化真实未扭曲控制代价与跳停悬崖。"],
    ["Multi-scale block exploration & anti-drift optimization: piecewise-constant 1/4/8-step exploration noise penetrates slow plant dead times without triggering trips, scaled by valve count across 12×5 to 48×20. A moving EMA KL trust region and matched 1D/2D Muon + AdamW step scales keep long multi-GPU runs (via DiLoCo) stable without bias drift.", "多尺度分块探索与防漂移优化：采用 1/4/8 步分块持续探索噪声穿透工业装置的低通纯滞后，并按阀门数缩放幅度适配 12×5 至 48×20；配合滑动参考策略 KL 信任域与 Muon/AdamW 1D/2D 步幅对齐，使多卡协同（DiLoCo）长跑全程零漂移。"],
  ]},
  { h: ["4 · Evaluation suites and unified scoring", "4 · 评测体系与统一打分标准"], items: [
    ["All evaluation scenes are strictly isolated from training: (1) 20 unseen mechanistic scenes in Hflash (14 MIT-licensed + 6 attributed industrial units); (2) frozen multi-scale, permanent drift, concurrent fault, and blind-pairing tracks; and (3) external commercial-grade NeqSim 3.30 (5×5) and DWSIM 10.3 (5×3) dynamic simulators.", "全部评测场景均与训练严格隔离：（1）Hflash 20 族未见机理场景（14 族 MIT 许可 + 6 族第三方署名工业装置）；（2）冻结多规模、永久漂移、并发故障与盲控综合赛道；（3）完全独立的外部商业仿真 NeqSim 3.30（5×5）与 DWSIM 10.3（5×3）。"],
    ["True control cost: counts out-of-band tracking error, zone limit violations, and trips on true noiseless plant values (any trip incurs a severe terminal cliff). On the 0–100 summary scale used in Section 03 charts, 0 = valves frozen and 100 = oracle MPC envelope.", "真实控制代价按装置无噪声真值累计超带宽误差、区间越限与跳停惩罚（任何跳停都计重罚）。第 03 节柱状/折线图采用 0–100 统一分制：0 分 = 阀门不动，100 分 = oracle MPC 上界。"],
    ["Every controller runs the exact same plant, events, and noise seed. Engineering references: self-tuning PID (tuned from exact initial step response), static-model MPC (given the exact initial linear model with public-instrument offset-free observer), and oracle MPC (ideal upper bound knowing true internal state).", "所有控制器均在完全相同的装置、事件与噪声种子下同台对比。三条工程参照：自整定PID（按起始精确阶跃响应整定）、静态模型MPC（持有固定初始精确模型并靠公开仪表无静差校正）、oracle MPC（掌握装置实时真相的理论上限）。"],
  ]},
]

const MECH: [Item, Item, string][] = [
  [
    ["Training · Mechanistic scenes", "训练 · 机理场景"],
    ["18 first-principles ODE/DAE industrial units (quadruple tank, pH neutralizer, exothermic CSTR, Van de Vusse reactor, evaporator, distillation column, compressor, heat-exchanger network, building heating, ammonia converter, multi-delay column, heat-integrated reactor, interacting tanks, etc.), paired with 9 generated training scenes.", "18 族一阶原理化工与过程微分方程装置（四容水箱、pH 中和槽、放热 CSTR、Van de Vusse 反应器、蒸发器、精馏塔、离心压缩机、换热网络、建筑供暖、合成氨转化炉、多滞后精馏塔、热集成反应釜、强耦合水箱网等），与 9 类生成场景共同组成训练场景。"],
    "18",
  ],
  [
    ["Evaluation · Mechanistic scenes (strictly never trained)", "评测 · 机理场景（训练全程零接触）"],
    ["20 unseen mechanistic scenes inside Hflash (14 MIT-licensed units: boilers, BSM1 wastewater, debutanizer, methanol & benzene–toluene columns, FCCU, fed-batch bioreactor, crystallizer, Williams–Otto, MMA polymerization, data-center chiller, PEM electrolyzer, paper headbox; plus 6 attributed industrial units: TEP 4-MV/9-MV, VAM, GasLib-24, IFAC refrigeration, Badgwell heater) + 2 external commercial simulators (NeqSim 5×5 & DWSIM 5×3).", "Hflash 内置 20 族未见机理评测场景（14 族 MIT 许可：工业锅炉、BSM1 污水处理、脱丁烷塔、甲醇与苯-甲苯精馏塔、FCCU 催化裂化、补料分批生物反应器、结晶器、Williams–Otto 反应器、MMA 聚合、数据中心液冷、PEM 电解槽、造纸流浆箱；另 6 族第三方署名工业装置：TEP 两档规模、醋酸乙烯 VAM、GasLib-24 燃气管网、IFAC 制冷与 Badgwell 加热炉）+ 2 套外部商业仿真（NeqSim 5×5 与 DWSIM 5×3）。"],
    "20 + 2",
  ],
]

const TERMS: Item = [
  "Common terms: a controlled variable (CV) is a reading to regulate (temperature, level, pressure, composition); a manipulated variable (MV) is a valve or actuator the controller moves; allowed band is the target tolerance; a zone variable only needs to stay within limits; a measured disturbance (DV) is a measurable upstream load; pure dead time is transport delay before a valve move reaches a sensor. Training terms: DAgger (online imitation on the model's own closed-loop trajectories), PPO / GRPO (standard policy-gradient RL; GRPO compares 4 parallel trials on the exact same plant & disturbance without a value network), KL trust region (keeps each update smoothly bounded relative to a slow-moving reference policy).",
  "常用术语说明：被控变量（CV）是需要稳住的工艺读数（温度、液位、压力、成分等）；操纵变量（MV）是控制器调节的阀门或执行器；允许带宽是目标允许误差范围；区间量只需保持在上下限内；可测扰动（DV）是能测到但不受阀门控制的上游负荷；纯滞后（死时间）是阀门动作后传感器尚未看到响应的传输延迟。训练术语：DAgger（在线纠偏模仿，在模型自己跑出的闭环轨迹上按老师建议纠偏）、PPO / GRPO（主流策略梯度强化学习；GRPO 在同一装置与扰动上并行试跑 4 次做组内对比，无需价值网络）、KL 信任域（将每次策略更新平稳约束在慢速滑动参考策略附近）。",
]

const IO_IN: { h: Item; items: Item[] }[] = [
  { h: ["Each controlled variable (CV), 12 numbers", "每个被控变量（CV），12 个无量纲数"], items: [
    ["Current deviation from setpoint, divided by its allowed band", "当前读数与目标值的偏差（以允许带宽为单位）"],
    ["Reading change since the previous control step", "相比上一步的读数变化量"],
    ["Lower and upper constraint limits relative to the target", "相对目标的上下约束限位（区间量只给限位、无目标）"],
    ["Mode (setpoint tracking vs. zone constraint) and priority weight", "控制类型（目标跟踪或区间约束）与重要性权重"],
    ["Recent setpoint shift, analyzer sample age, and step interval", "设定值刚发生的变动、分析仪样本延迟与控制周期"],
  ]},
  { h: ["Measured disturbances (DV)", "可测扰动（DV）"], items: [
    ["Feed flow, upstream load, or ambient readings encoded in the same 12-number format and flagged as uncontrollable by valves", "进料流量、上游负荷或环境温度等前馈读数，采用同样的 12 维格式，并标明不受任何阀门控制"],
  ]},
  { h: ["Each manipulated variable / valve (MV), 6 numbers", "每个操纵变量 / 阀门（MV），6 个无量纲数"], items: [
    ["Current valve position within operator limits (−1 at low limit, +1 at high limit)", "当前阀位在操作员限位内的归一化开度（下限 −1，上限 +1）"],
    ["Previous valve move and maximum allowed move per step (rate limit)", "上一步实际动作量，以及单步允许的最大速率限制"],
    ["Action direction: whether opening raises or lowers its paired CV (hidden in 25% of episodes)", "正反作用方向：开大阀门会使配对读数上升还是下降（25% 回合隐藏）"],
  ]},
  { h: ["Loop pairing table", "回路配对表"], items: [
    ["Which valve is conventionally paired with which CV (optional commissioning hint; hidden in 25% of episodes)", "常规工程上哪个阀主管哪个被控量（投运参考提示，25% 回合完全隐藏）"],
  ]},
]

const IO_NOT: Item[] = [
  ["The plant mathematical model, transfer functions, or physics equations", "装置数学模型、传递函数或物理方程"],
  ["Commissioning step tests or impulse/step response curves", "投运阶跃测试数据或阶跃响应曲线"],
  ["Plant type, equipment identity, variable names, or physical units", "装置类型、设备编号、变量物理名称或量纲单位"],
  ["Any future setpoints, disturbances, or faults", "未来将发生的设定值切换、扰动或设备故障"],
]

function HflashCard({ L, tr }: { L: (t: Item) => string; tr: (en: string, zh: string) => string }) {
  return (
    <div className="rounded-[10px] border border-[var(--chart-1)]/40 bg-card p-4 sm:p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-base font-semibold">
            {tr("Where Hflash fits: black-box simulation engine & zero-leakage benchmark", "Hflash 的位置：开源黑盒仿真引擎与零泄漏考场")}
          </h4>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {tr(
              "AIOGym2 trains the control model; Hflash is the standalone simulator and benchmark repository cleanly split into Training (18 mechanistic + 9 generated scenes) and Evaluation (20 unseen mechanistic scenes + frozen tracks).",
              "AIOGym2 负责训练通用控制模型，Hflash 是独立维护的开源仿真与基准仓库，全部场景统一只分为「训练（18 机理场景 / 9 生成场景）」与「评测（20 未见机理场景 + 冻结赛道）」。",
            )}
          </p>
        </div>
        <a
          href={HFLASH_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 rounded-full border border-[var(--chart-1)]/40 bg-[var(--surface)] px-3 py-1 text-[13px] font-medium text-[var(--chart-1)] hover:bg-accent"
        >
          <span>M3rcyzzz/Hflash</span>
          <ExternalLink className="size-3.5" />
        </a>
      </div>
      <div className="grid gap-2.5 md:grid-cols-3">
        {HFLASH_ROLES.map((r, i) => (
          <div key={i} className="rounded-[8px] border bg-surface p-3">
            <span className="inline-block text-[12px] font-semibold uppercase tracking-wide text-[var(--chart-1)]">{L(r.tag)}</span>
            <p className="mt-1 text-sm font-semibold">{L(r.h)}</p>
            <p className="mt-1 text-[13px] leading-relaxed text-foreground/80">{L(r.t)}</p>
          </div>
        ))}
      </div>
    </div>
  )
}

function IODiagram({ L, tr }: { L: (t: Item) => string; tr: (en: string, zh: string) => string }) {
  return (
    <div className="rounded-[10px] border bg-card p-4 sm:p-5">
      <h4 className="mb-3 text-base font-semibold">{tr("Interface: what the model receives and outputs each step", "接口边界：模型每一步拿到什么、给出什么")}</h4>
      <div className="grid items-stretch gap-3 lg:grid-cols-[1.6fr_auto_1fr]">
        <div className="grid gap-2 sm:grid-cols-2">
          {IO_IN.map((g, i) => (
            <div key={i} className="rounded-[8px] border bg-surface p-3">
              <p className="mb-1 text-sm font-semibold">{L(g.h)}</p>
              <ul className="list-disc space-y-1 pl-4">{g.items.map((t, j) => <li key={j} className="text-[13px] leading-relaxed text-foreground/80">{L(t)}</li>)}</ul>
            </div>
          ))}
        </div>
        <div className="flex flex-col items-center justify-center gap-2 py-1">
          <span aria-hidden className="text-xl text-muted-foreground lg:hidden">↓</span>
          <div className="rounded-[8px] border border-[var(--fx-black)] bg-[var(--fx-black)] px-4 py-3 text-center text-white">
            <p className="text-sm font-semibold">{tr("End-to-end model", "端到端控制模型")}</p>
            <p className="num text-[13px] text-[var(--fx-lime)]">{tr("~131M params", "约 1.31 亿参数")}</p>
            <p className="text-[13px] text-white/75">{tr("Reads only instrument history", "仅凭历史仪表数据决策")}</p>
          </div>
          <span aria-hidden className="text-xl text-muted-foreground lg:hidden">↓</span>
        </div>
        <div className="flex flex-col gap-2">
          <div className="rounded-[8px] border-2 border-[var(--fx-black)] p-3">
            <p className="mb-1 text-sm font-semibold">{tr("Output: direct valve increments", "输出：每个阀门的下一步动作增量")}</p>
            <p className="text-[13px] leading-relaxed text-foreground/80">{tr("One move increment per valve, bounded by its rate limit. No PID loop underneath—it drives every actuator directly.", "每个阀门输出一个控制增量，严格限幅在单步速率限制以内。底层没有 PID，直接驱动阀门。")}</p>
          </div>
          <div className="rounded-[8px] border border-dashed p-3">
            <p className="mb-1 text-sm font-semibold">{tr("Explicitly never given", "明确不给的信息")}</p>
            <ul className="list-disc space-y-1 pl-4">{IO_NOT.map((t, j) => <li key={j} className="text-[13px] leading-relaxed text-foreground/80">{L(t)}</li>)}</ul>
          </div>
        </div>
      </div>
    </div>
  )
}

export function Method() {
  const { tr } = useLang()
  const L = (t: Item) => tr(t[0], t[1])
  return (
    <Section id="method" index="02" title={tr("Model, Hflash simulator, and training method", "模型、Hflash 仿真与训练方法")}>
      <p className="mb-4 max-w-[900px] text-sm leading-relaxed text-foreground/85">
        {tr(
          "One pretrained neural network acts as a general-purpose APC controller: every step it reads dimensionless instrument history and outputs valve moves directly, with no control formulas, system-identification routine, or online optimizer inside. We run our open-source simulator Hflash strictly as a black box (no gradients through physics) on Training scenes (18 mechanistic + 9 generated) in two stages—Online DAgger followed by long-horizon Counterfactual GRPO—and verify zero-shot on isolated Evaluation scenes (20 unseen mechanistic units + frozen tracks) plus external commercial simulators (NeqSim and DWSIM).",
          "我们用一张预训练神经网络直接充当通用先进过程控制器（APC）：每一步只读无量纲历史仪表数据，直接输出各阀门动作增量，内部不写任何控制公式、辨识算法或在线优化求解器。训练侧以纯黑盒方式在开源引擎 Hflash 的训练场景（18 族机理场景 + 9 类生成场景）上分两阶段推进——先用在线 DAgger 打底，再用长视野同批多试 GRPO 强化学习突破老师上限——最后在严格隔离的评测场景（20 族未见机理 + 冻结综合赛道）与外部商业仿真（NeqSim、DWSIM）上零样本验收。",
        )}
      </p>

      <div className="flex flex-col gap-4">
        <HflashCard L={L} tr={tr} />
        <IODiagram L={L} tr={tr} />
        <NetworkDiagram />
        <TrainingDiagram />
      </div>

      <details className="group mt-4 rounded-[10px] border px-4 py-3">
        <summary className="cursor-pointer text-sm font-semibold">
          {tr("Full technical specification: Training vs. Evaluation scenes, two-stage black-box RL, and scoring", "展开完整技术说明：训练与评测场景划分、两阶段黑盒训练与打分细则")}
        </summary>
        <p className="mt-3 mb-3 max-w-[900px] text-sm leading-relaxed text-foreground/85">{L(TERMS)}</p>
        <div className="grid gap-3 lg:grid-cols-2">
          {BLOCKS.map((b, i) => <BlockCard key={i} b={b} L={L} />)}
        </div>
        <div className="mt-3"><MechCard L={L} tr={tr} /></div>
      </details>
    </Section>
  )
}

function BlockCard({ b, L }: { b: Block; L: (t: Item) => string }) {
  return (
    <article className="rounded-[10px] border bg-card p-4">
      <h4 className="mb-2 text-sm font-semibold">{L(b.h)}</h4>
      <ul className="list-disc space-y-1.5 pl-4">{b.items.map((t, i) => <li key={i} className="text-sm leading-relaxed text-foreground/80">{L(t)}</li>)}</ul>
    </article>
  )
}

function MechCard({ L, tr }: { L: (t: Item) => string; tr: (en: string, zh: string) => string }) {
  return (
    <article className="rounded-[10px] border bg-card p-4">
      <h4 className="mb-2 text-sm font-semibold">{tr("Mechanistic scenes (18 Training · 20 Evaluation) + external simulators", "机理场景清单（训练 18 族 · 评测 20 族）与外部商业仿真")}</h4>
      <p className="mb-2 text-sm leading-relaxed text-foreground/80">
        {tr(
          "Built from published chemical and process engineering ODE/DAE equations inside Hflash. Only the 18 training mechanistic scenes may enter training; all 20 evaluation mechanistic scenes (plus external NeqSim and DWSIM) are strictly evaluation-only.",
          "基于公开化工与过程工程微分/代数方程构建于 Hflash 中。仅 18 族训练机理场景进入训练；其余 20 族评测机理场景以及外部 NeqSim / DWSIM 商业仿真均永久隔离、只作评测。",
        )}
      </p>
      <ul className="space-y-2">{MECH.map(([h, t, c], i) => (
        <li key={i} className="border-t pt-2 text-sm first:border-t-0 first:pt-0">
          <span className="font-medium">{L(h)} <span className="num text-muted-foreground">· {c}</span></span>
          <p className="leading-relaxed text-foreground/80">{L(t)}</p>
        </li>
      ))}</ul>
    </article>
  )
}
