import { useLang } from "@/lib/i18n"

/* Architecture diagrams matching live code on main:
   - NetworkDiagram: aio/seqnet.py (SeqAIO: ~131M params, width 768, 12 Transformer layers, 12 heads,
     QK-Norm, RoPE, 8-lag cross-channel attention across 1/3/8/16/24/36/48/64 steps, multi-timescale EMA
     channel memory, online DeltaNet coupling & in-flight delay memory with Cauchy outlier filtering and
     known-sign steady-state guardrail, adaptive-scale direct valve readout).
   - TrainingDiagram: Hflash (black-box forward simulator, zero gradients through physics) + aio/nodiff_train.py
     two-stage black-box training: Stage A Online DAgger (public-instrument MPC teacher on told episodes only)
     -> Stage B Long-Horizon Asymmetric PPO (384-step rollouts, gamma=0.995, real hard cost + trip penalty,
     training-only asymmetric Critic reading Hflash true state + probing progress, KL anchor to Stage A,
     parallel (B, T) Transformer updates, distributed Muon/AdamW via DiLoCo). */

type Item = [string, string]

function Pill({ tone, children }: { tone: "deploy" | "train" | "feedback" | "grad"; children: React.ReactNode }) {
  const cls =
    tone === "deploy"
      ? "border-[var(--fx-black)] bg-[var(--fx-black)] text-white"
      : tone === "feedback"
        ? "border-[var(--chart-3)]/40 bg-[var(--ok-bg)] text-[var(--ok)]"
        : tone === "grad"
          ? "border-[var(--chart-2)]/40 bg-[var(--warn-bg)] text-[var(--warn)]"
          : "border-[var(--chart-1)]/35 bg-[var(--surface)] text-[var(--chart-1)]"
  return <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[13px] font-medium ${cls}`}>{children}</span>
}

function NetworkSvg() {
  const { tr } = useLang()
  return (
    <div className="overflow-x-auto rounded-[8px] border bg-[var(--surface)] p-2 sm:p-3">
      <svg
        viewBox="0 0 1020 442"
        className="mx-auto block h-auto min-w-[760px] w-full"
        role="img"
        aria-label={tr("End-to-end control network architecture diagram", "端到端控制网络结构示意图")}
      >
        <defs>
          <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--fx-black)" />
          </marker>
          <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--chart-3)" />
          </marker>
          <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--chart-1)" />
          </marker>
        </defs>

        {/* Outer deployment boundary */}
        <rect x="8" y="8" width="1004" height="426" rx="10" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="1.5" />
        <rect x="20" y="18" width="328" height="24" rx="12" fill="var(--fx-black)" />
        <text x="184" y="34" textAnchor="middle" fontSize="12" fontWeight="600" fill="#ffffff">
          {tr("Deployed Runtime · One Standalone Neural Network", "上线部署态 · 单一独立神经网络（无公式与求解器）")}
        </text>
        <text x="996" y="34" textAnchor="end" fontSize="12" fill="var(--fx-black-4)">
          {tr("~131M params · one set of weights for any plant size", "约 1.31 亿参数 · 一套权重直接适配任意规模装置")}
        </text>

        {/* Column 1: Inputs & Tokenization */}
        <rect x="22" y="64" width="186" height="84" rx="7" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
        <text x="115" y="88" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--fx-black)">
          {tr("CV & DV Readings", "被控量与可测扰动")}
        </text>
        <text x="115" y="108" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("12 normalized features", "每路 12 维无量纲读数")}
        </text>
        <text x="115" y="128" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Shared encoder → 768d", "共享编码器 → 768 维")}
        </text>

        <rect x="22" y="162" width="186" height="84" rx="7" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
        <text x="115" y="186" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--fx-black)">
          {tr("Valve States (MV)", "阀门状态与上步动作")}
        </text>
        <text x="115" y="206" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("6 features + last move", "6 维状态 + 上一步增量")}
        </text>
        <text x="115" y="226" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Shared encoder → 768d", "共享编码器 → 768 维")}
        </text>

        {/* Optional pairing hint box */}
        <rect x="22" y="262" width="186" height="50" rx="7" fill="#ffffff" stroke="var(--chart-1)" strokeWidth="1.3" strokeDasharray="4 3" />
        <text x="115" y="283" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--chart-1)">
          {tr("Loop Pairing (optional)", "回路配对提示（可选）")}
        </text>
        <text x="115" y="301" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Attention bias (hidden in 25%)", "仅作注意力偏置（25% 隐藏）")}
        </text>

        {/* Layer 0 Sum node */}
        <circle cx="246" cy="155" r="15" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.8" />
        <text x="246" y="160" textAnchor="middle" fontSize="16" fontWeight="700" fill="var(--ok)">+</text>
        <line x1="208" y1="106" x2="233" y2="145" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
        <line x1="208" y1="204" x2="233" y2="165" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
        <line x1="261" y1="155" x2="288" y2="155" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#arr-ink)" />

        {/* Pairing path into Backbone C */}
        <path d="M208 287 H268 V246 H288" fill="none" stroke="var(--chart-1)" strokeWidth="1.4" strokeDasharray="4 3" markerEnd="url(#arr-blue)" />

        {/* Column 2: 12-Layer Transformer Backbone */}
        <rect x="292" y="60" width="326" height="248" rx="9" fill="var(--fx-black)" />
        <text x="455" y="84" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#ffffff">
          {tr("12-Layer Transformer Backbone (×12)", "12 层时空 Transformer 主干（重复 ×12）")}
        </text>
        <text x="455" y="102" textAnchor="middle" fontSize="12" fill="var(--fx-lime)">
          {tr("Width 768 · 12 heads · Pre-LayerNorm + Residual", "宽 768 · 12 注意力头 · Pre-LayerNorm 残差")}
        </text>

        {/* 4 sub-blocks inside the backbone */}
        <rect x="308" y="114" width="294" height="39" rx="5" fill="#18202c" stroke="#364152" strokeWidth="1.2" />
        <text x="320" y="131" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("A. Temporal Attention (past 128 steps)", "A. 时间注意力（回看自身过去 128 步）")}</text>
        <text x="320" y="147" fontSize="11.5" fill="#cbd5e1">{tr("RoPE · QK-Norm · KV Cache at runtime", "RoPE 位置编码 · QK-Norm · 运行时 KV 缓存")}</text>

        <rect x="308" y="161" width="294" height="39" rx="5" fill="#18202c" stroke="var(--chart-3)" strokeWidth="1.2" />
        <text x="320" y="178" fontSize="12.5" fontWeight="600" fill="var(--fx-lime)">{tr("B. Multi-Lag Cross-Channel Attention", "B. 多滞后跨通道注意力（覆盖纯滞后）")}</text>
        <text x="320" y="194" fontSize="11.5" fill="#cbd5e1">{tr("Lags 1, 3, 8, 16, 24, 36, 48, 64 + coupling bias", "直接回看 1–64 步 8 档延迟 + 在线耦合偏置")}</text>

        <rect x="308" y="208" width="294" height="39" rx="5" fill="#18202c" stroke="var(--chart-3)" strokeWidth="1.3" />
        <text x="320" y="225" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("C. Cross-Channel Attention", "C. 同刻跨通道注意力（多变量协同）")}</text>
        <text x="320" y="241" fontSize="11.5" fill="#cbd5e1">{tr("All CVs & MVs + pairing & coupling bias", "全体变量交互 + 配对与耦合偏置，协调让步")}</text>

        <rect x="308" y="255" width="294" height="39" rx="5" fill="#18202c" stroke="#364152" strokeWidth="1.2" />
        <text x="320" y="272" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("D. Feed-Forward Network (FFN)", "D. 逐通道前馈网络（FFN）")}</text>
        <text x="320" y="288" fontSize="11.5" fill="#cbd5e1">{tr("Hidden width 3,072 · SiLU activation", "隐层宽度 3,072 · SiLU 激活")}</text>

        {/* Backbone output arrow */}
        <line x1="618" y1="155" x2="656" y2="155" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#arr-ink)" />

        {/* Column 3: Direct Action Head & Two Recurrent Memory Boxes */}
        <rect x="660" y="64" width="308" height="106" rx="8" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="2" />
        <text x="814" y="88" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="var(--fx-black)">
          {tr("Direct Valve Output Head", "阀门动作输出头（每阀独立输出）")}
        </text>
        <text x="814" y="109" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("MV token + long memory + coupling message", "阀门特征 + 长时记忆 + 耦合协调信息")}
        </text>
        <text x="814" y="128" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Learned step-size scale → tanh rate limit", "自适应步幅缩放 → tanh 单步速率限幅")}
        </text>
        <rect x="678" y="139" width="272" height="22" rx="4" fill="var(--fx-black)" />
        <text x="814" y="154" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-lime)">
          {tr("Output: Direct Valve Move Δu_t", "输出：直接阀门控制增量 Δu_t")}
        </text>

        <rect x="660" y="190" width="308" height="66" rx="7" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.5" />
        <text x="814" y="212" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--ok)">
          {tr("Long-Term Channel Memory (EMA)", "通道长时记忆（多尺度指数移动平均）")}
        </text>
        <text x="814" y="231" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("4–2,048 steps · captures slow drift & levels", "4–2,048 步周期 · 捕捉慢漂移与液位趋势")}
        </text>
        <text x="814" y="247" textAnchor="middle" fontSize="12" fill="var(--ok)">
          {tr("Feeds back into Layer 0 on next step", "下一步经右侧回路直接送回第 0 层")}
        </text>

        <rect x="660" y="272" width="308" height="66" rx="7" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.5" />
        <text x="814" y="294" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--ok)">
          {tr("Online Coupling & Delay Memory (DeltaNet)", "在线耦合与在途延迟记忆（DeltaNet）")}
        </text>
        <text x="814" y="313" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Live MV→CV gain & in-flight moves · outlier filter", "实时跟踪阀-量因果与在途动作 · 抗扰动滤波")}
        </text>
        <text x="814" y="329" textAnchor="middle" fontSize="12" fill="var(--ok)">
          {tr("Sign guardrail → Layer 0, 12 layers & Head", "已知方向护栏 → 注入第 0 层、12 层与输出头")}
        </text>

        {/* Split down from backbone output to memory boxes */}
        <path d="M638 155 V223 H656" fill="none" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
        <path d="M638 223 V305 H656" fill="none" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
        {/* Memory adds back to readout */}
        <line x1="814" y1="190" x2="814" y2="174" stroke="var(--chart-3)" strokeWidth="1.6" markerEnd="url(#arr-green)" />

        {/* Feedback loop 1: right corridor -> bottom -> Layer 0 (+) */}
        <path
          d="M968 223 H992 V408 H246 V174"
          fill="none"
          stroke="var(--chart-3)"
          strokeWidth="1.8"
          strokeDasharray="6 4"
          markerEnd="url(#arr-green)"
        />
        <rect x="318" y="395" width="344" height="24" rx="5" fill="#ffffff" stroke="var(--chart-3)" strokeWidth="1.1" />
        <text x="490" y="411" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ok)">
          {tr("Feedback ①: Long memory & delay summary → Layer 0", "跨步反馈 ①：长时记忆与在途延迟汇总 → 送入第 0 层")}
        </text>

        {/* Feedback loop 2: Coupling box -> Backbone B/C */}
        <path
          d="M814 338 V368 H455 V312"
          fill="none"
          stroke="var(--chart-3)"
          strokeWidth="1.8"
          strokeDasharray="6 4"
          markerEnd="url(#arr-green)"
        />
        <rect x="480" y="355" width="360" height="24" rx="5" fill="#ffffff" stroke="var(--chart-3)" strokeWidth="1.1" />
        <text x="660" y="371" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ok)">
          {tr("Feedback ②: Online coupling memory → 12 layers + Head", "跨步反馈 ②：在线耦合记忆 → 引导 12 层注意力与输出头")}
        </text>
      </svg>
    </div>
  )
}

function TrainingSvg() {
  const { tr } = useLang()
  return (
    <div className="overflow-x-auto rounded-[8px] border bg-[var(--surface)] p-2 sm:p-3">
      <svg
        viewBox="0 0 1060 486"
        className="mx-auto block h-auto min-w-[780px] w-full"
        role="img"
        aria-label={tr("Black-box Hflash two-stage training architecture diagram", "基于 Hflash 黑盒仿真的两阶段训练架构示意图")}
      >
        <defs>
          <marker id="t-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--fx-black)" />
          </marker>
          <marker id="t-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--chart-1)" />
          </marker>
          <marker id="t-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--chart-2)" />
          </marker>
          <marker id="t-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M1 1.5 L8.5 5 L1 8.5 Z" fill="var(--chart-3)" />
          </marker>
        </defs>

        {/* Left: Deployed Policy Network */}
        <rect x="12" y="18" width="228" height="236" rx="10" fill="var(--fx-black)" />
        <rect x="26" y="32" width="174" height="22" rx="11" fill="var(--fx-lime)" />
        <text x="113" y="47" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--fx-black)">
          {tr("Deployed Model", "上线唯一部署 · 模型")}
        </text>
        <text x="126" y="80" textAnchor="middle" fontSize="14" fontWeight="600" fill="#ffffff">
          {tr("Control Policy (SeqAIO)", "端到端控制网络")}
        </text>
        <text x="126" y="100" textAnchor="middle" fontSize="12" fill="var(--fx-lime)">
          {tr("~131M parameters", "约 1.31 亿参数")}
        </text>
        <text x="126" y="128" textAnchor="middle" fontSize="12" fill="#e2e8f0">
          {tr("Sees ONLY public noisy", "只看公开无量纲含噪仪表")}
        </text>
        <text x="126" y="146" textAnchor="middle" fontSize="12" fill="#e2e8f0">
          {tr("instrument observations", "不接触方程与隐藏负荷")}
        </text>
        <rect x="24" y="170" width="204" height="68" rx="6" fill="#18202c" stroke="#364152" />
        <text x="126" y="191" textAnchor="middle" fontSize="12" fontWeight="600" fill="#ffffff">
          {tr("Decoupled Rollout & Learn", "采样与训练彻底解耦")}
        </text>
        <text x="126" y="210" textAnchor="middle" fontSize="11.5" fill="#cbd5e1">
          {tr("Rollout: forward-only (no_grad)", "采样：纯前向黑盒（不建求导图）")}
        </text>
        <text x="126" y="227" textAnchor="middle" fontSize="11.5" fill="#cbd5e1">
          {tr("Update: parallel Transformer", "更新：整段并行 Transformer 反向")}
        </text>

        {/* Right big dashed box: Training & Evaluation Infrastructure (removed at deployment) */}
        <rect x="306" y="10" width="740" height="332" rx="10" fill="#ffffff" stroke="var(--chart-1)" strokeWidth="1.8" strokeDasharray="7 5" />
        <rect x="322" y="20" width="460" height="24" rx="12" fill="var(--surface)" stroke="var(--chart-1)" strokeWidth="1.2" />
        <text x="552" y="36" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--chart-1)">
          {tr("Training & Exam Infrastructure (completely removed at deployment)", "训练与考场基础设施（模型部署上线时全部移除）")}
        </text>

        {/* Closed-loop arrows between Policy & Hflash */}
        <line x1="240" y1="88" x2="320" y2="88" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#t-ink)" />
        <text x="280" y="80" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-black)">{tr("u_t", "阀门 u_t")}</text>
        <line x1="324" y1="128" x2="244" y2="128" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#t-ink)" />
        <text x="280" y="146" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-black)">{tr("o_t", "读数 o_t")}</text>
        <rect x="247" y="160" width="52" height="34" rx="5" fill="var(--ok-bg)" stroke="var(--chart-3)" />
        <text x="273" y="175" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--ok)">{tr("no_grad", "纯黑盒")}</text>
        <text x="273" y="189" textAnchor="middle" fontSize="10.5" fill="var(--ok)">{tr("black-box", "无反传")}</text>

        {/* CENTER STAR BOX: Hflash Open-Source Black-Box Simulator & Benchmark */}
        <rect x="324" y="56" width="346" height="272" rx="9" fill="#f0f7ff" stroke="var(--chart-1)" strokeWidth="2" />
        <rect x="336" y="68" width="322" height="24" rx="5" fill="var(--chart-1)" />
        <text x="497" y="84" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#ffffff">
          {tr("Hflash · Open-Source Simulator & Benchmark", "Hflash · 开源黑盒过程仿真与评测引擎")}
        </text>

        {/* Training Scenes inside Hflash */}
        <rect x="336" y="102" width="322" height="96" rx="6" fill="#ffffff" stroke="var(--chart-3)" strokeWidth="1.4" />
        <text x="348" y="121" fontSize="12" fontWeight="700" fill="var(--ok)">
          {tr("Training (forward-only, zero grads)", "训练（纯前向运行，不求仿真梯度）")}
        </text>
        <text x="348" y="140" fontSize="11.5" fill="var(--fx-black)">
          {tr("• Generated scenes (9, 75%): 12×5 / 24×10 / 48×20", "• 生成场景（9 类，75%）：12×5 / 24×10 / 48×20")}
        </text>
        <text x="348" y="158" fontSize="11.5" fill="var(--fx-black-4)">
          {tr("  load shocks, long dead time, nonlinearity, faults", "  含突发负荷冲击、长纯滞后、强非线性与故障")}
        </text>
        <text x="348" y="176" fontSize="11.5" fill="var(--fx-black)">
          {tr("• Mechanistic scenes (18, 25%): ODE physics", "• 机理场景（18 族，25%）：微分方程物理模型")}
        </text>
        <text x="348" y="191" fontSize="11" fill="var(--fx-black-4)">
          {tr("  75% published pairing · 25% hidden (blind)", "  75% 告知配对 · 25% 隐藏配对（盲控摸底）")}
        </text>

        {/* Evaluation Scenes inside & outside Hflash */}
        <rect x="336" y="208" width="322" height="108" rx="6" fill="#ffffff" stroke="var(--fx-black-4)" strokeWidth="1.3" strokeDasharray="4 3" />
        <text x="348" y="227" fontSize="12" fontWeight="700" fill="var(--fx-black)">
          {tr("Evaluation (strictly never in training)", "评测（硬隔离，永不进训练）")}
        </text>
        <text x="348" y="246" fontSize="11.5" fill="var(--fx-black-4)">
          {tr("1. 20 unseen mechanistic scenes (FCCU, TEP, VAM…)", "1. 20 族未见机理场景（FCCU、TEP、VAM 等）")}
        </text>
        <text x="348" y="264" fontSize="11.5" fill="var(--fx-black-4)">
          {tr("2. Frozen MIMO, drift, fault & blind tracks", "2. 冻结多规模、漂移、故障与盲控赛道")}
        </text>
        <text x="348" y="282" fontSize="11.5" fill="var(--chart-1)" fontWeight="600">
          {tr("3. External commercial simulators:", "3. 外部商业级动态仿真（独立于 Hflash）：")}
        </text>
        <text x="348" y="299" fontSize="11.5" fill="var(--fx-black-4)">
          {tr("   NeqSim (5×5 oil-gas) · DWSIM (5×3 CSTR)", "   NeqSim（5×5 分离）· DWSIM（5×3 反应釜）")}
        </text>

        {/* Right Top: Stage A Online DAgger */}
        <rect x="702" y="56" width="328" height="122" rx="8" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="1.5" />
        <text x="866" y="78" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--fx-black)">
          {tr("Stage A · Online DAgger (Warm-Up)", "阶段 A · 在线纠偏模仿（DAgger 打底）")}
        </text>
        <text x="866" y="99" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("85% student rollout + 15% teacher rollout", "85% 模型自己闭环跑 + 15% 老师带跑纠偏")}
        </text>
        <text x="866" y="118" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Teacher: public-instrument MPC (no hidden load)", "老师：只看公开仪表的 MPC（绝不偷看隐含负荷）")}
        </text>
        <text x="866" y="137" textAnchor="middle" fontSize="12" fill="var(--ok)">
          {tr("Supervises told episodes only (Huber + smooth)", "仅监督告知配对回合（Huber 损失 + 防抖平滑）")}
        </text>
        <text x="866" y="156" textAnchor="middle" fontSize="11.5" fill="var(--fx-black-4)">
          {tr("Blind episodes never copy teacher (probe only)", "盲控回合绝不抄老师，仅用小探针校准耦合记忆")}
        </text>

        {/* Arrow Hflash -> Stage A */}
        <line x1="670" y1="118" x2="698" y2="118" stroke="var(--fx-black)" strokeWidth="1.7" markerEnd="url(#t-ink)" />

        {/* Arrow Stage A -> Stage B (warm-start progression) */}
        <line x1="866" y1="178" x2="866" y2="196" stroke="var(--chart-3)" strokeWidth="2" markerEnd="url(#t-green)" />
        <rect x="876" y="180" width="144" height="16" rx="3" fill="#ffffff" />
        <text x="879" y="191" fontSize="11" fontWeight="600" fill="var(--ok)">{tr("100%-safe warm start", "100% 零跳停权重热启动")}</text>

        {/* Right Bottom: Stage B Counterfactual GRPO */}
        <rect x="702" y="200" width="328" height="128" rx="8" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.7" />
        <text x="866" y="222" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--ok)">
          {tr("Stage B · Counterfactual GRPO (384-Step RL)", "阶段 B · 同批多试强化学习（GRPO，384 步）")}
        </text>
        <text x="866" y="242" textAnchor="middle" fontSize="12" fill="var(--fx-black)">
          {tr("4 parallel trials per identical plant & noise seed", "同一装置、事件与噪声并行试跑 4 次组内对比")}
        </text>
        <text x="866" y="261" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Zero teacher · zero Critic · real cost + trip cliff", "零老师模仿 · 零价值网络 · 直接优化真实代价与跳停")}
        </text>
        <text x="866" y="278" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("1/4/8-step block exploration penetrates dead time", "1/4/8 步多尺度分块探索穿透长纯滞后")}
        </text>
        <text x="866" y="298" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ok)">
          {tr("Moving EMA KL trust region · KL-free blind probing", "滑动参考策略 KL 信任域 · 盲控免 KL 自由试阀")}
        </text>
        <text x="866" y="316" textAnchor="middle" fontSize="11.5" fill="var(--fx-black-4)">
          {tr("Breaks past static-model MPC directly on 48×20", "脱离老师限制，48×20 已直接反超静态模型MPC")}
        </text>

        {/* Arrow Hflash -> Stage B */}
        <line x1="670" y1="256" x2="698" y2="256" stroke="var(--chart-1)" strokeWidth="1.7" markerEnd="url(#t-blue)" />

        {/* Gradient update path: right corridor -> bottom horizontal -> Optimizer box */}
        <path
          d="M1030 118 H1044 V422 H534"
          fill="none"
          stroke="var(--chart-2)"
          strokeWidth="2.1"
          strokeDasharray="6 4"
          markerEnd="url(#t-orange)"
        />
        <line x1="1030" y1="264" x2="1044" y2="264" stroke="var(--chart-2)" strokeWidth="2.1" strokeDasharray="6 4" />

        {/* Label pill seated above bottom horizontal arrow */}
        <rect x="560" y="370" width="464" height="32" rx="6" fill="#ffffff" stroke="var(--chart-2)" strokeWidth="1.3" />
        <text x="792" y="390" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--warn)">
          {tr("Parallel Sequence Gradient (model only — zero simulator backprop)", "整段并行序列反向传播（只穿模型网络，完全不穿仿真器）")}
        </text>

        {/* Bottom Left: Parallel Sequence Trainer & Multi-GPU Sync */}
        <rect x="12" y="366" width="518" height="104" rx="8" fill="var(--warn-bg)" stroke="var(--chart-2)" strokeWidth="1.6" />
        <text x="271" y="390" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="var(--warn)">
          {tr("Parallel Sequence Update + Multi-GPU Sync (DiLoCo)", "整段并行更新 + 多卡分布式协同（DiLoCo）")}
        </text>
        <text x="271" y="412" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Full (B × T) Transformer pass via FlashAttention / SDPA", "录下采样记忆后整段 B×T 并行前反向（FlashAttention / SDPA）")}
        </text>
        <text x="271" y="432" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Muon (2D matrices) + AdamW (biases/norms) · periodic weight merge", "Muon（矩阵）+ AdamW（偏置/归一化）· 云端与本地显卡周期合并权重")}
        </text>
        <text x="271" y="452" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
          {tr("Separate GPU runs zero-leakage milestone exams automatically", "独立显卡异步验收每轮里程碑，不挤占训练与本机算力")}
        </text>

        {/* Arrow up into Deployed Policy Network */}
        <line x1="126" y1="366" x2="126" y2="258" stroke="var(--chart-2)" strokeWidth="2.1" strokeDasharray="6 4" markerEnd="url(#t-orange)" />
        <rect x="17" y="294" width="218" height="32" rx="5" fill="#ffffff" stroke="var(--chart-2)" strokeWidth="1.1" />
        <text x="126" y="314" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--warn)">
          {tr("Weight update → Control Model", "参数更新 → 控制模型权重")}
        </text>
      </svg>
    </div>
  )
}

const NET_NOTES: { h: Item; t: Item }[] = [
  {
    h: ["One set of weights for any plant size", "为什么一套权重能控任意规模装置"],
    t: [
      "Every controlled variable, disturbance, and valve passes through the same shared encoder and Transformer layers; nothing in the weights is tied to a fixed loop count. One model trained on 12×5, 24×10, and 48×20 controls unseen plant sizes directly.",
      "每个被控量、可测扰动和阀门都经过同一套共享编码器与注意力层，网络参数不绑定固定变量数，因此同一套权重可直接控制不同规模的未知装置。",
    ],
  },
  {
    h: ["Handling long dead times directly", "如何应对几十步的长纯滞后"],
    t: [
      "In chemical and thermal plants, a valve move may take 20–60 steps to show up on a sensor. Direct cross-channel attention at 8 fixed lags (1 to 64 steps) plus an online summary of recent moves still in transit lets the model anticipate delayed responses instead of over-correcting during silence.",
      "化工与热工过程常存在几十步纯滞后（死时间）。网络一方面在 1 至 64 步的 8 个固定延迟档位直接跨通道回看历史，另一方面在线汇总已发出但尚未到传感器的阀门动作，避免在滞后静默期反复过调。",
    ],
  },
  {
    h: ["Shock-resistant online coupling memory", "能抗突发扰动的在线耦合记忆"],
    t: [
      "Real plants contain strong unannounced cross-couplings and sudden load disturbances. A recurrent linear-attention memory (DeltaNet) updates live valve-to-sensor gain estimates every step, using Cauchy outlier filtering so sudden load shocks do not corrupt it, plus a steady-state sign guardrail when loop direction is known.",
      "真实装置存在大量未告知的跨回路耦合与突发负荷冲击。模型内置递推线性注意力记忆（DeltaNet），每一步从公开仪表在线更新“哪个阀影响哪个读数、方向和强弱”，并用抗离群滤波防止大扰动把增益估计带偏；在已知正反作用时保护稳态方向不反转。",
    ],
  },
]

const TRAIN_NOTES: { h: Item; t: Item }[] = [
  {
    h: ["Where Hflash sits — and why simulation is strictly black-box", "Hflash 的位置：为什么改为纯黑盒仿真"],
    t: [
      "Hflash is our open-source high-throughput process simulator and benchmark suite, split cleanly into Training (18 mechanistic + 9 generated scenes) and Evaluation (20 unseen mechanistic scenes + frozen tracks). Calling Hflash strictly forward-only (torch.no_grad) unlocks all 18 mechanistic training scenes while keeping all 20 evaluation mechanistic scenes and external NeqSim/DWSIM strictly isolated.",
      "Hflash 是我们开源的高吞吐过程仿真与基准平台，全部场景统一只分为「训练（18 机理场景 / 9 生成场景）」与「评测（20 未见机理场景 + 冻结赛道）」。改为纯前向黑盒调用 Hflash（完全不穿仿真求导）后，18 族训练机理场景得以直接参与训练，同时 20 族评测机理场景及外部 NeqSim / DWSIM 严格隔离。",
    ],
  },
  {
    h: ["Why Online DAgger first, then Counterfactual GRPO", "为什么先 DAgger 打底，再用同批多试 GRPO 破上限"],
    t: [
      "Stage A (Online DAgger) rapidly builds strong, steady-state-accurate closed-loop habits using a realizable public-instrument MPC teacher. Because pure imitation cannot surpass its teacher — and noisy Critic value estimates struggle across vastly different plant scales — Stage B switches to Counterfactual GRPO: running 4 parallel rollouts on the exact same plant, event, and noise seed cancels difficulty variance exactly and optimizes true 384-step control cost directly.",
      "阶段 A（在线 DAgger）对照只看公开仪表的 MPC 老师快速立住零静差、零跳停底子。但纯模仿最高只能逼近老师，且跨规模装置的价值网络很难估准，因此阶段 B 切换为同批多试 GRPO：在完全相同的装置、事件与噪声下并行试跑 4 次直接对比高低，精确抵消难易度方差，直接优化 384 步真实控制代价。",
    ],
  },
  {
    h: ["Multi-scale block exploration & anti-drift training", "多尺度分块探索与长跑防漂移"],
    t: [
      "Single-step random noise gets low-pass filtered out by 10–90 step industrial time constants. Holding exploration perturbations constant for 1, 4, or 8 steps excites real physical responses with 0% trips and 3–7× stronger learning signal on 48×20 plants. Pairing a slow-moving EMA KL trust region with matched 1D/2D Muon + AdamW step scales keeps bias drift under control across dozens of rounds.",
      "单步白噪声会被 10–90 步惯性的工业装置直接滤掉。把探索扰动按 1、4、8 步持续分块后，在零跳停前提下能把 48×20 的有效学习信号放大 3–7 倍；再配合慢速滑动 KL 信任域与 Muon/AdamW 1D/2D 步幅对齐，保证几十轮长跑零漂移。",
    ],
  },
]

export function NetworkDiagram() {
  const { tr } = useLang()
  const L = (t: Item) => tr(t[0], t[1])

  return (
    <figure className="rounded-[10px] border bg-card p-4 sm:p-5">
      <figcaption className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-base font-semibold">{tr("Network architecture: one standalone control model", "网络结构图：单一独立控制模型")}</h4>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {tr(
              "A ~131M-parameter Transformer sequence network with 8-lag cross-channel attention and two recurrent feedback memories. No PID, identifier, or optimizer exists inside.",
              "约 1.31 亿参数的时空 Transformer 网络，带 8 档延迟跨通道注意力与两条递推反馈记忆；内部没有任何 PID、辨识算法或优化求解器。",
            )}
          </p>
        </div>
        <Pill tone="deploy">{tr("Deployed standalone", "上线部署唯一模块")}</Pill>
      </figcaption>
      <NetworkSvg />
      <div className="mt-3 grid gap-2.5 md:grid-cols-3">
        {NET_NOTES.map((n, i) => (
          <div key={i} className="rounded-[8px] border bg-surface p-3">
            <p className="text-sm font-semibold">{L(n.h)}</p>
            <p className="mt-1 text-[13px] leading-relaxed text-foreground/80">{L(n.t)}</p>
          </div>
        ))}
      </div>
    </figure>
  )
}

export function TrainingDiagram() {
  const { tr } = useLang()
  const L = (t: Item) => tr(t[0], t[1])

  return (
    <figure className="rounded-[10px] border bg-card p-4 sm:p-5">
      <figcaption className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-base font-semibold">{tr("Training architecture: Hflash black-box simulation + DAgger → GRPO", "训练结构图：Hflash 黑盒仿真 + 在线 DAgger → 同批多试 GRPO")}</h4>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {tr(
              "Hflash provides both Training (18 mechanistic + 9 generated scenes) and isolated Evaluation (20 unseen mechanistic scenes + frozen tracks). Stage A warms up via Online DAgger; Stage B optimizes true control cost directly via Counterfactual GRPO with multi-scale block exploration and parallel Transformer updates.",
              "Hflash 统一承担训练（18 族机理场景 + 9 类生成场景）与隔离评测（20 族未见机理场景 + 冻结赛道）。训练先用在线 DAgger 打底，再用同批多试 GRPO（配多尺度分块探索）直接优化真实控制代价，全程整段并行更新模型。",
            )}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <Pill tone="train">{tr("Dashed box: training & exams only", "虚线框：仅训练与评测使用")}</Pill>
          <Pill tone="grad">{tr("Orange: model-only gradient", "橙色：只穿模型网络反传")}</Pill>
        </div>
      </figcaption>
      <TrainingSvg />
      <div className="mt-3 grid gap-2.5 md:grid-cols-3">
        {TRAIN_NOTES.map((n, i) => (
          <div key={i} className="rounded-[8px] border bg-surface p-3">
            <p className="text-sm font-semibold">{L(n.h)}</p>
            <p className="mt-1 text-[13px] leading-relaxed text-foreground/80">{L(n.t)}</p>
          </div>
        ))}
      </div>
    </figure>
  )
}

export function SeqDiagram() {
  return (
    <div className="flex flex-col gap-4">
      <NetworkDiagram />
      <TrainingDiagram />
    </div>
  )
}
