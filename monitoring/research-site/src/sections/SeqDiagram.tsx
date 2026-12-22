import { useLang } from "@/lib/i18n"

/* Architecture and training diagrams:
   - NetworkDiagram: single pure-neural control network deployed standalone (no PID, Smith predictor, QP/MPC, critic, or search).
   - TrainingDiagram: fast vectorized Hflash plant simulation, multi-branch candidate action forking, evaluation under uncertainty, and self-distillation back into the single pure-neural policy. */

type Item = [string, string]

function Pill({ tone, children }: { tone: "deploy" | "train" | "grad"; children: React.ReactNode }) {
  const cls =
    tone === "deploy"
      ? "border-[var(--fx-black)] bg-[var(--fx-black)] text-white"
      : tone === "grad"
        ? "border-[var(--chart-2)]/40 bg-[var(--warn-bg)] text-[var(--warn)]"
        : "border-[var(--chart-1)]/35 bg-[var(--surface)] text-[var(--chart-1)]"
  return <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[13px] font-medium ${cls}`}>{children}</span>
}

function NetworkSvg() {
  const { tr } = useLang()
  return (
    <div>
      <div className="overflow-x-auto rounded-[8px] border bg-[var(--surface)] p-2 sm:p-3">
        <svg
          viewBox="0 0 1020 442"
          className="mx-auto block h-auto min-w-[760px] w-full"
          role="img"
          aria-label={tr("Pure-neural control network architecture diagram", "纯神经控制网络架构示意图")}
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

          <rect x="8" y="8" width="1004" height="426" rx="10" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="1.5" />
          <rect x="20" y="18" width="356" height="24" rx="12" fill="var(--fx-black)" />
          <text x="198" y="34" textAnchor="middle" fontSize="12" fontWeight="600" fill="#ffffff">
            {tr("Deployed Runtime · One Pure-Neural Policy", "部署运行态 · 单一纯神经网络（无求解器与搜索）")}
          </text>
          <text x="996" y="34" textAnchor="end" fontSize="12" fill="var(--fx-black-4)">
            {tr("Shared weights · any plant size (4×2 to 48×20)", "共享权重 · 适配任意规模（4×2 至 48×20）")}
          </text>

          <rect x="22" y="64" width="186" height="84" rx="7" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
          <text x="115" y="88" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--fx-black)">
            {tr("CV & DV Readings", "被控量与扰动读数")}
          </text>
          <text x="115" y="108" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Rolling sensor history", "滚动仪表历史")}
          </text>
          <text x="115" y="128" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Shared channel encoder", "共享通道编码器")}
          </text>

          <rect x="22" y="162" width="186" height="84" rx="7" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
          <text x="115" y="186" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--fx-black)">
            {tr("MV States & Moves", "操纵量状态与历史")}
          </text>
          <text x="115" y="206" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Position + rate limits", "当前位置 + 速率限制")}
          </text>
          <text x="115" y="226" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Shared channel encoder", "共享通道编码器")}
          </text>

          <rect x="22" y="262" width="186" height="50" rx="7" fill="#ffffff" stroke="var(--chart-1)" strokeWidth="1.3" strokeDasharray="4 3" />
          <text x="115" y="283" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--chart-1)">
            {tr("Loop Pairing (optional)", "回路配对提示（可选）")}
          </text>
          <text x="115" y="301" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Hidden in ~25% of runs", "约 25% 训练回合隐藏")}
          </text>

          <circle cx="246" cy="155" r="15" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.8" />
          <text x="246" y="160" textAnchor="middle" fontSize="16" fontWeight="700" fill="var(--ok)">+</text>
          <line x1="208" y1="106" x2="233" y2="145" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
          <line x1="208" y1="204" x2="233" y2="165" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
          <line x1="261" y1="155" x2="288" y2="155" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#arr-ink)" />
          <path d="M208 287 H268 V246 H288" fill="none" stroke="var(--chart-1)" strokeWidth="1.4" strokeDasharray="4 3" markerEnd="url(#arr-blue)" />

          <rect x="292" y="60" width="326" height="248" rx="9" fill="var(--fx-black)" />
          <text x="455" y="84" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#ffffff">
            {tr("Pure-Neural Spatio-Temporal Backbone", "纯神经时空交互主干")}
          </text>
          <text x="455" y="102" textAnchor="middle" fontSize="12" fill="var(--fx-lime)">
            {tr("M.2 (30.4M public) · M.5 (8M / 25M / 60M)", "M.2（30.4M 公开版）· M.5（8M / 25M / 60M）")}
          </text>

          <rect x="308" y="114" width="294" height="39" rx="5" fill="#18202c" stroke="#364152" strokeWidth="1.2" />
          <text x="320" y="131" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("1. Per-Channel Temporal Memory", "1. 单通道时间记忆")}</text>
          <text x="320" y="147" fontSize="12" fill="#cbd5e1">{tr("Tracks trends, oscillation, and slow drift", "捕捉趋势、振荡、积分液位与慢漂移")}</text>

          <rect x="308" y="161" width="294" height="39" rx="5" fill="#18202c" stroke="var(--chart-3)" strokeWidth="1.2" />
          <text x="320" y="178" fontSize="12.5" fontWeight="600" fill="var(--fx-lime)">{tr("2. Cross-Channel Interaction", "2. 跨通道交互")}</text>
          <text x="320" y="194" fontSize="12" fill="#cbd5e1">{tr("Coordinates all CVs, DVs, and MVs together", "同步协调全部被控量、扰动与操纵量")}</text>

          <rect x="308" y="208" width="294" height="39" rx="5" fill="#18202c" stroke="var(--chart-3)" strokeWidth="1.3" />
          <text x="320" y="225" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("3. Variable-Size CV–MV Pair Reasoning", "3. 可变规模 CV–MV 配对推理")}</text>
          <text x="320" y="241" fontSize="12" fill="#cbd5e1">{tr("Infers coupling & dead times across any size", "跨任意维度推断通道耦合与纯滞后关系")}</text>

          <rect x="308" y="255" width="294" height="39" rx="5" fill="#18202c" stroke="#364152" strokeWidth="1.2" />
          <text x="320" y="272" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("4. Direct Joint Coordination", "4. 直接多变量协同决策")}</text>
          <text x="320" y="288" fontSize="12" fill="#cbd5e1">{tr("Single forward pass · no online solver", "单次前向推理完成协同 · 无在线求解器")}</text>

          <line x1="618" y1="155" x2="656" y2="155" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#arr-ink)" />

          <rect x="660" y="64" width="308" height="106" rx="8" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="2" />
          <text x="814" y="88" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="var(--fx-black)">
            {tr("Joint Action Output Head", "联合控制输出头")}
          </text>
          <text x="814" y="109" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Reads MV state + temporal & pair memory", "融合通道状态、时间记忆与耦合信息")}
          </text>
          <text x="814" y="128" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Bounded by each MV's rate & travel limits", "严格遵守每台阀门的速率与上下限位")}
          </text>
          <rect x="678" y="139" width="272" height="22" rx="4" fill="var(--fx-black)" />
          <text x="814" y="154" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-lime)">
            {tr("Output: Bounded Joint Move ΔMV", "输出：联合限幅控制增量 ΔMV")}
          </text>

          <rect x="660" y="190" width="308" height="66" rx="7" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.5" />
          <text x="814" y="212" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--ok)">
            {tr("Long-Horizon Channel Memory", "长时程通道记忆")}
          </text>
          <text x="814" y="231" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Carries slow drift & in-transit valve moves", "记录慢漂移趋势与在途滞后动作")}
          </text>
          <text x="814" y="247" textAnchor="middle" fontSize="12" fill="var(--ok)">
            {tr("Updates incrementally at every step", "每拍增量更新并送入下一步")}
          </text>

          <rect x="660" y="272" width="308" height="66" rx="7" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.5" />
          <text x="814" y="294" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--ok)">
            {tr("Online Pair & Delay Memory", "在线配对与滞后记忆")}
          </text>
          <text x="814" y="313" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Learns CV–MV gain signs & lags from data", "从运行历史在线推断增益方向与延迟")}
          </text>
          <text x="814" y="329" textAnchor="middle" fontSize="12" fill="var(--ok)">
            {tr("Guides coordination without step tests", "免阶跃测试引导多回路协同")}
          </text>

          <path d="M638 155 V223 H656" fill="none" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
          <path d="M638 223 V305 H656" fill="none" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
          <line x1="814" y1="190" x2="814" y2="174" stroke="var(--chart-3)" strokeWidth="1.6" markerEnd="url(#arr-green)" />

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
            {tr("Step feedback ①: Channel memory → next step", "跨步反馈 ①：通道长时记忆 → 送入下一拍")}
          </text>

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
            {tr("Step feedback ②: Pair & delay memory → backbone", "跨步反馈 ②：在线耦合与滞后记忆 → 引导主干")}
          </text>
        </svg>
      </div>
      <p className="mt-1 text-right text-[13px] text-muted-foreground sm:hidden">{tr("Swipe diagram sideways →", "可左右滑动查看完整结构图 →")}</p>
    </div>
  )
}

function TrainingSvg() {
  const { tr } = useLang()
  return (
    <div>
      <div className="overflow-x-auto rounded-[8px] border bg-[var(--surface)] p-2 sm:p-3">
        <svg
          viewBox="0 0 1060 468"
          className="mx-auto block h-auto min-w-[780px] w-full"
          role="img"
          aria-label={tr("Hflash multi-branch simulation and self-distillation training diagram", "基于 Hflash 多分叉仿真与自蒸馏的训练流程示意图")}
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

          <rect x="12" y="18" width="228" height="236" rx="10" fill="var(--fx-black)" />
          <rect x="26" y="32" width="174" height="22" rx="11" fill="var(--fx-lime)" />
          <text x="113" y="47" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--fx-black)">
            {tr("Deployed Alone", "部署唯一保留模块")}
          </text>
          <text x="126" y="80" textAnchor="middle" fontSize="14" fontWeight="600" fill="#ffffff">
            {tr("Pure-Neural Policy", "纯神经控制网络")}
          </text>
          <text x="126" y="100" textAnchor="middle" fontSize="12" fill="var(--fx-lime)">
            {tr("8M / 25M / 30.4M / 60M", "8M / 25M / 30.4M / 60M")}
          </text>
          <text x="126" y="128" textAnchor="middle" fontSize="12" fill="#e2e8f0">
            {tr("Sees only public noisy", "只读取公开含噪仪表历史")}
          </text>
          <text x="126" y="146" textAnchor="middle" fontSize="12" fill="#e2e8f0">
            {tr("CV / DV / MV history", "不接触方程与隐藏负荷")}
          </text>
          <rect x="24" y="170" width="204" height="68" rx="6" fill="#18202c" stroke="#364152" />
          <text x="126" y="191" textAnchor="middle" fontSize="12" fontWeight="600" fill="#ffffff">
            {tr("Zero Search at Deploy", "部署态零搜索")}
          </text>
          <text x="126" y="210" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            {tr("No PID, MPC, or critic", "无 PID、MPC 或价值网络")}
          </text>
          <text x="126" y="227" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            {tr("Single forward pass / step", "每拍仅单次前向推理")}
          </text>

          <rect x="306" y="10" width="740" height="320" rx="10" fill="#ffffff" stroke="var(--chart-1)" strokeWidth="1.8" strokeDasharray="7 5" />
          <rect x="322" y="20" width="460" height="24" rx="12" fill="var(--surface)" stroke="var(--chart-1)" strokeWidth="1.2" />
          <text x="552" y="36" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--chart-1)">
            {tr("Training & Evaluation Only (stripped at deployment)", "仅训练与评测阶段使用（上线部署时全部移除）")}
          </text>

          <line x1="240" y1="88" x2="320" y2="88" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#t-ink)" />
          <text x="280" y="80" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-black)">{tr("ΔMV", "控制量 ΔMV")}</text>
          <line x1="324" y1="128" x2="244" y2="128" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#t-ink)" />
          <text x="280" y="146" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-black)">{tr("readings", "实时读数")}</text>
          <rect x="247" y="160" width="52" height="34" rx="5" fill="var(--ok-bg)" stroke="var(--chart-3)" />
          <text x="273" y="175" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--ok)">{tr("closed", "闭环")}</text>
          <text x="273" y="189" textAnchor="middle" fontSize="12" fill="var(--ok)">{tr("loop", "交互")}</text>

          <rect x="324" y="56" width="346" height="260" rx="9" fill="#f0f7ff" stroke="var(--chart-1)" strokeWidth="2" />
          <rect x="336" y="68" width="322" height="24" rx="5" fill="var(--chart-1)" />
          <text x="497" y="84" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#ffffff">
            {tr("Hflash · Fast Vectorized Plant Simulator", "Hflash · 高速向量化过程仿真引擎")}
          </text>

          <rect x="336" y="102" width="322" height="96" rx="6" fill="#ffffff" stroke="var(--chart-3)" strokeWidth="1.4" />
          <text x="348" y="121" fontSize="12" fontWeight="700" fill="var(--ok)">
            {tr("Training plant pool", "训练装置池")}
          </text>
          <text x="348" y="140" fontSize="12" fill="var(--fx-black)">
            {tr("• 14 generated families + 60 regimes (4×2–48×20)", "• 14 类生成装置 + 60 组合工况（4×2 至 48×20）")}
          </text>
          <text x="348" y="158" fontSize="12" fill="var(--fx-black-4)">
            {tr("  load shocks, 128-step dead time, faults", "  突发负荷冲击、128 步纯滞后与设备故障")}
          </text>
          <text x="348" y="176" fontSize="12" fill="var(--fx-black)">
            {tr("• 34 mechanistic ODE/DAE physics plants", "• 34 套一阶原理微分方程物理装置")}
          </text>
          <text x="348" y="191" fontSize="12" fill="var(--fx-black-4)">
            {tr("  ~75% paired · ~25% blind (no pairing hints)", "  约 75% 告知配对 · 约 25% 无提示盲控")}
          </text>

          <rect x="336" y="208" width="322" height="96" rx="6" fill="#ffffff" stroke="var(--fx-black-4)" strokeWidth="1.3" strokeDasharray="4 3" />
          <text x="348" y="227" fontSize="12" fontWeight="700" fill="var(--fx-black)">
            {tr("Strictly separated evaluation", "严格隔离的验证与正式跑分")}
          </text>
          <text x="348" y="246" fontSize="12" fill="var(--fx-black-4)">
            {tr("1. Internal dev suites (loss, in-band %, safe %)", "1. 内部开发验证集（平均损失、带内率、安全率）")}
          </text>
          <text x="348" y="264" fontSize="12" fill="var(--fx-black-4)">
            {tr("2. Frozen 8-track AIOGym Bench (20 mech plants)", "2. 冻结 8 赛道 AIOGym Bench（含 20 套机理）")}
          </text>
          <text x="348" y="282" fontSize="12" fill="var(--chart-1)" fontWeight="600">
            {tr("3. Independent 900-step blind test (SciPy ODE)", "3. 独立 900 步盲测（外部 SciPy ODE 与大拓扑）")}
          </text>

          <rect x="702" y="56" width="328" height="118" rx="8" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="1.5" />
          <text x="866" y="78" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--fx-black)">
            {tr("1 · Multi-Branch Candidate Forking", "1 · 同状态多分叉候选动作模拟")}
          </text>
          <text x="866" y="99" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Fork multiple joint action candidates from the", "在决策点从同一装置状态分叉多组联合候选动作")}
          </text>
          <text x="866" y="117" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("exact same simulated plant state", "在向量化仿真中并行展开真实闭环轨迹")}
          </text>
          <text x="866" y="137" textAnchor="middle" fontSize="12" fill="var(--ok)">
            {tr("Includes short-horizon rollouts under", "增益方向未知时，结合不确定条件下的")}
          </text>
          <text x="866" y="154" textAnchor="middle" fontSize="12" fill="var(--ok)">
            {tr("uncertainty when gain signs are unknown", "短视距局部推演生成候选控制动作")}
          </text>

          <line x1="670" y1="115" x2="698" y2="115" stroke="var(--fx-black)" strokeWidth="1.7" markerEnd="url(#t-ink)" />
          <line x1="866" y1="174" x2="866" y2="194" stroke="var(--chart-3)" strokeWidth="2" markerEnd="url(#t-green)" />

          <rect x="702" y="198" width="328" height="118" rx="8" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.7" />
          <text x="866" y="220" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--ok)">
            {tr("2 · Closed-Loop Trajectory Scoring", "2 · 闭环轨迹评估与优选")}
          </text>
          <text x="866" y="241" textAnchor="middle" fontSize="12" fill="var(--fx-black)">
            {tr("Compare real multi-step control loss & safety", "直接比较各分支的真实多步控制损失与安全率")}
          </text>
          <text x="866" y="260" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Training-only value head estimates tail cost", "辅助价值模块估计长程余留控制代价")}
          </text>
          <text x="866" y="279" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Selects strictly better, trip-free control moves", "筛选出更稳、更低损失且零跳停的控制动作")}
          </text>
          <text x="866" y="299" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ok)">
            {tr("All search & critic modules removed at deploy", "搜索与价值模块仅用于训练，部署时全部剥离")}
          </text>

          <line x1="670" y1="254" x2="698" y2="254" stroke="var(--chart-1)" strokeWidth="1.7" markerEnd="url(#t-blue)" />

          <path
            d="M1030 256 H1044 V408 H534"
            fill="none"
            stroke="var(--chart-2)"
            strokeWidth="2.1"
            strokeDasharray="6 4"
            markerEnd="url(#t-orange)"
          />

          <rect x="570" y="362" width="454" height="30" rx="6" fill="#ffffff" stroke="var(--chart-2)" strokeWidth="1.3" />
          <text x="797" y="381" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--warn)">
            {tr("Better simulated moves → supervised distillation targets", "仿真优选出的控制动作 → 作为神经网络自蒸馏目标")}
          </text>

          <rect x="12" y="356" width="518" height="96" rx="8" fill="var(--warn-bg)" stroke="var(--chart-2)" strokeWidth="1.6" />
          <text x="271" y="380" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="var(--warn)">
            {tr("3 · Self-Distillation into the Single Policy Network", "3 · 自蒸馏更新单一纯神经控制网络")}
          </text>
          <text x="271" y="402" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Distills improved joint actions into the pure-neural policy", "将多分叉仿真找到的更优联合动作蒸馏回纯神经策略")}
          </text>
          <text x="271" y="422" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Evaluated periodically on separate dev suites (loss, in-band %, safe %)", "定期在独立开发集核验平均控制损失、带内率与安全率")}
          </text>
          <text x="271" y="440" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Frozen 8-track AIOGym Bench is run only after training completes", "仅在训练达标后才执行冻结 8 赛道 AIOGym Bench 正式跑分")}
          </text>

          <line x1="126" y1="356" x2="126" y2="258" stroke="var(--chart-2)" strokeWidth="2.1" strokeDasharray="6 4" markerEnd="url(#t-orange)" />
          <rect x="17" y="292" width="218" height="32" rx="5" fill="#ffffff" stroke="var(--chart-2)" strokeWidth="1.1" />
          <text x="126" y="312" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--warn)">
            {tr("Updated weights → Policy", "权重更新 → 纯神经策略")}
          </text>
        </svg>
      </div>
      <p className="mt-1 text-right text-[13px] text-muted-foreground sm:hidden">{tr("Swipe diagram sideways →", "可左右滑动查看完整流程图 →")}</p>
    </div>
  )
}

const NET_NOTES: { h: Item; t: Item }[] = [
  {
    h: ["One weight set across plant sizes", "一套权重适配任意规模"],
    t: [
      "Shared per-channel encoders and variable-size pair reasoning let one network control 4×2, 12×5, 24×10, and 48×20 plants without retraining.",
      "共享通道编码器与可变规模配对推理使同一套权重无需重训即可直接控制 4×2、12×5、24×10 与 48×20 装置。",
    ],
  },
  {
    h: ["Built for long dead times", "应对长纯滞后与大惯性"],
    t: [
      "Temporal memory and in-transit move tracking help the policy account for delayed sensor responses instead of over-correcting.",
      "时间记忆与在途动作追踪让模型提前消化尚未显现的滞后响应，避免静默期内反复过调。",
    ],
  },
  {
    h: ["Pure-neural deployment", "部署态纯神经网络"],
    t: [
      "At deployment, only a single neural forward pass runs per control step—no PID, Smith predictor, QP/MPC solver, critic, or tree search.",
      "部署时每拍只运行一次神经网络前向推理，不含 PID、史密斯预估器、QP/MPC 求解器、价值网络或在线搜索。",
    ],
  },
]

const TRAIN_NOTES: { h: Item; t: Item }[] = [
  {
    h: ["Forking real closed-loop rollouts", "真实闭环多分叉模拟"],
    t: [
      "At decision points in Hflash, the trainer forks multiple candidate joint actions from the exact same plant state and measures their actual closed-loop cost and safety.",
      "在 Hflash 仿真决策点，训练器从同一状态分叉测试多组候选联合动作，直接测量各自的真实闭环控制损失与安全性。",
    ],
  },
  {
    h: ["Local rollouts under uncertainty", "未知增益下的局部推演"],
    t: [
      "When loop pairing or valve gain signs are unknown, training also uses short-horizon local rollouts under uncertainty to propose safe, informative candidate moves.",
      "当回路配对或阀门作用方向未知时，训练阶段还结合不确定条件下的短视距局部推演生成更稳健的候选动作。",
    ],
  },
  {
    h: ["Distill and strip search", "自蒸馏后彻底移除搜索"],
    t: [
      "The better moves are distilled back into the single policy network. All simulation lookahead and auxiliary value modules exist only during training.",
      "更优的控制动作被蒸馏回单一策略网络；所有模拟前瞻搜索与辅助价值模块仅存在于训练期，部署时全部移除。",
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
          <h4 className="text-base font-semibold">{tr("Network architecture: one standalone pure-neural policy", "网络架构：单一独立纯神经策略")}</h4>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {tr(
              "Reads rolling CV/DV/MV history through temporal memory, cross-channel interaction, and pair reasoning, outputting bounded ΔMV directly.",
              "通过时间记忆、跨通道交互与配对推理读取滚动 CV/DV/MV 历史，直接输出限幅联合控制增量 ΔMV。",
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
          <h4 className="text-base font-semibold">{tr("Training method: Hflash multi-branch simulation & self-distillation", "训练方法：Hflash 多分叉闭环模拟与自蒸馏")}</h4>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {tr(
              "Forks candidate joint actions from the same plant state inside fast Hflash simulations, scores real trajectories, and distills the better moves into the pure-neural policy.",
              "在高速 Hflash 仿真中从同一状态分叉测试多组候选联合动作，比较真实闭环表现，并将更优动作蒸馏回纯神经策略网络。",
            )}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <Pill tone="train">{tr("Dashed box: training & eval only", "虚线框：仅训练与评测使用")}</Pill>
          <Pill tone="grad">{tr("Orange: policy distillation", "橙色：策略自蒸馏更新")}</Pill>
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
