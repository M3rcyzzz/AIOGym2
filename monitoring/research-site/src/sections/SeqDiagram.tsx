import { useLang } from "@/lib/i18n"

/* Architecture diagrams matching live code on main:
   - Current public checkpoint: AIO M.2.30M.OmniPlan (aio/m2_net.py, ~30.4M, 8-layer d=384, NeuralPairMemory 1..128, 3-iter LatentMPCPlanner).
   - Active next-gen scaling: AIO M.3.{31M,76M,118M}.OmniFound (aio/m3_net.py, causal predictive surprise + online belief state). */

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

          <rect x="8" y="8" width="1004" height="426" rx="10" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="1.5" />
          <rect x="20" y="18" width="328" height="24" rx="12" fill="var(--fx-black)" />
          <text x="184" y="34" textAnchor="middle" fontSize="12" fontWeight="600" fill="#ffffff">
            {tr("Deployed Runtime · One Standalone Neural Network", "上线部署态 · 单一独立神经网络（无公式与求解器）")}
          </text>
          <text x="996" y="34" textAnchor="end" fontSize="12" fill="var(--fx-black-4)">
            {tr("M.2 public 30.4M · M.3 scaling 31M–118M · any plant size", "M.2 公开版 3040 万 · M.3 扩展 31M–118M · 适配任意规模")}
          </text>

          <rect x="22" y="64" width="186" height="84" rx="7" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
          <text x="115" y="88" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--fx-black)">
            {tr("CV & DV Readings", "被控量与可测扰动")}
          </text>
          <text x="115" y="108" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Normalized history", "无量纲历史读数")}
          </text>
          <text x="115" y="128" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Shared encoder → 384d (M.2)", "共享编码器 → 384 维（M.2）")}
          </text>

          <rect x="22" y="162" width="186" height="84" rx="7" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
          <text x="115" y="186" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--fx-black)">
            {tr("Valve States (MV)", "阀门状态与上步动作")}
          </text>
          <text x="115" y="206" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Position + rate limit", "阀位 + 速率限制 + 增量")}
          </text>
          <text x="115" y="226" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Shared encoder → 384d (M.2)", "共享编码器 → 384 维（M.2）")}
          </text>

          <rect x="22" y="262" width="186" height="50" rx="7" fill="#ffffff" stroke="var(--chart-1)" strokeWidth="1.3" strokeDasharray="4 3" />
          <text x="115" y="283" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--chart-1)">
            {tr("Loop Pairing (optional)", "回路配对提示（可选）")}
          </text>
          <text x="115" y="301" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Attention bias (hidden in 25%)", "仅作注意力偏置（25% 隐藏）")}
          </text>

          <circle cx="246" cy="155" r="15" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.8" />
          <text x="246" y="160" textAnchor="middle" fontSize="16" fontWeight="700" fill="var(--ok)">+</text>
          <line x1="208" y1="106" x2="233" y2="145" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
          <line x1="208" y1="204" x2="233" y2="165" stroke="var(--fx-black)" strokeWidth="1.6" markerEnd="url(#arr-ink)" />
          <line x1="261" y1="155" x2="288" y2="155" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#arr-ink)" />
          <path d="M208 287 H268 V246 H288" fill="none" stroke="var(--chart-1)" strokeWidth="1.4" strokeDasharray="4 3" markerEnd="url(#arr-blue)" />

          <rect x="292" y="60" width="326" height="248" rx="9" fill="var(--fx-black)" />
          <text x="455" y="84" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#ffffff">
            {tr("8-Layer Spatio-Temporal Backbone (M.2 · ×8)", "8 层时空 Transformer 主干（M.2 · 重复 ×8）")}
          </text>
          <text x="455" y="102" textAnchor="middle" fontSize="12" fill="var(--fx-lime)">
            {tr("Width 384 · 8 heads · d_pair 48 · Pre-RMSNorm", "宽 384 · 8 注意力头 · 边宽 48 · Pre-RMSNorm")}
          </text>

          <rect x="308" y="114" width="294" height="39" rx="5" fill="#18202c" stroke="#364152" strokeWidth="1.2" />
          <text x="320" y="131" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("A. Temporal Attention (past 256 steps)", "A. 时间注意力（回看自身过去 256 步）")}</text>
          <text x="320" y="147" fontSize="12" fill="#cbd5e1">{tr("RoPE · QK-Norm · KV Cache at runtime", "RoPE 位置编码 · QK-Norm · 运行时 KV 缓存")}</text>

          <rect x="308" y="161" width="294" height="39" rx="5" fill="#18202c" stroke="var(--chart-3)" strokeWidth="1.2" />
          <text x="320" y="178" fontSize="12.5" fontWeight="600" fill="var(--fx-lime)">{tr("B. Multi-Lag Cross-Channel Attention", "B. 多滞后跨通道注意力（覆盖纯滞后）")}</text>
          <text x="320" y="194" fontSize="12" fill="#cbd5e1">{tr("Direct lookback across lags 1..128 steps", "直接回看 1–128 步多档延迟通道")}</text>

          <rect x="308" y="208" width="294" height="39" rx="5" fill="#18202c" stroke="var(--chart-3)" strokeWidth="1.3" />
          <text x="320" y="225" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("C. Axial Pair-Edge & Cross-Channel Mix", "C. 轴向边特征与同刻多变量协同")}</text>
          <text x="320" y="241" fontSize="12" fill="#cbd5e1">{tr("CV–MV edge tokens + optional pairing bias", "CV–MV 边表征交互 + 可选配对偏置")}</text>

          <rect x="308" y="255" width="294" height="39" rx="5" fill="#18202c" stroke="#364152" strokeWidth="1.2" />
          <text x="320" y="272" fontSize="12.5" fontWeight="600" fill="#ffffff">{tr("D. LatentMPCPlanner (3 neural iters)", "D. 隐空间规划头 LatentMPCPlanner（3 步）")}</text>
          <text x="320" y="288" fontSize="12" fill="#cbd5e1">{tr("Multi-step neural coordination · zero solver", "纯神经隐空间多步推演协同 · 零数值求解器")}</text>

          <line x1="618" y1="155" x2="656" y2="155" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#arr-ink)" />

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
            {tr("Online Coupling Memory", "在线耦合与延迟记忆")}
          </text>
          <text x="814" y="313" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("M.2: NeuralPairMemory (1–128) · M.3: +Belief", "M.2：NeuralPairMemory（1–128）· M.3：+在线信念")}
          </text>
          <text x="814" y="329" textAnchor="middle" fontSize="12" fill="var(--ok)">
            {tr("Causal surprise & lag ID → Backbone + Planner", "因果惊讶与多滞后辨识 → 注入主干与规划头")}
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
            {tr("Feedback ①: Long memory & delay summary → Layer 0", "跨步反馈 ①：长时记忆与在途延迟汇总 → 送入第 0 层")}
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
            {tr("Feedback ②: Online coupling & belief memory → Backbone + Head", "跨步反馈 ②：在线耦合与信念记忆 → 引导主干与输出头")}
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

          <rect x="12" y="18" width="228" height="236" rx="10" fill="var(--fx-black)" />
          <rect x="26" y="32" width="174" height="22" rx="11" fill="var(--fx-lime)" />
          <text x="113" y="47" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--fx-black)">
            {tr("Deployed Model", "上线唯一部署 · 模型")}
          </text>
          <text x="126" y="80" textAnchor="middle" fontSize="14" fontWeight="600" fill="#ffffff">
            {tr("Control Policy", "端到端控制网络")}
          </text>
          <text x="126" y="100" textAnchor="middle" fontSize="12" fill="var(--fx-lime)">
            {tr("M.2: 30.4M · M.3: 31M–118M", "M.2：3040 万 · M.3：31M–118M")}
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
          <text x="126" y="210" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            {tr("Rollout: black-box closed-loop", "采样：黑盒闭环交互")}
          </text>
          <text x="126" y="227" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            {tr("Update: parallel Transformer", "更新：整段并行 Transformer 更新")}
          </text>

          <rect x="306" y="10" width="740" height="332" rx="10" fill="#ffffff" stroke="var(--chart-1)" strokeWidth="1.8" strokeDasharray="7 5" />
          <rect x="322" y="20" width="460" height="24" rx="12" fill="var(--surface)" stroke="var(--chart-1)" strokeWidth="1.2" />
          <text x="552" y="36" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--chart-1)">
            {tr("Training & Exam Infrastructure (removed at deployment)", "训练与考场基础设施（模型部署上线时全部移除）")}
          </text>

          <line x1="240" y1="88" x2="320" y2="88" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#t-ink)" />
          <text x="280" y="80" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-black)">{tr("u_t", "阀门 u_t")}</text>
          <line x1="324" y1="128" x2="244" y2="128" stroke="var(--fx-black)" strokeWidth="1.8" markerEnd="url(#t-ink)" />
          <text x="280" y="146" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--fx-black)">{tr("o_t", "读数 o_t")}</text>
          <rect x="247" y="160" width="52" height="34" rx="5" fill="var(--ok-bg)" stroke="var(--chart-3)" />
          <text x="273" y="175" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--ok)">{tr("black-box", "黑盒")}</text>
          <text x="273" y="189" textAnchor="middle" fontSize="12" fill="var(--ok)">{tr("closed-loop", "闭环")}</text>

          <rect x="324" y="56" width="346" height="272" rx="9" fill="#f0f7ff" stroke="var(--chart-1)" strokeWidth="2" />
          <rect x="336" y="68" width="322" height="24" rx="5" fill="var(--chart-1)" />
          <text x="497" y="84" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#ffffff">
            {tr("Hflash · Open-Source Simulator & Benchmark", "Hflash · 开源黑盒过程仿真与评测引擎")}
          </text>

          <rect x="336" y="102" width="322" height="96" rx="6" fill="#ffffff" stroke="var(--chart-3)" strokeWidth="1.4" />
          <text x="348" y="121" fontSize="12" fontWeight="700" fill="var(--ok)">
            {tr("Training (forward-only black-box RL)", "训练（纯前向黑盒交互）")}
          </text>
          <text x="348" y="140" fontSize="12" fill="var(--fx-black)">
            {tr("• Generated scenes (9): 4×2 to 48×20", "• 生成场景（9 类）：4×2 至 48×20")}
          </text>
          <text x="348" y="158" fontSize="12" fill="var(--fx-black-4)">
            {tr("  load shocks, 128-step dead time, faults", "  含突发负荷冲击、128 步纯滞后与故障")}
          </text>
          <text x="348" y="176" fontSize="12" fill="var(--fx-black)">
            {tr("• Mechanistic scenes (34): ODE/DAE physics", "• 机理场景（34 族）：微分方程物理模型")}
          </text>
          <text x="348" y="191" fontSize="12" fill="var(--fx-black-4)">
            {tr("  75%–78% told pairing · 22%–25% blind", "  75%–78% 告知配对 · 22%–25% 盲控")}
          </text>

          <rect x="336" y="208" width="322" height="108" rx="6" fill="#ffffff" stroke="var(--fx-black-4)" strokeWidth="1.3" strokeDasharray="4 3" />
          <text x="348" y="227" fontSize="12" fontWeight="700" fill="var(--fx-black)">
            {tr("Separated validation & test", "选模验证与冻结评测隔离")}
          </text>
          <text x="348" y="246" fontSize="12" fill="var(--fx-black-4)">
            {tr("1. 6-track dev-val for checkpoint selection", "1. 独立 6 赛道 dev-val 选模")}
          </text>
          <text x="348" y="264" fontSize="12" fill="var(--fx-black-4)">
            {tr("2. 8 frozen AIOGym Bench tracks (20 mech)", "2. 冻结 8 赛道 AIOGym Bench（含 20 机理）")}
          </text>
          <text x="348" y="282" fontSize="12" fill="var(--chart-1)" fontWeight="600">
            {tr("3. Closed blind release audit", "3. 独立封闭发布盲审")}
          </text>
          <text x="348" y="299" fontSize="12" fill="var(--fx-black-4)">
            {tr("   3 unseen SciPy ODE + extreme MIMO (≤36×15)", "   3 套未见 SciPy ODE + 极端 MIMO（≤36×15）")}
          </text>

          <rect x="702" y="56" width="328" height="122" rx="8" fill="#ffffff" stroke="var(--fx-black)" strokeWidth="1.5" />
          <text x="866" y="78" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--fx-black)">
            {tr("Phase 1 · Hybrid DAgger & World Pretraining", "阶段 1 · 混合纠偏与世界模型预热")}
          </text>
          <text x="866" y="99" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Policy rollouts + noisy causal-oracle + PRBS", "策略闭环采样 + 含噪因果 oracle + PRBS 激励")}
          </text>
          <text x="866" y="118" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Calibrates multi-lag ID & multi-horizon world head", "校准多滞后辨识与多步世界预测头")}
          </text>
          <text x="866" y="137" textAnchor="middle" fontSize="12" fill="var(--ok)">
            {tr("Includes blind-pairing & delayed-analyzer scenes", "覆盖盲控与延迟分析仪场景")}
          </text>
          <text x="866" y="156" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Training-only auxiliaries removed at deploy", "仅训练期辅助头在部署时全部移除")}
          </text>

          <line x1="670" y1="118" x2="698" y2="118" stroke="var(--fx-black)" strokeWidth="1.7" markerEnd="url(#t-ink)" />
          <line x1="866" y1="178" x2="866" y2="196" stroke="var(--chart-3)" strokeWidth="2" markerEnd="url(#t-green)" />
          <rect x="876" y="180" width="144" height="16" rx="3" fill="#ffffff" />
          <text x="879" y="191" fontSize="12" fontWeight="600" fill="var(--ok)">{tr("Phase 2 transition", "切入阶段 2")}</text>

          <rect x="702" y="200" width="328" height="128" rx="8" fill="var(--ok-bg)" stroke="var(--chart-3)" strokeWidth="1.7" />
          <text x="866" y="222" textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--ok)">
            {tr("Phase 2 · Cloned-Tree Black-Box RL", "阶段 2 · 克隆状态分叉树黑盒强化学习")}
          </text>
          <text x="866" y="242" textAnchor="middle" fontSize="12" fill="var(--fx-black)">
            {tr("Forks K=8 branches from identical live states", "从同一真实状态克隆 K=8 条分支并行试跑")}
          </text>
          <text x="866" y="261" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Dual-Clip PPO + AWR + tail-risk weighting", "Dual-Clip PPO + AWR + 尾部风险加权")}
          </text>
          <text x="866" y="278" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("192–224 step horizons penetrate dead times", "192–224 步长程分叉穿透长纯滞后")}
          </text>
          <text x="866" y="298" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ok)">
            {tr("EMA trust region & target-std anchor", "EMA 信任域与目标标准差锚定")}
          </text>
          <text x="866" y="316" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Optimizes control loss & zero-trip safety", "直接优化真实控制代价与零跳停安全")}
          </text>

          <line x1="670" y1="256" x2="698" y2="256" stroke="var(--chart-1)" strokeWidth="1.7" markerEnd="url(#t-blue)" />

          <path
            d="M1030 118 H1044 V422 H534"
            fill="none"
            stroke="var(--chart-2)"
            strokeWidth="2.1"
            strokeDasharray="6 4"
            markerEnd="url(#t-orange)"
          />
          <line x1="1030" y1="264" x2="1044" y2="264" stroke="var(--chart-2)" strokeWidth="2.1" strokeDasharray="6 4" />

          <rect x="560" y="370" width="464" height="32" rx="6" fill="#ffffff" stroke="var(--chart-2)" strokeWidth="1.3" />
          <text x="792" y="390" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--warn)">
            {tr("Parallel Sequence Update (black-box RL)", "整段并行强化学习更新（黑盒闭环环境）")}
          </text>

          <rect x="12" y="366" width="518" height="104" rx="8" fill="var(--warn-bg)" stroke="var(--chart-2)" strokeWidth="1.6" />
          <text x="271" y="390" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="var(--warn)">
            {tr("Parallel Sequence Update + Multi-GPU Sync (DiLoCo)", "整段并行更新 + 多卡分布式协同（DiLoCo）")}
          </text>
          <text x="271" y="412" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Full (B × T) Transformer pass via FlashAttention / SDPA", "录下采样记忆后整段 B×T 并行前反向（FlashAttention / SDPA）")}
          </text>
          <text x="271" y="432" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Muon (2D matrices) + AdamW (biases/norms) · periodic weight merge", "Muon（矩阵）+ AdamW（偏置/归一化）· 云地显卡周期合并权重")}
          </text>
          <text x="271" y="452" textAnchor="middle" fontSize="12" fill="var(--fx-black-4)">
            {tr("Audited directly on 720-step AIOGym Bench", "在经审计的 720 步 AIOGym Bench 上定期验收")}
          </text>

          <line x1="126" y1="366" x2="126" y2="258" stroke="var(--chart-2)" strokeWidth="2.1" strokeDasharray="6 4" markerEnd="url(#t-orange)" />
          <rect x="17" y="294" width="218" height="32" rx="5" fill="#ffffff" stroke="var(--chart-2)" strokeWidth="1.1" />
          <text x="126" y="314" textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--warn)">
            {tr("Weight update → Control Model", "参数更新 → 控制模型权重")}
          </text>
        </svg>
      </div>
      <p className="mt-1 text-right text-[13px] text-muted-foreground sm:hidden">{tr("Swipe diagram sideways →", "可左右滑动查看完整流程图 →")}</p>
    </div>
  )
}

const NET_NOTES: { h: Item; t: Item }[] = [
  {
    h: ["Shared weights across sizes", "不同规模共用权重"],
    t: [
      "Shared encoders make the weights independent of loop count, so one model handles 12×5, 24×10, and 48×20 plants directly.",
      "共享编码器不绑定回路数，同一套权重可直接控制 12×5、24×10 与 48×20 装置。",
    ],
  },
  {
    h: ["Handling long dead times", "直面几十步长纯滞后"],
    t: [
      "Multi-lag attention and in-transit move summaries let the model anticipate delayed sensor responses instead of over-correcting.",
      "多滞后注意力与在途动作汇总让模型提前预判延迟响应，避免静默期反复过调。",
    ],
  },
  {
    h: ["M.2 OmniPlan → M.3 OmniFound", "从 M.2 OmniPlan 到 M.3 OmniFound"],
    t: [
      "Public M.2.30M pairs NeuralPairMemory (lags 1–128) with a 3-iteration LatentMPCPlanner; active M.3 (31M–118M) adds Layer-0 causal surprise and online belief state.",
      "公开版 M.2.30M 结合多滞后 NeuralPairMemory（1–128 步）与 3 步隐空间规划头；在训 M.3（31M–118M）进一步引入第 0 层因果预测惊讶与在线信念状态。",
    ],
  },
]

const TRAIN_NOTES: { h: Item; t: Item }[] = [
  {
    h: ["Decoupled rollout & update", "采样与学习彻底解耦"],
    t: [
      "Hflash runs forward-only in closed loop; GPUs then update the Transformer in parallel across full (B, T) sequences.",
      "Hflash 纯前向闭环采样并记录快照，GPU 再整段 (B, T) 并行更新 Transformer。",
    ],
  },
  {
    h: ["DAgger warm-up and RL", "DAgger 预训练与强化学习"],
    t: [
      "Stage A uses MPC demonstrations on paired episodes. Stage B uses black-box reinforcement learning.",
      "阶段 A 在已知配对的回合中使用 MPC 示范。阶段 B 采用黑盒强化学习。",
    ],
  },
  {
    h: ["Penetrating slow dynamics", "穿透大惯性与防漂移"],
    t: [
      "Exploration lasts 1, 4 or 8 steps. A KL penalty limits policy changes relative to a moving average.",
      "每次探索持续 1、4 或 8 步。KL 惩罚限制策略相对滑动平均值的变化。",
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
              "AIO M.2.30M.OmniPlan (30.4M) spatio-temporal Transformer with multi-lag coupling memory and 3-iter LatentMPCPlanner; no PID or MPC solver inside.",
              "AIO M.2.30M.OmniPlan（3040 万参数）时空 Transformer，内置多滞后耦合记忆与 3 步隐空间规划头；内部无任何 PID 或优化求解器。",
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
          <h4 className="text-base font-semibold">{tr("Training architecture: Hflash black-box simulation + RL", "训练结构图：Hflash 黑盒仿真 + 两阶段黑盒强化学习")}</h4>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {tr(
              "Hflash trains on 9 generated families and 34 mechanistic units. Checkpoints are selected on dev-val and evaluated on 20 frozen mechanistic cases, frozen tracks, and a closed blind audit.",
              "Hflash 训练池含 9 类生成场景与 34 族机理装置。权重经独立 dev-val 选模，并在 20 族冻结机理、冻结赛道与独立封闭盲审上验收。",
            )}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <Pill tone="train">{tr("Dashed box: training & exams only", "虚线框：仅训练与评测使用")}</Pill>
          <Pill tone="grad">{tr("Orange: parallel RL update", "橙色：强化学习并行更新")}</Pill>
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
