import { useState } from "react"
import { ExternalLink, Github } from "lucide-react"
import { Section } from "@/components/site"
import { Button } from "@/components/ui/button"
import { useLang } from "@/lib/i18n"
import { trace } from "./hlTrace"

const repo = "https://github.com/M3rcyzzz/HL-AIO"
const release = repo + "/blob/v0.1.0"
const link = "font-medium text-ok underline decoration-ok/35 underline-offset-4 hover:decoration-current"

// Pinned separately from the site's changing neural training references.
// Source: HL-AIO v0.1.0 reports/bench-v2/comparison.json, in native track order.
const scores: [string, string, number, number, number | null][] = [
  ["Industrial mechanisms", "工业机理", 80.23, 93.77, 98.30],
  ["Standard 12×5", "标准 12×5", 76.57, 83.46, 82.69],
  ["Drift 12×5", "永久漂移 12×5", 63.34, 77.71, 61.74],
  ["Large 24×10", "大规模 24×10", 75.01, 60.35, 87.48],
  ["Faults 12×5", "并发故障 12×5", 48.13, 59.55, 63.68],
  ["Plantwide 48×20", "全厂 48×20", 59.34, 44.19, 68.77],
  ["Blind 12×5", "盲控 12×5", 61.67, 50.12, null],
  ["SISO 1×1", "单回路 1×1", 59.01, 56.08, null],
  ["Wired cascade 12×5", "混合串级 12×5", 49.03, 6.29, 23.19],
  ["Scale invariance", "规模不变性", 70.07, 36.59, null],
  ["Invariance & adaptation", "不变性与适应", 48.79, 63.06, 62.63],
]

function Comparison() {
  const { tr } = useLang()
  const [mpc, setMpc] = useState(false)
  const label = mpc ? "Static MPC" : "OmniPlan"
  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="font-semibold">{tr("Frozen Bench v2 scores", "冻结版 Bench v2 成绩")}</h3>
        <div className="flex gap-1 rounded-lg border bg-surface p-1" role="group" aria-label={tr("Reference controller", "对照控制器")}>
          {["OmniPlan", "Static MPC"].map((name, i) =>
            <button key={name} type="button" aria-pressed={name === label} onClick={() => setMpc(i === 1)}
              className="rounded-md px-2.5 py-1 text-[13px] text-muted-foreground hover:text-foreground aria-pressed:bg-foreground aria-pressed:text-background">
              {name}
            </button>)}
        </div>
      </div>
      <div className="mt-3 space-y-1 rounded-lg border bg-surface px-4 py-3" aria-live="polite">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4">
          <strong className="num text-xl font-medium">{mpc ? "62.56" : "62.84"} <span className="text-sm text-muted-foreground">vs {mpc ? "68.56" : "57.38"}</span></strong>
          <span className="text-sm font-medium">{mpc ? tr("Ahead on 2 of 8 tracks", "8 项中领先 2 项") : tr("Ahead on 6 of 11 tracks", "11 项中领先 6 项")}</span>
        </div>
        <p className="text-[13px] leading-relaxed text-muted-foreground">
          {mpc
            ? tr("Static MPC has a commissioned model. Only eight tracks have complete references. HL-AIO leads on drift and wired cascades.",
                 "Static MPC 持有投运模型。只有 8 项有完整对照，HL-AIO 在永久漂移和混合串级接线上领先。")
            : tr("The biggest leads are on wired cascades and scale invariance. OmniPlan leads on industrial mechanisms, drift and faults.",
                 "优势主要来自混合串级接线和规模不变性。工业机理、永久漂移和并发故障仍由 OmniPlan 领先。")}
        </p>
      </div>
      <table className="mt-3 w-full text-right text-xs sm:text-[13px]">
        <caption className="sr-only">{tr("Default HL-AIO and published reference scores", "默认 HL-AIO 与公开基准得分")} · {label}</caption>
        <thead className="text-muted-foreground">
          <tr className="border-b">
            <th className="py-2 text-left font-medium">{tr("Track", "任务")}</th>
            <th className="whitespace-nowrap px-1 font-medium">HL-AIO</th>
            <th className="whitespace-nowrap px-1 font-medium">{label}</th>
            <th className="hidden w-[24%] sm:table-cell" aria-label={tr("Difference chart", "分差条形图")} />
            <th className="pl-1 font-medium">{tr("Gap", "分差")}</th>
          </tr>
        </thead>
        <tbody>
          {scores.map(([en, zh, hl, omni, staticScore]) => {
            const ref = mpc ? staticScore : omni
            const diff = ref == null ? null : hl - ref
            return <tr key={en} className="border-b last:border-0">
              <th scope="row" className="py-2 pr-1 text-left font-normal">{tr(en, zh)}</th>
              <td className="num px-1">{hl.toFixed(2)}</td>
              <td className="num px-1 text-muted-foreground">{ref?.toFixed(2) ?? "—"}</td>
              <td className="hidden px-2 sm:table-cell" aria-hidden="true">
                {diff != null && <div className="relative h-4">
                  <i className="absolute inset-y-0 left-1/2 w-px bg-border" />
                  <i className={"absolute inset-y-1 rounded-sm " + (diff > 0 ? "left-1/2 bg-[var(--fx-deep-green)]" : "right-1/2 bg-[var(--fx-black-2)]")}
                    style={{ width: Math.abs(diff) + "%" }} />
                </div>}
              </td>
              <td className={"num whitespace-nowrap pl-1 " + (diff != null && diff > 0 ? "text-ok" : "text-muted-foreground")}>
                {diff == null ? "—" : (diff > 0 ? "+" : "−") + Math.abs(diff).toFixed(2)}
              </td>
            </tr>
          })}
        </tbody>
      </table>
      <p className="mt-2 text-[13px] leading-relaxed text-muted-foreground">
        {tr("Higher is better. The gap is HL-AIO minus the reference. A dash means no complete official comparison. The mean uses only shared tracks.",
            "分数越高越好。分差为 HL-AIO 减对照，横线表示缺少完整官方对照。均分只取双方共同覆盖项。")}
      </p>
    </div>
  )
}

const last = trace.length - 1
const x = (i: number) => 26 + i * 452 / last

function Response({ slot, tick }: { slot: 0 | 1; tick: number }) {
  const { tr } = useLang()
  const [lo, hi] = slot === 0 ? [59, 68] : [39, 45]
  const color = slot === 0 ? "var(--series-oracle)" : "var(--series-tep)"
  const y = (v: number) => 80 - (v - lo) / (hi - lo) * 67
  const series = (col: number) => trace.map((r, i) => x(i).toFixed(2) + "," + y(r[col]).toFixed(2)).join(" ")
  const row = trace[tick]
  const label = slot === 0 ? tr("Temperature", "温度") : tr("Flow", "流量")
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-1 text-[13px]">
        <span className="font-medium">{label} <span className="num" style={{ color }}>{row[slot].toFixed(2)}</span> <span className="text-muted-foreground">/ {row[slot+2].toFixed(2)}</span></span>
        <span className="num">
          {slot === 0 ? "SP " : "MV "}{row[slot+4].toFixed(2)}{slot === 0 ? " °C" : "%"}
          {!row[slot+6] && <span className="ml-1.5 text-warn">{tr("Held", "未下发")}</span>}
        </span>
      </div>
      <svg viewBox="0 0 490 98" className="block w-full" role="img"
        aria-label={tr(`${label} at sample ${tick} is ${row[slot].toFixed(2)}, target ${row[slot+2]}`, `第 ${tick} 拍，${label}为 ${row[slot].toFixed(2)}，目标 ${row[slot+2]}`)}>
        {[hi, lo].map(v => <g key={v}>
          <line x1={x(0)} y1={y(v)} x2={x(last)} y2={y(v)} stroke="var(--border)" />
          <text x="19" y={y(v) + 4} fontSize="12" textAnchor="end" fill="var(--muted-foreground)">{v}</text>
        </g>)}
        <rect x={x(100)} y="13" width={x(132)-x(100)} height="67" fill="var(--muted)" />
        <rect x={x(48)} y="13" width={x(53)-x(48)} height="67" fill="var(--warn-bg)" />
        <polyline points={series(slot+2)} fill="none" stroke="var(--series-ref)" strokeDasharray="4 3" strokeWidth="1.5" />
        <polyline points={series(slot)} fill="none" stroke={color} strokeLinejoin="round" strokeWidth="2.2" />
        <line x1={x(tick)} y1="8" x2={x(tick)} y2="82" stroke="var(--foreground)" />
        <circle cx={x(tick)} cy={y(row[slot])} r="4" fill={color} stroke="var(--background)" strokeWidth="1.5" />
        {[0, 48, 100, 132, last].map(i =>
          <text key={i} x={x(i)} y="96" fontSize="11" textAnchor="middle" fill="var(--muted-foreground)">{i}</text>)}
      </svg>
    </div>
  )
}

function MixedLoop() {
  const { tr } = useLang()
  const [tick, seek] = useState(48)
  const moments: [number, string, string][] = [
    [18, tr("Raise SP", "升温"), tr("The temperature target rises from 60 to 66 °C. HL-AIO increases the setpoint and the local loop drives the heater.",
      "温度目标从 60 升到 66 °C。HL-AIO 上调设定值，由下层调节回路驱动加热器。")],
    [48, tr("Valve locked", "暂停写阀"), tr("Flow demand rises from 40 to 44. Valve writes are disabled for five samples. The valve stays at 50.42% while setpoint control continues.",
      "流量目标从 40 提到 44，此时阀门暂停写入 5 拍。阀位保持在 50.42%，温度设定值仍能调整。")],
    [53, tr("Valve enabled", "恢复写阀"), tr("The valve can move again. Its first opening is limited to two percentage points. The flow reading responds on later samples.",
      "阀门恢复写入，第一次最多开大 2 个百分点。流量变化要等后续读数才能确认。")],
    [100, tr("Load change", "负荷扰动"), tr("An unannounced load change cools the process. The controller sees the temperature response only after the load changes.",
      "仿真器引入一次降温扰动。控制器没有预告，只能根据扰动后的温度读数继续调整。")],
  ]
  const current = moments.filter(([k]) => k <= tick).at(-1)
  return (
    <div className="rounded-[10px] border bg-card p-4 sm:p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="font-semibold">{tr("One setpoint, one valve", "一个设定值，一只阀门")}</h3>
        <a className={link + " text-[13px]"} href={release + "/examples/mixed_loop.py"}>{tr("Run this example", "运行这个示例")} ↗</a>
      </div>
      <p className="mt-1 text-[13px] leading-relaxed text-muted-foreground">{tr("Illustrative simulation, 180 samples. Solid lines show measurements. Dashed lines show targets.",
          "双回路示例仿真，共 180 拍。实线为仪表读数，虚线为目标。")}</p>
      <div className="my-4 space-y-3">
        <Response slot={0} tick={tick} />
        <Response slot={1} tick={tick} />
      </div>
      <label className="flex items-center gap-3">
        <span className="num min-w-20 text-sm">{tr(`Sample ${tick}`, `第 ${tick} 拍`)}</span>
        <input type="range" aria-label={tr("Simulation sample", "选择仿真时刻")} min="0" max={last} value={tick}
          className="h-6 min-w-0 flex-1 cursor-pointer accent-foreground" onChange={e => seek(e.currentTarget.valueAsNumber)} />
      </label>
      <div className="my-3 flex flex-wrap gap-1.5">
        {moments.map(([k, title]) =>
          <button key={k} className="rounded-md border px-2 py-1.5 text-xs hover:bg-surface aria-pressed:border-foreground aria-pressed:bg-foreground aria-pressed:text-background"
            type="button" aria-pressed={k === current?.[0] && tick < 132} onClick={() => seek(k)}>{title}</button>)}
      </div>
      <p className="min-h-14 text-[13px] leading-relaxed text-foreground/85" aria-live="polite">
        {tick >= 132 ? tr("The load disturbance has ended. Compare the returning readings with their targets and the two commands.",
          "降温扰动已经结束。可以对照仪表读数如何回到目标附近，以及两个写点的动作。") :
          current?.[2] ?? tr("Before the first target change, the controller uses bounded movements to observe both responses.",
            "目标尚未改变，控制器通过限幅小动作观察两个回路的响应。")}
      </p>
    </div>
  )
}

export function Heuristic() {
  const { tr } = useLang()
  return (
    <Section id="hl" index="03" title={tr("Heuristic Learning · HL-AIO", "HL 路线 · 启发式学习")}
      aside={
        <div className="flex flex-wrap items-center gap-4">
          <a href={repo + "/releases/tag/v0.1.0"} className={link + " inline-flex items-center gap-1 text-sm"}>
            {tr("Download v0.1.0", "下载 v0.1.0")} <ExternalLink size={14} />
          </a>
          <Button asChild size="sm" variant="outline"><a href={repo}><Github />HL-AIO</a></Button>
        </div>
      }>
      <p className="max-w-[940px] text-base leading-relaxed">
        {tr("Can one controller operate unfamiliar processes without a neural network? HL-AIO uses a program that engineers can inspect and revise. The approach comes from ",
          "不用神经网络，一套程序能控制多少种陌生装置？HL-AIO 把控制决策写成可读、可修改的代码。思路来自 ")}
        <a href="https://trinkle23897.github.io/beating-neural-nets/" className={link}>Beating Neural Nets with Code</a>
        {tr(". Each iteration starts from a control error, changes a rule and checks the result on independent simulations.",
          "。每轮先找出控制出错的原因，再改规则，用独立仿真检验改动。")}
      </p>
      <div className="my-5 grid gap-x-7 gap-y-4 text-sm leading-relaxed md:grid-cols-3">
        <div className="border-t pt-3">
          <h3 className="mb-1 font-semibold">{tr("Learn from actual motion", "从实际位移辨识响应")}</h3>
          <p className="text-foreground/80">{tr("A requested move can be delayed or rejected. Pair the measured movement with subsequent readings. If the connection or direction is unknown, use bounded probes within the scored run.",
            "请求可能延迟，也可能被拒绝。控制器把实际位移与随后的读数对齐，判断哪个动作影响哪个仪表。配对或方向未知时，允许小幅试探，试探损失照常计分。")}</p>
        </div>
        <div className="border-t pt-3">
          <h3 className="mb-1 font-semibold">{tr("Account for delayed effects", "估计在途动作的影响")}</h3>
          <p className="text-foreground/80">{tr("Numerical tables from independent simulations provide initial estimates. New measurements refine the response and delay. Before acting again, the program estimates how much earlier moves can still change the readings.",
            "先用独立仿真得到的数值表估计响应和时滞，再用新读数修正。前一次开阀的效果还没完全显现时，先估算剩余影响，避免重复加码。")}</p>
        </div>
        <div className="border-t pt-3">
          <h3 className="mb-1 font-semibold">{tr("Choose SP or MV at the write point", "按写点下发 SP 或 MV")}</h3>
          <p className="text-foreground/80">{tr("Adjust a local loop’s setpoint (SP) or a direct actuator position (MV). Each has its own units, limits and permissions. The default policy uses no teacher advice or commissioned plant model.",
            "已有调节回路按设定值（SP）下发，直控执行器按操纵量（MV）下发。两者分别检查单位、限幅和权限。默认版不用教师示范，也不读取装置投运模型。")}</p>
        </div>
      </div>
      <div className="grid items-start gap-7 lg:grid-cols-2 lg:gap-9">
        <MixedLoop />
        <Comparison />
      </div>
      <div className="mt-5 border-t pt-4 text-sm leading-relaxed">
        <p>
          <strong>{tr("Simulation limits. ", "仿真边界。")}</strong>
          {tr("The same HL-AIO release ran on every track. Its safety rate was 100% on all 11 scored tracks. On the separate 14-plant mechanistic holdout, 13 were safe with HL-AIO and 14 with both OmniPlan and Static MPC. This release has no field validation.",
            "所有任务使用同一版 HL-AIO。11 项计分任务的仿真安全率均为 100%。另列的 14 台留出机理装置中，HL-AIO 有 13 台安全通过，OmniPlan 和 Static MPC 均为 14 台。本版尚未经过现场验证。")}
        </p>
        <div className="mt-2 flex flex-wrap gap-x-5 gap-y-2 text-[13px]">
          <a className={link} href={release + "/BENCHMARK.md"}>{tr("Bench v2 · methods and references", "Bench v2 版本与复现")}</a>
          <a className={link} href={release + "/reports/bench-v2/summary.zh-CN.md"}>{tr("Loss J and offline advice results (ZH)", "平均损失 J 和教师示范对照")}</a>
          <a className={link} href={release + "/reports/history70/summary.zh-CN.md"}>{tr("Separate 70-sample blind handover study (ZH)", "补充实验 · 70 拍盲交班")}</a>
        </div>
      </div>
    </Section>
  )
}
