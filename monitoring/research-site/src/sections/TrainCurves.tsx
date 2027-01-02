import * as React from "react"
import { Badge } from "@/components/ui/badge"
import { StatusBadge } from "@/components/site"
import { useLang, type Tr } from "@/lib/i18n"
import { cn } from "@/lib/utils"
import type {
  BenchRefs,
  ColabQuota,
  EvalCurvePoint,
  HardwareTelemetry,
  TrainCurvePoint,
  TrainLabel,
  TrainRun,
  TrainStatus,
} from "@/sections/TrainBars"

/* Live real-time learning-curve panels for Blackwell G4 and fleet training runs.
   All series, hardware telemetry, and run labels come dynamically from train-status.json.
   Pure-DEV curves are explicitly kept distinct from the frozen 11-track AIOGym Bench v2. */

type ChartDatum = {
  step: number
  value: number | null
  mode?: "screen" | "full_720"
}

type ChartSeries = {
  key: string
  label: string
  color: string
  width?: number
  opacity?: number
  dash?: string
  marker?: "none" | "dot" | "eval"
  format: (v: number) => string
  points: ChartDatum[]
}

function niceBounds(vals: number[], fixedRange?: [number, number]): { lo: number; hi: number; ticks: number[] } {
  if (fixedRange) {
    const [lo, hi] = fixedRange
    const step = (hi - lo) / 4
    return { lo, hi, ticks: [lo, lo + step, lo + 2 * step, lo + 3 * step, hi] }
  }
  const mn = Math.min(...vals)
  const mx = Math.max(...vals)
  let span = mx - mn
  if (!Number.isFinite(span) || span <= 1e-9) {
    const pad = Math.max(Math.abs(mn) * 0.15, 0.5)
    span = pad * 2
    const lo = mn - pad
    const hi = mx + pad
    const st = (hi - lo) / 4
    return { lo, hi, ticks: [lo, lo + st, lo + 2 * st, lo + 3 * st, hi] }
  }
  const rawStep = span / 4
  const mag = 10 ** Math.floor(Math.log10(rawStep))
  const norm = rawStep / mag
  const niceNorm = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10
  const st = niceNorm * mag
  const lo = Math.floor((mn - span * 0.06) / st) * st
  const hi = Math.ceil((mx + span * 0.06) / st) * st
  const ticks: number[] = []
  const count = Math.min(8, Math.max(2, Math.round((hi - lo) / st)))
  const effSt = (hi - lo) / count
  for (let i = 0; i <= count; i++) {
    const v = lo + i * effSt
    ticks.push(Math.abs(v) < 1e-12 ? 0 : v)
  }
  return { lo, hi, ticks }
}

function fmtTick(v: number, unit?: string): string {
  if (unit === "%") return `${Math.round(v)}%`
  const av = Math.abs(v)
  let s: string
  if (av >= 1000) s = `${(v / 1000).toFixed(1)}k`
  else if (av >= 100) s = v.toFixed(0)
  else if (av >= 10) s = v.toFixed(1)
  else if (av >= 1) s = v.toFixed(2)
  else if (av >= 0.01) s = v.toFixed(3)
  else if (av === 0) s = "0"
  else s = v.toExponential(1)
  return s.replace(/^-0(\.0+)?$/, "0")
}

function fmtStep(step: number): string {
  return new Intl.NumberFormat("en-US").format(Math.round(step))
}

function shortGpuName(raw: string | null | undefined): string | null {
  if (!raw?.trim()) return null
  return raw
    .replace(/^NVIDIA\s+/i, "")
    .replace(/\s+Server Edition$/i, "")
    .replace(/\s+PCIe$/i, "")
    .trim()
}

function spanTime(sec: number, tr: Tr): string {
  const m = Math.max(1, Math.round(sec / 60))
  if (m < 60) return tr(`${m} min`, `${m} 分钟`)
  const h = Math.floor(m / 60)
  const r = m % 60
  return r ? tr(`${h} h ${r} min`, `${h} 小时 ${r} 分`) : tr(`${h} h`, `${h} 小时`)
}

type ReferenceLine = {
  key: string
  value: number
  label: string
  color: string
  dash?: string
}

function MiniLineChart({
  title,
  series,
  refLines,
  height = 176,
  fixedRange,
  yUnit,
  xDomain,
  tr,
  ariaLabel,
}: {
  title?: string
  series: ChartSeries[]
  refLines?: ReferenceLine[]
  height?: number
  fixedRange?: [number, number]
  yUnit?: string
  xDomain?: [number, number]
  tr: Tr
  ariaLabel: string
}) {
  const boxRef = React.useRef<HTMLDivElement>(null)
  const [W, setW] = React.useState(480)
  const [hoverStep, setHoverStep] = React.useState<number | null>(null)

  const allPts = series.flatMap((s) => s.points.filter((p) => p.value != null && Number.isFinite(p.value)))
  const hasPts = allPts.length > 0

  React.useEffect(() => {
    const el = boxRef.current
    if (!el) return
    const update = () => {
      if (el.clientWidth > 0) setW(Math.max(260, Math.round(el.clientWidth)))
    }
    update()
    if (typeof ResizeObserver === "undefined") return
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [hasPts])

  if (!hasPts) return null

  const allSteps = Array.from(new Set(allPts.map((p) => p.step))).sort((a, b) => a - b)
  const xMin = xDomain ? Math.min(xDomain[0], allSteps[0]) : allSteps[0]
  const xMaxRaw = xDomain ? Math.max(xDomain[1], allSteps[allSteps.length - 1]) : allSteps[allSteps.length - 1]
  const singleX = xMaxRaw <= xMin
  const x0 = singleX ? Math.max(0, xMin - 1) : xMin
  const x1 = singleX ? xMin + 1 : xMaxRaw

  const vals = allPts.map((p) => p.value as number)
  const refVals = (refLines ?? []).map((r) => r.value).filter((v) => Number.isFinite(v))
  const { lo, hi, ticks } = niceBounds([...vals, ...refVals], fixedRange)

  const L = yUnit === "%" ? 38 : 44
  const R = 14
  const T = 10
  const B = 22
  const H = height
  const plotW = Math.max(40, W - L - R)
  const plotH = Math.max(40, H - T - B)

  const X = (st: number) => L + ((st - x0) / Math.max(1e-9, x1 - x0)) * plotW
  const Y = (v: number) => {
    const clamped = Math.max(lo, Math.min(hi, v))
    return T + ((hi - clamped) / Math.max(1e-9, hi - lo)) * plotH
  }

  // Spread reference-line labels vertically if two anchors sit close together on Y.
  const rawPlacedRefs = (refLines ?? [])
    .filter((r) => Number.isFinite(r.value) && r.value >= lo - 1e-6 && r.value <= hi + 1e-6)
    .map((r) => ({ ...r, yLine: Y(r.value), yLabel: Math.max(T + 9, Y(r.value) - 3) }))
    .sort((a, b) => a.yLine - b.yLine)
  for (let i = 1; i < rawPlacedRefs.length; i++) {
    if (rawPlacedRefs[i].yLabel - rawPlacedRefs[i - 1].yLabel < 14) {
      rawPlacedRefs[i].yLabel = Math.max(rawPlacedRefs[i - 1].yLabel + 14, rawPlacedRefs[i].yLine + 11)
    }
  }
  const placedRefs = rawPlacedRefs.map((r) => ({
    ...r,
    yLabel: Math.max(T + 9, Math.min(H - B - 3, r.yLabel)),
  }))

  const xTicks = singleX
    ? [xMin]
    : Array.from(
        new Set([0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(x0 + f * (x1 - x0)))),
      ).sort((a, b) => a - b)

  const handlePointer = (e: React.PointerEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - rect.left
    const frac = Math.max(0, Math.min(1, px / Math.max(1, rect.width)))
    const targetStep = x0 + frac * (x1 - x0)
    let best = allSteps[0]
    let bestDist = Math.abs(best - targetStep)
    for (let i = 1; i < allSteps.length; i++) {
      const d = Math.abs(allSteps[i] - targetStep)
      if (d < bestDist) {
        best = allSteps[i]
        bestDist = d
      }
    }
    setHoverStep(best)
  }

  const activeStep = hoverStep ?? allSteps[allSteps.length - 1]
  const valueAt = (s: ChartSeries, st: number): ChartDatum | null => {
    const exact = s.points.find((p) => p.step === st && p.value != null)
    if (exact) return exact
    if (hoverStep == null) {
      for (let i = s.points.length - 1; i >= 0; i--) {
        if (s.points[i].value != null) return s.points[i]
      }
    }
    return null
  }

  return (
    <div className="flex flex-col">
      <div className="mb-1.5 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 text-[12px]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-muted-foreground">
          {title && <span className="font-medium text-foreground">{title}</span>}
          {series.map((s) => {
            const datum = valueAt(s, activeStep)
            return (
              <span key={s.key} className="inline-flex items-center gap-1.5">
                <svg width="14" height="8" aria-hidden className="shrink-0">
                  <line
                    x1="0"
                    y1="4"
                    x2="14"
                    y2="4"
                    stroke={s.color}
                    strokeWidth={s.width ?? 1.8}
                    strokeOpacity={s.opacity ?? 1}
                    strokeDasharray={s.dash}
                  />
                </svg>
                <span>{s.label}</span>
                <b className="num font-semibold text-foreground">
                  {datum?.value != null ? s.format(datum.value) : "—"}
                </b>
              </span>
            )
          })}
        </div>
        <span className="num text-[11px] text-muted-foreground">
          {hoverStep != null
            ? tr(`step ${fmtStep(hoverStep)}`, `第 ${fmtStep(hoverStep)} 步`)
            : tr(`latest · step ${fmtStep(allSteps[allSteps.length - 1])}`, `最新 · 第 ${fmtStep(allSteps[allSteps.length - 1])} 步`)}
        </span>
      </div>

      <div ref={boxRef} className="w-full">
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          className="block select-none"
          role="img"
          aria-label={ariaLabel}
        >
          {ticks.map((v, i) => {
            const y = Y(v)
            const isZero = Math.abs(v) < 1e-9 && lo < 0 && hi > 0
            return (
              <g key={i}>
                <line
                  x1={L}
                  x2={W - R}
                  y1={y}
                  y2={y}
                  stroke={isZero ? "var(--fx-black-4)" : "var(--grid)"}
                  strokeWidth={1}
                  strokeDasharray={isZero ? "4 3" : undefined}
                />
                <text
                  x={L - 6}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize="10.5"
                  fill="var(--fx-black-4)"
                  className="num"
                >
                  {fmtTick(v, yUnit)}
                </text>
              </g>
            )
          })}

          {xTicks.map((st, i) => (
            <text
              key={`${st}-${i}`}
              x={X(st)}
              y={H - 5}
              textAnchor={xTicks.length === 1 ? "middle" : i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
              fontSize="10.5"
              fill="var(--fx-black-4)"
              className="num"
            >
              {fmtStep(st)}
            </text>
          ))}

          {placedRefs.map((ref) => (
            <g key={ref.key} pointerEvents="none">
              <line
                x1={L}
                x2={W - R}
                y1={ref.yLine}
                y2={ref.yLine}
                stroke={ref.color}
                strokeWidth={1.15}
                strokeOpacity={0.72}
                strokeDasharray={ref.dash ?? "4 3"}
              />
              <text
                x={W - R - 2}
                y={ref.yLabel}
                textAnchor="end"
                fontSize="10"
                fill={ref.color}
                className="num font-medium"
              >
                {ref.label}
              </text>
            </g>
          ))}

          {series.map((s) => {
            const valid = s.points.filter((p) => p.value != null && Number.isFinite(p.value))
            if (!valid.length) return null
            const poly = valid.map((p) => `${X(p.step).toFixed(1)},${Y(p.value as number).toFixed(1)}`).join(" ")
            return (
              <g key={s.key}>
                {valid.length >= 2 && (
                  <polyline
                    points={poly}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={s.width ?? 1.8}
                    strokeOpacity={s.opacity ?? 1}
                    strokeDasharray={s.dash}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                )}
                {valid.length === 1 && (
                  <line
                    x1={L}
                    x2={W - R}
                    y1={Y(valid[0].value as number)}
                    y2={Y(valid[0].value as number)}
                    stroke={s.color}
                    strokeWidth={1}
                    strokeOpacity={0.35}
                    strokeDasharray="3 3"
                  />
                )}
                {(s.marker === "dot" || (valid.length <= 24 && s.marker !== "eval" && (s.opacity ?? 1) >= 0.7)) &&
                  valid.map((p) => (
                    <circle
                      key={p.step}
                      cx={X(p.step)}
                      cy={Y(p.value as number)}
                      r={valid.length <= 24 ? 2.4 : 1.7}
                      fill={s.color}
                      fillOpacity={s.opacity ?? 1}
                    />
                  ))}
                {s.marker === "eval" &&
                  valid.map((p) => {
                    const cx = X(p.step)
                    const cy = Y(p.value as number)
                    if (p.mode === "full_720") {
                      return (
                        <polygon
                          key={`${p.step}-full`}
                          points={`${cx},${cy - 5.5} ${cx + 5.5},${cy} ${cx},${cy + 5.5} ${cx - 5.5},${cy}`}
                          fill="var(--chart-4)"
                          stroke="#ffffff"
                          strokeWidth={1.3}
                        />
                      )
                    }
                    return (
                      <circle
                        key={`${p.step}-scr`}
                        cx={cx}
                        cy={cy}
                        r={3.5}
                        fill={s.color}
                        stroke="#ffffff"
                        strokeWidth={1.2}
                      />
                    )
                  })}
              </g>
            )
          })}

          {hoverStep != null && (
            <g pointerEvents="none">
              <line
                x1={X(hoverStep)}
                x2={X(hoverStep)}
                y1={T}
                y2={H - B}
                stroke="var(--fx-black-4)"
                strokeWidth={1}
                strokeDasharray="3 2"
              />
              {series.map((s) => {
                const pt = s.points.find((p) => p.step === hoverStep && p.value != null)
                if (!pt || pt.value == null) return null
                return (
                  <circle
                    key={s.key}
                    cx={X(pt.step)}
                    cy={Y(pt.value)}
                    r={4}
                    fill={s.color}
                    stroke="#ffffff"
                    strokeWidth={1.5}
                  />
                )
              })}
            </g>
          )}

          <rect
            x={L}
            y={T}
            width={plotW}
            height={plotH}
            fill="transparent"
            className="cursor-crosshair"
            onPointerMove={handlePointer}
            onPointerLeave={() => setHoverStep(null)}
          />
        </svg>
      </div>
    </div>
  )
}

function TogglePills<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: { id: T; label: string }[]
  value: T
  onChange: (v: T) => void
  ariaLabel: string
}) {
  return (
    <div role="tablist" aria-label={ariaLabel} className="inline-flex flex-wrap gap-1">
      {options.map((opt) => (
        <button
          key={opt.id}
          type="button"
          role="tab"
          aria-selected={opt.id === value}
          onClick={() => onChange(opt.id)}
          className={cn(
            "rounded-[5px] border px-2 py-0.5 text-[12px] transition-colors",
            opt.id === value
              ? "border-[var(--fx-black)] bg-[var(--fx-black)] text-white"
              : "border-border bg-background text-muted-foreground hover:bg-accent hover:text-foreground",
          )}
        >
          {opt.label}
        </button>
      ))}
    </div>
  )
}

function HardwareStrip({ hw, run, now, age, tr }: { hw: HardwareTelemetry | null | undefined; run: TrainRun; now: number; age: number; tr: Tr }) {
  const gpuLabel = shortGpuName(hw?.gpu_name)
  const isFlagship = hw?.host_tier === "flagship_g4"
  const left = run.eta ? run.eta - now : null
  const isRunning = run.state === "running" && !run.stale

  const stateLabel =
    run.state === "running"
      ? tr("Running", "运行中")
      : run.state === "quiet"
        ? tr("Quiet / waiting", "静默 / 等待中")
        : run.state === "done"
          ? tr("Completed", "已完成")
          : tr("Stopped", "已停止")

  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1.5 text-[12.5px] text-muted-foreground">
      <StatusBadge running={isRunning}>{stateLabel}</StatusBadge>
      {gpuLabel && (
        <Badge
          variant="outline"
          className={cn(
            "num font-normal",
            isFlagship ? "border-foreground/30 bg-[var(--surface)] text-foreground" : "text-muted-foreground",
          )}
        >
          {gpuLabel}
          {hw?.vram_total_gb != null ? ` · ${Math.round(hw.vram_total_gb)} GB` : ""}
        </Badge>
      )}
      {isRunning && hw?.gpu_util_pct != null && (
        <span className="num">
          {tr(`GPU ${Math.round(hw.gpu_util_pct)}%`, `GPU ${Math.round(hw.gpu_util_pct)}%`)}
        </span>
      )}
      {isRunning && hw?.vram_used_gb != null && (
        <span className="num">
          {hw.vram_total_gb != null
            ? tr(
                `VRAM ${hw.vram_used_gb.toFixed(1)}/${Math.round(hw.vram_total_gb)} GB`,
                `显存 ${hw.vram_used_gb.toFixed(1)}/${Math.round(hw.vram_total_gb)} GB`,
              )
            : tr(`VRAM ${hw.vram_used_gb.toFixed(1)} GB`, `显存 ${hw.vram_used_gb.toFixed(1)} GB`)}
        </span>
      )}
      {isRunning && hw?.power_w != null && (
        <span className="num">
          {Math.round(hw.power_w)} W{hw.temp_c != null ? ` · ${Math.round(hw.temp_c)}°C` : ""}
        </span>
      )}
      <span className="num text-foreground/90">
        {run.total
          ? tr(`step ${fmtStep(run.rows)} / ${fmtStep(run.total)}`, `第 ${fmtStep(run.rows)} / ${fmtStep(run.total)} 步`)
          : tr(`step ${fmtStep(run.rows)}`, `第 ${fmtStep(run.rows)} 步`)}
      </span>
      {run.t_row != null && run.t_row > 0 && (
        <span className="num">{tr(`${run.t_row.toFixed(1)} s/step`, `${run.t_row.toFixed(1)} 秒/步`)}</span>
      )}
      {isRunning && left != null && left > 0 && (
        <span className="num">{tr(`ETA ~${spanTime(left, tr)}`, `预计剩余约 ${spanTime(left, tr)}`)}</span>
      )}
      <span className="num ml-auto text-[12px]">
        {tr(`synced ${spanTime(age, tr)} ago`, `${spanTime(age, tr)}前同步`)}
      </span>
    </div>
  )
}

export type EvalExamScope = "full_720" | "screen"

function benchScoreOf(e: EvalCurvePoint): number | null {
  for (const v of [e.bench_score, e.score_0_100, e.norm_score, e.h5_score, e.score]) {
    if (v != null && Number.isFinite(v)) return v
  }
  return null
}

function safePctOf(e: EvalCurvePoint): number | null {
  const v = e.safe_pct ?? e.mean_safe_pct
  return v != null && Number.isFinite(v) ? v : null
}

export function selectExamEvalPoints(
  evalPoints: EvalCurvePoint[],
  exam: EvalExamScope,
  metric: "score" | "safe",
): EvalCurvePoint[] {
  return evalPoints.filter((e) => {
    if (e.mode !== exam) return false
    return metric === "score" ? benchScoreOf(e) != null : safePctOf(e) != null
  })
}

export function isEvalPointCurrentRefs(
  pt: EvalCurvePoint,
  benchRefs: BenchRefs | null | undefined,
): boolean {
  if (pt.refs_match_current !== true) return false
  if (pt.historical_ref_mismatch === true) return false
  const curSha = benchRefs?.refs_sha256
  const ptSha = pt.bench_refs_sha256
  if (typeof curSha === "string" && curSha.length > 0 && typeof ptSha === "string" && ptSha.length > 0) {
    return ptSha === curSha
  }
  return true
}

export function isExamCurveCurrentRefs(
  points: EvalCurvePoint[],
  run: TrainRun | null | undefined,
  benchRefs: BenchRefs | null | undefined,
): boolean {
  if (points.length === 0) {
    return run?.refs_match_current === true && run?.historical_ref_mismatch !== true
  }
  return points.every((pt) => isEvalPointCurrentRefs(pt, benchRefs))
}

export function buildExamRefLines(
  exam: EvalExamScope,
  benchRefs: BenchRefs | null | undefined,
  tr: Tr,
  refsMatchCurrent = false,
): ReferenceLine[] {
  const out: ReferenceLine[] = [
    {
      key: "ref_oracle",
      value: benchRefs?.oracle ?? 100,
      label: tr("Causal Oracle · 100", "因果 Oracle · 100"),
      color: "var(--fx-black)",
      dash: "5 3",
    },
    {
      key: "ref_hold",
      value: benchRefs?.hold ?? 0,
      label: tr("Hold · 0", "不动基准 · 0"),
      color: "var(--fx-black-4)",
      dash: "3 3",
    },
  ]
  if (!refsMatchCurrent) return out
  const mpcVal = exam === "full_720" ? benchRefs?.static_mpc_dev_full720 : benchRefs?.static_mpc_dev_screen384
  const omniVal = exam === "full_720" ? benchRefs?.omniplan_dev_full720 : benchRefs?.omniplan_dev_screen384
  if (mpcVal != null && Number.isFinite(mpcVal)) {
    out.push({
      key: "ref_static_mpc",
      value: mpcVal,
      label: tr(`Static-model MPC · ${mpcVal.toFixed(1)}`, `静态模型 MPC · ${mpcVal.toFixed(1)}`),
      color: "var(--chart-2)",
      dash: "4 3",
    })
  }
  if (omniVal != null && Number.isFinite(omniVal)) {
    out.push({
      key: "ref_omniplan",
      value: omniVal,
      label: tr(`AIO M.2.30M · ${omniVal.toFixed(1)}`, `AIO M.2.30M · ${omniVal.toFixed(1)}`),
      color: "var(--chart-3)",
      dash: "2 2",
    })
  }
  return out
}

function EvalPanel({
  evalPoints,
  trainPoints,
  run,
  benchRefs,
  tr,
}: {
  evalPoints: EvalCurvePoint[]
  trainPoints: TrainCurvePoint[]
  run: TrainRun
  benchRefs?: BenchRefs | null
  tr: Tr
}) {
  const [exam, setExam] = React.useState<EvalExamScope>("full_720")
  const [view, setView] = React.useState<"score" | "safe">("score")

  const examOptions: { id: EvalExamScope; label: string }[] = React.useMemo(
    () => [
      { id: "full_720", label: tr("720-step Full DEV", "720 拍完整卷") },
      { id: "screen", label: tr("384-step Screen", "384 拍快评") },
    ],
    [tr],
  )

  const metricOptions: { id: "score" | "safe"; label: string }[] = React.useMemo(
    () => [
      { id: "score", label: tr("Score (0–100)", "0–100 得分") },
      { id: "safe", label: tr("Safety %", "安全率") },
    ],
    [tr],
  )

  const otherExam: EvalExamScope = exam === "full_720" ? "screen" : "full_720"
  const activeExamRawPts = React.useMemo(
    () => evalPoints.filter((e) => e.mode === exam),
    [evalPoints, exam],
  )
  const activeScorePts = React.useMemo(
    () => selectExamEvalPoints(evalPoints, exam, "score"),
    [evalPoints, exam],
  )
  const activeSafePts = React.useMemo(
    () => selectExamEvalPoints(evalPoints, exam, "safe"),
    [evalPoints, exam],
  )
  const plottedPts = view === "score" ? activeScorePts : activeSafePts
  const otherMetricPts = React.useMemo(
    () => selectExamEvalPoints(evalPoints, otherExam, view),
    [evalPoints, otherExam, view],
  )

  const latestScorePt = activeScorePts.length > 0 ? activeScorePts[activeScorePts.length - 1] : null
  const latestSafePt = activeSafePts.length > 0 ? activeSafePts[activeSafePts.length - 1] : null
  const latestBenchScore = latestScorePt ? benchScoreOf(latestScorePt) : null
  const latestSafe = latestScorePt
    ? (safePctOf(latestScorePt) ?? (latestSafePt ? safePctOf(latestSafePt) : null))
    : (latestSafePt ? safePctOf(latestSafePt) : null)

  const xMaxHint = trainPoints.length > 0 ? trainPoints[trainPoints.length - 1].step : run.rows

  const refsMatchCurrent = React.useMemo(
    () => isExamCurveCurrentRefs(activeScorePts, run, benchRefs),
    [activeScorePts, run, benchRefs],
  )
  const isHistoricalCurve = activeScorePts.length > 0 && !refsMatchCurrent

  const refLines: ReferenceLine[] = React.useMemo(
    () => (view === "score" ? buildExamRefLines(exam, benchRefs, tr, refsMatchCurrent) : []),
    [view, exam, benchRefs, tr, refsMatchCurrent],
  )

  const scoreBounds: [number, number] | undefined = React.useMemo(() => {
    if (view !== "score") return [0, 100]
    const vals = activeScorePts
      .map((e) => benchScoreOf(e))
      .filter((v): v is number => v != null && Number.isFinite(v))
    const minV = vals.length > 0 ? Math.min(0, ...vals) : 0
    const maxV = vals.length > 0 ? Math.max(100, ...vals) : 100
    const lo = minV < 0 ? Math.max(-100, Math.floor((minV - 5) / 20) * 20) : 0
    const hi = maxV > 100 ? Math.ceil((maxV + 5) / 20) * 20 : 100
    return [lo, hi]
  }, [view, activeScorePts])

  const series: ChartSeries[] = React.useMemo(() => {
    if (plottedPts.length === 0) return []
    if (view === "safe") {
      return [
        {
          key: exam === "full_720" ? "safe_full" : "safe_screen",
          label: exam === "full_720" ? tr("720-step safety %", "720 拍安全率") : tr("384-step safety %", "384 拍安全率"),
          color: exam === "full_720" ? "var(--chart-4)" : "var(--chart-3)",
          width: 2.1,
          marker: "eval",
          format: (v) => `${v.toFixed(1)}%`,
          points: plottedPts.map((e) => ({ step: e.step, value: safePctOf(e), mode: exam })),
        },
      ]
    }
    return [
      {
        key: exam === "full_720" ? "bench_score_full" : "bench_score_screen",
        label: exam === "full_720" ? tr("720-step score ↑", "720 拍得分 ↑") : tr("384-step score ↑", "384 拍得分 ↑"),
        color: exam === "full_720" ? "var(--chart-4)" : "var(--chart-1)",
        width: 2.1,
        marker: "eval",
        format: (v) => v.toFixed(1),
        points: plottedPts.map((e) => ({ step: e.step, value: benchScoreOf(e), mode: exam })),
      },
    ]
  }, [plottedPts, view, exam, tr])

  const examNameEn = exam === "full_720" ? "720-step Full DEV" : "384-step Screen"
  const examNameZh = exam === "full_720" ? "720 拍完整卷" : "384 拍快评"
  const examShortEn = exam === "full_720" ? "720-step" : "384-step"
  const examShortZh = exam === "full_720" ? "720 拍" : "384 拍"
  const hasOmittedLegacyScore = view === "score" && activeExamRawPts.length > 0 && activeScorePts.length === 0

  return (
    <div className="flex flex-col justify-between rounded-[8px] border bg-background p-3">
      <div>
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h5 className="text-[13.5px] font-semibold text-foreground">
              {tr("Development validation (0–100)", "开发集验证（0–100 统一分）")}
            </h5>
            {isHistoricalCurve && (
              <Badge
                variant="outline"
                className="border-border bg-[var(--surface)] text-[11px] font-normal text-muted-foreground"
              >
                {tr("Historical benchmark", "历史基准版本")}
              </Badge>
            )}
          </div>
          <p className="text-[12px] text-muted-foreground">
            {tr(
              "0 = Hold · 100 = Causal Oracle (negative = below Hold). Internal dev suites, separate from the frozen 11-track AIOGym Bench v2.",
              "0 = 不动基准 · 100 = 因果 Oracle（负分表示弱于不动基准）。内部开发集，与冻结 11 赛道 AIOGym Bench v2 严格隔离。",
            )}
          </p>
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          <TogglePills
            options={examOptions}
            value={exam}
            onChange={setExam}
            ariaLabel={tr("Development validation exam scope", "开发集验证卷别")}
          />
          <TogglePills
            options={metricOptions}
            value={view}
            onChange={setView}
            ariaLabel={tr("Development validation metric", "开发集验证指标")}
          />
        </div>

        {view === "score" && isHistoricalCurve && (
          <p className="mt-2 rounded-[6px] border border-dashed bg-[var(--surface)] px-2.5 py-1.5 text-[11.5px] leading-relaxed text-muted-foreground">
            {tr(
              "Historical benchmark curve: recorded under an earlier validation reference revision. Current Static-model MPC and AIO M.2.30M reference lines are hidden to avoid cross-version comparison.",
              "历史基准版本曲线：记录于此前版本的开发集参考基准。为避免跨版本误比，当前版本的静态模型 MPC 与 AIO M.2.30M 参考线已隐藏。",
            )}
          </p>
        )}

        {plottedPts.length === 0 || series.length === 0 ? (
          <div className="mt-3 flex min-h-[210px] flex-col items-center justify-center rounded-[6px] border border-dashed bg-[var(--surface)] px-4 py-6 text-center">
            <p className="text-[13px] font-medium text-foreground/85">
              {hasOmittedLegacyScore
                ? tr(
                    `No exact per-unit 0–100 scores for ${examNameEn} yet`,
                    `${examNameZh}暂无精确逐台 0–100 得分`,
                  )
                : tr(
                    "Awaiting first validation checkpoint...",
                    "等待首个开发集验证检查点……",
                  )}
            </p>
            <p className="mt-1 max-w-[420px] text-[12px] text-muted-foreground">
              {hasOmittedLegacyScore
                ? tr(
                    "Earlier logs only recorded suite averages without per-unit losses and are omitted to keep baselines comparable.",
                    "较早的日志仅记录了各组均值而缺少逐台损失，为保持与基线严格可比已留空。",
                  )
                : run.rows > 0
                  ? tr(
                      `Currently at step ${fmtStep(run.rows)}; ${examNameEn} validation checkpoints will plot here automatically against its matching baselines.`,
                      `当前进度为第 ${fmtStep(run.rows)} 步；${examNameZh}验证产出后将按对应基线自动绘制于此。`,
                    )
                  : tr(
                      `${examNameEn} validation scores will plot automatically against its matching baselines as training progresses.`,
                      `${examNameZh}验证得分将随训练推进按对应基线自动绘制于此。`,
                    )}
            </p>
            {otherMetricPts.length > 0 && (
              <button
                type="button"
                onClick={() => setExam(otherExam)}
                className="mt-3 rounded-[5px] border border-border bg-background px-2.5 py-1 text-[12px] font-medium text-foreground transition-colors hover:bg-accent"
              >
                {otherExam === "screen"
                  ? tr(
                      `Switch to 384-step screen (${otherMetricPts.length} ${otherMetricPts.length === 1 ? "pt" : "pts"})`,
                      `切换到 384 拍快评（${otherMetricPts.length} 个点）`,
                    )
                  : tr(
                      `Switch to 720-step full DEV (${otherMetricPts.length} ${otherMetricPts.length === 1 ? "pt" : "pts"})`,
                      `切换到 720 拍完整卷（${otherMetricPts.length} 个点）`,
                    )}
              </button>
            )}
          </div>
        ) : (
          <div className="mt-3">
            <MiniLineChart
              series={series}
              refLines={refLines}
              height={220}
              fixedRange={scoreBounds}
              yUnit={view === "safe" ? "%" : undefined}
              xDomain={
                xMaxHint > 0
                  ? [Math.min(plottedPts[0].step, 1), Math.max(xMaxHint, plottedPts[plottedPts.length - 1].step)]
                  : undefined
              }
              tr={tr}
              ariaLabel={
                exam === "full_720"
                  ? tr("720-step Full DEV validation curve vs training step", "720 拍完整卷开发集验证曲线（按训练步数）")
                  : tr("384-step Screen validation curve vs training step", "384 拍快评开发集验证曲线（按训练步数）")
              }
            />
          </div>
        )}
      </div>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t pt-2 text-[12px] text-muted-foreground">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          {exam === "full_720" ? (
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden>
                <polygon points="6,1 11,6 6,11 1,6" fill="var(--chart-4)" />
              </svg>
              {isHistoricalCurve
                ? tr("720-step Full DEV · historical benchmark archive", "720 拍完整卷 · 历史基准归档")
                : tr("720-step Full DEV · exact per-unit baselines", "720 拍完整卷 · 对应 720 拍逐台基线")}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5">
              <svg width="10" height="10" aria-hidden>
                <circle cx="5" cy="5" r="3.5" fill="var(--chart-1)" />
              </svg>
              {isHistoricalCurve
                ? tr("384-step Screen · historical benchmark archive", "384 拍快评 · 历史基准归档")
                : tr("384-step Screen · exact per-unit baselines", "384 拍快评 · 对应 384 拍逐台基线")}
            </span>
          )}
        </div>
        {(latestBenchScore != null || latestSafe != null) && (
          <span className="num text-foreground/85">
            {latestBenchScore != null &&
              tr(`${examShortEn} score ${latestBenchScore.toFixed(1)}/100`, `${examShortZh}得分 ${latestBenchScore.toFixed(1)}/100`)}
            {latestBenchScore != null && latestSafe != null ? " · " : ""}
            {latestSafe != null &&
              (latestBenchScore != null
                ? tr(`safe ${latestSafe.toFixed(1)}%`, `安全 ${latestSafe.toFixed(1)}%`)
                : tr(`${examShortEn} safe ${latestSafe.toFixed(1)}%`, `${examShortZh}安全 ${latestSafe.toFixed(1)}%`))}
          </span>
        )}
      </div>
    </div>
  )
}

function DynamicsPanel({ trainPoints, run, tr }: { trainPoints: TrainCurvePoint[]; run: TrainRun; tr: Tr }) {
  const [optMetric, setOptMetric] = React.useState<"op" | "loss" | "kl" | "grad">("op")

  const hasAux = trainPoints.some((p) => p.aux_sign_acc != null)
  const hasTrip = trainPoints.some((p) => p.trip_rate != null)
  const hasOp = trainPoints.some((p) => p.op_ema != null || p.op_cost != null)
  const hasLoss = trainPoints.some((p) => p.loss_total != null)
  const hasKl = trainPoints.some((p) => p.kl_ema != null)
  const hasGrad = trainPoints.some((p) => p.grad_norm != null)

  const optOptions: { id: "op" | "loss" | "kl" | "grad"; label: string }[] = React.useMemo(
    () => [
      ...(hasOp ? [{ id: "op" as const, label: tr("Control cost", "控制代价") }] : []),
      ...(hasLoss ? [{ id: "loss" as const, label: tr("Training loss", "训练损失") }] : []),
      ...(hasKl ? [{ id: "kl" as const, label: tr("Policy KL", "策略 KL") }] : []),
      ...(hasGrad ? [{ id: "grad" as const, label: tr("Grad norm", "梯度范数") }] : []),
    ],
    [hasOp, hasLoss, hasKl, hasGrad, tr],
  )

  const activeOptMetric = optOptions.some((o) => o.id === optMetric)
    ? optMetric
    : (optOptions[0]?.id ?? optMetric)

  const sysidSeries: ChartSeries[] = React.useMemo(() => {
    const out: ChartSeries[] = []
    if (hasAux) {
      out.push({
        key: "aux_sign_acc",
        label: tr("Gain-sign acc", "增益方向准确率"),
        color: "var(--chart-3)",
        width: 2.0,
        marker: "dot",
        format: (v) => `${v.toFixed(1)}%`,
        points: trainPoints.map((p) => ({
          step: p.step,
          value: p.aux_sign_acc != null ? p.aux_sign_acc * 100 : null,
        })),
      })
    }
    if (hasTrip) {
      out.push({
        key: "trip_rate",
        label: tr("Trip rate", "跳停率"),
        color: "var(--chart-2)",
        width: 1.6,
        format: (v) => `${v.toFixed(1)}%`,
        points: trainPoints.map((p) => ({
          step: p.step,
          value: p.trip_rate != null ? p.trip_rate * 100 : null,
        })),
      })
    }
    return out
  }, [trainPoints, hasAux, hasTrip, tr])

  const optSeries: ChartSeries[] = React.useMemo(() => {
    if (activeOptMetric === "loss") {
      return [
        {
          key: "loss_total",
          label: tr("Training loss", "训练损失"),
          color: "var(--chart-4)",
          width: 1.9,
          format: (v) => v.toFixed(2),
          points: trainPoints.map((p) => ({ step: p.step, value: p.loss_total ?? null })),
        },
      ]
    }
    if (activeOptMetric === "kl") {
      return [
        {
          key: "kl_ema",
          label: tr("Policy KL", "策略 KL"),
          color: "var(--chart-1)",
          width: 1.9,
          format: (v) => v.toFixed(4),
          points: trainPoints.map((p) => ({ step: p.step, value: p.kl_ema ?? null })),
        },
      ]
    }
    if (activeOptMetric === "grad") {
      return [
        {
          key: "grad_norm",
          label: tr("Grad norm", "梯度范数"),
          color: "var(--chart-2)",
          width: 1.9,
          format: (v) => v.toFixed(2),
          points: trainPoints.map((p) => ({ step: p.step, value: p.grad_norm ?? null })),
        },
      ]
    }
    return [
      {
        key: "op_cost",
        label: tr("Batch cost", "单步代价"),
        color: "var(--fx-black-2)",
        width: 1.1,
        opacity: 0.45,
        marker: "dot",
        format: (v) => v.toFixed(1),
        points: trainPoints.map((p) => ({ step: p.step, value: p.op_cost ?? null })),
      },
      {
        key: "op_ema",
        label: tr("Smoothed cost (EMA)", "平滑代价 (EMA)"),
        color: "var(--chart-1)",
        width: 2.1,
        format: (v) => v.toFixed(1),
        points: trainPoints.map((p) => ({ step: p.step, value: p.op_ema ?? null })),
      },
    ]
  }, [trainPoints, activeOptMetric, tr])

  const xMin = trainPoints[0]?.step ?? 1
  const xMax = trainPoints[trainPoints.length - 1]?.step ?? 1

  return (
    <div className="flex flex-col gap-3 rounded-[8px] border bg-background p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h5 className="text-[13.5px] font-semibold text-foreground">
            {tr("Live training metrics", "实时训练指标")}
          </h5>
          <p className="text-[12px] text-muted-foreground">
            {tr(
              "Online control cost, safety, and optimizer metrics across training steps.",
              "随训练步数变化的在线控制代价、安全率与优化指标。",
            )}
          </p>
        </div>
        {optOptions.length > 1 && (
          <TogglePills
            options={optOptions}
            value={activeOptMetric}
            onChange={setOptMetric}
            ariaLabel={tr("Training optimization metric", "训练优化指标")}
          />
        )}
      </div>

      {trainPoints.length === 0 ? (
        <div className="mt-1 flex min-h-[210px] flex-col items-center justify-center rounded-[6px] border border-dashed bg-[var(--surface)] px-4 py-6 text-center">
          <p className="text-[13px] font-medium text-foreground/85">
            {run.state === "running" || run.state === "quiet"
              ? tr("Waiting for the first training step...", "等待首个训练步指标写入……")
              : tr("No step-level training metrics recorded yet.", "暂无步级训练指标记录。")}
          </p>
          <p className="mt-1 text-[12px] text-muted-foreground">
            {tr(
              "Control cost, training loss, and trip rate will plot automatically once step 1 completes.",
              "第 1 步完成后，控制代价、训练损失与跳停率将自动绘制于此。",
            )}
          </p>
        </div>
      ) : (
        <>
          {sysidSeries.length > 0 && (
            <MiniLineChart
              series={sysidSeries}
              height={112}
              fixedRange={[0, 100]}
              yUnit="%"
              xDomain={[xMin, xMax]}
              tr={tr}
              ariaLabel={tr("Gain-sign accuracy and trip rate vs training step", "增益方向准确率与跳停率（按训练步数）")}
            />
          )}

          {optSeries.length > 0 && (
            <div className={cn(sysidSeries.length > 0 && "border-t pt-2.5")}>
              <MiniLineChart
                series={optSeries}
                height={sysidSeries.length > 0 ? 112 : 210}
                xDomain={[xMin, xMax]}
                tr={tr}
                ariaLabel={tr("Training control cost and loss curve vs training step", "训练控制代价与损失曲线（按训练步数）")}
              />
            </div>
          )}
        </>
      )}
    </div>
  )
}

const MODERN_NAME_RE = /^(?:m(?:5|6(?:\.?\d+)?)[_-]|aio[-_.]?m\.?[56])/i

export function selectCurveRuns(
  runs: TrainRun[],
  labels: TrainLabel[] | undefined,
  now: number,
  labelHitFn: (name: string, labels: TrainLabel[] | undefined) => TrainLabel | undefined,
): TrainRun[] {
  const isFlagship = (r: TrainRun) =>
    r.hardware?.host_tier === "flagship_g4" || r.curves?.hardware?.host_tier === "flagship_g4"

  const isModern = (r: TrainRun) =>
    r.trainer === "m5" || r.trainer === "m5_search" || r.trainer === "m6" || MODERN_NAME_RE.test(r.name)

  const hasCurveData = (r: TrainRun) =>
    Boolean(r.curves && ((r.curves.train?.length ?? 0) > 0 || (r.curves.eval?.length ?? 0) > 0))

  const isHidden = (r: TrainRun) => {
    const hit = labelHitFn(r.name, labels)
    return Boolean(hit && hit.show === false)
  }

  const isActive = (r: TrainRun) => {
    if (r.stale) return false
    if (r.state === "running") return true
    if (r.state === "quiet") {
      return r.host != null || (r.row_at != null && now - r.row_at < 3600)
    }
    return false
  }

  // Include any active run with curves, PLUS active flagship G4 / M.5 / M.6 runs even at step 0 before first metric arrives.
  const active = runs.filter(
    (r) => !isHidden(r) && isActive(r) && (hasCurveData(r) || isFlagship(r) || isModern(r)),
  )

  if (active.length > 0) {
    return [...active].sort((a, b) => {
      const fa = isFlagship(a) ? 0 : 1
      const fb = isFlagship(b) ? 0 : 1
      if (fa !== fb) return fa - fb
      const sa = a.state === "running" ? 0 : 1
      const sb = b.state === "running" ? 0 : 1
      if (sa !== sb) return sa - sb
      return (b.started ?? b.row_at ?? 0) - (a.started ?? a.row_at ?? 0)
    })
  }

  // Fallback when no run is currently active: retain recent completed flagship G4 runs even when
  // their Colab VM was cleanly released (cached runs may carry stale: true).
  const doneFlagship = runs
    .filter((r) => !isHidden(r) && hasCurveData(r) && isFlagship(r) && r.state === "done")
    .sort((a, b) => (b.ended ?? b.row_at ?? b.started ?? 0) - (a.ended ?? a.row_at ?? a.started ?? 0))
  return doneFlagship.slice(0, 4)
}

function ColabG4HoursBadge({ quota, tr }: { quota: ColabQuota | null | undefined; tr: Tr }) {
  const hours = quota?.g4_hours_remaining
  if (hours == null || !Number.isFinite(hours) || hours < 0) return null
  const hStr = hours >= 100 ? String(Math.round(hours)) : hours.toFixed(1)
  const bal = quota?.compute_units_balance
  const rate = quota?.g4_rate_cu_per_hr
  const rateTag =
    quota?.rate_source === "live"
      ? tr("live rate", "实时速率")
      : quota?.rate_source === "cached"
        ? tr("last observed rate", "上次实测速率")
        : tr("reference rate", "参考速率")
  const staleSuffix = quota?.stale ? tr(" · cached snapshot", " · 缓存快照") : ""
  const tip =
    bal != null && Number.isFinite(bal) && rate != null && Number.isFinite(rate) && rate > 0
      ? tr(
          `Colab balance ${bal.toFixed(1)} compute units · ${rate.toFixed(2)} units/h (${rateTag})${staleSuffix}`,
          `Colab 余额 ${bal.toFixed(1)} 计算单元 · ${rate.toFixed(2)} 单元/小时（${rateTag}）${staleSuffix}`,
        )
      : tr(`Estimated remaining Colab G4 runtime${staleSuffix}`, `预计 Colab G4 剩余可用时长${staleSuffix}`)
  const isLow = hours < 12
  return (
    <Badge
      variant="outline"
      title={tip}
      className={cn(
        "num text-[12px] font-normal",
        quota?.stale
          ? "border-border text-muted-foreground"
          : isLow
            ? "border-[var(--warn)]/50 bg-[var(--warn)]/10 text-foreground"
            : "border-border bg-[var(--surface)] text-foreground/90",
      )}
    >
      {tr(`Colab G4 ~${hStr} h left`, `Colab G4 剩余约 ${hStr} 小时`)}
    </Badge>
  )
}

export function TrainStandby({
  status,
  now,
  stale,
  where,
}: {
  status: TrainStatus
  now: number
  stale: boolean
  where: string
}) {
  const { tr } = useLang()
  const age = Math.max(0, now - status.updated)
  return (
    <div className="rounded-[10px] border bg-card px-4 py-3.5" aria-live="polite">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <h4 className="text-sm font-semibold text-foreground">
            {tr("Live training curves", "实时训练曲线")}
          </h4>
          <StatusBadge running={false}>{tr("Standby", "待命中")}</StatusBadge>
          <ColabG4HoursBadge quota={status.colab_quota} tr={tr} />
        </div>
        <span className="num text-[12.5px] text-muted-foreground">
          {tr(`${where} · synced ${spanTime(age, tr)} ago`, `${where} · ${spanTime(age, tr)}前同步`)}
        </span>
      </div>
      <p className="mt-2 text-[13px] leading-relaxed text-muted-foreground">
        {stale
          ? tr(
              "Live telemetry is temporarily delayed while a training server restarts. Validation and training curves will resume automatically on the next sync.",
              "训练服务器切换期间实时状态暂时延迟，下次同步后验证与训练曲线将自动恢复显示。",
            )
          : tr(
              "No active training run is reporting right now (between scheduled runs). Validation and training curves will appear automatically once the next run logs step 1.",
              "当前暂无正在上报的训练任务（任务切换间隙）。下一轮训练写入第 1 步后，验证与训练曲线将自动绘制于此。",
            )}
      </p>
    </div>
  )
}

export function TrainCurves({
  status,
  runs,
  now,
  stale,
  displayLabel,
}: {
  status: TrainStatus
  runs: TrainRun[]
  now: number
  stale: boolean
  displayLabel: (r: TrainRun) => string
}) {
  const { tr } = useLang()
  const [selectedKey, setSelectedKey] = React.useState<string>("")

  const keyOf = (r: TrainRun) => `${r.job}/${r.name}`
  const activeRun = React.useMemo(() => {
    if (runs.length === 0) return null
    return runs.find((r) => keyOf(r) === selectedKey) ?? runs[0]
  }, [runs, selectedKey])

  if (!activeRun) return null

  const hw = activeRun.curves?.hardware ?? activeRun.hardware
  const age = Math.max(0, now - status.updated)
  const trainPts = activeRun.curves?.train ?? []
  const evalPts = activeRun.curves?.eval ?? []
  const isFlagship = hw?.host_tier === "flagship_g4"

  return (
    <div className="rounded-[10px] border bg-card px-4 py-3.5" aria-live="polite">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <h4 className="text-sm font-semibold text-foreground">
            {tr("Live training curves", "实时训练曲线")}
          </h4>
          {isFlagship && (
            <Badge variant="outline" className="border-[var(--fx-deep-green)]/40 bg-accent/70 text-[12px] font-normal text-foreground">
              {tr("Blackwell GPU", "Blackwell GPU")}
            </Badge>
          )}
          <ColabG4HoursBadge quota={status.colab_quota} tr={tr} />
        </div>
        <span className="text-[12.5px] text-muted-foreground">
          {tr("Auto-refreshes every 60 s", "每 60 秒自动刷新")}
        </span>
      </div>

      {runs.length > 1 && (
        <div
          role="tablist"
          aria-label={tr("Select training run", "选择训练任务")}
          className="no-scrollbar mt-2.5 flex gap-1.5 overflow-x-auto pb-0.5"
        >
          {runs.map((r) => {
            const k = keyOf(r)
            const selected = k === keyOf(activeRun)
            return (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => setSelectedKey(k)}
                className={cn(
                  "inline-flex shrink-0 items-center gap-1.5 rounded-md border px-2.5 py-1 text-[12.5px] transition-colors",
                  selected
                    ? "border-[var(--fx-black)] bg-[var(--fx-black)] text-white"
                    : "border-border bg-background text-muted-foreground hover:bg-accent hover:text-foreground",
                )}
              >
                <i
                  className={cn(
                    "size-1.5 shrink-0 rounded-full",
                    r.state === "running" && !r.stale
                      ? (selected ? "bg-[var(--fx-lime)]" : "bg-[var(--fx-deep-green)]")
                      : "bg-muted-foreground/50",
                  )}
                />
                <span className="max-w-[280px] truncate">{displayLabel(r)}</span>
              </button>
            )
          })}
        </div>
      )}

      <div className="mt-2.5 rounded-[8px] bg-[var(--surface)] px-3 py-2">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <p className="text-[13.5px] font-medium text-foreground">{displayLabel(activeRun)}</p>
        </div>
        <HardwareStrip hw={hw} run={activeRun} now={now} age={age} tr={tr} />
        {(stale || (activeRun.stale && activeRun.state !== "done")) && (
          <p className="mt-1.5 text-[12px] text-warn">
            {tr(
              "Live telemetry is temporarily delayed; displaying the last cached snapshot.",
              "实时状态暂时延迟，当前展示最近一次缓存的曲线快照。",
            )}
          </p>
        )}
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <EvalPanel evalPoints={evalPts} trainPoints={trainPts} run={activeRun} benchRefs={status.bench_refs} tr={tr} />
        <DynamicsPanel trainPoints={trainPts} run={activeRun} tr={tr} />
      </div>
    </div>
  )
}
