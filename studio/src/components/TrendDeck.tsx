import * as React from "react"
import { EVENT_COLORS, fmtClock, fmtNum, type Tr } from "../lib/format"
import type { StudioEvent } from "../types"

export interface TrendSeries {
  id: string
  label: string
  values: number[]
  color: string
  dashed?: boolean
  width?: number
  opacity?: number
}

export interface TrendCardProps {
  title: string
  subtitle?: string
  unit?: string
  liveValue: number | null | undefined
  liveWarn?: boolean
  liveAlarm?: boolean
  highlighted?: boolean
  nTotal: number
  dtS: number
  cursorIdx: number
  onScrub: (idx: number) => void
  onSelect?: () => void
  series: TrendSeries[]
  refLine?: number[]
  okLo?: number[]
  okHi?: number[]
  limLo?: (number | null)[]
  limHi?: (number | null)[]
  events?: StudioEvent[]
  tr: Tr
}

export function TrendCard({
  title,
  subtitle,
  unit,
  liveValue,
  liveWarn,
  liveAlarm,
  highlighted,
  nTotal,
  dtS,
  cursorIdx,
  onScrub,
  onSelect,
  series,
  refLine,
  okLo,
  okHi,
  limLo,
  limHi,
  events = [],
}: TrendCardProps) {
  const svgRef = React.useRef<SVGSVGElement | null>(null)
  const W = 400
  const H = 136
  const pad = { l: 44, r: 10, t: 10, b: 18 }
  const plotW = W - pad.l - pad.r
  const plotH = H - pad.t - pad.b
  const maxIdx = Math.max(1, nTotal - 1)

  // Compute robust y-range across series + band + nearby limits
  const allVals: number[] = []
  for (const s of series) {
    for (const v of s.values) if (Number.isFinite(v)) allVals.push(v)
  }
  if (refLine) for (const v of refLine) if (Number.isFinite(v)) allVals.push(v)
  if (okLo) for (const v of okLo) if (Number.isFinite(v)) allVals.push(v)
  if (okHi) for (const v of okHi) if (Number.isFinite(v)) allVals.push(v)

  let lo = allVals.length ? Math.min(...allVals) : 0
  let hi = allVals.length ? Math.max(...allVals) : 1
  const span0 = hi - lo || Math.abs(hi) * 0.1 || 1
  const near = (v: number | null | undefined): v is number =>
    v != null && Number.isFinite(v) && v >= lo - 0.6 * span0 && v <= hi + 0.6 * span0

  if (limLo) for (const v of limLo) if (near(v)) lo = Math.min(lo, v)
  if (limHi) for (const v of limHi) if (near(v)) hi = Math.max(hi, v)

  const span = hi - lo || 1
  lo -= span * 0.08
  hi += span * 0.08

  const X = (i: number) => pad.l + (Math.min(Math.max(i, 0), maxIdx) / maxIdx) * plotW
  const Y = (v: number) => pad.t + plotH - ((v - lo) / Math.max(hi - lo, 1e-9)) * plotH

  const pathOf = (arr: number[]) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join(" ")

  let bandPath = ""
  if (okLo && okHi && okLo.length > 0 && okLo.length === okHi.length) {
    const upper = okHi.map((v, i) => `${i === 0 ? "M" : "L"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`)
    const lower = [...okLo].reverse().map((v, j) => {
      const i = okLo.length - 1 - j
      return `L${X(i).toFixed(1)} ${Y(v).toFixed(1)}`
    })
    bandPath = `${upper.join(" ")} ${lower.join(" ")} Z`
  }

  const handlePointer = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect) return
    const xSvg = ((e.clientX - rect.left) / rect.width) * W
    const frac = (xSvg - pad.l) / plotW
    const maxAvail = Math.max(0, (series[0]?.values.length ?? 1) - 1)
    const idx = Math.round(Math.max(0, Math.min(1, frac)) * maxIdx)
    onScrub(Math.min(idx, maxAvail))
  }

  const yTicks = [lo + (hi - lo) * 0.15, (lo + hi) / 2, hi - (hi - lo) * 0.15]
  const totalSec = maxIdx * dtS
  const xTicks = [0, Math.round(maxIdx / 2), maxIdx]

  // Horizontal limit lines (using latest non-null or step segments)
  const drawLimitLine = (arr: (number | null)[] | undefined) => {
    if (!arr || arr.length === 0) return null
    const segments: string[] = []
    let active = false
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i]
      if (near(v)) {
        segments.push(`${active ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`)
        active = true
      } else {
        active = false
      }
    }
    if (!segments.length) return null
    return <path d={segments.join(" ")} fill="none" stroke="#d97b70" strokeWidth={1.1} strokeDasharray="3 3" />
  }

  return (
    <div
      onClick={onSelect}
      className={`rounded-[4px] border bg-card px-3 py-2.5 transition-colors ${
        highlighted
          ? "border-[#73b200] shadow-[inset_3px_0_0_#b2ed1d]"
          : "border-border hover:border-[#cdced0]"
      }`}
    >
      <div className="mb-1 flex items-baseline justify-between gap-2">
        <div className="min-w-0 truncate">
          <span className="num text-[13px] font-semibold text-foreground">{title}</span>
          {subtitle && <span className="ml-2 text-[12px] text-muted-foreground">{subtitle}</span>}
        </div>
        <span
          className={`num shrink-0 text-[13px] font-semibold ${
            liveAlarm ? "text-alarm" : liveWarn ? "text-warn" : "text-foreground"
          }`}
        >
          {fmtNum(liveValue)}
          {unit ? <span className="ml-0.5 text-[11px] font-normal text-muted-foreground">{unit}</span> : null}
        </span>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="block h-auto w-full cursor-crosshair select-none"
        onPointerDown={(e) => {
          handlePointer(e)
          e.currentTarget.setPointerCapture(e.pointerId)
        }}
        onPointerMove={(e) => {
          if (e.buttons & 1) handlePointer(e)
        }}
      >
        {/* Horizontal hairlines */}
        {yTicks.map((v, idx) => (
          <g key={idx}>
            <line x1={pad.l} x2={W - pad.r} y1={Y(v)} y2={Y(v)} stroke="#f0f1f3" strokeWidth={1} />
            <text x={pad.l - 5} y={Y(v) + 3.5} textAnchor="end" fontSize={10} className="num" fill="#8b9096">
              {fmtNum(v)}
            </text>
          </g>
        ))}

        {/* Allowable Band Polygon */}
        {bandPath && <path d={bandPath} fill="#f0fbd2" />}

        {/* Reference / Setpoint Line */}
        {refLine && refLine.length > 0 && (
          <path d={pathOf(refLine)} fill="none" stroke="#585c62" strokeWidth={1.1} strokeDasharray="4 3" />
        )}

        {/* Zone / Operator Limits */}
        {drawLimitLine(limLo)}
        {drawLimitLine(limHi)}

        {/* Scheduled & Operator Event Lines */}
        {events.map((ev, idx) => {
          if (ev.k > maxIdx) return null
          const xEv = X(ev.k)
          const col = EVENT_COLORS[ev.cat] || "#585c62"
          return (
            <g key={`${ev.k}-${idx}`}>
              <line x1={xEv} x2={xEv} y1={pad.t} y2={H - pad.b} stroke={col} strokeWidth={1} strokeDasharray="2 3" opacity={0.75} />
              <text x={xEv + 2} y={pad.t + 8} fontSize={9} fontWeight={600} className="num" fill={col}>
                {idx + 1}
              </text>
            </g>
          )
        })}

        {/* Data Series */}
        {series.map((s) =>
          s.values.length > 1 ? (
            <path
              key={s.id}
              d={pathOf(s.values)}
              fill="none"
              stroke={s.color}
              strokeWidth={s.width ?? 1.65}
              strokeDasharray={s.dashed ? "4 3" : undefined}
              strokeLinejoin="round"
              opacity={s.opacity ?? 1}
            />
          ) : s.values.length === 1 ? (
            <circle key={s.id} cx={X(0)} cy={Y(s.values[0])} r={2.5} fill={s.color} />
          ) : null
        )}

        {/* Active Scrub Cursor */}
        <line
          x1={X(cursorIdx)}
          x2={X(cursorIdx)}
          y1={pad.t}
          y2={H - pad.b}
          stroke="#050b14"
          strokeWidth={1}
          opacity={0.55}
        />
        {series[0]?.values[cursorIdx] != null && (
          <circle
            cx={X(cursorIdx)}
            cy={Y(series[0].values[cursorIdx])}
            r={3.2}
            fill="#b2ed1d"
            stroke="#050b14"
            strokeWidth={1.4}
          />
        )}

        {/* X Axis Ticks */}
        {xTicks.map((kTick, i) => (
          <text
            key={kTick}
            x={X(kTick)}
            y={H - 3}
            textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
            fontSize={10}
            className="num"
            fill="#8b9096"
          >
            {totalSec > 0 ? fmtClock(kTick * dtS) : `k=${kTick}`}
          </text>
        ))}
      </svg>
    </div>
  )
}
