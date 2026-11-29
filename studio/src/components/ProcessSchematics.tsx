import { fmtNum, type Tr } from "../lib/format"
import type { ActiveFault, MvInfo, RowInfo, StructInfo, TickData, XRayState } from "../types"

interface SchematicProps {
  struct: StructInfo
  tick: TickData | null
  xray?: XRayState | null
  activeFaults?: ActiveFault[]
  selectedCv: number | null
  selectedMv: number | null
  onSelectCv: (slot: number | null) => void
  onSelectMv: (slot: number | null) => void
  mode: "schematic" | "topology"
  playing?: boolean
  tr: Tr
}

function clamp01(x: number): number {
  return Math.max(0, Math.min(1, x))
}

function mvFraction(tick: TickData | null, mvs: MvInfo[], slot: number): number {
  const m = mvs[slot]
  if (!tick || !m) return 0.5
  const u = tick.u_act[slot] ?? tick.u_cmd[slot] ?? 0
  const lo = tick.u_lo[slot] ?? m.u_lo
  const hi = tick.u_hi[slot] ?? m.u_hi
  return clamp01((u - lo) / Math.max(hi - lo, 1e-6))
}

function cvDevRatio(tick: TickData | null, rows: RowInfo[], slot: number): number {
  const r = rows[slot]
  if (!tick || !r) return 0
  const y = tick.y_meas[slot] ?? 0
  const ref = tick.ref[slot] ?? tick.target[slot] ?? y
  const okLo = tick.ok_lo[slot] ?? ref - r.band
  const okHi = tick.ok_hi[slot] ?? ref + r.band
  const half = Math.max((okHi - okLo) / 2, r.band, 1e-6)
  return (y - ref) / (4 * half)
}

function findRowIdx(rows: RowInfo[], candidates: string[]): number {
  for (const name of candidates) {
    const idx = rows.findIndex((r) => r.name.toLowerCase() === name.toLowerCase())
    if (idx >= 0) return idx
  }
  for (const name of candidates) {
    const idx = rows.findIndex((r) => r.name.toLowerCase().includes(name.toLowerCase()))
    if (idx >= 0) return idx
  }
  return -1
}

function findMvIdx(mvs: MvInfo[], candidates: string[]): number {
  for (const name of candidates) {
    const idx = mvs.findIndex((m) => m.name.toLowerCase() === name.toLowerCase())
    if (idx >= 0) return idx
  }
  return -1
}

function hasFaultOnCv(faults: ActiveFault[] | undefined, slot: number): string | null {
  if (!faults) return null
  const hit = faults.find((f) => f.status === "active" && f.cv_slots.includes(slot))
  return hit ? hit.kind.toUpperCase() : null
}

function hasFaultOnMv(faults: ActiveFault[] | undefined, slot: number): string | null {
  if (!faults) return null
  const hit = faults.find((f) => f.status === "active" && f.mv_slots.includes(slot))
  return hit ? hit.kind.toUpperCase() : null
}

/** ISA-101 Horizontal Deviation Gauge block inside any SVG schematic */
function DevGauge({
  x,
  y,
  w,
  row,
  slot,
  tick,
  fault,
  selected,
  onClick,
}: {
  x: number
  y: number
  w: number
  row: RowInfo
  slot: number
  tick: TickData | null
  fault: string | null
  selected: boolean
  onClick: () => void
}) {
  const val = tick?.y_meas[slot]
  const ref = tick?.ref[slot] ?? tick?.target[slot]
  const out = tick?.outside[slot] ?? false
  const known = tick?.known[slot] ?? true
  const dev = Math.max(-1, Math.min(1, cvDevRatio(tick, [row].map(() => row), 0)))
  // Recompute accurately with slot
  const yVal = tick?.y_meas[slot] ?? 0
  const rVal = tick?.ref[slot] ?? tick?.target[slot] ?? yVal
  const okLo = tick?.ok_lo[slot] ?? rVal - row.band
  const okHi = tick?.ok_hi[slot] ?? rVal + row.band
  const half = Math.max((okHi - okLo) / 2, row.band, 1e-6)
  const normPos = Math.max(-1, Math.min(1, (yVal - rVal) / (4 * half)))
  void dev
  const px = x + w / 2 + normPos * (w / 2 - 4)
  const bandW = w / 4

  return (
    <g className={`hmi-clickable ${selected ? "selected" : ""}`} onClick={onClick}>
      <rect className="hmi-focus-ring" x={x - 8} y={y - 16} width={w + 16} height={54} rx={4} fill="transparent" stroke="transparent" />
      <text className="hmi-tag" x={x} y={y}>
        {row.name}
      </text>
      {fault && (
        <g transform={`translate(${x + 48}, ${y - 10})`}>
          <rect width={44} height={13} rx={2} fill="#fbe9e7" stroke="#b42318" strokeWidth={0.8} />
          <text x={22} y={9.5} textAnchor="middle" fontSize={8.5} fontWeight={600} fill="#b42318">
            {fault.slice(0, 6)}
          </text>
        </g>
      )}
      <text className={`hmi-val ${!known || fault ? "alarm" : out ? "warn" : ""}`} x={x + w} y={y} textAnchor="end">
        {known ? `${fmtNum(val)}${row.unit ? ` ${row.unit}` : ""}` : "BAD"}
      </text>
      {/* Rail */}
      <line x1={x} x2={x + w} y1={y + 15} y2={y + 15} stroke="#d4d7db" strokeWidth={2.5} strokeLinecap="round" />
      {row.role === "tracked" && (
        <>
          <rect x={x + w / 2 - bandW / 2} y={y + 10} width={bandW} height={10} rx={2} className="hmi-band" />
          <line x1={x + w / 2} x2={x + w / 2} y1={y + 7} y2={y + 23} stroke="#050b14" strokeWidth={1.6} />
        </>
      )}
      {/* Live pointer */}
      <path
        d="M0 -1 L-4.5 -8.5 H4.5 Z"
        transform={`translate(${px.toFixed(1)}, ${y + 14})`}
        fill={!known || fault ? "#b42318" : out ? "#b45309" : "#050b14"}
      />
      <text className="hmi-sub num" x={x} y={y + 32}>
        {row.role === "tracked" ? `SP ${fmtNum(ref)}` : row.role === "zone" ? "ZONE" : "DV"}
      </text>
      <text className="hmi-sub num" x={x + w} y={y + 32} textAnchor="end">
        {row.integrating ? "INT" : row.analyzer_period > 0 ? `AN ${row.analyzer_period}` : ""}
      </text>
    </g>
  )
}

/** ISA-101 Valve + Opening Bar block */
function ValveNode({
  cx,
  cy,
  mv,
  slot,
  tick,
  fault,
  selected,
  onClick,
  labelSide = "bottom",
}: {
  cx: number
  cy: number
  mv: MvInfo
  slot: number
  tick: TickData | null
  fault: string | null
  selected: boolean
  onClick: () => void
  labelSide?: "bottom" | "top" | "left" | "right"
}) {
  const frac = mvFraction(tick, [mv].map(() => mv), 0)
  const u = tick?.u_act[slot] ?? tick?.u_cmd[slot] ?? 0
  const lo = tick?.u_lo[slot] ?? mv.u_lo
  const hi = tick?.u_hi[slot] ?? mv.u_hi
  const f = clamp01((u - lo) / Math.max(hi - lo, 1e-6))
  void frac
  const atBoundary = f <= 0.02 || f >= 0.98
  const ly = labelSide === "top" ? cy - 22 : labelSide === "bottom" ? cy + 24 : cy + 4
  const lx = labelSide === "left" ? cx - 22 : labelSide === "right" ? cx + 22 : cx
  const anchor = labelSide === "left" ? "end" : labelSide === "right" ? "start" : "middle"

  return (
    <g className={`hmi-clickable ${selected ? "selected" : ""}`} onClick={onClick}>
      <rect className="hmi-focus-ring" x={cx - 26} y={cy - 22} width={52} height={44} rx={4} fill="transparent" stroke="transparent" />
      <polygon
        points={`${cx - 12},${cy - 8} ${cx},${cy} ${cx - 12},${cy + 8} ${cx + 12},${cy - 8} ${cx},${cy} ${cx + 12},${cy + 8}`}
        className={`hmi-valve ${fault ? "fault" : selected ? "active" : ""}`}
      />
      <line x1={cx} y1={cy} x2={cx} y2={cy - 13} stroke="#5f656d" strokeWidth={1.5} />
      <line x1={cx - 7} y1={cy - 13} x2={cx + 7} y2={cy - 13} stroke="#050b14" strokeWidth={2} strokeLinecap="round" />
      <text className="hmi-tag" x={lx} y={ly} textAnchor={anchor}>
        {mv.name}
      </text>
      <text className={`hmi-val ${fault ? "alarm" : atBoundary ? "warn" : ""}`} x={lx} y={ly + 14} textAnchor={anchor}>
        {fmtNum(u)} ({Math.round(f * 100)}%)
      </text>
      {fault && (
        <text x={cx} y={cy - 17} textAnchor="middle" fontSize={9} fontWeight={700} fill="#b42318">
          {fault}
        </text>
      )}
    </g>
  )
}

/** 1. FCCU-v1: Reactor Riser <-> Regenerator Thermal Recycle ISA-101 P&ID */
function FCCUSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"
  const iTrx = findRowIdx(struct.rows, ["Trx"])
  const iTreg = findRowIdx(struct.rows, ["Treg"])
  const iDp = findRowIdx(struct.rows, ["dP"])
  const iTcyc = findRowIdx(struct.rows, ["Tcyc"])
  const iO2 = findRowIdx(struct.rows, ["O2_pct", "O2"])
  const iFoil = findRowIdx(struct.rows, ["F_oil"])
  const mSv = findMvIdx(struct.mvs, ["u_sv"])
  const mAir = findMvIdx(struct.mvs, ["F_air"])
  const mFg = findMvIdx(struct.mvs, ["u_fg"])

  const rxAlarm = iTrx >= 0 && tick?.outside[iTrx]
  const regAlarm = (iTreg >= 0 && tick?.outside[iTreg]) || (iTcyc >= 0 && tick?.outside[iTcyc])

  return (
    <svg className="hmi-svg" viewBox="0 0 960 352" role="img" aria-label="FCCU Process Schematic">
      <defs>
        <marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
          <path d="M0 0 L7 3.5 L0 7 Z" fill="#6b7076" />
        </marker>
      </defs>

      {/* Feed Oil Inlet */}
      <path className="hmi-pipe" d="M32 256 H148 V230" markerEnd="url(#arr)" />
      <path className={flowCls} d="M32 256 H148 V230" stroke="#2a78d6" />
      <text className="hmi-sub" x={34} y={244}>
        {tr("Gas-Oil Feed", "原料油进料")}
      </text>
      {iFoil >= 0 && (
        <text className="hmi-val" x={34} y={274}>
          F_oil {fmtNum(tick?.y_meas[iFoil])} kg/s
        </text>
      )}

      {/* Cracked Vapor Overhead from Reactor */}
      <path className="hmi-pipe" d="M216 66 V34 H352" markerEnd="url(#arr)" />
      <path className={flowCls} d="M216 66 V34 H352" stroke="#585c62" />
      <text className="hmi-sub" x={232} y={25}>
        {tr("Cracked Vapor → Fractionator", "裂化油气 → 主分馏塔")}
      </text>

      {/* Spent Catalyst Line (Reactor -> Regenerator) */}
      <path className="hmi-pipe" d="M276 188 H452" markerEnd="url(#arr)" />
      <path className={flowCls} d="M276 188 H452" stroke="#eb6834" />
      <text className="hmi-sub" x={364} y={178} textAnchor="middle">
        {tr("Spent Catalyst (Coke)", "待生催化剂（积碳）")}
      </text>

      {/* Hot Regenerated Catalyst Return (Regenerator -> Riser via u_sv) */}
      <path className="hmi-pipe" d="M456 256 H204 V230" markerEnd="url(#arr)" />
      <path className={flowCls} d="M456 256 H204 V230" stroke="#b45309" />
      <text className="hmi-sub" x={364} y={232} textAnchor="middle">
        {tr("Hot Regenerated Catalyst", "高温再生剂循环")}
      </text>

      {/* Combustion Air Blower -> Bottom of Regenerator (zero collision with right gauges) */}
      <path className="hmi-pipe" d="M542 332 V252" markerEnd="url(#arr)" />
      <path className={flowCls} d="M542 332 V252" stroke="#1baf7a" />
      <text className="hmi-sub" x={520} y={322} textAnchor="end">
        {tr("Air Blower", "主风机空气")}
      </text>

      {/* Flue Gas Exhaust from Regenerator Cyclone via u_fg */}
      <path className="hmi-pipe" d="M558 66 V34 H692" markerEnd="url(#arr)" />
      <path className={flowCls} d="M558 66 V34 H692" stroke="#585c62" />
      <text className="hmi-sub" x={692} y={22} textAnchor="end">
        {tr("Flue Gas", "烟气")}
      </text>

      {/* REACTOR / RISER VESSEL */}
      <rect x={156} y={66} width={120} height={162} rx={12} className="hmi-vessel-bg" />
      <rect x={159} y={154} width={114} height={71} rx={8} fill="#ece9e2" />
      <rect x={156} y={66} width={120} height={162} rx={12} className={`hmi-vessel ${tick?.tripped ? "alarm" : rxAlarm ? "warn" : ""}`} />
      <text className="hmi-tag" x={216} y={88} textAnchor="middle">
        {tr("REACTOR RISER", "提升管反应器")}
      </text>
      <text className="hmi-sub" x={216} y={104} textAnchor="middle">
        {tr("Endothermic Cracking", "吸热裂化")}
      </text>
      {iTrx >= 0 && (
        <text className={`hmi-val ${tick?.outside[iTrx] ? "warn" : ""}`} x={216} y={136} textAnchor="middle">
          Trx {fmtNum(tick?.y_meas[iTrx])} K
        </text>
      )}
      {iTrx >= 0 && (
        <text className="hmi-sub num" x={216} y={151} textAnchor="middle">
          SP {fmtNum(tick?.ref[iTrx])} K
        </text>
      )}

      {/* REGENERATOR VESSEL */}
      <rect x={456} y={66} width={172} height={184} rx={14} className="hmi-vessel-bg" />
      <rect x={459} y={150} width={166} height={97} rx={10} fill="#f2ebe4" />
      <line x1={459} y1={150} x2={625} y2={150} stroke="#b6a99c" strokeDasharray="4 3" />
      <path d="M532 76 H588 L572 116 H548 Z" fill="#f5f5f5" stroke="#6b7076" strokeWidth={1.3} />
      <rect x={456} y={66} width={172} height={184} rx={14} className={`hmi-vessel ${tick?.tripped ? "alarm" : regAlarm ? "warn" : ""}`} />
      <text className="hmi-tag" x={542} y={140} textAnchor="middle">
        {tr("REGENERATOR BED", "再生器密相床")}
      </text>
      {iTreg >= 0 && (
        <text className={`hmi-val ${tick?.outside[iTreg] ? "warn" : ""}`} x={542} y={180} textAnchor="middle">
          Treg {fmtNum(tick?.y_meas[iTreg])} K
        </text>
      )}
      {iTcyc >= 0 && (
        <text className={`hmi-val ${tick?.outside[iTcyc] ? "alarm" : ""}`} x={542} y={204} textAnchor="middle">
          Tcyc {fmtNum(tick?.y_meas[iTcyc])} K
        </text>
      )}
      {iO2 >= 0 && (
        <text className="hmi-sub num" x={542} y={224} textAnchor="middle">
          O2 {fmtNum(tick?.y_meas[iO2])}%
        </text>
      )}

      {/* Differential Pressure Bridge */}
      {iDp >= 0 && (
        <g
          className={`hmi-clickable ${selectedCv === iDp ? "selected" : ""}`}
          onClick={() => onSelectCv(selectedCv === iDp ? null : iDp)}
        >
          <rect x={312} y={90} width={104} height={46} rx={4} fill="#ffffff" stroke={tick?.outside[iDp] ? "#b45309" : "#d4d7db"} strokeWidth={1.4} />
          <text className="hmi-sub" x={364} y={106} textAnchor="middle">
            ΔP (Reg − Rx)
          </text>
          <text className={`hmi-val ${tick?.outside[iDp] ? "warn" : ""}`} x={364} y={126} textAnchor="middle">
            {fmtNum(tick?.y_meas[iDp])} kPa
          </text>
        </g>
      )}

      {/* Valves (Generous spacing, zero overlaps) */}
      {mSv >= 0 && (
        <ValveNode
          cx={342}
          cy={256}
          mv={struct.mvs[mSv]}
          slot={mSv}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, mSv)}
          selected={selectedMv === mSv}
          onClick={() => onSelectMv(selectedMv === mSv ? null : mSv)}
        />
      )}
      {mAir >= 0 && (
        <ValveNode
          cx={542}
          cy={296}
          mv={struct.mvs[mAir]}
          slot={mAir}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, mAir)}
          selected={selectedMv === mAir}
          onClick={() => onSelectMv(selectedMv === mAir ? null : mAir)}
          labelSide="right"
        />
      )}
      {mFg >= 0 && (
        <ValveNode
          cx={632}
          cy={34}
          mv={struct.mvs[mFg]}
          slot={mFg}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, mFg)}
          selected={selectedMv === mFg}
          onClick={() => onSelectMv(selectedMv === mFg ? null : mFg)}
        />
      )}

      {/* Right-hand ISA-101 Tracked Deviation Gauges (Dedicated clean telemetry column) */}
      <rect x={722} y={30} width={220} height={292} rx={6} fill="#ffffff" fillOpacity={0.94} stroke="#e6e6e6" />
      <text className="hmi-sub" x={736} y={50} fontWeight={600} letterSpacing="0.05em">
        {tr("KEY PROCESS OUTPUTS", "核心被控指标")}
      </text>
      <g>
        {struct.rows.slice(0, 4).map((row, idx) => (
          <DevGauge
            key={row.slot}
            x={736}
            y={82 + idx * 60}
            w={190}
            row={row}
            slot={row.slot}
            tick={tick}
            fault={hasFaultOnCv(activeFaults, row.slot)}
            selected={selectedCv === row.slot}
            onClick={() => onSelectCv(selectedCv === row.slot ? null : row.slot)}
          />
        ))}
      </g>

      {/* Safety Trip Interlock Banner */}
      {tick?.tripped && (
        <g transform="translate(220, 310)">
          <rect width={280} height={28} rx={4} fill="#fbe9e7" stroke="#b42318" strokeWidth={1.6} />
          <text x={140} y={18} textAnchor="middle" fontSize={12} fontWeight={700} fill="#b42318">
            {tr("SAFETY INTERLOCK TRIPPED", "安全联锁触发跳车")}
          </text>
        </g>
      )}
    </svg>
  )
}

/** 2. QTank-v1 / InteractingTanks-v1: Animated 4-Vessel Hydraulic Process */
function QTankSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"

  // Map first 4 CVs to T1(bottom-left), T2(bottom-right), T3(top-left), T4(top-right)
  const tanks = [
    { id: "T3", slot: Math.min(2, struct.rows.length - 1), x: 295, y: 44, w: 120, h: 96, upper: true },
    { id: "T4", slot: Math.min(3, struct.rows.length - 1), x: 525, y: 44, w: 120, h: 96, upper: true },
    { id: "T1", slot: 0, x: 290, y: 174, w: 130, h: 100, upper: false },
    { id: "T2", slot: Math.min(1, struct.rows.length - 1), x: 520, y: 174, w: 130, h: 100, upper: false },
  ]

  const normLevel = (slot: number) => {
    const val = tick?.y_meas[slot] ?? 0
    const r = struct.rows[slot]
    if (struct.units === "normalized") return clamp01(0.5 + val * 0.08)
    const ref = tick?.ref[slot] ?? tick?.target[slot] ?? val
    const maxH = Math.max(20, ref * 2.1, val * 1.25, (r?.band ?? 1) * 12)
    return clamp01(val / maxH)
  }

  return (
    <svg className="hmi-svg" viewBox="0 0 920 340" role="img" aria-label="Quadruple Tank Process Schematic">
      {/* Piping */}
      <path className="hmi-pipe" d="M135 280 H210 V224 H290" />
      <path className={flowCls} d="M135 280 H210 V224 H290" stroke="#2a78d6" />
      <path className="hmi-pipe" d="M210 224 V24 H585 V44" />
      <path className={flowCls} d="M210 224 V24 H585 V44" stroke="#2a78d6" />

      <path className="hmi-pipe" d="M785 280 H720 V224 H650" />
      <path className={flowCls} d="M785 280 H720 V224 H650" stroke="#7a5aa6" />
      <path className="hmi-pipe" d="M720 224 V14 H355 V44" />
      <path className={flowCls} d="M720 224 V14 H355 V44" stroke="#7a5aa6" />

      {/* Gravity drains */}
      <path className="hmi-pipe" d="M355 140 V174" />
      <path className={flowCls} d="M355 140 V174" stroke="#7f92a3" />
      <path className="hmi-pipe" d="M585 140 V174" />
      <path className={flowCls} d="M585 140 V174" stroke="#7f92a3" />
      <path className="hmi-pipe" d="M355 274 V312" />
      <path className="hmi-pipe" d="M585 274 V312" />

      {/* Common Reservoir */}
      <path d="M110 304 V328 H810 V304" fill="#f5f5f5" stroke="#b6bac0" strokeWidth={1.5} />
      <text className="hmi-sub" x={460} y={321} textAnchor="middle">
        {tr("COMMON RESERVOIR", "公共储水池")}
      </text>

      {/* Four Vessels */}
      {tanks.map((t) => {
        const row = struct.rows[t.slot]
        if (!row) return null
        const f = normLevel(t.slot)
        const liqH = Math.max(4, f * (t.h - 6))
        const liqY = t.y + t.h - 3 - liqH
        const out = tick?.outside[t.slot] ?? false
        const fault = hasFaultOnCv(activeFaults, t.slot)
        const selected = selectedCv === t.slot
        const refF =
          struct.units === "normalized"
            ? 0.5
            : clamp01((tick?.ref[t.slot] ?? tick?.target[t.slot] ?? 0) / Math.max(20, (tick?.ref[t.slot] ?? 10) * 2.1))
        const spY = t.y + t.h - 3 - refF * (t.h - 6)

        return (
          <g
            key={t.id}
            className={`hmi-clickable ${selected ? "selected" : ""}`}
            onClick={() => onSelectCv(selected ? null : t.slot)}
          >
            <rect className="hmi-focus-ring" x={t.x - 5} y={t.y - 5} width={t.w + 10} height={t.h + 10} rx={8} fill="transparent" stroke="transparent" />
            <rect x={t.x} y={t.y} width={t.w} height={t.h} rx={7} className="hmi-vessel-bg" />
            <rect x={t.x + 2} y={liqY} width={t.w - 4} height={liqH} rx={4} className="hmi-liquid" />
            <line x1={t.x + 2} x2={t.x + t.w - 2} y1={liqY} y2={liqY} className="hmi-surface" />
            {row.role === "tracked" && (
              <>
                <rect x={t.x + 2} y={Math.max(t.y + 3, spY - 7)} width={t.w - 4} height={14} className="hmi-band" />
                <line x1={t.x + 2} x2={t.x + t.w - 2} y1={spY} y2={spY} className="hmi-sp" />
              </>
            )}
            <rect x={t.x} y={t.y} width={t.w} height={t.h} rx={7} className={`hmi-vessel ${fault ? "alarm" : out ? "warn" : ""}`} />
            <text className="hmi-tag" x={t.x + 10} y={t.y + 18}>
              {t.id}
            </text>
            <text className="hmi-sub" x={t.x + t.w - 10} y={t.y + 18} textAnchor="end">
              {row.name}
            </text>
            <rect
              x={t.x + 16}
              y={t.y + t.h / 2 - 9}
              width={t.w - 32}
              height={row.role === "tracked" ? 36 : 22}
              rx={4}
              fill="#ffffff"
              fillOpacity={0.93}
              stroke="#e6e6e6"
              strokeWidth={0.8}
            />
            <text className={`hmi-val ${fault ? "alarm" : out ? "warn" : ""}`} x={t.x + t.w / 2} y={t.y + t.h / 2 + 6} textAnchor="middle">
              {fmtNum(tick?.y_meas[t.slot])} {row.unit}
            </text>
            {row.role === "tracked" && (
              <text className="hmi-sub num" x={t.x + t.w / 2} y={t.y + t.h / 2 + 21} textAnchor="middle">
                SP {fmtNum(tick?.ref[t.slot])}
              </text>
            )}
          </g>
        )
      })}

      {/* Pumps */}
      {struct.mvs.slice(0, 2).map((mv, idx) => {
        const cx = idx === 0 ? 135 : 785
        const cy = 280
        const fault = hasFaultOnMv(activeFaults, idx)
        const selected = selectedMv === idx
        const u = tick?.u_act[idx] ?? 0
        const lo = tick?.u_lo[idx] ?? mv.u_lo
        const hi = tick?.u_hi[idx] ?? mv.u_hi
        const f = clamp01((u - lo) / Math.max(hi - lo, 1e-6))
        return (
          <g
            key={mv.slot}
            className={`hmi-clickable ${selected ? "selected" : ""}`}
            onClick={() => onSelectMv(selected ? null : idx)}
          >
            <rect className="hmi-focus-ring" x={cx - 60} y={cy - 52} width={120} height={82} rx={6} fill="transparent" stroke="transparent" />
            <circle cx={cx} cy={cy} r={20} fill="#f5f5f5" stroke={fault ? "#b42318" : selected ? "#73b200" : "#050b14"} strokeWidth={1.8} />
            <path d={`M${cx} ${cy} l0 -12 M${cx} ${cy} l10.5 6 M${cx} ${cy} l-10.5 6`} stroke="#050b14" strokeWidth={2} strokeLinecap="round" />
            <rect x={cx - 56} y={cy - 58} width={112} height={32} rx={4} fill="#ffffff" fillOpacity={0.94} stroke="#e6e6e6" strokeWidth={0.8} />
            <text className="hmi-tag" x={cx} y={cy - 44} textAnchor="middle">
              P{idx + 1} · {mv.name}
            </text>
            <text className="hmi-val" x={cx} y={cy - 30} textAnchor="middle">
              {fmtNum(u)} ({Math.round(f * 100)}%)
            </text>
          </g>
        )
      })}
    </svg>
  )
}

/** 3. PH-v1: Neutralization CSTR + Live Steep Sigmoid Titration Curve */
function PHSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"
  const iPh = findRowIdx(struct.rows, ["pH"]) >= 0 ? findRowIdx(struct.rows, ["pH"]) : 0
  const iH = struct.rows.length > 1 ? 1 : -1
  const phVal = tick?.y_meas[iPh] ?? 7.0
  const phRef = tick?.ref[iPh] ?? 7.0
  // S-curve coordinates in right mini-panel (x: 600..860, y: 65..265)
  const curvePts = Array.from({ length: 41 }, (_, i) => {
    const t = -1 + (2 * i) / 40
    const s = 7 + 5.2 * Math.tanh(t * 3.1)
    const x = 620 + ((t + 1) / 2) * 230
    const y = 260 - ((s - 1.5) / 11.5) * 190
    return `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`
  }).join(" ")

  const phNorm = struct.units === "physical" ? Math.max(2, Math.min(12, phVal)) : Math.max(2, Math.min(12, 7 + phVal * 0.6))
  const tOp = Math.atanh(Math.max(-0.97, Math.min(0.97, (phNorm - 7) / 5.2))) / 3.1
  const opX = 620 + ((tOp + 1) / 2) * 230
  const opY = 260 - ((phNorm - 1.5) / 11.5) * 190

  return (
    <svg className="hmi-svg" viewBox="0 0 920 340" role="img" aria-label="pH Neutralization Schematic">
      {/* Acid, Buffer, Base streams (Clean vertical breathing room above valve stems) */}
      <path className="hmi-pipe" d="M36 86 H244 V132" />
      <path className={flowCls} d="M36 86 H244 V132" stroke="#eb6834" />
      <text className="hmi-sub" x={38} y={62}>
        {tr("Acid Stream (HNO₃)", "强酸进料")}
      </text>

      <path className="hmi-pipe" d="M36 164 H194 V132 H286 V132" strokeDasharray="5 4" />
      <text className="hmi-sub" x={38} y={154}>
        {tr("Buffer (NaHCO₃)", "缓冲液扰动")}
      </text>

      <path className="hmi-pipe" d="M36 244 H178 V108 H332 V132" />
      <path className={flowCls} d="M36 244 H178 V108 H332 V132" stroke="#2a78d6" />
      <text className="hmi-sub" x={38} y={220}>
        {tr("Base Titration (NaOH)", "强碱滴定流")}
      </text>

      {/* Outlet */}
      <path className="hmi-pipe" d="M385 256 H540" />
      <path className={flowCls} d="M385 256 H540" stroke="#1baf7a" />

      {/* Neutralization Vessel */}
      <rect x={215} y={132} width={170} height={154} rx={12} className="hmi-vessel-bg" />
      <rect x={218} y={185} width={164} height={98} rx={9} className="hmi-liquid" />
      <line x1={218} x2={382} y1={185} y2={185} className="hmi-surface" />
      {/* Agitator */}
      <line x1={300} y1={115} x2={300} y2={252} stroke="#5f656d" strokeWidth={1.8} />
      <line x1={266} y1={252} x2={334} y2={252} stroke="#050b14" strokeWidth={3} strokeLinecap="round" />
      <rect x={215} y={132} width={170} height={154} rx={12} className={`hmi-vessel ${tick?.outside[iPh] ? "warn" : ""}`} />
      <text className="hmi-tag" x={300} y={154} textAnchor="middle">
        {tr("NEUTRALIZATION DAE", "pH 中和釜 (DAE)")}
      </text>
      {/* Floating readout pill clears vertical agitator shaft cleanly */}
      <rect x={244} y={194} width={112} height={38} rx={4} fill="#ffffff" fillOpacity={0.95} stroke="#e6e6e6" strokeWidth={0.9} />
      <text className={`hmi-val ${tick?.outside[iPh] ? "warn" : ""}`} x={300} y={211} textAnchor="middle">
        pH {fmtNum(phVal)}
      </text>
      <text className="hmi-sub num" x={300} y={226} textAnchor="middle">
        SP {fmtNum(phRef)}
      </text>
      {iH >= 0 && (
        <text className="hmi-sub num" x={300} y={276} textAnchor="middle">
          {struct.rows[iH].name} {fmtNum(tick?.y_meas[iH])} {struct.rows[iH].unit}
        </text>
      )}

      {/* Valves */}
      {struct.mvs.slice(0, 2).map((mv, idx) => (
        <ValveNode
          key={mv.slot}
          cx={126}
          cy={idx === 0 ? 244 : 86}
          mv={mv}
          slot={idx}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, idx)}
          selected={selectedMv === idx}
          onClick={() => onSelectMv(selectedMv === idx ? null : idx)}
        />
      ))}

      {/* Titration S-Curve Panel */}
      <rect x={582} y={42} width={302} height={252} rx={6} fill="#f9f9f9" stroke="#e6e6e6" />
      <text className="hmi-tag" x={600} y={64}>
        {tr("Titration Sigmoid Gain", "陡峭滴定非线性曲线")}
      </text>
      <text className="hmi-sub" x={868} y={64} textAnchor="end">
        30× d(pH)/dq
      </text>
      <line x1={620} y1={260} x2={855} y2={260} stroke="#cdced0" />
      <line x1={620} y1={75} x2={620} y2={260} stroke="#cdced0" />
      {/* Neutral pH=7 reference */}
      <line x1={620} y1={169} x2={855} y2={169} stroke="#ddf59c" strokeWidth={12} opacity={0.7} />
      <line x1={620} y1={169} x2={855} y2={169} stroke="#585c62" strokeDasharray="3 3" />
      <path d={curvePts} fill="none" stroke="#050b14" strokeWidth={2} />
      <circle cx={opX} cy={opY} r={6} fill="#b2ed1d" stroke="#050b14" strokeWidth={2} />
      <text className="hmi-sub num" x={614} y={173} textAnchor="end">
        7
      </text>
      <text className="hmi-sub num" x={614} y={84} textAnchor="end">
        12
      </text>
      <text className="hmi-sub num" x={614} y={258} textAnchor="end">
        2
      </text>
      <text className="hmi-sub" x={738} y={280} textAnchor="middle">
        {tr("Base / Acid Balance", "碱/酸滴定比")}
      </text>

      {/* Clickable pH Gauge */}
      <DevGauge
        x={414}
        y={104}
        w={146}
        row={struct.rows[iPh]}
        slot={iPh}
        tick={tick}
        fault={hasFaultOnCv(activeFaults, iPh)}
        selected={selectedCv === iPh}
        onClick={() => onSelectCv(selectedCv === iPh ? null : iPh)}
      />
    </svg>
  )
}

/** 4. DCChiller-v1: Data Center Direct-to-Chip CDU & Free-Cooling Economizer */
function DCChillerSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"
  const mEcon = struct.mvs.length >= 2 ? 1 : 0
  const econF = mvFraction(tick, struct.mvs, mEcon)
  const parked = econF <= 0.03 || econF >= 0.97

  return (
    <svg className="hmi-svg" viewBox="0 0 920 340" role="img" aria-label="Data Center Cooling Schematic">
      {/* Main Coolant Loop */}
      <path className="hmi-pipe" d="M240 120 H440" />
      <path className={flowCls} d="M240 120 H440" stroke="#eb6834" />
      <path className="hmi-pipe" d="M560 120 H660 V228 H560" />
      <path className={flowCls} d="M560 120 H660 V228 H560" stroke="#2a78d6" />
      <path className="hmi-pipe" d="M440 228 H240" />
      <path className={flowCls} d="M440 228 H240" stroke="#2a78d6" />

      {/* Server Rack Block */}
      <rect x={54} y={74} width={186} height={198} rx={8} className="hmi-vessel-bg" />
      <rect x={54} y={74} width={186} height={198} rx={8} className={`hmi-vessel ${tick?.tripped ? "alarm" : tick?.outside[0] ? "warn" : ""}`} />
      <text className="hmi-tag" x={147} y={102} textAnchor="middle">
        {tr("AI COMPUTE RACKS", "液冷计算集群")}
      </text>
      <text className="hmi-sub" x={147} y={120} textAnchor="middle">
        {tr("Direct-to-Chip Cold Plates", "芯片直冷微通道")}
      </text>
      {[0, 1, 2, 3].map((r) => (
        <rect key={r} x={74} y={138 + r * 26} width={146} height={18} rx={3} fill="#f5f5f5" stroke="#d4d7db" />
      ))}
      <text className="hmi-val" x={147} y={258} textAnchor="middle">
        {struct.rows[0]?.name} {fmtNum(tick?.y_meas[0])} {struct.rows[0]?.unit}
      </text>

      {/* Free-Cooling Economizer Box */}
      <rect x={440} y={82} width={120} height={76} rx={6} fill={parked ? "#f0fbd2" : "#ffffff"} stroke={parked ? "#73b200" : "#5f656d"} strokeWidth={1.6} />
      <text className="hmi-tag" x={500} y={110} textAnchor="middle">
        {tr("ECONOMIZER", "自然冷旁通")}
      </text>
      <text className="hmi-sub num" x={500} y={130} textAnchor="middle">
        {parked ? tr("BOUNDARY PARKED", "边界驻停") : `${Math.round(econF * 100)}% OPEN`}
      </text>

      {/* Chiller Compressor Box */}
      <rect x={440} y={190} width={120} height={76} rx={6} className="hmi-vessel-bg" />
      <rect x={440} y={190} width={120} height={76} rx={6} className="hmi-vessel" />
      <text className="hmi-tag" x={500} y={218} textAnchor="middle">
        {tr("CHILLER (COP)", "冷水机组")}
      </text>
      <text className="hmi-sub" x={500} y={238} textAnchor="middle">
        Gordon-Ng
      </text>

      {/* Valves / Actuators */}
      {struct.mvs.slice(0, 3).map((mv, idx) => (
        <ValveNode
          key={mv.slot}
          cx={340}
          cy={idx === 0 ? 228 : idx === 1 ? 120 : 284}
          mv={mv}
          slot={idx}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, idx)}
          selected={selectedMv === idx}
          onClick={() => onSelectMv(selectedMv === idx ? null : idx)}
        />
      ))}

      {/* Right Gauges */}
      {struct.rows.slice(0, 4).map((row, idx) => (
        <DevGauge
          key={row.slot}
          x={700}
          y={68 + idx * 64}
          w={194}
          row={row}
          slot={row.slot}
          tick={tick}
          fault={hasFaultOnCv(activeFaults, row.slot)}
          selected={selectedCv === row.slot}
          onClick={() => onSelectCv(selectedCv === row.slot ? null : row.slot)}
        />
      ))}
    </svg>
  )
}

/** 5. PEMElectrolyzer-v1: Anode / Proton Membrane / Cathode Stack */
function PEMSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"
  return (
    <svg className="hmi-svg" viewBox="0 0 920 340" role="img" aria-label="PEM Electrolyzer Schematic">
      <path className="hmi-pipe" d="M62 190 H218" />
      <path className={flowCls} d="M62 190 H218" stroke="#2a78d6" />
      <text className="hmi-sub" x={64} y={178}>
        {tr("DI Water Feed", "去离子水")}
      </text>
      <path className="hmi-pipe" d="M295 86 V42 H440" />
      <path className={flowCls} d="M295 86 V42 H440" stroke="#1baf7a" />
      <text className="hmi-sub" x={312} y={36}>
        O₂
      </text>
      <path className="hmi-pipe" d="M445 86 V42 H600" />
      <path className={flowCls} d="M445 86 V42 H600" stroke="#eb6834" />
      <text className="hmi-sub" x={464} y={36}>
        H₂ → {tr("Storage", "高压储氢")}
      </text>

      {/* Electrolyzer Stack */}
      <rect x={218} y={86} width={300} height={176} rx={10} className="hmi-vessel-bg" />
      {/* Anode half */}
      <rect x={222} y={90} width={138} height={168} rx={6} fill="#edf4f7" />
      {/* Cathode half */}
      <rect x={376} y={90} width={138} height={168} rx={6} fill="#f7f2ec" />
      {/* Nafion Membrane */}
      <rect x={360} y={90} width={16} height={168} fill="#b2ed1d" opacity={0.45} stroke="#73b200" strokeWidth={1.2} />
      <rect x={218} y={86} width={300} height={176} rx={10} className={`hmi-vessel ${tick?.tripped ? "alarm" : ""}`} />
      <text className="hmi-tag" x={290} y={118} textAnchor="middle">
        {tr("ANODE (+)", "阳极 O₂")}
      </text>
      <text className="hmi-tag" x={445} y={118} textAnchor="middle">
        {tr("CATHODE (−)", "阴极 H₂")}
      </text>
      <text className="hmi-sub" x={368} y={178} textAnchor="middle" transform="rotate(-90 368 178)">
        NAFION PEM
      </text>

      {/* Bottom MVs */}
      {struct.mvs.slice(0, 4).map((mv, idx) => (
        <ValveNode
          key={mv.slot}
          cx={165 + idx * 145}
          cy={294}
          mv={mv}
          slot={idx}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, idx)}
          selected={selectedMv === idx}
          onClick={() => onSelectMv(selectedMv === idx ? null : idx)}
        />
      ))}

      {/* Right Gauges */}
      {struct.rows.slice(0, 4).map((row, idx) => (
        <DevGauge
          key={row.slot}
          x={680}
          y={64 + idx * 64}
          w={214}
          row={row}
          slot={row.slot}
          tick={tick}
          fault={hasFaultOnCv(activeFaults, row.slot)}
          selected={selectedCv === row.slot}
          onClick={() => onSelectCv(selectedCv === row.slot ? null : row.slot)}
        />
      ))}
    </svg>
  )
}

/** 6. ExCSTR / HeatRxn / VDV: Exothermic Jacketed CSTR */
function CSTRSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"
  return (
    <svg className="hmi-svg" viewBox="0 0 920 340" role="img" aria-label="Exothermic CSTR Schematic">
      <path className="hmi-pipe" d="M58 112 H274 V134" />
      <path className={flowCls} d="M58 112 H274 V134" stroke="#2a78d6" />
      <text className="hmi-sub" x={64} y={100}>
        {tr("Reactant Feed", "反应物进料")}
      </text>

      <path className="hmi-pipe" d="M402 252 H550" />
      <path className={flowCls} d="M402 252 H550" stroke="#1baf7a" />
      <text className="hmi-sub" x={450} y={242}>
        {tr("Product Effluent", "产物出料")}
      </text>

      {/* Cooling Jacket */}
      <path d="M214 156 V278 Q214 294 232 294 H406 Q424 294 424 278 V156" fill="none" stroke="#9cb7cc" strokeWidth={8} strokeLinecap="round" />
      {/* Reactor Vessel */}
      <rect x={232} y={126} width={174} height={154} rx={14} className="hmi-vessel-bg" />
      <rect x={235} y={176} width={168} height={101} rx={10} fill="#f1eae2" />
      <line x1={319} y1={102} x2={319} y2={244} stroke="#5f656d" strokeWidth={1.8} />
      <line x1={282} y1={244} x2={356} y2={244} stroke="#050b14" strokeWidth={3} strokeLinecap="round" />
      <rect x={232} y={126} width={174} height={154} rx={14} className={`hmi-vessel ${tick?.tripped ? "alarm" : tick?.outside[0] ? "warn" : ""}`} />
      <text className="hmi-tag" x={319} y={152} textAnchor="middle">
        {struct.plant_id.toUpperCase()} REACTOR
      </text>
      <text className={`hmi-val ${tick?.outside[0] ? "warn" : ""}`} x={319} y={208} textAnchor="middle">
        {struct.rows[0]?.name} {fmtNum(tick?.y_meas[0])} {struct.rows[0]?.unit}
      </text>
      {struct.rows[1] && (
        <text className="hmi-sub num" x={319} y={226} textAnchor="middle">
          {struct.rows[1].name} {fmtNum(tick?.y_meas[1])} {struct.rows[1].unit}
        </text>
      )}

      {/* Valves */}
      {struct.mvs.slice(0, 3).map((mv, idx) => (
        <ValveNode
          key={mv.slot}
          cx={128}
          cy={112 + idx * 82}
          mv={mv}
          slot={idx}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, idx)}
          selected={selectedMv === idx}
          onClick={() => onSelectMv(selectedMv === idx ? null : idx)}
        />
      ))}

      {/* Right Gauges */}
      {struct.rows.slice(0, 4).map((row, idx) => (
        <DevGauge
          key={row.slot}
          x={640}
          y={64 + idx * 64}
          w={248}
          row={row}
          slot={row.slot}
          tick={tick}
          fault={hasFaultOnCv(activeFaults, row.slot)}
          selected={selectedCv === row.slot}
          onClick={() => onSelectCv(selectedCv === row.slot ? null : row.slot)}
        />
      ))}
    </svg>
  )
}

/** 7. Distillation Columns (ColumnA / BTColumn / Methanol / Debutanizer / MultiDelayCol) */
function ColumnSchematic(p: SchematicProps) {
  const { struct, tick, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const flowCls = playing ? "hmi-flow hmi-flow-anim" : "hmi-flow"
  return (
    <svg className="hmi-svg" viewBox="0 0 920 340" role="img" aria-label="Distillation Column Schematic">
      {/* Feed */}
      <path className="hmi-pipe" d="M62 178 H292" />
      <path className={flowCls} d="M62 178 H292" stroke="#585c62" />
      <text className="hmi-sub" x={66} y={168}>
        {tr("Feed Tray", "进料")}
      </text>
      {/* Overhead vapor -> condenser -> reflux + distillate */}
      <path className="hmi-pipe" d="M332 48 V26 H468 V64" />
      <path className={flowCls} d="M332 48 V26 H468 V64" stroke="#2a78d6" />
      <path className="hmi-pipe" d="M468 96 V112 H372" />
      <path className={flowCls} d="M468 96 V112 H372" stroke="#2a78d6" />
      <path className="hmi-pipe" d="M468 96 H564" />
      <text className="hmi-sub" x={516} y={88}>
        {tr("Distillate", "塔顶采出")}
      </text>

      {/* Bottoms & Reboiler */}
      <path className="hmi-pipe" d="M332 292 V314 H468 V284" />
      <path className="hmi-pipe" d="M468 252 V240 H372" />
      <path className={flowCls} d="M468 252 V240 H372" stroke="#eb6834" />
      <path className="hmi-pipe" d="M468 314 H564" />
      <text className="hmi-sub" x={516} y={306}>
        {tr("Bottoms", "塔底釜液")}
      </text>

      {/* Column Shell */}
      <rect x={292} y={48} width={80} height={244} rx={24} className="hmi-vessel-bg" />
      {Array.from({ length: 11 }, (_, i) => (
        <line key={i} x1={300} x2={364} y1={78 + i * 18} y2={78 + i * 18} stroke="#d4d7db" strokeWidth={1.2} />
      ))}
      <rect x={292} y={48} width={80} height={244} rx={24} className={`hmi-vessel ${tick?.tripped ? "alarm" : ""}`} />
      <text className="hmi-tag" x={332} y={175} textAnchor="middle">
        {struct.plant_id.toUpperCase()}
      </text>

      {/* Condenser & Reboiler circles */}
      <circle cx={468} cy={80} r={16} fill="#ffffff" stroke="#5f656d" strokeWidth={1.6} />
      <text className="hmi-sub" x={468} y={84} textAnchor="middle">
        C
      </text>
      <circle cx={468} cy={268} r={16} fill="#ffffff" stroke="#5f656d" strokeWidth={1.6} />
      <text className="hmi-sub" x={468} y={272} textAnchor="middle">
        R
      </text>

      {/* MVs */}
      {struct.mvs.slice(0, 3).map((mv, idx) => (
        <ValveNode
          key={mv.slot}
          cx={170}
          cy={idx === 0 ? 84 : idx === 1 ? 268 : 178}
          mv={mv}
          slot={idx}
          tick={tick}
          fault={hasFaultOnMv(activeFaults, idx)}
          selected={selectedMv === idx}
          onClick={() => onSelectMv(selectedMv === idx ? null : idx)}
        />
      ))}

      {/* Gauges */}
      {struct.rows.slice(0, 4).map((row, idx) => (
        <DevGauge
          key={row.slot}
          x={632}
          y={64 + idx * 64}
          w={258}
          row={row}
          slot={row.slot}
          tick={tick}
          fault={hasFaultOnCv(activeFaults, row.slot)}
          selected={selectedCv === row.slot}
          onClick={() => onSelectCv(selectedCv === row.slot ? null : row.slot)}
        />
      ))}
    </svg>
  )
}

/** UNIVERSAL SIGNAL-FLOW TOPOLOGY — works for ALL 38 mechanistic plants AND ALL 9 prior families! */
function UniversalTopologySchematic(p: SchematicProps) {
  const { struct, tick, xray, activeFaults, selectedCv, selectedMv, onSelectCv, onSelectMv, playing, tr } = p
  const mvs = struct.mvs.slice(0, 10)
  const rows = struct.rows.slice(0, 12)
  const gainMat = xray?.gain_matrix ?? struct.gain_matrix
  const deadMat = xray?.dead_steps ?? struct.dead_matrix

  const maxK = Math.max(
    1e-6,
    ...gainMat.flatMap((r) => r.map((v) => Math.abs(v)))
  )

  const rowH = Math.max(46, Math.min(60, 320 / Math.max(rows.length, mvs.length, 3)))
  const H = Math.max(300, Math.max(rows.length, mvs.length) * rowH + 56)
  const W = 920

  const mvX = 24
  const mvW = 216
  const cvX = 636
  const cvW = 260
  const mvY = (j: number) => 42 + ((H - 64) / Math.max(mvs.length, 1)) * (j + 0.5)
  const cvY = (i: number) => 42 + ((H - 64) / Math.max(rows.length, 1)) * (i + 0.5)

  return (
    <svg className="hmi-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Process Signal-Flow Topology">
      {/* Column Headers */}
      <text className="hmi-sub" x={mvX} y={22} fontWeight={600} letterSpacing="0.06em">
        {tr("ACTUATORS (MVs)", "操纵变量 / 阀门 (MVs)")}
      </text>
      <text className="hmi-sub" x={W / 2} y={22} textAnchor="middle" fontWeight={600} letterSpacing="0.06em">
        {tr("LIVE GAIN & DEAD-TIME CHANNELS", "实时增益耦合与纯滞后通道")}
      </text>
      <text className="hmi-sub" x={cvX} y={22} fontWeight={600} letterSpacing="0.06em">
        {tr("PROCESS OUTPUTS (CVs / ZONES)", "被控与约束变量 (CVs)")}
      </text>

      {/* Coupling Channels (Bézier edges from MVs -> CVs) */}
      {rows.map((row, i) =>
        mvs.map((_mv, j) => {
          const kVal = gainMat[i]?.[j] ?? 0
          const rel = Math.abs(kVal) / maxK
          const isPaired = row.paired_mv === j
          if (!isPaired && rel < 0.16) return null
          const isFocus = selectedCv === i || selectedMv === j
          const dimmed = (selectedCv !== null || selectedMv !== null) && !isFocus
          const x1 = mvX + mvW + 2
          const y1 = mvY(j)
          const x2 = cvX - 6
          const y2 = cvY(i)
          const mx = (x1 + x2) / 2
          const dPath = `M${x1} ${y1.toFixed(1)} C${mx} ${y1.toFixed(1)}, ${mx} ${y2.toFixed(1)}, ${x2} ${y2.toFixed(1)}`
          const color = kVal >= 0 ? "#2a78d6" : "#eb6834"
          const dead = deadMat[i]?.[j] ?? 0
          const strokeW = isPaired ? (isFocus ? 2.8 : 2.1) : Math.max(0.9, rel * 1.6)
          const opacity = dimmed ? 0.12 : isPaired ? 0.88 : 0.34

          return (
            <g key={`edge-${i}-${j}`} opacity={opacity}>
              <path d={dPath} fill="none" stroke={color} strokeWidth={strokeW} />
              {isPaired && playing && (
                <path
                  d={dPath}
                  fill="none"
                  stroke="#050b14"
                  strokeWidth={1.3}
                  strokeDasharray="4 14"
                  className="hmi-flow-anim"
                  opacity={0.45}
                />
              )}
              {(isPaired || isFocus) && (
                <g transform={`translate(${(x1 + x2) / 2 + (isPaired ? 0 : (j - i) * 14)}, ${(y1 + y2) / 2})`}>
                  <rect
                    x={dead > 0 ? -30 : -15}
                    y={-9}
                    width={dead > 0 ? 60 : 30}
                    height={18}
                    rx={3}
                    fill="#ffffff"
                    stroke={isPaired ? "#050b14" : "#d4d7db"}
                    strokeWidth={isPaired ? 1.1 : 0.8}
                  />
                  <text
                    x={0}
                    y={3.5}
                    textAnchor="middle"
                    fontSize={10}
                    fontWeight={600}
                    className="num"
                    fill={row.curve_kind === 2 ? "#b45309" : color}
                  >
                    {row.curve_kind === 2 ? "±" : kVal >= 0 ? "+" : "−"}
                    {dead > 0 ? ` θ${dead}` : ""}
                  </text>
                </g>
              )}
            </g>
          )
        })
      )}

      {/* Left Column: MV Faceplates */}
      {mvs.map((mv, j) => {
        const cy = mvY(j)
        const uCmd = tick?.u_cmd[j] ?? 0
        const uAct = tick?.u_act[j] ?? uCmd
        const lo = tick?.u_lo[j] ?? mv.u_lo
        const hi = tick?.u_hi[j] ?? mv.u_hi
        const fAct = clamp01((uAct - lo) / Math.max(hi - lo, 1e-6))
        const fCmd = clamp01((uCmd - lo) / Math.max(hi - lo, 1e-6))
        const fault = hasFaultOnMv(activeFaults, j)
        const selected = selectedMv === j
        const parked = fAct <= 0.02 || fAct >= 0.98

        return (
          <g
            key={mv.slot}
            className={`hmi-clickable ${selected ? "selected" : ""}`}
            onClick={() => onSelectMv(selected ? null : j)}
          >
            <rect
              x={mvX}
              y={cy - 20}
              width={mvW}
              height={40}
              rx={4}
              fill={fault ? "#fbe9e7" : selected ? "#f0fbd2" : "#ffffff"}
              stroke={fault ? "#b42318" : selected ? "#73b200" : "#d4d7db"}
              strokeWidth={selected || fault ? 1.6 : 1.1}
            />
            {selected && <rect x={mvX} y={cy - 20} width={3} height={40} rx={1} fill="#b2ed1d" />}
            <text className="hmi-tag" x={mvX + 10} y={cy - 4}>
              {mv.name}
            </text>
            <text className={`hmi-val ${fault ? "alarm" : parked ? "warn" : ""}`} x={mvX + mvW - 10} y={cy - 4} textAnchor="end">
              {fmtNum(uAct)} {mv.unit}
            </text>
            {/* Opening bar */}
            <rect x={mvX + 10} y={cy + 6} width={mvW - 58} height={6} rx={2} fill="#eceef1" />
            <rect
              x={mvX + 10}
              y={cy + 6}
              width={Math.max(2, fAct * (mvW - 58))}
              height={6}
              rx={2}
              fill={fault ? "#b42318" : parked ? "#b45309" : "#050b14"}
            />
            {/* Commanded tick */}
            <line
              x1={mvX + 10 + fCmd * (mvW - 58)}
              x2={mvX + 10 + fCmd * (mvW - 58)}
              y1={cy + 4}
              y2={cy + 14}
              stroke="#73b200"
              strokeWidth={1.6}
            />
            <text className="hmi-sub num" x={mvX + mvW - 10} y={cy + 13} textAnchor="end">
              {fault ? fault.slice(0, 5) : `${Math.round(fAct * 100)}%`}
            </text>
            <circle cx={mvX + mvW} cy={cy} r={3.5} fill="#050b14" />
          </g>
        )
      })}

      {/* Right Column: CV ISA-101 Deviation Cards */}
      {rows.map((row, i) => {
        const cy = cvY(i)
        const fault = hasFaultOnCv(activeFaults, i)
        const selected = selectedCv === i
        const out = tick?.outside[i] ?? false
        const known = tick?.known[i] ?? true
        const yVal = tick?.y_meas[i] ?? 0
        const rVal = tick?.ref[i] ?? tick?.target[i] ?? yVal
        const okLo = tick?.ok_lo[i] ?? rVal - row.band
        const okHi = tick?.ok_hi[i] ?? rVal + row.band
        const half = Math.max((okHi - okLo) / 2, row.band, 1e-6)
        const normPos = Math.max(-1, Math.min(1, (yVal - rVal) / (4 * half)))
        const railX = cvX + 12
        const railW = cvW - 24
        const px = railX + railW / 2 + normPos * (railW / 2 - 4)

        return (
          <g
            key={row.slot}
            className={`hmi-clickable ${selected ? "selected" : ""}`}
            onClick={() => onSelectCv(selected ? null : i)}
          >
            <rect
              x={cvX}
              y={cy - 20}
              width={cvW}
              height={40}
              rx={4}
              fill={!known || fault ? "#fbe9e7" : selected ? "#f0fbd2" : "#ffffff"}
              stroke={!known || fault ? "#b42318" : selected ? "#73b200" : out ? "#b45309" : "#d4d7db"}
              strokeWidth={selected || fault || out ? 1.5 : 1.1}
            />
            {selected && <rect x={cvX + cvW - 3} y={cy - 20} width={3} height={40} rx={1} fill="#b2ed1d" />}
            <circle cx={cvX} cy={cy} r={3.5} fill={out ? "#b45309" : "#050b14"} />
            <text className="hmi-tag" x={railX} y={cy - 4}>
              {row.name}
            </text>
            <text className="hmi-sub" x={railX + 64} y={cy - 4}>
              {row.role === "tracked" ? "" : row.role.toUpperCase()}
              {row.stock ? " STOCK" : row.integrating ? " INT" : ""}
              {row.curve_kind === 2 ? " REV" : ""}
            </text>
            <text className={`hmi-val ${!known || fault ? "alarm" : out ? "warn" : ""}`} x={cvX + cvW - 10} y={cy - 4} textAnchor="end">
              {known ? `${fmtNum(yVal)}${row.unit ? ` ${row.unit}` : ""}` : "BAD"}
            </text>
            {/* Deviation Rail */}
            <line x1={railX} x2={railX + railW} y1={cy + 10} y2={cy + 10} stroke="#d4d7db" strokeWidth={2} strokeLinecap="round" />
            {row.role === "tracked" && (
              <>
                <rect x={railX + railW * 0.375} y={cy + 6} width={railW * 0.25} height={8} rx={2} className="hmi-band" />
                <line x1={railX + railW / 2} x2={railX + railW / 2} y1={cy + 4} y2={cy + 16} stroke="#050b14" strokeWidth={1.5} />
              </>
            )}
            <path
              d="M0 0 L-4 -7 H4 Z"
              transform={`translate(${px.toFixed(1)}, ${cy + 9})`}
              fill={!known || fault ? "#b42318" : out ? "#b45309" : "#050b14"}
            />
          </g>
        )
      })}
    </svg>
  )
}

export function ProcessSchematic(props: SchematicProps) {
  if (props.mode === "topology") {
    return <UniversalTopologySchematic {...props} />
  }
  switch (props.struct.schematic) {
    case "fccu":
      return <FCCUSchematic {...props} />
    case "qtank":
      return <QTankSchematic {...props} />
    case "ph":
      return <PHSchematic {...props} />
    case "dc_chiller":
      return <DCChillerSchematic {...props} />
    case "pem_elec":
      return <PEMSchematic {...props} />
    case "cstr":
      return <CSTRSchematic {...props} />
    case "column":
      return <ColumnSchematic {...props} />
    default:
      return <UniversalTopologySchematic {...props} />
  }
}
