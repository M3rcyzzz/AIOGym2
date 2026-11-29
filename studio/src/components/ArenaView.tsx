import * as React from "react"
import { Download, Eye, Pause, Play, RefreshCw, Trophy } from "lucide-react"
import { api } from "../lib/api"
import { CONTROLLER_COLORS, EVENT_COLORS, fmtClock, fmtNum, type Tr } from "../lib/format"
import type { ArenaResult, CatalogPayload, Lang, TickData, UnitsMode } from "../types"
import { ProcessSchematic } from "./ProcessSchematics"
import { TrendCard, type TrendSeries } from "./TrendDeck"

interface ArenaViewProps {
  catalog: CatalogPayload
  initialTargetId: string
  units: UnitsMode
  lang: Lang
  tr: Tr
}

export function ArenaView({ catalog, initialTargetId, units, lang, tr }: ArenaViewProps) {
  const [targetId, setTargetId] = React.useState(initialTargetId)
  const [seed, setSeed] = React.useState(0)
  const [steps, setSteps] = React.useState(160)
  const [unpaired, setUnpaired] = React.useState(false)
  const [selectedCtls, setSelectedCtls] = React.useState<string[]>([
    "hold",
    "simc_pi",
    "static_mpc",
    "adaptive_mpc",
  ])

  const [result, setResult] = React.useState<ArenaResult | null>(null)
  const [loading, setLoading] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)

  const [primaryCtl, setPrimaryCtl] = React.useState<string>("static_mpc")
  const [ghostCtl, setGhostCtl] = React.useState<string>("hold")
  const [overlayAll, setOverlayAll] = React.useState(false)
  const [showMvs, setShowMvs] = React.useState(false)
  const [cursorIdx, setCursorIdx] = React.useState(0)
  const [playing, setPlaying] = React.useState(false)
  const [selectedCv, setSelectedCv] = React.useState<number | null>(null)
  const [selectedMv, setSelectedMv] = React.useState<number | null>(null)

  React.useEffect(() => {
    setTargetId(initialTargetId)
  }, [initialTargetId])

  const runComparison = React.useCallback(
    async (overrideCtls?: string[], overrideTarget?: string) => {
      setPlaying(false)
      setLoading(true)
      setError(null)
      const ctls = overrideCtls ?? selectedCtls
      const tid = overrideTarget ?? targetId
      try {
        const res = await api.runArena({
          target_id: tid,
          seed,
          steps,
          units,
          unpaired,
          controllers: ctls,
          include_contrib: true,
        })
        setResult(res)
        setCursorIdx(Math.max(0, res.steps - 1))
        const bestNonHold = res.leaderboard.find((r) => r.controller !== "hold")?.controller ?? res.leaderboard[0]?.controller ?? "hold"
        setPrimaryCtl(bestNonHold)
        setGhostCtl(bestNonHold === "hold" ? "" : "hold")
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      } finally {
        setLoading(false)
      }
    },
    [selectedCtls, targetId, seed, steps, units, unpaired]
  )

  // Auto-run once on initial visit so Arena opens immediately populated with live paired telemetry!
  React.useEffect(() => {
    void runComparison(selectedCtls, targetId)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetId, units])

  // Synchronized Arena replay animation
  React.useEffect(() => {
    if (!playing || !result) return
    const id = window.setInterval(() => {
      setCursorIdx((cur) => {
        if (cur >= result.steps - 1) {
          setPlaying(false)
          return cur
        }
        return cur + 2
      })
    }, 65)
    return () => window.clearInterval(id)
  }, [playing, result])

  const toggleCtl = (cid: string) => {
    if (cid === "hold") return // Hold is always required as 0-anchor
    setSelectedCtls((prev) =>
      prev.includes(cid) ? prev.filter((x) => x !== cid) : [...prev, cid]
    )
  }

  const ctlLabel = (cid: string) => {
    const found = catalog.controllers.find((c) => c.id === cid)
    return found ? (lang === "zh" ? found.label_zh : found.label) : cid
  }

  const exportJson = () => {
    if (!result) return
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = `hflash-arena-${result.plant_name}-seed${result.seed}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  // Construct synthetic TickData at `cursorIdx` for the live ISA-101 Process Schematic
  const schematicTick: TickData | null = React.useMemo(() => {
    if (!result) return null
    const trc = result.controllers[primaryCtl] ?? result.controllers[result.leaderboard[0]?.controller]
    if (!trc || trc.y_meas.length === 0) return null
    const idx = Math.min(cursorIdx, trc.y_meas.length - 1)
    return {
      k: idx + 1,
      t_s: (idx + 1) * result.struct.dt_s,
      window: 0,
      seg: 0,
      failed: trc.failed,
      tripped: trc.tripped,
      loss: trc.loss[idx] ?? 0,
      cost: trc.loss[idx] ?? 0,
      track: 0,
      zone: 0,
      move: 0,
      y_meas: trc.y_meas[idx],
      y_true: trc.y_true[idx],
      target: trc.target[idx],
      ref: trc.ref[idx],
      ok_lo: trc.ok_lo[idx],
      ok_hi: trc.ok_hi[idx],
      lo: result.struct.rows.map(() => null),
      hi: result.struct.rows.map(() => null),
      outside: trc.outside[idx].map(Boolean),
      known: result.struct.rows.map(() => true),
      age: result.struct.rows.map(() => 0),
      u_cmd: trc.u[idx],
      u_act: trc.u[idx],
      valve_stem: trc.u[idx],
      u_lo: result.struct.mvs.map((m) => m.u_lo),
      u_hi: result.struct.mvs.map((m) => m.u_hi),
      action: result.struct.mvs.map(() => 0),
    }
  }, [result, primaryCtl, cursorIdx])

  const primaryTrace = result?.controllers[primaryCtl] ?? null
  const ghostTrace = result && ghostCtl && ghostCtl !== primaryCtl ? result.controllers[ghostCtl] : null

  return (
    <div className="mx-auto flex max-w-[1440px] flex-col gap-4 px-4 py-4 sm:px-6">
      {/* Configuration Bar — Left-to-right experiment contract */}
      <div className="rounded-[4px] border bg-surface p-3.5">
        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-[200px] flex-1">
            <label className="mb-1 block text-[11px] font-semibold tracking-[0.04em] text-muted-foreground uppercase">
              {tr("Plant / Prior", "测试装置 / 先验")}
            </label>
            <select
              value={targetId}
              onChange={(e) => setTargetId(e.target.value)}
              className="w-full rounded-[4px] border bg-background px-2.5 py-1.5 text-[13px] font-medium"
            >
              <optgroup label={tr("Modern Industrial (MIT)", "现代工业机理 (MIT)")}>
                {catalog.plants
                  .filter((p) => p.suite === "modern_suite")
                  .map((p) => (
                    <option key={p.alias} value={p.alias}>
                      {p.alias} — {lang === "zh" ? p.title_zh : p.title}
                    </option>
                  ))}
              </optgroup>
              <optgroup label={tr("Core Mechanistic (MIT)", "经典机理装置 (MIT)")}>
                {catalog.plants
                  .filter((p) => p.suite === "core_suite")
                  .map((p) => (
                    <option key={p.alias} value={p.alias}>
                      {p.alias} — {lang === "zh" ? p.title_zh : p.title}
                    </option>
                  ))}
              </optgroup>
              <optgroup label={tr("Attributed Industrial (Contrib)", "第三方工业基准 (Contrib)")}>
                {catalog.plants
                  .filter((p) => p.suite === "contrib_suite")
                  .map((p) => (
                    <option key={p.alias} value={p.alias}>
                      {p.alias} — {lang === "zh" ? p.title_zh : p.title}
                    </option>
                  ))}
              </optgroup>
              <optgroup label={tr("Anti-Greenhouse Priors", "反温室合成先验")}>
                {catalog.priors.map((pr) => (
                  <option key={pr.id} value={pr.id}>
                    {pr.id} — {lang === "zh" ? pr.title_zh : pr.title}
                  </option>
                ))}
              </optgroup>
            </select>
          </div>

          <div className="w-24">
            <label className="mb-1 block text-[11px] font-semibold text-muted-foreground uppercase">
              {tr("Seed", "种子")}
            </label>
            <input
              type="number"
              min={0}
              max={99999}
              value={seed}
              onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
              className="num w-full rounded-[4px] border bg-background px-2.5 py-1.5 text-[13px]"
            />
          </div>

          <div className="w-28">
            <label className="mb-1 block text-[11px] font-semibold text-muted-foreground uppercase">
              {tr("Steps", "评估步数")}
            </label>
            <select
              value={steps}
              onChange={(e) => setSteps(Number(e.target.value))}
              className="num w-full rounded-[4px] border bg-background px-2.5 py-1.5 text-[13px]"
            >
              <option value={120}>120</option>
              <option value={160}>160</option>
              <option value={240}>240</option>
              <option value={360}>360</option>
            </select>
          </div>

          <label className="flex h-[34px] cursor-pointer items-center gap-1.5 rounded-[4px] border bg-background px-2.5 text-[12px] select-none">
            <input
              type="checkbox"
              checked={unpaired}
              onChange={(e) => setUnpaired(e.target.checked)}
              className="accent-[#050b14]"
            />
            <span>{tr("Blind Pairing", "盲配对")}</span>
          </label>

          <button
            type="button"
            onClick={() => void runComparison()}
            disabled={loading}
            className="inline-flex h-[34px] items-center gap-1.5 rounded-[4px] bg-foreground px-4 text-[13px] font-semibold text-background transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            <RefreshCw className={`size-3.5 text-highlight ${loading ? "animate-spin" : ""}`} />
            {loading ? tr("Running...", "评测中...") : tr("Run Paired Arena", "运行同工况对比")}
          </button>

          {result && (
            <button
              type="button"
              onClick={exportJson}
              className="inline-flex h-[34px] items-center gap-1.5 rounded-[4px] border bg-background px-3 text-[12px] font-medium hover:bg-accent"
            >
              <Download className="size-3.5" />
              {tr("Strict JSON", "导出 JSON")}
            </button>
          )}
        </div>

        {/* Controller Selection Pills */}
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[12px] text-muted-foreground">{tr("Controllers:", "参评控制器：")}</span>
          {catalog.controllers
            .filter((c) => c.id !== "manual")
            .map((c) => {
              const checked = selectedCtls.includes(c.id)
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => toggleCtl(c.id)}
                  className={`inline-flex items-center gap-1.5 rounded-[4px] border px-2.5 py-1 text-[12px] transition-colors ${
                    checked
                      ? "border-foreground bg-background font-medium text-foreground shadow-[inset_0_-2px_0_#b2ed1d]"
                      : "bg-transparent text-muted-foreground hover:bg-background"
                  }`}
                >
                  <span
                    className="size-2 rounded-full"
                    style={{ backgroundColor: checked ? CONTROLLER_COLORS[c.id] || "#050b14" : "#cdced0" }}
                  />
                  <span>{lang === "zh" ? c.label_zh : c.label}</span>
                  {c.privileged && (
                    <span className="rounded-[2px] bg-warn-bg px-1 text-[10px] font-semibold text-warn">
                      {tr("PRIV", "特权")}
                    </span>
                  )}
                </button>
              )
            })}
        </div>
      </div>

      {error && (
        <div className="rounded-[4px] border border-alarm/30 bg-alarm-bg px-3.5 py-2.5 text-[13px] text-alarm">
          {error}
        </div>
      )}

      {result && (
        <>
          {/* AIOGym-Bench H5 Paired Scorecard */}
          <section className="rounded-[4px] border bg-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-surface px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Trophy className="size-4 text-[#2f6b00]" />
                <h3 className="text-[14px] font-semibold">
                  {tr("Paired AIOGym-Bench H5 Scorecard", "同工况配对成绩单（AIOGym-Bench H5）")}
                </h3>
                <span className="num rounded-[3px] border bg-background px-2 py-0.5 text-[11px] text-muted-foreground">
                  {result.target_id} · seed {result.seed} · {result.steps} steps · {result.elapsed_s}s
                </span>
              </div>
              <div className="text-[12px] text-muted-foreground">
                {result.has_oracle_anchor
                  ? tr("Frozen 0–100 Scale (0 = Hold, 100 = Exact-Linear Oracle)", "0–100 标准刻度（0 = MV 不动，100 = 实时线性 Oracle）")
                  : tr("Fast Public Mode (enable Exact-Linear Oracle for 0–100 anchor)", "快速公开模式（勾选实时线性 Oracle 可启用 0–100 标尺）")}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-[13px]">
                <thead>
                  <tr className="border-b bg-surface/60 text-left text-[11px] font-semibold text-muted-foreground uppercase">
                    <th className="px-4 py-2">{tr("Controller", "控制器")}</th>
                    <th className="px-4 py-2">
                      {result.has_oracle_anchor ? tr("AIOGym-Score (0–100)", "AIOGym 分数 (0–100)") : tr("Loss Reduction vs Hold", "相对 Hold 损失降幅")}
                    </th>
                    <th className="px-4 py-2 text-right">{tr("Mean Loss", "平均损失")}</th>
                    <th className="px-4 py-2 text-right">{tr("In-Spec %", "在带率")}</th>
                    <th className="px-4 py-2 text-right">{tr("Safe %", "安全率")}</th>
                    <th className="px-4 py-2 text-right">{tr("Compare", "视角")}</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {result.leaderboard.map((row) => {
                    const isPrimary = primaryCtl === row.controller
                    const isGhost = ghostCtl === row.controller
                    const scoreVal = result.has_oracle_anchor ? (row.aiogym_score ?? 0) : row.rel_vs_hold_pct
                    const barPct = Math.max(0, Math.min(100, scoreVal))
                    return (
                      <tr
                        key={row.controller}
                        onClick={() => setPrimaryCtl(row.controller)}
                        className={`cursor-pointer transition-colors ${
                          isPrimary ? "bg-accent shadow-[inset_3px_0_0_#b2ed1d]" : "hover:bg-surface"
                        }`}
                      >
                        <td className="px-4 py-2.5">
                          <div className="flex items-center gap-2">
                            <span
                              className="size-2.5 shrink-0 rounded-full"
                              style={{ backgroundColor: CONTROLLER_COLORS[row.controller] || "#050b14" }}
                            />
                            <span className="font-semibold text-foreground">{ctlLabel(row.controller)}</span>
                            {row.privileged && (
                              <span className="rounded-[2px] border border-warn/40 bg-warn-bg px-1.5 py-px text-[10px] font-semibold text-warn">
                                {tr("PRIVILEGED", "特权")}
                              </span>
                            )}
                            {isPrimary && (
                              <span className="rounded-[2px] bg-foreground px-1.5 py-px text-[10px] font-semibold text-highlight">
                                {tr("PRIMARY", "主曲线")}
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="w-[240px] px-4 py-2.5">
                          <div className="flex items-center gap-2.5">
                            <div className="h-2.5 flex-1 overflow-hidden rounded-[2px] bg-muted">
                              <div
                                className="h-full rounded-[2px] transition-all"
                                style={{
                                  width: `${barPct.toFixed(1)}%`,
                                  backgroundColor:
                                    row.failed || row.tripped
                                      ? "#b42318"
                                      : isPrimary
                                        ? "#050b14"
                                        : CONTROLLER_COLORS[row.controller] || "#585c62",
                                }}
                              />
                            </div>
                            <span className="num w-14 text-right font-semibold">
                              {result.has_oracle_anchor ? fmtNum(scoreVal, 1) : `${fmtNum(scoreVal, 1)}%`}
                            </span>
                          </div>
                        </td>
                        <td className="num px-4 py-2.5 text-right font-medium">{fmtNum(row.mean_loss, 3)}</td>
                        <td className="num px-4 py-2.5 text-right">{fmtNum(row.in_spec_pct, 1)}%</td>
                        <td className="px-4 py-2.5 text-right">
                          <span
                            className={`num inline-block rounded-[3px] border px-2 py-0.5 text-[11px] font-semibold ${
                              row.safe_pct === 100
                                ? "border-ok/30 bg-ok-bg text-ok"
                                : "border-alarm/40 bg-alarm-bg text-alarm"
                            }`}
                          >
                            {row.tripped ? "TRIP" : row.failed ? "FAIL" : `${fmtNum(row.safe_pct, 0)}%`}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-right" onClick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            disabled={isPrimary}
                            onClick={() => setGhostCtl(isGhost ? "" : row.controller)}
                            className={`inline-flex items-center gap-1 rounded-[3px] border px-2 py-0.5 text-[11px] font-medium disabled:opacity-35 ${
                              isGhost
                                ? "border-foreground bg-foreground text-background"
                                : "bg-background text-muted-foreground hover:text-foreground"
                            }`}
                          >
                            <Eye className="size-3" />
                            {isGhost ? tr("Ghost On", "灰线已开") : tr("Ghost", "灰线对比")}
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Spatial Split Stage: Live Schematic + Scrubber (Left) | Synchronized Paired Trends (Right) */}
          <div className="grid items-start gap-4 lg:grid-cols-12">
            {/* Synchronized Schematic + Scrub Transport */}
            <section className="overflow-hidden rounded-[4px] border bg-card lg:sticky lg:top-16 lg:col-span-5">
              <div className="hmi-blueprint border-b p-2">
                <ProcessSchematic
                  struct={result.struct}
                  tick={schematicTick}
                  selectedCv={selectedCv}
                  selectedMv={selectedMv}
                  onSelectCv={setSelectedCv}
                  onSelectMv={setSelectedMv}
                  mode={result.struct.schematic === "universal" ? "topology" : "schematic"}
                  playing={playing}
                  tr={tr}
                />
              </div>

              <div className="flex flex-wrap items-center gap-2.5 px-3.5 py-2.5">
                <button
                  type="button"
                  onClick={() => {
                    if (cursorIdx >= result.steps - 1) setCursorIdx(0)
                    setPlaying((p) => !p)
                  }}
                  className="inline-flex h-8 items-center gap-1.5 rounded-[4px] bg-foreground px-3 text-[12px] font-medium text-background"
                >
                  {playing ? <Pause className="size-3.5 text-highlight" /> : <Play className="size-3.5 text-highlight" />}
                  {playing ? tr("Pause", "暂停") : tr("Replay", "播放回放")}
                </button>

                <span className="num text-[12px] font-semibold">
                  k={cursorIdx + 1}/{result.steps} · {fmtClock((cursorIdx + 1) * result.struct.dt_s)}
                </span>

                <div className="min-w-[120px] flex-1">
                  <input
                    type="range"
                    className="t0-slider w-full"
                    min={0}
                    max={Math.max(1, result.steps - 1)}
                    value={cursorIdx}
                    onChange={(e) => {
                      setPlaying(false)
                      setCursorIdx(Number(e.target.value))
                    }}
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t bg-surface px-3.5 py-2 text-[12px]">
                <label className="flex cursor-pointer items-center gap-1.5 select-none">
                  <input
                    type="checkbox"
                    checked={overlayAll}
                    onChange={(e) => setOverlayAll(e.target.checked)}
                    className="accent-[#050b14]"
                  />
                  {tr("Overlay all controllers", "同图叠加全部控制器")}
                </label>
                <label className="flex cursor-pointer items-center gap-1.5 select-none">
                  <input
                    type="checkbox"
                    checked={showMvs}
                    onChange={(e) => setShowMvs(e.target.checked)}
                    className="accent-[#050b14]"
                  />
                  {tr("Show MVs", "显示阀门")}
                </label>
              </div>

              {/* Event Jump Chips */}
              {result.events.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 border-t bg-background px-3.5 py-2">
                  <span className="text-[11px] font-semibold text-muted-foreground uppercase">
                    {tr("Events:", "共同事件：")}
                  </span>
                  {result.events.map((ev, idx) => (
                    <button
                      key={`${ev.k}-${idx}`}
                      type="button"
                      onClick={() => {
                        setPlaying(false)
                        setCursorIdx(Math.min(result.steps - 1, Math.max(0, ev.k)))
                      }}
                      className="inline-flex items-center gap-1 rounded-[3px] border bg-surface px-1.5 py-0.5 text-[11px] hover:border-foreground"
                    >
                      <span
                        className="num grid size-3.5 place-items-center rounded-full text-[9px] font-semibold text-white"
                        style={{ backgroundColor: EVENT_COLORS[ev.cat] || "#585c62" }}
                      >
                        {idx + 1}
                      </span>
                      <span className="num text-muted-foreground">k={ev.k}</span>
                      <span>{lang === "zh" ? ev.label_zh : ev.label}</span>
                    </button>
                  ))}
                </div>
              )}
            </section>

            {/* Synchronized Paired Trend Cards */}
            {primaryTrace && (
              <section className="grid gap-3 md:grid-cols-2 lg:col-span-7">
              {result.struct.rows.map((row) => {
                const i = row.slot
                const series: TrendSeries[] = []
                if (overlayAll) {
                  for (const lb of result.leaderboard) {
                    const trc = result.controllers[lb.controller]
                    if (!trc) continue
                    series.push({
                      id: lb.controller,
                      label: ctlLabel(lb.controller),
                      values: trc.y_true.map((step) => step[i]),
                      color: lb.controller === primaryCtl ? "#050b14" : CONTROLLER_COLORS[lb.controller] || "#585c62",
                      width: lb.controller === primaryCtl ? 2.1 : 1.35,
                      opacity: lb.controller === primaryCtl ? 1 : 0.78,
                    })
                  }
                } else {
                  if (ghostTrace) {
                    series.push({
                      id: "ghost",
                      label: ctlLabel(ghostCtl),
                      values: ghostTrace.y_true.map((step) => step[i]),
                      color: "#acaeb1",
                      width: 1.4,
                    })
                  }
                  series.push({
                    id: primaryCtl,
                    label: ctlLabel(primaryCtl),
                    values: primaryTrace.y_true.map((step) => step[i]),
                    color: "#050b14",
                    width: 1.8,
                  })
                }

                return (
                  <TrendCard
                    key={row.slot}
                    title={row.name}
                    subtitle={
                      ghostTrace && !overlayAll
                        ? `${tr("gray", "灰线")}: ${ctlLabel(ghostCtl)}`
                        : row.role === "tracked"
                          ? `±${fmtNum(row.band)} ${row.unit}`
                          : row.role.toUpperCase()
                    }
                    unit={row.unit}
                    liveValue={primaryTrace.y_true[Math.min(cursorIdx, primaryTrace.y_true.length - 1)]?.[i]}
                    liveWarn={Boolean(primaryTrace.outside[Math.min(cursorIdx, primaryTrace.outside.length - 1)]?.[i])}
                    highlighted={selectedCv === i}
                    nTotal={result.steps}
                    dtS={result.struct.dt_s}
                    cursorIdx={cursorIdx}
                    onScrub={(idx) => {
                      setPlaying(false)
                      setCursorIdx(idx)
                    }}
                    onSelect={() => setSelectedCv(selectedCv === i ? null : i)}
                    series={series}
                    refLine={row.role === "tracked" ? primaryTrace.ref.map((s) => s[i]) : undefined}
                    okLo={row.role === "tracked" ? primaryTrace.ok_lo.map((s) => s[i]) : undefined}
                    okHi={row.role === "tracked" ? primaryTrace.ok_hi.map((s) => s[i]) : undefined}
                    events={result.events}
                    tr={tr}
                  />
                )
              })}

              {showMvs &&
                result.struct.mvs.map((mv) => {
                  const j = mv.slot
                  const series: TrendSeries[] = []
                  if (ghostTrace && !overlayAll) {
                    series.push({
                      id: "ghost-mv",
                      label: ctlLabel(ghostCtl),
                      values: ghostTrace.u.map((step) => step[j]),
                      color: "#acaeb1",
                      width: 1.3,
                    })
                  }
                  series.push({
                    id: `mv-${primaryCtl}`,
                    label: ctlLabel(primaryCtl),
                    values: primaryTrace.u.map((step) => step[j]),
                    color: "#2a78d6",
                    width: 1.7,
                  })
                  return (
                    <TrendCard
                      key={`mv-${mv.slot}`}
                      title={`MV · ${mv.name}`}
                      subtitle={`${fmtNum(mv.u_lo)}–${fmtNum(mv.u_hi)}`}
                      unit={mv.unit}
                      liveValue={primaryTrace.u[Math.min(cursorIdx, primaryTrace.u.length - 1)]?.[j]}
                      highlighted={selectedMv === j}
                      nTotal={result.steps}
                      dtS={result.struct.dt_s}
                      cursorIdx={cursorIdx}
                      onScrub={(idx) => {
                        setPlaying(false)
                        setCursorIdx(idx)
                      }}
                      onSelect={() => setSelectedMv(selectedMv === j ? null : j)}
                      series={series}
                      events={result.events}
                      tr={tr}
                    />
                  )
                })}
            </section>
            )}
          </div>
        </>
      )}
    </div>
  )
}
