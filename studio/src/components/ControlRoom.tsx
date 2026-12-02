import * as React from "react"
import {
  Activity,
  AlertTriangle,
  ChevronRight,
  FastForward,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Search,
  ShieldAlert,
  SlidersHorizontal,
  StepForward,
  X,
  Zap,
} from "lucide-react"
import { api } from "../lib/api"
import { EVENT_COLORS, fmtClock, fmtDt, fmtNum, type Tr } from "../lib/format"
import type {
  CatalogPayload,
  Lang,
  SessionSnapshot,
  StageView,
  TickData,
  UnitsMode,
} from "../types"
import { CouplingMatrixView, XRayPhysicsView } from "./CouplingAndXRay"
import { ProcessSchematic } from "./ProcessSchematics"
import { TrendCard } from "./TrendDeck"

interface ControlRoomProps {
  catalog: CatalogPayload
  targetId: string
  onTargetChange: (id: string) => void
  units: UnitsMode
  lang: Lang
  tr: Tr
  onOpenArena: (id: string) => void
}

type NavFilter = "all" | "train" | "eval"
type TrainSubFilter = "all" | "mech" | "gen"
type TrendFilter = "tracked" | "all_cv" | "mv" | "loss"
type ConsoleTab = "actuators" | "faults" | "nudge" | "config"

export function ControlRoom({
  catalog,
  targetId,
  onTargetChange,
  units,
  lang,
  tr,
  onOpenArena,
}: ControlRoomProps) {
  // Navigator state
  const [navFilter, setNavFilter] = React.useState<NavFilter>("all")
  const [trainSubFilter, setTrainSubFilter] = React.useState<TrainSubFilter>("all")
  const [navSearch, setNavSearch] = React.useState("")
  const [mobileNavOpen, setMobileNavOpen] = React.useState(false)
  const [mobileConsoleOpen, setMobileConsoleOpen] = React.useState(false)

  // Session config
  const [seed, setSeed] = React.useState(0)
  const [horizon, setHorizon] = React.useState(360)
  const [priorDims, setPriorDims] = React.useState("12x5")
  const [unpaired, setUnpaired] = React.useState(false)
  const [permuteSlots, setPermuteSlots] = React.useState(false)
  const [controllerId, setControllerId] = React.useState("static_mpc")

  // Live session state
  const [session, setSession] = React.useState<SessionSnapshot | null>(null)
  const [history, setHistory] = React.useState<TickData[]>([])
  const [loading, setLoading] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)

  // Playback & interaction
  const [playing, setPlaying] = React.useState(false)
  const [speed, setSpeed] = React.useState<1 | 4 | 16>(4)
  const [scrubIdx, setScrubIdx] = React.useState<number | null>(null)
  const [stageView, setStageView] = React.useState<StageView>("schematic")
  const [trendFilter, setTrendFilter] = React.useState<TrendFilter>("tracked")
  const [showTrueOverlay, setShowTrueOverlay] = React.useState(false)
  const [selectedCv, setSelectedCv] = React.useState<number | null>(null)
  const [selectedMv, setSelectedMv] = React.useState<number | null>(null)
  const [consoleTab, setConsoleTab] = React.useState<ConsoleTab>("actuators")

  // Manual slider target positions
  const [manualTargets, setManualTargets] = React.useState<number[]>([])
  const manualTargetsRef = React.useRef<number[]>([])
  manualTargetsRef.current = manualTargets

  // Fault injection form
  const [faultKind, setFaultKind] = React.useState("stick")
  const [faultSlot, setFaultSlot] = React.useState(0)
  const [faultDur, setFaultDur] = React.useState(30)
  const [faultParam, setFaultParam] = React.useState(0.2)

  const steppingRef = React.useRef(false)
  const sessionRef = React.useRef<SessionSnapshot | null>(null)
  sessionRef.current = session

  // Load / create session whenever plant, seed, horizon, dims, unpaired, permute changes
  const initSession = React.useCallback(
    async (opts?: { target?: string; ctl?: string; newSeed?: number; newUnits?: UnitsMode }) => {
      setPlaying(false)
      setLoading(true)
      setError(null)
      setScrubIdx(null)
      setSelectedCv(null)
      setSelectedMv(null)
      const tid = opts?.target ?? targetId
      const cid = opts?.ctl ?? controllerId
      const sd = opts?.newSeed ?? seed
      const um = opts?.newUnits ?? units
      try {
        const snap = await api.createSession({
          target_id: tid,
          seed: sd,
          units: um,
          controller_id: cid,
          dims: catalog.priors.some((p) => p.id === tid) || catalog.mixtures.some((m) => m.id === tid) ? priorDims : undefined,
          horizon,
          unpaired,
          permute_slots: permuteSlots,
          include_contrib: true,
        })
        setSession(snap)
        const h = snap.history || (snap.latest ? [snap.latest] : [])
        setHistory(h)
        if (snap.latest) setManualTargets(snap.latest.u_cmd)
        // Auto-select Process View if flagship schematic exists, else Loop Topology
        setStageView(snap.struct.schematic === "universal" ? "topology" : "schematic")
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      } finally {
        setLoading(false)
      }
    },
    [targetId, controllerId, seed, units, priorDims, horizon, unpaired, permuteSlots, catalog.priors, catalog.mixtures]
  )

  React.useEffect(() => {
    void initSession()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetId, seed, horizon, priorDims, unpaired, permuteSlots, units])

  // Step helper
  const doStep = React.useCallback(
    async (nSteps: number, overrideManualTarget?: number[]) => {
      const s = sessionRef.current
      if (!s || steppingRef.current || s.metrics.done) return
      steppingRef.current = true
      try {
        const isManual = s.controller_id === "manual" || overrideManualTarget !== undefined
        const res = await api.stepSession({
          session_id: s.session_id,
          steps: nSteps,
          manual_u_target: isManual ? overrideManualTarget ?? manualTargetsRef.current : undefined,
        })
        if (res.ticks.length > 0) {
          setHistory((prev) => [...prev, ...res.ticks])
          const last = res.ticks[res.ticks.length - 1]
          if (!isManual) setManualTargets(last.u_cmd)
          setSession((prev) =>
            prev
              ? {
                  ...prev,
                  metrics: res.metrics,
                  active_faults: res.active_faults,
                  xray: res.xray,
                  latest: last,
                }
              : prev
          )
          setScrubIdx(null)
        }
        if (res.metrics.done) setPlaying(false)
      } catch (e) {
        setPlaying(false)
        setError(e instanceof Error ? e.message : String(e))
      } finally {
        steppingRef.current = false
      }
    },
    []
  )

  // Live playback timer loop
  React.useEffect(() => {
    if (!playing) return
    const intervalMs = speed === 1 ? 260 : speed === 4 ? 140 : 110
    const batchSteps = speed === 1 ? 1 : speed === 4 ? 2 : 6
    const id = window.setInterval(() => {
      void doStep(batchSteps)
    }, intervalMs)
    return () => window.clearInterval(id)
  }, [playing, speed, doStep])

  // Keyboard shortcuts (Space: play/pause, Right: +1, Shift+Right: +10, Left: scrub back, R: reset)
  React.useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (e.code === "Space") {
        e.preventDefault()
        setPlaying((p) => !p)
      } else if (e.key === "ArrowRight") {
        e.preventDefault()
        setPlaying(false)
        void doStep(e.shiftKey ? 10 : 1)
      } else if (e.key === "ArrowLeft") {
        e.preventDefault()
        setPlaying(false)
        setScrubIdx((cur) => {
          const base = cur ?? Math.max(0, history.length - 1)
          return Math.max(0, base - 1)
        })
      } else if (e.key.toLowerCase() === "r") {
        e.preventDefault()
        void initSession()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [doStep, history.length, initSession])

  const handleSwitchController = async (newCtl: string) => {
    setControllerId(newCtl)
    if (!session) return
    try {
      const snap = await api.switchController(session.session_id, newCtl)
      setSession((prev) =>
        prev
          ? {
              ...prev,
              controller_id: snap.controller_id,
              controller_privileged: snap.controller_privileged,
            }
          : snap
      )
      if (newCtl === "manual" && history.length > 0) {
        setManualTargets(history[history.length - 1].u_cmd)
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const handleInjectFault = async () => {
    if (!session) return
    try {
      const snap = await api.injectFault({
        session_id: session.session_id,
        kind: faultKind,
        slot_idx: faultSlot,
        dur: faultDur,
        param: faultParam,
      })
      setSession((prev) =>
        prev
          ? {
              ...prev,
              events: snap.events,
              active_faults: snap.active_faults,
            }
          : snap
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const handleClearFaults = async () => {
    if (!session) return
    try {
      const snap = await api.clearFaults(session.session_id)
      setSession((prev) => (prev ? { ...prev, active_faults: snap.active_faults } : prev))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const handleNudge = async (cvSlot: number, deltaBands: number) => {
    if (!session) return
    try {
      const snap = await api.nudgeSetpoint(session.session_id, cvSlot, deltaBands)
      setSession((prev) => (prev ? { ...prev, events: snap.events } : prev))
      void doStep(1)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const handleNextWindow = async () => {
    if (!session) return
    setPlaying(false)
    setLoading(true)
    try {
      const snap = await api.nextWindow(session.session_id)
      setSession(snap)
      setHistory(snap.history || (snap.latest ? [snap.latest] : []))
      setScrubIdx(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  // Active tick (supports live latest OR scrubbing back in history!)
  const displayIdx = scrubIdx !== null ? Math.min(scrubIdx, Math.max(0, history.length - 1)) : Math.max(0, history.length - 1)
  const displayTick = history[displayIdx] ?? session?.latest ?? null

  // Catalog matching for Left Navigator
  const plantMeta = React.useMemo(
    () => catalog.plants.find((p) => p.alias === targetId || p.id === targetId || p.id === session?.plant_name) || null,
    [catalog.plants, targetId, session?.plant_name]
  )
  const priorMeta = React.useMemo(
    () => catalog.priors.find((p) => p.id === targetId || p.id === session?.plant_name) || null,
    [catalog.priors, targetId, session?.plant_name]
  )

  type NavItem = {
    id: string
    code: string
    title: string
    group: "train_mech" | "train_gen" | "eval"
    dims: string
    badges: string[]
  }

  const navGroups = React.useMemo(() => {
    const q = navSearch.trim().toLowerCase()
    const trainMech: NavItem[] = []
    const trainGen: NavItem[] = []
    const evalList: NavItem[] = []

    const showTrainMech = navFilter === "all" || (navFilter === "train" && trainSubFilter !== "gen")
    const showTrainGen = navFilter === "all" || (navFilter === "train" && trainSubFilter !== "mech")
    const showEval = navFilter === "all" || navFilter === "eval"

    for (const p of catalog.plants) {
      const hay = `${p.id} ${p.alias} ${p.title} ${p.title_zh} ${p.domain} ${p.regime_tags.join(" ")}`.toLowerCase()
      if (q && !hay.includes(q)) continue
      const badges: string[] = []
      if (p.is_dae) badges.push("DAE")
      if (p.has_trip) badges.push("TRIP")
      if (p.split === "train" && showTrainMech) {
        trainMech.push({
          id: p.alias,
          code: p.alias,
          title: lang === "zh" ? p.title_zh : p.title,
          group: "train_mech",
          dims: `${p.ncv}×${p.nmv}`,
          badges,
        })
      } else if (p.split === "eval" && showEval) {
        evalList.push({
          id: p.alias,
          code: p.alias,
          title: lang === "zh" ? p.title_zh : p.title,
          group: "eval",
          dims: `${p.ncv}×${p.nmv}`,
          badges,
        })
      }
    }

    if (showTrainGen) {
      for (const pr of catalog.priors) {
        const hay = `${pr.id} ${pr.title} ${pr.title_zh} ${pr.summary} ${pr.summary_zh}`.toLowerCase()
        if (q && !hay.includes(q)) continue
        trainGen.push({
          id: pr.id,
          code: pr.id,
          title: lang === "zh" ? pr.title_zh : pr.title,
          group: "train_gen",
          dims: priorDims,
          badges: [],
        })
      }
    }

    const groups: { key: "train_mech" | "train_gen" | "eval"; label: string; items: NavItem[] }[] = []
    if (trainMech.length > 0) {
      groups.push({
        key: "train_mech",
        label: tr(`Training · Mechanistic (${trainMech.length})`, `训练 · 机理场景 (${trainMech.length})`),
        items: trainMech,
      })
    }
    if (trainGen.length > 0) {
      groups.push({
        key: "train_gen",
        label: tr(`Training · Generated (${trainGen.length})`, `训练 · 生成场景 (${trainGen.length})`),
        items: trainGen,
      })
    }
    if (evalList.length > 0) {
      groups.push({
        key: "eval",
        label: tr(`Evaluation (${evalList.length})`, `评测 (${evalList.length})`),
        items: evalList,
      })
    }
    const total = trainMech.length + trainGen.length + evalList.length
    return { groups, total }
  }, [catalog.plants, catalog.priors, navFilter, trainSubFilter, navSearch, lang, priorDims, tr])

  const faultSpec = catalog.faults.find((f) => f.kind === faultKind) ?? catalog.faults[0]
  const activeFaultCount = session?.active_faults.filter((f) => f.status === "active").length ?? 0

  const anyOutside = displayTick ? displayTick.outside.some(Boolean) : false
  const statusPill = displayTick?.tripped
    ? { text: tr("INTERLOCK TRIP", "安全联锁跳车"), cls: "border-alarm/40 bg-alarm-bg text-alarm" }
    : displayTick?.failed
      ? { text: tr("NUMERICAL FAIL", "数值失效"), cls: "border-alarm/40 bg-alarm-bg text-alarm" }
      : activeFaultCount > 0
        ? { text: tr(`${activeFaultCount} FAULT ACTIVE`, `${activeFaultCount} 项故障激活`), cls: "border-alarm/40 bg-alarm-bg text-alarm" }
        : anyOutside
          ? { text: tr("OUT OF BAND", "带外偏离"), cls: "border-warn/40 bg-warn-bg text-warn" }
          : { text: tr("IN SPEC", "稳态在带"), cls: "border-ok/30 bg-ok-bg text-ok" }

  const navigatorContent = (
    <div className="flex h-full flex-col bg-surface">
      <div className="border-b px-3 py-2.5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold tracking-[0.06em] text-muted-foreground uppercase">
            {tr("Training & Evaluation", "训练与评测场景")}
          </span>
          <span className="num text-[11px] text-muted-foreground">{navGroups.total}</span>
        </div>
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <input
            value={navSearch}
            onChange={(e) => setNavSearch(e.target.value)}
            placeholder={tr("Search scenes...", "搜索训练或评测场景...")}
            className="w-full rounded-[4px] border bg-background py-1.5 pr-2.5 pl-8 text-[13px] text-foreground outline-none focus:border-ring"
          />
        </div>
        <div className="mt-2 grid grid-cols-3 gap-1">
          {(
            [
              ["all", tr(`All (${catalog.counts.train + catalog.counts.eval})`, `全部 (${catalog.counts.train + catalog.counts.eval})`)],
              ["train", tr(`Train (${catalog.counts.train})`, `训练 (${catalog.counts.train})`)],
              ["eval", tr(`Eval (${catalog.counts.eval})`, `评测 (${catalog.counts.eval})`)],
            ] as [NavFilter, string][]
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => {
                setNavFilter(k)
                if (k !== "train") setTrainSubFilter("all")
              }}
              className={`rounded-[3px] px-1.5 py-1 text-center text-[11px] leading-none transition-colors ${
                navFilter === k
                  ? "bg-foreground font-medium text-background"
                  : "border bg-background text-muted-foreground hover:text-foreground"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        {navFilter === "train" && (
          <div className="mt-1.5 grid grid-cols-3 gap-1">
            {(
              [
                ["all", tr("All Train", "全部训练")],
                ["mech", tr(`Mech (${catalog.counts.train_mech})`, `机理 (${catalog.counts.train_mech})`)],
                ["gen", tr(`Gen (${catalog.counts.train_gen})`, `生成 (${catalog.counts.train_gen})`)],
              ] as [TrainSubFilter, string][]
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setTrainSubFilter(k)}
                className={`rounded-[3px] px-1 py-1 text-center text-[11px] leading-none transition-colors ${
                  trainSubFilter === k
                    ? "border border-foreground/40 bg-accent font-medium text-foreground"
                    : "border bg-background text-muted-foreground hover:text-foreground"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="t0-scroll flex-1 overflow-y-auto">
        {navGroups.groups.map((grp) => (
          <div key={grp.key} className="border-b last:border-b-0">
            <div className="sticky top-0 z-10 border-b bg-surface/95 px-3 py-1.5 text-[11px] font-semibold text-muted-foreground backdrop-blur">
              {grp.label}
            </div>
            <div className="divide-y divide-border/70">
              {grp.items.map((it) => {
                const active = it.id === targetId || (plantMeta && it.code === plantMeta.alias)
                return (
                  <button
                    key={it.id}
                    type="button"
                    onClick={() => {
                      onTargetChange(it.id)
                      setMobileNavOpen(false)
                    }}
                    className={`flex w-full flex-col gap-0.5 px-3 py-2 text-left transition-colors ${
                      active
                        ? "bg-accent shadow-[inset_3px_0_0_#b2ed1d]"
                        : "bg-transparent hover:bg-background"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="num truncate text-[13px] font-semibold text-foreground">{it.code}</span>
                      <span className="num shrink-0 text-[11px] text-muted-foreground">{it.dims}</span>
                    </div>
                    <div className="truncate text-[12px] text-muted-foreground">{it.title}</div>
                    {it.badges.length > 0 && (
                      <div className="mt-0.5 flex flex-wrap gap-1">
                        {it.badges.map((b) => (
                          <span
                            key={b}
                            className={`rounded-[2px] px-1 py-px text-[10px] font-medium ${
                              b === "TRIP"
                                ? "bg-warn-bg text-warn"
                                : "bg-[#e9f2fc] text-[#2a78d6]"
                            }`}
                          >
                            {b}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                )
              })}
            </div>
          </div>
        ))}
      </div>

      {/* Selected Process Dossier */}
      <div className="border-t bg-background p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="num text-[12px] font-semibold text-foreground">
            {plantMeta?.alias ?? priorMeta?.id ?? targetId}
          </span>
          <button
            type="button"
            onClick={() => onOpenArena(targetId)}
            className="inline-flex items-center gap-0.5 text-[12px] font-medium text-[#2f6b00] hover:underline"
          >
            {tr("Compare in Arena", "去竞技场对比")}
            <ChevronRight className="size-3.5" />
          </button>
        </div>
        <p className="mt-1 line-clamp-2 text-[12px] leading-snug text-muted-foreground">
          {plantMeta
            ? lang === "zh"
              ? plantMeta.summary_zh
              : plantMeta.summary
            : priorMeta
              ? lang === "zh"
                ? priorMeta.summary_zh
                : priorMeta.summary
              : ""}
        </p>
        {plantMeta && (
          <div className="num mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
            <span>nx={plantMeta.nx}</span>
            <span>dt={fmtDt(plantMeta.dt)}</span>
            <span>{plantMeta.license}</span>
          </div>
        )}
      </div>
    </div>
  )

  return (
    <div className="flex h-[calc(100vh-80px)] flex-col overflow-hidden md:h-[calc(100vh-48px)]">
      {/* Main 3-Column Closed-Loop Workbench */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* LEFT COLUMN: Process Navigator (Desktop pinned, mobile slide-over) */}
        <aside className="hidden w-[268px] shrink-0 border-r lg:block">{navigatorContent}</aside>

        {mobileNavOpen && (
          <div className="fixed inset-0 z-50 flex bg-black/35 lg:hidden" onClick={() => setMobileNavOpen(false)}>
            <div className="relative h-full w-[280px] max-w-[85vw] border-r bg-surface" onClick={(e) => e.stopPropagation()}>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                className="absolute top-2 right-2 z-10 rounded-[4px] border bg-background p-1 text-muted-foreground"
                aria-label={tr("Close menu", "关闭")}
              >
                <X className="size-4" />
              </button>
              {navigatorContent}
            </div>
          </div>
        )}

        {/* CENTER COLUMN: Live Stage (Process Schematic / Topology / Matrix / X-Ray) + Synchronized Trend Deck */}
        <main className="t0-scroll flex min-w-0 flex-1 flex-col overflow-y-auto bg-background">
          {/* Stage Toolbar */}
          <div className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-2 border-b bg-background/95 px-4 py-2 backdrop-blur">
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setMobileNavOpen(true)}
                className="rounded-[4px] border px-2 py-1 text-[12px] font-medium text-foreground lg:hidden"
              >
                {tr("Plants", "装置")}
              </button>
              <button
                type="button"
                onClick={() => setMobileConsoleOpen(true)}
                className="rounded-[4px] border px-2 py-1 text-[12px] font-medium text-foreground xl:hidden"
              >
                {tr("Controls", "控制")}
              </button>
              <h2 className="num truncate text-[15px] font-semibold text-foreground">
                {plantMeta?.alias ?? targetId}
              </h2>
              <span className="hidden truncate text-[13px] text-muted-foreground sm:inline">
                {plantMeta
                  ? lang === "zh"
                    ? plantMeta.title_zh
                    : plantMeta.title
                  : priorMeta
                    ? lang === "zh"
                      ? priorMeta.title_zh
                      : priorMeta.title
                    : ""}
              </span>
              <span className={`num shrink-0 rounded-[3px] border px-2 py-0.5 text-[11px] font-semibold ${statusPill.cls}`}>
                {statusPill.text}
              </span>
              {session && session.metrics.window > 0 && (
                <span className="num rounded-[3px] border bg-surface px-1.5 py-0.5 text-[11px] text-muted-foreground">
                  W{session.metrics.window + 1}
                </span>
              )}
            </div>

            {/* Stage View Segmented Control */}
            <div className="flex items-center rounded-[4px] border bg-surface p-0.5 text-[12px]">
              {(
                [
                  ["schematic", tr("P&ID", "流程图"), session?.struct.schematic !== "universal"],
                  ["topology", tr("Topology", "拓扑流"), true],
                  ["matrix", tr("Gain K", "耦合矩阵"), true],
                  ["xray", tr("X-Ray", "真值透视"), true],
                ] as [StageView, string, boolean][]
              )
                .filter(([, , show]) => show)
                .map(([v, lbl]) => (
                  <button
                    key={v}
                    type="button"
                    onClick={() => setStageView(v)}
                    className={`rounded-[3px] px-2.5 py-1 font-medium transition-colors ${
                      stageView === v
                        ? "bg-foreground text-background"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
            </div>
          </div>

          {error && (
            <div className="mx-4 mt-3 flex items-center justify-between rounded-[4px] border border-alarm/30 bg-alarm-bg px-3 py-2 text-[13px] text-alarm">
              <span>{error}</span>
              <button type="button" onClick={() => setError(null)} className="text-xs underline">
                {tr("Dismiss", "关闭")}
              </button>
            </div>
          )}

          {/* LIVE PROCESS STAGE */}
          <section className="border-b px-4 py-3">
            <div className="overflow-hidden rounded-[4px] border bg-card">
              {loading && !session ? (
                <div className="flex h-[280px] items-center justify-center text-[13px] text-muted-foreground">
                  {tr("Compiling plant dynamics...", "正在编译装置机理方程...")}
                </div>
              ) : session ? (
                stageView === "matrix" ? (
                  <CouplingMatrixView
                    struct={session.struct}
                    xray={session.xray}
                    selectedCv={selectedCv}
                    selectedMv={selectedMv}
                    onSelectCv={setSelectedCv}
                    onSelectMv={setSelectedMv}
                    tr={tr}
                  />
                ) : stageView === "xray" ? (
                  <XRayPhysicsView
                    struct={session.struct}
                    tick={displayTick}
                    xray={session.xray}
                    tr={tr}
                  />
                ) : (
                  <div className="hmi-blueprint p-2">
                    <ProcessSchematic
                      struct={session.struct}
                      tick={displayTick}
                      xray={session.xray}
                      activeFaults={session.active_faults}
                      selectedCv={selectedCv}
                      selectedMv={selectedMv}
                      onSelectCv={setSelectedCv}
                      onSelectMv={setSelectedMv}
                      mode={stageView === "schematic" ? "schematic" : "topology"}
                      playing={playing}
                      tr={tr}
                    />
                  </div>
                )
              ) : null}
            </div>
          </section>

          {/* SYNCHRONIZED TREND DECK */}
          {session && (
            <section className="flex-1 px-4 py-3">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  {(
                    [
                      ["tracked", tr("Tracked CVs", "跟踪目标 CV")],
                      ["all_cv", tr(`All CVs (${session.struct.ncv})`, `全部 CV (${session.struct.ncv})`)],
                      ["mv", tr(`Actuators (${session.struct.nmv})`, `阀门 MV (${session.struct.nmv})`)],
                      ["loss", tr("Step Loss", "步进损失")],
                    ] as [TrendFilter, string][]
                  ).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setTrendFilter(k)}
                      className={`rounded-[4px] border px-2.5 py-1 text-[12px] font-medium transition-colors ${
                        trendFilter === k
                          ? "border-foreground bg-foreground text-background"
                          : "bg-background text-muted-foreground hover:bg-surface hover:text-foreground"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                <label className="flex cursor-pointer items-center gap-1.5 text-[12px] text-muted-foreground select-none">
                  <input
                    type="checkbox"
                    checked={showTrueOverlay}
                    onChange={(e) => setShowTrueOverlay(e.target.checked)}
                    className="accent-[#050b14]"
                  />
                  {tr("Overlay true y (X-Ray)", "叠加物理真值 (X-Ray)")}
                </label>
              </div>

              <div className="grid gap-3 md:grid-cols-2">
                {(trendFilter === "tracked" || trendFilter === "all_cv") &&
                  session.struct.rows
                    .filter((r) => trendFilter === "all_cv" || r.role === "tracked")
                    .map((row) => {
                      const i = row.slot
                      const yMeas = history.map((h) => h.y_meas[i])
                      const yTrue = history.map((h) => h.y_true[i])
                      const refArr = row.role === "tracked" ? history.map((h) => h.ref[i]) : undefined
                      const okLo = row.role === "tracked" ? history.map((h) => h.ok_lo[i]) : undefined
                      const okHi = row.role === "tracked" ? history.map((h) => h.ok_hi[i]) : undefined
                      const limLo = history.map((h) => h.lo[i])
                      const limHi = history.map((h) => h.hi[i])

                      return (
                        <TrendCard
                          key={row.slot}
                          title={row.name}
                          subtitle={
                            row.role === "tracked"
                              ? `±${fmtNum(row.band)}${row.unit ? ` ${row.unit}` : ""}`
                              : row.role.toUpperCase()
                          }
                          unit={row.unit}
                          liveValue={displayTick?.y_meas[i]}
                          liveWarn={displayTick?.outside[i]}
                          liveAlarm={displayTick ? !displayTick.known[i] : false}
                          highlighted={selectedCv === i}
                          nTotal={Math.max(history.length, Math.min(horizon, Math.max(80, history.length + 20)))}
                          dtS={session.struct.dt_s}
                          cursorIdx={displayIdx}
                          onScrub={(idx) => {
                            setPlaying(false)
                            setScrubIdx(idx)
                          }}
                          onSelect={() => setSelectedCv(selectedCv === i ? null : i)}
                          series={[
                            { id: "meas", label: "y_meas", values: yMeas, color: "#050b14", width: 1.7 },
                            ...(showTrueOverlay
                              ? [{ id: "true", label: "y_true", values: yTrue, color: "#2a78d6", dashed: true, width: 1.3 }]
                              : []),
                          ]}
                          refLine={refArr}
                          okLo={okLo}
                          okHi={okHi}
                          limLo={limLo}
                          limHi={limHi}
                          events={session.events}
                          tr={tr}
                        />
                      )
                    })}

                {trendFilter === "mv" &&
                  session.struct.mvs.map((mv) => {
                    const j = mv.slot
                    return (
                      <TrendCard
                        key={mv.slot}
                        title={mv.name}
                        subtitle={`${fmtNum(mv.u_lo)}–${fmtNum(mv.u_hi)} · slew ${fmtNum(mv.slew)}`}
                        unit={mv.unit}
                        liveValue={displayTick?.u_act[j]}
                        highlighted={selectedMv === j}
                        nTotal={Math.max(history.length, Math.min(horizon, Math.max(80, history.length + 20)))}
                        dtS={session.struct.dt_s}
                        cursorIdx={displayIdx}
                        onScrub={(idx) => {
                          setPlaying(false)
                          setScrubIdx(idx)
                        }}
                        onSelect={() => setSelectedMv(selectedMv === j ? null : j)}
                        series={[
                          { id: "u_act", label: "u_act", values: history.map((h) => h.u_act[j]), color: "#2a78d6", width: 1.8 },
                          {
                            id: "u_cmd",
                            label: "u_cmd",
                            values: history.map((h) => h.u_cmd[j]),
                            color: "#8b9096",
                            dashed: true,
                            width: 1.2,
                          },
                        ]}
                        limLo={history.map((h) => h.u_lo[j])}
                        limHi={history.map((h) => h.u_hi[j])}
                        events={session.events}
                        tr={tr}
                      />
                    )
                  })}

                {trendFilter === "loss" && (
                  <>
                    <TrendCard
                      title={tr("Huber Control Loss", "Huber 控制损失")}
                      subtitle={tr("Total (Track + Zone + Move)", "总损失（跟踪 + 约束 + 动作）")}
                      liveValue={displayTick?.loss}
                      liveWarn={(displayTick?.loss ?? 0) > 2}
                      nTotal={Math.max(history.length, Math.min(horizon, Math.max(80, history.length + 20)))}
                      dtS={session.struct.dt_s}
                      cursorIdx={displayIdx}
                      onScrub={(idx) => {
                        setPlaying(false)
                        setScrubIdx(idx)
                      }}
                      series={[
                        { id: "loss", label: "loss", values: history.map((h) => h.loss), color: "#050b14", width: 1.8 },
                        { id: "track", label: "track", values: history.map((h) => h.track), color: "#2a78d6", width: 1.2, opacity: 0.75 },
                        { id: "zone", label: "zone", values: history.map((h) => h.zone), color: "#eb6834", width: 1.2, opacity: 0.75 },
                      ]}
                      events={session.events}
                      tr={tr}
                    />
                    <TrendCard
                      title={tr("True Quadratic Cost", "真实二次型代价")}
                      subtitle={tr("Evaluation quadratic cost", "评价二次代价")}
                      liveValue={displayTick?.cost}
                      nTotal={Math.max(history.length, Math.min(horizon, Math.max(80, history.length + 20)))}
                      dtS={session.struct.dt_s}
                      cursorIdx={displayIdx}
                      onScrub={(idx) => {
                        setPlaying(false)
                        setScrubIdx(idx)
                      }}
                      series={[
                        { id: "cost", label: "cost", values: history.map((h) => h.cost), color: "#585c62", width: 1.7 },
                      ]}
                      events={session.events}
                      tr={tr}
                    />
                  </>
                )}
              </div>
            </section>
          )}
        </main>

        {/* RIGHT COLUMN: Controller & Live Intervention Console (pinned xl+, slide-over drawer below xl) */}
        {mobileConsoleOpen && (
          <div
            className="fixed inset-0 z-40 bg-black/30 xl:hidden"
            onClick={() => setMobileConsoleOpen(false)}
          />
        )}
        <aside
          className={`t0-scroll w-[320px] max-w-[90vw] shrink-0 flex-col overflow-y-auto border-l bg-surface ${
            mobileConsoleOpen
              ? "fixed inset-y-0 right-0 z-50 flex shadow-[var(--shadow-popover)] xl:static xl:z-auto xl:shadow-none"
              : "hidden xl:flex"
          }`}
        >
          {mobileConsoleOpen && (
            <div className="flex items-center justify-between border-b bg-background px-3 py-2 xl:hidden">
              <span className="text-[12px] font-semibold">{tr("Controller & Intervention", "控制器与实时干预")}</span>
              <button
                type="button"
                onClick={() => setMobileConsoleOpen(false)}
                className="rounded-[4px] border p-1 text-muted-foreground"
                aria-label={tr("Close console", "关闭控制台")}
              >
                <X className="size-3.5" />
              </button>
            </div>
          )}
          {/* KPI Telemetry Strip */}
          <div className="grid grid-cols-2 gap-px border-b bg-border">
            <div className="bg-background px-3 py-2.5">
              <div className="text-[11px] text-muted-foreground">{tr("Mean Loss", "平均损失")}</div>
              <div className="num text-[17px] font-semibold text-foreground">
                {session ? fmtNum(session.metrics.mean_loss, 3) : "—"}
              </div>
            </div>
            <div className="bg-background px-3 py-2.5">
              <div className="text-[11px] text-muted-foreground">{tr("In-Spec", "在带率")}</div>
              <div
                className={`num text-[17px] font-semibold ${
                  (session?.metrics.in_spec_pct ?? 100) >= 90 ? "text-ok" : "text-warn"
                }`}
              >
                {session ? `${fmtNum(session.metrics.in_spec_pct, 1)}%` : "—"}
              </div>
            </div>
            <div className="bg-background px-3 py-2.5">
              <div className="text-[11px] text-muted-foreground">{tr("Safety", "安全联锁")}</div>
              <div
                className={`num text-[14px] font-semibold ${
                  !session ? "text-muted-foreground" : session.metrics.safe ? "text-ok" : "text-alarm"
                }`}
              >
                {!session
                  ? "—"
                  : session.metrics.tripped
                    ? tr("TRIPPED", "已跳车")
                    : session.metrics.failed
                      ? tr("FAILED", "已失效")
                      : tr("SAFE 100%", "安全 100%")}
              </div>
            </div>
            <div className="bg-background px-3 py-2.5">
              <div className="text-[11px] text-muted-foreground">{tr("Sim Clock", "仿真时钟")}</div>
              <div className="num text-[14px] font-semibold text-foreground">
                {displayTick ? fmtClock(displayTick.t_s) : "00:00"}
              </div>
            </div>
          </div>

          {/* Controller Selector */}
          <div className="border-b bg-background p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-[0.06em] text-muted-foreground uppercase">
                {tr("Active Controller", "当前控制器")}
              </span>
              {session?.controller_privileged && (
                <span className="rounded-[3px] border border-warn/40 bg-warn-bg px-1.5 py-px text-[10px] font-semibold text-warn">
                  {tr("PRIVILEGED", "特权参照")}
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {catalog.controllers.map((c) => {
                const active = controllerId === c.id
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => void handleSwitchController(c.id)}
                    title={lang === "zh" ? c.description_zh : c.description}
                    className={`rounded-[4px] border px-2 py-1.5 text-left text-[12px] transition-colors ${
                      active
                        ? "border-foreground bg-foreground font-semibold text-background"
                        : "bg-surface text-foreground hover:bg-background"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate">{lang === "zh" ? c.label_zh : c.label}</span>
                      {active && <span className="size-1.5 shrink-0 rounded-full bg-highlight" />}
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Console Sub-Tabs: Actuators | Faults | Setpoint | Config */}
          <div className="grid grid-cols-4 border-b bg-background text-[12px]">
            {(
              [
                ["actuators", tr("Valves", "阀门"), SlidersHorizontal],
                ["faults", tr("Faults", "故障"), ShieldAlert],
                ["nudge", tr("Nudge", "调参"), Zap],
                ["config", tr("Setup", "配置"), Layers],
              ] as const
            ).map(([k, lbl, Icon]) => (
              <button
                key={k}
                type="button"
                onClick={() => setConsoleTab(k)}
                className={`flex flex-col items-center gap-0.5 border-b-2 py-2 font-medium transition-colors ${
                  consoleTab === k
                    ? "border-[#b2ed1d] bg-surface text-foreground"
                    : "border-transparent text-muted-foreground hover:text-foreground"
                }`}
              >
                <Icon className="size-3.5" />
                <span>{lbl}</span>
              </button>
            ))}
          </div>

          <div className="flex-1 p-3">
            {/* TAB 1: Direct MV Actuators */}
            {consoleTab === "actuators" && session && (
              <div className="flex flex-col gap-2.5">
                <div className="flex items-center justify-between text-[12px] text-muted-foreground">
                  <span>
                    {controllerId === "manual"
                      ? tr("Drag sliders to command valves directly.", "拖动滑块直接手操阀门。")
                      : tr("Move any slider to take manual control.", "拖动任意滑块将切换为手操模式。")}
                  </span>
                </div>
                {session.struct.mvs.map((mv, j) => {
                  const uAct = displayTick?.u_act[j] ?? 0
                  const lo = displayTick?.u_lo[j] ?? mv.u_lo
                  const hi = displayTick?.u_hi[j] ?? mv.u_hi
                  const curVal = manualTargets[j] ?? uAct
                  return (
                    <div
                      key={mv.slot}
                      className={`rounded-[4px] border bg-background p-2.5 ${
                        selectedMv === j ? "border-[#73b200] shadow-[inset_3px_0_0_#b2ed1d]" : ""
                      }`}
                    >
                      <div className="mb-1 flex items-center justify-between">
                        <span className="num text-[12px] font-semibold text-foreground">{mv.name}</span>
                        <span className="num text-[12px] font-medium text-foreground">
                          {fmtNum(uAct)} {mv.unit}
                        </span>
                      </div>
                      <input
                        type="range"
                        className="t0-slider w-full"
                        min={lo}
                        max={hi}
                        step={(hi - lo) / 100 || 0.01}
                        value={Math.max(lo, Math.min(hi, curVal))}
                        onChange={(e) => {
                          const v = Number(e.target.value)
                          const next = [...manualTargets]
                          next[j] = v
                          setManualTargets(next)
                          if (controllerId !== "manual") {
                            void handleSwitchController("manual")
                          }
                          if (!playing) {
                            void doStep(1, next)
                          }
                        }}
                      />
                      <div className="num mt-1 flex justify-between text-[11px] text-muted-foreground">
                        <span>{fmtNum(lo)}</span>
                        <span>slew ±{fmtNum(mv.slew)}</span>
                        <span>{fmtNum(hi)}</span>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}

            {/* TAB 2: Live Declarative Fault Injection */}
            {consoleTab === "faults" && session && (
              <div className="flex flex-col gap-3">
                <div className="rounded-[4px] border bg-background p-3">
                  <label className="mb-1 block text-[12px] font-medium text-foreground">
                    {tr("Fault Kind (FaultSpec)", "故障类型（FaultSpec）")}
                  </label>
                  <select
                    value={faultKind}
                    onChange={(e) => {
                      const fk = e.target.value
                      setFaultKind(fk)
                      setFaultSlot(0)
                      const found = catalog.faults.find((f) => f.kind === fk)
                      if (found) {
                        setFaultDur(found.default_dur)
                        setFaultParam(found.default_param)
                      }
                    }}
                    className="mb-2.5 w-full rounded-[4px] border bg-surface px-2.5 py-1.5 text-[13px]"
                  >
                    {catalog.faults.map((f) => (
                      <option key={f.kind} value={f.kind}>
                        {lang === "zh" ? f.label_zh : f.label}
                      </option>
                    ))}
                  </select>

                  <label className="mb-1 block text-[12px] font-medium text-foreground">
                    {faultSpec.target === "mv" ? tr("Target Actuator (MV)", "目标阀门 (MV)") : tr("Target Sensor (CV)", "目标传感器 (CV)")}
                  </label>
                  <select
                    value={faultSlot}
                    onChange={(e) => setFaultSlot(Number(e.target.value))}
                    className="mb-2.5 w-full rounded-[4px] border bg-surface px-2.5 py-1.5 text-[13px]"
                  >
                    {(faultSpec.target === "mv" ? session.struct.mvs : session.struct.rows).map((ch) => (
                      <option key={ch.slot} value={ch.slot}>
                        {ch.name}
                      </option>
                    ))}
                  </select>

                  <div className="mb-2.5 grid grid-cols-2 gap-2">
                    <div>
                      <label className="mb-1 block text-[11px] text-muted-foreground">
                        {tr("Duration (steps)", "持续步数")}
                      </label>
                      <input
                        type="number"
                        min={5}
                        max={200}
                        value={faultDur}
                        onChange={(e) => setFaultDur(Number(e.target.value))}
                        className="num w-full rounded-[4px] border bg-surface px-2 py-1 text-[13px]"
                      />
                    </div>
                    {faultSpec.param_label && (
                      <div>
                        <label className="mb-1 block text-[11px] text-muted-foreground">{faultSpec.param_label}</label>
                        <input
                          type="number"
                          step="0.05"
                          value={faultParam}
                          onChange={(e) => setFaultParam(Number(e.target.value))}
                          className="num w-full rounded-[4px] border bg-surface px-2 py-1 text-[13px]"
                        />
                      </div>
                    )}
                  </div>

                  <p className="mb-3 text-[12px] text-muted-foreground">
                    {lang === "zh" ? faultSpec.description_zh : faultSpec.description}
                  </p>

                  <button
                    type="button"
                    onClick={() => void handleInjectFault()}
                    className="flex w-full items-center justify-center gap-1.5 rounded-[4px] bg-foreground py-2 text-[13px] font-medium text-background transition-opacity hover:opacity-90"
                  >
                    <AlertTriangle className="size-3.5 text-highlight" />
                    {tr(`Inject at k=${session.metrics.k}`, `在 k=${session.metrics.k} 注入故障`)}
                  </button>
                </div>

                {/* Active Faults Feed */}
                <div className="rounded-[4px] border bg-background p-2.5">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[12px] font-semibold">
                      {tr("Active / Scheduled Faults", "已挂接故障槽")}
                    </span>
                    {session.active_faults.length > 0 && (
                      <button
                        type="button"
                        onClick={() => void handleClearFaults()}
                        className="text-[11px] text-alarm hover:underline"
                      >
                        {tr("Clear all", "清空")}
                      </button>
                    )}
                  </div>
                  {session.active_faults.length === 0 ? (
                    <p className="text-[12px] text-muted-foreground">{tr("No active faults.", "当前无注入故障。")}</p>
                  ) : (
                    <div className="flex flex-col gap-1.5">
                      {session.active_faults.map((f) => (
                        <div
                          key={f.slot}
                          className={`flex items-center justify-between rounded-[3px] border px-2 py-1 text-[12px] ${
                            f.status === "active"
                              ? "border-alarm/40 bg-alarm-bg text-alarm"
                              : "bg-surface text-muted-foreground"
                          }`}
                        >
                          <span className="num font-semibold">{f.kind}</span>
                          <span className="num text-[11px]">
                            k={f.k0}..{f.k_end} ({f.status})
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* TAB 3: Live Setpoint Nudge */}
            {consoleTab === "nudge" && session && (
              <div className="flex flex-col gap-2.5">
                <p className="text-[12px] text-muted-foreground">
                  {tr(
                    "Push any tracked CV setpoint up or down in real time to observe closed-loop disturbance response.",
                    "实时微调任意被控目标设定值，立即观察闭环响应与交叉耦合。"
                  )}
                </p>
                {session.struct.rows
                  .filter((r) => r.role === "tracked")
                  .map((r) => (
                    <div key={r.slot} className="rounded-[4px] border bg-background p-2.5">
                      <div className="mb-1.5 flex items-center justify-between">
                        <span className="num text-[12px] font-semibold">{r.name}</span>
                        <span className="num text-[11px] text-muted-foreground">
                          SP {fmtNum(displayTick?.ref[r.slot])} {r.unit}
                        </span>
                      </div>
                      <div className="grid grid-cols-4 gap-1">
                        {[-2, -1, 1, 2].map((d) => (
                          <button
                            key={d}
                            type="button"
                            onClick={() => void handleNudge(r.slot, d)}
                            className="num rounded-[3px] border bg-surface py-1 text-[12px] font-medium hover:border-foreground hover:bg-accent"
                          >
                            {d > 0 ? `+${d}σ` : `${d}σ`}
                          </button>
                        ))}
                      </div>
                    </div>
                  ))}
              </div>
            )}

            {/* TAB 4: Episode Setup */}
            {consoleTab === "config" && (
              <div className="flex flex-col gap-3 rounded-[4px] border bg-background p-3 text-[13px]">
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="mb-1 block text-[11px] text-muted-foreground">{tr("Seed", "随机种子")}</label>
                    <input
                      type="number"
                      min={0}
                      max={999999}
                      value={seed}
                      onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
                      className="num w-full rounded-[4px] border bg-surface px-2 py-1"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] text-muted-foreground">{tr("Horizon", "窗口步数")}</label>
                    <select
                      value={horizon}
                      onChange={(e) => setHorizon(Number(e.target.value))}
                      className="num w-full rounded-[4px] border bg-surface px-2 py-1"
                    >
                      {[120, 240, 360, 720].map((h) => (
                        <option key={h} value={h}>
                          {h}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {session?.source_kind === "prior" && (
                  <div>
                    <label className="mb-1 block text-[11px] text-muted-foreground">{tr("Generated Scene Scale", "生成场景规模")}</label>
                    <select
                      value={priorDims}
                      onChange={(e) => setPriorDims(e.target.value)}
                      className="num w-full rounded-[4px] border bg-surface px-2 py-1"
                    >
                      <option value="12x5">12×5</option>
                      <option value="24x10">24×10</option>
                    </select>
                  </div>
                )}

                <label className="flex cursor-pointer items-center justify-between">
                  <span className="text-[12px]">{tr("Unpaired (blind pairing=0)", "盲配对消融 (unpaired)")}</span>
                  <input
                    type="checkbox"
                    checked={unpaired}
                    onChange={(e) => setUnpaired(e.target.checked)}
                    className="accent-[#050b14]"
                  />
                </label>

                <label className="flex cursor-pointer items-center justify-between">
                  <span className="text-[12px]">{tr("Permute CV/MV slots", "随机置换通道顺序")}</span>
                  <input
                    type="checkbox"
                    checked={permuteSlots}
                    onChange={(e) => setPermuteSlots(e.target.checked)}
                    className="accent-[#050b14]"
                  />
                </label>

                <button
                  type="button"
                  onClick={() => void initSession()}
                  className="rounded-[4px] border bg-surface py-1.5 text-[12px] font-medium hover:bg-accent"
                >
                  {tr("Rebuild Episode", "重建回合")}
                </button>
              </div>
            )}

            {/* Scheduled Events Mini-List */}
            {session && session.events.length > 0 && (
              <div className="mt-3 rounded-[4px] border bg-background p-2.5">
                <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold tracking-[0.04em] text-muted-foreground uppercase">
                  <Activity className="size-3" />
                  {tr("Episode Events", "本窗口事件表")}
                </div>
                <div className="flex flex-col gap-1">
                  {session.events.map((ev, idx) => {
                    const reached = (displayTick?.k ?? 0) >= ev.k
                    const col = EVENT_COLORS[ev.cat] || "#585c62"
                    return (
                      <button
                        key={`${ev.k}-${idx}`}
                        type="button"
                        onClick={() => {
                          if (ev.k < history.length) {
                            setPlaying(false)
                            setScrubIdx(ev.k)
                          }
                        }}
                        className={`flex items-center justify-between gap-2 rounded-[3px] px-1.5 py-1 text-left text-[12px] transition-colors ${
                          reached ? "bg-surface text-foreground hover:bg-accent" : "text-muted-foreground"
                        }`}
                      >
                        <span className="flex min-w-0 items-center gap-1.5">
                          <span
                            className="num grid size-4 shrink-0 place-items-center rounded-full text-[10px] font-semibold text-white"
                            style={{ backgroundColor: col }}
                          >
                            {idx + 1}
                          </span>
                          <span className="truncate">{lang === "zh" ? ev.label_zh : ev.label}</span>
                        </span>
                        <span className="num shrink-0 text-[11px] text-muted-foreground">k={ev.k}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* PINNED BOTTOM TRANSPORT & EVENT TIMELINE BAR */}
      <footer className="flex h-[54px] shrink-0 items-center gap-3 border-t bg-background px-3 sm:px-4">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            disabled={!session || session.metrics.done}
            className="inline-flex h-8 items-center gap-1.5 rounded-[4px] bg-foreground px-3 text-[13px] font-medium text-background transition-opacity hover:opacity-90 disabled:opacity-40"
          >
            {playing ? <Pause className="size-3.5 text-highlight" /> : <Play className="size-3.5 text-highlight" />}
            <span className="hidden sm:inline">{playing ? tr("Pause", "暂停") : tr("Run", "运行")}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setPlaying(false)
              void doStep(1)
            }}
            disabled={!session || session.metrics.done}
            title={tr("Step +1 (→)", "单步 +1 (→)")}
            className="inline-flex h-8 items-center gap-1 rounded-[4px] border bg-background px-2.5 text-[12px] font-medium hover:bg-surface disabled:opacity-40"
          >
            <StepForward className="size-3.5" />
            <span className="num">+1</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setPlaying(false)
              void doStep(10)
            }}
            disabled={!session || session.metrics.done}
            title={tr("Step +10 (Shift+→)", "快进 +10 步 (Shift+→)")}
            className="hidden h-8 items-center gap-1 rounded-[4px] border bg-background px-2.5 text-[12px] font-medium hover:bg-surface disabled:opacity-40 sm:inline-flex"
          >
            <FastForward className="size-3.5" />
            <span className="num">+10</span>
          </button>

          <button
            type="button"
            onClick={() => void initSession()}
            title={tr("Reset episode (R)", "重置回合 (R)")}
            className="inline-flex size-8 items-center justify-center rounded-[4px] border bg-background hover:bg-surface"
          >
            <RotateCcw className="size-3.5" />
          </button>

          <button
            type="button"
            onClick={() => void handleNextWindow()}
            disabled={!session}
            title={tr("Continue to next own-stay window (hflash.resume)", "延续至下一运行窗口 (own-stay)")}
            className="hidden h-8 items-center gap-1 rounded-[4px] border bg-background px-2.5 text-[12px] font-medium hover:bg-accent md:inline-flex"
          >
            <span>{tr("Next Win", "下一窗口")}</span>
            <ChevronRight className="size-3.5" />
          </button>
        </div>

        {/* Synchronized Timeline Scrubber with Event Pins */}
        <div className="relative flex min-w-[100px] flex-1 flex-col justify-center">
          <div className="relative flex h-6 items-center">
            <input
              type="range"
              className="t0-slider w-full"
              min={0}
              max={Math.max(1, history.length - 1)}
              value={displayIdx}
              onChange={(e) => {
                setPlaying(false)
                setScrubIdx(Number(e.target.value))
              }}
              aria-label={tr("Timeline scrub", "时间轴进度")}
            />
            {session?.events.map((ev, idx) => {
              const denom = Math.max(1, history.length - 1)
              if (ev.k > denom) return null
              const pct = (ev.k / denom) * 100
              return (
                <span
                  key={`pin-${ev.k}-${idx}`}
                  style={{ left: `${pct.toFixed(1)}%`, backgroundColor: EVENT_COLORS[ev.cat] || "#585c62" }}
                  className="pointer-events-none absolute top-0.5 h-2 w-1 -translate-x-1/2 rounded-[1px]"
                />
              )
            })}
          </div>
        </div>

        {/* Speed + Tabular Telemetry Readout */}
        <div className="flex shrink-0 items-center gap-2.5">
          <div className="hidden items-center rounded-[4px] border bg-surface p-0.5 sm:flex">
            {([1, 4, 16] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => setSpeed(sp)}
                className={`num rounded-[3px] px-2 py-0.5 text-[11px] font-medium ${
                  speed === sp ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {sp}×
              </button>
            ))}
          </div>
          <div className="num text-right text-[12px] leading-tight">
            <div className="font-semibold text-foreground">
              k={displayTick?.k ?? 0}
              <span className="font-normal text-muted-foreground">/{horizon}</span>
            </div>
            <div className="text-[11px] text-muted-foreground">
              {displayTick ? fmtClock(displayTick.t_s) : "00:00"}
            </div>
          </div>
        </div>
      </footer>
    </div>
  )
}
