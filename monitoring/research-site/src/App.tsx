import * as React from "react"
import { ChevronDown, ExternalLink, Languages } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Skeleton } from "@/components/ui/skeleton"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Stat, StatusBadge } from "@/components/site"
import { useLang, type Tr } from "@/lib/i18n"
import { useJSON, type ExamTable, type Progress } from "@/lib/data"
import { brief, when } from "@/lib/format"
import { Now } from "@/sections/Now"
import { Insights } from "@/sections/Insights"
import { Method } from "@/sections/Method"
import { Heuristic } from "@/sections/Heuristic"
import { Exam } from "@/sections/Exam"

/* where the model is published: the notes' links (Hugging Face, ModelScope), or the single url of older notes */
const modelLinks = (m: NonNullable<Progress["model"]>) => m.links?.length ? m.links : [{ name: "Hugging Face", url: m.url }]

const parseScore = (s: string | undefined) => {
  if (!s?.trim()) return null
  const v = Number(s.trim().replace(/^−/, "-"))
  return Number.isFinite(v) ? v : null
}

function rowVal(t: ExamTable | undefined, key: string, colIdx: number) {
  return parseScore(t?.rows.find((r) => r.key === key)?.v[colIdx])
}

function rowMean(t: ExamTable | undefined, key: string) {
  const vs = (t?.rows.find((r) => r.key === key)?.v || []).map(parseScore).filter((v): v is number => v != null)
  return vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : null
}

function pairedMeans(t: ExamTable | undefined, keyA: string, keyB: string) {
  const rowA = t?.rows.find((r) => r.key === keyA)?.v || []
  const rowB = t?.rows.find((r) => r.key === keyB)?.v || []
  const n = Math.min(rowA.length, rowB.length)
  const pairs: [number, number][] = []
  for (let i = 0; i < n; i++) {
    const a = parseScore(rowA[i])
    const b = parseScore(rowB[i])
    if (a != null && b != null) pairs.push([a, b])
  }
  if (!pairs.length) return { count: 0, a: null as number | null, b: null as number | null }
  return {
    count: pairs.length,
    a: pairs.reduce((s, p) => s + p[0], 0) / pairs.length,
    b: pairs.reduce((s, p) => s + p[1], 0) / pairs.length,
  }
}

function findCol(t: ExamTable | undefined, needle: string) {
  if (!t) return -1
  return t.cols.findIndex(([en]) => en.toLowerCase().includes(needle))
}

function HeroScoreboard({ p, tr }: { p: Progress | null; tr: Tr }) {
  if (!p) {
    return (
      <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
        {[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-[88px] rounded-[10px]" />)}
      </div>
    )
  }
  const tables = p.tables || []
  const tMain = tables.find((t) => t.chart && !t.dots && !t.compare && t.cols.length >= 5)
  const iInd = findCol(tMain, "industrial")
  const iShift = findCol(tMain, "drift") >= 0 ? findCol(tMain, "drift") : findCol(tMain, "shift")

  const indNet = iInd >= 0 ? rowVal(tMain, "net", iInd) : null
  const indMpc = iInd >= 0 ? rowVal(tMain, "dmc", iInd) : null
  const shiftNet = iShift >= 0 ? rowVal(tMain, "net", iShift) : null
  const shiftMpc = iShift >= 0 ? rowVal(tMain, "dmc", iShift) : null
  const meanNet = rowMean(tMain, "net")
  const paired = pairedMeans(tMain, "net", "dmc")
  const nTracks = tMain?.cols.length ?? 0

  if (indNet == null && shiftNet == null && meanNet == null && paired.a == null) return null

  return (
    <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
      {meanNet != null && (
        <Stat
          value={meanNet.toFixed(2)}
          unit={tr("100% safe", "100% 安全")}
          label={tr(
            `${nTracks}-track AIOGym Bench v2 overall mean`,
            `${nTracks} 赛道 AIOGym Bench v2 总均分`,
          )}
        />
      )}
      {paired.a != null && paired.b != null && (
        <Stat
          value={paired.a.toFixed(2)}
          unit={`vs ${paired.b.toFixed(2)}`}
          label={tr(
            `Paired ${paired.count}-track mean (vs. Static-model MPC)`,
            `${paired.count} 条同卷可比赛道均分（对照静态模型 MPC）`,
          )}
        />
      )}
      {indNet != null && (
        <Stat
          value={indNet.toFixed(2)}
          unit="/ 100"
          label={tr(
            `6 industrial mechanistic plants (Static-model MPC ${indMpc?.toFixed(2) ?? "—"})`,
            `6 套工业机理装置（静态模型 MPC ${indMpc?.toFixed(2) ?? "—"}）`,
          )}
        />
      )}
      {shiftNet != null && (
        <Stat
          value={shiftNet.toFixed(2)}
          unit={shiftMpc != null ? `vs ${shiftMpc.toFixed(2)}` : undefined}
          label={tr(
            `Permanent drift 12×5 (Static-model MPC ${shiftMpc?.toFixed(2) ?? "—"})`,
            `永久漂移 12×5（静态模型 MPC ${shiftMpc?.toFixed(2) ?? "—"}）`,
          )}
        />
      )}
    </div>
  )
}

export function App() {
  const { tr, pick, lang } = useLang()
  const { data: p, error } = useJSON<Progress>("progress.json")
  const latest = p?.timeline?.[0]
  // The static entry page has no section anchors until React mounts. Account
  // for the changing height of live training content above a shared HL link.
  React.useLayoutEffect(() => {
    if (window.location.hash !== "#hl") return
    const section = document.getElementById("hl")
    if (!section) return
    const align = () => {
      if (window.location.hash === "#hl") section.scrollIntoView({ behavior: "instant" })
    }
    const observer = new ResizeObserver(align)
    for (const child of document.querySelectorAll("main > section")) {
      if (child === section) break
      observer.observe(child)
    }
    const stop = () => observer.disconnect()
    const events = ["pointerdown", "touchstart", "wheel", "keydown", "hashchange"]
    events.forEach(event => window.addEventListener(event, stop, { once: true }))
    const timer = window.setTimeout(stop, 10000)
    align()
    return () => {
      stop()
      window.clearTimeout(timer)
      events.forEach(event => window.removeEventListener(event, stop))
    }
  }, [])
  return (
    <TooltipProvider delayDuration={200}>
      <a href="#tasks" className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-background focus:px-3 focus:py-2">{tr("Skip to content", "跳到正文")}</a>
      <Header p={p} />
      <main className="mx-auto max-w-[1200px] px-4 sm:px-6">
        <section aria-label={tr("Overview", "项目概览")} className="mt-6 flex flex-col gap-4 rounded-[10px] border bg-surface p-4 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            {p ? <StatusBadge>{pick(p.status, "pill")}</StatusBadge> : error ? <span className="text-sm text-alarm">{tr("Progress data unavailable. Reload the page.", "进展数据不可用，请刷新页面。")}</span> : <Skeleton className="h-6 w-64" />}
            {p?.model && <span className="num text-[13px] text-muted-foreground">{tr("Public weights", "公开权重")}: <span className="text-foreground">{p.model.repo}</span></span>}
          </div>

          <div className="max-w-[920px]">
            <h1 className="text-xl font-semibold tracking-tight sm:text-2xl">
              {tr("One pure-neural controller for unfamiliar industrial plants", "一个通用纯神经网络，直接控制陌生工业装置")}
            </h1>
            <p className="mt-1.5 text-sm leading-relaxed text-foreground/80">
              {tr(
                "One shared neural network controls multivariable industrial processes directly from operating history and real-time readings—without step tests, system identification, or an online MPC solver. Below are live training progress, network architecture, training method, and AIOGym Bench scores compared against static-model MPC.",
                "单一共享神经网络直接根据运行历史与实时仪表读数调节多变量工业过程，无需阶跃测试、系统辨识或在线 MPC 求解器。下方展示实时训练进展、网络架构、训练方法，以及在 AIOGym Bench 上与静态模型 MPC 的跑分对照。",
              )}
            </p>
            <a href="#hl" className="mt-2 inline-flex items-center gap-1 text-sm font-medium text-ok underline-offset-4 hover:underline">
              {tr("Explore HL-AIO, our non-neural controller →", "另一条研究路线 · 不用神经网络的 HL-AIO →")}
            </a>
          </div>

          <dl className="grid gap-2 text-[13px] text-foreground/85 sm:grid-cols-3">
            <div className="rounded-[8px] border bg-card px-3 py-2">
              <dt className="font-semibold text-foreground">{tr("Research direction", "研究方向")}</dt>
              <dd className="mt-0.5 text-muted-foreground">{tr("Universal pure-neural APC: one shared network across plant sizes (1×1 to 48×20) outputting bounded joint MV moves directly.", "通用纯神经先进过程控制（APC）：一套共享权重跨规模适配 1×1 至 48×20 装置，直接输出限幅操纵量增量。")}</dd>
            </div>
            <div className="rounded-[8px] border bg-card px-3 py-2">
              <dt className="font-semibold text-foreground">{tr("Public release · AIO M.2.30M.OmniPlan", "公开模型 · AIO M.2.30M.OmniPlan")}</dt>
              <dd className="mt-0.5 text-muted-foreground">{tr("30.4M pure-neural checkpoint (no online solver at deploy), 100% safe across all 11 official AIOGym Bench v2 tracks and 14 held-out mechanistic plants.", "3040 万参数纯神经权重（部署态无在线求解器），在全部 11 条正式 AIOGym Bench v2 赛道与 14 套留出机理装置均保持 100% 安全。")}</dd>
            </div>
            <div className="rounded-[8px] border bg-card px-3 py-2">
              <dt className="font-semibold text-foreground">{tr("Benchmark & separation", "跑分标准与隔离")}</dt>
              <dd className="mt-0.5 text-muted-foreground">{tr("Official 11-track AIOGym Bench v2 sets 0 = Hold and 100 = causal oracle MPC (bounded [−100, +120]). Development checks stay strictly separate from frozen benchmarks.", "正式 11 赛道 AIOGym Bench v2 以 0 = 不动基准、100 = 因果 oracle MPC 计分（单台有界 [−100, +120]）；内部开发验证与冻结基准严格隔离。")}</dd>
            </div>
          </dl>

          <HeroScoreboard p={p} tr={tr} />

          {latest && (
            <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-t pt-3 text-sm leading-relaxed text-muted-foreground">
              <p className="min-w-0 flex-1">
                <span className="num mr-2 text-foreground">{when(latest.date, lang)}</span>
                {brief(pick(latest, "text"))}
              </p>
              <span className="flex shrink-0 items-center gap-3 text-[13px]">
                <a href="#exam" className="font-medium text-foreground underline-offset-4 hover:underline">{tr("Scores & replays →", "成绩与回放 →")}</a>
                <a href="#insights" className="text-muted-foreground underline-offset-4 hover:text-foreground hover:underline">{tr("Full log →", "完整日志 →")}</a>
              </span>
            </div>
          )}
        </section>
        <Now p={p} />
        <Method />
        <Heuristic />
        <Exam p={p} />
        <Insights p={p} />
      </main>
      <footer className="border-t">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-6 text-sm text-muted-foreground sm:px-6">
          <span>© 2026 Mercy Zhang · AIOGym · {tr("Process control research in simulation", "过程控制仿真研究")}</span>
          <span className="flex flex-wrap items-center gap-4">
            {p?.model && <span>{tr("Model on ", "模型：")}{modelLinks(p.model).map((l, i) => <React.Fragment key={l.url}>{i > 0 && " · "}<a className="text-foreground underline-offset-4 hover:underline" href={l.url} target="_blank" rel="noopener noreferrer">{pick(l, "name")}</a></React.Fragment>)}</span>}
            <a className="text-foreground underline-offset-4 hover:underline" href="progress.json" download>{tr("Progress data (JSON)", "进展数据（JSON）")}</a>
          </span>
        </div>
      </footer>
    </TooltipProvider>
  )
}

function Header({ p }: { p: Progress | null }) {
  const { tr, pick, lang, setLang } = useLang()
  const nav: [string, string][] = [["#tasks", tr("Training", "训练")], ["#method", tr("Method", "方法")], ["#hl", tr("HL", "HL 路线")], ["#exam", tr("Benchmarks", "跑分")], ["#insights", tr("Findings", "结论")]]
  return (
    <header className="sticky top-0 z-40 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/80">
      <div className="mx-auto flex h-14 max-w-[1200px] items-center gap-4 px-4 sm:px-6">
        <a href="#" className="flex items-center gap-2 font-semibold">
          <img src="icon.svg" alt="" width="24" height="24" className="rounded-[5px]" />
          <span>AIOGym</span><span className="hidden text-muted-foreground sm:inline md:hidden lg:inline">/ {tr("Research", "研究进展")}</span>
        </a>
        <nav aria-label={tr("Sections", "章节")} className="hidden items-center md:flex lg:ml-2 lg:gap-1">
          {nav.map(([h, t]) => <a key={h} href={h} className="whitespace-nowrap rounded-md px-1.5 py-1.5 text-sm text-muted-foreground lg:px-2.5 transition-colors hover:bg-accent hover:text-foreground">{t}</a>)}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          {p && <Badge variant="outline" className="num hidden font-normal text-muted-foreground xl:inline-flex">{tr(`Data ${when(p.generated_at, "en")}`, `数据 ${when(p.generated_at, "zh")}`)}</Badge>}
          {p?.model && (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button variant="outline" size="sm" aria-label={tr("Where the model is published", "模型下载地址")}>{tr("Model", "模型")}<ChevronDown /></Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                {modelLinks(p.model).map((l) => (
                  <DropdownMenuItem key={l.url} asChild>
                    <a href={l.url} target="_blank" rel="noopener noreferrer">{pick(l, "name")}<ExternalLink className="ml-auto" /></a>
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
          <Button variant="outline" size="sm" onClick={() => setLang(lang === "zh" ? "en" : "zh")} lang={lang === "zh" ? "en" : "zh-CN"} aria-label={lang === "zh" ? "Switch to English" : "切换到中文"}>
            <Languages />{lang === "zh" ? "English" : "中文"}
          </Button>
        </div>
      </div>
      {/* phones: the section links get their own row under the bar */}
      <nav aria-label={tr("Sections", "章节")} className="mx-auto flex h-9 max-w-[1200px] items-center gap-1 border-t px-2 md:hidden">
        {nav.map(([h, t]) => <a key={h} href={h} className="flex-auto whitespace-nowrap rounded-md py-1.5 text-center text-xs sm:text-sm text-muted-foreground hover:bg-accent hover:text-foreground">{t}</a>)}
      </nav>
    </header>
  )
}
