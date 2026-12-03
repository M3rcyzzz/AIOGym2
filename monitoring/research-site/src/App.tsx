import * as React from "react"
import { ChevronDown, ExternalLink, Languages } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Skeleton } from "@/components/ui/skeleton"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { TooltipProvider } from "@/components/ui/tooltip"
import { News, Stat, StatusBadge } from "@/components/site"
import { useLang, type Tr } from "@/lib/i18n"
import { useJSON, type ExamTable, type Progress } from "@/lib/data"
import { brief, when } from "@/lib/format"
import { Now } from "@/sections/Now"
import { Insights } from "@/sections/Insights"
import { Method } from "@/sections/Method"
import { Exam } from "@/sections/Exam"

/* where the model is published: the notes' links (Hugging Face, ModelScope), or the single url of older notes */
const modelLinks = (m: NonNullable<Progress["model"]>) => m.links?.length ? m.links : [{ name: "Hugging Face", url: m.url }]

const parseScore = (s: string | undefined) => {
  if (!s) return null
  const v = Number(s.trim())
  return Number.isFinite(v) ? v : null
}

function rowVal(t: ExamTable | undefined, key: string, colIdx: number) {
  return parseScore(t?.rows.find((r) => r.key === key)?.v[colIdx])
}

function rowMean(t: ExamTable | undefined, key: string) {
  const vs = (t?.rows.find((r) => r.key === key)?.v || []).map(parseScore).filter((v): v is number => v != null)
  return vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : null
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
  const tExt = tables.find((t) => t.chart && !t.dots && !t.compare && t.cols.length === 2)
  const iInd = findCol(tMain, "industrial")
  const iShift = findCol(tMain, "shift")
  const iNeq = findCol(tExt, "neqsim")
  const iDw = findCol(tExt, "dwsim")

  const indNet = iInd >= 0 ? rowVal(tMain, "net", iInd) : null
  const indMpc = iInd >= 0 ? rowVal(tMain, "dmc", iInd) : null
  const shiftNet = iShift >= 0 ? rowVal(tMain, "net", iShift) : null
  const shiftMpc = iShift >= 0 ? rowVal(tMain, "dmc", iShift) : null
  const neqNet = iNeq >= 0 ? rowVal(tExt, "net", iNeq) : null
  const neqMpc = iNeq >= 0 ? rowVal(tExt, "dmc", iNeq) : null
  const dwNet = iDw >= 0 ? rowVal(tExt, "net", iDw) : null
  const dwMpc = iDw >= 0 ? rowVal(tExt, "dmc", iDw) : null
  const meanNet = rowMean(tMain, "net")
  const meanMpc = rowMean(tMain, "dmc")

  if (indNet == null && shiftNet == null && neqNet == null && meanNet == null) return null

  return (
    <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
      {indNet != null && (
        <Stat
          tone="good"
          value={indNet.toFixed(1)}
          unit="/ 100"
          label={tr(
            `6 unseen industrial plants (100% safe · Static-model MPC ${indMpc?.toFixed(1) ?? "—"})`,
            `6 族未见工业机理（零跳停 · 静态模型MPC ${indMpc?.toFixed(1) ?? "—"}）`,
          )}
        />
      )}
      {shiftNet != null && (
        <Stat
          tone="good"
          value={shiftNet.toFixed(1)}
          unit={shiftMpc != null ? `+${(shiftNet - shiftMpc).toFixed(1)}` : undefined}
          label={tr(
            `Permanent drift (Static-model MPC ${shiftMpc?.toFixed(1) ?? "—"})`,
            `永久漂移赛道（静态模型MPC ${shiftMpc?.toFixed(1) ?? "—"}）`,
          )}
        />
      )}
      {neqNet != null && dwNet != null && (
        <Stat
          tone="good"
          value={`${neqNet.toFixed(1)} / ${dwNet.toFixed(1)}`}
          label={tr(
            `NeqSim & DWSIM zero-shot (Static-model MPC ${neqMpc?.toFixed(1) ?? "—"} / ${dwMpc?.toFixed(1) ?? "—"})`,
            `NeqSim / DWSIM 外部仿真（静态模型MPC ${neqMpc?.toFixed(1) ?? "—"} / ${dwMpc?.toFixed(1) ?? "—"}）`,
          )}
        />
      )}
      {meanNet != null && (
        <Stat
          value={meanNet.toFixed(1)}
          unit={meanMpc != null ? `vs ${meanMpc.toFixed(1)}` : undefined}
          label={tr(
            "7-track AIOGym Bench mean vs. Static-model MPC",
            "7 主赛道均分 vs 静态模型MPC（短板攻关中）",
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
  return (
    <TooltipProvider delayDuration={200}>
      <a href="#tasks" className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-background focus:px-3 focus:py-2">{tr("Skip to content", "跳到正文")}</a>
      <Header p={p} />
      <main className="mx-auto max-w-[1200px] px-4 sm:px-6">
        <section aria-label={tr("Overview", "项目概览")} className="mt-6 flex flex-col gap-4 rounded-[10px] border bg-surface p-4 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            {p ? <StatusBadge running>{pick(p.status, "pill")}</StatusBadge> : error ? <span className="text-sm text-alarm">{tr("Progress data unavailable. Reload the page.", "进展数据不可用，请刷新页面。")}</span> : <Skeleton className="h-6 w-64" />}
            {p?.model && <span className="num text-[13px] text-muted-foreground">{tr("Public weights", "公开权重")}: <span className="text-foreground">{p.model.repo}</span></span>}
          </div>

          <div className="max-w-[920px]">
            <h1 className="text-xl font-semibold tracking-tight sm:text-2xl">
              {tr("One pretrained neural network for plantwide process control", "单一预训练神经网络做通用先进过程控制（APC）")}
            </h1>
            <p className="mt-1.5 text-sm leading-relaxed text-foreground/80">
              {tr(
                "Reads public sensor & valve history and moves valves directly—no step tests, no underlying PID, and no online MPC solver. Graded zero-shot on AIOGym Bench (0 = valves frozen, 100 = oracle MPC, −100 = trip) against Static-model MPC (frozen t=0 model).",
                "仅凭公开历史仪表与阀位直接输出阀门增量——免阶跃测试、无底层 PID、无在线优化求解器。在 AIOGym Bench（0 = 阀门不动，100 = oracle MPC，−100 = 跳停）与静态模型MPC（t=0 冻结模型）同场盲考。",
              )}
            </p>
          </div>

          <dl className="grid gap-2 text-[13px] text-foreground/85 sm:grid-cols-3">
            <div className="rounded-[8px] border bg-card px-3 py-2">
              <dt className="font-semibold text-foreground">{tr("Model (Stage 15B r50)", "模型（公开版 15B r50）")}</dt>
              <dd className="mt-0.5 text-muted-foreground">{tr("~131M standalone network; one set of weights fits any plant size.", "约 1.31 亿参数独立网络；一套权重直控任意规模装置。")}</dd>
            </div>
            <div className="rounded-[8px] border bg-card px-3 py-2">
              <dt className="font-semibold text-foreground">{tr("Static-model MPC & oracle MPC", "静态模型MPC 与 oracle MPC")}</dt>
              <dd className="mt-0.5 text-muted-foreground">{tr("Static-model MPC = frozen t=0 model baseline; oracle MPC = 100-pt truth bound.", "静态模型MPC 为冻结初始模型工程对照；oracle MPC 为 100 分理论上限。")}</dd>
            </div>
            <div className="rounded-[8px] border bg-card px-3 py-2">
              <dt className="font-semibold text-foreground">{tr("Hflash strict isolation", "Hflash 训练与评测隔离")}</dt>
              <dd className="mt-0.5 text-muted-foreground">{tr("20 unseen mechanistic plants + NeqSim / DWSIM never enter training.", "20 族未见机理与 NeqSim / DWSIM 外部商业仿真全程硬隔离。")}</dd>
            </div>
          </dl>

          <HeroScoreboard p={p} tr={tr} />

          {latest && (
            <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-t pt-3 text-sm leading-relaxed text-muted-foreground">
              <p className="min-w-0 flex-1">
                <span className="num mr-2 text-foreground">{when(latest.date, lang)}</span>
                <News tone={latest.tone} tr={tr} />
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
  const nav: [string, string][] = [["#tasks", tr("Now", "现在")], ["#method", tr("Method", "方法")], ["#exam", tr("Scores", "成绩")], ["#insights", tr("Findings", "结论")]]
  return (
    <header className="sticky top-0 z-40 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/80">
      <div className="mx-auto flex h-14 max-w-[1200px] items-center gap-4 px-4 sm:px-6">
        <a href="#" className="flex items-center gap-2 font-semibold">
          <img src="icon.svg" alt="" width="24" height="24" className="rounded-[5px]" />
          <span>AIOGym</span><span className="hidden text-muted-foreground sm:inline">/ {tr("Research", "研究进展")}</span>
        </a>
        <nav aria-label={tr("Sections", "章节")} className="ml-2 hidden items-center gap-1 md:flex">
          {nav.map(([h, t]) => <a key={h} href={h} className="rounded-md px-2.5 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-accent hover:text-foreground">{t}</a>)}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          {p && <Badge variant="outline" className="num hidden font-normal text-muted-foreground lg:inline-flex">{tr(`Data ${when(p.generated_at, "en")}`, `数据 ${when(p.generated_at, "zh")}`)}</Badge>}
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
        {nav.map(([h, t]) => <a key={h} href={h} className="flex-1 rounded-md py-1.5 text-center text-sm text-muted-foreground hover:bg-accent hover:text-foreground">{t}</a>)}
      </nav>
    </header>
  )
}
