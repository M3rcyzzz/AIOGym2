import * as React from "react"
import { useLang } from "@/lib/i18n"
import type { Progress } from "@/lib/data"
import { selectCurveRuns, TrainCurves, TrainStandby } from "@/sections/TrainCurves"

/* Training progress bars & live learning curves (Mercy 11-15 + permanent G4 real-time curves).
   train-status.json is not part of a release: the Mac next to the Colab watchers writes it into the live release
   periodically (monitoring/train_status.py), so both progress bars and learning curves move without a new release.
   Missing file (a fresh deploy before the next push): no card. Run names are codes; notes' train_labels give curated
   names (longest matching prefix, "scr-" ignored), while M.5 / flagship G4 runs also carry bilingual backend labels. */

export type TrainCurvePoint = {
  step: number
  op_cost?: number | null
  op_ema?: number | null
  loss_total?: number | null
  trip_rate?: number | null
  aux_sign_acc?: number | null
  kl_ema?: number | null
  grad_norm?: number | null
  step_s?: number | null
}
export type EvalCurvePoint = {
  step: number
  mode: "screen" | "full_720"
  bench_score?: number | null
  score_0_100?: number | null
  norm_score?: number | null
  h5_score?: number | null
  score?: number | null
  safe_pct?: number | null
  dev_score?: number | null
  mean_loss?: number | null
  mean_in_band_pct?: number | null
  mean_safe_pct?: number | null
  mpc_score?: number | null
  omniplan_score?: number | null
  refs_match_current?: boolean | null
  historical_ref_mismatch?: boolean | null
  bench_refs_sha256?: string | null
}
export type EvalScoreRefs = {
  hold?: number | null
  oracle?: number | null
  mpc?: number | null
  static_mpc?: number | null
  omniplan?: number | null
}
export type BenchRefs = {
  hold: number
  oracle: number
  refs_sha256?: string | null
  omniplan_dev_full720?: number | null
  static_mpc_dev_full720?: number | null
  omniplan_dev_screen384?: number | null
  static_mpc_dev_screen384?: number | null
  omniplan_safe_full720?: number | null
  static_mpc_safe_full720?: number | null
  omniplan_safe_screen384?: number | null
  static_mpc_safe_screen384?: number | null
}
export type HardwareTelemetry = {
  gpu_name?: string | null
  gpu_util_pct?: number | null
  vram_used_gb?: number | null
  vram_total_gb?: number | null
  power_w?: number | null
  temp_c?: number | null
  host_tier?: "flagship_g4" | "worker" | string
}
export type RunCurves = {
  train: TrainCurvePoint[]
  eval: EvalCurvePoint[]
  eval_refs?: EvalScoreRefs | null
  refs?: EvalScoreRefs | null
  hardware?: HardwareTelemetry | null
}
export type TrainRun = {
  name: string; job: string; state: "running" | "quiet" | "done" | "stopped"
  rows: number; total?: number; cap_hours?: number; hours?: number; t_row?: number
  eta?: number; row_at?: number; started?: number; ended?: number; stale?: boolean; host?: string
  session?: string; trainer?: string; label?: string; label_zh?: string
  bench_score?: number | null; bench_score_mode?: "full_720" | "screen" | null; safe_pct?: number | null
  refs_match_current?: boolean | null; historical_ref_mismatch?: boolean | null; bench_refs_sha256?: string | null
  hardware?: HardwareTelemetry | null
  curves?: RunCurves | null
}
export type ColabQuota = {
  ok: boolean
  stale?: boolean
  updated?: number | null
  compute_units_balance?: number | null
  usage_rate_cu_per_hr?: number | null
  g4_rate_cu_per_hr?: number | null
  g4_hours_remaining?: number | null
  active_assignments?: number | null
  rate_source?: "live" | "cached" | "reference" | string
  error?: string
}
export type TrainStatus = {
  updated: number; source: string; runs: TrainRun[]
  bench_refs?: BenchRefs | null
  workers?: Record<string, { ok: boolean; stale: boolean; updated?: number | null; runs: number; error?: string }>
  colab_sessions?: Record<string, { ok: boolean; stale: boolean; updated?: number | null; runs: number; error?: string }>
  colab_quota?: ColabQuota | null
}
export type TrainLabel = { prefix: string; en: string; zh: string; show?: boolean }

const URL_ = "train-status.json"
const STALE = 45 * 60

function useTrainStatus(): TrainStatus | null {
  const [s, set] = React.useState<TrainStatus | null>(null)
  React.useEffect(() => {
    let live = true
    const get = () => fetch(`${URL_}?t=${Date.now()}`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null)).then((d) => { if (live) set(Number.isFinite(d?.updated) && Array.isArray(d.runs) ? d : null) })
      .catch(() => { /* the file comes with the next push */ })
    get()
    const id = window.setInterval(get, 60_000)
    return () => { live = false; window.clearInterval(id) }
  }, [])
  return s
}

function useNow(ms = 30_000) {
  const [now, set] = React.useState(() => Date.now() / 1000)
  React.useEffect(() => { const id = window.setInterval(() => set(Date.now() / 1000), ms); return () => window.clearInterval(id) }, [ms])
  return now
}

function labelHit(name: string, labels: TrainLabel[] | undefined) {
  const base = name.replace(/[-_]s\d+$/, "").replace(/^scr-/, "")
  return (labels ?? []).filter((l) => base.startsWith(l.prefix.replace(/^scr-/, "")))
    .sort((a, b) => b.prefix.length - a.prefix.length)[0]
}

function extractSeed(name: string): string | null {
  const tail = /[-_]s(\d+)$/i.exec(name)
  if (tail) return tail[1]
  const head = /(?:^|[-_])s(\d+)(?=[-_])/i.exec(name)
  return head ? head[1] : null
}

function fallbackFriendlyLabel(name: string, tr: (en: string, zh: string) => string, includeSeed = false): string | null {
  const parts = name.toLowerCase().split(/[_-]+/).filter(Boolean)
  const isRlooV2 = /(?:^|[_-])rloo[_-]?v2(?:$|[_-])/i.test(name)
  const isM63 =
    parts.includes("m63") ||
    isRlooV2 ||
    (M6_NAME_RE.test(name) && (parts.includes("b3") || parts.includes("bestof3") || parts.includes("handover")))
  if (!isM63) return null
  const pmMatch = /(?:^|[._a-z-])(\d+(?:\.\d+)?)m(?=$|[._-])/i.exec(name.replace(/^m63[_-]/i, ""))
  const paramTag = pmMatch ? `${Number(pmMatch[1])}M` : (parts.includes("flagship") ? "250M" : null)
  const base = paramTag ? `AIO M.6.3.${paramTag}` : "AIO M.6.3"
  let qual: string | null = null
  if (isRlooV2 || parts.includes("rloo")) {
    qual = tr("Phase 2 Black-Box RL", "二阶段纯黑盒强化学习")
  } else if (parts.includes("aac")) {
    qual = tr("Phase 2 Closed-Loop RL", "二阶段闭环强化学习")
  } else if ((parts.includes("b3") || parts.includes("bestof3")) && parts.includes("handover")) {
    qual = tr("Phase 1 Best-of-3 & Handover", "一阶段三选一闭环与通用交接")
  } else if (parts.includes("b3") || parts.includes("bestof3")) {
    qual = tr("Phase 1 Best-of-3 Rollout", "一阶段三选一闭环训练")
  } else if (parts.includes("handover")) {
    qual = tr("Phase 1 Generalized Handover", "一阶段通用交接课程训练")
  } else if (parts.includes("dual")) {
    qual = tr("Phase 1 Dual-Rollout", "一阶段双轨闭环分歧训练")
  }
  const seed = includeSeed ? extractSeed(name) : null
  return [base, qual, seed ? `${tr("seed", "种子")} ${seed}` : null].filter(Boolean).join(" · ")
}

export function labelOf(name: string, labels: TrainLabel[] | undefined, tr: (en: string, zh: string) => string, includeSeed = false) {
  const m = /^(.*?)[-_]s(\d+)$/.exec(name)
  const base = (m ? m[1] : name).replace(/^scr-/, "")
  const hit = labelHit(name, labels)
  if (!hit) {
    const friendly = fallbackFriendlyLabel(name, tr, includeSeed)
    if (friendly) return friendly
  }
  const text = hit ? tr(hit.en, hit.zh) : base
  return (m && (includeSeed || !hit)) ? `${text} · ${tr("seed", "种子")} ${m[2]}` : text
}

function span(sec: number, tr: (en: string, zh: string) => string) {
  const m = Math.max(1, Math.round(sec / 60))
  if (m < 60) return tr(`${m} min`, `${m} 分钟`)
  const h = Math.floor(m / 60), r = m % 60
  return r ? tr(`${h} h ${r} min`, `${h} 小时 ${r} 分`) : tr(`${h} h`, `${h} 小时`)
}

function clock(t: number, lang: string) {
  return new Date(t * 1000).toLocaleString(lang === "zh" ? "zh-CN" : "en-GB", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "Asia/Shanghai" })
}

const GENERIC_CATCHALL_PREFIX_RE = /^(?:m6(?:[123])?_(?:flagship(?:250m)?|large(?:39m)?|xl(?:56m)?|base(?:26m)?|small))$/i

function cleanFallbackLabel(raw: string): string {
  return raw
    .replace(/\.PureNeural\b/g, "")
    .replace(/\s*·\s*(?:gated_linear|gru_ms|learned_gated|fixed_stats|arm\d+)(?:\s*\+\s*(?:gated_linear|gru_ms|learned_gated|fixed_stats|arm\d+))*/gi, "")
    .trim()
}

function stripTrailingSeed(raw: string): string {
  return raw.replace(/\s*·\s*(?:seed|种子)\s*\d+\s*$/i, "").trim()
}

function backendLabelOf(r: TrainRun, tr: (en: string, zh: string) => string, includeSeed = false): string | null {
  if (!r.label) return null
  const cleaned = cleanFallbackLabel(tr(r.label, r.label_zh ?? r.label))
  if (!cleaned) return null
  if (!includeSeed) return stripTrailingSeed(cleaned) || cleaned
  if (/\s*·\s*(?:seed|种子)\s*\d+\s*$/i.test(cleaned)) return cleaned
  const seed = extractSeed(r.name)
  return seed ? `${cleaned} · ${tr("seed", "种子")} ${seed}` : cleaned
}

function shouldPreferBackendOverHit(r: TrainRun, hit: TrainLabel): boolean {
  if (!r.label || hit.show === false) return false
  const base = r.name.replace(/[-_]s\d+$/, "").replace(/^scr-/, "")
  const hitPrefix = hit.prefix.replace(/^scr-/, "")
  const isExact = base === hitPrefix
  const backendEn = stripTrailingSeed(cleanFallbackLabel(r.label))
  if (!backendEn) return false
  const backendHasQualifier = backendEn.includes(" · ")
  const backendHasNewSeries = /\bM\.(?:6\.[1-9]|[7-9])\b/i.test(backendEn)
  // A generic catch-all prefix (e.g. `m6_flagship250m`) must never override a more specific
  // run suffix (e.g. `m6_flagship250m_m61*`) or a backend label carrying stage/series detail.
  if (GENERIC_CATCHALL_PREFIX_RE.test(hitPrefix)) {
    if (backendHasQualifier || backendHasNewSeries) return true
    if (!isExact && /\bm6(?:\.?[1-9])\b/i.test(base.slice(hitPrefix.length))) return true
  }
  // Even for a narrower curated prefix (e.g. `m6_flagship250m_m61`), if the run name carries an
  // extra unmatched suffix and the curated label is generic (no stage qualifier outside parens)
  // while the backend label supplies a specific stage/feature qualifier, prefer the backend label.
  const curatedEnNoParens = hit.en.replace(/\([^)]*\)/g, "").trim()
  if (!isExact && !curatedEnNoParens.includes(" · ") && backendHasQualifier) {
    return true
  }
  return false
}

export function displayLabelOf(
  r: TrainRun,
  labels: TrainLabel[] | undefined,
  tr: (en: string, zh: string) => string,
  includeSeed = false,
): string {
  const hit = labelHit(r.name, labels)
  if (hit && !shouldPreferBackendOverHit(r, hit)) {
    return labelOf(r.name, labels, tr, includeSeed)
  }
  const backend = backendLabelOf(r, tr, includeSeed)
  if (backend) return backend
  return labelOf(r.name, labels, tr, includeSeed)
}

const M5_NAME_RE = /^(?:m5[_-]|aio[-_.]?m\.?5)/i
const M6_NAME_RE = /^(?:m6(?:\.?\d+)?[_-]|aio[-_.]?m\.?6)/i
const MODERN_NAME_RE = /^(?:m(?:5|6(?:\.?\d+)?)[_-]|aio[-_.]?m\.?[56])/i

export function isM5Run(r: TrainRun): boolean {
  return r.trainer === "m5" || r.trainer === "m5_search" || M5_NAME_RE.test(r.name)
}

export function isM6Run(r: TrainRun): boolean {
  return r.trainer === "m6" || M6_NAME_RE.test(r.name)
}

export function isModernRun(r: TrainRun): boolean {
  return isM5Run(r) || isM6Run(r) || MODERN_NAME_RE.test(r.name)
}

export function TrainBars({ p }: { p: Progress | null }) {
  const { tr, lang } = useLang()
  const s = useTrainStatus()
  const now = useNow()
  const labels = p?.train_labels ?? undefined
  // Mercy 11-15: only the main runs while they run; finished, stopped and stale quiet runs stay off the progress bars.
  // Flagship G4 and M.5 / M.6 runs without an explicit train_labels hide entry auto-appear with zero maintenance.
  const runs = (s?.runs ?? []).filter((r) => {
    const hit = labelHit(r.name, labels)
    const isFlagshipOrModern =
      r.hardware?.host_tier === "flagship_g4" ||
      r.curves?.hardware?.host_tier === "flagship_g4" ||
      isModernRun(r)
    const autoShow = hit == null && isFlagshipOrModern
    if (r.stale || (!autoShow && !labelHit(r.name, labels)?.show)) return false
    if (r.state === "running") return true
    return r.state === "quiet" && (r.host != null || (r.row_at != null && now - r.row_at < 3600))
  })
  const curveRuns = s ? selectCurveRuns(s.runs, labels, now, labelHit) : []
  if (!s) return null
  const age = Math.max(0, now - s.updated)
  const stale = age > STALE
  const running = stale ? 0 : runs.filter((r) => r.state === "running").length
  const hasColab = Boolean(s.colab_sessions && Object.keys(s.colab_sessions).length > 0)
  const hasWorkers = s.source === "fleet" || Boolean(s.workers && Object.keys(s.workers).length > 0)
  const where = hasColab && hasWorkers
    ? tr("GPU cluster", "训练集群")
    : hasColab
      ? tr("Cloud GPU", "云端 GPU")
      : hasWorkers
        ? tr("GPU servers", "训练服务器")
        : tr("GPU cluster", "训练集群")
  const seenKeys = new Set<string>()
  const uniqueBaseCounts = new Map<string, number>()
  for (const r of [...runs, ...curveRuns]) {
    const k = `${r.job}/${r.name}`
    if (seenKeys.has(k)) continue
    seenKeys.add(k)
    const baseLbl = displayLabelOf(r, labels, tr, false)
    uniqueBaseCounts.set(baseLbl, (uniqueBaseCounts.get(baseLbl) ?? 0) + 1)
  }
  const displayLabel = (r: TrainRun) => {
    const baseLbl = displayLabelOf(r, labels, tr, false)
    return displayLabelOf(r, labels, tr, (uniqueBaseCounts.get(baseLbl) ?? 0) > 1)
  }
  if (runs.length === 0 && curveRuns.length === 0) {
    return <TrainStandby status={s} now={now} stale={stale} where={where} />
  }
  return (
    <div className="flex flex-col gap-3">
      {curveRuns.length > 0 && (
        <TrainCurves
          status={s}
          runs={curveRuns}
          now={now}
          stale={stale}
          displayLabel={displayLabel}
        />
      )}
      {runs.length > 0 && (
        <div className="rounded-[10px] border bg-card px-4 py-3" aria-live="polite">
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
            <h4 className="text-sm font-semibold">{tr("Training progress", "训练进度")}{running > 0 && <span className="ml-2 font-normal text-muted-foreground">{tr(`${running} running`, `${running} 条在跑`)}</span>}</h4>
            <p className="text-[13px] text-muted-foreground">
              {tr(`${where} · updated ${span(age, tr)} ago`, `${where} · ${span(age, tr)}前更新`)}
            </p>
          </div>
          {stale && (
            <p className="mt-1 text-[13px] text-warn">
              {tr("Status updates have stopped. Showing the last reported metrics.",
                  "状态已过期，以下为最后一次上报的进度。")}
            </p>
          )}
          <ul className="mt-3 flex flex-col gap-3">
            {runs.map((r) => {
              const timeCapped = r.cap_hours != null && r.hours != null && (r.total == null || r.total >= 50000)
              const total = timeCapped ? null : (r.total ?? null)
              // Only ETA is an estimate. Rows and hours are observed values.
              const { rows, hours } = r
              const frac = timeCapped && hours != null && r.cap_hours
                ? Math.min(1, hours / r.cap_hours)
                : (total ? Math.min(1, rows / total) : null)
              const left = r.eta ? r.eta - now : null
              let what: string
              if (stale || r.state === "quiet") what = r.row_at
                ? tr(`last round ${clock(r.row_at, lang)} UTC+8`, `上次更新 ${clock(r.row_at, lang)}（北京时间）`)
                : tr("no recent updates", "暂无新进度")
              else if (left == null || left <= 0) what = r.rows === 0 ? tr("waiting for the first round", "等待第一轮") : tr("running", "运行中")
              else what = tr(`about ${span(left, tr)} left`, `预计剩余 ${span(left, tr)}`)
              const colour = !stale && r.state === "running" ? "var(--chart-3)" : "var(--warn)"
              const progressText = timeCapped && hours != null && r.cap_hours != null
                ? tr(`round ${rows} · ${hours.toFixed(1)} / ${r.cap_hours} h`, `第 ${rows} 轮 · ${hours.toFixed(1)} / ${r.cap_hours} 小时`)
                : (total ? tr(`step ${rows} of ${total}`, `第 ${rows} / ${total} 步`) : tr(`step ${rows}`, `第 ${rows} 步`))
              return (
                <li key={`${r.job}/${r.name}`}>
                  <div className="mb-1 flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
                    <span className="min-w-0 font-medium">{displayLabel(r)}</span>
                    <span className="num text-[13px] text-muted-foreground">
                      {progressText} · {what}
                    </span>
                  </div>
                  <div className="relative h-2.5 rounded-full bg-[var(--surface)]" role="progressbar" aria-valuemin={0} aria-valuemax={timeCapped ? (r.cap_hours ?? undefined) : (total ?? undefined)} aria-valuenow={timeCapped && hours != null ? Number(hours.toFixed(1)) : rows}>
                    {frac != null && <div className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-700" style={{ width: `${frac * 100}%`, background: colour }} />}
                  </div>
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </div>
  )
}
