import * as React from "react"
import { ArrowRight, CheckCircle2, RefreshCw, Search, ShieldCheck, XCircle } from "lucide-react"
import { api } from "../lib/api"
import { DOMAIN_LABELS, fmtDt, GATE_LABELS, SERIES_COLORS, type Tr } from "../lib/format"
import type { CatalogPayload, ConformResult, Lang } from "../types"

interface CatalogAuditProps {
  catalog: CatalogPayload
  lang: Lang
  tr: Tr
  onLaunchControl: (targetId: string) => void
  onLaunchArena: (targetId: string) => void
}

export function CatalogAuditView({
  catalog,
  lang,
  tr,
  onLaunchControl,
  onLaunchArena,
}: CatalogAuditProps) {
  const [conform, setConform] = React.useState<ConformResult | null>(null)
  const [conformLoading, setConformLoading] = React.useState(false)
  const [conformErr, setConformErr] = React.useState<string | null>(null)

  // Filter state
  const [query, setQuery] = React.useState("")
  const [suiteFilter, setSuiteFilter] = React.useState<"all" | "core_suite" | "modern_suite" | "contrib_suite">("all")
  const [mitOnly, setMitOnly] = React.useState(false)
  const [heldoutOnly, setHeldoutOnly] = React.useState(false)
  const [tripOnly, setTripOnly] = React.useState(false)

  const runAudit = React.useCallback(async () => {
    setConformLoading(true)
    setConformErr(null)
    try {
      const res = await api.runConform(16)
      setConform(res)
    } catch (e) {
      setConformErr(e instanceof Error ? e.message : String(e))
    } finally {
      setConformLoading(false)
    }
  }, [])

  React.useEffect(() => {
    void runAudit()
  }, [runAudit])

  const filteredPlants = React.useMemo(() => {
    const q = query.trim().toLowerCase()
    return catalog.plants.filter((p) => {
      if (mitOnly && p.suite === "contrib_suite") return false
      if (suiteFilter !== "all" && p.suite !== suiteFilter) return false
      if (heldoutOnly && !p.heldout) return false
      if (tripOnly && !p.has_trip) return false
      if (q) {
        const hay = `${p.id} ${p.alias} ${p.title} ${p.title_zh} ${p.domain} ${p.regime_tags.join(" ")}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [catalog.plants, query, suiteFilter, mitOnly, heldoutOnly, tripOnly])

  return (
    <div className="mx-auto flex max-w-[1440px] flex-col gap-6 px-4 py-5 sm:px-6">
      {/* SECTION 1: LIVE 7-GATE ANTI-CHEAT CONFORMANCE AUDIT */}
      <section className="rounded-[4px] border bg-card">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b bg-surface px-4 py-3">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="size-4 text-[#2f6b00]" />
            <div>
              <h2 className="text-[14px] font-semibold text-foreground">
                {tr("7-Gate Zero-Leakage Conformance Audit", "7 项防作弊零泄漏自动门禁（hflash.conform）")}
              </h2>
              <p className="text-[12px] text-muted-foreground">
                {tr("Live execution of ", "实时运行 ")}
                <code className="num rounded-[3px] border bg-background px-1.5 py-px text-[11px] text-foreground">
                  python -m hflash.bench check
                </code>
                {tr(
                  " verifying pack integrity, determinism, hidden-state isolation, mass conservation & zero leakage.",
                  "，逐项校验冻结包完整性、逐比特复现、观测零泄漏、质量守恒与静态模型零泄漏。"
                )}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {conform && (
              <span
                className={`num rounded-[4px] border px-2.5 py-1 text-[12px] font-semibold ${
                  conform.passed
                    ? "border-ok/30 bg-ok-bg text-ok"
                    : "border-alarm/40 bg-alarm-bg text-alarm"
                }`}
              >
                {conform.n_passed}/{conform.n_total} PASS · {Math.round(conform.total_elapsed_s * 1000)} ms
              </span>
            )}
            <button
              type="button"
              onClick={() => void runAudit()}
              disabled={conformLoading}
              className="inline-flex h-8 items-center gap-1.5 rounded-[4px] bg-foreground px-3 text-[12px] font-semibold text-background hover:opacity-90 disabled:opacity-50"
            >
              <RefreshCw className={`size-3.5 text-highlight ${conformLoading ? "animate-spin" : ""}`} />
              {conformLoading ? tr("Auditing...", "校验中...") : tr("Re-run 7 Gates", "重新运行门禁")}
            </button>
          </div>
        </div>

        {conformErr && (
          <div className="m-4 rounded-[4px] border border-alarm/30 bg-alarm-bg px-3 py-2 text-[13px] text-alarm">
            {conformErr}
          </div>
        )}

        <div className="grid gap-2.5 p-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
          {(conform?.gates ?? []).map((g) => {
            const lbl = GATE_LABELS[g.name]
            return (
              <div
                key={g.name}
                className={`flex flex-col justify-between rounded-[4px] border p-2.5 ${
                  g.passed ? "bg-background" : "border-alarm/40 bg-alarm-bg"
                }`}
              >
                <div>
                  <div className="mb-1.5 flex items-center justify-between gap-1">
                    {g.passed ? (
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-ok">
                        <CheckCircle2 className="size-3.5" />
                        PASS
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-alarm">
                        <XCircle className="size-3.5" />
                        FAIL
                      </span>
                    )}
                    <span className="num text-[11px] text-muted-foreground">
                      {Math.round(g.elapsed_s * 1000)} ms
                    </span>
                  </div>
                  <div className="text-[12px] font-semibold leading-snug text-foreground">
                    {lbl ? (lang === "zh" ? lbl[1] : lbl[0]) : g.name}
                  </div>
                </div>
                <p className="mt-1.5 line-clamp-3 text-[11px] leading-snug text-muted-foreground" title={g.detail}>
                  {g.detail}
                </p>
              </div>
            )
          })}
        </div>
      </section>

      {/* SECTION 2: 38 MECHANISTIC PLANTS MATRIX */}
      <section className="rounded-[4px] border bg-card">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b bg-surface px-4 py-3">
          <div>
            <h2 className="text-[14px] font-semibold text-foreground">
              {tr(
                `38 Mechanistic Plant Registry (${catalog.counts.core} Core MIT · ${catalog.counts.modern} Modern MIT · ${catalog.counts.contrib} Attributed Contrib)`,
                `38 族机理装置库（${catalog.counts.core} 经典 MIT · ${catalog.counts.modern} 现代 MIT · ${catalog.counts.contrib} 第三方基准）`
              )}
            </h2>
            <p className="text-[12px] text-muted-foreground">
              {tr(
                "Compiled symbolic Jacobians + L-stable ROS2 implicit solver under pure torch.no_grad(). Click any plant to launch immediately.",
                "编译期符号雅可比 + L-稳定 ROS2 隐式求解器，纯 torch.no_grad() 高速前向推进。点击任意装置立即进入控制室或竞技场。"
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={tr("Search name, domain, tag...", "搜索装置、领域、标签...")}
                className="w-52 rounded-[4px] border bg-background py-1 pr-2.5 pl-8 text-[12px] outline-none focus:border-ring"
              />
            </div>

            <div className="flex items-center rounded-[4px] border bg-background p-0.5 text-[12px]">
              {(
                [
                  ["all", tr("All 38", "全部 38")],
                  ["modern_suite", tr("Modern 8", "现代 8")],
                  ["core_suite", tr("Core 24", "经典 24")],
                  ["contrib_suite", tr("Contrib 6", "第三方 6")],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setSuiteFilter(k)}
                  className={`rounded-[3px] px-2 py-0.5 font-medium ${
                    suiteFilter === k ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <label className="flex cursor-pointer items-center gap-1.5 rounded-[4px] border bg-background px-2 py-1 text-[12px]">
              <input type="checkbox" checked={mitOnly} onChange={(e) => setMitOnly(e.target.checked)} className="accent-[#050b14]" />
              <span>{tr("MIT Clean-Room Only", "仅洁净 MIT")}</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 rounded-[4px] border bg-background px-2 py-1 text-[12px]">
              <input type="checkbox" checked={heldoutOnly} onChange={(e) => setHeldoutOnly(e.target.checked)} className="accent-[#050b14]" />
              <span>{tr("Heldout", "留出考题")}</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5 rounded-[4px] border bg-background px-2 py-1 text-[12px]">
              <input type="checkbox" checked={tripOnly} onChange={(e) => setTripOnly(e.target.checked)} className="accent-[#050b14]" />
              <span>{tr("Safety Trip", "含跳车联锁")}</span>
            </label>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-[13px]">
            <thead>
              <tr className="border-b bg-surface/60 text-left text-[11px] font-semibold text-muted-foreground uppercase">
                <th className="px-4 py-2">{tr("Plant", "装置")}</th>
                <th className="px-3 py-2">{tr("Suite & License", "套件 / 许可")}</th>
                <th className="px-3 py-2">{tr("Domain", "工业领域")}</th>
                <th className="px-3 py-2 text-right">nx</th>
                <th className="px-3 py-2 text-right">CV×MV</th>
                <th className="px-3 py-2 text-right">dt</th>
                <th className="px-3 py-2">{tr("Physical Regimes", "动力学特征")}</th>
                <th className="px-4 py-2 text-right">{tr("Launch", "打开")}</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {filteredPlants.map((p) => {
                const dom = DOMAIN_LABELS[p.domain]
                return (
                  <tr key={p.id} className="hover:bg-surface">
                    <td className="px-4 py-2.5">
                      <div className="flex items-center gap-2">
                        <span className="num font-semibold text-foreground">{p.alias}</span>
                        {p.heldout && (
                          <span className="rounded-[2px] border border-foreground/20 bg-muted px-1 py-px text-[10px] font-semibold text-foreground">
                            HELDOUT
                          </span>
                        )}
                        {p.is_dae && (
                          <span className="rounded-[2px] bg-[#e9f2fc] px-1 py-px text-[10px] font-semibold text-[#2a78d6]">
                            DAE
                          </span>
                        )}
                        {p.has_trip && (
                          <span className="rounded-[2px] bg-warn-bg px-1 py-px text-[10px] font-semibold text-warn">
                            TRIP
                          </span>
                        )}
                      </div>
                      <div className="text-[12px] text-muted-foreground">{lang === "zh" ? p.title_zh : p.title}</div>
                    </td>
                    <td className="px-3 py-2.5 text-[12px]">
                      <div className="font-medium text-foreground">{p.suite}</div>
                      <div className="num text-[11px] text-muted-foreground">{p.license}</div>
                    </td>
                    <td className="px-3 py-2.5 text-[12px] text-muted-foreground">
                      {dom ? (lang === "zh" ? dom[1] : dom[0]) : p.domain}
                    </td>
                    <td className="num px-3 py-2.5 text-right">{p.nx}</td>
                    <td className="num px-3 py-2.5 text-right">
                      {p.ncv}×{p.nmv}
                    </td>
                    <td className="num px-3 py-2.5 text-right text-muted-foreground">{fmtDt(p.dt)}</td>
                    <td className="px-3 py-2.5">
                      <div className="flex flex-wrap gap-1">
                        {p.regime_tags.slice(0, 3).map((tag) => (
                          <span key={tag} className="rounded-[2px] border bg-surface px-1.5 py-px text-[11px] text-muted-foreground">
                            {tag}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td className="px-4 py-2.5 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => onLaunchControl(p.alias)}
                          className="inline-flex items-center gap-1 whitespace-nowrap rounded-[3px] bg-foreground px-2.5 py-1 text-[12px] font-medium text-background hover:opacity-90"
                        >
                          {tr("Control", "控制室")}
                          <ArrowRight className="size-3 shrink-0 text-highlight" />
                        </button>
                        <button
                          type="button"
                          onClick={() => onLaunchArena(p.alias)}
                          className="whitespace-nowrap rounded-[3px] border bg-background px-2 py-1 text-[12px] font-medium hover:bg-accent"
                        >
                          {tr("Arena", "对比")}
                        </button>
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* SECTION 3: 9 ANTI-GREENHOUSE PRIORS & 5 CURRICULUM MIXTURES */}
      <div className="grid gap-6 lg:grid-cols-12">
        <section className="rounded-[4px] border bg-card lg:col-span-7">
          <div className="border-b bg-surface px-4 py-3">
            <h2 className="text-[14px] font-semibold">
              {tr("9 Anti-Greenhouse Process Prior Families", "9 大反温室随机训练场景先验")}
            </h2>
            <p className="text-[12px] text-muted-foreground">
              {tr(
                "Constructed by feasibility-rejection resampling (zero post-hoc pruning) for GPU-batched RL & online DAgger.",
                "构造期可行性拒绝采样（零事后剔除），面向 GPU 批量无梯度强化学习与在线跟师纠偏训练。"
              )}
            </p>
          </div>
          <div className="grid gap-2.5 p-4 sm:grid-cols-2">
            {catalog.priors.map((pr, idx) => (
              <div key={pr.id} className="flex flex-col justify-between rounded-[4px] border bg-background p-3 hover:border-foreground/40">
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="num text-[12px] font-semibold text-foreground">{pr.id}</span>
                    <span className="num text-[11px] text-muted-foreground">#{idx}</span>
                  </div>
                  <div className="mt-0.5 text-[13px] font-medium text-foreground">
                    {lang === "zh" ? pr.title_zh : pr.title}
                  </div>
                  <p className="mt-1 text-[12px] leading-snug text-muted-foreground">
                    {lang === "zh" ? pr.summary_zh : pr.summary}
                  </p>
                </div>
                <div className="mt-2.5 flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onLaunchControl(pr.id)}
                    className="inline-flex items-center gap-1 rounded-[3px] border bg-surface px-2 py-0.5 text-[12px] font-medium hover:border-foreground hover:bg-accent"
                  >
                    {tr("Open Live", "实时运行")}
                    <ArrowRight className="size-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onLaunchArena(pr.id)}
                    className="rounded-[3px] px-2 py-0.5 text-[12px] text-muted-foreground hover:bg-surface hover:text-foreground"
                  >
                    {tr("Arena", "对比")}
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-[4px] border bg-card lg:col-span-5">
          <div className="border-b bg-surface px-4 py-3">
            <h2 className="text-[14px] font-semibold">
              {tr("5 Curriculum Mixtures", "5 套多场景课程配比（MIXTURES）")}
            </h2>
            <p className="text-[12px] text-muted-foreground">
              {tr("Pass directly into ", "可直接传入 ")}
              <code className="num rounded-[3px] border bg-background px-1.5 py-px text-[11px] text-foreground">
                hflash.make_vec(mixture, num_envs=32, tensors=True)
              </code>
              {tr(".", " 进行批量采样。")}
            </p>
          </div>
          <div className="flex flex-col gap-3.5 p-4">
            {catalog.mixtures.map((mx) => {
              const entries = Object.entries(mx.weights).filter(([, w]) => w > 0)
              return (
                <div key={mx.id} className="rounded-[4px] border bg-background p-3">
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="num text-[13px] font-semibold text-foreground">{mx.id}</span>
                    <button
                      type="button"
                      onClick={() => onLaunchControl(mx.id)}
                      className="text-[12px] font-medium text-[#2f6b00] hover:underline"
                    >
                      {tr("Sample in Control Room →", "载入样本 →")}
                    </button>
                  </div>
                  <div className="flex h-3 w-full overflow-hidden rounded-[2px] bg-muted">
                    {entries.map(([fam, w], idx) => (
                      <div
                        key={fam}
                        title={`${fam}: ${Math.round(w * 100)}%`}
                        style={{
                          width: `${(w * 100).toFixed(1)}%`,
                          backgroundColor: SERIES_COLORS[idx % SERIES_COLORS.length],
                        }}
                        className="h-full border-r border-white/60 last:border-r-0"
                      />
                    ))}
                  </div>
                  <div className="mt-2 flex flex-wrap gap-x-2.5 gap-y-1 text-[11px] text-muted-foreground">
                    {entries.map(([fam, w], idx) => (
                      <span key={fam} className="inline-flex items-center gap-1">
                        <span
                          className="inline-block size-2 rounded-[1px]"
                          style={{ backgroundColor: SERIES_COLORS[idx % SERIES_COLORS.length] }}
                        />
                        <span className="num">{fam}</span>
                        <span className="num font-medium text-foreground">{Math.round(w * 100)}%</span>
                      </span>
                    ))}
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      </div>
    </div>
  )
}
