import * as React from "react"
import { Search, X } from "lucide-react"
import type { Tr } from "../lib/format"
import type { CatalogPayload, Lang } from "../types"

interface PaletteProps {
  open: boolean
  onClose: () => void
  catalog: CatalogPayload
  onSelect: (targetId: string) => void
  lang: Lang
  tr: Tr
}

interface PaletteItem {
  id: string
  alias: string
  title: string
  group: string
  meta: string
  search: string
}

export function CommandPalette({ open, onClose, catalog, onSelect, lang, tr }: PaletteProps) {
  const [query, setQuery] = React.useState("")
  const [activeIdx, setActiveIdx] = React.useState(0)
  const inputRef = React.useRef<HTMLInputElement | null>(null)

  React.useEffect(() => {
    if (open) {
      setQuery("")
      setActiveIdx(0)
      setTimeout(() => inputRef.current?.focus(), 20)
    }
  }, [open])

  const items = React.useMemo<PaletteItem[]>(() => {
    const list: PaletteItem[] = []
    for (const p of catalog.plants.filter((x) => x.split === "train")) {
      list.push({
        id: p.alias,
        alias: p.alias,
        title: lang === "zh" ? p.title_zh : p.title,
        group: tr("Train · Mech", "训练 · 机理"),
        meta: `${p.ncv}×${p.nmv} · nx=${p.nx}`,
        search: `${p.id} ${p.alias} ${p.title} ${p.title_zh} ${p.domain} ${p.regime_tags.join(" ")} train mech 训练 机理`.toLowerCase(),
      })
    }
    for (const pr of catalog.priors) {
      list.push({
        id: pr.id,
        alias: pr.id,
        title: lang === "zh" ? pr.title_zh : pr.title,
        group: tr("Train · Gen", "训练 · 生成"),
        meta: "12×5",
        search: `${pr.id} ${pr.title} ${pr.title_zh} ${pr.summary} ${pr.summary_zh} train gen 训练 生成`.toLowerCase(),
      })
    }
    for (const p of catalog.plants.filter((x) => x.split === "eval")) {
      list.push({
        id: p.alias,
        alias: p.alias,
        title: lang === "zh" ? p.title_zh : p.title,
        group: tr("Evaluation", "评测"),
        meta: `${p.ncv}×${p.nmv} · nx=${p.nx}`,
        search: `${p.id} ${p.alias} ${p.title} ${p.title_zh} ${p.domain} ${p.regime_tags.join(" ")} eval 评测`.toLowerCase(),
      })
    }
    for (const mx of catalog.mixtures) {
      list.push({
        id: mx.id,
        alias: mx.id,
        title: mx.id,
        group: tr("Train · Mix", "训练 · 配比"),
        meta: `${Object.keys(mx.weights).length} families`,
        search: `${mx.id} train mixture 配比`.toLowerCase(),
      })
    }
    return list
  }, [catalog, lang, tr])

  const filtered = React.useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return items.slice(0, 14)
    return items.filter((it) => it.search.includes(q)).slice(0, 16)
  }, [items, query])

  React.useEffect(() => {
    setActiveIdx(0)
  }, [query])

  if (!open) return null

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/30 px-4 pt-20 backdrop-blur-[1px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[560px] overflow-hidden rounded-[6px] border bg-background shadow-[var(--shadow-popover)]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2.5 border-b px-3.5 py-2.5">
          <Search className="size-4 shrink-0 text-muted-foreground" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") onClose()
              else if (e.key === "ArrowDown") {
                e.preventDefault()
                setActiveIdx((i) => Math.min(filtered.length - 1, i + 1))
              } else if (e.key === "ArrowUp") {
                e.preventDefault()
                setActiveIdx((i) => Math.max(0, i - 1))
              } else if (e.key === "Enter" && filtered[activeIdx]) {
                onSelect(filtered[activeIdx].id)
                onClose()
              }
            }}
            placeholder={tr("Search training (18 mech + 9 gen) or evaluation (20) scenes...", "搜索训练（18 机理 / 9 生成）或评测（20）场景...")}
            className="w-full bg-transparent text-[14px] text-foreground outline-none placeholder:text-muted-foreground"
          />
          <button
            type="button"
            onClick={onClose}
            className="rounded-[4px] p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
            aria-label={tr("Close", "关闭")}
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="t0-scroll max-h-[360px] overflow-y-auto py-1">
          {filtered.length === 0 ? (
            <div className="px-4 py-8 text-center text-[13px] text-muted-foreground">
              {tr("No matching scene found.", "未找到匹配的训练或评测场景。")}
            </div>
          ) : (
            filtered.map((it, idx) => (
              <button
                key={it.id}
                type="button"
                onMouseEnter={() => setActiveIdx(idx)}
                onClick={() => {
                  onSelect(it.id)
                  onClose()
                }}
                className={`flex w-full items-center justify-between gap-3 px-3.5 py-2 text-left text-[13px] transition-colors ${
                  idx === activeIdx
                    ? "bg-accent text-foreground shadow-[inset_3px_0_0_#b2ed1d]"
                    : "text-foreground hover:bg-surface"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="num font-semibold">{it.alias}</span>
                    <span className="truncate text-muted-foreground">{it.title}</span>
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <span className="num text-[11px] text-muted-foreground">{it.meta}</span>
                  <span className="rounded-[3px] border bg-background px-1.5 py-0.5 text-[11px] text-muted-foreground">
                    {it.group}
                  </span>
                </div>
              </button>
            ))
          )}
        </div>

        <div className="flex items-center justify-between border-t bg-surface px-3.5 py-1.5 text-[11px] text-muted-foreground">
          <span>↑↓ {tr("Navigate", "选择")} · ↵ {tr("Open", "载入")} · Esc {tr("Close", "关闭")}</span>
          <span className="num">
            {tr(
              `Train: ${catalog.counts.train_mech} mech + ${catalog.counts.train_gen} gen · Eval: ${catalog.counts.eval}`,
              `训练：${catalog.counts.train_mech} 机理 + ${catalog.counts.train_gen} 生成 · 评测：${catalog.counts.eval}`
            )}
          </span>
        </div>
      </div>
    </div>
  )
}
