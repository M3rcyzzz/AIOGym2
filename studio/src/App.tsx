import * as React from "react"
import { Activity, Languages, LayoutGrid, Search, Swords } from "lucide-react"
import { ArenaView } from "./components/ArenaView"
import { CatalogAuditView } from "./components/CatalogAuditView"
import { CommandPalette } from "./components/CommandPalette"
import { ControlRoom } from "./components/ControlRoom"
import { api } from "./lib/api"
import { makeTr } from "./lib/format"
import type { CatalogPayload, Lang, UnitsMode, WorkspaceTab } from "./types"

export function App() {
  const [lang, setLang] = React.useState<Lang>(() => {
    const saved = window.localStorage.getItem("hflash-studio-lang")
    if (saved === "zh" || saved === "en") return saved
    return navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en"
  })
  const [units, setUnits] = React.useState<UnitsMode>("physical")
  const [tab, setTab] = React.useState<WorkspaceTab>("control")
  const [targetId, setTargetId] = React.useState("QTank-v1")
  const [paletteOpen, setPaletteOpen] = React.useState(false)

  const [catalog, setCatalog] = React.useState<CatalogPayload | null>(null)
  const [bootError, setBootError] = React.useState<string | null>(null)

  const tr = React.useMemo(() => makeTr(lang), [lang])

  React.useEffect(() => {
    window.localStorage.setItem("hflash-studio-lang", lang)
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en"
  }, [lang])

  React.useEffect(() => {
    api
      .catalog()
      .then(setCatalog)
      .catch((e) => setBootError(e instanceof Error ? e.message : String(e)))
  }, [])

  // Global Cmd+K / Ctrl+K command palette shortcut
  React.useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault()
        setPaletteOpen((v) => !v)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  const openInControl = (id: string) => {
    setTargetId(id)
    setTab("control")
  }

  const openInArena = (id: string) => {
    setTargetId(id)
    setTab("arena")
  }

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      {/* FIXED TIER0 TOP RAIL (48px desktop single row; crisp 2-row 80px on narrow phones with zero overflow) */}
      <header className="sticky top-0 z-30 shrink-0 border-b bg-background/95 backdrop-blur">
        <div className="flex h-11 items-center justify-between gap-2 px-3 sm:px-4 md:h-12">
          {/* Brand */}
          <div className="flex shrink-0 items-center gap-2">
            <img src="./icon.svg" alt="" width={24} height={24} className="rounded-[4px]" />
            <div className="flex items-baseline gap-1.5">
              <span className="text-[15px] font-semibold tracking-tight text-foreground">Hflash</span>
              <span className="hidden text-[13px] font-medium text-muted-foreground sm:inline">Studio</span>
            </div>
            <span className="num hidden rounded-[3px] border bg-surface px-1.5 py-0.5 text-[11px] text-muted-foreground lg:inline">
              AIOGym Bench · no_grad
            </span>
          </div>

          {/* Desktop Workspace Navigation Tabs */}
          <nav aria-label={tr("Workspaces", "工作区")} className="hidden h-full items-stretch gap-1 md:flex">
            {(
              [
                ["control", tr("Control Room", "控制室"), Activity],
                ["arena", tr("Arena", "竞技场"), Swords],
                ["catalog", tr("Scenes & Audit", "场景与门禁"), LayoutGrid],
              ] as const
            ).map(([id, label, Icon]) => {
              const active = tab === id
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  className={`relative flex items-center gap-1.5 whitespace-nowrap px-3.5 text-[13px] font-medium transition-colors ${
                    active ? "text-foreground" : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Icon className="size-3.5" />
                  <span>{label}</span>
                  {active && <span className="absolute inset-x-1 bottom-0 h-[2.5px] rounded-t-[2px] bg-highlight" />}
                </button>
              )
            })}
          </nav>

          {/* Global Utilities: Command Palette + Display Units + Language */}
          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="hidden h-7 items-center gap-2 rounded-[4px] border bg-surface px-2.5 text-[12px] text-muted-foreground transition-colors hover:border-foreground/40 hover:text-foreground lg:inline-flex"
            >
              <Search className="size-3.5" />
              <span>{tr("Jump...", "快速切换...")}</span>
              <kbd className="num rounded-[3px] border bg-background px-1 text-[10px]">⌘K</kbd>
            </button>

            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label={tr("Quick jump", "快速切换")}
              className="inline-flex size-7 items-center justify-center rounded-[4px] border bg-surface text-muted-foreground hover:text-foreground lg:hidden"
            >
              <Search className="size-3.5" />
            </button>

            {/* Units Segmented Toggle */}
            <div
              role="group"
              aria-label={tr("Display units", "显示单位")}
              className="flex shrink-0 items-center rounded-[4px] border bg-surface p-0.5 text-[11px]"
            >
              <button
                type="button"
                onClick={() => setUnits("physical")}
                className={`rounded-[3px] px-2 py-0.5 font-medium transition-colors ${
                  units === "physical" ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {tr("Phys", "物理")}
              </button>
              <button
                type="button"
                onClick={() => setUnits("normalized")}
                className={`num rounded-[3px] px-2 py-0.5 font-medium transition-colors ${
                  units === "normalized" ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground"
                }`}
              >
                ±σ
              </button>
            </div>

            <button
              type="button"
              onClick={() => setLang((l) => (l === "zh" ? "en" : "zh"))}
              aria-label={lang === "zh" ? "Switch to English" : "切换到中文"}
              className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[4px] border bg-background px-2 text-[12px] font-medium text-foreground hover:bg-surface"
            >
              <Languages className="size-3.5 text-muted-foreground" />
              <span>{lang === "zh" ? "EN" : "中文"}</span>
            </button>
          </div>
        </div>

        {/* Mobile Secondary Tab Bar (zero crowding, zero overflow on 390px) */}
        <nav aria-label={tr("Workspaces", "工作区")} className="flex h-9 items-stretch border-t px-2 md:hidden">
          {(
            [
              ["control", tr("Control", "控制室"), Activity],
              ["arena", tr("Arena", "竞技场"), Swords],
              ["catalog", tr("Scenes", "场景与门禁"), LayoutGrid],
            ] as const
          ).map(([id, label, Icon]) => {
            const active = tab === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`relative flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap text-[12px] font-medium transition-colors ${
                  active ? "text-foreground" : "text-muted-foreground"
                }`}
              >
                <Icon className="size-3.5" />
                <span>{label}</span>
                {active && <span className="absolute inset-x-3 bottom-0 h-[2.5px] rounded-t-[2px] bg-highlight" />}
              </button>
            )
          })}
        </nav>
      </header>

      {/* BODY */}
      {bootError ? (
        <div className="mx-auto mt-16 max-w-md rounded-[4px] border border-alarm/30 bg-alarm-bg p-4 text-[13px] text-alarm">
          <div className="font-semibold">{tr("Failed to connect to Hflash Studio backend", "无法连接到 Hflash Studio 后端服务")}</div>
          <p className="mt-1">{bootError}</p>
        </div>
      ) : !catalog ? (
        <div className="flex flex-1 items-center justify-center text-[13px] text-muted-foreground">
          {tr("Loading Hflash Studio catalog...", "正在加载 Hflash Studio 目录...")}
        </div>
      ) : (
        <div className="flex-1">
          {tab === "control" && (
            <ControlRoom
              catalog={catalog}
              targetId={targetId}
              onTargetChange={setTargetId}
              units={units}
              lang={lang}
              tr={tr}
              onOpenArena={openInArena}
            />
          )}
          {tab === "arena" && (
            <ArenaView
              catalog={catalog}
              initialTargetId={targetId}
              units={units}
              lang={lang}
              tr={tr}
            />
          )}
          {tab === "catalog" && (
            <CatalogAuditView
              catalog={catalog}
              lang={lang}
              tr={tr}
              onLaunchControl={openInControl}
              onLaunchArena={openInArena}
            />
          )}
        </div>
      )}

      {catalog && (
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          catalog={catalog}
          onSelect={(id) => {
            if (tab === "arena") openInArena(id)
            else openInControl(id)
          }}
          lang={lang}
          tr={tr}
        />
      )}
    </div>
  )
}
