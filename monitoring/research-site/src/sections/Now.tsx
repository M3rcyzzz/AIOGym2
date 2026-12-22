import { Section, StatusBadge } from "@/components/site"
import { useLang } from "@/lib/i18n"
import type { Progress } from "@/lib/data"
import { TrainBars } from "@/sections/TrainBars"

/* 01 · current training focus and live worker progress bars. Numbers and states come from
   progress.json (sim_rl) and train-status.json, never hardcoded in TSX. */

export function Now({ p }: { p: Progress | null }) {
  const { tr, pick } = useLang()
  const s = p?.sim_rl
  return (
    <Section id="tasks" index="01" title={tr("Training updates", "训练进展")}>
      <div className="flex flex-col gap-3">
        {s && (
          <div className="rounded-[10px] border bg-card px-4 py-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <StatusBadge running={s.state === "active" || s.state === "training"}>{pick(s, "pill")}</StatusBadge>
              {pick(s, "title") && <span className="text-sm font-semibold text-foreground">{pick(s, "title")}</span>}
            </div>
            <p className="mt-2 max-w-[860px] text-sm leading-relaxed text-foreground/80">{pick(s, "text")}</p>
          </div>
        )}
        <TrainBars p={p} />
      </div>
    </Section>
  )
}
