import * as React from "react"
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "@fontsource/ibm-plex-sans/latin-400.css"
import "@fontsource/ibm-plex-sans/latin-500.css"
import "@fontsource/ibm-plex-sans/latin-600.css"
import "@fontsource/ibm-plex-mono/latin-400.css"
import "./index.css"
import { initialLang, LangProvider, makeTr } from "@/lib/i18n"
import { App } from "./App"

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error("AIO research site render error:", error, info.componentStack)
  }

  render() {
    if (!this.state.error) return this.props.children
    const tr = makeTr(initialLang())
    return (
      <div className="mx-auto my-12 max-w-[560px] rounded-[10px] border bg-card p-6 text-foreground">
        <h1 className="text-base font-semibold">
          {tr("Unable to display this page", "页面渲染异常")}
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
          {tr(
            "An unexpected rendering error occurred. Reload the page to try again, or inspect the raw progress data.",
            "页面发生意外渲染错误。请刷新重试，或直接查看原始进展数据。",
          )}
        </p>
        <div className="mt-4 flex flex-wrap items-center gap-3 text-sm">
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="rounded-md border border-[var(--fx-black)] bg-[var(--fx-black)] px-3 py-1.5 font-medium text-white"
          >
            {tr("Reload page", "刷新页面")}
          </button>
          <a href="progress.json" className="text-foreground underline-offset-4 hover:underline">
            {tr("Progress data (JSON)", "进展数据（JSON）")}
          </a>
        </div>
      </div>
    )
  }
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary>
      <LangProvider>
        <App />
      </LangProvider>
    </ErrorBoundary>
  </StrictMode>,
)
