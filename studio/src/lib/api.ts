import type {
  ArenaResult,
  CatalogPayload,
  ConformResult,
  SessionSnapshot,
  StepResponse,
  UnitsMode,
} from "../types"

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  })
  const text = await res.text()
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error(`Invalid JSON from ${url} (HTTP ${res.status})`)
  }
  if (!res.ok) {
    const err = (parsed as { error?: string })?.error || `HTTP ${res.status}`
    throw new Error(err)
  }
  return parsed as T
}

export const api = {
  catalog: () => apiFetch<CatalogPayload>("./api/catalog"),

  createSession: (params: {
    target_id: string
    seed?: number
    units?: UnitsMode
    controller_id?: string
    dims?: string
    horizon?: number
    unpaired?: boolean
    permute_slots?: boolean
    include_contrib?: boolean
  }) =>
    apiFetch<SessionSnapshot>("./api/session/create", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  stepSession: (params: {
    session_id: string
    steps?: number
    controller_id?: string
    manual_action?: number[]
    manual_u_target?: number[]
  }) =>
    apiFetch<StepResponse>("./api/session/step", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  switchController: (session_id: string, controller_id: string) =>
    apiFetch<SessionSnapshot>("./api/session/controller", {
      method: "POST",
      body: JSON.stringify({ session_id, controller_id }),
    }),

  setUnits: (session_id: string, units: UnitsMode) =>
    apiFetch<SessionSnapshot>("./api/session/units", {
      method: "POST",
      body: JSON.stringify({ session_id, units }),
    }),

  injectFault: (params: {
    session_id: string
    kind: string
    slot_idx: number
    dur: number
    param: number
    flagged?: boolean
  }) =>
    apiFetch<SessionSnapshot>("./api/session/inject_fault", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  clearFaults: (session_id: string) =>
    apiFetch<SessionSnapshot>("./api/session/clear_faults", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),

  nudgeSetpoint: (session_id: string, cv_slot: number, delta_bands: number) =>
    apiFetch<SessionSnapshot>("./api/session/nudge", {
      method: "POST",
      body: JSON.stringify({ session_id, cv_slot, delta_bands }),
    }),

  nextWindow: (session_id: string) =>
    apiFetch<SessionSnapshot>("./api/session/next_window", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),

  runArena: (params: {
    target_id: string
    seed: number
    steps: number
    units: UnitsMode
    unpaired: boolean
    dims?: string
    controllers: string[]
    include_contrib?: boolean
  }) =>
    apiFetch<ArenaResult>("./api/arena/run", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  runConform: (steps = 16) =>
    apiFetch<ConformResult>("./api/conform", {
      method: "POST",
      body: JSON.stringify({ steps }),
    }),
}
