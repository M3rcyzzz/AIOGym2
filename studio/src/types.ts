export type Lang = "en" | "zh"
export type UnitsMode = "physical" | "normalized"
export type WorkspaceTab = "control" | "arena" | "catalog"
export type StageView = "schematic" | "topology" | "matrix" | "xray"

export type SceneSplit = "train" | "eval"
export type SceneKind = "mech" | "gen"

export interface PlantCatalogItem {
  id: string
  alias: string
  split: SceneSplit
  scene_kind: "mech"
  suite: "core_suite" | "modern_suite" | "contrib_suite"
  domain: string
  title: string
  title_zh: string
  summary: string
  summary_zh: string
  regime_tags: string[]
  license: string
  heldout: boolean
  has_trip: boolean
  is_dae: boolean
  nx: number
  nmv: number
  ncv: number
  nd: number
  nq: number
  dt: number
  schematic: string
  citation: string | null
}

export interface PriorCatalogItem {
  id: string
  split: "train"
  scene_kind: "gen"
  title: string
  title_zh: string
  summary: string
  summary_zh: string
}

export interface MixtureCatalogItem {
  id: string
  weights: Record<string, number>
}

export interface SuiteCatalogItem {
  name: string
  track: string
  description: string
  dims: number[]
  n_units: number
  n_windows: number
  steps_per_window: number
  seed: number
  permuted: boolean
  unpaired: boolean
  license_tier: string
  families: string[]
  prior_family: string | null
  ablation_of: string | null
  counts_in_overall: boolean
}

export interface ControllerCatalogItem {
  id: string
  label: string
  label_zh: string
  tier: "public" | "privileged" | "operator"
  privileged: boolean
  arena_default: boolean
  description: string
  description_zh: string
}

export interface FaultCatalogItem {
  kind: string
  target: "cv" | "mv"
  label: string
  label_zh: string
  default_dur: number
  default_param: number
  param_label: string | null
  description: string
  description_zh: string
}

export interface CatalogPayload {
  schema: string
  counts: {
    train: number
    train_mech: number
    train_gen: number
    eval: number
    plants: number
    priors: number
    mixtures: number
    suites: number
  }
  plants: PlantCatalogItem[]
  priors: PriorCatalogItem[]
  mixtures: MixtureCatalogItem[]
  suites: SuiteCatalogItem[]
  controllers: ControllerCatalogItem[]
  faults: FaultCatalogItem[]
  fault_kinds: string[]
  contrib_notice: string
}

export interface RowInfo {
  slot: number
  index: number
  name: string
  unit: string
  role: "tracked" | "zone" | "dv"
  integrating: boolean
  stock: boolean
  curve_kind: number
  analyzer_period: number
  band: number
  paired_mv: number | null
}

export interface MvInfo {
  slot: number
  index: number
  name: string
  unit: string
  slew: number
  u_lo: number
  u_hi: number
  sign: number
  paired_cv: number | null
}

export interface StructInfo {
  plant_id: string
  schematic: string
  dt_s: number
  k_first: number
  units: UnitsMode
  ncv: number
  nmv: number
  active_rows: number[]
  active_mvs: number[]
  rows: RowInfo[]
  mvs: MvInfo[]
  gain_matrix: number[][]
  dead_matrix: number[][]
}

export interface StudioEvent {
  k: number
  t_s: number
  kind_id: number
  key: string
  cat: string
  label: string
  label_zh: string
  ramp: number
  operator?: boolean
}

export interface ActiveFault {
  slot: number
  kind: string
  k0: number
  dur: number
  k_end: number
  param: number
  cv_slots: number[]
  mv_slots: number[]
  status: "active" | "scheduled" | "cleared"
}

export interface TickData {
  k: number
  t_s: number
  window: number
  seg: number
  failed: boolean
  tripped: boolean
  loss: number
  cost: number
  track: number
  zone: number
  move: number
  y_meas: number[]
  y_true: number[]
  target: number[]
  ref: number[]
  ok_lo: number[]
  ok_hi: number[]
  lo: (number | null)[]
  hi: (number | null)[]
  outside: boolean[]
  known: boolean[]
  age: number[]
  u_cmd: number[]
  u_act: number[]
  valve_stem: number[]
  u_lo: number[]
  u_hi: number[]
  action: number[]
}

export interface SessionMetrics {
  k: number
  horizon: number
  window: number
  done: boolean
  safe: boolean
  failed: boolean
  tripped: boolean
  mean_loss: number
  in_spec_pct: number
  scored_steps: number
}

export interface XRayState {
  time_scale: number
  is_mech: boolean
  n_mech_states: number
  mech_x_sample: number[] | null
  disturbance_true: number[]
  dead_steps: number[][]
  gain_matrix: number[][]
  delay_taps: number
  delay_buffer: number[][]
}

export interface SessionSnapshot {
  session_id: string
  target_id: string
  source_kind: "mech" | "prior"
  plant_name: string
  seed: number
  units: UnitsMode
  unpaired: boolean
  permute_slots: boolean
  controller_id: string
  controller_privileged: boolean
  struct: StructInfo
  events: StudioEvent[]
  metrics: SessionMetrics
  active_faults: ActiveFault[]
  xray: XRayState
  latest: TickData | null
  history: TickData[] | null
}

export interface StepResponse {
  session_id: string
  controller_id: string
  ticks: TickData[]
  metrics: SessionMetrics
  active_faults: ActiveFault[]
  xray: XRayState
}

export interface ArenaLeaderboardRow {
  controller: string
  privileged: boolean
  aiogym_score: number | null
  rel_vs_hold_pct: number
  mean_loss: number
  safe_pct: number
  in_spec_pct: number
  failed: boolean
  tripped: boolean
  elapsed_s: number
}

export interface ArenaControllerTrace extends ArenaLeaderboardRow {
  y_true: number[][]
  y_meas: number[][]
  target: number[][]
  ref: number[][]
  ok_lo: number[][]
  ok_hi: number[][]
  u: number[][]
  outside: number[][]
  loss: number[]
}

export interface ArenaResult {
  schema: string
  version: string
  target_id: string
  source_kind: string
  plant_name: string
  seed: number
  steps: number
  units: UnitsMode
  unpaired: boolean
  has_oracle_anchor: boolean
  hold_loss: number
  oracle_loss: number | null
  elapsed_s: number
  struct: StructInfo
  events: StudioEvent[]
  leaderboard: ArenaLeaderboardRow[]
  controllers: Record<string, ArenaControllerTrace>
}

export interface ConformGate {
  name: string
  passed: boolean
  detail: string
  elapsed_s: number
}

export interface ConformResult {
  schema: string
  version: string
  passed: boolean
  n_passed: number
  n_total: number
  total_elapsed_s: number
  gates: ConformGate[]
}
