import type { Lang } from "../types"

export type Tr = (en: string, zh: string) => string

export function makeTr(lang: Lang): Tr {
  return (en: string, zh: string) => (lang === "zh" ? zh : en)
}

export function fmtNum(v: number | null | undefined, digits?: number): string {
  if (v == null || !Number.isFinite(v)) return "—"
  const abs = Math.abs(v)
  if (digits != null) return v.toFixed(digits)
  if (abs >= 1000) return v.toFixed(1)
  if (abs >= 100) return v.toFixed(1)
  if (abs >= 10) return v.toFixed(2)
  if (abs >= 1) return v.toFixed(2)
  return v.toFixed(3)
}

export function fmtClock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  if (s < 3600) {
    const m = Math.floor(s / 60)
    const r = s % 60
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
  }
  if (s < 86400 * 2) {
    const h = Math.floor(s / 3600)
    const m = Math.floor((s % 3600) / 60)
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}h`
  }
  const d = Math.floor(s / 86400)
  const h = Math.floor((s % 86400) / 3600)
  return `${d}d ${String(h).padStart(2, "0")}h`
}

export function fmtDt(dt: number): string {
  if (dt < 60) return `${dt}s`
  if (dt < 3600) return `${dt / 60}m`
  return `${(dt / 3600).toFixed(1)}h`
}

export const EVENT_COLORS: Record<string, string> = {
  setpoint: "#2a78d6",
  disturbance: "#b45309",
  process: "#7a5aa6",
  limit: "#585c62",
  fault: "#b42318",
  other: "#585c62",
}

export const SERIES_COLORS = ["#050b14", "#2a78d6", "#eb6834", "#1baf7a", "#7a5aa6", "#585c62"]

export const CONTROLLER_COLORS: Record<string, string> = {
  static_mpc: "#2a78d6",
  simc_pi: "#eb6834",
  adaptive_mpc: "#1baf7a",
  step_test_mpc: "#7a5aa6",
  hold: "#8b9096",
  exact_linear_now: "#050b14",
  manual: "#73b200",
}

export const DOMAIN_LABELS: Record<string, [string, string]> = {
  refining: ["Refining", "炼油"],
  petrochemical: ["Petrochemical", "石化"],
  chemical_reactor: ["Chemical Reactor", "化工反应"],
  chemical_neutralization: ["pH Neutralization", "酸碱中和"],
  chemical_plant: ["Plantwide Process", "全厂流程"],
  hydraulics: ["Hydraulics", "液位水力"],
  bioprocess: ["Bioprocess", "生物发酵"],
  separation: ["Separation", "分离单元"],
  thermal_fired_heater: ["Fired Heater", "加热炉"],
  gas_network: ["Gas Network", "输气管网"],
  heat_transfer: ["Heat Transfer", "换热网络"],
  hvac_building: ["Building HVAC", "建筑暖通"],
  turbomachinery: ["Turbomachinery", "压缩机"],
  wastewater: ["Wastewater", "污水处理"],
  power_steam: ["Steam Power", "蒸汽动力"],
  polymerization: ["Polymerization", "聚合反应"],
  data_center: ["Data Center", "数据中心液冷"],
  clean_energy: ["Clean Energy", "绿氢新能源"],
  pulp_and_paper: ["Pulp & Paper", "造纸流程"],
  refrigeration: ["Refrigeration", "制冷循环"],
}

export const GATE_LABELS: Record<string, [string, string]> = {
  pack_sha256_integrity: ["Pack SHA-256 & Official Guard", "冻结包 SHA-256 与官方门禁"],
  frozen_rollout_determinism: ["Bit-Exact Frozen Determinism", "线性/机理冻结回放逐比特复现"],
  no_hidden_state_in_obs: ["Zero Hidden State in Obs", "公开观测零隐藏状态泄漏"],
  overlimit_action_equals_clipped: ["Over-Slew Clamping Parity", "超限动作与物理裁剪严格等价"],
  nan_inf_action_fail_and_lfail: ["NaN/Inf Fail Latch (L_FAIL=500)", "非法动作即时熔断与 500 罚分"],
  stock_mass_conservation: ["STOCK Mass Conservation", "守恒容器链总存量精确守恒"],
  static_mpc_zero_leakage: ["StaticMPC Zero-Leakage Audit", "静态模型 MPC 零参数泄漏校验"],
}
