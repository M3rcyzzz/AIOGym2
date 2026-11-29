import { fmtNum, type Tr } from "../lib/format"
import type { StructInfo, TickData, XRayState } from "../types"

interface CouplingProps {
  struct: StructInfo
  xray?: XRayState | null
  selectedCv: number | null
  selectedMv: number | null
  onSelectCv: (slot: number | null) => void
  onSelectMv: (slot: number | null) => void
  tr: Tr
}

export function CouplingMatrixView({
  struct,
  xray,
  selectedCv,
  selectedMv,
  onSelectCv,
  onSelectMv,
  tr,
}: CouplingProps) {
  const K = xray?.gain_matrix ?? struct.gain_matrix
  const D = xray?.dead_steps ?? struct.dead_matrix
  const maxAbs = Math.max(1e-6, ...K.flatMap((row) => row.map((v) => Math.abs(v))))

  return (
    <div className="p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-[13px] font-semibold text-foreground">
            {tr("Live Steady-State Gain Matrix K & Transport Dead Time θ", "实时稳态增益矩阵 K 与纯滞后步数 θ")}
          </h4>
          <p className="text-[12px] text-muted-foreground">
            {tr(
              "Blue = positive gain, Orange = negative gain, Green outline = primary paired loop. Click any cell to focus.",
              "蓝色为正增益，橙色为负增益，绿框为默认配对主回路；点击任意单元格可联动高亮趋势图。"
            )}
          </p>
        </div>
        <div className="flex items-center gap-3 text-[12px] text-muted-foreground">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-[2px] bg-[#2a78d6]/25 border border-[#2a78d6]" />
            +K
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-[2px] bg-[#eb6834]/25 border border-[#eb6834]" />
            −K
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-[2px] border-2 border-[#73b200] bg-[#f0fbd2]" />
            {tr("Paired", "配对")}
          </span>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-[12px]">
          <thead>
            <tr>
              <th className="border bg-surface px-2.5 py-1.5 text-left font-medium text-muted-foreground">
                CV \ MV
              </th>
              {struct.mvs.map((mv) => (
                <th
                  key={mv.slot}
                  onClick={() => onSelectMv(selectedMv === mv.slot ? null : mv.slot)}
                  className={`cursor-pointer border px-2.5 py-1.5 text-center font-semibold transition-colors ${
                    selectedMv === mv.slot ? "bg-accent text-foreground" : "bg-surface text-foreground hover:bg-muted"
                  }`}
                >
                  <div className="num">{mv.name}</div>
                  <div className="text-[11px] font-normal text-muted-foreground">
                    {mv.sign > 0 ? "+1" : mv.sign < 0 ? "−1" : "0"}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {struct.rows.map((row, i) => (
              <tr key={row.slot}>
                <td
                  onClick={() => onSelectCv(selectedCv === i ? null : i)}
                  className={`cursor-pointer border px-2.5 py-1.5 font-medium transition-colors ${
                    selectedCv === i ? "bg-accent text-foreground" : "bg-surface text-foreground hover:bg-muted"
                  }`}
                >
                  <span className="num font-semibold">{row.name}</span>
                  <span className="ml-1.5 text-[11px] text-muted-foreground">
                    {row.role === "tracked" ? "" : row.role}
                  </span>
                </td>
                {struct.mvs.map((mv, j) => {
                  const val = K[i]?.[j] ?? 0
                  const dead = D[i]?.[j] ?? 0
                  const ratio = Math.min(1, Math.abs(val) / maxAbs)
                  const paired = row.paired_mv === j
                  const alpha = Math.max(0.04, ratio * 0.32)
                  const bg =
                    Math.abs(val) < 1e-4
                      ? "#ffffff"
                      : val > 0
                        ? `rgba(42, 120, 214, ${alpha.toFixed(2)})`
                        : `rgba(235, 104, 52, ${alpha.toFixed(2)})`
                  return (
                    <td
                      key={mv.slot}
                      onClick={() => {
                        onSelectCv(i)
                        onSelectMv(j)
                      }}
                      style={{ backgroundColor: bg }}
                      className={`cursor-pointer border px-2 py-1.5 text-center transition-all ${
                        paired ? "shadow-[inset_0_0_0_2px_#73b200]" : ""
                      }`}
                    >
                      <div className="num font-medium text-foreground">{Math.abs(val) < 1e-4 ? "0" : fmtNum(val, 2)}</div>
                      {dead > 0 && <div className="num text-[10px] text-muted-foreground">θ={dead}</div>}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

interface XRayProps {
  struct: StructInfo
  tick: TickData | null
  xray: XRayState | null
  tr: Tr
}

export function XRayPhysicsView({ struct, tick, xray, tr }: XRayProps) {
  if (!xray || !tick) {
    return (
      <div className="p-6 text-center text-[13px] text-muted-foreground">
        {tr("Step the simulator to inspect privileged PhysicsState.", "步进仿真以查看特权物理真值状态。")}
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-4 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-[4px] border border-[#f1c9a3] bg-warn-bg px-3 py-2 text-[12px] text-warn">
        <span className="font-semibold">
          {tr(
            "PRIVILEGED X-RAY · hflash.physics_state() — Ground truth hidden from public controllers (for Asymmetric RL Critics & Diagnostics only)",
            "特权 X-Ray 透视 · hflash.physics_state() — 公开控制器严格不可见（仅供训练期非对称价值网络与物理诊断）"
          )}
        </span>
        <span className="num font-medium">
          φ={fmtNum(xray.time_scale, 3)} · {xray.is_mech ? `ODE/DAE nx=${xray.n_mech_states}` : "Linear Kernel"}
        </span>
      </div>

      {/* Transport Delay Buffer Pipeline */}
      <div>
        <div className="mb-1.5 flex items-center justify-between">
          <h4 className="text-[13px] font-semibold">
            {tr("Transport Delay Pipeline (delay_buffer · latest 24 taps)", "纯滞后传输管道缓冲（delay_buffer · 最近 24 拍）")}
          </h4>
          <span className="num text-[11px] text-muted-foreground">tap 0 (newest) → tap {xray.delay_taps - 1}</span>
        </div>
        <div className="flex flex-col gap-1.5 rounded-[4px] border bg-surface p-2.5">
          {struct.mvs.map((mv, j) => {
            const taps = xray.delay_buffer[j] || []
            return (
              <div key={mv.slot} className="flex items-center gap-2">
                <span className="num w-16 shrink-0 truncate text-[12px] font-medium text-foreground">{mv.name}</span>
                <div className="grid flex-1 gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.max(taps.length, 1)}, minmax(0, 1fr))` }}>
                  {taps.map((v, tIdx) => {
                    const f = Math.max(0, Math.min(1, v))
                    const bg = `rgba(5, 11, 20, ${(0.08 + f * 0.78).toFixed(2)})`
                    return (
                      <div
                        key={tIdx}
                        title={`${mv.name} tap[${tIdx}] = ${fmtNum(v, 3)}`}
                        className="h-4 rounded-[2px]"
                        style={{ backgroundColor: bg }}
                      />
                    )
                  })}
                </div>
                <span className="num w-12 text-right text-[11px] text-muted-foreground">{fmtNum(taps[0], 2)}</span>
              </div>
            )
          })}
        </div>
      </div>

      {/* True vs Measured & Valve Stem Lag side-by-side */}
      <div className="grid gap-3 md:grid-cols-2">
        <div className="rounded-[4px] border bg-card p-2.5">
          <h4 className="mb-2 text-[12px] font-semibold text-foreground">
            {tr("True vs Measured CVs (Noise / Drift / Fault Delta)", "CV 物理真值 vs 测量读数（噪声 / 漂移残差）")}
          </h4>
          <table className="w-full text-[12px]">
            <thead>
              <tr className="border-b text-left text-[11px] text-muted-foreground">
                <th className="py-1">CV</th>
                <th className="py-1 text-right">y_true</th>
                <th className="py-1 text-right">y_meas</th>
                <th className="py-1 text-right">Δ</th>
              </tr>
            </thead>
            <tbody>
              {struct.rows.map((r, i) => {
                const yt = tick.y_true[i] ?? 0
                const ym = tick.y_meas[i] ?? 0
                const delta = ym - yt
                const big = Math.abs(delta) > Math.max(r.band * 0.5, 1e-4)
                return (
                  <tr key={r.slot} className="border-b last:border-b-0">
                    <td className="num py-1 font-medium">{r.name}</td>
                    <td className="num py-1 text-right">{fmtNum(yt)}</td>
                    <td className="num py-1 text-right">{tick.known[i] ? fmtNum(ym) : "BAD"}</td>
                    <td className={`num py-1 text-right ${big ? "font-semibold text-warn" : "text-muted-foreground"}`}>
                      {delta >= 0 ? "+" : ""}
                      {fmtNum(delta)}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="rounded-[4px] border bg-card p-2.5">
          <h4 className="mb-2 text-[12px] font-semibold text-foreground">
            {tr("Actuator Chain (Command → Stem xv → Actual Flow)", "执行器链路（指令 → 阀杆位置 xv → 实际开度）")}
          </h4>
          <table className="w-full text-[12px]">
            <thead>
              <tr className="border-b text-left text-[11px] text-muted-foreground">
                <th className="py-1">MV</th>
                <th className="py-1 text-right">u_cmd</th>
                <th className="py-1 text-right">xv</th>
                <th className="py-1 text-right">u_act</th>
              </tr>
            </thead>
            <tbody>
              {struct.mvs.map((m, j) => {
                const uc = tick.u_cmd[j] ?? 0
                const xv = tick.valve_stem[j] ?? uc
                const ua = tick.u_act[j] ?? uc
                const lag = Math.abs(uc - ua) > Math.max(m.slew * 0.35, 1e-4)
                return (
                  <tr key={m.slot} className="border-b last:border-b-0">
                    <td className="num py-1 font-medium">{m.name}</td>
                    <td className="num py-1 text-right">{fmtNum(uc)}</td>
                    <td className="num py-1 text-right">{fmtNum(xv)}</td>
                    <td className={`num py-1 text-right ${lag ? "font-semibold text-warn" : ""}`}>{fmtNum(ua)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {xray.mech_x_sample && xray.mech_x_sample.length > 0 && (
            <div className="mt-2.5 border-t pt-2">
              <div className="mb-1 text-[11px] text-muted-foreground">
                {tr(`Internal ODE State x[0..${xray.mech_x_sample.length - 1}]`, `机理内部状态向量 x[0..${xray.mech_x_sample.length - 1}]`)}
              </div>
              <div className="num flex flex-wrap gap-1 text-[11px] text-foreground">
                {xray.mech_x_sample.slice(0, 8).map((v, idx) => (
                  <span key={idx} className="rounded-[3px] border bg-surface px-1.5 py-0.5">
                    x{idx}={fmtNum(v, 2)}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
