# `aio.control/v1` — Stable User Interface Specification & Four-Way Semantic Mapping

- **Interface Version**: `aio.control/v1`
- **Adapter Reference**: `aio/m4/control_v1.py` (`m4-control-v1-adapter/1.0.0`)
- **Machine-Readable Schema**: [aio-control-v1.schema.json](aio-control-v1.schema.json)
- **Constitutional Basis**: [docs/aio-constitution.md](aio-constitution.md) §2.3

---

## 1. Design Contract

1. **Stable Engineering Interface**: Within major version `aio.control/v1`, sites may swap AIO model packages using the exact same point table (`version: aio.control/v1`), append-only causal events, and optional engineering links — never supplying model-specific tensors, engineered features, or internal state.
2. **Model Architectural Freedom**: External fields never dictate internal tensor layout, feature columns, attention structure, role embeddings, or training algorithms. A network may treat `pid_sp` and `direct` MVs identically while the package strictly enforces write address (`command`), effective base (`applied`), inner feedback (`actual`), limits, directional travel, quantization, staleness, and write authority.
3. **Full-Package Acceptance**: Acceptance runs end-to-end on the delivered model package (point table → causal event ingestion → neural inference → action conversion & safety/authority gating), never leaking future information or simulator internals, and never embedding hidden PID/MPC control laws in adapters.
4. **Independent Versioning**: Interface major version (`aio.control/v1`), model version (`AIO M.<ver>.<params>.<feature>`), and site point-table `revision` evolve independently.

---

## 2. Four-Way Semantic Mapping Table (`Site <-> Training <-> Bench <-> Release Package`)

| Physical Concept | Site `aio.control/v1` | M.4 Training Arena | HFlash Bench (`Obs`) | Release Package / Adapter | Handling |
|---|---|---|---|---|---|
| CV PV | `cv.<id>.pv` + event `<id>.pv` | `hist/snap[:, :C, 0] = norm(pv)` | `Obs['cv_value']` | `ControlV1Session` / `encode(values)` | `used_by_policy` |
| CV target / zone | `cv.<id>.target`, `tolerance`, `zone={low,high}` | `hist/snap[:, :C, 3]`, `spec[:, :C, 0..2, 4]` | `cv_prev_target`, `cv_lo`, `cv_hi`, `cv_tol`, `cv_is_zone` | `ControlV1Session` / `encode(target, lower, upper, zone, tol)` | `used_by_policy` |
| CV priority | `cv.<id>.priority` | `spec[:, :C, 3]` | `cv_priority`, `cv_zone_weight` | `encode(priority)` | `used_by_policy` |
| CV operating limits | `cv.<id>.limits={low,high}` | Validity / range envelope | Plant trip envelope (external interlocks separate) | Adapter validity & range check | `handled_by_adapter` |
| DV read-only | `dv.<id>.pv` + event `<id>.pv` | `weight=0`, `prior possible_link=0` | `cv_is_dv == 1`, `cv_value` | Degrades cleanly to `ok=0` if stale/missing | `used_by_policy` |
| MV kind | `mv.<id>.kind` (`pid_sp` / `direct`) | `hist/snap[:, C:, 9]` (optional for model) | Unified MV (inner lag in plant physics) | Separate `command` address & `applied` base | `handled_by_adapter` |
| MV write address vs base | `mv.<id>.command` (address) vs `<id>.applied` (base `q`) | `hist/snap[:, C:, 0] = norm(accepted)` | `Obs['mv_pos']` | Legacy numeric `command`/`accepted` maps to `applied` **only** when confirmed effective | `used_by_policy` |
| MV actual & PID output | `<id>.actual`, optional `<id>.pid_output` | `hist/snap[:, C:, 4..6]` (`gap`, `seen`, `sat`) | Actuator position / sat | `pid_output` strictly separate (never aliased to `applied`) | `used_by_policy` / `telemetry_only` |
| MV sent & ack | `<id>.sent`, `<id>.ack` (`pending`/`accepted`/`partial`/`rejected`/`unknown`) | `hist/snap[:, C:, 7]` + self-derived `req_eff` | Confirmed step | Never fabricates `sent`; non-accepted blocks blind stacking | `handled_by_adapter` |
| MV authority | `<id>.mode`, `<id>.write_allowed` | `hist/snap[:, C:, 8]` (masked from loss when 0) | `Obs['mv_mask']` | `write_allowed=false` -> `status="unavailable"` with reason | `handled_by_adapter` |
| Directional travel & grid | `limits`, `max_step` (sym or `{down,up}`), `max_rate`, `resolution` | Nominal `step` clamp | `mv_lo`, `mv_hi`, `mv_slew`, `mv_slew_nom` | `elapsed = min(dt_real, period_s)`, directional min, furthest legal grid point in direction | `handled_by_adapter` |
| Causal clocks | `sampled_at <= available_at <= as_of`, `sequence`, `max_age_s`, `ttl_s` | `hist/snap[:, :, 2] = age_s` | `cv_age * dt`, `cv_known` | Late lab points never backfill past decisions; `valid_until` bounded by earliest expiry | `handled_by_adapter` |
| Process links | `links[{from, to, direction, connected, delay_s, response, known_at}]` | `prior (C, M, 3)` (causal `known_at <= as_of`) | `cv_mv_link`, `cv_mv_sign` | M.4 uses `direction`/`connected`; `delay_s`/`gain`/`response` declared `ignored_optional` | `used_by_policy` / `ignored_optional` |
| Commercial pricing / work orders | Not part of `aio.control/v1` | Strictly excluded (Constitution §2.1) | Not present | **Rejected explicitly** with field name | `unsupported_critical` |

---

## 3. Exact Action & Legacy Migration Rules

- **Effective base**: `q = applied`.
- **Decision interval**: `elapsed = min(dt_real, period_s)` (missed ticks never accumulate travel credit).
- **Directional available travel**:
  - `down_avail = min(q - low, max_step.down, max_rate.down * elapsed)` (omitting unconfigured terms; `0` if blocked).
  - `up_avail = min(high - q, max_step.up, max_rate.up * elapsed)` (omitting unconfigured terms; `0` if blocked).
- **Mapping `move ∈ [-1, 1]`**:
  - `delta_raw = max(move, 0) * up_avail - max(-move, 0) * down_avail`.
  - With `resolution`: snap to the furthest legal grid point in the target direction not exceeding `|delta_raw|`, within `[low, high]`; `delta = proposed - q`.
- **Legacy M.4 `bounded()` Migration (`legacy_m4_action_to_v1_move`)**:
  - Example: `applied = 79.6`, `high = 80.0`, `max_step = 2.0`, legacy `a = +0.5`:
    - Legacy `bounded()` clips `79.6 + 2.0 * 0.5 = 80.6` to `proposed = 80.0` (`delta = +0.4`).
    - Under `aio.control/v1`, `up_avail = min(80.0 - 79.6, 2.0) = 0.4`.
    - Therefore the compatibility adapter exports `move = +0.4 / 0.4 = +1.0` (producing exact `80.0`), **NOT** naive `+0.5` (which would falsely produce `79.8`). Zero travel never divides by zero.

---

## 4. Bilingual Mixed-Loop Example (EN / ZH)

### Mixed PID SP + Direct Valve Point Table (`heater_01`, Read-Only `shadow`)
```yaml
version: aio.control/v1
id: heater_01
revision: "7"
period_s: 10
max_age_s: 20
ttl_s: 5
cv:
  temperature:
    pv: TI101.PV
    unit: "°C"
    range: [0, 150]
    target: 80
    tolerance: 0.5
    limits: {low: 65, high: 92}
    priority: 1
mv:
  steam:
    kind: pid_sp
    command: FIC201.REMOTE_SP
    applied: FIC201.SP
    actual: FIC201.PV
    pid_output: FIC201.OUT_PCT
    mode: FIC201.MODE
    write_allowed: FIC201.APC_OK
    unit: "t/h"
    range: [0, 100]
    limits: {low: 20, high: 80}
    max_step: 2
    max_rate: 0.2
    resolution: 0.1
  cooling:
    kind: direct
    command: FV301.CMD
    applied: FV301.ACTIVE_CMD
    actual: FV301.POS
    mode: FV301.MODE
    write_allowed: FV301.APC_OK
    unit: "%"
    range: [0, 100]
    limits: {low: 5, high: 95}
    max_step: {down: 4, up: 3}
    resolution: 0.5
dv:
  feed_temp:
    pv: TI001.PV
    unit: "°C"
    range: [0, 100]
    max_age_s: 45
links:
  - from: steam
    to: temperature
    direction: positive
    source: test
    known_at: "2026-08-12T10:00:00Z"
  - from: cooling
    to: temperature
    direction: negative
    source: engineering
```

### 中文要点说明
- 上例中 `steam`（`pid_sp`，写入 `FIC201.REMOTE_SP`，生效基准 `FIC201.SP = 51 t/h`，实测流量 `46 t/h`）与 `cooling`（`direct`，写入 `FV301.CMD`，生效基准 `FV301.ACTIVE_CMD = 30%`，实测阀位 `27%`）共用同一份点表与因果事件流。
- 神经网络可自由将两类 MV 统一编码，而发布包适配器按各自的生效基准、方向限步、分辨率与控制权分别产出建议，并区分主动保持（`active_hold`）、量化/限幅保持与不可用（`unavailable`, `proposed: null`）。

---

## 5. Changelog & Migration
- **v1.0.0 (2026-12-21, Issue #554)**: Initial `aio.control/v1` specification, JSON Schema, four-way mapping table, capability manifest, `ControlV1Session`, and `legacy_m4_action_to_v1_move` compatibility adapter. Preserves existing `release/huggingface/modeling_aio.py` and `aio/m4/handoff.py` entrypoints.
