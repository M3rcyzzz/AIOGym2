# AIO Engineering Input / Output Specification

**English** | [简体中文](io-spec.zh-CN.md)

This document defines the **engineering / plant-side input and output interface** between an industrial process unit (DCS / SCADA / historian) and an AIO multivariable controller. It specifies exactly what a plant engineer or system integrator supplies to AIO and what AIO returns at each control cycle—strictly in engineering units, independent of any internal controller representation.

Related references:
- Machine-readable site wire protocol (`aio.control/v1`): [docs/aio-control-v1.md](aio-control-v1.md) · [docs/aio-control-v1.schema.json](aio-control-v1.schema.json)

---

## 1. Scope & Engineering Boundary

### 1.1 Engineering-Unit Interface & Zero Plant Model

- **Stateless-weights, per-unit-context APC**: AIO runs a single set of controller weights across units while maintaining an isolated runtime context per plant unit. All inputs and outputs are expressed in native **engineering units** (`°C`, `MPa`, `kPa`, `t/h`, `m³/h`, `%`, `rpm`, etc.) across arbitrary unit scales (from `1×1` single loops to large multivariable units).
- **Zero plant model required**: Engineers do **not** provide transfer functions, process gains, time constants, dead times, differential equations, or step-test identification models. Only live and historical DCS instrumentation, control objectives, operating limits, and optional coarse direction hints are required.
- **Minimal self-derived interface**: Site integrations supply only raw DCS tags, operating envelopes, and mode/quality signals. Derived quantities (such as step-to-step changes, active-bound inference from finite vs. omitted limits, and saturation indicators) are handled internally rather than manually configured by plant engineers.

### 1.2 Permitted Inputs vs. Excluded Information

| Category | Provided by the Plant / DCS | Not Required / Excluded |
|---|---|---|
| **Process measurements** | Causal CV measurements (`PV`), measurement timestamps / analyzer age, data validity / quality, optional read-only measured disturbances (`DV`) | Unmeasured internal states, future readings, backfilled late laboratory assays rewritten into past timestamps |
| **Control objectives** | Point setpoints (`target`) or allowable operating zones (`[lo, hi]`), tolerances / deadbands, relative priorities | Commercial unit prices, utility tariffs, business work orders, economic dispatch SLAs |
| **Actuation & limits** | MV actuation mode, operating bounds `[u_lo, u_hi]`, max step `Δu_max` (and optional rate/resolution), authority / Auto–Manual status, saturation status, and separated `requested` / `accepted` / `actual` signals | Detailed valve characterization curves, stiction/friction coefficients, unexposed mechanical parameters |
| **Process structure** | Optional 3-field qualitative CV–MV relation table (`may_couple`, `direction`, `direction_known`) | Transfer functions, gain magnitudes, time constants, dead times, mechanistic ODE/DAE equations |

### 1.3 Independent Safety Boundary

- Existing plant **Safety Instrumented Systems (SIS / ESD)**, hardware trips, DCS high/low clamps, rate limiters, operator authority, and emergency fallback logic remain **strictly independent outside AIO**.
- AIO issues bounded move suggestions strictly within operator-authorized envelopes. Loss of communication, invalid inputs, or revoked authority causes AIO to refuse movement (zero move), while the DCS holds the last accepted setpoint/command and retains full protection authority.

---

## 2. Inputs Provided by the Plant / DCS

### 2.1 Controlled Variables (CV)

Each controlled variable represents a process quality, safety-margin, or operational variable to be tracked or kept inside an allowable operating band.

| Field | Requirement | Engineering Meaning |
|---|---|---|
| **Tag ID** | Required | Unique DCS/SCADA tag or channel identifier (e.g., `TIC101.PV`, `PIC102.PV`) |
| **Engineering unit** | Required | Physical unit string (`°C`, `MPa`, `m³/h`, `%`, `ppm`, etc.) |
| **Measured value (`PV`)** | Required | Live process measurement in engineering units |
| **Control objective** | Required | Either a **single setpoint** (`target`) **or** an **allowable operating zone** (`[lo, hi]`) |
| **Tolerance / band** | Optional | Acceptable deadband / control tolerance around the setpoint or zone boundary |
| **Priority** | Optional | Non-negative relative importance weighting across CVs during constrained trade-offs |
| **Timestamp & analyzer age** | Required | Sample timestamp and measurement age (in seconds), supporting slow laboratory assays, online analyzers, and multi-rate sensors causally without backfilling past steps |
| **Data validity / quality** | Required | Point quality / health status (`good`, `bad`, `uncertain`, or stale/expired) |
| **Operating range / limits** | Optional | Instrument span (`range`) and alarm/operating envelope (`limits: {low, high}`) |

### 2.2 Manipulated Variables (MV) & Three-Signal Separation

AIO supports **mixed actuation hierarchies simultaneously on the same unit**:
- **PID setpoint (`pid_sp`)**: writes to the remote setpoint of an existing regulatory PID loop (e.g., flow, pressure, or temperature cascade controller).
- **Direct valve / actuator (`direct`)**: writes directly to a control valve or final control element.
- **Variable-speed drive (VFD)**: writes to a pump, fan, or compressor speed reference (configured either as a cascaded speed-loop setpoint or a direct drive command).

#### Per-MV Configuration & Live Fields

| Field | Requirement | Engineering Meaning |
|---|---|---|
| **Tag ID & unit** | Required | MV identifier and physical write unit (`t/h`, `m³/h`, `%`, `rpm`, `kW`, etc.) |
| **Actuation mode** | Required | Whether AIO writes to a regulatory PID setpoint (`pid_sp`), a direct valve/actuator (`direct`), or a variable-speed drive |
| **Operating bounds `[u_lo, u_hi]`** | Required | Active engineering low/high clamp limits permitted for AIO |
| **Max step per cycle `Δu_max`** | Required | Maximum allowed move per control cycle (symmetric scalar or asymmetric `{down, up}`); optional `max_rate` (per second) and write `resolution` |
| **Control authority / mode** | Required | Explicit write permission (`write_allowed`) and loop mode (`Auto` / `Remote` / `Cascade` / `APC` vs. `Manual` / `Local` / `Out-of-Service`) |
| **Saturation / limit status** | Recommended | Whether the actuator or lower-level PID loop is currently clamped at a high/low stop or output limit |
| **Command acknowledgement (`ack`)** | Recommended | DCS write confirmation status (`accepted`, `pending`, `partial`, `rejected`, `unknown`) |
| **Three MV signals** | Required (`accepted`) / Recommended (`requested`, `actual`) | Strictly separated `requested`, `accepted`, and `actual` quantities defined below |

#### Explicit Separation of the Three MV Signals

Every MV channel strictly separates three physical quantities that must **never** be merged into a single tag:

| Signal | Engineering Name | What It Represents | Role in Control |
|---|---|---|---|
| **1. `requested`** | Requested command | Value AIO (or the previous upper-layer controller) asked the DCS to write | Tracks intent and in-flight status; **never** used as the base for stacking unconfirmed moves |
| **2. `accepted`** | DCS-accepted command | Active setpoint or command actually accepted, clamped, and held by the DCS/PLC | **Mandatory anchor** ($u_{j,t-1}^{\text{accepted}}$) for computing the next move suggestion |
| **3. `actual`** | Actual feedback | Realized physical outcome—valve position readback or inner-loop `PV` (kept separate from inner PID output `pid_output`) | Exposes actuator stiction, valve saturation, or sluggish inner-loop tracking |

**Why these three signals routinely differ in real plants—and why separating them is mandatory:**
- **DCS clamping & rate limiting**: The DCS may clip or rate-limit a `requested` move before accepting it, leaving `accepted != requested`.
- **Operator overrides & partial writes**: An operator may intervene, adjust a setpoint manually, or reject a write while a request is in flight.
- **Actuator stiction, saturation & inner-loop lag**: Even after the DCS accepts a new setpoint (`accepted`), a sticky valve, saturated drive, or slow regulatory PID loop causes `actual` to lag behind or stall away from `accepted`.
- **Preventing blind stacking & step-limit violations**: Anchoring the next move on an unconfirmed `requested` value causes runaway windup if writes are rejected; anchoring on a lagging `actual` value can violate the configured `Δu_max` step limit relative to the active DCS setpoint.
- **Unit-commensurability discipline**: `actual` is compared directly against `accepted` only when both share a compatible physical dimension (for example, a valve opening in `%` on a `pid_sp` flow loop in `t/h` is never subtracted from the flow setpoint; inner `pid_output` is also kept separate and never aliased to `accepted`).

### 2.3 Disturbance Variables (DV, Optional)

Measured disturbances are upstream or environmental process signals that affect CVs but are not manipulated by AIO (e.g., feed flow rate, feed composition/temperature, fuel heating value, ambient air temperature).

| Field | Requirement | Engineering Meaning |
|---|---|---|
| **Tag ID & unit** | Required | DCS/SCADA tag identifier and physical unit |
| **Measured value (`PV`)** | Required | Live disturbance reading in engineering units |
| **Timestamp & age** | Required | Causal sample timestamp and measurement age (seconds) |
| **Data validity / quality** | Required | Sensor health/quality status; stale or bad DV readings degrade safely without blocking control |

### 2.4 Historical Process Data (Plant Historian)

At handover (prior to shadow mode or closed-loop takeover), AIO loads a causal per-tag time-series slice from the plant historian covering normal operation and routine moves:
- **Contents**: Timestamped CV `PV`s and objectives, DV `PV`s, and MV `requested` / `accepted` / `actual` histories in engineering units.
- **Operational metadata**: Point-level validity/quality flags, measurement timestamps/ages, control authority / Auto–Manual status, limit hits / saturation, and command acceptance records.
- **Benefit**: AIO infers unit dynamics, coupling directions, transport delays, and operating behavior directly from historical closed-loop data—**eliminating intrusive open-loop plant step testing**.

### 2.5 Optional CV–MV Relation Table

Engineers may optionally provide a lightweight qualitative CV–MV relation table containing **only three fields per CV–MV pair**:

| Field | Allowed Values | Meaning |
|---|---|---|
| `may_couple` | `yes` / `no` | Whether this MV can physically affect this CV |
| `direction` | `+` / `−` / `unknown` | Effective closed-loop steady-state sign from the **actual write-point** (`u_j` or `sp_j`) to the primary CV (raising the write-point raises `+` or lowers `−` the CV) |
| `direction_known` | `yes` / `no` | Whether the effective write-point direction is certified/known with engineering confidence; if `no`, leave `direction` blank/`unknown` |

No numerical gains, time constants, or dead times are entered. Any pair left `unknown` (`direction_known = no`) is inferred online from closed-loop history.

#### Write-Point → Primary CV Direction vs. Inner-Loop PID Action

`direction` (wire field `links[].direction` in `aio.control/v1`, observation field `gain_sign` in HFlash `Obs`) strictly denotes the **effective closed-loop steady-state direction from the actual write-point (`u_j` for a direct actuator or `sp_j` for a setpoint loop) to the primary CV**. It is strictly distinct from both:

- **Bare-actuator open-loop direction**: $\operatorname{sign}(\partial y_{\text{prim}} / \partial u_j)$, which applies only when AIO writes directly to the final control element or to a plant-native setpoint whose write-point sign matches.
- **Inner-loop PID direct/reverse acting sign (`sign(kp)`)**: the action sense of an inner regulatory PID loop. For example, feed and discharge flow PID loops on a vessel can both be direct-acting inner loops (`sign(kp) = +1`), yet raising the feed setpoint raises vessel level (`+`) while raising the discharge setpoint lowers vessel level (`−`).

When multiple inner regulatory loops are closed simultaneously on a coupled multivariable unit, closed-loop interaction across the inner loops can **invert the effective write-point sign** relative to a single-loop sign product. Any channel that is uncertified, undisclosed, singular/ill-conditioned, non-monotone (gain-reversing), or ambiguous **must remain `unknown`** (`direction_known = no`, `gain_sign = 0.0`) rather than falling back to bare-actuator sign or a single-loop product.

#### Public Observation Disclosure (HFlash `Obs`)

HFlash emits one unified canonical observation schema (`OBS_KEYS`, 36 keys) across every runner and environment, always disclosing write-point direction certification alongside CV/MV readings, bounds, and feedback:

| Scope | Default Setting | Public Observation Fields | Semantics & Role-Masking Contract |
|---|---|---|---|
| **Canonical observation (`OBS_KEYS`)** | Always present | CV/MV readings, bounds, bound-active flags, achieved-feedback & limit-conflict slots, `pairing`, `gain_sign`, `mv_wp_dir_known` (`(B, M)` float `1.0` / `0.0`), `mv_wp_dir_provenance` (`(B, M)` int64 `PRIOR_PROV_*`) | Single unified key set; uncertified, undisclosed, or gain-reversing write points publish `gain_sign = 0.0` and `mv_wp_dir_known = 0.0` while preserving `pairing` link provenance. `PRIOR_PROV_*` IDs: `0` (`PRIOR_PROV_BARE_ACTUATOR`), `1` (`PRIOR_PROV_PLANT_NATIVE_SP`), `2` (`PRIOR_PROV_OUTER_PI_UNVERIFIED`), `3` (`PRIOR_PROV_OUTER_PI_CERTIFIED`), `4` (`PRIOR_PROV_UNKNOWN`), `5` (`PRIOR_PROV_CERTIFIED_ROLE_HIDDEN`). When `expose_role_to_policy=False`, hidden roles are strictly masked to `PRIOR_PROV_CERTIFIED_ROLE_HIDDEN=5` (when known) or `PRIOR_PROV_UNKNOWN=4` (when unknown) |
| **Policy-visible wiring role** (`include_wiring_role=True`) | Opt-in (`False`) | `wiring_role_id` (`(B, M)` int64) | Public MV-ordered role ID masked to unknown whenever `expose_role_to_policy=False` or unwired (see [docs/aio-control-v1.md](aio-control-v1.md) for HFlash enum IDs) |
| **CV hard-limit vs. display-range masks** (`include_cv_limit_semantics=True`) | Opt-in (`False`) | `cv_lo_is_process_limit`, `cv_hi_is_process_limit` (`(B, C)` float `1.0` / `0.0`) | `1.0` iff `cv_lo` / `cv_hi` is an enforced operator process limit rather than a display range |

#### Concrete Plant Example (Chemical Reactor & Separator Unit)

| CV \ MV | Steam Flow (`FIC201.SP`) | Cooling Water (`FV301.CMD`) | Feed Flow (`FIC101.SP`) |
|---|---|---|---|
| **Reactor Temperature (`TIC101.PV`)** | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: −`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: unknown`<br>`direction_known: no` |
| **Reactor Pressure (`PIC102.PV`)** | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: −`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` |
| **Separator Level (`LIC103.PV`)** | `may_couple: no`<br>`direction: —`<br>`direction_known: yes` | `may_couple: no`<br>`direction: —`<br>`direction_known: yes` | `may_couple: yes`<br>`direction: +`<br>`direction_known: yes` |

---

## 3. Outputs Returned by AIO

### 3.1 Joint MV Move Suggestions

At every control cycle $t$, AIO evaluates all CVs, DVs, MVs, and active constraints jointly and returns, for each writable MV $j$:
- A **bounded step increment** $\Delta u_j \in [-\Delta u_{j,\max}, +\Delta u_{j,\max}]$ in engineering units (equivalently a normalized fraction $a_j \in [-1, 1]$ of the available directional travel, honoring optional asymmetric `{down, up}` step limits, `max_rate`, and write `resolution`).
- A **target suggestion** strictly anchored on the **last DCS-accepted value** $u_{j,t-1}^{\text{accepted}}$:

$$u_{j,t}^{\text{suggest}} = \operatorname{clip}\!\left(u_{j,t-1}^{\text{accepted}} + \Delta u_j,\; u_{j,\text{lo}},\; u_{j,\text{hi}}\right)$$

- **Channel status & expiry**: Each MV output carries an explicit action status (`suggest`, `active_hold`, or `unavailable` with a refusal reason) and a suggestion expiry timestamp (`valid_until` / `ttl_s`) so stale suggestions are never executed by the DCS.

### 3.2 Concrete Numerical Handover Example

Consider a flow-controlled loop handing over to AIO during a setpoint raise:

| Quantity | Value | Engineering Note |
|---|---|---|
| **Flow CV (`PV`)** | `54.28 m³/h` | Live measured flow |
| **Flow CV target** | `60.0 m³/h` | Operator target (`+5.72 m³/h` below target) |
| **MV operating bounds `[u_lo, u_hi]`** | `[20.0, 80.0] m³/h` | Permitted DCS setpoint envelope |
| **MV max step `Δu_max`** | `5.0 m³/h` | Maximum allowed setpoint move per cycle |
| **Last DCS-accepted SP (`accepted`)** | `46.0 m³/h` | Active setpoint currently held by DCS (**mandatory anchor**) |
| **Actual feedback (`actual`)** | `49.44 m³/h` | Realized inner-loop flow readback (differs from `accepted`) |
| **AIO suggested move `Δu`** | **`+4.69 m³/h`** | Bounded strictly within `[-5.0, +5.0] m³/h` (normalized `a = +0.938`) |
| **AIO new SP suggestion `u_suggest`** | **`50.7 m³/h`** (`50.69 m³/h`) | `clip(46.0 + 4.69, 20.0, 80.0) = 50.69 m³/h` (`50.7 m³/h` rounded to `0.1 m³/h` display) |

**Why anchoring on `accepted = 46.0 m³/h` matters**: If a controller mistakenly added `+4.69 m³/h` onto `actual = 49.44 m³/h`, it would request `54.13 m³/h`—an `+8.13 m³/h` jump above the DCS-active setpoint `46.0 m³/h`, violating the `5.0 m³/h` single-step limit.

### 3.3 Refusal & Fail-Safe Zero-Move Conditions

The engineering interface **must refuse to issue a move** (returning `Δu = 0` and an explicit refusal / hold status) whenever any condition below holds:

| Condition | Engineering Cause | Mandatory Interface Behavior |
|---|---|---|
| **Previous command unconfirmed (`in-flight unconfirmed`)** | Last written command is still `pending`, `rejected`, `partial`, or `unknown` in DCS acknowledgement | Return `Δu = 0` / refusal; never stack a second move on an unconfirmed write |
| **Authority revoked or Local / Manual mode** | `write_allowed = false`, loop switched to `Manual` / `Local` / `Out-of-Service`, or operator override active | Return `status = "unavailable"`, `Δu = 0`, `proposed = null` |
| **Critical CV measurement stale or invalid** | Bad sensor quality, communication dropout, or measurement age exceeds `max_age_s` | Refuse movement (`Δu = 0` / safe hold) until valid fresh readings resume |
| **Write period closed or actuator hard-blocked** | Outside the scheduled sampling/write window, conflicting limits (`u_lo > u_hi`), zero feasible travel, or external interlock block | Return `Δu = 0` / explicit hold or refusal reason |
| **Non-finite or malformed input packet** | `NaN` / `Inf` values, missing required fields, non-monotonic/invalid timestamps, or schema violation | Reject packet cleanly and issue `Δu = 0`; DCS holds last accepted value |

In all refusal or timeout cases, the DCS holds the last accepted command and existing plant SIS/ESD and regulatory loops remain fully active.

#### Single-Channel Delegation, Honest Hold Semantics & Coverage Telemetry

When selected MV channels are delegated away from AIO (for example, channels with `mv_wp_dir_known == 0.0` or explicit per-channel masks via `hflash.bench.delegation`), the physical meaning of a zero-move fallback (`du = 0`, `incumbent=None`) depends strictly on the channel's write-point type and must never be conflated:

| Write-Point Type | Behavior Under Zero-Move Delegation (`du = 0`, `incumbent=None`) | Physical Meaning |
|---|---|---|
| **Cascaded PID setpoint / plant-native setpoint (`pid_sp`)** | Holds the remote/native setpoint constant (`du = 0`) | Existing inner PI / plant-native regulatory loop **continues actively regulating** its inner PV at the held setpoint |
| **Direct valve / actuator (`direct`, or unwired)** | Strictly termed **"hold write-point (`du = 0`)"** | Holds the valve/actuator position constant — **not** an incumbent PID regulating the loop |
| **Explicit public fallback (`incumbent != None`)** | Executes `incumbent.act(obs)` on delegated channels | Delegated channels are driven by the supplied public fallback controller |

All delegated and non-delegated channels are scored together on the entire plant without cherry-picking taken-over subsets. Canonical telemetry keys emitted by `hflash.bench.delegation` (and `RolloutResult.delegation_audit`):

| Telemetry Key | Definition |
|---|---|
| `takeover_mv_coverage_pct` | Percentage of active writable MV-ticks controlled by the primary policy (alias: `assigned_mv_coverage_pct`) |
| `issuable_opportunity_coverage_pct` | Percentage of actual command-issue opportunities controlled by the primary policy, with strict denominator `active & mv_write_auth & mv_issue_eligible` (excluding closed write-window ticks) |
| `takeover_unit_full_pct`, `takeover_unit_partial_pct`, `takeover_unit_zero_pct` | Percentage of units with 100%, partial (`0% < cov < 100%`), and 0% writable MV takeover |
| `whole_plant_cost` | Exact mean official control loss across **all units and all CVs** |
| `delegated_hold_wp_mv_pct`, `delegated_inner_reg_hold_mv_pct`, `delegated_direct_hold_wp_mv_pct`, `delegated_role_hidden_hold_wp_mv_pct` | Share of active writable MV-ticks delegated overall and split honestly across disclosed inner-regulator SP hold, direct write-point hold, and role-hidden channels |

---

## 4. Engineering Integration Workflow & Wire Format

### 4.1 Five-Step Plant Integration Workflow

1. **Select CV, MV, and DV tags**: Identify controlled variables, manipulated variables (classifying each as PID setpoint, direct valve/actuator, or variable-speed drive), and optional measured disturbances.
2. **Configure operating envelopes & authority**: Define engineering units, targets or allowable zones `[lo, hi]`, tolerances, priorities, MV bounds `[u_lo, u_hi]`, max step `Δu_max` (plus optional rate/resolution), control cycle `period_s`, staleness limit `max_age_s`, and DCS authority/acknowledgement tags.
3. **Fill optional CV–MV relation table**: Enter known qualitative signs (`+` / `−`) and known non-couplings (`may_couple = no`); leave uncertain directions blank/`unknown` (`direction_known = no`).
4. **Load plant historian slice**: Export causal per-tag history (measurements, objectives, validity, authority, limit hits, and `requested` / `accepted` / `actual` signals) so AIO initializes unit context without step testing.
5. **Shadow mode verification → Gradual authorized takeover**: Run AIO in read-only shadow mode to verify move directions, step bounds, and refusal handling against live plant behavior, then grant write authority progressively while keeping existing DCS clamps and SIS interlocks independent.

### 4.2 Wire Format & JSON Example (`aio.control/v1`)

DCS/SCADA integrations exchange a static unit point table and per-cycle causal snapshots/suggestions conforming to the `aio.control/v1` specification ([docs/aio-control-v1.md](aio-control-v1.md)) and machine-readable JSON Schema ([docs/aio-control-v1.schema.json](aio-control-v1.schema.json)).

#### Unit Point Table Excerpt (`aio.control/v1`)

```json
{
  "version": "aio.control/v1",
  "id": "reactor_01",
  "revision": "1",
  "period_s": 10,
  "max_age_s": 20,
  "ttl_s": 5,
  "cv": {
    "reactor_temp": {
      "pv": "TIC101.PV",
      "unit": "°C",
      "target": 80.0,
      "tolerance": 0.5,
      "limits": { "low": 65.0, "high": 92.0 },
      "priority": 1
    },
    "separator_level": {
      "pv": "LIC103.PV",
      "unit": "%",
      "zone": { "low": 40.0, "high": 65.0 },
      "priority": 1
    }
  },
  "mv": {
    "steam_flow": {
      "kind": "pid_sp",
      "command": "FIC201.REMOTE_SP",
      "applied": "FIC201.SP",
      "actual": "FIC201.PV",
      "pid_output": "FIC201.OUT_PCT",
      "mode": "FIC201.MODE",
      "write_allowed": "FIC201.APC_OK",
      "unit": "t/h",
      "limits": { "low": 20.0, "high": 80.0 },
      "max_step": 2.0,
      "resolution": 0.1
    },
    "cooling_valve": {
      "kind": "direct",
      "command": "FV301.CMD",
      "applied": "FV301.ACTIVE_CMD",
      "actual": "FV301.POS",
      "mode": "FV301.MODE",
      "write_allowed": "FV301.APC_OK",
      "unit": "%",
      "limits": { "low": 5.0, "high": 95.0 },
      "max_step": { "down": 4.0, "up": 3.0 },
      "resolution": 0.5
    }
  },
  "dv": {
    "feed_temp": {
      "pv": "TI001.PV",
      "unit": "°C",
      "max_age_s": 45
    }
  },
  "links": [
    { "from": "steam_flow", "to": "reactor_temp", "connected": true, "direction": "positive" },
    { "from": "cooling_valve", "to": "reactor_temp", "connected": true, "direction": "negative" },
    { "from": "steam_flow", "to": "separator_level", "connected": false, "direction": "unknown" }
  ]
}
```

#### Per-Cycle Suggestion Response (`aio.control/v1`)

```json
{
  "version": "aio.control/v1",
  "id": "reactor_01",
  "revision": "1",
  "decision_mode": "shadow",
  "as_of": "2026-08-12T10:05:00Z",
  "valid_until": "2026-08-12T10:05:05Z",
  "moves": {
    "steam_flow": {
      "status": "suggest",
      "base": 51.0,
      "move": 0.4,
      "delta": 0.8,
      "proposed": 51.8,
      "unit": "t/h"
    },
    "cooling_valve": {
      "status": "unavailable",
      "base": 30.0,
      "move": 0.0,
      "delta": 0.0,
      "proposed": null,
      "unit": "%",
      "reason": "write_not_allowed"
    }
  }
}
```

#### Pipelined Execution Semantics & Site Protocol Boundary

In HFlash wired execution (`hflash.wiring` / `hflash.work_order`), channels configured with `in_flight_policy="ordered_pipelined"` (outside explicit `zero_delta_policy="resend_effective"`) use a single clean execution rule: whenever `pending_count > 0`, delta moves anchor on `last_sent_target` so consecutive pipelined packets chain cleanly onto the in-flight target without even/odd lane splitting. `compute_batch_sha256` computes one complete `"hflash-batch"` digest covering all physics and compiled wiring fields.

**Write-point slew & dynamic limit tightening (`#797`, `#839`, `#850`)**: Under **non-tightening dynamic write-point bounds** (when the settling target is not re-clamped by a tighter `[mv_write_point_lo, mv_write_point_hi]` interval than at issue time), consecutive adopted write-point values under `ordered_pipelined` differ by at most `min(2 * mv_write_point_slew, mv_write_point_hi - mv_write_point_lo)`. Under **dynamic limit tightening** between issue and settlement, adoption-time re-clamping onto the current tick's `[mv_write_point_lo, mv_write_point_hi]` (marking `WiringSimState.last_settled_clipped == True`, with no new observation fields) can shift `mv_write_point_pos` beyond `2 * mv_write_point_slew` onto the tightened bound even for a small idle-issued request; conformance and acceptance MUST therefore verify three invariants separately: (a) issued command step (`|cmd_delta| <= mv_write_point_slew` at issue time), (b) adoption dynamic-limit re-clamp (`mv_write_point_pos in [mv_write_point_lo, mv_write_point_hi]` with `last_settled_clipped == True` when tightened), and (c) commanded drive slew (`mv_pos` is the public **commanded drive position**, NOT physical valve-stem achieved feedback `mv_achieved` when `mv_ach_known == 1`): the interval-width bound `|mv_pos[t+1] - mv_pos[t]| <= mv_slew` (where `mv_slew = min(mv_slew_nom, mv_hi - mv_lo)`) holds **provided `mv_pos[t]` starts inside the current `[mv_lo, mv_hi]` interval**. When dynamic limit tightening leaves `mv_pos[t]` **outside** a newly narrowed `[mv_lo, mv_hi]` interval (where `mv_hi - mv_lo < mv_slew_nom`), the lower-layer executor clamps the drive target into `[mv_lo, mv_hi]` and returns `mv_pos` toward the interval by up to the effective slew rate (`|mv_pos[t+1] - mv_pos[t]| <= mv_slew_nom`, even under zero commands, `mv_pending_count == 0`, and unchanged `mv_write_point_pos`), which can exceed the narrowed span `mv_slew` until `mv_pos` re-enters `[mv_lo, mv_hi]` and must not be misclassified as physical valve-stem overspeed (actual physical valve/actuator feedback is reported separately in `mv_achieved` when `mv_ach_known == 1`).

**Site wire protocol boundary (`aio.control/v1`)**: `aio.control/v1` adds **no new site schema fields** for write-point direction disclosure (`mv_wp_dir_*`). Plant integrations continue to supply only the existing `aio.control/v1` fields (`links[].direction`, `links[].connected`, and optional adapter-handled `mv.<id>.in_flight_policy` in `{"single_in_flight", "ordered_pipelined", "unconfirmed"}`) defined in [docs/aio-control-v1.md](aio-control-v1.md) and [docs/aio-control-v1.schema.json](aio-control-v1.schema.json).
