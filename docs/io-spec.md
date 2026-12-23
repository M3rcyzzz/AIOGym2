# AIO Input / Output Interface Specification

**English** | [简体中文](io-spec.zh-CN.md)

This document defines the canonical input, output, execution, and deployment interface shared across AIO multivariable controllers, `hflash` environments, and site adapters. All field names, tensor shapes, units, gating rules, and checkpoint constraints below match the live implementation.

Related references:
- Site wire protocol (JSON/YAML point tables, causal event ingestion, directional travel & quantization): [docs/aio-control-v1.md](aio-control-v1.md) · [docs/aio-control-v1.schema.json](aio-control-v1.schema.json)
- Simulator and benchmark environment API: [docs/hflash.md](hflash.md) · [docs/aiogym-bench.md](aiogym-bench.md)

---

## 1. Design Principle & Zero-Leakage Information Boundary

A controller acts purely as a **causal process-control optimizer** operating on public plant instrumentation. It interacts with any plant through a single public contract without plant-specific equations, step-test models, or deploy-time control formulas.

### 1.1 Permitted vs. Forbidden Information

| Category | Permitted Public Inputs | Strictly Forbidden |
|---|---|---|
| **Process measurements** | Causal CV measurements (`pv`), measurement validity (`cv_known` / `quality`), measurement age / analyzer lag (`cv_age`), read-only measured disturbances (`dv`) | Hidden internal states, unmeasured disturbances, future measurements, backfilled late lab samples |
| **Control objectives** | Point targets (`cv_target`), operating zone bounds (`[cv_lo, cv_hi]`, active flags `cv_lo_active` / `cv_hi_active`), tolerance bands (`cv_tol`), channel priorities / weights (`cv_priority`, `cv_zone_weight`), optional causal upcoming target announcements (`ScheduleLedger`) | Commercial pricing (`price`, utility costs), business work orders (`work_order`), economic dispatch SLAs |
| **Actuation & limits** | MV requested command, DCS-accepted command, optional actual actuator / inner-loop feedback, operating limits `[mv_lo, mv_hi]`, slew limits (`mv_slew`, `mv_slew_nom`), write authority, sampling window, ack/in-flight state, saturation flag | True valve curves, stiction/friction coefficients, hidden supply caps when unexposed, simulator state objects (`ProcessBatch`, `SimState`, `ExternalPlantSpec`) |
| **Process structure** | Optional qualitative CV–MV relation prior `(possible_link, signed_dir, dir_known)` known causally at decision time | Plant ODE/DAE equations, transfer functions, gain magnitudes, time constants, dead times, RGA matrices |

### 1.2 Minimal Self-Derived Interface Principle

Derived features computable from raw instrument signals, declared ranges, or controller memory are computed internally rather than requested from site integrations:
- Previous normalized request (`mv_req`) is remembered from the controller's own prior issued action (or causally derived from `sent` / confirmed advisory / `(u_acc[t] - u_acc[t-1]) / slew`).
- Channel centers, half-spans, finite differences (`dy`, `d2y`, `dref`, `du`), frozen-sensor indicators (`is_flat`), actuator slip (`act_slip`), and bound-active inference from finite vs. `null` limits are all computed inside the encoder/adapter.

---

## 2. Channel Abstraction & Variable-Scale Topology (`N_cv × N_mv × N_dv`)

The interface is **scale-agnostic** and supports arbitrary plant dimensions from `1×1` single loops to `48×20+` plantwide units without architecture changes or channel-index embeddings:

- **Channel axes**:
  - In the site wire format (`aio.control/v1`), channels are declared in three explicit maps: `cv` (controlled variables), `mv` (manipulated variables), and optional `dv` (read-only measured disturbances).
  - In public step tensors (`Obs` and `ObsV2`), controlled CVs and read-only DVs share the CV axis (`C = N_cv_ctrl + N_dv`, with `M = N_mv`). A DV row is marked by `cv_is_dv = 1` (`is_dv = 1`), `is_zone = 0`, `cv_weight = 0`, and CV–MV prior `[0, 0, 1]`.
- **Slot-permutation equivariance (`S_C × S_M`)**:
  - Reordering CV rows (`row_perm`) or MV columns (`mv_perm`) jointly permutes 1-D channel arrays and the `(C, M)` pairing/prior matrices (`hflash.protocol.obs.apply_permutation`). Policy actions permute equivariantly and map back to canonical plant MV order via `unpermute_action`.
- **Mixed actuation hierarchies**:
  - A single plant may freely mix direct final elements and cascaded regulatory setpoint write points across its MV channels.
  - Simulator wiring roles (`hflash.wiring.WiringRole`):
    - `direct_actuator`: writes directly to a final element (valve/drive).
    - `built_in_sp`: writes to a plant-native regulatory setpoint port.
    - `outer_pi_sp`: writes to an outer PI cascade setpoint port (with its own write-point coordinate frame and bounds).
    - `unknown`: uncertified / undisclosed write-point role.
  - Site wire format (`aio.control/v1`): `mv.<id>.kind ∈ {"pid_sp", "direct"}`.
  - Policies may encode all MV roles uniformly, while the simulator/adapter strictly tracks each channel's write address, coordinate frame, accepted base, readback commensurability, limits, timing, and authority.

---

## 3. Public Step Input Contract (`Obs` / `ObsV2`)

### 3.1 Three Distinct MV Quantities

Every MV channel `j` strictly separates three physical quantities that must never be conflated:

| Quantity | Meaning | `aio.control/v1` | `hflash` `Obs` | `ObsV2` Input | Role in Control |
|---|---|---|---|---|---|
| **1. Requested command** (`u_cmd`) | Command asked by the upper-layer controller | Write address `command` + event `<id>.sent` | Previous action / `mv_req` | `mv_req ∈ [-1, 1]` | Causally tracks what was asked; **never** used as the base for stacking unconfirmed moves |
| **2. DCS-accepted command** (`u_acc`) | Active setpoint or command accepted and held by the DCS/PLC | Event `<id>.applied` | `mv_pos` (or `mv_write_point_pos` when wired) | `mv_acc` (+ `mv_prev_acc`) | **Mandatory anchor** `u_{j,t-1}^{accepted}` for computing `u_{j,t}` |
| **3. Actual feedback** (`u_act`) | Realized actuator position or inner-loop PV readback | Event `<id>.actual` (`actual_source`) | `mv_achieved` / `mv_actual` (`mv_write_point_achieved` when wired) | `mv_ach`, `mv_ach_ok` | Detects valve sticking, inner-loop lag, and slip (`act_slip`) **only** when commensurable with `u_acc` |

Additional readback hygiene rules:
- **Inner PID output (`pid_output`)** is kept strictly separate from `applied` and is never aliased as the MV write base.
- **Commensurability guard**: `u_acc - u_act` is computed only when both signals share a compatible physical dimension (`mv_ach_same_dim = 1` in wired `Obs`, `gap_subtractable = True` in `aio.control/v1`). For example, a `valve_position` (`%`) readback on a `pid_sp` (`t/h`) channel is never subtracted from the setpoint; `mv_ach_ok` is set to `0` instead. Exact case-sensitive SI linear scaling (e.g., `kg/h` ↔ `t/h`, `kW` ↔ `MW`) is supported by the `aio.control/v1` adapter.

### 3.2 Public Observation Dictionary (`hflash.protocol.obs.Obs` & `PublicSpec`)

`hflash.observe(batch, state, k, units=..., obs_version=...)` returns a semantic dictionary (`Obs`) paired with static channel metadata (`PublicSpec`: `ncv`, `nmv`, `dt`, `row_names`, `mv_names`, `units`, `paired`, `permuted`, `row_perm`, `mv_perm`, `cv_units`, `mv_units`). All tensors support unbatched `(C,)` / `(M,)` or batched `(B, C)` / `(B, M)` NumPy arrays or PyTorch tensors.

#### Versioned `Obs` Schema Profiles

| Profile | Keys | Capabilities | Added Keys |
|---|---:|---|---|
| `v1` | 26 | Base CV/MV/pairing/timing | 16 CV keys + 8 MV keys + `pairing` + `dt` |
| `v2` | 28 | `bound_active` | + `cv_lo_active`, `cv_hi_active` |
| `v3` (default) | 34 | `bound_active`, `mv_feedback`, `mv_lim_conflict` | + `mv_achieved`, `mv_prev_achieved`, `mv_sat`, `mv_ach_known`, `mv_prev_ach_known`, `mv_lim_conflict` |

#### Core `Obs` Fields (`obs_version="v3"`)

| Group | Key | Shape | Semantics & Range |
|---|---|---|---|
| **CV state & targets** | `cv_value`, `cv_prev` | `(..., C)` | Current and previous CV measurements (masked to `0` whenever `cv_known == 0`) |
| | `cv_target`, `cv_prev_target` | `(..., C)` | Current and previous point target / reference (`0` in normalized mode for current target) |
| | `cv_lo`, `cv_hi` | `(..., C)` | Lower and upper operating/zone bounds |
| | `cv_band`, `cv_tol` | `(..., C)` | Macro CV scale (`cv_band`) and true tolerance band (`cv_tol`) |
| **CV masks & metadata** | `cv_mask` | `(..., C)` | Active channel mask `{0, 1}` |
| | `cv_is_tracked`, `cv_is_zone`, `cv_is_dv` | `(..., C)` | Channel mode flags `{0, 1}` (tracked setpoint, zone constraint, read-only DV) |
| | `cv_known` | `(..., C)` | Measurement validity `{0, 1}` (`0` on bad quality or flagged dropout) |
| | `cv_age` | `(..., C)` | Measurement / analyzer age (`steps` when `units="normalized"`, `seconds = age * dt` when `units="physical"`) |
| | `cv_priority`, `cv_zone_weight` | `(..., C)` | Non-negative tracking priority and zone weight (`0` for DVs) |
| | `cv_lo_active`, `cv_hi_active` | `(..., C)` | Explicit active-bound indicators `{0, 1}` (`v2`+) |
| **MV state & limits** | `mv_pos`, `mv_prev_pos` | `(..., M)` | Current and previous DCS-accepted MV command |
| | `mv_lo`, `mv_hi` | `(..., M)` | Current MV operating bounds |
| | `mv_slew`, `mv_slew_nom` | `(..., M)` | Reachable single-step travel `min(slew, mv_hi - mv_lo)` and nominal action-`1.0` step `slew` |
| | `mv_mask` | `(..., M)` | Active MV mask `{0, 1}` (remains `1` for pinned MVs where `mv_lo == mv_hi`) |
| **MV feedback (`v3`)** | `mv_achieved`, `mv_prev_achieved` | `(..., M)` | Realized actuator / inner-loop feedback (falls back to `mv_pos`/`mv_prev_pos` with `known=0` when unexposed) |
| | `mv_ach_known`, `mv_prev_ach_known` | `(..., M)` | Readback validity masks `{0, 1}` |
| | `mv_sat` | `(..., M)` | Directional saturation indicator `{-1, 0, +1}` |
| | `mv_lim_conflict` | `(..., M)` | Limit-conflict flag `{0, 1}` |
| **Structure & clock** | `pairing` | `(..., C, M)` | Qualitative CV–MV link indicator `{0, 1}` (zeroed when `unpaired=True`) |
| | `gain_sign` | `(..., M)` | Coarse MV sign `{-1, 0, +1}` (zeroed when `unpaired=True` or uncertified `outer_pi_sp`) |
| | `dt` | `()` or `(B,)` | Decision period in seconds (`> 0`) |

#### Coordinate Modes: `units="physical"` vs. `units="normalized"`

- **`units="physical"`**: CVs and MVs remain in engineering units (`°C`, `kPa`, `t/h`, `%`, etc.); `cv_age` (and `mv_actual_age`) are reported in **seconds** (`age_steps * dt`). Unknown measurements (`cv_known == 0`) are still masked to `0`.
- **`units="normalized"`**:
  - CVs are centered at `target` and divided by `scale` (`band` for tracked CVs, half-range for zone/DV CVs): `cv_value = (y - target) / scale`, `cv_target = 0`, `cv_band = 1`, `cv_tol = tol / scale`, `cv_age = age_steps`.
  - MVs separate interval width from numerical scale so pinned boxes (`u_lo == u_hi`) remain well-conditioned:
    ```text
    width  = max(0, u_hi - u_lo)
    span   = max(width, max(slew / 64, 1e-9))
    radius = width / span                  # 1 for normal open intervals, 0 when pinned
    mv_pos = 2 * (u - u_lo) / span - radius
    mv_lo  = -radius,   mv_hi = +radius
    mv_slew = 2 * min(slew, width) / span,   mv_slew_nom = 2 * slew / span
    ```
- Downstream `ObsV2` encoders and `AIOM5PublicController` are **affine-scale and offset invariant** between `"physical"` and `"normalized"` (`< 1e-5` action difference).

#### Optional & Wired Public Keys

When a plant uses compiled wiring (`batch.wiring_spec`), decoupled readback, causal schedule announcements, or frame stamping, `Obs` carries additional public keys:

- **Wired authority & scheduling** (all 9 keys marked `*` are in `WIRED_PUBLIC_OBS_REQUIRED_KEYS`):
  - `mv_write_auth`* (`{0, 1}`: active, remote authorized, and not in local manual)
  - `mv_write_window_open`* (`{0, 1}`: `(k % period_ticks) == 0`)
  - `mv_confirmed`* (`{0, 1}`: healthy latest ack, not timed out, not `unconfirmed` policy, and authorized)
  - `mv_issue_eligible`* (`{0, 1}`: `mv_write_auth & mv_write_window_open & last_ack_ok & ~pending_timed_out & ~single_in_flight_blocked & ~is_unconfirmed`)
  - `mv_pending_count` (count of in-flight commands), `mv_pending_timed_out` (`{0, 1}`)
- **Wired write-point coordinates & readback**:
  - `mv_ach_same_dim`* (`{0, 1}`: readback shares physical dimension with write point)
  - `mv_write_point_pos`*, `mv_write_point_prev_pos`, `mv_write_point_lo`*, `mv_write_point_hi`*, `mv_write_point_slew`, `mv_write_point_slew_nom`*
  - `mv_write_point_achieved`, `mv_write_point_prev_achieved`, `mv_write_point_sp_readback`, `mv_write_point_prior_known`
  - `mv_sp_readback`, `mv_sp_readback_known`, `mv_prev_sp_readback`, `mv_prev_sp_readback_known`
- **Decoupled readback**: `mv_actual`, `mv_actual_known`, `mv_actual_age` (supporting `ReadbackSource ∈ {"actuator_pos", "sp_readback", "pid_output", "none"}` and `ReadbackMode ∈ {"normal", "none", "stale", "delayed"}`).
- **Optional per-pair sign**: `pair_sign` `(..., C, M)` in `{-1, 0, +1}` (overrides `pairing * gain_sign` when present).
- **Optional causal schedule**: `cv_sched_delta`, `cv_sched_tau_s`, `cv_sched_valid` `(..., C, K)` (`K = 2` by default) from `ScheduleLedger` (`status ∈ {"confirmed", "forecast", "revoked", "unknown"}`, strictly `available_time_s <= now_s`).
- **Optional coordinate frame IDs**: `cv_frame_id`, `mv_frame_id` (`int64` 63-bit deterministic SplitMix64 fingerprints).

### 3.3 Optional 3-Field CV–MV Relation Prior (`(B, C, M, 3)`)

Both `build_prior_v2_from_public_obs` (`aio/m4/m5_controller.py`) and `ControlV1Session._causal_prior` (`aio/m4/control_v1.py`) encode optional engineering topology into a `float32` tensor `prior` of shape `(B, C, M, 3)` (`F_PRIOR_V2 = 3`). The three entries per `(CV, MV)` pair are `[possible_link, signed_dir, dir_known]` (qualitatively: `[may_couple, sign, sign_known]`):

| Prior Triple `[possible_link, signed_dir, dir_known]` | Meaning | Source |
|---|---|---|
| `[1, +1, 1]` | Active CV–MV pair, known positive steady-state direction (`+1`) | Declared `direction: "positive"` or paired positive `pair_sign` / `gain_sign` |
| `[1, -1, 1]` | Active CV–MV pair, known negative steady-state direction (`-1`) | Declared `direction: "negative"` or paired negative `pair_sign` / `gain_sign` |
| `[1,  0, 0]` | Active CV–MV pair, direction unknown (inferred online from closed-loop history) | Unpaired mode, undeclared off-diagonal pair, `direction: "unknown"`, or uncertified `outer_pi_sp` |
| `[0,  0, 1]` | Confirmed no direct coupling | DV row (`is_dv = 1`), inactive channel, or explicit `connected: false` |

Rules:
- No gain magnitudes, transfer functions, time constants, or dead times are required or consumed.
- In `aio.control/v1`, any link with `known_at > as_of` is strictly hidden until `as_of >= known_at`.
- For wired `outer_pi_sp` or `unknown` write points, bare-actuator gain signs are never exposed unless explicitly certified (`prior_direction_certified=True` with `certified_gain_sign ∈ {-1, +1}`).

### 3.4 Neural Observation Contract (`aio.m5.obs_contract/v2` / `ObsV2`)

`aio/m4/obs_v2.py` (`OBS_CONTRACT_V2_VERSION = "aio.m5.obs_contract/v2"`) transforms public inputs into unit-invariant, pure-on-device `float32` tensors (`ObsV2Step`) and updates causal per-channel state (`ObsV2State`). Internal geometry executes in `float64` when inputs are `float64` to guarantee exact physical/normalized invariance.

Smooth compression uses odd-symmetric `symlog(x) = sign(x) * log(1 + |x|)` (no hard saturation clamp).

#### `ObsV2Step` Tensor Bundle (All `float32`)

| Tensor | Single-Tick Shape | Sequence Shape | Semantics |
|---|---|---|---|
| `cv_feat` | `(B, C, 25)` | `(B, T, C, 25)` | Per-channel CV/DV feature vector (`F_CV_V2 = 25`) |
| `mv_feat` | `(B, M, 16)` | `(B, T, M, 16)` | Per-channel MV feature vector (`F_MV_V2 = 16`) |
| `dy_innov` | `(B, C)` | `(B, T, C)` | Frozen-sensor-gated 1st-diff innovation `dy_tol * (1 - is_flat)` |
| `d2y_innov` | `(B, C)` | `(B, T, C)` | Frozen-sensor-gated 2nd-diff innovation `d2y_tol * (1 - is_flat)` |
| `du_innov` | `(B, M)` | `(B, T, M)` | Realized accepted MV increment in nominal slew units, clamped `[-10, 10]` |
| `cv_mask`, `mv_mask` | `(B, C)`, `(B, M)` | `(B, T, C)`, `(B, T, M)` | Active channel masks `{0, 1}` |
| `is_dv`, `is_flat`, `log_stiff`, `cv_weight`, `err_eff`, `viol_lo`, `viol_hi` | `(B, C)` | `(B, T, C)` | Direct views of key CV scalars for routing/memory heads |
| `mv_auth` | `(B, M)` | `(B, T, M)` | Write authority / issue eligibility `{0, 1}` |

In the temporal history buffer (`M5Policy.hist_ring`), `mv_feat` (16 dims) is zero-padded to `_HIST_TOKEN_DIM = max(F_CV_V2, F_MV_V2) = 25`, yielding a unified `(B, C + M, W, 25)` channel-token tensor.

#### Per-Channel CV Features (`CV_V2_FIELDS`, 25 dims)

| Index | Field | Formula / Semantics | Range / Notes |
|---:|---|---|---|
| 0 | `err_eff` | Setpoint CV: `symlog((ref - val) / tol_safe)`; Zone CV: `viol_lo - viol_hi` (`0` strictly inside active zone) | `0` when `cv_ok=0` or DV/inactive |
| 1 | `err_scale` | `symlog((ref_center - val) / scale_use)` gated by `ok_ctrl` | Macro deviation in `scale_use` units |
| 2 | `viol_lo` | `symlog(relu(lo_eff - val) / tol_safe)` when lower bound active & `ok_ctrl` | `>= 0` |
| 3 | `viol_hi` | `symlog(relu(val - hi_eff) / tol_safe)` when upper bound active & `ok_ctrl` | `>= 0` |
| 4 | `marg_lo` | `symlog(relu(val - lo_eff) / tol_safe)` when lower bound active & `ok_ctrl` | `>= 0` (headroom above lower bound) |
| 5 | `marg_hi` | `symlog(relu(hi_eff - val) / tol_safe)` when upper bound active & `ok_ctrl` | `>= 0` (headroom below upper bound) |
| 6 | `dy_tol` | `symlog((val - prev_val) / tol_safe)` when current & previous CV valid | Causal 1st difference |
| 7 | `dy_scale` | `symlog((val - prev_val) / scale_use)` when current & previous CV valid | Macro causal 1st difference |
| 8 | `d2y_tol` | `symlog(dy_tol_raw - prev_dy_tol)` when two consecutive valid deltas exist | Causal 2nd difference (integrating cues) |
| 9 | `dref_tol` | `symlog((ref - prev_ref) / tol_safe)` on tracked setpoint CVs | Causal target step/ramp cue |
| 10 | `lo_rel` | `symlog((lo_eff - ref_center) / scale_use)` when lower bound enabled | `0` if lower bound inactive |
| 11 | `hi_rel` | `symlog((hi_eff - ref_center) / scale_use)` when upper bound enabled | `0` if upper bound inactive |
| 12 | `tol_norm` | `clamp(tol_safe / scale_use, 1e-4, 10.0) * cv_mask` | Preserves true zone stiffness (`tol / zone_half`) |
| 13 | `log_stiff` | `log(clamp(zone_half / tol_safe, 1, 300)) / log(300)` on two-sided zones, else `0` | `[0, 1]` |
| 14 | `y_in_zone` | `1` iff zone CV, `cv_ok=1`, and within enabled `[lo_eff, hi_eff]` | `{0, 1}` |
| 15 | `is_flat` | Smooth consecutive frozen-sensor ramp over `flat_run_horizon = 8` ticks (`\|dy\|/scale <= 1e-4` full weight, `>= 4e-3` zero) | `[0, 1]`; `0` on cold start |
| 16 | `cv_age_norm` | `log1p(age_steps) / 5.0 * cv_mask` (`age_steps = cv_age / dt` if `units="physical"` else `cv_age`) | `>= 0` |
| 17 | `cv_ok` | Measurement validity mask (`cv_known & cv_mask`) | `{0, 1}` |
| 18 | `is_zone` | Zone CV indicator (`0` for DVs) | `{0, 1}` |
| 19 | `is_dv` | Read-only disturbance variable indicator | `{0, 1}` |
| 20 | `cv_weight` | `symlog(max(0, weight))` for controlled CVs (`0` for DVs/inactive) | `>= 0` |
| 21 | `log_dt` | `log1p(max(dt, 1e-6)) / 5.0 * cv_mask` | `>= 0` |
| 22 | `lo_active` | Tri-state lower-bound code: `+1` active (`>0.5`), `-1` inactive (`[0,0.5]`), `0` unknown (`None`/`NaN`/`<0`) | `{-1, 0, +1}` gated by `is_ctrl` |
| 23 | `hi_active` | Tri-state upper-bound code (`+1` active, `-1` inactive, `0` unknown) | `{-1, 0, +1}` gated by `is_ctrl` |
| 24 | `cv_mask` | Active channel mask | `{0, 1}` |

Zone geometry rules in `ObsV2`:
- Inactive display bounds (`lo_active` / `hi_active` in `[0, 0.5]`) are zero-gated **before** arithmetic so dummy display bounds never distort violations, margins, midpoints, or stiffness.
- Controlled zone CVs partition into 4 mutually-exclusive geometries: two-sided (`scale_use = max(0.5*(hi - lo), tol_safe)`, `ref_center = 0.5*(lo + hi)`), lower-only (`scale_use = tol_safe`, `ref_center = lo`), upper-only (`scale_use = tol_safe`, `ref_center = hi`), and unconstrained (`scale_use = tol_safe`, `ref_center = val`).

#### Per-Channel MV Features (`MV_V2_FIELDS`, 16 dims)

| Index | Field | Formula / Semantics | Range / Notes |
|---:|---|---|---|
| 0 | `u_norm` | `clamp(2*(u_acc - u_lo)/span - radius, -4, 4) * mv_mask` | `[-1, +1]` inside bounds (`0` when pinned) |
| 1 | `du_acc_sym` | `symlog((u_acc - prev_u_acc) / slew_nom)` | Realized accepted increment in nominal slew units |
| 2 | `mv_req` | Previous requested normalized move, clamped `[-2, 2]` (`0` if omitted) | `[-1, 1]` under normal operation |
| 3 | `slew_frac` | `clamp(2 * min(slew, width) / span, 0, 2) * mv_mask` | Reachable step fraction of box |
| 4 | `mv_headroom_lo` | `log1p(max(0, (u_acc - u_lo) / slew_nom)) * mv_mask` | `>= 0` (steps to lower rail) |
| 5 | `mv_headroom_hi` | `log1p(max(0, (u_hi - u_acc) / slew_nom)) * mv_mask` | `>= 0` (steps to upper rail) |
| 6 | `mv_near_rail` | `max(exp(-hl_steps), exp(-hh_steps)) * mv_mask` | `(0, 1]` (`1` on rail) |
| 7 | `head_lo_frac` | `clamp((u_acc - u_lo) / span, 0, 2) * mv_mask` | Fractional lower headroom |
| 8 | `head_hi_frac` | `clamp((u_hi - u_acc) / span, 0, 2) * mv_mask` | Fractional upper headroom |
| 9 | `act_slip_inst` | `symlog(clamp((u_acc - u_ach) / slew_nom, -50, 50))` gated by `mv_ach_ok` | Instantaneous accepted-vs-actual slip |
| 10 | `act_slip` | `symlog(act_slip_ema)` with EMA retention `gamma = 0.75` | Causal actuator lag / sticking cue |
| 11 | `mv_ach_ok` | Commensurable actual-readback validity (`mv_ach_known & mv_ach_same_dim` when wired) | `{0, 1}` |
| 12 | `mv_sat` | Directional saturation flag clamped `[-1, 1]` | `{-1, 0, +1}` |
| 13 | `mv_auth` | Write authority / issue eligibility (`mv_issue_eligible` if present, else `mv_write_auth`, else `mv_mask`) | `{0, 1}` |
| 14 | `mv_ack_pending` | Unconfirmed / pending write flag (`1 - mv_confirmed` if present, else `0`) | `{0, 1}` |
| 15 | `mv_mask` | Active MV channel mask | `{0, 1}` |

#### Causal Observation State (`ObsV2State`)

Carried across ticks per plant without host-device synchronization:
- CV state `(B, C)`: `prev_cv`, `prev_cv_valid`, `prev_ref`, `prev_dy_tol`, `prev_dy_valid`, `flat_run`.
- MV state `(B, M)`: `prev_mv_acc`, `prev_mv_valid`, `act_slip_ema`.

---

## 4. Control Output & Execution Contract

### 4.1 Normalized Joint Increment & Applied Target Equation

At each decision step `t`, the policy outputs a joint normalized increment vector `a ∈ [-1, 1]^{N_mv}` (deterministic mean `mu` at deployment, one scalar per MV).

The applied target for MV channel `j` is always anchored on the **DCS-accepted** command `u_{j,t-1}^{accepted}` (never blindly stacked onto unconfirmed prior requests):

$$u_{j,t} = \operatorname{clip}\!\left(u_{j,t-1}^{\text{accepted}} + a_j \cdot \Delta u_{j,\max},\; u_{j,\text{lo}},\; u_{j,\text{hi}}\right)$$

Coordinate specifics across layers:
- **Unwired `hflash` stepping** (`hflash/core/linear_kernel.py`): `u_{j,t-1}^{accepted} = mv_pos`, `Δu_{j,max} = mv_slew` (subject to any active actuator slew-degradation fault), clipped to `[mv_lo, mv_hi]` and `±slew`.
- **Wired `hflash` write-point stepping** (`hflash/wiring.py`, `compute_public_write_auth_and_clip`): operates in each channel's write-point coordinate (`mv_write_point_pos`, `[mv_write_point_lo, mv_write_point_hi]`, `mv_write_point_slew`, `mv_write_point_slew_nom`). Under `command_mode="delta"`, `zero_delta_policy` controls zero-move packets (`"no_send"` default, `"hold_last_sent"`, `"resend_effective"`).
- **Site wire contract (`aio.control/v1`)** (`aio/m4/control_v1.py`): uses directional available travel and optional discrete grid quantization:
  - `elapsed = min(dt_real, period_s)` (missed ticks never accumulate travel credit).
  - `down_avail = min(q - low, max_step.down, max_rate.down * elapsed)` and `up_avail = min(high - q, max_step.up, max_rate.up * elapsed)` (with `q = applied`, omitting unconfigured limits; `0` if direction-inhibited).
  - `delta_raw = max(move, 0) * up_avail - max(-move, 0) * down_avail`.
  - When `resolution` is configured, `proposed` snaps to the furthest legal grid point in the requested direction not exceeding `|delta_raw|` within `[low, high]`, and `delta = proposed - q`.

### 4.2 Deterministic Safety, Authority & Write-Eligibility Gating

Deterministic gating enforces zero-move / write refusal whenever execution preconditions fail:

| Condition | Tensor / Controller Path (`compute_public_write_auth_and_clip`) | Site Adapter (`ControlV1Session.suggest`) |
|---|---|---|
| Inactive or pinned MV (`u_hi - u_lo <= 1e-9 * slew_nom` or `slew <= 1e-12`) | `a_j = 0.0` | `status="hold"`, `delta=0.0`, `reason="zero_available_travel"` |
| Operating limit conflict (`mv_lim_conflict > 0` or `low > high`) | `a_j = 0.0` | `status="unavailable"`, `proposed=null`, `reason="limit_conflict"` |
| Revoked authority or local/manual mode (`mv_write_auth == 0` / `write_allowed=false` / `mode=manual`) | `a_j = 0.0` | `status="unavailable"`, `proposed=null` (`write_allowed_*` / `mode_*`) |
| Sampling period closed (`(k % period_ticks) != 0`, `mv_write_window_open == 0`) | `a_j = 0.0` | `status="hold"`, `delta=0.0`, `reason="write_window_closed"` |
| Unconfirmed write, ack rejection/timeout, or busy queue (`in_flight_policy ∈ {"single_in_flight", "ordered_pipelined", "unconfirmed"}`) | `mv_issue_eligible == 0` -> `a_j = 0.0` | `status="hold"` (`in_flight_busy`) or `status="unavailable"` (`ack_*`) |
| Non-finite policy output (`NaN` / `±Inf`) | Sanitized via `nan_to_num` / zeroed; in `hflash` simulator raw non-finite actions immediately latch `fail` (`L_FAIL = 500.0`) without poisoning sibling units | `status="unavailable"`, `proposed=null`, `reason="non_finite_policy_output"` |
| Missing, stale (`age > max_age_s`), bad-quality, or non-finite critical CV measurement / target / limit, or stale/missing `applied` base | Policy observes `cv_ok = 0` & `cv_age_norm`; adapter enforces refusal | `status="unavailable"`, `proposed=null` (`cv_invalid:...`, `applied_missing` / `applied_stale`) |
| Zero move requested or snapped to zero | `a_j = 0.0` | `status="hold"`, `delta=0.0`, `reason ∈ {"active_hold", "quantized_to_zero", "blocked_by_limit_or_travel", "blocked_by_direction_inhibit"}` |

**Mandatory External Safety Layer**: Independent plant safety interlocks (SIS/ESD), hard actuator stops, and DCS local/auto fallback (`inner_auto` or `field_local_manual`) remain strictly external to the neural controller and are never replaced by policy gating.

---

## 5. Deployment, Stateful Lifecycle & Interface Layering

### 5.1 Pure-Neural Deploy Checkpoint Contract

Deployable checkpoints (`actor.pt` / `best.pt`) contain **only** pure neural policy weights (`M5Policy`) and metadata—zero training critics, auxiliary sys-ID heads, optimizers, search state, or deploy-time control formulas:

- **Export & validation**:
  - `export_deploy_actor_checkpoint` (`aio/m5_search/policy_init.py`) and `export_deploy_state_dict` (`aio/m4/core_v5.py`) strip any `_orig_mod.` compile prefixes and verify exact key equality against a clean `M5Policy(cfg)`.
  - `validate_deploy_state_dict` rejects any key matching forbidden case-insensitive substrings: `critic`, `value_head`, `priv`, `aux`, `ema`, `search`, `oracle`, `teacher`, `price`, `sysid`.
  - `load_m5_deploy_checkpoint` (`aio/m4/m5_controller.py`) loads strictly with `torch.load(..., weights_only=True)`, rejects top-level training sections (`aux_heads`, `critic`, `privileged`, `sysid`, `optimizer`, `wrapper_state_dict`, `ema_state_dict`), and verifies `obs_contract == "aio.m5.obs_contract/v2"`.
- **Payload keys** written by `export_deploy_actor_checkpoint`: `state_dict` / `policy_state_dict`, `config` / `cfg`, `obs_contract`, `model_name`, `params`, `meta`.

### 5.2 Per-Plant Stateful Controller Lifecycle

Each controlled plant owns one stateful controller instance (`AIOM5PublicController` implementing `hflash.bench.runner.PublicController` with `PRIVILEGED = False`, or `M5ControlV1Adapter` wrapping `ControlV1Session`):

| Method | Purpose |
|---|---|
| `reset(spec)` | Clears `ObsV2State`, recurrent memory (`M5State`), and previous request memory for a fresh plant or episode |
| `act(obs) -> Tensor` | Encodes one causal public step, updates internal memory, runs deterministic neural inference, applies authority/bound gating, returns bounded `a ∈ [-1, 1]^{N_mv}` |
| `observe_external_step(obs, issued_action)` | Causally warms up `ObsV2State` and `M5State` during shadow / manual / incumbent operation using the actual issued command |
| `resume(spec)` | Continues recurrent state seamlessly across consecutive windows when `(ncv, nmv, units, paired)` match (`stay=True`), otherwise resets cleanly |
| `clear_context(keep_plant_memory=True)` | Clears short-term trajectory buffers across an archive discontinuity while optionally retaining persistent pair/Gram plant beliefs |
| `restart(failed_mask)` | Resets state only for failed/tripped batch units without disturbing healthy siblings |

### 5.3 Relationship Between `aio.control/v1`, `Obs`, and `ObsV2`

The repository maintains a clean three-layer separation so site integrations remain stable while model internals evolve freely:

```text
Site DCS / PLC (JSON/YAML Point Table + Append-Only Causal Events)
        │  docs/aio-control-v1.md + docs/aio-control-v1.schema.json
        ▼
ControlV1Session / M5ControlV1Adapter          (or hflash.observe() -> Obs + PublicSpec)
  - Causal timestamp filtering & staleness
  - 3-signal MV separation (command / applied / actual)
  - Authority, ack/in-flight, directional travel & grid quantization
        │
        ▼
ObsV2 Encoder (`aio.m5.obs_contract/v2`)
  - Unit-invariant (B, C, 25) CV + (B, M, 16) MV + (B, C, M, 3) prior
        │
        ▼
Pure-Neural Policy (`M5Policy`, `actor.pt`)  ──►  a ∈ [-1, 1]^M  ──►  u_{j,t} anchored on u_{j,t-1}^{accepted}
```

- **`docs/aio-control-v1.md` & `docs/aio-control-v1.schema.json`** define the **stable external site wire schema** (point tables, causal events, suggestion responses, refusal codes).
- **`docs/io-spec.md`** (this document) defines the **end-to-end I/O contract** connecting the site wire schema, the `hflash` public step protocol (`Obs` / `PublicSpec`), the `ObsV2` neural feature tensors, action execution equations, and pure-neural deployment checkpoints.
- **`release/huggingface/modeling_aio.py`** provides the lightweight standalone wrapper (`M.encode`, `M.Controller`) for open releases using the same physical-unit public observation contract.
