# Hflash: GPU-Batched Process Control Simulator & Evaluation Platform

**English** | [简体中文](hflash.zh-CN.md) | [日本語](hflash.ja.md)

`hflash` is a standalone, **GPU-batched, pure `torch.no_grad()`** process control simulator and benchmark platform designed for multivariable process control, reinforcement learning (RL), online DAgger, system identification, and model predictive control (MPC) research (standalone repository: [`M3rcyzzz/Hflash`](https://github.com/M3rcyzzz/Hflash)).

It is completely decoupled from any neural architecture or training framework. All physics stepping runs strictly under `torch.no_grad()` with zero autograd graph overhead—making it fast for black-box RL/DAgger sampling, classical PID/MPC benchmarking, or plug-and-play industrial control experiments.

---

## 1. Two-Layer Gym API + Pure Functional Kernel (10-Line Quickstart)

`hflash` provides two ergonomic environment wrappers and a zero-overhead functional kernel sharing the exact same physics engine and mathematical contracts:

### 1.1 Single-Plant Environment: `hflash.make(...)`

Ideal for interactive debugging, single-unit studies, and standard Gymnasium-style RL loops. Defaults to **true physical engineering units** (Kelvin, kPa, cm, mol/s, pH, etc.), with optional dimensionless `units="normalized"`.

```python
import numpy as np
import hflash

env = hflash.make("FCCU-v1", units="physical", seed=42)
obs, info = env.reset()
for _ in range(20):
    action = np.zeros(env.nmv, dtype=np.float32)  # MV move in [-1, 1] of per-step slew limit
    obs, reward, terminated, truncated, step_info = env.step(action)
    if terminated or truncated:
        break
```

### 1.2 GPU-Batched Vector Environment: `hflash.make_vec(...)`

Built for high-throughput black-box rollouts and asymmetric RL training. With `tensors=True`, it returns zero-copy GPU/CPU PyTorch tensors, exposes privileged ground truth via `env.physics_state()` (strictly for training-time asymmetric critics), and supports seamless multi-window own-stay continuation via `env.resume_next_window()`.

```python
import torch
import hflash

env = hflash.make_vec("nodiff_curriculum", num_envs=32, seed=0, device="cpu", tensors=True)
obs, _ = env.reset()
for _ in range(16):
    action = torch.zeros(32, env.nmv)
    obs, reward, terminated, truncated, info = env.step(action)
priv = env.physics_state()              # Privileged ground truth (delay_buffer, true states)
obs_w1, win_info = env.resume_next_window()
```

### 1.3 Zero-Overhead Functional Kernel: `hflash.build` / `reset` / `observe` / `step`

For maximum throughput, custom multiprocessing collectors, and referentially transparent counterfactual rollouts (`hflash.step_pure`):

```python
import torch
import hflash

batch = hflash.build(32, seed=0, dims="12x5", mixture="nodiff_curriculum")
st = hflash.reset(batch)
for k in range(32):
    obs = hflash.observe(batch, st, k, units="normalized")
    st, out = hflash.step(batch, st, torch.zeros(32, batch.nmv), k)
```

---

## 2. Scene Taxonomy: Training (Mechanistic + Generated) & Evaluation

Every scene in `hflash` belongs to one of **two top-level splits**:

1. **Training** (`48` registered scene families):
   - **Mechanistic scenes (`34`)**: First-principles ODE/DAE industrial units (`hflash.list_plants(split="train")`).
   - **Generated scenes (`14`)**: Procedural MIMO generators targeting hard industrial regimes (`hflash.plants.prior`).
2. **Evaluation** (`20` mechanistic scenes + frozen evaluation suites):
   - **Mechanistic evaluation scenes (`20`)** are assigned to `hflash.list_plants(split="eval")`. The split includes 14 MIT plants and 6 attributed plants. Each experiment must document its own training and model-selection data.
   - **Frozen evaluation tracks**: Multi-scale generated MIMO, permanent drift, concurrent faults, blind pairing, and cascade tracks (`AIOGym Bench`).

### 2.1 Training · Generated Scenes (14 Families) & Mixtures

`hflash.plants.prior` defines **14 generated families** (`hflash.FAMILY_MAP_VERSION == "v1"`). The builders check operating points and ramps using `check_operating_point` and `check_ramp_path`.

| Scene Family | Industrial Control Challenge Addressed |
|---|---|
| `standard_v2` | General MIMO anchor: mass-conserving vessel chains (`STOCK`), DOF-closed integrating zones, band/span decoupling, and full CV/MV slot permutation |
| `boundary_park` | True 0% / 100% hard valve boundary parking, one-sided zone constraints, economic push, and ≥2 parked ↔ active regime switches per window |
| `strong_nonlinear` | Three steep output curves: asymmetric high-purity exponential (3.3–24.5×), non-monotonic gain reversal (`gain_sign=0`, branch flips across fold), and steep pH titration sigmoid (10–40×) |
| `long_delay_rhp` | Stratified long dead times (28–64 steps), high-gain integrating modes, strong right-half-plane (RHP) inverse response, and throughput-stretched variable delay |
| `grade_transition` | Large 15–45 band reachable grade ramps paired with synchronized 3–5× plant gain/time-constant drift, verified along the entire ramp trajectory |
| `turndown` | Low-load operation (6%–25% valve opening), 2–2.8× delay/lag stretching, and amplified low-opening valve seat stiction |
| `periodic_disturbance` | 3-harmonic diurnal/process oscillations + smooth periodic pulses + slow OU drift with seamless cross-window phase continuity |
| `multi_fault_stress` | Declarative concurrent `FaultSpec` (up to 3 simultaneous slots): bad quality, silent freeze, silent drift, valve sticking, slew degradation, and intermittent packet dropout |
| `step_load_shock` | Pure large unmeasured step load shocks (4–12 bands, zero setpoint warnings, 45% double-hit same-sign shock, 70–240 step sustained dwell) targeting integral windup/under-integration |
| `ill_conditioned_rga` | High-purity separation directionality with strong off-diagonal RGA (4-14) and condition numbers 14-55. |
| `split_range_cascade` | Asymmetric split-range valve curves, strong inner-loop cascade lags, stiction & heterogeneous slew. |
| `async_lab_fouling` | Multi-rate asynchronous lab analyzers (6-22 steps) combined with sensor drift/dropout faults. |
| `safety_trip_unstable` | Positive-feedback exothermic integrating modes paired with tight zone constraints and limit shifts. |
| `constraint_conflict_cascade` | Hard-constraint vs tracking conflict under inner-loop actuator supply curtailment (`CapSpec`) and recovery. |

### Training Scene Mixtures (`hflash.MIXTURES`) & 7-Axis Diagnostic Slices

- `core_anchor`: Stable starter mixture focused on general MIMO and long delays without concurrent faults.
- `full_curriculum`: Balanced mixture covering the first 8 generated training scenes.
- `hard_frontier`: Elevated share of strong nonlinearity, boundary parking, and long-delay RHP dynamics.
- `stress_ftc`: Emphasizes low-load turndown, periodic disturbances, and concurrent fault tolerance.
- `nodiff_curriculum`: Covers 9 generated training scenes with reinforced `step_load_shock` and hard regimes for black-box Online DAgger and RL training.
- `stage13_h5` weights the same nine families toward standard MIMO, faults and load shocks.
- `universal_v3` assigns positive weights to 13 of the 14 generated families (excluding `constraint_conflict_cascade`).

Call `hflash.build_val_slices_v2(seed=2_000_000)` to generate 7 diagnostic slices (long delay, boundary park, gain reversal, conserving level chain, periodic disturbance, grade transition, and blind unpaired control).

---

## 3. Mechanistic Scenes (34 Training · 20 Evaluation)

All 54 mechanistic ODE/DAE plants compile through one symbolic expression engine with analytical Jacobians and GPU-batched implicit stepping (see `hflash.catalog_snapshot()` for the live single source of truth). Filter cleanly via `hflash.list_plants(split="train")` or `hflash.list_plants(split="eval")`, or pass `include_contrib=False` whenever strict MIT-only licensing is required.

### 3.1 Training · Mechanistic Scenes (34 Plants, MIT License)

| Key | Alias | Domain | `nx / nmv / ncv` | Key Dynamic Regimes |
|---|---|---|---:|---|
| `qtank` | `QTank-v1` | Hydraulics | 4 / 2 / 4 | Johansson quadruple tank, MIMO coupling, RHP zero |
| `ph` | `PH-v1` | Neutralization | 4 / 2 / 2 | Charge-balance DAE, steep S-curve titration nonlinearity |
| `vdv` | `VDV-v1` | Chemical Reactor | 4 / 2 / 4 | Van de Vusse reactor, RHP inverse response, gain reversal |
| `excstr` | `ExCSTR-v1` | Chemical Reactor | 4 / 2 / 4 | Exothermic CSTR, thermal runaway, safety trip interlock |
| `bio` | `Bioreactor-v1` | Bioprocess | 3 / 2 / 3 | Haldane substrate inhibition, slow dynamics |
| `evap` | `Evaporator-v1` | Separation | 3 / 3 / 4 | Newell–Lee evaporator, integrating level, MIMO coupling |
| `furnace` | `Furnace-v1` | Fired Heater | 10 / 3 / 5 | Multi-pass coil outlet balance, fast thermal dynamics |
| `gasnet` | `GasNet-v1` | Gas Network | 3 / 2 / 3 | Compressible Weymouth pipeline pressure/flow coupling |
| `hex` | `HEXNet-v1` | Heat Transfer | 18 / 2 / 3 | Counter-current heat exchanger network, bypass & lag |
| `column` | `ColumnA-v1` | Petrochemical | 82 / 2 / 4 | Skogestad Column A, high RGA, logarithmic purity pinch |
| `bldg` | `Building-v1` | Building HVAC | 13 / 3 / 5 | Multi-zone thermal mass, multi-timescale comfort |
| `comp` | `Compressor-v1` | Turbomachinery | 4 / 2 / 4 | Centrifugal compressor surge boundary, gain reversal, trip |
| `rsr` | `RSR-v1` | Chemical Plant | 46 / 3 / 5 | Reactor–separator–recycle loop, integrating holdup |
| `amm` | `Ammonia-v1` | Chemical Reactor | 60 / 3 / 7 | Multi-bed autothermal quench converter, thermal trip |
| `heater` | `FiredHeater-v1` | Fired Heater | 70 / 4 / 9 | Distributed multi-pass crude heater, pass balancing |
| `multidelay_col` | `MultiDelayCol-v1` | Petrochemical | 67 / 3 / 4 | 3×3 Ogunnaike–Ray column, unequal 5–47 step variable delays |
| `heat_rxn` | `HeatRxn-v1` | Chemical Reactor | 10 / 3 / 5 | Heat-integrated FEHE + CSTR, positive thermal feedback, gain reversal |
| `interacting_tanks` | `InteractingTanks-v1` | Hydraulics | 5 / 4 / 6 | Series-parallel 4-tank pump network, header droop, mass conservation |
| `plantwide_rxn_col` | `PlantwideRxnCol-v1` | Chemical plant | 14 / 8 / 12 | 8-MV exothermic reactor, high-pressure flash gas recycle/purge & product stripper column. |
| `semicon_rtp` | `SemiconRTP-v1` | Semiconductor | 10 / 6 / 8 | 6-MV T^4 Stefan-Boltzmann radiative chamber with 5-zone lamp view-factor coupling & slip trip. |
| `hrsg_steam_net` | `HRSGSteamNet-v1` | Steam power | 10 / 5 / 8 | 5-MV HP/LP steam drums with shrink-and-swell RHP zero, attemperator spray & letdown bypass. |
| `cryo_heatpump` | `CryoHeatPump-v1` | Refrigeration | 8 / 4 / 7 | 4-MV vapor-compression brine chiller with nonlinear COP & suction superheat floodback trip. |
| `petlyuk_dwcol` | `PetlyukDWC-v1` | Separation | 12 / 5 / 8 | 5-MV thermally coupled ternary distillation column with high-RGA conditioning & purity pinch. |
| `polymer_extruder` | `PolymerExtruder-v1` | Polymerization | 8 / 4 / 7 | 4-MV shear-thinning polymer extruder with viscous heating, chain scission & die pressure trip. |
| `rotary_kiln` | `RotaryKiln-v1` | Thermal processing | 10 / 4 / 7 | 4-MV calcining kiln with speed-modulated solid advection lag, flame radiation & O2 trip. |
| `microgrid_bess_hx` | `MicrogridBESS-v1` | Energy systems | 9 / 5 / 8 | 5-MV AC frequency inertia, integrating Li-ion BESS SOC, CHP turbine & district thermal bus. |

### 3.2 Evaluation · Mechanistic Scenes (20 Plants)

| Key | Alias | Domain | `nx / nmv / ncv` | License | Key Dynamic Regimes |
|---|---|---|---:|---|---|
| `bsm1` | `BSM1-v1` | Wastewater | 145 / 4 / 7 | MIT | IWA ASM1 biological nitrogen removal, multi-timescale recycle |
| `btcol` | `BTColumn-v1` | Petrochemical | 67 / 3 / 16 | MIT | 20-tray benzene–toluene column, high purity, safety trip |
| `meoh` | `MethanolCol-v1` | Petrochemical | 61 / 3 / 16 | MIT | 18-tray non-ideal NRTL methanol–water column, safety trip |
| `debut` | `Debutanizer-v1` | Refining | 193 / 3 / 16 | MIT | 30-tray multicomponent debutanizer, safety trip |
| `boiler` | `Boiler-v1` | Steam Power | 3 / 3 / 4 | MIT | 160 MW Åström–Bell boiler, shrink-and-swell, safety trip |
| `wo` | `WilliamsOtto-v1` | Chemical Reactor | 10 / 3 / 5 | MIT | Williams–Otto reactor–decanter–recycle plant |
| `mma` | `MMAReactor-v1` | Polymerization | 5 / 2 / 4 | MIT | Exothermic MMA CSTR, Trommsdorff gel effect & grade control |
| `cryst` | `Crystallizer-v1` | Separation | 6 / 2 / 4 | MIT | Cooling crystallizer population balance, slow kinetics |
| `boiler2` | `DrumBoiler-v1` | Steam Power | 4 / 3 / 4 | MIT | 4-state two-phase drum boiler, shrink-and-swell & trip |
| `fccu` | `FCCU-v1` | Refining | 8 / 3 / 7 | MIT | Reactor–regenerator thermal recycle, CO afterburn & dP trip |
| `fedbatch_bio` | `FedBatchBio-v1` | Bioprocess | 7 / 3 / 6 | MIT | Time-varying volume & gain, Haldane inhibition, dissolved oxygen |
| `dc_chiller` | `DCChiller-v1` | Data Center | 6 / 3 / 6 | MIT | Direct-to-chip CDU & chiller, Gordon–Ng COP, free-cooling park |
| `pem_elec` | `PEMElectrolyzer-v1` | Clean Energy | 5 / 4 / 7 | MIT | 50 kW PEM stack, fast pressure / slow thermal, membrane dP trip |
| `headbox` | `Headbox-v1` | Pulp & Paper | 10 / 3 / 5 | MIT | Pressurized headbox, ultra-fast air pad, 21-step wire delay |
| `tep` | `TEP-v1` | Chemical Plant | 60 / 4 / 17 | Attributed | Tennessee Eastman Process (4-MV), plantwide recycle & trip |
| `tep9` | `TEP9-v1` | Chemical Plant | 60 / 9 / 17 | Attributed | Tennessee Eastman Process (9-MV) supervisory variant |
| `vam` | `VAM-v1` | Petrochemical | 312 / 6 / 22 | Attributed | Vinyl Acetate Monomer plantwide gas-recycle process |
| `gaslib` | `GasLib-v1` | Gas Network | 186 / 4 / 9 | Attributed | GasLib-24 compressible transmission pipeline network |
| `refrig` | `Refrigeration-v1` | Refrigeration | 4 / 2 / 5 | Attributed | IFAC 2018 two-phase refrigeration DAE cycle |
| `badgwell` | `BadgwellHeater-v1` | Fired Heater | 28 / 3 / 5 | Attributed | Badgwell multi-pass fired heater benchmark |

> **License note**: The 6 attributed evaluation plants are isolated in `hflash/plants/contrib_suite/` with full provenance in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Pass `include_contrib=False` whenever strict MIT-only licensing is required.

---

## 4. Numerical Rigor & Isolation Contracts

1. **Strict `torch.no_grad()` + Autocast Guard**: Physics integration never builds PyTorch autograd graphs and enforces FP32/FP64 inside the kernel to prevent BF16/FP16 numerical drift.
2. **Stiff ODE/DAE Integration & Analytical Linearization**: The symbolic expression compiler derives exact analytical Jacobians $(A, B, C, D)$ and advances stiff ODE/DAE systems via **L-stable 2-stage Rosenbrock (ROS2) with algebraic Newton projection** under three accuracy guard modes (`adaptive` / `static_guarded` / `fixed`), while providing exact local `step_responses` for commissioning MPC baselines.
3. **Stateless Deterministic PRNG & Counterfactual Stepping**: SplitMix64 stateless noise guarantees bit-identical transitions for repeated `step_pure(batch, state, action, k)` calls without mutating input tensors.
4. **Hard Limits, Safety Interlocks & Failure Capping**: Valve travel/slew bounds, quantization, and declarative `FaultSpec` faults are physically enforced. Any safety interlock `trip`, numerical divergence, or `NaN`/`Inf` action immediately latches `fail` and charges `L_FAIL = 500.0` for the remainder of the window without contaminating sibling episodes.
5. **Hard Information Isolation**: Public `Obs` contains strictly instrument-observable signals. Privileged ground truth is accessible solely via `hflash.physics_state(batch, state, k)` for training-time critics and never crosses `PublicRunner`.

---

## 5. Hflash Studio (Cross-Platform Web Workbench)

`hflash.studio` embeds a cross-platform Web UI built on the **Tier0 Design System** and **ISA-101 High-Performance HMI** principles. Served by Python's standard library (`ThreadingHTTPServer`) with pre-built static assets, it runs identically on **macOS, Windows, and Linux with zero Node.js runtime and zero extra Python dependencies**:

```bash
# Launch locally and open in your default browser
python -m hflash.studio
# Or via the installed console script
hflash-studio --port 7860
# Headless Linux / SSH server mode
python -m hflash.studio --host 0.0.0.0 --port 7860 --no-browser
```

Three integrated workspaces (EN / 中文 switchable, Physical ↔ `±σ` Normalized unit switchable, `⌘K` quick jump):

1. **Control Room**: Left-to-right closed-loop layout—unified **Training (34 mechanistic + 14 generated) / Evaluation (20 mechanistic)** navigator (left); animated ISA-101 P&ID schematics (`FCCU`, `QTank`, `PH`, `DCChiller`, `PEMElectrolyzer`, `ExCSTR`, distillation columns), universal gain/dead-time signal-flow topology, live Coupling Matrix `K`, privileged `PhysicsState` X-Ray delay buffer, and synchronized multi-channel trend deck (center); live controller switcher, direct MV valve sliders, 6-kind declarative `FaultSpec` injector, and setpoint nudge (right); pinned bottom playback, stepping, `Next Win` continuation, and event timeline (`Space` / `→` / `←` / `R`).
2. **Arena**: Identical-seed, identical-noise paired comparison across multiple controllers with the AIOGym Bench Scorecard, side-by-side ISA-101 replay + multi-controller trend overlays, and RFC-8259 Strict JSON export.
3. **Scenes & Audit**: One-click live 7-gate conformance audit (`hflash.conform()`) plus filterable mechanistic scene registry (`Training 34` / `Evaluation 20` / `MIT License Only` / `Safety Trip`), 14 generated training scenes, and 7 scene mixture visualizers.

Frontend source lives in `studio/` (Vite + React + TypeScript + Tailwind v4); rebuild static assets via `cd studio && npm ci && npm run build`.

---

## 6. Benchmark Specification & Upstream Sync

- **AIOGym Bench Specification**: Read the scoring rules, reference tiers, conformance gates, and 10 evaluation suites in [docs/aiogym-bench.md](aiogym-bench.md).
- **Standalone Mirror**: [`M3rcyzzz/Hflash`](https://github.com/M3rcyzzz/Hflash) mirrors `hflash` from `M3rcyzzz/AIOGym2`.

```bash
# Verify byte-for-byte sync from upstream AIOGym2
python scripts/sync_hflash.py --check

# Export standalone repo and build wheel locally
python scripts/export_hflash.py --out "$(mktemp -d)/Hflash" --build-wheel
```
