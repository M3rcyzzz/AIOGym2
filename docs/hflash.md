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

## 2. Nine Anti-Greenhouse Process Priors & Curriculum Presets

Conventional synthetic MIMO benchmarks often act as a "greenhouse": valves stay comfortably mid-range, plants are nearly linear with short delays, vessel inventories never conserve mass, and sensors never fail. Policies trained only in a greenhouse fail on real industrial plants.

`hflash.plants.prior` defines **9 industrial-stress process prior families**, every one verified at construction time via feasibility rejection resampling (`check_operating_point` and `check_ramp_path`, zero post-hoc pruning):

| Family | Industrial Control Challenge Addressed |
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

### Five Curriculum Mixtures (`hflash.MIXTURES`) & 7-Axis Validation Slices

- `core_anchor`: Stable starter curriculum focused on general MIMO and long delays without concurrent faults.
- `full_curriculum`: Balanced default curriculum covering the first 8 anti-greenhouse families.
- `hard_frontier`: Elevated share of strong nonlinearity, boundary parking, and long-delay RHP dynamics.
- `stress_ftc`: Emphasizes low-load turndown, periodic disturbances, and concurrent fault tolerance.
- `nodiff_curriculum`: Covers all 9 families with reinforced `step_load_shock` (18%) for black-box Online DAgger and asymmetric RL training.

Call `hflash.build_val_slices_v2(seed=2_000_000)` to generate 7 diagnostic validation slices (long delay, boundary park, gain reversal, conserving level chain, periodic disturbance, grade transition, and blind unpaired control).

---

## 3. 38-Plant Mechanistic Suite

All 38 mechanistic ODE/DAE plants compile through one symbolic expression engine with analytical Jacobians and GPU-batched implicit stepping. Filter plants with `hflash.list_plants()`, or pass `include_contrib=False` to restrict strictly to the 32 clean-room MIT families.

### 3.1 Core Suite: `core_suite` (24 Families, MIT License)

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
| `bsm1` | `BSM1-v1` | Wastewater | 145 / 4 / 7 | IWA ASM1 biological nitrogen removal (permanent heldout) |
| `btcol` | `BTColumn-v1` | Petrochemical | 67 / 3 / 16 | 20-tray benzene–toluene column, trip (permanent heldout) |
| `meoh` | `MethanolCol-v1` | Petrochemical | 61 / 3 / 16 | 18-tray non-ideal NRTL column, trip (permanent heldout) |
| `debut` | `Debutanizer-v1` | Refining | 193 / 3 / 16 | 30-tray multicomponent debutanizer, trip (permanent heldout) |
| `boiler` | `Boiler-v1` | Steam Power | 3 / 3 / 4 | 160 MW Åström–Bell boiler, shrink-and-swell, trip (heldout) |
| `wo` | `WilliamsOtto-v1` | Chemical Reactor | 10 / 3 / 5 | Williams–Otto reactor–decanter–recycle (permanent heldout) |
| `mma` | `MMAReactor-v1` | Polymerization | 5 / 2 / 4 | Exothermic MMA CSTR, gel effect & grade (permanent heldout) |
| `cryst` | `Crystallizer-v1` | Separation | 6 / 2 / 4 | Cooling crystallizer population balance (permanent heldout) |
| `boiler2` | `DrumBoiler-v1` | Steam Power | 4 / 3 / 4 | 4-state drum boiler, shrink-and-swell & trip (heldout) |

### 3.2 Modern Industrial Suite: `modern_suite` (8 Families, Clean-Room MIT)

| Key | Alias | Domain | `nx / nmv / ncv` | Key Dynamic Regimes |
|---|---|---|---:|---|
| `fccu` | `FCCU-v1` | Refining | 8 / 3 / 7 | Reactor–regenerator thermal recycle, CO afterburn & dP trip (heldout) |
| `multidelay_col` | `MultiDelayCol-v1` | Petrochemical | 67 / 3 / 4 | 3×3 Ogunnaike–Ray column, unequal 5–47 step variable delays |
| `fedbatch_bio` | `FedBatchBio-v1` | Bioprocess | 7 / 3 / 6 | Time-varying volume & gain, Haldane inhibition, DO (heldout) |
| `dc_chiller` | `DCChiller-v1` | Data Center | 6 / 3 / 6 | Direct-to-chip CDU & chiller, Gordon–Ng COP, free-cooling park (heldout) |
| `pem_elec` | `PEMElectrolyzer-v1` | Clean Energy | 5 / 4 / 7 | 50 kW PEM stack, fast pressure / slow thermal, membrane dP trip (heldout) |
| `heat_rxn` | `HeatRxn-v1` | Chemical Reactor | 10 / 3 / 5 | Heat-integrated FEHE + CSTR, positive thermal feedback, gain reversal |
| `headbox` | `Headbox-v1` | Pulp & Paper | 10 / 3 / 5 | Pressurized headbox, ultra-fast air pad, 21-step wire delay (heldout) |
| `interacting_tanks` | `InteractingTanks-v1` | Hydraulics | 5 / 4 / 6 | Series-parallel 4-tank pump network, header droop, mass conservation |

### 3.3 Attributed Industrial Suite: `contrib_suite` (6 Families, Physically Isolated)

Includes `tep` / `tep9` (Tennessee Eastman Process), `vam` (Vinyl Acetate Monomer), `gaslib` (GasLib-24 transmission network), `refrig` (IFAC 2018 refrigeration DAE), and `badgwell` (Badgwell fired heater). Upstream provenance and licenses are documented in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Pass `include_contrib=False` whenever strict MIT-only isolation is required.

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

1. **Control Room**: Left-to-right closed-loop layout—38-plant & 9-prior navigator (left); animated ISA-101 P&ID schematics (`FCCU`, `QTank`, `PH`, `DCChiller`, `PEMElectrolyzer`, `ExCSTR`, distillation columns), universal gain/dead-time signal-flow topology, live Coupling Matrix `K`, privileged `PhysicsState` X-Ray delay buffer, and synchronized multi-channel trend deck (center); live controller switcher, direct MV valve sliders, 6-kind declarative `FaultSpec` injector, and setpoint nudge (right); pinned bottom playback, stepping, `Next Win` continuation, and event timeline (`Space` / `→` / `←` / `R`).
2. **Arena**: Identical-seed, identical-noise paired comparison across multiple controllers with the AIOGym-Bench H5 Scorecard, side-by-side ISA-101 replay + multi-controller trend overlays, and RFC-8259 Strict JSON export.
3. **Catalog & Audit**: One-click live 7-gate conformance audit (`hflash.conform()`) plus filterable 38-plant registry (`MIT Clean-Room Only` / `Heldout` / `Safety Trip`), 9 prior families, and 5 curriculum mixture visualizers.

Frontend source lives in `studio/` (Vite + React + TypeScript + Tailwind v4); rebuild static assets via `cd studio && npm ci && npm run build`.

---

## 6. Benchmark Specification & Upstream Sync

- Read the complete AIOGym-Bench H5 scoring rules, 4 reference tiers, 7 anti-cheat gates, and 10 evaluation suites in [docs/aiogym-bench.md](aiogym-bench.md).
- **Upstream Sync Governance**: `M3rcyzzz/AIOGym2` is the upstream development monorepo, and [`M3rcyzzz/Hflash`](https://github.com/M3rcyzzz/Hflash) is the clean standalone public mirror (zero training-side coupling). Every merge to `AIOGym2` `main` touching `hflash/`, `studio/`, `tests_hflash/`, `examples/hflash/`, or official Hflash docs runs 7-gate conformance + hygiene verification in GitHub Actions and pushes a byte-exact mirror commit to `M3rcyzzz/Hflash` `main`.

```bash
# Verify byte-for-byte sync from upstream AIOGym2
python scripts/sync_hflash.py --check

# Export standalone repo and build wheel locally
python scripts/export_hflash.py --out /tmp/Hflash --overwrite --build-wheel
```
