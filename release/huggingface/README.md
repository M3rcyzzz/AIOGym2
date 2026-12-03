---
license: mit
library_name: pytorch
tags:
  - process-control
  - advanced-process-control
  - reinforcement-learning
  - safetensors
---

# AIO1: Pretrained End-to-End Neural Network for General Advanced Process Control

English | [中文](README_zh.md)

**AIO1** is a single pretrained end-to-end neural network (~131M parameters) designed as a general multivariable Advanced Process Control (APC) controller. It controls arbitrary industrial plants through one dimensionless, plant-agnostic interface:

- **No commissioning step test**: runs closed-loop immediately on unseen plants.
- **No formula, identifier, or MPC solver at runtime**: no underlying PID loop, no recursive least squares, and no online optimization solver.
- **Plant-agnostic interface**: receives only normalized public instrument readings (controlled variables, setpoints, bands, limits, priorities, measured disturbances, valve openings, rate limits, optional loop pairing and directions, and step interval). It infers plant dynamics, dead time, and operating drift directly from its own closed-loop history.

- **Code repository**: [M3rcyzzz/AIOGym2](https://github.com/M3rcyzzz/AIOGym2)
- **Open-source process simulator & AIOGym Bench**: [M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)
- **Live research progress & replays**: https://m3rcyzzz.club/aio/
- **ModelScope mirror**: [M3rcyzzz/AIO1](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## Status (2026-12-03)

Research checkpoint (**Stage 15B, Hub round 50** — ~8.9M cumulative 384-step black-box RL environment steps across Stages 12B → 14 → 15 → 15B, simulation only, **not** validated on real industrial plants). On the calibrated 720-step **`AIOGym Bench`** (realistic ±35%–65% industrial plant-model drift on all mechanistic & external commercial suites, compared against robust industrial-tuned Static-model MPC using strictly frozen `t=0` models), this release achieves **46.4** across the 7 main tracks (**+4.3** over r82's 42.1; robust Static-model MPC **58.6**), matches Static-model MPC on 6 unseen industrial scenes (`mech-industrial` **89.7 vs. 90.3**, 100% safe; `GasLib` **95.2 vs. 53.3**), and decisively beats Static-model MPC on permanent drift (`shift-12x5` **66.3 vs. 39.2**) and external commercial simulators (**NeqSim 3.30** **83.0 vs. 32.3**, **DWSIM 10.3** **45.0 vs. −38.6**, both 100% safe). This repository always keeps the latest verified checkpoint; each update replaces the previous release.

## Architecture & Training Summary

- **Runtime network (~131M parameters, single standalone model)**:
  - Shared dimensionless encoders map every controlled variable, measured disturbance, and valve into 768-dim vectors so one set of weights adapts natively to plants of any size (trained across 12×5, 24×10, and 48×20).
  - **12 spatio-temporal Transformer layers** (width 768, 12 heads, RoPE, QK-Norm, KV caching), each combining causal temporal attention (128 steps), multi-lag cross-channel attention across 8 fixed delays (1 to 64 steps) for long dead times, simultaneous cross-channel interaction attention for multivariable coordination, and a 3,072-wide feed-forward network.
  - **Two persistent recurrent memories**: a per-channel multi-timescale EMA (4–2,048 steps) for slow drift and levels, and an online linear-attention coupling memory (DeltaNet) updated in $O(1)$ per step that estimates live valve-to-sensor gains and in-flight moves in the delay pipe, protected by Cauchy outlier filtering against sudden unmeasured load shocks and a steady-state sign guardrail when valve direction is known.
  - **Direct action head** with adaptive step-size scaling and `tanh` rate-limit bounding.
- **Black-box RL training on [Hflash](https://github.com/M3rcyzzz/Hflash)**:
  - Unified two-way scene split — **Training** (75% **generated scenes** across 9 procedural families covering long dead time, inverse response, strong nonlinearity, 4–12× band unmeasured step load shocks, hard limits, and faults + 25% **mechanistic scenes** across 18 ODE/DAE units, collected via closed-loop rollouts with parallel `(B, T)` Transformer updates) vs. **Evaluation** (20 unseen mechanistic scenes + frozen multi-scale/drift/fault/blind-pairing tracks + external commercial simulators NeqSim & DWSIM).
  - **Stage A (Online DAgger warm-up)**: 85% student / 15% teacher rollouts; only paired episodes (75%) imitate a training-only MPC teacher that uses ONLY public instruments (never peeking at hidden loads); blind episodes (25%) never copy the teacher.
  - **Stage B (384-step Black-Box RL: PPO → Counterfactual GRPO)**: drops both teacher imitation and Critic value networks, running 4 parallel rollouts per identical plant, event, and noise seed (Group Relative Policy Optimization) over 384-step horizons ($\gamma = 0.995$) with **multi-scale 1/4/8-step block exploration** (penetrating slow plant dead times), dim-scaled exploration noise, a moving EMA KL trust region, and matched 1D/2D Muon + AdamW step scales with DiLoCo multi-GPU synchronization.

## Verified Benchmark Results (2026-12-03, Simulation)

Official **`AIOGym Bench`** 0–100 scale: **0 = all valves frozen (`Hold`)**, **100 = strictly-causal privileged `oracle MPC`** (audited with zero scores >100 across all 20 unseen mechanistic scenes; prior 360-step zero-drift and early uncalibrated mechanistic-drift scores are superseded). Mechanistic tracks apply realistic industrial drift (±35%–65% gain drift, +1–2 step delay shift, valve wear) paired with standard robust industrial `Static-model MPC` commissioning (frozen `t=0` model only, zero future leakage). Every plant below is strictly excluded from training; all controllers run the exact same unseen plants, drift schedules, events, and noise seeds.

### 1. Official AIOGym Bench Tracks (0–100 Scale, 720 steps)

| AIOGym Bench Track | Units | AIO1 (Stage 15B r50) | Static-model MPC |
|---|---:|---:|---:|
| **`mech-industrial` (Eval · 6 attributed industrial scenes, drift)** | 6 | **89.7** (100% safe) | 90.3 |
| **`shift-12x5` (Eval · Permanent drift / grade change)** | 32 | **66.3** (100% safe; **+27.1 vs. MPC**) | 39.2 |
| **`synth-12x5` (Standard 12×5 MIMO)** | 64 | **54.0** (100% safe; **+7.6 vs. r82**) | 69.8 |
| **`mech-heldout` (Eval · 14 MIT mechanistic scenes, industrial drift)** | 14 | **35.4** (85.7% safe; 11 surviving avg **76.0**) | 63.3 |
| **`synth-24x10` (Large 24×10 MIMO)** | 32 | **27.4** (100% safe; **+7.4 vs. r82**) | 62.4 |
| **`synth-48x20` (Plantwide 48×20 MIMO)** | 16 | **26.9** (100% safe; r40 **33.2**, **+14.7 vs. r82**) | 39.4 |
| **`fault-12x5` (Concurrent multi-faults)** | 32 | **25.2** (100% safe; **+1.1 vs. r82**) | 46.1 |
| **`unpaired-12x5` (Blind pairing)** | 64 | **−11.6** (100% safe) | — |

- **7-track main mean**: **46.4** (up from 42.1 at r82, **+4.3**; robust `Static-model MPC` 58.6).

### 2. All 20 Zero-Shot Mechanistic Industrial & Chemical Plants (720 steps, Calibrated Industrial Drift)

- Audited causal `oracle MPC` = 100.0 (zero >100 distortion) vs. robust `Static-model MPC`: Methanol **98.0** (MPC 100.0), VAM **97.9** (MPC 99.9), Badgwell **97.1** (MPC 99.6), Refrig **95.4** (MPC 99.9), GasLib-24 **95.2** (MPC 53.3, **+41.9**), DC Chiller **92.5** (MPC 96.0), PEM Electrolyzer **91.9** (MPC 94.4), Williams–Otto **89.5** (MPC 95.0), TEP-9 **86.8** (MPC 98.9), MMA **86.1** (MPC 78.3, **+7.8**), BSM1 **82.7** (MPC 100.0), Boiler2 **82.5** (MPC 98.9), Crystallizer **81.9** (MPC 90.1), TEP **65.9** (MPC 90.0), Headbox **38.2** (MPC 89.6), Debutanizer **28.4** (MPC 80.2), Fed-batch bioreactor **24.2** (MPC −100.0), Boiler **−100.0** (MPC 98.7), Benzene–Toluene **−100.0** (MPC −100.0), FCCU **−100.0** (MPC 65.0).

### 3. External Independent Commercial Dynamic Simulators (Same 0–100 AIOGym Bench Scale)

| Commercial Simulator (6 industrial-drift episodes each) | AIO1 (Stage 15B r50) | Static-model MPC | oracle MPC |
|---|---:|---:|---:|
| **NeqSim 3.30 (5×5 two-stage oil-gas separator, SRK EOS)** | **83.0** (100% safe; **+50.7 vs. MPC**) | 32.3 (100% safe) | 100.0 |
| **DWSIM 10.3 (5×3 pressurized catalytic CSTR, native .NET 10)** | **45.0** (100% safe; **+83.6 vs. MPC**) | −38.6 (83.3% safe) | 100.0 |

## Files

| File | Description |
|---|---|
| `model.safetensors` | Standalone inference weights (~131M parameters, `safetensors` format) |
| `config.json` | Minimal loader configuration |
| `modeling_aio.py`, `code/` | Self-contained inference loader (`load()`, `Controller`, `encode()`) and slim runtime modules |
| `README.md`, `README_zh.md`, `LICENSE` | Bilingual model cards and MIT license |

## Usage

```python
# pip install torch numpy safetensors huggingface_hub
from huggingface_hub import snapshot_download
import sys
import numpy as np

path = snapshot_download("M3rcyzzz/AIO1")
sys.path.insert(0, path)
import modeling_aio as M

net = M.load(device="cpu")           # or device="cuda" / "mps"
ctl = M.Controller(net)              # keeps per-plant history & memory; call ctl.reset() for a new plant

packet = M.encode(
    values=y, previous=y_prev, target=sp, last_target=sp_prev,
    scale=cv_scale, lower=cv_low, upper=cv_high, tracking=is_tracked,
    command=u, last_command=u_prev, u_low=u_min, u_high=u_max,
    slew=du_max, pairing=pairing, dt=dt,
    sign=paired_gain_sign,           # +1 / -1 per MV, 0 if unknown; optional dv=, weight=
)
move = ctl.step(packet)              # per-MV increment in [-1, 1] of slew limit (0 on unused slots)
u = np.clip(u + move[:len(u)] * du_max, u_min, u_max)
```

## Limitations

- Simulation-only research checkpoint; **never validated on a real industrial plant** and **not safety-certified**.
- Clear headroom remains on standard/large synthetic MIMO (`synth-12x5` 54.0 vs. Static-model MPC 69.8, `24×10` 27.4, `48×20` 26.9), concurrent faults (`fault-12x5` 25.2), blind pairing (`unpaired-12x5` −11.6), and 3/14 severe-drift held-out mechanistic units (`boiler`, `btcol`, `fccu`).

## License

MIT (Copyright (c) 2026 Mercy Zhang), see `LICENSE`.
