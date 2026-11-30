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
- **Open-source process simulator & benchmark**: [M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)
- **Live research progress & replays**: https://m3rcyzzz.club/aio/
- **ModelScope mirror**: [M3rcyzzz/AIO1](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## Status (2026-11-30)

Research checkpoint (**Stage 12B v3, Hub round 82** — 4.56M 384-step black-box RL environment steps, simulation only, **not** validated on real industrial plants). This repository always keeps the latest verified checkpoint; each update replaces the previous release.

## Architecture & Training Summary

- **Runtime network (~131M parameters, single standalone model)**:
  - Shared dimensionless encoders map every controlled variable, measured disturbance, and valve into 768-dim vectors so the exact same weights adapt natively to plants of any size (trained across 12×5, 24×10, and 48×20).
  - **12 spatio-temporal Transformer layers** (width 768, 12 heads, RoPE, QK-Norm, KV caching), each combining causal temporal attention (128 steps), multi-lag cross-channel attention across 8 fixed delays (1 to 64 steps) for long dead times, simultaneous cross-channel interaction attention for multivariable coordination, and a 3,072-wide feed-forward network.
  - **Two persistent recurrent memories**: a per-channel multi-timescale EMA (4–2,048 steps) for slow drift and levels, and an online linear-attention coupling memory (DeltaNet) updated in $O(1)$ per step that estimates live valve-to-sensor gains and in-flight moves in the delay pipe, protected by Cauchy outlier filtering against sudden unmeasured load shocks and a steady-state sign guardrail when valve direction is known.
  - **Direct action head** with adaptive step-size scaling and `tanh` rate-limit bounding.
- **Two-stage black-box training (zero simulator gradients, forward-only [Hflash](https://github.com/M3rcyzzz/Hflash))**:
  - Training pool: 75% randomized procedural processes (long dead time, inverse response, strong nonlinearity, 4–12× band unmeasured step load shocks, hard limits, 10% faults) + 25% ODE mechanistic development plants (18 families), run purely forward under `torch.no_grad()` with parallel `(B, T)` Transformer updates.
  - **Stage A (Online DAgger)**: 85% student / 15% teacher rollouts; only paired episodes (75%) imitate a training-only MPC teacher that uses ONLY public instruments (never peeking at hidden loads); blind episodes (25%) never copy the teacher.
  - **Stage B (384-step Asymmetric PPO)**: optimizes undistorted real control cost plus exact absorbing trip penalties over 384-step horizons ($\gamma = 0.995$) with Dual-Clip PPO, a KL anchor back to Stage A, and a training-only Asymmetric Critic (seeing true physics state + valve excitation to reward safe probing in blind plants; removed completely at deployment). Multi-GPU training merges weights across cloud and local GPUs via DiLoCo (Muon + AdamW).

## Verified Zero-Shot Results (2026-11-30, Simulation)

Every exam plant below is **strictly excluded from training** by runtime isolation guards. All controllers run the exact same unseen plants, disturbances, and noise seeds.

### 1. Hflash Industrial & Held-out Mechanistic Suites + External Commercial Simulators (Control Cost, Lower Is Better)

| Zero-shot exam arena | AIO1 (this checkpoint) | Zero-trip safety | In-spec rate | Self-tuning PID | Static-model MPC |
|---|---:|---:|---:|---:|---:|
| **Hflash 6 Industrial Mechanistic Suites** (TEP, TEP9, VAM, GasLib, Badgwell) | **4.12** (median **0.75**) | **100.0%** | **93.3%** | 4.55 | 13.21 |
| **Hflash 14 Held-out Mechanistic Families** (Boiler, BSM1, Debutanizer, B–T, MeOH, FCCU, MMA, etc.) | **8.64** (median **3.00**) | **100.0%** | **81.9%** | 5.05 | 2.99 |
| **NeqSim 3.30 Commercial Simulator** (5×5 oil-gas separator, Stage 12A r7\*) | **2.58** | **100.0%** | **79.4%** | 3.73 | 1.42 |
| **DWSIM 10.3 Commercial Simulator** (5×3 pressurized CSTR, Stage 12A r7\*) | **2.14** | **100.0%** | **82.2%** | 4.05 | 1.02 |

> \*External NeqSim/DWSIM runs were verified on Stage 12A r7 (100% zero trips, −31% and −47% cost vs. self-tuning PID) and will be re-run after Stage 12B cosine annealing completes.

- **All 6 industrial suites improved over Stage 10 and beat both PID (−9.6%) and static-model MPC (−68.8%)** at a project-record **93.3% in-spec** (0% trips): TEP **0.32** (9.6× lower cost than static-model MPC), GasLib **0.97** (first time below 1.0; 125× lower than static-model MPC 121.8), VAM **1.73** (2.1× better than MPC), Badgwell **36.42** (beats PID 45.72).
- **100.0% zero-trip safety across all 14 held-out chemical families** (vs. Stage 10's 96.4%), setting records in both in-spec rate (**81.9%**) and median cost (**3.00**), beating self-tuning PID on **7 of 12 paired families**: Debutanizer **1.68** (4.0× better than PID, 5.3× better than MPC), Methanol **2.08** (beats both PID 3.03 and MPC 2.91), Benzene–Toluene **1.29** (beats PID 1.40), Boiler **3.31** (2.1× better than PID), MMA **3.00** (3.5× better than PID), PEM Electrolyzer **2.13** (beats PID 2.62), Williams–Otto **6.37** (beats PID 6.55), and BSM1 **0.09** (**95.6 pts** on the 0–100 exam vs. PID 78.0).

### 2. Unseen Random Multivariable Plants (0–100 Scale: 0 = Valves Frozen, 100 = Oracle MPC)

Evaluated zero-shot on the fixed unseen multi-scale validation batches (Stage 12 trained exclusively on Hflash without training on this legacy synthetic generator):

| Plant size (CVs × MVs) | Episodes | AIO1 (this checkpoint) | Self-tuning PID | Static-model MPC |
|---|---:|---:|---:|---:|
| **12×5 standard unseen batch** | 256 | **45.0** (non-level **48.6** / levels **38.6** / **blind 21.6**) | 48.6 | 91.2 |
| **24×10 chained units** | 64 | **56.3** (**+3.3** vs. PID) | 53.0 | 97.9 |
| **48×20 large chained units** | 32 | **60.1** (**+3.9** vs. PID) | 56.2 | 98.3 |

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

- **Reverse-acting loops**: any valve with `sign = -1` is mirrored automatically on input and output by `Controller`.
- **Variable plant sizes**: `encode()` packs up to 12 CVs × 5 MVs by default (unused slots masked); the weights themselves are dimension-agnostic and accept larger canonical packets (`24×10`, `48×20`) natively.

## Limitations

- Simulation-only research checkpoint; **never validated on a real industrial plant** and **not safety-certified**.
- Actively improving on long-dead-time processes, integrating levels, and fully blind (hidden-pairing) control.

## License

MIT (Copyright (c) 2026 Mercy Zhang), see `LICENSE`.
