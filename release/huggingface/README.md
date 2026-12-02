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
- **Open-source process simulator & H5 benchmark**: [M3rcyzzz/Hflash](https://github.com/M3rcyzzz/Hflash)
- **Live research progress & replays**: https://m3rcyzzz.club/aio/
- **ModelScope mirror**: [M3rcyzzz/AIO1](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## Status (2026-12-02)

Research checkpoint (**Stage 15B, Hub round 50** — ~8.9M cumulative 384-step black-box RL environment steps across Stages 12B → 14 → 15 → 15B, simulation only, **not** validated on real industrial plants). This is the first checkpoint in project history to cross **45.0** on the official 7-track `AIOGym-Bench H5` 0–100 mean (**45.0**, up **+7.2** from Stage 12B v3 r82's 37.8) and the first to **surpass Static-model MPC on extra-large 48×20 plants (37.9 vs. 37.7)**. This repository always keeps the latest verified checkpoint; each update replaces the previous release.

## Architecture & Training Summary

- **Runtime network (~131M parameters, single standalone model)**:
  - Shared dimensionless encoders map every controlled variable, measured disturbance, and valve into 768-dim vectors so one set of weights adapts natively to plants of any size (trained across 12×5, 24×10, and 48×20).
  - **12 spatio-temporal Transformer layers** (width 768, 12 heads, RoPE, QK-Norm, KV caching), each combining causal temporal attention (128 steps), multi-lag cross-channel attention across 8 fixed delays (1 to 64 steps) for long dead times, simultaneous cross-channel interaction attention for multivariable coordination, and a 3,072-wide feed-forward network.
  - **Two persistent recurrent memories**: a per-channel multi-timescale EMA (4–2,048 steps) for slow drift and levels, and an online linear-attention coupling memory (DeltaNet) updated in $O(1)$ per step that estimates live valve-to-sensor gains and in-flight moves in the delay pipe, protected by Cauchy outlier filtering against sudden unmeasured load shocks and a steady-state sign guardrail when valve direction is known.
  - **Direct action head** with adaptive step-size scaling and `tanh` rate-limit bounding.
- **Zero-differentiable black-box training (forward-only [Hflash](https://github.com/M3rcyzzz/Hflash))**:
  - Unified two-way scene split — **Training** (75% **generated scenes** across 9 procedural families covering long dead time, inverse response, strong nonlinearity, 4–12× band unmeasured step load shocks, hard limits, and faults + 25% **mechanistic scenes** across 18 ODE/DAE units, run purely forward under `torch.no_grad()` with parallel `(B, T)` Transformer updates) vs. **Evaluation** (20 unseen mechanistic scenes + frozen multi-scale/drift/fault/blind-pairing tracks + external commercial simulators NeqSim & DWSIM).
  - **Stage A (Online DAgger warm-up)**: 85% student / 15% teacher rollouts; only paired episodes (75%) imitate a training-only MPC teacher that uses ONLY public instruments (never peeking at hidden loads); blind episodes (25%) never copy the teacher.
  - **Stage B (384-step Black-Box RL: PPO → Counterfactual GRPO)**: drops both teacher imitation and Critic value networks, running 4 parallel rollouts per identical plant, event, and noise seed (Group Relative Policy Optimization) over 384-step horizons ($\gamma = 0.995$) with **multi-scale 1/4/8-step block exploration** (penetrating slow plant dead times), dim-scaled exploration noise, a moving EMA KL trust region, and matched 1D/2D Muon + AdamW step scales with DiLoCo multi-GPU synchronization.

## Verified Benchmark Results (2026-12-02, Simulation)

Official **`AIOGym-Bench H5`** 0–100 scale: **0 = all valves frozen (`Hold`)**, **100 = causal privileged `Oracle-Anchor` (oracle MPC)**, uncapped above 100 with smooth negative floor. Every plant below is strictly excluded from training; all controllers run the exact same unseen plants, events, and noise seeds.

### 1. Official AIOGym-Bench H5 Tracks (0–100 Scale, 360 steps)

| H5 Benchmark Track | Units | AIO1 (Stage 15B r50) | Self-tuning PID | Static-model MPC |
|---|---:|---:|---:|---:|
| **`mech-heldout` (Eval · 14 MIT mechanistic scenes)** | 14 | **64.6** (92.9% safe; **+16.7 vs. r82**, all 13 families positive) | 78.4 | 88.7 |
| **`shift-12x5` (Eval · Permanent drift / grade change)** | 32 | **59.7** (0% trips; **+16.6 vs. MPC**) | 61.8 | 43.1 |
| **`mech-industrial` (Eval · 6 attributed mechanistic scenes)** | 6 | **59.5** (0% trips; **+26.9 vs. MPC**) | 65.8 | 32.6 |
| **`synth-48x20` (Plantwide 48×20 MIMO)** | 16 | **37.9** (0% trips; **beats MPC 37.7, +39.5 vs. PID**) | −1.6 | 37.7 |
| **`synth-24x10` (Large 24×10 MIMO)** | 32 | **35.6** (0% trips; **+23.1 vs. PID**) | 12.5 | 85.6 |
| **`synth-12x5` (Standard 12×5 MIMO)** | 64 | **35.5** (0% trips; **+4.5 vs. r82**) | 56.9 | 75.1 |
| **`fault-12x5` (Concurrent multi-faults)** | 32 | **22.4** (0% trips; **+6.6 vs. r82**) | 57.3 | 56.8 |
| **`unpaired-12x5` (Blind pairing)** | 64 | **−4.0** (0% trips; **+2.0 vs. r82**) | — | 75.1 |

- **7-track main mean**: **45.0** (up from 37.8 at r82, **+7.2**); **8-track total mean**: **38.9** (up from 32.3, **+6.6**), improving on 7 of 8 tracks simultaneously.

### 2. Zero-Shot Mechanistic Industrial & Chemical Plants (0–100 H5 Scale, Never Seen in Training)

- **All 13 unseen families positive**: Crystallizer **111.7** (PID 113.8, MPC 114.8), Debutanizer **107.6** (**+11.2 vs. PID 96.4**), GasLib-24 pipeline **101.7** (PID 93.9, MPC −99.9), Williams–Otto reactor **98.6** (**+1.9 vs. PID 96.7**), BSM1 wastewater **94.9** (PID 96.9, MPC 99.4), VAM vinyl acetate **81.8** (PID 90.9, MPC 96.6), Benzene–Toluene **78.7** (PID 82.7, MPC 97.6), FCCU **49.2** (beats both PID 43.9 and MPC 49.1), TEP **41.7** (PID 52.2, MPC 43.6), Methanol **22.7** (**3.2× PID 7.0**), Headbox **21.7** (+6.5 vs. r82), Fed-batch bioreactor **+20.8** (**+102.3 rescued from r82's −81.5!**), TEP-9 **8.2**.

### 3. External Commercial Dynamic Simulators (0 = Valves Frozen, 100 = Static-Model MPC)

Measured on Stage 12A r7 baseline (100% zero trips; Stage 15B independent re-eval pending):
- **NeqSim 3.30 (5×5 two-stage oil-gas separator)**: AIO1 **93.8** vs. Self-tuning PID **87.6** vs. Static-model MPC **100.0**.
- **DWSIM 10.3 (5×3 pressurized catalytic CSTR)**: AIO1 **90.8** vs. Self-tuning PID **75.2** vs. Static-model MPC **100.0**.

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
- Clear headroom remains on standard `synth-12x5` (35.5 vs. PID 56.9), concurrent faults (`fault-12x5` 22.4), and blind pairing (`unpaired-12x5` −4.0), driven largely by ~10% slow integrating-level tail units.

## License

MIT (Copyright (c) 2026 Mercy Zhang), see `LICENSE`.
