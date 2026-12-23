# AIOGym2

English | [简体中文](README.zh-CN.md)

AIOGym2 trains multivariable control policies on closed-loop process histories. Outputs are increments to manipulated variables. In simulations such as TEP and VAM, these include setpoints for existing regulatory loops. Results are from simulation.

[Live Progress](https://m3rcyzzz.club/aio/) · [Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · [Hflash](https://github.com/M3rcyzzz/Hflash)

## Inference with the AIO1 release

The current release is `AIO M.2.30M.OmniPlan` (~30.4M parameters). `M.encode` supports arbitrary numbers of controlled and manipulated variables in engineering units (`units="physical"` by default; use `age_seconds` or `age_steps` for delayed analyzers). For subsequent steps, reuse the controller and supply the previous measurements, targets and applied commands.

```bash
python -m pip install torch numpy safetensors huggingface_hub
```

```python
from huggingface_hub import snapshot_download
import sys
import numpy as np

path = snapshot_download("M3rcyzzz/AIO1")
sys.path.insert(0, path)
import modeling_aio as M

net = M.load(device="cpu")
ctl = M.Controller(net)

y = np.array([0.48, 0.53])
sp = np.array([0.5, 0.5])
u = np.array([0.5])
du_max = np.array([0.05])
packet = M.encode(
    values=y, previous=y, target=sp, last_target=sp,
    scale=np.ones(2), lower=sp-0.2, upper=sp+0.2, tracking=np.ones(2),
    command=u, last_command=u, u_low=np.zeros(1), u_high=np.ones(1),
    slew=du_max, pairing=[0], dt=60.0, sign=[1],
)
move = ctl.step(packet)
u_next = np.clip(u + move[:len(u)] * du_max, 0.0, 1.0)
print(u_next)
```

## Input / Output Specification

Controllers consume strictly causal public plant instrumentation across arbitrary scales (`N_cv × N_mv × N_dv`, from `1×1` loops to `48×20+` plantwide units) and mixed actuation hierarchies (`direct_actuator`, `built_in_sp`, `outer_pi_sp` / `pid_sp` and `direct`). Plant equations, transfer functions, true gains/delays, hidden disturbances, simulator objects, and commercial pricing/work-order fields are excluded.

### Public Inputs

| Channel / Group | Required / Optional Public Fields | Notes |
|---|---|---|
| **CV** (controlled variables) | `pv`, `target` or zone `[lo, hi]`, `tol` / `band`, `priority` / `zone_weight`, `cv_known`, `cv_age`, `lo_active` / `hi_active` | Engineering (`units="physical"`, `cv_age` in seconds) or `units="normalized"`; unknown readings masked to `0` |
| **MV** (3 distinct signals) | **Requested** (`command` / `sent` / `mv_req`), **DCS-accepted** (`applied` / `mv_pos`), **Actual feedback** (`actual` / `mv_achieved`, optional); plus `[u_lo, u_hi]`, slew `Δu_max`, saturation `mv_sat` | Next move is always anchored on **DCS-accepted** `u_accepted`; `actual` is compared only when unit-commensurable (`mv_ach_same_dim`) and `pid_output` is kept separate |
| **DV** (measured disturbances) | `pv`, validity `cv_known`, `cv_age` (optional) | Read-only (`is_dv = 1`, zero control weight, prior `[0, 0, 1]`) |
| **CV–MV Relation Prior** | Optional `(C, M, 3)` triple `[possible_link, signed_dir, dir_known]` (`[1, ±1, 1]` known sign, `[1, 0, 0]` unknown, `[0, 0, 1]` disconnected / DV) | Qualitative sign only—no transfer functions, gains, or dead-time parameters; unknown signs are inferred from closed-loop history |
| **Authority & Timing** | `dt` (`period_s`), `mv_write_auth` (`write_allowed`, `mode`), `mv_write_window_open` (`period_ticks`), `mv_confirmed` / `ack`, `mv_issue_eligible`, `in_flight_policy` | Encoded into unit-invariant `ObsV2` tensors (`25`-dim CV, `16`-dim MV, `3`-dim pair prior) |

### Control Outputs & Safety Gating

- **Policy output**: Normalized joint MV increment `a_j ∈ [-1, 1]` for every MV `j`, produced by pure neural forward inference from a single deployable weight file (`actor.pt` / `best.pt`, `weights_only=True`, zero critic/aux/search keys, zero deploy formulas).
- **Applied target** (anchored on DCS-accepted `u_{j,t-1}^{accepted}`, never blindly stacked on unconfirmed requests):

$$u_{j,t} = \operatorname{clip}\!\left(u_{j,t-1}^{\text{accepted}} + a_j \cdot \Delta u_{j,\max},\; u_{j,\text{lo}},\; u_{j,\text{hi}}\right)$$

- **Deterministic fail-safe gating**: Revoked write authority, local/manual mode, unconfirmed or busy in-flight writes, closed sampling period, limit conflicts, non-finite inputs/outputs, or missing/stale critical measurements force zero move (`a_j = 0`) or explicit write refusal (`status="unavailable"` / `"hold"`). Independent plant safety interlocks (SIS/ESD) and DCS fallback remain mandatory.

Full specifications:
- End-to-end I/O & `ObsV2` tensor specification: [docs/io-spec.md](docs/io-spec.md) · [中文版](docs/io-spec.zh-CN.md)
- Stable site wire protocol & JSON Schema: [docs/aio-control-v1.md](docs/aio-control-v1.md) · [docs/aio-control-v1.schema.json](docs/aio-control-v1.schema.json)

## Working from source

Install [PyTorch](https://pytorch.org/get-started/locally/) for your device, then run `python -m pip install -e ".[test]"` from the repository root. Run `python -m hflash.bench check` to check the simulator.

For M.2/M.3, `--select-by dev --dev-val-every 40 --eval-every 0` selects `best.pt` using development data and disables benchmark runs. The default selector uses benchmark scores. Do not report a selection score as an independent test. The [benchmark guide](docs/aiogym-bench.md) explains reference packs. Historical documentation pointers such as `5e4ec9eb:docs/sim.md` can be read with `git show 5e4ec9eb:docs/sim.md`.

Benchmark selection requires all configured tracks to pass input validation. Keep historical references in place and run `python scripts/build_h5_v2_refs.py --out PATH` in a fresh directory for the new digest. Train with `--refs-dir PATH/refs`. Older checkpoints can still supply weights. Their best scores carry over only when evaluation settings and inputs match.

## Layout

`aio/` implements the control policy and reinforcement learning training loop, `hflash/` provides the batched process simulator and `AIOGym Bench`, and `release/` exports standalone weights.

[MIT License](LICENSE)
