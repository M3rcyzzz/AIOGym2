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

AIO integrates with plant DCS/SCADA systems strictly in **engineering units** (`°C`, `MPa`, `t/h`, `m³/h`, `%`, `rpm`). No plant model (transfer functions, process gains, time constants, or dead times) is required; existing safety interlocks (SIS/ESD), DCS clamps, and operator authority remain strictly independent.

| Direction | Interface Group | Plant / DCS Engineering Signals |
|---|---|---|
| **Input** | **CV** (Controlled Variables) | Tag ID, engineering unit, measured value (`PV`), setpoint or allowable zone `[lo, hi]`, tolerance/band, priority, timestamp / analyzer age, and data quality/validity |
| **Input** | **MV** (Manipulated Variables) | Tag ID, unit, actuation mode (PID setpoint, direct valve/actuator, or variable-speed drive—mixed on the same unit), operating bounds `[u_lo, u_hi]`, max step `Δu_max`, authority / Auto–Manual, saturation, and **three separated signals**: `requested`, `accepted` (DCS-accepted), and `actual` (realized feedback) |
| **Input** | **DV** (Disturbances, optional) | Read-only measured disturbances: tag ID, unit, `PV`, timestamp/age, validity |
| **Input** | **Plant Historian** | Causal per-tag closed-loop history at handover (with validity, timestamps, authority, limit hits, and command acceptance)—zero step testing required |
| **Input** | **CV–MV Relation Table** (optional) | Lightweight 3-field matrix per pair: `may_couple` (`yes`/`no`), `direction` (`+`/`−`/`unknown` — effective closed-loop direction from the actual write-point to the primary CV, distinct from bare-actuator sign or inner-loop PID direct/reverse action), `direction_known` (`yes`/`no`); uncertified or coupled ambiguous signs stay `unknown` |
| **Output** | **Joint MV Move Suggestions** | Bounded step `Δu_j ∈ [-Δu_{j,max}, +Δu_{j,max}]` and target suggestion anchored strictly on the last **DCS-accepted** value: $u_{j,t}^{\text{suggest}} = \operatorname{clip}(u_{j,t-1}^{\text{accepted}} + \Delta u_j,\; u_{j,\text{lo}},\; u_{j,\text{hi}})$ |
| **Output** | **Fail-Safe Refusal / Hold (`Δu = 0`)** | Mandatory zero move / refusal when a prior command is unconfirmed by DCS (`in-flight unconfirmed`), authority is revoked or Local/Manual, critical CV data is stale/invalid, write window is closed or actuator is hard-blocked, or inputs are non-finite/malformed; on a cascaded PID setpoint (`pid_sp`) the inner loop continues regulating, while on a direct valve/actuator (`direct`) `Δu = 0` strictly holds the write-point constant (not an incumbent PID) |

Default vs. opt-in contracts: default simulator observations keep locked `v1`/`v2`/`v3` keys unchanged (`include_wp_dir_prior=False`) and anchor pipelined deltas on the effective value (`pipelined_delta_base="effective"`, `env_version="hflash-wiring-v1"`); opt-in write-point direction disclosure (`mv_wp_dir_known`, `mv_wp_dir_provenance`), single-channel delegation coverage (`takeover_mv_coverage_pct`, `issuable_opportunity_coverage_pct`, `whole_plant_cost`), and opt-in `pipelined_delta_base="last_sent_when_pending"` (`env_version="hflash-wiring-v2-pipelined-last-sent"`) are detailed in the full specifications below (`aio.control/v1` adds no new site schema fields).

Full specifications:
- Engineering I/O specification: [docs/io-spec.md](docs/io-spec.md) · [中文版](docs/io-spec.zh-CN.md)
- Site wire protocol & JSON Schema (`aio.control/v1`): [docs/aio-control-v1.md](docs/aio-control-v1.md) · [docs/aio-control-v1.schema.json](docs/aio-control-v1.schema.json)

## Working from source

Install [PyTorch](https://pytorch.org/get-started/locally/) for your device, then run `python -m pip install -e ".[test]"` from the repository root. Run `python -m hflash.bench check` to check the simulator.

For M.2/M.3, `--select-by dev --dev-val-every 40 --eval-every 0` selects `best.pt` using development data and disables benchmark runs. The default selector uses benchmark scores. Do not report a selection score as an independent test. The [benchmark guide](docs/aiogym-bench.md) explains reference packs. Historical documentation pointers such as `5e4ec9eb:docs/sim.md` can be read with `git show 5e4ec9eb:docs/sim.md`.

Benchmark selection requires all configured tracks to pass input validation. Keep historical references in place and run `python scripts/build_h5_v2_refs.py --out PATH` in a fresh directory for the new digest. Train with `--refs-dir PATH/refs`. Older checkpoints can still supply weights. Their best scores carry over only when evaluation settings and inputs match.

## Layout

`aio/` implements the control policy and reinforcement learning training loop, `hflash/` provides the batched process simulator and `AIOGym Bench`, and `release/` exports standalone weights.

[MIT License](LICENSE)
