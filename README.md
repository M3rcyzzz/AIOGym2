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

## Working from source

Install [PyTorch](https://pytorch.org/get-started/locally/) for your device, then run `python -m pip install -e ".[test]"` from the repository root. Run `python -m hflash.bench check` to check the simulator.

For M.2/M.3, `--select-by dev --dev-val-every 40 --eval-every 0` selects `best.pt` using development data and disables benchmark runs. The default selector uses benchmark scores. Do not report a selection score as an independent test. The [benchmark guide](docs/aiogym-bench.md) explains reference packs. Historical documentation pointers such as `5e4ec9eb:docs/sim.md` can be read with `git show 5e4ec9eb:docs/sim.md`.

Benchmark selection requires all configured tracks to pass input validation. Keep historical references in place and run `python scripts/build_h5_v2_refs.py --out PATH` in a fresh directory for the new digest. Train with `--refs-dir PATH/refs`. Older checkpoints can still supply weights. Their best scores carry over only when evaluation settings and inputs match.

## Layout

`aio/` implements the control policy and reinforcement learning training loop, `hflash/` provides the batched process simulator and `AIOGym Bench`, and `release/` exports standalone weights.

[MIT License](LICENSE)
