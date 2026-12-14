---
license: mit
library_name: pytorch
tags:
  - process-control
  - advanced-process-control
  - reinforcement-learning
  - safetensors
---

# AIO1

English | [中文](README_zh.md)

AIO M.2.30M.OmniPlan is a pretrained neural network (~30.4M parameters) for multivariable advanced process control.

The model maps instrument histories to manipulated-variable increments across arbitrary controlled- and manipulated-variable counts. Evaluation uses process simulations.

[AIOGym2](https://github.com/M3rcyzzz/AIOGym2) · [Hflash](https://github.com/M3rcyzzz/Hflash) · [Live Progress](https://m3rcyzzz.club/aio/) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## Usage

`M.encode` accepts arbitrary numbers of controlled and manipulated variables in engineering units (`units="physical"` by default; pass `age_seconds` or `age_steps` for delayed analyzers). For open-loop unstable loops or dynamics faster than the supervisory period, write the regulatory DCS inner-loop setpoint rather than the final valve directly, and supply `achieved` / `mv_sat` (or narrow `u_low` / `u_high`) when a downstream inner loop saturates. For subsequent steps, reuse the controller and supply the previous measurements, targets and applied commands.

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

[MIT License](LICENSE)
