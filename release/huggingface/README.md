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

AIO1 is a pretrained neural network (~131M parameters) for multivariable advanced process control.

Through a dimensionless instrument interface, one set of weights infers plant dynamics, dead times, and operating drift from closed-loop history and emits actuator increments directly.

[AIOGym2](https://github.com/M3rcyzzz/AIOGym2) · [Hflash](https://github.com/M3rcyzzz/Hflash) · [Live Progress](https://m3rcyzzz.club/aio/) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## Usage

```python
from huggingface_hub import snapshot_download
import sys
import numpy as np

path = snapshot_download("M3rcyzzz/AIO1")
sys.path.insert(0, path)
import modeling_aio as M

net = M.load(device="cpu")
ctl = M.Controller(net)

packet = M.encode(
    values=y, previous=y_prev, target=sp, last_target=sp_prev,
    scale=cv_scale, lower=cv_low, upper=cv_high, tracking=is_tracked,
    command=u, last_command=u_prev, u_low=u_min, u_high=u_max,
    slew=du_max, pairing=pairing, dt=dt, sign=paired_gain_sign,
)
move = ctl.step(packet)
u = np.clip(u + move[:len(u)] * du_max, u_min, u_max)
```

[MIT License](LICENSE)
