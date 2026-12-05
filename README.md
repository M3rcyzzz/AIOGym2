# AIOGym2

English | [简体中文](README.zh-CN.md)

AIOGym2 trains a single neural network as a multivariable advanced process controller.

A single set of weights maps normalized closed-loop instrument history directly to valve moves across arbitrary plant dimensions and operating regimes.

[Live Progress](https://m3rcyzzz.club/aio/) · [Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · [Hflash](https://github.com/M3rcyzzz/Hflash)

## Inference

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

## Layout

`aio/` implements the control policy and reinforcement learning training loop, `hflash/` provides the batched process simulator and `AIOGym Bench`, and `release/` exports standalone weights.

[MIT License](LICENSE)
