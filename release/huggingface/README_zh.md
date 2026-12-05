# AIO1

[English](README.md) | 中文

AIO1 是面向多变量先进过程控制的预训练神经网络（约 1.31 亿参数）。

通过无量纲仪表接口，同一套权重从闭环历史中推断过程动态、纯滞后与工况漂移，并直接输出执行器增量。

[AIOGym2](https://github.com/M3rcyzzz/AIOGym2) · [Hflash](https://github.com/M3rcyzzz/Hflash) · [研究进展](https://m3rcyzzz.club/aio/) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## 使用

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
