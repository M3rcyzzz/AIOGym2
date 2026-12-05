# AIOGym2

[English](README.md) | **简体中文**

AIOGym2 用于训练单一神经网络，以承担多变量工业过程的先进过程控制。

同一套权重从无量纲闭环仪表历史出发，跨不同回路规模与运行工况直接输出阀门动作增量。

[研究进展](https://m3rcyzzz.club/aio/) · [Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · [Hflash](https://github.com/M3rcyzzz/Hflash)

## 推理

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

## 结构

`aio/` 包含控制策略网络与强化学习训练入口，`hflash/` 包含批量过程仿真与 `AIOGym Bench`，`release/` 用于导出独立推理包。

[MIT License](LICENSE)
