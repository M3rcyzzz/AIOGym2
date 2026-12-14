# AIO1

[English](README.md) | 中文

AIO M.2.30M.OmniPlan 是面向多变量先进过程控制的预训练神经网络（约 3,040 万参数）。

模型读取仪表历史，输出操纵量增量，支持任意数量的受控变量与操纵量。评估结果来自过程仿真。

[AIOGym2](https://github.com/M3rcyzzz/AIOGym2) · [Hflash](https://github.com/M3rcyzzz/Hflash) · [研究进展](https://m3rcyzzz.club/aio/) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1)

## 使用

公开的 `encode` 接口支持任意数量的受控变量与操纵量，默认采用工程量单位（`units="physical"`，化验延时可显式传 `age_seconds` 或 `age_steps`）。以下示例计算第一步，后续各步沿用同一个控制器并传入上一步的实测值、设定值和实际指令。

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
