# AIOGym2

[English](README.md) | **简体中文**

AIOGym2 用闭环仪表历史训练多变量过程控制策略。模型输出操纵量增量，具体含义由仿真装置决定。例如，TEP 和 VAM 保留底层调节回路，模型可以调整这些回路的设定值。项目结果来自仿真。

[研究进展](https://m3rcyzzz.club/aio/) · [Hugging Face](https://huggingface.co/M3rcyzzz/AIO1) · [ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1) · [Hflash](https://github.com/M3rcyzzz/Hflash)

## 公开版 AIO1 推理

以下示例使用 Stage 15B r50（约 1.31 亿参数）。M.2 和 M.3 的训练检查点使用各自的加载器。公开的 `encode` 接口支持 1–12 个受控变量和 1–5 个操纵量。以下示例计算第一步，后续各步沿用同一个控制器并传入上一步的实测值、设定值和实际指令。

```bash
python -m pip install torch numpy safetensors huggingface_hub
```

```python
from huggingface_hub import snapshot_download
import sys
import numpy as np

path = snapshot_download("M3rcyzzz/AIO1", revision="c1aed604bd46855d98885fc449ad282118441e16")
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

## 本地运行

按设备安装 [PyTorch](https://pytorch.org/get-started/locally/)，在仓库根目录执行 `python -m pip install -e ".[test]"`，再用 `python -m hflash.bench check` 检查仿真器。

M.2/M.3 训练可用 `--select-by dev --dev-val-every 40 --eval-every 0` 在开发集上选取 `best.pt`，同时关闭基准评测。默认配置使用基准分选模型，参与选模的成绩不能当作独立测试结果。题包说明见[评测指南](docs/aiogym-bench.zh-CN.md)。代码中的历史文档引用可用 `git show 5e4ec9eb:docs/sim.md` 这类命令查看。

训练只在选定赛道全部通过输入校验后更新基准最佳分。旧参考表缺少当前摘要时，请保留旧目录，在新目录运行 `python scripts/build_h5_v2_refs.py --out PATH`，训练时指定 `--refs-dir PATH/refs`。续训仍可加载旧权重，评测条件不一致时会重新记录最佳分。

## 结构

`aio/` 包含控制策略网络与强化学习训练入口，`hflash/` 包含批量过程仿真与 `AIOGym Bench`，`release/` 用于导出独立推理包。

[MIT License](LICENSE)
