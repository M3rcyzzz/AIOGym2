# 在 Mac 上开 Colab 跑这组实验

给在 Mac 本机执行的会话看。用已认证的 `colab` 命令行开 1 台 G4，跑完停机，把结果写回本分支。
仓库所有者已同意：推本分支、开 1 台 G4、总共约 4–5 小时、约 50–60 个计算单元。

## 边界

- 不碰主工作区 `~/codebase/AIOGym2`，不碰已有的 Colab 会话、`~/colab-runs` 里已有的任务和正在跑的训练。只管自己新建的 `m5-gpu-arms`。
- 最多同时 1 台机器。开机后满 6 小时还没结束，就停掉并汇报。
- 不开 PR，不推 `main`，不发 issue 或评论。只往 `claude/m5-gpu-arms` 推，且只改 `experiments/m5_gpu_arms/`。

## 步骤

1. 单独克隆，读懂要跑什么（本目录的 `README.md`、`drive.py`，以及 `monitoring/colab_job.py` 开头的说明）：

   ```bash
   git clone --branch claude/m5-gpu-arms https://github.com/M3rcyzzz/AIOGym2.git ~/aio-m5-gpu-arms
   ```

2. 开机前运行 `colab sessions` 和 `colab usage`，记下已有会话名和剩余额度。剩余不到 80，或账号不能再多开一台，就停下来问用户，不要停别的会话腾位置。12-23 实测这个账号同时只能开 1 台 GPU，名额被占时先等。

   如果之前已按旧提交建过 `m5-gpu-arms` 任务但从没开跑，先更新克隆（`git pull`），把 `~/colab-runs/m5-gpu-arms` 改名留底，再按第 3 步重新建，否则会跑旧代码。

3. 开跑。`{run}` 原样传入，由工具替换；`--max-hours` 保持默认，调小会让工具提前再开一台备用机：

   ```bash
   cd ~/aio-m5-gpu-arms && python3 -m monitoring.colab_job start m5-gpu-arms --ref claude/m5-gpu-arms --gpu G4,A100 --mps -- python experiments/m5_gpu_arms/drive.py --run {run} --here experiments/m5_gpu_arms
   ```

4. 前约 30 分钟单独做性能剖析和合批测试，之后 9 组训练同时开始。约 45 分钟时检查一次：`status` 看机器，`sync` 取回文件，确认 9 组的 `arms.jsonl` 都有 `"ev": "it"` 的行、GPU 有负载。脚本只在 CPU 上用微型模型测过，第一次检查要仔细看显存和设备类错误。某组报错就看它的 `log.txt`：能在不改变实验含义的前提下修好就修、推到本分支并只重跑那一组；修不好就记下原因，让其他组继续。

5. 剖析一结束，把 `run/profile/profile.json`、`run/profile.log`、`run/merge.jsonl` 和 `run/merge.log` 复制到 `experiments/m5_gpu_arms/results/`，提交并推送。训练到 60、120、180 分钟的评测完成后各更新一次：`table.txt`、每组的 `arms.jsonl`、`eval_*.json`、`fresh_hold.json`。不提交 `.pt`，权重留在 `~/colab-runs/m5-gpu-arms/run`。

6. 结束后确认 `colab sessions` 里已没有 `m5-gpu-arms-*`，再把结果全部推上去。

7. 用一段中文汇报：`table.txt`、每拍耗时随批量的变化和 GPU 利用率、合批快了多少、实际用掉的额度、机器是否已停、有没有哪组失败。

等待时用较长间隔检查，不要频繁轮询。
