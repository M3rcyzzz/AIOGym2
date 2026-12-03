# AGENTS.md

本仓库给编码代理（Claude Code、Codex 等）的规则。先是根本原则，再两节：任务与环境的严谨性规则，研究进展网站 https://m3rcyzzz.club/aio/ 的汇报规则。
每条规则都对应网页上出过的问题，用户指出后才补上（2026-11-02 起）。改网站前先读完这一节。

核验与门禁另见 `docs/verification-policy.md`：只保留六项检查，不要加回哈希冻结和收据链。
发布版本的保留规则见 `docs/site-release-retention.md`。
Colab 上跑任务（Mac 起跑、断了自动换机续跑）见 `docs/colab.md`。
叫法（Mercy 11-14，2026-12-02 / 12-03 修订）：README、文档、模型卡和网站上，我们的网络叫“模型”；知道装置真相、当 100 分的叫“oracle MPC”，准确模型、不更新的 DMC 叫“静态模型MPC”，自己做测试的叫“阶跃测试 + 静态模型MPC”。**评测基准统一叫 `AIOGym Bench`（严禁在网页、文档、README、Studio、模型卡中再写 `H5` / `H5 v2` / `AIOGym-Bench H5`）。自整定PID（`SIMCPI`）已于 2026-12-02 按 Mercy 指令项目级全面剔除**（Hflash、Studio、bench、训练、网站、文档均不再保留，参照只用静态模型MPC 与 oracle MPC）。**严禁在网页、文档、README、模型卡或汇报中再写“零可微”“可微/不可微”“不穿仿真求导”这类措辞**（按 2026-12-03 Mercy 指令，直接叫“黑盒强化学习 / 强化学习训练”即可，无需再提可微）。**严禁在任何表格或外部商业仿真中把 100 分锚点偷换为静态模型MPC，也严禁把旧轮次权重与当前版混放；外部商业仿真一律与 AIOGym Bench 同口径（0 = 不动，100 = 因果 oracle MPC）。** 代码里的其余名字不改。
文档（Mercy 11-12：“去掉过时内容，保持简洁最新”）：README、`docs/`、`release/` 的模型卡只写现行做法和结论，只说重点；过时内容直接删，git 历史留着。实验经过不进 `docs/sim.md`；预登记写在 `docs/heldout.md`，判完就删。

## 根本原则（Mercy 2026-11-10 定，高于本文件其余各条）

原话：“为了实现通用apc级控制器，一旦发现原则性错误或更好路径，批判性、破坏性改进是这个项目的任何东西，且应该经常深入主动思考最佳新方法，把这个记录为此项目根本宪法。”
同一天：“tep和所有旧仿真，都可以用新方法重写，fortran可以用python重写呀，不要限制你自己，包括你这个所谓新核心，也应该在必要时改进甚至重写，而不是被过去的内容困住。”

1. 目标是通用的 APC 级控制器。发现原则性错误或更好的路径，就改，项目里没有不能动的东西：仿真核心、旧环境、评分、参照、训练方法、网络结构，包括刚做完的。
   “已经做了”“之前是这么定的”“原生代码不可微”都不是保留的理由。
2. 经常主动、深入地想当下最好的方法，先查最新实践再下结论，不等用户指出才反思。
   出过的问题：新核心围着 DMC 老师设计，只容得下线性核的装置，pH、BSM1、四水箱、TEP 被留在外面；主刻度沿用“公式 PI 的倍数”，
   学生只追回 Oracle 差距的一成多却读成“已强于 PI”；训练沿用模仿为主，仿真梯度只占更新的零头（11-10，用户问“为啥还用 PI 和 DMC”才发现）。
   改成追回率后零点仍是公式 PI，6 小时长臂的判据写成“过公式 PI”（11-11，用户问“为啥还在用公式 PI 做分数判据”才改）。
   现行刻度：MV 不动 0 分，Oracle 包络 100 分（`aio/scale.py`）；公式 PI 只是参考线。汇报和判据只用这个分数，不写“公式 PI 的 x 倍”“过公式 PI”。
3. 破坏性指设计和代码。Mercy 对目标本身定下的约束在她改之前有效（运行时一个预训练网络直接出 MV；辨识、DMC、MPC、Oracle 只在训练侧当老师或参照）；
   训练机上的 checkpoint 和运行目录仍按下面“发布时的约束”，不删。
4. 改了任务、评分或参照，照严谨性规则第 7 条写明哪些旧结果失效。

## 任务与环境的严谨性规则

新建或修改任务、场景集、奖励、评分之前读 `docs/task-rigor-checklist.md`，改完运行
`python -m aio.sim.audit`，全部 PASS 才能开训或发布结果。每条都对应 2026-11-03 查出的问题。
仿真核心 `aio/sim` 的设计、按构造保证的规则和失效范围见 `docs/sim.md`。
上一代的代码（十六族环境、rsac 训练器、旧回放脚本、旧结果文件）已从仓库删除（11-12），要看在 git 历史里。

1. 每个事件之后的稳态都要物理可运行，并留余量；训练、验证、P0 用同一个检查函数，由生成器拒绝，不要事后剔除。
   出过的问题：四水箱泵能力下降叠加分流变化时稳态液位低于 0.02 m；P0 v1 事后剔除不可行场景，且无余量。
2. 约束必须计分，奖励里越限要用物理尺度归一化，Oracle 目标与奖励一致。
   出过的问题：液位越限不计分、按 16.5 cm 归一化，DMC 无视液位反而“赢”。
3. 评分不能被执行器或基础层的速率下限主导：DMC 与 Oracle 的配对差要明显不为 0。
   出过的问题：四水箱单次需求阶跃里所有控制器都贴着泵速率下限。
4. 参考轨迹必须可达：按基础层爬坡发布目标，按测量窗口比较。
   出过的问题：TEP 产量阶跃受 30%/天爬坡限制，牌号受 1 h 分析窗滞后，形成任何控制器都消不掉的地板。
5. 不在含噪测量上逐秒计窄带；用真值或短时均值。出过的问题：TEP 产量逐秒按含噪测量计 1% 容差。
6. 所需执行器精度要现实（稳态增益 × 执行器分辨率 ≤ 带宽）。出过的问题：pH 无缓冲时要 0.01 ml/s 的计量精度。
7. 改了场景或评分，要写明哪些旧结果失效，参照在新版本上重跑，旧文件留作历史，不和新结果混比。

## 研究网站汇报规则

### 文件与流程

- 页面：`monitoring/research-site/`，Vite + React + TypeScript + Tailwind v4 + shadcn/ui（2026-11-03 重写）。
  源码在 `src/`（`sections/` 五节：01 现在 `Now.tsx`，02 具体做法 `Method.tsx` 和结构图 `SeqDiagram.tsx`（按现役 `aio/interface.py`、`aio/seqnet.py`、`aio/train.py --seq` 写，换网络或训练器要同步改），03 考试成绩和回放 `Exam.tsx`（成绩图取笔记 `tables`，带 `chart` 的画成条形图；回放取笔记 `replays` 列的文件，画面组件在 `replay/`），04 结论 `Insights.tsx`（第 05 节训练机已按 Mercy 11-15 删去）；`components/ui/` shadcn 组件），颜色、圆角、阴影用
  `src/index.css` 里按 Tier0 设计系统定的 token，不要另写颜色或引入别的组件库。
  改了源码要在该目录跑 `npm ci && npm run build`，并把 `dist/` 一起提交：发布脚本只复制 `dist/`，Mac 上不需要 Node。
- 少放小字：正文 14 px，说明文字不小于 13 px；只在坐标轴刻度和事件序号上用 12 px。旧任务（PPO、Memory SAC、名义回合）的内容不再放回页面。
- 人写的结论、状态、时间线、参照值只放在 `experiments/shared_rl_view/site_progress_notes.json`。
  训练曲线、样本数、运行状态、P0 结果由 `site_progress.py` 在发布时从训练机读取。不要把数字手写进页面。
  进展日志里，各轮次（`side` 对照运行除外）的开训、写出 best.pt 的验证和结束由 build 从训练机自动补上（标“自动”，只取最近 3 天，下一轮开训后上一轮的条目仍保留）；
  人写条目前后 30 分钟内的同类自动条目不重复。训练期间每 3 小时发布一次刷新，不只在里程碑发布。
  每条日志以“好消息”或“坏消息”开头，结论先行、观点明确（用户 11-09 要求）：笔记条目写 `tone`（`good`/`bad`），页面据此加标签；自动条目由 build 判定（开训、跑完、新保留权重是好消息，不满足防遗忘约束的保留权重、手动提前停止是坏消息）。任何条目缺 `tone`，build 报 error。
  出过的问题：第二轮通宵训练、结束后 12 小时，日志还停在开训那条（11-09）。
- 发布命令：`publish_bilingual_site build`，然后 `deploy`。在 baolong 上用仓库根的启动脚本单条调用：`<python> <源码树>\publish_bilingual_site build|deploy ...`，前面不接 `cd` 或 `$env:PYTHONPATH=`（那边的允许列表按单条命令匹配 `publish_bilingual_site build|deploy`，复合命令会落回自动模式被拦）。这两步在训练机 baolong 上经 Remote Control 运行（云端连不上服务器；11-13 起不再经 Mac），build 带 `--baolong local`；deploy 被那边的自动模式拦下时，原样报告，请 Mercy 放行。
  build 复制 `dist/`、笔记 `replays` 列的回放文件（`--replay` 给新的，不给就沿用线上的），重写 `progress.json`（训练机连不上时沿用线上那份），只保留一个 release。
  第 03 节（Mercy 11-14、2026-12-02 修订）：全 8 赛道 720 步 AIOGym Bench 冻结锚点与模型评分用 `python -u scripts/build_h5_v2_refs.py` 在 `baolong` 重算并核验 `anchor_audit` 与 `max_unit_score <= 100`，外部商业仿真用 `python -u -m experiments.external_dynamics.regress` 按同口径（0 = 不动，100 = 因果 oracle MPC）重算，写进笔记 `tables`；5 组动态回放统一用 `python -u -m experiments.shared_rl_view.generate_hflash_site_replays --h5-v2-dir <refs目录> --ckpt <权重> --steps 720 --out-dir experiments/shared_rl_view/site_replays` 直接从 Hflash 冻结考场生成（`sim-{median,level,shift,tep,bsm1}-replay.json`），文件进仓库，发布时逐个 `--replay`；每次换公开权重或更新参照都必须重跑保持最新。各控制器同一装置、同一事件和噪声（第 2 条）。
- 训练进度条（Mercy 11-15）：第 01 节读线上 `train-status.json`，不进 release；Mac 上 `python3 -m monitoring.train_status --push <52 的 ssh 名> --every 600` 每 10 分钟从 `~/colab-runs` 汇总写进线上 release，deploy 切换时把它带到新 release。运行名的白话叫法写在笔记 `train_labels`（按前缀，种子自动加）；新的一类运行先在这里加叫法。
- 遇到里程碑就直接更新网站，不用问用户：P0 结果、验证新低、开训、停止或结束、新任务。
  PR 用 squash 方式直接合并；长期只保留 main。

### 规则与出过的问题

（11-12）旧的任务页签、任务卡、逐族装置回放和训练曲线页签已删（11-13 起第 03 节恢复成绩图和机理装置回放）（Mercy：“这部分已经失去意义了”“把过时内容去掉”），讲它们的原第 5、6、13、14 条随之删去，原文在 git 历史 `7b59029` 的本文件；恢复这类内容前另定规则。

1. **不发布过时内容。**
   - 每块数据要标出所属轮次和数据截止时间。
   - 笔记的 `as_of` 必须晚于当前轮次的 P0 报告。
   - 训练机上出现比笔记里“当前轮次”更新的运行时，build 会报 error 并拒绝。
     同一目录里的变体（如 `<run>/<variant>-seed1`）读作独立一轮 `<run>-<variant>`，同样要先在笔记里写好。
     不是当前轮次的对照运行（如 `v2-*` 各次）在笔记里写 `"role": "side"`，build 不再因它报 error，页面不为它单开页签；结果写进时间线。
   - 不要用 `--allow-stale` 绕过 error，应该先更新笔记。
   - 出过的问题：页面显示上一轮的结论和曲线，没有任何标注。

2. **“对比”只能是同一工况下的不同控制器。**
   - 回放里所有控制器要用同一个场景、同一个噪声种子、同样的公开事件。
   - 选用哪个场景要写明。例如 TEP 回放每类场景取 DMC 成绩处于中位的那个。
   - 出过的问题：旧 TEP 回放把同一个控制器在不同工况下的表现放在一起对比。

3. **只拿同一组场景上的数字相比。**
   - 验证集曲线只和同一验证集上的基线比较（笔记里的 `val_refs`，画成虚线）。
   - P0 数字只和同一套 P0 场景比较。
   - 不同场景集的数字放在一起时，要明确写“只作参考，不是配对结果”。
   - 出过的问题：pH 验证成绩被直接拿去和 pH-P0 参照值比较。

4. **不合格的控制器不能当参照。**
   - 参照必须在同一套 P0 上跑完并有结果文件。
   - 出过的问题：从未达标的工程 MPC，以及从未跑完的旧 TEP Oracle，被当成了基准。

7. **训练状态要写明，到期要更新。**
   - 写在笔记的 `sim_rl`：还没开训 state 是 `pending`，写 `expected_start`；训练中是 `training`，写 `expected_replay`（预计下次更新结论的时间）；跑完或暂停、下一步未定是 `paused`，写 `paused_since`。
   - 过了预计时间 3 小时、或 `paused` 过 12 小时还没更新，build 报 error。状态和徽标颜色要一致：没在训练就不能是 `training`。
   - 出过的问题：pill 写“准备重开”而 state 仍是 training，徽标显示成运行中（11-11）。

8. **页面上的公式与说明要和现行代码一致。**
   - 换了学习器或奖励，旧内容要么改写，要么收进“上一代学习器”的折叠区。
   - 出过的问题：页面上留着过时的奖励公式；训练区 TEP 页签写着早已满足的开训条件。

9. **运行状态要读对。**
   - 运行是否在跑，除了看 `metrics.jsonl`，还要看 `train.log` 的进度行。
   - 手动停掉的轮次要在笔记里标 `"stopped": true`。
   - 出过的问题：正在训练的运行被显示成“已停止”。

10. **数字用四舍五入，不要截断。** 出过的问题：−12.8 被显示成 −12。

11. **中英双语。**
    - 页面上的固定文字都写成 `tr(en, zh)`，少一个参数 TypeScript 就编译不过；build 时 `site_i18n.missing_tr` 查中文为空的调用。
    - 数据文件里显示的文字带 `*_zh` 字段（页面用 `pick` 读），build 时 `site_i18n.missing_zh` 会列出缺的。

12. **发布前在本地预览。**
    - 检查中、英文，以及 1280 px 和 390 px 两种宽度。
    - 页面不能横向溢出，控制台不能有脚本错误（预览环境缺少的数据文件除外）。
    - 运行 `pytest tests/test_site_progress.py`，以及 `npm run build`（含 `tsc` 类型检查）。
    - 上线后在浏览器里看控制台（warning 也看），并用 node 的 `JSON.parse` 解析全部 json；Python 的 json 和 curl 不够，它们接受 `-Infinity`。build 的 `strict_json` 会拒绝 NaN/Infinity，不要绕过。
      出过的问题：训练回报出现一个 -inf，写进 progress.json 后浏览器解析失败，训练区空白约 11 分钟（11-09）。

15. **文字要短，一针见血；手机上要好用。**
    - 状态徽标十几个字；摘要、时间线、表格注释每条一两句，只写结论和关键数字。置信区间、迭代号、场景数这类细节放表格，不在正文重复；生成器的长说明收进“细节”。
    - 390 px 和 360 px 下要可读可操作：流程画面整屏显示、可放大；页签单行滑动；表格只留关键列；不能横向溢出。
    - 只说重点，不要小字解释和多段说明（用户 11-10）：表格注释只显示第一句（`brief`），回放不放生成器长说明，时间线只留 11-08 起、每条一句。
    - 出过的问题：状态、摘要、时间线和参照表注释写成长段落（11-04 用户原话“又臭又长”）；手机上页签折行、流程画面被裁、事件文字被截断。

### 发布时的约束

- 不动训练进程。不删除 `benchmark-runs` 和训练机上 `D:\aiogym2-runs` 的内容。不往 `D:\codebase\AIOGym2\.venv` 安装任何东西。
- 不改用户 Mac 的权限设置；命令被拦时，原样报告被拦的命令和原因。
- 不要让用户做文字确认。
- 服务器 `/home/ubuntu` 下的旧 `aio-*.tar.gz` 未经用户同意不清理。

### 算力、训练主线与 Hflash 仓库同步硬约束（Mercy 2026-11-29 定，12-03 修订）

- **训练路线**：仿真侧全程黑盒前向运行（`torch.no_grad()`），训练只做标准强化学习 / 在线纠偏（Online DAgger / PPO / GRPO / 稠密 Critic 强化学习），不再对仿真器求导。严禁将 `mech-heldout`（14 族）、`contrib_suite`（6 族）或外部 NeqSim / DWSIM 考题掺入训练池。
- **Hflash 公开仓库同步**：凡涉及仿真环境、装置先验、机理库或 benchmark（`hflash/**`、`tests_hflash/**`、`docs/hflash.md`、`docs/aiogym-bench.md` 等）的变更，合并到 `main` 前必须通过 `python -m hflash.bench check` 及 `pytest tests_hflash/test_core_and_engine.py tests_hflash/test_standalone_export.py tests/test_sync_hflash.py`，确保 `.github/workflows/sync-hflash.yml`（或 `scripts/sync_hflash.py`）持续同步更新独立仓库 `M3rcyzzz/Hflash`，长期保持该仓库新鲜度与逐字节纯净。
- **算力与静音铁律**：
  1. **绝不把 Mac 当算力**（Mac 易发烫）：Mac 仅跑 `<1%` CPU 的轻量协调中枢（`diloco_hub`）与监控调度，不在 Mac 上跑任何训练、本地验证或消融评估；
  2. **`guomao` 夜间静音（`00:00–10:30` CST）**：该时段严禁在 `guomao` 上执行任何 GPU 训练或评估，训练任务须内置自动休眠并在 `10:30` 自动唤醒续跑；
  3. 训练、内部验证与消融全部在 Colab 云端卡、`baolong`（24×7）或白天时段 `guomao` 执行。
