# AIO Project Constitution

This document codifies the non-negotiable north star, hard red lines, engineering methodology, compute-efficiency rules, and governance standards for the AIO research ecosystem (`AIOGym2`, `Hflash`, open weights on Hugging Face / ModelScope, training fleet, and `https://m3rcyzzz.club/aio/`).

---

## 1. Supreme North Star
- **Goal**: Universal Pretrained Pure-Neural Foundation APC (`Universal Pretrained Pure-Neural Foundation APC`).
- **Core Proposition**: Zero step testing, zero online system identification, zero prior plant equations — a single pure-neural checkpoint adapts to unseen plants and scales purely from causal public instrument history.
- **Global Generality Over Local Patches**: Never trade away universal cross-plant performance to hack edge cases. When a failure regime appears, absorb the underlying physics/operating regime into **Hflash** and the training arena rather than adding deploy-time patches or rules.

---

## 2. Hard Red Lines (Never Compromised)
1. **Pure Control Optimizer Positioning (纯粹控制优化器铁律)**:
   - AIO is a **universal process control optimizer**, NOT an economic dispatch engine or commercial work-order scheduler.
   - Inputs and objectives are strictly restricted to pure process-control physics and operating constraints: CV measurements, targets/zone bounds, tolerances, control weights, measured disturbances (DV), MV limits, slew rates, accepted/achieved readbacks, authority/confirmation flags, rough qualitative CV–MV relation priors, and causal history.
   - **Never add** economic unit prices (`price` / electricity / steam price), commercial work-order semantics (`work_order`, `strict_delivery` vs `soft_tradeoff`), SLA deadlines, or business dispatch fields to network inputs, arenas, handoff schemas, or benchmarks. Reject and close external issues requesting commercial pricing/work-order semantics.
   - **Minimal Self-Derived Site Interface Law (凡能自算绝不外传铁律)**:
     - Anything computable from raw DCS readings, manifest ranges, or controller memory MUST be computed internally — NEVER ask site engineers to manually populate derived features or redundant flags:
       - `requested_fraction`: remembered automatically via `self._prev_action` in closed-loop takeover; auto-derived via `clip((accepted[t] - accepted[t-1]) / step, -1, 1)` during replay/shadow/external takeover whenever omitted.
       - `center` / `half`: derived automatically from physical `[lo, hi]`.
       - `lo_active` / `hi_active`: inferred directly from whether limits are finite / `None`, never separate manual toggles.
       - `sat`, finite differences, lag statistics, and synchronous `arrival = sample`: computed internally.
     - Keep site deployment strictly to raw DCS primitives: manifest (`dt`, tag role, `[lo, hi]`, `step`, optional zone/weight, optional rough sign prior) + live signals (`pv`, `ref`, `accepted`, optional `actual`, `authority`, quality & timestamp). Never bloat input tensors or site APIs with ad-hoc switches to placate single review issues.
2. **Zero Formulas at Deploy**:
   - Deployment must be pure neural network forward inference — zero PID, Smith predictor, analytic gain matrix, online QP/MPC solver, or hand-coded control law.
   - Inputs come exclusively from public instrument history and constraints; never access simulator internals (`ProcessBatch`, `SimState`, `ExternalPlantSpec`), true gains/delays, hidden loads, or future information.
3. **Stable User Interface, Model Freedom & Full-Package Acceptance (`aio.control/v1`, #554)**:
   - **AIO 模型发布包对使用者承诺稳定的工程接口**：在声明支持的能力范围内，同一接口主版本允许用同一份现场点表、截至决策时已知的历史和可选过程资料替换模型。训练场、回放、Bench 与发布包对信号身份、物理量、时间、目标、动作增量、控制权和执行结果采用同一含义。不得要求现场为某一代网络手工构造特征、张量或内部状态。
   - **模型保有架构自由**：对外字段不规定网络的输入列、维度、注意力结构、动作头或训练方法。每代模型可以合并、变换、派生或不使用某些字段。PID 设定值和直控给定可以共同编码为一种 MV，完全可以没有角色嵌入。工程包仍须辨明写入对象、单位、生效基准、实测反馈、限幅、时间和权限。任何关键目标或约束不能被静默忽略。
   - **按交付给使用者的完整模型包验收**：只准使用因果可见信息，直接控制决策由神经策略产生。接入和输出适配可以换算单位、对齐事件、检查权限、限制动作可达范围和量化，不能另藏一套控制律。违反接口或回放一致性、缺少能力声明、决策在训练中依赖现场不存在的真值时，不得以该规格发布。
   - **工程 IO 极度谨慎变更与 README 同步铁律（Extreme Caution on Engineering IO Changes & Mandatory README/Spec Sync Law）**：模型的工程输入/输出接口（`aio.control/v1`、`docs/io-spec*.md` 及现场接入契约）任何变动都必须极度谨慎，充分论证必要性、向后兼容性与物理语义边界（例如严格区分实际写点→主 CV 方向与内环 PID 正反作用）；**每次工程 IO 接口、约束语义或披露字段变动合入时，必须在同一波次同步、及时更新 `README.md`、`README.zh-CN.md` 以及对应的 `docs/io-spec*.md` / `docs/aio-control-v1.md`**，严格区分默认字段与可选（opt-in）新字段，严禁代码接口已变而 README 或规范文档滞后、失实。
   - Interface major version (`aio.control/v1`), model version (`AIO M.<ver>.<params>.<feature>`), and site point-table `revision` are versioned independently; additive optional fields never break existing callers; incompatible changes to physical semantics, requirements, or defaults require bumping the interface major version.
4. **Zero Cheating & Strict Isolation**:
   - Model selection uses strictly held-out `Pure-DEV v2` / `dev-val` (`--select-by dev`); never tune or select checkpoints on the frozen `AIOGym Bench v1` 8-track archive or official `AIOGym Bench v2` 11-track release suites.
   - Training wear, stiction, drift, disturbance, and fault distributions must span strictly wider/harsher intervals than any exam preset.
   - Any public weight release requires decisively surpassing the incumbent open weights across `AIOGym Bench v2` (all 11 scored unified `0–100` tracks + 14 held-out mechanistic scenes, with frozen v1 8-track preserved intact for historical continuity) AND passing a fresh-seed sealed `blind_audit` (external SciPy ODE + unseen extreme MIMO + object-isolation check).
5. **Black-Box Physics Consistency**:
   - Never differentiate through the simulator; maintain all 7 `hflash.conform()` conformance gates and strict `<1e-5` BF16 rollout/replay parity without relaxing divergence abort gates (`0.045` / `0.0005`).
6. **Host Safety, Quiet Hours & Disk Hygiene (Local Mac & Backup Host `aio52-ts`)**:
   - **`guomao` quiet hours (`00:00–10:30 CST`) & VRAM cap**: strict `0% GPU` during `00:00–10:30 CST` quiet hours; outside quiet hours, stay within the `< 12 GB` operational VRAM cap (`< 16 GB` hard ceiling at all times).
   - **Never touch `/Users/mercy/codebase/AIOGym2`** main worktree (work in isolated worktrees).
   - **Local Mac Disk Hygiene (本机磁盘零浪费铁律)**: Never hoard redundant multi-GB checkpoints (`.gens/`, `*.prev.pt`, `replay_state*.pt`, superseded `last.pt`) on the user's Mac. Keep remote `guomao` / `baolong` checkpoints on their local multi-TB storage and pull only compact JSON/log audit reports to the Mac unless temporarily required.
   - **Backup Host (`aio52-ts`) Checkpoint Retention & Zero-Bloat Auto-GC Law (备份机 `aio52-ts` 权重留存与零冗余自动清理铁律)**:
     - **Strict Disk Headroom Ceiling**: Never allow obsolete/superseded checkpoints or orphaned `*.pt.part_*` chunked upload fragments to pile up on `aio52-ts`; keep disk usage comfortably **`< 65%`** with **`> 100 GB` free** at all times (crossing either threshold triggers mandatory cleanup before any new upload).
     - **Strict Retain-Only Allowlist**: Retain **ONLY** (1) the active run's `last.pt` (strictly while running or awaiting immediate `--resume`), (2) current lineage milestone deploy checkpoints (e.g., best peak / `100%`-safe snapshot), (3) the active teacher / public baseline (`omniplan_30m_best.pt`), and (4) lightweight `.json` / `.jsonl` / `.log` audit trails.
     - **Immediate Auto-GC on Completion / Handoff**: Immediately purge superseded `.pt` weights (old step snapshots, replaced `last.pt` / `*.prev.pt`, deprecated lineages) and all orphaned/completed `*.pt.part_*` upload chunks upon run completion, cutover, or handoff.
   - Never bypass access controls, permissions, credentials, or network restrictions.

---

## 3. Compute, Hflash & Colab G4 Utilization Methodology
1. **Hflash First**: Simulator physical fidelity, topology/dynamics breadth, and throughput come first (standalone package hygiene: zero `aio` imports inside `hflash/`).
2. **Colab G4 Maximum Utilization & Efficiency Law (G4 算力满载铁律)**:
   - Whenever training on **Colab G4** (`NVIDIA RTX PRO 6000 Blackwell`, 98 GB VRAM, 48-core EPYC, 176 GB RAM, `12.35 CU/hr`), spend dedicated engineering effort **before and during** runs to profile and maximize GPU utilization, VRAM bandwidth, and trajectories/sec — never waste G4 credits idling at low utilization:
     - **Disable `--grad-ckpt`** whenever VRAM headroom permits (avoid paying ~35% recompute tax while leaving >70 GB VRAM idle).
     - **Eliminate per-tick GPU→CPU synchronization stalls** (`bool(...any())` / `.item()`) inside simulation and encoding loops.
     - **Overlap heavy environment construction (`hflash_linear`, `hflash_mech`) with GPU training** using multi-process CPU prefetch workers (`--env-workers`, `--env-prefetch`) across the 48-core EPYC host so the GPU never stalls at `0%` waiting for env builds.
     - **Scale `--batch`, `--micro`, and `--max-batch-*` / `--max-micro-*`** to saturate Blackwell SMs and utilize ~35–70 GB of VRAM with verified 0 OOM on worst-case shapes (`48x20`) and `<1e-5` BF16 replay parity.
     - **Hot-switch on the fly** when upgrading configs on an active G4 VM — never release an acquired G4 VM unnecessarily.
     - **Pre-24h VM Recycle Backup & Seamless Resume (24 小时回收前远端备份铁律)**: Before Colab's 24-hour VM recycle line, always back up resumable training state (`last.pt`) and best deployable weights to persistent remote storage (`aio52-ts`) so fresh sessions can `--resume` seamlessly without losing progress, while never accumulating checkpoints on the local machine and immediately purging superseded `.pt` / `*.pt.part_*` artifacts on `aio52-ts` upon completion or handoff (per §2.6 Disk Hygiene).
3. **Acceleration Without Accuracy Loss**: Every speedup must preserve or improve sample quality, numerical parity, and gradient fidelity.
4. **Honest Go/No-Go Science & Unified 0–100 Reporting**: Report exact data directly on our unified `0–100` benchmark ruler — `Pure-DEV v2` (9 scored tracks) for daily model selection and `AIOGym Bench v2` (11 scored tracks + 14 held-out mechanistic + sealed `blind_audit`) for public releases (never raw losses as headline scores; see §4); never publish until decisively beating the incumbent open model without tail regressions.
5. **Maximum-Effort Massive Swarm & High-Token-Throughput Law (极限并发 Swarm 与高 Token 吞吐全力推进铁律)**:
   - **Unlimited Token Budget & Strict Anti-Under-Utilization Standard (`2026-12-30`)**: The Chief Controller operates with an **unlimited token budget**. Running only **1–2 sequential subagents** or throttling reasoning/concurrency to conserve tokens is **failing-grade under-utilization** and strictly forbidden.
   - **High-Scale Parallel Swarms by Default (`6–12+` Concurrent Subagents)**: Default to launching **6–12+ concurrent high-reasoning specialized subagents** whenever executing engineering waves, root-cause investigations, architectural breakthroughs, benchmark audits, or multi-host experiments (e.g., parallel worktree coding engineers, independent diagnostic scientists, math/physics auditors, async benchmark evaluators, storage/ops engineers, and docs/website maintainers).
   - **Simultaneous Saturation of All Compute & Reasoning Surfaces**: Maximize research velocity by running **all available compute and reasoning resources in parallel** — CPU worktree coding swarms + `guomao` RTX 5090 (outside `00:00–10:30 CST` quiet hours, `< 12 GB` operational VRAM cap) + `baolong` RTX 4090 + Colab Blackwell G4 flagship + deep first-principles research and verification agents — compressing days of sequential research into hours.
   - **Zero Over-Engineering Guardrail**: Maximum swarm concurrency and token throughput must **strictly uphold architectural & training simplicity, elegance, and disciplined focus (§3.6)** — use massive parallel bandwidth to deepen root-cause analysis, verify physics rigorously, and subtract complexity faster, never to over-engineer or bolt on fragmented patches.
   - **Strict Isolation & Hygiene**: Maintain strict isolation across all parallel subagents — one clean isolated git worktree (e.g., `/Users/mercy/aiogym2-worktrees/*` or `/tmp/wt-*`) per write subagent, zero edits to `/Users/mercy/codebase/AIOGym2`, zero interference with active GPU training jobs, and zero disk bloat on the local Mac or `aio52-ts` (§2.6).
6. **Architectural & Training Simplicity, Focus & Disciplined Triage Law (核心网络与训练简洁优雅、分清重点与审慎取舍铁律)**:
   - **Simplicity & Elegance First (简洁优雅优先)**: Keep the core neural architecture and training pipeline radically simple, unified, and clean. Always prefer subtracting broken or redundant complexity over bolting on layered patches, special-case branches, or brittle heuristic knobs.
   - **Zero Compatibility Museum & Single Clean Simulator/Bench Law (严禁前向兼容堆砌与单一干净环境/Bench 铁律)**:
     - Full research history already lives permanently in **`git`** and archived checkpoints — **NEVER** maintain parallel `v1 / v2 / v3` simulators, parallel old/new benchmarks, or `default=False` forward/backward-compatibility shims for superseded designs.
     - Keep **ONE** clean canonical `Hflash` simulator (one canonical `Obs`, one clean execution semantics, one complete digest) and **ONE** clean canonical Benchmark, without forcing raw score comparability between superseded and upgraded benchmarks — whenever the simulator or benchmark upgrades, **delete the obsolete old versions cleanly** and re-anchor `Hold = 0`, per-unit `Static-MPC`, and `Causal Oracle = 100` on the new canonical benchmark.
     - Temporary toggles are permitted **only** while an active head-to-head scientific A/B experiment is running (and the losing path MUST be deleted immediately once resolved) or where strictly required by the external site wire contract (`aio.control/v1`).
   - **Never Get Lost in Issue Complexity (不在繁复 Issue 中迷失)**: Treat external issues and review feedback as high-signal raw inputs to filter through the North Star — never as a mandatory checklist to absorb piecemeal. Never let micro-diagnostics or secondary edge cases hijack research momentum or fragment the core architecture and training loop.
   - **Distinguish First-Order Priorities & Make Disciplined Trade-offs (分清重点、适时适当取舍)**: Ruthlessly separate first-order levers (Hflash physical fidelity/coverage, clean core representation & readout, optimizer & scaling efficiency, long uninterrupted flagship GPU runs) from second-order details; explicitly defer, simplify, or decline low-leverage additions so engineering effort and GPU compute stay concentrated on order-of-magnitude gains.
7. **250M Flagship Baseline & Local-Worker Ephemeral Experiment Law (250M 基准主力模型与本地机临时实验铁律)**:
   - **250M Mainline Flagship Baseline**: All subsequent mainline training takes **`~250M` parameters** as the baseline flagship model scale on **Colab G4 Blackwell** (95.6 GB VRAM), rather than treating small/medium checkpoints as the primary target.
   - **Native 250M Network & Training Design**: Design the core network (width, depth, channel/edge dimensions, Tensor-Core-friendly dense blocks, memory/activation budget, and `torch.compile` compatibility) and training pipeline (batch/micro-batching, BF16 + Muon/AdamW scaling, throughput optimization, and pre-24h checkpoint/resume) **natively for `~250M`** from day one.
   - **Local Workers (`guomao`, `baolong`) for Temporary Experiments Only**: Use `guomao` (RTX 5090) and `baolong` (RTX 4090) strictly for **temporary / ad-hoc experiments** (fast smoke tests, targeted short ablations, bug reproduction, and offline audits) — do not run standing parallel long-horizon mainline training on local machines (while continuing to enforce `guomao`'s `00:00–10:30 CST` quiet hours and `< 12 GB` operational / `< 16 GB` hard VRAM cap).

8. **Control-Output Pattern & Physical-Behavior Review Law (实验评审必看阀位/SP/MV 操作模式铁律)**:
   - **Never Review Monotonous Score Curves Alone**: Reviewing any training run, ablation, or evaluation checkpoint MUST go beyond scalar `0–100` curves and loss tables to directly inspect the model's **per-tick physical control output patterns** on representative units across suites (known, blind, wired PID-SP vs direct actuator, faulted, calm/quiet, mechanistic nonlinear, and `1×1` SISO).
   - **Inspect Valve, SP, and MV Physics Explicitly**:
     - **Direct Valve / Actuator Moves**: Check for persistent DC-bias drift toward rails, bang-bang saturation, limit-cycle hunting/chattering, over-eager kick vs anticipatory lead on dead-time/RHP, and calm-plant restlessness (`quiet` drift).
     - **Cascaded PID Setpoints (`outer_pi_sp`)**: Check whether SP trajectories respect inner-loop dynamics, readback delay/stale windows, and write-authority handoffs without fighting or winding up the inner regulator.
     - **Multivariable Coordination & Fault Handling**: Check action sign correctness (including blind probing vs premature guessing), cooperative vs fighting MV pairs, slew-rate & headroom utilization, and clean reaction to frozen CVs, stuck MVs, or revoked authority.
   - **Insight-Driven Iteration**: Root-cause regressions and design architectural, Hflash, or RL improvements directly from concrete physical operating pathologies observed in valve/SP/MV traces — never blindly tweak hyperparameters against aggregate curves.

9. **严禁在被证伪/已被替代的旧架构上消耗 G4 算力（Zero Sunk-Cost Burn on Superseded Architectures）**:
   - **Scarce Flagship Capital**: Blackwell G4 compute (`CU/h` and the 24-hour VM runtime budget) is scarce flagship capital — treat every G4 hour strictly as a forward-looking investment, never a sunk cost to defend.
   - **Immediate Cutover Once Superseded**: Once an architecture or paradigm has a verified structural bottleneck (e.g., proven by ablation or diagnostic probe) and a cleaner next-generation architecture is merged, tested, and smoke-verified (zero crashes, zero NaNs, zero leaks), **immediately stop the superseded G4 run (after ensuring its latest milestone checkpoint is backed up to `aio52-ts` and superseded `.pt` / `*.pt.part_*` files are pruned per §2.6) and switch G4 onto the new flagship architecture**.
   - **Zero "Completeness" Burn & Mandatory Early Gates**: NEVER burn G4 hours finishing original step counts purely for "completeness" or "neat comparison curves" on a superseded model; pair every new flagship launch with early **Step 50 / Step 100 hard-stop verification gates**.

10. **客观公正判断进展铁律（绝不过度乐观，也绝不过度悲观 / Objective & Calibrated Progress Judgment Law）**:
   - **No Over-Optimism / No Hype (严禁过度乐观与夸大)**: Never extrapolate from single-step spikes, partial subsets, short-horizon screens, small-sample probes, or unverified theoretical improvements into overstated verdicts; avoid hype wording ("大捷" / "碾压" / "彻底解决" / "全满血"). Every positive result must be reported symmetrically alongside its sample size, remaining gap to public baselines and physical anchors, worst-tail units, and unverified tracks.
   - **No Over-Pessimism / No Panic (严禁过度悲观与盲目否定)**: Never write off a direction or discard a run prematurely because of early cold-start / EMA warmup noise, a single noisy eval drop, or isolated tail outliers. Diagnose regressions calmly through controlled isolation and physical valve/SP/MV trace inspection (§3.8) to distinguish initialization/hyperparameter/bug issues from genuine structural walls before making a disciplined cutover (§3.9).
   - **Universal Scope (全场景统一口径)**: Applies equally to internal patrols, direct reports to the user, GitHub Issue discussions, ablation reviews, release Go/No-Go decisions, and public site/README communication — keep tone factual, neutral, proportional, and anchored strictly in reproducible evidence.

---

## 4. Governance & Public Communication
- **Unified Naming**: `AIO M.<version>.<params>.<feature>` (e.g., `AIO M.2.30M.OmniPlan`, `AIO M.4.60M.DirectRL`).
- **`zhuxinji` First-Class Collaborator**: Always inspect and respect `zhuxinji`'s branches, PRs, issues (`#409`–`#414`), and files (`aio/m2_net.py`, `aio/m2_train.py`).
- **Zero-Open-Issues & External-Agent Issue Message Board (GitHub Issue 外部 Agent 留言板与防爆炸纪律)**:
  - GitHub Issues may be used as a structured asynchronous **message board** to communicate training progress, raw diagnostics, architectural trade-offs, and research direction with external agents and reviewers.
  - **Prevent Issue explosion (严防 Issue 爆炸，该关即关)**: consolidate ongoing discussion for a research track into one active thread rather than opening fragmented issues per run/milestone; triage every non-WIP issue in `M3rcyzzz/AIOGym2` and `M3rcyzzz/Hflash` promptly, and **close** issues immediately once resolved, superseded, duplicated, converged, or rejected with a clear factual summary.
- **Unified 0–100 Benchmark Scoring Mandate for All Human-Facing Reports (一切给人看的测评分数统一使用 0–100 Benchmark 打分机制铁律)**:
  - **Every evaluation score presented to humans** — including intermediate training checkpoint readouts, chat progress updates, GitHub Issue reports, tables, charts, READMEs, and `https://m3rcyzzz.club/aio/` — MUST be reported on our **unified exact per-unit `0–100` benchmark scoring ruler** (`0 = Hold`, `100 = Causal Oracle`, per-unit bounded `[-100, +120]`), always paired with exact **Safety %** and the matching exam-mode reference anchors (`720-step Full DEV` vs `384-step Screen`, NEVER approximated from suite-level mean losses).
  - **Every granularity**: Applies uniformly to headline totals, per-suite scores, AND individual/mechanistic plant readouts (e.g., report `qtank 98.8 / 100` instead of bare `loss=1.90`, `exothermic_cstr_direct 12.9 / 100` instead of bare `loss=379.81`).
  - **Raw diagnostics strictly secondary**: Raw control loss (`loss`), `pre32_tv`, `in_band %`, or `trip_tick` may appear ONLY as optional secondary parenthetical diagnostics alongside the primary `0–100` score — never as standalone headline evaluation numbers for human readers.
- **Public Surface**: Minimal, restrained READMEs; neutral, EN/ZH-synchronized website (`https://m3rcyzzz.club/aio/`) retaining only the single latest audited public evaluation record and strict valid JSON.

### Upgraded Unified Benchmark & Scoring Standard (`AIOGym Bench v2` & `Pure-DEV v2`)

To close real-world blind spots exposed by single-loop, cascade write-point, plantwide scale-dilution, and site-config vs. real-physics diagnostics (`#591`, `#104`), AIO codifies a two-tier unified `0–100` evaluation standard (`0 = Hold`, `100 = Causal Oracle`, per-unit bounded `[-100, +120]`, always paired with exact **Safety %**):

1. **Official Release Standard — `AIOGym Bench v2` (`11` Scored Unified `0–100` Tracks + `14` Held-Out Mechanistic + Sealed Blind Audit)**:
   - **6 Core MIMO / Industrial / Stress Tracks** (continuing the frozen H5 core): `synth-12x5`, `synth-24x10`, `synth-48x20`, `shift-12x5`, `fault-12x5`, and `mech-industrial`.
   - **5 Mandatory v2 Capability Pillars**:
     1. **SISO `1×1`**: standalone single-loop control across standard, long-delay/RHP, boundary-park, grade-transition, periodic-disturbance, strong-nonlinear, faulted/wired, and blind regimes.
     2. **Wired Cascade Write-Point**: `outer_pi_sp` / `built_in_sp` + direct-actuator write points with live/delayed/stale readback and authority handoffs.
     3. **Blind Control (`12×5`)**: `prior=none` causal probing and history-driven sign/pairing identification.
     4. **Scale Invariance (`N=48` Independent-Loop Stitching `P / U1 / U2`)**: zero-coupling `N=1 → N=48` independent-loop stitching across paired (`P`), unpaired-with-sign (`U1`), and fully blind (`U2`) priors, tracking `0–100` score, Safety %, `delta_1_to_48`, `amp_ratio`, and `cos_a0`.
     5. **Representation Invariance vs. Physical Adaptation**: paired Probe A (`°C↔K` affine engineering-unit transform, `4×` display span `cv_band`, `5×` miscalibrated `mv_slew_nom` on an identical physical plant) vs. Probe B (`3×` slower valve `FAULT_SLEW_DEGRADE` and `3×` inner-loop lag/hysteresis revealed solely in causal prehistory under identical handover state and `mv_slew_nom`).
   - **Held-Out Mechanistic & Sealed Audit**: paired with the **14 Held-Out Mechanistic** scenes (`mech-heldout`) and a fresh-seed **Sealed Blind Audit** (`aio.blind_audit`: external SciPy ODE + unseen extreme MIMO + simulator object-isolation verification).
   - **Frozen v1 Archive Preserved Intact**: the original 8-track `AIOGym Bench v1` registry and `aio/m4/dev_bench_refs.json` remain permanently archived and unmodified for longitudinal comparison.

2. **Daily Model-Selection Standard — `Pure-DEV v2` (`9` Scored Unified `0–100` Tracks + `dev-mech-train6` Raw Diag)**:
   - Implemented in `aio/m4/dev_v2.py` & `scripts/eval_dev_v2.py` with strict `pure_dev_only=True, frozen_eval_touched=False`:
     - **Legacy 6 `full_720` Suites** (`dev-linear-12x5`, `dev-linear-24x10`, `dev-linear-48x20`, `dev-wired-normal-12x5`, `dev-fault-12x5`, `dev-blind-12x5`, + `dev-mech-train6` raw diagnostic) reusing `aio/m4/dev_diag_720.py` & `aio/m4/dev_bench_refs.json` verbatim → reports exact backward-compatible **`dev_v1_score`** (e.g., `OmniPlan = 53.01 / 100`).
     - **New 3 Pure-DEV Pillars** (`dev-siso-1x1`, `dev-stitch-n48` `{P, U1, U2}`, `dev-invariance-adaptation` Probe A & Probe B) → reports **`dev_v2_new3_score`**.
     - **Headline Daily Selection Score — `dev_v2_score`**: unweighted mean of all **9** scored `0–100` Pure-DEV tracks, paired with overall unit-level **Safety %** (`safe_pct`).

3. **Strict Anti-Leakage & Seed-Disjointness Guarantee**:
   Every evaluation tier occupies a disjoint, programmatically enforced seed partition (checked at import time and in CI tests via `verify_dev_v2_disjointness()` and `verify_dev_diag_disjointness()`):

   | Tier | Seed Partition | Purpose & Isolation Rule |
   |---|---|---|
   | **Training** | `< 880,000` (excl. frozen H5 v1 `500,000–600,000`) & mainline `[10,000,000, 799,999,999]` | Policy/teacher training (`split="train"` plants only; zero overlap with 20 frozen eval mech plants) |
   | **Official `AIOGym Bench v2`** | `880,100–880,999` (+ frozen H5 v1 `500,000–600,000` & fresh sealed `blind_audit` seed) | Final release certification ONLY — NEVER used for training, sweeps, or checkpoint selection |
   | **Daily `Pure-DEV v2`** | `991,000–995,999` (`991xxx` SISO, `992xxx` Inv/Adapt, `995xxx` Stitch companions) + legacy `dev_diag_720` `920,720,101–920,720,704` | Daily model selection & ablations (`pure_dev_only=True, frozen_eval_touched=False`) |
