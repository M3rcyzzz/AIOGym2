#!/usr/bin/env python3
"""Flagship Blackwell G4 + Local Worker CLI for M.5 Fork Search + Iterative Self-Distillation.

Trains `M5Policy` via real-Hflash Sampled-MuZero Fork Search + Improvement-Weighted
Self-Distillation + DreamerV3 Symlog TwoHot Value Head + Periodic Reanalyze
(ZERO PPO, ZERO GAE, ZERO MPC teacher, ZERO frozen-eval leakage!).

Examples:
  # Blackwell G4 flagship run (zero-compromise defaults: gated_linear + learned_gated, BF16):
  python scripts/train_m5_search.py --out runs/m5_search_g4 --size small --iters 2000 --device cuda

  # Local 16 GB worker run (lighter replay & batch budgets):
  python scripts/train_m5_search.py --out runs/m5_search_local --size small --batch-size 16 \
      --replay-capacity 512 --reanalyze-batch 12 --grad-ckpt --iters 500 --device cuda

  # Resume from explicit checkpoint or <out-dir>/last.pt:
  python scripts/train_m5_search.py --out runs/m5_search_g4 --resume runs/m5_search_g4/last.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.core_v5 import M5_SIZES
from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES
from aio.m5_search.engine import SearchDistillConfig, train_m5_search


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "AIO M.5 Sampled-MuZero Real-Hflash Fork Search + Iterative Self-Distillation CLI "
            "(Zero PPO, Zero GAE, Zero MPC Teacher, Zero Frozen-Eval Leakage)"
        )
    )
    ap.add_argument(
        "--out",
        "--out-dir",
        dest="out_dir",
        type=str,
        default="runs/m5_search",
        help="Run output directory for config.json, metrics.jsonl, eval_history.jsonl, and checkpoints",
    )

    ap.add_argument(
        "--v4-flagship",
        action="store_true",
        default=False,
        help=(
            "Enable full V4.1 Search-Distill flagship suite (EMA collection/reanalyze, per-update EMA, "
            "beta_ema=0.05, zero fresh-mix whiplash, single-applied gentle age decay hl=40, best-winner "
            "dense chunks incl. calm-hold parity, adaptive delay/RHP horizon, 4-knot diff proposal, "
            "pruned worlds, lazy hist_ring, FP32 clip, offset0 reuse, tail refresh x2, mixed 1/4-seg "
            "streams, wired parity jitter, TF32); any explicit CLI flag overrides the preset"
        ),
    )
    ap.add_argument(
        "--v42-flagship",
        action="store_true",
        default=False,
        help=(
            "Enable full V4.2 Search-Distill flagship suite (all V4.1 EMA/stabilization/speed wins PLUS "
            "Full-Horizon Hold strictly on Candidate 1, calm-hold zero-mixture concentration, "
            "diff-proposal calm guard, soft top-3 'mixture' distillation at pure tau=0 M=1, and "
            "chunk_omega_decay=0.40 when --dense-chunk-len > 1); any explicit CLI flag overrides the preset"
        ),
    )
    ap.add_argument(
        "--v43-flagship",
        action="store_true",
        default=False,
        help=(
            "Enable complete V4.3 pure-neural flagship suite combining ALL V4.2 wins PLUS "
            "PR-1 (compact candidate bank, urgency coord, physics-safe adaptive compute alloc), "
            "PR-2 (targeted Reanalyze + 20%% random audit + adaptive cadence), "
            "PR-3 (IntentWorkingMemory in M5Policy), and "
            "PR-4 (same-prefix paired persist-vs-revise counterfactual distillation: "
            "closed-loop midpoint-verified Branch P M=6/10 + 4-shock readback surprise Branch R, "
            "lambda_revise=0.40), and PR-5 (symmetric hold-to-act wakeup counterfactual Branch W "
            "at 0.50/0.50 revise/wakeup split + cross-combination stratified long-horizon allocation); "
            "any explicit CLI flag overrides the preset"
        ),
    )

    # Architecture (Blackwell G4 flagship defaults)
    ap.add_argument("--size", type=str, default="small", choices=tuple(M5_SIZES.keys()), help="M.5 model tier")
    ap.add_argument(
        "--temporal-mode",
        type=str,
        default="gated_linear",
        choices=("gru_ms", "gated_linear"),
        help="Per-channel temporal backbone (default: 'gated_linear')",
    )
    ap.add_argument(
        "--pair-mem-mode",
        type=str,
        default="learned_gated",
        choices=("fixed_stats", "learned_gated"),
        help="Pair memory representation (default: 'learned_gated')",
    )
    ap.add_argument(
        "--use-intent-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4.3 per-MV IntentWorkingMemory inside M5Policy (default: False; --v43-flagship: True)",
    )
    ap.add_argument("--window", type=int, default=128, help="Temporal history window length")
    ap.add_argument("--patch", type=int, default=8, help="Temporal patch size (divides window)")
    ap.add_argument("--refresh", type=int, default=8, help="Slow context refresh cadence")
    ap.add_argument("--deadband", type=float, default=0.0, help="Optional output deadband (default 0.0)")
    ap.add_argument("--sigma-min", type=float, default=0.15, help="Lower bound on per-MV policy std")
    ap.add_argument("--sigma-max", type=float, default=0.35, help="Upper bound on per-MV policy std")
    ap.add_argument(
        "--temporal-transformer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable patched Temporal + Spatial Transformer",
    )
    ap.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient checkpointing in slow Transformer & AxialPairMix blocks (OFF by default on G4)",
    )
    ap.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable CUDA BF16 autocast (default: ON on CUDA, OFF on CPU)",
    )

    # Multi-domain Hflash episodes & shape-adaptive batch sizes
    ap.add_argument(
        "--batch-size",
        "--batch",
        dest="batch_size",
        type=int,
        default=48,
        help="Base episode batch size on 12x5 plants (default: 48 for Blackwell G4)",
    )
    ap.add_argument("--max-batch-24", type=int, default=32, help="Max batch size on 24x10 linear plants")
    ap.add_argument("--max-batch-48", type=int, default=16, help="Max batch size on 48x20 linear plants")
    ap.add_argument("--max-batch-mech", type=int, default=24, help="Max batch size on standard mechanistic plants")
    ap.add_argument("--max-batch-mech-heavy", type=int, default=12, help="Max batch size on heavy nx>=40 / DAE mech plants")
    ap.add_argument("--max-batch-comp", type=int, default=16, help="Max batch size on compositional mech plants")
    ap.add_argument("--max-batch-mother", type=int, default=12, help="Max batch size on train mother-graph plants")
    ap.add_argument(
        "--episode-steps",
        "--steps",
        dest="episode_steps",
        type=int,
        default=192,
        help="Closed-loop rollout ticks per collected segment/episode (default: 192)",
    )
    ap.add_argument(
        "--stream-segments",
        type=int,
        default=None,
        help="Number of consecutive episode_steps segments per persistent streaming episode (default: 1; --v4-flagship: 4)",
    )
    ap.add_argument(
        "--stream-pool-size",
        type=int,
        default=4,
        help="Round-robin pool size of persistent CPU-parked multi-segment streaming episodes",
    )
    ap.add_argument("--max-prehistory", type=int, default=96, help="Maximum warm handover prehistory ticks")
    ap.add_argument(
        "--use-work-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed wired/unwired HflashWorkOrder compilation during training",
    )
    ap.add_argument(
        "--use-mother-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include TRAIN_MOTHER_TOPOLOGIES mother-graph episodes when available",
    )
    ap.add_argument(
        "--guard-mode",
        type=str,
        default="adaptive_fast",
        choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"),
        help="Hflash ODE solver guard mode",
    )
    ap.add_argument("--env-workers", type=int, default=0, help="Async CPU ProcessPool prefetcher workers")
    ap.add_argument("--env-prefetch", type=int, default=16, help="Max prefetched Hflash batches in flight")

    # Fork Search hyperparameters
    ap.add_argument("--n-candidates", type=int, default=24, help="Number of joint candidate action sequences K per fork")
    ap.add_argument("--cem-rounds", type=int, default=1, help="CEM refinement rounds per fork search")
    ap.add_argument("--macro-len", type=int, default=4, help="Macro action chunk length L in fork search")
    ap.add_argument("--horizon-ticks", type=int, default=48, help="Real-Hflash fork lookahead rollout ticks")
    ap.add_argument("--n-forks-per-ep", type=int, default=6, help="Number of diverse fork anchor ticks per episode")
    ap.add_argument("--n-belief-worlds", type=int, default=2, help="Number of belief-set worlds W per fork search")
    ap.add_argument("--max-bootstrap-weight", type=float, default=0.5, help="Upper bound on TwoHot tail bootstrap weight")
    ap.add_argument(
        "--persistent-shift",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use closed-loop exponentially-decayed persistent policy shifts in fork search",
    )
    ap.add_argument("--shift-decay-rho", type=float, default=0.85, help="Exponential decay factor rho for persistent shift search")
    ap.add_argument("--shift-len", type=int, default=12, help="Persistent shift horizon length L_shift in ticks")
    ap.add_argument("--guided-rollout-prob", type=float, default=0.75, help="Probability an episode executes search-guided persistent shift rollout on seg 0")
    ap.add_argument(
        "--late-segment-guided-prob",
        type=float,
        default=0.0,
        help="Probability of search-guided trajectory override on late segments seg_idx >= 1 (default: 0.0 = 100%% pure student side-branch DAgger)",
    )
    ap.add_argument(
        "--belief-grad-proposal",
        "--use-belief-grad-proposal",
        dest="use_belief_grad_proposal",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable training-only belief-averaged short-horizon differentiable Hflash gradient candidate proposals (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--diff-grad-horizon",
        type=int,
        default=None,
        help="Base causal horizon H_grad for belief-averaged gradient proposals (default: 12; --v4-flagship: 20)",
    )
    ap.add_argument("--diff-n-grad-steps", type=int, default=1, help="Number of local gradient refinement steps per belief-grad candidate")
    ap.add_argument(
        "--diff-step-scales",
        type=str,
        default="0.15,0.35,0.65",
        help="Comma-separated step scales eta for belief-grad candidate slots (e.g. '0.15,0.35,0.65')",
    )
    ap.add_argument(
        "--diff-policy-continuation",
        dest="diff_policy_continuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Roll frozen policy continuation mu_pi(j) inside belief-grad nominal causal rollout (default: False; --v4-flagship: True)",
    )

    # V4 / V4.1 / V4.2 Search & Distillation Upgrades (all legacy defaults 100% backward-compatible)
    ap.add_argument(
        "--distill-target-mode",
        type=str,
        default=None,
        choices=("mixture", "best", "expected_target"),
        help="Policy distillation target mode: soft top-3 'mixture', V4.1 'best', or 'expected_target' (default: 'mixture'; --v4-flagship: 'best'; --v42-flagship: 'mixture')",
    )
    ap.add_argument(
        "--dense-chunk-len",
        type=int,
        default=None,
        help="Winner mini-replay dense closed-loop trajectory chunk length M (default: 1; --v4-flagship: 8, scales to 12 on long_delay; --v42-flagship: 1)",
    )
    ap.add_argument(
        "--chunk-omega-decay",
        type=float,
        default=None,
        help="Exponential temporal decay omega^tau across dense chunk ticks M > 1 (default: 0.92; --v4-flagship: 0.92; --v42-flagship: 0.40)",
    )
    ap.add_argument(
        "--full-horizon-hold",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Evaluate side-by-side Full-Horizon Hold ('hold_full', Candidate 1, exec_len=h_roll_eff on non-blind, exec_len=1 on blind) and 1-Step Hold ('hold_1step', exec_len=1 then hand back to pi_old) at zero extra K cost while keeping pi_old continuation on active candidates (default: False; --v42-flagship: True)",
    )
    ap.add_argument(
        "--calm-hold-zero-mixture",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Concentrate soft 'mixture' weights 100%% onto Candidate 1 (a=0) when Full-H Hold wins a calm plant or dominates the runner-up (default: False; --v42-flagship: True)",
    )
    ap.add_argument(
        "--diff-calm-guard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Guard diff_proposal against fabricating tail-drift counter-shoves on already-calm units while preserving active-error multi-knot search (default: False; --v42-flagship: True)",
    )
    ap.add_argument(
        "--compact-candidate-bank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4.3 domain-aware compact candidate bank (K_lin=12, K_lin_wired=14, K_ndiff=16) preserving all anchors + urgency-targeted coord MV selection (default: False)",
    )
    ap.add_argument(
        "--urgency-coord",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4.3 urgency-targeted single-MV coord selection using public |prior|*|err_eff|*(cv_weight+0.5)*auth (default: auto True with --compact-candidate-bank, else False)",
    )
    ap.add_argument(
        "--adaptive-compute-alloc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4.3 physics-safe adaptive horizon allocation (Tier 0 calm K=4 at full H_phys_settle, Tier 1 fast linear H in [32,48], Tier 2 post-H_no_prune tail narrowing, fast/slow split, dead-branch early exit; default: False; --v43-flagship: True)",
    )
    ap.add_argument(
        "--persist-revise-distill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4.3 same-prefix paired Persist-vs-Revise counterfactual distillation (closed-loop midpoint-verified Branch P + 4-shock readback surprise Branch R; default: False; --v43-flagship: True)",
    )
    ap.add_argument(
        "--persist-chunk-len",
        type=int,
        default=None,
        help="Compact Branch P verified persist chunk length on nominal plants (default: 6)",
    )
    ap.add_argument(
        "--persist-long-delay-chunk-len",
        type=int,
        default=None,
        help="Branch P verified persist chunk length on long-delay plants (default: 10)",
    )
    ap.add_argument(
        "--persist-midpoint-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable closed-loop midpoint re-decision verification at tau_r=min(4, M_P//2) on Branch P (default: True)",
    )
    ap.add_argument(
        "--revise-counterfactual-prob",
        type=float,
        default=None,
        help="Probability of generating Branch R counterfactual readback surprise on eligible active forks (default: 1.0; --v43-flagship: 0.50)",
    )
    ap.add_argument(
        "--wakeup-counterfactual-prob",
        type=float,
        default=None,
        help="Probability of generating Branch W hold-to-act wakeup counterfactuals on eligible hold/calm forks (default: 0.0; --v43-flagship: 0.50)",
    )
    ap.add_argument(
        "--revise-tail-len",
        type=int,
        default=None,
        help="Branch R post-shock corrective rollout tail length M_R_tail (default: 3)",
    )
    ap.add_argument(
        "--lambda-revise",
        type=float,
        default=None,
        help="Contrastive Branch R revision loss weight lambda_revise (default: 0.40)",
    )
    ap.add_argument(
        "--adaptive-horizon",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable strictly causal Art. 3 blind-invariant delay/RHP adaptive horizon sizing (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--max-adaptive-horizon",
        type=int,
        default=None,
        help="Upper bound on adaptive rollout horizon H_roll_eff (default: 144)",
    )
    ap.add_argument(
        "--max-adaptive-diff-horizon",
        type=int,
        default=None,
        help="Upper bound on adaptive differentiable proposal horizon H_diff_eff (default: 136)",
    )
    ap.add_argument(
        "--diff-multi-knot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4 4-knot shared lead-lag differentiable proposal plans (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--diff-shared-path-steps",
        type=int,
        default=None,
        help="Shared optimization steps for multi-knot lead-lag proposal (default: 3)",
    )
    ap.add_argument(
        "--prune-collapsed-worlds",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Safely prune collapsed sister worlds W -> 1 when every unit has collapsed onto w=0 (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--lazy-hist-ring",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable bit-exact lazy circular hist_ring staging in rollout step_act (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--fast-fp32-clip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use FP32 fast path for normalized search write-auth clipping (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--reuse-offset0-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse offset=0 policy step & state across candidates in search rollouts (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--search-tail-refresh-mult",
        type=int,
        default=None,
        help="Refresh cadence multiplier strictly on long rollout tails offset >= plan_len when H_eff >= 80 (default: 1; --v4-flagship: 2)",
    )
    ap.add_argument(
        "--collect-with-ema",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use EMA deploy policy (self.ema_policy) for rollout collection, fork search, and Reanalyze (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--ema-step-per-iter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Step EMA deploy policy ONCE per iteration instead of once per distill update (default: False; --v4-flagship: False)",
    )
    ap.add_argument(
        "--policy-age-half-life",
        type=float,
        default=None,
        help="Policy staleness half-life in iterations for un-reanalyzed replay targets (default: 0.0=disabled; --v4-flagship: 40.0)",
    )
    ap.add_argument(
        "--max-policy-age-iters",
        type=int,
        default=None,
        help="Age threshold in iterations beyond which un-reanalyzed policy targets are heavily damped (default: 35)",
    )
    ap.add_argument(
        "--fresh-mix-frac",
        type=float,
        default=None,
        help="Fraction of each distillation update drawn from current-iteration fresh trajectories (default: 0.0; --v4-flagship: 0.0)",
    )
    ap.add_argument(
        "--long-stream-prob",
        type=float,
        default=None,
        help="Probability a newly opened streaming slot runs full stream_segments vs 1 segment (default: 1.0; --v4-flagship: 0.333)",
    )
    ap.add_argument(
        "--prioritize-long-cross",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable per-shape stratified linear family deck and budget-neutral priority long-horizon allocation for large/delay/fault/wired cross-combinations (default: False; --v43-flagship: True)",
    )
    ap.add_argument(
        "--jitter-wired-fork-parity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Add deterministic {0, +1} parity jitter on wired batches so period_ticks=2 closed ticks are trained (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--allow-tf32",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow CUDA TF32 matmul/cuDNN Tensor Cores when BF16 is enabled (default: False; --v4-flagship: True)",
    )
    ap.add_argument(
        "--compile",
        dest="compile_policy",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable policy.compile_modules(mode='default', dynamic=True) on CUDA (default: False; --v4-flagship: False)",
    )

    # Off-policy replay & periodic Reanalyze
    ap.add_argument("--replay-capacity", type=int, default=2048, help="Max items in prioritized SearchReplayBuffer")
    ap.add_argument("--max-prefix-len", type=int, default=128, help="Max causal obs_prefix ticks stored per replay item")
    ap.add_argument(
        "--reanalyze-store-frac",
        type=float,
        default=0.35,
        help="Fraction of fork items retaining 1-unit CPU (ProcessBatch, SimState) snapshots for Reanalyze",
    )
    ap.add_argument("--reanalyze-every", type=int, default=10, help="Periodic Reanalyze cadence in iterations (0 disables)")
    ap.add_argument("--reanalyze-batch", type=int, default=24, help="Number of stale items to Reanalyze per cycle")
    ap.add_argument("--reanalyze-min-age", type=int, default=3, help="Minimum iteration age before item is eligible for Reanalyze")
    ap.add_argument(
        "--targeted-reanalyze",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable V4.3 zero-simulator pre-screened decision-flip Targeted Reanalyze + disjoint Random Audit slice (default: False; --v43-flagship: True)",
    )
    ap.add_argument(
        "--reanalyze-audit-frac",
        type=float,
        default=None,
        help="Disjoint Random Audit fraction of reanalyze-batch for unbiased missed-correction rate telemetry (default: 0.20)",
    )
    ap.add_argument(
        "--reanalyze-adaptive-cadence",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable self-regulating Reanalyze cadence backoff/snap-back based on targeted decision-change rate (default: False; --v43-flagship: True)",
    )
    ap.add_argument("--priority-floor", type=float, default=0.25, help="Floor sampling priority preserving calm/normal states")

    # Improvement-weighted self-distillation & optimization
    ap.add_argument("--distill-updates", type=int, default=12, help="Off-policy distillation gradient updates per iteration")
    ap.add_argument("--distill-batch-size", type=int, default=32, help="Replay batch size per distillation update")
    ap.add_argument("--prefix-grad-len", type=int, default=None, help="Causal prefix ticks carrying gradient into encoders (default: 16; --v43-flagship: 8)")
    ap.add_argument("--lr", type=float, default=2e-4, help="Peak AdamW learning rate")
    ap.add_argument("--lr-min-ratio", type=float, default=0.15, help="Cosine final LR ratio")
    ap.add_argument("--warmup-frac", type=float, default=0.04, help="Linear LR warmup fraction")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip")
    ap.add_argument("--ema-tau", type=float, default=0.05, help="EMA deploy actor smoothing rate")
    ap.add_argument("--w-val", type=float, default=0.25, help="DreamerV3 TwoHot value loss weight")
    ap.add_argument(
        "--beta-ema",
        type=float,
        default=None,
        help="Gentle EMA trust-region anchor weight (default: 0.02; --v4-flagship: 0.05)",
    )
    ap.add_argument("--huber-beta", type=float, default=0.05, help="SmoothL1 beta for action distillation loss")
    ap.add_argument("--safe-init-gain", type=float, default=3e-6, help="Safe near-zero action-head initialization gain (3-seed 0.000%% push-out)")

    # Run schedule, telemetry, checkpointing, DEV eval & resume
    ap.add_argument("--iters", type=int, default=2000, help="Total training iterations")
    ap.add_argument("--seed", type=int, default=5001, help="Base deterministic seed")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"), help="Compute device")
    ap.add_argument(
        "--cuda-empty-cache-every",
        type=int,
        default=0,
        help="Optional CUDA cache flush cadence in iterations (default: 0 = disabled on G4; set 1 on 16 GB GPUs)",
    )
    ap.add_argument("--log-every", type=int, default=1, help="Console log cadence in iterations")
    ap.add_argument("--save-every", type=int, default=25, help="Checkpoint save cadence in iterations")
    ap.add_argument(
        "--save-milestones",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-save lightweight deploy-only milestones/actor_iterXXXX.pt at every eval_every",
    )
    ap.add_argument("--eval-every", type=int, default=25, help="Pure-DEV fast-screening cadence in iterations (0 disables)")
    ap.add_argument("--full-eval-every", type=int, default=100, help="Full 720-step pure-DEV eval cadence (0 disables)")
    ap.add_argument("--eval-steps", type=int, default=384, help="Horizon steps for in-training DEV fast screening")
    ap.add_argument("--eval-n-scale", type=float, default=0.5, help="Unit count scale for in-training DEV fast screening")
    ap.add_argument(
        "--eval-suites",
        type=str,
        default=",".join(DEV_DIAG_SUITE_ORDER),
        help="Comma-separated pure-DEV diagnostic suites for best.pt / best_actor.pt selection",
    )
    ap.add_argument(
        "--final-full-eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run full 720-step pure-DEV eval at final iteration (default: auto True when full_eval_every>0 or iters>=100)",
    )
    ap.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        metavar="CKPT",
        help="Resume training from <CKPT> (or <out-dir>/last.pt if passed without a path)",
    )
    ap.add_argument("--stop-after", type=int, default=None, help="Stop cleanly after N additional iterations")
    return ap


def _parse_eval_suites(raw: str) -> tuple[str, ...]:
    items = [s.strip() for s in str(raw).split(",") if s.strip()]
    if not items or items == ["all"]:
        return DEV_DIAG_SUITE_ORDER
    unknown = [s for s in items if s not in DEV_DIAG_SUITES]
    if unknown:
        raise ValueError(f"Unknown DEV eval suites: {unknown}; valid: {list(DEV_DIAG_SUITE_ORDER)}")
    return tuple(items)


def _parse_step_scales(raw: str) -> tuple[float, ...]:
    vals = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError("diff-step-scales must contain at least one positive float")
    if any(v <= 0.0 for v in vals):
        raise ValueError(f"diff-step-scales values must be > 0, got {vals}")
    return tuple(vals)


_UNSET = object()


def args_to_search_distill_config(args: argparse.Namespace) -> SearchDistillConfig:
    v4 = bool(getattr(args, "v4_flagship", False))
    v42 = bool(getattr(args, "v42_flagship", False))
    v43 = bool(getattr(args, "v43_flagship", False))

    def _pick(
        val: object,
        legacy_def: object,
        v4_def: object,
        v42_def: object = _UNSET,
        v43_def: object = _UNSET,
    ) -> object:
        if val is not None:
            return val
        if v43:
            if v43_def is not _UNSET:
                return v43_def
            return v4_def if v42_def is _UNSET else v42_def
        if v42:
            return v4_def if v42_def is _UNSET else v42_def
        return v4_def if v4 else legacy_def

    return SearchDistillConfig(
        out_dir=str(args.out_dir),
        size=str(args.size),
        window=int(args.window),
        patch=int(args.patch),
        refresh=int(args.refresh),
        deadband=float(args.deadband),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        use_temporal_transformer=bool(args.temporal_transformer),
        grad_ckpt=bool(args.grad_ckpt),
        temporal_mode=str(args.temporal_mode),  # type: ignore[arg-type]
        pair_mem_mode=str(args.pair_mem_mode),  # type: ignore[arg-type]
        use_intent_memory=bool(_pick(getattr(args, "use_intent_memory", None), False, False, False, True)),
        batch_size=int(args.batch_size),
        max_batch_24=int(args.max_batch_24),
        max_batch_48=int(args.max_batch_48),
        max_batch_mech=int(args.max_batch_mech),
        max_batch_mech_heavy=int(args.max_batch_mech_heavy),
        max_batch_comp=int(args.max_batch_comp),
        max_batch_mother=int(args.max_batch_mother),
        episode_steps=int(args.episode_steps),
        stream_segments=int(_pick(getattr(args, "stream_segments", None), 1, 4)),
        stream_pool_size=int(args.stream_pool_size),
        max_prehistory=int(args.max_prehistory),
        use_work_order=bool(args.use_work_order),
        use_mother_graph=bool(args.use_mother_graph),
        guard_mode=str(args.guard_mode),  # type: ignore[arg-type]
        env_workers=int(args.env_workers),
        env_prefetch=int(args.env_prefetch),
        n_candidates=int(args.n_candidates),
        cem_rounds=int(args.cem_rounds),
        macro_len=int(args.macro_len),
        horizon_ticks=int(args.horizon_ticks),
        n_forks_per_ep=int(args.n_forks_per_ep),
        n_belief_worlds=int(args.n_belief_worlds),
        max_bootstrap_weight=float(args.max_bootstrap_weight),
        persistent_shift=bool(args.persistent_shift),
        shift_decay_rho=float(args.shift_decay_rho),
        shift_len=int(args.shift_len),
        guided_rollout_prob=float(args.guided_rollout_prob),
        late_segment_guided_prob=float(args.late_segment_guided_prob),
        use_belief_grad_proposal=bool(_pick(getattr(args, "use_belief_grad_proposal", None), False, True)),
        diff_grad_horizon=int(_pick(getattr(args, "diff_grad_horizon", None), 12, 20)),
        diff_n_grad_steps=int(args.diff_n_grad_steps),
        diff_step_scales=_parse_step_scales(args.diff_step_scales),
        diff_policy_continuation=bool(_pick(getattr(args, "diff_policy_continuation", None), False, True)),
        distill_target_mode=str(_pick(getattr(args, "distill_target_mode", None), "mixture", "best", "mixture")),  # type: ignore[arg-type]
        dense_chunk_len=int(_pick(getattr(args, "dense_chunk_len", None), 1, 8, 1, 10)),
        chunk_omega_decay=float(_pick(getattr(args, "chunk_omega_decay", None), 0.92, 0.92, 0.40)),
        full_horizon_hold=bool(_pick(getattr(args, "full_horizon_hold", None), False, False, True)),
        calm_hold_zero_mixture=bool(_pick(getattr(args, "calm_hold_zero_mixture", None), False, False, True)),
        diff_calm_guard=bool(_pick(getattr(args, "diff_calm_guard", None), False, False, True)),
        compact_candidate_bank=bool(_pick(getattr(args, "compact_candidate_bank", None), False, False, False, True)),
        urgency_coord=_pick(getattr(args, "urgency_coord", None), None, None, None, True),  # type: ignore[arg-type]
        adaptive_compute_alloc=bool(_pick(getattr(args, "adaptive_compute_alloc", None), False, False, False, True)),
        persist_revise_distill=bool(_pick(getattr(args, "persist_revise_distill", None), False, False, False, True)),
        persist_chunk_len=int(_pick(getattr(args, "persist_chunk_len", None), 6, 6, 6, 6)),
        persist_long_delay_chunk_len=int(_pick(getattr(args, "persist_long_delay_chunk_len", None), 10, 10, 10, 10)),
        persist_midpoint_check=bool(_pick(getattr(args, "persist_midpoint_check", None), True, True, True, True)),
        revise_counterfactual_prob=float(_pick(getattr(args, "revise_counterfactual_prob", None), 1.0, 1.0, 1.0, 0.50)),
        wakeup_counterfactual_prob=float(_pick(getattr(args, "wakeup_counterfactual_prob", None), 0.0, 0.0, 0.0, 0.50)),
        revise_tail_len=int(_pick(getattr(args, "revise_tail_len", None), 3, 3, 3, 3)),
        lambda_revise=float(_pick(getattr(args, "lambda_revise", None), 0.40, 0.40, 0.40, 0.40)),
        adaptive_horizon=bool(_pick(getattr(args, "adaptive_horizon", None), False, True)),
        max_adaptive_horizon=int(_pick(getattr(args, "max_adaptive_horizon", None), 144, 144)),
        max_adaptive_diff_horizon=int(_pick(getattr(args, "max_adaptive_diff_horizon", None), 136, 136)),
        diff_multi_knot=bool(_pick(getattr(args, "diff_multi_knot", None), False, True)),
        diff_shared_path_steps=int(_pick(getattr(args, "diff_shared_path_steps", None), 3, 3)),
        prune_collapsed_worlds=bool(_pick(getattr(args, "prune_collapsed_worlds", None), False, True)),
        lazy_hist_ring=bool(_pick(getattr(args, "lazy_hist_ring", None), False, True)),
        fast_fp32_clip=bool(_pick(getattr(args, "fast_fp32_clip", None), False, True)),
        reuse_offset0_state=bool(_pick(getattr(args, "reuse_offset0_state", None), False, True)),
        search_tail_refresh_mult=int(_pick(getattr(args, "search_tail_refresh_mult", None), 1, 2)),
        collect_with_ema=bool(_pick(getattr(args, "collect_with_ema", None), False, True)),
        ema_step_per_iter=bool(_pick(getattr(args, "ema_step_per_iter", None), False, False)),
        policy_age_half_life=float(_pick(getattr(args, "policy_age_half_life", None), 0.0, 40.0)),
        max_policy_age_iters=int(_pick(getattr(args, "max_policy_age_iters", None), 35, 35)),
        fresh_mix_frac=float(_pick(getattr(args, "fresh_mix_frac", None), 0.0, 0.0)),
        long_stream_prob=float(_pick(getattr(args, "long_stream_prob", None), 1.0, 0.333)),
        prioritize_long_cross=bool(_pick(getattr(args, "prioritize_long_cross", None), False, False, False, True)),
        jitter_wired_fork_parity=bool(_pick(getattr(args, "jitter_wired_fork_parity", None), False, True)),
        allow_tf32=bool(_pick(getattr(args, "allow_tf32", None), False, True)),
        compile_policy=bool(_pick(getattr(args, "compile_policy", None), False, False)),
        replay_capacity=int(args.replay_capacity),
        max_prefix_len=int(args.max_prefix_len),
        reanalyze_store_frac=float(args.reanalyze_store_frac),
        reanalyze_every=int(args.reanalyze_every),
        reanalyze_batch_size=int(args.reanalyze_batch),
        reanalyze_min_age=int(args.reanalyze_min_age),
        targeted_reanalyze=bool(_pick(getattr(args, "targeted_reanalyze", None), False, False, False, True)),
        reanalyze_audit_frac=float(_pick(getattr(args, "reanalyze_audit_frac", None), 0.20, 0.20, 0.20, 0.20)),
        reanalyze_adaptive_cadence=bool(_pick(getattr(args, "reanalyze_adaptive_cadence", None), False, False, False, True)),
        priority_floor=float(args.priority_floor),
        distill_updates=int(args.distill_updates),
        distill_batch_size=int(args.distill_batch_size),
        prefix_grad_len=int(_pick(getattr(args, "prefix_grad_len", None), 16, 16, 16, 8)),
        lr=float(args.lr),
        lr_min_ratio=float(args.lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau),
        w_val=float(args.w_val),
        beta_ema=float(_pick(getattr(args, "beta_ema", None), 0.02, 0.05)),
        huber_beta=float(args.huber_beta),
        safe_init_gain=float(args.safe_init_gain),
        bf16=args.bf16,
        iters=int(args.iters),
        seed=int(args.seed),
        device=str(args.device),
        cuda_empty_cache_every=int(args.cuda_empty_cache_every),
        log_every=int(args.log_every),
        save_every=int(args.save_every),
        save_milestones=bool(args.save_milestones),
        eval_every=int(args.eval_every),
        eval_steps=int(args.eval_steps),
        eval_n_scale=float(args.eval_n_scale),
        eval_suites=_parse_eval_suites(args.eval_suites),
        full_eval_every=int(args.full_eval_every),
        final_full_eval=args.final_full_eval,
        resume=args.resume,
        stop_after=None if args.stop_after is None else int(args.stop_after),
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = args_to_search_distill_config(args)
    train_m5_search(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
