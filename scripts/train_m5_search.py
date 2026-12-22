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
        default=1,
        help="Number of consecutive episode_steps segments per persistent streaming episode (e.g. 4 x 192 = 768 ticks)",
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
        default=False,
        help="Enable training-only belief-averaged short-horizon differentiable Hflash gradient candidate proposals (default: False)",
    )
    ap.add_argument("--diff-grad-horizon", type=int, default=12, help="Short causal horizon H_grad for belief-averaged gradient proposals")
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
        default=False,
        help="Roll frozen policy continuation mu_pi(j) inside belief-grad nominal causal rollout (default: False)",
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
    ap.add_argument("--priority-floor", type=float, default=0.25, help="Floor sampling priority preserving calm/normal states")

    # Improvement-weighted self-distillation & optimization
    ap.add_argument("--distill-updates", type=int, default=12, help="Off-policy distillation gradient updates per iteration")
    ap.add_argument("--distill-batch-size", type=int, default=32, help="Replay batch size per distillation update")
    ap.add_argument("--prefix-grad-len", type=int, default=16, help="Causal prefix ticks carrying gradient into encoders")
    ap.add_argument("--lr", type=float, default=2e-4, help="Peak AdamW learning rate")
    ap.add_argument("--lr-min-ratio", type=float, default=0.15, help="Cosine final LR ratio")
    ap.add_argument("--warmup-frac", type=float, default=0.04, help="Linear LR warmup fraction")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip")
    ap.add_argument("--ema-tau", type=float, default=0.05, help="EMA deploy actor smoothing rate")
    ap.add_argument("--w-val", type=float, default=0.25, help="DreamerV3 TwoHot value loss weight")
    ap.add_argument("--beta-ema", type=float, default=0.02, help="Gentle EMA trust-region anchor weight")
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


def args_to_search_distill_config(args: argparse.Namespace) -> SearchDistillConfig:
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
        batch_size=int(args.batch_size),
        max_batch_24=int(args.max_batch_24),
        max_batch_48=int(args.max_batch_48),
        max_batch_mech=int(args.max_batch_mech),
        max_batch_mech_heavy=int(args.max_batch_mech_heavy),
        max_batch_comp=int(args.max_batch_comp),
        max_batch_mother=int(args.max_batch_mother),
        episode_steps=int(args.episode_steps),
        stream_segments=int(args.stream_segments),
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
        use_belief_grad_proposal=bool(args.use_belief_grad_proposal),
        diff_grad_horizon=int(args.diff_grad_horizon),
        diff_n_grad_steps=int(args.diff_n_grad_steps),
        diff_step_scales=_parse_step_scales(args.diff_step_scales),
        diff_policy_continuation=bool(args.diff_policy_continuation),
        replay_capacity=int(args.replay_capacity),
        max_prefix_len=int(args.max_prefix_len),
        reanalyze_store_frac=float(args.reanalyze_store_frac),
        reanalyze_every=int(args.reanalyze_every),
        reanalyze_batch_size=int(args.reanalyze_batch),
        reanalyze_min_age=int(args.reanalyze_min_age),
        priority_floor=float(args.priority_floor),
        distill_updates=int(args.distill_updates),
        distill_batch_size=int(args.distill_batch_size),
        prefix_grad_len=int(args.prefix_grad_len),
        lr=float(args.lr),
        lr_min_ratio=float(args.lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau),
        w_val=float(args.w_val),
        beta_ema=float(args.beta_ema),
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
