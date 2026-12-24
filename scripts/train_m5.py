#!/usr/bin/env python3
"""Blackwell G4 Pure-RL Training & Calibration CLI for AIO M.5 (`M5Policy`).

Examples:
  # Fast 12-step calibration across 12x5, 24x10, 48x20, heavy mech, DAE & comp:
  python scripts/train_m5.py --size large --steps 256 --groups 4 --calibrate --device cuda

  # Single-factor ablation run (tiny/small/medium/large):
  python scripts/train_m5.py --out runs/m5_small_v50 --size small --steps 256 --groups 4 \
      --use-critic --use-aux-sysid --use-work-order --ppo-epochs 2 --det-blind-fork \
      --env-workers 8 --env-prefetch 16 --iters 2000 --device cuda --resume
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.core_v5 import M5_SIZES
from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES
from aio.m4.m5_trainer import (
    M5TrainConfig,
    calibrate_m5,
    train_m5,
    write_text_atomic,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="AIO M.5 Pure-RL Blackwell G4 Trainer & Calibration CLI (Zero MPC Teacher, Zero Eval Leakage)"
    )
    ap.add_argument("--out", "--out-dir", dest="out_dir", type=str, default="runs/m5_pure_rl", help="Run output directory")

    # Architecture
    ap.add_argument("--size", type=str, default="small", choices=tuple(M5_SIZES.keys()), help="M.5 model tier")
    ap.add_argument("--window", type=int, default=128, help="Temporal history window length")
    ap.add_argument("--patch", type=int, default=8, help="Temporal patch size (divides window)")
    ap.add_argument("--refresh", type=int, default=8, help="Slow context refresh cadence")
    ap.add_argument("--deadband", type=float, default=0.0, help="Optional output deadband (default 0.0, zero paralysis)")
    ap.add_argument("--sigma-min", type=float, default=0.15, help="Lower bound on per-MV policy std")
    ap.add_argument("--sigma-max", type=float, default=0.35, help="Upper bound on per-MV policy std")
    ap.add_argument(
        "--temporal-transformer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 128-tick patched Temporal + Spatial Transformer",
    )
    ap.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient checkpointing in slow Transformer & AxialPairMix blocks",
    )
    ap.add_argument(
        "--temporal-mode",
        type=str,
        default="gru_ms",
        choices=("gru_ms", "gated_linear"),
        help="Per-channel temporal backbone ('gru_ms' default or #584 'gated_linear' parallel scan)",
    )
    ap.add_argument(
        "--pair-mem-mode",
        type=str,
        default="fixed_stats",
        choices=("fixed_stats", "learned_gated"),
        help="Pair memory representation ('fixed_stats' 15-bin default or #584 'learned_gated' compact K=16)",
    )
    ap.add_argument(
        "--use-intent-memory",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable V4.3 Pillar-1 per-MV IntentWorkingMemory (default: False)",
    )
    ap.add_argument(
        "--refresh-cache-policy",
        type=str,
        default="fp32",
        choices=("fp32", "bf16", "recompute"),
        help="Refresh pair/gram cache policy ('fp32', 'bf16', or boundary-only 'recompute')",
    )
    ap.add_argument(
        "--tile-axial-c",
        type=int,
        default=0,
        help="Optional C-row tile size for exact tiled AxialPairMix & edge_encoder (0 disables tiling)",
    )

    # Rollout, forks, and shape-adaptive VRAM budgets
    ap.add_argument("--steps", type=int, default=256, help="Rollout horizon per training iteration (e.g. 192, 256, 320)")
    ap.add_argument("--groups", type=int, default=4, help="Sibling rollout forks G per base plant")
    ap.add_argument("--batch", type=int, default=64, help="Base batch size (12x5 linear)")
    ap.add_argument("--max-batch-24", type=int, default=32, help="Max base batch size on 24x10 linear")
    ap.add_argument("--max-batch-48", type=int, default=16, help="Max base batch size on 48x20 linear")
    ap.add_argument("--max-batch-mech", type=int, default=32, help="Max base batch size on standard mech plants")
    ap.add_argument("--max-batch-mech-heavy", type=int, default=16, help="Max base batch size on heavy nx>=40 / DAE mech plants")
    ap.add_argument("--max-batch-comp", type=int, default=24, help="Max base batch size on compositional mech plants")
    ap.add_argument("--micro-batch", type=int, default=64, help="PPO micro-batch size over NG trajectories")
    ap.add_argument("--micro-batch-48", type=int, default=16, help="PPO micro-batch size on large 48x20 plants")
    ap.add_argument("--time-chunk", type=int, default=128, help="PPO chunked sequence backprop time length")
    ap.add_argument("--time-chunk-48", type=int, default=64, help="PPO time chunk on large 48x20 plants")
    ap.add_argument("--max-prehistory", type=int, default=128, help="Maximum warm prehistory ticks before handover")

    # Single-factor ablation switches
    ap.add_argument(
        "--use-critic",
        dest="use_critic",
        action="store_true",
        default=True,
        help="Enable train-only asymmetric M5PrivilegedCritic GAE (stripped at deploy export)",
    )
    ap.add_argument(
        "--no-critic",
        "--no-use-critic",
        dest="use_critic",
        action="store_false",
        help="Disable M5PrivilegedCritic (pure RLOO ablation)",
    )
    ap.add_argument(
        "--use-aux-sysid",
        dest="use_aux_sysid",
        action="store_true",
        default=True,
        help="Enable train-only M5AuxSysIDHeads representation supervision (stripped at deploy export)",
    )
    ap.add_argument(
        "--no-aux-sysid",
        "--no-use-aux-sysid",
        dest="use_aux_sysid",
        action="store_false",
        help="Disable M5AuxSysIDHeads representation supervision",
    )
    ap.add_argument(
        "--use-work-order",
        dest="use_work_order",
        action="store_true",
        default=True,
        help="Wrap canonical Hflash batches through compile_work_order (direct/built-in SP/outer PI SP/mixed)",
    )
    ap.add_argument(
        "--no-work-order",
        "--no-use-work-order",
        dest="use_work_order",
        action="store_false",
        help="Disable HflashWorkOrder wiring compilation",
    )
    ap.add_argument("--ppo-epochs", type=int, default=2, help="PPO sequence backprop epochs per rollout")
    ap.add_argument(
        "--det-blind-fork",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deterministic symmetry-breaking fork g=0 on cold-start blind (prior=none) batches",
    )
    ap.add_argument(
        "--probe-fork",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optional bounded orthogonal probe on sibling fork g=G-1 for cold-start blind RL exploration",
    )
    ap.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile on M5Policy.forward_sequence",
    )
    ap.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force CUDA BF16 autocast on/off (default: auto True on CUDA, False on CPU)",
    )

    ap.add_argument(
        "--small-gain-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply width-invariant gain/sqrt(d_ch) small-gain init to action heads to prevent step-0 rail-lock",
    )
    ap.add_argument(
        "--small-gain-init-scale",
        type=float,
        default=0.02,
        help="Gain scale for small-gain action-head init (default: 0.02)",
    )
    ap.add_argument(
        "--normalize-critic-targets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize privileged critic targets by discounted horizon scale so Huber critic converges in O(1) space",
    )
    ap.add_argument(
        "--cf-hold-inward-weight",
        type=float,
        default=0.0,
        help="Optional OFF-BY-DEFAULT auxiliary weight for online hold/inward/joint counterfactual preference forks (default: 0.0)",
    )
    ap.add_argument(
        "--cf-hold-inward-every",
        type=int,
        default=0,
        help="Optional OFF-BY-DEFAULT cadence in steps for online hold/inward/joint counterfactual forks (default: 0 disables)",
    )
    ap.add_argument(
        "--cf-hold-inward-horizon-s",
        type=float,
        default=64.0,
        help="Fixed physical horizon (seconds) for online hold/inward/joint counterfactual forks (default: 64.0)",
    )
    ap.add_argument(
        "--cf-hold-inward-delta",
        type=float,
        default=0.20,
        help="Step magnitude delta for feasible-inward and joint counterfactual candidates (default: 0.20)",
    )
    ap.add_argument(
        "--cf-hold-inward-units",
        type=int,
        default=8,
        help="Max base units forked per online counterfactual trigger step (default: 8)",
    )

    # Optimization & RL V5 hyperparameters
    ap.add_argument("--iters", type=int, default=2000, help="Total training iterations")
    ap.add_argument("--seed", type=int, default=5001, help="Base deterministic seed")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"), help="Compute device")
    ap.add_argument("--lr", type=float, default=1e-4, help="Peak AdamW learning rate")
    ap.add_argument("--lr-min-ratio", type=float, default=0.15, help="Cosine final LR ratio")
    ap.add_argument("--warmup-frac", type=float, default=0.04, help="Linear LR warmup fraction")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip")
    ap.add_argument("--ema-tau", type=float, default=0.05, help="EMA deploy actor smoothing rate")
    ap.add_argument("--cost-scale", type=float, default=2.0, help="Tail-preserving log1p(raw_op / cost_scale)")
    ap.add_argument("--gamma", type=float, default=0.992, help="Discount factor")
    ap.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    ap.add_argument("--gae-mix", type=float, default=0.5, help="Blend weight on GAE vs RLOO when both enabled")
    ap.add_argument("--tail-mask-steps", type=int, default=64, help="Trailing horizon steps masked out")
    ap.add_argument(
        "--return-segment-steps",
        type=int,
        default=0,
        help="Optional return-continuity segment length in steps (0 disables segmentation)",
    )
    ap.add_argument(
        "--trip-mode",
        type=str,
        default="absorbing_lex",
        choices=("absorbing_lex", "absorbing"),
        help="Survival/trip ordering mode forwarded to RL V5 advantage engine",
    )
    ap.add_argument("--cvar-weight", type=float, default=0.25, help="Worst-25%% CVaR unit upweight")
    ap.add_argument("--clip-eps", type=float, default=0.15, help="PPO ratio clip epsilon")
    ap.add_argument("--dual-clip", type=float, default=3.0, help="Dual-clip PPO bound for negative advantages")
    ap.add_argument("--beta-kl", type=float, default=0.01, help="Exact Gaussian KL anchor weight to EMA actor")
    ap.add_argument("--ent-coef", type=float, default=0.001, help="Gaussian differential entropy bonus")
    ap.add_argument("--w-critic", type=float, default=0.5, help="Privileged critic Huber loss weight")
    ap.add_argument("--w-aux", type=float, default=0.08, help="Auxiliary SysID representation loss weight")

    # CPU prefetcher, logging, checkpointing, DEV eval, resume & calibration
    ap.add_argument("--env-workers", type=int, default=0, help="Async CPU ProcessPool prefetcher workers (e.g. 8 on G4)")
    ap.add_argument("--env-prefetch", type=int, default=16, help="Max prefetched BytesIO Hflash batches in flight")
    ap.add_argument(
        "--guard-mode",
        type=str,
        default="adaptive_fast",
        choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"),
        help="Hflash ODE solver guard mode",
    )
    ap.add_argument("--log-every", type=int, default=10, help="Console log cadence in steps")
    ap.add_argument("--save-every", type=int, default=50, help="Checkpoint save cadence in steps")
    ap.add_argument("--eval-every", type=int, default=200, help="Pure-DEV fast-screening cadence in steps (0 disables)")
    ap.add_argument("--eval-steps", type=int, default=384, help="Horizon steps for in-training pure-DEV fast screening")
    ap.add_argument("--eval-n-scale", type=float, default=0.5, help="Unit count scale for in-training DEV fast screening")
    ap.add_argument(
        "--eval-suites",
        type=str,
        default=",".join(DEV_DIAG_SUITE_ORDER),
        help="Comma-separated pure-DEV diagnostic suites for best.pt & best_full720.pt selection",
    )
    ap.add_argument(
        "--full-eval-every",
        type=int,
        default=0,
        help="Full 720-step (n_scale=1.0) pure-DEV eval cadence in steps (0 disables periodic; saves eval_full_720_step{N}.json & best_full720.pt)",
    )
    ap.add_argument(
        "--final-full-eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run full 720-step (n_scale=1.0) pure-DEV eval at final step (default: auto True when eval_every>0 and iters>=100)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from <out-dir>/last.pt if present")
    ap.add_argument("--stop-after", type=int, default=None, help="Stop cleanly after N additional steps")
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="Run fast 12-step Blackwell G4 calibration across 12x5, 24x10, 48x20, heavy mech, DAE, and comp",
    )
    ap.add_argument("--calibrate-out", type=str, default=None, help="Optional JSON output path for --calibrate report")
    return ap


def _parse_eval_suites(raw: str) -> tuple[str, ...]:
    items = [s.strip() for s in str(raw).split(",") if s.strip()]
    if not items or items == ["all"]:
        return DEV_DIAG_SUITE_ORDER
    unknown = [s for s in items if s not in DEV_DIAG_SUITES]
    if unknown:
        raise ValueError(f"Unknown DEV eval suites: {unknown}; valid: {list(DEV_DIAG_SUITE_ORDER)}")
    return tuple(items)


def args_to_train_config(args: argparse.Namespace) -> M5TrainConfig:
    return M5TrainConfig(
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
        use_intent_memory=bool(args.use_intent_memory),
        refresh_cache_policy=str(args.refresh_cache_policy),  # type: ignore[arg-type]
        tile_axial_c=int(args.tile_axial_c),
        steps=int(args.steps),
        groups=int(args.groups),
        batch=int(args.batch),
        max_batch_24=int(args.max_batch_24),
        max_batch_48=int(args.max_batch_48),
        max_batch_mech=int(args.max_batch_mech),
        max_batch_mech_heavy=int(args.max_batch_mech_heavy),
        max_batch_comp=int(args.max_batch_comp),
        micro_batch=int(args.micro_batch),
        micro_batch_48=int(args.micro_batch_48),
        time_chunk=int(args.time_chunk),
        time_chunk_48=int(args.time_chunk_48),
        max_prehistory=int(args.max_prehistory),
        use_critic=bool(args.use_critic),
        use_aux_sysid=bool(args.use_aux_sysid),
        use_work_order=bool(args.use_work_order),
        ppo_epochs=int(args.ppo_epochs),
        det_blind_fork=bool(args.det_blind_fork),
        probe_fork=bool(args.probe_fork),
        compile=bool(args.compile),
        small_gain_init=bool(args.small_gain_init),
        small_gain_init_scale=float(args.small_gain_init_scale),
        normalize_critic_targets=bool(args.normalize_critic_targets),
        cf_hold_inward_weight=float(args.cf_hold_inward_weight),
        cf_hold_inward_every=int(args.cf_hold_inward_every),
        cf_hold_inward_horizon_s=float(args.cf_hold_inward_horizon_s),
        cf_hold_inward_delta=float(args.cf_hold_inward_delta),
        cf_hold_inward_units=int(args.cf_hold_inward_units),
        bf16=args.bf16,
        lr=float(args.lr),
        lr_min_ratio=float(args.lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau),
        cost_scale=float(args.cost_scale),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        gae_mix=float(args.gae_mix),
        tail_mask_steps=int(args.tail_mask_steps),
        return_segment_steps=int(args.return_segment_steps),
        trip_mode=str(args.trip_mode),  # type: ignore[arg-type]
        cvar_weight=float(args.cvar_weight),
        clip_eps=float(args.clip_eps),
        dual_clip=float(args.dual_clip),
        beta_kl=float(args.beta_kl),
        ent_coef=float(args.ent_coef),
        w_critic=float(args.w_critic),
        w_aux=float(args.w_aux),
        iters=int(args.iters),
        seed=int(args.seed),
        device=str(args.device),
        env_workers=int(args.env_workers),
        env_prefetch=int(args.env_prefetch),
        guard_mode=str(args.guard_mode),  # type: ignore[arg-type]
        log_every=int(args.log_every),
        save_every=int(args.save_every),
        eval_every=int(args.eval_every),
        eval_steps=int(args.eval_steps),
        eval_n_scale=float(args.eval_n_scale),
        eval_suites=_parse_eval_suites(args.eval_suites),
        full_eval_every=int(args.full_eval_every),
        final_full_eval=args.final_full_eval,
        resume=bool(args.resume),
        stop_after=None if args.stop_after is None else int(args.stop_after),
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = args_to_train_config(args)

    if args.calibrate:
        summary = calibrate_m5(cfg)
        cal_out = args.calibrate_out
        if cal_out:
            write_text_atomic(Path(cal_out).expanduser(), json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return 0

    train_m5(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
