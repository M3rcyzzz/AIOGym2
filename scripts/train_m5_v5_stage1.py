#!/usr/bin/env python3
"""CLI for AIO M.5 V5 Stage 1: Causal Teacher Bank Bulk Imitation (1a) + Student-Rollout DAgger (1b).

Trains pure-neural `M5Policy` (default: `--size medium --use-intent-memory` = 25.65M,
`AIO M.5.26M.PureNeural`), exporting deploy-only pure-neural `actor.pt` / `best_actor.pt` /
`best_full720.pt` strictly via `export_deploy_actor_checkpoint`.

Examples:
  # Default M.5 26M Stage 1a + 1b run on GPU:
  python scripts/train_m5_v5_stage1.py --out runs/m5_v5_stage1 --stage1a-iters 200 --stage1b-iters 100 --device cuda

  # Resume from <out>/last.pt:
  python scripts/train_m5_v5_stage1.py --out runs/m5_v5_stage1 --resume AUTO
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.core_v5 import M5_SIZES
from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES
from aio.m5_search.stage1_dagger import Stage1DaggerConfig, train_m5_v5_stage1


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "AIO M.5 V5 Stage 1 Trainer: Causal Teacher Bank Bulk Imitation (1a) + "
            "Student-Rollout DAgger (1b) -> Pure-Neural Deploy Actor Export"
        )
    )
    ap.add_argument("--out", "--out-dir", dest="out_dir", type=str, default="runs/m5_v5_stage1")

    # Model architecture (V5.1 default: medium + clean_readout=True, use_intent_memory=False, n_refine_steps=0)
    ap.add_argument("--size", type=str, default="medium", choices=tuple(M5_SIZES.keys()))
    ap.add_argument("--temporal-mode", type=str, default="gated_linear", choices=("gru_ms", "gated_linear"))
    ap.add_argument("--pair-mem-mode", type=str, default="learned_gated", choices=("fixed_stats", "learned_gated"))
    ap.add_argument("--clean-readout", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-intent-memory", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--n-refine-steps", type=int, default=None)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--refresh", type=int, default=8)
    ap.add_argument("--deadband", type=float, default=0.0)
    ap.add_argument("--sigma-min", type=float, default=0.15)
    ap.add_argument("--sigma-max", type=float, default=0.35)
    ap.add_argument("--temporal-transformer", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--safe-init-gain", type=float, default=0.02)

    # Causal Teacher Bank
    ap.add_argument(
        "--omniplan-dir",
        type=str,
        default=None,
        help="Optional local path to M3rcyzzz/AIO1 @ 4eee8807... snapshot (defaults to HF cache / Hub)",
    )
    ap.add_argument("--allow-partial-oracle", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--oracle-prob", type=float, default=0.50)
    ap.add_argument("--fault-static-mpc-prob", type=float, default=0.20)
    ap.add_argument("--oracle-replan-every", type=int, default=2)
    ap.add_argument("--compile-omniplan-step", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--fast-fp32-clip", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--env-prefetch", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--env-workers", type=int, default=2)
    ap.add_argument("--filter-teacher-vs-hold", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--teacher-exec-noise-std", type=float, default=0.12)
    ap.add_argument("--teacher-exec-noise-prob", type=float, default=0.50)
    ap.add_argument("--relabel-chunk-units", type=int, default=None)
    ap.add_argument("--update-micro-batch", type=int, default=None)
    ap.add_argument("--demo-cache-dir", type=str, default=None)
    ap.add_argument("--demo-cache-mode", type=str, default="off", choices=("off", "save", "load"))

    # Phase 1a / Phase 1b Schedule & Episodes
    ap.add_argument("--stage1a-iters", type=int, default=200)
    ap.add_argument("--stage1b-iters", type=int, default=100)
    ap.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=32)
    ap.add_argument("--max-batch-24", type=int, default=24)
    ap.add_argument("--max-batch-48", type=int, default=12)
    ap.add_argument("--max-batch-mech", type=int, default=16)
    ap.add_argument("--max-batch-mech-heavy", type=int, default=8)
    ap.add_argument("--max-batch-comp", type=int, default=12)
    ap.add_argument("--max-batch-mother", type=int, default=8)
    ap.add_argument("--episode-steps", "--steps", dest="episode_steps", type=int, default=192)
    ap.add_argument("--max-prehistory", type=int, default=96)
    ap.add_argument("--use-work-order", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-mother-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prioritize-long-cross", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--guard-mode",
        type=str,
        default="adaptive_fast",
        choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"),
    )
    ap.add_argument("--dagger-sigma-scale", type=float, default=0.10)
    ap.add_argument("--gamma", type=float, default=0.985)

    # Replay & Optimization
    ap.add_argument("--replay-capacity-trajs", type=int, default=16)
    ap.add_argument("--updates-per-iter", type=int, default=4)
    ap.add_argument("--replay-mix-1a-frac", type=float, default=0.35)
    ap.add_argument("--seq-chunk-len", type=int, default=64)
    ap.add_argument("--huber-beta", type=float, default=0.05)
    ap.add_argument("--use-aux-sysid", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--w-aux", type=float, default=0.05)
    ap.add_argument("--w-val", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min-ratio", type=float, default=0.10)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-tau", type=float, default=0.05)

    # Pure-DEV Eval, Checkpoints & Resume
    ap.add_argument("--seed", type=int, default=5001)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-steps", type=int, default=384)
    ap.add_argument("--eval-n-scale", type=float, default=0.5)
    ap.add_argument(
        "--eval-suites",
        type=str,
        default=",".join(DEV_DIAG_SUITE_ORDER),
        help="Comma-separated Pure-DEV suite names",
    )
    ap.add_argument("--full-eval-every", type=int, default=None)
    ap.add_argument("--full-eval-at-handoffs", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--full-eval-milestones", type=str, default=None)
    ap.add_argument("--full-eval-steps", type=int, default=720)
    ap.add_argument("--full-eval-n-scale", type=float, default=1.0)
    ap.add_argument("--final-full-eval", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    return ap


def config_from_args(args: argparse.Namespace) -> Stage1DaggerConfig:
    suites_raw = [s.strip() for s in str(args.eval_suites).split(",") if s.strip()]
    for s in suites_raw:
        if s not in DEV_DIAG_SUITES:
            raise ValueError(f"Unknown --eval-suites entry {s!r}; valid: {tuple(DEV_DIAG_SUITES.keys())}")
    milestones: tuple[int, ...] = ()
    if args.full_eval_milestones is not None and str(args.full_eval_milestones).strip() != "":
        ms_vals = [int(tok.strip()) for tok in str(args.full_eval_milestones).split(",") if tok.strip()]
        if any(v <= 0 for v in ms_vals):
            raise ValueError("--full-eval-milestones entries must be positive ints")
        milestones = tuple(sorted(set(ms_vals)))
    elif bool(args.full_eval_at_handoffs):
        pts = [int(args.stage1a_iters), int(args.stage1a_iters) + int(args.stage1b_iters)]
        milestones = tuple(sorted({p for p in pts if p > 0}))
    if args.full_eval_every is not None:
        full_eval_every = int(args.full_eval_every)
    elif len(milestones) > 0:
        full_eval_every = 0
    else:
        full_eval_every = 100
    return Stage1DaggerConfig(
        out_dir=str(args.out_dir),
        size=str(args.size),
        temporal_mode=args.temporal_mode,
        pair_mem_mode=args.pair_mem_mode,
        use_intent_memory=bool(args.use_intent_memory),
        clean_readout=bool(args.clean_readout),
        n_refine_steps=args.n_refine_steps,
        window=int(args.window),
        patch=int(args.patch),
        refresh=int(args.refresh),
        deadband=float(args.deadband),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        use_temporal_transformer=bool(args.temporal_transformer),
        grad_ckpt=bool(args.grad_ckpt),
        bf16=args.bf16,
        safe_init_gain=float(args.safe_init_gain),
        omniplan_dir=args.omniplan_dir,
        allow_partial_oracle=bool(args.allow_partial_oracle),
        oracle_prob=float(args.oracle_prob),
        fault_static_mpc_prob=float(args.fault_static_mpc_prob),
        oracle_replan_every=int(args.oracle_replan_every),
        compile_omniplan_step=bool(args.compile_omniplan_step),
        fast_fp32_clip=bool(args.fast_fp32_clip),
        env_prefetch=bool(args.env_prefetch),
        env_workers=int(args.env_workers),
        filter_teacher_vs_hold=bool(args.filter_teacher_vs_hold),
        teacher_exec_noise_std=float(args.teacher_exec_noise_std),
        teacher_exec_noise_prob=float(args.teacher_exec_noise_prob),
        relabel_chunk_units=args.relabel_chunk_units,
        update_micro_batch=args.update_micro_batch,
        demo_cache_dir=args.demo_cache_dir,
        demo_cache_mode=args.demo_cache_mode,
        stage1a_iters=int(args.stage1a_iters),
        stage1b_iters=int(args.stage1b_iters),
        batch_size=int(args.batch_size),
        max_batch_24=int(args.max_batch_24),
        max_batch_48=int(args.max_batch_48),
        max_batch_mech=int(args.max_batch_mech),
        max_batch_mech_heavy=int(args.max_batch_mech_heavy),
        max_batch_comp=int(args.max_batch_comp),
        max_batch_mother=int(args.max_batch_mother),
        episode_steps=int(args.episode_steps),
        max_prehistory=int(args.max_prehistory),
        use_work_order=bool(args.use_work_order),
        use_mother_graph=bool(args.use_mother_graph),
        prioritize_long_cross=bool(args.prioritize_long_cross),
        guard_mode=args.guard_mode,
        dagger_sigma_scale=float(args.dagger_sigma_scale),
        gamma=float(args.gamma),
        replay_capacity_trajs=int(args.replay_capacity_trajs),
        updates_per_iter=int(args.updates_per_iter),
        replay_mix_1a_frac=float(args.replay_mix_1a_frac),
        seq_chunk_len=int(args.seq_chunk_len),
        huber_beta=float(args.huber_beta),
        use_aux_sysid=bool(args.use_aux_sysid),
        w_aux=float(args.w_aux),
        w_val=float(args.w_val),
        lr=float(args.lr),
        lr_min_ratio=float(args.lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau),
        seed=int(args.seed),
        device=str(args.device),
        log_every=int(args.log_every),
        save_every=int(args.save_every),
        eval_every=int(args.eval_every),
        eval_steps=int(args.eval_steps),
        eval_n_scale=float(args.eval_n_scale),
        eval_suites=tuple(suites_raw) if suites_raw else DEV_DIAG_SUITE_ORDER,
        full_eval_every=full_eval_every,
        full_eval_milestones=milestones,
        full_eval_steps=int(args.full_eval_steps),
        full_eval_n_scale=float(args.full_eval_n_scale),
        final_full_eval=bool(args.final_full_eval),
        resume=args.resume,
        stop_after=args.stop_after,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    train_m5_v5_stage1(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
