#!/usr/bin/env python3
"""Unified End-to-End CLI for AIO M.5 V5 Training:
  Stage 1a (Causal Teacher Bank Bulk Imitation)
  -> Stage 1b (Student-Rollout DAgger)
  -> Stage 3a (Performance-Gated Autonomous On-Policy PPO + Per-Regime Teacher Withdrawal + Optional Handback Search)
  -> Explicit Stage 3b (100% Teacher-Free Pure Closed-Loop RL Verification)

Exports deploy-only pure-neural `actor.pt` / `best_actor.pt` / `best_full720.pt` /
`actor_stage3b_start.pt` strictly via `export_deploy_actor_checkpoint` (ZERO teacher/oracle/critic keys).

Examples:
  # Blackwell G4 flagship end-to-end run (`AIO M.5.26M.PureNeural`, 25,649,796 params):
  python scripts/train_m5_v5.py --out runs/m5_v5_g4 --v5-flagship --device cuda

  # Stage 3a -> explicit Stage 3b starting from a Stage 1 / Stage 2 checkpoint:
  python scripts/train_m5_v5.py --stage 3a --out runs/m5_v5_s3 --init-from runs/m5_v5_stage1/best_actor.pt --device cuda

  # Seamless pre-24h Blackwell G4 resume from <out>/last.pt:
  python scripts/train_m5_v5.py --out runs/m5_v5_g4 --v5-flagship --resume --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.core_v5 import M5_SIZES
from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES
from aio.m5_search.stage1_dagger import Stage1DaggerConfig
from aio.m5_search.teacher_bank import CausalTeacherBank
from aio.m5_search.v5_stage3_engine import V5Stage3Config, run_v5_unified_pipeline


def _pick(explicit: Any, flagship_val: Any, standard_val: Any, *, flagship: bool) -> Any:
    if explicit is not None:
        return explicit
    return flagship_val if flagship else standard_val


def _parse_milestones_csv(raw: Optional[str]) -> tuple[int, ...]:
    if raw is None or str(raw).strip() == "":
        return ()
    out: list[int] = []
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        v = int(s)
        if v <= 0:
            raise ValueError(f"--full-eval-milestones entries must be positive ints, got {v!r}")
        out.append(v)
    return tuple(sorted(set(out)))


def _parse_nonneg_int_csv(raw: Optional[str], *, flag_name: str) -> tuple[int, ...]:
    if raw is None or str(raw).strip() == "":
        return ()
    out: list[int] = []
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        v = int(s)
        if v < 0:
            raise ValueError(f"{flag_name} entries must be non-negative ints, got {v!r}")
        out.append(v)
    return tuple(out)


def _compute_handoff_milestones(
    *,
    stage: str,
    stage1a_iters: int,
    stage1b_iters: int,
    stage3a_iters: int,
    stage3b_iters: int,
    stage3b_start_iter: Optional[int],
) -> tuple[int, ...]:
    """Compute exact global stage-handoff steps for `full_720` evaluation (Issue #591 Comment #19)."""
    pts: list[int] = []
    if stage == "1":
        if stage1a_iters > 0:
            pts.append(int(stage1a_iters))
        if stage1a_iters + stage1b_iters > 0:
            pts.append(int(stage1a_iters + stage1b_iters))
    elif stage == "3a":
        if stage3a_iters > 0:
            pts.append(int(stage3a_iters))
    elif stage == "3b":
        if stage3b_iters > 0:
            pts.append(int(stage3b_iters))
    elif stage == "all":
        s1_a = max(0, int(stage1a_iters))
        s1_b = max(0, int(stage1b_iters))
        s1_tot = s1_a + s1_b
        s3_a = max(0, int(stage3a_iters))
        s3_b = max(0, int(stage3b_iters))
        s3_tot = s3_a + s3_b
        if s1_a > 0:
            pts.append(s1_a)
        if s1_tot > 0:
            pts.append(s1_tot)
        s3b_start = (
            int(stage3b_start_iter)
            if stage3b_start_iter is not None
            else (s3_a if s3_b > 0 else None)
        )
        if s3b_start is not None and s3b_start > 0:
            pts.append(s1_tot + s3b_start)
        if s3_tot > 0:
            pts.append(s1_tot + s3_tot)
    return tuple(sorted({p for p in pts if p > 0}))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "AIO M.5 V5 Unified End-to-End Orchestrator: Stage 1 DAgger -> "
            "Stage 3a Performance-Gated On-Policy PPO -> Explicit Stage 3b Pure Teacher-Free RL"
        )
    )
    ap.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("1", "3a", "3b", "all"),
        help="Pipeline stage(s) to execute: '1', '3a', '3b', or 'all' (default: 'all')",
    )
    ap.add_argument(
        "--out",
        "--out-dir",
        dest="out_dir",
        type=str,
        default="runs/m5_v5",
        help="Output run directory for config.json, metrics.jsonl, eval_history.jsonl, and checkpoints",
    )
    ap.add_argument(
        "--v5-flagship",
        action="store_true",
        default=False,
        help=(
            "Blackwell G4 flagship V5.1 preset: medium + clean_readout=True, "
            "use_intent_memory=False, n_refine_steps=0, gated_linear + learned_gated, "
            "bf16, no_grad_ckpt, stage1a=80, stage1b=80 (stage1_batch_size=96), "
            "stage3a=180, stage3b=100 (batch_size=32), filter_teacher_vs_hold=True, "
            "smooth_alpha_ceiling=True, eval_every=25, full_eval_at_handoffs=(80,160,340,440), "
            "compile_omniplan_step=True, fast_fp32_clip=True, env_prefetch=True, "
            "auto_lock_stage3b=False; any explicit CLI flag overrides the preset"
        ),
    )

    # Model Architecture (V5.1 default: medium + clean_readout=True, use_intent_memory=False, n_refine_steps=0)
    ap.add_argument("--size", type=str, default=None, choices=tuple(M5_SIZES.keys()))
    ap.add_argument("--temporal-mode", type=str, default=None, choices=("gru_ms", "gated_linear"))
    ap.add_argument("--pair-mem-mode", type=str, default=None, choices=("fixed_stats", "learned_gated"))
    ap.add_argument("--clean-readout", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--use-intent-memory", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--n-refine-steps", type=int, default=None)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--refresh", type=int, default=8)
    ap.add_argument("--deadband", type=float, default=0.0)
    ap.add_argument("--sigma-min", type=float, default=0.15)
    ap.add_argument("--sigma-max", type=float, default=0.35)
    ap.add_argument("--temporal-transformer", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--safe-init-gain", type=float, default=0.02)

    # Causal Teacher Bank & Initial / Resume Checkpoints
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
    ap.add_argument(
        "--compile-omniplan-step",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable AIOM2Net.compile_modules(seq=False, step=True, step_mode='default') on CUDA Linux (graceful eager fallback)",
    )
    ap.add_argument(
        "--fast-fp32-clip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use FP32 bound clipping during training rollouts to avoid 1:64 FP64 throttling on Blackwell",
    )
    ap.add_argument(
        "--env-prefetch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable zero-SHM async ProcessPool next-ticket Hflash batch prefetching (enabled in --v5-flagship)",
    )
    ap.add_argument("--env-workers", type=int, default=2, help="Worker count when --env-prefetch is enabled (default: 2)")
    ap.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Optional Stage 1 / Stage 2 / actor checkpoint path to initialize Stage 3 weights",
    )
    ap.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        help="Resume from <out>/last.pt (pass --resume or --resume AUTO) or an explicit checkpoint path",
    )

    # Stage Schedules
    ap.add_argument("--stage1a-iters", type=int, default=None)
    ap.add_argument("--stage1b-iters", type=int, default=None)
    ap.add_argument(
        "--stage1-interleave-1a-every",
        type=int,
        default=0,
        help="During Stage 1b, collect 1 fresh Stage 1a teacher trajectory every N iters to keep buf_1a fresh (0=off)",
    )
    ap.add_argument("--stage3a-iters", type=int, default=None)
    ap.add_argument("--stage3b-iters", type=int, default=None)
    ap.add_argument("--stage3b-start-iter", type=int, default=None)

    # Multi-Domain Episodes & Shape-Adaptive Batch Budgets
    ap.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=None)
    ap.add_argument("--stage1-batch-size", type=int, default=None)
    ap.add_argument("--max-batch-24", type=int, default=None)
    ap.add_argument("--max-batch-48", type=int, default=None)
    ap.add_argument("--max-batch-mech", type=int, default=None)
    ap.add_argument("--max-batch-mech-heavy", type=int, default=None)
    ap.add_argument("--max-batch-comp", type=int, default=None)
    ap.add_argument("--max-batch-mother", type=int, default=None)
    ap.add_argument("--stage1-max-batch-24", type=int, default=None)
    ap.add_argument("--stage1-max-batch-48", type=int, default=None)
    ap.add_argument("--stage1-max-batch-mech", type=int, default=None)
    ap.add_argument("--stage1-max-batch-mech-heavy", type=int, default=None)
    ap.add_argument("--stage1-max-batch-comp", type=int, default=None)
    ap.add_argument("--stage1-max-batch-mother", type=int, default=None)
    ap.add_argument("--relabel-chunk-units", type=int, default=None)
    ap.add_argument("--update-micro-batch", type=int, default=None)
    ap.add_argument("--filter-teacher-vs-hold", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--teacher-exec-noise-std", type=float, default=0.12)
    ap.add_argument("--teacher-exec-noise-prob", type=float, default=0.50)
    ap.add_argument("--demo-cache-dir", type=str, default=None)
    ap.add_argument("--demo-cache-mode", type=str, default="off", choices=("off", "save", "load"))
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--micro-batch-48", type=int, default=16)
    ap.add_argument("--time-chunk", type=int, default=128)
    ap.add_argument("--time-chunk-48", type=int, default=64)
    ap.add_argument("--episode-steps", "--steps", dest="episode_steps", type=int, default=192)
    ap.add_argument("--max-prehistory", type=int, default=96)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--use-work-order", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-mother-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prioritize-long-cross", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--guard-mode",
        type=str,
        default="adaptive_fast",
        choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"),
    )

    # Optimization, Withdrawal & Optional Handback Search
    ap.add_argument("--lr", type=float, default=1e-4, help="Stage 3 PPO base learning rate (default: 1e-4)")
    ap.add_argument("--stage1-lr", type=float, default=3e-4, help="Stage 1 DAgger base learning rate (default: 3e-4)")
    ap.add_argument(
        "--stage1-optimizer",
        type=str,
        choices=("adamw", "muon"),
        default="adamw",
        help="Stage 1 optimizer; muon uses Muon on hidden 2D policy weights and AdamW on the rest (default: adamw)",
    )
    ap.add_argument(
        "--stage1-muon-lr-mult",
        type=float,
        default=3.5,
        help="Muon group LR multiplier relative to --stage1-lr (default: 3.5)",
    )
    ap.add_argument("--stage1-updates-per-iter", type=int, default=4)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--use-critic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-aux-sysid", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ema-tau", type=float, default=0.05)
    ap.add_argument("--alpha-max", type=float, default=None)
    ap.add_argument("--smooth-alpha-ceiling", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument(
        "--late-warmup-choices",
        type=str,
        default=None,
        help="Comma-separated late-horizon student warmup tick offsets before PPO collection (default: '0,96,224,352')",
    )
    ap.add_argument(
        "--min-stage1-full720-score",
        type=float,
        default=None,
        help="Optional Stage 1 -> Stage 3 readiness gate on Stage 1 best full_720 bench score",
    )
    ap.add_argument("--probe-every", type=int, default=None)
    ap.add_argument("--probe-max-units", type=int, default=8)
    ap.add_argument("--probe-max-steps", type=int, default=256)
    ap.add_argument("--auto-lock-stage3b", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--beta-search", type=float, default=None)
    ap.add_argument("--handback-search-every", type=int, default=8)
    ap.add_argument("--handback-search-units", type=int, default=4)
    ap.add_argument("--handback-search-candidates", type=int, default=12)
    ap.add_argument("--handback-search-horizon", type=int, default=48)
    ap.add_argument("--handback-random-floor-frac", type=float, default=0.20)
    ap.add_argument("--handback-refractory-ticks", type=int, default=16)
    ap.add_argument(
        "--stage3b-disable-handback-search",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When True, disable handback fork search during Stage 3b for 100% pure on-policy PPO verification",
    )

    # Pure-DEV Eval, Checkpoints & Runtime
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-steps", type=int, default=384)
    ap.add_argument("--eval-n-scale", type=float, default=0.5)
    ap.add_argument(
        "--eval-suites",
        type=str,
        default=",".join(DEV_DIAG_SUITE_ORDER),
        help="Comma-separated Pure-DEV suite names",
    )
    ap.add_argument("--full-eval-every", type=int, default=None)
    ap.add_argument(
        "--full-eval-at-handoffs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Place full_720 evals cleanly at exact stage handoff steps (enabled automatically in --v5-flagship)",
    )
    ap.add_argument(
        "--full-eval-milestones",
        type=str,
        default=None,
        help="Optional comma-separated global completed steps at which to run full_720 eval (e.g. '80,160,340,440')",
    )
    ap.add_argument("--full-eval-steps", type=int, default=720)
    ap.add_argument("--full-eval-n-scale", type=float, default=1.0)
    ap.add_argument("--final-full-eval", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=5001)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Optional global step cap for clean mid-run checkpointing & resume",
    )
    return ap


def build_v5_configs_from_args(
    args: argparse.Namespace,
) -> tuple[str, Optional[Stage1DaggerConfig], Optional[V5Stage3Config]]:
    """Build resolved `(stage, stage1_cfg, stage3_cfg)` applying `--v5-flagship` with explicit flag overrides."""
    flagship = bool(args.v5_flagship)
    stage = str(args.stage)

    suites_raw = [s.strip() for s in str(args.eval_suites).split(",") if s.strip()]
    for s in suites_raw:
        if s not in DEV_DIAG_SUITES:
            raise ValueError(f"Unknown --eval-suites entry {s!r}; valid: {tuple(DEV_DIAG_SUITES.keys())}")
    eval_suites = tuple(suites_raw) if suites_raw else DEV_DIAG_SUITE_ORDER

    size = str(_pick(args.size, "medium", "medium", flagship=flagship))
    temporal_mode = _pick(args.temporal_mode, "gated_linear", "gated_linear", flagship=flagship)
    pair_mem_mode = _pick(args.pair_mem_mode, "learned_gated", "learned_gated", flagship=flagship)
    clean_readout = bool(_pick(args.clean_readout, True, True, flagship=flagship))
    use_intent_memory = bool(_pick(args.use_intent_memory, False, False, flagship=flagship))
    n_refine_steps = args.n_refine_steps
    bf16 = _pick(args.bf16, True, None, flagship=flagship)
    grad_ckpt = bool(_pick(args.grad_ckpt, False, False, flagship=flagship))

    stage1a_iters = int(_pick(args.stage1a_iters, 80, 80, flagship=flagship))
    stage1b_iters = int(_pick(args.stage1b_iters, 80, 80, flagship=flagship))
    stage3a_iters_raw = int(_pick(args.stage3a_iters, 180, 180, flagship=flagship))
    stage3b_iters_raw = int(_pick(args.stage3b_iters, 100, 100, flagship=flagship))

    # Stage 3 PPO batches stay calibrated at 32; --v5-flagship boosts Stage 1 collection batches (96/64/32/...)
    s3_batch_size = int(args.batch_size) if args.batch_size is not None else 32
    s3_mb24 = int(args.max_batch_24) if args.max_batch_24 is not None else 24
    s3_mb48 = int(args.max_batch_48) if args.max_batch_48 is not None else 12
    s3_mbm = int(args.max_batch_mech) if args.max_batch_mech is not None else 16
    s3_mbmh = int(args.max_batch_mech_heavy) if args.max_batch_mech_heavy is not None else 8
    s3_mbc = int(args.max_batch_comp) if args.max_batch_comp is not None else 12
    s3_mbmo = int(args.max_batch_mother) if args.max_batch_mother is not None else 8

    def _s1_bs(s1_exp: Optional[int], shared_exp: Optional[int], flag_v: int, std_v: int) -> int:
        if s1_exp is not None:
            return int(s1_exp)
        if shared_exp is not None:
            return int(shared_exp)
        return int(flag_v if flagship else std_v)

    s1_batch_size = _s1_bs(args.stage1_batch_size, args.batch_size, 96, 32)
    s1_mb24 = _s1_bs(args.stage1_max_batch_24, args.max_batch_24, 64, 24)
    s1_mb48 = _s1_bs(args.stage1_max_batch_48, args.max_batch_48, 32, 12)
    s1_mbm = _s1_bs(args.stage1_max_batch_mech, args.max_batch_mech, 48, 16)
    s1_mbmh = _s1_bs(args.stage1_max_batch_mech_heavy, args.max_batch_mech_heavy, 24, 8)
    s1_mbc = _s1_bs(args.stage1_max_batch_comp, args.max_batch_comp, 32, 12)
    s1_mbmo = _s1_bs(args.stage1_max_batch_mother, args.max_batch_mother, 24, 8)

    filter_teacher_vs_hold = bool(_pick(args.filter_teacher_vs_hold, True, True, flagship=flagship))
    smooth_alpha_ceiling = bool(_pick(args.smooth_alpha_ceiling, True, True, flagship=flagship))
    late_warmup_choices = (
        _parse_nonneg_int_csv(args.late_warmup_choices, flag_name="--late-warmup-choices")
        if args.late_warmup_choices is not None
        else (0, 96, 224, 352)
    )

    alpha_max = float(_pick(args.alpha_max, 0.25, 0.25, flagship=flagship))
    probe_every = int(_pick(args.probe_every, 4, 4, flagship=flagship))
    beta_search = float(_pick(args.beta_search, 0.05, 0.0, flagship=flagship))
    eval_every = int(_pick(args.eval_every, 25, 25, flagship=flagship))
    save_every = int(_pick(args.save_every, 25, 25, flagship=flagship))
    compile_omniplan_step = bool(_pick(args.compile_omniplan_step, True, False, flagship=flagship))
    fast_fp32_clip = bool(_pick(args.fast_fp32_clip, True, False, flagship=flagship))
    env_prefetch = bool(_pick(args.env_prefetch, True, False, flagship=flagship))

    full_eval_at_handoffs = bool(_pick(args.full_eval_at_handoffs, True, False, flagship=flagship))
    if args.full_eval_milestones is not None:
        full_eval_milestones = _parse_milestones_csv(args.full_eval_milestones)
    elif full_eval_at_handoffs:
        full_eval_milestones = _compute_handoff_milestones(
            stage=stage,
            stage1a_iters=stage1a_iters,
            stage1b_iters=stage1b_iters,
            stage3a_iters=stage3a_iters_raw,
            stage3b_iters=stage3b_iters_raw,
            stage3b_start_iter=args.stage3b_start_iter,
        )
    else:
        full_eval_milestones = ()

    if args.full_eval_every is not None:
        full_eval_every = int(args.full_eval_every)
    elif len(full_eval_milestones) > 0:
        full_eval_every = 0
    else:
        full_eval_every = 100

    stage1_cfg: Optional[Stage1DaggerConfig] = None
    if stage in ("1", "all"):
        stage1_cfg = Stage1DaggerConfig(
            out_dir=str(args.out_dir),
            size=size,
            temporal_mode=temporal_mode,
            pair_mem_mode=pair_mem_mode,
            use_intent_memory=use_intent_memory,
            clean_readout=clean_readout,
            n_refine_steps=n_refine_steps,
            window=int(args.window),
            patch=int(args.patch),
            refresh=int(args.refresh),
            deadband=float(args.deadband),
            sigma_min=float(args.sigma_min),
            sigma_max=float(args.sigma_max),
            use_temporal_transformer=bool(args.temporal_transformer),
            grad_ckpt=grad_ckpt,
            bf16=bf16,
            safe_init_gain=float(args.safe_init_gain),
            omniplan_dir=args.omniplan_dir,
            allow_partial_oracle=bool(args.allow_partial_oracle),
            oracle_prob=float(args.oracle_prob),
            fault_static_mpc_prob=float(args.fault_static_mpc_prob),
            oracle_replan_every=int(args.oracle_replan_every),
            compile_omniplan_step=compile_omniplan_step,
            fast_fp32_clip=fast_fp32_clip,
            env_prefetch=env_prefetch,
            env_workers=int(args.env_workers),
            filter_teacher_vs_hold=filter_teacher_vs_hold,
            teacher_exec_noise_std=float(args.teacher_exec_noise_std),
            teacher_exec_noise_prob=float(args.teacher_exec_noise_prob),
            relabel_chunk_units=args.relabel_chunk_units,
            update_micro_batch=args.update_micro_batch,
            demo_cache_dir=args.demo_cache_dir,
            demo_cache_mode=args.demo_cache_mode,
            stage1a_iters=stage1a_iters,
            stage1b_iters=stage1b_iters,
            interleave_1a_every=int(args.stage1_interleave_1a_every),
            batch_size=s1_batch_size,
            max_batch_24=s1_mb24,
            max_batch_48=s1_mb48,
            max_batch_mech=s1_mbm,
            max_batch_mech_heavy=s1_mbmh,
            max_batch_comp=s1_mbc,
            max_batch_mother=s1_mbmo,
            episode_steps=int(args.episode_steps),
            max_prehistory=int(args.max_prehistory),
            use_work_order=bool(args.use_work_order),
            use_mother_graph=bool(args.use_mother_graph),
            prioritize_long_cross=bool(args.prioritize_long_cross),
            guard_mode=args.guard_mode,
            updates_per_iter=int(args.stage1_updates_per_iter),
            use_aux_sysid=bool(args.use_aux_sysid),
            lr=float(args.stage1_lr),
            optimizer=str(args.stage1_optimizer),
            muon_lr_mult=float(args.stage1_muon_lr_mult),
            ema_tau=float(args.ema_tau),
            seed=int(args.seed),
            device=str(args.device),
            log_every=int(args.log_every),
            save_every=save_every,
            eval_every=eval_every,
            eval_steps=int(args.eval_steps),
            eval_n_scale=float(args.eval_n_scale),
            eval_suites=eval_suites,
            full_eval_every=full_eval_every,
            full_eval_milestones=full_eval_milestones,
            full_eval_steps=int(args.full_eval_steps),
            full_eval_n_scale=float(args.full_eval_n_scale),
            final_full_eval=(bool(args.final_full_eval) if stage == "1" else False),
            resume=args.resume,
            stop_after=args.stop_after,
        )

    stage3_cfg: Optional[V5Stage3Config] = None
    if stage in ("3a", "3b", "all"):
        if stage == "3a":
            s3a_n = stage3a_iters_raw
            s3b_n = 0
            s3b_start = None
        elif stage == "3b":
            s3a_n = 0
            s3b_n = stage3b_iters_raw
            s3b_start = 0
        else:
            s3a_n = stage3a_iters_raw
            s3b_n = stage3b_iters_raw
            s3b_start = args.stage3b_start_iter

        planned_total = (
            (stage1a_iters + stage1b_iters + s3a_n + s3b_n) if stage == "all" else (s3a_n + s3b_n)
        )
        stage3_cfg = V5Stage3Config(
            out_dir=str(args.out_dir),
            size=size,
            temporal_mode=temporal_mode,
            pair_mem_mode=pair_mem_mode,
            use_intent_memory=use_intent_memory,
            clean_readout=clean_readout,
            n_refine_steps=n_refine_steps,
            window=int(args.window),
            patch=int(args.patch),
            refresh=int(args.refresh),
            deadband=float(args.deadband),
            sigma_min=float(args.sigma_min),
            sigma_max=float(args.sigma_max),
            use_temporal_transformer=bool(args.temporal_transformer),
            grad_ckpt=grad_ckpt,
            bf16=bf16,
            safe_init_gain=float(args.safe_init_gain),
            stage3a_iters=s3a_n,
            stage3b_iters=s3b_n,
            stage3b_start_iter=s3b_start,
            batch_size=s3_batch_size,
            max_batch_24=s3_mb24,
            max_batch_48=s3_mb48,
            max_batch_mech=s3_mbm,
            max_batch_mech_heavy=s3_mbmh,
            max_batch_comp=s3_mbc,
            max_batch_mother=s3_mbmo,
            micro_batch=int(args.micro_batch),
            micro_batch_48=int(args.micro_batch_48),
            time_chunk=int(args.time_chunk),
            time_chunk_48=int(args.time_chunk_48),
            episode_steps=int(args.episode_steps),
            max_prehistory=int(args.max_prehistory),
            groups=int(args.groups),
            use_work_order=bool(args.use_work_order),
            use_mother_graph=bool(args.use_mother_graph),
            prioritize_long_cross=bool(args.prioritize_long_cross),
            guard_mode=args.guard_mode,
            omniplan_dir=args.omniplan_dir,
            allow_partial_oracle=bool(args.allow_partial_oracle),
            oracle_prob=float(args.oracle_prob),
            fault_static_mpc_prob=float(args.fault_static_mpc_prob),
            oracle_replan_every=int(args.oracle_replan_every),
            compile_omniplan_step=compile_omniplan_step,
            fast_fp32_clip=fast_fp32_clip,
            env_prefetch=env_prefetch,
            env_workers=int(args.env_workers),
            relabel_chunk_units=args.relabel_chunk_units,
            alpha_max=alpha_max,
            smooth_alpha_ceiling=smooth_alpha_ceiling,
            late_warmup_choices=late_warmup_choices,
            min_stage1_full720_score=args.min_stage1_full720_score,
            probe_every=probe_every,
            probe_max_units=int(args.probe_max_units),
            probe_max_steps=int(args.probe_max_steps),
            auto_lock_stage3b=bool(args.auto_lock_stage3b),
            beta_search=beta_search,
            handback_search_every=int(args.handback_search_every),
            handback_search_units=int(args.handback_search_units),
            handback_search_candidates=int(args.handback_search_candidates),
            handback_search_horizon=int(args.handback_search_horizon),
            handback_random_floor_frac=float(args.handback_random_floor_frac),
            handback_refractory_ticks=int(args.handback_refractory_ticks),
            stage3b_disable_handback_search=bool(args.stage3b_disable_handback_search),
            use_critic=bool(args.use_critic),
            use_aux_sysid=bool(args.use_aux_sysid),
            ppo_epochs=int(args.ppo_epochs),
            lr=float(args.lr),
            ema_tau=float(args.ema_tau),
            seed=int(args.seed),
            device=str(args.device),
            log_every=int(args.log_every),
            save_every=save_every,
            eval_every=eval_every,
            eval_steps=int(args.eval_steps),
            eval_n_scale=float(args.eval_n_scale),
            eval_suites=eval_suites,
            full_eval_every=full_eval_every,
            full_eval_milestones=full_eval_milestones,
            full_eval_steps=int(args.full_eval_steps),
            full_eval_n_scale=float(args.full_eval_n_scale),
            final_full_eval=bool(args.final_full_eval),
            init_from=args.init_from,
            resume=args.resume,
            stop_after=args.stop_after,
            planned_total_steps=int(planned_total),
        )

    return stage, stage1_cfg, stage3_cfg


def run_cli(
    argv: Optional[Sequence[str]] = None,
    *,
    teacher_bank: Optional[CausalTeacherBank] = None,
) -> dict[str, Any]:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    stage, stage1_cfg, stage3_cfg = build_v5_configs_from_args(args)
    return run_v5_unified_pipeline(
        stage=stage,  # type: ignore[arg-type]
        stage1_cfg=stage1_cfg,
        stage3_cfg=stage3_cfg,
        teacher_bank=teacher_bank,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    run_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
