#!/usr/bin/env python3
"""CLI for the Automated Phase-1 Flywheel Evaluation Gate (`aio.m5_search.flywheel_eval`).

Evaluates a sequence of AIO M.5 checkpoints (`--ckpts ...` or auto-discovered from `--run-dir`)
strictly on Pure-DEV 720-step suites (ZERO frozen-bench peeking) in TWO strictly comparable
modes on the exact same `ProcessBatch` instances:
  1. Pure-Neural Deploy Student (`AIOM5PublicController`, ZERO search/critic/formulas)
  2. Causal Real-Hflash Search-Augmented Policy (`search_at_fork` with `batch.freeze_at(k)`
     + `resample_future_disturbances=True` + POMDP belief-set worlds on blind suites)

Cleanly separates three scientific verdicts:
  (A) `search_improves_control`: causal fork search vs current policy under unseen future disturbances
  (B) `student_independent_progress`: search-OFF student progression across rounds (with descriptive
      `retention_trend_ratio`, NOT standalone causal proof of distillation attribution)
  (C) `vs_public_omniplan`: strictly protocol-gated apples-to-apples comparison against live public
      `AIO M.2.30M.OmniPlan` (`M3rcyzzz/AIO1 @ 4eee8807456bc75cdd08a19050b1fedbe7ca795e`, `26.4990`
      on exact 720-step `n_scale=1.0` `dev-linear-12x5`) or a protocol-matched `--baseline-json`
      produced by `scripts/dev_720_diagnostic.py`.

Blind-control boundary (`dev-blind-12x5`):
  Explicitly distinguishes (1) utilizing passive/existing history, (2) utilizing externally provided
  excitation/probing, and (3) self-initiated active probing verified via masked/swapped-response ablation.

Examples:
  # Fast flywheel gate over auto-discovered checkpoints in a run directory:
  python scripts/eval_m5_flywheel.py --run-dir runs/m5_search_r1 --steps 720 --n-scale 0.25 \\
      --search-candidates 16 --search-horizon 48 --search-stride 4 --device cuda \\
      --out-json runs/m5_search_r1/flywheel_eval.json

  # Explicit checkpoint sequence on full 7 Pure-DEV suites with matched OmniPlan baseline JSON:
  python scripts/eval_m5_flywheel.py --ckpts iter0.pt iter25.pt iter50.pt iter100.pt \\
      --suites all --steps 720 --n-scale 1.0 --device cuda \\
      --baseline-json /path/to/omniplan_dev_diag_720.json \\
      --out-json /tmp/flywheel_full.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.dev_diag_720 import DEV_DIAG_SUITES
from aio.m4.m5_trainer import write_text_atomic
from aio.m5_search.flywheel_eval import (
    DEFAULT_FAST_FLYWHEEL_SUITES,
    DEFAULT_HOLD_REF_LINEAR_12X5,
    DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT,
    DEFAULT_MIN_RETENTION_RATIO,
    DEFAULT_OMNIPLAN_REF_LINEAR_12X5,
    FULL_DEV_FLYWHEEL_SUITES,
    FlywheelSearchEvalConfig,
    discover_run_checkpoints,
    dumps_strict_json,
    evaluate_flywheel_checkpoints,
    format_flywheel_markdown,
    format_flywheel_terminal_table,
)


def _resolve_device(raw_device: str) -> str:
    dev = str(raw_device).strip().lower()
    if dev == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if dev not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported --device {raw_device!r}; expected one of auto, cuda, cpu, mps")
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if dev == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("--device mps requested but MPS is not available")
    return dev


def _parse_suites(raw_suites: Optional[Sequence[str]]) -> list[str]:
    if not raw_suites:
        return list(DEFAULT_FAST_FLYWHEEL_SUITES)
    tokens: list[str] = []
    for item in raw_suites:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                tokens.append(s)
    if not tokens:
        return list(DEFAULT_FAST_FLYWHEEL_SUITES)
    if len(tokens) == 1 and tokens[0].lower() == "fast":
        return list(DEFAULT_FAST_FLYWHEEL_SUITES)
    if len(tokens) == 1 and tokens[0].lower() == "all":
        return list(FULL_DEV_FLYWHEEL_SUITES)
    unknown = [s for s in tokens if s not in DEV_DIAG_SUITES]
    if unknown:
        raise ValueError(
            f"Unknown DEV suite(s): {unknown}. Available: fast, all, {', '.join(FULL_DEV_FLYWHEEL_SUITES)}"
        )
    # Preserve order while deduplicating
    seen: set[str] = set()
    out: list[str] = []
    for s in tokens:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Automated Phase-1 Three-Metric Flywheel Gate on Pure-DEV 720-Step Suites"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--ckpts",
        nargs="+",
        type=str,
        default=None,
        help="Ordered sequence of checkpoint paths [ckpt_r0, ckpt_r1, ...] to evaluate",
    )
    src.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Run directory to auto-discover numerically ordered round checkpoints (ckpt_iter*.pt / actor_iter*.pt)",
    )
    ap.add_argument(
        "--prefer-actor",
        action="store_true",
        help="When using --run-dir and both ckpt_iter*.pt and actor_iter*.pt exist, prefer actor_iter*.pt",
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        type=str,
        default=None,
        help=(
            "Pure-DEV suite names (comma- or space-separated), 'fast' (default 4-suite gate: "
            f"{','.join(DEFAULT_FAST_FLYWHEEL_SUITES)}), or 'all' (all 7 DEV suites)"
        ),
    )
    ap.add_argument("--steps", type=int, default=720, help="Rollout horizon in ticks (default: 720)")
    ap.add_argument(
        "--n-scale",
        type=float,
        default=1.0,
        help="Unit-count scale factor (e.g. 0.25 for fast gate, 1.0 for full gate; default: 1.0)",
    )
    ap.add_argument("--search-candidates", type=int, default=16, help="Fork search candidates K (default: 16)")
    ap.add_argument("--search-horizon", type=int, default=48, help="Fork search rollout horizon H (default: 48)")
    ap.add_argument("--search-stride", type=int, default=4, help="Run fork search every N ticks (default: 4)")
    ap.add_argument(
        "--macro-len",
        type=int,
        default=None,
        help="Elite macro length L executed after a fork (default: matches --search-stride)",
    )
    ap.add_argument(
        "--n-belief-worlds",
        type=int,
        default=None,
        help="Override POMDP belief-world count (blind/unpaired suites always enforce >= 2)",
    )
    ap.add_argument(
        "--units",
        type=str,
        default="physical",
        choices=("physical", "normalized"),
        help="Public observation unit framing (default: physical)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu", "mps"),
        help="Execution device for policy, search, and linear simulation (default: auto)",
    )
    ap.add_argument("--calm", action="store_true", help="Disable stochastic noise for deterministic debugging")
    ap.add_argument(
        "--hold-ref",
        type=float,
        default=None,
        help=(
            "Optional custom Hold reference loss calibrated to the exact eval protocol "
            f"(omit to use canonical 720-step n_scale=1.0 dev-linear-12x5 constant "
            f"{DEFAULT_HOLD_REF_LINEAR_12X5:.4f} under strict protocol-matching guard)"
        ),
    )
    ap.add_argument(
        "--omniplan-ref",
        type=float,
        default=None,
        help=(
            "Optional custom AIO M.2.30M.OmniPlan reference loss calibrated to the exact eval protocol "
            f"(omit to use verified canonical 720-step n_scale=1.0 dev-linear-12x5 constant "
            f"{DEFAULT_OMNIPLAN_REF_LINEAR_12X5:.4f} from M3rcyzzz/AIO1 @ 4eee8807 under strict protocol guard)"
        ),
    )
    ap.add_argument(
        "--baseline-json",
        type=str,
        default=None,
        help=(
            "Path to a verified dev_diag_720 JSON report (e.g. OmniPlan @ 4eee8807) or combined "
            "{omniplan, hold} baseline bundle for apples-to-apples per-suite comparison"
        ),
    )
    ap.add_argument(
        "--hold-baseline-json",
        type=str,
        default=None,
        help="Optional separate dev_diag_720 JSON report for Hold per-suite apples-to-apples comparison",
    )
    ap.add_argument(
        "--min-retention-ratio",
        type=float,
        default=DEFAULT_MIN_RETENTION_RATIO,
        help=f"Minimum pure-neural distillation retention ratio (default: {DEFAULT_MIN_RETENTION_RATIO})",
    )
    ap.add_argument(
        "--max-boundary-push-out-pct",
        type=float,
        default=DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT,
        help=f"Maximum allowed final-student boundary push-out rate %% (default: {DEFAULT_MAX_BOUNDARY_PUSH_OUT_PCT})",
    )
    ap.add_argument("--seed", type=int, default=202605, help="Base deterministic seed for causal fork resampling")
    ap.add_argument("--out-json", type=str, default=None, help="Output path for strict RFC-8259 JSON report")
    ap.add_argument("--out-md", type=str, default=None, help="Optional output path for Markdown verdict table")
    ap.add_argument("--print-markdown", action="store_true", help="Print Markdown verdict table instead of monospace")
    ap.add_argument(
        "--strict-exit",
        action="store_true",
        help="Exit with code 1 if the Three-Metric Flywheel Gate verdict is FAIL",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress terminal summary output")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    device = _resolve_device(args.device)
    suites = _parse_suites(args.suites)

    if args.run_dir:
        ckpt_paths = discover_run_checkpoints(args.run_dir, prefer_full_ckpt=not bool(args.prefer_actor))
    else:
        ckpt_paths = [Path(p).expanduser() for p in args.ckpts]

    search_cfg = FlywheelSearchEvalConfig(
        search_candidates=int(args.search_candidates),
        search_horizon=int(args.search_horizon),
        search_stride=int(args.search_stride),
        macro_len=args.macro_len,
        seed=int(args.seed),
    )

    report = evaluate_flywheel_checkpoints(
        ckpt_paths,
        suites=suites,
        steps=int(args.steps),
        n_scale=float(args.n_scale),
        search_cfg=search_cfg,
        n_belief_worlds=args.n_belief_worlds,
        units=args.units,
        device=device,
        calm=bool(args.calm),
        hold_ref=float(args.hold_ref) if args.hold_ref is not None else None,
        omniplan_ref=float(args.omniplan_ref) if args.omniplan_ref is not None else None,
        baseline_json=args.baseline_json,
        hold_baseline_json=args.hold_baseline_json,
        min_retention_ratio=float(args.min_retention_ratio),
        max_boundary_push_out_pct=float(args.max_boundary_push_out_pct),
    )

    if args.out_json:
        out_json_path = Path(args.out_json).expanduser()
        write_text_atomic(out_json_path, dumps_strict_json(report, indent=2) + "\n")

    if args.out_md:
        out_md_path = Path(args.out_md).expanduser()
        write_text_atomic(out_md_path, format_flywheel_markdown(report))

    if not args.quiet:
        if args.print_markdown:
            print(format_flywheel_markdown(report), flush=True)
        else:
            print(format_flywheel_terminal_table(report), flush=True)
        if args.out_json:
            print(f"Wrote strict JSON report ({report['schema']}) -> {args.out_json}", flush=True)
        if args.out_md:
            print(f"Wrote Markdown verdict table -> {args.out_md}", flush=True)

    if args.strict_exit and not bool(report["verdict"]["flywheel_pass"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
