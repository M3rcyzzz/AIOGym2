#!/usr/bin/env python3
"""Unified Pure-DEV v2 9-Track Extended Benchmark Evaluator CLI (`scripts/eval_dev_v2.py`).

Evaluates ANY pure-public deployable controller (`AIOM6PublicController` / `M6Policy`,
`AIOM2Controller` OmniPlan, `Hold`, or custom `PublicController` plugin) on **Pure-DEV ONLY**
(`pure_dev_only=True, frozen_eval_touched=False`) across all 9 unified `0-100` scored tracks
(+ `dev-mech-train6` raw diagnostic):

  - Legacy 6 `full_720` tracks (`dev_v1_score`, exact backward-compatible refs):
      `dev-linear-12x5`, `dev-linear-24x10`, `dev-linear-48x20`,
      `dev-wired-normal-12x5`, `dev-fault-12x5`, `dev-blind-12x5` (+ `dev-mech-train6` raw diag)
  - New 3 Pure-DEV pillars (`dev_v2_new3_score`, seeds `991xxx`/`992xxx`/`995xxx`):
      `dev-siso-1x1`, `dev-stitch-n48` (`{P, U1, U2}`), `dev-invariance-adaptation` (Probe A & B)
  - Headline `dev_v2_score`: unweighted mean of all 9 scored `0-100` tracks + overall `safe_pct`.

Examples:
  # Full 9-track Pure-DEV v2 evaluation on an AIO M.6 checkpoint
  python scripts/eval_dev_v2.py --ckpt runs/m6/best_full720.pt --device cuda --json-out reports/dev_v2.json

  # Fast 384-step 9-track screen
  python scripts/eval_dev_v2.py --ckpt runs/m6/actor.pt --fast --json-out reports/dev_v2_fast.json

  # New 3 DEV pillars only (SISO 1x1 + N=48 Stitching + Invariance/Adaptation)
  python scripts/eval_dev_v2.py --hold --only-new3 --json-out /tmp/hold_new3.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.dev_diag_720 import dumps_strict_json
from aio.m4.dev_v2 import (
    evaluate_dev_v2,
    format_dev_v2_summary_table,
    load_dev_v2_controller,
    resolve_device,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified Pure-DEV v2 9-Track Extended 0-100 Benchmark Evaluator"
    )
    ap.add_argument(
        "--ckpt", "--actor", dest="ckpt", type=str, default=None,
        help="Deployable AIO M.6 or AIO M.2 OmniPlan checkpoint (.pt)",
    )
    ap.add_argument(
        "--hold", action="store_true", default=False,
        help="Evaluate zero-move Hold baseline (scores 0.00/100 across all 9 tracks)",
    )
    ap.add_argument(
        "--plugin", type=str, default=None,
        help="Optional hflash.bench.plugin controller spec (`module:factory`)",
    )
    ap.add_argument(
        "--plugin-arg", type=str, default=None,
        help="Optional argument passed to `--plugin` factory",
    )
    ap.add_argument(
        "--controller-type", type=str, default="auto", choices=("auto", "m7", "m6", "m2"),
        help="Checkpoint controller loader mode (default: auto)",
    )
    ap.add_argument(
        "--fast", action="store_true", default=False,
        help="Run fast 384-step screen mode across all evaluated tracks (legacy screen_384 + half-budget new3)",
    )
    ap.add_argument(
        "--only-new3", action="store_true", default=False,
        help="Run ONLY the 3 new Pure-DEV pillars (dev-siso-1x1, dev-stitch-n48, dev-invariance-adaptation)",
    )
    ap.add_argument(
        "--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"),
        help="Execution device (default: auto)",
    )
    ap.add_argument(
        "--units", type=str, default="physical", choices=("physical", "normalized"),
        help="Public observation unit framing (default: physical)",
    )
    ap.add_argument(
        "--cuda-graph", action=argparse.BooleanOptionalAction, default=False,
        help="Opt-in CUDA-Graph step acceleration for M.6 / M.7-Deep controllers on CUDA (default: False)",
    )
    ap.add_argument(
        "--bf16", action=argparse.BooleanOptionalAction, default=False,
        help="Opt-in BF16 shadow weights/autocast for M.6 / M.7-Deep controllers on CUDA (default: False)",
    )
    # Granular optional overrides (default: canonical full / fast preset values)
    ap.add_argument("--legacy-steps", type=int, default=None, help="Override legacy DEV suite rollout horizon")
    ap.add_argument("--legacy-n-scale", type=float, default=None, help="Override legacy DEV suite unit scale")
    ap.add_argument("--siso-steps", type=int, default=None, help="Override dev-siso-1x1 horizon (default: 720)")
    ap.add_argument("--siso-n-per-cat", type=int, default=None, help="Override dev-siso-1x1 units per category (default: 2)")
    ap.add_argument("--stitch-steps", type=int, default=None, help="Override dev-stitch-n48 horizon (default: 384)")
    ap.add_argument("--stitch-n-loops", type=int, default=None, help="Override dev-stitch-n48 total loop count N (default: 48)")
    ap.add_argument("--stitch-n-targets", type=int, default=None, help="Override dev-stitch-n48 target loop count (default: 4)")
    ap.add_argument("--inv-steps", type=int, default=None, help="Override dev-invariance-adaptation horizon (default: 256)")
    ap.add_argument("--inv-n-units", type=int, default=None, help="Override dev-invariance-adaptation units per probe (default: 4)")
    ap.add_argument("--inv-pre-steps", type=int, default=None, help="Override dev-invariance-adaptation prehistory ticks (default: 36)")
    ap.add_argument(
        "--json-out", "--out", dest="json_out", type=str, default=None,
        help="Optional strict RFC-8259 JSON report output path",
    )
    ap.add_argument(
        "--quiet", action="store_true", default=False,
        help="Suppress human-readable summary table on stdout",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dev = resolve_device(args.device)
    ctl, meta = load_dev_v2_controller(
        args.ckpt,
        hold=bool(args.hold),
        plugin=args.plugin,
        plugin_arg=args.plugin_arg,
        controller_type=args.controller_type,
        device=dev,
        units=args.units,
        use_cuda_graph=bool(args.cuda_graph),
        amp=bool(args.bf16),
    )
    try:
        report = evaluate_dev_v2(
            ctl,
            controller_meta=meta,
            mode="fast" if bool(args.fast) else "full",
            only_new3=bool(args.only_new3),
            device=dev,
            units=args.units,
            legacy_steps=args.legacy_steps,
            legacy_n_scale=args.legacy_n_scale,
            siso_steps=args.siso_steps,
            siso_n_per_cat=args.siso_n_per_cat,
            stitch_steps=args.stitch_steps,
            stitch_n_loops=args.stitch_n_loops,
            stitch_n_targets=args.stitch_n_targets,
            inv_steps=args.inv_steps,
            inv_n_units=args.inv_n_units,
            inv_pre_steps=args.inv_pre_steps,
        )
    finally:
        rel_fn = getattr(ctl, "release_cuda_graphs", None)
        if callable(rel_fn):
            rel_fn()
    if args.json_out:
        out_p = Path(args.json_out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(dumps_strict_json(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(format_dev_v2_summary_table(report), flush=True)
        if args.json_out:
            print(f"Wrote strict RFC-8259 JSON report ({report['schema']}) -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
