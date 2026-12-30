#!/usr/bin/env python3
"""§3.8 Standardized Action-Mode & Valve-Pathology Diagnostic CLI (`scripts/audit_valve_modes.py`).

Offline, zero-simulation audit of saved AIOGym2 evaluation JSON artifacts (`eval_full_720_*.json`,
`aio-dev-720-diag/1.0`, `eval_dev_v2_*.json`, §3.8 wired/quiet bundles, and generic per-unit
telemetry JSONs). Always leads with exact `0-100` score (`0 = Hold`, `100 = Causal Oracle`) +
`Safety %` + raw `J` alongside per-suite and worst-offender valve-effort / pathology breakdowns
(Constitution §3.8 & §4).

Examples:
  # Single evaluation JSON audit (Markdown table)
  python scripts/audit_valve_modes.py --eval-json path/to/eval_full_720_step100.json

  # Candidate vs. baseline side-by-side comparison (including score-vs-J divergence & regressions)
  python scripts/audit_valve_modes.py \
      --eval-json path/to/candidate.json \
      --compare path/to/baseline.json \
      --top-k 10 --format md

  # Machine-readable strict RFC-8259 JSON output
  python scripts/audit_valve_modes.py --eval-json path/to/eval.json --format json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.valve_audit import (
    audit_eval_json,
    compare_eval_audits,
    dumps_strict_json,
    format_comparison_markdown,
    format_eval_audit_markdown,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "§3.8 Standardized Action-Mode & Valve-Pathology Diagnostic CLI "
            "(exact 0-100 score + Safety % + raw J + per-suite & worst-offender valve pathologies)."
        )
    )
    ap.add_argument(
        "--eval-json",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to candidate evaluation JSON artifact (eval_full_720, dev_v2, §3.8, or unit telemetry).",
    )
    ap.add_argument(
        "--compare",
        type=Path,
        default=None,
        metavar="BASELINE_JSON",
        help="Optional baseline evaluation JSON artifact for side-by-side diff & score-vs-J audit.",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of worst-offender units (and top regressions/improvements) to display (default: 10).",
    )
    ap.add_argument(
        "--format",
        dest="output_format",
        type=str,
        default="md",
        choices=("md", "json"),
        help="Output format: 'md' (GitHub-Flavored Markdown) or 'json' (strict RFC-8259 JSON) (default: md).",
    )
    ap.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional display label for --eval-json (defaults to file stem).",
    )
    ap.add_argument(
        "--baseline-label",
        type=str,
        default=None,
        help="Optional display label for --compare baseline (defaults to file stem).",
    )
    ap.add_argument(
        "--refs-json",
        type=Path,
        default=None,
        help="Optional override path to dev_bench_refs.json for exact 0-100 rescoring.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file path to write the rendered Markdown or strict JSON report.",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress stdout output (useful with --out).",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.top_k < 1:
        ap.error("--top-k must be >= 1")

    if args.compare is not None:
        result = compare_eval_audits(
            args.eval_json,
            args.compare,
            top_k=int(args.top_k),
            refs_path=args.refs_json,
            candidate_label=args.label,
            baseline_label=args.baseline_label,
        )
        rendered = (
            dumps_strict_json(result, indent=2) + "\n"
            if args.output_format == "json"
            else format_comparison_markdown(result, top_k=int(args.top_k))
        )
    else:
        result = audit_eval_json(
            args.eval_json,
            top_k=int(args.top_k),
            refs_path=args.refs_json,
            label=args.label,
        )
        rendered = (
            dumps_strict_json(result, indent=2) + "\n"
            if args.output_format == "json"
            else format_eval_audit_markdown(result, top_k=int(args.top_k))
        )

    if args.out is not None:
        out_p = args.out.expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")

    if not args.quiet:
        sys.stdout.write(rendered)
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
