#!/usr/bin/env python3
"""Zero-simulation offline CLI for the exact 33-Quiet / 25-Active Hold-Window diagnostic.

Audits saved `dev_diag_720` JSON reports or `eval_full_720_step*.json` wrappers in <1 ms
using the cached 58-unit Hold `pre_32` in-band mask in `aio/m4/dev_bench_refs.json`,
matching Issue #591 Comment #14 exactly.

Examples:
  # Single report
  python scripts/eval_hold_window_split.py --report V4.2=/path/to/eval_full_720_step100.json

  # Side-by-side comparison with pairwise Active-25 vs-ref deltas
  python scripts/eval_hold_window_split.py \\
      --report V2=/path/to/v2_step100.json \\
      --report V4.2=/path/to/v42_step100.json \\
      --ref V2

  # Machine-readable strict RFC-8259 JSON output
  python scripts/eval_hold_window_split.py --report V4.2=/path/to/v42_step100.json --json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.dev_diag_720 import (
    HOLD_WINDOW_SPLIT_SUITES,
    _clean_float,
    _extract_unit_scored_losses,
    _unwrap_dev_720_report,
    dumps_strict_json,
    load_dev_bench_refs,
    load_hold_pre32_mask,
    score_dev_report_0_100,
    summarize_hold_window_split,
)

CLI_SCHEMA_VERSION: str = "aio-hold-window-split/1.0"


def parse_report_spec(raw: str) -> tuple[str, Path]:
    """Parse `LABEL=PATH` (or bare `PATH`, using file stem as label)."""
    text = str(raw).strip()
    if not text:
        raise ValueError("Empty --report specification")
    if "=" in text:
        label, path_str = text.split("=", 1)
        label = label.strip()
        path_str = path_str.strip()
        if not label:
            raise ValueError(f"Empty label in --report {raw!r}; expected LABEL=PATH")
        if not path_str:
            raise ValueError(f"Empty path in --report {raw!r}; expected LABEL=PATH")
        return label, Path(path_str).expanduser()
    p = Path(text).expanduser()
    return p.stem, p


def _load_json_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Report JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}, got {type(data).__name__}")
    return data


def extract_full720_score_and_breadth(
    raw_json: Mapping[str, Any],
    *,
    refs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Extract exact `full_720` 0-100 bench score and `N/58` beats-Hold breadth when available."""
    rep, wrapper = _unwrap_dev_720_report(raw_json)
    ref_data = refs if refs is not None else load_dev_bench_refs()

    step: Optional[int] = None
    raw_step = wrapper.get("step") if wrapper is not None else rep.get("step")
    if raw_step is not None:
        try:
            step = int(raw_step)
        except (TypeError, ValueError):
            step = None

    bench_score: Optional[float] = _clean_float(rep.get("bench_score"))
    if bench_score is None and wrapper is not None and isinstance(wrapper.get("dev_eval"), Mapping):
        bench_score = _clean_float(wrapper["dev_eval"].get("bench_score"))
    if bench_score is None:
        scored = score_dev_report_0_100(rep, refs=ref_data)
        bench_score = _clean_float(scored.get("bench_score"))

    beats_hold_units: Optional[int] = None
    beats_hold_total: Optional[int] = None
    full_suites_ref = ((ref_data.get("modes") or {}).get("full_720") or {}).get("suites")
    suites_map = rep.get("suites")
    if isinstance(full_suites_ref, Mapping) and isinstance(suites_map, Mapping):
        beats = 0
        total = 0
        ok = True
        for sname in HOLD_WINDOW_SPLIT_SUITES:
            sres = suites_map.get(sname)
            sref = full_suites_ref.get(sname)
            if not isinstance(sres, Mapping) or not isinstance(sref, Mapping):
                ok = False
                break
            u_losses = _extract_unit_scored_losses(sres)
            h_losses = sref.get("hold_losses")
            if (
                u_losses is None
                or not isinstance(h_losses, list)
                or len(u_losses) != len(h_losses)
            ):
                ok = False
                break
            for ul, hl in zip(u_losses, h_losses):
                tol = max(1e-4, 1e-6 * abs(float(hl)))
                if float(ul) < float(hl) - tol:
                    beats += 1
            total += len(h_losses)
        if ok and total > 0:
            beats_hold_units = int(beats)
            beats_hold_total = int(total)

    return {
        "step": step,
        "bench_score": bench_score,
        "beats_hold_units": beats_hold_units,
        "beats_hold_total": beats_hold_total,
    }


def _fmt_opt_float(val: Optional[float], prec: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.{prec}f}{suffix}"


def render_markdown_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    ref_label: Optional[str] = None,
) -> str:
    """Render a crisp GitHub-Flavored Markdown comparison table."""
    has_score = any(r.get("bench_score") is not None for r in rows)
    has_breadth = any(r.get("beats_hold_units") is not None for r in rows)
    has_ref = any((r.get("summary") or {}).get("has_ref") for r in rows)

    headers: list[str] = ["Run"]
    aligns: list[str] = ["---"]
    if has_score:
        headers.append("full_720 Score")
        aligns.append("---:")
    if has_breadth:
        headers.append("Beats Hold")
        aligns.append("---:")
    headers.extend(
        [
            "Quiet-33 KO ↓",
            "Active-25 pre32 IB ↑",
            "Active-25 post96 IB ↑",
            "Active-25 pre32 cmd_tv",
        ]
    )
    aligns.extend(["---:", "---:", "---:", "---:"])
    if has_ref:
        ref_tag = ref_label or "Ref"
        headers.extend(
            [
                f"Active-25 tv↓ vs {ref_tag}",
                f"Active-25 post96 IB vs {ref_tag} (+/-/=)",
            ]
        )
        aligns.extend(["---:", "---:"])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for r in rows:
        label = str(r["label"])
        summ = r["summary"]
        q = summ["quiet33"]
        a = summ["active25"]
        cells: list[str] = [label]
        if has_score:
            cells.append(_fmt_opt_float(r.get("bench_score"), 2))
        if has_breadth:
            bu = r.get("beats_hold_units")
            bt = r.get("beats_hold_total")
            cells.append(f"{int(bu)}/{int(bt)}" if (bu is not None and bt is not None) else "—")
        cells.append(f"{int(q['knocked_out'])}/{int(q['n'])}")
        cells.append(_fmt_opt_float(a.get("pre32_in_band_pct"), 2, "%"))
        cells.append(_fmt_opt_float(a.get("post96_in_band_pct"), 2, "%"))
        cells.append(_fmt_opt_float(a.get("pre32_cmd_tv"), 4))
        if has_ref:
            if ref_label is not None and label == ref_label and bool(r.get("is_ref_self", False)):
                cells.append("— (ref)")
                cells.append("— (ref)")
            elif a.get("lower_pre32_cmd_tv_count") is not None:
                cells.append(f"{int(a['lower_pre32_cmd_tv_count'])}/{int(a['n'])}")
                cells.append(
                    f"+{int(a['post96_in_band_improved'])}/-{int(a['post96_in_band_worse'])}/={int(a['post96_in_band_tied'])}"
                )
            else:
                cells.append("—")
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Offline 33-Quiet / 25-Active Hold-Window Split Diagnostic CLI "
            "(zero Hold re-simulation; matches Issue #591 Comment #14)."
        )
    )
    ap.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeatable report spec (LABEL=PATH, or bare PATH) pointing to a dev_diag_720 or eval_full_720 JSON.",
    )
    ap.add_argument(
        "--ref",
        type=str,
        default=None,
        metavar="LABEL",
        help="Optional LABEL from --report to use as pairwise Active-25 comparison reference.",
    )
    ap.add_argument(
        "--ref-path",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional standalone JSON report path to use as pairwise Active-25 comparison reference.",
    )
    ap.add_argument(
        "--refs-json",
        type=Path,
        default=None,
        help="Optional override path to dev_bench_refs.json (default: aio/m4/dev_bench_refs.json).",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit strict RFC-8259 JSON summary to stdout instead of Markdown table.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.ref is not None and args.ref_path is not None:
        ap.error("--ref and --ref-path are mutually exclusive")

    specs: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    for raw_spec in args.report:
        label, path = parse_report_spec(raw_spec)
        if label in seen_labels:
            ap.error(f"Duplicate --report label: {label!r}")
        seen_labels.add(label)
        specs.append((label, path))

    refs = load_dev_bench_refs(args.refs_json)
    hold_mask = load_hold_pre32_mask(args.refs_json)

    loaded: dict[str, dict[str, Any]] = {label: _load_json_report(path) for label, path in specs}

    ref_report: Optional[Mapping[str, Any]] = None
    ref_label: Optional[str] = None
    ref_self_label: Optional[str] = None
    if args.ref is not None:
        if args.ref not in loaded:
            ap.error(f"--ref {args.ref!r} does not match any --report label ({', '.join(loaded)})")
        ref_report = loaded[args.ref]
        ref_label = str(args.ref)
        ref_self_label = str(args.ref)
    elif args.ref_path is not None:
        rp = Path(args.ref_path).expanduser()
        ref_report = _load_json_report(rp)
        ref_label = rp.stem

    rows: list[dict[str, Any]] = []
    reports_json: dict[str, Any] = {}
    for label, path in specs:
        raw_obj = loaded[label]
        summary = summarize_hold_window_split(raw_obj, hold_mask=hold_mask, ref_report=ref_report)
        meta = extract_full720_score_and_breadth(raw_obj, refs=refs)
        row = {
            "label": label,
            "path": str(path),
            "step": meta["step"],
            "bench_score": meta["bench_score"],
            "beats_hold_units": meta["beats_hold_units"],
            "beats_hold_total": meta["beats_hold_total"],
            "is_ref_self": bool(ref_self_label is not None and label == ref_self_label),
            "summary": summary,
        }
        rows.append(row)
        reports_json[label] = {
            "path": str(path),
            "step": meta["step"],
            "bench_score": meta["bench_score"],
            "beats_hold_units": meta["beats_hold_units"],
            "beats_hold_total": meta["beats_hold_total"],
            "summary": summary,
        }

    if args.json:
        payload = {
            "schema": CLI_SCHEMA_VERSION,
            "ref_label": ref_label,
            "reports": reports_json,
        }
        print(dumps_strict_json(payload, indent=2), flush=True)
    else:
        print(render_markdown_table(rows, ref_label=ref_label), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
