#!/usr/bin/env python3
"""Official CLI Evaluator & Reference Builder for AIOGym Bench v2.

Supports evaluating any deployable checkpoint (`AIO M.6` or `AIO M.2` / HF snapshot dir),
`Hold`, `Causal Oracle`, or `Static-model MPC` across any subset or all 4 locked v2 tracks:
  - `siso-1x1` (`32` units x `720` steps)
  - `wired-cascade-12x5` (`16` units x `720` steps)
  - `scale-invariance-n48` (`12` cases x `384` steps, N=48 stitched)
  - `invariance-adaptation` (`20` cases x `256` steps + 36-step prehistory)

Examples:
  # Evaluate a deployable AIO M.6 or AIO M.2 checkpoint against locked aio/bench_v2_refs.json:
  python scripts/eval_bench_v2.py --ckpt runs/m6/best_full720.pt --device cuda --json-out report.json

  # Evaluate baselines:
  python scripts/eval_bench_v2.py --hold --tracks siso-1x1
  python scripts/eval_bench_v2.py --static-mpc --device cuda
  python scripts/eval_bench_v2.py --oracle --device cuda

  # Build and lock aio/bench_v2_refs.json (runs Hold, Oracle, Static-MPC, and OmniPlan):
  python scripts/eval_bench_v2.py --ckpt /tmp/bench_v2_run/omniplan_30m_best.pt --device cuda --write-refs aio/bench_v2_refs.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.bench_v2 import (
    BENCH_V2_REFS_PATH,
    V2_NEW_TRACKS,
    build_locked_bench_v2_refs,
    format_bench_v2_summary,
    load_bench_v2_controller,
    load_bench_v2_refs,
    resolve_device,
    run_bench_v2,
)
from hflash.bench.scale import dumps_strict


def _parse_tracks(raw: Optional[Sequence[str]]) -> tuple[str, ...]:
    if not raw:
        return V2_NEW_TRACKS
    out: list[str] = []
    for item in raw:
        for tok in str(item).split(","):
            t = tok.strip()
            if not t:
                continue
            if t == "all":
                return V2_NEW_TRACKS
            if t not in V2_NEW_TRACKS:
                raise ValueError(f"Unknown track {t!r}; choose from {', '.join(V2_NEW_TRACKS)} or 'all'")
            if t not in out:
                out.append(t)
    return tuple(out) if out else V2_NEW_TRACKS


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AIOGym Bench v2 Unified 0-100 Evaluator & Reference Builder")
    ap.add_argument("--ckpt", type=str, default=None, help="Deployable AIO M.6 / AIO M.2 (.pt) or HF snapshot dir")
    ap.add_argument("--controller-type", type=str, default="auto", choices=("auto", "m7", "m6", "m2"))
    ap.add_argument("--hold", action="store_true", default=False, help="Evaluate zero-move Hold baseline (0/100)")
    ap.add_argument("--oracle", action="store_true", default=False, help="Evaluate Causal Oracle (wired_closed_loop=True)")
    ap.add_argument("--static-mpc", action="store_true", default=False, help="Evaluate Static-model MPC baseline")
    ap.add_argument(
        "--tracks",
        nargs="+",
        default=None,
        help="Subset of v2 tracks (comma or space separated): siso-1x1, wired-cascade-12x5, scale-invariance-n48, invariance-adaptation",
    )
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--refs", type=str, default=str(BENCH_V2_REFS_PATH), help="Path to locked bench_v2_refs.json")
    ap.add_argument("--no-refs", action="store_true", default=False, help="Ignore locked refs and compute fresh Hold/Oracle anchors")
    ap.add_argument(
        "--write-refs",
        type=str,
        default=None,
        help="Run Hold, Causal Oracle, Static-model MPC, and --ckpt (OmniPlan) to build & save strict RFC-8259 refs JSON",
    )
    ap.add_argument("--json-out", type=str, default=None, help="Optional path to save strict RFC-8259 evaluation JSON")
    ap.add_argument("--quiet", action="store_true", default=False)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dev = resolve_device(args.device)
    tracks = _parse_tracks(args.tracks)

    if args.write_refs:
        if not args.ckpt:
            raise ValueError("--write-refs requires --ckpt <omniplan_checkpoint_or_hf_dir>")
        refs_doc = build_locked_bench_v2_refs(
            omniplan_ckpt=args.ckpt,
            device=dev,
            tracks=tracks,
            progress=(not args.quiet),
        )
        out_p = Path(args.write_refs).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp.write_text(dumps_strict(refs_doc, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_p)
        if args.json_out:
            jp = Path(args.json_out).expanduser()
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(dumps_strict(refs_doc, indent=2) + "\n", encoding="utf-8")
        if not args.quiet:
            print(format_bench_v2_summary(refs_doc), flush=True)
            print(f"Wrote locked Bench v2 refs -> {out_p} ({out_p.stat().st_size:,} bytes)", flush=True)
        return 0

    ctl, mode, meta = load_bench_v2_controller(
        ckpt=args.ckpt,
        hold=bool(args.hold),
        oracle=bool(args.oracle),
        static_mpc=bool(args.static_mpc),
        controller_type=args.controller_type,
        device=dev,
        units="physical",
    )
    refs_doc = None
    refs_loaded_path: Optional[Path] = None
    if not args.no_refs:
        rp = Path(args.refs).expanduser()
        if rp.is_file():
            refs_doc = load_bench_v2_refs(rp)
            refs_loaded_path = rp

    report = run_bench_v2(
        ctl=ctl,
        mode=mode,
        controller_meta=meta,
        tracks=tracks,
        device=dev,
        refs=refs_doc,
        refs_path=refs_loaded_path,
    )
    if args.json_out:
        jp = Path(args.json_out).expanduser()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(dumps_strict(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(format_bench_v2_summary(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
