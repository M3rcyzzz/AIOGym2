#!/usr/bin/env python3
"""Pure-DEV 720-Step Time-Sliced, Event-Aligned & Equal-Budget Blind Diagnostic CLI.

Runs single-factor controlled ablations on any pure-public controller (`AIOM4PublicController`,
`AIOM5PublicController`, `Hold`, or custom `PublicController` plugins) strictly on 7 fresh DEV-only
suites (including `dev-wired-normal-12x5` with compiled `HflashWorkOrder` wiring across
`direct_actuator`, `built_in_sp`, `outer_pi_sp`, and `mixed`) disjoint from all frozen 8-track
AIOGym-Bench evaluation packs and the 20 frozen eval plants.

Examples:
  # Hold baseline smoke test
  python scripts/dev_720_diagnostic.py --hold --steps 64 --n-scale 0.25 --out /tmp/hold_smoke.json

  # Full 720-step diagnostic on an AIO M.4 checkpoint
  python scripts/dev_720_diagnostic.py --actor /path/to/best.pt --steps 720 --device cuda --out /tmp/m4_diag.json

  # Full 720-step diagnostic on an AIO M.5 deploy checkpoint
  python scripts/dev_720_diagnostic.py --plugin aio.m4.m5_controller:load_m5_controller --plugin-arg /path/to/best_full720.pt --steps 720 --units physical --out /tmp/m5_diag.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Callable, Optional

import torch

# Ensure repo root is importable when invoked as `python scripts/dev_720_diagnostic.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.core import model_name
from aio.m4.dev_diag_720 import (
    DEFAULT_STEPS,
    DEFAULT_SUITE_ORDER,
    DEV_DIAG_SUITES,
    dumps_strict_json,
    format_summary_table,
    run_dev_720_diagnostic,
)
from aio.m4.hflash_controller import AIOM4PublicController
from hflash.bench.plugin import build_controller
from hflash.control.baselines import Hold


def _resolve_device(raw_device: str) -> str:
    dev = str(raw_device).strip().lower()
    if dev not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported --device {raw_device!r}; expected one of cpu, cuda, mps")
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if dev == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("--device mps requested but MPS is not available")
    return dev


def _parse_suites(raw: str) -> list[str]:
    text = str(raw).strip()
    if not text or text.lower() == "all":
        return list(DEFAULT_SUITE_ORDER)
    out = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in out if s not in DEV_DIAG_SUITES]
    if unknown:
        raise ValueError(
            f"Unknown DEV diagnostic suite(s): {unknown}. Available: {', '.join(DEFAULT_SUITE_ORDER)}"
        )
    return out


def _build_controller_and_meta(
    args: argparse.Namespace,
    device: str,
) -> tuple[Any, dict[str, Any]]:
    modes = int(bool(args.actor)) + int(bool(args.hold)) + int(bool(args.plugin))
    if modes == 0:
        raise ValueError("Specify exactly one controller source: --actor <ckpt.pt>, --hold, or --plugin <spec>")
    if modes > 1:
        raise ValueError("--actor, --hold, and --plugin are mutually exclusive")

    if args.hold:
        return Hold, {
            "name": "Hold",
            "class": "Hold",
            "source": "builtin:hold",
            "privileged": False,
        }

    if args.actor:
        ckpt_path = Path(args.actor).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Actor checkpoint not found: {ckpt_path}")
        ctl = AIOM4PublicController.from_checkpoint(ckpt_path, device=device)
        meta: dict[str, Any] = {
            "name": model_name(ctl.cfg),
            "class": type(ctl).__name__,
            "source": str(ckpt_path),
            "config": ctl.cfg.to_dict(),
            "obs_contract": ctl.obs_contract.to_dict(),
            "privileged": False,
        }
        return ctl, meta

    # Generic hflash PublicController plugin (e.g. M.5 or external public controller)
    ctl, plugin_meta = build_controller(args.plugin, arg=args.plugin_arg, device=device)
    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError(f"Plugin {args.plugin!r} returned a PRIVILEGED controller; forbidden in DEV diag.")
    meta_out = dict(plugin_meta)
    meta_out.setdefault("class", type(ctl).__name__)
    meta_out["source"] = str(args.plugin)
    meta_out["privileged"] = False
    return ctl, meta_out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pure-DEV 720-Step Time-Sliced, Event-Aligned & Equal-Budget Blind Diagnostic Suite"
    )
    ap.add_argument(
        "--actor",
        type=str,
        default=None,
        help="Path to AIO M.4 DirectPolicy checkpoint (.pt) loaded via AIOM4PublicController.from_checkpoint",
    )
    ap.add_argument(
        "--hold",
        action="store_true",
        help="Evaluate zero-move Hold baseline instead of a neural checkpoint",
    )
    ap.add_argument(
        "--plugin",
        type=str,
        default=None,
        help="Optional hflash.bench.plugin controller spec (e.g. module:factory) for M.5 or custom PublicController",
    )
    ap.add_argument(
        "--plugin-arg",
        type=str,
        default=None,
        help="Optional argument passed to --plugin factory",
    )
    ap.add_argument(
        "--suites",
        type=str,
        default=",".join(DEFAULT_SUITE_ORDER),
        help=(
            "Comma-separated DEV suite names or 'all' "
            f"(default: {','.join(DEFAULT_SUITE_ORDER)})"
        ),
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Rollout horizon in steps (default: 720; use e.g. --steps 64 for fast smoke runs)",
    )
    ap.add_argument(
        "--n-scale",
        type=float,
        default=1.0,
        help="Scale factor on per-suite unit counts (default: 1.0; use e.g. 0.25 for fast smoke runs)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=("cpu", "cuda", "mps"),
        help="Execution device for controller and linear simulation (default: cpu)",
    )
    ap.add_argument(
        "--units",
        type=str,
        default="normalized",
        choices=("normalized", "physical"),
        help="Public observation unit framing (default: normalized)",
    )
    ap.add_argument(
        "--probe-steps",
        type=int,
        default=None,
        help="Override probe window length for dev-blind-12x5 allow_probe arm (default: 16 at 720 steps)",
    )
    ap.add_argument(
        "--probe-amp",
        type=float,
        default=0.25,
        help="Bounded orthogonal probe amplitude in (0, 1] for dev-blind-12x5 (default: 0.25)",
    )
    ap.add_argument(
        "--prehistory-steps",
        type=int,
        default=None,
        help="Override prehistory length for dev-blind-12x5 history arms (default: 32)",
    )
    ap.add_argument(
        "--calm",
        action="store_true",
        help="Disable stochastic sensor/process noise for deterministic debugging",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path for strict RFC-8259 JSON report (aio-dev-720-diag/1.0)",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress human-readable summary table on stdout",
    )
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    device = _resolve_device(args.device)
    suites = _parse_suites(args.suites)
    ctl_or_factory, ctl_meta = _build_controller_and_meta(args, device)

    report = run_dev_720_diagnostic(
        ctl_or_factory,
        controller_meta=ctl_meta,
        suites=suites,
        steps=int(args.steps),
        n_scale=float(args.n_scale),
        device=device,
        units=args.units,
        probe_steps=args.probe_steps,
        probe_amp=float(args.probe_amp),
        prehistory_steps=args.prehistory_steps,
        calm=bool(args.calm),
    )

    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(dumps_strict_json(report, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        print(format_summary_table(report), flush=True)
        if args.out:
            print(f"Wrote strict JSON report ({report['schema']}) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
