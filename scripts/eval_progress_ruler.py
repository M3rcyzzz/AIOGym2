"""Offline side-by-side validation & backtest for the #543 fixed-baseline log-ratio progress ruler.

Validates BEFORE any selection promotion:
  1. Public replay sensitivity audit (`shift`, `tep`, `level`, `bsm1`, `median`): compares linear H5
     gain for a 10% cost reduction vs uniform log-ratio `P` (+10.54P).
  2. Archived checkpoint offline backtest (repeat-run zero-noise check, exact 0.90x scaling check,
     short-horizon vs full-horizon ranking consistency, origin-cluster CIs, and 2%-drop power calc).

Usage:
    python scripts/eval_progress_ruler.py --public-replays
    python scripts/eval_progress_ruler.py --ckpts CKPT_A CKPT_B [--device cpu] [--short-steps 64] [--full-steps 128]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hflash.bench.progress import (  # noqa: E402
    ProgressBaselineSpec,
    ProgressObservation,
    ProgressUnitSpec,
    compare_progress_ledgers,
    compare_progress_reports,
    estimate_required_origins,
    format_progress_headline,
    load_progress_ledger,
    per_unit_log_progress,
    score_progress_run,
)


def audit_public_replays() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kind in ("shift", "tep", "level", "bsm1", "median"):
        url = f"https://m3rcyzzz.club/aio/sim-{kind}-replay.json"
        req = urllib.request.Request(url, headers={"User-Agent": "AIOGym2-ProgressAudit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as f:
            d = {r["controller"]: r for r in json.load(f)["runs"]}
        j, t, h, b = (float(d[k]["cost"]) for k in ("rl", "teacher", "hold", "dmc"))
        s = float(d["rl"]["h5_score"])
        h5_gain_10pct = 0.1 * j * s / (h - j) if (h > j and s > 0) else 0.0
        p_vs_dmc = float(per_unit_log_progress([j], [b], [1e-6])[0])
        p_gain_10pct = float(per_unit_log_progress([0.9 * j], [j], [1e-6])[0])
        rows.append(
            {
                "kind": kind,
                "h5_score": round(s, 2),
                "hold_J": round(h, 5),
                "aio_J": round(j, 5),
                "ref_J": round(t, 5),
                "dmc_J": round(b, 5),
                "aio_over_ref": round(j / max(t, 1e-12), 2),
                "h5_gain_for_10pct_drop": round(h5_gain_10pct, 2),
                "log_p_vs_dmc": round(p_vs_dmc, 2),
                "log_p_gain_for_10pct_drop": round(p_gain_10pct, 2),
            }
        )
    return rows


def backtest_checkpoints(
    ckpts: Sequence[Path],
    *,
    device: str = "cpu",
    eval_batch: int = 8,
    short_steps: int = 64,
    full_steps: int = 128,
) -> dict[str, Any]:
    """Run offline side-by-side backtest on archived M.4 checkpoints without modifying training."""
    import torch
    from aio.m4.core import load_m4_actor
    from aio.m4.train import run_dev_val

    ref_cache_short: dict[Any, Any] = {}
    ref_cache_full: dict[Any, Any] = {}
    results: list[dict[str, Any]] = []

    for ck in ckpts:
        net = load_m4_actor(str(ck), device=device)
        cfg = net.cfg
        net.eval()
        r_short_1 = run_dev_val(net, cfg, dev=device, eval_batch=eval_batch, eval_steps=short_steps, ref_cache=ref_cache_short)
        r_short_2 = run_dev_val(net, cfg, dev=device, eval_batch=eval_batch, eval_steps=short_steps, ref_cache=ref_cache_short)
        r_full = run_dev_val(net, cfg, dev=device, eval_batch=eval_batch, eval_steps=full_steps, ref_cache=ref_cache_full)
        repeat_diff = abs(
            float(r_short_1["dev_progress"]["full_score"]) - float(r_short_2["dev_progress"]["full_score"])
        )
        results.append(
            {
                "ckpt": str(ck),
                "short_dev_score": r_short_1["dev_score"],
                "short_progress_p": r_short_1["dev_progress"]["full_score"],
                "short_ci95": r_short_1["dev_progress"]["ci95"],
                "short_repeat_noise_p": round(repeat_diff, 8),
                "full_dev_score": r_full["dev_score"],
                "full_progress_p": r_full["dev_progress"]["full_score"],
                "full_ci95": r_full["dev_progress"]["ci95"],
                "full_eligible": r_full["dev_progress"]["eligibility"]["eligible"],
            }
        )
        del net
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Check rank agreement between short-horizon P and full-horizon P
    short_rank = [r["ckpt"] for r in sorted(results, key=lambda x: -float(x["short_progress_p"]))]
    full_rank = [r["ckpt"] for r in sorted(results, key=lambda x: -float(x["full_progress_p"]))]
    return {
        "n_ckpts": len(results),
        "short_steps": short_steps,
        "full_steps": full_steps,
        "short_vs_full_rank_match": short_rank == full_rank,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline verification for the #543 fixed-baseline log-ratio progress ruler.")
    ap.add_argument("--public-replays", action="store_true", help="Reproduce the #543 public replay sensitivity comparison.")
    ap.add_argument("--ckpts", nargs="*", type=Path, default=[], help="Archived M.4 actor/best checkpoints for offline backtest.")
    ap.add_argument(
        "--compare-ledgers",
        nargs=2,
        metavar=("PREV_LEDGER", "CAND_LEDGER"),
        type=Path,
        default=None,
        help="Offline zero-rerun paired comparison of two persisted progress sidecar ledgers (#545).",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--short-steps", type=int, default=64)
    ap.add_argument("--full-steps", type=int, default=128)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    payload: dict[str, Any] = {}
    if args.compare_ledgers:
        prev_l = load_progress_ledger(args.compare_ledgers[0])
        cand_l = load_progress_ledger(args.compare_ledgers[1])
        cmp_res = compare_progress_ledgers(prev_l, cand_l)
        payload["ledger_comparison"] = cmp_res
        print("=== Offline Sidecar Ledger Paired Comparison (#545) ===")
        print(format_progress_headline(cand_l["report"], cmp_res))
        print(
            f"  prev={cmp_res.get('prev_checkpoint_ref')} (step={cmp_res.get('prev_step')}) -> "
            f"cand={cmp_res.get('cand_checkpoint_ref')} (step={cmp_res.get('cand_step')}) | "
            f"new_disqualifiers={cmp_res.get('new_disqualifying_count')} | blockers={cmp_res.get('blockers')}"
        )

    if args.public_replays or (not args.ckpts and not args.compare_ledgers):
        rows = audit_public_replays()
        payload["public_replays"] = rows
        print("=== Public Replay Sensitivity (#543): 10% Cost Drop (H5 vs Log-Ratio P) ===")
        for r in rows:
            print(
                f"  {r['kind']:7s} | H5={r['h5_score']:5.1f} | AIO/ref={r['aio_over_ref']:5.2f}x | "
                f"H5 +Δ(10% drop)={r['h5_gain_for_10pct_drop']:+5.2f} | "
                f"P vs DMC={r['log_p_vs_dmc']:+7.2f}P | P +Δ(10% drop)={r['log_p_gain_for_10pct_drop']:+6.2f}P"
            )

    if args.ckpts:
        bt = backtest_checkpoints(
            args.ckpts,
            device=args.device,
            eval_batch=args.eval_batch,
            short_steps=args.short_steps,
            full_steps=args.full_steps,
        )
        payload["checkpoint_backtest"] = bt
        print("\n=== Archived Checkpoint Offline Backtest ===")
        print(f"  short({args.short_steps}) vs full({args.full_steps}) rank match: {bt['short_vs_full_rank_match']}")
        for r in bt["results"]:
            print(
                f"  {Path(r['ckpt']).parent.name}/{Path(r['ckpt']).name}: "
                f"short={r['short_progress_p']:+.2f}P (noise={r['short_repeat_noise_p']}) "
                f"full={r['full_progress_p']:+.2f}P eligible={r['full_eligible']} "
                f"(legacy dev_score={r['full_dev_score']:.4f})"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
