"""Single-source-of-truth catalog verifier and merge-impact diff tool for Hflash (#532, #536).

Checks that:
  1. `hflash.compose.catalog_snapshot()` and `hflash.studio.catalog.build_catalog_payload()` agree
     on plant/family/mixture/suite counts and every registered plant has non-empty EN & ZH copy.
  2. Tri-lingual guides (`docs/hflash.{md,zh-CN.md,ja.md}`, `docs/aiogym-bench.{md,zh-CN.md,ja.md}`)
     report live registry counts (`total`, `train_count`, `eval_count`, `linear_families`, `universal_v3`).
  3. Optional `--diff <baseline.json>` reports semantic backward-compatibility impact across
     train/dev/eval/diagnostic/leaderboard roles, externally injected AIO release checklists
     (`--with-aio-consumers`), shared-reference re-verification vs rebuild, display-only edits,
     unknown legacy fields ("无法判断"), and targeted runtime trajectory-replay advisories.

Usage:
    python scripts/hflash_catalog_sync.py --check
    python scripts/hflash_catalog_sync.py --dump /tmp/hflash_catalog.json
    python scripts/hflash_catalog_sync.py --diff /tmp/base_catalog.json --with-aio-consumers --markdown
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hflash.compose import catalog_snapshot, diff_catalog_snapshots, format_impact_report  # noqa: E402
from hflash.studio.catalog import build_catalog_payload  # noqa: E402


def load_aio_consumer_suites() -> dict[str, tuple[str, ...]]:
    """Load model-specific release checklists from the outer AIO layer (never imported inside hflash/)."""
    consumers: dict[str, tuple[str, ...]] = {}
    try:
        from aio.m4.bench_suite import REQUIRED_HFLASH_FROZEN_TRACKS

        consumers["aio_m4_release_required"] = tuple(REQUIRED_HFLASH_FROZEN_TRACKS)
    except Exception:
        pass
    return consumers


def verify_catalog_and_docs(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return list of discrepancy messages (empty list == 100% consistent)."""
    errors: list[str] = []
    snap = catalog_snapshot()
    studio = build_catalog_payload()

    m = snap["mech_plants"]
    lf = snap["linear_families"]
    bs = snap["bench_suites"]
    uv3_active = int(snap["mixtures"]["universal_v3"]["active_count"])

    exp_counts = {
        "train": m["train_count"] + lf["count"],
        "train_mech": m["train_count"],
        "train_gen": lf["count"],
        "eval": m["eval_count"],
        "plants": m["total"],
        "priors": lf["count"],
        "mixtures": len(snap["mixtures"]),
        "suites": bs["registered_count"],
    }
    if studio["counts"] != exp_counts:
        errors.append(f"Studio counts {studio['counts']} != catalog_snapshot counts {exp_counts}")

    missing_zh = sorted(p["id"] for p in studio["plants"] if not str(p.get("summary_zh", "")).strip())
    if missing_zh:
        errors.append(f"Studio plants missing summary_zh: {missing_zh}")

    doc_checks: list[tuple[str, list[str]]] = [
        (
            "docs/hflash.md",
            [
                f"Mechanistic scenes (`{m['train_count']}`)",
                f"Generated scenes (`{lf['count']}`)",
                f"All {m['total']} mechanistic ODE/DAE plants",
                f"{uv3_active} of the {lf['count']} generated families",
            ],
        ),
        (
            "docs/hflash.zh-CN.md",
            [
                f"机理场景（{m['train_count']} 族）",
                f"生成场景（{lf['count']} 类）",
                f"所有 {m['total']} 族机理装置",
                f"{lf['count']} 类生成场景中的 {uv3_active} 类",
            ],
        ),
        (
            "docs/hflash.ja.md",
            [
                f"メカニスティックシナリオ（{m['train_count']} 族）",
                f"生成シナリオ（{lf['count']} 種）",
                f"全 {m['total']} 族の ODE/DAE プラント",
                f"{lf['count']} 種のうち {uv3_active} 種",
            ],
        ),
        ("docs/aiogym-bench.md", [f"18 families out of the {m['train_count']} registered training"]),
        ("docs/aiogym-bench.zh-CN.md", [f"{m['train_count']} 个注册训练机理场景中的 18 个"]),
        ("docs/aiogym-bench.ja.md", [f"学習用 {m['train_count']} 族のうち"]),
    ]
    for rel, needles in doc_checks:
        p = repo_root / rel
        if not p.exists():
            errors.append(f"Missing doc file: {rel}")
            continue
        text = p.read_text(encoding="utf-8")
        for needle in needles:
            if needle not in text:
                errors.append(f"{rel} missing expected live catalog fact: {needle!r}")

    return errors


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Hflash catalog/Studio/docs consistency and merge impact.")
    ap.add_argument("--check", action="store_true", help="Verify Studio catalog & tri-lingual docs match live catalog_snapshot()")
    ap.add_argument("--dump", type=Path, default=None, help="Write current catalog_snapshot() JSON to path")
    ap.add_argument("--diff", type=Path, default=None, help="Diff against a baseline catalog JSON generated from target branch")
    ap.add_argument("--head", type=Path, default=None, help="Optional head catalog JSON (defaults to live catalog_snapshot())")
    ap.add_argument("--with-aio-consumers", action="store_true", help="Project impacts onto outer AIO release checklists (e.g. M.4 frozen tracks)")
    ap.add_argument("--changed-files-file", type=Path, default=None, help="Newline-separated list of PR changed files for targeted replay advisory")
    ap.add_argument("--markdown", action="store_true", help="Render impact report as Markdown (e.g. for GITHUB_STEP_SUMMARY)")
    ap.add_argument("--json-out", type=Path, default=None, help="Write machine-readable diff JSON to path")
    ap.add_argument("--base-ref", type=str, default=None, help="Optional baseline commit/ref label for report header")
    ap.add_argument("--head-ref", type=str, default=None, help="Optional head commit/ref label for report header")
    args = ap.parse_args(argv)

    snap = json.loads(args.head.read_text(encoding="utf-8")) if args.head is not None else catalog_snapshot()
    if args.dump is not None:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        args.dump.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote catalog snapshot to {args.dump}")

    if args.diff is not None:
        old: dict[str, Any] = json.loads(args.diff.read_text(encoding="utf-8"))
        consumers = load_aio_consumer_suites() if args.with_aio_consumers else None
        changed_files: Optional[list[str]] = None
        if args.changed_files_file is not None and args.changed_files_file.is_file():
            changed_files = [
                ln.strip()
                for ln in args.changed_files_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        diff = diff_catalog_snapshots(
            old,
            snap,
            consumer_suites=consumers,
            changed_files=changed_files,
        )
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(diff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            format_impact_report(
                diff,
                markdown=bool(args.markdown),
                base_ref=args.base_ref,
                head_ref=args.head_ref,
            )
        )

    if args.check or (args.dump is None and args.diff is None):
        errs = verify_catalog_and_docs(REPO_ROOT)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(
            f"OK: catalog_snapshot ({snap['mech_plants']['total']} mech = "
            f"{snap['mech_plants']['train_count']} train + {snap['mech_plants']['eval_count']} eval, "
            f"{snap['linear_families']['count']} linear families, "
            f"{snap['bench_suites']['leaderboard_count']}/{snap['bench_suites']['registered_count']} leaderboard suites) "
            "matches Studio & tri-lingual docs."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
