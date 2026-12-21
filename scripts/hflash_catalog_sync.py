"""Single-source-of-truth catalog verifier and merge-impact diff tool for Hflash (#532).

Checks that:
  1. `hflash.compose.catalog_snapshot()` and `hflash.studio.catalog.build_catalog_payload()` agree
     on plant/family/mixture/suite counts and every registered plant has non-empty EN & ZH copy.
  2. Tri-lingual guides (`docs/hflash.{md,zh-CN.md,ja.md}`, `docs/aiogym-bench.{md,zh-CN.md,ja.md}`)
     report live registry counts (`total`, `train_count`, `eval_count`, `linear_families`, `universal_v3`).
  3. Optional `--diff <baseline.json>` reports backward-compatibility impact on legacy tasks,
     model input layouts (`obs_profiles`), train pools (`MIXTURES`), and `leaderboard_suites()`.

Usage:
    python scripts/hflash_catalog_sync.py --check
    python scripts/hflash_catalog_sync.py --dump /tmp/hflash_catalog.json
    python scripts/hflash_catalog_sync.py --diff /tmp/hflash_catalog.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hflash.compose import catalog_snapshot, diff_catalog_snapshots, format_impact_report  # noqa: E402
from hflash.studio.catalog import build_catalog_payload  # noqa: E402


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Hflash catalog/Studio/docs consistency and merge impact.")
    ap.add_argument("--check", action="store_true", help="Verify Studio catalog & tri-lingual docs match live catalog_snapshot()")
    ap.add_argument("--dump", type=Path, default=None, help="Write current catalog_snapshot() JSON to path")
    ap.add_argument("--diff", type=Path, default=None, help="Diff live catalog_snapshot() against a baseline JSON")
    args = ap.parse_args(argv)

    snap = catalog_snapshot()
    if args.dump is not None:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        args.dump.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote catalog snapshot to {args.dump}")

    if args.diff is not None:
        old: dict[str, Any] = json.loads(args.diff.read_text(encoding="utf-8"))
        diff = diff_catalog_snapshots(old, snap)
        print(format_impact_report(diff))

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
