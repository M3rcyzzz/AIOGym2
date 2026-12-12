"""Command-line interface for AIOGym Bench: `python -m hflash.bench {list,check,eval,audit}`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from hflash.bench.audit import audit_suite_anchors, conform
from hflash.bench.pack import read_manifest, sha256_file, thaw_pack, verify_pack_against_manifest
from hflash.bench.plugin import BUILTIN_CONTROLLERS, build_controller
from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.bench.scale import BENCH_VERSION, FrozenScale, dumps_strict
from hflash.bench.suites import build_suite_batches, get_suite, leaderboard_suites, list_suites
from hflash.control.oracle import compute_batch_sha256, compute_frozen_oracle_anchor


def _cmd_list(args: argparse.Namespace) -> int:
    suites = list_suites(include_ablations=not args.leaderboard_only)
    if args.json:
        payload = {
            "version": BENCH_VERSION,
            "leaderboard_suites": leaderboard_suites(),
            "suites": [s.to_dict() for s in suites],
        }
        print(dumps_strict(payload, indent=2))
        return 0
    print(f"AIOGym Bench Suites ({len(suites)} total; {len(leaderboard_suites())} in overall leaderboard):")
    for s in suites:
        flag = f" [ablation of {s.ablation_of}, excluded from overall]" if s.ablation_of else ""
        print(
            f"  {s.name:18s} track={s.track:15s} dims={s.dims[0]}x{s.dims[1]:<2d} "
            f"n={s.n_units:<3d} W={s.n_windows:<2d} lic={s.license_tier:7s}{flag}"
        )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    gates = conform(
        steps=args.steps,
        pack_path=args.pack,
        manifest_path=args.manifest,
        suite_name=args.suite or "audit-pack",
    )
    ok = all(g.passed for g in gates)
    total_s = sum(g.elapsed_s for g in gates)
    if args.json:
        print(
            dumps_strict(
                {
                    "version": BENCH_VERSION,
                    "passed": ok,
                    "total_elapsed_s": round(total_s, 4),
                    "gates": [
                        {"name": g.name, "passed": g.passed, "detail": g.detail, "elapsed_s": round(g.elapsed_s, 4)}
                        for g in gates
                    ],
                },
                indent=2,
            )
        )
    else:
        for g in gates:
            print(f"{'PASS' if g.passed else 'FAIL'}  {g.name:34s} ({g.elapsed_s:.2f}s)  {g.detail}")
        print(f"{sum(g.passed for g in gates)}/{len(gates)} conformance gates passed in {total_s:.2f}s")
    return 0 if ok else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    spec = get_suite(args.suite)
    official = False
    mf: Optional[dict[str, Any]] = None

    if args.pack:
        if args.manifest:
            mf = read_manifest(args.manifest)
            ok_sha, why_sha = verify_pack_against_manifest(args.pack, mf, spec.name)
            if not ok_sha:
                raise SystemExit(f"Pack verification failed: {why_sha}")
            official = True
        batches, _ = thaw_pack(args.pack, device=args.device)
    else:
        batches = build_suite_batches(
            spec.name,
            n_units=args.n,
            n_windows=args.windows,
            seed=args.seed,
            device=args.device,
        )

    steps = int(args.steps if args.steps is not None else spec.steps_per_window)
    ctl, meta = build_controller(args.ctl, args.arg, device=args.device, batch=batches[0])
    is_priv = bool(getattr(ctl, "PRIVILEGED", False))
    runner = (
        PrivilegedRunner(units=args.units, unpaired=spec.unpaired)
        if is_priv
        else PublicRunner(units=args.units, unpaired=spec.unpaired)
    )
    res = runner.run(batches, ctl, steps=steps)

    if args.refs:
        refs_path = Path(args.refs)
        refs = json.loads(refs_path.read_text(encoding="utf-8"))
        # Strict official verification: verify refs SHA-256 against manifest (if recorded) & batch_sha256 match
        if official:
            if mf is not None:
                suite_entry = (mf.get("suites") or {}).get(spec.name, {})
                exp_refs_sha = suite_entry.get("refs_sha256")
                if exp_refs_sha:
                    act_refs_sha = sha256_file(refs_path)
                    if act_refs_sha.lower() != str(exp_refs_sha).strip().lower():
                        raise SystemExit(
                            f"Refs verification failed for {spec.name!r}: expected {str(exp_refs_sha)[:16]}..., "
                            f"got {act_refs_sha[:16]}..."
                        )
            ref_bsha = str(refs.get("batch_sha256") or "")
            if ref_bsha and ref_bsha != compute_batch_sha256(batches):
                official = False
            if steps != int(spec.steps_per_window) or len(batches) != int(spec.n_windows) or is_priv:
                official = False
    else:
        official = False
        refs = compute_frozen_oracle_anchor(batches, steps=steps, suite_name=spec.name, include_hold=True)

    scale = FrozenScale.from_refs_dict(refs)
    card = scale.scorecard(
        res.unit_losses,
        safe_pct=res.safe_pct,
        in_spec_pct=res.in_spec_pct,
        controller=meta.get("name", args.ctl),
        privileged=res.privileged,
        official=official,
        is_integrating=res.is_integrating,
        pre_event_losses=res.pre_event_losses,
        post_event_losses=res.post_event_losses,
        meta=meta,
    )
    out_str = dumps_strict(card, indent=2)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out_str, encoding="utf-8")
    print(out_str)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    gates = conform(
        steps=args.steps,
        pack_path=args.pack,
        manifest_path=args.manifest,
        suite_name=args.suite or "audit-pack",
    )
    if args.refs:
        refs = json.loads(Path(args.refs).read_text(encoding="utf-8"))
        bl_map = {}
        for k_ref, b_lbl in (("static_mpc_losses", "static_mpc"),):
            if isinstance(refs.get(k_ref), list):
                bl_map[b_lbl] = refs[k_ref]
        gates.append(
            audit_suite_anchors(
                refs["hold_losses"],
                refs["oracle_losses"],
                hold_failed=refs.get("hold_failed"),
                hold_tripped=refs.get("hold_tripped"),
                baseline_losses=bl_map or None,
            )
        )
    ok = all(g.passed for g in gates)
    if args.json:
        print(
            dumps_strict(
                {
                    "version": BENCH_VERSION,
                    "passed": ok,
                    "gates": [
                        {"name": g.name, "passed": g.passed, "detail": g.detail, "elapsed_s": round(g.elapsed_s, 4)}
                        for g in gates
                    ],
                },
                indent=2,
            )
        )
    else:
        for g in gates:
            print(f"{'PASS' if g.passed else 'FAIL'}  {g.name:34s} ({g.elapsed_s:.2f}s)  {g.detail}")
        print(f"{sum(g.passed for g in gates)}/{len(gates)} audit checks passed")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m hflash.bench",
        description="AIOGym Bench evaluation, conformance, and audit CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered AIOGym Bench suites.")
    p_list.add_argument("--leaderboard-only", action="store_true", help="Exclude ablation suites.")
    p_list.add_argument("--json", action="store_true", help="Emit strict JSON output.")

    p_check = sub.add_parser("check", help="Run the 7 automated <10s conformance gates.")
    p_check.add_argument("--steps", type=int, default=24)
    p_check.add_argument("--pack", default=None)
    p_check.add_argument("--manifest", default=None)
    p_check.add_argument("--suite", default=None)
    p_check.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval", help="Evaluate a controller on an AIOGym Bench suite.")
    p_eval.add_argument("--suite", required=True, help="Registered AIOGym Bench suite name.")
    p_eval.add_argument(
        "--ctl",
        required=True,
        help=f"Controller 'MODULE:FACTORY' or built-in alias ({', '.join(BUILTIN_CONTROLLERS)}).",
    )
    p_eval.add_argument("--arg", default=None, help="Optional argument passed to FACTORY.")
    p_eval.add_argument("--pack", default=None, help="Path to frozen .npz pack.")
    p_eval.add_argument("--manifest", default=None, help="Path to manifest.json for official SHA-256 verification.")
    p_eval.add_argument("--refs", default=None, help="Path to frozen refs.json anchor table.")
    p_eval.add_argument("--units", choices=("normalized", "physical"), default="normalized")
    p_eval.add_argument("--n", type=int, default=None)
    p_eval.add_argument("--windows", type=int, default=None)
    p_eval.add_argument("--steps", type=int, default=None)
    p_eval.add_argument("--seed", type=int, default=None)
    p_eval.add_argument("--device", default="cpu")
    p_eval.add_argument("--out", default=None, help="Write strict JSON scorecard to file.")

    p_audit = sub.add_parser("audit", help="Run full conformance gates plus optional suite anchor audit.")
    p_audit.add_argument("--suite", default=None)
    p_audit.add_argument("--pack", default=None)
    p_audit.add_argument("--manifest", default=None)
    p_audit.add_argument("--refs", default=None)
    p_audit.add_argument("--steps", type=int, default=24)
    p_audit.add_argument("--json", action="store_true")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "list":
        return _cmd_list(args)
    if args.command == "check":
        return _cmd_check(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "audit":
        return _cmd_audit(args)
    ap.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
