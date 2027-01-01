"""Command-line interface for AIOGym Bench: `python -m hflash.bench {list,check,eval,audit}`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from hflash.bench.audit import (
    GateResult,
    audit_ref_identity,
    audit_suite_anchors,
    conform,
    conform_auxiliary_arenas,
)
from hflash.bench.pack import read_manifest, sha256_file, thaw_pack, verify_pack_against_manifest
from hflash.bench.plugin import BUILTIN_CONTROLLERS, build_controller
from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.bench.scale import BENCH_VERSION, FrozenScale, dumps_strict
from hflash.bench.suites import (
    build_suite_batches,
    get_suite,
    leaderboard_suites,
    list_suites,
    official_eligible_suites,
)
from hflash.control.oracle import compute_frozen_oracle_anchor


def _cmd_list(args: argparse.Namespace) -> int:
    suites = list_suites(include_ablations=not args.leaderboard_only)
    if args.json:
        payload = {
            "version": BENCH_VERSION,
            "leaderboard_suites": leaderboard_suites(),
            "official_eligible_suites": official_eligible_suites(),
            "suites": [s.to_dict() for s in suites],
        }
        print(dumps_strict(payload, indent=2))
        return 0
    print(f"AIOGym Bench Suites ({len(suites)} total; {len(leaderboard_suites())} in overall leaderboard):")
    for s in suites:
        flags: list[str] = []
        if s.ablation_of:
            flags.append(f"ablation of {s.ablation_of}, excluded from overall")
        if not s.official_eligible:
            flags.append("not official-audit eligible; raw J / diagnostic only")
        flag = f" [{'; '.join(flags)}]" if flags else ""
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
    if getattr(args, "include_aux", False):
        gates = list(gates) + [conform_auxiliary_arenas(steps=min(int(args.steps), 12))]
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


def _anchor_gate(refs: dict[str, Any]) -> GateResult:
    return audit_suite_anchors(
        refs["hold_losses"],
        refs["oracle_losses"],
        hold_failed=refs.get("hold_failed"),
        hold_tripped=refs.get("hold_tripped"),
        baseline_losses={"static_mpc": refs["static_mpc_losses"]} if "static_mpc_losses" in refs else None,
    )


def _cmd_eval(args: argparse.Namespace) -> int:
    spec = get_suite(args.suite)
    official = False
    mf: Optional[dict[str, Any]] = None

    if args.manifest and not args.pack:
        raise SystemExit("--manifest requires --pack")
    if args.pack:
        if args.manifest:
            mf = read_manifest(args.manifest)
            ok_sha, why_sha = verify_pack_against_manifest(args.pack, mf, spec.name)
            if not ok_sha:
                raise SystemExit(f"Pack verification failed: {why_sha}")
        batches, header = thaw_pack(args.pack, device=args.device)
        if header.get("suite") and header["suite"] not in (spec.name, spec.ablation_of):
            raise SystemExit(f"Pack belongs to {header['suite']!r}, expected {spec.name!r}")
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
    official_failure_reasons: list[str] = []
    anchor_gate_result: Optional[GateResult] = None

    if not spec.official_eligible:
        note_suffix = f": {spec.eligibility_note}" if spec.eligibility_note else ""
        official_failure_reasons.append(f"suite_not_official_eligible{note_suffix}")

    if args.refs:
        refs_path = Path(args.refs)
        refs = json.loads(refs_path.read_text(encoding="utf-8"))
        entry = mf["suites"][spec.name] if mf is not None else {}
        refs_sha = str(entry.get("refs_sha256") or "").strip().lower()
        if refs_sha and sha256_file(refs_path) != refs_sha:
            raise SystemExit(f"Refs SHA-256 mismatch for {spec.name!r}")
        if mf is None or not refs_sha:
            official_failure_reasons.append("missing_manifest_or_refs_sha")
        if mf is not None and mf.get("version") != BENCH_VERSION:
            official_failure_reasons.append(
                f"manifest_version_mismatch: got={mf.get('version')!r}, expected={BENCH_VERSION!r}"
            )
        # The unpaired ablation uses the same disturbances and anchors as its parent.
        ref_suite = spec.ablation_of if spec.ablation_of and refs.get("suite") == spec.ablation_of else spec.name
        identity = audit_ref_identity(refs, batches, ref_suite, steps=steps, unpaired=spec.unpaired)
        if not identity.passed:
            meta["reference_warning"] = identity.detail
            official_failure_reasons.append(f"refs_identity_failed: {identity.detail}")
        anchor_gate_result = _anchor_gate(refs)
        if not anchor_gate_result.passed:
            official_failure_reasons.append(f"suite_anchors_failed: {anchor_gate_result.detail}")
    else:
        refs = compute_frozen_oracle_anchor(batches, steps=steps, suite_name=spec.name, include_hold=True)
        official_failure_reasons.append("missing_frozen_refs")
        if mf is None:
            official_failure_reasons.append("missing_manifest_or_refs_sha")
        anchor_gate_result = _anchor_gate(refs)
        if not anchor_gate_result.passed:
            official_failure_reasons.append(f"suite_anchors_failed: {anchor_gate_result.detail}")

    if is_priv:
        official_failure_reasons.append("privileged_controller")
    if steps != spec.steps_per_window:
        official_failure_reasons.append(f"steps_mismatch: got={steps}, expected={spec.steps_per_window}")
    shape_ok = len(batches) == spec.n_windows and all(
        b.n == spec.n_units and b.dims[:4] == spec.dims for b in batches
    )
    if not shape_ok:
        units_got = sorted({b.n for b in batches})
        dims_got = sorted({tuple(b.dims[:4]) for b in batches})
        official_failure_reasons.append(
            f"shape_mismatch: windows={len(batches)}/{spec.n_windows}, "
            f"units={units_got}/{spec.n_units}, dims={dims_got}/{spec.dims}"
        )
    official = len(official_failure_reasons) == 0

    runner = (
        PrivilegedRunner(units=args.units, unpaired=spec.unpaired)
        if is_priv
        else PublicRunner(units=args.units, unpaired=spec.unpaired)
    )
    res = runner.run(batches, ctl, steps=steps)
    card_meta = dict(meta)
    card_meta["suite_official_eligible"] = bool(spec.official_eligible)
    if spec.eligibility_note:
        card_meta["suite_eligibility_note"] = spec.eligibility_note
    if anchor_gate_result is not None:
        card_meta["anchor_gate"] = {
            "passed": bool(anchor_gate_result.passed),
            "detail": anchor_gate_result.detail,
        }
    if not official:
        card_meta["official_failure_reasons"] = official_failure_reasons
    if res.solver_audit is not None:
        card_meta["solver_audit"] = res.solver_audit

    scale = FrozenScale.from_refs_dict({**refs, "suite": spec.name})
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
        meta=card_meta,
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
    if getattr(args, "include_aux", False):
        gates = list(gates) + [conform_auxiliary_arenas(steps=min(int(args.steps), 12))]
    if args.suite:
        try:
            reg_spec = get_suite(args.suite)
        except KeyError:
            reg_spec = None
        if reg_spec is not None and not reg_spec.official_eligible:
            gates.append(
                GateResult(
                    "suite_official_eligibility",
                    False,
                    reg_spec.eligibility_note or f"Suite {reg_spec.name!r} is marked official_eligible=False",
                )
            )
    if args.refs:
        refs = json.loads(Path(args.refs).read_text(encoding="utf-8"))
        if args.pack and args.manifest and gates[0].passed:
            suite = args.suite or "audit-pack"
            entry = read_manifest(args.manifest)["suites"][suite]
            checksum = str(entry.get("refs_sha256") or "").strip().lower()
            if checksum:
                matched = sha256_file(args.refs) == checksum
                gates.append(GateResult("refs_sha256", matched, "SHA-256 verified" if matched else "SHA-256 mismatch"))
            batches, header = thaw_pack(args.pack)
            try:
                parent = get_suite(suite).ablation_of
            except KeyError:
                parent = None  # Custom frozen suites are allowed for diagnostics.
            if header.get("suite") and header["suite"] not in (suite, parent):
                gates.append(GateResult("pack_suite", False, f"Pack belongs to {header['suite']!r}"))
            ref_suite = parent if parent and refs.get("suite") == parent else suite
            gates.append(audit_ref_identity(refs, batches, ref_suite, unpaired=suite == "unpaired-12x5"))
        gates.append(_anchor_gate(refs))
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
    p_check.add_argument("--include-aux", action="store_true", help="Also run auxiliary arena conformance (PhysicalField + compositional).")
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
    for field in ("steps", "windows", "n"):
        value = getattr(args, field, None)
        if value is not None and value <= 0:
            ap.error(f"--{field} must be positive")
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
