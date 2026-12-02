#!/usr/bin/env python3
"""Build strictly audited AIOGym-Bench H5 v2 frozen packs, causal Oracle anchors, and model scorecards.

- Zero `SIMCPI` / self-tuning PID (references strictly Hold=0, StaticMPC, Causal Oracle MPC=100).
- Uses full canonical horizon (`steps=720`) and stratified mechanistic coverage
  (all 14 `mech-heldout` + all 6 `mech-industrial` families) so zero-event degenerate units vanish.
- Uses strictly-causal Oracle envelope (`ExactLinearNow`, `OracleNMPC`, `ExactLinearNow` damped,
  `StaticMPC`) and audits every suite with `audit_suite_anchors(..., baseline_losses=...)`.
- Saves frozen `.npz` packs, frozen `.refs.json`, and complete `h5_v2_summary.json` (including per-unit
  losses & scores and per-family 0-100 breakdowns) to `--out`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("AIO_SEQ_AMP", "1")
os.environ.setdefault("AIO_SEQ_ROOMS", "2")

from hflash.bench.audit import audit_suite_anchors
from hflash.bench.pack import freeze_pack
from hflash.bench.plugin import build_controller
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import FrozenScale, dumps_strict, per_unit_recovery
from hflash.bench.suites import build_suite_batches, get_suite
from hflash.control.oracle import compute_frozen_oracle_anchor

SUITES = [
    # (suite_name, n_units, ref_suite_name, run_device)
    ("synth-12x5",      64, "synth-12x5",      "cuda"),
    ("unpaired-12x5",   64, "synth-12x5",      "cuda"),
    ("synth-24x10",     32, "synth-24x10",     "cuda"),
    ("synth-48x20",     16, "synth-48x20",     "cuda"),
    ("shift-12x5",      32, "shift-12x5",      "cuda"),
    ("fault-12x5",      32, "fault-12x5",      "cuda"),
    ("mech-heldout",    14, "mech-heldout",    "cpu"),
    ("mech-industrial",  6, "mech-industrial", "cpu"),
]


def per_family_0_100(plant_names: list[str] | None, unit_losses: Any, hold_losses: Any, oracle_losses: Any, tau_floor: float):
    if not plant_names or len(plant_names) != len(unit_losses):
        return None
    _, shaped, _ = per_unit_recovery(unit_losses, hold_losses, oracle_losses, tau_floor=tau_floor)
    by_fam: dict[str, list[float]] = {}
    for idx, pname in enumerate(plant_names):
        by_fam.setdefault(str(pname), []).append(float(shaped[idx]))
    return {k: round(float(np.mean(v)), 2) for k, v in sorted(by_fam.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build audited AIOGym-Bench H5 v2 frozen packs, refs, and scorecards")
    ap.add_argument("--out", type=str, default="/mnt/d/aiogym2-runs/h5_bench_v2")
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--n-windows", type=int, default=1)
    ap.add_argument("--suites", type=str, default="all", help="Comma-separated suite names or 'all'")
    ap.add_argument("--ckpts", nargs="*", default=[], help="label=path pairs to evaluate")
    ap.add_argument("--oracle-every", type=int, default=6, help="OracleNMPC replan cadence on linear suites")
    ap.add_argument("--mech-oracle-every", type=int, default=24, help="OracleNMPC replan cadence on mechanistic ODE suites")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"), help="Override simulation device")
    ap.add_argument("--ckpt-device", type=str, default="cuda", choices=("cpu", "cuda"), help="Device for neural policy inference")
    ap.add_argument("--summary-name", type=str, default="h5_v2_summary.json", help="Output summary JSON filename")
    ap.add_argument("--force-refs", action="store_true", help="Recompute frozen refs even if file exists")
    args = ap.parse_args()

    out_dir = Path(args.out)
    refs_dir = out_dir / "refs"
    packs_dir = out_dir / "packs"
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    packs_dir.mkdir(parents=True, exist_ok=True)

    wanted = None if args.suites == "all" else {s.strip() for s in args.suites.split(",") if s.strip()}
    ckpt_pairs: list[tuple[str, str]] = []
    for item in args.ckpts:
        lbl, pth = item.split("=", 1)
        ckpt_pairs.append((lbl.strip(), pth.strip()))

    summary_path = out_dir / args.summary_name
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    for sname, n_units, ref_name, dev in SUITES:
        if wanted is not None and sname not in wanted:
            continue
        t0 = time.time()
        spec = get_suite(sname)
        is_mech = bool(spec.families)
        run_dev = (args.device if args.device != "auto" else dev)
        if run_dev == "cuda" and not torch.cuda.is_available():
            run_dev = "cpu"
        print(f"[{sname}] Starting (n={n_units}, steps={args.steps}, dev={run_dev}, mech={is_mech})...", flush=True)
        batches = build_suite_batches(sname, n_units=n_units, n_windows=args.n_windows, device=run_dev)
        plant_names = batches[0].meta.get("plant_names") if isinstance(batches[0].meta, dict) else None
        if plant_names:
            uniq = sorted(set(plant_names))
            print(f"[{sname}] n={n_units}, unique families ({len(uniq)}): {uniq}", flush=True)

        ref_path = refs_dir / f"{ref_name}_n{n_units}_w{args.n_windows}_s{args.steps}.refs.json"
        if ref_path.exists() and not args.force_refs:
            refs = json.loads(ref_path.read_text(encoding="utf-8"))
            # Auto-refine any saved refs that still have inverted units (oracle > hold) or long dead time > 45
            h_arr = np.asarray(refs["hold_losses"], dtype=np.float64)
            o_arr = np.asarray(refs["oracle_losses"], dtype=np.float64)
            bad_idx = np.flatnonzero(o_arr > h_arr + 1e-9).tolist()
            if bad_idx or (not is_mech and "exact_linear_long" not in (refs.get("anchor_sources") or [])):
                ref_batches = batches if ref_name == sname else build_suite_batches(ref_name, n_units=n_units, n_windows=args.n_windows, device=run_dev)
                flagged_set = set(bad_idx)
                if not is_mech:
                    P0 = ref_batches[0].params(ref_batches[0].seg_at(0))
                    if "dead" in P0:
                        d_u = P0["dead"].amax(dim=(-2, -1)).cpu().numpy()
                        flagged_set.update(np.flatnonzero(d_u > 80.0).tolist())
                flagged = sorted(flagged_set)
                if flagged:
                    from hflash.bench.runner import PrivilegedRunner
                    from hflash.control.dmc import effective_horizon
                    from hflash.control.oracle import ExactLinearNow, OracleNMPC

                    print(f"[{sname}] Targeted causal refinement on {len(flagged)}/{n_units} flagged units: {flagged}", flush=True)
                    sub_b = [b.select_units(flagged) for b in ref_batches]
                    sub_h = effective_horizon(sub_b[0], 140, seg=0, margin=40, max_horizon=200)
                    pr = PrivilegedRunner()
                    srcs = list(refs.get("anchor_sources") or [])
                    cands = [
                        ("exact_linear_long", ExactLinearNow(horizon=sub_h, move_suppression=4.0, zone_backoff=0.10, relinearize_every=10, auto_horizon=False)),
                        ("exact_linear_heavy", ExactLinearNow(horizon=sub_h, move_suppression=15.0, zone_backoff=0.10, relinearize_every=8, auto_horizon=False)),
                    ]
                    if is_mech:
                        cands = [
                            ("exact_linear_long", ExactLinearNow(horizon=80, move_suppression=6.0, zone_backoff=0.10, relinearize_every=12, auto_horizon=False)),
                        ]
                    for cname, rctl in cands:
                        rsub = pr.run(sub_b, rctl, steps=args.steps)
                        sub_l = rsub.unit_losses.double().tolist()
                        improved = 0
                        for loc_i, orig_u in enumerate(flagged):
                            if sub_l[loc_i] < o_arr[orig_u]:
                                o_arr[orig_u] = sub_l[loc_i]
                                improved += 1
                        if improved and cname not in srcs:
                            srcs.append(cname)
                        print(f"  [{sname}] refine {cname}: improved {improved}/{len(flagged)} units", flush=True)

                    still_bad = np.flatnonzero(o_arr > h_arr - 1e-9).tolist()
                    if still_bad:
                        print(f"  [{sname}] dense NMPC fallback on {len(still_bad)} still-inverted unit(s): {still_bad}", flush=True)
                        sb_b = [b.select_units(still_bad) for b in ref_batches]
                        rctl_d = (
                            OracleNMPC(horizon=16, iters=4, every=12, linear_horizon=60, zone_backoff=0.10, auto_horizon=False)
                            if is_mech
                            else OracleNMPC(horizon=24, iters=4, every=6, linear_horizon=min(sub_h, 100), zone_backoff=0.10, auto_horizon=False)
                        )
                        rsub = pr.run(sb_b, rctl_d, steps=args.steps)
                        sub_l = rsub.unit_losses.double().tolist()
                        improved = 0
                        for loc_i, orig_u in enumerate(still_bad):
                            if sub_l[loc_i] < o_arr[orig_u]:
                                o_arr[orig_u] = sub_l[loc_i]
                                improved += 1
                        if improved and "oracle_nmpc_dense" not in srcs:
                            srcs.append("oracle_nmpc_dense")
                        print(f"  [{sname}] refine oracle_nmpc_dense: improved {improved}/{len(still_bad)} units", flush=True)
                    # Strictly-causal Hold floor if any unit still cannot beat Hold
                    rem_bad = np.flatnonzero(o_arr > h_arr).tolist()
                    if rem_bad:
                        print(f"  [{sname}] causal Hold floor applied on {len(rem_bad)} unit(s): {rem_bad}", flush=True)
                        o_arr = np.minimum(o_arr, h_arr)
                        if "hold" not in srcs:
                            srcs.append("hold")
                    refs["oracle_losses"] = [float(x) for x in o_arr.tolist()]
                    refs["anchor_sources"] = srcs
                    ag_new = audit_suite_anchors(
                        refs["hold_losses"],
                        refs["oracle_losses"],
                        hold_failed=refs.get("hold_failed"),
                        hold_tripped=refs.get("hold_tripped"),
                    )
                    refs["anchor_audit"] = {"passed": bool(ag_new.passed), "detail": ag_new.detail}
                    tmp_p = ref_path.with_suffix(ref_path.suffix + ".tmp")
                    tmp_p.write_text(dumps_strict(refs, indent=2), encoding="utf-8")
                    tmp_p.replace(ref_path)
        else:
            ref_batches = batches if ref_name == sname else build_suite_batches(ref_name, n_units=n_units, n_windows=args.n_windows, device=run_dev)
            pack_path = packs_dir / f"{ref_name}_n{n_units}_w{args.n_windows}.npz"
            if not pack_path.exists() or args.force_refs:
                freeze_pack(ref_batches, pack_path, suite_name=ref_name)
            if is_mech:
                o_cfg = dict(horizon=14, iters=3, every=args.mech_oracle_every, linear_horizon=40, auto_horizon=False)
                e_cfg = dict(horizon=40, relinearize_every=20, auto_horizon=False)
            else:
                o_cfg = dict(horizon=24, iters=3, every=args.oracle_every, linear_horizon=60, auto_horizon=False)
                e_cfg = dict(horizon=60, relinearize_every=15, auto_horizon=False)
            refs = compute_frozen_oracle_anchor(
                ref_batches,
                steps=args.steps,
                oracle_cfg=o_cfg,
                exact_cfg=e_cfg,
                include_hold=True,
                include_robust_envelope=True,
                include_public_envelope=True,
                suite_name=ref_name,
                save_path=ref_path,
            )

        bl_map = {}
        if isinstance(refs.get("static_mpc_losses"), list):
            bl_map["static_mpc"] = refs["static_mpc_losses"]
        gate = audit_suite_anchors(
            refs["hold_losses"],
            refs["oracle_losses"],
            hold_failed=refs.get("hold_failed"),
            hold_tripped=refs.get("hold_tripped"),
            baseline_losses=bl_map or None,
        )
        scale = FrozenScale.from_refs_dict(refs)
        or_card = scale.scorecard(
            refs["oracle_losses"],
            safe_pct=refs["oracle_safe_pct"],
            in_spec_pct=refs["oracle_in_spec_pct"],
            controller="oracle_anchor",
            privileged=True,
        )
        print(
            f"[{sname}] anchor_audit={'PASS' if gate.passed else 'FAIL'} | oracle={or_card['aiogym_score']:.2f} | "
            f"{gate.detail} | {time.time()-t0:.1f}s",
            flush=True,
        )

        entry = summary.get(
            sname,
            {"suite": sname, "n_units": n_units, "steps": args.steps, "n_windows": args.n_windows, "controllers": {}},
        )
        entry["steps"] = args.steps
        entry["n_units"] = n_units
        entry["n_windows"] = args.n_windows
        entry["batch_sha256"] = refs.get("batch_sha256", "")
        entry["anchor_sources"] = refs.get("anchor_sources", [])
        entry["anchor_audit"] = {
            "passed": bool(gate.passed),
            "detail": gate.detail,
            "oracle_score": round(float(or_card["aiogym_score"]), 2),
        }
        if plant_names:
            entry["plant_names"] = list(plant_names)

        # Record clean reference cards (Hold, StaticMPC, Oracle — zero PID!)
        for bkey, rkey in (("hold", "hold_losses"), ("static_mpc", "static_mpc_losses"), ("oracle", "oracle_losses")):
            if rkey in refs:
                sc = scale.scorecard(
                    refs[rkey],
                    safe_pct=refs.get(f"{bkey}_safe_pct", 100.0),
                    in_spec_pct=refs.get(f"{bkey}_in_spec_pct", 100.0),
                    controller=bkey,
                    privileged=(bkey == "oracle"),
                )
                _, unit_sc, _ = per_unit_recovery(refs[rkey], refs["hold_losses"], refs["oracle_losses"], tau_floor=scale.tau_floor)
                pf = per_family_0_100(plant_names, refs[rkey], refs["hold_losses"], refs["oracle_losses"], scale.tau_floor)
                entry["controllers"][bkey] = {
                    "aiogym_score": round(float(sc["aiogym_score"]), 2),
                    "safe_pct": round(float(sc["safe_pct"]), 2),
                    "in_spec_pct": round(float(sc["in_spec_pct"]), 2),
                    "mean_loss": round(float(sc["mean_loss"]), 4),
                    "worst10": round(float(sc["worst10"]), 2),
                    "iqm": round(float(sc["iqm"]), 2),
                    "max_unit_score": round(float(np.max(unit_sc)), 2),
                    "by_family_score": pf,
                    "unit_losses": [round(float(x), 5) for x in refs[rkey]],
                    "unit_scores": [round(float(x), 2) for x in unit_sc.tolist()],
                }
                if not spec.unpaired or bkey in ("hold", "oracle"):
                    print(
                        f"  {sname:<16} {bkey:<10}: score={sc['aiogym_score']:6.2f} | max_u={float(np.max(unit_sc)):6.2f} | "
                        f"safe={sc['safe_pct']:5.1f}% | in_spec={sc['in_spec_pct']:5.1f}% | loss={sc['mean_loss']:6.2f}",
                        flush=True,
                    )

        # Evaluate neural checkpoints
        pub_runner = PublicRunner(unpaired=spec.unpaired)
        eval_batches = batches
        ckpt_dev = args.ckpt_device if (args.ckpt_device == "cuda" and torch.cuda.is_available()) else "cpu"
        for lbl, ckpt_path in ckpt_pairs:
            t1 = time.time()
            ctl, _ = build_controller("aio.hflash_adapter:policy", ckpt_path, device=ckpt_dev, batch=eval_batches[0])
            res = pub_runner.run(eval_batches, ctl, steps=args.steps)
            card = scale.scorecard(
                res.unit_losses,
                safe_pct=res.safe_pct,
                in_spec_pct=res.in_spec_pct,
                controller=lbl,
                privileged=False,
                official=False,
                is_integrating=res.is_integrating,
                pre_event_losses=res.pre_event_losses,
                post_event_losses=res.post_event_losses,
            )
            ul_np = res.unit_losses.detach().cpu().numpy()
            _, unit_sc, _ = per_unit_recovery(ul_np, refs["hold_losses"], refs["oracle_losses"], tau_floor=scale.tau_floor)
            pf = per_family_0_100(plant_names, ul_np, refs["hold_losses"], refs["oracle_losses"], scale.tau_floor)
            entry["controllers"][lbl] = {
                "aiogym_score": round(float(card["aiogym_score"]), 2),
                "safe_pct": round(float(card["safe_pct"]), 2),
                "in_spec_pct": round(float(card["in_spec_pct"]), 2),
                "mean_loss": round(float(card["mean_loss"]), 4),
                "worst10": round(float(card["worst10"]), 2),
                "iqm": round(float(card["iqm"]), 2),
                "max_unit_score": round(float(np.max(unit_sc)), 2),
                "by_family_score": pf,
                "unit_losses": [round(float(x), 5) for x in ul_np.tolist()],
                "unit_scores": [round(float(x), 2) for x in unit_sc.tolist()],
            }
            print(
                f"  {sname:<16} {lbl:<10}: score={card['aiogym_score']:6.2f} | max_u={float(np.max(unit_sc)):6.2f} | "
                f"safe={card['safe_pct']:5.1f}% | in_spec={card['in_spec_pct']:5.1f}% | loss={card['mean_loss']:6.2f} | {time.time()-t1:.1f}s",
                flush=True,
            )
            del ctl
            torch.cuda.empty_cache()

        summary[sname] = entry
        summary_path.write_text(dumps_strict(summary, indent=2), encoding="utf-8")

    print("=== H5_V2_DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
