#!/usr/bin/env python3
"""Build reduced H5 v2 diagnostic packs, reference tables and scorecards.

The default eight tracks use one window each and share the synthetic 12x5
references between the paired and unpaired views. They do not reproduce the
full registry sizes. Existing frozen tables are read-only unless --force-refs
is supplied. Use a new --out directory to preserve earlier runs.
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

from hflash.bench.audit import audit_ref_identity, audit_suite_anchors
from hflash.bench.pack import freeze_pack, sha256_file, thaw_pack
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
    if wanted is not None and (not wanted or wanted - {row[0] for row in SUITES}):
        ap.error("Choose one or more H5 v2 suites: " + ", ".join(row[0] for row in SUITES))
    if args.steps <= 0 or args.n_windows <= 0:
        ap.error("--steps and --n-windows must be positive")
    ckpt_pairs: list[tuple[str, str]] = []
    for item in args.ckpts:
        lbl, pth = item.split("=", 1)
        if not lbl.strip() or lbl.strip() in {"hold", "static_mpc", "oracle"} or any(lbl.strip() == key for key, _ in ckpt_pairs):
            ap.error(f"Empty, duplicate or reserved controller label: {lbl!r}")
        ckpt_pairs.append((lbl.strip(), pth.strip()))

    summary_path = out_dir / args.summary_name
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    built_refs: set[Path] = set()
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
        ref_path = refs_dir / f"{ref_name}_n{n_units}_w{args.n_windows}_s{args.steps}.refs.json"
        pack_path = packs_dir / f"{ref_name}_n{n_units}_w{args.n_windows}.npz"
        rebuild = args.force_refs and ref_path not in built_refs

        # The frozen pack is the source of truth. Rebuilding from a seed can pair
        # today's generator with yesterday's reference scores.
        if not pack_path.exists() and ref_path.exists() and not rebuild:
            raise SystemExit(f"Missing pack for {ref_path}. Use a new --out directory or --force-refs.")
        if not pack_path.exists() or rebuild:
            generated = build_suite_batches(ref_name, n_units=n_units, n_windows=args.n_windows, device=run_dev)
            freeze_pack(generated, pack_path, suite_name=ref_name)
            del generated
        batches, header = thaw_pack(pack_path, device=run_dev)
        if (header.get("suite") not in (None, ref_name) or len(batches) != args.n_windows
                or any(b.n != n_units or b.dims[:4] != spec.dims for b in batches)):
            raise SystemExit(f"Unexpected frozen pack for {ref_name}: {pack_path}")
        plant_names = batches[0].meta.get("plant_names")
        if plant_names:
            uniq = sorted(set(plant_names))
            print(f"[{sname}] n={n_units}, unique families ({len(uniq)}): {uniq}", flush=True)

        if ref_path.exists() and not rebuild:
            refs = json.loads(ref_path.read_text(encoding="utf-8"))
            identity = audit_ref_identity(refs, batches, ref_name, steps=args.steps)
            if not identity.passed:
                raise SystemExit(f"{ref_path}: {identity.detail}. Use a new --out directory or --force-refs.")
        else:
            if is_mech:
                o_cfg = dict(horizon=14, iters=3, every=args.mech_oracle_every, linear_horizon=40, auto_horizon=False)
                e_cfg = dict(horizon=40, relinearize_every=20, auto_horizon=False)
            else:
                o_cfg = dict(horizon=24, iters=3, every=args.oracle_every, linear_horizon=60, auto_horizon=False)
                e_cfg = dict(horizon=60, relinearize_every=15, auto_horizon=False)
            refs = compute_frozen_oracle_anchor(
                batches,
                steps=args.steps,
                oracle_cfg=o_cfg,
                exact_cfg=e_cfg,
                include_hold=True,
                include_robust_envelope=True,
                include_public_envelope=True,
                suite_name=ref_name,
                save_path=ref_path,
            )
            built_refs.add(ref_path)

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

        # Retain earlier controllers only if the exact pack AND anchors match.
        identity_fields = {
            "suite": sname, "n_units": n_units, "steps": args.steps, "n_windows": args.n_windows,
            "batch_sha256": refs["batch_sha256"], "pack_sha256": sha256_file(pack_path),
            "refs_sha256": sha256_file(ref_path), "official": False,
        }
        entry = summary.get(sname, {})
        if any(entry.get(k) != v for k, v in identity_fields.items()):
            entry = {**identity_fields, "controllers": {}}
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
                    safe_pct=refs[f"{bkey}_safe_pct"],
                    in_spec_pct=refs[f"{bkey}_in_spec_pct"],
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
        tmp = summary_path.with_suffix(summary_path.suffix + ".tmp")
        tmp.write_text(dumps_strict(summary, indent=2), encoding="utf-8")
        tmp.replace(summary_path)

    print("=== H5_V2_DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
