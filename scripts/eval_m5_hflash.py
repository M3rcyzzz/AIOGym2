#!/usr/bin/env python3
"""Locked 8-Track AIOGym-Bench & Pure-DEV 720-Step Evaluator for AIO M.5 Deploy Checkpoints.

Runs deploy-only `AIOM5PublicController` (`PRIVILEGED = False`, ZERO aux_heads/critic) strictly
through `hflash.bench.runner.PublicRunner` against locked `hflash-batch-v2-audited/1.0` packs/refs,
validates exact pack/ref SHA-256 provenance via `aio.frozen_eval.verify_frozen_eval_manifest`, and
writes the canonical `hflash_eval.json` schema compatible with `monitoring.train_status`.

Optionally also executes the 6-suite pure-DEV 720-step diagnostic (`aio.m4.dev_diag_720`) via
`--dev-720` / `--dev-720-out`.

Examples:
  # Official locked 8-track AIOGym-Bench evaluation:
  python scripts/eval_m5_hflash.py --actor runs/m5/best.pt --refs-dir /path/to/refs \
      --units physical --steps 720 --device cuda --out runs/m5/hflash_eval.json

  # Ad-hoc raw smoke run + DEV-720 diagnostic:
  python scripts/eval_m5_hflash.py --actor runs/m5/actor.pt --suites synth-12x5 \
      --n 4 --steps 32 --units physical --dev-720 --dev-720-steps 32 --dev-720-n-scale 0.25 \
      --out /tmp/m5_eval.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.frozen_eval import (
    CANONICAL_8_TRACK_NAMES,
    format_bench_summary_line,
    load_eval_track_detailed,
    preflight_bench_suites,
    summarize_bench_eval,
    summarize_raw_track_result,
    verify_frozen_eval_manifest,
)
from aio.m4.core_v5 import m5_model_name, m5_model_size
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER,
    DEV_DIAG_SUITES,
    dumps_strict_json,
    format_summary_table,
    run_dev_720_diagnostic,
)
from aio.m4.m5_controller import AIOM5PublicController
from aio.m4.m5_trainer import write_text_atomic
from aio.m4.obs_v2 import OBS_CONTRACT_V2_VERSION
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import FrozenScale
from hflash.bench.suites import build_suite_batches, get_suite
from hflash.control.oracle import compute_frozen_oracle_anchor

_FROZEN_HFLASH_DEFAULTS: dict[str, tuple[int, str]] = {
    "synth-12x5": (64, "synth-12x5_n64_w1_s720.refs.json"),
    "synth-24x10": (32, "synth-24x10_n32_w1_s720.refs.json"),
    "synth-48x20": (16, "synth-48x20_n16_w1_s720.refs.json"),
    "shift-12x5": (32, "shift-12x5_n32_w1_s720.refs.json"),
    "fault-12x5": (32, "fault-12x5_n32_w1_s720.refs.json"),
    "mech-heldout": (14, "mech-heldout_n14_w1_s720.refs.json"),
    "mech-industrial": (6, "mech-industrial_n6_w1_s720.refs.json"),
    "unpaired-12x5": (64, "synth-12x5_n64_w1_s720.refs.json"),
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_short_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        val = out.decode("utf-8", errors="ignore").strip()
        return val or None
    except Exception:
        return None


@torch.no_grad()
def evaluate_m5_hflash(
    *,
    actor: Union[str, Path],
    refs_dir: Optional[Union[str, Path]] = None,
    suites: Sequence[str] = CANONICAL_8_TRACK_NAMES,
    units: str = "physical",
    steps: Optional[int] = 720,
    n: Optional[int] = None,
    windows: int = 1,
    seed: Optional[int] = None,
    with_anchors: bool = False,
    preflight_only: bool = False,
    device: str = "auto",
    threads: int = 0,
    out: Optional[Union[str, Path]] = None,
    run_dev_720: bool = False,
    dev_720_suites: Sequence[str] = DEV_DIAG_SUITE_ORDER,
    dev_720_steps: int = 720,
    dev_720_n_scale: float = 1.0,
    dev_720_out: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Evaluate a deploy-only M.5 checkpoint strictly through `PublicRunner` and verify manifest."""
    if int(threads) > 0:
        torch.set_num_threads(int(threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    actor_path = Path(actor).expanduser()
    ckpt_sha = _file_sha256(actor_path)
    git_commit = _git_short_commit()

    ctl = AIOM5PublicController.from_checkpoint(actor_path, device=dev, units=units, stay=True)  # type: ignore[arg-type]
    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError("AIOM5PublicController must have PRIVILEGED=False")

    mname = m5_model_name(ctl.cfg)
    ckpt_step = ctl.checkpoint_meta.get("checkpoint_step")
    eff_obs_contract: dict[str, Any] = {
        "version": OBS_CONTRACT_V2_VERSION,
        "window": ctl.cfg.window,
        "patch": ctl.cfg.patch,
        "refresh": ctl.cfg.refresh,
        "deadband": ctl.cfg.deadband,
    }

    suite_names = [str(s).strip() for s in suites if str(s).strip()]
    if len(suite_names) != len(set(suite_names)):
        dups = sorted({s for s in suite_names if suite_names.count(s) > 1})
        raise ValueError(f"Duplicate suite names are forbidden: {dups}")
    is_partial_subset = set(suite_names) != set(CANONICAL_8_TRACK_NAMES)

    results: dict[str, Any] = {}
    eval_tuples: list[tuple[str, int, str]] = []
    pack_sha256_map: dict[str, Optional[str]] = {}
    ref_sha256_map: dict[str, Optional[str]] = {}

    refs_p = Path(refs_dir).expanduser() if refs_dir else None

    if refs_p is not None and preflight_only:
        for sname in suite_names:
            spec = get_suite(sname)
            base_suite = "synth-12x5" if sname == "unpaired-12x5" else sname
            def_n, def_ref = _FROZEN_HFLASH_DEFAULTS.get(
                sname, (spec.n_units, f"{base_suite}_n{spec.n_units}_w1_s720.refs.json")
            )
            n_units = int(n) if n is not None else def_n
            st_cnt = int(steps) if steps is not None else spec.steps_per_window
            cand_refs = [
                f"{base_suite}_n{n_units}_w1_s{st_cnt}.refs.json",
                def_ref,
                f"{base_suite}_n{n_units}_w1.json",
                f"{base_suite}.refs.json",
                f"{base_suite}.json",
            ]
            ref_file = next((rf for rf in cand_refs if (refs_p / rf).is_file()), cand_refs[0])
            eval_tuples.append((sname, n_units, ref_file))
        pf = preflight_bench_suites(refs_p, eval_tuples, steps=(int(steps) if steps is not None else 720), verbose=True)
        pf["model_name"] = mname
        pf["requested_suites"] = suite_names
        pf["is_full_8_track_request"] = not is_partial_subset
        pf["effective_obs_contract"] = eff_obs_contract
        pf["checkpoint_step"] = ckpt_step
        pf["checkpoint_sha256"] = ckpt_sha
        pf["git_commit"] = git_commit
        if out:
            write_text_atomic(Path(out).expanduser(), json.dumps(pf, indent=2, allow_nan=False) + "\n")
        return pf

    if refs_p is not None:
        cached_batches: dict[str, Any] = {}
        for sname in suite_names:
            spec = get_suite(sname)
            base_suite = "synth-12x5" if sname == "unpaired-12x5" else sname
            def_n, def_ref = _FROZEN_HFLASH_DEFAULTS.get(
                sname, (spec.n_units, f"{base_suite}_n{spec.n_units}_w1_s720.refs.json")
            )
            n_units = int(n) if n is not None else def_n
            st_cnt = int(steps) if steps is not None else spec.steps_per_window
            cand_refs = [
                f"{base_suite}_n{n_units}_w1_s{st_cnt}.refs.json",
                def_ref,
                f"{base_suite}_n{n_units}_w1.json",
                f"{base_suite}.refs.json",
                f"{base_suite}.json",
            ]
            ref_file = next((rf for rf in cand_refs if (refs_p / rf).is_file()), cand_refs[0])
            eval_tuples.append((sname, n_units, ref_file))
            tr = load_eval_track_detailed(refs_p, sname, n_units, ref_file, st_cnt, cached_batches)
            tr_ref_sha = tr.key[0] if tr.key is not None else None
            tr_pack_sha = tr.key[1] if tr.key is not None else None
            ref_sha256_map[sname] = tr_ref_sha
            pack_sha256_map[sname] = tr_pack_sha
            if not tr.runnable or tr.batches is None:
                results[sname] = dict(
                    status="unreadable",
                    reason=tr.reason,
                    n_units=n_units,
                    n_windows=1,
                    steps=st_cnt,
                    unpaired=bool(spec.unpaired),
                    ref_source="frozen_refs",
                    ref_file=ref_file,
                    ref_sha256=tr_ref_sha,
                    pack_sha256=tr_pack_sha,
                    batch_sha256=tr.batch_sha256,
                )
                continue
            run_batches = tr.batches if (sname.startswith("mech-") or dev == "cpu") else [b.to(dev) for b in tr.batches]
            runner = PublicRunner(units=units, unpaired=spec.unpaired)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            res = runner.run(run_batches, ctl, steps=st_cnt)
            dt_s = time.perf_counter() - t0
            if tr.normalizable and tr.scale is not None:
                card = tr.scale.scorecard(
                    res.unit_losses,
                    safe_pct=res.safe_pct,
                    in_spec_pct=res.in_spec_pct,
                    controller=mname,
                    privileged=False,
                    official=False,
                    is_integrating=res.is_integrating,
                    pre_event_losses=res.pre_event_losses,
                    post_event_losses=res.post_event_losses,
                    meta=dict(actor=str(actor_path), elapsed_s=round(dt_s, 3), mean_tv=round(res.mean_tv, 4)),
                )
                results[sname] = dict(
                    status="scored",
                    score=round(float(card["aiogym_score"]), 3),
                    med=round(float(card["median_score"]), 3),
                    worst10=round(float(card["worst10"]), 3),
                    iqm=round(float(card["iqm"]), 3),
                    ci95=card["ci95"],
                    loss=round(float(res.unit_losses.mean().item()), 4),
                    safe=round(float(res.safe_pct), 2),
                    in_spec_pct=None if res.in_spec_pct is None else round(float(res.in_spec_pct), 2),
                    action_tv=round(float(res.mean_tv), 4),
                    elapsed_s=round(dt_s, 3),
                    n_units=n_units,
                    n_windows=1,
                    steps=st_cnt,
                    unpaired=bool(spec.unpaired),
                    ref_source="frozen_refs",
                    ref_file=ref_file,
                    ref_sha256=tr_ref_sha,
                    pack_sha256=tr_pack_sha,
                    batch_sha256=tr.batch_sha256,
                    scorecard=card,
                )
            else:
                raw_sum = summarize_raw_track_result(res, tr)
                raw_sum["elapsed_s"] = round(dt_s, 3)
                raw_sum["n_units"] = n_units
                raw_sum["n_windows"] = 1
                raw_sum["steps"] = st_cnt
                raw_sum["unpaired"] = bool(spec.unpaired)
                raw_sum["ref_source"] = "frozen_refs"
                raw_sum["ref_file"] = ref_file
                raw_sum["ref_sha256"] = tr_ref_sha
                raw_sum["pack_sha256"] = tr_pack_sha
                results[sname] = raw_sum
        summary = summarize_bench_eval(
            results,
            eval_tuples,
            is_partial_suite_subset=is_partial_subset,
            required_suites=CANONICAL_8_TRACK_NAMES,
        )
        summary["is_partial_suite_subset"] = bool(is_partial_subset)
        print(f"[eval-m5-hflash] {mname} | {format_bench_summary_line(results)}", flush=True)
    else:
        for sname in suite_names:
            spec = get_suite(sname)
            n_units = int(n) if n is not None else min(spec.n_units, 16)
            n_win = max(1, int(windows))
            st_cnt = int(steps) if steps is not None else spec.steps_per_window
            sim_dev = "cpu" if sname.startswith("mech-") else dev
            batches = build_suite_batches(
                sname,
                n_units=n_units,
                n_windows=n_win,
                seed=seed,
                device=sim_dev,
            )
            runner = PublicRunner(units=units, unpaired=spec.unpaired)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            res = runner.run(batches, ctl, steps=st_cnt)
            dt_s = time.perf_counter() - t0
            pack_sha256_map[sname] = None
            ref_sha256_map[sname] = None
            entry: dict[str, Any] = dict(
                status="raw",
                suite=sname,
                n_units=n_units,
                n_windows=n_win,
                steps=st_cnt,
                unpaired=bool(spec.unpaired),
                ref_source="ad_hoc_anchors" if with_anchors else "none",
                loss=round(float(res.unit_losses.mean().item()), 4),
                safe=round(float(res.safe_pct), 2),
                in_spec_pct=None if res.in_spec_pct is None else round(float(res.in_spec_pct), 2),
                action_tv=round(float(res.mean_tv), 4),
                elapsed_s=round(dt_s, 3),
                pack_sha256=None,
                ref_sha256=None,
            )
            if with_anchors:
                refs = compute_frozen_oracle_anchor(batches, steps=st_cnt, suite_name=sname, include_hold=True)
                scale = FrozenScale.from_refs_dict({**refs, "suite": sname})
                card = scale.scorecard(
                    res.unit_losses,
                    safe_pct=res.safe_pct,
                    in_spec_pct=res.in_spec_pct,
                    controller=mname,
                    privileged=False,
                    official=False,
                    is_integrating=res.is_integrating,
                    pre_event_losses=res.pre_event_losses,
                    post_event_losses=res.post_event_losses,
                )
                entry.update(
                    status="scored",
                    score=round(float(card["aiogym_score"]), 3),
                    med=round(float(card["median_score"]), 3),
                    worst10=round(float(card["worst10"]), 3),
                    scorecard=card,
                )
            results[sname] = entry
            in_spec_str = "n/a" if entry["in_spec_pct"] is None else f"{entry['in_spec_pct']:.1f}%"
            print(
                f"[eval-m5-hflash] {sname:16s} loss={entry['loss']:.3f} safe={entry['safe']:.1f}% "
                f"in_spec={in_spec_str} tv={entry['action_tv']:.4f}"
                + (f" score={entry['score']:+.1f}" if "score" in entry else "")
                + f" ({dt_s:.2f}s)",
                flush=True,
            )
        summary = dict(
            suites=suite_names,
            mean_loss=round(float(np.mean([v["loss"] for v in results.values()])), 4) if results else None,
            mean_safe=round(float(np.mean([v["safe"] for v in results.values()])), 2) if results else None,
        )

    ref_source_top = "frozen_refs" if refs_p is not None else ("ad_hoc_anchors" if with_anchors else "none")
    payload: dict[str, Any] = dict(
        model_name=mname,
        params=m5_model_size(ctl.cfg),
        config=ctl.cfg.to_dict(),
        actor=str(actor_path),
        units=units,
        steps=int(steps) if steps is not None else 720,
        refs_dir=str(refs_p) if refs_p is not None else None,
        ref_source=ref_source_top,
        with_anchors=bool(with_anchors),
        use_archive_after_warmup=False,
        effective_obs_contract=eff_obs_contract,
        obs_contract=OBS_CONTRACT_V2_VERSION,
        checkpoint_step=ckpt_step,
        checkpoint_sha256=ckpt_sha,
        git_commit=git_commit,
        pack_sha256=pack_sha256_map,
        ref_sha256=ref_sha256_map,
        summary=summary,
        tracks=results,
    )
    manifest_verification = verify_frozen_eval_manifest(payload, refs_dir=refs_p)
    payload["manifest_verification"] = manifest_verification
    summary["official_comparable"] = bool(manifest_verification["official_comparable"])
    summary["diagnostic_only"] = bool(manifest_verification["diagnostic_only"])
    summary["manifest_version"] = manifest_verification["manifest_version"]
    if not manifest_verification["official_comparable"]:
        summary["complete"] = False
        summary["complete_8_tracks"] = False
        summary["main_mean"] = None
        summary["main_7_mean"] = None
        summary["all_8_mean"] = None
        summary["partial_main_mean"] = None
        summary["manifest_reasons"] = list(manifest_verification["reasons"])

    if run_dev_720 or dev_720_out is not None:
        dev_rep = run_dev_720_diagnostic(
            ctl,
            controller_meta={
                "name": mname,
                "class": type(ctl).__name__,
                "source": str(actor_path),
                "config": ctl.cfg.to_dict(),
                "obs_contract": OBS_CONTRACT_V2_VERSION,
                "privileged": False,
            },
            suites=list(dev_720_suites),
            steps=int(dev_720_steps),
            n_scale=float(dev_720_n_scale),
            device=dev,
            units=units,  # type: ignore[arg-type]
        )
        print(format_summary_table(dev_rep), flush=True)
        if dev_720_out is not None:
            write_text_atomic(Path(dev_720_out).expanduser(), dumps_strict_json(dev_rep, indent=2) + "\n")
        payload["dev_720_diagnostic"] = {
            "schema": dev_rep["schema"],
            "steps": int(dev_720_steps),
            "n_scale": float(dev_720_n_scale),
            "suites": list(dev_720_suites),
            "elapsed_total_s": dev_rep.get("elapsed_total_s"),
        }

    if out is not None:
        write_text_atomic(Path(out).expanduser(), json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Evaluate deploy-only AIO M.5 checkpoints on locked 8-track AIOGym-Bench & DEV-720 suites"
    )
    ap.add_argument("--actor", type=str, required=True, help="Path to deploy-only M.5 checkpoint (best.pt / actor.pt)")
    ap.add_argument("--refs-dir", type=str, default=None, help="Directory containing locked frozen *.refs.json packs")
    ap.add_argument(
        "--suites",
        type=str,
        default=",".join(CANONICAL_8_TRACK_NAMES),
        help="Comma-separated Hflash benchmark suites (default: all 8 canonical tracks)",
    )
    ap.add_argument("--units", type=str, default="physical", choices=("physical", "normalized"), help="Public obs framing")
    ap.add_argument("--steps", type=int, default=720, help="Horizon steps per window (default: 720)")
    ap.add_argument("--n", type=int, default=None, help="Optional unit count override for smoke runs")
    ap.add_argument("--windows", type=int, default=1, help="Number of own-stay windows (ad-hoc mode)")
    ap.add_argument("--seed", type=int, default=None, help="Optional seed override (ad-hoc mode)")
    ap.add_argument("--with-anchors", action="store_true", help="Compute ad-hoc Hold/Oracle anchors (diagnostic only)")
    ap.add_argument("--preflight-only", action="store_true", help="Verify frozen packs/refs without running rollouts")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"), help="Execution device")
    ap.add_argument("--threads", type=int, default=0, help="Optional torch CPU thread count")
    ap.add_argument("--out", type=str, default=None, help="Output path for canonical hflash_eval.json")

    ap.add_argument("--dev-720", action="store_true", help="Also run pure-DEV 720-step diagnostic suite")
    ap.add_argument(
        "--dev-720-suites",
        type=str,
        default=",".join(DEV_DIAG_SUITE_ORDER),
        help="Comma-separated pure-DEV diagnostic suites",
    )
    ap.add_argument("--dev-720-steps", type=int, default=720, help="Horizon for pure-DEV diagnostic")
    ap.add_argument("--dev-720-n-scale", type=float, default=1.0, help="Unit scale for pure-DEV diagnostic")
    ap.add_argument("--dev-720-out", type=str, default=None, help="Optional JSON output path for DEV-720 report")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    dev_suites = [s.strip() for s in str(args.dev_720_suites).split(",") if s.strip()]
    unknown_dev = [s for s in dev_suites if s not in DEV_DIAG_SUITES]
    if unknown_dev:
        raise ValueError(f"Unknown --dev-720-suites: {unknown_dev}")

    evaluate_m5_hflash(
        actor=args.actor,
        refs_dir=args.refs_dir,
        suites=suites,
        units=args.units,
        steps=args.steps,
        n=args.n,
        windows=args.windows,
        seed=args.seed,
        with_anchors=bool(args.with_anchors),
        preflight_only=bool(args.preflight_only),
        device=args.device,
        threads=int(args.threads),
        out=args.out,
        run_dev_720=bool(args.dev_720),
        dev_720_suites=dev_suites,
        dev_720_steps=int(args.dev_720_steps),
        dev_720_n_scale=float(args.dev_720_n_scale),
        dev_720_out=args.dev_720_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
