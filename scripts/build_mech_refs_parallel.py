#!/usr/bin/env python3
"""Parallel per-unit & per-controller 720-step AIOGym Bench anchor builder for mechanistic ODE suites.

Compiles each suite ONCE, then forks CPU workers sharing the compiled `ProcessBatch` in memory
(zero recompilation overhead) to run all strictly-causal anchor candidates (`hold`, `static_mpc`,
`exact_linear_now`, `exact_linear_damped`, `oracle_nmpc`) across all units concurrently using
bit-exact `ProcessBatch.select_units([i])`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import torch

from hflash.bench.audit import audit_suite_anchors
from hflash.bench.pack import freeze_pack
from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.bench.scale import FrozenScale, dumps_strict
from hflash.bench.suites import build_suite_batches
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.oracle import ExactLinearNow, OracleNMPC

_SHARED_BATCHES: dict[str, list[Any]] = {}


def _run_unit_candidate(args: tuple[str, int, str, int]) -> dict[str, Any]:
    suite_name, unit_idx, cand_name, steps = args
    torch.set_num_threads(1)
    t0 = time.time()
    batches = _SHARED_BATCHES[suite_name]
    sub = [b.select_units([unit_idx]) for b in batches]
    pname = (sub[0].meta.get("plant_names") or [f"u{unit_idx}"])[0]
    pub = PublicRunner()
    priv = PrivilegedRunner()

    if cand_name == "hold":
        res = pub.run(sub, Hold(), steps=steps)
    elif cand_name == "static_mpc":
        res = pub.run(sub, StaticMPC.from_batch(sub[0], horizon=60, robust=True), steps=steps)
    elif cand_name == "exact_linear_now":
        res = priv.run(
            sub,
            ExactLinearNow(horizon=40, relinearize_every=20, auto_horizon=False, fast_mech_free=True),
            steps=steps,
        )
    elif cand_name == "exact_linear_damped":
        res = priv.run(
            sub,
            ExactLinearNow(
                horizon=40,
                move_suppression=3.0,
                zone_backoff=0.10,
                relinearize_every=20,
                auto_horizon=False,
                fast_mech_free=True,
            ),
            steps=steps,
        )
    elif cand_name == "exact_linear_heavy":
        res = priv.run(
            sub,
            ExactLinearNow(
                horizon=40,
                move_suppression=8.0,
                zone_backoff=0.10,
                relinearize_every=15,
                auto_horizon=False,
                fast_mech_free=True,
            ),
            steps=steps,
        )
    elif cand_name == "exact_linear_smith":
        res = priv.run(
            sub,
            ExactLinearNow(
                horizon=60,
                move_suppression=20.0,
                zone_backoff=0.10,
                relinearize_every=15,
                use_steady_layer=False,
                auto_horizon=False,
                fast_mech_free=True,
                obs_gain=0.28,
                integ_l1=0.18,
                integ_l2=0.008,
            ),
            steps=steps,
        )
    elif cand_name == "exact_linear_ultra":
        res = priv.run(
            sub,
            ExactLinearNow(
                horizon=60,
                move_suppression=80.0,
                zone_backoff=0.10,
                relinearize_every=20,
                use_steady_layer=False,
                auto_horizon=False,
                fast_mech_free=True,
                obs_gain=0.25,
                integ_l1=0.15,
                integ_l2=0.005,
            ),
            steps=steps,
        )
    elif cand_name == "oracle_nmpc":
        res = priv.run(
            sub,
            OracleNMPC(horizon=8, iters=3, every=60, linear_horizon=40, auto_horizon=False),
            steps=steps,
        )
    else:
        raise ValueError(f"Unknown candidate {cand_name!r}")

    out = {
        "unit": unit_idx,
        "plant": str(pname),
        "cand": cand_name,
        "loss": float(res.unit_losses[0].item()),
        "failed": bool(res.failed.any().item()),
        "tripped": bool(res.tripped.any().item()),
        "outside": float(res.unit_outside[0].item()) if res.unit_outside is not None else 0.0,
        "active": float(res.unit_active_cv_steps[0].item()) if res.unit_active_cv_steps is not None else 1.0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [{suite_name} u={unit_idx:2d} {pname:<13} {cand_name:<19}] "
        f"loss={out['loss']:7.3f} fail={out['failed']} trip={out['tripped']} ({out['elapsed_s']}s)",
        flush=True,
    )
    return out


def build_suite_parallel(suite_name: str, n_units: int, steps: int, out_dir: Path, max_workers: int) -> Path:
    t0 = time.time()
    torch.set_num_threads(1)
    print(f"=== [{suite_name}] Compiling suite once (n={n_units}, steps={steps}, workers={max_workers}) ===", flush=True)
    batches = build_suite_batches(suite_name, n_units=n_units, n_windows=1, device="cpu")
    _SHARED_BATCHES[suite_name] = batches
    print(f"=== [{suite_name}] Compiled in {time.time()-t0:.1f}s -> launching {max_workers} forked workers ===", flush=True)

    pack_path = out_dir / "packs" / f"{suite_name}_n{n_units}_w1.npz"
    freeze_pack(batches, pack_path, suite_name=suite_name)

    h = hashlib.sha256()
    for b in batches:
        for t in (b.P, b.T, b.seg_k, b.kinds, b.ramp):
            h.update(t.detach().cpu().numpy().tobytes())
    batch_sha256 = h.hexdigest()

    cands = (
        "oracle_nmpc",
        "exact_linear_now",
        "exact_linear_damped",
        "exact_linear_heavy",
        "exact_linear_smith",
        "exact_linear_ultra",
        "static_mpc",
        "hold",
    )
    pnames = list(batches[0].meta.get("plant_names") or [f"u{i}" for i in range(n_units)])
    slow_order = {"vam": 0, "refrig": 1, "tep": 2, "tep9": 3, "gaslib": 4, "bsm1": 5, "debut": 6, "meoh": 7}
    unit_order = sorted(range(n_units), key=lambda i: slow_order.get(str(pnames[i]).lower(), 50))
    jobs = [(suite_name, u, c, steps) for u in unit_order for c in cands]

    results: dict[tuple[int, str], dict[str, Any]] = {}
    ctx = mp.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        for res in ex.map(_run_unit_candidate, jobs):
            results[(res["unit"], res["cand"])] = res

    def _arr(c: str, k: str) -> list[Any]:
        return [results[(u, c)][k] for u in range(n_units)]

    oracle_losses: list[float] = []
    oracle_safe_count = 0
    oracle_out = 0.0
    oracle_act = 0.0
    pool_names = (
        "exact_linear_now",
        "oracle_nmpc",
        "exact_linear_damped",
        "exact_linear_heavy",
        "exact_linear_smith",
        "exact_linear_ultra",
        "static_mpc",
    )
    anchor_sources = list(pool_names)
    used_hold = False
    for u in range(n_units):
        pool_c = [results[(u, c)] for c in pool_names]
        best = min(pool_c, key=lambda d: d["loss"])
        if results[(u, "hold")]["loss"] < best["loss"]:
            best = results[(u, "hold")]
            used_hold = True
        oracle_losses.append(float(best["loss"]))
        if not best["failed"] and not best["tripped"]:
            oracle_safe_count += 1
        oracle_out += float(best["outside"])
        oracle_act += float(best["active"])
    if used_hold:
        anchor_sources.append("hold")

    def _safe_pct(c: str) -> float:
        return 100.0 * sum((not results[(u, c)]["failed"]) and (not results[(u, c)]["tripped"]) for u in range(n_units)) / max(n_units, 1)

    def _inspec_pct(c: str) -> float:
        tot_a = sum(results[(u, c)]["active"] for u in range(n_units))
        tot_o = sum(results[(u, c)]["outside"] for u in range(n_units))
        return 100.0 * (1.0 - tot_o / max(tot_a, 1.0)) if tot_a > 0 else 100.0

    hold_l = _arr("hold", "loss")
    hold_f = _arr("hold", "failed")
    hold_t = _arr("hold", "tripped")
    static_l = _arr("static_mpc", "loss")
    ag = audit_suite_anchors(
        hold_l,
        oracle_losses,
        hold_failed=hold_f,
        hold_tripped=hold_t,
        baseline_losses={"static_mpc": static_l},
    )

    refs: dict[str, Any] = {
        "schema": "aiogym-bench-refs/1.0",
        "version": "H5",
        "frozen": True,
        "suite": suite_name,
        "batch_sha256": batch_sha256,
        "n_units": n_units,
        "n_windows": 1,
        "steps": steps,
        "anchor_sources": anchor_sources,
        "oracle_losses": oracle_losses,
        "exact_linear_now_losses": _arr("exact_linear_now", "loss"),
        "oracle_nmpc_losses": _arr("oracle_nmpc", "loss"),
        "exact_linear_damped_losses": _arr("exact_linear_damped", "loss"),
        "exact_linear_heavy_losses": _arr("exact_linear_heavy", "loss"),
        "exact_linear_smith_losses": _arr("exact_linear_smith", "loss"),
        "exact_linear_ultra_losses": _arr("exact_linear_ultra", "loss"),
        "static_mpc_losses": static_l,
        "hold_losses": hold_l,
        "oracle_safe_pct": 100.0 * oracle_safe_count / max(n_units, 1),
        "oracle_in_spec_pct": 100.0 * (1.0 - oracle_out / max(oracle_act, 1.0)) if oracle_act > 0 else 100.0,
        "exact_linear_now_safe_pct": _safe_pct("exact_linear_now"),
        "exact_linear_now_in_spec_pct": _inspec_pct("exact_linear_now"),
        "oracle_nmpc_safe_pct": _safe_pct("oracle_nmpc"),
        "oracle_nmpc_in_spec_pct": _inspec_pct("oracle_nmpc"),
        "static_mpc_safe_pct": _safe_pct("static_mpc"),
        "static_mpc_in_spec_pct": _inspec_pct("static_mpc"),
        "hold_safe_pct": _safe_pct("hold"),
        "hold_in_spec_pct": _inspec_pct("hold"),
        "hold_failed": hold_f,
        "hold_tripped": hold_t,
        "anchor_audit": {"passed": bool(ag.passed), "detail": ag.detail},
    }
    ref_path = out_dir / "refs" / f"{suite_name}_n{n_units}_w1_s{steps}.refs.json"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ref_path.with_suffix(ref_path.suffix + ".tmp")
    tmp.write_text(dumps_strict(refs, indent=2), encoding="utf-8")
    tmp.replace(ref_path)

    sc = FrozenScale.from_refs_dict(refs)
    sm_card = sc.scorecard(static_l, safe_pct=refs["static_mpc_safe_pct"], in_spec_pct=refs["static_mpc_in_spec_pct"], controller="static_mpc")
    or_card = sc.scorecard(oracle_losses, safe_pct=refs["oracle_safe_pct"], in_spec_pct=refs["oracle_in_spec_pct"], controller="oracle", privileged=True)
    print(
        f"=== [{suite_name}] DONE in {time.time()-t0:.1f}s | audit={'PASS' if ag.passed else 'FAIL'} ({ag.detail}) | "
        f"oracle={or_card['aiogym_score']:.2f} | static_mpc={sm_card['aiogym_score']:.2f} ===",
        flush=True,
    )
    _SHARED_BATCHES.pop(suite_name, None)
    return ref_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/mnt/d/aiogym2-runs/h5_bench_v2"))
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--suites", type=str, default="mech-industrial,mech-heldout")
    ap.add_argument("--marker", type=str, default="", help="Optional marker string for process coordination")
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    suite_n = {"mech-industrial": 6, "mech-heldout": 14}
    for s in [x.strip() for x in args.suites.split(",") if x.strip()]:
        build_suite_parallel(s, suite_n[s], args.steps, args.out, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
