#!/usr/bin/env python3
"""Strict Same-Wall-Clock End-to-End Benchmark: Dual-Slot (`single_slot_mv=False`) vs Single-Slot (`single_slot_mv=True`).

Measures real end-to-end training speed (steps/min, ticks/sec), peak allocated & reserved VRAM (GB),
and exact wall clock under an identical wall-clock budget, then evaluates BOTH arms (or existing
checkpoints via `--eval-only`) through the SINGLE canonical DEV evaluator (`run_dev_720_diagnostic`
+ `score_dev_report_0_100`) and ONE canonical refs JSON (`--refs-json`, default
`aio/m4/dev_bench_refs.json`), plus clean per-condition wired delegation & direction-disclosure
metrics (`takeover_mv_coverage_pct`, `issuable_opportunity_coverage_pct`, `whole_plant_cost`)
using `hflash.wiring.certify_write_point_prior` and `hflash.wiring.wiring_env_version`.

Examples:
  # Same-wall-clock 20-min Phase 2 CRN-RLOO v2 head-to-head on CUDA:
  python scripts/bench_single_slot_wallclock.py \\
    --trainer rloo_v2 --arch m7_deep --m7-preset deep --init-from /path/to/ckpt.pt \\
    --wall-clock-minutes 20 --device cuda --out-dir runs/bench_ss_20m

  # Eval-only comparison of two deploy checkpoints against canonical refs:
  python scripts/bench_single_slot_wallclock.py \\
    --eval-only --dual-ckpt /path/to/dual.pt --single-ckpt /path/to/single.pt \\
    --eval-mode full_720 --device cuda --json-out /tmp/ss_eval.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEFAULT_SUITE_ORDER,
    DEV_BENCH_REFS_PATH,
    _extract_full_window_dict,
    _extract_unit_scored_losses,
    _score_per_unit_exact,
    build_dev_diag_batch,
    dumps_strict_json,
    load_dev_bench_refs,
    resolve_dev_bench_mode,
    run_dev_720_diagnostic,
    run_sliced_rollout,
    score_dev_report_0_100,
)
from aio.m6.controller import (
    AIOM6PublicController,
    _policy_arch_version,
    _policy_model_name,
    load_m6_or_m7_deep_checkpoint,
)
from aio.m6.model import M6_SIZES, M6Policy, m6_param_count, save_deploy_checkpoint
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer
from aio.m6.trainer import M6TrainConfig, M6Trainer, phase1_lr_at, phase1_student_prob
from aio.m7.deep_policy import M7_DEEP_SIZES
import hflash
from hflash.control.oracle import batch_digest_version, compute_batch_sha256
from hflash.core.types import ProcessBatch
from hflash.protocol.obs import DEFAULT_OBS_VERSION
from hflash.wiring import certify_write_point_prior, wiring_env_version

SCHEMA_VERSION: str = "aio-single-slot-wallclock-bench/2.0"
WIRED_CONDITION_SUITES: tuple[str, ...] = ("dev-wired-normal-12x5", "dev-fault-12x5")


def _resolve_device(raw_device: str) -> torch.device:
    s = str(raw_device).strip().lower()
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(s)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return dev


def _cuda_reset_peak(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)


def _cuda_peak_vram_gb(dev: torch.device) -> tuple[float, float]:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize(dev)
    return (
        round(float(torch.cuda.max_memory_allocated(dev)) / float(1024**3), 4),
        round(float(torch.cuda.max_memory_reserved(dev)) / float(1024**3), 4),
    )


def _clean_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _mean_finite(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(clean) / float(len(clean))) if clean else None


def _fmt_opt(val: Optional[float], prec: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    return f"{float(val):.{prec}f}{suffix}"


def _load_canonical_refs(refs_json: Optional[str]) -> tuple[Optional[dict[str, Any]], str]:
    if refs_json is not None and str(refs_json).strip():
        p = Path(refs_json).expanduser()
        return load_dev_bench_refs(p), str(p)
    try:
        return load_dev_bench_refs(DEV_BENCH_REFS_PATH), str(DEV_BENCH_REFS_PATH)
    except OSError:
        return None, str(DEV_BENCH_REFS_PATH)


def _match_canonical_ref_by_sha(
    refs_doc: Optional[Mapping[str, Any]],
    *,
    steps: int,
    n_scale: float,
    batch_sha256_auto: str,
    n_units: int,
    env_version: str,
) -> Optional[dict[str, Any]]:
    """Match a condition batch strictly by exact `batch_sha256_auto` & unit count in `--refs-json`."""
    if not isinstance(refs_doc, Mapping):
        return None
    maps: list[Mapping[str, Any]] = []
    modes = refs_doc.get("modes")
    if isinstance(modes, Mapping):
        for mk in (resolve_dev_bench_mode(steps=int(steps), n_scale=float(n_scale)), f"custom_{int(steps)}_s{float(n_scale)}"):
            if mk and isinstance(modes.get(mk), Mapping) and isinstance(modes[mk].get("suites"), Mapping):
                maps.append(modes[mk]["suites"])
    if isinstance(refs_doc.get("suites"), Mapping):
        maps.append(refs_doc["suites"])

    for smap in maps:
        for sref in smap.values():
            if not isinstance(sref, Mapping):
                continue
            if sref.get("batch_sha256_auto") != batch_sha256_auto:
                continue
            if sref.get("steps") is not None and int(sref["steps"]) != int(steps):
                continue
            if sref.get("env_version") is not None and str(sref["env_version"]) != str(env_version):
                continue
            if not bool(sref.get("normalizable", True)):
                continue
            hl, ol = sref.get("hold_losses"), sref.get("oracle_losses")
            if isinstance(hl, list) and isinstance(ol, list) and len(hl) == int(n_units) and len(ol) == int(n_units):
                return {
                    "hold_losses": [float(x) for x in hl],
                    "oracle_losses": [float(x) for x in ol],
                    "tau_floor": _clean_float(sref.get("tau_floor")),
                }
    return None


def _certify_wp_batch(batch: ProcessBatch) -> ProcessBatch:
    """Return a non-mutating copy certified via canonical `hflash.wiring.certify_write_point_prior`."""
    if batch.wiring_spec is None:
        return batch
    w_cert, _ = certify_write_point_prior(batch, batch.wiring_spec, disclose_mask=True)
    b_cert = copy.copy(batch)
    b_cert.wiring_spec = w_cert
    b_cert.meta = dict(batch.meta)
    b_cert.meta["verified_wp_direction"] = True
    return b_cert


# ==============================================================================
# Single Canonical Evaluator + Wired Condition Coverage Slices
# ==============================================================================
@torch.no_grad()
def evaluate_arm(
    policy: M6Policy,
    *,
    steps: int,
    n_scale: float,
    device: str,
    refs_doc: Optional[Mapping[str, Any]],
    wired_batches: Mapping[str, tuple[ProcessBatch, ProcessBatch]],
) -> dict[str, Any]:
    """Evaluate one policy with the SINGLE canonical DEV evaluator + wired condition slices."""
    ctl = AIOM6PublicController(policy.eval(), device=device, units="physical", delegate_unknown_dir_to_hold=False)
    report = run_dev_720_diagnostic(
        ctl,
        controller_meta={
            "name": _policy_model_name(policy),
            "class": type(ctl).__name__,
            "arch": _policy_arch_version(policy),
            "single_slot_mv": bool(getattr(policy.cfg, "single_slot_mv", False)),
            "privileged": False,
        },
        suites=list(DEFAULT_SUITE_ORDER),
        steps=int(steps),
        n_scale=float(n_scale),
        device=device,
        units="physical",
        calm=False,
    )
    bench = score_dev_report_0_100(report, refs=refs_doc)

    suite_rows: dict[str, dict[str, Any]] = {}
    mean_j_vals: list[float] = []
    for sname in DEFAULT_SUITE_ORDER:
        sres = (report.get("suites") or {}).get(sname)
        if not isinstance(sres, Mapping):
            continue
        if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arms = sres.get("arms") or {}
            fws = [_extract_full_window_dict(arms[a]) for a in BLIND_PRIMARY_ARMS if isinstance(arms.get(a), Mapping)]
            mj = _mean_finite([_clean_float(fw.get("mean_loss")) for fw in fws])
            sf = _mean_finite([_clean_float(fw.get("safe_pct")) for fw in fws])
        else:
            fw = _extract_full_window_dict(sres)
            mj = _clean_float(fw.get("mean_loss"))
            sf = _clean_float(fw.get("safe_pct"))
        if mj is not None:
            mean_j_vals.append(mj)
        b_tmp = build_dev_diag_batch(sname, n_scale=float(n_scale), steps=int(steps), device="cpu")
        suite_rows[sname] = {
            "score_0_100": (bench.get("suite_bench_scores") or {}).get(sname),
            "status": (bench.get("suite_bench_status") or {}).get(sname, "unreferenced"),
            "safe_pct": round(sf, 2) if sf is not None else None,
            "whole_plant_cost": round(mj, 4) if mj is not None else None,
            "batch_sha256_auto": compute_batch_sha256([b_tmp], version="auto"),
            "batch_digest_version": batch_digest_version([b_tmp], version="auto"),
            "env_version": wiring_env_version(b_tmp),
        }

    # Clean per-condition wired slices (NO ad-hoc anchor recomputation!)
    conditions: dict[str, dict[str, dict[str, Any]]] = {
        "verified_wp_direction": {},
        "delegate_unconfirmed_to_hold": {},
    }
    for sname, (b_raw, b_cert) in wired_batches.items():
        for cond_key, batch_use, delegate_flag, sem in (
            ("verified_wp_direction", b_cert, False, "pure_direction_disclosure_same_writable_set"),
            ("delegate_unconfirmed_to_hold", b_raw, True, "partial_takeover_hold_write_point_du0"),
        ):
            ctl_c = AIOM6PublicController(
                policy.eval(), device=device, units="physical", delegate_unknown_dir_to_hold=delegate_flag
            )
            res_c = run_sliced_rollout(batch_use, ctl_c, steps=int(steps), units="physical", unpaired=False, calm=False)
            fw_c = _extract_full_window_dict(res_c)
            u_c = _extract_unit_scored_losses(res_c)
            j_c = _clean_float(fw_c.get("mean_loss"))
            safe_c = _clean_float(fw_c.get("safe_pct"))
            sha_auto = compute_batch_sha256([batch_use], version="auto")
            env_v = wiring_env_version(batch_use)
            matched = _match_canonical_ref_by_sha(
                refs_doc, steps=int(steps), n_scale=float(n_scale),
                batch_sha256_auto=sha_auto, n_units=int(batch_use.n), env_version=env_v,
            )
            sc_c = (
                round(_score_per_unit_exact(u_c, matched["hold_losses"], matched["oracle_losses"], tau_floor=matched["tau_floor"]), 4)
                if (matched is not None and u_c is not None and len(u_c) == int(batch_use.n))
                else None
            )
            cov = ctl_c.get_takeover_coverage_stats(whole_plant_cost=j_c)
            conditions[cond_key][sname] = {
                "execution_semantics": sem,
                "anchor_status": "matched_ref_pack" if matched is not None else "no_matching_ref_pack",
                "score_0_100": sc_c,
                "safe_pct": round(safe_c, 2) if safe_c is not None else None,
                "whole_plant_cost": round(j_c, 4) if j_c is not None else None,
                "takeover_mv_coverage_pct": cov["takeover_mv_coverage_pct"],
                "issuable_opportunity_coverage_pct": cov["issuable_opportunity_coverage_pct"],
                "takeover_unit_full_pct": cov["takeover_unit_full_pct"],
                "takeover_unit_partial_pct": cov["takeover_unit_partial_pct"],
                "takeover_unit_zero_pct": cov["takeover_unit_zero_pct"],
                "batch_sha256_auto": sha_auto,
                "batch_digest_version": batch_digest_version([batch_use], version="auto"),
                "env_version": env_v,
                "n_units": int(batch_use.n),
            }

    return {
        "mode": bench.get("mode") or f"custom_{steps}_s{n_scale}",
        "steps": int(steps),
        "n_scale": float(n_scale),
        "bench_score": bench.get("bench_score"),
        "mean_safe_pct": bench.get("mean_safe_pct"),
        "whole_plant_cost": round(sum(mean_j_vals) / float(len(mean_j_vals)), 4) if mean_j_vals else None,
        "bench_refs": bench.get("bench_refs"),
        "suites": suite_rows,
        "wired_conditions": conditions,
    }


# ==============================================================================
# Strict Same-Wall-Clock End-to-End Training Arm Runner
# ==============================================================================
def run_same_wallclock_train_arm(
    *,
    single_slot_mv: bool,
    args: argparse.Namespace,
    arm_out_dir: Path,
    device: torch.device,
) -> tuple[M6Policy, dict[str, Any]]:
    arm_out_dir.mkdir(parents=True, exist_ok=True)
    budget_s = (
        float(args.wall_clock_seconds)
        if (args.wall_clock_seconds is not None and float(args.wall_clock_seconds) > 0.0)
        else float(args.wall_clock_minutes) * 60.0
    )
    max_steps = int(args.max_steps) if (args.max_steps is not None and int(args.max_steps) > 0) else 10**6
    dev_str = str(device)
    _cuda_reset_peak(device)

    t_setup0 = time.perf_counter()
    if args.trainer == "phase1":
        cfg_p1 = M6TrainConfig(
            arch=str(args.arch),  # type: ignore[arg-type]
            size=str(args.size),
            m7_preset=str(args.m7_preset),
            obs_version=(str(args.obs_version) if args.obs_version is not None else None),  # type: ignore[arg-type]
            action_space=(str(args.action_space) if args.action_space is not None else None),  # type: ignore[arg-type]
            single_slot_mv=bool(single_slot_mv),
            compact_ms=True,
            shape_bucketing=bool(args.shape_bucketing),
            cuda_graph_rollout=bool(args.cuda_graph_rollout),
            b3_fastpath=bool(args.b3_fastpath),
            compile_model=bool(args.compile_model),
            grad_ckpt=bool(args.grad_ckpt),
            bf16=bool(args.bf16),
            stage="phase1",
            init_from=args.init_from,
            out_dir=str(arm_out_dir),
            seed=int(args.seed),
            device=dev_str,
            phase1_iters=max(1, min(max_steps, int(args.lr_horizon_steps))),
            phase1_lr=float(args.lr),
            phase1_batch_size=int(args.batch_size),
            episode_steps=int(args.episode_steps),
            max_prehistory=int(args.max_prehistory),
            updates_per_iter=int(args.updates_per_iter),
            update_micro_batch=int(args.micro_batch),
            aux_coef=float(args.aux_coef),
            handover_curriculum=bool(args.handover_curriculum),
            eval_every=10**9,
            full_eval_steps=(),
            save_every=10**9,
            env_workers=int(args.env_workers),
            resume=None,
        )
        trainer_p1 = M6Trainer(cfg_p1)
        setup_s = time.perf_counter() - t_setup0
        _cuda_reset_peak(device)
        t0, steps_done, sim_ticks_total, last_loss = time.perf_counter(), 0, 0, None
        for step in range(1, max_steps + 1):
            if steps_done > 0 and (time.perf_counter() - t0) >= budget_s:
                break
            lr_now = phase1_lr_at(step, int(cfg_p1.phase1_iters), float(cfg_p1.phase1_lr), int(cfg_p1.lr_warmup_steps), 0.15)
            traj, cs = trainer_p1.phase1_collect(step, phase1_student_prob(step))
            trainer_p1.recent_ring.append(traj)
            us = trainer_p1.phase1_update(lr_now)
            steps_done += 1
            sim_ticks_total += int(cs.get("sim_ticks", 0))
            last_loss = _clean_float(us.get("loss_total"))
            if (time.perf_counter() - t0) >= budget_s:
                break
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        wall_s = max(1e-6, time.perf_counter() - t0)
        peak_alloc_gb, peak_reserved_gb = _cuda_peak_vram_gb(device)
        ema_pol = copy.deepcopy(trainer_p1.ema_policy).eval()
        ckpt_path = save_deploy_checkpoint(ema_pol, arm_out_dir / "actor.pt", checkpoint_step=steps_done)
        params = int(m6_param_count(ema_pol))
        del trainer_p1
    else:
        cfg_p2 = RLOOV2TrainConfig(
            arch=str(args.arch),  # type: ignore[arg-type]
            model_size=(str(args.m7_preset) if str(args.arch) == "m7_deep" else str(args.size)),
            init_from=args.init_from,
            out_dir=str(arm_out_dir),
            steps=max(1, min(max_steps, int(args.lr_horizon_steps))),
            seed=int(args.seed),
            device=dev_str,
            batch_units=int(args.batch_units),
            group_size=int(args.group_size),
            t_bptt=int(args.t_bptt),
            t_tail=int(args.t_tail),
            microbatch_units=int(args.micro_batch),
            grad_accum_batches=int(args.grad_accum_batches),
            lr=float(args.lr),
            bf16=bool(args.bf16),
            grad_ckpt=bool(args.grad_ckpt),
            use_compact_ms=True,
            single_slot_mv=bool(single_slot_mv),
            shape_bucketing=bool(args.shape_bucketing),
            cuda_graph_rollout=bool(args.cuda_graph_rollout),
            compile_model=bool(args.compile_model),
            use_handover_curriculum=bool(args.handover_curriculum),
            eval_every=10**9,
            eval_mode="none",
            full_eval_steps=(),
            save_every=10**9,
            env_workers=int(args.env_workers),
            resume=None,
        )
        trainer_p2 = RLOOV2Trainer(cfg_p2)
        setup_s = time.perf_counter() - t_setup0
        _cuda_reset_peak(device)
        t0, steps_done, last_loss = time.perf_counter(), 0, None
        for step in range(1, max_steps + 1):
            if steps_done > 0 and (time.perf_counter() - t0) >= budget_s:
                break
            row = trainer_p2.train_step(step)
            steps_done += 1
            last_loss = _clean_float(row.get("loss_total"))
            if (time.perf_counter() - t0) >= budget_s:
                break
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        wall_s = max(1e-6, time.perf_counter() - t0)
        sim_ticks_total = int(trainer_p2.cum_sim_ticks)
        peak_alloc_gb, peak_reserved_gb = _cuda_peak_vram_gb(device)
        ema_pol = copy.deepcopy(trainer_p2.ema_policy).eval()
        ckpt_path = save_deploy_checkpoint(ema_pol, arm_out_dir / "actor.pt", checkpoint_step=steps_done)
        params = int(m6_param_count(ema_pol))
        del trainer_p2

    _cuda_reset_peak(device)
    return ema_pol, {
        "single_slot_mv": bool(single_slot_mv),
        "trainer": str(args.trainer),
        "arch": _policy_arch_version(ema_pol),
        "model_name": _policy_model_name(ema_pol),
        "params": params,
        "budget_s": round(budget_s, 3),
        "setup_s": round(setup_s, 3),
        "wall_clock_s": round(wall_s, 3),
        "steps_completed": int(steps_done),
        "sim_ticks_total": int(sim_ticks_total),
        "steps_per_min": round(float(steps_done) / (wall_s / 60.0), 3),
        "ticks_per_sec": round(float(sim_ticks_total) / wall_s, 2),
        "peak_alloc_gb": peak_alloc_gb,
        "peak_reserved_gb": peak_reserved_gb,
        "last_loss_total": last_loss,
        "checkpoint_path": str(ckpt_path),
    }


def format_benchmark_report(report: Mapping[str, Any]) -> str:
    """Format concise ASCII summary: Same-Wall-Clock Speed/VRAM + Canonical Eval + Wired Conditions."""
    lines: list[str] = ["=" * 96, "SAME-WALL-CLOCK DUAL-SLOT VS SINGLE-SLOT BENCHMARK", "=" * 96]
    arms: Mapping[str, Mapping[str, Any]] = report.get("arms") or {}
    arm_names = list(arms.keys())

    if any(isinstance(arms[a].get("train"), Mapping) for a in arm_names):
        lines.append("\n[Speed & Peak VRAM]")
        lines.append(f"{'Arm':<13} {'SingleSlot':<10} {'Steps':>6} {'Steps/min':>10} {'Ticks/sec':>10} {'AllocGB':>8} {'ResGB':>8} {'Wall(s)':>8}")
        lines.append("-" * 82)
        for an in arm_names:
            tr = arms[an].get("train") or {}
            lines.append(
                f"{an:<13} {str(bool(tr.get('single_slot_mv'))):<10} {int(tr.get('steps_completed', 0)):>6} "
                f"{_fmt_opt(tr.get('steps_per_min'), 2):>10} {_fmt_opt(tr.get('ticks_per_sec'), 1):>10} "
                f"{_fmt_opt(tr.get('peak_alloc_gb'), 3):>8} {_fmt_opt(tr.get('peak_reserved_gb'), 3):>8} "
                f"{_fmt_opt(tr.get('wall_clock_s'), 2):>8}"
            )

    if any(isinstance(arms[a].get("eval"), Mapping) for a in arm_names):
        lines.append("\n[Canonical Benchmark Evaluation]")
        brefs0 = next(
            ((arms[a].get("eval") or {}).get("bench_refs") for a in arm_names if isinstance((arms[a].get("eval") or {}).get("bench_refs"), Mapping)),
            None,
        )
        if isinstance(brefs0, Mapping):
            lines.append(
                f"  Anchors: Hold=0.0 | Static-MPC={_fmt_opt(brefs0.get('static_mpc'), 2)} | "
                f"OmniPlan={_fmt_opt(brefs0.get('omniplan'), 2)} | Causal Oracle=100.0"
            )
        lines.append(f"{'Arm':<13} {'Mode':<14} {'Score(0-100)':>12} {'Safe%':>8} {'WholePlantJ':>11}")
        lines.append("-" * 64)
        for an in arm_names:
            ev = arms[an].get("eval") or {}
            lines.append(
                f"{an:<13} {str(ev.get('mode', 'n/a')):<14} {_fmt_opt(ev.get('bench_score'), 2):>12} "
                f"{_fmt_opt(ev.get('mean_safe_pct'), 2, '%'):>8} {_fmt_opt(ev.get('whole_plant_cost'), 4):>11}"
            )

        lines.append("\n[Wired Condition Slices — Direction Disclosure vs Hold Write-Point (`du=0`) Delegation]")
        lines.append(f"{'Arm':<13} {'Condition':<29} {'Suite':<22} {'Score':>7} {'Safe%':>7} {'CostJ':>8} {'MVCov%':>7} {'IssCov%':>8}")
        lines.append("-" * 108)
        for an in arm_names:
            wcond = (arms[an].get("eval") or {}).get("wired_conditions") or {}
            for ck in ("verified_wp_direction", "delegate_unconfirmed_to_hold"):
                smap = wcond.get(ck) or {}
                for sn in WIRED_CONDITION_SUITES:
                    r = smap.get(sn)
                    if not isinstance(r, Mapping):
                        continue
                    lines.append(
                        f"{an:<13} {ck:<29} {sn:<22} {_fmt_opt(r.get('score_0_100'), 2):>7} "
                        f"{_fmt_opt(r.get('safe_pct'), 1, '%'):>7} {_fmt_opt(r.get('whole_plant_cost'), 3):>8} "
                        f"{_fmt_opt(r.get('takeover_mv_coverage_pct'), 1, '%'):>7} "
                        f"{_fmt_opt(r.get('issuable_opportunity_coverage_pct'), 1, '%'):>8}"
                    )
    lines.append("=" * 96)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Same-Wall-Clock Dual-Slot vs Single-Slot Benchmark")
    ap.add_argument("--eval-only", action="store_true", default=False)
    ap.add_argument("--dual-ckpt", type=str, default=None)
    ap.add_argument("--single-ckpt", type=str, default=None)
    ap.add_argument("--trainer", type=str, default="rloo_v2", choices=("phase1", "rloo_v2"))
    ap.add_argument("--arch", type=str, default="m6", choices=("m6", "m7_deep"))
    ap.add_argument("--size", type=str, default="small", choices=tuple(M6_SIZES.keys()))
    ap.add_argument("--m7-preset", type=str, default="small", choices=tuple(M7_DEEP_SIZES.keys()))
    ap.add_argument("--obs-version", type=str, default=None, choices=("m2_legacy", "clean_v2", "clean_v3"))
    ap.add_argument("--action-space", type=str, default=None, choices=("slew_v1", "box_v2"))
    ap.add_argument("--init-from", type=str, default=None)
    ap.add_argument("--wall-clock-minutes", type=float, default=20.0)
    ap.add_argument("--wall-clock-seconds", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--lr-horizon-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=6210)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--shape-bucketing", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--cuda-graph-rollout", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--b3-fastpath", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--handover-curriculum", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--batch-units", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--episode-steps", type=int, default=192)
    ap.add_argument("--max-prehistory", type=int, default=64)
    ap.add_argument("--updates-per-iter", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum-batches", type=int, default=1)
    ap.add_argument("--t-bptt", type=int, default=128)
    ap.add_argument("--t-tail", type=int, default=64)
    ap.add_argument("--aux-coef", type=float, default=0.20)
    ap.add_argument("--env-workers", type=int, default=0)
    ap.add_argument("--eval-mode", type=str, default="full_720", choices=("full_720", "screen_384", "custom", "none"))
    ap.add_argument("--eval-steps", type=int, default=720)
    ap.add_argument("--eval-n-scale", type=float, default=1.0)
    ap.add_argument("--refs-json", type=str, default=None, help="Canonical refs JSON (default: aio/m4/dev_bench_refs.json)")
    ap.add_argument("--out-dir", type=str, default="runs/bench_single_slot_wallclock")
    ap.add_argument("--json-out", type=str, default=None)
    return ap


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(args.device)
    dev_str = str(dev)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_policies: dict[str, M6Policy] = {}
    arm_reports: dict[str, dict[str, Any]] = {}
    if args.eval_only:
        if not args.dual_ckpt and not args.single_ckpt:
            raise ValueError("--eval-only requires at least one of --dual-ckpt or --single-ckpt")
        for an, ckpt_p in (("dual_slot", args.dual_ckpt), ("single_slot", args.single_ckpt)):
            if ckpt_p:
                pol, meta = load_m6_or_m7_deep_checkpoint(ckpt_p, device=dev, weights_only=True)
                arm_policies[an] = pol
                arm_reports[an] = {"checkpoint_meta": meta, "single_slot_mv": bool(getattr(pol.cfg, "single_slot_mv", False))}
    else:
        for an, ss_flag in (("dual_slot", False), ("single_slot", True)):
            pol, tr_stats = run_same_wallclock_train_arm(
                single_slot_mv=ss_flag, args=args, arm_out_dir=out_dir / an, device=dev
            )
            arm_policies[an] = pol
            arm_reports[an] = {"single_slot_mv": bool(ss_flag), "train": tr_stats}

    refs_doc, refs_path_str = _load_canonical_refs(getattr(args, "refs_json", None))
    wiring_envs: set[str] = set()
    if args.eval_mode != "none":
        eval_steps, eval_n_scale = (
            (720, 1.0) if args.eval_mode == "full_720"
            else ((384, 0.5) if args.eval_mode == "screen_384" else (int(args.eval_steps), float(args.eval_n_scale)))
        )
        wired_batches: dict[str, tuple[ProcessBatch, ProcessBatch]] = {}
        for sn in WIRED_CONDITION_SUITES:
            b_raw = build_dev_diag_batch(sn, n_scale=eval_n_scale, steps=eval_steps, device="cpu")
            b_cert = _certify_wp_batch(b_raw)
            wired_batches[sn] = (b_raw, b_cert)
            wiring_envs.add(wiring_env_version(b_raw))
            wiring_envs.add(wiring_env_version(b_cert))
        for an, pol in arm_policies.items():
            arm_reports[an]["eval"] = evaluate_arm(
                pol, steps=eval_steps, n_scale=eval_n_scale, device=dev_str,
                refs_doc=refs_doc, wired_batches=wired_batches,
            )

    comparison: dict[str, Any] = {}
    if "dual_slot" in arm_reports and "single_slot" in arm_reports:
        tr_d, tr_s = arm_reports["dual_slot"].get("train"), arm_reports["single_slot"].get("train")
        if isinstance(tr_d, Mapping) and isinstance(tr_s, Mapping):
            spm_d, spm_s = float(tr_d.get("steps_per_min") or 0.0), float(tr_s.get("steps_per_min") or 0.0)
            tps_d, tps_s = float(tr_d.get("ticks_per_sec") or 0.0), float(tr_s.get("ticks_per_sec") or 0.0)
            vram_d, vram_s = float(tr_d.get("peak_alloc_gb") or 0.0), float(tr_s.get("peak_alloc_gb") or 0.0)
            comparison = {
                "steps_per_min_speedup_x": round(spm_s / spm_d, 4) if spm_d > 0 else None,
                "ticks_per_sec_speedup_x": round(tps_s / tps_d, 4) if tps_d > 0 else None,
                "peak_alloc_vram_delta_gb": round(vram_s - vram_d, 4),
                "peak_alloc_vram_saving_pct": round(100.0 * (vram_d - vram_s) / vram_d, 2) if vram_d > 0 else None,
            }

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "env_version": {
            "hflash_version": str(getattr(hflash, "__version__", "unknown")),
            "wiring_env_versions": sorted(wiring_envs),
            "obs_version": str(DEFAULT_OBS_VERSION),
            "batch_digest_mode": "auto",
            "scorer": "dev_diag_720_whole_plant_0_100",
        },
        "refs_json": refs_path_str,
        "device": dev_str,
        "eval_mode": str(args.eval_mode),
        "eval_only": bool(args.eval_only),
        "arms": arm_reports,
        "comparison": comparison,
    }
    json_path = Path(args.json_out).expanduser() if args.json_out else (out_dir / "report.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(dumps_strict_json(report, indent=2) + "\n", encoding="utf-8")
    report["json_path"] = str(json_path)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_benchmark(args)
    print(format_benchmark_report(report), flush=True)
    print(f"Wrote strict JSON report ({report['schema']}) -> {report['json_path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
