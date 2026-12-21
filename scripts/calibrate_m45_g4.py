#!/usr/bin/env python3
"""Issue #554 Gate 3 live Colab G4 short calibration benchmark & deadline schedule planner.

Measures exact stage-by-stage timings on the target ~60M (`--size large`, F_SPEC=6) model and
production `v45_control` (74% Hflash native: 38% 14-family linear + 36% all 34 train mech) mix
across a fixed, identical batch of worst-case + production tickets:
  - 48x20 linear (cold_start & mixed)
  - High-nx mechanistic ODEs: column (nx=82), heater (nx=70), multidelay_col (nx=67), amm (nx=60), rsr (nx=46)
  - DAE: ph
  - Production `v45_control` stream slice (seed=871, steps 1..N)
  - Amortized `run_dev_val` + `_save_checkpoint` cost

Compares Baseline (`--env-workers 0`, synchronous build) vs Candidate (`--env-workers 10 --env-prefetch 20`,
zero-SHM BytesIO async prefetcher) on the EXACT SAME tickets and computes the exact feasible `iters`
and matching LR/sigma schedule to finish by a target CST deadline (with 3h reserved for 8-track eval).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from aio.m4.arena import CVCoordinateScaleWrapper, sample_ticket
from aio.m4.core import DirectPolicy, M4Config, model_name, model_size
from aio.m4.rl import roll, shared_update
from aio.m4.train import (
    _EnvPrefetcher,
    _build_env_with_archive,
    _effective_archive_k,
    _parse_int_choices,
    _select_noise_hold,
    effective_batch_micro,
    parse_args,
    run_dev_val,
    save_atomic,
)


def build_flagship_train_argv(
    *,
    iters: int = 12000,
    seed: int = 871,
    r_dim: int = 256,
    mix_profile: str = "v46_hflash100",
    archive_k_choices: str = "0,1,2,4",
    noise_hold_choices: str = "1,2,4",
    env_workers: int = 20,
    env_prefetch: int = 40,
    eval_every: int = 200,
    save_every: int = 100,
) -> list[str]:
    """Single source of truth shared between Gate 3 calibration and production G4 long training (#554).

    Pinning `--r-dim 256` reproduces the exact 60,575,427-parameter flagship (60.6M / 61M label)
    rather than the default `r_dim=128` (59,538,371 params), running on 100% canonical Hflash
    (`v46_hflash100`, pure `ProcessBatch`); short calibration and long training differ ONLY in
    `--env-workers` / `--env-prefetch` and `--iters`.
    """
    return [
        "--size", "large",
        "--r-dim", str(int(r_dim)),
        "--window", "128", "--patch", "8", "--refresh", "8", "--fast", "5", "--deadband", "0.10",
        "--archive", "2", "--archive-k-choices", str(archive_k_choices),
        "--dv-fast-path", "--archive-order", "age_gate", "--cross-loop", "act_hop", "--cv-scale-aug",
        "--rel-cv-encode",
        "--objective-mode", "bounded_lex", "--bounded-bmax", "4.0", "--failure-tier", "4.0",
        "--mix-profile", str(mix_profile), "--shapes", "mixed",
        "--steps", "192", "--groups", "4",
        "--batch", "128", "--micro", "512",
        "--max-batch-16", "96", "--max-micro-16", "192",
        "--max-batch-24", "64", "--max-micro-24", "128",
        "--max-batch-48", "48", "--max-micro-48", "96",
        "--env-workers", str(int(env_workers)),
        "--env-prefetch", str(int(env_prefetch)),
        "--iters", str(int(iters)),
        "--seed", str(int(seed)),
        "--lr", "3e-4", "--lr-min-ratio", "0.17", "--warmup-frac", "0.035",
        "--weight-decay", "0.006", "--clip", "1.0",
        "--sigma", "0.30", "--sigma-end", "0.14",
        "--noise-hold", "1", "--noise-hold-choices", str(noise_hold_choices),
        "--save", str(int(save_every)), "--log", "10",
        "--eval-every", str(int(eval_every)), "--eval-batch", "16", "--eval-steps", "96",
        "--resume",
    ]

CST = timezone(timedelta(hours=8))


def _sync_cuda(gpu: bool) -> None:
    if gpu:
        torch.cuda.synchronize()


def _run_stress_pack(
    net: DirectPolicy,
    opt: torch.optim.Optimizer,
    a: argparse.Namespace,
    cfg: M4Config,
    dev: str,
    amp: bool,
) -> list[dict[str, Any]]:
    """Run fixed worst-case stress tickets: 48x20 (cold & mixed), high-nx ODEs, DAE ph."""
    gpu = dev == "cuda"
    stress_specs = [
        ("linear_48x20_cold", dict(family="hflash_linear", category="hflash_linear", c=48, m=20, regime="hflash_linear_48x20", prior="mixed", history="cold_start", mask_history=False, exclude_families=(), seed=55400001), 0),
        ("linear_48x20_arch2", dict(family="hflash_linear", category="hflash_linear", c=48, m=20, regime="hflash_linear_48x20", prior="mixed", history="mixed", mask_history=False, exclude_families=(), seed=55400002), 2),
        ("linear_48x20_arch4", dict(family="hflash_linear", category="hflash_linear", c=48, m=20, regime="hflash_linear_48x20", prior="mixed", history="mixed", mask_history=False, exclude_families=(), seed=55400008), 4),
        ("mech_column_nx82", dict(family="hflash_mech", category="hflash_mech", plant_name="column", c=5, m=2, regime="hflash_column", prior="full", history="mixed", dv_delay_max=8, seed=55400003), 2),
        ("mech_heater_nx70", dict(family="hflash_mech", category="hflash_mech", plant_name="heater", c=11, m=4, regime="hflash_heater", prior="full", history="mixed", dv_delay_max=8, seed=55400004), 2),
        ("mech_multidelay_nx67", dict(family="hflash_mech", category="hflash_mech", plant_name="multidelay_col", c=5, m=3, regime="hflash_multidelay_col", prior="full", history="cold_start", dv_delay_max=8, seed=55400005), 0),
        ("mech_amm_nx60", dict(family="hflash_mech", category="hflash_mech", plant_name="amm", c=9, m=3, regime="hflash_amm", prior="full", history="mixed", dv_delay_max=8, seed=55400006), 2),
        ("mech_ph_dae", dict(family="hflash_mech", category="hflash_mech", plant_name="ph", c=2, m=2, regime="hflash_ph", prior="full", history="mixed", dv_delay_max=8, seed=55400007), 2),
        ("comp_thermal_ring_4z", dict(family="hflash_comp", category="hflash_comp", comp_family="thermal", topology="ring", z=4, c=12, m=9, regime="hflash_comp_thermal_ring_4z", prior="mixed", history="mixed", dv_delay_max=8, wrong_archive_prob=0.10, seed=55400009), 2),
        ("linear_sparse_header_arch2", dict(family="hflash_linear", category="hflash_linear_sparse_header", c=12, m=5, dv_sens_delay_max=6, family_opts={"sparse_header": True}, regime="hflash_sparse_header_12x5", prior="mixed", history="mixed", archive_regime_shift=True, wrong_archive_prob=0.15, exclude_families=(), seed=55400010), 2),
        ("mech_dc_6z_k4", dict(family="hflash_mech", category="hflash_mech", plant_name="district_cooling_6z", c=23, m=19, regime="hflash_district_cooling_6z", prior="full", history="mixed", dv_delay_max=8, seed=55400011), 4),
        ("mech_amm_k4", dict(family="hflash_mech", category="hflash_mech", plant_name="amm", c=9, m=3, regime="hflash_amm", prior="full", history="mixed", dv_delay_max=8, seed=55400012), 4),
        ("linear_20x8_k4", dict(family="hflash_linear", category="hflash_linear", c=20, m=8, regime="hflash_linear_20x8", prior="mixed", history="mixed", mask_history=False, exclude_families=(), seed=55400013), 4),
        ("comp_util_ring_4z", dict(family="hflash_comp", category="hflash_comp", comp_family="parallel_utility", topology="ring", z=4, c=15, m=9, regime="hflash_comp_parallel_utility_ring_4z", prior="mixed", history="mixed", dv_delay_max=8, wrong_archive_prob=0.10, seed=55400014), 4),
    ]
    rows: list[dict[str, Any]] = []
    for label, desc, ak in stress_specs:
        eff_b, eff_m = effective_batch_micro(a, desc)
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        _sync_cuda(gpu)
        t0 = time.perf_counter()
        env = _build_env_with_archive(cfg, desc, eff_b, int(a.steps), dev, ak)
        if bool(getattr(a, "cv_scale_aug", False)):
            env = CVCoordinateScaleWrapper(
                env,
                seed=int(desc["seed"]) ^ ((len(rows) + 1) * 2654435761),
                scale_min=float(a.cv_scale_aug_min),
                scale_max=float(a.cv_scale_aug_max),
            )
        _sync_cuda(gpu)
        t_build = time.perf_counter() - t0
        t1 = time.perf_counter()
        ep = roll(net, env, int(a.steps), int(a.groups), 554100 + len(rows), 0.28, amp=amp, noise_hold=1, ctx_chunk=eff_m)
        _sync_cuda(gpu)
        t_roll = time.perf_counter() - t1
        t2 = time.perf_counter()
        ft_eff = None if float(a.failure_tier) < 0.0 else float(a.failure_tier)
        vals = shared_update(
            net, ep, opt, amp=amp, clip=1.0, micro=eff_m,
            objective_mode=str(a.objective_mode),
            bounded_bmax=float(a.bounded_bmax),
            failure_tier=ft_eff,
        ).tolist()
        _sync_cuda(gpu)
        t_upd = time.perf_counter() - t2
        peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0
        peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if gpu else 0.0
        rows.append(
            dict(
                label=label,
                eff_batch=eff_b,
                eff_micro=eff_m,
                archive_k=ak,
                build_s=round(t_build, 4),
                roll_s=round(t_roll, 4),
                update_s=round(t_upd, 4),
                total_s=round(t_build + t_roll + t_upd, 4),
                live_steps=int(round(vals[2])),
                replay_err=round(float(vals[5]), 8),
                grad_norm=round(float(vals[4]), 5),
                all_finite=all(math.isfinite(v) for v in vals),
                peak_alloc_gb=round(peak_alloc_gb, 2),
                peak_res_gb=round(peak_res_gb, 2),
            )
        )
        print(
            f"  [stress {len(rows):2d}/{len(stress_specs)}] {label:26s} B={eff_b:3d} M={eff_m:3d} K={ak} "
            f"| build={t_build:5.2f}s roll={t_roll:4.2f}s upd={t_upd:4.2f}s "
            f"| res={peak_res_gb:5.2f}GB err={float(vals[5]):.2e}",
            flush=True,
        )
        del ep, env
    return rows


def _run_slice_mode(
    cfg: M4Config,
    a: argparse.Namespace,
    dev: str,
    amp: bool,
    *,
    n_steps: int,
    env_workers: int,
    env_prefetch: int,
) -> dict[str, Any]:
    """Run identical production `v45_control` ticket slice (steps 1..n_steps) with stage timings."""
    gpu = dev == "cuda"
    torch.manual_seed(int(a.seed))
    net = DirectPolicy(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=float(a.lr), weight_decay=float(a.weight_decay), betas=(0.9, 0.98), fused=gpu)
    archive_k_choices = _parse_int_choices(a.archive_k_choices, min_val=0, name="--archive-k-choices")
    noise_hold_choices = _parse_int_choices(a.noise_hold_choices, min_val=1, name="--noise-hold-choices")

    prefetcher = (
        _EnvPrefetcher(
            a,
            cfg,
            start=0,
            end=n_steps,
            archive_k_choices=archive_k_choices,
            max_workers=env_workers,
            prefetch_count=env_prefetch,
        )
        if env_workers > 0
        else None
    )
    if gpu:
        torch.cuda.reset_peak_memory_stats()

    step_times: list[float] = []
    build_wait_s = 0.0
    roll_s_tot = 0.0
    upd_s_tot = 0.0
    live_tot = 0
    max_replay = 0.0
    failures = 0

    t_wall0 = time.perf_counter()
    try:
        for i in range(1, n_steps + 1):
            desc, noise_id = sample_ticket(int(a.seed), i, int(a.iters), shapes_mode=a.shapes, mix_profile=a.mix_profile)
            eff_b, eff_m = effective_batch_micro(a, desc)
            ak = _effective_archive_k(int(a.seed), i, desc, cfg.archive, archive_k_choices)
            nh = _select_noise_hold(int(a.seed), i, desc, int(a.noise_hold), noise_hold_choices)
            _sync_cuda(gpu)
            ts0 = time.perf_counter()
            if prefetcher is not None:
                env = prefetcher.get(i, desc, eff_b, ak, dev)
            else:
                env = _build_env_with_archive(cfg, desc, eff_b, int(a.steps), dev, ak)
            if bool(getattr(a, "cv_scale_aug", False)):
                env = CVCoordinateScaleWrapper(
                    env,
                    seed=int(desc["seed"]) ^ (i * 2654435761),
                    scale_min=float(a.cv_scale_aug_min),
                    scale_max=float(a.cv_scale_aug_max),
                )
            _sync_cuda(gpu)
            tb = time.perf_counter() - ts0

            ts1 = time.perf_counter()
            ep = roll(net, env, int(a.steps), int(a.groups), int(noise_id), 0.28, amp=amp, noise_hold=nh, ctx_chunk=eff_m)
            _sync_cuda(gpu)
            tr = time.perf_counter() - ts1

            ts2 = time.perf_counter()
            ft_eff = None if float(a.failure_tier) < 0.0 else float(a.failure_tier)
            vals = shared_update(
                net, ep, opt, amp=amp, clip=1.0, micro=eff_m,
                objective_mode=str(a.objective_mode),
                bounded_bmax=float(a.bounded_bmax),
                failure_tier=ft_eff,
            ).tolist()
            _sync_cuda(gpu)
            tu = time.perf_counter() - ts2

            if not all(math.isfinite(v) for v in vals):
                failures += 1
            build_wait_s += tb
            roll_s_tot += tr
            upd_s_tot += tu
            step_times.append(tb + tr + tu)
            live_tot += int(round(vals[2]))
            max_replay = max(max_replay, float(vals[5]))
            del ep, env
    finally:
        if prefetcher is not None:
            prefetcher.close()

    wall_s = time.perf_counter() - t_wall0
    st_sorted = sorted(step_times)
    p95_s = st_sorted[min(len(st_sorted) - 1, int(math.ceil(0.95 * len(st_sorted))) - 1)]
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 1e9 if gpu else 0.0
    return dict(
        env_workers=env_workers,
        env_prefetch=env_prefetch,
        n_steps=n_steps,
        wall_s=round(wall_s, 3),
        s_per_update_raw=round(wall_s / max(1, n_steps), 4),
        build_wait_s_mean=round(build_wait_s / max(1, n_steps), 4),
        roll_s_mean=round(roll_s_tot / max(1, n_steps), 4),
        update_s_mean=round(upd_s_tot / max(1, n_steps), 4),
        p95_step_s=round(p95_s, 4),
        max_step_s=round(max(step_times), 4),
        live_steps_total=live_tot,
        live_steps_per_s=round(live_tot / max(1e-6, wall_s), 1),
        max_replay_err=round(max_replay, 8),
        failures=failures,
        peak_alloc_gb=round(peak_alloc, 2),
        peak_res_gb=round(peak_res, 2),
    )


def select_calibration_winner(
    stress: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    *,
    amp: bool,
    now_cst: datetime,
    deadline_dt: datetime,
    min_full_iters: int = 4000,
    max_iters: int = 12000,
) -> dict[str, Any]:
    """Strictly filter out failing configs and compute honest schedule feasibility without clamping (#554)."""
    replay_thresh = 0.045 if amp else 0.0005
    stress_failures = [
        r["label"]
        for r in stress
        if (not r.get("all_finite", False)) or float(r.get("replay_err", 1.0)) > replay_thresh
    ]
    stress_ok = len(stress_failures) == 0

    disqualified: dict[str, list[str]] = {}
    passing: list[tuple[str, dict[str, Any]]] = []
    for name, c in candidates.items():
        reasons: list[str] = []
        if not stress_ok:
            reasons.append(f"stress_failed:{stress_failures}")
        if int(c.get("failures", 0)) > 0:
            reasons.append(f"non_finite_failures={c['failures']}")
        if float(c.get("max_replay_err", 1.0)) > replay_thresh:
            reasons.append(f"replay_err={c['max_replay_err']}>{replay_thresh}")
        if not math.isfinite(float(c.get("amortized_s_per_update", float("nan")))) or float(c["amortized_s_per_update"]) <= 0.0:
            reasons.append("invalid_amortized_s_per_update")
        if reasons:
            disqualified[name] = reasons
        else:
            passing.append((name, c))

    avail_s = max(0.0, (deadline_dt - now_cst).total_seconds())
    if not passing:
        return dict(
            calibration_passed=False,
            deadline_feasible=False,
            replay_thresh=replay_thresh,
            stress_ok=stress_ok,
            stress_failures=stress_failures,
            disqualified=disqualified,
            winner=None,
            available_train_hours=round(avail_s / 3600.0, 2),
            feasible_iters_90pct=0,
            recommended_iters=None,
            gap_iters=min_full_iters,
            gap_hours=None,
            est_train_hours_at_recommended=None,
            est_finish_cst=None,
        )

    winner_name, winner = min(passing, key=lambda kv: float(kv[1]["amortized_s_per_update"]))
    s_per_upd = float(winner["amortized_s_per_update"])
    feasible_iters = int((avail_s * 0.90) // max(0.01, s_per_upd))
    deadline_feasible = feasible_iters >= int(min_full_iters)
    if deadline_feasible:
        recommended_iters: int | None = min(int(max_iters), (feasible_iters // 500) * 500)
        gap_iters = 0
        gap_hours = 0.0
        est_s = recommended_iters * s_per_upd
        est_hours = round(est_s / 3600.0, 2)
        est_finish = (now_cst + timedelta(seconds=est_s)).isoformat()
    else:
        # Never artificially clamp up to 4000 when deadline cannot be met: explicitly report gap & ETA!
        recommended_iters = None
        gap_iters = int(min_full_iters) - feasible_iters
        needed_s_min = (int(min_full_iters) * s_per_upd) / 0.90
        gap_hours = round(max(0.0, needed_s_min - avail_s) / 3600.0, 2)
        est_hours = round((int(min_full_iters) * s_per_upd) / 3600.0, 2)
        est_finish = (now_cst + timedelta(seconds=int(min_full_iters) * s_per_upd)).isoformat()

    return dict(
        calibration_passed=True,
        deadline_feasible=deadline_feasible,
        replay_thresh=replay_thresh,
        stress_ok=stress_ok,
        stress_failures=stress_failures,
        disqualified=disqualified,
        winner=winner_name,
        winner_amortized_s_per_update=round(s_per_upd, 4),
        available_train_hours=round(avail_s / 3600.0, 2),
        feasible_iters_90pct=feasible_iters,
        recommended_iters=recommended_iters,
        min_full_iters=int(min_full_iters),
        gap_iters=gap_iters,
        gap_hours=gap_hours,
        est_train_hours_at_recommended=est_hours,
        est_finish_cst=est_finish,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Issue #554 Gate 3 live G4 calibration & schedule budgeter")
    ap.add_argument("--slice-steps", type=int, default=30)
    ap.add_argument("--mix-profile", type=str, default="v46_hflash100", help="Flagship mix profile (default: 100% canonical Hflash v46_hflash100).")
    ap.add_argument("--r-dim", type=int, default=256, help="Pinned edge/readout latent width (256 => 60,575,427 params; 128 => 59,538,371).")
    ap.add_argument("--noise-hold-choices", type=str, default="1,2,4", help="Exact --noise-hold-choices shared with long training.")
    ap.add_argument("--cand-workers", type=int, default=20)
    ap.add_argument("--cand-prefetch", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--min-full-iters", type=int, default=4000)
    ap.add_argument("--deadline-cst", type=str, default="2026-12-22T13:00:00+08:00")
    ap.add_argument("--out", type=str, default="calibrate_m45_g4.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = dev == "cuda"
    amp = bool(gpu and torch.cuda.is_bf16_supported())

    base_argv = build_flagship_train_argv(
        iters=12000,
        seed=871,
        r_dim=int(args.r_dim),
        mix_profile=str(args.mix_profile),
        archive_k_choices="0,1,2,4",
        noise_hold_choices=str(args.noise_hold_choices),
        env_workers=int(args.cand_workers),
        env_prefetch=int(args.cand_prefetch),
        eval_every=int(args.eval_every),
        save_every=int(args.save_every),
    )
    train_a = parse_args(base_argv)
    r_dim_eff = None if int(train_a.r_dim) == 0 else int(train_a.r_dim)
    _cfg_has_rce = "rel_cv_encode" in inspect.signature(M4Config).parameters
    _rce_kw: dict[str, Any] = (
        dict(rel_cv_encode=bool(getattr(train_a, "rel_cv_encode", False)))
        if (_cfg_has_rce or bool(getattr(train_a, "rel_cv_encode", False)))
        else {}
    )
    cfg = M4Config(
        size=train_a.size,
        window=train_a.window,
        patch=train_a.patch,
        refresh=train_a.refresh,
        fast=train_a.fast,
        deadband=train_a.deadband,
        archive=train_a.archive,
        r_dim=r_dim_eff,
        grad_ckpt=bool(train_a.grad_ckpt),
        dv_fast_path=bool(train_a.dv_fast_path),
        archive_order=str(train_a.archive_order),
        cross_loop=str(train_a.cross_loop),
        work_order_input=bool(train_a.work_order_input),
        bound_active_input=bool(train_a.bound_active_input),
        **_rce_kw,
    )
    print(f"[calibrate] {model_name(cfg)} ({model_size(cfg):,} params, r_dim={cfg.effective_r}, nh={train_a.noise_hold_choices}) on {dev} (amp={amp})", flush=True)

    torch.manual_seed(871)
    net_s = DirectPolicy(cfg).to(dev)
    opt_s = torch.optim.AdamW(net_s.parameters(), lr=3e-4, weight_decay=0.006, betas=(0.9, 0.98), fused=gpu)
    print("[calibrate] 1/4 Running worst-case stress pack (48x20, high-nx ODEs, DAE ph)...", flush=True)
    stress = _run_stress_pack(net_s, opt_s, train_a, cfg, dev, amp)

    print("[calibrate] 2/4 Measuring dev-val & checkpoint save overhead...", flush=True)
    cal_ref_cache: dict[Any, dict[str, Any]] = {}
    # Warm ref_cache first so timed eval_s reflects steady-state cached-baseline eval cost (not 2x cold-cache cost).
    _ = run_dev_val(net_s, cfg, dev=dev, eval_batch=16, eval_steps=96, amp=amp, ref_cache=cal_ref_cache)
    _sync_cuda(gpu)
    t_ev0 = time.perf_counter()
    dev_res = run_dev_val(net_s, cfg, dev=dev, eval_batch=16, eval_steps=96, amp=amp, ref_cache=cal_ref_cache)
    _sync_cuda(gpu)
    dev_val_s = time.perf_counter() - t_ev0
    t_sv0 = time.perf_counter()
    tmp_ck = Path("/tmp/_cal_ckpt.pt")
    save_atomic(tmp_ck, dict(policy={k: v.detach().cpu() for k, v in net_s.state_dict().items()}, opt=opt_s.state_dict()))
    save_s = time.perf_counter() - t_sv0
    tmp_ck.unlink(missing_ok=True)
    del net_s, opt_s
    if gpu:
        torch.cuda.empty_cache()

    print(f"[calibrate] 3/4 Running Baseline sync (env_workers=0) over {args.slice_steps} production steps...", flush=True)
    base = _run_slice_mode(cfg, train_a, dev, amp, n_steps=args.slice_steps, env_workers=0, env_prefetch=1)

    print(f"[calibrate] 4/4 Running Candidate BytesIO async (env_workers={args.cand_workers}, prefetch={args.cand_prefetch})...", flush=True)
    cand = _run_slice_mode(cfg, train_a, dev, amp, n_steps=args.slice_steps, env_workers=args.cand_workers, env_prefetch=args.cand_prefetch)

    eval_amort = dev_val_s / max(1, int(args.eval_every))
    save_amort = save_s / max(1, int(args.save_every))
    base["amortized_s_per_update"] = round(base["s_per_update_raw"] + eval_amort + save_amort, 4)
    cand["amortized_s_per_update"] = round(cand["s_per_update_raw"] + eval_amort + save_amort, 4)

    now_cst = datetime.now(CST)
    deadline_dt = datetime.fromisoformat(args.deadline_cst).astimezone(CST)
    decision = select_calibration_winner(
        stress,
        {"baseline_sync": base, "candidate_bytesio_prefetch": cand},
        amp=amp,
        now_cst=now_cst,
        deadline_dt=deadline_dt,
        min_full_iters=int(args.min_full_iters),
    )

    report = dict(
        timestamp_cst=now_cst.isoformat(),
        model_name=model_name(cfg),
        params=model_size(cfg),
        effective_r=cfg.effective_r,
        noise_hold_choices=str(train_a.noise_hold_choices),
        archive_k_choices=str(train_a.archive_k_choices),
        cv_scale_aug=bool(train_a.cv_scale_aug),
        device=dev,
        gpu_name=torch.cuda.get_device_name(0) if gpu else "cpu",
        stress_pack=stress,
        dev_val_s=round(dev_val_s, 3),
        save_ckpt_s=round(save_s, 3),
        eval_amort_s=round(eval_amort, 4),
        save_amort_s=round(save_amort, 4),
        baseline_sync=base,
        candidate_bytesio_prefetch=cand,
        speedup_vs_baseline=round(base["amortized_s_per_update"] / max(1e-6, cand["amortized_s_per_update"]), 3),
        deadline_train_end_cst=deadline_dt.isoformat(),
        launch_argv_template=build_flagship_train_argv(
            iters=int(decision["recommended_iters"] or args.min_full_iters),
            seed=871,
            r_dim=int(args.r_dim),
            mix_profile=str(args.mix_profile),
            archive_k_choices="0,1,2,4",
            noise_hold_choices=str(args.noise_hold_choices),
            env_workers=(int(args.cand_workers) if decision.get("winner") == "candidate_bytesio_prefetch" else 0),
            env_prefetch=(int(args.cand_prefetch) if decision.get("winner") == "candidate_bytesio_prefetch" else 1),
            eval_every=int(args.eval_every),
            save_every=int(args.save_every),
        ),
        **decision,
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if (decision["calibration_passed"] and decision["deadline_feasible"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
