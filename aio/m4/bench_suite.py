"""Unified AIO M.4 evaluation, gradient-parity, GPU profiling, and Hflash benchmark CLI.

Usage:
    python -m aio.m4.bench_suite compare-update [--actor CKPT] [--device cpu|cuda] [--bf16]
    python -m aio.m4.bench_suite profile --out prof.json [--device cuda] [--shared]
    python -m aio.m4.bench_suite eval --actor CKPT --out eval_dir [--b 48] [--steps 96]
    python -m aio.m4.bench_suite eval-hflash --actor CKPT [--suites synth-12x5,mech-heldout] [--refs-dir DIR]
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

from aio.m4.arena import (
    M4_DEV_SEED_BASE,
    M4_EVAL_SEED_BASE,
    Field,
    HeaderBufferNetwork,
    ThermalNetwork,
)
from aio.m4.core import (
    SIZES,
    DirectPolicy,
    M4Config,
    decode,
    fast_inputs,
    load_m4_actor,
    model_name,
    model_size,
)
from aio.m4.eval_envs import (
    DEV_CASE_MAP,
    EVAL_CASES,
    BumplessPI,
    EvalCase,
    PairRig,
    hold_policy,
    make_eval_env,
    tune_pi,
)
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.rl import digest, roll, segment, shared_update, update
from aio.m4.train import device_info, write_text_atomic


# ===========================================================================
# Shared helpers: shape parsing & bootstrap statistics
# ===========================================================================
def _build_shape_env(
    cfg: M4Config,
    shape: str,
    b: int,
    steps: int,
    seed: int,
    device: str,
    *,
    regime: str = "cascade",
    prior: str = "mixed",
    history: str = "random",
) -> Field | ThermalNetwork | HeaderBufferNetwork:
    """Build an environment from a shape tag (`12x5`, `thermal_4z`, `thermal:5`, `header_4z`, etc.)."""
    s = shape.strip().lower()
    if s.startswith("thermal_") or s.startswith("thermal:"):
        z_tok = s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1]
        z = int(z_tok.rstrip("z"))
        return ThermalNetwork(
            cfg, b=b, z=z, seed=seed, device=device, steps=steps, topology="line", mode="mixed", prior=prior, stress=True
        )
    if s.startswith("header_") or s.startswith("header:"):
        z_tok = s.split("_", 1)[1] if "_" in s else s.split(":", 1)[1]
        z = int(z_tok.rstrip("z"))
        return HeaderBufferNetwork(
            cfg, b=b, z=z, seed=seed, device=device, steps=steps, topology="line", mode="mixed", prior=prior, stress=True
        )
    if "x" in s:
        c_str, m_str = s.split("x", 1)
        return Field(
            cfg, b=b, c=int(c_str), m=int(m_str), seed=seed, device=device, regime=regime, steps=steps, prior=prior, history=history
        )
    raise ValueError(f"Unrecognized shape specification: {shape!r}")


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 4000, seed: int = 6328) -> list[float]:
    """Paired 95% bootstrap confidence interval over episode-level differences."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 7), round(float(hi), 7)]


def tail10_mean(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return 0.0
    k = max(1, math.ceil(len(x) * 0.10))
    return round(float(np.sort(x)[-k:].mean()), 7)


# ===========================================================================
# 1. Subcommand: compare-update (FP32 & BF16 exact gradient parity audit)
# ===========================================================================
def _parity_trial(
    net: DirectPolicy,
    ep: dict[str, Any],
    fn: Any,
    micro: int,
    amp: bool,
    dev: str,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    obj = copy.deepcopy(net)
    opt = torch.optim.AdamW(obj.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.006, fused=(dev == "cuda"))

    def sync() -> None:
        if dev == "cuda":
            torch.cuda.synchronize()

    sync()
    t0 = time.perf_counter()
    res = fn(obj, ep, opt, micro=micro, amp=amp, clip=1e10)
    sync()
    dt = time.perf_counter() - t0
    grad = torch.cat(
        [p.grad.detach().float().flatten() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).flatten() for p in obj.parameters()]
    )
    theta = torch.cat([p.detach().float().flatten() for p in obj.parameters()])
    return dt, grad, theta, res


def run_compare_update(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")
    if a.bf16 and (dev != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires CUDA with BF16 support")

    if a.actor:
        net = load_m4_actor(a.actor, device=dev)
    else:
        torch.manual_seed(int(a.seed))
        cfg = M4Config(
            size=a.size,
            window=a.window,
            patch=a.patch,
            refresh=a.refresh,
            fast=a.fast,
            deadband=a.deadband,
            archive=a.archive,
        )
        net = DirectPolicy(cfg).to(dev).eval()

    comparison: dict[str, Any] = {}
    for entry in a.cases.split(","):
        shape, b_str, micro_str = entry.strip().split(":")
        b, micro = int(b_str), int(micro_str)
        rows = []
        microdiff = 0.0
        for rep in range(1 + int(a.reps)):
            env = _build_shape_env(net.cfg, shape, b, int(a.steps), 682900 + rep, dev, regime="cascade", prior="mixed", history="random")
            ep = roll(net, env, int(a.steps), int(a.groups), 3921 + rep, 0.22, amp=a.bf16, noise_hold=int(a.noise_hold))
            pair_out = {}
            order = (0, 1) if rep % 2 else (1, 0)
            for idx in order:
                pair_out[idx] = _parity_trial(net, ep, (update, shared_update)[idx], micro, a.bf16, dev)
            t0, g0, s0, r0 = pair_out[0]
            t1, g1, s1, r1 = pair_out[1]

            def rel_diff(x: torch.Tensor, y: torch.Tensor) -> float:
                return float((x - y).norm() / x.norm().clamp_min(1e-12))

            rec = dict(
                seed=rep,
                ordinary_s=round(t0, 6),
                shared_s=round(t1, 6),
                relative_grad=rel_diff(g0, g1),
                max_param_delta=float((s0 - s1).abs().max().item()),
                relative_param=rel_diff(s0, s1),
                max_replay=float(torch.maximum(r0[-1], r1[-1]).item()),
                grad_norm=float(g0.norm().item()),
            )
            if rep == 0:
                _, g_sub, _, _ = _parity_trial(net, ep, shared_update, max(1, micro // 4), a.bf16, dev)
                microdiff = rel_diff(g1, g_sub)
            else:
                rows.append(rec)
            del ep, env

        comparison[shape] = dict(
            batch=b,
            groups=int(a.groups),
            steps=int(a.steps),
            micro=micro,
            noise_hold=int(a.noise_hold),
            speed_ratio=round(statistics.median(z["ordinary_s"] / max(z["shared_s"], 1e-12) for z in rows), 4) if rows else 1.0,
            max_relative_gradient=max(z["relative_grad"] for z in rows) if rows else 0.0,
            micro_relative=microdiff,
            max_parameter_difference=max(z["max_param_delta"] for z in rows) if rows else 0.0,
            max_replay=max(z["max_replay"] for z in rows) if rows else 0.0,
            raw=rows,
        )
        print(shape, {k: v for k, v in comparison[shape].items() if k != "raw"}, flush=True)

    payload = dict(
        hw=device_info(dev),
        model_name=model_name(net.cfg),
        params=model_size(net.cfg),
        config=net.cfg.to_dict(),
        amp=bool(a.bf16),
        comparison=comparison,
    )
    if a.out:
        write_text_atomic(Path(a.out), json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


# ===========================================================================
# 2. Subcommand: profile (GPU/CPU throughput & memory sweep across shapes)
# ===========================================================================
def _profile_single(a: argparse.Namespace, shape: str, b: int, micro: int, dev: str) -> dict[str, Any]:
    cfg = M4Config(
        size=a.size,
        window=a.window,
        patch=a.patch,
        refresh=a.refresh,
        fast=a.fast,
        deadband=a.deadband,
        archive=a.archive,
    )
    gpu = dev == "cuda"
    amp = bool(gpu and (not a.fp32) and torch.cuda.is_bf16_supported())
    torch.manual_seed(271828)
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    net = DirectPolicy(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-4, weight_decay=0.006, betas=(0.9, 0.98), fused=gpu)
    use_shared = bool(a.shared and cfg.archive > 0)
    target = segment if use_shared else net
    replay = torch.compile(target, dynamic=False) if a.compile else target
    step_fn = shared_update if use_shared else update

    def mark() -> Any:
        if gpu:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def elapsed(x: Any, y: Any) -> float:
        return x.elapsed_time(y) * 0.001 if gpu else float(y - x)

    if gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    results = []
    for it in range(int(a.warmup) + int(a.timed)):
        wall = time.perf_counter()
        x = mark()
        env = _build_shape_env(cfg, shape, b, int(a.steps), 170900 + it, dev, regime=a.regime, prior=a.prior, history="random")
        y = mark()
        ep = roll(net, env, int(a.steps), int(a.groups), 393401 + it, 0.22, amp=amp, noise_hold=int(a.noise_hold))
        z = mark()
        ok = (ep["ok"].amax(-1) > 0).sum()
        s = step_fn(net, ep, opt, amp=amp, micro=micro, model_fn=replay)
        u = mark()
        if gpu:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - wall
        results.append(
            dict(
                elapsed_s=round(wall_s, 6),
                prefix_s=round(elapsed(x, y), 6),
                act_sim_s=round(elapsed(y, z), 6),
                backward_update_s=round(elapsed(z, u), 6),
                live=int(round(float(s[2].item()))),
                writable_ticks=int(ok.item()),
                J=round(float(s[0].item()), 6),
                trips=int(round(float(s[1].item()) * b * int(a.groups))),
                replay_error=float(s[-1].item()),
            )
        )
        del ep, env

    total = time.perf_counter() - t0
    tail = results[int(a.warmup) :]
    seconds = max(sum(r["elapsed_s"] for r in tail), 1e-12)
    live = sum(r["live"] for r in tail)
    effective = sum(r["writable_ticks"] for r in tail)
    physical = b * int(a.timed)
    out: dict[str, Any] = dict(
        status="ok",
        shape=shape,
        batch=b,
        micro=micro,
        bf16=amp,
        shared=use_shared,
        model_name=model_name(cfg),
        params=model_size(cfg),
        cold_s=round(results[0]["elapsed_s"], 5),
        all_s=round(total, 5),
        hot_s=round(seconds, 5),
        hot_live_per_s=round(live / seconds, 2),
        hot_writable_per_s=round(effective / seconds, 2),
        base_units_per_s=round(physical / seconds, 3),
        siblings=int(a.groups),
        full_run_live_per_s=round(sum(r["live"] for r in results) / max(total, 1e-12), 2),
        hot_trips=sum(r["trips"] for r in tail),
        max_replay=max(r["replay_error"] for r in results),
        sections_s={
            k: round(statistics.mean(r[k] for r in tail), 6)
            for k in ("prefix_s", "act_sim_s", "backward_update_s")
        },
        peak_alloc_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 4) if gpu else None,
        peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 4) if gpu else None,
        raw=results,
    )
    if a.cu_per_hour and effective > 0:
        out["hot_est_cu_per_million_writable"] = round(1e6 * seconds * float(a.cu_per_hour) / (3600.0 * effective), 5)
    return out


def run_profile(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")
    if min(a.timed, a.warmup, a.steps, a.refresh) < 1 or a.groups < 2 or a.steps % a.refresh != 0:
        raise ValueError("Invalid steps/refresh/groups/warmup/timed parameters")
    out_path = Path(a.out) if a.out else None
    if out_path is not None and out_path.exists() and not a.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite or choose a new --out")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    hardware = device_info(dev)
    hardware["cpus"] = os.cpu_count()
    if out_path is not None:
        hardware["free_disk_GiB"] = round(shutil.disk_usage(out_path.parent).free / 2**30, 3)
    try:
        import triton

        hardware["triton"] = str(triton.__version__)
    except ImportError:
        hardware["triton"] = None

    report: dict[str, Any] = dict(
        hw=hardware,
        config={k: v for k, v in vars(a).items() if k not in ("out", "command")},
        rows=[],
    )
    print(json.dumps(hardware, allow_nan=False), flush=True)

    for item in a.cases.split(","):
        shape, b_str, micro_str = item.strip().split(":")
        b, micro = int(b_str), int(micro_str)
        if min(b, micro) < 1:
            raise ValueError(f"Invalid case spec: {item!r}")
        try:
            row = _profile_single(a, shape, b, micro, dev)
        except torch.cuda.OutOfMemoryError:
            row = dict(status="oom", shape=shape, batch=b, micro=micro)
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        report["rows"].append(row)
        print({k: v for k, v in row.items() if k != "raw"}, flush=True)
        if out_path is not None:
            write_text_atomic(out_path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


# ===========================================================================
# 3. Subcommand: eval (Full 6-pillar M.4 benchmark + PairRig + step latency)
# ===========================================================================
@torch.inference_mode()
def _measure_step_latency(net: DirectPolicy, shapes: Sequence[tuple[int, int]], ticks: int = 64) -> dict[str, Any]:
    """Measure single-unit online step latency (`archive`, `refresh`, `readout`) on CPU."""
    cpu_net = copy.deepcopy(net).to("cpu").eval()
    cfg = cpu_net.cfg
    w = cfg.window
    out: dict[str, Any] = {}
    for c, m in shapes:
        env = Field(cfg, b=1, c=c, m=m, seed=M4_EVAL_SEED_BASE + 99900 + c * 31 + m, device="cpu", regime="shift", steps=ticks, prior="mixed")
        ep = roll(cpu_net, env, ticks, 1, 661, 0.0)
        t_arc0 = time.perf_counter()
        old = cpu_net.archive_edges(ep["archive"], env.dt, env.prior) if ep["archive"] is not None else None
        arc_ms = (time.perf_counter() - t_arc0) * 1e3
        tape = ep["tape"]
        refresh_ms: list[float] = []
        readout_ms: list[float] = []
        ctx = None
        for k in range(ticks):
            t0 = time.perf_counter()
            if k % cfg.refresh == 0:
                ctx = cpu_net.context(tape[:, k : k + w + 1], env.dt, env.prior, old)
            fast = fast_inputs(tape[:, k + w - cfg.fast : k + w + 1], env.spec, c)
            _ = decode(cpu_net.act(ctx, fast[:, None])[:, 0], cfg.deadband)
            dt_ms = (time.perf_counter() - t0) * 1e3
            (refresh_ms if k % cfg.refresh == 0 else readout_ms).append(dt_ms)
        out[f"{c}x{m}"] = dict(
            archive_ms=round(arc_ms, 4),
            refresh_p50_ms=round(float(np.quantile(refresh_ms, 0.50)), 4) if refresh_ms else 0.0,
            refresh_p95_ms=round(float(np.quantile(refresh_ms, 0.95)), 4) if refresh_ms else 0.0,
            readout_p50_ms=round(float(np.quantile(readout_ms, 0.50)), 4) if readout_ms else 0.0,
            readout_p95_ms=round(float(np.quantile(readout_ms, 0.95)), 4) if readout_ms else 0.0,
        )
    return out


@torch.no_grad()
def run_eval(a: argparse.Namespace) -> dict[str, Any]:
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    net = load_m4_actor(a.actor, device=dev)
    cfg = net.cfg
    amp = bool(dev == "cuda" and (not a.fp32) and torch.cuda.is_bf16_supported())
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in a.only.split(",") if x.strip()} if a.only else None

    bench_summary: dict[str, Any] = {}
    paired_summary: dict[str, Any] = {}
    unit_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    pillar_actor_j: dict[str, list[float]] = {}
    pillar_actor_trip: dict[str, list[float]] = {}

    for case in EVAL_CASES:
        if only_set is not None and case.name not in only_set:
            continue

        if case.family == "pair":
            if case.where == "archive" and cfg.archive == 0:
                paired_summary[case.name] = dict(status="skipped_no_archive")
                continue
            max_lag = 4 if case.task == "sign" else max(case.lag_pair)
            min_w = max_lag + 6 + cfg.fast + 4
            if cfg.window < min_w:
                paired_summary[case.name] = dict(status=f"skipped_window_lt_{min_w}")
                continue

            n_pairs = max(2, int(a.pair_n))
            p_steps = int(a.pair_steps)
            views_data: dict[str, np.ndarray] = {}
            entry: dict[str, Any] = dict(
                pillar=case.pillar,
                task=case.task,
                where=case.where,
                lag_pair=list(case.lag_pair),
                seed=case.seed,
                n_pairs=n_pairs,
                steps=p_steps,
                views={},
            )
            for view in ("right", "wrong", "flat", "told"):
                env = PairRig(
                    cfg,
                    n=n_pairs,
                    steps=p_steps,
                    seed=case.seed,
                    task=case.task,
                    where=case.where,
                    view=view,
                    device=dev,
                    lag_pair=case.lag_pair,
                )
                ep = roll(net, env, p_steps, 1, case.seed + 1, 0.0, amp=amp)
                d = digest(ep)
                action0 = ep["cmd"][:, 0, 0]
                correct = (action0 * env.target[:, 0] * env.sign) > 0
                j_pair = d["J"].view(n_pairs, 2).mean(dim=1).numpy()
                views_data[view] = j_pair
                entry["views"][view] = dict(
                    J=round(float(j_pair.mean()), 7),
                    tail10=tail10_mean(j_pair),
                    right_direction=round(float(correct.float().mean().item()), 6),
                    zero=round(float((action0 == 0).float().mean().item()), 6),
                    travel=round(float(d["travel"].mean().item()), 6),
                )
                for idx_u in range(2 * n_pairs):
                    paired_rows.append(
                        dict(
                            case=case.name,
                            task=case.task,
                            where=case.where,
                            view=view,
                            pair=idx_u // 2,
                            lag=int(env.lag[idx_u].item()),
                            gain=round(float(env.gain[idx_u].item()), 6),
                            action0=round(float(action0[idx_u].item()), 6),
                            right_direction=int(correct[idx_u].item()),
                            J=round(float(d["J"][idx_u].item()), 8),
                        )
                    )
                del ep, env

            for comp in ("wrong", "flat"):
                diff = views_data["right"] - views_data[comp]
                entry[f"J_right_minus_{comp}"] = dict(
                    delta=round(float(diff.mean()), 7),
                    ci95=bootstrap_ci(diff),
                    wins=int((diff < 0).sum()),
                    ties=int((diff == 0).sum()),
                )
            paired_summary[case.name] = entry
            pillar_actor_j.setdefault(case.pillar, []).append(entry["views"]["right"]["J"])
            print(
                f"[pair] {case.name:22s} right={entry['views']['right']['J']:.5f} "
                f"flat={entry['views']['flat']['J']:.5f} wrong={entry['views']['wrong']['J']:.5f} "
                f"dir={entry['views']['right']['right_direction']:.3f}",
                flush=True,
            )
            continue

        # Standard closed-loop EvalCase (Field / ThermalNetwork / HeaderBufferNetwork / IndependentTanks)
        b_case = int(a.b)
        if case.c + case.m >= 50:
            b_case = min(b_case, int(a.b_large))
        steps_case = int(a.steps)

        pi_params: Optional[tuple[float, float]] = None
        if case.prior != "none" and not a.skip_pi:
            # Tune PI STRICTLY on the matching DEV seed (never M4_EVAL_SEED_BASE!)
            dev_seed = DEV_CASE_MAP[case.name].seed if case.name in DEV_CASE_MAP else (M4_DEV_SEED_BASE + 77777)
            pi_b = min(b_case, int(a.pi_dev_b))
            pi_params = tune_pi(cfg, case, steps=steps_case, dev_seed=dev_seed, b=pi_b, device=dev, expanded=a.expanded_pi)

        methods = ["hold", "actor", "empty", "swap"]
        if pi_params is not None:
            methods.append("pi")

        summ: dict[str, Any] = dict(
            pillar=case.pillar,
            family=case.family,
            dims=[case.c, case.m],
            seed=case.seed,
            b=b_case,
            steps=steps_case,
            pi=list(pi_params) if pi_params is not None else None,
            methods={},
        )
        runs: dict[str, dict[str, np.ndarray]] = {}
        for mname_eval in methods:
            env = make_eval_env(cfg, case, b=b_case, steps=steps_case, seed=case.seed, device=dev)
            if mname_eval == "hold":
                baseline = hold_policy
                hist_mode = "truth"
            elif mname_eval == "pi":
                assert pi_params is not None
                baseline = BumplessPI(*pi_params)
                hist_mode = "truth"
            else:
                baseline = None
                hist_mode = mname_eval if mname_eval in ("empty", "swap") else "truth"
            ep = roll(net, env, steps_case, 1, 923, 0.0, amp=(amp and baseline is None), baseline=baseline, history=hist_mode)
            d_np = {k: v.numpy() for k, v in digest(ep).items()}
            runs[mname_eval] = d_np
            stats = {k: round(float(val.mean()), 7) for k, val in d_np.items()}
            stats["tail10"] = tail10_mean(d_np["J"])
            stats["in_band_pct"] = round(float(d_np["in_band"].mean() * 100.0), 3)
            summ["methods"][mname_eval] = stats
            for u_idx in range(b_case):
                unit_rows.append(
                    dict(
                        case=case.name,
                        pillar=case.pillar,
                        unit=u_idx,
                        method=mname_eval,
                        seed=case.seed,
                        **{k: round(float(val[u_idx]), 9) for k, val in d_np.items()},
                    )
                )
            del ep, env

        for comp in methods:
            if comp == "actor":
                continue
            gap = runs["actor"]["J"] - runs[comp]["J"]
            summ[f"vs_{comp}"] = dict(
                delta=round(float(gap.mean()), 7),
                ci95=bootstrap_ci(gap),
                wins=int((gap < 0).sum()),
                ties=int((gap == 0).sum()),
            )
        bench_summary[case.name] = summ
        pillar_actor_j.setdefault(case.pillar, []).append(summ["methods"]["actor"]["J"])
        pillar_actor_trip.setdefault(case.pillar, []).append(summ["methods"]["actor"]["trip"])
        print(
            f"[{case.pillar:10s}] {case.name:24s} "
            + " ".join(f"{m}={runs[m]['J'].mean():.4g}(t{runs[m]['trip'].mean():.2f})" for m in methods),
            flush=True,
        )

    latency = {}
    if not a.skip_latency:
        lat_shapes = [tuple(int(x) for x in s.split("x")) for s in a.latency_shapes.split(",") if s.strip()]
        latency = _measure_step_latency(net, lat_shapes, ticks=min(int(a.steps), 64))

    pillars = {
        p_name: dict(
            n_cases=len(vals),
            mean_J=round(float(sum(vals) / max(1, len(vals))), 6),
            mean_trip=round(
                float(sum(pillar_actor_trip.get(p_name, [0.0])) / max(1, len(pillar_actor_trip.get(p_name, [0.0])))), 6
            ),
        )
        for p_name, vals in pillar_actor_j.items()
    }

    full_report = dict(
        model_name=model_name(cfg),
        params=model_size(cfg),
        config=cfg.to_dict(),
        actor=str(a.actor),
        pillars=pillars,
        latency_cpu_ms=latency,
        bench=bench_summary,
        paired=paired_summary,
    )
    write_text_atomic(dst / "bench.json", json.dumps(full_report, indent=2, allow_nan=False) + "\n")
    write_text_atomic(dst / "paired.json", json.dumps(paired_summary, indent=2, allow_nan=False) + "\n")
    if unit_rows:
        with (dst / "units.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(unit_rows[0].keys()))
            w.writeheader()
            w.writerows(unit_rows)
    if paired_rows:
        with (dst / "paired.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()))
            w.writeheader()
            w.writerows(paired_rows)
    return full_report


# ===========================================================================
# 4. Subcommand: eval-hflash (Apples-to-apples AIOGym Bench comparison)
# ===========================================================================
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


@torch.no_grad()
def run_eval_hflash(a: argparse.Namespace) -> dict[str, Any]:
    from aio.frozen_eval import (
        format_bench_summary_line,
        load_eval_track_detailed,
        summarize_bench_eval,
        summarize_raw_track_result,
    )
    from hflash.bench.runner import PublicRunner
    from hflash.bench.scale import FrozenScale
    from hflash.bench.suites import build_suite_batches, get_suite
    from hflash.control.oracle import compute_frozen_oracle_anchor

    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("CUDA requested but unavailable")

    ctl = AIOM4PublicController.from_checkpoint(
        a.actor,
        device=dev,
        stay=True,
        use_archive_after_warmup=bool(a.use_archive_after_warmup),
    )
    mname = model_name(ctl.cfg)
    suite_names = [s.strip() for s in a.suites.split(",") if s.strip()]
    results: dict[str, Any] = {}
    eval_tuples: list[tuple[str, int, str]] = []

    if a.refs_dir:
        refs_dir = Path(a.refs_dir)
        cached_batches: dict[str, Any] = {}
        for sname in suite_names:
            spec = get_suite(sname)
            base_suite = "synth-12x5" if sname == "unpaired-12x5" else sname
            def_n, def_ref = _FROZEN_HFLASH_DEFAULTS.get(sname, (spec.n_units, f"{base_suite}_n{spec.n_units}_w1_s720.refs.json"))
            n_units = int(a.n) if a.n is not None else def_n
            steps = int(a.steps) if a.steps is not None else spec.steps_per_window
            cand_refs = [
                f"{base_suite}_n{n_units}_w1_s{steps}.refs.json",
                def_ref,
                f"{base_suite}_n{n_units}_w1.json",
                f"{base_suite}.refs.json",
                f"{base_suite}.json",
            ]
            ref_file = next((rf for rf in cand_refs if (refs_dir / rf).is_file()), cand_refs[0])
            eval_tuples.append((sname, n_units, ref_file))
            tr = load_eval_track_detailed(refs_dir, sname, n_units, ref_file, steps, cached_batches)
            if not tr.runnable or tr.batches is None:
                results[sname] = dict(status="unreadable", reason=tr.reason)
                continue
            run_batches = tr.batches if (sname.startswith("mech-") or dev == "cpu") else [b.to(dev) for b in tr.batches]
            runner = PublicRunner(units=a.units, unpaired=spec.unpaired)
            t0 = time.perf_counter()
            res = runner.run(run_batches, ctl, steps=steps)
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
                    meta=dict(actor=str(a.actor), elapsed_s=round(dt_s, 3), mean_tv=round(res.mean_tv, 4)),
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
                    in_spec_pct=round(float(res.in_spec_pct), 2),
                    action_tv=round(float(res.mean_tv), 4),
                    elapsed_s=round(dt_s, 3),
                    scorecard=card,
                )
            else:
                raw_sum = summarize_raw_track_result(res, tr)
                raw_sum["elapsed_s"] = round(dt_s, 3)
                results[sname] = raw_sum
        summary = summarize_bench_eval(results, eval_tuples, is_partial_suite_subset=False)
        print(f"[eval-hflash] {mname} | {format_bench_summary_line(results)}", flush=True)
    else:
        for sname in suite_names:
            spec = get_suite(sname)
            n_units = int(a.n) if a.n is not None else min(spec.n_units, 16)
            n_windows = int(a.windows) if a.windows is not None else 1
            steps = int(a.steps) if a.steps is not None else spec.steps_per_window
            sim_dev = "cpu" if sname.startswith("mech-") else dev
            batches = build_suite_batches(
                sname,
                n_units=n_units,
                n_windows=n_windows,
                seed=a.seed,
                device=sim_dev,
            )
            runner = PublicRunner(units=a.units, unpaired=spec.unpaired)
            t0 = time.perf_counter()
            res = runner.run(batches, ctl, steps=steps)
            dt_s = time.perf_counter() - t0
            entry: dict[str, Any] = dict(
                status="raw",
                suite=sname,
                n_units=n_units,
                n_windows=n_windows,
                steps=steps,
                loss=round(float(res.unit_losses.mean().item()), 4),
                safe=round(float(res.safe_pct), 2),
                in_spec_pct=round(float(res.in_spec_pct), 2),
                action_tv=round(float(res.mean_tv), 4),
                elapsed_s=round(dt_s, 3),
            )
            if a.with_anchors:
                refs = compute_frozen_oracle_anchor(batches, steps=steps, suite_name=sname, include_hold=True)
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
            print(
                f"[eval-hflash] {sname:16s} loss={entry['loss']:.3f} safe={entry['safe']:.1f}% "
                f"in_spec={entry['in_spec_pct']:.1f}% tv={entry['action_tv']:.4f}"
                + (f" score={entry['score']:+.1f}" if "score" in entry else "")
                + f" ({dt_s:.2f}s)",
                flush=True,
            )
        summary = dict(
            suites=suite_names,
            mean_loss=round(float(np.mean([v["loss"] for v in results.values()])), 4) if results else None,
            mean_safe=round(float(np.mean([v["safe"] for v in results.values()])), 2) if results else None,
        )

    payload = dict(
        model_name=mname,
        params=model_size(ctl.cfg),
        config=ctl.cfg.to_dict(),
        actor=str(a.actor),
        units=a.units,
        summary=summary,
        tracks=results,
    )
    if a.out:
        write_text_atomic(Path(a.out), json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


# ===========================================================================
# CLI parser
# ===========================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m aio.m4.bench_suite",
        description="Unified AIO M.4 parity, GPU profiling, 6-pillar eval, and Hflash benchmark CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # 1) compare-update
    p_cmp = sub.add_parser("compare-update", help="Verify exact gradient parity between update and shared_update.")
    p_cmp.add_argument("--actor", default="", help="Optional M.4 checkpoint path; if omitted, uses fresh init.")
    p_cmp.add_argument("--size", choices=list(SIZES), default="tiny")
    p_cmp.add_argument("--window", type=int, default=64)
    p_cmp.add_argument("--patch", type=int, default=8)
    p_cmp.add_argument("--refresh", type=int, default=8)
    p_cmp.add_argument("--fast", type=int, default=5)
    p_cmp.add_argument("--deadband", type=float, default=0.10)
    p_cmp.add_argument("--archive", type=int, default=1)
    p_cmp.add_argument("--seed", type=int, default=81)
    p_cmp.add_argument("--steps", type=int, default=32)
    p_cmp.add_argument("--groups", type=int, default=3)
    p_cmp.add_argument("--noise-hold", type=int, default=1)
    p_cmp.add_argument("--cases", default="1x1:12:96,12x5:6:36,48x20:2:12")
    p_cmp.add_argument("--reps", type=int, default=4)
    p_cmp.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_cmp.add_argument("--bf16", action="store_true")
    p_cmp.add_argument("--threads", type=int, default=1)
    p_cmp.add_argument("--out", default="")

    # 2) profile
    p_prof = sub.add_parser("profile", help="Sweep throughput, peak VRAM, and section timings across shapes.")
    p_prof.add_argument("--out", default="", help="Output JSON path.")
    p_prof.add_argument("--overwrite", action="store_true")
    p_prof.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p_prof.add_argument(
        "--cases",
        default="1x1:128:256,12x5:32:64,24x10:24:64,48x20:16:32,thermal_4z:32:64,thermal_5z:24:64,header_4z:32:64",
        help="Comma-separated shape:base_batch:micro_segments list.",
    )
    p_prof.add_argument("--size", choices=list(SIZES), default="small")
    p_prof.add_argument("--window", type=int, default=128)
    p_prof.add_argument("--patch", type=int, default=8)
    p_prof.add_argument("--steps", type=int, default=64)
    p_prof.add_argument("--groups", type=int, default=4)
    p_prof.add_argument("--refresh", type=int, default=8)
    p_prof.add_argument("--fast", type=int, default=5)
    p_prof.add_argument("--deadband", type=float, default=0.10)
    p_prof.add_argument("--archive", type=int, default=1)
    p_prof.add_argument("--noise-hold", type=int, default=1)
    p_prof.add_argument("--prior", choices=("full", "mixed", "none"), default="mixed")
    p_prof.add_argument("--regime", default="cascade")
    p_prof.add_argument("--warmup", type=int, default=3)
    p_prof.add_argument("--timed", type=int, default=8)
    p_prof.add_argument("--compile", action="store_true")
    p_prof.add_argument("--fp32", action="store_true")
    p_prof.add_argument("--shared", action=argparse.BooleanOptionalAction, default=True)
    p_prof.add_argument("--cu-per-hour", type=float, default=None)
    p_prof.add_argument("--threads", type=int, default=1)

    # 3) eval
    p_ev = sub.add_parser("eval", help="Run the full 6-pillar M.4 benchmark (EVAL_CASES + PairRig + PI/Hold + CIs).")
    p_ev.add_argument("--actor", required=True, help="Path to M.4 checkpoint (`actor.pt`, `best.pt`, or `last.pt`).")
    p_ev.add_argument("--out", default="m4-eval", help="Output directory for bench.json, paired.json, CSVs.")
    p_ev.add_argument("--b", type=int, default=48, help="Units per closed-loop eval case.")
    p_ev.add_argument("--b-large", type=int, default=16, help="Unit cap for large cases (48x20).")
    p_ev.add_argument("--steps", type=int, default=96, help="Closed-loop evaluation ticks.")
    p_ev.add_argument("--pair-n", type=int, default=64, help="Matched pairs per PairRig test (2*pair_n units).")
    p_ev.add_argument("--pair-steps", type=int, default=40, help="Ticks per PairRig test.")
    p_ev.add_argument("--pi-dev-b", type=int, default=20, help="Dev batch size for BumplessPI tuning.")
    p_ev.add_argument("--expanded-pi", action="store_true")
    p_ev.add_argument("--skip-pi", action="store_true")
    p_ev.add_argument("--skip-latency", action="store_true")
    p_ev.add_argument("--latency-shapes", default="1x1,12x5,48x20")
    p_ev.add_argument("--only", default="", help="Optional comma-separated subset of EVAL_CASES names.")
    p_ev.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_ev.add_argument("--fp32", action="store_true")
    p_ev.add_argument("--threads", type=int, default=1)

    # 4) eval-hflash
    p_hf = sub.add_parser("eval-hflash", help="Evaluate an M.4 checkpoint on AIOGym Bench (`hflash`) via PublicRunner.")
    p_hf.add_argument("--actor", required=True, help="Path to M.4 checkpoint.")
    p_hf.add_argument("--suites", default="synth-12x5,mech-heldout", help="Comma-separated hflash suite names.")
    p_hf.add_argument("--refs-dir", default="", help="Optional frozen refs directory for official 0-100 normalization.")
    p_hf.add_argument("--units", choices=("normalized", "physical"), default="normalized")
    p_hf.add_argument("--n", type=int, default=None)
    p_hf.add_argument("--windows", type=int, default=None)
    p_hf.add_argument("--steps", type=int, default=None)
    p_hf.add_argument("--seed", type=int, default=None)
    p_hf.add_argument("--with-anchors", action="store_true", help="Compute Hold/Oracle anchors when --refs-dir is unset.")
    p_hf.add_argument("--use-archive-after-warmup", action="store_true")
    p_hf.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    p_hf.add_argument("--threads", type=int, default=1)
    p_hf.add_argument("--out", default="", help="Optional output JSON path.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "compare-update":
        run_compare_update(args)
    elif args.command == "profile":
        run_profile(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "eval-hflash":
        run_eval_hflash(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
