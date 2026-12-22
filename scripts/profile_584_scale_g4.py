#!/usr/bin/env python3
"""Reproducible Zero-Update Blackwell G4 / CPU Plant-Scale Profiler for AIO M.5 (#584 Pillar 2).

Measures all 7 required #584 scale quantities separately across `(size, shape, horizon)` with
STRICTLY ZERO optimizer steps / ZERO training (verified by parameter checksum before & after):
  1. `build_s` (Hflash batch build + reset for Hflash-backed shapes `12x5`, `48x20`)
  2. `sim_s` (`hflash_observe + hflash_step` pure physics)
  3. `step_act_s` (per-tick `M5Policy.step_act` inference)
  4. `replay_fwd_s` (`M5Policy.forward_sequence` replay)
  5. `backward_s` (surrogate loss + `.backward()`, zero weight updates)
  6. `end_to_end_live_steps_per_s`
  7. `peak_vram_gb` + `ref_cache_mb` (ablating FP32 cache vs BF16 cache vs streaming recompute,
     and dense unchunked vs `C`-row edge tiling!)

Explicitly tags fixed-input synthetic plant-scale stress shapes (e.g. `200x80`) as:
  `"validation_scope": "hardware_stress_only_not_control_validation"`
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Optional

import torch

from aio.m4.core_v5 import M5_SIZES, M5Config, M5Policy, m5_model_name, m5_model_size
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m4.obs_v2 import (
    F_CV_V2,
    F_MV_V2,
    F_PRIOR_V2,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    slice_obs_v2_step,
    stack_obs_v2_steps,
)
from aio.m4.scale_opt_v5 import (
    RefreshCachePolicy,
    RefreshStatsCache,
    estimate_m5_scale_profile,
    tiled_policy_context,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import DMAX, HORIZON
from hflash.plants import prior as PR

# Canonical Hflash linear shapes (backed by real Hflash physics)
_HFLASH_LINEAR_SHAPES: dict[str, tuple[int, int, int, int]] = {
    "12x5": (12, 5, 2, 2),
    "24x10": (24, 10, 4, 4),
    "48x20": (48, 20, 8, 8),
}


def _parse_shape(spec: str) -> tuple[int, int]:
    parts = spec.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid shape {spec!r}; expected 'CxM' e.g. '12x5', '48x20', '200x80'")
    c, m = int(parts[0]), int(parts[1])
    if c < 1 or m < 1:
        raise ValueError(f"Shape dimensions must be >= 1, got {spec!r}")
    return c, m


def _sync_clock(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def _reset_mem_stats(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)


def _peak_vram_gb(dev: torch.device) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
    return 0.0


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    if sys.platform == "darwin":
        return float(usage) / (1024.0 ** 2)
    return float(usage) / 1024.0


def _policy_weights_sha256(policy: M5Policy) -> str:
    h = hashlib.sha256()
    for name, p in sorted(policy.named_parameters()):
        h.update(name.encode("utf-8"))
        arr = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _slice_obs_time(seq: ObsV2Step, t0: int, t1: int) -> ObsV2Step:
    sl = slice(t0, t1)
    return ObsV2Step(**{k: getattr(seq, k)[:, sl] for k in seq.__dataclass_fields__})


def _make_fixed_input_stress_obs(
    *,
    b: int,
    t: int,
    c: int,
    m: int,
    seed: int,
    device: torch.device,
) -> tuple[ObsV2Step, torch.Tensor, torch.Tensor]:
    """Deterministic fixed-input synthetic ObsV2Step sequence for hardware stress shapes (e.g. `200x80`)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    cv_feat = torch.randn((b, t, c, F_CV_V2), generator=gen, dtype=torch.float32) * 0.25
    mv_feat = torch.randn((b, t, m, F_MV_V2), generator=gen, dtype=torch.float32) * 0.25
    dy_innov = torch.randn((b, t, c), generator=gen, dtype=torch.float32) * 0.20
    d2y_innov = torch.randn((b, t, c), generator=gen, dtype=torch.float32) * 0.15
    du_innov = torch.randn((b, t, m), generator=gen, dtype=torch.float32) * 0.25
    cv_mask = torch.ones((b, t, c), dtype=torch.float32)
    mv_mask = torch.ones((b, t, m), dtype=torch.float32)
    is_dv = torch.zeros((b, t, c), dtype=torch.float32)
    is_flat = torch.zeros((b, t, c), dtype=torch.float32)
    err_eff = torch.randn((b, t, c), generator=gen, dtype=torch.float32) * 0.30
    viol_lo = torch.zeros((b, t, c), dtype=torch.float32)
    viol_hi = torch.zeros((b, t, c), dtype=torch.float32)
    log_stiff = torch.full((b, t, c), 0.2, dtype=torch.float32)
    cv_weight = torch.ones((b, t, c), dtype=torch.float32)
    mv_auth = torch.ones((b, t, m), dtype=torch.float32)

    prior = torch.zeros((b, c, m, F_PRIOR_V2), dtype=torch.float32)
    prior[..., 0] = 1.0
    for j in range(min(c, m)):
        prior[:, j, j, 1] = 1.0
        prior[:, j, j, 2] = 1.0
    dt = torch.ones((b,), dtype=torch.float32)

    obs_seq = ObsV2Step(
        cv_feat=cv_feat,
        mv_feat=mv_feat,
        dy_innov=dy_innov,
        d2y_innov=d2y_innov,
        du_innov=du_innov,
        cv_mask=cv_mask,
        mv_mask=mv_mask,
        is_dv=is_dv,
        is_flat=is_flat,
        err_eff=err_eff,
        viol_lo=viol_lo,
        viol_hi=viol_hi,
        log_stiff=log_stiff,
        cv_weight=cv_weight,
        mv_auth=mv_auth,
    ).to(device=device)
    return obs_seq, prior.to(device=device), dt.to(device=device)


def _measure_replay_and_backward(
    *,
    policy: M5Policy,
    obs_seq: ObsV2Step,
    prior: torch.Tensor,
    dt: torch.Tensor,
    cache: RefreshStatsCache,
    time_chunk: int,
    device: torch.device,
    use_bf16: bool,
    use_edge_tiling: bool,
    c_tile: int,
) -> dict[str, Any]:
    """Measure forward replay (`forward_sequence`) and backward (`loss.backward()`) with ZERO optimizer steps."""
    b, t_len, c, _ = obs_seq.cv_feat.shape
    m = obs_seq.mv_feat.shape[2]
    ac_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    ac_enabled = bool(use_bf16 and device.type == "cuda")
    eff_tc = max(1, min(t_len, int(time_chunk)))
    time_ranges = [(t0, min(t_len, t0 + eff_tc)) for t0 in range(0, t_len, eff_tc)]

    policy.train()
    policy.zero_grad(set_to_none=True)
    _reset_mem_stats(device)
    if device.type == "cpu":
        tracemalloc.start()

    replay_fwd_s = 0.0
    backward_s = 0.0
    cache_fetch_s = 0.0
    mu_chunks: list[torch.Tensor] = []

    ctx_mgr = tiled_policy_context(policy, c_tile=c_tile, checkpoint_tiles=True) if use_edge_tiling else None
    st_cur = policy.init_state(b, c, m, device=device)

    try:
        if ctx_mgr is not None:
            ctx_mgr.__enter__()
        for t0, t1 in time_ranges:
            obs_c = _slice_obs_time(obs_seq, t0, t1)

            tf0 = _sync_clock(device)
            pg_c = cache.get_chunk(
                policy=policy,
                obs_seq=obs_seq,
                b_sl=slice(0, b),
                t0=t0,
                t1=t1,
                as_fp32=(cache.policy == "recompute"),
            )
            cache_fetch_s += _sync_clock(device) - tf0

            t_fwd0 = _sync_clock(device)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_c, ls_c, st_next = policy.forward_sequence(
                    obs_c,
                    prior,
                    dt,
                    init_state=st_cur,
                    return_features=False,
                    precomputed_pair_gram=pg_c,
                )
            replay_fwd_s += _sync_clock(device) - t_fwd0
            mu_chunks.append(mu_c.detach().float())

            # Surrogate scalar loss strictly for backward timing (ZERO optimizer steps!)
            t_bwd0 = _sync_clock(device)
            loss = mu_c.float().pow(2).mean() + ls_c.float().pow(2).mean()
            loss.backward()
            backward_s += _sync_clock(device) - t_bwd0

            st_cur = st_next.detach()
            policy.zero_grad(set_to_none=True)
            del mu_c, ls_c, loss, pg_c
    finally:
        if ctx_mgr is not None:
            ctx_mgr.__exit__(None, None, None)

    peak_vram = _peak_vram_gb(device)
    cpu_peak_mb = 0.0
    if device.type == "cpu":
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        cpu_peak_mb = float(peak_bytes) / (1024.0 ** 2)

    mu_all = torch.cat(mu_chunks, dim=1)
    return {
        "cache_policy": cache.policy,
        "edge_tiling": bool(use_edge_tiling),
        "c_tile": int(c_tile) if use_edge_tiling else None,
        "time_chunk": eff_tc,
        "ref_cache_mb": round(cache.memory_mib(), 4),
        "cache_fetch_s": round(cache_fetch_s, 6),
        "replay_fwd_s": round(replay_fwd_s, 6),
        "backward_s": round(backward_s, 6),
        "peak_vram_gb": round(peak_vram, 5),
        "cpu_tracemalloc_peak_mb": round(cpu_peak_mb, 3),
        "mu_all": mu_all,
    }


def profile_cell(
    *,
    size: str,
    shape: str,
    horizon: int,
    batch_size: int,
    refresh: int,
    time_chunk_override: int,
    c_tile: int,
    cache_policies: tuple[RefreshCachePolicy, ...],
    ablate_tiling: bool,
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    seed: int,
) -> dict[str, Any]:
    """Profile one `(size, shape, horizon)` cell with ZERO optimizer steps / ZERO weight updates."""
    c, m = _parse_shape(shape)
    b = int(batch_size)
    t_len = int(horizon)
    hflash_backed = shape in _HFLASH_LINEAR_SHAPES
    validation_scope = (
        "hflash_physics_and_policy_benchmark"
        if hflash_backed
        else "hardware_stress_only_not_control_validation"
    )
    eff_tc = (
        int(time_chunk_override)
        if int(time_chunk_override) > 0
        else min(t_len, 64 if (c * m >= 500) else 128)
    )

    torch.manual_seed(int(seed))
    cfg = M5Config(size=size, window=128, patch=8, refresh=refresh, use_temporal_transformer=True)
    policy = M5Policy(cfg).to(device=device)
    if use_compile:
        policy.compile_modules(mode="default", dynamic=True)
    weights_sha_before = _policy_weights_sha256(policy)

    analytic = estimate_m5_scale_profile(
        cfg, C=c, M=m, B=b, T=t_len, refresh=refresh, time_chunk=eff_tc, c_tile=c_tile
    )

    ac_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    ac_enabled = bool(use_bf16 and device.type == "cuda")

    # ---- Stage A: Live rollout timing (build_s, sim_s, step_act_s, end_to_end_live_steps_per_s) ----
    build_s: Optional[float] = None
    sim_s: Optional[float] = None
    obs_encode_s = 0.0
    step_act_s = 0.0
    synthetic_setup_s: Optional[float] = None

    policy.eval()
    _reset_mem_stats(device)

    if hflash_backed:
        dims = _HFLASH_LINEAR_SHAPES[shape]
        t_b0 = _sync_clock(device)
        batch = PR.build(
            b,
            seed=int(seed),
            dims=dims,
            family="standard_v2",
            device="cpu",
            dtype=torch.float32,
            nseg=max(2, min(8, t_len // 64 + 1)),
            dmax=DMAX,
            permute_slots=True,
            quiet=False,
            episode_horizon=max(HORIZON, t_len + 32),
        )
        sim_state = hflash_reset(batch, calm=False)
        if device.type == "cuda":
            batch = batch.pin_memory().to(device)
            sim_state = sim_state.to(device)
        build_s = _sync_clock(device) - t_b0

        obs0 = hflash_observe(batch, sim_state, 0, units="normalized", unpaired=False)
        prior = build_prior_v2_from_public_obs(obs0, is_paired=True, device=device, unbatched=False)
        dt_b = obs0["dt"].to(device=device, dtype=torch.float32).reshape(b)
        obs_state = init_obs_v2_state(b, c, m, device=device, dtype=torch.float32)
        m5_state = policy.init_state(b, c, m, device=device)
        prev_req = torch.zeros((b, m), device=device, dtype=torch.float32)

        obs_steps: list[ObsV2Step] = []
        sim_acc = 0.0
        t_live0 = _sync_clock(device)
        with torch.no_grad():
            for ti in range(t_len):
                ts0 = _sync_clock(device)
                obs_pub = hflash_observe(batch, sim_state, ti, units="normalized", unpaired=False)
                sim_acc += _sync_clock(device) - ts0

                to0 = _sync_clock(device)
                obs_v2, obs_state = build_obs_v2_from_public_obs(
                    obs_pub, mv_req=prev_req, state=obs_state, units="normalized", device=device
                )
                obs_encode_s += _sync_clock(device) - to0
                obs_steps.append(obs_v2)

                ta0 = _sync_clock(device)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    mu, _ls, m5_state = policy.step_act(obs_v2, prior, dt_b, m5_state)
                step_act_s += _sync_clock(device) - ta0

                auth_m, clip_req = compute_public_write_auth_and_clip(
                    obs_pub, mu.float().clamp(-1.0, 1.0), device=device, unbatched=False
                )
                exec_a = clip_req * auth_m.float()

                ts1 = _sync_clock(device)
                sim_state, _out = hflash_step(
                    batch,
                    sim_state,
                    exec_a.to(device=batch.device, dtype=batch.dtype),
                    ti,
                    guard_mode="adaptive_fast",
                    calm=False,
                    unpermute=True,
                )
                sim_acc += _sync_clock(device) - ts1
                prev_req = clip_req
        live_wall_s = _sync_clock(device) - t_live0
        sim_s = sim_acc
        obs_seq = stack_obs_v2_steps(obs_steps, dim=1)
        del obs_steps, batch, sim_state
    else:
        t_syn0 = _sync_clock(device)
        obs_seq, prior, dt_b = _make_fixed_input_stress_obs(
            b=b, t=t_len, c=c, m=m, seed=seed, device=device
        )
        synthetic_setup_s = _sync_clock(device) - t_syn0
        m5_state = policy.init_state(b, c, m, device=device)

        t_live0 = _sync_clock(device)
        with torch.no_grad():
            for ti in range(t_len):
                obs_ti = slice_obs_v2_step(obs_seq, ti)
                ta0 = _sync_clock(device)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu, _ls, m5_state = policy.step_act(obs_ti, prior, dt_b, m5_state)
                step_act_s += _sync_clock(device) - ta0
        live_wall_s = _sync_clock(device) - t_live0

    rollout_peak_vram_gb = _peak_vram_gb(device)
    end_to_end_live_steps_per_s = float(b * t_len) / max(1e-9, live_wall_s)

    # ---- Stage B: Cache Compression Ablation (`fp32` vs `bf16` vs `recompute`) ----
    cache_ablation: dict[str, dict[str, Any]] = {}
    ref_mu_fp32: Optional[torch.Tensor] = None
    recompute_cache: Optional[RefreshStatsCache] = None
    fp32_cache_res: Optional[dict[str, Any]] = None

    for c_pol in cache_policies:
        _reset_mem_stats(device)
        t_c0 = _sync_clock(device)
        cache_obj = RefreshStatsCache.build_from_sequence(
            policy, obs_seq, init_state=None, policy_mode=c_pol, time_chunk=eff_tc
        )
        cache_build_s = _sync_clock(device) - t_c0

        res = _measure_replay_and_backward(
            policy=policy,
            obs_seq=obs_seq,
            prior=prior,
            dt=dt_b,
            cache=cache_obj,
            time_chunk=eff_tc,
            device=device,
            use_bf16=use_bf16,
            use_edge_tiling=False,
            c_tile=c_tile,
        )
        mu_cur = res.pop("mu_all")
        if c_pol == "fp32":
            ref_mu_fp32 = mu_cur
            fp32_cache_res = res
        res["cache_build_s"] = round(cache_build_s, 6)
        if ref_mu_fp32 is not None:
            res["max_mu_diff_vs_fp32"] = float((mu_cur - ref_mu_fp32).abs().max().item())
        cache_ablation[c_pol] = res
        if c_pol == "recompute":
            recompute_cache = cache_obj
        else:
            del cache_obj

    # Fill max_mu_diff_vs_fp32 if fp32 wasn't first
    if ref_mu_fp32 is None and "fp32" in cache_ablation:
        cache_ablation["fp32"]["max_mu_diff_vs_fp32"] = 0.0

    # ---- Stage C: Edge-Tiling Ablation (dense unchunked vs `C`-row tiled) ----
    tiling_ablation: dict[str, Any] = {}
    if ablate_tiling:
        if recompute_cache is None:
            recompute_cache = RefreshStatsCache.build_from_sequence(
                policy, obs_seq, init_state=None, policy_mode="recompute", time_chunk=eff_tc
            )
        # Baseline unchunked using same recompute cache for apples-to-apples VRAM/speed diff
        res_dense = _measure_replay_and_backward(
            policy=policy,
            obs_seq=obs_seq,
            prior=prior,
            dt=dt_b,
            cache=recompute_cache,
            time_chunk=eff_tc,
            device=device,
            use_bf16=use_bf16,
            use_edge_tiling=False,
            c_tile=c_tile,
        )
        mu_dense = res_dense.pop("mu_all")

        res_tiled = _measure_replay_and_backward(
            policy=policy,
            obs_seq=obs_seq,
            prior=prior,
            dt=dt_b,
            cache=recompute_cache,
            time_chunk=eff_tc,
            device=device,
            use_bf16=use_bf16,
            use_edge_tiling=True,
            c_tile=c_tile,
        )
        mu_tiled = res_tiled.pop("mu_all")
        tiling_ablation = {
            "c_tile": int(c_tile),
            "unchunked": res_dense,
            "tiled": res_tiled,
            "max_mu_diff_vs_unchunked": float((mu_tiled - mu_dense).abs().max().item()),
        }
    del recompute_cache

    weights_sha_after = _policy_weights_sha256(policy)
    weights_unchanged = weights_sha_before == weights_sha_after
    if not weights_unchanged:
        raise RuntimeError("ZERO-UPDATE CONTRACT VIOLATION: policy weights mutated during profiling!")

    # Primary headline measurements (using fp32 baseline if run, else first available policy)
    primary_key = "fp32" if "fp32" in cache_ablation else cache_policies[0]
    primary = cache_ablation[primary_key]
    headline_peak_vram = max(rollout_peak_vram_gb, float(primary["peak_vram_gb"]))

    return {
        "size": size,
        "model_name": m5_model_name(cfg),
        "params": m5_model_size(cfg),
        "shape": shape,
        "C": c,
        "M": m,
        "B": b,
        "T": t_len,
        "refresh": refresh,
        "time_chunk": eff_tc,
        "hflash_backed": hflash_backed,
        "validation_scope": validation_scope,
        "optimizer_steps": 0,
        "training_performed": False,
        "weights_unchanged": weights_unchanged,
        "measurements": {
            "build_s": None if build_s is None else round(build_s, 6),
            "sim_s": None if sim_s is None else round(sim_s, 6),
            "obs_encode_s": round(obs_encode_s, 6),
            "synthetic_setup_s": None if synthetic_setup_s is None else round(synthetic_setup_s, 6),
            "step_act_s": round(step_act_s, 6),
            "live_wall_s": round(live_wall_s, 6),
            "replay_fwd_s": primary["replay_fwd_s"],
            "backward_s": primary["backward_s"],
            "end_to_end_live_steps_per_s": round(end_to_end_live_steps_per_s, 3),
            "rollout_peak_vram_gb": round(rollout_peak_vram_gb, 5),
            "peak_vram_gb": round(headline_peak_vram, 5),
            "ref_cache_mb": primary["ref_cache_mb"],
            "process_max_rss_mb": round(_rss_mb(), 2),
        },
        "cache_ablation": cache_ablation,
        "edge_tiling_ablation": tiling_ablation,
        "analytic": analytic,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-update Blackwell G4 / CPU plant-scale profiler for AIO M.5 (#584 Pillar 2)."
    )
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--sizes", type=str, default="small,large", help="Comma-separated M5 sizes (tiny,small,medium,large)")
    p.add_argument("--shapes", type=str, default="12x5,48x20,200x80", help="Comma-separated CxM shapes")
    p.add_argument("--horizons", type=str, default="256,1024", help="Comma-separated rollout horizons T")
    p.add_argument("--batch", type=int, default=4, help="Batch size B (default: 4)")
    p.add_argument("--refresh", type=int, default=8, help="Slow refresh cadence (default: 8)")
    p.add_argument("--time-chunk", type=int, default=0, help="Replay time chunk (0 = auto 128 or 64 on large shapes)")
    p.add_argument("--c-tile", type=int, default=32, help="C-row tile size for edge-tiling ablation")
    p.add_argument(
        "--cache-policies",
        type=str,
        default="fp32,bf16,recompute",
        help="Comma-separated refresh cache policies (fp32,bf16,recompute)",
    )
    p.add_argument("--no-ablate-tiling", action="store_true", help="Skip unchunked vs edge-tiled ablation")
    p.add_argument("--bf16", dest="bf16", action="store_true", default=None, help="Force CUDA BF16 autocast")
    p.add_argument("--no-bf16", dest="bf16", action="store_false", help="Disable CUDA BF16 autocast")
    p.add_argument("--compile", action="store_true", help="Enable M5Policy.compile_modules()")
    p.add_argument("--seed", type=int, default=584001)
    p.add_argument("--out", type=str, default="", help="Optional path to write structured JSON report")
    return p


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("ERROR: --device cuda requested but CUDA is not available.")

    use_bf16 = (dev.type == "cuda") if args.bf16 is None else bool(args.bf16)
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    for s in sizes:
        if s not in M5_SIZES:
            raise SystemExit(f"Unsupported size={s!r}; expected subset of {tuple(M5_SIZES)}")
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    cache_policies_raw = [c.strip() for c in args.cache_policies.split(",") if c.strip()]
    for cp in cache_policies_raw:
        if cp not in ("fp32", "bf16", "recompute"):
            raise SystemExit(f"Unsupported cache policy={cp!r}")
    cache_policies = tuple(cache_policies_raw)  # type: ignore[assignment]

    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else None
    gpu_vram_gb = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
        if dev.type == "cuda"
        else None
    )

    cells: list[dict[str, Any]] = []
    print(
        f"[#584-P2 Profiler] device={dev} gpu={gpu_name} bf16={use_bf16} compile={bool(args.compile)} "
        f"B={args.batch} refresh={args.refresh} c_tile={args.c_tile} optimizer_steps=0",
        flush=True,
    )
    for size in sizes:
        for shape in shapes:
            for horizon in horizons:
                rec = profile_cell(
                    size=size,
                    shape=shape,
                    horizon=horizon,
                    batch_size=args.batch,
                    refresh=args.refresh,
                    time_chunk_override=args.time_chunk,
                    c_tile=args.c_tile,
                    cache_policies=cache_policies,  # type: ignore[arg-type]
                    ablate_tiling=(not args.no_ablate_tiling),
                    device=dev,
                    use_bf16=use_bf16,
                    use_compile=bool(args.compile),
                    seed=args.seed,
                )
                cells.append(rec)
                ms = rec["measurements"]
                ca = rec["cache_ablation"]
                fp32_mb = ca.get("fp32", {}).get("ref_cache_mb", ms["ref_cache_mb"])
                bf16_mb = ca.get("bf16", {}).get("ref_cache_mb")
                recomp_mb = ca.get("recompute", {}).get("ref_cache_mb")
                ta = rec["edge_tiling_ablation"]
                tile_diff = ta.get("max_mu_diff_vs_unchunked")
                build_str = "N/A" if ms["build_s"] is None else f"{ms['build_s']:.4f}s"
                sim_str = "N/A" if ms["sim_s"] is None else f"{ms['sim_s']:.4f}s"
                bf16_str = "N/A" if bf16_mb is None else f"{bf16_mb:.2f}"
                rec_str = "N/A" if recomp_mb is None else f"{recomp_mb:.2f}"
                tile_str = "N/A" if tile_diff is None else f"{tile_diff:.2e}"
                print(
                    f"  [{size:6s} | {shape:6s} | T={horizon:4d} | {rec['validation_scope']}] "
                    f"build={build_str} sim={sim_str} step={ms['step_act_s']:.4f}s "
                    f"fwd={ms['replay_fwd_s']:.4f}s bwd={ms['backward_s']:.4f}s "
                    f"live={ms['end_to_end_live_steps_per_s']:.1f} steps/s "
                    f"vram={ms['peak_vram_gb']:.3f}GB "
                    f"cache(fp32/bf16/rec)={fp32_mb:.2f}/{bf16_str}/{rec_str}MiB "
                    f"tile_diff={tile_str}",
                    flush=True,
                )

    report = {
        "schema": "aio.m5.scale_profile_584/v1",
        "optimizer_steps": 0,
        "training_performed": False,
        "environment": {
            "device": str(dev),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "bf16": use_bf16,
            "compile": bool(args.compile),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "args": {
            "sizes": sizes,
            "shapes": shapes,
            "horizons": horizons,
            "batch": int(args.batch),
            "refresh": int(args.refresh),
            "time_chunk": int(args.time_chunk),
            "c_tile": int(args.c_tile),
            "cache_policies": list(cache_policies),
            "ablate_tiling": not args.no_ablate_tiling,
            "seed": int(args.seed),
        },
        "cells": cells,
    }
    if args.out:
        _write_json_atomic(Path(args.out), report)
        print(f"[#584-P2 Profiler] wrote report -> {args.out}", flush=True)
    return report


if __name__ == "__main__":
    main()
